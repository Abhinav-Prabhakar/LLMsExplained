#!/usr/bin/env python3
"""Tiny Qwen lab run for "Re-building Qwen 2.5" (Building LLM · Course 05).

A complete Qwen 2.5-style forward pass, manual backward pass, AdamW optimizer
and sampler in Python + NumPy only.  No deep-learning or autograd libraries.

The model is a real Tiny Qwen:
  * RMSNorm pre-norm blocks (no mean subtraction, no bias, eps 1e-6)
  * RoPE on Q and K (theta = 1000000, head_dim = 16)
  * grouped-query attention (4 query heads, 2 KV heads, group size 2)
  * SwiGLU feed-forward (gate/up/down, hidden 176)
  * learned biases on Q, K and V projections (the key Qwen 2.5 difference
    from Llama 3); o_proj and all SwiGLU matrices have no bias
  * untied embedding and LM head, no biases anywhere else
  * causal mask, raw-byte vocabulary (256), block size 64

Run the full lab (writes src/qwen/lab/tinyRun.json):

    /opt/homebrew/opt/python@3.13/bin/python3.13 scripts/tiny_qwen_lab.py

Fast smoke run (does not overwrite the committed JSON):

    TINY_LAB_SMOKE=1 /opt/homebrew/opt/python@3.13/bin/python3.13 scripts/tiny_qwen_lab.py
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Tiny Qwen configuration (matches the course spec exactly)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 256            # raw UTF-8 bytes
BLOCK_SIZE = 64             # context length
D_MODEL = 64                # embedding width
N_LAYERS = 2                # transformer blocks
N_HEADS = 4                 # query heads
N_KV_HEADS = 2              # key/value heads (grouped-query attention)
HEAD_DIM = 16               # D_MODEL // N_HEADS
GROUP_SIZE = N_HEADS // N_KV_HEADS  # 2 query heads share each KV head
KV_DIM = N_KV_HEADS * HEAD_DIM      # 32
HIDDEN_SIZE = 176           # SwiGLU inner width
ROPE_THETA = 1000000.0      # RoPE base frequency
RMS_NORM_EPS = 1e-6

EXPECTED_PARAMS = 125_504   # 125,248 + 2 layers x (64 + 32 + 32) QKV biases

# Training configuration
PEAK_LR = 3e-3
MIN_LR_RATIO = 0.1          # cosine decay floor = 10% of peak LR
WARMUP_STEPS = 40
WEIGHT_DECAY = 0.01
BATCH_SIZE = 16
STEPS = 700
GRAD_CLIP = 1.0
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
LOSS_EVERY = 10

# Deterministic seeds
INIT_SEED = 1337
GRADCHECK_SEED = 4242
BATCH_SEED = 2718
EVAL_SEED = 31415
SAMPLE_SEED = 2024

# Prompt, sampling and reference candidates
PROMPT = "the lantern merchant opened the"
TARGET_COMPLETION = "the lantern merchant opened the stall"
SAMPLE_NEW_BYTES = 76
SAMPLE_TEMPERATURE = 0.5
SAMPLE_TOP_K = 12
NEXT_TOKEN_CANDIDATES = [" stall", " gate", " ledger", " crate", " shutters", " curtain"]

# Checkpoints at 0%, 10%, 25%, 50%, 75%, 100% of training.
CHECKPOINT_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)

# A small, hand-written night-market verse.  "the lantern merchant opened the
# stall." repeats throughout, with a handful of single-occurrence variations
# (gate, ledger, crate, shutters, curtain) so the reference candidates are all
# real continuations the byte model has actually seen.
CORPUS = """the lantern merchant opened the stall.
the lantern merchant opened the stall at dusk.
the lantern merchant opened the stall.
warm lanterns lit the narrow market lane.
the lantern merchant opened the stall.
the steam rose from the noodle pots.
the lantern merchant opened the stall.
the lantern merchant opened the gate.
the lantern merchant opened the stall.
spices and ginger hung in the evening air.
the lantern merchant opened the stall.
the lantern merchant opened the ledger.
the lantern merchant opened the stall.
a paper lantern swayed above the crowd.
the lantern merchant opened the stall.
the lantern merchant opened the crate.
the lantern merchant opened the stall.
the lantern merchant opened the shutters.
the lantern merchant opened the stall.
the lantern merchant opened the curtain.
the lantern merchant opened the stall.
the lantern merchant opened the stall and smiled.
the lantern merchant opened the stall.
the rain tapped softly on the awnings.
the lantern merchant opened the stall.
the lantern merchant opened the stall with care.
the lantern merchant opened the stall.
a cat slept beside the tea kettle.
the lantern merchant opened the stall.
the lantern merchant opened the stall.
"""

# All parameters are float32.  The gradient check runs on a float64 copy.
DTYPE = np.float32
CAUSAL_MASK = np.triu(np.ones((BLOCK_SIZE, BLOCK_SIZE), dtype=bool), k=1)
SQRT_HEAD_DIM = math.sqrt(HEAD_DIM)
ROPE_HALF = HEAD_DIM // 2


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def init_params(seed: int = INIT_SEED, dtype=DTYPE) -> dict[str, np.ndarray]:
    """Qwen-style init: weights ~ N(0, 0.02), QKV biases 0, RMSNorm weights 1."""
    rng = np.random.default_rng(seed)

    def normal(shape):
        return rng.normal(0.0, 0.02, size=shape).astype(dtype)

    def zeros(n):
        return np.zeros(n, dtype=dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    p: dict[str, np.ndarray] = {
        "tok_emb": normal((VOCAB_SIZE, D_MODEL)),
    }
    for layer in range(N_LAYERS):
        pre = f"h{layer}."
        p[pre + "attn_norm"] = ones(D_MODEL)
        p[pre + "wq"] = normal((D_MODEL, N_HEADS * HEAD_DIM))
        p[pre + "wk"] = normal((D_MODEL, KV_DIM))
        p[pre + "wv"] = normal((D_MODEL, KV_DIM))
        # Qwen 2.5 adds learned biases to Q, K and V (zero-initialised in the
        # original release).  o_proj and the SwiGLU matrices stay bias-free.
        p[pre + "bq"] = zeros(N_HEADS * HEAD_DIM)
        p[pre + "bk"] = zeros(KV_DIM)
        p[pre + "bv"] = zeros(KV_DIM)
        p[pre + "wo"] = normal((N_HEADS * HEAD_DIM, D_MODEL))
        p[pre + "ffn_norm"] = ones(D_MODEL)
        p[pre + "w_gate"] = normal((D_MODEL, HIDDEN_SIZE))
        p[pre + "w_up"] = normal((D_MODEL, HIDDEN_SIZE))
        p[pre + "w_down"] = normal((HIDDEN_SIZE, D_MODEL))
    p["final_norm"] = ones(D_MODEL)
    p["lm_head"] = normal((VOCAB_SIZE, D_MODEL))
    return p


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for v in params.values()))


# ---------------------------------------------------------------------------
# Building blocks: RMSNorm, RoPE, SwiGLU, grouped-query causal attention
# ---------------------------------------------------------------------------

def build_rope_tables(max_len: int, dtype) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin tables for half-split RoPE, shape (max_len, HEAD_DIM // 2)."""
    inv_freq = ROPE_THETA ** (
        -np.arange(0, ROPE_HALF, dtype=np.float64) * 2.0 / HEAD_DIM
    )
    positions = np.arange(max_len, dtype=np.float64)
    angles = np.outer(positions, inv_freq)
    return np.cos(angles).astype(dtype), np.sin(angles).astype(dtype)


def rope_fwd(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate half-split pairs (x1, x2) of the last axis by position."""
    x1 = x[..., :ROPE_HALF]
    x2 = x[..., ROPE_HALF:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1)


def rope_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Exact transpose of the RoPE rotation (inverse rotation)."""
    dy1 = dy[..., :ROPE_HALF]
    dy2 = dy[..., ROPE_HALF:]
    dx1 = dy1 * cos + dy2 * sin
    dx2 = dy2 * cos - dy1 * sin
    return np.concatenate([dx1, dx2], axis=-1)


def rmsnorm_fwd(x: np.ndarray, weight: np.ndarray, eps: float = RMS_NORM_EPS):
    """RMSNorm over the last axis (no mean subtraction, no bias)."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(ms + eps)
    xhat = x * rstd
    return xhat * weight, (xhat, rstd)


def rmsnorm_bwd(dy: np.ndarray, cache, weight: np.ndarray):
    """Backward for RMSNorm.  Returns (dx, dweight)."""
    xhat, rstd = cache
    axes = tuple(range(dy.ndim - 1))
    dweight = (dy * xhat).sum(axis=axes)
    dxhat = dy * weight
    # Both the reciprocal RMS and xhat depend on x; the second term subtracts
    # that dependence along the normalized axis.
    dx = rstd * (
        dxhat - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dweight


def sigmoid_fwd(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def swiglu_fwd(h: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray):
    """SwiGLU: (silu(h @ w_gate) * (h @ w_up)).  Returns (act, cache)."""
    gate = h @ w_gate
    up = h @ w_up
    sig = sigmoid_fwd(gate)
    silu = gate * sig
    act = silu * up
    return act, (gate, up, sig, silu)


def swiglu_bwd(dact: np.ndarray, cache):
    """Backward through the SwiGLU product.  Returns (dgate, dup)."""
    gate, up, sig, silu = cache
    # act = silu(gate) * up
    dup = dact * silu
    # d/dz [z * sigmoid(z)] = sigmoid(z) + z * sigmoid(z) * (1 - sigmoid(z))
    dgate = dact * up * (sig + gate * sig * (1.0 - sig))
    return dgate, dup


# ---------------------------------------------------------------------------
# Full forward and manual backward pass
# ---------------------------------------------------------------------------

def forward(
    params: dict[str, np.ndarray],
    ids: np.ndarray,
    targets: np.ndarray | None = None,
    need_cache: bool = True,
):
    """Run Tiny Llama.

    ids: (B, T) int; targets: (B, T) int or None.
    Returns (logits, loss, cache).  logits is (B, T, vocab).
    """
    B, T = ids.shape
    if T > BLOCK_SIZE:
        raise ValueError(f"sequence length {T} exceeds block_size {BLOCK_SIZE}")
    mask = CAUSAL_MASK[:T, :T]
    rope_dtype = params["tok_emb"].dtype
    rope_cos, rope_sin = build_rope_tables(T, rope_dtype)
    rope_cos = rope_cos[None, None, :, :]
    rope_sin = rope_sin[None, None, :, :]

    # Token embedding only: positions enter through RoPE, not a learned table.
    x = params["tok_emb"][ids]  # (B, T, D)
    block_caches = []

    for layer in range(N_LAYERS):
        pre = f"h{layer}."
        attn_norm_w = params[pre + "attn_norm"]
        wq = params[pre + "wq"]
        wk = params[pre + "wk"]
        wv = params[pre + "wv"]
        bq = params[pre + "bq"]
        bk = params[pre + "bk"]
        bv = params[pre + "bv"]
        wo = params[pre + "wo"]
        ffn_norm_w = params[pre + "ffn_norm"]
        w_gate = params[pre + "w_gate"]
        w_up = params[pre + "w_up"]
        w_down = params[pre + "w_down"]

        # ---- Pre-norm grouped-query causal self-attention ----
        a, attn_norm_cache = rmsnorm_fwd(x, attn_norm_w)
        q = a @ wq + bq  # (B, T, N_HEADS * HEAD_DIM)
        k = a @ wk + bk  # (B, T, KV_DIM)
        v = a @ wv + bv  # (B, T, KV_DIM)

        qh = q.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)      # (B, 4, T, 16)
        kh = k.reshape(B, T, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, 2, T, 16)
        vh = v.reshape(B, T, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, 2, T, 16)

        # RoPE rotates Q and K (never V).
        qh = rope_fwd(qh, rope_cos, rope_sin)
        kh = rope_fwd(kh, rope_cos, rope_sin)

        # Repeat each KV head GROUP_SIZE times: query heads 0,1 read KV head 0
        # and query heads 2,3 read KV head 1.
        k_rep = np.repeat(kh, GROUP_SIZE, axis=1)  # (B, 4, T, 16)
        v_rep = np.repeat(vh, GROUP_SIZE, axis=1)  # (B, 4, T, 16)

        scores = (qh @ k_rep.transpose(0, 1, 3, 2)) / SQRT_HEAD_DIM  # (B, 4, T, T)
        scores = np.where(mask, -np.inf, scores)
        row_max = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - row_max)
        weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # (B, 4, T, T)

        yh = weights @ v_rep  # (B, 4, T, 16)
        y = yh.transpose(0, 2, 1, 3).reshape(B, T, D_MODEL)  # concat heads
        attn_out = y @ wo  # (B, T, D)
        x_mid = x + attn_out

        # ---- Pre-norm SwiGLU feed-forward ----
        f_ln, ffn_norm_cache = rmsnorm_fwd(x_mid, ffn_norm_w)
        act, swiglu_cache = swiglu_fwd(f_ln, w_gate, w_up)
        mlp_out = act @ w_down  # (B, T, D)
        x = x_mid + mlp_out

        if need_cache:
            block_caches.append(
                {
                    "attn_norm": attn_norm_cache,
                    "a": a,
                    "qh": qh,
                    "k_rep": k_rep,
                    "v_rep": v_rep,
                    "weights": weights,
                    "y": y,
                    "ffn_norm": ffn_norm_cache,
                    "f_ln": f_ln,
                    "swiglu": swiglu_cache,
                    "act": act,
                }
            )

    # Final RMSNorm and untied LM head (no bias on logits)
    xf, final_norm_cache = rmsnorm_fwd(x, params["final_norm"])
    logits = xf @ params["lm_head"].T  # (B, T, vocab)

    loss = None
    probs = None
    if targets is not None:
        flat_logits = logits.reshape(-1, VOCAB_SIZE)
        flat_targets = targets.reshape(-1)
        shifted = flat_logits - flat_logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        sum_exp = exp_logits.sum(axis=1, keepdims=True)
        rows = np.arange(flat_logits.shape[0])
        # mean(logsumexp(logits) - logits[target]), computed stably
        loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[rows, flat_targets]))
        if need_cache:
            probs = (exp_logits / sum_exp).reshape(logits.shape)

    cache = None
    if need_cache:
        cache = {
            "ids": ids,
            "B": B,
            "T": T,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "blocks": block_caches,
            "final_norm": final_norm_cache,
            "xf": xf,
            "probs": probs,
        }
    return logits, loss, cache


def backward(params: dict[str, np.ndarray], cache: dict, dlogits: np.ndarray) -> dict[str, np.ndarray]:
    """Manual reverse pass for every parameter.  Returns grads keyed like params."""
    ids = cache["ids"]
    B, T = cache["B"], cache["T"]
    rope_cos = cache["rope_cos"]
    rope_sin = cache["rope_sin"]
    grads: dict[str, np.ndarray] = {}

    # Untied LM head: logits = xf @ lm_head.T
    flat_dlogits = dlogits.reshape(-1, VOCAB_SIZE)
    flat_xf = cache["xf"].reshape(-1, D_MODEL)
    dxf = dlogits @ params["lm_head"]                 # (B, T, D)
    grads["lm_head"] = flat_dlogits.T @ flat_xf       # (V, D)

    # Final RMSNorm
    dx, grads["final_norm"] = rmsnorm_bwd(
        dxf, cache["final_norm"], params["final_norm"]
    )

    # Blocks in reverse order
    for layer in reversed(range(N_LAYERS)):
        pre = f"h{layer}."
        c = cache["blocks"][layer]

        # ---- SwiGLU residual: x_out = x_mid + mlp_out ----
        dx_mid = dx.copy()
        dmlp_out = dx

        # w_down: mlp_out = act @ w_down
        grads[pre + "w_down"] = (
            c["act"].reshape(-1, HIDDEN_SIZE).T @ dmlp_out.reshape(-1, D_MODEL)
        )
        dact = dmlp_out @ params[pre + "w_down"].T            # (B, T, H)
        # SwiGLU elementwise product and SiLU derivative
        dgate, dup = swiglu_bwd(dact, c["swiglu"])
        dffn = dup @ params[pre + "w_up"].T + dgate @ params[pre + "w_gate"].T
        grads[pre + "w_gate"] = (
            c["f_ln"].reshape(-1, D_MODEL).T @ dgate.reshape(-1, HIDDEN_SIZE)
        )
        grads[pre + "w_up"] = (
            c["f_ln"].reshape(-1, D_MODEL).T @ dup.reshape(-1, HIDDEN_SIZE)
        )
        # ffn_norm
        dx_ffn_norm, grads[pre + "ffn_norm"] = rmsnorm_bwd(
            dffn, c["ffn_norm"], params[pre + "ffn_norm"]
        )
        dx_mid += dx_ffn_norm

        # ---- Attention residual: x_mid = x_in + attn_out ----
        dx_in = dx_mid.copy()
        dattn_out = dx_mid

        # wo: attn_out = y @ wo
        grads[pre + "wo"] = (
            c["y"].reshape(-1, D_MODEL).T @ dattn_out.reshape(-1, D_MODEL)
        )
        dy = dattn_out @ params[pre + "wo"].T                 # (B, T, D)
        dyh = dy.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, 4, T, 16)

        # yh = weights @ v_rep; weights = softmax(masked scores)
        weights = c["weights"]
        v_rep = c["v_rep"]
        k_rep = c["k_rep"]
        qh = c["qh"]
        dweights = dyh @ v_rep.transpose(0, 1, 3, 2)                # (B, 4, T, T)
        dv_rep = weights.transpose(0, 1, 3, 2) @ dyh                # (B, 4, T, 16)
        # Softmax backward.  Masked entries have weights == 0, so their
        # gradient is zero automatically.
        dscores = weights * (
            dweights - (dweights * weights).sum(axis=-1, keepdims=True)
        )
        dscores = dscores / SQRT_HEAD_DIM

        # scores = qh @ k_rep.T
        dqh = dscores @ k_rep                                     # (B, 4, T, 16)
        dk_rep = dscores.transpose(0, 1, 3, 2) @ qh               # (B, 4, T, 16)

        # Fold the shared KV-head gradient back over each group of Q heads.
        dvh = dv_rep.reshape(B, N_KV_HEADS, GROUP_SIZE, T, HEAD_DIM).sum(axis=2)
        dkh = dk_rep.reshape(B, N_KV_HEADS, GROUP_SIZE, T, HEAD_DIM).sum(axis=2)

        # RoPE backward (Q and K only)
        dqh = rope_bwd(dqh, rope_cos, rope_sin)
        dkh = rope_bwd(dkh, rope_cos, rope_sin)

        dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, D_MODEL)
        dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, KV_DIM)
        dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, KV_DIM)

        # wq / wk / wv projections with Qwen's learned QKV biases
        a_flat = c["a"].reshape(-1, D_MODEL)
        grads[pre + "wq"] = a_flat.T @ dq.reshape(-1, D_MODEL)
        grads[pre + "wk"] = a_flat.T @ dk.reshape(-1, KV_DIM)
        grads[pre + "wv"] = a_flat.T @ dv.reshape(-1, KV_DIM)
        grads[pre + "bq"] = dq.sum(axis=(0, 1))
        grads[pre + "bk"] = dk.sum(axis=(0, 1))
        grads[pre + "bv"] = dv.sum(axis=(0, 1))
        da = (
            dq @ params[pre + "wq"].T
            + dk @ params[pre + "wk"].T
            + dv @ params[pre + "wv"].T
        )
        # attn_norm
        dx_attn_norm, grads[pre + "attn_norm"] = rmsnorm_bwd(
            da, c["attn_norm"], params[pre + "attn_norm"]
        )
        dx = dx_in + dx_attn_norm

    # Token embeddings: scatter-add dx into each token's row.
    dtok_emb = np.zeros_like(params["tok_emb"])
    np.add.at(dtok_emb, ids.reshape(-1), dx.reshape(-1, D_MODEL))
    grads["tok_emb"] = dtok_emb
    return grads


def loss_and_grads(
    params: dict[str, np.ndarray], ids: np.ndarray, targets: np.ndarray
):
    """Forward + cross-entropy + backward.  Returns (loss, grads)."""
    _, loss, cache = forward(params, ids, targets, need_cache=True)
    assert loss is not None and cache is not None
    probs = cache["probs"]
    dlogits = probs.copy()
    N = ids.size
    dlogits.reshape(-1, VOCAB_SIZE)[np.arange(N), targets.reshape(-1)] -= 1.0
    dlogits /= N
    grads = backward(params, cache, dlogits)
    return loss, grads


# ---------------------------------------------------------------------------
# Gradient check: central finite differences in float64
# ---------------------------------------------------------------------------

def finite_difference_check(
    base_params: dict[str, np.ndarray],
    ids: np.ndarray,
    targets: np.ndarray,
    samples_per_array: int = 4,
    eps: float = 1e-5,
    seed: int = GRADCHECK_SEED,
):
    """Compare analytic gradients with central finite differences on every array.

    Runs on a float64 copy so the numerical derivative is clean.  Returns
    (max_rel_error, worst_entry, n_entries, n_arrays).  Relative error is
    |analytic - numeric| / max(|analytic| + |numeric|, 1e-12); entries where
    both values are below 1e-6 (near-zero noise floor) count as exact.
    """
    params = {k: v.astype(np.float64) for k, v in base_params.items()}
    _, analytic = loss_and_grads(params, ids, targets)
    assert set(analytic) == set(params), "backward pass must return every parameter array"
    rng = np.random.default_rng(seed)

    active_rows = {int(r) for r in np.unique(ids)}
    C = D_MODEL
    worst = 0.0
    worst_name = ""
    checked = 0

    for name in sorted(params):
        arr = params[name]
        grad = analytic[name]
        assert grad.shape == arr.shape, f"gradient shape mismatch for {name}"

        if name == "tok_emb":
            # Sample both rows the batch embeds and rows that receive no
            # gradient in this batch (their gradient is exactly zero).
            used = [
                int(r) * C + c
                for r in sorted(active_rows)
                for c in range(C)
                if abs(grad[int(r), c]) > 1e-8
            ]
            unused = [
                r * C + c
                for r in range(VOCAB_SIZE)
                if r not in active_rows
                for c in range(C)
                if abs(grad[r, c]) > 1e-8
            ]
            groups = [(used, 2), (unused, 2)]
        else:
            candidates = np.flatnonzero(np.abs(grad) > 1e-8).tolist()
            groups = [(candidates, samples_per_array)]

        flat_indices: list[int] = []
        for candidates, k in groups:
            if not candidates:
                # Untied embeddings: rows absent from the batch have exactly
                # zero gradient, so the "unused" group can legitimately be empty.
                if name == "tok_emb" and len(groups) > 1:
                    continue
                raise AssertionError(f"gradient check found no active entries for {name}")
            pick = rng.choice(len(candidates), size=min(k, len(candidates)), replace=False)
            flat_indices.extend(int(candidates[int(ci)]) for ci in pick)
        if not flat_indices:
            raise AssertionError(f"gradient check found no active entries for {name}")

        for flat_idx in flat_indices:
            idx = np.unravel_index(flat_idx, arr.shape)
            idx = tuple(int(i) for i in idx)
            orig = arr[idx]
            analytic_val = float(grad[idx])

            arr[idx] = orig + eps
            _, loss_plus, _ = forward(params, ids, targets, need_cache=False)
            arr[idx] = orig - eps
            _, loss_minus, _ = forward(params, ids, targets, need_cache=False)
            arr[idx] = orig

            numeric_val = (float(loss_plus) - float(loss_minus)) / (2.0 * eps)
            abs_err = abs(analytic_val - numeric_val)
            # Float64 round-off in the loss sets an absolute noise floor near
            # 1e-10.  Near-zero gradients (where two large terms cancel) are
            # therefore judged on absolute error, not a ratio of tiny numbers.
            if abs(analytic_val) < 1e-6 and abs(numeric_val) < 1e-6:
                rel = 0.0
            else:
                rel = abs_err / max(
                    1e-12, abs(analytic_val) + abs(numeric_val)
                )
            if rel > worst:
                worst = rel
                worst_name = f"{name}{idx}"
            checked += 1

    return worst, worst_name, checked, len(params)


# ---------------------------------------------------------------------------
# Data, evaluation, optimizer, sampling
# ---------------------------------------------------------------------------

def make_dataset(corpus: str) -> np.ndarray:
    return np.frombuffer(corpus.encode("utf-8"), dtype=np.uint8).astype(np.int64)


def sample_windows(data: np.ndarray, rng: np.random.Generator, batch_size: int, block_size: int = BLOCK_SIZE):
    """Sample (x, y) pairs of shape (B, T); y is x shifted one byte left."""
    n = data.shape[0]
    starts = rng.integers(0, n - block_size, size=batch_size)
    offsets = starts[:, None] + np.arange(block_size + 1)[None, :]
    seq = data[offsets]  # (B, T + 1)
    return seq[:, :-1].copy(), seq[:, 1:].copy()


def eval_loss(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> float:
    _, loss, _ = forward(params, x, y, need_cache=False)
    assert loss is not None
    return float(loss)


def lr_at(step: int, total_steps: int) -> float:
    """Linear warmup, then cosine decay to MIN_LR_RATIO * PEAK_LR."""
    warmup_steps = min(WARMUP_STEPS, max(1, total_steps // 10))
    if step <= warmup_steps:
        return PEAK_LR * step / warmup_steps
    min_lr = PEAK_LR * MIN_LR_RATIO
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (PEAK_LR - min_lr) * (1.0 + math.cos(math.pi * progress))


def adamw_step(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    m: dict[str, np.ndarray],
    v: dict[str, np.ndarray],
    step: int,
    lr: float,
) -> float:
    """One global-norm-clipped AdamW step.  Returns the pre-clip grad norm."""
    sq_norm = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
    grad_norm = math.sqrt(sq_norm)
    scale = GRAD_CLIP / grad_norm if grad_norm > GRAD_CLIP else 1.0

    bias_correct1 = 1.0 - ADAM_BETA1 ** step
    bias_correct2 = 1.0 - ADAM_BETA2 ** step

    for name, param in params.items():
        g = grads[name]
        if scale != 1.0:
            g = g * scale
        # Decoupled weight decay is applied directly to the parameter, not
        # added to the gradient; Adam's moments only see the loss gradient.
        m_k = m[name]
        v_k = v[name]
        m_k *= ADAM_BETA1
        m_k += (1.0 - ADAM_BETA1) * g
        v_k *= ADAM_BETA2
        v_k += (1.0 - ADAM_BETA2) * (g * g)
        m_hat = m_k / bias_correct1
        v_hat = v_k / bias_correct2
        param -= lr * (m_hat / (np.sqrt(v_hat) + ADAM_EPS) + WEIGHT_DECAY * param)
    return grad_norm


def readable_bytes(raw: bytes) -> str:
    """Decode bytes for display: keep printable text and newlines, hide junk."""
    text = raw.decode("utf-8", errors="replace")
    out = []
    for ch in text:
        if ch in "\n\t" or ch.isprintable():
            out.append(ch)
        else:
            out.append("·")
    return "".join(out)


def generate_sample(
    params: dict[str, np.ndarray],
    prompt: str = PROMPT,
    n_new: int = SAMPLE_NEW_BYTES,
    temperature: float = SAMPLE_TEMPERATURE,
    top_k: int = SAMPLE_TOP_K,
    seed: int = SAMPLE_SEED,
) -> str:
    """Deterministic temperature + top-k byte sampling from the prompt."""
    rng = np.random.default_rng(seed)
    ids = list(prompt.encode("utf-8"))
    for _ in range(n_new):
        context = np.asarray(ids[-BLOCK_SIZE:], dtype=np.int64)[None, :]
        logits, _, _ = forward(params, context, None, need_cache=False)
        last = logits[0, -1].astype(np.float64) / temperature
        # Keep the top-k bytes sorted from most to least likely before drawing,
        # so the random draw never depends on argpartition's internal order.
        kth = np.argpartition(last, -top_k)[-top_k:]
        kth = kth[np.argsort(-last[kth], kind="stable")]
        z = last[kth] - last[kth].max()
        p = np.exp(z)
        p /= p.sum()
        chosen = int(kth[rng.choice(top_k, p=p)])
        ids.append(chosen)
    return readable_bytes(bytes(ids))


def compute_next_token(params: dict[str, np.ndarray], prompt: str = PROMPT):
    """Score each multi-byte candidate by its teacher-forced sequence log-prob.

    For every candidate we run one real forward pass over prompt + candidate,
    sum the log-softmax probabilities of the candidate's own bytes, then turn
    those six sequence log-probabilities into logits and a 6-way softmax.
    """
    prompt_ids = list(prompt.encode("utf-8"))
    logits_out: list[float] = []
    for cand in NEXT_TOKEN_CANDIDATES:
        cand_ids = list(cand.encode("utf-8"))
        ids = np.asarray(prompt_ids + cand_ids, dtype=np.int64)[None, :]
        logits, _, _ = forward(params, ids, None, need_cache=False)
        total = 0.0
        start = len(prompt_ids)
        for j in range(start, start + len(cand_ids)):
            row = logits[0, j - 1].astype(np.float64)
            row = row - row.max()
            log_z = float(np.log(np.exp(row).sum()))
            total += float(row[cand_ids[j - start]] - log_z)
        logits_out.append(total)
    arr = np.asarray(logits_out, dtype=np.float64)
    z = np.exp(arr - arr.max())
    probs = z / z.sum()
    return {
        "candidates": list(NEXT_TOKEN_CANDIDATES),
        "logits": [round(float(x), 6) for x in arr],
        "probs": [round(float(p), 6) for p in probs],
    }


def checkpoint_steps_for(total_steps: int) -> list[int]:
    # The smoke run has too few steps for 10% granularity; keep it readable.
    if total_steps <= 40:
        fractions = (0.0, 0.25, 0.50, 0.75, 1.0)
    else:
        fractions = CHECKPOINT_FRACTIONS
    return sorted({0, total_steps, *(int(round(total_steps * f)) for f in fractions)})


# ---------------------------------------------------------------------------
# Main training run
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    smoke = os.environ.get("TINY_LAB_SMOKE", "").lower() in ("1", "true", "yes")
    out_override = os.environ.get("TINY_LAB_OUT", "")
    out_path = Path(out_override) if out_override else (
        Path(__file__).resolve().parents[1] / "src" / "qwen" / "lab" / "tinyRun.json"
    )

    steps = 24 if smoke else STEPS
    loss_every = 4 if smoke else LOSS_EVERY
    sample_new_bytes = 40 if smoke else SAMPLE_NEW_BYTES
    cp_steps = checkpoint_steps_for(steps)
    cp_set = set(cp_steps)

    assert (
        VOCAB_SIZE,
        BLOCK_SIZE,
        D_MODEL,
        N_LAYERS,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        GROUP_SIZE,
        HIDDEN_SIZE,
        ROPE_THETA,
        RMS_NORM_EPS,
    ) == (256, 64, 64, 2, 4, 2, 16, 2, 176, 1000000.0, 1e-6), (
        "model constants must match the Tiny Qwen course spec"
    )

    raw_corpus = CORPUS.encode("utf-8")
    assert 800 <= len(raw_corpus) <= 1800, f"corpus length {len(raw_corpus)} outside 800..1800"
    assert PROMPT in CORPUS, "prompt must occur in the corpus"
    assert TARGET_COMPLETION in CORPUS, "target completion must occur in the corpus"
    data = make_dataset(CORPUS)
    assert data.min() >= 0 and data.max() < VOCAB_SIZE

    params = init_params()
    n_params = count_params(params)
    assert n_params == EXPECTED_PARAMS, f"expected {EXPECTED_PARAMS} params, got {n_params}"

    print("Tiny Qwen lab")
    print(
        f"  config: vocab={VOCAB_SIZE}, block={BLOCK_SIZE}, d_model={D_MODEL}, "
        f"layers={N_LAYERS}, q_heads={N_HEADS}, kv_heads={N_KV_HEADS}, "
        f"head_dim={HEAD_DIM}, swiglu={HIDDEN_SIZE}, rope_theta={ROPE_THETA:.0f}, "
        f"eps={RMS_NORM_EPS:g}, qkv_bias=True"
    )
    print(
        f"  params: {n_params:,} (expected {EXPECTED_PARAMS:,})  "
        f"corpus: {len(raw_corpus)} bytes  steps: {steps}"
        + ("  [SMOKE]" if smoke else "")
    )

    # ---- 1. Gradient check on float64 copy, small batch --------------------
    gc_rng = np.random.default_rng(GRADCHECK_SEED + 1)
    gc_ids, gc_targets = sample_windows(data, gc_rng, batch_size=3, block_size=12)
    gc_start = time.perf_counter()
    worst, worst_name, checked, n_arrays = finite_difference_check(params, gc_ids, gc_targets)
    gc_elapsed = time.perf_counter() - gc_start
    gc_ok = worst < 1e-4
    print(
        f"[gradcheck] {'PASS' if gc_ok else 'FAIL'}: max relative error = {worst:.3e} "
        f"({checked} entries across all {n_arrays} parameter arrays; worst {worst_name}; "
        f"float64, central diff h=1e-5, {gc_elapsed:.2f}s)"
    )
    if not gc_ok:
        raise RuntimeError(f"gradient check failed: max relative error {worst:.3e} at {worst_name}")

    # ---- 2. Fixed eval windows + deterministic training batches ------------
    eval_rng = np.random.default_rng(EVAL_SEED)
    eval_x, eval_y = sample_windows(data, eval_rng, batch_size=32)
    batch_rng = np.random.default_rng(BATCH_SEED)

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    loss_steps: list[list[float | int]] = []
    checkpoints: list[dict] = []

    def evaluate_and_record(step: int) -> float:
        loss = eval_loss(params, eval_x, eval_y)
        loss_r = round(loss, 6)
        loss_steps.append([step, loss_r])
        if step in cp_set:
            sample = generate_sample(
                params,
                prompt=PROMPT,
                n_new=sample_new_bytes,
                temperature=SAMPLE_TEMPERATURE,
                top_k=SAMPLE_TOP_K,
                seed=SAMPLE_SEED,
            )
            checkpoints.append({"step": step, "loss": loss_r, "sample": sample})
        return loss

    print(f"[train] checkpoint steps: {cp_steps}; loss recorded every {loss_every} steps")
    loss0 = evaluate_and_record(0)
    print(f"[step    0/{steps}] eval loss {loss0:.4f}  (lr {0.0:.2e})")

    # ---- 3. Training loop --------------------------------------------------
    train_start = time.perf_counter()
    ev = loss0
    for step in range(1, steps + 1):
        x, y = sample_windows(data, batch_rng, BATCH_SIZE)
        loss, grads = loss_and_grads(params, x, y)
        lr = lr_at(step, steps)
        grad_norm = adamw_step(params, grads, m, v, step, lr)

        if step % loss_every == 0 or step in cp_set:
            ev = evaluate_and_record(step)
        if step % 100 == 0 or step == steps:
            now = time.perf_counter()
            elapsed = now - train_start
            ms_per_step = 1000.0 * elapsed / step
            print(
                f"[step {step:4d}/{steps}] eval loss {ev:.4f}  train loss {loss:.4f}  "
                f"lr {lr:.2e}  |g| {grad_norm:.2f}  {ms_per_step:.1f} ms/step  "
                f"elapsed {elapsed:.1f}s"
            )

    train_elapsed = time.perf_counter() - train_start
    assert checkpoints and checkpoints[-1]["step"] == steps, "missing final checkpoint"
    assert [c["step"] for c in checkpoints] == cp_steps, "checkpoint mismatch"
    assert [s for s, _ in loss_steps] == sorted(s for s, _ in loss_steps), "loss steps out of order"
    final_loss = loss_steps[-1][1]
    assert final_loss == checkpoints[-1]["loss"], "final loss must match last checkpoint"
    final_sample = checkpoints[-1]["sample"]

    # ---- 4. Reference next-token distribution at the final model -----------
    next_token = compute_next_token(params, PROMPT)
    assert abs(sum(next_token["probs"]) - 1.0) < 1e-4, "candidate probs must sum to 1"
    if not smoke:
        assert (
            next_token["candidates"][int(np.argmax(next_token["probs"]))] == " stall"
        ), "expected ' stall' to rank first"
        assert TARGET_COMPLETION in final_sample, (
            "final sample must contain the learned prompt completion"
        )

    # ---- 5. Console summary ------------------------------------------------
    print("")
    print(
        "Checkpoints (prompt + generated bytes; "
        f"temperature {SAMPLE_TEMPERATURE}, top-k {SAMPLE_TOP_K}, seed fixed):"
    )
    for cp in checkpoints:
        print(f"  step {cp['step']:4d}  loss {cp['loss']:.4f}")
        for line in cp["sample"].split("\n"):
            print(f"    | {line}")
    print("")
    print(f"Final loss: {final_loss:.6f}")
    print(f"Step timing: {1000.0 * train_elapsed / steps:.1f} ms/step avg, training {train_elapsed:.2f}s")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")
    print("Next-token candidate log-probs for prompt " + repr(PROMPT) + ":")
    for cand, logit, prob in zip(
        next_token["candidates"], next_token["logits"], next_token["probs"]
    ):
        print(f"  {cand!r:10s}  logit {logit:9.4f}  prob {prob:.6f}")
    print("")

    # ---- 6. Write JSON -----------------------------------------------------
    run = {
        "config": {
            "vocab_size": VOCAB_SIZE,
            "block_size": BLOCK_SIZE,
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "n_kv_heads": N_KV_HEADS,
            "hidden_size": HIDDEN_SIZE,
            "rope_theta": int(ROPE_THETA),
            "eps": RMS_NORM_EPS,
            "params": n_params,
            "steps": STEPS,
            "peak_lr": PEAK_LR,
            "qkv_bias": True,
        },
        "corpus": CORPUS,
        "prompt": PROMPT,
        "loss_steps": loss_steps,
        "checkpoints": checkpoints,
        "final_loss": final_loss,
        "next_token": next_token,
    }

    if smoke and not out_override:
        print("Smoke run complete (no JSON written; set TINY_LAB_OUT to write one).")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
