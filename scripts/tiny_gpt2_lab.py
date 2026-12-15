#!/usr/bin/env python3
"""Tiny GPT-2 lab run for "Re-building GPT-2 from scratch".

A complete GPT-2 forward pass, manual backward pass, AdamW optimizer and
sampler in Python + NumPy only.  No deep-learning or autograd libraries.

Run the full lab (writes src/gpt2/lab/tinyRun.json):

    python3 scripts/tiny_gpt2_lab.py

Fast smoke run (does not overwrite the committed JSON):

    TINY_LAB_SMOKE=1 python3 scripts/tiny_gpt2_lab.py
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Tiny GPT-2 configuration (matches the course spec exactly)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 256          # raw UTF-8 bytes
BLOCK_SIZE = 64           # context length
N_EMBD = 64               # embedding width
N_HEAD = 4                # attention heads
HEAD_DIM = N_EMBD // N_HEAD  # 16
N_LAYER = 2               # transformer blocks
MLP_HIDDEN = 4 * N_EMBD   # 256
DROPOUT = 0.0
LN_EPS = 1e-5

EXPECTED_PARAMS = 120_576

# Training configuration
PEAK_LR = 3e-3
MIN_LR_RATIO = 0.1        # cosine decay floor = 10% of peak LR
WARMUP_STEPS = 40
WEIGHT_DECAY = 0.01
BATCH_SIZE = 16
STEPS = 800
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

# Sampling
PROMPT = "the cat sat on the"
SAMPLE_NEW_BYTES = 72
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_K = 20
NEXT_TOKEN_TOP_K = 8

# Checkpoints at 0%, 10%, 25%, 50%, 75%, 100% of training.
CHECKPOINT_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)

# A small, hand-written, public-domain-style story.  It is deliberately
# simple, with repeated phrases ("the cat sat on the mat") so a 120k-parameter
# byte model can visibly learn it in under a minute on a laptop CPU.
CORPUS = """the cat sat on the mat.
the cat sat on the mat and looked at the rain.
the mat was red and warm.
the cat was gray and small.
her name was Mabel.

Mabel lived in a small library.
the library had one long table, two green lamps, and a tall window.
every morning the librarian opened the door and said, "good morning, Mabel."
Mabel did not answer. she was a cat.
she walked to the window and sat on the red mat.

the cat sat on the mat and watched the children read.
the children read books about birds, boats, and the moon.
a boy read about a bird that could not sing.
a girl read about a boat that sailed to the moon.
Mabel listened to every page.

when the sun went down, the library grew quiet.
the librarian turned off the lamps and said, "good night, Mabel."
Mabel stayed on the mat.
the cat sat on the mat and closed her eyes.
the mat was warm, the library was still, and Mabel was home.
"""

# All parameters are float32.  The gradient check runs on a float64 copy.
DTYPE = np.float32
CAUSAL_MASK = np.triu(np.ones((BLOCK_SIZE, BLOCK_SIZE), dtype=bool), k=1)
SQRT_HEAD_DIM = math.sqrt(HEAD_DIM)
GELU_C = math.sqrt(2.0 / math.pi)
GELU_A = 0.044715


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def init_params(seed: int = INIT_SEED, dtype=DTYPE) -> dict[str, np.ndarray]:
    """GPT-2 style init: weights ~ N(0, 0.02), biases 0, LN gamma 1, beta 0."""
    rng = np.random.default_rng(seed)

    def normal(shape):
        return rng.normal(0.0, 0.02, size=shape).astype(dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    def zeros(n):
        return np.zeros(n, dtype=dtype)

    p: dict[str, np.ndarray] = {
        "wte": normal((VOCAB_SIZE, N_EMBD)),
        "wpe": normal((BLOCK_SIZE, N_EMBD)),
    }
    for layer in range(N_LAYER):
        pre = f"h{layer}."
        p[pre + "ln_1.g"] = ones(N_EMBD)
        p[pre + "ln_1.b"] = zeros(N_EMBD)
        p[pre + "attn.c_attn.w"] = normal((N_EMBD, 3 * N_EMBD))
        p[pre + "attn.c_attn.b"] = zeros(3 * N_EMBD)
        p[pre + "attn.c_proj.w"] = normal((N_EMBD, N_EMBD))
        p[pre + "attn.c_proj.b"] = zeros(N_EMBD)
        p[pre + "ln_2.g"] = ones(N_EMBD)
        p[pre + "ln_2.b"] = zeros(N_EMBD)
        p[pre + "mlp.c_fc.w"] = normal((N_EMBD, MLP_HIDDEN))
        p[pre + "mlp.c_fc.b"] = zeros(MLP_HIDDEN)
        p[pre + "mlp.c_proj.w"] = normal((MLP_HIDDEN, N_EMBD))
        p[pre + "mlp.c_proj.b"] = zeros(N_EMBD)
    p["ln_f.g"] = ones(N_EMBD)
    p["ln_f.b"] = zeros(N_EMBD)
    return p


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for v in params.values()))


# ---------------------------------------------------------------------------
# Building blocks: LayerNorm, GELU, causal multi-head attention, MLP
# ---------------------------------------------------------------------------

def layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray):
    """LayerNorm over the last axis.  Returns (y, cache)."""
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + LN_EPS)
    xhat = xc * rstd
    y = xhat * gamma + beta
    return y, (xhat, rstd)


def layernorm_bwd(dy: np.ndarray, cache, gamma: np.ndarray):
    """Backward for LayerNorm.  Returns (dx, dgamma, dbeta)."""
    xhat, rstd = cache
    axes = tuple(range(dy.ndim - 1))
    dgamma = (dy * xhat).sum(axis=axes)
    dbeta = dy.sum(axis=axes)
    dxhat = dy * gamma
    # The mean and variance both depend on x; these two subtractive terms are
    # the full derivative of that dependence.
    dx = rstd * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def gelu_fwd(h: np.ndarray):
    """GELU, tanh approximation (GPT-2).  Returns (y, cache)."""
    u = GELU_C * (h + GELU_A * h * h * h)
    t = np.tanh(u)
    y = 0.5 * h * (1.0 + t)
    return y, (h, t)


def gelu_bwd(dy: np.ndarray, cache):
    h, t = cache
    du_dh = GELU_C * (1.0 + 3.0 * GELU_A * h * h)
    dy_dh = 0.5 * (1.0 + t) + 0.5 * h * (1.0 - t * t) * du_dh
    return dy * dy_dh


# ---------------------------------------------------------------------------
# Full forward and manual backward pass
# ---------------------------------------------------------------------------

def forward(
    params: dict[str, np.ndarray],
    ids: np.ndarray,
    targets: np.ndarray | None = None,
    need_cache: bool = True,
):
    """Run Tiny GPT-2.

    ids: (B, T) int; targets: (B, T) int or None.
    Returns (logits, loss, cache).  logits is (B, T, vocab).
    """
    B, T = ids.shape
    if T > BLOCK_SIZE:
        raise ValueError(f"sequence length {T} exceeds block_size {BLOCK_SIZE}")
    mask = CAUSAL_MASK[:T, :T]

    # Token embedding + learned position embedding: (B, T, C)
    x = params["wte"][ids] + params["wpe"][:T]
    block_caches = []

    for layer in range(N_LAYER):
        pre = f"h{layer}."
        c_attn_w = params[pre + "attn.c_attn.w"]
        c_attn_b = params[pre + "attn.c_attn.b"]
        c_proj_w = params[pre + "attn.c_proj.w"]
        c_proj_b = params[pre + "attn.c_proj.b"]
        c_fc_w = params[pre + "mlp.c_fc.w"]
        c_fc_b = params[pre + "mlp.c_fc.b"]
        mlp_proj_w = params[pre + "mlp.c_proj.w"]
        mlp_proj_b = params[pre + "mlp.c_proj.b"]

        # Pre-LN causal self-attention
        a, ln1_cache = layernorm_fwd(x, params[pre + "ln_1.g"], params[pre + "ln_1.b"])
        qkv = a @ c_attn_w + c_attn_b  # (B, T, 3C)
        q, k, v = np.split(qkv, 3, axis=-1)

        # (B, nh, T, hd)
        qh = q.reshape(B, T, N_HEAD, HEAD_DIM).transpose(0, 2, 1, 3)
        kh = k.reshape(B, T, N_HEAD, HEAD_DIM).transpose(0, 2, 1, 3)
        vh = v.reshape(B, T, N_HEAD, HEAD_DIM).transpose(0, 2, 1, 3)

        scores = (qh @ kh.transpose(0, 1, 3, 2)) / SQRT_HEAD_DIM  # (B, nh, T, T)
        scores = np.where(mask, -1e10, scores)
        row_max = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - row_max)
        weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # (B, nh, T, T)

        yh = weights @ vh  # (B, nh, T, hd)
        y = yh.transpose(0, 2, 1, 3).reshape(B, T, N_EMBD)  # concatenate heads
        attn_out = y @ c_proj_w + c_proj_b  # (B, T, C)
        x_mid = x + attn_out

        # Pre-LN MLP
        b_ln, ln2_cache = layernorm_fwd(x_mid, params[pre + "ln_2.g"], params[pre + "ln_2.b"])
        h_pre = b_ln @ c_fc_w + c_fc_b  # (B, T, 4C)
        h_act, gelu_cache = gelu_fwd(h_pre)
        mlp_out = h_act @ mlp_proj_w + mlp_proj_b  # (B, T, C)
        x = x_mid + mlp_out

        if need_cache:
            block_caches.append(
                {
                    "ln1": ln1_cache,
                    "a": a,
                    "qh": qh,
                    "kh": kh,
                    "vh": vh,
                    "weights": weights,
                    "y": y,
                    "ln2": ln2_cache,
                    "b_ln": b_ln,
                    "h_pre": h_pre,
                    "gelu": gelu_cache,
                    "h_act": h_act,
                }
            )

    # Final LayerNorm and tied LM head (no bias on logits)
    xf, lnf_cache = layernorm_fwd(x, params["ln_f.g"], params["ln_f.b"])
    logits = xf @ params["wte"].T  # (B, T, vocab)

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
            "blocks": block_caches,
            "ln_f": lnf_cache,
            "xf": xf,
            "probs": probs,
        }
    return logits, loss, cache


def backward(params: dict[str, np.ndarray], cache: dict, dlogits: np.ndarray) -> dict[str, np.ndarray]:
    """Manual reverse pass for every parameter.  Returns grads keyed like params."""
    ids = cache["ids"]
    B, T = cache["B"], cache["T"]
    grads: dict[str, np.ndarray] = {}

    # Tied LM head: logits = xf @ wte.T
    flat_dlogits = dlogits.reshape(-1, VOCAB_SIZE)
    flat_xf = cache["xf"].reshape(-1, N_EMBD)
    dxf = dlogits @ params["wte"]                       # (B, T, C)
    dwte = flat_dlogits.T @ flat_xf                     # (V, C)

    # Final LayerNorm
    dx, grads["ln_f.g"], grads["ln_f.b"] = layernorm_bwd(
        dxf, cache["ln_f"], params["ln_f.g"]
    )

    # Blocks in reverse order
    for layer in reversed(range(N_LAYER)):
        pre = f"h{layer}."
        c = cache["blocks"][layer]

        # ---- MLP residual: x_out = x_mid + mlp_out ----
        dx_mid = dx.copy()
        dmlp_out = dx

        # mlp.c_proj: mlp_out = h_act @ W + b
        grads[pre + "mlp.c_proj.w"] = c["h_act"].reshape(-1, MLP_HIDDEN).T @ dmlp_out.reshape(-1, N_EMBD)
        grads[pre + "mlp.c_proj.b"] = dmlp_out.sum(axis=(0, 1))
        dh_act = dmlp_out @ params[pre + "mlp.c_proj.w"].T
        # GELU
        dh_pre = gelu_bwd(dh_act, c["gelu"])
        # mlp.c_fc: h_pre = b_ln @ W + b
        grads[pre + "mlp.c_fc.w"] = c["b_ln"].reshape(-1, N_EMBD).T @ dh_pre.reshape(-1, MLP_HIDDEN)
        grads[pre + "mlp.c_fc.b"] = dh_pre.sum(axis=(0, 1))
        db_ln = dh_pre @ params[pre + "mlp.c_fc.w"].T
        # ln_2
        dx_ln2, grads[pre + "ln_2.g"], grads[pre + "ln_2.b"] = layernorm_bwd(
            db_ln, c["ln2"], params[pre + "ln_2.g"]
        )
        dx_mid += dx_ln2

        # ---- Attention residual: x_mid = x_in + attn_out ----
        dx_in = dx_mid.copy()
        dattn_out = dx_mid

        # attn.c_proj: attn_out = y @ W + b
        grads[pre + "attn.c_proj.w"] = c["y"].reshape(-1, N_EMBD).T @ dattn_out.reshape(-1, N_EMBD)
        grads[pre + "attn.c_proj.b"] = dattn_out.sum(axis=(0, 1))
        dy = dattn_out @ params[pre + "attn.c_proj.w"].T
        dyh = dy.reshape(B, T, N_HEAD, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, nh, T, hd)

        # yh = weights @ vh, weights = softmax(masked scores)
        weights = c["weights"]
        dweights = dyh @ c["vh"].transpose(0, 1, 3, 2)          # (B, nh, T, T)
        dvh = weights.transpose(0, 1, 3, 2) @ dyh               # (B, nh, T, hd)
        # Softmax backward.  Masked entries have weights == 0, so their
        # gradient is zero automatically.
        dscores = weights * (dweights - (dweights * weights).sum(axis=-1, keepdims=True))
        dscores = dscores / SQRT_HEAD_DIM

        # scores = qh @ kh.T
        dqh = dscores @ c["kh"]                                 # (B, nh, T, hd)
        dkh = dscores.transpose(0, 1, 3, 2) @ c["qh"]           # (B, nh, T, hd)
        dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, N_EMBD)
        dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, N_EMBD)
        dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, N_EMBD)
        dqkv = np.concatenate([dq, dk, dv], axis=-1)            # (B, T, 3C)

        # attn.c_attn: qkv = a @ W + b
        grads[pre + "attn.c_attn.w"] = c["a"].reshape(-1, N_EMBD).T @ dqkv.reshape(-1, 3 * N_EMBD)
        grads[pre + "attn.c_attn.b"] = dqkv.sum(axis=(0, 1))
        da = dqkv @ params[pre + "attn.c_attn.w"].T
        # ln_1
        dx_ln1, grads[pre + "ln_1.g"], grads[pre + "ln_1.b"] = layernorm_bwd(
            da, c["ln1"], params[pre + "ln_1.g"]
        )
        dx = dx_in + dx_ln1

    # Embeddings: x = wte[ids] + wpe[:T]
    grads["wpe"] = np.zeros_like(params["wpe"], dtype=dx.dtype)
    grads["wpe"][:T] = dx.sum(axis=0)
    # Scatter-add token gradients; this adds to the tied-head gradient already
    # sitting in dwte.
    np.add.at(dwte, ids.reshape(-1), dx.reshape(-1, N_EMBD))
    grads["wte"] = dwte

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
    samples_per_array: int = 6,
    eps: float = 1e-5,
    seed: int = GRADCHECK_SEED,
):
    """Compare analytic gradients with central finite differences on every array.

    Runs on a float64 copy so the numerical derivative is clean.  Entries are
    sampled with nonzero gradient; for wte this covers both rows used by the
    batch (embedding scatter-add) and unused rows (pure tied-head gradient), and
    for wpe it covers positions used by the batch.  Returns
    (max_rel_error, worst_entry, n_entries, n_arrays).  Relative error is
    |analytic - numeric| / max(|analytic| + |numeric|, 1e-12).
    """
    params = {k: v.astype(np.float64) for k, v in base_params.items()}
    _, analytic = loss_and_grads(params, ids, targets)
    assert set(analytic) == set(params), "backward pass must return every parameter array"
    rng = np.random.default_rng(seed)

    active_rows = {int(r) for r in np.unique(ids)}
    T = ids.shape[1]
    worst = 0.0
    worst_name = ""
    checked = 0

    for name in sorted(params):
        arr = params[name]
        grad = analytic[name]
        assert grad.shape == arr.shape, f"gradient shape mismatch for {name}"
        C = arr.shape[-1]

        if name == "wte":
            # Sample half from rows the batch embeds and half from rows that
            # only receive the tied LM-head gradient.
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
            groups = [(used, 4), (unused, 4)]
        elif name == "wpe":
            # Positions >= T are not used by this batch and have zero gradient.
            cand = [
                pos * C + c
                for pos in range(T)
                for c in range(C)
                if abs(grad[pos, c]) > 1e-8
            ]
            groups = [(cand, samples_per_array)]
        else:
            groups = [(np.flatnonzero(np.abs(grad).ravel() > 1e-8).tolist(), samples_per_array)]

        flat_indices: list[int] = []
        for candidates, k in groups:
            if not candidates:
                if len(groups) == 1:
                    raise AssertionError(f"gradient check found no active entries for {name}")
                continue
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
            rel = abs(analytic_val - numeric_val) / max(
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
    """Linear warmup, then cosine decay to MIN_LR_RATIO * PEAK_LR.

    Full run: 40 warmup steps, then cosine from 3e-3 to 3e-4 over 800 steps.
    Warmup shrinks automatically for the short smoke run.
    """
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


def byte_label(b: int) -> str:
    """A JSON-safe display string for one vocabulary byte."""
    if 32 <= b < 127:
        return chr(b)
    return f"\\x{b:02x}"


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
    """Top-8 next-byte candidates and T=1 softmax from the final model."""
    ids = np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8).astype(np.int64)[None, :]
    logits, _, _ = forward(params, ids, None, need_cache=False)
    last = logits[0, -1].astype(np.float64)
    z = last - last.max()
    probs = np.exp(z)
    probs /= probs.sum()
    order = np.argsort(-last, kind="stable")[:NEXT_TOKEN_TOP_K]
    top = [
        {
            "byte": int(b),
            "text": byte_label(int(b)),
            "logit": round(float(last[b]), 6),
            "prob": round(float(probs[b]), 6),
        }
        for b in order
    ]
    return {
        "prompt": prompt,
        "temperature": 1.0,
        "top": top,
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
        Path(__file__).resolve().parents[1] / "src" / "gpt2" / "lab" / "tinyRun.json"
    )

    steps = 24 if smoke else STEPS
    loss_every = 4 if smoke else LOSS_EVERY
    sample_new_bytes = 40 if smoke else SAMPLE_NEW_BYTES
    cp_steps = checkpoint_steps_for(steps)
    cp_set = set(cp_steps)

    assert (VOCAB_SIZE, BLOCK_SIZE, N_EMBD, N_HEAD, HEAD_DIM, N_LAYER, MLP_HIDDEN, DROPOUT) == (
        256, 64, 64, 4, 16, 2, 256, 0.0
    ), "model constants must match the Tiny GPT-2 course spec"

    raw_corpus = CORPUS.encode("utf-8")
    assert 800 <= len(raw_corpus) <= 1600, f"corpus length {len(raw_corpus)} outside 800..1600"
    assert PROMPT in CORPUS, "prompt must occur in the corpus"
    data = make_dataset(CORPUS)
    assert data.min() >= 0 and data.max() < VOCAB_SIZE

    params = init_params()
    n_params = count_params(params)
    assert n_params == EXPECTED_PARAMS, f"expected {EXPECTED_PARAMS} params, got {n_params}"

    print("Tiny GPT-2 lab")
    print(
        f"  config: vocab={VOCAB_SIZE}, block={BLOCK_SIZE}, embd={N_EMBD}, "
        f"heads={N_HEAD}x{HEAD_DIM}, layers={N_LAYER}, mlp={MLP_HIDDEN}, dropout={DROPOUT}"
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
    final_loss = checkpoints[-1]["loss"]
    final_sample = checkpoints[-1]["sample"]

    # ---- 4. Reference next-token distribution at the final model -----------
    next_token = compute_next_token(params, PROMPT)

    # ---- 5. Console summary ------------------------------------------------
    print("")
    print("Checkpoints (prompt + generated bytes; temperature 0.8, top-k 20, seed fixed):")
    for cp in checkpoints:
        print(f"  step {cp['step']:4d}  loss {cp['loss']:.4f}")
        for line in cp["sample"].split("\n"):
            print(f"    | {line}")
    print("")
    print(f"Final loss: {final_loss:.6f}")
    print(f"Step timing: {1000.0 * train_elapsed / steps:.1f} ms/step avg, training {train_elapsed:.2f}s")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")
    print("Top next-byte candidates for prompt " + repr(PROMPT) + ":")
    for item in next_token["top"]:
        print(
            f"  byte {item['byte']:3d} {item['text']!r:6s}  logit {item['logit']:8.4f}  prob {item['prob']:.6f}"
        )
    print("")

    # ---- 6. Write JSON -----------------------------------------------------
    run = {
        "config": {
            "vocab_size": VOCAB_SIZE,
            "block_size": BLOCK_SIZE,
            "n_embd": N_EMBD,
            "n_head": N_HEAD,
            "n_layer": N_LAYER,
            "params": n_params,
            "peak_lr": PEAK_LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "steps": steps,
        },
        "corpus": CORPUS,
        "prompt": PROMPT,
        "loss_steps": loss_steps,
        "checkpoints": checkpoints,
        "final_loss": final_loss,
        "final_sample": final_sample,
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
