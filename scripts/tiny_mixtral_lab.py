#!/usr/bin/env python3
"""Tiny Mixtral lab run for "Re-building Mixtral from scratch".

A complete Tiny Mixtral sparse Mixture-of-Experts language model forward pass,
manual backward pass, AdamW optimizer and greedy sampler in Python + NumPy
only (no deep-learning, autograd or algorithm libraries).

Architecture (matches the course spec exactly):
  - byte-level vocab (256), block_size 64, d_model 64, 2 decoder layers
  - shared causal GQA attention: 4 query heads, 2 KV heads (group size 2),
    head_dim 16, RoPE (theta = 1e6); q/k/v/o projections without biases
  - RMSNorm before attention and before the MoE block (weight only, eps 1e-5)
  - sparse MoE FFN per layer: 8 SwiGLU experts (hidden_size 64), no biases,
    router weight (64 x 8) without bias; each token routes to its top-2
    experts and the gate weights are softmax over ONLY those two selected
    router logits (sum to 1)
  - untied LM head; total params 255,296; active params per token 107,840
    (total minus the 6 unrouted experts per layer)
  - training adds the standard Switch/Mixtral load-balancing auxiliary loss
    (alpha * E * sum_e f_e * P_e) so all 8 experts stay in use; reported
    losses are the pure next-byte cross-entropy on fixed eval windows.

Backward pass: full manual backpropagation through every operation -- expert
SwiGLU outputs and weights, gate weights, top-2 softmax router logits (plus
the auxiliary load-balancing gradient), residual adds, GQA attention,
RMSNorm, RoPE, token embedding scatter-add, final RMSNorm and the untied
LM head.  A float64 central finite-difference gradient check verifies every
parameter array before training.  No gradients are approximated or skipped.

Because the vocabulary is raw bytes, the 6 next-token candidates
(" station", " harbor", ...) are multi-byte strings.  Each candidate's logit
is its true sequence log-probability under the trained model,
sum_i log P(c_i | prompt, c_<i); probs are softmax over the 6 candidate
logits.

expert_load counts raw top-2 router assignments per expert summed across both
layers for the most recent training batch (B*T tokens * 2 layers * top_k 2 =
B*T*4 assignments); step 0 uses a fixed probe batch of the same shape.

Run the full lab (writes src/mixtral/lab/tinyRun.json):

    python3 scripts/tiny_mixtral_lab.py

Fast smoke run (does not overwrite the committed JSON):

    TINY_LAB_SMOKE=1 python3 scripts/tiny_mixtral_lab.py
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Tiny Mixtral configuration (matches the course spec exactly)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 256            # raw UTF-8 bytes
BLOCK_SIZE = 64             # context length
D_MODEL = 64                # embedding / residual width
N_LAYERS = 2                # decoder layers
N_HEADS = 4                 # query heads
N_KV_HEADS = 2              # key/value heads (GQA group size = 2)
HEAD_DIM = 16               # D_MODEL // N_HEADS
GROUP_SIZE = N_HEADS // N_KV_HEADS  # 2
HIDDEN_SIZE = 64            # per-expert SwiGLU hidden width
NUM_EXPERTS = 8             # experts per layer
TOP_K = 2                   # experts routed per token per layer
ROPE_THETA = 1_000_000.0
RMS_NORM_EPS = 1e-5
UNTIED_HEAD = True
NO_BIASES = True

EXPECTED_PARAMS = 255_296
EXPECTED_ACTIVE_PARAMS = 107_840

# Training configuration
PEAK_LR = 3.5e-3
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
AUX_ALPHA = 0.02            # load-balancing auxiliary loss coefficient

# Deterministic seeds
INIT_SEED = 1337
GRADCHECK_SEED = 4242
BATCH_SEED = 2718
EVAL_SEED = 31415
PROBE_SEED = 16180
SAMPLE_SEED = 2024

# Sampling / evaluation
PROMPT = "the train pulled into the"
SAMPLE_NEW_BYTES = 56
NEXT_TOKEN_CANDIDATES = [" station", " harbor", " tunnel", " siding", " bridge", " clouds"]

# Checkpoints at 0%, 10%, 25%, 50%, 75%, 100% of training.
CHECKPOINT_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)

# A small, hand-written railway story.  It is deliberately simple and repeats
# "the train pulled into the station" many times so a 255k-parameter (108k
# active) byte-level Mixtral can visibly learn it in about a minute on a CPU.
# The alternative candidate words (harbor, tunnel, siding, bridge, clouds)
# also appear in other contexts so the routing and output head have to use
# the actual prompt context, not just word frequency.
CORPUS = """the train pulled into the station.
the train pulled into the station and stopped.
the train pulled into the station on time.
the train pulled into the station at dawn.
the train pulled into the station with a long sigh.
the slow train pulled into the station.
the night train pulled into the station.
the train pulled into the station, and the doors opened.
the train pulled into the station and the conductor stepped out.
the train pulled into the station while the rain fell.
the train pulled into the station under a gray sky.
the train pulled into the station. the platform was quiet.

Mira waited on the platform with a red lantern.
she watched the rails shine in the rain.
the train pulled into the station, and she smiled.
the conductor called every stop in a clear voice.
the porter carried a heavy bag to the last car.
a boy waved from the window.
the train pulled into the station once more before noon.

the boat drifted toward the harbor.
the train went through the tunnel.
the train waited on the siding.
the train crossed the iron bridge.
the clouds hung low over the hills.
the station clock struck seven.
the train pulled into the station at last.
everyone on the platform looked up.
the train pulled into the station, and the journey was over.
"""

# All parameters are float32.  The gradient check runs on a float64 copy.
DTYPE = np.float32
CAUSAL_MASK = np.triu(np.ones((BLOCK_SIZE, BLOCK_SIZE), dtype=bool), k=1)
SQRT_HEAD_DIM = math.sqrt(HEAD_DIM)

# RoPE tables: angles[pos, i] = pos / theta^(2i/head_dim), i = 0..head_dim/2-1.
# Kept in float64 and cast to the activation dtype when used.
_rope_inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
_rope_angles = np.outer(np.arange(BLOCK_SIZE, dtype=np.float64), _rope_inv_freq)
ROPE_COS = np.cos(_rope_angles)   # (BLOCK_SIZE, HEAD_DIM // 2)
ROPE_SIN = np.sin(_rope_angles)   # (BLOCK_SIZE, HEAD_DIM // 2)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def init_params(seed: int = INIT_SEED, dtype=DTYPE) -> dict[str, np.ndarray]:
    """Mixtral-style init: weights ~ N(0, 0.02), RMSNorm weights 1, no biases."""
    rng = np.random.default_rng(seed)

    def normal(shape):
        return rng.normal(0.0, 0.02, size=shape).astype(dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    p: dict[str, np.ndarray] = {
        "wte": normal((VOCAB_SIZE, D_MODEL)),
    }
    for layer in range(N_LAYERS):
        pre = f"h{layer}."
        p[pre + "attn_norm.w"] = ones(D_MODEL)
        p[pre + "attn.q_proj.w"] = normal((D_MODEL, N_HEADS * HEAD_DIM))
        p[pre + "attn.k_proj.w"] = normal((D_MODEL, N_KV_HEADS * HEAD_DIM))
        p[pre + "attn.v_proj.w"] = normal((D_MODEL, N_KV_HEADS * HEAD_DIM))
        p[pre + "attn.o_proj.w"] = normal((N_HEADS * HEAD_DIM, D_MODEL))
        p[pre + "ffn_norm.w"] = ones(D_MODEL)
        p[pre + "router.w"] = normal((D_MODEL, NUM_EXPERTS))
        for e in range(NUM_EXPERTS):
            p[pre + f"experts.{e}.w_gate"] = normal((D_MODEL, HIDDEN_SIZE))
            p[pre + f"experts.{e}.w_up"] = normal((D_MODEL, HIDDEN_SIZE))
            p[pre + f"experts.{e}.w_down"] = normal((HIDDEN_SIZE, D_MODEL))
    p["ln_f.w"] = ones(D_MODEL)
    p["lm_head.w"] = normal((VOCAB_SIZE, D_MODEL))  # untied, no bias
    return p


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for v in params.values()))


def count_active_params(params: dict[str, np.ndarray]) -> int:
    """Parameters touched by one token: everything except the unrouted experts."""
    expert_params = 3 * D_MODEL * HIDDEN_SIZE
    inactive = N_LAYERS * (NUM_EXPERTS - TOP_K) * expert_params
    return count_params(params) - inactive


# ---------------------------------------------------------------------------
# Building blocks: RMSNorm, RoPE, SwiGLU, causal GQA attention, sparse MoE
# ---------------------------------------------------------------------------

def rmsnorm_fwd(x: np.ndarray, w: np.ndarray):
    """RMSNorm over the last axis (weight only, no bias).  Returns (y, cache)."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(ms + RMS_NORM_EPS)
    xhat = x * rstd
    y = xhat * w
    return y, (xhat, rstd)


def rmsnorm_bwd(dy: np.ndarray, cache, w: np.ndarray):
    """Backward for RMSNorm.  Returns (dx, dw)."""
    xhat, rstd = cache
    axes = tuple(range(dy.ndim - 1))
    dw = (dy * xhat).sum(axis=axes)
    dxhat = dy * w
    # xhat = x / rms(x), so the gradient subtracts the radial component.
    dx = rstd * (dxhat - xhat * np.mean(dxhat * xhat, axis=-1, keepdims=True))
    return dx, dw


def rope_fwd(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate half of each head's features by position-dependent angles.

    x: (..., T, HEAD_DIM); cos/sin: (T, HEAD_DIM // 2).
    """
    half = HEAD_DIM // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def rope_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Transpose (inverse rotation) of the RoPE forward map."""
    half = HEAD_DIM // 2
    dy1 = dy[..., :half]
    dy2 = dy[..., half:]
    return np.concatenate([dy1 * cos + dy2 * sin, -dy1 * sin + dy2 * cos], axis=-1)


def silu_fwd(x: np.ndarray):
    sig = 1.0 / (1.0 + np.exp(-x))
    silu = x * sig
    return silu, sig


def swiglu_expert_fwd(a_e: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray):
    """One expert: down(silu(a @ W_gate) * (a @ W_up)).  Returns (out, cache)."""
    gp = a_e @ w_gate
    up = a_e @ w_up
    silu, sig = silu_fwd(gp)
    act = silu * up
    out = act @ w_down
    return out, (a_e, gp, sig, silu, up, act)


def softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Full forward and manual backward pass
# ---------------------------------------------------------------------------

def forward(
    params: dict[str, np.ndarray],
    ids: np.ndarray,
    targets: np.ndarray | None = None,
    need_cache: bool = True,
):
    """Run Tiny Mixtral.

    ids: (B, T) int; targets: (B, T) int or None.
    Returns (logits, ce_loss, aux_loss, cache).
      logits:   (B, T, vocab)
      ce_loss:  mean next-byte cross-entropy float or None if targets is None
      aux_loss: load-balancing auxiliary loss float
      cache:    dict for backward, or None when need_cache is False
    """
    B, T = ids.shape
    if T > BLOCK_SIZE:
        raise ValueError(f"sequence length {T} exceeds block_size {BLOCK_SIZE}")
    N = B * T
    mask = CAUSAL_MASK[:T, :T]

    x = params["wte"][ids]  # (B, T, D_MODEL); no learned position embedding (RoPE)
    cos = ROPE_COS[:T].astype(x.dtype, copy=False)
    sin = ROPE_SIN[:T].astype(x.dtype, copy=False)

    block_caches = []
    total_aux = 0.0

    for layer in range(N_LAYERS):
        pre = f"h{layer}."

        # ---- Pre-RMSNorm causal GQA attention with RoPE --------------------
        a_ln, norm1_cache = rmsnorm_fwd(x, params[pre + "attn_norm.w"])
        q = a_ln @ params[pre + "attn.q_proj.w"]   # (B, T, N_HEADS * HEAD_DIM)
        k = a_ln @ params[pre + "attn.k_proj.w"]   # (B, T, N_KV_HEADS * HEAD_DIM)
        v = a_ln @ params[pre + "attn.v_proj.w"]   # (B, T, N_KV_HEADS * HEAD_DIM)

        qh = q.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        kh = k.reshape(B, T, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        vh = v.reshape(B, T, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        qh_rot = rope_fwd(qh, cos, sin)            # (B, N_HEADS, T, HEAD_DIM)
        kh_rot = rope_fwd(kh, cos, sin)            # (B, N_KV_HEADS, T, HEAD_DIM)
        # GQA: each KV head is shared by GROUP_SIZE consecutive query heads.
        k_rep = np.repeat(kh_rot, GROUP_SIZE, axis=1)   # (B, N_HEADS, T, HEAD_DIM)
        v_rep = np.repeat(vh, GROUP_SIZE, axis=1)

        scores = (qh_rot @ k_rep.transpose(0, 1, 3, 2)) / SQRT_HEAD_DIM
        scores = np.where(mask, -1e10, scores)
        weights = softmax_last(scores)             # (B, N_HEADS, T, T)
        yh = weights @ v_rep                       # (B, N_HEADS, T, HEAD_DIM)
        y = yh.transpose(0, 2, 1, 3).reshape(B, T, N_HEADS * HEAD_DIM)
        attn_out = y @ params[pre + "attn.o_proj.w"]
        x_mid = x + attn_out

        # ---- Pre-RMSNorm sparse MoE (8 SwiGLU experts, top-2 routing) ------
        a_moe, norm2_cache = rmsnorm_fwd(x_mid, params[pre + "ffn_norm.w"])
        a_flat = a_moe.reshape(N, D_MODEL)
        router_logits = a_flat @ params[pre + "router.w"]   # (N, NUM_EXPERTS)

        # Top-2 selection per token (stable order: highest logit is slot 0).
        order = np.argsort(-router_logits, axis=1, kind="stable")
        top_idx = order[:, :TOP_K]                          # (N, TOP_K)
        sel_logits = np.take_along_axis(router_logits, top_idx, axis=1)
        gates = softmax_last(sel_logits)                    # softmax over only 2 logits

        y_flat = np.zeros((N, D_MODEL), dtype=x.dtype)
        expert_caches: list[dict | None] = [None] * NUM_EXPERTS
        for e in range(NUM_EXPERTS):
            tok_ids, slot_ids = np.nonzero(top_idx == e)
            if tok_ids.size == 0:
                continue
            a_e = a_flat[tok_ids]
            wg = params[pre + f"experts.{e}.w_gate"]
            wu = params[pre + f"experts.{e}.w_up"]
            wd = params[pre + f"experts.{e}.w_down"]
            out_e, exp_cache = swiglu_expert_fwd(a_e, wg, wu, wd)
            gate_e = gates[tok_ids, slot_ids]
            y_flat[tok_ids] += gate_e[:, None] * out_e
            if need_cache:
                expert_caches[e] = {
                    "tok": tok_ids,
                    "slot": slot_ids,
                    "gate": gate_e,
                    "out": out_e,
                    "cache": exp_cache,
                }

        # Load-balancing auxiliary loss (Switch/Mixtral style).  f_e is the
        # fraction of top-k assignments going to expert e, P_e is the mean
        # full-router softmax probability of expert e over the batch tokens.
        full_probs = softmax_last(router_logits)            # (N, NUM_EXPERTS)
        counts = np.bincount(top_idx.ravel(), minlength=NUM_EXPERTS).astype(x.dtype)
        f_frac = counts / (N * TOP_K)
        p_mean = full_probs.mean(axis=0)
        aux = AUX_ALPHA * NUM_EXPERTS * float(np.sum(f_frac * p_mean))
        total_aux += aux

        x = x_mid + y_flat.reshape(B, T, D_MODEL)

        if need_cache:
            block_caches.append(
                {
                    "a_ln": a_ln,
                    "norm1": norm1_cache,
                    "qh_rot": qh_rot,
                    "k_rep": k_rep,
                    "v_rep": v_rep,
                    "weights": weights,
                    "y": y,
                    "a_moe": a_moe,
                    "norm2": norm2_cache,
                    "top_idx": top_idx,
                    "gates": gates,
                    "expert_caches": expert_caches,
                    "full_probs": full_probs,
                    "f_frac": f_frac,
                    "cos": cos,
                    "sin": sin,
                }
            )

    # ---- Final RMSNorm and untied LM head (no bias) -----------------------
    xf, normf_cache = rmsnorm_fwd(x, params["ln_f.w"])
    logits = xf @ params["lm_head.w"].T                        # (B, T, vocab)

    ce_loss = None
    probs = None
    if targets is not None:
        flat_logits = logits.reshape(-1, VOCAB_SIZE)
        flat_targets = targets.reshape(-1)
        shifted = flat_logits - flat_logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        sum_exp = exp_logits.sum(axis=1, keepdims=True)
        rows = np.arange(flat_logits.shape[0])
        ce_loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[rows, flat_targets]))
        if need_cache:
            probs = (exp_logits / sum_exp).reshape(logits.shape)

    cache = None
    if need_cache:
        cache = {
            "ids": ids,
            "B": B,
            "T": T,
            "blocks": block_caches,
            "norm_f": normf_cache,
            "xf": xf,
            "probs": probs,
            "aux_loss": total_aux,
        }
    return logits, ce_loss, total_aux, cache


def backward(params: dict[str, np.ndarray], cache: dict, dlogits: np.ndarray) -> dict[str, np.ndarray]:
    """Manual reverse pass for every parameter (CE loss + auxiliary loss).

    dlogits is d(CE)/d(logits); the auxiliary loss gradient is injected
    directly into each layer's router logits below, since only the router
    depends on it.
    """
    ids = cache["ids"]
    B, T = cache["B"], cache["T"]
    N = B * T
    grads: dict[str, np.ndarray] = {}

    # Untied LM head: logits = xf @ lm_head.w.T
    flat_dlogits = dlogits.reshape(N, VOCAB_SIZE)
    flat_xf = cache["xf"].reshape(N, D_MODEL)
    dxf = dlogits @ params["lm_head.w"]                    # (B, T, D)
    grads["lm_head.w"] = flat_dlogits.T @ flat_xf          # (V, D)

    # Final RMSNorm
    dx, grads["ln_f.w"] = rmsnorm_bwd(dxf, cache["norm_f"], params["ln_f.w"])

    # Decoder layers in reverse order
    for layer in reversed(range(N_LAYERS)):
        pre = f"h{layer}."
        c = cache["blocks"][layer]

        # ---- MoE residual: x_out = x_mid + moe_out -------------------------
        dx_mid = dx.copy()
        dmoe = dx.reshape(N, D_MODEL)
        a_flat = c["a_moe"].reshape(N, D_MODEL)
        top_idx = c["top_idx"]
        gates = c["gates"]

        da_flat = np.zeros((N, D_MODEL), dtype=dx.dtype)
        d_sel = np.zeros((N, TOP_K), dtype=dx.dtype)

        for e in range(NUM_EXPERTS):
            wg = params[pre + f"experts.{e}.w_gate"]
            wu = params[pre + f"experts.{e}.w_up"]
            wd = params[pre + f"experts.{e}.w_down"]
            ec = c["expert_caches"][e]
            if ec is None:
                grads[pre + f"experts.{e}.w_gate"] = np.zeros_like(wg)
                grads[pre + f"experts.{e}.w_up"] = np.zeros_like(wu)
                grads[pre + f"experts.{e}.w_down"] = np.zeros_like(wd)
                continue

            tok = ec["tok"]
            slot = ec["slot"]
            out_e = ec["out"]
            a_e, gp, sig, silu, up, act = ec["cache"]

            dy_e = dmoe[tok]                               # (M, D)
            # Gate weight gradient: dL/dg_e = <dy_e, out_e>.
            d_sel[tok, slot] = np.sum(dy_e * out_e, axis=1)
            # Gradient into the expert output weighted by its gate.
            dout = dy_e * ec["gate"][:, None]              # (M, D)

            # Down projection: out_e = act @ w_down
            grads[pre + f"experts.{e}.w_down"] = act.T @ dout
            dact = dout @ wd.T
            # SwiGLU: act = silu(gp) * up, silu(x) = x * sigmoid(x)
            d_silu = dact * up
            d_up = dact * silu
            dsilu_dgp = sig * (1.0 + gp * (1.0 - sig))
            d_gp = d_silu * dsilu_dgp
            # Gate and up projections
            grads[pre + f"experts.{e}.w_gate"] = a_e.T @ d_gp
            grads[pre + f"experts.{e}.w_up"] = a_e.T @ d_up
            # Gradient into this token's MoE input from this expert
            da_flat[tok] += d_gp @ wg.T + d_up @ wu.T

        # Top-2 softmax backward: gates = softmax(sel_logits) over selected 2.
        dot = np.sum(gates * d_sel, axis=1, keepdims=True)
        dsel_logits = gates * (d_sel - dot)                # (N, TOP_K)
        d_router_logits = np.zeros((N, NUM_EXPERTS), dtype=dx.dtype)
        np.put_along_axis(d_router_logits, top_idx, dsel_logits, axis=1)

        # Auxiliary load-balancing loss gradient through full router softmax.
        # aux = alpha * E * sum_e f_e * P_e,  P_e = mean_t softmax(logits[t])_e
        # f_e is a discrete assignment count, treated as constant (standard).
        full_probs = c["full_probs"]
        normalizer = AUX_ALPHA * NUM_EXPERTS / N
        dP = normalizer * c["f_frac"]                      # (E,)
        d_router_logits += full_probs * (
            dP[None, :] - np.sum(full_probs * dP[None, :], axis=1, keepdims=True)
        )

        # Router linear: router_logits = a_flat @ router.w
        grads[pre + "router.w"] = a_flat.T @ d_router_logits
        da_flat += d_router_logits @ params[pre + "router.w"].T

        # MoE pre-RMSNorm
        dx_ln2, grads[pre + "ffn_norm.w"] = rmsnorm_bwd(
            da_flat.reshape(B, T, D_MODEL), c["norm2"], params[pre + "ffn_norm.w"]
        )
        dx_mid += dx_ln2

        # ---- Attention residual: x_mid = x_in + attn_out -------------------
        dx_in = dx_mid.copy()
        dattn_out = dx_mid

        # Output projection: attn_out = y @ o_proj
        y_flat = c["y"].reshape(N, N_HEADS * HEAD_DIM)
        grads[pre + "attn.o_proj.w"] = y_flat.T @ dattn_out.reshape(N, D_MODEL)
        dy = dattn_out @ params[pre + "attn.o_proj.w"].T
        dyh = dy.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        # yh = weights @ v_rep; weights = softmax(masked scores)
        weights = c["weights"]
        dweights = dyh @ c["v_rep"].transpose(0, 1, 3, 2)          # (B, NH, T, T)
        dv_rep = weights.transpose(0, 1, 3, 2) @ dyh               # (B, NH, T, HD)
        dscores = weights * (dweights - np.sum(dweights * weights, axis=-1, keepdims=True))
        dscores = dscores / SQRT_HEAD_DIM

        # scores = qh_rot @ k_rep.T
        dqh_rot = dscores @ c["k_rep"]                             # (B, NH, T, HD)
        dkh_rot_rep = dscores.transpose(0, 1, 3, 2) @ c["qh_rot"]  # (B, NH, T, HD)

        # GQA backward: sum the repeated query-head grads back into each KV head.
        dkh_rot = dkh_rot_rep.reshape(B, N_KV_HEADS, GROUP_SIZE, T, HEAD_DIM).sum(axis=2)
        dvh = dv_rep.reshape(B, N_KV_HEADS, GROUP_SIZE, T, HEAD_DIM).sum(axis=2)

        # RoPE backward (inverse rotation)
        dqh = rope_bwd(dqh_rot, c["cos"], c["sin"])
        dkh = rope_bwd(dkh_rot, c["cos"], c["sin"])

        dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, N_HEADS * HEAD_DIM)
        dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, N_KV_HEADS * HEAD_DIM)
        dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, N_KV_HEADS * HEAD_DIM)

        a_ln_flat = c["a_ln"].reshape(N, D_MODEL)
        grads[pre + "attn.q_proj.w"] = a_ln_flat.T @ dq.reshape(N, N_HEADS * HEAD_DIM)
        grads[pre + "attn.k_proj.w"] = a_ln_flat.T @ dk.reshape(N, N_KV_HEADS * HEAD_DIM)
        grads[pre + "attn.v_proj.w"] = a_ln_flat.T @ dv.reshape(N, N_KV_HEADS * HEAD_DIM)

        da = (
            dq @ params[pre + "attn.q_proj.w"].T
            + dk @ params[pre + "attn.k_proj.w"].T
            + dv @ params[pre + "attn.v_proj.w"].T
        )
        # Attention pre-RMSNorm
        dx_ln1, grads[pre + "attn_norm.w"] = rmsnorm_bwd(
            da, c["norm1"], params[pre + "attn_norm.w"]
        )
        dx = dx_in + dx_ln1

    # Token embedding scatter-add (no separate position embedding: RoPE is used).
    grads["wte"] = np.zeros_like(params["wte"])
    np.add.at(grads["wte"], ids.reshape(-1), dx.reshape(N, D_MODEL))
    return grads


def loss_and_grads(params: dict[str, np.ndarray], ids: np.ndarray, targets: np.ndarray):
    """Forward + cross-entropy + full manual backward.  Returns (ce_loss, grads)."""
    _, ce_loss, _, cache = forward(params, ids, targets, need_cache=True)
    assert ce_loss is not None and cache is not None
    probs = cache["probs"]
    dlogits = probs.copy()
    N = ids.size
    dlogits.reshape(-1, VOCAB_SIZE)[np.arange(N), targets.reshape(-1)] -= 1.0
    dlogits /= N
    grads = backward(params, cache, dlogits)
    return ce_loss, grads


# ---------------------------------------------------------------------------
# Gradient check: central finite differences in float64
# ---------------------------------------------------------------------------

def routing_signature(cache: dict) -> tuple[bytes, ...]:
    return tuple(c["top_idx"].tobytes() for c in cache["blocks"])


def finite_difference_check(
    base_params: dict[str, np.ndarray],
    ids: np.ndarray,
    targets: np.ndarray,
    samples_per_array: int = 6,
    eps: float = 1e-5,
    seed: int = GRADCHECK_SEED,
):
    """Compare analytic gradients with central finite differences on every array.

    Objective is CE loss + auxiliary load-balancing loss.  Runs on a float64
    copy so the numerical derivative is clean.  A perturbation that would flip
    a token's discrete top-2 expert selection is skipped (the function is not
    differentiable across routing boundaries); with eps=1e-5 and small logits
    this should not happen.  Returns
    (max_rel_error, worst_entry, n_checked, n_skipped, n_arrays).
    """
    params = {k: v.astype(np.float64) for k, v in base_params.items()}
    _, analytic = loss_and_grads(params, ids, targets)
    assert set(analytic) == set(params), "backward pass must return every parameter array"

    _, _, base_aux, base_cache = forward(params, ids, targets, need_cache=True)
    base_sig = routing_signature(base_cache)

    def objective() -> float:
        _, ce, aux, _ = forward(params, ids, targets, need_cache=False)
        assert ce is not None
        return float(ce) + float(aux)

    rng = np.random.default_rng(seed)
    active_rows = {int(r) for r in np.unique(ids)}
    worst = 0.0
    worst_name = ""
    checked = 0
    skipped = 0

    for name in sorted(params):
        arr = params[name]
        grad = analytic[name]
        assert grad.shape == arr.shape, f"gradient shape mismatch for {name}"

        if name == "wte":
            # Sample rows the batch embeds (embedding gradient only).
            cand = [
                int(r) * D_MODEL + cidx
                for r in sorted(active_rows)
                for cidx in range(D_MODEL)
                if abs(grad[int(r), cidx]) > 1e-8
            ]
        else:
            cand = np.flatnonzero(np.abs(grad).ravel() > 1e-8).tolist()
        if not cand:
            raise AssertionError(f"gradient check found no active entries for {name}")

        pick = rng.choice(len(cand), size=min(samples_per_array, len(cand)), replace=False)
        flat_indices = [int(cand[int(ci)]) for ci in pick]

        for flat_idx in flat_indices:
            idx = tuple(int(i) for i in np.unravel_index(flat_idx, arr.shape))
            orig = arr[idx]
            analytic_val = float(grad[idx])

            arr[idx] = orig + eps
            _, _, _, cache_plus = forward(params, ids, targets, need_cache=True)
            sig_plus = routing_signature(cache_plus)
            loss_plus = objective()

            arr[idx] = orig - eps
            _, _, _, cache_minus = forward(params, ids, targets, need_cache=True)
            sig_minus = routing_signature(cache_minus)
            loss_minus = objective()

            arr[idx] = orig

            if sig_plus != base_sig or sig_minus != base_sig:
                skipped += 1
                continue

            numeric_val = (loss_plus - loss_minus) / (2.0 * eps)
            rel = abs(analytic_val - numeric_val) / max(
                1e-12, abs(analytic_val) + abs(numeric_val)
            )
            if rel > worst:
                worst = rel
                worst_name = f"{name}{idx}"
            checked += 1

    return worst, worst_name, checked, skipped, len(params)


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
    _, ce_loss, _, _ = forward(params, x, y, need_cache=False)
    assert ce_loss is not None
    return float(ce_loss)


def expert_load_counts(params: dict[str, np.ndarray], ids: np.ndarray) -> list[int]:
    """Raw top-k assignment counts per expert summed across all layers."""
    _, _, _, cache = forward(params, ids, None, need_cache=True)
    counts = np.zeros(NUM_EXPERTS, dtype=np.int64)
    for c in cache["blocks"]:
        counts += np.bincount(c["top_idx"].ravel(), minlength=NUM_EXPERTS)
    return [int(v) for v in counts]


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
        # Decoupled weight decay on the parameter itself, not in the gradient.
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
) -> str:
    """Deterministic greedy byte completion from the prompt (argmax per byte)."""
    ids = list(prompt.encode("utf-8"))
    for _ in range(n_new):
        context = np.asarray(ids[-BLOCK_SIZE:], dtype=np.int64)[None, :]
        logits, _, _, _ = forward(params, context, None, need_cache=False)
        chosen = int(np.argmax(logits[0, -1]))
        ids.append(chosen)
    return readable_bytes(bytes(ids))


def compute_next_token(
    params: dict[str, np.ndarray],
    prompt: str = PROMPT,
    candidates: list[str] | None = None,
):
    """Score multi-byte candidates by true sequence log-probability.

    For each candidate c = (c_1, ..., c_m), logit(c) = sum_i log P(c_i | prompt,
    c_<i), computed with the trained byte-level model's forward pass.  Probs
    are the softmax over the six candidate logits (sum to 1).
    """
    if candidates is None:
        candidates = NEXT_TOKEN_CANDIDATES
    prompt_ids = np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8).astype(np.int64)
    p = prompt_ids.shape[0]
    logits_out: list[float] = []

    for cand in candidates:
        cand_ids = np.frombuffer(cand.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        if p + cand_ids.size > BLOCK_SIZE:
            raise ValueError(f"prompt + candidate {cand!r} exceeds block_size")
        ids = np.concatenate([prompt_ids, cand_ids])[None, :]
        logits, _, _, _ = forward(params, ids, None, need_cache=False)
        # Logits at positions p-1 .. p+m-2 predict candidate bytes c_1 .. c_m.
        pred = logits[0, p - 1 : p - 1 + cand_ids.size].astype(np.float64)
        shifted = pred - pred.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        lp = float(np.sum(log_probs[np.arange(cand_ids.size), cand_ids]))
        logits_out.append(lp)

    arr = np.asarray(logits_out, dtype=np.float64)
    probs = np.exp(arr - arr.max())
    probs /= probs.sum()
    return {
        "candidates": list(candidates),
        "logits": [round(float(v), 6) for v in arr],
        "probs": [round(float(v), 6) for v in probs],
    }


def checkpoint_steps_for(total_steps: int) -> list[int]:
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
        Path(__file__).resolve().parents[1] / "src" / "mixtral" / "lab" / "tinyRun.json"
    )

    steps = 24 if smoke else STEPS
    loss_every = 4 if smoke else LOSS_EVERY
    sample_new_bytes = 40 if smoke else SAMPLE_NEW_BYTES
    cp_steps = checkpoint_steps_for(steps)
    cp_set = set(cp_steps)

    assert (
        VOCAB_SIZE, BLOCK_SIZE, D_MODEL, N_LAYERS, N_HEADS, N_KV_HEADS,
        HEAD_DIM, HIDDEN_SIZE, NUM_EXPERTS, TOP_K, ROPE_THETA, RMS_NORM_EPS,
    ) == (256, 64, 64, 2, 4, 2, 16, 64, 8, 2, 1_000_000.0, 1e-5), (
        "model constants must match the Tiny Mixtral course spec"
    )
    assert N_HEADS * HEAD_DIM == D_MODEL and N_KV_HEADS * HEAD_DIM == 32
    assert UNTIED_HEAD and NO_BIASES

    raw_corpus = CORPUS.encode("utf-8")
    assert 800 <= len(raw_corpus) <= 1800, f"corpus length {len(raw_corpus)} outside 800..1800"
    assert PROMPT in CORPUS, "prompt must occur in the corpus"
    assert "the train pulled into the station" in CORPUS
    data = make_dataset(CORPUS)
    assert data.min() >= 0 and data.max() < VOCAB_SIZE

    params = init_params()
    n_params = count_params(params)
    n_active = count_active_params(params)
    assert n_params == EXPECTED_PARAMS, f"expected {EXPECTED_PARAMS} params, got {n_params}"
    assert n_active == EXPECTED_ACTIVE_PARAMS, (
        f"expected {EXPECTED_ACTIVE_PARAMS} active params, got {n_active}"
    )

    print("Tiny Mixtral lab")
    print(
        f"  config: vocab={VOCAB_SIZE}, block={BLOCK_SIZE}, d_model={D_MODEL}, "
        f"layers={N_LAYERS}, heads={N_HEADS} (kv={N_KV_HEADS}, head_dim={HEAD_DIM}), "
        f"experts={NUM_EXPERTS}, top_k={TOP_K}, expert_hidden={HIDDEN_SIZE}"
    )
    print(
        f"  params: {n_params:,} total, {n_active:,} active/token "
        f"(expected {EXPECTED_PARAMS:,} / {EXPECTED_ACTIVE_PARAMS:,})  "
        f"corpus: {len(raw_corpus)} bytes  steps: {steps}"
        + ("  [SMOKE]" if smoke else "")
    )

    # ---- 1. Gradient check on float64 copy, small batch --------------------
    gc_rng = np.random.default_rng(GRADCHECK_SEED + 1)
    gc_ids, gc_targets = sample_windows(data, gc_rng, batch_size=3, block_size=12)
    gc_start = time.perf_counter()
    worst, worst_name, checked, skipped, n_arrays = finite_difference_check(
        params, gc_ids, gc_targets
    )
    gc_elapsed = time.perf_counter() - gc_start
    gc_ok = worst < 1e-4
    print(
        f"[gradcheck] {'PASS' if gc_ok else 'FAIL'}: max relative error = {worst:.3e} "
        f"({checked} entries across all {n_arrays} parameter arrays, {skipped} skipped at "
        f"routing boundaries; float64, central diff h=1e-5, {gc_elapsed:.2f}s)"
    )
    if not gc_ok:
        raise RuntimeError(f"gradient check failed: max relative error {worst:.3e} at {worst_name}")

    # ---- 2. Fixed eval windows, probe batch, deterministic train batches ----
    eval_rng = np.random.default_rng(EVAL_SEED)
    eval_x, eval_y = sample_windows(data, eval_rng, batch_size=32)
    probe_rng = np.random.default_rng(PROBE_SEED)
    probe_x, _ = sample_windows(data, probe_rng, BATCH_SIZE)
    batch_rng = np.random.default_rng(BATCH_SEED)

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    loss_steps: list[list[float | int]] = []
    checkpoints: list[dict] = []

    def evaluate_and_record(step: int, load_ids: np.ndarray) -> float:
        loss = eval_loss(params, eval_x, eval_y)
        loss_r = round(loss, 6)
        loss_steps.append([step, loss_r])
        if step in cp_set:
            sample = generate_sample(params, prompt=PROMPT, n_new=sample_new_bytes)
            load = expert_load_counts(params, load_ids)
            checkpoints.append(
                {"step": step, "loss": loss_r, "sample": sample, "expert_load": load}
            )
        return loss

    print(f"[train] checkpoint steps: {cp_steps}; loss recorded every {loss_every} steps")
    loss0 = evaluate_and_record(0, probe_x)
    print(f"[step    0/{steps}] eval loss {loss0:.4f}  (lr {0.0:.2e})")

    # ---- 3. Training loop --------------------------------------------------
    train_start = time.perf_counter()
    ev = loss0
    grad_norm = 0.0
    lr = 0.0
    for step in range(1, steps + 1):
        x, y = sample_windows(data, batch_rng, BATCH_SIZE)
        ce_loss, grads = loss_and_grads(params, x, y)
        lr = lr_at(step, steps)
        grad_norm = adamw_step(params, grads, m, v, step, lr)

        if step % loss_every == 0 or step in cp_set:
            ev = evaluate_and_record(step, x)
        if step % 100 == 0 or step == steps:
            now = time.perf_counter()
            elapsed = now - train_start
            ms_per_step = 1000.0 * elapsed / step
            print(
                f"[step {step:4d}/{steps}] eval loss {ev:.4f}  train ce {ce_loss:.4f}  "
                f"lr {lr:.2e}  |g| {grad_norm:.2f}  {ms_per_step:.1f} ms/step  "
                f"elapsed {elapsed:.1f}s"
            )

    train_elapsed = time.perf_counter() - train_start
    assert checkpoints and checkpoints[-1]["step"] == steps, "missing final checkpoint"
    assert [c["step"] for c in checkpoints] == cp_steps, "checkpoint mismatch"
    assert [s for s, _ in loss_steps] == sorted(s for s, _ in loss_steps), "loss steps out of order"
    assert loss_steps[-1][1] == checkpoints[-1]["loss"], "final loss must match last checkpoint"
    final_loss = checkpoints[-1]["loss"]
    final_sample = checkpoints[-1]["sample"]
    final_load = checkpoints[-1]["expert_load"]
    expected_load_total = BATCH_SIZE * BLOCK_SIZE * N_LAYERS * TOP_K

    for cp in checkpoints:
        assert len(cp["expert_load"]) == NUM_EXPERTS
        assert all(isinstance(n, int) and n >= 0 for n in cp["expert_load"])
        assert sum(cp["expert_load"]) == expected_load_total, (
            f"checkpoint step {cp['step']} load sum {sum(cp['expert_load'])} != {expected_load_total}"
        )

    # ---- 4. Reference next-token distribution at the final model -----------
    next_token = compute_next_token(params, PROMPT)

    # ---- 5. Console summary ------------------------------------------------
    print("")
    print("Checkpoints (greedy byte completion from prompt):")
    for cp in checkpoints:
        print(f"  step {cp['step']:4d}  loss {cp['loss']:.4f}  expert_load {cp['expert_load']}")
        print(f"    | {cp['sample']}")
    print("")
    print(f"Final loss: {final_loss:.6f}")
    print(f"Final expert_load: {final_load} (sum {sum(final_load)})")
    print(f"Step timing: {1000.0 * train_elapsed / steps:.1f} ms/step avg, training {train_elapsed:.2f}s")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")
    print("Next-token candidates for prompt " + repr(PROMPT) + " (sequence log-probability):")
    for cand, logit, prob in zip(
        next_token["candidates"], next_token["logits"], next_token["probs"]
    ):
        print(f"  {cand!r:12s}  logit {logit:10.4f}  prob {prob:.6f}")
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
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "params": n_params,
            "active_params": n_active,
        },
        "corpus": CORPUS,
        "prompt": PROMPT,
        "loss_steps": loss_steps,
        "checkpoints": checkpoints,
        "final_loss": final_loss,
        "expert_load": final_load,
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
