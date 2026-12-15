#!/usr/bin/env python3
"""Tiny BERT lab run for "Re-building BERT" (Building LLM · Course 03).

A complete Tiny BERT forward pass (token + learned position + segment
embeddings, LayerNorm, 2 post-LN bidirectional encoder blocks with 4 heads,
GELU feed-forward, pooler + NSP head, MLM head with a tied decoder), a manual
backward pass, the real BERT masking recipe (15% selected, 80% [MASK] / 10%
random word / 10% unchanged, loss only at selected positions), and AdamW --
in Python + NumPy only.  No deep-learning or autograd libraries.

Vocabulary (260 tokens, matching the course spec): IDs 0-255 are a tiny
whole-word lexicon built from the corpus (exactly 256 distinct lowercase
words, standing in for BERT's WordPiece vocabulary so [MASK] predicts a word
directly), 256 [PAD], 257 [CLS], 258 [SEP], 259 [MASK].

The model total of 129,798 parameters includes the pooler (4,160) and NSP
head (130) just like BERT's pretraining parameter count.  This lab trains the
MLM objective only; the NSP head is wired into the forward pass but carries
zero gradient (it is counted, not trained).

Run the full lab (writes src/bert/lab/tinyRun.json):

    python3 scripts/tiny_bert_lab.py

Fast smoke run (does not overwrite the committed JSON):

    TINY_LAB_SMOKE=1 python3 scripts/tiny_bert_lab.py
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Tiny BERT configuration (matches the course spec exactly)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 260                  # 256 word slots + 4 specials
HIDDEN_SIZE = 64                  # embedding / hidden width
N_LAYERS = 2                      # post-LN encoder blocks
N_HEADS = 4                       # attention heads
HEAD_DIM = HIDDEN_SIZE // N_HEADS # 16
INTERMEDIATE_SIZE = 256           # FFN inner width
MAX_POSITION_EMBEDDINGS = 64      # learned position table
TYPE_VOCAB_SIZE = 2               # segment A / segment B embeddings
LN_EPS = 1e-5

PAD_ID = 256
CLS_ID = 257
SEP_ID = 258
MASK_ID = 259
SPECIAL_IDS = {PAD_ID, CLS_ID, SEP_ID, MASK_ID}
N_WORD_SLOTS = 256                # IDs 0..255
IGNORE_INDEX = -100

EXPECTED_PARAMS = 129_798

# Masking recipe
MASK_PROB = 0.15                  # select 15% of non-special word tokens
MASK_REPLACE_PROB = 0.80          # -> [MASK]
RANDOM_REPLACE_PROB = 0.10        # -> random in-vocabulary word
# remaining 0.10                   # -> unchanged

# Fixed-length single-sentence windows: [CLS] words [SEP] then [PAD] to 16.
SEQ_LEN = 16

# Training configuration
PEAK_LR = 3e-3
MIN_LR_RATIO = 0.1                # cosine decay floor = 10% of peak LR
WARMUP_STEPS = 30
WEIGHT_DECAY = 0.01
BATCH_SIZE = 16
STEPS = 1500
GRAD_CLIP = 1.0
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
LOSS_EVERY = 10
EVAL_SENTENCES = 32

# Deterministic seeds
INIT_SEED = 1337
GRADCHECK_SEED = 4242
BATCH_SEED = 2718
TRAIN_MASK_SEED = 1618
EVAL_SEED = 31415

# Checkpoints at 0%, 10%, 25%, 50%, 75%, 100% of training.
CHECKPOINT_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)

# The fill test: the model sees [CLS] the cat sat on the [MASK] [SEP] and
# should put "mat" at the [MASK] position.
FILL_MASKED = "the cat sat on the [MASK]"
FILL_TARGET = "mat"
FILL_CANDIDATES = ["mat", "rug", "floor", "sofa", "porch", "moon"]

# Checkpoint sample: one fixed training sentence with two words hidden.  The
# model's greedy predictions at the [MASK] positions give a readable "filled"
# line; by the end of training it should read "the cat sat on the mat and the
# dog slept on the rug".
SAMPLE_SENTENCE = "the cat sat on the mat and the dog slept on the rug"
SAMPLE_MASKED_WORDS = ("mat", "rug")

# A small, hand-written, public-domain-style story.  "the cat sat on the mat"
# is repeated and varied heavily so a 130k-parameter BERT can learn the fill
# test in under a minute on a laptop CPU.  Every lowercase word in the corpus
# fills one of the 256 word slots; all six fill-test candidates occur in
# natural contexts ("mat" 35 times after "sat on the").
CORPUS = """the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat.
the cat sat on the mat and looked at the rain.
the cat sat on the mat and watched the rain.
the cat sat on the mat and closed her eyes.
the cat sat on the mat and waited for the sun.
the cat sat on the mat and purred.
the cat sat on the mat near the window.
the cat sat on the mat by the door.
the cat sat on the mat in the morning.
the cat sat on the mat in the evening.
the cat sat on the mat every day.
the cat sat on the mat all afternoon.
the cat sat on the mat while the children read.
the cat sat on the mat and listened to the birds.
the cat sat on the mat and dreamed of the moon.
the cat sat on the mat and fell asleep.
the cat sat on the mat with a happy purr.
the cat sat on the mat beside the warm lamp.
the cat sat on the mat under the tall table.
the cat sat on the mat before dinner.
the cat sat on the mat after lunch.
the cat sat on the mat again.
the cat sat on the mat quietly.
the cat sat on the mat alone.
the cat sat on the mat and the dog slept on the rug.
the mat was red and warm.
the mat was soft and warm.
the mat lay beside the window.
the mat was near the door.
her name was Mabel.
Mabel lived in a small library.
the library had one long table, two green lamps, and a tall window.
every morning the librarian opened the door and said, "good morning, Mabel."
Mabel did not answer. she was a cat.
she walked to the window and sat on the red mat.
Mabel listened to every page.
when the sun went down, the library grew quiet.
the librarian turned off the lamps and said, "good night, Mabel."
Mabel stayed on the mat.
the cat sat on the mat and closed her eyes.
the mat was warm, the library was still, and Mabel was home.
the dog slept on the rug.
the dog ran in the park.
the dog chased a red ball.
the grey dog lay on the rug.
the rug was old and soft.
the cup fell on the floor.
the book fell on the floor.
the children played on the floor.
the toys lay on the floor.
the floor was cold and clean.
the cat slept on the sofa.
the man read on the sofa.
the girl sat on the sofa.
the sofa was soft and blue.
the cat walked to the porch.
the old man sat on the porch.
the porch was cool and quiet.
the rain fell on the porch.
the moon was bright and round.
the moon rose over the hill.
the cat looked at the moon.
the children watched the moon.
the boat sailed to the moon.
the moon shone on the water.
the children read books about birds, boats, and the moon.
a boy read about a bird that could not sing.
a girl read about a boat that sailed to the moon.
the sun was warm and bright.
the sky was blue and clear.
the wind blew through the trees.
the river ran past the town.
a fish swam in the river.
a bird sang in the tree.
the train went down the track.
the bell rang at noon.
we walked to the sea.
my brother has a little black hat.
my sister wears a yellow coat.
grandmother baked a sweet apple pie.
grandfather told a funny story.
we ate soup with bread and cheese.
mother poured milk into a white bowl.
father cut fresh fruit for supper.
the baby laughed at the silly clown.
the farmer fed the cows and sheep.
a thin fox hid behind the brown fence.
the horse jumped across the wide ditch.
a mouse crept into the tiny hole.
the owl flew above the dark woods.
five ducks paddled on the pond.
seven frogs croaked by the muddy bank.
the bee landed on a purple flower.
a spider spun a silver web.
the squirrel buried a nut under the oak.
winter brought snow and icy frost.
autumn leaves painted the yard gold.
spring melted the last patches of ice.
summer heat filled the dusty road.
the clock struck noon.
"""

# All parameters are float32.  The gradient check runs on a float64 copy.
DTYPE = np.float32
SQRT_HEAD_DIM = math.sqrt(HEAD_DIM)
GELU_C = math.sqrt(2.0 / math.pi)
GELU_A = 0.044715
WORD_RE = re.compile(r"[a-z']+")


# ---------------------------------------------------------------------------
# Vocabulary and tokenizer (lowercase whole-word lexicon)
# ---------------------------------------------------------------------------

def tokenize_words(text: str) -> list[str]:
    """Lowercase word tokenizer: runs of letters/apostrophes, punctuation dropped."""
    return WORD_RE.findall(text.lower())


SENTENCES = [tokenize_words(line) for line in CORPUS.splitlines() if line.strip()]
WORD_VOCAB = sorted({w for s in SENTENCES for w in s})
WORD_TO_ID = {w: i for i, w in enumerate(WORD_VOCAB)}
ID_TO_WORD = {i: w for i, w in enumerate(WORD_VOCAB)}
assert len(WORD_VOCAB) == N_WORD_SLOTS, (
    f"expected {N_WORD_SLOTS} distinct words to fill IDs 0..255, got {len(WORD_VOCAB)}"
)
assert max(len(s) for s in SENTENCES) + 2 <= SEQ_LEN, "sentence longer than window"
assert len(WORD_VOCAB) + 4 == VOCAB_SIZE

ID_TO_SPECIAL = {PAD_ID: "[PAD]", CLS_ID: "[CLS]", SEP_ID: "[SEP]", MASK_ID: "[MASK]"}


def decode_token(token_id: int) -> str:
    if token_id < N_WORD_SLOTS:
        return ID_TO_WORD[token_id]
    return ID_TO_SPECIAL[token_id]


def encode_text(text: str) -> list[int]:
    """Sentence -> [CLS] word ids [SEP] (no padding)."""
    return [CLS_ID] + [WORD_TO_ID[w] for w in tokenize_words(text)] + [SEP_ID]


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def init_params(seed: int = INIT_SEED, dtype=DTYPE) -> dict[str, np.ndarray]:
    """BERT-style init: weights ~ N(0, 0.02), biases 0, LN gamma 1, beta 0."""
    rng = np.random.default_rng(seed)

    def normal(shape):
        return rng.normal(0.0, 0.02, size=shape).astype(dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    def zeros(n):
        return np.zeros(n, dtype=dtype)

    p: dict[str, np.ndarray] = {
        "embeddings.word_embeddings.w": normal((VOCAB_SIZE, HIDDEN_SIZE)),
        "embeddings.position_embeddings.w": normal((MAX_POSITION_EMBEDDINGS, HIDDEN_SIZE)),
        "embeddings.token_type_embeddings.w": normal((TYPE_VOCAB_SIZE, HIDDEN_SIZE)),
        "embeddings.ln.g": ones(HIDDEN_SIZE),
        "embeddings.ln.b": zeros(HIDDEN_SIZE),
    }
    for layer in range(N_LAYERS):
        pre = f"h{layer}."
        for name in ("q", "k", "v", "out"):
            p[pre + f"attn.{name}.w"] = normal((HIDDEN_SIZE, HIDDEN_SIZE))
            p[pre + f"attn.{name}.b"] = zeros(HIDDEN_SIZE)
        p[pre + "attn.ln.g"] = ones(HIDDEN_SIZE)
        p[pre + "attn.ln.b"] = zeros(HIDDEN_SIZE)
        p[pre + "ffn.up.w"] = normal((HIDDEN_SIZE, INTERMEDIATE_SIZE))
        p[pre + "ffn.up.b"] = zeros(INTERMEDIATE_SIZE)
        p[pre + "ffn.down.w"] = normal((INTERMEDIATE_SIZE, HIDDEN_SIZE))
        p[pre + "ffn.down.b"] = zeros(HIDDEN_SIZE)
        p[pre + "ffn.ln.g"] = ones(HIDDEN_SIZE)
        p[pre + "ffn.ln.b"] = zeros(HIDDEN_SIZE)
    p["pooler.dense.w"] = normal((HIDDEN_SIZE, HIDDEN_SIZE))
    p["pooler.dense.b"] = zeros(HIDDEN_SIZE)
    p["mlm.transform.w"] = normal((HIDDEN_SIZE, HIDDEN_SIZE))
    p["mlm.transform.b"] = zeros(HIDDEN_SIZE)
    p["mlm.ln.g"] = ones(HIDDEN_SIZE)
    p["mlm.ln.b"] = zeros(HIDDEN_SIZE)
    # The decoder weight is tied to embeddings.word_embeddings.w; only its
    # vocab-sized bias lives here.
    p["mlm.decoder.b"] = zeros(VOCAB_SIZE)
    p["nsp.w"] = normal((HIDDEN_SIZE, 2))
    p["nsp.b"] = zeros(2)
    return p


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for v in params.values()))


# Heads wired into the forward pass but not trained by this MLM-only lab:
# pooler (4,160) + NSP classifier (130).  They still count toward the 129,798
# BERT pretraining total, exactly like an unused head in BERT's parameter count.
UNUSED_HEADS = {"pooler.dense.w", "pooler.dense.b", "nsp.w", "nsp.b"}

# Attention key biases are kept (they are part of BERT's 49,984 params/layer),
# but softmax is invariant to adding the same constant to every key, so their
# exact gradient is zero.  The backward pass computes it generally; the
# gradient check only asserts it is zero instead of finite-differencing it.
ZERO_GRAD_PARAMS = UNUSED_HEADS | {f"h{layer}.attn.k.b" for layer in range(N_LAYERS)}


# ---------------------------------------------------------------------------
# Building blocks: LayerNorm, GELU, bidirectional multi-head attention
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
    dx = rstd * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def gelu_fwd(h: np.ndarray):
    """GELU, tanh approximation (as in BERT/GPT-2).  Returns (y, cache)."""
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
    token_type_ids: np.ndarray | None = None,
    attention_mask: np.ndarray | None = None,
    targets: np.ndarray | None = None,
    need_cache: bool = True,
):
    """Run Tiny BERT.

    ids: (B, T) int; token_type_ids: (B, T) segments 0/1; attention_mask:
    (B, T) with 1 for real tokens and 0 for [PAD] keys; targets: (B, T) with
    IGNORE_INDEX (-100) at unselected positions or None.
    Returns (logits, loss, nsp_logits, cache).  logits is (B, T, vocab).
    """
    B, T = ids.shape
    if T > MAX_POSITION_EMBEDDINGS:
        raise ValueError(f"sequence length {T} exceeds {MAX_POSITION_EMBEDDINGS}")
    if token_type_ids is None:
        token_type_ids = np.zeros_like(ids)
    if attention_mask is None:
        attention_mask = np.ones_like(ids)
    # Padding mask: True at key positions that must not be attended to.
    key_mask = (attention_mask == 0)[:, None, None, :]  # (B, 1, 1, T)

    # Token + learned position + segment embeddings, summed, then LayerNorm.
    x = (
        params["embeddings.word_embeddings.w"][ids]
        + params["embeddings.position_embeddings.w"][:T][None, :, :]
        + params["embeddings.token_type_embeddings.w"][token_type_ids]
    )
    x, emb_ln_cache = layernorm_fwd(x, params["embeddings.ln.g"], params["embeddings.ln.b"])
    block_caches = []

    for layer in range(N_LAYERS):
        pre = f"h{layer}."

        # ---- Post-LN bidirectional multi-head self-attention ----
        x_in = x
        q = x_in @ params[pre + "attn.q.w"] + params[pre + "attn.q.b"]
        k = x_in @ params[pre + "attn.k.w"] + params[pre + "attn.k.b"]
        v = x_in @ params[pre + "attn.v.w"] + params[pre + "attn.v.b"]

        qh = q.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, nh, T, hd)
        kh = k.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        vh = v.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        scores = (qh @ kh.transpose(0, 1, 3, 2)) / SQRT_HEAD_DIM  # (B, nh, T, T)
        # No causal mask: every real token sees every other real token.
        scores = np.where(key_mask, -1e9, scores)
        row_max = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - row_max)
        weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # (B, nh, T, T)

        ctx_h = weights @ vh  # (B, nh, T, hd)
        ctx = ctx_h.transpose(0, 2, 1, 3).reshape(B, T, HIDDEN_SIZE)
        attn_out = ctx @ params[pre + "attn.out.w"] + params[pre + "attn.out.b"]
        x_mid, ln1_cache = layernorm_fwd(
            x_in + attn_out, params[pre + "attn.ln.g"], params[pre + "attn.ln.b"]
        )

        # ---- Post-LN GELU feed-forward: 64 -> 256 -> 64 ----
        h_pre = x_mid @ params[pre + "ffn.up.w"] + params[pre + "ffn.up.b"]
        h_act, gelu_cache = gelu_fwd(h_pre)
        ffn_out = h_act @ params[pre + "ffn.down.w"] + params[pre + "ffn.down.b"]
        x, ln2_cache = layernorm_fwd(
            x_mid + ffn_out, params[pre + "ffn.ln.g"], params[pre + "ffn.ln.b"]
        )

        if need_cache:
            block_caches.append(
                {
                    "x_in": x_in,
                    "qh": qh,
                    "kh": kh,
                    "vh": vh,
                    "weights": weights,
                    "ctx": ctx,
                    "ln1": ln1_cache,
                    "x_mid": x_mid,
                    "h_act": h_act,
                    "gelu": gelu_cache,
                    "ln2": ln2_cache,
                }
            )

    # ---- Pooler + NSP head (counted in params; unused by the MLM loss) ----
    first = x[:, 0]  # [CLS] hidden state
    pooled = np.tanh(first @ params["pooler.dense.w"] + params["pooler.dense.b"])
    nsp_logits = pooled @ params["nsp.w"] + params["nsp.b"]  # (B, 2)

    # ---- MLM head: dense 64->64, GELU, LayerNorm, decoder tied to word emb ----
    mlm_dense = x @ params["mlm.transform.w"] + params["mlm.transform.b"]
    mlm_act, mlm_gelu_cache = gelu_fwd(mlm_dense)
    mlm_h, mlm_ln_cache = layernorm_fwd(mlm_act, params["mlm.ln.g"], params["mlm.ln.b"])
    logits = mlm_h @ params["embeddings.word_embeddings.w"].T + params["mlm.decoder.b"]

    loss = None
    sel_probs = None
    valid_flat = None
    sel_targets = None
    if targets is not None:
        flat_logits = logits.reshape(-1, VOCAB_SIZE)
        flat_targets = targets.reshape(-1)
        valid_flat = flat_targets != IGNORE_INDEX
        if not np.any(valid_flat):
            raise ValueError("no masked positions selected")
        sel_logits = flat_logits[valid_flat]
        sel_targets = flat_targets[valid_flat]
        shifted = sel_logits - sel_logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        sum_exp = exp_logits.sum(axis=1, keepdims=True)
        rows = np.arange(sel_logits.shape[0])
        # Mean cross-entropy over the selected positions only.
        loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[rows, sel_targets]))
        if need_cache:
            sel_probs = exp_logits / sum_exp

    cache = None
    if need_cache:
        cache = {
            "ids": ids,
            "token_type_ids": token_type_ids,
            "B": B,
            "T": T,
            "emb_ln": emb_ln_cache,
            "blocks": block_caches,
            "enc_out": x,
            "mlm_ln": mlm_ln_cache,
            "mlm_gelu": mlm_gelu_cache,
            "mlm_h": mlm_h,
            "valid_flat": valid_flat,
            "sel_targets": sel_targets,
            "sel_probs": sel_probs,
        }
    return logits, loss, nsp_logits, cache


def backward(params: dict[str, np.ndarray], cache: dict, dlogits: np.ndarray) -> dict[str, np.ndarray]:
    """Manual reverse pass for every parameter.  Returns grads keyed like params."""
    ids = cache["ids"]
    token_type_ids = cache["token_type_ids"]
    B, T = cache["B"], cache["T"]
    grads: dict[str, np.ndarray] = {}

    # ---- Tied MLM decoder: logits = mlm_h @ word_embeddings.T + b ----
    flat_dlogits = dlogits.reshape(-1, VOCAB_SIZE)
    mlm_h_flat = cache["mlm_h"].reshape(-1, HIDDEN_SIZE)
    dx_mlm = dlogits @ params["embeddings.word_embeddings.w"]        # (B, T, C)
    dword_emb = flat_dlogits.T @ mlm_h_flat                          # (V, C)
    grads["mlm.decoder.b"] = dlogits.sum(axis=(0, 1))

    # MLM head: LayerNorm -> GELU -> dense
    d_mlm_act, grads["mlm.ln.g"], grads["mlm.ln.b"] = layernorm_bwd(
        dx_mlm, cache["mlm_ln"], params["mlm.ln.g"]
    )
    d_mlm_dense = gelu_bwd(d_mlm_act, cache["mlm_gelu"])
    enc_out_flat = cache["enc_out"].reshape(-1, HIDDEN_SIZE)
    grads["mlm.transform.w"] = enc_out_flat.T @ d_mlm_dense.reshape(-1, HIDDEN_SIZE)
    grads["mlm.transform.b"] = d_mlm_dense.sum(axis=(0, 1))
    dx = d_mlm_dense @ params["mlm.transform.w"].T                   # (B, T, C)

    # ---- Encoder blocks in reverse order (post-LN) ----
    for layer in reversed(range(N_LAYERS)):
        pre = f"h{layer}."
        c = cache["blocks"][layer]

        # x_out = LN2(x_mid + ffn_out)
        d_add2, grads[pre + "ffn.ln.g"], grads[pre + "ffn.ln.b"] = layernorm_bwd(
            dx, c["ln2"], params[pre + "ffn.ln.g"]
        )
        dx_mid = d_add2.copy()
        dffn_out = d_add2

        # ffn_out = h_act @ down.w + down.b ; h_act = GELU(x_mid @ up.w + up.b)
        grads[pre + "ffn.down.w"] = (
            c["h_act"].reshape(-1, INTERMEDIATE_SIZE).T @ dffn_out.reshape(-1, HIDDEN_SIZE)
        )
        grads[pre + "ffn.down.b"] = dffn_out.sum(axis=(0, 1))
        dh_act = dffn_out @ params[pre + "ffn.down.w"].T
        dh_pre = gelu_bwd(dh_act, c["gelu"])
        grads[pre + "ffn.up.w"] = (
            c["x_mid"].reshape(-1, HIDDEN_SIZE).T @ dh_pre.reshape(-1, INTERMEDIATE_SIZE)
        )
        grads[pre + "ffn.up.b"] = dh_pre.sum(axis=(0, 1))
        dx_mid = dx_mid + dh_pre @ params[pre + "ffn.up.w"].T

        # x_mid = LN1(x_in + attn_out)
        d_add1, grads[pre + "attn.ln.g"], grads[pre + "attn.ln.b"] = layernorm_bwd(
            dx_mid, c["ln1"], params[pre + "attn.ln.g"]
        )
        dx_in = d_add1.copy()
        dattn_out = d_add1

        # attn_out = ctx @ out.w + out.b
        grads[pre + "attn.out.w"] = (
            c["ctx"].reshape(-1, HIDDEN_SIZE).T @ dattn_out.reshape(-1, HIDDEN_SIZE)
        )
        grads[pre + "attn.out.b"] = dattn_out.sum(axis=(0, 1))
        dctx = dattn_out @ params[pre + "attn.out.w"].T
        dctx_h = dctx.reshape(B, T, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, nh, T, hd)

        # ctx_h = weights @ vh ; weights = softmax(masked scores)
        weights = c["weights"]
        dweights = dctx_h @ c["vh"].transpose(0, 1, 3, 2)             # (B, nh, T, T)
        dvh = weights.transpose(0, 1, 3, 2) @ dctx_h                  # (B, nh, T, hd)
        # Softmax backward; masked (padding) entries have weights == 0, so
        # their gradient is zero automatically.
        dscores = weights * (dweights - (dweights * weights).sum(axis=-1, keepdims=True))
        dscores = dscores / SQRT_HEAD_DIM

        # scores = qh @ kh.T
        dqh = dscores @ c["kh"]                                       # (B, nh, T, hd)
        dkh = dscores.transpose(0, 1, 3, 2) @ c["qh"]                 # (B, nh, T, hd)
        dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, HIDDEN_SIZE)
        dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, HIDDEN_SIZE)
        dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, HIDDEN_SIZE)

        # q/k/v = x_in @ W + b ; all three read the same x_in
        x_in_flat = c["x_in"].reshape(-1, HIDDEN_SIZE)
        for name, d in (("q", dq), ("k", dk), ("v", dv)):
            grads[pre + f"attn.{name}.w"] = x_in_flat.T @ d.reshape(-1, HIDDEN_SIZE)
            grads[pre + f"attn.{name}.b"] = d.sum(axis=(0, 1))
            dx_in = dx_in + d @ params[pre + f"attn.{name}.w"].T
        dx = dx_in

    # ---- Embedding LayerNorm and the three summed embedding tables ----
    d_emb, grads["embeddings.ln.g"], grads["embeddings.ln.b"] = layernorm_bwd(
        dx, cache["emb_ln"], params["embeddings.ln.g"]
    )
    # The tied decoder already contributed to dword_emb; add token-lookup grads.
    np.add.at(dword_emb, ids.reshape(-1), d_emb.reshape(-1, HIDDEN_SIZE))
    grads["embeddings.word_embeddings.w"] = dword_emb

    dpos = np.zeros_like(params["embeddings.position_embeddings.w"])
    dpos[:T] = d_emb.sum(axis=0)
    grads["embeddings.position_embeddings.w"] = dpos

    dseg = np.zeros_like(params["embeddings.token_type_embeddings.w"])
    np.add.at(dseg, token_type_ids.reshape(-1), d_emb.reshape(-1, HIDDEN_SIZE))
    grads["embeddings.token_type_embeddings.w"] = dseg

    # Pooler / NSP head are not part of the MLM loss: zero gradient.
    for name in UNUSED_HEADS:
        grads[name] = np.zeros_like(params[name])
    return grads


def loss_and_grads(
    params: dict[str, np.ndarray],
    ids: np.ndarray,
    token_type_ids: np.ndarray,
    attention_mask: np.ndarray,
    targets: np.ndarray,
):
    """Forward + masked cross-entropy + backward.  Returns (loss, grads)."""
    _, loss, _, cache = forward(
        params, ids, token_type_ids, attention_mask, targets, need_cache=True
    )
    assert loss is not None and cache is not None
    valid_flat = cache["valid_flat"]
    sel_probs = cache["sel_probs"].copy()
    sel_targets = cache["sel_targets"]
    n_sel = sel_targets.shape[0]
    sel_probs[np.arange(n_sel), sel_targets] -= 1.0
    sel_probs /= n_sel
    dlogits = np.zeros((ids.size, VOCAB_SIZE), dtype=sel_probs.dtype)
    dlogits[valid_flat] = sel_probs
    dlogits = dlogits.reshape(ids.shape[0], ids.shape[1], VOCAB_SIZE)
    grads = backward(params, cache, dlogits)
    return loss, grads


# ---------------------------------------------------------------------------
# Gradient check: central finite differences in float64
# ---------------------------------------------------------------------------

def finite_difference_check(
    base_params: dict[str, np.ndarray],
    ids: np.ndarray,
    token_type_ids: np.ndarray,
    attention_mask: np.ndarray,
    targets: np.ndarray,
    samples_per_array: int = 6,
    eps: float = 1e-4,
    seed: int = GRADCHECK_SEED,
):
    """Compare analytic gradients with central finite differences on every array.

    Runs on a float64 copy so the numerical derivative is clean.  Entries with
    nonzero gradient are sampled; for word_embeddings this covers both rows the
    batch embeds and rows that only receive the tied decoder gradient, and for
    position_embeddings it covers positions used by the batch.  The pooler/NSP
    head is asserted to have identically zero gradient.  Returns
    (max_rel_error, worst_entry, n_entries, n_arrays).
    """
    params = {k: v.astype(np.float64) for k, v in base_params.items()}
    _, analytic = loss_and_grads(params, ids, token_type_ids, attention_mask, targets)
    assert set(analytic) == set(params), "backward pass must return every parameter array"
    rng = np.random.default_rng(seed)

    for name in UNUSED_HEADS:
        assert np.all(analytic[name] == 0.0), f"{name} should have zero gradient (unused head)"
    for layer in range(N_LAYERS):
        name = f"h{layer}.attn.k.b"
        assert float(np.max(np.abs(analytic[name]))) < 1e-12, (
            f"{name} gradient should be zero by softmax shift invariance"
        )

    real_tokens = ids[attention_mask == 1]
    active_rows = {int(r) for r in np.unique(real_tokens)}
    T = ids.shape[1]
    worst = 0.0
    worst_name = ""
    checked = 0

    for name in sorted(params):
        if name in ZERO_GRAD_PARAMS:
            continue
        arr = params[name]
        grad = analytic[name]
        assert grad.shape == arr.shape, f"gradient shape mismatch for {name}"
        C = arr.shape[-1]

        if name == "embeddings.word_embeddings.w":
            # Half from rows the batch embeds, half from rows that only get
            # the tied MLM decoder gradient.
            used = [
                r * C + c
                for r in sorted(active_rows)
                for c in range(C)
                if abs(grad[r, c]) > 1e-8
            ]
            decoder_only = [
                r * C + c
                for r in range(VOCAB_SIZE)
                if r not in active_rows
                for c in range(C)
                if abs(grad[r, c]) > 1e-8
            ]
            groups = [(used, 4), (decoder_only, 4)]
        elif name == "embeddings.position_embeddings.w":
            cand = [
                pos * C + c
                for pos in range(T)
                for c in range(C)
                if abs(grad[pos, c]) > 1e-8
            ]
            groups = [(cand, samples_per_array)]
        elif name == "embeddings.token_type_embeddings.w":
            seg_rows = sorted({int(s) for s in np.unique(token_type_ids[attention_mask == 1])})
            cand = [
                r * C + c
                for r in seg_rows
                for c in range(C)
                if abs(grad[r, c]) > 1e-8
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
            idx = tuple(int(i) for i in np.unravel_index(flat_idx, arr.shape))
            orig = arr[idx]
            analytic_val = float(grad[idx])

            arr[idx] = orig + eps
            _, loss_plus, _, _ = forward(
                params, ids, token_type_ids, attention_mask, targets, need_cache=False
            )
            arr[idx] = orig - eps
            _, loss_minus, _, _ = forward(
                params, ids, token_type_ids, attention_mask, targets, need_cache=False
            )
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
# Data, BERT masking, evaluation, optimizer
# ---------------------------------------------------------------------------

def encode_sentence(words: list[str], seq_len: int = SEQ_LEN):
    """[CLS] words [SEP] [PAD]... -> (ids, attention_mask, token_type_ids, word_positions)."""
    ids = [CLS_ID] + [WORD_TO_ID[w] for w in words] + [SEP_ID]
    if len(ids) > seq_len:
        raise ValueError(f"sentence of {len(words)} words exceeds window {seq_len}")
    n_real = len(ids)
    pad = seq_len - n_real
    ids = ids + [PAD_ID] * pad
    attention_mask = [1] * n_real + [0] * pad
    token_type_ids = [0] * seq_len
    word_positions = list(range(1, 1 + len(words)))
    return ids, attention_mask, token_type_ids, word_positions


def apply_mlm_masking(ids: np.ndarray, word_positions: list[int], rng: np.random.Generator):
    """The BERT masking recipe for one sequence.

    Selects max(1, round(15% * n_words)) non-special word positions.  Each
    selected position becomes [MASK] (80%), a random in-vocabulary word (10%),
    or stays unchanged (10%).  The label at every selected position is always
    the original token; everything else is IGNORE_INDEX.
    """
    masked = ids.copy()
    labels = np.full(ids.shape, IGNORE_INDEX, dtype=np.int64)
    n_words = len(word_positions)
    k = min(n_words, max(1, int(round(MASK_PROB * n_words))))
    chosen = rng.choice(n_words, size=k, replace=False)
    for idx in chosen:
        pos = word_positions[int(idx)]
        original = int(ids[pos])
        labels[pos] = original
        r = float(rng.random())
        if r < MASK_REPLACE_PROB:
            masked[pos] = MASK_ID
        elif r < MASK_REPLACE_PROB + RANDOM_REPLACE_PROB:
            masked[pos] = int(rng.integers(0, len(WORD_VOCAB)))
        # else: 10% unchanged
    return masked, labels


def make_mlm_batch(sentence_indices, rng: np.random.Generator, seq_len: int = SEQ_LEN):
    """Build (ids, token_type_ids, attention_mask, labels) for a batch of sentences."""
    B = len(sentence_indices)
    ids = np.zeros((B, seq_len), dtype=np.int64)
    token_type_ids = np.zeros((B, seq_len), dtype=np.int64)
    attention_mask = np.zeros((B, seq_len), dtype=np.int64)
    labels = np.full((B, seq_len), IGNORE_INDEX, dtype=np.int64)
    for b, idx in enumerate(sentence_indices):
        words = SENTENCES[int(idx)]
        raw, mask, types, word_positions = encode_sentence(words, seq_len)
        raw_arr = np.asarray(raw, dtype=np.int64)
        masked, lab = apply_mlm_masking(raw_arr, word_positions, rng)
        ids[b] = masked
        token_type_ids[b] = types
        attention_mask[b] = mask
        labels[b] = lab
    return ids, token_type_ids, attention_mask, labels


def eval_loss(
    params: dict[str, np.ndarray],
    ids: np.ndarray,
    token_type_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray,
) -> float:
    _, loss, _, _ = forward(
        params, ids, token_type_ids, attention_mask, labels, need_cache=False
    )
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
        # Decoupled weight decay acts on the parameter directly; Adam's moments
        # only see the loss gradient.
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


# ---------------------------------------------------------------------------
# Fill test, greedy fill sample, checkpoints
# ---------------------------------------------------------------------------

def _forward_single(params: dict[str, np.ndarray], ids: list[int]) -> np.ndarray:
    """Run one unpadded sequence; returns logits (T, vocab)."""
    arr = np.asarray(ids, dtype=np.int64)[None, :]
    logits, _, _, _ = forward(params, arr, need_cache=False)
    return logits[0]


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64) - float(np.max(x))
    e = np.exp(z)
    return e / e.sum()


def fill_prediction(params: dict[str, np.ndarray]) -> str:
    """Greedy full-vocabulary prediction at [MASK] for the canonical fill sentence."""
    # tokenize_words drops brackets, so build the masked ids explicitly.
    prefix = tokenize_words(FILL_MASKED.split("[MASK]")[0])
    ids = [CLS_ID] + [WORD_TO_ID[w] for w in prefix] + [MASK_ID, SEP_ID]
    mask_pos = len(prefix) + 1
    logits = _forward_single(params, ids)
    return decode_token(int(np.argmax(logits[mask_pos])))


def compute_fill_test(params: dict[str, np.ndarray]) -> dict:
    """Real forward pass on [CLS] the cat sat on the [MASK] [SEP].

    Reports the full-vocabulary greedy word and the softmax over the six
    candidate word tokens at the [MASK] position (normalised over the six).
    Also returns the full-vocab argmax for assertions/logging.
    """
    prefix = tokenize_words(FILL_MASKED.split("[MASK]")[0])
    ids = [CLS_ID] + [WORD_TO_ID[w] for w in prefix] + [MASK_ID, SEP_ID]
    mask_pos = len(prefix) + 1
    logits = _forward_single(params, ids)
    at_mask = logits[mask_pos]
    full_pred = decode_token(int(np.argmax(at_mask)))

    cand_ids = [WORD_TO_ID[c] for c in FILL_CANDIDATES]
    cand_probs = _softmax(at_mask[cand_ids])
    top = int(np.argmax(cand_probs))
    result = {
        "masked": FILL_MASKED,
        "target": FILL_TARGET,
        "prediction": FILL_CANDIDATES[top],
        "candidates": list(FILL_CANDIDATES),
        "probs": [round(float(p), 6) for p in cand_probs],
    }
    return result, full_pred


def generate_sample(params: dict[str, np.ndarray]) -> str:
    """Fill a fixed two-mask sentence greedily to show a readable filled line."""
    words = tokenize_words(SAMPLE_SENTENCE)
    masked_words = set(SAMPLE_MASKED_WORDS)
    mask_positions = [i for i, w in enumerate(words) if w in masked_words]
    ids = [CLS_ID] + [
        MASK_ID if i in mask_positions else WORD_TO_ID[w] for i, w in enumerate(words)
    ] + [SEP_ID]
    logits = _forward_single(params, ids)
    filled = list(words)
    for pos in mask_positions:
        filled[pos] = decode_token(int(np.argmax(logits[pos + 1])))
    return " ".join(filled)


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
        Path(__file__).resolve().parents[1] / "src" / "bert" / "lab" / "tinyRun.json"
    )

    steps = 24 if smoke else STEPS
    loss_every = 4 if smoke else LOSS_EVERY
    cp_steps = checkpoint_steps_for(steps)
    cp_set = set(cp_steps)

    assert (
        VOCAB_SIZE, HIDDEN_SIZE, N_LAYERS, N_HEADS, HEAD_DIM,
        INTERMEDIATE_SIZE, MAX_POSITION_EMBEDDINGS,
    ) == (260, 64, 2, 4, 16, 256, 64), "model constants must match the Tiny BERT spec"

    total_words = sum(len(s) for s in SENTENCES)
    assert len(WORD_VOCAB) == N_WORD_SLOTS
    for cand in FILL_CANDIDATES:
        assert cand in WORD_TO_ID, f"candidate {cand} missing from word vocab"
    assert all(w in WORD_TO_ID for w in ("the", "cat", "sat", "on", "mat"))

    params = init_params()
    n_params = count_params(params)
    assert n_params == EXPECTED_PARAMS, f"expected {EXPECTED_PARAMS} params, got {n_params}"

    print("Tiny BERT lab")
    print(
        f"  config: vocab={VOCAB_SIZE}, hidden={HIDDEN_SIZE}, layers={N_LAYERS} (post-LN), "
        f"heads={N_HEADS}x{HEAD_DIM}, intermediate={INTERMEDIATE_SIZE}, "
        f"max_pos={MAX_POSITION_EMBEDDINGS}"
    )
    print(
        f"  params: {n_params:,} (expected {EXPECTED_PARAMS:,})  "
        f"corpus: {len(SENTENCES)} sentences / {total_words} words / {len(WORD_VOCAB)} types  "
        f"steps: {steps}" + ("  [SMOKE]" if smoke else "")
    )

    # ---- 1. Gradient check on a float64 copy, small padded batch ----------
    gc_rng = np.random.default_rng(GRADCHECK_SEED)
    gc_sentences = [
        "the cat sat on the mat",
        "the cat sat on the mat and purred",
        "the dog slept on the rug",
    ]
    gc_seq_len = 10
    gc_B = len(gc_sentences)
    gc_ids = np.zeros((gc_B, gc_seq_len), dtype=np.int64)
    gc_seg = np.zeros((gc_B, gc_seq_len), dtype=np.int64)
    gc_attn = np.zeros((gc_B, gc_seq_len), dtype=np.int64)
    gc_labels = np.full((gc_B, gc_seq_len), IGNORE_INDEX, dtype=np.int64)
    for b, text in enumerate(gc_sentences):
        raw, mask, types, positions = encode_sentence(tokenize_words(text), gc_seq_len)
        masked, lab = apply_mlm_masking(np.asarray(raw, dtype=np.int64), positions, gc_rng)
        gc_ids[b] = masked
        gc_seg[b] = types
        gc_attn[b] = mask
        gc_labels[b] = lab
    # Exercise segment embedding row 1 on part of the gradcheck batch only.
    gc_seg[1, 4:] = 1
    gc_start = time.perf_counter()
    worst, worst_name, checked, n_arrays = finite_difference_check(
        params, gc_ids, gc_seg, gc_attn, gc_labels
    )
    gc_elapsed = time.perf_counter() - gc_start
    gc_ok = worst < 1e-4
    print(
        f"[gradcheck] {'PASS' if gc_ok else 'FAIL'}: max relative error = {worst:.3e} "
        f"({checked} entries across {n_arrays - len(ZERO_GRAD_PARAMS)} trained arrays; "
        f"{len(UNUSED_HEADS)} zero-grad head arrays + {N_LAYERS} shift-invariant key biases "
        f"verified zero; worst {worst_name}; float64, central diff h=1e-4, {gc_elapsed:.2f}s)"
    )
    if not gc_ok:
        raise RuntimeError(f"gradient check failed: max relative error {worst:.3e} at {worst_name}")

    # ---- 2. Fixed masked eval batch + deterministic training streams ------
    eval_sentence_rng = np.random.default_rng(EVAL_SEED)
    eval_indices = eval_sentence_rng.integers(0, len(SENTENCES), size=EVAL_SENTENCES)
    eval_mask_rng = np.random.default_rng(EVAL_SEED + 1)
    eval_ids, eval_seg, eval_attn, eval_labels = make_mlm_batch(eval_indices, eval_mask_rng)
    n_eval_masked = int(np.sum(eval_labels != IGNORE_INDEX))
    print(
        f"[eval] {EVAL_SENTENCES} fixed sentences, {n_eval_masked} masked positions; "
        f"checkpoint steps: {cp_steps}; loss recorded every {loss_every} steps"
    )

    sentence_rng = np.random.default_rng(BATCH_SEED)
    mask_rng = np.random.default_rng(TRAIN_MASK_SEED)

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    loss_steps: list[list[float | int]] = []
    checkpoints: list[dict] = []

    def evaluate_and_record(step: int) -> float:
        loss = eval_loss(params, eval_ids, eval_seg, eval_attn, eval_labels)
        loss_r = round(loss, 6)
        loss_steps.append([step, loss_r])
        if step in cp_set:
            fill = {
                "masked": FILL_MASKED,
                "prediction": fill_prediction(params),
                "target": FILL_TARGET,
            }
            checkpoints.append(
                {
                    "step": step,
                    "loss": loss_r,
                    "sample": generate_sample(params),
                    "fill": fill,
                }
            )
        return loss

    loss0 = evaluate_and_record(0)
    print(f"[step    0/{steps}] eval loss {loss0:.4f}  (lr {0.0:.2e})")

    # ---- 3. Training loop --------------------------------------------------
    train_start = time.perf_counter()
    for step in range(1, steps + 1):
        batch_indices = sentence_rng.integers(0, len(SENTENCES), size=BATCH_SIZE)
        ids_b, seg_b, attn_b, labels_b = make_mlm_batch(batch_indices, mask_rng)
        loss, grads = loss_and_grads(params, ids_b, seg_b, attn_b, labels_b)
        lr = lr_at(step, steps)
        grad_norm = adamw_step(params, grads, m, v, step, lr)

        if step % loss_every == 0 or step in cp_set:
            ev = evaluate_and_record(step)
        if step % 100 == 0 or step == steps:
            elapsed = time.perf_counter() - train_start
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
    if not smoke:
        assert len(loss_steps) >= 40, f"need at least 40 loss points, got {len(loss_steps)}"
    final_loss = loss_steps[-1][1]
    assert checkpoints[-1]["loss"] == final_loss

    # ---- 4. Reference fill distribution at the final model -----------------
    fill_test, fill_full_pred = compute_fill_test(params)
    final_fill_pred = checkpoints[-1]["fill"]["prediction"]
    print("")
    print("Checkpoints (greedy fill of 'the cat sat on the [MASK]' + two-mask sample):")
    for cp in checkpoints:
        print(
            f"  step {cp['step']:4d}  loss {cp['loss']:.4f}  "
            f"fill: {cp['fill']['prediction']!r}  sample: {cp['sample']!r}"
        )
    print("")
    print(f"Final loss: {final_loss:.6f}")
    print(
        f"Step timing: {1000.0 * train_elapsed / steps:.1f} ms/step avg, "
        f"training {train_elapsed:.2f}s"
    )
    print(
        f"Fill test at final model: prediction={fill_test['prediction']!r} "
        f"(full-vocab argmax={fill_full_pred!r}), target={FILL_TARGET!r}"
    )
    for cand, prob in zip(fill_test["candidates"], fill_test["probs"]):
        print(f"  {cand:6s} {prob:.6f}")
    print("")

    if not smoke:
        if final_fill_pred != FILL_TARGET:
            raise RuntimeError(
                f"final checkpoint fill prediction {final_fill_pred!r} != {FILL_TARGET!r}"
            )
        if fill_test["prediction"] != FILL_TARGET or fill_full_pred != FILL_TARGET:
            raise RuntimeError(
                f"fill test failed: candidate top={fill_test['prediction']!r}, "
                f"full-vocab top={fill_full_pred!r}"
            )

    # ---- 5. Write JSON -----------------------------------------------------
    run = {
        "config": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "intermediate_size": INTERMEDIATE_SIZE,
            "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
            "params": n_params,
        },
        "corpus": CORPUS,
        "loss_steps": loss_steps,
        "checkpoints": checkpoints,
        "final_loss": final_loss,
        "fill_test": fill_test,
    }

    if smoke and not out_override:
        print("Smoke run complete (no JSON written; set TINY_LAB_OUT to write one).")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
