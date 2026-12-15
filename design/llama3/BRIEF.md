# Building LLM · Course 02 — Re-building Llama 3

This brief is the shared source of truth for the six lesson writers (one file
each: `design/llama3/lesson-N.md`). Read `../../design.md` first for the visual
system and Field Notes voice, and skim `../gpt2/BRIEF.md` for the established
format. Course 02 lives in the same notebook universe as Course 01 (GPT-2),
but it is its own build: **do not reuse GPT-2 scenes, props, interactions, or
copy moves** (see the anti-repetition contract).

## The series

**Building LLM** — replicate popular models from scratch. Course 02:
**Re-building Llama 3**. Python + NumPy only, no ML/algorithm libraries.

- **Learner:** a curious adult who can read simple Python and remembers almost
  no linear algebra. Every formula arrives as a picture first, then as a short
  runnable NumPy snippet. They leave able to explain and rebuild Llama 3's
  forward pass, loss, optimizer, sampler and KV cache — and to say exactly
  what changed from GPT-2.
- **Course promise (one line):** Same one job — guess the next token — rebuilt
  as an 8-billion-parameter Llama 3 machine, one NumPy array at a time.
- **Structure:** 6 lessons × 4 chapters = 24 short chapters. Each chapter has
  one big visual/interaction, one "check yourself" beat inline in the page, and
  one compact Python snippet. Each lesson is four beats: hook → mechanism →
  nuance → build/use it. 6.3 is the poster finale: no check, one recap snippet.
- **Running story world:** a harbor at dawn. The canonical prompt is
  `"the harbor at dawn was"`, Tiny Llama trains on a harbor verse corpus, and
  the final field guide is a lighthouse schematic. Use harbor/sea imagery
  where a scene needs a setting, but each chapter still gets its own physically
  specific metaphor from the matrix below.

## Exact metadata (single source of truth)

Blueprint writers must copy **lesson title, lesson tab, lesson promise, chapter
tab, chapter title and intro** from these tables verbatim: headings are
`## N.M — <tab> · "<chapter title>"`, the lesson header line is
`# Lesson N — <lesson title>  (tab: "<lesson tab>")`, the `**Promise:**` line
equals the lesson promise, and the `**Intro (one line, shown under the title):**`
line equals the chapter intro character-for-character. The lead syncs
`src/content/llama3.ts` to these tables; do not paraphrase.

### Lessons

| # | Lesson tab | Lesson title | Lesson promise (exact) |
| --- | --- | --- | --- |
| 1 | New llama | The 8B guesser | Same next-token job, new machinery: 128,256 tokens, grouped attention, SwiGLU and RoPE, mapped onto a 125,248-parameter Tiny Llama. |
| 2 | Clean signals | Numbers that behave | Every token pulls a clean vector: RMSNorm scales it, RoPE turns its positions, and a protected residual stream carries it forward. |
| 3 | Grouped look | Attention, shared in groups | Q, K and V projections, a scaled causal mask, GQA sharing, and all of Llama 3's attention written out in NumPy. |
| 4 | SwiGLU feed | The Llama block | A gated SwiGLU feed-forward, a pre-norm block, a separate output head, and a full dry run to the canonical six odds. |
| 5 | Training run | Training an 8B recipe | Measure surprise, send blame back through gate and norm, follow AdamW's warmup-and-cosine clock, and press play on a real Tiny Llama run. |
| 6 | Serve at size | Generate, cache, scale | Sample with taste, cache fewer keys with GQA, turn the dials to 8.03B, and fold the whole build onto one field-guide page. |

Shell note for the lead: lesson tabs run up to 13 characters ("Clean signals",
"Serve at size"); fit the six top-edge tabs on one line at ≥1080px (e.g.
tighter padding or ~1.02rem label size) rather than renaming them.

### Chapters (24 tabs, all unique, max 10 chars; all intros ≤ 112 chars)

| Ch | Tab | Chapter title | Intro (exact, one line) | Chars |
| --- | --- | --- | --- | --- |
| 1.0 | Next token | It still only guesses one token. | Llama 3 is an 8-billion-parameter next-token machine. The job is familiar; the machinery is new. | 96 |
| 1.1 | Tokens | 128,256 pieces on the shelf. | Llama 3's tokenizer grew to 128,256 pieces, including special tokens that mark turns. | 85 |
| 1.2 | Shapes | Arrays with a seat belt. | A batch of token ids rides the Llama pipeline. GQA and RoPE add new turns to the road. | 86 |
| 1.3 | Blueprint | Tiny Llama, 125,248 numbers. | Here is every part of Tiny Llama spread flat: 125,248 numbers, two layers, and every Llama 3 trick in miniature. | 112 |
| 2.0 | Embedding | Every token pulls one ticket. | The embedding table is a rack of 128,256 numbered tickets; each token id picks its row. | 87 |
| 2.1 | RMSNorm | Scale without centring. | Llama 3 drops the subtraction: RMSNorm divides a row by its root-mean-square, then a learned dial rescales it. | 110 |
| 2.2 | RoPE | Positions turn the dial. | Llama 3 doesn't add a position vector. It rotates each Q/K pair by an angle set by the token's seat. | 100 |
| 2.3 | Residual | A clean line to write on. | Each Llama layer reads a normalised copy of the stream, then adds its edit back to the untouched original. | 106 |
| 3.0 | Q · K · V | Three cuts of one vector. | One row meets four matrices: query, key, value, and a final mixer. Llama 3 adds no biases here. | 95 |
| 3.1 | Mask | Only look back — and scale. | Scores are dot products divided by √head_dim. A causal lid hides every seat that hasn't happened yet. | 101 |
| 3.2 | GQA | Four queries share one key. | Llama 3 has 32 query heads but only 8 key/value heads. Each KV pair is copied four times to save memory. | 104 |
| 3.3 | In NumPy | Grouped attention, line by line. | All of Llama 3's attention in one function: project, reshape, rotate, share, mask, mix. | 87 |
| 4.0 | SwiGLU | Three matrices, one gate. | Llama 3's feed-forward block has a gate, an up path, and a down path. The gate decides how much flows through. | 110 |
| 4.1 | Block | Normalise, look, add. Again. | A Llama block is two pre-norm sublayers: grouped attention, then SwiGLU, each added back to the stream. | 103 |
| 4.2 | Head | Stack, polish, then a separate head. | Llama 3 stacks 32 blocks, applies one last RMSNorm, and multiplies by a separate output matrix. Nothing is tied. | 112 |
| 4.3 | Dry run | From ids to six odds. | Follow a prompt all the way through Tiny Llama and read its six next-token probabilities. | 89 |
| 5.0 | Loss | How much did the surprise cost? | The right answer was quiet. Cross-entropy takes the probability Llama 3 gave it and reads off the surprise. | 107 |
| 5.1 | Backprop | Only the chosen path gets blame. | Blame flows back through every add, norm, gate, and rotation. It starts at softmax: probability minus one-hot. | 110 |
| 5.2 | AdamW | A schedule for a long climb. | Llama 3 warms up, then follows a cosine slope downward. AdamW keeps two running notebooks for every weight. | 107 |
| 5.3 | Train | Press play on Tiny Llama. | A real Tiny Llama training run: loss falls, and the blank verse turns into a harbor sentence. | 93 |
| 6.0 | Sampling | Draw from the funnel, with taste. | Temperature softens or sharpens the odds; top-p trims the tail. Then Llama 3 draws one token and keeps going. | 109 |
| 6.1 | KV cache | Cache less with shared keys. | Generation caches each token's keys and values. GQA makes that cache four times smaller. | 88 |
| 6.2 | 8B dials | Turn Tiny into Llama 3 8B. | Grow the layers, widen the model, add KV sharing, and the parameter count climbs to 8.03 billion. | 97 |
| 6.3 | One page | Llama 3, on one page. | Fold it out. Every piece of Tiny Llama and Llama 3 8B in one drawing. | 69 |

## Canon: Tiny Llama and Llama 3 8B (verified numbers)

Every chapter uses these numbers; never retype a conflicting value. All were
re-derived with Python 3 + NumPy 2.5.4 and checked against Meta's Llama 3
configs/model card and the Llama 3 Herd paper (arXiv 2407.21783).

| knob | Tiny Llama (we build) | Llama 3 8B (real) | Llama 3 70B (preset only) |
| --- | --- | --- | --- |
| vocab_size | 256 (raw bytes, lab) | 128,256 (128,000 BPE + 256 specials) | 128,256 |
| context (block_size) | 64 | 8,192 | 8,192 |
| d_model | 64 | 4,096 | 8,192 |
| n_layers | 2 | 32 | 80 |
| query heads | 4 | 32 | 64 |
| KV heads | 2 (group size 2) | 8 (group size 4) | 8 (group size 8) |
| head_dim | 16 | 128 | 128 |
| SwiGLU hidden | 176 | 14,336 | 28,672 |
| RoPE theta | 500,000 | 500,000 | 500,000 |
| RMSNorm eps | 1e-5 | 1e-5 | 1e-5 |
| biases | none | none | none |
| LM head | untied | untied | untied |
| parameters | 125,248 | 8,030,261,248 | 70,553,706,496 |

**Tiny Llama here is our 125,248-parameter lab model (raw-byte vocab, two
layers), not the separate 1.1B TinyLlama project.**

Parameter breakdown (formula: `2·vocab·d_model + layers·layer + d_model`; each
layer = attn + ffn + 2·d_model; no biases):

- **Tiny Llama — 125,248:** `emb` 256×64 = 16,384; `lm_head` 256×64 = 16,384;
  final norm 64; 2 layers × 46,208 = 92,416. One layer: attn **12,288**
  (`wq` 4,096 + `wk` 2,048 + `wv` 2,048 + `wo` 4,096) + SwiGLU **33,792**
  (`w_gate`, `w_up`, `w_down`: 3 × 64×176 = 3 × 11,264) + norms 128 (`g1`, `g2`).
  Float32 weights = 500,992 bytes = 489.25 KiB. Tiny KV cache in float32:
  **512 bytes/token**, 32,768 bytes = **32 KiB** at 64 tokens.
- **Llama 3 8B — 8,030,261,248:** `emb` 128,256×4,096 = 525,336,576; `lm_head`
  525,336,576; final norm 4,096; 32 layers × **218,112,000** = 6,979,584,000.
  One layer: GQA attn **41,943,040** (`wq` 16,777,216 + `wk` 4,194,304 +
  `wv` 4,194,304 + `wo` 16,777,216) + SwiGLU **176,160,768** (3 × 58,720,256)
  + norms 8,192. Tied-head counterfactual (drop `lm_head`):
  **7,504,924,672 = 7.50B**, a 525,336,576 saving. BF16 weights:
  16,060,522,496 bytes = **16.06 GB** decimal (14.96 GiB).
- **Llama 3 70B — 70,553,706,496** (80 layers; attn 150,994,944; ffn 704,643,072;
  norms 16,384; layer 855,654,400; emb = lm_head = 1,050,673,152; final norm
  8,192; BF16 ≈ 141.11 GB; KV 327,680 bytes = 320 KiB/token; peak LR 1.5e-4).
- **KV cache, fp16/bf16, all 32 layers of 8B GQA:** 2 (K and V) × 32 × 8 × 128 ×
  2 bytes = **131,072 bytes = 128 KiB per token**; 8,192 tokens =
  1,073,741,824 bytes = **1 GiB** (KiB/MiB/GiB are binary: 1 GiB = 2^30 bytes).
  Full MHA (32 KV heads) would be 4× larger: 512 KiB/token, **4 GiB** at 8,192.
- **Tokenizer / context facts:** Llama 3's 128,256 rows = **128,000 base tokens**
  (100,000 from tiktoken + 28,000 added for non-English text) + **256 special
  tokens** (IDs 128,000–128,255). Verified special IDs: `<|begin_of_text|>`
  128000, `<|end_of_text|>` 128001 (EOS — ends the whole document),
  `<|start_header_id|>` 128006, `<|end_header_id|>` 128007, `<|eom_id|>` 128008,
  `<|eot_id|>` 128009 (ends a chat turn). English compression improved from
  3.17 to **3.94 characters/token** vs Llama 2 (Llama 3 paper §3.2; state "on
  an English sample"). Llama 3 was pre-trained on about **15T+ multilingual
  tokens**; 8B peak LR **3×10⁻⁴** with AdamW, linear warmup and cosine decay
  (paper's scaling-law recipe decays to 0.1× peak; the 8B-specific warmup
  step count is not published — never invent one). The 405B run used an 8,000-
  step warmup over 1.2M steps; cite that only as an example of scale.
- **Lab vs real tokenizer:** chapter 1.1 teaches Llama 3's real BPE (128,256
  pieces, special tokens); the hands-on Tiny Llama lab reads raw bytes (vocab
  256) so training finishes on a laptop. Say this out loud once, without
  apology (same convention as GPT-2).

**Weight names (use everywhere):** `emb (vocab, C)`, `lm_head (vocab, C)`;
per layer `wq (C, C)`, `wk (C, KV·D)`, `wv (C, KV·D)`, `wo (C, C)`,
`w_gate (C, F)`, `w_up (C, F)`, `w_down (F, C)`, `g1 (C,)`, `g2 (C,)`; final
norm `g_f (C,)`. No biases anywhere. `logits = rmsnorm(x, g_f) @ lm_head.T`.
Llama 3 quirks to keep faithful: pre-norm RMSNorm (no mean subtraction, no
beta), RoPE on Q/K with θ=500,000, causal mask before softmax, GQA (repeat
K/V by `n_heads // n_kv_heads`), SwiGLU `(silu(x @ w_gate) * (x @ w_up)) @ w_down`,
untied output head, AdamW with decoupled weight decay (β1 0.9, β2 0.95, eps
1e-8, weight decay 0.1), linear warmup + cosine LR.

## One canonical next-token distribution (chapters 1.0, 4.3, 5.0, 5.1, 6.0)

Do **not** reuse GPT-2's "the cat sat on the" table. Use this exact table
wherever a next-token distribution is shown by hand:

```
prompt:     "the harbor at dawn was"   (22 characters)
candidates: [" quiet", " calm", " still", " empty", " bright", " loud"]
logits:     [ 3.0,      2.5,     2.0,      1.4,     0.9,      0.2 ]
probs (T=1):[ 0.424,    0.257,   0.156,    0.086,   0.052,    0.026 ]  (full: 0.423805, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772)
target:     index 0, " quiet"
loss:       -ln(0.423805) = 0.858481 → 0.858      perplexity = e^loss = 2.35957 → 2.36
CE gradient dlogits = probs - one-hot(target) = [-0.576, 0.257, 0.156, 0.086, 0.052, 0.026]
```

Rounded probs sum to 1.001 (rounding); say "the six odds sum to 1" and print
the unrounded sum if a sum is shown. Token strings keep the leading space;
`CANONICAL.words` holds trimmed words. Verified stable-softmax output with
NumPy print precision 3: ` quiet [0.424 0.257 0.156 0.086 0.052 0.026]`.

**Verified check/demo anchors used across lessons** (all confirmed with Python;
blueprints must stay consistent with these):
- 1.3 check: `emb` 16,384 vs one Tiny SwiGLU trio 33,792 → trio wins; at 8B,
  `emb` 525,336,576 vs one layer's SwiGLU trio 176,160,768 → embeddings win.
- 2.1 row: `[-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9]` has mean 0.80 and RMS
  2.00; RMSNorm with γ=1 gives `[-0.95, 1.25, 1.65, 0.35, -0.75, 0.15, 0.05,
  1.45]`, mean 0.40, RMS 1.00; LayerNorm gives mean 0.00, std 1.00. Check:
  mean 0.8, RMS 2.0 → new mean **0.40** (tiles 0.40 / 0.00 / 1.00).
- 2.2 RoPE: `q, k = default_rng(0).normal(size=16)` (two draws in order), θ =
  500,000: `rope(q,2)·rope(k,5) = 2.1816865554650913` and
  `rope(q,12)·rope(k,15) = 2.181686555465091` → both print `2.182`. With key at
  12, query 7 → 1.778, query **9 → 2.182**, query 12 → 2.472.
- 3.1: rows 0–3, 0-based; query row 2 sees columns 0–2; hidden cell is (2, 3).
- 3.2 / 3.3: B=2, T=5, Tiny dims; `q (2, 4, 5, 16)`, raw `k (2, 2, 5, 16)`,
  `k_rep (2, 4, 5, 16)`, `scores/attn (2, 4, 5, 5)`, output `(2, 5, 64)`, row
  sums `1.0`. Tiny group size 2: query 2 → KV 1 (`2 // 2`). 8B group size 4:
  query 5 → KV 1 (`5 // 4`).
- 5.0 readings: `-ln(0.9) = 0.105`, `-ln(0.2) = 1.609`.
- 5.3 toy strip for the check (independent of the live chart): tokens
  `t h e ␣ h a r b o r`; inputs `x = t h e ␣ h a r b o` (9 slots, indices 0–8),
  targets `y = h e ␣ h a r b o r`; for `x[2] = e` the target is
  `y[2] = ␣ = x[3]`.
- 6.0: default `T = 1.0`, top-k 6, top-p 1.00, `default_rng(0)` first uniform
  `u = 0.6370` → index 1, `" calm"` (quiet cum 0.4238, calm cum 0.6809). At
  `T = 0.7`, `top_p = 0.90`: keep `[0, 1, 2]`, renormalized
  `[0.578, 0.283, 0.139]`, same seed → `" calm"`. First 12 uniforms from
  `default_rng(0)`: `[0.6370, 0.2698, 0.0410, 0.0165, 0.8133, 0.9128, 0.6066,
  0.7295, 0.5436, 0.9351, 0.8159, 0.0027]`; hardcode this stream in the UI so
  draws match the snippet and are deterministic across browsers.
- 6.2: doubling vocab 128,256 → 256,512 adds 1,050,673,152 (new total
  9,080,934,400); doubling d_model 4,096 → 8,192 with head_dim fixed at 128
  (so **64 Q heads**), 8 KV heads, hidden fixed at 14,336, 32 layers adds
  10,177,744,896 (new total 18,208,006,144). With Q heads left at 32
  (head_dim 256), the increase would be 10,714,615,808 — the screen must say
  head_dim is fixed. If hidden also doubled: +21,452,034,048. State the
  assumptions on screen.
- 6.0 / 6.1 / 6.2 snippets: see matrix rows; expected outputs are pinned there.

## Voice & copy rules

- Warm, curious, second person, concrete nouns, zero hype. **No emoji**, and no
  Unicode tick/cross glyphs in copy or UI (`✓`, `✗`, `×` as a mark): use drawn
  SVG stamps or words (`stamped`, `caught`, `pass`, `no`).
- Short sentences. Explain the *why* before the *how*; start mechanisms with a
  problem the reader can feel. Vary the rhetorical move — no "Guess first" on
  every page, no question title on every page.
- **Prose budget: ≤ 110 words per chapter** (excluding code, labels, diagram
  text and feedback strings); most chapters 60–95. Put the actual word count in
  each chapter's Copy block. Exact copy lives in the blueprint, never a summary
  and never "TBD".
- Handwriting face (Patrick Hand) only for short labels, arrow notes and
  margin notes of ≤ 10 words. Never a sentence in handwriting. Titles are the
  shell's job; blueprint copy lists headings/intro only for metadata sync.
- **No box inside box.** At most ONE container panel per chapter, and only when
  it earns its place (a drawing sheet, a tray, a poster). Prefer open paper,
  margin notes, arrows, underlines, torn slips, tape, stamps, fold-outs.
- Numbers: every value must come from this brief, `src/llama3/data.ts`, a
  blueprint snippet that was actually run, or `tinyRun.json`. Do not invent
  Llama 3 facts (warmup step counts, exact dataset mixes, benchmark numbers).
  Forget nothing: Llama 3 has **no biases**, RMSNorm has **no mean and no
  beta**, and the head is **untied**.
- Checks are never marked wrong: no red X, no "Wrong", no stored failure.
  Misses get a gentle hand-written nudge that explains the intuition; retries
  are free and the correct answer is reachable by retry.
- Never rely on colour alone: pair colour with text, shape, weight or a drawn
  mark. Every control is a real `<button>`, `<input>`, `<select>` or
  keyboard-operable element with a visible focus ring; drag interactions have
  tap/button fallbacks; every check and every hotspot has a ≥ 44px touch target.
  `aria-live="polite"` announces reveals/feedback; use `aria-pressed`,
  `aria-expanded`, `aria-checked`, `aria-valuetext` as appropriate.
- **Responsive:** compose scenes at 608px and simplify at 480, 350 and 280px
  (the shell's content widths). Nothing may overflow sideways — only code slips
  scroll. Checks and primary tap targets are ≥ 44px; secondary controls never
  below 36px.
- `prefers-reduced-motion: reduce` loses no information: every scene has an
  explicit complete static pose, and every interaction still works instantly.

## Shared Python conventions

- **Libraries:** `numpy` + stdlib only (`math`, `re`, `collections`); no torch,
  sklearn, tiktoken or transformers. Stdlib-only is fine for 1.1 BPE.
- **Length:** 4–18 lines of runnable code (3.3 may run ~18–24 lines), idiomatic
  NumPy, shapes stated in a comment or label. Every snippet was actually run
  with `python3` + NumPy 2.5.4 and its exact printed output pasted into the
  blueprint.
- **Names:** tensors `ids, x, g, q, k, v, k_rep, v_rep, scores, attn, out, h,
  gate, up, logits, probs`; weights `emb, lm_head, wq, wk, wv, wo, w_gate,
  w_up, w_down, g1, g2, g_f`; dims `B, T, C, H, KV, D, F, vocab` with
  `D = C // H`, `KV = n_kv_heads`, `F = hidden`, `H = n_heads`. RMSNorm gain is
  `g` (or `g1, g2, g_f` in full models). Do not rename these between chapters.
- **Shapes:** `ids (B, T)` · `x (B, T, C)` · `q (B, T, H, D)` → transpose
  `(B, H, T, D)` · `k, v (B, T, KV, D)` → `(B, KV, T, D)` · `k_rep, v_rep
  (B, H, T, D)` via `np.repeat(k, H // KV, axis=1)` · `scores, attn (B, H, T, T)`
  · `out (B, H, T, D)` → merge `(B, T, C)` · `gate, up (B, T, F)` · `h (B, T, C)`
  · `logits, probs (B, T, vocab)`.
- **Stable softmax:** subtract the max over the last axis; `-np.inf` for masked
  future cells (never a finite number that could win). RoPE sign convention:
  pair `(x[2i], x[2i+1]) → (a cos − b sin, a sin + b cos)` with
  `angle = pos * base ** (-2i / D)`; use the same helper for q and k.
- **SiLU:** `silu(z) = z * sigmoid(z)`; derivative
  `sigmoid(z) * (1 + z * (1 - sigmoid(z)))`. Keep the sigmoid in its own
  variable in 4.0/5.1 so `s` is never ambiguous.
- **Determinism:** any random example seeds `np.random.default_rng(0)` in a
  stated order. Printed numbers are rounded with
  `np.set_printoptions(precision=3, suppress=True)` or `np.round`; no output
  depends on locale or machine.
- **Blueprint snippet block:** filename, exact code, exact output block, and
  one or two "point at" labels naming the key line and what it means.

## Lab JSON contract — `src/llama3/lab/tinyRun.json`

Written by a separate lab agent (`scripts/tiny_llama_lab.py` → JSON); the 5.3
builder imports it as `../../lab/tinyRun.json`. Design lesson 5.3 against these
fields:

```ts
{
  config: { vocab_size: 256, block_size: 64, d_model: 64, n_layers: 2,
            n_heads: 4, n_kv_heads: 2, hidden_size: 176,
            rope_theta: 500000, params: 125248 },
  corpus: string,                         // harbor verse the lab trained on
  prompt: "the harbor at dawn was",       // = PROMPT in data.ts
  loss_steps: [step, loss][],             // ≥ 40 points, step ascending, first step 0
  checkpoints: { step: number, loss: number, sample: string }[],  // ≥ 5, ascending, first step 0, last = final
  final_loss: number,                     // equals the last checkpoint loss
  next_token: {
    candidates: [" quiet", " calm", " still", " empty", " bright", " loud"],
    logits: number[],                     // 6 numbers from the trained Tiny Llama
    probs: number[]                       // softmax(logits), sums to 1 within rounding, top candidate " quiet"
  }
}
```

Rules: the first checkpoint is step 0; the final checkpoint's `sample` contains
`"the harbor at dawn was quiet"` verbatim. `next_token.probs` is `softmax` of
`logits` and sums to 1 within rounding (the real run is 1.000001; do not
renormalize the file). Extra fields may appear (e.g. `config.steps`,
`config.peak_lr`, `config.batch_size`, `final_sample`) — the lab may add them,
but 5.3 must not depend on any field not listed above. The lab's `next_token`
is the real run's own distribution; it is **not** the canonical hand-worked
table. 5.3 blueprint must name these fields wherever a run number appears (no
invented run numbers), use `loss.toFixed(2)` for every loss label in the UI
(chart, playhead, checkpoints, final loss) so formats never diverge, and verify
against the real JSON once present. Lesson 4.3 does **not** import the lab JSON;
it uses the canonical distribution.

## Shared data module contract — `src/llama3/data.ts` (lead creates)

Builders import from `../../data`; do not retype these numbers. Exact exports:

```ts
export const PROMPT = "the harbor at dawn was";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" quiet", " calm", " still", " empty", " bright", " loud"],
  words: ["quiet", "calm", "still", "empty", "bright", "loud"],
  logits: [3.0, 2.5, 2.0, 1.4, 0.9, 0.2],
  probs: [0.424, 0.257, 0.156, 0.086, 0.052, 0.026],
  target: 0,
  loss: 0.858,
  perplexity: 2.36,
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, layers: 2, heads: 4, kvHeads: 2,
  headDim: 16, hidden: 176, ropeTheta: 500000, eps: 1e-5, params: 125248,
  emb: 16384, lmHead: 16384, finalNorm: 64, layer: 46208,
  layerAttn: 12288, layerFfn: 33792, layerNorms: 128, layersTotal: 92416,
} as const;

export const LLAMA3_8B = {
  vocab: 128256, block: 8192, dModel: 4096, layers: 32, heads: 32, kvHeads: 8,
  headDim: 128, hidden: 14336, ropeTheta: 500000, eps: 1e-5,
  params: 8030261248, emb: 525336576, lmHead: 525336576, finalNorm: 4096,
  layer: 218112000, layerAttn: 41943040, layerFfn: 176160768, layerNorms: 8192,
  layersTotal: 6979584000, tiedParams: 7504924672, untiedExtra: 525336576,
  bf16GB: 16.06, bf16Bytes: 16060522496,
} as const;

export const LLAMA3_70B = {
  vocab: 128256, block: 8192, dModel: 8192, layers: 80, heads: 64, kvHeads: 8,
  headDim: 128, hidden: 28672, ropeTheta: 500000, eps: 1e-5,
  params: 70553706496, emb: 1050673152, lmHead: 1050673152, finalNorm: 8192,
  layer: 855654400, layerAttn: 150994944, layerFfn: 704643072, layerNorms: 16384,
  layersTotal: 68452352000, bf16GB: 141.11, kvBytesPerToken: 327680,
} as const;

export const KV = {
  bytesPerToken: 131072, kibPerToken: 128, mhaBytesPerToken: 524288,
  bytes8k: 1073741824, gib8k: 1, mhaGib8k: 4,
  tinyBytesPerToken: 512, tinyBytes64: 32768, tinyKib64: 32,
  bytes70PerToken: 327680,
} as const;

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05); candidate order. */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  const z = CANONICAL.logits.map((v) => v / t);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Thousands-separated integer string: fmt(8030261248) === "8,030,261,248". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
```

`LLAMA3_70B` is included so 6.2 and 6.3 share the 70B preset numbers. Builders
must not import anything else from `data.ts` without asking the lead.
`layer`, `layerAttn`, `layerFfn` and `layerNorms` are per-layer;
`layersTotal = layers × layer`. `fmt` is for integer counts (parameters, bytes);
render losses, probabilities and GB values with `.toFixed(...)` — `fmt(16.06)`
would print `16`. `CANONICAL.probs` are display-rounded; use `softmaxAt(1)`
when a sum needs full precision.

## Anti-repetition contract — 24-chapter matrix

Each chapter owns ONE primary interaction, ONE visual metaphor and ONE check
format, per this matrix. The "must NOT look like" column is binding against
both GPT-2 (Course 01) and other chapters in this course.

**Forbidden GPT-2 props/scenes — never reuse:** railway switchyard, bead-string
BPE press, parcel-tag conveyor, blown-up blueprint click-to-inspect, card
catalog, seat tickets, LayerNorm wobbly bars + ruler, rolling receipt residual,
library slips QKV, folding screen causal mask, four reading lamps, annotated
code walker + bug toggles, organ pipes/dimmers GELU, bypass conveyor block,
drawer tower voting head, control-room dry run, surprise-o-meter, reverse
returns conveyor, hiker with two memo pads, tape recorder train, raffle drum
sampling, hold shelf KV cache, radio mixing-desk scale, and the GPT-2 fold-out
poster as drawn. **Exception:** 6.3 is the series-signature fold-out poster,
but its art, layout and hotspot texts must be entirely new (harbor lighthouse
elevation, not horizontal board-game bands with numbered pencil rings).

| Ch | Primary interaction (unique) | Visual metaphor / props | Check format → exact answer | Python snippet topic | Must NOT look like (GPT-2 / other chapters) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | **Accordion fortune strip:** step/choose a continuation card and splice it onto the prompt; prediction cards re-weight live; reset | Folded accordion paper oracle strip on a dock board | Tap which extension makes ` quiet` less likely: Strip A `…was so loud that the gulls fled before` vs Strip B `…was almost perfectly`; answer **A**; reveal "context moves the odds" | Stable softmax + argmax over canonical logits → ` quiet [0.424 0.257 0.156 0.086 0.052 0.026]` | Not GPT-2 1.0 switchyard, levers, rail tracks, branch-station boards, or ticket roll; prediction cards are not station signs |
| 1.1 | **Label-maker BPE merge queue:** choose the next most frequent pair from a visible queue of candidates; pieces fuse on a punch-card strip; special-token stamps | Punch-card label maker / ticket laminator with brass slot | Tap the special token that ends a chat turn among 4 stamped tiles (`<\|end_of_text\|>` 128001, `<\|eot_id\|>` 128009, `<\|start_header_id\|>` 128006, `<\|begin_of_text\|>` 128000); answer **`<\|eot_id\|>`**; explain `<\|end_of_text\|>` closes the whole document | Byte-level BPE train + encode on a harbor-themed toy corpus (stdlib `Counter`); print merge list and encode | Not GPT-2 1.1 bead-string press, tally chalkboard, charms, or corpus `" low lower lowest"`; no beads or tally marks |
| 1.2 | **Folded strip with shape sleeves:** press "next panel" or click a panel; live B/T toggles; shape tags slide into paper sleeves | Folded paper strip / route map with paper sleeves | Inline shape slot: tap `w_gate` output shape `(T, 176)` among chips `(T, 64)`, `(T, 32)`, `(T, 176)` | `emb[ids]`, q `(2,5,64)` reshape `(2,5,4,16)`, k/v `(2,5,2,16)`, logits `(B,T,256)`; print shapes | Not GPT-2 1.2 conveyor, suitcases, luggage-tag panel, or rubber-stamp tray |
| 1.3 | **Workbench parts tray + live balance scale:** toggle parts or Tiny/8B mode, click numbered parts; the scale beam tips with weight | Hardware workbench parts tray, balance scale, parts ledger | Tap the heavier silhouette: A `emb` (256×64 = 16,384) vs B one layer's SwiGLU trio (3 × 64×176 = 33,792); answer **B**; reveal flips at 8B (emb 525,336,576 > one layer's trio 176,160,768) | Parameter counter → Tiny 125,248 and 8B 8,030,261,248 with full breakdown | Not GPT-2 1.3 exploded blueprint sheet, drag-to-order slips, or route-stub footer; no `WHAT WE'LL TRAIN` stamp; not 6.2's drafting table |
| 2.0 | **Two-sided ticket rack:** select tokens, compare input row `emb` vs separate output row `lm_head`; toggle "share rows?" shows the separate head adds 525,336,576 at 8B (both tables total 1,050,673,152) | Coat-check ticket rack with two rails (in / out) | Inline pick: which matrix do final logits dot with — `emb` row vs `lm_head` row; answer **`lm_head` row** | `emb[ids]` lookup, untied `lm_head`, print shapes and `emb.size + lm_head.size` = 32,768 for Tiny | Not GPT-2 2.0 card catalog, numbered drawers, or drifting-vector mini-chart |
| 2.1 | **Analog compressor rack:** VU/TENSION needle, LayerNorm vs RMSNorm toggle (subtract mean or keep it), gamma dial, click-a-point readout | Studio compressor rack with needle gauge | Predict new mean for a row with mean 0.8, RMS 2.0 after RMSNorm with γ=1: tiles `0.40` / `0.00` / `1.00`; answer **0.40** (RMS 1.00) | RMSNorm vs LayerNorm on the canon row; print mean/RMS/std before and after | Not GPT-2 2.2 wobbly bar stack, ruler, or gamma/beta slider row |
| 2.2 | **Two turntables with protractors:** step/slide q and k positions; angle = pos × base^(−2i/d); q·k depends only on gap; θ 10,000 vs 500,000 toggle | Record turntables + protractor arcs (harbor radio room) | Query at 2, key at 5 (gap 3); same key vector at 12 → tap query position giving the same q·k among 7 / 9 / 12; answer **9** | RoPE on head_dim 16, θ 500,000, q/k from `default_rng(0)`; dots (2,5) and (12,15) print `2.182` | Not GPT-2 2.1 seat tickets, stamp rail, or swap-sentence demo; no learned position table |
| 2.3 | **Climbing rope with carabiners:** clip attention edit then SwiGLU edit onto the original line; toggle add vs replace; step depth; rope health meter | Climbing rope / safety line with brass carabiners | Choose the missing add in `x = x + ___` from 3 strips: `attn(rmsnorm(x, g1))` / `rmsnorm(x, g1)` / `x`; answer **strip 1** | Two deterministic residual adds (toy functions); print row norm before/after each | Not GPT-2 2.3 rolling receipt or pasted margin edit strips; no paper slips |
| 3.0 | **Tailor's cutting mat:** pattern templates cut `q` 64-wide, `k` 32-wide, `v` 32-wide strips for Tiny; tabs `wq/wk/wv/wo`; KV-head selector changes K/V width; bias tray shows 0 | Tailor's cutting mat, pattern paper, shears, tape measure | Spot the shape: tap K's strip shape among `(T, 64)`, `(T, 32)`, `(T, 16)`; answer **`(T, 32)`** | `x (5,64)` @ `wq (64,64)`, `wk/wv (64,32)`, `wo (64,64)`; print shapes and attn params 12,288 | Not GPT-2 3.0 library slip / spine label / page cards; no three-card fan |
| 3.1 | **Slatted shutter grid:** click a query row, click/arrow across cells, toggle scaling on/off; future cells sit under slats; `1/√16 = 0.25` scale slider | Slatted paper shutter / louvre over a score grid | Row-2 (0-based) 4-cell tear strip: tap the cell hidden from row 2; answer **column 3** (future); gentle reveal | Causal masked softmax T=4 (scale by 1/√D, mask `-inf`, softmax); print rows and row sums 1.0 | Not GPT-2 3.1 folding screen, softmax bar pane, or its fresh-grid quiz; no room divider |
| 3.2 | **Radio patch bay:** click a query plug, see its KV group jack light; toggle MHA vs GQA shrinks KV strips and memory meter 4×; main board Tiny 4 Q / 2 KV, plus an 8B preset (32 Q / 8 KV) that feeds the check; show that GQA stores each KV head once and repeats it at compute time | Radio patch bay with KV jacks 0–7 and query plugs 0–31 | On the 8B preset (32 Q / 8 KV): patch query head 5 → which KV jack? tap among KV 0–7; answer **KV head 1** (`5 // 4`); Tiny aside confirms query 2 → KV 1 (`2 // 2`) | Repeat Tiny K/V 2→4 (B=2, T=5); print `k_rep.shape` `(2, 4, 5, 16)` and attention row sums 1.0 | Not GPT-2 3.2 reading lamps, coloured head showcase, or split/merge slider; not 4.1's fat hose plugboard; patch cords here are thin and labelled by head number |
| 3.3 | **Execution microscope:** click code lines; beside the code a live tensor pane (shape + first values) and stage label; head selector | Fold-out scroll under a brass microscope | Reshape blank in `q = (x @ wq).reshape(___).transpose(0, 2, 1, 3)`: chips `(B, T, 4, 16)` / `(B, T, 2, 16)` / `(B, T, 64)` / `(B, 4, T, 16)`; answer **`(B, T, 4, 16)`** | Full GQA causal attention in NumPy (~18–24 lines), B=2, T=5; output `(2, 5, 64)`, row sums `1.0` | Not GPT-2 3.3 annotated walker with planted-bug tabs/toggles; no bug hunt |
| 4.0 | **Three-channel mixing console / sluice gate:** x feeds gate (SiLU) and up path; product feeds down; gate/up faders; toggle gate off; matrix view | Three-channel mixing desk with sluice gate and faders | Spot the missing matrix: tap the blank in `up = x @ ___` (3-line SwiGLU snippet); chips `w_up` / `w_gate` / `w_down`; answer **`w_up`** | SwiGLU forward T=5, 64→176→64; print shape `(5, 64)` and one rounded value | Not GPT-2 4.0 organ pipes/dimmer bank, GELU vs ReLU curve, or negative-leak story; no GELU here |
| 4.1 | **Heavy hose plugboard block:** drag/tap brass plugs to place RMSNorm before vs after each add; press RUN lever; vertical signal meter | Rubber-hose plugboard / plumbing panel with RUN lever and level gauge | Tap the mini-diagram showing how attention joins: `x + attn(rmsnorm(x))` / `attn(rmsnorm(x))` / `rmsnorm(x + attn(x))`; answer **diagram 2** | 2-layer block loop with toy `rmsnorm / attn / swiglu`; print shape and norm before/after | Not GPT-2 4.1 bypass conveyor, postcard, or workshops; not 3.2's radio jack field (fat hoses, no head numbers) |
| 4.2 | **Two filing cabinets + tray stack:** `emb` and `lm_head` cabinets, 32-layer tray stack, click a tray, candidate dot-product meter; tied/untied toggle shows 525M saving / 8.03B | Two separate filing cabinets + stack of trays + brass meter | Tap the real 8B parameter count: `7.50B` (tied) vs `8.03B` (untied); answer **`8.03B`**; reveal 8,030,261,248 vs 7,504,924,672 | Stack loop + `logits = x @ lm_head.T`; print shapes, Tiny 125,248 and 8B 8,030,261,248 | Not GPT-2 4.2 drawer tower + voting booth tied to `wte`; "nothing is tied" is the headline |
| 4.3 | **Theatre cue strip:** step/click stations; final six candidate cards fan from an envelope with canonical odds; peek residual vector | Stage cue sheet / curtain call with envelope of cards | Tap the second-most-likely card: **` calm`** (0.257); reveal ranking 0.424 > 0.257 > 0.156 > 0.086 > 0.052 > 0.026 | Final `rmsnorm(x, g_f) @ lm_head.T` shape + stable softmax over canonical logits; print rounded probs and their sum | Not GPT-2 4.3 control-room snake track, run button, or top-5 pane |
| 5.0 | **Surprise odometer:** +/- steppers on the target's logit (others shift together); loss needle + odometer wheels; reset to canonical | Brass odometer and gauge board | Visual pair: which gauge card has lower loss — `p(quiet) = 0.90` vs `p(quiet) = 0.20`; answer **0.90**; reveal 0.105 vs 1.609 | Stable log-softmax cross-entropy over canonical logits; print `loss=0.858 ppl=2.36` | Not GPT-2 5.0 surprise-o-meter, draggable brass weight on probability bars, or eyebrow dials |
| 5.1 | **Hydraulic valve wall:** click components (RMSNorm, SiLU gate, up path, add, GQA) to open a local-derivative gauge; "detach gate" toggle; upstream-gradient slider | Hydraulic valve wall with pressure gauges and reverse-flow pipes | Sign slot for gradient on the correct token's (` quiet`) logit: `-0.576` / `+0.424` / `+0.576`; answer **-0.576** (`p − 1`) | CE gradient wrt canonical logits `[-0.576 0.257 0.156 0.086 0.052 0.026]` + SiLU derivative numerical check | Not GPT-2 5.1 reverse conveyor, returns trolley, or torn serrated slips; not 4.1's hose plugboard (valves and dials, no plugs or RUN lever) |
| 5.2 | **Kiln firing curve:** scrubbable LR profile strip (linear warmup, then cosine to 0.1× peak: `peak·step/warmup` while `step < warmup`, then `peak·(0.1 + 0.9·0.5·(1+cos(π·(step−warmup)/(total−warmup))))`), peak-LR and warmup controls, step readout, one weight's AdamW ledger line; presets Tiny lab vs Llama 3-style (peak 3e-4) | Potter's kiln / pyrometer chart with cone markers | At step 0 with warmup, LR = ? tiles `0` / `3e-4` / `3e-5`; answer **0** | Warmup + cosine `lr_at` + one AdamW step with decoupled weight decay; print lr at 4 steps and updated weight | Not GPT-2 5.2 hiker, memo pads, alarm-clock dial, footprints, or 1-D valley plot |
| 5.3 | **Weather-station strip chart:** timeline scrubber + step buttons + Play (only if motion allowed) over real `tinyRun.json`; loss chart, pinned checkpoint sample strips, batch x/y toggle | Barograph / strip-chart recorder on the wall with paper roll | Fixed toy strip `t h e ␣ h a r b o r` (own slip, independent of playhead/toggle): tap the target for input slot `x[2]` (`e`); answer **`␣`**; reveal `y[2] = ␣ = x[3]` | Shifted targets `x = ids[:-1]`, `y = ids[1:]` on toy ids; print shapes and pairs | Not GPT-2 5.3 tape recorder/reels, rewritten text box, or a check attached to the live batch row |
| 6.0 | **Funnel & drop tube:** six glass tubes whose widths are renormalized odds; Temperature, top-k, top-p controls; "Drip" draws from the fixed `default_rng(0)` uniform stream; greedy toggle | Lab funnel / drip stand with six glass tubes and a paper strip | Tap the tube diagram showing T→0 among three mini sets (flat / leaning / one full ` quiet` tube, five empty); answer **all mass on ` quiet` 100%** | Temp + top-p filter + seeded `default_rng(0)` choice; T=0.7, top-p 0.90 → `kept [0, 1, 2] -> [0.578 0.283 0.139]`, `picked ' calm'` | Not GPT-2 6.0 raffle drum, ticket stubs on a wire, cut tickets, or cumulative strip |
| 6.1 | **Warehouse pallet rack:** choose MHA (32 KV), GQA (8 KV) or Tiny (2 KV); context slider 0–8192; pallets stack in 128 KiB boxes; recompute vs cache pass counter | Warehouse pallet rack with stencilled boxes | 8,192 tokens with 8B GQA = ? tiles `1 GiB` / `4 GiB` / `16 GiB`; answer **1 GiB** | `kv_bytes(heads, layers, head_dim, bytes_per)`; print per-token and 8,192 totals: MHA 4 GiB, GQA 1 GiB; Tiny 512 B / 32 KiB | Not GPT-2 6.1 hold shelf, serving hatch, two-lane odometers, or K/V card tray; no cards |
| 6.2 | **Architect's scale table:** sliders layers, width, Q heads, KV heads, FFN hidden, vocab, context; presets Tiny / 8B / 70B; live params, BF16 GB, KV cache; "8B exact" stamp | Architect's drafting table with slide rule and brass calipers | Which adds more at fixed 8B shape: double vocab (128,256→256,512, +1.05B) or double d_model (4,096→8,192, +10.18B with head_dim 128, 64 Q heads and hidden 14,336 fixed)? answer **d_model** | Param counter breakdown for 8B: emb, per layer, layers total, final norm, total 8030261248, BF16 16.06 GB | Not GPT-2 6.2 radio bench, rotary pointer dials, knife-switch vocab lever, target card, or curling receipt |
| 6.3 | **Pull-out field guide:** harbor-lighthouse elevation with hotspot plaques (tap/hover, one active reminder card, no quiz); checklist is a record, not a test | Lighthouse keeper's fold-out field guide: harbor, breakwater, keeper's logbook | **None** (no quiz; "You built it" checklist pre-ticked) | 10–14-line whole-model recap / config summary with tested output (e.g. tiny forward `(1,5,64)` → logits `(1,5,256)`, params 125,248) | Series-signature poster allowed, but NOT GPT-2's layout: no numbered pencil rings in horizontal bands, no red vertical `TRAIN IT` strip, no `Six sentences to keep`, no logits bars + raffle row |

**Neighbour separations (also binding):** across the course, no two chapters may
share chrome. 1.0's loose accordion oracle ≠ 1.2's long folded route strip with
sleeves; 1.1's punch-card laminator ≠ 2.0's coat-check rails; 2.1's single VU
compressor ≠ 5.0's odometer or 5.1's gauges; 2.3's continuous rope ≠ 4.1's fat
hoses; 3.0's cutting mat ≠ 3.3's lens-lit scroll; 3.1's flat louvre ≠ 1.2's
fold; 4.0's three faders ≠ 4.1's plugs or 5.2's kiln chart; 5.1's valve wall ≠
4.1's hose plugboard; 4.2's two
cabinets ≠ 2.0's rack or 6.1's pallets; 4.3's once-fanned cards ≠ 1.0's live
oracle or 6.0's tubes; 5.2's kiln curve has no run data, 5.3's barograph does;
6.1's uniform boxes ≠ 2.0's tickets; 6.2's drafting table ≠ 1.3's workbench or
6.1's rack; 6.3's continuous elevation ≠ 1.3's parts tray.

**Check-format rules:** every check lives in the flow of the page (margin prompt,
inline slot, tear strip, flap, tap-a-tile), never a bordered QuizCard clone.
No two chapters in this course share the same check chrome. Correct answer:
mint drawn tick/stamp + one-sentence explanation in body font. Miss: gentle
pencil nudge naming the intuition, no red X, no "Wrong", retries free. Every
option is a real button with a ≥ 44px hit area, keyboard reachable, and state
announced via `aria-live="polite"`.

## Blueprint format (exact headings, one file per lesson)

Write `design/llama3/lesson-N.md`:

```
# Lesson N — <lesson title>  (tab: "<lesson tab>")

**Promise:** <exact lesson promise from the metadata table>
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this lesson, and how it differs from GPT-2 and its neighbours.
**Code thread:** files/functions introduced and carried forward; weight/shape names.
**Real result by the end:** what the learner can explain and run.

## N.0 — <tab> · "<chapter title>"
- **Intro (one line, shown under the title):** <exact intro from the metadata table>
- **Why this, now:** 1–2 sentences of plain-language motivation.
- **Main visual:** exact scene, objects, labels, layout at 608px; how it simplifies at 480px, 350px and 280px; what animates and the complete static reduced-motion pose.
- **Interaction:** initial state, every control, state transitions, exact feedback/nudges, keyboard and tap fallbacks, aria-live behaviour. Must match the matrix row.
- **Copy:** exact page copy: paragraphs, labels, arrow notes, caption/bridge, plus the prose word count (≤ 110, excluding labels/code/feedback).
- **Check yourself:** format, placement, exact prompt, options/answer, gentle nudge for every miss, reveal, keyboard/tap, and how retries stay open.
- **Python snippet:** filename, exact tested code, exact output block, one or two "point at" labels.
- **Numbers:** every value used and its provenance (brief, `data.ts`, snippet run, `tinyRun.json` field).
- **Hand-drawn details:** 2–4 specific arrows/underlines/stamps/tape notes that carry meaning, not decoration.
- **Avoid:** traps specific to this chapter (repetition with GPT-2 or earlier chapters, clutter, wrong intuitions, invented facts).
- **Implementation hints:** React state, shared kit pieces, data imports, responsive/container-query notes, local helpers.
```

No "TBD" copy anywhere. The only external references allowed are the
`tinyRun.json` fields in 5.3: name the field and the formatting rule, and never
print a placeholder value — the UI reads the file at build time. 5.3's blueprint
is verified against the real JSON once it lands.

## Deliverable checklist for each writer

- File exists at `design/llama3/lesson-N.md` with the exact headings above; lesson
  title/tab/promise and all four chapter tabs/titles/intros match the metadata
  tables character-for-character; no TBD copy.
- All four chapters match their matrix row and avoid all forbidden GPT-2 and
  cross-chapter repetitions; no box-inside-box; no emoji; prose ≤ 110 words
  with count stated.
- Every check has an exact prompt, every option's nudge, the correct reveal,
  keyboard/tap notes, and keeps retries open with no red X / "Wrong".
- Every `python3` snippet was actually run (NumPy 2.5.4) and its exact output
  is pasted; every number traces to the brief, `data.ts`, the snippet, or
  `tinyRun.json`; shapes and weight names follow the shared conventions.
- Stay in your assigned lesson; do not write other lessons' files or edit
  anything under `src/`.
