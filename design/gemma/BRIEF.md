# Building LLM · Course 06 — Re-building Gemma 2

This brief is the shared source of truth for the six lesson writers (one file
each: `design/gemma/lesson-N.md`) and the six builders. Read `../../design.md`
first for the visual system and the Field Notes voice. Course 06 lives in the
same notebook universe as Courses 01–04, but it is its own build: **do not
reuse scenes, props, interactions, check chrome or copy moves from GPT-2,
Llama 3, BERT, Mixtral, or the planned Qwen night-market course** (see the
anti-repetition contract).

## The series, learner, promise and story world

**Building LLM** — replicate popular models from scratch. Course 06:
**Re-building Gemma 2**. Python + NumPy + stdlib only, no ML/algorithm
libraries.

- **Learner:** a curious adult who can read simple Python and remembers almost
  no linear algebra. Every formula arrives as a picture first, then as a short
  runnable NumPy snippet. They leave able to explain and rebuild Gemma 2's
  forward pass — embedding scale, unit-offset RMSNorm, RoPE, grouped attention
  with alternating local/global windows and a 50·tanh score cap, tanh-GELU
  GeGLU, sandwich norms, tied head with a 30·tanh logit cap, loss, backprop,
  sampling, KV cache and the 2B/9B/27B scale — one NumPy array at a time.
- **Course promise (one line):** Same next-token job, rebuilt as a Gemma 2
  glassworks: 256,000 catalog pieces, sandwich norms, tanh-GELU, softcaps and
  tied rows — scaled from a 139,840-parameter Tiny Gemma to 27B.
- **Structure:** 6 lessons × 4 chapters = 24 short chapters. Each chapter has
  one big visual/interaction, one "check yourself" beat inline in the page, and
  one compact Python snippet. Each lesson is four beats: hook → mechanism →
  nuance → build/use it. 6.3 is the field-guide finale: no check, one recap
  snippet.
- **Running story world — the glassworks at the dunes.** A workshop on pale
  dunes where sand becomes glass, glass becomes lenses, and a catalog wall
  holds the finished stock. The canonical prompt is
  `"the glassblower shaped the"`; Tiny Gemma trains on a glassworks verse
  corpus; the final field guide is a cutaway elevation of the glassworks from
  furnace to showroom. Glass, lenses, brass mounts, the furnace, the annealing
  lehr, the lens bench and the showroom are the shared material. Each chapter
  still gets its own physically specific metaphor from the matrix below — do
  not reuse a lighthouse, harbor, bindery, railway station, or night market.

## Exact metadata (single source of truth)

Blueprint writers must copy **lesson title, lesson tab, lesson promise, chapter
tab, chapter title and intro** from these tables verbatim: headings are
`## N.M — <tab> · "<chapter title>"`, the lesson header line is
`# Lesson N — <lesson title>  (tab: "<lesson tab>")`, the `**Promise:**` line
equals the lesson promise, and the `**Intro (one line, shown under the title):**`
line equals the chapter intro character-for-character. The lead syncs
`src/content/gemma.ts` to these tables; do not paraphrase. The `·`, `×`, `√`
and `θ` characters in chapter tabs/titles/intros are literal UI characters
(not Markdown); the backticks used elsewhere in this brief are Markdown code
spans and must never be rendered as backtick glyphs.

### Lessons

| # | Lesson tab | Lesson title | Lesson promise (exact) |
| --- | --- | --- | --- |
| 1 | First pane | The glassworks guesser | Same next-token job, new glassworks: 256 raw byte ids, grouped attention, GeGLU, sandwich norms, softcaps and tied rows, all mapped onto a 139,840-parameter Tiny Gemma. |
| 2 | Ground glass | Rows ground clean | Every token id pulls a row from the catalog, scaled by 8; unit-offset RMSNorm trims it, RoPE turns its pairs, and a sandwich of norms carries the glass forward. |
| 3 | Through glass | Attention through glass | Three unbiased projections, near and far attention windows, a 50·tanh score cap, and all of Gemma 2's attention written out in NumPy. |
| 4 | Furnace cell | The furnace cell | A tanh-gated GeGLU feed-forward, four norms around two adds, a tied output head with its own 30·tanh cap, and a full dry run to the canonical six odds. |
| 5 | Firing run | Firing the workshop | Measure surprise, send blame back through the softcaps and the tied catalog, follow the lab's own AdamW recipe, and press play on a real Tiny Gemma run. |
| 6 | Showroom | Showroom at the dunes | Sample with temperature, top-k and top-p, size a two-sash KV cache, turn the dials to 2B, 9B and 27B, and fold the whole glassworks onto one field-guide page. |

Shell note for the lead: lesson tabs run up to 13 characters ("Through glass");
fit the six top-edge tabs on one line at ≥1080px (tighter padding or ~1.02rem
label size) rather than renaming them. The 3.0 tab is `Q · K · V` (9 characters
including spaces and middle dots).

### Chapters (24 unique tabs ≤ 10 chars; all intros ≤ 115 chars)

| Ch | Tab | Chapter title | Intro (exact, one line) | Chars |
| --- | --- | --- | --- | --- |
| 1.0 | One guess | The next lens, one guess. | Gemma 2 still does one job: guess the next token. Meet the glassworks where every piece is built around that guess. | 115 |
| 1.1 | Catalog | 256,000 lenses in the catalog. | Gemma 2's SentencePiece vocabulary holds 256,000 pieces; the Tiny lab reads raw bytes instead. | 94 |
| 1.2 | Shapes | Rows ride the bench in arrays. | A batch of token ids rides the Gemma pipeline; each stage stamps its shape on the glass. | 88 |
| 1.3 | Parts list | Tiny Gemma, 139,840 numbers. | Tiny Gemma on the pegboard: 139,840 numbers, two layers, and every Gemma 2 trick in miniature. | 94 |
| 2.0 | Embedding | A catalog row, magnified ×8. | Each token id picks one row from the catalog, scaled by √64 = 8 on the way in. | 78 |
| 2.1 | RMSNorm | Zero means one. | RMSNorm divides a row by its root-mean-square, then applies (1 + w) — and w starts at zero. | 91 |
| 2.2 | RoPE | Seats turn the pair. | Gemma 2 rotates each query/key pair by an angle set by the token's seat, with θ = 10,000. | 89 |
| 2.3 | Sandwich | Clean on both sides. | Every Gemma 2 sublayer is wrapped in two RMSNorms: a pre-norm before it and a post-norm after it. | 97 |
| 3.0 | Q · K · V | Three projections, no biases. | One row meets four matrices: query, key, value and output. Gemma 2 adds no bias; 4 query heads share 2 KV heads. | 112 |
| 3.1 | Windows | Near layer, then far layer. | Layer 0 looks only 8 tokens back; layer 1 sees the whole prompt. The attention width differs from the row width. | 112 |
| 3.2 | Softcap | Squeeze the scores, not the odds. | Gemma 2 squashes every attention score with 50·tanh(x/50) before masking and softmax. | 85 |
| 3.3 | In NumPy | Attention, window by window. | All of Gemma 2's attention in one function: project, reshape, rotate, cap, mask, mix. | 85 |
| 4.0 | GeGLU | Two bellows, one gate. | Gemma 2's feed-forward block multiplies a tanh-GELU gate by an up path, then sends the result down. | 99 |
| 4.1 | Block | Four dials around two adds. | A Gemma 2 layer is attention and GeGLU, each wrapped in pre- and post-norms, added back to the stream. | 102 |
| 4.2 | Tied head | The catalog closes the loop. | Gemma 2 ties its output head to the embedding catalog, then caps the final logits with 30·tanh(x/30). | 101 |
| 4.3 | Dry run | The prompt reaches six odds. | Follow a 26-byte prompt all the way through Tiny Gemma and read its six next-token probabilities. | 97 |
| 5.0 | Loss | What the right lens cost. | The right answer was ' lens'. Cross-entropy takes the probability Gemma 2 gave it and reads off the surprise. | 109 |
| 5.1 | Backprop | Blame runs back through glass. | Blame flows back through the softcaps, the tied catalog, every norm and every tanh, starting at softmax. | 104 |
| 5.2 | AdamW | Our recipe, two running ledgers. | The lab's own warmup-and-cosine schedule drives AdamW, while two running ledgers steer each weight. | 99 |
| 5.3 | Train | A real run, cooled to a sentence. | A real Tiny Gemma training run: loss falls, blank glass turns into a glassworks sentence. | 89 |
| 6.0 | Sampling | Split the beam, pick one. | Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps going. | 98 |
| 6.1 | KV cache | Two sashes, two sizes. | Generation caches keys and values. Gemma 2 alternates local and global attention, so the cache grows in two sizes. | 114 |
| 6.2 | Scale | Three finished lenses: 2B, 9B, 27B. | Grow the layers, widen the row, set the query scale, and the count climbs to 2B, 9B and 27B. | 92 |
| 6.3 | One page | The glassworks, on one page. | Fold it out. Every piece of Tiny Gemma and the three Gemma 2 sizes in one glassworks drawing. | 93 |

Tab lengths were checked in Python: all 24 tabs unique, longest is `Parts list`
(10 chars); all 24 chapter titles unique; intros run 78–115 chars.

## Canon: Tiny Gemma and the Gemma 2 family (verified numbers)

Every chapter uses these numbers; never retype a conflicting value. All were
re-derived with Python 3 + NumPy 2.5.4 and checked against Google's Gemma 2
model card and the released Hugging Face configs. `GB` is decimal (1e9 bytes),
`GiB` is binary (2^30 bytes), `KiB`/`MiB` are binary (2^10 / 2^20 bytes).

| knob | Tiny Gemma (we build) | Gemma 2 2B | Gemma 2 9B | Gemma 2 27B |
| --- | --- | --- | --- | --- |
| vocab_size | 256 (raw bytes, lab) | 256,000 | 256,000 | 256,000 |
| context (block_size) | 64 | 8,192 | 8,192 | 8,192 |
| d_model | 64 | 2,304 | 3,584 | 4,608 |
| n_layers | 2 | 26 | 42 | 46 |
| query heads | 4 | 8 | 16 | 32 |
| KV heads | 2 (group 2) | 4 (group 2) | 8 (group 2) | 16 (group 2) |
| head_dim | 16 | 256 | 256 | 128 |
| attention width (heads × head_dim) | 64 | 2,048 | 4,096 | 4,096 |
| GeGLU hidden | 256 (4 × d_model) | 9,216 (4 ×) | 14,336 (4 ×) | 36,864 (8 ×) |
| attention window | layer 0 local 8; layer 1 global | sliding 4,096; alternating local/global, layer 0 local | same | same |
| query_pre_attn_scalar | 16 (1/√16 = 0.25) | 256 (1/16 = 0.0625) | 256 (1/16 = 0.0625) | 144 (1/12 ≈ 0.0833) |
| attention logit softcap | 50 | 50 | 50 | 50 |
| final logit softcap | 30 | 30 | 30 | 30 |
| activation | gelu_pytorch_tanh | gelu_pytorch_tanh | gelu_pytorch_tanh | gelu_pytorch_tanh |
| RoPE theta | 10,000 | 10,000 | 10,000 | 10,000 |
| RMSNorm eps | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| norm weights | unit-offset `(1 + w)`, w init 0 | same | same | same |
| norms per layer | 4 + final norm | 4 + final norm | 4 + final norm | 4 + final norm |
| biases | none | none (`attention_bias: false`) | none | none |
| LM head | tied to `emb`; no separate `lm_head` | tied (`tie_word_embeddings: true`) | tied | tied |
| parameters | 139,840 | 2,614,341,888 | 9,241,705,984 | 27,227,128,320 |
| bf16 weights | — (lab fp32: 559,360 B) | 5,228,683,776 B = 5.23 GB / 4.87 GiB | 18,483,411,968 B = 18.48 GB / 17.21 GiB | 54,454,256,640 B = 54.45 GB / 50.71 GiB |
| KV cache, bf16, full 8,192 | fp32 512 B/token; 32 KiB at 64 | 104 KiB/token; 832 MiB | 336 KiB/token; 2,688 MiB | 368 KiB/token; 2,944 MiB |
| KV cache, local cap on | — | 624 MiB (208 + 416) | 2,016 MiB (672 + 1,344) | 2,208 MiB (736 + 1,472) |

**Tiny Gemma — 139,840 parameters.** `emb` 256 × 64 = 16,384 (tied; there is
**no separate `lm_head`**); final norm 64; 2 layers × 61,696 = 123,392. One
layer: attention **12,288** (`wq` 4,096 + `wk` 2,048 + `wv` 2,048 + `wo` 4,096)
+ GeGLU **49,152** (3 × 64 × 256) + four norms **256** (4 × 64). Check:
`emb` + final norm + 2 layers = 16,384 + 64 + 123,392 = **139,840**. Float32 weights = **559,360 bytes = 546.25 KiB**. An untied
extra head would add 16,384 (total 156,224). Tiny KV cache in float32:
2 (K and V) × 2 layers × 2 KV heads × 16 head_dim × 4 bytes = **512
bytes/token**; 64 tokens = 32,768 bytes = **32 KiB**.

**Gemma 2 2B — 2,614,341,888 parameters.** `emb` 256,000 × 2,304 =
589,824,000; final norm 2,304; 26 layers × **77,865,984** = 2,024,515,584. One
layer: attention **14,155,776** (`wq` 4,718,592 + `wk` 2,359,296 + `wv`
2,359,296 + `wo` 4,718,592; q/o are (2304, 2048)/(2048, 2304), k/v are
(2304, 1024)) + GeGLU **63,700,992** (3 × 2304 × 9216) + norms 9,216. Untied
counterfactual: +589,824,000 = **3,204,165,888**. bf16 =
**5,228,683,776 B = 5.23 GB / 4.87 GiB**. KV bf16: 2 × 26 × 4 × 256 × 2 =
**106,496 B = 104 KiB/token**; 8,192 tokens = 872,415,232 B = **832 MiB**. With
local layers capped at 4,096: 13 × 4,096 B × 4,096 = 218,103,808 B = **208
MiB** plus 13 × 4,096 B × 8,192 = 436,207,616 B = **416 MiB** → 654,311,424 B
= **624 MiB**.

**Gemma 2 9B — 9,241,705,984 parameters.** `emb` 256,000 × 3,584 =
917,504,000; final norm 3,584; 42 layers × **198,195,200** = 8,324,198,400. One
layer: attention **44,040,192** (`wq` 14,680,064 + `wk` 7,340,032 + `wv`
7,340,032 + `wo` 14,680,064; q/o are (3584, 4096)/(4096, 3584), k/v are
(3584, 2048)) + GeGLU **154,140,672** (3 × 3584 × 14336) + norms 14,336.
Untied counterfactual: 10,159,209,984. bf16 =
**18,483,411,968 B = 18.48 GB / 17.21 GiB**. KV bf16: **344,064 B = 336
KiB/token**; 8,192 tokens = 2,818,572,288 B = **2,688 MiB**. Local cap: 21 ×
8,192 B × 4,096 = 704,643,072 B = 672 MiB plus 21 × 8,192 B × 8,192 =
1,409,286,144 B = 1,344 MiB → **2,016 MiB**.

**Gemma 2 27B — 27,227,128,320 parameters.** `emb` 256,000 × 4,608 =
1,179,648,000; final norm 4,608; 46 layers × **566,249,472** = 26,047,475,712.
One layer: attention **56,623,104** (`wq` 18,874,368 + `wk` 9,437,184 + `wv`
9,437,184 + `wo` 18,874,368; q/o are (4608, 4096)/(4096, 4608), k/v are
(4608, 2048)) + GeGLU **509,607,936** (3 × 4608 × 36864) + norms 18,432. Untied
counterfactual: 28,406,776,320. bf16 = **54,454,256,640 B = 54.45 GB / 50.71
GiB**. KV bf16: **376,832 B = 368 KiB/token**; 8,192 tokens = 3,087,007,744 B
= **2,944 MiB**. Local cap: 23 × 8,192 B × 4,096 = 771,751,936 B = 736 MiB
plus 23 × 8,192 B × 8,192 = 1,543,503,872 B = 1,472 MiB → **2,208 MiB**.

Parameter formula used everywhere:
`emb (V·C) + final norm (C) + layers × layer`, with
`layer = attn + GeGLU + 4·C`, `attn = wq + wk + wv + wo`, `GeGLU = 3·C·F`;
no biases. `emb` is shared with the output projection, so it appears once.

**Gemma 2 quirks to keep faithful:**

- **Attention width ≠ hidden width.** The query/output width is
  `heads × head_dim`: 2B 2,048 vs hidden 2,304; 9B 4,096 vs hidden 3,584; 27B
  4,096 vs hidden 4,608. So `wq (C, H·D)` and `wo (H·D, C)` are non-square for
  all three real sizes; `wk`, `wv` map `C → KV·D`. Tiny Gemma is square only by
  coincidence (`H·D = 4×16 = 64 = C`). 3.0, 6.2 and 6.3 must say this.
- **Query scale uses `query_pre_attn_scalar`, not head_dim.** 2B and 9B use 256
  (= their head_dim; `1/√256 = 1/16 = 0.0625`). 27B uses **144** while its
  head_dim is 128, so its scale is **`1/√144 = 1/12 ≈ 0.0833`**, not 0.0884
  (`1/√128`). Tiny uses 16 (`1/√16 = 0.25`).
- **GeGLU hidden width:** 2B `9216 = 4 × 2304`; 9B `14336 = 4 × 3584`; 27B
  `36864 = 8 × 4608`. Tiny `256 = 4 × 64`. State the 27B ratio (8×) only where
  6.2/6.3 show scales; never "all are 4×".
- **Alternating local/global attention:** sliding window **4,096**; layer 0 is
  local, layer 1 global, alternating. 2B has 13 local + 13 global layers, 9B
  21 + 21, 27B 23 + 23. Tiny: layer 0 local window **8**, layer 1 global. Local
  mask: `j <= i` **and** `i - j < W` (so the current seat is visible; row 10
  with W=8 sees columns 3–10).
- **Attention logit softcap 50, before the mask and softmax:**
  `scores = scores * scale`; `scores = 50 * tanh(scores / 50)`; then mask with
  `-inf`; then softmax. Masking must come after the cap (never cap `-inf`).
- **Final logit softcap 30, after the tied projection:**
  `logits = x @ emb.T` (raw embedding matrix, not ×8), then
  `logits = 30 * tanh(logits / 30)`, then softmax. Never cap twice: the
  canonical six logits are already final capped logits.
- **Embedding lookup is scaled by √hidden.** `x = emb[ids] * sqrt(C)`: Tiny
  ×8; 2B ×48; 9B ×√3584 ≈ 59.87; 27B ×√4608 ≈ 67.88. The output projection
  still uses the **raw, unscaled** `emb`.
- **RMSNorm with unit-offset weights.** `rmsnorm(x, w) = x / sqrt(mean(x²) +
  eps) * (1 + w)`, eps 1e-6, no mean subtraction, no beta. `w` is initialized
  to zeros, so `(1 + w)` starts at one. Four norms per layer, named exactly
  `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
  `post_feedforward_layernorm`, plus the final norm (`final_norm` in this
  course). Layer equations:
  - `x = x + post_attention_layernorm(attn(input_layernorm(x)))`
  - `x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))`
  - after the stack: `x = rmsnorm(x, final_norm)` (no residual after it)
  This "sandwich" pair of pre- and post-norms around each sublayer is Gemma 2's
  signature; 2.3 and 4.1 must make it the headline.
- **GeGLU feed-forward:** `mlp(z) = (gelu_tanh(z @ w_gate) * (z @ w_up)) @
  w_down`, with `gelu_tanh(x) = 0.5x(1 + tanh(sqrt(2/π)(x + 0.044715x³)))`
  (`hidden_act: gelu_pytorch_tanh`). It is not SiLU/SwiGLU; there is still a
  small negative dip near −0.16 (4.0's check point).
- **Tied head:** `tie_word_embeddings: true`, no separate `lm_head`;
  `logits = x @ emb.T`. Tied saves 16,384 (Tiny) and 589,824,000 (2B). Never
  describe Gemma 2 as having an untied head.
- **No biases anywhere:** `attention_bias: false`, and no bias on any
  projection or norm.
- **Tokenizer facts (real Gemma 2):** SentencePiece vocabulary of **256,000**
  pieces. Special IDs: `<pad>` 0, `<eos>` 1, `<bos>` 2, `<unk>` 3,
  `<start_of_turn>` 106, `<end_of_turn>` 107. Released configs list
  `vocab_size: 256000`; some paper tables print 256,128. This course uses
  **256,000 everywhere** and never builds UI around 256,128; at most 1.1 copy
  may note in one clause that paper tables can print 256,128.
- **Lab vs real tokenizer:** chapter 1.1 teaches the real 256,000-piece
  SentencePiece catalog, the `▁` space marker and the special IDs; the toy
  encoder in S1.1 is explicitly illustrative (ids 0–24). The Tiny Gemma lab
  reads **raw bytes (vocab 256)** so training finishes on a laptop. Say this
  once, without apology (same convention as GPT-2 / Llama 3 / Mixtral). The
  prompt `"the glassblower shaped the"` is exactly 26 bytes.
- **Training facts (locked; Google model card only):** 2B and 9B are distilled
  from 27B; tokens seen: 2B **2T**, 9B **8T**, 27B **13T**; 2B and 9B were
  trained with knowledge distillation. Do **not** invent Gemma 2 learning
  rates, warmup steps, batch sizes, dataset mixes, optimizers or benchmark
  numbers. The warmup/cosine schedule and AdamW settings in 5.2/5.3 are the
  **lab's own recipe**, never a reported Gemma 2 setting (5.2 must say so on
  screen).
- **KV nuance:** the cache stores K and V only (no softmax scores), bf16 for
  real sizes, fp32 for the Tiny lab. Full-context numbers above assume all
  layers keep 8,192 tokens; with the local window enforced, the half of layers
  that are local need at most 4,096 tokens each, giving the capped totals above
  (2B 624 MiB, 9B 2,016 MiB, 27B 2,208 MiB). That capped total is a
  window-capped ceiling for the cache, not a new full-context figure.

**Weight names (use everywhere):** `emb (vocab, C)` (tied; no `lm_head`);
per layer `wq (C, H·D)`, `wk (C, KV·D)`, `wv (C, KV·D)`, `wo (H·D, C)`,
`w_gate (C, F)`, `w_up (C, F)`, `w_down (F, C)`, norm collars `n_in`, `n_post_a`,
`n_pre_f`, `n_post_f` (each `(C,)`); final norm `n_f (C,)`. Norm weights are
applied as `(1 + w)` and initialized to zeros. `logits = softcap(rmsnorm(x, n_f)
@ emb.T, 30)`.

**Provenance.** Google's Gemma 2 model card (2B/9B/27B; distillation and tokens
seen) and the released Hugging Face configs (`hidden_size`, `intermediate_size`,
`num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`,
`head_dim`, `vocab_size`, `max_position_embeddings`, `sliding_window`,
`rope_theta`, `rms_norm_eps`, `hidden_activation: gelu_pytorch_tanh`,
`attention_bias: false`, `tie_word_embeddings: true`, `attn_logit_softcapping:
50.0`, `final_logit_softcapping: 30.0`, `query_pre_attn_scalar` 256 / 256 /
144). All arithmetic, distributions and 24 snippets below were run with
`python3` + NumPy 2.5.4 before this brief was written.

## One canonical next-token distribution (chapters 1.0, 4.3, 5.0, 5.1, 6.0)

Do **not** reuse GPT-2's cat table, Llama 3's harbor table, or Mixtral's
station table. Use this exact table wherever a next-token distribution is shown
by hand:

```
prompt:      "the glassblower shaped the"   (26 characters, 26 raw bytes)
candidates:  [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits:      [ 3.1,     2.6,    2.0,    1.4,    0.8,    0.2   ]   (final, after 30·tanh(x/30))
probs (T=1): [ 0.439,   0.266,  0.146,  0.080,  0.044,  0.024 ]   (full: 0.439104, 0.266330, 0.146165, 0.080217, 0.044024, 0.024161)
target:      index 0, " lens"
loss:        -ln(0.439104) = 0.823020 → 0.823      perplexity = e^loss = 2.27737 → 2.28
CE gradient: probs - one-hot(target) = [-0.561, 0.266, 0.146, 0.080, 0.044, 0.024]
```

Rounded probs sum to **0.999** (0.439+0.266+0.146+0.080+0.044+0.024), not 1 —
say "rounding leaves 0.999; the unrounded odds sum to 1" and use
`softmaxAt(1)` when a sum must be exact. Token strings keep the leading space;
`CANONICAL.words` holds trimmed words. Verified stable-softmax output with
NumPy print precision 3: ` lens [0.439 0.266 0.146 0.08  0.044 0.024]` and
`probs.sum()` prints `1.000`. The canonical six logits are **already after the
final 30·tanh softcap**; do not apply `softcap` again in 4.3, 5.0, 5.1 or 6.0.

**1.0 toy word-swap re-weight (toy, for feel only — not a real Gemma 2
forward pass).** The 1.0 scene starts from `CANONICAL.logits` and adds one fixed
delta vector per active tile, then takes a fresh stable softmax. The four tiles
are independent; with several on, add their deltas. Display odds at 3 dp.

| Tile on | Delta (lens, bowl, vase, pane, bead, flame) | Logits | Probs (3 dp) | Top |
| --- | --- | --- | --- | --- |
| none (base) | [0, 0, 0, 0, 0, 0] | [3.1, 2.6, 2.0, 1.4, 0.8, 0.2] | [0.439, 0.266, 0.146, 0.080, 0.044, 0.024] | lens |
| glassblower → kiln | [-1.6, 0.4, 1.2, 0.0, -0.2, 0.6] | [1.5, 3.0, 3.2, 1.4, 0.6, 0.8] | [0.078, 0.351, 0.429, 0.071, 0.032, 0.039] | vase |
| shaped → cooled | [-1.2, 0.2, 0.4, 1.9, 0.5, -0.3] | [1.9, 2.8, 2.4, 3.3, 1.3, -0.1] | [0.102, 0.250, 0.167, 0.412, 0.056, 0.014] | pane |
| opening the → a | [-0.8, 1.1, 0.6, 0.0, 0.1, -0.2] | [2.3, 3.7, 2.6, 1.4, 0.9, 0.0] | [0.140, 0.566, 0.189, 0.057, 0.034, 0.014] | bowl |
| clip ending ` molten` | [-1.2, 2.2, 0.8, -0.2, 0.0, 1.4] | [1.9, 4.8, 2.8, 1.2, 0.8, 1.6] | [0.043, 0.783, 0.106, 0.021, 0.014, 0.032] | bowl |

With all three word swaps on (no ending): logits `[-0.5, 4.3, 4.2, 3.3, 1.2,
0.3]`, probs `[0.004, 0.427, 0.386, 0.157, 0.019, 0.008]` (3-dp rounding sums to
1.001), top ` bowl`. The check state is base + ` molten` → ` bowl` at 0.783;
with ` molten` on, ` bowl` leads in every tile combination (top odds
0.661–0.895). The `the → a` tile is the opening `the` (the prompt starts "a
glassblower..."). Label the board "toy re-weight" so no one mistakes the deltas
for measurements.

## Verified check/demo anchors used across lessons

All values below were confirmed with Python; blueprints must stay consistent
with them.

- **1.0 check:** base + toy ending ` molten` gives logits `[1.9, 4.8, 2.8, 1.2,
  0.8, 1.6]`, probs `[0.043, 0.783, 0.106, 0.021, 0.014, 0.032]`; answer
  **` bowl`** (0.783). ` lens` falls from 0.439 to 0.043.
- **1.1 toy encoder:** `"the glassblower"` → `['<bos>', '▁the', '▁glass',
  'blow', 'er']` = 5 pieces (ids 2, 4, 5, 8, 9); `"gemma 2"` → `['<bos>',
  '▁gemma', '▁', '2']` = **4** pieces (ids 2, 6, 7, 10); `"27b"` → `['<bos>',
  '▁', '2', '7', 'b']` = 5 pieces (ids 2, 7, 10, 11, 12). Check flaps 3 / **4**
  / 5 → 4. Real special IDs: `<pad>` 0, `<eos>` 1, `<bos>` 2, `<unk>` 3,
  `<start_of_turn>` 106, `<end_of_turn>` 107; real vocab 256,000.
- **1.2 shapes:** B=2, T=5: `ids (2, 5)`, `x (2, 5, 64)`, `q (2, 4, 5, 16)`,
  `k, v (2, 2, 5, 16)`, `gate (2, 5, 256)`, `logits (2, 5, 256)`. Check answer
  **256**.
- **1.3 parts:** attn 12,288; GeGLU 49,152; norms 256; layer 61,696; `emb`
  16,384; final norm 64; total **139,840**; fp32 **559,360 B = 546.25 KiB**;
  untied extra 16,384 → 156,224. Impostor tag: **`separate lm_head`**.
- **2.0 check panes:** raw row for byte 116 (`t`) = `[0.5, -1.0, 0.25, 0.75]`;
  ×8 = **`[4.0, -8.0, 2.0, 6.0]`**; ×1/8 = `[0.0625, -0.125, 0.03125,
  0.09375]` → display `[0.06, -0.13, 0.03, 0.09]`. Snippet row 116 first three
  scaled values: `[-7.131, -7.559, 1.286]`.
- **2.1 RMSNorm:** canon row `[1.2, -0.8, 2.4, -2.8]` has RMS **1.9799** and
  `xhat = [0.6061, -0.4041, 1.2122, -1.4142]`; with `w = [0.1, -0.05, 0.2,
  0.05]`, unit-offset output `[0.6667, -0.3839, 1.4546, -1.4849]` vs plain
  gain `[0.0606, 0.0202, 0.2424, -0.0707]`. Check strips (3 dp, w = 0):
  `[3, 4] → [0.849, 1.131]`; **`[1, -1] → [1.000, -1.000]`**; `[2, 0] →
  [1.414, 0.000]`. Answer `[1, -1]`.
- **2.2 RoPE:** pair 1 of 8 on head_dim 16, θ = 10,000: step `10,000^(-2/16) =
  0.31623` rad. Pair steps `θ^(-i/8)` for i=0..7: 1.0, 0.31623, 0.1, 0.03162,
  0.01, 0.003162, 0.001, 0.000316. `q = [1, 0]`, `k = [0.8, 0.6]`:
  `q@2 = [0.8066, 0.5911]`, `k@5 = [-0.6082, 0.7938]`. Dots: (2, 5) =
  **-0.0214**, (2, 12) = -0.7874, (9, 12) = **-0.0214** → check seat **9**.
- **2.3 sandwich:** toy outputs after attention `[1.73, -3.182, 0.89, 4.385]`
  (row RMS 2.878), after MLP `[2.47, -4.018, 1.36, 5.976]` (row RMS 3.867).
  Collar order per layer: `input → attn → post_attention → + → pre_ff → GeGLU
  → post_ff → +`; check ghost slot = **between attention and the add**.
- **3.0 projections:** Tiny attention 12,288 (`wq` 4,096, `wk` 2,048, `wv`
  2,048, `wo` 4,096); `q (B, 4, T, 16)`, `k, v (B, 2, T, 16)`; query → KV:
  `[0, 0, 1, 1]`; check multi-select **Q2 and Q3**. 2B: q (2304, 2048) =
  4,718,592; k/v (2304, 1024) = 2,359,296 each; o (2048, 2304) = 4,718,592.
- **3.1 windows (T=12, W=8):** local row counts `[1, 2, 3, 4, 5, 6, 7, 8, 8,
  8, 8, 8]`; row 10 local columns **3–10**, global columns 0–10; total visible
  cells local **68**, global **78**. Check cell **(10, 3)**.
- **3.2 softcaps:** cap 50 at raw 10 → 9.87, 50 → 38.08, 100 → **48.20**,
  150 → 49.75. Stops at raw 100: cap 10 → 10.00, cap 30 → 29.92, cap 50 →
  **48.20**, cap 100 → 76.16; check stop **50**. Final cap 30 at raw 45 →
  **27.15**. Scales: 0.25 (16), 0.0625 (256), 0.0833 (144 = 1/12).
- **3.3 attention snippet:** `(2, 5, 64) [-0.371 -0.837  0.252] True`. Check
  line: **`s = 50 * np.tanh(s / 50)`**. Order: scale 0.25 → cap 50 → mask
  (`-inf`) → softmax → `@ v` → `wo`.
- **4.0 GeGLU:** `gelu_tanh([-2, -1, 0, 1, 2]) = [-0.045, -0.159, 0.0, 0.841,
  1.955]`; params 49,152 (3 × 64 × 256); shapes (64, 256)/(64, 256)/(256, 64);
  check point **B (−1, −0.159)**; other marked points A (−2, −0.045), C (1,
  0.841), D (2, 1.955).
- **4.1 block:** toy row RMS after layer 0 = 2.999, after layer 1 = 4.984;
  final norm → `(1, 5, 64)` with row RMS 1.000. Five switches: `input`,
  `post_attention`, `pre_feedforward`, `post_feedforward`, **`final`** — the
  only one outside a single layer, applied once after the stack.
- **4.2 tied head:** logits `x @ emb.T` from raw emb, then `30 * tanh(logits /
  30)`; shapes (1, 5, 256); 45 → **27.15** (check digit-pad entry **27.2**);
  tied saves 16,384 (Tiny, untied total 156,224) and 589,824,000 (2B, untied
  total 3,204,165,888).
- **4.3 dry run:** stations 0–7: (0) `ids (1, 26)`; (1) **`lookup ×8 (1, 26,
  64)`**; (2) `layer 0 · attention (1, 26, 64)`; (3) `layer 0 · GeGLU (1, 26,
  64)`; (4) `layer 1 · attention (1, 26, 64)`; (5) `layer 1 · GeGLU (1, 26,
  64)`; (6) `tied logits (1, 26, 256)`; (7) `six odds (6,)`. Check station
  **1** (`lookup ×8`). Top three odds: ` lens` 0.439, ` bowl` 0.266, ` vase`
  0.146; rounded probs sum 0.999, full sum 1.000.
- **5.0 loss readings:** target log-prob **-0.823020**; loss **0.823**; ppl
  **2.28**; `-ln(0.90) = 0.105`; `-ln(0.20) = 1.609`; `-ln(0.05) = 2.996`.
  Hanging tags **0.223 / 1.609 / 2.996**; answer **1.609**.
- **5.1 backprop:** CE gradient `[-0.561, 0.266, 0.146, 0.080, 0.044, 0.024]`;
  back through the final cap at logit 3.1: `-0.561 × (1 − tanh²(3.1/30)) =
  -0.555`; softcap slopes `1 − tanh²(z/c)`: z=50, c=50 → **0.420**; z=100,
  c=50 → **0.071**; z=45, c=30 → 0.181. Hinged tags `+0.439 / -0.561 / +0.561
  / -0.439`; answer **-0.561**.
- **5.2 AdamW (lab recipe, not Gemma 2):** warmup 50, total 800, peak 3e-3,
  cosine to 10% floor; `lr_at` at steps 0, 25, 50, 400, 800 = `0.0, 0.0015,
  0.003, 0.00179, 0.0003`. One step from w = 0.50, g = 0.80, m = v = 0, wd =
  0.01, t = 1: lr 0.01 → 0.48995; 0.03 → 0.46985; 0.049 → 0.450755; **lr 0.050
  → 0.44975** (first slider stop below 0.45); lr 0.10 → 0.3995. Goal check:
  land w below 0.45; passing stop lr **0.050** at wd 0.01.
- **5.3 toy batch slip (independent of the run and playhead):** prompt bytes
  (26): `t h e ␣ g l a s s b l o w e r ␣ s h a p e d ␣ t h e`. `x (25,) =
  b"the glassblower shaped th"`, `y (25,) = b"he glassblower shaped the"`;
  slot 2: `x[2] = 'e'`, target `y[2] = ' ' = x[3]`; `y[:-1] == x[1:]`. Check
  row label **`y`** among `x`, `y`, `step`, `loss`.
- **6.0 sampling:** `default_rng(0)` first 12 uniforms `[0.6370, 0.2698,
  0.0410, 0.0165, 0.8133, 0.9128, 0.6066, 0.7295, 0.5436, 0.9351, 0.8159,
  0.0027]`. Default (T=1.0, top-k 6, top-p 1.00): cumulative ` lens` 0.4391,
  ` bowl` 0.7054, ` vase` 0.8516, ` pane` 0.9318, ` bead` 0.9758, ` flame`
  1.0000; u = 0.6370 lands **` bowl`**; greedy picks **` lens`**; ordered
  two-tap check = ` bowl` then ` lens`. Top-k 3 at T=1 renormalized: `[0.516,
  0.313, 0.172]` (`[0.5156, 0.3127, 0.1716]`). At T = 0.7: probs `[0.54385,
  0.266237, 0.112984, 0.047947, 0.020348, 0.008635]`, cumulative `[0.5438,
  0.8101, 0.9231, 0.9710, 0.9914, 1.0]`; top-p 0.90 keeps `[0, 1, 2]`,
  renormalized `[0.589175, 0.288425, 0.1224]` (display `[0.589, 0.288, 0.122]`,
  rounding again 0.999); same u = 0.6370 lands **` bowl`**. At T = 0.5, u =
  0.6370 lands ` lens` (cumulative 0.6557). Temperature is clamped at ≥ 0.05 in
  `softmaxAt`.
- **6.1 KV cache:** Tiny fp32 512 B/token, 32,768 B = 32 KiB at 64. 2B bf16
  106,496 B = 104 KiB/token, 832 MiB at 8,192; per layer per token 4,096 B.
  9B 344,064 B = 336 KiB/token, 2,688 MiB; per layer per token 8,192 B. 27B
  376,832 B = 368 KiB/token, 2,944 MiB; per layer per token 8,192 B. Capped:
  2B 208 + 416 = **624 MiB**; 9B 672 + 1,344 = 2,016 MiB; 27B 736 + 1,472 =
  2,208 MiB. Check two flip windows: local **208 MiB**, global **416 MiB**,
  total **624 MiB**.
- **6.2 scale:** 2B params 2,614,341,888; bf16 5,228,683,776 B = 5.23 GB /
  4.87 GiB; layer 77,865,984; attn 14,155,776. 9B params 9,241,705,984; bf16
  18,483,411,968 B = 18.48 GB / 17.21 GiB; layer 198,195,200; attn 44,040,192.
  27B params 27,227,128,320; bf16 54,454,256,640 B = 54.45 GB / 50.71 GiB;
  layer 566,249,472; attn 56,623,104. Attention q-width vs hidden: 2B 2048 vs
  2304; 9B 4096 vs 3584; 27B 4096 vs 4608. `query_pre_attn_scalar`: 256 / 256
  / 144. Check plaque **`9B`** (distilled from 27B, 8T tokens; 2B also
  distilled from 27B but 2T tokens; 27B 13T tokens).
- **6.3 recap:** `one_page.py` prints Tiny 139,840 params and 559,360 fp32
  bytes; one layer 12,288 + 49,152 + 256 = 61,696; shapes `(1, 26) → (1, 26,
  64) → (1, 26, 256) → (6,)`; real totals 2,614,341,888 / 9,241,705,984 /
  27,227,128,320.

## Voice & copy rules

- Warm, curious, second person, concrete nouns, zero hype. **No emoji**, and no
  Unicode tick/cross glyphs in copy or UI (`✓`, `✗`, `×` as a mark): use drawn
  SVG stamps or words (`stamped`, `pass`, `caught`, `no`). The multiplication
  sign `×` in `×8` and the middle dot in `50·tanh` are fine inside formulas and
  metadata; never use a coloured cross mark as feedback.
- Short sentences. Explain the *why* before the *how*; start mechanisms with a
  problem the reader can feel. Vary the rhetorical move — no "Guess first" on
  every page, no question title on every page.
- **Prose budget: ≤ 110 words per chapter** (excluding code, labels, diagram
  text and feedback strings); most chapters 60–95. Put the actual word count in
  each chapter's Copy block. Exact copy lives in the blueprint, never a summary
  and never "TBD".
- Handwriting face (Patrick Hand) only for short labels, arrow notes and
  margin notes of **≤ 10 words**. Never a sentence in handwriting. Titles are
  the shell's job; blueprint copy lists headings/intro only for metadata sync.
- **No box inside box.** At most ONE container panel per chapter, and only when
  it earns its place (a drawing sheet, a tray, a bench). Prefer open paper,
  margin notes, arrows, underlines, torn slips, tape, stamps, fold-outs.
- Checks are never marked wrong: no red X, no "Wrong", no stored failure.
  Misses get a gentle hand-written nudge that explains the intuition; retries
  are free and the correct answer is reachable by retry. Feedback lines are
  short (hand face) with the full reveal in body font.
- Never rely on colour alone: pair colour with text, shape, weight or a drawn
  mark. Every control is a real `<button>`, `<input>`, `<select>` or
  keyboard-operable element with a visible focus ring; drag interactions have
  tap/button fallbacks; every check option and hotspot has a **≥ 44px** touch
  target; secondary controls never below **≥ 36px**. Use `aria-live="polite"`
  for **one** feedback/status region per scene or check (never two live regions
  announcing the same text); use `aria-pressed`, `aria-expanded`,
  `aria-checked`, `aria-current`, `aria-valuetext` as appropriate.
- **Responsive:** compose scenes at 608px and simplify at 480, 350 and 280px
  (the shell's content widths). Nothing may overflow sideways — only code slips
  scroll. Checks and primary tap targets are ≥ 44px; secondary controls never
  below 36px. At 280px every scene stays complete and readable (stack rows,
  wrap chips, drop decorative strokes, never hide a value).
- `prefers-reduced-motion: reduce` loses no information: every scene has an
  explicit complete static pose defined outside the media query; every CSS
  animation/keyframe lives inside `@media (prefers-reduced-motion:
  no-preference)`; JS timers, auto-play and typewriter reveals check
  `usePrefersReducedMotion()` and never auto-run under reduced motion. Every
  meaningful fact is visible in the static pose.
- Numbers: every value must come from this brief, `src/gemma/data.ts`, a
  blueprint snippet that was actually run, or `tinyRun.json`. Do not invent
  Gemma 2 facts (LR, warmup, batch size, dataset mix, benchmarks). Forget
  nothing: Gemma 2 has **no biases**, **no mean subtraction / beta** in RMSNorm,
  **no separate lm_head**, **four norms per layer plus a final norm**, a
  **50·tanh score cap before masking**, a **30·tanh final logit cap**, and
  **alternating local/global attention**. Never call the lab's optimizer
  schedule a Gemma 2 setting.
- **Markdown vs UI copy.** Backticks in this brief and in lesson blueprints are
  Markdown for code spans: render the inner text in `Py`/monospace or plain
  type and never show backtick glyphs in the UI. Candidate tokens that begin
  with a space (` lens`, ` bowl`, …) keep that leading space in
  `CANONICAL.tokens`; display them inside quotes or with a visible space mark so
  the space is not lost. The 5.0 intro uses `' lens'` with straight quotes.

## Shared Python conventions

- **Libraries:** `numpy` + stdlib only (`math`, `re`); no torch, sklearn,
  tiktoken or transformers. Stdlib-only is fine for 1.1's toy tokenizer.
- **Length:** 4–28 lines of runnable code (3.3 is the longest); idiomatic
  NumPy, shapes stated in a comment or label. Every snippet below was actually
  run with `python3` + NumPy 2.5.4 and its exact printed output was pasted into
  this pack. Use the pack's code and output verbatim, or a semantically
  identical version with identical printed output and the same filename and
  labels.
- **Names:** tensors `ids, x, g, q, k, v, k_rep, v_rep, scores, attn, out, h,
  gate, up, mlp, logits, probs`; weights `emb, wq, wk, wv, wo, w_gate, w_up,
  w_down, n_in, n_post_a, n_pre_f, n_post_f, n_f` (there is no `lm_head`);
  dims `B, T, C, H, KV, D, F, V` with `D = head_dim`, `KV = n_kv_heads`,
  `F = hidden`, `H = n_heads`, `V = vocab`. Do not rename these between
  chapters. (Snippets may use `L` for layer count inside a counter.)
- **Shapes:** `ids (B, T)` · `x (B, T, C)` · `q (B, T, H, D)` → transpose
  `(B, H, T, D)` · `k, v (B, T, KV, D)` → `(B, KV, T, D)` · `k_rep, v_rep
  (B, H, T, D)` via `np.repeat(k, H // KV, axis=1)` · `scores, attn (B, H, T,
  T)` · `out (B, H, T, D)` → merge `(B, T, C)` · `gate, up (B, T, F)`, `mlp
  (B, T, C)` · `logits, probs (B, T, V)` (or `(T, V)` for one sequence).
- **Embedding lookup:** `x = emb[ids] * np.sqrt(C)` — the ×8 for Tiny. The tied
  output projection uses raw `emb`: `logits = x @ emb.T`.
- **RMSNorm:** `z / np.sqrt((z ** 2).mean(-1, keepdims=True) + eps) * (1 + w)`
  with `eps = 1e-6`; weights start at zero. No mean subtraction, no beta.
- **Stable softmax:** subtract the max over the last axis; `-np.inf` for masked
  future cells (never a finite number that could win). RoPE sign convention:
  pair `(even, odd) → (a cos − b sin, a sin + b cos)` with
  `angle = pos * theta ** (-2*i / D)`; use the same helper for q and k.
- **Attention order:** project → reshape/transpose → RoPE on q and k → repeat
  k/v by `H // KV` → `scores = q @ kᵀ * query_pre_attn_scalar**-0.5` →
  `scores = 50 * np.tanh(scores / 50)` → window mask (`-inf`) → softmax →
  `@ v` → merge → `@ wo`. Layer 0 local `(j <= i) & (i - j < W)`; layer 1
  global `(j <= i)`.
- **GELU tanh:** `gelu_tanh(x) = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) *
  (x + 0.044715 * x ** 3)))`. Softcap helper: `c * np.tanh(x / c)`.
- **Determinism:** any random example seeds `np.random.default_rng(0)` in a
  stated order. Printed numbers are rounded with `np.round(...)` or f-strings;
  no output depends on locale or machine. The 6.0 drawing stream is hardcoded
  in the UI, never `Math.random()`.
- **Blueprint snippet block:** filename, exact code, exact output block, and
  one or two "point at" labels naming the key line and what it means.

### Tested snippet pack (S1.0–S6.3; every code block below was executed with `python3` + NumPy 2.5.4)

Filenames are fixed: each chapter's snippet carries the name in its heading and
the matching matrix row. Outputs below are exact stdout.

**S1.0 `next_token.py`** — Stable softmax, six labelled odds and top pick over the canonical logits. Point at: `e = np.exp(logits - logits.max())` — shift by the largest score before exponentiating; `probs[0]` — the target's probability drives the loss and perplexity.

```python
import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])   # final logits, after softcap
e = np.exp(logits - logits.max())
probs = e / e.sum()
for tok, p in zip(tokens, probs):
    print(f"{tok}: {p:.3f}")
loss = -np.log(probs[0])
print("top:", tokens[int(probs.argmax())], f" loss: {loss:.3f}  ppl: {np.exp(loss):.2f}")
```

Output:

```text
 lens: 0.439
 bowl: 0.266
 vase: 0.146
 pane: 0.080
 bead: 0.044
 flame: 0.024
top:  lens  loss: 0.823  ppl: 2.28
```

**S1.1 `catalog.py`** — Toy SentencePiece greedy encoder (illustrative table, ids 0–24) on three glassworks phrases. Point at: `s = "▁" + text.replace(" ", "▁")` — SentencePiece marks every space; `for j in range(len(s), i, -1)` — greedy longest match; `out = ["<bos>"] + out` — id 2 opens the sequence.

```python
piece = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "▁the": 4, "▁glass": 5,
         "▁gemma": 6, "▁": 7, "blow": 8, "er": 9, "2": 10, "7": 11, "b": 12, "t": 13,
         "h": 14, "e": 15, "g": 16, "l": 17, "a": 18, "s": 19, "m": 20, "o": 21,
         "w": 22, "r": 23, "d": 24}

def encode(text):
    s = "▁" + text.replace(" ", "▁")          # SentencePiece marks every space
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):        # greedy longest match
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    out = ["<bos>"] + out                     # id 2 starts the sequence
    return out, [piece[p] for p in out]

for text in ["the glassblower", "gemma 2", "27b"]:
    toks, ids = encode(text)
    print(toks, ids, len(ids))
print([piece[t] for t in ["<pad>", "<eos>", "<bos>", "<unk>"]])
```

Output:

```text
['<bos>', '▁the', '▁glass', 'blow', 'er'] [2, 4, 5, 8, 9] 5
['<bos>', '▁gemma', '▁', '2'] [2, 6, 7, 10] 4
['<bos>', '▁', '2', '7', 'b'] [2, 7, 10, 11, 12] 5
[0, 1, 2, 3]
```

**S1.2 `shapes.py`** — Shapes through the Gemma pipeline for B=2, T=5, Tiny dims: ids → q, k, v, gate, tied logits. Point at: `q = (...).reshape(B, T, H, D).transpose(0, 2, 1, 3)` — (2, 5, 64) becomes (2, 4, 5, 16); `k`/`v` keep KV=2; `logits` ends at (2, 5, 256).

```python
import numpy as np

B, T, C, H, KV, D, F, V = 2, 5, 64, 4, 2, 16, 256, 256
rng = np.random.default_rng(0)
ids = rng.integers(0, V, size=(B, T))                  # (2, 5)
x = rng.normal(size=(B, T, C))                         # (2, 5, 64)
q = (x @ rng.normal(size=(C, H * D))).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ rng.normal(size=(C, KV * D))).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
v = (x @ rng.normal(size=(C, KV * D))).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
gate = x @ rng.normal(size=(C, F))                     # (2, 5, 256)
logits = np.zeros((B, T, V))                           # (2, 5, 256) tied rows
print(ids.shape, x.shape, q.shape, k.shape, v.shape, gate.shape, logits.shape)
print(q.shape[3] == D and k.shape[1] == KV)
```

Output:

```text
(2, 5) (2, 5, 64) (2, 4, 5, 16) (2, 2, 5, 16) (2, 2, 5, 16) (2, 5, 256) (2, 5, 256)
True
```

**S1.3 `count_params.py`** — Parameter counter for Tiny Gemma: attention, GeGLU, four norms, tied embedding, fp32 bytes. Point at: `attn = C * H * D + 2 * C * KV * D + H * D * C` — q, k, v, o = 12,288; `total = emb + C + L * layer` — one tied table, final norm, two layers = 139,840.

```python
V, C, L, H, KV, D, F = 256, 64, 2, 4, 2, 16, 256
attn = C * H * D + 2 * C * KV * D + H * D * C      # q, k, v, o: 12,288
geglu = 3 * C * F                                  # gate, up, down: 49,152
norms = 4 * C                                      # four collars per layer
layer = attn + geglu + norms                       # 61,696
emb = V * C                                        # one tied table: 16,384
total = emb + C + L * layer                        # emb + final norm + layers
print(attn, geglu, norms, layer)
print(emb, C, total, total * 4, total * 4 / 1024)
```

Output:

```text
12288 49152 256 61696
16384 64 139840 559360 546.25
```

**S2.0 `embedding.py`** — Raw-byte lookup from a seeded (256, 64) catalog, scaled by √64 = 8. Point at: `raw = emb[ids]` — one row per token id; `x = raw * np.sqrt(64)` — the block input is scaled by 8, while the tied output projection uses raw `emb`.

```python
import numpy as np

rng = np.random.default_rng(0)
emb = rng.normal(size=(256, 64))                 # (vocab, d_model), 16,384 params
ids = np.array([116, 103, 32])                   # b"t", b"g", b" " in raw bytes
raw = emb[ids]                                   # (3, 64) one catalog row per id
x = raw * np.sqrt(64)                            # scale by sqrt(d_model) = 8
print(raw.shape, x.shape, emb.size)
print(np.allclose(x[0], emb[116] * 8))
print(np.round(x[0, :3], 3))
```

Output:

```text
(3, 64) (3, 64) 16384
True
[-7.131 -7.559  1.286]
```

**S2.1 `rmsnorm.py`** — Unit-offset RMSNorm on the canon row: RMS, xhat, `(1 + w)` output and plain-gain contrast. Point at: `rms = np.sqrt((x ** 2).mean() + eps)` — no mean subtraction; `out = xhat * (1 + w)` — weights start at zero and mean one, not zero.

```python
import numpy as np

eps = 1e-6
x = np.array([1.2, -0.8, 2.4, -2.8])
w = np.array([0.1, -0.05, 0.2, 0.05])            # starts at 0; (1 + w) is the gain
rms = np.sqrt((x ** 2).mean() + eps)             # no centring
xhat = x / rms
out = xhat * (1 + w)                             # unit-offset, not plain w
print(f"rms {rms:.4f}")
print("xhat", np.round(xhat, 4))
print("out ", np.round(out, 4))
print("plain gain", np.round(xhat * w, 4))
```

Output:

```text
rms 1.9799
xhat [ 0.6061 -0.4041  1.2122 -1.4142]
out  [ 0.6667 -0.3839  1.4546 -1.4849]
plain gain [ 0.0606  0.0202  0.2424 -0.0707]
```

**S2.2 `rope.py`** — RoPE on pair 1 (dimensions 2–3), head_dim 16, θ = 10,000: step, rotated q/k and three dot products. Point at: `ang = pos * theta ** (-2 * pair / D)` — pair 1 step is 0.31623 rad; `rotate(q, 2) @ rotate(k, 5)` equals `rotate(q, 9) @ rotate(k, 12)` — the score depends on the gap.

```python
import numpy as np

D, theta = 16, 10000
def rotate(v, pos, pair=1):
    ang = pos * theta ** (-2 * pair / D)       # pair 1 = dimensions 2 and 3
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q = np.array([1.0, 0.0])
k = np.array([0.8, 0.6])
print(f"step {theta ** (-2 / D):.5f}")
print("q@2", np.round(rotate(q, 2), 4), "k@5", np.round(rotate(k, 5), 4))
for qp, kp in [(2, 5), (2, 12), (9, 12)]:
    print(qp, kp, f"{rotate(q, qp) @ rotate(k, kp):.4f}")
```

Output:

```text
step 0.31623
q@2 [0.8066 0.5911] k@5 [-0.6082  0.7938]
2 5 -0.0214
2 12 -0.7874
9 12 -0.0214
```

**S2.3 `sandwich.py`** — Toy sublayer wrapped by pre- and post-RMSNorm adds, on a 4-number row. Point at: `x = x + rms(attn(rms(x, w0)), w0)` — post_attention_norm wraps the attention output before the add; the MLP line repeats the sandwich.

```python
import numpy as np

eps = 1e-6
rms = lambda z, w: z / np.sqrt((z ** 2).mean() + eps) * (1 + w)
attn = lambda z: np.tanh(z)                  # stand-in for attention + wo
mlp = lambda z: 0.5 * z + 0.1                # stand-in for GeGLU
x = np.array([1.0, -2.0, 0.5, 3.0])
w0 = np.zeros(4)                             # all four norm weights start at 0
x = x + rms(attn(rms(x, w0)), w0)            # post_attention_norm wraps attn
print("after attn", np.round(x, 3), f"rms {np.sqrt((x ** 2).mean()):.3f}")
x = x + rms(mlp(rms(x, w0)), w0)             # post_feedforward_norm wraps mlp
print("after mlp ", np.round(x, 3), f"rms {np.sqrt((x ** 2).mean()):.3f}")
```

Output:

```text
after attn [ 1.73  -3.182  0.89   4.385] rms 2.878
after mlp  [ 2.47  -4.018  1.36   5.976] rms 3.867
```

**S3.0 `qkv.py`** — Three projections plus output projection, no biases: shapes, 12,288 attention parameters, GQA head map. Point at: `wq (C, H * D)`, `wk/wv (C, KV * D)`, `wo (H * D, C)` — no bias vectors; `[h // (H // KV) for h in range(H)]` — Q0, Q1 read KV0; Q2, Q3 read KV1.

```python
import numpy as np

B, T, C, H, KV, D = 1, 5, 64, 4, 2, 16
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, C))
wq = rng.normal(scale=0.1, size=(C, H * D))       # (64, 64) = 4,096
wk = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
wv = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
wo = rng.normal(scale=0.1, size=(H * D, C))       # (64, 64) = 4,096
q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ wk).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
v = (x @ wv).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
print(wq.shape, wk.shape, wv.shape, wo.shape)
print(q.shape, k.shape, v.shape, wq.size + wk.size + wv.size + wo.size)
print("q head -> kv head:", [h // (H // KV) for h in range(H)])
```

Output:

```text
(64, 64) (64, 32) (64, 32) (64, 64)
(1, 4, 5, 16) (1, 2, 5, 16) (1, 2, 5, 16) 12288
q head -> kv head: [0, 0, 1, 1]
```

**S3.1 `windows.py`** — Local window 8 (layer 0) vs global causal (layer 1) on a 12 × 12 grid. Point at: `local = (j <= i) & (i - j < W)` — the current seat plus at most seven behind; `far = (j <= i)` — any earlier seat; row 10 local starts at column 3.

```python
import numpy as np

T, W = 12, 8
i = np.arange(T)[:, None]                  # query row
j = np.arange(T)[None, :]                  # key column
local = (j <= i) & (i - j < W)             # layer 0: at most W seats back
far = (j <= i)                             # layer 1: every earlier seat
print("row 10 local ", np.flatnonzero(local[10]).tolist())
print("row 10 global", np.flatnonzero(far[10]).tolist())
print("local row counts", local.sum(1).tolist())
print("sizes", int(local.sum()), int(far.sum()))
```

Output:

```text
row 10 local  [3, 4, 5, 6, 7, 8, 9, 10]
row 10 global [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
local row counts [1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8]
sizes 68 78
```

**S3.2 `softcap.py`** — Attention softcap 50 at four raw scores, final softcap 30 at 45, and the three query scales. Point at: `cap(x, 50) = 50 * np.tanh(x / 50)` — squashes scores before masking; `1 / np.sqrt(q)` — 0.25 (Tiny, 16), 0.0625 (2B/9B, 256), 0.0833 (27B, 144).

```python
import numpy as np

cap = lambda x, c: c * np.tanh(x / c)
for x in [10.0, 50.0, 100.0, 150.0]:
    print(f"score {x:5.1f} -> {cap(x, 50):6.2f}")
print("final 45 ->", f"{cap(45.0, 30):.2f}")
print("scales", [round(float(1 / np.sqrt(q)), 4) for q in [16, 256, 144]])
```

Output:

```text
score  10.0 ->   9.87
score  50.0 ->  38.08
score 100.0 ->  48.20
score 150.0 ->  49.75
final 45 -> 27.15
scales [0.25, 0.0625, 0.0833]
```

**S3.3 `attention.py`** — Complete Tiny Gemma attention in NumPy: project, reshape, rotate, GQA repeat, cap, window mask, mix, `wo`. Point at: `s = q @ k.swapaxes(-1, -2) * 0.25` — query_pre_attn_scalar 16; `s = 50 * np.tanh(s / 50)` — cap before the mask; `allow = (j <= i) if layer else ((j <= i) & (i - j < 8))` — layer 0 local, layer 1 global.

```python
import numpy as np

def rope(x, theta=10000):
    T, D = x.shape[-2], x.shape[-1]
    ang = np.arange(T)[:, None] * theta ** (-2 * np.arange(D // 2) / D)
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[..., 0::2], x[..., 1::2]            # even / odd dims
    return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)

def attend(x, wq, wk, wv, wo, layer=0):
    B, T, C = x.shape
    q = (x @ wq).reshape(B, T, 4, 16).transpose(0, 2, 1, 3)
    k = (x @ wk).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
    v = (x @ wv).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
    q, k = rope(q), rope(k)
    k, v = np.repeat(k, 2, axis=1), np.repeat(v, 2, axis=1)   # 4 Q share 2 KV
    s = q @ k.swapaxes(-1, -2) * 0.25              # query_pre_attn_scalar 16
    s = 50 * np.tanh(s / 50)                       # attention logit softcap
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    allow = (j <= i) if layer else ((j <= i) & (i - j < 8))
    s = np.where(allow, s, -np.inf)                # layer 0 local, layer 1 global
    w = np.exp(s - s.max(-1, keepdims=True))
    w = w / w.sum(-1, keepdims=True)
    return (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C) @ wo

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 64))
wq, wk, wv, wo = [rng.normal(scale=0.1, size=s) for s in [(64, 64), (64, 32), (64, 32), (64, 64)]]
out = attend(x, wq, wk, wv, wo, 0)
print(out.shape, np.round(out[0, 0, :3], 3), bool(np.isfinite(out).all()))
```

Output:

```text
(2, 5, 64) [-0.371 -0.837  0.252] True
```

**S4.0 `geglu.py`** — `gelu_tanh` at five probe points and a (5, 64) → 256 → 64 GeGLU block with 49,152 parameters. Point at: `0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))` — Gemma 2's tanh GELU; `(gelu_tanh(h @ w_gate) * (h @ w_up)) @ w_down` — gate times up, then down.

```python
import numpy as np

def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("gelu", np.round(gelu_tanh(x), 3))

rng = np.random.default_rng(0)
h = rng.normal(size=(5, 64))
w_gate = rng.normal(scale=0.1, size=(64, 256))
w_up = rng.normal(scale=0.1, size=(64, 256))
w_down = rng.normal(scale=0.1, size=(256, 64))
out = (gelu_tanh(h @ w_gate) * (h @ w_up)) @ w_down    # (5, 256) * (5, 256) -> (5, 64)
print(out.shape, w_gate.size + w_up.size + w_down.size)
```

Output:

```text
gelu [-0.045 -0.159  0.     0.841  1.955]
(5, 64) 49152
```

**S4.1 `block.py`** — Two-layer toy Gemma block loop with the two sandwich equations, then the final norm. Point at: `x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)` — attention sandwich; `x = rmsnorm(x, np.zeros(64))` — final_norm after the stack, no residual.

```python
import numpy as np

eps = 1e-6
def rmsnorm(z, w):
    return z / np.sqrt((z ** 2).mean(-1, keepdims=True) + eps) * (1 + w)

def gemma_layer(x, attn, mlp, n_in, n_post_a, n_pre_f, n_post_f):
    x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)       # attention sandwich
    x = x + rmsnorm(mlp(rmsnorm(x, n_pre_f)), n_post_f)     # GeGLU sandwich
    return x

rng = np.random.default_rng(0)
x = rng.normal(size=(1, 5, 64))
n = {k: np.zeros(64) for k in ["in", "post_a", "pre_f", "post_f"]}
for l in range(2):
    x = gemma_layer(x, lambda z: np.tanh(z), lambda z: 0.5 * z,
                    n["in"], n["post_a"], n["pre_f"], n["post_f"])
    print(f"layer {l} rms {np.sqrt((x ** 2).mean(-1)).mean():.3f}")
x = rmsnorm(x, np.zeros(64))                                # final_norm
print(x.shape, f"final rms {np.sqrt((x ** 2).mean(-1)).mean():.3f}")
```

Output:

```text
layer 0 rms 2.999
layer 1 rms 4.984
(1, 5, 64) final rms 1.000
```

**S4.2 `tied_head.py`** — Tied output projection from raw `emb`, final softcap 30, the 45 anchor, and tied vs untied totals. Point at: `logits = x @ emb.T` — reuses the raw catalog, never ×8 and never a second matrix; `30 * np.tanh(logits / 30)` — final logit cap; tied saves 16,384 (Tiny) / 589,824,000 (2B).

```python
import numpy as np

V, C = 256, 64
rng = np.random.default_rng(0)
emb = rng.normal(scale=0.05, size=(V, C))              # tied catalog (256, 64)
x = rng.normal(size=(1, 5, C))
logits = x @ emb.T                                    # (1, 5, 256): raw emb, not *8
capped = 30 * np.tanh(logits / 30)                    # final logit softcap
print(logits.shape, capped.shape, bool((np.abs(capped) < 30).all()))
print("45 ->", f"{float(30 * np.tanh(45.0 / 30)):.2f}")
print("tied saves tiny", V * C, "2B", 256000 * 2304)
print("2B total tied", 2614341888, "untied", 2614341888 + 256000 * 2304)
```

Output:

```text
(1, 5, 256) (1, 5, 256) True
45 -> 27.15
tied saves tiny 16384 2B 589824000
2B total tied 2614341888 untied 3204165888
```

**S4.3 `dry_run.py`** — Final stable softmax over the canonical post-softcap logits: top token, rounded odds, sum and top three. Point at: `logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])` — already the final capped logits; do not apply `softcap` a second time; `probs.sum()` prints 1.000.

```python
import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])    # already after 30*tanh(x/30)
e = np.exp(logits - logits.max())
probs = e / e.sum()
print(tokens[int(probs.argmax())], np.round(probs, 3), f"sum {probs.sum():.3f}")
print("top-3", [(tokens[i], round(float(probs[i]), 3)) for i in np.argsort(-probs)[:3]])
```

Output:

```text
 lens [0.439 0.266 0.146 0.08  0.044 0.024] sum 1.000
top-3 [(' lens', 0.439), (' bowl', 0.266), (' vase', 0.146)]
```

**S5.0 `loss.py`** — Stable log-softmax cross-entropy on the canonical logits; loss, perplexity and two hanging-tag readings. Point at: `logp = z - np.log(np.exp(z).sum())` — log-softmax without underflow; `loss = -logp[0]` — the target is index 0, ` lens`; `-np.log(0.20)` prints 1.609.

```python
import numpy as np

logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])
z = logits - logits.max()
logp = z - np.log(np.exp(z).sum())
print(f"target log-prob {logp[0]:.6f}")
loss = -logp[0]
print(f"loss {loss:.3f}  ppl {np.exp(loss):.2f}")
for q in [0.90, 0.20]:
    print(f"p {q:.2f} -> loss {-np.log(q):.3f}")
```

Output:

```text
target log-prob -0.823020
loss 0.823  ppl 2.28
p 0.90 -> loss 0.105
p 0.20 -> loss 1.609
```

**S5.1 `backprop.py`** — CE gradient on the six logits, a step back through the final softcap, and the three softcap slopes. Point at: `grad = probs - target` — softmax + cross-entropy collapses to p − onehot; `grad[0] * (1 - np.tanh(3.1 / 30) ** 2)` — cap slope at the target logit; slope at z=50 is 0.420.

```python
import numpy as np

probs = np.array([0.439104, 0.266330, 0.146165, 0.080217, 0.044024, 0.024161])
target = np.array([1, 0, 0, 0, 0, 0])                  # " lens" is index 0
grad = probs - target
print("dlogits", np.round(grad, 3))
d_raw = grad[0] * (1 - np.tanh(3.1 / 30) ** 2)         # back through final cap
print("through final cap", f"{d_raw:.3f}")
for z, c in [(50.0, 50), (100.0, 50), (45.0, 30)]:
    print(f"slope at {z:5.1f} cap {c}: {1 - np.tanh(z / c) ** 2:.3f}")
```

Output:

```text
dlogits [-0.561  0.266  0.146  0.08   0.044  0.024]
through final cap -0.555
slope at  50.0 cap 50: 0.420
slope at 100.0 cap 50: 0.071
slope at  45.0 cap 30: 0.181
```

**S5.2 `adamw.py`** — The lab's own warmup-and-cosine schedule at five steps and one AdamW step at three learning rates. Point at: `lr_at` — linear warmup to 3e-3 in 50 steps, then cosine to 10% at step 800 (the lab's recipe, not a reported Gemma 2 setting); `adamw` — decoupled decay then the bias-corrected adaptive step.

```python
import math

def lr_at(step, peak=3e-3, warm=50, total=800, floor=0.1):
    if step < warm:
        return peak * step / warm
    prog = (step - warm) / (total - warm)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog)))

def adamw(w, g, lr, wd, m=0.0, v=0.0, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mhat, vhat = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return w - lr * wd * w - lr * mhat / (math.sqrt(vhat) + eps)

print([round(lr_at(s), 5) for s in [0, 25, 50, 400, 800]])
for lr in [0.01, 0.05, 0.10]:
    print(lr, round(adamw(0.50, 0.80, lr, 0.01), 5))
```

Output:

```text
[0.0, 0.0015, 0.003, 0.00179, 0.0003]
0.01 0.48995
0.05 0.44975
0.1 0.3995
```

**S5.3 `train_batch.py`** — Shifted next-token targets on the raw-byte prompt for a toy training batch. Point at: `x, y = ids[:-1], ids[1:]` — each input slot's target is the next byte; `chr(y[2]) == ' '` and `x[3] == ' '`; `np.array_equal(y[:-1], x[1:])` is True.

```python
import numpy as np

text = "the glassblower shaped the"
ids = np.array(list(text.encode()), dtype=int)      # raw-byte lab vocab
x, y = ids[:-1], ids[1:]                            # one-slot shift
print(x.shape, y.shape, len(ids))
print("x", list(text[:-1].encode()[:6]), "y", list(text[1:][:6].encode()))
print("slot 2:", repr(chr(x[2])), "targets", repr(chr(y[2])), "= x[3]", repr(chr(x[3])))
print(bool(np.array_equal(y[:-1], x[1:])))
```

Output:

```text
(25,) (25,) 26
x [116, 104, 101, 32, 103, 108] y [104, 101, 32, 103, 108, 97]
slot 2: 'e' targets ' ' = x[3] ' '
True
```

**S6.0 `sampling.py`** — Seeded draw at default settings, greedy pick, and T=0.7 top-p 0.90 filtering with the same first uniform. Point at: `u0 = np.random.default_rng(0).random()` — first uniform 0.6370; `keep, mass` — keep the smallest set of best tokens whose mass reaches 0.90; `np.searchsorted(np.cumsum(q), u)` — 0.6370 lands ` bowl`.

```python
import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def keep_top_p(probs, p):
    keep, mass = [], 0.0
    for i in np.argsort(-probs):                   # best first
        keep.append(int(i)); mass += probs[i]
        if mass >= p: break
    keep = sorted(keep)
    return keep, probs[keep] / probs[keep].sum()

p0 = softmax(logits)
u0 = np.random.default_rng(0).random()
pick0 = tokens[int(np.searchsorted(np.cumsum(p0), u0))]
print(f"default: u {u0:.4f} ->{pick0}; greedy ->{tokens[int(logits.argmax())]}")

keep, q = keep_top_p(softmax(logits / 0.7), 0.90)
u = np.random.default_rng(0).random()
pick = tokens[keep[int(np.searchsorted(np.cumsum(q), u))]]
print("keep", keep, "renorm", np.round(q, 3), f"sum {q.sum():.3f}")
print(f"T=0.7 top-p 0.90: u {u:.4f} ->{pick}")
```

Output:

```text
default: u 0.6370 -> bowl; greedy -> lens
keep [0, 1, 2] renorm [0.589 0.288 0.122] sum 1.000
T=0.7 top-p 0.90: u 0.6370 -> bowl
```

**S6.1 `kv_cache.py`** — KV cache bytes for Tiny (fp32) and 2B/9B/27B (bf16, full 8,192), then local-window-capped MiB. Point at: `per_token = 2 * layers * kv_heads * head_dim * width` — K and V; `capped = (L // 2) * one * 4096 + (L // 2) * one * 8192` — half local layers at 4,096, half global at 8,192.

```python
def kv_bytes(layers, kv_heads, head_dim, tokens, width=2):
    per_token = 2 * layers * kv_heads * head_dim * width   # K and V
    return per_token, per_token * tokens

print("tiny", kv_bytes(2, 2, 16, 64, width=4))             # fp32 lab
for name, L, KV, D in [("2B", 26, 4, 256), ("9B", 42, 8, 256), ("27B", 46, 16, 128)]:
    print(name, kv_bytes(L, KV, D, 8192))                  # bf16, full context
for name, L, KV, D in [("2B", 26, 4, 256), ("9B", 42, 8, 256), ("27B", 46, 16, 128)]:
    one = 2 * KV * D * 2                                   # bytes / token / layer
    capped = (L // 2) * one * 4096 + (L // 2) * one * 8192 # local cap 4,096; global 8,192
    print(name, "capped MiB", capped // 2**20)
```

Output:

```text
tiny (512, 32768)
2B (106496, 872415232)
9B (344064, 2818572288)
27B (376832, 3087007744)
2B capped MiB 624
9B capped MiB 2016
27B capped MiB 2208
```

**S6.2 `scale.py`** — Parameter counter and bf16 memory for Gemma 2 2B, 9B and 27B, with attention width vs hidden width. Point at: `attn = C * H * D + 2 * C * KV * D + H * D * C` — non-square q/o when `H * D != C`; `total * 2` — bf16 bytes; printed totals 2,614,341,888 / 9,241,705,984 / 27,227,128,320.

```python
def count(V, C, L, H, KV, D, F):
    attn = C * H * D + 2 * C * KV * D + H * D * C
    mlp = 3 * C * F
    layer = attn + mlp + 4 * C
    total = V * C + C + L * layer
    return attn, mlp, layer, total, total * 2

cfgs = {"2B": (256000, 2304, 26, 8, 4, 256, 9216),
        "9B": (256000, 3584, 42, 16, 8, 256, 14336),
        "27B": (256000, 4608, 46, 32, 16, 128, 36864)}
for name, cfg in cfgs.items():
    attn, mlp, layer, total, bf16 = count(*cfg)
    print(name, total, bf16, f"{bf16 / 2**30:.2f} GiB")
    print("   attn", attn, "layer", layer, "q-width/hidden", cfg[3] * cfg[5], cfg[1])
```

Output:

```text
2B 2614341888 5228683776 4.87 GiB
   attn 14155776 layer 77865984 q-width/hidden 2048 2304
9B 9241705984 18483411968 17.21 GiB
   attn 44040192 layer 198195200 q-width/hidden 4096 3584
27B 27227128320 54454256640 50.71 GiB
   attn 56623104 layer 566249472 q-width/hidden 4096 4608
```

**S6.3 `one_page.py`** — Whole-course recap: Tiny Gemma counts, one layer, prompt shapes and the three real parameter totals. Point at: `params = V * C + C + L * layer` — 139,840; `print("ids", (1, T), "-> emb*8", ...)` — one 26-byte prompt through the pipeline; real totals match 6.2.

```python
V, C, L, H, KV, D, F = 256, 64, 2, 4, 2, 16, 256
attn = C * H * D + 2 * C * KV * D + H * D * C
geglu = 3 * C * F
layer = attn + geglu + 4 * C
params = V * C + C + L * layer
print("tiny", params, "params,", params * 4, "bytes fp32")
print("one layer", attn, "attn +", geglu, "GeGLU +", 4 * C, "norms =", layer)
T = len(b"the glassblower shaped the")
print("ids", (1, T), "-> emb*8", (1, T, C), "-> logits", (1, T, V), "-> odds", (6,))
print("real: 2B 2614341888 / 9B 9241705984 / 27B 27227128320")
```

Output:

```text
tiny 139840 params, 559360 bytes fp32
one layer 12288 attn + 49152 GeGLU + 256 norms = 61696
ids (1, 26) -> emb*8 (1, 26, 64) -> logits (1, 26, 256) -> odds (6,)
real: 2B 2614341888 / 9B 9241705984 / 27B 27227128320
```
## Lab JSON contract — `src/gemma/lab/tinyRun.json`

Written by a separate lab agent (`scripts/tiny_gemma_lab.py` → JSON); the 5.3
builder imports it as `../../lab/tinyRun.json`. Only 5.3 imports the lab file;
4.3 uses `CANONICAL` and fixed toy routes, not the lab file. The file currently
in `src/gemma/lab/tinyRun.json` matches this schema (73 loss points, 6
checkpoints from step 0 to the final step; never hardcode those counts or any
run number — read them from the file). Design lesson 5.3 against these fields:

```ts
interface TinyRun {
  config: {
    vocab_size: 256; block_size: 64; d_model: 64; n_layers: 2;
    n_heads: 4; n_kv_heads: 2; head_dim: 16; hidden_size: 256;
    sliding_window: 8; rope_theta: 10000; eps: 1e-6; params: 139840;
  };
  corpus: string;                 // glassworks verse the lab trained on
  prompt: "the glassblower shaped the";   // = PROMPT in data.ts
  loss_steps: [number, number][]; // [step, loss], ≥ 40 points, steps ascending, first step 0
  checkpoints: { step: number; loss: number; sample: string }[];
                                  // ≥ 5, steps ascending, first step 0, last = final
  final_loss: number;             // equals the last checkpoint loss and last loss_steps loss
  next_token: {
    candidates: [" lens", " bowl", " vase", " pane", " bead", " flame"];
    logits: number[];             // 6 numbers from the trained Tiny Gemma
    probs: number[];              // softmax(logits), sums to 1 within rounding, top " lens"
  };
}
```

Rules: the first checkpoint is step 0; the final checkpoint's `sample` contains
`"the glassblower shaped the lens"` verbatim. `next_token.probs` is the softmax
of `next_token.logits` and sums to 1 within rounding (do not renormalize the
file). Extra fields may appear (for example `config.layers`, `config.types`,
`config.attn_softcap`, `config.final_softcap`, `final_sample`, `config.steps`,
`config.batch_size`) — the lab may add them, but 5.3 must not depend on any
field not listed above. The lab's `next_token` is the real run's own
distribution; it is **not** the canonical hand-worked table. The 5.3 blueprint
must name these fields wherever a run number appears; **never invent a run
value or a sample**. Any visible loss label in 5.3 (chart ticks, playhead,
checkpoint panes, final loss) uses `loss.toFixed(2)` so formats never diverge;
other numbers come straight from the file (`step`, `sample`, `probs` with
`.toFixed(3)` if shown, `config.params` via `fmt`). If a required field is
missing or differently named, report it to the lead rather than editing the
JSON. Play / auto-advance animates only when `usePrefersReducedMotion()` is
false; the check's toy batch slip is its own fixed slip, independent of the
playhead and the lab file.

## Shared data module contract — `src/gemma/data.ts` (lead creates)

Builders import from `../../data`; **do not retype these numbers**. Exact
exports (values frozen, `as const`):

```ts
// src/gemma/data.ts — shared numbers for the Gemma 2 course (lead creates).
export const PROMPT = "the glassblower shaped the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" lens", " bowl", " vase", " pane", " bead", " flame"],
  words: ["lens", "bowl", "vase", "pane", "bead", "flame"],
  logits: [3.1, 2.6, 2.0, 1.4, 0.8, 0.2], // final post-softcap logits
  probs: [0.439, 0.266, 0.146, 0.080, 0.044, 0.024], // 3 dp display; exact: softmaxAt(1)
  target: 0,
  loss: 0.823,
  perplexity: 2.28,
  grad: [-0.561, 0.266, 0.146, 0.080, 0.044, 0.024], // probs - onehot(target)
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, layers: 2, heads: 4, kvHeads: 2, group: 2,
  headDim: 16, hidden: 256, slidingWindow: 8, ropeTheta: 10000, eps: 1e-6,
  queryPreAttnScalar: 16, attnScale: 0.25, attnSoftcap: 50, finalSoftcap: 30,
  params: 139840, emb: 16384, finalNorm: 64, layer: 61696,
  layerAttn: 12288, layerGeGLU: 49152, layerNorms: 256, layersTotal: 123392,
  attnQ: 4096, attnK: 2048, attnV: 2048, attnO: 4096,
  fp32Bytes: 559360, fp32KiB: 546.25, untiedParams: 156224, untiedExtra: 16384,
} as const;

export const GEMMA2_2B = {
  vocab: 256000, block: 8192, dModel: 2304, layers: 26, heads: 8, kvHeads: 4,
  group: 2, headDim: 256, hidden: 9216, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 256, attnScale: 0.0625,
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 2048,
  params: 2614341888, emb: 589824000, finalNorm: 2304, layer: 77865984,
  layerAttn: 14155776, layerGeGLU: 63700992, layerNorms: 9216,
  layersTotal: 2024515584, untiedParams: 3204165888, untiedExtra: 589824000,
  bf16Bytes: 5228683776, bf16GB: 5.23, bf16GiB: 4.87,
  kvBytesPerToken: 106496, kvKiBPerToken: 104, kvFullMiB: 832,
  kvCappedMiB: 624, kvLocalMiB: 208, kvGlobalMiB: 416,
  kvCappedBytes: 654311424, kvLayerBytesPerToken: 4096,
} as const;

export const GEMMA2_9B = {
  vocab: 256000, block: 8192, dModel: 3584, layers: 42, heads: 16, kvHeads: 8,
  group: 2, headDim: 256, hidden: 14336, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 256, attnScale: 0.0625,
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 4096,
  params: 9241705984, emb: 917504000, finalNorm: 3584, layer: 198195200,
  layerAttn: 44040192, layerGeGLU: 154140672, layerNorms: 14336,
  layersTotal: 8324198400, untiedParams: 10159209984, untiedExtra: 917504000,
  bf16Bytes: 18483411968, bf16GB: 18.48, bf16GiB: 17.21,
  kvBytesPerToken: 344064, kvKiBPerToken: 336, kvFullMiB: 2688,
  kvCappedMiB: 2016, kvLocalMiB: 672, kvGlobalMiB: 1344,
  kvCappedBytes: 2113929216, kvLayerBytesPerToken: 8192,
} as const;

export const GEMMA2_27B = {
  vocab: 256000, block: 8192, dModel: 4608, layers: 46, heads: 32, kvHeads: 16,
  group: 2, headDim: 128, hidden: 36864, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 144, attnScale: 1 / 12, // 1/sqrt(144) ≈ 0.0833
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 4096,
  params: 27227128320, emb: 1179648000, finalNorm: 4608, layer: 566249472,
  layerAttn: 56623104, layerGeGLU: 509607936, layerNorms: 18432,
  layersTotal: 26047475712, untiedParams: 28406776320, untiedExtra: 1179648000,
  bf16Bytes: 54454256640, bf16GB: 54.45, bf16GiB: 50.71,
  kvBytesPerToken: 376832, kvKiBPerToken: 368, kvFullMiB: 2944,
  kvCappedMiB: 2208, kvLocalMiB: 736, kvGlobalMiB: 1472,
  kvCappedBytes: 2315255808, kvLayerBytesPerToken: 8192,
} as const;

export const KV = {
  tinyBytesPerToken: 512, tinyBytes64: 32768, tinyKib64: 32,
  bytesPerToken2B: 106496, kibPerToken2B: 104, bytes8k2B: 872415232,
  mib8k2B: 832, cappedMib2B: 624,
  bytesPerToken9B: 344064, kibPerToken9B: 336, bytes8k9B: 2818572288,
  mib8k9B: 2688, cappedMib9B: 2016,
  bytesPerToken27B: 376832, kibPerToken27B: 368, bytes8k27B: 3087007744,
  mib8k27B: 2944, cappedMib27B: 2208,
  localMib2B: 208, globalMib2B: 416, localMib9B: 672, globalMib9B: 1344,
  localMib27B: 736, globalMib27B: 1472,
  layerBytesPerToken2B: 4096, layerBytesPerToken9B: 8192,
  layerBytesPerToken27B: 8192,
} as const;

/** Stable softmax over any vector of logits. */
export function softmax(z: readonly number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05); candidate order. */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  return softmax(CANONICAL.logits.map((v) => v / t));
}

/** GELU tanh approximation used by Gemma 2 (gelu_pytorch_tanh). */
export function geluTanh(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

/** Softcap c·tanh(x/c): attention scores use c = 50; final logits use c = 30. */
export function softcap(x: number, c = 50): number {
  return c * Math.tanh(x / c);
}

/** Thousands-separated integer string: fmt(2614341888) === "2,614,341,888". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
```

Notes for builders: import only the exports you use. `layer`, `layerAttn`,
`layerGeGLU` and `layerNorms` are per layer; `layersTotal = layers × layer`.
`attnWidth = heads × headDim`; `emb` is the single tied table (there is no
`lmHead`). `bf16GB` and `bf16GiB` are display values; compute bytes from
`bf16Bytes`. `kvCappedMiB` already assumes half the layers are local with a
4,096-token window and half are global at 8,192 tokens. `fmt` is for integer
counts (parameters, bytes); render losses, probabilities and GB/GiB values with
`.toFixed(...)` — `fmt(5.23)` would print `5`. `CANONICAL.probs` and
`CANONICAL.grad` are display-rounded; use `softmaxAt(1)` when a sum needs full
precision. Do not import anything else from `data.ts` without asking the lead.

## Anti-repetition contract — 24-chapter matrix

Each chapter owns ONE primary interaction, ONE visual metaphor and ONE check
format, per this matrix. The "Must NOT look like" column is binding against
GPT-2, Llama 3, BERT, Mixtral, the planned Qwen night market, and other
chapters in this course.

**Forbidden props and scenes — never reuse:**

- **GPT-2 (Course 01):** railway switchyard, levers and tracks; bead-string BPE
  press; parcel-tag conveyor; blown-up blueprint click-to-inspect; card catalog;
  seat tickets; LayerNorm wobbly bars + ruler; rolling receipt residual;
  library-slip QKV; folding-screen causal mask; four reading lamps; annotated
  code walker with bug toggles; organ pipes/dimmers GELU; bypass conveyor
  block; drawer tower voting head; control-room dry run; surprise-o-meter;
  reverse returns conveyor; hiker with two memo pads; tape-recorder train;
  raffle-drum sampling; hold-shelf KV cache; radio mixing-desk scale; horizontal
  band fold-out poster with numbered pencil rings.
- **Llama 3 (Course 02):** accordion fortune strip; punch-card label-maker/BPE
  merge queue; folded strip with shape sleeves; workbench parts tray + balance
  scale; two-sided coat-check ticket rack; analog compressor rack with VU
  needle; two turntables + protractors; climbing rope + carabiners; tailor's
  cutting mat; slatted shutter grid; radio patch bay with KV jacks; execution
  microscope code walker; three-channel mixing console/sluice faders;
  heavy-hose plugboard block; two filing cabinets + tray stack; theatre cue
  strip/fan of cards; surprise odometer; hydraulic valve wall; kiln firing
  curve/pyrometer; barograph strip chart; funnel/drip-tube sampler; warehouse
  pallet rack; architect's drafting table; lighthouse keeper's fold-out poster.
- **BERT (Course 03):** two-arm desk lamp; composing stick; film-strip light
  table; cutaway model + parts tray; ink-pad stamps; bookbinder press; three-bin
  sorter; blackout blinds bits; round-table seat picker; woven pattern grid;
  12-lens tray; split-flap board; cutters and clay; two-mill watermill; two
  reception desks/directory wall; letterpress proof press; ticket punch;
  cloakroom hooks; percolator + paper chart; exercise book; two-chute bench;
  open-book spread; type-case wall; mirrored double-door poster.
- **Mixtral (Course 04):** telephone exchange; ticket roll; clothesline shape
  sheets; cloth bundles + kitchen scale; rubber-stamp rack; practice amp;
  surveyor's compass; paint tins for GQA; flour mill; auction board; honey
  jars/jug; sorting bins; market baskets; canteen benches; two-storey switch
  house; back staircase; return ledger; tug-of-war S-curve; rain gauges; station
  board; cable spools; supermarket checkouts; tally sheet; signal-box poster.
- **Planned Qwen night market (avoid even as background):** paper lanterns,
  night stalls, market awnings, vendor carts, abacus stalls, ticket stalls,
  steam baskets, moon/night sky, string lights, price tags, market scales,
  spice/tea/silk goods, vendor ledgers, or any night-market street scene.
- **Gemma-neighbour look-alikes:** each matrix row owns its props. A chapter
  must not reuse another Gemma chapter's scene, prop styling or check chrome
  (for example, do not turn 2.0's small three-handle cabinet into a second
  1.1 catalog wall, or 4.3's long black bench into a second 2.2 prism rail).
  The story world is a glassworks; the chapter metaphors in the matrix are the
  assigned uses of its props. Follow the "Neighbour separations" list below.

**Signature exception:** only **6.3** may be a fold-out poster, and it must be
new art, layout and hotspot text: a continuous cutaway elevation of the
glassworks at the dunes (furnace shed → annealing lehr → lens bench → showroom),
with **word-labelled** etched-glass lens hotspots (not numbered), one reminder
card, and a pre-ticked "You built it" checklist. It is not GPT-2's banded
horizontal board, Llama 3's lighthouse, BERT's mirrored double door, Mixtral's
signal box, or Qwen's night market.

| Ch | Primary interaction (unique) | Visual metaphor / props | Check format → exact answer | Python snippet topic | Must NOT look like (prior courses / other chapters) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | **Word-swap prompt board:** tap four word tiles (opening `the → a`, `glassblower → kiln`, `shaped → cooled`, clip-on ending ` molten`); six glass lens discs re-weight with fixed toy logit deltas; reset. | Brass workbench with a five-block wooden prompt strip and six glass lens discs (diameter ∝ odds) on dark velvet. | Tap the lens disc that takes top odds once the toy ending ` molten` is clipped on → **` bowl`** (0.783; ` lens` falls to 0.043). | Stable softmax + labelled odds + argmax + loss/ppl over canonical logits (`next_token.py`). | GPT-2 1.0 switchyard/levers/tracks; Llama 3 1.0 accordion oracle strip; Mixtral 1.0 switchboard ticket; no cards, folding strips or rail tracks. |
| 1.1 | **SentencePiece catalog wall + brass sorter comb:** pick or type a phrase; the comb sweeps the `▁`-marked string and cuts it by greedy longest match; piece tiles drop into a tray; special-token plaques hang beside. | Tall wooden specimen-cabinet wall of glass drawers, a brass sorter comb, a tray of piece tiles and six special-token plaques. | Lift-the-flap drawer: how many pieces (with `<bos>`) does the toy encoder give `"gemma 2"`? Flaps 3 / 4 / 5 → **4** (`<bos> ▁gemma ▁ 2`). | Toy SentencePiece greedy encode on `"the glassblower"`, `"gemma 2"`, `"27b"`; print pieces, ids and counts (`catalog.py`). | GPT-2 1.1 bead-string press; Llama 3 1.1 punch-card label maker; Mixtral 1.1 ticket roll; no beads, punch cards, tickets or merge queues; not 2.0's pull-handle catalog. |
| 1.2 | **Kiln-shelf trays with brass label holders:** B and T steppers; six metal trays on a rail each carry one stage's shape; tap a tray to flip its brass label (ids → lookup ×8 → q → k/v → gate → logits). | Firebrick kiln shelves with six metal trays and brass label holders. | Set the brass thumb-wheel counter to the width of Tiny Gemma's tied logits per slot → **256** (three wheels start 0-0-0; arrows/tap to spin). | Shapes for B=2, T=5: ids, x, q, k, v, gate, logits; print shapes (`shapes.py`). | GPT-2 1.2 luggage conveyor/tags; Llama 3 1.2 folded route strip with sleeves; Mixtral 1.2 clothesline; no fold, sleeve, conveyor or suitcase. |
| 1.3 | **Pegboard parts list:** toggle Tiny / Gemma 2 2B; every part hangs as a brass tag with its shape and count; tap tags to add them to a running total; a hanging scale reads the total. | Workshop pegboard wall with hooks, brass part tags, one hanging scale and a pencilled parts ledger. | Tap the impostor tag that is NOT a Tiny Gemma part → **`separate lm_head`** among `emb (256, 64)`, `wq (64, 64)`, `wk (64, 32)`, `wv (64, 32)`, `wo (64, 64)`, gate/up/down, four norm collars, final norm. | Parameter counter: 12,288 + 49,152 + 256 = 61,696; total 139,840; fp32 559,360 B = 546.25 KiB (`count_params.py`). | GPT-2 1.3 exploded blueprint; Llama 3 1.3 workbench parts tray + balance scale; BERT cutaway model + tray; Mixtral blueprint; not 6.2's recipe plaques. |
| 2.0 | **Three pull-handle catalog drawers:** handles for raw bytes `t` (116), `g` (103), ` ` (32); each slides out a row from a seeded toy `emb (256, 64)`; loupe toggle ×1 ↔ ×8 rescales the row; an output window shows raw `emb` used unscaled. | Small three-drawer glass catalog cabinet with brass pull handles, a loupe and a slide-out row tray. | Three frosted panes: clear the pane showing what enters the block for byte 116 (`t`) with raw row `[0.5, -1.0, 0.25, 0.75]` → **`[4.0, -8.0, 2.0, 6.0]`** (×8), not raw or ×1/8. | Raw-byte lookup, ×√64 scaling, print shapes and first scaled values (`embedding.py`). | GPT-2 2.0 card catalog; Llama 3 2.0 two-sided ticket rack; BERT film-strip light table; Mixtral ticket roll; no tickets/cards; not 1.1's long cabinet wall. |
| 2.1 | **RMSNorm trim dial on a glass lathe:** component slider for `w`; toggle unit-offset `(1 + w)` vs plain `w`; readout shows RMS, `xhat` and output; eps 1e-6 fixed tag. | Glass-cutting lathe with a brass trim dial and a squared-glass readout pane. | Tap the strip that comes out of RMSNorm (w = 0) almost unchanged → **`[1, -1]`** (prints `[1.000, -1.000]`), not `[3, 4]` → `[0.849, 1.131]` or `[2, 0]` → `[1.414, 0.000]`. | Unit-offset RMSNorm on `[1.2, -0.8, 2.4, -2.8]`; print rms, xhat, output and plain-gain contrast (`rmsnorm.py`). | GPT-2 2.2 wobbly bars + ruler; Llama 3 2.1 compressor VU needle; Mixtral 2.1 leaning ruler; no bars, needles, rulers or centring. |
| 2.2 | **RoPE prism mounts on a seat rail:** two glass prism mounts (Q and K) ride seats 0–15; pair selector 0 / 1; step either seat; readout shows rotated pairs and `q·k`; θ = 10,000 fixed tag. | Optical rail with two rotating brass prism mounts, etched degree arcs and a glass pair in the centre. | Query at seat 2 and key at seat 5 score −0.0214. The key moves to seat 12: tap the query seat that recreates −0.0214 → **seat 9**. | RoPE pair 1 on q `[1, 0]`, k `[0.8, 0.6]`; print step, rotated vectors, dots at (2,5), (2,12), (9,12) (`rope.py`). | GPT-2 2.1 seat tickets; Llama 3 2.2 turntables + protractors; BERT round-table seat picker; Mixtral surveyor compass; no turntables, records or protractor tools. |
| 2.3 | **Vertical glass draw tower:** a tall column carries x past one station; four glass norm collars slide on; toggle pre-norm only vs sandwich (pre + post); Step / Run; tap a collar to read its equation. | Upright glass draw tower with one brass station, sliding glass collar rings and a tray at the foot. | Three ghost collar slots are outlined on the tower; tap the slot where `post_attention_layernorm` belongs → **between attention and the first add**. | Toy sandwich: `x + rms(attn(rms(x)))` then the MLP sandwich; print row and RMS after each (`sandwich.py`). | GPT-2 2.3 rolling receipt; Llama 3 2.3 climbing rope + carabiners; Mixtral return ledger; no receipt, rope, paper strips or hose; not 4.1's horizontal lehr. |
| 3.0 | **Projection rings with a GQA bracket:** four brass rings `wq`, `wk`, `wv`, `wo` around a glass row; an empty velvet bias tray; the bracket groups 4 query wires into 2 KV pairs; Tiny / 2B toggle shows non-square q and o at 2B. | Optical grinder's bench with four brass lens rings, an empty velvet bias tray and a wire bracket. | Multi-select: tick every query head that reads KV head 1 in Tiny Gemma, then press `Confirm` → **Q2 and Q3** (Q0, Q1 read KV0). | No-bias projections for B=1, T=5: print wq/wk/wv/wo shapes, q/k/v shapes, 12,288 params, head→KV map `[0, 0, 1, 1]` (`qkv.py`). | GPT-2 3.0 library slips / three-card fan; Llama 3 3.0 tailor's cutting mat; Mixtral 3.0 practice amp and paint tins; no cards, strips, shears or mats. |
| 3.1 | **Sliding frosted sash over a 12 × 12 score grid:** drag/tap the sash along a track to cover masked cells; layer toggle 0 (local window 8) / 1 (global); pick a query row; arrow keys/tap; visible-column counts update. | One tall mullioned window sash sliding along a brass track over a 12 × 12 etched glass score grid. | In layer 0 (window 8), row 10 is highlighted; tap the earliest key cell row 10 can see → **cell (10, 3)**. | Local vs global causal masks on T=12, W=8; print row 10 sets, local counts and totals 68 / 78 (`windows.py`). | GPT-2 3.1 folding screen; Llama 3 3.1 slatted louvre shutter; BERT woven pattern grid; Mixtral rain gauges; no room divider, louvre or blinds; not 6.1's static two-sash window. |
| 3.2 | **Brass softcap press:** raw-score slider −150…150 feeds two polished rollers; capped `50·tanh(x/50)` comes out; scale selector 0.25 / 0.0625 (2B, 9B) / 0.0833 (27B) applies before the cap; catch tray shows values. | Brass rolling press with two cylinders, a dial gauge and a catch tray of scored tiles. | A raw score of 100 leaves the press as 48.20. Turn the stop knob to the cap that did it → **50** (stops 10 → 10.00, 30 → 29.92, 50 → 48.20, 100 → 76.16). | Attention softcap 50 at 10/50/100/150; final cap 30 at 45; scales 0.25, 0.0625, 0.0833 (`softcap.py`). | GPT-2 3.2 reading lamps; Llama 3 3.2 radio patch bay; BERT 12-lens tray; Mixtral paint tins; no lamps, jacks, patch cords or lens trays; not 4.2's exit cap gauge. |
| 3.3 | **Hand-cranked grinding lathe code walker:** Back / Step / Reset cranks through `attention.py`; `CodeBlock` highlights the active line; a glass slide shows shapes + first values; head 0–3 and layer 0/1 selectors change the slide. | Manual grinding lathe with a hand crank, a long glass slide in a brass carriage and a leather head wheel. | Pick the missing line from the `<select>` menu → **`s = 50 * np.tanh(s / 50)`** (others: `s = s / 0.25`, `s = s / 50`, `s = 30 * np.tanh(s / 30)`). | Full Tiny attention in NumPy: rope, GQA repeat, scale 0.25, cap 50, local/global mask, softmax, `wo`; print shape + 3 values (`attention.py`). | GPT-2 3.3 annotated walker with bug toggles; Llama 3 3.3 execution microscope; no microscope lens, planted bugs or toggles; not a quiz card. |
| 4.0 | **Twin-bellows GeGLU furnace:** a tanh-GELU nozzle bellows and an up-path bellows feed a multiply gather; probe slider x (−4…4) rides the gate curve; gate on/off; product flows down to a mould. | Two leather bellows with brass nozzles facing a glass gather on a blowpipe, with a hinged curve board beside. | Tap the marked point on the gate's GELU curve lying below zero → **B (−1, −0.159)** among A (−2, −0.045), B (−1, −0.159), C (1, 0.841), D (2, 1.955). | `gelu_tanh` at −2…2; GeGLU (5, 64) → 256 → 64; print shapes, 49,152 params (`geglu.py`). | GPT-2 4.0 organ pipes / dimmer bank; Llama 3 4.0 three-channel mixing console; Mixtral 4.0 expert bench; no pipes, faders or mixing desk; not 2.3's tower or 4.1's lehr. |
| 4.1 | **Annealing lehr tunnel:** Step / Reset advances x through both stations, four collars and the final collar; each step prints the literal equation; five porcelain light switches on the wall toggle norm callouts. | Long brick annealing lehr tunnel with steel rollers, five porcelain switches and chalked equations on brick. | Flip the one switch whose norm is applied once after both layers, outside a single layer → **`final`** among `input`, `post_attention`, `pre_feedforward`, `post_feedforward`, `final`. | Two-layer toy block loop with `gemma_layer`; print row RMS after each layer and after final norm (`block.py`). | GPT-2 4.1 bypass conveyor; Llama 3 4.1 heavy-hose plugboard; Mixtral 4.2 two-storey switch house; BERT two-mill watermill; no hoses, plugs, conveyor, storeys; not 2.3's tower. |
| 4.2 | **Tied exit door with final softcap gauge:** a circular glass exit door swings back into the entry catalog; tied/untied toggle adds a phantom second table (+16,384 tiny; +589,824,000 for 2B); raw-logit slider −90…90 pushed through the 30·tanh gauge. | Circular glass exit door at the end of the furnace hall, with a small brass cap gauge beside it. | Digit-pad entry: the tied projection gives raw logit 45; enter the capped logit to one decimal → **27.2** (30·tanh(1.5) = 27.154). | Tied logits `x @ emb.T` with raw emb + final softcap; 45 → 27.15; tied savings 16,384 / 589,824,000; totals 2,614,341,888 vs 3,204,165,888 (`tied_head.py`). | GPT-2 4.2 drawer tower + voting booth; Llama 3 4.2 two filing cabinets + tray stack; no cabinets, drawers, cards or voting booth; not 3.2's press. |
| 4.3 | **Eight-station optical bench:** Step / Back or tap a brass carrier along a rail to reveal a stage slide for the 26-byte prompt; the last carrier fans the six odds. | Long black optical bench with eight brass carriers, glass slides and a small screen at the far end. | Tap the station where token ids turn into 64-number rows, scaled by 8 → **station 1 (`lookup ×8`, shape `(1, 26, 64)`)**. | Final stable softmax over canonical post-softcap logits; print top token, rounded probs, `sum 1.000`, top-3 (`dry_run.py`). | GPT-2 4.3 control-room snake track; Llama 3 4.3 theatre cue strip; Mixtral 4.3 back staircase; no tracks, curtains, cards or stairs; not 2.2's prism rail. |
| 5.0 | **Glass-cutter scoring pane:** p slider (0.01–1.0) moves a diamond scribe scoring a line of length −ln p across an etched pane; readout shows loss and ppl; canonical p = 0.439 pinned with a brass pin. | Glass cutter's bench with a diamond scribe, an etched pane with printed tick marks and three hanging brass tags. | A 0.20 chance gives which loss? Tap the hanging brass tag → **1.609** among 0.223, 1.609, 2.996. | Log-softmax cross-entropy over canonical logits; print log-prob −0.823020, loss 0.823, ppl 2.28, p 0.90 → 0.105, p 0.20 → 1.609 (`loss.py`). | GPT-2 5.0 surprise-o-meter; Llama 3 5.0 surprise odometer; no dials, wheels, meters or needles. |
| 5.1 | **Reverse heat path with six component tabs:** a glass rod runs right-to-left back from the loss; tabs `softmax`, `final cap 30`, `tied emb`, `post-norm`, `GeGLU`, `attention softcap 50` open local-derivative readouts; slope probe z shows `1 − tanh²(z/50)`; two hinged doors on the tied table. | Glassblowing rod cooling right to left, six brass tabs clipped along it, and a two-door hinged glass cabinet at the exit. | Flip the hinged tag showing the CE gradient for the correct token's (` lens`) logit → **−0.561** among +0.439, −0.561, +0.561, −0.439. | CE gradient, back through final cap (−0.555), softcap slopes 0.420 / 0.071 / 0.181 (`backprop.py`). | GPT-2 5.1 reverse returns conveyor; Llama 3 5.1 hydraulic valve wall; no conveyor, valves, pipes or gauges; not 4.1's switches or 5.0's hanging tags. |
| 5.2 | **Flyball governor on a lab stand:** throttle slider (lr) opens two brass balls labelled m and v; brake slider (weight decay) pads the hub; `Step once` updates w from 0.50; a clipped recipe card lists the lab's warmup 50 / total 800 / peak 3e-3 / cosine to 10% and says it is the lab's recipe, not a reported Gemma 2 setting. | Brass flyball governor on a wooden lab stand with a spindle, two balls, a brake pad and a clipped recipe card. | Interactive goal: with w = 0.50, g = 0.80, fresh ledgers (m = v = 0), wd = 0.01, move the throttle until one step lands w below 0.45 → first passing stop **lr 0.050**, w **0.44975** (0.049 → 0.450755 still too high). | Lab `lr_at` at 0, 25, 50, 400, 800; one AdamW step at lr 0.01 / 0.05 / 0.10 (`adamw.py`). | GPT-2 5.2 hiker + memo pads; Llama 3 5.2 kiln firing curve + pyrometer; no kiln curve, strip chart, hiker or footprints; not 2.2's optical rail or 5.3's panes. |
| 5.3 | **Etched glass panes:** a wide pane carries the loss curve from `tinyRun.json`; checkpoint sample panes hang on a drying rack; scrubber + Back/Step + Play (gated by reduced motion); final pane shows `next_token` bars; tap a pane to pin it. | Backlit etched-glass panes in wooden frames: one wide curve pane and narrow sample panes on a drying rack. | On the fixed toy batch slip, tap the row label holding the targets → **`y`** among `x`, `y`, `step`, `loss` (`y = x[1:]`; for `x[2] = e` the target is `y[2] = ' ' = x[3]`). | Shifted targets on the raw-byte prompt; print shapes `(25,)`, first six bytes of x and y, slot 2 mapping, True (`train_batch.py`). | GPT-2 5.3 tape recorder / reels / rewritten text box; Llama 3 5.3 barograph strip chart; BERT percolator chart; Mixtral training ledger; no paper roll, reels, pen arm or dial; not 5.2's governor. |
| 6.0 | **Prism spectroscope:** one beam splits into six beams whose widths are the (renormalized) odds; Temperature, top-k, top-p, greedy toggle; `Fire` draws with the hardcoded `default_rng(0)` stream and marks the chosen beam. | Brass optical spectroscope with a hinged prism, six light beams fanning across a dark card and a brass `Fire` lever. | Ordered two-tap: (1) at default settings, tap the beam u = 0.6370 lands on → **` bowl`** (cumulative 0.4391 → 0.7054); (2) tap the beam greedy picks → **` lens`**. | Seeded default draw → bowl, greedy → lens; T=0.7 + top-p 0.90 keep [0, 1, 2], renorm [0.589, 0.288, 0.122], u = 0.6370 → bowl (`sampling.py`). | GPT-2 6.0 raffle drum / ticket stubs; Llama 3 6.0 funnel + drip tubes; no drum, jar, tubes, drips or paper strips; not 3.0's rings. |
| 6.1 | **Two-sash mullioned window wall:** model selector (Tiny, 2B, 9B, 27B); context slider 0…8,192 (Tiny 0…64); `local window cap` toggle; left sash shows local layers' cache, right sash global layers', with a MiB counter. | Tall two-sash mullioned window: left half frosted (local), right half clear (global); each sash holds a stack of glass panes for its cache. | Two flip-window steppers: set local and global sashes for 2B at 8,192 tokens with the local cap on → local **208 MiB**, global **416 MiB**, total **624 MiB**. | KV bytes for Tiny (fp32) and 2B/9B/27B (bf16, full 8,192); capped MiB 624 / 2016 / 2208 (`kv_cache.py`). | GPT-2 6.1 hold shelf; Llama 3 6.1 warehouse pallet rack; no shelves, pallets, boxes, cards or odometers; not 3.1's sliding sash over a grid. |
| 6.2 | **Recipe plaque bench:** sliders for layers, width, query heads, KV heads, head_dim, hidden, vocab; presets Tiny / 2B / 9B / 27B; live params, bf16 GB/GiB, attention width vs hidden warning, query_pre_attn_scalar, KV cache; distillation/tokens strip. | Four glazed recipe plaques resting on a wooden bench with brass sliders and a chalk spec board. | Tap the plaque of the model distilled from 27B that saw 8T tokens → **`9B`** (2B also distilled from 27B but 2T; 27B teacher, 13T). | `count()` for 2B/9B/27B: print params, bf16 bytes, GiB, attention width / hidden, layer counts (`scale.py`). | GPT-2 6.2 radio bench / rotary dials; Llama 3 6.2 architect's drafting table; BERT type-case wall; no drafting table, calipers, dials or radio; not 1.3's pegboard. |
| 6.3 | **Fold-out field guide:** tap/hover etched-glass lens hotspots on a cutaway elevation to show one reminder card; pre-ticked `You built it` checklist; no quiz. | Wide fold-out cutaway elevation of the glassworks at the dunes: furnace shed, annealing lehr, lens bench, showroom glasshouse, dunes and sea-glass light. | **None** (no quiz; `You built it` checklist pre-ticked). | Whole-model recap: Tiny counts, one layer, prompt shapes and real totals (`one_page.py`). | GPT-2 horizontal band poster with numbered pencil rings; Llama 3 lighthouse keeper's poster; BERT mirrored double-door poster; Mixtral signal-box poster; Qwen night market; no numbered rings, red vertical strip or board-game bands. |

**Neighbour separations (also binding):** across the course, no two chapters may
share chrome. 1.0's six lens discs ≠ 1.1's drawer flaps ≠ 1.3's pegged part tags
≠ 6.2's three-dimensional plaques; 1.1's tall cabinet wall ≠ 2.0's small
three-handle catalog; 2.2's two prism mounts on a short seat rail ≠ 4.3's long
black bench with eight carriers; 2.3's upright draw tower ≠ 4.1's horizontal
lehr ≠ 5.3's backlit etched panes; 3.1's sliding sash over a score grid ≠ 6.1's
static two-sash window wall; 3.2's twin-roller press ≠ 4.2's exit door and cap
gauge; 4.0's twin bellows ≠ 5.2's flyball governor; 5.0's hanging brass tags ≠
5.1's hinged flip-tags ≠ 5.3's glass panes; 5.2's governor ≠ 2.2's optical rail
or 6.0's spectroscope; 6.0's fanned light beams ≠ 3.0's four brass projection
rings; 6.3's continuous cutaway elevation ≠ 1.3's pegboard and 4.1's lehr.
1.0's discs are round optical glass; 1.3's and 6.2's checks are both "tap the
right part/plaque", so 1.3 must stay a wall of hanging metal tags while 6.2 is
four heavy glazed plaques on a bench with live sliders.

**Check-format rules:** every chapter owns the check mechanism in its matrix
row — no two chapters share check chrome. All checks live in the flow of the
page (on-diagram tap, flap, counter, strip, pane, rail seat, slot, multi-select
chips, grid cell, knob stop, select menu, curve point, light switches, digit
pad, bench station, hanging tag, hinged tag, goal slider, batch-slip row, prism
beam, flip windows, plaque), never a bordered QuizCard clone or boxed quiz
panel. Correct answer: mint drawn tick/stamp + one-sentence explanation in body
font. Miss: gentle pencil nudge naming the intuition, no red X, no "Wrong",
retries free; every check option is a real button/control with a ≥ 44px hit
area (secondary controls ≥ 36px), keyboard reachable, state announced through
one `aria-live="polite"` region. The 5.2 check is an interactive goal
(slider), not a tap: its passing condition is computed from the AdamW step, and
once passed the mint stamp and reveal persist if the learner moves the slider
again. The 5.3 check lives on its own fixed toy batch slip, independent of the
playhead, the chart, and the lab JSON. The 6.0 check is an ordered two-tap:
the first beam tapped locks the first answer, the second completes it; a wrong
first tap nudges without consuming the second step.

## Blueprint format (exact headings, one file per lesson)

Write `design/gemma/lesson-N.md`:

```
# Lesson N — <lesson title>  (tab: "<lesson tab>")

**Promise:** <exact lesson promise from the metadata table>

**Story:** 3–5 sentences: the through-line and why each beat follows.

**Visual world:** palette/props/motifs for this lesson, and how it differs from
GPT-2, Llama 3, BERT, Mixtral, Qwen and its Gemma neighbours.

**Code thread:** files/functions introduced and carried forward; weight/shape
names.

**Real result by the end:** what the learner can explain and run.

## N.0 — <tab> · "<chapter title>"
- **Intro (one line, shown under the title):** <exact intro from the metadata table>
- **Why this, now:** 1–2 sentences of plain-language motivation.
- **Main visual:** exact scene, objects, labels, layout at 608px; how it simplifies at 480px, 350px and 280px; what animates and the complete static reduced-motion pose.
- **Interaction:** initial state, every control, state transitions, exact feedback/nudges, keyboard and tap fallbacks, aria-live behaviour. Must match the matrix row.
- **Copy:** exact page copy: paragraphs, labels, arrow notes, caption/bridge, plus the prose word count (≤ 110, excluding labels/code/feedback). No backtick glyphs in UI strings.
- **Check yourself:** format, placement, exact prompt, options/answer, gentle nudge for every miss, reveal, keyboard/tap, and how retries stay open. Must match the matrix row's unique check format.
- **Python snippet:** filename (from the pack), exact tested code, exact output block, one or two "point at" labels. Use the tested pack verbatim or semantically identical with identical printed output.
- **Numbers:** every value used and its provenance (brief, `data.ts`, snippet run, `tinyRun.json` field).
- **Hand-drawn details:** 2–4 specific arrows/underlines/stamps/tape notes that carry meaning, not decoration.
- **Avoid:** traps specific to this chapter (repetition with prior courses or neighbours, clutter, wrong intuitions, invented facts).
- **Implementation hints:** React state, shared kit pieces, data imports, responsive/container-query notes, local helpers.
```

Repeat the `## N.M — <tab> · "<chapter title>"` block for M = 0, 1, 2, 3
(each `·` is a literal middle dot). No "TBD" copy anywhere. The only external
references allowed are the `tinyRun.json` fields in 5.3: name the field and the
formatting rule, and never print a placeholder value — the UI reads the file at
build time. 5.3's blueprint is verified against the real JSON once it lands.

## Deliverable checklist for each writer

- File exists at `design/gemma/lesson-N.md` with the exact headings above;
  lesson title/tab/promise and all four chapter tabs/titles/intros match the
  metadata tables character-for-character (including `·`, `×`, `√`, `θ`); no
  TBD copy.
- All four chapters match their matrix row: one unique primary interaction, one
  visual metaphor/props set, one distinct check format with the exact answer,
  the assigned snippet filename/topic, and none of the forbidden GPT-2 / Llama
  3 / BERT / Mixtral / Qwen props or neighbour chrome.
- Every chapter has no box-inside-box, no emoji or tick/cross glyphs, prose
  ≤ 110 words with the count stated, handwriting labels ≤ 10 words, and all
  numbers trace to the brief, `data.ts`, the tested snippet pack, or
  `tinyRun.json`.
- Every check has an exact prompt, a gentle nudge for every miss (no red X, no
  "Wrong"), the correct reveal, keyboard/tap notes, ≥ 44px targets, one live
  region, and keeps retries open.
- Every Python snippet is the tested pack's code with its exact printed output
  (or semantically identical with identical output); shapes and weight names
  follow the shared conventions; no snippet uses a forbidden library or
  invents a Gemma 2 fact.
- 5.2 labels warmup/cosine/AdamW settings as the lab's own recipe; 5.3 reads
  only from `tinyRun.json` fields, uses `.toFixed(2)` for every loss label, and
  keeps its toy batch-slip check independent of the playhead and JSON.
- 6.3 is a new cutaway glassworks elevation with word-labelled lens hotspots,
  one reminder card, a pre-ticked "You built it" checklist and no quiz.
- Stay in your assigned lesson; do not write other lessons' files or edit
  anything under `src/`.
