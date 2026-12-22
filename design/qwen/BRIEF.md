# Building LLM · Course 05 — Re-building Qwen 2.5

This brief is the shared source of truth for the six lesson writers (one file
each: `design/qwen/lesson-N.md`). Read `../../design.md` first for the visual
system and Field Notes voice, and skim `../llama3/BRIEF.md` for the established
format. Course 05 is its own build: **do not reuse any previous course's
scenes, props, interactions, check chrome or copy moves** (see the
anti-repetition contract). The shared world is a lantern-lit night market at
dusk, not a harbor, railway, library, bindery, hotel or station.

## The series

**Building LLM** — replicate popular models from scratch. Course 05:
**Re-building Qwen 2.5**. Python + NumPy + stdlib only, no ML/algorithm
libraries.

- **Learner:** a curious adult who can read simple Python and remembers almost
  no linear algebra. Every formula arrives as a picture first, then as a short
  runnable NumPy snippet. They leave able to explain and rebuild Qwen 2.5's
  tokenizer and dense decoder forward pass (QKV biases, RMSNorm, RoPE, GQA,
  SwiGLU, untied head), its loss and bias-aware backward pass, AdamW schedule,
  sampler, KV cache and 7B/72B scale arithmetic — and to say exactly what is
  Qwen-specific.
- **Course promise (one line):** Same next-token job, bazaar edition — a dense
  7.6-billion-parameter Qwen 2.5 rebuilt with QKV biases, grouped attention and
  one NumPy array at a time.
- **Structure:** 6 lessons × 4 chapters = 24 short chapters. Each chapter has
  one big visual/interaction, one "check yourself" beat inline in the page, and
  one compact Python snippet. Each lesson has four beats: hook → mechanism →
  nuance → build/use it. 6.3 is the poster finale: no check, one recap snippet.
- **Running story world:** a lantern-lit night market at dusk. A merchant's
  stall (Stall 7B) opens under strings of paper lanterns; multilingual signboards,
  spice tins, crates, cloth banners, brass scales, chalk slates, sauce pots,
  steamers, parasols, handcarts, urns, pinwheels and an ice wall carry the
  mechanisms. The canonical prompt is `"the lantern merchant opened the"`; Tiny
  Qwen trains on a night-market verse corpus, and the final field guide is a
  three-panel fold-out night-market plan. Every chapter still gets its own
  physically specific metaphor from the matrix below. **Do not copy Mixtral's
  4.0 market-stall table with eight numbered wicker baskets**, and do not import
  its auction board, honey jars, flour mill, paint tins, canteen benches,
  switch house, return ledger, rain gauges, arrival board, cable spools,
  supermarket checkouts, tally sheet or wiring poster.

## Exact metadata (single source of truth)

Registry keys for the lead: `id: "qwen"`, `seriesNo: "05"`, `title:
"Re-building Qwen 2.5"`, `shortTitle: "Qwen 2.5 from scratch"`, `lessons: 6`,
`chaptersPerLesson: 4`, `chapters: 24`, `href: "#qwen/1/0"`. Route:
`#qwen/<lesson>/<chapter>`. Lesson directories:
`src/qwen/chapters/lessonN/`.

Blueprint writers must copy **lesson title, lesson tab, lesson promise, chapter
tab, chapter title and intro** from these tables verbatim: headings are
`## N.M — <tab> · "<chapter title>"`, the lesson header line is
`# Lesson N — <lesson title>  (tab: "<lesson tab>")`, the `**Promise:**` line
equals the lesson promise, and the `**Intro (one line, shown under the title):**`
line equals the chapter intro character-for-character. The lead syncs
`src/content/qwen.ts` to these tables; do not paraphrase.

| # | Lesson tab | Lesson title | Lesson promise (exact) |
| --- | --- | --- | --- |
| 1 | First stall | The lantern merchant's guesser | Same next-token job, new market: 256 raw byte ids, grouped attention, SwiGLU, RoPE at a million, and biases on Q, K and V — all mapped onto a 125,504-parameter Tiny Qwen. |
| 2 | Lantern row | Rows lit along the lane | Every token id pulls a row from the stall's tables, RMSNorm keeps its direction, RoPE turns pairs at θ = 1,000,000, and four query heads share two KV heads. |
| 3 | Wick & mirror | Light through biased glass | Three projections carry their own learned biases, grouped attention shares two KV heads, and a scale of 1/4 writes Tiny Qwen's attention out in NumPy. |
| 4 | Stall frame | The stall's working frame | Two residual adds wrap attention and a SwiGLU through two RMSNorms; 28 blocks stack on one stream, then an untied head reads out six odds. |
| 5 | Paying up | Taking the loss, paying it back | Measure surprise, send blame back through softmax and into the Q, K and V biases, follow the lab's AdamW recipe, and press play on a real Tiny Qwen run. |
| 6 | Closing time | Closing time at the market | Sample with temperature, top-k and top-p, size the KV cache, turn the dials to 7B, 72B and the 0.5B–72B family, and fold the whole market onto one page. |

Lesson tabs are 9–13 characters: at ≥1080px tighten padding or the tab
font size so all six fit on one top-edge line.

### Chapters (24 tabs, all unique, max 10 chars; all intros ≤ 115 chars)

| Ch | Tab | Chapter title | Intro (exact, one line) | Chars |
| --- | --- | --- | --- | --- |
| 1.0 | First bid | The next token, one bid. | Qwen 2.5 still does one job: guess the next token. Meet the night market where every stall serves that guess. | 109 |
| 1.1 | Tokens | 152,064 pieces on the stall. | Qwen 2.5's vocabulary holds 152,064 token pieces; the Tiny lab reads 256 raw bytes instead. | 91 |
| 1.2 | Shapes | Rows ride the cart in arrays. | A batch of token ids rides the Qwen pipeline; every stall stamps its shape onto the cart. | 89 |
| 1.3 | Inventory | Tiny Qwen, 125,504 numbers. | Tiny Qwen on the stall rail: 125,504 numbers, two layers, and every Qwen 2.5 trick in miniature. | 96 |
| 2.0 | Lanterns | One id lights one lantern. | Each token id lights its own lantern from the stall's table and carries that row into the residual stream. | 106 |
| 2.1 | RMSNorm | The flame keeps its shape. | RMSNorm divides each row by its root-mean-square, then scales by a learned gain — eps 1e-6 in Qwen 2.5. | 103 |
| 2.2 | RoPE | Seats turn the swivel hook. | Qwen 2.5 rotates each query/key pair by an angle set by the token's seat, with θ = 1,000,000. | 93 |
| 2.3 | Groups | Seven queries, one wick. | Qwen2.5-7B shares each KV head across seven query heads; Tiny Qwen pairs four query heads with two KV heads. | 108 |
| 3.0 | SwiGLU | A gate that multiplies. | Qwen 2.5's feed-forward block gates an up path with a SiLU gate, then projects down — hidden width 18,944 on 7B. | 112 |
| 3.1 | Biases | A brass weight on Q, K, V. | Qwen 2.5 adds one learned bias vector to each query, key and value projection — and nowhere else in the block. | 110 |
| 3.2 | Tallies | 4,608 weights per layer. | Count every bias number in one 7B layer — 3,584 on Q, 512 on K, 512 on V — then across all 28 layers. | 101 |
| 3.3 | Block | One stall, through and through. | All of one Tiny Qwen block in a single function: RMSNorm, biased Q/K/V, grouped attention, SwiGLU, two adds. | 108 |
| 4.0 | Stack | Two stalls, one stream. | A token's row rides the residual stream through two Tiny Qwen blocks; each stall adds its edit and passes it on. | 112 |
| 4.1 | Positions | 131,072 seats, one pole. | Qwen2.5-7B reads 131,072 tokens; RoPE with θ = 1,000,000 keeps every seat's angles finite and smooth. | 101 |
| 4.2 | Head | The untied exit sign. | Qwen2.5-7B unties its output head from the embedding table, adding a second 152,064 × 3,584 matrix at the exit. | 111 |
| 4.3 | Dry run | The prompt reaches six odds. | Follow a 31-byte prompt through Tiny Qwen and read its six next-token probabilities at the stall counter. | 105 |
| 5.0 | Loss | What the right bid cost. | The right answer was ' stall'. Cross-entropy takes the probability Qwen gave it and reads off the surprise. | 107 |
| 5.1 | Backprop | Blame rides the bias home. | Blame flows back from softmax through the output head and into each Q, K and V bias, summed over every token. | 109 |
| 5.2 | AdamW | Two ledgers, one recipe. | The lab's warmup-and-cosine schedule drives AdamW while two running ledgers steer each weight, over 700 steps. | 110 |
| 5.3 | Playback | A real run, haggled down. | A real Tiny Qwen training run: loss falls, blank slips turn into a night-market sentence. | 89 |
| 6.0 | Sampling | Pick a lantern, not the brightest. | Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps the stall talking. | 110 |
| 6.1 | KV cache | Two handcarts of memory. | Generation caches keys and values. Qwen 2.5's grouped attention stores 4 KV heads per layer — 56 KiB per token. | 111 |
| 6.2 | Scale | From Tiny to 72B in nine dials. | Turn layers, width, heads, KV heads, head_dim, hidden and vocab; Tiny 125,504, 7B 7.6 billion, 72B 72.7 billion. | 112 |
| 6.3 | One page | The market, on one page. | Fold it out. Every piece of Tiny Qwen and the Qwen2.5 family in one night-market field guide. | 93 |

`src/content/qwen.ts` is synced from these tables (`src/content/qwen.test.ts`).

Verified metadata (22 Dec 2026): 6 lessons, 24 chapters, 24 unique chapter
tabs, max chapter tab 9 characters, all intros 89–112 characters (≤ 115), all
character counts equal `len(intro)`, and the lesson headers in
`design/qwen/lesson-1.md` … `lesson-6.md` match these rows character-for-character.
**Prompt length:** chapter 4.3's intro says `31-byte prompt`; `PROMPT`
(`"the lantern merchant opened the"`) is exactly 31 ASCII characters. The
table, lesson 4 blueprint and `src/content/qwen.ts` match verbatim; chapter
4.3 does not need to print a byte count.

## Canon: Tiny Qwen and Qwen 2.5 (verified numbers)

Every chapter uses these numbers; never retype a conflicting value. All were
re-derived with Python 3 + NumPy 2.5.4 and checked against Qwen's public
configs, tokenizer files, safetensors index files and model card, plus the
Qwen2.5 Technical Report (arXiv 2412.15115). Do not invent a training step
count, optimizer warmup for the real 7B/72B, benchmark score or dataset mix.

| knob | Tiny Qwen (we build) | Qwen2.5-7B (real) | Qwen2.5-72B (preset only) |
| --- | --- | --- | --- |
| vocab_size | 256 (raw bytes, lab) | 152,064 config rows (151,665 tokenizer entries) | 152,064 |
| context (block_size) | 64 | 131,072 | 131,072 |
| d_model | 64 | 3,584 | 8,192 |
| n_layers | 2 | 28 | 80 |
| query heads | 4 | 28 | 64 |
| KV heads | 2 (group size 2) | 4 (group size 7) | 8 (group size 8) |
| head_dim | 16 | 128 | 128 |
| SwiGLU hidden | 176 | 18,944 | 29,568 |
| RoPE theta | 1,000,000 | 1,000,000 | 1,000,000 |
| RMSNorm eps | 1e-6 | 1e-6 | 1e-5 |
| biases | Q, K, V only (128/layer; 256 total) | Q, K, V only (4,608/layer; 129,024 total; 84 bias tensors) | Q, K, V only (10,240/layer; 819,200 total; 240 bias tensors) |
| LM head | untied | untied | untied |
| parameters | 125,504 | 7,615,616,512 | 72,706,203,648 |

**Tiny Qwen is our 125,504-parameter lab model (raw-byte vocab, two layers),
not a released Qwen checkpoint.** It is Tiny Llama's 125,248 plus 256 QKV bias
numbers: 128 per layer × 2 layers.

Parameter breakdown (Qwen bias rule: Q, K and V have biases; `o_proj`, the
three SwiGLU matrices, both norms per layer and the final norm have none):

- **Tiny Qwen — 125,504:** `emb` 256×64 = 16,384; `lm_head` 256×64 = 16,384;
  final norm 64; 2 layers × 46,336 = 92,672. One layer: attn **12,416**
  (`wq` 4,096 + `bq` 64 + `wk` 2,048 + `bk` 32 + `wv` 2,048 + `bv` 32 +
  `wo` 4,096, no `bo`) + SwiGLU **33,792** (`w_gate`, `w_up`, `w_down`:
  3 × 64×176, no biases) + norms 128 (`g1`, `g2`). QKV biases 128/layer,
  256 total. Float32 weights = 502,016 bytes = 490.25 KiB. Tiny KV cache in
  float32: 512 bytes/token, 32,768 bytes = **32 KiB** at 64 tokens.
- **Qwen2.5-7B — 7,615,616,512:** `emb` 152,064×3,584 = 544,997,376;
  `lm_head` 544,997,376; final norm 3,584; 28 layers × **233,057,792** =
  6,525,618,176. One layer: GQA attn **29,364,736** (`wq` 12,845,056 +
  `bq` 3,584 + `wk` 1,835,008 + `bk` 512 + `wv` 1,835,008 + `bv` 512 +
  `wo` 12,845,056, no `bo`) + SwiGLU **203,685,888** (3 × 3,584×18,944) +
  norms 7,168. Layers + final norm = **6,525,621,760** non-embedding numbers
  (model card rounds to 6.53B). QKV biases: 4,608/layer (3,584 + 512 + 512),
  129,024 across 28 layers, **84 bias tensors**. Untied head adds 544,997,376
  over a tied counterfactual **7,070,619,136**. BF16 weights =
  15,231,233,024 bytes = **15.23 GB** decimal (14.19 GiB); public index
  `total_size` matches 15,231,233,024. Model card: 7.61B parameters.
- **Qwen2.5-72B — 72,706,203,648:** `emb` = `lm_head` = 152,064×8,192 =
  1,245,708,288; final norm 8,192; 80 layers × **877,684,736** =
  70,214,778,880. One layer: attn **151,005,184** + SwiGLU **726,663,168**
  + norms 16,384. QKV biases: 10,240/layer (8,192 + 1,024 + 1,024),
  819,200 total, **240 bias tensors**. BF16 weights = 145,412,407,296 bytes
  = **145.41 GB** decimal (135.43 GiB). 64 Q / 8 KV heads (group size 8),
  hidden 29,568, eps 1e-5.
- **KV cache, fp16/bf16, all 28 layers of 7B GQA:** 2 (K and V) × 28 layers ×
  4 KV heads × 128 × 2 bytes = **57,344 bytes = 56 KiB per token**; 8,192
  tokens = 469,762,048 bytes = **448 MiB**; 131,072 tokens = 7,516,192,768
  bytes = **7 GiB** (display `7.0 GiB`; KiB/MiB/GiB are binary: 1 GiB = 2^30 bytes). Full MHA
  (28 KV heads) is 7× larger: 401,408 bytes = **392 KiB/token**; 8,192 tokens
  = 3,136 MiB = 3.0625 GiB; 131,072 tokens = **49 GiB**. Tiny fp32 KV:
  **512 bytes/token**, **32 KiB** at 64. 72B bf16 KV: 327,680 bytes =
  **320 KiB/token**; 131,072 tokens = **40 GiB**.
- **Tokenizer / context facts:** Qwen2.5-7B and 0.5B public `tokenizer.json`
  both contain **151,643 base BPE entries + 22 added tokens = 151,665
  tokenizer entries**, with **151,387 merges**. The 7B model config pads
  `vocab_size` to **152,064**, leaving **399 unreachable extra rows**
  (152,064 − 151,665); the 0.5B config uses 151,936, leaving 271. Verified
  added-token IDs: `<|endoftext|>` 151643, `<|im_start|>` 151644,
  `<|im_end|>` 151645; added tokens run through 151664, including
  `<tool_call>` 151657 and vision/FIM tokens. Tokenizer config:
  `tokenizer_class` `Qwen2Tokenizer`, `bos_token` null, `eos_token` and
  `pad_token` `<|endoftext|>`, `add_bos_token` false, `model_max_length`
  131072. The tokenizer is byte-level BPE; `" the"` (279) and `"the"` (1782)
  are different pieces, and `" shutters"` splits into `" shut"` (9311) +
  `"ters"` (5045). Qwen2.5 was pre-trained on **18 trillion tokens** (scaled
  up from Qwen2's 7T; arXiv 2412.15115) and supports **29+ languages** (model
  card).
- **Qwen 2.5 quirks to keep faithful:** learned biases exist on **Q, K and V
  only** — not on `o_proj`, SwiGLU, any norm, or the output head. The public
  7B safetensors index has exactly 84 `.bias` tensors (28 layers × Q/K/V) and
  the 72B index 240; the HF config has no `attention_bias` flag, so cite the
  index/files, not a guessed config field. The 7B/72B/14B/32B heads are untied
  (`tie_word_embeddings: false`); the 0.5B/1.5B/3B models tie embeddings and
  use `vocab_size` 151,936. RMSNorm has **no mean subtraction and no beta**
  (7B/Tiny eps 1e-6; 72B/14B/32B eps 1e-5). RoPE sits on Q/K only with
  theta **1,000,000**. GQA group sizes: Tiny 2, 7B 7, 72B 8. SwiGLU has no
  biases and hidden widths 176 / 18,944 / 29,568. The decoder is **dense**
  (no Mixtral router or experts). The lab's Tiny Qwen is fp32, raw-byte vocab
  256, so training finishes on a laptop; 1.1 teaches the real 7B tokenizer
  facts without loading it — say this once, without apology.
- **Lab training recipe (`scripts/tiny_qwen_lab.py`):** peak LR 3e-3, minimum
  LR ratio 0.1, 40 warmup steps, 700 total steps, batch 16, weight decay 0.01
  applied decoupled to all parameters, global-norm grad clip 1.0, AdamW β1
  0.9, β2 0.999, eps 1e-8, fp32, linear warmup then cosine decay. Do not
  present these as Qwen2.5-7B's published optimizer settings; they are our
  Tiny lab recipe. Do not invent a 7B warmup-step count.

**Weight names (use everywhere):** `emb (vocab, C)`, `lm_head (vocab, C)`;
per layer `wq (C, C)`, `bq (C,)`, `wk (C, KV·D)`, `bk (KV·D,)`,
`wv (C, KV·D)`, `bv (KV·D,)`, `wo (C, C)`, `w_gate (C, F)`, `w_up (C, F)`,
`w_down (F, C)`, `g1 (C,)`, `g2 (C,)`; final norm `g_f (C,)`. No `bo`, no
MLP biases, no norm biases. `q = (x @ wq + bq).reshape(B, T, H, D).transpose(0,
2, 1, 3)`; `k/v` use `wk/wv` plus `bk/bv` and `KV`; logits =
`rmsnorm(x, g_f) @ lm_head.T`.

## One canonical next-token distribution (chapters 4.3, 5.0, 5.1, 6.0)

Do **not** reuse GPT-2's `"the cat sat on the"` or Llama 3's `"the harbor at
dawn was"` table. Use this exact table wherever a next-token distribution is
shown by hand (1.0's toy `bq` cart and 5.3's `tinyRun.json` `next_token` are
separate):

```
prompt:     "the lantern merchant opened the"   (31 characters)
prompt pieces (Qwen2.5-7B): ["the":1782, " lantern":73165, " merchant":29238,
                              " opened":8930, " the":279]   (5 pieces)
candidates: [" stall", " gate", " ledger", " crate", " shutters", " curtain"]
pieces:     1, 1, 1, 1, 2 (" shut":9311 + "ters":5045), 1
logits:     [ 3.2,    2.6,    2.1,    1.5,    1.0,    0.3 ]
probs (T=1):[ 0.448,  0.246,  0.149,  0.082,  0.050,  0.025 ]  (full: 0.448392, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672)
target:     index 0, " stall"
loss:       -ln(0.448392) = 0.802088 → 0.802      perplexity = e^loss = 2.230193 → 2.23
CE gradient dlogits = probs - one-hot(target) = [-0.552, 0.246, 0.149, 0.082, 0.050, 0.025]
           (full: [-0.551608, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672])
```

Rounded probs at 3 dp sum exactly to 1.000 (full precision also sums to 1.0);
say "the six odds sum to 1" and use `softmaxAt(1)` when a sum must be shown
at full precision. Token strings keep the leading space; `CANONICAL.words`
holds trimmed words. Verified stable-softmax output with NumPy print precision
3: `[0.448 0.246 0.149 0.082 0.05 0.025]` (display `0.050` in copy). The
candidates are a six-way slice for teaching; Tiny Qwen's real head has 256
raw-byte logits and its trained lab run has its own next-token distribution
(see 5.3 and the lab JSON contract). Do not imply the canonical six logits are
the trained lab run's output.

## Verified check/demo anchors (canon checks used across lessons)

Every per-chapter check prompt, option set, answer, nudge and reveal lives in
that lesson's blueprint (`design/qwen/lesson-N.md`) and is binding there. The
values below are the shared arithmetic anchors those blueprints build on; all
were re-verified with Python 3.15.0 + NumPy 2.5.4.

Blueprint aliases: `§ Canon`, `§ Canon: Tiny Qwen and Qwen 2.5` and
`§ "Canon — Tiny Qwen"` mean § "Canon: Tiny Qwen and Qwen 2.5 (verified
numbers)"; `§ "Verified check/demo anchors" 1.0` means the 1.0 row of the
per-chapter fixed-anchor table; `§ "Verified anchors — Sampling"` /
`§ Verified anchors — Sampling` mean the **Sampling (6.0)** bullet below;
`§ 5.1`, `§ 5.2` and `§ 6.0` mean the corresponding rows of the fixed-anchor
table; `§ "One canonical next-token distribution"` / `§ Canonical distribution`
mean § "One canonical next-token distribution"; and `§ Lab training recipe and
Lab JSON contract` means § "Tiny Qwen training run —
`src/qwen/lab/tinyRun.json` contract (Lab training recipe and Lab JSON
contract)".

- **Canonical next token:** prompt `"the lantern merchant opened the"`,
  logits `[3.2, 2.6, 2.1, 1.5, 1.0, 0.3]`, candidates
  `[" stall"," gate"," ledger"," crate"," shutters"," curtain"]`, exact probs
  `[0.448392, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672]` (3 dp
  `[0.448, 0.246, 0.149, 0.082, 0.050, 0.025]`), top `" stall"` at 0.448392,
  loss `0.802088` (0.802), ppl `2.23`, CE gradient
  `[-0.552, 0.246, 0.149, 0.082, 0.050, 0.025]`.
- **Tiny Qwen (125,504):** vocab 256, block 64, d_model 64, 2 layers, 4 Q /
  2 KV heads, head_dim 16, SwiGLU hidden 176, RoPE θ 1,000,000, eps 1e-6,
  Q/K/V biases only (128/layer, 256 total), untied head, 502,016 B fp32 =
  490.25 KiB. Breakdown: emb 16,384 + lm_head 16,384 + final norm 64 +
  2 × 46,336 (attn 12,416 + SwiGLU 33,792 + norms 128).
- **Qwen2.5-7B (7,615,616,512):** vocab 152,064 (151,665 tokenizer entries +
  399 pad; 151,387 merges; 151,643 base + 22 added; special ids
  `<|endoftext|>` 151,643, `<|im_start|>` 151,644, `<|im_end|>` 151,645),
  context 131,072, d_model 3,584, 28 layers, 28 Q / 4 KV heads (group 7),
  head_dim 128, SwiGLU hidden 18,944, eps 1e-6, Q/K/V biases. Emb = lm_head =
  544,997,376; one layer = 233,057,792 (attn 29,364,736 + SwiGLU 203,685,888
  + norms 7,168); 28 layers = 6,525,618,176; final norm 3,584; tied
  counterfactual 7,070,619,136 (saving 544,997,376); biases 4,608/layer,
  129,024 total, 84 tensors; bf16 15,231,233,024 B = 15.23 GB / 14.19 GiB.
- **Qwen2.5-72B (72,706,203,648):** vocab 152,064, context 131,072, d_model
  8,192, 80 layers, 64 Q / 8 KV heads (group 8), head_dim 128, hidden 29,568,
  eps 1e-5, Q/K/V biases (10,240/layer; 819,200 total; 240 tensors); bf16
  145,412,407,296 B. Family: 0.5B 494,032,768; 1.5B 1,543,714,304; 3B
  3,085,938,688 (tied, vocab 151,936, ctx 32,768); 7B 7,615,616,512; 14B
  14,770,033,664; 32B 32,763,876,352; 72B 72,706,203,648.
- **KV cache (bf16):** 7B GQA 57,344 B = 56 KiB/token, 448 MiB at 8,192, 7.0 GiB
  at 131,072; MHA 401,408 B = 392 KiB/token, 3,136 MiB at 8,192, 49.0 GiB at
  131,072. Tiny fp32 512 B/token, 32 KiB at 64. 72B GQA 327,680 B = 320
  KiB/token, 40 GiB at 131,072.
- **Tokenizer samples:** `the` 1782, ` lantern` 73165, ` merchant` 29238,
  ` opened` 8930, ` the` 279; ` shut` 9311 + `ters` 5045; ` stall` 42693;
  prompt is 5 pieces, + `" stall"` is 6, + `" shutters"` is 7.
- **Lab run (5.3, read from JSON):** 700 steps, 73 loss points, checkpoints at
  0/70/175/350/525/700, losses `.toFixed(2)` = `5.51, 0.59, 0.11, 0.09, 0.08,
  0.08`, `final_loss` 0.075409; top `" stall"` p 0.809585 (display 0.810);
  final sample contains `"the lantern merchant opened the stall."`.
- **Sampling (6.0):** fixed `default_rng(0)` uniform stream starts 0.636962;
  at default T = 1, top-k 6, top-p 1: first draw u = 0.636962 picks index 1
  `" gate"`, greedy skips the draw and picks index 0 `" stall"`. Top-p keeps
  the lantern that crosses the threshold (best-first until the running mass
  reaches or exceeds p): at T = 0.7 / top-p 0.90 keeps `[0, 1, 2]` and
  renormalises to `[0.612700, 0.260013, 0.127287]` (3 dp `[0.613, 0.260,
  0.127]`); at T = 1 / top-p 0.90 keeps `[0, 1, 2, 3]` (`" crate"` crosses)
  and renormalises to `[0.484410, 0.265850, 0.161246, 0.088494]` (3 dp
  `[0.484, 0.266, 0.161, 0.088]`). Top-k 3 at T = 1, top-p 1 keeps `[0, 1, 2]`
  at exact `[0.531439, 0.291660, 0.176901]` (3 dp `[0.531, 0.292, 0.177]`).
  The ordered two-tap check runs at its own fixed T = 1, top-k 6, top-p 1,
  Draw mode, first draw u = 0.636962: step 1 `" gate"`, step 2 greedy `" stall"`,
  and never reads the scene controls.
- **AdamW (5.2, lab recipe):** 700 steps, warmup 40, peak 3e-3, cosine to 10%
  (3e-4), wd 0.01, β 0.9/0.999; LR at `[0, 20, 40, 370, 700]` =
  `[0.000000, 0.001500, 0.003000, 0.001650, 0.000300]`.

### Per-chapter fixed check/demo anchors

These are the fixed constants beside each check; blueprints own the exact
prompt, options, nudges and reveals.

| Ch | Fixed check/demo values (green = answer) |
| --- | --- |
| 1.0 | `x [[1.0, 0.5], [2.0, −1.0]]`, `Wq [[0.5, −0.5], [0.25, 1.0]]`, `bq [0.1, −0.2]`; row 0 → `[0.625, 0.000]`, row 1 → `[0.750, −2.000]`; shifted → `[[0.725, −0.200], [0.850, −2.200]]`; answer `[0.725, −0.200]`. |
| 1.1 | Toy phrasebook 16 pieces, ids 0–15; `the lantern merchant` → 6 pieces `[8, 9, 10, 1, 2, 3]`; `stall 开门` → 7 pieces `[15, 8, 12, 11, 11, 5, 6]`; `lantern gate` → 12 pieces with one `<unk>` (id 0); answer `7`. |
| 1.2 | Default `B = 2, T = 5`: `ids (2, 5)`, `x (2, 5, 64)`, `q (2, 5, 4, 16)`, `k, v (2, 5, 2, 16)`, `logits (2, 5, 256)`; Tiny group 2, 7B group 7; answer `q` `(2, 5, 4, 16)`. |
| 1.3 | Bias-free groups: embedding 16,384; untied head 16,384; attention 24,576; SwiGLU 67,584; norms 320; subtotal 125,248; biases 128/layer, 256 total; Tiny Qwen 125,504; fp32 502,016 B = 490.25 KiB; answer `Q/K/V biases`. |
| 2.0 | Toy `emb (12, 8)`, ids `[4, 9, 4]` → `x (3, 8)`, 96 numbers, `x[0] == x[2]` True; answer `id 4`. |
| 2.1 | `x = [1e-4, 0.0]`: eps 1e-5 → `[0.0316, 0.0000]`; eps 1e-6 → `[0.0998, 0.0000]`; size-5 row `[3.0, 4.0]` → `[0.8485, 1.1314]`; gain `g` rescales; answer `[0.0998, 0.0000]`. |
| 2.2 | Seat 8,192, pair 8: θ 10,000 → `819.20 rad`, θ 1,000,000 → `259.05 rad`; wavelength 62.8 vs 198.7; answer `259.05 rad`. |
| 2.3 | 7B: 28 Q / 4 KV, group 7, Q7–Q13 share `KV 1`, Q10 → `KV 1`; Tiny: 4 Q / 2 KV, group 2; 7B cache 57,344 B/token; answer `KV 1`. |
| 3.0 | `silu(−1) ≈ −0.269`, `up = 1.5` → product `−0.403`; distractors `0.467` (z = 0.5) and `2.114`; full hidden 176; SwiGLU params 33,792; answer `−0.403`. |
| 3.1 | `x [[1.0, 2.0], [3.0, −1.0], [0.5, 0.5]]`, `bq [0.4, −0.1]`; row 2 `[3.0, −1.0]` → `[3.4, −1.1]`; distractors `[3.0, −1.0]` and `[1.4, 1.9]`; 7B 4,608 biases/layer; answer `[3.4, −1.1]`. |
| 3.2 | 7B per layer `3,584 + 512 + 512 = 4,608`; × 28 = `129,024` (0.0017% of 7,615,616,512); Tiny 64 + 32 + 32 = 128/layer, 256 total; answer keyed `129024`. |
| 3.3 | Tiny block 5 × 64 → 5 × 64, 46,336 params; highlighted lines 13, 14, 20; line 13 `q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16)` is the Q-bias line; answer line 13. |
| 4.0 | Row shape `(2, 5, 64)`; distractors `(2, 5, 176)` (SwiGLU inner width) and `(2, 5, 256)` (vocab head); Tiny layer 46,336; 7B layer 233,057,792 × 28 = 6,525,618,176; answer `(2, 5, 64)`. |
| 4.1 | Context 131,072 seats (`0…131,071`), θ 1,000,000, `dim = 64`; at seat 131,071 pair 0 = `131,071.0 rad`, pair 16 = `131.071 rad`, pair 31 = `0.2018 rad`; all finite; answer `pair 0`. |
| 4.2 | 7B `emb` = `lm_head` = 152,064 × 3,584 = 544,997,376; untied total 7,615,616,512; tied 7,070,619,136 (saves 544,997,376); Tiny tied 109,120, untied 125,504; bf16 15,231,233,024 B = 15.23 GB / 14.19 GiB; answer `544,997,376`. |
| 4.3 | Six candidate odds exact from canonical table; answer `" gate"` (second place, p 0.246083 / display 0.246); no `tinyRun.json` import; never compute a byte count. |
| 5.0 | `−ln(0.20) = 1.609437…` → `1.609`; distractors `−ln(0.80) = 0.223` and `−ln(0.05) = 2.996`; pinned canonical `p 0.448392 → loss 0.802088`, ppl `2.23`; answer `1.609`. |
| 5.1 | Three `dq = [0.5, −0.25]` rows; `dL/dbq = [1.5, −0.75]`; `dL/dWq` shape `(2, 2)`; distractors `[0.5, −0.25]` and `[1.0, −0.5]`; bias gradient ignores `x`; answer `[1.5, −0.75]`. |
| 5.2 | Fresh-ledger step at `w 0.50, grad 0.80, lr 0.10, wd 0.01` → `w′ = 0.3995` (raw `0.39950000125`); distractors `0.4995` (decay only) and `0.3915`; lab recipe 700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999; answer `0.3995`. |
| 5.3 | Toy ticket only: `"the lantern"` bytes with slot 2 = `e`, slot 3 = `␣`; target stubs `e`, `␣`, `l`; answer `␣`; check independent of JSON/playhead. Run values from `tinyRun.json` below. |
| 6.0 | Fixed check: T = 1, top-k 6, top-p 1, Draw mode, first draw u = 0.636962; step 1 `" gate"`, step 2 greedy `" stall"`; cumulative boundaries 0.448392, 0.694475, 0.843732, 0.925646, 0.975329, 1.000000. |
| 6.1 | 7B bf16 4 KV heads: 57,344 B = 56 KiB/token, 448 MiB at 8,192, 7.0 GiB at 131,072; counterfactual 28 KV heads: 392 KiB/token, 3,136 MiB at 8,192, 49.0 GiB at 131,072; stepper stops `[28, 56, 112, 392]` and `[3.5, 7.0, 14.0, 49.0]`; answer `56` and `7.0`. |
| 6.2 | Presets Tiny `(2, 64, 4, 2, 16, 176, 256)` untied; 0.5B/1.5B/3B tied vocab 151,936; 7B–72B untied vocab 152,064; 7B 7,615,616,512 params, 15.23 GB / 14.19 GiB; 72B 72,706,203,648 params, 145,412,407,296 B = 145.41 GB / 135.43 GiB, 9.55× 7B; answer `72B`. |
| 6.3 | 12 word-labelled paper-lantern hotspots across five zones (`Gate sign`, `Lantern row`, `Stall lane`, `Counter`, `Handcart yard`); default active `tokens & embedding`; one reminder card (one live region); static 10-line pre-ticked `You built it` checklist; no check; Tiny 125,504, layer 46,336, blocks 92,672. |

## Voice & copy rules

- Warm, curious, second person, concrete market nouns, zero hype. **No emoji**
  and no Unicode tick/cross glyphs in copy or UI; use drawn SVG stamps or
  words (`stamped`, `caught`, `pass`, `no`). `×` is allowed only as arithmetic.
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
- **No box inside box.** At most ONE container panel per chapter, and only
  when it earns its place (a drawing sheet, a tray, a poster). Prefer open
  paper, margin notes, arrows, underlines, torn slips, tape, stamps, fold-outs.
  The 6.3 fold-out poster is the only full-page poster and has no nested frames.
- Numbers: every value must come from this brief, `src/qwen/data.ts`, a tested
  blueprint snippet, or `tinyRun.json`. Do not invent Qwen 2.5 facts (7B
  warmup counts, dataset mixes, benchmark numbers, alignment details). Remember
  Qwen 2.5 has **QKV biases only**, **RMSNorm with no mean and no beta**,
  **RoPE theta 1,000,000**, **GQA**, **SwiGLU**, and an **untied head** at
  7B/72B (small 0.5B/1.5B/3B tie and use 151,936).
- Checks are never marked wrong: no red X, no "Wrong", no stored failure.
  Misses get a gentle hand-written nudge that explains the intuition; retries
  are free and the correct answer is reachable by retry.
- Never rely on colour alone: pair colour with text, shape, weight or a drawn
  mark. Every control is a real `<button>`, `<input>`, `<select>` or
  keyboard-operable element with a visible focus ring; drag interactions have
  tap/button fallbacks; every check and every hotspot has a ≥ 44px touch
  target. `aria-live="polite"` announces reveals/feedback; use `aria-pressed`,
  `aria-expanded`, `aria-checked`, `aria-valuetext` as appropriate.
- **Responsive:** compose scenes at 608px and simplify at 480, 350 and 280px
  (the shell's content widths). Nothing may overflow sideways — only code
  slips scroll. Checks and primary tap targets are ≥ 44px; secondary controls
  never below 36px.
- `prefers-reduced-motion: reduce` loses no information: every scene has an
  explicit complete static pose, and every interaction still works instantly.

## Shared Python conventions

- **Libraries:** `numpy` + stdlib only (`math`, `json`, `collections`); no
  torch, sklearn, tiktoken or transformers. Stdlib-only is fine for 1.1's
  tokenizer-fact table and 5.3's JSON read.
- **Length:** 4–18 lines of runnable code (3.3 may run ~20–24 lines), idiomatic
  NumPy, shapes stated in a comment or label. Every snippet was actually run
  with `python3` + NumPy 2.5.4 and its exact printed output pasted into the
  blueprint.
- **Names:** tensors `ids, x, g, q, k, v, k_rep, v_rep, scores, attn, out, h,
  gate, up, logits, probs, dq, dbq`; weights `emb, lm_head, wq, bq, wk, bk,
  wv, bv, wo, w_gate, w_up, w_down, g1, g2, g_f`; dims `B, T, C, H, KV, D, F,
  vocab` with `D = C // H`, `KV = n_kv_heads`, `F = hidden`, `H = n_heads`.
  RMSNorm gain is `g` (or `g1, g2, g_f` in full models). QKV biases are
  `bq (H·D,)`, `bk (KV·D,)`, `bv (KV·D,)`; do not name an `bo` or MLP bias.
  Do not rename these between chapters.
- **Shapes:** `ids (B, T)` · `x (B, T, C)` · `q (B, T, H, D)` → transpose
  `(B, H, T, D)` · `k, v (B, T, KV, D)` → `(B, KV, T, D)` · `k_rep, v_rep
  (B, H, T, D)` via `np.repeat(k, H // KV, axis=1)` · `scores, attn
  (B, H, T, T)` · `out (B, H, T, D)` → merge `(B, T, C)` · `gate, up
  (B, T, F)` · `h (B, T, C)` · `logits, probs (B, T, vocab)`.
- **Bias convention:** add `bq`, `bk`, `bv` immediately after the Q/K/V
  matmuls, before reshape/transpose; never add bias to `wo`, `w_gate`, `w_up`,
  `w_down`, norms or `lm_head`.
- **Stable softmax:** subtract the max over the last axis; `-np.inf` for masked
  future cells (never a finite number that could win). RoPE sign convention:
  pair `(x[2i], x[2i+1]) → (a cos − b sin, a sin + b cos)` with `angle = pos *
  base ** (-2i / D)`; use the same helper for q and k. RMSNorm:
  `x / sqrt(mean(x²) + eps) * g`; LayerNorm comparison subtracts the mean first
  and has no beta in Qwen.
- **SiLU:** `silu(z) = z * sigmoid(z)`; derivative
  `sigmoid(z) * (1 + z * (1 - sigmoid(z)))`. Keep the sigmoid in its own
  variable in 4.0/5.1 so `s` is never ambiguous. SwiGLU:
  `(silu(x @ w_gate) * (x @ w_up)) @ w_down`.
- **Determinism:** any random example seeds `np.random.default_rng(0)` in a
  stated order. Printed numbers are rounded with
  `np.set_printoptions(precision=3, suppress=True)` or `np.round`; no output
  depends on locale or machine. The 6.0 fixed uniform stream is hardcoded in
  the UI.
- **Blueprint snippet block:** filename, exact code, exact output block, and
  one or two "point at" labels naming the key line and what it means.

## Tested snippet pack

All 24 chapter snippets were actually run here with Python 3.15.0 + NumPy
2.5.4 and every stdout below matches its blueprint verbatim. Full code and
exact output live in the lesson blueprint; builders copy both exactly (see
`BUILD.md` craft rules), including the 6.1 blueprint's S6.0 label and
`6.0_kv_cache.py` filename.

| Ch | Snippet and filename | Verified output anchors |
| --- | --- | --- |
| 1.0 | S1.0 — Bias lands on every token (`1.0_bias.py`) | `x @ Wq: [[0.625, 0.0], [0.75, -2.0]]`; `plus bias: [[0.725, -0.2], [0.85, -2.2]]`; `shift is same: [[0.1, -0.2], [0.1, -0.2]]`. |
| 1.1 | S1.1 — Toy phrasebook tokenizer (`1.1_tokens.py`) | `the lantern merchant`: 6 pieces `[8, 9, 10, 1, 2, 3]`; `stall 开门`: 7 pieces `[15, 8, 12, 11, 11, 5, 6]`. |
| 1.2 | S1.2 — Qwen shapes with GQA (`1.2_shapes.py`) | `(2, 5, 64) (2, 5, 4, 16) (2, 5, 2, 16) (2, 5, 2, 16)`; `query heads per kv head: 2`; `7B group: 7`. |
| 1.3 | S1.3 — Counting Tiny Qwen (`1.3_count_tiny.py`) | `per layer: 46336 | biases: 256`; `Tiny Qwen: 125504 | Tiny Llama: 125248 | + 256`. |
| 2.0 | S2.0 — Embedding lookup (`2.0_lookup.py`) | `(12, 8) (3, 8) 96`; `True`. |
| 2.1 | S2.1 — RMSNorm and eps (`2.1_rmsnorm.py`) | `eps 1e-05: [0.0316, 0.0]`; `eps 1e-06: [0.0998, 0.0]`; `size 5 row: [0.8485, 1.1314]`. |
| 2.2 | S2.2 — RoPE at θ = 1,000,000 (`2.2_rope.py`) | wavelengths `[62.8, 628.3]` at 10,000 and `[198.7, 6283.2]` at 1,000,000; seat 8,192 pair 8: `819.20 rad` vs `259.05 rad`. |
| 2.3 | S2.3 — Grouped-query attention ×7 (`2.3_gqa7.py`) | `(2, 28, 128) (2, 28, 128) (28, 2, 2) (2, 28, 128)`; `repeat factor: 7 | 7B KV bytes/token: 57344`. |
| 3.0 | S3.0 — SwiGLU feed-forward (`3.0_swiglu.py`) | `(5, 176) (5, 64) params: 33792`; `first row[:3]: [-0.289, 0.452, 0.277]`. |
| 3.1 | S3.1 — Q/K/V bias on every row (`3.1_qkv_bias.py`) | `q0: [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]]`; `q1: [[1.4, 1.9], [3.4, -1.1], [0.9, 0.4]]`; `row shift equal: True`; `7B bias numbers per layer: 4608`. |
| 3.2 | S3.2 — Counting 7B biases (`3.2_bias_count.py`) | `per layer: [3584, 512, 512] = 4608`; `all 28 layers: 129024 | share: 0.0017%`; `total: 7615616512 | tied: 7070619136`. |
| 3.3 | S3.3 — One full Tiny Qwen block (`3.3_block.py`) | `(5, 64) -> (5, 64) | params: 46336`. |
| 4.0 | S4.0 — Two-block stack (`4.0_stack.py`) | `after 2 blocks: (2, 5, 64)`; `tiny layer: 46336 | real layer: 233057792 | real x28: 6525618176`. |
| 4.1 | S4.1 — 131,072 RoPE seats (`4.1_positions.py`) | `pair 0 angle at last seat: 131071.0`; `pair 31 angle at last seat: 0.2018`; `finite: True | seats: 131072`. |
| 4.2 | S4.2 — Counting Qwen2.5-7B untied (`4.2_count_7b.py`) | `emb: 544997376 | head: 544997376 | layer: 233057792`; `total: 7615616512`; `if tied: 7070619136 | saved: 544997376`; `bf16 bytes: 15231233024 = 15.23 GB`. |
| 4.3 | S4.3 — Canonical six odds (`4.3_dry_run.py`) | `['0.448', '0.246', '0.149', '0.082', '0.050', '0.025']`; `top: ' stall' p = 0.448 | loss: 0.802088`. |
| 5.0 | S5.0 — cross-entropy and its gradient (`5.0_credit.py`) | probs `['0.448392', '0.246083', '0.149257', '0.081914', '0.049683', '0.024672']`; `loss: 0.802088 | ppl: 2.23`; grad `['-0.552', '0.246', '0.149', '0.082', '0.050', '0.025']`. |
| 5.1 | S5.1 — bias and weight gradients (`5.1_bias_grad.py`) | `dL/dbq: [1.5, -0.75] | dL/dWq shape: (2, 2)`; `bias grad ignores x: True`; `7B bias params per layer: 4608`. |
| 5.2 | S5.2 — one AdamW step (`5.2_adamw.py`) | `before: [0.5, 0.5] -> after: [0.3995, 0.3995]`; `two different grads, same step: True`. |
| 5.3 | S5.3 — reading tinyRun.json (`5.3_train_curve.py`) | `params: 125504 | steps: 700`; `loss: 5.513595 -> 0.075409`; checkpoints `[(0, 5.513595), (70, 0.592749), (175, 0.112618), (350, 0.093943), (525, 0.082885), (700, 0.075409)]`; `sample: the lantern merchant opened the stall.`; `top: ' stall' p = 0.809585`. |
| 6.0 | S6.0 — Sampling, cumulative bands and top-p truncation (`6.0_sampling.py`) | T=1 probs `['0.448', '0.246', '0.149', '0.082', '0.050', '0.025']`; cumulative `['0.448392', '0.694475', '0.843732', '0.925646', '0.975329', '1.000000']`; draws `['0.636962', '0.269787', '0.040974', '0.016528', '0.813270', '0.912756']`; u 0.636962 → `' gate'`, greedy → `' stall'`; T=0.7 probs `['0.562', '0.239', '0.117', '0.050', '0.024', '0.009']`; top-p 0.90 keeps `[0, 1, 2]`, renorm `['0.613', '0.260', '0.127']`; u 0.636962 top-p pick → `' gate'`. |
| 6.1 | S6.0 — 7B KV cache bill (`6.0_kv_cache.py`) | `per token: 57344 B = 56 KiB`; `at 8,192: 448 MiB`; `at 131,072: 7.0 GiB`; `if full MHA (28 KV heads): 49 GiB at 131,072`. |
| 6.2 | S6.2 — 7B vs 72B bf16 bytes (`6.2_scale72b.py`) | `7B: 15,231,233,024 B = 15.23 GB = 14.19 GiB`; `72B: 145,412,407,296 B = 145.41 GB = 135.43 GiB`; `ratio: 9.55 | bf16 bytes match: True`. |
| 6.3 | S6.3 — Whole-model recap (`6.3_one_page.py`) | `tiny total: 125504 | layer: 46336`; `ids (2, 5) -> x (2, 5, 64) -> q (2, 5, 4, 16) -> logits (2, 5, 256)`; `tiny blocks total: 92672 | 7B total: 7615616512`. |

## Tiny Qwen training run — `src/qwen/lab/tinyRun.json` contract (Lab training recipe and Lab JSON contract)

Written by a separate lab agent (`scripts/tiny_qwen_lab.py` → JSON); the 5.3
builder imports it as `../../lab/tinyRun.json`; no other chapter imports it
(4.3 and 6.3 must not). Exact top-level keys in the current file:

```ts
{
  config: { vocab_size: 256, block_size: 64, d_model: 64, n_layers: 2,
            n_heads: 4, n_kv_heads: 2, hidden_size: 176,
            rope_theta: 1000000, eps: 1e-6, params: 125504,
            // present now, optional extras: steps: 700, peak_lr: 0.003, qkv_bias: true
          },
  corpus: string,                         // night-market verse the lab trained on
  prompt: "the lantern merchant opened the",  // = PROMPT in data.ts
  loss_steps: [step, loss][],             // 73 points, ascending, first step 0, last step 700
  checkpoints: { step: number, loss: number, sample: string }[], // 6, ascending, first 0, last 700
  final_loss: number,                     // 0.075409 = last checkpoint loss
  next_token: {
    candidates: [" stall", " gate", " ledger", " crate", " shutters", " curtain"],
    logits: number[],                     // 6 numbers from the trained Tiny Qwen
    probs: number[]                       // softmax(logits), sum 1.000001 as stored; top " stall"
  }
}
```

Rules: required fields above are `config` (at least the 10 listed knobs),
`corpus`, `prompt`, `loss_steps`, `checkpoints`, `final_loss` and `next_token`.
The current file also has optional `config.steps` (700), `config.peak_lr`
(0.003) and `config.qkv_bias` (true); there is **no** top-level `final_sample`.
Do not depend on optional `config.steps`, `peak_lr` or `qkv_bias` for required
display either — derive the step span from `loss_steps[0][0]` and
`loss_steps[last][0]`. The first checkpoint (step 0) has a gibberish sample;
render `checkpoints[].sample` verbatim and never invent or clean it. The final
checkpoint's sample contains `"the lantern merchant opened the stall."` verbatim.
`next_token.probs` is `softmax(logits)` as stored and sums to 1.000001; never
renormalise JSON probabilities when displaying. No run number may be hardcoded
in the 5.3 component or copied into its blueprint copy: read every displayed
run value from the JSON at build time.

Current verified file values (read them, never hardcode them in UI):
`config.params` 125,504; 73 loss points step 0 → 700; checkpoint losses
5.513595, 0.592749, 0.112618, 0.093943, 0.082885, 0.075409 at steps
0/70/175/350/525/700; `final_loss` 0.075409; `next_token.logits`
`[-0.220945, -3.095492, -3.382941, -2.857634, -4.05358, -3.363618]`; probs
`[0.809585, 0.045694, 0.034279, 0.057965, 0.01753, 0.034948]`; top
`" stall"` at 0.809585. Formatting: `fmt` for integer counts, `.toFixed(2)`
for every loss label, `.toFixed(3)` for next-token probabilities only (never
losses). Color/feedback rules are the same as every chapter. 5.3's toy
batch-ticket check is a separate fixed constant (not from the JSON, playhead
or curve): `"the lantern"` bytes, slot 2 `e`, target slot 3 `␣`, stubs
`e` · `␣` · `l`, answer `␣`. The lab's `next_token` is the real run's
distribution, not the canonical six-candidate table.

## Shared data module contract — `src/qwen/data.ts` (lead owns)

Builders import from `../../data`; do not retype these numbers. The current
file exports exactly: `PROMPT`, `CANONICAL`, `TINY`, `QWEN25_7B`,
`QWEN25_72B`, the type `Qwen25FamilyRow`, `QWEN25_FAMILY`, `KV`, and the six
functions `softmax`, `softmaxAt`, `silu`, `ropeAngle`, `attnScale`, `fmt`.
Exact current keys and values (three known 72B embedding literals are flagged
**BUG** below — do not use those fields in copy; see the lead-action note):

```ts
export const PROMPT = "the lantern merchant opened the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" stall", " gate", " ledger", " crate", " shutters", " curtain"],
  words: ["stall", "gate", "ledger", "crate", "shutters", "curtain"],
  logits: [3.2, 2.6, 2.1, 1.5, 1.0, 0.3], // final logits before softmax
  probs: [0.448, 0.246, 0.149, 0.082, 0.050, 0.025], // 3-dp display; exact via softmaxAt(1)
  target: 0,
  loss: 0.802,
  perplexity: 2.23,
  grad: [-0.552, 0.246, 0.149, 0.082, 0.050, 0.025], // probs - onehot(target)
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, layers: 2, heads: 4, kvHeads: 2, group: 2,
  headDim: 16, hidden: 176, ropeTheta: 1_000_000, eps: 1e-6, attnScale: 0.25,
  params: 125504, emb: 16384, lmHead: 16384, finalNorm: 64,
  layer: 46336, layerAttn: 12416, layerSwiGLU: 33792, layerNorms: 128,
  layersTotal: 92672, attnQ: 4096, attnK: 2048, attnV: 2048, attnO: 4096,
  biasQ: 64, biasK: 32, biasV: 32, biasLayer: 128, biasTotal: 256,
  fp32Bytes: 502016, fp32KiB: 490.25, tiedParams: 109120, untiedExtra: 16384,
} as const;

export const QWEN25_7B = {
  vocab: 152064, block: 131072, dModel: 3584, layers: 28, heads: 28, kvHeads: 4,
  group: 7, headDim: 128, hidden: 18944, ropeTheta: 1_000_000, eps: 1e-6,
  attnScale: 1 / Math.sqrt(128), params: 7615616512,
  emb: 544997376, lmHead: 544997376, finalNorm: 3584,
  layer: 233057792, layerAttn: 29364736, layerSwiGLU: 203685888, layerNorms: 7168,
  layersTotal: 6525618176,
  biasQ: 3584, biasK: 512, biasV: 512, biasLayer: 4608, biasTotal: 129024,
  biasShare: 0.000017,
  tiedParams: 7070619136, untiedExtra: 544997376,
  bf16Bytes: 15231233024, bf16GB: 15.23, bf16GiB: 14.19,
  kvBytesPerToken: 57344, kvKiBPerToken: 56, kvMiB8k: 448,
  kvGiB128k: 7, kvBytesPerTokenMHA: 401408, kvMhaGiB128k: 49,
} as const;

export const QWEN25_72B = {
  vocab: 152064, block: 131072, dModel: 8192, layers: 80, heads: 64, kvHeads: 8,
  group: 8, headDim: 128, hidden: 29568, ropeTheta: 1_000_000, eps: 1e-5,
  attnScale: 1 / Math.sqrt(128), params: 72706203648,
  emb: 1245706752, lmHead: 1245706752, // BUG: current file value; verified correct value is 1245708288 (see note)
  finalNorm: 8192,
  layer: 877684736, layerAttn: 151005184, layerSwiGLU: 726663168, layerNorms: 16384,
  layersTotal: 70214778880,
  biasQ: 8192, biasK: 1024, biasV: 1024, biasLayer: 10240, biasTotal: 819200,
  bf16Bytes: 145412407296, bf16GB: 145.41, bf16GiB: 135.43,
  kvBytesPerToken: 327680, kvKiBPerToken: 320, kvMiB8k: 2560, kvGiB128k: 40,
} as const;

export interface Qwen25FamilyRow {
  name: string; dModel: number; layers: number; heads: number; kvHeads: number;
  group: number; headDim: number; hidden: number; vocab: number; block: number;
  tied: boolean; eps: number; params: number; emb: number;
  layer: number; layerAttn: number; layerSwiGLU: number; biasLayer: number;
  bf16GB: number; bf16GiB: number; kvKiBPerToken: number; kvGiBFullContext: number;
}

// Current rows, in order: "0.5B", "1.5B", "3B", "7B", "14B", "32B", "72B".
// All fields are read from data.ts; QWEN25_FAMILY[6].emb has the same BUG as above.
export const QWEN25_FAMILY: Qwen25FamilyRow[] = [/* 7 rows, read from data.ts */];

export const KV = {
  tinyBytesPerToken: 512, tinyBytes64: 32768, tinyKib64: 32,
  bytesPerToken7B: 57344, kibPerToken7B: 56, bytes8k7B: 469762048,
  mib8k7B: 448, gib128k7B: 7, mhaBytesPerToken7B: 401408, mhaGib128k7B: 49,
  bytesPerToken72B: 327680, kibPerToken72B: 320, mib8k72B: 2560, gib128k72B: 40,
  bytesPerToken14B: 196608, gib128k14B: 24,
  bytesPerToken32B: 262144, gib128k32B: 32,
} as const;

/** Stable softmax over any vector of logits. */
export function softmax(z: readonly number[]): number[];
/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05); candidate order. */
export function softmaxAt(temp: number): number[];
/** SiLU used by SwiGLU: z * sigmoid(z). */
export function silu(z: number): number;
/** RoPE angle in radians for a pair index at a seat, with Qwen's base θ. */
export function ropeAngle(seat: number, pair: number, dim = 64, base = 1_000_000): number;
/** Qwen2.5 attention scale: 1 / sqrt(head_dim). */
export function attnScale(headDim: number): number;
/** Thousands-separated integer string: fmt(7615616512) === "7,615,616,512". */
export function fmt(n: number): string;
```

Verified function behaviour: `softmax` subtracts the max before `exp`;
`softmaxAt` clamps `temp` to ≥ 0.05 and returns full-precision wrapped probs
for `CANONICAL.logits`; `silu(z) = z / (1 + Math.exp(-z))`;
`ropeAngle(seat, pair, dim = 64, base = 1_000_000) = seat * base **
((-2 * pair) / dim)`; `attnScale(headDim) = 1 / Math.sqrt(headDim)`;
`fmt(n) = Math.round(n).toString()` with thousands commas.

**Known defect in the current file (do not edit here; lead action):** the
current literals for `QWEN25_72B.emb`, `QWEN25_72B.lmHead` and
`QWEN25_FAMILY[6].emb` are `1245706752`; the verified correct value is
**`1245708288`** (`152,064 × 8,192`). Do not render those three `emb`/`lmHead`
fields in any chapter (6.2/6.3 already withhold 72B `emb`); all other 72B/family
totals, layers, biases and bf16 values are verified and correct. Lead should
change those three literals to `1245708288` and add a data-module assertion if
desired.

`ropeAngle`'s default `dim = 64` (32 pairs) is an intentional teaching
simplification used by 2.2/4.1 and the 6.2/6.3 formulas; never claim Qwen
2.5-7B has only 32 pairs (7B `headDim` is 128 → 64 pairs). `layer`,
`layerAttn`, `layerSwiGLU`, `layerNorms` are per layer; `layersTotal = layers ×
layer`; `group = heads / kvHeads`. `fmt` is for integer counts (parameters,
bytes, tokens); render losses, probabilities and GB/GiB with `.toFixed(...)`.
`CANONICAL.probs`/`grad` are display-rounded and store 0.05 as a number; use
`softmaxAt(1)` when a sum needs full precision and display `0.050` where the
canonical table says so. Do not import any other symbol from `data.ts` without
asking the lead (`Qwen25FamilyRow` is a type-only import).

## Anti-repetition contract — 24-chapter matrix

Each chapter owns **ONE primary interaction, ONE visual metaphor/prop set, ONE
check format and ONE check answer**. The lesson blueprint
(`design/qwen/lesson-N.md`) is the binding record of the exact prompt, options,
answer, nudges and reveal for its four chapters; this matrix is the design and
build cross-check. Final column = explicit `must NOT look like` against prior
courses and Qwen neighbours.

| Ch | Tab | Primary interaction (unique) | Visual metaphor & props (unique) | Check format → exact answer | Snippet topic (`file`) | Must NOT look like |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | First bid | Toggle brass `bq` weight, select row 0/1 slip, read live plaque | Stationary bamboo handcart, two-row paper slip rack, one lit eave lantern, hanging brass weight, three crate-lid options | Lift three crate lids → `[0.725, −0.200]` | Toy bias adds to every row (`1.0_bias.py`) | GPT-2 switchyard/tracks/levers; Llama 3 accordion strip; BERT two-beam lamp; Mixtral telephone exchange/cords; Qwen 1.2 basket cart; 4.0 moving lane cart; 2.2 swivel-hook lanterns. |
| 1.1 | Tokens | Phrase chips/typed phrase + `Cut` lights one lantern per piece; hook rides rail | Stall eave with 12-lantern string, brass grab-hook on rail, 16 wooden phrasebook tags on twine | Tap three bamboo tally tags → `7` | Toy greedy longest-match tokenizer (`1.1_tokens.py`) | GPT-2 bead-string BPE press; Llama 3 punch-card label maker; BERT composing stick; Gemma SentencePiece cabinet wall/comb; Mixtral clothesline/pegs; Qwen 1.3 stock rail; 6.2 preset lanterns. |
| 1.2 | Shapes | B/T steppers update five shape tags; tap baskets to flip tags | Stationary bamboo cart with five woven baskets, pennant pole with 4Q/2KV bracket, B/T stepper plates, chalk chain | Tap basket's hanging tag → `q` `(2, 5, 4, 16)` | Tiny shapes with GQA (`1.2_shapes.py`) | GPT-2 conveyor; Llama 3 folded sleeves; BERT film strip/light table; Gemma kiln trays; Mixtral clothesline; Qwen 1.0 slip rack/bq; 4.0 moving cart; 6.3 fold-out map. |
| 1.3 | Inventory | Light five bias-free stock lanterns to sum groups; `biases` knife-switch adds 256 | Stall rail with five hanging stock lanterns, chalk tally slate, brass knife-switch on plinth, three small answer lanterns on J-hooks | Tap answer lantern → `Q/K/V biases` | Count every part of Tiny Qwen vs Tiny Llama (`1.3_count_tiny.py`) | GPT-2 exploded blueprint; Llama 3 parts tray; BERT cutaway model; Gemma pegboard/brass part tags; Mixtral weighing scale; Qwen 3.2 abacus; 5.2 hanging ledgers; 1.1 eave string; 6.2 presets. |
| 2.0 | Lanterns | Set three id dials; `Light` pulls rows into a three-slot drop tray; repeated id matches row | Three-rail wooden rack of 12 numbered paper lanterns, brass id dials, woven drop tray, paper readout strip | Tap round lantern-number tag → `id 4` | Embedding lookup by id (`2.0_lookup.py`) | GPT-2 card catalog; Llama 3 ticket rack; Gemma three-drawer cabinet; no arithmetic around lookup; Qwen 1.1 eave string; 1.3 stock rail; 2.3 canopy; 6.2 presets. |
| 2.1 | RMSNorm | Eps lever + gain slider move flame-trim collar, recompute two rows | Swinging hurricane lantern with sliding brass flame-trim collar, knurled gain wheel, frosted readout pane, pegged paper sleeves | Lift pegged paper sleeve → `[0.0998, 0.0000]` | RMSNorm eps sweep, no centring (`2.1_rmsnorm.py`) | GPT-2 LayerNorm wobbly bars/ruler; Llama 3 compressor/VU needle; Gemma glass-cutting lathe; no mean subtraction; no gauge/meter/needle; Qwen 2.2 collar/knob reuse; eps 1e-5 only distractor. |
| 2.2 | RoPE | Seat scrubber + pair dial + base toggle turn Q/K swivel hooks and rosette; live angle/wavelength | Short horizontal bamboo pole, two Q/K swivel-hook lanterns, painted seat marks, pair rosette, preset pegs | Turn rosette dial to detent → `259.05 rad` | RoPE θ = 10,000 vs 1,000,000 (`2.2_rope.py`) | GPT-2 seat tickets; Llama 3 turntables; Gemma prism rail; Mixtral surveyor compass; Qwen 4.1 long 131,072-seat pole/carriage/log scrubber; 2.1 collar. |
| 2.3 | Groups | Toggle Tiny/7B, tap a query lantern to trace its wick cord and group; read shapes/bytes | Four-cord bamboo canopy (two in Tiny), brass bracket per KV group, 28 query lanterns, cord-end brass pull tags | Tap brass cord-end pull tag → `KV 1` | GQA ×7 repeat and attention (`2.3_gqa7.py`) | GPT-2 cards; Llama 3 cutting mat; Gemma lens rings; Mixtral practice amp/paint tins; no full-MHA 28-KV counterfactual (6.1); Qwen 2.0 rack; 1.1 eave; 1.3 stock rail; 6.2 presets; heads numbered 0–27. |
| 3.0 | SwiGLU | Probe hidden-unit `z` slider; SiLU dimmer and readout recompute gate, product, output | Stall eave with twin lantern garlands (`gate`, `up`), brass SiLU dimmer wheel, single product bulb, output-bulb rail | Tap product bulb → `−0.403` | SiLU gate × up through SwiGLU (`3.0_swiglu.py`) | GPT-2 organ pipes/dimmer banks; Llama 3 mixing console/faders; Mixtral expert bench; Gemma twin bellows; Qwen 1.1 blank-lantern eave/grab-hook; no ReLU clipping; no MLP biases; 176 only Tiny. |
| 3.1 | Biases | Select Q/K/V scale or bare O hook; toggle each hanging weight; receipt rows update | Three brass counterweight balance scales + bare O hook, chalk receipt board, three hanging brass answer tags | Tap brass tag on receipt board → `[3.4, −1.1]` | Q/K/V bias shifts every row (`3.1_qkv_bias.py`) | Llama 3 climbing rope; Gemma rolling press; Mixtral expert bench; ropes/presses/shelves; Qwen 1.0 single-weight cart; 3.2 abacus; 5.1 trays; 6.2 nine steelyards; no bias on O/MLP; `bk`/`bv` toy numbers not invented. |
| 3.2 | Tallies | Abacus rods + Tiny/7B preset + brass keypad; key in full 7B bias total | Three-rod bias abacus frame, sign with Tiny/7B preset plates, propped chalk slate, brass keypad with glass display | Key in and `Enter` → `129024` | Count 7B bias numbers (`3.2_bias_count.py`) | Mixtral tally sheet; BERT three-bin sorter; Gemma counters; tally marks, bins, rolling press; Qwen 6.2 model lanterns; 1.3 stock-lantern rail; 5.2 hanging chalk ledgers; 129,024 never called total params. |
| 3.3 | Block | Lantern-cursor code walker: `Step`/`Reset` and clickable code lines update slate | Vertical paper code scroll with wire bracket and paper-lantern cursor, brass tag candidates, shape slate | Tap highlighted line in code scroll → line 13, Q-bias line | One full Tiny Qwen `block()` (`3.3_block.py`) | GPT-2 bug-toggle annotated walker; Llama 3 execution microscope; Gemma cranked grinding-lathe walker; no planted bugs/wrong lines; no `<select>` quiz; Qwen 1.1 grab-hook; 2.2 swivel-hook pole. |
| 4.0 | Stack | `Step`/`Run` move cart past two stall flaps; tap stall fronts to open edit notes | Lane with entrance/exit posts, two cloth-awning stalls, pen-blue residual rope with side loops and `+` knots, moving handcart | Tap loose paper shape tag → `(2, 5, 64)` | Two residual blocks, layer params (`4.0_stack.py`) | GPT-2 bypass conveyor; Llama 3 plugboard; Gemma annealing-lehr tunnel; Mixtral switch house; tower/glass/pipes/belts; Qwen 1.0 stationary test cart; 4.2 gate arches; 6.3 fold-out map. |
| 4.1 | Positions | Log seat scrubber, knot lantern buttons, pair dial and base toggle update carriage, gauge, finite lamp | Very long bamboo pole to pencil horizon with four marker-lantern knots, brass seat carriage, brass angle-window gauge | Tap brass pair plate → `pair 0` | 131,072-seat RoPE finiteness (`4.1_positions.py`) | Qwen 2.2 short swivel-hook Q/K pole; GPT-2 seat tickets; Llama 3 turntables; Gemma prism rail; Mixtral compass; no 131,072st seat; no fake overflow lamp; prompt asks largest angle. |
| 4.2 | Head | Tie/untie signboards with hemp rope; vocab/d sliders and Tiny/7B presets recompute counts | Two bamboo gate arches with cloth `embedding` / `lm_head` signboards, taut/slack hemp tie-rope + brass toggle, tariff slip | Tap paper count tag → `544,997,376` | Untied 7B exit head + bf16 (`4.2_count_7b.py`) | Llama 3 filing cabinets; GPT-2 drawer tower; Gemma circular exit door; lighthouse/card catalog/Qwen 2.0 rack; no cabinets/shelves/glass; Qwen 4.0 residual lane rope; fixed check is 7B untied. |
| 4.3 | Dry run | `Step`/`Back` through six stages or jump via counter token lanterns; checkout slip stamps shapes; odds light at stage 6 | Wooden stall counter, six token lanterns on hooks, brass step lever, six rack odds lanterns behind counter | Tap second-place odds lantern → `" gate"` | Canonical six odds and loss (`4.3_dry_run.py`) | GPT-2 control-room track; Llama 3 theatre cue strip; Gemma optical bench; Mixtral staircase/curtain; Qwen 6.0 sky-lantern bands/seeded draws; 5.3 bulb wire; no `tinyRun.json`; no computed byte count. |
| 5.0 | Loss | Drag probability slider; string length and price/ppl update; pinned slip holds canonical bid | Hanging paper price tag on taut string under beam, brass-pinned canonical slip, bulldog-clipped conversion strip, three paper tear-off tags | Tap tear-off tag on twine → `1.609` | Cross-entropy, perplexity, logit gradient (`5.0_credit.py`) | GPT-2 surprise-o-meter/brass weight/probability bars/rolling receipt; Llama 3 odometer/needle/gauge; Gemma glass pane; no dial/meter/needle; Qwen 3.1 brass tags; 5.1 return string; 5.2 ledgers. |
| 5.1 | Backprop | Token stepper adds rows to Q trays; live Q bias/weight trays; K/V lids chalk formulas | Dusk alley return string of red paper blame lanterns to three stall boards, two shallow trays per stall, tray-lid check | Lift tray lid on cobbles → `[1.5, −0.75]` | Bias grad `dq.sum` + weight grad (`5.1_bias_grad.py`) | GPT-2 reverse returns conveyor/receipts; Llama 3 valve wall/handwheels/dials; Gemma hinged tabs; pipes/hoses/plugboards; Qwen 5.0 price-tag string; 5.3 bulb wire; 3.1 brass scales; 3.2 abacus rods; bias grad ignores `x`. |
| 5.2 | AdamW | Four sliders set `w`/`grad`/`lr`/`wd`; `Step once` writes `m`/`v` ledgers and result; static recipe card | Two hanging dark slate ledgers `m`/`v` on chains, clipped paper recipe card, counter slate, three chalk tablets on pencil rail | Tap chalk value tablet → `0.3995` | One AdamW step + lab recipe (`5.2_adamw.py`) | GPT-2 hiker/memo pads/valley plot/alarm clock; Llama 3 kiln/pyrometer/firing curve; Gemma flyball governor; strip chart/curve; Qwen 3.2 abacus rods; 5.0 price-tag string; 5.3 bulb wire; lab 700-step recipe never called 7B's. |
| 5.3 | Playback | Scrub/Play 73-bulb loss wire; checkpoint sample slips fill; final next-token plaque opens; fixed toy ticket check | Sagging festival-bulb wire, pegged checkpoint sample slips, brass playhead clip, wooden next-token plaque, toy paper ticket strip | Tap fixed toy target stub → `␣` (not from JSON/playhead) | Read real run from `tinyRun.json` (`5.3_train_curve.py`) | GPT-2 tape recorder/reels/paper tape; Llama 3 barograph/pen arm/needle; Gemma etched panes/drying rack; Qwen 5.0 price-tag string; 5.1 red blame-lantern string; 5.2 hanging ledgers; no hardcoded run values. |
| 6.0 | Sampling | Temperature slider, top-k stepper, top-p slider, Pick mode toggle and Next draw move bands and truncation gate | Six sky lanterns at staggered heights with horizontal probability streamers, brass truncation gate, wind vane, cumulative rail | Ordered two-tap on six sky-lantern buttons → step 1 `" gate"`, then step 2 `" stall"` | Sampling, top-p truncation, cumulative bands (`6.0_sampling.py`) | GPT-2 raffle drum/stubs; Llama 3 marbles/jars/funnel; Gemma prisms/spectroscope; Qwen 4.3 counter odds lanterns with vertical bars; no `Math.random()`; check fixed at T=1/top-k 6/top-p 1/Draw mode/first draw u=0.636962. |
| 6.1 | KV cache | Context slider/preset chips + KV-heads stepper recompute cart fill, tally counter and cache totals | Two loaded bamboo handcarts `K`/`V` with 28 flat crates + four tied bundles each, yellow context tape, brass tally counter, two flip-counter steppers | Auto-pass two flip-counter steppers → `56` KiB/token and `7.0` GiB | 7B KV cache GQA vs MHA (`6.0_kv_cache.py`) | GPT-2 hold shelf/pallet rack; Llama 3 shelving/boxes; Gemma mullioned window/panes/jars; crates like 5.0/5.1; never say cache stores scores/softmax; 392 KiB / 49 GiB only 28-head counterfactual. |
| 6.2 | Scale | Nine dials sliders/toggles + eight preset lanterns snap model specs; live params/bf16/KV; separate price check lanterns | Stall-side beam with nine brass steelyard scales, eight preset model lanterns, propped chalk spec board, three check price lanterns on a twig | Tap price-check lantern → `72B` | 7B vs 72B bf16 bytes/GB/GiB/ratio (`6.2_scale72b.py`) | GPT-2/Llama 3/BERT/Gemma 6.2 radio dials/knobs/drafting table/type-case/recipe plaques; steelyards are not rotary dials; preset lanterns never answer check; Qwen 1.1 eave, 1.3 stock rail, 2.0 rack, 2.3 canopy, 4.3 counter; Tiny untied. |
| 6.3 | One page | Tap any of 12 word-labelled paper-lantern hotspots to swap one reminder card; static pre-ticked checklist | Three-panel fold-out night-market lane plan (gate → lantern row → stall lane → counter → handcart yard), 12 word-labelled lantern buttons with drawn hotspot rings over the map, one reminder card, one checklist slip | No check; 12 word-labelled hotspots (`tokens & embedding`, `norm & RoPE`, `GQA`, `Q/K/V biases`, `SwiGLU`, `residual`, `untied head`, `loss`, `AdamW`, `sampling`, `KV cache`, `scale`) across five zones, default `tokens & embedding`; one reminder card is the single live region; static 10-line pre-ticked `You built it` checklist | Whole-model recap; Tiny 125,504 + shapes (`6.3_one_page.py`) | Prior 6.3 numbered rings, banded poster, board-game track, lighthouse, mirrored door, signal box, glassworks cutaway (GPT-2, Llama 3, BERT, Mixtral, Gemma); 12 word-labelled hotspots, never numbered rings; not Qwen 4.3's counter trace or checkout slip; no repeat of 1.1/1.3/2.0/6.2 lantern strings or racks; no quiz/fold control; no `tinyRun.json`. |

**World:** a lantern-lit night market at dusk. Recurring motifs may return as
labels, but every chapter gets its own composition, primary interaction and
check chrome. Never reuse a GPT-2, Llama 3, BERT, Mixtral or Gemma scene/prop,
and do not set any Qwen scene in a library, harbor, railway station, furnace
works or hotel. Qwen's signature physics: learned biases on Q, K, V only; GQA
group 7 on 7B (4 Q / 2 KV on Tiny); RoPE θ 1,000,000; RMSNorm without centring;
SwiGLU without biases; untied lm_head at 7B/72B. Qwen 1.2's stationary basket
cart is distinct from Mixtral's wicker-basket stall table; never reuse that
table.

**Forbidden prior-course props — never reuse:** GPT-2's switchyard, bead-string
press, luggage conveyor, exploded blueprint, card catalog, seat tickets, wobbly
LayerNorm bars, rolling receipt, folding screen, reading lamps, bug-toggle
walker, organ-pipe GELU, bypass conveyor, drawer-tower head, control-room dry
run, surprise-o-meter, reverse conveyor, hiker memo pads, tape recorder, raffle
drum, hold shelf, radio bench, fold-out poster. Llama 3's accordion oracle,
label punch, folded sleeves, turntables, climbing rope, tailor's cutting mat,
louvre shutter, radio patch bay, microscope walker, mixing console, hose
plugboard, filing-cabinet head, cue strip, odometer, hydraulic valve wall,
kiln chart, barograph, funnel sampler, pallet-rack cache, drafting table,
lighthouse poster. BERT's two-beam lamp, composing stick, film strip, cutaway
model, ink-pad stamps, bookbinder press, postal sorter, blackout blinds,
round-table thread board, pattern-card grid, lens tray, split-flap board,
pastry cutters, watermill, reception desks, letterpress proof, ticket punch,
cloakroom hooks, percolator chart, exercise book, two-chute bench, open
two-page book, type-case wall, mirrored double-door manual poster. Mixtral's
telephone exchange, ticket roll, clothesline sheets, kitchen-scale bundles,
rubber stamps, practice amp, surveyor compass, paint tins, flour mill, auction
board, honey jars, sorting bench, wicker-basket stall table, canteen benches,
switch house, back staircase, return ledger, tug-of-war S-curve, rain gauges,
arrival board, cable spools, supermarket checkouts, tally sheet, signal-box
poster. Gemma's named props are forbidden too wherever a blueprint Avoid line
cites them: velvet mat/glass lens discs, SentencePiece cabinet wall/comb,
kiln/light-table trays, pegboard/brass part tags, three-drawer cabinet,
glass-cutting lathe, prism rail, brass lens rings, twin bellows, rolling press,
counters, hand-cranked grinding-lathe walker, annealing-lehr tunnel, circular
exit door, flyball governor, optical bench, etched panes/drying rack, and
glassworks cutaway. Each row's `must NOT look like` cell is binding.

**Check-format rules:** checks live in the flow of the page (a lid, tag, dial,
bulb, pad, strip, ticket, stepper or code line), never a bordered QuizCard
clone. Correct: mint drawn tick/stamp + a one-sentence body-font explanation.
Miss: gentle hand-face nudge, no red X, no "Wrong", retries free, all options
stay enabled. Every option is a real button ≥ 44px tall, keyboard reachable,
announced by a single `aria-live="polite"` region (don't double-announce).
6.3 has no check: **12 word-labelled paper-lantern hotspots** across five
zones (`Gate sign`, `Lantern row`, `Stall lane`, `Counter`, `Handcart yard`),
one reminder card (the single live region, default `tokens & embedding`) and a
static 10-line pre-ticked `You built it` checklist; never numbered rings.
**Poster exception:** 6.3 alone is a full-page fold-out poster — a three-panel
night-market lane plan with fresh art/layout and the 12 hotspot texts above;
it still obeys the one-container-panel rule, uses no numbered rings and
borrows no prior-course poster art, layout or hotspot set.

## Blueprint format (exact headings, one file per lesson)

Write `design/qwen/lesson-N.md`:

```
# Lesson N — <lesson title>  (tab: "<lesson tab>")

**Promise:** <exact lesson promise from the metadata table>
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this lesson, and how it differs from all previous courses and its neighbours.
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
- **Avoid:** traps specific to this chapter (repetition with prior courses or earlier chapters, clutter, wrong intuitions, invented facts).
- **Implementation hints:** React state, shared kit pieces, data imports, responsive/container-query notes, local helpers.
```

The six current lesson blueprints were authored in parallel and use this
equivalent heading set (same content, binding): lesson header
`# Lesson N — <lesson title>  (tab: "<lesson tab>")` with `**Promise:**` and
`**The four beats:**`; chapter heading `## N.M — <tab> · "<chapter title>"`;
then `**Intro (one line, shown under the title):**`, `**Snippet:**`, the code
block, `**Snippet output (exact):**`, `**Prose (≤ 110 words):**`,
`**Primary interaction:**`, `**Visual composition:**`, `**Check:**`,
`**Numbers:**`, `**Hand-drawn details:**`, `**Avoid:**` and
`**Implementation hints:**`. Lesson 1's chapters also carry
`**Labels on screen:**`, `**Default state / reset:**` and
`**Reduced-motion static pose:**`; lesson 6 adds a hand-face line after Prose.

No "TBD" copy anywhere. The only external references allowed are the
`tinyRun.json` fields in 5.3: name the field and the formatting rule, and never
print a placeholder value — the UI reads the file at build time. 5.3's blueprint
is verified against the real JSON.

## Deliverable checklist for each writer

- File exists at `design/qwen/lesson-N.md` with the exact headings above; lesson
  title/tab/promise and all four chapter tabs/titles/intros match the metadata
  tables character-for-character; no TBD copy.
- All four chapters match their matrix row and avoid all forbidden prior-course
  and cross-chapter repetitions; no box-inside-box; no emoji or tick/cross
  glyphs; prose ≤ 110 words with count stated.
- Every check has an exact prompt, every option's nudge, the correct reveal,
  keyboard/tap notes, and keeps retries open with no red X / "Wrong".
- Every `python3` snippet was actually run (NumPy 2.5.4) and its exact output
  is pasted; every number traces to the brief, `data.ts`, the snippet, or
  `tinyRun.json`; shapes, bias names and weight names follow the shared
  conventions. Qwen's QKV-only biases, RoPE theta 1,000,000, untied 7B/72B
  head, and RMSNorm no-centring are never contradicted.
- Stay in your assigned lesson; do not write other lessons' files or edit
  anything under `src/` or outside `design/qwen/`.
