# Building LLM · Course 04 — Re-building Mixtral from scratch

This brief is the shared source of truth for the six lesson writers. Read
`../../design.md` first for the visual system and the Field Notes voice. Course
04 lives in the same notebook universe as the GPT-2 course, but it is its own
course: new learner promise, new metaphors, new code, new data.

## The series & learner

**Building LLM** — replicate popular models from scratch, one NumPy array at a
time. Course 04: **Re-building Mixtral from scratch** (Mixtral 8x7B, sparse
mixture-of-experts). Python + NumPy only, no ML/algorithm libraries. The learner
is a curious adult who can read simple Python and remembers almost no linear
algebra; every formula arrives through a picture, then a short runnable NumPy
snippet. They leave able to explain and rebuild the Mixtral forward pass
(routing, top-2 gating, SwiGLU experts, shared GQA/RMSNorm/RoPE layers), the
selective backward pass, the load-balancing aux loss, and the serving maths.

Course promise (one line): **Eight experts, pick two — 46.7 billion parameters
installed, 12.9 billion awake, built one NumPy array at a time.**

Structure: 6 lessons × 4 chapters = 24 short chapters. Every chapter has one
big visual/interaction, one "check yourself" beat, and one compact Python
snippet. A lesson is a short story in four beats: hook → mechanism → nuance →
build/use it. Do not assume the learner remembers GPT-2; refresh concepts from
scratch in Mixtral's own terms.

## Tiny Mixtral + Mixtral 8x7B canon (verified; use everywhere)

| knob | Tiny Mixtral (lab + lesson numbers) | Mixtral 8x7B (real) |
| --- | --- | --- |
| vocab | 256 raw bytes in lab; chapters 1.1+ teach the real 32,000 SentencePiece vocab | 32,000 |
| context (block / max pos) | 64 | 32,768 |
| d_model | 64 | 4,096 |
| query heads | 4 | 32 |
| KV heads | 2 | 8 |
| query heads per KV head | 2 | 4 |
| head_dim | 16 | 128 |
| layers | 2 | 32 |
| experts per layer | 8 | 8 |
| top-k | 2 | 2 |
| expert hidden | 64 | 14,336 |
| expert activation | SwiGLU: `silu(x Wg) * (x Wu) @ Wd` | SwiGLU (SiLU gate); `hidden_act: silu` |
| attention / position | causal GQA, RoPE theta 1,000,000, no bias | causal GQA, RoPE theta 1,000,000, no bias |
| norm | RMSNorm eps 1e-5 | RMSNorm eps 1e-5 |
| head | untied lm_head, no biases | untied (`tie_word_embeddings: false`), no biases |
| router aux loss | not used in lab | HF option (`output_router_logits`); released config `router_aux_loss_coef: 0.02`, HF class default `0.001`; paper does not say whether Mixtral used one |
| parameters | 255,296 total; 107,840 active (42.2%, 2.37×) | 46,702,792,704 total; 12,879,925,248 active (27.6%, 3.63×) |
| bf16 weights | — | 93.4 GB (93,405,585,408 B = 86.99 GiB) |
| KV cache | — | 128 KiB/token (131,072 B); 4.0 GiB at 32k context (4,294,967,296 B = 4.295 GB) |
| total memory at 32k (bf16 weights + bf16 KV) | — | **97.7 GB (91.0 GiB)** = 93.406 GB + 4.295 GB |

**Arithmetic (all checked with `python3` + NumPy).** Tiny per layer: attention
Q 4,096 + K 2,048 + V 2,048 + O 4,096 = 12,288; router `64×8 = 512`; 2 norms
`2×64 = 128`; 8 experts × `3×64×64 = 12,288` = 98,304 → shared 12,928, layer
111,232. Total: emb 256×64 = 16,384 + untied head 16,384 + final norm 64 + 2 ×
111,232 = **255,296**. Active: 16,384 + 16,384 + 64 + 2 × (12,928 + 2×12,288 =
37,504) = **107,840** (42.2% of total; 2.37×). Real per layer: Q 16,777,216 +
K 4,194,304 + V 4,194,304 + O 16,777,216 = attention 41,943,040; router
`4096×8 = 32,768`; 2 norms 8,192 → shared **41,984,000**. One expert
`3×4096×14336 = 176,160,768`; 8 experts = 1,409,286,144; layer 1,451,270,144;
32 layers = 46,440,644,608; emb 131,072,000 + untied head 131,072,000 + final
norm 4,096 → **46,702,792,704**. Active per layer = 41,984,000 + 2 × 176,160,768
= 394,305,536; total active **12,879,925,248** (27.6%; 3.63×). Experts hold
**45,097,156,608 = 96.6%** of all weights; non-expert weights = 1,605,636,096.
"8x7B" is a name, not 8 × 7B = 56B; the paper's abstract rounds to 47B total /
13B active. k=1 active = 7,242,780,672; k=3 active = 18,517,069,824 (extra
5,637,144,576 = 5.64B); k=4 active = 24,154,214,400; total unchanged for any k.
Quantization illustration (ignoring scales/activations): int8 weights 46.7 GB,
int4 23.4 GB (23.35); if KV is quantized too, 64 KiB / 32 KiB per token → 2.0 /
1.0 GiB at 32k, totals ≈ 48.9 GB / 24.4 GB.

**Tokenizer note.** Chapter 1.1 teaches Mixtral's real 32,000-piece SentencePiece
vocabulary (`LlamaTokenizer`; `<unk>` id 0, `<s>` id 1, `</s>` id 2;
`add_bos_token: true`, `add_eos_token: false` — a prompt starts with `<s>`,
and `</s>` is the end-of-sequence stop token). The toy encoder in S1.1 wraps
both ends (`<s> … </s>`) so both boundary ids are visible; do not tell learners
the real tokenizer auto-appends `</s>` to every prompt. The Tiny Mixtral lab
trains on raw bytes (vocab 256) so training finishes on a laptop; say this once,
without apology. The toy tokenizer table in S1.1 is illustrative (ids 0–23) and
must be labelled as a toy, never as real Mixtral token ids.

**Provenance.** HF `mistralai/Mixtral-8x7B-v0.1/config.json`: hidden_size 4096,
intermediate_size 14336, num_hidden_layers 32, num_attention_heads 32,
num_key_value_heads 8, vocab_size 32000, max_position_embeddings 32768,
num_local_experts 8, num_experts_per_tok 2, rope_theta 1000000.0,
rms_norm_eps 1e-5, tie_word_embeddings false, hidden_act silu, bos 1, eos 2,
router_aux_loss_coef 0.02, sliding_window null. HF `tokenizer_config.json`:
LlamaTokenizer, add_bos_token true, add_eos_token false, `<unk>` 0, `<s>` 1,
`</s>` 2. Paper (arXiv 2401.04088v1): Table 1 matches
those dims; same architecture as Mistral 7B with each layer's FFN replaced by 8
SwiGLU experts; attention, embeddings, norms shared; `G(x) = Softmax(TopK(x·Wg))`
and `y = Σ Softmax(Top2(x·Wg))_i · SwiGLU_i(x)`, K=2; says experts can differ at
each timestep, mentions routing overhead, faster inference at low batch sizes
and higher throughput at large batch sizes; §5 routing analysis finds no obvious
topic/domain specialization (ArXiv, PubMed, PhilPapers distributions similar;
only DM Mathematics marginally different) — the router tracks syntax/token
identity/position more than domain, and consecutive tokens often pick the same
expert (layer 15: first-choice repeat 23.6–28.4% vs 12.5% random; first-or-second
61.6–67.0% vs ~46% random; layer 0 near random; layer 31 19.7–26.3%). The paper
is a model report; it does not detail training data/compute or whether an aux
load-balancing loss was used. HF docs: `MixtralConfig` default
`router_aux_loss_coef: 0.001`, `output_router_logits` enables auxiliary load
balancing (and router z-loss); released config lists 0.02. Phrase 4.1/5.2 copy
carefully: "HF Transformers exposes an optional aux loss; the paper doesn't say
whether Mixtral used one." All arithmetic, distributions and 24 snippets below
were run with `python3` + NumPy before this brief was written.

### Canonical router vector (chapters 1.0, 1.2, 3.1, 3.2, 3.3, 4.3, 5.0, 5.1, 6.3)

One token's scores for the 8 experts: `logits = [2.1, 0.4, 1.6, -0.3, 0.9, 1.2,
-0.8, 0.1]`. Top-2 = experts **`[0, 2]`** (scores 2.1 and 1.6). Gates = softmax
over **only those two** logits: `[0.622459, 0.377541]`, displayed **0.622 /
0.378** (4 dp: 0.6225 / 0.3775). For contrast only (never as Mixtral's gate):
full 8-way softmax = `[0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049]`;
taking experts 0 and 2 from that gives `[0.360, 0.218]`, sum **0.578** (not 1).
S3.1's check uses softmax over `[2.0, 1.0]` = **0.731** (forgetting the other
logit gives 0.881; a tie gives 0.500). Use this exact vector wherever routing
weights are shown by hand.

### Canonical next-token distribution (chapters 4.3, 5.0, 5.1, 6.3)

Prompt `"the train pulled into the"`; candidates and logits:

```
tokens:       [" station", " harbor", " tunnel", " siding", " bridge", " clouds"]
logits:       [ 3.1,       2.5,      2.0,      1.5,      1.0,      0.2     ]
probs (T=1):  [ 0.442,     0.243,    0.147,    0.089,    0.054,    0.024   ]
```

Full-precision probs: `[0.44227066, 0.24272328, 0.14721911, 0.08929291,
0.05415889, 0.02433516]`; the 3-dp display sums to 0.999 because of rounding (use
`softmaxAt(1)` when exact sums matter). Target `" station"` (index 0). Cross-entropy
loss = **0.816** (0.815833); perplexity **2.26** (2.26106). CE gradient
`p − onehot(0)` = **`[-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]`**. Use this
exact table wherever next-token odds or loss are shown by hand. Lesson 5.3's
training playback uses the real Tiny Mixtral lab run instead (see lab JSON).

**Memory units rule (6.0, 6.2).** Weights and totals are quoted in decimal GB
(1e9) and binary GiB (1024³) is labelled explicitly. Do not add a decimal GB
figure to a GiB figure: weights bf16 = 93.406 GB (86.99 GiB); KV at 32k = 4.295
GB = 4.0 GiB; total = **97.7 GB = 91.0 GiB** (not "~97.4 GB"). KV per token =
2 × 32 layers × 8 KV heads × 128 dims × 2 bytes = 131,072 B = 128 KiB (4,096 B
per layer per token).

## Voice, copy & accessibility rules

- Warm, curious, second person, concrete nouns, zero hype, no emoji. Short
  sentences; explain the why before the how. Vary rhetorical moves (no "Guess
  first" on every page; mix statements, questions, small dares).
- **Prose budget: ≤ 110 words per chapter** (excluding code, labels, diagram
  text, feedback strings); most chapters 60–95 words. Write exact copy in the
  lesson blueprint, never summaries. No "TBD" anywhere: 5.3 uses exact copy
  templates with runtime fields filled from `tinyRun.json`.
- Metadata (tabs, titles, intros, promises) must match the tables below
  character-for-character; no metadata drift between lesson files, components
  and the catalogue.
- **Markdown vs UI copy.** Backticks in this brief and in lesson blueprints are
  Markdown for code spans: render the inner text in `Py`/monospace or plain
  type and never show backtick glyphs in the UI. Quoted prompts/questions give
  the exact words; style any code spans inside them. Candidate tokens that
  begin with a space (` station`) keep that leading space in `CANONICAL.tokens`;
  display them inside quotes (" station") or with a visible space mark so the
  space is not lost.
- Handwriting (Patrick Hand) only for short labels of ≤ ~10 words; never write
  sentences or paragraphs in it. Titles use Caveat. Exact feedback copy in the
  blueprint; gentle, specific, never a red X and never the word "Wrong".
- Avoid "box inside box". Open paper, margin notes, arrows, underlines, tags,
  tape, fold-outs; at most ONE container panel per chapter and only when it earns
  its place. A check is not a bordered quiz card: it lives in the page flow
  (margin prompt, flap, inline pick, tab, on-diagram tap, caption).
- Never rely on colour alone: pair colour with text/number/icon/weight. Every
  control is keyboard operable and has a tap alternative (no drag-only or
  hover-only). Use `aria-live="polite"` for dynamic feedback/readouts and
  `aria-pressed`/`aria-current` where relevant.
- **Responsive widths:** content is 280px at 320 viewport, 350px at 390px,
  480px at 640px, 608px at ≥768px. Design for 608px; simplify gracefully at
  350/280 (stack columns, reflow diagrams, wrap chips). Never overflow the
  page horizontally; only code blocks may scroll (`overflow-x:auto`). Touch
  targets ≥ 36px (aim 40–44px at 608px), ≥ 8px apart; enlarge range thumbs.
- **Reduced motion:** define the static base pose outside media queries; put
  every CSS animation/transition inside `@media (prefers-reduced-motion:
  no-preference)`. JS timers/auto-play must check `usePrefersReducedMotion`
  and never auto-play under reduced motion. State the static pose per chapter;
  it must lose no information and keep every control usable. Subtle entrances
  ≤ 400ms, no parallax, no scroll-jacking.
- Canvas/SVG diagrams need text equivalents or visible numeric labels; charts
  expose counts, not just bar height; interactive SVG pins are real `<button>`s
  (or overlay buttons) with labels. Use keys on lists; no console errors.

## Exact metadata (checked: 24 unique tabs/titles, all chapter tabs ≤ 11 chars, all intros ≤ 115 chars)

### Lessons

| # | lesson tab | lesson title | lesson promise |
| --- | --- | --- | --- |
| 1 | Two experts | Eight benches, two picked | A token picks 2 of 8 expert benches in every layer, while attention, norms, and embeddings stay shared. |
| 2 | Shared road | One road, every token | Before any routing, every token boards the same road: embedding lookup, RMSNorm, RoPE, and grouped attention. |
| 3 | The router | Pick two, weigh them | Each expert is a SwiGLU block; a tiny router scores all 8, keeps the top 2, softmaxes them, and blends their edits. |
| 4 | Load & stack | Dispatch, balance, stack | Batch tokens into expert queues, keep the load balanced, stack a full layer, and dry-run six tokens. |
| 5 | Training mix | Training the mixture | Cross-entropy blame reaches only the chosen experts and their gates; AdamW steps every weight while load is watched. |
| 6 | Serve the mix | Serve the mixture | Cache only shared attention, batch to fill expert stacks, scale up to real 8x7B numbers, and fold it all onto one page. |

### Chapters

| # | chapter tab | chapter title | one-line intro (≤ 115 chars) |
| --- | --- | --- | --- |
| 1.0 | Switchboard | One token, two experts. | Mixtral keeps the same next-token job but swaps each feed-forward block for eight experts and a tiny switchboard. |
| 1.1 | Tokens | 32,000 pieces on a ticket roll. | Mixtral uses a 32,000-piece SentencePiece vocabulary, with `<s>` at the start and `</s>` at the end. |
| 1.2 | Shapes | One vector, fanned into two experts. | A token's row leaves the router as two branches of shape (T, 64) and rejoins as one. |
| 1.3 | Blueprint | Tiny Mixtral, 255,296 numbers. | Here is Tiny Mixtral on the bench: 255,296 numbers in all, but only 107,840 wake up for any one token. |
| 2.0 | Tickets | Every token boards with a vector. | Before any routing, every token id pulls its row from the shared embedding table and joins the residual stream. |
| 2.1 | RMSNorm | Same clean ruler before each stop. | Every sublayer starts with RMSNorm: divide by the row's RMS, keep the direction, multiply by a learned gain. |
| 2.2 | RoPE | Rotate by seat number. | Position is not added here. Query and key rows are rotated by an angle proportional to the token's seat. |
| 2.3 | GQA | Eight key-value heads, thirty-two queries. | Mixtral shares each key/value head across four query heads, so the KV side of attention stays small. |
| 3.0 | Expert | One SwiGLU bench, eight copies. | Each expert is a full SwiGLU feed-forward block: gate, up, down. Mixtral builds eight separate ones in every layer. |
| 3.1 | Router | Eight scores, two winners. | A tiny learned matrix scores every expert for each token. Keep the top two scores, then softmax only those two. |
| 3.2 | Blend | Two answers, weighted and added. | Two weights set the mix. Each chosen expert returns a 64-number edit; blend both and add the result to the stream. |
| 3.3 | In NumPy | Top-2 routing, line by line. | A whole sparse layer in one short function: score, choose two, blend, and return both output and router logits. |
| 4.0 | Dispatch | Many tokens, eight queues. | In a batch, tokens route on their own. Systems group them by expert, run one stack, then scatter results back. |
| 4.1 | Balance | Avoid the crowded bench. | If tokens crowd one expert, other benches starve. A balancing loss helps; the paper doesn't say Mixtral used one. |
| 4.2 | Stack | Attention, then the switchboard — twice. | A layer is shared GQA attention, then a routed expert block, each with RMSNorm and a residual add. Stack 2 or 32. |
| 4.3 | Dry Run | A prompt takes the back stairs. | Follow six tokens through Tiny Mixtral: two experts per token per layer, ending in the canonical next-token odds. |
| 5.0 | Credit | Blame only visits the chosen. | Cross-entropy still measures surprise, but blame is selective: only the two chosen experts and their gates get it. |
| 5.1 | Gate grad | Nudge the router's taste. | Gates are softmax over the top two logits. Blame nudges a gate down; unchosen logits get zero gradient. |
| 5.2 | Training | Optimizer plus a load gauge. | AdamW updates every weight — experts, router, shared layers — while a load histogram catches a starved bench. |
| 5.3 | Train | Press play on Tiny Mixtral. | A real Tiny Mixtral run: loss drops, samples become a station sentence, and every expert keeps getting work. |
| 6.0 | KV cache | Only the shared part gets cached. | Experts never get their own KV cache. Shared attention costs 128 KiB per token across all 32 layers. |
| 6.1 | Batching | Why a crowd makes sparse cheaper. | One token wakes 2 experts per layer, but a GPU hates tiny chores. In a batch, the busiest queue sets the pace. |
| 6.2 | Scale | Dial up the real Mixtral. | Eight experts, pick two, 32 layers, 4096 wide, 32,000 pieces. Total climbs to 46.7B while active stays at 12.9B. |
| 6.3 | One page | Mixtral, on one page. | Fold it out. The whole switchboard, from token ticket to next-station odds, with real 8x7B numbers in the margin. |

Map notes (corrections to the first draft): **2.1** LayerNorm for `[3, 4]` with
gamma 1, eps 1e-5 and population variance is `[-1.00, 1.00]` (sample variance
would wrongly give `[-0.71, 0.71]`); RMSNorm is `[0.85, 1.13]`; RMS 3.5355.
**6.0** total memory is **97.7 GB (91.0 GiB)**, not "~97.4 GB" (never add
93.4 GB to 4.0 GiB directly). **5.0** intro shortened to 114 chars. **6.1**
reports the batch-16 tie honestly (experts 2 and 7, 7 loads each). **6.3**'s
short memory label uses `93.4 GB + 4.3 GB = 97.7 GB` and keeps GiB separate
(91.0 GiB), so no line ever adds GB to GiB. Backticks around `<s>` / `</s>` in
the 1.1 intro are Markdown only: the UI string is the 96-character text with
literal `<s>` and `</s>` and no backticks. Everything else follows the assigned
map; tabs/titles/intros are frozen from here.

## `src/mixtral/data.ts` export contract (lead builds; builders import only these)

No lesson writer or builder edits `src/mixtral/data.ts`. It contains exactly
these exports/fields (values are frozen; `as const`):

```ts
// src/mixtral/data.ts — shared numbers for the Mixtral course.
export const PROMPT = "the train pulled into the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" station", " harbor", " tunnel", " siding", " bridge", " clouds"],
  words: ["station", "harbor", "tunnel", "siding", "bridge", "clouds"],
  logits: [3.1, 2.5, 2.0, 1.5, 1.0, 0.2],
  probs: [0.442, 0.243, 0.147, 0.089, 0.054, 0.024], // 3 dp display; exact: softmaxAt(1)
  target: 0,
  loss: 0.816,
  perplexity: 2.26,
} as const;

export const ROUTER = {
  logits: [2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1],
  top: [0, 2],
  gates: [0.622, 0.378],
  fullProbs: [0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049],
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, heads: 4, kvHeads: 2, group: 2, headDim: 16,
  layers: 2, experts: 8, topK: 2, expertHidden: 64,
  params: 255296, activeParams: 107840, activeShare: 0.422, ratio: 2.37,
} as const;

export const MIXTRAL_8X7B = {
  vocab: 32000, block: 32768, dModel: 4096, heads: 32, kvHeads: 8, group: 4,
  headDim: 128, layers: 32, experts: 8, topK: 2, expertHidden: 14336,
  params: 46702792704, activeParams: 12879925248, activeShare: 0.276, ratio: 3.63,
  ropeTheta: 1000000, rmsEps: 1e-5, routerAuxLossCoef: 0.02,
  weightsGb: 93.4, kvPerTokenBytes: 131072, kvAtContextGib: 4.0,
  totalGb: 97.7, totalGib: 91.0,
} as const;

/** Stable softmax over any vector of logits. */
export function softmax(z: readonly number[]): number[] {
  const max = Math.max(...z);
  const exps = z.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/** Softmax over CANONICAL.logits at temperature T, clipped at 0.05. */
export function softmaxAt(temp: number): number[] {
  const scaled = CANONICAL.logits.map((l) => l / Math.max(temp, 0.05));
  return softmax(scaled);
}
```

## Lab JSON contract — `src/mixtral/lab/tinyRun.json`

The lab script trains Tiny Mixtral and writes this file; the file now in
`src/mixtral/lab/tinyRun.json` matches this schema (6 checkpoints, 73 loss
points, final loss 0.076482, final `expert_load` sum 4,096). Only 5.3 imports
it (`import tinyRun from "../../lab/tinyRun.json"`). 4.3 uses
`CANONICAL`/`ROUTER` and fixed toy routes, not the lab file. Do not hardcode
lab numbers: display values from the file at runtime; if the file is
regenerated, follow its actual fields and report differences.

```ts
interface TinyRun {
  config: { vocab_size: 256; block_size: 64; d_model: 64; n_layers: 2;
    n_heads: 4; n_kv_heads: 2; hidden_size: 64; num_experts: 8; top_k: 2;
    params: 255296; active_params: 107840 };
  corpus: string;                 // training text actually used
  prompt: "the train pulled into the";
  loss_steps: [number, number][]; // [step, loss], ≥ 40 points, increasing steps, falling toward final_loss
  checkpoints: { step: number; loss: number; sample: string; expert_load: number[] }[]; // ≥ 5, increasing steps, last = final
  final_loss: number;             // equals final loss_steps value and last checkpoint.loss
  expert_load: number[];          // 8 integer counts, final token-expert assignments across both layers
  next_token: { candidates: [" station", " harbor", " tunnel", " siding", " bridge", " clouds"];
    logits: number[]; probs: number[] }; // 6 values each; top candidate is " station"
}
```

Rules: the last checkpoint's `sample` (the final sample) contains the exact
substring `"the train pulled into the station"`. Every `expert_load` has 8
integers with sum = `tokens_in_that_batch × n_layers(2) × top_k(2)` = tokens ×
4 (so the final sum is whatever the last eval batch gives — in the current file
4,096 = 1,024 tokens × 4; compute percentages from the runtime sum, never
hardcode 32/64/4096); final `expert_load` has ≥ 6 nonzero entries; each
checkpoint's `expert_load` covers that checkpoint's eval batch. If the actual
file is regenerated with different or extra fields, adapt display to the real
fields and report the difference; never silently contradict the file.

## Shared Python conventions

- Python 3 + NumPy only (`math`, `re` allowed); no torch, sklearn, tiktoken.
- Snippets 8–33 lines, runnable as printed, idiomatic NumPy, shapes in comments
  or nearby labels; tested outputs in the pack below. Use the tested snippets
  verbatim (or semantically identical, preserving output and labels).
- Fixed names: `ids (B, T)`, `x (B, T, d)`, `logits (B, T, E)` or `(T, E)`,
  `top2 (B, T, k)`, `gates (B, T, k)`, `Wr (d, E)` router, expert matrices
  `Wg (d, h)` gate, `Wu (d, h)` up, `Wd (h, d)` down; stacked `Wgu (E, 2, d, h)`;
  `y (B, T, d)`; embedding table `emb` (never `E`, which is the expert count);
  attention `q (T, nh, hd)`, `k/v (T, nkv, hd)`, `scores/w` (heads, T, T),
  `out (T, nh, hd)`; `E` = number of experts (8), `k` = top-k (2).
- Faithful Mixtral details: pre-norm RMSNorm (no centring, eps 1e-5, gain),
  RoPE on Q and K (theta 1,000,000, head_dim 128 → 64 pairs; toy dim 16),
  causal mask, GQA (group 4 real, 2 tiny), SwiGLU SiLU gate, router top-2 then
  softmax over chosen logits only, no biases, untied head, aux-loss weight is
  optional and not claimed as used by Mixtral. Note which chapters use toy
  sizes (T, d, dim) vs real config.

### Tested snippet pack (S1.0–S6.3; every code block below was executed with `python3` + NumPy)

**S1.0 `switchboard.py`** — labels: `top2 = np.argsort(-logits)[:2]  # pick the two best`; `gates = e / e.sum()  # softmax over top-2 only`. Output: `[0 2] [0.622 0.378]`

```python
import numpy as np

logits = np.array([2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1])  # one token, 8 experts
top2 = np.argsort(-logits)[:2]                                  # pick the two best
z = logits[top2]
e = np.exp(z - z.max())
gates = e / e.sum()                                             # softmax over top-2 only
print(top2, np.round(gates, 3))
```

**S1.1 `tokens.py`** — toy 24-piece table (illustrative); labels: `s = "▁" + text.replace(" ", "▁")  # SentencePiece marks every space`; `for j in range(len(s), i, -1):  # greedy longest match`. Output:

```text
['<s>', '▁the', '▁train', '</s>']
[1, 3, 4, 2] count 4
['<s>', '▁station', '</s>'] [1, 5, 2] 3
['<s>', '▁mix', 't', 'u', 'r', 'e', '</s>'] [1, 6, 9, 19, 12, 11, 2] 7
['<s>', '▁8', 'x', '7', 'B', '</s>'] [1, 7, 21, 22, 23, 2] 6
```

```python
piece = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁the": 3, "▁train": 4,
         "▁station": 5, "▁mix": 6, "▁8": 7, "▁": 8, "t": 9, "h": 10, "e": 11,
         "r": 12, "a": 13, "i": 14, "n": 15, "s": 16, "o": 17, "m": 18, "u": 19,
         "c": 20, "x": 21, "7": 22, "B": 23}

def encode(text):
    s = "▁" + text.replace(" ", "▁")            # SentencePiece marks every space
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):          # greedy longest match
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    out = ["<s>"] + out + ["</s>"]              # ids 1 and 2 wrap the sequence
    return out, [piece[p] for p in out]

toks, ids = encode("the train")
print(toks); print(ids, "count", len(ids))
for text in ["station", "mixture", "8x7B"]:
    t, i = encode(text); print(t, i, len(i))
```

**S1.2 `shapes.py`** — labels: `Wr = rng.normal(scale=0.1, size=(d, E))  # (64, 8) router, 512 params`; `top2 = np.argsort(-logits, axis=-1)[..., :k]  # (2, 5, 2) chosen expert ids`. Output:

```text
(2, 5, 64) (64, 8) (2, 5, 8) (2, 5, 2) (2, 5, 2)
[1 2] [0.552 0.448]
```

```python
import numpy as np

B, T, d, E, k = 2, 5, 64, 8, 2
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, d))                 # (2, 5, 64) token rows
Wr = rng.normal(scale=0.1, size=(d, E))        # (64, 8) router, 512 params
logits = x @ Wr                                # (2, 5, 8) one score per expert
top2 = np.argsort(-logits, axis=-1)[..., :k]   # (2, 5, 2) chosen expert ids
z = np.take_along_axis(logits, top2, axis=-1)
gates = np.exp(z - z.max(-1, keepdims=True))
gates = gates / gates.sum(-1, keepdims=True)   # (2, 5, 2) renormalized
print(x.shape, Wr.shape, logits.shape, top2.shape, gates.shape)
print(top2[0, 0], np.round(gates[0, 0], 3))
```

**S1.3 `count_tiny.py`** — labels: `shared = attn + d * E + 2 * d  # attention + router + 2 norms`; `active = 2 * V * d + d + L * (shared + k * expert)  # two experts wake per token`. Output: `111232 255296 107840 42.2%`

```python
d, h, E, k, L, V, nq, nkv = 64, 64, 8, 2, 2, 256, 4, 2
hd = d // nq
attn = d * d + 2 * d * nkv * hd + d * d           # Q, K, V, O: 12,288
expert = 3 * d * h                                 # SwiGLU gate, up, down: 12,288
shared = attn + d * E + 2 * d                      # attention + router + 2 norms
layer = shared + E * expert                        # 111,232 installed per layer
total = 2 * V * d + d + L * layer                  # emb + untied head + final norm
active = 2 * V * d + d + L * (shared + k * expert) # two experts wake per token
print(layer, total, active, f"{active / total:.1%}")
```

**S2.0 `tickets.py`** — labels: `emb = rng.normal(size=(12, 8))  # 12 rows, 8 numbers each: 96 params`; `x = emb[ids]  # (3, 8) every token reads this shared table`. Output: `(12, 8) (3, 8) 96` / `True`

```python
import numpy as np

rng = np.random.default_rng(0)
emb = rng.normal(size=(12, 8))      # 12 rows, 8 numbers each: 96 params
ids = np.array([3, 7, 3])           # the same token id appears twice
x = emb[ids]                        # (3, 8) every token reads this shared table
print(emb.shape, x.shape, emb.size)
print(np.allclose(x[0], x[2]))
```

**S2.1 `rmsnorm.py`** — labels: `rms = x / np.sqrt((x**2).mean() + eps)  # no centring: signs survive`; `ln = xc / np.sqrt((xc**2).mean() + eps)  # LayerNorm centres first`. Output: `rms 3.5355` / `RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]`

```python
import numpy as np

x = np.array([3.0, 4.0])
eps = 1e-5
rms = x / np.sqrt((x**2).mean() + eps)               # no centring: signs survive
xc = x - x.mean()
ln = xc / np.sqrt((xc**2).mean() + eps)              # LayerNorm centres first
print("rms", round(float(np.sqrt((x**2).mean())), 4))
print("RMSNorm", rms.round(2).tolist(), "LayerNorm", ln.round(2).tolist())
```

**S2.2 `rope.py`** — labels: `ang = pos * base ** (-2 * pair / dim)  # pair 0: angle = pos radians`; `a = rot2(q, 1) @ rot2(k, 6)  # gap 5`. Output: `rotate 0.5: [0.878, 0.479]` / `0.9373 0.9373 -0.0732`

```python
import numpy as np

def rot2(v, pos, base=1_000_000, dim=16, pair=0):
    ang = pos * base ** (-2 * pair / dim)         # pair 0: angle = pos radians
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q = np.array([1.0, 0.0])                          # query's first pair
k = np.array([0.6, 0.8])                          # key's first pair
print("rotate 0.5:", np.round(rot2(q, 0.5), 3).tolist())
a = rot2(q, 1) @ rot2(k, 6)                       # gap 5
b = rot2(q, 4) @ rot2(k, 9)                       # gap 5, both shifted by +3
c = rot2(q, 1) @ rot2(k, 8)                       # gap 7
print(round(float(a), 4), round(float(b), 4), round(float(c), 4))
```

**S2.3 `gqa.py`** — labels: `rep = nh // nkv  # 2 query heads share each KV head`; `s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)  # (4, 5, 5)`. Output:

```text
(5, 4, 16) (4, 5, 5) (5, 4, 16)
[[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
```

```python
import numpy as np

T, nh, nkv, hd = 5, 4, 2, 16
rng = np.random.default_rng(0)
q = rng.normal(size=(T, nh, hd))                     # (5, 4, 16)
k = rng.normal(size=(T, nkv, hd))                    # (5, 2, 16)
v = rng.normal(size=(T, nkv, hd))
rep = nh // nkv                                       # 2 query heads share each KV head
k = np.repeat(k, rep, axis=1)                         # (5, 4, 16)
v = np.repeat(v, rep, axis=1)
s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)     # (4, 5, 5)
s = s + np.triu(np.full((T, T), -1e9), 1)             # causal mask
w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = np.einsum("hts,shd->thd", w, v)                 # (5, 4, 16)
print(k.shape, s.shape, out.shape)
print(np.round(w.sum(-1), 3).tolist())
```

**S3.0 `expert.py`** — labels: `return (silu(x @ Wg) * (x @ Wu)) @ Wd  # (T, h) ⊙ (T, h) → (T, d)`; `print(y.shape, Wg.size + Wu.size + Wd.size)`. Output: `(5, 64) 12288`

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def swiglu(x, Wg, Wu, Wd):
    return (silu(x @ Wg) * (x @ Wu)) @ Wd        # (T, h) ⊙ (T, h) → (T, d)

T, d, h = 5, 64, 64
rng = np.random.default_rng(0)
Wg, Wu, Wd = (rng.normal(scale=0.1, size=s) for s in ((d, h), (d, h), (h, d)))
x = rng.normal(size=(T, d))                      # 5 tokens, 64 numbers each
y = swiglu(x, Wg, Wu, Wd)
print(y.shape, Wg.size + Wu.size + Wd.size)
```

**S3.1 `router.py`** — labels: `top2 = np.argsort(-logits)[:2]  # [0 2]`; `pick = softmax(logits[top2])`. Output:

```text
top-2 experts: [0 2]
full 8-way: [0.36, 0.066, 0.218, 0.033, 0.108, 0.146, 0.02, 0.049]
all-8 then pick 2: [0.36, 0.218] sum 0.578
pick 2 then softmax: [0.622, 0.378] sum 1.0
```

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1])
top2 = np.argsort(-logits)[:2]                   # [0 2]
full = softmax(logits)
pick = softmax(logits[top2])
print("top-2 experts:", top2)
print("full 8-way:", np.round(full, 3).tolist())
print("all-8 then pick 2:", np.round(full[top2], 3).tolist(), "sum", round(float(full[top2].sum()), 3))
print("pick 2 then softmax:", np.round(pick, 3).tolist(), "sum", round(float(pick.sum()), 3))
```

**S3.2 `blend.py`** — labels: `blend = g[0] * E0 + g[1] * E2  # gates sum to 1`; `resid + blend` is the residual add. Output:

```text
blend: [0.5205, 0.053, 0.5112, -0.002]
blend[0] = 0.5205
straight add: [0.6, 0.4, 0.9, -0.2] | with residual: [1.02, 0.553, 0.011, -0.502]
True
```

```python
import numpy as np

g = np.array([0.6225, 0.3775])                 # softmax over top-2 logits [2.1, 1.6]
E0 = np.array([1.2, -0.4, 0.7, 0.3])           # expert 0's edit, first 4 of 64 numbers
E2 = np.array([-0.6, 0.8, 0.2, -0.5])          # expert 2's edit, first 4 of 64 numbers
blend = g[0] * E0 + g[1] * E2                  # gates sum to 1
resid = np.array([0.5, 0.5, -0.5, -0.5])       # the token's row arriving at the sublayer
print("blend:", np.round(blend, 4).tolist())
print("blend[0] =", round(float(g[0] * E0[0] + g[1] * E2[0]), 4))
print("straight add:", np.round(E0 + E2, 1).tolist(), "| with residual:", np.round(resid + blend, 3).tolist())
print(np.allclose(blend, np.tensordot(g, [E0, E2], axes=1)))
```

**S3.3 `moe_layer.py`** — labels: `top2 = np.argsort(-logits, axis=-1)[:, :k]  # (T, k)`; `y[rows] += gates[rows, slot, None] * (h @ Wd[e])  # weight & scatter`. Output:

```text
(4, 8) (4, 8) (4, 2) (4, 2)
gate sums: [1.0, 1.0, 1.0, 1.0]
top2: [[2, 1], [5, 6], [5, 4], [2, 1]]
y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]
weights token 0 (8 slots): [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]
```

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def moe_layer(x, Wr, Wgu, Wd, k=2):
    logits = x @ Wr                                      # (T, E)
    top2 = np.argsort(-logits, axis=-1)[:, :k]           # (T, k)
    z = np.take_along_axis(logits, top2, axis=-1)        # selected logits only
    gates = np.exp(z - z.max(-1, keepdims=True))
    gates = gates / gates.sum(-1, keepdims=True)         # (T, k), rows sum to 1
    y = np.zeros_like(x)                                 # (T, d)
    for e in range(Wr.shape[1]):                         # each expert gets its rows
        rows, slot = np.where(top2 == e)
        if len(rows) == 0:
            continue
        h = silu(x[rows] @ Wgu[e, 0]) * (x[rows] @ Wgu[e, 1])   # (m, hidden)
        y[rows] += gates[rows, slot, None] * (h @ Wd[e])        # weight & scatter
    return y, logits, top2, gates

T, d, h, E = 4, 8, 16, 8
x = 1.2 * np.sin(np.arange(T * d)).reshape(T, d)             # deterministic
Wr = 0.5 * np.cos(np.arange(d * E)).reshape(d, E)
Wgu = 0.4 * np.sin(np.arange(E * 2 * d * h)).reshape(E, 2, d, h)
Wd = 0.4 * np.cos(np.arange(E * h * d)).reshape(E, h, d)
y, logits, top2, gates = moe_layer(x, Wr, Wgu, Wd)
w_full = np.zeros((T, E))                                    # unchosen experts keep weight 0
np.put_along_axis(w_full, top2, gates, axis=1)
print(y.shape, logits.shape, top2.shape, gates.shape)
print("gate sums:", np.round(gates.sum(1), 3).tolist())
print("top2:", top2.tolist())
print("y[0]:", np.round(y[0], 3).tolist())
print("weights token 0 (8 slots):", np.round(w_full[0], 3).tolist())
```

**S4.0 `dispatch.py`** — labels: `counts = np.bincount(top2.ravel(), minlength=8)  # tokens per expert`; `top2 = np.argsort(-logits, axis=1)[:, :2]`. Output:

```text
[[0, 2], [0, 3], [2, 5], [0, 2]]
[3, 0, 3, 1, 0, 1, 0, 0] sum 8
```

```python
import numpy as np

logits = np.array([[2.0, 0.1, 1.5, -0.4, 0.3, 1.0, -0.2, 0.0],
                   [1.8, 0.2, 0.5, 1.2, -0.1, 0.4, 0.3, -0.5],
                   [0.9, 0.0, 2.1, 0.4, 0.2, 1.7, -0.3, 0.1],
                   [1.4, 0.6, 1.1, 0.2, -0.2, 0.5, 0.0, 0.3]])   # 4 tokens × 8 experts
top2 = np.argsort(-logits, axis=1)[:, :2]                       # (4, 2)
counts = np.bincount(top2.ravel(), minlength=8)                 # tokens per expert
print(top2.tolist())
print(counts.tolist(), "sum", int(counts.sum()))
```

**S4.1 `balance.py`** — labels: `f = np.bincount(top2.ravel(), minlength=E) / top2.size  # fraction routed`; `P = softmax(logits).mean(axis=0)  # mean router prob`; `return E * float((f * P).sum())`. Output: `balanced: 1.0` / `stuck:    3.703` / `mixed:    2.07` (preserve spacing on the `stuck:` line)

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def aux(logits, k=2):
    E = logits.shape[1]
    top2 = np.argsort(-logits, axis=1)[:, :k]                 # (T, k)
    f = np.bincount(top2.ravel(), minlength=E) / top2.size    # fraction routed
    P = softmax(logits).mean(axis=0)                          # mean router prob
    return E * float((f * P).sum())

base = np.array([4.0, 3.0, 0, 0, 0, 0, 0, 0])
balanced = np.stack([np.roll(base, t) for t in range(8)])     # each expert top-2 twice
stuck = np.tile(base, (8, 1))                                 # all 8 pick experts 0,1
mixed = balanced.copy(); mixed[4:] = stuck[:4]                # half balanced, half stuck
print("balanced:", round(aux(balanced), 3))
print("stuck:   ", round(aux(stuck), 3))
print("mixed:   ", round(aux(mixed), 3))
```

**S4.2 `stack.py`** — labels: `shared = attn + d * 8 + 2 * d  # attention + router + 2 norms`; `experts = 8 * 3 * d * h  # 8 SwiGLU experts, per layer`. Output:

```text
tiny shared/expert/layer/total: (12928, 98304, 111232, 255296)
real per-layer shared: 41984000
real experts total (32 layers): 45097156608
real layer total: 1451270144 | real model total: 46702792704
```

```python
def parts(d, h, L, V, nq, nkv):
    attn = d * d + 2 * d * nkv * (d // nq) + d * d   # Q, K, V, O (no bias)
    shared = attn + d * 8 + 2 * d                    # attention + router + 2 norms
    experts = 8 * 3 * d * h                          # 8 SwiGLU experts, per layer
    layer = shared + experts
    return shared, experts, layer, 2 * V * d + d + L * layer

tiny = parts(64, 64, 2, 256, 4, 2)
real = parts(4096, 14336, 32, 32000, 32, 8)
print("tiny shared/expert/layer/total:", tiny)
print("real per-layer shared:", real[0])
print("real experts total (32 layers):", real[1] * 32)
print("real layer total:", real[2], "| real model total:", real[3])
```

**S4.3 `dry_run.py`** — labels: `e = np.exp(logits - logits.max())  # subtract max for stability`; `print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))`. Output:

```text
[0.442, 0.243, 0.147, 0.089, 0.054, 0.024]
' station' p = 0.442
```

```python
import numpy as np

cands = [" station", " harbor", " tunnel", " siding", " bridge", " clouds"]
logits = np.array([3.1, 2.5, 2.0, 1.5, 1.0, 0.2])
e = np.exp(logits - logits.max())        # subtract max for stability
probs = e / e.sum()                      # six odds, summing to 1
print(np.round(probs, 3).tolist())
print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))
```

**S5.0 `credit.py`** — labels: `dlogits = p.copy(); dlogits[target] -= 1.0  # ∂loss/∂logits = p - onehot`; `g = np.array([0.62245933, 0.37754067])  # gates from selected logits [2.1, 1.6]`. Output:

```text
dlogits: [-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]
blame split: E0 gets g = 0.622 | E2 gets 1-g = 0.378
unchosen experts get 0.000; target gradient = -0.558
```

```python
import numpy as np

logits = np.array([3.1, 2.5, 2.0, 1.5, 1.0, 0.2])
e = np.exp(logits - logits.max()); p = e / e.sum()
target = 0                                   # " station" is the right next token
dlogits = p.copy(); dlogits[target] -= 1.0   # ∂loss/∂logits = p - onehot
g = np.array([0.62245933, 0.37754067])       # gates from selected logits [2.1, 1.6]
print("dlogits:", np.round(dlogits, 3).tolist())
print("blame split: E0 gets g =", round(float(g[0]), 3), "| E2 gets 1-g =", round(float(g[1]), 3))
print("unchosen experts get 0.000; target gradient =", round(float(p[target] - 1), 3))
```

**S5.1 `gate_grad.py`** — labels: `z = np.array([2.1, 1.6])  # selected top-2 router logits`; `print("dg0/dz0:", round(float(g[0] * (1 - g[0])), 4), "finite diff:", round(float(fd), 4))`. Output:

```text
gates: [0.6225, 0.3775]
dg0/dz0: 0.235 finite diff: 0.235
dg0/dz2: -0.235
```

```python
import numpy as np

def softmax2(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([2.1, 1.6])                     # selected top-2 router logits
g = softmax2(z)
eps = 1e-5
fd = (softmax2(z + [eps, 0])[0] - softmax2(z - [eps, 0])[0]) / (2 * eps)
print("gates:", np.round(g, 4).tolist())
print("dg0/dz0:", round(float(g[0] * (1 - g[0])), 4), "finite diff:", round(float(fd), 4))
print("dg0/dz2:", round(float(-g[0] * g[1]), 4))
```

**S5.2 `train_step.py`** — labels: `m = (1 - b1) * grad  # step 1, moments start at zero`; `return w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)`; `f = np.bincount(top2.ravel(), minlength=E) / top2.size`. Output:

```text
w before: 0.5 -> after: 0.3995
aux balanced: 1.0
aux lopsided: 3.6
```

```python
import numpy as np

def adamw_step(w, grad, lr=0.1, wd=0.01, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = (1 - b1) * grad                          # step 1, moments start at zero
    v = (1 - b2) * grad**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)

def aux(top2, probs, E=8):
    f = np.bincount(top2.ravel(), minlength=E) / top2.size
    P = probs.mean(axis=0)
    return E * float((f * P).sum())

w = np.array([0.50]); grad = np.array([0.80])
print("w before:", w[0], "-> after:", round(float(adamw_step(w, grad)[0]), 4))
flat = np.full((4, 8), 1 / 8)
lopsided = np.tile([0.45, 0.45, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], (4, 1))
print("aux balanced:", round(aux(np.array([[0, 1], [2, 3], [4, 5], [6, 7]]), flat), 3))
print("aux lopsided:", round(aux(np.tile([0, 1], (4, 1)), lopsided), 3))
```

**S5.3 `load_hist.py`** — labels: `# top2[layer, token] = the two experts picked (2 layers × 8 tokens × 2 slots)`; `load = np.bincount(top2.ravel(), minlength=8)  # final token-assignment counts`. Output: `[8, 2, 6, 4, 2, 5, 3, 2] sum 32` / `nonzero experts: 8 | busiest: 0 8`

```python
import numpy as np

# top2[layer, token] = the two experts picked (2 layers × 8 tokens × 2 slots)
top2 = np.array([[[0, 2], [1, 4], [0, 6], [0, 3], [2, 5], [5, 7], [0, 5], [2, 3]],
                 [[0, 3], [2, 5], [0, 7], [1, 2], [0, 4], [3, 6], [0, 2], [5, 6]]])
load = np.bincount(top2.ravel(), minlength=8)       # final token-assignment counts
print(load.tolist(), "sum", int(load.sum()))
print("nonzero experts:", int((load > 0).sum()), "| busiest:", int(load.argmax()), int(load.max()))
```

**S6.0 `memory.py`** — labels: `w_bytes = params * 2  # bf16: 2 bytes per weight`; `kv_tok = 2 * layers * n_kv * hd * 2  # K and V, bf16: 131,072 B`; `total = w_bytes + kv_bytes`. Output:

```text
46.7B params
weights bf16: 93.4 GB
KV/token: 131,072 B = 128 KiB; 32k context: 4.0 GiB
total: 97.7 GB (91.0 GiB)
```

```python
params, layers, n_kv, hd, ctx = 46_702_792_704, 32, 8, 128, 32_768
w_bytes = params * 2                                      # bf16: 2 bytes per weight
kv_tok = 2 * layers * n_kv * hd * 2                       # K and V, bf16: 131,072 B
kv_bytes = kv_tok * ctx
print(f"{params / 1e9:.1f}B params")
print(f"weights bf16: {w_bytes / 1e9:.1f} GB")
print(f"KV/token: {kv_tok:,} B = {kv_tok // 1024} KiB; 32k context: {kv_bytes / 1024**3:.1f} GiB")
total = w_bytes + kv_bytes
print(f"total: {total / 1e9:.1f} GB ({total / 1024**3:.1f} GiB)")
```

**S6.1 `batching.py`** — labels: `logits = rng.normal(size=(16, 8))  # 16 tokens × 8 experts, seeded`; `counts = np.bincount(top2.ravel(), minlength=8)  # rows queued per expert`; `np.flatnonzero(counts == counts.max())` reports the tie honestly. Output:

```text
[2, 4, 7, 1, 2, 5, 4, 7] sum 32
busiest: [2, 7] count 7 | quietest: 1
batch 8: [1, 3, 4, 0, 1, 3, 1, 3] busiest expert 2 count 4
```

```python
import numpy as np

rng = np.random.default_rng(7)
logits = rng.normal(size=(16, 8))                  # 16 tokens × 8 experts, seeded
top2 = np.argsort(-logits, axis=1)[:, :2]          # (16, 2) top-2 per token
counts = np.bincount(top2.ravel(), minlength=8)    # rows queued per expert
print(counts.tolist(), "sum", int(counts.sum()))
print("busiest:", np.flatnonzero(counts == counts.max()).tolist(), "count", int(counts.max()), "| quietest:", int(counts.min()))
half = np.bincount(top2[:8].ravel(), minlength=8)  # batch of 8: first 8 tokens
print("batch 8:", half.tolist(), "busiest expert", int(half.argmax()), "count", int(half.max()))
```

**S6.2 `moe_params.py`** — labels: `total = 2 * V * d + d + L * (shared + E * expert)  # emb + untied head + final norm`; `active = 2 * V * d + d + L * (shared + k * expert)`; extra k=3 term is one extra expert per layer (`3*d*h` is one expert's three matrices). Output:

```text
tiny: 255296 107840 | ratio 2.37
8x7B: 46702792704 12879925248 | ratio 3.63
k=3 active: 18517069824 (+5.64B), total unchanged
```

```python
def moe_params(d, h, L, V, E=8, k=2, nq=32, nkv=8):
    hd = d // nq
    attn = d * d + 2 * d * nkv * hd + d * d           # Q, K, V, O (no bias)
    shared = attn + d * E + 2 * d                     # attention + router + 2 norms
    expert = 3 * d * h                                # SwiGLU gate, up, down
    total = 2 * V * d + d + L * (shared + E * expert) # emb + untied head + final norm
    active = 2 * V * d + d + L * (shared + k * expert)
    return total, active

t_tot, t_act = moe_params(64, 64, 2, 256, nq=4, nkv=2)
r_tot, r_act = moe_params(4096, 14336, 32, 32000)
print("tiny:", t_tot, t_act, "| ratio", round(t_tot / t_act, 2))
print("8x7B:", r_tot, r_act, "| ratio", round(r_tot / r_act, 2))
print("k=3 active:", r_act + 32 * 3 * 4096 * 14336, "(+5.64B), total unchanged")
```

**S6.3 `one_page.py`** — labels: `# Q, K, V, O: 12,288`; `# emb + untied head + final norm`; `# two experts wake per token`. Output:

```text
tiny total / active / share: 255296 107840 42.2%
ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)
2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax
```

```python
d, L, E, k, h, V, nq, nkv, hd = 64, 2, 8, 2, 64, 256, 4, 2, 16
attn = d * d + 2 * d * nkv * hd + d * d            # Q, K, V, O: 12,288
expert = 3 * d * h                                  # SwiGLU gate, up, down: 12,288
shared = attn + d * E + 2 * d                       # attention + router + 2 norms
total = 2 * V * d + d + L * (shared + E * expert)   # emb + untied head + final norm
active = 2 * V * d + d + L * (shared + k * expert)  # two experts wake per token
print("tiny total / active / share:", total, active, f"{active / total:.1%}")
print("ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)")
print("2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax")
```

## Anti-repetition contract

Each chapter's primary interaction, metaphor and check format is assigned below
and is unique. Checks are part of the page (margin prompt, flap, inline chip,
on-diagram tap, strip order, claim pick), not quiz cards; vary structures and
never clone GPT-2's QuizCard look. Reuse palette/paper props, never whole
compositions. **Banned GPT-2 props (do not echo):** railway switchyard, bead
string BPE, parcel-tag conveyor, exploded blueprint click-to-inspect, card
catalog, seat tickets, LayerNorm wobbly bars + ruler, rolling receipt residual,
library slips QKV, folding screen causal mask, four reading lamps, annotated
code walker + bug toggles, organ pipes/dimmers GELU, bypass conveyor block,
drawer tower voting head, control-room dry run, surprise-o-meter, reverse
returns conveyor, hiker with two memo pads, tape recorder train, raffle drum
sampling, hold shelf KV cache, radio mixing-desk scale, fold-out one-page poster
(6.3 keeps the series fold-out signature but must use new art/hotspots).
**Planned Llama 3 props (avoid):** accordion fortune strip, punch-card label
maker, folded-paper shape sleeves, turntable RoPE, climbing rope residual,
cutting mat QKV, slatted shutter mask, radio patch bay, execution microscope
walker, three-channel mixing desk SwiGLU, plugboard block, two filing cabinets
untied head, theatre cue strip dry run, odometer loss, hydraulic valve backprop,
kiln LR schedule, strip-chart trainer, funnel/drip sampler, pallet-rack KV
cache, blueprint resizing table, lighthouse fold-out.
**Planned BERT props (avoid):** two-sided reading lamp, domino WordPiece chain,
letterbox ticket strip, museum cutaway book, ink swatch sum, book press post-LN,
post-office sorting tray, blackout blinds padding, round-table thread board,
weaving loom score grid, magnifying-glass carousel, split-flap code board,
smooth valve mesh GELU, bookbinder press block, two reception desks tied head,
proof press dry run, ticket punch MLM loss, two-door cloakroom tied embeddings,
percolator optimizer, exercise book trainer, stamp-press classification, bookmark
pairs, type-case wall scale, two-way operating manual poster.

| # | Primary interaction (unique) | Metaphor | Check format | Python topic | Must not look like (GPT-2 / Llama 3 / BERT) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | Patch 2 of 8 jacks, auto top-2 override, weight split | 8-operator telephone exchange, two cords | Fill-the-blank word chips | top-2 + softmax over chosen | GPT-2 railway switchyard; Llama radio patch bay / plugboard block; BERT round-table board. No square jack matrix. |
| 1.1 | Cut a ticket roll between pieces; auto greedy cut | SentencePiece ticket roll with id stubs | Count-the-pieces inline chips | greedy longest-match encode + ▁ + BOS/EOS | GPT-2 bead-string BPE; Llama punch-card label maker; BERT domino WordPiece. No beads/cards/dominoes. |
| 1.2 | Tap station on a line; batch/single toggle | Clothesline of shape sheets with peg tags | Peg-tag shape chips | router shapes top2/gates | GPT-2 parcel-tag conveyor; Llama folded-paper sleeves; BERT letterbox strip. No conveyor/cards. |
| 1.3 | Stack parts bundles on a scale; installed/active toggle | Workbench cloth bundles on a kitchen scale | Scale-ticket numeric flap | Tiny parameter counter | GPT-2 exploded blueprint; BERT type-case scale; Llama resizing table. No blueprint grid. |
| 2.0 | Pull id stamps from a 12-stamp rack; duplicate lights same row | Rubber-stamp rack + three ticket stubs | Claim-slip rubber stamps | embedding lookup `emb[ids]` | GPT-2 card catalog; BERT cloakroom; Llama punch-card. No seat tickets/drawers. |
| 2.1 | Hum-cancel toggle, gain, input chips, live readout | Practice amp with HUM-CANCEL footswitch | Amp output A/B jack pick | RMSNorm vs LayerNorm | GPT-2 wobbly bars + ruler; Llama valve; BERT blackout blinds. No ruler/wobbly bars. |
| 2.2 | Slide query/key seats, base toggle, dot readout | Surveyor's compass with two hinged sighting arms | Compass margin claim pick | 2D RoPE rotation, relative dot | GPT-2 seat-ticket stamps; Llama turntable RoPE. No added position vector, no turntable. |
| 2.3 | Click a brush, lights its shared tin; GQA/MHA toggle | 8 shared paint tins, 4 labelled brushes each | Tin-lid number stamps 4 / 8 / 32 | repeat KV + grouped causal attention | GPT-2 four reading lamps/library slips; BERT round-table. No lamp grid/per-head copies. |
| 3.0 | Tap 3 mill stations; 8-copies stamp | SwiGLU flour mill: two hoppers + millstone | Copy-stamp target pick | SiLU + SwiGLU forward, params | GPT-2 organ pipes/dimmers GELU; Llama 3-channel mixing desk; BERT smooth valve/book press. No GELU curve. |
| 3.1 | Tap score slips into top-2 purse; all-8 toggle | 8-bid auction board with winner's purse | Purse-slip gate pick 0.731 / 0.881 / 0.500 | full softmax vs top-2 softmax | GPT-2 raffle drum; Llama funnel/drip sampler; BERT ticket punch. No drum/sampler. |
| 3.2 | Tilt two honey jars into a jug; straight-add/residual toggles | Two honey jars poured into a measuring jug | Jug-reading pick 0.378 / 0.622 / 0.500 | gated blend + residual add | Llama mixing desk; GPT-2 dimmers/radio mixing desk; BERT ink swatch. No faders/knobs. |
| 3.3 | Step-runner line trace + 8 token bins; k chips | Sorting bench with 8 bins, one pencil underline | Tap-to-order four step strips | full `moe_layer` sparse loop | GPT-2 annotated walker + bug toggles; Llama execution microscope; BERT split-flap board. No magnifier/bugs. |
| 4.0 | Route tokens into 8 baskets, tap basket, scatter | Market stall table with 8 numbered wicker baskets | Tap-busiest basket mini simulation (8 tokens) | batch top2 + bincount counts | GPT-2 parcel/bypass/reverse conveyors; BERT post-office tray; Llama cue strip. No conveyor. |
| 4.1 | Bias slider crowds expert 0; aux gauge & pull arrows | Canteen benches: one crowded, seven starved | Aux-gauge tick pick 1.0 / 0.125 / 8.0 | aux loss `E·Σ f·P` | GPT-2 organ pipes; Llama kiln/funnel; BERT percolator. No console; never claim Mixtral used aux. |
| 4.2 | Tap six chain nodes; Tiny/Real stack toggle | Two-storey switch house with add-back ledgers | Switch-house inspection blanks (RMSNorm count) | layer & stack parameter arithmetic | GPT-2 postcard + bypass conveyor; Llama climbing rope; BERT book press post-LN. No post-LN/dial bench. |
| 4.3 | Step 3 stages; select token lights both floors + odds | Narrow back staircase, two landings, odds board | Find-the-repeat token on stairs | stable softmax canonical odds | GPT-2 control-room dashboard; Llama theatre cue strip; BERT proof press. No dashboard/gauges. |
| 5.0 | Pick target, press "Pass credit back", ledger fills | Return ledger page: 6 candidate columns, 8 expert slots | Ledger-blank pick 0 / 1 / gate value | CE gradient + gate blame split | GPT-2 reverse returns conveyor/surprise-o-meter; Llama hydraulic valve; BERT MLM punch. No conveyor/meter. |
| 5.1 | Slide z0, tangent triangle on S-curve, finite-diff toggle | Tug-of-war knot on an S-curve track | Tangent-triangle slope reading 0.235 / 0.622 / 0.378 | softmax2 derivative + finite diff | GPT-2 organ pipes/dimmers; Llama hydraulic valve; BERT smooth valve mesh. No dimmer/valve. |
| 5.2 | Aux dial 0 / 0.5 / 1.0, run 10 steps, gauges + ticker | 8 graduated rain gauges, AUX dial & loss ticker | Gauge-panel knob pointer (aux weight / lr / top-k) | AdamW one step + aux loss | GPT-2 hiker with memo pads/clock; Llama kiln LR schedule; BERT percolator. No character/recorder. |
| 5.3 | Play/scrub lab run; curve, banner sample, 8 lamps | Station arrival board, 8 platform lamps, unrolled banner | Tap busiest platform bar at final checkpoint (from JSON) | bincount histogram + lab JSON | GPT-2 tape recorder train; Llama strip-chart trainer; BERT exercise book. No tape strips/invented data. |
| 6.0 | Context slider 0–32k, precision toggle; 32 spools pay out | 32 shared cable spools onto one measuring tape | Spool-tag two-chip claim (No — shared / Yes) | GB vs GiB memory arithmetic | GPT-2 hold shelf/memory tray; Llama pallet rack; BERT bookmark pairs. No shelf/rack; never mix GB + GiB. |
| 6.1 | Batch-size slider 1–16; lanes fill, busiest sets clock | 8 supermarket checkouts, busiest lane sets finish | Checkout leader-board pick at batch 8 | seeded top2 + bincount + prefix | GPT-2 radio mixing-desk/scale; Llama funnel/drip; BERT type-case. No dials; active ≠ memory. |
| 6.2 | Toggle Tiny/Real + top-k slider; two-column tally sheet | Two-column tally sheet with a k bookmark | Tally-slip cause-effect pick (total same, active +5.64B) | `total` vs `active` parameter counter | GPT-2 dial-a-config bench; Llama blueprint resizing table; BERT type-case wall scale. No dial bench. |
| 6.3 | Tap numbered pins on fold-out wiring poster; checklist | Fold-out signal-box wiring field guide | None — no quiz (hotspot explorer + checklist) | 10-line parameter + shape recap | GPT-2 block-grid poster; Llama lighthouse fold-out; BERT two-way manual. Unique circuit-fork art. |

## Per-chapter seeds (writers expand these into `design/mixtral/lesson-N.md`)

Every chapter blueprint must carry the exact headings from the format section
below: exact page copy (prose ≤ 110 words, actual words), scene layout at
608/350/280, interaction states/feedback/announcements, keyboard + tap
fallbacks, reduced-motion static pose, check with exact prompt/nudges/reveal,
tested Python snippet with exact output and in-code labels, all numbers with
provenance, 2–4 meaningful hand-drawn details, avoid list, and implementation
hints (state, shared kit, responsive). Exact intros and metadata are in the
tables above; do not paraphrase them. The check prompts, nudge branches and
reveals below are frozen copy (fill `{fields}` only in 5.3 from the JSON).
`usePrefersReducedMotion` gates every auto/play loop; CSS animations live in
`@media (prefers-reduced-motion: no-preference)`.

### Lesson 1 — Eight benches, two picked (tab "Two experts")
Story: Mixtral keeps the next-token job but replaces every feed-forward block with eight expert benches and a tiny switchboard that picks two per token. Hook → mechanism → shape → build.

- **1.0 Switchboard · "One token, two experts."** **Scene & layout:** telephone exchange: one token slip at left, 8 round operator stools (experts 0–7) with score slips 2.1/0.4/1.6/-0.3/0.9/1.2/-0.8/0.1; cords to 2 chosen experts show gates 0.622/0.378; 3 small caption labels. At 608: bench arc + margin notes; 350: 2 rows of 4 stools; 280: 8 stools as a 2-column labelled list with cords implied by numbers. **Motion/static:** cords draw in ≤400ms under no-preference; static reduced-motion pose shows the canonical connection [0,2] with weights and is fully usable. **Interaction & states:** initial unpatched; tap jacks (buttons, `aria-pressed`, max 2; third replaces oldest) or "Let the router choose" → canonical top-2 [0,2], renormalized gates [0.622, 0.378] announced via `aria-live="polite"`: "Experts 0 and 2 chosen — gates 0.622 and 0.378."; tapping patched jack unpatches; weights update live as normalized softmax of selected two (single token). Keyboard: buttons + Enter/Space; tap is native. **Check (fill-the-blank):** prompt "Complete the sentence: Mixtral keeps attention and norms; it swaps the ______ into eight experts." Chips `attention` / `feed-forward block` ✓ / `embedding table`. Nudge attention: "Attention stays shared — every token uses it." Nudge embedding: "The embedding table is shared too; it's not what gets copied eight times." Reveal: "The feed-forward block. Each layer keeps one shared GQA attention block and replaces its FFN with 8 experts (2 chosen per token)." **Build notes:** S1.0 `switchboard.py`; labels in code; output `[0 2] [0.622 0.378]`. Numbers: canon router vector; 8 experts, top-2; provenance config/paper. Hand-drawn: brass bells over stools 0 & 2, pencil tick on two gate slips, margin note "only two stools warm". Avoid: full 8-way softmax (that is 3.1), calling experts "models", jack matrix/radio patch bay; no train yard. Hints: state `{picked: number[]}`; use `ROUTER` from data; `Slider`/`Toggle` not needed; layout map in CSS grid reflowing at 350/280.
- **1.1 Tokens · "32,000 pieces on a ticket roll."** **Scene & layout:** a paper ticket roll printed "▁the train pulled into the" with tear notches and id stubs; sample chips `"the train"`, `"station"`, `"mixture"`, `"8x7B"`; readout "4 pieces" etc. At 608: roll across page with cut scissors; 350: roll wraps in 2 lines; 280: vertical character column with tap gaps. **Motion/static:** cut stubs pop in ≤250ms; reduced motion shows instant pieces with same ids. **Interaction & states:** choose sample chip → text appears with ▁ marker; tap gap between characters to place/remove a cut (gap buttons 36px, aria-label "Cut between characters i and i+1") then press "Auto-cut" to compare with greedy longest-match; greedy cuts highlight correctly, stray cuts get a pencil note "greedy reads as far as it can" (never "Wrong"); full result shows `<s>` + pieces + `</s>` (the toy encoder wraps both ends; real `add_eos_token` is false, so real prompts begin with `<s>` and stop on `</s>`) and ids; live region announces piece count. Keyboard: gap buttons + chips; tap fallback is same control. Note on page: "Toy 24-piece table; real Mixtral has 32,000 pieces." **Check (cut-count inline chips under the roll):** prompt "Guess first: how many tokens does the toy tokenizer make of `mixture`?" chips `7` ✓ / `3` / `12`. Nudge 3: "That's `station` — one whole piece in the table; try `mixture`." Nudge 12: "`▁mix` is one piece, then `t · u · r · e` are four more, plus `<s>` and `</s>`." Reveal: "7 pieces: `<s> ▁mix t u r e </s>` → ids [1, 6, 9, 19, 12, 11, 2]." **Build notes:** S1.1 `tokens.py`; labels; output verified (4 lines above). Numbers: vocab 32,000, `<s>`=1, `</s>`=2, `<unk>`=0, `add_bos_token: true`, `add_eos_token: false` (toy wraps both ends to show ids 1 and 2); toy ids illustrative. Hand-drawn: perforation dashes at cuts, red-pencil circle around ▁, ink stamp id numbers, margin "32,000 stubs on the real roll". Avoid: BPE merges/bead strings, claiming toy ids are real Mixtral ids, emoji. Hints: state `{sample, cuts:Set<number>, solved:boolean}`; reuse sample strings; allow horizontal wrap not scroll; `CodeBlock` with output.
- **1.2 Shapes · "One vector, fanned into two experts."** **Scene & layout:** clothesline with 5 pegged sheets: `x (2,5,64)`, `Wr (64,8)`, `logits (2,5,8)`, `top2 (2,5,2)`, `gates (2,5,2)`, plus final `y (2,5,64)`; active sheet enlarges tag with 2 sample rows from S1.2 (`top2[0,0] = [1, 2]`, gates `[0.552, 0.448]`). At 608: full line left→right; 350: two rows; 280: vertical stack with string knots. **Motion/static:** peg tags sway ≤300ms; reduced motion static pegs, tag data visible. **Interaction & states:** tap a sheet (button, `aria-pressed`) → its tag flips open showing shape and one-line job; toggle "Single token (1,1) / Batch (2,5)" recomputes all tags to `(1,1,64)/(64,8)/(1,1,8)/(1,1,2)/(1,1,2)/(1,1,64)`; live region announces "logits shape (2, 5, 8)". Keyboard: buttons + Toggle; focus ring visible. **Check (peg-tag shape chips clipped to the line):** the four shape chips are wooden tags; tap one to peg it on the line as your answer. Prompt "A batch of 2×5 tokens meets the 8-expert router. What is the shape of `logits`?" chips `(2, 5, 8)` ✓ / `(2, 5, 2)` / `(64, 8)` / `(2, 5, 64)`. Nudge (2,5,2): "That's `top2` after keeping two; logits still has one score for all 8." Nudge (64,8): "That's the router matrix Wr, shared across every token." Nudge (2,5,64): "That's the token rows x entering the router." Reveal: "`(2, 5, 8)`: 2 batches × 5 tokens × 8 expert scores. `top2` and `gates` then become `(2, 5, 2)`." **Build notes:** S1.2 `shapes.py`; output `(2, 5, 64) ... (2, 5, 2)` / `[1 2] [0.552 0.448]`. Numbers: B=2,T=5,d=64,E=8,k=2; Wr 512 params; seed 0. Hand-drawn: tag strings with knots, wind squiggles, red pencil ring on last axis 2, margin "Wr is only 64×8 = 512 numbers". Avoid: drawing 64 cells, confusing `(T,k)` with `(T,E)`, parcel/conveyor. Hints: state `{active:number, single:boolean}`; `ShapeTag` tones plain/blue/mint; CSS flex wrap; no box-inside-box.
- **1.3 Blueprint · "Tiny Mixtral, 255,296 numbers."** **Scene & layout:** workbench flat-lay: tied cloth bundles with tags (`emb 16,384`, `untied head 16,384`, `final norm 64`, per layer `attention 12,288`, `router 512`, `norms 128`, `8 experts × 12,288 = 98,304`) and a kitchen scale readout 255,296; toggle "Installed / Woke by one token" updates scale to 107,840 and dims sleeping bundles (text labels, not colour-only); small pencil route strip "6 lessons →" listing the journey (Switchboard→Tokens→…→One page) as plain margin words not a card grid. At 608: bundles around scale + route in margin; 350: 2-column parts; 280: labelled list with scale above. **Motion/static:** needle settles ≤400ms; reduced motion static needle at active value. **Interaction & states:** tap each bundle (button, `aria-pressed`) to add it to or remove it from the pan; the scale recomputes the current mode's sum (with all bundles in: installed 255,296, active 107,840); toggle installed/active switches the readout and dims sleeping bundles; readout includes `aria-live`. **Check (scale-ticket numeric flap):** the three numbers hide under a fold on the scale's paper ticket; lift one flap to choose. Prompt "One layer has 8 experts, 12,288 parameters each. How many expert parameters in Tiny Mixtral's 2 layers?" choices `196,608` ✓ / `98,304` / `24,576`. Nudge 98,304: "That's one layer's experts (8 × 12,288)." Nudge 24,576: "That's only the two experts one token wakes per layer (2 × 12,288)." Reveal: "196,608 = 2 layers × 8 experts × 12,288. Add shared parts and embeddings for 255,296 installed; only 107,840 wake." **Build notes:** S1.3 `count_tiny.py`; output `111232 255296 107840 42.2%`. Numbers: canon table Tiny config & arithmetic; ratio 2.37×. Hand-drawn: scale needle, bundle tags "8 × 12,288", pencil "2.37×", margin "same SIZE bench twice". Avoid: exploded blueprint, dial bench (6.2), 32k vocab for tiny. Hints: state `{mode:'installed'|'active', excluded:string[]}` (tap a bundle to exclude/include it; included bundles sum in the current mode); use `TINY`; simple SVG scale or CSS dial; no extra containers.

### Lesson 2 — One road, every token (tab "Shared road")
Story: before routing, every token gets a shared vector, is cleaned by RMSNorm, marked by RoPE, and read by grouped causal attention — the dense shared road.

- **2.0 Tickets · "Every token boards with a vector."** **Scene & layout:** rack of 12 numbered rubber stamps (rows of 8 numbers each = 96 params) and three ticket stubs `[3, 7, 3]`; tapping a stub presses its stamp onto a strip; stubs 0 and 2 show identical 8-number rows from a small illustrative 12×8 table; residual stream line begins to the right. At 608: rack left, tickets/strips right; 350: stack rack above strips; 280: 4 stamp rows + strips vertical; numeric labels everywhere. **Motion/static:** ink stamp lands with 200ms press; reduced motion instant. **Interaction & states:** tap token stub or "Stamp all" → each selected id highlights its row in the table and prints its 8 numbers; live region "id 3 → row 3, 8 numbers; ids shape (3, 8)"; toggle "Show table" reveals the 12×8 numbers. **Check (claim-slip rubber stamps):** three ink-stamp answers wait on a tear-off claim slip; tap one to stamp the slip. Prompt "Token id 3 appears twice in `[3, 7, 3]`. After the embedding lookup, are its two rows identical?" Stamp choices "Yes — same id, same row" ✓ / "No — different seats, different rows" / "Only if positions match". Nudge No: "Position isn't added yet — lookup happens before RoPE." Nudge Only if positions: "RoPE comes later in the layer; the lookup table doesn't know seats." Reveal: "Yes. `x = emb[ids]` fetches row 3 twice: same 8 numbers, same vector; `np.allclose(x[0], x[2])` is True." **Build notes:** S2.0 `tickets.py`; labels; output `(12, 8) (3, 8) 96` / `True`. Numbers: toy 12×8=96; real embedding 32,000×4,096=131,072,000; untied head same; tiny emb 256×64=16,384; d=64. Hand-drawn: ink smudge on stamp 3, two identical strips with pencil ticks on all 8 numbers, margin "32000 × 4096 = 131,072,000". Avoid: card catalog, cloakroom, tied head, "meaning" overclaim, stamping positions. Hints: state `{activeStub:number, showTable:boolean}`; deterministic 12×8 array hardcoded or formula; no Slider.
- **2.1 RMSNorm · "Same clean ruler before each stop."** **Scene & layout:** practice amp with two output spikes/numbers for x = [3,4], a GAIN knob (γ 0.5–2.0), a HUM-CANCEL footswitch (= LayerNorm's centring), input chips `[3,4]`, `[3,-4]`, `[1,1]`; live readouts RMS, mean, output pair; footnote "eps 1e-5". At 608: amp left, live numbers & number-line strip right; 350: stacked; 280: controls full-width with readouts below. **Motion/static:** VU needle eases ≤300ms; reduced motion static needle + same values. **Interaction & states:** chip selection/hum toggle/γ slider update immediately; RMSNorm mode: `x / sqrt(mean(x²)+eps)*γ`; LayerNorm mode: subtract mean first; announcements via aria-live: "RMSNorm: [0.85, 1.13], RMS 3.5355". Canonical state: `[3, 4]`, hum off, γ=1. Keyboard: native range arrows for γ, buttons for input chips, `Toggle` for hum cancel; focus ring visible. **Check (amp output A/B jacks):** the two answers are labelled output jacks on the amp's back panel; tap a jack to plug in the probe. Prompt "For `x = [3, 4]`, γ = 1, eps = 1e-5, which pair is the RMSNorm output?" Jack labels `[0.85, 1.13]` ✓ / `[-1.00, 1.00]`. Nudge `[-1.00, 1.00]`: "That's LayerNorm: it subtracts the mean (3.5) first. RMSNorm never centres." Reveal: "`[0.85, 1.13]`: divide by RMS = √((9+16)/2 + 1e-5) ≈ 3.5355, keeping both values positive. LayerNorm would give [-1.00, 1.00]." **Build notes:** S2.1 `rmsnorm.py`; output `rms 3.5355` / `RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]` (the snippet prints 1 dp for LayerNorm; jacks use 2-dp `[-1.00, 1.00]` to match `[0.85, 1.13]`). Numbers: shown variants `[3,-4]` → RMSNorm [0.85, -1.13], LayerNorm [1.00, -1.00]; `[1,1]` → RMSNorm [1,1], LayerNorm [0,0]; γ=2 on `[3,4]` → [1.70, 2.26] (1.697, 2.263; label 2 dp). Real: eps 1e-5, 2 norms/layer + final, 2×4096 per layer, final 4096. Hand-drawn: footswitch tag HUM CANCEL, pencil "no mean here", gain tick ×1, stamp "eps 1e-5". Avoid: ruler/wobbly bars, sample-std 0.707 claim, saying RMSNorm subtracts mean. Hints: state `{x:number[], centre:boolean, gamma:number}`; keep formula in TS pure function; `Toggle` + `Slider` + chip buttons; canvas-free CSS/SVG.
- **2.2 RoPE · "Rotate by seat number."** **Scene & layout:** brass surveyor's compass with two hinged arms (Q at seat qPos, K at seat kPos) around one pin; pair selector 0/1; base toggle 10,000 / 1,000,000; two sliders seats 0–15 (defaults Q=1, K=6); dot-product readout; small formula strip `angle = pos × base^(−2·pair/dim)`; vector values q=[1,0], k=[0.6,0.8]. At 608: compass + sliders side by side; 350: stacked; 280: sliders full width, compass 160px. **Motion/static:** arms rotate smoothly ≤250ms only under no-preference; reduced motion snaps to new angle. **Interaction & states:** moving sliders recomputes arms and dot product; pair 0 has step angle 1 rad/seat (base irrelevant); pair 1 base 10k step 0.3162 rad vs 1M step 0.1778 rad; fixed values: rotate 0.5 → [0.878, 0.479]; gap 5 (1,6) and (4,9) → 0.9373; gap 7 (1,8) → -0.0732; aria-live readout; add 1-step −/+ buttons beside each seat slider as a tap fallback (visible at ≤280px). **Check (compass margin claim):** three pencil claims are written in the margin beside the compass; tap one to circle it. Prompt "Query sits at seat 1, key at seat 6. Slide both forward +3 seats. What happens to their dot product?" Options "Unchanged — 0.9373" ✓ / "It changes — both rotate faster" / "It doubles". Nudge changes: "Both arms turn further, but by the same amount: only the gap (5 seats) matters." Nudge doubles: "Rotation preserves length; the dot product depends on the angle between the arms, not their seat numbers." Reveal: "Unchanged: gap 5 gives 0.9373 for seats (1, 6) and (4, 9). Gap 7 gives -0.0732." **Build notes:** S2.2 `rope.py`; labels; output `rotate 0.5: [0.878, 0.479]` / `0.9373 0.9373 -0.0732`. Numbers: config rope_theta 1,000,000; real head_dim 128 → 64 pairs; tiny head_dim 16 in snippet; Q/K only, never V. Hand-drawn: degree arcs, pencil "both +3 → gap stays 5", brass plate with angle formula, stamp "no position added". Avoid: seat-ticket stamp, turntable, added position vector. Hints: state `{qPos,kPos,pair,base}`; compute directly in TS; reuse `Slider` twice; SVG compass with aria-hidden and numeric readouts.
- **2.3 GQA · "Eight key-value heads, thirty-two queries."** **Scene & layout:** 8 shared paint tins labelled KV 0–7, each with 4 numbered brushes (query heads Q0–Q31) in a rack; tiny toggle "Tiny (4 Q / 2 KV)" / "Real (32 Q / 8 KV)" and wiring toggle "GQA / MHA (own tin per brush)"; readout params & KV cache/token. At 608: tin row with brush groups + numbers panel; 350: 2 rows of tins; 280: 8-row labelled list with brush numbers; never tiny unlabelled dots. **Motion/static:** selected tin ring appears instantly; reduced motion same; no auto spin. **Interaction & states:** tap a brush (button) → highlights tin and shows "Q3 → KV1 (group 4)"; toggle wiring GQA ↔ MHA updates counts: real GQA K/V params 4,194,304 each, attention total 41,943,040, KV/token 128 KiB; MHA 32 KV heads makes K/V 4× bigger (16,777,216 each), lifts attention total to 67,108,864, and raises KV/token to 512 KiB; tiny 4/2 heads, attention 12,288; live region announces selection & totals. **Check (tin-lid number stamps):** three number stamps `4` / `8` / `32` sit beside the paint tins; press one onto the blank tin lid. Prompt "In Mixtral 8x7B, how many query heads read each KV head?" Stamp choices `4` ✓ / `8` / `32`. Nudge 8: "8 is the number of KV heads. Queries outnumber them." Nudge 32: "That's all the query heads; divide by the 8 KV heads." Reveal: "4 query heads share each of the 8 KV heads (32 ÷ 8 = 4). Tiny Mixtral: 4 queries share 2 KV heads (2 each)." **Build notes:** S2.3 `gqa.py`; labels; output shapes `(5, 4, 16) (4, 5, 5) (5, 4, 16)` and four rows `[1.0 ×5]`. Numbers: canon real/tiny attention & KV arithmetic; 4,096 B/layer/token × 32 = 131,072 B. Hand-drawn: string tying 4 handles to tin 3, pencil "K & V stored once per group", margin tag "128 KiB/token", crossed-out "4× cache for MHA". Avoid: four reading lamps, radio patch bay, per-head KV copies, MQA claim. Hints: state `{mode:'tiny'|'real', wiring:'gqa'|'mha', activeHead:number}`; render CSS grid with labelled buttons; no canvas; use `TINY`/`MIXTRAL_8X7B`.

### Lesson 3 — Pick two, weigh them (tab "The router")
Story: each expert is a SwiGLU block; the router scores all 8, keeps the top 2, softmaxes them, and blends their edits; then we write the sparse layer in NumPy.

- **3.0 Expert · "One SwiGLU bench, eight copies."** **Scene & layout:** a flour mill: two hoppers (GATE with curved SiLU chute, UP) feed a mixing trough where they multiply elementwise, then one millstone (DOWN) returns 64 numbers; slab shapes `(5,64) → (5,64)` through each side; a multiplier stamp "×8 copies per layer = 98,304" with per-bench 12,288 tag. At 608: full mill left→right + copy stamp; 350: two rows; 280: vertical flow with labels; no unlabelled icon-only. **Motion/static:** grain/flow dashes move ≤400ms only under no-preference; reduced motion static flow labels. **Interaction & states:** tap each station button GATE / UP / DOWN (or "Send the batch") → highlights its matmul/silu/⊗/matmul stage and shows shape `(5,64)` + param count 4,096; final readout `(5,64)`, 12,288; copy toggle "1 bench / 8 benches" sets total 12,288 ↔ 98,304; live region announces active station. **Check (copy-stamp target):** the "×8" copy stamp hovers over three hanging part tags (SwiGLU expert / GQA attention / router); tap the tag to stamp it. Prompt "Which piece is copied 8 times in every Mixtral layer?" Tag options "SwiGLU feed-forward expert" ✓ / "GQA attention block" / "Router matrix". Nudge GQA: "Attention stays shared — one GQA block per layer." Nudge Router: "One tiny router per layer (64×8 in Tiny) feeds all eight experts." Reveal: "The SwiGLU expert: gate (SiLU), up, down — 12,288 params each in Tiny, 176,160,768 each in real Mixtral, eight per layer." **Build notes:** S3.0 `expert.py`; labels; output `(5, 64) 12288`. Numbers: T=5,d=64,h=64; 64×64=4,096 each; ×3=12,288; ×8=98,304; real 3×4096×14336=176,160,768, ×8=1,409,286,144/layer; hidden_act silu; no biases. Hand-drawn: dotted ⊗ cross over hoppers, chalk "8 × 12,288 = 98,304", SiLU notch label, stamp "no bias". Avoid: GELU/ReLU curve & dimmer bank, three-channel mixing desk, book press/valve; don't call expert a model. Hints: state `{active:'gate'|'up'|'down'|null, copies:1|8}`; CSS grid mill; buttons not drag; reuse `ShapeTag`.
- **3.1 Router · "Eight scores, two winners."** **Scene & layout:** auction board: 8 bid slips on a wire with canonical logits; top-2 slips move into a "winner's purse" showing split `0.622 | 0.378`; an alternate grey-pencil path "All-8 first" shows `[0.360, 0.218]` with a bracket "sum 0.578 — not Mixtral"; full softmax values available on a tap of "Show all 8 softmax". At 608: board + purse side by side; 350: stacked; 280: 8 score rows + purse below; numeric labels only. **Motion/static:** slips slide ≤300ms under no-preference; reduced motion instant placement. **Interaction & states:** initial state is top-2 mode with slips 0 and 2 selected and the purse reading 0.622 | 0.378. Tap slips to nominate up to two (buttons, `aria-pressed`; a third replaces the oldest) or press "Keep top 2" to reset [0,2]; in top-2 mode the purse shows softmax over the nominated pair. Toggle "All-8 first (compare)" swaps to full-8 softmax mode, highlights `[0.360, 0.218]`, and shows sum 0.578 in handwriting with the note "weights don't sum to 1 — not what Mixtral does"; readout `aria-live="polite"`: "Top-2 softmax: 0.622 and 0.378, sum 1.0." Keyboard: buttons + Space/Enter. **Check (purse-slip gate pick):** three torn bid slips show `0.731` / `0.881` / `0.500`; drop one into the winner's purse. Prompt "Top-2 logits are 2.0 and 1.0. After softmax over only those two, what gate does the 2.0 expert get?" Slip choices `0.731` ✓ / `0.881` / `0.500`. Nudge 0.881: "That's e²/(e²+e⁰) — the weight if the other logit were 0. Here the gap is 1.0." Nudge 0.500: "Only if the two logits tied. Softmax gives the larger score more than half." Reveal: "0.731 = e² / (e² + e¹) = e / (e + 1). Softmax over only the top two renormalizes their weights to sum to 1." **Build notes:** S3.1 `router.py`; labels; output 4 lines above. Numbers: canon router vector; full 8-way [0.36,0.066,0.218,0.033,0.108,0.146,0.02,0.049]; picked sum 0.578; softmax(2,0)=0.881, softmax(2,1)=0.731; router 64×8=512 tiny, 4096×8=32,768 real. Hand-drawn: star on slips 0 & 2, purse split 62/38 as decimals 0.622/0.378, dashed pencil cross over 0.578 path, arrow token→8 scores. Avoid: showing full softmax as correct, auction drums/raffle/samplers, topic-routing claim. Hints: state `{picked:number[], mode:'top2'|'all8'}`; use `ROUTER` and `softmax`; chips are buttons; no Slider.
- **3.2 Blend · "Two answers, weighted and added."** **Scene & layout:** two honey jars E0 (vector `[1.2, -0.4, 0.7, 0.3]`) and E2 (`[-0.6, 0.8, 0.2, -0.5]`) tipped into one measuring jug; weights chalked on jar lips `0.6225 / 0.3775` driven by a g0 slider (0–1, g1 = 1 − g0) with button "Reset to router gates"; jug shows blend `[0.5205, 0.053, 0.5112, -0.002]`; a second line shows residual `[0.5, 0.5, -0.5, -0.5]` added to the stream `[1.02, 0.553, 0.011, -0.502]`; toggles "Straight add (unweighted)" and "Add residual". At 608: tins + jug + stream line; 350: stacked; 280: numeric rows full-width; labels E0/E2 always present. **Motion/static:** pour level changes animate ≤300ms only under no-preference; reduced motion instant. **Interaction & states:** slider g0 updates g1 & blend live (4 dp); straight-add toggle shows `[0.6, 0.4, 0.9, -0.2]` with note "sums to 1? no — not a mix"; residual toggle adds/subtracts; readout aria-live; keyboard: native range arrows, toggles buttons. **Check (jug-reading pick):** three chalk readings sit beside the measuring jug; circle one. Prompt "The router gives expert 0 a weight of 0.622. What weight does expert 2 get?" Readings `0.378` ✓ / `0.622` / `0.500`. Nudge 0.622: "That's expert 0's share. The two chosen gates must add to 1." Nudge 0.500: "Only if the router were indifferent." Reveal: "g2 = 1 − 0.622 = 0.378. Softmax over the top two gives [0.622, 0.378], summing to 1." **Build notes:** S3.2 `blend.py`; labels; output 4 lines above. Numbers: gate 4dp 0.6225/0.3775; blend & residual verified; 64 numbers in real tiny inner row, first 4 shown; straight add not convex. Hand-drawn: tilt arcs on honey jars 62%/38%, pencil tallies in jug, "edit lands on stream" plus arrow, crossed-out straight-add note. Avoid: faders/mixing desk/dimmers, full-softmax weights, colour-only distinction. Hints: state `{g0:number, straight:boolean, residual:boolean}`; compute arrays inline; reuse `Slider` + `Toggle`; code block shows output.
- **3.3 In NumPy · "Top-2 routing, line by line."** **Scene & layout:** a sorting bench with 8 expert bins (0–7) on the right and a code slip on the left; tokens 0–3 rows sit on a tray; pressing "Step" highlights one line (pencil underline, not a separate code-card) and moves token weights into bins (token 0 weights `[0, 0.465, 0.535, 0, 0, 0, 0, 0]`, top2 `[[2,1],[5,6],[5,4],[2,1]]`, gate sums 1.0, y[0] 8 numbers). Selector `k = 1 / 2 / 4` chips sit beside the bench. At 608: code left 55%, bins right 45%; 350: stacked; 280: code scrolls horizontally inside CodeBlock only, bins 2×4 below. **Motion/static:** step highlight instant or ≤200ms; reduced motion static state with Step fully usable; no autoplay. **Interaction & states:** buttons "Step", "Back", "Reset" step through: score logits → top-2 argsort → softmax chosen → zero y → per-expert loop (rows, silu*up, down, weighted scatter) → return; `activeLine` on `CodeBlock` (no onLineClick needed); k selector reruns with exact values (k=1 top0 [2], gates0 [1.0]; k=2 default S3.3 values top0 [2,1], gates0 [0.535, 0.465]; k=4 top0 [2,1,7,3], gates0 [0.296, 0.257, 0.230, 0.217]; all rows still sum to 1.0); live region announces step & shapes. Keyboard: buttons; code not the only way to see state. **Check (tap-to-order four step strips):** four torn step strips lie under the sorting bench; tap them in run order. Prompt "Tap the four strips in the order `moe_layer` runs." Strips: "blend & scatter", "score all 8", "softmax the chosen 2", "pick top-2". Tap puts strip in numbered sequence; tap placed strip returns it. Correct: score all 8 → pick top-2 → softmax the chosen 2 → blend & scatter. Nudges: wrong first "Start where a token meets the router matrix Wr."; wrong second after score "Scores come first; then choose the two largest."; wrong after top-2 "Now turn only those two scores into weights that sum to 1." Reveal: "score → pick top-2 → softmax chosen 2 → blend & scatter: `x @ Wr`, `argsort(...)[:, :k]`, softmax on `take_along_axis`, then expert rows weighted and added into `y`." **Build notes:** S3.3 `moe_layer.py`; labels; output 5 lines above. Numbers: T=4,d=8,h=16,E=8,k=2; top2/gates/weights/y exact; toy matrices deterministic trig (not trained); unchosen slots 0; return `y, logits, top2, gates`; real shapes note Wr `(4096,8)`, Wgu `(8,2,4096,14336)`, Wd `(8,14336,4096)`. Hand-drawn: pencil bracket around `[:, :k]`, tiny 8-slot weight row with only slots 1,2 filled, stamp "rows sum to 1", arrow from `for e` loop into bins. Avoid: code-line walker + bug toggles, magnifier/microscope, split-flap board, saying top2 are probabilities. Hints: state `{step:number, k:number, order:string[]}`; code string must match S3.3 verbatim; use `CodeBlock` `highlightLines` + `activeLine`; output caption below.

### Lesson 4 — Dispatch, balance, stack (tab "Load & stack")
Story: batches split tokens into expert queues; aux loss keeps benches from starving; a layer stacks shared GQA attention and routed experts; six tokens climb through Tiny Mixtral to next-token odds.

- **4.0 Dispatch · "Many tokens, eight queues."** **Scene & layout:** market stall table with 8 numbered wicker baskets (0–7) and 4 token slips from S4.0 logits; pressing "Group" moves top-2 pairs into baskets: `[[0,2],[0,3],[2,5],[0,2]]`, counts `[3,0,3,1,0,1,0,0]` sum 8; tapping a non-empty basket (e.g. basket 0) highlights its 3 tokens and notes "1 pass on 3 rows"; "Scatter back" returns tokens. At 608: token tray left, 8 baskets right; 350: stacked; 280: basket grid 2 columns with counts; numbers on every basket. **Motion/static:** token slips move ≤350ms under no-preference; reduced motion jumps to final placement with same highlights. **Interaction & states:** one Step button whose label advances "Group" → "Scatter back" → "Reset" (stage tokens → grouped → scattered → tokens); buttons per basket; live region announces counts; keyboard: all buttons; no drag. **Check (tap-busiest basket mini simulation):** eight more token slips land beside the baskets, one per pair below; tap the basket that ends up busiest. Prompt "Eight tokens route in two batches of 4. Tap the busiest basket." Show 8 pairs: token 0 (0,2), 1 (0,3), 2 (2,5), 3 (0,2), 4 (5,7), 5 (0,5), 6 (2,3), 7 (0,7). Correct basket expert 0 (5). Nudge for 2: "Close: expert 2 has 4 assignments. Trace expert 0 across all eight tokens." Nudge for 5: "Expert 5 has 3 assignments; keep counting expert 0." Nudge other: "Count each pair for that basket again — the leader gets 5 of the 16 assignments." Reveal: "Expert 0 is busiest with 5 assignments (tokens 0, 1, 3, 5, 7). Full counts: [5, 0, 4, 2, 0, 3, 0, 2], sum 16." **Build notes:** S4.0 `dispatch.py`; labels; output `[[0,2],[0,3],[2,5],[0,2]]` / `[3,0,3,1,0,1,0,0] sum 8`. Numbers: canon 4-token counts & 8-token check counts verified; real 8 experts, top-2; paper notes experts vary per timestep & routing overhead. Hand-drawn: tally strokes in baskets, pencil "3 tokens → 1 pass", crossed-out "run all 8 every time", arrow scatter back. Avoid: conveyor/post-office sorting tray/cue strip; routing once per batch instead of per token; animated flying slips without reduced-motion static. Hints: state `{stage:'tokens'|'grouped'|'scattered', selectedBasket:number|null}`; hardcode logits/top2 checks; use `CodeBlock`; CSS grid baskets.
- **4.1 Balance · "Avoid the crowded bench."** **Scene & layout:** canteen row of 8 benches (0–7) with 24 stick-figure tokens; a BIAS slider (stops 0, 0.25, 0.5, 0.75, 1.0) adds a pull toward expert 0; live counts, histogram, an aux-loss gauge (its check ticks read 1.0 / 0.125 / 8.0), and toggle "Show pull arrows". Exact states: bias 0 → counts `[6×8]`, f 0.125 each, P 0.125 each, aux 1.0; bias 0.25 → same counts & aux 1.0, P0 0.326; bias 0.5 → counts `[24,6,3,3,3,3,3,3]`, f `[0.5,0.125,0.062×6]`, aux 2.725; bias 0.75 → same counts, aux 3.564; bias 1.0 → same counts, aux 3.889. At 608: benches row + math panel; 350: benches 2×4 + panel below; 280: stacked bars with counts; no tiny unlabelled dots. **Motion/static:** arrows slide ≤300ms under no-preference; reduced motion arrows static; all values shown as text. **Interaction & states:** `Slider` (step 0.25) and stop buttons update counts/aux live; aria-live "Aux loss 2.725 at bias 0.5"; keyboard arrows on range; tap stops; no drag. **Check (aux-gauge tick pick):** three tick marks on the gauge face read `1.0` / `0.125` / `8.0`; set the needle to one. Prompt "With 8 experts routing perfectly evenly, what does the aux loss equal?" Ticks `1.0` ✓ / `0.125` / `8.0`. Nudge 0.125: "0.125 = 1/8 is each expert's share f. Now sum f·P across all 8 experts and multiply by E." Nudge 8.0: "8 is E, the number of experts. Multiply by Σ f·P, which is 1/8 here." Reveal: "1.0: f = 1/8 and P = 1/8 for every expert, so E·Σ f·P = 8 × 8 × (1/64) = 1.0. Uneven routing pushes it above 1." **Build notes:** S4.1 `balance.py`; labels; output `balanced: 1.0`, `stuck:    3.703`, `mixed:    2.07` (3 spaces after colon preserved). Numbers: formula `E·Σ f·P` with f hard counts/top2.size and P mean full router softmax; balanced 1.0, stuck 3.703, mixed 2.07; embed the exact 5-stop bias state table above as a typed const (no RNG; if recomputed, use zero logits, 2.0/1.6 cycling per token, and `L[:,0] += 6*bias`, matching to 3 dp); HF aux option, config 0.02/default 0.001, paper silent. Hand-drawn: spilling tally by bench 0, empty benches marked "starving", supervisor arrow to empty benches, margin "paper doesn't say if Mixtral used this". Avoid: saying Mixtral used aux; console/kiln/percolator; f vs P mix-up; "Wrong". Hints: state `{bias:number, showArrows:boolean}`; use `Slider` step 0.25, `CodeBlock`; keep formula visible in TS comment.
- **4.2 Stack · "Attention, then the switchboard — twice."** **Scene & layout:** two-storey switch house (ground floor GQA ATTENTION, first floor ROUTER + 2 OF 8 EXPERTS) with six tappable chain nodes: RMSNorm → GQA attention → Add → RMSNorm → Router + 2 experts → Add; each node opens a one-line job + shape; side table toggle "Tiny (2 layers)" / "Real (32 layers)" shows per-layer and stack numbers: tiny shared 12,928, experts 98,304, layer 111,232, total 255,296; real shared 41,984,000, experts 1,409,286,144, layer 1,451,270,144, 32 layers 46,440,644,608, total 46,702,792,704; "×2 / ×32" stamps. At 608: chain vertical + param table right; 350: chain + table below; 280: nodes stack full-width, table rows wrap. **Motion/static:** node highlight instant; reduced motion static selected node default = RMSNorm. **Interaction & states:** tap a chain node (button, `aria-pressed`) to select it (single selection; default RMSNorm); its one-line job and shape appear. Tiny/Real toggle updates the number table and ×2/×32 stamps; residual adds are drawn as returning arrows labelled "add to stream" (not conveyor); live region announces node info; keyboard buttons. **Check (switch-house inspection blanks):** three count labels sit under the elevation's blank "RMSNorms per layer"; tick one. Prompt "How many RMSNorms sit inside one Mixtral layer?" Labels `2 per layer (+ 1 final)` ✓ / `1 per layer` / `8 per layer`. Nudge 1: "One guards attention and one guards the expert block." Nudge 8: "The 8 experts share the sublayer's norm; they don't each get one." Reveal: "2 per layer — one before GQA attention, one before the routed expert block — plus 1 final norm before the untied head." **Build notes:** S4.2 `stack.py`; labels; output 4 lines above. Numbers: canon arithmetic; real attention 41,943,040 + router 32,768 + norms 8,192 = shared 41,984,000; emb/head 131,072,000 each + final 4,096; pre-norm only (not post-LN); paper says attention/embeddings/norms shared. Hand-drawn: bracket showing two residual adds, "×2"/"×32" pencil stamps, cutaway router feeding 2 of 8, arrow back to stream. Avoid: postcard/bypass conveyor/rope/book press, post-LN, router only once for stack, config dial bench. Hints: state `{activeNode:string, tiny:boolean}`; use `Toggle` (offText "Tiny (2 layers)", onText "Real (32 layers)"); `ShapeTag`/`Py`; small table is fine at 280 if it wraps; no Slider.
- **4.3 Dry Run · "A prompt takes the back stairs."** **Scene & layout:** narrow back staircase with 6 token landings: `<s>`, `▁the`, `▁train`, `▁pulled`, `▁into`, `▁the` (seat 0 BOS; slices shown as whole pieces for readability; note add_bos_token true) climbing two floors (Layer 1, Layer 2), then top odds board with 6 candidate bars from CANONICAL. Each floor has 8 doors, 2 open per token. Route table (lane 1 / lane 2, gates): `<s>` [0,2] .62/.38 → [5,1] .57/.43; `▁the`(1) [4,6] .66/.34 → [2,0] .58/.42; `▁train` [1,3] .71/.29 → [6,4] .55/.45; `▁pulled` [7,5] .61/.39 → [7,5] .53/.47; `▁into` [2,4] .68/.32 → [3,1] .60/.40; `▁the`(5) [0,6] .59/.41 → [4,2] .64/.36. Only `▁pulled` repeats pair {5,7}. At 608: stairs + route table right; 350: token columns wrap 3×2; 280: six token buttons vertical, selected token's two floors and odds shown below; odds board bars 100% width with numbers. **Motion/static:** "Step" reveals floor 1 routes then floor 2 then odds (stagger ≤300ms under no-preference); reduced motion reveals instantly on step click; all values always readable; no autoplay. **Interaction & states:** a single "Step" button advances stage 0 → 1 → 2 → 3 (Layer 1 routes → Layer 2 routes → next-token odds) and "Reset" returns to 0; stage labels name the current floor. Tapping a token column (button, `aria-pressed`) lights its two floors and gates, aria-live "▁pulled: floor 1 experts 7 and 5, 0.61/0.39; floor 2 experts 7 and 5, 0.53/0.47"; the token stays selected across stages. Tapping an odds bar announces candidate + prob; top " station" 0.442 with star. Keyboard buttons. **Check (find-the-repeat token on stairs):** prompt "Tap the one token whose expert pair repeats on both floors." Correct `▁pulled` (index 3). Nudge `<s>`: "`<s>` picks {0,2} then {5,1} — no match." Nudge `▁the` (either): "Each `▁the` changes pairs between floors." Nudge `▁train`: "{1,3} on floor 1, {6,4} on floor 2." Nudge `▁into`: "{2,4} then {3,1}." Reveal: "`▁pulled` keeps expert pair {5,7} on both floors (gates 0.61/0.39 then 0.53/0.47). Same pair, different layer weights." **Build notes:** S4.3 `dry_run.py`; labels; output `[0.442, 0.243, 0.147, 0.089, 0.054, 0.024]` / `' station' p = 0.442`. Numbers: canon candidate table, full precision probabilities, loss 0.816, ppl 2.26; route table above (all gates sum to 1; 6×2×2=24 expert visits; exactly one repeated pair); 6 seats = BOS + 5 pieces; tokenization is illustrative word-level, not real 32k ids. Hand-drawn: pencil arrows from landing doors to expert chips, circled {5,7}, star on " station" bar, margin "5 pieces + <s> = 6 seats". Avoid: control-room dashboard, microscope/cue strip/proof press; don't imply same expert pair shares weights across layers; gates must match canon 4dp rounding; no full-softmax gates. Hints: state `{stage:0|1|2|3, selectedToken:number|null, selectedCandidate:number|null}`; hardcode route table as const; `CodeBlock` output; CSS grid stairs; use `CANONICAL` for odds.

### Lesson 5 — Training the mixture (tab "Training mix")
Story: cross-entropy sends selective blame to chosen experts and gates; softmax's derivative nudges router taste; AdamW steps weights while load gauges watch; then a real Tiny Mixtral lab run plays.

- **5.0 Credit · "Blame only visits the chosen."** **Scene & layout:** a return ledger page: six candidate columns with canonical probs; 8 expert slots below; two target chips: " station" (index 0, default) and " harbor" (index 1); pressing "Pass credit back" fills dlogits `[-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]` for " station", gate split E0 0.622 / E2 0.378 on cords, zeros in slots 1,3,4,5,6,7. If " harbor" chosen, show `[0.442, -0.757, 0.147, 0.089, 0.054, 0.024]` (computed p − onehot(1); label "what if the target were harbor?"). At 608: ledger columns + expert slot row; 350: numbers wrap; 280: candidate rows with values + expert slots 2×4; never colour-only. **Motion/static:** arrows draw down ≤300ms under no-preference; reduced motion all rows/arrows static with same numbers. **Interaction & states:** pick target chip (buttons, `aria-pressed`); press "Pass credit back" sets returned state; a Reset button returns to target " station" and clears the returned state; readout/live region "dlogits for ' station': ...; E0 gets 0.622, E2 gets 0.378; others 0.000"; keyboard buttons. **Check (ledger-blank pick):** one expert slot on the return ledger is left blank; write one of the three pencil answers in it. Prompt "For one token, how much cross-entropy gradient reaches an unchosen expert?" Options "Zero" ✓ / "One" / "Its gate value". Nudge One: "A gate of 1 would mean the expert handled the whole output; unchosen means weight 0." Nudge Its gate value: "Unchosen experts have weight 0, so their gate share is 0. Only the two chosen gates (0.622, 0.378) carry blame." Reveal: "Zero. Only the two chosen experts and their gates get blame; on the correct target the logit gradient is p − onehot = [-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]." **Build notes:** S5.0 `credit.py`; labels; output 3 lines above. Numbers: canon probs/target/loss 0.816/ppl 2.26; `dlogits = p − onehot(0)` verified; gates 0.622459/0.377541 → 0.622/0.378; unchosen expert weights 0 so no gradient on this path; aux loss not part of this CE blame (see 5.2). Hand-drawn: minus-sign arrow to logit 0, big gate weights 0.622/0.378 on two cords, pencils zeros in six expert slots, margin "only 2 cords carry blame". Avoid: reverse conveyor, surprise-o-meter, hydraulic valve, MLM punch; saying unchosen router logits get zero from CE is true for this path — state clearly "from this token's CE"; no red X. Hints: state `{target:number, returned:boolean}`; compute p & dlogits in TS from CANONICAL.logits; use `CodeBlock`; buttons.
- **5.1 Gate grad · "Nudge the router's taste."** **Scene & layout:** tug-of-war knot on an S-curve track: two teams pull logits z0 (slider 0.5–4.0, default 2.1) and z2 (fixed 1.6); knot marks g0 = 0.6225; tangent triangle shows rise/run; live readouts g0, g2, dg0/dz0, dg0/dz2; toggle "Finite-difference check (ε=1e-5)" shows 0.235 matches. At 608: track left, numbers right; 350: stacked; 280: S-curve 100% width 140px tall, slider below; text labels with numeric values. **Motion/static:** knot moves ≤200ms under no-preference; reduced motion snaps; tangent static. **Interaction & states:** slider updates g = softmax2([z0, 1.6]) and derivatives `g0(1−g0)`, `−g0*g1` live (4 dp); button "Reset to 2.1"; finite diff toggle recomputes; live region announces g0 and slope; keyboard arrows + 1-step buttons for tap fallback. **Check (tangent-triangle slope reading):** three scratched rise/run readings sit beside the tangent triangle; circle one. Prompt "g = 0.622. How fast does g change when z0 rises slightly?" Readings `0.235` ✓ / `0.622` / `0.378`. Nudge 0.622: "That's the gate itself; the slope is smaller: g(1−g)." Nudge 0.378: "That's the other gate's value. Multiply g by (1−g), not take 1−g." Reveal: "0.235 = g(1−g) = 0.622 × 0.378. The cross-logit slope dg0/dz2 is −0.235." **Build notes:** S5.1 `gate_grad.py`; labels; output 3 lines above. Numbers: z [2.1,1.6]; softmax gates 0.6225/0.3775; g(1−g)=0.235 (finite diff 0.235); cross −0.235; max slope 0.25 at 0.5; unchosen logits get 0 gradient from CE (aux loss would add its own). Hand-drawn: S-curve chalk track, tangent triangle labelled rise/run, knot marked 0.622, small arrow "push hard logit down", note "unchosen: 0 from CE". Avoid: dimmers/organ pipes, hydraulic/smooth valve, claiming multi-class softmax Jacobian is diagonal only; no red X. Hints: state `{z0:number, showFinite:boolean}`; softmax2 in TS; `Slider` + `Toggle`; SVG S-curve + tangent line; `CodeBlock`.
- **5.2 Training · "Optimizer plus a load gauge."** **Scene & layout:** 8 graduated rain gauges (experts 0–7) under funnels with token counts, an AUX dial with stops off (0), 0.5, 1.0, a loss ticker showing TOTAL = CE + aux·weight, and a margin sticky note with AdamW one-step 0.50 → 0.3995. a Play button labelled "Run 10 steps" plus stage buttons "Step 0 / Step 5 / Step 10"; exact toy-run table (24 tokens, deterministic logits, lr 0.1, AdamW b1 0.9 b2 0.999 eps 1e-8, initial bias b=[1.5,1.0,0,…]):
  - aux 0: step 0 total 0.815, CE 0.815, aux 2.258, counts `[23,14,3,3,2,1,0,2]`; step 5 total 0.792, CE 0.792, aux 3.044, counts `[24,21,0,1,0,1,0,1]`; step 10 total 0.789, CE 0.789, aux 2.988, counts `[24,21,0,1,0,1,0,1]`.
  - aux 0.5: step 0 total 1.944 (CE 0.815, aux 2.258); step 5 total 1.670, CE 0.959, aux 1.423, counts `[16,11,6,5,4,3,1,2]`; step 10 total 1.645, CE 0.994, aux 1.303, counts `[15,9,5,5,4,5,3,2]`.
  - aux 1.0: step 0 total 3.073 (CE 0.815, aux 2.258); step 5 total 2.343, CE 0.985, aux 1.358, counts `[16,9,6,5,4,3,3,2]`; step 10 total 2.247, CE 1.157, aux 1.089, counts `[12,7,6,5,4,5,4,5]`.
  At 608: gauges left + dial & ticker right; 350: stacked; 280: 8 gauge rows with numbers + dial buttons. **Motion/static:** liquid levels ease ≤400ms only under no-preference; reduced motion jumps to selected step; "Run 10 steps" never auto-repeats. **Interaction & states:** pick aux stop (radio-like buttons with `aria-pressed`), press "Run 10 steps" → advances 0 → 5 → 10 under no-preference (never auto-repeats) or jumps straight to step 10 under reduced motion; stage buttons "Step 0 / Step 5 / Step 10" always work; live region announces totals/counts; keyboard buttons; no slider. **Check (gauge-panel knob pointer):** three labelled knobs on the gauge panel (Aux-loss weight / Learning rate / Top-k) at the right; point at one. Prompt "Which knob sets how hard the balancing loss pulls against cross-entropy?" Knobs "Aux-loss weight" ✓ / "Learning rate" / "Top-k". Nudge Learning rate: "Learning rate scales the size of every step, not the trade-off between the two losses." Nudge Top-k: "Top-k changes how many experts a token visits, not the weight of the aux term." Reveal: "The aux-loss weight (in HF Transformers: router_aux_loss_coef). The released Mixtral config lists 0.02 and the HF default is 0.001 — the paper doesn't say whether Mixtral used it." **Build notes:** S5.2 `train_step.py`; labels; output `w before: 0.5 -> after: 0.3995`, `aux balanced: 1.0`, `aux lopsided: 3.6`. Numbers: AdamW step verified (grad 0.8, lr 0.1, wd 0.01 → 0.3995); aux balanced 1.0, lopsided 3.6; trajectory table exact verified; all weights exist 46.7B but a token's gradient reaches only chosen experts; HF option details as canon. Hand-drawn: gauges with levels, dial marked 0 / 0.5 / 1.0 with pencil arrow "spreads load", margin note "weights all step; only chosen experts get blame", stamp "trade-off: CE vs aux". Avoid: hiker/two memo pads/clock, kiln LR schedule, percolator, claiming aux used, saying aux always lowers CE, no "Wrong". Hints: state `{aux:0|0.5|1.0, step:0|5|10, playing:boolean}`; trajectory table const in TSX; if "playing" use timeout only under no-preference else jump; `usePrefersReducedMotion`; `CodeBlock`; no extra dependencies.
- **5.3 Train · "Press play on Tiny Mixtral."** **Scene & layout:** station arrival board: unrolled paper banner shows sample text from checkpoints; chalk loss curve (from `loss_steps`) falling left→right with a dot; 8 platform indicator lamps/bars labelled expert 0–7 showing shares/counts from checkpoint `expert_load`; final next-token panel from `next_token` (top " station"). Scrubber across checkpoints + Play/Pause + "Reset" button; default view is the last checkpoint. At 608: curve left, banner right, lamps row across bottom, next-token strip; 350: stacked; 280: bars horizontal full-width with counts, curve 100% wide, banner wraps. **Motion/static:** the default selected checkpoint is the last one, so the final state is the static pose on load and under reduced motion (loses no information; all controls usable). Manual scrub and Reset work in every mode. Under normal motion, Play advances checkpoints every ~1200ms and stops at the last; if started from the last checkpoint it first jumps to checkpoint 0. Under reduced motion no timer runs: the Play button becomes "Step" and advances one checkpoint per press. `usePrefersReducedMotion` gates every timer and clears it on unmount. **Interaction & states:** `import tinyRun from "../../lab/tinyRun.json"`; state `index` runs over `checkpoints` (default `checkpoints.length - 1`); `Slider` scrubs `0..checkpoints.length - 1`, step 1 (valueText "step {step}"), with Play/Pause (or Step under reduced motion) and Reset (returns to last). Display `checkpoint.step`, `checkpoint.loss`, `checkpoint.sample`, and `checkpoint.expert_load` (counts + % of runtime sum; nonzero count); the chart plots all `loss_steps` with a dot at the selected checkpoint; toggle "Show final next-token odds" displays `next_token` bars (top " station"). Live region announces step/loss; keyboard uses native range arrows and buttons. Every lab value comes from the JSON. **Check (tap busiest platform bar, dynamic from JSON):** prompt "At the final checkpoint, tap the busiest platform (expert)." The 8 final bars are buttons labelled "Expert k, count n". Let `counts = tinyRun.expert_load`, `sum = counts.reduce((a, b) => a + b, 0)`, `maxCount = Math.max(...counts)`, and `leaders` = indices where `counts[i] === maxCount`. Fields: `{picked}` = tapped expert index, `{pickedCount}` = `counts[picked]`, `{busiest}` = the unique leader index or `leaders.join(" and ")` (e.g. "2 and 7"), `{count}` = `maxCount`, `{sum}` = runtime total, `{share}` = `(count / sum * 100).toFixed(1)`. On tap of `k`: if `counts[k] === maxCount` and `leaders.length === 1`, success `"Expert {busiest} leads with {count} of {sum} assignments ({share}%)."`; if `counts[k] === maxCount` and `leaders.length > 1`, success `"Experts {busiest} tie for busiest, each with {count} of {sum} assignments."`; if `counts[k] < maxCount`, nudge `"Expert {picked} has {pickedCount} assignments; the leader has {count}."` A "Show answer" button always reveals the matching success sentence (unique or tie) with `{share}` = `(maxCount / sum * 100).toFixed(1)`. Feedback and reveal announce via `aria-live="polite"`. Runtime fields only; never invent counts. **Build notes:** S5.3 `load_hist.py`; labels; output `[8, 2, 6, 4, 2, 5, 3, 2] sum 32` / `nonzero experts: 8 | busiest: 0 8` (toy histogram code pattern used on lab's `expert_load`; lab schema in this brief). Numbers: all run numbers come from `tinyRun.json` at runtime — the current file matches the schema (6 checkpoints, 73 loss points, `final_loss` 0.076482, final `expert_load` [526, 518, 466, 580, 495, 500, 509, 502], sum 4,096 = 1,024 tokens × 4, busiest expert 3; use these only as a sanity check, never hardcode them); fixed contract facts: config 255,296 / 107,840, prompt, candidates, final sentence, sum = batch tokens × 4, ≥ 6 nonzero, ≥ 40 loss points, ≥ 5 checkpoints; `scripts/tiny_mixtral_lab.py` rewrites the file. Hand-drawn: chalk loss curve with final dot, 8 platform lamps with counts, pencil underline under "station" in banner, stamp "loss ↓ / load spread". Avoid: tape recorder/timestamp strips, strip-chart trainer, exercise book, invented numbers, autoplay under reduced motion, hardcoding checkpoint counts; no "Wrong". Hints: state `{index:number, playing:boolean, showOdds:boolean, answered:boolean}`; guard `Array.isArray`, compute shares and leaders from runtime counts; use `Slider` for scrub, `Toggle` for odds, buttons for Play/Step/Reset/Show answer; `CodeBlock` output; if lab JSON shape differs, adapt & report.

### Lesson 6 — Serve the mixture (tab "Serve the mix")
Story: serving: only shared attention keeps a KV cache; batching fills expert stacks; scale to real 8x7B numbers and memory; fold the whole course onto one page.

- **6.0 KV cache · "Only the shared part gets cached."** **Scene & layout:** 32 cable spools (layers, drawn as 4×8 or 2×16 small spools, not individually labelled except tag "each spool 4,096 B/token") paying K/V wire onto one measuring tape; a context slider 0–32,768 (presets 0 / 1k / 8k / 32k, default 32,768) and single-select precision chips `bf16 / int8 / int4` (apply the same precision to weights and KV, approximate); big readouts: KV/token, total KV, weights, total in GB & GiB; expert panel says "Experts: 0 extra cache — attention is shared." Exact states: bf16 weights 93.4 GB, KV/token 128 KiB (131,072 B), at 32k KV 4.0 GiB (4.295 GB), total 97.7 GB (91.0 GiB); int8 weights 46.7 GB, KV/token 64 KiB, at 32k 2.0 GiB, total ≈48.9 GB; int4 weights 23.4 GB, KV/token 32 KiB, at 32k 1.0 GiB, total ≈24.4 GB; ignore scales/activations and say "approx". At 608: spools + tape + readouts side by side; 350: stacked; 280: spool grid 8×4 mini + readouts table; tape full-width; numbers always visible. **Motion/static:** tape extends/needle moves ≤300ms under no-preference; reduced motion snaps; static default 32k/bf16 full state. **Interaction & states:** slider + precision chips (buttons, `aria-pressed`) + preset buttons; live region announces "bf16, 32k: 131,072 B per token; total 97.7 GB, 91.0 GiB"; keyboard range arrows. **Check (spool-tag two-chip claim):** two tags tied to the spools read `No — attention is shared` and `Yes — 8 caches`; tap one. Prompt "Does each of Mixtral's 8 experts keep its own KV cache?" Tags "No — attention is shared" ✓ / "Yes — 8 caches". Nudge Yes: "Only attention reads the past; experts edit the current token's row, so they never store K or V." Reveal: "No — attention is shared. The cache lives in the 32 shared attention layers: 128 KiB per token in bf16, 4.0 GiB at 32k context." **Build notes:** S6.0 `memory.py`; labels; output 4 lines above. Numbers: canon memory block; weights bf16 93,405,585,408 B = 93.406 GB (86.99 GiB); KV/tok 131,072 B = 128 KiB; 32k = 4,294,967,296 B = 4.0 GiB = 4.295 GB; total 97,700,552,704 B = 97.7 GB (91.0 GiB); per-layer 4,096 B; int8/int4 approximate. Provenance config dims + arithmetic. Hand-drawn: spool sketch tag "4 KiB × 32 = 128 KiB", tape flag "4.0 GiB at 32,768", pencil `93.4 + 4.3 = 97.7 GB` and circled "91.0 GiB" separately, stamp "experts: no cache". Avoid: hold shelf/memory tray/pallet rack/bookmark pairs; mixing GB & GiB; saying only some layers cache; no red X. Hints: state `{ctx:number, precision:'bf16'|'int8'|'int4'}` (default 32768, 'bf16'); compute from `MIXTRAL_8X7B`; `Slider` min 0, max 32768, step 256 (32768 = 128 × 256, so presets land exactly), preset chips 0 / 1k / 8k / 32k, and precision chip buttons (`aria-pressed`); display GB and GiB labelled clearly; `CodeBlock`.
- **6.1 Batching · "Why a crowd makes sparse cheaper."** **Scene & layout:** 8 supermarket checkouts (experts 0–7) with baskets queued; batch-size slider 1–16 over first B tokens of the seeded S6.1 logits (seed 7); live basket counts, busiest lane stopwatch, note "all 46.7B weights still in memory; busiest queue sets the step time". Exact B counts (showing B=1,4,8,12,16): B1 `[0,1,0,0,0,0,0,1]` leaders 1,7 (1); B4 `[1,1,1,0,0,2,0,3]` busiest 7 (3); B8 `[1,3,4,0,1,3,1,3]` busiest 2 (4), quietest 3 (0); B12 `[2,3,7,1,1,4,2,4]` busiest 2 (7); B16 `[2,4,7,1,2,5,4,7]` busiest 2 & 7 tie (7), quietest 3 (1), sum 32. At 608: 8 checkout lanes in one row + clock; 350: 4×2 lanes; 280: 8 labelled rows with counts; slider full width. **Motion/static:** baskets pop ≤250ms under no-preference; reduced motion instant; static default B=16 showing tie honestly. **Interaction & states:** slider B 1–16 step 1 (default 16; native range + −/+ buttons for tap); counts recompute via seeded logits top-2 prefix; busiest leaders list shown (ties named, not just first argmax); live region announces counts & leaders; keyboard arrows/buttons. **Check (checkout leader-board pick):** three lane cards on the leader board at batch 8; pick the leading lane. Prompt "At batch size 8, which expert gets the longest queue?" Cards "Expert 2 — 4 loads" ✓ / "Expert 1 — 3 loads" / "Expert 3 — 0 loads". Nudge Expert 1: "Expert 1 has 3 loads; check expert 2." Nudge Expert 3: "Expert 3 has 0 loads at batch 8 — look at the bar heights." Reveal: "Expert 2 leads with 4 loads at batch size 8 (`[1, 3, 4, 0, 1, 3, 1, 3]`). At 16 tokens experts 2 and 7 tie at 7 loads each." **Build notes:** S6.1 `batching.py`; labels; output 3 lines above. Numbers: seeded logits/top2/counts verified (list counts above); 16-token top2 list in Hints; paper: faster inference at low batch sizes, higher throughput at large batch sizes, routing overhead; active params 12.9B is per-token compute not memory; memory holds all 46.7B weights. Hand-drawn: 8 checkout lanes with baskets, pencil circle around tied lanes 2 & 7 at B=16, stopwatch over busiest lane "sets the step time", margin "all 46.7B weights still in memory". Avoid: radio mixing-desk/scale, dial-a-bench, funnel/drip sampler, type-case; claiming equal load or active=memory; hiding the tie. Hints: state `{batch:number}` (default 16); hardcode the 16 verified top-2 pairs `[[7,1],[7,2],[7,5],[0,5],[2,5],[4,6],[1,2],[2,1],[3,2],[7,2],[2,6],[0,5],[7,1],[6,7],[6,4],[7,5]]` (equal to `np.argsort(-logits, axis=1)[:, :2]` from S6.1's `default_rng(7)`) and count prefixes for the selected B (no RNG in JS); label the scene "seeded sample"; `Slider` min 1 max 16 step 1 plus −/+ buttons; compute leaders with `counts.flatMap((n, i) => (n === Math.max(...counts) ? [i] : []))` so ties are all named; no timers or autoplay; `CodeBlock`.
- **6.2 Scale · "Dial up the real Mixtral."** **Scene & layout:** giant two-column hand-ruled tally sheet: TOTAL (all installed weights) vs ACTIVE (one token touches); Toggle "Tiny Mixtral / Mixtral 8x7B"; top-k `Slider` 1–4 step 1 with −/+ fallback buttons (Tiny locks k at 2; Real allows 1–4); readouts total, active, ratio, active share, expert share; at Real k=2 stamp "match: Mixtral 8x7B". Exact numbers: Tiny total 255,296 active 107,840 ratio 2.37 (42.2%); Real total 46,702,792,704 for every k; active k=1 7,242,780,672 (15.5%, ratio 6.45), k=2 12,879,925,248 (27.6%, ratio 3.63), k=3 18,517,069,824 (39.6%, ratio 2.52, +5,637,144,576 / +5.64B), k=4 24,154,214,400 (51.7%, ratio 1.93); experts total 45,097,156,608 (96.6%); non-expert 1,605,636,096; per-layer shared 41,984,000, per-expert 176,160,768, layer 1,451,270,144; emb/head 131,072,000 each, final norm 4,096. At 608: tally sheet left + controls right; 350: stacked; 280: controls wrap and stack, tally rows full width; numbers use commas consistently (format with locale-free manual commas). **Motion/static:** tally strokes fill ≤300ms under no-preference; reduced motion instant; static default Real k=2. **Interaction & states:** `Toggle` switches Tiny (k fixed at 2; slider disabled) and Real (k 1–4); `Slider` min 1 max 4 step 1 plus −/+ buttons updates active/ratio/share; total is invariant in k; live region announces total, active and ratio. **Check (tally-slip cause-effect pick):** three perforated tally slips show predicted effects; tear off one. Prompt "Raise top-k from 2 to 3. What happens to total and active parameters?" Slips "Total stays; active rises 5.64B" ✓ / "Both rise 5.64B" / "Active stays; total rises". Nudge Both: "Installed weights don't change when top-k changes; only more of them wake." Nudge Active stays: "Active is what one token touches — choosing 3 experts touches one more expert per layer." Reveal: "Total stays 46,702,792,704; active rises by 32 × 176,160,768 = 5,637,144,576 to 18,517,069,824 (k=3)." **Build notes:** S6.2 `moe_params.py`; labels; output 3 lines above. Numbers: canon parameter arithmetic; "8x7B" ≠ 56B; paper rounds 47B/13B; tied head would save 131,072,000 (not used). Hand-drawn: two-column tally blocks, k bookmark moving one expert stack from total to active, star stamp "3.63×", note "name says 8×7B; paper rounds 47B / 13B". Avoid: dial-a-config bench/radio, resizing table, type-case wall scale, saying active = 13B exactly, saying total changes with k, confusing params with GB. Hints: state `{mode:'tiny'|'real', k:1|2|3|4}` (Tiny locks k=2 and disables the k slider; Real allows 1–4); use `Toggle` (offText "Tiny Mixtral", onText "Mixtral 8x7B") and `Slider` min 1 max 4 step 1 plus −/+ buttons; derive numbers via pure functions in TS matching S6.2/S4.2 (`total` invariant in k); format big integers with manual commas (locale-free); `CodeBlock`.
- **6.3 One page · "Mixtral, on one page."** **Scene & layout:** fold-out signal-box wiring field guide (series signature, unique art): one continuous cord from prompt/token ticket at top-left → token pieces/stamps → embedding row → shared road (RMSNorm → RoPE+GQA causal attention → add) → fork: router scores 8 → top-2 gates 0.622/0.378 → two of 8 SwiGLU mill benches → blend → add → second landing (×2 tiny / ×32 real) → final RMSNorm → untied head → next-station odds board (" station" 0.442); margin column in pencil holds real numbers. 11 tappable numbered pins (buttons 36–44px; each pin button with aria-label "Hotspot 1: tokenizer") each reveals an exact one-line reminder in a margin note area (aria-live) and highlights its part; keyboard Tab/Enter/Space. Hotspot reminders (exact copy): 1 "Tokenizer: 32,000 SentencePiece pieces; Tiny lab uses 256 raw bytes."; 2 "Embedding: x = emb[ids]; shared by every token; 16,384 tiny / 131,072,000 real weights."; 3 "RMSNorm: divide by RMS, keep direction, scale by gain; eps 1e-5."; 4 "RoPE: rotate Q and K by seat × 1,000,000 base; relative gaps survive."; 5 "GQA: 32 queries share 8 KV heads (4 each); Tiny 4 share 2; causal mask."; 6 "Router: score 8, keep top 2, softmax only those two; gates sum to 1."; 7 "Experts: 8 SwiGLU benches per layer; 2 chosen; blend g0·E0 + g1·E2."; 8 "Residual: add attention's edit, then the blended expert edit, to the stream."; 9 "Stack: 2 tiny layers make a 255,296-param model; 32 real layers make 46.7B installed and 12.9B active."; 10 "Train: CE 0.816; dlogits = p − onehot; blame only chosen experts and gates; aux loss optional."; 11 "Serve: 128 KiB KV/token → 4.0 GiB at 32k; 93.4 GB bf16 weights; total 97.7 GB (91.0 GiB); batching fills queues." Six short hand-lettered labels (Caveat/Patrick Hand, each ≤8 words, not sentences of prose): "Shared attention. Sparse experts: 2 of 8."; "Top two scores. Softmax those two."; "Blend two edits. Add to stream."; "RMSNorm keeps direction. RoPE marks seat."; "46.7B installed. 12.9B awake."; "93.4 GB + 4.3 GB = 97.7 GB." (keep 91.0 GiB in the margin; never add GB to GiB). A static "you built it" checklist (seven non-interactive ticked labels, no inputs): "tokenized with SentencePiece pieces", "explained RMSNorm and RoPE", "routed top 2 of 8 experts", "wrote moe_layer in NumPy", "balanced and trained Tiny Mixtral", "scaled to 8x7B numbers", "measured KV cache and memory"; next steps: "train longer, compare k=1 vs k=3, try your own prompt, read Mixtral paper §5". At 608: fold-out poster full width with side margin notes; 350: poster reflows into vertical zig-zag wiring diagram, pins renumber in order; 280: one-column schematic with pins inline and reminder below; fold creases dashed; never page-scroll horizontally. **Motion/static:** no auto motion; pin highlight/underline fades ≤200ms under no-preference; reduced motion instant; static default = pin 1 selected with reminder visible; print-friendly. **Interaction & states:** tap a pin (real `<button>`, `aria-pressed`) → highlight its part and set the reminder; pins are reachable by Tab/Enter/Space in order, so no extra prev/next controls are needed; the seven checklist items are static ticked labels; live region announces the selected pin reminder. **Check:** none — no quiz in 6.3; the explorer + checklist is the closing beat. In the blueprint's "Check yourself" section write: "None — pin explorer + checklist close the course." **Build notes:** S6.3 `one_page.py`; labels; output 3 lines above. Numbers: all canon values (tiny/real params, active shares, gates, canonical probs 0.442, loss 0.816, ppl 2.26, weights 93.4 GB, KV 128 KiB/token, 4.0 GiB at 32k, total 97.7 GB / 91.0 GiB, experts 96.6%); paper §5: router favors syntax/token identity/position, no obvious domain specialization. Hand-drawn: continuous cord forking to 2 benches with weights on cords, pencil real numbers in margin, dashed fold creases "fold here", tape corners, "you built it" stamp. Avoid: GPT-2 block-grid poster/hotspot list, Llama lighthouse fold-out, BERT two-way manual, quiz, box-in-box framing, unreadable microtext at 280, mixing GB and GiB in the short label, any "TBD". Hints: build the poster as modular SVG/HTML with CSS grid/flex so 280 reflows (no fixed 608px image); pins are real `<button>` overlays or inline buttons; store `activePin` state; avoid 11 separate cards; render the recap in `CodeBlock bare`; put labels in HTML outside the SVG (or keep SVG text ≥ 13px and legible); check width 280 has no overflow.

## Blueprint format (exact headings; one file per lesson: `design/mixtral/lesson-N.md`)

```
# Lesson N — <lesson title>  (tab: "<lesson tab>")

**Promise:** exact one sentence from the metadata table.
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this lesson (distinct from other courses).
**Code thread:** files/functions/snippet IDs introduced and carried forward.
**Real result by the end:** what the learner has working.

## N.0 — <tab> · "<chapter title>"
- **Intro (one line, shown under the title):** exact words from metadata table.
- **Why this, now:** 1–2 sentences of plain-language motivation.
- **Main visual:** exact scene, objects, labels, layout at 608px and how it simplifies at 350px/280px; what animates and the static reduced-motion pose.
- **Interaction:** initial state, every control, state transitions, exact feedback/nudges/announcements, keyboard and tap fallbacks. Must match the assigned primary interaction.
- **Copy:** exact page copy: headings, short paragraphs, labels, arrow notes, caption/bridge at the end. Prose ≤ 110 words.
- **Check yourself:** format, exact prompt, options/answer, gentle nudge(s), reveal; not a quiz card.
- **Python snippet:** snippet ID + filename, exact tested code from the pack (or semantically identical), expected output/shape, labels to point at in code.
- **Numbers:** every value used and where it comes from (canon table, paper/config provenance, or Python-verified).
- **Hand-drawn details:** 2–4 specific arrows/underlines/stamps/tape notes that carry meaning.
- **Avoid:** chapter-specific traps (repetition, clutter, wrong intuitions).
- **Implementation hints:** React state, shared kit pieces, responsive notes.
```

Do not leave any "TBD" copy. 5.3's dynamic numeric slots use exact
template strings with `{field}` names defined from `tinyRun.json`.

## Deliverable checklist for each lesson writer

- File exists at `design/mixtral/lesson-N.md` with exact headings, no TBD copy,
  metadata matching this brief.
- All four chapters present with exact page copy ≤ 110 words prose, 608/350/280
  layouts, interaction states/feedback/announcements, keyboard/tap fallbacks,
  reduced-motion static pose, check prompts/nudges/reveals, tested snippet with
  output and in-code labels, all numbers with provenance, 2–4 meaningful
  hand-drawn details, avoid list, implementation hints.
- You ran `python3` on every snippet exactly as written (using this pack) and
  pasted expected output/shape; report that you did.
- Stay in your assigned lesson; do not edit shared files or write other
  lessons' files.
