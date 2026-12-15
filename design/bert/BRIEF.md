# Building LLM · Course 03 — Re-building BERT

This brief is the shared source of truth for the six lesson writers (one file
each: `design/bert/lesson-N.md`). Read `../../design.md` first for the visual
system and Field Notes voice, and skim `../gpt2/BRIEF.md` and
`../llama3/BRIEF.md` for the established format. Course 03 lives in the same
notebook universe as Course 01 (GPT-2) and Course 02 (Llama 3), but it is its
own build: **do not reuse GPT-2 or Llama 3 scenes, props, interactions, or copy
moves** (see the anti-repetition contract, which also bans the planned Mixtral
set).

## The series

**Building LLM** — replicate popular models from scratch. Course 03:
**Re-building BERT**. Python + NumPy only, no ML/algorithm libraries.

- **Learner:** a curious adult who can read simple Python and remembers almost
  no linear algebra. Every formula arrives as a picture first, then as a short
  runnable NumPy snippet. They leave able to explain and rebuild BERT's
  forward pass, masked-LM loss and tied decoder, fine-tuning heads, and scale
  — and to say exactly what changed from GPT-2 (causal, decoder-only) and
  Llama 3 (pre-norm, RoPE, SwiGLU, no biases).
- **Course promise (one line):** A two-way reader that fills in the blanks —
  rebuilt from 129,798 numbers to 110M, one NumPy array at a time.
- **Structure:** 6 lessons × 4 chapters = 24 short chapters. Each chapter has
  one big visual/interaction, one "check yourself" beat inline in the page, and
  one compact Python snippet. Each lesson is four beats: hook → mechanism →
  nuance → build/use it. 6.3 is the poster finale: no check, one recap snippet.
- **Running story world:** a small-town bindery and reading room. Sentences are
  set in type, stamped, pressed, and read from both ends; the Tiny BERT lab
  trains on the library-cat corpus (Mabel the cat, the warm mat, the moon).
  Use bindery/reading-room imagery where a scene needs a setting, but each
  chapter still gets its own physically specific metaphor from the matrix
  below.

## Exact metadata (single source of truth)

Blueprint writers must copy **lesson title, lesson tab, lesson promise, chapter
tab, chapter title and intro** from these tables verbatim: headings are
`## N.M — <tab> · "<chapter title>"`, the lesson header line is
`# Lesson N — <lesson title>  (tab: "<lesson tab>")`, the `**Promise:**` line
equals the lesson promise, and the `**Intro (one line, shown under the title):**`
line equals the chapter intro character-for-character. The lead syncs
`src/content/bert.ts` to these tables; do not paraphrase.

### Lessons

| # | Lesson tab | Lesson title | Lesson promise (exact) |
| --- | --- | --- | --- |
| 1 | Blank filler | The two-way reader | BERT reads both sides of a blank: WordPiece pieces, one packed sequence, and the Tiny BERT blueprint. |
| 2 | Three stamps | One row, three stamps | Token + segment + position sums, post-LayerNorm, the 80/10/10 masking rule, and padding masks. |
| 3 | Both ways | Attention with no curtain | QKV with full visibility, the full score grid, 12 heads, and bidirectional attention in NumPy. |
| 4 | Encoder | The encoder stack | GELU feed-forward, post-LN encoder blocks, pooler + tied MLM decoder, and a full dry run to the canonical fill-in. |
| 5 | Pretraining | Learning to fill blanks | Loss only at masked slots, gradients into the tied dictionary, AdamW/warmup/linear decay, and the real Tiny BERT run. |
| 6 | Use the reader | Fine-tune, then scale | A classification head on [CLS], sentence-pair tasks, scaling to BERT-base 110M, and a one-page two-way manual. |

Shell note for the lead: lesson tabs run up to 14 characters ("Use the
reader"); fit the six top-edge tabs on one line at ≥1080px (e.g. tighter
padding or ~1.02rem label size) rather than renaming them.

### Chapters (24 tabs, all unique, max 10 chars; all intros ≤ 115 chars)

| Ch | Tab | Chapter title | Intro (exact, one line) | Chars |
| --- | --- | --- | --- | --- |
| 1.0 | Fill blank | It reads the whole sentence at once. | BERT doesn't continue text. It reads both sides of a blank and guesses what belongs there. | 90 |
| 1.1 | WordPiece | Words break into pieces. | WordPiece keeps common words whole and splits rare ones into ## pieces — a spelling in a 30,522-piece vocabulary. | 113 |
| 1.2 | One row | Two sentences, one row of slots. | BERT reads a sentence pair as one sequence: [CLS] A [SEP] B [SEP], with each slot stamped A or B. | 97 |
| 1.3 | Blueprint | Tiny BERT, 129,798 numbers. | Here is Tiny BERT on the bench: 129,798 numbers with two heads on top — one for blanks, one for next-sentence. | 110 |
| 2.0 | Sum | Three lookup tables, added. | Every slot looks up a word row, a position row, and a segment row — then adds the three vectors. | 96 |
| 2.1 | LayerNorm | Post-norm first, then out. | BERT normalises the sum before layer 1, and again after every sublayer is added back. That is post-LN. | 102 |
| 2.2 | 80/10/10 | Hide, swap, or leave alone. | BERT picks 15% of tokens as targets: 80% become [MASK], 10% a random token, 10% stay unchanged. | 95 |
| 2.3 | Padding | Ignore the padding. | Padding keeps batches rectangular, but pad slots aren't words. An attention mask stops real tokens looking at them. | 115 |
| 3.0 | Q · K · V | Questions, keys, values — no curtain. | Each token projects a query, key, and value. Since BERT reads both ways, every token may question every other. | 110 |
| 3.1 | Scores | A full grid of looks. | With no future to hide, the score matrix is a full square: every row spreads its attention over every token. | 108 |
| 3.2 | 12 heads | Twelve readers, one table. | BERT-base splits 768 numbers into 12 heads of 64. Each head reads the whole sentence with its own questions. | 108 |
| 3.3 | In NumPy | Bidirectional attention, line by line. | One function: project, split into heads, score every pair, mask the padding, and merge. | 87 |
| 4.0 | GELU | A smoother switch. | The feed-forward block widens each token 768 → 3,072, bends it through GELU, and narrows back to 768. | 101 |
| 4.1 | Block | Look, add, clamp — twice. | Each BERT layer runs attention, adds it back, applies LayerNorm, then does the same with the feed-forward block. | 112 |
| 4.2 | Output | Pool the [CLS], then share the dictionary. | Pool [CLS] for sentences. For masked words: dense + GELU + LayerNorm, then dot with the shared embedding matrix. | 112 |
| 4.3 | Dry run | Fill the blank, end to end. | One [CLS] the cat sat on the [MASK] [SEP] goes through Tiny BERT and comes out as six candidate probabilities. | 110 |
| 5.0 | MLM loss | Pay only at the blanks. | BERT computes a probability for every token, but the loss only counts the positions it chose to hide. | 101 |
| 5.1 | Tie back | Blame returns to the shared dictionary. | The same embedding matrix is used at the front and the back. Backprop adds the blame from both doors. | 101 |
| 5.2 | Optimizer | Warm up, then wind down. | BERT trained with Adam at lr 1e-4: a 10,000-step linear warmup, then linear decay, plus weight decay 0.01. | 106 |
| 5.3 | Train | Press play on Tiny BERT. | A real Tiny BERT training run: the loss falls and the blanks start getting filled correctly. | 92 |
| 6.0 | Classify | One small head on top. | For sentiment or topic, BERT adds a tiny classification head to the pooled [CLS] row and fine-tunes every weight. | 113 |
| 6.1 | Pairs | Two sentences, one verdict. | Put sentence B after [SEP] with segment 1. [CLS] reads both together — enough for next-sentence or entailment. | 110 |
| 6.2 | Scale | Turn the knobs up to BERT-base. | Twelve layers, 768 wide, 12 heads, 30,522 pieces. Watch 110M numbers appear as you turn each dial. | 98 |
| 6.3 | One page | BERT, on one page. | Fold it out. The whole two-way reader, from WordPiece to a filled blank, on one sheet. | 86 |

## Canon: Tiny BERT, BERT-base, BERT-large (verified numbers)

Every chapter uses these numbers; never retype a conflicting value. All were
re-derived with Python 3.15 + NumPy 2.5.4, checked against the BERT paper
(Devlin et al., 2019, arXiv:1810.04805, ar5iv HTML), Google's released
`bert-base-uncased` config and 30,522-line vocab, and the real lab run in
`src/bert/lab/tinyRun.json`.

| Knob | Tiny BERT (we build + train) | BERT-base (real, uncased) | BERT-large (real, uncased) |
| --- | --- | --- | --- |
| vocab_size | 260 (256 word slots + 4 specials) | 30,522 (WordPiece) | 30,522 |
| hidden_size (C) | 64 | 768 | 1,024 |
| n_layers | 2 | 12 | 24 |
| n_heads | 4 | 12 | 16 |
| head_dim | 16 | 64 | 64 |
| intermediate_size (I) | 256 | 3,072 | 4,096 |
| max_position_embeddings | 64 | 512 | 512 |
| type_vocab_size (segments) | 2 | 2 | 2 |
| activation | GELU | GELU | GELU |
| LayerNorm | post-LN, ε 1e-5 in the lab | post-LN, ε 1e-12 | post-LN, ε 1e-12 |
| dropout | none in the lab | 0.1 | 0.1 |
| biases | yes, every projection | yes, every projection | yes, every projection |
| MLM decoder | tied to E, plus b_dec | tied to E, plus b_dec | tied to E, plus b_dec |
| pooler | yes | yes | yes |
| NSP head | wired + counted; zero gradient in the lab | yes | yes |
| parameters | **129,798** | **110,106,428** | **336,226,108** |
| fp32 weights | 519,192 B = 0.5 MiB | 440,425,712 B = 420.0 MiB | 1,344,904,432 B = 1,282.6 MiB |

**Tiny BERT here is the course's own 129,798-parameter lab model (260-token
word vocabulary, two layers), not Google's 24-layer BERT-large.**

Parameter breakdowns (every count flips from 1-based paper style to 0-based
array shapes; `V` vocab, `C` hidden, `L` layers, `I` intermediate, `P` max
positions; biases included everywhere):

- **Tiny BERT — 129,798:** embeddings **20,992** (`E` 260×64 = 16,640 + `P`
  64×64 = 4,096 + `S` 2×64 = 128 + embedding LN γ/β 128); 2 layers × **49,984**
  = 99,968; backbone **120,960**; pooler **4,160** (`Wp` 4,096 + `bp` 64) →
  with pooler **125,120**; MLM extra **4,548** (`Wd` 4,096 + `bd` 64 + LN 128
  + `b_dec` 260; decoder weight tied to `E`) → 129,668; NSP **130** (`Wn`
  64×2 = 128 + `bn` 2) → **129,798**. One layer: attention **16,640**
  (4 × (64×64 + 64)) + 2 LNs **256** (2 × 128) + FFN **16,448** (up 64×256 +
  256 = 16,640; down 256×64 + 64 = 16,448). Lab trains MLM only: pooler 4,160
  and NSP 130 are counted in the total but carry zero gradient. Float32
  519,192 bytes = 0.495 MiB → label **0.5 MiB**.
- **BERT-base — 110,106,428:** embeddings **23,837,184** (`E` 30,522×768 =
  23,440,896 + `P` 512×768 = 393,216 + `S` 2×768 = 1,536 + embedding LN
  1,536); one layer **7,087,872**: attention **2,362,368** (4 × 590,592; each
  768×768 weight 589,824 + 768 bias; 4 matrices = 2,362,368) + 2 LNs **3,072**
  (2 × 1,536) + FFN **4,722,432** (up 768×3,072 + 3,072 = 2,362,368; down
  3,072×768 + 768 = 2,360,064); 12 layers **85,054,464**; backbone
  **108,891,648**; pooler **590,592** → with pooler **109,482,240**; MLM extra
  **622,650** (dense 590,592 + LN 1,536 + decoder bias 30,522; decoder weight
  tied to `E`) → 110,104,890; NSP **1,538** (768×2 + 2) → **110,106,428**.
  Float32 440,425,712 bytes = 420.0 MiB.
- **BERT-large — 336,226,108:** embeddings **31,782,912** (`E` 30,522×1,024 =
  31,254,528 + `P` 512×1,024 = 524,288 + `S` 2×1,024 = 2,048 + LN 2,048); one
  layer **12,596,224**: attention **4,198,400** (4 × (1,024² + 1,024)) + 2 LNs
  **4,096** + FFN **8,393,728** (up 1,024×4,096 + 4,096 = 4,198,400; down
  4,096×1,024 + 1,024 = 4,195,328); 24 layers **302,309,376**; backbone
  **334,092,288**; pooler **1,049,600** → with pooler **335,141,888**; MLM
  extra **1,082,170** (dense 1,049,600 + LN 2,048 + decoder bias 30,522) →
  336,224,058; NSP **2,050** → **336,226,108**. Float32 1,344,904,432 bytes =
  1,282.6 MiB. **The paper rounds this to 340M** — say so whenever "340M"
  appears; never present 340M as a different architecture.
- **Untied decoder counterfactual:** a separate decoder matrix V×C adds
  23,440,896 at base (`mlmExtra` 622,650 → 24,063,546; total 133,547,324) and
  16,640 at Tiny (`mlmExtra` 4,548 → 21,188; total 146,438).
- **Fine-tuned classifier on BERT-base:** 2-class = **109,483,778** (backbone
  108,891,648 + pooler 590,592 + head 1,538); frozen backbone leaves **1,538**
  trainable. 3-class head = 768×3 + 3 = **2,307**. Tiny 2-class head = 64×2 + 2
  = **130**. Head formula: `C × K + K`.
- **Paper facts (Devlin et al. 2019):** BookCorpus 800M + English Wikipedia
  2,500M words = **3.3B words**; batches of **256 sequences of up to 512
  tokens** (the paper writes "256 sequences * 512 tokens = 128,000
  tokens/batch"; the exact product is 131,072 — prefer "256 sequences of up to
  512 tokens" or cite the paper's wording, never invent 128,000 as arithmetic);
  **1,000,000 steps** (~40 epochs); optimizer **Adam** (not AdamW), lr **1e-4**,
  β1 0.9, β2 0.999, **L2 weight decay 0.01**, warmup **10,000 steps**, linear
  decay, dropout 0.1, GELU; **no gradient clipping is mentioned in the paper —
  never claim it**; base trained 4 days on 16 TPU chips, large 4 days on 64 TPU
  chips; masking 15% chosen → 80% [MASK] / 10% random / 10% unchanged; NSP
  with 50% random second sentences. State once that the paper's Adam + L2
  weight decay is taught and implemented in this course as decoupled **AdamW**
  (the modern form; the lab uses AdamW with global-norm clipping 1.0, which is
  a lab choice, not a paper claim).
- **Tokenizer (real `bert-base-uncased` vocab, 30,522 lines, id = 0-based line
  index):** `[PAD]` 0, `[UNK]` 100, `[CLS]` 101, `[SEP]` 102, `[MASK]` 103.
  Verified ids: `the` 1996, `cat` 4937, `sat` 2938, `on` 2006, `mat` 13523,
  `it` 2009, `slept` 7771, `was` 2001, `tired` 5458, `un` 4895, `##play` 13068,
  `##able` 3085, `token` 19204, `##ization` 3989, `unbelievable` 23653,
  `##iza` 21335, `##ing` 2075, `##a` 2050, `play` 2377, `##pl` 24759.
  `unbelievable` is a **single piece** (not split); `unplayable` is **not** in
  the vocab, so the course's canonical split is `unplayable` →
  `["un", "##play", "##able"]` (ids 4895, 13068, 3085), and `tokenization` →
  `["token", "##ization"]` (19204, 3989). Not in vocab (used only as decoy
  labels): `unp`, `##playable`, `##abl`, `toke`, `##token`.
- **Lab vs real tokenizer:** 1.1 teaches BERT's real WordPiece (30,522
  pieces); 1.2 and 5.3 use real ids. The Tiny BERT lab reads a 260-token
  whole-word vocabulary so a masked prediction returns a word directly: IDs
  0–255 are word slots, 256 `[PAD]`, 257 `[CLS]`, 258 `[SEP]`, 259 `[MASK]`.
  The lab's LayerNorm uses ε 1e-5 (real BERT 1e-12; at these scales the
  difference is invisible — teach 1e-12 and say the lab uses 1e-5 once).

**Weight names (use everywhere):** input tables `E (V, C)` tokens, `P
(max_pos, C)` positions, `S (2, C)` segments; embedding LN `γ_e, β_e`; input
`x = LayerNorm(E[ids] + P[pos] + S[segs])`. Per layer: `Wq, Wk, Wv, Wo (C, C)`
with biases `bq, bk, bv, bo (C,)` (omitted in teaching snippets, always in
counts); post-attention LN `γ1, β1`; FFN `W1 (C, I)`, `c1 (I,)`, `W2 (I, C)`,
`c2 (C,)`; post-FFN LN `γ2, β2`. (Use `c1, c2` for FFN biases so they never
collide with LN β1/β2; the 4.1 snippet uses exactly these keys.) Block:
`x = LN1(x + attn(x) @ Wo + bo)`, then `x = LN2(x + GELU(x @ W1 + c1) @ W2 +
c2)`. Pooler `Wp (C, C), bp (C,)`: `pooled = tanh(x[:, 0] @ Wp + bp)`. MLM
head `Wd (C, C), bd (C,)`, LN `γd, βd`, decoder bias `b_dec (V,)`:
`z = LayerNorm(GELU(h @ Wd + bd))`, `logits = z @ E.T + b_dec`. Task heads:
`Wn (C, K), bn (K,)` (`K = 2` for NSP and sentiment). Tensors: `ids, segs,
pos, mask, x, q, k, v, scores, attn, mixed, out, h, z, pooled, logits, probs,
loss`; dims `B, T, C, H, D = C // H, I, V`. BERT quirks to keep faithful:
bidirectional attention (no causal mask), additive `-1e9` padding mask,
WordPiece `##` continuations, `[CLS]` at slot 0, `[SEP]` after each sentence,
segment ids 0/1, three embeddings summed then embedding LN, **post-LN**
(add then normalise), **biases everywhere**, GELU FFN (width 4× hidden),
pooler + tied MLM decoder + NSP during pretraining, Adam + warmup + linear
decay in the paper.

## One canonical fill-in distribution (chapters 1.0, 2.2, 4.2, 4.3, 5.0, 5.1, 5.3)

Do **not** reuse GPT-2's "the cat sat on the" next-token table or Llama 3's
harbor prompt framing. Use this exact table wherever a masked-token
distribution is shown by hand:

```
prompt:      "[CLS] the cat sat on the [MASK] [SEP]"
candidates:  ["mat", "rug", "floor", "sofa", "porch", "moon"]
logits:      [ 2.8,   2.2,   1.6,    1.2,   0.8,    0.1 ]
probs (T=1): [ 0.444, 0.243, 0.134,  0.090, 0.060,  0.030 ]
full:         [0.44356851, 0.24343556, 0.13360027, 0.08955494, 0.06003047, 0.02981025]
target:      index 0, "mat"
loss:        -ln(0.44356851) = 0.812903 → 0.813      perplexity = e^loss = 2.25444 → 2.25
per-candidate loss if that word were the target (3dp):
             mat 0.813, rug 1.413, floor 2.013, sofa 2.413, porch 2.813, moon 3.513
```

Rounded probs sum to 1.001 (rounding); say "the six odds sum to 1" and print
the unrounded sum if a sum is shown; use `softmaxAt(1)` when full precision is
needed. Verified stable-softmax print: `mat 0.444 / rug 0.243 / floor 0.134 /
sofa 0.090 / porch 0.060 / moon 0.030`; `loss 0.813  ppl 2.25`. The lab's
final `fill_test` (5.3) is a different distribution (mat 0.998): 4.3 and 4.2
use the canonical table only and never import `tinyRun.json`.

**Verified UI / check anchors used across lessons** (all confirmed with
Python; blueprints must stay consistent with these):

- 1.0 UI: `the cat ___ on the mat`; candidates `sat, slept, ran, mat, the,
  moon`. Left only probs `[0.268, 0.327, 0.242, 0.066, 0.049, 0.049]` (top
  `slept` 0.327); right only `[0.516, 0.190, 0.104, 0.070, 0.057, 0.063]` (top
  `sat` 0.516); both `[0.585, 0.263, 0.107, 0.020, 0.012, 0.013]` (top `sat`
  0.585).
- 1.1 greedy steps — `unplayable`: (`un` vs `unp`, `play`) → (`##play` vs
  `##pl`, `##playable`) → (`##able` vs `##a`, `##abl`); `tokenization`:
  (`token` vs `toke`, `##token`) → (`##ization` vs `##iza`, `##ing`). Ids
  above; `unbelievable` is one piece 23653.
- 1.2 pair: 7 tokens `[CLS] the cat [SEP] it slept [SEP]` (ids `[101, 1996,
  4937, 102, 2009, 7771, 102]`, segments `[0,0,0,0,1,1,1]`, positions 0–6,
  mask all 1). Padded to 12: slots 7–11 `[PAD]` with mask 0; segment 0.
- 2.0 UI fixture (tables `E(8000,8)`, `P(512,8)`, `S(2,8)`, `default_rng(0)`,
  integers −2..2, 8-wide toys): `S[0] = [-1,-1,0,0,1,2,-1,-2]`,
  `S[1] = [-2,0,-2,2,0,0,0,-1]`. Strip `[CLS] the cat [SEP] it slept [SEP]`,
  ids `[101,1996,4937,102,2009,7771,102]`, segments `[0,0,0,0,1,1,1]`:

  | slot | token | id | seg | E row | P row | sum x |
  | --- | --- | --- | --- | --- | --- | --- |
  | 0 | [CLS] | 101 | 0 | [2,-1,0,2,2,-1,-1,2] | [-2,2,0,2,1,0,-1,2] | [-1,0,0,4,4,1,-3,2] |
  | 1 | the | 1996 | 0 | [0,1,-1,1,0,0,2,-2] | [2,1,0,0,-2,0,2,-2] | [1,1,-1,1,-1,2,3,-6] |
  | 2 | cat | 4937 | 0 | [2,1,0,-2,-2,1,2,-2] | [-2,-1,2,-2,0,-1,-1,0] | [-1,-1,2,-4,-1,2,0,-4] |
  | 3 | [SEP] | 102 | 0 | [0,-2,2,0,1,2,1,1] | [1,-1,-2,-2,0,0,-2,1] | [0,-4,0,-2,2,4,-2,0] |
  | 4 | it | 2009 | 1 | [0,-2,-1,2,-2,0,1,-2] | [0,-1,1,-2,0,-2,1,-1] | [-2,-3,-2,2,-2,-2,2,-4] |
  | 5 | slept | 7771 | 1 | [-2,1,1,-2,2,1,1,-1] | [2,-2,-2,0,-2,1,-2,0] | [-2,-1,-3,0,0,2,-1,-2] |
  | 6 | [SEP] | 102 | 1 | [0,-2,2,0,1,2,1,1] | [-1,2,2,0,0,2,2,0] | [-3,0,2,2,1,4,3,0] |

- 2.1 chart: row std after 12 illustrative sublayer adds — without post-LN:
  `[1.077, 1.381, 1.76, 2.162, 2.577, 2.999, 3.427, 3.86, 4.296, 4.736,
  5.179, 5.625]`; with post-LN every point is `1.0`. Snippet uses ε 1e-12.
- 2.2 strip: 12 tokens `the cat sat on the warm red mat and it slept today`
  (targets slots 5 `warm`, 6 `red`); fixed 100-draw tally from
  `default_rng(0)`: **73 mask / 11 random / 16 same**; seed-1 snippet targets
  `warm, red` with fates `[MASK], same`.
- 2.3 snippet scores `[1.2, 1.6, 2.4, 1.5, 1.0, 0.9, 0.8, 0.7]`, mask
  `11111000`: raw `[0.100, 0.149, 0.332, 0.135, 0.082, 0.074, 0.067, 0.061]`,
  masked `[0.125, 0.187, 0.416, 0.169, 0.103, 0.000, 0.000, 0.000]`, pad
  weight max 0.000, row sum 1.000.
- 3.0 pinned 7×7 attention weights, tokens `[CLS] the cat [SEP] it slept
  [SEP]`, rows in that order: row 0 `[0.22,0.08,0.14,0.05,0.07,0.12,0.32]`;
  row 1 `[0.10,0.18,0.30,0.04,0.06,0.08,0.24]`; row 2
  `[0.09,0.12,0.28,0.03,0.10,0.26,0.12]`; row 3
  `[0.20,0.06,0.10,0.18,0.08,0.10,0.28]`; row 4 (default query `it`)
  `[0.06,0.04,0.46,0.03,0.12,0.22,0.07]`; row 5
  `[0.05,0.03,0.20,0.02,0.30,0.18,0.22]`; row 6
  `[0.25,0.05,0.12,0.10,0.08,0.15,0.25]` (all sum 1.00). Causal curtain on:
  keep seats 0..q and renormalise (query 4 → cat 0.648, itself 0.169, slept 0).
  Check uses T = 8: full 8×8 = 64 cells; triangle + diagonal = 36; strict
  triangle = 28.
- 3.1 pinned 6×6 raw scores (rows 0–5): `[2.0,1.8,1.2,0.8,0.4,0.2]`,
  `[1.6,2.1,1.5,0.7,0.5,0.3]`, `[1.0,1.9,2.3,1.1,0.6,0.4]`,
  `[0.9,0.8,1.4,2.0,1.2,0.7]`, `[0.5,0.6,1.7,1.3,2.2,1.9]`,
  `[0.3,0.4,0.8,1.5,1.7,2.1]`. At divider 1.0 weights row 0
  `[0.341, 0.279, 0.153, 0.103, 0.069, 0.056]`, row 1
  `[0.219, 0.361, 0.198, 0.089, 0.073, 0.060]`, row 2
  `[0.106, 0.260, 0.388, 0.117, 0.071, 0.058]`; divider sweep row 0 top weight:
  0.5 → 0.492, 1.0 → 0.341, 2.0 → 0.251, 2.1 → 0.247, 3.0 → 0.222. Causal
  mode keeps lower triangle including diagonal: 21 live cells of 36; row 0
  collapses to `[1.000]`; row 4 `[0.076, 0.084, 0.253, 0.170, 0.417]`.
- 3.2 pinned 12×7 `[CLS]` rows (heads 0–11, tokens `[CLS] the cat [SEP] it
  slept [SEP]`): h0 `[0.18,0.20,0.12,0.08,0.14,0.16,0.12]`; h1
  `[0.10,0.06,0.34,0.04,0.08,0.28,0.10]`; h2
  `[0.14,0.10,0.08,0.24,0.06,0.10,0.28]`; h3
  `[0.08,0.26,0.18,0.04,0.10,0.14,0.20]`; h4 (default, canonical)
  `[0.62,0.08,0.05,0.10,0.04,0.06,0.05]`; h5
  `[0.09,0.07,0.11,0.06,0.38,0.19,0.10]`; h6
  `[0.12,0.04,0.06,0.34,0.05,0.07,0.32]`; h7
  `[0.16,0.12,0.22,0.05,0.13,0.24,0.08]`; h8
  `[0.07,0.18,0.31,0.03,0.09,0.12,0.20]`; h9 (pinned second lens)
  `[0.21,0.05,0.07,0.18,0.06,0.08,0.35]`; h10
  `[0.11,0.09,0.15,0.07,0.22,0.24,0.12]`; h11
  `[0.15,0.13,0.06,0.12,0.17,0.15,0.22]` (all sum 1.00).
- 3.3 snippet lines (1-based): 6–8 q/k/v, 9 scores, 10 mask, 11–12 softmax,
  13 mixed, 14 return, 16–25 demo. Shape/values for tensor strip: q/k/v
  `(2,4,5,16)`; scores/attn `(2,4,5,5)`; out `(2,5,64)`; row sums 1.0; pad
  weight max 0.0.
- 4.0 pinned exact-erf table for x = `[-2.4, -1.5, -0.8, -0.2, 0.3, 1.0, 1.8,
  2.6]`: GELU `[-0.020, -0.100, -0.169, -0.084, 0.185, 0.841, 1.735, 2.588]`;
  ReLU `[0.000, 0.000, 0.000, 0.000, 0.300, 1.000, 1.800, 2.600]`; SiLU
  `[-0.200, -0.274, -0.248, -0.090, 0.172, 0.731, 1.545, 2.420]`. Probe at
  x = −1.0: GELU −0.159, ReLU 0.000, SiLU −0.269. The lab's tanh-approx GELU
  would give −0.019 at −2.4 and −0.170 at −0.8 — **use the exact-erf table
  above**.
- 4.1 shortcut meter: `0.5**12 = 0.000244140625` → display **0.0002**; with
  shortcut display **1.0**. Snippet block loop: B=2,T=4,C=16,I=32,H=2,
  `default_rng(0)`; `0.5**12` is 12 sublayer passes, not 12 whole layers.
- 4.2 tied/untied numbers and canonical logits `[2.8, 2.2, 1.6, 1.2, 0.8, 0.1]`
  on `mat rug floor sofa porch moon`; probs belong to 4.3.
- 5.0 UI strip 12 slots `[CLS] the cat sat on the [MASK] because it was tired
  [SEP]`, priority `[6, 2, 10, 3]`, per-slot target probabilities
  `[0.31, 0.74, 0.61, 0.52, 0.58, 0.66, 0.44356851, 0.29, 0.47, 0.56, 0.35,
  0.24]` and 3dp losses `[1.171, 0.301, 0.494, 0.654, 0.545, 0.416, 0.813,
  1.238, 0.755, 0.580, 1.050, 1.427]`. Punched counts/means by mask-rate slider:
  0% → 0 slots, mean —; 5% and 10% → 1 slot `[6]`, mean 0.813; 15% and 20% →
  2 slots `[6, 2]`, mean 0.654; 25% → `[6, 2, 10]`, mean 0.786; 30% →
  `[6, 2, 10, 3]`, mean 0.753. Check slip: `[CLS]` p 0.920 (not punched),
  `[MASK]` p 0.444 (punched), `tired` p 0.310 (not punched).
- 5.1 snippet: ids `[1, 4, 1]`, slices `[1,2,0,-1]`, `[0.5,0.5,0.5,0.5]`,
  `[0,1,3,2]` → hook 1 `[1.0, 3.0, 3.0, 1.0]`, hook 4 `[0.5, 0.5, 0.5, 0.5]`,
  nonzero rows `[1, 4]`.
- 5.2 paper schedule (total 1,000,000, peak 1e-4, warmup 10,000): at 0 → 0;
  5,000 → 5e-5; 10,000 → 1e-4; 100,000 → 9.09e-5; 500,000 → 5.05e-5;
  1,000,000 → 0. Toy one-step card (snippet `peak 0.1, warmup 200, total
  1000`): `w = 1.0, g = 0.5, lr = 0.05, wd = 0.01` → `w = 0.9495`.
- 5.3 real `tinyRun.json` (read at build time, do not hardcode): checkpoint
  losses (3dp) at steps 0/150/375/750/1125/1500 = **5.559 / 2.657 / 1.793 /
  0.797 / 0.296 / 0.089**; `fill.prediction` = `fence` at step 0, `mat` at all
  later checkpoints; samples: step 0 `the cat sat on the fence and the dog
  slept on the white`, step 150 `the cat sat on the mat and the dog slept on
  the mat`, steps 375–1500 `the cat sat on the mat and the dog slept on the
  rug`; `fill_test` probs (3dp): `mat 0.998, rug 0.000, floor 0.000, sofa
  0.002, porch 0.000, moon 0.000`; check batch strip x `[101, 1996, 4937,
  2938, 2006, 1996, 103, 102]`, y `[-100 × 6, 13523, -100]`.
- 6.0 verdict probs (class order `[positive, negative]`): card A `the mat was
  warm` — full: step 0 `[0.574, 0.426]`, step 1 `[0.786, 0.214]`, step 2
  `[0.924, 0.076]`; frozen: `[0.574, 0.426]` → `[0.646, 0.354]` → `[0.690,
  0.310]`. Card B `the film was dull` — full: `[0.426, 0.574]` → `[0.214,
  0.786]` → `[0.076, 0.924]`; frozen: `[0.426, 0.574]` → `[0.354, 0.646]` →
  `[0.310, 0.690]`. Trainable params: full 109,483,778; frozen 1,538; Tiny
  2-class head 130; base 3-class head 2,307.
- 6.1 pair card A `the cat sat on the mat`; B cards (all 5 words, so the pair
  is always 14 tokens): `it slept in the sun` → IsNext 0.86 / NotNext 0.14;
  `the stock market fell hard` → 0.11 / 0.89; `the cat flew to Mars` → 0.24 /
  0.76. Pinned `[CLS]` weights over the 14 slots
  `[0.04,0.05,0.18,0.10,0.03,0.04,0.12,0.04,0.20,0.10,0.02,0.03,0.05,0.00]`
  → sentence A 0.60, sentence B 0.40 (for the default card; fixed fixture).
  Segments 0 on slots 0–7, 1 on slots 8–13; positions 0–13; mask all 1.
- 6.2 count formula `emb = V·C + P·C + 2C + 2C`; `layer = 4(C² + C) + 4C +
  (C·I + I) + (I·C + C)`; `backbone = emb + L·layer`; `pooler = C² + C`;
  `mlm = C² + C + 2C + V`; `nsp = 2C + 2`; total = backbone + pooler + mlm +
  nsp. Heads H do not change the count; head_dim = C / H. Presets: Tiny 129,798
  (0.5 MiB); base 110,106,428 (420.0 MiB, stamp on exact match); large
  336,226,108 (1,282.6 MiB, paper rounds to 340M). Check: embeddings
  23,837,184 vs 12 encoder layers 85,054,464.
- 6.3 recap: 8-token single sequence `[CLS] the cat sat on the [MASK] [SEP]`;
  `tokens: 8 | segments unique: {0} | max pos: 7`; Tiny 129,798; base
  110,106,428. Hotspots A–L and reminder lines are pinned in the 6.3 spec.

## Voice & copy rules

- Warm, curious, second person, concrete nouns, zero hype. British spellings
  in prose (normalise, colour, neighbour), but keep code, API terms and BERT
  tokens exact (`LayerNorm`, `tokenization`, `[MASK]`). **No emoji**, and no
  Unicode tick or cross glyphs in copy or UI (nor `×` as a mark): use drawn
  SVG ticks/stamps or words (`stamped`, `caught`, `pass`, `no`). The
  multiplication sign `×` is fine only as arithmetic (`12 × 64`).
- Short sentences. Explain the *why* before the *how*; start mechanisms with a
  problem the reader can feel. Vary the rhetorical move — no "Guess first" on
  every page, no question title on every page.
- **Prose budget: ≤ 110 words per chapter** (excluding code, labels, diagram
  text and feedback strings); most chapters 39–62. The Copy block in each spec
  below gives the exact prose with its word count. Exact copy lives in this
  brief and the blueprints, never a summary and never a placeholder.
- Handwriting face (Patrick Hand) only for short labels, arrow notes and
  margin notes of ≤ 10 words. Never a sentence in handwriting. Titles are the
  shell's job; blueprint copy lists headings/intro only for metadata sync.
- **No box inside box.** At most ONE container panel per chapter, and only
  when it earns its place (a drawing sheet, a tray, a poster). Only 6.3's
  poster is a container panel. Prefer open paper, margin notes, arrows,
  underlines, torn slips, tape, stamps, fold-outs.
- Numbers: every value must come from this brief, `src/bert/data.ts`, a
  blueprint snippet that was actually run, or `tinyRun.json` (5.3 only). Do
  not invent BERT facts (warmup details, benchmark numbers, gradient
  clipping). Forget nothing: BERT **has biases** in every projection; it is
  **post-LN**; it is **bidirectional**; the decoder is **tied**; BERT-base
  LayerNorm uses ε 1e-12.
- Checks are never marked wrong: no red X, no "Wrong", no stored failure.
  Misses get a gentle hand-written nudge that explains the intuition; retries
  are free and the correct answer is reachable by retry. Correct answers get
  a mint drawn tick/stamp + a one-sentence explanation in body font.
- Never rely on colour alone: pair colour with text, shape, weight or a drawn
  mark. Every control is a real `<button>`, `<input>`, `<select>` or
  keyboard-operable element with a visible focus ring; drag interactions have
  tap/button fallbacks; every check option, hotspot and primary tap target has
  a ≥ 44px touch target, and secondary controls are never below 36px.
  `aria-live="polite"` announces reveals/feedback; use one live region per
  chapter (never double-announce the same text); use `aria-pressed`,
  `aria-expanded`, `aria-checked`, `aria-valuetext` as appropriate.
- **Responsive:** compose scenes at 608px and simplify at 480, 350 and 280px
  (the shell's content widths). Nothing may overflow sideways — only code
  slips scroll. Checks and primary tap targets are ≥ 44px; secondary controls
  never below 36px.
- `prefers-reduced-motion: reduce` loses no information: every scene has an
  explicit complete static pose, and every interaction still works instantly.
  Auto-play (3.3, 5.3) and count-up numbers (1.3, 6.2) are disabled under
  reduced motion.

## Shared Python conventions

- **Libraries:** `numpy` + stdlib only (`math`); no torch, sklearn, tiktoken
  or transformers. 1.1 WordPiece is pure Python.
- **Length:** 5–26 lines of runnable code; 3.3 and 4.1 are full-function
  exceptions (function + demo). Idiomatic NumPy; shapes stated in a comment or
  label. Every snippet below was actually run with `python3` + NumPy 2.5.4
  and its exact printed output is pasted in the chapter spec.
- **Names:** tensors `ids, segs, pos, mask, x, q, k, v, scores, attn, mixed,
  out, h, z, pooled, logits, probs, loss`; weights `E, P, S, Wq, Wk, Wv, Wo,
  W1, c1, W2, c2, Wp, bp, Wd, bd, Wn, bn, γe, βe, γ1, β1, γ2, β2, γd, βd`
  (snippets use plain `g1, b1, g2, b2` keys); dims `B, T, C, H, D, I, V` with
  `D = C // H`. `P` is the position-embedding table in 2.0; in the counter
  signatures `count_bert(V, C, L, I, P=512)` the `P` argument is the
  max-position count — label it so nobody reads it as a table. Do not rename
  these between chapters.
- **Shapes:** `ids, segs, pos, mask (T,)` or `(B, T)` · `x (B, T, C)` · `q,
  k, v (B, T, H, D)` → transpose `(B, H, T, D)` · `scores, attn (B, H, T, T)`
  · `mixed (B, T, C)` after `.transpose(0, 2, 1, 3).reshape(B, T, C)` · `out
  (B, T, C)` · `h, z (B, T, C)` · `pooled (B, C)` · `logits (B, T, V)` or
  `(B, K)` · `probs` same shape as `logits`.
- **Stable softmax:** subtract the max over the last axis; `-1e9` additive
  mask for padding keys: `scores + (1 - mask)[:, None, None, :] * -1e9`
  before softmax (row sums 1.0, pad weights 0.000 at 3dp). Never use a causal
  `np.triu` mask in BERT; never hide real tokens. The Tiny lab uses the same
  additive `-1e9` padding mask.
- **LayerNorm:** mean and biased variance over the last axis, `eps=1e-12` in
  teaching snippets (lab uses 1e-5; state the difference once in 2.1 and
  never show 1e-5 as BERT's ε).
- **GELU:** exact `0.5 * x * (1 + math.erf(x / sqrt(2)))` via
  `np.vectorize(math.erf)` in 4.0/4.1/4.2. The tanh approximation is
  numerically close and is what the Tiny lab uses internally, but the 4.0 UI
  table is pinned to exact-erf values; never claim the original BERT release
  used erf.
- **Biases:** teaching snippets omit the attention projection biases except
  where a chapter is about parameters or shows them (`c1, c2, bd` appear in
  4.1/4.2). BERT has biases and every parameter count in this brief includes
  them; copy must never say "no biases".
- **Determinism:** any random example seeds `np.random.default_rng(0)` (or
  seed 1 in 2.2 and 3.1, stated in the snippet) in a stated order. Printed
  numbers use `np.round` or `np.set_printoptions(precision=3, suppress=True)`;
  no output depends on locale or machine. UI fixtures are pinned tables in
  this brief — do not regenerate them in the browser.
- **Blueprint snippet block:** filename, exact code, exact output block, and
  one or two "point at" labels naming the key line and what it means.

## Lab JSON contract — `src/bert/lab/tinyRun.json`

Already committed (with `scripts/tiny_bert_lab.py` and
`src/bert/lab/tinyRun.test.ts`); the 5.3 builder imports it as
`../../lab/tinyRun.json` and reads every run number from it. Real fields:

```ts
{
  config: { vocab_size: 260, hidden_size: 64, n_layers: 2, n_heads: 4,
            intermediate_size: 256, max_position_embeddings: 64, params: 129798 },
  corpus: string,                       // library-cat corpus the lab trained on
  loss_steps: [step, loss][],           // 153 points, step ascending, 0..1500 (10-step; 5-step around 375 and 1125)
  checkpoints: {                        // 6 entries: steps 0, 150, 375, 750, 1125, 1500
    step: number, loss: number, sample: string,
    fill: { masked: "the cat sat on the [MASK]", prediction: string, target: "mat" }
  }[],
  final_loss: 0.088986,                 // equals last checkpoint loss
  fill_test: {
    masked: "the cat sat on the [MASK]", target: "mat", prediction: "mat",
    candidates: ["mat", "rug", "floor", "sofa", "porch", "moon"],
    probs: [0.998207, 0.000008, 0.000004, 0.001772, 0.000004, 0.000005]
  }
}
```

Rules: first checkpoint is step 0; checkpoint steps/losses are 0/5.559114,
150/2.656734, 375/1.793045, 750/0.797025, 1125/0.296172, 1500/0.088986;
`fill.prediction` is `fence` at step 0 and `mat` at every later checkpoint.
`fill_test.masked` is the raw sentence with `[MASK]` (no `[CLS]`/`[SEP]`) —
display it as given. `fill_test.probs` sums to 1.0 and top is `mat` 0.998207.
Extra fields may exist; 5.3 must not depend on any field not listed above
(the real file's checkpoint `fill` is listed here and IS required). Format:
every loss label (chart, playhead, checkpoint strips, final loss) uses
`loss.toFixed(3)`; every probability label uses `.toFixed(3)`; integers use
`fmt` from `data.ts`. The lab's own settings (for a small provenance line
only, never presented as the paper's recipe): AdamW, peak lr 3e-3, 30-step
warmup, cosine decay to 10% peak, weight decay 0.01, batch 16, 1500 steps,
global-norm clip 1.0, MLM-only loss (NSP head wired and counted, zero
gradient), ε 1e-5, tanh-approx GELU. 5.3 must not invent run numbers; 4.3
does **not** import `tinyRun.json` — it uses the canonical table.

## Shared data module contract — `src/bert/data.ts` (lead creates)

Builders import from `../../data`; do not retype these numbers. Exact exports:

```ts
export const PROMPT = "[CLS] the cat sat on the [MASK] [SEP]";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: ["mat", "rug", "floor", "sofa", "porch", "moon"],
  logits: [2.8, 2.2, 1.6, 1.2, 0.8, 0.1],
  probs: [0.444, 0.243, 0.134, 0.09, 0.06, 0.03],
  target: 0,
  loss: 0.813,
  perplexity: 2.25,
} as const;

export const TINY = {
  vocab: 260, embd: 64, layers: 2, heads: 4, headDim: 16, intermediate: 256,
  maxPos: 64, typeVocab: 2, embeddings: 20992, layer: 49984,
  backbone: 120960, pooler: 4160, withPooler: 125120,
  mlmExtra: 4548, nsp: 130, params: 129798,
} as const;

export const BERT_BASE = {
  vocab: 30522, embd: 768, layers: 12, heads: 12, headDim: 64, intermediate: 3072,
  maxPos: 512, typeVocab: 2, embeddings: 23837184, layer: 7087872,
  backbone: 108891648, pooler: 590592, withPooler: 109482240,
  mlmExtra: 622650, nsp: 1538, params: 110106428,
} as const;

export const BERT_LARGE = {
  vocab: 30522, embd: 1024, layers: 24, heads: 16, headDim: 64, intermediate: 4096,
  maxPos: 512, typeVocab: 2, embeddings: 31782912, layer: 12596224,
  backbone: 334092288, pooler: 1049600, withPooler: 335141888,
  mlmExtra: 1082170, nsp: 2050, params: 336226108,
} as const;

/** Numerically stable softmax (max-subtracted) over a plain array. */
export function softmax(xs: number[]): number[] {
  const m = Math.max(...xs);
  const e = xs.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05). */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  return softmax(CANONICAL.logits.map((v) => v / t));
}

/** Thousands-separated integer: fmt(110106428) === "110,106,428". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
```

`TINY` has **no `eps` field** (the lab's ε is a lab detail; 2.1 teaches
1e-12). `BERT_BASE` is the BERT-base uncased model with pooler + tied MLM
head + NSP. `BERT_LARGE` is a preset only (used by 6.2/6.3). `mlmExtra` is the
extra beyond the tied `E` (dense + bias + LN + decoder bias); untied extras
are computed in the UI where needed (base +23,440,896; tiny +16,640). Builders
must not import anything else from `data.ts` without asking the lead. `fmt` is
for integer counts only; render losses, probabilities and MiB with
`.toFixed(...)` — `fmt(0.5)` would print `1`. `CANONICAL.probs` are
display-rounded; use `softmaxAt(1)` when a sum needs full precision.

## Anti-repetition contract — 24-chapter matrix

Each chapter owns ONE primary interaction, ONE visual metaphor and ONE check
format, per this matrix. The "must NOT look like" column is binding against
GPT-2 (Course 01), Llama 3 (Course 02), the planned Mixtral set and other
chapters in this course.

**Forbidden GPT-2 props/scenes — never reuse:** railway switchyard; bead-string
BPE press, tally chalkboard or letter charms; parcel-tag conveyor with
suitcases/luggage tags; exploded blueprint click-to-inspect sheet; card
catalog; seat tickets; LayerNorm wobbly bars + ruler + gamma/beta slider row;
rolling receipt residual; library slips QKV / three-card fan; folding screen
causal mask; four reading lamps; annotated code walker with bug toggles;
organ pipes / dimmer bank GELU; bypass conveyor block; drawer tower voting
head / voting booth; control-room dry run; surprise-o-meter; reverse returns
conveyor; hiker with two memo pads; tape recorder train; raffle drum sampling;
hold shelf KV cache; radio mixing-desk scale; and the GPT-2 fold-out poster as
drawn.

**Forbidden Llama 3 (Course 02) props/scenes — never reuse:** accordion
fortune strip; punch-card label maker / ticket laminator; folded-paper shape
sleeves / route strip; record turntables + protractor RoPE; climbing rope with
carabiners residual; tailor's cutting mat QKV; slatted shutter / louvre grid
mask; radio patch bay / GQA jacks; execution microscope / lens-lit scroll code
walker; three-channel mixing console / sluice gate SwiGLU; heavy hose
plugboard block; two filing cabinets + tray stack untied head; theatre cue
strip with envelope; surprise odometer loss; hydraulic valve-wall backprop;
potter's kiln firing curve LR schedule; weather-station barograph /
strip-chart trainer; funnel & drop-tube sampler; warehouse pallet-rack KV
cache; architect's drafting-table / caliper / slide-rule scale; lighthouse
field-guide fold-out poster.

**Forbidden Mixtral (Course 04, planned) props/scenes — never reuse:** hotel
switchboard; hotel rooms blueprint; elevator GQA; bench-load board; debugger
breakpoints; barograph; coat-check ticket rack. **Do not set any BERT scene
in a hotel** (4.2's "reception desks" live in a reading-room lobby, not a
hotel lobby).

**Exception:** 6.3 is the series-signature fold-out poster, but its art,
layout and hotspot texts must be entirely new: a **mirrored architectural
double door / two-way reading room** (not GPT-2's horizontal board-game bands
with numbered pencil rings, not Llama 3's harbor lighthouse elevation, not the
Mixtral plan, not 1.3's cutaway model).

| Ch | Primary interaction (unique) | Visual metaphor / props | Check format → exact answer | Python snippet topic | Must NOT look like (GPT-2 / Llama 3 / Mixtral / other chapters) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | **Two-beam desk lamp:** segmented `Left only / Right only / Both` switches light one or both arms; six candidate cards re-weight live from the pinned table | Single articulated desk lamp with two arms over a sentence strip on a writing desk | Tap the side needed on `___ the cat sat on the mat` (`Left` / `Right`); answer **Right**; reveal the blank is first, so only the right side can tell you what starts it | Stable softmax of left and right logits (`fill_blank.py`): `left: slept [0.268 0.327 0.242 0.066 0.049 0.049]` / `both: sat [0.585 0.263 0.107 0.02 0.012 0.013]` | Not GPT-2 1.0 switchyard/levers/rails/ticket roll; not Llama 1.0 accordion oracle; not 1.2 film strip or 3.2 lenses |
| 1.1 | **Greedy composing-stick pick:** choose the next metal sort for `unplayable`, then `tokenization`, from 3 candidates per step; wrong picks nudge, `##` sorts lock into the stick | Typesetter's composing stick, metal sorts with a `##` notch, specials tray | Cycle four brackets on `the cat sat it slept` (`none → [CLS] → [SEP] → none`) and press **Stamp it** → `[CLS] the cat sat [SEP] it slept [SEP]` (gaps: before `the`, between `sat`/`it`, after `slept`; none between `cat`/`sat`) | Greedy longest-match WordPiece (`wordpiece.py`): `unplayable ['un', '##play', '##able']` / `tokenization ['token', '##ization']` | Not GPT-2 1.1 bead-string press/tally/chalkboard; not Llama 1.1 punch-card label maker; not 2.2 postal sorter or 5.0 ticket punch |
| 1.2 | **Cine film strip on a light table:** 12 frames, `Single / Pair` and `Pad to 12` toggles, click a frame for its id / segment / position / mask readout | 16mm film strip on an illuminated light table, corner stamps A / B / pad | Multi-select every segment-1 slot on the 7-slot pair strip and press **Stamp it** → `it`, `slept`, closing `[SEP]` | Pack ids, segments, positions, mask (`one_sequence.py`): `(7,) [0 0 0 0 1 1 1] [0 1 2 3 4 5 6]` / `[1 1 1 1 1 1 1] 7` | Not GPT-2 1.2 conveyor/suitcases/luggage tags; not Llama 1.2 folded strip/sleeves; not 1.0 lamp, 6.1 book or 6.2 type case |
| 1.3 | **Cutaway display model + parts tray + mechanical counter:** toggle five parts, click parts for formulas, switch bench scale `Tiny / Backbone / + pooler / BERT-base` | Wooden cutaway display model of Tiny BERT, plush-lined parts tray, click-counter | Multi-select the two pretraining-only heads and press **Check** → `MLM head` + `NSP head` | Parameter counter (`count_bert.py`): Tiny 129,798 and BERT-base 110,106,428 with full breakdown | Not GPT-2 1.3 exploded blueprint sheet/drag slips/route stub; not Llama 1.3 workbench/balance scale; not 6.2 type-case wall or 6.3 poster |
| 2.0 | **Three ink-pad stamp tray:** tap any of the 7 slots; three stamped rows (E, P, S) and their sum update; default slot 4 `it` | Three rubber ink pads (token / position / segment) stamping a numbered paper strip | Tap the wrong stamp on `it`'s card (`E[2009]`, `P[4]`, `S[0]`) → `Segment` (should be `S[1]`) | Embedding sum (`sum.py`): `(7, 8) slot4 [4, 1, 2, 1, 0, 2, 2, -1]` / `row sums [0, -11, 7, 1, 11, -4, 3]` | Not GPT-2 2.0 card catalog/drawers; not Llama 2.0 coat-check ticket rack; not 2.2 sorting desk or 5.1 cloakroom hooks |
| 2.1 | **Bookbinder's press with movable LN clamp:** clamp sits `Before add` or `After add`; 12-spine std chart climbs or flattens; default `After add` | Cast-iron bookbinder's press with a brass clamp bar and a 12-spine chart pinned beside it | Tap the bookplate matching BERT → `Add, then normalise` (not `Normalise, then add`) | LayerNorm after add (`layernorm.py`): `(2, 4, 8)`, row means 0.0, row stds 1.0 | Not GPT-2 2.2 wobbly bars/ruler/gamma-beta; not Llama 2.1 compressor/VU rack; not 4.1 watermill or 4.3 letterpress |
| 2.2 | **Three-bin fate sorter:** two target slots on a 12-slot postal strip; tap a target to cycle `[MASK] → borrowed word → same` while its true target tag stays pinned; fixed 100-draw tally 73 / 11 / 16 | Post-office sorting desk with three canvas bins (80% `[MASK]`, 10% random word, 10% unchanged) | Sort three fate cards into the bins and press **File them** → `[MASK]` → 80%, `random word` → 10% random, `same word` → 10% same | Seeded 15% target draws + 80/10/10 fates + 100-draw tally (`masking.py`): `targets: ['warm', 'red']`, `fates: ['[MASK]', 'same']`, `100 draws: 73 mask | 11 random | 16 same` | Not GPT-2 2.3 receipt/returns; not Llama 2.2 turntables/RoPE; not 1.1 composing stick or 2.0 ink pads |
| 2.3 | **Blackout blind bits:** two stacked batch rows (`5+3` pads, `4+4` pads); eight clickable mask bits (default `11111000`); `Mask applied` toggle shows raw vs masked weights | Window light-box with blackout roller blinds over pad slots and 8 perforated mask bits | Pick the mask for 4 real tokens + 2 pads → `[1, 1, 1, 1, 0, 0]` | Additive pad mask before softmax (`padding.py`): raw `[0.1 0.149 0.332 0.135 0.082 0.074 0.067 0.061]` → masked `[0.125 0.187 0.416 0.169 0.103 0. 0. 0.]`, pad max 0.0, row sum 1.0 | Not GPT-2 2.3 rolling receipt; not Llama 2.3 climbing rope; not Llama 3.1 shutter/louvre; not 5.2 paper chart or 5.3 graph paper |
| 3.0 | **Round-table seat picker + curtain toggle:** tap any of 7 seats to make it the query; threads show pinned weights; `Causal curtain` toggle hides future seats and renormalises | Overhead round table with 7 name cards and threads to a crystal query pin | Tap the attention grid for T = 8 → **Full square · 64 cells** (not triangle + diagonal 36, not strict triangle 28) | Q/K/V projections + full softmax (`qkv.py`): `(1, 2, 6, 4) (1, 2, 6, 6)`, row sums 1.0, `non-zero cells: 72 of 72` | Not GPT-2 3.0 library slips / three-card fan; not Llama 3.0 cutting mat; not 3.2 lens tray or 6.0 chutes |
| 3.1 | **Woven pattern-card grid + divider slider:** 6×6 heat grid, row picker, `Full grid / Causal` toggle (36 vs 21 cells), `Score divider` 0.5–3.0 step 0.1 | Weaver's pattern card with a threaded 6×6 grid and a wooden score divider | Slide `Score divider` until row 0's top weight is < 0.25 → **2.1** (top 0.247; at 2.0 it is 0.251) | Full vs causal softmax (seed 1, T=6, D=4; `scores.py`): `full: 36 cells, row sums [1.0 × 6]` / `causal: 21 cells, row sums [1.0 × 6]` | Not GPT-2 3.1 folding screen / softmax pane / fresh-grid quiz; not Llama 3.1 louvre/shutter; not 3.0 round table or 2.3 blinds |
| 3.2 | **Twelve-lens tray + merge toggle:** pick any head lens to see its `[CLS]` arcs; pinned second lens (head 9) stays beside it; `Merge heads` toggles `(T,12,64) → (T,768) → @Wo + bo` | Optician's tray of 12 numbered magnifying lenses on a reading stand | In the pinned Head 4 `[CLS]` row, tap the token with the most weight → `[CLS]` (0.62) | 12-head reshape/merge (`heads.py`): `heads 12 head_dim 64`; `(1, 12, 7, 64) (1, 12, 7, 7) (1, 7, 768) (1, 7, 768)` | Not GPT-2 3.2 reading lamps/colour showcase/split-merge slider; not Llama 3.2 radio patch bay/GQA; not 1.0 lamp; no colour-only head codes |
| 3.3 | **Split-flap departure board walker:** click lines or Back/Next (Play only when motion allowed); tensor strip shows shape + key values; default final line; no bug toggles | Solari split-flap departure board in a quiet station hall, with a tensor strip beneath | Pick the missing mask flap in line 10 → `(1 - mask)[:, None, None, :] * -1e9` (not causal triu, not `mask * -1e9`) | Full bidirectional attention function (`attention.py`): `(2, 5, 64) (2, 4, 5, 5)`, row sums 1.0, pad max 0.0 | Not GPT-2 3.3 annotated walker/bug toggles; not Llama 3.3 execution microscope/lens scroll; no bugs, no causal mask |
| 4.0 | **Three cutters + curve probe:** choose cutter `GELU / ReLU / SiLU` to shape 8 clay pieces; probe slider x −3..3 (default −1.0) reads all three curves | Pastry bench with three shaped cutters, 8 clay pieces, and a curve card | Multi-select the activations that let negatives through → **GELU + SiLU** (not ReLU) | Exact-erf GELU + Tiny FFN widen/narrow (`gelu.py`): `GELU: [-0.046, -0.159, 0.0, 0.841, 1.954]`, `FFN: (5, 64) -> (5, 256) -> (5, 64)` | Not GPT-2 4.0 organ pipes/dimmers/GELU-vs-ReLU story; not Llama 4.0 three-fader SwiGLU console/sluice gate; no SwiGLU here |
| 4.1 | **Two-mill watermill with crank + shortcut toggle:** turn the crank for Act 1 (attention) then Act 2 (feed-forward) of one layer; `Shortcut` opens/closes the millrace add-back; depth gauge shows 1.0 vs 0.0002 after 12 sublayer passes | Two-mill watermill: hand crank, two millstones, millrace channel, depth gauge, grain sacks | Order five shuffled process strips and press **Stamp order** → `score → softmax → mix → add → LayerNorm` | Two-layer post-LN block loop, toy B=2,T=4,C=16,I=32,H=2, seed 0 (`block.py`): `(2, 4, 16) | max |mean| 0.0 | std 1.0 1.0`; `0.5**12 = 0.000244` | Not GPT-2 4.1 bypass conveyor/postcard; not Llama 4.1 fat-hose plugboard; not 2.1 bookbinder's press or 4.3 letterpress |
| 4.2 | **Two reception desks + one directory wall:** `Decoder` toggle (`Tied` / `Untied`) swaps in a duplicate decoder wall; live totals for BERT-base and Tiny; canonical logits on six cards | Reading-room lobby with two reception desks sharing a wall-sized directory `E`; a duplicate wall appears when untied | Tap the matrix that scores the masked word in Tiny BERT → `E` (not `Wd`, not `Wp`) | Dense → GELU → LN → tied decoder `z @ E.T` (`mlm_head.py`): `(3, 64) (3, 64) (3, 260)`; `tied extra tiny: 4548 | base: 622650` | Not GPT-2 4.2 drawer tower/voting booth; not Llama 4.2 two filing cabinets/tray stack; no hotel imagery; not 6.0 verdict bench |
| 4.3 | **Letterpress proof press, 4 stations:** click stations or Back/Next; shape tags at every stage; slot 6 ringed; six candidate bars on the proof sheet (no `tinyRun`) | Letterpress proof press with four inked stations and a pulled proof sheet | Tap the second-most-likely word on the proof sheet → `rug` (0.243) | Stable softmax over canonical logits + loss/ppl (`dry_run.py`): `mat 0.444 … moon 0.030`, `loss 0.813  ppl 2.25` | Not GPT-2 4.3 control-room snake track/top-5 pane; not Llama 4.3 theatre cue strip/envelope; must not import `tinyRun.json`; a different machine from 2.1/4.1 |
| 5.0 | **Conductor's ticket punch + mask-rate slider:** 12-slot strip; slider 0–30% step 5 (default 15) punches slots in priority `[6, 2, 10, 3]`; slot readout; mean loss live; slot 6 shows canonical candidates | Conductor's ticket punch over a 12-ticket sentence strip, with a fare table of per-slot losses | On an independent 3-slot slip (`[CLS]` 0.920, `[MASK]` 0.444 punched, `tired` 0.310), tap the slot that pays → `[MASK]` | Gather + mean loss only at active slots (`mlm_loss.py`): `per-slot: [0.645, 0.453, 0.733, 0.767]`, `active: [0, 2] mean: 0.689` | Not GPT-2 5.0 surprise-o-meter/brass weight/eyebrow dials; not Llama 5.0 odometer; not 2.2 three-bin sorter |
| 5.1 | **Two-door cloakroom wall:** 6 numbered hooks; toggle `Input lookup` (default on) and `Tied decoder` (default off); click hooks 1/4 for slips + tray sum; qualitative decoder slips | Cloakroom wall with six brass-numbered hooks and two wooden doors (input / tied decoder) | With `Tied decoder` off and ids `[1, 4, 1]`, how many slips land on hook 1? → `2` | Scatter-add into tied embedding rows (`tie_back.py`): `row 1: [1.0, 3.0, 3.0, 1.0] row 4: [0.5, 0.5, 0.5, 0.5]`, nonzero rows `[1, 4]` | Not GPT-2 5.1 reverse returns conveyor/torn slips; not Llama 5.1 hydraulic valve wall; not 2.0 ink-pad stamps or 2.2 sorting bins |
| 5.2 | **Stovetop percolator + paper LR chart:** sliders Peak lr / Warmup / Weight decay; `Warmup` and `Decay` toggles; step scrubber 0..1M (default 10k); two-panel chart; toy one-step card 0.9495 | Kitchen percolator on a gas ring with a paper LR chart taped beside it (flame height = current LR) | Tap the phase where LR is highest → `Peak` (at step 10,000) | Linear warmup + linear decay `lr_at` + one decoupled AdamW step (`optimizer.py`): `lr: [0.0, 0.05, 0.0625, 0.0]`, `w after one step: 0.9495` | Not GPT-2 5.2 hiker/memo pads/alarm clock/footprints/valley; not Llama 5.2 kiln/pyrometer chart; no gradient-clipping claim; paper = Adam + L2, build = AdamW |
| 5.3 | **Exercise book + graph-paper curve from real JSON:** Play/Pause only if motion allowed; scrubber 0..1500 step 10 (default 1500); 6 checkpoint strips; prediction history; final `fill_test` bars; red-pencil ticks | School exercise book open on graph paper, real run marked in red pencil | Independent batch slip: which chip labels the one counted slot? → `mat` (not `[MASK]`, `[PAD]`, `-100`) | Align batch ids and labels (`train_batch.py`): `x [101, 1996, 4937, 2938, 2006, 1996, 103, 102]`, `y [-100, …, 13523, -100]`, `loss positions [6]` | Not GPT-2 5.3 tape recorder/reels/text box; not Llama 5.3 barograph/strip chart; not 2.3 blinds or 4.3 proof sheet |
| 6.0 | **Brass two-chute verdict bench:** cards A `the mat was warm` / B `the film was dull`; `Full fine-tune / Freeze backbone` toggle; `Step 0 / 1 / 2` (default 2, full); wax-seal verdict probabilities; trainable count updates | Brass two-chute sorting bench with `positive` / `negative` chutes and wax-seal dies | 3-class head on BERT-base → `2,307` (not 1,538, not 2,304) | Pooled [CLS] → 2-class head (`classify.py`): `(2, 768) (2, 768) (2, 2)`, `head params: 1538 | tiny 2-class: 130 | base 3-class: 2307` | Not GPT-2 4.2/6.0 voting booth & raffle; not Llama 6.0 funnel/tubes; not 4.2 reception desks; no hotel |
| 6.1 | **Open two-page spread with ribbon:** three B-card buttons (all 5 words → 14 slots); `[CLS]` attention arcs fixed weights A 0.60 / B 0.40; `Segment stamps` toggle; slot readout (token/segment/position/mask, no ids) | Open book spread with ribbon bookmark between sentence A and the B card | Tap the token whose pooled row feeds the pair head → `[CLS]` | Segment ids + positions for pair + NSP logits (`pairs.py`): `segs [0, 0, 0, 0, 1, 1, 1] | pos [0..6]`, `nsp logits [-0.14, 0.15] | head params: 1538` | Not GPT-2 3.0 library slips or 5.3 text box; not Llama 6.1 pallet rack / tickets-cards; not 1.2 film strip, 1.3 cutaway or 6.3 poster |
| 6.2 | **Type-case wall with six sliders:** layers, width, heads, FFN, vocab, maxPos; presets `Tiny / BERT-base / BERT-large`; live five-part tally, total, fp32 MiB, head_dim; exact-base stamp; default Tiny | Printer's type-case wall with six brass dials over labelled cases and a tall hanging ledger | Which adds more at BERT-base: `23,837,184 embeddings` or `85,054,464 (12 encoder layers)` → the **12 encoder layers** | Param counter across configs (`scale.py`): base 110,106,428, fp32 420.0 MiB, tiny 129,798, large 336,226,108 | Not GPT-2 6.2 radio bench/rotary dials/curling receipt; not Llama 6.2 architect's drafting table/slide rule; not 1.3 cutaway model or 4.2 desks |
| 6.3 | **Fold-out poster with 12 brass key-tag hotspots A–L:** tap a tag or legend button; one-line reminder slot; pre-ticked "You built it" checklist; NO quiz; default A | Series-signature fold-out poster: mirrored architectural double doors opening into a two-way reading room; margin strip and sizes strip | **None** (no quiz) | Whole-model recap (`one_page.py`): 8-token single sequence, Tiny 129,798, BERT-base 110,106,428 | Not GPT-2 horizontal board-game bands/numbered pencil rings/red `TRAIN IT` strip; not Llama 3 lighthouse field guide; not Mixtral plan; not 1.3 parts tray |

**Neighbour separations (also binding):** across the course, no two chapters may
share chrome. 1.0's two-arm desk lamp ≠ 3.2's lens tray ≠ 5.1's cloakroom doors
(no lamps/lenses elsewhere); 1.1's composing stick ≠ 2.2's postal sorter ≠ 5.0's
ticket punch; 1.2's film strip ≠ 1.3's cutaway model ≠ 6.2's type-case wall;
2.0's ink-pad stamp rows ≠ 2.3's blackout blinds ≠ 5.0's punched tickets;
2.1's bookbinder's press ≠ 4.1's two-mill watermill ≠ 4.3's letterpress proof
press; 3.0's round table ≠ 3.1's woven pattern card ≠ 3.2's lens tray; 3.3's
split-flap board is a code walker with NO bugs, while 4.3's proof press is a
4-station scene with NO code; 4.0's pastry bench ≠ 5.2's stovetop; 4.2's two
reception desks ≠ 6.0's two-chute bench; 5.1's hooks and slips ≠ 2.0's stamps
and ≠ 6.0's chutes; 5.2's paper chart (no run data) ≠ 5.3's graph-paper book
(real run data); 6.1's open book ≠ 1.1's sorts; 6.2's sliders ≠ 6.3's poster
hotspots. 6.3 is the only container panel, the only fold-out, and the only
chapter with no quiz.

**Check-format rules:** every check lives in the flow of the page (margin
prompt, inline slot, bracket, tear strip, flap, tap-a-tile, live slider goal),
never a bordered QuizCard clone. No two chapters in this course share the same
check chrome. Correct answer: mint drawn tick/stamp + one-sentence explanation
in body font. Miss: gentle pencil nudge naming the intuition, no red X, no
"Wrong", retries free. Every option is a real button with a ≥ 44px hit area,
keyboard reachable, and state announced via one `aria-live="polite"` region.

## Blueprint format (exact headings, one file per lesson)

Write `design/bert/lesson-N.md`:

```
# Lesson N — <lesson title>  (tab: "<lesson tab>")

**Promise:** <exact lesson promise from the metadata table>
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this lesson, and how it differs from GPT-2, Llama 3 and its neighbours.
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
- **Avoid:** traps specific to this chapter (repetition with GPT-2, Llama 3, Mixtral or earlier chapters, clutter, wrong intuitions, invented facts).
- **Implementation hints:** React state, shared kit pieces, data imports, responsive/container-query notes, local helpers.
```

The chapter specs below are canonical: copy, checks, nudges, reveals and
snippet outputs must be copied verbatim (use inline code formatting in the
blueprint only for literal tokens; the prose itself carries no Markdown). No
placeholder copy anywhere. The only external reference allowed is the
`tinyRun.json` fields in 5.3: read them at build time and never print a
placeholder.

---

## Chapter specs — Lesson 1: Blank filler

### 1.0 — Fill blank · "It reads the whole sentence at once."

- **Copy (40 words):** "GPT-2 only looks left. BERT reads the whole sentence
  at once, so a blank can see the words on both sides. Light one side of the
  desk and the guesses wobble. Light both and the missing word settles into
  place."
  Labels: strip `the cat ___ on the mat`; segmented buttons `Left only`,
  `Right only`, `Both`; readout heading `guess odds`; top ribbon `top`;
  arrow note `both beams vote`; margin note `left alone leans slept`.
- **Scene:** 608 — one writing desk with a single articulated lamp whose two
  arms each hold a shade (left beam, right beam) over the sentence strip; six
  candidate cards (`sat, slept, ran, mat, the, moon`) in one row below, each
  with word, 3dp probability and a hand-drawn bar. 480 — cards wrap to 3×2.
  350 — strip splits after `cat`; cards 2×3, shorter bars. 280 — lamp becomes a
  small top diagram with two labelled beams; strip stacked on two lines; cards
  in 2 columns with word + 3dp number (bars 40px wide). Reduced-motion static
  pose: default `Both`; both beams drawn lit as static cones, all six values
  shown (`sat 0.585` top). Mode changes are instant always.
- **Interaction & a11y:** three real buttons in a segmented group
  (default `Both`, `aria-pressed`); each mode updates the beam pose, the six
  bars/numbers and the `top` ribbon using the pinned table (left only, right
  only, both). Buttons ≥ 44px. Tab/Enter/Space only; no drag. Demo readout is
  a plain output (no live region — the chapter's one `aria-live="polite"` is
  reserved for the check).
- **Check:** prompt "Tap the side you need: `___ the cat sat on the mat`."
  Options: two big hand-drawn tabs `Left` and `Right`. Answer **Right**.
  Nudges — Left: "There is nothing left of the blank. Everything that tells
  you what belongs there sits to its right." Right (correct): "Yes — the blank
  is the first word; only the right side can tell you what belongs there."
  Reveal: "BERT reads the whole sentence at once, so a blank at the start can
  see every word after it." Keyboard/tap: tabs are buttons, ≥ 44px, retries
  stay open; result announced once in the single live region.
- **Snippet (`fill_blank.py`):**

```python
import numpy as np

words = ["sat", "slept", "ran", "mat", "the", "moon"]
left  = np.array([1.8, 2.0, 1.7, 0.4, 0.1, 0.1])   # left of the blank
right = np.array([2.2, 1.2, 0.6, 0.2, 0.0, 0.1])   # right of the blank

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

for name, s in [("left", left), ("both", left + right)]:
    p = softmax(s)
    print(f"{name:4s}: {words[p.argmax()]:5s} {np.round(p, 3)}")
```

  Output:

```
left: slept [0.268 0.327 0.242 0.066 0.049 0.049]
both: sat   [0.585 0.263 0.107 0.02  0.012 0.013]
```

  Point at: `s = left + right` — the two side scores add before one softmax;
  `e = np.exp(x - x.max())` — stable softmax.
- **Numbers & provenance:** UI table pinned in canon (left-only / right-only /
  both; right-only computed as softmax(right)); snippet output from the run
  above; `sat` etc. are toy candidates, not `CANONICAL`.
- **Hand-drawn:** two arrow notes `left alone leans slept` and `both beams
  vote`; mint `top` ribbon on the leading card; underlined `both sides` in the
  copy.
- **Avoid:** four lamps or reading lamps (GPT-2 3.2); causal/future talk;
  showing softmax as a next-token table; calling BERT a text generator.
- **Hints:** state `mode: "left" | "right" | "both"`; pinned arrays in the
  component; beams as SVG `path` with `opacity`; all six cards are plain
  elements, not buttons.

### 1.1 — WordPiece · "Words break into pieces."

- **Copy (60 words):** "BERT never sees a whole rare word. It reads pieces: a
  common word stays in one sort, while the rest of a word rides on a ## sort
  that must follow the first piece. The cut is greedy: at each step take the
  longest piece the vocabulary knows, then keep going until nothing is left.
  Anything truly unseen becomes [UNK]."
  Labels: `unplayable`, `tokenization`, `un · ##play · ##able`, `token ·
  ##ization`, `specials tray`; margin note `## = joins the last sort`; arrow
  note `longest piece first`; callout `unbelievable (23,653) is one piece —
  frequency decides`.
- **Scene:** 608 — a metal composing stick across the top (word being set in
  sorts), type case of three candidate sorts per step in a row (big metal
  slugs with letter + `##` notch on continuations), word tabs `unplayable` /
  `tokenization`, specials tray under the stick. Wrong candidates stay on the
  desk with a gentle shake. 480 — type case stays 3 across with smaller slugs.
  350 — candidates stack 3 rows, stick wraps to two lines. 280 — stick slots
  wrap; candidates 3 compact rows ≥ 44px tall; specials tray wraps 2 lines.
  Reduced-motion static pose: step 0 of `unplayable` (`un`, `unp`, `play`
  showing) with stick empty and result slip hidden; all motions (sort drop)
  run only under `no-preference`.
- **Interaction & a11y:** greedy picks, three steps for `unplayable` then two
  for `tokenization` (word 2 reached with a `Next word: tokenization` button
  that appears after word 1; a `Start over` secondary button ≥ 36px). Tapping
  the right sort locks it into the stick and advances; result slip shows
  pieces + real ids. Wrong-tap nudges (in-hand, retries free): `unp` "`unp` is
  not one of the 30,522 pieces. Start with a real piece."; `play` "`play` is a
  real piece, but the cut takes the longest match from the left: `un`." (for
  `tokenization`: `toke` "`toke` is not a piece. The longest real prefix is
  `token`."; `##token` "Continuation pieces carry the ## notch and can't start
  a word. Start with `token`."); `##pl` "Too short — the longer `##play` is in
  the vocabulary and fits."; `##playable` "Not in the vocabulary. The longest
  real continuation is `##play`."; `##a` "`##a` is real (id 2050), but greedy
  keeps the longest piece: `##able`."; `##abl` "`##abl` is not in the
  vocabulary. Take `##able`."; `##iza` "`##iza` exists (id 21335), but greedy
  keeps `##ization`."; `##ing` "`##ing` exists (id 2075), but it doesn't
  finish `tokenization`. Take `##ization`." All slugs are real buttons at
  least 44px tall, keyboard-operable (Tab/Enter/Space). The result slip has an
  `aria-label` and receives focus after completion; the single live region is
  reserved for the check. Retries: wrong taps never lock out.
- **Check:** format — a four-gap sentence bracket. Strip `the cat sat it slept`
  with four bracket buttons: gap 0 before `the`, gap 1 between `cat` and `sat`,
  gap 2 between `sat` and `it`, gap 3 after `slept`. Each tap cycles `none →
  [CLS] → [SEP] → none`; `Stamp it` button. Answer: gap 0 `[CLS]`, gap 1 none,
  gap 2 `[SEP]`, gap 3 `[SEP]` → `[CLS] the cat sat [SEP] it slept [SEP]`.
  Nudges (first problem in gap order on pressing `Stamp it`) — missing
  `[CLS]`: "Start with [CLS]: BERT needs one token at the front to hold the
  whole-sentence summary."; any special at gap 1: "Specials go around
  sentences, never inside one."; gap 2 none: "Sentence B needs a [SEP]
  between it and sentence A."; gap 2 `[CLS]`: "[CLS] only opens the row;
  [SEP] marks the boundary between A and B."; gap 3 not `[SEP]`: "Close the
  row with a [SEP] after sentence B." Reveal: "`[CLS] the cat sat [SEP] it
  slept [SEP]` — specials wrap the pair; none sit inside a sentence."
  Keyboard/tap: gaps are buttons with `aria-label` ("gap before the: empty" /
  `[CLS]` / `[SEP]`) ≥ 44px, Enter/Space cycles; `Stamp it` ≥ 44px; brackets
  stay editable and `Stamp it` can be pressed again; one announcement.
- **Snippet (`wordpiece.py`):**

```python
vocab = {"[UNK]", "un", "##play", "##able", "token", "##ization"}

def wordpiece(word, vocab):
    pieces, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start and (word[start:end] if start == 0 else "##" + word[start:end]) not in vocab:
            end -= 1
        if end == start:
            return ["[UNK]"]
        pieces.append(word[start:end] if start == 0 else "##" + word[start:end])
        start = end
    return pieces

for word in ["unplayable", "tokenization"]:
    print(word, wordpiece(word, vocab))
```

  Output:

```
unplayable ['un', '##play', '##able']
tokenization ['token', '##ization']
```

  Point at: the inner `while` shortens `end` until the longest piece matches —
  greedy; `"##" + word[start:end]` — continuation pieces always carry the
  notch. The snippet uses a six-piece toy vocabulary; the scene shows ids from
  the real 30,522-piece `bert-base-uncased` vocab.
- **Numbers & provenance:** real ids from canon (un 4895, ##play 13068, ##able
  3085, token 19204, ##ization 3989; ##a 2050, ##iza 21335, ##ing 2075,
  unbelievable 23653; vocab 30,522); snippet output from run above.
- **Hand-drawn:** `##` notch drawn on continuation sorts; arrow note `longest
  piece first`; boxed margin note `## = joins the last sort`; small stamp
  `unbelievable · 23653` on the type case.
- **Avoid:** BPE bead-string or merge tally (GPT-2 1.1); Llama 1.1 label
  maker; calling `[UNK]` common; claiming `un ##believ ##able` (it is one
  piece) or using tokens that aren't in the real vocab (`unplayable` itself is
  not a piece).
- **Hints:** `Step = { word, steps: [{ candidates, correct, nudges }] }`
  structure in `parts.tsx`; result slip ids from pinned constants; slugs as
  `<button>` with `aria-pressed` not needed (single action); focus moves to the
  slip on completion.

### 1.2 — One row · "Two sentences, one row of slots."

- **Copy (58 words):** "BERT doesn't read two sentences side by side. It packs
  them into one row: [CLS], sentence A, [SEP], sentence B, [SEP]. Every slot
  gets three labels — a token id, a segment stamp (0 for A, 1 for B) and a
  position. Short rows are padded out with [PAD], and a mask tells attention
  which slots are real."
  Labels: `frame readout`: `token`, `id`, `segment`, `position`, `mask`;
  toggles `Single` / `Pair`, `Pad to 12`; corner stamps `A`, `B`, `pad`.
- **Scene:** 608 — a 16mm film strip lying on a glowing light table: 12 frames
  in a row (each ≥ 44px wide, 64px tall) with token text, corner membership
  stamp (A / B / pad), segment number (`0`/`1`) and position under the frame;
  readout card below for the selected frame. Default: `Pair`, `Pad to 12` on,
  slot 4 (`it`) selected; frames 0–6 real (`[CLS] the cat [SEP] it slept
  [SEP]`), frames 7–11 `[PAD]`; `Single` shows `[CLS] the cat [SEP]` + pads;
  `Pad to 12` off hides pad frames. Readout for slot 4: `it · id 2009 ·
  segment 1 (B) · position 4 · mask 1`; for a pad frame: `[PAD] · id 0 ·
  segment 0 · position 7 · mask 0`. 480 — strip 2 rows × 6 frames. 350 — 2 rows
  × 6 with tighter frame width (48px); readout becomes 2-column definition
  list. 280 — 3 rows × 4 frames (≥ 44px); readout stacked; no horizontal
  scroll. Reduced-motion static pose: default Pair + Pad + slot 4 selected;
  strip is fully drawn, no sliding; changes instant.
- **Interaction & a11y:** frame buttons select a frame (`aria-pressed`);
  segmented `Single` / `Pair` are real buttons; `Pad to 12` uses `Toggle`
  with label `Pad to 12`, offText `Off`, onText `On`. ≥ 44px for frame buttons
  and segmented buttons; Toggle ≥ 44px. Keyboard Tab + Enter/Space. Readout is
  a plain output (no second live region).
- **Check:** an independent 7-slot strip (separate paper slip, no pads):
  `[CLS] the cat [SEP] it slept [SEP]`, slots 0–6 as toggle buttons
  (`aria-pressed`; multi-select). Prompt: "Tap every slot that gets segment
  stamp 1." `Stamp it` button. Answer: slots 4 (`it`), 5 (`slept`), 6 (final
  `[SEP]`). Nudges — missed `it`/`slept`: "Slots after the first [SEP] belong
  to sentence B: stamp 1."; clicked slot 3 (first `[SEP]`): "The first [SEP]
  closes sentence A and still carries segment 0. Everything after it is B.";
  clicked slot 0/1/2 (`[CLS]`, `the`, `cat`): "Sentence A keeps segment 0 —
  [CLS], the, cat and its [SEP]."; selected exactly 4/5/6: "Yes — segment 1
  covers B and its closing [SEP]: slots 4, 5, 6." Reveal: "Segments: `0 0 0 0
  1 1 1` for `[CLS] the cat [SEP] it slept [SEP]`." Tap/keys: slot buttons ≥
  44px, Enter/Space toggles; `Stamp it` ≥ 44px; selections remain editable
  after a nudge; result in the single live region.
- **Snippet (`one_sequence.py`):**

```python
import numpy as np

ids  = np.array([101, 1996, 4937, 102, 2009, 7771, 102])   # [CLS] the cat [SEP] it slept [SEP]
segs = np.array([0, 0, 0, 0, 1, 1, 1])                      # sentence A / sentence B
pos  = np.arange(len(ids))                                  # 0..6
mask = np.ones(len(ids), dtype=int)                         # 1 = real token
print(ids.shape, segs, pos)
print(mask, mask.sum())
```

  Output:

```
(7,) [0 0 0 0 1 1 1] [0 1 2 3 4 5 6]
[1 1 1 1 1 1 1] 7
```

  Point at: `segs` flips to 1 right after the first `[SEP]`; `mask` is all
  ones because this row has no padding (the 12-frame strip adds pads in the
  UI).
- **Numbers & provenance:** ids from the real vocab (canon); pad id 0; UI
  12-frame fixture pinned in canon; snippet output from run above.
- **Hand-drawn:** corner membership stamps `A` / `B` / `pad` with distinct
  shapes; arrow note `[CLS] at 0, [SEP] after each`; taped note `mask 1 = real
  token`; pencil bracket under slots 4–6.
- **Avoid:** conveyor belt, suitcases or luggage tags (GPT-2 1.2); folded
  strip and paper sleeves (Llama 1.2); showing two separate token rows; using
  `[CLS]`/`[SEP]` anywhere but the ends/boundary.
- **Hints:** `frames(12)` helper computes token/id/segment/position/mask for
  the four states (Single/Pair × Pad off/on); selected slot kept unless out of
  range; strip container with CSS grid and `@container` breakpoints.

### 1.3 — Blueprint · "Tiny BERT, 129,798 numbers."

- **Copy (50 words):** "Here is Tiny BERT taken apart: 129,798 numbers in five
  parts. The encoder layers do the reading; the pooler and two pretraining
  heads sit on top. Remove a part and the counter tells you what is left.
  Switch the bench to BERT-base and the same five parts hold 110,106,428
  numbers."
  Labels: parts `Embeddings`, `Encoder layers × 2`, `Pooler`, `MLM head`,
  `NSP head`; scale presets `Tiny`, `Backbone`, `+ pooler`, `BERT-base`;
  counter label `numbers on the bench`; formula lines listed in canon; margin
  note `lab: NSP counted, not trained`.
- **Scene:** 608 — a wooden cutaway display model of Tiny BERT (an open
  cabinet with the layers stacked as two shelves and the heads on top),
  plush parts tray below with five toggle buttons showing part name and count,
  a mechanical counter on the right showing 7 digits with commas, scale-preset
  row of four real buttons. Selecting a preset changes the counts and the
  labels stamped on the model. 480 — counter moves above the tray; model
  slightly smaller. 350 — tray rows stack icons above labels, counter full
  width. 280 — model becomes a vertical stack of labelled plates, tray rows
  wrap, counter uses ~1.6rem digits (still fits `110,106,428`). Reduced-motion
  static pose: `Tiny` preset, all five parts on, counter `129,798`; when
  switching presets/parts the counter changes instantly (no odometer roll; if
  a roll is added it runs only under `no-preference`).
- **Interaction & a11y:** five toggle buttons (`aria-pressed`) add/remove a
  part from the sum; counter updates; a part that is off gets a dashed outline
  + `off` tag (not colour alone). Clicking the part name (not the toggle
  region) shows its formula line: Embeddings `20,992`, Encoder layers `2 ×
  49,984 = 99,968`, Pooler `4,160`, MLM head `4,548`, NSP head `130`;
  `BERT-base` preset shows base formulas (emb `23,837,184`, layers `12 ×
  7,087,872 = 85,054,464`, pooler `590,592`, MLM `622,650`, NSP `1,538`).
  Preset mapping: `Tiny` = Tiny scale with all five parts on (129,798);
  `Backbone` = Tiny scale with Embeddings + Encoder layers on (120,960); `+
  pooler` = Tiny scale with Embeddings + Encoder layers + Pooler on (125,120);
  `BERT-base` = BERT-base scale with all five parts on (110,106,428). Preset
  buttons ≥ 36px; part toggles ≥ 44px; keyboard Enter/Space. Counter/tray are
  plain outputs; the single live region belongs to the check.
- **Check:** prompt: "Which two parts are used for pretraining only?" Options
  (multi-select buttons ≥ 44px): `MLM head`, `NSP head`, `Pooler`, `Encoder
  layers`; `Check` button. Answer: `MLM head` + `NSP head`. Nudges (first
  matching rule in this order) — Pooler selected: "The pooler stays:
  fine-tuned [CLS] classifiers read its pooled row."; Encoder layers selected:
  "The encoder trunk stays in every fine-tuned copy."; only MLM: "One more:
  the NSP head is also dropped at fine-tuning time."; only NSP: "One more:
  the MLM decoder is replaced by a task head."; none selected: "Pick two: the
  two heads that sit on top only for pretraining."; correct: "Yes — MLM and
  NSP are pretraining heads. Fine-tuning swaps in a task head; the backbone
  and pooler stay." Reveal: "Pretraining-only
  heads: MLM (extra 4,548 on Tiny) and NSP (130). Keep backbone 120,960 +
  pooler 4,160 = 125,120 when fine-tuning." Tap/keys: toggle buttons,
  `aria-pressed`, then `Check`; editable after a nudge; one live announcement.
- **Snippet (`count_bert.py`):**

```python
def count_bert(V, C, L, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C          # tokens + positions + segments + LN
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    backbone = emb + L * layer
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V                 # dense + bias + LN + tied-decoder bias
    nsp = C * 2 + 2
    return emb, layer, backbone, pooler, mlm, nsp, backbone + pooler + mlm + nsp

e, l, bb, pool, mlm, nsp, total = count_bert(260, 64, 2, 256, 64)
print("embeddings", e, "| per layer", l, "| backbone", bb)
print("pooler", pool, "| MLM extra", mlm, "| NSP", nsp, "| Tiny", total)
print("BERT-base", count_bert(30522, 768, 12, 3072)[-1])
```

  Output:

```
embeddings 20992 | per layer 49984 | backbone 120960
pooler 4160 | MLM extra 4548 | NSP 130 | Tiny 129798
BERT-base 110106428
```

  Point at: `4 * (C * C + C) + 4 * C` — four attention matrices with biases
  plus two LayerNorm pairs; `mlm = ... + V` — only the decoder bias is new
  because the decoder weight is tied to E.
- **Numbers & provenance:** all counts from canon (`TINY`, `BERT_BASE`);
  snippet output from run above; lab quirk (NSP zero gradient, pooler unused
  by MLM) from `scripts/tiny_bert_lab.py`.
- **Hand-drawn:** arrow note `lab: NSP counted, not trained`; bracket grouping
  `backbone + pooler = 125,120`; taped tag `12 × 7,087,872` on the BERT-base
  preset; pencil circle around `MLM` and `NSP` heads.
- **Avoid:** exploded blueprint sheet with drag-to-order slips or route stub
  (GPT-2 1.3); workbench balance scale (Llama 1.3); type-case wall (6.2);
  leaving the reader thinking Tiny has no pooler or NSP head (it has both).
- **Hints:** pinned parts arrays for Tiny and BERT-base; `preset` state maps
  to a set of on-parts and a scale; `aria-pressed` on parts; formulas from
  `TINY`/`BERT_BASE`/`fmt`.

---

## Chapter specs — Lesson 2: Three stamps

### 2.0 — Sum · "Three lookup tables, added."

- **Copy (41 words):** "Each slot becomes one vector by looking up three rows:
  its token in E, its position in P, and its segment in S. Add the three rows.
  No mixing yet — just one row from each table, summed element by element."
  Labels: pad names `E · token pad`, `P · position pad`, `S · segment pad`;
  slot readout `token`, `position`, `segment`, `sum = x`; strip label
  `toy 8-wide rows · base is 768 wide`; `no mixing yet`.
- **Scene:** 608 — a numbered paper strip of 7 slots (`[CLS] the cat [SEP] it
  slept [SEP]`) across the top; below, three ink pads in a row (token E,
  position P, segment S) each stamping its 8-number row onto a card for the
  selected slot; a fourth column shows the sum `x[slot]` with carry marks.
  Default slot 4 (`it`): `E[2009]`, `P[4]`, `S[1]` rows and sum `[-2, -3, -2,
  2, -2, -2, 2, -4]`. 480 — pads become three columns with the sum card to the
  right. 350 — pad rows stack vertically (three stamped strips + sum strip).
  280 — numbers in a 4×2 mini-grid per stamp, sum strip below; slot buttons
  become 7 chips wrapping 4+3. Reduced-motion static pose: slot 4 selected
  with all three stamped strips and the sum visible; stamp-press animation
  (≤ 250ms) runs only under `no-preference`.
- **Interaction & a11y:** seven slot buttons (≥ 44px, `aria-pressed`) switch
  the displayed rows using the pinned 2.0 fixture table; keyboard Tab/Enter/
  Space. Pads are decorative (not buttons). Readout is a plain output; no
  live region (reserved for the check).
- **Check:** prompt: "`it` sits at slot 4. Its card is stamped with `E[2009]`,
  `P[4]` and `S[0]`. Which stamp is wrong?" Options: three real buttons
  `Token`, `Position`, `Segment`. Answer **Segment** (should be `S[1]`).
  Nudges — Token: "`E[2009]` is right for `it`. Check the segment stamp
  against the slot's place in the pair."; Position: "Slot 4 is `it`'s
  position, so `P[4]` is right."; Segment (correct): "Yes — `it` opens
  sentence B, so its stamp is `S[1]`, not `S[0]`." Reveal: "`E[2009] + P[4] +
  S[1] = [-2, -3, -2, 2, -2, -2, 2, -4]`. The third stamp must be S[1]."
  Tap/keys: three buttons ≥ 44px, Enter/Space; retries open; one live
  announcement.
- **Snippet (`sum.py`):**

```python
import numpy as np

rng = np.random.default_rng(0)
E = rng.integers(-2, 3, (12, 8))      # token rows
P = rng.integers(-2, 3, (16, 8))      # position rows
S = rng.integers(-2, 3, (2, 8))       # segment rows
ids  = np.array([1, 4, 7, 2, 9, 5, 2])
segs = np.array([0, 0, 0, 0, 1, 1, 1])
pos  = np.arange(len(ids))
x = E[ids] + P[pos] + S[segs]         # (7, 8)
print(x.shape, "slot4", x[4].tolist())
print("row sums", x.sum(1).tolist())
```

  Output:

```
(7, 8) slot4 [4, 1, 2, 1, 0, 2, 2, -1]
row sums [0, -11, 7, 1, 11, -4, 3]
```

  Point at: `x = E[ids] + P[pos] + S[segs]` — three lookups, one add, shape
  (7, 8); `pos = np.arange(len(ids))` — positions count from 0. The snippet
  uses its own small `(12,8)/(16,8)` fixture; the UI uses the pinned 2.0
  fixture table in canon.
- **Numbers & provenance:** UI fixture pinned in canon; snippet output from
  run above; real ids 101/1996/4937/102/2009/7771/102.
- **Hand-drawn:** arrow note `one row from each table`; pencilled brackets
  aligning the three 8-number stamp rows; small note `sum = x`; underlined
  `No mixing yet`.
- **Avoid:** card catalog (GPT-2 2.0); coat-check ticket rack (Llama 2.0);
  sorting bins or ticket punch; showing any attention or LayerNorm in this
  scene (they come later).
- **Hints:** four pinned tables (`E_ROWS`, `P_ROWS`, `S_ROWS`, `SUMS`) keyed
  by slot 0–6; slot buttons with `aria-pressed`; stamp rows generated as
  flex/grid cells; no emoji.

### 2.1 — LayerNorm · "Post-norm first, then out."

- **Copy (39 words):** "Adding a sublayer keeps piling numbers onto the same
  row. Left alone, the row's spread grows from sublayer to sublayer.
  LayerNorm clamps each row back to mean 0 and std 1. BERT clamps after the
  add, not before it."
  Labels: clamp positions `Before add` / `After add`; chart axes `sub-layer
  add (1–12)` and `row std`; readouts `mean 0.0`, `std 1.0`; formula tags
  `x + sub(x)` → `LayerNorm` (post) vs `LayerNorm(x)` → `+ x` (pre); margin
  note `ε = 1e-12 in real BERT`; tape note `add first, clamp second`.
- **Scene:** 608 — a cast-iron bookbinder's press in side view: a paper row
  slides under a brass clamp bar. The clamp has two rail stops, `Before add`
  and `After add` (default `After add`); to the right a pinned 12-spine chart
  (hand-drawn line with circle markers, y-axis 0–6, x 1–12) plots row std at
  each sublayer add. In `After add` the line is flat at 1.0
  (each point labelled `1.0`, readout `mean 0.0 · std 1.0`); in `Before add`
  the line climbs through the pinned trace to `5.625` at point 12 (readout
  `std climbs to 5.625`). 480 — chart moves below the press. 350 — press
  shrinks to a labelled diagram, chart full width with only points 1, 6, 12
  labelled. 280 — press becomes a compact 2-line formula with clamp icon;
  chart mini with `1.0` endpoint in post mode and `5.63` endpoint in pre mode;
  endpoints remain labelled. Reduced-motion static pose: `After add`, flat
  line, all labels visible; moving the clamp snaps instantly.
- **Interaction & a11y:** two real buttons `Before add` / `After add`
  (`aria-pressed`) OR a drag handle with the same two buttons as its fallback
  — the buttons are required. ≥ 44px. Chart is an SVG with `role="img"` and an
  `aria-label` naming the endpoint values. Readout plain output; live region
  reserved for the check.
- **Check:** two hand-drawn bookplates: `Normalise, then add` and `Add, then
  normalise`. Prompt: "Tap the bookplate that matches BERT." Answer: **Add,
  then normalise**. Nudges — "Normalise, then add": "That's pre-LN (GPT-2 and
  Llama 3). BERT clamps after the add: LN(x + sublayer(x))."; "Add, then
  normalise" (correct): "Yes — add first so the residual joins the stream,
  then LayerNorm clamps the sum. That is post-LN." Reveal: "`y = LayerNorm(x +
  sublayer(x))`. The sum is normalised: row mean 0, std 1." Tap/keys:
  bookplates are buttons ≥ 44px, Enter/Space; retries open; one live
  announcement.
- **Snippet (`layernorm.py`):**

```python
import numpy as np

def layernorm(x, g, b, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

rng = np.random.default_rng(0)
x = rng.normal(0, 1, (2, 4, 8))         # (B, T, C)
W = rng.normal(0, 0.1, (8, 8))
g, b = np.ones(8), np.zeros(8)
y = layernorm(x + x @ W, g, b)          # post-LN: add, then normalise
print(y.shape)
print("row means", np.round(y.mean(-1), 3).tolist())
print("row stds ", np.round(y.std(-1), 3).tolist())
```

  Output (paste exactly, including `-0.0`):

```
(2, 4, 8)
row means [[0.0, -0.0, 0.0, -0.0], [0.0, 0.0, -0.0, -0.0]]
row stds  [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
```

  Point at: `x + x @ W` inside `layernorm(...)` — add then normalise
  (post-LN); `eps=1e-12` — real BERT's ε (the Tiny lab uses 1e-5; the
  difference is invisible here). Say once that the embedding LayerNorm also
  sits right after the three-stamp sum, before layer 1.
- **Numbers & provenance:** chart trace pinned in canon; snippet output from
  run above; ε 1e-12 from the BERT-base config; lab ε 1e-5 from
  `scripts/tiny_bert_lab.py`.
- **Hand-drawn:** brass clamp with two rail stops; taped note `add first,
  clamp second`; margin note `ε = 1e-12 in real BERT`; pencil arrow from
  traced line at 5.625 to `pre-LN` label.
- **Avoid:** wobbly bar stack + ruler + gamma/beta sliders (GPT-2 2.2);
  compressor / VU rack (Llama 2.1); a watermill or letterpress here (4.1/4.3
  own those); showing LayerNorm changing the mean without a residual.
- **Hints:** `clamp` state boolean; pinned `PRE_STD` array and `POST_STD`;
  SVG polyline; formula line changes with state; no canvas.

### 2.2 — 80/10/10 · "Hide, swap, or leave alone."

- **Copy (51 words):** "Before the encoder sees a sentence, BERT chooses about
  15% of its tokens as targets. A chosen token is not always hidden: 80% of
  the time it becomes [MASK], 10% it is swapped for a random word, and 10% it
  is left alone. Either way the label stays the original word."
  Labels: `target`, `label stays`; bins `80% · [MASK]`, `10% · random word`,
  `10% · unchanged`; strip tokens `the cat sat on the warm red mat and it
  slept today`; borrowed words readout (`today` for slot 5, `cat` for slot 6);
  tally card `100 draws: 73 mask · 11 random · 16 same`; notes `2 of 12 sampled
  here` and `label never moves`; `15% chosen`.
- **Scene:** 608 — a post-office sorting desk: a 12-slot paper strip across
  the top with slots 5 (`warm`) and 6 (`red`) tagged with pinned target tags;
  tapping a target cycles its fate `[MASK] → borrowed word → same`. Under it,
  three canvas bins labelled 80% / 10% random word / 10% unchanged collect
  small fate slips from the two targets; to the right a pinned tally card
  shows 100 stacked pen marks: 73 in the 80% column, 11 in random, 16 in same.
  Default state matches snippet seed 1: slot 5 `[MASK]`, slot 6 `same`
  (displayed `red` with target tag still `red`). Borrowed-word swaps: slot 5
  → `today`; slot 6 → `cat`. 480 — strip wraps after 6 tokens, tally card
  below bins. 350 — strip wraps 2 lines; bins 3 columns with narrower
  labels; tally card full width. 280 — strip wraps 3 lines; bins stack as 3
  rows; tally card simplified to three counts with pen-mark rows. Reduced-
  motion static pose: default fates; no flying slips; toggles snap.
- **Interaction & a11y:** two target-slot buttons (≥ 44px, `aria-label` names
  current fate and true target) cycle fate on click/Enter/Space; bins update
  with a text tally (`1 in 80% · 0 random · 1 same` style, not colour alone);
  the tally card is static and never changes. Plain output; live region
  reserved for check.
- **Check:** three fate cards `[MASK]`, `random word`, `same word`; three bins
  `80%`, `10% random`, `10% same`. Tap a card (select) then a bin (place) —
  cards and bins are real buttons (≥ 44px, `aria-pressed`); or use the
  per-card three-bin button rows on narrow widths if simpler, keeping all
  targets ≥ 44px. `File them` button. Answer: `[MASK]` → 80%, `random word` →
  10% random, `same word` → 10% same. Nudges — `[MASK]` not in 80%: "`[MASK]`
  must be filed in the 80% bin — it is the main fate."; `random word` not in
  10% random: "A borrowed word is the 10% random swap."; `same word` not in
  10% same: "Leaving the word unchanged is the third fate, 10%."; correct:
  "Yes — 80% [MASK], 10% random word, 10% unchanged. The true target stays in
  the label either way." Reveal: "15% of tokens are chosen; each chosen token
  becomes [MASK] 80% of the time, a random word 10%, or stays the same 10%."
  Tap/keys: select + place with Enter/Space, Escape clears a selection; one
  live announcement; retries free.
- **Snippet (`masking.py`):**

```python
import numpy as np

tokens = ["the", "cat", "sat", "on", "the", "warm", "red", "mat", "and", "it", "slept", "today"]
rng = np.random.default_rng(1)
picked = np.sort(rng.choice(12, size=2, replace=False))   # 15% of 12 = 2 targets
u = rng.random(2)
fates = np.where(u < 0.80, "[MASK]", np.where(u < 0.90, "random token", "same"))
print("targets:", [tokens[i] for i in picked])
print("fates  :", fates.tolist())

rng = np.random.default_rng(0)
u = rng.random(100)
print("100 draws:", int((u < .8).sum()), "mask |", int(((u >= .8) & (u < .9)).sum()), "random |", int((u >= .9).sum()), "same")
```

  Output:

```
targets: ['warm', 'red']
fates  : ['[MASK]', 'same']
100 draws: 73 mask | 11 random | 16 same
```

  Point at: `u < 0.80 ... u < 0.90 ...` — the 80/10/10 split in two nested
  `np.where`; the fixed 100-draw tally is a separate `default_rng(0)` sample,
  not the two targets' fates. Note `random token` in the snippet label vs
  `random word` in the UI copy — keep each exact where it appears.
- **Numbers & provenance:** 15%, 80/10/10 from the BERT paper; snippet output
  from run above; tally 73/11/16 from `default_rng(0)`, `rng.random(100)`;
  targets 5/6 and default fates from seed 1.
- **Hand-drawn:** two target tag shapes (circle for slot 5, square for slot
  6) that never change; arrow note `label stays warm`; taped tally card with
  pen marks; margin note `fine-tuning has no [MASK]`.
- **Avoid:** three-bin sorting desk repeated in 5.0 (ticket punch is
  different); receipt / returns (GPT-2 2.3); turntables (Llama 2.2); implying
  the 10% same slot is ignored (it still pays the loss); calling the random
  word "wrong".
- **Hints:** `fate = 0 | 1 | 2` per target; `BORROWED = {5: "today", 6:
  "cat"}`; bins count current target fates; tally card is fixed from snippet.

### 2.3 — Padding · "Ignore the padding."

- **Copy (49 words):** "A batch is a rectangle, so shorter sentences get [PAD]
  slots until every row is the same length. But a pad is not a word. Before
  softmax, BERT adds a huge negative number to every pad key, which pushes its
  weight to 0.000 and lets the real weights renormalise."
  Labels: `Row A · 5 real + 3 pad`, `Row B · 4 real + 4 pad`; `mask`; `Mask
  applied`; readouts `raw softmax` / `masked softmax`, `pad weight max 0.000`,
  `row sum 1.000`; note `0 turns into −1e9 in the score`; note `only code
  scrolls` not needed.
- **Scene:** 608 — a window light-box with two stacked sentence strips, row A
  (5 real tokens + 3 pad slots) and row B (4 real tokens + 4 pad slots). Pad
  slots sit under blackout roller blinds (drawn translucent; blinds down =
  mask 0). Below the active row are eight perforated mask-bit switches
  (`0 1`, clickable; default for row A `1 1 1 1 1 0 0 0`, for row B `1 1 1 1
  0 0 0 0`; row tabs `Row A` / `Row B` are buttons, default Row A) and a
  `Mask applied` toggle (default on). Weights section: 8 hand-drawn bars from
  the pinned scores; toggle off → raw `[0.100, 0.149, 0.332, 0.135, 0.082,
  0.074, 0.067, 0.061]` (pads carry nonzero weight); toggle on → masked
  `[0.125, 0.187, 0.416, 0.169, 0.103, 0.000, 0.000, 0.000]` (pad weights
  0.000, row sum 1.000). Bits the user flips recompute the masked weights
  live from the same eight scores: masked weights = softmax(scores +
  (1 − bit) × −1e9); bit 0 hides that key (label `hidden`). 480 — rows stack
  tighter; the eight mask bits use 44px targets and wrap to two rows of 4 at
  ≤ 350. 350 — weight bars become a numbered list; mask bits 4×2.
  280 — rows as token chips; mask bits 4×2; weights 2 columns of 4 (label +
  value). Reduced-motion static pose: Row A, mask `11111000`, `Mask applied`
  on, masked weights shown; blinds snap.
- **Interaction & a11y:** row tabs, 8 bit buttons (`aria-pressed`, ≥ 44px),
  `Toggle` for `Mask applied` (≥ 44px); keyboard Enter/Space; `aria-label` on
  each bit ("mask bit for slot 6: pad, currently 0"). Weights readout plain
  output; live region reserved for check. Note: when a real-token bit is
  flipped to 0 it hides too — show a small label `hidden key` on that bar.
- **Check:** prompt: "Write the mask for 4 real tokens followed by 2 pads."
  Options (four 6-bit chip buttons): `[1, 1, 1, 1, 0, 0]` (answer), `[1, 1,
  0, 0, 0, 0]`, `[0, 0, 1, 1, 1, 1]`, `[1, 1, 1, 1, 1, 1]`. Nudges — `[1,
  1, 0, 0, 0, 0]`: "That's 2 real + 4 pads. We need 4 real + 2 pads.";
  `[0, 0, 1, 1, 1, 1]`: "You put the pads at the front; padding sits at the
  end on the right."; `[1, 1, 1, 1, 1, 1]`: "All ones says every slot is a
  real token. Two of these slots are pads."; correct `[1, 1, 1, 1, 0, 0]`:
  "Yes — one for each real token, zero for each pad: `[1, 1, 1, 1, 0, 0]`."
  Reveal: "Mask `[1, 1, 1, 1, 0, 0]`. Inside attention, a 0 becomes `-1e9`
  added to that key's score, so pad weights come out 0.000." Tap/keys: option
  buttons ≥ 44px, retries free, one live announcement.
- **Snippet (`padding.py`):**

```python
import numpy as np

scores = np.array([[1.2, 1.6, 2.4, 1.5, 1.0, 0.9, 0.8, 0.7]])   # (1, 8): 5 real + 3 pads
mask   = np.array([1, 1, 1, 1, 1, 0, 0, 0])                      # 1 real, 0 pad

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

raw   = softmax(scores)
clean = softmax(scores + (1 - mask) * -1e9)
print("raw   ", np.round(raw[0], 3))
print("masked", np.round(clean[0], 3))
print("pad weight max", round(float(clean[0, 5:].max()), 3), "| row sum", round(float(clean.sum()), 3))
```

  Output:

```
raw    [0.1   0.149 0.332 0.135 0.082 0.074 0.067 0.061]
masked [0.125 0.187 0.416 0.169 0.103 0.    0.    0.   ]
pad weight max 0.0 | row sum 1.0
```

  Point at: `(1 - mask) * -1e9` — zeros for real keys, a huge negative for
  pads, added before softmax; `clean.sum()` — real weights renormalise to 1.
- **Numbers & provenance:** pinned 2.3 score/mask fixture from canon; raw and
  masked outputs from run above (4.3/3.3 read `scores + (1 - mask)[:, None,
  None, :] * -1e9` for batches); row B mask is an illustrative extra, not in
  the snippet.
- **Hand-drawn:** blackout blinds over pad slots with a small pull-cord; note
  `0 → −1e9` with an arrow to the score row; pencilled sum `row sum 1.000`;
  taped bit strip with two shapes for 1 (filled dot) and 0 (open dot).
- **Avoid:** rolling receipt (GPT-2 2.3); climbing rope (Llama 2.3); louvre
  grid (Llama 3.1) — blinds here cover slots, not score cells; claiming pad
  slots get probability zero from `score 0` instead of masking.
- **Hints:** bit state `number[]`; compute masked weights locally in JS with
  the same formula; pinned `RAW` / `MASKED` for the default; `Toggle` for
  `Mask applied`; row tabs buttons; avoid floats drifting labels — format 3dp.

---

## Chapter specs — Lesson 3: Both ways

### 3.0 — Q · K · V · "Questions, keys, values — no curtain."

- **Copy (61 words):** "Each token makes three projections: a query (what I'm
  looking for), a key (what I offer) and a value (what I pass on if chosen). A
  query meets every key and gets a weight. GPT-2 pins a curtain over the
  future; BERT leaves the whole table open, so every seat can talk to every
  other seat — both directions, no curtain."
  Labels: `query seat`; `Causal curtain` toggle (offText `Open table`, onText
  `Causal curtain`); shape tags `x (1, 7, 768)` → `q, k, v (1, 12, 7, 64)` →
  `scores (1, 12, 7, 7)`; tiny aside `Tiny: 4 heads × 16`; bias tag `+ bq, bk,
  bv, bo (in counts · omitted in snippets)`; margin note `no seat is hidden`.
- **Scene:** 608 — an overhead round table with 7 seat buttons around it
  (`[CLS] the cat [SEP] it slept [SEP]`) and a crystal query pin; the active
  query seat sends drawn threads to all 7 seats, each labelled with its 3dp
  weight from the pinned 7×7 table. Default query seat 4 (`it`): threads `cat
  0.46`, `slept 0.22`, itself 0.12, `[SEP]` 0.07, `[CLS]` 0.06, `the` 0.04,
  `[SEP]` 0.03. `Causal curtain` on draws a hatched curtain over seats after
  the query and renormalises the visible weights (query 4: `cat 0.648`, itself
  0.169, `slept` 0 — hidden seats labelled `hidden`). Shape strip below the
  table. 480 — shape tags wrap 2 lines; table keeps 7 seats. 350 — table
  becomes a row of 7 seat chips + weight list; curtain shown as hatched chips
  `hidden`. 280 — seat chips wrap 4+3; weights become a 2-column list with
  the active query's row; shapes stacked. Reduced-motion static pose: default
  query `it`, `Open table`; all threads and labels drawn statically; clicks
  and toggle snap instantly.
- **Interaction & a11y:** 7 seat buttons ≥ 44px (`aria-pressed` on the active
  query, `aria-label` "make cat the query"); `Toggle` for `Causal curtain`
  (≥ 44px). Query row and modes use the pinned 7×7 table; causal renormalises
  seats 0..q. Plain output for weights; no live region (check owns it).
  Multiplying `q` by every `kᵀ` is mentioned in copy; the scene shows the
  resulting weights, not raw scores.
- **Check:** prompt "T = 8 tokens. No future, no curtain. Which grid matches
  BERT's attention?" Options are three hand-drawn mini-grid buttons with text
  labels: A `Full square · 64 cells` (answer), B `Triangle + diagonal · 36
  cells`, C `Strict triangle · 28 cells`. Nudges — B: "That's a causal
  triangle — GPT-2's pattern. BERT has no future to hide."; C: "Strict
  triangle blocks the diagonal too. In BERT a token can look at itself and
  both sides."; A (correct): "Right — 8 × 8 = 64 cells. No seat hides from
  another, so every one of the 64 cells can carry weight." Reveal: "A — 64
  cells: every query looks at all 8 tokens, itself included." Tap/keys:
  options are buttons ≥ 44px; Enter/Space; retries free; one live
  announcement.
- **Snippet (`qkv.py`):**

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 6, 8, 2
D = C // H
x = rng.normal(0, 1, (B, T, C))                           # (1, 6, 8)
Wq, Wk, Wv = (rng.normal(0, 0.3, (C, C)) for _ in range(3))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)    # (1, 2, 6, 4)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)         # (1, 2, 6, 6)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)                       # full: no mask
print(q.shape, scores.shape)
print("row sums:", round(float(attn.sum(-1).min()), 3), round(float(attn.sum(-1).max()), 3))
print("non-zero cells:", int((attn > 0).sum()), "of", attn.size)
```

  Output:

```
(1, 2, 6, 4) (1, 2, 6, 6)
row sums: 1.0 1.0
non-zero cells: 72 of 72
```

  Point at: `.reshape(B, T, H, D).transpose(0, 2, 1, 3)` — heads get their own
  lane; there is no `triu`/mask line — every one of the 72 cells is live. The
  snippet's `(1, 2, 6, 4)` is a tiny shape demo; the scene shows BERT-base
  tags.
- **Numbers & provenance:** pinned 7×7 weight table and causal example from
  canon; snippet output from run above; 64/36/28 from 8×8 counting.
- **Hand-drawn:** crystal query pin at the active seat; arrow note `no seat
  is hidden`; tiny bias tag; hatched curtain swatch labelled `not BERT`.
- **Avoid:** library slips / three-card fan (GPT-2 3.0); cutting mat (Llama
  3.0); lens tray (3.2) or chutes (6.0); using the word "self-attention" to
  mean causal.
- **Hints:** pinned `WEIGHTS[7][7]`; `causalRow(q)` slices 0..q and
  renormalises; threads as SVG lines with label chips; seat buttons around an
  oval using absolute positioning at 608, normal flow below 350.

### 3.1 — Scores · "A full grid of looks."

- **Copy (58 words):** "Attention scores are dot products: each query meets
  every key, scaled by 1/√d. Softmax turns one row of six scores into six
  weights that sum to 1. With no future to hide, all 36 cells of the 6 × 6
  grid stay live — the full square. A bigger divider flattens the row; a
  smaller one sharpens it."
  Labels: `Score divider` slider; row buttons `0 [CLS]`, `1 the`, `2 cat`,
  `3 [SEP]`, `4 it`, `5 slept`; toggle `Full grid` / `Causal`; cell legend
  `weight (3dp)`; readout `row 0 top weight 0.341`; margin note `÷ √d keeps
  dot products calm`; note `rows sum to 1`.
- **Scene:** 608 — a weaver's pattern card on a wooden stand: a 6×6 heat grid
  of cells with hand-drawn weave shading + 3dp weight numbers, row buttons
  down the left, `Score divider` slider and `Full grid / Causal` toggle
  alongside. Default: row 0, divider 1.0, Full grid; row 0 weights `[0.341,
  0.279, 0.153, 0.103, 0.069, 0.056]`, top weight 0.341. Divider divides the
  pinned raw scores before softmax; readout updates. Causal mode hides cells
  above the diagonal behind a hatched weave (`curtain`, 21 live cells of 36;
  row 0 collapses to 1.000; renorm lower triangle). 480 — grid left, controls
  right below. 350 — grid full width, cells square; unused cells show `·`
  when causal. 280 — show a mini 6 × 6 shade matrix above a 6-row weight list
  (one chip per cell showing the 3dp number, ≥ 44px tall), so no page overflow
  and no horizontal scroll. Reduced-motion static pose: row 0, divider 1.0,
  full grid, weights shown; slider moves instant.
- **Interaction & a11y:** 6 row buttons (≥ 44px, `aria-pressed`); `Slider`
  `Score divider` min 0.5 max 3.0 step 0.1 default 1.0 (`valueText` includes
  divider + top weight); `Toggle` `Grid` offText `Full grid` onText `Causal`.
  Keyboard: native range arrows/Home/End; Enter/Space on row buttons and
  toggle. Cells are plain elements with an `aria-label` on the grid; the grid
  readout is plain text.
- **Check:** a live slider goal on row 0 (`[CLS]`), full grid: "Slide Score
  divider until row 0's top weight drops below 0.25." Pass condition: row 0
  top weight `< 0.25` (first reached at divider 2.1: 0.247; divider 2.0 gives
  0.251; 3.0 gives 0.222). While the top weight is still ≥ 0.25, show the
  nudge template "Not yet — {top} at {divider} is still above 0.25. Nudge the
  divider a little higher." (at 2.0: "Not yet — 0.251 at 2.0 is still above
  0.25. Nudge the divider a little higher."; update at each slider stop, not
  on every emission). On pass: mint stamp +
  "Split — 0.247 is under 0.25. A wider divider flattens the row: 0.341 →
  0.247." Stamp persists once earned. Reveal: "Dividing scores by 2.1 before
  softmax drops the top weight from 0.341 to 0.247 — under 0.25." Keyboard/
  tap: slider is native and sits in a touch row ≥ 44px tall (`aria-valuetext`
  "divider 2.1, top weight 0.247"); provide `−` / `+` step buttons (≥ 44px)
  stepping 0.1 as a tap fallback; one live region announces the crossing (not
  every 0.1 tick).
- **Snippet (`scores.py`):**

```python
import numpy as np

rng = np.random.default_rng(1)
T, D = 6, 4
q, k = rng.normal(0, 1, (T, D)), rng.normal(0, 1, (T, D))
scores = q @ k.T / np.sqrt(D)                  # (6, 6) full square

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

full = softmax(scores)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
causal = softmax(np.where(future, -1e9, scores))
print("full  :", int((full > 0).sum()), "cells, row sums", np.round(full.sum(1), 1).tolist())
print("causal:", int((causal > 1e-6).sum()), "cells, row sums", np.round(causal.sum(1), 1).tolist())
```

  Output:

```
full  : 36 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
causal: 21 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

  Point at: `full = softmax(scores)` — BERT's full square; the `causal` lines
  are shown only to count what BERT is *not* doing (36 vs 21 cells). The UI
  grid uses its own pinned raw-score fixture from canon, not this random draw.
- **Numbers & provenance:** pinned 6×6 raw scores, weights and divider sweep
  from canon; snippet output from run above; 21 = 6+5+4+3+2+1.
- **Hand-drawn:** woven grid with visible warp/weft ticks; wooden slider
  labelled `Score divider`; margin note `÷ √d keeps dot products calm`; pencil
  underline under `0.247`.
- **Avoid:** folding screen / divider (GPT-2 3.1); shutter/louvre (Llama 3.1);
  fresh-grid quiz card; showing causal as the default; hiding the raw scores
  when the divider changes (keep a small `scores ÷ d` line).
- **Hints:** `divider` state number; compute weights locally
  `softmax(RAW[row].map(v => v / divider))`; `causal` boolean gates cells;
  pass-state flag for the check stamp; announce only the threshold crossing.

### 3.2 — 12 heads · "Twelve readers, one table."

- **Copy (56 words):** "One attention pattern is not enough. BERT-base runs 12
  heads side by side: each takes the same 768-wide row, looks through its own
  64-wide slice, and attends differently. Head 4 pins almost all of its [CLS]
  weight on [CLS] itself. Afterwards the 12 outputs (12 × 64) are stitched
  back into 768 and mixed by Wo."
  Labels: lens tray `heads 0–11`; `selected head`; pinned card `Head 9 · pinned
  second lens`; `Merge heads` toggle; shape tags `(T, 12, 64) → (T, 768) →
  @ Wo + bo`; tiny aside `Tiny: 4 heads × 16`; readout `[CLS] row sum 1.000`;
  margin note `same row, 12 slices of 64`.
- **Scene:** 608 — an optician's tray of 12 numbered magnifying lenses (2 × 6
  buttons, ≥ 44px) on a reading stand; the selected lens opens into an arc
  diagram: `[CLS]` at the top, arcs to the 7 tokens `[CLS] the cat [SEP] it
  slept [SEP]` with 3dp weights. Default selected head 4: `[CLS] 0.62`, `the
  0.08`, `cat 0.05`, `[SEP] 0.10`, `it 0.04`, `slept 0.06`, `[SEP] 0.05`. A
  pinned card beside it keeps `Head 9`: `[CLS] 0.21`, `the 0.05`, `cat 0.07`,
  `[SEP] 0.18`, `it 0.06`, `slept 0.08`, `[SEP] 0.35`. The `Merge heads`
  toggle switches a shape strip from split `(T, 12, 64)` to merged `(T, 768)`
  then `@ Wo + bo`. 480 — pinned card moves below the arcs; tray 2 × 6 stays.
  350 — arcs become a 7-row horizontal bar list with weights; tray 3 × 4.
  280 — tray 4 × 3 lenses (≥ 44px); arcs replaced by a compact 7-cell grid
  (token + 3dp number); pinned card stays visible as 2 columns of text.
  Reduced-motion static pose: head 4 selected, head 9 card visible, merge off;
  selection/merge snaps.
- **Interaction & a11y:** 12 lens buttons (≥ 44px, `aria-pressed`; label "head
  9"); `Toggle` `Merge heads` offText `Split heads` onText `Merged`; keyboard
  Tab/Enter/Space. Weights from the pinned 12×7 table; plain output; no live
  region (check owns it).
- **Check:** prompt: "In the pinned Head 4 card, which token gets the most
  weight in the `[CLS]` row?" Options (four real buttons ≥ 44px): `the`,
  `cat`, `it`, `[CLS]`. Answer **`[CLS]`** (0.62). Nudges — `the`: "Look at
  the pinned Head 4 row: `the` gets 0.08. Which cell is the brightest?";
  `cat`: "`cat` is 0.05. Head 4's [CLS] is almost fixed on one token."; `it`:
  "`it` is 0.04. Follow the 0.62."; `[CLS]` (correct): "Yes — Head 4's [CLS]
  spends 0.62 on itself; that is one reason [CLS] can summarise the sentence."
  Reveal: "Head 4, row [CLS]: [CLS] 0.62, the 0.08, cat 0.05, [SEP] 0.10, it
  0.04, slept 0.06, [SEP] 0.05." Tap/keys: option buttons, retries free, one
  live announcement.
- **Snippet (`heads.py`):**

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 7, 768, 12
D = C // H
x = rng.normal(0, 0.1, (B, T, C))
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)
merged = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
out = merged @ Wo
print("heads", H, "head_dim", D)
print(q.shape, scores.shape, merged.shape, out.shape)
```

  Output:

```
heads 12 head_dim 64
(1, 12, 7, 64) (1, 12, 7, 7) (1, 7, 768) (1, 7, 768)
```

  Point at: `.transpose(0, 2, 1, 3).reshape(B, T, C)` — stitch 12 × 64 back to
  768; `merged @ Wo` — the one final mix. The snippet's weights are random;
  the UI's 12×7 arcs are the pinned fixture from canon.
- **Numbers & provenance:** pinned 12×7 table from canon; heads 12 × 64 =
  768, Tiny 4 × 16 = 64; snippet output from run above.
- **Hand-drawn:** ink ring around the selected lens; drawn arcs from `[CLS]`
  with the heaviest arc labelled `0.62`; numbered lens rims on the tray (not
  colour codes); margin note `same row, 12 slices of 64`.
- **Avoid:** reading lamps or colour-coded head showcase (GPT-2 3.2); radio
  patch bay / GQA (Llama 3.2); split/merge slider from GPT-2; relying on
  colour for lens identity (number every lens).
- **Hints:** pinned `HEADS: number[][]` (12 × 7); lens grid buttons; arcs as
  SVG `<path>` with weights as positioned labels; pinned head-9 card always
  visible; `Toggle` for merge.

### 3.3 — In NumPy · "Bidirectional attention, line by line."

- **Copy (47 words):** "Here is bidirectional attention in one function.
  Project q, k and v; split into four heads; score every pair; turn each row
  into weights; mix the values; stitch the heads back and mix with Wo. The
  only mask is for padding — no future cells, no curtain."
  Labels: `bert_attention · split-flap board`; stage strip tags `project`,
  `scores`, `mask + softmax`, `mix + merge`; tensor strip `shape` + `first
  values`; line tag `line 10`; code walker note `click a line`; margin note
  `mask pad keys, not the future`; note `demo lines re-run the same function`.
- **Scene:** 608 — a Solari split-flap departure board showing the 25-line
  snippet, with each line clickable; to its right a narrow tensor strip shows
  the active stage name, tensor shapes and a few values:
  - lines 6–8 → `project`: `q, k, v (2, 4, 5, 16)`;
  - line 9 → `scores`: `(2, 4, 5, 5)`;
  - lines 10–12 → `mask + softmax`: `attn (2, 4, 5, 5)`, row sums 1.0, pad
    weight max 0.0;
  - lines 13–14 → `mix + merge`: `out (2, 5, 64)`;
  - lines 16–25 (demo) → final stage (`(2, 5, 64)`, row sums 1.0, pad weight
    max 0.0).
  Controls: `Back`, `Next` buttons (≥ 44px), `Play` (only when
  `usePrefersReducedMotion()` is false; hidden/disabled under reduced motion),
  default active line 14 (return) with the final tensor strip. The check's
  blank flap lives in a separate pinned "Line 10" slip beside the board (not a
  toggle of the live code). 480 — tensor strip moves below the board. 350 —
  board lines wrap with no horizontal page overflow (code may scroll inside
  its own slip); Back/Next full width. 280 — board uses the shared
  `CodeBlock` compact view with scrollable body; tensor strip as 2 stacked
  chips; Play omitted under reduced motion. Reduced-motion static pose: active
  line 14, final stage strip visible, no Play control; clicking lines updates
  instantly.
- **Interaction & a11y:** use `CodeBlock` walker mode (`code`, `label`,
  `activeLine`, `onLineClick`): lines are keyboard buttons; `Back`/`Next` move
  one line (skipping blank lines); `Play` advances one line per ~700ms and
  stops at the end, clearing its timer on unmount and never running under
  reduced motion. Tensor strip `aria-live="off"` (plain output; the one live
  region is the check). Active line has a visible marker + `aria-current`.
- **Check:** a pinned pinned line-10 slip: `scores = scores + [blank]`. Prompt:
  "Line 10 hides the padding. Which flap belongs in the blank?" Options
  (three real buttons ≥ 44px, monospace labels): A `(1 - mask)[:, None,
  None, :] * -1e9` (answer), B `np.triu(np.ones((T, T))) * -1e9`, C `mask *
  -1e9`. Nudges — B: "That's a future mask. BERT hides padding, not later
  tokens."; C: "`mask * -1e9` hits the real tokens (mask 1) and lets the pads
  through. Flip it: `(1 - mask)`."; A (correct): "Yes — `(1 - mask)` is 1
  only at pad keys, so `-1e9` sinks them and softmax gives them 0.0."
  Reveal: "`(1 - mask)[:, None, None, :] * -1e9` — zeros the real keys, kills
  the pad keys, broadcasts over batch, heads and queries." Tap/keys: flap
  buttons + Enter/Space; retries free; one live announcement.
- **Snippet (`attention.py`):**

```python
import numpy as np

def bert_attention(x, mask, Wq, Wk, Wv, Wo, H):
    B, T, C = x.shape
    D = C // H
    q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    scores = scores + (1 - mask)[:, None, None, :] * -1e9       # hide pad keys
    attn = np.exp(scores - scores.max(-1, keepdims=True))
    attn /= attn.sum(-1, keepdims=True)
    mixed = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    return mixed @ Wo, attn

rng = np.random.default_rng(0)
B, T, C, H = 2, 5, 64, 4
x = rng.normal(0, 1, (B, T, C))
mask = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
out, attn = bert_attention(x, mask, Wq, Wk, Wv, Wo, H)
print(out.shape, attn.shape)
rs = np.round(attn.sum(-1), 3)
print("row sums:", rs.min(), rs.max())
print("pad weight max:", round(float(attn[0, :, :, 4].max()), 3))
```

  Output:

```
(2, 5, 64) (2, 4, 5, 5)
row sums: 1.0 1.0
pad weight max: 0.0
```

  Point at: `scores = scores + (1 - mask)[:, None, None, :] * -1e9` — line 10,
  the only mask; `return mixed @ Wo, attn` — merge then output projection,
  returning weights for inspection.
- **Numbers & provenance:** snippet output from run above; line numbers
  counted from this exact code; stage shapes pinned in canon.
- **Hand-drawn:** split-flap letter tiles with a thin hinge line; arrow note
  `only pads are hidden`; line-10 flap drawn taped over the board; pencil
  note `(B, H, T, D) → (B, T, C)` under the merge line.
- **Avoid:** annotated code walker with bug toggles (GPT-2 3.3); execution
  microscope / lens scroll (Llama 3.3); any planted bug or "fix the code"
  framing; a causal mask anywhere.
- **Hints:** import `CodeBlock` in walker mode; stage lookup map `line →
  { name, shapes, values }`; `usePrefersReducedMotion()` gates `Play`;
  `useEffect` cleanup for the interval; the check is an independent slip.

---

## Chapter specs — Lesson 4: Encoder

### 4.0 — GELU · "A smoother switch."

- **Copy (55 words):** "Inside each encoder layer, after attention and its
  LayerNorm, sit two dense matrices. The first widens each 768-number token
  to 3,072; GELU bends every number — negatives get a small dent, positives
  pass almost untouched; the second narrows back to 768. ReLU would chop
  negatives to zero. GELU's soft curve is one of BERT's switches."
  Labels: cutters `GELU`, `ReLU`, `SiLU`; probe label `x = −1.00`; readouts
  `GELU −0.159`, `ReLU 0.000`, `SiLU −0.269`; clay strip `8 pre-activations`;
  shape tags `(5, 64) → (5, 256) → (5, 64)`; note `GELU is exact erf here`;
  note `tanh approximation agrees to ~0.001`.
- **Scene:** 608 — a pastry bench: a drawn curve card on a stand shows three
  distinct curves for x −3..3 (GELU solid, ReLU step, SiLU dashed — line
  style + labels, not colour alone); below it eight clay pieces sit at the
  pinned x values `[-2.4, -1.5, -0.8, -0.2, 0.3, 1.0, 1.8, 2.6]`, each shaped
  by the selected cutter with its 3dp value printed under it; the `Curve
  probe` slider (x −3..3 step 0.05, default −1.0) moves a vertical rule on the
  card and shows all three values at the probe. Default cutter `GELU`; table:
  GELU `[-0.020, -0.100, -0.169, -0.084, 0.185, 0.841, 1.735, 2.588]`, ReLU
  `[0.000, 0.000, 0.000, 0.000, 0.300, 1.000, 1.800, 2.600]`, SiLU `[-0.200,
  -0.274, -0.248, -0.090, 0.172, 0.731, 1.545, 2.420]`. 480 — curve and
  probe side by side above clay strip. 350 — curve full width, clay values
  list 2 columns of 4. 280 — curve simplified to probe marker + three value
  chips; clay strip 2 columns; cutter buttons stack 3 rows (≥ 44px). Reduced-
  motion static pose: GELU selected, probe at −1.0 (`GELU −0.159`, `ReLU
  0.000`, `SiLU −0.269`), all 8 clay values visible; changes instant.
- **Interaction & a11y:** three cutter buttons `GELU`, `ReLU`, `SiLU`
  (`aria-pressed`, ≥ 44px); `Slider` `Curve probe` (−3..3, step 0.05, default
  −1.0, `valueText` "x = −1.00; GELU −0.159, ReLU 0.000, SiLU −0.269");
  keyboard arrows on slider; clay pieces are plain elements (show value text).
  Use the pinned exact-erf table for the clay strip. For the arbitrary probe,
  precompute a fine 0.05-step lookup table (or implement an accurate erf helper
  in `parts.tsx`) so probe readouts match exact erf to 3dp; at the default
  x = −1.0 show GELU −0.159, ReLU 0.000, SiLU −0.269. **Do not** use a tanh
  GELU anywhere in this chapter; the lab's tanh values differ at 3dp for −2.4
  and −0.8.
- **Check:** prompt: "Tap every activation that lets a negative input through
  with a non-zero output." Options: toggle buttons `GELU`, `ReLU`, `SiLU`
  (multi-select, `aria-pressed`) + `Check` button. Answer: **GELU + SiLU**.
  Nudges — any set containing ReLU: "ReLU cuts every negative to 0.000 — look
  at the clay strip at x = −1 (GELU −0.159, SiLU −0.269)."; set `{GELU}`:
  "One more: at x = −1, SiLU gives −0.269. Tap SiLU too."; set `{SiLU}`: "One
  more: at x = −1, GELU gives −0.159. Tap GELU too."; empty: "Look at the
  clay strip at x = −1: two cutters leave a small negative dent."; correct:
  "Yes — GELU and SiLU keep a small negative dent (x = −1: −0.159 and
  −0.269); ReLU cuts negatives to 0.000. BERT uses GELU." Reveal: "GELU and
  SiLU let a little negativity through; ReLU gives 0.000 for every x < 0.
  BERT uses GELU." Tap/keys: toggle buttons, `Check`; retries free; one live
  announcement.
- **Snippet (`gelu.py`):**

```python
import math
import numpy as np

def gelu(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("GELU:", np.round(gelu(xs), 3).tolist())

rng = np.random.default_rng(0)
x = rng.normal(0, 1, (5, 64))                     # (T, 64) Tiny token rows
W1, W2 = rng.normal(0, 0.1, (64, 256)), rng.normal(0, 0.1, (256, 64))
h = gelu(x @ W1)                                  # widen to 256
y = h @ W2                                        # narrow back to 64
print("FFN:", x.shape, "->", h.shape, "->", y.shape)
```

  Output:

```
GELU: [-0.046, -0.159, 0.0, 0.841, 1.954]
FFN: (5, 64) -> (5, 256) -> (5, 64)
```

  Point at: `0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))` — exact GELU; `h = gelu(x
  @ W1)`, `y = h @ W2` — widen, bend, narrow, one token row at a time (this
  is not attention over other tokens).
- **Numbers & provenance:** pinned 3dp tables from canon (exact erf); probe
  values at −1.0 from canon; snippet output from run above; lab uses tanh
  approximation internally (canon note).
- **Hand-drawn:** three wooden cutters labelled; curve card with named line
  styles; arrow note `negatives keep a dent`; tape note `768 → 3,072 → 768`.
- **Avoid:** organ pipes / dimmer bank (GPT-2 4.0); three-channel mixing
  console / sluice gate (Llama 4.0); SwiGLU / gates; claiming original BERT
  code used erf; showing tanh-approx values in the table.
- **Hints:** pinned `XS`, `GELU`, `RELU`, `SILU` 8-value arrays; probe
  readouts from a precomputed 0.05-step table or accurate erf helper;
  `Slider` for probe; cutter buttons `aria-pressed`.

### 4.1 — Block · "Look, add, clamp — twice."

- **Copy (59 words):** "Every BERT layer is two sublayers with the same
  rhythm. First attention looks around and mixes; its result is added to x
  and the sum is clamped by LayerNorm. Then the feed-forward block bends each
  token on its own, adds that back, and clamps again. Skip the add and a 0.5
  signal shrinks to 0.0002 after twelve sublayer passes."
  Labels: acts `Act 1 · attention → add → LayerNorm`, `Act 2 · feed-forward →
  add → LayerNorm`; `Turn crank`; `Shortcut` toggle (offText `Closed`, onText
  `Open`); gauge label `depth after 12 sublayer passes`; shape sacks `x`,
  `attn_out`, `h`, `x + sub`; margin note `add first, clamp second`; note
  `toy gauge: each pass halves the signal without the add`.
- **Scene:** 608 — a two-mill watermill: a hand crank; two millstones side by
  side (stone 1 attention, stone 2 feed-forward) in a wooden frame; a millrace
  channel runs past both stones and rejoins the stream (`Shortcut` open =
  residual add; closed = stream only runs through the stones). A depth gauge
  shows `1.0` (open) or `0.0002` (closed, 0.5^12); shape sacks (`x (B,T,C)`,
  `attn_out (B,T,C)`, `h (B,T,C)`, `x + sub (B,T,C)`) sit along the race. The
  crank advances `act` 0 → 1 → 2 (Act 1 shows `x + attn_out` then LN; Act 2
  adds `FFN(x)` then LN) and loops to 0 after a small `Layer done` tag. Default
  act 0, shortcut open. 480 — stones shrink, shape sacks in a row below. 350 —
  gauge under the frame; shape sacks 2×2. 280 — mill drawn compactly;
  act labels wrap; gauge digits large; all text visible. Reduced-motion static
  pose: shortcut open, gauge `1.0`, act 0 with both act labels listed; crank
  and toggle update instantly (no water animation).
- **Interaction & a11y:** `Turn crank` button (≥ 44px) cycles acts; `Toggle`
  `Shortcut` (default on, ≥ 44px); keyboard Enter/Space. Gauge plain output;
  live region reserved for the check.
- **Check:** prompt: "Put one attention sublayer in order. Tap the strips in
  sequence, then press Stamp order." Shuffled strip order on the desk:
  `mix: attn @ v`, `LayerNorm: clamp the sum`, `score: q @ kᵀ / √d`, `add: x
  + attn_out`, `softmax: rows sum to 1`. Correct order: **`score: q @ kᵀ / √d`
  → `softmax: rows sum to 1` → `mix: attn @ v` → `add: x + attn_out` →
  `LayerNorm: clamp the sum`**. Each strip is a real button ≥ 44px; tapping
  the next correct strip moves it to the order rail with its step number;
  wrong next strip gets a nudge: step 0 "Start with the dot products: q meets
  kᵀ and divides by √d."; step 1 "Scores are raw numbers. Softmax turns each
  row into weights that sum to 1."; step 2 "Now the weights mix the values:
  attn @ v."; step 3 "The sublayer isn't done until its output is added back
  to x."; step 4 "Post-LN is last: add first, then normalise." On completing
  all five (or after `Stamp order` once the rail has five strips): mint stamp
  + reveal "`score → softmax → mix → add → LayerNorm`. Add first, clamp
  second — that's post-LN." `Clear` resets to the shuffled strip order.
  Keyboard:
  Tab/Enter/Space on strips, `Clear`, `Stamp order`; one live announcement per
  placed strip and for the result (from the single region). Retries free
  (a wrong tap just nudges and leaves the rail unchanged).
- **Snippet (`block.py`):**

```python
import math
import numpy as np

def gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))

def layernorm(x, g, b, eps=1e-12):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def block(x, p, H=2):
    B, T, C = x.shape
    D = C // H
    q = (x @ p["Wq"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = (x @ p["Wk"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    v = (x @ p["Wv"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    m = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    x = layernorm(x + m @ p["Wo"], p["g1"], p["b1"])               # attention + add + LN
    h = gelu(x @ p["W1"] + p["c1"])
    x = layernorm(x + h @ p["W2"] + p["c2"], p["g2"], p["b2"])    # FFN + add + LN
    return x

rng = np.random.default_rng(0)
B, T, C, I = 2, 4, 16, 32
x = rng.normal(0, 1, (B, T, C))
mat = lambda n, m: rng.normal(0, 0.2, (n, m))
p = dict(Wq=mat(C, C), Wk=mat(C, C), Wv=mat(C, C), Wo=mat(C, C), W1=mat(C, I), c1=np.zeros(I),
         W2=mat(I, C), c2=np.zeros(C), g1=np.ones(C), b1=np.zeros(C), g2=np.ones(C), b2=np.zeros(C))
for _ in range(2):
    x = block(x, p)
rows = x.reshape(-1, C)
print(x.shape, "| max |mean|", round(float(abs(rows.mean(1)).max()), 3), "| std", round(float(rows.std(1).min()), 3), round(float(rows.std(1).max()), 3))
```

  Output:

```
(2, 4, 16) | max |mean| 0.0 | std 1.0 1.0
```

  Point at: `x = layernorm(x + m @ p["Wo"], ...)` — add then LN (post-LN);
  `for _ in range(2)` — two blocks, every output row mean 0 and std 1.
  Projection biases `bq, bk, bv, bo` are omitted in this teaching snippet;
  they are in every parameter count.
- **Numbers & provenance:** snippet output from run above; 0.5^12 =
  0.000244140625 → `0.0002`; shape tags use symbolic `(B, T, C)`.
- **Hand-drawn:** millrace channel with directional arrows rejoin mark;
  depth-gauge dial with two marked needles (`1.0`, `0.0002`); arrow note `add
  first, clamp second`; pencil label on each millstone.
- **Avoid:** bypass conveyor or postcard (GPT-2 4.1); fat-hose plugboard
  (Llama 4.1); bookbinder's press (2.1); letterpress (4.3); pre-LN diagram;
  calling the shortcut "bypass" alone without the add-back maths; claiming 12
  layers = 24 passes for the gauge (the toy gauge counts 12 sublayer passes).
- **Hints:** `act: 0|1|2`, `shortcut: boolean`, `order: string[]` for the
  check; pinned strips array; SVG watermill with static water shapes (no
  ambient animation); `Toggle` for shortcut.

### 4.2 — Output · "Pool the [CLS], then share the dictionary."

- **Copy (60 words):** "Two desks share one directory. At the front, token ids
  read rows of E on the way in. At the back, a masked token's hidden row goes
  through a dense layer, GELU and LayerNorm, then dots against the same E to
  score every word. Pool [CLS] with tanh for sentence tasks. Untie the decoder
  and BERT-base grows by 23,440,896 numbers."
  Labels: desks `front desk · input lookup`, `back desk · MLM decoder`;
  directory wall `E`; pooler shelf `pooler · tanh([CLS] @ Wp + bp) → sentence
  tasks (6.0)`; `Tied` / `Untied` toggle; canonical six logits on cards `mat
  2.8, rug 2.2, floor 1.6, sofa 1.2, porch 0.8, moon 0.1`; totals
  `MLM extra 622,650 · total 110,106,428` (tied) → `MLM extra 24,063,546 ·
  total 133,547,324` (untied); tiny line `Tiny: 4,548 → 21,188 · 129,798 →
  146,438`; note `logits shown; probs come in 4.3`; margin note `same E at
  both doors`.
- **Scene:** 608 — a reading-room lobby with two wooden reception desks and
  one tall wall-mounted directory (`E`) between/behind them; the front desk
  takes id slips, with a paper tag `in` pointing from the directory out to
  the token strip; the back desk receives a hidden row
  `h`, runs it through three small machines (`Wd`, `GELU`, `LN`) and carries
  the result `z` to the same wall to dot against every row, producing the six
  canonical logit cards on a rail. The `Tied / Untied` toggle swaps in a
  second duplicate directory wall on the right with a price tag `+23,440,896`
  and updates totals; the tied state shows a single wall with two readers.
  Pooler shelf on the side with the tanh formula. 480 — desks side by side
  with the wall behind; logit cards 3×2. 350 — desks stack (front, back,
  pooler); wall shown once between; cards 2×3. 280 — three compact panels
  stacked; logit cards 2 columns of 3; totals wrap. Reduced-motion static
  pose: `Tied`, single directory wall, canonical logits, base totals
  `622,650` / `110,106,428`, tiny line visible; toggling instant (duplicate
  wall appears/disappears with no fly-in under reduced motion).
- **Interaction & a11y:** `Toggle` with label `Decoder`, offText `Tied`,
  onText `Untied` (default off/Tied), ≥ 44px. Directory wall and logits are
  plain outputs; no live region (check owns it).
- **Check:** prompt: "Which matrix scores the masked word in Tiny BERT?"
  Options (three real buttons ≥ 44px): `E`, `Wd`, `Wp`. Answer **`E`**.
  Nudges — `Wd`: "`Wd` makes the query (h → dense → GELU → LN). The scores
  come from dotting that query with E's rows."; `Wp`: "`Wp` is the pooler for
  [CLS] sentence tasks (6.0), not the masked-word decoder."; `E` (correct):
  "Yes — the same E that looked up the input tokens now scores every
  vocabulary row: `z @ E.T + b_dec`." Reveal: "`logits = z @ E.T + b_dec`. The
  decoder weight is E, so only a bias (`b_dec`, 260 tiny / 30,522 base) is
  new." Tap/keys: option buttons, retries free, one live announcement.
- **Snippet (`mlm_head.py`):**

```python
import math
import numpy as np

def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))

def layernorm(x, g, b, eps=1e-12):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

rng = np.random.default_rng(0)
V, C, T = 260, 64, 3
E = rng.normal(0, 0.1, (V, C))                  # shared embedding matrix
h = rng.normal(0, 1, (T, C))                    # 3 masked hidden states
Wd, bd = rng.normal(0, 0.1, (C, C)), np.zeros(C)
g, b = np.ones(C), np.zeros(C)
z = layernorm(gelu(h @ Wd + bd), g, b)          # dense -> GELU -> LayerNorm
logits = z @ E.T                                # tied decoder: weight is E
print(h.shape, z.shape, logits.shape)
print("tied extra tiny:", C * C + C + 2 * C + V, "| base:", 768 * 768 + 768 + 2 * 768 + 30522)
```

  Output:

```
(3, 64) (3, 64) (3, 260)
tied extra tiny: 4548 | base: 622650
```

  Point at: `logits = z @ E.T` — the decoder weight is the embedding matrix,
  not a new matrix; `C*C + C + 2*C + V` — only dense + bias + LN + decoder
  bias are extra (4548 tiny, 622650 base).
- **Numbers & provenance:** all counts from canon; canonical logits pinned;
  snippet output from run above; +23,440,896 = 30,522 × 768; +16,640 = 260 ×
  64.
- **Hand-drawn:** directory wall with two arrow tags (`in` / `score`); price
  tag on the untied wall; arrow note `same E at both doors`; pencil bracket
  over `Wd → GELU → LN`.
- **Avoid:** drawer tower / voting booth tied to `wte` (GPT-2 4.2); two filing
  cabinets + tray stack (Llama 4.2); hotel lobby/rooms (Mixtral ban); showing
  softmax probabilities here (logits only; probs are 4.3); implying the pooler
  is part of the MLM head.
- **Hints:** `untied` state boolean; `Toggle`; pinned six logit cards;
  duplicate directory wall rendered conditionally; totals computed from
  `BERT_BASE`, `TINY` (+ constants 23440896, 16640).

### 4.3 — Dry run · "Fill the blank, end to end."

- **Copy (56 words):** "Follow one sentence all the way through Tiny BERT.
  Tokenize and add the three stamps; run two encoder layers; take the hidden
  row at slot 6 and send it through the MLM head; softmax the six candidate
  logits. The proof sheet comes back with mat at the top — 0.444 — and a loss
  of 0.813."
  Labels: stations `1 · Tokenize + stamps`, `2 · 2 encoder layers`, `3 · MLM
  head at slot 6`, `4 · Softmax + proof`; shape tags `ids (1, 8)`, `x (1, 8,
  64)`, `h[0, 6] (1, 64)`, `z (1, 64)`, `logits (1, 260) → top six`; proof
  lines `mat 0.444, rug 0.243, floor 0.134, sofa 0.090, porch 0.060, moon
  0.030`, `loss 0.813`, `ppl 2.25`; note `260 logits → top six shown`; margin
  note `same recipe as 4.2, now with probs`; note `slot 6 ringed`.
- **Scene:** 608 — a letterpress proof press with four numbered stations in a
  row along the bed; a paper proof sheet curls out at station 4. Station 1
  shows the 8-slot strip `[CLS] the cat sat on the [MASK] [SEP]` with slot 6
  ringed and ids under it; station 2 shows two stacked roller icons labelled
  `×2`; station 3 shows the MLM head path (`h[0,6] → Wd → GELU → LN → z @
  E.T + b_dec`); station 4 shows the six hand-drawn horizontal bars with 3dp
  probabilities and `loss 0.813 · ppl 2.25`. Clicking a station selects it
  (station 4 default, all stations remain visible; selected station gains an
  ink ring + detail line). Back/Next buttons step 1–4. 480 — stations 2×2 with
  proof bars full width below. 350 — stations stack vertically as 4 numbered
  rows; bars remain. 280 — stations become 4 compact labelled steps with
  shapes; bars 6 rows (word + number); all numbers visible without scroll.
  Reduced-motion static pose: station 4 selected, all four stations and all
  six bars/labels visible; selection snaps (no press-roll animation unless
  `no-preference`).
- **Interaction & a11y:** four station buttons (≥ 44px, `aria-pressed`);
  `Back` / `Next` buttons (≥ 44px); keyboard Tab/Enter/Space; bars are plain
  SVG/divs with text values (the check has its own buttons). No live region
  needed for the demo (check owns it). **Do not import `tinyRun.json`** — this
  is the canonical hand-worked example.
- **Check:** prompt: "From the proof sheet, tap the second most likely word."
  Options: six real buttons (the six candidate rows, ≥ 44px) `mat`, `rug`,
  `floor`, `sofa`, `porch`, `moon`. Answer **`rug`** (0.243). Nudges — `mat`:
  "Top of the sheet (0.444). The runner-up is the second bar."; `floor`:
  "Third (0.134) — one step too low."; `sofa`: "Fourth (0.090) — keep
  climbing."; `porch`: "Fifth (0.060) — higher."; `moon`: "Last (0.030) —
  much higher."; `rug` (correct): "Yes — `rug` 0.243 sits second, behind `mat`
  0.444." Reveal: "`mat` 0.444 → `rug` 0.243 → `floor` 0.134 → `sofa` 0.090 →
  `porch` 0.060 → `moon` 0.030." Tap/keys: candidate buttons, retries free,
  one live announcement.
- **Snippet (`dry_run.py`):**

```python
import numpy as np

words  = ["mat", "rug", "floor", "sofa", "porch", "moon"]
logits = np.array([2.8, 2.2, 1.6, 1.2, 0.8, 0.1])
p = np.exp(logits - logits.max())
p /= p.sum()
for i in np.argsort(p)[::-1]:
    print(f"{words[i]:5s} {p[i]:.3f}")
loss = -np.log(p[0])
print(f"loss {loss:.3f}  ppl {np.exp(loss):.2f}")
```

  Output:

```
mat   0.444
rug   0.243
floor 0.134
sofa  0.090
porch 0.060
moon  0.030
loss 0.813  ppl 2.25
```

  Point at: `p = np.exp(logits - logits.max()); p /= p.sum()` — stable softmax
  over the six canonical logits; `loss = -np.log(p[0])` — cross-entropy of the
  target `mat` and `ppl = e^loss`.
- **Numbers & provenance:** `CANONICAL` from `data.ts`/canon (logits, probs,
  loss 0.813, ppl 2.25); ids from canon; snippet output from run above; 4.3
  uses canonical only, never `tinyRun.json`.
- **Hand-drawn:** proof-sheet registration marks; ink ring around slot 6;
  pencil circle around `rug` bar; margin note `260 logits → top six shown`.
- **Avoid:** control-room snake track / top-5 pane (GPT-2 4.3); theatre cue
  strip / envelope (Llama 4.3); importing lab run data; showing 260 bars;
  showing probabilities in 4.2 (keep the split clean).
- **Hints:** `station` state 1–4 default 4; pinned bars from `CANONICAL`;
  no JSON import; shape tags from `TINY`; `Back`/`Next` wrap or clamp — clamp
  with disabled ends labelled.

---

## Chapter specs — Lesson 5: Pretraining

### 5.0 — MLM loss · "Pay only at the blanks."

- **Copy (53 words):** "The encoder predicts a word at every slot, but the loss
  only listens where a ticket was punched. For each chosen slot,
  cross-entropy takes the probability of the true word: −ln(p). Average those,
  and the other slots cost nothing — even though their probabilities were
  computed. At 15%, two of twelve slots pay."
  Labels: strip heading `12-ticket sentence strip`; slider `Mask rate`;
  readout `punched` / `mean loss`; table header `fare table · per slot`;
  slot detail `target p` and `loss −ln(p)`; note `slot 6 = canonical fill-in`;
  margin note `probability computed ≠ loss paid`; note `0% → —`.
- **Scene:** 608 — a conductor's ticket punch hangs over a 12-ticket strip
  reading `[CLS] the cat sat on the [MASK] because it was tired [SEP]` in slots
  0–11. Punched slots get a drawn punch hole + slot number tag (shape + text,
  not colour alone). Below, the `Mask rate` slider (0–30% step 5, default 15)
  and a fare table listing every slot with its target probability and loss
  (3dp). Default 15%: punched slots are 6 (`[MASK]`, target prob 0.444, loss
  0.813) and 2 (`cat`, p 0.61, loss 0.494), mean `0.654`, `2 punched`. Slots
  are punched in priority order `[6, 2, 10, 3]`; punched count by rate: 0% →
  0 slots, mean `—`; 5% and 10% → 1 slot `[6]`, mean 0.813; 15% and 20% → 2
  slots `[6, 2]`, mean 0.654; 25% → 3 slots `[6, 2, 10]`, mean 0.786; 30% → 4
  slots `[6, 2, 10, 3]`, mean 0.753 (count = `Math.max(1, Math.round(12 *
  rate / 100))` for `rate > 0`, capped at 4 by the priority list). Tapping a
  slot
  selects it: the readout shows its target, probability and `−ln(p)`; when
  slot 6 is selected it also lists the canonical six candidates (`mat 0.444,
  rug 0.243, floor 0.134, sofa 0.090, porch 0.060, moon 0.030`). Default
  selected slot: 6. 480 — strip wraps to 6 + 6 slots; fare table below. 350 —
  slider full width; fare table as two-column list; punched/unpunched rows
  labelled `punched` / `not counted`. 280 — strip wraps 4 + 4 + 4; fare table
  keeps all 12 slots as compact 2-column rows (`slot · p · loss`), no bars
  and no toggle. Reduced-motion static pose: 15% selected, slots 6
  and 2 punched, slot 6 detail open, fare table visible; slider and slot
  changes snap instantly (no punch-press animation).
- **Interaction & a11y:** native `Slider` `Mask rate` (0–30, step 5, default
  15; `valueText` "15% mask rate, 2 slots punched, mean loss 0.654"); 12 slot
  buttons (≥ 44px, `aria-pressed` on the selected slot, label `slot 6 [MASK],
  punched`); punched markers include a text/aria tag. Keyboard arrows/Home/End
  on slider, Tab/Enter/Space on slots. Plain output for the readout; the one
  `aria-live="polite"` region belongs to the check.
- **Check:** prompt: "This 3-slot slip has one punched slot. Tap the slot that
  pays the loss." Slip: `[CLS]` (target prob 0.920, not punched), `[MASK]`
  (target prob 0.444, punched), `tired` (target prob 0.310, not punched).
  Options: three real slot buttons ≥ 44px. Answer **`[MASK]`**. Nudges —
  `[CLS]`: "`[CLS]` wasn't chosen for masking, so its 0.920 costs nothing.";
  `tired`: "`tired` wasn't chosen either. Only the punched slot pays."; `[MASK]`
  (correct): "Yes — the punched slot pays −ln(0.444) = 0.813; the others cost
  nothing." Reveal: "Loss = −ln(0.444) = 0.813. Only chosen slots are averaged;
  every other slot's probability is ignored." Keyboard/tap: three buttons,
  Enter/Space, retries stay open; one live announcement.
- **Snippet (`mlm_loss.py`):**

```python
import numpy as np

logits  = np.array([[2.0, 1.0, 0.5, 0.2, 0.1],
                    [0.1, 0.2, 0.3, 2.2, 0.4],
                    [1.0, 0.4, 1.8, 0.2, 0.1],
                    [0.3, 0.1, 0.2, 0.4, 1.5]])   # (T=4, vocab=5)
targets = np.array([0, 3, 2, 4])
active  = np.array([1, 0, 1, 0])                 # 1 = chosen MLM slot
peak = logits.max(-1, keepdims=True)
logp = logits - peak - np.log(np.exp(logits - peak).sum(-1, keepdims=True))
loss = -logp[np.arange(4), targets]              # one loss per slot
print("per-slot:", np.round(loss, 3).tolist())
print("active  :", np.flatnonzero(active).tolist(), "mean:", round(float(loss[active == 1].mean()), 3))
```

  Output:

```
per-slot: [0.645, 0.453, 0.733, 0.767]
active  : [0, 2] mean: 0.689
```

  Point at: `loss = -logp[np.arange(4), targets]` — one loss for every slot is
  computed; `loss[active == 1].mean()` — only chosen slots are averaged.
- **Numbers & provenance:** UI strip, priority order, per-slot probabilities
  and losses and punched-count means pinned in canon (5.0 fixture); slot 6
  candidate probabilities from `CANONICAL`; snippet output from run above.
- **Hand-drawn:** drawn ticket punch with a punched-hole shape; ink-ruled
  fare table with a small tag `2 of 12 pay`; arrow note `slot 6 = canonical
  fill-in`; pencil note `probability computed ≠ loss paid`.
- **Avoid:** GPT-2 5.0 surprise-o-meter / brass weight / eyebrow dials; Llama
  5.0 odometer; 2.2's three-bin sorting desk; implying every slot's loss is
  averaged or that softmax is skipped.
- **Hints:** `rate` state (0–30); `slotCount(rate)` and `punch(rate)` helpers
  using `PRIORITY = [6, 2, 10, 3]`; pinned `P` and `LOSS` arrays; `Slider` for
  mask rate; format p/loss with `.toFixed(3)`.

### 5.1 — Tie back · "Blame returns to the shared dictionary."

- **Copy (53 words):** "The embedding matrix E is used twice: once when tokens
  look rows up on the way in, and again when the tied decoder scores every
  word on the way out. Backprop sends blame back through both uses. Each
  occurrence adds a gradient slip to its row — np.add.at sums them instead of
  overwriting."
  Labels: hooks `0`–`5`; doors `Input lookup`, `Tied decoder`; tray heading
  `hook 1 slips`; readouts `sum`, `nonzero rows 1, 4`; note `decoder scores
  every row; toy slips shown on lit hooks`; note `ids [1, 4, 1]`; margin note
  `one E, two doors`; slip tag `dec`.
- **Scene:** 608 — a cloakroom wall with six brass-numbered hooks 0–5, each a
  button; two wooden doors on the left: `Input lookup` and `Tied decoder`.
  Default: `Input lookup` on, `Tied decoder` off, hook 1 selected. With input
  on, three numbered slips hang on the hooks: hook 1 has two slips (position
  0 `[1, 2, 0, -1]` and position 2 `[0, 1, 3, 2]`) and hook 4 has one slip
  (position 1 `[0.5, 0.5, 0.5, 0.5]`); hooks 0, 2, 3, 5 are empty. The tray
  for the selected hook shows each slip and its column-wise sum: hook 1
  `[1.0, 3.0, 3.0, 1.0]`, hook 4 `[0.5, 0.5, 0.5, 0.5]`. Turning `Input
  lookup` off empties all hooks. Turning `Tied decoder` on adds a small
  qualitative `dec` slip to each lit hook (hooks 1 and 4), labelled `+
  decoder blame` with no numeric value; if no hook is lit it adds nothing and
  shows the note `no lit row in this toy`. Note: `decoder scores every row;
  toy slips shown on lit hooks`. 480 — doors sit above the hooks; tray below.
  350 — hook buttons wrap 3 + 3; tray full width. 280 — hooks 3 × 2 (≥ 44px);
  doors stack as two full-width toggles; tray numbers wrap in a 2 × 2 grid.
  Reduced-motion static pose: input on, decoder off, hook 1 selected, its two
  slips and sum visible; toggles and selection snap instantly (slips hang
  statically, no swing).
- **Interaction & a11y:** `Toggle` `Input lookup` (default on) and `Toggle`
  `Tied decoder` (default off), ≥ 44px; six hook buttons (≥ 44px,
  `aria-pressed` on selected, labels `hook 1, 2 slips`); keyboard Tab/Enter/
  Space. Plain output; the one live region belongs to the check.
- **Check:** prompt: "`Tied decoder` is off and ids are `[1, 4, 1]`. How many
  slips land on hook 1?" Options: four real buttons `0`, `1`, `2`, `3` (≥
  44px). Answer **`2`**. Nudges — `0`: "The input lookup uses E too, even with
  the tied decoder off. How many times does id 1 appear?"; `1`: "Id 1 appears
  twice in [1, 4, 1]. Each occurrence adds its own slip — they accumulate.";
  `3`: "Only two positions hold id 1 (positions 0 and 2); id 4 lands on hook
  4."; `2` (correct): "Yes — ids [1, 4, 1] touch hook 1 twice, and np.add.at
  sums both slips: [1, 3, 3, 1]." Reveal: "Two slips on hook 1 add to `[1, 3,
  3, 1]`; hook 4 gets one slip `[0.5, 0.5, 0.5, 0.5]`. `np.add.at` accumulates
  instead of overwriting." Keyboard/tap: options are buttons, Enter/Space,
  retries free; one live announcement.
- **Snippet (`tie_back.py`):**

```python
import numpy as np

ids = np.array([1, 4, 1])                        # token ids at 3 masked positions
dx_rows = np.array([[1.0, 2.0, 0.0, -1.0],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.0, 1.0, 3.0, 2.0]])       # upstream gradient per position
dE = np.zeros((6, 4))
np.add.at(dE, ids, dx_rows)                     # scatter-add: rows accumulate
print("row 1:", dE[1].tolist(), "row 4:", dE[4].tolist())
print("nonzero rows:", np.flatnonzero(dE.any(axis=1)).tolist())
```

  Output:

```
row 1: [1.0, 3.0, 3.0, 1.0] row 4: [0.5, 0.5, 0.5, 0.5]
nonzero rows: [1, 4]
```

  Point at: `dE = np.zeros((6, 4))` then `np.add.at(dE, ids, dx_rows)` — the
  two rows for id 1 accumulate instead of the second overwriting the first; a
  plain `dE[ids] = ...` would lose the first slip. This snippet shows the
  input-lookup scatter-add only; in the full model the tied decoder adds its
  own blame into E rows as well.
- **Numbers & provenance:** ids, slices, summed vectors and nonzero rows pinned
  in canon (5.1 fixture); snippet output from run above; tied-decoder
  qualitative note from the tied `z @ E.T` decoder in 4.2.
- **Hand-drawn:** brass hook numbers with two slips hanging on hook 1; arrow
  from both doors to the wall labelled `one E, two doors`; pencilled sum
  `[1, 3, 3, 1]`; small tape tag `np.add.at`.
- **Avoid:** GPT-2 5.1 reverse returns conveyor / torn slips; Llama 5.1
  hydraulic valve wall; 2.0's ink-pad stamps; 2.2's sorting bins; claiming the
  decoder only touches tokens that were inputs (it scores every vocabulary
  row; the toy hints at rows already lit).
- **Hints:** `inputOn` and `decoderOn` booleans via `Toggle`; selected hook
  state default 1; pinned `SLIPS` map; sum computed in JS; `dec` slip has no
  number; controls are plain buttons only (no checkbox inputs).

### 5.2 — Optimizer · "Warm up, then wind down."

- **Copy (54 words):** "BERT's paper trains with Adam at learning rate 1e-4.
  The rate starts at zero, climbs in a straight line for 10,000 steps, then
  slides straight back to zero over the remaining 990,000. Weight decay 0.01
  gently pulls every weight toward zero. The highest point is the junction at
  10,000. This build uses decoupled AdamW."
  Labels: sliders `Peak lr`, `Warmup`, `Weight decay`; toggles captioned
  `Warmup` and `Decay` (accessible labels `Warmup ramp` and `Decay after
  peak`, offText `Off`, onText `On`, both default on); scrubber `Step`; chart
  title `learning rate · paper schedule`; zoom label `0 → 10,000`; full label
  `0 → 1,000,000`; phases `Warm-up`, `Peak`, `Decay`, `End`; readout `lr`;
  toy card `one decoupled AdamW step (toy lr 0.05, g 0.5, w 1.0) → w {value}`
  with the value formatted to 4dp (at default wd 0.01 it reads `w 0.9495`);
  notes `paper: Adam + L2 · build: AdamW` and `no gradient clipping in the
  paper`.
- **Scene:** 608 — a stovetop percolator on a gas ring at left (flame height
  scales with the current LR), and a two-panel paper LR chart taped to the
  wall at right. Top chart zooms `0 → 10,000`; bottom chart shows the full
  `0 → 1,000,000` schedule. Controls below: sliders `Peak lr` (1e-5..5e-4
  step 1e-5, default 1e-4), `Warmup` (0..20,000 step 1,000, default 10,000),
  `Weight decay` (0..0.05 step 0.005, default 0.01); toggles captioned
  `Warmup` and `Decay` (both default on; see Labels for accessible names);
  `Step` scrubber (0..1,000,000 step 10,000, default 10,000). Live
  readout: `lr 1.00e-4 · step 10,000 · Peak`. Formula:
  if `Warmup` on and `step < warmup` (warmup > 0) then `peak * step / warmup`;
  else if `Decay` on then `peak * max(0, (total - step) / (total - warmup))`
  with `warmup` effectively 0 when `Warmup` is off; else `peak`. With `Warmup`
  off the schedule starts at peak at step 0; with `Decay` off it holds peak
  after the ramp. Default schedule values: 0 → 0; 5,000 → 5e-5; 10,000 →
  1e-4; 100,000 → 9.09e-5; 500,000 → 5.05e-5; 1,000,000 → 0. The toy card at
  the bottom right stays pinned to the snippet's toy one-step example; the
  `Weight decay` slider updates the toy card's live `w` to 4dp (`w = 0.95 -
  0.05 × wd` at fixed toy lr 0.05 and g 0.5 → `0.9495` at wd 0.01; card note
  `toy lr 0.05, g 0.5`).
  480 — percolator above the chart; chart full width. 350 — controls stack in
  one column; two charts remain stacked; toy card full width. 280 — chart
  labels compact (`Peak 10k`, `0`, `1M`); sliders wrap labels above tracks;
  phase chips read as text; all numbers visible. Reduced-motion static pose:
  default controls, step 10,000, peak lr 1e-4, static flame, two chart panels
  drawn complete with the peak marker, toy card `0.9495`; all changes snap
  instantly (no flame flicker).
- **Interaction & a11y:** native `Slider`s for `Peak lr`, `Warmup`, `Weight
  decay`, `Step` (`valueText` includes formatted lr and phase); `Toggle`
  `Warmup ramp` (caption `Warmup`) and `Decay after peak` (caption `Decay`),
  offText `Off`, onText `On`, both default on, ≥ 44px; keyboard arrows/Home/End
  on sliders; charts are SVG `role="img"` with `aria-label` naming peak,
  warmup and current lr; plain outputs; live region reserved for the check.
- **Check:** prompt: "Tap the phase where the learning rate is highest."
  Options: four phase buttons `Warm-up`, `Peak`, `Decay`, `End` (≥ 44px).
  Answer **`Peak`** (at step 10,000). Nudges — `Warm-up`: "The warm-up climbs
  from 0 to 1e-4 — its top edge is the junction at step 10,000."; `Decay`:
  "After 10,000 the line only slides down: 5e-5 at 500,000, 0 at the end.";
  `End`: "At step 1,000,000 the rate has reached 0."; `Peak` (correct): "Yes —
  at step 10,000 the warm-up ends and decay begins: lr = 1e-4, the highest
  point." Reveal: "The highest LR is `1e-4` at step `10,000` — the peak where
  warm-up ends and linear decay begins." Keyboard/tap: phase buttons,
  Enter/Space, retries free; one live announcement.
- **Snippet (`optimizer.py`):**

```python
import math

def lr_at(step, peak=0.1, warmup=200, total=1000):
    if step < warmup:
        return peak * step / warmup
    return peak * max(0.0, (total - step) / (total - warmup))

print("lr:", [round(lr_at(s), 4) for s in (0, 100, 500, 1000)])
w, m, v, b1, b2, eps, t = 1.0, 0.0, 0.0, 0.9, 0.999, 1e-8, 1
g, lr, wd = 0.5, lr_at(100), 0.01
w -= lr * wd * w                                # decoupled weight decay
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
w -= lr * m_hat / (math.sqrt(v_hat) + eps)      # Adam update
print("w after one step:", round(w, 4))
```

  Output:

```
lr: [0.0, 0.05, 0.0625, 0.0]
w after one step: 0.9495
```

  Point at: `if step < warmup ... return peak * step / warmup` then linear
  decay — the paper's triangular schedule; `w -= lr * wd * w` — decoupled
  weight decay (AdamW) before the Adam update. The paper writes Adam with L2
  weight decay 0.01; this course teaches and builds the modern decoupled
  AdamW. Nothing here or in the paper mentions gradient clipping.
- **Numbers & provenance:** paper schedule facts and default slider values from
  canon (1M steps, warmup 10,000, peak 1e-4, wd 0.01, Adam β 0.9/0.999); schedule
  points pinned in canon; snippet output from run above; toy card `0.9495`
  from snippet; lab's own cosine/peak 3e-3/30-step warmup are 5.3 only and must
  not appear here as the paper's recipe.
- **Hand-drawn:** taped paper chart with ruled axes and a dashed vertical
  pencil line at 10,000 labelled `Peak`; flame under the percolator; sticky
  note `paper: Adam + L2 · build: AdamW`; margin note `no clipping in the
  paper`.
- **Avoid:** GPT-2 5.2 hiker / memo pads / alarm clock / footprints / valley;
  Llama 5.2 kiln / pyrometer; gradient-clipping claims; showing cosine decay
  as BERT's paper schedule; calling the paper's optimizer AdamW without the
  Adam + L2 note.
- **Hints:** `peak`, `warmup`, `wd`, `step`, `warmupOn`, `decayOn` state;
  `lrAt(step, peak, warmup, decayOn, warmupOn, 1_000_000)`; charts as inline
  SVG polylines with fixed viewBox 0 0 320 110 each; `Toggle` and `Slider`
  comps; toy card `w` computes `0.95 - 0.05 * wd` or runs the same step math.

### 5.3 — Train · "Press play on Tiny BERT."

- **Copy (58 words):** "Press play on the real run. The loss starts at 5.559,
  falls steeply, and settles at 0.089 by step 1,500. Early on, the blank the
  cat sat on the [MASK] gets filled with fence; from step 150 onward it
  answers mat at every checkpoint. The final odds give mat 0.998. Scrub the
  steps and read the exercise book."
  Labels: chart title `loss · Tiny BERT lab run`; axes `step` (0–1,500) and
  `loss` (0–6); controls `Play` / `Pause`, scrubber `Step`; checkpoint strip
  labels `Step 0`, `Step 150`, `Step 375`, `Step 750`, `Step 1,125`, `Step
  1,500`; panel headings `checkpoint`, `fill the blank`, `prediction history`,
  `final fill_test · step 1,500`; field labels `sample`, `prediction`,
  `target`, `loss`; note `step 0: missed (fence ≠ mat)`; provenance line `lab
  recipe (not the paper's): AdamW · peak 3e-3 · 30-step warmup · cosine to
  10% · batch 16 · clip 1.0 · MLM-only`.
- **Scene:** 608 — an open school exercise book on a desk. Left page is graph
  paper with the real loss curve drawn in red pencil from `tinyRun.json`
  (`loss_steps`, 153 points, steps 0–1,500, y-axis 0–6); a playhead dot sits
  at the active step with a label `step 1,500 · loss 0.089`. Under the chart:
  `Play` / `Pause` (only rendered/enabled when reduced motion is off; hidden
  or disabled under reduced motion) and the `Step` scrubber (0–1,500 step 10,
  default 1,500; maps to the nearest `loss_steps` point; the two 5-step
  clusters around 375 and 1,125 are handled by nearest-point lookup). Right
  page: six checkpoint strips (real buttons in a 2 × 3 grid, steps 0/150/375/
  750/1,125/1,500; each shows step and `loss.toFixed(3)`), a checkpoint detail
  showing `loss.toFixed(3)`, `sample`, `fill.prediction` vs `fill.target`, and
  a `prediction history` row: step 0 `fence` (red-pencil note `missed (fence ≠
  mat)`), steps 150–1,500 `mat` (drawn red ticks, no cross mark). Active
  checkpoint = latest checkpoint whose step ≤ scrubber step (default 1,500).
  The `final fill_test · step 1,500` panel stays fixed on the right page
  (independent of the scrubber): it shows `fill_test.masked` (`the cat sat on
  the [MASK]`), target `mat`, and six bars with probabilities `.toFixed(3)`
  from `fill_test.probs`: `mat 0.998`, `rug 0.000`, `floor 0.000`, `sofa
  0.002`, `porch 0.000`, `moon 0.000` (bar widths from exact floats so `sofa`
  shows a tiny sliver; labels stay 3dp). Default state: step 1,500, checkpoint
  1,500 selected. `Play` from 1,500 restarts at 0 and advances ~10 steps per
  tick until 1,500 or Pause. 480 — pages stack (chart then checkpoint page);
  checkpoint strips 3 × 2. 350 —
  chart full width; strips 2 × 3; fill_test bars as a list. 280 — strips 2 ×
  3 compact (step + loss); fill bars 6 rows with label and 3dp number; sample
  wraps; scrubber full width. Reduced-motion static pose: step 1,500, full
  curve, final checkpoint, `mat 0.998` bars, no Play control, no pulsing
  playhead; scrubber and checkpoint buttons still work instantly.
- **Interaction & a11y:** native `Slider` `Step` (0–1,500 step 10, default
  1,500; `valueText` "step 1,500, loss 0.089"); six checkpoint buttons (≥
  44px, `aria-pressed` on active checkpoint); `Play` / `Pause` button (≥ 44px,
  only when `!usePrefersReducedMotion()`), `useEffect` interval cleanup, no
  auto-play under reduced motion. Loss labels all `.toFixed(3)`; checkpoint
  strips and detail use real JSON fields only (`checkpoints[].step`,
  `.loss`, `.sample`, `.fill.prediction`, `.fill.target`; `loss_steps`;
  `fill_test.candidates`, `.probs`; `final_loss`; `config`). Chart and book
  are SVG/HTML text, no canvas. Live region reserved for the check; do not
  announce every playback tick.
- **Check:** prompt: "This 8-slot batch has one counted slot. Tap the chip
  that labels that slot." Slip shows `x = [101, 1996, 4937, 2938, 2006, 1996,
  103, 102]` and `y = [-100, -100, -100, -100, -100, -100, 13523, -100]`
  (labels as numbers, with the chip row abstracting the label at slot 6).
  Options: four real chip buttons ≥ 44px: `[MASK]`, `[PAD]`, `mat`, `-100`.
  Answer **`mat`**. Nudges — `[MASK]`: "`[MASK]` is the input at slot 6. The
  label is the original word it hides."; `[PAD]`: "There is no pad in this
  8-slot batch; pads would be ignored with label -100 anyway."; `-100`:
  "`-100` is the ignore label. It sits on the 7 slots that don't pay — look
  for the single non-ignored label at slot 6."; `mat` (correct): "Yes — slot
  6 is the masked slot; its label stays `mat` (id 13,523), so only that slot
  pays." Reveal: "Slot 6 pays: input `[MASK]` (id 103), label `mat` (id
  13,523). Everything else is `-100`, ignored by the loss." Keyboard/tap:
  chip buttons, Enter/Space, retries free; one live announcement.
- **Snippet (`train_batch.py`):**

```python
import numpy as np

x = np.array([101, 1996, 4937, 2938, 2006, 1996, 103, 102])       # [CLS] the cat sat on the [MASK] [SEP]
y = np.array([-100, -100, -100, -100, -100, -100, 13523, -100])   # real word only at the blank
print("x", x.tolist())
print("y", y.tolist())
print("loss positions", np.flatnonzero(y != -100).tolist())
```

  Output:

```
x [101, 1996, 4937, 2938, 2006, 1996, 103, 102]
y [-100, -100, -100, -100, -100, -100, 13523, -100]
loss positions [6]
```

  Point at: `y = ... 13523 ...` — the label at the masked slot is the real
  token id (13,523 = `mat`); `np.flatnonzero(y != -100)` — every other slot is
  ignored (including pads if present).
- **Numbers & provenance:** every run number comes from
  `src/bert/lab/tinyRun.json` read at build time: `config`, `loss_steps`,
  `checkpoints` (steps 0/150/375/750/1,125/1,500; losses 5.559114 / 2.656734 /
  1.793045 / 0.797025 / 0.296172 / 0.088986 → 3dp 5.559 / 2.657 / 1.793 /
  0.797 / 0.296 / 0.089), `fill_test` (`mat 0.998207` → 0.998, `sofa
  0.001772` → 0.002, rest < 0.00001 → 0.000), `final_loss` 0.088986. Do not
  hardcode these numbers in the TSX; read the JSON. Snippet output from run
  above.
- **Hand-drawn:** red-pencil loss curve with a circled playhead and drawn
  ticks beside checkpoints 150–1,500; pencil note `step 0: missed (fence ≠
  mat)` (no cross glyph); circle around `mat 0.998`; taped label `the real
  run` on the book.
- **Avoid:** GPT-2 5.3 tape recorder / reels / text box; Llama 5.3 barograph /
  strip chart; 2.3's blinds or 4.3's proof sheet; inventing or rounding run
  numbers differently; showing NSP gradient or claiming the lab used the
  paper's schedule; animating under reduced motion; a Play button that runs
  when reduced motion is on.
- **Hints:** `import tinyRun from "../../lab/tinyRun.json"`; helper
  `nearestLoss(step)` maps to closest `loss_steps` entry; `checkpointFor(step)`
  picks latest `step <= s`; `usePrefersReducedMotion()`; `useEffect` interval
  cleared on unmount/Pause; chart built from `loss_steps`; format all
  losses/probs `.toFixed(3)`, integers with `fmt`; checkpoint step labels may
  use `fmt`.

---

## Chapter specs — Lesson 6: Use the reader

### 6.0 — Classify · "One small head on top."

- **Copy (62 words):** "Fine-tuning swaps the pretraining heads for one small
  task head. Take the pooled [CLS] row — a 768-number summary of the whole
  review — and pass it through a 768 × 2 matrix plus a bias. That head holds
  just 1,538 numbers. Then train everything: 109,483,778 weights. Freeze the
  backbone and only the 1,538 head moves — slower to adapt, much cheaper."
  Labels: cards `A · the mat was warm`, `B · the film was dull`; chutes
  `positive`, `negative`; toggle label `Backbone` with states `Freeze
  backbone` / `Full fine-tune`; step buttons `Step 0`, `Step 1`, `Step 2`;
  trainable readout `trainable`; head formula `[CLS] → pooler tanh → Wc, bc
  (768 × 2 + 2 = 1,538)`; tiny note `Tiny 2-class head: 130`; margin note
  `class order: positive, negative`.
- **Scene:** 608 — a brass two-chute sorting bench: two cards A and B slide
  above two chutes labelled `positive` (left) and `negative` (right). Each card
  carries two wax-seal probability seals in fixed class order `[positive,
  negative]`, with the leading seal also marked by a drawn arrow + text tag
  (`→ positive` / `→ negative`) so colour is never the only cue. `Backbone`
  `Toggle` (default on = `Full fine-tune`; off = `Freeze backbone`); three
  `Step` buttons (0/1/2, default 2, `aria-pressed`); live `trainable` count
  (full `109,483,778`; frozen `1,538`). Pinned probabilities:
  - Card A (`the mat was warm`), full: step 0 `[0.574, 0.426]`, step 1
    `[0.786, 0.214]`, step 2 `[0.924, 0.076]`; frozen: step 0 `[0.574,
    0.426]`, step 1 `[0.646, 0.354]`, step 2 `[0.690, 0.310]`.
  - Card B (`the film was dull`), full: step 0 `[0.426, 0.574]`, step 1
    `[0.214, 0.786]`, step 2 `[0.076, 0.924]`; frozen: step 0 `[0.426,
    0.574]`, step 1 `[0.354, 0.646]`, step 2 `[0.310, 0.690]`.
  Default: Full fine-tune, Step 2 → A `positive 0.924 / negative 0.076`, B
  `positive 0.076 / negative 0.924`, trainable `109,483,778`. 480 — cards
  stack above the bench; chutes below; toggle and steps in a row. 350 — seals
  become a two-row list per card; trainable readout below bench. 280 — cards
  and chutes compact; step buttons 3 across ≥ 44px tall; formula wraps; all
  numbers visible. Reduced-motion static pose: Full fine-tune, Step 2, static
  seals and arrows, trainable 109,483,778; changes snap instantly (no card
  slide or wax-stamp press).
- **Interaction & a11y:** `Toggle` `Backbone` (default on/`Full fine-tune`,
  off/`Freeze backbone`; ≥ 44px); three step buttons (≥ 44px, `aria-pressed`);
  keyboard Tab/Enter/Space; card/chute text and arrows are plain outputs; live
  region reserved for the check.
- **Check:** prompt: "BERT-base gets a 3-class task head. How many numbers are
  in that head alone?" Options: three real buttons `1,538`, `2,304`, `2,307`
  (≥ 44px). Answer **`2,307`**. Nudges — `1,538`: "1,538 is the 2-class head
  (768 × 2 + 2). Three classes need another column plus its bias."; `2,304`:
  "That's 768 × 3 — the weights alone. Don't forget the 3 bias numbers.";
  `2,307` (correct): "Yes — 768 × 3 + 3 = 2,307. A 2-class head was 1,538; a
  3-class head adds 769 numbers." Reveal: "`K` classes need `768 × K + K`: 2
  classes → 1,538; 3 classes → 2,307. In full fine-tuning all 109,483,778
  numbers train; freezing the backbone leaves only the head." Keyboard/tap:
  option buttons, Enter/Space, retries free; one live announcement.
- **Snippet (`classify.py`):**

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, C, K = 2, 6, 768, 2
x = rng.normal(0, 0.2, (B, T, C))               # encoder output
Wp, bp = rng.normal(0, 0.1, (C, C)), np.zeros(C)
Wc, bc = rng.normal(0, 0.1, (C, K)), np.zeros(K)
cls = x[:, 0]                                   # [CLS] row only
pooled = np.tanh(cls @ Wp + bp)                 # pooler -> (B, C)
logits = pooled @ Wc + bc                       # task head -> (B, K)
print(cls.shape, pooled.shape, logits.shape)
print("logits:", np.round(logits, 2).tolist())
print("head params:", C * K + K, "| tiny 2-class:", 64 * 2 + 2, "| base 3-class:", 768 * 3 + 3)
```

  Output:

```
(2, 768) (2, 768) (2, 2)
logits: [[-1.27, 2.48], [2.24, -0.11]]
head params: 1538 | tiny 2-class: 130 | base 3-class: 2307
```

  Point at: `cls = x[:, 0]` — only the `[CLS]` row feeds the pooler and task
  head; `C * K + K` — head size formula (2-class 1,538, 3-class 2,307, Tiny
  2-class 130). Snippet weights are random, so its logits are a shape demo and
  are not the UI verdicts (those are pinned above).
- **Numbers & provenance:** pinned probabilities, trainable counts and class
  order in canon; full 109,483,778 = backbone 108,891,648 + pooler 590,592 +
  head 1,538; frozen 1,538; tiny head 130; snippet output from run above.
- **Hand-drawn:** brass two-chute bench with wax-seal dies; arrow tags `A →
  positive`, `B → negative`; pencil formula `768 × 2 + 2 = 1,538`; stamp
  `trainable 109,483,778` switching to `1,538`.
- **Avoid:** GPT-2 4.2 / 6.0 voting booth and raffle; Llama 6.0 funnel /
  tubes; 4.2's two reception desks; any hotel imagery; confusing `[CLS]` raw
  row with the pooled row; forgetting the pooler in the trainable count;
  showing `positive`/`negative` in swapped order (keep `[positive, negative]`).
- **Hints:** `full: boolean` via `Toggle`; `step: 0 | 1 | 2`; pinned
  `PROBS[card][mode][step]` table; trainable computed from `BERT_BASE` fields
  (`backbone + pooler + 1538` vs `1538`); format counts with `fmt`, probs
  `.toFixed(3)`.

### 6.1 — Pairs · "Two sentences, one verdict."

- **Copy (57 words):** "Some tasks need two sentences together. Put sentence A
  first, then [SEP], then sentence B — same packed row, same encoder. The
  segment stamp changes from 0 to 1 at B. A single [CLS] row reads across both
  pages; its pooled vector feeds a tiny head that decides IsNext / NotNext, or
  entailment. Same reader, new question."
  Labels: sentence A `the cat sat on the mat`; B cards `it slept in the sun`,
  `the stock market fell hard`, `the cat flew to Mars`; toggle `Segment
  stamps`; weights heading `[CLS] weights · pinned`; totals `A 0.60` / `B
  0.40`; verdict labels `IsNext` / `NotNext`; slot readout fields `token`,
  `segment`, `position`, `mask`; note `positions 0–13 · slot 0 [CLS]`; note
  `fixed illustrative weights`; margin note `segment 1 starts after the first
  [SEP]`.
- **Scene:** 608 — an open two-page spread with a ribbon bookmark: left page
  carries the 14-slot pair row `[CLS] the cat sat on the mat [SEP] it slept in
  the sun [SEP]` laid out 7 + 7 (two rows; every slot is a button ≥ 44px),
  each slot showing token and, when `Segment stamps` is on (default), a drawn
  segment stamp `0` or `1`; right page carries three B-card buttons (all 5
  words; default `it slept in the sun`), the verdict panel for the selected B
  card, and the pinned `[CLS]` weight strip. Pinned `[CLS]` weights over the 14
  slots: `[0.04, 0.05, 0.18, 0.10, 0.03, 0.04, 0.12, 0.04, 0.20, 0.10, 0.02,
  0.03, 0.05, 0.00]`, summing to sentence A 0.60 / sentence B 0.40 (fixed
  illustrative fixture, same on every B card; label it `fixed illustrative
  weights` so it is not read as computed from the B text). Segments: 0 on
  slots 0–7, 1 on slots 8–13; positions 0–13; mask all 1. Verdicts per B card
  (IsNext / NotNext): default `it slept in the sun` 0.86 / 0.14; `the stock
  market fell hard` 0.11 / 0.89; `the cat flew to Mars` 0.24 / 0.76 (3dp bars
  + numbers). Default selected slot: 0 (`[CLS]`); readout `[CLS] · segment 0 ·
  position 0 · mask 1`; tapping slot 8 gives `it · segment 1 · position 8 ·
  mask 1`; tapping slot 13 gives `[SEP] · segment 1 · position 13 · mask 1`
  (no ids shown). Toggling `Segment stamps` off removes the stamps from the
  slot row (verdicts and readout unchanged). 480 — right page moves below the
  left page; pair row stays 7 + 7; verdict panel beside B cards. 350 — pair
  row stays 2 rows of 7 compact slots (≥ 44px); B cards stack as full-width
  buttons; weight strip becomes a 14-cell mini-grid. 280 — slots 2 columns × 7 rows (≥ 44px);
  B cards 3 rows; verdict bars stack; readout definition list; pinned weights
  as 7 × 2 cells with value labels. Reduced-motion static pose: default B card,
  segment stamps on, slot 0 selected, pinned weights and verdict shown;
  switching B card / slot / toggle snaps instantly (no page-turn or ribbon
  motion).
- **Interaction & a11y:** three B-card buttons (≥ 44px, `aria-pressed`);
  `Toggle` `Segment stamps` (default on, ≥ 44px); 14 slot buttons (≥ 44px,
  `aria-pressed` on selected, label includes token + segment + position);
  verdict bars are plain outputs with text labels and numbers; keyboard
  Tab/Enter/Space; readout plain output; live region reserved for the check.
- **Check:** prompt: "Tap the token whose pooled row feeds the pair head."
  Options: four real buttons ≥ 44px: `[CLS]`, first `[SEP]`, `it`, `mat`.
  Answer **`[CLS]`**. Nudges — first `[SEP]`: "The first [SEP] closes sentence
  A. The pooler reads slot 0 — the [CLS] row."; `it`: "`it` is an ordinary
  token in sentence B. Only one slot is set aside as the summary."; `mat`:
  "`mat` ends sentence A; the summary token sits before it at slot 0.";
  `[CLS]` (correct): "Yes — pooled [CLS] (tanh([CLS] @ Wp + bp)) feeds the NSP
  / pair head." Reveal: "Slot 0 `[CLS]` holds the pair summary; the head is
  `pooled @ Wn + bn` with 1,538 numbers (768 × 2 + 2)." Keyboard/tap: option
  buttons, Enter/Space, retries free; one live announcement.
- **Snippet (`pairs.py`):**

```python
import numpy as np

rng = np.random.default_rng(0)
segs = np.array([0, 0, 0, 0, 1, 1, 1])          # [CLS] the cat [SEP] it slept [SEP]
pos  = np.arange(len(segs))
pooled = np.tanh(rng.normal(0, 0.5, 768))       # pooled [CLS] row, (768,)
Wn, bn = rng.normal(0, 0.05, (768, 2)), np.zeros(2)
logits = pooled @ Wn + bn                       # NSP head -> (2,)
print("segs", segs.tolist(), "| pos", pos.tolist())
print("nsp logits", np.round(logits, 2).tolist(), "| head params:", 768 * 2 + 2)
```

  Output:

```
segs [0, 0, 0, 0, 1, 1, 1] | pos [0, 1, 2, 3, 4, 5, 6]
nsp logits [-0.14, 0.15] | head params: 1538
```

  Point at: `segs = [0, 0, 0, 0, 1, 1, 1]` — segment 1 starts immediately after
  the first `[SEP]`; `pooled @ Wn + bn` — the pair head reads the same pooled
  `[CLS]` row (1,538 numbers). The snippet is a 7-token toy pair with random
  weights; its logits are a shape demo, not the UI verdicts (pinned above), and
  the UI pairs have 14 slots because every B card is 5 words.
- **Numbers & provenance:** pinned weights, subtotals and verdicts, 14-slot
  segmentation, head 1,538 and pair examples in canon; snippet output from run
  above.
- **Hand-drawn:** ribbon bookmark between page A and B; segment stamps 0/1 on
  slots with note `segment 1 starts after the first [SEP]`; pencil arrow from
  slot 0 to the verdict panel; two weight totals circled (`A 0.60`, `B 0.40`).
- **Avoid:** GPT-2 3.0 library slips / 5.3 text box; Llama 6.1 pallet rack /
  tickets-cards; 1.2 film strip, 1.3 cutaway or 6.3 poster; claiming `[SEP]`
  is pooled; claiming the pinned illustrative weights are derived from each
  B card; showing a segment 2.
- **Hints:** `card` index 0–2, `slot` default 0, `stamps` boolean default true;
  pinned `CARDS` array with `b`, `isNext`, `notNext`; `pairTokens(b)` builds
  14 slots from A + selected B; `WEIGHTS` length 14; `Toggle` for stamps.

### 6.2 — Scale · "Turn the knobs up to BERT-base."

- **Copy (54 words):** "Six dials turn Tiny BERT into a real one. Turn the
  layers, width, heads, feed-forward size, vocabulary and context length. The
  ledger recalculates on every click: embeddings, layers, pooler, MLM head, NSP
  head. Match the BERT-base preset and the stamp lands at 110,106,428 numbers
  — 420.0 MiB in float32. Keep going to BERT-large: 336,226,108."
  Labels: dials `layers`, `hidden size`, `heads`, `FFN size`, `vocab`, `max
  positions`; presets `Tiny`, `BERT-base`, `BERT-large`; ledger heading
  `type ledger`; five parts `embeddings`, `encoder layers`, `pooler`, `MLM
  head`, `NSP head`; total `total`; memory `fp32`; split `head_dim`; stamp
  `exact BERT-base`; large note `paper rounds to 340M`; note `heads split C;
  they don't add parameters`; note `1 MiB = 1,048,576 bytes`.
- **Scene:** 608 — a printer's type-case wall with six brass dials (native
  sliders with visible brass thumbs) over labelled cases, and a tall hanging
  ledger on the right. Slider ranges/step/default: `layers` 2..24 step 1
  (default 2); `hidden size` 64..1024 step 64 (64); `heads` 4..16 step 4 (4);
  `FFN size` 256..4096 step 256 (256); `vocab` 260..30522 step 1 (260); `max
  positions` 64..512 step 64 (64). Preset buttons set all six values `(V, C,
  L, H, I, P)`: `Tiny` (260, 64, 2, 4, 256, 64); `BERT-base` (30,522, 768,
  12, 12, 3,072, 512); `BERT-large` (30,522, 1,024, 24, 16, 4,096, 512);
  default `Tiny`. Live ledger lines (all computed in TS, not from `data.ts`
  except preset/config values): `emb = V·C
  + P·C + 2C + 2C`; `layer = 4(C² + C) + 4C + (C·I + I) + (I·C + C)`; `encoder
  layers = L · layer`; `pooler = C² + C`; `mlm = C² + C + 2C + V`; `nsp = 2C +
  2`; `total = emb + L·layer + pooler + mlm + nsp`. Default Tiny: embeddings
  20,992; encoder layers 99,968; pooler 4,160; MLM head 4,548; NSP head 130;
  total 129,798; fp32 0.5 MiB; head_dim 16. BERT-base preset: 23,837,184;
  85,054,464; 590,592; 622,650; 1,538; total 110,106,428; fp32 420.0 MiB;
  head_dim 64; drawn stamp `exact BERT-base`. BERT-large preset: 31,782,912;
  302,309,376; 1,049,600; 1,082,170; 2,050; total 336,226,108; fp32 1,282.6
  MiB; head_dim 64; note `paper rounds to 340M`. `head_dim` shows `C / H`: when
  `C % H !== 0`, show decimal (e.g. `64 / 12 = 5.33`) with text tag `· not
  whole`. Total uses `fmt`; MiB = `total * 4 / 1024**2` with `.toFixed(1)`;
  ledger parts use `fmt` integers. Stamp appears only when the six values
  exactly equal `BERT_BASE` config. 480 — ledger moves below the type-case
  wall; sliders 2 columns. 350 — sliders 1 column; ledger full width; presets
  row wraps. 280 — dials stack with value above slider; ledger lines compact
  (label left, number right, wraps if needed); total ~1.5rem still fits
  `336,226,108`; stamp wraps. Reduced-motion static pose: default Tiny, all
  values static, no count-up; any count-up runs only under `no-preference`;
  slider/dial/preset changes snap instantly.
- **Interaction & a11y:** six native `Slider`s with labels and `valueText`
  including formatted value; three preset buttons (≥ 36px, `aria-pressed` when
  config equals preset); keyboard arrows/Home/End on sliders, Enter/Space on
  presets; ledger and stamp are plain outputs; live region reserved for the
  check. Do not use `fmt` on MiB/head_dim decimals.
- **Check:** prompt: "At BERT-base, which adds more numbers: embeddings or the
  12 encoder layers?" Options: two real buttons ≥ 44px: `Embeddings ·
  23,837,184` and `12 encoder layers · 85,054,464`. Answer **`12 encoder
  layers`**. Nudges — `Embeddings · 23,837,184`: "Embeddings hold 23,837,184
  numbers — a lot, but 12 layers each hold 7,087,872: 12 × 7,087,872 =
  85,054,464."; `12 encoder layers · 85,054,464` (correct): "Yes — 12 ×
  7,087,872 = 85,054,464, more than three times the 23,837,184 embeddings."
  Reveal: "Encoder layers dominate: 85,054,464 vs 23,837,184 embeddings at
  BERT-base. Heads split the width; they don't change the count." Keyboard/
  tap: option buttons, Enter/Space, retries free; one live announcement.
- **Snippet (`scale.py`):**

```python
def count_bert(V, C, L, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C          # tokens + positions + segments + LN
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    backbone = emb + L * layer
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V                 # dense + bias + LN + tied-decoder bias
    nsp = C * 2 + 2
    return layer, backbone, pooler, mlm, nsp, backbone + pooler + mlm + nsp

layer, backbone, pooler, mlm, nsp, total = count_bert(30522, 768, 12, 3072)
print("per layer", layer)
print("backbone", backbone)
print("with pooler", backbone + pooler)
print("MLM head extra", mlm)
print("with NSP", total)
print("fp32 MiB", round(total * 4 / 1024**2, 1))
print("tiny", count_bert(260, 64, 2, 256, 64)[-1], "| large", count_bert(30522, 1024, 24, 4096)[-1])
```

  Output:

```
per layer 7087872
backbone 108891648
with pooler 109482240
MLM head extra 622650
with NSP 110106428
fp32 MiB 420.0
tiny 129798 | large 336226108
```

  Point at: `layer = 4 * (C * C + C) + 4 * C + ...` — four attention matrices
  with biases, two LayerNorm pairs, widening + narrowing FFN with biases; no
  `H` appears, because heads split `C` rather than add parameters. `round(total
  * 4 / 1024**2, 1)` — float32 weights in MiB (420.0 at base).
- **Numbers & provenance:** presets and all totals from `TINY`, `BERT_BASE`,
  `BERT_LARGE` in `data.ts`/canon; five-part breakdowns pinned in canon;
  snippet output from run above; `P` in the signature is max-position count
  (label it so it is not confused with the position-embedding table `P` of
  2.0).
- **Hand-drawn:** brass dials with tick marks; ruled hanging ledger with a
  hand-drawn stamp `exact BERT-base` when matched; pencil note `heads split C,
  not params`; arrow note `paper rounds 336,226,108 to 340M`.
- **Avoid:** GPT-2 6.2 radio bench / rotary dials / curling receipt; Llama 6.2
  architect's drafting table / slide rule; 1.3 cutaway model or 4.2 desks;
  calling MiB "MB" or computing with 1,000,000; passing formatted decimals
  through `fmt`; claiming 340M is a different weight count.
- **Hints:** `config` state object `{V,C,L,H,I,P}`; pure `countParts(cfg)`;
  preset equality helper; `exactBase` boolean; `fmt` for integers,
  `.toFixed(1)` for MiB, `headDim` helper with `· not whole`; stamp as inline
  SVG text/box, not a modal.

### 6.3 — One page · "BERT, on one page."

- **Copy (54 words):** "Fold it out. Twelve brass key-tags hold the whole
  two-way reader, from WordPiece to a filled blank. Tap a tag to read its
  one-line reminder. The checklist is a record of what you built, not a test.
  You have the whole reader now: 129,798 Tiny numbers, 110,106,428 in BERT-base,
  and a route to 336,226,108."
  Labels: hand-lettered poster heading `BERT · one page`; subtitle `the
  two-way reader`; tag hint `Tap a tag · A–L`; checklist heading `You built
  it`; margin strip `Building LLM · Course 03 · Re-building BERT`; sizes strip
  (below); next-builds line (below); reminder slot default (below).
- **Scene:** 608 — the series-signature fold-out poster: **the only container
  panel in the course** (one outer sheet with fold creases, no inner bordered
  boxes). Art: a mirrored architectural elevation of double doors swung open
  into a two-way reading room — two symmetric door leaves, a central arch,
  radial floor reading tables, shelves on the side walls, a catalogue cabinet
  in the centre aisle; the left and right halves mirror each other, and lines
  of sight run both ways through the open doors. Twelve brass key-tags A–L on
  strings hang along the door frame: A–F down the left jamb, G–L down the
  right jamb (top to bottom), each a real button ≥ 44px with a letter + short
  word (`A · Pack`, `B · Pieces`, `C · Stamps`, `D · Masks`, `E · Full grid`,
  `F · Heads`, `G · Block`, `H · Pooler`, `I · Tied decoder`, `J · Recipe`,
  `K · Task head`, `L · Scale`). A 44px legend of the same 12 buttons sits in
  a 6 × 2 grid beneath the drawing for unambiguous keyboard/tap access.
  One-line reminder slot (body font) updates to the active tag; default
  active **A**.
  Margin strip and sizes strip: `Tiny 129,798 · 0.5 MiB`; `BERT-base
  110,106,428 · 420.0 MiB`; `BERT-large 336,226,108 · 1,282.6 MiB (paper
  rounds to 340M)`; `Building LLM · Course 03 · Re-building BERT`; paper
  meta `Devlin et al. 2019 · 3.3B words · 1,000,000 steps · 256 sequences × up
  to 512 tokens`. Next builds: `Next build: Course 04 — Re-building Mixtral.
  Earlier: GPT-2 (01), Llama 3 (02).` Pre-ticked 8-item `You built it`
  checklist (read-only list, drawn SVG ticks, text `done` for screen readers;
  not checkboxes and not a quiz): `WordPiece + specials`; `One packed sequence
  (segments 0/1)`; `Three stamps + LayerNorm`; `15% masking + pad masks`;
  `Full bidirectional attention`; `Multi-head attention + Wo`; `Post-LN block
  with GELU FFN`; `Pooler + tied MLM decoder + task head`. 480 — legend 6 × 2
  below drawing; checklist two columns; sizes strip wraps. 350 — drawing
  becomes a static compact elevation; overlay key-tags are removed and legend
  buttons become the 44px hotspots (4 × 3 grid); checklist single column. 280
  — legend 3 × 4 (≥ 44px); reminder slot below keeps text wrapping; sizes
  strip stacked lines; checklist compact; no horizontal overflow. Reduced-
  motion static pose: active A, full poster and room drawn static, no unfold
  or swaying tags; any fold-out motion runs only under `no-preference`.
- **Interaction & a11y:** 12 hotspot buttons (≥ 44px). The 6 × 2 legend is the
  single keyboard/screen-reader set with `aria-pressed` and `aria-label`
  e.g. `A · Pack — show reminder`; at ≥ 480 the overlay tags are pointer
  shortcuts only (`tabIndex={-1}`, `aria-hidden="true"`) and update together
  with the legend, so tab order never doubles. At ≤ 350 the drawing is static
  and only the legend buttons remain. Active tag has an ink ring + text
  emphasis (not colour alone) on both sets. Reminder
  text updates on click/Enter/Space; one `aria-live="polite"` region carries
  the active reminder (the only live region in the chapter). Default A.
  **Check: none** — no quiz, no nudges, no answer state, no red marks; the
  checklist is pre-ticked.
- **Reminder lines (exact, for tags A–L):**
  - A: "One packed sequence: [CLS] A [SEP] B [SEP], segments 0/1."
  - B: "30,522 pieces; rare words split into ## tails (un · ##play · ##able)."
  - C: "Input = E(ids) + P(pos) + S(seg), then LayerNorm. Base: 23,837,184."
  - D: "15% chosen: 80% [MASK], 10% random, 10% same; pads masked to 0."
  - E: "Full attention: every token queries every token. No causal curtain."
  - F: "12 heads × 64 dims; weights (T, 12, 64) → merge (T, 768) → Wo."
  - G: "Attention → add → LN; FFN 768 → 3,072 → GELU → 768 → add → LN."
  - H: "tanh([CLS] @ Wp + bp) → 590,592 params at base; feeds sentence tasks."
  - I: "Dense → GELU → LN → dot with E.T (+ b_dec). Tied, extra 622,650."
  - J: "Adam, lr 1e-4, 10,000-step warmup, linear decay, 1M steps, MLM + NSP."
  - K: "Swap the head: [CLS] → pooler → 1,538 params for 2 classes."
  - L: "Tiny: 129,798 params, 2 layers. Base: 110,106,428, 12 layers."
- **Snippet (`one_page.py`):**

```python
def bert_params(V, C, L, H, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V
    return emb + L * layer + pooler + mlm + C * 2 + 2

ids  = [101, 1996, 4937, 2938, 2006, 1996, 103, 102]      # [CLS] the cat sat on the [MASK] [SEP]
segs = [0] * len(ids)
pos  = list(range(len(ids)))
print("tokens:", len(ids), "| segments unique:", set(segs), "| max pos:", max(pos))
print("Tiny BERT:", bert_params(260, 64, 2, 4, 256, 64), "params")
print("BERT-base:", bert_params(30522, 768, 12, 12, 3072), "params")
```

  Output:

```
tokens: 8 | segments unique: {0} | max pos: 7
Tiny BERT: 129798 params
BERT-base: 110106428 params
```

  Point at: `return emb + L * layer + pooler + mlm + C * 2 + 2` — one line for
  all five parts; `segs = [0] * len(ids)` — a single sequence has only segment
  0 and positions 0–7.
- **Numbers & provenance:** tags/reminders, checklist, sizes strip, margin
  meta and recap values all pinned in canon (`TINY`, `BERT_BASE`, `BERT_LARGE`
  / `data.ts`); snippet output from run above; paper facts from canon (3.3B
  words, 1M steps, 256 sequences of up to 512 tokens, Devlin et al. 2019).
- **Hand-drawn:** fold creases across the poster; brass key-tags on strings;
  drawn mint ticks on the checklist; ruled margin strip with hand-lettered
  `Building LLM · Course 03` and a pencil circle around `129,798` and
  `110,106,428` on the sizes strip.
- **Avoid:** GPT-2 horizontal board-game bands / numbered pencil rings / red
  `TRAIN IT` strip; Llama 3 harbor lighthouse field guide; the planned Mixtral
  plan; 1.3's cutaway model or parts tray; any quiz or nudge; any box inside
  the poster; making the checklist interactive; repeating the 12 reminders
  verbatim in the copy block or elsewhere on the poster.
- **Hints:** `REMINDERS: Record<Letter, {short: string; line: string}>`;
  `active: Letter` default `"A"`; `CHECKLIST` 8 strings; `SIZES` from
  `TINY`/`BERT_BASE`/`BERT_LARGE` via `fmt` and `.toFixed(1)` MiB; inline SVG
  elevation (doors, arch, tables, shelves, cabinet) with mirrored transforms;
  overlay tag positions in a 608 viewBox; CSS `@container` hides overlay tags
  at ≤350px; no JS matchMedia needed for layout.

---

## Deliverable checklist for blueprint writers

- [ ] File is `design/bert/lesson-N.md` with the exact six-line header
      (`# Lesson N — ...`, `**Promise:**`, `**Story:**`, `**Visual world:**`,
      `**Code thread:**`, `**Real result by the end:**`) and one
      `## N.M — <tab> · "<title>"` section per chapter, using the exact
      headings and bold labels from the blueprint format above.
- [ ] Lesson title, lesson tab, lesson promise, chapter tab, chapter title and
      intro match the metadata tables character-for-character (no curly-quote
      or dash substitutions).
- [ ] Chapter intro is a single line; prose copy totals ≤ 110 words and matches
      the Copy block in the chapter spec verbatim; labels and feedback strings
      match their spec verbatim.
- [ ] Every number traces to this brief, `src/bert/data.ts`, the chapter's
      tested snippet run, or (5.3 only) `src/bert/lab/tinyRun.json`; negative
      claims (no causal mask, no hotel, no gradient-clipping claim) hold.
- [ ] Scene matches the matrix row and the 608 / 480 / 350 / 280 layout notes;
      no forbidden GPT-2, Llama 3 or Mixtral props; no box-inside-box (only
      6.3's poster is a container); no colour-only meaning; handwriting ≤ 10
      words per label.
- [ ] Interaction lists every control, default state, transition, exact nudge,
      reveal and keyboard/tap fallback; checks use real buttons with ≥ 44px
      targets, retries stay open, no red X and no "Wrong"; one live region per
      chapter (6.3 uses it for its reminder only).
- [ ] Main visual states its complete static `prefers-reduced-motion` pose and
      any motion gate.
- [ ] Python snippet is the exact tested code with exact output and "point at"
      labels; filename matches; no dependency beyond `numpy` and stdlib.
- [ ] Hand-drawn details are 2–4 meaningful items; Avoid list and
      Implementation hints are specific to the chapter.
- [ ] Before submitting, re-read this brief's voice rules and the lesson's
      neighbours in the matrix; run a grep for placeholder markers and for
      emoji or tick/cross glyphs; confirm no source files were edited.
