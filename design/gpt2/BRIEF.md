# Building LLM · Course 01 — Re-building GPT-2 from scratch

This brief is the shared source of truth for the six lesson writers. Read
`../../design.md` first for the visual system and the Field Notes voice. This
course lives in the same notebook universe, but it is its own series.

## The series

**Building LLM** — replicate popular models from scratch. First course:
**Re-building GPT-2 from scratch**. Python + NumPy only, no ML/algorithm
libraries. The learner is a curious adult who can read simple Python and
remembers almost no linear algebra; every formula is introduced through a
picture, then shown as a short runnable NumPy snippet. They leave able to
explain and rebuild GPT-2's forward pass, loss, optimizer and sampler.

Course promise (one line): **One job — guess the next token — built into a
124-million-parameter machine, one NumPy array at a time.**

Structure: 6 lessons × 4 chapters = 24 short chapters. Every chapter has one
big visual/interaction, one "check yourself" beat, and one compact Python
snippet. A lesson is a short story in four beats: hook → mechanism → nuance →
build/use it.

## The tiny model we actually build (use everywhere)

We build a **Tiny GPT-2** (the same architecture as GPT-2, smaller numbers):

| knob | Tiny GPT-2 | real GPT-2 small (124M) |
| --- | --- | --- |
| vocab_size | 256 (raw bytes) | 50,257 (byte-level BPE) |
| block_size (context) | 64 | 1,024 |
| n_embd | 64 | 768 |
| n_head | 4 (head_dim 16) | 12 (head_dim 64) |
| n_layer | 2 | 12 |
| mlp hidden | 256 (4 × n_embd) | 3,072 |
| parameters | 120,576 | 124,439,808 (≈ 124M; tied head) |
| dropout | 0.0 in the lab run | 0.1 in GPT-2 |

Parameter count: `wte 256×64 = 16,384` + `wpe 64×64 = 4,096` +
2 blocks × 49,984 + final LN 128 = **120,576**. Per block (with GPT-2's
biases): LN×2 = 256, c_attn `64×192+192 = 12,480`, c_proj `64×64+64 = 4,160`,
c_fc `64×256+256 = 16,640`, mlp c_proj `256×64+64 = 16,448`.

Real GPT-2 small: wte 38,597,376 + wpe 786,432 + 12 × 7,087,872 + ln_f 1,536 =
124,439,808 (~475 MiB in float32). GPT-2 uses learned position embeddings,
pre-LayerNorm blocks, GELU (tanh approximation), causal multi-head attention,
and ties the LM head to `wte` (no bias on logits).

Tokenizer note: chapter 1.1 teaches GPT-2's real byte-level BPE (50,000 merges;
vocab 50,257). The hands-on Tiny GPT-2 lab run reads raw bytes (vocab 256) so
training finishes on a laptop; say this out loud once, without apology.

## One canonical next-token distribution (chapters 4.3, 5.0, 5.1, 6.0)

Prompt `"the cat sat on the"`; candidates and logits:

```
tokens: [" mat", " rug", " floor", " sofa", " bed", " moon"]
logits: [ 3.0,     2.4,    2.0,      1.5,    1.0,   0.2 ]
probs (T=1): [0.428, 0.235, 0.157, 0.096, 0.058, 0.026]
```

Correct next token is `" mat"`. Cross-entropy loss = 0.848; perplexity ≈ 2.34.
Use this exact table wherever a next-token distribution is shown by hand.
Lesson 5.4's training playback uses the real Tiny GPT-2 run
(`src/gpt2/lab/tinyRun.json`) instead; write against that data shape and leave
clear placeholders the lead will wire.

## Voice & copy rules

- Warm, curious, second person, concrete nouns, zero hype, no emoji.
- Short sentences. Explain the *why* before the *how*; every mechanism starts
  with a problem the reader can feel ("if every word just looked at itself…").
- Do not repeat the same rhetorical move every chapter (no "Guess first" on
  every page, no "Question" title everywhere). Mix statements, questions,
  small dares.
- Prose budget per chapter: **≤ 110 words** (excluding code, labels, diagram
  text, and feedback strings). Most chapters 60–95 words. Exact copy in the
  blueprint, not summaries.
- Never use the handwritten font for sentences longer than ~10 words.
- Avoid "box inside box". Use open paper, margin notes, arrows, underlines,
  diagrams, torn slips, tape, stamps, fold-outs. At most ONE container panel
  per chapter, and only when it earns its place.
- Never rely on colour alone; every control is keyboard operable; every
  interaction has a tap alternative; `prefers-reduced-motion` loses no
  information. State fallbacks in the blueprint.

## Anti-repetition contract

Every chapter's **main interaction** is assigned below. The "check yourself"
beat must also vary: use inline predictions, click-to-reveal, spot-the-bug,
drag-to-order, fill-the-shape, choose-the-next-op, slider targets, tiny
simulations — and only sometimes a 2–4 option multiple choice. No chapter
should reuse the exact QuizCard look from Book 01. Do not make the check
another bordered quiz panel; put it in the flow of the page (margin prompt,
margin note, tab, flap, caption).

Visual metaphors are assigned per chapter; make each scene physically
specific and different from its neighbours. Reuse colours and paper props,
not whole compositions.

## Shared Python rules

- NumPy + Python stdlib only (`math`, `re`); no torch, no sklearn, no tiktoken.
- Snippets are short (aim 4–18 lines), runnable as printed, idiomatic NumPy,
  with shapes stated in a nearby comment or label. Verify every snippet and
  every number with `python3` + NumPy before putting it in the blueprint.
- GPT-2 details must be faithful: pre-LN, causal mask with `-1e10`/`-inf`,
  scaled scores `/ sqrt(head_dim)`, GELU tanh approx, tied LM head,
  LayerNorm with `eps=1e-5` and `gamma`/`beta`, AdamW with decoupled weight
  decay, warmup + cosine LR schedule. Keep variable names consistent across
  chapters: `wte, wpe, c_attn, c_proj, c_fc, ln_1, ln_2, ln_f`. Batch/seq
  shapes: `ids (B, T)`, `x (B, T, C)`, `q/k/v (B, T, C)`, `scores (B, nh, T, T)`,
  `logits (B, T, vocab)`.

## Blueprint format (exact headings, one file per lesson)

Write `design/gpt2/lesson-N.md`:

```
# Lesson N — <lesson title>  (tab: "<short lesson tab>")

**Promise:** one sentence.
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this lesson.
**Code thread:** files/functions introduced and carried forward.
**Real result by the end:** what the learner has working.

## N.0 — <tab> · "<chapter title>"
- **Intro (one line, shown under the title):** exact words.
- **Why this, now:** 1–2 sentences of motivation in plain language.
- **Main visual:** exact scene, objects, labels, layout at 608px and how it
  simplifies at 350px/280px. Say what animates and what the static reduced-
  motion pose is.
- **Interaction:** initial state, every control, state transitions, exact
  feedback/nudges, keyboard and tap fallbacks. Primary interaction must match
  the assigned pattern below.
- **Copy:** exact page copy: headings, short paragraphs, labels, arrow notes,
  caption/bridge at the end. Keep prose ≤ 110 words.
- **Check yourself:** format (not always MCQ), exact prompt, options/answer,
  gentle nudge and reveal.
- **Python snippet:** filename, exact tested code, expected output/shape,
  what to point at in the code (one or two labels).
- **Numbers:** every value used, where it comes from (verified with NumPy).
- **Hand-drawn details:** 2–4 specific arrows/underlines/stamps/tape notes
  that carry meaning (not decoration).
- **Avoid:** traps specific to this chapter (repetition with earlier chapters,
  clutter, wrong intuitions).
- **Implementation hints:** React state, shared kit pieces, responsive notes.
```

Do not leave copy as "TBD" (except real-run numbers in 5.4, which must state
the JSON fields and where they appear). Write the actual words.

## Assigned lesson map & primary interactions

### Lesson 1 — The prediction machine  (tab: "Next token")
Story: GPT-2 is an autocomplete with one job; to feed it we turn text into
tokens, tokens into tensors, and then meet the machine we'll build.
- 1.0 <tab "Next token"> **"It only guesses the next token."** — branching
  completion / probability branches on a tiny prompt (not MCQ); frame the
  whole course. Metaphor: a railway switchyard of possible next words, or a
  typewriter with weighted keys. Hook copy short.
- 1.1 <tab "BPE"> **"Cut text into tokens."** — byte-level BPE merge press:
  click/tap the next most frequent pair in a tiny corpus ("low lower lowest")
  and watch pieces fuse; show `" token"` vs `" token"` and GPT-2's 50,257.
  Metaphor: beads on a string fusing into charms. Code: BPE train/encode loop.
- 1.2 <tab "Tensors"> **"Everything is an array of numbers."** — shape-tag
  luggage run: follow a batch of token ids through embedding lookup, matmul,
  softmax; click each station to see `(B, T)` → `(B, T, C)` → `(B, T, vocab)`.
  A tiny "say the shape" check. Metaphor: parcel tags / conveyor with shape
  stamps. Code: NumPy array ops for the pipeline.
- 1.3 <tab "Blueprint"> **"Meet the machine we're building."** — exploded
  blueprint of Tiny GPT-2: click each part of the drawing to see its shape,
  parameter count and job; total 120,576. Shows the 6-lesson route. Not a
  quiz; a parts tray + "what we'll train" stamp. Code: config dict + param
  counter.

### Lesson 2 — Words become vectors  (tab: "Vectors")
Story: the model needs numbers with meaning and order; LayerNorm keeps the
maths steady; the residual stream is the page every layer writes on.
- 2.0 <tab "Lookup"> **"Every token owns a row."** — embedding table as a
  wall of pigeonholes / card catalog: pick sample words, pull out their
  64-number rows; show similar-use rows drift together during training (a
  mini before/after). Code: `wte`, `x = wte[ids]`, gradient scatter-add.
  Metaphor: card-catalog cabinet of numbered drawers.
- 2.1 <tab "Position"> **"Order needs a stamp."** — seat-ticket stamp: toggle
  position stamp on/off and swap two tokens to see that without positions
  "dog bites man" and "man bites dog" give the same multiset of rows; with
  positions they differ. Slider/controls move a token to a new seat and show
  its vector gaining that seat's stamp. Code: `wpe`, `x = wte[ids] + wpe[:T]`.
  Metaphor: numbered seat tickets / date stamps on a rail card.
- 2.2 <tab "Norm"> **"One row at a time."** — LayerNorm as centring a wobbly
  stack of bars on a ruler: interactive row of 64 values; toggles for raw vs
  normalized; sliders for gamma and beta; live mean ≈ 0, std ≈ 1. Check:
  predict what happens if gamma is all zeros (inline prediction). Code:
  GPT-2 LayerNorm forward.
- 2.3 <tab "Residual"> **"A scratchpad that never gets erased."** — residual
  stream as a long scroll/receipt for one token; step through layers and
  watch attention and MLP paste small edit strips onto it (`x = x + ...`)
  instead of replacing it. Toggle "add" vs "replace" to see the original
  signal survive or vanish. Code: residual adds + shape note. Metaphor:
  rolling receipt with margin edits.

### Lesson 3 — Attention, written out  (tab: "Attention")
Story: every token makes three projections, may only look left, splits into
four heads, and then we read the whole function line by line.
- 3.0 <tab "Q · K · V"> **"Three projections, three jobs."** — a token's row
  is multiplied by three weight matrices: query (what I'm looking for), key
  (what I advertise), value (what I'll hand over). Interactive: pick a token
  on the sentence; its vector fans through three matrices into three coloured
  cards with shapes `(T, 64)` each, live dot-product preview with one other
  token. Metaphor: library search slip (Q), spine label (K), page contents
  (V). Code: `wq/wk/wv` split of `c_attn` + matmul.
- 3.1 <tab "Mask"> **"No peeking ahead."** — causal mask as a folding screen
  across a grid of scores: click a query row; toggle "before softmax" to see
  future cells set to `-inf`, then softmax bars on the allowed cells. Show
  scale by `1/sqrt(16)`. Check: click the cell that must be hidden. Code:
  `scores = q @ k.T / sqrt(d)`, mask, softmax. Metaphor: folding room divider
  / theatre blinds.
- 3.2 <tab "4 heads"> **"Four conversations at once."** — split `c=64` into
  4 heads × 16; pick a head and see its own small attention pattern and
  colour on the sentence; toggle "split / merge" to watch `(T,64)` reshape to
  `(T,4,16)` then concatenate and pass through `c_proj`. Check: match each
  head's pattern in a different format (inline selects, not quiz card). Code:
  multi-head loop + concat + output projection. Metaphor: four coloured
  reading lamps / four lanes merging.
- 3.3 <tab "In NumPy"> **"Attention, line by line."** — the full causal
  multi-head attention function in NumPy (~20–25 lines) as a code walker:
  click a line and a diagram beside it lights the matching stage/shape; plus
  a tiny "find the bug" toggle (three planted bugs: missing scale, wrong
  mask, forget concat or wrong transpose) with gentle reveal. Numeric
  self-check: run on a fixed `(2, 5, 64)` input and verify attention rows sum
  to 1 and shape returns `(2, 5, 64)`. Metaphor: annotated fold-out schematic
  attached to a code slip.

### Lesson 4 — The transformer block  (tab: "Block")
Story: attention alone is linear; a block adds a small nonlinear brain
(MLP + GELU), wraps both pieces in LayerNorm + residual shortcuts, then we
stack blocks and tie the output head to the embedding table.
- 4.0 <tab "GELU"> **"A softer switch."** — MLP funnel `64 → 256 → 64` and
  GELU vs ReLU: drag a value x along the curve (or slider) and see both
  activations; show how negative values leak a little instead of dying. A
  bank of soft dimmer switches for 256 neurons reacting to a toy vector.
  Check: pick which neuron will be barely lit. Code: GELU tanh approx + MLP
  forward. Metaphor: organ pipes / dimmer bank.
- 4.1 <tab "Block"> **"Read, think, add."** — pre-LN block as a postcard
  riding two workshops (attention, MLP) with bypass conveyor belts that add
  the original back. Toggle "residual shortcuts off" and watch the signal
  norm collapse/explode across 12 layers (live compute with fixed matrices);
  toggle pre-LN vs post-LN. Check: click which line is added before or after
  LN. Code: `Block.forward` with two residual adds. Metaphor: bypass conveyor
  / train siding.
- 4.2 <tab "Tie head"> **"Stack the blocks, share the dictionary."** — layer
  tower (2 tiny vs 12 GPT-2) and the tied output head: every row of `wte` is
  a candidate; logits are dot products between final hidden state and each
  row. Interactive: hover/click candidate rows and watch a dot-product meter
  pick top tokens; toggle tied vs untied to see parameter savings; show final
  `ln_f`. Code: stack + `ln_f` + `logits = x @ wte.T`. Metaphor: tower of
  drawers + voting booth / matching fingerprint.
- 4.3 <tab "Dry run"> **"Run the whole thing."** — control-room dashboard:
  press "run" / step through the whole forward pass with shapes at each
  station and the canonical next-token distribution for `"the cat sat on
  the"`; inspect top-5 logits/probs; toggle a "peek inside" pane for a
  residual vector. Check: choose the next station in the pipeline / predict
  shape before running. Code: compact `GPT.forward`; wires to the real lab
  model JSON if available (lead wires).

### Lesson 5 — Training from scratch  (tab: "Training")
Story: the model guesses, we measure surprise, pass blame backwards, let
AdamW nudge every number, and press play on a real Tiny GPT-2 run.
- 5.0 <tab "Loss"> **"How surprised were you?"** — soften logits into
  probabilities and read surprise as `-log p(correct)`. Interactive using the
  canonical distribution: drag how much probability mass goes to `" mat"`
  (or scrub logits) and watch the surprise-o-meter and loss (0.848 at the
  real split) move; show p=1 → loss 0 and rare correct → huge loss. Check:
  which of two predictions has lower loss (visual pair, not MCQ). Code:
  stable softmax + cross-entropy. Metaphor: surprise-o-meter / eyebrow gauge.
- 5.1 <tab "Backprop"> **"Pass the blame backward."** — reverse conveyor:
  gradient tells each weight "nudge this way to lower the loss". Start from
  `dlogits = probs; dlogits[target] -= 1`; step backward through a tiny
  chain (logits ← hidden ← weight) and show local gradients; a toggle "check
  with finite differences" verifies numerically. Check: predict the sign of
  the gradient for the wrong-but-confident token. Code: CE gradient +
  chain-rule toy + grad-check snippet. Metaphor: returns slip / reverse
  conveyor.
- 5.2 <tab "AdamW"> **"Two notebooks and a clock."** — optimizer as a walker
  with two notebooks: momentum (running average of gradients) and variance
  (running average of squared gradients); weight decay as a gentle pull to
  zero. Interactive: step AdamW on a 1D curve (or two weights) with sliders
  for lr and weight decay; show the LR clock (linear warmup then cosine
  decay) as a scrubber; compare a few steps vs SGD. Check: what happens with
  lr=0 or huge lr (inline). Code: AdamW step + lr schedule. Metaphor: hiker
  with two memo pads + a clock.
- 5.3 <tab "Train"> **"Press play."** — time machine over the real Tiny
  GPT-2 training run: play / scrub steps, loss curve falls, a text sample
  box rewrites itself from early noise to readable lines, and the same
  training-loop code highlights; learner can toggle "show batches" to see a
  `(x, y)` pair shifted by one (next-token targets). Code: data batching +
  training loop. Data: `tinyRun.json` schema — write against fields
  `{config, corpus, prompt, loss_steps: [[step, loss],...], checkpoints:
  [{step, loss, sample}], final_loss}`; leave placeholders for exact numbers
  that the lead fills from the real run. Metaphor: tape recorder / lab
  notebook with timestamped sample strips.

### Lesson 6 — Generate, then scale up  (tab: "Generate")
Story: turn logits into text with temperature/top-k/top-p, stop re-reading
the past with a KV cache, dial the knobs until they match GPT-2 124M, then
keep the whole machine on one page.
- 6.0 <tab "Sampling"> **"Pick a token, not always the top one."** —
  sampling raffle: bars for the canonical 6 candidates driven by temperature,
  top-k and top-p; "draw a token" button (seeded so repeatable; maybe
  animation under no-preference); show greedy vs sampled. A strip of
  hand-drawn tickets. Check: what does temperature → 0 do (inline). Code:
  temperature/top-k/top-p + `np.random.choice`. Metaphor: raffle drum / prize
  tickets.
- 6.1 <tab "KV cache"> **"Don't read the whole page again."** — serving
  line: generating token 1..T with cache versus recomputing the whole prefix
  each step. Interactive: step/play generation; two counters compare tokens
  passed through the model (T(T+1)/2 vs T, or with cache each step processes
  1 token but stored K/V grow to T); memory tray fills with K/V slips. Show
  context window 1,024. Check: how many token-passes for 10 generated tokens
  without cache (55) vs with (10). Code: cached generation loop. Metaphor:
  hold shelf / memory tray of stamped K/V cards.
- 6.2 <tab "GPT-2 124M"> **"Turn the knobs up to GPT-2."** — dial-a-config
  bench: sliders for n_layer (2..12), n_head (1..12), n_embd (64..768 step
  64), context (64..1024). Presets: Tiny GPT-2, GPT-2 small/medium/large/XL
  (124M, 355M, 774M, 1.5B). Live parameter count, memory (fp32), and a "match
  target" stamp when 12/12/768/1024/50,257 reached. Check: match the 124M
  card. Code: parameter counter function + config table. Metaphor: radio
  bench / mixing desk with dials.
- 6.3 <tab "One page"> **"GPT-2, on one page."** — the keep-it fold-out
  poster: one continuous hand-drawn schematic from prompt → bytes/tokens →
  wte+wpe → 12 blocks (LN→QKV→mask→softmax→c_proj→add→LN→MLP→GELU→add) →
  ln_f → tied logits → sampling; hover/tap hotspots for one-line reminders;
  a "train it" margin strip (loss → backprop → AdamW); six key sentences in
  hand-lettering; small "you built it" checklist and where to go next
  (train longer, try BPE, scale to 124M). Should stand alone as a screenshot.
  No quiz. Code: 10-line "whole model" recap. Metaphor: fold-out field guide
  / pull-out poster.

## Deliverable checklist for each writer
- File exists at `design/gpt2/lesson-N.md`, exact headings, no TBD copy.
- All four chapters present with exact copy, interaction specs, tested
  snippets, numbers, check-yourself, avoid list, implementation hints.
- You ran `python3` on every snippet and pasted expected output/shape into
  the blueprint (report that you did).
- Stay in your assigned lesson; do not write other lessons' files.
