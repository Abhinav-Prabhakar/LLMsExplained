# Field Notes — the main series (Books 02–07)

Shared source of truth for the six upcoming books on the Field Notes shelf
(`design.md` → "Library homepage" has the series frame, palette, voice and
cover-vignette signatures). Book 01, *How Attention Works*, is already live and
is NOT touched by this brief. Books 02–07 each become a full interactive
notebook: **8 chapters, numbered 0–7**, same hand-drawn Field Notes paper world,
read in order.

Series arc: *Build an LLM from the ground up.* Book 01 shows how attention
weights mix meaning. The six books that follow carry the learner from raw text
all the way to a small assistant that writes. The voice is warm, curious,
concrete, second person, zero hype, no emoji. The reader is a curious adult
who remembers almost no linear algebra; every idea arrives as a physical
picture first.

This main series is **conceptual and interactive** (no Python track required in
the chapters; a short illustrative formula or pseudo-line on a paper slip is
fine when it helps). The separate "Building LLM" series (GPT-2 from scratch) is
code-first; do not reuse its metaphors or code-slip styling here.

## The seven books and their visual signatures

| Book | id (route + dir) | Title | Cloth | Vignette / motif | Chapters |
| --- | --- | --- | --- | --- | --- |
| 01 | `attention` | How Attention Works | blue #2F5D8C | highlighter and ink threads | LIVE — do not touch |
| 02 | `embeddings` | Tokens & Embeddings | green #4E735F | **The Word Butcher's Map** — scissors snip a paper tape into token slips; scraps fly to dots on a meaning map | 0–7 |
| 03 | `block` | The Transformer Block | red #A94835 | **The Bookbinder's Press** — a two-shelf press, token cards, blue arcs, rollers, a red residual ribbon, a yellow "+" | 0–7 |
| 04 | `training` | Training & Gradients | ochre #B4842C | **Rolling Down the Margin** — a loss curve, a yellow bead rolling downhill, nudging weights | 0–7 |
| 05 | `sampling` | Sampling & Generation | teal #3F6E72 | **The Maybe Fan** — probability cards fan out, one yellow card is picked, a new dash is written | 0–7 |
| 06 | `alignment` | Alignment & Chat | plum #8A536F | **The Red-Pencil Reply** — a draft is struck out, a feedback tab is clipped on, a pencil circles what helped, a reply bubble earns a mint check | 0–7 |
| 07 | `capstone` | Capstone: Build a Tiny GPT | charcoal #35322D | **The Pocket Press** — paper tape goes in, a dial turns, a red belt runs, a crank turns, a word strip slides out with a yellow bookmark flag | 0–7 |

Planned routes (1-based not used here; chapters are 0–7 like Book 01):
`#embeddings/0` … `#capstone/7`. Shell chrome and routing are built by the lead.

## Book outlines (use these chapter slots; polish titles/tabs in your blueprint)

Each chapter has a **short tab** (≤ 11 characters, shown on the edge tab) and a
**title** (one sentence, 3–8 words). The eight slots follow Book 01's rhythm:
hook → pieces → mechanism → nuance → build/keep.

### Book 02 — Tokens & Embeddings (`embeddings`)
Blurb on shelf: "Words become pieces, then points on a map."
- 2.0 Hook — text is not numbers yet; the model's first job is cutting and
  indexing. Metaphor world: the butcher's counter / order tickets.
- 2.1 Tokens — cut a sentence into subword pieces; why pieces beat words and
  letters; leading-space / whole-word quirks shown concretely.
- 2.2 Token IDs — every piece gets a number; numbers are addresses, not sizes
  or meaning; vocabulary table lookup.
- 2.3 Embeddings — each ID points to a row of numbers; the row is the word's
  coordinates in meaning space.
- 2.4 The meaning map — nearby words are used alike; directions can carry
  relationships; show a small 2D map with points and arrows.
- 2.5 Position — the same pieces in a different order must mean something
  different; add a seat/position signal.
- 2.6 One word, many senses — static vectors vs context-shaped meaning
  (bridge to attention: the vector a later layer hands on is coloured by
  neighbours).
- 2.7 Build it — assemble the front half: text → tokens → IDs → vectors (+
  position) → contextual vectors; keep a compact map card.

### Book 03 — The Transformer Block (`block`)
Blurb: "Attention, a small brain, and a shortcut around both."
- 3.0 Hook — the block as a workshop with a conveyor and one rule: read,
  think, add back.
- 3.1 LayerNorm — keep every row on a sane scale; centre and measure before
  the heavy machinery.
- 3.2 Causal attention — each token may look left only; the press binds
  earlier cards into the current one (recap only what Book 01 built, then
  causal mask + scaling).
- 3.3 Multiple heads — several readers run in parallel and their notes are
  stitched back together.
- 3.4 The MLP — a wide "small brain": expand, gate, squeeze back; per-token
  thinking after attention's gathering.
- 3.5 Residual stream — the red ribbon: blocks add edits to a shared page
  instead of replacing it.
- 3.6 Stacking blocks — same shape in, same shape out, layers refine in turn.
- 3.7 Build it — put one full pre-LN block in order and see a token row
  change; keep a block diagram card.

### Book 04 — Training & Gradients (`training`)
Blurb: "Guess, measure the miss, nudge the weights."
- 4.0 Hook — untrained weights guess wildly; a training loop is guess →
  measure → adjust.
- 4.1 Loss — turn "how wrong" into one number (cross-entropy as surprise;
  lower is better; relate to next-token odds).
- 4.2 Slope — a single weight and a loss curve; derivative as direction and
  steepness; rolling downhill.
- 4.3 Backprop — passing the blame backward through a tiny chain; local
  nudges compose (no scary chain-rule wall).
- 4.4 Gradient descent — step size / learning rate; too small vs too large;
  a walk down the loss valley.
- 4.5 Batches & noise — one example vs a batch; gradients wobble but average
  out.
- 4.6 Momentum & Adam — two running notebooks (direction and scale) and a
  clock; why optimizers move faster and steadier than plain descent.
- 4.7 Build it — run a tiny training loop (a single weight or small curve),
  watch loss fall and predictions sharpen; keep a training-loop card.

### Book 05 — Sampling & Generation (`sampling`)
Blurb: "One word at a time, with a little luck."
- 5.0 Hook — the model outputs odds, not a sentence; picking is a separate
  step.
- 5.1 Greedy vs sampling — always top vs roll loaded dice; why always-top
  gets dull/loops.
- 5.2 Temperature — a dial that flattens or sharpens the odds; same logits,
  different temperament.
- 5.3 Top-k & top-p — trim the unlikely tail before rolling; keep it
  concrete and mathematically honest.
- 5.4 The loop — feed the picked token back in; one step at a time until a
  stop token; what context window means.
- 5.5 Rereading vs remembering — naive regeneration vs caching past keys and
  values (intuition, no heavy math); why generation speeds up.
- 5.6 Seeds & repeats — same prompt, same seed = same story; why outputs
  vary and how to tame them.
- 5.7 Build it — generate a tiny paragraph from a starter, tuning temperature
  /top-k; keep a sampler card.

### Book 06 — Alignment & Chat (`alignment`)
Blurb: "A raw completion learns to become a helpful reply."
- 6.0 Hook — a next-token machine autocompletes; an assistant answers. The
  gap is learned behaviour.
- 6.1 Instructions — roles and chat templates: how a conversation is packed
  into tokens the model can continue.
- 6.2 Imitation — learning from examples of good replies (supervised
  fine-tuning); strengths and limits.
- 6.3 Preferences — same prompt, two candidate replies; humans mark which is
  better. Why comparisons are easier to give than perfect answers.
- 6.4 Reward — turning preferences into a score; a policy nudged toward
  higher-scoring replies (RLHF in pictures).
- 6.5 Staying grounded — the policy must not drift into nonsense just to
  chase reward; keeping close to the sensible base (KL / anchor) and why
  honesty and refusals matter.
- 6.6 Evaluation & red-teaming — test prompts, a rubric, catching failure
  modes; alignment is an ongoing practice, not one stamp.
- 6.7 Build it — turn a raw completion into a helpful reply step by step;
  keep an alignment card.

### Book 07 — Capstone: Build a Tiny GPT (`capstone`)
Blurb: "Assemble every piece into a small machine that writes."
- 7.0 Hook — parts bin: every piece from Books 01–06 laid out; the goal is a
  small end-to-end machine that produces text.
- 7.1 The forward pass — data flows through embeddings → blocks → read-out →
  odds; shapes stay consistent.
- 7.2 Training — loss, backward nudge, optimiser step; a tiny real loop or
  honest toy curve with a live loss readout.
- 7.3 Sampling — turn the trained logits into tokens with temperature; a
  short generated strip.
- 7.4 Making it an assistant — wrap the raw generator with a chat template
  and an alignment layer/judge; compare raw vs helpful reply.
- 7.5 Debugging a model — when output is bad, trace where it went wrong
  (data, tokenizer, learning rate, prompt, sampling).
- 7.6 One page — the whole machine on a fold-out sheet, every part labeled
  with the book that built it.
- 7.7 Keep building — what to try next, a checklist/rubric, and a certificate
  stamp ("Tiny GPT assembler").

These are guides, not straitjackets: improve a slot if you find a better
metaphor or sequence, but keep 8 chapters (0–7), keep the book's assigned
visual world and cloth colour, and say what changed in your reply.

## Copy rules

- Warm, curious, second person, concrete nouns, zero hype, no emoji. Short
  sentences. Explain the *why* before the *how*; mix statements, questions,
  small dares — do not open every chapter the same way.
- Prose budget per chapter: **≤ 110 words** excluding code, labels, diagram
  text, check prompts/feedback, and the final bridge sentence. Most chapters
  60–95 words. Exact copy in the blueprint, not summaries.
- Never use the handwritten font for sentences longer than ~10 words (short
  labels, margins, stamps only).
- Avoid "box inside box". Use open paper, margin notes, arrows, underlines,
  diagrams, torn slips, tape, stamps, fold-outs. At most ONE container panel
  per chapter, and only when it earns its place.
- No QuizCard clone. No bordered quiz panel. Checks are part of the page
  (margin prompt, flap, inline pick, click cell, drag order, etc.).
- Never rely on colour alone; every control keyboard operable; every
  interaction has a tap fallback; `prefers-reduced-motion` loses no
  information.
- GPT/LLM facts must be accurate. Avoid overclaiming ("the model understands"
  etc.). Numbers/examples must be internally consistent; verify any computed
  numbers with Python before writing them down.

## Anti-repetition contract

Across Books 02–07 (and distinct from Book 01's sticky-note hook, spotlight
slider, mixing palettes, head switcher and pipeline drag, and distinct from
the GPT-2 course's railway switchyard, bead-string BPE press, luggage conveyor,
exploded blueprint, code walker, etc.), give every chapter:

- its own physical metaphor / composition inside the book's visual world;
- its own **primary interaction** (e.g. cut/snip & sort, map drag, coordinate
  scrubber, die roller, press crank, loss-curve roller, gradient tug, lens,
  chat-template packing, preference two-up, policy dial, …);
- its own **"Check yourself" format** (e.g. lift-the-flap, spot-the-bug,
  inline pick, click-the-cell, slider target, drag-to-order, fill-in-the-blank
  stamp, margin prediction, matching thread, mini-simulation). Only
  occasionally a 2–4 option pick; never the old QuizCard look.

Within a book, vary layouts so chapters don't look like reskins: scene type,
direction (horizontal/vertical/radial), dominant prop, and check placement
should all change.

## Blueprint format (`design/fieldnotes/book-N.md`)

Write the file at the exact path given by the lead. Use this structure:

```
# Book N — <Title>  (id: "<id>")

**Promise:** one sentence.
**Story:** 3–5 sentences: the through-line and why each beat follows.
**Visual world:** palette/props/motifs for this book, and what stays fixed
across its eight chapters.
**Real result by the end:** what the learner can explain or do.

## N.0 — <tab> · "<chapter title>"
- **Intro (one line, shown under the title):** exact words.
- **Why this, now:** 1–2 sentences.
- **Main visual:** exact scene and labels at 608px, how it simplifies at
  350px and 280px, and what animates / static reduced-motion pose.
- **Interaction:** initial state, every control, state transitions, exact
  feedback/nudges, keyboard and tap fallbacks, aria-live behavior. Primary
  interaction must be specific here.
- **Copy:** exact page copy: hand line, short body paragraph(s), labels,
  arrow notes, check copy, final bridge sentence. Keep prose ≤ 110 words.
- **Check yourself:** format, placement, exact prompt, options/answer,
  gentle nudge, reveal, keyboard/tap notes.
- **Numbers:** every number/example/table used, checked.
- **Hand-drawn details:** 2–4 specifics that give the chapter its character.
- **Avoid:** traps, clichés, or things that would repeat another chapter.
- **Implementation hints:** data, pure helpers, state, responsive plan,
  accessible controls.
```

Aim for a blueprint detailed enough that a builder can implement it without
inventing copy or layout. Keep each chapter to one big visual, one check, and
a small set of controls — right-sized.

## Builder contract (for later)

Each book will be implemented by a separate subagent in its own directory,
rendering the inside of the shared `<main class="chapter">`; the lead supplies
shell, routes, registry and metadata. Reuse the shared paper palette and
components, scope CSS with a book prefix (`.b2-`, `.b3-`, …), and keep
everything responsive at 280/350/480/608px content width and accessible.
