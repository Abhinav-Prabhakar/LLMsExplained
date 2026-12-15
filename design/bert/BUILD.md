# Building the BERT course chapters — builder contract

Read your assigned blueprint in `design/bert/lesson-N.md` and
`design/bert/BRIEF.md` (copy rules, canon numbers, metadata, data/lab
contracts, anti-repetition matrix, chapter specs). Then build the four chapter
components and their CSS for your lesson. Your deliverables are **only** the
chapter files, `lesson.css` and optional `parts.tsx` inside
`src/bert/chapters/lessonN/`. **Do not edit shared files** (`src/bert/data.ts`,
`src/bert/lab/*`, `src/bert/registry.tsx`, `src/bert/BertCourse.tsx`,
`src/bert/course.css`, `src/content/*`, `src/lib/route.ts`, `src/gpt2/*`,
`src/home/*`, `App.tsx`) and do not edit `design/bert/*` (BRIEF, BUILD,
blueprints) or any other course's files. The lead owns the data module, lab
JSON, shell, route and registry, and registers your components. If a shared
file seems to need a change, report a shared-file request instead of editing
it.

## Files you own

Lesson N lives in `src/bert/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0FillBlank.tsx | Ch1_1WordPiece.tsx | Ch1_2OneSequence.tsx | Ch1_3Blueprint.tsx |
| 2 | Ch2_0Sum.tsx | Ch2_1LayerNorm.tsx | Ch2_2Masking.tsx | Ch2_3Padding.tsx |
| 3 | Ch3_0Qkv.tsx | Ch3_1Scores.tsx | Ch3_2Heads.tsx | Ch3_3InNumpy.tsx |
| 4 | Ch4_0Gelu.tsx | Ch4_1Block.tsx | Ch4_2Output.tsx | Ch4_3DryRun.tsx |
| 5 | Ch5_0Loss.tsx | Ch5_1TieBack.tsx | Ch5_2Optimizer.tsx | Ch5_3Train.tsx |
| 6 | Ch6_0Classify.tsx | Ch6_1Pairs.tsx | Ch6_2Scale.tsx | Ch6_3OnePage.tsx |

Plus, inside the same lesson folder only:

- `lesson.css` — every chapter file imports `./lesson.css` (duplicate imports
  are fine; Vite dedupes).
- `parts.tsx` (optional) — local helper components and pure math/state helpers
  shared by your four chapters; it stays inside `lessonN/`. No new shared
  files, no new dependencies.

Each chapter file default-exports its React component. A component renders
the **inside of `<main class="chapter">` only**: do NOT render an `<h1>` and do
NOT repeat the lesson title, chapter title or intro line — the shell already
shows them. Start directly with your interactive scene and copy from the
blueprint. Render the blueprint's **Copy** block prose verbatim in body font
(not handwriting), together with its labels, captions and arrow notes; do not
add extra explanatory paragraphs.

**CSS scoping:** prefix every class, keyframe and custom property with the
lesson prefix — `.b1-…` for lesson 1, `.b2-…` for lesson 2, … `.b6-…` for
lesson 6 (keyframes `b1-…`–`b6-…`). Never style bare elements (`button`,
`figure`, `h2`) or shared classes (`.chapter`, `.code-slip`, `.doodle-btn`,
`.shape-tag`) from `lesson.css`; scope everything under your prefixed classes.
Give each chapter root `container-type: inline-size` and use container queries
(`@container (max-width: …)`) for the 608 → 480 → 350 → 280 layouts so the
scene responds to the actual column width.

## Import paths (from `src/bert/chapters/lessonN/Ch…tsx`)

| What | Import |
| --- | --- |
| Python code slip | `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";` |
| Inline UI bits | `import { Py, ShapeTag, MarginNote, HintMark } from "../../../gpt2/kit/ui";` |
| Shared data | `import { PROMPT, CANONICAL, TINY, BERT_BASE, BERT_LARGE, softmax, softmaxAt, fmt } from "../../data";` |
| Slider | `import { Slider } from "../../../components/Slider";` |
| Toggle | `import { Toggle } from "../../../components/Toggle";` |
| Doodle primitives | `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../../components/Doodle";` |
| Seeded rough helpers | `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";` |
| Reduced-motion hook | `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";` |
| Lab run JSON (5.3 only) | `import tinyRun from "../../lab/tinyRun.json";` |
| Lesson CSS | `import "./lesson.css";` |

Import only what you use — `noUnusedLocals` is on. `src/bert/data.ts` is
created and owned by the lead, with exactly these exports:
`PROMPT`, `CANONICAL`, `TINY`, `BERT_BASE`, `BERT_LARGE`, `softmax`,
`softmaxAt`, `fmt`. Import them; do not retype canonical values in components
or add exports to `data.ts`. `TINY` has **no `eps` field** — teaching snippets
and copy use `1e-12` for real BERT's LayerNorm epsilon; `1e-5` appears only as
the Tiny lab's own setting in 5.3 provenance, never as BERT's ε. If `data.ts`
seems out of sync with `BRIEF.md`, report it to the lead rather than editing
it. Full-precision canonical probabilities come from `softmaxAt(1)` (the
rounded `CANONICAL.probs` sum to 1.001); `fmt` is for integer counts only
(never losses, probabilities, MiB or `head_dim`).

## What the shell gives you

- **Content widths:** 280px at a 320px viewport, 350px at 390px, 480px at
  640px, 608px at ≥768px. Design at 608px, then simplify cleanly at 480, 350
  and 280px. Only code slips (`.code-slip-body`, `.code-output`) may scroll
  horizontally; the page itself must never overflow sideways at any width.
- **Fonts:** body Atkinson Hyperlegible via `font-body` (default); handwriting
  Patrick Hand via `font-hand` / `"Patrick Hand", "Segoe Print", cursive`;
  titles Caveat via `font-title`. Handwriting only for short labels, arrow
  notes and margin notes (≤ 10 words), never sentences.
- **Tailwind v4 utilities** work in TSX (`className="space-y-6"` etc.).
  CSS custom properties: `--color-paper #fbf7ee`, `--color-paper-2 #f4eee0`,
  `--color-desk #ece3d0`, `--color-tab #f1e9d9`, `--color-ink #23201c`,
  `--color-pencil #6e675e`, `--color-pen-blue #2f5d8c`, `--color-marker-red
  #c8462f`, `--color-marker-ink #a43b27`, `--color-highlight #f6d64a`,
  `--color-mint #bfe3c6`.
- **Kit components (named exports):**
  - `CodeBlock` props: `code: string; label?: string; activeLine?: number | null;
    onLineClick?: (line: number) => void; highlightLines?: number[];
    output?: string; bare?: boolean; className?: string; style?`. In walker
    mode (3.3 only) pass `onLineClick` + `activeLine`; lines become keyboard
    buttons. Show each blueprint snippet's filename label and output block.
  - `ui`: `Py` (inline code), `ShapeTag` (shape chips, tone
    `plain | blue | red | mint`), `MarginNote` (hand-written note, tone
    `red | ink | pencil | blue`), `HintMark` (small "?" nudge — use sparingly).
  - `Slider` props: `id, label, min, max, step, value, onChange, minLabel,
    maxLabel, valueText` (native range input; arrows/Home/End work).
  - `Toggle` props: `id, label, checked, onChange, offText, onText`
    (light-switch `role="switch"`, both states written as text). Use the
    exact `offText` / `onText` wording from the chapter spec, and keep the
    default `checked` state specified there.
  - `Doodle`: `Sketch` (renders seeded rough paths), `Swoosh` (underline),
    `RoughFrame`, `RoughBox`. Use frames/boxes sparingly — no box-inside-box;
    only 6.3's fold-out poster is a container panel.
  - `lib/rough`: `roughLine`, `roughRect`, `roughEllipse`, `roughArrow` return
    seeded path specs (`{ d, stroke, strokeWidth, fill }`). Always pass a
    stable `seed` string per element so nothing jitters on redraw.
  - `usePrefersReducedMotion()` returns a boolean; use it for any JS timer,
    auto-play, stagger or delayed reveal.
- **Shared CSS helpers** (global, already loaded by the shell): `.doodle-btn`
  (hand-drawn button), `.g-feedback`, `.g-feedback-good`, `.g-feedback-nudge`,
  `.g-karaoke`, `.margin-note-*`, `.py-inline`, `.shape-tag`,
  `.code-slip`/`.code-output`. Global `:focus-visible` gives a dashed pen-blue
  outline; don't remove it.

## Lesson wiring notes

| Lesson | Data / helpers to use | Watch-outs |
| --- | --- | --- |
| 1 | 1.0 pinned left/right/both tables; 1.1 real ids from BRIEF + snippet's own six-piece toy vocab; 1.2 real ids/segments fixture; 1.3 `TINY`, `BERT_BASE`, `fmt` | 1.0's three modes use local pinned arrays (left 0.327 `slept`, right 0.516 `sat`, both 0.585 `sat`), not `CANONICAL`. 1.1 shows `unplayable → ['un','##play','##able']` and `tokenization → ['token','##ization']` with real ids; `unbelievable` is one piece 23,653. 1.2 pads to 12 with id 0 and mask 0. 1.3 presets Tiny 129,798 / Backbone 120,960 / + pooler 125,120 / BERT-base 110,106,428; lab counts NSP but gives it zero gradient. No `tinyRun.json` |
| 2 | 2.0 pinned 7-slot E/P/S fixture; 2.1 pinned `PRE_STD` trace + post all 1.0, ε `1e-12`; 2.2 pinned strip, `BORROWED`, tally 73/11/16; 2.3 pinned raw scores + 8 live mask bits | 2.0 UI fixture is 8-wide toy rows (`E[2009]`, `P[4]`, `S[1]` for slot 4); snippet's `(12,8)/(16,8)` fixture is separate. 2.1 is post-LN (`Add, then normalise`); clamp buttons `Before add` / `After add`, default `After add`. 2.2 default slot 5 `[MASK]`, slot 6 `same`; borrowed words `today`/`cat`; true target tags never move. 2.3 mask bits default `11111000` (row A); toggling `Mask applied` switches raw vs masked weights; pads become `-1e9` before softmax, rows sum 1.000 |
| 3 | 3.0 pinned 7 × 7 weights + causal row; 3.1 pinned 6 × 6 raw scores + causal; 3.2 pinned 12 × 7 `[CLS]` head rows; 3.3 `CodeBlock` walker + `usePrefersReducedMotion`; `softmax` for local divider/mask math | 3.0 default query slot 4 (`it`), `Causal curtain` off; causal renormalises seats 0..q (query 4: cat 0.648, itself 0.169, slept 0). 3.1 `Score divider` 0.5–3.0 step 0.1 default 1.0; pass threshold row 0 top < 0.25 first at 2.1 (0.247; 2.0 → 0.251); toggle labels `Full grid` / `Causal`. 3.2 default head 4, pinned second lens head 9 always visible, `Merge heads` toggle; no colour-only head codes. 3.3 no bug toggles, no causal mask; lines 6–8 q/k/v, 9 scores, 10 mask, 11–12 softmax, 13 mixed, 14 return; Play only when motion allowed and cleaned up on unmount |
| 4 | 4.0 pinned exact-erf 8-point tables + probe; 4.1 two-mill watermill state; 4.2 `CANONICAL.tokens`, `CANONICAL.logits`, `TINY`, `BERT_BASE`, `fmt`; 4.3 `CANONICAL`, `TINY`, `fmt` | 4.0 clay table uses exact-erf values (`[-0.020, -0.100, -0.169, -0.084, 0.185, 0.841, 1.735, 2.588]`), NOT tanh-approx values; probe at −1.0: GELU −0.159, ReLU 0.000, SiLU −0.269. 4.1 is a **two-mill watermill** (not bookbinder's press, not letterpress), shortcut open default, gauge 1.0 / 0.0002; 12 sublayer passes. 4.2 logits only (no probs); tied `622,650` / `110,106,428`, untied `24,063,546` / `133,547,324`; Tiny `4,548 → 21,188`, `129,798 → 146,438`; no hotel imagery. 4.3 does NOT import `tinyRun.json`; station 4 default; runner-up `rug` 0.243 |
| 5 | 5.0 pinned 12-slot p/loss + priority; 5.1 pinned toy slices/sums; 5.2 local LR schedule math + paper constants; 5.3 `import tinyRun from "../../lab/tinyRun.json"` | 5.0 mask-rate slider 0–30 step 5 default 15; punched slots `[6, 2, 10, 3]`; means 0.813 / 0.654 / 0.786 / 0.753 by count; slot 6 lists canonical candidates. 5.1 input on / decoder off default; hook 1 sum `[1, 3, 3, 1]`, hook 4 `[0.5, 0.5, 0.5, 0.5]`; decoder slips qualitative only. 5.2 paper = Adam + L2 (lr 1e-4, warmup 10,000, linear decay, 1M steps, wd 0.01), build = decoupled AdamW; no gradient clipping claim; toy card `0.9495`. See 5.3 rules below |
| 6 | 6.0 pinned verdict probs, `BERT_BASE`, `fmt`; 6.1 pinned 14-slot weights/verdicts; 6.2 `TINY`, `BERT_BASE`, `BERT_LARGE`, `fmt` + local count formula; 6.3 all of the above + `fmt` | 6.0 class order always `[positive, negative]`; full trainable 109,483,778, frozen 1,538; Tiny 2-class head 130, base 3-class 2,307. 6.1 all B cards 5 words → always 14 slots; pinned illustrative `[CLS]` weights fixed across cards (labelled fixed); default slot 0 readout; verdicts 0.86/0.14, 0.11/0.89, 0.24/0.76. 6.2 presets Tiny/base/large, default Tiny; native sliders; `head_dim` decimal + `· not whole` when C % H ≠ 0; exact-base stamp only on exact match; 420.0 MiB uses 1,048,576. 6.3 is the only fold-out/container panel and has NO quiz; hotspots/reminders exact; default A |

**Lesson 5.3 lab-JSON rules:** `src/bert/lab/tinyRun.json` already exists
(written by the lab script and tested by `src/bert/lab/tinyRun.test.ts`) — do
not edit it. Import it as `../../lab/tinyRun.json` and read **every** visible
run number from it:
- `config` (`vocab_size`, `hidden_size`, `n_layers`, `n_heads`,
  `intermediate_size`, `max_position_embeddings`, `params: 129798`), `corpus`;
- `loss_steps`: `[step, loss][]`, 153 points, 0..1500;
- `checkpoints`: 6 entries with `step` 0, 150, 375, 750, 1125, 1500; `loss`
  (5.559114, 2.656734, 1.793045, 0.797025, 0.296172, 0.088986); `sample`;
  `fill: { masked, prediction, target }` (prediction `fence` at step 0, `mat`
  at every later checkpoint; target `mat`; masked `the cat sat on the [MASK]`);
- `final_loss` (0.088986); `fill_test: { masked, target, prediction,
  candidates, probs }` (candidates `mat, rug, floor, sofa, porch, moon`; probs
  sum to 1; `mat` 0.998207 top).
Format every loss label (chart, playhead, checkpoint strips, final loss) with
`loss.toFixed(3)`, every probability label with `.toFixed(3)`, and integers
with `fmt`. `fill_test.masked` is raw without `[CLS]`/`[SEP]` — display it as
given. Checkpoint `fill` is required. Extra fields may exist; don't depend on
fields not listed in `BRIEF.md` § "Lab JSON contract". Never fabricate a run
value or sample; if a required field is missing or differently named, report
it to the lead. Lab settings may appear only in the small provenance line
specified in the 5.3 blueprint (AdamW, peak 3e-3, 30-step warmup, cosine to
10% peak, wd 0.01, batch 16, 1500 steps, global-norm clip 1.0, MLM-only,
NSP zero gradient, ε 1e-5, tanh-approx GELU) and must never be presented as
the paper's recipe. Play/Pause animates only when `usePrefersReducedMotion()`
is false; under reduced motion hide/disable Play and keep scrubber and
checkpoint buttons working instantly. 4.3 must **not** import `tinyRun.json`.

## Craft rules

- **Copy is exact.** Use the blueprint's copy verbatim (paragraphs, labels,
  arrow notes, feedback strings, check prompts, nudges, reveals, captions,
  poster reminders). Add no extra explanatory paragraphs. If something can be
  a label on the drawing, make it a label, not prose. No emoji and no
  Unicode tick/cross glyphs in copy or UI (use drawn SVG ticks/stamps or
  words like `done`, `pass`, `caught`); the arithmetic `×` is fine only as
  arithmetic (`12 × 64`). Keep prose ≤ 110 words (the blueprint's Copy block
  already meets this). Handwriting only for short labels/notes ≤ 10 words.
- **Every chapter must look and feel like its own place:** own metaphor, own
  composition, own primary interaction as assigned in the BRIEF matrix. Never
  reuse a GPT-2 scene/prop (switchyard, beads, conveyor, card catalog, seat
  tickets, ruler bars + gamma/beta sliders, rolling receipt, library slips,
  folding screen, reading lamps, organ pipes/dimmers, bypass conveyor, voting
  booth, control-room dashboard, surprise-o-meter, returns conveyor, hiker,
  tape recorder, raffle drum, hold shelf, radio mixing-desk scale, GPT-2
  poster), a Llama 3 scene/prop (accordion strip, label maker, folded-paper
  sleeves, turntables/RoPE, climbing rope, cutting mat, shutter/louvre mask,
  radio patch bay, execution microscope, mixing console/sluice gate, hose
  plugboard, two filing cabinets, theatre cue strip, odometer, hydraulic
  valve wall, kiln, barograph/strip chart, funnel sampler, pallet rack,
  drafting table, lighthouse field guide), or a planned Mixtral prop (hotel
  switchboard, hotel rooms blueprint, elevator GQA, bench-load board,
  debugger breakpoints, barograph, coat-check ticket rack). **No hotel
  imagery anywhere** (4.2's two reception desks live in a reading-room lobby).
- **Two-mill watermill (4.1)** must not look like 2.1's bookbinder's press or
  4.3's letterpress; **4.2** uses canonical logits only, no softmax probs
  (4.3 owns the probs); **5.2** paper = Adam + L2, build = decoupled AdamW,
  and never claims gradient clipping; **6.3** is the only container panel /
  fold-out and the only chapter with no check (recap poster, no quiz).
- **Checks live in the page** as specified in each blueprint (tabs, bracket
  gaps, multi-select slots, drop target, tap grid/tiles, live slider goal,
  sequence rail, flap, chips, phase buttons, etc.). No repeated quiz-card
  chrome across chapters, no "guess first" card, no bordered quiz panel.
  Feedback is gentle: correct answers get the blueprint's mint drawn
  tick/stamp + one-sentence explanation in body font; misses get the exact
  blueprint nudge (short lines may use the hand face), no red X, no "Wrong",
  no stored failure. Keep all options editable/retryable after a nudge. Use
  **one** `aria-live="polite"` region per chapter for check feedback/status
  (6.3 uses its single live region for the active reminder only; no quiz) so
  nothing is double-announced. The 3.1 slider announces only the threshold
  crossing.
- **Interactivity and accessibility:** every control is a real `<button>`,
  `<input>`, `<select>` or keyboard-operable element (Enter/Space/arrows,
  Home/End where sensible); pointer drags, sliders and hover previews need
  tap/button fallbacks where specified; visible focus ring from the shared
  style. Check options, hotspots and primary tap targets get ≥ 44px touch
  targets; secondary controls (preset buttons, small `Clear`/`−`/`+`
  steppers) are never below 36px. Use `aria-pressed` / `aria-current` /
  `aria-expanded` / `aria-checked` / `aria-valuetext` / `aria-label` as
  appropriate. Never rely on colour alone — pair colour with text, shape,
  weight, pattern or a drawn mark (stamps, numbers, ticks, hatch lines,
  `hidden`/`punched` tags). Charts are SVG `role="img"` with meaningful
  `aria-label`s. Drawn ticks should be inline SVG, not glyph characters.
- **Python snippets must match the blueprint exactly** (tested code) or be
  semantically identical with identical printed output, including negative
  zero, spacing and 3dp/2dp formats. Show them in `CodeBlock` with the
  blueprint's filename label and exact output caption. The code text and its
  output are a single copy-paste unit. Do not add a causal mask line to any
  BERT snippet; padding mask is `scores + (1 - mask)[:, None, None, :] * -1e9`
  (additive, pre-softmax). BERT has biases everywhere, post-LN blocks, tied
  decoder; never describe it as pre-LN, bias-free or causal.
- **Motion:** entrances/staggers are subtle (≤ 400ms, stagger 60–120ms), no
  parallax, no scroll-jacking, no bouncing springs > 400ms, no ambient loops
  (no flame flicker, water flow, swinging slips, pulsing playheads). Put
  every CSS animation/transition-loop and keyframe inside `@media
  (prefers-reduced-motion: no-preference)` and define the complete static
  base pose outside the query. JS timers, auto-play (3.3 Play, 5.3 Play/Pause)
  and typewriter/count-up reveals must check `usePrefersReducedMotion()`
  (and reset/clean up timers on unmount). Every meaningful fact must be
  visible in the static pose; interactions still work instantly under
  reduced motion.
- **Determinism:** no `Math.random()` in rendering; seeded rough.js helpers
  get stable seed strings; every UI fixture is a pinned local array from the
  blueprint (not regenerated in the browser). Snippets use their stated
  seeds.
- **Code hygiene:** no new dependencies; React 19 + TS strict
  (`noUnusedLocals`, `noUnusedParameters`). No `any`; no unused imports or
  variables; no `console.log`; keys on every list; use `type` imports for
  type-only imports. Keep each chapter component reasonably sized
  (≈ 120–300 lines TSX; CSS in `lesson.css`; move local scene pieces and pure
  math into `parts.tsx` if a file grows past ~300 lines). No shared-file
  edits.

## Verification before you finish

1. Run `npx tsc --noEmit`. Fix every error in your files. Ignore only errors
   from files outside your lesson while others are mid-write, and re-run at
   the end until your files are clean.
2. Re-read `design/bert/lesson-N.md` beside your components and tick off:
   every copy string and label (verbatim), every control and default state,
   every check prompt/option/nudge/reveal, the snippet code + exact output,
   and all numbers against `BRIEF.md`/`data.ts` (Tiny 129,798; BERT-base
   110,106,428; BERT-large 336,226,108; canonical probs/logits/loss 0.813/
   ppl 2.25; 420.0 MiB at base).
3. Check responsive layouts at container widths **608, 480, 350 and 280**
   (resize DevTools or use the built page): no horizontal page overflow; only
   code slips scroll sideways; check/primary tap targets ≥ 44px and secondary
   controls ≥ 36px at 280px; nothing clipped or overlapping; handwriting notes
   remain ≤ 10 words.
4. Check reduced motion: emulate `prefers-reduced-motion: reduce` and confirm
   the static pose is complete, no timers/auto-play/count-up run, Play is
   hidden/disabled (3.3, 5.3), and every interaction still works instantly.
5. Walk the full keyboard path (Tab/Shift+Tab, Enter/Space, arrows, Home/End)
   and the touch/tap fallback for every pointer-only affordance (all sliders
   native, all checks buttons); confirm each chapter has exactly one polite
   live region and announcements are not duplicated.
6. Grep your files: no `any`, no `console.log`, no `TBD`/`TODO`, no "Wrong",
   no emoji, no tick/cross glyphs; every CSS selector/keyframe/custom
   property in `lesson.css` uses your `.bN-` prefix (`N` = your lesson); all
   animations are gated on `prefers-reduced-motion: no-preference`; no shared
   files were modified.
7. Lesson 5.3 only: verify `src/bert/lab/tinyRun.json` exists and matches the
   contract; confirm the chart, playhead, checkpoint strips, samples,
   predictions, final loss and `fill_test` bars all read from the JSON; loss
   and probability labels use `.toFixed(3)`. Confirm 4.3 does not import
   `tinyRun.json`.
8. Reply with: **files created**; a **1–2 line summary per chapter** (the
   interaction implemented + its check + key numbers); any **deviations**
   from the blueprint (with reasons); any **shared-file request** for the lead
   (registry, route, data.ts, content); **tsc status** (exact command +
   result); and a one-line confirmation of the width / reduced-motion /
   keyboard / tap checks you ran.
