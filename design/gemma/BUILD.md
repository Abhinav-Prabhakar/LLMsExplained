# Building the Gemma 2 course chapters — builder contract

Read your assigned blueprint in `design/gemma/lesson-N.md` and
`design/gemma/BRIEF.md` (copy rules, canon numbers, metadata, data/lab
contracts, tested snippet pack). Then build the four chapter components and
their CSS for your lesson. **Do not edit shared files** (`src/gemma/data.ts`,
`src/gemma/lab/*`, `src/gemma/registry.tsx`, `src/gemma/GemmaCourse.tsx`,
`src/gemma/course.css`, `src/content/*`, `src/lib/route.ts`, `src/gpt2/*`,
`src/home/*`, `App.tsx`) — the lead creates the data module, lab JSON, shell,
route and registry, and registers your components.

## Files you own

Lesson N lives in `src/gemma/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0NextToken.tsx | Ch1_1Catalog.tsx | Ch1_2Shapes.tsx | Ch1_3Blueprint.tsx |
| 2 | Ch2_0Embedding.tsx | Ch2_1RmsNorm.tsx | Ch2_2RoPE.tsx | Ch2_3Sandwich.tsx |
| 3 | Ch3_0Qkv.tsx | Ch3_1Windows.tsx | Ch3_2Softcap.tsx | Ch3_3InNumpy.tsx |
| 4 | Ch4_0GeGlu.tsx | Ch4_1Block.tsx | Ch4_2TiedHead.tsx | Ch4_3DryRun.tsx |
| 5 | Ch5_0Loss.tsx | Ch5_1Backprop.tsx | Ch5_2AdamW.tsx | Ch5_3Train.tsx |
| 6 | Ch6_0Sampling.tsx | Ch6_1KvCache.tsx | Ch6_2Scale.tsx | Ch6_3OnePage.tsx |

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
blueprint.

**CSS scoping:** prefix every class, keyframe and custom property with the
lesson prefix — `.gm1-…` for lesson 1, `.gm2-…` for lesson 2, … `.gm6-…` for
lesson 6 (keyframes `gm1-…`–`gm6-…`, custom properties `--gm1-…`–`--gm6-…`).
Never style bare elements (`button`, `figure`, `h2`) or shared classes
(`.chapter`, `.code-slip`, `.doodle-btn`, `.shape-tag`) from `lesson.css`; scope
everything under your prefixed classes. Give each chapter root
`container-type: inline-size` and use container queries
(`@container (max-width: …)`) for the 608 → 480 → 350 → 280 layouts so the
scene responds to the actual column width.

## Import paths (from `src/gemma/chapters/lessonN/Ch…tsx`)

| What | Import |
| --- | --- |
| Python code slip | `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";` |
| Inline UI bits | `import { Py, ShapeTag, MarginNote, HintMark } from "../../../gpt2/kit/ui";` |
| Shared numbers & helpers | `import { PROMPT, CANONICAL, TINY, GEMMA2_2B, GEMMA2_9B, GEMMA2_27B, KV, softmax, softmaxAt, fmt, geluTanh, softcap } from "../../data";` |
| Slider | `import { Slider } from "../../../components/Slider";` |
| Toggle | `import { Toggle } from "../../../components/Toggle";` |
| Doodle primitives | `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../../components/Doodle";` |
| Seeded rough helpers | `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";` |
| Reduced-motion hook | `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";` |
| Lab run JSON (5.3 only) | `import tinyRun from "../../lab/tinyRun.json";` |
| Lesson CSS | `import "./lesson.css";` |

Import only what you use — `noUnusedLocals` is on. `data.ts` is created by the
lead exactly as specified in `BRIEF.md` § "Shared data module contract"; do
not retype canonical numbers in components. If `data.ts` is missing while you
start, write your components against that contract and tell the lead.

## What the shell gives you

- **Content widths:** 280px at a 320px viewport, 350px at 390px, 480px at
  640px, 608px at ≥768px. Design at 608px, then simplify cleanly at 350px and
  280px (and sanity-check 480px). Only code slips (`.code-slip-body`,
  `.code-output`) may scroll horizontally; the page itself must never overflow
  sideways at any width.
- **Fonts:** body Atkinson Hyperlegible via `font-body` (default); handwriting
  Patrick Hand via `font-hand` / `"Patrick Hand", "Segoe Print", cursive`;
  titles Caveat via `font-title`. Handwriting only for short labels/notes
  (≤ 10 words), never sentences.
- **Tailwind v4 utilities** work in TSX (`className="space-y-6"` etc.).
  CSS custom properties: `--color-paper #fbf7ee`, `--color-paper-2 #f4eee0`,
  `--color-desk #ece3d0`, `--color-tab #f1e9d9`, `--color-ink #23201c`,
  `--color-pencil #6e675e`, `--color-pen-blue #2f5d8c`,
  `--color-marker-red #c8462f`, `--color-marker-ink #a43b27`,
  `--color-highlight #f6d64a`, `--color-mint #bfe3c6`.
- **Kit components (named exports):**
  - `CodeBlock` props: `code: string; label?: string; activeLine?: number | null;
    onLineClick?: (line: number) => void; highlightLines?: number[];
    output?: string; bare?: boolean; className?: string; style?`. In walker
    mode (3.3) pass `onLineClick` + `activeLine`; lines become keyboard buttons.
  - `ui`: `Py` (inline code), `ShapeTag` (shape chips, tone
    `plain | blue | red | mint`), `MarginNote` (hand-written note, tone
    `red | ink | pencil | blue`), `HintMark` (small "?" nudge — use sparingly).
  - `Slider` props: `id, label, min, max, step, value, onChange, minLabel,
    maxLabel, valueText` (native range input, arrows/Home/End work).
  - `Toggle` props: `id, label, checked, onChange, offText, onText`
    (light-switch `role="switch"`, both states written as text).
  - `Doodle`: `Sketch` (renders seeded rough paths), `Swoosh` (underline),
    `RoughFrame`, `RoughBox`. Use frames/boxes sparingly — no box-inside-box.
  - `lib/rough`: `roughLine`, `roughRect`, `roughEllipse`, `roughArrow` return
    seeded path specs (`{ d, stroke, strokeWidth, fill }`). Always pass a
    stable `seed` string per element so nothing jitters on redraw.
  - `usePrefersReducedMotion()` returns a boolean; use it for any JS timer,
    auto-play, spring or delayed reveal.
- **Shared CSS helpers** (global, already loaded by the shell): `.doodle-btn`
  (hand-drawn button), `.g-feedback`, `.g-feedback-good`, `.g-feedback-nudge`,
  `.g-karaoke`, `.margin-note-*`, `.py-inline`, `.shape-tag`,
  `.code-slip`/`.code-output`. Global `:focus-visible` gives a dashed pen-blue
  outline; don't remove it.

## Lesson wiring notes

| Lesson | Data / helpers to use | Watch-outs |
| --- | --- | --- |
| 1 | 1.0 `CANONICAL`, `softmaxAt` + local toy swap deltas; 1.1 `TINY.vocab` + local toy SentencePiece table/encoder + special IDs from BRIEF; 1.2 `TINY`; 1.3 `TINY`, `GEMMA2_2B`, `fmt` | 1.0's four tiles and deltas are in BRIEF § "1.0 toy word-swap"; label the board as a toy re-weight, not a real forward pass; check state = base + ` molten` → ` bowl` 0.783. 1.1's toy ids 0–24 are illustrative; real special IDs are `<pad>` 0, `<eos>` 1, `<bos>` 2, `<unk>` 3, `<start_of_turn>` 106, `<end_of_turn>` 107; real vocab 256,000 (never build UI around 256,128); check flaps 3 / 4 / 5 → 4. 1.2's shape trays end at `(B, T, 256)`; counter check = 256. 1.3's check impostor is `separate lm_head`; show tied total 139,840 and 2B 2,614,341,888 |
| 2 | 2.0 `TINY`, `fmt`; 2.1 `TINY.eps`; 2.2 `TINY.ropeTheta`, `TINY.headDim`; 2.3 `TINY` | 2.0 multiplies looked-up rows by `√64 = 8`; the output window uses raw `emb`; check panes use the local raw row `[0.5, -1.0, 0.25, 0.75]` → `[4.0, -8.0, 2.0, 6.0]` (the snippet's seeded row is different and not the check). 2.1 is unit-offset `(1 + w)`, w starts at 0, no mean subtraction; check strips `[3, 4]` / `[1, -1]` / `[2, 0]` → answer `[1, -1]`. 2.2 pair 1 (angle step 0.31623), q `[1, 0]`, k `[0.8, 0.6]`; check seat 9. 2.3 is an upright draw tower (not 4.1's lehr); check ghost slot between attention and the add |
| 3 | 3.0 `TINY`, `GEMMA2_2B`; 3.1 `TINY`; 3.2 `TINY`, `GEMMA2_2B`, `GEMMA2_27B`; 3.3 `TINY`, `usePrefersReducedMotion` | 3.0 multi-select check Q2 and Q3; 2B toggle shows q/o non-square (2304→2048→2304); bias tray stays empty. 3.1 grid is 12 × 12, rows/cols 0-based; layer 0 window 8, layer 1 global; check cell (10, 3). 3.2 check stops 10 / 30 / 50 / 100 → 10.00 / 29.92 / 48.20 / 76.16, answer 50; scales 0.25 (Tiny), 0.0625 (2B/9B), 1/12 ≈ 0.0833 (27B). 3.3 uses `CodeBlock` walker mode (`activeLine`, `onLineClick`) with Back/Step/Reset, head 0–3 and layer 0/1 selectors, and the `<select>` check for `s = 50 * np.tanh(s / 50)`; cap happens before the mask |
| 4 | 4.0 `TINY`, `geluTanh`; 4.1 `TINY`; 4.2 `TINY`, `GEMMA2_2B`, `fmt`, `softcap`; 4.3 `CANONICAL`, `TINY`, `fmt` | 4.0 is `gelu_tanh`, not SiLU; curve points A (−2, −0.045), B (−1, −0.159), C (1, 0.841), D (2, 1.955), answer B. 4.1's five switches include `final` as the only one outside a layer; Step/Reset steps both stations with literal equations. 4.2 check digit-pad `27.2` (30·tanh(1.5) = 27.154; raw-logit slider range −90…90); tied/untied toggle adds 16,384 (Tiny) / 589,824,000 (2B); final softcap 30. 4.3 does NOT import `tinyRun.json`; eight stations on the bench, check station 1 (`lookup ×8`), canonical logits are already post-softcap |
| 5 | 5.0 `CANONICAL`; 5.1 `CANONICAL`; 5.2 local constants (lab recipe; label on screen); 5.3 `import tinyRun from "../../lab/tinyRun.json"` | 5.0 hanging tags 0.223 / 1.609 / 2.996 → answer 1.609; canonical loss 0.823, ppl 2.28. 5.1 gradient `[-0.561, 0.266, 0.146, 0.080, 0.044, 0.024]`, slopes 0.420 at z=50 and 0.071 at z=100, back through final cap −0.555; check −0.561. 5.2's schedule (warmup 50, total 800, peak 3e-3, cosine to 10%) and AdamW step are the **lab's own recipe** — say so on screen; check is an interactive goal: lr 0.050 at wd 0.01 first lands w = 0.44975 below 0.45. See 5.3 rules below |
| 6 | 6.0 `CANONICAL`, `softmax`, `softmaxAt` + hardcoded uniform stream; 6.1 `KV`, `TINY`, `GEMMA2_2B`, `GEMMA2_9B`, `GEMMA2_27B`, `fmt`; 6.2 `TINY`, `GEMMA2_2B`, `GEMMA2_9B`, `GEMMA2_27B`, `KV`, `fmt`, `softcap`, `geluTanh`; 6.3 all of the above | 6.0 uses the hardcoded `default_rng(0)` uniform stream (first value 0.6370) so browser draws match the snippet; no `Math.random()`; ordered two-tap check ` bowl` then ` lens`; anchors at T=0.7/top-p 0.90 in BRIEF. 6.1's two flip-window steppers: local 208 MiB, global 416 MiB, total 624 MiB (vs 832 full); capped totals 2B 624, 9B 2,016, 27B 2,208 MiB. 6.2's plaque check is `9B`; show attention width ≠ hidden for all three real sizes, `query_pre_attn_scalar` 256/256/144, 27B hidden = 8 × d_model, and only the locked distillation/token facts (2B/9B distilled from 27B; 2T/8T/13T). 6.3 is the fold-out field guide: new cutaway glassworks art with word-labelled lens hotspots, no quiz |
| 1–6 | Every chapter | Import only the exports you use (`noUnusedLocals`). Use the tested snippet pack verbatim (filename, code, output, labels); `parts.tsx` may hold local pure helpers (toy swap deltas, toy tokenizer, uniform stream) |

**Lesson 5.3 lab-JSON rules:** `src/gemma/lab/tinyRun.json` is written by a
separate lab agent (`scripts/tiny_gemma_lab.py`). Build against the exact
schema in `BRIEF.md` § "Lab JSON contract": `config` (with `params: 139840`,
`hidden_size: 256`, `sliding_window: 8`, `rope_theta: 10000`, `eps: 1e-6`),
`corpus`, `prompt` (`"the glassblower shaped the"`), `loss_steps` (`[step, loss][]`,
≥ 40 points, steps ascending from 0), `checkpoints` (`{step, loss, sample}[]`,
≥ 5, first step 0, last = final, final sample contains
`"the glassblower shaped the lens"`), `final_loss` (equals last checkpoint
loss), `next_token` (`candidates` = the same six canonical strings, `logits`,
`probs`; probs sum to 1 within rounding, top candidate `" lens"`). When the
file exists, import it and verify every visible number is read from it. Use
`loss.toFixed(2)` for every UI loss label (chart ticks, playhead, checkpoint
panes, final loss) so formats agree; `step` comes from the JSON; show sample
strings from the JSON verbatim. The file currently has 73 loss points and 6
checkpoints, but never hardcode those counts or any run value. Extra fields may
exist; don't depend on them. Never fabricate a run value or a sample; if a
required field is missing or differently named, report it to the lead.
Play/auto-advance animates only when `usePrefersReducedMotion()` is false; the
check's toy batch slip is its own fixed slip, independent of the playhead and
the live batch toggle, using the 26-byte prompt from `PROMPT` (`x`/`y` shifted
targets, answer row `y`).

## Craft rules

- **Copy is exact.** Use the blueprint's copy verbatim (paragraphs, labels,
  arrow notes, feedback strings, check prompts, nudges, reveals, caption). Add
  no extra explanatory paragraphs. If something can be a label on the drawing,
  make it a label, not prose. No emoji and no tick/cross glyphs in copy (`✓`,
  `✗`): use drawn SVG ticks/stamps or words. Keep prose ≤ 110 words. Never
  render backtick glyphs in the UI. Candidate tokens keep their leading space
  (` lens`, ` bowl`, …); display them in quotes or with a visible space mark.
- **Every chapter must look and feel like its own glassworks place:** own
  metaphor, own composition, own primary interaction and check format as
  assigned in the BRIEF matrix. Never reuse a prior-course scene or prop —
  GPT-2 (switchyard, bead press, conveyor, card catalog, wobbly bars, receipt,
  library slips, folding screen, reading lamps, dimmers, bypass conveyor,
  voting booth, control-room, surprise-o-meter, returns conveyor, hiker, tape
  recorder, raffle drum, hold shelf, radio mixing-desk scale), Llama 3
  (accordion oracle, punch-card label maker, folded sleeves, workbench scale,
  ticket rack, compressor VU, turntables, climbing rope, cutting mat, slatted
  shutter, radio patch bay, microscope walker, three-channel console, hose
  plugboard, two cabinets, cue strip, odometer, hydraulic valves, kiln curve,
  barograph, funnel tubes, pallet rack, drafting table, lighthouse poster),
  BERT (two-arm lamp, composing stick, light table, parts tray, ink stamps,
  bookbinder press, three-bin sorter, blackout blinds, round-table seat picker,
  woven grid, 12-lens tray, split-flap, cutters and clay, watermill, reception
  desks, letterpress, ticket punch, cloakroom hooks, percolator chart, exercise
  book, two-chute bench, open book, type-case wall, mirrored door poster),
  Mixtral (telephone exchange, ticket roll, clothesline shapes, cloth bundles,
  stamp rack, practice amp, surveyor compass, paint tins, flour mill, auction
  board, honey jars, sorting bins, market baskets, canteen benches, switch
  house, back staircase, return ledger, tug-of-war, rain gauges, station board,
  cable spools, supermarket checkouts, tally sheet, signal-box poster), or the
  planned Qwen night market (lanterns, night stalls, awnings, carts, vendor
  ledgers, string lights, moonlit market street). And never repeat another
  Gemma chapter's chrome. No "guess first" QuizCard, no bordered quiz panel, no
  box-inside-box (at most one container panel per chapter, and only if the
  blueprint calls for it).
- **Checks live in the page** as specified (lens disc, drawer flap, thumb-wheel
  counter, impostor part tag, frosted pane, strip, rail seat, ghost collar
  slot, multi-select chips, grid cell, knob stop, `<select>` line, curve
  point, five light switches, digit pad, bench station, hanging tag, hinged
  tag, goal slider, batch-slip row, ordered prism beams, two flip windows,
  plaque). Feedback is gentle and in the hand face for short nudge lines; no
  red X, no "Wrong". Correct answers get the blueprint's mint drawn
  tick/stamp + body explanation; misses get the blueprint's exact nudge and
  keep all options live so retries are free. Use `aria-live="polite"` for one
  feedback/status region per scene or check (don't double-announce the same
  text from two live regions).
- **Interactivity and accessibility:** every control is a real `<button>`,
  `<input>`, `<select>` or keyboard-operable element (Enter/Space/arrows,
  Home/End where sensible); pointer drags (sashes, rails, sliders) need
  tap/button fallbacks; visible focus ring from the shared style; check
  options, hotspots and tap cells get ≥ 44px touch targets (never below 36px
  for secondary controls); use `aria-pressed` / `aria-current` /
  `aria-expanded` / `aria-checked` / `aria-valuetext` / `aria-label` as
  appropriate. Never rely on colour alone — pair colour with text, shape,
  weight or a drawn mark (e.g. "correct", "local", "masked", ring + label).
- **Python snippets must match the tested pack exactly** (code, filename,
  output, labels) or be semantically identical with identical printed output.
  Show them in `CodeBlock` with the filename label and `output` caption where
  specified. The code text and its output are a single copy-paste unit.
- **Motion:** entrances/staggers are fine, subtle (≤ 400ms, stagger
  60–120ms), no parallax, no scroll-jacking, no bouncing springs > 400ms, no
  ambient loops. Put every CSS animation/transition-loop and keyframe inside
  `@media (prefers-reduced-motion: no-preference)` and define the complete
  static base pose outside the query. JS timers, auto-play and typewriter-style
  reveals must check `usePrefersReducedMotion()` (and reset/clean up timers on
  unmount). Every meaningful fact must be visible in the static pose.
- **Determinism:** no `Math.random()` in rendering; seeded rough.js helpers get
  stable seed strings; sampling draws in 6.0 use the fixed uniform stream from
  the brief; the 2.0 toy rows use a seeded deterministic generator or fixed
  numbers from the blueprint.
- **Code hygiene:** no new dependencies; React 19 + TS strict
  (`noUnusedLocals`, `noUnusedParameters`). No `any`; no unused imports or
  variables; no `console.log`; keys on every list; use `type` imports for
  type-only imports. Keep each chapter component reasonably sized
  (≈ 120–300 lines TSX; CSS in `lesson.css`; move local scene pieces and pure
  math into `parts.tsx` if a file grows past ~300 lines).

## Verification before you finish

1. Run `npx tsc --noEmit`. Fix every error in your files. Ignore only errors
   from files outside your lesson while other agents are mid-write, and re-run
   at the end until your files are clean.
2. Re-read `design/gemma/lesson-N.md` beside your components and tick off:
   every copy string and label, every control and state, every check
   prompt/option/nudge/reveal, the snippet code + output, and all numbers
   against `BRIEF.md`/`data.ts` (Tiny 139,840; canonical probs/loss/ppl; loss
   0.823, ppl 2.28; 2B 2,614,341,888; 9B 9,241,705,984; 27B 27,227,128,320;
   KV 2B 104 KiB/token, 832 MiB full, 624 MiB capped; 9B 336 KiB/token/2,688
   MiB/2,016 MiB; 27B 368 KiB/token/2,944 MiB/2,208 MiB; softcaps 50 / 30).
3. Check responsive layouts at container widths **608, 480, 350 and 280**
   (resize DevTools or use the built page): no horizontal page overflow; only
   code slips scroll sideways; check/primary tap targets ≥ 44px and secondary
   controls ≥ 36px at 280px; nothing clipped or overlapping.
4. Check reduced motion: emulate `prefers-reduced-motion: reduce` and confirm
   the static pose is complete, no timers/auto-play run, and every interaction
   still works instantly.
5. Walk the full keyboard path (Tab/Shift+Tab, Enter/Space, arrows, Home/End,
   Escape where applicable) and the touch/tap fallback for every pointer-only
   affordance (sash slides, sliders, seat stepping, curve points, flip
   windows); confirm live-region announcements are not duplicated.
6. Grep your files: no `any`, no `console.log`, no `TBD`/`TODO`, no "Wrong",
   no emoji; every CSS selector/keyframe/custom property in `lesson.css` uses
   your `.gmN-` prefix; all animations are gated on
   `prefers-reduced-motion: no-preference`; no `Math.random()`.
7. Lesson 5.3 only: verify `src/gemma/lab/tinyRun.json` exists and matches the
   contract; confirm the chart, playhead, checkpoint panes, final loss and
   `next_token` all read from the JSON, and every loss label uses
   `.toFixed(2)`; confirm the toy batch-slip check is independent of the JSON
   and playhead. All other lessons must not import the lab JSON.
8. Reply with: **files created**; a **1–2 line summary per chapter** (the
   interaction implemented + its check); any **deviations** from the blueprint
   (with reasons); any **shared-file request** for the lead (registry, route,
   data.ts, content); **tsc status** (exact command + result); and a one-line
   confirmation of the width / reduced-motion / keyboard / tap checks you ran.
