# Building the Llama 3 course chapters — builder contract

Read your assigned blueprint in `design/llama3/lesson-N.md` and
`design/llama3/BRIEF.md` (copy rules, canon numbers, metadata, data/lab
contracts). Then build the four chapter components and their CSS for your
lesson. **Do not edit shared files** (`src/llama3/data.ts`, `src/llama3/lab/*`,
`src/llama3/registry.tsx`, `src/llama3/Llama3Course.tsx`,
`src/llama3/course.css`, `src/content/*`, `src/lib/route.ts`, `src/gpt2/*`,
`src/home/*`, `App.tsx`) — the lead creates the data module, lab JSON, shell,
route and registry, and registers your components.

## Files you own

Lesson N lives in `src/llama3/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0NextToken.tsx | Ch1_1Tokens.tsx | Ch1_2Shapes.tsx | Ch1_3Blueprint.tsx |
| 2 | Ch2_0Ticket.tsx | Ch2_1RmsNorm.tsx | Ch2_2Rope.tsx | Ch2_3Residual.tsx |
| 3 | Ch3_0Qkv.tsx | Ch3_1Mask.tsx | Ch3_2Gqa.tsx | Ch3_3InNumpy.tsx |
| 4 | Ch4_0SwiGlu.tsx | Ch4_1Block.tsx | Ch4_2Head.tsx | Ch4_3DryRun.tsx |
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
lesson prefix — `.ll1-…` for lesson 1, `.ll2-…` for lesson 2, … `.ll6-…` for
lesson 6 (keyframes `ll1-…`–`ll6-…`). Never style bare elements (`button`,
`figure`, `h2`) or shared classes (`.chapter`, `.code-slip`, `.doodle-btn`,
`.shape-tag`) from `lesson.css`; scope everything under your prefixed classes.
Give each chapter root `container-type: inline-size` and use container queries
(`@container (max-width: …)`) for the 608 → 480 → 350 → 280 layouts so the
scene responds to the actual column width.

## Import paths (from `src/llama3/chapters/lessonN/Ch…tsx`)

| What | Import |
| --- | --- |
| Python code slip | `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";` |
| Inline UI bits | `import { Py, ShapeTag, MarginNote, HintMark } from "../../../gpt2/kit/ui";` |
| Shared numbers | `import { PROMPT, CANONICAL, TINY, LLAMA3_8B, LLAMA3_70B, KV, softmaxAt, fmt } from "../../data";` |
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
| 1 | 1.0 `CANONICAL`; 1.1 `LLAMA3_8B.vocab`, `TINY.vocab` + local BPE trace/snippet data; 1.2 `TINY`; 1.3 `TINY`, `LLAMA3_8B`, `fmt` | 1.1 BPE toy corpus is the blueprint's own (stdlib `Counter`); special-token IDs come from BRIEF, not `data.ts`. 1.2's fold strip/panel layout must not borrow the GPT-2 conveyor. 1.3's counter in the snippet prints both Tiny and 8B totals |
| 2 | 2.0 `TINY`, `LLAMA3_8B`, `fmt`; 2.1 `TINY.eps`; 2.2 `TINY.ropeTheta`, `TINY.headDim`; 2.3 `TINY` | 2.1 canon row and γ: keep RMSNorm output mean 0.40 / RMS 1.00 at γ=1. 2.2 RoPE helper pairs `(2i, 2i+1)`; θ toggle 10,000 ↔ 500,000. 2.3 has no receipts or paper strips |
| 3 | 3.0 `TINY`; 3.1 `TINY.headDim`; 3.2 `TINY`, `LLAMA3_8B`; 3.3 `TINY`, `usePrefersReducedMotion` | 3.1 grid rows 0-based; hidden cell (2, 3). 3.2 B=2, T=5, `k_rep.shape === (2, 4, 5, 16)`. 3.3 uses `CodeBlock` walker mode (`activeLine`, `onLineClick`) — no bug toggles; the tensor pane shows shape + first values for the active stage and selected head |
| 4 | 4.0 `TINY`; 4.1 `TINY`; 4.2 `TINY`, `LLAMA3_8B`, `fmt`; 4.3 `CANONICAL`, `TINY`, `fmt` | 4.0/4.1/4.2/4.3 must look like four different places (mixing desk, hose plugboard, filing cabinets, theatre cue strip). 4.3 does NOT import `tinyRun.json`; it uses the canonical six odds |
| 5 | 5.0 `CANONICAL`; 5.1 `CANONICAL`; 5.2 `LLAMA3_8B` (cite peak 3e-4 in copy only if the blueprint does; keep LR constants local); 5.3 `import tinyRun from "../../lab/tinyRun.json"` | 5.1 gradient numbers `[-0.576, 0.257, 0.156, 0.086, 0.052, 0.026]`. 5.2 must not invent a warmup step count for 8B. See 5.3 rules below |
| 6 | 6.0 `CANONICAL`, `softmaxAt`; 6.1 `KV`, `TINY`, `LLAMA3_8B`, `fmt`; 6.2 `TINY`, `LLAMA3_8B`, `LLAMA3_70B`, `KV`, `fmt`; 6.3 all of the above | 6.0 uses the hardcoded `default_rng(0)` uniform stream from BRIEF (first value 0.6370) so browser draws match the snippet; no `Math.random()`. 6.2 `count_params` must reproduce 8B 8,030,261,248, 70B 70,553,706,496, Tiny 125,248, and the 6.2 check totals. 6.3 is the fold-out poster: new harbor-lighthouse art, no quiz |

**Lesson 5.3 lab-JSON rules:** `src/llama3/lab/tinyRun.json` is written by a
separate lab agent (`scripts/tiny_llama_lab.py`). Build against the exact
schema in `BRIEF.md` § "Lab JSON contract": `config` (with `params: 125248`),
`corpus`, `prompt` (`"the harbor at dawn was"`), `loss_steps` (`[step, loss][]`,
≥ 40 points), `checkpoints` (`{step, loss, sample}[]`, ≥ 5, first step 0, final
sample contains `"the harbor at dawn was quiet"`), `final_loss`, `next_token`
(`candidates`, `logits`, `probs`; probs sum to 1 within rounding). When the file
exists, import it and verify every visible number is read from it. Use
`loss.toFixed(2)` for every UI loss label (playhead, checkpoints, final loss) so
formats agree. Extra fields may exist; don't depend on them. Never fabricate a
run value or a sample; if a required field is missing or differently named,
report it to the lead.
Play/auto-advance animates only when `usePrefersReducedMotion()` is false; the
check's toy batch strip is its own fixed slip, independent of the playhead and
the live batch toggle.

## Craft rules

- **Copy is exact.** Use the blueprint's copy verbatim (paragraphs, labels,
  arrow notes, feedback strings, check prompts, nudges, reveals, caption).
  Add no extra explanatory paragraphs. If something can be a label on the
  drawing, make it a label, not prose. No emoji and no tick/cross glyphs in
  copy (`✓`, `✗`): use drawn SVG ticks/stamps or words. Keep prose ≤ 110
  words.
- **Every chapter must look and feel like its own place:** own metaphor, own
  composition, own primary interaction as assigned in the BRIEF matrix. Never
  reuse a GPT-2 scene/prop (switchyard, beads, conveyor, card catalog, ruler
  bars, receipt, library slips, folding screen, reading lamps, dimmers,
  bypass conveyor, voting booth, control-room dashboard, surprise-o-meter,
  returns conveyor, hiker, tape recorder, raffle drum, hold shelf, radio
  mixing-desk scale), and never repeat another chapter's chrome. No "guess
  first" QuizCard, no bordered quiz panel, no box-inside-box (at most one
  container panel per chapter, and only if the blueprint calls for it).
- **Checks live in the page** as specified (margin prompt, flap, inline pick,
  tap cells/chips/tiles, etc.). Feedback is gentle and in the hand face for
  short nudge lines; no red X, no "Wrong". Correct answers get the blueprint's
  mint drawn tick/stamp + body explanation; misses get the blueprint's exact
  nudge and keep all options live so retries are free. Use
  `aria-live="polite"` for one feedback/status region (don't double-announce
  the same text from two live regions).
- **Interactivity and accessibility:** every control is a real `<button>`,
  `<input>`, `<select>` or keyboard-operable element (Enter/Space/arrows,
  Home/End where sensible); pointer drags and hover previews need tap/button
  fallbacks; visible focus ring from the shared style; check options,
  hotspots and tap cells get ≥ 44px touch targets (never below 36px for
  secondary controls); use `aria-pressed` / `aria-current` / `aria-expanded`
  / `aria-checked` / `aria-valuetext` / `aria-label` as appropriate. Never
  rely on colour alone — pair colour with text, shape, weight or a drawn mark
  (e.g. "correct", "cut", "future", ring + label).
- **Python snippets must match the blueprint exactly** (tested code) or be
  semantically identical with identical printed output. Show them in
  `CodeBlock` with the blueprint's filename label and `output` caption where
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
  the brief.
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
2. Re-read `design/llama3/lesson-N.md` beside your components and tick off:
   every copy string and label, every control and state, every check
   prompt/option/nudge/reveal, the snippet code + output, and all numbers
   against `BRIEF.md`/`data.ts` (Tiny 125,248; 8B 8,030,261,248; canonical
   probs/loss/ppl; KV 128 KiB/token, 1 GiB at 8,192).
3. Check responsive layouts at container widths **608, 480, 350 and 280**
   (resize DevTools or use the built page): no horizontal page overflow; only
   code slips scroll sideways; check/primary tap targets ≥ 44px and secondary
   controls ≥ 36px at 280px; nothing clipped or overlapping.
4. Check reduced motion: emulate `prefers-reduced-motion: reduce` and confirm
   the static pose is complete, no timers/auto-play run, and every interaction
   still works instantly.
5. Walk the full keyboard path (Tab/Shift+Tab, Enter/Space, arrows, Escape
   where applicable) and the touch/tap fallback for every pointer-only
   affordance; confirm live-region announcements are not duplicated.
6. Grep your files: no `any`, no `console.log`, no `TBD`/`TODO`, no "Wrong",
   no emoji; every CSS selector/keyframe in `lesson.css` uses your `.llN-`
   prefix; all animations are gated on `prefers-reduced-motion: no-preference`.
7. Lesson 5.3 only: verify `src/llama3/lab/tinyRun.json` exists and matches the
   contract; confirm the chart, playhead, checkpoint strips, final loss, and
   `next_token` all read from the JSON, and loss labels use `.toFixed(2)`.
8. Reply with: **files created**; a **1–2 line summary per chapter** (the
   interaction implemented + its check); any **deviations** from the blueprint
   (with reasons); any **shared-file request** for the lead (registry, route,
   data.ts, content); **tsc status** (exact command + result); and a one-line
   confirmation of the width / reduced-motion / keyboard / tap checks you ran.
