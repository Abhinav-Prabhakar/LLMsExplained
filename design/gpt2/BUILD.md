# Building the GPT-2 course chapters — builder contract

Read your assigned blueprint in `design/gpt2/lesson-N.md` and `design/gpt2/BRIEF.md`
(copy rules + shared numbers). Then build the four chapter components and their
CSS. Do not edit shared files (App.tsx, Gpt2Course.tsx, registry.tsx, kit/*,
content/*, route.ts, home/*) — the lead registers your components.

## Files you own

Lesson N lives in `src/gpt2/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0NextToken.tsx | Ch1_1Bpe.tsx | Ch1_2Tensors.tsx | Ch1_3Blueprint.tsx |
| 2 | Ch2_0Lookup.tsx | Ch2_1Position.tsx | Ch2_2Norm.tsx | Ch2_3Residual.tsx |
| 3 | Ch3_0Qkv.tsx | Ch3_1Mask.tsx | Ch3_2Heads.tsx | Ch3_3InNumpy.tsx |
| 4 | Ch4_0Gelu.tsx | Ch4_1Block.tsx | Ch4_2TieHead.tsx | Ch4_3DryRun.tsx |
| 5 | Ch5_0Loss.tsx | Ch5_1Backprop.tsx | Ch5_2AdamW.tsx | Ch5_3Train.tsx |
| 6 | Ch6_0Sampling.tsx | Ch6_1KvCache.tsx | Ch6_2Scale.tsx | Ch6_3OnePage.tsx |

Plus `src/gpt2/chapters/lessonN/lesson.css`. Each chapter file default-exports
its React component and imports `./lesson.css` (duplicate imports are fine;
Vite dedupes). Scope every CSS class with a lesson prefix (`.l1-…`, `.l2-…`,
etc.) so lessons never collide. A component renders the inside of `<main
class="chapter">` only: do NOT render an `<h1>` or repeat the intro line (the
shell already shows the chapter title + intro). Start directly with your
interactive scene and copy from the blueprint.

## What the shell gives you

- Content width: 280px at 320 viewport, 350px at 390px, 480px at 640px, 608px
  at ≥768px. Design for 608px, simplify gracefully at 350/280 (stack columns,
  allow horizontal scroll only for code, never overflow the page). Touch
  targets ≥ 36–40px where practical.
- Fonts: body Atkinson Hyperlegible via `font-body` (default), handwriting
  Patrick Hand via `font-hand` (classes) or `"Patrick Hand", cursive` in CSS,
  titles Caveat via `font-title`.
- Tailwind v4 utilities work in TSX (e.g. `className="space-y-6"`), and CSS
  custom properties exist: `--color-paper #fbf7ee`, `--color-paper-2 #f4eee0`,
  `--color-desk #ece3d0`, `--color-tab #f1e9d9`, `--color-ink #23201c`,
  `--color-pencil #6e675e`, `--color-pen-blue #2f5d8c`,
  `--color-marker-red #c8462f`, `--color-marker-ink #a43b27`,
  `--color-highlight #f6d64a`, `--color-mint #bfe3c6`.
- Existing shared components (use freely):
  - `import { CANONICAL, PROMPT, TINY, GPT2_SMALL, softmaxAt } from "../../data";`
    — shared canonical numbers (see below).
  - `import { CodeBlock } from "../../kit/CodeBlock";` — taped-in Python code
    slip. Props: `code: string; label?: string; activeLine?: number | null;
    onLineClick?: (line: number) => void; highlightLines?: number[];
    output?: string; bare?: boolean; className?: string; style?`. In walker mode
    pass `onLineClick` + `activeLine`; lines become keyboard buttons.
  - `import { Py, ShapeTag, MarginNote, HintMark } from "../../kit/ui";`
    (`Py` inline code, `ShapeTag` tensor shapes with tone
    plain|blue|red|mint, `MarginNote` hand-written note with tone
    red|ink|pencil|blue, `HintMark` small "?" nudge).
  - `import { Slider } from "../../components/Slider";` — labelled range input.
  - `import { Toggle } from "../../components/Toggle";` — light-switch toggle.
    Both are named exports.
  - `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../components/Doodle";`
    Use RoughFrame/RoughBox sparingly — the design brief says avoid box-inside-box
    repetition. Open paper, hand-drawn arrows, underlines and marginalia first.
  - `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../lib/rough";`
    seeded rough.js helpers if you want sketched shapes; keep seed strings stable.
  - `import { usePrefersReducedMotion } from "../../home/useReducedMotion";`
    for JS-driven auto loops (never auto-play under reduced motion).
- Shared CSS helpers: `.doodle-btn` (hand-drawn button), `.g-feedback`,
  `.g-feedback-good`, `.g-feedback-nudge`, `.g-karaoke`, `.margin-note-*`
  (also via `MarginNote`). Global focus-visible is a dashed blue outline.

## Craft rules (from the brief + user audit)

- Minimal prose: use the blueprint's exact copy; no extra explanatory
  paragraphs. If something can be a label on a drawing, make it a label.
- Every chapter must feel visually distinct: own metaphor, own composition,
  own primary interaction as assigned. Never reuse the old "guess first"
  bordered QuizCard or wrap the whole chapter in one box inside another box.
- Checks are part of the page (margin prompt, flap, inline pick, click cell,
  drag order, etc.), not a cloned quiz card. Feedback is gentle and in
  handwriting; no red X, no "Wrong". Use `aria-live="polite"` for dynamic
  feedback where appropriate.
- Interactivity: every control must be a real `<button>`, `<input>`,
  `<select>`, or keyboard-operable element (Enter/Space/arrows). Pointer drag
  interactions need tap/button fallbacks. Use `aria-pressed` / `aria-current`
  / labels. Never rely on colour alone — pair with text/icon/weight.
- Python snippets must match the blueprint (tested code) exactly or be
  semantically identical; show them in `CodeBlock`; keep the output caption
  where the blueprint asks.
- Motion: entrances/staggers are fine, subtle (≤400ms), no parallax, no
  scroll-jacking. All CSS animations/loops go inside
  `@media (prefers-reduced-motion: no-preference)` with the static base pose
  defined outside the query. Anything meaningful must be visible/usable under
  reduced motion. JS timers/auto-play must check `usePrefersReducedMotion`.
- Don't add dependencies. React 19 + TS strict (`noUnusedLocals` on). No
  `any` if avoidable, no unused imports, no console errors. Use keys on lists.
- Lesson 5.3: import the real run JSON: `import tinyRun from "../../lab/tinyRun.json";`
  (file provided by the lab subagent; if it is not there yet when you start,
  build against the schema in BRIEF.md and wire the import when it appears;
  check the file's actual fields before finishing). Do not invent new data that
  contradicts it. If a field differs, adapt.
- Lesson 4.3 may import `tinyRun` similarly for its "run" final logits if the
  file exists; otherwise use the canonical distribution from the brief.

## Verification before you finish

- Run `npx tsc --noEmit` and fix every error in YOUR files (ignore only errors
  from files outside your lesson while other agents are mid-write; re-run at
  the end).
- Re-read the blueprint and tick off every visual, interaction state, copy
  string, check, and keyboard/tap fallback.
- Keep each chapter component reasonably sized (≈120–260 lines TSX, CSS in
  `lesson.css`; extra local helper components inside the same file or a
  `lessonN/parts.tsx` are fine but no extra shared files).
- Reply with: files created, a 1–2 line summary per chapter of the
  interaction implemented, any deviations from the blueprint, and tsc status.
