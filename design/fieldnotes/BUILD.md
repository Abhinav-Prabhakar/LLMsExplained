# Building Field Notes Books 02–07 — builder contract

Read your assigned blueprint in `design/fieldnotes/book-N.md` and
`design/fieldnotes/BRIEF.md` (voice, series, book outline). Then build the
eight chapter components and their CSS. Do not edit shared files (App.tsx,
FieldBook.tsx, registry, content/*, lib/route.ts, home/*, Book 01 chapters) —
the lead registers your components. Do NOT build Book 01.

## Files you own

Books live in `src/books/<id>/`:

| Book | id | dir | chapter files | CSS prefix |
| --- | --- | --- | --- | --- |
| 02 | `embeddings` | `src/books/embeddings/` | `Ch0.tsx` … `Ch7.tsx` | `.b2-` |
| 03 | `block` | `src/books/block/` | `Ch0.tsx` … `Ch7.tsx` | `.b3-` |
| 04 | `training` | `src/books/training/` | `Ch0.tsx` … `Ch7.tsx` | `.b4-` |
| 05 | `sampling` | `src/books/sampling/` | `Ch0.tsx` … `Ch7.tsx` | `.b5-` |
| 06 | `alignment` | `src/books/alignment/` | `Ch0.tsx` … `Ch7.tsx` | `.b6-` |
| 07 | `capstone` | `src/books/capstone/` | `Ch0.tsx` … `Ch7.tsx` | `.b7-` |

Plus `src/books/<id>/book.css`. Each `Ch*.tsx` default-exports its React
component and imports `./book.css` (duplicate imports are fine; Vite dedupes).
Optional local helper files inside the same book directory are fine (e.g.
`parts.tsx`, `data.ts`). Scope every CSS class with the book prefix so books
never collide. A component renders the inside of `<main class="chapter">`
only: do NOT render an `<h1>` or repeat the intro line (the shell already shows
the chapter title + intro). Start directly with your scene and copy from the
blueprint. The shell owns all navigation, footer, breadcrumb and focus.

## What the shell gives you

- Content width: 280px at 320 viewport, 350px at 390px, 480px at 640px, 608px
  at ≥768px. Design for 608px, simplify gracefully at 350/280 (stack columns,
  allow horizontal scroll only for code/math slips, never overflow the page).
  Touch targets ≥ 36–44px where practical.
- Fonts: body Atkinson Hyperlegible via `font-body` (default), handwriting
  Patrick Hand via `font-hand` (or `"Patrick Hand", cursive` in CSS), titles
  Caveat via `font-title`.
- Tailwind v4 utilities work in TSX; CSS custom properties exist:
  `--color-paper #fbf7ee`, `--color-paper-2 #f4eee0`, `--color-desk #ece3d0`,
  `--color-tab #f1e9d9`, `--color-ink #23201c`, `--color-pencil #6e675e`,
  `--color-pen-blue #2f5d8c`, `--color-marker-red #c8462f`,
  `--color-marker-ink #a43b27`, `--color-highlight #f6d64a`,
  `--color-mint #bfe3c6`. CSS variables: `--font-hand`, `--font-title`,
  `--font-body`.
- Shared components (use freely):
  - `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../components/Doodle";`
    — use RoughFrame/RoughBox sparingly (no box-inside-box repetition; open
    paper, hand-drawn arrows, underlines, margin notes first).
  - `import { Slider } from "../../components/Slider";` — labelled range input
    (named export).
  - `import { Toggle } from "../../components/Toggle";` — light-switch toggle
    (named export).
  - `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../lib/rough";`
    — seeded rough.js helpers if you want sketched shapes; keep seeds stable.
  - `import { usePrefersReducedMotion } from "../../home/useReducedMotion";`
    — for JS-driven loops/timers (never auto-play under reduced motion).
  - Check `src/chapters/*.tsx` for Field Notes range/quality reference, but do
    NOT copy the old QuizCard look or Book 01's compositions.
- Shared CSS helpers: `.doodle-btn` (hand-drawn button), global
  `:focus-visible` dashed blue outline. Book CSS should define the book's own
  scene classes only.

## Craft rules

- Minimal prose: use the blueprint's exact copy; no extra explanatory
  paragraphs. If something can be a label on a drawing, make it a label.
  Check body paragraphs are rendered in body font, hand-drawn labels only for
  short labels/notes (≤10 words), never long sentences in hand font.
- Every chapter must feel visually distinct within its book and across the
  series: own metaphor, own composition, own primary interaction as assigned,
  own check format. Never reuse the old bordered QuizCard, sticky-note hook,
  Book 01's spotlight slider / paint mixing / head switcher / pipeline drag,
  or the GPT-2 course's railway/BPE bead press/luggage conveyor/code slips.
- Checks are part of the page (margin prompt, flap, inline pick, click cell,
  drag order, etc.), not a cloned quiz box. Feedback is gentle and in
  handwriting; no red X, no "Wrong". Use `aria-live="polite"` for dynamic
  feedback where appropriate.
- Interactivity: every control must be a real `<button>`, `<input>`, `<select>`,
  or keyboard-operable element (Enter/Space/arrows). Pointer drag interactions
  need tap/button/keyboard fallbacks. Use `aria-pressed` / `aria-current` /
  labels. Never rely on colour alone — pair with text/icon/weight.
- Motion: entrances/staggers subtle (≤400ms), no parallax, no scroll-jacking.
  All CSS animations/loops go inside
  `@media (prefers-reduced-motion: no-preference)` with the static base pose
  defined outside the query. Anything meaningful must be visible/usable under
  reduced motion. JS timers/auto-play must check `usePrefersReducedMotion`.
- Don't add dependencies. React 19 + TS strict (`noUnusedLocals` on). No
  unused imports, no console errors. Use keys on lists. Keep components
  sensibly sized (roughly 100–260 lines TSX per chapter; CSS in `book.css`).
- Blueprints are the source of truth for copy and numbers. If a blueprint has
  a real conflict or missing detail, make the smallest sensible choice and
  note the deviation in your final report. Do not rewrite the book's world.

## Verification before you finish

- Run `npx tsc --noEmit` and fix every error in YOUR files (ignore only errors
  from files outside your book while other agents are mid-write; re-run at
  the end).
- Re-read your blueprint and tick off every visual, interaction state, copy
  string, check, and keyboard/tap/reduced-motion fallback.
- Do not run the dev server. Reply with: files created, a 1–2 line summary
  per chapter of interaction implemented, any blueprint deviations, tsc status.
