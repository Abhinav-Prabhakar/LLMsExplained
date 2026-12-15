# Building the Mixtral course chapters — builder contract

Read your assigned blueprint in `design/mixtral/lesson-N.md` and
`design/mixtral/BRIEF.md` (copy rules, canon numbers, metadata, snippet pack,
anti-repetition matrix). Then build the four chapter components and the lesson
CSS. Do not edit shared files (`App.tsx`, `MixtralCourse.tsx`, `registry.tsx`,
`kit/*`, `content/*`, `route.ts`, `home/*`, `src/mixtral/data.ts`,
`src/mixtral/lab/*`) — the lead registers your components and routes. The data
file is supplied by the lead; the lab JSON is already present at
`src/mixtral/lab/tinyRun.json` and matches the BRIEF contract. If `data.ts` is
not there when you start, build against its contract in BRIEF.md and wire the
import when it appears (check actual fields before finishing).

## Files you own

Lesson N lives in `src/mixtral/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0Switchboard.tsx | Ch1_1Tokens.tsx | Ch1_2Shapes.tsx | Ch1_3Blueprint.tsx |
| 2 | Ch2_0Tickets.tsx | Ch2_1RmsNorm.tsx | Ch2_2RoPE.tsx | Ch2_3Gqa.tsx |
| 3 | Ch3_0Expert.tsx | Ch3_1Router.tsx | Ch3_2Blend.tsx | Ch3_3InNumpy.tsx |
| 4 | Ch4_0Dispatch.tsx | Ch4_1Balance.tsx | Ch4_2Stack.tsx | Ch4_3DryRun.tsx |
| 5 | Ch5_0Credit.tsx | Ch5_1GateGrad.tsx | Ch5_2Training.tsx | Ch5_3Train.tsx |
| 6 | Ch6_0KvCache.tsx | Ch6_1Batching.tsx | Ch6_2Scale.tsx | Ch6_3OnePage.tsx |

Plus `src/mixtral/chapters/lessonN/lesson.css`. Optionally a
`src/mixtral/chapters/lessonN/parts.tsx` for local helpers inside that same
lesson folder only — no other files. Each chapter file default-exports its
React component and imports `./lesson.css` (duplicate imports are fine; Vite
dedupes). **Scope every CSS class and `@keyframes` name with a lesson prefix:
`.mx1-…` for lesson 1, `.mx2-…`, … `.mx6-…`** so lessons never collide and no
global selectors leak. A component renders the inside of `<main
class="chapter">` only: do NOT render an `<h1>` or repeat the chapter intro line
(the shell already shows title + intro from the metadata). Start directly with
your interactive scene and copy from the blueprint.

## What the shell gives you

- Content width: **280px** at 320 viewport, **350px** at 390px, **480px** at
  640px, **608px** at ≥768px. Design for 608px, simplify gracefully at 350/280
  (stack columns, reflow/wrap diagrams, wrap chip rows). Never overflow the page
  horizontally; only Python code blocks may scroll (`overflow-x:auto`). Touch
  targets ≥ 36px (aim 40–44px where practical), spaced ≥ 8px; enlarge slider
  thumbs via CSS. Interactive SVG pins need real `<button>` equivalents or
  overlays with labels.
- Fonts: body Atkinson Hyperlegible via `font-body` (default), handwriting
  Patrick Hand via `font-hand` / `"Patrick Hand", cursive` for short labels only
  (≤ ~10 words), titles Caveat via `font-title`. No emoji.
- Tailwind v4 utilities work in TSX; CSS custom properties exist:
  `--color-paper #fbf7ee`, `--color-paper-2 #f4eee0`, `--color-desk #ece3d0`,
  `--color-tab #f1e9d9`, `--color-ink #23201c`, `--color-pencil #6e675e`,
  `--color-pen-blue #2f5d8c`, `--color-marker-red #c8462f`,
  `--color-marker-ink #a43b27`, `--color-highlight #f6d64a`,
  `--color-mint #bfe3c6`.
- Existing shared components (use freely; exact import paths from
  `src/mixtral/chapters/lessonN/*.tsx`):
  - `import { PROMPT, CANONICAL, ROUTER, TINY, MIXTRAL_8X7B, softmax, softmaxAt } from "../../data";`
    — shared canonical numbers/exports (see BRIEF.md “data.ts export contract”;
    import instead of retyping canonical values).
  - `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";` — taped-in Python
    code slip. Props: `code: string; label?: string; activeLine?: number | null;
    onLineClick?: (line: number) => void; highlightLines?: number[];
    output?: string; bare?: boolean; className?: string; style?`. 3.3 uses
    `activeLine`/`highlightLines` driven by its Step controls; keep code verbatim
    from the BRIEF snippet pack.
  - `import { Py, ShapeTag, MarginNote, HintMark } from "../../../gpt2/kit/ui";`
    (`Py` inline code, `ShapeTag` tensor shapes with tone
    plain|blue|red|mint, `MarginNote` hand-written note with tone
    red|ink|pencil|blue, `HintMark` small "?" nudge).
  - `import { Slider } from "../../../components/Slider";` — labelled range
    input. Named export.
  - `import { Toggle } from "../../../components/Toggle";` — light-switch toggle.
    Named export.
  - `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../../components/Doodle";`
    — use RoughFrame/RoughBox sparingly; the brief says no box-inside-box
    repetition. Open paper, hand-drawn arrows, underlines and marginalia first.
  - `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";`
    — seeded rough.js helpers; keep seed strings stable.
  - `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";`
    — for JS-driven loops/autoplay (never auto-play under reduced motion; 5.3
    Play must gate on this hook).
  - `import tinyRun from "../../lab/tinyRun.json";` — **lesson 5.3 only** (see
    “lab JSON” below). 4.3 uses `CANONICAL`/`ROUTER` and fixed route data, not
    the lab file.
- Shared CSS helpers: `.doodle-btn` (hand-drawn button), `.g-feedback`,
  `.g-feedback-good`, `.g-feedback-nudge`, `.g-karaoke`, `.margin-note-*` (also
  via `MarginNote`). Global focus-visible is a dashed blue outline; never remove
  it. Use `aria-live="polite"` for dynamic feedback/readouts.
- Reference only (do not edit): `src/gpt2/data.ts`, `src/gpt2/kit/*`,
  `src/components/*`, `src/lib/rough.ts`, `src/home/useReducedMotion.ts`.

## Lab JSON (5.3) and shared data notes

- `src/mixtral/lab/tinyRun.json` schema is frozen in BRIEF.md. 5.3 imports it
  with `import tinyRun from "../../lab/tinyRun.json";`. Do not invent numbers:
  display values from the file (`config`, `corpus`, `prompt`, `loss_steps`,
  `checkpoints`, `final_loss`, `expert_load`, `next_token`). `expert_load` sum
  is `tokens_in_that_batch × 2 layers × 2 experts` at runtime — compute shares
  from the actual sum, never hardcode 32/64; accept ties honestly. The final
  sample must contain `"the train pulled into the station"`; top next-token
  candidate is `" station"`. The current file has 6 checkpoints, 73 loss points,
  `final_loss` 0.076482, and final `expert_load` summing to 4,096 (busiest
  expert 3) — sanity checks only, never hardcoded. If the file is regenerated
  with extra/differing fields, adapt the display from the actual file and
  report the difference. 5.3's check feedback strings are exact templates with
  runtime `{fields}` defined in BRIEF.md.
- 4.3's route table and gate values are fixed in BRIEF.md (canonical; exactly
  one token keeps the same expert pair on both floors). 4.1, 5.2, 6.1, 6.2 use
  the exact state tables / seeded top-2 pairs / arithmetic in BRIEF.md; embed
  them as typed constants or pure TS functions — no new RNG/library.
- `src/mixtral/data.ts` exports exactly `PROMPT`, `CANONICAL`, `ROUTER`, `TINY`,
  `MIXTRAL_8X7B`, `softmax`, `softmaxAt` per BRIEF.md. No chapter retypes
  canonical logits/probs/gates; import them.

## Craft rules (from the brief + user requirements)

- Minimal prose: use the blueprint's exact copy; no extra explanatory
  paragraphs. If something can be a label on a drawing, make it a label.
- Every chapter must feel visually distinct: own metaphor, own composition, own
  primary interaction per the anti-repetition matrix. Never reuse GPT-2/Llama
  3/BERT props listed in BRIEF.md, never clone the old bordered QuizCard, never
  wrap the chapter in one bordered panel inside another. At most one container
  panel per chapter and only when it earns its place.
- Checks are part of the page (margin prompt, flap, inline pick, on-diagram tap,
  strip order, claim pick). Feedback is gentle, specific, in handwriting where
  short; **no red X, never write "Wrong"**. Use exact nudge/reveal strings from
  the blueprint/BRIEF.md; announce dynamic feedback with `aria-live="polite"`.
- Interactivity: every control is a real `<button>`, `<input>`, `<select>`, or
  keyboard-operable element (Enter/Space/arrows). Pointer drag interactions
  need button/tap fallbacks (sliders are native ranges; add −/+ step buttons
  where the blueprint asks: 2.2, 5.1, 6.1, 6.2). Use `aria-pressed` /
  `aria-current` / visible labels;
  never rely on colour alone — pair with text, number, icon, or weight.
- Python snippets: show the tested snippet from BRIEF.md verbatim (or
  semantically identical) in `CodeBlock`; include the tested output caption
  where the blueprint asks; keep the blueprint's in-code labels visible. No
  changes to snippet numbers/outputs.
- Motion: entrances/staggers subtle (≤ 400ms), no parallax, no scroll-jacking.
  **All CSS animations/transitions go inside `@media (prefers-reduced-motion:
  no-preference)`** with the static base pose defined outside; never animate only
  under reduce. JS timers/auto-play (5.3 Play, 5.2 "Run 10 steps") must check
  `usePrefersReducedMotion()` and never auto-play/auto-repeat under reduced
  motion; manual step controls (3.3 Step/Back, 4.3 Step, 5.2 stage buttons,
  5.3 scrub/Step) and scrub must always work. Reduced-motion static pose per
  chapter is specified in BRIEF seeds and must lose no information.
- No dependencies beyond React 19 + existing project. TypeScript strict
  (`noUnusedLocals` on): no `any` if avoidable, no unused imports, no console
  errors, keys on lists. Do not add `console.log` left-overs.
- Responsive: verify 608/350/280 in your head against the layouts in BRIEF;
  avoid fixed widths larger than parent; SVG uses viewBox/percent; charts have
  numeric labels; tables wrap or reflow at 280; horizontal scroll only inside
  `CodeBlock` (or a deliberately scrollable code strip).
- 6.3 poster: modular SVG/HTML that reflows to a vertical schematic at 280/350;
  11 numbered pins are real buttons with aria-labels; all hotspot reminder copy
  and six short hand-lettered labels are exact from BRIEF.md; no quiz (the
  blueprint's "Check yourself" section says none).
- 6.0: keep decimal GB vs binary GiB explicitly labelled; never print a sum made
  by adding GB to GiB (total = 97.7 GB = 91.0 GiB). 6.1: report the batch-16 tie
  between experts 2 and 7 (7 loads each) honestly; don't print a single first
  argmax as “the busiest”. 2.1: options/chips use `[0.85, 1.13]` vs
  `[-1.00, 1.00]` (never `[-0.71, 0.71]`); LayerNorm is population-variance
  centring. 5.2: never claim Mixtral used an aux loss; say HF exposes the option
  and the paper doesn't say.

## Verification before you finish

- Run `npx tsc --noEmit` and fix every error in YOUR files (ignore only errors
  from files outside your lesson while other agents are mid-write; re-run at the
  end and report status).
- Re-read `design/mixtral/lesson-N.md` and `design/mixtral/BRIEF.md`; tick off
  every visual, interaction state, exact copy string, check prompt/nudge/reveal,
  snippet code + output, and keyboard/tap fallback in your chapters.
- Keep each chapter component reasonably sized: **≈ 120–300 lines TSX**, CSS in
  `lesson.css` scoped `.mxN-…`; local helper components may live in the same
  file or `lessonN/parts.tsx`, no extra shared files or dependencies.
- Confirm: no `any`, no unused imports, no deps added, no edits to shared files;
  reduced motion base pose + media query correct and `usePrefersReducedMotion`
  used for all JS loops; keyboard + tap fallback for every control; exact
  feedback copy; CSS animations/keyframes scoped with the lesson prefix; no
  page horizontal overflow at 280px (code may scroll); all check copy matches;
  no "Wrong"/red X; no emoji.
- Reply with the report format:
  1. **Files created** (list every `.tsx`, `lesson.css`, optional `parts.tsx`).
  2. **Per chapter (1–2 lines each):** interaction implemented + any deviation
     from the blueprint.
  3. **Data/lab notes:** any field differences found in `data.ts` or
     `tinyRun.json` and how you adapted (or "none — contract matched").
  4. **Verification:** `npx tsc --noEmit` status; explicit confirmation of
     reduced-motion, keyboard/tap, scoped CSS, and 280/350/608 checks.
