# Building the Qwen 2.5 course chapters — builder contract

Read your assigned blueprint in `design/qwen/lesson-N.md` and
`design/qwen/BRIEF.md` (copy rules, canon numbers, metadata, data/lab
contracts, anti-repetition rules). Then build the four chapter components and
their CSS for your lesson. **Do not edit shared files** (`src/qwen/data.ts`,
`src/qwen/lab/*`, `src/qwen/registry.tsx`, `src/qwen/QwenCourse.tsx`,
`src/qwen/course.css`, `src/content/*`, `src/lib/*`, `src/gpt2/*`,
`src/llama3/*`, `src/bert/*`, `src/mixtral/*`, `src/gemma/*`, `src/home/*`,
`App.tsx`) — the lead creates the data module, lab JSON, shell, route and
registry, and registers your components. Never commit or push.

## Files you own

Lesson N lives in `src/qwen/chapters/lessonN/`. Exact filenames:

| lesson | chapter 0 | chapter 1 | chapter 2 | chapter 3 |
| --- | --- | --- | --- | --- |
| 1 | Ch1_0NextToken.tsx | Ch1_1Tokens.tsx | Ch1_2Shapes.tsx | Ch1_3Inventory.tsx |
| 2 | Ch2_0Lookup.tsx | Ch2_1RmsNorm.tsx | Ch2_2RoPE.tsx | Ch2_3Groups.tsx |
| 3 | Ch3_0SwiGlu.tsx | Ch3_1Biases.tsx | Ch3_2Tallies.tsx | Ch3_3Block.tsx |
| 4 | Ch4_0Stack.tsx | Ch4_1Positions.tsx | Ch4_2Head.tsx | Ch4_3DryRun.tsx |
| 5 | Ch5_0Loss.tsx | Ch5_1Backprop.tsx | Ch5_2AdamW.tsx | Ch5_3Playback.tsx |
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
lesson prefix — `.qw1-…` for lesson 1, `.qw2-…` for lesson 2, … `.qw6-…` for
lesson 6 (keyframes `qw1-…`–`qw6-…`, custom properties `--qw1-…`–`--qw6-…`).
Never style bare elements (`button`, `figure`, `h2`) or shared classes
(`.chapter`, `.code-slip`, `.doodle-btn`, `.shape-tag`) from `lesson.css`; scope
everything under your prefixed classes. Give each chapter root
`container-type: inline-size` and use container queries
(`@container (max-width: …)`) for the 608 → 480 → 350 → 280 layouts so the
scene responds to the actual column width.

## Import paths (from `src/qwen/chapters/lessonN/Ch…tsx`)

| What | Import |
| --- | --- |
| Python code slip | `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";` |
| Inline UI bits | `import { Py, ShapeTag, MarginNote, HintMark } from "../../../gpt2/kit/ui";` |
| Shared numbers | `import { PROMPT, CANONICAL, TINY, QWEN25_7B, QWEN25_72B, QWEN25_FAMILY, KV, softmax, softmaxAt, silu, ropeAngle, attnScale, fmt } from "../../data";` |
| Slider | `import { Slider } from "../../../components/Slider";` |
| Toggle | `import { Toggle } from "../../../components/Toggle";` |
| Doodle primitives | `import { RoughFrame, RoughBox, Swoosh, Sketch } from "../../../components/Doodle";` |
| Seeded rough helpers | `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";` |
| Reduced-motion hook | `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";` |
| Lab run JSON (5.3 only) | `import tinyRun from "../../lab/tinyRun.json";` |
| Lesson CSS | `import "./lesson.css";` |

Import only what you use — `noUnusedLocals` is on. `data.ts` already exists
with the exact contract in `BRIEF.md`. Do not retype canonical numbers in
components when a `data.ts` export provides them.

**Known shared-file notes (lead action — do not edit):** `data.ts` currently
sets `QWEN25_72B.emb`, `QWEN25_72B.lmHead` and `QWEN25_FAMILY[6].emb` to
`1245706752`; the verified correct value is `1245708288` (`152,064 × 8,192`).
Do not render those three fields in any chapter; every other 72B/family total,
layer, bias and bf16 value is verified. Chapter 4.3's metadata intro says
`31-byte prompt`, matching `PROMPT` (`"the lantern merchant opened the"`), which
is exactly 31 ASCII characters.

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
  - `Toggle` props: `id, label, checked, onChange, offText, onText` (light-switch
    `role="switch"`, both states written as text).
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

## Binding check anchors and lesson wiring notes

The blueprint owns every exact prompt, option, nudge and reveal. The build-level
answer anchors that must hold:

| Lesson | Chapters and anchors |
| --- | --- |
| 1 | 1.0 next-token canonical odds (`stall`); anchor `[0.725, −0.200]`. 1.1 tokenizer pieces/clothespins; anchor `7`. 1.2 shapes through Tiny Qwen; anchor `(2, 5, 4, 16)`. 1.3 parameter inventory; anchor `Q/K/V biases`. Use `PROMPT`, `CANONICAL`, `TINY`, `QWEN25_7B`, `fmt`. |
| 2 | 2.0 lookup; anchor id `4`. 2.1 RMSNorm; anchor `[0.0998, 0.0000]`. 2.2 RoPE; anchor `259.05 rad`. 2.3 GQA groups; anchor `KV 1` (Q10 on 7B). No receipts, paper strips or prior-course lookup props. |
| 3 | 3.0 SwiGLU (no biases); anchor `−0.403`. 3.1 QKV biases only; anchor `[3.4, −1.1]`. 3.2 bias tallies; keypad anchor `129024`. 3.3 full Tiny block; walker check anchors on the Q-bias line. Use `TINY`, `QWEN25_7B`, `fmt`, `silu`, `ropeAngle`, `attnScale`. |
| 4 | 4.0 stack; anchor `(2, 5, 64)`. 4.1 positions; anchor pair `0`. 4.2 untied head; anchor `544,997,376`. 4.3 dry run; anchor `" gate"`. 4.3 must NOT import `tinyRun.json`; it uses `CANONICAL` / `softmaxAt(1)`. |
| 5 | 5.0 loss; anchor `1.609`. 5.1 backprop; anchor `[1.5, −0.75]`. 5.2 AdamW; anchor `0.3995`. 5.3 real run playback: the check is a toy batch ticket folding to `␣`, independent of the playhead and JSON. Use the lab recipe (700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999); never call it Qwen2.5-7B's published hyperparameters. |
| 6 | 6.0 sampling; ordered two-tap check `" gate"` then `" stall"`, seeded uniform stream from `default_rng(0)` (first value 0.636962; no `Math.random()`). 6.1 KV cache; stepper anchors `56` KiB/token and `7.0` GiB total. 6.2 scale; anchor `72B`; live parameter counter for Tiny/7B/72B/family. 6.3 fold-out night-market plan with 12 word-labelled paper-lantern hotspots (default `tokens & embedding`), one reminder card/live region, static 10-line pre-ticked checklist, and no quiz. |

**Lesson 5.3 lab-JSON rules:** `src/qwen/lab/tinyRun.json` exists with the
required top-level keys `config`, `corpus`, `prompt`, `loss_steps`,
`checkpoints`, `final_loss` and `next_token`. Read `config.params` (125,504),
`corpus`, `prompt`, `loss_steps` (`[step, loss][]`, 73 points from 0 to 700),
`checkpoints` (`{step, loss, sample}[]` at 0/70/175/350/525/700),
`final_loss` (0.075409), `next_token` (`candidates`, `logits`, `probs`; top
`" stall"` 0.809585) and every sample from `checkpoints[].sample`. The current
file also carries optional `config.steps` (700), `config.peak_lr` (0.003) and
`config.qkv_bias` (true); there is **no** top-level `final_sample`. Do not
depend on those optional config fields for required display — derive the step
span from `loss_steps[0][0]` and the last entry's step. `next_token.probs` sums
to 1.000001 as stored; never renormalise it. Use `loss.toFixed(2)` for every
UI loss label (playhead, checkpoints, final loss) and show the real samples
verbatim. Never fabricate a run value, never replace a required field with a
constant, and never let the static toy-ticket check depend on the playhead or
JSON. Play/auto-advance animates only when `usePrefersReducedMotion()` is
false; under reduced motion render the complete static chart/labels at a real
checkpoint.

**Lesson 6.0 sampling determinism:** use the fixed uniform stream from the
brief (`[0.636962, 0.269787, 0.040974, 0.016528, 0.813270, 0.912756]`), not
`Math.random()`, and never advance the draw while greedy mode is on. At the
default T = 1, top-k 6, top-p 1 the first draw 0.636962 picks `" gate"`; greedy
picks `" stall"`. Top-p keeps the lantern that crosses the threshold: at
T = 0.7 / top-p 0.90 keep `[0, 1, 2]` and renormalise to `[0.612700, 0.260013,
0.127287]` (3 dp `[0.613, 0.260, 0.127]`); at T = 1 / top-p 0.90 keep
`[0, 1, 2, 3]` and renormalise to `[0.484410, 0.265850, 0.161246, 0.088494]`
(3 dp `[0.484, 0.266, 0.161, 0.088]`). Top-k 3 at T = 1, top-p 1 gives
`[0.531439, 0.291660, 0.176901]`. The ordered two-tap check runs on its own
fixed T = 1, top-k 6, top-p 1, Draw mode, first draw u = 0.636962: step 1
`" gate"`, then step 2 `" stall"`, independent of the scene controls.

## Craft rules

- **Copy is exact.** Use the blueprint's copy verbatim (paragraphs, labels,
  arrow notes, feedback strings, check prompts, nudges, reveals, caption, code
  and output). Add no extra explanatory paragraphs. If something can be a label
  on the drawing, make it a label, not prose. No emoji and no Unicode tick/cross
  glyphs in copy (`×` is allowed only as arithmetic): use drawn SVG
  ticks/stamps or words. Keep prose ≤ 110 words.
- **Every chapter must look and feel like its own place:** own metaphor, own
  composition, own primary interaction and check chrome as assigned in the
  blueprint. Never reuse a GPT-2, Llama 3, BERT or Mixtral scene/prop, and never
  repeat another Qwen chapter's chrome. The Qwen world is the lantern-lit night
  market at dusk; never set a scene in a hotel, railway station, harbor or
  library. No "Guess first" QuizCard, no bordered quiz panel, no box-inside-box
  (at most one container panel per chapter, and only if the blueprint calls for
  it). 6.3 is the sole full-page poster exception: its three-panel fold-out
  night-market lane plan, fresh art/layout and 12 word-labelled paper-lantern
  hotspots are its one container panel, with one reminder card (the single live
  region) and a static 10-line pre-ticked checklist; no quiz, numbered rings or
  borrowed prior-course poster art.
- **Checks live in the page** as specified. Feedback is gentle and in the hand
  face for short nudge lines; no red X, no "Wrong". Correct answers get the
  blueprint's mint drawn tick/stamp + body explanation; misses get the
  blueprint's exact nudge and keep all options live so retries are free. Use
  `aria-live="polite"` for one feedback/status region (don't double-announce
  the same text from two live regions).
- **Interactivity and accessibility:** every control is a real `<button>`,
  `<input>`, `<select>` or keyboard-operable element (Enter/Space/arrows,
  Home/End where sensible); pointer drags and hover previews need tap/button
  fallbacks; visible focus ring from the shared style; check options, hotspots
  and tap cells get ≥ 44px touch targets (never below 36px for secondary
  controls); use `aria-pressed` / `aria-current` / `aria-expanded` /
  `aria-checked` / `aria-valuetext` / `aria-label` as appropriate. Never rely
  on colour alone — pair colour with text, shape, weight or a drawn mark.
- **Python snippets must match the blueprint exactly** (tested code) or be
  semantically identical with identical printed output. Show them in
  `CodeBlock` with the blueprint's filename label and `output` caption where
  specified. The code text and its output are a single copy-paste unit.
- **Motion:** entrances/staggers are fine, subtle (≤ 400ms, stagger 60–120ms),
  no parallax, no scroll-jacking, no bouncing springs > 400ms, no ambient loops.
  Put every CSS animation/transition-loop and keyframe inside
  `@media (prefers-reduced-motion: no-preference)` and define the complete
  static base pose outside the query. JS timers, auto-play and typewriter-style
  reveals must check `usePrefersReducedMotion()` (and reset/clean up timers on
  unmount). Every meaningful fact must be visible in the static pose.
- **Determinism:** no `Math.random()` in rendering; seeded rough.js helpers get
  stable seed strings; sampling draws in 6.0 use the fixed uniform stream.
- **Code hygiene:** no new dependencies; React 19 + TS strict
  (`noUnusedLocals`, `noUnusedParameters`). No `any`; no unused imports or
  variables; no `console.log`; keys on every list; use `type` imports for
  type-only imports. Keep each chapter component reasonably sized (≈ 120–320
  lines TSX; CSS in `lesson.css`; move local scene pieces and pure math into
  `parts.tsx` if a file grows past ~320 lines).

## Verification before you finish

1. Run `npx tsc --noEmit`. Fix every error in your files. Ignore only errors
   from files outside your lesson while other agents are mid-write, and re-run
   at the end until your files are clean.
2. Re-read `design/qwen/lesson-N.md` beside your components and tick off:
   every copy string and label, every control and state, every check
   prompt/option/nudge/reveal, the snippet code + output, and all numbers
   against `BRIEF.md`/`data.ts` (Tiny 125,504; 7B 7,615,616,512; 72B
   72,706,203,648; canonical probs; loss 0.802, ppl 2.23; QKV biases 129,024 at
   7B; KV 56 KiB/token, 448 MiB at 8,192, 7.0 GiB at 131,072; MHA 392 KiB/token).
3. Check responsive layouts at container widths **608, 480, 350 and 280**:
   no horizontal page overflow; only code slips scroll sideways; check/primary
   tap targets ≥ 44px and secondary controls ≥ 36px at 280px; nothing clipped
   or overlapping.
4. Check reduced motion: emulate `prefers-reduced-motion: reduce` and confirm
   the static pose is complete, no timers/auto-play run, and every interaction
   still works instantly.
5. Walk the full keyboard path (Tab/Shift+Tab, Enter/Space, arrows, Escape
   where applicable) and the touch/tap fallback for every pointer-only
   affordance; confirm live-region announcements are not duplicated.
6. Grep your files: no `any`, no `console.log`, no `TBD`/`TODO`, no "Wrong",
   no emoji, no tick/cross glyphs; every CSS selector/keyframe in `lesson.css`
   uses your `.qwN-`/`qwN-` prefix (and custom properties `--qwN-`); all
   animations are gated on `prefers-reduced-motion: no-preference`.
7. Lesson 5.3 only: confirm the chart, playhead, checkpoint strips, final loss,
   `next_token` and samples (`checkpoints[].sample`, no `final_sample`) all
   read from `src/qwen/lab/tinyRun.json`, and loss labels use `.toFixed(2)`.
8. Reply with: **files created**; a **1–2 line summary per chapter** (the
   interaction implemented + its check); any **deviations** from the blueprint
   (with reasons); any **shared-file request** for the lead (registry, route,
   data.ts, content); **tsc status** (exact command + result); and a one-line
   confirmation of the width / reduced-motion / keyboard / tap checks you ran.
