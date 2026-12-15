# Lesson 4 — Dispatch, balance, stack  (tab: "Load & stack")

**Promise:** Batch tokens into expert queues, keep the load balanced, stack a full layer, and dry-run six tokens.

**Story:** Once a token can pick two experts, the next question is what happens when a whole batch arrives at once. Lesson 4 follows a batch from the router's pairs into eight expert queues, then shows why a crowded queue can starve the other benches and how a load-balancing auxiliary loss pulls load back — an option Hugging Face Transformers exposes, though the paper doesn't say whether Mixtral used one. With dispatch and balance understood, we stack one full layer: shared GQA attention, then the routed expert block, each with RMSNorm and a residual add, and count its parts for Tiny Mixtral and 8x7B. The lesson closes by walking six tokens up a back staircase through both Tiny layers to the canonical next-token odds, with `" station"` on top at 0.442.

**Visual world:** The market-and-canteen quarter just outside the station — four hand-drawn scenes on the same sheet, none wrapped in an outer dashboard card. 4.0 is a wooden market-stall table holding a tray of token slips and eight numbered wicker baskets with woven hatch marks. 4.1 is a canteen row of eight benches with stick-figure tokens, a BIAS pull toward expert 0, a single semicircular aux-loss gauge with three tick-mark buttons, and a pull-arrow toggle. 4.2 is a two-storey switch-house elevation (ground floor shared attention, first floor routed experts) with pen-blue add-back arrows and a torn parameter ledger beside it. 4.3 is a narrow back staircase with six token landings, two floors of eight numbered doors, and a next-token odds board at the top. Palette: paper `#FBF7EE`, paper-2 `#F4EEE0`, ink `#23201C`, pencil `#6E675E`, pen-blue `#2F5D8C` for queue paths, add-back arrows and live readouts, marker-red `#C8462F` for crowded-bench marks and callouts, highlight `#F6D64A` for selected tokens, baskets and bars, mint `#BFE3C6` for confirmed ticks. Recurring props: wicker hatching, torn tally slips, masking tape, pencil circles and stamps, small cut-out code slips. Deliberately unlike GPT-2 Lesson 4 (no dimmer bank or GELU curve, no postcard/bypass conveyor, no drawer tower, no control-room snake), Llama 3 Lesson 4 (no mixing desk, valve panel, filing cabinets, cue cards) and the other Mixtral chapters (no telephone stools/cords from 1.0, no sorting bench or code walker from 3.3, no rain gauges or arrival board from 5.2/5.3).

**Code thread:** New files in `lesson4/`: `dispatch.py` (`top2 = np.argsort(-logits, axis=1)[:, :2]`, `counts = np.bincount(top2.ravel(), minlength=8)`), `balance.py` (`softmax`, `aux(logits, k=2)` = `E * Σ f·P`), `stack.py` (`parts(d, h, L, V, nq, nkv)` returning shared, experts, layer, total), `dry_run.py` (stable softmax over canonical logits). Carried forward: 3.1's top-2-then-softmax and 3.3's per-expert loop (`rows, slot = np.where(top2 == e)`, weight, scatter) become dispatch's grouping and scatter; 2.x's RMSNorm, RoPE and GQA become 4.2's ground floor; 4.3's route table and canonical odds feed Lesson 5's cross-entropy. Fixed names: `logits (T, E)`, `top2 (T, k)`, `f (E,)`, `P (E,)`, `y (T, d)`, `E = 8`, `k = 2`. Lesson 4 does **not** import `tinyRun.json`; 4.3 uses `CANONICAL`/`ROUTER` and a fixed toy route table.

**Real result by the end:** The learner can group a batch's top-2 choices into per-expert queues and scatter edits back, compute the aux loss `E·Σ f·P` (1.0 balanced, 2.725 at bias 0.5, 3.703 stuck) and say exactly that HF exposes an optional aux loss while the paper doesn't say whether Mixtral used one, count a full layer (Tiny shared 12,928 + experts 98,304 = 111,232, total 255,296; real layer 1,451,270,144, total 46,702,792,704), and trace six tokens through 2 layers (24 expert visits; only `▁pulled` repeats pair {5,7}) to the six canonical next-token odds headed by `" station"` 0.442.

**Rendering conventions for this blueprint:** backticks are Markdown for code spans — render the inner text in `Py`/monospace (or plain type in running copy) and never show backtick glyphs in the UI. Every candidate token keeps its leading space and is shown inside double quotes (`" station"`). Code and output fences under list items are indented two spaces in this Markdown file; strip that list indentation when building the `CodeBlock` `code` and `output` strings. Lesson chapter components render only the inside of `<main class="chapter">`; the shell already shows the title and intro line.

---

## 4.0 — Dispatch · "Many tokens, eight queues."

- **Intro (one line, shown under the title):** In a batch, tokens route on their own. Systems group them by expert, run one stack, then scatter results back.

- **Why this, now:** One token's route is simple: pick two experts, blend their edits. But real work arrives as a batch of tokens. If every token ran all eight experts, almost all that compute would be wasted; grouping tokens by their chosen expert lets each expert run once over a short stack of rows. This chapter makes that group-then-scatter step visible before we worry about whether the groups are fair.

- **Main visual:** Stage 608px wide, ~420px tall, drawn open on the paper page (no outer card, no box inside box): a wooden market-stall table.
  - **Left (~230px): the token tray.** A shallow woven tray holding four torn paper token slips (`0`, `1`, `2`, `3`), one per row of the S4.0 router logits:
    - token 0: `[2.0, 0.1, 1.5, −0.4, 0.3, 1.0, −0.2, 0.0]`
    - token 1: `[1.8, 0.2, 0.5, 1.2, −0.1, 0.4, 0.3, −0.5]`
    - token 2: `[0.9, 0.0, 2.1, 0.4, 0.2, 1.7, −0.3, 0.1]`
    - token 3: `[1.4, 0.6, 1.1, 0.2, −0.2, 0.5, 0.0, 0.3]`
    Each slip has its logits row in small mono type and, once grouped, a pair tag (`[0, 2]`, `[0, 3]`, `[2, 5]`, `[0, 2]`) plus two small highlighted chips showing where the slip landed. Tray tag: `logits (4, 8)`.
  - **Right (~360px): eight numbered wicker baskets.** A 4 × 2 grid of basket drawings labelled `0`–`7` in Caveat on little stall tags, each with a live count tag (`0` initially) and pencil tally strokes when grouped. After "Group", pairs land in the baskets: `[[0, 2], [0, 3], [2, 5], [0, 2]]`; counts `[3, 0, 3, 1, 0, 1, 0, 0]`, sum 8. Non-empty baskets: basket 0 holds tokens 0, 1, 3; basket 2 holds tokens 0, 2, 3; basket 3 holds token 1; basket 5 holds token 2; baskets 1, 4, 6, 7 are empty. Tapping a non-empty basket (buttons, e.g. basket 0) highlights its token slips with a pencil ring and shows its note **"3 tokens · 1 pass on 3 rows"** (basket 3/5: **"1 token · 1 pass on 1 row"**); tapping an empty basket shows **"0 tokens · no pass"**. In the scattered stage, each token slip shows an 8-slot weight strip with its two chosen slots filled and the note **"weight & add into y"**, with thin pen-blue return arrows from the baskets back to the slips.
  - **Control row under the table:** one primary button whose label advances **`Group`** → **`Scatter back`** → **`Reset`**; a live readout tag to its right: `top2 (4, 2) · 8 assignments` in the tokens stage (initial and after Reset), switching to `counts [3, 0, 3, 1, 0, 1, 0, 0] · sum 8` after Group and Scatter. Stage note line: **"Tokens route one by one."** → **"Grouped: each basket is one short stack."** → **"Scattered: edits land back on the tokens."**
  - **Check strip:** directly below the table, a torn slip carries the mini simulation (details in Check yourself). Everything sits on the page (no outer card, no nested panel): the basket grid has a loose pencil border and the check is a torn paper slip, not a bordered quiz card.
  - **Motion / static reduced-motion pose:** under `prefers-reduced-motion: no-preference`, Group drops each token's two highlighted pair chips into their baskets (stagger 40ms, ≤350ms total, `transform` + `opacity` only) and Scatter draws the pen-blue return arrows from baskets back to slips; basket selection and highlights appear instantly. **Static reduced-motion pose:** default tokens stage fully drawn — four slips with logits only in the tray, eight baskets with count `0` and **"empty"** tags on baskets 1, 4, 6, 7, button **`Group`**, readout `top2 (4, 2) · 8 assignments`, stage note **"Tokens route one by one."**; Group and Scatter jump straight to their final poses (pair chips placed, tally strokes and counts shown; weight strips filled, return arrows drawn) with every count, note and control present and usable, no timers or autoplay.
  - **480px:** tray full width on top (four slips in a 2 × 2 block); baskets 4 × 2 below full width; control row and check strip beneath.
  - **350px:** single column: tray above (4 slips, 2 columns), baskets 2 columns × 4 rows (each basket ≥ 52px tall), control row full width, selected-basket note directly under the basket grid.
  - **280px:** tray slips become full-width rows (`token 0` + logits line wrapped small; pair chips right); baskets 2 columns × 4 rows with numeral and count; control button and readout stack full width; check strip pair slips wrap 2 per row and the eight check-basket buttons sit in a 4 × 2 grid. No horizontal page overflow.

- **Interaction:**
  - **Initial state:** `stage = 'tokens'`, `selectedBasket = null`, all baskets count `0`, slips show logits only, stage note **"Tokens route one by one."**, primary button label **`Group`**.
  - **Controls:**
    1. **Step button** (one real `<button>`, ≥44px tall): `stage === 'tokens'` → label **`Group`**; press sets `stage = 'grouped'`, pairs and counts appear (no basket is auto-selected), button label becomes **`Scatter back`**. Press again sets `stage = 'scattered'`, strips fill on slips and return arrows draw, button label becomes **`Reset`**. Press again returns to `stage = 'tokens'`, clears `selectedBasket`, label returns to **`Group`**. Keyboard: Tab + Enter/Space; tap is native.
    2. **Basket buttons** (8 real `<button>`s, ≥44×44px at 608px and ≥44px tall at 280px, `aria-pressed={selectedBasket === e}`, `aria-label="Basket e, n tokens"`): tapping a basket selects it and tapping it again clears selection. In the grouped and scattered stages a non-empty basket rings its member slips with a pencil ring and shows its note (**"3 tokens · 1 pass on 3 rows"** / **"1 token · 1 pass on 1 row"**); an empty basket shows **"0 tokens · no pass"**. In the tokens stage counts are not grouped yet, so any selected basket shows **"0 tokens · no pass"** with no slips ringed; if it is still selected when Group is pressed, its grouped note and rings appear. Keyboard: Tab/Enter/Space.
    3. **Check basket buttons** (8 more real buttons in the check strip, separate from the stall baskets so inspecting a basket never submits an answer): see Check yourself.
  - **State transitions:** `tokens` → `grouped` → `scattered` → `tokens` (3-state cycle; the single button always names its next action). Selection persists across Group and Scatter; Reset returns to `tokens` and clears `selectedBasket`. Highlight and note derive from `COUNTS` and `TOP2`. No drag anywhere.
  - **Exact live announcements (one `aria-live="polite"` region, `.mx4-live`):**
    - Group: "Grouped: counts [3, 0, 3, 1, 0, 1, 0, 0], sum 8. Four baskets hold work; four are empty."
    - Scatter back: "Scattered back: each of the 4 tokens gets its weighted expert edit added into y."
    - Reset: "Back to 4 token slips."
    - Basket tap (non-empty, e.g. 0): "Basket 0: 3 tokens, 1 pass on 3 rows." (baskets 3 and 5: "Basket 3: 1 token, 1 pass on 1 row."; basket 2: "Basket 2: 3 tokens, 1 pass on 3 rows.")
    - Basket tap (empty, e.g. 1): "Basket 1: 0 tokens, no pass."
  - **Keyboard and tap fallbacks:** every control is a real `<button>`; no hover-only details; focus ring comes from the shell; counts and pairs are text, never colour-only.
  - **Reduced motion:** state jumps directly, announcements and notes identical.

- **Copy:**
  - Intro: *"In a batch, tokens route on their own. Systems group them by expert, run one stack, then scatter results back."*
  - Paragraph 1 (body, above the stall table): *"Every token still picks its own two experts. The system reads the pairs, drops each token into the basket for each chosen expert, and runs one expert pass over that basket's rows."*
  - Paragraph 2 (body, below the table above the check strip): *"Then each edit is weighted and added back into its token. Eight baskets, four tokens, eight assignments: per-token routing, grouped for speed."*
  - Arrow note between tray and baskets (hand-lettered): **"group by expert"**; return note in scattered stage: **"scatter back: weight & add into y"**.
  - Labels and readouts: **"token tray"**, `logits (4, 8)`, `top2 (4, 2) · 8 assignments` (tokens-stage readout), basket numerals **`0`–`7`**, **"Group"**, **"Scatter back"**, **"Reset"**, **"3 tokens · 1 pass on 3 rows"**, **"1 token · 1 pass on 1 row"**, **"0 tokens · no pass"**, **"weight & add into y"**, `counts [3, 0, 3, 1, 0, 1, 0, 0] · sum 8`, **"1 pass on 3 rows"** (on the basket 0 note), **"empty"** tag on baskets 1, 4, 6, 7.
  - Stage note strings: **"Tokens route one by one."** / **"Grouped: each basket is one short stack."** / **"Scattered: edits land back on the tokens."**
  - Caption / bridge at the end: *"Next: what happens when one basket hogs the tokens?"*
  - **Prose count:** 83 words (intro 20 + paragraph 1 32 + paragraph 2 22 + bridge 9), excluding labels, stage notes, readout strings, check copy, code and feedback strings. Including the three stage notes it is 102 words, still ≤ 110.

- **Check yourself:**
  - **Format:** tap-the-busiest-basket mini simulation, not a quiz card: directly under the stall table a torn paper strip holds eight extra token-pair slips in two labelled rows — **"batch 1"** (tokens 0–3) and **"batch 2"** (tokens 4–7) — followed by a row of eight small wicker basket buttons numbered `0`–`7` (real buttons, ≥44×44px, `aria-pressed` on the picked one). Tap the busiest basket.
  - **Slips shown:** token 0 `(0, 2)`, token 1 `(0, 3)`, token 2 `(2, 5)`, token 3 `(0, 2)`, token 4 `(5, 7)`, token 5 `(0, 5)`, token 6 `(2, 3)`, token 7 `(0, 7)`.
  - **Exact prompt (body font, above the strip):** **"Eight tokens route in two batches of 4. Tap the busiest basket."**
  - **Options / answer:** baskets `0`–`7`; **correct = basket 0** (5 assignments).
  - **Nudges (gentle, specific, via the shared polite live region):**
    - Basket 2: "Close: expert 2 has 4 assignments. Trace expert 0 across all eight tokens."
    - Basket 5: "Expert 5 has 3 assignments; keep counting expert 0."
    - Any other basket (1, 3, 4, 6, 7): "Count each pair for that basket again — the leader gets 5 of the 16 assignments."
  - **Reveal on basket 0 (aria-live, polite):** "Expert 0 is busiest with 5 assignments (tokens 0, 1, 3, 5, 7). Full counts: [5, 0, 4, 2, 0, 3, 0, 2], sum 16." A mint drawn tick lands on basket 0 and the full counts print under all eight check baskets.
  - **Keyboard / tap / retries:** all eight check baskets are real `<button>`s in DOM order 0→7, ≥44×44px, Enter/Space/tap selects; a miss shows only that basket's nudge and leaves all eight live; picking another replaces the feedback; the correct pick stamps the tick and keeps the reveal (further taps keep the reveal and tick). Never a red X, a cross glyph, colour-only state, or the word "Wrong"; retries are free.

- **Python snippet:** S4.0 `dispatch.py` — tested with `python3` + NumPy 2.5.4; expected output:
  ```text
  [[0, 2], [0, 3], [2, 5], [0, 2]]
  [3, 0, 3, 1, 0, 1, 0, 0] sum 8
  ```
  ```python
  import numpy as np

  logits = np.array([[2.0, 0.1, 1.5, -0.4, 0.3, 1.0, -0.2, 0.0],
                     [1.8, 0.2, 0.5, 1.2, -0.1, 0.4, 0.3, -0.5],
                     [0.9, 0.0, 2.1, 0.4, 0.2, 1.7, -0.3, 0.1],
                     [1.4, 0.6, 1.1, 0.2, -0.2, 0.5, 0.0, 0.3]])   # 4 tokens × 8 experts
  top2 = np.argsort(-logits, axis=1)[:, :2]                       # (4, 2)
  counts = np.bincount(top2.ravel(), minlength=8)                 # tokens per expert
  print(top2.tolist())
  print(counts.tolist(), "sum", int(counts.sum()))
  ```
  - Point at: **`top2 = np.argsort(-logits, axis=1)[:, :2]`** (sort each token's 8 scores descending, keep the first 2 → `(4, 2)`) and **`counts = np.bincount(top2.ravel(), minlength=8)`** (flatten both columns to 8 assignments and count how many land in each basket; `minlength=8` keeps empty baskets as zeros).
  - Show the tested output in the `CodeBlock` `output` prop (caption under the code slip).

- **Numbers:**
  - Logits matrix 4 × 8, `top2 = [[0, 2], [0, 3], [2, 5], [0, 2]]`, `counts = [3, 0, 3, 1, 0, 1, 0, 0]`, sum 8 = 4 tokens × top-2 [S4.0 `dispatch.py`, BRIEF tested pack; verified by re-running].
  - Per-token pairs from the matrix: token 0 top scores 2.0 (e0) and 1.5 (e2); token 1: 1.8 (e0) and 1.2 (e3); token 2: 2.1 (e2) and 1.7 (e5); token 3: 1.4 (e0) and 1.1 (e2) [arithmetic on snippet matrix; no ties].
  - Basket membership: basket 0 → tokens 0, 1, 3 (3 rows, 1 expert pass); basket 1 → none; basket 2 → tokens 0, 2, 3 (3 rows, 1 pass); basket 3 → token 1 (1 row); basket 4 → none; basket 5 → token 2 (1 row); baskets 6, 7 → none. Non-empty baskets = 4, passes = 4, total rows across passes = 8 = assignments [derived from `TOP2`].
  - Check pairs (8 tokens, two batches of 4) `[(0,2), (0,3), (2,5), (0,2), (5,7), (0,5), (2,3), (0,7)]`; counts `[5, 0, 4, 2, 0, 3, 0, 2]`, sum 16 = 8 × 2; expert 0 busiest with 5 (tokens 0, 1, 3, 5, 7) [BRIEF frozen check; verified with `np.bincount`].
  - Model facts: 8 experts, top-2, `num_local_experts: 8`, `num_experts_per_tok: 2` [HF config]; paper notes experts can differ at each timestep and mentions routing overhead [arXiv 2401.04088v1]. Tiny Mixtral context block 64, d_model 64 only as background tags if shown [TINY].

- **Hand-drawn details:**
  1. One pencil tally stroke per token inside every wicker basket (basket 0 gets three strokes, basket 2 three, baskets 3 and 5 one each; empty baskets stay blank with **"empty"** in pencil).
  2. A folded paper stall tag stuck to basket 0 reading **"3 tokens · 1 pass on 3 rows"**, with a short pencil arrow from the basket to the three ringed token slips.
  3. A crossed-out pencil line above the tray reading **"run all 8 every time"** with a marker-red stroke through it, and a small note beneath: **"pick 2 → 1 pass per basket"**.
  4. Pen-blue scatter-back arrows curving from baskets 0, 2, 3 and 5 to each member token slip (two arrows per slip, one from each of its chosen baskets), each slip carrying one 8-slot strip with only its two chosen slots filled and labelled **"weight & add into y"**.

- **Avoid:** conveyor belts, parcel chutes, post-office sorting trays, theatre cue strips; copying 3.3's sorting-bench-with-code-walker, bins and step strips (this is a market stall with wicker baskets, no step-runner or magnifier); routing once per batch instead of per token; implying each token visits only one expert; inventing gate decimals for the 4-token example (show only pairs and filled slots); letting basket inspection submit the check answer; animated slips without a reduced-motion static equivalent; wrapping the stall in a bordered dashboard card; any "Wrong" or red X; emoji.

- **Implementation hints:** builder file `src/mixtral/chapters/lesson4/Ch4_0Dispatch.tsx`, CSS in `src/mixtral/chapters/lesson4/lesson.css`, optional local helpers in `lesson4/parts.tsx`. Component default-exports and renders inside `<main class="chapter">` only (no `<h1>`, no repeating the intro line); imports `./lesson.css`.
  - State: `{ stage: 'tokens' | 'grouped' | 'scattered'; selectedBasket: number | null; checkPick: number | null; checkSolved: boolean }`.
  - Typed constants (no RNG): `LOGITS` 4×8 as in S4.0; `TOP2 = [[0,2],[0,3],[2,5],[0,2]]`; `COUNTS = [3,0,3,1,0,1,0,0]`; `CHECK_PAIRS = [[0,2],[0,3],[2,5],[0,2],[5,7],[0,5],[2,3],[0,7]]`; `CHECK_COUNTS = [5,0,4,2,0,3,0,2]`. A tiny `top2Of(row)`/`countsOf(pairs)` helper is fine for derivation; assert the constants match.
  - Shared kit imports: `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Py, ShapeTag, MarginNote } from "../../../gpt2/kit/ui";`, `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";`; `./lesson.css`. No `Slider`/`Toggle`/`usePrefersReducedMotion` needed (no JS timers or autoplay).
  - CSS: root `.mx4-0` with `container-type: inline-size`; every class and `@keyframes` prefixed `.mx4-` / `mx4-` (e.g. `.mx4-tray`, `.mx4-basket`, `.mx4-check-strip`, `@keyframes mx4-slip-in`). Put all transitions/animations inside `@media (prefers-reduced-motion: no-preference)`. Basket buttons real `<button>`s with `aria-pressed`; check strip keyed by basket index; one `.mx4-live` `aria-live="polite"` region for announcements/feedback. Stable rough seeds: `mx4-0-table`, `mx4-0-basket-0`…`mx4-0-basket-7`, `mx4-0-arrow`, `mx4-0-check`.

---

## 4.1 — Balance · "Avoid the crowded bench."

- **Intro (one line, shown under the title):** If tokens crowd one expert, other benches starve. A balancing loss helps; the paper doesn't say Mixtral used one.

- **Why this, now:** Dispatch groups tokens by chosen expert, but nothing in top-2 routing stops a crowd: if the router happens to favor one expert, that bench gets most rows while other benches sit nearly empty and barely learn. A balancing auxiliary loss adds a small penalty for lopsided routing and nudges the router to spread tokens around. Hugging Face Transformers exposes an optional aux loss; the paper doesn't say whether Mixtral used one — so we learn the maths as a tool, not as a claim about Mixtral's training run.

- **Main visual:** Stage 608px wide, ~440px tall, drawn open on the page (no outer card).
  - **Left / top (~340px at 608px): the canteen row of eight benches.** Eight simple canteen benches labelled `0`–`7` in Caveat, drawn along one long table with legs and seat ticks. Each bench holds its share of 24 stick-figure tokens (each token is drawn at both of its two chosen benches, so 48 placements in all; count tag on each bench: `6` at bias 0, `24` on bench 0 at bias ≥ 0.5). At the top of the row: **"24 tokens · 48 seats (2 experts each)"**.
    - Default bias 0: 6 figures at every bench, evenly spread; readout **"every bench: 6"**.
    - Bias 0.25: counts unchanged `[6, 6, 6, 6, 6, 6, 6, 6]`; the router leans toward bench 0 (P0 0.326) but no seat moves yet.
    - Bias 0.5, 0.75, 1.0: counts `[24, 6, 3, 3, 3, 3, 3, 3]`; bench 0 is a huddle of 24 figures with tally strokes spilling over its edge, bench 1 holds 6, benches 2–7 hold 3 each and carry a pencil **"starving"** tag.
  - **Controls under the benches:** a **BIAS** slider (`Slider`, native `<input type="range">`, min 0, max 1, step 0.25, `aria-valuetext` e.g. "bias 0.5 toward expert 0") labelled **"bias toward expert 0"**, plus five stop buttons `0`, `0.25`, `0.5`, `0.75`, `1.0` (`aria-pressed`, ≥40px tall, wrap at 280px) as the tap fallback; and a `Toggle` labelled **"Show pull arrows"** (`off` / `on`, default off). When on, pen-blue pull arrows lean from every bench toward bench 0, lengthening as bias grows, and a supervisor arrow in the margin points at the starving benches with the note **"spread the load"**.
  - **Right / below (~250px at 608px): the math panel and aux-loss gauge**, drawn on a torn tally sheet taped to the page (one flat sheet, no nested card):
    - Live counts row: `counts [6, 6, 6, 6, 6, 6, 6, 6]` (etc.).
    - Live histogram: 8 small hand-ruled bars labelled `0`–`7` with their count numerals above each bar (always shows counts, not bar height alone).
    - `f` row: share of routed slots, e.g. `f = [0.125 × 8]` at bias 0/0.25, `f = [0.5, 0.125, 0.0625 × 6]` at bias 0.5/0.75/1.0.
    - `P` row: mean router probability from the full 8-way softmax; pinned entries shown as `P0 = 0.125` (bias 0) and `P0 = 0.326` (bias 0.25); note **"P = mean full 8-way softmax, not the top-2 gates"**.
    - Formula strip: **`aux = E · Σ f · P`** with **`E = 8`**.
    - **Aux-loss gauge:** one semicircular hand-drawn gauge with a live ink needle on a 0.8–4.0 scale (pencil marks at `1.0`, `2.725`, `3.703`, `3.889`; live numeric tag `aux 1.0`). Along its lower rim sit three check tick buttons — real `<button>`s reading **`1.0`**, **`0.125`**, **`8.0`** (≥44px tall) — plus a pencil check needle ("your pick") that docks at whichever tick is chosen.
    - Pencil reference line under the gauge: **"balanced 1.0 · mixed 2.07 · stuck 3.703"** (the snippet's three cases).
  - **Motion / static reduced-motion pose:** under `prefers-reduced-motion: no-preference`, bias changes re-seat stick figures and tilt pull arrows ≤300ms, and the live needle eases to the new aux ≤300ms. **Static reduced-motion pose:** bias 0 default fully drawn — 6 figures per bench, counts, histogram, f and P rows, formula, needle parked at `aux 1.0`, pull arrows off until toggled; every stop/arrow/check action switches instantly with identical text and numbers, no travel.
  - **480px:** benches 4 × 2 grid on top with counts and stick figures; slider, stops and toggle below; math sheet full width with histogram and formula side by side; gauge full width under it.
  - **350px:** benches 2 × 4 grid; controls full width; math sheet stacked; gauge full width.
  - **280px:** no tiny unlabelled dots — benches become eight stacked horizontal rows (`expert 0` … `expert 7`), each a bar with its count numeral, `f` value and (where pinned) `P0`; slider full width with five stop buttons in a wrapping row (≥36px tall, aim 44px wide, ≥8px gaps); histogram rows stay labelled with numerals; formula strip and gauge full width with numeric labels. No horizontal page overflow.

- **Interaction:**
  - **Initial state:** `bias = 0`, `showArrows = false`, aux gauge at `1.0`, state table row 0 active (counts `[6, 6, 6, 6, 6, 6, 6, 6]`, f `0.125` each, P `0.125` each, aux `1.0`), check unanswered (`checkPick = null`).
  - **Controls:**
    1. **BIAS slider + five stop buttons:** both are inputs to the same `bias` value (`0 | 0.25 | 0.5 | 0.75 | 1`). Native range supports ←/→ ±0.25, Home = 0, End = 1; stop buttons are real `<button>`s with `aria-pressed` (Enter/Space/tap). Both update counts, figures, pull arrows, histogram, f row, aux readout and gauge needle immediately from the typed `BIAS_STATES` table.
    2. **Show pull arrows toggle** (`Toggle`, off/on): toggles the pen-blue pull arrows and the supervisor **"spread the load"** arrow; does not change any numbers.
    3. **Check tick buttons** on the gauge rim (`1.0`, `0.125`, `8.0`): see Check yourself.
  - **Exact state table (embed as typed const; no RNG):**

    | bias | counts | f | P | aux |
    | --- | --- | --- | --- | --- |
    | 0 | `[6, 6, 6, 6, 6, 6, 6, 6]` | `0.125` each | `0.125` each | **1.0** |
    | 0.25 | `[6, 6, 6, 6, 6, 6, 6, 6]` | `0.125` each | `P0 = 0.326` (mean softmax; other entries not pinned) | **1.0** |
    | 0.5 | `[24, 6, 3, 3, 3, 3, 3, 3]` | `[0.5, 0.125, 0.0625 × 6]` | mean full 8-way softmax (`P0` not pinned in canon; show row label only) | **2.725** |
    | 0.75 | `[24, 6, 3, 3, 3, 3, 3, 3]` | `[0.5, 0.125, 0.0625 × 6]` | mean full 8-way softmax (row label only) | **3.564** |
    | 1.0 | `[24, 6, 3, 3, 3, 3, 3, 3]` | `[0.5, 0.125, 0.0625 × 6]` | mean full 8-way softmax (row label only) | **3.889** |

    (f = hard counts ÷ 48 routed slots; at bias 0 and 0.25 the counts stay even, so aux stays 1.0 even though P0 leans to 0.326.) The gauge's live needle scale is 0.8–4.0 so all four aux values (1.0, 2.725, 3.564, 3.889) sit comfortably on the arc.
  - **State transitions:** changing bias swaps the full table row and gauge needle; toggling arrows changes only arrow visibility; check tick picks plant the "your pick" marker and feedback.
  - **Exact live announcements (one `aria-live="polite"` region, `.mx4-live`):**
    - Bias change: `"Aux loss 1.0 at bias 0."` / `"Aux loss 1.0 at bias 0.25. Expert 0's mean router probability is 0.326, but routed counts are still even."` / `"Aux loss 2.725 at bias 0.5. Counts [24, 6, 3, 3, 3, 3, 3, 3]."` / `"Aux loss 3.564 at bias 0.75. Counts [24, 6, 3, 3, 3, 3, 3, 3]."` / `"Aux loss 3.889 at bias 1.0. Counts [24, 6, 3, 3, 3, 3, 3, 3]."`
    - Arrows on: `"Pull arrows on: bias pulls every bench toward expert 0."` Arrows off: `"Pull arrows hidden."`
    - Check feedback: exact nudges/reveal below.
  - **Keyboard and tap fallbacks:** slider is a native range (arrow keys, Home/End) with five real stop buttons as tap fallback; toggle is a button; check ticks are buttons ≥44px; no drag-only controls; all values appear as text, never needle- or colour-only.
  - **Reduced motion:** values and figures update instantly; no sliding arrows or easing needle.

- **Copy:**
  - Intro: *"If tokens crowd one expert, other benches starve. A balancing loss helps; the paper doesn't say Mixtral used one."*
  - Paragraph 1 (body, above the benches): *"Each token picks its two experts alone, so nothing stops a popular bench from filling up. Starved benches get few tokens, few gradient steps, and stay weak."*
  - Paragraph 2 (body, beside the math sheet above the formula): *"The aux loss multiplies two averages: each expert's share of routed slots (f) and its mean router probability (P). Multiply by E: even routing gives 1.0, lopsided routing climbs above it."*
  - Careful paper note (body, full width under the gauge): *"HF Transformers exposes an optional aux loss; the paper doesn't say whether Mixtral used one."*
  - Hand-lettered margin note (≤10 words, beside the gauge): **"paper doesn't say if Mixtral used this"**.
  - Labels and readouts: **"24 tokens · 48 seats (2 experts each)"**, bench numerals **`0`–`7`**, **"starving"**, **"bias toward expert 0"**, **`BIAS`**, stops **`0`**, **`0.25`**, **`0.5`**, **`0.75`**, **`1.0`**, **"Show pull arrows"** (`off` / `on`), **"spread the load"**, `counts [6, 6, 6, 6, 6, 6, 6, 6]`, `f = [0.125 × 8]`, `f = [0.5, 0.125, 0.0625 × 6]`, `P0 = 0.125`, `P0 = 0.326`, **"P = mean full 8-way softmax, not the top-2 gates"**, **`aux = E · Σ f · P`**, **`E = 8`**, `aux 1.0`, gauge check ticks **`1.0`**, **`0.125`**, **`8.0`**, pencil line **"balanced 1.0 · mixed 2.07 · stuck 3.703"**, **"every bench: 6"**.
  - Caption / bridge at the end: *"Next: stack one full layer."*
  - **Prose count:** 97 words (intro 19 + paragraph 1 27 + paragraph 2 31 + careful note 15 + bridge 5), excluding labels, readouts, margin note, announcements, check copy, code and feedback strings.

- **Check yourself:**
  - **Format:** aux-gauge tick pick, part of the gauge drawing (not a quiz card): three tick-mark buttons sit on the gauge face with text labels **`1.0`**, **`0.125`**, **`8.0`**; tapping one plants the check needle on that tick and gives feedback.
  - **Exact prompt (body font, above the gauge):** **"With 8 experts routing perfectly evenly, what does the aux loss equal?"**
  - **Options / answer:** **`1.0`** (correct) / **`0.125`** / **`8.0`**.
  - **Nudge on `0.125`:** "0.125 = 1/8 is each expert's share f. Now sum f·P across all 8 experts and multiply by E."
  - **Nudge on `8.0`:** "8 is E, the number of experts. Multiply by Σ f·P, which is 1/8 here."
  - **Reveal on `1.0` (aria-live, polite):** "1.0: f = 1/8 and P = 1/8 for every expert, so E·Σ f·P = 8 × 8 × (1/64) = 1.0. Uneven routing pushes it above 1." A mint ring stamps the `1.0` tick and the check needle parks there.
  - **Keyboard / tap / retries:** each tick is a real `<button>` ≥44×44px, Tab-reachable in order `1.0` → `0.125` → `8.0` (visual left-to-right order on the rim), Enter/Space/tap activates. A miss moves only the check needle and shows that tick's nudge in the shared live region; all three ticks stay live; picking another replaces the feedback; correct stamps the mint ring and keeps the reveal. Never a red X, colour-only state, or the word "Wrong"; retries are free.

- **Python snippet:** S4.1 `balance.py` — tested with `python3` + NumPy 2.5.4; expected output (note the three spaces after `stuck:`):
  ```text
  balanced: 1.0
  stuck:    3.703
  mixed:    2.07
  ```
  ```python
  import numpy as np

  def softmax(z):
      e = np.exp(z - z.max(-1, keepdims=True))
      return e / e.sum(-1, keepdims=True)

  def aux(logits, k=2):
      E = logits.shape[1]
      top2 = np.argsort(-logits, axis=1)[:, :k]                 # (T, k)
      f = np.bincount(top2.ravel(), minlength=E) / top2.size    # fraction routed
      P = softmax(logits).mean(axis=0)                          # mean router prob
      return E * float((f * P).sum())

  base = np.array([4.0, 3.0, 0, 0, 0, 0, 0, 0])
  balanced = np.stack([np.roll(base, t) for t in range(8)])     # each expert top-2 twice
  stuck = np.tile(base, (8, 1))                                 # all 8 pick experts 0,1
  mixed = balanced.copy(); mixed[4:] = stuck[:4]                # half balanced, half stuck
  print("balanced:", round(aux(balanced), 3))
  print("stuck:   ", round(aux(stuck), 3))
  print("mixed:   ", round(aux(mixed), 3))
  ```
  - Point at: **`f = np.bincount(top2.ravel(), minlength=E) / top2.size`** (hard fraction of routed slots each expert wins; rows sum to 1), **`P = softmax(logits).mean(axis=0)`** (average of the full 8-way router softmax across tokens — a probability mean, not a hard count and not the top-2 gate), and **`return E * float((f * P).sum())`** (dot the two 8-vectors, multiply by E). Show the tested output in the `CodeBlock` `output` prop, preserving the spacing on the `stuck:` line.

- **Numbers:**
  - Formula `aux = E · Σ f · P`, `E = 8`, `f = counts / top2.size` (hard assignment fraction, sums to 1), `P = mean_t softmax_all8(logits_t)` (sums to 1) [BRIEF canon; S4.1 snippet].
  - Snippet cases: `balanced` 1.0, `stuck` 3.703, `mixed` 2.07; `base = [4.0, 3.0, 0, 0, 0, 0, 0, 0]`, balanced = 8 rolls (each expert top-2 twice), stuck = 8 identical rows (all pick experts 0 and 1), mixed = 4 balanced + 4 stuck rows [S4.1 output, verified]. Check by hand: balanced f = P = 1/8 → 8 × 8 × (1/64) = 1.0; stuck f0 = f1 = 0.5 and top-2 probabilities put most mass on experts 0, 1 → 3.703.
  - Five-stop bias state table (typed const, frozen from BRIEF): 24 tokens, 48 routed slots (24 × 2); bias 0 → counts `[6, 6, 6, 6, 6, 6, 6, 6]`, f `0.125` each, P `0.125` each, aux 1.0; bias 0.25 → same counts and aux 1.0, `P0 = 0.326`; bias 0.5 → counts `[24, 6, 3, 3, 3, 3, 3, 3]`, f `[0.5, 0.125, 0.0625 × 6]` (24/48, 6/48, 3/48), aux 2.725; bias 0.75 → same counts/f, aux 3.564; bias 1.0 → same counts/f, aux 3.889 [BRIEF verified state table; embed as typed const, no RNG in browser].
  - Gauge check ticks `1.0` (answer), `0.125` (= 1/E), `8.0` (= E); balance identity 8 × 8 × (1/64) = 1.0 [arithmetic].
  - Model provenance: 8 experts, top-2 (`num_local_experts: 8`, `num_experts_per_tok: 2`); HF Transformers exposes an optional auxiliary load-balancing loss via `output_router_logits` (along with router z-loss); released `mistralai/Mixtral-8x7B-v0.1` config lists `router_aux_loss_coef: 0.02`; HF `MixtralConfig` default is `0.001`; paper arXiv 2401.04088v1 does not say whether an aux loss was used; Tiny Mixtral lab does not use one [BRIEF canon].

- **Hand-drawn details:**
  1. Tally strokes spilling over the edge of bench 0 in groups of five at bias ≥ 0.5, with a pencil arrow to the crowded huddle.
  2. Pencil **"starving"** tags leaning on benches 2–7 at bias ≥ 0.5, and the supervisor arrow pointing to them labelled **"spread the load"**.
  3. The aux-loss gauge itself: a hand-drawn semicircular face with a swinging ink needle, live `aux` tag, and three hole-punched tick buttons `1.0` / `0.125` / `8.0` around the rim for the check.
  4. A Patrick Hand margin note beside the gauge: **"paper doesn't say if Mixtral used this"**, with a small asterisk pointing at the careful body sentence.

- **Avoid:** saying or implying Mixtral used an aux loss (or that it didn't); mixing up `f` (hard fraction routed) with `P` (mean full-softmax probability) or calling `P` the top-2 gates; showing all eight P entries as pinned values beyond `P0 = 0.125` and `P0 = 0.326`; changing counts at bias 0.25 (they stay `[6 × 8]`); reusing GPT-2's organ pipes, Llama's kiln/funnel, BERT's percolator, or 5.2's rain-gauge tubes (this is one semicircular dial gauge); tiny unlabelled dots at 280px; a bordered dashboard card; "Wrong" or a red X; emoji.

- **Implementation hints:** builder file `src/mixtral/chapters/lesson4/Ch4_1Balance.tsx`, CSS in `lesson4/lesson.css`. State: `{ bias: 0 | 0.25 | 0.5 | 0.75 | 1; showArrows: boolean; checkPick: '1.0' | '0.125' | '8.0' | null; checkSolved: boolean }`. Typed const `BIAS_STATES` (array or record keyed by bias) holding `{ counts, fLabel, p0?: number, aux }` exactly as the table above; keep a TS comment showing the formula `E * Σ f·P`. Shared kit imports: `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Py, MarginNote } from "../../../gpt2/kit/ui";`, `import { Slider } from "../../../components/Slider";`, `import { Toggle } from "../../../components/Toggle";`, `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";`, `import { MIXTRAL_8X7B } from "../../data";` only if you surface the config coef/default (otherwise omit), `./lesson.css`. Slider config: `id="mx4-bias"`, `label="bias toward expert 0"`, min 0, max 1, step 0.25, `minLabel="0"`, `maxLabel="1.0"`, and `valueText` set to the template `bias ${bias} toward expert 0`; add five stop buttons with `aria-pressed`. Toggle config: `id="mx4-arrows"`, `label="Show pull arrows"`, `offText="off"`, `onText="on"`, `checked={showArrows}`. Gauge as inline SVG (`role="img"`, `aria-label` e.g. "Aux loss gauge, current value 2.725 at bias 0.5") with overlay real `<button>` tick marks ≥44px, `aria-pressed={checkPick === label}`. Root `.mx4-1` with `container-type: inline-size`; all classes/keyframes prefixed `.mx4-` / `mx4-` (`mx4-bench`, `mx4-gauge`, `mx4-tick`, `@keyframes mx4-needle`, `mx4-seat`); animations/transitions only inside `@media (prefers-reduced-motion: no-preference)`; one `.mx4-live` `aria-live="polite"` region. Stable rough seeds: `mx4-1-benches`, `mx4-1-gauge`, `mx4-1-arrow`, `mx4-1-sheet`.

---

## 4.2 — Stack · "Attention, then the switchboard — twice."

- **Intro (one line, shown under the title):** A layer is shared GQA attention, then a routed expert block, each with RMSNorm and a residual add. Stack 2 or 32.

- **Why this, now:** We have both halves now — shared attention that mixes across seats, and a routed switchboard of eight experts that edits each row. A Mixtral layer is nothing more than those two halves stacked in pre-norm order, and the whole model is that one layer copied 2 times (Tiny) or 32 times (8x7B). Counting the pieces inside one layer explains where 255,296 and 46.7 billion come from.

- **Main visual:** Stage 608px wide, ~480px tall, drawn open on the page (no outer dashboard card): left (~330px) a two-storey **switch-house elevation**, right (~250px) a torn **parameter ledger** with the Tiny/Real toggle above it.
  - **The switch-house elevation:** a simple two-storey building cross-section in rough ink, roof hatch at top, floor line across the middle.
    - **Ground floor** sign: **"ground floor · shared"**. Holds chain nodes **1 `RMSNorm`**, **2 `GQA attention`**, **3 `Add`**.
    - **First floor** sign: **"first floor · routed"**. Holds chain nodes **4 `RMSNorm`**, **5 `Router + 2 experts`**, **6 `Add`**.
    - Each node is a real `<button>` (≥44px tall, ≥120px wide at 608px, `aria-pressed` for single selection, default node 1 `RMSNorm`), drawn as a little hardware box on the building's stair line. A pen-blue stream line enters at the bottom labelled **`x in (B, T, d)`**, passes floor by floor through the six nodes, and exits the roof labelled **`x out (B, T, d) → next layer`**.
    - Two pen-blue **add-back arrows** in all, one on each floor: each leaves its floor's entry point, runs up the side of the sublayer and returns into that floor's `Add` node, labelled **"add to stream"** (returning arrows, not a conveyor, not a loop back into the sublayer). A pencil bracket on the right edge spans the two arrows: **"2 residual adds per layer"**.
    - Inside node 5, a cutaway shows a tiny router hub with 8 numbered doors (`0`–`7`), 2 swung open, feeding two of eight expert benches; small tag **"2 of 8 SwiGLU experts"**.
    - **Selected-node note slot** directly under the house (body font, `aria-live` announced): displays the selected node's one-line job + shape. Exact strings (dims swap with the Tiny/Real toggle: d = 64 / 4,096; heads 4 Q / 2 KV / head_dim 16 or 32 Q / 8 KV / 128; router 64×8 or 4,096×8). A torn **inspection slip** is tucked under the house's front edge for the check (see Check yourself):
      - `RMSNorm` (1 and 4): "RMSNorm: divide each row by its RMS, keep direction, scale by gain. (B, T, d) → (B, T, d)."
      - `GQA attention` (2): "Shared causal GQA: 4 query heads read 2 KV heads (2 queries each). (B, T, d) → (B, T, d)."
      - `Add` (3): "Residual add: attention's edit lands on the untouched stream. (B, T, d) + (B, T, d) → (B, T, d)."
      - `Router + 2 experts` (5): "Router scores 8, keeps top 2, softmaxes them; 2 of 8 SwiGLU experts edit each row. (B, T, d) → (B, T, d)."
      - `Add` (6): "Residual add: the weighted expert edit lands on the stream. (B, T, d) + (B, T, d) → (B, T, d)."
      (For nodes 1 and 4 the job text is identical; selecting either names its position: prefix "before attention:" / "before experts:" inside the note slot.)
  - **Parameter ledger (right at 608px, below the house at narrower widths):** toggle at its top (`Toggle`, `offText="Tiny (2 layers)"`, `onText="Real (32 layers)"`, off = Tiny by default). A hand-ruled table on torn paper:

    | row | Tiny (2 layers) | Real (32 layers) |
    | --- | --- | --- |
    | shared / layer (attention + router + 2 norms) | `12,928` | `41,984,000` |
    | experts / layer (8 × SwiGLU) | `98,304` | `1,409,286,144` |
    | **layer total** | **`111,232`** | **`1,451,270,144`** |
    | layers (`×2` / `×32`) | `222,464` | `46,440,644,608` |
    | emb + untied head + final norm | `32,832` | `262,148,096` |
    | **model total** | **`255,296`** | **`46,702,792,704`** |

    A pencil stamp beside the roof hatch reads **"×2"** in Tiny mode and **"×32"** in Real mode (and repeats beside the layers row). Small caption under the ledger: **"attention, embeddings, norms shared · no biases · pre-norm"**.
  - **Motion / static reduced-motion pose:** under `prefers-reduced-motion: no-preference`, selecting a node fades a highlight-yellow ring onto it (≤150ms) and swapping Tiny/Real cross-fades the stamps and table values (≤200ms), no counting animation. **Static reduced-motion pose:** default fully drawn — `Tiny (2 layers)` active, node 1 `RMSNorm` selected with its job line visible, both add-back arrows drawn, ledger showing Tiny numbers, `×2` stamp; every selection and toggle swaps instantly with identical text and numbers.
  - **480px:** house full width (~440px wide, still two storeys side by side internally); ledger below full width in two columns (row labels left, Tiny/Real values side by side using the same table, with the active column emphasised in ink and the inactive in pencil); check slip beneath.
  - **350px:** house elevation full width with nodes as full-width chip-buttons along each floor's line; ledger below with rows wrapping; toggle full width above ledger; check slip below.
  - **280px:** nodes stack one per row full width, grouped under **"ground floor · shared"** and **"first floor · routed"** headers; add-back arrows become short side ticks labelled **"add to stream"** on the right; ledger rows wrap label above values; active mode values only plus the pencil ×2/×32 stamp (table shows the active mode's column with the other mode reachable by toggle — no horizontal overflow); check slip full width with three options stacked. The Python `CodeBlock` may scroll horizontally; nothing else overflows.

- **Interaction:**
  - **Initial state:** `activeNode = 'norm1'` (RMSNorm, guard one), `real = false` (Tiny), note slot shows the node 1 job line, ledger shows Tiny numbers, `×2` stamp; check unanswered.
  - **Controls:**
    1. **Six chain-node buttons** (real `<button>`s, `aria-pressed={activeNode === id}`, single selection, ≥44px tall): selecting updates the highlight, the note slot's one-line job + shape, and announces via live region. Keyboard: Tab through in chain order 1→6, Enter/Space selects.
    2. **Tiny / Real toggle** (`Toggle`, offText **"Tiny (2 layers)"**, onText **"Real (32 layers)"**): switches the ledger values, the `×2` / `×32` stamps, the `d`/head/router dimensions in the note slot, and announcements. Keyboard: native button toggle (Enter/Space); tap native.
    3. **Inspection-slip tick buttons** (check): see Check yourself.
  - **State transitions:** `activeNode` and `real` are independent; check picks are independent of both. Note slot strings derive from `NODE_JOB[activeNode]` + `DIMS[real ? 'real' : 'tiny']`.
  - **Exact live announcements (one `aria-live="polite"` region, `.mx4-live`):**
    - Node selected: `"Node 3, Add: residual add: attention's edit lands on the untouched stream. Shape (B, T, d) + (B, T, d) → (B, T, d)."` (same pattern for every node, using the exact job line from the note slot above).
    - Toggle to Real: `"Real Mixtral: shared 41,984,000 and experts 1,409,286,144 per layer; layer 1,451,270,144; ×32 = 46,440,644,608; total 46,702,792,704."`
    - Toggle to Tiny: `"Tiny Mixtral: shared 12,928 and experts 98,304 per layer; layer 111,232; ×2 = 222,464; total 255,296."`
    - Check feedback: exact nudges/reveal below.
  - **Keyboard and tap fallbacks:** all nodes, toggle and check ticks are real buttons; no hover-only details; shapes and counts are text; focus rings from the shell.
  - **Reduced motion:** instant highlight and swap, no fades or counting.

- **Copy:**
  - Intro: *"A layer is shared GQA attention, then a routed expert block, each with RMSNorm and a residual add. Stack 2 or 32."*
  - Paragraph 1 (body, above the house): *"Every layer runs the same two stops: a shared attention room on the ground floor, a routed expert room above it. Each stop reads a normalised copy, writes an edit, and adds that edit back to the stream."*
  - Paragraph 2 (body, under the ledger above the check slip): *"Attention, embeddings and norms stay shared; the eight experts hold 96.6% of the real weights. Tiny stacks 2 layers; Mixtral 8x7B stacks 32."*
  - Labels and readouts: **"ground floor · shared"**, **"first floor · routed"**, node numerals **`1`–`6`**, **`RMSNorm`**, **`GQA attention`**, **`Add`**, **`Router + 2 experts`**, **"2 of 8 SwiGLU experts"**, **`x in (B, T, d)`**, **`x out (B, T, d) → next layer`**, **"add to stream"**, **"2 residual adds per layer"**, **"Tiny (2 layers)"**, **"Real (32 layers)"**, **"×2"**, **"×32"**, ledger row labels **"shared / layer"**, **"experts / layer"**, **"layer total"**, **"layers"**, **"emb + untied head + final norm"**, **"model total"**, **"attention, embeddings, norms shared · no biases · pre-norm"**, **"RMSNorms per layer"** on the inspection slip.
  - Node job + shape strings (exact, in the note slot):
    - Node 1 / 4: "before attention: RMSNorm: divide each row by its RMS, keep direction, scale by gain. (B, T, d) → (B, T, d)." / "before experts: RMSNorm: divide each row by its RMS, keep direction, scale by gain. (B, T, d) → (B, T, d)."
    - Node 2: "GQA attention: shared causal GQA: 4 query heads read 2 KV heads (2 queries each). (B, T, d) → (B, T, d)." (Real: "32 query heads read 8 KV heads (4 queries each)".)
    - Node 3: "Add: residual add: attention's edit lands on the untouched stream. (B, T, d) + (B, T, d) → (B, T, d)."
    - Node 5: "Router + 2 experts: router scores 8, keeps top 2, softmaxes them; 2 of 8 SwiGLU experts edit each row. (B, T, d) → (B, T, d)." (Real dims noted in labels: "router 4,096×8", Tiny "router 64×8".)
    - Node 6: "Add: residual add: the weighted expert edit lands on the stream. (B, T, d) + (B, T, d) → (B, T, d)."
  - Caption / bridge at the end: *"Next: walk a prompt up both floors."*
  - **Prose count:** 90 words (intro 22 + paragraph 1 38 + paragraph 2 23 + bridge 7), excluding labels, node job strings, ledger values, announcements, check copy, code and feedback strings.

- **Check yourself:**
  - **Format:** switch-house inspection blanks, not a quiz card: a torn inspection slip is tucked under the elevation's front edge reading **"RMSNorms per layer: ____"** with three pencil-tick option buttons beneath it: **`2 per layer (+ 1 final)`**, **`1 per layer`**, **`8 per layer`** (real `<button>`s, ≥44px tall, `aria-pressed` on the pick). Tick one to fill the blank.
  - **Exact prompt (hand-lettered above the slip):** **"How many RMSNorms sit inside one Mixtral layer?"**
  - **Options / answer:** **`2 per layer (+ 1 final)`** (correct) / **`1 per layer`** / **`8 per layer`**.
  - **Nudge on `1 per layer`:** "One guards attention and one guards the expert block."
  - **Nudge on `8 per layer`:** "The 8 experts share the sublayer's norm; they don't each get one."
  - **Reveal on `2 per layer (+ 1 final)` (aria-live, polite):** "2 per layer — one before GQA attention, one before the routed expert block — plus 1 final norm before the untied head." The blank fills with `2 per layer (+ 1 final)` and a mint drawn tick lands beside it.
  - **Keyboard / tap / retries:** the three options are real buttons in DOM order, ≥44×44px (stacked full width at 280px), Enter/Space/tap selects; a miss fills the blank with the picked text and shows only that nudge in the shared live region, all options stay live; picking another replaces both; correct fills the blank with the right text, stamps the tick and keeps the reveal. Never a red X, colour-only state, or the word "Wrong"; retries are free.

- **Python snippet:** S4.2 `stack.py` — tested with `python3` (pure Python arithmetic, no NumPy needed); expected output:
  ```text
  tiny shared/expert/layer/total: (12928, 98304, 111232, 255296)
  real per-layer shared: 41984000
  real experts total (32 layers): 45097156608
  real layer total: 1451270144 | real model total: 46702792704
  ```
  ```python
  def parts(d, h, L, V, nq, nkv):
      attn = d * d + 2 * d * nkv * (d // nq) + d * d   # Q, K, V, O (no bias)
      shared = attn + d * 8 + 2 * d                    # attention + router + 2 norms
      experts = 8 * 3 * d * h                          # 8 SwiGLU experts, per layer
      layer = shared + experts
      return shared, experts, layer, 2 * V * d + d + L * layer

  tiny = parts(64, 64, 2, 256, 4, 2)
  real = parts(4096, 14336, 32, 32000, 32, 8)
  print("tiny shared/expert/layer/total:", tiny)
  print("real per-layer shared:", real[0])
  print("real experts total (32 layers):", real[1] * 32)
  print("real layer total:", real[2], "| real model total:", real[3])
  ```
  - Point at: **`attn = d * d + 2 * d * nkv * (d // nq) + d * d`** (Q and O are `d×d`; K and V are `d × (nkv·head_dim)` with `head_dim = d // nq`, no biases), **`shared = attn + d * 8 + 2 * d`** (attention + router `d × E` with `E = 8` + 2 RMSNorm gains), **`experts = 8 * 3 * d * h`** (8 SwiGLU experts × gate, up, down), and **`2 * V * d + d + L * layer`** (tied-to-nothing: `emb` plus untied head plus one final norm, then the stack). Show the tested output in the `CodeBlock` `output` prop.

- **Numbers:**
  - Tiny: `d = 64`, `h = 64`, `L = 2`, `V = 256`, `nq = 4`, `nkv = 2`, `head_dim = 16`; attention Q 4,096 + K 2,048 + V 2,048 + O 4,096 = 12,288; router 64 × 8 = 512; 2 norms 2 × 64 = 128; shared 12,928; one expert 3 × 64 × 64 = 12,288; 8 experts 98,304; layer 111,232; 2 layers 222,464; emb 256 × 64 = 16,384 + untied head 16,384 + final norm 64 = 32,832; total 255,296 [BRIEF canon; `stack.py` output verified].
  - Real: `d = 4,096`, `h = 14,336`, `L = 32`, `V = 32,000`, `nq = 32`, `nkv = 8`, `head_dim = 128`; attention Q 16,777,216 + K 4,194,304 + V 4,194,304 + O 16,777,216 = 41,943,040; router 4,096 × 8 = 32,768; norms 2 × 4,096 = 8,192; shared 41,984,000; one expert 3 × 4,096 × 14,336 = 176,160,768; 8 experts 1,409,286,144; layer 1,451,270,144; 32 layers 46,440,644,608; emb 131,072,000 + untied head 131,072,000 + final norm 4,096 = 262,148,096; total 46,702,792,704 [BRIEF canon; `stack.py` output verified].
  - Experts' share of real weights: 45,097,156,608 = 96.6% of 46,702,792,704 [BRIEF canon]; non-expert weights 1,605,636,096 [BRIEF canon].
  - Architecture provenance: HF `config.json` hidden_size 4096, intermediate_size 14336, num_hidden_layers 32, num_attention_heads 32, num_key_value_heads 8, vocab_size 32000, num_local_experts 8, num_experts_per_tok 2, tie_word_embeddings false, rms_norm_eps 1e-5, hidden_act silu; paper arXiv 2401.04088v1 (Table 1, same architecture as Mistral 7B with each layer's FFN replaced by 8 SwiGLU experts; attention, embeddings, norms shared); two RMSNorms per layer + one final norm, pre-norm only, no biases [BRIEF canon].
  - Check options: `2 per layer (+ 1 final)` correct; `1 per layer` and `8 per layer` are distractors [BRIEF frozen check].

- **Hand-drawn details:**
  1. A pencil bracket spanning the two pen-blue **"add to stream"** return arrows on the right edge of the house, labelled **"2 residual adds per layer"**.
  2. Circular pencil stamps **"×2"** / **"×32"** beside the roof hatch (and next to the layers row), swapping when the Tiny/Real toggle flips.
  3. A cutaway on the first floor: a little router hub with eight numbered doors, two swung open onto expert benches, tagged **"2 of 8 SwiGLU experts"**.
  4. A torn inspection slip wedged under the building's front edge with the blank **"RMSNorms per layer: ____"** in mono and hand-drawn pencil ticks beside the three options.

- **Avoid:** postcard/bypass conveyor belts; climbing rope or hose props; BERT's book press; post-LN ordering (RMSNorm sits before each sublayer here, never after the add); drawing one router for the whole stack (each layer has its own router); implying experts each have their own norm; showing 32 layers as 32 drawn boxes (use the ×32 stamp and ledger row); GPT-2's drawer tower or its dial-a-config bench from 6.2; a bordered dashboard card or box-inside-box; "Wrong" or a red X; emoji.

- **Implementation hints:** builder file `src/mixtral/chapters/lesson4/Ch4_2Stack.tsx`, CSS in `lesson4/lesson.css`. State: `{ activeNode: 'norm1' | 'attn' | 'add1' | 'norm2' | 'experts' | 'add2'; real: boolean; checkPick: 'two' | 'one' | 'eight' | null; checkSolved: boolean }`. Typed constants: `NODES` (id, label, floor, job, shape), `LEDGER` (rows for tiny and real), `DIMS` (tiny/real variants for the GQA and router job strings). Derive the ledger from a small `parts()` pure function mirroring S4.2, or verify the literal constants against `TINY`/`MIXTRAL_8X7B`; import `{ TINY, MIXTRAL_8X7B }` from `../../data` where used. Shared kit imports: `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Py, ShapeTag, MarginNote } from "../../../gpt2/kit/ui";`, `import { Toggle } from "../../../components/Toggle";`, `import { roughLine, roughRect, roughArrow } from "../../../lib/rough";`, `./lesson.css`. Toggle usage: `<Toggle offText="Tiny (2 layers)" onText="Real (32 layers)" checked={real} ... />`. Root `.mx4-2` with `container-type: inline-size`; all classes/keyframes prefixed `.mx4-` / `mx4-` (`mx4-house`, `mx4-node`, `mx4-ledger`, `mx4-slip`, `@keyframes mx4-node-ring`); animations only under `@media (prefers-reduced-motion: no-preference)`; one `.mx4-live` `aria-live="polite"` region. Stable rough seeds: `mx4-2-house`, `mx4-2-arrow-1`, `mx4-2-arrow-2`, `mx4-2-door`, `mx4-2-slip`. No Slider, no timers.

---

## 4.3 — Dry Run · "A prompt takes the back stairs."

- **Intro (one line, shown under the title):** Follow six tokens through Tiny Mixtral: two experts per token per layer, ending in the canonical next-token odds.

- **Why this, now:** We have routed, balanced and stacked. Now we walk one prompt all the way through Tiny Mixtral — six seats, two layers, two expert doors per token per layer — and arrive at the six next-token odds that Lesson 5 will score with cross-entropy. The stairs keep the two layers separate so it is obvious that each floor has its own eight experts and its own weights.

- **Main visual:** Stage 608px wide, ~540px tall, drawn open on the page (no outer card): left (~340px) the **back staircase** with the **odds board** at the top; right (~248px) the **route table**; the Step/Reset controls sit between the prompt strip and the staircase.
  - **Prompt strip (top left):** the prompt **`"the train pulled into the"`** in mono on a taped slip, with the note **"slices shown whole · add_bos_token true"** and margin note **"5 pieces + <s> = 6 seats"**.
  - **The back staircase:** a narrow hand-drawn stair flight rising left→right through two landings/floors, with six token-seat steps. Each seat is a real `<button>` (token landing, ≥44px tall, `aria-pressed={selectedToken === i}`) labelled with the token and seat number:
    - seat 0: `<s>` (BOS) · seat 1: `▁the` · seat 2: `▁train` · seat 3: `▁pulled` · seat 4: `▁into` · seat 5: `▁the`.
    Each seat has two floors of doors beside the flight (floor 1 = **Layer 1**, floor 2 = **Layer 2**), each floor drawn as 8 small numbered doors `0`–`7` with **2 open** per token (open door = highlight-yellow doorway + ink numeral + gate value beside it; closed doors = faint pencil outlines). The selected token's two floors light up immediately; other tokens' door rows show closed doors until the Step button reveals that floor for everyone.
    - Route table content (fixed; each floor lists `[lane 1 expert, lane 2 expert]` with gates `g1 / g2`):
      - `<s>` (seat 0): floor 1 `[0, 2]` gates `0.62 / 0.38`; floor 2 `[5, 1]` gates `0.57 / 0.43`
      - `▁the` (seat 1): floor 1 `[4, 6]` gates `0.66 / 0.34`; floor 2 `[2, 0]` gates `0.58 / 0.42`
      - `▁train` (seat 2): floor 1 `[1, 3]` gates `0.71 / 0.29`; floor 2 `[6, 4]` gates `0.55 / 0.45`
      - `▁pulled` (seat 3): floor 1 `[7, 5]` gates `0.61 / 0.39`; floor 2 `[7, 5]` gates `0.53 / 0.47`
      - `▁into` (seat 4): floor 1 `[2, 4]` gates `0.68 / 0.32`; floor 2 `[3, 1]` gates `0.60 / 0.40`
      - `▁the` (seat 5): floor 1 `[0, 6]` gates `0.59 / 0.41`; floor 2 `[4, 2]` gates `0.64 / 0.36`
  - **The next-token odds board (top of the stairs):** under a paper flap labelled **"next-token odds · press Step"** until stage 3, then lifted to show 6 horizontal bars (bar length ∝ probability, max = 100% for the top bar), each with candidate token in quotes, numeric probability and the bar as a real `<button>` (≥44px tall, `aria-pressed={selectedCandidate === i}`): `" station"` **0.442** (top, with hand-drawn star + "top" tag + highlight swipe), `" harbor"` 0.243, `" tunnel"` 0.147, `" siding"` 0.089, `" bridge"` 0.054, `" clouds"` 0.024. Tapping a bar announces candidate + probability and marks it selected.
  - **Controls (above the staircase, below the prompt strip):** **`Step`** button and **`Reset`** button (real `<button>`s, ≥44px tall). Stage label (hand-lettered) names the current floor: stage 0 **"Landings loaded"**, stage 1 **"Layer 1: first doors open"**, stage 2 **"Layer 2: second doors open"**, stage 3 **"Top landing: six odds"**. A token detail line under the stairs shows the selected token's two floors and gates in words, e.g. **"`▁pulled`: floor 1 experts 7 and 5, gates 0.61/0.39 · floor 2 experts 7 and 5, gates 0.53/0.47"**, or the prompt **"Tap a token, or press Step."** when none is selected.
  - **Route table (right at 608px):** a taped torn sheet headed **"route table · 6 tokens · 24 expert visits"** listing the six tokens' floor 1 and floor 2 pairs and gates in two columns; the selected token's row is underlined in pen-blue and echoed on the stairs. All six rows are always readable in the table (reference), including before stepping. Each gate pair sums to 1.00.
  - **Motion / static reduced-motion pose:** under `prefers-reduced-motion: no-preference`, Step reveals doors and the lifted odds flap with a stagger ≤300ms (door open + bar grow via opacity/transform), and tapping a token lights its doors with a ≤200ms fade; no autoplay and no timers. **Static reduced-motion pose:** stage 0 default drawn completely — all six landings, closed doors with `8 doors · 2 open per token` tag, closed odds flap, full route table readable, prompt strip, detail line **"Tap a token, or press Step."**; pressing Step jumps straight to stages 1/2/3 with identical values, and token/odds selection swaps instantly.
  - **480px:** staircase full width on top, odds board directly below it (still horizontal bars full width), route table below in full width; controls above stairs.
  - **350px:** token columns/landings wrap 3 × 2 above the flights; each token's two floors shown as compact row of 8 door chips; odds board bars 100% width with numbers; route table below.
  - **280px:** six token buttons stack vertically (full-width, token + seat + floor 1/floor 2 pair mini-tags); Step and Reset sit side by side full width (≥44px tall); the selected token's two floors and gates show in the detail panel directly below; odds board stays 100% width with numeric probabilities always printed; route table becomes six stacked rows; doors are numeric chips, never unlabelled dots. Only the Python `CodeBlock` scrolls horizontally.

- **Interaction:**
  - **Initial state:** `stage = 0`, `selectedToken = null`, `selectedCandidate = null`, check unanswered (`checkSolved = false`, `feedback = ""`). Landings visible, all doors closed (no token selected), odds flap closed, stage label **"Landings loaded"**, detail line **"Tap a token, or press Step."**
  - **Controls:**
    1. **`Step` button** (real `<button>`): advances `stage` 0 → 1 → 2 → 3. Stage 1 opens floor 1 (Layer 1) doors for all six tokens (12 doors open on Layer 1) and updates stage label to **"Layer 1: first doors open"**; stage 2 opens floor 2 doors for all six tokens (12 doors open on Layer 2) and label **"Layer 2: second doors open"**; stage 3 lifts the odds flap showing all six bars and label **"Top landing: six odds"**. At stage 3 the button is disabled with `aria-disabled="true"` (or pressing is a no-op; keep it visibly at rest) — Reset remains available. Keyboard Enter/Space/tap.
    2. **`Reset` button**: returns `stage = 0`, clears `selectedToken`, `selectedCandidate`, `checkSolved` and `feedback` (closes flap and doors again; route table values remain readable; all six tokens remain live for retries).
    3. **Token landing buttons** (6 real `<button>`s, `aria-pressed`, ≥44px tall): tapping selects the token (tap again keeps it selected; tapping another moves selection), lights its two floors' doors and gates on both layers, highlights its route-table row, updates the token detail line, and announces. The token stays selected across stages. **These same six buttons are the check targets** (see Check yourself): any tap on a token also submits/updates the check feedback.
    4. **Odds bar buttons** (6 real `<button>`s, available once stage 3 has lifted the flap; ≥44px tall, `aria-pressed`): tapping selects the candidate, highlights the bar, and announces candidate + probability. Top bar keeps its star and "top" tag regardless of selection.
  - **State transitions:** `stage` gates which doors/flap are open *for all tokens*; token selection opens the selected token's doors at any stage. Odds bars are focusable only when stage 3 (use `disabled` or hidden until flap lifts; when stage < 3 render the closed flap as static text, not buttons). Reset from any state goes to initial.
  - **Exact live announcements (one `aria-live="polite"` region, `.mx4-live`):**
    - Token select (example): `"▁pulled: floor 1 experts 7 and 5, 0.61/0.39; floor 2 experts 7 and 5, 0.53/0.47."` (general template: `"{token}: floor 1 experts {a} and {b}, {g1}/{g2}; floor 2 experts {c} and {d}, {g3}/{g4}."`)
    - Step 0→1: `"Layer 1: six tokens, twelve expert doors open."` Step 1→2: `"Layer 2: six tokens, twelve expert doors open."` Step 2→3: `Next-token odds open: " station" leads at 0.442.`
    - Reset: `"Back to the landings."`
    - Odds bar tap: `" station": probability 0.442.` (same template for every candidate, keeping the leading space inside the quotes).
    - Check feedback: exact nudges/reveal below.
  - **Keyboard and tap fallbacks:** all six tokens, Step, Reset and six odds bars are real `<button>`s in DOM order; no hover-only data; doors, gates and bars always have numeric labels; focus rings from the shell.
  - **Reduced motion:** Step and selections reveal instantly with no stagger or bar growth.

- **Copy:**
  - Intro: *"Follow six tokens through Tiny Mixtral: two experts per token per layer, ending in the canonical next-token odds."*
  - Paragraph 1 (body, above the staircase below the prompt strip): *"Six seats: `<s>` at seat 0, then five word pieces. Each token climbs both Tiny layers alone. On every floor it opens two of eight expert doors and blends their edits."*
  - Paragraph 2 (body, under the staircase / beside the route table): *"Each floor has its own eight experts and its own weights. After the second landing, the last token's row becomes six next-token odds — `" station"` on top at 0.442."*
  - Labels and readouts: prompt **`"the train pulled into the"`**, token labels **`<s>`**, **`▁the`**, **`▁train`**, **`▁pulled`**, **`▁into`**, **`▁the`** with seat numerals **`0`–`5`**, **"Layer 1"**, **"Layer 2"**, **"8 doors · 2 open per token"**, **"slices shown whole · add_bos_token true"**, **"5 pieces + <s> = 6 seats"** (margin note), **`Step`**, **`Reset`**, stage labels **"Landings loaded"** / **"Layer 1: first doors open"** / **"Layer 2: second doors open"** / **"Top landing: six odds"**, **"next-token odds"**, **"next-token odds · press Step"** (closed flap), **"top"**, candidate labels **`" station"`**, **`" harbor"`**, **`" tunnel"`**, **`" siding"`**, **`" bridge"`**, **`" clouds"`**, probabilities **`0.442`**, **`0.243`**, **`0.147`**, **`0.089`**, **`0.054`**, **`0.024`**, **"route table · 6 tokens · 24 expert visits"**, column headers **"floor 1"** / **"floor 2"** / **"gates"**, detail line **"Tap a token, or press Step."**, **"24 expert visits"** (stamp), **"6 seats · 2 layers · 2 experts"**.
  - Caption / bridge at the end: *"Next: send blame back down the stairs."*
  - **Prose count:** 86 words (intro 18 + paragraph 1 31 + paragraph 2 30 + bridge 7), counted as whitespace tokens including the spaced dash and the quoted leading space; excluding labels, route table values, stage labels, announcements, check copy, code and feedback strings.

- **Check yourself:**
  - **Format:** find-the-repeat token on the stairs — not a quiz card: the prompt sits in body font at the foot of the staircase, and the six token landing buttons themselves are the answer buttons. Tapping one both lights its two floors and submits it as the answer; feedback appears in the shared live region under the prompt.
  - **Exact prompt (body font, at the foot of the stairs):** **"Tap the one token whose expert pair repeats on both floors."**
  - **Options / answer:** the six landing buttons `<s>` (0), `▁the` (1), `▁train` (2), `▁pulled` (3), `▁into` (4), `▁the` (5); **correct = `▁pulled` (index 3)**, the only token keeping pair {5,7} on both floors.
  - **Nudges (gentle, specific):**
    - `<s>`: "`<s>` picks {0,2} then {5,1} — no match."
    - `▁the` (either seat 1 or seat 5): "Each `▁the` changes pairs between floors." (Seat 1: {4,6} → {2,0}; seat 5: {0,6} → {4,2}.)
    - `▁train`: "{1,3} on floor 1, {6,4} on floor 2."
    - `▁into`: "{2,4} then {3,1}."
  - **Reveal on `▁pulled` (aria-live, polite):** "`▁pulled` keeps expert pair {5,7} on both floors (gates 0.61/0.39 then 0.53/0.47). Same pair, different layer weights." A pencil circle draws around `{5,7}` on both floors of `▁pulled` and a mint tick lands beside its landing.
  - **Keyboard / tap / retries:** all six token buttons are real `<button>`s (≥44px tall, full width at 280px), Tab in seat order 0→5, Enter/Space/tap selects and submits; a miss shows only that token's nudge and leaves all six live (token selection still lights its floors so the nudge can be checked visually); picking another replaces the feedback; correct sets `checkSolved = true`, draws the circles/tick and keeps the reveal — later taps still select and light tokens but keep the reveal. Step never clears or locks the check state; Reset clears `checkSolved` and `feedback` and returns selection to null, leaving all six tokens live for retries. Never a red X, colour-only state, or the word "Wrong"; retries are free.

- **Python snippet:** S4.3 `dry_run.py` — tested with `python3` + NumPy 2.5.4; expected output:
  ```text
  [0.442, 0.243, 0.147, 0.089, 0.054, 0.024]
  ' station' p = 0.442
  ```
  ```python
  import numpy as np

  cands = [" station", " harbor", " tunnel", " siding", " bridge", " clouds"]
  logits = np.array([3.1, 2.5, 2.0, 1.5, 1.0, 0.2])
  e = np.exp(logits - logits.max())        # subtract max for stability
  probs = e / e.sum()                      # six odds, summing to 1
  print(np.round(probs, 3).tolist())
  print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))
  ```
  - Point at: **`e = np.exp(logits - logits.max())`** (subtracting the max keeps the exponentials stable without changing the ratios) and **`print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))`** (`argmax` picks the top candidate; `repr` makes the leading space in `' station'` visible). Show the tested output in the `CodeBlock` `output` prop.

- **Numbers:**
  - Prompt `"the train pulled into the"` and six seats = `<s>` (seat 0, BOS) + `▁the`, `▁train`, `▁pulled`, `▁into`, `▁the`; tokenization is illustrative word-level, not real 32k token ids; real tokenizer has `add_bos_token: true`, `add_eos_token: false` (prompt starts with `<s>`, stops on `</s>`); slices shown whole for readability [BRIEF canon].
  - Fixed route table (typed const, canon from BRIEF): `<s>` [0,2] 0.62/0.38 → [5,1] 0.57/0.43; `▁the`(1) [4,6] 0.66/0.34 → [2,0] 0.58/0.42; `▁train` [1,3] 0.71/0.29 → [6,4] 0.55/0.45; `▁pulled` [7,5] 0.61/0.39 → [7,5] 0.53/0.47; `▁into` [2,4] 0.68/0.32 → [3,1] 0.60/0.40; `▁the`(5) [0,6] 0.59/0.41 → [4,2] 0.64/0.36. Every gate pair sums to 1.00 (verified); 6 tokens × 2 layers × 2 experts = 24 expert visits; exactly one token (`▁pulled`, index 3) repeats the same pair {5,7} across floors. The `<s>` floor-1 row matches canonical `ROUTER.top` `[0, 2]` and `ROUTER.gates` `[0.622, 0.378]` rounded to 2 dp (`0.62 / 0.38`); all gates display the fixed 2-dp canon values from BRIEF (do not invent extra decimals) [BRIEF frozen route table; sums verified].
  - Canonical next-token table (`CANONICAL` from `src/mixtral/data.ts`): candidates `[" station", " harbor", " tunnel", " siding", " bridge", " clouds"]`; logits `[3.1, 2.5, 2.0, 1.5, 1.0, 0.2]`; 3-dp probs `[0.442, 0.243, 0.147, 0.089, 0.054, 0.024]` (display sums to 0.999 from rounding; use `softmaxAt(1)` for exact sums); full precision `[0.44227066, 0.24272328, 0.14721911, 0.08929291, 0.05415889, 0.02433516]`; target `" station"` (index 0); cross-entropy loss 0.816, perplexity 2.26 (carried into Lesson 5) [BRIEF canon; `dry_run.py` output verified].
  - Tiny model facts behind the walk: 2 layers, 8 experts per layer, top-2, d_model 64, block 64 [TINY / config]; no `tinyRun.json` values are used or imported in this chapter.

- **Hand-drawn details:**
  1. Pencil arrows from each landing's two open doors to small numbered expert chips (0–7) drawn alongside the flight, with the gate value written on each arrow.
  2. A pencil circle around `{5,7}` on both floors of `▁pulled` (drawn only on the check reveal, so the answer isn't given away) plus a mint tick by its landing.
  3. A hand-drawn star and highlight-yellow swipe on the `" station"` odds bar, with **"top"** written above it and the numeric probability printed at the bar's end (never bar length alone).
  4. An ink tally stamp **"24 expert visits"** (6 tokens × 2 layers × 2 experts) in the margin, and a Patrick Hand note **"5 pieces + <s> = 6 seats"**.

- **Avoid:** control-room dashboards, gauges, snake tracks, microphones, cue strips, theatre/proof-press props; reusing 5.3's station arrival board, platform lamps or unrolled banner; implying the same expert pair shares weights across layers (weights differ per layer); showing full-8 softmax as gates; printing `" station"` without clear quoting of its leading space; autoplay on Step; hiding numeric values behind bar length or hover; unlabelled tiny dots for doors at 280px; importing `tinyRun.json` or inventing lab numbers; "Wrong" or a red X; emoji.

- **Implementation hints:** builder file `src/mixtral/chapters/lesson4/Ch4_3DryRun.tsx`, CSS in `lesson4/lesson.css`, optional local helpers in `lesson4/parts.tsx`. State: `{ stage: 0 | 1 | 2 | 3; selectedToken: number | null; selectedCandidate: number | null; checkSolved: boolean; feedback: string }`. Typed const `ROUTES` with six entries `{ token, seat, floors: [{ experts: [a, b], gates: [g1, g2] }, { experts: [c, d], gates: [g3, g4] }] }` exactly matching the table above; derive or assert the `<s>` (seat 0) floor-1 entry against `ROUTER.top` and `ROUTER.gates` (2 dp `0.62`/`0.38`), never retyping canonical router values; key rows and buttons by `seat` (`▁the` repeats at seats 1 and 5); helper `samePair(p1, p2)` compares the two sorted expert pairs. Odds: import `{ PROMPT, CANONICAL, ROUTER, softmaxAt }` from `../../data` (add `softmax` only if you recompute odds from `CANONICAL.logits`); render `CANONICAL.tokens` (keep leading space, wrap in quotes) and `CANONICAL.probs` for the 3-dp labels; bar width uses `prob / max(prob)` (or `CANONICAL.probs[i] / CANONICAL.probs[0]`), numbers always printed. Shared kit imports: `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Py, MarginNote, ShapeTag } from "../../../gpt2/kit/ui";`, `import { roughLine, roughRect, roughArrow } from "../../../lib/rough";`, `./lesson.css`. No Slider/Toggle/timers/`usePrefersReducedMotion` needed (no autoplay; Step is manual). Root `.mx4-3` with `container-type: inline-size`; all classes/keyframes prefixed `.mx4-` / `mx4-` (`mx4-stairs`, `mx4-seat`, `mx4-door`, `mx4-odds`, `mx4-bar`, `mx4-route`, `@keyframes mx4-door-open`, `mx4-bar-grow`); animations only inside `@media (prefers-reduced-motion: no-preference)`; one `.mx4-live` `aria-live="polite"` region for announcements and check feedback; odds bars real buttons with `aria-pressed`; keep `selectedToken` across stages; close the odds flap (static text, no bar buttons) for `stage < 3`. Stable rough seeds: `mx4-3-stairs`, `mx4-3-board`, `mx4-3-route`, `mx4-3-circle`.

---

## Lesson 4 verification checklist (for builders and lead)

- Metadata: lesson title `Dispatch, balance, stack`, tab `Load & stack`, promise and all four chapter headings/tabs/intros match `BRIEF.md` character-for-character; backticks in chapter 1.1's intro are the only literal-markdown exception (not this lesson).
- Snippets: S4.0 `dispatch.py`, S4.1 `balance.py`, S4.2 `stack.py`, S4.3 `dry_run.py` were each run verbatim with `python3` + NumPy 2.5.4; outputs pasted exactly (including `stuck:    3.703` spacing and `' station' p = 0.442`); strip the 2-space Markdown list indentation before passing `code`/`output` to `CodeBlock`.
- Prose counts: 4.0 = 83, 4.1 = 97, 4.2 = 90, 4.3 = 86 (all ≤ 110).
- Checks: 4.0 tap busiest basket → expert 0 (5); 4.1 aux-gauge tick → 1.0; 4.2 inspection blank → 2 per layer (+ 1 final); 4.3 repeat token on stairs → `▁pulled` (index 3). Every miss has a gentle specific nudge; retries open; check prompts are body font (handwritten labels stay ≤10 words); aria-live polite; ≥44px targets; no "Wrong" or red X.
- Complete copy throughout (no placeholders), no emoji; no box-inside-box; all CSS scoped `.mx4-`; every animation under `@media (prefers-reduced-motion: no-preference)` with static pose defined outside; no JS timers/autoplay in this lesson.
