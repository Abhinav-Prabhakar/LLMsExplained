# Lesson 3 — Attention, written out  (tab: "Attention")

**Promise:** Each token asks a question, posts a label, shares its page — and may only look left.

**Story:** Attention is the one place where tokens talk to each other. Each token first writes three projections of itself — a search slip (`q`), a spine label (`k`) and a page of contents (`v`). Then comes the rule that makes GPT-2 a writer rather than a crossword solver: no token may read a word that comes after it, so a folding screen hides the future and softmax shares out one whole look among the words that remain. Because 64 numbers make a crowded conversation, each vector is sliced into four heads of 16 that follow different habits in parallel, then concatenated and mixed through `c_proj`. The lesson ends by reading the actual 20-line NumPy function line by line, running a fixed `(2, 5, 64)` self-check, and planting three bugs that the shape and row-sum checks cannot catch.

**Visual world:** A quiet library desk in the shared notebook palette: paper `#FBF7EE`, paper-2 `#F4EEE0`, ink `#23201C`, pencil `#6E675E`, highlighter `#F6D64A`, mint `#BFE3C6`. The props are library stationery: a pale-blue search slip (`q`, pen-blue `#2F5D8C` on `#DCE8F4`), a pale-red spine label (`k`, marker-red `#C8462F` on `#F7DFD8`) and a pale-mint page of contents (`v`, library green `#3F7A55` on `#DFF0E2`). The next room adds a wooden folding room-divider screen with a staircase edge, then four brass reading lamps on one rail (Head A yellow `#F6D64A`, Head B pink `#F4A3B8`, Head C blue `#8EC5E8`, Head D violet `#C2B0E6`). The last page is a ruled Python code slip with a fold-out schematic taped to it on two hinges. One toy sentence runs through 3.0–3.2: six word-cards standing in for token ids — the₀ cat₁ sat₂ on₃ the₄ mat₅ (`T = 6`). Tiny GPT-2 numbers throughout: `C = 64`, `nh = 4`, `head_dim = 16`; learned weights are fixed lab numbers (NumPy seeds 11 and 0), while shapes and row sums are real.

**Code thread:** `content/lesson3.ts` stores the six tokens and every verified table (3.0 seed-11 preview arrays and 6 × 6 raw dot products; 3.1 raw and masked grids; 3.2 four scaled-score grids and weight grids; 3.3 seed-0 self-check numbers and the three buggy variants). Four runnable snippets (NumPy + stdlib only): `qkv.py` (splitting `c_attn` into `wq`, `wk`, `wv`), `masked_softmax.py` (scale, causal mask, softmax), `four_heads.py` (head loop, concat, `c_proj`) and `attention.py`, which carries forward the function `attention(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b) -> (out, w)` with `nh = 4`. Lesson 4 calls it as `out, _ = attention(ln_1(x), ...)`. Names are locked to GPT-2: `ln_1`, `c_attn` (64 → 192, split into `wq/wk/wv` only as its three slices), `c_proj` (64 → 64), `B, T, C`, `nh = 4`, `head_dim = 16`, causal mask `-1e10` in code (written `−∞` on paper).

**Real result by the end:** A tested, bias-included causal multi-head attention function in NumPy: `(2, 5, 64)` in, `(2, 5, 64)` out, weights `(2, 4, 5, 5)` with every row summing to 1 and future cells exactly 0.0. The learner can explain each line's shape, predict what breaks when the scale, mask or head merge is wrong, and knows why passing shape checks is not the same as correct maths.

---

## 3.0 — Q · K · V · "Three projections, three jobs."

- **Intro (one line, shown under the title):** "One row is multiplied by three weight matrices: what I seek, what I advertise, what I hand over."

- **Why this, now:** Every token has one 64-number row, but attention needs it to do three different jobs: ask a question, advertise what it offers, and carry what it will hand over. GPT-2 gets all three from one matrix, `c_attn` (64 → 192), whose three 64-column slices are `wq`, `wk`, `wv`. Seeing each projection land on its own card makes the dot product (q with k) and the later handover (v) feel like separate, obvious moves.

- **Main visual:** A library desk of open paper, no outer frame.
  - **Row A — sentence strip (608px, full width):** six torn word-cards `the₀ · cat₁ · sat₂ · on₃ · the₄ · mat₅` in one line (each ~72 × 44px, 12px gaps, pencil index numerals above the word). The selected card (`sat`, index 2) is lifted 3px with a pen-blue swash underline.
  - **Row B — the lifted row (608px):** the selected card unfolds downward into one long number slip of 64 tiny cells, drawn as four taped sections of 16 cells (sections subtly numbered 1–4 in pencil, foreshadowing 4 heads × 16). A pencil bracket above reads `ln_1(row) · 64 numbers`. Cells 1–8 show their values to two decimals (`−0.42  0.33  −2.14  −1.45  0.80  −0.59  0.58  0.54` for `sat`); the rest are inked ticks with every fifth value readable. A tape note at the right end reads "`c_attn` (64 × 192), cut into three".
  - **Row C — the fan (608px, three columns of ~184px):** from the underside of the slip, three hand-drawn arrows (blue, red, green) fan out, each labelled `× wq`, `× wk`, `× wv`, into three 52 × 52px ruled matrix blocks labelled `wq`, `wk`, `wv` with sub-label `64 × 64`. Below each matrix lands its colored index card (slight fixed rotations −1.2°, 0.8°, −0.6°):
    - **Q card** (blue): title `q · search slip`, line "what I'm looking for", a 64-cell strip in four bands (first 8 cells of `q(sat)`: `0.54 −0.94 0.33 −1.08 −0.35 1.27 −0.11 1.08`), and a blue shape tag `(6, 64)` (this sequence's `(T, 64)`; with a batch, `(B, T, 64)`).
    - **K card** (red): title `k · spine label`, line "what I advertise", strip (first 8 of `k(sat)`: `−0.57 −0.76 0.08 −0.74 0.66 −1.61 0.13 0.28`), red shape tag `(6, 64)`.
    - **V card** (green): title `v · page contents`, line "what I'll hand over", strip (first 8 of `v(sat)`: `−0.52 −0.07 −0.38 −0.18 −0.50 −1.03 −0.99 −0.08`), green shape tag `(6, 64)`. A small paper flag tucked into this card reads "waits for the weights".
  - **Row D — match preview (608px, open paper):** two labelled chip rows. "search slip from" shows the six word chips with `sat` highlighted blue; "checked against the spine label of" shows the six word chips with `cat` highlighted red. Under them, the hand-lettered formula `q(sat) · k(cat) = 4.56` and a product strip: two rows of eight value cells (`q(sat)`: `0.54 −0.94 0.33 −1.08 −0.35 1.27 −0.11 1.08`; `k(cat)`: `0.00 −1.03 0.09 0.50 −0.58 −0.47 0.91 0.31`), a small `×` column, and eight product cells (`0.00  +0.96  +0.03  −0.54  +0.21  −0.59  −0.10  +0.34`), each row ending in a `+56 more` tag, then a bracket reading "64 products, added = raw score". A pencil sign note beside the number reads "positive: they point the same way" (or "negative: they pull apart" when the raw score is below zero). A small body-font note under the V card path reads "v(sat) stands ready; it never enters this score."
  - **Animation:** on token change the three cards settle with a 180ms ease-out stamp (80ms stagger), each 64-cell strip does a 240ms left-to-right ink wipe, and the formula number snaps (200ms count-up only if motion is allowed). On key-token change only the preview strip and number redraw (200ms). Nothing loops.
  - **Reduced-motion pose:** the static scene at initial state (`sat` selected, `cat` compared, `4.56` shown); no wipe, no count-up, no stagger.
  - **350px / 280px:** sentence strip wraps to two rows of three (at 280px the index numerals stay, cards shrink to ~84px wide). Row B slip stays one strip; 64 cells shrink to 4px ticks (three-band label kept), tape note moves under the slip. Row C becomes three stacked rows (card width ~full content width): each row is `[colored w-matrix badge 40 × 40] → [colored card: title, job line, strip, ShapeTag (6, 64)]`; the fan collapses into a colored vertical bus on the left margin with three short arrow stubs. Row D chip rows use a 3-column grid (two rows each at 280px); the product strip shows 4 product cells and a `+60 more` tag; the formula may break after the dot: `q(sat) ·` / `k(cat) = 4.56` at 280px.

- **Interaction:** Exploratory, two independent choices.
  - **Initial state:** selected token = `sat` (index 2); compared key token = `cat` (index 1); formula `q(sat) · k(cat) = 4.56`.
  - **Controls:** (1) Six sentence word-cards, `role="group" aria-label="Choose a token to project"`, each a `<button aria-pressed>`; selecting swaps the slip, the three matrix outputs, all three cards and the Q side of the preview. (2) Six key chips under "checked against the spine label of", `role="group" aria-label="Choose a key token to compare against"`, each a `<button aria-pressed>`; selecting swaps only the K row and the product strip/formula. Nothing else is clickable.
  - **State transitions:** token change → lift underline moves, slip cells swap, three arrows and cards update, `aria-live="polite"` announces: "`sat` projected. `q`, `k` and `v` are each `(6, 64)`. `q` of `sat` dotted with `k` of `cat` is 4.56." Key change → formula re-dots and announces: "`q` of `sat` dotted with `k` of `cat` is 4.56." If the shown raw score is below zero the sign note swaps to "negative: they pull apart"; if positive, "positive: they point the same way".
  - **Keyboard and tap:** every choice is a native button (Tab, Enter/Space; `aria-pressed` states selection; visible dashed pen-blue focus ring). No hover-only information, no drag. On touch, the same taps drive the state. The matrix blocks and cards are static illustration with `role="img"` and descriptive `aria-label`s.

- **Copy:**
  - **Prose (104 words counted):**
    - Intro: "One row is multiplied by three weight matrices: what I seek, what I advertise, what I hand over."
    - Scene heading (hand-lettered, 8 words): "Pick a token. Watch it go three ways."
    - Paragraph 1 (under Row B, body font): "Your row has 64 numbers from `ln_1`. `c_attn` outputs 192: three 64-number parts for `q`, `k`, `v`."
    - Paragraph 2 (above Row D, body font): "Dot a search slip with another token's spine label. One raw number: how well the question fits the label."
    - V-card note (body font, beside a dotted pencil line from the V card to the formula that stops short with a small "×"): "Page contents don't enter the score. They're handed over once the weights are set."
    - Bridge (end of chapter, body font): "Every pair has a raw score. Next: 36 of them in a grid, scaled, screened, shared."
    - Check prompt: "True or false: `v` helps decide how much attention a token gets."
  - **Labels & diagram text (excluded from count):** `ln_1(row) · 64 numbers`; `c_attn (64 × 192), cut into three`; `× wq`, `× wk`, `× wv`; `wq · 64 × 64`, `wk · 64 × 64`, `wv · 64 × 64`; `q · search slip` / `what I'm looking for` / `(6, 64)`; `k · spine label` / `what I advertise` / `(6, 64)`; `v · page contents` / `what I'll hand over` / `(6, 64)`; `waits for the weights`; `search slip from`; `checked against the spine label of`; `q(sat) · k(cat) = 4.56`; `64 products, added = raw score`; `positive: they point the same way`; `negative: they pull apart`; `+56 more`; aria token labels include the index (`the 0` … `mat 5`) so the two "the" cards are distinguishable.

- **Check yourself:** Format: **ink-stamp true/false** placed in the margin after the preview, no panel, no "guess first" bubble.
  - **Prompt:** "True or false: `v` helps decide how much attention a token gets."
  - **Options / answer:** two tilted rubber-stamp buttons, "True" (−3°) and "False" (+2°). Correct answer: **False**.
  - **On False (correct):** a mint pencil tick is drawn beside the stamp; feedback (handwritten, sentences ≤10 words): "False. `v` sits this one out. The score dots `q` with `k` only. `v` is handed over after the weights are set."
  - **Gentle nudge on True:** the stamp gets a light pencil ring, no cross; feedback: "Look at the preview: only `q` and `k` are dotted. `v` is used later, after the weights." Both stamps stay active so the learner can try again.
  - **Keyboard/tap:** native buttons; feedback in `aria-live="polite"`; same on touch.

- **Python snippet:** filename `qkv.py` (also the specimen on the chapter's code slip). Runnable as printed, tested with python3 + NumPy.

```python
import numpy as np

T, C = 6, 64                                  # six tokens, 64 numbers each
rng = np.random.default_rng(11)
u = rng.normal(size=(T, C))                   # stand-in for ln_1(x): one row per token
c_attn_w = rng.normal(scale=0.1, size=(C, 3 * C))   # GPT-2's c_attn: 64 -> 192
c_attn_b = np.zeros(3 * C)

wq, wk, wv = np.split(c_attn_w, 3, axis=1)    # three (64, 64) slices
bq, bk, bv = np.split(c_attn_b, 3)            # three (64,) slices
q = u @ wq + bq                               # (6, 64)  search slip
k = u @ wk + bk                               # (6, 64)  spine label
v = u @ wv + bv                               # (6, 64)  page contents

print(q.shape, k.shape, v.shape)              # (6, 64) (6, 64) (6, 64)
print(round(float(q[2] @ k[1]), 3))           # 4.556: sat's q dotted with cat's k
```

  - **Expected output (verified):**
    ```
    (6, 64) (6, 64) (6, 64)
    4.556
    ```
  - **Point at:** the three `np.split` slices — `wq`, `wk`, `wv` are not three separate matrices in GPT-2, they are the three 64-column slices of `c_attn_w`; and the last line, `q[2] @ k[1]` — the preview's raw score. Mention `c_attn_w` with its bias has 64 × 192 + 192 = 12,480 parameters.

- **Numbers:** all verified with NumPy (seed 11; `u` is a stand-in for `ln_1(x)`).
  - Token indices: `0 the, 1 cat, 2 sat, 3 on, 4 the, 5 mat`; `T = 6`, `C = 64`, `3C = 192`; `wq, wk, wv` are `(64, 64)`; `q, k, v` are `(6, 64)`.
  - Raw dot products `q @ k.T` (2 decimals; interactive displays these on demand):
    ```
              key: the   cat   sat    on   the   mat
    query the 0:   3.13 -4.19  0.64 -0.76 -3.26  5.09
          cat 1:  -1.00  2.65  1.08 -5.98 -3.60 -3.71
          sat 2:   0.89  4.56  2.74 -6.88  2.62  1.96
          on  3:  -2.37  8.58 -0.16 -1.85  1.58 -0.17
          the 4:  -5.07  1.03 -4.56  6.21  8.51 -3.86
          mat 5:   5.40 -2.87 -1.98 -2.73 -6.92 -3.40
    ```
    Exact 3-decimal table (for programmatic checks): row 0 `[3.134, -4.190, 0.636, -0.764, -3.262, 5.094]`; row 1 `[-1.000, 2.648, 1.076, -5.983, -3.600, -3.713]`; row 2 `[0.887, 4.556, 2.740, -6.882, 2.621, 1.959]`; row 3 `[-2.370, 8.579, -0.165, -1.854, 1.579, -0.174]`; row 4 `[-5.071, 1.029, -4.556, 6.206, 8.512, -3.864]`; row 5 `[5.403, -2.870, -1.985, -2.732, -6.924, -3.396]` (use full precision from the snippet for display rounding; `q(sat) · k(cat) = 4.556 → 4.56`; `q(sat) · k(the₀) = 0.887 → 0.89`; `q(sat) · k(on) = -6.882 → -6.88`). The three cards for one sequence are `(6, 64)` = `(T, 64)`; with a batch the same stacks are `(B, T, 64)`.
  - First 8 components (3 decimals) for cards and strips, seed 11:
    - `u(sat)`: `[-0.420, 0.328, -2.138, -1.450, 0.796, -0.590, 0.580, 0.542]`
    - `q(sat)`: `[0.542, -0.936, 0.326, -1.084, -0.354, 1.272, -0.113, 1.080]`
    - `k(sat)`: `[-0.574, -0.757, 0.075, -0.740, 0.664, -1.611, 0.131, 0.280]`
    - `v(sat)`: `[-0.518, -0.073, -0.380, -0.181, -0.504, -1.025, -0.990, -0.083]`
    - `k(cat)`: `[0.003, -1.026, 0.094, 0.497, -0.582, -0.466, 0.905, 0.314]`
    - Products `q(sat) × k(cat)` first 8 (3 decimals): `[0.002, 0.960, 0.031, -0.538, 0.206, -0.593, -0.102, 0.339]`; sum of the first 8 = `0.304`; all 64 sum to `4.556`. 2-decimal display used in the strip: `[0.00, +0.96, +0.03, −0.54, +0.21, −0.59, −0.10, +0.34]`.
  - Row norms for strip scale cues: `‖q_i‖` 5.14–7.10, `‖k_i‖` 4.67–6.87, `‖v_i‖` 5.60–6.53.
  - Parameter count: `c_attn` = 64 × 192 + 192 = 12,480.

- **Hand-drawn details:**
  1. Three coloured fan arrows (`× wq` blue, `× wk` red, `× wv` green) leaving the 64-cell slip, with a tiny scissors doodle beside the tape note "c_attn (64 × 192), cut into three".
  2. Matching shape tags `(6, 64)` stamped in each card's corner in its ink colour, plus a tiny pencil note "one card per token; six in the stack".
  3. A dotted pencil line from the K card's strip toward the dot-product bracket, with a small hand-drawn `×` joining the "search slip from" chip and the "checked against" chip.
  4. A paper flag tucked on the V card reading "waits for the weights", its dotted connector stopping short of the formula with a small `×` (meaning: not in the score).

- **Avoid:** the Book 01 speech-bubble Q and name-tag K drawings (use only library slips, spine labels and cards); presenting `wq`, `wk`, `wv` as unrelated matrices instead of slices of `c_attn`; showing scaling, masking or softmax yet (this page is raw scores only); claiming `v` affects the score; expecting learners to read all 64 cell values (show a handful, say "64 numbers"); relying on colour alone (every card has a title, job line and shape tag).

- **Implementation hints:** `Ch30QKV.tsx`; data in `content/lesson3.ts` generated from the seed-11 snippet (`TOKENS`, `Q/K/V` 6 × 64 arrays, `RAW = Q @ K.T`, `RAW_3DP`). State: `tok` (default 2), `keyTok` (default 1). Reuse `ShapeTag` (tones `blue`, `red`, `mint`), `MarginNote`, `Py`, `CodeBlock` (`label="qkv.py"`, `output` prop with the two verified lines), rough.js arrows with seeds `fan-q`, `fan-k`, `fan-v`. One small `<CellStrip values={row} bands={4} />` renders 64 cells as four 16-cell bands. `aria-live="polite"` on a visually hidden status line. Under `useReducedMotion`, skip the wipe/count-up. Responsive classes: three-column row C at `≥560px`, stacked rows below; chip rows `grid-cols-6` ≥420px else `grid-cols-3`.

---

## 3.1 — Mask · "No peeking ahead."

- **Intro (one line, shown under the title):** "Scale the scores, fold a screen over the future, then let softmax share out the looks."

- **Why this, now:** Raw dot products can be any size, and softmax over big numbers becomes a near-step function; dividing by `√head_dim` (here `√16 = 4`) keeps the shares responsive. And GPT-2 is trained to predict every next token from the tokens before it only, so a token may read itself and its left neighbours but never the future. The causal mask enforces that on all rows at once, which is what lets one forward pass train every position in parallel without cheating.

- **Main visual:** A 6 × 6 score grid on open paper with a wooden folding room-divider screen laid over its upper-right triangle; no outer panel.
  - **Scale strip (top, 608px):** a slim hand-drawn equation strip: `raw 5.6  →  ÷ √16 = ÷ 4  →  scaled 1.4`, with a red-pencil stamp `√16 = 4` and a small caption `scores = q · kᵀ ÷ 4`. The rule is one head's 16-number slice (head A), consistent with 3.2.
  - **Grid (608px, left, ~364px):** 6 columns × 6 rows of cells, 50 × 44px each, with a 64px row-label column. Columns across the top and rows down the left read `the₀  cat₁  sat₂  on₃  the₄  mat₅`. Rows are queries, columns are keys; a pencil note at the top-left reads "rows ask · columns answer". Each row label is a button. The selected row (`sat`, index 2) carries a yellow highlighter wash across its cells and a pen underline under its label; non-selected rows sit at 65% ink.
  - **Folding screen:** an SVG overlay of four hinged wooden panels (rough strokes, brass hinge dots) whose top edge follows the staircase boundary between diagonal and upper triangle, covering all 15 cells where column > row. Covered cells show a red-pencil `−∞` through the slats. The diagonal cells and the lower triangle stay open.
  - **Cell contents:** in "before softmax" state, allowed cells show the scaled score to one decimal (`sat` row: `0.1  1.4  0.3` then screen); in "after softmax" state, allowed cells show weight shading (heat) plus two decimals (`sat` row: `0.17  0.62  0.21`), and covered cells show `0`. Cell shading uses `#2F5D8C` at alpha 0.10 + 0.75 × weight, plus the printed numbers so colour is never the only cue.
  - **Zoomed row strip (608px, right, ~210px; below grid at ≤560px):** title "`sat` is asking". Six key columns `the cat sat on the [screen] [screen]`. In "before softmax": `0.1  1.4  0.3  −∞  −∞  −∞` with a bracket "scores = q · kᵀ ÷ 4". In "after softmax": hand-drawn bars `0.170  0.623  0.207  0.000  0.000  0.000` with a bracket `Σ = 1.000`; a dashed pencil ghost bar appears behind the `mat` column with the tag "no screen: 0.327". For row 0 (`the₀`), the strip instead shows the single allowed bar `1.000` on itself and the label "only itself is allowed".
  - **Toggle (above the grid):** a light-switch style two-end control: left end `before softmax` with small caption `scores`, right end `after softmax` with small caption `weights`. Initial position: left.
  - **Footnote under the grid (small, pencil):** "The grid writes −∞. The code writes `-1e10`."
  - **Animation:** row change slides the yellow wash 160ms and redraws the side strip; toggling to "after softmax" grows the bars 240ms ease-out and swaps cell numerals/fills; toggling back collapses them. Nothing loops. Under reduced motion all swaps are instant and the screen never moves.
  - **Reduced-motion pose:** row `sat` selected, `before softmax` shown, with every value and the screen fully drawn.
  - **350px / 280px:** at 350px the grid is full width (44px row-label column + six 42px cells = 296px); cells show 11–12px numerals; the side strip drops below the grid at full width; the scale strip collapses to one line `raw 5.6 ÷ √16 (= ÷ 4) → 1.4`. At 280px the row-label column is 34px and cells are 36px (34 + 216 = 250px), numerals 10px; the toggle spans full width; the side strip shows the six words in a 3-column grid with each score/bar beneath its word (so the two hidden cells still line up under `the₄` and `mat₅`).

- **Interaction:**
  - **Initial state:** query row = `sat` (index 2); phase = `before softmax`.
  - **Controls:** (1) Six row-label buttons down the left of the grid, `role="group" aria-label="Choose the query row"`, `<button aria-pressed>`; clicking selects the query row. Space/Enter activate; optional Up/Down arrows move between rows. (2) One switch (`role="switch"`, `aria-checked`, visible label "Softmax: before scores / after weights") with two ends `before softmax` and `after softmax`; Space/Enter toggles, Left/Right picks an end. (3) Grid cells are not interactive in this scene.
  - **State transitions:** selecting a row moves the highlight and updates the side strip; `aria-live="polite"` announces the strip (examples: "Before softmax, sat: the 0.1, cat 1.4, sat 0.3; future cells hidden." / "After softmax, sat: the 0.170, cat 0.623, sat 0.207. Sum 1.000."). Toggling updates every grid cell and the strip, and in "after softmax" reveals the ghost bar and the margin note "No screen, sat would hand 0.327 to mat." Row 0 always reads: "`the₀` is asking. Only itself is allowed, so its weight is 1.000." The grid has `role="img"` and a dynamic `aria-label` summarising the selected row, phase and its six values (hidden cells stated as hidden or zero).
  - **Keyboard and tap:** row buttons and the switch are native controls with dashed pen-blue focus rings; no hover-dependent content; touch taps do the same. Full state reachable by Tab → arrows/Space.

- **Copy:**
  - **Prose (97 words counted):**
    - Intro: "Scale the scores, fold a screen over the future, then let softmax share out the looks."
    - Scene heading (hand-lettered, 9 words): "A writer can't read what it hasn't written yet."
    - Paragraph 1 (under the scale strip, body font): "Each head compares 16-number slices of `q` and `k`, so divide by √16 = 4. That keeps softmax from turning jumpy."
    - Paragraph 2 (under the grid, body font): "A token reads itself and everything to its left. The screen hides the future, stamping those scores `−∞`; softmax hands them nothing."
    - Margin note (body font, appears beside the ghost bar only in the after-softmax state): "No screen, sat would hand 0.327 to mat."
    - Bridge (end of chapter, body font): "That was one 16-number slice. The same 64 numbers hold four."
    - Check prompt: "`on` is asking. Click one cell the screen must hide from it."
  - **Labels & diagram text (excluded):** `raw 5.6 → ÷ √16 = ÷ 4 → scaled 1.4`; `√16 = 4`; `scores = q · kᵀ ÷ 4`; `rows ask · columns answer`; toggle ends `before softmax` (`scores`) and `after softmax` (`weights`); `sat is asking`; `Σ = 1.000`; `no screen: 0.327`; `only itself is allowed`; `The grid writes −∞. The code writes -1e10.`; word labels with indices `the₀ cat₁ sat₂ on₃ the₄ mat₅`.

- **Check yourself:** Format: **click-the-cell on a fresh grid** placed in the page flow after the bridge (not inside a bordered card).
  - **Visual:** a second compact 6 × 6 grid of the same scaled scores `S ÷ 4` (all cells visible, no screen drawn yet, no shading). Row `on` (index 3) is marked with a yellow underline and a hand-lettered tag "`on` is asking". Each of the 36 cells is a button labelled "row on, column mat, score 1.2" style. Arrow-key roving tabindex (one Tab stop; arrows move focus; Home/End jump to row ends; Enter/Space chooses).
  - **Prompt:** "`on` is asking. Click one cell the screen must hide from it."
  - **Answer:** either future cell in row `on`: (`on` → `the₄`, row 3 col 4, score 0.4) or (`on` → `mat₅`, row 3 col 5, score 1.2). Both are correct; on a correct click the hand-drawn screen panels sweep over all 15 upper-triangle cells and the chosen cell gets a fold mark.
  - **Correct reveal (handwritten, sentences ≤10 words):** "Yes. `on` may read the, cat, sat and itself. Nothing after it: the₄ and mat₅ are hidden."
  - **Gentle nudges:**
    - Clicking row 3, columns 0–2: "That word is already written, so `on` may read it. Look to the right of `on`."
    - Clicking the diagonal (row 3, col 3): "`on` may read itself. The screen only hides the words that come after it."
    - Clicking any other row: "Stay in the `on` row; that is the token asking. Which cells sit right of its diagonal?"
  - Wrong clicks clear with a small pencil wiggle (instant under reduced motion) and leave the grid active; feedback in `aria-live="polite"`.

- **Python snippet:** filename `masked_softmax.py` (code slip specimen). Runnable as printed, tested with python3 + NumPy.

```python
import numpy as np

T = 6                                         # the cat sat on the mat
S = np.array([                                # raw 16-d scores, one head (q . k)
    [1.6, 0.8, 0.0, 1.6, 0.8, 3.2],
    [4.8, 0.8, 1.6, 0.0, 0.8, 3.2],
    [0.4, 5.6, 1.2, 0.8, 1.6, 6.0],
    [0.4, 0.4, 5.6, 0.8, 1.6, 4.8],
    [0.4, 0.4, 0.8, 5.6, 0.8, 6.4],
    [0.4, 0.4, 0.4, 0.8, 5.6, 0.8],
])
scores = S / np.sqrt(16)                      # divide by 4  (head_dim = 16)
future = np.triu(np.ones((T, T), dtype=bool), k=1)   # cells right of the diagonal
scores = np.where(future, -1e10, scores)      # -1e10 is GPT-2's stand-in for -inf
e = np.exp(scores - scores.max(axis=1, keepdims=True))   # stable softmax
w = e / e.sum(axis=1, keepdims=True)          # (6, 6), every row sums to 1
print(w[2].round(3))                          # sat's row
print(w.sum(axis=1).round(6))                 # six 1.0s
u = np.exp(S[2] / 4)                          # sat's row with no screen at all
print((u / u.sum()).round(3))                 # mat would take 0.327
```

  - **Expected output (verified; NumPy prints 0.17 without the trailing zero):**
    ```
    [0.17  0.623 0.207 0.    0.    0.   ]
    [1. 1. 1. 1. 1. 1.]
    [0.081 0.296 0.098 0.089 0.109 0.327]
    ```
  - **Point at:** `future = np.triu(..., k=1)` — `k=1` keeps the diagonal (a token may read itself) and masks only cells strictly to the right; and `w = e / e.sum(...)` — renormalising after masking is what makes the allowed shares add back up to 1.

- **Numbers:** all verified with NumPy.
  - Raw scores `S` (16-d dot products, head A) are the matrix in the snippet; scaled scores `S ÷ 4` (what the grid shows in before-softmax state):
    ```
    query \ key   the₀  cat₁  sat₂  on₃  the₄  mat₅
    the₀            0.4   0.2   0.0   0.4   0.2   0.8
    cat₁            1.2   0.2   0.4   0.0   0.2   0.8
    sat₂            0.1   1.4   0.3   0.2   0.4   1.5
    on₃             0.1   0.1   1.4   0.2   0.4   1.2
    the₄            0.1   0.1   0.2   1.4   0.2   1.6
    mat₅            0.1   0.1   0.1   0.2   1.4   0.2
    ```
  - Masked softmax weights (4 decimals; cells above/right of the diagonal are exactly `0.0`):
    ```
    the₀  1.0000 0.0000 0.0000 0.0000 0.0000 0.0000
    cat₁  0.7311 0.2689 0.0000 0.0000 0.0000 0.0000
    sat₂  0.1698 0.6229 0.2073 0.0000 0.0000 0.0000
    on₃   0.1476 0.1476 0.5416 0.1631 0.0000 0.0000
    the₄  0.1269 0.1269 0.1403 0.4657 0.1403 0.0000
    mat₅  0.1126 0.1126 0.1126 0.1245 0.4132 0.1245
    ```
    `sat` row for the zoomed strip: `[0.170, 0.623, 0.207, 0.000, 0.000, 0.000]` (sum 1.000). Two-decimal grid display: `[0.17, 0.62, 0.21]` on the allowed cells.
  - Unmasked `sat` row (for the ghost note): `[0.0806, 0.2959, 0.0985, 0.0891, 0.1089, 0.3270]` → `mat` takes `0.327`; future words would take `0.525` of sat's one whole look (`0.0891 + 0.1089 + 0.3270`).
  - Every masked row sums to 1 (max error `1.11e-16`); `1/√16 = 0.25`, `√16 = 4`.
  - Check-yourself accepted cells: (row 3, col 4) score `0.4` and (row 3, col 5) score `1.2`; upper-triangle cell count = 15.

- **Hand-drawn details:**
  1. The four-panel folding screen with a staircase top edge and brass hinge dots, drawn as one seeded rough SVG overlay; its slats partly reveal red-pencil `−∞` marks over the 15 hidden cells.
  2. A red-pencil ring around `4` in the `÷ √16 = ÷ 4` stamp, sitting on the arrow from raw to scaled scores.
  3. A dashed ghost bar behind the `mat` column in the after-softmax state, tagged "no screen: 0.327", tied by a red arrow to the margin note.
  4. A yellow highlighter wash across the active row and a pencil brace spanning only the allowed bars in the zoomed strip, labelled `Σ = 1.000`.

- **Avoid:** showing an all-masked row as if normal (every row keeps at least its diagonal cell); printing `-1e10` inside the UI cells (show `−∞` and footnote the code's `-1e10`); hiding the diagonal or the past; implying scaling changes which allowed word wins (it only softens the gaps in a row); implying masked words are deleted (they stay with weight 0); reusing the Book 01 highlighter-spotlight layout (here the matrix is the hero and bars exist only for the chosen row).

- **Implementation hints:** `Ch31Mask.tsx`; constants in `content/lesson3.ts`: `S_RAW` (6 × 6, the snippet matrix), `S_SCALED = S_RAW / 4`, `W_MASK` (6 × 6 softmax weights), `W_UNMASKED_ROW2`. State: `row` (default 2), `phase` (`"scores" | "weights"`, default `"scores"`). Render the grid as HTML cells in a CSS grid with an absolutely positioned SVG overlay for the screen (percentage coordinates so it scales across 608/350/280px). Reuse the kit `ShapeTag`, `MarginNote`, `CodeBlock` (`label="masked_softmax.py"`, `output` prop with the three printed lines). For the check grid, implement an APG-style grid with `role="grid"`, roving `tabIndex`, arrow-key handler and 36 labels. Use `useReducedMotion` to disable bar growth and row-slide transitions.

---

## 3.2 — 4 heads · "Four conversations at once."

- **Intro (one line, shown under the title):** "Split 64 numbers into four heads of 16, let each look differently, then merge."

- **Why this, now:** One attention pattern is one conversation; with 64 numbers running as a single head, a token gets only one way to look. GPT-2 cuts the same 64 numbers into four 16-number heads so different positions can track different habits at once (the word just before, the subject, the word itself, everything so far). After the heads run, their four 16-number answers are concatenated back to `(T, 64)` and mixed by `c_proj`, so every output number can use all four views.

- **Main visual:** Four reading lamps on one rail over the sentence, with a shape lane below; no outer panel.
  - **Lamp rail (608px, top):** four brass lamps in a row, each a button: shade + label `Head A` (yellow `#F6D64A`), `Head B` (pink `#F4A3B8`), `Head C` (blue `#8EC5E8`), `Head D` (violet `#C2B0E6`). Each lamp casts a rough translucent beam wedge onto its pattern tile below: a 6 × 6 heatmap tile (~100 × 100px, 6px gaps) drawn in that lamp's colour with alpha `0.10 + 0.85 × weight` on allowed cells; future cells are left as faint pencil hatch. A pencil staircase line marks the causal boundary on each tile. The selected lamp has an ink ring on its shade button, a bold underlined label, a brighter beam and a 2px ink tile border (not colour alone). Tiles do not resize between selections (no layout shift).
  - **Sentence strip (608px, under the rail):** the six word-cards `the₀ cat₁ sat₂ on₃ the₄ mat₅`, each washed in the selected lamp's colour with alpha proportional to `w[head][5][col] / 0.75` (capped at 1). Under each word sits its weight to 3 decimals in the lamp's dark ink; the largest is bold and ringed. Values shown for query `mat` (row 5):
    - Head A: `0.113  0.113  0.113  0.124  0.413  0.124` (bold `the₄`)
    - Head B: `0.050  0.748  0.050  0.050  0.050  0.050` (bold `cat₁`)
    - Head C: `0.062  0.062  0.062  0.062  0.062  0.688` (bold `mat₅`)
    - Head D: `1/6` under every word, all six washes equal.
    Above the strip, a hand-lettered line: "`mat` is asking · strongest look: the₄ (0.413)" (varies by head: `cat₁ (0.748)`, `mat₅ (0.688)`, `no favourite: 1/6 each`).
  - **Shape lane (608px, below):** one strip, two states driven by the toggle.
    - **Split (default):** ticket `x (6, 64)` → arrow → small `c_attn` block → ticket `q · k · v (6, 64)`. Under a bracket "one row unpacked: 4 × 16", a 64-cell strip of `mat`'s row divided into four coloured 16-cell sections (yellow, pink, blue, violet) with a cut mark between sections. Four short arrows drop to four stacked slabs, each a 6-row × 16-tick block drawn in its lamp colour and labelled `Head A (6, 16)` … `Head D (6, 16)` (slab ~96 × 38px, stacked with 8px gaps). To the right, a dashed pencil continuation: arrow → dashed `c_proj 64 × 64` block → dashed `out (6, 64)` ticket, with the pencil label "c_proj waits for the merge".
    - **Merge:** the four coloured slabs lie side by side per token and zip into one 6 × 64 slab with four coloured quarters, labelled `(6, 64)` with the bracket "concat → (T, 64)". A solid arrow enters a solid ruled `c_proj 64 × 64` block; a solid arrow leaves to a freshly stamped `out (6, 64)` ticket with the note "each output number hears all four heads". The lamp rail and sentence strip stay visible (tiles may shrink to 76px to make room).
  - **Animation:** lamp select sweeps the beam 200ms and cross-fades the sentence wash 180ms; Split → Merge slides the four slabs together 260ms ease-out, draws the zip line, then draws the arrow into `c_proj` via stroke-dasharray 240ms and stamps the output ticket 120ms; Merge → Split reverses in 200ms. Nothing loops.
  - **Reduced-motion pose:** Head A selected in Split state with everything drawn; toggling swaps Split/Merge diagrams instantly, lamp selection swaps wash and tile instantly.
  - **350px / 280px:** lamp rail stays one row of four lamp buttons (~44px tall). Below it only the selected head's tile is shown large (150 × 150px at 350px, 132 × 132px at 280px) with 2-decimal cell numerals; at 280px numerals may be dropped in favour of the numeric "strongest look" line, intensity washes and the diagonal rule. Sentence strip wraps to a 3 × 2 grid of cards, each word with its weight below. Shape lane collapses to a ticket trail `(6, 64) → (6, 4, 16) → (6, 64) → c_proj → (6, 64)`; Split shows four stacked coloured 36px bars (each tagged `×6 rows · 16`), Merge shows one 64-wide bar of four coloured quarters feeding a 44px `c_proj` block.

- **Interaction:**
  - **Initial state:** lamp = Head A; mode = Split; query fixed at `mat` (row 5).
  - **Controls:** (1) Four lamp buttons, `role="group" aria-label="Pick a reading lamp"`, `<button aria-pressed>`; Space/Enter activate. Selecting a lamp updates the enlarged tile, beam, sentence wash, weight numerals and headline. `aria-live="polite"` announces the headline (e.g. "Head A selected. For mat, strongest look: the₄ (0.413)."; "Head D selected. For mat, no favourite: 1/6 each."). (2) One switch, `role="switch"`, ends `split` and `merge`, visible label "Split or merge the heads"; Space/Enter toggles, Left/Right selects an end. Announcements: Split → "Split: (6, 64) becomes (6, 4, 16): four heads of 16." Merge → "Merged: four (6, 16) outputs concatenate into (6, 64), then c_proj returns (6, 64)."
  - **State transitions:** mode switching never changes the selected lamp; lamp switching in either mode updates the tile/rail emphasis, sentence wash and headline; the merge paragraph ("Side by side, the four answers make `(T, 64)` again…") appears under the lane only in Merge mode.
  - **Keyboard and tap:** native buttons and a switch with dashed pen-blue focus rings; pattern tiles carry `role="img"` with an `aria-label` listing the top cell of each row; no hover-only content; all touch targets ≥44px.

- **Copy:**
  - **Prose (102 words counted):**
    - Intro: "Split 64 numbers into four heads of 16, let each look differently, then merge."
    - Scene heading (hand-lettered, 5 words): "Four lamps on one sentence."
    - Paragraph 1 (under the lamp rail, body font): "One 64-number vector is a long conversation. GPT-2 slices `q`, `k` and `v` into four 16-number heads and lets each run its own attention."
    - Paragraph 2 (above the sentence strip, body font): "Each lamp has its own habit. Pick one, see where `mat` looks, then merge all four back into 64 numbers."
    - Merge paragraph (shown in the lane only in Merge mode, body font): "Side by side, the four answers make `(T, 64)` again. `c_proj` mixes them so each output number hears all four heads."
    - Bridge (end of chapter, body font): "Four heads, twenty lines. Time to read the whole function."
    - Check prompt: "Fill in each lamp's habit from its pattern."
  - **Labels & diagram text (excluded):** lamp buttons `Head A`, `Head B`, `Head C`, `Head D`; headline strings "For mat, strongest look: the₄ (0.413)." / "… cat₁ (0.748)." / "… mat₅ (0.688)." / "For mat, no favourite: 1/6 each."; lane labels `x (6, 64)`, `c_attn`, `q · k · v (6, 64)`, `one row unpacked: 4 × 16`, `Head A (6, 16)`…`Head D (6, 16)`, `c_proj 64 × 64`, `out (6, 64)`, `c_proj waits for the merge`, `concat → (T, 64)`, `each output number hears all four heads`; toggle ends `split` / `merge`; reading-log heading `Reading log`; line labels `Lamp A`, `Lamp B`, `Lamp C`, `Lamp D`; select placeholder `choose one`; options `the word just before`, `the cat`, `itself`, `everything so far, evenly`.

- **Check yourself:** Format: **reading log with inline selects** in the page flow (ruled logbook lines, no sticky note, no border panel, no "Check" button, no "?" bubble).
  - **Prompt:** "Fill in each lamp's habit from its pattern."
  - **Layout:** four ruled lines, each: `Lamp A mostly reads [choose one ▾]` plus a 44px mini 6 × 6 pattern tile for that lamp and an inline feedback line that appears directly beneath the line on selection.
  - **Select options (same four for each):** placeholder "choose one"; then "the word just before", "the cat", "itself", "everything so far, evenly". Correct: **A → the word just before**, **B → the cat**, **C → itself**, **D → everything so far, evenly**.
  - **Feedback (immediate on change; handwritten, sentences ≤10 words):**
    - A right: "Yes. Mat's brightest cell sits one step left, on the. Weight 0.413." A wrong: "Check mat's row in Lamp A. The brightest cell sits one step left, on the."
    - B right: "Yes. Every row leans on cat. For mat, its weight is 0.748." B wrong: "Find the bright column in Lamp B. It is the same word in every row: cat."
    - C right: "Yes. The bright cells run down the diagonal. Each word reads itself." C wrong: "Trace Lamp C's bright cells. They follow the diagonal: each word reads itself."
    - D right: "Yes. Every allowed cell has the same score. For mat, that is 1/6 each." D wrong: "Lamp D's triangle is flat. No cell outshines another, so the shares come out even."
    - Choosing the placeholder shows no feedback. When all four are correct, a mint pencil tick and "All four habits logged." appear beside the log heading.
  - **Keyboard/tap:** native `<select>` with visible `<label>` (`Lamp A's habit` …); arrows/Enter/Space work natively; feedback in `aria-live="polite"`. No dragging.

- **Python snippet:** filename `four_heads.py` (code slip specimen). Runnable as printed, tested with python3 + NumPy (`c_attn_w`/`c_proj_w` here are bias-free stand-ins; 3.3 restores the biases).

```python
import numpy as np
rng = np.random.default_rng(0)
B, T, C, nh = 2, 5, 64, 4
hd = C // nh                                   # 16 numbers per head
x = rng.normal(size=(B, T, C))                 # (B, T, 64)
c_attn_w = rng.normal(scale=0.1, size=(C, 3 * C))   # stand-in for c_attn (no bias here)
c_proj_w = rng.normal(scale=0.1, size=(C, C))
q, k, v = np.split(x @ c_attn_w, 3, axis=-1)   # three (B, T, 64)
q, k, v = (a.reshape(B, T, nh, hd).transpose(0, 2, 1, 3) for a in (q, k, v))  # (B, 4, T, 16)

gs = []
for h in range(nh):                            # one head at a time
    s = q[:, h] @ k[:, h].swapaxes(-1, -2) / np.sqrt(hd)        # (B, T, T)
    s = np.where(np.triu(np.ones((T, T), bool), 1), -1e10, s)   # causal mask
    e = np.exp(s - s.max(-1, keepdims=True))
    w = e / e.sum(-1, keepdims=True)           # (B, T, T), rows sum to 1
    gs.append(w @ v[:, h])                     # (B, T, 16)

merged = np.concatenate(gs, axis=-1)           # (B, T, 64): 4 x 16 side by side
out = merged @ c_proj_w                        # (B, T, 64): c_proj mixes heads
print(merged.shape, out.shape)                 # (2, 5, 64) (2, 5, 64)
print(w[0, 4].round(3))                        # last head, last row: weights sum to 1
```

  - **Expected output (verified):**
    ```
    (2, 5, 64) (2, 5, 64)
    [0.262 0.328 0.04  0.293 0.077]
    ```
  - **Point at:** `np.concatenate(gs, axis=-1)` — concatenation along the feature axis is the "merge" (not averaging), restoring `(B, T, 64)` from four `(B, T, 16)` blocks; and `out = merged @ c_proj_w` — the learned 64 × 64 mix after the merge.

- **Numbers:** all verified with NumPy.
  - Shapes in the snippet (`B = 2, T = 5, C = 64, nh = 4, hd = 16`): `q, k, v` `(2, 5, 64)` → reshaped `(2, 5, 4, 16)` → transposed `(2, 4, 5, 16)`; each head's scores `(2, 5, 5)`, weights `(2, 5, 5)`; each head output `(2, 5, 16)`; `merged` `(2, 5, 64)`; `out` `(2, 5, 64)`. `merged[0, 1, :4] = [0.489, -0.447, 0.831, -0.949]`; `out[0, 1, :4] = [-0.088, -0.121, -0.225, 0.520]`; last head row 4 weights `[0.262, 0.328, 0.040, 0.293, 0.077]` (sums to 1.000 at 3dp). `c_proj` parameters: 64 × 64 + 64 = 4,160.
  - Desk sentence `the₀ cat₁ sat₂ on₃ the₄ mat₅` (T = 6), scaled 16-d scores per head (what goes into masked softmax; multiply by 4 for raw):
    - **Head A** ("the word just before"):
      ```
      0.4 0.2 0.0 0.4 0.2 0.8
      1.2 0.2 0.4 0.0 0.2 0.8
      0.1 1.4 0.3 0.2 0.4 1.5
      0.1 0.1 1.4 0.2 0.4 1.2
      0.1 0.1 0.2 1.4 0.2 1.6
      0.1 0.1 0.1 0.2 1.4 0.2
      ```
    - **Head B** ("the cat"): row 0 `[1.2, 0, 0, 0, 0, 0]`; row 1 `[0.2, 1.2, 0, 0, 0, 0]`; rows 2–5 `[0.0, 2.7, 0.0, 0.0, 0.0, 0.0]`.
    - **Head C** ("itself"): row 0 col 0 = `1.2`; rows 1–5 diagonal = `2.4`; all other cells `0.0`.
    - **Head D** ("everything so far, evenly"): all cells `0.0` (equal scores → uniform over allowed cells).
  - Masked softmax weights (4 decimals; future cells 0.0; every row sums to 1):
    - **Head A**
      ```
      1.0000 0.0000 0.0000 0.0000 0.0000 0.0000
      0.7311 0.2689 0.0000 0.0000 0.0000 0.0000
      0.1698 0.6229 0.2073 0.0000 0.0000 0.0000
      0.1476 0.1476 0.5416 0.1631 0.0000 0.0000
      0.1269 0.1269 0.1403 0.4657 0.1403 0.0000
      0.1126 0.1126 0.1126 0.1245 0.4132 0.1245
      ```
    - **Head B**
      ```
      1.0000 0.0000 0.0000 0.0000 0.0000 0.0000
      0.2689 0.7311 0.0000 0.0000 0.0000 0.0000
      0.0592 0.8815 0.0592 0.0000 0.0000 0.0000
      0.0559 0.8322 0.0559 0.0559 0.0000 0.0000
      0.0530 0.7881 0.0530 0.0530 0.0530 0.0000
      0.0503 0.7485 0.0503 0.0503 0.0503 0.0503
      ```
    - **Head C**
      ```
      1.0000 0.0000 0.0000 0.0000 0.0000 0.0000
      0.0832 0.9168 0.0000 0.0000 0.0000 0.0000
      0.0768 0.0768 0.8464 0.0000 0.0000 0.0000
      0.0713 0.0713 0.0713 0.7861 0.0000 0.0000
      0.0666 0.0666 0.0666 0.0666 0.7337 0.0000
      0.0624 0.0624 0.0624 0.0624 0.0624 0.6880
      ```
    - **Head D**
      ```
      1.0000 0.0000 0.0000 0.0000 0.0000 0.0000
      0.5000 0.5000 0.0000 0.0000 0.0000 0.0000
      0.3333 0.3333 0.3333 0.0000 0.0000 0.0000
      0.2500 0.2500 0.2500 0.2500 0.0000 0.0000
      0.2000 0.2000 0.2000 0.2000 0.2000 0.0000
      0.1667 0.1667 0.1667 0.1667 0.1667 0.1667
      ```
  - Row 5 (`mat`) 3-decimal display strings: A `[0.113, 0.113, 0.113, 0.124, 0.413, 0.124]`; B `[0.050, 0.748, 0.050, 0.050, 0.050, 0.050]`; C `[0.062, 0.062, 0.062, 0.062, 0.062, 0.688]`; D each `1/6`. (Quoted top weights are exact to 3dp: 0.413, 0.748, 0.688; compute the Σ only from unrounded weights if shown.)

- **Hand-drawn details:**
  1. Four rough translucent beam wedges from the lamp shades to the tiles; only the selected lamp's beam is redrawn dark, and the selected shade gets a pen ring so colour is not the only cue.
  2. A dotted "zip" line with a tiny metal pull-tab doodle where the four coloured `(6, 16)` slabs meet in Merge mode, labelled `concat → (T, 64)`.
  3. `c_proj` drawn as a ruled 64 × 64 block with four coloured threads (one per head) entering and one ink line leaving, next to the note "each output number hears all four heads".
  4. Reading-log margin pencil note "rows ask, columns answer" and a tiny diagonal tick drawn on every tile's causal boundary.

- **Avoid:** printing habit names on the lamp buttons in the main scene (that would give the reading log away); drawing heads as four separate models or four separate sentences; showing merging as averaging rather than concatenation plus `c_proj`; reusing sticky-note quiz cards or a "Check my matches" button from Book 01 (only inline selects in a ruled log); hiding the biases point (note that the 3.2 snippet is bias-free and 3.2's Merge paragraph is where `c_proj` appears); colour-only pattern reading at 280px (keep the "strongest look" numeric line).

- **Implementation hints:** `Ch32Heads.tsx`; data in `content/lesson3.ts`: `HEAD_SCORES` (4 × 6 × 6 scaled scores), `HEAD_W` (4 × 6 × 6 weights, precomputed), `HEAD_QUERY = 5`, lamp colours, `HEAD_HABIT` and feedback strings. State: `head` (0–3, default 0), `merged` (boolean, default false), `picks` (record of four select values), `showAllDone` derived. Reuse kit `ShapeTag`, `MarginNote`, a new local `<PatternTile weights color size showNumbers />` (SVG or CSS grid; seeded rough border + diagonal line), `CodeBlock` (`label="four_heads.py"`, verified `output`). Reading log is a `<dl>`/ruled rows with `<select>` elements; no extra chrome. Use `useReducedMotion` for slab slides and beam sweep. Responsive: rail as `grid-cols-4`; below 560px hide unselected tiles and show only the selected enlarged tile.

---

## 3.3 — In NumPy · "Attention, line by line."

- **Intro (one line, shown under the title):** "Read the whole causal multi-head function, one shape at a time."

- **Why this, now:** Everything from 3.0–3.2 is one function that maps `(B, T, 64)` to `(B, T, 64)`. Reading it line by line, binding every line to a shape ticket, and breaking it on purpose turns "I followed the pictures" into "I can rebuild and debug this". The function carries straight into Lesson 4's block, where it is called after `ln_1`.

- **Main visual:** A two-column spread on open paper: a ruled Python code slip on the left, a fold-out schematic taped to its right edge on two tape hinges; the verify card sits under the schematic, and the "Break it on purpose" strip runs beneath the spread. No enclosing panel.
  - **Code slip (608px, left ~58%):** kit `CodeBlock` in walker mode, `label="attention.py"`, showing lines 1–20 of the tested script (the `import`, `nh = 4`, `def` line and 16 body lines through `return`). Line numbers are visible; every line is a button; the active line gets the kit's yellow highlight and red left rule. Default active line: **12** (`scores = q @ k.swapaxes(-1, -2) / np.sqrt(hd)`).
  - **Fold-out schematic (608px, right ~42%):** ten stacked stages, each drawn as a small object with a name and a mono shape ticket, connected by short hand-drawn arrows:
    1. **Input** — slip icon `x (B, T, C)` → ticket `(2, 5, 64)`; sub-label "one row per token · after `ln_1`".
    2. **c_attn** — ruled block with arrow → `x @ c_attn_w + c_attn_b` → ticket `(2, 5, 192)`.
    3. **Split** — scissors icon → `q`, `k`, `v` → three mini tickets `(2, 5, 64)`.
    4. **Heads** — four-lane comb → `reshape + transpose` → ticket `(2, 4, 5, 16)`; label "4 heads × 16".
    5. **Scores** — four small 5 × 5 grids → ticket `(2, 4, 5, 5)`; red-pencil stamp `÷ √16 = ÷ 4`.
    6. **Mask** — mini staircase folding screen (reuse the 3.1 glyph) → `triu(..., k=1)` + `where(-1e10)` → mask ticket `(5, 5) bool`, label "10 future cells hidden".
    7. **Softmax** — row ruler icon `− max · exp · ÷ Σ` → ticket `(2, 4, 5, 5)`; labels "40 rows · each sums to 1" and "future cells = 0.0".
    8. **Blend** — mixer/funnel icon `w @ v` → ticket `(2, 4, 5, 16)`.
    9. **Merge** — four lanes zipped into one bar `transpose + reshape` → ticket `(2, 5, 64)`.
    10. **c_proj** — ruled 64 × 64 block `@ c_proj_w + c_proj_b` → output ticket `(2, 5, 64)`; label "returns `out, w`".
    The active line's stage gets a yellow highlighter swipe behind its name, a red-pencil underline and a larger doubled shape ticket; all other stages drop to 45% ink. A one-line note strip under the stage column shows the active line's microcopy (exact strings below). Clicking a stage also jumps to its representative line (tap alternative).
  - **Verify card (under the schematic; full width under the spread at <600px):** a small stamped lab slip with header `verify card · fixed input`, the input line `x (2, 5, 64) · seed 0`, parameter shapes `c_attn_w (64, 192) · c_attn_b (192,) · c_proj_w (64, 64) · c_proj_b (64,)`, a stamp button `Run check`, and four result lines with mint ticks:
    - `out (2, 5, 64) ✓`
    - `w (2, 4, 5, 5) ✓`
    - `max |row sum − 1| = 1.1e-16 ✓`
    - `future weights = 0.0 ✓`
    Pressing `Run check` replays a 160ms ink-stamp settle; results are already visible on load. In any bug mode the same four ticks stay green and a red-pencil tag appears: "checks pass · bug still inside".
  - **Break-it strip (below the spread):** heading "Break it on purpose."; sub-line "Pick a bug. Both checks still pass, so find what broke."; three toggle chips drawn as red-pencil correction tabs: `missing ÷ √16`, `upside-down mask`, `scrambled merge` (mutually exclusive; clicking the active chip again fixes the code). When a bug is active, the relevant line in the code slip is swapped for the buggy version with a red wavy underline, and a margin prompt appears: "Shape still (2, 5, 64). Rows still sum to 1. What changed?" with an underlined button `show what changed`. Pressing it reveals the symptom strip (before/after numbers in mono) and the body-font reveal note; the button becomes `hide`.
  - **Line-to-stage map and note strip strings (exact):**
    - L1–4 → stage 1: "Setup: nh = 4 heads. x is the layer-normed input (B, T, C)."
    - L5 → stage 1: "Unpack the input: batch 2, five positions, 64 numbers each."
    - L6 → stage 1: "64 numbers ÷ 4 heads = 16 numbers per head."
    - L7 → stage 2: "c_attn: one matmul turns every row from 64 into 192 numbers."
    - L8 → stage 3: "Slice those 192 into three equal parts: q, k and v, 64 each."
    - L9 → stage 4: "Fold 64 into 4 heads × 16, then move the head beside the batch: (B, 4, T, 16)."
    - L10 → stage 4: "Same fold for k."
    - L11 → stage 4: "Same fold for v."
    - L12 → stage 5: "Every head compares its 16-number q with its 16-number k, then divides by √16 = 4. Output: (B, 4, T, T)."
    - L13 → stage 6: "triu(..., k=1) marks every cell right of the diagonal: the future."
    - L14 → stage 6: "Future cells become -1e10, GPT-2's stand-in for −∞."
    - L15 → stage 7: "Subtract each row's largest score so exp never overflows."
    - L16 → stage 7: "exp of -1e10 underflows to exactly 0. Allowed cells become positive."
    - L17 → stage 7: "Divide each row by its sum: (B, 4, T, T), every row adds to 1."
    - L18 → stage 8: "Weighted sum: each position blends the v rows in its row of w. (B, 4, T, 16)."
    - L19 → stage 9: "Move the head axis back and fold 4 × 16 into 64: (B, T, 64)."
    - L20 → stage 10: "c_proj mixes the four heads' answers into the final (B, T, 64). Return it with w."
  - **Bug code swaps:**
    - `missing ÷ √16`: L12 becomes `scores = q @ k.swapaxes(-1, -2)                        # BUG: no / sqrt(hd)`.
    - `upside-down mask`: L13 becomes `future = np.tril(np.ones((T, T), dtype=bool), k=0)   # BUG: wrong half`.
    - `scrambled merge`: L19 becomes `out = out.reshape(B, T, C)                      # BUG: no transpose back`.
  - **Animation:** active line click → highlighter swipe across the stage label 180ms, ticket stamp 120ms, cross-fade of dimmed stages; bug injection → red wavy underline draws under the buggy line (160ms) and symptom strip fades/slides in 160ms; `Run check` → stamp settle 160ms. Reduced-motion pose: line 12 active, all stages and verify ticks static; all changes swap instantly with no swipes, wiggles or slides.
  - **350px / 280px:** verify card compresses to two lines of mono text; code slip stays full width (12.25px mono; long lines scroll inside the slip via `overflow-x: auto`); the schematic becomes a vertical list of ten compact stage rows (~28px each: glyph + stage name + ShapeTag) directly under the code slip, still lit by line clicks; the note strip sits above the list; bug chips stack full-width; symptom strip wraps as two rows. At 280px, shape tickets shrink to 11px mono and stage labels may drop their sub-labels.

- **Interaction:**
  - **Initial state:** `activeLine = 12` (scores stage lit, ticket `(2, 4, 5, 5)` enlarged); no bug active; verify card showing the four passing checks; `show what changed` hidden.
  - **Controls:**
    1. Code lines (buttons rendered by `CodeBlock` walker mode): click/Enter/Space sets `activeLine`; Up/Down move to previous/next line, Home/End jump to line 1/20. Clicking a line sets its stage active, updates the note strip, and announces via `aria-live="polite"`: "Line 12. Scores. Shape (2, 4, 5, 5)."
    2. Stage rows in the schematic: buttons that set `activeLine` to that stage's representative line (L1, L7, L8, L9, L12, L13, L15, L18, L19, L20) — the tap shortcut and an alternative way to walk.
    3. `Run check` button: replays the stamp animation and announces "Check: out (2, 5, 64). Weights (2, 4, 5, 5). Max row-sum error 1.1e-16. Future weights 0.0." (values unchanged).
    4. Three bug chips (`<button aria-pressed>`): selecting sets `bug` to that id (replacing any other); selecting the active chip again clears the bug, restores the good line and announces "Fixed. Checks pass, and now the maths does too." Selecting a bug announces "Bug planted. Checks still pass. Open 'show what changed' to see what broke." and resets `revealed` to false.
    5. `show what changed` (`<button aria-expanded>`): toggles the symptom strip and reveal note; label swaps `show what changed` ↔ `hide`.
  - **State transitions:** line clicks never disturb an active bug (buggy line stays swappable); selecting a bug automatically sets `activeLine` to the bug's line (12, 13 or 19) so the code slip and schematic point at the damage; clearing a bug restores the original line text. Live region is polite.
  - **Keyboard and tap:** all controls are native buttons; code slip lines are in DOM order; bug chips and reveal button reachable by Tab; visible dashed pen-blue focus rings; tap equals click; no hover-only information.

- **Copy:**
  - **Prose (103 words counted):**
    - Intro: "Read the whole causal multi-head function, one shape at a time."
    - Scene heading (hand-lettered, 7 words): "Twenty lines from (B, T, 64) back to (B, T, 64)."
    - Paragraph 1 (above the spread, body font): "Every step so far lives in this function. Click a line: its stage lights up and its shape stamps in."
    - Paragraph 2 (under the schematic, body font): "In the block, `x` arrives as `ln_1(x)`. Nothing else changes: this same function runs inside both layers."
    - Break-it heading (hand-lettered, 4 words): "Break it on purpose."
    - Break-it sub-line (body font): "Pick a bug. Both checks still pass, so find what broke."
    - Active-bug question (body font): "Shape still (2, 5, 64). Rows still sum to 1. What changed?"
    - Bridge (end of lesson, body font): "Tokens have talked. Next: wrap this in LayerNorm, a shortcut and a small MLP — the transformer block."
  - **Labels & diagram text (excluded):** `verify card · fixed input`; `x (2, 5, 64) · seed 0`; `c_attn_w (64, 192) · c_attn_b (192,) · c_proj_w (64, 64) · c_proj_b (64,)`; `Run check`; result lines `out (2, 5, 64) ✓`, `w (2, 4, 5, 5) ✓`, `max |row sum − 1| = 1.1e-16 ✓`, `future weights = 0.0 ✓`; `checks pass · bug still inside`; stage names `Input`, `c_attn`, `Split`, `Heads`, `Scores`, `Mask`, `Softmax`, `Blend`, `Merge`, `c_proj`; all shape tickets and note-strip strings listed under Main visual; bug chip labels `missing ÷ √16`, `upside-down mask`, `scrambled merge`; reveal toggle labels `show what changed` / `hide`; symptom labels `right` / `buggy`.
  - **Feedback strings (excluded; body font for the three reveals because sentences run past 10 words):**
    - `missing ÷ √16` reveal: "Shape and rows still pass. Without ÷ 4, every score is four times louder. In batch 0, head 0, row 4, the last word's share jumps from 0.332 to 0.735." Symptom strip mono lines: `w[0, 0, 4] right  [0.230, 0.152, 0.114, 0.172, 0.332]` / `w[0, 0, 4] buggy  [0.169, 0.032, 0.010, 0.053, 0.735]`.
    - `upside-down mask` reveal: "Shape and rows still pass. Now the past is hidden instead of the future. Row 0 hands 0.402 to a future word; row 4 has no allowed cells, so it spreads 0.2 over all five words." Symptom strip mono lines: `w[0, 0, 0] right  [1.000, 0.000, 0.000, 0.000, 0.000]` / `w[0, 0, 0] buggy  [0.000, 0.402, 0.083, 0.149, 0.366]` / `w[0, 0, 4] buggy  [0.200, 0.200, 0.200, 0.200, 0.200]`.
    - `scrambled merge` reveal: "Weights are untouched and the shape is (2, 5, 64). But without the transpose back, position 0's merged row is four different positions of head 0, not the four heads of position 0. Compare out[0, 1, 0]: −0.088 right, +0.119 with the bug." Symptom strip mono lines: `w: identical to the good run` / `out[0, 1, :4] right  [−0.088, −0.121, −0.225, 0.520]` / `out[0, 1, :4] buggy  [0.119, −0.679, −0.337, −1.002]`.
    - Fixing a bug: "Fixed. Checks pass, and now the maths does too."

- **Check yourself:** Format: **plant-the-bug tabs + click-to-reveal** ("Break it on purpose" strip), integrated in the flow after the spread — no quiz panel, no multiple-choice card. The learner picks one of three planted bugs, sees that shape and row-sum checks still pass, predicts/asks "What changed?", then reveals the exact symptom numbers and a gentle explanation. Clearing a bug or picking another is always allowed; no wrong answer state.

- **Python snippet:** filename `attention.py`. Full runnable script (walker lines 1–20 are the function; lines 22–29 are mirrored by the verify card). Runnable as printed, tested with python3 + NumPy.

```python
import numpy as np
nh = 4

def attention(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b):
    B, T, C = x.shape                          # (2, 5, 64)
    hd = C // nh                               # 16
    qkv = x @ c_attn_w + c_attn_b              # (2, 5, 192)
    q, k, v = np.split(qkv, 3, axis=-1)        # three (2, 5, 64)
    q = q.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)   # (2, 4, 5, 16)
    k = k.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
    v = v.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(hd)       # (2, 4, 5, 5)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)  # above the diagonal
    scores = np.where(future, -1e10, scores)            # hide the future
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)                                  # future cells: exp(-1e10) = 0
    w = e / e.sum(axis=-1, keepdims=True)               # (2, 4, 5, 5), rows sum to 1
    out = w @ v                                         # (2, 4, 5, 16)
    out = out.transpose(0, 2, 1, 3).reshape(B, T, C)    # merge heads -> (2, 5, 64)
    return out @ c_proj_w + c_proj_b, w                 # (2, 5, 64), weights

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 64))
c_attn_w = rng.normal(scale=0.1, size=(64, 192)); c_attn_b = np.zeros(192)
c_proj_w = rng.normal(scale=0.1, size=(64, 64));  c_proj_b = np.zeros(64)
out, w = attention(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b)
print(out.shape, w.shape)                   # (2, 5, 64) (2, 4, 5, 5)
print(np.abs(w.sum(-1) - 1).max())          # 1.1102230246251565e-16
print(w[0, 0, 4].round(3))                  # [0.23  0.152 0.114 0.172 0.332]
```

  - **Expected output (verified):**
    ```
    (2, 5, 64) (2, 4, 5, 5)
    1.1102230246251565e-16
    [0.23  0.152 0.114 0.172 0.332]
    ```
  - **Point at:** the two shape-changing lines — `q = q.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)` (line 9) and `out = out.transpose(0, 2, 1, 3).reshape(B, T, C)` (line 19) — these are the reshape/transpose pair that bug `scrambled merge` breaks; and `return out @ c_proj_w + c_proj_b, w` (line 20), which returns the attention weights alongside the output so the row check can inspect them.

- **Numbers:** all verified with python3 + NumPy 2.5.4 (seed 0, `x (2, 5, 64)`, zero biases; `c_attn_w`/`c_proj_w` scaled 0.1 normals).
  - Shapes through the function: `x (2, 5, 64)` → `qkv (2, 5, 192)` → `q, k, v (2, 5, 64)` each → reshaped `(2, 5, 4, 16)` → transposed `(2, 4, 5, 16)` → `scores (2, 4, 5, 5)` → `future (5, 5) bool` with 10 `True` cells → `w (2, 4, 5, 5)` → `out (2, 4, 5, 16)` → merged `(2, 5, 64)` → final `out (2, 5, 64)`. `T(T − 1)/2 = 10` masked cells per grid; 40 weight rows (`2 × 4 × 5`).
  - Correct run: `out.shape (2, 5, 64)`, `w.shape (2, 4, 5, 5)`, max `|row sum − 1| = 1.1102230246251565e-16`; all future-cell weights exactly `0.0` (`exp(-1e10 - max)` underflows to 0.0 in float64); `w[0, 0, 0] = [1.0, 0.0, 0.0, 0.0, 0.0]`; `w[0, 0, 4] = [0.2298, 0.1520, 0.1143, 0.1723, 0.3317]` → 3dp `[0.230, 0.152, 0.114, 0.172, 0.332]`; column 4 (`w[0, 0, :, 4]`) = `[0.0, 0.0, 0.0, 0.0, 0.3317]`; `out[0, 1, :4] = [-0.0880, -0.1208, -0.2254, 0.5201]`; `out[0, 0, 0] = 0.1172`; max `|out|` difference to buggy merge `= 1.9069`.
  - Bug 1 — `missing ÷ √16`: shapes unchanged, max `|row sum − 1| = 2.220446049250313e-16` (passes); `w[0, 0, 4] = [0.1691, 0.0324, 0.0104, 0.0535, 0.7347]` → 3dp `[0.169, 0.032, 0.010, 0.053, 0.735]`; row 2 of head 3 (batch 0) goes from `[0.537, 0.200, 0.263, 0, 0]` to `[0.928, 0.018, 0.054, 0, 0]`; `w[0, 0, 0]` stays `[1, 0, 0, 0, 0]`.
  - Bug 2 — `upside-down mask` (`np.tril(ones, k=0)`): shapes unchanged, max `|row sum − 1| = 2.220446049250313e-16` (passes); `w[0, 0, 0] = [0.000, 0.4018, 0.0827, 0.1494, 0.3661]`; `w[0, 0, 4] = [0.2, 0.2, 0.2, 0.2, 0.2]`; `w[0, 1, 3]` goes from `[0.172, 0.283, 0.142, 0.402, 0]` to `[0, 0, 0, 0, 1]`.
  - Bug 3 — `scrambled merge` (`out.reshape(B, T, C)` without transposing back): `out.shape (2, 5, 64)` and `w` byte-identical to the good run (max row error `1.1102230246251565e-16`); `out[0, 1, :4] = [0.1193, -0.6793, -0.3373, -1.0024]` vs correct `[-0.0880, -0.1208, -0.2254, 0.5201]`; `out[0, 0, 0] = -0.1476` vs correct `0.1172`; bad merged row 0 of batch 0 equals head 0's positions 0–3 concatenated (verified), not the four heads of position 0.
  - Parameter counts: `c_attn` 64 × 192 + 192 = 12,480; `c_proj` 64 × 64 + 64 = 4,160; together 16,640 of a block's 49,984 (Tiny GPT-2 per-block total).

- **Hand-drawn details:**
  1. Two tape hinges across the gutter binding the code slip to the fold-out schematic; the schematic's `Scores` stage reuses the 3.1 folding-screen staircase glyph in miniature with `÷ 4` circled in red pencil.
  2. Shape tickets stamped in mono tags at each stage; the active stage's ticket is enlarged and double-underlined, with the line's microcopy pinned under it on a little paper tab.
  3. In bug mode: a red-pencil wavy underline beneath the injected code line, plus two green "still ✓" ticks stamped beside the margin prompt "Shape still (2, 5, 64). Rows still sum to 1." to dramatise the trap.
  4. A mint `✓` stamp across the verify card (`out (2, 5, 64) · rows = 1`) with a small arrow from line 20's `, w` to the line `w is what makes the row check possible`.

- **Avoid:** turning the walker into a syntax lecture (every line maps to one picture, one shape ticket and one short note); implying shape and row-sum checks catch all bugs (all three planted bugs pass both, which is the point); mixing `-np.inf` and `-1e10` (code uses `-1e10`, 3.1's grid writes `−∞` and says the code uses `-1e10`); dropping the returned `w` (Lesson 6's cache and this chapter's check both need it); using a bordered quiz card for the bug strip; letting the code slip push the page sideways at 608px (lines 1–20 fit; only the slip scrolls at 280px).

- **Implementation hints:** `Ch33NumPy.tsx`; `content/lesson3.ts` stores `ATTENTION_CODE` (the 29-line script string), `ATTENTION_FUNC_CODE` (lines 1–20 for the slip), `BUG_LINES` (line number + replacement text for the three bugs), `LINE_STAGE` (`1–6→1, 7→2, 8→3, 9–11→4, 12→5, 13–14→6, 15–17→7, 18→8, 19→9, 20→10`), `STAGES` (id, name, shape tag, representative line, note for each line), and precomputed seed-0 numbers for the verify card, symptom strips and reveals (all values in **Numbers**). State: `activeLine` (default 12), `bug` (`null | "scale" | "mask" | "merge"`), `revealed` (boolean). Render `CodeBlock` with `code={displayCode}`, `label="attention.py"`, `activeLine`, `onLineClick`, plus an `onKeyDown` wrapper for Up/Down/Home/End; wrap the reveal note in a `<p>` (body font) rather than `.g-feedback` so sentences over 10 words stay out of the handwritten face. Use `ShapeTag` plain tone for tickets, `MarginNote` for the margin prompt and fix line, `useReducedMotion` for swipes/stamps/wiggles. Grid: `md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]` with schematic stage buttons as tap shortcuts; stacks below 600px. `aria-live="polite"` status region for line, bug and check announcements.
