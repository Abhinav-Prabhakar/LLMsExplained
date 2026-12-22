# Lesson 3 — Attention with no curtain  (tab: "Both ways")

**Promise:** QKV with full visibility, the full score grid, 12 heads, and bidirectional attention in NumPy.

**Story:** By the end of Lesson 2 every slot carries one post-LayerNorm row; attention is where those rows finally talk. First each token projects a query, a key and a value, and the round table shows BERT's open seating: every seat can question every other, with a causal curtain offered only as a hatched comparison (3.0). Next the threads open into their arithmetic — dot products divided by √d turned into a full 6 × 6 square by softmax — and a score divider lets the learner feel a wider divisor flattening a row while a `Full grid / Causal` toggle counts what BERT does not mask (3.1). Then the 768-wide row is sliced into 12 heads of 64, each with its own `[CLS]` pattern: a tray of twelve numbered lenses compares head 4 with pinned head 9, and a merge toggle stitches 12 × 64 back to 768 before `Wo` (3.2). Finally `attention.py` gathers project → split → score → pad mask → softmax → mix → merge into one tested NumPy function, walked line by line on a split-flap departure board beside a tensor strip (3.3). Lesson 4's post-LN encoder block calls exactly this function.

**Visual world:** The shared notebook palette of Courses 01 and 02 (`#FBF7EE` paper, `#F4EEE0` paper-2, `#ECE3D0` desk, `#23201C` ink, `#6E675E` pencil, `#F6D64A` highlight, `#BFE3C6` mint), plus two recurring attention accents used as supports and never as the only cue: pen-blue `#2F5D8C` for query threads and the crystal pin, and marker-red `#C8462F` only inside the hatched `not BERT` causal curtain. Four physically different places, all sitting on open paper with no bordered outer card: an overhead round reading table with seven numbered name cards and a crystal query pin (3.0); a weaver's pattern card on a wooden stand with a threaded 6 × 6 grid and a wooden score divider (3.1); an optician's reading stand with a tray of twelve numbered magnifying lenses and a pinned head-9 card (3.2); and a Solari split-flap departure board in a quiet station hall with a narrow tensor strip and a taped line-10 slip (3.3). Every scene owns its chrome and differs from its neighbours: the oval table (3.0) is not the woven card (3.1), the lens tray (3.2) is not the split-flap board (3.3), and none of them is GPT-2's library slips / three-card fan, folding screen / softmax bar pane, reading lamps / colour-coded head showcase / split-merge slider, or bug-toggling annotated walker; none is Llama 3's tailor's cutting mat, louvre shutter, radio patch bay / GQA, or microscope scroll; none is 2.3's blackout blinds, 1.0's desk lamp or 6.3's poster. BERT-base dimensions run through every scene (`C = 768`, `H = 12`, `D = 64`), with Tiny asides (`C = 64`, `H = 4`, `D = 16`, 129,798 numbers).

**Code thread:** Four tested NumPy snippets sharing the canon tensor and weight names (`x, q, k, v, scores, attn, mixed, out, mask`; `Wq, Wk, Wv, Wo (C, C)`; `B, T, C, H` with `D = C // H`; biases `bq, bk, bv, bo (C,)` are omitted from teaching snippets and included in every parameter count). `qkv.py` (3.0): seed 0, `B, T, C, H = 1, 6, 8, 2`, `D = 4`; `(x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)` gives heads their own lane; `scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)`; stable softmax with no mask line → `(1, 2, 6, 4) (1, 2, 6, 6)`, row sums `1.0 1.0`, `non-zero cells: 72 of 72`. `scores.py` (3.1): seed 1, `T = 6, D = 4`; stable `softmax(x)`; `full = softmax(scores)` gives 36 cells, and the `np.triu(..., k=1)` + `np.where(future, -1e9, scores)` branch counts 21 causal cells only as a contrast; both print row sums `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`. `heads.py` (3.2): BERT-base dims `B, T, C, H = 1, 7, 768, 12`, `D = 64`; `merged = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)`; `out = merged @ Wo`; prints `heads 12 head_dim 64` and `(1, 12, 7, 64) (1, 12, 7, 7) (1, 7, 768) (1, 7, 768)`. `attention.py` (3.3): the complete `bert_attention(x, mask, Wq, Wk, Wv, Wo, H)` plus the 10-line demo on seed 0 (lines 16–25) with `B, T, C, H = 2, 5, 64, 4` and `mask = [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]`; lines 6–8 project, line 9 scores, line 10 the only mask `scores + (1 - mask)[:, None, None, :] * -1e9`, lines 11–12 stable softmax, line 13 `mixed`, line 14 `return mixed @ Wo, attn`; output `(2, 5, 64) (2, 4, 5, 5)` / `row sums: 1.0 1.0` / `pad weight max: 0.0`. Lesson 4's `block.py` embeds the same body inside its post-LN layer, and Lesson 6 scales the same shapes.

**Real result by the end:** The learner can explain what query, key and value each do, read any row of BERT-base's full 7 × 7 attention table as weights that sum to 1, and say why there is no causal curtain; compute a row of scaled scores `q · k / √d` through softmax on a full 6 × 6 square, feel the divider flatten or sharpen it (row 0 top weight 0.341 at divider 1.0 → 0.247 at 2.1), and count 36 full cells against 21 causal cells; explain 12 heads × 64 = 768, compare head 4's `[CLS]` row (0.62 on itself) with pinned head 9's (0.35 on the closing `[SEP]`), and describe the stitch `(T, 12, 64) → (T, 768) → @ Wo + bo`; and run the complete NumPy function `bert_attention`: `x (2, 5, 64)` with one padded batch row in → `out (2, 5, 64)` and `attn (2, 4, 5, 5)` out, all 40 attention rows summing to 1.0, padded key column weight 0.0 in batch 0, and 180 of 200 cells live.

---

## 3.0 — Q · K · V · "Questions, keys, values — no curtain."

- **Intro (one line, shown under the title):** Each token projects a query, key, and value. Since BERT reads both ways, every token may question every other.

- **Why this, now:** Lesson 2 left one LayerNorm'd row per slot — 64 numbers in Tiny, 768 in BERT-base — and attention is how those rows pass information to each other. Each token projects three views of its row: a query (what am I looking for?), a key (what do I offer?) and a value (what do I pass on if chosen?). A query meets every key and gets a weight; because BERT reads both ways there is no future to hide, so every seat at the table is visible to every other. GPT-2's causal curtain appears only as an off-by-default toggle so the learner can see, physically, the thing BERT does not have.

- **Main visual:** Open desk paper, no outer panel. An overhead round table drawn as a seeded rough ellipse (paper-2 fill, ink outline, faint pencil wood-grain arcs, a small centre pin mark) occupies the scene at 608px, roughly 520px wide × 440px tall inside the column. The chapter's order inside the component: prose paragraph in body font (with `no curtain` underlined by a drawn Swoosh) → table scene → weight list → shape strip → snippet → check.
  - **Seat cards (608px):** seven real `<button>` name cards placed around the oval with absolute percentage coordinates (centre 50% / 50%, radii ≈ 41% / 36%), clockwise from the top: seat 0 `[CLS]`, 1 `the`, 2 `cat`, 3 `[SEP]`, 4 `it`, 5 `slept`, 6 `[SEP]`. Each card is at least 76 × 44px: a cream paper tab with a punched thread hole, a mono seat number (`0`–`6`) and the token label, so the two `[SEP]` seats read `3 [SEP]` and `6 [SEP]`. Default query seat is 4 (`it`). The active card carries `aria-pressed="true"`, a double hand-drawn ink ring, and the **crystal query pin** (a faceted pen-blue prism with two white highlight lines) stuck into its centre; the hand-lettered label `query seat` sits beside it with a short leader. Non-active cards rest with a pencil edge.
  - **Threads:** an SVG overlay (`viewBox="0 0 608 440"`, `aria-hidden="true"`, pointer-events none) draws seven seeded pen-blue threads from the pin to every seat card — six are slightly bowed lines, the self-weight is a short loop leaving the card and curving back into it. Stroke width scales as `1.2 + 3.6 × weight`. Each thread carries a small paper label chip around 55% of its length showing `{token} {weight}`, anchored to its target seat. Default row 4 labels (exact strings): `cat 0.46`, `slept 0.22`, `it 0.12`, `[SEP] 0.07` (seat 6), `[CLS] 0.06`, `the 0.04`, `[SEP] 0.03` (seat 3). Pinned open-table values are stored to 2dp and rendered with `.toFixed(2)` (so `0.10`, `0.20`, `0.30` keep their trailing zero).
  - **Curtain mode:** the `Toggle` sits in a control row above the table (label `Causal curtain`, `offText` `Open table`, `onText` `Causal curtain`, default off) with a small hatched swatch beside it labelled `not BERT`. With the curtain on, a diagonal-hatched curtain overlay (SVG pattern `b3-qkv-hatch`, scalloped lower edge, pen outline) covers every seat with index > query; each hidden card is hatched and stamped `hidden`; hidden threads are removed and their list rows show `0` plus the `hidden` tag. Visible weights are the active row sliced `0..q` and renormalised; for query 4, `cat 0.648`, `it 0.169`, `[CLS] 0.085`, `the 0.056`, `[SEP] 0.042`, and `slept` shows `0` with `hidden` (seat 6 likewise hidden). Renormalised values use `.toFixed(3)`.
  - **Weight list (plain text under the table, the accessible equivalent of the SVG):** small hand-lettered heading `weights`; seven rows in seat order (`0 [CLS] 0.06` …). Open query 4 lists `0.06, 0.04, 0.46, 0.03, 0.12, 0.22, 0.07`; causal query 4 lists `0 [CLS] 0.085`, `1 the 0.056`, `2 cat 0.648`, `3 [SEP] 0.042`, `4 it 0.169`, `5 slept 0 · hidden`, `6 [SEP] 0 · hidden`.
  - **Shape strip below the list:** plain row of `ShapeTag`s joined by small drawn arrows: `x (1, 7, 768)` → `q, k, v (1, 12, 7, 64)` → `scores (1, 12, 7, 7)`; small aside `Tiny: 4 heads × 16`; bias tag `+ bq, bk, bv, bo (in counts · omitted in snippets)`. The hand-written margin note `no seat is hidden` sits beside the table rim in open mode (pencil arrow touching the threads on both sides of the active seat); in curtain mode the note swaps to `not BERT` beside the curtain.
  - **480px:** table radii tighten (rx 38% / ry 34%, height ~380px) and seat cards shrink to 68 × 44px while all seven stay on the oval; chip labels use 11px mono; the shape strip wraps to two lines (`x (1, 7, 768) → q, k, v (1, 12, 7, 64)` / `→ scores (1, 12, 7, 7)`), with the tiny aside and bias tag on the second line; the margin note moves directly above the shape strip.
  - **350px:** the oval and threads are removed; the scene becomes a row of 7 seat chips (real buttons wrapping 4 + 3, each ≥ 44px tall and ≥ 44px wide, showing seat number + token) above a 7-row weight list. The crystal pin is drawn inline on the active chip plus the label `query seat`. Each list row shows `{seat} {token}`, a slim hand-drawn weight bar, and the value; in curtain mode, chips for seats > q get the hatched fill and a visible `hidden` tag, and their list rows show `0` + `hidden` with no bar. Shape strip wraps; toggle sits above the chips.
  - **280px:** seat chips wrap 4 + 3 (each ≥ 44px × 44px); the active query's weights become a 2-column grid of seven `token value` pairs (4 + 3 rows; hidden entries show `0` and `hidden`); the three shape tags stack one per line with arrows turned to `↓`; the toggle wraps label above switch; tiny aside and bias tag each take a full-width line. Nothing overflows sideways; only the code slip may scroll.
  - **Motion and reduced-motion static pose:** the complete at-rest pose is default query 4 (`it`), `Open table`, all seven threads drawn with their 2dp labels, the weight list, shape strip and `no seat is hidden` note visible. Optional thread draw-on (`stroke-dashoffset`, ≤ 240ms), chip fade (≤ 120ms stagger) and curtain drop (≤ 220ms) live only inside `@media (prefers-reduced-motion: no-preference)`; under reduced motion (and at rest before any interaction) every thread, chip and label is already fully drawn, and clicks/toggle snap instantly with no timers.

- **Interaction:**
  - **Initial state:** `query = 4` (`it`); `causal = false` (`Open table`); all seven threads and chips drawn from row 4 of the pinned 7 × 7 table; weight list open; shape strip and margin note `no seat is hidden` visible.
  - **Controls:**
    1. Seven seat buttons in `role="group" aria-label="Choose the query seat"`, each a native `<button aria-pressed>`; targets ≥ 44px. Unique accessible labels: `make cat the query`, `make slept the query`, `make it the query`, `make [CLS] the query`, and for the repeated/ambiguous tokens `make the query seat 1 (the)`, `make the query seat 3 ([SEP])`, `make the query seat 6 ([SEP])`. Selecting a card sets `query` to that seat; the crystal pin moves; threads, chips and weight list re-render from the new row (open) or renormalised `0..q` slice (causal). Enter/Space.
    2. `Toggle` `Causal curtain` (`id="b3-qkv-curtain"`, label `Causal curtain`, `offText` `Open table`, `onText` `Causal curtain`, `checked` default `false`, switch target ≥ 44px). On: the hatched curtain drops over seats > query, hidden cards carry the `hidden` stamp, hidden threads are removed, and visible weights renormalise via `causalRow(q)` (slice row `0..q`, divide by its sum; `0.06 + 0.04 + 0.46 + 0.03 + 0.12 = 0.71` for query 4). Off: the full pinned row returns.
    3. Nothing else is interactive; the hatched `not BERT` swatch, shape strip, bias tag and prose are static.
  - **State transitions:** changing the query while the curtain is on keeps it on and re-slices at the new q (query 0 → only `[CLS] 1.000` visible, seats 1–6 `hidden`; query 6 → no hidden seats and the row is unchanged because the full row sums to 1). Toggling the curtain never changes the selected query.
  - **Keyboard, tap, aria:** seat buttons are native buttons (Tab/Enter/Space, `aria-pressed`); `Toggle` is the kit `role="switch"` button (Space/Enter); no drag and no hover-only values. The weight list is a plain output (`<ol aria-label="Attention weights for it as query">`-style label updated with seat + mode), with the threads SVG `aria-hidden="true"`. No live region in the demo scene — this chapter's single `aria-live="polite"` region belongs to the check. Never colour-only: weights are printed, hidden seats say `hidden`, and the active card has an ink ring and pin, not only a tint.

- **Copy:**
  - **Prose (61 words counted, verbatim from BRIEF):** "Each token makes three projections: a query (what I'm looking for), a key (what I offer) and a value (what I pass on if chosen). A query meets every key and gets a weight. GPT-2 pins a curtain over the future; BERT leaves the whole table open, so every seat can talk to every other seat — both directions, no curtain."
  - **Labels & diagram text (excluded from count):** `query seat`; `weights`; seat cards `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`, `6 [SEP]`; `Causal curtain` toggle with ends `Open table` and `Causal curtain`; swatch label `not BERT`; thread labels for default query 4 `cat 0.46`, `slept 0.22`, `it 0.12`, `[SEP] 0.07`, `[CLS] 0.06`, `the 0.04`, `[SEP] 0.03`; hidden tag `hidden`; shape tags `x (1, 7, 768)` → `q, k, v (1, 12, 7, 64)` → `scores (1, 12, 7, 7)`; aside `Tiny: 4 heads × 16`; bias tag `+ bq, bk, bv, bo (in counts · omitted in snippets)`; snippet label `qkv.py`.
  - **Handwriting notes (all ≤ 10 words):** `no seat is hidden` (4); `not BERT` (2); `query seat` (2).

- **Check yourself:** Format: **tap-the-attention-grid**, three hand-sketched 8 × 8 mini-grids drawn on a torn strip of paper in the page flow after the snippet (no bordered quiz card, no fresh-grid value quiz): strip label `T = 8 tokens · no future, no curtain`.
  - **Prompt (exact):** "T = 8 tokens. No future, no curtain. Which grid matches BERT's attention?"
  - **Options (three real `<button>` tiles ≥ 44px tall, each with an inline SVG 8 × 8 grid + visible text label; three across at 608px, stacked full width below 350px):**
    - A — drawn 8 × 8 square with all 64 cells inked/woven; label `Full square · 64 cells`. **Correct.**
    - B — drawn 8 × 8 square with the lower triangle plus diagonal inked (36 cells) and the upper triangle left blank; label `Triangle + diagonal · 36 cells`.
    - C — drawn 8 × 8 square with only the strict lower triangle inked (28 cells; diagonal blank too); label `Strict triangle · 28 cells`.
  - **On correct (A):** a mint drawn tick (inline SVG) beside A plus a small drawn mint stamp `full square`, and this body-font explanation in the result line: "Right — 8 × 8 = 64 cells. No seat hides from another, so every one of the 64 cells can carry weight." The reveal line appears beneath once solved, body font: "A — 64 cells: every query looks at all 8 tokens, itself included." All three tiles stay enabled so retries remain open; `aria-pressed` marks the most recent pick.
  - **Gentle nudges on miss (hand face, exact strings; the picked tile gets a pencil underline, never a cross or red mark):**
    - B: "That's a causal triangle — GPT-2's pattern. BERT has no future to hide."
    - C: "Strict triangle blocks the diagonal too. In BERT a token can look at itself and both sides."
  - **Keyboard, tap, aria-live:** three native `<button aria-pressed>` inside `role="group" aria-label="Choose BERT's attention grid for 8 tokens"`; Tab/Enter/Space; tiles ≥ 44px tall at every width (≥ 120px tall at 280px when stacked). The chapter's single `aria-live="polite"` region sits on the result line and announces each nudge or the correct sentence once; the reveal line is plain text beside it, not a second live region. Retries are free; no failure count is stored; never colour-only (mini-grids differ by drawn shape, letter tag, and text label; feedback carries words and a mint drawn tick or pencil underline).

- **Python snippet:** filename `qkv.py`. Runnable as printed, tested with python3 3.15 + NumPy 2.5.4.

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 6, 8, 2
D = C // H
x = rng.normal(0, 1, (B, T, C))                           # (1, 6, 8)
Wq, Wk, Wv = (rng.normal(0, 0.3, (C, C)) for _ in range(3))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)    # (1, 2, 6, 4)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)         # (1, 2, 6, 6)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)                       # full: no mask
print(q.shape, scores.shape)
print("row sums:", round(float(attn.sum(-1).min()), 3), round(float(attn.sum(-1).max()), 3))
print("non-zero cells:", int((attn > 0).sum()), "of", attn.size)
```

  - **Exact output (verified):**

```
(1, 2, 6, 4) (1, 2, 6, 6)
row sums: 1.0 1.0
non-zero cells: 72 of 72
```

  - **Point at:** `.reshape(B, T, H, D).transpose(0, 2, 1, 3)` — heads get their own lane, turning `(1, 6, 8)` into `(1, 2, 6, 4)`; and the absence of any `triu`/mask line before softmax — there is nothing to hide, so every one of the 72 cells carries weight. The snippet's `(1, 2, 6, 4)` is a tiny shape demo on `C = 8, H = 2`; the scene shows BERT-base tags, and the snippet omits the projection biases that BERT has and counts.

- **Numbers & provenance:** every value comes from canon in `BRIEF.md`, `src/bert/data.ts`, or the verified snippet run above.
  - Pinned 7 × 7 weight table (canon; tokens in order `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`, `6 [SEP]`; each row sums to 1.00, verified):
    - row 0 `[0.22, 0.08, 0.14, 0.05, 0.07, 0.12, 0.32]`
    - row 1 `[0.10, 0.18, 0.30, 0.04, 0.06, 0.08, 0.24]`
    - row 2 `[0.09, 0.12, 0.28, 0.03, 0.10, 0.26, 0.12]`
    - row 3 `[0.20, 0.06, 0.10, 0.18, 0.08, 0.10, 0.28]`
    - row 4 `[0.06, 0.04, 0.46, 0.03, 0.12, 0.22, 0.07]` (default query `it`)
    - row 5 `[0.05, 0.03, 0.20, 0.02, 0.30, 0.18, 0.22]`
    - row 6 `[0.25, 0.05, 0.12, 0.10, 0.08, 0.15, 0.25]`
  - Default query 4 thread labels: `cat 0.46`, `slept 0.22`, `it 0.12`, `[SEP] 0.07` (seat 6), `[CLS] 0.06`, `the 0.04`, `[SEP] 0.03` (seat 3) — row 4, sorted by weight; 2dp labels exactly as canon.
  - Causal-renormalised rows, computed in Python from the pinned rows (`causalRow(q)` = slice `0..q`, divide by sum, 3dp): q0 `[1.000]`; q1 `[0.357, 0.643]`; q2 `[0.184, 0.245, 0.571]`; q3 `[0.370, 0.111, 0.185, 0.333]`; q4 `[0.085, 0.056, 0.648, 0.042, 0.169]` (canon strings: `cat 0.648`, `it 0.169`, `slept` 0 hidden); q5 `[0.064, 0.038, 0.256, 0.026, 0.385, 0.231]`; q6 equals row 6. Query 4's visible raw slice sums to 0.71.
  - Shapes (BERT-base from `data.ts`: `embd 768`, `heads 12`, `headDim 64`): `x (1, 7, 768)`, `q, k, v (1, 12, 7, 64)`, `scores (1, 12, 7, 7)`; 12 × 64 = 768. Tiny (`TINY.heads = 4`, `TINY.headDim = 16`): `4 × 16 = 64`.
  - Snippet run (`qkv.py`, seed 0, `B, T, C, H = 1, 6, 8, 2`, `D = 4`): q `(1, 2, 6, 4)`; scores `(1, 2, 6, 6)`; row sums 1.0 and 1.0; `72 of 72` non-zero cells (= 1 × 2 × 6 × 6). Output pasted from the run.
  - Check counting (canon): T = 8 → full square 8 × 8 = 64 cells; triangle + diagonal = 8 × 9 / 2 = 36; strict triangle = 36 − 8 = 28.

- **Hand-drawn details:**
  1. Crystal query pin: a faceted pen-blue prism pinned into the active seat card with a small grey shadow and the hand-lettered tag `query seat`; it moves with the selection so it always marks which row the threads come from.
  2. Arrow note `no seat is hidden` along the outer rim, with two short pencil arrows pointing to the threads on the clockwise and anticlockwise sides of the active seat.
  3. Taped bias tag `+ bq, bk, bv, bo (in counts · omitted in snippets)` next to the shape strip, linked by a tiny `+` mark so nobody reads the bias-free teaching snippet as a bias-free model.
  4. Hatched curtain swatch labelled `not BERT` beside the toggle; when switched on, the same diagonal hatching covers hidden cards and each carries a stamped `hidden` tag. The self-thread loop is drawn as a small hand-drawn loop from the pin back to the same card.

- **Avoid:** GPT-2 3.0's library slips, spine labels or three-card fan; Llama 3.0's tailor's cutting mat; 3.2's lens tray or 6.0's chutes; 3.1's woven grid showing up here; using "self-attention" to mean causal; presenting the causal curtain as BERT's behaviour or leaving it on by default; adding any `triu`/causal line to the snippet; showing raw scores in this chapter (the scene shows the resulting weights; scores belong to 3.1); claiming BERT has no biases; letting the two `[SEP]` seats collapse into one indistinguishable card; relying on thread colour alone (every weight is printed); wrapping the table in a bordered panel; padding open-table weights to 3dp (`0.460` breaks the canon strings; use `.toFixed(2)` open, `.toFixed(3)` causal).

- **Implementation hints:**
  - **Builder files:** `src/bert/chapters/lesson3/Ch3_0Qkv.tsx`; styles in `src/bert/chapters/lesson3/lesson.css` under `.b3-qkv-…`, with every keyframe using the `b3-` prefix (`@keyframes b3-qkv-thread-draw`, `b3-qkv-chip-fade`, `b3-qkv-curtain-drop`) and custom properties `--b3-qkv-…`; pinned table, seat tokens, snippet string and `causalRow()` in `src/bert/chapters/lesson3/parts.tsx`.
  - **Imports (from `src/bert/chapters/lesson3/Ch3_0Qkv.tsx`):**
    - `import { useState } from "react";`
    - `import { Toggle } from "../../../components/Toggle";`
    - `import { Sketch, Swoosh } from "../../../components/Doodle";`
    - `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`
    - `import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";`
    - `import { roughEllipse, roughLine } from "../../../lib/rough";`
    - `import { BERT_BASE, TINY } from "../../data";`
    - `import { QKV_CODE, QKV_OUT, SEATS, WEIGHTS, causalRow } from "./parts";`
    - `import "./lesson.css";`
    - Import only what you use (`noUnusedLocals`); `Py`/`HintMark` only if actually rendered.
  - **State:** `const [query, setQuery] = useState(4); const [causal, setCausal] = useState(false);`. Constants: `WEIGHTS: readonly (readonly number[])[]` (7 × 7 pinned), `SEATS = ["[CLS]", "the", "cat", "[SEP]", "it", "slept", "[SEP]"]`. Pure helper `causalRow(q: number): number[]` returns the renormalised prefix (divide `WEIGHTS[q].slice(0, q + 1)` by its sum) and callers pad hidden seats with `0` + `hidden`. Render open weights with `w.toFixed(2)` and causal weights with `w.toFixed(3)`; never let JS trim `0.10` to `0.1`.
  - **Layout/responsive:** root `.b3-qkv` has `container-type: inline-size`. Breakpoints: `@container (max-width: 520px)` → 480 layout; `@container (max-width: 380px)` → 350 layout (hide the SVG oval/thread overlay, show the chip row + list); `@container (max-width: 300px)` → 280 layout (4 + 3 chips, 2-column weight grid, stacked shapes). At ≥ 381px, seat buttons are absolutely positioned over the oval using percentage `left`/`top`; threads and chips share an SVG overlay with `viewBox="0 0 608 440"` and placed chips as HTML positioned by the same percentage coordinates. Seed every rough path stably: `table-rim`, `seat-ring-${i}`, `thread-${query}-${i}`, `curtain-hatch-${i}`, `crystal-facet`.
  - **Motion:** define the complete static pose outside any media query (default query 4, `Open table`, all threads and labels). Put only optional thread draw-on (`stroke-dashoffset`, ≤ 240ms), chip fade (≤ 120ms stagger) and curtain drop (≤ 220ms) inside `@media (prefers-reduced-motion: no-preference)`. State changes are immediate in both modes. No timers needed; no live region in the scene.
  - **A11y:** seat buttons ≥ 44px with `aria-pressed` and unique `aria-label`s (`make cat the query`, `make the query seat 3 ([SEP])`, etc.); `Toggle` ≥ 44px; SVG overlay `aria-hidden="true"`; weight list carries an updating `aria-label` (`Attention weights for it as query, open table` / `… causal curtain`); single `aria-live="polite"` region reserved for the check.

---

## 3.1 — Scores · "A full grid of looks."

- **Intro (one line, shown under the title):** With no future to hide, the score matrix is a full square: every row spreads its attention over every token.

- **Why this, now:** 3.0 showed attention as weights on threads; this chapter opens the arithmetic that makes them. Every query dots against every key, the dot products are divided by √d so softmax stays responsive, and softmax turns one row of six scores into six weights that sum to 1. Because BERT has no future to hide, the grid is a complete 6 × 6 square — 36 live cells. The wooden `Score divider` makes the ÷ √d effect tangible (a wider divider flattens the row; a narrower one sharpens it), and the `Full grid / Causal` toggle shows the 21-cell triangle BERT does not use. The check is a live slider goal: push row 0's top weight below 0.25 and feel the row flatten.

- **Main visual:** Open desk paper with a single **weaver's pattern card** resting on a small wooden stand — one drawn paper-2 sheet with short warp-thread fringes along its top and bottom edges (no bordered UI panel, no nested boxes). Inside the component: prose paragraph in body font (underline `full square` with a drawn Swoosh) → pattern card with grid + controls → `scores ÷ d` line and readouts → snippet → goal slip → check.
  - **Grid (608px):** 6 × 6 cells. Column headers across the top show the six keys `[CLS]`, `the`, `cat`, `[SEP]`, `it`, `slept` with seat numbers `0`–`5` above them in 10–11px mono (this fixture is the 6-token sequence `[CLS] the cat [SEP] it slept`; there is no closing `[SEP]` here). Row buttons down the left are six real buttons (`0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`), each ~86 × 44px, ink-outlined tabs with `aria-pressed`; the active row gets a yellow highlighter wash and an ink underline. Cells are ~44 × 46px with 4px gaps: each shows the current weight to 3dp (e.g. `0.341`) in 11px mono, a hand-drawn weave shading (pen-blue tint at `alpha = 0.04 + 0.42 × weight` plus 0–4 short vertical warp / horizontal weft pencil ticks scaling with the weight), and a 2px highlight rule along the top of the active row. Magnitude is carried by the printed number and tick count, not tint alone. Cells are plain elements (not buttons).
  - **Causal mode:** cells above the diagonal are covered with diagonal weave hatching, show `·` in place of a weight, and are described as `hidden` in the grid's label; live cells (lower triangle + diagonal = 21 of 36) recompute by masking columns > row to `-1e9` before softmax at the current divider. At divider 1.0, row 0 collapses to `1.000` (with five `·` cells) and row 4 reads `[0.076, 0.084, 0.253, 0.170, 0.417, ·]`.
  - **Controls column (608px, right of the card, ~200px):** kit `Slider` labelled `Score divider` (id `b3-scores-divider`, min 0.5, max 3.0, step 0.1, default 1.0, minLabel `0.5`, maxLabel `3.0`, wrapped in a ≥ 44px touch row; `valueText` `divider 1.0, top weight 0.341`, template `divider ${d.toFixed(1)}, top weight ${top.toFixed(3)}`); beneath it the ruled mono `scores ÷ d` line for the active row (`scores ÷ 1.0: 2.0, 1.8, 1.2, 0.8, 0.4, 0.2` at default); then `Toggle` `Grid` (id `b3-scores-grid`, label `Grid`, `offText` `Full grid`, `onText` `Causal`, default off); then the plain readout `row 0 top weight 0.341` (dynamic `row {r} top weight {top}`); then the note `rows sum to 1`, the cell legend `weight (3dp)`, and the hand-written margin note `÷ √d keeps dot products calm` with a pencil arrow to the divider.
  - **480px:** the grid card spans the content width with row buttons still on the left (cells ~46px wide); the controls sit directly below the card in a compact strip — slider on its own row, then toggle + readout + legend on one wrapped row, `scores ÷ d` line beneath the slider; the margin note tucks under the card.
  - **350px:** row buttons move above the grid as wrapping chips (`0 [CLS]` … `5 slept`, ≥ 44px tall, wrapping 3 + 3); the grid spans full width as 6 equal columns (cells ≈ 49 × 46px, 4px gaps) headed by seat numbers; causal hidden cells show `·`; all controls stack below full width; legend and notes wrap to two lines. No horizontal scroll.
  - **280px:** the numbered grid is replaced by a **mini 6 × 6 shade matrix** (6 columns of ~34px cells with tint + weave ticks only, `aria-hidden="true"`) above a **row-cell list of 6 chips** for the active row (at the default row 0: `[CLS] 0.341`, `the 0.279`, `cat 0.153`, `[SEP] 0.103`, `it 0.069`, `slept 0.056`), each chip ≥ 44px tall, laid out as 2 columns × 3 rows; causal hidden chips read `· hidden` in place of the number. Row buttons wrap 3 + 3 (each ≥ 44px tall and wide); slider, toggle, `scores ÷ d` line, readout, note and legend stack full width. The grid keeps a complete dynamic `aria-label` in every layout so the mini matrix never hides information.
  - **Motion and reduced-motion static pose:** the complete at-rest pose is row 0 (`[CLS]`), divider 1.0, `Full grid`, all 36 cells printed with the row-0 weights `0.341, 0.279, 0.153, 0.103, 0.069, 0.056`, readout `row 0 top weight 0.341`, `scores ÷ 1.0` line and notes visible. Only optional 140ms cell tint/hatch transitions and a 120ms readout flash sit inside `@media (prefers-reduced-motion: no-preference)`; under reduced motion (and at rest) everything above is fully shown, the slider moves instantly, and toggling `Causal` snaps the 21 live cells/21 hatched cells with no animation.

- **Interaction:**
  - **Initial state:** `row = 0` (`[CLS]`), `divider = 1.0`, `causal = false` (`Full grid`); grid shows the divider-1.0 weights for all six rows; readout `row 0 top weight 0.341`; slider `valueText` `divider 1.0, top weight 0.341`; `scores ÷ 1.0` line shows row 0 raw scores; all 36 cells live.
  - **Controls:**
    1. Six row buttons in `role="group" aria-label="Choose the query row"` (native `<button aria-pressed>`, labels `0 [CLS]` … `5 slept`, ≥ 44px). Selecting row r moves the highlighter wash and active-row rule, and updates the readout (`row {r} top weight {top}`), the `scores ÷ d` line (raw row r) and the grid `aria-label`. Row selection never changes divider or mode.
    2. `Slider` `Score divider` (native range, min 0.5, max 3.0, step 0.1, default 1.0; arrows/PageUp/PageDown/Home/End work). On change, normalise the value to one decimal (`Math.round(v * 10) / 10`) and recompute every cell live: full mode `softmax(RAW[r].map(s => s / divider))` using `softmax` from `data.ts`; causal mode maps columns `> r` to `-1e9` before `softmax`. Readout and `valueText` update to `divider {d.toFixed(1)}, top weight {top.toFixed(3)}`; the `scores ÷ d` line shows `RAW[row].map(s => s / d)` (at 1.0 row 0 → `2.0, 1.8, 1.2, 0.8, 0.4, 0.2`; at 2.1 row 0 → `0.95, 0.86, 0.57, 0.38, 0.19, 0.10`). Toggling causal keeps the current divider and row.
    3. `Toggle` `Grid` (`id="b3-scores-grid"`, label `Grid`, `offText` `Full grid`, `onText` `Causal`, default `false`, ≥ 44px). On: 21 live cells of 36, upper triangle hatched + `·`, weights renormalised per row over columns 0..r at the current divider; row 0 collapses to `1.000`. Off: full square restored.
    4. Nothing else is interactive; cells are plain elements. The grid is `role="img"` with a dynamic `aria-label` summarising row, mode, divider and all six weights (e.g. `Attention weights for row 0, [CLS], full grid, divider 1.0: 0.341, 0.279, 0.153, 0.103, 0.069, 0.056; row sum 1.000`).
  - **State transitions:** divider, row and mode are independent; changing divider while causal flattens the kept lower-triangle weights; the `row sum` readout is always `1.000` because it is computed from unrounded weights before display rounding (never sum the displayed 3dp numbers — row 0 at divider 1.0 displays `0.341 + 0.279 + 0.153 + 0.103 + 0.069 + 0.056 = 1.001` due to rounding, while the true sum is exactly 1.000).
  - **Keyboard, tap, aria:** native `<input type="range">` via `Slider` (arrows/Home/End), row buttons and `Toggle` are native buttons (Enter/Space); no drag-only affordance; the slider sits in a ≥ 44px touch row and row buttons/toggle are ≥ 44px. In-scene output is plain text (no live region; the chapter's single polite region belongs to the check). Never colour-only: every cell prints its 3dp weight (or `·` + hatch in causal), tick counts scale with weight, and row selection is marked by `aria-pressed` + highlight rule + ink underline.

- **Copy:**
  - **Prose (58 words counted, verbatim from BRIEF):** "Attention scores are dot products: each query meets every key, scaled by 1/√d. Softmax turns one row of six scores into six weights that sum to 1. With no future to hide, all 36 cells of the 6 × 6 grid stay live — the full square. A bigger divider flattens the row; a smaller one sharpens it."
  - **Labels & diagram text (excluded from count):** `Score divider`; row buttons `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`; column headers `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`; toggle `Full grid` / `Causal` (label `Grid`); `weight (3dp)`; `row 0 top weight 0.341` (dynamic `row {r} top weight {top}`); `rows sum to 1`; `scores ÷ d` line prefix (`scores ÷ 1.0: 2.0, 1.8, 1.2, 0.8, 0.4, 0.2` at default); `·` in causal hidden cells; `row sum 1.000`; snippet label `scores.py`.
  - **Handwriting notes (all ≤ 10 words):** `÷ √d keeps dot products calm` (6); `rows sum to 1` (4).

- **Check yourself:** Format: a live slider goal on a torn **weaver's tie-on goal slip** pinned in the page flow below the snippet — `goal slip · row 0 · [CLS] · full grid` — independent of the scene's row picker and toggle so the goal is always row 0 in full grid. The slip shows row 0's six live weights large (3dp), the top weight, the prompt, a native slider and tap steppers, a visible feedback line, and the mint stamp once earned.
  - **Prompt (exact):** "Slide Score divider until row 0's top weight drops below 0.25."
  - **Control on the slip:** kit `Slider` labelled `Score divider` (id `b3-goal-divider`, min 0.5, max 3.0, step 0.1, default 1.0, minLabel `0.5`, maxLabel `3.0`, `valueText` = `aria-valuetext` e.g. `divider 2.1, top weight 0.247` using the scene's `divider ${d.toFixed(1)}, top weight ${top.toFixed(3)}` template, in a ≥ 44px touch row); plus two tap/keyboard fallback buttons `−` and `+` (≥ 44px, `aria-label` `decrease divider by 0.1` / `increase divider by 0.1`, clamped at 0.5 / 3.0 with disabled ends) stepping 0.1. Row 0 weights are recomputed with the same local `softmax(RAW[0].map(s => s / goalDivider))`.
  - **Not-yet feedback while top weight stays ≥ 0.25 (live value; line updates at each stop, not on every slider emission):** template "Not yet — {top} at {divider} is still above 0.25. Nudge the divider a little higher." Default render at 1.0: "Not yet — 0.341 at 1.0 is still above 0.25. Nudge the divider a little higher." Canonical render at 2.0 (exact string from BRIEF): "Not yet — 0.251 at 2.0 is still above 0.25. Nudge the divider a little higher." (at 1.9 the top is 0.256 and at 2.1 it is 0.247). This line is visible plain text, not the live region.
  - **On pass (top weight `< 0.25` on unrounded weights):** first reached at divider 2.1 (top 0.24702; divider 2.0 gives 0.25126, above 0.25; divider 3.0 gives 0.222). Mint drawn stamp (inline SVG tick + stamp word `stamped`) beside the top weight, and the body-font pass line with live values: canonical render at 2.1 (exact string from BRIEF) "Split — 0.247 is under 0.25. A wider divider flattens the row: 0.341 → 0.247." If the learner jumps straight to a larger divider (e.g. 2.5 → 0.234), use the same sentence with live values: "Split — 0.234 is under 0.25. A wider divider flattens the row: 0.341 → 0.234." The stamp persists once earned (sliding back above 0.25 never removes it); the live weight row keeps updating as the slider moves.
  - **Reveal (shown beneath the pass line once earned, body font):** "Dividing scores by 2.1 before softmax drops the top weight from 0.341 to 0.247 — under 0.25."
  - **Aria-live:** the chapter's single `aria-live="polite"` region announces the pass sentence once at the threshold crossing — never at every 0.1 step; the per-step feedback line and `aria-valuetext` handle the rest. After the stamp is earned nothing is re-announced.
  - **Keyboard, tap, retries:** native range input handles arrows/PageUp/PageDown/Home/End; `−` / `+` buttons are ≥ 44px tap fallbacks; all targets keyboard-operable with the shared focus ring. Retries and exploration are always free: there is no failure state, no stored miss, and the goal stays achievable from any divider; never colour-only (pass state carries a drawn mint stamp + the sentence + the printed top weight).

- **Python snippet:** filename `scores.py`. Runnable as printed, tested with python3 3.15 + NumPy 2.5.4.

```python
import numpy as np

rng = np.random.default_rng(1)
T, D = 6, 4
q, k = rng.normal(0, 1, (T, D)), rng.normal(0, 1, (T, D))
scores = q @ k.T / np.sqrt(D)                  # (6, 6) full square

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

full = softmax(scores)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
causal = softmax(np.where(future, -1e9, scores))
print("full  :", int((full > 0).sum()), "cells, row sums", np.round(full.sum(1), 1).tolist())
print("causal:", int((causal > 1e-6).sum()), "cells, row sums", np.round(causal.sum(1), 1).tolist())
```

  - **Exact output (verified):**

```
full  : 36 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
causal: 21 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

  - **Point at:** `full = softmax(scores)` — BERT's full square, 36 live cells; the `causal` lines (`np.triu(..., k=1)` + `np.where(future, -1e9, scores)`) exist only to count what BERT is not doing (21 cells = 6 + 5 + 4 + 3 + 2 + 1). The UI grid uses its pinned raw-score fixture from canon, not this seed-1 draw.

- **Numbers & provenance:** every value comes from canon, `src/bert/data.ts` (`softmax` for live maths), or verified local computations from the pinned raw scores.
  - Pinned 6 × 6 raw scores (canon; tokens `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`):
    - row 0 `[2.0, 1.8, 1.2, 0.8, 0.4, 0.2]`
    - row 1 `[1.6, 2.1, 1.5, 0.7, 0.5, 0.3]`
    - row 2 `[1.0, 1.9, 2.3, 1.1, 0.6, 0.4]`
    - row 3 `[0.9, 0.8, 1.4, 2.0, 1.2, 0.7]`
    - row 4 `[0.5, 0.6, 1.7, 1.3, 2.2, 1.9]`
    - row 5 `[0.3, 0.4, 0.8, 1.5, 1.7, 2.1]`
  - Full-grid weights at divider 1.0 (3dp; rows 0–2 pinned in canon, rows 3–5 verified live from the pinned raw scores; each unrounded row sums to 1.000):
    - row 0 `[0.341, 0.279, 0.153, 0.103, 0.069, 0.056]` (4dp `[0.3405, 0.2788, 0.1530, 0.1026, 0.0688, 0.0563]`)
    - row 1 `[0.219, 0.361, 0.198, 0.089, 0.073, 0.060]`
    - row 2 `[0.106, 0.260, 0.388, 0.117, 0.071, 0.058]`
    - row 3 `[0.115, 0.104, 0.189, 0.344, 0.155, 0.094]`
    - row 4 `[0.058, 0.064, 0.193, 0.130, 0.319, 0.236]`
    - row 5 `[0.058, 0.064, 0.096, 0.193, 0.236, 0.352]`
  - Row 0 divider sweep, top weight (canon; verified): 0.5 → 0.492; 1.0 → 0.341; 2.0 → 0.251 (0.25126); 2.1 → 0.247 (0.24702); 3.0 → 0.222 (0.22187). Nearby stops verified: 1.9 → 0.256; 2.2 → 0.243; 2.5 → 0.234. Row 0 full weight vectors at check stops: 2.0 `[0.251, 0.227, 0.168, 0.138, 0.113, 0.102]`; 2.1 `[0.247, 0.225, 0.169, 0.139, 0.115, 0.105]`; 3.0 `[0.222, 0.208, 0.170, 0.149, 0.130, 0.122]`.
  - Causal weights at divider 1.0 (canon + verified from pinned raw scores; 21 live cells of 36): row 0 `[1.000]`; row 1 `[0.378, 0.622]`; row 2 `[0.140, 0.345, 0.515]`; row 3 `[0.152, 0.138, 0.251, 0.458]`; row 4 `[0.076, 0.084, 0.253, 0.170, 0.417]`; row 5 `[0.058, 0.064, 0.096, 0.193, 0.236, 0.352]`.
  - Snippet run (`scores.py`, seed 1, `T = 6, D = 4`): `full  : 36 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`; `causal: 21 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`. Output pasted from the run. 21 = 6 + 5 + 4 + 3 + 2 + 1; 36 = 6 × 6.

- **Hand-drawn details:**
  1. Woven pattern card: short warp-thread fringes along the top and bottom card edges and 0–4 warp/weft pencil ticks inside each cell, so the grid reads as cloth whose density matches its weights.
  2. Wooden `Score divider` rail: a drawn ruler-like slider track with a brass thumb, hand-pencilled `÷ √d` beside it and the ruled `scores ÷ d` line directly underneath; the thumb's current value is printed in ink.
  3. Margin note `÷ √d keeps dot products calm` with a pencil arrow touching the slider, plus the note `rows sum to 1` bracketed to the readout.
  4. In Causal mode, a hatched weave curtain covers the upper triangle with a small text tag `21 live` beside the corner, while hidden cells print `·`; a pencil underline under the passing top weight on the goal slip (`0.247` at the canonical 2.1 crossing) marks it.

- **Avoid:** GPT-2 3.1's folding room-divider screen, softmax bar pane or fresh-grid quiz; Llama 3.1's louvre/shutter mask; 2.3's blackout blinds; 3.0's round table (this chapter's chrome is the woven card and grid); making Causal the default or implying it is BERT's mask; hiding the raw scores when the divider moves (keep the `scores ÷ d` line); summing displayed 3dp cells and showing a row sum of 1.001; inventing a 7th token (the fixture is 6 tokens `[CLS] the cat [SEP] it slept`); duplicating the goal slip's slider label without its own id (`b3-goal-divider` vs scene `b3-scores-divider`); using a hard-coded feedback sentence that disagrees with the live divider/top weight.

- **Implementation hints:**
  - **Builder files:** `src/bert/chapters/lesson3/Ch3_1Scores.tsx`; styles in `src/bert/chapters/lesson3/lesson.css` under `.b3-scores-…`, with every keyframe using the `b3-` prefix (`@keyframes b3-scores-cell-tint`, `b3-scores-readout-flash`) and custom properties `--b3-scores-…`; `RAW_SCORES`, `SCORES_CODE`, `SCORES_OUT` and a pure `goalTop(divider)` helper in `src/bert/chapters/lesson3/parts.tsx`.
  - **Imports (from `src/bert/chapters/lesson3/Ch3_1Scores.tsx`):**
    - `import { useState } from "react";`
    - `import { Slider } from "../../../components/Slider";`
    - `import { Toggle } from "../../../components/Toggle";`
    - `import { Sketch, Swoosh } from "../../../components/Doodle";`
    - `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`
    - `import { MarginNote } from "../../../gpt2/kit/ui";`
    - `import { roughLine, roughRect } from "../../../lib/rough";`
    - `import { softmax } from "../../data";`
    - `import { RAW_SCORES, SCORES_CODE, SCORES_OUT } from "./parts";`
    - `import "./lesson.css";`
  - **State:** scene `row` (default 0), `divider` (default 1.0), `causal` (default false); goal slip `goalDivider` (default 1.0), `passed` (default false), `announce` (string set once at crossing). Local helper `weightsFor(row: number, divider: number, causal: boolean): number[]` using `softmax` from `data.ts`: full `softmax(RAW_SCORES[row].map(v => v / divider))`; causal `softmax(RAW_SCORES[row].map((v, c) => (c > row ? -1e9 : v / divider)))`. Threshold uses unrounded top (`Math.max(...weightsFor(0, goalDivider, false)) < 0.25`), not the displayed text. Route the goal slider and both `−`/`+` steppers through one `applyGoalDivider(v)` helper: compute next divider `Math.round(v * 10) / 10`; compute next weights; `if (!passed && top < 0.25) { setPassed(true); setAnnounce(passSentence); }` with `passSentence` built from the next divider/top (`Split — ${top.toFixed(3)} is under 0.25. A wider divider flattens the row: 0.341 → ${top.toFixed(3)}.`) — one announcement per crossing, stamp persists.
  - **Formatting:** divider/pinned raw scores `toFixed(1)`; weights, top weight, row sum `toFixed(3)`; `valueText` = `divider ${d.toFixed(1)}, top weight ${top.toFixed(3)}`. `scores ÷ d` line: format `s / divider` to 1dp when `divider` is an integer (at 1.0 row 0: `2.0, 1.8, 1.2, 0.8, 0.4, 0.2`) and 2dp otherwise (at 2.1 row 0: `0.95, 0.86, 0.57, 0.38, 0.19, 0.10`), using `.toFixed` so trailing zeros stay. Use ASCII hyphen only where the code uses it; in prose labels `−` for the stepper glyph is fine (button `aria-label` uses words).
  - **Responsive/CSS:** root `.b3-scores` has `container-type: inline-size`; breakpoints `@container (max-width: 520px)`, `@container (max-width: 380px)`, `@container (max-width: 300px)`. Grid uses CSS grid (`grid-template-columns: 86px repeat(6, minmax(0, 1fr))` at 608 with `gap: 4px`; row buttons move to a wrapping flex chip row at ≤ 380px). Weave ticks can be a repeating-linear-gradient or tiny inline SVG per cell keyed by `Math.round(weight * 12)`; keep the number text in every cell at ≥ 350px. Draw the card/rail/slip with `Sketch` and seeded `roughLine`/`roughRect` paths (`card-fringe`, `divider-rail`, `goal-tag`) so nothing jitters.
  - **Motion/a11y:** slider moves instantly in both motion modes; only optional 140ms cell tint/hatch transitions and a 120ms readout flash sit inside `@media (prefers-reduced-motion: no-preference)`. Grid `role="img"` with dynamic `aria-label`; single `aria-live="polite"` region on the goal slip's pass announcement (not the per-step feedback line); `Slider` native keyboard support; slider wrapped in a ≥ 44px touch row; `−` / `+` steppers ≥ 44px; check tiles/controls ≥ 44px.

---

## 3.2 — 12 heads · "Twelve readers, one table."

- **Intro (one line, shown under the title):** BERT-base splits 768 numbers into 12 heads of 64. Each head reads the whole sentence with its own questions.

- **Why this, now:** One attention pattern blends every relation into a single average. BERT-base instead slices the 768-wide row into 12 heads of 64 (Tiny: 4 heads of 16), so each head projects its own queries, keys and values and reads the same sentence differently. Comparing the `[CLS]` rows of all 12 heads makes that concrete: head 4 puts 0.62 on `[CLS]` itself, while pinned head 9 puts 0.35 on the closing `[SEP]`. After all heads attend, their 12 outputs of 64 are stitched back into 768 and mixed once by `Wo` (plus `bo`). The optician's lens tray lets the learner switch heads; the pinned head-9 card keeps a second pattern in view for contrast; the `Merge heads` toggle shows the stitch `(T, 12, 64) → (T, 768) → @ Wo + bo`.

- **Main visual:** Open paper with an optician's reading stand — a shallow wooden tray (one drawn tray object, no outer UI panel) holding 12 numbered magnifying lenses, an arc diagram on a reading card, and a small pinned index card for head 9. Inside the component: prose paragraph in body font (underline `12 heads` with a drawn Swoosh) → tray + arc diagram + pinned card + `Merge heads` toggle and shape strip → snippet → check.
  - **Lens tray (608px):** tray header `heads 0–11` in hand face. Twelve lens buttons in 2 rows × 6 columns, each at least 52 × 52px (≥ 44px touch target): a drawn circular lens with a brass rim, short handle, big mono number `0`–`11` inside; the active lens (default 4) carries a double ink ring, a small yellow highlighter halo and a ribbon tag `selected head` with its number stamped (`selected head 4`), plus `aria-pressed="true"`. Lens identity is always the printed number, never colour. The caption `selected head` sits beside/above the arc diagram with the active number stamped next to it.
  - **Arc diagram (left/centre, ~330px wide):** `[CLS]` sits at the top as a single source tag (seat 0); seven target tokens line the bottom in seat order with their seat numbers: `0 [CLS]`, `1 the`, `2 cat`, `3 [SEP]`, `4 it`, `5 slept`, `6 [SEP]`. From `[CLS]`, seven seeded pen-blue arcs fan down to the targets (the self-weight is a small loop arc above/left of `[CLS]` and back); stroke width is `1.2 + 5.5 × weight`. Each arc carries its pinned label near the arc apex — default head 4: `[CLS] 0.62` (self-loop), `the 0.08`, `cat 0.05`, `[SEP] 0.10`, `it 0.04`, `slept 0.06`, `[SEP] 0.05`. Beneath the arcs, a plain mono line repeats the active head's row in seat order (`[CLS] 0.62 · the 0.08 · cat 0.05 · [SEP] 0.10 · it 0.04 · slept 0.06 · [SEP] 0.05`) so values are readable without tracing arcs. The arc SVG has `role="img"` and a dynamic `aria-label` with the same values. All pinned values render with `.toFixed(2)` (never trimmed `0.1`, never padded `0.620`).
  - **Pinned card (right, ~190px):** a paper index card with a brass pin, heading `Head 9 · pinned second lens`, listing its fixed `[CLS]` row in seat order: `[CLS] 0.21`, `the 0.05`, `cat 0.07`, `[SEP] 0.18`, `it 0.06`, `slept 0.08`, `[SEP] 0.35`, with `[SEP] 0.35` underlined as the top value. It never changes when lenses are switched.
  - **Toggle + shape strip (under the arcs/card):** `Toggle` `Merge heads` (`offText` `Split heads`, `onText` `Merged`, default off). Beside/below it the shape strip: off → twelve numbered slivers (`0`–`11`) side by side bracketed `(T, 12, 64)` with the hand note `12 × 64 = 768`; on → the slivers stitch into one 768-wide bar `(T, 768)` with an arrow to `@ Wo + bo`. Full shape trail `(T, 12, 64) → (T, 768) → @ Wo + bo`. Small aside `Tiny: 4 heads × 16`; plain readout `[CLS] row sum 1.000`; margin note `same row, 12 slices of 64` with a tiny sketch of one bar sliced into 12 pieces.
  - **480px:** the pinned head-9 card moves below the arc diagram (still fully visible); tray stays 2 × 6; shape strip and toggle under the card; arc labels keep 2dp legible size.
  - **350px:** arcs are replaced by a 7-row horizontal bar list for the active head: each row has token (with seat number for the two `[SEP]`s), a hand-drawn horizontal bar whose width scales with the weight, and the pinned 2dp number; tray becomes 3 rows × 4 columns of lenses (each ≥ 44px; 4 × 44 + 3 × 6 = 194px fits); pinned card sits below the list; toggle and shape strip stack.
  - **280px:** tray becomes 4 rows × 3 columns of lenses (≥ 44px; 3 × 44 + 2 × 6 = 144px fits); the bar list becomes a compact 2-column grid of 7 cells (token + pinned 2dp number; 4 + 3); the pinned head-9 card stays fully visible as a 2-column text list; shape strip stacks vertically (`(T, 12, 64)` / `(T, 768)` / `@ Wo + bo`); notes wrap; no horizontal page overflow.
  - **Motion and reduced-motion static pose:** the complete at-rest pose is head 4 selected (lens 4 ringed, labelled `selected head`, arcs + 2dp labels and the value line fully drawn), the pinned head-9 card visible, `Split heads` off showing twelve numbered slivers and `(T, 12, 64)`, and `[CLS] row sum 1.000` visible. Optional lens-change draw/fade (≤ 220ms, 30ms stagger per arc) and stitch slide (≤ 260ms) live only inside `@media (prefers-reduced-motion: no-preference)`; under reduced motion (and at rest) lens selection and `Merge heads` snap instantly with no timers.

- **Interaction:**
  - **Initial state:** `head = 4`; `merged = false` (`Split heads`); arcs + list show head 4's pinned `[CLS]` row; pinned head-9 card visible; readout `[CLS] row sum 1.000`; shape strip split into twelve slivers `(T, 12, 64)`.
  - **Controls:**
    1. Twelve lens buttons in `role="group" aria-label="Choose a head lens"`, each native `<button aria-pressed>` with visible number `0`–`11` and `aria-label="head 0"` … `aria-label="head 11"`; ≥ 44px. Selecting sets `head`, moves the ink ring/halo/ribbon and `selected head {n}`, and swaps the arcs, value line, bar list/grid and arc `aria-label` to that row of the pinned 12 × 7 table. Does not affect the pinned head-9 card or `merged`.
    2. `Toggle` `Merge heads` (`id="b3-heads-merge"`, label `Merge heads`, `offText` `Split heads`, `onText` `Merged`, default `false`, ≥ 44px). Off: 12 numbered slivers + `(T, 12, 64)` + note `12 × 64 = 768`. On: slivers shown stitched into one bar labelled `(T, 768)` with arrow → `@ Wo + bo`. Does not change selected head.
    3. Nothing else is interactive; pinned card, notes and prose are static.
  - **State transitions:** head selection and merge toggle are independent; switching heads re-renders only the active-head material; `Merge heads` only swaps the shape strip (values stay). All values come from the pinned 12 × 7 table.
  - **Keyboard, tap, aria:** lens buttons are native buttons (Tab/Enter/Space, `aria-pressed`); `Toggle` is the kit `role="switch"` (Space/Enter); no drag, no hover-only information. Arc diagram `role="img"` with the dynamic `aria-label`; plain value line gives the numbers as text. No live region in the scene (the chapter's single `aria-live="polite"` belongs to the check). Never colour-only: every lens is numbered; active lens has ring + halo + ribbon text; both `[SEP]` targets carry seat numbers `3` and `6`.

- **Copy:**
  - **Prose (56 words counted, verbatim from BRIEF):** "One attention pattern is not enough. BERT-base runs 12 heads side by side: each takes the same 768-wide row, looks through its own 64-wide slice, and attends differently. Head 4 pins almost all of its [CLS] weight on [CLS] itself. Afterwards the 12 outputs (12 × 64) are stitched back into 768 and mixed by Wo."
  - **Labels & diagram text (excluded from count):** lens tray `heads 0–11`; lens numbers `0`–`11`; `selected head`; pinned card `Head 9 · pinned second lens`; pinned card values `[CLS] 0.21`, `the 0.05`, `cat 0.07`, `[SEP] 0.18`, `it 0.06`, `slept 0.08`, `[SEP] 0.35`; default head-4 values `[CLS] 0.62`, `the 0.08`, `cat 0.05`, `[SEP] 0.10`, `it 0.04`, `slept 0.06`, `[SEP] 0.05`; tokens `[CLS]`, `the`, `cat`, `[SEP]`, `it`, `slept`, `[SEP]` with seat numbers `0`–`6`; `Merge heads` toggle with ends `Split heads` and `Merged`; shape tags `(T, 12, 64)`, `(T, 768)`, `@ Wo + bo` (full trail `(T, 12, 64) → (T, 768) → @ Wo + bo`); aside `Tiny: 4 heads × 16`; readout `[CLS] row sum 1.000`; note `12 × 64 = 768`; snippet label `heads.py`.
  - **Handwriting notes (all ≤ 10 words):** `same row, 12 slices of 64` (6); `12 × 64 = 768` (5 tokens).

- **Check yourself:** Format: **pinned Head 4 card tap** in the page flow after the snippet — a small torn scratch card headed `Head 4 · [CLS] row` that prints the pinned row (`[CLS] 0.62 · the 0.08 · cat 0.05 · [SEP] 0.10 · it 0.04 · slept 0.06 · [SEP] 0.05`), the prompt, and four token buttons beneath (not a bordered quiz panel, not the lens tray itself).
  - **Prompt (exact):** "In the pinned Head 4 card, which token gets the most weight in the [CLS] row?"
  - **Options (four real `<button>`s ≥ 44px, one row of four at 608/480, 2 × 2 below 350):** `the`, `cat`, `it`, `[CLS]`. **Correct: `[CLS]` (0.62).**
  - **On correct (`[CLS]`):** mint drawn tick beside the `[CLS]` button plus mint stamp `stamped`, and this body-font explanation: "Yes — Head 4's [CLS] spends 0.62 on itself; that is one reason [CLS] can summarise the sentence." The reveal line appears beneath once solved, body font: "Head 4, row [CLS]: [CLS] 0.62, the 0.08, cat 0.05, [SEP] 0.10, it 0.04, slept 0.06, [SEP] 0.05." All four buttons stay enabled so retries are free; `aria-pressed` marks the most recent choice.
  - **Gentle nudges on miss (hand face, exact strings; picked button gets a pencil circle, never a cross or red mark):**
    - `the`: "Look at the pinned Head 4 row: the gets 0.08. Which cell is the brightest?"
    - `cat`: "cat is 0.05. Head 4's [CLS] is almost fixed on one token."
    - `it`: "it is 0.04. Follow the 0.62."
  - **Keyboard, tap, aria-live:** four native `<button aria-pressed>` in `role="group" aria-label="Choose the token with the most weight in Head 4's CLS row"`; Tab/Enter/Space; ≥ 44px tall at every width. The chapter's single `aria-live="polite"` region sits on the result line and announces the nudge or the correct sentence once; the reveal line is plain text beside it, not a second live region. No failure count is stored; never colour-only (options are word-labelled buttons; feedback is words + mint drawn tick or pencil circle).

- **Python snippet:** filename `heads.py`. Runnable as printed, tested with python3 3.15 + NumPy 2.5.4.

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 7, 768, 12
D = C // H
x = rng.normal(0, 0.1, (B, T, C))
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)
merged = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
out = merged @ Wo
print("heads", H, "head_dim", D)
print(q.shape, scores.shape, merged.shape, out.shape)
```

  - **Exact output (verified):**

```
heads 12 head_dim 64
(1, 12, 7, 64) (1, 12, 7, 7) (1, 7, 768) (1, 7, 768)
```

  - **Point at:** `.transpose(0, 2, 1, 3).reshape(B, T, C)` — stitch 12 heads × 64 back into one 768-wide row per token; `merged @ Wo` — the single final mix after stitching (with bias `bo` in the full model and counts, omitted in the snippet). The snippet's weights are random seed-0 draws as a shape demo; the UI's 12 × 7 arcs and pinned card are canon fixture values.

- **Numbers & provenance:** every value comes from canon, `src/bert/data.ts`, or the verified snippet run.
  - Pinned 12 × 7 `[CLS]` rows (canon; tokens `[CLS]`, `the`, `cat`, `[SEP]`, `it`, `slept`, `[SEP]`; each row sums to 1.00, verified):
    - h0 `[0.18, 0.20, 0.12, 0.08, 0.14, 0.16, 0.12]`
    - h1 `[0.10, 0.06, 0.34, 0.04, 0.08, 0.28, 0.10]`
    - h2 `[0.14, 0.10, 0.08, 0.24, 0.06, 0.10, 0.28]`
    - h3 `[0.08, 0.26, 0.18, 0.04, 0.10, 0.14, 0.20]`
    - h4 `[0.62, 0.08, 0.05, 0.10, 0.04, 0.06, 0.05]` (default, canonical)
    - h5 `[0.09, 0.07, 0.11, 0.06, 0.38, 0.19, 0.10]`
    - h6 `[0.12, 0.04, 0.06, 0.34, 0.05, 0.07, 0.32]`
    - h7 `[0.16, 0.12, 0.22, 0.05, 0.13, 0.24, 0.08]`
    - h8 `[0.07, 0.18, 0.31, 0.03, 0.09, 0.12, 0.20]`
    - h9 `[0.21, 0.05, 0.07, 0.18, 0.06, 0.08, 0.35]` (pinned second lens)
    - h10 `[0.11, 0.09, 0.15, 0.07, 0.22, 0.24, 0.12]`
    - h11 `[0.15, 0.13, 0.06, 0.12, 0.17, 0.15, 0.22]`
  - Head 4 max 0.62 at `[CLS]` (check answer); head 9 max 0.35 at the closing `[SEP]` (seat 6).
  - Dims: BERT-base `C = 768`, `H = 12`, `D = 64` (`BERT_BASE.embd`, `.heads`, `.headDim`); `12 × 64 = 768`. Tiny `C = 64`, `H = 4`, `D = 16` (`TINY`); `4 × 16 = 64`. Attention parameters per layer include biases: BERT-base `4 × (768² + 768) = 2,362,368`; Tiny `4 × (64² + 64) = 16,640` (canon).
  - Snippet run (`heads.py`, seed 0, NumPy 2.5.4): `heads 12 head_dim 64`; shapes `(1, 12, 7, 64)`, `(1, 12, 7, 7)`, `(1, 7, 768)`, `(1, 7, 768)`. Output pasted from the run.

- **Hand-drawn details:**
  1. Optician's tray: twelve numbered magnifying lenses with brass rims and short handles; the active lens gets a double ink ring, a highlighter halo and a small ribbon tag carrying `selected head` plus its number, tying the tray to the arc diagram.
  2. Pinned head-9 index card with a drawn brass pin and a pencilled underline under `0.35`; a tiny curved pencil arrow runs from the card to lens `9` in the tray so the learner sees which lens the pinned card belongs to.
  3. Stitching bracket across the twelve slivers: each sliver is numbered `0`–`11`, bracketed together under `12 × 64 = 768`, then shown as one stitched bar with an arrow to `@ Wo + bo`.
  4. Margin note `same row, 12 slices of 64` beside a small sketch of a 768-wide bar cut into 12 equal slices; the `[CLS]` self-loop is drawn as a distinct ribbon arc above the `[CLS]` seat with its own bold weight label.

- **Avoid:** GPT-2 3.2's reading lamps, colour-coded head showcase or split/merge slider (this chapter uses numbered lenses + a two-state `Merge heads` toggle); Llama 3.2's radio patch bay / GQA; 1.0's desk lamp; relying on colour for head identity (number every lens 0–11); showing twelve full 7 × 7 grids (only the `[CLS]` row of each head is pinned); hiding or collapsing the pinned head-9 card at narrow widths; confusing the two `[SEP]` seats (seat numbers 3 and 6); padding pinned 2dp values to `0.620` or trimming `0.10` to `0.1`; implying `Wo` runs per head before stitching.

- **Implementation hints:**
  - **Builder files:** `src/bert/chapters/lesson3/Ch3_2Heads.tsx`; styles in `src/bert/chapters/lesson3/lesson.css` under `.b3-heads-…`, with every keyframe using the `b3-` prefix (`@keyframes b3-heads-arc-draw`, `b3-heads-stitch`) and custom properties `--b3-heads-…`; `HEADS` (12 × 7 pinned), `TOKENS`, `HEADS_CODE`, `HEADS_OUT` in `src/bert/chapters/lesson3/parts.tsx`.
  - **Imports (from `src/bert/chapters/lesson3/Ch3_2Heads.tsx`):**
    - `import { useState } from "react";`
    - `import { Toggle } from "../../../components/Toggle";`
    - `import { Sketch, Swoosh } from "../../../components/Doodle";`
    - `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`
    - `import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";`
    - `import { roughLine } from "../../../lib/rough";`
    - `import { BERT_BASE, TINY } from "../../data";`
    - `import { HEADS, HEADS_CODE, HEADS_OUT, TOKENS } from "./parts";`
    - `import "./lesson.css";`
  - **State:** `const [head, setHead] = useState(4); const [merged, setMerged] = useState(false);`. Pinned helper `row(head)` returns `HEADS[head]`; format all weights with `.toFixed(2)` (so `0.10` stays `0.10`, `0.62` stays `0.62`). Compose the `Tiny: 4 heads × 16` aside from `TINY.heads` / `TINY.headDim`.
  - **Arc diagram:** fixed SVG `viewBox="0 0 340 220"` with `[CLS]` source top-centre and seven target seats spaced along the bottom; self-arc loop from source back to itself on the left; each arc a seeded rough path (`arc-${head}-${i}`) with `strokeWidth = 1.2 + 5.5 * w`; label chips positioned near each arc apex (`[CLS] ${w.toFixed(2)}` on the self loop, default `[CLS] 0.62`; others `{token} ${w.toFixed(2)}`) with collision spacing at 608px. At ≤ 380px drop the SVG and render the 7-row bar list; at ≤ 300px the compact 2-column cell grid. Seed rough paths stably (`lens-rim-${i}`, `arc-${head}-${i}`, `card-pin`, `sliver-stitch`).
  - **Responsive/CSS:** root `.b3-heads` has `container-type: inline-size`; breakpoints `@container (max-width: 520px)`, `@container (max-width: 380px)`, `@container (max-width: 300px)`. Tray grid: `repeat(6, 1fr)` at 608/480, `repeat(4, 1fr)` at 350, `repeat(3, 1fr)` at 280; lens buttons `min-width: 44px; min-height: 44px`. Pinned card stays in DOM in every layout (never `display: none`).
  - **Motion/a11y:** base pose complete outside media queries (head 4 selected, head 9 visible, split strip). Optional lens-change draw/fade (≤ 220ms, 30ms stagger per arc) and stitch slide (≤ 260ms) only inside `@media (prefers-reduced-motion: no-preference)`. No timers, no live region in scene; single `aria-live="polite"` on the check result line. Lens buttons `aria-pressed` + unique `aria-label="head n"`; arc SVG `role="img"` with dynamic label; `Toggle` ≥ 44px.

---

## 3.3 — In NumPy · "Bidirectional attention, line by line."

- **Intro (one line, shown under the title):** One function: project, split into heads, score every pair, mask the padding, and merge.

- **Why this, now:** Chapters 3.0–3.2 built the picture: every seat visible (3.0), a full square of scaled scores through softmax (3.1), 12 heads stitched and mixed (3.2). Here the whole pass becomes one runnable NumPy function the learner can read line by line and keep: `bert_attention(x, mask, Wq, Wk, Wv, Wo, H)`. Every line has a job — project q/k/v, score every pair, add the only mask (padding, `-1e9`), softmax each row, mix the values, stitch heads, project with `Wo` — with no future cells and no curtain. A Solari split-flap board makes the 25-line snippet physical and walkable; a tensor strip beside it reports the shapes and pinned first values of the active stage, all taken from the real run of this exact code.

- **Main visual:** Open paper with a quiet station-hall scene: one drawn **Solari split-flap departure board** (dark charcoal frame `#23201C` with cream letter tiles `#F4EEE0`, a thin horizontal hinge line across each tile row, a hand-lettered header strip reading `bert_attention · split-flap board`) carrying the code walker, with a narrow tensor strip beside it. Inside the component: prose paragraph in body font (underline `no curtain` with a drawn Swoosh) → board (`CodeBlock` walker showing `attention.py`, its output strip under the code) + tensor strip + walk controls → line-10 slip check.
  - **Board (608px, left, ~380px wide):** the shared `CodeBlock` in walker mode (`code={ATTENTION_CODE}`, `label="attention.py"`, `activeLine={line}`, `onLineClick={...}`) skinned via scoped `.b3-numpy …` rules as split-flap tiles: each line row shows its line number as a small tile and the code on cream flaps separated by a fine centre hinge line; the active row (default line 14, `return mixed @ Wo, attn`) gets a visible ink triangle marker in the left margin, a flipped-tile highlight (`.is-active`) and `aria-pressed` from `CodeBlock`. Blank lines 2 and 15 are rendered by `CodeBlock` as blank tile rows; Back/Next skip them. The hand-written note `click a line` sits at the board's top-right corner.
  - **Tensor strip (608px, right, ~190px wide, plain paper strip, no border panel):** header shows active stage name and line tag (e.g. `mix + merge · line 14`); the stage strip across the top carries the four printed tags `project`, `scores`, `mask + softmax`, `mix + merge` with the active stage underlined in ink (lines 1–5 and blank 2 show the neutral heading `input` with none of the four underlined). Below it two labelled blocks: `shape` and `first values`, updated from the pinned stage table:
    - lines 1–5 (incl. line 2) → `input`: `x (2, 5, 64)`, `mask (2, 5)` = `[1, 1, 1, 1, 0]` / `[1, 1, 1, 1, 1]`, `D = 16`; first values `x[0, 0, :4] = 0.126, -0.132, 0.640, 0.105`.
    - lines 6–8 → `project`: `q, k, v (2, 4, 5, 16)`; first values `q[0, 0, 0, :4] = -0.696, -0.680, 0.326, 0.085` (also `k[0, 0, 0, :4] = -1.228, 0.852, -0.371, -0.384`; `v[0, 0, 0, :4] = 0.429, 0.187, -0.427, 1.224`).
    - line 9 → `scores`: `(2, 4, 5, 5)`; first values `scores[0, 0, 0, :5] = -0.011, 0.512, 0.406, 0.431, -0.154`.
    - lines 10–12 → `mask + softmax`: `attn (2, 4, 5, 5)`; `row sums 1.0`; `pad weight max 0.0`; first values `attn[0, 0, 0, :5] = 0.174, 0.293, 0.263, 0.270, 0.000`; contrast row `attn[1, 0, 2, :5] = 0.088, 0.068, 0.420, 0.073, 0.351` (batch 1 has no pad).
    - lines 13–14 → `mix + merge`: `out (2, 5, 64)`; first values `out[0, 0, :4] = 0.070, -0.215, -0.418, 0.031`.
    - lines 15–25 (demo) → final stage: `(2, 5, 64)`; row sums `1.0 1.0`; pad weight max `0.0`; the exact printed output `(2, 5, 64) (2, 4, 5, 5)` / `row sums: 1.0 1.0` / `pad weight max: 0.0`.
    The strip is a plain output with `aria-live="off"` (the chapter's single polite region is in the check).
  - **Controls row (under the board, 608px):** `Back` and `Next` buttons (≥ 44px; `disabled` at line 1 / line 25 respectively), `Play` button (≥ 44px) rendered **only when `usePrefersReducedMotion()` is false**; when reduced motion is set, `Play` is not in the DOM at all.
  - **Notes:** hand-written margin note `mask pad keys, not the future` beside line 10; hand-written note `demo lines re-run the same function` bracketed to lines 16–25; pencil note `(B, H, T, D) → (B, T, C)` under line 13. Output block shown under the snippet via `CodeBlock` `output` prop (exact printed lines above).
  - **480px:** the tensor strip moves directly below the board, full width, as a horizontal row of chips (stage name, shape tags, first values wrapped); controls stay under the board; margin notes reflow beside/below the strip.
  - **350px:** board spans full width and scrolls only inside its own `.code-slip-body` if a line is too long (no page overflow); `Back` and `Next` become full-width buttons (each ≥ 44px tall, side by side or stacked); tensor strip full width; stage tags wrap; check slip options stack full width.
  - **280px:** the board uses the shared `CodeBlock` compact view with scrollable body (smaller fonts/padding via scoped `.b3-numpy` overrides) and lines remain tappable buttons; tensor strip shows as 2 stacked chips (`shape` chip + `first values` chip); `Back`/`Next` full width; stage tags wrap 2 × 2; check flap buttons stack full-width with monospace labels wrapping anywhere; no horizontal page overflow; `Play` absent under reduced motion.
  - **Motion and reduced-motion static pose:** the complete at-rest pose is active line 14 (`return mixed @ Wo, attn`) with its ink triangle marker, the `mix + merge` tensor strip showing `out (2, 5, 64)` and `out[0, 0, :4] = 0.070, -0.215, -0.418, 0.031`, all 25 lines plus the output block visible, and `Back`/`Next` enabled. Optional 220ms active-tile flip and 120ms strip value fade live only inside `@media (prefers-reduced-motion: no-preference)`; under reduced motion the static pose above is complete, `Play` is not in the DOM, no interval runs, and clicking a line/`Back`/`Next` updates instantly.

- **Interaction:**
  - **Initial state:** `line = 14` (`return mixed @ Wo, attn`); tensor strip `mix + merge` showing `out (2, 5, 64)` and `out[0, 0, :4] = 0.070, -0.215, -0.418, 0.031`; all 25 lines visible; `Back` enabled, `Next` enabled; `Play` present only when motion is allowed.
  - **Controls:**
    1. **Line buttons (CodeBlock walker):** each line is a native button rendered by `CodeBlock` (`activeLine` + `onLineClick`), carrying `aria-pressed`/`.is-active`; click/Enter/Space sets `line` to that line and stops `Play`. Active line shows a visible ink triangle marker and flipped-tile highlight through scoped `.b3-numpy .code-line.is-active` rules; the tensor strip updates via `STAGE_BY_LINE[line]`. (BRIEF asks for `aria-current` on the active line, but shared `CodeBlock` currently emits only `aria-pressed` and has no prop for `aria-current` — do not edit shared files. Ship the active line with `aria-pressed` + the visible ink triangle, and report the `aria-current` gap to the lead as a shared-file request.)
    2. **`Back` / `Next`:** move to the previous / next line in the non-blank order `[1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]`, skipping blank lines 2 and 15; clamp and disable at line 1 (`Back`) and line 25 (`Next`); stop `Play`. From line 14, `Next` lands on 16 and `Back` on 13. Clicking blank line 2 directly maps its strip to `input`; blank line 15 maps to the demo/final stage. While a blank line is active, step from its adjacent non-blank neighbour (line 2 behaves as line 1 for navigation, line 15 as line 14) so the index never becomes `-1`.
    3. **`Play` (only when `!reducedMotion`):** visible label `Play`, ≥ 44px, `aria-pressed` true while running, `aria-label` `Play line-by-line walk` / `Stop playing`. Pressing starts a `window.setInterval` stepping to the next non-blank line every ~700ms (using the same neighbour rule from a blank active line); stops automatically at line 25; pressing while running stops it; pressing at line 25 restarts from line 1. Any line click, `Back`, `Next`, unmount, or reduced-motion flip stops it. Clear the interval in `useEffect` cleanup (and guard `reducedMotion` so no timer ever runs under reduced motion).
    4. **Tensor strip** is a plain output, `aria-live="off"`, updated from the pinned stage map; never announced.
  - **State transitions:** `line` drives everything (active tile, stage tag underline, tensor strip, Back/Next disabled states); Play only advances `line`; manual controls stop playback before changing `line`.
  - **Keyboard, tap, aria:** all code lines are native buttons from `CodeBlock`; Back/Next/Play and flap options are native buttons (Tab/Enter/Space); `Back`/`Next` ≥ 44px, flap buttons ≥ 44px; `Slider` not used here; focus ring left as the shared dashed pen-blue style. No drag; no hover-only values. Never colour-only: active line has a drawn margin triangle + flipped-tile style + `aria-pressed`; stage tag underline + stage name text; padded weights print `0.000` and the note names the pad column.

- **Copy:**
  - **Prose (47 words counted, verbatim from BRIEF):** "Here is bidirectional attention in one function. Project q, k and v; split into four heads; score every pair; turn each row into weights; mix the values; stitch the heads back and mix with Wo. The only mask is for padding — no future cells, no curtain."
  - **Labels & diagram text (excluded from count):** `bert_attention · split-flap board`; stage strip tags `project`, `scores`, `mask + softmax`, `mix + merge` (plus neutral `input` heading for lines 1–5); tensor strip labels `shape` and `first values`; active line readout `line 14` (dynamic `line {n}`); stage names `input`, `project`, `scores`, `mask + softmax`, `mix + merge`; tensor shapes `x (2, 5, 64)`, `mask (2, 5)`, `q, k, v (2, 4, 5, 16)`, `scores (2, 4, 5, 5)`, `attn (2, 4, 5, 5)`, `out (2, 5, 64)`, `(2, 5, 64)`; readouts `row sums 1.0`, `pad weight max 0.0`; controls `Back`, `Next`, `Play`; check slip label `line 10`; snippet label `attention.py`; output lines as tested.
  - **Handwriting notes (all ≤ 10 words):** `click a line` (3); `mask pad keys, not the future` (6); `only pads are hidden` (4); `demo lines re-run the same function` (6); `(B, H, T, D) → (B, T, C)` (8 tokens).

- **Check yourself:** Format: a pinned **Line 10 slip** taped in the page flow after the snippet, beside/below the board — a torn paper slip labelled `line 10` showing `scores = scores + [blank]`, where `[blank]` is drawn as an empty dark split-flap tile with a small brass hinge. It is independent of the live board (the board's line 10 always shows the complete correct code). Not a quiz card, not a code toggle.
  - **Prompt (exact):** "Line 10 hides the padding. Which flap belongs in the blank?"
  - **Options (three real `<button>` flaps ≥ 44px tall, full-width rows in the slip, monospace code labels with a small `A` / `B` / `C` tag and `overflow-wrap: anywhere` at 280px):**
    - A — `(1 - mask)[:, None, None, :] * -1e9`. **Correct.**
    - B — `np.triu(np.ones((T, T))) * -1e9`
    - C — `mask * -1e9`
  - **On correct (A):** mint drawn tick on flap A plus mint stamp `stamped`, and this body-font explanation: "Yes — (1 - mask) is 1 only at pad keys, so -1e9 sinks them and softmax gives them 0.0." The reveal line appears beneath once solved, body font: "(1 - mask)[:, None, None, :] * -1e9 — zeros the real keys, kills the pad keys, broadcasts over batch, heads and queries." All three flaps stay enabled so retries are free; `aria-pressed` marks the most recent pick.
  - **Gentle nudges on miss (hand face, exact strings; picked flap gets a pencil underline, never a cross or red mark):**
    - B: "That's a future mask. BERT hides padding, not later tokens."
    - C: "mask * -1e9 hits the real tokens (mask 1) and lets the pads through. Flip it: (1 - mask)."
  - **Keyboard, tap, aria-live:** three native `<button aria-pressed>` inside `role="group" aria-label="Choose the missing flap for line 10"`; Tab/Enter/Space; ≥ 44px tall at every width. The chapter's single `aria-live="polite"` region sits on the result line and announces each nudge or the correct sentence once; the reveal line is plain text beside it, not a second live region. Retries are free; no failure count stored; never colour-only (letter tags + monospace expressions + words + mint drawn tick or pencil underline).

- **Python snippet:** filename `attention.py`. Runnable as printed, tested with python3 3.15 + NumPy 2.5.4. Exact 25 lines; line numbers are 1-based as printed (line 2 and line 15 are blank).

```python
import numpy as np

def bert_attention(x, mask, Wq, Wk, Wv, Wo, H):
    B, T, C = x.shape
    D = C // H
    q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    scores = scores + (1 - mask)[:, None, None, :] * -1e9       # hide pad keys
    attn = np.exp(scores - scores.max(-1, keepdims=True))
    attn /= attn.sum(-1, keepdims=True)
    mixed = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    return mixed @ Wo, attn

rng = np.random.default_rng(0)
B, T, C, H = 2, 5, 64, 4
x = rng.normal(0, 1, (B, T, C))
mask = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
out, attn = bert_attention(x, mask, Wq, Wk, Wv, Wo, H)
print(out.shape, attn.shape)
rs = np.round(attn.sum(-1), 3)
print("row sums:", rs.min(), rs.max())
print("pad weight max:", round(float(attn[0, :, :, 4].max()), 3))
```

  - **Exact output (verified):**

```
(2, 5, 64) (2, 4, 5, 5)
row sums: 1.0 1.0
pad weight max: 0.0
```

  - **Point at:** `scores = scores + (1 - mask)[:, None, None, :] * -1e9` — line 10, the only mask in BERT: real keys (mask 1) get +0, pad keys (mask 0) get `-1e9`, broadcasting over batch `B`, heads `H` and query rows `T`; and `return mixed @ Wo, attn` — merge, output projection, and return the weights for inspection. Projection biases `bq, bk, bv, bo` are part of BERT and every count; the teaching snippet leaves them out.

- **Numbers & provenance:** every value comes from the verified `attention.py` run (Python 3.15, NumPy 2.5.4, seed 0), the pinned canon stage shapes, or `TINY`.
  - Line map (1-based, counted from the exact code): lines 6–8 `q, k, v`; line 9 `scores`; line 10 padding mask; lines 11–12 softmax; line 13 `mixed`; line 14 `return`; blank lines 2 and 15; lines 16–25 demo. Default active line 14.
  - Demo inputs: `B = 2, T = 5, C = 64, H = 4` (Tiny width and head count); `D = C // H = 16`; `x` drawn `(2, 5, 64)` then `mask` rows `[[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]`, then `Wq, Wk, Wv, Wo` each `(64, 64)` as `rng.normal(0, 0.1, …)`.
  - Snippet run shapes: `x (2, 5, 64)`; `q, k, v (2, 4, 5, 16)`; `scores (2, 4, 5, 5)`; `attn (2, 4, 5, 5)`; `mixed (2, 5, 64)`; `out (2, 5, 64)`. Output pasted above: `(2, 5, 64) (2, 4, 5, 5)` / `row sums: 1.0 1.0` / `pad weight max: 0.0`.
  - Attention weights: 40 rows total (2 batches × 4 heads × 5 queries); every row sums to 1.0 (unrounded min 0.9999999999999999, max 1.0000000000000002; printed rounded check `1.0 1.0`). Batch 0 pad-key column 4 weight max = 0.0 (all 20 batch-0 rows put 0.000 on the pad). Batch 1 has no pads (mask all 1s), so its column 4 carries real weight up to 0.589526 — the printed `pad weight max` checks `attn[0, :, :, 4]` specifically. Live cells: 180 of 200 (batch 0: 4 × 5 × 4 = 80; batch 1: 4 × 5 × 5 = 100) — verified probe of the same run.
  - Pinned stage first values (3dp, from the same run): `x[0, 0, :4] = 0.126, -0.132, 0.640, 0.105`; `q[0, 0, 0, :4] = -0.696, -0.680, 0.326, 0.085`; `k[0, 0, 0, :4] = -1.228, 0.852, -0.371, -0.384`; `v[0, 0, 0, :4] = 0.429, 0.187, -0.427, 1.224`; `scores[0, 0, 0, :5] = -0.011, 0.512, 0.406, 0.431, -0.154`; `attn[0, 0, 0, :5] = 0.174, 0.293, 0.263, 0.270, 0.000`; `attn[0, 1, 4, :5] = 0.215, 0.354, 0.264, 0.167, 0.000`; `attn[1, 0, 2, :5] = 0.088, 0.068, 0.420, 0.073, 0.351`; `mixed[0, 0, :4] = 0.181, 0.102, 0.058, -0.324`; `out[0, 0, :4] = 0.070, -0.215, -0.418, 0.031`; `out[1, 4, :4] = 0.514, -0.083, -0.039, 0.039`. Masking example: raw scaled score at batch 0, head 0, query 0, key 4 is `-0.154`; line 10 turns it into `-1000000000.154`, so softmax gives pad key 4 weight `0.000`.
  - Check answer: A `(1 - mask)[:, None, None, :] * -1e9`; B and C are contrast options only. Shapes/aside from canon (`TINY`: `embd 64`, `heads 4`, `headDim 16`). No `tinyRun.json`.

- **Hand-drawn details:**
  1. Split-flap letter tiles: every code row sits on cream flaps separated by a thin horizontal hinge line; the active row's tile shows a mid-flip two-tone face and a small ink triangle in the left margin, and the header strip reads `bert_attention · split-flap board` by hand.
  2. Line-10 flap on the check slip: a dark empty flap with a tiny brass hinge taped into `scores = scores + [blank]`, with a pencil arrow from the margin note `only pads are hidden` pointing at the flap; a mint drawn tick lands on flap A when solved.
  3. Pencil annotation `(B, H, T, D) → (B, T, C)` written directly under line 13 (`mixed = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)`), tracing the merge step; keep just the shape note so no base-only number confuses the 4-head demo.
  4. Margin note `mask pad keys, not the future` with a pencil arrow to line 10, and the bracketed note `demo lines re-run the same function` beside lines 16–25 showing the demo calls `bert_attention` itself.

- **Avoid:** GPT-2 3.3's annotated code walker with bug toggles or planted bugs / "fix the code" framing; Llama 3.3's execution microscope / lens scroll; any causal mask or `np.triu` inside BERT's code or UI; making the check slip toggle the live code; running `Play` under reduced motion or leaving its interval uncleaned; inventing tensor values instead of the pinned snippet-run values; adding a leading/trailing blank line to `ATTENTION_CODE` (it would shift the 1-based line numbers); wrapping long code to force page overflow (only the code slip may scroll); showing `tinyRun.json` or lab-run values; a second live region on the tensor strip; skipping blank lines 2 and 15 in a way that breaks Back/Next clamping.

- **Implementation hints:**
  - **Builder files:** `src/bert/chapters/lesson3/Ch3_3InNumpy.tsx`; styles in `src/bert/chapters/lesson3/lesson.css` under `.b3-numpy-…`, with every keyframe using the `b3-` prefix (`@keyframes b3-numpy-tile-flip`, `b3-numpy-strip-fade`) and custom properties `--b3-numpy-…`; `ATTENTION_CODE` (exact 25 lines, no leading/trailing newline), `ATTENTION_OUT`, `NONBLANK`, `STAGE_BY_LINE` and fixed outputs in `src/bert/chapters/lesson3/parts.tsx`.
  - **Imports (from `src/bert/chapters/lesson3/Ch3_3InNumpy.tsx`):**
    - `import { useEffect, useState } from "react";`
    - `import { Swoosh } from "../../../components/Doodle";`
    - `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`
    - `import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";`
    - `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";`
    - `import { ATTENTION_CODE, ATTENTION_OUT, NONBLANK, STAGE_BY_LINE } from "./parts";`
    - `import "./lesson.css";`
    - No `data.ts` import is needed here unless a shape label is composed from `TINY`; keep the demo shapes pinned as printed by the snippet.
  - **State & effects:** `const [line, setLine] = useState(14); const [playing, setPlaying] = useState(false); const reduced = usePrefersReducedMotion();`. `const navLine = line === 2 ? 1 : line === 15 ? 14 : line; const idx = NONBLANK.indexOf(navLine);` Steps: `NONBLANK[idx - 1]` / `NONBLANK[idx + 1]` (clamp; `disabled={idx === 0}` / `idx === NONBLANK.length - 1`). Playback: `useEffect` keyed on `playing, reduced`: if `reduced`, call `setPlaying(false)` and return (no timer); otherwise, when `playing`, set a `window.setInterval` (700ms) whose callback does a functional `setLine(prev => nextNonBlank(prev))` (with the same blank-neighbour mapping; returns `prev` at line 25). A second effect keyed on `playing, line` calls `setPlaying(false)` when `line === 25`. Pressing Play while `line === 25` sets line 1 and starts. The first effect returns `window.clearInterval(id)` on cleanup. Render `{!reduced && (<button …>Play</button>)}` so Play is absent under reduced motion. `handleLine(n)` and `Back`/`Next` call `setPlaying(false)` before `setLine(...)`; clicking blank line 2 maps its stage to `input`, blank line 15 maps to the demo/final stage via `STAGE_BY_LINE[n]` fallback.
  - **Stage map:** `STAGE_BY_LINE` values `{ stage: "input" | "project" | "scores" | "mask" | "mix" | "demo"; heading: string; shapes: string[]; lines: string[] }` using the pinned first values above; stage tags underlined when `stage` matches (`project`, `scores`, `mask + softmax`, `mix + merge`); lines 1–5 (including blank line 2) use heading `input` and no underlined tag; line 15 and 16–25 use the demo/final stage with none of the four tags underlined. Tensor strip container has `aria-live="off"`; `CodeBlock` receives `code={ATTENTION_CODE} label="attention.py" activeLine={line} onLineClick={handleLine} output={ATTENTION_OUT}`. Keep the board's split-flap skin scoped under `.b3-numpy` (e.g. `.b3-numpy .code-line { position: relative; }` so `.b3-numpy .code-line.is-active::before` anchors the ink triangle; scoped tile background overrides); never style bare elements or shared classes outside `.b3-numpy`.
  - **Responsive/CSS:** root `.b3-numpy` has `container-type: inline-size`; breakpoints `@container (max-width: 520px)` (tensor strip below board), `@container (max-width: 380px)` (full-width Back/Next, wrapped stage tags, stacked slip options), `@container (max-width: 300px)` (compact CodeBlock overrides, stacked chips, `min-height: 44px` flaps with `white-space: normal; overflow-wrap: anywhere`). Verify the 25 line buttons remain reachable and only CodeBlock's `.code-slip-body` / `.code-output` scroll horizontally inside the slip; the page never scrolls sideways.
  - **Motion/a11y:** static pose complete with active line 14, `mix + merge` strip, no Play control in the DOM under reduced motion. Optional 220ms active-tile flip and 120ms strip value fade live only inside `@media (prefers-reduced-motion: no-preference)`. Single `aria-live="polite"` region on the check result line; tensor strip `aria-live="off"`; flap buttons + Back/Next/Play ≥ 44px with keyboard support and shared focus ring.
