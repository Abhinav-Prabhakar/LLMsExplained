# Lesson 3 — Attention, shared in groups  (tab: "Grouped look")

**Promise:** Q, K and V projections, a scaled causal mask, GQA sharing, and all of Llama 3's attention written out in NumPy.

**Story:** The residual stream carries one clean 64-number row per token; attention is where those rows finally talk. First a tailor cuts each row into query, key and value strips and checks the bias tray is empty (3.0). Next the query and key strips are dotted into a 4 × 4 score grid, divided by √16, lidded by a slatted shutter over the future, and turned into weights by softmax (3.1). Then the harbor radio patch bay shows why Llama 3 stores only 8 KV heads at 8B while 32 query heads plug into them (3.2). Finally the whole grouped function — project, reshape, rotate with RoPE, share, mask, mix — is read line by line under a brass microscope, with a live tensor lens and a head selector (3.3). The lesson ends owning one tested NumPy function that Lesson 4's pre-norm block will call.

**Visual world:** Same notebook paper palette as Course 02 (`#FBF7EE` paper, `#F4EEE0` paper-2, `#23201C` ink, `#6E675E` pencil, `#F6D64A` highlighter, `#BFE3C6` mint), plus three persistent cloth inks for the attention strips: `q` pen-blue `#2F5D8C`, `k` marker-red `#C8462F`, `v` harbor-teal `#2A6B63` (always paired with a letter label so colour is never the only cue). Four physically different places: a tailor's cutting mat with pattern paper, shears and tape measure (3.0); a flat horizontal slatted paper shutter with a pull cord over an open 4 × 4 score grid (3.1); a harbor radio patch bay with thin labelled plugs, brass jacks and a memory gauge (3.2); and a fold-out ruled scroll under a brass microscope with a code slip, a lens-shaped tensor pane and a stamped shape trail (3.3). This is deliberately not GPT-2's library slips / spine labels / page cards (3.0), not its wooden folding room-divider or softmax bar pane (3.1), not its brass reading lamps or a split-merge slider — and not Lesson 4.1's fat hose plugboard (3.2) — and not its ten-stage fold-out schematic, verify card and bug-toggling walker (3.3). Tiny Llama shapes throughout: `C = 64`, `H = 4`, `KV = 2`, `D = 16`, theta 500,000, no biases.

**Code thread:** Four snippets, each runnable with NumPy + stdlib only, sharing names: tensors `x, q, k, v, k_rep, v_rep, scores, attn, out`; weights `wq (C, C)`, `wk (C, KV·D)`, `wv (C, KV·D)`, `wo (C, C)`; dims `B, T, C, H, KV, D` with `D = C // H`; `THETA = 500000`. `qkv_cuts.py` (3.0) shows `x (5, 64)` times `wq (64, 64)`, `wk/wv (64, 32)`, `wo (64, 64)` → shapes `(5, 64) (5, 32) (5, 32)` and attention weights 12,288. `masked_softmax.py` (3.1) scales `q @ k.T` by `1/√D = 0.25`, masks `np.triu(..., k=1)` with `-np.inf`, and softmaxes four rows that each sum to 1. `repeat_kv.py` (3.2) draws `q (2, 4, 5, 16)`, `k, v (2, 2, 5, 16)`, repeats them via `np.repeat(k, H // KV, axis=1)` to `(2, 4, 5, 16)`, and checks attention row sums 1.0. `attention.py` (3.3) is the complete 19-line function (`rope(z)` + `attention(x, wq, wk, wv, wo)`) with a 7-line driver on seed 0; it applies RoPE to `q` and `k` only, repeats stored K/V, masks before softmax, merges heads by `transpose(0, 2, 1, 3).reshape(B, T, C)`, and returns `(out @ wo, attn)`. Lesson 4's block loops `x = x + attention(rmsnorm(x, g1), wq, wk, wv, wo)[0]`; Lesson 6's cache stores `k` and `v` before `k_rep`.

**Real result by the end:** The learner can project one 64-number row into `q`, `k`, `v` with no biases, compute scaled causal softmax on a 4 × 4 grid and say what the shutter and the ÷ 4 each do, explain and patch GQA at Tiny (4 Q / 2 KV, group 2) and 8B (32 Q / 8 KV, group 4, 128 KiB/token instead of 512 KiB), and run the complete NumPy GQA attention function: `(2, 5, 64)` in, `out (2, 5, 64)` and `attn (2, 4, 5, 5)` out, all 40 weight rows summing to 1.0 (max error 2.22e-16), future weights exactly 0.0, and RoPE theta 500,000 applied by seat.

---

## 3.0 — Q · K · V · "Three cuts of one vector."

- **Intro (one line, shown under the title):** One row meets four matrices: query, key, value, and a final mixer. Llama 3 adds no biases here.

- **Why this, now:** Each token row leaving RMSNorm has 64 numbers, but attention asks it to do three different jobs: ask a question (`q`), advertise what it offers (`k`), and carry what it will hand over (`v`); a fourth matrix `wo` mixes the heads' answers after they are stitched back together. Unlike GPT-2's single `c_attn` block, Llama 3 keeps four separate weight matrices and adds no bias to any of them. Because Tiny Llama has 4 query heads but only 2 key/value heads, `wk` and `wv` are literally cut narrower — 32 columns instead of 64 — and the tailor's mat makes that width difference visible before any dot product happens.

- **Main visual:** One tailor's cutting mat on open desk paper — the mat is the chapter's single container panel (no nested boxes or cards; pattern sheets, tabs and the bias tray are loose objects laid on it).
  - **Mat (608px, full width, ~608 × 430px):** pale sage-tinted `paper-2` self-healing mat with a printed 1-inch dotted grid, two brass corner pins, a hand-lettered running label `cutting mat · Tiny Llama attention` at top-left. A cloth tape measure runs along the top mat edge from 0 to 64 with ticks every 4 and numerals at 0, 16, 32, 48, 64.
  - **Pattern tabs (top edge, left, 44px tall):** four manila pattern tabs drawn as real `<button>`s: `wq` (sub-label `(64, 64)`), `wk` (live sub-label `(64, 32)`), `wv` (live `(64, 32)`), `wo` (sub-label `(64, 64)`). Selected tab lifts 2px, gets a yellow highlighter underline and a bold ink rule; others rest on a 35%-opacity pencil edge. Default selected: `wq`.
  - **Fabric roll `x` (left column, ~190px wide):** five stacked cloth rows (`T = 5`, one row per token), each 64 tiny cells wide with weave ticks only (no numbers); the top row is bracketed `x (T, 64) · one row per token`. A pencil tape note beside it reads "64 numbers per token".
  - **Pattern sheet (centre, ~210px wide):** the selected weight matrix drawn as a pattern-paper block with a hatched weave and ruled dimensions, pinned with two brass pins. Labels: `wq · 64 × 64 · 4,096 weights`; `wk · 64 × 32 · 2,048 weights` with bracket `2 KV heads × 16`; `wv · 64 × 32 · 2,048 weights`; `wo · 64 × 64 · 4,096 weights` with pencil note "final mixer, after stitching". For `wk`/`wv` the right edge changes width live with the KV-head selector.
  - **Cut strip (right column, ~150px wide):** the strip that leaves the shears, width proportional to its columns: for `wq` a 64-wide strip labelled `q (T, 64) · search`; for `wk` a 32-wide strip labelled `k (T, 32) · advertise`; for `wv` a 32-wide strip labelled `v (T, 32) · hand over`; for `wo` a 64-wide stitched strip entering a small finishing press and leaving as `out (T, 64)`, labelled "heads stitched to 64, then mixed". The strip is drawn with the same weave ticks as `x`, washed in pen-blue for `q`, marker-red for `k`, harbor-teal for `v`, pencil-ink for `wo`. A dashed chalk cut line runs across the roll; the shears sit on it and snip (rotate 12°) on tab change.
  - **KV-head selector (mat edge, right):** label `KV heads`, three brass snaps `1`, `2`, `4` (44px each); `2` carries a small tape tag `Tiny`. Default `2`. Changing it updates `wk`/`wv` widths (`KV × 16` = 16 / 32 / 64), the `k`/`v` strip widths, the pattern labels, and the ledger.
  - **Ledger ruler strip (bottom of mat, full width):** a ruled tailor's tally line reading live `wq 4,096 · wk 2,048 · wv 2,048 · wo 4,096 = 12,288 attention weights` (wk/wv and total update with the KV selector: KV 1 → `1,024 · 1,024 = 10,240`; KV 4 → `4,096 · 4,096 = 16,384`).
  - **Bias tray (bottom-right corner of mat):** a shallow drawn pin tray (not a panel) holding four empty thread spools stamped `bq`, `bk`, `bv`, `bo`, each with a bold hand-lettered `0`; a small tape note reads "no bias, anywhere".
  - **Margin tape note (on the desk outside mat, bottom-left):** "8B: 4096 → 32 Q / 8 KV".
  - **480px:** mat padding tightens; fabric roll narrows to 150px, pattern sheet 180px, cut strip 130px; tabs stay one row of four; ledger stays one line in 13px mono. 350px: mat becomes three stacked bands — tabs and KV selector in one wrapped row, then pattern sheet beside the cut strip (pattern ~160px, strip ~130px, fabric roll as a slim 5-row ribbon above with label `x (T, 64)`), ledger wraps to two lines (`wq 4,096 · wk 2,048 · wv 2,048` / `wo 4,096 = 12,288`), bias tray sits under the strip. 280px: tabs wrap 2 × 2 (each 44px tall), KV snaps stay one row of three 44px targets; pattern sheet and cut strip stack full-width (pattern block ~full width, 56px tall; strip beneath at proportional width 64/32/16 mapped to 100% / 56% / 30% so widths remain comparable); fabric roll ribbon is 40px tall; ledger 2 lines; bias tray four spools in one row.
  - **Motion and reduced motion:** Default static pose is `wq` selected, KV 2: the fabric roll `x`, `wq` pattern sheet and `q (T, 64)` strip fully drawn, shears resting on the dashed chalk cut line, ledger `12,288` with `wq 4,096 · wk 2,048 · wv 2,048 · wo 4,096`, bias tray all `0`. Normal motion only on change: on a tab switch the shears snip (blades pivot 12° and back, 180ms) and the new cut strip settles in (opacity/translateY, 120ms) with a 60ms stagger; a KV switch resizes the `wk`/`wv` widths and ledger numerals in 120ms; nothing loops. Under `prefers-reduced-motion: reduce` every swap is instant, no snip or settle runs, and the static pose already shows the full pattern, strip, widths and ledger.

- **Interaction:**
  - **Initial state:** tab = `wq`; KV heads = 2; pattern `wq (64, 64)`; cut strip `q (T, 64)`; ledger `4,096 · 2,048 · 2,048 · 4,096 = 12,288`; bias tray `0`.
  - **Controls:**
    1. Four pattern-tab buttons, `role="group" aria-label="Choose a pattern"`, each `<button aria-pressed>` with visible label `wq`, `wk`, `wv`, `wo` and shape sub-label. Selecting sets the active tab, swaps pattern sheet, cut strip, active-tab styling, and announces via `aria-live="polite"`: e.g. "wq selected. Pattern 64 by 64 cuts q, 64 wide, shape (T, 64), 4,096 weights." For `wo`: "wo selected. Final mixer 64 by 64 turns the stitched 64-wide result into out, shape (T, 64), 4,096 weights." For `wk` at KV 2: "wk selected. Pattern 64 by 32 cuts k, 32 wide, shape (T, 32), 2,048 weights."
    2. KV-head selector, `role="group" aria-label="Key and value heads"`, three `<button aria-pressed>` labelled `1`, `2` (with tag `Tiny`), `4`. Selecting changes `wk` and `wv` pattern width to `KV × 16` and their cut strip widths; if the active tab is `wq` or `wo`, the `wk`/`wv` tabs' sub-labels and ledger update while the active strip stays unchanged. Announcement example: "4 KV heads. wk and wv are 64 by 64, each cuts a 64-wide strip. Attention weights 16,384." KV 1: "1 KV head. wk and wv are 64 by 16, each cuts a 16-wide strip. Attention weights 10,240."
    3. Nothing else is interactive; the fabric roll, shears, ledger, bias tray and margin note are static illustration.
  - **State transitions:** tab switch snips the shears and drops the new cut strip (see motion); KV switch resizes the `wk`/`wv` patterns and any visible `k`/`v` strip and ledger numerals. Tab switches never change KV; KV switches never change the active tab. Live region is polite, one region only.
  - **Keyboard and tap:** every tab and KV snap is a native `<button>` (Tab, Enter/Space; `aria-pressed` states selection; shared dashed pen-blue focus ring). No hover-only information and no drag; touch taps do the same. Pattern sheet, roll and bias tray carry `role="img"` with descriptive `aria-label`s (bias tray label: "Bias tray: bq, bk, bv, bo all zero. Llama 3 adds no biases.").

- **Copy:**
  - **Prose (96 words counted):**
    - Intro: "One row meets four matrices: query, key, value, and a final mixer. Llama 3 adds no biases here."
    - Scene heading (hand-lettered, 5 words): "One row, four pattern cuts."
    - Paragraph 1 (body, under the fabric roll): "Each token's row is 64 numbers of cloth. Llama 3 cuts `q` and `k` to compare, `v` to carry, then stitches them back for `wo` to mix."
    - Paragraph 2 (body, under the KV selector): "Choose a pattern tab. Tiny Llama has 4 query heads and 2 key/value heads, so `k` and `v` are cut 32 wide. No bias anywhere."
    - Bridge (body, end of chapter): "Those three strips meet next on a scored grid."
    - Check prompt: "Tiny Llama's key strip `k` is cut from `x`. Tap its shape."
  - **Labels & diagram text (excluded from count):** `cutting mat · Tiny Llama attention`; tabs `wq`, `wk`, `wv`, `wo` with sub-labels `(64, 64)`, `(64, 32)`, `(64, 32)`, `(64, 64)`; `KV heads`; snaps `1`, `2`, `4`; tag `Tiny`; `x (T, 64) · one row per token`; tape note `64 numbers per token`; `wq · 64 × 64 · 4,096 weights`; `wk · 64 × 32 · 2,048 weights`; `wv · 64 × 32 · 2,048 weights`; `wo · 64 × 64 · 4,096 weights`; `2 KV heads × 16`; `1 KV head × 16`; `4 KV heads × 16`; `final mixer, after stitching`; `heads stitched to 64, then mixed`; strips `q (T, 64) · search`, `k (T, 32) · advertise`, `v (T, 32) · hand over`, `out (T, 64)`; ledger `wq 4,096 · wk 2,048 · wv 2,048 · wo 4,096 = 12,288 attention weights`; `bias tray`; `bq`, `bk`, `bv`, `bo`, each `0`; tape note `no bias, anywhere`; tape note `8B: 4096 → 32 Q / 8 KV`; tape measure ticks `0 16 32 48 64`.
  - **Handwriting notes (all ≤ 10 words):** `64 numbers per token` (4); `final mixer, after stitching` (4); `heads stitched to 64, then mixed` (6); `no bias, anywhere` (3); `8B: 4096 → 32 Q / 8 KV` (6).

- **Check yourself:** Format: **torn pattern ticket** pinned at the mat's bottom edge, inline in the page flow after the bridge — a small torn paper pattern piece with a pin hole, not a bordered quiz card.
  - **Prompt:** "Tiny Llama's key strip `k` is cut from `x`. Tap its shape."
  - **Tiny diagram on ticket:** a 4-cell sketch of `x` labelled `x (T, 64)` and a pair of KV-head spool icons stamped `2 × 16`.
  - **Options (three pattern-strip buttons, each ≥ 44 × 44px hit area, widths proportional to columns 64 : 32 : 16):**
    - `(T, 64)` — full-width strip sketch.
    - `(T, 32)` — half-width strip sketch. **Correct.**
    - `(T, 16)` — quarter-width strip sketch.
  - **On correct:** mint drawn tick beside the strip, a hand-drawn stamp `cut right` on the ticket, and a body-font explanation: "`(T, 32)`: two KV heads × 16 numbers each = 32 per token." Live region announces the same sentence. All three options stay enabled so retries remain open.
  - **Gentle nudges on miss (hand face, ≤ 10 words; the tapped strip gets a pencil circle, no cross):**
    - `(T, 64)`: "That is x's width. K is cut narrower."
    - `(T, 16)`: "16 is one slice. K holds both KV heads."
  - **Keyboard and tap:** three native `<button aria-pressed>` options in a `role="group" aria-label="Choose the shape of k"`; Tab reaches each, Enter/Space chooses; feedback text sits in the chapter's single `aria-live="polite"` region; same on touch. No red, no failure wording, no stored miss count.

- **Python snippet:** filename `qkv_cuts.py`. Runnable as printed, tested with python3 + NumPy 2.5.4.

```python
import numpy as np
T, C, H, KV, D = 5, 64, 4, 2, 16          # Tiny Llama attention dims
rng = np.random.default_rng(0)
x = rng.normal(size=(T, C))               # (5, 64): one row per token
wq = rng.normal(scale=0.1, size=(C, C))   # (64, 64) -> 4 query heads
wk = rng.normal(scale=0.1, size=(C, KV * D))  # (64, 32) -> 2 KV heads
wv = rng.normal(scale=0.1, size=(C, KV * D))  # (64, 32)
wo = rng.normal(scale=0.1, size=(C, C))   # (64, 64) final mixer
q, k, v = x @ wq, x @ wk, x @ wv          # (5, 64), (5, 32), (5, 32)
print(q.shape, k.shape, v.shape)
print(x.shape, wq.shape, wk.shape, wv.shape, wo.shape)
print(wq.size + wk.size + wv.size + wo.size)  # 12288 attention weights
```

  - **Expected output (verified):**
    ```
    (5, 64) (5, 32) (5, 32)
    (5, 64) (64, 64) (64, 32) (64, 32) (64, 64)
    12288
    ```
  - **Point at:** `wk` and `wv` are `(64, 32)`, not `(64, 64)` — they hold `KV × D = 2 × 16 = 32` columns, one 16-number key and value slice per KV head, while `wq` and `wo` stay `(64, 64)`; and the last line — with no biases, the four weight matrices' sizes add straight to `4,096 + 2,048 + 2,048 + 4,096 = 12,288` attention parameters per Tiny layer (`TINY.layerAttn`). `wo` is not applied yet: it waits until the four heads are stitched back to 64 wide (`heads stitched to 64, then mixed`).

- **Numbers:** every value traced to `BRIEF.md`, `src/llama3/data.ts`, or the verified snippet run above.
  - Tiny dims: `T = 5`, `C = d_model = 64`, `H = heads = 4`, `KV = kvHeads = 2`, `D = head_dim = 16` (`4 × 16 = 64`, `2 × 16 = 32`); `TINY.block = 64` context. Weight shapes: `wq (64, 64)`, `wk (64, 32)`, `wv (64, 32)`, `wo (64, 64)` (snippet print line 2; BRIEF weight names).
  - Tensor shapes: `x (5, 64)`; `q (5, 64)`; `k (5, 32)`; `v (5, 32)` (snippet print line 1). On the mat, with a leading batch axis these are `(T, 64)` / `(T, 32)`.
  - Parameter counts: `wq = 64 × 64 = 4,096`; `wk = 64 × 32 = 2,048`; `wv = 64 × 32 = 2,048`; `wo = 64 × 64 = 4,096`; total `12,288` (snippet print line 3; equals `TINY.layerAttn` and BRIEF layer = attn 12,288). KV-selector variants (derived by the same `64 × (KV × 16)` formula, verified with python3): KV 1 → `wk, wv = 64 × 16 = 1,024` each, total `10,240`; KV 4 → `wk, wv = 64 × 64 = 4,096` each, total `16,384`. No biases in any variant, so counts equal weight counts.
  - 8B margin note: `d_model = 4096`, `heads = 32`, `kvHeads = 8`, `head_dim = 128` (`LLAMA3_8B`); its `wk/wv` are `(4096, 1024)` = `4,194,304` each, `wq = wo = 16,777,216`, layer attention `41,943,040` (`LLAMA3_8B.layerAttn`; BRIEF).
  - Bias values shown in tray: `bq = bk = bv = bo = 0` (BRIEF: biases none; Llama 3 quirks).

- **Hand-drawn details:**
  1. Dashed chalk cut line across the fabric roll with the shears resting on it; the snip pivots the blades 12° and the new strip drops onto the right column with a chalk width bracket (`64`, `32`, or `16`) measured against the top tape measure.
  2. Tailor's chalk notation `KV × 16` written directly on the `wk`/`wv` pattern sheet, rewriting live to `2 × 16 = 32` (or `1 × 16 = 16`, `4 × 16 = 64`) when the KV-head snaps move.
  3. Bias tray: four empty spools with bold hand-lettered `0`s and a small "no bias, anywhere" tape flag; clicking nothing — it is a drawn reminder, tied to the pattern sheet by a pencil arrow (showing nothing enters the projection sum besides `x @ w`).
  4. A small "stitch" glyph on the `wo` tab and finishing press: four short threads (the four heads) entering the press and leaving as one 64-wide strip, carrying the tape note "heads stitched to 64, then mixed".

- **Avoid:** reusing GPT-2 3.0's library slips, spine labels, page contents cards or three-card fan; presenting `wq`, `wk`, `wv`, `wo` as slices of one `c_attn` matrix (Llama 3 has four separate matrices); adding a bias vector or a `bq/bk/bv/bo` term; implying `wo` runs before heads are stitched; implying Tiny Llama's real KV count is anything other than 2 (the 1 and 4 snaps are "what if" widths, with `Tiny` tagged on 2); making the strip widths decorative instead of proportional; relying on colour alone (each strip and tab carries its letter and shape); nesting pattern sheets in bordered boxes inside the mat.

- **Implementation hints:** `Ch3_0Qkv.tsx`; import `TINY, LLAMA3_8B, fmt` from `../../data`; `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `ShapeTag`, `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `roughRect, roughLine, roughArrow, roughEllipse` from `../../../lib/rough` with stable seeds (`mat-grid`, `pin-1`, `pin-2`, `cut-line`, `shear-blade`, `bias-tray`, `stitch-press`). State: `tab: "wq" | "wk" | "wv" | "wo"` (default `"wq"`), `kv: 1 | 2 | 4` (default `2`), check `pick: 0 | 1 | 2 | null`, `solved: boolean`. Derive `width = tab === "wq" || tab === "wo" ? 64 : kv * D`; `counts` via `64 * 64`, `64 * kv * 16`, total; use `fmt(...)` for all integer labels. Animation (only when motion is allowed): shears rotate 12° and back 180ms, strip opacity/translateY settles 120ms, 60ms stagger on tab change; keep static base pose complete outside `@media (prefers-reduced-motion: no-preference)` and swap instantly under reduced motion. CSS in `./lesson.css` (import `./lesson.css`); local class prefix `.ll3-cut-…` and container query on the chapter root `container-type: inline-size` with breakpoints at 600px (480 layout), 380px (350 layout), 300px (280 layout). Bias tray `role="img"` with `aria-label`. Single `aria-live="polite"` status element.

---

## 3.1 — Mask · "Only look back — and scale."

- **Intro (one line, shown under the title):** Scores are dot products divided by √head_dim. A causal lid hides every seat that hasn't happened yet.

- **Why this, now:** With one 64-number row cut into `q` and `k`, every pair of seats gets a dot product: how well query seat `r`'s question fits key seat `c`'s advertisement. Two corrections make that score grid safe for Llama 3's next-token job. First, a 16-number head dot product can be large, and softmax over large numbers collapses onto a single seat; dividing by `√head_dim = √16 = 4` keeps the row responsive. Second, a token may read only itself and earlier seats, never the future; the causal lid stamps every future cell `−∞` before softmax, so each row's weights sum to one over only the seats that have happened. The flat slatted shutter makes the lid a physical object over the grid; the scale switch and slider let the learner feel what ÷ 4 is doing to the numbers.

- **Main visual:** Open paper, no enclosing panel: a 4 × 4 score grid (rows = query seats 0–3, columns = key seats 0–3) with a flat horizontal slatted paper shutter laid over the six future cells of the upper-right triangle.
  - **Scale strip (top, 608px):** one row: a two-end switch drawn as a small brass toggle with ends `scale off` / `scale on`; beside it a ruled slider labelled `score scale ×` from `0.10` to `1.00` in steps of `0.05`, default `0.25`, with a red-pencil stamp `1/√16 = 0.25` and small pencil caption `scaled = raw × 0.25` (live, e.g. `scaled = raw × 0.50`; hidden when scale is off). When scale is off the slider disables and the stamp is slashed in pencil, with a hand note `raw scores`. Above the grid, a pencil label reads `rows = queries · columns = keys`.
  - **Grid (608px, left, 272px wide + 44px row-label column):** 4 × 4 cells of 62 × 50px with 8px gaps (4 × 62 + 3 × 8 = 272px; 316px total with row labels); column headers `0 1 2 3` across the top and row-label buttons `0 1 2 3` down the left, each with a tiny mono `seat` above the numeral. Rows ask, columns answer. Selected row washes yellow across its four cells (including behind the shutter). Every cell is a native `<button>` (see Interaction) with a roving tab stop; the selected cell carries a double hand-drawn ink ring. Allowed cells show two printed numbers, never colour alone: small pencil scaled score on top (e.g. `1.075`) and bold ink attention weight below (e.g. `0.227`), with a pen-blue tint at alpha `0.06 + 0.45 × weight`. Default row 2, selected cell `(2, 0)`: row 2 allowed cells read `raw/4 = 1.075, 2.289, −2.045` and weights `0.227, 0.763, 0.010`; covered cell `(2, 3)` shows faint `−∞` and `0.000` through the slats.
  - **Slatted shutter overlay (SVG over the grid, pointer-events none):** for each future cell (cells with column > row) a stack of three horizontal paper slats with 5px gaps and 35°-bevel ends, clipped to the cell and connected by a thin vertical rail on the right; a dotted pull cord hangs from the top-right of the shutter down past row 3, ending in a small brass ring. Slats are seeded rough rectangles (`slat-0-1`, `slat-0-2`, … `slat-2-3`), pale `paper-2` with pencil shadow below, so the `−∞` behind them stays faintly readable in the gaps. Six future cells in total: `(0,1) (0,2) (0,3) (1,2) (1,3) (2,3)`.
  - **Readout strip (under grid, full width, mono on ruled paper, no box):** for the selected cell: `raw 4.299 × 0.25 = scaled 1.075 → weight 0.227`; for a covered cell, e.g. `(2, 3)`: `raw −0.710 → hidden: −∞ → weight 0.000`; when scale is off: `raw 4.299 × 1.00 = scaled 4.299 → weight 0.008`. Directly beneath in body font the ghost note: "Without the shutter, seat 2 gives 0.061 to future seats." (dynamic value, see Copy/Numbers).
  - **480px:** cells compress to 56 × 46px; grid 292px (4 × 56px cells + 3 × 8px gaps + 44px row labels); readout stays on one line in 12px mono; scale strip stays one row (switch 44px tall, slider flexible). 350px: grid spans the content width (row-label column 44px + four 46px cells + 3 × 8px gaps = 252px), cells still ≥ 44px tall; scale strip wraps into two rows (switch row, slider row with stamp); readout wraps to two lines (`raw 4.299 × 0.25` / `= scaled 1.075 → weight 0.227`); ghost note sits below. 280px: row-label column 44px, cells 44 × 44px with 4px gaps (44 + 4×44 + 3×4 = 232px); both numbers stay in every allowed cell at 10px mono; shutter slats and pull cord redraw via percentage coordinates (cord hugs the right edge, ring at bottom-right); scale strip and readout stack full-width; ghost note wraps to two lines; grid has no horizontal scroll.
  - **Motion and reduced motion:** Default static pose is row 2 selected, cell `(2, 0)`, scale on at `0.25`: yellow row wash across row 2, double ring on `(2, 0)`, the complete slatted shutter over all six future cells with pull cord and brass ring, every allowed cell showing both numbers, covered `(2, 3)` showing faint `−∞` / `0.000`, readout `raw 4.299 × 0.25 = scaled 1.075 → weight 0.227`, stamp `1/√16 = 0.25` un-slashed, ghost note `Without the shutter, seat 2 gives 0.061 to future seats.` Normal motion: row change slides the yellow wash 160ms; cell selection nudges the double ring 120ms; slider/scale changes recompute immediately with a 140ms number cross-fade; switching scale off draws the pencil slash and `raw scores` note in 120ms; the shutter slats never move. Nothing loops. Under `prefers-reduced-motion: reduce` every change snaps instantly, no wash, ring, cross-fade or slash animates, and the static pose already shows every number, slat, stamp and note.

- **Interaction:**
  - **Initial state:** selected row = 2; selected cell = `(2, 0)`; scale = on, multiplier `0.25`; shutter fixed over the six future cells. Readout: `raw 4.299 × 0.25 = scaled 1.075 → weight 0.227`.
  - **Controls:**
    1. **Row-label buttons `0 1 2 3`** (`role="group" aria-label="Choose the query row"`, `<button aria-pressed>`): selecting row `r` moves the row wash, moves the selected cell to the diagonal cell `(r, r)` and updates the readout and ghost note. Announcement example: "Row 2 selected. It reads seats 0, 1 and 2. Shutter hides seat 3."
    2. **Cell grid** (`role="grid"`, `aria-label="Attention scores for four seats"`, 4 rows × 4 columns, roving `tabIndex`; arrow keys move focus and selection, Home/End jump to the row ends, Enter/Space re-selects focused cell): selecting a cell updates the readout; selecting a cell in another row also selects that row. Allowed cell button label example: "row 2, column 1, scaled score 2.289, weight 0.763". Covered cell label example: "row 2, column 3, hidden by shutter". A covered cell remains focusable and selectable; its readout explains that the score exists but the lid makes it `−∞`.
    3. **Scale switch** (`role="switch"`, `aria-checked`, visible label `Scale scores`; ends printed `scale off` and `scale on`): Space/Enter toggles; Left/Right selects an end. On → multiplier = slider value (default 0.25); Off → multiplier `1.00` (raw scores), slider becomes disabled (`aria-disabled="true"`, dimmed track dotted), stamp slashed, all allowed cells and readout recompute with the raw scores. Announcement examples: "Scale off. Raw scores. Row 2 weights: 0.008, 0.992, 0.000, 0.000." / "Scale on. Multiplier 0.25. Row 2 weights: 0.227, 0.763, 0.010, 0.000."
    4. **Scale slider** (`<input type="range">` via kit `Slider`, id `ll3-scale`, min `0.10`, max `1.00`, step `0.05`, label `score scale ×`, `aria-valuetext` e.g. `0.25, one over square root of 16`; arrow/Page/Home/End work): only active when scale is on. Moving it recomputes every allowed cell's scaled score and row softmax live (`attn[r][c] = exp(s−m)/Σexp(s−m)` over allowed `c ≤ r`, computed in JS with full precision, displayed to 3 decimals). At `0.25` display must match the verified table exactly. Announcement on change (debounced or on key up/change): "Scale 0.50. Row 2 weights: 0.081, 0.919, 0.000, 0.000." (values verified for the 0.50 step; computed live from `raw`). Home sets 0.10, End sets 1.00.
  - **State transitions:** changing row via row buttons resets selected cell to `(r, r)`; clicking a cell never changes scale; toggling scale off never changes the slider's stored value (so toggling back on restores it); moving the slider while off is impossible (disabled). The ghost note always reflects the selected row and current multiplier: `futureMass = sum of unmasked softmax weights on columns > r`; shown when ≥ 0.0005 to 3 decimals (row 2 default `0.061`; row 3 shows no note), computed live from the same raw matrix and multiplier.
  - **Keyboard and tap:** native buttons, native range input and a `role="switch"` button with visible focus rings; grid arrows + Home/End as above; no hover-only values; tap equals click; all cells, row buttons, switch and slider hit areas ≥ 44px. One polite live region for announcements (cell/row changes, scale changes); grid carries a dynamic `aria-label` summarising selected row and multiplier.

- **Copy:**
  - **Prose (102 words counted):**
    - Intro: "Scores are dot products divided by √head_dim. A causal lid hides every seat that hasn't happened yet."
    - Scene heading (hand-lettered, 6 words): "Pull the shutter down on tomorrow."
    - Paragraph 1 (body, under the grid): "Each cell dots a query seat with a key seat, divided by √16 = 4. Scaling stops one seat swallowing the row."
    - Paragraph 2 (body, beside the pull cord): "Seats to the right haven't happened. The shutter covers them, their score becomes −∞, and softmax hands them zero."
    - Ghost note (body font, under the readout; default string for row 2 at 0.25): "Without the shutter, seat 2 gives 0.061 to future seats."
    - Bridge (body, end of chapter): "One grid per head. Llama 3's 32 query heads share just 8 key/value pairs."
    - Check prompt: "Row 2 is asking. Tap the seat the shutter hides on this tear strip."
  - **Labels & diagram text (excluded from count):** seat headers `0 1 2 3` with `seat`; `rows = queries · columns = keys`; switch ends `scale off` / `scale on`; slider label `score scale ×`; stamp `1/√16 = 0.25`; caption `scaled = raw × {mult}` (default `scaled = raw × 0.25`, e.g. `scaled = raw × 0.50`); hand note `raw scores`; readout tokens `raw`, `× 0.25`, `= scaled`, `→ weight`, `hidden: −∞`, `weight 0.000`, `× 1.00`; cell numerals (scaled score and weight); `−∞`; `future`; check strip labels `row 2 · tear strip`, `seat 0`, `seat 1`, `seat 2`, `seat 3`; dynamic ghost-note template `Without the shutter, seat {r} gives {mass} to future seats.`
  - **Handwriting notes (all ≤ 10 words):** `rows = queries · columns = keys` (6); `scaled = raw × 0.25` (5, dynamic e.g. `scaled = raw × 0.50`); `raw scores` (2); `future` (1); `1/√16 = 0.25` (1).

- **Check yourself:** Format: **perforated four-cell tear strip** in the page flow after the bridge — a horizontal strip of four stub tickets joined by dashed perforations, labelled `row 2 · tear strip` at its left end, with the query row fixed at 2 (0-based). Not a quiz card, not a fresh grid, not a bar pane.
  - **Prompt:** "Row 2 is asking. Tap the seat the shutter hides on this tear strip."
  - **Options (four stub buttons, each ≥ 44px tall, equal width ~72px at 608px, 2 × 2 at 280px):**
    - `seat 0` (column 0) — stub shows a tiny open-eye mark `open`.
    - `seat 1` (column 1) — `open`.
    - `seat 2` (column 2) — `open` (diagonal).
    - `seat 3` (column 3) — blank stub with no mark. **Correct.**
  - **On correct:** mint drawn tick beside seat 3, three pencil slat lines drawn across the stub with a small `−∞` stamp behind them, and a body-font reveal: "Column 3 is still in the future. The shutter hides it, so its weight is zero." Live region announces the reveal. All stubs stay enabled for free retries.
  - **Gentle nudges on miss (hand face, ≤ 10 words; tapped stub gets a pencil underline, no cross):**
    - `seat 0`: "Seat 0 already happened. Row 2 may read it."
    - `seat 1`: "Seat 1 is in the past; its cell stays open."
    - `seat 2`: "Seat 2 is the diagonal: row 2 may read itself."
  - **Keyboard and tap:** four native `<button>` options in `role="group" aria-label="Choose the seat hidden from row 2"`; Tab reaches each, Enter/Space chooses; aria-pressed marks the last choice; feedback uses the chapter's single `aria-live="polite"` region; touch taps identical; no failure counting, no red marks.

- **Python snippet:** filename `masked_softmax.py`. Runnable as printed, tested with python3 + NumPy 2.5.4.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)
T, D = 4, 16                              # four seats, head_dim 16
rng = np.random.default_rng(0)
q = rng.normal(size=(T, D))               # (4, 16) one head's queries
k = rng.normal(size=(T, D))               # (4, 16) one head's keys
raw = q @ k.T                             # (4, 4) dot products
scaled = raw / np.sqrt(D)                 # divide by 4: scale = 0.25
future = np.triu(np.ones((T, T), dtype=bool), k=1)   # above the diagonal
scores = np.where(future, -np.inf, scaled)           # causal lid
e = np.exp(scores - scores.max(axis=-1, keepdims=True))   # stable softmax
attn = e / e.sum(axis=-1, keepdims=True)  # (4, 4) masked weights
print(attn.round(3))                      # rows: seats 0..3
print(attn.sum(axis=-1))                  # [1. 1. 1. 1.]
```

  - **Expected output (verified; with `suppress=True`, 0.010 prints as `0.01`):**
    ```
    [[1.    0.    0.    0.   ]
     [0.628 0.372 0.    0.   ]
     [0.227 0.763 0.01  0.   ]
     [0.064 0.37  0.258 0.309]]
    [1. 1. 1. 1.]
    ```
  - **Point at:** `scores = np.where(future, -np.inf, scaled)` — `np.triu(..., k=1)` keeps the diagonal open (a seat may read itself) and marks only seats strictly to the right, which become `-np.inf` so `exp` turns them into exact zeros; and `attn = e / e.sum(axis=-1, keepdims=True)` — softmax runs *after* the mask, so every row renormalises over only the seats that have happened (row 2's three allowed weights `0.227 + 0.763 + 0.010 = 1.000`).

- **Numbers:** all computed with python3 + NumPy 2.5.4 from the snippet above (seed 0, `q`, `k` drawn in that order as `(4, 16)` normals); live slider states are recomputed in JS from the same `q @ k.T` raw matrix.
  - Raw dot products `raw = q @ k.T` (3 decimals; rows = query seats 0–3, columns = key seats 0–3):
    ```
    row 0: [-0.501,  1.386,  5.216,  2.371]
    row 1: [-0.204, -2.293,  1.409,  3.455]
    row 2: [ 4.299,  9.154, -8.181, -0.710]   (full row 2: 4.2995, 9.1545, -8.1808, -0.7099)
    row 3: [-5.018,  1.995,  0.551,  1.274]
    ```
  - Scaled scores `scaled = raw / 4` at default `0.25` (3 decimals; exactly what allowed cells show on top):
    ```
    row 0: [-0.125,  0.346,  1.304,  0.593]
    row 1: [-0.051, -0.573,  0.352,  0.864]
    row 2: [ 1.075,  2.289, -2.045, -0.177]
    row 3: [-1.255,  0.499,  0.138,  0.319]
    ```
  - Masked weights at scale 0.25 (3 decimals for cells; 4 decimals for verification; cells with column > row are exactly `0.0` because `exp(-inf) = 0.0`):
    ```
    row 0: [1.000,  0.000,  0.000,  0.000]
    row 1: [0.628,  0.372,  0.000,  0.000]
    row 2: [0.227,  0.763,  0.010,  0.000]   (4dp: 0.2267, 0.7632, 0.0100, 0.0000)
    row 3: [0.064,  0.370,  0.258,  0.309]   (4dp: 0.0640, 0.3696, 0.2576, 0.3087)
    ```
    Row sums (printed): `[1. 1. 1. 1.]`; max `|row sum − 1| = 2.22e-16`; `1/√16 = 0.25`, `√16 = 4`; `T(T − 1)/2 = 6` future cells.
  - Scale-off reference (multiplier 1.00; what the grid shows when the switch is off): scaled scores equal raw; masked weights at 4 decimals:
    ```
    row 0: [1.0000, 0.0000, 0.0000, 0.0000]
    row 1: [0.8899, 0.1101, 0.0000, 0.0000]
    row 2: [0.0077, 0.9923, 0.0000, 0.0000]   (3dp display: 0.008, 0.992, 0.000, 0.000)
    row 3: [0.0005, 0.5803, 0.1369, 0.2823]
    ```
    This is the intuition the toggle teaches: without ÷ 4, row 2 hands `0.992` to seat 1 and almost nothing to itself (`0.008`), versus `0.763` / `0.227` scaled.
  - Ghost-note masses (unmasked softmax, sum of weights on future columns `c > r`) at scale 0.25: row 0 `0.887` (0.8867), row 1 `0.715` (0.7148), row 2 `0.061` (0.0609), row 3 `0.000` (0.0). Unmasked row 2 full: `[0.2129, 0.7168, 0.0094, 0.0609]`. At scale 1.00: row 0 `0.997`, row 1 `0.975`, row 2 `0.0001` (displays `0.000`, so the note hides), row 3 `0.000`. JS computes the note from the live multiplier; default string is `0.061` for seat 2.
  - Check-yourself answer: column 3 (`seat 3`), hidden from row 2; open cells are columns 0, 1, 2.

- **Hand-drawn details:**
  1. The slatted shutter itself: three horizontal seeded rough slats per future cell with bevel ends, pencil drop shadow beneath each slat, a dotted pull cord down the right edge and a small brass pull ring; slats never move when scaling changes, reinforcing that the mask is fixed by position, not by score.
  2. Red-pencil stamp `1/√16 = 0.25` beside the slider thumb with a rough ring around `0.25`; when scale is switched off, a diagonal pencil slash crosses the stamp and the label `raw scores` appears by hand.
  3. Yellow highlighter wash across the active query row plus a double hand-drawn ring around the selected cell, with a pencil leader line from the cell to the readout strip.
  4. A dashed pencil ghost bracket extending right from row 2's allowed cells across column 3, labelled `unmasked: 0.061` by hand, tied by a small arrow to the ghost note under the readout.

- **Avoid:** reusing GPT-2 3.1's wooden folding room-divider screen, softmax bar pane, ghost-bar margin note or fresh-grid quiz; drawing the shutter as a staircase folding panel or hinged screen (ours is flat horizontal louvre slats with a pull cord); writing a finite stand-in like `-1e10` in the UI grid (show `−∞`; the code uses `-np.inf`); showing the masked words as deleted (they remain with weight 0); letting the diagonal be hidden (every row keeps its own seat); implying scaling changes which allowed seat wins in a way that matters — it redistributes weight, as the toggle shows; teaching that softmax runs before masking; relying on tint alone (every allowed cell prints both numbers); boxing the grid or the readout strip in nested panels.

- **Implementation hints:** `Ch3_1Mask.tsx`; import `TINY` from `../../data` (`TINY.headDim = 16` → `const ROOT = Math.sqrt(TINY.headDim)` = 4, `BASE = 1 / ROOT` = 0.25); `Slider` from `../../../components/Slider`; `Toggle` from `../../../components/Toggle` (or a local switch drawn with kit styles; ensure the switch and slider hit areas are ≥ 44px tall); `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `roughRect, roughLine, roughArrow, roughEllipse` from `../../../lib/rough` with stable seeds (`slat-r-c`, `cord`, `ring`, `cell-ring`, `row-underline`, `ghost-bracket`). Put `RAW` (the verified 4 × 4 matrix above) in `parts.tsx`; implement pure helpers `maskedSoftmax(raw, scale)` and `unmaskedRow(raw, r, scale)` (stable max subtraction, `-Infinity` for `c > r`, return weights) and test them against the verified tables at 0.25 and 1.00. State: `row` (default 2), `cell` (default `[2, 0]`), `scaleOn` (default true), `mult` (default 0.25), check `pick: number | null`, `solved: boolean`. Grid as CSS grid of `<button>`s with roving `tabIndex`, `role="grid"`, arrow/Home/End handler; SVG overlay positioned with percentage coordinates so slats track cell size at all widths. Use `fmt` only for integers; weights/scores render `.toFixed(3)` (with `−` glyph for negatives, `−∞` for masked). CSS in `./lesson.css` (import `./lesson.css`); local class prefix `.ll3-mask-…`; root `container-type: inline-size`, breakpoints 600 / 380 / 300px. Single polite live region; animation gated on `prefers-reduced-motion: no-preference` (row wash 160ms, cell ring 120ms, number cross-fade 140ms; snap everything under reduced motion).

---

## 3.2 — GQA · "Four queries share one key."

- **Intro (one line, shown under the title):** Llama 3 has 32 query heads but only 8 key/value heads. Each KV pair is copied four times to save memory.

- **Why this, now:** Lesson 3.1 built one head's grid; Llama 3 8B runs 32 query heads, and plain multi-head attention would store 32 separate key heads and 32 value heads. Grouped-query attention stores only 8 KV heads and lets each one serve a group of 4 query heads: the keys and values are written once and repeated only when the dot products are computed. The result is the same number of query views with a KV cache four times smaller (128 KiB per token instead of 512 KiB at 8B). Tiny Llama is the same idea in miniature — 4 query heads sharing 2 KV heads, group size 2 — so the patch bay shows both boards, a Tiny board and an 8B preset, with a GQA/MHA switch, a storage strip and a memory gauge.

- **Main visual:** One harbor radio patch bay — the bay is the chapter's single container panel (paper-2 metal face with two brass corner screws and short punched vent slits at the top; plugs and jacks are drawn circles and brass rings, never boxes inside the bay).
  - **Header row (608px, inside bay top):** hand-lettered title `attention patch bay`; preset buttons at top-right: `Tiny · 4 Q / 2 KV` (default) and `8B · 32 Q / 8 KV`, each 44px tall, `<button aria-pressed>`; below them a `Toggle`-style switch with visible label `KV sharing` and ends `GQA` (default) / `MHA`.
  - **Plug field (centre of bay):** columns are KV groups; each column holds its query plugs stacked above one KV jack, joined by a thin (2px) seeded patch cord per plug (one vertical bus line from the column of plugs down to the jack, with a short stub into each plug). Plug and jack are 44px circles with mono labels.
    - Tiny + GQA (default): 2 columns. Column 0 = plugs `Q0`, `Q1` above jack `KV 0`; column 1 = plugs `Q2`, `Q3` above jack `KV 1`. Selected plug default `Q2`; its jack `KV 1` lit. Each jack stores one K and one V; a tiny `×2` tag beside each column shows the group size.
    - 8B + GQA: 8 columns (one bank at ≥ 480px): column `j` holds plugs `Q(4j)`…`Q(4j+3)` above jack `KV j`, tag `×4`. Labels `Q0`…`Q31` and `KV 0`…`KV 7`.
    - MHA (either preset): one plug per column and one jack per column — Tiny 4 columns (`Q0→KV 0`…`Q3→KV 3`), 8B 32 columns laid out as 4 banks of 8 columns at ≥ 480px (each bank = 8 columns of `Qk` above `KV k`), so nothing overflows horizontally.
    - Selected query plug: bold ink ring, slight 2px lift, `aria-pressed="true"`; its column's cord(s) inked pen-blue (`#2F5D8C`), all other cords pencil at 35% opacity. Its KV jack gets a yellow highlighter halo, an ink ring and a small hand-lettered flag `lit` (not colour alone). A narrow highlight also marks the whole group's plugs (`served by KV j`) with a pencil bracket.
  - **Formula readout (just under the bay, on open paper):** hand-drawn line `Q2 → KV 1 · 2 // 2 = 1` (Tiny GQA default), updating live: 8B GQA with Q5 → `Q5 → KV 1 · 5 // 4 = 1`; MHA → `Q5 → KV 5 · MHA, one each`.
  - **Storage & repeat strip (below readout, open paper, no box):** two labelled rows of small ribbon icons:
    - `stored once`: K ribbons `2` and V ribbons `2` (Tiny GQA) or `8` and `8` (8B GQA); `4` and `4` for Tiny MHA; `32` and `32` for 8B MHA. A padlock doodle and text `each KV head stored once`.
    - `repeated at compute`: each stored K and V head is copied at compute — ×2 at Tiny GQA (→ `4 K + 4 V` ghost ribbons total), ×4 at 8B GQA (→ `32 K + 32 V`); MHA is group size 1 (×1, no ghost ribbons). Alongside, the small mono call `repeat(k, 2, axis=1)` (Tiny GQA), `repeat(k, 4, axis=1)` (8B GQA) or `repeat(k, 1, axis=1)` (MHA). Copies are drawn as dashed ghost ribbons fanning out, making clear they are created for the dot products and not stored.
  - **Memory gauge (bottom of bay, drawn as a ruled bar meter, not a panel):** label `KV cache per token`; filled active-mode bar and ghosted other-mode bar outline with a hand bracket between their ends.
    - Tiny (fp32): GQA `512 B/token`; ghost MHA `1,024 B/token`; ratio tag `GQA 2× smaller` (in MHA: `MHA 2× larger`); context line `64 tokens: 32 KiB · MHA 64 KiB`.
    - 8B (bf16): GQA `128 KiB/token`; ghost MHA `512 KiB/token`; ratio tag `GQA 4× smaller` (in MHA: `MHA 4× larger`); context line `8,192 tokens: 1 GiB · MHA 4 GiB`.
  - **480px:** bay padding tightens; 8B GQA stays 8 columns of 44px plugs (`8 × 44 + 7 × 8 = 408px`, fits 480 content width); storage strip wraps stored row over repeated row; gauge labels stay one line in 12px mono. 350px: columns regroup into banks of 4 columns (44px each, 8px gaps = 200px wide) stacked with 12px gutters: Tiny GQA stays one 2-column bank; 8B GQA becomes two banks (`KV 0–3`, `KV 4–7`), each showing 4 columns of 4 plugs + jack; 8B MHA becomes 8 banks of 4 columns (4 plugs + 4 jacks per bank, one plug and one jack per column); store/repeat rows stack into two lines; formula readout wraps after the arrow; gauge context line wraps to a second line. 280px: bank width 4 × 44 + 3 × 6 = 194px fits; header preset buttons become a 2-row full-width stack, `KV sharing` switch full width; bay side padding 10px; plug/jack labels 11px mono; storage icons wrap to two lines each; gauge ratio tag moves above the bar; bank captions (`KV 0–3`) stay ≥ 12px. All plugs, jacks, presets and switches remain ≥ 44px at every width.

- **Interaction:**
  - **Initial state:** preset = Tiny; mode = GQA; selected query = `Q2`; lit KV jack = `KV 1`; readout `Q2 → KV 1 · 2 // 2 = 1`; storage `2 K + 2 V stored once` → `4 K + 4 V repeated at compute (×2)`; gauge `512 B/token` vs `1,024 B/token`, `GQA 2× smaller`, `64 tokens: 32 KiB · MHA 64 KiB`.
  - **Controls:**
    1. **Query plugs** (every plug a `<button aria-pressed>` inside `role="group" aria-label="Query plugs"`): click/Enter/Space selects plug `h`; the cord(s) of its group ink, its KV jack lights, readout updates to `Q{h} → KV {h // group} · {h} // {group} = {h // group}` (or MHA text). Announcement example: "Query head 2 selected. Patched to KV head 1: 2 // 2 = 1." At 8B, Q5 → "Query head 5 selected. Patched to KV head 1: 5 // 4 = 1."
    2. **Preset buttons** `Tiny · 4 Q / 2 KV` and `8B · 32 Q / 8 KV` (`role="group" aria-label="Model preset"`, `<button aria-pressed>`): switching preset swaps the plug/jack field, storage strip, gauge and ratio (2× ↔ 4×). Selected query index is preserved if it exists on the new board, otherwise clamped to `H − 1`; default Tiny selection Q2 therefore stays Q2 on 8B (now `2 // 4 = 0`, a useful live surprise: different preset, different group). Announcement example: "8B preset, GQA. 32 query heads, 8 KV heads, group of 4. Query head 2 patches to KV head 0: 2 // 4 = 0. KV cache 128 KiB per token; GQA 4× smaller." (If the learner had selected Q5 on 8B and returns to Tiny, Q5 does not exist: clamp to Q3, announce "Tiny preset, GQA. Selection moved to query head 3: 3 // 2 = 1.")
    3. **KV sharing switch** (`role="switch"`, `aria-checked`, visible label `KV sharing`; printed ends `GQA` and `MHA`): toggling switches between grouped sharing (group = `H // KV`: 2 at Tiny, 4 at 8B; jacks = KV heads) and full MHA (group = 1; jacks = H heads, i.e. 4 at Tiny, 32 at 8B). Selected query stays; readout, cords, storage strip, gauge and ratio update. Announcement examples: at Tiny "GQA on: 2 KV heads stored, each serving 2 query heads. Repeat K and V at compute time." / "MHA: one key and value head per query head. 4 KV heads stored; cache 1,024 B per token."; at 8B "GQA on: 8 KV heads stored, each serving 4 query heads. Repeat K and V at compute time." / "MHA: one key and value head per query head. 32 KV heads stored; cache 512 KiB per token." In MHA the gauge fills the MHA bar and the ratio tag flips to `MHA 2× larger` / `MHA 4× larger`.
    4. No other controls; storage strip and gauge are labels (`role="img"` with complete `aria-label`s).
  - **State transitions:** plug clicks never change preset or mode; mode/preset changes never clear the selected query index (only clamp it); every derived value (`group = mode === "GQA" ? cfg.heads / cfg.kvHeads : 1`, `kvHead = Math.floor(q / group)`, stored = `mode === "GQA" ? cfg.kvHeads : cfg.heads`, copies = `group`) recomputes from `TINY` / `LLAMA3_8B` / `KV` imports. One polite live region announces the composite state after any change; check feedback overwrites the same region (never two regions).
  - **Keyboard and tap:** every query plug, preset and switch is a native button (Tab, Enter/Space; `aria-pressed` on plugs/presets); drawn KV jacks are non-interactive sockets labelled as part of their column, not tab stops; no drag, no hover-only info; ≥ 44px targets everywhere; visible dashed pen-blue focus ring. In GQA, plugs inside one column share the same KV target, and labels make the grouping readable without relying on cord colour.

- **Copy:**
  - **Prose (100 words counted):**
    - Intro: "Llama 3 has 32 query heads but only 8 key/value heads. Each KV pair is copied four times to save memory."
    - Scene heading (hand-lettered, 5 words): "One jack, four query plugs."
    - Paragraph 1 (body, under the plug field): "Query plugs are query heads; KV jacks store keys and values. GQA stores each jack once and repeats it only at compute time."
    - Paragraph 2 (body, under the storage strip): "Tiny Llama: 4 query heads share 2 KV heads. At 8B, 32 query heads share 8, so its cache is four times smaller."
    - Bridge (body, end of chapter): "Every piece is ready. Next, read the whole function line by line."
    - Check prompt: "8B preset: 32 query heads, 8 KV heads. Which KV jack does query head 5 use?"
  - **Labels & diagram text (excluded from count):** `attention patch bay`; presets `Tiny · 4 Q / 2 KV`, `8B · 32 Q / 8 KV`; switch label `KV sharing`, ends `GQA`, `MHA`; `query plugs`, `KV jacks`; plug labels `Q0`…`Q31`; jack labels `KV 0`…`KV 7` (8B GQA) / `KV 0`…`KV 31` (8B MHA) / `KV 0`–`KV 1` (Tiny GQA) / `KV 0`–`KV 3` (Tiny MHA); group tags `×2`, `×4`; flag `lit`; readout strings `Q2 → KV 1 · 2 // 2 = 1`, `Q5 → KV 1 · 5 // 4 = 1`, `Q5 → KV 5 · MHA, one each`; `stored once`; `repeated at compute`; `each KV head stored once`; `2 K + 2 V`, `4 K + 4 V`, `8 K + 8 V`, `32 K + 32 V`; `repeat(k, 2, axis=1)`, `repeat(k, 4, axis=1)`, `repeat(k, 1, axis=1)`; `×2`, `×4`, `×1`; `KV cache per token`; `512 B/token`, `1,024 B/token`, `128 KiB/token`, `512 KiB/token`; `GQA 2× smaller`, `GQA 4× smaller`, `MHA 2× larger`, `MHA 4× larger`; `64 tokens: 32 KiB · MHA 64 KiB`; `8,192 tokens: 1 GiB · MHA 4 GiB`; `fp32`, `bf16`; check slip labels `8B service slip`, `query head 5`, jacks `KV 0`…`KV 7`, pencil note `Tiny: Q 2 → KV 1 (2 // 2)`.
  - **Handwriting notes (all ≤ 10 words):** `each KV head stored once` (5); `repeated at compute` (3); `GQA 2× smaller` (3); `GQA 4× smaller` (3); `MHA 2× larger` (3); `MHA 4× larger` (3); `Tiny: Q 2 → KV 1 (2 // 2)` (7); `lit` (1).

- **Check yourself:** Format: **8B service slip** in the page flow after the bridge — a small torn radio service docket with a printed query plug `Q5` at the left end of a dotted open cord, and a row of eight brass jack buttons `KV 0` … `KV 7` to patch it into. Not a quiz card, not the bay itself (the bay's own controls stay above, untouched).
  - **Prompt:** "8B preset: 32 query heads, 8 KV heads. Which KV jack does query head 5 use?"
  - **Fixed context labels on slip:** `8B · 32 Q / 8 KV · group of 4`; `query head 5`; pencil margin note `Tiny: Q 2 → KV 1 (2 // 2)`.
  - **Options (eight jack buttons, 44px circles with labels, one row of 8 at 608px and 480px; two rows of 4 at 350px and 280px):** `KV 0`, `KV 1`, `KV 2`, `KV 3`, `KV 4`, `KV 5`, `KV 6`, `KV 7`. **Correct: `KV 1`.**
  - **On correct:** a drawn mint tick beside the jack, a mint stamp `patched`, the dotted cord draws from `Q5` to `KV 1` with the pencil annotation `5 // 4 = 1`, and a body-font reveal: "KV head 1. Query heads 4–7 share it, and 5 // 4 = 1." Live region announces the reveal; all jacks stay active for retries.
  - **Gentle nudges on miss (hand face, ≤ 10 words each; tapped jack gets a pencil halo, no cross):**
    - `KV 0`: "KV 0 serves heads 0–3. Head 5 is next."
    - `KV 2`: "One group too far: heads 4–7 share KV 1."
    - `KV 3`: "KV 3 serves heads 12–15. Count from zero."
    - `KV 4`: "KV 4 serves heads 16–19. Head 5 is far left."
    - `KV 5`: "That is the query number. Four queries share a jack."
    - `KV 6`: "KV 6 serves heads 24–27. Start at KV 0."
    - `KV 7`: "KV 7 serves heads 28–31. Head 5 is much earlier."
  - **Keyboard and tap:** each jack is a native `<button aria-pressed>` inside `role="group" aria-label="Choose the KV jack for query head 5"`; Tab, Enter/Space; single `aria-live="polite"` region for feedback (replaces any bay announcement, never a second region); tap identical to click; 44px targets; no stored failures.

- **Python snippet:** filename `repeat_kv.py`. Runnable as printed, tested with python3 + NumPy 2.5.4. (`q`, `k`, `v` here are fixed random stand-ins for the post-RoPE per-head tensors, so this snippet isolates the repeat step and the row-sum check; 3.3 rotates for real.)

```python
import numpy as np
B, T, H, KV, D = 2, 5, 4, 2, 16          # Tiny Llama attention dims
rng = np.random.default_rng(0)
q = rng.normal(size=(B, H, T, D))         # (2, 4, 5, 16) query heads
k = rng.normal(size=(B, KV, T, D))        # (2, 2, 5, 16) stored once
v = rng.normal(size=(B, KV, T, D))
k_rep = np.repeat(k, H // KV, axis=1)     # (2, 4, 5, 16) copied at compute
v_rep = np.repeat(v, H // KV, axis=1)     # (2, 4, 5, 16)
scores = q @ k_rep.swapaxes(-1, -2) / np.sqrt(D)      # (2, 4, 5, 5)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
scores = np.where(future, -np.inf, scores)            # causal lid
e = np.exp(scores - scores.max(axis=-1, keepdims=True))
attn = e / e.sum(axis=-1, keepdims=True)  # (2, 4, 5, 5) weights
out = attn @ v_rep                        # (2, 4, 5, 16)
print(k_rep.shape, v_rep.shape)
print(attn.sum(-1).min().round(6), attn.sum(-1).max().round(6))
print(attn.sum(axis=-1)[0, 0])            # [1. 1. 1. 1. 1.]
```

  - **Expected output (verified):**
    ```
    (2, 4, 5, 16) (2, 4, 5, 16)
    1.0 1.0
    [1. 1. 1. 1. 1.]
    ```
  - **Point at:** `k_rep = np.repeat(k, H // KV, axis=1)` — `axis=1` is the head axis, `H // KV = 2`, so each of the two stored KV heads becomes two adjacent copies: heads 0 and 1 both use KV 0, heads 2 and 3 both use KV 1; shapes read `(2, 4, 5, 16)` while the stored `k` stays `(2, 2, 5, 16)`. And the two row-sum lines — every one of the `2 × 4 × 5 = 40` attention rows sums to 1.0 (exact min 0.9999999999999998, max 1.0000000000000002; max `|row sum − 1| = 2.22e-16`) with future cells exactly 0.0.

- **Numbers:** all traced to `BRIEF.md`, `src/llama3/data.ts`, or verified with python3 + NumPy 2.5.4.
  - Tiny GQA: `H = 4` query heads, `KV = 2` KV heads, `D = 16`, `L = 2` layers, group `H // KV = 2`; mapping `KV head = floor(q / 2)`: Q0, Q1 → KV 0; Q2, Q3 → KV 1. Tiny check aside: Q2 → KV 1 (`2 // 2 = 1`). Check and default assignments: `TINY.heads`, `TINY.kvHeads`, `TINY.headDim`, `TINY.layers`.
  - 8B preset: `H = 32`, `KV = 8`, `D = 128`, `L = 32`, group `32 // 8 = 4`; groups: Q0–3 → KV 0; Q4–7 → KV 1; Q8–11 → KV 2; Q12–15 → KV 3; Q16–19 → KV 4; Q20–23 → KV 5; Q24–27 → KV 6; Q28–31 → KV 7. Check answer: Q5 → KV 1 (`5 // 4 = 1`). (`LLAMA3_8B.heads`, `kvHeads`, `headDim`, `layers`.)
  - MHA mode counts (derived): Tiny 4 KV heads, group 1; 8B 32 KV heads, group 1.
  - Snippet shapes: `q (2, 4, 5, 16)`; `k, v (2, 2, 5, 16)`; `k_rep, v_rep (2, 4, 5, 16)`; `scores (2, 4, 5, 5)`; `attn (2, 4, 5, 5)`; `out (2, 4, 5, 16)`. Printed: `(2, 4, 5, 16) (2, 4, 5, 16)`, min/max row sums `1.0 1.0`, first row sums `[1. 1. 1. 1. 1.]`; `k_rep[:, 0] == k_rep[:, 1]` and `k_rep[:, 2] == k[:, 1]` verified True; `attn[0, 0, 4] = [0.148, 0.048, 0.275, 0.018, 0.511]` (3dp). 40 attention rows = `2 × 4 × 5`; 10 future cells per 5 × 5 grid.
  - KV cache, Tiny fp32 (`4 bytes`/element): GQA `2 × 2 × 2 × 16 × 4 = 512 B/token` → `KV.tinyBytesPerToken`; at 64 tokens `32,768 B = 32 KiB` → `KV.tinyBytes64`, `KV.tinyKib64`. MHA derived: `2 × 2 × 4 × 16 × 4 = 1,024 B/token`; at 64 tokens `65,536 B = 64 KiB`; ratio `2×`.
  - KV cache, 8B bf16 (`2 bytes`/element, all 32 layers): GQA `2 × 32 × 8 × 128 × 2 = 131,072 B = 128 KiB/token` → `KV.bytesPerToken`, `KV.kibPerToken`; at 8,192 tokens `1,073,741,824 B = 1 GiB` → `KV.bytes8k`, `KV.gib8k`. MHA `2 × 32 × 32 × 128 × 2 = 524,288 B = 512 KiB/token` → `KV.mhaBytesPerToken`; at 8,192 tokens `4 GiB` → `KV.mhaGib8k`; ratio `4×`. KiB/MiB/GiB binary (`1 GiB = 2^30 bytes`); `fmt` for integer byte counts, `.toFixed`-style strings for KiB/GiB as labelled.

- **Hand-drawn details:**
  1. Thin seeded patch cords (2px rough paths) running down each column from plugs into its jack; the selected group's cords inked pen-blue with a small paper tag tied at the jack reading `lit`, others pencil-faint; in MHA every plug gets its own short straight cord, making the 4× cord count visible.
  2. Brass jack rings with a second concentric pencil circle so jacks read as sockets, plus a yellow highlighter halo around the lit jack; the hand bracket over each group of plugs labelled `×4` (8B) or `×2` (Tiny).
  3. A repeat-strip doodle: one solid stored KV ribbon with a tiny padlock labelled `stored once`, then dashed ghost ribbons fanning out to the right stamped `×4` (or `×2` for Tiny) and labelled `repeated at compute`, with the mono call `repeat(k, 4, axis=1)` at 8B GQA (Tiny GQA: `repeat(k, 2, axis=1)`; MHA: `repeat(k, 1, axis=1)` with no ghost ribbons).
  4. A ruled memory gauge with a solid GQA bar and a dashed ghost MHA bar extending past it, joined by a red-pencil brace marked `4×` (8B) or `2×` (Tiny).

- **Avoid:** reusing GPT-2 3.2's brass reading lamps, four-coloured head showcase or split/merge slider; reusing Lesson 4.1's fat-hose plugboard or RUN lever (here cords are thin, labelled `Q0`…`Q31` and `KV 0`…`KV 7`, and there is no lever); suggesting GQA stores the repeated copies (the whole point is stored once, repeated at compute); saying the saving is 4× on the Tiny board (it is 2× at Tiny, 4× at 8B); mixing fp32 Tiny bytes with bf16 8B bytes without labelling; showing MHA as memory-free or a different output shape; letting 8B MHA's 32 jacks overflow sideways at 480/350/280px (use banks of 8 / 4 columns); making the 8B check part of the live bay so exploring the bay could spoil or reset it (the check is its own slip); giving an unlabelled 8-jack row without the `KV 0`…`KV 7` numerals.

- **Implementation hints:** `Ch3_2Gqa.tsx`; import `TINY, LLAMA3_8B, KV, fmt` from `../../data`; `Toggle` from `../../../components/Toggle`; `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `MarginNote`, `Py`, `ShapeTag` from `../../../gpt2/kit/ui`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`bay-face`, `screw-l`, `screw-r`, `cord-{preset}-{mode}-{q}`, `jack-ring-{i}`, `group-bracket-{i}`, `gauge-{state}`, `repeat-{i}`). State: `preset: "tiny" | "8b"` (default `"tiny"`), `mode: "gqa" | "mha"` (default `"gqa"`), `q: number` (default `2`), plus separate check state `pick: number | null`, `solved: boolean`. Config helper: `cfg = preset === "tiny" ? TINY : LLAMA3_8B`; `group = mode === "gqa" ? cfg.heads / cfg.kvHeads : 1`; `storedKv = mode === "gqa" ? cfg.kvHeads : cfg.heads`; `kvHead = Math.floor(q / group)`. Render visible label `KV sharing` beside the kit `Toggle` (`offText="GQA"`, `onText="MHA"`, `checked={mode === "mha"}`, `onChange={v => setMode(v ? "mha" : "gqa")}`) and give its `[role="switch"]` a ≥ 44px hit area via scoped `.ll3-gqa-…` CSS. Columns for the bay: `cols = Array.from({ length: storedKv }, …)` where each column has `group` query indices (`col * group + g`). Bank layout: CSS grid with `grid-template-columns: repeat(8, minmax(0, 1fr))` ≥ 480px (columns wrap into banks via flex-wrap with each column `width: 44px`), and 4 per bank under 480px; keep 44px circles. Memory constants: Tiny GQA `KV.tinyBytesPerToken` (512 B), Tiny MHA local derived `2 * TINY.layers * TINY.heads * TINY.headDim * 4 = 1024` B, `fmt` for byte strings; 8B values from `KV` (`kibPerToken`, `mhaBytesPerToken / 1024`, `gib8k`, `mhaGib8k`). Single `aria-live="polite"` region; cords as SVG overlay or CSS column line, animated only under `prefers-reduced-motion: no-preference` (cord ink sweep 160ms, gauge resize 220ms; snap under reduced motion, complete static pose outside the media query). CSS in `./lesson.css` (import `./lesson.css`); local class prefix `.ll3-gqa-…`; root `container-type: inline-size` with breakpoints 600 / 380 / 300px.

---

## 3.3 — In NumPy · "Grouped attention, line by line."

- **Intro (one line, shown under the title):** All of Llama 3's attention in one function: project, reshape, rotate, share, mask, mix.

- **Why this, now:** Every picture in 3.0–3.2 is a 19-line NumPy core (`rope` + `attention`) that maps `(B, T, 64)` to `(B, T, 64)` and also hands back the `(2, 4, 5, 5)` attention weights. Reading it line by line with a live lens — shape, first numbers, and the selected head — turns "I followed the diagrams" into "I can rebuild this, and I can say what shape lives at every line". The function includes RoPE (`rope`, theta 500,000) on `q` and `k` only, repeats stored K/V at compute time, masks with `-np.inf`, and returns `(out @ wo, attn)` for Lesson 4's pre-norm block. There are no planted bugs here: the check is a single reshape blank, and the printed output under the code proves the run.

- **Main visual:** A wide fold-out ruled scroll on open paper, with a brass microscope drawn over its upper-right corner and its objective lens hovering above the tensor pane. The scroll is the paper itself (no enclosing panel); the code slip and the lens pane sit directly on it, with no boxes inside boxes.
  - **Scroll sheet (608px, full width, ~470px tall):** warm ruled paper with a torn perforation stub along the left edge, a curled bottom-right corner, two tape hinges at the top binding a printed code slip to the left column, and faint blue-grey rules. A seeded brass microscope (arched arm, focus knob with knurled ticks, tube and objective ring) occupies the top-right above the pane; its ring is warm pencil/highlight ochre, not a new palette colour.
  - **Code slip (left column, ~56% = 336px):** kit `CodeBlock` in walker mode, `label="attention.py"`, showing all 28 lines of the tested script with line numbers. Every line is a button (`onLineClick` + `activeLine`); the active line gets the kit's yellow highlight and left rule; default active line **9** (`q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)`). The slip body scrolls horizontally inside itself when a long line (e.g. line 4 or 24) exceeds the column; the page never scrolls sideways. Under the code lines, inside the slip's output area, the `output` prop shows the three verified printed lines with small drawn mint ticks beside them.
  - **Tensor pane / lens (right column, ~42% = 250px):** open ruled column beneath the microscope's objective, no frame. From top to bottom: stage label in hand face (e.g. `Q`), small mono `line 9`, pane title with tensor name and shape in bold mono (e.g. `q (2, 4, 5, 16)`), the four or five first values in 15px mono (e.g. `−0.062  1.298  1.252  −0.717`), a caption line in 12px pencil mono (`batch 0 · head 0 · seat 4`), an optional mapping tag when the active line touches stored KV (`Q head 3 ← KV head 1 · copy 2 of 2`), and the head selector: four native buttons `Head 0` `Head 1` `Head 2` `Head 3` in a `role="group" aria-label="Choose a query head"`, each ≥ 44px tall, default `Head 0`, selected button ink-underlined with yellow wash. For lines without a head axis the selector stays enabled but the pane adds the pencil tag `no head axis here` and values do not change with head.
  - **Microcopy strip (under pane, body font 14–15px on ruled paper):** one sentence for the active line (exact strings in the line map below).
  - **Shape trail (full width under the two columns):** a horizontal thread of seven stamped paper tickets connected by short pencil dashes, each a `<button>` that jumps to a representative line: `x (2, 5, 64)` (line 8) → `q (2, 4, 5, 16)` (line 9) and `k, v (2, 2, 5, 16)` (line 10) → `k_rep, v_rep (2, 4, 5, 16)` (line 13) → `scores (2, 4, 5, 5)` (line 15) → `attn (2, 4, 5, 5)` (line 19) → `out (2, 5, 64)` (line 21). The ticket for the active line's stage gets a red-pencil double underline and lifted shadow; others rest at 65% ink. (The `q` and `k, v` tickets pair into one ticket group at 480px and below.)
  - **Fill-in-the-blank check strip (below the shape trail, in flow):** a narrow taped paper strip with the exact line `q = (x @ wq).reshape(____).transpose(0, 2, 1, 3)` and four mono chips beneath it (see Check yourself).
  - **480px:** scroll keeps two columns: code slip ~54% (about 245px, scrolls inside itself), pane ~44% (about 200px); pane values wrap to two lines; shape trail wraps to two rows of three ticket groups (`q` and `k, v` paired); check chips wrap 2 × 2; microscope shrinks to a small arm + ring in the pane's top-right margin. 350px: single column: code slip full width first (12px mono, scrolls inside itself, active line highlight kept), then the lens pane full width under a short horizontal microscope tube drawn above it (objective ring sits over the pane title); head buttons stay one row of four (4 × 44 + 3 × 8 = 200px fits); shape trail becomes a 2-column grid of tickets with `→` marks; microcopy strip sits between pane and trail; fill-in-the-blank code line wraps in 12px mono inside its strip, chips 2 × 2. 280px: same single column; code slip 11.5px mono and horizontally scrollable, output lines wrap; pane values 14px mono wrapping; head buttons 4 across at 44px (4 × 44 + 3 × 8 = 200px total) or 2 × 2 if space is tight; shape trail stacks as a single column of tickets with down arrows; chips 2 × 2 (each chip ≥ 44px tall); check code line scrolls inside its own strip only; nothing on the page overflows sideways.
  - **Motion and reduced motion:** Default static pose is line 9 active: yellow line highlight and left rule on line 9, stage label `Q`, pane title `q (2, 4, 5, 16)`, values `−0.062 1.298 1.252 −0.717`, caption `batch 0 · head 0 · seat 4`, line-9 microcopy, `Head 0` ink-underlined with yellow wash, shape-trail ticket `q (2, 4, 5, 16)` double-underlined, printed output lines visible with mint ticks, microscope objective ring at rest with no glint, fill-in-the-blank strip empty. Normal motion: a line change swipes the highlighter under the microcopy (160ms) and cross-fades the pane values (140ms); the lens ring gives one 120ms glint when the active line changes; nothing loops. Under `prefers-reduced-motion: reduce` every update snaps instantly, the swipe, cross-fade and glint never run, and the static pose already shows line 9, the pane, trail and output complete.

- **Interaction:**
  - **Initial state:** `activeLine = 9`; `head = 0`; pane shows stage `Q`, title `q (2, 4, 5, 16)`, values `−0.062 1.298 1.252 −0.717`, caption `batch 0 · head 0 · seat 4`; microcopy "wq is 64 by 64: reshape 64 into 4 heads of 16, then transpose heads beside batch."; shape-trail ticket `q (2, 4, 5, 16)` lit.
  - **Controls:**
    1. **Code lines** (rendered by `CodeBlock` walker mode as buttons, lines 1–28): click or Enter/Space sets `activeLine`; keyboard users can Tab to lines and activate; `CodeBlock` supplies the focusable buttons. Setting a line updates the stage label, pane title/values/caption, microcopy strip and lit shape-trail ticket, and announces via `aria-live="polite"`: e.g. "Line 9. Q. q shape (2, 4, 5, 16). Batch 0, head 0, seat 4: minus 0.062, 1.298, 1.252, minus 0.717." If the implementation adds ArrowUp/ArrowDown stepping among code lines, keep it optional and scoped to the slip; Tab order must remain natural.
    2. **Shape-trail tickets** (seven `<button>`s, `aria-label` e.g. "Jump to shape q, line 9"): selecting sets `activeLine` to the ticket's representative line (x → 8, q → 9, k/v → 10, k_rep/v_rep → 13, scores → 15, attn → 19, out → 21). `aria-current="true"` on the ticket matching the active stage. This is the tap-friendly shortcut to the key stages (and the fallback for horizontal code-slip scrolling).
    3. **Head selector** (`Head 0`–`Head 3`, `<button aria-pressed>`): selecting changes `head`; for every stage with a head or KV axis the pane values, caption and mapping tag update; for stages without a head axis the pane adds `no head axis here` and values stay. Announcement example: "Head 3. Line 13. Share. k_rep (2, 4, 5, 16). Q head 3 reads KV head 1, copy 2 of 2. First values: minus 0.150, 0.252, 0.571, minus 0.951."
    4. No bug toggles, no "Run check" button, no planted bugs: the printed output is always visible and static; controls are the kit code slip's copy button and walker lines, shape-trail tickets, head buttons and the check chips.
  - **State transitions:** line changes never change `head`; head changes never change `activeLine`. When a line has no head axis, the head buttons stay pressed-state unchanged and still usable. Pane values are static verified data keyed by `(line, head)` (not recomputed in JS), so displayed numbers always match the Python run. One polite live region for line/head announcements and check feedback? Keep **one** `aria-live="polite"` region for the chapter: if the check feedback shares it, combine messages carefully so nothing is double-announced (e.g. the live region renders the latest announcement string; code-line/head updates and check feedback overwrite it one at a time). Hidden visual duplicates carry `aria-hidden="true"`.
  - **Keyboard and tap:** all controls are native buttons (the kit code slip's copy button and walker lines, trail tickets, head buttons, check chips); visible dashed pen-blue focus ring from shared styles; no hover-only content, no drag; touch tap = click; check chips ≥ 44px tall, head buttons ≥ 44px; code slip scrolling is touch-scrollable inside the slip only.

- **Copy:**
  - **Prose (90 words counted):**
    - Intro: "All of Llama 3's attention in one function: project, reshape, rotate, share, mask, mix."
    - Scene heading (hand-lettered, 8 words): "Under the microscope: every line has a shape."
    - Paragraph 1 (body, under the scroll top / above shape trail): "Click any line. The lens shows its stage, its shape, and the first numbers for the head you choose."
    - Paragraph 2 (body, beside the shape trail): "`rope` turns `q` and `k` by seat. Keys and values are stored twice, then repeated across four query heads for the dot product."
    - Bridge (body, end of chapter): "Attention is built. Next: the gated SwiGLU feed-forward that follows it in the block."
    - Check prompt: "Which shape fills the reshape blank in `q = (x @ wq).reshape(___)`?"
  - **Labels & diagram text (excluded from count):** `attention.py`; stage labels `Setup`, `RoPE`, `Input`, `Q`, `K`, `V`, `Rotate`, `Share`, `Scores`, `Mask`, `Softmax`, `Mix`, `Out`, `Driver`, `Printed output`; `line 1`…`line 28`; shape labels `x (2, 5, 64)`, `q (2, 4, 5, 16)`, `k, v (2, 2, 5, 16)`, `k_rep, v_rep (2, 4, 5, 16)`, `scores (2, 4, 5, 5)`, `attn (2, 4, 5, 5)`, `out (2, 5, 64)`; `batch 0`; `head`, `Head 0`…`Head 3`; mapping tags `Q head h ← KV head h // 2 · copy (h % 2) + 1 of 2`, `KV head 1 · serves Q heads 2–3`, `no head axis here`; `stored once`; `lane` / `ticket` labels; fill-in-the-blank line `q = (x @ wq).reshape(____).transpose(0, 2, 1, 3)`; chip labels `(B, T, 4, 16)`, `(B, T, 2, 16)`, `(B, T, 64)`, `(B, 4, T, 16)`; printed output lines `(2, 5, 64) (2, 4, 5, 5)`, `1.0 1.0`, `[0.237 0.335 0.196 0.18  0.052]`; all 28 microcopy strings in the line map below (excluded as diagram/annotation text; each is an 8–17 word full sentence set in body font, not handwriting).
  - **Handwriting notes (all ≤ 10 words):** `Under the microscope: every line has a shape.` (8, scene heading in hand-lettered display face); `shape trail` (2); `batch 0 · seat 4` (4); `no head axis here` (4); `stored once` (2); `fill the blank` (3).

- **Check yourself:** Format: **taped fill-in-the-blank strip** directly under the shape trail, flush in the flow of the scroll — one mono line of code with an underlined blank, followed by four shape chips. No quiz card, no bug toggles, no verify button.
  - **Prompt:** "Which shape fills the reshape blank in `q = (x @ wq).reshape(___)`?"
  - **Displayed line:** `q = (x @ wq).reshape(____).transpose(0, 2, 1, 3)` (blank is a hand-drawn underline; when solved, `(B, T, 4, 16)` is written into the blank in pen-blue mono with a mint underline).
  - **Options (four mono chip buttons, `role="group" aria-label="Choose the reshape shape"`, each ≥ 44px tall, chips 2 × 2 at ≤ 350px):**
    - `(B, T, 4, 16)` — **Correct.**
    - `(B, T, 2, 16)`
    - `(B, T, 64)`
    - `(B, 4, T, 16)`
  - **On correct:** the blank fills with `(B, T, 4, 16)`, a mint drawn tick lands beside the line with a hand-drawn stamp `reshaped`, and a body-font reveal: "Yes. Before the transpose, q is (B, T, 4, 16): batch, token, head, 16 numbers. The transpose moves the head axis next to batch." Live region announces the reveal; chips stay active for retries.
  - **Gentle nudges on miss (hand face, ≤ 10 words each; tapped chip gets a pencil underline, no cross):**
    - `(B, T, 2, 16)`: "K and V use two KV heads, not four."
    - `(B, T, 64)`: "That is x @ wq before the head split."
    - `(B, 4, T, 16)`: "That is after transpose. Reshape splits 64 first."
  - **Keyboard and tap:** four native `<button aria-pressed>` chips; Tab reaches each, Enter/Space chooses; feedback goes to the chapter's single `aria-live="polite"` region; identical on touch; no failure wording or stored misses.

- **Python snippet:** filename `attention.py`. Full 28-line script, runnable as printed, tested with python3 + NumPy 2.5.4; lines 3–21 are the 19-line `rope` + `attention` core (within the 18–24 line target), lines 22–28 are the fixed seed-0 driver.

```python
import numpy as np
H, KV, D, THETA = 4, 2, 16, 500000          # Tiny Llama attention
def rope(z):                                # z: (..., T, D)
    ang = np.arange(z.shape[-2])[:, None] * THETA ** (-2 * np.arange(D // 2) / D)
    a, b, c, s = z[..., 0::2], z[..., 1::2], np.cos(ang), np.sin(ang)
    return np.stack([a * c - b * s, a * s + b * c], -1).reshape(z.shape)
def attention(x, wq, wk, wv, wo):
    B, T, C = x.shape                        # (2, 5, 64)
    q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)   # (2, 4, 5, 16)
    k = (x @ wk).reshape(B, T, KV, D).transpose(0, 2, 1, 3)  # (2, 2, 5, 16)
    v = (x @ wv).reshape(B, T, KV, D).transpose(0, 2, 1, 3)  # (2, 2, 5, 16)
    q, k = rope(q), rope(k)                  # rotate Q and K only
    k_rep = np.repeat(k, H // KV, axis=1)    # (2, 4, 5, 16) shared keys
    v_rep = np.repeat(v, H // KV, axis=1)    # (2, 4, 5, 16)
    scores = q @ k_rep.swapaxes(-1, -2) / np.sqrt(D)         # (2, 4, 5, 5)
    future = np.triu(np.ones((T, T), bool), k=1)             # above diagonal
    scores = np.where(future, -np.inf, scores)               # causal lid
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = e / e.sum(axis=-1, keepdims=True)                 # (2, 4, 5, 5)
    out = (attn @ v_rep).transpose(0, 2, 1, 3).reshape(B, T, C)
    return out @ wo, attn                    # (2, 5, 64), weights
rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 64))              # (B, T, C)
wq, wk, wv, wo = [rng.normal(scale=0.1, size=s) for s in ((64, 64), (64, 32), (64, 32), (64, 64))]
out, attn = attention(x, wq, wk, wv, wo)
print(out.shape, attn.shape)                 # (2, 5, 64) (2, 4, 5, 5)
print(attn.sum(-1).min().round(6), attn.sum(-1).max().round(6))
print(attn[0, 0, 4].round(3))                # [0.237 0.335 0.196 0.18  0.052]
```

  - **Expected output (verified; line 28 prints 5 values at NumPy precision 3):**
    ```
    (2, 5, 64) (2, 4, 5, 5)
    1.0 1.0
    [0.237 0.335 0.196 0.18  0.052]
    ```
  - **Point at:** lines 9–11 — `q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)` splits 64 into `H = 4` heads of 16 and moves heads beside batch, while `k` and `v` split 32 into `KV = 2` heads of 16; the reshape argument `(B, T, 4, 16)` is the check's blank, and the transpose that follows is what makes the later score matmul align heads. And lines 13–14 + 21 — `k_rep = np.repeat(k, H // KV, axis=1)` repeats each stored KV head twice at compute time, and `return out @ wo, attn` applies the bias-free final mixer and returns the weights so every row can be checked against 1.0.

- **Numbers:** all shapes and values verified with python3 + NumPy 2.5.4 on the exact script above (seed 0; `x` drawn `(2, 5, 64)`, then `rng.normal(scale=0.1)` for `wq (64, 64)`, `wk (64, 32)`, `wv (64, 32)`, `wo (64, 64)` in that order). Pane shows batch 0, last token `t = 4`, and the selected head; `k`, `v`, `k_rep`, `v_rep` show KV head `h // 2`.
  - **Shapes by line:** L8 `x (2, 5, 64)`; L9 `q (2, 4, 5, 16)`; L10 `k (2, 2, 5, 16)`; L11 `v (2, 2, 5, 16)`; L12 `q, k` rotated, same shapes; L13 `k_rep (2, 4, 5, 16)`; L14 `v_rep (2, 4, 5, 16)`; L15 `scores (2, 4, 5, 5)`; L16 `future (5, 5) bool` with 10 `True` cells; L17 `scores (2, 4, 5, 5)`; L18 `e (2, 4, 5, 5)`; L19 `attn (2, 4, 5, 5)`; L20 `out` merged `(2, 5, 64)`; L21 final `out (2, 5, 64)` and `attn (2, 4, 5, 5)`; L28 prints `attn[0, 0, 4]`. Attention rows = `2 × 4 × 5 = 40`; max `|row sum − 1| = 2.22e-16`; future-cell weights exactly `0.0` (verified: max absolute weight on future positions is 0.0).
  - **Line map, stage, microcopy and pane values (all values 3 decimals; `−inf` shown as `−inf`):**

    | Line(s) | Stage | Microcopy (body font, annotation) | Pane title · shape | Caption | Values |
    | --- | --- | --- | --- | --- | --- |
    | 1 | Setup | "Setup: NumPy only, plus the four Tiny Llama attention sizes." | — | `no head axis here` | `H 4 · KV 2 · D 16 · THETA 500000` |
    | 2 | Setup | "H = 4 query heads, KV = 2 key/value heads, D = 16, RoPE theta 500,000." | — | `no head axis here` | `H 4 · KV 2 · D 16 · THETA 500000` |
    | 3 | RoPE | "rope(z) rotates every 16-number slice by its seat." | `ang (5, 8)` | `seat 4 angles` | `4.000 0.776 0.150 0.029` |
    | 4 | RoPE | "Angle for seat t and pair i: t × 500,000^(−2i/16)." | `ang (5, 8)` | `seat 4 angles` | `4.000 0.776 0.150 0.029` |
    | 5 | RoPE | "Split into even/odd pairs; take cosine and sine of each angle." | `cos / sin` | `seat 4, pair 0` | `cos −0.654 · sin −0.757` |
    | 6 | RoPE | "Stack rotated pairs back into the input shape (2, 4, 5, 16) or (2, 2, 5, 16)." | `q_rot (2, 4, 5, 16)` | `batch 0 · head h · seat 4` | h0 `1.023 −0.801 1.396 0.365`; h1 `−1.995 −0.623 −0.017 −0.112`; h2 `1.379 −1.591 0.318 1.899`; h3 `−0.181 −0.444 −1.092 0.693` |
    | 7 | Input | "attention takes the 64-wide rows and four weights; there are no biases." | `x (2, 5, 64)` | `batch 0 · token 4` | `−0.668 0.163 −0.831 2.346` |
    | 8 | Input | "Unpack the input: batch 2, five tokens, 64 numbers each." | `x (2, 5, 64)` | `batch 0 · token 4` | `−0.668 0.163 −0.831 2.346` |
    | 9 | Q | "wq is 64 by 64: reshape 64 into 4 heads of 16, then transpose heads beside batch." | `q (2, 4, 5, 16)` | `batch 0 · head h · seat 4` | h0 `−0.062 1.298 1.252 −0.717`; h1 `1.776 −1.103 −0.091 −0.068`; h2 `0.303 2.083 1.556 1.133`; h3 `0.454 0.154 −0.294 1.259` |
    | 10 | K | "wk is 64 by 32: only 2 KV heads of 16 come out." | `k (2, 2, 5, 16)` | `KV head h // 2 · seat 4` | KV 0 (Q h0–h1) `0.699 −0.356 −1.047 0.890`; KV 1 (Q h2–h3) `−0.093 −0.278 −0.258 −1.079` |
    | 11 | V | "wv is 64 by 32: 2 KV heads, 16 numbers each, waiting to be blended." | `v (2, 2, 5, 16)` | `KV head h // 2 · seat 4` | KV 0 `−0.529 −0.957 −0.686 0.744`; KV 1 `−0.052 0.902 0.844 −0.243` |
    | 12 | Rotate | "The same rope helper turns q and k by seat. v is not rotated." | `q_rot (2, 4, 5, 16)` | `batch 0 · head h · seat 4` | same per-head values as line 6 |
    | 13 | Share | "Repeat each KV head twice along axis 1: stored once, copied to 4 query heads." | `k_rep (2, 4, 5, 16)` | `Q head h ← KV head h // 2 · copy (h % 2) + 1 of 2` | h0 `−0.726 −0.296 −1.371 −0.098`; h1 same as h0; h2 `−0.150 0.252 0.571 −0.951`; h3 same as h2 |
    | 14 | Share | "Repeat each value head twice: v_rep has shape (2, 4, 5, 16)." | `v_rep (2, 4, 5, 16)` | `Q head h ← KV head h // 2 · copy (h % 2) + 1 of 2` | h0 `−0.529 −0.957 −0.686 0.744`; h1 same as h0; h2 `−0.052 0.902 0.844 −0.243`; h3 same as h2 |
    | 15 | Scores | "Each 16-number q dots its shared 16-number k, divided by √16 = 4." | `scores (2, 4, 5, 5)` | `batch 0 · head h · row 4 (unmasked)` | h0 `−0.131 0.213 −0.323 −0.409 −1.646`; h1 `0.743 −0.838 0.544 0.036 −0.187`; h2 `0.659 0.263 −0.944 1.963 0.389`; h3 `0.644 0.918 −0.189 0.240 −0.941` |
    | 16 | Mask | "triu(..., k=1) marks every cell right of the diagonal: 10 future seats." | `future (5, 5) bool` | `row 2: F F F T T` | `10 True cells above the diagonal` |
    | 17 | Mask | "Future seats become −inf, so exp sends them to exactly 0.0." | `scores (2, 4, 5, 5)` | `batch 0 · head h · row 2 (masked)` | h0 `−0.708 −0.110 0.480 −inf −inf`; h1 `0.148 −0.279 0.420 −inf −inf`; h2 `−0.795 0.793 0.385 −inf −inf`; h3 `−0.743 0.473 −1.045 −inf −inf` |
    | 18 | Softmax | "Subtract each row's largest score, then exp. No overflow; future stays 0.0." | `e (2, 4, 5, 5)` | `batch 0 · head h · row 2 (after exp)` | h0 `0.305 0.554 1.000 0.000 0.000`; h1 `0.763 0.497 1.000 0.000 0.000`; h2 `0.204 1.000 0.665 0.000 0.000`; h3 `0.296 1.000 0.219 0.000 0.000` |
    | 19 | Softmax | "Divide each row by its sum: 40 rows, each adds to 1.0." | `attn (2, 4, 5, 5)` | `batch 0 · head h · row 4 · sums to 1.0` | h0 `0.237 0.335 0.196 0.180 0.052`; h1 `0.343 0.071 0.281 0.169 0.135`; h2 `0.158 0.106 0.032 0.583 0.121`; h3 `0.276 0.363 0.120 0.184 0.057` |
    | 20 | Mix | "Blend the shared values, move heads back, fold 4 × 16 into 64." | `out (2, 5, 64)` | `batch 0 · token 4 · head h slice (before wo)` | h0 `−0.322 0.120 −0.121 −0.439`; h1 `0.255 0.422 0.344 −0.019`; h2 `0.164 0.707 −0.772 0.635`; h3 `0.415 0.588 −0.925 −0.127` |
    | 21 | Out | "wo mixes the stitched 64 into the final output; attn is returned too." | `out (2, 5, 64)` | `batch 0 · token 4 · after wo` | `0.257 −0.297 −0.447 −0.499` (plus tag `attn (2, 4, 5, 5)`) |
    | 22 | Driver | "Fixed seed 0: every run prints the same numbers." | `seed` | `driver` | `default_rng(0)` |
    | 23 | Driver | "Test input x: batch 2, five tokens, 64 numbers each." | `x (2, 5, 64)` | `batch 0 · token 4` | `−0.668 0.163 −0.831 2.346` |
    | 24 | Driver | "Weights drawn in order: wq (64, 64), wk (64, 32), wv (64, 32), wo (64, 64)." | `wq (64, 64)` | `first row of wq` | `−0.055 0.031 −0.061 −0.057` |
    | 25 | Driver | "Run attention once: out is (2, 5, 64), attn is (2, 4, 5, 5)." | `out (2, 5, 64)` | `returned tensors` | `0.257 −0.297 −0.447 −0.499` (plus tag `attn (2, 4, 5, 5)`) |
    | 26 | Printed output | "Printed output 1: output shape (2, 5, 64), weights shape (2, 4, 5, 5)." | `out · attn` | `printed line 1` | `(2, 5, 64) (2, 4, 5, 5)` |
    | 27 | Printed output | "Printed output 2: smallest and largest row sum are both 1.0." | `row sums` | `printed line 2 · 40 rows` | `min 1.0 · max 1.0` |
    | 28 | Printed output | "Printed output 3: batch 0, head 0, token 4 attends over five seats." | `attn[0, h, 4]` | `printed line 3 fixes head 0 · sums to 1.0` | same per-head row-4 values as line 19; head 0 default matches print |

  - Extra verified numbers not shown in panes: `out[0, 0, :4] = [−0.371, −0.837, 0.252, −0.204]`; `attn.sum(-1)` exact min `0.9999999999999998`, exact max `1.0000000000000002`; `ang` row 4 first four `[4.000, 0.776, 0.150, 0.029]`; `cos(4.000) = −0.654`, `sin(4.000) = −0.757`; `rope` verified against the BRIEF pair formula `(a cos − b sin, a sin + b cos)` with `angle = pos × 500,000^(−2i/16)` (allclose True). Check answer: `(B, T, 4, 16)`. Tiny config: theta 500,000, `eps 1e-5` (not used in attention), no biases, `D = 16`, `KV = 2`, `H = 4`.

- **Hand-drawn details:**
  1. Brass microscope (rough seeded strokes, highlight-ochre tube, pencil hatching) arching over the lens pane; its objective ring sits directly above the pane title and wears a small yellow highlighter glint that re-stamps once when the active line changes (static in reduced motion); two dashed pencil rays from the lens to the pane values.
  2. Shape-trail tickets with punched string holes joined by a pencil thread; the active ticket is double-underlined in red pencil (`#C8462F`) with a tiny paper corner curl, while others sit at 65% ink.
  3. Active code line's number carries a hand-drawn arrow across the gutter from the code slip to the stage label (e.g. `line 9 → Q`), and the microcopy strip is underlined by a rough highlighter swipe matching the active stage.
  4. The fill-in-the-blank check strip is taped at both ends with torn masking-tape corners; its blank is a double pencil rule, and on success the pen-blue `(B, T, 4, 16)` appears written into the blank with a drawn mint tick and `reshaped` stamp; the printed output lines under the slip each get a small drawn mint tick.

- **Avoid:** reusing GPT-2 3.3's ten-stage fold-out schematic, verify card with a `Run check` button, or annotated walker with planted-bug chips, buggy-line swaps and "checks pass, bug still inside" drama (this chapter has no bug hunt at all); calling `CodeBlock` without walker mode (`onLineClick` + `activeLine` must be passed); adding clickable blank lines or non-button lines to the walker; writing a finite mask stand-in like `-1e10` in the code (Llama convention here is `-np.inf`, and UI writes `−inf`); rotating `v` (only `q` and `k` get RoPE); using a different RoPE sign or theta; transposing before reshaping in line 9 (the check's whole point is the reshape `(B, T, 4, 16)` before the transpose); returning only `out` and dropping `attn`; recomputing pane floats in JS in a different order than the Python run (embed verified values keyed by line and head); making the code slip push the page sideways at any width (it scrolls inside itself only); double-announcing updates from two live regions; mixing the 3.2 stand-in shapes with this run's seed-0 values (3.2's `q, k, v` are drawn directly as per-head tensors; 3.3's come from `x @ wq` after `rope`).

- **Implementation hints:** `Ch3_3InNumpy.tsx`; import `TINY` from `../../data`; `CodeBlock` from `../../../gpt2/kit/CodeBlock` in walker mode with `label="attention.py"`, `activeLine={activeLine}`, `onLineClick={setActiveLine}`, `output={OUTPUT_3_LINES}` (the three verified printed lines); `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`scope-arm`, `scope-knob`, `scope-tube`, `scope-ring`, `lens-ray-a`, `lens-ray-b`, `tape-l`, `tape-r`, `trail-thread`, `check-tape-l`, `check-tape-r`, `curl-corner`). Put all verified data in `lesson3/parts.tsx`: `SRC_3` (the 28 lines as a single string, exactly as printed in this blueprint), `OUTPUT_3` (three output lines), `STAGE_BY_LINE: Record<number, StageId>`, `STAGE_LABEL`, `MICROCOPY[line]`, `PANE[line]` with `{ title, caption, valuesByHead?: string[][], staticValues?: string, mapping?: (h: number) => string }` reading the verified 3-decimal strings from the table above (store strings, including the minus sign, so no locale/float drift). State in `Ch3_3InNumpy.tsx`: `activeLine` (default 9), `head` (default 0, 0–3), `checkPick: number | null`, `checkSolved: boolean`; plus a single `announcement` string state rendered in one visually-hidden `aria-live="polite"` region that receives line/head updates and check feedback (never two live regions). Line-to-stage map helper: stage `Setup` 1–2, `RoPE` 3–6, `Input` 7–8, `Q` 9, `K` 10, `V` 11, `Rotate` 12, `Share` 13–14, `Scores` 15, `Mask` 16–17, `Softmax` 18–19, `Mix` 20, `Out` 21, `Driver` 22–25, `Printed output` 26–28. Mapping tags: on lines 10–11 show `KV head ${Math.floor(head / 2)} · serves Q heads ${2 * Math.floor(head / 2)}–${2 * Math.floor(head / 2) + 1}`; on lines 13–14 show `Q head ${head} ← KV head ${Math.floor(head / 2)} · copy ${(head % 2) + 1} of 2`; on lines 1–5, 7–8, 16, 21–27 add `no head axis here` (line 28 keeps the head selector live: `attn[0, h, 4]` values follow `head`, default head 0 matching the printed line). Shape-trail tickets are seven `<button aria-current={isActive}>` calling `setActiveLine(repLine)`; their labels and representative lines as in Main visual. CodeBlock wraps long lines with its own horizontal scroll inside `.code-slip-body`; do not shrink mono below 11.5px. Animations only under `prefers-reduced-motion: no-preference` (highlighter swipe 160ms, pane value cross-fade 140ms, lens-ring glint 120ms one-shot); static base pose must show line 9 active with all pane values and the shape trail. CSS in `./lesson.css` (import `./lesson.css`); local class prefix `.ll3-np-…`; root `container-type: inline-size` with breakpoints 600 / 380 / 300px (two columns → single column at ≤ 380px). Check chips: four native buttons; on click set pick; if correct set solved and write the blank; on miss keep all chips enabled and show the exact nudge; `aria-pressed` reflects the last pick.
