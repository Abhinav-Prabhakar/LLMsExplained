# Lesson 3 — Attention through glass  (tab: "Through glass")

**Promise:** Three unbiased projections, near and far attention windows, a 50·tanh score cap, and all of Gemma 2's attention written out in NumPy.

**Story:** Lesson 3 opens the glass box between the normalized row and the next residual add. 3.0 threads one glass row through four brass projection rings so the lack of biases and the 4-query-to-2-KV bracket become physical. 3.1 sets a 12 × 12 score grid behind one tall frosted sash so near layer 0 (8 seats back) and far layer 1 (the whole prompt) can be slid, counted and tapped. 3.2 sends raw scores through a two-roller brass press with a query-scale selector and a stop knob: scale first, then 50·tanh, then the mask and softmax. 3.3 cranks the same pipeline station by station through `attention.py` on a hand-cranked grinding lathe, ending at the exact printed output and a `<select>` line check.

**Visual world:** Four distinct glassworks scenes on the shared Field Notes paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`) wires/arrows/water, marker-red (`#C8462F`) callouts and pencil slashes, highlighter yellow (`#F6D64A`) for the current row or line, and mint (`#BFE3C6`) for confirmations. 3.0 is the optical grinder's assembly bench: four brass lens rings `wq`, `wk`, `wv`, `wo` on small cradles, an empty velvet bias tray, a brass GQA wire bracket and a glass row. 3.1 is one tall mullioned window: a 12 × 12 etched glass score grid under a tall frosted sash riding a vertical brass track. 3.2 is a brass rolling press with two polished rollers, a dial gauge, a four-stop knob and a catch tray of scored glass tiles. 3.3 is a hand-cranked grinding lathe: wooden-handled crank, stitched leather polishing wheel, long glass slide in a brass carriage and the code slip. None copies GPT-2's library slips, folding screen or reading lamps; Llama 3's cutting mat, radio patch bay or execution microscope; BERT's round-table grid or 12-lens tray; Mixtral's practice amp, paint tins or rain gauges; or the planned Qwen night market. Among Gemma neighbours: 3.0's brass rings are not 2.2's two rotating prism mounts on a seat rail or 6.0's fanned spectroscope beams; 3.1's sliding frosted sash is not 6.1's static two-sash cache window wall; 3.2's twin-roller press is not 4.2's exit door and cap gauge; 3.3's flat-bed grinding lathe is not 2.1's compact trim-dial glass lathe or 4.3's long black optical bench with eight carriers. No box-inside-box, no boxed quiz card, no emoji, no Unicode tick/cross glyphs.

**Code thread:** Four tested snippets under `gemma/`: `qkv.py` (no-bias projections, ring shapes and counts, GQA head map `[0, 0, 1, 1]`), `windows.py` (local window 8 vs global causal mask on T = 12, row 10 sets, row counts, totals 68 / 78), `softcap.py` (`c·tanh(x/c)` at 10 / 50 / 100 / 150, final cap 30 at 45, query scales 0.25 / 0.0625 / 0.0833), `attention.py` (complete Tiny attention: `rope`, project, reshape, RoPE, `np.repeat` GQA, ×0.25, 50-cap, -inf mask, stable softmax, `@ v`, merge, `@ wo`). It fixes the names carried into Lessons 4–6: weights `wq (C, H·D)`, `wk (C, KV·D)`, `wv (C, KV·D)`, `wo (H·D, C)`; tensors `x, q, k, v, k_rep, v_rep, s, w, out`; dims `B, T, C, H, KV, D` with `D = head_dim`, `KV = n_kv_heads`; `out (B, H, T, D)` merges to `(B, T, C)`. No biases anywhere; there is no `lm_head`.

**Real result by the end:** A learner who can explain four unbiased projections and the GQA bracket (`Q0, Q1 → KV0`; `Q2, Q3 → KV1`; 12,288 Tiny attention parameters; 2B rings non-square 2,304 → 2,048 → 2,304); slide the sash across the 12 × 12 grid and read exact visible spans (layer 0 row 10: columns 3–10, 8 visible; layer 1: columns 0–10, 11 visible; totals 68 / 78); state the order scale (0.25 Tiny, 0.0625 2B/9B, 0.0833 for 27B because `query_pre_attn_scalar` is 144 not head_dim 128) → 50·tanh cap → mask → softmax (raw 100 → 48.20 at cap 50); and run `attention.py` to get `(2, 5, 64) [-0.371 -0.837  0.252] True`, naming line 18 `s = 50 * np.tanh(s / 50)`.

---

## 3.0 — Q · K · V · "Three projections, no biases."

- **Intro (one line, shown under the title):** One row meets four matrices: query, key, value and output. Gemma 2 adds no bias; 4 query heads share 2 KV heads.

- **Why this, now:** Every attention block starts from one normalized row and four matrices, with no bias vectors and a grouped-query split. Meeting the four brass rings and the wire bracket before arrays fixes `wq`, `wk`, `wv`, `wo`, the head counts 4 and 2, and the no-bias rule reused in 3.3, 4.1, 5.1, 6.2 and 6.3.

- **Main visual:** Optical grinder's assembly bench on open paper — no outer bordered panel, no box-inside-box; the bench surface is a single pencil horizon line.
  - **608px:** At left a cream paper slip taped at its corner reads `x (1, 5, 64)` in mono and feeds a horizontal glass rod (64 glass beads drawn along a clear strip) into the bench. Across the bench sit four large **brass lens rings** on low wooden cradles, each a real `<button>` (≥96 × 104px): `wq`, `wk`, `wv`, `wo`. Each ring carries an engraved mono name at its rim and a small hanging paper tag with its shape and count:
    - Tiny (default): `wq (64, 64) · 4,096` · `wk (64, 32) · 2,048` · `wv (64, 32) · 2,048` · `wo (64, 64) · 4,096`. A taped plate under the bench centre reads `attention params 12,288` with the pencilled sum `4,096 + 2,048 + 2,048 + 4,096`.
    - `wq`, `wk`, `wv` sit side by side over the row; `wo` sits to their right on a curved pen-blue return line that comes back from a small mixing dish labelled `scores → softmax → @ v`, and exits as a paper slip `out (1, 5, 64)`.
    - The active ring has a highlighter-yellow stripe behind its cradle and a small hand-face job card in a fixed slot beneath the bench: `wq` → `64 in, 4 query heads of 16`; `wk` → `64 in, 2 key heads of 16`; `wv` → `64 in, 2 value heads of 16`; `wo` → `4 heads of 16, back to 64`.
    - Under the rings, a brass **GQA wire bracket**: four pen-blue query wires leave `wq` labelled `Q0 Q1 Q2 Q3`; two pen-blue KV wires leave `wk`/`wv` labelled `KV0 KV1`; the bracket loops `Q0, Q1 → KV0` and `Q2, Q3 → KV1` (each loop is a drawn brass ring clip around its pair), with the pencil note `4 Q share 2 KV` and the mono tag `[0, 0, 1, 1]`.
    - At the front-left corner, a shallow oval **velvet bias tray** lined in deep green-grey velvet is completely empty; a taped tag on its rim reads `bias · empty` in hand face and a pencil note reads `no bias, anywhere`. The tray is a real `<button>` (`aria-expanded={biasOpen}`) that opens a small taped card: `attention_bias: false — no bias on wq, wk, wv, wo or any norm.`
    - Top right: shared **Toggle** `id="gm3-10-mode"`, label `Model size`, `offText="Tiny · 4 Q / 2 KV"`, `onText="Gemma 2 2B · 8 Q / 4 KV"`, default off.
    - At 2B, ring tags become `wq (2304, 2048) · 4,718,592` · `wk (2304, 1024) · 2,359,296` · `wv (2304, 1024) · 2,359,296` · `wo (2048, 2304) · 4,718,592`; the total plate reads `attention params 14,155,776`; the job cards read `2,304 in, 8 query heads of 256` (`wq`), `2,304 in, 4 KV heads of 256` (`wk`, `wv`), `8 heads of 256, back to 2,304` (`wo`); a red pencil note under `wq`/`wo` reads `2,304 → 2,048 → 2,304: not square`; the wire bracket expands to eight query wires `Q0`–`Q7` grouped in four pairs onto `KV0`–`KV3` (same pair pattern `[h // 2]`), with pencil note `still pairs: group 2`. The bias tray stays empty and unchanged; the row slip reads `x (B, T, 2304)` and shape tags show `q (B, 8, T, 256)`, `k, v (B, 4, T, 256)`, `out (B, T, 2304)`. In Tiny mode shape tags show `q (1, 4, 5, 16)`, `k, v (1, 2, 5, 16)`, `out (1, 5, 64)`.
    - Hand-face caption labels along the bench: `each ring = one weight matrix` with a pencil arrow to `wq`; `no bias` with a pen-blue arrow to the tray; `Q0, Q1 → KV0` and `Q2, Q3 → KV1` on the bracket loops.
  - **480px:** row slip and toggle on one top row; rings become a 2 × 2 grid of brass ring buttons (each ≥120 × 100px) with their tags; `wo` keeps the return-line doodle entering from the bracket; GQA bracket and job card span full width beneath; bias tray sits beside the total plate; labels gather into one pencil strip.
  - **350px:** rings stay 2 × 2 but tags wrap to two mono lines (`wq (64, 64)` / `4,096`); shape tags wrap under the job card; the bracket prints as two labelled rows `Q0, Q1 → KV0` and `Q2, Q3 → KV1` (2B: four rows) with short pen-blue loop chips; toggle full width above; total plate, bias tray and caption strip stack.
  - **280px:** rings become a vertical list of four full-width brass-ring rows (each `<button>` ≥44px tall, ≥56px wide) with the ring disc at left and name, shape and count in mono at right; job card below in a pencilled slot; bracket as two (or four) stacked pair rows; bias tray, total plate and toggle full width; no text clipped, no horizontal scroll.
  - **Motion (no-preference):** selecting a ring turns its brass rim 12° and slides the job card up 4px (≤180ms); toggling Tiny/2B redraws the bracket wires with a 200ms `stroke-dashoffset` sweep and swaps tags with a 120ms crossfade; opening the bias card unfolds it 140ms. Nothing loops.
  - **Reduced-motion static pose:** initial state Tiny, active ring `wq`, bias card closed, all ring tags, bracket pairs, total plate and tray visible with no animation; selecting rings, toggling 2B and opening/closing the tray swap all text and drawings instantly. Every fact is present without motion.

- **Interaction:**
  - **Initial state:** `mode = "tiny"`, `activeRing = "wq"`, `biasOpen = false`. Scene live region: `Tiny Gemma: wq (64, 64), 4,096 parameters. Four rings, 12,288 attention parameters. Q0 and Q1 read KV0; Q2 and Q3 read KV1.`
  - **Controls (all native buttons / switch, ≥44px tall, spaced ≥8px):**
    1. **Toggle** (shared `Toggle`, `role="switch"`): `id="gm3-10-mode"`, `label="Model size"`, `checked={mode === "2b"}`, `onChange={(on) => setMode(on ? "2b" : "tiny")}`, `offText="Tiny · 4 Q / 2 KV"`, `onText="Gemma 2 2B · 8 Q / 4 KV"`.
    2. **Four ring buttons** `wq`, `wk`, `wv`, `wo` in that order, `aria-pressed={activeRing === id}`, `aria-label="{id} ring, shape {shape}, {count} parameters"`. Selecting sets `activeRing`.
    3. **Bias tray button**, `aria-expanded={biasOpen}`, `aria-controls="gm3-10-bias-card"`, label `Bias tray`; toggles `biasOpen` and shows/hides the taped card text.
    4. Check controls: four chip buttons `Q0`–`Q3` (`aria-pressed`) and `Confirm` (see Check yourself).
  - **State table (pure data in `parts.tsx`, values from `TINY` and `GEMMA2_2B`):**

    | mode | ring | shape | params | job (hand face, ≤10 words) |
    | --- | --- | --- | --- | --- |
    | Tiny | `wq` | `(64, 64)` | 4,096 | `64 in, 4 query heads of 16` |
    | Tiny | `wk` | `(64, 32)` | 2,048 | `64 in, 2 key heads of 16` |
    | Tiny | `wv` | `(64, 32)` | 2,048 | `64 in, 2 value heads of 16` |
    | Tiny | `wo` | `(64, 64)` | 4,096 | `4 heads of 16, back to 64` |
    | 2B | `wq` | `(2304, 2048)` | 4,718,592 | `2,304 in, 8 query heads of 256` |
    | 2B | `wk` | `(2304, 1024)` | 2,359,296 | `2,304 in, 4 KV heads of 256` |
    | 2B | `wv` | `(2304, 1024)` | 2,359,296 | `2,304 in, 4 KV heads of 256` |
    | 2B | `wo` | `(2048, 2304)` | 4,718,592 | `8 heads of 256, back to 2,304` |

    Bracket maps: Tiny `[0, 0, 1, 1]`, 2B `[0, 0, 1, 1, 2, 2, 3, 3]`, both `Array.from({length: H}, (_, h) => Math.floor(h / 2))` with `H = 4` or `8`. Totals: Tiny `12,288`; 2B `14,155,776`. Shape tags: Tiny `q (1, 4, 5, 16)`, `k, v (1, 2, 5, 16)`, `out (1, 5, 64)`; 2B `q (B, 8, T, 256)`, `k, v (B, 4, T, 256)`, `out (B, T, 2304)`.
  - **Exact `aria-live="polite"` announcements (scene status node, separate from check):**
    - *Select a ring (Tiny):* `wq selected: shape (64, 64), 4,096 parameters, 64 in to 4 query heads of 16.` · `wk selected: shape (64, 32), 2,048 parameters, 64 in to 2 key heads of 16.` · `wv selected: shape (64, 32), 2,048 parameters, 64 in to 2 value heads of 16.` · `wo selected: shape (64, 64), 4,096 parameters, 4 heads of 16 back to 64.`
    - *Select a ring (2B):* `wq selected: shape (2304, 2048), 4,718,592 parameters, 2,304 in to 8 query heads of 256; attention width 2,048 is not the row width 2,304.` · `wk selected: shape (2304, 1024), 2,359,296 parameters, 2,304 in to 4 KV heads of 256.` · `wv selected: shape (2304, 1024), 2,359,296 parameters, 2,304 in to 4 KV heads of 256.` · `wo selected: shape (2048, 2304), 4,718,592 parameters, 8 heads of 256 back to 2,304; attention width 2,048 is not the row width 2,304.`
    - *Toggle to 2B:* `Gemma 2 2B: 8 query heads share 4 KV heads. wq (2304, 2048), wk (2304, 1024), wv (2304, 1024), wo (2048, 2304). Attention parameters 14,155,776. Queries and output are not square: attention width 2,048, row width 2,304. The bias tray stays empty.`
    - *Toggle to Tiny:* `Tiny Gemma: 4 query heads share 2 KV heads. wq (64, 64), wk (64, 32), wv (64, 32), wo (64, 64). Attention parameters 12,288. The bias tray stays empty.`
    - *Bias tray open:* `Bias tray empty: Gemma 2 adds no bias on wq, wk, wv, wo or any norm (attention_bias: false).` *Closed:* `Bias tray closed; it stays empty.` (Bias truth remains in body copy.)
  - **Keyboard / tap:** DOM order is Toggle → `wq` → `wk` → `wv` → `wo` → bias tray → check `Q0`–`Q3` → `Confirm`. Tab/Shift+Tab moves; Enter/Space activates; ring selection uses `aria-pressed`; focus stays on the pressed control; shared dashed pen-blue `:focus-visible` ring never removed. No drag, no hover-only content; every tag and bracket pair is readable text, never colour alone (active ring also has yellow stripe + job card).

- **Copy:**
  - *Intro (body font, shell):* One row meets four matrices: query, key, value and output. Gemma 2 adds no bias; 4 query heads share 2 KV heads.
  - *Hand line above the bench (hand face):* `Four rings, no bias.`
  - *Body paragraph 1:* Each layer projects the row four times. Three rings make queries, keys and values; the fourth mixes the heads back into one row.
  - *Body paragraph 2:* No bias vectors: the velvet tray stays empty. Tiny Gemma shares 2 KV heads among 4 query heads: Q0, Q1 read KV0; Q2, Q3 read KV1.
  - *Body paragraph 3:* At 2B the row is 2,304 wide, but queries and output are 2,048: not square. Tiny is square by coincidence (4 × 16 = 64).
  - *Bridge at end of chapter (to 3.1):* Next: who each head may look back at.
  - *Render notes:* `attention_bias: false` and `wq`, `wk`, `wv`, `wo`, `Q0`–`Q3`, `KV0`, `KV1` render in mono/`Py` without backtick glyphs; the formula `4 × 16 = 64` renders `×` as the multiplication sign only.
  - *Diagram labels (excluded from prose word count):* `x (1, 5, 64)` · `out (1, 5, 64)` · ring names and tags `(64, 64) · 4,096`, `(64, 32) · 2,048`, `(2304, 2048) · 4,718,592`, `(2304, 1024) · 2,359,296`, `(2048, 2304) · 4,718,592` · `attention params 12,288` / `14,155,776` · `4,096 + 2,048 + 2,048 + 4,096` · `Q0 Q1 Q2 Q3` · `KV0 KV1` · `[0, 0, 1, 1]` · `bias · empty` · `no bias, anywhere` · `attention_bias: false — no bias on wq, wk, wv, wo or any norm.` · `2,304 → 2,048 → 2,304: not square` · `still pairs: group 2` · job-card lines from the table above · caption labels `each ring = one weight matrix` · `no bias` · `Q0, Q1 → KV0` · `Q2, Q3 → KV1` · toggle texts `Tiny · 4 Q / 2 KV` / `Gemma 2 2B · 8 Q / 4 KV` · shape tags above · `for Tiny Gemma` beside the check chips.
  - *Prose word count:* 108 words (intro 22 + hand line 4 + body paragraphs 23 + 26 + 25 + bridge 8). Labels, readouts, diagram text, feedback strings and code excluded.

- **Check yourself:**
  - **Format:** Multi-select brass wire tags with a Confirm button — four small loop-tag chips (`Q0`–`Q3`) hung under the GQA bracket and one doodled `Confirm` push-button; no frame, no quiz card. 608px: prompt line, chips in one row, Confirm beside them; ≤480px: chips row + Confirm under; ≤280px: chips 2 × 2 (each ≥56 × 44px), Confirm full width ≥44px tall.
  - **Placement:** Directly under the GQA bracket and bench, above body paragraph 1. A pencilled hand-face note beside the chips reads `for Tiny Gemma`.
  - **Prompt (body font, exact):** `Tick every query head that reads KV head 1 in Tiny Gemma, then press Confirm.`
  - **Options:** toggle chips `Q0`, `Q1`, `Q2`, `Q3` (native `<button>`, `aria-pressed`, ≥44 × 44px at every width) and `Confirm` (native `<button>`, ≥44px tall, always enabled).
  - **Correct selection:** exactly `Q2` and `Q3` selected (`Q0`, `Q1` unselected), then `Confirm`. [Q2] and [Q3] tags snap into a mint-drawn loop with a mint hand-drawn tick; body-font reveal: "Q2 and Q3. With 4 query heads sharing 2 KV heads (group 2), head h reads KV head h // 2: Q0 and Q1 read KV0, Q2 and Q3 read KV1."
  - **Miss nudges (exact, body-font pencil notes; evaluated only on Confirm; no red X, never the word "Wrong"):**
    - Confirm with no chip selected: "Tick two heads before confirming: each KV head serves a pair of query heads."
    - Confirm with any of `Q0` or `Q1` selected: "Q0 and Q1 belong to the first pair — they read KV0. Only Q2 and Q3 read KV1."
    - Confirm with only one of `Q2` / `Q3` selected (and no `Q0` / `Q1`): "KV1 serves a whole pair, not one head: tick both Q2 and Q3."
  - **Retries, keyboard, targets, live region:** all four chips stay enabled and toggle freely; `Confirm` is always enabled. Each `Confirm` press announces its nudge or the reveal through the check's own `aria-live="polite"` node (separate from the scene status node; nothing is announced twice). After the correct selection is confirmed, the mint tick and reveal persist; toggling chips or pressing `Confirm` again re-announces the solved reveal without clearing it. Keyboard: Tab reaches `Q0`, `Q1`, `Q2`, `Q3`, `Confirm` in order; Enter/Space toggles or confirms; focus stays on the pressed control; visible focus ring. Targets ≥44px everywhere. The check always refers to Tiny Gemma even if the model toggle is on 2B (stated by the `for Tiny Gemma` tag and prompt).

- **Python snippet:** S3.0 `qkv.py` (15 lines, NumPy only; run with `/opt/homebrew/opt/python@3.13/bin/python3.13`, NumPy 2.3.1 — output identical to the BRIEF 2.5.4 pack).
  ```python
  import numpy as np

  B, T, C, H, KV, D = 1, 5, 64, 4, 2, 16
  rng = np.random.default_rng(0)
  x = rng.normal(size=(B, T, C))
  wq = rng.normal(scale=0.1, size=(C, H * D))       # (64, 64) = 4,096
  wk = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
  wv = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
  wo = rng.normal(scale=0.1, size=(H * D, C))       # (64, 64) = 4,096
  q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
  k = (x @ wk).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
  v = (x @ wv).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
  print(wq.shape, wk.shape, wv.shape, wo.shape)
  print(q.shape, k.shape, v.shape, wq.size + wk.size + wv.size + wo.size)
  print("q head -> kv head:", [h // (H // KV) for h in range(H)])
  ```
  - **Exact output:**
    ```text
    (64, 64) (64, 32) (64, 32) (64, 64)
    (1, 4, 5, 16) (1, 2, 5, 16) (1, 2, 5, 16) 12288
    q head -> kv head: [0, 0, 1, 1]
    ```
  - **Labels to point at in the code:** `wq (C, H * D)`, `wk/wv (C, KV * D)`, `wo (H * D, C)` — "four matrices, and no bias vector attached to any of them; sizes 4,096 + 2,048 + 2,048 + 4,096 = 12,288"; `[h // (H // KV) for h in range(H)]` — "prints [0, 0, 1, 1]: Q0, Q1 read KV0; Q2, Q3 read KV1." `CodeBlock` props: `label="qkv.py"`, `output={`(64, 64) (64, 32) (64, 32) (64, 64)\n(1, 4, 5, 16) (1, 2, 5, 16) (1, 2, 5, 16) 12288\nq head -> kv head: [0, 0, 1, 1]`}`.

- **Numbers:** Tiny: `C = 64`, `H = 4`, `KV = 2`, group 2, `D = 16`; ring shapes/counts `wq 64 × 64 = 4,096`, `wk 64 × 32 = 2,048`, `wv 64 × 32 = 2,048`, `wo 64 × 64 = 4,096`, total `12,288` (`TINY` in `data.ts`; BRIEF "Tiny Gemma — 139,840 parameters" and "3.0 projections"; `count_params.py`; `qkv.py` prints 12288). B = 1, T = 5 shapes from `qkv.py`: `q (1, 4, 5, 16)`, `k (1, 2, 5, 16)`, `v (1, 2, 5, 16)`; merged output `out (1, 5, 64)`. GQA map `[0, 0, 1, 1]` = `h // (H // KV)` (BRIEF 3.0 anchor; `qkv.py` output). 2B: `C = 2,304`, `H = 8`, `KV = 4`, group 2, `D = 256`, attention width `H·D = 2,048`; ring shapes `wq (2304, 2048) = 4,718,592`, `wk (2304, 1024) = 2,359,296`, `wv (2304, 1024) = 2,359,296`, `wo (2048, 2304) = 4,718,592`; attention total `14,155,776` (`GEMMA2_2B.layerAttn`; BRIEF canon + "Gemma 2 quirks"); 2B bracket map `[0, 0, 1, 1, 2, 2, 3, 3]` from the same `h // 2` rule. No biases on any projection or norm (`attention_bias: false`; BRIEF quirks). Tiny is square only because `H·D = 4 × 16 = 64` happens to equal `C` (BRIEF quirks).

- **Hand-drawn details:** (1) Empty oval velvet bias tray outlined in pencil with a marker-red callout line to the hand tag `bias · empty` and a pen-blue arrow from the note `no bias, anywhere`; (2) brass wire bracket with two loop clips drawn around `Q0, Q1` and `Q2, Q3`, each loop tagged `→ KV0` / `→ KV1`, plus a pencil curly bracket under the two loops lettered `4 Q share 2 KV`; (3) red pencil underline under `2,304 → 2,048 → 2,304` on the 2B ring tags with the pencilled words `not square`; (4) taped total plate `attention params 12,288` with the pencilled sum `4,096 + 2,048 + 2,048 + 4,096` underneath and, once confirmed, a mint hand-drawn tick on the two selected check tags.

- **Avoid:** No library slips, three-card fan, paper strips, tailor's cutting mat, shears, practice amp or paint tins (GPT-2 3.0, Llama 3 3.0, Mixtral 3.0); no spectroscope beams (6.0) or rotating prism mounts on a seat rail (2.2); no lathe (3.3). Never draw a filled bias slot or imply biases exist; never call 2B's `wq`/`wo` square or say attention width equals hidden width; keep 8 query heads vs 4 KV heads distinct at 2B; never use a separate `lm_head`; no red X, no "Wrong", no emoji or tick/cross glyphs; never rely on the yellow stripe alone (active ring also has the job card and `aria-pressed`).

- **Implementation hints:** Builder file `src/gemma/chapters/lesson3/Ch3_0Qkv.tsx` (+ `lesson3/parts.tsx`, `lesson3/lesson.css`). Imports: `import { TINY, GEMMA2_2B, fmt } from "../../data";`, `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Toggle } from "../../../components/Toggle";`, `import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";`, `import { roughLine, roughRect, roughEllipse, roughArrow } from "../../../lib/rough";`. State: `mode: "tiny" | "2b"`, `activeRing: "wq" | "wk" | "wv" | "wo"`, `biasOpen: boolean`; check `picked: Set<"Q0" | "Q1" | "Q2" | "Q3">`, `solved: boolean`, `checkMsg: string`. Constants in `parts.tsx`: `RINGS_TINY`, `RINGS_2B` (shape strings, counts from `TINY.attnQ` etc. or literal verified numbers), `GQA_TINY = [0,0,1,1]`, `GQA_2B = [0,0,1,1,2,2,3,3]`, `CHECK_ANSWER = ["Q2","Q3"]`, `nudge(picked)` returning the exact strings above. Render brass rings as seeded SVG (seeds `gm3-10-ring-{id}`, `gm3-10-bracket`, `gm3-10-tray`) with real HTML `<button>` overlays for ring hits, tray and toggle (never SVG-only hit areas). CSS root `container-type: inline-size`; container queries at 480, 350, 280; every class/keyframe/custom property prefixed `.gm3-` / `gm3-`; keyframes inside `@media (prefers-reduced-motion: no-preference)` only. Two separate `aria-live="polite"` nodes (scene, check). Use `fmt(...)` for counts on tags (`fmt(4718592)` → `4,718,592`), and `aria-pressed`/`aria-expanded` as specified. `CodeBlock` with exact snippet text and 3-line output; no `tinyRun.json` import.

---

## 3.1 — Windows · "Near layer, then far layer."

- **Intro (one line, shown under the title):** Layer 0 looks only 8 tokens back; layer 1 sees the whole prompt. The attention width differs from the row width.

- **Why this, now:** Attention is causal, and Gemma 2 alternates a local window in layer 0 with full global attention in layer 1. A 12 × 12 grid with a sliding frosted sash makes the mask something the learner can move and count: row 10 local starts at column 3 (8 visible), global starts at column 0 (11 visible), and the whole grid holds 68 versus 78 clear cells. The intro's width sentence is tied to a taped margin note (`2B width 2,048, not 2,304`).

- **Main visual:** One tall mullioned window on open paper — a 12 × 12 etched glass score grid under one tall frosted sash on a brass track; no outer panel, no box-inside-box.
  - **608px:** The brass window frame holds a 12-column × 12-row grid of small glass panes. Column headers `0`–`11` (key seats `j`) in mono run across the top; row headers `0`–`11` (query seats `i`) in mono down the left. Each pane is drawn etched glass: allowed cells are clear with a small pen-blue dot; masked cells are pale frosted with diagonal pencil hatch and are never colour-only (frost pattern + diagonal hatch + the sash slot). The full grid is drawn in a compact 34px cell at 608px so the whole 12 × 12 mask pattern (local band in layer 0, triangle in layer 1) remains visible.
  - **The sash:** one tall brass-framed frosted sash spans the grid height, riding vertical brass tracks at both sides. Its frosted body covers the grid; a clear horizontal viewing slot one row high sits at the active query row and its clear width spans exactly that row's allowed columns (`L(row, layer) … row`). Row 10 in layer 0: the slot is clear over columns 3–10 and frosted over columns 0–2 and 11. Row 10 in layer 1: clear over columns 0–10, frosted over 11. A brass pull handle sits on the sash's right edge at slot height, tagged `slide the sash` in hand face. The active row's row header is backed by a highlighter-yellow stripe and a small taped tag `row 10`; a marker-red pencil arrow points from the tag to the sash slot. Through the frosted body the other rows' clear dots remain faintly visible so the whole mask band/triangle reads at once.
  - **Track and controls:** a vertical brass rail at the right of the window carries the sash (drag or tap the rail; tapping a rail notch picks row 0–11). Beside it, doodled `Row −` and `Row +` push-buttons as tap/keyboard fallbacks. The sash handle is a focusable slider (`role="slider"`, `tabIndex={0}`, `aria-valuemin={0}`, `aria-valuemax={11}`, `aria-valuenow={row}`, `aria-valuetext={"row " + row}`, `aria-label="Sash query row"`): dragging moves the sash; click/tap on the track jumps to that row; ArrowUp/ArrowLeft = row − 1, ArrowDown/ArrowRight = row + 1, Home = 0, End = 11, PageUp = row − 4, PageDown = row + 4.
  - **Layer toggle:** shared `Toggle` above the window top-left: `id="gm3-11-layer"`, `label="Attention layer"`, `offText="Layer 0 · local 8"`, `onText="Layer 1 · global"`, default off (local).
  - **Readout plate (under the frame, right of a pencil `W = 8` tag):** `layer 0 · local window 8 · row 10 · columns 3–10 · 8 visible of 12`; beneath it a small total tag `all 12 rows: 68 clear` (layer 0) or `78 clear` (layer 1). When the slot covers one column (row 0): `column 0 · 1 visible of 12`.
  - **Row strip (under the readout, aligned with the grid columns at 608px):** twelve real pane buttons for the active query row, in column order `0`–`11`, each 44 × 44px at 608px with 2px gaps (12 × 44 + 11 × 2 = 550px fits 608): each pane shows its column number in mono, is clear with a pen-blue dot when visible, or frosted + diagonal hatch + the word `masked` when masked; accessible label `Cell ({row}, {j}), column {j}, {visible|masked} in layer {layer}`. A small pen-blue bracket over the strip's clear span is tagged `row {row}: {L}–{row}`. These twelve buttons are the check options and the tap-to-inspect surface at every width.
  - **Taped notes on the frame:** pencil margin note `2B width 2,048, not 2,304` (hand face) at the upper right rail; a taped slip at the bottom left `real Gemma 2: local window 4,096` (hand face); a pencil note beside the sash `window 8 = current + 7 before`.
  - **480px:** grid shrinks to ~20px cells (still all 12 × 12, all headers visible in 8px mono); sash and slot scale with the grid; the row strip wraps into 2 rows of 6 (≥44px cells, 2px gap = 274px wide); toggle, Row −/+ and readout share stacked rows.
  - **350px:** grid ~14px cells; headers 7px mono still present; row strip 2 rows of 6 ≥44px; Row − and Row + ≥44px tall, toggle full width; readout wraps to two lines; taped notes become two wrapped pencil lines.
  - **280px:** grid 10px cells + 2px gaps (12 × 10 + 11 × 2 = 142px) with row/column headers still visible; the row strip wraps into 3 rows of 4 cell buttons (4 × 44 + 3 × 6 = 194px) each ≥44 × 44px; toggle, Row −, Row +, readout and notes stack full width; nothing clipped and no horizontal page scroll.
  - **Motion (no-preference):** moving the sash slides it vertically to the new row (200ms ease-out) and resizes the clear slot (160ms); the row strip swaps panes with a 120ms fade; readout digits crossfade 120ms. No looping motion.
  - **Reduced-motion static pose:** initial state is complete and static — layer 0 (local 8), row 10, sash's clear slot over columns 3–10, row strip showing row 10 with columns 3–10 clear and 0–2, 11 frosted and labelled `masked`, readout `layer 0 · local window 8 · row 10 · columns 3–10 · 8 visible of 12`, total `all 12 rows: 68 clear`. All controls (drag, track tap, Row −/+, toggle, cell buttons) work instantly with no slide or fade; every value is visible text.

- **Interaction:**
  - **Initial state:** `layer = 0`, `row = 10`, `solved = false`. Scene live region: `Layer 0 (local window 8). Row 10: columns 3 through 10, 8 visible of 12. 68 clear cells in all.`
  - **Controls:**
    1. **Layer Toggle** (shared `Toggle`): toggles `layer` between 0 and 1.
    2. **Sash slider / track**: row 0–11 via drag, track tap, or keyboard as above.
    3. **Row − / Row +** buttons: decrement/increment `row` by 1 (disabled at 0 / 11 with `disabled`).
    4. **Twelve row-strip cell buttons** for the active row: run the check (below).
  - **Pure helpers (verified against `windows.py`):** `visibleCols(row, layer, W = 8) = { L: layer === 0 ? Math.max(0, row - (W - 1)) : 0, R: row, count: row - L + 1 }`; `TOTAL = [68, 78]`; `isVisible(row, j, layer) = j <= row && (layer === 1 || row - j < W)`. Spot checks: row 0 both layers → column 0, 1 visible; row 7 layer 0 → columns 0–7, 8 visible; row 8 layer 0 → columns 1–8, 8 visible; row 10 layer 0 → columns 3–10, 8 visible; row 10 layer 1 → columns 0–10, 11 visible.
  - **Exact `aria-live="polite"` announcements (scene status node, separate from the check node):** one template, sent on load, on any row change (sash, track, Row −/+) and on layer toggle: `Layer {layer} ({local window 8 | global}). Row {row}: {columns L through R | column L}, {count} visible of 12. {68 | 78} clear cells in all.`
    - Load / row 10 layer 0: `Layer 0 (local window 8). Row 10: columns 3 through 10, 8 visible of 12. 68 clear cells in all.`
    - Row 10 layer 1: `Layer 1 (global). Row 10: columns 0 through 10, 11 visible of 12. 78 clear cells in all.`
    - Row 0 layer 0: `Layer 0 (local window 8). Row 0: column 0, 1 visible of 12. 68 clear cells in all.`
    - Row 7 layer 0: `Layer 0 (local window 8). Row 7: columns 0 through 7, 8 visible of 12. 68 clear cells in all.`
    - Row 8 layer 0: `Layer 0 (local window 8). Row 8: columns 1 through 8, 8 visible of 12. 68 clear cells in all.`
  - **Keyboard / tap:** DOM order is Toggle → `Row −` → sash slider → `Row +` → 12 cell buttons in column order. Row −/+, cell buttons and Toggle are native buttons/switch; the sash handle is a focusable `role="slider"` with arrow/Home/End/Page keys and a pointer drag with track-tap fallback; focus stays where pressed; visible focus ring; targets ≥44px (row strip cells 44 × 44px, sash handle ≥44px wide and tall, Row −/+ ≥44px tall). No drag-only affordance. Cell presses only announce through the check node, so nothing is double-announced.

- **Copy:**
  - *Intro (body font, shell):* Layer 0 looks only 8 tokens back; layer 1 sees the whole prompt. The attention width differs from the row width.
  - *Hand line above the window (hand face):* `Slide the sash, count the clear seats.`
  - *Body paragraph 1:* Rows are queries; columns are keys. Gemma 2 alternates windows: layer 0 sees the current seat plus at most 7 before it; layer 1 sees the whole prompt.
  - *Body paragraph 2:* The sash's clear slot shows what one row can see. In layer 0, row 10 starts at column 3: seats 0, 1 and 2 sit outside the 8-seat window. Layer 1 leaves columns 0 through 10 clear.
  - *Bridge at end of chapter (to 3.2):* Next: the cap that squeezes each score before this mask.
  - *Render notes:* `layer 0`, `layer 1` in mono/Py; `masked` shows as text on frosted panes; the taped margin note `2B width 2,048, not 2,304` is a diagram label (hand face, 6 words), not body prose.
  - *Diagram labels (excluded from prose word count):* headers `0`–`11` rows and columns · `row 10` · `slide the sash` · `window 8 = current + 7 before` · toggle `Layer 0 · local 8` / `Layer 1 · global` · `Row −` · `Row +` · readout strings above (`layer 0 · local window 8 · row 10 · columns 3–10 · 8 visible of 12`; `all 12 rows: 68 clear` / `78 clear`; `row {row}: {L}–{row}`) · `masked` · `2B width 2,048, not 2,304` · `real Gemma 2: local window 4,096` · column numbers `0`–`11` on strip cells · `W = 8`.
  - *Prose word count:* 103 words (intro 21 + hand line 7 + body paragraphs 28 + 37 + bridge 10). Labels, readouts, diagram text, feedback strings and code excluded.

- **Check yourself:**
  - **Format:** Tap-the-earliest-cell on the row strip beneath the grid — twelve pane buttons of row 10, no quiz card/frame. 608px: one row of 12 cells (44 × 44px, 2px gaps); ≤480px: 2 rows of 6; ≤280px: 3 rows of 4; always ≥44 × 44px.
  - **Placement:** The row strip sits directly under the 12 × 12 grid and readout; the prompt is a pencil-ruled line directly above the strip.
  - **Prompt (body font, exact):** `In layer 0 (window 8), row 10 is highlighted; tap the earliest key cell row 10 can see.`
  - **Options:** the 12 row-strip cell buttons for the active row; with the initial state (layer 0, row 10) they are `cell (10, 0)` through `cell (10, 11)`, each `aria-label="Cell (10, {j}), column {j}, {visible|masked} in layer 0"`.
  - **Correct answer:** tap cell `(10, 3)` while layer 0 and row 10 are active. That pane gets a mint hand-drawn ring and tick; body-font reveal: "Cell (10, 3). Row 10 keeps its own seat and the 7 seats before it: columns 10, 9, 8, 7, 6, 5, 4, 3. Column 3 is the earliest it can see in layer 0; in layer 1 it would reach column 0."
  - **Miss nudges (exact, body-font pencil notes; every miss category; no red X, never "Wrong"):**
    - Tap any cell while the sash is on another row (`row ≠ 10`): "That is row {row}. Slide the sash back to row 10 for this question."
    - Tap cell `(10, 11)` in any layer: "Column 11 is later than row 10, so it is masked: row 10 only looks back from its own seat."
    - Tap cell `(10, 0)` in layer 1: "In layer 1, row 10 reaches column 0. The question asks about layer 0, where the 8-seat window starts at column 3."
    - Tap cell `(10, j)` with j in 1–10 in layer 1: "Layer 1 is global: row 10 sees all the way back to column 0. Flip to layer 0 and the 8-seat window trims it."
    - Tap cell `(10, j)` with j in 0, 1, 2 in layer 0: "Column {j} is under frosted glass in layer 0: the 8-seat window has trimmed it. Look inside the clear slot."
    - Tap cell `(10, j)` with j in 4–10 in layer 0: "Row 10 sees column {j}, but the clear slot reaches further back. Find the earliest visible column."
  - **Retries, keyboard, targets, live region:** all twelve cells stay enabled at all times. Each cell press announces either its nudge or the reveal through the check's own `aria-live="polite"` node (separate from the scene status node; row/layer changes announce only in the scene node, cell presses only in the check node). A missed cell returns with a tiny 2px slide-back (no slide under reduced motion) paired with its pencil nudge text; the row stays open for retry. After cell `(10, 3)` is found in layer 0, the mint ring/tick and reveal persist; tapping any other cell afterwards re-announces the solved reveal without clearing it. Keyboard: Tab through the strip cells in column order 0–11; Enter/Space activates; focus stays on the pressed cell; visible focus ring; targets ≥44 × 44px at all widths.

- **Python snippet:** S3.1 `windows.py` (11 lines, NumPy only; run with `/opt/homebrew/opt/python@3.13/bin/python3.13`, NumPy 2.3.1 — output identical to the BRIEF 2.5.4 pack).
  ```python
  import numpy as np

  T, W = 12, 8
  i = np.arange(T)[:, None]                  # query row
  j = np.arange(T)[None, :]                  # key column
  local = (j <= i) & (i - j < W)             # layer 0: at most W seats back
  far = (j <= i)                             # layer 1: every earlier seat
  print("row 10 local ", np.flatnonzero(local[10]).tolist())
  print("row 10 global", np.flatnonzero(far[10]).tolist())
  print("local row counts", local.sum(1).tolist())
  print("sizes", int(local.sum()), int(far.sum()))
  ```
  - **Exact output:**
    ```text
    row 10 local  [3, 4, 5, 6, 7, 8, 9, 10]
    row 10 global [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    local row counts [1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8]
    sizes 68 78
    ```
  - **Labels to point at in the code:** `local = (j <= i) & (i - j < W)` — "the current seat plus at most seven behind: layer 0 row 10 starts at column 3"; `far = (j <= i)` — "layer 1 keeps every earlier seat, so row 10 starts at column 0." `CodeBlock` props: `label="windows.py"`, `output={`row 10 local  [3, 4, 5, 6, 7, 8, 9, 10]\nrow 10 global [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\nlocal row counts [1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8]\nsizes 68 78`}`.

- **Numbers:** Grid `T = 12`, `W = 8` (BRIEF 3.1 anchor; `windows.py`). Layer 0 row counts `[1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8]`, total `68` clear cells; layer 1 total `78`; row 10 local columns `[3, 4, 5, 6, 7, 8, 9, 10]` (8 visible), global `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` (11 visible) (`windows.py`; BRIEF 3.1 anchor). Check cell `(10, 3)`. Local mask rule `j <= i` and `i - j < W` (BRIEF attention order). Real Gemma 2: sliding window `4,096`, layer 0 local, layer 1 global, alternating (BRIEF quirks; canon table). 2B attention width `2,048` vs hidden `2,304` (`GEMMA2_2B`, BRIEF quirks) for the margin note. Tiny model has 2 layers, layer 0 local window 8, layer 1 global (BRIEF canon).

- **Hand-drawn details:** (1) Highlighter-yellow stripe behind the row header `10` plus a taped hand tag `row 10` and a marker-red pencil arrow curling to the sash slot; (2) pencil diagonal hatching on frosted cells plus the printed word `masked` (never frosted/colour alone); (3) marker-red pencil bracket around the frosted columns 0–2 of row 10 lettered `trimmed by window 8`; (4) a mint hand-drawn ring + tick around cell `(10, 3)` in the strip once solved, with a pencilled bracket under the clear span lettered `8 of 12`.

- **Avoid:** No folding screen (GPT-2 3.1), slatted louvre/blinds (Llama 3 3.1), woven pattern grid (BERT 3.1), rain gauges (Mixtral 3.1), no static two-sash cache window wall with panes (6.1), no room divider or curtain. Do not say Tiny's window is 4,096 (Tiny `W = 8`; real Gemma 2's sliding window is 4,096) and do not say row 10 starts at 0 in layer 0. Do not hide headers or values at 280px; no page-level horizontal scroll; no box-inside-box; no red X/"Wrong"; no emoji or tick/cross glyphs; never colour alone; do not mark masked cells as errors.

- **Implementation hints:** Builder file `src/gemma/chapters/lesson3/Ch3_1Windows.tsx` (+ `lesson3/parts.tsx`, `lesson3/lesson.css`). Imports: `import { TINY } from "../../data";`, `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { Toggle } from "../../../components/Toggle";`, `import { MarginNote, Py } from "../../../gpt2/kit/ui";`, `import { roughLine, roughRect, roughArrow } from "../../../lib/rough";`. State: `layer: 0 | 1`, `row: number` (initial 10), check `solved: boolean`, `lastFeedback: string`. Helpers in `parts.tsx`: `visibleCols(row, layer, W = TINY.slidingWindow)`, `isVisible(row, j, layer)`, `TOTALS = [68, 78]`, `announce(row, layer)`, `checkPress(row, layer, j)` returning `{ kind: "solved" | "nudge", text }`. Render grid as CSS grid (`grid-template-columns: auto repeat(12, var(--gm3-11-cell))`) or SVG; sash overlay implemented as a full-height brass-framed pane with a clear slot positioned via grid row/absolute top+height and clipped with `clip-path`/SVG mask; the frosted pane uses `pointer-events: none` so cell strip buttons stay tappable. Render scratch art as seeded SVG (seeds `gm3-11-frame`, `gm3-11-grid`, `gm3-11-sash`, `gm3-11-track`) with real HTML `<button>`s for the strip cells and Row −/+, plus the focusable slider handle (never SVG-only hit areas). Track: an element with `onPointerDown`/`onPointerMove`/`onPointerUp` (capture pointer, clear on up/cancel) computing row from relative y; also `onClick` for taps; the sash handle has `role="slider"` and `onKeyDown` for arrows/Home/End/PageUp/PageDown. Root `container-type: inline-size`; container queries at 480, 350, 280; prefix `.gm3-` / `gm3-11-`; keyframes inside `@media (prefers-reduced-motion: no-preference)` only. Two separate `aria-live="polite"` nodes (scene, check). `CodeBlock` with exact snippet and 4-line output. No `tinyRun.json` import.

---

## 3.2 — Softcap · "Squeeze the scores, not the odds."

- **Intro (one line, shown under the title):** Gemma 2 squashes every attention score with 50·tanh(x/50) before masking and softmax.

- **Why this, now:** Dot products can grow large; Gemma 2 bounds attention scores with `50·tanh(x/50)` after the query scale and before the mask and softmax. A two-roller brass press with a raw-score slider, a scale selector and a four-stop knob makes the saturation visible and separates the attention cap 50 from the final logit cap 30. It also fixes the 27B scale nuance (`query_pre_attn_scalar` 144, not head_dim 128).

- **Main visual:** A brass rolling press on open paper — no outer bordered panel, no box-inside-box; the press sits on a single pencilled bench line.
  - **608px:** Left: a **raw-score slider** (kit `Slider`): `id="gm3-12-raw"`, label `Raw score into the press`, `min={-150}`, `max={150}`, `step={1}`, value default `100`, `minLabel="−150"`, `maxLabel="150"`, `valueText={"raw score " + raw}`. The slider's brass feed strip runs right into **two polished rollers** (two stacked brass cylinders with a narrow gap, drawn with seeded rough ellipses/rects). Above the rollers a round **dial gauge** has a pencilled arc 0 → 50 with tick marks at 0, 10, 20, 30, 40, 50 and a needle whose angle is `Math.min(out, 50) / 50` of the arc; beneath it a mono readout shows `{out.toFixed(2)}`. On the press's flank, a knurled **stop knob** with four detent buttons in a row beneath it: `Cap 10`, `Cap 30`, `Cap 50`, `Cap 100` (each native `<button>`, ≥56 × 44px, `aria-pressed={stop === c}`; a drawn brass pointer on the knob rotates to the active detent; a small engraved tag reads `stop knob`). The stop knob is the check control.
  - Right/below the rollers: the **catch tray**, a shallow brass tray with a live scored-glass tile showing the current capped value in large mono `{out.toFixed(2)}` and a sub-label `cap {stop} · raw {raw} · scale ×{scaleLabel}`. Pinned inside the tray with two strips of tape is the **test tile** `raw score 100 → 48.20` with a pencil note `which stop?` and a marker-red arrow pointing at the stop knob.
  - Under the slider: the **scale selector**, four pressed-paper chips (native buttons, `aria-pressed`, ≥44px tall): `×1 · score as fed` (default), `×0.25 · Tiny`, `×0.0625 · 2B & 9B`, `×0.0833 · 27B`. Selecting one sets `scale` (`1`, `0.25`, `0.0625`, or `1/12` for 27B) and the chip prints the scale label to 4 dp (`0.25`, `0.0625`, `0.0833`).
  - Under the rollers, between the press and the tray, a mono **formula strip**: `{raw} × {scaleLabel} = {z} → {stop}·tanh({z}/{stop}) = {out}` (e.g. `100 × 1 = 100 → 10·tanh(100/10) = 10.00` for the initial state). Round `z` to 2 dp; round the output to 2 dp.
  - Taped slips beneath the press (body font, small): `Tiny: 1/√16 = 0.25` · `2B, 9B: 1/√256 = 0.0625` · `27B: 1/√144 = 0.0833 (not 1/128: 0.0884)`. A separate taped slip at the far right: `Final logit cap is separate: 30·tanh(x/30); raw 45 → 27.15`.
  - Hand-face caption labels: `scale first` with a pen-blue arrow to the scale chips; `cap 50` stamped on the press body beside the stop knob; `before mask and softmax` pencilled under the rollers with an arrow to the catch tray.
  - **480px:** rollers and dial shrink; slider and formula strip full width; scale chips 2 × 2; four stop buttons in one row (4 × 56px + gaps fits); catch tray + test tile under the press; taped slips wrap.
  - **350px:** dial above rollers; stop buttons 2 × 2 (each ≥56 × 44px); scale chips 2 × 2; formula strip wraps onto two mono lines; tile and test tile stack; slips wrap to full-width lines.
  - **280px:** everything stacks: slider full width, scale chips 2 × 2 full width, rollers drawing compact, stop buttons 2 × 2 (≥56 × 44px), catch tray full width with both tiles readable in mono, formula strip wraps, slips wrap; no horizontal scroll and no hidden values.
  - **Motion (no-preference):** changing a stop rotates the knob pointer to its detent (120ms) and slides the new tile into the tray (180ms); the dial needle swings to the new value (200ms); the slider updates the needle continuously; readout digits crossfade 120ms. Nothing loops.
  - **Reduced-motion static pose:** initial state complete and still: slider 100, scale `×1`, stop `Cap 10`, dial needle at 10.00, live tile `10.00`, formula strip `100 × 1 = 100 → 10·tanh(100/10) = 10.00`, test tile `raw score 100 → 48.20` / `which stop?`, all taped slips visible. Controls change values instantly with no rotation, swing, slide or fade; every number present in text.

- **Interaction:**
  - **State:** `raw = 100`, `scaleKey ∈ "1" | "0.25" | "0.0625" | "0.0833"` (numeric `scale`: 1, 0.25, 0.0625, `1/12`), `stop ∈ 10 | 30 | 50 | 100` (initial 10), `solved = false`.
  - **Helpers (`parts.tsx`):** `pressOut(raw, scale, cap) = cap * Math.tanh((raw * scale) / cap)`; `z = raw * scale`; `pressedValueAt100(cap) = pressOut(100, 1, cap)` = `[10.00, 29.92, 48.20, 76.16]` for caps `[10, 30, 50, 100]`; scales map `{ "1": 1, "0.25": TINY.attnScale, "0.0625": GEMMA2_2B.attnScale, "0.0833": GEMMA2_27B.attnScale }` with labels `1`, `0.25`, `0.0625`, `0.0833`.
  - **Controls:**
    1. **Raw-score slider** (`Slider` native range −150…150, step 1): sets `raw`; the visible readout, dial, tile, formula update live. Scene live region on change (debounce to at most one announcement per 200ms while dragging): `Raw score {raw}. {raw} × {scaleLabel} = {z}; cap {stop} gives {out}.`
    2. **Scale chips** (4 buttons, `aria-pressed`): set `scaleKey`. Scene live region: `Scale ×{scaleLabel} ({name}). Raw {raw} becomes {z}; cap {stop} gives {out}.` where `name` is `score as fed`, `Tiny`, `2B and 9B`, `27B`.
    3. **Stop buttons `Cap 10`, `Cap 30`, `Cap 50`, `Cap 100`** (`aria-pressed={stop === cap}`): set `stop`, update the live tile/formula, and evaluate the check (feedback announced only in the check live region — see below).
  - **Exact `aria-live="polite"` announcements (scene status node, separate from check):** initial load `Raw score 100, scale ×1, stop 10: 100 × 1 = 100; 10·tanh(100/10) = 10.00.` Slider change `Raw score {raw}: {raw} × {scaleLabel} = {z}; cap {stop} gives {out}.` Scale change `Scale ×{scaleLabel} ({name}). Raw {raw} becomes {z}; cap {stop} gives {out}.`
  - **Keyboard / tap:** slider is a native range input (arrow keys, Home/End, PageUp/PageDown work; the thumb is large and focusable); scale chips and stop buttons are native buttons; DOM order is slider → scale chips → stop buttons (the check); the formula strip and test slip are non-interactive. Focus stays on the changed control; visible focus ring; all primary targets ≥44px. No drag-only control; no hidden values; nothing announced twice (stop-button feedback only in the check node).

- **Copy:**
  - *Intro (body font, shell):* Gemma 2 squashes every attention score with 50·tanh(x/50) before masking and softmax.
  - *Hand line above the press (hand face):* `Two rollers squeeze hard scores toward the middle.`
  - *Body paragraph 1:* Attention scores get big fast. Gemma 2 multiplies by the query scale first, then squeezes every score with 50·tanh(x/50).
  - *Body paragraph 2:* A raw score of 100 leaves the 50-cap as 48.20; 150 leaves as 49.75. The cap runs before the mask and softmax, so masked future cells never pass through tanh.
  - *Body paragraph 3:* 27B uses query_pre_attn_scalar 144, not head width 128, so its scale is 0.0833, not 0.0884. Separately, the final logit cap is 30·tanh(x/30).
  - *Bridge at end of chapter (to 3.3):* Next: the same attention, line by line in NumPy.
  - *Render notes:* `query_pre_attn_scalar`, `50·tanh(x/50)`, `30·tanh(x/30)`, `tanh` render in mono/Py (no backtick glyphs); `·` is the middle dot U+00B7. The taped slips are diagram text, excluded from prose count.
  - *Diagram labels (excluded from prose word count):* slider label and limits `−150` / `150` / `raw score {raw}` · scale chips `×1 · score as fed`, `×0.25 · Tiny`, `×0.0625 · 2B & 9B`, `×0.0833 · 27B` · stop buttons `Cap 10`, `Cap 30`, `Cap 50`, `Cap 100` · `stop knob` · `cap 50` · `scale first` · `before mask and softmax` · live tile text `cap {stop} · raw {raw} · scale ×{scaleLabel}` · test tile `raw score 100 → 48.20` / `which stop?` · formula strip string above · taped slips `Tiny: 1/√16 = 0.25` · `2B, 9B: 1/√256 = 0.0625` · `27B: 1/√144 = 0.0833 (not 1/128: 0.0884)` · `Final logit cap is separate: 30·tanh(x/30); raw 45 → 27.15`.
  - *Prose word count:* 100 words (intro 12 + hand line 8 + body paragraphs 19 + 30 + 22 + bridge 9). Labels, readouts, diagram text, feedback strings and code excluded.

- **Check yourself:**
  - **Format:** Turn-the-stop-knob check — four brass stop buttons `Cap 10`, `Cap 30`, `Cap 50`, `Cap 100` around the stop knob, with the pinned test tile `raw score 100 → 48.20` / `which stop?` in the catch tray; no quiz card/frame. 608px/480px: four buttons in one row under the knob; ≤350px: 2 × 2; ≤280px: 2 × 2 full width; each button ≥56 × 44px.
  - **Placement:** On the press flank and catch tray; the prompt is a pencil-ruled line running over the catch tray directly above the stop buttons.
  - **Prompt (body font, exact):** `A raw score of 100 leaves the press as 48.20. Turn the stop knob to the cap that did it.`
  - **Options:** `Cap 10`, `Cap 30`, `Cap 50`, `Cap 100` (native `<button>`, `aria-pressed`, always enabled). The emitted output for raw 100 at each cap is `10.00`, `29.92`, `48.20`, `76.16` (verified) — shown in the tray once chosen, not printed on the buttons beforehand.
  - **Correct answer:** `Cap 50`. Pressing `Cap 50` sets `stop = 50`; the check judges the pinned test tile (raw 100, scale ×1), shows `48.20`, and the check announces the reveal with a mint hand-drawn tick on the test tile: "Cap 50. 50·tanh(100/50) = 50·tanh(2) = 48.20. Gemma 2 caps attention scores at 50, after the query scale and before the mask and softmax."
  - **Miss nudges (exact, body-font pencil notes; every wrong stop; no red X, never "Wrong"):**
    - `Cap 10`: "Cap 10: 100 → 10.00. Cap 10 flattens hard: 10·tanh(100/10) = 10.00, far below 48.20."
    - `Cap 30`: "Cap 30: 100 → 29.92. 30·tanh(100/30) = 29.92 — that is the final logit cap at the exit head, not attention."
    - `Cap 100`: "Cap 100: 100 → 76.16. Cap 100 is too loose: 100·tanh(100/100) = 76.16, not 48.20."
  - **Retries, keyboard, targets, live region:** all four stop buttons stay enabled; each press announces its nudge or the reveal through the check's own `aria-live="polite"` node (separate from the scene status node; only stop presses use the check node, slider/scale use the scene node — nothing is announced twice). After `Cap 50` is pressed, the mint tick and reveal persist. Pressing another stop afterwards updates the live tray/formula and the check node announces `Solved: cap 50 gave 48.20. Cap {cap} on raw 100 gives {AT100[cap]}.` without clearing the solve. The question always refers to raw 100 fed directly (the test tile), independent of the current slider/scale. Keyboard: Tab reaches each stop button; Enter/Space presses; focus stays on the pressed button; visible focus ring; ≥44px targets.

- **Python snippet:** S3.2 `softcap.py` (7 lines, NumPy only; run with `/opt/homebrew/opt/python@3.13/bin/python3.13`, NumPy 2.3.1 — output identical to the BRIEF 2.5.4 pack).
  ```python
  import numpy as np

  cap = lambda x, c: c * np.tanh(x / c)
  for x in [10.0, 50.0, 100.0, 150.0]:
      print(f"score {x:5.1f} -> {cap(x, 50):6.2f}")
  print("final 45 ->", f"{cap(45.0, 30):.2f}")
  print("scales", [round(float(1 / np.sqrt(q)), 4) for q in [16, 256, 144]])
  ```
  - **Exact output:**
    ```text
    score  10.0 ->   9.87
    score  50.0 ->  38.08
    score 100.0 ->  48.20
    score 150.0 ->  49.75
    final 45 -> 27.15
    scales [0.25, 0.0625, 0.0833]
    ```
  - **Labels to point at in the code:** `cap = lambda x, c: c * np.tanh(x / c)` — "the attention softcap uses c = 50; a raw 100 comes out 48.20, squeezed under the 50 ceiling"; `1 / np.sqrt(q)` — "query scales: 0.25 for Tiny (16), 0.0625 for 2B/9B (256), 0.0833 for 27B (144); the final logit cap (30 at 45 → 27.15) is a different cap at the exit head." `CodeBlock` props: `label="softcap.py"`, `output={`score  10.0 ->   9.87\nscore  50.0 ->  38.08\nscore 100.0 ->  48.20\nscore 150.0 ->  49.75\nfinal 45 -> 27.15\nscales [0.25, 0.0625, 0.0833]`}`.

- **Numbers:** Attention softcap `c = 50`: raw 10 → 9.87, 50 → 38.08, 100 → 48.20, 150 → 49.75 (`softcap.py`; BRIEF 3.2 anchor). Cap comparison at raw 100: cap 10 → 10.00, cap 30 → 29.92, cap 50 → 48.20, cap 100 → 76.16 (verified; BRIEF 3.2 check anchors). Final logit cap `c = 30` at raw 45 → 27.15 (`softcap.py`). Query scales: 0.25 (`1/√16`, Tiny), 0.0625 (`1/√256`, 2B and 9B), 0.0833 (`1/√144 = 1/12`, 27B); `1/√128 = 0.0884` is NOT 27B's scale because 27B `head_dim = 128` but `query_pre_attn_scalar = 144` (BRIEF canon table + "Gemma 2 quirks"; `TINY`, `GEMMA2_2B`, `GEMMA2_27B` in `data.ts`). Order: multiply by scale → `50·tanh(s/50)` → mask `-inf` → softmax (BRIEF attention order; never cap `-inf`). Final cap is at the tied exit head (4.2), not in attention (BRIEF quirks). Scores are capped before masking and softmax (BRIEF quirks).

- **Hand-drawn details:** (1) Pencil dial arc with tick labels 0–50 and a red pencil tick at the live output, needle drawn as a thin pen-blue line; (2) pinned test tile `raw score 100 → 48.20` with two tape strips, pencil note `which stop?`, and a marker-red curved arrow to the stop knob; once `Cap 50` is chosen, a mint drawn stamp lands on the tile; (3) taped slip under the scale chips with marker-red underline under `27B: 1/√144 = 0.0833` and a pencilled `not 1/128`; (4) pencilled curly brace from the slider through the rollers to the live tile, labelled `scale → cap`.

- **Avoid:** No reading lamps (GPT-2 3.2), radio patch bay/jacks/patch cords (Llama 3 3.2), 12-lens tray (BERT 3.2), paint tins (Mixtral 3.2), no exit door and final-cap gauge (4.2), no spectroscope (6.0), no optical bench or prism rail. Do not run the mask before the cap; do not cap `-inf`; do not put the 30-cap inside attention; do not give 27B the scale 0.0884 or use head_dim 128 for its scale; do not hide slider values; do not say the cap happens after softmax; no box-in-box; no red X/"Wrong"; no emoji or tick/cross glyphs; never colour alone.

- **Implementation hints:** Builder file `src/gemma/chapters/lesson3/Ch3_2Softcap.tsx` (+ `lesson3/parts.tsx`, `lesson3/lesson.css`). Imports: `import { TINY, GEMMA2_2B, GEMMA2_27B, softcap } from "../../data";` (use `TINY.attnScale`, `GEMMA2_2B.attnScale`, `GEMMA2_27B.attnScale` for the 27B chip = 1/12, and `softcap(z, cap)` for output), `import { Slider } from "../../../components/Slider";`, `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { MarginNote, Py } from "../../../gpt2/kit/ui";`, `import { roughRect, roughEllipse, roughLine } from "../../../lib/rough";`. State: `raw` (100), `scaleKey` (`"1"`), `stop` (10), `solved` (false). Constants: `SCALES = [{key:"1", value:1, label:"1", name:"score as fed", chip:"×1 · score as fed"}, {key:"0.25", ..., chip:"×0.25 · Tiny"}, {key:"0.0625", ..., chip:"×0.0625 · 2B & 9B"}, {key:"0.0833", value: 1/12, label:"0.0833", name:"27B", chip:"×0.0833 · 27B"}]`, `CAPS = [10, 30, 50, 100]`, `AT100 = {10: "10.00", 30: "29.92", 50: "48.20", 100: "76.16"}`. Format all outputs with `.toFixed(2)`. `Slider` props exact above; use U+2212 `−150` for the min label. Pointer drag is not needed for the slider (native range). Render press art as seeded SVG (seeds `gm3-12-press`, `gm3-12-rollers`, `gm3-12-dial`, `gm3-12-knob`, `gm3-12-tray`) with real HTML `<button>` overlays for scale chips and stop buttons (never SVG-only hit areas). Root `container-type: inline-size`; container queries at 480, 350, 280; prefix `.gm3-` / `gm3-12-`; keyframes inside no-preference media query only; two separate polite live regions. `CodeBlock` with exact snippet and 6-line output. No `tinyRun.json` import.

---

## 3.3 — In NumPy · "Attention, window by window."

- **Intro (one line, shown under the title):** All of Gemma 2's attention in one function: project, reshape, rotate, cap, mask, mix.

- **Why this, now:** Every earlier piece now has a line to live on. Cranking a hand-cranked lathe through `attention.py` one station at a time makes the order of operations visible on a glass slide — project, reshape, rotate, share KV, scale by 0.25, cap at 50, mask, softmax, mix, `@ wo` — and ends at the exact verified print. The `<select>` check asks the learner to pick the softcap line, and the slide honestly shows that with T = 5 layer 0 and layer 1 apply the same mask while the formulas still differ.

- **Main visual:** A hand-cranked grinding lathe on open paper — no outer bordered panel, no box-inside-box.
  - **608px:** Left: the lathe **headstock** with a wooden-handled **hand crank** on a drawn flywheel (pen-blue crank arm, wooden handle) and a stitched **leather polishing wheel** disc behind it (radial leather grain, pencil stitching). From the headstock the bed runs right as two brass rails. On the right, sitting on the bed, the code slip (`CodeBlock`, `label="attention.py"`) shows all 30 numbered lines of the verified snippet with its output block beneath; the 11 station lines carry small pencil margin ticks via `highlightLines`, and the active line wears a highlighter-yellow stripe via `activeLine`. In walker mode lines are keyboard-focusable buttons (Enter/Space jumps to that line's station); clicking line `n` calls the mapping below.
  - Below the code, clamped in a **brass carriage** on the bed, the **long glass slide** (an etched glass strip with brass end-blocks and a knurled thumbscrew) displays the current station: a hand-face stage label at the left (`project q`, `project k`, `project v`, `rotate with RoPE`, `share KV heads`, `dot product × 0.25`, `softcap 50`, `mask`, `softmax`, `mix, merge, wo`, `print`), a mono shape chip at the right (`q (2, 4, 5, 16)` etc.), and one mono probe line beneath with first values for the chosen head/layer (exact table below). A small brass station ring beside the carriage reads `station {k} of 11`.
  - On the bed under the headstock: the controls row — doodled push-buttons `Back`, `Step`, `Reset` (native `<button>`s, ≥88 × 44px at 608px, gap ≥8px; `Back` disabled at station 0, `Step` disabled at station 10); the **head selector** as four brass disc buttons `0`, `1`, `2`, `3` with a hand tag `Head` (`aria-pressed`, ≥44 × 44px each, rule `head {h} → KV {h // 2}` pencilled under); the **layer selector** as two tag buttons `Layer 0 · local 8` and `Layer 1 · global` (`aria-pressed`, ≥44px tall, with the active layer's formula pencilled beside it: `(j <= i) & (i - j < 8)` or `(j <= i)`). Under the slide sits the **`<select>` check** (see Check yourself).
  - **Motion (no-preference):** on `Step`/`Back`/`Reset` the crank wheel turns one notch (30°, 180ms ease-out; Reset spins back 200ms), the glass slide and carriage slide to the next station notch (180ms) and the probe values crossfade 120ms; the brass station ring ticks. Nothing loops; no auto-advance.
  - **Reduced-motion static pose:** initial state (station 0 / line 12, head 0, layer 0) is complete and still: code slip with line 12 active, station ring `station 1 of 11`, slide showing `project q`, `q (2, 4, 5, 16)`, `q[0, 0, 0, :3] = [-0.696 -0.68 0.326]`, and the exact output block; no crank turn, slide or fade; every control works instantly. All facts are present as text without motion.
  - **480px:** headstock shrinks to a small crank doodle at the top-left of the code slip; code slip full width (only the code slip scrolls horizontally inside itself if needed); slide full width with values wrapping; controls wrap into rows: Back/Step/Reset, Head 0–3, Layer tags; select full width.
  - **350px:** code slip full width with internal horizontal scroll only; slide stacked (stage label, shape chip, probe line wrapping in mono); Back/Step/Reset in one row (each ≥88px wide, 44px tall); Head discs 4 across (`4 × 44 + gaps = 200px`); Layer buttons 2 across; select ≥44px tall full width.
  - **280px:** lathe headstock is a narrow pencil strip above the code slip; code slip scrolls internally only; slide shows three stacked lines; Back/Step/Reset share one row of three 44px-tall buttons; Head discs 2 × 2 (44 × 44px); Layer buttons stack full width ≥44px; `<select>` full width ≥44px; no page horizontal overflow.

- **Interaction:**
  - **State:** `station` 0–10 (initial 0), `head` 0–3 (initial 0), `layer` 0 | 1 (initial 0), `pick` (`""` initially), `solved` (false).
  - **Station table (11 stations; `STATIONS` in `parts.tsx`; `activeLine` and `highlightLines` values):**

    | # | activeLine | stage label (hand, ≤4 words) | shape shown | probe shown | slide caption (diagram text, excluded) |
    | --- | --- | --- | --- | --- | --- |
    | 0 | 12 | `project q` | `q (2, 4, 5, 16)` | `q[0, {h}, 0, :3]` | `x @ wq → reshape 4 heads → transpose` |
    | 1 | 13 | `project k` | `k (2, 2, 5, 16)` | `k[0, {kv}, 0, :3]` | `x @ wk → 2 KV heads, no bias` |
    | 2 | 14 | `project v` | `v (2, 2, 5, 16)` | `v[0, {kv}, 0, :3]` | `x @ wv → 2 KV heads, no bias` |
    | 3 | 15 | `rotate with RoPE` | `q, k` same shapes | `q seat 2: [before] → [after]` (and `k` for kv) | `RoPE turns seat 2; seat 0 has angle 0` |
    | 4 | 16 | `share KV heads` | `k_rep, v_rep (2, 4, 5, 16)` | `head {h} reads KV {kv}` · `k_rep[0, {h}, 0, :3] = [values]` · `matches k: True` | `repeat each KV head twice; 4 Q share 2 KV` |
    | 5 | 17 | `dot product × 0.25` | `s (2, 4, 5, 5)` | row 4 raw `dots` → `scaled` | `q @ kᵀ × 0.25 (query_pre_attn_scalar 16)` |
    | 6 | 18 | `softcap 50` | `s (2, 4, 5, 5)` | row 4 capped values | `s = 50·tanh(s/50), before the mask` |
    | 7 | 21 | `mask` | `s (2, 4, 5, 5)` | `row 4 allow: [1 1 1 1 1]` · `row 2 allow: [1 1 1 0 0]` · formula label | `layer 0: (j <= i) & (i - j < 8); layer 1: j <= i` |
    | 8 | 22 | `softmax` | `w (2, 4, 5, 5)` | row 4 weights · `sum 1.000` | `subtract row max, exponentiate, divide by sum` |
    | 9 | 24 | `mix, merge, wo` | `out (2, 5, 64)` | `out[0, 0, :3] = [-0.371 -0.837  0.252]` | `w @ v → merge (2, 5, 64) → @ wo` |
    | 10 | 30 | `print` | `out (2, 5, 64)` | `(2, 5, 64) [-0.371 -0.837  0.252] True` | `shape, first three values, all finite` |

    `highlightLines = [12, 13, 14, 15, 16, 17, 18, 21, 22, 24, 30]`. `CodeBlock` props: exact snippet text, `label="attention.py"`, `output="(2, 5, 64) [-0.371 -0.837  0.252] True"`, `activeLine={STATIONS[station].line}`, `highlightLines={HIGHLIGHT_LINES}`, `onLineClick={jumpToLine}`. Clicking a code line maps: lines `3–8` → station 3 (rope); lines `1–2, 9–11` → station 0; `12` → 0; `13` → 1; `14` → 2; `15` → 3; `16` → 4; `17` → 5; `18` → 6; `19–21` → 7; `22–23` → 8; `24` → 9; `25–30` → 10.
  - **Exact probe values (verified run of the same snippet with `/opt/homebrew/opt/python@3.13/bin/python3.13` + NumPy 2.3.1; `np.round(..., 3)` display, trailing zeros dropped):**
    - *Projections, seat 0, first 3 dims:* `q` per head — h0 `[-0.696 -0.68 0.326]`, h1 `[-0.813 -0.277 -0.126]`, h2 `[-0.336 0.045 0.589]`, h3 `[-0.891 0.228 0.329]`. `k` per KV (`kv = h // 2`) — KV0 `[-0.817 0.165 0.016]`, KV1 `[1.642 -0.412 -0.223]`. `v` per KV — KV0 `[0.592 1.807 1.492]`, KV1 `[0.076 0.775 -1.991]`.
    - *RoPE at seat 2 (before → after), first 3 dims:* `q` — h0 `[-1.062 0.115 0.271] → [0.338 -1.014 0.188]`; h1 `[0.226 -0.232 0.624] → [0.117 0.302 0.159]`; h2 `[-1.312 1.124 -0.485] → [-0.476 -1.661 -0.082]`; h3 `[2.022 -0.775 -0.929] → [-0.137 2.161 -1.055]`. `k` — KV0 `[-0.692 0.827 0.041] → [-0.464 -0.973 -0.226]`; KV1 `[-0.373 0.827 -0.726] → [-0.596 -0.683 -1.029]`. (Seat 0 has angle 0, so seat-0 values do not change.)
    - *Share KV, seat 0 after repeat:* h0, h1 read KV0 → `[-0.817 0.165 0.016]`, `matches k: True`; h2, h3 read KV1 → `[1.642 -0.412 -0.223]`, `matches k: True`.
    - *Row 4 scores (columns 0–4), first 3 dims are not involved — full 5 columns:* h0 raw `[-0.889 0.994 -1.054 -1.729 -6.584]`, scaled `[-0.222 0.248 -0.264 -0.432 -1.646]`, capped `[-0.222 0.248 -0.264 -0.432 -1.645]`, weights `[0.217 0.347 0.208 0.176 0.052]`; h1 raw `[2.793 -3.85 2.371 0.075 -0.747]`, scaled `[0.698 -0.962 0.593 0.019 -0.187]`, capped same, weights `[0.332 0.063 0.299 0.168 0.137]`; h2 raw `[3.051 1.346 -3.407 7.881 1.556]`, scaled `[0.763 0.337 -0.852 1.97 0.389]`, capped `[0.763 0.337 -0.852 1.969 0.389]`, weights `[0.17 0.111 0.034 0.568 0.117]`; h3 raw `[2.19 3.119 -0.6 0.809 -3.764]`, scaled `[0.548 0.78 -0.15 0.202 -0.941]`, capped same, weights `[0.271 0.342 0.135 0.192 0.061]`. Every weights row sums to `1.000` (unrounded; rounded components of h1 read 0.999 — label the row `sum 1.000`).
    - *Mask:* at T = 5, `allow` row 4 is `[1 1 1 1 1]` and row 2 is `[1 1 1 0 0]` in both layers; layer 0 and layer 1 produce identical numbers for T = 5 because every gap is under 8. The mask station shows the layer's formula and a small `mask preview at T = 12, row 10` from `windows.py`: layer 0 columns `3–10` (8 cells), layer 1 columns `0–10` (11 cells) — this is where the layer selector visibly changes the slide.
    - *Output:* `out[0, 0, :3] = [-0.371 -0.837  0.252]` (printed), `out` shape `(2, 5, 64)`, all finite `True`. Stations 9–10 do not depend on the head selector (all four heads are mixed by line 24); the slide notes `all 4 heads mixed` when a head disc is pressed at stations 9–10.
  - **Controls:**
    1. **Code lines** via `CodeBlock` walker mode: focusable buttons (Tab reaches them in line order; Enter/Space jumps to the mapped station).
    2. **`Back`** — `station = max(0, station - 1)`; disabled at 0.
    3. **`Step`** — `station = min(10, station + 1)`; disabled at 10.
    4. **`Reset`** — sets `station = 0`, `head = 0`, `layer = 0`; does not clear the check's solved state.
    5. **Head discs `0`–`3`** (`aria-pressed={head === h}`, `aria-label="Head {h}"`): set `head`.
    6. **Layer buttons `Layer 0 · local 8` / `Layer 1 · global`** (`aria-pressed={layer === L}`): set `layer`.
    7. **Check `<select>`** (below).
  - **Exact `aria-live="polite"` announcements (scene status node, separate from check):**
    - *Station change / load:* `Station {k + 1} of 11, line {line}: {stage label}. {shape}. {probe with values}.` Examples: station 0, head 0, layer 0 → `Station 1 of 11, line 12: project q. q (2, 4, 5, 16). q[0, 0, 0, :3] = [-0.696 -0.68 0.326].` Station 6 (index 6, softcap) head 0 → `Station 7 of 11, line 18: softcap 50. s (2, 4, 5, 5). s[0, 0, 4, :] = [-0.222 0.248 -0.264 -0.432 -1.645].` Station 10 → `Station 11 of 11, line 30: print. out (2, 5, 64). (2, 5, 64) [-0.371 -0.837 0.252] True.`
    - *Head change:* `Head {h} (reads KV {h // 2}): {current probe with values}.` At stations 9–10: `Head {h} selected. All four heads are already mixed in out.`
    - *Layer change:* `Layer {layer} ({local window 8 | global}): mask {formula}. T = 5 fits inside window 8, so both layers mask the same cells here; at T = 12 row 10 sees columns {3–10 | 0–10}.` (Station 7 may also show the T = 12 preview cells.)
  - **Keyboard / tap:** DOM order is code lines (via `CodeBlock`; keyboard buttons in walker mode) → `Back` → `Step` → `Reset` → `Head` discs 0–3 → layer buttons → `<select>` check. All controls are native buttons/select or CodeBlock's keyboard line buttons; Enter/Space activates buttons; arrow keys change the select; focus stays on the pressed control; visible focus ring; targets ≥44px (Back/Step/Reset ≥88 × 44px at 608, ≥44px tall at 280; head discs 44 × 44px; layer tags ≥44px tall; select ≥44px tall). No drag-only control; nothing is hidden; cell presses only in check node, station/head/layer changes only in scene node.

- **Copy:**
  - *Intro (body font, shell):* All of Gemma 2's attention in one function: project, reshape, rotate, cap, mask, mix.
  - *Hand line above the lathe (hand face):* `Crank the lathe, one station at a time.`
  - *Body paragraph 1:* Tiny Gemma's whole attention pass runs on a batch of two rows of five seats. Each station is one step in order.
  - *Body paragraph 2:* Watch the order: scale by 0.25, then cap with 50·tanh, then mask, then softmax. With five seats both layers mask the same cells; the 8-seat window only bites past eight seats.
  - *Body paragraph 3:* The glass slide shows the chosen head and layer. All four heads mix at the end, and every output is finite.
  - *Bridge at end of chapter (to 4.0):* Next lesson: the GeGLU furnace between the sandwich norms.
  - *Render notes:* `softcap.py`-style formulas `50·tanh` and numbers render in mono/Py; `attention.py`, `0.25`, `T = 5` render as code spans without backticks; the `·` is U+00B7. Slide captions and control labels are diagram text (excluded from prose count).
  - *Diagram labels (excluded from prose word count):* all station labels and captions in the station table · shapes and probe strings · `station {k} of 11` · `Back` · `Step` · `Reset` · `Head` · `0`–`3` · `head {h} → KV {h // 2}` · `Layer 0 · local 8` · `Layer 1 · global` · `(j <= i) & (i - j < 8)` · `(j <= i)` · `mask preview at T = 12, row 10` · `T = 5: same mask in both layers` · `all 4 heads mixed` · select label and prompt strings below.
  - *Prose word count:* 105 words (intro 14 + hand line 8 + body paragraphs 22 + 31 + 21 + bridge 9). Labels, readouts, diagram text, feedback strings and code excluded.

- **Check yourself:**
  - **Format:** `<select>` menu check — a labelled native `<select>` docked at the foot of the glass slide, with one placeholder and four line choices; the slide's line 18 blank shows a dotted gap until the right line is chosen. No quiz card/frame, no bug toggles. 608px/480px: select inline under the slide; ≤350px: full width; height ≥44px at all widths.
  - **Placement:** Directly under the glass slide and above body paragraph 1 (at ≤280px it follows the slide, before the body copy).
  - **Prompt (body font, exact):** `Pick the missing line from the menu: which line caps the scaled scores before the mask?`
  - **Menu label (`<label for="gm3-13-line">`, body/hand):** `Line 18: missing line`
  - **Options (exact strings, in this order; placeholder `Choose a line…` has value `""`):**
    1. `s = 50 * np.tanh(s / 50)`
    2. `s = s / 0.25`
    3. `s = s / 50`
    4. `s = 30 * np.tanh(s / 30)`
  - **Correct answer:** option 1, `s = 50 * np.tanh(s / 50)`. The dotted blank on the slide is filled with the line in mono, a mint hand-drawn tick lands beside the slide's brass carriage, and the check announces the reveal in body font: "That is line 18: s = 50 * np.tanh(s / 50). It runs after the 0.25 scale (line 17) and before the mask (line 21) and softmax (lines 22–23). Capped at 50, a score of 100 becomes 48.20."
  - **Miss nudges (exact, body-font pencil notes; every wrong option; no red X, never "Wrong"):**
    - `s = s / 0.25`: "Dividing by 0.25 scales up by 4; that stretches scores. Scaling by 0.25 was line 17's multiply."
    - `s = s / 50`: "Dividing by 50 only shrinks linearly; tanh is what bends a score of 100 to 48.20."
    - `s = 30 * np.tanh(s / 30)`: "Cap 30 is the final logit cap at the exit head. Attention scores use cap 50."
  - **Retries, keyboard, targets, live region:** all options stay enabled; choosing any option (placeholder returns with no message) announces its nudge or the reveal through the check's own `aria-live="polite"` node (separate from the scene status node; station/head/layer changes use only the scene node). A miss returns the select to its placeholder while showing the pencil nudge beside the slide (no shake or red mark); the blank stays open for retry. After the correct line is chosen, the filled blank, mint tick and reveal persist; selecting another option afterwards re-announces the solved reveal without clearing it. Keyboard: Tab reaches the code lines and controls then the native `<select>`; arrows change options, Enter confirms; visible focus ring; the select is ≥44px tall and full width at narrow widths.

- **Python snippet:** S3.3 `attention.py` (30 lines including blanks, NumPy only; run with `/opt/homebrew/opt/python@3.13/bin/python3.13`, NumPy 2.3.1 — output identical to the BRIEF 2.5.4 pack).
  ```python
  import numpy as np

  def rope(x, theta=10000):
      T, D = x.shape[-2], x.shape[-1]
      ang = np.arange(T)[:, None] * theta ** (-2 * np.arange(D // 2) / D)
      c, s = np.cos(ang), np.sin(ang)
      a, b = x[..., 0::2], x[..., 1::2]            # even / odd dims
      return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)

  def attend(x, wq, wk, wv, wo, layer=0):
      B, T, C = x.shape
      q = (x @ wq).reshape(B, T, 4, 16).transpose(0, 2, 1, 3)
      k = (x @ wk).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
      v = (x @ wv).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
      q, k = rope(q), rope(k)
      k, v = np.repeat(k, 2, axis=1), np.repeat(v, 2, axis=1)   # 4 Q share 2 KV
      s = q @ k.swapaxes(-1, -2) * 0.25              # query_pre_attn_scalar 16
      s = 50 * np.tanh(s / 50)                       # attention logit softcap
      i, j = np.arange(T)[:, None], np.arange(T)[None, :]
      allow = (j <= i) if layer else ((j <= i) & (i - j < 8))
      s = np.where(allow, s, -np.inf)                # layer 0 local, layer 1 global
      w = np.exp(s - s.max(-1, keepdims=True))
      w = w / w.sum(-1, keepdims=True)
      return (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C) @ wo

  rng = np.random.default_rng(0)
  x = rng.normal(size=(2, 5, 64))
  wq, wk, wv, wo = [rng.normal(scale=0.1, size=s) for s in [(64, 64), (64, 32), (64, 32), (64, 64)]]
  out = attend(x, wq, wk, wv, wo, 0)
  print(out.shape, np.round(out[0, 0, :3], 3), bool(np.isfinite(out).all()))
  ```
  - **Exact output:**
    ```text
    (2, 5, 64) [-0.371 -0.837  0.252] True
    ```
  - **Labels to point at in the code:** `s = 50 * np.tanh(s / 50)` — "line 18: the softcap at 50, after the 0.25 scale on line 17 and before the mask and softmax"; `allow = (j <= i) if layer else ((j <= i) & (i - j < 8))` — "line 20: layer 0 local window 8, layer 1 global causal". `CodeBlock` props: exact snippet above, `label="attention.py"`, `output="(2, 5, 64) [-0.371 -0.837  0.252] True"`, `activeLine={STATIONS[station].line}`, `highlightLines={[12, 13, 14, 15, 16, 17, 18, 21, 22, 24, 30]}`, `onLineClick={jumpToLine}` (walker mode: lines are keyboard buttons).

- **Numbers:** All output and probe numbers come from running the exact `attention.py` snippet with `/opt/homebrew/opt/python@3.13/bin/python3.13` + NumPy 2.3.1 (matches the BRIEF 2.5.4 pack): B = 2, T = 5, C = 64, H = 4, KV = 2, D = 16, group 2, query scale 0.25 (`query_pre_attn_scalar` 16), attention softcap 50, sliding window 8, θ = 10,000; shapes `q (2, 4, 5, 16)`, `k, v (2, 2, 5, 16)`, `k_rep, v_rep (2, 4, 5, 16)`, `s, w (2, 4, 5, 5)`, merged `(2, 5, 64)`, `out (2, 5, 64)` (BRIEF shapes; `attention.py`); printed output `(2, 5, 64) [-0.371 -0.837  0.252] True` (BRIEF 3.3 anchor + run). Probe values in the station table above are from the verified run (seed 0; `np.round(..., 3)`). Mask preview at T = 12, row 10: layer 0 columns `3–10`, layer 1 columns `0–10` (`windows.py`; BRIEF 3.1 anchor). Mask/softmax order: scale 0.25 → cap 50 → mask `-inf` → softmax (`attention.py`; BRIEF attention order). T = 5 layers agree because `i - j ≤ 4 < 8` (derived from mask rule, verified). `attention.py` is 30 lines with blanks; all four snippets are NumPy only. Lesson 3 does not read `tinyRun.json`.

- **Hand-drawn details:** (1) Pen-blue crank arm with a wooden handle and a curved pencil `step` arrow around the flywheel; (2) pencil underline under line 18 in `attention.py` with the hand note `cap before mask`; (3) a small pencil note under the mask station: `T = 5 fits the 8-seat window`; (4) brass carriage with knurled thumbscrew, a hand tag `station {k} of 11` and, once the right `<select>` option is chosen, a mint hand-drawn tick on the slide's blank line.

- **Avoid:** No execution microscope (Llama 3 3.3), no annotated code walker with bug toggles, typewriter or play button (GPT-2 3.3); no quiz card or boxed panel; not 2.1's compact trim-dial glass lathe, not 4.3's long black optical bench with eight carriers, not 2.2's prism rail. Never say the cap comes after the mask or softmax; never claim layer 0 and layer 1 differ numerically at T = 5 (they agree; the formulas and the T = 12 preview differ); no emoji, no tick/cross glyphs; no red X/"Wrong"; no auto-advance or looping motion; do not import or read `tinyRun.json`; never let values be colour-only (text on every slide).

- **Implementation hints:** Builder file `src/gemma/chapters/lesson3/Ch3_3InNumpy.tsx` (+ `lesson3/parts.tsx`, `lesson3/lesson.css`). Imports: `import { CodeBlock } from "../../../gpt2/kit/CodeBlock";`, `import { TINY } from "../../data";`, `import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";`, `import { usePrefersReducedMotion } from "../../../home/useReducedMotion";` (use it to gate any JS-driven crossfade/transition class or timer; CSS keyframes also stay inside `@media (prefers-reduced-motion: no-preference)`), `import { roughLine, roughEllipse, roughRect } from "../../../lib/rough";`. Do NOT import `tinyRun.json` (Lesson 3 never reads it). State: `station` (0), `head` (0), `layer` (0), `pick` (`""`), `solved` (false). Export `ATTENTION_CODE` (the exact 30-line string), `STATIONS`, `HIGHLIGHT_LINES`, `LINE_TO_STATION` (mapping above), and pure helpers in `parts.tsx`: `stationAnnouncement(station, head, layer)`, `headAnnouncement(head, station)`, `layerAnnouncement(layer)`, `selectFeedback(pick)` returning `{ kind: "solved" | "nudge", text }`, `probeFor(station, head)` (probe tables above; layer only affects the mask label/preview and the announcement). Use `TINY.slidingWindow` (8) for the window and `TINY.attnScale` (0.25) for the query scale in captions and announcements so `TINY` is used. Render lathe art as seeded SVG (seeds `gm3-13-headstock`, `gm3-13-wheel`, `gm3-13-crank`, `gm3-13-slide`, `gm3-13-carriage`) with real HTML controls overlaid; never SVG-only hit areas. CodeBlock in walker mode with all three props (`activeLine`, `highlightLines`, `onLineClick`); verify the shared CodeBlock renders lines as keyboard buttons (Tab/Enter/Space) when `onLineClick` is passed. `<select id="gm3-13-line">` with `<label htmlFor="gm3-13-line">`; controlled or uncontrolled with `onChange`; placeholder option `value=""`; `aria-describedby` optional. CSS root `container-type: inline-size`; container queries at 480, 350, 280; every class/keyframe/custom property prefixed `.gm3-` / `gm3-13-`; only the code slip scrolls horizontally. Two separate `aria-live="polite"` nodes (scene, check). `CodeBlock` output exact single line. No `any`, no `console.log`, no placeholder copy.

---

## Lesson 3 verification notes (for the lead, excluded from UI copy)

- All four snippets were run in the repo root with `/opt/homebrew/opt/python@3.13/bin/python3.13` (Python 3.13.13, NumPy 2.3.1) and their outputs match the BRIEF 2.5.4 tested pack character-for-character: `qkv.py` → 3 output lines (`... 12288`, `[0, 0, 1, 1]`); `windows.py` → 4 output lines (`sizes 68 78`); `softcap.py` → 6 output lines (`48.20`, `27.15`, `[0.25, 0.0625, 0.0833]`); `attention.py` → `(2, 5, 64) [-0.371 -0.837  0.252] True`.
- Extra verified arithmetic (run with the same interpreter): cap at raw 100 → cap 10 `10.00`, cap 30 `29.92`, cap 50 `48.20`, cap 100 `76.16`; 45 at cap 30 → `27.15`; `1/√128 = 0.0884` vs `1/√144 = 0.0833`; ring products `64×64=4,096`, `64×32=2,048`, `2304×2048=4,718,592`, `2304×1024=2,359,296`, 2B attention total `14,155,776`; slides probe values in the 3.3 table.
- Metadata copied verbatim from BRIEF: lesson tab `Through glass` (13 chars); lesson title `Attention through glass`; chapter tabs `Q · K · V` (9 chars), `Windows`, `Softcap`, `In NumPy`; intros 112 / 112 / 85 / 85 chars; prose word counts 108 / 103 / 100 / 105 (all ≤ 110).
- Check formats are unique across the course: 3.0 multi-select + Confirm, 3.1 tap-the-cell on the row strip, 3.2 stop knob, 3.3 `<select>` menu. No check says "Wrong" or uses a red X; every miss has an exact gentle nudge; every option stays enabled for retry.
