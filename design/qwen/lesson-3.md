# Lesson 3 — Light through biased glass  (tab: "Wick & mirror")

**Promise:** Three projections carry their own learned biases, grouped attention shares two KV heads, and a scale of 1/4 writes Tiny Qwen's attention out in NumPy.

**The four beats:** A multiplying gate under the stall eave (hook) → one learned brass bias on each of Q, K and V and nowhere else (mechanism) → counting 7B's 4,608 bias numbers per layer across 28 layers (nuance) → stepping the whole Tiny Qwen `block()` function line by line with a lantern cursor (build/use it).

---

## 3.0 — SwiGLU · "A gate that multiplies."

**Intro (one line, shown under the title):** Qwen 2.5's feed-forward block gates an up path with a SiLU gate, then projects down — hidden width 18,944 on 7B.
**Snippet:** S3.0 — SwiGLU feed-forward (`3.0_swiglu.py`)

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

T, d, h = 5, 64, 176
rng = np.random.default_rng(0)
Wg, Wu, Wd = (rng.normal(scale=0.1, size=s) for s in ((d, h), (d, h), (h, d)))
x = rng.normal(size=(T, d))                        # 5 tokens, 64 numbers
gate = silu(x @ Wg)                                # (5, 176)
up = x @ Wu                                        # (5, 176)
y = (gate * up) @ Wd                               # (5, 64)
print(gate.shape, y.shape, "params:", Wg.size + Wu.size + Wd.size)
print("first row[:3]:", np.round(y[0, :3], 3).tolist())
```

**Snippet output (exact):**

```text
(5, 176) (5, 64) params: 33792
first row[:3]: [-0.289, 0.452, 0.277]
```

**Prose (≤ 110 words):** Intro (verbatim): "Qwen 2.5's feed-forward block gates an up path with a SiLU gate, then projects down — hidden width 18,944 on 7B."

Hand line (hand face, above the garlands): "Two garlands, one product, 64 output bulbs."

Body, paragraph 1 (under the garlands): "Tiny Qwen sends 5 token rows into twin garlands. Gate passes through a SiLU dimmer; up stays linear. The pair multiplies, then Wd gathers all 176 products into 64 outputs."

Body, paragraph 2 (under the dimmer wheel): "SiLU keeps small negatives: silu(−1) ≈ −0.269, so at up = 1.5 the product is −0.403. Three matrices, 33,792 weights, no biases."

Bridge (end of chapter): "Next: brass weights on Q, K and V."

Check prompt: "Up is fixed at 1.5. Tap the product bulb that is negative at z = −1."

Visible labels (hand/mono, ≤ 10 words each, excluded from the count): `gate`, `up`, `unit 0`, `176 hidden units · 18,944 on 7B`, `SiLU dimmer`, `product = gate × up`, `up = 1.5 (fixed)`, `gate = silu(z)`, `64 output bulbs`, `y = (gate × up) @ Wd → (5, 64)`, `each bulb = one output slot`, `first row[:3] = [−0.289, 0.452, 0.277]`, `33,792 params = 3 × 64 × 176`, `Reset`, `which product bulb?`. Render code spans in `Py`/mono; never show backtick glyphs.

(**104 words** — intro 21 + hand line 7 + body 30 + 22 + bridge 8 + check prompt 16; labels, feedback strings and code excluded.)

**Primary interaction:** Stall eave with twin lantern garlands and a SiLU dimmer.
- **Default / reset state:** `z = −1.0` (slider at −1), `up = 1.5` fixed, check `picked = null`, `solved = false`. A secondary `Reset` doodle button beside the slider (≥ 36px, clears only the slider to −1.0; check state stays as is) returns the default pose. The probe slider is the only continuous control.
- **Controls:**
  1. **Probe slider** (shared `Slider`): `id="qw3-30-z"`, label `Probe hidden unit z`, `min={-4}`, `max={4}`, `step={0.1}`, `value={z}`, `minLabel="−4"`, `maxLabel="4"`, `valueText={"z " + zText}`. Dragging or arrows move one probed hidden unit's pre-activation `z`; `up` stays `1.5`. `Reset` returns `z` to −1.
  2. **Three product-bulb buttons** (native `<button>`, each ≥ 56 × 44px, hanging from a short brass rail beneath the output row): order `0.467`, `−0.403` (correct), `2.114`; `aria-label` `Product bulb 0.467`, `Product bulb minus 0.403`, `Product bulb 2.114`. These are the check options (see Check).
  3. **`Reset` button** (native `<button>`, ≥ 36px tall, secondary): sets `z` back to −1 and leaves the check state untouched.
- **Live values:** readout chips beside the dimmer wheel print `z = −1.0`, `silu(z) = −0.269`, `up = 1.5`, `gate × up = −0.403` (negative numbers use true minus `−`; z at 1 dp, silu and product at 3 dp). The gate bulb's glow is `min(1, |silu(z)| / 3.928)` (3.928 is `silu(4)`), with a dashed pencil ring and a printed minus sign when `silu(z) < 0`; the small brass SiLU dimmer wheel's pointer rotates with `z` across −4..4. The 64-bulb output row is 64 small paper bulbs (`Array.from({length: 64})`), non-interactive spans; their brightness tracks `min(1, |product| / 5.892)` and a hatched/dim treatment plus the printed value marks a negative product (never colour alone). A taped slip at the row's end reads `y = (gate × up) @ Wd → (5, 64)` and `first row[:3] = [−0.289, 0.452, 0.277]`.
- **Reduced-motion static pose:** everything is complete at `z = −1.0`: probe lantern pair highlighted on the garlands, dimmer pointer at `silu(−1) = −0.269`, gate bulb dim with dashed ring, product bulb showing `−0.403` with a minus sign, 64 output bulbs rendered at that strength, readouts and both taped slips visible, three check bulbs present. No animation is needed; slider and check changes swap instantly. Under `prefers-reduced-motion: no-preference`, only slider updates ease the wheel pointer (120ms) and a check hit settles the mint tick (160ms); nothing loops.

**Visual composition:** Open notebook paper, one drawn stall eave as the only structure — no outer panel, no box-inside-box.
- **608px:** A bamboo eave beam with a small lit lantern at each end spans the top of the scene. From it hang two parallel garlands of paper lanterns: upper `gate` garland and lower `up` garland. Each garland shows 8 lantern silhouettes with an ellipsis tag `+168 more · 176 hidden`; the `unit 0` pair at the left is enlarged and joined by a yellow highlighter bracket `one hidden unit of 176`. The gate line passes through a brass **SiLU dimmer wheel** (a small knurled wheel with a pointer on a pencil arc, labelled `SiLU dimmer`) before meeting the up line at one bright **product bulb** centred between the garlands; the bulb prints `gate × up` and its current value. Below, a low bamboo rail carries the 64 small output bulbs with the `y = (gate × up) @ Wd → (5, 64)` label and the taped snippet slip at right. At the bottom left, the probe slider sits in a pencil-ruled slot with `−4` and `4` ends, `Reset` beside it, and the readout chips (`z = −1.0`, `silu(z) = −0.269`, `up = 1.5`, `gate × up = −0.403`). The three check product bulbs hang on their own short brass rail between the output row and the body prose, with the hand prompt above them.
- **480px:** garlands shrink to 6 lanterns + `+170 more`; eave, dimmer, product bulb, readout chips wrap onto two lines; 64 bulbs stay one compact rail (each ~4px dot, 3px gaps, fits 480px); slider full width.
- **350px:** vertical reading order: eave, gate garland, dimmer wheel, up garland, product bulb, readout chips 2 × 2, slider full width, 64 bulbs as 8 rows of 8 small dots with `64 output bulbs` label, taped slip wrapped, check bulbs wrap as one row of three ≥56 × 44px buttons.
- **280px:** single column: gate garland strip, dimmer wheel with readout beside it, up garland strip, product bulb, slider full width, 64 bulbs as an 8 × 8 dot grid, slips wrapped; three check bulbs become full-width ≥44px-tall buttons stacked with 8px gaps; no horizontal overflow.
- **No box-inside-box:** the eave beam, garlands, wheel, bulb and output rail are drawn directly on paper; slips are taped paper; only the code slip is a container.

**Check:** Three product bulbs on a short brass rail (inline in the page flow; not a bordered quiz panel). The check is fixed to z = −1, up = 1.5 and does not depend on the slider position.
- **Prompt (body font, exact):** "Up is fixed at 1.5. Tap the product bulb that is negative at z = −1."
- **Options (in order):** `0.467` · **`−0.403` (correct)** · `2.114`.
- **Miss nudges (pencil note, body font; no red X, never the word "Wrong"):**
  - Tap `0.467`: "0.467 is the product at z = 0.5. At z = −1, silu(−1) ≈ −0.269; times 1.5 gives −0.403."
  - Tap `2.114`: "That bulb is positive. SiLU keeps a small negative at z = −1: silu(−1) ≈ −0.269, times 1.5 is −0.403."
- **Hit reveal (mint drawn tick/stamp on the bulb; body font):** "−0.403. silu(−1) ≈ −0.269, and −0.269 × 1.5 = −0.403. SiLU dims a negative but keeps it."
- **Keyboard / tap / retries:** native `<button>`s and a native range input; Tab order is Probe slider → `Reset` → `0.467` → `−0.403` → `2.114`, Enter/Space activates a bulb; all three bulbs stay enabled so retries are free; on a miss focus stays on the pressed bulb (never disabled), and a hit may move focus to the reveal. Hit targets ≥ 56 × 44px at 608/480px and ≥ 44px tall full-width at 350/280px. One `aria-live="polite"` region (shared scene/check status node): on load it reads `z = −1.0. SiLU gate −0.269. Up 1.5. Product −0.403.`; on slider change `z = {z}. SiLU gate {gate}. Product {product}.`; on check press the exact nudge or reveal above (nothing announced twice).

**Numbers:** `T = 5`, `d = 64`, `h = 176` (`TINY` in `data.ts`; S3.0); `gate`, `up` shapes `(5, 176)` and `y` `(5, 64)` (S3.0 output); `params: 33792` = `3 × 64 × 176` (`TINY.layerSwiGLU`; S3.0); first output row first three `[−0.289, 0.452, 0.277]` (S3.0 output); `silu(−1) ≈ −0.269` and `silu(−1) × 1.5 = −0.403` (BRIEF anchor 3.0; computed from S3.0 `silu`); `0.467` = `silu(0.5) × 1.5` ≈ 0.4668 (computed from S3.0 `silu`), `2.114` from the BRIEF 3.0 matrix options; display ranges `silu(4) ≈ 3.928` and `silu(4) × 1.5 ≈ 5.892` (computed from S3.0 `silu`); 7B hidden width `18,944` (BRIEF canon; intro); 7B SwiGLU `203,685,888` = `3 × 3,584 × 18,944` (BRIEF canon per-layer breakdown); no biases in the MLP (BRIEF canon).

**Hand-drawn details:** (1) Pencil arrow from the brass dimmer wheel to the hand note `SiLU dims; keeps negatives`; (2) marker-red minus sign inside a dashed pencil ring on the product bulb when the product is negative, paired with the printed numeric value; (3) taped snippet slip under the output row with `first row[:3] = [−0.289, 0.452, 0.277]` and a pencilled sum `3 × 64 × 176 = 33,792`; (4) highlighter-yellow bracket under the probed lantern pair lettered `one hidden unit of 176` and a mint drawn tick on the chosen check bulb.

**Avoid:** GPT-2 4.0 organ pipes and dimmer banks, Llama 3 4.0 mixing console/faders, Mixtral 4.0 expert bench, Gemma 4.0 twin bellows; no pipes, faders, bells or bellows. Do not reuse 1.1's tokenizer eave string of blank lanterns and brass grab-hook; these are two labelled garlands with a dimmer wheel and one product bulb. Do not imply SiLU clips negatives at zero (that is ReLU): silu(−1) ≈ −0.269. Do not add biases to `Wg`, `Wu` or `Wd` (the MLP has none). Do not call 176 the 7B hidden width (7B is 18,944). Do not treat a negative product as an error state. No box-inside-box, no emoji, no tick/cross glyphs, no red X, never the word "Wrong".

**Implementation hints:** File `src/qwen/chapters/lesson3/Ch3_0SwiGlu.tsx` (+ `parts.tsx`, `lesson.css`). Imports: `TINY, silu, fmt` from `../../data`; `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote, Py, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`qw3-30-eave`, `qw3-30-gate-garland`, `qw3-30-up-garland`, `qw3-30-dimmer`, `qw3-30-product`, `qw3-30-row`). State: `z` (number, default `-1`), `picked: string | null`, `solved: boolean`, `feedback: string`; derive `gate = silu(z)`, `product = gate * 1.5`. `Reset` sets `z` back to `-1`. Constants in `parts.tsx`: `UP = 1.5`, `CHECK_OPTIONS = [{ label: "0.467" }, { label: "−0.403", correct: true }, { label: "2.114" }]`, `NUDGES`, `REVEAL`; helpers `fmtSigned(v, dp)` using U+2212. One `aria-live="polite"` node. Use `usePrefersReducedMotion()` only if any transition needs gating; CSS root `container-type: inline-size`, container queries at 480/350/280; every class/keyframe/custom property prefixed `.qw3-`; keyframes only inside `@media (prefers-reduced-motion: no-preference)`. `CodeBlock` with exact S3.0 code and 2-line output.

---

## 3.1 — Biases · "A brass weight on Q, K, V."

**Intro (one line, shown under the title):** Qwen 2.5 adds one learned bias vector to each query, key and value projection — and nowhere else in the block.
**Snippet:** S3.1 — Q/K/V bias on every row (`3.1_qkv_bias.py`)

```python
import numpy as np

x = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]])   # 3 tokens, 2 numbers
bq = np.array([0.4, -0.1])                             # Q's learned bias
q0 = x @ np.eye(2)                                     # no bias: just x
q1 = q0 + bq                                           # bias on every row
print("q0:", q0.tolist()); print("q1:", q1.tolist())
print("row shift equal:", np.allclose(q1 - q0, bq))
print("7B bias numbers per layer:", 3584 + 512 + 512)
```

**Snippet output (exact):**

```text
q0: [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]]
q1: [[1.4, 1.9], [3.4, -1.1], [0.9, 0.4]]
row shift equal: True
7B bias numbers per layer: 4608
```

**Prose (≤ 110 words):** Intro (verbatim): "Qwen 2.5 adds one learned bias vector to each query, key and value projection — and nowhere else in the block."

Hand line (hand face, above the scales): "Three scales tip; the fourth hook stays bare."

Body, paragraph 1 (under the scales): "Each bias is one brass weight. With Q on, every row shifts by the same [0.4, −0.1]: row 2 moves from [3, −1] to [3.4, −1.1]."

Body, paragraph 2 (under the chalk receipt board): "K and V carry their own. O and the rest have none: the fourth hook is bare. On 7B the three add 3,584 + 512 + 512 = 4,608 per layer."

Bridge (end of chapter): "Next: count these across all 28 layers."

Check prompt: "Tap the brass tag for row 2 after Q's bias [0.4, −0.1] is added."

Visible labels (hand/mono, ≤ 10 words each, excluded from the count): `Q`, `K`, `V`, `O`, `bq`, `bk`, `bv`, `weight on`, `weight off`, `no bias`, `before: x`, `after: x + bias`, `row 1`, `row 2`, `row 3`, `same shift, every row`, `+ bk`, `+ bv`, `+ 0`, `Q bias · bq [0.4, −0.1] · Tiny 64 · 7B 3,584`, `K bias · bk · Tiny 32 · 7B 512`, `V bias · bv · Tiny 32 · 7B 512`, `O projection · no bias · Tiny 64 × 64`, `3,584 + 512 + 512 = 4,608` rendered without backticks, `Reset`. Render code spans in `Py`/mono; never show backtick glyphs.

(**107 words** — intro 21 + hand line 8 + body 26 + 31 + bridge 7 + check prompt 14; labels, feedback strings and code excluded.)

**Primary interaction:** Three brass counterweight scales on a market counter plus one bare hook.
- **Default / reset state:** `selected = "Q"`, all three weight toggles on (`qOn = kOn = vOn = true`), check `picked = null`, `solved = false`. A secondary `Reset` doodle button (native `<button>`, ≥ 36px tall) returns to Q selected and all three weights on; it does not touch the check.
- **Controls:**
  1. **Four scale/hook buttons** (native `<button>`, `aria-pressed={selected === id}`, ≥ 44px tall; O is a smaller bare hook with a 44px-tall hit area): visible base labels `Q · bq`, `K · bk`, `V · bv`, `O · bare hook`. Tapping sets `selected` and updates the inspection slip and announcement.
  2. **Three hanging brass weight toggles** (one on each of Q, K, V: native `<button aria-pressed>`, ≥ 44 × 44px, label text `bq`, `bk`, `bv` with a visible state stamp `weight on` / `weight off`; `aria-label="Q bias weight"` etc.; each weight button is a sibling of its scale button, never nested inside it). Toggling tips that scale's beam (static tilt when on), updates the chalk receipt board and the inspection slip. The O hook has no toggle; it stays bare and reads `no bias`.
  3. **Three brass check tags** hanging from the bottom edge of the receipt board (native `<button>`, each ≥ 44px tall): order `[3.0, −1.0]` · **`[3.4, −1.1]` (correct)** · `[1.4, 1.9]`.
  4. **`Reset` button** (native `<button>`, ≥ 36px tall, secondary): sets `selected = "Q"` and all three weights on; leaves the check state untouched.
- **Chalk receipt board (two-row, before/after):**
  - When `selected === "Q"`: two receipt lines labelled `before: x` and `after: x + bias`, each with `row 1`, `row 2`, `row 3`. With Q on: before `[1.0, 2.0]`, `[3.0, −1.0]`, `[0.5, 0.5]`; after `[1.4, 1.9]`, `[3.4, −1.1]`, `[0.9, 0.4]`. With Q off: the after line repeats the before rows (`q0` = `x`), and a pencil note reads `weight off: no shift`. Every displayed value comes from S3.1; use true minus `−`.
  - When `selected === "K"` or `"V"`: the board header swaps to `after: x + bk` / `after: x + bv` and each of the three rows shows the same shift bar beside it (`every row + bk` when on, `weight off: no shift` when off) plus a width chip `Tiny 32 · 7B 512`; do **not** invent numeric toy bk/bv vectors (only `bq` is defined in S3.1).
  - When `selected === "O"`: board header `after: x + 0`; every row carries `+ 0` and the tag `no bias vector`.
- **Inspection slip (taped on the counter, updates with `selected`):** `Q bias · bq [0.4, −0.1] · Tiny 64 · 7B 3,584` / `K bias · bk · Tiny 32 · 7B 512` / `V bias · bv · Tiny 32 · 7B 512` / `O projection · no bias · Tiny 64 × 64`.
- **Reduced-motion static pose:** Q selected, all three weights on, scale beams statically tipped, receipt board showing the S3.1 `q0` before and `q1` after rows, inspection slip Q, bare O hook tagged `no bias`, three brass check tags visible. Slider-free; taps swap text and beam tilt instantly. Under `prefers-reduced-motion: no-preference`, a weight toggle tips its beam 180ms and a check hit lands a mint stamp 160ms; nothing loops.

**Visual composition:** Open paper counter with one pencil counter line — no outer panel, no box-inside-box.
- **608px:** A row of three brass market balance scales labelled `Q`, `K`, `V` on their wooden bases, each with a beam, two shallow pans, and a hanging brass counterweight button (`bq` / `bk` / `bv`) on its right side; the weight button carries its `weight on` / `weight off` stamp. At the far right, a bare iron hook labelled `O` hangs from a bracket with a hand tag `no bias`. The selected scale has a yellow highlighter stripe on its base plus a pencil pointer to the taped inspection slip. Under the counter sits the two-row chalk receipt board (single slate surface): two horizontal chalk lines `before: x` and `after: x + bias`, each with three row entries; the three brass check tags hang from its lower edge along the bottom, with the hand prompt directly above them. A pencil note on the slate corner reads `3,584 + 512 + 512 = 4,608`.
- **480px:** scales tighten to three ~118px columns; O hook moves to the row's right end; receipt board spans full width beneath the counter; inspection slip sits under the board; the three check tags stay in one row (each ≥ 44px tall).
- **350px:** scales in a 2 × 2 grid `Q K` / `V O` (each cell ≥ 100px wide, 44px tall); beam drawings compact but labels and weight buttons remain ≥ 44px; receipt board full width with rows wrapping to two lines; check tags wrap in one row of three ≥ 44px-tall buttons or stack if needed; inspection slip full width.
- **280px:** four full-width scale rows (Q, K, V, O) each ≥ 56px tall, label at left, weight toggle button ≥ 44px at right; receipt board rows become per-row `row n · before · after` lines that wrap without horizontal scroll; the three brass check tags stack full-width ≥ 44px tall; inspection slip wrapped; no horizontal page overflow.
- **No box-inside-box:** scales stand on the counter line, the inspection slip is taped paper, the receipt board is the chapter's one physical slate surface; check tags hang directly from it.

**Check:** Three brass tags hanging from the receipt board's bottom edge (inline; no quiz card or separate panel). The check is fixed to Q's bias on and does not depend on the weight toggles.
- **Prompt (body font, exact):** "Tap the brass tag for row 2 after Q's bias [0.4, −0.1] is added."
- **Options (in order):** `[3.0, −1.0]` · **`[3.4, −1.1]` (correct)** · `[1.4, 1.9]`.
- **Miss nudges (pencil note, body font; no red X, never the word "Wrong"):**
  - If Q's weight is toggled off (any wrong tag): "Q's weight is off. Flip the bq weight on and add [0.4, −0.1] to every row."
  - Tap `[3.0, −1.0]` (Q on): "That is row 2 before the weight lands. Add [0.4, −0.1] to each entry."
  - Tap `[1.4, 1.9]` (Q on): "That is row 1 after the shift. Row 2 starts at [3, −1]."
- **Hit reveal (mint drawn tick/stamp on the tag; body font):** "[3.4, −1.1]. Q's bias [0.4, −0.1] adds to every row: row 2, [3, −1], becomes [3 + 0.4, −1 − 0.1] = [3.4, −1.1]. The same shift lands on all three rows; 7B carries 4,608 bias numbers per layer."
- **Keyboard / tap / retries:** native `<button>`s; Tab order is Q → K → V → O scales, then the three weight toggles, then `Reset`, then the three check tags; Enter/Space activates; `aria-pressed` on scales and weights; all three tags remain enabled and retries are free; focus stays on a missed tag (never disabled), a hit may move focus to the reveal; hit targets ≥ 44px everywhere. One `aria-live="polite"` region: on load `Q selected: bias bq, 64 numbers on Tiny, 3,584 on 7B.`; on scale select `Q selected: bias bq, 64 numbers on Tiny, 3,584 on 7B.` / `K selected: bias bk, 32 numbers on Tiny, 512 on 7B.` / `V selected: bias bv, 32 numbers on Tiny, 512 on 7B.` / `O selected: output projection, no bias vector.`; on weight toggle `Q weight on: every row shifts by [0.4, −0.1]. Row 2 is [3.4, −1.1].` / `Q weight off: rows stay [1.0, 2.0], [3.0, −1.0], [0.5, 0.5].` / `K weight on: every key row shifts by bk.` / `K weight off: no bk shift.` (same for V with `bv`); on check press the exact nudge or reveal above.

**Numbers:** `x = [[1.0, 2.0], [3.0, −1.0], [0.5, 0.5]]`, `bq = [0.4, −0.1]`, `q0` rows `[1.0, 2.0]`, `[3.0, −1.0]`, `[0.5, 0.5]`, `q1` rows `[1.4, 1.9]`, `[3.4, −1.1]`, `[0.9, 0.4]`, `row shift equal: True`, `7B bias numbers per layer: 4608` (all S3.1 output; BRIEF anchor 3.1); row 2 biased `[3.4, −1.1]` and option values `[3.0, −1.0]`, `[3.4, −1.1]`, `[1.4, 1.9]` (BRIEF 3.1 matrix and anchor); Tiny bias widths `64` (Q), `32` (K), `32` (V) (`TINY.biasQ/biasK/biasV`; 128 per layer); 7B bias widths `3,584` (Q), `512` (K), `512` (V) (`QWEN25_7B.biasQ/biasK/biasV`; `3,584 + 512 + 512 = 4,608` per layer, BRIEF anchor 3.1 and S3.1); `O` has no bias vector (`Wo` shape `64 × 64` on Tiny from the S3.3 param shapes / BRIEF canon; no O bias anywhere).

**Hand-drawn details:** (1) Pencil `+` and curved arrow from the chalk note `same shift, every row` to the `after` line of the receipt board; (2) marker-red pencil circle around the bare O hook with hand note `no bias` and an arrow to it; (3) highlighter-yellow bracket under the selected scale's label that moves with `selected`, plus a red pencil underline under `row 2` on the receipt board; (4) taped inspection slip with pencilled arithmetic `3,584 + 512 + 512 = 4,608` on the slate corner and a mint tick ring on the solved brass tag.

**Avoid:** Llama 3 2.3 climbing rope/carabiners, Gemma 3.2 brass rolling press, Mixtral 4.0 expert bench, ropes, presses or shelves; not 5.1's tray (no trays here). Do not reuse 1.0's bamboo handcart with a single brass weight or 6.2's nine hanging steelyard scales — this is exactly three counterweight balance scales plus one bare hook. Do not draw any bias on O or the MLP, and do not invent numeric bk or bv toy vectors: only `bq = [0.4, −0.1]` is defined in S3.1; K and V show their rule and real widths. Never use colour alone for `weight on`/`weight off` or correct/incorrect. No red X, no red "Wrong", no border-only feedback, no emoji or tick/cross glyphs.

**Implementation hints:** File `src/qwen/chapters/lesson3/Ch3_1Biases.tsx` (+ `parts.tsx`, `lesson.css`). Imports: `TINY, QWEN25_7B, fmt` from `../../data`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote, Py, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` (stable seeds `qw3-31-scale-q`, `qw3-31-scale-k`, `qw3-31-scale-v`, `qw3-31-hook-o`, `qw3-31-board`). State: `selected: "Q" | "K" | "V" | "O"` (default `"Q"`), `qOn/kOn/vOn` (default `true`), `picked: string | null`, `solved: boolean`, `feedback: string`. Constants in `parts.tsx`: `X_ROWS`, `BQ`, `Q0_ROWS`, `Q1_ROWS` (from S3.1 output), `CHECK_OPTIONS = [{ label: "[3.0, −1.0]" }, { label: "[3.4, −1.1]", correct: true }, { label: "[1.4, 1.9]" }]`, `SCALE_INFO` built from `TINY`/`QWEN25_7B` bias counts, `NUDGES`, `REVEAL`; `Reset` handler restores `selected = "Q"` and `qOn = kOn = vOn = true` without changing `picked`/`solved`/`feedback`; `fmt` for thousands; true minus `−` in UI strings. One `aria-live="polite"` region. CSS root `container-type: inline-size`, container queries at 480/350/280; every class/keyframe/custom property prefixed `.qw3-`; keyframes only inside `@media (prefers-reduced-motion: no-preference)`. `CodeBlock` with exact S3.1 code and 4-line output.

---

## 3.2 — Tallies · "4,608 weights per layer."

**Intro (one line, shown under the title):** Count every bias number in one 7B layer — 3,584 on Q, 512 on K, 512 on V — then across all 28 layers.
**Snippet:** S3.2 — Counting 7B biases (`3.2_bias_count.py`)

```python
import numpy as np

L, V, d, nq, nkv, hd, h = 28, 152064, 3584, 28, 4, 128, 18944
bq, bk, bv = d, nkv * hd, nkv * hd                 # 3,584 + 512 + 512
per_layer = bq + bk + bv                           # bias numbers in one layer
attn = d * nq * hd + bq + 2 * (d * nkv * hd + bk) + d * d
layer = attn + 3 * d * h + 2 * d
total = 2 * V * d + d + L * layer
print("per layer:", [bq, bk, bv], "=", per_layer)
print("all 28 layers:", L * per_layer, "| share:", f"{L * per_layer / total:.4%}")
print("total:", total, "| tied:", total - V * d)
```

**Snippet output (exact):**

```text
per layer: [3584, 512, 512] = 4608
all 28 layers: 129024 | share: 0.0017%
total: 7615616512 | tied: 7070619136
```

**Prose (≤ 110 words):** Intro (verbatim): "Count every bias number in one 7B layer — 3,584 on Q, 512 on K, 512 on V — then across all 28 layers."

Hand line (hand face, over the abacus frame): "Three rods count the bias numbers."

Body, paragraph 1 (under the rods): "Each rod holds one bias vector: bq, bk, bv. The Tiny preset sets 64, 32, 32 — 128 per layer, 256 over two layers. The 7B preset sets 3,584, 512, 512 — 4,608 per layer."

Body, paragraph 2 (beside the slate): "Over 28 layers that is 129,024 numbers: 0.0017% of 7B's 7,615,616,512 parameters. Small enough to miss, and trained on every layer."

Bridge (end of chapter): "Next: walk one whole block, line by line."

Check prompt: "Key in the total bias numbers across all 28 layers of 7B."

Visible labels (hand/mono, ≤ 10 words each, excluded from the count): `Bias abacus`, `bq`, `bk`, `bv`, rod counts `3,584`, `512`, `512` (Tiny: `64`, `32`, `32`), `one bias vector each`, `Tiny`, `7B`, `per layer: 3,584 + 512 + 512 = 4,608`, `× 28 layers = 129,024`, `share: 0.0017% of 7,615,616,512`, `tied: 7,070,619,136 · saves 544,997,376` (Tiny slate lines: `per layer: 64 + 32 + 32 = 128`, `× 2 layers = 256`, `share: 0.2040% of 125,504`, `tied: 109,120 · saves 16,384`), `Keyed total`, `0`–`9`, `Clear`, `Enter`. Render code spans in `Py`/mono; never show backtick glyphs.

(**106 words** — intro 24 + hand line 6 + body 35 + 21 + bridge 8 + check prompt 12; labels, feedback strings and code excluded.)

**Primary interaction:** Abacus stall with three rods, preset sign, chalk slate and brass keypad.
- **Default / reset state:** preset `7B`, rods at `bq 3,584`, `bk 512`, `bv 512`, keypad `typed = ""`, check `solved = false`, `feedback = ""`. `Clear` empties the keypad and feedback; preset switching always works and never clears the keypad (the check is about 7B regardless of preset).
- **Controls:**
  1. **Preset buttons** on the model-preset sign: two wooden `<button aria-pressed>` plates `Tiny` and `7B` (default `7B`), each ≥ 44px tall. Selecting sets rods, bead stacks, rod counts, and the slate lines.
  2. **Brass keypad** on the counter: digit buttons `0`–`9`, `Clear`, `Enter` (native `<button>`, each ≥ 44px tall; layout row-major `1 2 3` / `4 5 6` / `7 8 9` / `Clear 0 Enter`, Enter wider). A small glass display window labelled `Keyed total` shows typed digits right-aligned in mono (empty state shows `—`), max 9 digits. Enter compares the numeric value `Number(typed)` to `QWEN25_7B.biasTotal` (`129024`). Clear empties the display.
- **Rods and slate values:** each rod draws a proportional stack of abacus beads (scaled to the largest rod, with exact mono count at the rod head): 7B `3,584` (10 beads) / `512` (2 beads) / `512` (2 beads); Tiny `64` (10 beads) / `32` (5 beads) / `32` (5 beads). Slate:
  - 7B: `per layer: 3,584 + 512 + 512 = 4,608` · `× 28 layers = 129,024` · `share: 0.0017% of 7,615,616,512` · footnote `tied: 7,070,619,136 · saves 544,997,376`.
  - Tiny: `per layer: 64 + 32 + 32 = 128` · `× 2 layers = 256` · `share: 0.2040% of 125,504` · footnote `tied: 109,120 · saves 16,384`.
- **Reduced-motion static pose:** 7B preset, rods with bead stacks and exact counts, slate showing all 7B lines, keypad empty with `—` display, prompt visible, all check controls present. Beads switch instantly with no slide; under `prefers-reduced-motion: no-preference` a preset switch slides beads 180ms and a keypad press dips 80ms, a hit lands a mint stamp 160ms; nothing loops.

**Visual composition:** Open paper counter; a wooden abacus frame is the single structured prop — no outer panel, no box-inside-box.
- **608px:** A hand-lettered `Bias abacus` stall sign tops the frame. Inside the rectangular wooden abacus frame stand three vertical rods, left to right `bq`, `bk`, `bv`, each with a bead stack, a rod-head count in mono, and a hand label under the rod (`Q`, `K`, `V`). To the left of the frame hangs the model-preset sign with the two wooden `Tiny` / `7B` buttons (`aria-pressed`); a yellow highlighter stripe marks the active preset. Below the counter line, propped below the abacus, is a dark chalk slate carrying the four lines above, with a red-pencil stamp `0.0017%` beside the share and a chalk calculation `3,584 + 512 + 512 = 4,608` underlined under it. To the slate's right on the counter sits the brass keypad: glass `Keyed total` display window above a 4-row grid of brass keys with labels `1`–`9`, `Clear`, `0`, `Enter`, and the hand check prompt directly above the display.
- **480px:** frame tightens to ~300px tall; preset sign above the frame; slate full width beneath the frame; keypad full width beneath the slate; keys 3 columns × 4 rows each ≥ 48px tall.
- **350px:** rods stay three across with exact counts on tags above each rod; keypad keys 3 × 4 grid each ≥ 48 × 44px; slate lines wrap to two lines without clipping; preset buttons sit side by side full width.
- **280px:** abacus frame three narrow rods with counts stacked over each rod and a compact bead stack; preset plates each 50% width ≥ 44px tall; slate full width with lines wrapped; keypad 3 × 4 grid full width, each key ≥ 44px tall and ≥ 44px wide; no horizontal page scroll, nothing hidden.
- **No box-inside-box:** the abacus frame is one physical wooden object; the slate is propped on the counter and the keypad is loose brass keys on the counter; labels sit on the props, not in decorative cards.

**Check:** Brass keypad with a `Keyed total` display (inline; no quiz card, no bordered panel).
- **Prompt (body font, exact):** "Key in the total bias numbers across all 28 layers of 7B."
- **Answer:** `129024` (displayed `129,024` on hit) — keypad keys `0`–`9`, `Clear`, `Enter`; press `Enter` to submit.
- **Miss nudges (pencil note, body font; no red X, never the word "Wrong"):**
  - Enter with empty display: "Key in a number first. One 7B layer carries 4,608 bias numbers."
  - `4608`: "That is one layer. Qwen2.5-7B has 28 layers; multiply by 28."
  - `128` or `256`: "That is Tiny's count: 64 + 32 + 32 per layer. The question is 7B across 28 layers."
  - `3584`, `512`, `1024`, or `4096`: "That is only part of one layer. Add all three rods, then multiply by 28."
  - Any other non-empty value: "One layer is 3,584 + 512 + 512 = 4,608; 28 layers is 4,608 × 28. Try again."
- **Hit reveal (mint drawn tick/stamp on the keypad display; body font):** "129,024. Each 7B layer adds 3,584 + 512 + 512 = 4,608 bias numbers; over 28 layers that is 129,024, only 0.0017% of 7,615,616,512."
- **Keyboard / tap / retries:** native `<button>`s, Tab order preset `Tiny` → `7B`, then keypad `1`–`9` → `Clear` → `0` → `Enter`; Enter/Space presses keys; `aria-pressed` on presets; all keys remain live after a miss and the display can be cleared/edited freely; focus stays on the pressed key; a hit may move focus to the reveal; every key ≥ 44px. One `aria-live="polite"` region: on load `7B preset: rods 3,584, 512, 512. 4,608 bias numbers per layer, 129,024 over 28 layers, 0.0017% of 7,615,616,512.`; on preset switch the matching Tiny or 7B sentence; on Enter the exact nudge or reveal above. The keyed display itself is `aria-live="off"` and labelled `Keyed total` so digits are not double-announced.

**Numbers:** `L = 28`, `V = 152,064`, `d = 3,584`, `nq = 28`, `nkv = 4`, `hd = 128`, `h = 18,944` (S3.2); per layer `[3584, 512, 512] = 4608`; all 28 layers `129024`; share `0.0017%`; total `7,615,616,512`; tied `7,070,619,136` (all S3.2 output; BRIEF anchor 3.2; `QWEN25_7B.biasQ/biasK/biasV/biasLayer/biasTotal/params/tiedParams`); saving `544,997,376` = `QWEN25_7B.untiedExtra` (BRIEF canon); Tiny: `bq 64`, `bk 32`, `bv 32` (`TINY.biasQ/biasK/biasV`), per layer `128` (`TINY.biasLayer`), × 2 layers `256` (`TINY.biasTotal`), total `125,504`, share `256 / 125,504 = 0.2040%`, tied `109,120`, extra `16,384` (`TINY.tiedParams/untiedExtra`); check answer `129,024`.

**Hand-drawn details:** (1) Pencil bracket across the three rod heads lettered `one bias vector each`; (2) chalk `3,584 + 512 + 512 = 4,608` underlined on the slate with an arrow to `× 28 layers = 129,024`; (3) marker-red pencil stamp `0.0017%` beside the share line on the slate; (4) a yellow highlighter stripe under the active preset plate, and a mint drawn tick/stamp across the keypad display when solved.

**Avoid:** Mixtral 5.2 tally sheet, BERT three-bin sorter, Gemma 1.3/3.2 counters, tally marks, bins, rolling presses; not 6.2's lantern row (no lanterns on this chapter). Do not reuse 1.3's five-lantern stock rail or 5.2's hanging chalk ledgers; here the only counters are the abacus rods, one propped slate and the brass keypad. Do not call 129,024 the model's total parameters (total is 7,615,616,512); the bias share is 0.0017%. Do not show 3,584 / 512 / 512 as a share of a single layer. No red X, no "Wrong", no red border, no colour-only feedback, no emoji or tick/cross glyphs, no box-inside-box.

**Implementation hints:** File `src/qwen/chapters/lesson3/Ch3_2Tallies.tsx` (+ `parts.tsx`, `lesson.css`). Imports: `TINY, QWEN25_7B, fmt` from `../../data`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote, Py, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` (stable seeds `qw3-32-abacus`, `qw3-32-slate`, `qw3-32-keypad`). State: `preset: "tiny" | "7b"` (default `"7b"`), `typed: string` (default `""`), `solved: boolean`, `feedback: string`. Derive counts from `TINY`/`QWEN25_7B` (`biasQ`, `biasK`, `biasV`, `biasLayer`, `biasTotal`, `layers`, `params`, `tiedParams`, `untiedExtra`); format share as `(totalBias / params * 100).toFixed(4) + "%"` for Tiny (`0.2040%`) and use the S3.2 printed value `0.0017%` for 7B; `fmt` for thousands separators. Keypad handler: append digit up to 9 chars, `Clear` resets typed/feedback, `Enter` parses `Number(typed)` and compares to `QWEN25_7B.biasTotal`; nudges in `parts.tsx` as exact strings above. One `aria-live="polite"` region; keyed display `aria-live="off"`. CSS root `container-type: inline-size`, container queries at 480/350/280; every class/keyframe/custom property prefixed `.qw3-`; keyframes only inside `@media (prefers-reduced-motion: no-preference)`. `CodeBlock` with exact S3.2 code and 3-line output.

---

## 3.3 — Block · "One stall, through and through."

**Intro (one line, shown under the title):** All of one Tiny Qwen block in a single function: RMSNorm, biased Q/K/V, grouped attention, SwiGLU, two adds.
**Snippet:** S3.3 — One full Tiny Qwen block (`3.3_block.py`)

```python
import numpy as np

def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * g

def swiglu(x, Wg, Wu, Wd):
    g = x @ Wg
    return (g / (1 + np.exp(-g)) * (x @ Wu)) @ Wd

def block(x, p):
    T = x.shape[0]
    h = rmsnorm(x, p["g1"])
    q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16)
    k = (h @ p["Wk"] + p["bk"]).reshape(T, 2, 16)
    v = (h @ p["Wv"] + p["bv"]).reshape(T, 2, 16)
    k = np.repeat(k, 2, axis=1); v = np.repeat(v, 2, axis=1)
    s = np.einsum("thd,shd->hts", q, k) / 4.0        # 1 / sqrt(16)
    s = s + np.triu(np.full((T, T), -1e9), 1)        # causal mask
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    x = x + np.einsum("hts,shd->thd", w, v).reshape(T, 64) @ p["Wo"]
    h = rmsnorm(x, p["g2"])
    return x + swiglu(h, p["Wg"], p["Wu"], p["Wd"])

T, d = 5, 64
rng = np.random.default_rng(0)
shapes = {"g1": d, "g2": d, "Wq": (d, 64), "bq": 64, "Wk": (d, 32), "bk": 32,
          "Wv": (d, 32), "bv": 32, "Wo": (d, d), "Wg": (d, 176), "Wu": (d, 176), "Wd": (176, d)}
p = {n: rng.normal(scale=0.1, size=s) for n, s in shapes.items()}
x = rng.normal(size=(T, d)); y = block(x, p)
print(x.shape, "->", y.shape, "| params:", sum(a.size for a in p.values()))
```

**Snippet output (exact):**

```text
(5, 64) -> (5, 64) | params: 46336
```

**Prose (≤ 110 words):** Intro (verbatim): "All of one Tiny Qwen block in a single function: RMSNorm, biased Q/K/V, grouped attention, SwiGLU, two adds."

Hand line (hand face, above the scroll): "A lantern walks the paper; the slate reads each line."

Body, paragraph 1 (under the scroll): "Step block() top to bottom. A normalized row splits into biased queries, keys and values; four query heads share two KV heads, scale by 1/4, mask the future, mix, add. A second RMSNorm feeds SwiGLU, then another add."

Body, paragraph 2 (beside the shape slate): "Every weight sits in p: 46,336 numbers per block, 125,504 for the whole two-block model. Wo and SwiGLU carry no biases."

Bridge (end of chapter): "Next: two of these stalls stack on one stream."

Check prompt: "Tap the highlighted line that adds Q's bias to the query."

Visible labels (hand/mono, ≤ 10 words each, excluded from the count): `block()`, `3.3_block.py`, `line 12`, `line 13`, `line 14`, `line 20`, `Step`, `Reset`, `shape slate`, `h`, `q`, `k`, `v`, `s`, `w`, `x`, `y`, `shape (5, 64)`, `sample [0.004, 0.009, −0.057]` (per-line samples in the table below), `seed 0 run`, `T = 5 · d = 64`, `46,336 params per block`, `(5, 64) -> (5, 64) | params: 46336`. Render code spans in `Py`/mono; never show backtick glyphs.

(**107 words** — intro 18 + hand line 10 + body 38 + 21 + bridge 9 + check prompt 11; labels, feedback strings and code excluded.)

**Primary interaction:** Lantern-cursor code walker over the chapter's `block()` snippet.
- **CodeBlock props:** `label="3.3_block.py"`, `code={S33_CODE}`, `output={S33_OUTPUT}`, `onLineClick={handleLine}`, `activeLine={activeLine}`, `highlightLines={[13, 14, 20]}` (walker mode: every line is keyboard-activatable). The snippet's line numbers below are 1-based over `code.split("\n")` exactly as printed (line 1 `import numpy as np`, line 13 the `q` line, line 14 the `k` line, line 20 the residual/O line, line 30 the final `print`).
- **Default / reset state:** `activeLine = 12` (first line inside `block()`, `h = rmsnorm(x, p["g1"])`), `picked = null`, `solved = false`, `feedback = ""`. `Reset` returns the lantern cursor to line 12 and leaves the check state untouched; Step walks `STEP_ORDER = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]` and is disabled at line 22.
- **Controls:**
  1. **`Step` button** (native `<button>`, ≥ 44px tall): advances `activeLine` to the next line in `STEP_ORDER`; disabled at line 22. **`Reset` button** (native `<button>`, ≥ 44px tall): sets `activeLine = 12`.
  2. **Line buttons** (CodeBlock walker lines): tapping/clicking any line sets `activeLine` to it; ArrowDown/ArrowUp while focus is inside the walker wrapper step forward/back through `STEP_ORDER` (prevent default only on those keys; Home = line 12, End = line 22). Tapping a line outside `STEP_ORDER` moves the lantern there and the slate shows `setup · line {n}` with `T = 5 · d = 64` and `46,336 params per block`; the next Step jumps to the first `STEP_ORDER` line after it (or 12 if past 22).
  3. **Three highlighted candidate lines** (lines 13, 14, 20) are also the check options; each line button has a ≥ 44px-tall hit area (CSS min-height/padding on those line buttons) and a small brass candidate tag. Tapping a candidate line moves the lantern to it and evaluates the check; tapping any other line only moves the cursor (no check feedback).
- **Shape slate table (seed-0 run of S3.3; shapes and first three sample values; use true minus `−`):**

  | line | variable | shape | three sample values | note on slate |
  | --- | --- | --- | --- | --- |
  | 12 | `h` | `(5, 64)` | `[0.004, 0.009, −0.057]` | `rmsnorm(x, g1)` |
  | 13 | `q` | `(5, 4, 16)` | `[0.245, 0.195, 0.166]` | `+ bq · 4 heads × 16` |
  | 14 | `k` | `(5, 2, 16)` | `[−0.152, −0.143, 0.229]` | `+ bk · 2 KV heads × 16` |
  | 15 | `v` | `(5, 2, 16)` | `[0.066, 0.089, −0.012]` | `+ bv · 2 KV heads × 16` |
  | 16 | `k, v` | `(5, 4, 16)` | `[−0.152, −0.143, 0.229]` | `repeat ×2 per KV head` |
  | 17 | `s` | `(4, 5, 5)` | `[0.002, 0.010, 0.027]` | `scores ÷ 4.0 (√16 = 4)` |
  | 18 | `s` | `(4, 5, 5)` | `[0.002, −1e9, −1e9]` | `future seats set to −1e9` |
  | 19 | `w` | `(4, 5, 5)` | `[1.000, 0.000, 0.000]` | `softmax over keys` |
  | 20 | `x` | `(5, 64)` | `[0.281, −0.567, −0.909]` | `attn @ Wo, then add` |
  | 21 | `h` | `(5, 64)` | `[0.009, 0.015, −0.146]` | `rmsnorm(x, g2)` |
  | 22 | `y` | `(5, 64)` | `[0.279, −0.566, −0.904]` | `x + swiglu(h)` |

  Samples are `[row 0, first three]` except line 16 (`k[0,0,:3]` after repeat), line 17 (`s[:,0,0]` first three heads, query 0, key 0), line 18 (`s[0,0,:3]`; future entries masked to `−1e9` displayed as `−1e9`), line 19 (`w[0,0,:3]`), and line 20 (`x[0,:3]` after the residual add). Slate footer always shows `T = 5 · d = 64 · seed 0 run` and `46,336 params per block`.
- **Reduced-motion static pose:** line 12 active, lantern lit beside line 12, slate showing `h`, `(5, 64)`, `[0.004, 0.009, −0.057]`, all 30 code lines and the taped output slip visible, `Step`/`Reset` present, candidate tags on lines 13, 14 and 20. Under `prefers-reduced-motion: no-preference`, the lantern slides along the gutter in 180ms on line change and a mint tick settles in 160ms on a hit; no flame flicker loop, no looping motion. Under reduced motion every change is instant.

**Visual composition:** Night-market stall counter with a long paper scroll and a shape slate — no outer framed panel, no box-inside-box.
- **608px:** The stall counter edge runs along the bottom. On the left (~58% width), the 30-line code scroll (the shared `CodeBlock`, `.code-slip`, single frame) hangs from a small bamboo roller; a brass wire bracket runs down its left gutter carrying a small paper-lantern cursor (drawn seeded SVG lantern with a wire hook) whose vertical position tracks `activeLine`, with a yellow highlighter stroke beside the active line. The three candidate lines (13, 14, 20) carry small brass tags on the right edge of the scroll without revealing which is correct. On the right (~38%), propped beside the scroll, the shape slate shows `line {activeLine}`, variable name, shape chip, `first 3: [...]` sample, the line note, and the footer `T = 5 · d = 64 · seed 0 run` / `46,336 params per block`. Below the scroll sit the doodle `Step` and `Reset` buttons and a taped output slip `(5, 64) -> (5, 64) | params: 46336`. The check prompt is a pencil-ruled line directly above the scroll bottom / candidate lines.
- **480px:** scroll full width with the wire bracket and lantern cursor still in the left gutter; shape slate moves directly below the code slip in a two-column label/value strip (line + variable, shape, sample, note); `Step`/`Reset` row below the slate; output slip wrapped.
- **350px:** code slip font tightens and only `.code-slip-body` scrolls horizontally; the three candidate line buttons keep ≥ 44px height (padding-block override), shape slate becomes full-width stacked lines (`line`, shape, sample, note), `Step` and `Reset` each 50% width ≥ 44px tall, output slip full width.
- **280px:** shape slate single column with mono samples wrapping cleanly; `Step` and `Reset` stack full width ≥ 44px tall; candidate lines remain ≥ 44px tall and full width; only the code slip body scrolls sideways, never the page; no clipped text or overlapping labels.
- **No box-inside-box:** the scroll is the single physical code slip, the slate is one propped surface, `Step`/`Reset` sit on the counter, and the lantern cursor is a small drawing on the wire.

**Check:** Highlighted candidate lines in the code scroll itself (inline; no quiz card, no `<select>`, no separate panel).
- **Prompt (body font, exact):** "Tap the highlighted line that adds Q's bias to the query."
- **Options in order (the three highlighted candidate lines; each ≥ 44px tall at every width):**
  1. line 13: `q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16)` — **correct**
  2. line 14: `k = (h @ p["Wk"] + p["bk"]).reshape(T, 2, 16)`
  3. line 20: `x = x + np.einsum("hts,shd->thd", w, v).reshape(T, 64) @ p["Wo"]`
- **Miss nudges (pencil note, body font; no red X, never the word "Wrong"):**
  - Tap line 14: "That line adds bk to the key. Look for Wq and bq on the query line."
  - Tap line 20: "That line is the output projection Wo, which has no bias. Look for bq."
- **Hit reveal (mint drawn tick/stamp beside line 13; body font):** "q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16). Line 13 adds bq to every query row, then splits the 64 numbers into 4 heads of 16. K and V have their own biases; Wo and SwiGLU have none."
- **Keyboard / tap / retries:** CodeBlock walker lines are native buttons; Tab/Shift+Tab moves through line buttons and then `Step`/`Reset`; Enter/Space activates a line; ArrowUp/ArrowDown move the cursor through `STEP_ORDER` while focus is in the walker; clicking/tapping any line works. All three candidate lines stay enabled and retries are free; on a miss focus stays on the pressed line (never disabled), and a hit may move focus to the reveal text; candidate lines keep ≥ 44px hit height at all widths. One `aria-live="polite"` region: on initial/step line change `Line 12: h, shape (5, 64), first values 0.004, 0.009, −0.057.` (same template for each table row; setup lines read `Line {n}: setup.`); on check press the exact nudge or reveal above. Non-candidate line taps only announce the shape-slate line; check feedback is never double-announced.

**Numbers:** S3.3 shapes and output `(5, 64) -> (5, 64) | params: 46336`; `T = 5`, `d = 64`, `h = 176`, `4` query heads, `2` KV heads, head_dim `16`, repeat factor `2`, attention scale `1 / 4.0 = 1/√16`; `params 46,336` = attention `12,416` + SwiGLU `33,792` + norms `128` (BRIEF canon; `TINY.layer`; S3.3); Tiny total `125,504` = `46,336 + 46,336 + 16,384 + 16,384 + 64` (`TINY.params`; BRIEF canon); sample table values from a seed-0 execution of S3.3 rounded to 3 dp (`[0.004, 0.009, −0.057]`, `[0.245, 0.195, 0.166]`, `[−0.152, −0.143, 0.229]`, `[0.066, 0.089, −0.012]`, `[0.002, 0.010, 0.027]`, `[0.002, −1e9, −1e9]` with the masked future entries shown as `−1e9`, `[1.000, 0.000, 0.000]`, `[0.281, −0.567, −0.909]`, `[0.009, 0.015, −0.146]`, `[0.279, −0.566, −0.904]`); line numbers 12–22 (body of `block()`), candidates 13, 14, 20; check answer line 13; mask value `−1e9` and `np.triu(..., 1)` causal mask (S3.3).

**Hand-drawn details:** (1) Brass wire bracket in the scroll's left gutter with the small lit paper-lantern cursor and a yellow highlighter swipe beside the active line; (2) neutral marker-red pencil margin labels on the scroll — `bk on K` beside line 14, `bv on V` beside line 15, `Wo: no bias` beside line 20 (never a label pointing at line 13 before solving), plus the bracket note `one block · 5 tokens × 64` at the top of the scroll; (3) shape slate taped corner with `seed 0 run` and a pencilled circle around `params 46,336` on the taped output slip; (4) mint drawn tick beside line 13 on a hit.

**Avoid:** GPT-2 3.3 annotated walker with bug toggles, Llama 3 3.3 execution microscope, Gemma 3.3 hand-cranked grinding-lathe walker; no microscope, no planted bugs, no `<select>`-menu quiz, no separate QuizCard. Do not reuse 1.1's brass grab-hook on a bamboo rail or 2.2's swivel-hook lantern pole; this is a small paper-lantern cursor on a vertical wire bracket beside a code scroll. Do not label any line as buggy or wrong; the printed code is correct. Do not add a bias to `Wo` or SwiGLU, do not claim RoPE is in this printed `block()` function, do not change the attention scale from `1/4.0` (it is `1/√16`, not `1/√64`), and keep the causal mask on the diagonal (`np.triu(..., 1)`). No page-level horizontal scroll; only the code slip may scroll sideways. No red X, no "Wrong", no colour-only feedback, no emoji or tick/cross glyphs, no box-inside-box.

**Implementation hints:** File `src/qwen/chapters/lesson3/Ch3_3Block.tsx` (+ `parts.tsx`, `lesson.css`). Imports: `TINY, fmt` from `../../data`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote, Py, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` (stable seeds `qw3-33-counter`, `qw3-33-bracket`, `qw3-33-lantern`, `qw3-33-slate`). Embed the exact S3.3 code and output strings; `CodeBlock` props `label="3.3_block.py"`, `onLineClick={handleLine}`, `activeLine={activeLine}`, `highlightLines={[13, 14, 20]}`, `output={OUTPUT}`. State: `activeLine` (number, default `12`), `picked: number | null`, `solved: boolean`, `feedback: string`; constants `STEP_ORDER = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]`, `CANDIDATES = [13, 14, 20]`, `CORRECT = 13`, `LINE_INFO` record keyed by 12–22 with `{ name, shape, samples, note }` from the table, `NUDGES` for 14 and 20, `REVEAL`. `handleLine(n)`: set `activeLine`; if `n` is a candidate, set `picked = n`, if `n === 13` set `solved` and `feedback = REVEAL`, else if `n === 14` or `20` set `feedback = NUDGES[n]` (hitting the correct line after a miss sets solved). `Step` advances to the next `STEP_ORDER` item; `Reset` only sets `activeLine = 12`. Arrow keydown handler on the walker wrapper moves through `STEP_ORDER`; no timers. One `aria-live="polite"` region; keep focus on a missed line button. CSS root `container-type: inline-size`, container queries at 480/350/280; candidate line buttons get `min-height: 44px` (padding override inside the scoped `.qw3-` wrapper, never global). Every class/keyframe/custom property prefixed `.qw3-`; keyframes only inside `@media (prefers-reduced-motion: no-preference)`.
