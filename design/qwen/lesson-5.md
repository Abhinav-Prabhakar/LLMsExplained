# Lesson 5 — Taking the loss, paying it back  (tab: "Paying up")

**Promise:** Measure surprise, send blame back through softmax and into the Q, K and V biases, follow the lab's AdamW recipe, and press play on a real Tiny Qwen run.

**The four beats:** hook — a paper price tag hangs a cost on Qwen's wrong bid; mechanism — blame rides back from softmax and piles into the Q, K and V bias trays; nuance — two chalk ledgers run the lab's own AdamW recipe one step at a time; build/use — press Play on a real Tiny Qwen run strung as festival bulbs.

---

## 5.0 — Loss · "What the right bid cost."

**Intro (one line, shown under the title):** The right answer was ' stall'. Cross-entropy takes the probability Qwen gave it and reads off the surprise.

**Snippet:** S5.0 — cross-entropy and its gradient (`5.0_credit.py`)

```python
import numpy as np

logits = np.array([3.2, 2.6, 2.1, 1.5, 1.0, 0.3])
e = np.exp(logits - logits.max()); p = e / e.sum()
target = 0                                          # " stall" is the right token
dlogits = p.copy(); dlogits[target] -= 1.0          # p - onehot
loss = -np.log(p[target])
print("probs:", [f"{v:.6f}" for v in p])
print("loss:", f"{loss:.6f}", "| ppl:", f"{np.exp(loss):.2f}")
print("grad:", [f"{v:.3f}" for v in dlogits])
```

**Snippet output (exact):**

```text
probs: ['0.448392', '0.246083', '0.149257', '0.081914', '0.049683', '0.024672']
loss: 0.802088 | ppl: 2.23
grad: ['-0.552', '0.246', '0.149', '0.082', '0.050', '0.025']
```

**Prose (≤ 110 words):** Cross-entropy turns the share Qwen gave the right token into a price: minus the natural log of that probability. A likely bid keeps the string short and the tag high; a long shot lets it hang low. The pin holds the canonical bid, p 0.448392. Perplexity is e raised to the loss, the same surprise without the logarithm. On the logits, the loss's slope is p minus one-hot: the target takes a negative share, every other token keeps its probability. Next: blame rides that slope back. (86 words)

**Primary interaction:**
One paper price tag hangs on a taut string from the stall beam; moving the probability slider changes the string's length and the price written on the tag. A brass pin holds the canonical bid on a small pinned slip beside it.
- **State:** `p` (number in `[0.01, 1.0]`, step `0.0001`, initial `0.4484`), `pick` (`"0.223" | "1.609" | "2.996" | null`, initial `null`), `status` (string).
- **Derived (pure helper `lossAt(p)`):** `loss = -Math.log(p)`, `ppl = 1 / p`. Display formats: tag loss `loss.toFixed(3)`; tag & readout ppl `ppl.toFixed(2)`; readout p `p.toFixed(3)`; pinned slip uses the canonical 6-dp constants (see Numbers). String length (beam underside to tag eyelet) = `Math.max(8, Math.min(loss, 4.61) * 42)` px at 608px, `Math.max(6, Math.min(loss, 4.61) * 27)` px at 350px and below.
- **Controls & labels:**
  - Pinned brass pin + small paper slip, fixed: `p = 0.448392 → 0.802088`, hand label `pinned`; target label `target " stall"` on the slip's corner.
  - Live price tag (paper with punched eyelet, twine loop): line 1 `loss 0.802` (live `loss.toFixed(3)`), line 2 `ppl 2.23` (live `ppl.toFixed(2)`).
  - Arrow along the string: `−ln p`.
  - Printed conversion strip clipped to the counter with a brass bulldog clip; three ruled rows: `p 0.90 → 0.105`, `p 0.20 → 1.609`, `p 0.448392 → 0.802` (each row bracketed in pencil).
  - Live readout row on open paper: `p = 0.448 · loss = 0.802 · ppl = 2.23` (live: p 3dp, loss 3dp, ppl 2dp).
  - Shared `Slider` `id="qw5-loss-p"`, label `probability p`, min `0.01`, max `1.0`, step `0.0001`, value `p`, minLabel `0.01`, maxLabel `1.0`, valueText = `p ` + `p.toFixed(3)`. Two pencil bracket ticks under the rail at `0.20` and `0.90` with labels `0.20` and `0.90`.
  - Native button `Reset to p 0.448` (≥ 44px tall) sets `p = 0.4484`; reset does not touch the check.
- **Check interaction:** three tear-off paper tags (see Check) on a horizontal twine under the slider, labelled `p = 0.20`; each tag is a native button.
- **Keyboard/tap & aria:** slider is a native range input (arrows/Home/End work; `aria-valuetext` = `p 0.448, loss 0.802, ppl 2.23`); reset, check tags and slider are the only controls. One visually hidden `<p role="status" aria-live="polite" aria-atomic="true">` region in the chapter: on slider release (native `change`, not every input tick) announce `p {p.toFixed(3)}, loss {loss.toFixed(3)}, ppl {ppl.toFixed(2)}`; on reset announce `p 0.448, loss 0.802, ppl 2.23`; on a check press announce the check feedback plus reveal below. Visible readouts sit outside the live region.
- **Motion:** on first view with motion allowed the string draws downward in 260ms and the tag settles; on slider movement the string length eases in 180ms and the tag follows; on reset the same 180ms ease. No ambient sway or loop.
- **Reduced-motion static pose:** default `p = 0.4484`, string short (33.7px) with tag `loss 0.802` / `ppl 2.23`, pinned slip complete, readout `p = 0.448 · loss = 0.802 · ppl = 2.23`, brackets and strip visible, check unanswered; every change snaps instantly.

**Visual composition:**
Open stall scene on notebook paper; no outer panel and no box-inside-box.
- **608px:** a rough wooden beam spans 608px at the top. Left (x 20–172): the brass pin with pinned slip `p = 0.448392 → 0.802088` and the hand label `pinned`. Right (x 232–584): the taut string drops from a beam peg to the live price tag (104 × 74px paper tag with torn top edge, eyelet, twine loop); the tag hangs at y = beam + string length so long shots sit low. A hand-drawn arrow beside the string reads `−ln p`. At counter height (~y 238) a printed conversion strip 244 × 86px is clipped with a brass bulldog clip on the left; on the right the readout row `p = 0.448 · loss = 0.802 · ppl = 2.23`. Under the counter on open paper: the slider (label `probability p`, end labels `0.01`/`1.0`, bracket ticks `0.20`/`0.90`) and the `Reset to p 0.448` button beside it. The check prompt and its twine with three tear-off tags sit below the slider. Nothing else is framed.
- **480px:** beam 480px; pin slip 140px wide at left, string and tag at right; strip becomes 380px full-width two-row slip; readout row below it; slider and reset full width; three tear-off tags in one row (~140px each, ≥ 52px tall).
- **350px:** beam 350px; pin slip single-line 10px above the string; string column right of it with max drop 124px (27px/nat); conversion strip full width × 3 rows at 10.5px monospace; readout row wraps to two lines; slider full width; reset button full width 44px tall; check tags three across (~106px × 52px).
- **280px:** beam 280px; pin slip 10px single line; tag 96px wide centred with 26px/nat drop clamped to 112px; conversion strip full width 3 rows at 9.5px monospace; readout two lines at 11px; slider full width with 44px hit row; reset full width 44px; check tags three across (~88px × 48px) with 12px numbers. No page-level horizontal overflow; only the CodeBlock may scroll.

**Check:**
Format: **tear-off price tags on a twine** under a hand-lettered label `p = 0.20` — three paper tags with perforated dotted tops, not a bordered quiz panel. The check is fixed and independent of the slider.
- **Prompt (body font, above the twine):** `Tap the tear-off tag that reads the surprise for p = 0.20.`
- **Options in order (each a native `<button>`, ≥ 88 × 48px, aria-label `Tear-off tag 0.223: the surprise for p = 0.20`, etc.):**
  1. `0.223` — miss. Hand-written pencil nudge: `0.223 is −ln(0.80): a 0.20 share is rarer, so its price is higher.`
  2. `1.609` — **correct**. Mint hand-drawn tick stamp (SVG, with the word `right` beside it) lands on the tag; hit sentence in body font: `Right: −ln(0.20) = 1.609. A one-in-five bid costs more than the pinned 0.448392.`
  3. `2.996` — miss. Hand-written pencil nudge: `2.996 is −ln(0.05): the share is 0.20, one fifth, not one twentieth.`
- **Reveal (body font, shown below the twine after either):** `−ln(0.20) = 1.609; the other tear-offs are −ln(0.80) = 0.223 and −ln(0.05) = 2.996.`
- **Behaviour:** a miss shows only the parchment-pencil nudge and the reveal; the chosen tag gets no mark, no red X, no colour change, and all three tags stay enabled. A hit adds the mint tick + word stamp to `1.609` and shows the hit sentence. Re-picking another tag retries freely.
- **Keyboard/tap:** tags are native buttons in DOM order `0.223`, `1.609`, `2.996`; Tab-reachable, Enter/Space activate. On a miss focus stays on the chosen tag; on a hit focus may move to the reveal. Mint tick is drawn SVG paired with visible text, never colour alone.
- **Live region:** the chapter's single polite status region announces, on each check press, the nudge or hit sentence followed by the reveal sentence. Do not duplicate visible feedback inside a second live region.

**Numbers:**
- Canonical distribution (BRIEF § "One canonical next-token distribution"; `CANONICAL` in `src/qwen/data.ts`): prompt `"the lantern merchant opened the"`; candidates `[" stall", " gate", " ledger", " crate", " shutters", " curtain"]`; logits `[3.2, 2.6, 2.1, 1.5, 1.0, 0.3]`; target index 0 `" stall"`; exact probs `[0.448392, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672]` (6dp); 3dp display `[0.448, 0.246, 0.149, 0.082, 0.050, 0.025]` (sums to 1.000); `loss = -ln(0.448392) = 0.802088`; `ppl = e^loss = 2.23`; gradient on logits `p − onehot(0)` = `[-0.552, 0.246, 0.149, 0.082, 0.050, 0.025]` (3dp).
- Pinned slip constants: `softmaxAt(1)[0] = 0.44839176…` → `0.448392` (6dp); `-Math.log(0.44839176…) = 0.80208743…` → `0.802088`; ppl `2.23019…` → `2.23`.
- Live slider default `p = 0.4484`: loss `0.802036` → `0.802` (3dp); ppl `2.23018…` → `2.23`. At the ends: `p = 0.01` → loss `4.605170` → `4.605`, ppl `100.00`; `p = 1.0` → loss `0.000`, ppl `1.00`.
- Conversion strip and check: `p = 0.90` → `-ln(0.90) = 0.1053605` → `0.105`; `p = 0.20` → `1.6094379` → `1.609`; `p = 0.80` → `0.2231436` → `0.223`; `p = 0.05` → `2.9957323` → `2.996`. All verified in Python; check constants are fixed literals `[0.223, 1.609, 2.996]`, correct index 1.
- Snippet stdout is the exact block above.

**Hand-drawn details:**
1. Brass pin with two coiled rings, a pencil shadow, and the pinned slip skewered through a punched hole; tiny hand label `pinned` with an underline.
2. Pencil brackets under the slider rail at `0.20` and `0.90`, lined up with the same rows on the clipped conversion strip; the strip has a drawn brass bulldog clip and a slight paper tilt.
3. A string knot and wrapped twine at the tag eyelet, with a small pen-blue arrow down the string labelled `−ln p`.
4. Torn perforation dots along each check tag's top edge; a mint drawn tick stamp paired with the word `right` on a hit; a pencil `?` in the margin of the check.

**Avoid:**
Do not reuse GPT-2 5.0's surprise-o-meter, draggable brass weight, probability bars, eyebrow dial, ruler slider or rolling receipt; do not reuse Llama 3 5.0's odometer, needle or gauge board, Gemma's glass-cutter pane, or any dial, meter, needle or pane. Do not make the check tags brass (that is 3.1's brass counterweight tags) — these are paper tear-offs on twine and the price tag is paper. Do not call high loss "wrong": the right answer can still be a surprise. Do not introduce temperature or sampling (Lesson 6). Do not show `Infinity`/`NaN`: slider min 0.01 keeps loss at 4.605. Do not put the strip, tag or check inside a frame within a frame; the one scene is open paper with physical paper props. No red X, no "Wrong".

**Implementation hints:**
File `src/qwen/chapters/lesson5/Ch5_0Loss.tsx`; `import "./lesson.css"`; root `div.qw5-loss` with `container-type: inline-size`; all classes/keyframes/custom properties prefixed `.qw5-` / `--qw5-`. Put `lossAt(p)` and `TAG_CHECK = [0.223, 1.609, 2.996]` (correct index 1) in `parts.tsx`; import `CANONICAL`, `softmaxAt` from `../../data`; compute `PIN_P = Number(softmaxAt(1)[0].toFixed(6))` and `PIN_LOSS = -Math.log(softmaxAt(1)[0])`. State `p` initial `0.4484`, `pick`, `status`; check state is independent of `p`. Use `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock` with the snippet code + exact output; `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `Sketch` from `../../../components/Doodle`; seeded helpers `roughLine`, `roughEllipse`, `roughRect` from `../../../lib/rough` (stable seeds `qw5-loss-beam`, `qw5-loss-string`, `qw5-loss-tag`, `qw5-loss-pin`, `qw5-loss-stamp`). String length via inline style height with CSS transition only inside `@media (prefers-reduced-motion: no-preference)`. Single hidden `<p role="status" aria-live="polite" aria-atomic="true">`; visible feedback outside it. Container queries at 480/350/280 per Visual composition; reset button `type="button"`; tags `type="button"` with `aria-label`.

---

## 5.1 — Backprop · "Blame rides the bias home."

**Intro (one line, shown under the title):** Blame flows back from softmax through the output head and into each Q, K and V bias, summed over every token.

**Snippet:** S5.1 — bias and weight gradients (`5.1_bias_grad.py`)

```python
import numpy as np

x = np.array([[1.0, 2.0], [0.5, -1.0], [2.0, 0.5]])  # 3 tokens, 2 numbers
dq = np.array([[0.5, -0.25], [0.5, -0.25], [0.5, -0.25]])  # blame arriving at q
dW = x.T @ dq                                        # weight gradient needs x
db = dq.sum(axis=0)                                  # bias sums blame over tokens
print("dL/dbq:", np.round(db, 3).tolist(), "| dL/dWq shape:", dW.shape)
print("bias grad ignores x:", bool(np.allclose(db, dq.sum(axis=0))))
print("7B bias params per layer:", 3584 + 512 + 512)
```

**Snippet output (exact):**

```text
dL/dbq: [1.5, -0.75] | dL/dWq shape: (2, 2)
bias grad ignores x: True
7B bias params per layer: 4608
```

**Prose (≤ 110 words):** Blame leaves the logits as p minus one-hot and travels back down the output head. At a bias there is no input to multiply: every token's arriving blame piles into one tray, so the bias gradient is the sum of the dq rows. The weight tray needs the input too: dW = xᵀdq. One token gives one row; a fourth token stacks a fourth row into both trays. Blame collects at Q, K and V alike. Next: how far does a step move each weight? (85 words)

**Primary interaction:**
Closing-time blame alley: a return string runs left from the lit counter at the right into three stall fronts on the ground — `Q`, `K`, `V`. Small red paper blame lanterns slide along the string toward the stalls. At each stall two shallow trays wait: a `bias tray` and a `weight tray`. The Q stall's trays are live; the K and V stalls keep their tray lids chalked with the same rules so the learner sees the same sum runs at each bias. A token-count stepper adds rows to the Q trays.
- **State:** `tokens` (integer `1…4`, initial `1`), `pick` (`"one" | "three" | "two" | null`, initial `null`), `status` (string).
- **Constants in `parts.tsx`:** `X_ROWS = [[1, 2], [0.5, −1], [2, 0.5], [1, 2]]` (the fourth token repeats row 0, a repeated token), `DQ = [0.5, −0.25]`. Derived `traysAt(n)`: `biasGrad = [0.5 * n, −0.25 * n]`; column sums `S0 = sum of first n x row first entries`, `S1 = sum of second entries`; `dW = [[S0 * 0.5, S0 * −0.25], [S1 * 0.5, S1 * −0.25]]`. Formats: tray values 3dp; 7B tally integers with separators.
- **Controls & labels:**
  - Counter at right: small chalk label `counter · loss`; a little blame slip reads `dlogits = p − one-hot`; string label `blame ←` in marker-red along the taut string.
  - Blame lanterns: red paper lanterns on the string, one per `CANONICAL.grad` entry (six; driven by `CANONICAL.grad.length`), gliding left from the counter to the stalls.
  - Stalls: three low wooden boards labelled `Q`, `K`, `V`. Each carries two trays labelled `bias tray` and `weight tray`. Q tray fronts chalk `Σ dq rows` and `xᵀdq`; its live readouts: bias tray `dL/dbq = [0.500, −0.250]` (live, 3dp), weight tray `dL/dWq = [[0.500, −0.250], [1.000, −0.500]]` with a small shape tag `(2, 2)` (live). K and V tray lids chalk `Σ dk rows` / `xᵀdk` and `Σ dv rows` / `xᵀdv` (closed lids, no live numbers) with label `same sum at Q, K, V`.
  - Stepper row on open paper: native button `−` (aria-label `one fewer token`), readout `tokens 1` (live integer), native button `+` (aria-label `one more token`), dotted pips for 1–4; reset button `Reset to one token` (≥ 44px tall). `−` disabled at 1, `+` disabled at 4. Beside it chalk notes: `x rows: [1, 2] · [0.5, −1] · [2, 0.5] · [1, 2]` and `dq: [0.5, −0.25] each`.
  - Alley-wall tally at the far left: `7B bias numbers per layer 4,608` with sub-line `3,584 Q · 512 K · 512 V` (from `QWEN25_7B` fields, formatted with `fmt`).
- **Check interaction:** three small tray lids on the cobbles in the foreground (see Check) — each native button.
- **Keyboard/tap & aria:** stepper `−`/`+`, reset, and the three check lids are native buttons; check lids carry `aria-label` with their vector and `aria-pressed={pick === id}` for the lifted lid. Single hidden polite status region: on any stepper change or reset announce `tokens {n}, dL/dbq [{bias values toFixed(3)}]` (e.g. `tokens 2, dL/dbq [1.000, −0.500]`); on a check press announce feedback + reveal. Visible readouts are plain text outside the live region.
- **Motion:** on load with motion allowed, blame lanterns glide from the counter along the string to the stalls in a 420ms stagger (80ms apart), once; on stepper change the added blame lantern makes one 320ms pass. No loop. Tray numbers swap instantly.
- **Reduced-motion static pose:** `tokens = 1`, Q trays show `dL/dbq = [0.500, −0.250]` and `dL/dWq = [[0.500, −0.250], [1.000, −0.500]]`, shape tag `(2, 2)`, blame lanterns parked at the three stalls, lit counter and all labels drawn, check lids closed; every change snaps with no glide.

**Visual composition:**
Open dusk alley drawn on notebook paper; no outer panel, no framed cards.
- **608px:** top two-thirds is the alley: pencil cross-hatched dusk (ink wash + hatching, no new colours). Right end (x 496–600) is the low counter with one lit paper lantern on a hook and its yellow highlight pool; a tiny slip `dlogits = p − one-hot`. A taut return string runs from x 496 down/across to x 20, sagging to y≈120; six small red paper lanterns sit along it; the red chalk arrow `blame ←` is on the string. Bottom third: three stall boards side by side — Q (x 16–196), K (x 210–390), V (x 404–584). Each board holds two shallow trays (bias on the left, weight on the right). Q's trays carry live chalk numbers; K/V lids carry only their formulas. Left wall chalk tally `7B bias numbers per layer 4,608` / `3,584 Q · 512 K · 512 V`. Under the boards on open paper: stepper row, x/dq notes, reset. Below that: the check prompt and three foreground tray lids in one row (each ~150 × 56px).
- **480px:** alley shrinks to 480px; counter 96px wide; string spans to x 12; stall boards ~146px each; Q weight-tray matrix wraps onto two lines at 11px; stepper row and notes full width; three check lids ~140px each.
- **350px:** counter 64px wide at right; string becomes a short dashed diagonal to three stall columns of ~104px each; in each column the two trays stack vertically; Q values at 10.5px monospace; K/V lids become simple 2-line label cards (still tray-lidded); stepper full width (44px buttons); x/dq chalk notes wrap to two lines at 10px; three check lids across at ~104 × 56px.
- **280px:** counter becomes a 44px lantern glyph at top-right; string becomes a vertical dotted drop down the right edge with three parked lanterns; stalls stack vertically as three compact rows: Q board (two trays side by side, 10px values), K row, V row (single-line lids with `bias`/`weight` formulas); chalk notes 9.5px; stepper full width with 44px buttons; reset full width 44px; check lids stack as three full-width rows 280 × 48px. No sideways overflow; CodeBlock scrolls only.

**Check:**
Format: **lift-the-tray-lid** on three shallow lids lying on the alley cobbles in the foreground — small rectangular lids with brass ring handles, not a quiz panel. Fixed check: three identical dq rows, independent of the `tokens` stepper.
- **Prompt (body font, above the lids):** `Lift the tray lid that shows bq's gradient after three identical dq rows [0.5, −0.25].`
- **Options in order (each a native `<button>`, min 104 × 52px, aria-label `Tray lid with [0.5, −0.25]: lift if this is bq's gradient`, etc.):**
  1. `[0.5, −0.25]` — miss. Hand-written pencil nudge inside the lifted lip / below: `That is one token's row; three identical dq rows sum to three times as much.`
  2. `[1.5, −0.75]` — **correct**. Lid lifts fully (drawn hinge, static pose) with a mint hand-drawn tick stamp and the word `right`; hit sentence in body font: `Right: three rows of [0.5, −0.25] sum to [1.5, −0.75]; the bias tray ignores x.`
  3. `[1.0, −0.5]` — miss. Hand-written pencil nudge: `That is the sum for two rows; the check has three.`
- **Reveal (body font, shown after either):** `dL/dbq = [0.5, −0.25] + [0.5, −0.25] + [0.5, −0.25] = [1.5, −0.75].`
- **Behaviour:** a miss shows the pencil nudge and reveal; the wrong lid gets no mark, no red X, no colour signal, and all three lids stay enabled. A hit lifts the lid with the mint tick/stamp and hit sentence. Re-picking retries freely.
- **Keyboard/tap:** lids are native buttons in DOM order `[0.5, −0.25]`, `[1.5, −0.75]`, `[1.0, −0.5]`; Enter/Space lift. On a miss focus stays on the chosen lid; on a hit focus may move to the reveal. Mint tick is drawn SVG paired with the word `right`, not colour alone.
- **Live region:** the chapter's single polite status region announces, on each check press, the nudge or hit sentence followed by the reveal sentence.

**Numbers:**
- Canonical gradient at the counter (`CANONICAL.grad`, 3dp): `[-0.552, 0.246, 0.149, 0.082, 0.050, 0.025]`; its length sets the six blame lanterns. Tiny/7B bias facts from `QWEN25_7B`: `biasQ 3,584`, `biasK 512`, `biasV 512`, `biasLayer 4,608` per layer (biases only on Q/K/V).
- Anchor (BRIEF § 5.1; snippet): `x = [[1.0, 2.0], [0.5, −1.0], [2.0, 0.5]]`; three identical `dq` rows `[0.5, −0.25]`; `dL/dbq = [1.5, −0.75]`; `dL/dWq` shape `(2, 2)`; the bias gradient is `dq.sum(axis=0)` and ignores `x`.
- Stepper live table, verified with NumPy from the anchor rows (fourth row repeats row 0 `[1, 2]`; no new input digits):
  - `tokens = 1`: bias `[0.500, −0.250]`; weight `[[0.500, −0.250], [1.000, −0.500]]`.
  - `tokens = 2`: bias `[1.000, −0.500]`; weight `[[0.750, −0.375], [0.500, −0.250]]`.
  - `tokens = 3`: bias `[1.500, −0.750]`; weight `[[1.750, −0.875], [0.750, −0.375]]`.
  - `tokens = 4`: bias `[2.000, −1.000]`; weight `[[2.250, −1.125], [1.750, −0.875]]`.
- Check options fixed: `[0.5, −0.25]`, `[1.5, −0.75]` (correct), `[1.0, −0.5]`; values from BRIEF § 5.1 anchor.
- Snippet stdout is the exact block above.

**Hand-drawn details:**
1. One lit paper lantern on a hook at the right-hand counter, its yellow highlight pool touching the first red blame lantern; pencil cross-hatching darkens the dusk behind the stalls (no new colour).
2. Chalk formulas on the tray fronts: `Σ dq rows` on the bias tray and `xᵀdq` on the weight tray; small brass ring handles on the check lids.
3. A red crayon dashed travel line with arrowheads along the string pointing left, labelled `blame ←`; a tiny pencil bracket around the repeated `[1, 2]` row on the chalk `x rows` note.
4. A mint drawn tick stamp and the word `right` inside the lifted check lid; the reveal line carries a pencil bracket around the three `[0.5, −0.25]` rows.

**Avoid:**
Do not look like GPT-2 5.1's reverse returns conveyor, receipts or serrated slips; not Llama 3 5.1's valve wall, spoked handwheels or pressure dials; not Gemma's hinged reverse-heat tabs; no pipes, hoses, plugboards, patch bays or radios. Keep clear of 5.0's price-tag string (this string carries red lanterns, not a hanging price tag or probability slider), 5.3's bulb wire (no bulbs or loss curve), 3.1's brass scales and 3.2's abacus rods. Do not say the bias gradient needs `x` (the bias tray ignores `x`; the weight tray uses `xᵀdq`). Do not imply the stepper changes the fixed check. Do not render a bordered quiz panel or box-inside-box; no red X, no "Wrong".

**Implementation hints:**
File `src/qwen/chapters/lesson5/Ch5_1Backprop.tsx`; `import "./lesson.css"`; root `div.qw5-bp` with `container-type: inline-size`; prefix every class/keyframe/custom property `.qw5-` / `--qw5-`. In `parts.tsx`: `X_ROWS`, `DQ`, `traysAt(tokens)`; check constants fixed `[[0.5, −0.25], [1.5, −0.75], [1.0, −0.5]]`, correct index 1, never read from stepper. Import `CANONICAL`, `QWEN25_7B`, `fmt` from `../../data`; drive blame-lantern count from `CANONICAL.grad.length` and the wall tally from `QWEN25_7B.biasQ/K/V/biasLayer` with `fmt`. Use `CodeBlock` from `../../../gpt2/kit/CodeBlock` with exact code + output; `MarginNote`, `Py`, `ShapeTag` from `../../../gpt2/kit/ui`; `Sketch` from `../../../components/Doodle`; seeded `roughLine`, `roughRect`, `roughEllipse` from `../../../lib/rough` with stable seeds (`qw5-bp-string`, `qw5-bp-lantern-${i}`, `qw5-bp-tray-${id}`, `qw5-bp-lid-${id}`, `qw5-bp-stamp`). State `tokens` (1), `pick`, `status`; `setTokens(t => Math.min(4, Math.max(1, t + 1)))`; buttons `type="button"`, disabled at bounds, aria-labels as specified. Check lid buttons use `aria-pressed={pick === id}`; CSS transitions/glides only inside `@media (prefers-reduced-motion: no-preference)` and instant switching for tray numbers. One hidden `<p role="status" aria-live="polite" aria-atomic="true">`; visible text outside it. Container queries 480/350/280; no RoughBox wrapper needed (alley is open drawing); check lids ≥ 44px tall.

---

## 5.2 — AdamW · "Two ledgers, one recipe."

**Intro (one line, shown under the title):** The lab's warmup-and-cosine schedule drives AdamW while two running ledgers steer each weight, over 700 steps.

**Snippet:** S5.2 — one AdamW step (`5.2_adamw.py`)

```python
import numpy as np

def adamw(w, grad, lr=0.1, wd=0.01, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = (1 - b1) * grad                         # step 1: moments start at zero
    v = (1 - b2) * grad**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)

w = np.array([0.50, 0.50]); g = np.array([0.80, 0.20])
after = adamw(w, g)
print("before:", w.tolist(), "-> after:", after.round(4).tolist())
print("two different grads, same step:", bool(np.allclose(after[0], after[1])))
```

**Snippet output (exact):**

```text
before: [0.5, 0.5] -> after: [0.3995, 0.3995]
two different grads, same step: True
```

**Prose (≤ 110 words):** AdamW keeps two running ledgers per weight: m tracks the slope's momentum, v tracks its squared size. Fresh ledgers start empty, so at the first step bias correction turns m and v into plain grad and grad squared. The step subtracts lr times the ledgers' ratio, plus the decay term wd·w. With fresh ledgers the ratio is one for any positive gradient, so 0.80 and 0.20 land on the same weight. The clipped card is the lab's own recipe for the full run: 700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999. Next: press play on the real run. (103 words)

**Primary interaction:**
Two small slate ledgers labelled `m` and `v` hang on chains from a beam beside the stall counter; four sliders set `w`, `grad`, `lr` and `wd`; pressing `Step once` writes one fresh-ledger AdamW step onto both slates and the counter slate. A clipped paper recipe card carries the lab's own full-run schedule.
- **State:** `w` (0.50), `grad` (0.80), `lr` (0.10), `wd` (0.01) — all numbers; `stepped` (boolean, initial `true`), `pick` (`"0.4995" | "0.3995" | "0.3915" | null`, initial `null`), `status`.
- **Derived (pure helper `adamwStep(w, grad, lr, wd)` in `parts.tsx`, with `b1 = 0.9`, `b2 = 0.999`, `eps = 1e-8`, `t = 1`):** `m = 0.1 * grad`; `v = 0.001 * grad ** 2`; `mHat = m / 0.1` (= grad); `vHat = v / 0.001` (= grad ** 2); `ratio = mHat / (Math.sqrt(vHat) + 1e-8)`; `nextW = w − lr * (ratio + wd * w)`. Formats: `w` before/after `.toFixed(4)`; `m` `.toFixed(4)`; `v` `.toFixed(6)`; `mHat` `.toFixed(4)`; `vHat` `.toFixed(4)`.
- **Ledger slates:** left slate heading `m`; when stepped: line `m 0.0800` (live `m.toFixed(4)`), line `m̂ 0.8000` (live `mHat.toFixed(4)`); when unstepped: `m —` and `m̂ —`. Right slate heading `v`; when stepped: `v 0.000640` (live `v.toFixed(6)`), `v̂ 0.6400` (live `vHat.toFixed(4)`); when unstepped: `v —` and `v̂ —`.
- **Counter slate (under the ledgers):** formula line `w ← w − lr·(m̂/(√v̂ + eps) + wd·w)`; when stepped, result line `w 0.5000 → 0.3995` (live, 4dp); when unstepped, line `fresh ledgers · press Step once`.
- **Sliders (shared `Slider`, all native ranges, stacked in a 2 × 2 grid at 608px):**
  - `id="qw5-adamw-w"`, label `w`, min `0.00`, max `1.00`, step `0.01`, default `0.50`, readout `w 0.50` (`toFixed(2)`), end labels `0.00` / `1.00`.
  - `id="qw5-adamw-grad"`, label `grad`, min `0.00`, max `1.00`, step `0.01`, default `0.80`, readout `grad 0.80`, end labels `0.00` / `1.00`.
  - `id="qw5-adamw-lr"`, label `lr`, min `0.01`, max `0.20`, step `0.01`, default `0.10`, readout `lr 0.10`, end labels `0.01` / `0.20`.
  - `id="qw5-adamw-wd"`, label `wd`, min `0.00`, max `0.10`, step `0.01`, default `0.01`, readout `wd 0.01`, end labels `0.00` / `0.10`.
- **Buttons (native, ≥ 44px tall):** `Step once` sets `stepped = true`; `Reset` (aria-label `Reset sliders and ledgers`) restores `w 0.50, grad 0.80, lr 0.10, wd 0.01`, `stepped = true`. Changing any slider sets `stepped = false` so the ledgers wipe to `—` and the counter slate reads `fresh ledgers · press Step once`; `Step once` is the only control that writes the result again.
- **Recipe card (paper slip with a brass bulldog clip, slightly tilted, right of the ledgers):** heading `the lab's own recipe`; line 1 `700 steps · warmup 40 · peak 3e-3`; line 2 `cosine to 10% · wd 0.01 · β 0.9/0.999`; line 3 `eps 1e-8`. It is a static label, not tied to the sliders.
- **Check interaction:** three small chalk tablets on a rail under the sliders (see Check), each a native button.
- **Keyboard/tap & aria:** sliders are native range inputs with `aria-valuetext` equal to their readout (e.g. `w 0.50`); `Step once`, `Reset`, and the three chalk tablets are native buttons; tab order: sliders → Step once → Reset → check tablets. Single hidden polite status region: on `Step once` announce `one step: w {w.toFixed(4)} to {nextW.toFixed(4)}, m-hat {mHat.toFixed(4)}, v-hat {vHat.toFixed(4)}` (e.g. `one step: w 0.5000 to 0.3995, m-hat 0.8000, v-hat 0.6400`); on reset announce `reset: w 0.5000 to 0.3995` (at defaults); on slider release (native `change`) announce `fresh ledgers: w …, grad …, lr …, wd …`; on a check press announce that feedback + reveal. Visible text sits outside the region.
- **Motion:** on first view with motion allowed the recipe card clips in 200ms; on `Step once` the chalk numbers fade/write in 220ms and the slates settle 160ms; no loop and no swinging boards. On slider change the wipe is instant.
- **Reduced-motion static pose:** defaults `w 0.50`, `grad 0.80`, `lr 0.10`, `wd 0.01`, `stepped = true`; slates read `m 0.0800`, `m̂ 0.8000`, `v 0.000640`, `v̂ 0.6400`; counter slate `w 0.5000 → 0.3995`; recipe card complete; check unanswered; every change snaps instantly.

**Visual composition:**
Stall counter at night on notebook paper; no outer panel, no box-inside-box.
- **608px:** a wooden beam spans the top at 608px. Two slates hang on short chains: `m` slate (x 28–152) and `v` slate (x 168–292), each ~124 × 136px, dark ink-filled with paper-coloured chalk writing and a rough chalk tray rail at the bottom. Right (x 328–584): the paper recipe card ~236 × 148px, clipped by a drawn brass bulldog clip at its top edge, tilted 1.5°, ruled lines, handwritten heading + three monospace lines. Below the beam: a long counter slab; the counter slate sits left of centre (x 28–380) with the update formula and result line at 14px monospace; `Step once` and `Reset` buttons sit to its right and below (each ≥ 120 × 44px). Under the counter on open paper: four sliders in a 2 × 2 grid (each 288px wide with label, readout, end labels). Below the sliders: the check prompt and three chalk tablets in one row (~180 × 52px each) on a pencil rail. No frames inside frames.
- **480px:** slates shrink to ~104 × 124px; recipe card ~176 × 148px at right; counter slate full width below; `Step once`/`Reset` in one row; sliders 2 × 2 at 216px each; check tablets ~140 × 52px.
- **350px:** slates two across (~160 × 116px) at top; recipe card full width below the slates (~350 × 94px) with lines wrapping to 3 lines at 11px monospace; counter slate full width; `Step once` + `Reset` row; sliders stacked full width (four rows, ≥ 44px hit rows); check tablets three across ~104 × 52px.
- **280px:** slates two across (~132 × 104px) with 11px chalk; recipe card full width (~280 × 104px) with heading and 3 lines at 9.5px monospace; counter slate full width with formula wrapping to two lines; `Step once` full width 44px, `Reset` full width 44px beneath; sliders stacked full width; check tablets three across (~86 × 48px) at 12px. No sideways overflow; only CodeBlock can scroll.

**Check:**
Format: **three chalk values on a pencil rail** under the sliders — small dark chalk tablets with paper-coloured chalk numbers, not a quiz panel. Fixed: `w = 0.50`, `grad = 0.80`, `lr = 0.10`, `wd = 0.01`, fresh ledgers; independent of the sliders.
- **Prompt (body font, above the tablets):** `Tap the chalk value of w after one step with w = 0.50, grad = 0.80, lr = 0.10, wd = 0.01, fresh ledgers.`
- **Options in order (each a native `<button>`, min 86 × 48px, aria-label `Chalk value 0.4995: tap if this is w after one step`, etc.):**
  1. `0.4995` — miss. Hand-written pencil nudge: `That keeps only the decay; the adaptive step also takes lr.`
  2. `0.3995` — **correct**. Mint hand-drawn tick stamp and the word `right` beside the chalk number; hit sentence in body font: `Right: fresh ledgers make m̂/(√v̂ + eps) = 1, so 0.50 − 0.10 × (1 + 0.01 × 0.50) = 0.3995.`
  3. `0.3915` — miss. Hand-written pencil nudge: `That takes too much: the adaptive step is 0.10 and the decay is only 0.0005.`
- **Reveal (body font, shown below the tablets after either):** `w ← w − lr × (m̂ / (√v̂ + eps) + wd × w) = 0.50 − 0.10 × (1 + 0.005) = 0.3995.`
- **Behaviour:** a miss shows the pencil nudge and reveal; the wrong tablet gets no mark, no red X, no colour signal; all tablets stay enabled. A hit adds the mint tick + word stamp and the hit sentence. Re-picking retries freely.
- **Keyboard/tap:** tablets are native buttons in DOM order `0.4995`, `0.3995`, `0.3915`; Tab-reachable, Enter/Space activate. On a miss focus stays on the chosen tablet; on a hit focus may move to the reveal. Mint tick is drawn SVG plus visible `right` text, never colour alone.
- **Live region:** the chapter's single polite status region announces, on each check press, the nudge or hit sentence followed by the reveal sentence.

**Numbers:**
- Snippet stdout is the exact block above.
- One fresh-ledger step at defaults (`w 0.50`, `grad 0.80`, `lr 0.10`, `wd 0.01`, `b1 0.9`, `b2 0.999`, `eps 1e-8`, `t 1`): `m = 0.0800`, `v = 0.000640`, `m̂ = 0.8000`, `v̂ = 0.6400`, `ratio = 0.8/(0.8 + 1e-8) = 1` (to displayed precision), `wd × w = 0.005`, `lr × (1 + 0.005) = 0.1005`, `w' = 0.5000 − 0.1005 = 0.3995` (raw `0.39950000125`, `.toFixed(4)` → `0.3995`).
- Same fresh step with `grad = 0.20`: `m = 0.0200`, `v = 0.000040`, `m̂ = 0.2000`, `v̂ = 0.0400`, ratio `1`, `w' = 0.3995` (snippet confirms both gradients land on the same weight). With `grad = 0.00`: `m = 0`, `v = 0`, `ratio = 0`, `w' = 0.50 − 0.10 × 0.005 = 0.4995`. Edge state `w = 1.00, grad = 0.80, lr = 0.20, wd = 0.10`: `w' = 0.7800`.
- Slider defaults and ranges as listed in Primary interaction; all values verified in Python. Check options fixed: `0.4995`, `0.3995` (correct), `0.3915`; answer from BRIEF § 5.2 anchor.
- **The lab's own recipe** (BRIEF training-run canon; shown on the clipped card only, labelled `the lab's own recipe`): **700 steps**, warmup **40** steps, peak LR **3e-3**, cosine decay to **10%** of peak (floor 3e-4), `wd 0.01`, `β 0.9/0.999` (β1 0.9, β2 0.999), `eps 1e-8`. Write **700, never 800**. The sliders' `lr 0.10` is a separate toy one-step demonstration, not the run's peak LR.

**Hand-drawn details:**
1. Two dark slates with chalk dust smudges, rough board outlines and short chains to the beam; a little white-chalk arrow from `m` to `m̂` and from `v` to `v̂`.
2. Brass bulldog clip gripping the recipe card, with a pencil underline beneath `the lab's own recipe` and a chalk bracket beside `700 steps`.
3. Counter slate rule line with a pencil arrow from the `wd·w` term down to `0.0005` at the default step.
4. Chalk tablets on a pencil rail with chalk crumbs; a mint drawn tick stamp and the word `right` beside the chosen value; the reveal line with a pencil bracket around the decay term.

**Avoid:**
Do not reuse GPT-2 5.2's hiker with memo pads, valley plot, alarm clock or desk; not Llama 3 5.2's kiln, ceramic cones, pyrometer or firing curve; not Gemma's flyball governor; no strip chart, curve, hiker or governor. Keep clear of 3.2's abacus rods (these are hanging slate ledgers running an optimizer step, not beaded counting rods), 5.0's price-tag string and 5.3's bulb wire. Do not import Llama 3's AdamW recipe (no β2 0.95, no wd 0.1): this is **the lab's own recipe** with `wd 0.01`, `β 0.9/0.999`, warmup 40, peak 3e-3, cosine to 10%, **700 steps, never 800**. Do not claim the toy one-step slider demo follows the full cosine schedule; the card is the full-run recipe and the sliders are one fresh step at step 1. Do not imply a positive gradient's magnitude changes the first step: with fresh ledgers the ratio is 1 for any positive gradient. Do not show raw `0.39950000125`; format with `.toFixed(4)`. No red X, no "Wrong".

**Implementation hints:**
File `src/qwen/chapters/lesson5/Ch5_2AdamW.tsx`; `import "./lesson.css"`; root `div.qw5-adamw` with `container-type: inline-size`; prefix all classes/keyframes/custom properties `.qw5-` / `--qw5-`. In `parts.tsx`: `LAB_RECIPE = { steps: 700, warmup: 40, peak: 3e-3, floorPct: 10, wd: 0.01, b1: 0.9, b2: 0.999, eps: 1e-8 }`; `adamwStep(w, grad, lr, wd)`; `CHECK_VALUES = ["0.4995", "0.3995", "0.3915"]` correct index 1. State `w`, `grad`, `lr`, `wd` (defaults `0.5, 0.8, 0.1, 0.01`), `stepped` (initial `true`), `pick`, `status`. Slider handlers set their value and `stepped = false`; `Step once` sets `stepped = true`; `Reset` restores defaults and `stepped = true`. Import `CodeBlock` from `../../../gpt2/kit/CodeBlock` with exact code + output; `Slider` from `../../../components/Slider`; `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `Sketch` from `../../../components/Doodle`; seeded `roughLine`, `roughRect`, `roughEllipse` from `../../../lib/rough` (stable seeds `qw5-adamw-slate-m`, `qw5-adamw-slate-v`, `qw5-adamw-card`, `qw5-adamw-clip`, `qw5-adamw-rail`, `qw5-adamw-stamp`). No data import needed (local recipe constants only; never print Llama 3 settings). Single hidden `<p role="status" aria-live="polite" aria-atomic="true">`; visible text outside it. Motion transitions (chalk write / settle) only inside `@media (prefers-reduced-motion: no-preference)`. Container queries 480/350/280; keep every slider and check tablet ≥ 44px tall; check tablet buttons `type="button"` with `aria-label`.

---

## 5.3 — Playback · "A real run, haggled down."

**Intro (one line, shown under the title):** A real Tiny Qwen training run: loss falls, blank slips turn into a night-market sentence.

**Snippet:** S5.3 — reading tinyRun.json (`5.3_train_curve.py`)

```python
import json

run = json.load(open("src/qwen/lab/tinyRun.json"))
print("params:", run["config"]["params"], "| steps:", run["config"]["steps"])
print("loss:", run["loss_steps"][0][1], "->", run["final_loss"])
print("checkpoints:", [(c["step"], c["loss"]) for c in run["checkpoints"]])
print("sample:", run["checkpoints"][-1]["sample"].splitlines()[0])
tok = run["next_token"]
print("top:", repr(tok["candidates"][0]), "p =", round(tok["probs"][0], 6))
```

**Snippet output (exact):**

```text
params: 125504 | steps: 700
loss: 5.513595 -> 0.075409
checkpoints: [(0, 5.513595), (70, 0.592749), (175, 0.112618), (350, 0.093943), (525, 0.082885), (700, 0.075409)]
sample: the lantern merchant opened the stall.
top: ' stall' p = 0.809585
```

**Prose (≤ 110 words):** The stall's wire holds the whole run: each bulb is one point from the lab file, hanging left to right in step order, and each checkpoint pegs a sample slip beneath its knot. Scrub, step back, or press Play to light bulbs up to the playhead. Read every loss straight from the file and print it to two decimals. At the last bulb the counter plaque turns those final odds into bars, so the blank slips become a sentence. That is the whole training loop. (85 words)

**Primary interaction:**
The stall front at night is strung with a sagging wire of small festival bulbs read entirely from `tinyRun.json` (`import tinyRun from "../../lab/tinyRun.json"`). Every entry of `tinyRun.loss_steps` is one bulb; bulbs light up to the playhead. Checkpoint knots peg paper sample slips beneath the wire. At the last bulb the counter plaque opens into next-token bars. All numbers, counts, steps, losses, slip text, candidates and probabilities come from `tinyRun`; the fixed toy batch ticket is the only separate constant.
- **State:** `i` (integer index into `tinyRun.loss_steps`, initial `tinyRun.loss_steps.length − 1`), `playing` (boolean, initial `false`), `pick` (`"e" | "␣" | "l" | null`, initial `null`), `status` (string). `reduced = usePrefersReducedMotion()`.
- **Derived from the file (no run literals in the component):** `points = tinyRun.loss_steps`; `maxLoss = Math.max(...points.map(([, loss]) => loss))`; `firstStep = points[0][0]`; `lastStep = points[points.length − 1][0]`; `cur = points[i]`; `curStep = cur[0]`, `curLoss = cur[1]`. `checkpoints = tinyRun.checkpoints`; for each checkpoint find its bulb index `k` where `points[k][0] === checkpoint.step` (nearest index ≤ step as fallback). A checkpoint slip is filled when `checkpoint.step <= curStep`; otherwise it is a blank slip with faint pencil rules. The next-token plaque is open only when `i === points.length − 1` (the last bulb).
- **Wire, bulbs, knots, playhead:** one bulb per `points` entry hung on a sagging wire: x = `(step − firstStep) / (lastStep − firstStep)` across the wire span; y = `16 + (1 − loss / maxLoss) × 150` px down from the wire box top (high loss high, low loss low, so the curve falls left to right as the run improves; wire sags 10px below the chord). Lit bulbs (`index <= i`) get a yellow highlight halo + solid ink outline; unlit bulbs are pencil outline with a dashed halo. The playhead is a brass clip on the wire at bulb `i` with a hanging tag reading `step {curStep} · loss {curLoss.toFixed(2)}` (step is the integer from the file; every loss label uses `.toFixed(2)`).
- **Stall sign (top-left, from file):** `Tiny Qwen run · {fmt(tinyRun.config.params)} params · {fmt(lastStep)} steps`. A hand arrow along the wire reads `loss falls →`.
- **Checkpoint slips (from file):** one paper slip pegged under each `checkpoints[k]` knot (peg = tiny wooden clothes-peg). Filled slips show header `step {checkpoints[k].step} · loss {checkpoints[k].loss.toFixed(2)}`, then the first 2–3 lines of `checkpoints[k].sample.split("\n")` rendered verbatim in body text, 10–11px, with line breaks preserved. At 350px and below only the active checkpoint slip is shown (latest checkpoint with `step <= curStep`), with all other knots still pegged on the wire and counted by a tag `checkpoint {n} of {checkpoints.length}`; at 608px and 480px all slips hang beneath their knots.
- **Next-token plaque (only at the last bulb):** on the counter at the lower right, a wooden plaque titled `next token`. Before the last bulb its little flap reads `reach the last bulb`; at the last bulb the flap lifts and shows one horizontal bar per `tinyRun.next_token.candidates` entry, width = `probs[j] / Math.max(...probs) × 100%`, label quoted from `candidates[j]` (keep the leading space inside quotes, e.g. `" stall"`), probability label `probs[j].toFixed(3)`. The top bar carries a small hand arrow + the word `top` (not colour alone). A small line above the bars reads `final loss {tinyRun.final_loss.toFixed(2)}` and a small caption below reads `prompt "{tinyRun.prompt}"`.
- **Controls (native, ≥ 44px tall):**
  - `Play` / `Pause` toggle button: when `reduced` is false, pressing Play at the last bulb sets `i = 0` and starts a `setInterval` that advances `i` by 1 every 90ms until the last bulb, then stops and sets `playing = false`; pressing Pause (or Play again while playing) clears the timer and freezes exactly at the current bulb. Clean up the timer on unmount. When `reduced` is true, Play never starts a timer: each press jumps `i` instantly to the next checkpoint's bulb index (and from the last checkpoint wraps to the first checkpoint's index), updating bulbs, slips and plaque at once; `playing` stays false. `aria-label` is `Play` or `Pause`.
  - `Back` and `Step` buttons: jump the playhead to the previous / next checkpoint's bulb index (clamped; disabled at the first / last checkpoint respectively). They work whether playing or paused; pressing either pauses any timer first.
  - Scrubber: native range input `min={0}` `max={points.length − 1}` `step={1}` `value={i}`, label `loss point`, end labels `step {firstStep}` and `step {lastStep}` from the file, `aria-valuetext` = `step {curStep}, loss {curLoss.toFixed(2)}`; moving it pauses Play and sets `i` to the chosen index.
  - `Reset to final` button sets `i = points.length − 1`, `playing = false`.
- **Check interaction:** the fixed toy batch ticket sits below the controls on open paper, separate from the run (see Check).
- **Keyboard/tap & aria:** every control is a native button or range input; Tab order: Play/Pause, Back, Step, scrubber, Reset to final, then check stubs. Single hidden polite status region announces only settled states: `playing` when Play starts; `paused at step {curStep}, loss {curLoss.toFixed(2)}` on pause; `last bulb: step {curStep}, loss {curLoss.toFixed(2)}` when the timer reaches the last bulb; on Back/Step/scrubber release `step {curStep}, loss {curLoss.toFixed(2)}`; under reduced motion on Play `checkpoint step {curStep}, loss {curLoss.toFixed(2)}`; on a check press the check feedback + reveal. Never announce every 90ms tick. Visible readouts are plain text outside the region.
- **Motion:** with motion allowed the timer advances bulb by bulb every 90ms, newly lit bulbs fade their yellow halo in 140ms, the playhead tag slides 100ms, slips fill when crossed, and the plaque flap opens 200ms at the last bulb. No looping glow, no ambient animation. Pausing freezes the exact pose.
- **Reduced-motion static pose:** `i = points.length − 1` (last bulb), all bulbs lit, all slips filled with file text (and the active final slip at narrow widths), last-bulb plaque open with bars, `Reset to final` present, `Play` ready to jump checkpoint tip to tip with no timer or transitions; Back/Step/scrubber work instantly; check unanswered. Every change snaps with no animation.

**Visual composition:**
Open night-market stall front on notebook paper; no outer panel and no box-inside-box.
- **608px:** two bamboo poles at x 20 and x 588 with twine lashings; the wire spans 560px between pegs in a 196px-tall band near the top, sagging slightly. Bulbs are 9px circles spaced along the wire; checkpoint knots are small twine wraps. Under the wire, checkpoint sample slips hang on pegs (each ~86px wide, up to ~110px tall, paper with a torn top edge, 10px body text, up to 3 lines). The playhead brass clip + tag `step … · loss …` rides the wire at the playhead. Top-left stall sign `Tiny Qwen run · … params · … steps` (from file); pen-blue arrow `loss falls →` along the wire. At the lower right, sitting on the counter line, the wooden `next token` plaque ~236 × 150px with horizontal bars (one per candidate from file), probability labels `.toFixed(3)`, small `top` arrow on the leading bar; `final loss …` line above and `prompt "…"` caption below (all from file). Under the wire on open paper: control row (`Play`/`Pause`, `Back`, `Step`, `Reset to final`), then the scrubber full width with end labels `step {firstStep}` / `step {lastStep}`. Below that: the check prompt, the toy batch ticket with 11 byte slots, and three target stubs. The CodeBlock snippet sits below the check per the chapter layout.
- **480px:** wire spans 432px, bulbs 8px; slips ~72px wide, up to 2 lines at 9.5px; plaque ~200 × 140px; controls: `Play`, `Back`, `Step` in one row, `Reset to final` + scrubber beneath; ticket 11 slots at 20px each with 9px index labels; stubs ~120 × 50px.
- **350px:** wire spans 310px, bulbs 7px; slips collapse to the single active checkpoint slip full width (350 × ~96px) under the wire; the other checkpoint knots remain as pegs with small `step …` labels from the file and a `checkpoint {n} of {checkpoints.length}` tag; playhead tag stays; plaque full width with bars ~12px tall and 11px quoted labels; controls three across (`Play`, `Back`, `Step` ≥ 44px) then `Reset to final` + scrubber full width; ticket 11 slots ~26px wide at 11px monospace; stubs 3 across ~104 × 50px.
- **280px:** wire spans 252px, bulbs 6px; active slip 280 × ~104px at 10px body; plaque full width with stacked bar rows (quoted label + `.toFixed(3)` value at 9.5px, bar 8px tall); controls: `Play` full width 44px, then `Back` + `Step` 2 across 44px, `Reset to final` full width 44px, scrubber full width; ticket 11 byte slots fit one row at ~20px each with 8px monospace and 8px index labels; target stubs 3 across ~86 × 48px. No page-level horizontal overflow; only CodeBlock may scroll.

**Check:**
Format: **fixed toy batch ticket** below the playback controls — a paper ticket strip with 11 numbered byte slots, three perforated target stubs under it, and the hand label `toy batch ticket · not the run`. It is a separate constant in the component; it reads nothing from `tinyRun.json` and does not depend on the playhead, the bulb curve, or Play.
- **Toy ticket constant (fixed):** input string `"the lantern"` → bytes `["t","h","e"," ","l","a","n","t","e","r","n"]` shown as `t h e ␣ l a n t e r n` in slots `0…10`; input slot 2 holds `e` and is circled in pencil with label `slot 2`; its next-byte target is slot 3, the space `␣`.
- **Prompt (body font, above the ticket):** `Toy batch ticket: tap the target stub paired with input slot 2.`
- **Options in order (three target stubs, each a native `<button>`, min 86 × 48px, perforated tear line on top, aria-label `Target stub e: tap if this is the next byte after slot 2`, etc.):**
  1. `e` — miss. Hand-written pencil nudge: `e is the current input byte; the target is the byte that comes next.`
  2. `␣` (the space stub) — **correct**. Mint hand-drawn tick stamp and the word `right` on the stub; hit sentence in body font: `Right: slot 2 holds e, so the target is the next byte, the space ␣.`
  3. `l` — miss. Hand-written pencil nudge: `l sits at slot 4; the byte right after slot 2 is the space.`
- **Reveal (body font, shown after either):** `Next-byte targets pair slot k with slot k + 1: slot 2 (e) → slot 3 (␣).`
- **Behaviour:** a miss shows the pencil nudge and reveal; the wrong stub gets no mark, no red X, no colour signal; all three stubs stay enabled. A hit adds the mint tick + word stamp and the hit sentence. Re-picking retries freely; the check is answerable before or after pressing Play.
- **Keyboard/tap:** stubs are native buttons in DOM order `e`, `␣`, `l`; Tab-reachable, Enter/Space activate. On a miss focus stays on the chosen stub; on a hit focus may move to the reveal. Mint tick is drawn SVG paired with visible `right` text, never colour alone.
- **Live region:** the chapter's single polite status region announces the playback settled states listed above and, on each check press, the nudge or hit sentence followed by the reveal sentence.

**Numbers:**
All run values are read at build time from `src/qwen/lab/tinyRun.json`; no run number is copied into the component or copy. Field rules:
- `tinyRun.config.params` → `fmt(...)` for the stall sign; step span `lastStep = points[points.length − 1][0]` → `fmt(lastStep)` for the sign (derived from required `loss_steps`, not optional `config.steps`). (Use `fmt` for integer counts only.)
- `tinyRun.loss_steps[step, loss]` → bulb count = `loss_steps.length`; x and y from the pair; vertical scale `maxLoss = Math.max(...loss_steps.map(([, loss]) => loss))`; every displayed loss uses `loss.toFixed(2)`.
- `tinyRun.checkpoints[k]` → knot and slip count = `checkpoints.length`; knot point found by matching `checkpoints[k].step` to a `loss_steps` step; slip header step = `checkpoints[k].step` (integer from file), loss = `checkpoints[k].loss.toFixed(2)`; slip body lines = `checkpoints[k].sample.split("\n").slice(0, 3)`, rendered verbatim.
- `tinyRun.final_loss` → `final_loss.toFixed(2)` on the last-bulb readout.
- `tinyRun.next_token.candidates[j]`, `tinyRun.next_token.probs[j]` → bar count = `candidates.length`; bar width = `probs[j] / Math.max(...probs) × 100%`; quoted label `"${candidates[j]}"` keeps the leading space; probability label `probs[j].toFixed(3)`; top bar marked by the word `top` + arrow. `.toFixed(3)` is used only for next-token probabilities, never for losses.
- `tinyRun.prompt` → plaque caption `prompt "${tinyRun.prompt}"`.
- Check constant (independent of the JSON and playhead): input `"the lantern"`, 11 byte slots `0…10`, slot 2 = `e`, target slot 3 = `␣`; stubs in order `["e", "␣", "l"]`, correct index 1.
- The snippet stdout above is the exact tested block from the pack; it is the only place literal run values are printed in this blueprint.

**Hand-drawn details:**
1. Two bamboo poles with twine lashings and a pencil shadow under the sagging bulb wire; unlit bulbs are dashed pencil circles, lit bulbs gain a yellow highlight halo and solid outline (shape + fill, not colour alone).
2. Checkpoint knots with tiny wooden clothes-pegs pinning the sample slips; each filled slip has a hand-ruled header line `step … · loss …` and small body text from the file.
3. The playhead brass clip with a hanging paper tag; a pen-blue pencil arrow along the wire labelled `loss falls →`; the `next token` plaque has drawn horizontal chalk bars and a small arrow + `top` at the leading bar.
4. On the toy ticket, a pencil ring around input slot 2 with `slot 2`, perforation dots on the three stubs, and a mint drawn tick stamp plus the word `right` on the space stub; a hand-written label `toy batch ticket · not the run` taped above the ticket.

**Avoid:**
Do not reuse GPT-2 5.3's tape recorder, reels or paper tape; not Llama 3 5.3's barograph, paper roll, pen arm or chart needle; not Gemma's etched panes, drying rack or frames; no recorder, reels, paper roll, barograph, panes or rack. Keep clear of 5.0's hanging price tag, 5.1's red blame lanterns on the alley string, and 5.2's hanging chalk ledgers — this wire carries festival bulbs and pegged sample slips. Do not hardcode any run value, count, step, loss, sample text, candidate or probability in the component or copy — read everything from `tinyRun` fields and use `fmt` for integers, `.toFixed(2)` for every loss label, `.toFixed(3)` only for next-token probabilities. Do not let the toy batch-ticket check read the JSON, the playhead, the curve or the tile counts; it is its own fixed constant. Do not start a timer when `usePrefersReducedMotion()` is true (Play jumps checkpoint tip to tip); do not use `Math.random()`. No red X, no "Wrong".

**Implementation hints:**
File `src/qwen/chapters/lesson5/Ch5_3Playback.tsx`; `import "./lesson.css"`; root `div.qw5-playback` with `container-type: inline-size`; prefix all classes/keyframes/custom properties `.qw5-` / `--qw5-`. Import `tinyRun` from `../../lab/tinyRun.json` (this chapter only) and `fmt` from `../../data`; `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `Sketch` from `../../../components/Doodle`; seeded `roughLine`, `roughEllipse`, `roughRect` from `../../../lib/rough` (stable seeds `qw5-playback-wire`, `qw5-playback-bulb-${idx}`, `qw5-playback-slip-${k}`, `qw5-playback-plaque`, `qw5-playback-stub-${id}`, `qw5-playback-stamp`). In `parts.tsx`: `points = tinyRun.loss_steps`, `checkpoints = tinyRun.checkpoints`, `maxLoss`, checkpoint→point-index map, `checkpointIndexAtOrBefore(step)`, `activeCheckpointFor(step)`, `nextCheckpointIndex(i)`, `prevCheckpointIndex(i)`; all derived from imported data. Check constants: `TOY_INPUT = "the lantern"`, `TOY_BYTES = [...TOY_INPUT].map(c => c === " " ? "␣" : c)`, `TOY_TARGETS = ["e", "␣", "l"]`, correct index 1 — no JSON dependency. State `i = points.length − 1`, `playing = false`, `pick`, `status`; `useEffect` owns the 90ms `setInterval` only when `playing && !reduced`, clearing on pause/unmount and stopping at the last index. Under reduced motion, Play handler jumps to next checkpoint index (wrapping from last checkpoint to first) without changing `playing`. Back/Step clamp to checkpoint indices; scrubber sets `i` and pauses. Every loss label in JSX is `Number(loss).toFixed(2)`; next-token probability labels use `.toFixed(3)`; params/steps use `fmt`. Render `sample.split("\n").slice(0, 3)` as separate lines with `whiteSpace: "pre-wrap"`. Slip collapse at 350px uses container queries plus `activeCheckpointFor`; no page overflow. CSS transitions/animations only inside `@media (prefers-reduced-motion: no-preference)`; no ambient loops. Single hidden `<p role="status" aria-live="polite" aria-atomic="true">`; visible text outside it; never announce timer ticks.
