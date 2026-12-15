# Lesson 4 — The transformer block  (tab: "Block")

**Promise:** A small nonlinear brain, a shortcut around it, and a head tied to the dictionary.

**Story:** Attention only mixes rows it already has; it is a weighted average, not yet a thinker. So a block adds a small brain — an MLP with a soft switch, GELU — that lets each token chew on what it just read, and wraps both workshops in pre-LayerNorm and residual bypass belts so a twelve-layer stack keeps its signal instead of replacing its page at every stop. Once the block is closed, we stack it (two drawers for Tiny GPT-2, twelve for GPT-2 small), polish the last row once with `ln_f`, and tie the output head to `wte` so guessing the next token is just a dot product with the dictionary the model already owns. The lesson ends with the whole forward pass running on one prompt, station by station, from five token ids to six next-token probabilities.

**Visual world:** The notebook's workshop floor and control room. A dimmer rack of 256 tiny organ-pipe switches (4.0), a cream postcard riding pen-blue bypass conveyor belts around two open workshops with brass ruler gates (4.1), a chest of drawers whose top plate is `ln_f` feeding a voting booth of `wte` index cards (4.2), and a snake-shaped control-room track of eight station plates with luggage-tag shape labels, status lamps and a top-5 bar strip (4.3). Recurring props: masking tape, torn graph-paper slips, torn luggage tags, brass levers, a pencil, highlight-yellow swipes. Palette: paper `#FBF7EE`, paper-2 `#F4EEE0`, ink `#23201C`, pencil `#6E675E`, pen-blue `#2F5D8C` for belts/arrows/readouts, marker-red `#C8462F` for ReLU, leaks, cuts and switches, highlight `#F6D64A` for selected values and bars, mint `#BFE3C6` for confirmed stamps and done lamps. No outer cards or box-in-box panels; everything sits on the sheet.

**Code thread:** `gpt2/lesson4/gelu.py` (`gelu`, MLP funnel), `block.py` (`ln`, compact `attn`, `block` with two residual adds), `norms.py` (the 12-layer residual experiment, generator for the chart data), `head.py` (`ln_f`, `logits = x @ wte.T`, tied/untied parameter totals), `rows.py` (the six booth rows), `gpt.py` (`gpt_forward`, `softmax`, full forward pass). Carried forward: `wte, wpe, c_attn, c_proj, c_fc, ln_1, ln_2, ln_f`, shapes `ids (B, T)`, `x (B, T, C)`, `q/k/v (B, T, C)`, `scores (B, nh, T, T)`, `logits (B, T, vocab)`. Lesson 3.3's multi-head attention is folded into `gpt.py`; Lesson 2.3's residual idea becomes the bypass belts; Lesson 5 takes over from the canonical probability table.

**Real result by the end:** a complete, runnable NumPy forward pass for Tiny GPT-2 — `gpt_forward(ids, P)` returns `(1, 5, 256)` logits from `(1, 5)` ids — plus the canonical next-token table for `"the cat sat on the"` (logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]` → probs `[0.428, 0.235, 0.157, 0.096, 0.058, 0.026]`), tied-head parameter counts (120,576 tiny; 124,439,808 GPT-2 small), and the ability to explain every station of the pass.

---

## 4.0 — GELU · "A softer switch."

- **Intro (one line, shown under the title):** Each token widens to 256 numbers, passes through a soft gate, and narrows back.

- **Why this, now:** Attention hands each token a weighted blend of rows it already had; it can mix, but it cannot bend or gate a number. Before we wrap the block together, the token needs a small nonlinear brain of its own — and the switch inside it is GELU, not a hard ReLU.

- **Main visual:** Stage 608px wide, ~390px tall, open on the notebook page (no outer card).
  - **Left column (290px): a taped graph-paper slip** (torn edges, two pieces of masking tape at the top corners, 290×230px; this is the chapter's one paper panel) with the heading **"A softer switch."** in Caveat. Inside: axes `x` from −3 to 3 and `y` from −0.5 to 3.2, faint hand-ruled grid. Two curves share the same axes: **ReLU**, dashed marker-red, flat along y = 0 for x < 0 then a straight 45° line; **GELU**, solid ink (3px), the S-curve that dips below zero on the left, bottoms out at (−0.75, −0.17), and hugs the ReLU line for x > 1. A brass dimmer knob sits at the active `x`, with two pencil guide lines to the curve points; a filled ink dot rides GELU and an open red dot rides ReLU, vertically aligned. Two taped readout tags sit in the slip's right margin: `GELU(x) = −0.159` (ink) and `ReLU(x) = 0.000` (marker-red), live to three decimals. A small bracket marks the dip labelled **"leak: −0.17 at x ≈ −0.75"**. Below the slip: a hand-drawn ruler slider labelled `x`, from −3 to 3, step 0.05, with a live value tag (`x = −1.00`).
  - **Right column (300px): the MLP funnel and 256-dimmer bank.** A fan of 64 thin pipe ticks on the left labelled **"64 in"** widens into the bank; the bank is a **16 × 16 grid of 256 dimmer switches** (14px cells, 2px gaps, 254px square, drawn directly on the page, no frame) labelled **"256 neurons"** above and **"each dimmer = one neuron's GELU output"** beneath. Each dimmer is a tiny bulb-fader: fill brightness encodes `max(GELU(z), 0)` scaled to the bank max 2.803 (paper → highlight yellow → ink-gold), and any negative GELU output draws a short marker-red leak notch below the dimmer's zero tick (depth `|GELU(z)| / 0.170`). A second fan of 64 ticks on the right narrows to **"64 out"**. Under the bank, a live readout strip (body font): `neuron 239 · z = −0.735 · GELU = −0.170 · ReLU = 0.000`, plus the hint **"Hover or tap any dimmer to read its neuron."**
  - **Animation:** on first load dimmers light in a 600ms diagonal sweep (row-major stagger ≈ 2ms per cell); dragging the knob moves both dots and the readout tags with a 140ms spring; selecting a dimmer rings it in highlight yellow and pulses the readout strip once. **Reduced-motion pose:** all dimmers already lit at final values, knob parked at `x = −1.00`, selected neuron 239 ringed, no sweep or pulse.
  - **350px:** single column. Graph-paper slip full width (350×200px; plot 250px wide, readout tags stacked in a 96px right margin); ruler slider 320px; below it the funnel bank regrids to **32 columns × 8 rows** of 8×13px dimmers (still all 256), with labels **"64 in"** and **"64 out"** as small tags at the bank's top-left and top-right; readout strip and hint below.
  - **280px:** graph slip 280×168px with the two readout tags docked as chips directly under the axes; the bank folds into **64 bundle-dimmers in a 16 × 4 grid** (each bundle = 4 neighbouring neurons, brightness = mean of their GELU outputs), with the selected neuron, the three flagged check candidates and their z-labels pulled out as four larger individual 22px dimmers in a row above the bundles; hint shortened to **"Tap a dimmer."**

- **Interaction:**
  - **Initial state:** `x = −1.00` (tags read `GELU(x) = −0.159`, `ReLU(x) = 0.000`); bank computed from the seeded toy vector (`bank.py`, seed 0); selected neuron `#239`; check unanswered, so the three flagged dimmers `#129`, `#160`, `#227` are covered by little paper tape caps with torn flags **A**, **B**, **C** showing their neuron numbers and `z` values (`A · #129 · z = −2.74`, `B · #160 · z = −0.35`, `C · #227 · z = +2.81`).
  - **Controls:**
    1. **Curve knob / ruler slider:** drag the SVG knob horizontally (pointer capture; x maps linearly to −3…3) or use the native range slider below (←/→ ±0.05, Shift+arrows ±0.25, Home = −3, End = +3). Both dots, the guide lines and both readout tags update live; the state note under the slip swaps at x = 0.
    2. **Dimmer bank:** hover or focus previews a dimmer; click / tap / Enter pins the selection (ring + readout strip). The bank is one roving-tabindex grid: ←/→ move 1 column, ↑/↓ move 1 row, PageUp/PageDown jump 16, Home/End jump to #0 / #255; Enter/Space pins. On touch, tapping a dimmer selects it. The selected neuron's index, `z`, `GELU(z)` and `ReLU(z)` appear in the readout strip. Negative outputs show their value with a marker-red underline.
  - **State transitions:** dragging across x = 0 flips the ReLU tag to its positive branch and changes the pencil note; selecting a dimmer updates ring + readout; answering the check uncovers all three flagged dimmers, lifts their tape caps, and lets them be selected like any other dimmer.
  - **Feedback / nudges:** live readout only (no wrong states in the main interaction). Pencil note under the slip: when `x < 0`, **"GELU keeps a little negative glow on the left."**; when `x ≥ 0`, **"Above zero they agree. The softness lives on the left."** Check feedback strings are in **Check yourself**.
  - **Reduced motion / keyboard / tap:** knob drag has a tap alternative (the range slider is always present); all dimmers reachable by arrows; check flags are real buttons; nothing depends on colour alone (sign, numeric value and red underline all mark negative outputs; selected dimmer has a ring plus its value in the strip).

- **Copy:**
  - Intro: *"Each token widens to 256 numbers, passes through a soft gate, and narrows back."*
  - Hand-lettered heading on the graph slip: **"A softer switch."**
  - Paragraph 1 (body, under the slip heading / beside the plot): *"ReLU is a hard switch: below zero, a neuron goes dead. GELU is softer. It lets a little negative signal leak through, then bends smoothly into the line above zero."*
  - Curve arrow notes (hand-lettered, ≤8 words): **"ReLU stays at 0"** (at the flat red line), **"leak: −0.17 at x ≈ −0.75"** (bracket at the dip), **"GELU"** / **"ReLU"** written at the curve ends (no colour-only legend).
  - Live tags: `GELU(x) = −0.159`, `ReLU(x) = 0.000`, slider value `x = −1.00`.
  - Funnel labels: **"64 in"**, **"256 neurons"**, **"64 out"**, **"each dimmer = one neuron's GELU output"**.
  - Paragraph 2 (body, above the readout strip on the right): *"The MLP widens the token's 64 numbers into 256 dimmers, lets GELU set each one, then sums them back to 64."*
  - Readout strip (default): `neuron 239 · z = −0.735 · GELU = −0.170 · ReLU = 0.000`. Hint: **"Hover or tap any dimmer to read its neuron."**
  - State-dependent pencil note (body font): **"GELU keeps a little negative glow on the left."** / **"Above zero they agree. The softness lives on the left."**
  - Caption / bridge at the end: *"Every position runs the same MLP. Next: wrap it beside attention."*
  - **Prose count:** 98 words (intro + heading + paragraphs + state notes + bridge), excluding labels, readout values, code and feedback strings.

- **Check yourself:**
  - **Format:** tap-the-flagged-dimmer inside the bank (no quiz card, no MCQ list): three tape-covered dimmers carry flags **A**, **B**, **C** with their `z` values; learner picks the one that will be barely lit, using the curve they just dragged.
  - **Exact prompt (margin strip above the bank, hand-lettered):** **"Tap the dimmer that ends up barely lit."** (the three tape caps are visibly flagged A, B, C with their z values).
  - **Options / answer:** A = neuron #129, `z = −2.74` → **correct** (GELU = −0.008); B = neuron #160, `z = −0.35` (GELU = −0.127); C = neuron #227, `z = +2.81` (GELU = +2.803).
  - **Reveal on correct (aria-live):** "Barely lit. GELU(−2.74) = −0.008: that far left, the curve is flat and almost zero." Tape caps peel off all three dimmers: #227 glows bright, while #129 and #160 show only red leak notches.
  - **Gentle nudge on B:** "B leaks more than it looks: GELU(−0.35) = −0.127. Try the most negative z — further left the curve flattens out."
  - **Gentle nudge on C:** "C is your brightest dimmer: GELU(2.81) = 2.80. Look for the most negative z instead."
  - Wrong picks do not lock; flags stay tappable until A is chosen, then the prompt becomes **"Uncovered. All three are live dimmers now."**

- **Python snippet:** `lesson4/gelu.py` — expected output: `[-0.045, -0.17, 0.0, 0.346, 0.841, 1.955]` then `(1, 5, 256) (1, 5, 64)`.
  ```python
  # gelu.py — a soft switch, then the MLP funnel 64 -> 256 -> 64
  import numpy as np

  def gelu(x):                                  # GPT-2's tanh approximation
      return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

  print([round(float(gelu(x)), 3) for x in [-2, -0.75, 0, 0.5, 1, 2]])
  # -> [-0.045, -0.17, 0.0, 0.346, 0.841, 1.955]

  rng = np.random.default_rng(0)
  x  = rng.standard_normal((1, 5, 64))          # (B, T, C)
  W1, b1 = rng.standard_normal((64, 256)) * 0.02, np.zeros(256)   # c_fc
  W2, b2 = rng.standard_normal((256, 64)) * 0.02, np.zeros(64)    # c_proj
  hidden = gelu(x @ W1 + b1)                    # (1, 5, 256)
  out = hidden @ W2 + b2                        # (1, 5, 64)
  print(hidden.shape, out.shape)
  ```
  - Point at: **`def gelu(x)`** (the exact GPT-2 tanh approximation, constants `sqrt(2/pi)` and `0.044715`) and **`hidden = gelu(x @ W1 + b1)`** (the 64 → 256 widening; `out` is the 256 → 64 narrowing; both Linear layers carry a bias, GPT-2-style).

- **Numbers:** all verified with `python3` + NumPy 2.5.4.
  - **GELU vs ReLU table** (used for curve, tick labels and readouts):

    | x | −3 | −2 | −1.5 | −1 | −0.75 | −0.5 | −0.25 | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | GELU | −0.004 | −0.045 | −0.100 | −0.159 | −0.170 | −0.154 | −0.100 | 0.000 | 0.150 | 0.346 | 0.580 | 0.841 | 1.400 | 1.955 | 2.996 |
    | ReLU | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.25 | 0.50 | 0.75 | 1.00 | 1.50 | 2.00 | 3.00 |

  - GELU minimum: `x = −0.7525`, `GELU = −0.17004` (shown as −0.170 at x ≈ −0.75). `GELU(−1) = −0.15881` (−0.159); `GELU(1) = 0.84119`; `GELU(0.5) = 0.34571`.
  - **Dimmer bank data generator** (`lesson4/bank.py`, seed 0; output feeds `l4-dimmer-bank.json` as 256 `z` + 256 `a` values):

    ```python
    # bank.py — the toy token row and 256 dimmer values for the chapter 4.0 stage
    import numpy as np
    def gelu(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    rng = np.random.default_rng(0)
    x  = rng.standard_normal(64)                 # toy token row, shape (64,)
    W1 = rng.standard_normal((64, 256)) * 0.125  # spread z so the bank has bright and dark dimmers
    b1 = rng.standard_normal(256) * 0.1
    z  = x @ W1 + b1                             # pre-activation, shape (256,)
    a  = gelu(z)                                 # what each dimmer emits
    print("z", z.min().round(3), z.max().round(3), "| a", a.min().round(3), a.max().round(3))
    print("lit >0:", int((a > 0).sum()), "| nearly dark |a|<0.05:", int((np.abs(a) < 0.05).sum()))
    for i in (129, 160, 227, 239):
        print(f"#{i}: z={z[i]:.3f} gelu={a[i]:.3f} relu={max(z[i], 0):.3f}")
    ```

    Tested output:
    ```
    z -2.741 2.81 | a -0.17 2.803
    lit >0: 129 | nearly dark |a|<0.05: 29
    #129: z=-2.741 gelu=-0.008 relu=0.000
    #160: z=-0.351 gelu=-0.127 relu=0.000
    #227: z=2.810 gelu=2.803 relu=2.810
    #239: z=-0.735 gelu=-0.170 relu=0.000
    ```
  - Bank facts for UI: 129 of 256 dimmers are positive; 29 have `|a| < 0.05`; brightness scale `max(a, 0) / 2.803`; leak scale `min(a, 0) / 0.170` (deepest leak is #239 at −0.170). The toy `W1` uses std 0.125 (not GPT-2's 0.02) on purpose so the bank spans bright, dark and leaky dimmers instead of clustering near zero; `gelu.py` and the real block use GPT-2's 0.02 init.

- **Hand-drawn details:**
  1. A pencil bracket hugging the GELU dip, with the note **"leak: −0.17 at x ≈ −0.75"** and a short arrow to the red ReLU flatline — the gap is the whole lesson.
  2. Two loose tape strips holding the graph-paper slip to the page, slightly rotated (≤2°), edges torn.
  3. The funnel fans drawn as organ-pipe mouths with a hand-lettered **"64 in"** → **"256 neurons"** → **"64 out"** arc above the bank, so widening then narrowing reads as a shape.
  4. Three torn flags **A / B / C** on the flagged dimmers with their z values hand-written; tape caps visibly peel away on reveal.

- **Avoid:** implying every neuron is lit (half the bank is at or below zero); saying "GELU is just ReLU" (the dip is the point); drawing 256 individual pipes at 280px (use bundles + pinned dimmers); using Caveat for the two body paragraphs; wrapping the bank in a bordered dashboard card; marking negatives by red alone (always show the minus sign/underline).

- **Implementation hints:** `src/chapters/gpt2/L4Ch0Gelu.tsx`; pure helpers in `src/lib/gpt2/gelu.ts` (`geluTanh`, `relu`, `bankFromData`); data in `src/data/gpt2/l4-dimmer-bank.json` (256 `z`, 256 `a`, flagged ids, candidate indices) generated by `bank.py`. Reuse `Slider` for x (range −3…3, step 0.05) and `src/lib/rough.ts` seeded helpers (`roughRect`, `roughLine`, `roughEllipse`, `roughArrow`, `seedOf` with keys `l4-0-curve`, `l4-0-slip`, `l4-0-fan-in`, `l4-0-fan-out`, etc.). Curve plot: plain SVG with `role="img"` and `aria-label` stating the active x and both outputs; the knob is pointer-draggable but never the only control. Bank: single SVG with roving tabindex (`aria-activedescendant` optional; each dimmer has an accessible name "Neuron 129, z −2.74, GELU −0.008" once uncovered, "Flagged dimmer A, neuron 129, z −2.74" while capped). Breakpoints: `≥512px` 16×16 grid; `≤380px` 32×8; `≤300px` 64 bundles + pinned row. Respect `prefers-reduced-motion` for the lighting sweep and knob spring.

---

## 4.1 — Block · "Read, think, add."

- **Intro (one line, shown under the title):** LayerNorm first, attention and MLP second, and the original row added back both times.

- **Why this, now:** We now have both workshops — attention (reads) and the GELU MLP (thinks). If each workshop simply replaced the token's row, then stacking twelve blocks would overwrite the page twelve times; the block needs a way to keep what was already written and control the size of what arrives.

- **Main visual:** Stage 608px wide, ~440px tall; no outer card. Two layers: the conveyor diagram (top, ~240px) and a graph-paper strip chart (bottom, ~170px), with a switch row between them.
  - **Top: the postcard and two workshops.** A cream postcard (112×40px, row of 64 tiny ink ticks, tile label **"postcard x (4, 64)"**) rides a horizontal pen-blue conveyor belt (y ≈ 130px) from left to right.
    - **Workshop 1** sits on the belt at x ≈ 112–232px: an open shed drawn in rough ink with a reading-lamp and folded-screen glyph, sign above **"1 · Attention: read"**. At its mouth stands a brass ruler gate labelled **`ln_1`** (a 16×58px ruler frame with tick marks). Inside/exit, a folded small slip with a marker-red edge (**"edit"**) emerges and joins the main belt at a pencil-circle junction **"+"** at x ≈ 252px.
    - A **bypass belt** (pen-blue, with roller tick marks, arrowhead) branches off the main belt before the gate at x ≈ 104px, arches up and over workshop 1 (rise ~56px), and rejoins the **"+"** from above; along the arc: **"bypass belt: original"**.
    - **Workshop 2** sits at x ≈ 312–438px: an open shed with the dimmer-rack glyph (four tiny pipes), sign **"2 · MLP: think"**, brass ruler gate **`ln_2`** at its mouth, exit slip to junction **"+"** at x ≈ 462px, and its own pen-blue bypass arch from x ≈ 304 to 462px.
    - The belt exits right to an arrow labelled **"out → next block"** (a small tag **"or ln_f after block 12"** tucked under it).
  - **Ruler order (pre-LN / post-LN):** in **pre-LN** the brass gates `ln_1`, `ln_2` frame the workshop entrances (GPT-2's order) and the **"+"** junctions are plain adds. In **post-LN** the gates physically slide right to sit immediately after each **"+"** (on the main belt, x ≈ 268 and 478), leaving the workshops reading the raw postcard; a small tag beside each moved gate reads **"add, then norm"**.
  - **Bypass belts off:** the two pen-blue arches drop away / roll up to dashed pencil snip marks at their branch points, and each **"+"** becomes a plain arrowhead **"→"** (the workshop's edit replaces the postcard). The ruler gates and "→" arrows still show where the edit goes.
  - **Switch row (between diagram and chart):** two hand-drawn brass railway levers: **"Bypass belts"** with positions **on** / **cut** (a `role="switch"` button labelled both ways), and **"Ruler"** with positions **pre-LN** / **post-LN** (two-state segmented buttons, note **"GPT-2 puts the ruler first."**). Under them a body-font feedback line (aria-live) states the consequence in words (strings below).
  - **Bottom: the graph-paper strip chart** (608×170px band drawn on the page with a tape strip at each top corner, ruler-inked axes): title **"signal size per token · mean L2 norm"**; y-axis 0–9 with labels 0, 4, 8; x-axis **"block"** 0…12 with ticks every block and labels at 0, 3, 6, 9, 12. The active curve is thick ink with a highlight-yellow dot at each checkpoint; the **pre-LN, belts on** curve stays as a faint dotted reference whenever another mode is active. Endpoint value tag pinned at block 12; a marker-red pencil callout at block 1 for the no-belt modes. A vertical pencil scrub line + point ring tracks the hovered/focused block; readout chip: **"Block 4 · norm 7.407"**. Curves:
    - pre-LN, belts on: ink, 7.437 → 7.487, small wobble around 7.44 (tag **"7.437 → 7.487"**).
    - pre-LN, belts cut: marker-red, vertical cliff at block 1 to 0.215, then a low bounce 0.173–0.258 (tag **"0.215 — 35× smaller at block 1"**, end tag **"0.182"**).
    - post-LN, belts on: pen-blue, steps from 7.437 to 8.000 at block 1 then ruler-flat (tag **"pinned at 8.000"**).
    - post-LN, belts cut: pen-blue dashed with red ticks, 7.921 at the end, hovering 7.907–7.962 (tag **"7.921 — but nothing kept"**).
  - **Animation:** toggling belts redraws or rolls up the bypass arches (280ms draw-on / roll), toggling ruler slides gates (220ms) and re-routes the curve (data morph 300ms ease-out); signal dots sit still. **Reduced-motion pose:** pre-LN, belts on, postcard parked at the final junction, both edit slips pinned at their "+" junctions, everything drawn; toggles swap instantly (curves jump, gates teleport, arches appear/roll without travel), all values and callouts identical.
  - **350px:** conveyor turns vertical: postcard top → gate `ln_1` → workshop 1 → "+" → gate `ln_2` → workshop 2 → "+" → out, with the two bypass belts drawn as a pen-blue side rail on the right arcing around each workshop; chart below 350×170 (labels 0, 6, 12), switches above the conveyor as two compact rows; hover scrubbing stays as tap-to-pin points.
  - **280px:** conveyor collapses to two stacked workshop rows (`[ruler] — workshop — [+]`, sign text shortens only by wrapping, no copy change) with one right-hand side rail labelled **"bypass ×2"**; chart 280×150; a native range input under the chart (step 1, 0…12, "Block k · norm v") replaces point hovering; switches stack full-width above the chart.

- **Interaction:**
  - **Initial state:** `preLN = true`, `belts = true` → mode `pre_on`; layer readout at **Block 0 · norm 7.437**; faint reference curve hidden (active is the reference); check tickets unturned.
  - **Controls:**
    1. **Bypass belts switch** (`role="switch"`, aria-checked): toggles `belts` on/cut. Off switches the active curve to `pre_off` / `post_off`, removes the arches, turns "+" into "→", updates feedback line and callout.
    2. **Ruler order** (radiogroup with two buttons, ←/→ moves, Space/Enter selects): pre-LN / post-LN. Moves gates, switches curve to `post_on` / `post_off`, updates feedback line.
    3. **Chart scrubber:** hover/tap a checkpoint or focus the chart and press ←/→/Home/End to move the pencil line through blocks 0…12; readout chip updates (`Block k · norm v`, 3 decimals). At ≤300px the range input does the same natively.
  - **State transitions:** mode key = `(preLN ? 'pre' : 'post') + '_' + (belts ? 'on' : 'off')`; curves come straight from `l4-norms.json`; switching either control cross-fades to the new curve and keeps the `pre_on` curve as dotted reference whenever the mode is not `pre_on`; feedback line updates with aria-live polite.
  - **Exact feedback strings (under the switches):**
    - `pre_on`: "Belts on: each workshop adds an edit to the same postcard. Norm holds near 7.44 across twelve blocks."
    - `pre_off`: "Belts cut: the first workshop throws the postcard away and leaves a 0.215 draft. Every later block replaces that too — 41× smaller at the top."
    - `post_on`: "Ruler at the exit: after every add, norm snaps back to 8.000. GPT-2 keeps the ruler at the entrance instead."
    - `post_off`: "The exit ruler re-inflates each replacement to about 7.93, so the norm looks healthy. The original postcard is still gone."
  - **Keyboard and tap fallbacks:** switches and ruler options are buttons; chart is an SVG with `tabindex="0"`, `role="img"`, `aria-label` summarizing the active curve (start, end, minimum, collapse) and arrow-key scrubbing; every chart point also has a 44px invisible tap target that pins the readout; tickets are buttons (Enter/Space flips). No control requires dragging.
  - **Reduced motion:** mode changes are instant state swaps; no belt/curve animation; callouts still appear.

- **Copy:**
  - Intro: *"LayerNorm first, attention and MLP second, and the original row added back both times."*
  - Hand-lettered heading on the belt's left end: **"Read, think, add."**
  - Paragraph 1 (body, left column above the conveyor on wide screens / under the heading): *"The postcard is one token's row. Attention reads the sentence and writes an edit on a slip; the MLP thinks and writes another. The bypass belts add the original postcard back after each stop."*
  - Diagram labels / arrow notes: **"in"**, **"postcard x (4, 64)"**, **"1 · Attention: read"**, **"ln_1"**, **"edit"**, **"bypass belt: original"**, **"+ add back"**, **"2 · MLP: think"**, **"ln_2"**, **"out → next block"**, **"or ln_f after block 12"**, **"add, then norm"** (post-LN tag), **"GPT-2 puts the ruler first."**
  - Switch labels: **"Bypass belts"** (`on` / `cut`); **"Ruler"** (`pre-LN` / `post-LN`).
  - Paragraph 2 (body, chart caption above the plot): *"With the belts on, the page keeps its size across twelve blocks. Cut them and the first workshop replaces it — thirty-five times smaller, and every later block overwrites that too."*
  - Chart title and readout: **"signal size per token · mean L2 norm"**, **"Block 4 · norm 7.407"**; callout notes: **"7.437 → 7.487"**, **"0.215 — 35× smaller at block 1"**, **"pinned at 8.000"**, **"7.921 — but nothing kept"**.
  - Caption / bridge at the end: *"Stack the block, polish the last page once, and ask the dictionary what comes next."*
  - **Prose count:** 97 words (intro + heading + paragraphs + bridge), excluding labels, callouts, feedback strings and code.

- **Check yourself:**
  - **Format:** flip-the-order-ticket (inline lift-the-flap; not MCQ, not a card): two taped paper tickets sit in the margin below the conveyor, each a button; flipping turns the ticket over to a stamped back with feedback.
  - **Exact prompt (hand-lettered above the tickets):** **"Pre-LN: which order?"**
  - **Tickets / answer:** Ticket A reads **`norm → add`** (**correct**); Ticket B reads **`add → norm`**.
  - **Reveal on A (correct):** stamp drawn on the ticket back **"pre-LN · GPT-2"** plus text: "Correct. Pre-LN: the ruler reads the postcard before the workshop, then the add happens. GPT-2's order."
  - **Gentle nudge on B:** ticket back reads: "That is post-LN, the 2017 Transformer's order. GPT-2 moved the ruler to the entrance. Try the other ticket." (Ticket B can be flipped back; A remains tappable.)
  - **Keyboard / tap:** tickets are buttons; flipping is a 220ms CSS flip when motion is allowed, an instant face swap under `prefers-reduced-motion`; reveal announced in aria-live.

- **Python snippet:** `lesson4/block.py` — expected output: `(5, 64) 7.733 7.743` (shape preserved; norm held by the two residual adds).
  ```python
  # block.py — one pre-LN block: read, think, add.  x: (T, 64)
  import numpy as np

  def ln(x, g, b, eps=1e-5):
      mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
      return g * (x - mu) / np.sqrt(var + eps) + b

  def gelu(x):
      return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

  def attn(v, p):                              # one 64-wide causal head (4 heads in 4.3)
      q, k, val = v @ p['wq'], v @ p['wk'], v @ p['wv']
      s = q @ k.T / 8 + np.triu(np.full((len(v), len(v)), -1e10), 1)
      w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
      return (w @ val) @ p['wo']

  def block(x, p):                             # pre-LN: norm, workshop, add (x2)
      x = x + attn(ln(x, p['g1'], p['b1']), p)                       # read  -> add
      hid = gelu(ln(x, p['g2'], p['b2']) @ p['c_fc'] + p['b_fc'])    # think -> 256
      return x + hid @ p['c_proj'] + p['b_proj']                     # add   -> (T, 64)

  rng = np.random.default_rng(0)
  shapes = {'wq': (64, 64), 'wk': (64, 64), 'wv': (64, 64), 'wo': (64, 64),
            'c_fc': (64, 256), 'c_proj': (256, 64)}
  p = {k: rng.standard_normal(s) * 0.02 for k, s in shapes.items()}
  p.update({'b_fc': np.zeros(256), 'b_proj': np.zeros(64),
            'g1': np.ones(64), 'b1': np.zeros(64), 'g2': np.ones(64), 'b2': np.zeros(64)})
  x = rng.standard_normal((5, 64))
  y = block(x, p)
  print(y.shape, round(float(np.linalg.norm(x, axis=-1).mean()), 3),
        round(float(np.linalg.norm(y, axis=-1).mean()), 3))
  ```
  - Point at: the two lines starting **`x = x + ...`** and **`return x + ...`** (the two residual adds; the second returns the edit added to the *already-edited* `x`, not to the original), and **`ln(x, p['g1'], p['b1'])`** inside the attention call (pre-LN: the ruler reads before the workshop). `block.py` shows one 64-wide head for brevity; `gpt.py` (4.3) uses GPT-2's 4 heads × 16 with `/ sqrt(16)`.

- **Numbers:** all verified with `python3` + NumPy 2.5.4. Chart data comes from `lesson4/norms.py` (seed 42; `x0` drawn first, then 12 layers, each drawing four matrices in the order `c_attn (64,192)`, `c_proj (64,64)`, `c_fc (64,256)`, `m_proj (256,64)`, all `rng.standard_normal(shape) * 0.02`; biases zero; LN `gamma = 1`, `beta = 0`; `eps = 1e-5`; 4 heads; norm plotted = mean over the 4 tokens of the per-token L2 norm).
  ```python
  # norms.py — 12 seeded blocks, four wiring choices.  x: (4, 64), T=4, C=64, 4 heads
  import numpy as np

  C, H, L, SEED = 64, 256, 12, 42
  rng = np.random.default_rng(SEED)

  def ln(x, g, b, eps=1e-5):
      mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
      return g * (x - mu) / np.sqrt(var + eps) + b

  def gelu(x):
      return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

  def attn(x, p, nh=4):                         # x is already normalized: (T, 64)
      T, C = x.shape; d = C // nh
      q, k, v = (x @ p['c_attn']).reshape(T, 3, nh, d).transpose(1, 2, 0, 3)  # each (4, T, 16)
      s = q @ k.transpose(0, 2, 1) / np.sqrt(d)                              # (4, T, T)
      s = s + np.triu(np.full((T, T), -1e10), 1)                             # causal mask
      w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
      y = (w @ v).transpose(1, 0, 2).reshape(T, C)                           # (T, 64)
      return y @ p['c_proj']

  def mlp(x, p):                                # x is already normalized
      return gelu(x @ p['c_fc']) @ p['m_proj']

  def layer(rng):                               # std 0.02, biases 0, LN gamma 1 / beta 0
      return {'c_attn': rng.standard_normal((C, 3 * C)) * 0.02,
              'c_proj': rng.standard_normal((C, C)) * 0.02,
              'c_fc':   rng.standard_normal((C, H)) * 0.02,
              'm_proj': rng.standard_normal((H, C)) * 0.02}

  x0 = rng.standard_normal((4, C))
  layers = [layer(rng) for _ in range(L)]
  one, zero = np.ones(C), np.zeros(C)

  def run(shortcut, post):
      x = x0.copy(); norms = [float(np.linalg.norm(x, axis=-1).mean())]
      for p in layers:
          if post:                              # post-LN: add first, then ruler
              a = attn(x, p); x = ln(x + a if shortcut else a, one, zero)
              m = mlp(x, p);  x = ln(x + m if shortcut else m, one, zero)
          else:                                 # pre-LN: ruler first, then add
              a = attn(ln(x, one, zero), p); x = x + a if shortcut else a
              m = mlp(ln(x, one, zero), p);  x = x + m if shortcut else m
          norms.append(float(np.linalg.norm(x, axis=-1).mean()))
      return [round(v, 3) for v in norms]

  for name, kw in [('pre_on', (True, False)), ('pre_off', (False, False)),
                   ('post_on', (True, True)), ('post_off', (False, True))]:
      print(name, run(*kw))
  ```
  Tested output (blocks 0…12, mean per-token L2 norm):
  ```
  pre_on   [7.437, 7.456, 7.427, 7.424, 7.407, 7.454, 7.437, 7.46, 7.492, 7.48, 7.478, 7.488, 7.487]
  pre_off  [7.437, 0.215, 0.225, 0.185, 0.258, 0.205, 0.219, 0.188, 0.215, 0.203, 0.173, 0.249, 0.182]
  post_on  [7.437, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]
  post_off [7.437, 7.943, 7.949, 7.924, 7.962, 7.938, 7.945, 7.925, 7.945, 7.94, 7.907, 7.958, 7.921]
  ```
  - **Derived numbers:** block-0 input per-token norms are `[6.324, 6.412, 8.304, 8.707]` (mean 7.437). `pre_on` ends 7.487 (+0.7%). `pre_off` collapses at block 1: 7.437 → 0.215 (34.6× smaller, shown as "35×") and ends 0.182 (40.9× smaller, shown as "41×"); its range across blocks 1–12 is 0.173–0.258. `post_on` is exactly 8.000 at blocks 1–12 because every output passes through LN with gamma 1, beta 0 (per-token norm `sqrt(64) = 8`). `post_off` stays 7.907–7.962 and ends 7.921.
  - **Reactor-side reproduction:** ship `src/data/gpt2/l4-norms.json` with the four 13-point arrays above (52 numbers — recommended; the chart only needs these, plus `block: 0..12`). Optionally include the generator script in the repo so the JSON can be regenerated; the plotted value is `mean_t ||x[t]||_2` rounded to 3 decimals. No RNG is needed in the browser.
  - **GPT-2 init fidelity note:** if you scale `c_proj` and `m_proj` at init by GPT-2's `0.02 / sqrt(2 * 12)` (= 0.004082), the same seed 42 gives `pre_on` 7.437 → 7.441 (flat) and `pre_off` collapsing to 0.031 at block 1 and ending 0.028 (range 0.026–0.040). The lesson chart uses the uniform 0.02 init because it shows both the gentle hold and the dramatic collapse with the same weights; the story is unchanged.

- **Hand-drawn details:**
  1. Pen-blue bypass arches with roller ticks and a small arrowhead, labelled **"bypass belt: original"** — the original postcard visibly never enters the shed.
  2. Brass ruler gates `ln_1` / `ln_2` drawn with tick marks; they slide between workshop mouth and "+" junction when the Ruler lever flips, so pre-LN vs post-LN is a physical move, not a label swap.
  3. A pencil **"×35"** with an arrow to the cliff at block 1 on the `pre_off` curve, and a torn strip of masking tape holding each corner of the graph-paper chart.
  4. Two taped **ORDER** tickets (string + buttonhole) in the margin, front sides reading `norm → add` and `add → norm`, backs carrying a rough stamp.

- **Avoid:** teaching the old "residual = gradient highway" explanation here (that's Lesson 5.1's job; here the point is the norm and the page surviving); drawing the bypass as merging *inside* the workshop (it rejoins after the "+"); saying post-LN "fixes" residuals (its norm looks healthy while the page is still replaced when belts are cut); claiming the no-belt curve gradually slides down (it falls at block 1 and then bounces near 0.2 — the copy says exactly that); hand-lettering the 34-word paragraph; adding a third lever or extra chart series beyond the four modes.

- **Implementation hints:** `src/chapters/gpt2/L4Ch1Block.tsx`; `src/lib/gpt2/block.ts` (`ln`, `geluTanh`, `causalAttn`, `mlp`, `block`, `runNorms` mirroring `norms.py` for tests); data `src/data/gpt2/l4-norms.json` (`{pre_on, pre_off, post_on, post_off}`, 13 numbers each). State: `belts`, `preLN`, `layer` (0–12), `tickets: {A: 'front'|'back', B: 'front'|'back'}`. Reuse `Toggle` styling or a bespoke lever button with `role="switch"` for belts; two-button radiogroup for Ruler; `roughArrow`/`roughLine` with stable seeds (`l4-1-shed1`, `l4-1-shed2`, `l4-1-belt1`, `l4-1-belt2`, `l4-1-gate1`, …). Animate only `stroke-dashoffset`/transform under `@media (prefers-reduced-motion: no-preference)`. SVG chart: 608×170 viewBox, responsive width, `tabindex="0"`, arrow-key scrubber, active point ring, endpoint tags positioned to avoid overlap with the chart edges. Test `runNorms` against the JSON in `src/lib/gpt2/block.test.ts` (vitest, pure functions, no DOM).

---

## 4.2 — Tie head · "Stack the blocks, share the dictionary."

- **Intro (one line, shown under the title):** Stack layers, polish once with ln_f, then compare the result with every row of wte.

- **Why this, now:** A single block edits the row; stacking blocks adds depth, and at the top the model must finally turn a 64-number row into scores for 256 (or 50,257) possible next tokens. It does not need a second dictionary — the embedding table it read from can be reused as the list of answer keys.

- **Main visual:** Stage 608px wide, ~440px tall; no outer card, two columns (left 200px tower, right 388px voting booth).
  - **Left: the layer tower (a chest of drawers).** Top selector pills (segmented, aria-pressed): **"Tiny · 2 drawers"** | **"GPT-2 · 12 drawers"**. The chest is 150px wide: Tiny mode shows **2 drawers** (each 26px tall, brass pull, label **`block · 49,984`**); GPT-2 mode shows **12 slimmer drawers** (18px tall, label **`block · 7,087,872`** on hover/focus and on a side tally). A card slides into the bottom slot labelled **"x in (1, 5, 64)"**. At the top sits a brass plate **`ln_f · 128`** (GPT-2: **`ln_f · 1,536`**) stamped with a ruler glyph and the note **"ln_f once, at the top"**; an arrow leaves it to a card **`x`** drawn as 64 vertical ticks labelled **"x after ln_f · final row (64 numbers)"**.
  - **Tied / untied switch (below the tower):** a padlock-shackle toggle labelled **"Head: tied to wte"** / **"Head: separate table"**. Tied: one small cabinet drawn beside the tally reading **"wte (256 × 64) · 16,384 · one table, two jobs"** (GPT-2: **"wte (50,257 × 768) · 38,597,376"**). Untied: a second ghost cabinet slides out behind it labelled **"head (256 × 64) · +16,384"** (GPT-2: **"+38,597,376"**), and the pencil tally slip updates: **"Tiny: 120,576 tied → 136,960 untied (+13.6%)"** / **"GPT-2 small: 124,439,808 tied → 163,037,184 untied (+31.0%)"**.
  - **Right: the voting booth ("pocket 64-wide demo").** Top row: the **`x`** card (64 ticks, "x · final row after ln_f, 64 numbers") at left and the **dot-product meter** at right — an analog gauge arc with ticks 0, 1, 2, 3 and a marker-red needle plus a numeric tag (`x · row = 3.00`), with a pen-blue pencil line that runs from the `x` card to whichever candidate card is active. Below: **six candidate index cards** in a 3 × 2 grid (each 118×76px): token label in Caveat (`" mat"`, `" rug"`, `" floor"`, `" sofa"`, `" bed"`, `" moon"`), a mini strip of 64 ticks representing that row of `wte`, and a score tag that appears once visited (`3.00`, `2.40`, `2.00`, `1.50`, `1.00`, `0.20`). Under the grid: the **ranking slip** (torn paper strip, 388px wide): title **"ranking slip"**, six slots showing `—` until pinned, filling with token + score; once all six are pinned the slip sorts descending and gets a rough **"ranked"** stamp plus a highlight-yellow swipe under the top row (`" mat" 3.00`, tag **"top pick: \" mat\" 3.0"**).
  - **Animation:** switching to GPT-2 expands the chest with 12 drawers staggered 55ms (≈450ms total); needle swings with a 320ms spring; pen-blue pointer line draws on 160ms; highlighter sweep 240ms when the slip completes. **Reduced-motion pose:** initial state (Tiny, tied, no card visited) drawn complete, needle at 0.00; toggles swap instantly, needle jumps, line and highlight appear without sweep.
  - **350px:** tower becomes a horizontal strip above the booth: Tiny = 2 drawer tiles, GPT-2 = 12 slim tiles wrapped 6 × 2, `ln_f` plate at the right end; selector pills above; tally slip and head switch below the strip. Booth: `x` card + meter full width, six cards in 2 × 3 grid (165×64px), ranking slip as a single row of six chips below.
  - **280px:** tower strip compresses to 2 thick ticks (Tiny) or 12 thin ticks wrapped 6 × 2 (GPT-2) with **"×2"** / **"×12"**; booth cards become a vertical six-row list (token label, mini 16-bar strip, score tag when pinned); meter sits above the list full width; ranking slip collapses to one leader tag **`top pick: " mat" 3.0`**.

- **Interaction:**
  - **Initial state:** `scale = 'tiny'`, `tied = true`, `pinned = []`, `active = null`, meter resting at `0.00`, ranking slip empty dashes, check tag blank.
  - **Controls:**
    1. **Tower selector:** two buttons Tiny / GPT-2. Changes drawers, per-block labels, `ln_f` plate, cabinet labels and tally numbers. The voting booth cards stay the same 64-wide pocket demo in both modes (labelled as such); only tower and tally change.
    2. **Head switch** (`role="switch"`, aria-checked): tied ↔ separate. Untied slides in the ghost head cabinet and adds +16,384 / +38,597,376 to the tally with feedback line. Tied hides it and restores the tied totals.
    3. **Candidate cards:** hover or focus previews the dot product (needle + numeric tag + pointer line, `active = id`); click / tap / Enter pins the card (`pinned` gains the id, card shows its score tag permanently, ranking slip fills one slot). Arrow keys move focus between cards (roving tabindex / list), Escape clears the preview. Cards can be pinned in any order; each pin updates the slip sorted descending; when `pinned.length === 6` the "ranked" stamp lands.
  - **State transitions:** `value(id)` = canonical logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]` for `[" mat"," rug"," floor"," sofa"," bed"," moon"]`; meter needle angle maps value 0…3.0 to the gauge's 0…3 ticks; pointer line connects the `x` card to the active/pinned card; tally is a pure function of `(scale, tied)`.
  - **Exact feedback / nudges:**
    - Untied on: "Untied: a second dictionary of +16,384 numbers (Tiny) or +38,597,376 (GPT-2). Same six scores."
    - Tied: "Tied: the head adds 0 new numbers; it reuses wte as it is."
    - First hover/focus on `" moon"`: "Every row gets a score — even moon." (small pencil note beside the meter; stays for `" moon"` only).
    - All six pinned: "All six scored: mat 3.0, rug 2.4, floor 2.0, sofa 1.5, bed 1.0, moon 0.2."
    - Switching to GPT-2: "Twelve drawers, 7,087,872 numbers each; ln_f 1,536; wte 38,597,376."
  - **Keyboard and tap fallbacks:** all cards are buttons; hover preview is mirrored by focus and by tap-to-pin (tap pins immediately, no hover needed); switch and selector are buttons; nothing depends on hover; focus-visible dashed pen-blue ring on cards; meter has text value, not needle-only; aria-live announces pins and switch feedback.
  - **Reduced motion:** instant state swaps, needle jumps, no drawer stagger or highlighter sweep.

- **Copy:**
  - Intro: *"Stack layers, polish once with ln_f, then compare the result with every row of wte."*
  - Hand-lettered heading above the tower: **"Stack the blocks, share the dictionary."**
  - Paragraph 1 (body, left column under the tower or above it): *"Two blocks or twelve, the shape never changes: one 64-number row per token. Stack the drawers, polish the top row once with ln_f, and it is ready to vote."*
  - Paragraph 2 (body, above the ranking slip on the right): *"Every candidate row of wte is an answer key. Dot the final row with each key — the score is that candidate's logit."*
  - Margin note (Caveat, ≤10 words): **"One table reads. The same table guesses."**
  - Labels: **"Tiny · 2 drawers"**, **"GPT-2 · 12 drawers"**, **`block · 49,984`**, **`block · 7,087,872`**, **"x in (1, 5, 64)"**, **"ln_f · 128"**, **"ln_f · 1,536"**, **"ln_f once, at the top"**, **"x after ln_f · final row (64 numbers)"**, **"Head: tied to wte"**, **"Head: separate table"**, **"wte (256 × 64) · 16,384 · one table, two jobs"**, **"wte (50,257 × 768) · 38,597,376"**, **"head (256 × 64) · +16,384"**, **"head (50,257 × 768) · +38,597,376"**, **"Tiny: 120,576 tied → 136,960 untied (+13.6%)"**, **"GPT-2 small: 124,439,808 tied → 163,037,184 untied (+31.0%)"**, **"the voting booth (pocket 64-wide demo)"**, **"ranking slip"**, **"ranked"**, **"top pick: \" mat\" 3.0"**, `x · row = 3.00`.
  - Caption / bridge at the end: *"Scores in hand. Next, run the whole machine from prompt to probabilities."*
  - **Prose count:** 92 words (intro + heading + paragraphs + margin note + bridge), excluding labels, readouts, feedback strings and code.

- **Check yourself:**
  - **Format:** fill-the-shape parcel tag (tap torn number chips into three blanks on a shipping tag; not MCQ, not a card). The tag shows the multiplication: `x (1, 5, 64) @ wte.T (64, 256)` and **`logits: ( __ , __ , __ )`**; chips are `1`, `5`, `64`, `256`.
  - **Exact prompt (hand-lettered on the tag):** **"Stamp the shape of logits."**
  - **Interaction / answer:** tapping a chip fills the leftmost empty blank; tapping a filled blank clears it. Correct fill: **`(1, 5, 256)`**.
  - **Reveal on correct:** rough stamp **"STAMPED"** lands on the tag; text: "Stamped: (1, 5, 256). The inner 64s cancelled — five positions, 256 candidate scores each."
  - **Gentle nudge (wrong, generic):** "Not yet. wte.T is (64, 256), so the inner 64s cancel: batch and positions stay, only the last slot stretches 64 → 256."
  - **Gentle nudge (specifically `(1, 5, 64)`):** "Close: 64 is x's width. Multiplying by wte.T (64, 256) stretches the last slot to 256."
  - **Gentle nudge (first blank ≠ 1):** "x keeps its batch and its five positions: (1, 5, __). Only the last slot changes."
  - **Keyboard / tap:** chips are buttons; filled blanks are buttons (Enter/Space clears); a small scribble **"clear"** link resets all three; reveal in aria-live.

- **Python snippet:** `lesson4/head.py` — expected output: `(1, 5, 64) (1, 5, 256) 207` then `tied: 120576 | untied: 136960 | GPT-2 untied: 163037184`.
  ```python
  # head.py — stack, polish once with ln_f, tie the head to wte
  import numpy as np
  rng = np.random.default_rng(0)
  V, C = 256, 64

  def ln(x, g, b, eps=1e-5):
      mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
      return g * (x - mu) / np.sqrt(var + eps) + b

  wte = rng.standard_normal((V, C)) * 0.02          # (256, 64): one table, two jobs
  x = rng.standard_normal((1, 5, C))                # after stacking 2 blocks (4.1): (1, 5, 64)
  x = ln(x, np.ones(C), np.zeros(C))                # ln_f once at the top: (1, 5, 64)
  logits = x @ wte.T                                # tied head, no bias: (1, 5, 256)
  print(x.shape, logits.shape, int(logits[0, -1].argmax()))
  print("tied:", 120_576, "| untied:", 120_576 + V * C, "| GPT-2 untied:", 124_439_808 + 50_257 * 768)
  ```
  - Point at: **`logits = x @ wte.T`** (same `wte`, transposed: `(1, 5, 64) @ (64, 256) → (1, 5, 256)`, no bias on the head), and **`x = ln(x, ...)`** (`ln_f` runs once at the top, after all blocks, and rebinds `x` to the polished stream). The initial `x` is a stand-in for the stacked-block output of 4.1 so the shapes and head line stay in focus.

- **Numbers:** all verified with `python3` + NumPy 2.5.4.
  - **Parameter counts (tied = GPT-2):**

    | piece | Tiny GPT-2 | GPT-2 small (124M) |
    | --- | --- | --- |
    | `wte` | 256×64 = 16,384 | 50,257×768 = 38,597,376 |
    | `wpe` | 64×64 = 4,096 | 1,024×768 = 786,432 |
    | one block | 49,984 | 7,087,872 |
    | blocks | 2 × 49,984 = 99,968 | 12 × 7,087,872 = 85,054,464 |
    | `ln_f` (`gamma` + `beta`) | 128 | 1,536 |
    | tied head | 0 | 0 |
    | **total tied** | **120,576** | **124,439,808** (474.7 MiB fp32) |
    | untied head adds | 16,384 | 38,597,376 |
    | **total untied** | **136,960** (+13.6%) | **163,037,184** (+31.0%) |

    Per-block check: Tiny = LN 256 + `c_attn` (64×192 + 192 = 12,480) + `c_proj` (64×64 + 64 = 4,160) + `c_fc` (64×256 + 256 = 16,640) + MLP `c_proj` (256×64 + 64 = 16,448) = **49,984**. GPT-2 = LN 3,072 + `c_attn` (768×2,304 + 2,304 = 1,771,776) + `c_proj` (768×768 + 768 = 590,592) + `c_fc` (768×3,072 + 3,072 = 2,362,368) + MLP `c_proj` (3,072×768 + 768 = 2,360,064) = **7,087,872**. Tied vs untied: `16,384 / 120,576 = 13.59%`; `38,597,376 / 124,439,808 = 31.017%` (the untied head is 23.7% of the untied total).
  - **Booth rows generator** (`lesson4/rows.py`, seed 7): constructs `x` (the final row after `ln_f`, norm 8.0) and six rows of `wte` whose exact dot products with `x` are the canonical logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`:
    ```python
    # rows.py — six candidate rows whose dot products with x are the canonical logits
    import numpy as np
    rng = np.random.default_rng(7)
    u = rng.standard_normal(64); u /= np.linalg.norm(u)
    x = 8.0 * u                                        # final row after ln_f: norm 8
    logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])
    rows = []
    for c in logits:
        n = rng.standard_normal(64)
        n -= (n @ u) * u                               # noise orthogonal to x
        n *= 0.15 / np.linalg.norm(n)                  # keep rows wte-sized (~0.15-0.40)
        rows.append((c / 8.0) * u + n)
    rows = np.array(rows)                              # (6, 64)
    print((rows @ x).round(6))
    print(np.linalg.norm(rows, axis=-1).round(3))
    print(np.linalg.norm(x).round(3), rows.shape, x.shape)
    ```
    Tested output:
    ```
    [3.  2.4 2.  1.5 1.  0.2]
    [0.404 0.335 0.292 0.24  0.195 0.152]
    8.0 (6, 64) (64,)
    ```
    Row norms `[0.404, 0.335, 0.292, 0.240, 0.195, 0.152]` are plausible `wte` row sizes; the mini 64-tick strips on the cards come from these rows, and `x` feeds the meter. Tokens/labels: `[" mat", " rug", " floor", " sofa", " bed", " moon"]`; logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`; meter max 3.0, ticks 0/1/2/3.

- **Hand-drawn details:**
  1. Each drawer has a brass pull and a wobbly hand-lettered parameter count; the 12-drawer tower is visibly taller than the 2-drawer one, making depth physical.
  2. The brass `ln_f` plate at the top is drawn as a small ruler stamp with the words **"ln_f once, at the top"** — one polish, not one per block.
  3. The ghost "head" cabinet that appears when untied is drawn with dashed pencil edges behind `wte`, so "a whole second dictionary" is visible, not just a bigger number.
  4. A pen-blue pointer line from the `x` card to the active index card, with the meter needle and numeric tag; the ranking slip is a torn strip with pencil slot numbers 1–6.

- **Avoid:** suggesting the untied head changes the six scores in this demo (it does not — it only adds parameters); showing the 50,257-wide card strip literally (the booth is explicitly the 64-wide pocket demo); using the canonical logits table anywhere else with different numbers; making the check a multiple-choice list (it's chip-filling); saying `ln_f` runs per block; hard-coding 120,576 without showing the untied variant.

- **Implementation hints:** `src/chapters/gpt2/L4Ch2TieHead.tsx`; `src/lib/gpt2/head.ts` (`ln`, `tiedLogits`, `paramCounts(scale, tied)`); data `src/data/gpt2/l4-booth.json` generated by `rows.py` (`tokens`, `logits`, `x` 64 numbers, `rows` 6×64, `rowNorms`). Reuse `Toggle`-style switch for head; segmented buttons for tower; `roughRect`/`roughLine`/`roughArrow`/`roughEllipse` seeded keys (`l4-2-tower`, `l4-2-drawer-0…11`, `l4-2-cabinet`, `l4-2-ghost`, `l4-2-gauge`, `l4-2-slip`, `l4-2-tag`). Gauge needle: SVG group rotated by `-80° + 160° * (v / 3.0)`. Cards as `<button>`s in a `role="list"`; ranking slip `aria-live="polite"`. On narrow screens the 6 cards stack, mini strips shrink to 16 bars by averaging groups of 4. Respect reduced motion for drawer stagger, needle spring and highlighter sweep.

---

## 4.3 — Dry run · "Run the whole thing."

- **Intro (one line, shown under the title):** Follow one prompt from token ids to six next-token probabilities.

- **Why this, now:** Every ingredient exists: embeddings, pre-LN blocks with GELU and bypass belts, `ln_f`, and a tied head. Time to bolt them into one function and watch a single prompt travel all the way through without learning a new part — the control-room check before training in Lesson 5.

- **Main visual:** Stage 608px wide, ~470px tall; no outer card. A snake-shaped control-room track on the notebook page.
  - **Track:** eight station plates, 128×104px each, 4 per row with 16px gaps (margins 24px). Top row left→right: stations **1 → 2 → 3 → 4**; bottom row flows from station 4 down and right→left: **5 (under 4) → 6 → 7 → 8 (under 1)**. Pen-blue belt segments with arrowheads connect plates; visited segments are inked solid; a small cream signal card (postcard icon with a lightning tick) travels along the active segment. Each station plate: rough hand-drawn machine plate with a small glyph, number + name (hand-lettered, wrapping allowed), a status lamp circle top-left (grey = not reached, highlight yellow = current, mint = done), a body-font sub-line (tiny diagram text) and a **torn luggage-tag shape label** hanging off the plate's bottom edge with the output shape in body font.
    - **1 · Prompt** — glyph: torn paper strip reading `the cat sat on the`; tag: **`ids (1, 5)`**; sub: "five tokens".
    - **2 · Embed** — glyph: two pigeonhole stamps `wte` + `wpe`; tag: **`x (1, 5, 64)`**; sub: `wte[ids] + wpe[:T]`.
    - **3 · Block 1 · attention** — glyph: reading lamp + folded screen; tag: **`(1, 5, 64)`**; sub: `q, k, v (1, 5, 64) → scores (1, 4, 5, 5)`.
    - **4 · Block 1 · MLP** — glyph: four-pipe dimmer rack; tag: **`(1, 5, 64)`**; sub: `c_fc (1, 5, 256) → GELU → c_proj → add`.
    - **5 · Block 2 · attention** — same glyph as 3; tag: **`(1, 5, 64)`**; sub: `q, k, v (1, 5, 64) → scores (1, 4, 5, 5)`.
    - **6 · Block 2 · MLP** — same glyph as 4; tag: **`(1, 5, 64)`**; sub: `(1, 5, 256) → GELU → add`.
    - **7 · ln_f** — glyph: brass ruler; tag: **`x (1, 5, 64)`**; sub: "mean 0, std ≈ 1".
    - **8 · Tied head** — glyph: `x` card facing index cards; tag: **`logits (1, 5, 256)`**; sub: `last row @ wte.T`.
  - **Control shelf (between track and output strip, ~44px):** brass lever-button **"Run"** (becomes **"Pause"** while playing), paper button **"Step →"**, underlined text button **"Reset"**, the **"Peek inside"** light switch, and body-font counter **"Station 3 of 8"**. At station 8, **"Step →"** is disabled and labelled **"End of the line"**; **"Run"** restarts from station 1.
  - **Output strip (bottom, ~118px):** left: prompt slip (torn paper, Caveat) **`the cat sat on the`**; right: the **top-5 bar display** (hidden until station 8, shown as six pencilled empty slots + **"Bars open at station 8."**). At station 8, five horizontal bars grow (marker-ink outline, highlight-yellow fill) with token label, 3-decimal probability and a pencil logit note:
    - `" mat"` — **0.428** — `logit 3.0` (longest bar, gets a highlighter swipe and a pencil arrow **"top pick"**)
    - `" rug"` — **0.235** — `logit 2.4`
    - `" floor"` — **0.157** — `logit 2.0`
    - `" sofa"` — **0.096** — `logit 1.5`
    - `" bed"` — **0.058** — `logit 1.0`
    - Footer line (body, small): **`6th: " moon" 0.026 — below the top-5 cut`** (a 6th stub bar in pencil, not yellow) and **"top 5 hold 97.4% of the mass"**. A margin tag reads **`top pick: " mat" · 42.8%`**.
  - **Peek inside (fold-out flap taped under the shelf):** when the switch is on, a paper flap (608×92px; the chapter's one panel) unfolds to show, for the **last position ("the")**, a strip of 64 small vertical bars of the active vector with its norm readout, plus one line of station detail:
    - station 1: "Five token ids; no vectors yet." (bars empty)
    - station 2: `last position: wte[id] + wpe[4] · norm 0.214`
    - station 3: `norm 0.231 · q, k, v split into 4 heads of 16`
    - station 4: `norm 0.346 · hidden (1, 5, 256) narrowed back to 64`
    - station 5: `norm 0.374`
    - station 6: `norm 0.379`
    - station 7: `norm 7.982 · every row mean 0, std ≈ 1`
    - station 8: `row of 256 scores for position 5 · norm 2.563`
    (These are the fallback stand-in values from the seed-0 weights below; if the real lab weights JSON is wired, the same labels show the computed numbers.)
  - **Animation:** when advancing, the signal card slides along the belt segment (240ms ease-out), the destination lamp flips to yellow while the previous one turns mint, the shape tag does a tiny 2° tilt-in (120ms); play advances every 1100ms; at station 8 the bars grow staggered 45ms (280ms each) and the top-pick highlighter sweeps. **Reduced-motion pose:** station 1 current, rest grey, signal card parked at station 1, no pulses; stepping swaps all states instantly (card teleports, lamp/tag change immediately) and bars appear at full length; highlighter already present on `" mat"`.
  - **350px:** track becomes a vertical single column of eight station rows (each 350×62px: lamp, number + name, sub-line, shape tag on the right), belt line running down the left edge; control shelf and counter below; output strip full width (prompt slip, then five bar rows, then 6th footer); peek flap below at 350×110px with 64 thin bars.
  - **280px:** station rows compress to 280×54px (glyph hidden, name may wrap, sub-line drops on stations 3–6 except shapes); top-5 bars keep all five rows with full labels + values (width 280px, logit note moved under the value or hidden—probabilities and token names always visible); peek flap folds to a bottom sheet showing 32 bars (adjacent pairs averaged) plus the norm readout.

- **Interaction:**
  - **Initial state:** `station = 1`, `playing = false`, `peek = false`, `gate = null` (no check awaiting), bars hidden. All lamps grey except station 1 (yellow).
  - **Controls:**
    1. **Run / Pause:** toggles autoplay (`setTimeout` 1100ms per step; clear on pause/unmount). At station 8, clicking Run resets to station 1 and starts playing. Any focus moving inside the dashboard, or the user pressing Step, pauses autoplay.
    2. **Step →:** advances one station. Disabled at station 8 ("End of the line").
    3. **Reset:** returns to station 1, clears playing and gate, hides bars.
    4. **Station plates (1–8):** clickable/tappable jump targets (pause autoplay, close any gate, set `station` directly). Lamps show done for earlier stations, current for the active one.
    5. **Peek inside switch** (`role="switch"`, aria-checked, aria-controls): unfolds/folds the flap; bars and detail line follow the current station.
  - **Check gate (the "choose the next station" check):** whenever the run **arrives at station 6** (via Step or Run) and the gate has not been answered, autoplay pauses (`playing = false`) and the belt segment leaving station 6 splits into three station signboards: **`ln_f`**, **`wte + wpe`**, **`softmax`**, with a question strip above them: hand-lettered **"Next station?"** and a body-font line *"The belt has left Block 2 with x (1, 5, 64)."* Focus moves to the first signboard; choosing:
    - **`ln_f` (correct):** `gate = 'answered'`; advances to station 7 with a mint lamp; feedback (aria-live): "Right: ln_f once at the top, then the tied head." Focus moves to **"Step →"** (or **"Run"**).
    - **`wte + wpe` (nudge):** stays at station 6; feedback: "Embeddings already happened at station 2; blocks never add them again. What polishes the row before the head?" Signboard stays selectable for retry.
    - **`softmax` (nudge):** stays at station 6; feedback: "Softmax needs logits first. One station to go before the scores exist."
    - Clicking station 7 or 8 directly jumps past the gate without blocking (check is non-punishing; Reset brings the gate back). Pressing Step or Run while the gate is open keeps the gate and pulses the signboards instead of advancing.
  - **Feedback / nudges:**
    - On reaching station 8: "End of the line. The station shapes are Tiny GPT-2's real shapes; this six-candidate table is the hand-worked one."
    - Peek at station 7: "Centred at 0, std ≈ 1 — here norm 7.982."
    - Peek at station 1: "Five token ids; no vectors yet."
  - **Keyboard and tap fallbacks:** every plate, control and signboard is a real `<button>`; station plates form a group with visible focus rings (dashed pen-blue); the SVGs are decorative (`aria-hidden` on glyphs) since all information is in text; stepping announces "Station k of 8, [name], shape [tag]" via aria-live polite only on manual steps (not every autoplay tick); bars have text values beside them; the gate is keyboard-reachable (focus moves into it automatically, Escape does not bypass it but clicking a station plate does); all hover cues have tap equivalents (nothing depends on hover).
  - **Reduced motion:** instant station swaps, no card travel, no bar-grow tween, no highlighter sweep, no lamp pulse; autoplay still works (1.1s per station) because each state is static and information-complete.

- **Copy:**
  - Intro: *"Follow one prompt from token ids to six next-token probabilities."*
  - Hand-lettered heading above the track: **"Run the whole thing."**
  - Paragraph 1 (body, above the track): *"Eight stations, one prompt. Press Step to move the signal card station by station, or Run to watch the whole trip."*
  - Paragraph 2 (body, beside/above the output strip): *"The station shapes are Tiny GPT-2's real shapes. The bar chart is our hand-worked table for 'the cat sat on the' — the same six numbers you will train against in Lesson 5."*
  - Station labels / tags / sub-lines: as listed in **Main visual** (names **"Prompt"**, **"Embed"**, **"Block 1 · attention"**, **"Block 1 · MLP"**, **"Block 2 · attention"**, **"Block 2 · MLP"**, **"ln_f"**, **"Tied head"**; tags `ids (1, 5)`, `x (1, 5, 64)`, `(1, 5, 64)`, `x (1, 5, 64)`, `logits (1, 5, 256)`).
  - Control labels: **"Run"** / **"Pause"**, **"Step →"**, **"Reset"**, **"Peek inside"**, **"Station 3 of 8"**, **"End of the line"**.
  - Output strip: **"the cat sat on the"**, **"Bars open at station 8."**, **`" mat" 0.428`** (`logit 3.0`), **`" rug" 0.235`** (`logit 2.4`), **`" floor" 0.157`** (`logit 2.0`), **`" sofa" 0.096`** (`logit 1.5`), **`" bed" 0.058`** (`logit 1.0`), **`6th: " moon" 0.026 — below the top-5 cut`**, **"top 5 hold 97.4% of the mass"**, **`top pick: " mat" · 42.8%`**.
  - Peek labels: **"peek inside · last position 'the'"** + the per-station lines listed above.
  - Check gate copy: hand-lettered prompt **"Next station?"** + body line *"The belt has left Block 2 with x (1, 5, 64)."*; signboards **"ln_f"**, **"wte + wpe"**, **"softmax"**.
  - Caption / bridge at the end: *"That is the whole forward pass. Next lesson: measure the surprise, and nudge every weight."*
  - **Prose count:** 83 words (intro + heading + paragraphs + bridge), excluding labels, readouts, check copy, feedback strings and code.

- **Check yourself:**
  - **Format:** choose-the-next-station — a physical signal halt at station 6 where the belt forks into three station signboards (`ln_f`, `wte + wpe`, `softmax`) drawn on the track; learner taps the next station (not an MCQ card, not a list of sentences).
  - **Exact prompt:** hand-lettered **"Next station?"** + body line *"The belt has left Block 2 with x (1, 5, 64)."*
  - **Options / answer:** `ln_f` — **correct** (advance to station 7); `wte + wpe` and `softmax` — gentle nudge, stay at station 6 and retry.
  - **Reveal on correct:** "Right: ln_f once at the top, then the tied head." Station 7 lights up with a mint lamp and its tag `x (1, 5, 64)`; a pencil note beside it reads **"ln_f once at the very end — then the tied head."**
  - **Gentle nudges:** see gate strings above (`wte + wpe`: "Embeddings already happened at station 2; blocks never add them again. What polishes the row before the head?"; `softmax`: "Softmax needs logits first. One station to go before the scores exist.").
  - **Keyboard / tap:** signboards are buttons; focus lands on the first when the gate opens; Enter/Space selects; retry allowed; jumping directly to a later station plate is an accepted non-blocking bypass.

- **Python snippet:** `lesson4/gpt.py` — expected output: `(1, 5, 256) [-0.035  0.046 -0.018]` then `[0.4281 0.2349 0.1575 0.0955 0.0579 0.026 ] 0.974`. (The first line's last-three-logit values come from the seeded stand-in weights; shapes are the real Tiny GPT-2 shapes. The second line is the canonical softmax.)
  ```python
  # gpt.py — the whole forward pass: ids (B, T) -> logits (B, T, 256)
  import numpy as np
  SQRT2PI = np.sqrt(2 / np.pi)

  def ln(x, g, b, eps=1e-5):
      mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
      return g * (x - mu) / np.sqrt(var + eps) + b

  def gelu(x):
      return 0.5 * x * (1 + np.tanh(SQRT2PI * (x + 0.044715 * x**3)))

  def attn(x, p, nh=4):                       # x: (B, T, 64) -> (B, T, 64)
      B, T, C = x.shape; d = C // nh
      qkv = x @ p['c_attn'] + p['b_attn']                            # (B, T, 192)
      q, k, v = qkv.reshape(B, T, 3, nh, d).transpose(2, 0, 3, 1, 4) # each (B, 4, T, 16)
      s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d)                   # (B, 4, T, T)
      s = s + np.triu(np.full((T, T), -1e10), 1)                     # no peeking ahead
      w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
      y = (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C)             # (B, T, 64)
      return y @ p['c_proj'] + p['b_proj']

  def block(x, p):
      x = x + attn(ln(x, p['g1'], p['b1']), p)                       # read  + add
      m = gelu(ln(x, p['g2'], p['b2']) @ p['c_fc'] + p['b_fc']) @ p['m_proj'] + p['m_bias']
      return x + m                                                   # think + add

  def gpt_forward(ids, P):                    # ids: (B, T) ints in 0..255
      B, T = ids.shape
      x = P['wte'][ids] + P['wpe'][:T]                               # (B, T, 64)
      for p in P['blocks']:
          x = block(x, p)                                            # (B, T, 64)
      x = ln(x, P['gf'], P['bf'])                                    # ln_f -> (B, T, 64)
      return x @ P['wte'].T                                          # tied -> (B, T, 256)

  def softmax(z):
      e = np.exp(z - z.max(-1, keepdims=True))
      return e / e.sum(-1, keepdims=True)

  rng = np.random.default_rng(0)
  w = lambda *s: rng.standard_normal(s) * 0.02
  C, H, V = 64, 256, 256
  P = {'wte': w(V, C), 'wpe': w(64, C), 'gf': np.ones(C), 'bf': np.zeros(C), 'blocks': [
      {'c_attn': w(C, 3 * C), 'b_attn': np.zeros(3 * C), 'c_proj': w(C, C), 'b_proj': np.zeros(C),
       'c_fc': w(C, H), 'b_fc': np.zeros(H), 'm_proj': w(H, C), 'm_bias': np.zeros(C),
       'g1': np.ones(C), 'b1': np.zeros(C), 'g2': np.ones(C), 'b2': np.zeros(C)} for _ in range(2)]}
  ids = np.array([[116, 104, 101, 32, 99]])   # five ids in 0..255: "t h e ␣ c", shape (1, 5)
  logits = gpt_forward(ids, P)
  print(logits.shape, logits[0, -1, :3].round(3))
  canon = softmax(np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2]))
  print(canon.round(4), canon[:5].sum().round(3))
  ```
  - Point at: **`gpt_forward(ids, P)`** (the 6-line spine of the whole course: embed → loop blocks → `ln_f` → tied head), and **`qkv.reshape(B, T, 3, nh, d).transpose(2, 0, 3, 1, 4)`** (the multi-head split; `scores` is `(B, 4, T, T)` and the `-1e10` causal mask is added before softmax). `ids` is a stand-in five-id batch (`"t h e ␣ c"` bytes) so the printed tensor shape is `(1, 5, 256)`; the canonical table treats `"the cat sat on the"` as five hand-worked tokens. In the hands-on Tiny GPT-2 lab run the tokenizer is raw bytes (vocab 256), so this prompt is 19 bytes there — same function, `T = 19`; mention this once where the lab JSON is wired.

- **Numbers:** all verified with `python3` + NumPy 2.5.4.
  - **Station shapes (Tiny GPT-2, B = 1, T = 5):** ids `(1, 5)` → `x (1, 5, 64)` → per block: `ln_1 (1, 5, 64)`; `c_attn (1, 5, 64) @ (64, 192)` → q, k, v each `(1, 5, 64)` → per-head `(1, 4, 5, 16)`; `scores (1, 4, 5, 5)`; masked-softmax weights `(1, 4, 5, 5)`; merged `(1, 5, 64)`; `c_proj` add → `(1, 5, 64)`; `ln_2`; `c_fc` → `(1, 5, 256)`; GELU `(1, 5, 256)`; MLP `c_proj` → `(1, 5, 64)`; add → `(1, 5, 64)` → `ln_f` → `x (1, 5, 64)` → `last row (64,) @ wte.T (64, 256)` → `logits (1, 5, 256)`. GPT-2 small equivalents: `C = 768`, `nh = 12`, `d = 64`, `scores (1, 12, T, T)`, MLP width `3,072`, `logits (1, T, 50,257)`.
  - **Canonical next-token table** (use exactly this everywhere in 4.3; prompt `"the cat sat on the"`):

    | candidate | `" mat"` | `" rug"` | `" floor"` | `" sofa"` | `" bed"` | `" moon"` |
    | --- | --- | --- | --- | --- | --- | --- |
    | logit | 3.0 | 2.4 | 2.0 | 1.5 | 1.0 | 0.2 |
    | prob (3 dp) | 0.428 | 0.235 | 0.157 | 0.096 | 0.058 | 0.026 |
    | prob (4 dp) | 0.4281 | 0.2349 | 0.1575 | 0.0955 | 0.0579 | 0.0260 |

    `exp(logits) = [20.0855, 11.0232, 7.3891, 4.4817, 2.7183, 1.2214]`; sum `46.9191`; probs sum to 1. Top-5 sum = `0.9739` → **97.4%**; 6th (`" moon"`) = 0.0260 → below the top-5 cut. `" mat"` = 42.8%; ratio `" mat"` / `" rug"` = `e^(3.0−2.4) = e^0.6 = 1.822`. Correct token `" mat"` → cross-entropy `−ln(0.4281) = 0.848`, perplexity `2.34` (hand-off to Lesson 5.0). Top-5 display = mat, rug, floor, sofa, bed; moon shown only as the pencil 6th footer/stub.
  - **Fallback peek-inside trace** (seed 0, `gpt.py`'s `P` and `ids`, last position "the", per-station L2 norm): embed **0.214** → Block 1 attention **0.231** → Block 1 MLP **0.346** → Block 2 attention **0.374** → Block 2 MLP **0.379** → ln_f **7.982** → logits row **2.563**. `ln_f` output for position 5: mean 0.000, std 0.998, first six values `[-0.809, -1.665, -0.620, 1.267, -1.215, -0.357]` (all five rows have norms 7.982–7.991; std is 0.998 rather than 1.000 only because `eps = 1e-5` is visible against the small 0.02-init variance). These numbers are stand-ins for the peek bars when no lab weights JSON is present; they are not the canonical table's scores.
  - **Lab JSON wiring (lead wires):** if `src/data/gpt2/lab-weights.json` exists with fields `{config: {vocab_size, block_size, n_embd, n_head, n_layer}, wte[256][64], wpe[64][64], blocks: [{ln_1: {g, b}, c_attn: {w, b}, c_proj: {w, b}, ln_2: {g, b}, c_fc: {w, b}, mlp_c_proj: {w, b}} × 2], ln_f: {g, b}}`, run the same forward once at module load and use its per-station last-position vectors + norms in the peek flap; otherwise use the exported seed-0 trace in `l4-dryrun.json`. Shapes and station labels are identical either way; the final six-candidate bar display is always the canonical table above.

- **Hand-drawn details:**
  1. Torn luggage tags hanging off each station plate with the output shape in body font (`ids (1, 5)`, `(1, 5, 64)`, `(1, 5, 256)`) — the shape physically travels with the signal card.
  2. Pen-blue belt segments with arrowheads that ink in solid behind the travelled signal card; station lamps read as small coloured bulbs plus text state ("not yet", hidden visually by lamp colour + station number highlight + counter line so state never depends on colour alone — add a tiny pencil tick under done stations).
  3. The top-5 bar chart drawn as five paper bars filling with highlight yellow, each carrying the pencil logit note (`logit 3.0`), the footer 6th stub in pencil, and a hand-swept highlighter mark + **"top pick"** arrow on `" mat"`.
  4. The station-6 gate signboards: three small railway station name-boards on posts (wooden rough rectangles on short posts, **`ln_f`**, **`wte + wpe`**, **`softmax`**) planted where the belt forks, with a hand-lettered **"Next station?"** strip and a body-font note floating above them.

- **Avoid:** showing the canonical six-candidate table as if it came out of the seed-0 Tiny GPT-2 head (state clearly that shapes are real and the bar table is hand-worked); showing all six bars equally (top-5 display only, with moon as a footer); starting the user at station 8 with bars already visible (the build-up is the point); letting autoplay tick announcements flood screen readers; using emoji; blocking direct station jumps (the check must stay non-punishing); letting "Step" advance past the gate silently; using raw byte-length 19 instead of hand-worked T = 5 in the station tags.

- **Implementation hints:** `src/chapters/gpt2/L4Ch3DryRun.tsx`; `src/lib/gpt2/forward.ts` (`ln`, `geluTanh`, `causalAttn`, `block`, `gptForward`, `softmax`, `stationTrace`, plus unit tests against the `gpt.py` printed values and shapes); data `src/data/gpt2/l4-dryrun.json` (`prompt`, `stations` with `{id, name, sub, tag}`, fallback per-station `lastRow` 64 floats + `norm`, `canonical` table) and optional lab weights hook. State: `station (1..8)`, `playing`, `peek`, `gate: 'closed' | 'open' | 'answered'`, `gateNote`. Autoplay via `setTimeout` chain with cleanup; pause on `focusin` inside the dashboard and on manual station clicks; when `nextStation === 6` (arriving at station 6) or when a Step/Run tries to leave station 6 with `gate !== 'answered'`, open the gate (pause, focus first signboard). Lamps: `done` for `i < station`, `current` for `i === station`; counter text `Station ${station} of 8`; `aria-live="polite"` politeness: only manual step/gate strings go to the live region, autoplay updates use `aria-live="off"` counter. Reuse `roughRect`, `roughLine`, `roughArrow`, `roughEllipse` with stable seeds (`l4-3-plate-1…8`, `l4-3-tag-1…8`, `l4-3-belt-1…7`, `l4-3-board-lnf`, `l4-3-board-emb`, `l4-3-board-softmax`, `l4-3-bar-1…5`, `l4-3-flap`). Use `Toggle`-style switch for Peek. Breakpoints: `≥520px` snake track; `≤400px` vertical station list; bars and labels always text-backed. Respect `prefers-reduced-motion` for card travel, bar growth and highlighter sweep; bars must render fully at station 8 in both modes.
