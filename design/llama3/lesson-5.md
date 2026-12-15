# Lesson 5 — Training an 8B recipe  (tab: "Training run")

**Promise:** Measure surprise, send blame back through gate and norm, follow AdamW's warmup-and-cosine clock, and press play on a real Tiny Llama run.

**Story:** Lesson 4's dry run left six odds on the table; training is how Tiny Llama earns them. First, cross-entropy turns the share given to `" quiet"` into one number — surprise (5.0). Then blame rides that number backward through softmax, the SwiGLU gate, the norms and the shared KV heads, one local slope at a time (5.1). AdamW turns those slopes into careful steps, with two running notebooks per weight and a learning-rate clock that warms up and then cools along a cosine (5.2). Finally 5.3 plays back the real Tiny Llama run from `tinyRun.json`: loss falling from 5.51 to 0.07 while the samples settle into `the harbor at dawn was quiet` (5.3).

**Visual world:** Lesson 5 is the harbor's instrument wall — the working end of the boathouse, where every reading is mechanical and brass. Four separate stations, all drawn on the same warm notebook paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`), marker-red (`#C8462F`), highlight (`#F6D64A`) and mint (`#BFE3C6`): (5.0) a brass **gauge board and odometer** with rotary-stepped digit wheels; (5.1) a **hydraulic valve wall** of spoked handwheels, rigid pipes and round pressure dials; (5.2) a **potter's kiln and pyrometer chart** with ceramic cone markers; (5.3) a wall-mounted **weather-station barograph** — a ruled paper roll with sprocket holes, a swinging pen arm and pinned observation slips. Nothing is shared with GPT-2's training desk (no surprise-o-meter or eyebrow dial, no reverse conveyor or torn returns slips, no hiker, cloth notebooks, alarm-clock dial or valley plot, no portable tape recorder or spinning reels). Within Course 02 each station stays clear of 3.2's radio patch bay, 4.0's mixing desk, 4.1's fat-hose plugboard with RUN lever, 2.1's VU compressor and 6.1's pallet rack; 5.2 draws only a formula curve, while 5.3's barograph carries real run data. Brass is rendered with ink outlines, pencil hatching and highlight fills — no new colours. Motifs: sprocket holes, knurled brass rims, pencil ticks, taped paper tags, mint drawn stamps.

**Code thread:** All snippets are NumPy + stdlib only, 13–18 lines, runnable as printed (tested with Python 3 + NumPy 2.5.4):
- `loss.py` (5.0): max-shifted log-softmax and cross-entropy over the canonical six logits; `log_probs = z - np.log(np.exp(z).sum())`, `loss = -log_probs[target]`, `ppl = np.exp(loss)`.
- `backprop.py` (5.1): `dlogits = probs.copy(); dlogits[target] -= 1.0`; `silu(z)` keeps `s = sigmoid(z)` in its own variable and returns both value and derivative; central-difference check.
- `optim.py` (5.2): `lr_at(step, peak, warmup, total)` (linear warmup from 0, cosine down to 0.1 × peak) and `adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.95, eps=1e-8)` with decoupled weight decay.
- `batch.py` (5.3): `ids` as raw bytes `(B, T + 1)`, `x = ids[:, :-1]`, `y = ids[:, 1:]`; prints shapes and the toy byte pairs.
- Shared names: `logits, probs, dlogits (6,)`; `ids (B, T + 1)`, `x, y (B, T)`; dims `B, T, C, H, KV, D, F, vocab`; canon weight names (`emb`, `lm_head`, `wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`, `g1`, `g2`, `g_f`). 5.0 and 5.1 read the hand-worked canonical table from `src/llama3/data.ts`; 5.3 imports every run value from `src/llama3/lab/tinyRun.json` (`config`, `corpus`, `prompt`, `loss_steps`, `checkpoints`, `final_loss`, `next_token`).

**Real result by the end:** The learner can turn six logits into cross-entropy and perplexity, write the softmax gradient and check the SiLU slope numerically, read a warmup-plus-cosine learning rate at any step, run one decoupled AdamW update, slice byte ids into shifted `(x, y)` training pairs, and explain the real Tiny Llama lab run: loss falling from 5.51 to 0.07 over 700 steps while the samples settle into a harbor sentence.

---

## 5.0 — Loss · "How much did the surprise cost?"

- **Intro (one line, shown under the title):** The right answer was quiet. Cross-entropy takes the probability Llama 3 gave it and reads off the surprise.

- **Why this, now:** Lesson 4 ended with six probabilities for `"the harbor at dawn was"`. Before anything can move a weight, those six numbers must collapse into one score that says how much surprise the right answer caused; cross-entropy is that score.

- **Main visual:** **The surprise odometer and gauge board.** One container panel only — a brass instrument board (`RoughBox` seed `ll5-loss-board`, 608 × 200px at 608px) holding a semicircular loss gauge on the left (x 24–248) and a four-wheel brass odometer on the right (x 268–584). No other frames or boxes; steppers, candidate tags, readout plates and check cards sit directly on open paper.
  - **Board:** Above the board, a small brass nameplate reads `prompt "the harbor at dawn was"`; a flag hanging from the board's top edge reads `target " quiet"`.
    - **Loss gauge (left):** a brass semicircular dial with ticks `0`, `1`, `2`, `3`, `4`, label `loss`, and a dark needle sweeping −60° to +60° over that 0–4 scale. The needle points at `0.858` at rest.
    - **Odometer (right):** a brass window with four rolling digit drums (whole nats, tenths, hundredths, thousandths) and a fixed decimal plate, showing `0.858`, engraved title `cross-entropy loss`, and a small plate beneath reading `perplexity 2.36`. A hand-written arrow from the gauge to the wheels reads `loss = -ln p(" quiet")`.
  - **Stepper strip (below the board, left):** label `z(" quiet") = 3.00` in monospace, then four doodled brass knob buttons `-0.5`, `-0.1`, `+0.1`, `+0.5` (each 56 × 44px), then a wider outline button `Reset to canonical` (≥ 44px tall). Each knob moves `z(" quiet")` by its labelled delta and clamps to [0.0, 6.0]; the minus pair is disabled at 0.0, the plus pair at 6.0.
  - **Candidate tags (below the board, right):** six brass-rimmed tags in a row (each ~92 × 40px at 608px), live monospace values: `" quiet" 3.00`, `" calm" 2.50`, `" still" 2.00`, `" empty" 1.40`, `" bright" 0.90`, `" loud" 0.20`. The `" quiet"` tag carries a red punched ring and a small flag `target` (text and shape, never colour alone). Under it a plate reads `p(" quiet") = 0.424`. A hand-written arrow note beside the tags reads `sum stays 10.00 · others shift together`.
  - **Check pair (below, open paper):** see Check yourself — two gauge cards, each a small drawn dial face (not a framed panel).
  - **480px:** Board 480 × 188px; gauge 190px wide, odometer compact with 34px wheels; stepper buttons in one row of four with `Reset to canonical` full-width beneath; candidate tags wrap to 3 × 2; check cards sit side by side at ~228 × 132px.
  - **350px:** The board stacks inside the same single panel: gauge 350 × 112px above the odometer 350 × 92px (total ~228px); candidate tags 3 × 2 with 10px monospace; four steppers stretch across at 44px height, reset button beneath; the two check cards stack full-width as 350 × 104px rows (dial at left, readout at right).
  - **280px:** Board 280 × 216px: gauge 280 × 90px with 9px tick labels; odometer centered with 28px wheels and the perplexity plate below; tags 2 × 3 at 10px monospace; steppers four across at 44px height; reset full-width; check cards stack full-width at 280 × 100px. No horizontal overflow; only SVG gauge text shrinks, nothing clips.
  - **Motion:** On first view with motion allowed, the needle sweeps from 0 to 0.858 in 360ms and the odometer wheels settle with a 60ms stagger; on any stepper or reset press the needle eases to its new angle in 220ms and changed digit drums roll in 180ms; candidate tag text swaps instantly.
  - **Reduced-motion static pose:** Canonical rest, everything drawn: `z(" quiet") = 3.00`, tags `3.00 / 2.50 / 2.00 / 1.40 / 0.90 / 0.20`, `p(" quiet") = 0.424`, wheels `0.858`, `perplexity 2.36`, needle stationary at 0.858, check unanswered. Every change snaps instantly — no sweep, roll or stagger.

- **Interaction:**
  - **State:** `z0` (number in `[0.0, 6.0]`, step `0.1`, initial `3.0`, rounded to one decimal on every change), `pick` (`"A" | "B" | null`, initial `null`).
  - **Derived (`lossState(z0)`):** `others = CANONICAL.logits.slice(1).map(v => v + (CANONICAL.logits[0] - z0) / 5)` (base `[2.5, 2.0, 1.4, 0.9, 0.2] + (3.0 - z0) / 5`); `logits = [z0, ...others]`; `probs = softmax(logits)` (max-shifted); `p = probs[0]`; `loss = -Math.log(p)`; `ppl = 1 / p`. Readout formats: all logits and `z(" quiet")` `toFixed(2)`; `p` and `loss` `toFixed(3)`; `ppl` `toFixed(2)`. Odometer wheels show the four digits of `loss.toFixed(3)` around the fixed decimal plate (one whole-nat drum and three decimal drums; range 0.036–3.927 always fits). Gauge needle angle = `-60 + (loss / 4) * 120` degrees, clamped to `[-60, 60]`.
  - **Controls:** four real `<button>`s with accessible names `lower quiet logit by 0.5`, `lower quiet logit by 0.1`, `raise quiet logit by 0.1`, `raise quiet logit by 0.5` (Enter/Space native; disabled at bounds) and `Reset to canonical` (sets `z0 = 3.0`). Each step adds its delta, clamps to `[0, 6]`, rounds to one decimal, and updates every derived display. No dragging anywhere.
  - **State transitions:** Stepping `+0.1` from canonical moves `" quiet"` to 3.10 and every other logit down 0.02 (`2.48, 1.98, 1.38, 0.88, 0.18`), keeping the six logits summed to 10.00; relevance: softmax depends only on differences, so this is a clean way to shift the target's logit while moving the others together. At `z0 = 0.0` the board reads `p(" quiet") = 0.020`, loss `3.927`, ppl `50.76`; at `z0 = 6.0` it reads `p(" quiet") = 0.964`, loss `0.036`, ppl `1.04` (full verified table under Numbers).
  - **Keyboard/tap & aria:** steppers and reset are native buttons in DOM order (Reset last), each ≥ 44px tall with the shared focus ring; no pointer-only affordance. The check cards are two real buttons (see Check yourself). One visually hidden `role="status" aria-live="polite" aria-atomic="true"` region in the chapter announces the latest action only: on any stepper/reset change, the live summary `z quiet {z0.toFixed(2)}, probability {p.toFixed(3)}, loss {loss.toFixed(3)}, perplexity {ppl.toFixed(2)}` (e.g. after +0.1 from canonical: `z quiet 3.10, probability 0.453, loss 0.791, perplexity 2.21`); on a check press the check feedback + reveal text below. Visible readouts are plain text (not live), so nothing is announced twice.

- **Copy:**
  - **Title (h1):** How much did the surprise cost?
  - **Intro:** The right answer was quiet. Cross-entropy takes the probability Llama 3 gave it and reads off the surprise.
  - **Paragraph 1:** Cross-entropy boils the six odds down to one number: minus the log of the share given to the right token, `" quiet"`.
  - **Paragraph 2:** Raise its logit and the share climbs, so surprise falls. Lower it and the cost rises. The other five shift together, keeping their gaps.
  - **Paragraph 3:** Perplexity is e raised to the loss, the same surprise without the logarithm: 2.36 here.
  - **Bridge (end caption):** One score per guess. Next: how blame travels back from it.
  - **Prose word count:** 72 words in Paragraphs 1–3 + Bridge (90 including the Intro; excludes title, labels, code, feedback).
  - **Labels & arrow notes:**
    - Prompt plate: `prompt "the harbor at dawn was"`; target flag: `target " quiet"`.
    - Gauge: `loss`; ticks `0`, `1`, `2`, `3`, `4`.
    - Odometer: `cross-entropy loss`; wheels read `0.858` (live, `loss.toFixed(3)`); plate `perplexity 2.36` (live, `ppl.toFixed(2)`); hand arrow `loss = -ln p(" quiet")`.
    - Stepper: `z(" quiet") = 3.00` (live, `z0.toFixed(2)`); buttons `-0.5`, `-0.1`, `+0.1`, `+0.5`, `Reset to canonical`.
    - Hand arrow note: `sum stays 10.00 · others shift together`.
    - Candidate tags (live): `" quiet" 3.00`, `" calm" 2.50`, `" still" 2.00`, `" empty" 1.40`, `" bright" 0.90`, `" loud" 0.20`; quiet flag `target`; readout plate `p(" quiet") = 0.424` (live, `p.toFixed(3)`).
    - Check prompt: `Which gauge card shows the lower loss?`; card labels `Card A`, `Card B`; card readouts `p(" quiet") = 0.90`, `p(" quiet") = 0.20`; stamps `loss = -ln(0.90) = 0.105`, `loss = -ln(0.20) = 1.609`.
  - **Feedback strings & nudges:**
    - Correct (Card A): `Right: 0.90 costs 0.105; 0.20 costs 1.609.`
    - Miss (Card B), hand-written nudge: `0.20 is the smaller share, so surprise is larger.`
    - Reveal (shown after any pick, in body font): `-ln(0.90) = 0.105; -ln(0.20) = 1.609. More probability on quiet, less surprise.`

- **Check yourself:** Format: **gauge-card visual pair** sitting on open paper under the candidate tags — two small drawn dial cards with brass eyelets, a 0–1 arc and one needle each (Card A's needle near full, Card B's near empty); no bordered quiz panel. Fixed pair, independent of the stepper.
  - Prompt (body font, above the cards): `Which gauge card shows the lower loss?`
  - Options: **Card A** — `p(" quiet") = 0.90` (needle near full) — and **Card B** — `p(" quiet") = 0.20` (needle near empty). Each card is a real `<button>` (min 196 × 132px at 608px, full-width stacked at ≤ 350px, ≥ 44px everywhere) with `aria-label="Card A: p of quiet equals 0.90. Tap if this card has the lower loss."` (Card B mirrored).
  - Answer: **Card A** (`p = 0.90`).
  - On picking A: a mint hand-drawn tick stamp lands on Card A; the stamp `loss = -ln(0.90) = 0.105` appears on Card A and the pencil stamp `loss = -ln(0.20) = 1.609` appears on Card B; feedback shows the correct line; the reveal line appears below.
  - On picking B: the hand-written nudge `0.20 is the smaller share, so surprise is larger.` appears in pencil (no red X, no "Wrong", no mark on Card B); both stamps `loss = -ln(0.90) = 0.105` and `loss = -ln(0.20) = 1.609` appear so the comparison is visible, and the reveal line appears. Picking Card A afterwards moves the mint tick to A and shows the correct feedback.
  - Reveal (body font, under both cards): `-ln(0.90) = 0.105; -ln(0.20) = 1.609. More probability on quiet, less surprise.`
  - Keyboard/tap: cards are native buttons, Tab-reachable, Enter/Space select; mint tick is a drawn SVG stamp paired with visible text, so colour is never the only cue. Retries stay open forever: both cards remain enabled and re-picking re-announces the feedback through the single polite status region.

- **Python snippet:** `loss.py` — tested with `python3` (NumPy 2.5.4). Shapes: `logits (6,)`, `probs (6,)`; `loss` and `ppl` scalars.
```python
# loss.py — cross-entropy from the canonical six logits
import numpy as np

logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # (6,) one row of scores
target = 0                                           # " quiet" (index 0)

z = logits - logits.max()                            # shift: max becomes 0
log_probs = z - np.log(np.exp(z).sum())              # (6,) stable log-softmax
loss = -log_probs[target]                            # scalar: surprise at " quiet"
ppl = np.exp(loss)                                   # scalar: perplexity

np.set_printoptions(precision=3, suppress=True)
print("probs", np.exp(log_probs))                    # six odds, sum to 1
print(f"loss={loss:.3f} ppl={ppl:.2f}")
```
  - **Expected output (actual run):**
    ```
    probs [0.424 0.257 0.156 0.086 0.052 0.026]
    loss=0.858 ppl=2.36
    ```
  - **Point at:** `log_probs = z - np.log(np.exp(z).sum())` (subtracting the max and then the log-sum-exp keeps every `exp` finite; the six log-probabilities come straight out) and `loss = -log_probs[target]` (cross-entropy reads only the target's entry; the other five matter only through the sum that sets the shares).

- **Numbers:** Every value verified with Python 3 + NumPy 2.5.4 (blueprint computation + the snippet above, actually run).
  - Canonical distribution (BRIEF § "One canonical next-token distribution"; `CANONICAL` in `src/llama3/data.ts`): prompt `"the harbor at dawn was"` (22 characters); candidates `[" quiet", " calm", " still", " empty", " bright", " loud"]`; `logits = [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]` (sum 10.0); full probs `[0.423805, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772]` (display `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]`); target index 0, `" quiet"`; `loss = -ln(0.423805) = 0.858481` → `0.858`; `ppl = e^loss = 2.35957` → `2.36`.
  - Check pair (BRIEF § 5.0 readings): `-ln(0.90) = 0.1053605` → `0.105`; `-ln(0.20) = 1.6094379` → `1.609`.
  - Stepper rule (blueprint computation, actually run): `z0` in `[0.0, 6.0]` step `0.1`; `others = [2.5, 2.0, 1.4, 0.9, 0.2] + (3.0 - z0) / 5`, so the six logits keep sum 10.00. Verified states (display rounding: logits 2dp, `p` 3dp, `loss` 3dp, `ppl` 2dp):

    | `z0` | other five logits | `p(" quiet")` | `loss` | `ppl` |
    | --- | --- | --- | --- | --- |
    | 0.0 | 3.10, 2.60, 2.00, 1.50, 0.80 | 0.020 | 3.927 | 50.76 |
    | 1.0 | 2.90, 2.40, 1.80, 1.30, 0.60 | 0.063 | 2.772 | 15.99 |
    | 2.0 | 2.70, 2.20, 1.60, 1.10, 0.40 | 0.181 | 1.707 | 5.51 |
    | 3.0 | 2.50, 2.00, 1.40, 0.90, 0.20 | 0.424 | 0.858 | 2.36 |
    | 4.0 | 2.30, 1.80, 1.20, 0.70, 0.00 | 0.709 | 0.343 | 1.41 |
    | 5.0 | 2.10, 1.60, 1.00, 0.50, -0.20 | 0.890 | 0.116 | 1.12 |
    | 6.0 | 1.90, 1.40, 0.80, 0.30, -0.40 | 0.964 | 0.036 | 1.04 |

  - Gauge scale `0…4`; needle angle `-60° + (loss / 4) × 120°` (max loss 3.927 stays on scale). Odometer wheels show the four digits of `loss.toFixed(3)` (0.036–3.927; the decimal plate is fixed). `p`, `loss`, `ppl` come from `softmax(logits)` with max shift; no value is typed by hand in the component.
  - Snippet output: `probs [0.424 0.257 0.156 0.086 0.052 0.026]` and `loss=0.858 ppl=2.36`.

- **Hand-drawn details:** (1) A red punched ring and a small flag reading `target` clipped to the `" quiet"` tag, so the right answer never depends on colour. (2) Knurled tick marks and a drawn decimal-point plate on the odometer housing, with a pencil arrow from the gauge labelled `loss = -ln p(" quiet")`. (3) A short yellow highlighter swipe under the word `target` on the board's flag. (4) Two gauge cards with brass eyelets and one red needle each; a mint drawn tick stamp lands on the lower-loss card while a pencil value stamp lands on the other.

- **Avoid:** Do not reuse GPT-2 5.0's surprise-o-meter, draggable brass weight, probability bars, eyebrow dials, ruler slider or receipt slip — the only moving parts here are stepper buttons, digit wheels and a needle. Do not make bar heights encode logits (there are no bars). Do not call high loss "wrong": a right answer can still be a surprise, and the copy says cost/surprise only. Do not introduce temperature, top-p or sampling (Lesson 6). Do not show `NaN`/`inf`; the stepper range keeps loss in `[0.036, 3.927]`. Do not put the gauge cards or tags inside extra frames (one container panel only: the board).

- **Implementation hints:** File `src/llama3/chapters/lesson5/Ch5_0Loss.tsx`; `import "./lesson.css";`. Root `div.ll5-loss` with `container-type: inline-size`; prefix every class and keyframe `.ll5-` and every custom property `--ll5-` inside `lesson.css`. State `z0` (number), `pick` (`"A" | "B" | null`), `status` (string); import `lossState` from `./parts`; pure helper `lossState(z0)` in `parts.tsx` returning `{ logits, probs, p, loss, ppl }`, built from `CANONICAL` imported from `../../data` (base logits, tokens, target; do not retype). Write a local max-shifted `softmax(logits)` in `parts.tsx`; do not use `softmaxAt` here (it applies a temperature to the fixed canonical logits). Stepper handler: `setZ0(z => clamp(Math.round((z + d) * 10) / 10, 0, 6))`. Odometer wheels: four digit columns each rendering 0–9 stacked, translated by `-digit * 1em` with `transition: transform 180ms ease-out` declared only inside `@media (prefers-reduced-motion: no-preference)`; needle rotation via inline `transform: rotate(deg)` with the same motion gate. Single board panel: `RoughBox` from `../../../components/Doodle` (seed `ll5-loss-board`) with width/height from Main visual. Vector art: `Sketch` from `../../../components/Doodle` + `roughEllipse`/`roughLine`/`roughArrow`/`roughRect` from `../../../lib/rough` (stable seeds `ll5-loss-gauge`, `ll5-loss-needle`, `ll5-loss-cardA`, `ll5-loss-cardB`) for dials, arcs and card eyelets; `Swoosh` from `../../../components/Doodle` (seed `ll5-loss-swoosh`, `color="#F6D64A"`) for the swipe under `target`. Shared UI: `Py`, `MarginNote` from `../../../gpt2/kit/ui`; `CodeBlock` from `../../../gpt2/kit/CodeBlock` for the tested snippet. Single polite live region: render one visually hidden `<p role="status" aria-live="polite" aria-atomic="true">{status}</p>`; set `status` on stepper/reset (summary string) or check press (feedback + reveal); visible readouts are plain text outside the live region. Container queries at 480 / 350 / 280px per Main visual; at 280px cards stack full-width and steppers stay four across (min 44px tall).

---

## 5.1 — Backprop · "Only the chosen path gets blame."

- **Intro (one line, shown under the title):** Blame flows back through every add, norm, gate, and rotation. It starts at softmax: probability minus one-hot.

- **Why this, now:** 5.0 gave one number for one guess. Every weight in Tiny Llama — norms, the SwiGLU gate and up path, residual adds, the shared KV heads — needs to know its part in that number, so blame must flow backward and pick up a local slope at each component.

- **Main visual:** **The hydraulic valve wall.** Open paper, no container panel and no boxes: a rigid brass pipe manifold with five spoked handwheel valves, each with its own small round pressure dial, and a wider local-derivative gauge plate that opens beneath the wall for the selected valve.
  - **Header pipe (608 × 54px):** a double-line rigid pipe runs across the full width with five drawn arrowheads pointing left and hand-lettered label `blame flows backward ←`. At the right end a pump tee is labelled `from loss · dL/dh in`; at the left end an outlet arrow is labelled `to the first layer`.
  - **Valve stations (row of five, each ~112 × 152px at 608px):** from left to right `GQA`, `RMSNorm`, `SiLU gate`, `up path`, `add`. Each station is a real `<button>` containing: a spoked brass handwheel (54px circle), a short vertical pipe stub joining the header, a mini pressure dial (46px circle) with a needle and a monospace reading (`GQA 2.000`, `RMSNorm 0.680`, `SiLU gate 0.928`, `up path 0.731`, `add 1.000` at rest), and its name label below. The open station gets a red crayon ring around its wheel and a heavier underline (not colour alone: ring + underline + `aria-pressed="true"`).
  - **Control row (under the stations):** left, the shared `Toggle` `Detach gate` (`off` / `on`, default `off`); right, the shared `Slider` `upstream gradient` (min `0.00`, max `2.00`, step `0.05`, default `1.00`, end labels `0.00` / `2.00`) with readout `P = 1.00`. The slider is drawn as a brass pump handle beside the intake tee; the farther right its knob, the more pressure enters from the loss end.
  - **Local-derivative gauge plate (open paper, under the controls, ~608 × 176px):** left, a large round dial (96px) whose needle deflection is `reading / (2 × slopeAtP1) × 240°` centered at bottom (so the default `P = 1.00` sits at half scale and `P = 2.00` pegs the dial); right, the exact formulas and numbers for the open valve in body/monospace text. Plates (exact lines, with live `reading = slope × P` formatted `toFixed(3)`):
    - **RMSNorm:** `y = g · x / rms(x)` / `x = [1, 2, -1, 0] · g = 1 · rms = 1.225` / `slope on x[0] = (1 / rms) · (1 - y[0]² / C) = 0.680` / `gauge = 0.680 × P = <reading>`.
    - **SiLU gate:** `gate = silu(z) = z · s, with s = sigmoid(z)` / `at z = 1.0: s = 0.731, gate = 0.731` / `dsilu/dz = s · (1 + z · (1 - s)) = 0.928` / `gauge = 0.928 × P = <reading>`.
    - **up path:** `up = x @ w_up → product = gate · up` / `blame to up = blame arriving × gate` / `attached: × 0.731 · detached: × 0.000` / `∂up/∂w_up = x` / `gauge = <0.731 or 0.000> × P = <reading>`.
    - **add:** `x = x + edit → blame goes down both pipes` / `∂(a + b)/∂a = 1 · ∂(a + b)/∂b = 1` / `gauge = 1.000 × P = <reading>`.
    - **GQA:** `forward: one KV head serves H / KV query heads` / `Tiny: 4 / 2 = 2 · 8B: 32 / 8 = 4` / `reverse: dKV = dQ[0] + dQ[1]` / `gauge = 2.000 × P = <reading> (two equal streams merge)`.
  - **Detach gate:** when on, the up-path pipe gets a drawn shut clamp and a tag reading `detached`; the up-path reading becomes `0.000 × P` and its needle drops to zero, while `SiLU gate` still reads `0.928 × P` (its own slope did not change) and `add` still reads `1.000 × P`. Toggling off restores `0.731 × P`.
  - **Check sign slot (right end of the wall / below the plate):** see Check yourself — a brass plate with a routed rectangular slot and three sign chips on open paper.
  - **480px:** Stations sit in the same five-across row with 92px columns (handwheels 46px, mini dials 40px); control row wraps slider beneath the toggle; plate dial 84px beside the formula lines; check chips in one row.
  - **350px:** Stations wrap into a 3 + 2 grid (buttons ≥ 104 × 132px); the header pipe simplifies to one long left-pointing arrow rail labelled `blame flows backward ←` with the intake label at right; plate stacks dial above formulas; check chips three across at 44px height.
  - **280px:** Stations become a 2-column × 3-row grid (each button ~132 × 118px, handwheel 42px, mini dial 36px); header rail 280px wide; plate dial shrinks to 72px and formula lines wrap at 11px monospace; three chips fit one row at 44px height (min width 72px). No sideways overflow.
  - **Motion:** On first view with motion allowed, header pipe and drop pipes draw on via stroke-dasharray (320ms) and mini needles settle in 260ms; on valve click the plate cross-fades in 140ms and the large needle eases 200ms; on slider or toggle changes mini and large needles track in 180ms. Digit readouts update instantly.
  - **Reduced-motion static pose:** Open valve `SiLU gate`, `Detach gate` off, `P = 1.00`; pipes and all five stations drawn; mini readings `RMSNorm 0.680`, `SiLU gate 0.928`, `up path 0.731`, `add 1.000`, `GQA 2.000`; plate shows the SiLU gate lines with `gauge = 0.928 × P = 0.928`; check unanswered. Every click, toggle and slider change swaps content and needle positions instantly with no transitions.

- **Interaction:**
  - **State:** `openValve` (`"norm" | "gate" | "up" | "add" | "gqa"`, initial `"gate"`), `detached` (boolean, initial `false`), `P` (number in `[0, 2]`, step `0.05`, initial `1`), `pick` (`"-0.576" | "+0.424" | "+0.576" | null`, initial `null`).
  - **Constants & derived readings (at `P`):** `normSlope = 0.680414`, `gateSlope = 0.927671`, `gateVal = 0.731059`; `upSlope = detached ? 0 : gateVal`; `addSlope = 1`; `gqaMerge = TINY.heads / TINY.kvHeads = 2`. For each valve, `reading = slope × P`, displayed `toFixed(3)`; mini and large dial needles use `normalized = reading / (2 × slopeAtP1)` clamped to `[0, 1]` (slopeAtP1: norm 0.680414, gate 0.927671, up 0.731059, add 1, gqa 2). At `P = 1.00`: RMSNorm `0.680`, SiLU gate `0.928`, up path `0.731` (`0.000` detached), add `1.000`, GQA `2.000`; at `P = 0.00` all read `0.000`; at `P = 2.00`: RMSNorm `1.361`, SiLU gate `1.855`, up path `1.462` (`0.000` detached), add `2.000`, GQA `4.000`.
  - **Controls:** five station `<button>`s with `aria-pressed` on the open one (Tab reaches all five in DOM order; Enter/Space opens); shared `Slider` `id="ll5-bp-upstream"` (`label="upstream gradient"`, `min={0}`, `max={2}`, `step={0.05}`, `minLabel="0.00"`, `maxLabel="2.00"`, `valueText` = `"P = " + P.toFixed(2)`, which also becomes the input's `aria-valuetext`; arrows, PageUp/Down, Home/End work natively); shared `Toggle` `Detach gate` (`role="switch"`, `aria-checked`, `offText="off"`, `onText="on"`).
  - **State transitions:** Clicking a station sets `openValve` and swaps the plate to that valve's lines and large dial; the red ring moves with it. Flipping `Detach gate` on/off changes only `upSlope` and therefore only the `up path` reading/needle (and the `detached` clamp tag + plate line `attached: × 0.731 · detached: × 0.000`, where the active option is bold with a drawn bracket; not colour alone). Moving the slider scales every reading and needle live and rewrites the `<reading>` slot in the plate. The check slot is independent of these controls (fixed canonical values).
  - **Keyboard/tap & aria:** every valve, toggle, slider and chip is a native operable control with the shared focus ring; no drag or hover is required. One visually hidden `role="status" aria-live="polite" aria-atomic="true"` region announces only the latest action: on opening a valve `{name} gauge {reading.toFixed(3)}` (e.g. `RMSNorm gauge 0.680` at P = 1.00); on toggling the gate `up path detached, gauge 0.000` / `up path attached, gauge {reading.toFixed(3)}` (e.g. `up path attached, gauge 0.731` at P = 1.00); on slider release (native `change` event or pointer-up/key-up, not every step, since the shared `Slider` fires `onChange` per step) `upstream gradient {P.toFixed(2)}, {open valve} gauge {reading.toFixed(3)}` (e.g. `upstream gradient 1.40, SiLU gate gauge 1.299` with SiLU gate open); on check press the check feedback + reveal. Visible text sits outside the live region so nothing is announced twice.

- **Copy:**
  - **Title (h1):** Only the chosen path gets blame.
  - **Intro:** Blame flows back through every add, norm, gate, and rotation. It starts at softmax: probability minus one-hot.
  - **Paragraph 1:** Every operation on the forward path gets a local slope, and blame multiplies by it on the way back.
  - **Paragraph 2:** At the logits, the right token's gradient is its probability minus one; the other five keep just their probability.
  - **Paragraph 3:** Click a valve to read its slope. The SiLU gate keeps sigmoid s plain. Detach the gate and the up path's slope drops to zero.
  - **Paragraph 4:** The upstream slider sets the pressure arriving from the loss. At zero, nothing moves.
  - **Bridge (end caption):** Every weight has a slope. Next: how far does AdamW step?
  - **Prose word count:** 88 words in Paragraphs 1–4 + Bridge (105 including the Intro; excludes title, labels, code, feedback).
  - **Labels & arrow notes:**
    - Header pipe: `blame flows backward ←`; right intake `from loss · dL/dh in`; left outlet `to the first layer`.
    - Station names (left to right): `GQA`, `RMSNorm`, `SiLU gate`, `up path`, `add`; mini dial readings (live, `toFixed(3)`): `GQA 2.000`, `RMSNorm 0.680`, `SiLU gate 0.928`, `up path 0.731`, `add 1.000` at rest.
    - Detach toggle: `Detach gate` (`off` / `on`); pipe tag `detached`; plate option line `attached: × 0.731 · detached: × 0.000`.
    - Upstream slider: `upstream gradient` (end labels `0.00` / `2.00`); readout `P = 1.00` (live, `P.toFixed(2)`).
    - Plate lines (formulas verbatim as listed in Main visual, with live `<reading>` values; default `SiLU gate`: `gauge = 0.928 × P = 0.928`).
    - Check prompt: `Which value drops into the slot for the correct logit, z(" quiet")?`; plate label `gradient on z(" quiet")`; chips `-0.576`, `+0.424`, `+0.576`; reveal row `dlogits = [-0.576, +0.257, +0.156, +0.086, +0.052, +0.026]`; brackets `p - 1` under the first value and `+p` under the other five.
  - **Feedback strings & nudges:**
    - Correct (`-0.576`): `Right: 0.424 - 1 = -0.576; a negative gradient means gradient descent raises quiet's logit.`
    - Miss (`+0.424`), hand-written nudge: `0.424 is only p; the target also subtracts 1.`
    - Miss (`+0.576`), hand-written nudge: `Subtract 1 from 0.424: the sign goes negative.`
    - Reveal (body font, shown after any pick): `dlogits(" quiet") = p - 1 = 0.424 - 1 = -0.576; the other five stay +p.`

- **Check yourself:** Format: **inline brass sign slot** on the wall's right-hand end, below the gauge plate — no quiz card. Prompt in body font above a brass plate labelled `gradient on z(" quiet")`:
  - Prompt: `Which value drops into the slot for the correct logit, z(" quiet")?`
  - Options: three brass sign chips, each a real `<button>` (≥ 96 × 44px at 608px, ≥ 72 × 44px at 280px): `-0.576`, `+0.424`, `+0.576`. The routed slot beside them starts with a pencil `?`.
  - Answer: **`-0.576`** (`p - 1`).
  - On picking `-0.576`: the chip seats in the slot with a click (visual seat; no sound required), a mint drawn tick stamp lands on the plate, the feedback shows the correct line, and the reveal row `dlogits = [-0.576, +0.257, +0.156, +0.086, +0.052, +0.026]` appears with the pencil bracket `p - 1` under the first value and `+p` under the other five.
  - On picking `+0.424`: the chip does not seat (slot keeps `?`); the hand-written nudge `0.424 is only p; the target also subtracts 1.` appears; the reveal row appears in pencil with `-0.576` circled and the reveal line below (no red X, no "Wrong", no mark on the chip).
  - On picking `+0.576`: same flow with the hand-written nudge `Subtract 1 from 0.424: the sign goes negative.` and the same pencil reveal row.
  - After a miss, tapping `-0.576` seats the chip, adds the mint tick stamp, changes the reveal row to ink, and shows the correct feedback. All three chips stay enabled at all times; retries are free.
  - Keyboard/tap: chips are native buttons in DOM order, Tab-reachable, Enter/Space select; mint tick is a drawn SVG stamp plus visible text, never colour alone. Feedback + reveal are announced once through the chapter's single polite status region.

- **Python snippet:** `backprop.py` — tested with `python3` (NumPy 2.5.4). Shapes: `logits (6,)`, `probs (6,)`, `dlogits (6,)`; `silu(z)` returns two scalars `(value, derivative)`; `num` scalar.
```python
# backprop.py — blame at the logits, and a local slope for the gate
import numpy as np

logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # (6,) canonical row
target = 0                                           # " quiet"
z = logits - logits.max()
probs = np.exp(z) / np.exp(z).sum()                  # (6,)
dlogits = probs.copy()
dlogits[target] -= 1.0                               # (6,) p - one-hot

def silu(z):
    s = 1.0 / (1.0 + np.exp(-z))                     # keep sigmoid in s
    return z * s, s * (1.0 + z * (1.0 - s))          # value, derivative

z0, eps = 1.0, 1e-6
num = (silu(z0 + eps)[0] - silu(z0 - eps)[0]) / (2 * eps)   # numerical slope
print("dlogits", np.round(dlogits, 3))
print(f"silu'(1.0) slope={silu(z0)[1]:.4f} numeric={num:.4f}")
```
  - **Expected output (actual run):**
    ```
    dlogits [-0.576  0.257  0.156  0.086  0.052  0.026]
    silu'(1.0) slope=0.9277 numeric=0.9277
    ```
  - **Point at:** `dlogits[target] -= 1.0` (the single subtraction that turns probabilities into blame: only the chosen token gets `p - 1`, the other five keep `+p`) and `s = 1.0 / (1.0 + np.exp(-z))` (the sigmoid kept in its own variable `s`, so `s * (1.0 + z * (1.0 - s))` is unambiguous and matches the central-difference `0.9277`).

- **Numbers:** Every value verified with Python 3 + NumPy 2.5.4 (blueprint computation + the snippet above, actually run).
  - Canonical probs (full, from BRIEF / `CANONICAL` softmax): `[0.423805, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772]`.
  - `dlogits = probs - one-hot(target)`: `[-0.576195, +0.257051, +0.155909, +0.085565, +0.051898, +0.025772]`, displayed `[-0.576, 0.257, 0.156, 0.086, 0.052, 0.026]`. Check values: `p(" quiet") = 0.424` (3dp), `0.424 - 1 = -0.576`; chipped distractors `+0.424` and `+0.576`.
  - SiLU at `z = 1.0`: `s = sigmoid(1.0) = 0.731059`; `silu(1.0) = 1.0 × s = 0.731059` → `0.731`; derivative `s × (1 + z × (1 - s)) = 0.927671` → `0.928`; central difference with `eps = 1e-6` gives `0.9277` (matches to 4dp). The function is kept as `silu(z) = z * s` with `s` its own variable (BRIEF convention).
  - RMSNorm toy (blueprint computation, actually run): `x = [1, 2, -1, 0]`, `C = 4`, `g = 1`; mean square `1.5`; `rms = 1.224745` → `1.225`; `y = x / rms = [0.816497, 1.632993, -0.816497, 0]`; diagonal local slope on coordinate 0 `= (1 / rms) × (1 - y[0]² / C) = 0.680414` → `0.680`. The plate labels this "slope on x[0]" (the full Jacobian also mixes other coordinates).
  - Up path / add / GQA: attached gate multiplier `= gate = 0.731059` → `0.731`; detached `= 0.000`; add slopes `1` on both branches; GQA merge factor `H / KV`: Tiny `4 / 2 = 2` (reading `2.000 × P` for two equal 1.00 query streams) and 8B `32 / 8 = 4` (from `TINY` / `LLAMA3_8B` and BRIEF canon; heads 4 / KV 2 for Tiny, 32 / 8 for 8B).
  - Controls (blueprint design constants): `P` slider `0`–`2.00` step `0.05`, default `1.00`; readings verified at `P = 0.00` (`0.000` all), `1.00` (above), `2.00` (`norm 1.361`, `gate 1.855`, `up 1.462` attached / `0.000` detached, `add 2.000`, `gqa 4.000`), and `P = 1.40` (`gate 1.299`); plate dial full-scale `2 × slopeAtP1` per valve (needle angle `normalized × 240°`, bottom-centered).
  - Snippet output: `dlogits [-0.576  0.257  0.156  0.086  0.052  0.026]` and `silu'(1.0) slope=0.9277 numeric=0.9277`.

- **Hand-drawn details:** (1) Five left-pointing arrowheads drawn along the header pipe in pen-blue with a small pencil pressure gauge at the right-hand pump tee labelled `from loss · dL/dh in`. (2) A red crayon ring around the open valve's handwheel and a heavier pencil underline under its name. (3) A drawn shut clamp with a `detached` tag on the up-path drop pipe when the toggle is on, plus a closed-bracket around the active `detached: × 0.000` option on the plate. (4) On the check plate, a routed rectangular slot with a brass bezel; the seated chip sits flush beside a mint tick stamp, and a pencil bracket `+p` gathers the five non-target gradients in the reveal row.

- **Avoid:** Do not look like GPT-2 5.1: no reverse conveyor belt, returns trolley, receipt-like slips, serrated paper edges or per-token return tickets. Do not look like 4.1's hose plugboard: no fat rubber hoses, brass plugs, RUN lever or vertical level gauge; do not look like 3.2's radio patch bay (no numbered jacks or cords) or 2.1's VU compressor. Do not make "detach gate" zero everything — it zeroes only the up-path branch; the gate valve's own slope stays `0.928`. Do not say gradient descent moves along the gradient: `w ← w - lr × grad`; a negative gradient raises the logit. Do not imply the RMSNorm plate is the entire Jacobian (it is coordinate 0's diagonal slope). Do not confuse `s` (sigmoid) with a step counter, and do not use `L` as a shape. Do not render the check as a bordered quiz panel; it is a slot on the pipe wall.

- **Implementation hints:** File `src/llama3/chapters/lesson5/Ch5_1Backprop.tsx`; `import "./lesson.css";`. Root `div.ll5-bp` with `container-type: inline-size`; prefix every class and keyframe `.ll5-` and every custom property `--ll5-`. State `openValve`, `detached`, `P`, `pick`, plus `status` for the single polite live region. Put pure math in `parts.tsx` (import the helpers from `./parts`): `siluParts(z) → { s, val, slope }` (`s = 1/(1+Math.exp(-z))`), `RMS_TOY = { x: [1,2,-1,0], rms: Math.sqrt(1.5), diag0: 0.6804138174397717 }`, `GQA_MERGE = { tiny: TINY.heads / TINY.kvHeads, big: LLAMA3_8B.heads / LLAMA3_8B.kvHeads }`; import `CANONICAL`, `TINY`, `LLAMA3_8B` from `../../data`; derive `dlogits` from canonical probs and `CANONICAL.target` (or use the verified constant `[-0.576195, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772]` with a unit check). Use `Slider` from `../../../components/Slider` and `Toggle` from `../../../components/Toggle` (the kit's controls are `h-8`: raise the range input to ≥ 36px with a `.ll5-bp input[type="range"] { height: 2.5rem }` rule and wrap the toggle in a 44px hit row); no container panel here, so no `RoughBox`. Vector art: `Sketch` from `../../../components/Doodle`; `roughEllipse`, `roughLine`, `roughArrow`, `roughRect` from `../../../lib/rough` with stable seeds (`ll5-bp-header`, `ll5-bp-wheel-${id}`, `ll5-bp-dial-${id}`, `ll5-bp-plate`); `MarginNote`, `Py`, `ShapeTag` from `../../../gpt2/kit/ui`; `CodeBlock` from `../../../gpt2/kit/CodeBlock` for the tested snippet. Dial needles: inline `transform: rotate(...)`; CSS transitions gated on `@media (prefers-reduced-motion: no-preference)`. Station grid: 5 columns → 3+2 at 350px → 2 columns at 280px via container queries; keep every station button ≥ 44px in both dimensions. The shared `Slider` fires `onChange` per step: announce the summary on the native `change` event (or a wrapper pointer-up/key-up listener) rather than every step, while the input's `aria-valuetext` still tracks each press. Single live region: one visually hidden `<p role="status" aria-live="polite" aria-atomic="true">{status}</p>`; visible feedback stays outside it.

---

## 5.2 — AdamW · "A schedule for a long climb."

- **Intro (one line, shown under the title):** Llama 3 warms up, then follows a cosine slope downward. AdamW keeps two running notebooks for every weight.

- **Why this, now:** 5.1 gave every weight a slope. Turning slopes into steps needs two things: AdamW's per-weight running notebooks and decoupled decay, and a learning-rate clock that starts small, peaks, and cools — so 5.2 builds the kiln that fires the whole training run.

- **Main visual:** **The kiln and pyrometer chart.** Open paper, no container panel: a brick kiln stands at the left with a pyrometer dial, and a hand-ruled firing chart sits beside it; controls, ledger slip and clay check tiles sit below on open paper.
  - **Kiln (left, 172 × 230px at 608px):** brick dome cross-section in ink with pencil mortar lines, an arched doorway with marker-red hachured embers, a shelf holding three small ceramic cones (one upright, one leaning, one slumped) and a hand note `cones bend at heat`. Mounted on the kiln's right shoulder is the **pyrometer**: a brass-rimmed round dial (64px) with ticks `0` and `5e-3`, a needle at the current LR over that 0–5e-3 scale, label `lr`, and live readout `3.00e-3` under it.
  - **Firing chart (right, SVG 416 × 230px at 608px):** hand-ruled axes; plot area ~352 × 178px. x-axis `step` from `0` to `700`, ticks `0`, `350`, `700`; y-axis `lr` from `0` to `yMax = peak × 1.08` (a little headroom above peak), ticks `0` and the current peak value (e.g. `3.00e-3`). Yellow highlighter band shades `0…warmup` labelled `warmup` (hidden when `warmup = 0`); pen-blue polyline plots `lr_at(step)` (exact kink at `warmup`); a dashed pencil horizontal line marks the floor and is labelled `0.1 × peak`; two ceramic **cone markers** sit on the curve: an upright cone at `(warmup, peak)` labelled `peak` and a tipped-over cone at `(700, 0.1 × peak)` labelled `floor 0.1×`. Hand note along the curve: `cosine to 0.1 × peak`. The **firing line** is a marker-red vertical dashed line at the scrubbed step, with a small triangular red stylus nib at `(step, lr)` and a taped paper tag reading `step 40 · lr 3.00e-3` (live: `step {step} · lr {fmtLr(lr)}`; tag flips to the left of the line near the right edge so it never overflows).
  - **Presets row (under the chart):** two doodled plate buttons (≥ 44px tall, `aria-pressed`): `Tiny lab` and `Llama 3-style · peak 3e-4`. The active preset's constants are printed beside it: Tiny lab `β1 0.9 · β2 0.999 · eps 1e-8 · wd 0.01`; Llama 3-style `β1 0.9 · β2 0.95 · eps 1e-8 · wd 0.1`; hand note near the Llama 3-style button: `8B warmup count not published`.
  - **Sliders row:** two shared `Slider`s side by side (296px each at 608px): `peak LR` (min `1e-4`, max `5e-3`, step `1e-4`, default `3e-3`, value shown `3.00e-3`) and `warmup` (min `0`, max `140`, step `5`, default `40`, value shown `40 steps`). A preset's `aria-pressed` stays true only while `(peak, warmup)` equal its defaults (compare peak as integer units of `1e-4`: 30 vs 3; warmup 40).
  - **Scrubber:** full-width native range `step` from `0` to `700` step `1`, default `40`, with pencil ticks at `0`, `350`, `700`; `aria-valuetext="step 40, lr 3.00e-3"`.
  - **Ledger slip (under the scrubber, full width):** a ruled paper slip with a brass paperclip, monospace lines:
    - `ledger · toy weight g_f[0] · start 1.0000 · grad 0.50`
    - `after step 40 · lr 3.00e-3 · w 0.9379 · m 0.4926 · v 0.009807` (live values for the active preset, warmup, peak and step; `lr`, `w`, `m`, `v` formats below).
    - Hand note at the right of the slip: `update k uses lr(k)`.
  - **Check clay tiles (below the ledger):** see Check yourself — three ceramic tiles on open paper.
  - **480px:** Kiln shrinks to 132px wide beside a 332 × 206px chart; presets wrap to their own row with the constant line below; sliders stack full-width; scrubber full-width; ledger slip wraps onto two lines at 12px monospace; tiles one row.
  - **350px:** Kiln becomes a 64px brick-arch glyph to the left of the chart heading; chart spans 350 × 186px (ticks `0`, `350`, `700`, cone labels `peak`, `floor 0.1×`); presets two chips that wrap if needed; sliders stack; ledger slip wraps to three lines at 11px monospace; tiles three across (≥ 44px tall).
  - **280px:** Kiln reduces to a 48px brick-arch glyph at the chart's top-left; chart 280 × 156px, axis text 9px, firing tag abbreviated to `step 40 · lr 3.00e-3` on one line clamped inside; presets wrap as two chips; sliders stack; scrubber full-width; ledger slip wraps to three or four lines at 10.5px monospace; tiles three across at 44px height (min width 76px). No sideways overflow.
  - **Motion:** On first view with motion allowed, the LR curve draws on via stroke-dasharray in 420ms, the warmup highlighter sweeps in 220ms after a 100ms delay, and the firing line settles at step 40. On scrubber movement, preset click or slider change, the firing line and tag slide in 140ms ease-out and the pyrometer needle swings in 180ms ease-out; the curve redraws instantly when `peak` or `warmup` changes; ledger digits and readouts update instantly (no digit rolling — that belongs to 5.0's odometer).
  - **Reduced-motion static pose:** `Tiny lab` preset active, `peak = 3e-3`, `warmup = 40`, `step = 40`; kiln, pyrometer needle at 3e-3, full curve, warmup band, both cone markers, dashed floor, firing line at (40, 3.00e-3) with tag `step 40 · lr 3.00e-3`, ledger `after step 40 · lr 3.00e-3 · w 0.9379 · m 0.4926 · v 0.009807`, check unanswered. Every change snaps instantly — no draw-on, sweep, slide or swing.

- **Interaction:**
  - **State:** `peakUnits` (integer `1…50` in units of `1e-4`, initial `30` → `3e-3`), `warmup` (`0…140` step `5`, initial `40`), `step` (`0…700` step `1`, initial `40`), `tilePick` (`"0" | "3e-4" | "3e-5" | null`, initial `null`), `status` (string). The active preset is derived, not stored: `peakUnits === 30 && warmup === 40` → `"tiny"`, `peakUnits === 3 && warmup === 40` → `"llama"`, else `null`.
  - **Constants (`parts.tsx`):** `TOTAL = 700` (preview horizon shown on the chart's 0–700 step axis — not a claim about 8B's training length); `PRESETS = { tiny: { peakUnits: 30, warmup: 40, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.01 }, llama: { peakUnits: 3, warmup: 40, b1: 0.9, b2: 0.95, eps: 1e-8, wd: 0.1 } }`; `lrAt(step, peak, warmup, total)`:
    - while `step < warmup`: `peak * step / warmup`;
    - otherwise: `x = (step - warmup) / (total - warmup)`, `peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * x)))`.
    (Exact matrix formula; denominator is `total - warmup`, not `total - 1 - warmup`.) When `warmup = 0`, step 0 takes the cosine branch and returns `peak`.
  - **`fmtLr(v)`:** `v === 0 ? "0" : v.toExponential(2)` → outputs `0` as `"0"`, `3e-3` as `"3.00e-3"`, `1.5e-3` as `"1.50e-3"`, `1.65e-3` as `"1.65e-3"`, `3e-4` as `"3.00e-4"`, `3e-5` as `"3.00e-5"`; use it for every LR label (pyrometer readout, y top tick, firing tag, ledger, `aria-valuetext`).
  - **Ledger simulation (pure `ledgerAt(peak, warmup, total, wd, b2, step)`, with `b1 = 0.9` and `eps = 1e-8` fixed for both presets):** start `w = 1.0`, `m = 0`, `v = 0`; for `k = 1…step`: `lrK = lrAt(k, peak, warmup, total)`; `m = b1*m + (1-b1)*0.5`; `v = b2*v + (1-b2)*0.25`; `mh = m / (1 - b1**k)`; `vh = v / (1 - b2**k)`; `w = w * (1 - lrK * wd) - lrK * mh / (Math.sqrt(vh) + eps)`. Return `{ w, m, v, lr: lrAt(step, ...) }`. Display `w.toFixed(4)`, `m.toFixed(4)`, `v.toFixed(6)`. Recompute with `useMemo` keyed on `[peakUnits, warmup, step]` (≤ 700 tiny iterations).
  - **Controls:** preset buttons are native `<button>`s with `aria-pressed`; clicking a preset sets `peakUnits` and `warmup` to its values (leaves `step` unchanged). Sliders: shared `Slider` `id="ll5-kiln-peak"` with `label="peak LR"`, `min={1}`, `max={50}`, `step={1}`, `value={peakUnits}`, `minLabel="1e-4"`, `maxLabel="5e-3"`, `valueText={fmtLr(peakUnits * 1e-4)}` (the visible readout and the input's `aria-valuetext` both show e.g. `3.00e-3`, with the screen-reader label `peak LR` from the kit's `<label htmlFor>`); shared `Slider` `id="ll5-kiln-warmup"` with `label="warmup"`, `min={0}`, `max={140}`, `step={5}`, `value={warmup}`, `minLabel="0"`, `maxLabel="140"`, `valueText` = `warmup + " steps"`. Scrubber: native range input `0…700` step `1` with `aria-label="step"` and `aria-valuetext` = `"step " + step + ", lr " + fmtLr(lr)`.
  - **State transitions:** Changing `peak` or `warmup` clears a preset button unless the values land back on its defaults (30/40 or 3/40). Changing preset or sliders redraws the curve, warmup band, cone markers and y-axis top tick; `step` clamps to `[0, 700]` unchanged. Moving the scrubber updates the firing line, tag, pyrometer needle and ledger. At `step = 0` with warmup > 0, tag shows `step 0 · lr 0`; the ledger reads `after step 0 · lr 0 · w 1.0000 · m 0.0000 · v 0.000000` (no updates applied yet). At `warmup = 0`, the warmup band disappears and `step 0` reads `lr` equal to peak.
  - **Keyboard/tap & aria:** every control is a native button or range input with the shared focus ring; no drag is required (all values are reachable via arrow keys and presets). One visually hidden `role="status" aria-live="polite" aria-atomic="true"` region announces the latest action only: on scrubber release (native `change`, while the input's own `aria-valuetext` tracks each arrow press) `step {step}, lr {fmtLr(lr)}` (e.g. `step 40, lr 3.00e-3`); on preset or slider release `{preset ?? "custom"}, peak {fmtLr(peak)}, warmup {warmup}, step {step}, lr {fmtLr(lr)}` (e.g. `Tiny lab, peak 3.00e-3, warmup 40, step 40, lr 3.00e-3`); on check press the check feedback + reveal. Nothing is announced twice; visible text sits outside the live region.

- **Copy:**
  - **Title (h1):** A schedule for a long climb.
  - **Intro:** Llama 3 warms up, then follows a cosine slope downward. AdamW keeps two running notebooks for every weight.
  - **Paragraph 1:** Learning rate is kiln heat: too hot at first and the first nudge overshoots. Llama 3 warms up linearly, then cools on a cosine to 0.1× peak.
  - **Paragraph 2:** AdamW keeps two notebooks: m, average slope, and v, average squared slope. Their bias-corrected ratio sets the stride; decoupled decay shrinks the weight.
  - **Paragraph 3:** Scrub the firing line. Tiny lab peaks at 3e-3; the Llama 3-style preset uses the published 3e-4 peak. The 8B warmup count is unpublished: set that dial yourself.
  - **Bridge (end caption):** Slopes become steps. Next: press play on the real run.
  - **Prose word count:** 88 words in Paragraphs 1–3 + Bridge (106 including the Intro; excludes title, labels, code, feedback).
  - **Labels & arrow notes:**
    - Kiln: `kiln`; hand note `cones bend at heat`; pyrometer label `lr`; live readout `3.00e-3` (`fmtLr(lr)`).
    - Chart: axis labels `lr` (y) and `step` (x); x ticks `0`, `350`, `700`; y ticks `0`, `3.00e-3` (`fmtLr(peak)`); band label `warmup`; dashed floor label `0.1 × peak`; cone labels `peak`, `floor 0.1×`; hand curve note `cosine to 0.1 × peak`; firing tag `step 40 · lr 3.00e-3` (live: `step {step} · lr {fmtLr(lr)}`).
    - Presets: `Tiny lab`, `Llama 3-style · peak 3e-4`; constant lines `β1 0.9 · β2 0.999 · eps 1e-8 · wd 0.01` and `β1 0.9 · β2 0.95 · eps 1e-8 · wd 0.1`; hand note `8B warmup count not published`.
    - Sliders & scrubber: `peak LR` (`1e-4` / `5e-3`; value `3.00e-3`), `warmup` (`0` / `140`; value `40 steps`), `step` (`0` / `700`).
    - Ledger: `ledger · toy weight g_f[0] · start 1.0000 · grad 0.50`; live line `after step 40 · lr 3.00e-3 · w 0.9379 · m 0.4926 · v 0.009807`; hand note `update k uses lr(k)`.
    - Check prompt: `With warmup, what is the learning rate at step 0?`; tiles `0`, `3e-4`, `3e-5`; reveal `lr(step) = peak × step / warmup while step < warmup, so lr(0) = 0.`
  - **Feedback strings & nudges:**
    - Correct (`0`): `Right: peak × 0 / warmup = 0. A warmup always starts from zero.`
    - Miss (`3e-4`), hand-written nudge: `3e-4 is the peak: warmup starts at zero.`
    - Miss (`3e-5`), hand-written nudge: `3e-5 is the cosine floor, not the starting point.`
    - Reveal (body font, shown after any pick): `lr(step) = peak × step / warmup while step < warmup, so lr(0) = 0.`

- **Check yourself:** Format: **three-tile ceramic pick** sitting on open paper under the ledger — three small kiln tiles drawn as clay tablets with a stamped cone, each a real `<button>` (≥ 88 × 56px at 608px, ≥ 76 × 44px at 280px), no boxed quiz card. Fixed options, independent of the presets and sliders.
  - Prompt (body font, above the tiles): `With warmup, what is the learning rate at step 0?`
  - Options: `0`, `3e-4`, `3e-5`. Answer: **`0`**.
  - On picking `0`: a mint drawn tick stamp lands on the `0` tile; the correct feedback appears; the reveal line appears in ink beneath the tiles.
  - On picking `3e-4`: the tile receives no mark (no red X, no "Wrong"); the hand-written nudge `3e-4 is the peak: warmup starts at zero.` appears; the reveal line appears in pencil beneath the tiles; all tiles stay enabled.
  - On picking `3e-5`: same flow with the hand-written nudge `3e-5 is the cosine floor, not the starting point.` and the pencil reveal line.
  - After a miss, tapping `0` stamps the mint tick, sets the reveal line in ink, and shows the correct feedback. Retries are free and unlimited.
  - Keyboard/tap: three native buttons in DOM order, Tab-reachable, Enter/Space select; mint tick is a drawn SVG stamp plus text, never colour alone. Feedback + reveal are announced once through the chapter's single polite status region.

- **Python snippet:** `optim.py` — tested with `python3` (NumPy 2.5.4). Scalars throughout; `lr_at(step, peak, warmup, total)` returns a scalar; `adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.95, eps=1e-8)` returns `(w, m, v)`. The snippet runs the Llama 3-style clock (peak `3e-4`, preview warmup `40`, total `700`) and one AdamW step with Llama 3's constants (β1 0.9, β2 0.95, eps 1e-8, wd 0.1); in the real lab the same functions run on every weight array.
```python
# optim.py — warmup + cosine clock, then one decoupled AdamW step
import math
import numpy as np
def lr_at(step, peak, warmup, total):
    if step < warmup:
        return peak * step / warmup                      # linear warmup from 0
    x = (step - warmup) / (total - warmup)               # 0 -> 1 down the cosine
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

def adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.95, eps=1e-8):
    m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g   # momentum, variance
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)              # bias correction
    w = w * (1 - lr * wd)                                      # decoupled weight decay
    return w - lr * mh / (np.sqrt(vh) + eps), m, v

w, m, v = adamw(1.0, 0.0, 0.0, 0.5, 1, lr_at(40, 3e-4, 40, 700), 0.1)
print("lr:", [round(lr_at(s, 3e-4, 40, 700), 6) for s in (0, 20, 40, 700)])
print(f"w={w:.4f} m={m:.4f} v={v:.4f}")
```
  - **Expected output (actual run):**
    ```
    lr: [0.0, 0.00015, 0.0003, 3e-05]
    w=0.9997 m=0.0500 v=0.0125
    ```
  - **Point at:** `w = w * (1 - lr * wd)` (decoupled weight decay acts on the weight itself before the gradient step — it is never added to the gradient) and `peak * step / warmup` (linear warmup starts at 0, so step 0 has learning rate 0; the cosine branch settles at `0.1 × peak`).

- **Numbers:** Every value verified with Python 3 + NumPy 2.5.4 (blueprint computation + the snippet above, actually run).
  - LR clock formula (exact from the BRIEF matrix): `lr_at(step) = peak · step / warmup` while `step < warmup`; otherwise `peak · (0.1 + 0.9 · 0.5 · (1 + cos(π · (step - warmup) / (total - warmup))))`. `TOTAL = 700` is the preview horizon (same step count as `tinyRun.json`'s last step; the kiln shows only this formula curve, no run loss data). Warmup control `0…140` step `5`; peak control `1e-4…5e-3` step `1e-4`; scrubber `0…700` step `1`.
  - **Tiny lab preset:** `peak = 3e-3`, `warmup = 40`, `total = 700`, `β1 = 0.9`, `β2 = 0.999`, `eps = 1e-8`, `wd = 0.01` (matches `scripts/tiny_llama_lab.py` constants; `lr_at` clock verified by the blueprint run). LR: step 0 → `0`; step 1 → `7.50e-5`; step 20 → `1.50e-3`; step 39 → `2.93e-3` (2.925e-3); step 40 → `3.00e-3` (peak); step 370 → `1.65e-3` (halfway through the cosine phase: 0.55 × peak); step 700 → `3.00e-4` (0.1 × peak).
  - **Llama 3-style preset:** `peak = 3e-4` (canon, BRIEF: 8B peak LR 3×10⁻⁴ with AdamW, linear warmup + cosine decay to 0.1× peak), `warmup = 40` (preview dial, user-adjustable), `total = 700` (preview), `β1 = 0.9`, `β2 = 0.95`, `eps = 1e-8`, `wd = 0.1` (BRIEF canon AdamW constants). The 8B-specific warmup step count is not published and must never be stated as a number; the screen says `8B warmup count not published`. LR: step 0 → `0`; step 20 → `1.50e-4`; step 40 → `3.00e-4`; step 370 → `1.65e-4`; step 700 → `3.00e-5` (the check's two distractor tiles: peak `3e-4` and cosine floor `3e-5`). With `warmup = 0`, `lr_at(0) = peak` (`3e-3` for Tiny).
  - **One-step AdamW in the snippet** (`w = 1.0`, `m = v = 0`, `g = 0.5`, `t = 1`, `lr = 3e-4`, `wd = 0.1`, `b1 = 0.9`, `b2 = 0.95`, `eps = 1e-8`): `m = 0.05`, `v = 0.05 × 0.25 = 0.0125`, `mh = 0.05 / 0.1 = 0.5`, `vh = 0.0125 / 0.05 = 0.25`, `sqrt(vh) = 0.5`, `w = 1.0 × (1 - 3e-5) - 3e-4 × 0.5 / 0.5 = 0.99997 - 0.0003 = 0.99967` → `0.9997`. (Blueprint check on the Tiny lab clock at peak lr `3e-3`: `w = 0.9967`, same `m`, `v`.)
  - **Ledger table** (toy weight `g_f[0]`, start `1.0000`, constant grad `0.50`, update `k` uses `lr_at(k)` for `k = 1…step`; verified blueprint run; display `w` 4dp, `m` 4dp, `v` 6dp):

    | preset | step | lr (`fmtLr`) | w | m | v |
    | --- | --- | --- | --- | --- | --- |
    | Tiny lab | 0 | 0 | 1.0000 | 0.0000 | 0.000000 |
    | Tiny lab | 20 | 1.50e-3 | 0.9841 | 0.4392 | 0.004953 |
    | Tiny lab | 40 | 3.00e-3 | 0.9379 | 0.4926 | 0.009807 |
    | Tiny lab | 370 | 1.65e-3 | 0.1061 | 0.5000 | 0.077348 |
    | Tiny lab | 700 | 3.00e-4 | -0.1540 | 0.5000 | 0.125897 |
    | Llama 3-style | 0 | 0 | 1.0000 | 0.0000 | 0.000000 |
    | Llama 3-style | 40 | 3.00e-4 | 0.9932 | 0.4926 | 0.217872 |
    | Llama 3-style | 700 | 3.00e-5 | 0.8743 | 0.5000 | 0.250000 |

  - `fmtLr` display strings: `0`, `3.00e-3`, `1.50e-3`, `1.65e-3`, `3.00e-4`, `3.00e-5`, `7.50e-5`, `2.93e-3`. Snippet output: `lr: [0.0, 0.00015, 0.0003, 3e-05]` and `w=0.9997 m=0.0500 v=0.0125`.

- **Hand-drawn details:** (1) Three ceramic cones on the kiln shelf and two on the chart curve — upright at the peak and tipped over at the floor — make the schedule's shape physical. (2) Yellow highlighter band across the warmup stretch, ending at the upright cone marker labelled `peak`; a red dashed firing line with a triangular stylus nib riding the curve. (3) Pyrometer dial mounted on the kiln's shoulder with a brass rim and tick at `5e-3`, its needle matching the firing-line LR. (4) The ledger slip is clipped to the page with a brass paperclip, ruled lines in pencil and monospace digits; a pencil arrow from `update k uses lr(k)` points at the `lr` field.

- **Avoid:** Do not resemble GPT-2 5.2's hiker with two memo pads, alarm-clock dial, footprints, one-dimensional valley plot or scoreboard; do not reuse 5.0's odometer or 5.1's valve wall. Do not put run data (loss curves, checkpoints, samples) on the kiln chart — it plots only the LR formula; 5.3's barograph is the one with real run data. Do not invent an 8B warmup step count: state that the 8B-specific count is not published and keep the warmup slider as a preview dial. Do not say weight decay is added into the gradient (decoupled: `w × (1 - lr·wd)`). Do not swap the notebooks: `m` = momentum / average slope, `v` = variance / average squared slope. Do not use the GPT-2 horizon denominator `total - 1 - warmup`; the matrix formula is `total - warmup`. Do not let the check look like a boxed quiz; three ceramic tiles sit on open paper.

- **Implementation hints:** File `src/llama3/chapters/lesson5/Ch5_2AdamW.tsx`; `import "./lesson.css";`. Root `div.ll5-kiln` with `container-type: inline-size`; prefix every class and keyframe `.ll5-` and every custom property `--ll5-`. State `peakUnits` (integer 1–50), `warmup`, `step`, `tilePick`, `status`. Import the pure helpers from `./parts`; in `parts.tsx`: `TOTAL = 700`, `PRESETS`, `lrAt(step, peak, warmup, total)`, `ledgerAt(peak, warmup, total, wd, b2, step)`, `fmtLr(v)` (`v === 0 ? "0" : v.toExponential(2)`), `buildCurve(peak, warmup, total)` returning points for the SVG polyline (insert `warmup` explicitly so the kink is exact; sample the cosine with ~60 points). Import `Slider` from `../../../components/Slider` (add `.ll5-kiln input[type="range"] { height: 2.5rem }` to raise the kit's `h-8` hit box), `MarginNote`/`Py` from `../../../gpt2/kit/ui`, `CodeBlock` from `../../../gpt2/kit/CodeBlock` for the tested snippet, `Sketch` from `../../../components/Doodle`, `roughLine`/`roughRect`/`roughEllipse`/`roughArrow` from `../../../lib/rough` with stable seeds (`ll5-kiln-brick`, `ll5-kiln-dial`, `ll5-kiln-cone-peak`, `ll5-kiln-cone-floor`, `ll5-kiln-curve`, `ll5-kiln-line`). SVG chart uses a fixed `viewBox` (`0 0 416 230`) that scales to container width; keep stroke widths ≥ 1.5 and labels ≥ 9px at 280px. Motion CSS transitions for firing line/tag/needle gated under `@media (prefers-reduced-motion: no-preference)`; draw-on via `Sketch` / `stroke-dasharray` with `pathLength={1}` (the kit's `.draw` already respects reduced motion). Peak slider uses integer units (`min=1 max=50 step=1`) so preset matching is exact (`peakUnits === 30`, `=== 3`); show `fmtLr(peakUnits * 1e-4)`. Use `useState` and `useMemo` from `react`; wrap `ledgerAt` in `useMemo` keyed on `[peakUnits, warmup, step]`. The shared `Slider` fires `onChange` per step: announce summaries on the native `change` event (or wrapper pointer-up/key-up), not every step. Single live region: one visually hidden `<p role="status" aria-live="polite" aria-atomic="true">{status}</p>`; visible feedback sits outside it.

---

## 5.3 — Train · "Press play on Tiny Llama."

- **Intro (one line, shown under the title):** A real Tiny Llama training run: loss falls, and the blank verse turns into a harbor sentence.

- **Why this, now:** Every rule in Lesson 5 is now one small piece: loss, blame, AdamW, a warmup-cosine clock, shifted byte targets. 5.3 runs them together on the real 125,248-parameter Tiny Llama and lets the learner inspect the recorded lab run — loss curve, checkpoint samples and the trained model's next-token forecast — while seeing where `(x, y)` batches come from.

- **Main visual:** **The weather-station barograph.** A wall-mounted strip-chart recorder; one container panel only (the barograph case, `RoughBox` seed `ll5-train-barograph`, 608 × 244px at 608px). Plaque, control rail, live batch strip, observation slip, forecast slip and the fixed check slip all sit outside it on open paper as separate taped/pinned items.
  - **Data source:** every run value below is read from `src/llama3/lab/tinyRun.json` imported as `tinyRun` (`config`, `corpus`, `prompt`, `loss_steps`, `checkpoints`, `final_loss`, `next_token`). No real-run number is typed into the component; the example values in parentheses name the field they come from.
  - **Wall plaque (Row 1, above the barograph, open paper):** hand-lettered heading `Tiny Llama · 125,248 numbers` (`fmt(config.params)`), then config stamps that wrap as needed: `vocab 256` (`config.vocab_size`), `block 64` (`config.block_size`), `d_model 64` (`config.d_model`), `layers 2` (`config.n_layers`), `heads 4 · KV 2` (`config.n_heads`, `config.n_kv_heads`), `hidden 176` (`config.hidden_size`), `RoPE θ 500000` (`config.rope_theta`); and the corpus slip in hand face: `trained on · harbor verse · 1,060 bytes` (`fmt(new TextEncoder().encode(corpus).length)`). A small label also notes `raw bytes · vocab 256` (lab vocabulary convention, `config.vocab_size`).
  - **Barograph (Row 2, the one panel, 608 × 244px):**
    - Left: a brass-capped paper drum (vertical cylinder ~44 × 190px) with a ruled paper roll feeding right across the case; sprocket holes run along the top and bottom edges of the roll; faint pencil horizontal rules sit behind the plot.
    - Chart inside the roll (plot ≈ 500 × 184px): x-axis `step` from `loss_steps[0][0]` to `loss_steps[last][0]` (`0…700`), ticks `0`, `350` (the sample at step 350), `700`; y-axis `loss` from `0` to `yMax = Math.ceil(maxLoss)` (`6`), tick labels `0.00`, `2.00`, `4.00`, `6.00` (formatted with `fmtLoss`). Pen-blue ink polyline through every `[step, loss]` pair of `loss_steps` (73 points). Six hollow brass checkpoint pins (ring + dot) at each `checkpoints[]` `(step, loss)`.
    - **Pen arm and playhead:** a slender brass pen arm pivots from the case's top edge down to the current point `(step, loss)` ending in a marker-red nib; a dashed pencil vertical line drops from the nib to the x-axis. A taped tag clipped to the pen arm reads `step {step} · loss {loss.toFixed(2)}` (e.g. at `playIdx = 0`: `step 0 · loss 5.51`; at the end: `step 700 · loss 0.07`). The tag flips to the left of the pen arm near the right edge so it never overflows the roll.
    - **End pennant:** a small paper pennant planted at the final point reads `final loss 0.07` (`final_loss.toFixed(2)`) with a mint drawn `trained` stamp and hand-drawn tick beside it (always visible, so the static pose is complete).
  - **Control rail (Row 3, under the barograph, open paper):** at 608px one row: a doodled `Play` button (play triangle; label swaps to `Pause` while playing and `Again` at the final point) — **rendered only when `usePrefersReducedMotion()` is false**; then `Prev` and `Next` doodled buttons (chevrons + words, 44px tall); then the native range scrubber `timeline` (`aria-label="timeline"`, min `0`, max `N - 1`, step `1`, `aria-valuetext` = `"step " + step + ", loss " + loss.toFixed(2)`, stretching to fill) with six pencil tick nicks beneath at the checkpoint indices `0, 7, 18, 36, 54, 72`; then the shared `Toggle` `Show live batch` (`off` / `on`, default `off`) in a 44px hit row. Under reduced motion the Play button is absent, leaving `Prev`, `Next`, scrubber and toggle. At ≤ 480px the control buttons (Play when shown, Prev, Next) wrap onto one row and the scrubber + toggle drop to the next row.
  - **Live batch strip (Row 4, revealed only when `Show live batch` is on, open paper, taped corners):** hand heading `live batch · window slides with the playhead`. Two rows of monospaced cells (`grid-template-columns: repeat(var(--cells), minmax(0, 1fr))`): row label `x · inputs (16 of 64 bytes shown)` (counts live: `visible` of `config.block_size`), cells = first `visible` bytes of `x`; row label `y · targets = x shifted by one byte`, cells = first `visible` bytes of `y`. At 608px `visible = 16`; at 480px `12`; at 350px `8`; at 280px `6`. Column 0 is highlighted in yellow highlighter and a pencil note reads `x[0] "t" → y[0] "h"` (live glyphs, e.g. at `playIdx = 0`). Pencil ellipsis at the end of row x: `… 64 bytes per window`. Cells are read-only text, never buttons. Glyph rule: byte 32 → `␣`; byte 10 → `↵`; printable ASCII 33–126 as the character; any other byte → `·`.
  - **Observation slip (Row 5, left ~384px at 608px, pinned with two brass tacks, open paper):** header line left `observation · prompt: "the harbor at dawn was"` (`tinyRun.prompt`), right stamp `step {c.step} · loss {c.loss.toFixed(2)}` for the active checkpoint (e.g. `step 70 · loss 0.62`). Body: `c.sample` rendered verbatim in monospace 14px / 1.55 line-height: `\n` becomes a line break, `\t` two spaces, any other C0 control → `·`, everything else (including literal `·` and U+FFFD replacement characters in the step-0 sample) stays verbatim. Fixed height `7.8em` at every width (with `padding: 0.8em 0.9em` and `box-sizing: border-box` that is 4 lines at 1.55 line-height plus padding; `em` follows the type size, so it holds at 14px and 12px), `overflow-y: auto`, and `tabIndex={0}` (`role="region"`, `aria-label="observation sample, step {c.step}, loss {c.loss.toFixed(2)}"`) so height never jumps as samples change. When the active checkpoint changes (playback, stepping or scrubbing) with motion allowed, a small mint stamp `new reading` lands on the slip corner for 800ms.
  - **Forecast slip (Row 5, right ~212px at 608px, pinned with one brass tack, slightly rotated 0.6°, open paper):** header `forecast · next_token`; prompt line `"the harbor at dawn was" →` (`prompt`); top candidate from `next_token.candidates[0]` / `next_token.probs[0]` in larger monospace with red ring and flag `top`: `" quiet" 0.803`; the other five rows `" calm" 0.033`, `" still" 0.048`, `" empty" 0.042`, `" bright" 0.036`, `" loud" 0.037` (`candidates[i]` + `probs[i].toFixed(3)`, not renormalized); hand notes `softmax sums to 1.000001` (computed `probs.reduce((a, b) => a + b, 0).toFixed(6)`) and `the trained model's own odds`. At ≤ 480px this slip stacks below the observation slip and its five small rows flow into a wrapped two-column list.
  - **Check slip (Row 6, its own fixed slip, open paper):** see Check yourself — completely independent of the barograph, playhead, scrubber and toggle.
  - **480px:** Barograph 480 × 224px; drum 36px wide; plot ~384 × 168px; y tick labels `0.00, 2.00, 4.00, 6.00`, x ticks `0, 350, 700`; plaque stamps wrap into two lines; control rail rows as above; observation slip full-width, forecast slip stacked below it; live batch shows 12 cells; check slip rows of 9 cells (targets ≥ 44 × 48px).
  - **350px:** Barograph 350 × 204px; drum redraws as a 28px brass cap at the left edge; plot ~298 × 150px; pen tag stays clamped inside the roll at 10px monospace; `Play` (when shown), `Prev`, `Next` and the toggle wrap cleanly into rows with the scrubber full-width beneath; live batch shows 8 cells; observation slip full-width with the same fixed `7.8em` height; forecast list wrapped 2 columns; check slip reflows into a 3 × 3 grid of paired tiles (x glyph above, y button below, each target ≥ 48px tall).
  - **280px:** Barograph 280 × 184px; drum cap 22px; plot ~238 × 132px; axis text 9px; pen tag `step 0 · loss 5.51` fits on one line; `Play` (when shown), `Prev`, `Next` and the toggle wrap across two rows with the scrubber full-width beneath; live batch shows 6 cells; observation slip 12px monospace with the same fixed `7.8em` height and inner scroll; forecast slip stacked; check slip 3 × 3 paired tiles (each button ≥ 44px tall, columns ~80px). No sideways overflow anywhere; only the observation sample and code slip scroll inside themselves.
  - **Motion:** While playing with motion allowed, the pen arm and playhead glide between successive `loss_steps` points in 120ms ease-out; the drum turns proportionally to `playIdx`; when the active checkpoint changes, the observation text cross-fades in 160ms and the `new reading` stamp lands for 800ms. On first view the loss polyline draws on via stroke-dasharray in 560ms with checkpoint pins appearing after a 60ms stagger. No ambient loops, no audio, no autoscroll.
  - **Reduced-motion static pose:** Play button absent; `playIdx = 0`; chart fully drawn with all 73 points, six pins and the end pennant `final loss 0.07`; pen arm and tag at `(0, 5.51)` reading `step 0 · loss 5.51`; observation slip already showing the step-0 checkpoint sample and stamp `step 0 · loss 5.51`; forecast slip fully visible; live batch off; check slip unanswered. Stepping, scrubbing and toggling work instantly — no glide, spin, cross-fade, draw-on or stamp animation. If reduced motion turns on while playing, playback stops immediately and the Play button unmounts.

- **Interaction:**
  - **Data shape consumed (`src/llama3/lab/tinyRun.json`, imported as `tinyRun`):** `config` (`vocab_size, block_size, d_model, n_layers, n_heads, n_kv_heads, hidden_size, rope_theta, params`), `corpus`, `prompt`, `loss_steps: [step, loss][]`, `checkpoints: { step, loss, sample }[]`, `final_loss`, `next_token: { candidates, logits, probs }`. Do not depend on any field outside this contract. `N = loss_steps.length` (73); `playIdx ∈ [0, N - 1]` (initial `0`); `step = loss_steps[playIdx][0]`; `loss = loss_steps[playIdx][1]`; `totalSteps = loss_steps[N - 1][0]` (700); `midStep = loss_steps[Math.floor(N / 2)][0]` (350; or `Math.round(totalSteps / 2)` = 350). `maxLoss = Math.max(...loss_steps.map(p => p[1]), ...checkpoints.map(c => c.loss), final_loss)` (5.505625); `yMax = Math.ceil(maxLoss)` (6).
  - **State:** `playIdx` (0), `playing` (false), `showBatch` (false), `check` (`{ pick: number | null, correct: boolean }`, initial `{ pick: null, correct: false }`), `status` (text for the single polite live region), plus a transient `newReading` boolean for the 800ms stamp. `reduced = usePrefersReducedMotion()`.
  - **Playback (motion allowed only):** when `!reduced`, the Play/Pause/Again button toggles playback: `rate = Math.max(2, Math.round(N / 12))` points per second (for `N = 73`, `rate = 6`, tick every `1000 / 6 ≈ 167ms`, full run ≈ 12s). Pressing `Play` starts or resumes from the current point; pressing `Again` at the final point resets `playIdx = 0` and starts. Each tick advances `playIdx` by 1 until `N - 1`, where `playing` becomes false and the label becomes `Again`. Pressing `Pause` stops in place. `Prev` and `Next` set `playIdx = clamp(playIdx ∓ 1, 0, N - 1)` and set `playing = false`; disabled at the ends. Scrubber input sets `playIdx = Number(value)` and sets `playing = false`. Clean up the interval on pause, unmount, and when `reduced` turns true. Under reduced motion the Play button is not rendered at all.
  - **Active checkpoint & observation slip:** `cp = checkpoints.filter(c => c.step <= step).at(-1)` (always defined because `checkpoints[0].step === 0`; keep a guarded fallback line `(first observation at step 0)` if none). Stamp uses `cp.step` and `cp.loss.toFixed(2)`; body renders escaped `cp.sample` per the rule above. When `cp.step` changes (during playback, stepping or scrubbing) and `!reduced`, show `new reading` for 800ms (timer cleared on unmount/re-trigger); under reduced motion no stamp animation.
  - **Live batch (`Show live batch` on):** `bytes = new TextEncoder().encode(tinyRun.corpus)`; `win = config.block_size` (64); `maxPos = Math.max(0, bytes.length - win - 1)` (995); `pos = Math.min(maxPos, Math.round((playIdx / Math.max(1, N - 1)) * maxPos))`; `x = bytes.slice(pos, pos + win)`; `y = bytes.slice(pos + 1, pos + win + 1)`. Display first `visible` bytes of each (16 / 12 / 8 / 6 across 608 / 480 / 350 / 280px containers). Pair note uses glyph of `x[0]` and `y[0]`. No buttons inside the batch strip.
  - **Check slip (fixed toy strip, independent):** constant `TOY = ["t", "h", "e", "␣", "h", "a", "r", "b", "o", "r"]`; `toyX = TOY.slice(0, 9)` and `toyY = TOY.slice(1, 10)`. It never reads `playIdx`, `showBatch`, `corpus`, `loss_steps` or `checkpoints`. Tapping a y cell sets `check` (correct iff index 2), updates the single live region, and draws the reveal.
  - **Keyboard/tap & aria:** every button is native (Play/Pause/Again, Prev, Next, and the nine check y cells in DOM order 0–8); the scrubber is a native range input (`aria-label="timeline"`, Arrow keys, Home/End); the toggle is the shared `Toggle` (`role="switch"`). The observation slip's scroll region is focusable (`tabIndex={0}`). All targets ≥ 44px: Play/Prev/Next and y cells ≥ 48px tall; the shared `Toggle` is wrapped in a 44px hit row and the scrubber input is ≥ 36px tall (the kit's raw controls are `h-8`). One visually hidden `role="status" aria-live="polite" aria-atomic="true"` region announces only the latest action: during playback, only checkpoint changes `Step {cp.step}, loss {cp.loss.toFixed(2)}` (e.g. `Step 70, loss 0.62`) — never every tick; on manual scrub release or Prev/Next, `Step {step}, loss {loss.toFixed(2)}`; on a check tap, the nudge or correct feedback plus reveal; on toggling the live batch, `live batch on` / `live batch off`. Nothing is announced twice; visible text is outside the live region.

- **Copy:**
  - **Title (h1):** Press play on Tiny Llama.
  - **Intro:** A real Tiny Llama training run: loss falls, and the blank verse turns into a harbor sentence.
  - **Paragraph 1:** The real lab run: the 125,248-parameter Tiny Llama from Lessons 2–4, trained on raw harbor bytes with this lesson's loss, backprop and AdamW clock.
  - **Paragraph 2:** Scrub the timeline or tap through points. The pen arm falls from 5.51 to 0.07; the pinned readings turn from noise into `"the harbor at dawn was quiet"`.
  - **Paragraph 3:** Switch on the live batch to watch a 64-byte window slide through the harbor verse. The toy strip below never moves with the playhead.
  - **Bridge (end caption):** Trained, with real odds. Next: how to draw one token.
  - **Prose word count:** 86 words in Paragraphs 1–3 + Bridge (103 including the Intro; excludes title, labels, code, feedback).
  - **Labels & arrow notes (with the exact `tinyRun.json` field feeding each number):**
    - Plaque: `Tiny Llama · 125,248 numbers` (`config.params` via `fmt`); stamps `vocab 256` (`config.vocab_size`), `block 64` (`config.block_size`), `d_model 64` (`config.d_model`), `layers 2` (`config.n_layers`), `heads 4 · KV 2` (`config.n_heads`, `config.n_kv_heads`), `hidden 176` (`config.hidden_size`), `RoPE θ 500000` (`config.rope_theta`); `raw bytes · vocab 256`; corpus slip `trained on · harbor verse · 1,060 bytes` (`fmt(byteLength(corpus))`).
    - Barograph chart: axis labels `loss`, `step`; y tick labels `0.00`, `2.00`, `4.00`, `6.00` (formatted `.toFixed(2)`; grid lines derived from `yMax = Math.ceil(maxLoss)`); x ticks `0`, `350`, `700` (`loss_steps[0][0]`, mid step, `loss_steps[last][0]`); pen-arm tag `step {step} · loss {loss.toFixed(2)}` (`loss_steps[playIdx]`; e.g. `step 0 · loss 5.51`); end pennant `final loss 0.07` (`final_loss.toFixed(2)`); mint stamp `trained`.
    - Control rail: `Play` / `Pause` / `Again` (motion allowed only), `Prev`, `Next`; scrubber `timeline` (`aria-label="timeline"`, `aria-valuetext="step {step}, loss {loss.toFixed(2)}"`); toggle `Show live batch` (`off` / `on`).
    - Live batch: `live batch · window slides with the playhead`; `x · inputs (16 of 64 bytes shown)` (`visible` and `config.block_size`; the `16` becomes 12 / 8 / 6 by width); `y · targets = x shifted by one byte`; pair note `x[0] "t" → y[0] "h"` (live glyphs of `x[0]`, `y[0]` at current `pos`); `… 64 bytes per window` (`config.block_size`).
    - Observation slip: `observation · prompt: "the harbor at dawn was"` (`prompt`); stamp `step {c.step} · loss {c.loss.toFixed(2)}` (active `checkpoints[]` entry; e.g. `step 70 · loss 0.62`); transient mint stamp `new reading`; fallback line `(first observation at step 0)`.
    - Forecast slip: `forecast · next_token`; `"the harbor at dawn was" →` (`prompt`); `" quiet" 0.803` (`candidates[0]`, `probs[0].toFixed(3)`), `" calm" 0.033`, `" still" 0.048`, `" empty" 0.042`, `" bright" 0.036`, `" loud" 0.037` (`candidates[i]`, `probs[i].toFixed(3)`); flag `top`; hand notes `softmax sums to 1.000001` (computed sum `.toFixed(6)`) and `the trained model's own odds`.
    - Check slip: `fixed toy strip · your turn`; prompt `Input slot x[2] holds e. Tap its target in the y strip.`; row labels `x`, `y`; cell indices `0`–`8`; y buttons carry `aria-label="target y[0]: h"`, `…`, `"target y[2]: space"`, `…`, `"target y[8]: r"`; reveal `y[2] = ␣ = x[3]`.
  - **Feedback strings & nudges:**
    - Correct (tap `␣` at y[2]): `Right: after e comes the space ␣, so y[2] = ␣ = x[3].`
    - Miss y[0] (`h`): `Too early: x[2] predicts y[2], not y[0].`
    - Miss y[1] (`e`): `y[2] is the next byte, not e itself.`
    - Miss y[3] (`h`): `One slot too far: ␣ comes before h.`
    - Miss y[4] (`a`): `Too far right: stay under e in column 2.`
    - Miss y[5] (`r`): `Targets line up under inputs: find column 2.`
    - Miss y[6] (`b`): `Look under e in the y strip: slot 2.`
    - Miss y[7] (`o`): `Same column as x[2]: y[2], not y[7].`
    - Miss y[8] (`r`): `Last cell is for x[8]; x[2] needs y[2].`
    - Reveal (body font, under the slip after any tap; stays in pencil after a miss): `y[2] = ␣ = x[3]`

- **Check yourself:** Format: **fixed toy strip with tap targets** on its own taped slip (header label `fixed toy strip · your turn`) at the bottom of the scene — completely independent of the barograph, playhead, live-batch toggle and corpus; no quiz card. The slip shows the 10-token toy strip `t h e ␣ h a r b o r` as two aligned rows: `x` (static cells, the first 9 tokens `t h e ␣ h a r b o`, indices 0–8) and `y` (the next 9 tokens `h e ␣ h a r b o r`). Only the y cells are buttons.
  - Prompt (body font above the slip): `Input slot x[2] holds e. Tap its target in the y strip.`
  - Static x row: cells `t`, `h`, `e`, `␣`, `h`, `a`, `r`, `b`, `o`, index labels `0`–`8`; x[2] carries a small pencil bracket and label `x[2]` so the slot is easy to find.
  - Options (nine y buttons, index 0–8): y[0] `h`, y[1] `e`, **y[2] `␣`**, y[3] `h`, y[4] `a`, y[5] `r`, y[6] `b`, y[7] `o`, y[8] `r`. Each is a real `<button>` with ≥ 44 × 48px hit area (rows of 9 at ≥ 480px containers; 3 × 3 paired tiles at ≤ 350px) and `aria-label="target y[i]: glyph"` (`"space"` for `␣`).
  - Answer: **y[2] = `␣`** (`y[2] = ␣ = x[3]`).
  - On tapping y[2]: a mint hand-drawn tick stamp lands on the button; a curved arrow from `x[2]` (`e`) to `y[2]` (`␣`) draws in ink; the correct feedback appears; the reveal line appears in ink under the slip. All buttons stay live.
  - On tapping any other y cell: no mark is placed on the tapped cell (no red X, no "Wrong", no colour-only state); the exact hand-written nudge for that cell appears (listed under Copy → Feedback strings & nudges); a pencil arrow from `x[2]` to the `␣` cell and the reveal line `y[2] = ␣ = x[3]` appear in pencil as the reveal; all buttons stay enabled.
  - After any miss, tapping `␣` stamps the mint tick, turns the arrow and reveal line to ink, and shows the correct feedback; tapping other cells again simply swaps the nudge. Retries are free forever.
  - Keyboard/tap: buttons are in DOM order 0–8, Tab-reachable, Enter/Space select; at ≤ 350px the 3 × 3 paired grid preserves 0–8 order (row-major). Mint tick is a drawn SVG stamp plus text, never colour alone. Feedback + reveal are announced once through the chapter's single polite status region.

- **Python snippet:** `batch.py` — tested with `python3` (NumPy 2.5.4). Shapes: `ids (B, T + 1) = (1, 10)`, `x (B, T) = (1, 9)`, `y (B, T) = (1, 9)`; `ids` is the 10-byte toy strip `b"the harbor"` in a batch of one.
```python
# batch.py — one strip of bytes becomes inputs x and shifted targets y
import numpy as np

ids = np.frombuffer(b"the harbor", dtype=np.uint8)[None, :]   # (B, T+1) = (1, 10)
x = ids[:, :-1]                                               # (B, T) = (1, 9)
y = ids[:, 1:]                                                # (1, 9): y[i] = x[i+1]

glyph = lambda b: "␣" if int(b) == 32 else chr(int(b))        # space shows as ␣
row = lambda a: " ".join(glyph(b) for b in a)

print("ids", ids.shape, "x", x.shape, "y", y.shape)
print("x:", row(x[0]))
print("y:", row(y[0]))
print(f"x[2] = {glyph(x[0, 2])} -> y[2] = {glyph(y[0, 2])} = x[3]")
```
  - **Expected output (actual run):**
    ```
    ids (1, 10) x (1, 9) y (1, 9)
    x: t h e ␣ h a r b o
    y: h e ␣ h a r b o r
    x[2] = e -> y[2] = ␣ = x[3]
    ```
  - **Point at:** `x = ids[:, :-1]` and `y = ids[:, 1:]` (the whole next-byte trick: `y[i]` is `x[i + 1]`, so every input byte predicts the byte that follows it; the same slices run on the lab's `(B, 64)` windows) and the last `print` line (for `x[2] = e`, the target is `y[2] = ␣ = x[3]`, the fixed check on the page).

- **Numbers:** Every run value below comes from `src/llama3/lab/tinyRun.json` (read and verified with Python 3; the snippet was actually run with NumPy 2.5.4); no run number is invented. Field bindings and formatting:
  - **`config`:** `vocab_size 256`, `block_size 64`, `d_model 64`, `n_layers 2`, `n_heads 4`, `n_kv_heads 2`, `hidden_size 176`, `rope_theta 500000`, `params 125248` (display `125,248` via `fmt`). Matches `TINY` in `data.ts` and BRIEF canon.
  - **`corpus`:** 1,060 characters = 1,060 UTF-8 bytes (ASCII), 32 lines (the file ends with a newline); begins `the harbor at dawn was quiet.`; slip shows `1,060 bytes`. `prompt` = `"the harbor at dawn was"`.
  - **`loss_steps`:** 73 points, `[step, loss][]`, ascending, steps 0…700; step gaps are 10 except extra points at steps 175 and 525 (gaps of 5 around them). First point `[0, 5.505625]` → `5.51`; last `[700, 0.070651]` → `0.07`; max loss `5.505625` → `yMax = Math.ceil(5.505625) = 6`; the midpoint sample is `[350, 0.092473]` → `0.09` at index 36. Example display values for stepping checks: index 0 `[0, 5.505625]` → `step 0 · loss 5.51`; index 1 `[10, 4.86757]` → `step 10 · loss 4.87`; index 7 `[70, 0.621362]` → `step 70 · loss 0.62`; index 18 `[175, 0.12538]` → `step 175 · loss 0.13`; index 36 `[350, 0.092473]` → `step 350 · loss 0.09`; index 54 `[525, 0.082009]` → `step 525 · loss 0.08`; index 72 `[700, 0.070651]` → `step 700 · loss 0.07`. All loss labels use `.toFixed(2)` (playhead tag, observation stamp, scrubber `aria-valuetext`, end pennant, live-region announcements, y-axis ticks `0.00, 2.00, 4.00, 6.00`).
  - **`checkpoints`:** 6 entries, ascending, first step 0, last equals final:

    | index in `loss_steps` | `checkpoints[].step` | `checkpoints[].loss` (exact) | display `.toFixed(2)` | sample content (rendered verbatim) |
    | --- | --- | --- | --- | --- |
    | 0 | 0 | 5.505625 | 5.51 | 93-char noise string (ASCII letters, digits, punctuation, `·` and U+FFFD replacement characters; no line breaks) |
    | 7 | 70 | 0.621362 | 0.62 | two clean lines then partial noise: `the harbor at dawn was quiet.\nthe harbor at dawn was quiet.\nthe s waterinter awnd as was the w` |
    | 18 | 175 | 0.12538 | 0.13 | `the harbor at dawn was quiet.\nthe harbor at dawn was loud with gulls.\nthe harbor at dawn was q` |
    | 36 | 350 | 0.092473 | 0.09 | `the harbor at dawn was quiet.\nthe harbor at dawn was quiet, and the boats slept.\nthe harbor at` |
    | 54 | 525 | 0.082009 | 0.08 | `the harbor at dawn was quiet.\nthe harbor at dawn was empty.\nthe harbor at dawn was quiet.\nthe ` |
    | 72 | 700 | 0.070651 | 0.07 | `the harbor at dawn was quiet.\nthe harbor at dawn was quiet, and the boats slept.\nthe harbor at` (contains `the harbor at dawn was quiet` verbatim) |

  - **`final_loss`:** `0.070651` → `0.07` (equals last checkpoint loss).
  - **`next_token`** (the real run's own forecast, NOT the canonical hand-worked table; display probs `.toFixed(3)`, never renormalized):

    | candidate | `logits` | `probs` | display |
    | --- | --- | --- | --- |
    | `" quiet"` | -0.231555 | 0.803278 | 0.803 (top) |
    | `" calm"` | -3.428829 | 0.032833 | 0.033 |
    | `" still"` | -3.053528 | 0.047786 | 0.048 |
    | `" empty"` | -3.171252 | 0.042479 | 0.042 |
    | `" bright"` | -3.323115 | 0.036494 | 0.036 |
    | `" loud"` | -3.305797 | 0.037131 | 0.037 |

    `probs` sums to `1.000001` (shown as `softmax sums to 1.000001`, not renormalized); recomputed softmax of `logits` matches `probs` to 6 decimals (max difference 2.65e-7).
  - **Live batch windows** (blueprint computation on `corpus` bytes): `bytes.length = 1060`, `win = config.block_size = 64`, `maxPos = 1060 - 64 - 1 = 995`. At `playIdx = 0`: `pos = 0`, `x[0] = t`, `y[0] = h` (first 12 x bytes `the harbor a`, y bytes `he harbor at`); at `playIdx = 36` (step 350): `pos = 498`, x starts `ng far away `, y starts `g far away a`; at `playIdx = 72` (step 700): `pos = 995`, x starts `und.\nthe har`, y starts `nd.\nthe harb` (the newline byte renders as `↵` in the strip). Checkpoint tick indices on the scrubber: `0, 7, 18, 36, 54, 72`.
  - **Toy strip (check + snippet; BRIEF § 5.3):** tokens `t h e ␣ h a r b o r` (10 symbols); `x = ids[:, :-1]` → `t h e ␣ h a r b o` (9 slots, indices 0–8); `y = ids[:, 1:]` → `h e ␣ h a r b o r`; `x[2] = e`, `y[2] = ␣ = x[3]`. Snippet shapes `ids (1, 10)`, `x (1, 9)`, `y (1, 9)`.
  - **Layout/playback constants (UI design, not run facts):** `rate = Math.max(2, Math.round(N / 12))` → 6 points/s for `N = 73`; visible batch cells 16 / 12 / 8 / 6 at 608 / 480 / 350 / 280; `new reading` stamp 800ms; sample cross-fade 160ms; end pennant uses `final_loss.toFixed(2)`.
  - **Snippet output:** `ids (1, 10) x (1, 9) y (1, 9)`, `x: t h e ␣ h a r b o`, `y: h e ␣ h a r b o r`, `x[2] = e -> y[2] = ␣ = x[3]`.

- **Hand-drawn details:** (1) Sprocket holes along both edges of the ruled paper roll and a brass-capped drum on the barograph's left side, making the chart a physical strip-chart recording. (2) The swinging brass pen arm with a marker-red nib and a taped pen tag (`step 0 · loss 5.51`), plus the pinned paper pennant at the curve's end reading `final loss 0.07` beside a mint `trained` stamp with a drawn tick. (3) The observation slip pinned with two brass tacks and the forecast slip pinned with one tack and rotated 0.6°, its `" quiet" 0.803` row ringed in red with a `top` flag. (4) The fixed toy strip drawn as its own taped slip with sprocket-style square cells, a pencil bracket under `x[2]`, and a curved pencil arrow from `x[2] = e` to `y[2] = ␣` that turns to ink with a mint tick when solved.

- **Avoid:** Do not reuse GPT-2 5.3's red portable tape recorder, spoked reels, rotating reel spokes, rewritten text box, printout strip rotated −0.4° with `new sample`, or its spot-the-bug batch check. Do not attach or merge the fixed toy strip check with the live batch row or observations — the check never moves with the playhead, the scrubber or `Show live batch`. Do not hardcode any run number, step count, loss, sample, forecast value or config value; read everything from `tinyRun.json` fields naming the field in code comments where helpful. Do not depend on fields outside the contract (`steps`, `peak_lr`, `batch_size` etc. may exist but must not be read). Do not format a loss with anything other than `.toFixed(2)` in the UI, and do not renormalize `next_token.probs`. Do not render the Play button under reduced motion, do not autoplay on mount, do not scroll the page automatically, do not play audio. Do not announce every playback tick to screen readers — only checkpoint changes. Do not show the barograph like 5.2's kiln chart (no cones, no warmup band, no LR curve): it is a wall recorder with a paper roll, drum, pen arm and pinned slips. Do not let the observation slip change height as the sample changes.

- **Implementation hints:** File `src/llama3/chapters/lesson5/Ch5_3Train.tsx`; `import "./lesson.css";`. Root `div.ll5-train` with `container-type: inline-size`; prefix every class and keyframe `.ll5-` and every custom property `--ll5-`. Import `tinyRun` from `../../lab/tinyRun.json`; import `fmt` from `../../data` (format `config.params` and the corpus byte length with it); import the local helpers/type from `./parts`. Type `tinyRun` in `parts.tsx` (`type TinyRun = { config: { vocab_size: number; block_size: number; d_model: number; n_layers: number; n_heads: number; n_kv_heads: number; hidden_size: number; rope_theta: number; params: number }; corpus: string; prompt: string; loss_steps: [number, number][]; checkpoints: { step: number; loss: number; sample: string }[]; final_loss: number; next_token: { candidates: string[]; logits: number[]; probs: number[] } }`). Pure helpers in `parts.tsx`: `fmtLoss(v) = v.toFixed(2)` (use for every loss label), `activeCheckpoint(checkpoints, step)`, `checkpointIndices(lossSteps, checkpoints)`, `batchWindow(corpus, playIdx, N, win, visible) → { pos, xGlyphs, yGlyphs }`, `renderSample(sample) → ReactNode` (`import type { ReactNode } from "react"`; escaping rule: `\n` line break, `\t` two spaces, other C0 → `·`, keep everything else verbatim), `glyphOf(byte)` (`32 → ␣`, `10 → ↵`, 33–126 → char, else `·`). Derive `visible` for the live batch and its `(visible of 64 bytes shown)` label from the root's measured width with a `ResizeObserver` (≥ 608 → 16, ≥ 480 → 12, ≥ 350 → 8, else 6) so cells and count agree. Use `usePrefersReducedMotion()` from `../../../home/useReducedMotion`: render the Play/Pause/Again button only when `!reduced`; gate the playback `setInterval` (cleanup on pause/unmount/`playing`/`reduced` change; interval `1000 / rate` ms with `rate = Math.max(2, Math.round(N / 12))`, advancing with a functional `setPlayIdx(i => Math.min(N - 1, i + 1))`) and the `new reading` 800ms timer. Import `Toggle` from `../../../components/Toggle` (wrap it in a 44px hit row; the kit's raw toggle is `h-8`), `CodeBlock` from `../../../gpt2/kit/CodeBlock`, `Py`/`MarginNote` from `../../../gpt2/kit/ui`, `RoughBox`/`Sketch` from `../../../components/Doodle`, `roughLine`/`roughRect`/`roughEllipse`/`roughArrow` from `../../../lib/rough` with stable seeds (`ll5-train-case`, `ll5-train-drum`, `ll5-train-curve`, `ll5-train-pen`, `ll5-train-pin-${i}`, `ll5-train-pennant`). Scrubber: native `<input type="range">` inside a `.ll5-train` wrapper (min `0`, max `N - 1`, step `1`, `aria-label="timeline"`, `aria-valuetext` = `"step " + step + ", loss " + fmtLoss(loss)`, height ≥ 36px); draw the six checkpoint tick nicks beneath in an overlay positioned by `index / (N - 1)`. On scrubber input: `setPlayIdx(Number(e.target.value)); setPlaying(false)`. SVG chart scales via `viewBox`; compute scales `xScale(step) = padL + (step / totalSteps) * plotW`, `yScale(loss) = padT + (1 - loss / yMax) * plotH`; clamp the pen tag inside the roll; y tick labels `0.00, 2.00, 4.00, 6.00` are computed from `yMax = Math.ceil(maxLoss)` and formatted with `fmtLoss`. Observation slip: fixed `height: 7.8em`, `padding: 0.8em 0.9em`, `box-sizing: border-box`, `overflow-y: auto`, `tabIndex={0}`, `role="region"`, `aria-label` as above; keep that height at every breakpoint. Live region: single `<p role="status" aria-live="polite" aria-atomic="true">{status}</p>` in state; during playback set it only when the active checkpoint changes. Motion CSS (pen glide, drum turn, sample cross-fade, `new reading` stamp landing, draw-on) under `@media (prefers-reduced-motion: no-preference)`, static base pose outside. Container queries at 608 / 480 / 350 / 280 per Main visual; check slip switches from two 9-cell rows to a 3 × 3 paired grid at ≤ 350px while keeping every y button ≥ 44 × 48px.
