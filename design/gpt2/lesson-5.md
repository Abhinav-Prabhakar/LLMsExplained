# Lesson 5 — Training from scratch  (tab: "Training")

**Promise:** Measure how surprised the model was, pass that blame backward through every operation, let AdamW turn it into careful nudges, and press play on a real Tiny GPT-2 run that learns to write.

**Story:** The forward pass hands you probabilities; training turns them into a lesson. First you score a single guess with cross-entropy (5.0), then walk that one number backward through softmax, a dot product, and the rest of the stack (5.1). Next AdamW decides how far to move each weight — momentum, variance, weight decay, and a warmup-plus-cosine clock (5.2). With every piece in hand, 5.3 plays back the real Tiny GPT-2 training run: loss falls, samples sharpen from noise to a readable line, and the whole loop sits on one code slip.

**Visual world:** The same field notebook, now on the night shift at a training desk. Props are instruments and paperwork rather than new panels: a brass **surprise-o-meter** with a doodled eyebrow (5.0); a **reverse conveyor belt** carrying torn returns slips from the loss back into the model (5.1); a red-capped hiker with two cloth pocket notebooks — blue **momentum**, red **variance** — on a 1-D valley trail beside an alarm-clock **LR dial** (5.2); and a red portable **tape recorder** unspooling a strip-chart and timestamped sample printouts from a real run (5.3). Palette stays the notebook set: paper `#FBF7EE`, desk `#ECE3D0`, ink `#23201C`, pencil `#6E675E`, pen-blue `#2F5D8C` (gradients, SGD, loss curve), marker-red `#C8462F` (blame, AdamW, playhead, stamps), highlight `#F6D64A` (warmup band, active code lines), mint `#BFE3C6` (confirmations). Motifs: serrated receipt edges, tape corners, stamped numbers, dotted footprint trails. No boxed dashboard chrome; objects sit directly on the paper.

**Code thread:** All code is NumPy + stdlib only and lives under `src/gpt2/lab/`:
- `src/gpt2/lab/loss.py` (5.0): max-shifted softmax (`probs`), cross-entropy (`loss`, `ppl`).
- `src/gpt2/lab/backprop.py` (5.1): `dlogits = probs; dlogits[target] -= 1`, toy chain `dh`, `dW`, finite-difference `num` loop.
- `src/gpt2/lab/optim.py` (5.2): `adamw` (bias-corrected momentum/variance + decoupled weight decay), `lr_at` (linear warmup + cosine).
- `src/gpt2/lab/train.py` (5.3): `get_batch` `(x, y)` shift-by-one, `forward`/`backward`, full training loop, greedy sample.
- `src/gpt2/lab/tinyRun.json` (5.3, supplied separately): real-run playback data.

**Real result by the end:** The learner has a working NumPy training stack — cross-entropy and its gradient checked numerically, an AdamW update with a warmup/cosine clock, and a complete loop that takes byte batches and turns random weights into the line "the cat sat on the mat." — and has scrubbed the real Tiny GPT-2 run from noise to readable text.

---

## 5.0 — Loss · "How surprised were you?"

- **Intro (one line, shown under the title):** Six probabilities, one right answer. Loss asks how much probability went to the truth.

- **Why this, now:** The last chapter produced six logits for "the cat sat on the" and stopped. To train anything, those six numbers must collapse into one number that says how good the guess was; surprise at the correct token is that number.

- **Main visual:** **The surprise-o-meter.** No outer panel; everything is drawn on open paper.
  - **608px:** A torn prompt strip across the top in hand-lettering: `the cat sat on the ___`. Under it, a 372px-wide rack of six upright bar columns (`" mat"`, `" rug"`, `" floor"`, `" sofa"`, `" bed"`, `" moon"`), each a pen-drawn column with height proportional to its probability (`height = p_j × 132px`, full frame = share 1.0). Above each column: token label in hand-lettering; the `" mat"` column carries a small red ribbon tag reading `correct` (text + check mark, never colour alone). On top of the `" mat"` column sits a small brass draggable weight with grip lines and up/down chevrons. Below each bar: percentage to one decimal, and a small pencil tag with the logit (`logit 3.00`, etc.; `" mat"` reads `implied logit 3.00`). The other five bars are pencil-hatched pen-blue columns. To the right (216px), the **surprise-o-meter**: a semicircular dial with ticks `0`–`7` labelled `loss`, a red needle, and a pair of doodled eyebrows above it in four hand-drawn poses (flat, mildly raised, high arch, hairline jump). Under the dial, a serrated receipt slip shows four monospaced lines: `p(" mat") = 0.428`, `loss = -ln p = 0.848`, `perplexity = e^loss = 2.34`, `implied logit for " mat" = 3.00`; below it a one-line handwritten gauge caption. Under the bars, a handwritten formula strip: `softmax: p = e^z / Σ e^z · the six shares add to 1` with an arrow to the bars, and `loss = -ln p(correct)` with a highlighter swipe under `correct`. Across the bottom, a hand-drawn **ruler slider** (360×36 visual, full-width native range input) labelled `share of probability given to " mat"`, with three tick buttons pinned on it: `rare · 0.026 (as likely as " moon")`, `split · 0.428 (the real model)`, `certain · 1.000 (p = 1)`.
  - **350px:** Everything stacks: prompt strip, six columns across the full 350px width (tokens 11px hand-lettering; logit tags hidden; percentages stay at 9.5px mono), then the surprise-o-meter redrawn as a horizontal 350×46 thermometer strip with the eyebrow at its left end and the same 0–7 ticks, then the receipt slip, formula strip, caption, ruler and tick buttons (tick buttons wrap to two rows).
  - **280px:** Prompt strip in two lines; columns 96px tall with 9px labels; percentages shown under every bar; thermometer 280×40; receipt values as a 2×2 grid with the logit line underneath; tick buttons as one wrapped row of short labels (`rare 0.026`, `split 0.428`, `certain 1.000`).
  - **Motion:** On first view (motion allowed), bars grow from zero in 400ms with a 60ms stagger, the needle swings once and settles in 380ms, and the highlighter swipe draws on in 300ms. While dragging, bars and needle track the pointer directly with no lag.
  - **Reduced-motion static pose:** The canonical split at rest — bars at 0.428 / 0.235 / 0.157 / 0.096 / 0.058 / 0.026, needle at 0.848, eyebrows mildly raised, readout `0.428 / 0.848 / 2.34`, everything already drawn. Every change snaps instantly; no stagger, no needle swing, no swipe draw-on.

- **Interaction:**
  - **State:** `pMat` (number in `[0.001, 1.0]`, initial `0.4281` = the canonical split rounded to four decimals). Fixed constants: other-five ratio `[0.4108, 0.2754, 0.1670, 0.1013, 0.0455]` (canonical non-target probabilities divided by their sum `0.5719`), and `LOG_SUM_OTHERS = ln(Σ_{j≠0} e^{z_j}) = ln(26.8336) = 3.28966`.
  - **Derived:** `probs = [pMat, (1 − pMat) × ratio[0..4]]`; `loss = −ln(pMat)` (clamp to `0` at `pMat = 1` so it never shows `-0.000`); `ppl = 1 / pMat`; `impliedLogit = ln(pMat / (1 − pMat)) + 3.28966` (at `pMat = 1` show `+∞`). Bars scale from these live probabilities; the five non-target logit tags remain fixed at `2.40, 2.00, 1.50, 1.00, 0.20`.
  - **Control 1 — brass weight drag:** Pointer-down on the weight captures the pointer and maps vertical movement linearly over the 132px frame to `pMat` (`0.001` at the baseline, `1.0` at the top of the frame). On pointer-up, snap to the nearest tick if within `±0.004` of `0.0260`, `0.4281`, or `1.0`. Works with mouse, touch, and pen; the native slider below is the full keyboard/tap equivalent.
  - **Control 2 — ruler slider (range input, `id="mat-share"`):** `min=0.001`, `max=1`, `step=0.0001`, value `pMat`, label `share of probability given to " mat"`. Custom `keydown`: `ArrowLeft/ArrowDown` `−0.001`, `ArrowRight/ArrowUp` `+0.001`, `Shift+Arrow` `±0.01`, `PageDown/PageUp` `∓/+0.05`, `Home` → `0.001`, `End` → `1.0`. `aria-valuetext` updates to `share 0.428 — loss 0.848`.
  - **Control 3 — three tick buttons:** each sets `pMat` directly (`0.0260`, `0.4281`, `1.0`) and has `aria-pressed` true when `|pMat − tick| < 0.0006`.
  - **State transitions:** Any input updates bars, needle angle (`loss / 7` mapped to `−70°…+70°`), eyebrow pose, receipt lines, the `" mat"` column's implied-logit tag, and the gauge caption (thresholds listed under Copy → Feedback). Tick arrival also reveals its pinned pencil note (stays while `pMat` remains within `0.0006` of that tick). At `pMat = 1` the other five bars drop to a bare baseline tick, the `" mat"` tag reads `implied logit +∞`, and the receipt reads `0.000` and `1.00`.
  - **Drag/tap/keyboard fallbacks:** dragging is never required; slider arrows or the three tick buttons reach every key value (`0.001 → loss 6.908`, `0.026 → 3.650`, `0.235 → 1.448`, `0.428 → 0.848`, `0.8 → 0.223`, `1.0 → 0.000`). The receipt slip is `aria-live="polite"` with throttled text on drag end / key press: `p of mat 0.428, loss 0.848, perplexity 2.34`.

- **Copy:**
  - **Title (h1):** How surprised were you?
  - **Intro:** Six probabilities, one right answer. Loss asks how much probability went to the truth.
  - **Paragraph 1:** The last row holds six raw scores, called logits. Softmax turns them into shares: exponentiate each, then divide by the total.
  - **Paragraph 2:** Now look only at the right answer, `" mat"`. Surprise is `-log p`: certain on the truth scores 0; a sliver scores huge. Perplexity, `e^loss`, is that surprise without the logarithm — 2.34 here.
  - **Paragraph 3:** Drag probability onto `" mat"` and watch the gauge. Loss isn't a scold for wrongness — it measures how surprised the truth made the model.
  - **Bridge (end caption):** One number per guess. Next: how it reaches every weight.
  - **Labels & arrow notes:**
    - Prompt strip: `the cat sat on the ___`
    - Correct tag: `correct`
    - Column sublabels: `logit 3.00`, `logit 2.40`, `logit 2.00`, `logit 1.50`, `logit 1.00`, `logit 0.20`; for `" mat"`: `implied logit 3.00` (or `implied logit +∞`)
    - Formula strip: `softmax: p = e^z / Σ e^z · the six shares add to 1` and `loss = -ln p(correct)`
    - Arrow from knob: `drag to move probability onto " mat"`
    - Gauge title & axis: `surprise-o-meter`, `loss`, ticks `0 1 2 3 4 5 6 7`
    - Receipt slip: `p(" mat") = 0.428`, `loss = -ln p = 0.848`, `perplexity = e^loss = 2.34`, `implied logit for " mat" = 3.00`
    - Slider: `share of probability given to " mat"`; end labels `0.001` and `1.000`
    - Tick buttons: `rare · 0.026 (as likely as " moon")`, `split · 0.428 (the real model)`, `certain · 1.000 (p = 1)`
    - Check pair prompt: `Which slip carries the lower loss?`; slip readouts: `p(" mat") = 0.80 · rest 0.20` and `p(" mat") = 0.15 · rest 0.85`; stamps: `loss -ln(0.80) = 0.223`, `loss -ln(0.15) = 1.897`
  - **Feedback strings & nudges:**
    - Gauge caption, `pMat = 1`: `No surprise: certain, and right.`
    - `pMat ≥ 0.8` (below 1): `Calm: " mat" was nearly certain.`
    - `0.2 ≤ pMat < 0.8`: `Mild surprise: " mat" got a real share.`
    - `0.03 ≤ pMat < 0.2`: `Eyebrows up: the model barely expected " mat".`
    - `pMat < 0.03`: `Rare and right: the eyebrow hits the ceiling.`
    - Tick note at rare: `As likely as " moon" was: loss 3.650.`
    - Tick note at certain: `p = 1 → -ln 1 = 0. Zero surprise.`
    - Tick note at split: `The real split: loss 0.848, perplexity 2.34.`
    - Check pair, pick A (0.80): `Right. 80% on the truth costs only 0.223 of surprise. Slip B's 15% costs 1.897.`
    - Check pair, pick B (0.15): nudge `Look only at " mat"'s share: 15% means -ln(0.15) = 1.897, far more surprise than 80% (0.223).` (both loss stamps then appear)
    - Check reveal line: `Same right answer, same prompt. Only the share given to " mat" changed.`

- **Check yourself:** Format: **torn-slip visual pair** (not multiple choice, no quiz panel). Two torn probability slips sit side by side in the flow under the ruler, each a mini bar chart with only two bars (`" mat"` and pencil-hatched `rest`) and the same tiny prompt line `the cat sat on the ___`: Slip A shows `" mat"` at 80% (`p(" mat") = 0.80 · rest 0.20`); Slip B shows `" mat"` at 15% (`p(" mat") = 0.15 · rest 0.85`). Each slip is a button (keyboard focusable, `aria-label="Slip A: gave mat 80 percent"` / `"Slip B: gave mat 15 percent"`).
  - Prompt: `Which slip carries the lower loss?`
  - Answer: Slip A (0.223 < 1.897).
  - On picking A: mint underline swoosh on A, stamp `loss -ln(0.80) = 0.223`; pencil stamp on B `loss -ln(0.15) = 1.897`; feedback `Right. 80% on the truth costs only 0.223 of surprise. Slip B's 15% costs 1.897.`
  - On picking B: gentle pencil nudge `Look only at " mat"'s share: 15% means -ln(0.15) = 1.897, far more surprise than 80% (0.223).` Both stamps then appear; picking A afterwards flips the mint underline. No "wrong" cross is shown.
  - Reveal (under both slips): `Same right answer, same prompt. Only the share given to " mat" changed.`

- **Python snippet:** `src/gpt2/lab/loss.py` — tested with `python3` (NumPy 2.5.4). Shapes: `logits (6,)`, `probs (6,)`, `loss` and `ppl` scalars.
```python
# loss.py — softmax and cross-entropy, the stable way
import numpy as np

logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # (6,) one row of scores
target = 0                                           # " mat"

z = logits - logits.max()                            # shift: max becomes 0, no overflow
probs = np.exp(z) / np.exp(z).sum()                  # (6,) each in (0, 1), sum 1
loss = -np.log(probs[target])                        # scalar: surprise at the right token
ppl = np.exp(loss)                                   # scalar: perplexity

np.set_printoptions(precision=3, suppress=True)
print(probs)                                         # [0.428 0.235 0.157 0.096 0.058 0.026]
print(f"loss={loss:.3f} ppl={ppl:.2f}")               # loss=0.848 ppl=2.34
```
  - **Expected output (actual run):**
    ```
    [0.428 0.235 0.157 0.096 0.058 0.026]
    loss=0.848 ppl=2.34
    ```
  - **Point at:** `z = logits - logits.max()` (subtracting the max changes no probability but keeps `exp` finite for big logits — the "stable" in stable softmax) and `loss = -np.log(probs[target])` (only the target's share is read; the other five affect loss only through the sum that sets the shares).

- **Numbers:** Every value below was verified with NumPy (and the snippets below were run with `python3`).
  - Canonical distribution, prompt `"the cat sat on the"`:
    - `tokens = [" mat", " rug", " floor", " sofa", " bed", " moon"]`
    - `logits = [3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`
    - `probs = [0.4281, 0.2349, 0.1575, 0.0955, 0.0579, 0.0260]` (full precision `[0.428088, 0.234940, 0.157485, 0.095519, 0.057935, 0.026032]`)
    - `loss = -ln(0.428088) = 0.848426` → displayed `0.848`; `ppl = exp(0.848426) = 2.33597` → `2.34`; logit gap `3.0 − 2.4 = 0.6`; `Σ_{j≠0} e^{z_j} = 26.8336`; `ln Σ = 3.28966`.
    - Other-five ratio: `[0.4108, 0.2754, 0.1670, 0.1013, 0.0455]` (sums to 1).
  - Scoop states (`p = p(" mat")`, others split `(1 − p)` by the ratio above):

    | `p(" mat")` | implied logit | loss `-ln p` | ppl `1/p` | where it appears |
    | --- | --- | --- | --- | --- |
    | `0.001` | `-3.617` | `6.908` | `1000.00` | slider minimum |
    | `0.0260` | `-0.334` | `3.650` | `38.46` | `rare` tick (as likely as `" moon"`) |
    | `0.15` | `1.555` | `1.897` | `6.67` | check-yourself Slip B |
    | `0.2349` | `2.109` | `1.448` | `4.26` | `" mat"` as likely as `" rug"` was |
    | `0.4281` | `3.000` | `0.848` | `2.34` | initial state and `split` tick |
    | `0.80` | `4.676` | `0.223` | `1.25` | check-yourself Slip A |
    | `1.000` | `+∞` | `0.000` | `1.00` | `certain` tick / `End` key |

  - Eyebrow/gauge mapping: needle angle `−70° + (loss / 7) × 140°`, gauge scale `0…7`.
  - Both snippets' source numbers come from the canonical table in `BRIEF.md`; display rounding is fixed at 3 decimals for `p` and `loss`, 2 decimals for `ppl` and implied logit.

- **Hand-drawn details:** (1) A red ribbon tag reading `correct` with a house-drawn check pinned to the top of the `" mat"` column so correctness never depends on bar colour. (2) The brass weight on `" mat"` is drawn with two chevrons and a small pencil arrow note `drag to move probability onto " mat"`. (3) The four hand-drawn eyebrow poses above the dial — flat, lift, arch, hairline — turning surprise into a face at a glance. (4) A marker-red arrow from the gauge to the `loss = -ln p` line on the receipt, plus a yellow highlighter swipe under the word `correct` in `loss = -ln p(correct)`.

- **Avoid:** Do not let bar heights encode logits (bars are probabilities; logits live only in the small tags). Do not call high loss "wrong" — a right answer can still be a surprise. Do not introduce temperature or sampling here (Lesson 6). Do not mark `" mat"` by colour alone. Do not turn the check into a bordered two-option quiz. Do not show `NaN`/`inf` in the readout at `p = 1` (`-0.000` clamped to `0.000`; logit shows `+∞`).

- **Implementation hints:** Pure helpers in a TS module (`src/gpt2/lab/loss.ts` or alongside the component): canonical constants, `scoop(pMat) → { probs, loss, ppl, impliedLogit }`, `band(pMat)`. React state: `pMat`, `pairPick: "a" | "b" | null`. Pointer drag on knob uses `setPointerCapture` and `getBoundingClientRect` of the 132px bar frame; range input uses native `input` with custom `onKeyDown` (prevent default for arrows/PageUp/Down/Home/End). Reuse existing `Swoosh`, `Sketch`/`roughRect`/`roughLine` (seeded paths), and the range-input styling of `Slider`; build a local tick-button row. Respect `prefers-reduced-motion` in CSS for bar transitions, needle swing, and swipe draw-on. At 280px keep 6 columns ≥40px wide each; the receipt reads as a 2×2 grid.

---

## 5.1 — Backprop · "Pass the blame backward."

- **Intro (one line, shown under the title):** Loss is one number. Backpropagation hands every weight a tiny return slip: nudge this way.

- **Why this, now:** We know how good the guess was and how AdamW will nudge weights (5.2), but the weights sit behind attention, LayerNorm, and dot products. Something has to carry the single number `0.848` back to every weight; that carrier is the gradient.

- **Main visual:** **The reverse conveyor.** A hand-drawn belt runs horizontally across the stage at 608px with two roller wheels and motion ticks. On the belt surface, faint pencil arrows point right labelled `forward →`; above the belt a bold pen-blue arrow points left labelled `blame travels backward ←`. A small red hand-truck (the "returns trolley") rides on the belt carrying a torn slip; it moves from right to left as stages advance. Four numbered stations sit in a rail above the belt: `1 Loss`, `2 Softmax`, `3 Dot product`, `4 Into the block` (the active one carries a yellow highlighter swipe).
  - **Stage 1 (Loss):** the trolley sits at the far right beside a hanging receipt reading `Loss 0.848`; the other stations are quiet pencil outlines.
  - **Stage 2 (Softmax):** station header in hand-lettering: `dlogits = probs; dlogits[target] -= 1`. Six torn returns slips appear on the belt, one per candidate, each monospaced: `" mat"  -0.572  ↑ raise` (double-ringed in marker-red, paper-clipped, stamped `target: p − 1`); `" rug"  +0.235  ↓ lower`; `" floor"  +0.157  ↓ lower`; `" sofa"  +0.096  ↓ lower`; `" bed"  +0.058  ↓ lower`; `" moon"  +0.026  ↓ lower` (the last five bracketed with pencil note `not target: just +p`). The `↑ raise` / `↓ lower` words and arrows carry the sign so colour is never the only cue.
  - **Stage 3 (Dot product):** station header `z_j = w_j · h`. A card on the belt shows the tiny stand-in `h = [1.5, 1.0]`; two weight tape strips (`W_mat = [1.0, 1.5]`, `W_rug = [1.2, 0.6]`) lie under it. A calculation slip unrolls beneath the belt with monospaced lines: `dh = dlogits @ W = [-0.040, -0.570]`; `dW_mat = -0.572 × h = [-0.858, -0.572] → raise`; `dW_rug = +0.235 × h = [+0.352, +0.235] → lower`; handwritten arrow note: `a weight's blame = blame arriving × the input it multiplied`. A small circled `W[0,0] = 1.0` marks the entry the finite-difference check nudges.
  - **Stage 4 (Into the block):** the trolley exits left into a small sketched block stack; the calculation slip shows the real-model shapes: `Real head: logits = h @ wte.T`; `dh = dlogits @ wte → (T, 64)`; `dwte = dlogits.T @ h → (256, 64)`; `np.add.at(dwte, ids, dh) → scatter-add into rows (Lesson 2.0)`; pencil note `the same rule runs at every earlier layer: ln_f, both blocks, ln_1, wpe`.
  - **Finite-difference slip:** when the toggle is on, an additional torn slip slides out under the calculation slip in every stage, stamped diagonally in mint outline `checked numerically`.
  - **350px:** The belt compresses to a 350px 4-stop mini-rail (numbered circles 1–4 with left-pointing arrows between them; the active station name in hand-lettering below). The active station's content renders full-width beneath: Stage 2 slips wrap into a 3×2 grid; Stage 3/4 calculation lines use `white-space: pre-wrap` at 11px mono.
  - **280px:** Rail shows numbered circles with 12px labels; slips 3×2 at 9.5px mono (token, number, arrow word — the "not target" bracket note moves to one line above); calculation slip wraps at 10px mono; finite-difference slip wraps to 6 short lines.
  - **Motion:** On stage change (motion allowed), the trolley slides left 240ms ease-out; newly revealed slips flip face-up with 50ms stagger; the calculation slip cross-fades 120ms. On first load the belt and stations draw themselves with a 350ms stroke-dasharray pass.
  - **Reduced-motion static pose:** Stage 1 at rest: belt, trolley at the Loss receipt, rail tabs drawn, slips hidden, calculation slip showing the Stage 1 line. Stage changes swap content instantly; no slide, flip, or cross-fade.

- **Interaction:**
  - **State:** `stage: 1 | 2 | 3 | 4` (initial `1`), `fdOn: boolean` (initial `false`), `rugPick: "up" | "down" | null` (initial `null`).
  - **Controls:** rail buttons `1 Loss`, `2 Softmax`, `3 Dot product`, `4 Into the block` (native buttons with `aria-current="step"`; roving tabindex so Left/Right arrows move and activate while the rail has focus); primary button `← Back one step` (advances `stage + 1`, disabled at stage 4 with label unchanged); secondary text button `Reset` (appears when `stage > 1 || fdOn || rugPick`, resets everything to initial). Toggle switch `Check with finite differences` using the shared `Toggle` kit (`off`/`on`), label fixed, `aria-checked`.
  - **Transitions:** Every control change updates stage visibility, the active rail highlight, the calculation slip text, and the trolley position (`left` = station center at 608px; under the active rail stop at ≤350px). Activating `fdOn` reveals/folds the finite-difference slip and toggles the pencil circle on `W[0,0]`. Stage 2 shows the sign-prediction check slip directly beneath the `" rug"` returns slip; it stays answered once picked. Re-clicking a stamp re-shows its feedback (non-punishing).
  - **Exact calculation slip copy per stage:**
    - Stage 1: `Loss = 0.848 — one number for one guess. Press "Back one step" to hand out the first blame.`
    - Stage 2: `target " mat": 0.428 - 1 = -0.572  (raise it)` and `the rest: +0.235  +0.157  +0.096  +0.058  +0.026  (lower them)`
    - Stage 3: `dh = dlogits @ W = [-0.040, -0.570]  (goes further back)` / `dW_mat = -0.572 × h = [-0.858, -0.572]  → raise` / `dW_rug = +0.235 × h = [+0.352, +0.235]  → lower`
    - Stage 4: `Real head: logits = h @ wte.T` / `dh = dlogits @ wte → (T, 64)` / `dwte = dlogits.T @ h → (256, 64)` / `np.add.at(dwte, ids, dh) → scatter-add into rows (Lesson 2.0)` / `then repeat the same rule: ln_f, both blocks, ln_1, wpe`
  - **Finite-difference slip copy (exact):** `nudge W[0,0] by +1e-6: loss 0.84842490` / `nudge W[0,0] by -1e-6: loss 0.84842662` / `(0.84842490 - 0.84842662) / 2e-6 = -0.857868` / `analytic dW[0,0] = -0.571912 × 1.5 = -0.857868  — match` / `largest miss over 12 W and 2 h entries: 9.3e-11 (W), 1.3e-10 (h)`; stamp `checked numerically`.
  - **Keyboard/tap fallbacks:** stage rail and buttons are native `<button>`s; the primary button is reachable by Tab; the check stamps are two real buttons inside the stage; all content changes are announced through a polite live region that reads the calculation slip line(s) for the new stage. Tap targets ≥44px tall. The trolley itself is decorative (`aria-hidden`).

- **Copy:**
  - **Title (h1):** Pass the blame backward.
  - **Intro:** Loss is one number. Backpropagation hands every weight a tiny return slip: nudge this way.
  - **Paragraph 1:** At the softmax, the slip is one line. The right token's blame is its probability minus one; every other token's is just its probability.
  - **Paragraph 2:** Back at a dot product, blame splits by local slope: each weight gets the blame arriving times the input it multiplied. Negative pushes it up; positive pushes it down.
  - **Paragraph 3:** Walk back through attention, LayerNorm, and the embedding lookup applying the same rule, and every weight in the model has a direction.
  - **Bridge (end caption):** Every weight has a direction. How far should AdamW step?
  - **Labels & arrow notes:**
    - Belt labels: `forward →`, `blame travels backward ←`
    - Rail: `1 Loss`, `2 Softmax`, `3 Dot product`, `4 Into the block`
    - Stage 1: `Loss 0.848`
    - Stage 2 header: `dlogits = probs; dlogits[target] -= 1`
    - Stage 2 bracket notes: `target: p − 1` and `not target: just +p`
    - Stage 3 header: `z_j = w_j · h`; card `h = [1.5, 1.0]`; strips `W_mat = [1.0, 1.5]`, `W_rug = [1.2, 0.6]`; aria/display note `W @ h reproduces the logits 3.0, 2.4, 2.0, 1.5, 1.0, 0.2`
    - Exit arrow: `into the block`
    - Buttons: `← Back one step`, `Reset`
    - Toggle: `Check with finite differences` · `off` / `on`
    - Check stamps: `↑ +0.235`, `↓ −0.235`
    - Check reveal slip: `dlogits(" rug") = +0.235  →  nudge the logit down ↓`
  - **Feedback strings & nudges:**
    - Sign check, correct (`↑ +0.235`): `Yes: dlogit = +0.235. Positive slope means step the other way — lower the logit.`
    - Sign check, wrong (`↓ −0.235`): nudge `Only the target gets the −1. Every other token keeps +p, so " rug" is +0.235.`
    - Reveal after either pick: completion line on the slip `dlogits(" rug") = +0.235  →  nudge the logit down ↓` (plus the exact multiply shown: `+0.235 = +p(" rug")`).

- **Check yourself:** Format: **inline sign-prediction slip** clipped under the `" rug"` returns slip at Stage 2 (no bordered card, no "guess first" banner). The slip has a pencil blank for the sign and two arrow stamps as buttons: `↑ +0.235` and `↓ −0.235`.
  - Prompt (body font, with a small hand-drawn arrow to the `" rug"` slip): `" rug" got 23.5%. Is ∂loss/∂logit(" rug") positive (↑) or negative (↓)?`
  - Answer: `↑ +0.235` (positive gradient; the nudge then lowers the logit).
  - On correct: mint tick on the `↑ +0.235` stamp; feedback `Yes: dlogit = +0.235. Positive slope means step the other way — lower the logit.`
  - On wrong: gentle pencil nudge `Only the target gets the −1. Every other token keeps +p, so " rug" is +0.235.`; the `↑ +0.235` stamp then receives a mint tick so the reveal is complete.
  - Reveal (both cases): the slip's blank completes as `dlogits(" rug") = +0.235  →  nudge the logit down ↓`.
  - Keyboard/tap: both stamps are buttons, focusable and pressable with Enter/Space; feedback is `aria-live="polite"`.

- **Python snippet:** `src/gpt2/lab/backprop.py` — tested with `python3` (NumPy 2.5.4). Shapes: `logits (6,)`, `probs (6,)`, `dlogits (6,)`, `h (2,)`, `W (6, 2)`, `W @ h (6,)` (equals the canonical logits), `dh (2,)`, `dW (6, 2)`, `num (6, 2)`.
```python
# backprop.py — blame at the logits, then one step further back
import numpy as np

logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])    # (6,)
probs = np.exp(logits - logits.max()); probs /= probs.sum()
target = 0                                            # " mat"
dlogits = probs.copy()
dlogits[target] -= 1.0                                # [-0.572, 0.235, 0.157, ...]

h = np.array([1.5, 1.0])                              # (2,) toy stand-in for a 64-row
W = np.array([[1.0, 1.5], [1.2, 0.6], [0.8, 0.8],     # (6, 2) rows stand in for wte rows
              [1.0, 0.0], [0.4, 0.4], [0.2, -0.1]])   # W @ h == the logits above
dh = dlogits @ W                                      # (2,) blame for the hidden row
dW = np.outer(dlogits, h)                             # (6, 2) blame for each weight

def loss_of(Wx, hx):
    z = Wx @ hx; z -= z.max(); p = np.exp(z) / np.exp(z).sum()
    return -np.log(p[target])

eps = 1e-6                                            # finite-difference check
num = np.zeros_like(W)
for i in range(6):
    for k in range(2):
        E = np.zeros_like(W); E[i, k] = eps
        num[i, k] = (loss_of(W + E, h) - loss_of(W - E, h)) / (2 * eps)
print("dlogits", np.round(dlogits, 3))                # [-0.572  0.235  0.157  0.096  0.058  0.026]
print("dh", np.round(dh, 3), "dW[0]", np.round(dW[0], 3))  # dh [-0.04 -0.57] dW[0] [-0.858 -0.572]
print("max |num - dW| =", f"{np.abs(num - dW).max():.1e}")  # max |num - dW| = 9.3e-11
```
  - **Expected output (actual run):**
    ```
    dlogits [-0.572  0.235  0.157  0.096  0.058  0.026]
    dh [-0.04 -0.57] dW[0] [-0.858 -0.572]
    max |num - dW| = 9.3e-11
    ```
  - **Point at:** `dlogits[target] -= 1.0` (the one subtraction that turns probabilities into blame) and `dh = dlogits @ W` / `dW = np.outer(dlogits, h)` (every weight's blame = blame arriving × the input it multiplied). The `num` loop is the finite-difference check the toggle animates.

- **Numbers:** Every value below was verified with NumPy (and the snippets below were run with `python3`).
  - `probs = [0.428088, 0.234940, 0.157485, 0.095519, 0.057935, 0.026032]`
  - `dlogits = probs − onehot(" mat") = [-0.571912, +0.234940, +0.157485, +0.095519, +0.057935, +0.026032]` → shown as `[-0.572, +0.235, +0.157, +0.096, +0.058, +0.026]`.
  - Check-yourself: `dlogits(" rug") = +0.234940` (`+0.235`), positive; `p(" rug") = 0.2349` is the source of the `23.5%` in the prompt.
  - Toy chain: `h = [1.5, 1.0]`; `W = [[1.0, 1.5], [1.2, 0.6], [0.8, 0.8], [1.0, 0.0], [0.4, 0.4], [0.2, -0.1]]`; `W @ h = [3.0, 2.4, 2.0, 1.5, 1.0, 0.2]` exactly (canonical logits).
  - `dh = dlogits @ W = [-0.0401, -0.5703]` (`[-0.040, -0.570]`); `dW = outer(dlogits, h)` rows: `" mat" [-0.8579, -0.5719]`, `" rug" [+0.3524, +0.2349]`, `" floor" [+0.2362, +0.1575]`, `" sofa" [+0.1433, +0.0955]`, `" bed" [+0.0869, +0.0579]`, `" moon" [+0.0390, +0.0260]`.
  - Finite differences at `W[0,0] = 1.0`, `eps = 1e-6`: `loss(W + E) = 0.8484249019`, `loss(W − E) = 0.8484266176`, `(up − down) / 2e-6 = -0.857868`; analytic `dW[0,0] = dlogits[0] × h[0] = -0.571912 × 1.5 = -0.857868`. Largest absolute mismatch across all 12 `W` entries: `9.32e-11`; across the 2 `h` entries: `1.33e-10`.
  - Real-model shape formulas (Stage 4): `logits = h @ wte.T` with `h (T, 64)` and `wte (256, 64)`; `dh = dlogits @ wte → (T, 64)`; `dwte = dlogits.T @ h → (256, 64)`; tied-embedding rows receive `dh` by scatter-add (`np.add.at(dwte, ids.ravel(), dh.reshape(-1, 64))`).
  - Sign convention to keep consistent everywhere: gradient descent updates `w ← w − lr × grad`; negative gradient ⇒ raise `w`; positive gradient ⇒ lower `w`.

- **Hand-drawn details:** (1) Belt arrows: faint pencil arrows pointing right (`forward →`) under a bold pen-blue left-pointing arrow and trolley (`blame travels backward ←`), so the reversal is physical. (2) The `" mat"` slip is paper-clipped, double-ringed in marker-red, and stamped `target: p − 1`, while the other five share a single pencil bracket stamped `not target: just +p`. (3) Small diagonal arrows on `dW_mat` (`↗ raise`) and `dW_rug` (`↘ lower`) echoing the sign of each row's blame. (4) A mint diagonal stamp `checked numerically` that lands across the finite-difference slip with the two loss values underlined in pencil; at Stage 3 a pencil circle around `W[0,0] = 1.0` ties the stamp to the number being nudged.

- **Avoid:** Do not let `negative gradient` read as "move down" — spell out the minus sign in gradient descent each time a nudge direction is shown (negative blame → raise the logit). Do not dump all 6×2 `dW` rows on the stage; show `W_mat` and `W_rug` and say the rest follow identically. Do not present backprop as a second forward pass or as separate from the chain rule. Do not hide the `−1` in a formula: it is the whole sign story. Do not turn the finite-difference toggle into the main interaction, and do not reuse 5.0's gauge or 5.2's sliders.

- **Implementation hints:** Pure helpers (TS port with identical floats): `ceGrad(probs, target) → number[]`; `toyChain()` returning `h, W, dh, dW`; `finiteDiffCheck()` returning `{ up, down, fd, analytic, maxErrW, maxErrH }` — unit-test against the numbers above. React state: `stage`, `fdOn`, `rugPick`. Rail buttons with roving tabindex (`aria-current="step"`); stage content in a live region (`aria-live="polite"`). Use shared `Toggle` for finite differences, `Sketch` for belt/rollers/stamps; seeded rough.js paths. At ≤350px the mini-rail replaces the belt diagram; slips wrap 3×2. Reduced motion: disable trolley transition and flip stagger via `prefers-reduced-motion`.

---

## 5.2 — AdamW · "Two notebooks and a clock."

- **Intro (one line, shown under the title):** Gradients give directions. AdamW picks the stride: two running averages, a pull toward zero, and a clock.

- **Why this, now:** 5.1 handed every weight a signed number, but not how far to move — raw slopes vary wildly in size and a fixed stride either crawls or overshoots. AdamW scales each step by its own recent gradient history, adds weight decay, and rides a learning-rate clock.

- **Main visual:** **The hiker's valley.** Open paper, one hand-drawn 1-D loss bowl `L(w) = 0.1 (w − 3)²` plotted over `w ∈ [−0.5, 4.5]` (608×240px at desktop, x-axis labelled `w`, y-axis labelled `loss`; formula written beside the curve). At `w = 0`, a small tent-and-signpost marks `start · w = 0 · L = 0.90` and also carries the `0 · weight-decay anchor` post (a little wooden stake from which a pencil rope runs to the red hiker). At the valley bottom `w = 3`, a small flag reads `bottom · w = 3 · L = 0`.
  - **Two walkers on the curve:** the **AdamW hiker** (red cap, walking stick) carries a small cart with two cloth notebooks: a blue notebook whose cover reads `momentum · m = -0.0600` and a red notebook whose cover reads `variance · v = 0.000360` (live numbers, rewritten each step), plus a braided pencil rope to the `0` post labelled `weight decay` (rope thickness and arrow length scale with `lr × wd × |w|`; at `wd = 0` it hangs slack as a dotted line). The **SGD walker** (blue cap, pencil tucked behind the ear) walks the same bowl with dotted footprints only — no notebooks, no rope. Each leaves dotted footprints in its ink; a torn scoreboard slip pinned at the curve's right lists both: `step 1 · AdamW w = 0.1000 · loss 0.8410` and `step 1 · SGD w = 0.0600 · loss 0.8644` (step 0: both `w = 0.0000 · loss 0.9000`). A small pencil arrow note beside the notebooks reads `÷ √v keeps the stride steady`; the rope is annotated `w ← w × (1 - lr·wd)` and `tug toward 0`.
  - **Control strip under the curve (608px):** left column (296px) two stacked shared-kit sliders: `learning rate` (`0.00`–`0.30`, step `0.01`, default `0.10`) and `weight decay` (`0.00`–`0.30`, step `0.01`, default `0.01`). Right column: a row of doodled buttons `Step`, `Run 10 steps`, `Reset`; under them the Toggle `Ride the LR clock` (`off` / `on`, default `off`); under that a one-line lr readout: when off `steady lr 0.10`; when on `this step: peak 0.10 × 0.125 = 0.0125`.
  - **The LR clock strip (608×124px, under the control strip):** a tape-pinned strip with an alarm-clock doodle at the left (hands show the current clock step when riding; static at step 1 otherwise) and a hand-drawn schedule chart across steps `1…40`: steps `1–8` shaded with a yellow highlighter band labelled `warmup · linear`; steps `9–40` a pen-blue cosine curve falling from `0.10` to `0.01` labelled `cosine · down to 10% of peak`; x-ticks `1`, `8`, `40`. Beneath the chart, a native range scrubber `run clock` (`min 0`, `max 39`, `step 1`, default `0`) with readout `step 17 of 40 · lr 0.0860 (0.860 × peak 0.10)` (prefixed `preview: ` when clock is off); when the clock finishes: `clock done · 40 of 40`.
  - **350px:** Curve 350×190 with the two walkers and compact notebook chips under it (`m -0.0600`, `v 0.000360`); sliders stack full width; buttons row `Step`, `Run 10 steps`, `Reset` across; scoreboard as two two-line slips side by side; clock strip 350×112 (dial 44px + chart 290px); scrubber full width.
  - **280px:** Curve 280×170; walkers redraw smaller, rope hidden below `wd < 0.02` and shown as a short tug arrow from the hiker; scoreboard stacks as two lines (`AdamW step 1 · w 0.1000 · loss 0.8410`); clock strip 280×104 with dial shrunk to a small bell-and-hands glyph; labels shorten to `steps 1–8 warmup` and `steps 9–40 cosine → 10%`.
  - **Motion:** On `Step` (motion allowed), both walkers hop along the bowl in 220ms ease-out leaving a footprint; `Run 10 steps` advances in 10 hops spaced 70ms; the clock hand ticks 180ms and the notebook numbers rewrite with a quick pencil-write fade (100ms). On first view the curve and schedule draw on via stroke-dasharray (350ms).
  - **Reduced-motion static pose:** Everything fully drawn; walkers at `w = 0` (`loss 0.9000`); clock hand at step 1; empty trails; no draw-on. Every `Step`, `Run 10 steps`, and scrubber change snaps instantly (no hops, no stagger, no fade).

- **Interaction:**
  - **State:** `lr` (default `0.10`), `wd` (default `0.01`), `clockOn` (default `false`), `t` (clock index `0…40`, default `0`), walker count `n` (default `0`), `adam = { w, m, v }` (all `0`), `sgd = { w }` (`0`), `resetFlash` (boolean, transient).
  - **Simulation (pure functions, identical to the snippet):** `L(w) = 0.1 (w − 3)²`; `slope(w) = 0.2 (w − 3)`. AdamW step for walker step `k = n + 1` with effective lr `lrEff`:
    - `m ← 0.9 m + 0.1 g`; `v ← 0.999 v + 0.001 g²`; `mHat = m / (1 − 0.9^k)`; `vHat = v / (1 − 0.999^k)`; `w ← w × (1 − lrEff × wd) − lrEff × mHat / (√vHat + 1e-8)`.
    - SGD step (same lr, no momentum, no decay): `w ← w − lrEff × slope(w)`.
    - When `clockOn` is false: `lrEff = lr`. When true: `lrEff = lr_at(t, lr, warmup=8, total=40)` (0-based clock index `s = t`; UI label displays `step s+1 of 40`). Each step uses the current `t`, then `t ← min(40, t + 1)`, `n ← n + 1`. At `t = 40` the Step and Run buttons are disabled and the primary button reads `Clock done`.
  - **Clock scrubber:** sets `t` directly (`0…39`) without moving the walkers. The schedule chart and clock hand follow `t`; the readout shows `step {t+1} of 40 · lr {lr_at(t, lr) formatted 4dp} ({multiplier formatted 3dp} × peak {lr formatted 2dp})`. When `clockOn` is false the readout is prefixed `preview: ` and does not affect the walk.
  - **Sliders / toggle:** changing `lr`, `wd`, or flipping `clockOn` resets both walkers, `t = 0`, `n = 0`, `adam = {0,0,0}`, `sgd = {0}`, and flashes the pencil note `Reset: new settings, fresh walkers.` for 1.4s. `Step` disabled at `clockOn && t === 40`; `Run 10 steps` performs up to 10 steps (fewer if the clock runs out); `Reset` clears walkers and clock and tucks the note away.
  - **What the scoreboard reads after various states (verified):**
    - Step 1, steady lr 0.10, wd 0.01: `AdamW w = 0.1000 · loss 0.8410`; `SGD w = 0.0600 · loss 0.8644`. Notebooks: `m = -0.0600`, `v = 0.000360`.
    - Step 10: `AdamW w = 0.9814 · loss 0.4075`; `SGD w = 0.5488 · loss 0.6008`.
    - Step 40: `AdamW w = 2.9616 · loss 0.0001`; `SGD w = 1.6629 · loss 0.1788`.
    - Clock on, peak 0.10, wd 0.01: after step 1 (`lr 0.0125`) `AdamW w = 0.0125 · loss 0.8925`, `SGD w = 0.0075 · loss 0.8955`; after step 8 (`lr 0.1000`) `AdamW w = 0.4470 · loss 0.6518`, `SGD w = 0.2600 · loss 0.7508`; after step 40 (`lr 0.0100`, clock done) `AdamW w = 1.9681 · loss 0.1065`, `SGD w = 1.0781 · loss 0.3694`.
    - Weight decay at step 40 (steady, lr 0.10): `wd = 0.00 → AdamW w = 3.0077 (loss 0.0000)`; `0.01 → 2.9616 (0.0001)`; `0.10 → 2.5848 (0.0172)`; `0.30 → 1.9491 (0.1104)`.
  - **Keyboard/tap fallbacks:** both sliders are the shared native range inputs (arrow keys, Home/End); `Step` / `Run 10 steps` / `Reset` are native buttons (also allow Space/Enter when focused); the Toggle is a real switch button; the scrubber is a native range input (`aria-valuetext="clock step 17, lr 0.0860"`). The scoreboard is `aria-live="polite"` and updates on step completion (not during a `Run 10 steps` burst — only with the final state). Dragging is never required.

- **Copy:**
  - **Title (h1):** Two notebooks and a clock.
  - **Intro:** Gradients give directions. AdamW picks the stride: two running averages, a pull toward zero, and a clock.
  - **Paragraph 1:** SGD steps straight along the slope. AdamW's hiker keeps two notebooks: momentum, a running average of gradients, and variance, a running average of squared gradients. Their ratio keeps steps steady even on tiny slopes.
  - **Paragraph 2:** Weight decay shrinks every weight a hair each step — a pull toward zero that stops weights drifting huge.
  - **Paragraph 3:** The learning rate is the stride. The clock warms it up linearly, then eases it along a cosine to a tenth of peak.
  - **Bridge (end caption):** Every piece exists. Press play on a real run.
  - **Labels & arrow notes:**
    - Curve: `w`, `loss`, `L(w) = 0.1 (w - 3)²`, `start · w = 0 · L = 0.90`, `bottom · w = 3 · L = 0`, `0 · weight-decay anchor`
    - Walkers & notebooks: `AdamW`, `SGD`, `momentum`, `variance`, `running average of gradients`, `running average of squared gradients`, `÷ √v keeps the stride steady`, `weight decay`, `w ← w × (1 - lr·wd)`, `tug toward 0`
    - Sliders: `learning rate` (`0.00` / `0.30`), `weight decay` (`0.00` / `0.30`)
    - Toggle: `Ride the LR clock` (`off` / `on`); buttons `Step`, `Run 10 steps`, `Reset`, `Clock done`
    - Readout: `steady lr 0.10` / `this step: peak 0.10 × 0.125 = 0.0125`
    - Scoreboard: `step 0 · AdamW w = 0.0000 · loss 0.9000`, `step 0 · SGD w = 0.0000 · loss 0.9000`
    - Clock: `the LR clock`, `warmup · linear`, `cosine · down to 10% of peak`, ticks `1`, `8`, `40`, `run clock`, `step 17 of 40 · lr 0.0860 (0.860 × peak 0.10)`, `preview: `, `clock done · 40 of 40`
    - Check levers: `Predict both before you pull: what does AdamW do?`, `lr = 0`, `lr = 2.0`, `wd = 0.01, steady lr`, outcome tags `stays at 0.0000`, `leaps past the valley and bounces`, `glides to 3.0000 and stops`, button `Test the levers`, results `w = 0.0000 · loss 0.9000 every step` and `0 → 2.000 → 3.702 → 4.665 → 4.796 → 4.386 → 3.705 → 2.955 → 2.310`
  - **Feedback strings & nudges:**
    - Reset flash: `Reset: new settings, fresh walkers.`
    - Levers, `lr = 0` correct (tag 1): `Right: every update multiplies by lr. At 0, nothing moves.`
    - Levers, `lr = 0` wrong: `Look at the update: w - lr × (...). With lr = 0 the step is zero forever.`
    - Levers, `lr = 2.0` correct (tag 2): `Right: step 2 lands at 3.702, past the bottom, and it keeps bouncing (4.665, 4.796…).`
    - Levers, `lr = 2.0` wrong (tag 3): `A stride of 2.0 can't stop at 3.0: momentum carries it to 3.702 on step 2, then 4.665.`
    - Levers, `lr = 2.0` wrong (tag 1): `lr = 2.0 is the opposite extreme: nothing damps the first leap of 2.0.`
    - Levers reveal note: `Huge lr overshoots; zero lr never starts. The clock's job is to keep the stride in between.`

- **Check yourself:** Format: **two-lever prediction strip** (distinct from 5.0's visual pair and 5.1's sign slip): a taped instrument strip below the clock with two drawn lever switches, `lr = 0` and `lr = 2.0` (note on the strip: `wd = 0.01, steady lr`; other settings as above). Under each lever sit three torn outcome tags as radio-style buttons (arranged in a row, roving tabindex with Left/Right arrows, Space/Enter selects): `stays at 0.0000`, `leaps past the valley and bounces`, `glides to 3.0000 and stops`. A small button `Test the levers` reveals both mini bowl trails and checks each lever's chosen tag.
  - Prompt: `Predict both before you pull: what does AdamW do?`
  - Answers: `lr = 0` → tag 1 (`stays at 0.0000`: `w = 0.0000 · loss 0.9000 every step` for any number of steps); `lr = 2.0` → tag 2 (`leaps past the valley and bounces`: `0 → 2.000 → 3.702 → 4.665 → 4.796 → 4.386 → 3.705 → 2.955 → 2.310`).
  - Feedback: per-lever mint tick or pencil nudge using the strings above; `Test the levers` is enabled once both levers have a tag (or reveals a gentle note `Pick an outcome for each lever first.` if pressed early). After testing, the mini bowl draws the footprints for lever 1 (a single stacked dot at 0) and lever 2 (eight footprints along the bowl with the numbers above); the reveal note appears beneath.
  - Re-selecting a tag after testing re-checks it without penalty; answers are never marked with a red cross.
  - Keyboard/tap: tags are buttons; levers are buttons with `aria-pressed`; results are `aria-live="polite"`. At ≤280px, the three tags per lever become a vertical list of three tap rows.

- **Python snippet:** `src/gpt2/lab/optim.py` — tested with `python3` (NumPy 2.5.4). Scalars throughout; `adamw` returns `(w, m, v)`; `lr_at` returns a scalar. (At this horizon the design is 1-D, so plain floats suffice; in `train.py` the same code runs on arrays.)
```python
# optim.py — AdamW steps on L(w) = 0.1 * (w - 3)^2, plus the LR clock
import math
import numpy as np

def lr_at(step, peak, warmup=8, total=40):
    if step < warmup:
        return peak * (step + 1) / warmup                   # linear warmup: 1/8 ... 8/8
    x = (step - warmup) / (total - 1 - warmup)              # 0 .. 1 across the cosine phase
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

def adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g                               # momentum notebook
    v = b2 * v + (1 - b2) * g * g                           # variance notebook
    m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)     # bias correction
    w = w * (1 - lr * wd)                                   # decoupled weight decay
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v

w, m, v = 0.0, 0.0, 0.0
for t in range(1, 4):
    g = 0.2 * (w - 3.0)                                     # slope of L(w)
    w, m, v = adamw(w, m, v, g, t, lr=0.10, wd=0.01)
    print(f"step {t}: w={w:.4f}  loss={0.1 * (w - 3) ** 2:.4f}")
print("clock:", [round(lr_at(s, 0.10), 4) for s in (0, 7, 16, 24, 39)])
```
  - **Expected output (actual run):**
    ```
    step 1: w=0.1000  loss=0.8410
    step 2: w=0.1998  loss=0.7841
    step 3: w=0.2993  loss=0.7294
    clock: [0.0125, 0.1, 0.086, 0.0527, 0.01]
    ```
  - **Point at:** `w = w * (1 - lr * wd)` before the gradient step (decoupled weight decay — it acts on the weight, not on the gradient) and `m_hat / (np.sqrt(v_hat) + eps)` multiplied by `lr` (bias-corrected notebooks set the stride). The last line reads the clock at 0-based steps `0, 7, 16, 24, 39`.

- **Numbers:** Every value below was verified with NumPy (and the snippets below were run with `python3`).
  - Landscape: `L(w) = 0.1 (w − 3)²`; `slope(w) = 0.2 (w − 3)`; `L(0) = 0.9000`, `L(3) = 0`; hyperparameters `β1 = 0.9`, `β2 = 0.999`, `eps = 1e-8`.
  - **Step 1 worked (steady lr 0.10, wd 0.01, from `w = 0, m = 0, v = 0`):** `g = -0.6000`; `m = -0.0600`; `mHat = -0.6000`; `v = 0.000360`; `vHat = 0.3600`; `√vHat = 0.6000`; `mHat / (√vHat + eps) = -0.99999998`; decay factor `1 − 0.1 × 0.01 = 0.999` (acts on `w = 0`, so no change yet); `w1 = 0 + 0.1 × 0.99999998 = 0.099999998` → `0.1000`; `L = 0.8410`. SGD step 1: `g = -0.6`, `w1 = 0 − 0.1 × (-0.6) = 0.0600`, `L = 0.8644`.
  - **Step 2 worked:** `g = -0.5800`; `m = -0.1120`; `mHat = -0.5895`; `v = 0.00069604`; `vHat = 0.3482`; `√vHat = 0.5901`; ratio `-0.998973`; decay `0.1 × 0.999 = 0.0999`; `w2 = 0.0999 + 0.1 × 0.998973 = 0.199797` → `0.1998`; `L = 0.7841`. Step 3: `w3 = 0.2993`, `L = 0.7294`.
  - **Steady lr 0.10, wd 0.01 trajectory:**

    | step | AdamW `w` | AdamW loss | SGD `w` | SGD loss |
    | --- | --- | --- | --- | --- |
    | 0 | 0.0000 | 0.9000 | 0.0000 | 0.9000 |
    | 1 | 0.1000 | 0.8410 | 0.0600 | 0.8644 |
    | 2 | 0.1998 | 0.7841 | 0.1188 | 0.8301 |
    | 3 | 0.2993 | 0.7294 | 0.1764 | 0.7973 |
    | 5 | 0.4972 | 0.6264 | 0.2882 | 0.7354 |
    | 10 | 0.9814 | 0.4075 | 0.5488 | 0.6008 |
    | 20 | 1.8634 | 0.1292 | 0.9972 | 0.4011 |
    | 30 | 2.5467 | 0.0205 | 1.3635 | 0.2678 |
    | 40 | 2.9616 | 0.0001 | 1.6629 | 0.1788 |

  - **LR clock (peak 0.10, warmup 8, total 40, cosine to 10% of peak), 0-based index `s` → UI step `s+1`:** `s=0 → 0.0125` (mult 0.125); `s=1 → 0.0250` (0.250); `s=3 → 0.0500` (0.500); `s=7 → 0.1000` (1.000); `s=8 → 0.1000` (1.000); `s=12 → 0.0964` (0.964); `s=16 → 0.0860` (0.860); `s=20 → 0.0706` (0.706); `s=24 → 0.0527` (0.527); `s=28 → 0.0352` (0.352); `s=32 → 0.0209` (0.209); `s=36 → 0.0121` (0.121); `s=39 → 0.0100` (0.100). Formula: `lr = peak × (s+1)/8` for `s < 8`; else `lr = peak × (0.1 + 0.9 × ½(1 + cos(π (s−8)/31)))`.
  - **Clock-on trajectory (peak 0.10, wd 0.01; step `k` uses index `s = k−1`):**

    | UI step `k` | lr used | AdamW `w` | AdamW loss | SGD `w` | SGD loss |
    | --- | --- | --- | --- | --- | --- |
    | 1 | 0.0125 | 0.0125 | 0.8925 | 0.0075 | 0.8955 |
    | 2 | 0.0250 | 0.0375 | 0.8776 | 0.0225 | 0.8866 |
    | 4 | 0.0500 | 0.1249 | 0.8266 | 0.0743 | 0.8559 |
    | 8 | 0.1000 | 0.4470 | 0.6518 | 0.2600 | 0.7508 |
    | 12 | 0.0979 | 0.8314 | 0.4703 | 0.4710 | 0.6396 |
    | 16 | 0.0891 | 1.1773 | 0.3322 | 0.6539 | 0.5504 |
    | 20 | 0.0748 | 1.4605 | 0.2370 | 0.8015 | 0.4834 |
    | 24 | 0.0573 | 1.6708 | 0.1767 | 0.9119 | 0.4360 |
    | 28 | 0.0394 | 1.8113 | 0.1413 | 0.9877 | 0.4049 |
    | 32 | 0.0240 | 1.8950 | 0.1221 | 1.0347 | 0.3862 |
    | 36 | 0.0136 | 1.9406 | 0.1122 | 1.0614 | 0.3758 |
    | 40 | 0.0100 | 1.9681 | 0.1065 | 1.0781 | 0.3694 |

  - **Weight decay sweep at step 40 (steady lr 0.10):** `wd 0.00 → w 3.0077, L 0.0000`; `wd 0.01 → w 2.9616, L 0.0001`; `wd 0.10 → w 2.5848, L 0.0172`; `wd 0.30 → w 1.9491, L 0.1104`. Per-step decay factor at default: `0.999`.
  - **Check-yourself lever runs (steady lr, wd 0.01, from 0):** `lr = 0`: `w = 0.0000`, `L = 0.9000` for every step (verified through 12 steps). `lr = 2.0`: `0.000 (L 0.900) → 2.000 (L 0.100) → 3.702 (L 0.049) → 4.665 (L 0.277) → 4.796 (L 0.322) → 4.386 (L 0.192) → 3.705 (L 0.050) → 2.955 (L 0.000) → 2.310 (L 0.048)`.
  - Note: 5.2's playground clock spans 40 steps; 5.3's snippet `lr_at` spans 200 steps and the real run JSON has its own step count. Same shape, different horizons — keep each horizon on its own page.

- **Hand-drawn details:** (1) Two cloth-bound pocket notebooks tucked under the red hiker's arm — blue spine `m`, red spine `v` — with a pencil scribble rewriting the numbers each step (`m = -0.0600`, `v = 0.000360`). (2) The weight-decay rope from the `0` post to the hiker: dotted and slack at `wd = 0`, taut and thicker as `wd` rises, with a tiny formula tag `w × (1 - lr·wd)` hanging from it. (3) The clock strip's yellow highlighter band over the warmup steps, the alarm-clock doodle with its two bells, and the cosine drawn as a smooth hill road with a small `10%` post at the bottom. (4) Two distinct footprint trails on the bowl — solid red-capped prints for AdamW, hollow blue prints for SGD — plus a pennant flag planted at `w = 3`.

- **Avoid:** Do not say weight decay is added into the gradient (it is decoupled: multiply the weight by `1 − lr·wd`). Do not claim AdamW always wins — here it wins because the left slope is gentle and the stride is steady; say "steady size" rather than "magic". Do not swap the two notebooks (ours: momentum = blue = first moment, variance = red = second moment). Do not skip bias correction: step 1's clean `-1.0` ratio depends on it. Do not show a 40-step table on the page; keep only the scoreboard and the trail. Do not let the levers look like a boxed quiz — they are drawn switches on a strip.

- **Implementation hints:** Port `lrAt(step, peak, warmup=8, total=40)` and `adamwStep(state, grad, k, lr, wd)` into `src/gpt2/lab/optim.ts` with unit tests for the step-1/step-2 values and clock table above; keep `simulate(lr, wd, clockOn, steps)` pure and compute trajectories for both walkers. React state as listed; reset all walker state on any slider/toggle change; guard `clockOn && t === 40` to disable stepping. Curve/walker positions: `xScale(w)` over `[−0.5, 4.5]`, `yScale(L)` over `[0, 1.4]` (max at `w = −0.5` is 1.225; axis headroom to 1.4). Reuse shared `Slider` and `Toggle`; draw curve, rope, clock, levers with seeded rough.js primitives and `Sketch`. Scoreboard live region. At 350/280 stack as specified; lever tags become buttons≥40px. Reduced motion: no transitions on walker/footprints; `Run 10 steps` commits atomically.

---

## 5.3 — Train · "Press play."

- **Intro (one line, shown under the title):** The real Tiny GPT-2 lab run. Scrub the tape and watch noise turn into text.

- **Why this, now:** Every rule so far is one sentence on a slip. Now they run together on the actual Tiny GPT-2 — the same model built across Lessons 2–4 — and the payoff is visible: a falling loss curve and samples that start as noise and end as readable lines.

- **Main visual:** **The lab bench tape recorder.** Everything reads top to bottom on open paper at 608px:
  - **Row 1 — notebook header slip:** hand-lettered title `Tiny GPT-2 · lab run`, six stamped config chips `vocab 256`, `context 64`, `n_embd 64`, `heads 4 (head_dim 16)`, `layers 2`, `params 120,576` (values sourced from `tinyRun.config` with fallbacks; see Numbers), and a taped pencil slip `training text · "{{corpus.preview}}" · {{corpus.bytes}}`.
  - **Row 2 — tape recorder + strip chart:** On the left (112×116px) a red portable tape-recorder doodle with two spoked reels that rotate with progress and a slot from which the paper chart emerges; on the right (~472×190px) the **loss chart** as a strip-chart: pen-blue polyline through `[step, loss]` from `tinyRun.loss_steps`; y-axis labelled `loss` with ticks `0` and `{{loss_steps.max}}`; x-axis labelled `step` with ticks `0`, `{{midStep}}`, `{{totalSteps}}`; small hollow red circles at each checkpoint `(checkpoint.step, checkpoint.loss)`; the **playhead** is a red pencil triangle on a dashed vertical line at the current `(step, loss)` with a torn tag reading `step {{step}} · loss {{loss}}`; at the curve's right end a little pennant flag reads `final loss {{final_loss}}`.
  - **Row 3 — transport bar:** three doodled buttons — `Play run` (triangle icon; becomes `Pause run` while playing and `Replay run` at the end), `Restart` (⏮ icon + label), `Jump to end` (⏭ icon + label); a full-width native range scrubber labelled `step` (index over `loss_steps`, with pencil tick marks at every `checkpoint.step`, `aria-valuetext="step {{step}}, loss {{loss}}"`); and the shared Toggle `Show batches` (`off` / `on`). At 608px all sit on one line with the scrubber stretching; at 350/280 the buttons wrap to one row of three and the scrubber + toggle drop to the next row.
  - **Row 4 — batch strips (only when `Show batches` is on):** two aligned rows of 24 hand-ruled square cells (monospaced glyphs, space shown as `␣`, newline as `↵`, other non-printables as `·`): row `x · inputs (24 of 64 bytes shown)` on top, row `y · targets = x shifted by one` directly beneath, offset so each y cell sits under its x cell. One pair is always spotlighted in highlighter yellow (initial cell 0): `t` in x paired with `h` in y; a pencil note to the right reads `x[0] "t" → y[0] "h"`. Pencil ellipsis `… 64 bytes per window in the run` closes row x. The 24-cell window slides along the corpus bytes as the playhead advances (`pos` formula under Interaction).
  - **Row 5 — sample printout strip:** a torn-edged printout strip (monospaced 14px, 1.55 line-height, min-height 84px so height never jumps, up to 3 visible lines, inner scroll past that), taped at two corners, slightly rotated `-0.4°`. Its top line: hand-lettered `sample · prompt:` followed by `"{{prompt}}"` in monospace (left), and the active checkpoint stamp `step {{checkpoint.step}} · loss {{checkpoint.loss}}` (right). Body: `checkpoint.sample` verbatim; before the first checkpoint: blank strip with pencil text in body font `(first sample arrives at step {{first_checkpoint.step}})`. When the playhead crosses a checkpoint, the strip swaps to that checkpoint's sample and a small mint stamp `new sample` lands on its corner for 900ms (motion allowed only).
  - **Row 6 — code slip:** a full-width taped-paper code slip titled `train.py · the loop` containing the tested 5.3 snippet below (60 lines), set in monospace 12.5px/1.5. The slip has a 300px viewport that scrolls vertically (focusable, `tabindex="0"`, `role="region"`, `aria-label="training loop code"`) with a pencil hint `scroll for the rest of the loop`. Five numbered margin tabs stick out of the slip's left edge as buttons: `1 batch`, `2 forward`, `3 blame`, `4 step`, `5 sample`; the active tab applies a yellow highlighter swipe to its lines (line ranges below) and scrolls them into view, and simultaneously draws a hand-drawn ring around the matching prop in the scene above: `batch` → the x/y batch strips (and turns `Show batches` on), `forward` → the loss chart, `blame` → a pencil note `blame rides backward ←` beside the chart's playhead tag, `step` → the playhead tag with a sticky note `same AdamW step as 5.2`, `sample` → the sample printout strip. Line ranges (1-based, from the printed snippet): `batch` 13–17 and 44 (window plus its call); `forward` 19–21 and 45; `blame` 23–35 and 46; `step` 37–41 and 47–53; `sample` 57–60.
  - **350px:** Header chips wrap into two rows; recorder shrinks to a 56px doodle at the left of a 290×150 chart; transport buttons row then scrubber + toggle row; batch strip shows 8 cells at a time with small `‹ ›` step buttons (and the focused pair note above); sample strip 13px mono, min-height 92px, 4 lines; code slip viewport 240px at 11.5px mono with horizontal scroll for the longest lines (no wrapping), margin tabs become a wrapped row of five chips above the slip.
  - **280px:** Recorder reduced to a 44px reel glyph in the chart's top-left corner; chart 280×128; transport buttons icon-over-label (three across, 44px tall); batch strip 6 cells with `‹ ›`; sample strip 12px mono; code slip 210px viewport, 10.5px mono, horizontal scroll with a right-edge fade; tabs as five small chips.
  - **Motion:** Play reel spokes rotate proportionally to `playIdx`; playhead slides with the data tick; checkpoint crossing cross-fades the sample text in 160ms and stamps `new sample`; on first view the loss polyline draws itself in 600ms with stroke-dasharray and checkpoint dots pop in after (60ms stagger); active code tab swipes the highlight in 240ms.
  - **Reduced-motion static pose:** Reels frozen in a drawn pose, chart fully drawn with checkpoint dots visible, playhead at step 0, sample strip already showing its step-0/first-checkpoint state, code slip at scroll top with no active tab. Play still advances `playIdx` at the same cadence but every visual change snaps: no reel spin, no crossfade, no stamp animation, no swipe draw-on. `Show batches` appears fully formed.

- **Interaction:**
  - **Data shape consumed (`src/gpt2/lab/tinyRun.json`):** `{ config, corpus, prompt, loss_steps: [[step, loss], ...], checkpoints: [{ step, loss, sample }], final_loss }`. Wiring table in Numbers. `N = loss_steps.length`; `playIdx ∈ [0, N−1]` indexes into `loss_steps`; `step = loss_steps[playIdx][0]`, `loss = loss_steps[playIdx][1]`; `totalSteps = loss_steps[N−1][0]`.
  - **State:** `playIdx` (initial `0`), `playing` (initial `false`), `showBatches` (initial `false`), `activeTab` (`"batch" | "forward" | "blame" | "step" | "sample" | null`, initial `null`), `batchFocus` (cell index within visible window, initial `0`), `bugFixed` (initial `false`).
  - **Playback:** `Play` starts an interval advancing `playIdx` by 1 every `1000 / rate` ms, where `rate = Math.max(2, Math.round(N / 12))` points per second (full run ≈ 12s regardless of JSON length). At `playIdx = N−1` playback stops, `playing = false`, and the button label becomes `Replay run`; pressing it resets `playIdx = 0` and plays. `Pause` stops where it is. `Restart` sets `playIdx = 0`, `playing = false`. `Jump to end` sets `playIdx = N−1`, `playing = false`. Scrubber input sets `playIdx` directly and pauses playback.
  - **Active checkpoint & sample:** `checkpoint = checkpoints.filter(c => c.step <= step).at(-1)`. If present, the sample strip body shows `checkpoint.sample` with control characters escaped (`\n` line breaks kept, `\t` → two spaces, other C0 → `·`), the stamp reads `step {checkpoint.step} · loss {checkpoint.loss}`, and when `checkpoint.step` changes during playback/motion-allowed, the `new sample` stamp lands 900ms. If `step < checkpoints[0].step`, body shows `(first sample arrives at step {checkpoints[0].step})` and the stamp reads `step {step} · loss {loss}`.
  - **`Show batches`:** toggling on reveals Row 4 with deterministic corpus bytes: `bytes = new TextEncoder().encode(tinyRun.corpus)` (if `bytes.length < 30`, repeat the byte array to at least 60 bytes); `win = 24`; `maxPos = Math.max(0, bytes.length - win - 1)`; `pos = Math.min(maxPos, Math.floor((playIdx / Math.max(1, N − 1)) * maxPos))`; `x = bytes.slice(pos, pos + win)`, `y = bytes.slice(pos + 1, pos + 1 + win)`. So every x cell predicts the very next corpus byte and the window slides across the corpus as the tape plays.
  - **Batch pair focus:** the x cells form a roving-tabindex group (`role="listbox"`-like grid is overkill; use buttons in a row with `tabindex=0` on the focused cell and `-1` on others). Hover or focus on x cell `i` highlights x cell `i` and y cell `i` and rewrites the note `x[i] "{glyph}" → y[i] "{glyph}"`. At ≤350px the visible window is 8 cells (6 at ≤280px) and two small `‹` / `›` buttons shift the visible slice while focus moves within it. Pointer hover also sets the highlight.
  - **Code margin tabs:** native buttons with `aria-pressed`; activating a tab sets `activeTab`, scrolls the code viewport to the first highlighted line, applies the highlighter swipe, and lights the matching scene prop ring (non-animated outline under reduced motion). Activating `batch` also sets `showBatches = true`. Activating the same tab again clears it (`activeTab = null`).
  - **Playhead/readout details:** playhead tag `step {step} · loss {loss.toFixed(3)}`; chart x-scale `0…totalSteps`; y-scale `0…yMax` where `yMax = Math.ceil(10 × max(loss_steps losses, checkpoint losses, final_loss)) / 10`; x-ticks `0`, `Math.round(totalSteps / 2)`, `totalSteps`; checkpoint dots at `(c.step, c.loss)` clamped onto the chart; end flag at the last chart point.
  - **Keyboard/tap fallbacks:** all transport buttons are native buttons (focus ring sketched, ≥44px targets); the scrubber is a native range input; Space/Enter on the focused play button toggles play/pause; `Show batches` is a real `role="switch"`; batch x cells are keyboard-reachable with Left/Right/Home/End moving the pair spotlight; code tabs are buttons; a visually hidden polite live region announces only checkpoint changes during playback (`Step {checkpoint.step}: {checkpoint.sample}`), not every tick.

- **Copy:**
  - **Title (h1):** Press play.
  - **Intro:** The real Tiny GPT-2 lab run. Scrub the tape and watch noise turn into text.
  - **Paragraph 1:** Everything in this lesson lives in one loop: grab a batch of `(x, y)` byte pairs, run the forward pass, measure surprise, pass blame backward, and let AdamW nudge all 120,576 weights.
  - **Paragraph 2:** This is a real run of our two-layer, 64-wide Tiny GPT-2 on raw bytes. Early samples are noise; later ones spell words, then lines.
  - **Paragraph 3:** Flip `Show batches` to see the trick underneath: `y` is `x` shifted one byte, so every byte predicts the one that comes next.
  - **Bridge (end caption):** That is a trained model. Next: how to pick its next token.
  - **Labels & arrow notes (with the exact JSON fields that fill them):**
    - Header: `Tiny GPT-2 · lab run`; stamps `vocab {{config.vocab_size}}`, `context {{config.block_size}}`, `n_embd {{config.n_embd}}`, `heads {{config.n_head}} (head_dim {{config.n_embd / config.n_head}})`, `layers {{config.n_layer}}`, `params 120,576`; corpus slip `training text · "{{corpus.preview}}" · {{corpus.bytes}}`
    - Chart: `loss`, `step`, y-top tick `{{loss_steps.max}}`, x-ticks `0`, `{{midStep}}`, `{{totalSteps}}`; playhead tag `step {{step}} · loss {{loss}}`; end pennant `final loss {{final_loss}}`
    - Transport: `Play run` / `Pause run` / `Replay run`, `Restart`, `Jump to end`; scrubber label `step`; toggle `Show batches` (`off` / `on`)
    - Batch strips: `x · inputs (24 of 64 bytes shown)`, `y · targets = x shifted by one`, pair note `x[{{i}}] "{{x_i}}" → y[{{i}}] "{{y_i}}"`, ellipsis note `… 64 bytes per window in the run`
    - Sample strip: `sample · prompt: "{{prompt}}"`, checkpoint stamp `step {{checkpoint.step}} · loss {{checkpoint.loss}}`, pre-checkpoint note `(first sample arrives at step {{first_checkpoint.step}})`
    - Code slip: `train.py · the loop`; tabs `1 batch`, `2 forward`, `3 blame`, `4 step`, `5 sample`; fold hint `scroll for the rest of the loop`; sticky note `same AdamW step as 5.2`; margin note `blame rides backward ←`
    - Check prompt & buttons: `This batch slipped: y should hold the next byte for each x. Tap the byte in y that is wrong.`; text button `Show the fix`; after reveal: stamp `fixed`, pairing line `Pairs: t → h · h → e · e → ␣ · ␣ → c · c → a · a → t · t → ␣ · ␣ → s`
  - **Feedback strings & nudges:**
    - Tap an x cell (gentle nudge): `x is right — those are the inputs. Look one row down: y[0] should be the byte after x[0], not x[0] itself.`
    - Tap any y cell (or `Show the fix`): y row shifts to `h e ␣ c a t ␣ s`; arrows draw `x[i] → y[i]`; mint tick + note `y = data[pos + 1 : pos + 1 + T]. Every input byte predicts the byte that comes next.`; stamp `fixed`.

- **Check yourself:** Format: **spot-the-bug on the batch strip itself** (inline, no quiz card). When `Show batches` is on, the batch strip has a pencil note above it: `This batch slipped: y should hold the next byte for each x. Tap the byte in y that is wrong.` The strip is shown in its buggy state with 8 cells per row: x row `t h e ␣ c a t ␣` and y row `t h e ␣ c a t ␣` (y was copied from x instead of shifted). Each y cell is a `<button>` (`aria-label="y[0]: t. Tap if this byte is wrong."`), each x cell is also tappable only to receive the gentle nudge (not counted as an attempt). A small underlined text button `Show the fix` sits at the strip's right for a one-tap reveal.
  - Prompt: `This batch slipped: y should hold the next byte for each x. Tap the byte in y that is wrong.`
  - Answer: any y cell (the first is the clearest: y[0] should be `h`, not `t`). x row is correct and should not be changed.
  - On tapping an x cell: pencil nudge `x is right — those are the inputs. Look one row down: y[0] should be the byte after x[0], not x[0] itself.` No penalty; the strip stays active.
  - On tapping a y cell or `Show the fix`: reveal — the y row slides/aligned in place to `h e ␣ c a t ␣ s`, arrows draw from each x cell down-right to its y neighbour, a mint stamp `fixed` lands on the y row, and the note reads `y = data[pos + 1 : pos + 1 + T]. Every input byte predicts the byte that comes next.` Pairing line beneath: `Pairs: t → h · h → e · e → ␣ · ␣ → c · c → a · a → t · t → ␣ · ␣ → s`. Under reduced motion the rows swap instantly with all arrows visible; no `fixed` stamp animation.
  - Why the 8 cells: the strip displays a focused excerpt of the 24-cell window (the first 8 bytes of the toy corpus `the cat sat on the mat. `) — exact same shift rule as the live 24-cell strip (`y = data[pos+1 : pos+T+1]`).

- **Python snippet:** `src/gpt2/lab/train.py` — tested with `python3` (NumPy 2.5.4), runs in about 0.5s. This is the 60-line capstone snippet, intentionally longer than the other snippets; it runs the exact same loop on a two-table stand-in (`wte`, `wpe` + tied head) so it finishes instantly — the real lab swaps in Lesson 4's full `GPT.forward` and its hand-written backward, keeping every line of `get_batch`, the loop body, and AdamW identical. Shapes: `x (B, T) = (8, 24)`, `y (8, 24)`, `logits (B, T, V) = (8, 24, 256)`, `loss` scalar, `dlogits (B, T, V)`, `dh (B, T, C) = (8, 24, 16)`, `dwte (V, C) = (256, 16)`, `dwpe (T, C) = (24, 16)`, `wte (256, 16)`, `wpe (24, 16)`.
```python
# train.py — get batches, forward, loss, blame backward, AdamW step
import math
import numpy as np

text = b"the cat sat on the mat. " * 12           # 288 bytes; a 24-byte phrase repeated
data = np.frombuffer(text, dtype=np.uint8)          # raw bytes, vocab 256
V, C, T, B = 256, 16, 24, 8
rng = np.random.default_rng(0)
params = {"wte": rng.normal(0, 0.08, (V, C)), "wpe": rng.normal(0, 0.08, (T, C))}
m = {k: np.zeros_like(p) for k, p in params.items()}    # AdamW momentum
v = {k: np.zeros_like(p) for k, p in params.items()}    # AdamW variance

def get_batch(rng):                                  # aligned 24-byte windows
    starts = rng.integers(0, len(data) // T - 1, B) * T
    x = np.stack([data[s:s + T] for s in starts])          # (B, T) inputs
    y = np.stack([data[s + 1:s + T + 1] for s in starts])  # (B, T) next bytes
    return x, y

def forward(x):                                      # (B, T) -> (B, T, V)
    h = params["wte"][x] + params["wpe"][:x.shape[1]]  # (B, T, C)
    return h @ params["wte"].T                         # tied head

def backward(x, y, logits):
    z = logits - logits.max(-1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(-1, keepdims=True)   # (B, T, V)
    loss = -np.log(probs[np.arange(B)[:, None], np.arange(T), y]).mean()
    dlogits = probs
    dlogits[np.arange(B)[:, None], np.arange(T), y] -= 1.0
    d = dlogits / (B * T)                            # (B, T, V)
    h = params["wte"][x] + params["wpe"][:T]
    dh = d @ params["wte"]                           # (B, T, C)
    dwte = d.reshape(-1, V).T @ h.reshape(-1, C)     # (V, C) through the head
    np.add.at(dwte, x.ravel(), dh.reshape(-1, C))    # (V, C) through the lookups
    dwpe = dh.sum(axis=0)                            # (T, C)
    return loss, {"wte": dwte, "wpe": dwpe}

def lr_at(step, peak=0.1, warmup=8, total=200):
    if step < warmup:
        return peak * (step + 1) / warmup
    x = (step - warmup) / (total - 1 - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

for step in range(200):                              # ---- the training loop ----
    x, y = get_batch(rng)                            # 1. batch of (x, y) pairs
    logits = forward(x)                              # 2. forward pass
    loss, grads = backward(x, y, logits)             # 3. surprise + blame backward
    lr = lr_at(step)                                 # 4. read the LR clock
    for k, p in params.items():                      # 5. AdamW nudge every weight
        g = grads[k]
        m[k] = 0.9 * m[k] + 0.1 * g
        v[k] = 0.999 * v[k] + 0.001 * g * g
        mh = m[k] / (1 - 0.9 ** (step + 1)); vh = v[k] / (1 - 0.999 ** (step + 1))
        p -= lr * mh / (np.sqrt(vh) + 1e-8) + lr * 0.01 * p
    if step % 50 == 0 or step == 199:
        print(f"step {step:3d}  loss {loss:.4f}  lr {lr:.4f}")

out = list(b"the cat ")                              # sample: one byte at a time
for _ in range(T - len(out)):
    out.append(int(np.argmax(forward(np.array([out]))[0, -1])))
print(bytes(out).decode("ascii", "replace"))
```
  - **Expected output (actual run, deterministic with `default_rng(0)`):**
    ```
    step   0  loss 5.5350  lr 0.0125
    step  50  loss 0.0002  lr 0.0897
    step 100  loss 0.0002  lr 0.0576
    step 150  loss 0.0002  lr 0.0238
    step 199  loss 0.0002  lr 0.0100
    the cat sat on the mat. 
    ```
    (The last printed line ends with a trailing space — the 24-byte phrase includes the space after `mat.`.)
  - **Verified shapes (from the same run):** `x (8, 24)`, `y (8, 24)` with `y[i][:-1] == x[i][1:]` and `y[i][-1]` the next byte after the window; `x[0] = b"the cat sat on the mat. "`, `y[0] = b"he cat sat on the mat. t"`; `logits (8, 24, 256)`; `params["wte"] (256, 16)`, `params["wpe"] (24, 16)`; sampled `out` is 24 bytes.
  - **Point at:** `get_batch` lines 15–16 (the `+1` in `data[s + 1 : s + T + 1]` — the whole "predict the next byte" trick), `dlogits[...] -= 1.0` inside `backward` (5.1's one-line return slip, now batched over B×T positions), `np.add.at(dwte, x.ravel(), ...)` (the scatter-add gradient from Lesson 2.0), and `p -= lr * mh / (np.sqrt(vh) + 1e-8) + lr * 0.01 * p` (5.2's AdamW step in one line per tensor).

- **Numbers:** Every value below was verified with NumPy (and the snippets below were run with `python3`).
  - **Snippet constants and outputs:** corpus `b"the cat sat on the mat. " * 12` = 288 bytes; `V = 256`, `C = 16`, `T = 24`, `B = 8`; 200 steps; `lr_at(step, peak=0.1, warmup=8, total=200)`; `wd = 0.01`; loss at printed steps `5.5350 → 0.0002 → 0.0002 → 0.0002 → 0.0002`; lr at those steps `0.0125, 0.0897, 0.0576, 0.0238, 0.0100`; sample `"the cat sat on the mat. "`. (`lr_at` at step 50 = `0.1 × (0.1 + 0.9 × 0.5 × (1 + cos(π × 42/191))) = 0.0897`.)
  - **Check-yourself bytes:** from `data = b"the cat sat on the mat. "`: `data[0:8] = b"the cat "` → cells `t h e ␣ c a t ␣`; correct target `data[1:9] = b"he cat s"` → cells `h e ␣ c a t ␣ s`; buggy copy shown initially = x. Pairs: `t→h, h→e, e→␣, ␣→c, c→a, a→t, t→␣, ␣→s`.
  - **Model spec stamps:** Tiny GPT-2: vocab 256, block_size 64, n_embd 64, n_head 4 (head_dim 16), n_layer 2, MLP hidden 256, dropout 0.0 in lab run, parameters **120,576**.
  - **Real-run JSON wiring — every placeholder and its source:**

    | placeholder | `tinyRun.json` field | formatting / fallback |
    | --- | --- | --- |
    | `{{config.vocab_size}}` | `config.vocab_size` | integer; fallback `256` |
    | `{{config.block_size}}` | `config.block_size` | integer; fallback `64` |
    | `{{config.n_embd}}` | `config.n_embd` | integer; fallback `64` |
    | `{{config.n_head}}` | `config.n_head` | integer; fallback `4` |
    | `{{config.n_layer}}` | `config.n_layer` | integer; fallback `2` |
    | `head_dim` in header stamp | `(config.n_embd ?? 64) / (config.n_head ?? 4)` | integer `16` |
    | `{{corpus.preview}}` | `corpus` | `corpus.slice(0, 56) + (corpus.length > 56 ? "…" : "")` |
    | `{{corpus.bytes}}` | `corpus` | `new TextEncoder().encode(corpus).length + " bytes"` |
    | `{{prompt}}` | `prompt` | verbatim inside quotes |
    | chart polyline points | `loss_steps` | every `[step, loss]` pair plotted; `N = loss_steps.length`; `totalSteps = loss_steps[N−1][0]`; `midStep = Math.round(totalSteps / 2)` |
    | `{{loss_steps.max}}` | `loss_steps` | `Math.ceil(10 × max(all losses incl. checkpoints and final_loss)) / 10`, shown with 1 decimal |
    | scrubber ticks & chart dots | `checkpoints[].step` | one pencil tick per checkpoint; hollow circle at `(checkpoint.step, checkpoint.loss)` |
    | sample strip body | `checkpoints[].sample` | latest checkpoint with `step <= current step`; render verbatim with control-char escaping |
    | `{{checkpoint.step}}` / `{{checkpoint.loss}}` | active `checkpoints[]` entry | integer step; `loss.toFixed(3)` |
    | `{{first_checkpoint.step}}` | `checkpoints[0].step` | integer; shown only when current step < first checkpoint step |
    | `{{final_loss}}` | `final_loss` | `final_loss.toFixed(3)` on the end pennant |
    | `{{step}}` / `{{loss}}` | `loss_steps[playIdx]` | `step` integer; `loss.toFixed(3)` in tags, `loss.toFixed(3)` in `aria-valuetext` |
    | batch strip bytes | `corpus` | UTF-8 bytes; if `< 30` bytes, repeat to ≥ 60 bytes; `win = 24`; `pos = Math.min(bytes.length − 25, Math.floor((playIdx / Math.max(1, N−1)) × (bytes.length − 25)))` |

  - No real-run numbers or samples are written into this blueprint: the lead wires `tinyRun.json` into the slots above. The example strip in Check yourself uses the snippet's own toy corpus bytes, not the real run.

- **Hand-drawn details:** (1) The red tape recorder with two spoked reels (spokes rotate with progress) and the paper chart curling out of its slot, making the loss curve feel physically printed. (2) Timestamped sample strips torn at both ends, taped at two corners, rotated `-0.4°`, with a hand-stamped `step / loss` tag and a mint `new sample` stamp landing at each checkpoint. (3) Yellow highlighter swipes across the active code lines plus numbered sticker tabs `1`–`5` on the code slip's left edge; a small yellow sticky on the `step` tab reading `same AdamW step as 5.2`. (4) A hand-drawn pennant flag at the curve's end reading `final loss {{final_loss}}`, planted only after the playhead passes the last checkpoint; a little mint `trained` stamp with a hand-drawn check mark appears beside it at the final step (text + check mark, not colour alone).

- **Avoid:** Do not hardcode any real-run numbers, losses, step counts, or sample text — every real-run slot must come from `tinyRun.json` fields per the wiring table. Do not imply the snippet's two-table stand-in is the full Transformer (label the slip `train.py · the loop`; the loop is the point and the real lab swaps in the full model's forward/backward). Do not invent real-run hyperparameters not present in `config`. Do not let the sample strip change height as samples change (fix min-height and scroll the overflow). Do not autoscroll the page or play audio. Do not announce every playback tick to screen readers — only checkpoint changes. Do not let a missing/late `tinyRun.json` break the page: render the scene shell with `—` placeholders until data arrives (state `dataReady`), then hydrate once.

- **Implementation hints:** Static-import or fetch `src/gpt2/lab/tinyRun.json`; define `type TinyRun = { config: { vocab_size?: number; block_size?: number; n_embd?: number; n_head?: number; n_layer?: number; [k: string]: unknown }; corpus: string; prompt: string; loss_steps: [number, number][]; checkpoints: { step: number; loss: number; sample: string }[]; final_loss: number }` and a `format` helper layer for all placeholders so the copy stays out of components. Pure chart scale helpers in `src/gpt2/lab/chart.ts` (`xScale(step)`, `yScale(loss)`, `nearestCheckpoint(step)`), unit-tested with a fixture JSON of the same shape (never commit fake data into `tinyRun.json`; fixtures live in tests). Playback via `useEffect` + `setInterval` with cleanup on pause/unmount; cap `rate` at ≥2 points/sec. Code slip: render the snippet as an array of lines with `data-line={i+1}`; tab → line ranges map constant `TAB_LINES = { batch: [13,17,44], forward: [19,21,45], blame: [23,35,46], step: [37,41,47,53], sample: [57,60] }` — double-check these against the printed snippet (lines 13–17 are `get_batch`, line 44 its call; etc.). Sample escaping helper `renderSample(s)` handles `\n`, `\t`, C0 controls. Batch strip: map printable ASCII 33–126 directly, 32 → `␣`, `\n` → `↵`, else `·`. Reuse shared `Toggle`, `Swoosh`, `Sketch`/rough primitives; transport buttons are custom doodled buttons with icon + text. Responsive notes as in Main visual; at ≤350px the batch strip shows 8 cells (6 at ≤280px) with `‹ ›` paging buttons and `aria-live="polite"` for the focus note; code slip `overflow: auto; tabindex=0`. Reduced motion: gate reel rotation, crossfade, swipe draw, and stamp animation behind `@media (prefers-reduced-motion: no-preference)`; keep playback ticks working.
