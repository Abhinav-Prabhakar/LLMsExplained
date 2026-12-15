# Book 04 — Training & Gradients  (id: "training")

**Promise:** A model learns by guessing, measuring the miss, and rolling a yellow bead downhill — and you can watch every nudge.

**Story:** Book 04 follows one untrained model from its first confident, wrong guess (`the cat sat on the moon`, 67%) to a dial that gives `mat` 92% after six small nudges. 4.0–4.1 show why a bad guess needs a single number — loss — to measure it, and 4.2–4.3 give that number a slope and pass the blame backward along a tiny chain. 4.4 borrows a tidy valley with a floor to choose a step size that does not fly out; 4.5–4.6 steady that walk with batches of cards, ballast, a per-dial governor and a clock. 4.7 returns to the cat, `mat`, `moon` dial, runs the three-move loop by hand, and leaves the learner holding a training-loop card. Every beat is one more physical part added to the same margin landscape, so by the end the whole loop reads as one picture.

**Visual world:** **Rolling Down the Margin.** The shared Field Notes paper world stays fixed: paper `#FBF7EE`, desk `#ECE3D0`, ink `#23201C`, pencil `#6E675E`, with **book-cloth ochre `#B4842C`** as the lead accent — loss hills and valleys are ochre pencil-and-wash slopes (hatched heavier where steep), and the current setting is always **one yellow bead** (`#F6D64A`, ink outline, small white highlight arc, pencil shadow). Pen-blue `#2F5D8C` draws measurement triangles, chords and average arrows; marker-red `#C8462F` carries blame, overshoot and "wrong"; mint `#BFE3C6` marks a settled result or a confirmed check. Fixed props: the yellow bead, the ochre hill/valley, the torn prompt strip `the cat sat on the ___`, a small shelf of ochre/ink book spines on the right margin (weights; one leaning spine is labelled `w`), pencil margin notes and torn slips. No boxed panels anywhere; slips, tape, flaps, thread, stamps and flaps sit directly on the page.
**Fixed toy A (4.0–4.3, 4.7):** two candidate next words after `the cat sat on the`: `mat` (right) and `moon` (wrong), with one dial `w` = log-odds for `mat`. Then `p(mat) = 1 / (1 + e^(−w))`, `loss = −ln p(mat) = ln(1 + e^(−w))`, and `slope = p − 1`. Starts at `w = −ln 2 ≈ −0.69` (`moon` 67%, loss 1.10); six loops at `lr = 2.0` end at `w = 2.46` (`mat` 92%, loss 0.08). Stations on this hill: **A** `w = −0.8`, **B** `w = 0`, **C** `w = 2`.
**Fixed toy B (4.4–4.6):** a tidy, clearly labelled stand-in valley `L = ½(w − 4)²` with floor at `w = 4` and slope `w − 4` (one visible pencil note on each page: `toy valley`, or `toy race: hand-tuned settings`). All numbers in this blueprint were computed and cross-checked with Python.

**Real result by the end:** The learner can read a loss hill and its slope, explain in plain words how blame passes backward and why local nudges multiply, predict what too-small and too-large learning rates do, say why batches, momentum, per-dial scaling and a learning-rate schedule each help, and trace the six-step training loop by hand — keeping a filled-in training-loop card.

---

## 4.0 — Untrained · "An untrained model guesses wildly."

- **Intro (one line, shown under the title):** Before any training, the dials sit wherever chance put them — and the guesses show it.

- **Why this, now:** The hook is the thing every beginner notices first: a new model says something absurd with total confidence. Framing training as letting a bead roll down a hill gives the book's recurring gesture — guess, measure the miss, nudge the dial — one body and one toy (`mat` vs `moon`) that 4.1–4.3 and 4.7 reuse. The learner's first act is to move the bead and watch the guess change, so "weights" and "loss" arrive as places on one landscape, not as vocabulary.

- **Main visual:** The **guess hill** — open paper, no panel. Left 62% is a broad ochre hill drawn as one smooth curve `loss = ln(1 + e^(−w))` over `w ∈ [−2, 4.5]`: steep and dark-hatched at upper left, flattening lighter toward lower right. Axes in pencil: vertical `loss` with an arrowhead, horizontal `dial w →` with ticks at `−2, −1, 0, 1, 2, 3, 4`. The yellow bead (24px, ink outline, white highlight arc, small pencil shadow, little paper flag on top) sits on the curve. Two pencil landmark flags stand on the hill: `start · untrained` at `w = −0.69` and a mint-topped `trained` flag at `w = 2.46`.
  - **Guess strip (top, full width):** a torn paper strip lettered in the hand face: `the cat sat on the ___`. As the bead moves, the blank prints `moon` (marker-red, wavy red underline) when `w < 0`, `mat` (ink, mint underline) when `w > 0`, and stays `___` with a pencil `coin flip` when the split is 50–50. Flanking the strip are two paper tabs: `mat 33%` (ochre edge) and `moon 67%` (pencil edge); the leading tab is larger, inked with a bold outline and tilted 2° forward, and each tab holds a small bar whose width is its percent. A tiny tag `ahead` sits on the leading tab (never colour alone).
  - **Shelf (right 38%):** a small wooden shelf with five book spines (ochre, ink, paper, pale ochre, pale ink), the front spine leaning out and lettered `w` on its spine with a brass knob; the other four carry pencil `…`. A dashed marker-red thread runs from the bead's flag across the page to the spine's knob, and the spine's lean follows `w` (−6° at `w = −2` to +6° at `w = 4.5`). Under the shelf, a pencil caption; under the hill, a small pencil label naming the two-word toy. A pen-blue curved arrow hugging the slope is labelled `roll = train`.
  - **Initial state:** bead at `w = −0.69`; tabs `moon 67%` / `mat 33%`; sentence `the cat sat on the moon.`; small loss tag on the axis under the bead reads `loss 1.10`.
  - **608px:** layout exactly as above — hill 330×190 in a 608px stage, shelf 200px wide to its right, guess strip spanning the top; the tabs sit at the strip's two ends.
  - **350px:** hill on top, full width, 170px tall with ticks `−2, 0, 2, 4`; guess strip sits above the hill with tabs as two full-width rows under the strip; shelf collapses to one horizontal row of five small spines (`… w …`) directly below the hill; caption under the spines; preset chips below.
  - **280px:** hill 140px tall, ticks `−2, 0, 2, 4`; shelf is three spines (`… w …`) 44px tall; tabs become two stacked 44px rows (word + percent + hatched bar); `coin flip` note sits above the sentence strip; no horizontal scroll.
  - **Motion (no-preference):** dragging follows the pointer directly; pressing a preset chip hops the bead along a 260ms ease-out arc with a small pencil motion arc; tab widths cross-fade 180ms; the sentence's blank word swaps with a 200ms pencil wipe; the `w` spine leans continuously; the red thread redraws with the bead. **Reduced-motion static pose:** bead at `w = −0.69`, everything drawn at once, presets and dragging jump instantly with no hop arc or wipe; every value is printed as text, so nothing is lost.

- **Interaction:**
  - **Initial state:** bead at `w = −0.69`; `role="slider"` on the bead with `aria-valuemin="-2"`, `aria-valuemax="4.5"`, `aria-valuenow="-0.69"`, `aria-valuetext="dial w −0.69: moon 67%, mat 33%, loss 1.10"`; presets unpressed; single polite live region reads `"Untrained: moon 67%, mat 33%. Loss 1.10."`
  - **Controls:**
    1. **Bead drag** — pointer drag horizontally along the hill (pointer capture), or tap/click anywhere on the hill curve to send the bead to the nearest point (`w` snaps to 0.01). Touch gets a 44px invisible pad around the bead.
    2. **Keyboard on the bead** — `←`/`→` move `w` by 0.05; `Shift` + arrow by 0.25; `PageUp`/`PageDown` by 0.5; `Home` → −2; `End` → 4.5. `aria-valuenow` and `aria-valuetext` update each step.
    3. **Two preset chips** drawn as torn tags under the shelf (native buttons): `untrained` (goes to −0.6931) and `trained` (goes to 2.4608); the active one looks pressed (ink outline + small pencil tick).
  - **State transitions:** on every change compute `p = 1/(1 + e^(−w))`, `loss = ln(1 + e^(−w))`; tabs show whole percents rounded by largest-remainder so they always sum to 100 (`mat 33% / moon 67%`, `50% / 50%`, `88% / 12%`, `92% / 8%`); the leading tab (the arrow + `ahead` tag) switches at `p = 0.5`; the sentence blank is `moon` for `p < 0.495`, `mat` for `p > 0.505`, `___ + coin flip` in between; the loss tag under the bead updates (`loss 1.10`, `0.69`, `0.31`, `0.13`, `0.08`); the `w` spine leans and a tiny pencil `w = −0.69` is written by the knob.
  - **Feedback / nudges:** live region (debounced 150ms during drag): `"w −0.69: moon 67%, mat 33%. Loss 1.10."` Crossing `w = 0`: `"Even split: 50–50, loss 0.69."` Reaching the `trained` chip: `"Trained spot: mat 92%, moon 8%, loss 0.08."` No wrong states anywhere.
  - **Keyboard / tap:** the bead is the only focus stop needed for scrubbing (tabindex 0, shared 2.5px dashed pen-blue `:focus-visible` ring drawn around the bead); presets are native buttons in DOM order after the bead; the dare has one extra native button (see Check). Tapping the hill works for every touch user; no hover-only content.

- **Copy:**
  - *Hand line above the guess strip (hand face):* `Park the bead anywhere.`
  - *Body paragraph 1 (under the hill):* Each spot on the hill is one dial setting and one guess. High on the hill, the model is confident and wrong: `the cat sat on the moon`.
  - *Body paragraph 2:* Training is not cleverer than this. It rolls the bead downhill — guess, measure the miss, nudge the dial — until the guess sharpens into `mat`.
  - *Labels / arrow notes (hand face unless noted):* `loss` · `dial w →` · `start · untrained` · `trained` · `ahead` · `loss 1.10` (live tag under bead) · `w = −0.69` (live) · `the cat sat on the ___` (strip; live blank) · `mat 33%` / `moon 67%` (live tabs) · `roll = train` (along the blue arrow) · `every spine is a weight; a real model has billions` (pencil caption under shelf) · `one dial, two candidate words: mat vs moon` (pencil note under axis) · preset chip labels `untrained`, `trained`.
  - *Bridge at end of chapter (to 4.1):* Before the bead can roll, the model needs a way to measure how badly it guessed.
  - *Check copy:* see Check yourself (no other check text on the page). Prose count: 74 words (intro 16 + hand 4 + body 54); bridge and check excluded.

- **Check yourself:**
  - **Format:** Target dare on the hill itself — park the bead on the coin-flip spot (no panel, no options).
  - **Placement:** pencil note in the right margin above the shelf at 608px, with a small curved arrow pointing at the hill; directly under the hill (above body copy) at ≤390px.
  - **Exact prompt:** `Dare: park the bead where mat and moon split evenly.` Under it, a small underlined pencil button: `Check this spot`.
  - **Answer:** `w = 0.00`, 50% / 50%, loss 0.69.
  - **Mechanism:** when `|w| ≤ 0.04` (so `p` is within 0.01 of 0.50), the dare self-completes: a hand-drawn mint circle appears on the curve at `(0, 0.69)` with a mint stamp `coin flip`, the done state persists (`foundCoinFlip`), and the live region announces: `"Found it: w = 0.00, a 50–50 split, loss 0.69."` A second pencil line writes under the dare: `Halfway down from the start. At 50–50, loss is 0.69 — one slip of surprise.`
  - **Gentle nudges (on `Check this spot` when outside tolerance):** if `w > 0.04`: `"Too far right: mat is ahead now. Slide left until both tabs match."`; if `w < −0.04`: `"Too far left: moon is still ahead. Slide right until both tabs match."` No red X, no lost state.
  - **Reveal:** the mint ring + label `w = 0 · 50/50 · loss 0.69` stays on the hill; if the bead was moved there by the check button, it hops there in 260ms (instant under reduced motion).
  - **Keyboard / tap notes:** the learner can use the bead's arrow keys, tap the hill, or press `Check this spot`; all three paths reach the answer. `Check this spot` is a native button; the stamp is announced through the polite live region.

- **Numbers:** `mat` is right, `moon` is wrong; `p(mat) = 1/(1 + e^(−w))`; `loss = ln(1 + e^(−w))`. Verified table: `w = −2 → mat 12%, moon 88%, loss 2.13`; `w = −1 → 27% / 73%, loss 1.31`; `w = −0.69 (= −ln 2) → 33% / 67%, loss 1.10`; `w = 0 → 50% / 50%, loss 0.69`; `w = 1 → 73% / 27%, loss 0.31`; `w = 2 → 88% / 12%, loss 0.13`; `w = 2.46 → 92% / 8%, loss 0.08`; `w = 3 → 95% / 5%, loss 0.05`; `w = 4 → 98% / 2%, loss 0.02`. Presets: `untrained = −0.6931`, `trained = 2.4608` (same endpoint as 4.7's six loops at lr 2.0). Bead range `w ∈ [−2, 4.5]`, snap 0.01, key steps 0.05 / 0.25 / 0.5. Spine lean mapping `map(w, −2, 4.5 → −6°, +6°)`.

- **Hand-drawn details:** (1) The ochre hill's hatching is heavy and dark on the steep left shoulder and fades to a light wash on the right, so steepness reads before any axis does. (2) A dashed red thread links the bead's paper flag to the brass knob on the `w` spine — nudging the bead visibly tugs a weight. (3) The blank prints `moon` in marker-red with a wavy underline at the start, then overprints into ink `mat` (with a mint underline) once the bead clears the 50–50 coin-flip gap. (4) The shelf shows four `…` spines beside the leaning `w` spine, with the pencil caption `every spine is a weight; a real model has billions` — one dial on stage, many implied.

- **Avoid:** Do not describe the untrained model as random noise or "empty": it is confidently wrong (67% `moon`). Do not explain the loss formula or slope here beyond the live numbers (4.1 and 4.2 own them). Do not make the bead roll on its own or use a "Guess first" bubble; no QuizCard, no sticky-note choice as in Book 01. Do not use red for the correct word `mat`, and do not let the bead leave the drawn curve.

- **Implementation hints:** `B4Ch0Untrained.tsx`; shared pure helpers in `src/training/toy.ts`: `sigmoid(w)`, `lossFromW(w) = Math.log1p(Math.exp(-w))`, `twoWordOdds(w)` → `{ pMat, pMoon, loss, leader }`, `roundPercents(p)` (largest remainder → `[matPct, moonPct]`). Hill sampled at 80 points over `w ∈ [−2, 4.5]` in an SVG viewBox; map `w → x` with one linear function reused for pointer inversion, flags, bead and loss tag. All rough.js shapes use fixed seeds. Bead is an absolutely positioned HTML element with `role="slider" tabindex="0"` over the SVG; pointer events on the SVG surface set `w` directly. Spine lean and thread endpoint derive from the same `w` state. `useReducedMotion()` gates hop and wipe animations. Keep a single debounced `aria-live="polite"` node. Check state is local (`foundCoinFlip`), announced once when earned.

---

## 4.1 — Loss · "How wrong was that guess?"

- **Intro (one line, shown under the title):** A guess is a split of 100% across the words that could come next.

- **Why this, now:** 4.0 left the bead "high = wrong, low = better". To actually train, the model needs a single number it can try to lower. Cross-entropy is introduced as surprise about the right word, read straight off the next-token odds the model already hands out, so the learner sees why the score is logarithmic before ever seeing the symbol `ln`.

- **Main visual:** The **surprise stack** — a vertical composition, no panel.
  - **Guess ledger (left / bottom-left, 608px):** the torn prompt strip `the cat sat on the ___` sits above a long horizontal torn strip (64px tall) split by a drawn pencil divider into two hatched fields: left `mat` (right word, ochre diagonal hatch, pencil tag `right word`) and right `moon` (wrong word, grey pencil hatch, tag `wrong word`). Each field prints its live share (`mat 50%`, `moon 50%`; percents use up to two decimals so halving reads exactly: `25%`, `12.5%`, `6.25%`). The divider is a vertical pencil (point up, eraser down) with a 44px grip pad. Beneath the strip: a hand-drawn slider rail (a native range input styled as a torn strip with a paper-clip thumb) with pencil ticks at `10% · 25% · 50% · 75% · 90%`; under it two rubber-stamp buttons `Halve chance` and `Double chance`.
  - **Surprise stack (right third):** a tall ruled return-slot column (`190px`, pencil rules every 28px), labelled `loss` on a small bracket at its foot, with a pencil note along its side `one slip = ln 2 ≈ 0.69` and tiny foot note `ln = natural log; the unit is a nat`. Full slips (`0.69` stamped in hand face) stack bottom-up; a partial top slip is filled to its exact fraction with pencil hatching. A floating hand-lettered tag at the stack top shows the running total (`0.69`, `1.39`, `4.61`). At `p = 0.50` exactly **one full slip** stands on the shelf. Under the stack: a readout row `mat 50% · moon 50% · loss 0.69` (loss largest, body font), and a hand-written caption line `the stack is the loss`.
  - **Initial state:** `p = 0.50` (divider centred), one full slip, total tag `0.69`, caption `"One slip: ln 2 ≈ 0.69 — a coin flip's price."`
  - **608px:** ledger + controls left 60%, stack right 40%; slips 28px tall.
  - **350px:** ledger full-width at top; stack sits directly below the readout row, centred, slips 22px tall; stamps in one row under the slider; ticks show `10%`, `50%`, `90%`.
  - **280px:** ledger full-width; stack below readout, slips 16px tall (worst case `6.64` slips ≈ 106px, fits without overflow); stamps side by side at 44px height; slider ticks show `10%`, `50%`, `90%`; no horizontal scroll.
  - **Motion (no-preference):** dragging the divider slides the pencil and grows/shrinks the top slip continuously; `Halve chance` slides a fresh slip up onto the stack (220ms ease-out) while the old partial fills; `Double chance` lifts the top slip away (180ms); total tag flips to its new number at once. **Reduced-motion static pose:** `p = 0.50`, one slip, all labels and ticks printed; button presses change stack height instantly with no slide animation.

- **Interaction:**
  - **Initial state:** `p = 0.50`; native range value `0.50`; both stamp buttons enabled; polite live region `"mat 50%, moon 50%. Loss 0.69 — one slip."`
  - **Controls:**
    1. **Pencil divider drag** — pointer-drag the divider (or click/tap anywhere on the ledger strip) to set `p` from `0.01` to `0.99`; snaps to 0.01 (`p = x / stripWidth`, clamped).
    2. **Native range input** — `<input type="range" min="0.01" max="0.99" step="0.01" aria-label="Chance given to mat">`, visually styled as the torn slider; left/right arrows change by 0.01, Page keys by 0.1, Home/End to 0.01/0.99.
    3. **`Halve chance`** (native button) — `p ← max(0.01, p / 2)` with full float precision (display rounds percent to at most two decimals).
    4. **`Double chance`** — `p ← min(0.99, p * 2)`.
  - **State transitions:** `loss = −ln p`; `slips = loss / ln 2`; stack = `floor(slips)` full slips + one partial of height `(slips − floor(slips)) × slipHeight`; total tag shows loss to 2 decimals; shares show `fmtPct(p)` and `fmtPct(1 − p)`; divider position = `p × 100%`.
  - **Feedback / nudges:** caption under the stack switches with `p`: `p ≥ 0.90` → `"Barely a corner of a slip. A 95% guess costs about 0.05."`; `p = 0.50` → `"One slip: ln 2 ≈ 0.69 — a coin flip's price."`; `p ≤ 0.01` → `"Nearly seven slips (6.64). A 1-in-100 miss stings."`; otherwise after a halve: `"Halved: loss rose by 0.69."` After a double: `"Doubled: loss fell by 0.69."` (exact: `−ln(p/2) = −ln p + ln 2`). At the caps: `Halve` at 0.01 announces `"1% is the edge of this toy."`; `Double` at 0.99 announces `"99% is as sure as this toy goes."` and the button shows a pressed/disabled look while at the cap.
  - **Keyboard / tap:** the native range is the keyboard path (Tab, arrows); the ledger strip is pointer/tap only and mirrors the range; buttons are native. Live region polite, debounced 200ms during drag, immediate on button press.

- **Copy:**
  - *Hand line above the stack (hand face):* `One slip = 0.69 of surprise.`
  - *Body paragraph 1:* The model hands out odds over next words. Loss reads only the chance it gave the right one, `mat`: take −ln of that chance. This is cross-entropy.
  - *Body paragraph 2:* A 50–50 guess costs 0.69. Halve the chance and add another 0.69. Double it and the stack shrinks. Lower is better.
  - *Labels / arrow notes (hand face unless noted):* `the cat sat on the ___` · `right word` · `wrong word` · `mat 50%` / `moon 50%` (live) · `loss 0.69` (live big numeral) · `the stack is the loss` · `one slip = ln 2 ≈ 0.69` · `ln = natural log; the unit is a nat` · `loss` (stack bracket) · slider ticks `10% · 25% · 50% · 75% · 90%` · buttons `Halve chance`, `Double chance`.
  - *Bridge at end of chapter (to 4.2):* Loss tells you how wrong you are. The slope tells you which way to move.
  - *Check copy:* see Check yourself. Prose count: 68 words (intro 14 + hand 6 + body 48); bridge and check excluded.

- **Check yourself:**
  - **Format:** Drag-to-order paper slips on a pencil shelf — four torn slips showing only chances, sorted lowest loss → highest loss; losses flip up on success.
  - **Placement:** full-width strip below the stack and body copy at 608px: a pencil shelf line with arrow label `lowest loss → highest loss`; at ≤390px it wraps into a 2×2 slot tray above the check line.
  - **Exact prompt:** `Sort these four guesses from lowest loss to highest loss.` Small pencil hint: `Tap a slip, then tap a slot — or drag.`
  - **Slips (initial shuffled order left→right):** `mat 50%` · `mat 99%` · `mat 10%` · `mat 75%` (each also has a visually hidden friendly label, e.g. `mat 99 percent`).
  - **Correct order:** `99%` → `75%` → `50%` → `10%`, revealing losses `0.01` · `0.29` · `0.69` · `2.30`.
  - **Interaction:** four slots along the shelf. Pointer: drag a slip to another slot (spring settle 240ms). Tap/click: tap a slip to lift it (slight rotate + shadow), tap a slot or another slip to place/swap. Keyboard: each slip is a native button; `←`/`→` swap the focused slip with its neighbour and re-announce position (`"99% moved to slot 2 of 4"`); `Enter` lifts/drops for tap-style placement. Order is checked automatically 350ms after placement, or with the small `Check order` button.
  - **On success:** each slip's lower edge flips up, pencilling its loss beneath (`0.01`, `0.29`, `0.69`, `2.30`); a mint underline sweeps once under the row; live region: `"Sorted. Smaller chance, bigger surprise: 0.01, 0.29, 0.69, 2.30."`
  - **Gentle nudge (wrong order):** row wiggles 1.5° once, no red X; pencil note under the shelf: `"Not yet. A smaller chance for mat means more surprise — which slip belongs at the high end?"`
  - **Reveal line:** `The order is just the chances reversed: 99% → 0.01, 75% → 0.29, 50% → 0.69, 10% → 2.30.`
  - **Keyboard / tap notes:** every slip and the check button is a native button; tap-to-swap works without dragging; solved state stays visible and is announced politely.

- **Numbers:** `ln 2 = 0.6931…`; `loss = −ln p`; `slips = loss / ln 2`. Halving ladder from 50%: `50% → 0.6931 (1.00 slip)`, `25% → 1.3863 (2.00)`, `12.5% → 2.0794 (3.00)`, `6.25% → 2.7726 (4.00)`, `3.125% (shown 3.13%) → 3.4657 (5.00)`. Other points: `99% → 0.0101 (0.01 slip)`, `95% → 0.0513`, `90% → 0.1054 (0.15 slip)`, `75% → 0.2877 (0.42 slip)`, `50% → 0.6931 (1.00)`, `1/3 (33%) → 1.0986 (1.58 slips)`, `25% → 1.3863 (2.00)`, `10% → 2.3026 (3.32)`, `1% → 4.6052 (6.64)`. Check slips: `99% → 0.01`, `75% → 0.29`, `50% → 0.69`, `10% → 2.30`. Slip heights: 28px / 22px / 16px at 608 / 350 / 280; max stack at `p = 0.01` is 6.64 slips (186px / 146px / 106px). All verified with Python.

- **Hand-drawn details:** (1) The partial top slip is a torn slip with pencil hatching filled to its exact fraction (15% at `p = 0.90`, 42% at `p = 0.75`, 64% at `p = 0.01`'s seventh slip). (2) The stack sits on a small paper shelf bracket with a curled pencil arrow `higher = more surprised`. (3) The ledger divider is a real pencil doodle — sharpened point at top, ferrule and eraser at bottom. (4) `Halve chance` and `Double chance` are drawn as worn rubber stamps with smudged edges and a thumbprint in ochre ink.

- **Avoid:** Do not write "odds halve" for the halving ladder — the additive 0.69 comes from halving the **chance** (`p`), so keep the word "chance" and reserve "odds" for the general next-word distribution. Do not use bits; the unit here is the nat (`−ln`), noted once in pencil. Do not reuse GPT-2's "surprise-o-meter / eyebrow gauge", and do not turn this into a softmax-lesson or a meters-panel; the stack is the only instrument. Do not claim the loss captures everything about a model's quality; it scores the chance given to the right word.

- **Implementation hints:** `B4Ch1Loss.tsx`; helpers in `src/training/loss.ts`: `lossFromP(p) = -Math.log(p)`, `slipsFromLoss(l) = l / Math.LN2`, `fmtPct(p)` (trim to ≤2 decimals, e.g. `12.5%`, `3.13%`). State: one `p` number. Render the stack as a flex column of slip divs (full slips + one partial div whose inner fill scales with `fraction`), or SVG; `Halve`/`Double` use exact float math and only format on display. The native range is the accessible scrubber (sync both ways); divider pointer events on the ledger strip call `setP`. Order check: compare slot ids to `['s99','s75','s50','s10']`; keyboard reorder helper swaps array entries. Stamp buttons: `aria-disabled` at caps. Live region debounced.

---

## 4.2 — Slope · "Which way is downhill?"

- **Intro (one line, shown under the title):** A slope answers one question: nudge the dial a little — how much does the miss change?

- **Why this, now:** Loss says how wrong; to lower it the model must know what happens when a dial moves. Slope gives direction (sign) and steepness (size), and shrinking the run shows why a straight measuring line settles onto the hill's own tilt — the derivative — with no formula wall. This page supplies the numbers that 4.3's blame chain and 4.4's stride both rely on.

- **Main visual:** **The slope plank** — the guess hill from 4.0 redrawn larger across the right 68% of the stage, a hand-written scratch pad on the left 32%.
  - **Hill:** ochre curve `loss = ln(1 + e^(−w))` over `w ∈ [−2, 4.5]`, axes `loss` and `dial w →` in pencil; three paper golf-flag stations on the curve: **A** at `w = −0.8` (loss 1.17, steep), **B** at `w = 0` (loss 0.69), **C** at `w = 2` (loss 0.13, almost flat). Pencil words `steep` beside A and `flat` beyond C. The active station carries the yellow bead.
  - **Run triangle / plank:** from the bead, a pen-blue chord runs to a second point on the hill `run` further right; its right triangle has a horizontal base labelled `run` (with a pencil tick ruler), a vertical marker-red side labelled `rise` (signed, pointing down for negative values, with its number e.g. `−0.380`), and the chord itself drawn as a light wooden **plank** resting on the curve and overhanging both ends. A tiny pencil shaving sits at the plank's far tip. When the tangent toggle is on, a dashed pencil line touches the hill at the bead with a resting label `tangent = true slope` (e.g. `−0.50`).
  - **Scratch pad (left):** torn yellow-ruled slip headed `slope = rise ÷ run`, with three live lines in the hand face: `run 1.0` · `rise −0.380` · `slope −0.38` (two decimals, with a little `→ −0.50` pencil tag appearing at run 0.1 that reads `hugging the tangent`). Below it, a vertical paper **run lever** (a little brass lever arm in four notches) whose notches are labelled `1`, `0.5`, `0.25`, `0.1`; below the lever, a sketched light-switch toggle `show tangent`.
  - **Initial state:** station **B** active, run = `1`, plank from `(0, 0.69)` to `(1, 0.31)`, readout `run 1.0 · rise −0.380 · slope −0.38`, tangent toggle off.
  - **608px:** hill+scratch pad side by side (hill right 400px, scratch pad 170px); the check flap sits in the top-right margin above the hill.
  - **350px:** hill on top full width (160px tall), scratch pad strip below with the three numbers in a row, run lever as a horizontal 4-notch strip, tangent switch to its right; check slip below the lever.
  - **280px:** hill 140px tall; stations stay as 44px flag buttons pinned along the curve; scratch pad collapses to one line `run 1 · rise −0.380 · slope −0.38`; run lever becomes a 4-button row (`1`, `0.5`, `0.25`, `0.1`), each ≥44px; toggle under it; no horizontal scroll.
  - **Motion (no-preference):** changing run slides the chord end along the hill (220ms ease-out) and tips the plank; triangle edges redraw with a 160ms stroke-dash draw-on; station change moves the bead and redraws at once; numbers update immediately (no rolling digits); tangent toggle draws the dashed line on in 300ms. **Reduced-motion static pose:** station B, run 1, plank and labels complete; all switches jump instantly with the same numbers.

- **Interaction:**
  - **Initial state:** `station = 'B' (w = 0)`, `run = 1`, `showTangent = false`; live region `"Station B, w = 0. Run 1: rise −0.380, slope −0.38."`
  - **Controls:**
    1. **Station flags A / B / C** — native buttons over the curve (`aria-pressed` on the active one, 44px hit areas): A `w = −0.8`, B `w = 0`, C `w = 2`.
    2. **Run lever** — `role="radiogroup" aria-label="Run length"` with four notch buttons (`1`, `0.5`, `0.25`, `0.1`), drawn as a brass lever arm whose handle snaps to the active notch; pointer drag snaps to nearest notch; `←`/`→` move between notches, `Home`/`End` jump to first/last. The accessible controls are the four notch buttons, not a drag-only lever.
    3. **`show tangent`** — sketched light-switch toggle (`role="switch"`, `aria-checked`).
  - **State transitions:** on any change compute `w`, `w2 = w + run`, `L1 = L(w)`, `L2 = L(w2)`, `rise = L2 − L1`, `slope = rise / run`, `trueSlope = sigmoid(w) − 1`; triangle vertices follow `(x(w), y(L1))`, `(x(w2), y(L1))`, `(x(w2), y(L2))`; labels: `run` to 1 decimal (`1.0`, `0.5`, `0.25` → show `0.25`, `0.1`), `rise` to 3 decimals signed, `slope` to 2 decimals signed; at `run = 0.1` the scratch pad always shows the pencil tag `hugging the tangent → −0.50` (per-station true slope to 2 decimals).
  - **Feedback / nudges:** station caption (hand face, under scratch pad): A `"Steep: a small nudge buys a big drop."`; B `"Medium: steady progress."`; C `"Nearly flat: a small nudge barely helps."` Run caption: `run = 1` → `"A wide run draws a plank, not the hill's own tilt."`; `run = 0.1` → `"Shrink the run and the plank hugs the hill."` Live region polite, debounced 120ms: e.g. `"Station B, w = 0. Run 0.25: rise −0.117, slope −0.47."`
  - **Keyboard / tap:** all controls are native buttons / radio group / switch; flags and notches are tappable at ≥44px; no hover-only info.

- **Copy:**
  - *Hand line above the scratch pad (hand face):* `Shrink the run. Watch the plank settle.`
  - *Body paragraph 1:* Pick a spot and a run. The rise in loss divided by the run is the slope — negative here, because the hill falls as you move right. That sign is your direction.
  - *Body paragraph 2:* The size of the slope is the steepness: steep at A, gentle at C. Make the run tiny and the answer stops changing. That limit is the derivative.
  - *Body paragraph 3 (short):* Negative slope: roll right. Near zero: you are close to level.
  - *Labels / arrow notes (hand face unless noted):* `loss` · `dial w →` · station flags `A`, `B`, `C` · `steep` · `flat` · `run` · `rise` · `slope = rise ÷ run` · `tangent = true slope` · `hugging the tangent` · notch labels `1`, `0.5`, `0.25`, `0.1` · `show tangent` · live readout labels `run`, `rise`, `slope`.
  - *Bridge at end of chapter (to 4.3):* A big model has billions of dials. How does each one learn its share of the blame?
  - *Check copy:* see Check yourself. Prose count: 96 words (intro 17 + hand 7 + body 72); bridge and check excluded.

- **Check yourself:**
  - **Format:** Lift-the-flap margin slip — a folded corner of the page with two stacked paper flaps (no options, no scoring).
  - **Placement:** top-right margin at 608px, tucked into the page corner beside the hill; below the scratch pad at ≤390px, full content width.
  - **Flap 1 front (hand face):** `At w = 1, is the slope positive or negative?` → lift (180ms paper rotate) → body text on the underside: `Negative: about −0.27. A nudge right lowers the loss.` Pencil nudge printed under the flap back: `Look at B or C: the hill falls as you move right here.`
  - **Flap 2 front (hand face, revealed as a second flap below Flap 1):** `So which way do you roll?` → lift → body text: `Right — toward bigger w. Downhill.` Pencil nudge under the back: `A negative slope means bigger w goes down.`
  - **Answer:** slope at `w = 1` is `−0.2689 ≈ −0.27`; roll right / increase `w` (toward C at `w = 2`, loss 0.13).
  - **Interaction:** each flap is a native `<button aria-expanded>`; lifting toggles; under reduced motion the flap swaps instantly; polite live region announces each reveal. Opening flap 2 does not require flap 1, but the visual order invites flap 1 first. No wrong state.

- **Numbers:** Hill `L(w) = ln(1 + e^(−w))`; stations verified: **A** `w = −0.8`, `L = 1.1711` (shown 1.17), true slope `−0.6900`; **B** `w = 0`, `L = 0.6931` (0.69), true slope `−0.5000`; **C** `w = 2`, `L = 0.1269` (0.13), true slope `−0.1192` (−0.12). Secant slopes (rise ÷ run) by station and run, to 2 decimals (Python-verified):

    | station | w | run 1 | run 0.5 | run 0.25 | run 0.1 | true slope |
    | --- | --- | --- | --- | --- | --- | --- |
    | A | −0.8 | −0.57 | −0.63 | −0.66 | −0.68 | −0.69 |
    | B | 0 | −0.38 | −0.44 | −0.47 | −0.49 | −0.50 |
    | C | 2 | −0.08 | −0.10 | −0.11 | −0.11 | −0.12 |

    Rises to 3 decimals: A: `−0.573, −0.317, −0.166, −0.068`; B: `−0.380, −0.219, −0.117, −0.049`; C: `−0.078, −0.048, −0.027, −0.011`. Check value at `w = 1`: slope `−0.2689 → −0.27`.

- **Hand-drawn details:** (1) The chord is a narrow wooden plank (two parallel ink lines with end grain) that overhangs the curve, with a tiny pencil shaving at its far end. (2) The vertical `rise` side is a marker-red bracket with a small arrow pointing down beside the plank. (3) Station flags are paper golf flags on pins with a pencilled `A`, `B`, `C` and a tiny footprint at each base. (4) Flipping `show tangent` draws a dashed pencil tangent line (stroke-dasharray, 300ms) that the plank visibly sits above until the run is tiny.

- **Avoid:** Do not let `rise` be unsigned — it is `L(w + run) − L(w)` and negative on this hill; never say "positive slope means downhill". Do not write `dL/dw`, partial-derivative symbols or chain-rule notation on the page. Do not claim the `run = 0.1` secant *is* the derivative; say it is "hugging" the tangent (the limit is the derivative). Do not reuse 4.0's guess-strip mechanism or add a second hill.

- **Implementation hints:** `B4Ch2Slope.tsx`; helpers `lossFromW(w)`, `sigmoid(w)`, `secant(w, run) = (L(w + run) - L(w)) / run`, `trueSlope(w) = sigmoid(w) - 1`; constants `STATIONS = [{id:'A', w:-0.8}, {id:'B', w:0}, {id:'C', w:2}]`, `RUNS = [1, 0.5, 0.25, 0.1]`. One SVG viewBox for hill + plank + flags; map `w → x` and `loss → y` once (y domain 0..2.4); sample 80 curve points. Labels live in absolutely positioned HTML over the SVG so text scales with CSS; fixed-width numerals (`tabular-nums`). Run lever: four `<button role="radio">` inside `role="radiogroup"`, with an absolutely positioned brass arm whose `--notch` index follows state; pointer drag on the lever snaps to nearest notch. `useReducedMotion()` gates slide/tip and tangent draw-on.

---

## 4.3 — Backprop · "Pass the blame backward."

- **Intro (one line, shown under the title):** The loss is a complaint. Backprop works out how much of it belongs to each dial.

- **Why this, now:** After 4.2's whole-hill slope, the obvious question is how a model with billions of dials finds every dial's slope without measuring each one by hand. The answer is local nudges multiplied backward — shown on a three-tag chain, with only the arithmetic the learner already owns: a tiny slope per link, times the next one.

- **Main visual:** **The blame chain** — a vertical hanging chain of three paper tags in the left 44% of the stage, local-nudge cards and a receipt on the right 56%, no panel.
  - **Chain (top → bottom):** red string runs through two small brass pulleys. Top tag: `loss 0.693` with a little red flag `too high!` and a small torn slip resting on it stamped `1.000` (the blame slip, one unit of "make loss smaller"). Middle tag: `p(mat) 0.500` with a mini two-word split bar (`mat` ochre / `moon` pencil). Bottom tag: `dial w 0.00` with a tiny leaning book spine clipped to its corner. Beside the string on the left, a thin pencil arrow points **up** labelled `computation ↑` (`w → p → loss`); on the right, a bold marker-red arrow points **down** labelled `blame passes back ↓` (`loss → p → w`).
  - **Local nudge cards (right, aligned with the two gaps):** two library checkout cards with punched holes and pencil arrows. Upper card (between loss and p): `local slope` · `p up 1 → loss down 2.000` · big `−2.000`. Lower card (between p and w): `local slope` · `w up 1 → p up 0.250` · big `+0.250`.
  - **Receipt (bottom right, under the w tag):** a torn receipt printing from a serrated slot when blame arrives: `blame on w` · `1.000 × −2.000 × +0.250 = −0.500` · `nudge w up to lower loss` · and a pencilled, angled annotation `match: slope from 4.2`.
  - **Station tabs (above the chain):** three small brass knobs on a strip labelled `A · w = −0.8`, `B · w = 0`, `C · w = 2` (same stations as 4.2); active knob highlighted and outlined.
  - **Crank button:** at the foot of the chain, a doodled wooden-handled crank/plunger button labelled `Pass it back`.
  - **Initial state:** station **B** selected; blame slip parked at the loss tag; local cards show `−2.000` and `+0.250`; receipt is a blank torn tag with a pencil `?`.
  - **608px:** chain column 250px wide on the left, cards + receipt 330px on the right; tabs and crank above/below the chain.
  - **350px:** chain on the left 42%, cards on the right 58% (same vertical order), crank button full-width below; station tabs in one row above the chain.
  - **280px:** chain rotates to a **horizontal** three-tag strip (`loss` right, `p` middle, `w` left — computation runs left←right, blame arrow points right→left beneath it), local-nudge cards stack below in matching right-to-left order, receipt under them, crank full-width 44px; no horizontal scroll.
  - **Motion (no-preference):** pressing `Pass it back` sends the blame slip sliding down the string (480ms ease-in-out, pausing ~120ms at each pulley); each local card takes a red `×` stamp as the slip passes; the slip's numeral rewrites (`1.000` → `−2.000` → `−0.500`); the receipt prints out (260ms). Changing station snaps the slip back to the top with the fresh local numbers. **Reduced-motion static pose:** station B, all cards, receipt `−0.500`, and tags drawn; pressing `Pass it back` sets the final numbers and receipt at once, no travel.

- **Interaction:**
  - **Initial state:** `station = 'B'`; `passed = false`; receipt slot shows `?`; live region `"Station B, w = 0. p 0.500. Local slopes −2.000 and +0.250."`
  - **Controls:**
    1. **Station tabs** `A`, `B`, `C` — `role="radiogroup"` with three native buttons (`aria-checked`); `←`/`→` cycle, `Enter`/`Space` select. Selecting a station updates `p`, both local cards, tag values (`loss`, `p`, `w` to 3 / 3 / 2 decimals) and resets the receipt to `?` with the blame slip parked at the loss tag.
    2. **`Pass it back`** — native button drawn as a crank; runs (or replays) the blame pass for the current station and prints the receipt.
  - **State transitions:** station values (3 decimals, all Python-verified): **A** `w = −0.8`, `loss 1.171`, `p 0.310`, local slopes `−3.226` and `+0.214`, receipt `−0.690`; **B** `w = 0`, `loss 0.693`, `p 0.500`, `−2.000` and `+0.250`, receipt `−0.500`; **C** `w = 2`, `loss 0.127`, `p 0.881`, `−1.135` and `+0.105`, receipt `−0.119`. Each receipt multiplies the two displayed numbers so the arithmetic on the page is exact to 3 decimals.
  - **Feedback / nudges:** after the pass, live region: `"Blame back at w: −0.500. Raise w to lower the loss."` (at A: `"−0.690"`, at C: `"−0.119"`). On station change: `"Station A, w = −0.8. p 0.310. Local slopes −3.226 and +0.214."` The receipt's pencil note changes to `match: slope from 4.2 (−0.69)` / `(−0.50)` / `(−0.12)`.
  - **Keyboard / tap:** all controls are native buttons/radio group; crank is Enter/Space operable; no drag anywhere.

- **Copy:**
  - *Hand line above the chain (hand face):* `Follow the blame down.`
  - *Body paragraph 1:* Each link has one small slope: nudge its input, see how its output moves. The loss link shrugs: raise `p` a little and I drop. The `p` link answers: raise `w` and I rise a little.
  - *Body paragraph 2:* Multiply the small slopes as blame walks backward: −2.000 × +0.250 = −0.500. That is exactly the hill's slope at `w` — the same −0.50 from the last page.
  - *Labels / arrow notes (hand face unless noted):* `too high!` · `loss 0.693` · `p(mat) 0.500` · `dial w 0.00` · `computation ↑` · `blame passes back ↓` · `local slope` · `p up 1 → loss down 2.000` · `w up 1 → p up 0.250` · `blame on w` · `nudge w up to lower loss` · `match: slope from 4.2` · station tabs `A · w = −0.8`, `B · w = 0`, `C · w = 2` · button `Pass it back`.
  - *Bridge at end of chapter (to 4.4):* Now you know which way each dial should move. The next question is how far.
  - *Check copy:* see Check yourself. Prose count: 85 words (intro 16 + hand 4 + body 65); bridge and check excluded.

- **Check yourself:**
  - **Format:** Spot-the-bug on a classmate's taped tag strip (three small taped tags, one sign flipped; tap the wrong tag).
  - **Placement:** a second, smaller paper strip taped under the receipt (right column) at 608px; below the crank button at ≤390px.
  - **Exact prompt:** `Mira tried w = 1. One tag has its sign upside down. Tap it.`
  - **Tags shown:** `A  p ↑ 1 → loss ↓ 1.368  (−1.368)` · `B  w ↑ 1 → p ↓ 0.197  (−0.197)` · `C  blame on w = ?` (blank tag).
  - **Correct tap:** **B**. It flips (180ms, instant under reduced motion) to `w ↑ 1 → p ↑ 0.197  (+0.197)` with a mint tick; tag C writes `−1.368 × +0.197 = −0.269`; live region and reveal line: `"Raising w raises p, so B is positive: +0.197. Then −1.368 × +0.197 = −0.269."`
  - **Gentle nudges:** tap A → pencil note `"A is fine: more chance for the right word means less loss, so p's slope is negative."`; tap C → `"C is only the product of A and B. Find the link whose sign is wrong first."` Wrong tags wiggle 1.5°; no red X.
  - **Reveal (after solving):** under Mira's strip, pencil line: `w = 1: p = 0.731, so the blame on w is −0.269 — still downhill to the right.`
  - **Keyboard / tap notes:** three native buttons; Tab reaches each; Enter/Space picks; announcement through the polite live region; solved state persists (tags stay flipped).

- **Numbers:** Station values (Python-verified, displayed to 3 decimals so products are exact): **A** `w = −0.8`: `p = 0.3100`, `dL/dp = −1/p = −3.226`, `dp/dw = p(1−p) = +0.214`, product `−0.690` (`−0.6904` from the rounded factors; true `−0.6900`). **B** `w = 0`: `p = 0.5000`, `−2.000`, `+0.250`, `−0.500`. **C** `w = 2`: `p = 0.881`, `dL/dp = −1.135`, `dp/dw = +0.105`, product `−0.119` (true `−0.1192`). **Mira's check at `w = 1`:** `p = 0.7311`, `dL/dp = −1.368`, `dp/dw = +0.197`, product `−0.269` (true `−0.2689`; `−1.368 × 0.197 = −0.2695 → −0.269`). Finite-difference check in Python confirmed `dL/dw = sigmoid(w) − 1` at every station.

- **Hand-drawn details:** (1) The red string threads through two small brass pulleys with a tiny counterweight, and the blame slip is a torn red-edged ticket whose numeral is rewritten as it passes each pulley. (2) Local-nudge cards are library checkout cards with punched holes, a ruled header and a little pencil arrow beside each number. (3) The receipt prints from a serrated torn slot under the `w` tag, with `match: slope from 4.2` pencilled at an angle. (4) The station knobs are brass drawer pulls with a tiny spine leaning beside the `w` tag; the crank button has a wooden handle with grain lines and a turning arrow.

- **Avoid:** Do not build a chain-rule wall or decorate with `∂`, `dL/dw` notation or network diagrams; no reverse conveyor / returns-slip metaphor from the GPT-2 course. Do not imply that a model computes each dial's blame with a separate hand pass — this single chain is the picture; mention only in the blueprint, not as extra prose. Keep the blame numbers *derivatives*: the slip starts at `1.000`, gets multiplied by `−2.000`, then by `+0.250`. Do not reuse 4.2's plank/triangle composition; the chain is vertical (horizontal only at 280px) and uses tags and pulleys.

- **Implementation hints:** `B4Ch3Backprop.tsx`; helpers in `src/training/backprop.ts`: `backpropChain(w) → { p, loss, dLdp: -1/p, dpdw: p*(1-p), dLdw: sigmoid(w)-1 }` and `fmtSigned(x, 3)`; constants `NODES = [{id:'A', w:-0.8}, {id:'B', w:0}, {id:'C', w:2}]`. Chain geometry as fixed SVG (string path through pulleys, tags as HTML positioned over it); blame slip animated along the path with WAAPI keyframes sampled at the pulley `y` positions, skipped when `useReducedMotion()` is true. Stations: `role="radiogroup"` with three `role="radio"` buttons. Receipt block renders `1.000 × ${fmtSigned(dLdp)} × ${fmtSigned(dpdw)} = ${fmtSigned(dLdw)}`. Check: `miraTags` buttons with `wrongTag === 'B'`, `miraSolved`; announcement strings centralized.

---

## 4.4 — Step size · "How big should a step be?"

- **Intro (one line, shown under the title):** Knowing the way downhill is not enough. You also have to choose how far to move.

- **Why this, now:** 4.2–4.3 tell every dial which way to move; the learning rate decides how far. A symmetric valley with a real floor makes the three classic behaviours visible in seconds — creeping, landing, and flying out — and sets up the valley that 4.5 and 4.6 reuse.

- **Main visual:** **The valley** — a wide symmetric ochre bowl spanning the full stage, no panel, with a stride card and readout below.
  - **Valley:** `loss = ½(w − 4)²` drawn over `w ∈ [−6, 13]` (clipped to stage top near `loss ≈ 9`), so both walls rise out of frame. Axes: `dial w →` with ticks `0, 2, 4, 6, 8`; `loss` with ticks `0, 2, 4, 8`. Wall hatching is heavy near the top, light near the floor. At the bottom of the bowl a small pencil sign reads `valley floor: w = 4`; a taped corner note reads `toy valley: loss = ½(w − 4)²`. The yellow bead starts on the left rim at `w = 0, loss 8`, inside a dotted pencil starting ring.
  - **Readout card (top-right of the valley, pinned):** `step 0 / 8` · `w 0.00` · `loss 8.00` in pencil + hand numerals, updating as the walk proceeds.
  - **Stride card (below the bowl, left):** a torn strip headed `step size (learning rate)` holding four boot prints walking left to right, each larger and more splayed, each a native option: `Tiptoe 0.02`, `Stroll 0.30`, `Long 1.20`, `Leap 2.10`. The selected print is ink-stamped with a yellow highlight scribble and bold outline; unselected prints are pencil. A pencil note under the card reads `at w = 0, slope = −4`.
  - **Trail:** every landing gets an ink dot with a tiny step number 1–8 and a boot-print mark; trail drawn in ink. For `Leap`, dashed marker-red arrows leave the stage edges with little puff-cloud doodles and re-enter from the opposite side, tagged `flew out` with e.g. `w = 8.40, loss 9.68`; the readout still shows the true off-stage numbers.
  - **Buttons (below the stride card, right):** three doodled buttons `One step`, `Walk 8`, `Reset`.
  - **Initial state:** `Stroll 0.30` selected, step 0, bead at `w = 0`, loss `8.00`, no trail.
  - **608px:** valley 608×200 above; stride card (≈330px) and buttons (≈240px) side by side below; readout card pinned inside the valley's top-right corner.
  - **350px:** valley 170px tall with readout row above it (`step · w · loss`); stride card becomes a 2×2 grid of boot buttons (≥44px); buttons in one row below.
  - **280px:** valley 140px tall; stride card becomes a vertical list of four boot rows (`Tiptoe 0.02`, `Stroll 0.30`, `Long 1.20`, `Leap 2.10`) at 44px height; buttons wrap to two rows (`One step`, `Walk 8` / `Reset`); off-stage Leap landings clamp to the stage edge with a red arrow tag (`w = 8.40 → loss 9.68`); no horizontal scroll.
  - **Motion (no-preference):** `One step` hops the bead in a 240ms arc leaving a landing dot and boot print; `Walk 8` runs the remaining hops 170ms apart, drawing dots and trail; Leap's exits use a fast arc off the edge and a re-entry hop from the opposite edge. **Reduced-motion static pose:** step 0, Stroll selected, bead at `w = 0`; `One step` updates instantly; `Walk 8` sets step 8 directly with all eight landing dots, trail, edge tags and readouts drawn; no motion is required to read any value.

- **Interaction:**
  - **Initial state:** `stride = 'stroll'` (`lr = 0.30`), `step = 0`, `w = 0`; polite live region `"Stroll, step 0.30. w 0.00, loss 8.00."`
  - **Controls:**
    1. **Stride card** — `role="radiogroup" aria-label="Step size"` with four boot-print buttons (`Tiptoe 0.02`, `Stroll 0.30`, `Long 1.20`, `Leap 2.10`); arrows cycle, `Enter`/`Space` selects. Changing stride resets the walk (`step = 0`, `w = 0`, trail cleared) and announces `"Leap, step 2.10. Fresh start at w 0."`
    2. **`One step`** — native button; applies one update `w ← w − lr × (w − 4)` and increments `step`; disabled at step 8.
    3. **`Walk 8`** — native button; runs remaining steps to step 8 (chained hops; instantly under reduced motion); disabled at step 8 or while walking; label stays `Walk 8`.
    4. **`Reset`** — returns to step 0 and clears trail (enabled whenever step > 0).
  - **State transitions:** precomputed trajectory for each stride (9 states); `step` indexes it; trail shows states 1..step. After step 8, a small result stamp lands beside the readout: Tiptoe `barely moved`; Stroll `landed`; Long `one hop over, then settled`; Leap `flew out` (stamp can land earlier, as soon as loss exceeds the starting 8.00 at step 1).
  - **Feedback / nudges:** live region per step: `"Step 3, Stroll: w 2.63, loss 0.94."` On stride selection: `"Tiptoe: small, careful, slow."` / `"Stroll: steady."` / `"Long: one stride carries it just past the floor."` / `"Leap: huge — watch it overshoot."` When Tiptoe reaches step 8: `"Eight tiptoes: w 0.60, loss 5.79 — still on the wall."` When Leap first steps: `"Step 1: w 8.40, loss 9.68 — higher than the start."`
  - **Keyboard / tap:** radio group + native buttons only; no dragging; all targets ≥44px.

- **Copy:**
  - *Hand line on the stride card (hand face):* `Pick a stride, then step.`
  - *Body paragraph 1:* The learning rate is your stride. Each step moves the bead by the stride times the slope: at w = 0 the slope is −4, so a stride of 0.30 carries it 1.2 to the right.
  - *Body paragraph 2:* Too small and you creep. Too large and you leap over the valley and land higher than before. The right stride lands you on the floor.
  - *Labels / arrow notes (hand face unless noted):* `loss` · `dial w →` · `valley floor: w = 4` · `toy valley: loss = ½(w − 4)²` · `at w = 0, slope = −4` · `step size (learning rate)` · `Tiptoe 0.02` · `Stroll 0.30` · `Long 1.20` · `Leap 2.10` · `One step` · `Walk 8` · `Reset` · readout labels `step`, `w`, `loss`, `step 0 / 8` · `flew out` · result stamps `barely moved`, `landed`, `one hop over, then settled`.
  - *Bridge at end of chapter (to 4.5):* One valley, one example at a time is tidy. Real examples disagree — and that wobble matters.
  - *Check copy:* see Check yourself. Prose count: 83 words (intro 16 + hand 5 + body 62); bridge and check excluded.

- **Check yourself:**
  - **Format:** Three torn ticket stubs hanging from the bottom edge of the readout card; tap the stub showing where the bead lands (inline pick, no panel).
  - **Placement:** pinned in the bottom-right of the valley, under the readout card at 608px; below the buttons at ≤390px as a row of three 44px stubs.
  - **Exact prompt:** `From w = 1, you take one Leap (stride 2.1). Where do you land?`
  - **Stubs:** `w = 3.7` · `w = 4.0` · `w = 7.3`.
  - **Answer:** `w = 7.3`. Reveal: `Leap: stride 2.1 × slope 3.0 = 6.3 to the right. 1 + 6.3 = 7.3 — up the far wall (loss 5.45, worse than 4.50).` The stub gets a mint pencil tick and a tiny arc doodle from `w = 1` over to `w = 7.3`.
  - **Gentle nudges:** tap `w = 4.0` → `"4.0 is the floor, but the bead doesn't aim at the floor — it steps by stride × slope. Slope at w = 1 is −3, so the step is 2.1 × 3 = 6.3."`; tap `w = 3.7` → `"You moved right but not far enough: the stride multiplies the whole slope, 2.1 × 3 = 6.3, so from w = 1 you land at 1 + 6.3 = 7.3."` Stub wiggles 1.5°, no red X.
  - **Reveal on solve:** stubs stay visible; the correct one stamped mint; live region reads the reveal once.
  - **Keyboard / tap notes:** three native buttons; Tab + Enter/Space; picking another stub after solving does not erase the reveal.

- **Numbers:** Valley `V(w) = ½(w − 4)²`, slope `V′(w) = w − 4`, update `w ← w − lr × (w − 4)`, start `w = 0`. Trajectories (Python-verified; `w` / `loss` to 2 decimals, steps 0–8):

  | stride (lr) | steps 0–8: w | steps 0–8: loss |
  | --- | --- | --- |
  | Tiptoe 0.02 | 0, 0.08, 0.16, 0.24, 0.31, 0.38, 0.46, 0.53, 0.60 | 8.00, 7.68, 7.38, 7.09, 6.81, 6.54, 6.28, 6.03, 5.79 |
  | Stroll 0.30 | 0, 1.20, 2.04, 2.63, 3.04, 3.33, 3.53, 3.67, 3.77 | 8.00, 3.92, 1.92, 0.94, 0.46, 0.23, 0.11, 0.05, 0.03 |
  | Long 1.20 | 0, 4.80, 3.84, 4.03, 3.99, 4.00, 4.00, 4.00, 4.00 | 8.00, 0.32, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 |
  | Leap 2.10 | 0, 8.40, −0.84, 9.32, −1.86, 10.44, −3.09, 11.79, −4.57 | 8.00, 9.68, 11.71, 14.17, 17.15, 20.75, 25.11, 30.38, 36.76 |

    Check from `w = 1`: slope `1 − 4 = −3`; step `−2.1 × (−3) = +6.3`; lands at `w = 7.3`; `V(1) = 4.50`, `V(7.3) = ½(3.3)² = 5.445 → 5.45`.

- **Hand-drawn details:** (1) The four boot prints grow and splay from tiny neat Tiptoe to a big heel-dug Leap with speed ticks behind it. (2) Every landing is an ink dot with a tiny pencilled step number 1–8 beside it, even when the Leap lands off the wall and its dot clamps to the stage edge. (3) Valley walls are hatched heavily at the top and lightly near the floor, with a small pencil arrow `downhill →` beside the left wall. (4) Little red puff-cloud doodles sit at the stage edges where the Leap exits, with a dashed arrow re-entering from the opposite side so flying out reads as physical.

- **Avoid:** Do not claim `lr = 1.0` is "the universal right answer" (this quadratic is special; avoid even showing 1.0). Do not say large learning rates always diverge — Long overshoots once and settles; Leap flies out. Do not reuse 4.2's triangle/plank or add an AdamW-style multi-slider sweep: four strides and three buttons only. Always keep the `toy valley` label visible so the parabola is not mistaken for the real cross-entropy curve.

- **Implementation hints:** `B4Ch4Step.tsx`; helpers in `src/training/valley.ts`: `valleyLoss(w) = 0.5 * (w - 4) ** 2`, `valleySlope(w) = w - 4`, `stepOnce(w, lr) = w - lr * (w - 4)`, `STRIDES = [{ id:'tiptoe', label:'Tiptoe', lr:0.02 }, { id:'stroll', label:'Stroll', lr:0.30 }, { id:'long', label:'Long', lr:1.20 }, { id:'leap', label:'Leap', lr:2.10 }]`, `TRACES` precomputed (9 states each) with a unit test matching the table above. SVG valley over `w ∈ [−6, 13]`, `loss ∈ [0, 9.2]`, clipped; beads/landing dots clamp `x` to the stage and show an edge tag when `w` is outside `[−6, 13]`. Radio group of four native buttons; `Walk 8` uses a cancellable interval (170ms) or jumps to step 8 under reduced motion; `Reset` clears step and trail. Live region polite after each step.

---

## 4.5 — Batches · "One card wobbles; a batch steadies."

- **Intro (one line, shown under the title):** Real training rarely has one tidy example. Each example tugs the slope a little differently.

- **Why this, now:** 4.4 walked a bead using the exact slope. Real training estimates that slope from a handful of examples, and each example is noisy — so single-example steps wobble, sometimes even pointing uphill, while a batch averages the noise down. Seeing that on the same valley builds the intuition behind mini-batches and stochastic gradient descent without the word "stochastic" ever doing the teaching.

- **Main visual:** **The deck and the twin trails** — the same tidy valley as 4.4 (floor at `w = 4`, axes `dial w →` ticks `0, 2, 4, 6, 8`, `loss`, hatched walls) with the deck on the left and the valley occupying the right 72%. No panel.
  - **Deck & ledge:** on the left rim sits a fanned deck of index cards (red top rule, punched corner, rubber band) labelled `deck`. Above the valley runs a torn manila **ledge** (a slip of paper taped at both ends) where dealt cards land in a row. A small two-position card-shute switch labelled `1 card` / `8 cards` sits under the deck (drawn as a little metal chute lever; active side highlighted and outlined).
  - **Cards:** each dealt card shows its slope for the current `w` (true slope `(w − 4)` plus the card's fixed error) written in pencil (1 decimal), plus a short pencil arrow whose length is `|slope|` and whose head points left for uphill (positive) or right for downhill (negative). With `8 cards` the eight cards fan across the ledge (overlapping like a hand); a pen-blue **average arrow** is drawn under the fan from the ledge with its number (`−4.0` at `w = 0`). With `1 card` one wide card sits on the ledge, and the readout beside it says `card slope −6.6`.
  - **Twin trails (inside the valley):** `1 card` trail is marker-red dashed pencil with landing dots that hop long, stall, and on step 8 visibly double back with a small red pin flag `uphill!`; `8 cards` trail is pen-blue solid with evenly spaced landing dots (steps, per 4.5 numbers). The active mode's bead is the yellow bead; the other mode's trail stays as a dotted memory once visited. Legend scribbled at the valley's lower left: `red dashed = 1 card`, `blue solid = 8 cards`.
  - **Readouts (top-right of valley):** `true slope −4.0` · `nudge used −6.6` (or `average −4.0`) · `w 0.99` · `loss 4.53` · `step 1 / 8` · `step size 0.15`. A pencil footnote under the ledge: `toy deck: these eight errors sum to zero; real batches cancel only roughly`.
  - **Initial state:** `1 card` selected, step 0, bead at `w = 0`, ledge empty, trails blank.
  - **608px:** deck 150px left, ledge spanning above valley, valley 440×190 right; readouts pinned in valley's top-right; buttons under the deck.
  - **350px:** valley full-width 150px tall at top; ledge below valley with cards (8 cards shrink to 32px wide, slight overlap); switch + buttons in a row under the ledge.
  - **280px:** valley 130px tall; dealt cards collapse to a compact grid: one wide card for `1 card`, a 4×2 grid of 32px mini cards for `8 cards` with the average arrow beneath; buttons (`Deal & step`, `Walk 8`, `Reset`) stack in two 44px rows; no horizontal scroll.
  - **Motion (no-preference):** card(s) fly from the deck to the ledge (200ms ease-out, 40ms stagger for eight); the bead hops to the new `w` (180ms per step) leaving a landing dot; `Walk 8` chains hops; the uphill step snaps a red flag onto the doubled-back trail. **Reduced-motion static pose:** step 0, deck face-down, valley empty; `Deal & step` and `Walk 8` update the ledge, trails, numbers and any `uphill!` flag instantly with no travel.

- **Interaction:**
  - **Initial state:** `mode = 1`, both mode stores at `step 0, w 0`; active bead at `w = 0`; live region `"One card per step, step size 0.15. w 0.00, loss 8.00."`
  - **Controls:**
    1. **Card-shute switch** — `role="radiogroup" aria-label="Cards per step"` with two buttons `1 card` and `8 cards` (`aria-checked`; `←`/`→` cycles). Switching modes keeps both trails (so the learner can compare after walking both); the active bead moves to that mode's current `w`; the ledge re-renders that mode's last dealt card(s) (empty if step 0).
    2. **`Deal & step`** — primary native button; deals the next card (mode 1: card `step+1`, error `E[step]`) or the whole eight-card batch, computes the nudge, applies `w ← w − 0.15 × nudge` for the active mode, increments that mode's step (max 8), appends to that mode's trail. Disabled when the active mode is at step 8.
    3. **`Walk 8`** — runs the active mode to step 8 (chained animation or instant under reduced motion); disabled at step 8 or while playing.
    4. **`Reset`** — clears both modes to step 0, `w = 0`, empty ledge and trails (enabled when either mode has steps).
  - **State transitions:** precomputed per mode. In mode 1 the dealt card's error is `E[k]` (`E = [−2.6, +2.9, −1.4, +2.2, −2.8, +0.9, −1.1, +1.9]`), nudge = `(w − 4) + E[k]`; card shows that value (1 decimal); if nudge > 0 the arrow points left and, on landing, the trail gets the red `uphill!` flag (happens on the 8th card). In mode 8 the nudge = average of the eight card slopes = `(w − 4)` exactly (toy deck); cards show `(w − 4) + E[i]` for `i = 1..8`.
  - **Feedback / nudges:** per deal, live region: mode 1 `"Card 1: slope −6.6. Step to w 0.99, loss 4.53."`; step 8: `"Card 8 points uphill (+0.8). The bead steps back to w 2.81, loss 0.71."` Mode 8: `"Eight cards: average slope −4.0. Step to w 0.60, loss 5.78."` Ledge caption (pencil, updates): mode 1 step 8 → `"One card is a noisy messenger: big hops, stalls, and one shove backward."`; mode 8 → `"Eight errors cancel: −2.6 + 2.9 − 1.4 + 2.2 − 2.8 + 0.9 − 1.1 + 1.9 = 0.0. The average is the true slope in this toy."`
  - **Keyboard / tap:** all controls are native buttons/radio group; no dragging; 44px targets.

- **Copy:**
  - *Hand line above the ledge (hand face):* `Deal a card. Watch the nudge.`
  - *Body paragraph 1:* Each example is its own index card with its own opinion about the slope — the true slope plus a little error. One card can point too hard, barely at all, or even uphill.
  - *Body paragraph 2:* A batch deals several cards at once and averages their slopes. Errors mostly cancel. The nudge still wobbles, but it wobbles around downhill.
  - *Labels / arrow notes (hand face unless noted):* `deck` · `1 card` · `8 cards` · `true slope −4.0` · `average −4.0` · `card slope −6.6` · `Deal & step` · `Walk 8` · `Reset` · `uphill!` · `step 1 / 8` · `step size 0.15` · `toy deck: these eight errors sum to zero; real batches cancel only roughly` · legend `red dashed = 1 card`, `blue solid = 8 cards`.
  - *Bridge at end of chapter (to 4.6):* Averaging steadies the nudge. The next page adds ballast and a ruler to steady the walk.
  - *Check copy:* see Check yourself. Prose count: 78 words (intro 15 + hand 6 + body 57); bridge and check excluded.

- **Check yourself:**
  - **Format:** Stamped verdicts — a torn receipt-like strip with three claims, each with two hand-drawn rubber stamps `TRUE` and `NOPE` under it; tap the stamp you'd press.
  - **Placement:** full-width strip below the valley/buttons, indented to align with the ledge at 608px; full width at ≤390px.
  - **Exact prompt:** `Stamp each claim true or nope.`
  - **Claims, answers and feedback:**
    1. `Dealing 8 cards gives a steadier slope than 1 card.` → **TRUE**. Reveal: `"Their errors partly cancel, so the average sits closer to the true slope."` Wrong-stamp nudge (`NOPE`): `"Look at the two trails: the blue batch path is the smooth one."`
    2. `Dealing 8 cards is always exactly right.` → **NOPE**. Reveal: `"Closer, not perfect. In real batches the average still wobbles a little — just less."` Wrong-stamp nudge (`TRUE`): `"Our toy deck cancels exactly, but real batches only average out roughly."`
    3. `One noisy card still points downhill on average.` → **TRUE**. Reveal: `"In expectation, yes. Single-card steps work, just noisier — and one card can still mislead on any given step."` Wrong-stamp nudge (`NOPE`): `"Remember the uphill step: noisy, not useless. A single card's error averages to zero over many draws."`
  - **Interaction / reveal:** each stamp is a native button; pressing the correct one inks a mint tick beside the claim and reveals the explanation line in pencil under it; pressing the wrong one gives the nudge and lifts the stamp back off. Solved claims stay solved. Live region announces reveal or nudge. No red X, no score total.
  - **Keyboard / tap notes:** six native buttons in DOM order (claim 1 TRUE, NOPE, claim 2 …); Tab + Enter/Space work; tap targets ≥44px.

- **Numbers:** `V(w) = ½(w − 4)²`; `lr = 0.15`; start `w = 0`; errors `E = [−2.6, +2.9, −1.4, +2.2, −2.8, +0.9, −1.1, +1.9]`; sum `0.0` exactly (float check `1.1e−16`), mean abs error `1.975`. Card slopes at `w = 0`: `−6.6, −1.1, −5.4, −1.8, −6.8, −3.1, −5.1, −2.1` (sum `−32.0`, average `−4.0`). **1-card path** (each step: `w`, `loss` after step): `1: 0.990, 4.530`; `2: 1.006, 4.481`; `3: 1.666, 2.725`; `4: 1.686, 2.678`; `5: 2.453, 1.197`; `6: 2.550, 1.051`; `7: 2.932, 0.570`; `8: 2.808, 0.711` (card 8 slope `+0.832` → uphill). Displayed: `w` 2 decimals, loss 2 decimals. **8-card path:** `1: 0.600, 5.780`; `2: 1.110, 4.176`; `3: 1.543, 3.017`; `4: 1.912, 2.180`; `5: 2.225, 1.575`; `6: 2.491, 1.138`; `7: 2.718, 0.822`; `8: 2.910, 0.594`. Displayed losses (half-up rounding): 8-card `5.78, 4.18, 3.02, 2.18, 1.57, 1.14, 0.82, 0.59` (step 5 exact `1.574995…`); 1-card `4.53, 4.48, 2.72, 2.68, 1.20, 1.05, 0.57, 0.71`. Displayed `w` (2 dp): 8-card `0.60, 1.11, 1.54, 1.91, 2.23, 2.49, 2.72, 2.91`; 1-card `0.99, 1.01, 1.67, 1.69, 2.45, 2.55, 2.93, 2.81`. All verified with Python.

- **Hand-drawn details:** (1) Index cards have a red top rule, a punched corner hole and a slight pencil curl; each slope arrow is a short pencil line with a hatched head. (2) The batch's average arrow is drawn in pen-blue against a small wooden ruler and underlined twice. (3) The step-8 uphill landing has a tiny red pin flag `uphill!` and the red dashed trail visibly doubles back. (4) The deck sits under a rubber band on a torn manila ledge with a paper-clip at each taped end.

- **Avoid:** Do not say batches remove noise entirely; do not let the toy's exact cancellation stand unlabelled — the pencil footnote must stay visible. Do not bring in `(x, y)` tensor shapes, gradient-accumulation code or the GPT-2 course's luggage-tag shape diagrams. Do not frame noise as purely bad: note it is the price of estimating from a sample and makes each step cheap. Do not reuse 4.4's boot-print card; the dealing switch is the new control.

- **Implementation hints:** `B4Ch5Batches.tsx`; `src/training/batches.ts` exports `ERRORS`, `LR = 0.15`, and a pure `simulate(mode: 1 | 8)` returning `[{ step, w, loss, cardSlopes }]` (9 entries) with unit tests for the table above and `Math.abs(sum(ERRORS)) < 1e-9`. Per-mode state `{ step, w }`; derive trail arrays from precomputed rows sliced to `step`. Deck/ledge as HTML+CSS with SVG arrows; cards as absolutely positioned or CSS-grid items depending on container width (container query at ~420px switches fan → grid). Landing dots and trails in the valley SVG; the uphill flag shows when `trail[i].nudge > 0`. Radio group for the switch; three native buttons; one polite live region. `useReducedMotion()` skips card-flight and hop sequences.

---

## 4.6 — Momentum · "Faster, steadier, then ease off."

- **Intro (one line, shown under the title):** Plain descent is a careful walker. Ballast, a governor, and a clock help it move faster and settle.

- **Why this, now:** Real LLM training uses optimizers like Adam and learning-rate schedules on top of plain gradient descent. Instead of a parameter dashboard, this page gives each addition one brass part on the same valley and lets the learner race three beads over twelve moves: plain descent, ballast (momentum), and ballast + governor + clock (an Adam-style optimizer with a warm-up/cool-down schedule). The race shows speed, overshoot, and a soft landing honestly.

- **Main visual:** **The three-lane race** — one ochre valley slope (`loss = ½(w − 4)²`, `w ∈ [0, 6.2]`, loss 0–8, floor at `w = 4` marked by a pencil line and a small `floor` flag), drawn once across the stage, with three parallel lanes stacked top to bottom (dashed pencil lane dividers), all starting at a brass starting gate at the left (`w = 0`). No panel.
  - **Lane 1 (top): `Plain`** — a bare yellow bead; tiny tag `Plain · step 0.08`.
  - **Lane 2 (middle): `Ballast`** — yellow bead clipped inside a heavy hatched iron ring (cross-hatched band, small luggage tag `0.9`); tag `Ballast · step 0.05 · ring 0.9`.
  - **Lane 3 (bottom): `Governed`** — yellow bead with iron ballast ring plus a small brass governor (stem with two flyballs) riding on it; tag `Governed · clock, peak 0.70`.
  - **Clock (bottom-right of stage):** a small round mantel clock whose single hand sweeps from `12` (labelled `warm-up`) through `3` (`full stride`) to `5` (`cool-down`) across steps 1–3, 4–8, 9–12; beneath it a pencil label `clock = stride schedule`. Beside the clock a tiny tag: `early readings scaled up (bias correction)`.
  - **Own-ruler inset (small, tucked left of the clock or under the lanes):** two brass dial-knobs on a mini shelf, `dial A` and `dial B`; `dial A` has a stubby ruler marked `0.2×` and a tiny zigzag spark, `dial B` a long ruler `1.0×` and a calm line — pencil caption `its own ruler`. This carries the per-dial scaling that a one-dimensional lane cannot show.
  - **Per-lane readout tags:** at the right end of each lane, a small torn tag under the bead's current position reads e.g. `loss 6.77`; at step 12 the tags become result stamps: Plain `still rolling` (`loss 1.08`), Ballast `fast, then overshot` (`loss 1.62`), Governed `settled` (`loss 0.003`). A shared pencil counter top-left reads `step 0 / 12`.
  - **Gate & buttons:** on the left, the wooden gate with a brass latch; below the lanes, three controls: `Release gate` (primary, drawn as the gate latch lever), `One move`, `Reset`. (The gate lever is a native button, not a drag-only latch.)
  - **Initial state:** gate closed, all beads at `w = 0`, step 0, losses `8.00`, clock hand at `12`.
  - **608px:** valley 608×220 with three lanes of 64px; clock 72px sitting bottom-right inside the valley frame; inset rulers at bottom-left under lanes; buttons in one row under the stage.
  - **350px:** lanes 48px tall; clock shrinks to 52px and moves to the top-right corner; inset rulers become a two-item row under the lanes (`dial A · short ruler 0.2×`, `dial B · long ruler 1.0×`); buttons full-width row.
  - **280px:** lanes 42px tall with lane names on the left edge and loss tags pinned at each lane's right edge; clock becomes a 44px face beside the button row; inset rulers collapse to two text tags (`dial A: short ruler`, `dial B: long ruler`); buttons wrap to two rows; no horizontal scroll.
  - **Motion (no-preference):** `One move` hops the three beads one step (200ms, staggered 30ms per lane); Plain takes small hops, Ballast's hops grow, Governed's follow the clock hand (short, then longer, then easing off); the clock hand rotates smoothly per step; `Release gate` lifts the latch (160ms), plays the remaining steps at 170ms each, and lands the three result stamps with 100ms stagger. **Reduced-motion static pose:** step 0 with gate closed; `One move` updates instantly; `Release gate` jumps straight to step 12 with all trails, final readouts, clock hand at `cool-down`, and all three stamps shown.

- **Interaction:**
  - **Initial state:** `step = 0`, `open = false`, `playing = false`; live region `"Step 0 of 12. All three beads at loss 8.00."`
  - **Controls:**
    1. **`Release gate`** — primary native button; starts an automatic play from the current step to step 12 (at 170ms/step; immediately to 12 under reduced motion); disabled while playing and after step 12 (`aria-busy` during play). Label stays `Release gate`; once opened it shows a pressed/open state.
    2. **`One move`** — advances all three lanes one step; disabled at step 12 or while playing.
    3. **`Reset`** — returns to step 0, closes gate, clears trails and stamps (enabled when step > 0).
  - **State transitions:** `step` (0..12) indexes the precomputed `RACE` table; each lane's bead `w`, trail up to `step`, loss tag, and the clock hand angle (from the clock `lr` fraction: 0 at step 0 → warm-up steps 1–3 → full 3 → cool-down 5 at step 12) derive from it. Stamps appear at step 12; the Ballast lane also gets a tiny pencil note at step 8 (`best: 0.04`).
  - **Feedback / nudges:** live region per move: `"Step 1. Plain 6.77, ballast 7.22, governed 7.09."` At completion: `"Twelve steps. Plain: loss 1.08, still rolling. Ballast: loss 1.62 — fastest at step 8 (0.04), then overshot. Governed: loss 0.003, settled."` At step 1 a small hand note appears beside the lanes: `"Warm-up makes the governed bead start behind Plain — then it overtakes."` At step 8: `"Ballast hits the floor first, then sails past it."`
  - **Keyboard / tap:** three native buttons; no dragging; `Escape` not needed; all targets ≥44px.

- **Copy:**
  - *Hand line above the gate (hand face):* `Same valley, same twelve moves.`
  - *Body paragraph 1:* Ballast is momentum: a running average of recent slopes that carries the bead through flat spots and smooths jitter. The governor reads how hard each dial has been shoved and gives it its own ruler — short strides for jumpy dials, long for calm ones.
  - *Body paragraph 2:* The clock is the learning-rate schedule: warm-up opens the stride gently, then a slow cool-down eases the bead onto the floor. Ballast plus governor is the heart of Adam; the clock is set on top.
  - *Labels / arrow notes (hand face unless noted):* lane tags `Plain · step 0.08`, `Ballast · step 0.05 · ring 0.9`, `Governed · clock, peak 0.70` · `floor` · `warm-up` · `full stride` · `cool-down` · `clock = stride schedule` · `early readings scaled up (bias correction)` · `its own ruler` · `dial A · short ruler 0.2×` · `dial B · long ruler 1.0×` · `step 0 / 12` · `Release gate` · `One move` · `Reset` · stamps `still rolling`, `fast, then overshot`, `settled` · pencil footnote `toy race: hand-tuned settings`.
  - *Bridge at end of chapter (to 4.7):* Enough theory. Take the one dial from page one and run the whole loop yourself.
  - *Check copy:* see Check yourself. Prose count: 103 words (intro 18 + hand 5 + body 80); bridge and check excluded.

- **Check yourself:**
  - **Format:** Matching thread — three prop doodles on the left tied with red thread to three job slips on the right (tap-to-tie by default; drag also works).
  - **Placement:** below the three lanes and buttons, full-width two-column board on the open page (no frame); at ≤390px the columns sit 42% / 58% with the SVG thread redrawn on resize.
  - **Exact prompt:** `Tie each part to its job.`
  - **Left (props):** `Ballast ring` (iron ring doodle) · `Governor's rulers` (flyball + ruler doodle) · `Clock` (tiny clock face).
  - **Right (jobs, shuffled):** `Each dial gets its own stride size.` · `Remembers recent direction and speed.` · `Warm-up, then ease off the stride.`
  - **Answers:** Ballast ring ↔ Remembers recent direction and speed. Governor's rulers ↔ Each dial gets its own stride size. Clock ↔ Warm-up, then ease off the stride.
  - **Interaction:** tap/click a prop (pencil loop appears around it), then tap a job → a red thread draws between the two hooks (200ms); correct pairs knot tight with a mint tick on both ends; a wrong pair's thread slackens and fades (no red X) and its specific nudge appears in pencil: prop Ballast ↔ job "own stride": `"Ballast is one ring for every dial: it remembers direction. Which part measures how hard each dial has been shoved?"`; Governor ↔ "remembers direction": `"The governor measures the size of shoves, not their direction. What carries the bead through dips?"`; Clock ↔ "own stride": `"The clock changes the stride over time for every dial; the ruler differs from dial to dial."`; Ballast ↔ "warm-up": `"Warm-up is a schedule for all dials — look for the clock."`; Governor ↔ "warm-up": `"Which prop is a schedule drawn around 12, 3 and 5?"`; Clock ↔ "remembers direction": `"The clock doesn't remember slopes; it sets how big the stride is at each step."` Pressing an already-connected prop/job does nothing (locked mint).
  - **Pointer drag:** drag from a prop's small hook dot onto a job's hook dot; same match logic on release.
  - **Keyboard:** props and jobs are native buttons; Tab, Enter/Space to select and connect; `Escape` clears a selection; live region announces `"Ballast ring tied to: remembers recent direction and speed."` or the nudge; threads are always accompanied by mint ticks, so meaning never rests on colour or line alone.

- **Numbers:** Valley `V(w) = ½(w − 4)²`; start `w = 0`; 12 moves. **Plain:** `lr = 0.08`, `w ← w − 0.08(w − 4)`; losses after steps 0–12: `8.00, 6.77, 5.73, 4.85, 4.11, 3.48, 2.94, 2.49, 2.11, 1.78, 1.51, 1.28, 1.08` (final `w = 2.53`). **Ballast (momentum):** `v ← 0.9 v + g`, `w ← w − 0.05 v`, `g = w − 4`, `v₀ = 0`; losses: `8.00, 7.22, 5.88, 4.28, 2.70, 1.39, 0.49, 0.06, 0.04, 0.32, 0.77, 1.24, 1.62`; `w`: `0, 0.20, 0.57, 1.07, 1.67, 2.33, 3.01, 3.66, 4.27, 4.80, 5.24, 5.58, 5.80`; best loss `0.0365 (0.04)` at step 8, then climbs (`overshoot`). **Governed (Adam-style with clock):** `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e−8`, bias-corrected `m̂ = m/(1 − β₁ᵗ)`, `v̂ = v/(1 − β₂ᵗ)`, `w ← w − lr_t · m̂ / (√v̂ + ε)`; clock `lr_t`: steps 1–3 linear warm-up `0.233, 0.467, 0.700` (peak 0.70), steps 4–12 cosine decay `0.681, 0.626, 0.542, 0.440, 0.330, 0.228, 0.144, 0.089, 0.070` (decay to 10% of peak); `w`: `0, 0.23, 0.70, 1.39, 2.05, 2.64, 3.12, 3.49, 3.74, 3.90, 3.99, 4.04, 4.08`; losses: `8.00, 7.09, 5.45, 3.40, 1.90, 0.92, 0.38, 0.13, 0.03, 0.005, 0.000, 0.001, 0.003` (3 decimals; `0.003` at step 12). Displayed lane 2-dec losses: Plain `6.77, 5.73, 4.85, 4.11, 3.48, 2.94, 2.49, 2.11, 1.78, 1.51, 1.28, 1.08`; Ballast `7.22, 5.88, 4.28, 2.70, 1.39, 0.49, 0.06, 0.04, 0.32, 0.77, 1.24, 1.62`; Governed `7.09, 5.45, 3.40, 1.90, 0.92, 0.38, 0.13, 0.03, 0.005, 0.000, 0.001, 0.003`. Note for builder: these are hand-tuned settings for a 1-D toy valley, not a universal ranking; the per-dial ruler cannot show up in one dimension, so it lives in the two-dial inset. All verified with Python.

- **Hand-drawn details:** (1) The ballast ring is a hatched iron band clipped around the bead with a tiny luggage tag `0.9` on a string. (2) The governor is a small brass flyball doodle whose arms swing wider when recent slopes are larger; the two ruler-dials beside it are drawn at visibly different lengths (`0.2×`, `1.0×`). (3) The mantel clock has `12`, `3` and `5` labelled `warm-up`, `full stride`, `cool-down` with a curved pencil arrow around its rim. (4) Result stamps are double-ring rubber stamps with slightly broken ink (`still rolling`, `fast, then overshot`, `settled`) and carry the words, so colour is never the only signal.

- **Avoid:** Do **not** reuse the GPT-2 course's "two notebooks and a clock" copy, the hiker with two memo pads, or an AdamW parameter-sweep UI (no weight-decay/lr/β sliders). Do not claim Adam always beats momentum or that these settings are universal — the `toy race` footnote must stay visible. Do not hide that the clock is a separate learning-rate schedule: "Ballast plus governor is the heart of Adam; the clock is set on top." Do not drop bias correction from the simulation silently; the tag `early readings scaled up (bias correction)` names it. No formulas on the page — only labels; numbers live in readouts.

- **Implementation hints:** `B4Ch6Momentum.tsx`; `src/training/race.ts` exports `RACE = { plain: { w: number[13], loss: number[13] }, ballast: {...}, governed: {...}, clockLr: number[12] }` (precomputed here so the UI is pure indexing) plus `simulatePlain`, `simulateBallast`, `simulateGoverned(peak=0.7, warm=3, steps=12)` with unit tests reproducing the table. Lane geometry: one SVG, three horizontal bands; map `w ∈ [0, 6.2] → x`, `loss ∈ [0, 8] → y` inside each lane band. Beads and tags as HTML positioned over the SVG. Clock hand angle derived from step: warm-up zone starts at 12 o'clock, `full stride` at 3 o'clock, `cool-down` at 5 o'clock (interpolated linearly across steps 4–12). `Release gate` runs an interval advancing `step` to 12 (170ms); under reduced motion set `step = 12` immediately. Gapless live region strings. Matching check: state `links: Record<propId, jobId | null>`, `selected: string | null`; SVG threads drawn with `ResizeObserver`-measured hook positions; wrong pairs show the targeted nudge and do not store a link.

---

## 4.7 — Run loop · "Run the loop yourself."

- **Intro (one line, shown under the title):** One dial, two words, six loops. Everything from this book fits in a line.

- **Why this, now:** The book's closing build returns to 4.0's exact toy — the cat, `mat`, `moon`, one dial — and runs the whole loop the learner has assembled: guess (odds from `w`), measure (loss), adjust (`w ← w − 2.0 × slope`). They watch loss fall from 1.10 to 0.08 while the guess flips to `mat` and sharpens to 92%, then fill in and keep a training-loop card.

- **Main visual:** **The training bench** — open paper, no panel; a loop ring, the guess strip, a ledger and a loss stair.
  - **Guess strip (top, full width):** the torn strip `the cat sat on the ___` with two tabs `mat 33%` / `moon 67%` (each with a hatched mini-bar; leading tab bold outline + `ahead` arrow). The blank prints `moon` in marker-red with wavy underline while `moon` leads, `mat` in ink with mint underline once `mat` leads; it flips after loop 1.
  - **Loop ring (left 46%):** a hand-drawn ochre circular arrow with a visible pencil-start overlap and small eraser smudge. Three station nodes sit on it: `1 Guess` (upper left; icon: two little tabs), `2 Measure` (right; icon: slip stack), `3 Adjust` (bottom; icon: pen-blue downhill arrow with pencil label `× 2.0` and tag `learning rate = 2.0`). Around the outer edge ride six small square tick boxes (`× 6`), one per loop, each inked with a mint cross when its loop runs. In the ring's centre, a big hand-lettered `w = −0.69` (live, 2 decimals) with a small yellow bead resting on a tiny arc of hill beneath it and a pencil arrow pointing toward a tiny `trained` flag at the ring's right.
  - **Ledger & stair (right 54%):** a torn ledger strip with three stacked live readouts in big numerals: `w` (`−0.69`), `p(mat)` (`33%`, with a mini two-tab bar), `loss` (`1.10`). Right of the readouts, the **loss stair**: seven pencil bars descending left→right, one added per loop, heights from `loss / 1.10` (bar 0 shown at start; each loop's new bar hatching in ochre with its value pencilled under: `0.42, 0.23, 0.16, 0.12, 0.10, 0.08`). Under the readouts, a plain ruled slip titled `the whole loop, as arithmetic` with three hand-printed lines:
    ```
    p     = 1 / (1 + e^(−w))
    loss  = −ln p
    w     ← w − 2.0 × (p − 1)
    ```
    (the tiny pencil note `toy: two words, mat vs moon` sits in the slip's corner).
  - **Controls (under the ring, left):** three doodled buttons: `Run one loop` (primary push-button), `Run to 6`, `Reset`; a small pencil step counter `loop 0 / 6` sits on the ring's lower-left.
  - **Initial state:** loop 0; `w = −0.69`; `p(mat) 33%` / `moon 67%`; loss `1.10`; sentence `the cat sat on the moon.`; stair shows only bar 0; tick boxes empty.
  - **608px:** guess strip across top; ring ≈ 250×230 at left, ledger + stair at right; arithmetic slip under readouts; controls under ring.
  - **350px:** guess strip top; ring centered 180px tall; readouts as a 3-column row directly under the ring (`w`, `p(mat)`, `loss`); stair becomes a compact 7-bar row under readouts; arithmetic slip full-width (wraps to 3 lines); controls in one row.
  - **280px:** ring 150px tall with stations closer to the rim and `w` numeral 8px smaller; readouts in two columns (`w` and `loss` big, `p(mat)` bar full width below); arithmetic slip full-width with each line on its own row; controls stack 44px; stair sits above readouts as a 7-bar strip; keep-card (check) below full-width; no horizontal scroll.
  - **Motion (no-preference):** `Run one loop` lights the three stations in sequence (Guess 0–200ms, Measure 200–420ms, Adjust 420–700ms) with a small pencil dot travelling along the ring; the next tick box gets a mint cross; the readouts swap to their new values; a new bar drops into the stair (220ms); tabs resize (180ms); after loop 1 the sentence blank wipes from `moon` to `mat`. `Run to 6` chains loops at 280ms each (or finishes at once). `Reset` snaps back. **Reduced-motion static pose:** loop 0, all controls live; `Run one loop` applies the next row immediately (tick box and bar appear at once); `Run to 6` jumps straight to loop 6; the station highlights, stair bars, tabs and readouts all present with no travel.

- **Interaction:**
  - **Initial state:** `step = 0`, `playing = false`; live region `"Loop 0 of 6. Guess: moon 67%, mat 33%. Loss 1.10."`
  - **Controls:**
    1. **`Run one loop`** — native button; advances one loop (plays the 3-station sequence unless reduced motion, then commits the next trajectory row); disabled at step 6 or while playing.
    2. **`Run to 6`** — plays all remaining loops sequentially when motion is allowed (or jumps to step 6 when reduced motion); disabled at step 6 or while playing.
    3. **`Reset`** — returns to step 0; enabled when step > 0 and not playing.
  - **State transitions:** `step` (0..6) indexes the precomputed trajectory (7 rows). Each loop announces in the live region: e.g. `"Loop 1. Guess: mat 65% (up from 33%). Loss 0.42. Slope −0.35. Adjust: w 0.64."` The p readout shows whole percents rounded by largest remainder (`33/67, 65/35, 79/21, 85/15, 89/11, 91/9, 92/8`); loss to 2 decimals (`1.10, 0.42, 0.23, 0.16, 0.12, 0.10, 0.08`); w to 2 decimals (`−0.69, 0.64, 1.33, 1.75, 2.05, 2.27, 2.46`).
  - **Feedback / nudges:** after loop 1, a pencil note appears beside the tabs: `"Loop 1 flips the guess: mat is ahead now (65%)."` At loop 6: result stamp on the ledger `six loops: 1.10 → 0.08` and a pencil note `"Gains shrink as the slope does: the first loop dropped 0.68, the last 0.02."` (exact: 0.6752 and 0.0160). No wrong states in the main interaction.
  - **Keyboard / tap:** native buttons in DOM order; Enter/Space; step sequence interrupted safely by `Reset` (clear timers); no drag needed.

- **Copy:**
  - *Hand line above the ring (hand face):* `Guess. Measure. Adjust. Repeat.`
  - *Body paragraph 1:* Press the button and watch all three moves: read the guess from `w`, measure the surprise, then nudge `w` downhill by 2.0 times the slope. That is training.
  - *Body paragraph 2:* Six loops take the loss from 1.10 to 0.08 and the guess from `moon` 67% to `mat` 92%. Real models run this loop over billions of dials and shuffled batches of cards.
  - *Labels / arrow notes (hand face unless noted):* station names `1 Guess`, `2 Measure`, `3 Adjust` · `repeat` · `× 6` · `learning rate = 2.0` · `trained` · `w`, `p(mat)`, `loss` · `the whole loop, as arithmetic` · `toy: two words, mat vs moon` · `loop 0 / 6` · `Run one loop` · `Run to 6` · `Reset` · `six loops: 1.10 → 0.08` · stair value labels `0.42, 0.23, 0.16, 0.12, 0.10, 0.08` · strip labels `the cat sat on the ___`, `mat 33%`, `moon 67%`.
  - *Bridge at end of chapter (to Book 05):* Now the model has trained odds. It still needs a way to pick one word and write.
  - *Check copy:* see Check yourself. Prose count: 78 words (intro 14 + hand 4 + body 60); bridge and check excluded.

- **Check yourself:**
  - **Format:** Fill-in-the-blank training-loop card — the chapter's keep-card: a manila-edged card with a perforated tear-line at top, three numbered dashed blanks `1 ______ → 2 ______ → 3 ______`, the printed line `repeat until the loss stops falling`, and a word bank of five torn slips along its bottom edge: `guess`, `measure`, `adjust`, `delete`, `freeze`.
  - **Placement:** full-width below the stage (and below body copy), styled as a card worth keeping with a faint manila pocket curve behind its lower edge; at 608px it sits indented 40px left/right so it reads as an object, not a panel.
  - **Exact prompt:** `Fill the loop card. Then keep it.` Pencil hint under the title: `Tap a word slip, then tap a blank.`
  - **Answer:** `1 guess → 2 measure → 3 adjust` (with `delete` and `freeze` unused).
  - **Interaction:** word-bank slips and blanks are native buttons. Tap/click a slip to lift it (slight rotate), then tap a blank to drop it in; tapping a filled blank lifts its slip back to the bank. The two decoy slips (`delete`, `freeze`) may be dropped into a blank like any other slip, but never fit: checking with one placed triggers the `delete`/`freeze` nudge below; tapping a decoy while all blanks are full shows the small pencil note `"No blank needs that word."` Keyboard: Tab through slips and blanks; Enter/Space picks up or places; `←`/`→` move between the three blanks when one is focused. When all three blanks are filled, check after 350ms.
  - **On correct fill:** a sweeping mint pencil underline joins the three answers; the card completes with the full line `1 guess the next word · 2 measure the surprise · 3 adjust every dial downhill · repeat` and a round mint stamp `KEEP THIS CARD` (double ring, slightly smudged); a pencil line at the bottom adds `w ← w − lr × slope`; live region: `"Card complete. Guess, measure, adjust — repeat."`
  - **Gentle nudges (wrong fill):** the misplaced slip(s) lift back to the bank with a 1.5° wiggle after 400ms and a single pencil hint appears on the card: if `measure` is in slot 1 → `"Before you can measure the miss, the model has to make a guess."`; if `adjust` comes before `measure` → `"You can't nudge without first measuring how wrong the guess was."`; if `delete` or `freeze` is used → `"Nothing in the loop deletes or freezes — the dial only shifts a little."`; otherwise → `"Guess first, measure second, adjust third."` No red X, no lost slips.
  - **Reveal:** the completed card itself (text above) plus a small pencil `Start over` text button under the card that clears all three blanks along with the mint stamp and completed line (word slips return to the bank). `aria-live` polite for hints and completion.

- **Numbers:** Trajectory with `lr = 2.0`, `w₀ = −ln 2 = −0.6931`, `p = 1/(1 + e^(−w))`, `loss = −ln p`, update `w ← w − 2.0 × (p − 1)` (Python-verified):

  | loop | w (shown 2 dp) | p(mat) | p(moon) | loss (shown 2 dp) | slope p − 1 |
  | --- | --- | --- | --- | --- | --- |
  | 0 | −0.6931 (−0.69) | 0.3333 (33%) | 66.67% (67%) | 1.0986 (1.10) | −0.6667 |
  | 1 | 0.6402 (0.64) | 0.6548 (65%) | 34.52% (35%) | 0.4234 (0.42) | −0.3452 |
  | 2 | 1.3306 (1.33) | 0.7909 (79%) | 20.91% (21%) | 0.2345 (0.23) | −0.2091 |
  | 3 | 1.7487 (1.75) | 0.8518 (85%) | 14.82% (15%) | 0.1604 (0.16) | −0.1482 |
  | 4 | 2.0451 (2.05) | 0.8855 (89%) | 11.45% (11%) | 0.1217 (0.12) | −0.1145 |
  | 5 | 2.2742 (2.27) | 0.9067 (91%) | 9.33% (9%) | 0.0979 (0.10) | −0.0933 |
  | 6 | 2.4608 (2.46) | 0.9213 (92%) | 7.87% (8%) | 0.0819 (0.08) | −0.0787 |

    Displayed losses `1.10, 0.42, 0.23, 0.16, 0.12, 0.10, 0.08`; percents by largest-remainder rounding (`33/67, 65/35, 79/21, 85/15, 89/11, 91/9, 92/8` all sum to 100). First loop drop `1.0986 − 0.4234 = 0.6752 (0.68)`; last loop drop `0.0979 − 0.0819 = 0.0160 (0.02)`. Final `w = 2.4608`, matching the `trained` flag in 4.0 (`mat` 92%, loss 0.08). Prose copy rounds `0.0819` to `0.08` and `0.0979` to `0.10` as shown.

- **Hand-drawn details:** (1) The loop ring is a circular ochre pencil arrow with a visible start overlap and a small eraser smudge, drawn so the cycle visibly closes back onto Guess. (2) Six little square tick boxes ride the ring's outer edge like stations on a clock, each inked with a mint cross as its loop runs. (3) The loss stair is drawn as seven ink steps descending left→right, the newest step freshly hatched in ochre and its loss pencilled underneath. (4) The keep-card has a perforated tear-line along its top, a manila corner tucked behind it, and a round mint double-ring stamp `KEEP THIS CARD` with slightly broken ink; the rule line `w ← w − lr × slope` is added in pencil only after completion.

- **Avoid:** Do not turn the loop into a generic "Run" demo — each loop must visibly touch all three stations and change guess, loss and `w` together. Do not introduce momentum, batches or new formulas here (plain descent, `lr = 2.0` fixed). Do not reuse the GPT-2 course's training playback (no timestamped tape recorder, no real run JSON, no play/scrub slider). Do not call six loops "fully trained": the loss is still creeping down (gains shrink 0.68 → 0.02), which the copy and the pencil note acknowledge. No QuizCard, no bordered quiz panel: the fill-in card is the keep artifact.

- **Implementation hints:** `B4Ch7Loop.tsx`; import `sigmoid`, `lossFromW`, `roundPercents` from `src/training/toy.ts`; build `TRAJECTORY` at module load (`let w = -Math.LN2; for t in 0..6: push {step:t, w, p:sigmoid(w), loss:lossFromW(w), slope:sigmoid(w)-1}; w = w - 2.0*(sigmoid(w)-1)`) with a unit test asserting rounded rows match the table. Loop playback: `playing` + a `phase` state (`'guess' | 'measure' | 'adjust' | null`) driven by chained `setTimeout`s (~200–220ms each, 280ms per loop for `Run to 6`), clearing timers on Reset/unmount; `useReducedMotion()` commits the next row (or step 6) immediately. Ring as seeded rough.js circular arc + three node badges; tick boxes positioned around the circle by angle. Stair bars as simple divs with height `loss / 1.10 * 64px`. Card state: `slots: [string|null, string|null, string|null]`, `bank: string[]`; check when all filled; wrong fill returns misplaced slips to the bank after 400ms with a computed hint; correct fill sets `cardStamped = true` and renders the completed rules text. `aria-live="polite"` for loop summaries, hints and completion.
