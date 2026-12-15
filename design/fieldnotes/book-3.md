# Book 3 — The Transformer Block  (id: "block")

**Promise:** Every modern language model is built from one small, repeatable workshop: square each card's numbers, read earlier cards only, think through each card privately, and add every edit back onto a red ribbon that keeps the original page.

**Story:** The book follows one card (`spine 5`) through one pre-LN transformer block at the Bookbinder's Press. First the press squares up each card's row so the heavy rollers behave (3.1 LayerNorm), then the top shelf binds earlier cards into the current one, left only and gently scaled (3.2 causal attention), then several readers split the row into slices, bind their own notes, and the press stitches them back (3.3 multiple heads). The bottom shelf widens each card alone, gates the numbers softly, and squeezes them back (3.4 MLP); throughout, a red ribbon carries the untouched original row around both shelves so every edit is added, never swapped in (3.5 residual stream). Because every block returns the shape it was given, blocks bolt on in a row and refine the same row again and again (3.6 stacking). The final chapter locks the six stations of the pre-LN block into a letterpress chase, proofs it with one card, and leaves a compact block card to keep (3.7). Each beat answers the question the previous one leaves open: how a row is made safe to read, who may be read, how many readers, what each card does with what it gathered, what stops edits from erasing the page, and how the same small press becomes a stack.

**Visual world:** **The Bookbinder's Press** — a red-cloth (#A94835) hand-bindery on the shared Field Notes paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`), marker-red (`#C8462F`), highlight yellow (`#F6D64A`) and mint (`#BFE3C6`, confirmations only). One fixed cast: five cream token cards with tiny numbered corners — `The 1`, `binder 2`, `glued 3`, `the 4`, `spine 5` — each carrying a row of **8 ticks** (numbers); a two-shelf press frame (top shelf = **READ / attention**, bottom shelf = **THINK / MLP**); pen-blue tapered arcs = reading; a **red residual ribbon** with cream stitch dashes = the carried original row; a **yellow "+" disc** = addition; brass rollers, knobs and quoins. Across the eight chapters the world stays fixed while the station, composition, direction and dominant prop all change: front elevation of the two-shelf press (3.0), horizontal composing stick and gauge bench (3.1), 5×5 score ledger under a hinged triangular brass shutter (3.2), two reader desks with a waxed-thread stitching seam and mix roller (3.3), vertical 4×8 roller bed with a sliding squeeze comb (3.4), horizontal red-ribbon table with brass buckles (3.5), a twelve-panel accordion proof strip with a sliding brass loupe (3.6), and an iron letterpress chase with six brass station blocks (3.7). At most one bordered object per chapter (the chase in 3.7; the shutter plate is a prop, not a quiz frame). No torn-paper sentence strips, no sticky notes, no scissors, no quoted-railway or conveyor-belt furniture. Toy numbers (8-number rows, 2 heads of 4) are labelled once as illustrative, real behaviour; real GPT-2 small figures (768-wide rows, 12 heads of 64, 3,072-wide MLP, 12 blocks, 24 residual adds, ÷√64 = ÷8) are stated alongside and verified with Python.

**Real result by the end:** The learner can explain, in order and in their own words, what one pre-LN transformer block does and why each part exists — LayerNorm (centre and measure each card alone), causal multi-head attention (scale by √head width, mask the future, split into heads, stitch and mix), the MLP (expand ×4, soft gate, squeeze back, one card at a time), and the residual add (page = page + edit, same shape) — can say why blocks stack without changing shape and quote the GPT-2 small numbers above; they can assemble the six stations `[LN, Attend, +, LN, MLP, +]` in the chase, predict a jam, read the output row, and keep a one-card block diagram.

**At a glance**

| # | Tab | Title | Primary interaction | Check format (placement) |
| --- | --- | --- | --- | --- |
| 3.0 | `Hook` | "A workshop with one rule." | Hand crank with 3 detents (Read → Think → Add back) | Fill-in-the-blank brass nameplate stamp (on press + stamp tray) |
| 3.1 | `LayerNorm` | "Keep every row on a sane scale." | Two knurled dials: subtract for mean 0, divide for spread 1 | Bench inspection ticket: tap the row that passes (torn slip, lower left) |
| 3.2 | `Look left` | "Each card may only look left." | Reader-card picker + 3-notch scale lever (raw → ÷2 → weights) | Click-the-cell on a proof-slip 5×5 grid (taped slip below ledger) |
| 3.3 | `Heads` | "Several readers, one stitched note." | 3-notch fork lever (One row → Split → Stitched) + reader A/B desks | Matching thread: 4 arc patterns to 4 habits (right-margin cloth strip) |
| 3.4 | `MLP` | "Each card thinks on its own." | Squeeze-comb slider (0–100) + card tabs | Inline pick: 3 torn tickets on the bench lip (below output slip) |
| 3.5 | `Residual` | "Add an edit, keep the page." | Keep-&-add / Replace brass lever + 2 page tabs | Spot-the-bug: 3 ledger lines on a clipped slip (right edge) |
| 3.6 | `Stack` | "Same shape in, same shape out." | Sliding brass loupe along the 0–12 block proof strip | Lift-the-flap tent card (standing at strip's right end) |
| 3.7 | `Build it` | "Assemble one block, run a card." | Tap-to-place chase assembly + Pull the bar | Tap-the-station on the proofed block strip (front rail) |

---

## 3.0 — Hook · "A workshop with one rule."

- **Intro (one line, shown under the title):** Every language model repeats one small workshop. Step inside.

- **Why this, now:** Book 01 showed attention mixing meaning and Book 02 made tokens into rows of numbers; this chapter reveals where those rows actually go inside a model. One physical press and one rule carry the whole book: read, think, add back.

- **Main visual:** Front elevation of **The Bookbinder's Press** on open paper (no surrounding panel).
  - **608px:** Left: a wooden feed table with five cream cards standing in a rack, each with a tiny numbered corner — `The 1`, `binder 2`, `glued 3`, `the 4`, `spine 5` — and a small slot where `spine` sits ready to enter. Centre: a red-cloth press frame with brass corner plates, two shelves and a brass **nameplate** across the top that reads `READ → [ ? ] → ADD BACK` (the blank is the check slot, solved in "Check yourself").
    - **Top shelf — `READ`** (pencil sub-label `attention`): four brass rollers with a card-shaped gap where `spine` sits during the Read step; four tapered pen-blue arcs arch from the cards `The`, `binder`, `glued`, `the` into that gap, plus a tiny self-loop for `spine` itself; arrow note beside the shelf: `reads earlier cards only`.
    - **Bottom shelf — `THINK`** (pencil sub-label `MLP`): the card drops onto a wide bed of small brass nip rollers that flares its strip of 8 ticks wide, then pinches it back to 8 ticks on the same card; arrow note: `one card at a time`.
    - **The rule in motion:** a thin **red residual ribbon** (marker-red cloth band with cream stitch dashes) spools from a bobbin at lower left, runs beneath both shelves carrying a faint pencil copy of `spine`'s original 8 ticks (lettered on the ribbon: `original row`), and rises to meet the press output at a **yellow "+" disc** before the card lands on the right-hand delivery ledge. The delivery card shows the original ticks as pencil ghosts under fresh ink ticks.
    - Right of the press, a curly pencil bracket spans the whole frame: `one block`; beneath it a pencil note `GPT-2 small stacks 12 of these.` Under the delivery ledge a pinned shape tag: `5 × 8 → 5 × 8`.
  - **350px:** the press turns vertical: card strip on top; top shelf `READ`; bottom shelf `THINK`; the red ribbon runs down the left edge from a top-left bobbin and joins the output at the yellow "+" just above the delivery ledge; shape tag and `one block` bracket sit below the ledge; nameplate above the shelves.
  - **280px:** shelves become two stacked full-width bands labelled `READ · attention` and `THINK · MLP`; card strip is five compact chips (`1 The` … `5 spine`, wrapping to two lines if needed); ribbon is a 4px red line down the left margin joining the output at the bottom; nameplate and stamp tray go full-width; every target ≥44px; no horizontal scroll.
  - **Motion (no-preference):** a single one-pass loop plays when the press first enters view, then rests: `spine` rolls from feed table into the top shelf (260ms), arcs draw on with a 70ms stagger, the card drops to the bottom shelf, small rollers turn and the strip flares wide then pinches back (360ms), the card meets the ribbon at the yellow "+" (pulse 140ms) and lands on the delivery ledge. Hover/focus on the press pauses the loop. **Reduced-motion static pose:** `spine` seated in the top shelf with arcs fully drawn, ribbon already joined at the yellow "+", delivery card refreshed, and a pencil chevron beside the ledge reading `already run`; the crank still steps all detents with no travel.

- **Interaction:**
  - **Primary interaction — the hand crank with three detents.** A wooden press crank (red-painted grip) on the right side of the frame advances one card (`spine`) through the three beats, one detent per press. Each detent moves the crank 90° (160ms ease-out; instant under reduced motion), underlines the current beat on the nameplate, swaps the scene state and updates a pencil note chip beside the delivery ledge.
  - **Initial state:** detent 0 — `spine` at the feed slot, nameplate underline none, note chip `Crank to read.`; `aria-live` status: "spine is ready at the feed slot. Turn the crank."
  - **Controls:** (1) the crank is a native `<button>` labelled `Turn the crank`; activating it advances 0 → 1 → 2 → 3, and from detent 3 a fourth press (`Turn again ↺`) resets to detent 0. (2) A small circular-arrow tool button `Start over` resets to detent 0 from anywhere. (3) Beat labels `Read · Think · Add back` on the nameplate are a display-only progress indicator (`aria-current="step"` on the active one, not buttons).
  - **State transitions (exact note-chip text and live status):**
    - *Detent 0 → 1 (Read):* `spine` sits between the top-shelf rollers; pen-blue arcs sweep from `The`, `binder`, `glued`, `the` and itself into `spine`; earlier cards get a yellow highlighter band under their ticks. Chip: `reads: The, binder, glued, the, itself`. Live: "Read: spine gathers from earlier cards and itself. No card to its right is touched."
    - *Detent 1 → 2 (Think):* card drops to the bottom shelf, strip flares wide and pinches back to 8 ticks; earlier cards return to rest. Chip: `8 numbers → wide → 8 numbers, this card alone`. Live: "Think: spine runs through the wide bed alone. Same shape comes out."
    - *Detent 2 → 3 (Add back):* yellow "+" disc turns, ribbon's original ticks slide alongside the edited ticks, delivery card shows pencil ghost ticks under fresh ink ticks. Chip: `new row = old row + edit`. Live: "Add back: the original row is added to the edit at the plus. Nothing is replaced."
    - *Detent 3 → 0:* everything returns to the initial pose; focus stays on the crank button.
  - **Keyboard / tap:** crank and `Start over` are native buttons with the shared 2.5px dashed pen-blue focus ring; Enter/Space activate; `ArrowRight`/`ArrowDown` advance and `ArrowLeft`/`ArrowUp` step back while the crank is focused; `Home` resets. Tap fallback is pressing the crank button; no drag-to-rotate is required (a pointer drag arc may be layered over the button as decoration only). All state changes are announced through one `aria-live="polite"` status node; the ambient loop never moves focus.

- **Copy:**
  - *Intro (body font):* Every language model repeats one small workshop. Step inside.
  - *Hand line above the press:* Turn the crank. Watch one card go through.
  - *Body paragraph 1 (under the press):* One card enters, gets read by earlier cards, thinks alone in a wider bed, and leaves with its numbers edited. Nothing is replaced: a red ribbon carries the original along.
  - *Body paragraph 2:* In GPT-2 small, a card carries 768 numbers, and the press repeats 12 times.
  - *Labels and arrow notes (hand face or pencil, excluded from prose budget):* `The 1` · `binder 2` · `glued 3` · `the 4` · `spine 5` · `READ` · `attention` · `THINK` · `MLP` · `ADD BACK` · `reads earlier cards only` · `one card at a time` · `original row` (on ribbon) · `+` (on yellow disc) · `one block` · `GPT-2 small stacks 12 of these.` · `5 × 8 → 5 × 8` · `Crank to read.` · `Turn again ↺` · `Start over` · `Turn the crank` · `already run` (reduced-motion pose) · note chips as listed under Interaction.
  - *Bridge at end of chapter (to 3.1):* First, the press squares up each card's numbers before the heavy rollers.
  - *Prose count:* intro 9 + hand 8 + body 44 = **61 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Fill-in-the-blank brass nameplate stamp — the press's own nameplate carries a blank slot; three wood-handled rubber letter-stamps sit in a small tray, and tapping one presses it into the slot. Not a quiz panel, no options list.
  - **Placement:** the blank lives on the nameplate in the main visual at every width; the stamp tray sits at the delivery ledge's lower right at ≥480px and directly under the nameplate at ≤390px.
  - **Prompt (pencil, hand face, above the tray):** Which word is missing from the nameplate?
  - **Stamps (3 native buttons, each ≥44px, drawn as rubber stamps):** `THINK` · `REPLACE` · `ERASE`
  - **Answer:** `THINK`. Pressing it lands the stamp in the slot with a 120ms squash (instant under reduced motion); the nameplate reads `READ → THINK → ADD BACK` with a small mint `set` tick in its corner. Body-font feedback: "Read gathers from earlier cards. Think works on one card alone. Add back keeps what was already there."
  - **Gentle nudges (stamp depresses half-way and pops back; no state lost, no lockout):** `REPLACE` → "If the press replaced the card, nothing old would survive. Watch the red ribbon." `ERASE` → "Nothing here erases. The edit is added on top of the old numbers."
  - **Keyboard / tap:** stamps are native buttons (Enter/Space or tap, shared focus ring). After the correct stamp, focus moves to the nameplate (`tabindex="-1"`) and the reveal is announced via `aria-live="polite"`; wrong stamps stay pressable and retries are announced politely.

- **Numbers:** five cards (`The`, `binder`, `glued`, `the`, `spine`) at positions 1–5; 8 ticks/numbers per card row; shape tag `5 × 8 → 5 × 8`; crank detents 0–3 (crank turns 90° per press, 3 × 90° = 270° to delivery, reset on the fourth press); GPT-2 small: 768 numbers per row and 12 blocks (verified: `124,439,808 = 50,257×768 + 1,024×768 + 12×7,087,872 + 2×768`). The `THINK` shelf's rollers are drawn as "a wide bed" and are not counted here (the counted 32-roller bed appears in 3.4).

- **Hand-drawn details:** (1) Brass nameplate with two screws and a ruled blank slot. (2) Red ribbon looping under both shelves from a small thread bobbin, with cream stitch dashes and a pencil label `original row`. (3) Yellow "+" disc with a radial pencil glint and a tiny ribbon notch. (4) Numbered corners on all five cards plus ghost pencil ticks beneath the fresh ink ticks on the delivery card.

- **Avoid:** Don't call the block "the model" or imply one block is a whole LLM; don't draw a literal brain; don't make the ribbon look like a conveyor belt or a bypass railway (no luggage, no train, no factory chutes); don't reuse Book 01's sticky-note hook or QuizCard; don't reveal the nameplate blank before the check is solved; don't imply the card's numbers are replaced.

- **Implementation hints:** `Ch30Hook.tsx`; data module `src/block/data.ts` exporting `CARDS` (id, word, position) and `CRANK_STEPS` (`[{id:'read', label:'Read', chip:'reads: The, binder, glued, the, itself', live:'…'}, …]`). State: `detent: 0|1|2|3`, plus `hasPlayedAmbient` ref for the one-pass loop (skip entirely if `useReducedMotion()`). Render press as seeded rough.js SVG (`roughness 1.4`, fixed seeds per element) with HTML `<button>` overlays for crank and reset. Responsive: container queries at 480px (horizontal → vertical cutaway) and 380px (stacked shelf bands); all labels HTML text over the SVG so they wrap. Announce via one polite live region; beat labels use `aria-current="step"`.

---

## 3.1 — LayerNorm · "Keep every row on a sane scale."

- **Intro (one line, shown under the title):** Before the heavy rollers, each card's numbers are centred and measured.

- **Why this, now:** A raw card row can sit far from zero or stretch to any width, which makes attention's dot products and the MLP's wide bed harder to steer. LayerNorm squares each card on its own — never comparing cards — before any shelf reads it. GPT-2 does this before attention, before the MLP, and once at the very end.

- **Main visual:** **The composing stick and gauge bench** on open paper, horizontal at 608px, dominant prop = eight standing type sorts and two knurled brass dials.
  - **608px:** Left: a brass **composing stick** holds the `spine 5` card's row as 8 metal **type sorts** whose heights (in "mm", printed under each sort) are the raw numbers `1  2  3  5  6  8  9  14`. A dotted pencil line at height 6 runs behind them, flagged `mean 6`. The stick rests on a **screw bed** whose knurled brass wheel is labelled `BED · subtract` (value window beside it); turning it slides the whole bed up or down, moving all eight sorts together. Centre-right: a **gauge roller** with a second knurled wheel `GAUGE · divide by` squeezes the whole row towards a vertical brass gauge block graduated `−2 · −1 · 0 · +1 · +2`; a red needle on a round dial beside it reads the live spread (label on dial: `spread (std)`), with a clear notch marked `1.00` for the target. Above the bench hangs a taped **ledger strip** with three live value rows labelled `raw`, `centred`, `scaled`. A pencil note under the stick: `each card washed alone — neighbours not consulted`. A taped stamp block to the far right reads `GPT-2: before attention, before MLP, once at the end` with a pencil footnote `then × γ + β (learned)`.
  - **350px:** bench stacks: composing stick and sorts on top (gauge strip horizontal under the bars); the two knurled dials sit side by side beneath; ledger strip wraps into three compact rows; note and GPT-2 stamp below.
  - **280px:** 8 sorts at 14px width with 10px value labels; each dial becomes a full-width 44px-tall slider with a `−`/`+` stepper pair; ledger rows print 8 numbers in 11px body text; no horizontal scroll; bars auto-scale to the gauge window with printed numbers always visible.
  - **Motion (no-preference):** turning a dial slides the bed or squeezes the sorts smoothly (180ms); when both readings land within tolerance, the dial needles click into mint notches and a small round `squared` stamp lands (90ms). **Reduced-motion static pose:** sorts and numbers jump straight to the new values; needles, notches, stamps and all readouts are identical and always printed as text.

- **Interaction:**
  - **Primary interaction — two knurled brass dials on the composing stick.** The learner squares one card row by adjusting two physical quantities: how far the bed subtracts, and what the gauge divides by.
  - **Initial state:** `subtract = 0`, `divide = 1`; sorts show raw heights `1 2 3 5 6 8 9 14`; ledger `raw 1 2 3 5 6 8 9 14` · `centred 1 2 3 5 6 8 9 14` · `scaled 1 2 3 5 6 8 9 14`; readouts `mean 6.00 → target 0` and `spread 4.00 → target 1`; status: "Subtract with the bed until the mean reads 0. Divide with the gauge until the spread reads 1."
  - **Controls:**
    1. **`BED · subtract`** — a native range input styled as a knurled brass wheel: min 0, max 14, step 0.25, default 0. Sorts display `raw − subtract`. A brass window beside it shows `− 0.00`. Pair of small chevron stepper buttons (`−0.25` / `+0.25`, 44px) sit either side for tap convenience. Target: `subtract = 6`.
    2. **`GAUGE · divide by`** — a native range input styled as a second knurled wheel: min 0.5, max 8, step 0.25, default 1. Sorts display `(raw − subtract) ÷ divide`. Value window shows `÷ 1.00`; chevron steppers (`−0.25` / `+0.25`). Target: `divide = 4`.
    3. **`Refit`** — small circular-arrow tool button resetting both values to defaults.
  - **State transitions and exact feedback:**
    - Live readouts always update: `mean = mean(raw − subtract)`, `spread = std(raw − subtract) ÷ divide` shown to 2 decimals alongside the untouched targets `target 0` and `target 1`; each readout carries a pencil tick box that fills mint when that reading is within ±0.05 of target.
    - Partial hit (mean within ±0.05 only): readout tick inks in, status once: "Centred. Now divide until the spread reads 1."
    - Partial hit (spread within ±0.05 only): readout tick inks in, status once: "Spread is 1. Now subtract until the mean reads 0."
    - Full hit (both within ±0.05): needles click into mint notches, `squared` stamp lands, ledger's scaled row is boxed in pencil, status: "Squared: mean 0, spread 1. The press can read this card now." Status milestone fires once per entry into the hit state (not on every slider tick).
    - Moving away after a hit removes the stamp and notches without announcement (the live readouts show why).
  - **Keyboard / tap:** the two range inputs answer Arrow keys (0.25 steps), PageUp/PageDown (±2), Home/End; native steppers are buttons. Focus ring is the shared 2.5px dashed pen-blue outline. Tap fallback = native sliders plus steppers. The readouts sit in a `<dl>` linked by `aria-describedby` to both sliders; `aria-live="polite"` announces only the milestone statuses above. Under reduced motion all behaviour is identical.

- **Copy:**
  - *Intro (body font):* Before the heavy rollers, each card's numbers are centred and measured.
  - *Hand line above the bench:* Set the bed to zero. Set the gauge to one.
  - *Body paragraph 1:* A raw row can sit anywhere: mean 6, spread 4. The bed slides the whole row until its mean is 0. The gauge squeezes it until its spread is 1.
  - *Body paragraph 2:* Every card is squared on its own, so no card's numbers leak into another's. Learned scale and shift (γ, β), starting at 1 and 0, can stretch it back.
  - *Labels and arrow notes (hand face/pencil, excluded):* `spine 5` · `BED · subtract` · `GAUGE · divide by` · `mean` · `spread (std)` · `target 0` · `target 1` · `raw` · `centred` · `scaled` · `mean 6` (flag) · `−2 −1 0 +1 +2` (gauge block) · `each card washed alone — neighbours not consulted` · `GPT-2: before attention, before MLP, once at the end` · `× γ + β (learned)` · `squared` (mint stamp) · `Refit`.
  - *Bridge at end of chapter (to 3.2):* Squared rows roll into the top shelf, where attention binds earlier cards in.
  - *Prose count:* intro 11 + hand 10 + body 59 = **80 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Bench inspection ticket — a torn ledger slip tucked under the composing stick; tap the single row that passes inspection. Not a quiz card, no options list; the wrong rows stay visible for comparison.
  - **Placement:** torn slip under the composing stick at left (tilted −1.5°, one tape tab on top) at ≥480px; at ≤390px it sits directly under the ledger strip, full width.
  - **Prompt (body font on the slip):** Which row is ready for the heavy rollers? Tap it.
  - **Rows shown (three ledger lines, values only, each line a native button ≥44px tall):**
    - `A   2  2  2  2  2  2  2  2`
    - `B   −1 −1 −1 −1  1  1  1  1`
    - `C   0  0  0  0  1  1  1  1`
  - **Answer:** `B`. On tap: hematite-pencil verdict `mean 0 · spread 1` is written under the row, a mint `passes` stamp lands, and body-font feedback reads: "Mean 0, spread 1. A is flat (mean 2, spread 0); C sits at mean 0.5, spread 0.5."
  - **Gentle nudges:** `A` → "Every sort is the same height. No mean to fix, but no spread either." `C` → "Close: the numbers sit half a step off zero and half as narrow as they should be."
  - **Keyboard / tap:** each row is a native button with Enter/Space and tap; verdict is announced via `aria-live="polite"`; retries are unlimited and never marked wrong.

- **Numbers (all verified with Python):** main row `[1, 2, 3, 5, 6, 8, 9, 14]`; sum 48; mean 6; deviations `[−5, −4, −3, −1, 0, 2, 3, 8]`; variance `128 ÷ 8 = 16`; standard deviation 4; divided row `[−1.25, −1, −0.75, −0.25, 0, 0.5, 0.75, 2]` (sum 0, variance 1). Dials: subtract target 6, divide target 4, both multiples of step 0.25 inside their ranges (0–14 and 0.5–8); tolerance ±0.05. Check rows: A mean 2, std 0; B mean 0, std 1; C mean 0.5, std 0.5. GPT-2 LayerNorm: applied before attention and before the MLP in each block plus one final LN after the last block; learned per-feature scale γ (init 1) and shift β (init 0); epsilon `1e-5` guards zero variance; width 768 in GPT-2 small.

- **Hand-drawn details:** (1) Knurled brass wheels with hatch marks and a tiny rotation arrow. (2) Red dial needle with a short pencil arc showing the last few values. (3) Dotted pencil `mean 6` line with a little flag. (4) Letterpress type sorts with tiny bevel highlights, and a mint `squared` stamp drawn as a set square.

- **Avoid:** Don't call LayerNorm "normalising the sentence" — it works on each card/token separately; don't say it erases magnitude or makes numbers positive (γ and β can rescale and re-centre after); don't confuse variance with standard deviation (the dial reads spread = standard deviation); don't reuse the GPT-2 course's bar-chart-on-a-ruler with raw/normalized toggle and γ/β sliders — here the physical story is type sorts in a composing stick with two dials (subtract, divide), and γ/β appear only as a learned footnote; don't reuse 3.0's crank.

- **Implementation hints:** `Ch31LayerNorm.tsx`; pure helpers in `src/block/norm.ts`: `mean(xs)`, `std(xs)` (population, ÷ n), `normaliseRow(raw, subtract, divide)` returning `{bars, mean, std, centred, scaled, hit}` with unit tests pinning the verified values and the three check rows. State: `subtract`, `divide`, `status` (milestone string, cleared when leaving hit). Axis: draw sorts against the gauge block's −2…+2 window with gentle clamped heights and always-printed value labels so extreme dial settings never break layout. Range inputs need explicit `aria-label`s (`Bed: subtract from every number`, `Gauge: divide every number by`) and `aria-valuetext` (`subtract 6 of 14`). Reduced motion needs no code path beyond skipping transitions.

---

## 3.2 — Look left · "Each card may only look left."

- **Intro (one line, shown under the title):** The top shelf binds earlier cards into the current one. Future cards stay shuttered.

- **Why this, now:** Book 01 built the intuition of attention; a real block needs two exact rules on top of it: divide scores by the square root of the head width, and mask every future position before softmax so weights still sum to 1. This is also the first shelf of the pre-LN block the learner assembles in 3.7.

- **Main visual:** **The binding station — 5-card rail above a shuttered 5×5 score ledger**, horizontal at 608px, dominant prop = the hinged triangular brass shutter.
  - **608px:** Top: the five cards on a brass rail, left to right `The 1`, `binder 2`, `glued 3`, `the 4`, `spine 5`; the active reader card wears a yellow highlighter band and a tiny pencil flag `reader`. Tapered pen-blue arcs run above the cards into the reader from each allowed source (arc stroke `1 + 4 × weight` px at the weights notch; self-read is a small loop on the card's top-right corner). Below left: the **5×5 score ledger** — rows 1–5 down the left are readers (with tiny card words), columns 1–5 along the top are sources (card numbers and words in 10px); open cells in the lower triangle and diagonal are cream squares holding scores; the 10 future cells (column > row) are covered by a hinged **brass shutter plate** drawn as a right triangle (right angle at top-right), shaded with diagonal pencil hatching, lettered along its hypotenuse `not written yet`, with two small brass hinges on the top edge. The active row is marked by a yellow highlighter band across its open cells and a pencil pointer at the left. Right of the ledger: a three-notch brass **scale lever** labelled `÷ √4` with notch labels `raw` · `÷ 2` · `weights`; beneath it a small brass stamp: `GPT-2 small: 64-wide head, ÷ √64 = ÷ 8`. When the notch is `weights`, each open cell shows its 3-decimal weight with a tiny weight bar under the number (`3 + 30 × weight` px) and a mint seal below the row reads `Σ = 1.000`. Pencil notes: above the ledger `one head: 4 numbers here, 64 in GPT-2`; top-right corner `LN already washed these rows (3.1)`; a short red ribbon tag pinned at right `edit → +`; bottom-left pencil caption `illustrative scores, real behaviour`.
  - **350px:** cards become five compact chips (number + word) in one row or two short rows; the ledger sits below at 5×44px cells with 22px row labels; the lever becomes a horizontal 3-notch brass lever directly beneath the ledger; GPT-2 stamp and notes below.
  - **280px:** cards are compact `1 The` … `5 spine` chips; grid cells 40×40px (5×40 + 24px label column = 224px); numbers 11px; shutter triangle kept; lever becomes a 3-stop button group (`raw` / `÷ 2` / `weights`, 44px tall); the active row's five weights are also printed as a one-line text strip beneath the grid so nothing relies on bar thickness; no horizontal scroll.
  - **Motion (no-preference):** picking a reader slides the highlighter band to its row (160ms) and redraws arcs with a 60ms stagger; moving the lever flips numbers through a tiny `/2` gauge (140ms) at `÷ 2`, and at `weights` stubby weight bars grow in with a 45ms stagger while the Σ seal stamps (80ms). **Reduced-motion static pose:** band, arcs, numbers, bars and seal swap instantly; all values are printed.

- **Interaction:**
  - **Primary interaction — reader-card picker + three-notch scale lever.** Pick which card is reading (row 1–5) and pull the lever through `raw → ÷ 2 → weights` to watch scores become masked, scaled, and finally softened into weights.
  - **Initial state:** reader = `spine` (row 5), lever = `weights`. Row 5 open cells read `0.012  0.032  0.636  0.086  0.234` with bars, arcs weighted, mint seal `Σ = 1.000`; status: "spine reads row 5: glued takes 0.636 of its attention."
  - **Controls:**
    1. **Five reader cards** as native buttons in a roving-tabindex group (`role="radiogroup"`, `aria-checked` on the active card; ArrowLeft/ArrowRight move and select, Home/End jump, Enter/Space select; tap selects). Each card's accessible name includes its word, e.g. `Reader card 5, spine`.
    2. **Scale lever** as a native button cycling `raw → ÷ 2 → weights → raw` (Enter/Space or tap); `ArrowLeft`/`ArrowRight` step notches while focused. Its visible label is the current notch (`raw`, `÷ 2`, `weights`), and its accessible name is `Scale lever: current notch raw, half, weights`.
  - **Row data (exact, see Numbers):** each reader row shows only its open cells; the shutter never moves. Displays at each notch:
    - `raw`: row 5 `2 · 4 · 10 · 6 · 8` (row 3 `2 · 8 · 6`, etc.).
    - `÷ 2`: row 5 `1 · 2 · 5 · 3 · 4` (row 4 `0.5 · 2.5 · 3.5 · 1.5`, row 3 `1 · 4 · 3`, row 2 `2 · 3`, row 1 `1`).
    - `weights`: row 1 `1.000`; row 2 `0.269 · 0.731`; row 3 `0.035 · 0.705 · 0.260`; row 4 `0.032 · 0.237 · 0.644 · 0.087`; row 5 `0.012 · 0.032 · 0.636 · 0.086 · 0.234`. (Rounded by largest remainder so each displayed row sums to exactly 1.000.)
  - **Feedback / live statuses:** selecting a reader announces its current notch reading, e.g. at `weights`: "Reader 3, glued: binder takes 0.705, glued 0.260, The 0.035." (exact row values above; column order is always `The`, `binder`, `glued`, `the`, `spine`). Lever notch changes at reader `spine`: `raw` → "Raw dot-product scores for spine: 2, 4, 10, 6, 8."; `÷ 2` → "Scaled by 1/√4: scores halved, so the softmax stays gentle."; `weights` → "Weights: positive, and the row adds to 1.000." At reader `The` (row 1): "Only one cell is open, so The takes all the weight, 1.000."
  - **Keyboard / tap:** every control is a native button; shared dashed focus ring; no hover-only affordance; live updates go through one `aria-live="polite"` status node.

- **Copy:**
  - *Intro (body font):* The top shelf binds earlier cards into the current one. Future cards stay shuttered.
  - *Hand line above the cards:* Pick a reader. Then pull the scale lever.
  - *Body paragraph 1:* Book 01 built the mix: queries, keys, scores, weights, a blend of values. A block adds two rules. First, divide every score by the square root of the head width so the odds stay gentle.
  - *Body paragraph 2:* Second, shutter every cell to the reader's right. Future cards are not written yet, so their weight is zero.
  - *Labels and arrow notes (hand face/pencil, excluded):* `reader` · `not written yet` · `raw` · `÷ 2` · `weights` · `÷ √4` · `Σ = 1.000` · `one head: 4 numbers here, 64 in GPT-2` · `GPT-2 small: 64-wide head, ÷ √64 = ÷ 8` · `LN already washed these rows (3.1)` · `edit → +` · `illustrative scores, real behaviour` · card labels `The 1` … `spine 5`.
  - *Bridge at end of chapter (to 3.3):* One reader only takes one view. The press has room for more.
  - *Prose count:* intro 14 + hand 8 + body 54 = **76 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Click-the-cell on a taped proof-slip grid — a second, pencil-drawn 5×5 grid on a torn slip; the learner taps every cell a named reader may never see.
  - **Placement:** taped proof slip below the main ledger at ≥480px (mini grid at the slip's left, prompt at its right); at ≤390px it sits full width beneath the lever with the mini grid above the prompt.
  - **Prompt:** Card 3 ("glued") is reading. Tap every cell it may never see.
  - **Grid:** 5×5 cells, each a native button; columns 1–5 left to right, rows 1–5 top to bottom; row and column headers drawn in pencil. **Answer:** row 3, columns 4 and 5 (two cells). Correct taps get a pencil cross-hatch and a tiny brass shutter rivet and stay marked until both are found.
  - **Feedback:** once both cells are marked, a mint `shuttered` stamp lands and body-font text reads: "Cards 4 and 5 come after 'glued', so their cells are covered. Row 3 keeps 3 open cells — and its weights still add to 1."
  - **Gentle nudges:** tapping an open cell in row 3 → "Cards 1–3 are fair game, including 'glued' itself." tapping any cell outside row 3 → "Stay on row 3 — the reader is 'glued'."
  - **Keyboard / tap:** the 25 cells form one roving-tabindex grid (`aria-label="row 3, column 4, glued reading the"`); Arrow keys move focus, Enter/Space marks a cell, Home/End jump along a row; `aria-live="polite"` announces each mark and the final reveal; retries are free and nothing locks out.

- **Numbers (all verified with Python):** causal raw score matrix (lower triangle + diagonal, rows 1–5 as readers; illustrative):
  - Row 1 (`The`): `2` → ÷2 `1` → weights `1.000`
  - Row 2 (`binder`): `4 · 6` → ÷2 `2 · 3` → `0.269 · 0.731`
  - Row 3 (`glued`): `2 · 8 · 6` → ÷2 `1 · 4 · 3` → `0.035 · 0.705 · 0.260`
  - Row 4 (`the`): `1 · 5 · 7 · 3` → ÷2 `0.5 · 2.5 · 3.5 · 1.5` → `0.032 · 0.237 · 0.644 · 0.087`
  - Row 5 (`spine`): `2 · 4 · 10 · 6 · 8` → ÷2 `1 · 2 · 5 · 3 · 4` → `0.012 · 0.032 · 0.636 · 0.086 · 0.234`
  - Display rounding uses largest-remainder so each printed row sums to 1.000 (exact sums 1.0). Open cells per row: 1, 2, 3, 4, 5 → **15 open, 10 shuttered, 25 total**. Toy head width 4 → √4 = 2; GPT-2 small head width 64 → √64 = 8 (12 heads × 64 = 768). Masking happens before softmax (future scores treated as −∞ → weight 0); every row still sums to 1. Weight-bar width `3 + 30 × weight` px; arc stroke `1 + 4 × weight` px.

- **Hand-drawn details:** (1) Hinged triangular brass shutter with two riveted hinges and diagonal pencil hatching, hypotenuse lettered `not written yet`. (2) A tiny brass drum lever with three notches on a quarter-arc, labelled `÷ √4`. (3) Yellow highlighter band across the active row plus a small pencil pointer at its left edge. (4) Mint wax-seal circle under the row lettered `Σ = 1.000`; tiny card-word headers above the columns.

- **Avoid:** Don't re-teach queries, keys or values from scratch — one recap sentence only; don't say future cards "don't exist" (they are present in the input, but the mask gives them score −∞ and weight 0); don't show any row whose weights don't sum to 1; don't use Book 01's spotlight hover or sharpness slider, or its head switcher; don't use the GPT-2 course's folding screen, theatre blinds or `-1e10` code details — this is the bookbinder's shutter and a visual scale lever; keep scores labelled illustrative.

- **Implementation hints:** `Ch32Causal.tsx`; pure module `src/block/attention.ts`: `softmax(xs)`, `scaleRow(raw, headDim)`, `rowWeights(raw)` and `DISPLAY_WEIGHTS` computed once with largest-remainder rounding (unit tests assert each displayed row sums to 1.000 and totals 15 open / 10 hidden). Data: `RAW_ROWS = [[2],[4,6],[2,8,6],[1,5,7,3],[2,4,10,6,8]]`. State: `reader` (1–5, default 5), `notch` (`'raw' | 'half' | 'weights'`, default `'weights'`). Shutter is one seeded rough.js triangular path in the grid's background layer, `aria-hidden`; cells are HTML `<div>`/text, not buttons, in the main ledger (the check grid owns the 25 buttons). Check state: `found: Set<"3-4" | "3-5">`, `nudge: string | null`, `solved: boolean`. At ≤390px the check grid uses CSS grid `repeat(5, minmax(40px, 1fr))` with row labels in the first column.

---

## 3.3 — Heads · "Several readers, one stitched note."

- **Intro (one line, shown under the title):** Split each row into slices. Several readers bind their own notes, then the press stitches them back.

- **Why this, now:** One attention pattern can only average one way at a time. Real blocks split each card row into slices, run several causal attention heads in parallel — each on its own slice, over the same cards — then concatenate their notes and pass them through one learned mix. This is multi-head attention, and it is still the top shelf of the same pre-LN block.

- **Main visual:** **The two reader desks and the stitching seam** on open paper; horizontal at 608px, dominant prop = waxed linen thread and two desks (solid vs dashed arcs).
  - **608px:** Left: `spine 5`'s 8-tick strip enters a brass **signature fork** (a binder's sewing-frame divider) and splits into two 4-tick slips side by side, tagged `numbers 1–4` and `numbers 5–8`. Middle: two reader desks side by side:
    - `Reader A · head 1` — a tiny 5-card arc strip drawn with **solid** pen-blue arcs: `binder → glued` and `glued → spine` (glued reads binder, spine reads glued); beneath it a 4-tick note slip with values `0.2  −0.4  0.9  0.1`.
    - `Reader B · head 2` — a tiny 5-card arc strip drawn with **dashed** pen-blue arcs: `The → binder`, `binder → glued`, `glued → the`, `the → spine` (each card reads the one before it); note slip `−0.3  0.5  0.1  0.8`.
    - Pencil note across both desks: `each reader sees 4 numbers, not 8`.
    Right: the **stitching seam**: the two 4-tick slips meet edge to edge; a waxed linen thread (dark ink thread with tiny highlights — deliberately not red) sews **7 stitch marks** across the seam; label beneath: `4 + 4 = 8, in order (A then B)`. The stitched 8-tick strip rolls through a single knurled brass **mix roller** labelled `output mix (learned)` with a small pencil tag `W_O`; out emerges `spine 5`'s 8-tick attention edit with a red ribbon tag pinned at right: `edit → +`. Margin pencil notes: `same causal rule in every head (3.2)` (top left) and `GPT-2 small: 768 = 12 heads × 64` with `each head reads its own slice` beneath it (bottom right); second pencil note under the roller: `the mix trades readers' notes — learned, not hand-wired`.
  - **350px:** input strip on top; the two reader desks side by side (each about 158px wide) with their arc strips and 4-tick slips; stitching seam as a horizontal bar beneath; mix roller and output strip below; GPT-2 note at the bottom.
  - **280px:** reader desks stack vertically as two full-width rows (`Reader A · head 1` with solid arcs and its 4 ticks, then `Reader B · head 2` with dashed arcs and its 4 ticks); the seam becomes a horizontal stitch line labelled `4 + 4 = 8`; mix roller is a full-width bar; no horizontal scroll; all targets ≥44px.
  - **Motion (no-preference):** at `Split`, the two 4-tick slips peel apart from the fork (200ms); at `Stitched`, they slide together edge to edge, seven stitch dashes sew in sequence (40ms each), the mix roller turns (240ms), and the output ticks draw on (120ms). **Reduced-motion static pose:** all three lever states swap instantly with stitches, ticks and labels fully drawn; the ambient pass never replays.

- **Interaction:**
  - **Primary interaction — three-notch fork lever + two reader desks.** The learner pulls the fork lever through `One row → Split → Stitched` and, while split, switches between Reader A and Reader B to see each reader's own arcs and note.
  - **Initial state:** lever = `Split`, reader in focus = `A`. The fork is open, two 4-tick slips sit under the desks, Reader A's solid arcs are highlighted and its slip carries a pencil flag `this reader's note`; status: "Reader A takes numbers 1–4 and binds doer to action (solid arcs)."
  - **Controls:**
    1. **Fork lever** — a native button cycling `One row → Split → Stitched → One row` (Enter/Space or tap); `ArrowLeft`/`ArrowRight` step notches while focused; visible label names the current notch.
    2. **Reader desks** — two native toggle buttons (`Reader A`, `Reader B`) in a roving group; active only meaningfully in `Split` (in `One row` both are dimmed display; in `Stitched` both arc styles show together and the desk buttons stay enabled but switching only highlights which note's pencil label shows). ArrowLeft/ArrowRight move between desks; Enter/Space selects; tap selects.
  - **State transitions and exact feedback:**
    - *`One row`* (from anywhere): single 8-tick strip before the fork, no arcs, desks shown collapsed with a pencil note `not split yet`; status: "One 8-tick row. Nothing split yet."
    - *`Split` + Reader A:* fork opens, A's solid arcs (`binder → glued`, `glued → spine`) highlighted, B's dashed arcs dimmed to pencil; A's slip flagged. Status: "Reader A takes numbers 1–4 and binds doer to action (solid arcs)."
    - *`Split` + Reader B:* B's dashed arcs (`The → binder`, `binder → glued`, `glued → the`, `the → spine`) highlight, A's dimmed; B's slip flagged. Status: "Reader B takes numbers 5–8 and binds each card to the one before (dashed arcs)."
    - *`Stitched`:* both arc styles show on the mini card row (solid and dashed, never colour alone); slips slide together, 7 stitches sew, mix roller turns, output strip appears with mint tag `same shape`; status: "Stitched 4 + 4 = 8, then mixed. Same shape as we started."
  - **Keyboard / tap:** lever and desks are native buttons with the shared dashed focus ring; no drag; one `aria-live="polite"` node announces every lever/desk change. Under reduced motion the state changes are identical, only instant.

- **Copy:**
  - *Intro (body font):* Split each row into slices. Several readers bind their own notes, then the press stitches them back.
  - *Hand line above the desks:* Split the row. Let two readers work. Stitch and mix.
  - *Body paragraph 1:* One reader gives one pattern. So the top shelf divides each 8-number row into two slices of 4. Reader A and Reader B each run their own causal attention on the same cards and write a 4-number note.
  - *Body paragraph 2:* The press stitches the notes in order (4 + 4 = 8) and passes them through one learned mix. GPT-2 small runs 12 heads of 64 numbers each.
  - *Labels and arrow notes (hand face/pencil, excluded):* `Reader A · head 1` · `Reader B · head 2` · `solid arcs: Reader A` · `dashed arcs: Reader B` · `numbers 1–4` · `numbers 5–8` · `each reader sees 4 numbers, not 8` · `4 + 4 = 8, in order (A then B)` · `output mix (learned)` · `W_O` · `edit → +` · `same causal rule in every head (3.2)` · `GPT-2 small: 768 = 12 heads × 64` · `each head reads its own slice` · `the mix trades readers' notes — learned, not hand-wired` · lever notches `One row` · `Split` · `Stitched` · `not split yet` · `this reader's note` · `same shape` (mint tag) · `illustrative numbers`.
  - *Bridge at end of chapter (to 3.4):* Attention has gathered. The bottom shelf now thinks each card through alone.
  - *Prose count:* intro 17 + hand 10 + body 66 = **93 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Matching thread — four reader-pattern slips on the left and four cloth habit tags on the right; tap a slip, then a tag, and a waxed thread draws across to tie them. No quiz panel; matched pairs stay tied with brass eyelets.
  - **Placement:** a taped cloth strip at the right margin at ≥608px (two columns: slips left, tags right, SVG thread layer between); at 390–607px it drops below the bench full width with slips in a 2×2 grid and tags listed under, thread curves still drawn; at ≤389px same stacked layout, tags as full-width 44px buttons.
  - **Prompt (hand face on the cloth header):** Tie each reader's arcs to the habit they follow.
  - **Pattern slips (4 mini 5-card arc diagrams, native buttons; mini cards 1–5 named in aria-label):**
    - `P1` — arcs `The → The`, `binder → binder`, `glued → glued`, `the → the`, `spine → spine` → **Each card to itself**
    - `P2` — arcs `The → binder`, `binder → glued`, `glued → the`, `the → spine` → **Previous card**
    - `P3` — arcs `binder → glued`, `glued → spine` → **Doer and action**
    - `P4` — arcs `The → binder`, `The → glued`, `The → the`, `The → spine` → **The first card**
  - **Habit tags (shuffled visual order):** `Previous card` · `The first card` · `Each card to itself` · `Doer and action`
  - **Mechanics and feedback:** selecting a slip lifts it with a yellow band and announces "Slip chosen. Pick its habit tag."; selecting a tag attempts the match. Correct: a waxed thread draws from slip to tag (200ms; instant under reduced motion), a brass eyelet locks both, and status says "Tied: Previous card." (habit substituted). Wrong: the thread snaps back with a small pencil wobble and a gentle nudge specific to the chosen slip:
    - `P1` → "Look where each arc ends: right back on the same card."
    - `P2` → "These arcs only reach one card back. Try the simpler habit."
    - `P3` → "Follow the chain from 'binder' through 'glued' to 'spine'."
    - `P4` → "Every thread runs to card 1, 'The'."
  - **Completion:** all four tied → mint `stitched` stamp on the cloth header and body line: "Four readers, four habits. Each head sees the same cards through its own slice."
  - **Keyboard / tap:** slips and tags are native buttons (Enter/Space or tap, shared focus ring); after a correct tie, focus moves to the next unmatched slip (or the cloth header, `tabindex="-1"`, when done); a small `Unpick` tool button resets all ties; announcements via `aria-live="polite"`; no wrong state is ever recorded.

- **Numbers (verified with Python):** toy row width 8 = 2 heads × 4 (disjoint slices covering all 8: 4 + 4 = 8); illustrative note slips A `[0.2, −0.4, 0.9, 0.1]` and B `[−0.3, 0.5, 0.1, 0.8]` concatenated in order A then B → `[0.2, −0.4, 0.9, 0.1, −0.3, 0.5, 0.1, 0.8]`; 7 stitch marks span the 4 + 4 seam. GPT-2 small: 768 = 12 heads × 64 (verified); attention parameters per block: `c_attn` 768→2304 with bias 1,771,776 + `c_proj` 768→768 with bias 590,592 = 2,362,368; whole block 7,087,872. Pattern slips: each defined over the same 5 cards (`The`, `binder`, `glued`, `the`, `spine`), all causal (sources at or left of the reader).

- **Hand-drawn details:** (1) A wooden spool of waxed linen thread with a bent needle stuck in it, sitting on the seam's corner. (2) Solid vs dashed pen-blue arcs (line style carries the distinction, never colour alone). (3) Small brass eyelets on matched slip–tag pairs. (4) Knurled mix roller with a tiny pencil tag `W_O`; torn edge on both note slips.

- **Avoid:** Don't imply each head receives a full copy of the row — heads split disjoint slices; don't claim any head "is the pronoun head" in real models (patterns here are illustrative; trained heads vary and are an active research area); don't reuse Book 01's head-switcher on the full sentence or the GPT-2 course's four coloured lamps / lanes merging; don't drop the stitching order or the learned output mix (concatenate, then mix); don't re-explain scaling or masking beyond the pointer to 3.2; don't make the thread red (red is reserved for the residual ribbon).

- **Implementation hints:** `Ch33Heads.tsx`; pure helpers `src/block/heads.ts`: `splitRow(row, 2)` → `[[4],[4]]`, `stitch(notes)` → concatenation, and pattern data for desks and check (`PATTERNS = { P1: {...}, P2: {...}, P3: {...}, P4: {...} }` with `habit` keys). State: `stage: 'one' | 'split' | 'stitched'` (default `'split'`), `reader: 'A' | 'B'` (default `'A'`); check state: `pickedSlip`, `matched: Record<PatternId, HabitId>`, `nudge`. Render threads in an absolutely positioned SVG layer over the button grid (`aria-hidden`), with coordinates from `getBoundingClientRect` or fixed grid anchor points (recompute on resize). At 280px the reader desks stack; use CSS grid with `grid-template-columns: 1fr` under a 420px container query. Never animate ambient thread movement under reduced motion.

---

## 3.4 — MLP · "Each card thinks on its own."

- **Intro (one line, shown under the title):** Attention gathered from other cards. Now every card gets a private turn in a wider bed.

- **Why this, now:** The top shelf gathered context by mixing cards; the bottom shelf deepens each card by itself. It lifts the row four times wider, passes it through a soft nonlinear gate (GELU in GPT-2), then squeezes it back to the original width. Without the nonlinear gate, the shelf would be a fixed linear stretch applied to each card.

- **Main visual:** **The wide roller bed and squeeze comb** on open paper; **vertical** flow at 608px (deliberately unlike the horizontal benches of 3.1–3.3), dominant prop = the 4×8 bed of brass rollers and the sliding comb.
  - **608px:** Top: card `spine 5` enters a narrow slot carrying an 8-tick strip (shape tag `8`). A fan of 32 fine pencil streams opens from the 8 ticks into a **bed of 32 brass rollers** arranged in **4 rows of 8** (roller circle r = 7px with a centre pin and a small shadow); each column of 4 rollers belongs to one incoming tick. Below the rollers runs a **gate rail** of 32 little brass vanes, one per roller: open rollers stand with a raised pin and a tiny `+` mark with a yellow disc behind, half-open vanes carry a diagonal hatch tick, damped ones show a dark slot bar (state is always marked by shape/tick, never colour alone). Label on the rail: `soft gate (GELU) — turns some up, damps others`. At the right, a taped slip shows a small sketched GELU curve with three pencil dots (one bright positive, one near zero, one damped negative) and the note `GPT-2 uses GELU`. Below the gate rail: the **squeeze comb** — a brass bar with 8 downward teeth and a wooden handle — slides down two vertical rails (primary control is a native range input beside the right rail, labelled `squeeze`); at rest it hovers wide; pulled down it gathers the 32 streams into 8 output teeth. Beneath the comb, an output slip `spine 5 · new note` holds 8 fresh ticks with values under them; a small brass shim covers the output until the comb reaches 100%, lettered `squeeze to see`. Shape tag on the right: `8 → 32 → 8`; stamp block beside it: `GPT-2 small: 768 → 3,072 → 768` with a chalk `×4`. Left margin: pencil ghost cards `glued 3` and `the 4`, each with an identical miniature bed, and an arrow note `same bed, same weights, one card at a time`; below it `downstairs: think alone · upstairs: gather from others`.
  - **350px:** vertical flow kept; rollers 22px diameter in 4 rows of 8 (~176px bed); comb control becomes a horizontal slider directly beneath the output slip's shim; GELU slip shrinks to a 72px card next to the `×4` stamp; card tabs sit above the input slot.
  - **280px:** rollers 16px dots in 4 rows of 8 (128px); gate rail 32 tiny pins; comb is a full-width 44px slider; card tabs are three 44px chips (`spine`, `glued`, `the`); output values printed under the ticks in 11px body text; no horizontal scroll.
  - **Motion (no-preference):** first time the bed scrolls into view (or after `Replay`), the 8 streams fan into 32 rollers (240ms stagger), vanes settle from upright to their open/half/damped poses (120ms), and the comb waits at 0. Dragging the comb moves handle and teeth 1:1 with the slider; as it passes 60%, 32 streams converge into the 8 teeth; at 100% the comb locks with a small click, the shim slides aside (160ms), output ticks rise (140ms) and a mint tag `returned to 8` stamps (80ms). **Reduced-motion static pose:** fan, vanes and shim are already settled; comb scrubbing still updates streams and output instantly with no travel or stagger.

- **Interaction:**
  - **Primary interaction — squeeze-comb slider + card tabs.** Pick which card runs through the bed, then pull the squeeze comb down to gather 32 wide numbers back into 8.
  - **Initial state:** card = `spine`, comb = 0 (`wide`), output covered by the `squeeze to see` shim, 32 rollers and gate vanes showing `spine`'s pattern; status: "spine at the bed: 32 wide numbers — 14 turned up, 12 half, 6 damped. Pull the comb to gather them into 8."
  - **Controls:**
    1. **Squeeze comb** — native range input (`aria-label="Squeeze comb: gather 32 wide numbers into 8"`), min 0, max 100, step 5, default 0. Vertical at ≥480px (styled as the comb's brass handle on its rail; ensure `aria-orientation="vertical"` and keyboard ArrowUp/Down adjust by 5, PageUp/Down by 25, Home/End to ends), horizontal below 480px. `aria-valuetext`: `wide, 0%` at 0, `squeezing, 65%` mid, `returned to 8, 100%` at 100.
    2. **Card tabs** — `spine`, `glued`, `the` as native buttons in a roving group (`role="radiogroup"`, `aria-checked`; ArrowLeft/ArrowRight move, Enter/Space or tap select). Default `spine`.
    3. **`Replay`** — small circular-arrow tool button that re-runs the fan-and-settle animation (instant pose under reduced motion); no state lost.
  - **State transitions and exact feedback:**
    - *Comb 0–95:* shim stays over the output; streams shorten/converge in proportion to comb value; no announcement (the slider value is read natively).
    - *Comb reaches 100:* comb locks, shim slides off, output slip shows the selected card's 8 tick values, mint tag `returned to 8` lands, status once: "spine returns 8 numbers. Same bed, same weights; glued and the each get their own numbers." If the user then moves the comb below 100, the shim returns and the tag clears silently.
    - *Card switch while comb = 100:* gate vanes and output values swap directly (140ms cross-fade; instant reduced motion); status: "glued at the bed: 32 wide numbers — 11 turned up, 13 half, 8 damped." (counts computed from the data below). Card switch below 100 keeps the comb position and swaps the gate pattern only; status gives the same count line for that card.
  - **Keyboard / tap:** native range input and native buttons throughout; shared dashed focus ring; tap fallback is the slider itself (plus card chips, ≥44px); all core information (roller states) is also conveyed by pin/tick/slot marks and summarised in the status line; one `aria-live="polite"` node, debounced so rapid comb movement does not spam.

- **Copy:**
  - *Intro (body font):* Attention gathered from other cards. Now every card gets a private turn in a wider bed.
  - *Hand line above the bed:* Pull the comb. Watch 8 numbers widen, soften, and come back.
  - *Body paragraph 1:* The bottom shelf is the MLP. For each card alone, it lifts the 8 numbers to 32, lets a soft gate turn some up and damp others, then squeezes back to 8. Same bed and weights for every card; only the numbers differ.
  - *Body paragraph 2:* The gate bends the numbers along a curve instead of a straight stretch, so the shelf can pick out patterns. GPT-2's gate is called GELU.
  - *Labels and arrow notes (hand face/pencil, excluded):* `spine 5` · `glued 3` · `the 4` · `8 → 32 → 8` · `×4` · `soft gate (GELU) — turns some up, damps others` · `GPT-2 uses GELU` · `squeeze comb (32 → 8, learned)` · `squeeze to see` (shim) · `returned to 8` (mint tag) · `GPT-2 small: 768 → 3,072 → 768` · `same bed, same weights, one card at a time` · `downstairs: think alone · upstairs: gather from others` · `new note` · `squeeze` (slider label) · `Replay` · `illustrative numbers`.
  - *Bridge at end of chapter (to 3.5):* Gathering and thinking are both edits. Next, see how the press keeps the old page.
  - *Prose count:* intro 16 + hand 11 + body 68 = **95 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Inline pick — three torn tickets fanned on the stone bench lip under the output slip; the learner taps one ticket (no quiz panel, no radio list). Correct ticket gets a mint eyelet punch.
  - **Placement:** directly under the output slip at 608px (three tickets rotated −2°, +1°, −1° with torn top edges, each ≥44px tall); at ≤390px the tickets sit beneath the horizontal comb slider, stacked as full-width strips.
  - **Prompt (body font on a pencil line above the tickets):** One card's input row changes. Inside the MLP, whose output changes?
  - **Tickets (3 native buttons):** `Only that card` · `All five cards` · `No card`
  - **Answer:** `Only that card`. On tap: mint eyelet punch in the ticket corner, body-font reveal: "The MLP sees one card at a time. Its weights are shared across cards; its numbers are not."
  - **Gentle nudges:** `All five cards` → "Mixing cards is attention's job, upstairs. The MLP never sees a neighbour's row." `No card` → "The bed reshapes the card that enters it. Change its numbers and its 8 outputs change."
  - **Keyboard / tap:** three native buttons (Enter/Space or tap, shared focus ring); `aria-live="polite"` announces the reveal; wrong tickets stay tappable; no penalty state.

- **Numbers (verified with Python):** toy widths 8 → 32 → 8 with expand factor 4 (4 rows × 8 = 32 rollers); GPT-2 small MLP 768 → 3,072 → 768, and 3,072 = 4 × 768; MLP parameters per GPT-2 small block: `c_fc` 768×3,072 + 3,072 bias = 2,362,368, `c_proj` 3,072×768 + 768 bias = 2,360,064, total 4,722,432. GELU (tanh approximation, as used in GPT-2): GELU(−1) ≈ −0.159, GELU(0) = 0, GELU(1) ≈ 0.841, minimum ≈ −0.17 near x ≈ −0.75. Card gate patterns (32 characters, `2` = turned up/open, `1` = half, `0` = damped; verified counts in brackets) and output tick values (illustrative, fixed):
  - `spine`: `02120221212111121021012212202201` (14 / 12 / 6) → `[2, −1, 3, 1, 0, 4, −2, 2]`
  - `glued`: `21120120101220111020012022122111` (11 / 13 / 8) → `[1, 2, −1, 3, 1, −1, 2, 0]`
  - `the`: `10000102102120112102011121221110` (8 / 14 / 10) → `[−1, 1, 2, 0, −2, 3, 1, 1]`
  - Param strings sum to 32 characters each; output rows sum to 8 values each.

- **Hand-drawn details:** (1) 32 brass rollers as little circles with centre pins and pencil drop-shadows, each with its vane mark. (2) Taped GELU slip with a hand-sketched S-curve and three pencil dots. (3) Squeeze comb with 8 teeth and a wooden handle; the shim is a small brass rectangle lettered `squeeze to see`. (4) Chalk `×4` scrawled on the bed frame beside the `768 → 3,072 → 768` stamp.

- **Avoid:** Don't call the MLP a literal brain or say it "understands"; don't imply it mixes cards (it is strictly per card/token); don't draw the 32 → 8 squeeze as "add groups of four" — label the squeeze as a learned weighted sum; don't reuse the GPT-2 course's GELU-vs-ReLU x-slider, dimmer bank or organ pipes; don't repeat 3.3's fork lever, 3.1's dial wheels or 3.0's crank; don't show the 16-wide intermediate as "the answer" — the output returns to 8.

- **Implementation hints:** `Ch34Mlp.tsx`; pure module `src/block/mlp.ts`: `GATE_CODES = { spine: '02120221212111121021012212202201', glued: '…', the: '…' }`, `GATE_OUTPUTS = { spine: [2,−1,3,1,0,4,−2,2], … }`, helpers `countGate(code)` → `{open, half, damped}` and `streamPaths(progress)` for the 32 converging lines. Unit tests assert code lengths are 32 and counts match (14/12/6, 11/13/8, 8/14/10). State: `card: 'spine' | 'glued' | 'the'`, `comb: number` (0–100), `locked: boolean` (comb===100), `replaying` counter. Vertical range input: CSS `writing-mode: vertical-lr; direction: rtl;` with a 44px hit width, or a rotated custom slider with `role="slider"` and `aria-orientation="vertical"`; switch to horizontal under 480px via container query. Use CSS/SVG streams; skip stagger when `useReducedMotion()`. `Replay` triggers a keyframe class and clears itself.

---

## 3.5 — Residual · "Add an edit, keep the page."

- **Intro (one line, shown under the title):** A red ribbon carries each card's original numbers around the shelves, then adds them back.

- **Why this, now:** Each shelf produces an *edit* to a card, not a new card. The block adds each edit onto the untouched row, number by number — the residual shortcut (`x = x + sublayer(LN(x))`). That growing, shared page is the residual stream; without the shortcut, each shelf would overwrite what came before.

- **Main visual:** **The red ribbon table** on open paper; horizontal at 608px, dominant prop = the red ribbon, two brass buckles and two yellow "+" discs.
  - **608px:** Centre: a long cream **ledger page** lettered `spine 5 · stream page`, showing the row as 8 ink ticks with values printed beneath (`1  2  3  5  6  8  9  14` in the start pose; the page updates with mode and tab). Above the page: two small shelf station glyphs on a rail — `Attention edit` (top-shelf press icon) then `MLP edit` (bottom-shelf icon) — each holding a torn **edit slip** of 8 delta marks: attention `+1  0  0  −1  0  +1  −1  +1`, MLP `0  −1  +1  +1  0  0  +1  −1`. Below the stations runs the **red ribbon** (marker-red cloth band 5px wide, cream stitch dashes down both edges) from a bobbin at left, looping under both stations to two **yellow "+" discs** (one after each station) fitted with brass buckles. At each "+" the edit slip slides onto the page and the page updates. The original row remains visible as pencil **ghost ticks** behind the current ink ticks whenever the ribbon is buckled (add mode).
    Right: a brass two-position press lever with two notches, `KEEP & ADD` (up) and `REPLACE` (down); beside it two page tabs on the ledger's edge, `after attention` and `after MLP` (default `after MLP`). In Replace mode the ribbon unclips from both buckles and hangs slack from the bobbin; a pencil `×` crosses the shortcut at each station; there are no ghost ticks; a pencil note reads `original lost`.
    Margin notes (pencil): `LN reads a copy; the page stays untouched (3.1)` · `same 8 slots, added — never joined end to end` · `2 adds × 12 blocks = 24 adds` with `all on the same ribbon` beneath · shape tag `8 in, 8 out — always` · bottom-left pencil caption `illustrative edits`. A small equation strip under the page shows the live arithmetic: in Add mode `2 1 4 5 6 9 9 14 = 1 2 3 5 6 8 9 14 + 1 0 0 −1 0 1 −1 1 + 0 −1 1 1 0 0 1 −1` (at `after MLP`; shorter at `after attention`); in Replace mode `page = last edit only`.
  - **350px:** vertical ribbon flow: start page on top, attention edit slip + first "+" disc and buckle, page after attention, MLP edit slip + second "+" disc and buckle, page after MLP; the red ribbon runs down the left edge as a 5px band; mode lever on top; page tabs as two buttons above the page; notes below.
  - **280px:** same vertical flow; ticks 8 × 22px with 11px value labels; edit slips shown as two compact rows of deltas; lever and tabs full-width at 44px; ghost ticks sit 8px higher in pencil; no horizontal scroll.
  - **Motion (no-preference):** switching the lever to Replace unclips the ribbon from both buckles and lets it hang (180ms ease-in), ghost ticks fade out (140ms), page numbers swap; switching back snaps the ribbon taut (180ms) and restores ghost ticks. Switching page tabs slides the active edit slip (160ms). **Reduced-motion static pose:** lever, ribbon, ghosts and numbers swap instantly; every value and note is identical.

- **Interaction:**
  - **Primary interaction — Keep-&-Add / Replace brass lever + two page tabs.** Flip the lever to compare what the block keeps versus what a replacing shelf would lose; use the tabs to inspect the page after the first edit and after the second.
  - **Initial state:** mode = `add`, page = `after MLP`: page ticks `2 1 4 5 6 9 9 14` with ghost ticks `1 2 3 5 6 8 9 14`; ribbon buckled and taut; lever in the upper notch; status: "Add: the original row rides the ribbon and is added at each plus."
  - **Controls:**
    1. **Mode lever** — native toggle button (`aria-pressed="true"` when keep-&-add; visible labels `KEEP & ADD` / `REPLACE` with the active notch highlighted by an ink arrow, not colour alone); Enter/Space or tap toggles. Accessible name: `Residual mode: Keep and add, switch to Replace` (and vice versa).
    2. **Page tabs** — `after attention` and `after MLP` as a roving tablist (`role="tablist"`, ArrowLeft/ArrowRight/Home/End move and select, Enter/Space or tap selects), default `after MLP`, controlling the ledger page panel.
  - **State transitions and exact feedback:**
    - *add + after attention:* page `2 2 3 4 6 9 8 15`; ghost ticks `1 2 3 5 6 8 9 14`; equation strip `2 2 3 4 6 9 8 15 = 1 2 3 5 6 8 9 14 + 1 0 0 −1 0 1 −1 1`; status: "After attention: original row plus edit 1."
    - *add + after MLP:* page `2 1 4 5 6 9 9 14`; ghost ticks unchanged; equation strip as in Main visual; status: "After the MLP: two edits added; the original is still underneath."
    - *replace + after attention:* page `1 0 0 −1 0 1 −1 1`; no ghost ticks; equation strip `page = edit 1 only`; ribbon slack, `original lost` note inked; status: "Replace: the page is now only the attention edit. The original is gone."
    - *replace + after MLP:* page `0 −1 1 1 0 0 1 −1`; equation strip `page = edit 2 only`; status: "Replace: even the first edit is gone. Only the last edit remains."
  - **Keyboard / tap:** lever is a native button; tabs follow the tablist pattern; shared dashed focus ring; mode/tab changes announced via `aria-live="polite"`; no drag required; under reduced motion state behaviour is unchanged.

- **Copy:**
  - *Intro (body font):* A red ribbon carries each card's original numbers around the shelves, then adds them back.
  - *Hand line above the table:* Flip the lever. Watch what happens to the original row.
  - *Body paragraph 1:* Each shelf writes an edit, not a replacement. The red ribbon keeps the card's own row and adds every edit onto it, number by number: page ← page + edit. A washed copy goes into the shelf; the page itself stays untouched.
  - *Body paragraph 2:* That growing page is the residual stream. Flip to Replace to see what the block would lose without it.
  - *Labels and arrow notes (hand face/pencil, excluded):* `spine 5 · stream page` · `Attention edit` · `MLP edit` · `page ← page + edit` · `KEEP & ADD` · `REPLACE` · `after attention` · `after MLP` · `ghost ticks = original row` · `original lost` · `LN reads a copy; the page stays untouched (3.1)` · `same 8 slots, added — never joined end to end` · `8 in, 8 out — always` · `2 adds × 12 blocks = 24 adds` · `all on the same ribbon` · `illustrative edits`.
  - *Bridge at end of chapter (to 3.6):* One block, two edits, same shape. Now stack twelve of them.
  - *Prose count:* intro 15 + hand 10 + body 61 = **86 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Spot-the-bug on an apprentice's clipped ledger slip — three hand-ruled lines pinned with a brass bulldog clip; tap the one line that lets the edit wipe the page. Not a quiz panel.
  - **Placement:** clipped to the right edge of the ribbon table at ≥608px in a narrow side column (the slip hangs over the margin with the clip drawn at its top); at 480–607px it tucks under the page tabs; at ≤390px it sits directly beneath the equation strip, full width.
  - **Prompt (hand face on the slip header):** Which line lets the edit wipe the page?
  - **Slip lines (3 native buttons, monospace-ish body face on ruled paper):**
    - `A   page ← page + attention(LN(page))`
    - `B   page ← attention(LN(page))`
    - `C   page ← page + MLP(LN(page))`
  - **Answer:** `B`. On tap: a marker-red pencil strike runs through line B, a pencil insertion `+ page` is written in its margin, a mint `shortcut restored` stamp lands, and body-font feedback reads: "B overwrote the page with its edit. A and C keep the old numbers and add the new ones."
  - **Gentle nudges:** `A` → "A keeps the page and adds the attention edit. That's the ribbon at work." `C` → "C is the MLP's add — same rule, second shelf."
  - **Keyboard / tap:** three full-width line buttons (Enter/Space or tap, shared focus ring); verdicts announced via `aria-live="polite"`; retries are free.

- **Numbers (all verified with Python):** start row `x0 = [1, 2, 3, 5, 6, 8, 9, 14]`; attention edit `e1 = [1, 0, 0, −1, 0, 1, −1, 1]`; `x1 = x0 + e1 = [2, 2, 3, 4, 6, 9, 8, 15]`; MLP edit `e2 = [0, −1, 1, 1, 0, 0, 1, −1]`; `x2 = x1 + e2 = [2, 1, 4, 5, 6, 9, 9, 14]`; `e1 + e2 = [1, −1, 1, 0, 0, 1, 0, 0]`. Replace-after-attention page = `e1`; replace-after-MLP page = `e2`. GPT-2 small: 2 residual adds per block × 12 blocks = **24 adds** on the same ribbon (verified); the row stays 8 slots here / 768 in GPT-2 small, added elementwise, never concatenated. LN copies shown in 3.7: `LN(x1) = [−0.99, −0.99, −0.75, −0.51, −0.03, 0.69, 0.45, 2.13]` (rounded; mean 6.125, std 4.1665). All edits labelled illustrative.

- **Hand-drawn details:** (1) Red ribbon with cream stitch dashes, a wooden bobbin at left and two brass buckles that visibly pop open in Replace mode. (2) Yellow "+" discs with radial pencil glints. (3) Pencil ghost ticks of the original row sitting higher behind the ink ticks. (4) A tiny pencil note `same slots, added — never joined end to end` with a two-slot doodle crossed out.

- **Avoid:** Don't draw the residual add as concatenation, widening or stacking strips; don't show LN altering the stream page; don't call the page "the model's memory" without the shared-page framing; don't reuse the GPT-2 course's rolling receipt with margin edits or its postcard-with-bypass-conveyor picture; don't repeat 3.0's ribbon-in-front-of-press composition or 3.1's dials; keep `←` as the left-assignment arrow in the check lines.

- **Implementation hints:** `Ch35Residual.tsx`; pure module `src/block/residual.ts`: `X0, E1, E2`, `addRows(a, b)`, `pageFor(mode, tab)` returning `{row, ghosts, equation}` and unit tests asserting the verified rows. State: `mode: 'add' | 'replace'` (default `'add'`), `tab: 'attn' | 'mlp'` (default `'mlp'`). Render ledger page as HTML grid of 8 tick/value cells so values wrap and stay selectable; ribbon/buckles as seeded rough.js SVG behind, driven by `mode` class for slack vs taut (`transform`/`d` swap; 180ms unless reduced motion). Check state: `solved`, `nudge`. At ≤390px the check buttons use full-width rows with monospace body text at 13–14px so the three lines never overflow.

---

## 3.6 — Stack · "Same shape in, same shape out."

- **Intro (one line, shown under the title):** One block nudges a card. Stack twelve, and the same row keeps refining.

- **Why this, now:** A block maps five rows of 8 numbers to five rows of 8 numbers. Because the shape never changes, another block of the same design (with its own learned weights) can bolt on after it; depth is repetition without growth. This chapter zooms out from one block to the stack GPT-2 actually uses and shows what twelve passes do and don't change.

- **Main visual:** **The twelve-panel accordion proof strip with a sliding brass loupe** on open paper; horizontal at 608px, dominant prop = the unfolded concertina strip.
  - **608px:** A long cream accordion strip (12 panels, fold shadows drawn as tiny pencil crescents at each crease) stretches across the page; each panel carries the same miniature two-shelf press glyph with a brass number tag `1`…`12` under it (plus an `entry` tab at panel 0, left of panel 1). A continuous **red residual ribbon** (marker-red line with cream stitch dashes) threads behind all panels from the `entry` tab to a tiny yellow "+" at panel 12, then exits as a small arrow note `final LN → readout`. At both ends of the strip, pinned shape tags are linked by a bold hand-written `=`: left `5 cards × 8 numbers`, right `5 cards × 8 numbers`. A pencil tally under the strip reads `2 adds × 12 blocks = 24 edits`.
    A brass **loupe** (round lens with brass rim and a wooden handle) rides a thin rail above the strip; sliding it along selects panel k. Below the strip sits the **magnified proof** (one open paper panel, not a boxed card): `after block k` written at top-left; the `spine 5` row drawn twice — pencil ticks labelled `before` (the previous station's row) and ink ticks labelled `after` (row k) — with values printed under the ink ticks; and one pencil note keyed to k: k = 0 `the card as it enters`; k = 1 `two edits added; shape unchanged`; k = 2…11 `same 8 slots, new edits on the ribbon`; k = 12 `final LN washes a copy for the readout` plus a second short line `row still 8 numbers`. A small stamp near the proof corner reads `same shape` (ticks when the loupe moves); bottom-right pencil caption `illustrative drift`.
  - **350px:** the strip wraps into 2 rows of 6 panels (serpentine ribbon behind, fold creases drawn); the loupe becomes a brass frame highlighting the selected panel; proof panel below with before/after ticks at 22px; shape tags sit above and below the strip with `=` between; tally and note below.
  - **280px:** strip compresses to a single decorative row of 12 narrow stamped tags (about 24px each; the selected one ringed in ink with a yellow highlighter band, decorative only — not buttons); the native range slider below is full-width 44px with `−`/`+` step buttons; proof ticks 8 × 22px with 11px numbers; no horizontal scroll.
  - **Motion (no-preference):** moving the slider glides the loupe along the rail (120ms) and swaps the proof ticks with a 180ms height morph; a small stitch dash on the ribbon shifts gently in the ambient pose when unpaused. **Reduced-motion static pose:** loupe jumps to the panel, proof ticks and values swap instantly, ribbon still; every number and note identical.

- **Interaction:**
  - **Primary interaction — sliding brass loupe along the zero-to-twelve block strip.** The learner scrubs from the entry row through block 1 to block 12 and watches the same 8-slot row drift while the shape tags and the red ribbon never change.
  - **Initial state:** block index 0 (`entry`), loupe at the far-left notch, proof `after block 0` showing ticks `1 2 3 5 6 8 9 14` with note `the card as it enters`; shape tags pinned; status: "Entry row: 1, 2, 3, 5, 6, 8, 9, 14. Slide the loupe along the twelve blocks."
  - **Controls:**
    1. **Block slider** — native range input (`aria-label="Block position: 0 for entry through 12"`), min 0, max 12, step 1, default 0, styled as a brass runner on a rail under the strip; Arrow keys step, Home/End jump; `aria-valuetext` "entry, before block 1" at 0 and "after block k" otherwise.
    2. **Panel buttons** — at ≥480px the `entry` tab and panels `1`–`12` are native buttons (44×44px minimum hit areas over the strip, each `aria-label="Show after block k"`, `aria-current="true"` on the selected panel); Enter/Space or tap jumps the slider to k. Below 480px panels are decorative and the slider plus stepper buttons carry all interaction.
    3. **Step buttons** — `−` and `+` chevron buttons (44px) beside the slider at ≤479px (also shown ≥480px as a convenience), disabled visually at the ends but never focus-trapped.
  - **State transitions and exact feedback (row values, verified):**
    - k = 0 → `1 2 3 5 6 8 9 14` — "Entry row: the card before any block." (before/after show the same row; the `before` ticks label reads `pencil ghost: nothing yet`)
    - k = 1 → `2 1 4 5 6 9 9 14` — "After block 1: same 8 numbers, two edits added." (matches the page at the end of 3.5)
    - k = 2 → `3 2 3 4 6 10 10 13` — "After block 2: the same 8 slots keep drifting."
    - k = 3 → `2 3 4 4 6 10 9 14`; k = 4 → `3 2 4 5 5 11 9 14`; k = 5 → `4 3 3 6 5 10 9 14`; k = 6 → `3 4 4 5 6 11 8 14` — each announced "After block k: same 8 slots, shape unchanged."
    - k = 7 → `4 3 5 5 5 11 9 14`; k = 8 → `3 4 4 6 6 10 10 14`; k = 9 → `4 3 5 5 6 11 9 13`; k = 10 → `5 4 4 6 5 11 10 12`; k = 11 → `4 5 5 7 5 11 9 13`.
    - k = 12 → `5 4 5 6 6 11 10 12` — "After block 12: still 8 numbers. A final LN now reads a washed copy for the readout."
    - Every change updates the `before` ticks to the previous station's row (k−1), the `after` ticks to row k, and the proof note per the list in Main visual; announcements are debounced to 120ms so rapid slider scrubbing reads only the resting value.
  - **Keyboard / tap:** native range input, native buttons, shared dashed focus ring; no drag needed; all numbers printed; `aria-live="polite"` announcements as above; reduced motion changes nothing in behaviour.

- **Copy:**
  - *Intro (body font):* One block nudges a card. Stack twelve, and the same row keeps refining.
  - *Hand line above the strip:* Slide the loupe along the stack. Watch the shape tag never change.
  - *Body paragraph 1:* A block takes five cards of 8 numbers and returns five cards of 8 numbers. So another block of the same design, with its own learned weights, can bolt on after it. GPT-2 small stacks 12; GPT-2 XL stacks 48.
  - *Body paragraph 2:* Each pass adds two edits to the ribbon. Early blocks tend to settle nearby structure; later blocks can carry wider context. Then a final LayerNorm washes a copy for the readout.
  - *Labels and arrow notes (hand face/pencil, excluded):* `entry` · `block 1` … `block 12` · `5 cards × 8 numbers` (both ends) · `=` · `2 adds × 12 blocks = 24 edits` · `after block k` · `pencil = before · ink = after` · `same 8 slots, new edits on the ribbon` · `final LN → readout` · `same shape` · `GPT-2 small: 12 blocks · GPT-2 XL: 48 blocks` · `illustrative drift` · proof notes for k = 0, 1, 2–11, 12 as listed under Interaction.
  - *Bridge at end of chapter (to 3.7):* Time to lock the whole block into a chase and run one card yourself.
  - *Prose count:* intro 13 + hand 12 + body 71 = **96 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Lift-the-flap tent card — a small folded paper name-tent standing at the end of the proof strip; the front carries the question, lifting the flap opens the inside reveal. Not a quiz panel, no options list.
  - **Placement:** standing on the strip's right end at ≥480px (triangular tent drawn with a fold shadow, flap = `<button aria-expanded>`); at ≤390px it folds flat under the magnified proof, full width.
  - **Prompt on front (hand face, 8 words):** Bolt on block 13. What shape comes out?
  - **Reveal inside (body font):** Still 5 cards × 8 numbers. Every block returns the same shape; in GPT-2 small each card stays 768 numbers, however many blocks you stack.
  - **Gentle nudge (pencil, printed on the inside edge under the reveal):** If you guessed 6 cards or 9 numbers: edits add onto the same row; they do not widen it.
  - **Keyboard / tap:** the tent flap is a native button with `aria-expanded`; Enter/Space or tap lifts it (180ms rotate; instant under reduced motion), `aria-live="polite"` announces the reveal; lifting again closes it; shared focus ring.

- **Numbers (verified with Python):** shape constant: 5 cards × 8 numbers in, 5 cards × 8 numbers out (GPT-2 small: each card stays 768 numbers). Depth ladder (OpenAI GPT-2 configs): small 12, medium 24, large 36, XL 48 blocks — only small 12 and XL 48 are named in copy. 2 adds × 12 blocks = 24 edits; each of the 24 edits has entries in {−1, 0, +1}. Illustrative station rows (verified, each row = previous row + two ±1/0 edits; station 1 equals the after-MLP page in 3.5):
  - 0: `[1, 2, 3, 5, 6, 8, 9, 14]`
  - 1: `[2, 1, 4, 5, 6, 9, 9, 14]`
  - 2: `[3, 2, 3, 4, 6, 10, 10, 13]`
  - 3: `[2, 3, 4, 4, 6, 10, 9, 14]`
  - 4: `[3, 2, 4, 5, 5, 11, 9, 14]`
  - 5: `[4, 3, 3, 6, 5, 10, 9, 14]`
  - 6: `[3, 4, 4, 5, 6, 11, 8, 14]`
  - 7: `[4, 3, 5, 5, 5, 11, 9, 14]`
  - 8: `[3, 4, 4, 6, 6, 10, 10, 14]`
  - 9: `[4, 3, 5, 5, 6, 11, 9, 13]`
  - 10: `[5, 4, 4, 6, 5, 11, 10, 12]`
  - 11: `[4, 5, 5, 7, 5, 11, 9, 13]`
  - 12: `[5, 4, 5, 6, 6, 11, 10, 12]`
  - Net drift from row 0 to row 12: `[+4, +2, +2, +1, 0, +3, +1, −2]`.

- **Hand-drawn details:** (1) Pencil crescent shadows at each of the 11 accordion folds. (2) Brass loupe with a highlight arc on the glass and a wooden handle resting on a rail with two end-stops. (3) Two shape tags pinned with round brass pins and joined by a bold `=` drawn in one stroke. (4) The red ribbon peeking out behind the panels, ending in a tiny yellow "+" and an exit arrow `final LN → readout`.

- **Avoid:** Don't assign fixed jobs to specific layers ("block 1 does grammar, block 12 does meaning") — keep the hedged "tend to / can" phrasing; don't imply stacked blocks share weights (same design and shape, each with its own learned weights); don't say blocks are "time steps" for one card beyond sequential passes; don't reuse the GPT-2 course's layer tower of drawers or control-room dashboard; don't make the check a multiple-choice list or reuse Book 01's drag-order exercise; don't turn the proof strip into a scrollable carousel (no horizontal scroll at 280px).

- **Implementation hints:** `Ch36Stack.tsx`; pure module `src/block/stack.ts`: `STATION_ROWS` (13 rows of 8, exported as above) with unit tests asserting length 13, each row length 8, and consecutive differences in {−1, 0, 1}; `STATION_NOTES` keyed by 0, 1, 'mid', 12. State: `k` (0–12, default 0). Render the strip as one seeded rough.js SVG with 12 glyph groups and an accordion path; loupe position interpolated from `k` (skip transition under reduced motion). Panel buttons overlay the SVG at ≥480px; hide them from the tab order below 480px (`tabIndex={-1}` / render as spans) and keep the slider + steppers. Proof ticks: SVG bars from two row arrays (before = k===0 ? row0 : row[k−1], after = row[k]); values as HTML text. Debounce the live region with a 120ms timeout.

---

## 3.7 — Build it · "Assemble one block, run a card."

- **Intro (one line, shown under the title):** Lock the pre-LN block's stations into the chase in order, then run one card.

- **Why this, now:** Every previous chapter added one station or rule; here they lock together in the real order a pre-LN transformer block uses — `LN → attention → + → LN → MLP → +` — and the learner proofs it by running `spine 5` through, watching the stream page change by exactly two added edits while the shape stays fixed. The compact block card is the book's keep-piece for Book 07.

- **Main visual:** **The iron letterpress chase and proof bench** on open paper; vertical chase at 608px with a side tray and a paper-roll run ledger below, dominant prop = the chase and six brass station blocks.
  - **608px:** Left: a rectangular dark-ink **iron chase** (the one bordered object in the book, and it earns its place) with four brass corner quoins and a small brass plate `pre-LN block`. Inside, six recessed numbered **slots** (`1`–`6`) run top to bottom between two fixed end caps: top cap `card in: spine 5` (with the card's 8 starting ticks), bottom cap `card out`. Empty slots show dotted inset outlines and their numeral. Right: a wooden **type tray** holding six loose station blocks in scrambled visual order `MLP · + · LN · LN · + · Attend`; each block is a brass-faced wooden letterpress piece with a short label and a tiny pictogram (LN = three wavy wash lines; Attend = two pen-blue arcs; `+` = yellow plus disc; MLP = a 4×8 dot bed). Directly under the chase sits a red-knobbed press **bar handle** and its button `Pull the bar`; a small `Reassemble` tool button appears after the first pull.
    **Run ledger:** when a pull succeeds, a paper roll with punched holes unrolls beneath the bench with six ruled rows — one per station — showing slot number, station label, a note, and the stream page's 8 numbers; LN rows add a pencil `washed copy` line tagged `copy only — page untouched`; each `+` row shows the edit slip and the new page. A footer row reads `out: 2 1 4 5 6 9 9 14 · same shape`. The proof card `spine 5` slides onto a ledge beside the roll with fresh ink ticks, stamped `block proof` in mint; a pencil footnote reads `final LN after block 12 → readout` and, on a second short line, `outside this block`.
    **Keep card:** on success a perforated tear-off card unrolls below the roll (crease marked with a tiny bone-folder icon and `fold here`; no scissors): title `The Transformer Block · pre-LN`; one-line diagram `x → LN → Causal attention → + → LN → MLP → + → out` with a thin red ribbon running underneath and two small yellow "+" discs on the line; a `same shape` tag; three numbered rules — `1 Reads only left (causal mask, ÷ √head width)`, `2 LN washes a copy; the + adds the edit to the page`, `3 MLP: 8 → 32 → 8 (768 → 3,072 → 768)`; footer `GPT-2 small · 12 blocks · 12 heads of 64 · 24 adds · 7,087,872 params per block`; corner stamp `illustrative numbers, real order`.
  - **350px:** chase becomes a full-width vertical stack of six slots (56px tall) between end caps; tray becomes a 2×3 grid of blocks above the chase; `Pull the bar` full width; run ledger rows wrap into two lines each (slot/station note, then values); keep card full width; check strip below proof card.
  - **280px:** slots 48px tall; tray is a 2-column grid of 44px-min blocks; ledger values in 11px body text on their own line; keep card fits with 12px body text; render the diagram as a flex-wrapping list of station pills separated by arrows, so it wraps between any two stations without duplicating a `+` or overflowing; no horizontal scroll.
  - **Motion (no-preference):** picking a tile lifts it 3px with a 160ms spring shadow; placing settles it with a soft click (180ms); wrong pull dips the bar 4px and springs back (160ms) with a 2px shudder and a marker-red pencil jack-flag popping at the offending slot (70ms); correct pull swings the red-knobbed bar through 180° (300ms), a small card glyph steps down the six slots lighting each in turn (120ms per station), ledger rows print top to bottom (60ms stagger), the proof card slides onto its ledge (180ms), the `block proof` stamp lands (90ms) and the keep card unrolls (240ms). **Reduced-motion static pose:** placement and swaps are instant; on a correct pull the complete ledger, proof card, stamp and keep card appear at once with no stagger or bar travel; a wrong pull shows the flag and nudge instantly.

- **Interaction:**
  - **Primary interaction — tap-to-place chase assembly + Pull the bar.** Pick up station blocks from the tray (or from a filled slot), place them into slots in the pre-LN order, then pull the bar to proof the chase. Jams teach precedence with specific nudges; success prints the run ledger, proof card and keep card.
  - **Initial state:** all six slots empty; tray visual order `[MLP, +, LN, LN, +, Attend]`; nothing picked; `Reassemble` hidden; run ledger and keep card absent; status: "Tap a station block, then tap a slot. Card in is at the top; card out is at the bottom."
  - **Controls and placement model:**
    1. **Six station blocks** — native buttons. Two are `LN` (ids `ln-a`, `ln-b`), two are `+` (`plus-a`, `plus-b`), one `Attend`, one `MLP`. Tapping/activating a block picks it up (`aria-pressed="true"`, block drawn lifted in a small "in hand" strip above the tray); tapping it again cancels and returns it.
    2. **Six slots** — native buttons (`aria-label="Slot 1, empty"` or `"Slot 1, holds LN"`). With a block in hand, activating a slot places it there. If the slot was occupied, the two swap: the picked block enters the slot and the displaced block returns to the picked block's old home (tray or origin slot). Tapping an occupied slot with nothing in hand picks up its block.
    3. **`Pull the bar`** — native button, always operable. Examines the slots; jams with feedback if anything is empty or out of order; proofs on success.
    4. **`Reassemble`** — tool button (appears after first pull) that clears slots back to the scrambled tray while keeping an earned keep card visible.
  - **Grading rule:** compare station *types* against `['LN', 'Attend', '+', 'LN', 'MLP', '+']`; the two `LN` blocks and the two `+` blocks are interchangeable, so every valid arrangement of the pattern is accepted.
  - **Jams and exact nudges (first offending slot from the top; bar springs back, pencil flag pops, status mirrors the nudge; no penalty, retries free):**
    - Any slot empty → flag at the first empty slot k: "Slot k is empty. Fill all six slots first."
    - Slot 1 expects `LN` — `Attend`: "The bar jammed at slot 1: LN must wash a copy before attention reads it." `MLP`: "Top shelf first: LN, then attention. The MLP waits below." `+`: "Nothing to add yet. An edit has to exist before the ribbon joins it."
    - Slot 2 expects `Attend` — `LN`: "One wash is enough before attention. The next LN belongs to the MLP." `MLP`: "Attention gathers first; the MLP sits on the bottom shelf." `+`: "Addition comes after the edit. Where is attention?"
    - Slot 3 expects `+` — `LN`: "LN washes a copy; it never adds. The attention edit needs its plus here." `Attend`: "One read per shelf. Slot 3 is where the attention edit joins the page." `MLP`: "The MLP needs a washed copy of its own first. Add the attention edit here."
    - Slot 4 expects `LN` — `+`: "Two adds in a row add nothing new. The MLP needs a washed copy first." `Attend`: "Attention already ran. Slot 4 washes a copy for the MLP." `MLP`: "The MLP reads a washed copy. LN comes before it."
    - Slot 5 expects `MLP` — `LN`: "The wash already happened in slot 4. Next comes the MLP." `+`: "No MLP edit exists yet — nothing to add. Think before you add." `Attend`: "Attention lives on the top shelf. Slot 5 is the MLP."
    - Slot 6 expects `+` — `LN`: "The page leaves unwashed. LN reads a copy; it never closes the block." `Attend`: "Both shelves have run. Slot 6 adds the MLP edit to the page." `MLP`: "The MLP already ran in slot 5. Slot 6 adds its edit to the page."
  - **Success (slots match `['LN', 'Attend', '+', 'LN', 'MLP', '+']`):** bar swings, ledger prints, proof card lands, `block proof` stamp, keep card unrolls; slots lock (`aria-disabled` not used; activating a locked tile announces "Chase is locked. Use Reassemble to try again."); status: "Block proofed. Same 8 numbers out as in, two edits added." The keep card remains forever after first success.
  - **Keyboard / tap:** all tiles, slots, `Pull the bar` and `Reassemble` are native buttons with the shared dashed focus ring; Enter/Space picks/places/pulls; `Escape` cancels an in-hand block; after placing, focus moves to the filled slot (or stays on the origin tray tile when swapped); picking announces "Picked up LN. Choose a slot." and placing announces "LN placed in slot 1. Slot 2 empty." via `aria-live="polite"`. Tap-only path is complete; pointer drag is an optional enhancement never required.

- **Copy:**
  - *Intro (body font):* Lock the pre-LN block's stations into the chase in order, then run one card.
  - *Hand line above the chase:* Place six blocks. Pull the bar. Keep the card.
  - *Body paragraph 1:* A pre-LN block runs two shelves in order. Wash a copy, read left only, add the edit to the page; wash a copy again, think card by card, add that edit too.
  - *Body paragraph 2:* Every station returns the same eight numbers, so the card leaves shaped just as it came in. Pull the bar to proof your chase and keep the block card.
  - *Labels and arrow notes (hand face/pencil, excluded; keep-card rules and ledger notes render in body font, not the hand face):* `pre-LN block` (chase plate) · `card in: spine 5` · `card out` · slot numerals `1`–`6` · tile labels `LN`, `Attend`, `+`, `MLP` · `Pull the bar` · `Reassemble` · ledger headers `station` · `stream page` · `washed copy` · `copy only — page untouched` · `edit added` · `reads left only · 2 heads of 4` · `8 → 32 → 8 · soft gate (GELU)` · `out: 2 1 4 5 6 9 9 14 · same shape` · `block proof` (mint stamp) · `final LN after block 12 → readout` · `outside this block` · `fold here` (keep card crease) · keep card rule 1 `Reads only left (causal mask, ÷ √head width)` · rule 2 `LN washes a copy; the + adds the edit to the page` · rule 3 `MLP: 8 → 32 → 8 (768 → 3,072 → 768)` · keep card title `The Transformer Block · pre-LN` · keep card diagram `x → LN → Causal attention → + → LN → MLP → + → out` · keep card tag `same shape` · keep card footer `GPT-2 small · 12 blocks · 12 heads of 64 · 24 adds · 7,087,872 params per block` · `illustrative numbers, real order`.
  - *Bridge at end of chapter (closing line of Book 03, to Book 04):* The press is built. Book 04 asks how it learns which edits to make.
  - *Prose count:* intro 14 + hand 9 + body 61 = **84 words** (bridge and check excluded; ≤110).

- **Check yourself:**
  - **Format:** Tap-the-station on the engraved block strip — a narrow brass plate mounted on the chase's front rail showing the six proved stations as round bolts with labels `LN · Attend · + · LN · MLP · +`; tap the single bolt that answers the prompt. Not a quiz panel, no radio list.
  - **Placement:** on the front rail beneath the chase at ≥480px (always visible, even before the chase is proofed so it never blocks play); at ≤390px it sits full width directly beneath the proof ledge (where the proof card later lands), six buttons of ≥44px height in a wrapping row (or 2 columns of 3).
  - **Prompt (hand face above the rail):** Which single station may read other cards?
  - **Options (6 native buttons, each labelled with station name and slot number, e.g. `Station 2, Attend`):** `LN` (slot 1) · `Attend` (slot 2) · `+` (slot 3) · `LN` (slot 4) · `MLP` (slot 5) · `+` (slot 6)
  - **Answer:** `Attend` (slot 2). On tap: a mint ring inks around that bolt, a pencil note writes `reads other cards — left only`, and body-font feedback reads: "Only attention gathers across cards. LN, the two adds, and the MLP each work on one card's own numbers."
  - **Gentle nudges:** `MLP` → "The MLP is the private brain: one card at a time." `LN` → "LN washes one card's own numbers before a shelf." `+` → "The add joins two same-shaped rows for one card; it never reads a neighbour."
  - **Keyboard / tap:** six native buttons (Enter/Space or tap, shared focus ring); verdicts announced via `aria-live="polite"`; retries free; after a correct tap focus moves to the reveal paragraph (`tabindex="-1"`).

- **Numbers (all verified with Python):** six stations; canonical pre-LN order `['LN', 'Attend', '+', 'LN', 'MLP', '+']` (two shelves, two washes, two adds). Stream page values (illustrative, integers, fixed):
  - start `x0 = [1, 2, 3, 5, 6, 8, 9, 14]`
  - slot 1 `LN` washed copy: `[−1.25, −1, −0.75, −0.25, 0, 0.5, 0.75, 2]`; page unchanged `[1, 2, 3, 5, 6, 8, 9, 14]`
  - slot 2 `Attend` edit: `e1 = [+1, 0, 0, −1, 0, +1, −1, +1]` (2 heads of 4; reads left only; same edit as 3.5)
  - slot 3 `+`: page `x1 = [2, 2, 3, 4, 6, 9, 8, 15]`
  - slot 4 `LN` washed copy (rounded to 2 dp): `[−0.99, −0.99, −0.75, −0.51, −0.03, 0.69, 0.45, 2.13]` (exact mean 6.125, variance 17.3594, std 4.1665; rounded values sum to 0.00); page unchanged `[2, 2, 3, 4, 6, 9, 8, 15]`
  - slot 5 `MLP` edit: `e2 = [0, −1, +1, +1, 0, 0, +1, −1]` (8 → 32 → 8)
  - slot 6 `+`: page `x2 = [2, 1, 4, 5, 6, 9, 9, 14]`; `out` card = same 8 numbers, shape `5 × 8` unchanged.
  - GPT-2 small figures used on the keep card: 768-wide rows, 12 heads × 64, MLP 768 → 3,072 → 768, 12 blocks, 24 residual adds, 7,087,872 parameters per block (verified: `2×1536 + (1,771,776 + 590,592) + (2,362,368 + 2,360,064) = 7,087,872`; 12 blocks + embeddings + final LN = 124,439,808).

- **Hand-drawn details:** (1) Iron chase with four brass quoins, stencilled `pre-LN block` plate, and recessed slot shadows. (2) Station blocks drawn as wood-grain letterpress pieces with brass faces and simple pictograms; the `+` faces are yellow discs. (3) Red-knobbed press bar handle with a short pencil travel arc drawn under it. (4) Perforated keep-card crease with a tiny bone-folder icon and `fold here`; mint `block proof` stamp drawn as a small press die.

- **Avoid:** Don't silently switch to post-LN order (GPT-2 is pre-LN; every LN precedes its shelf and washes a copy only); don't make the primary path drag-only or reuse Book 01's horizontal drag-order pipeline tiles or folder tabs; don't reject a valid order because the "wrong" duplicate `LN` or `+` tile was used; don't jam without naming the exact slot and reason; don't let LN rows suggest the stream page changes; don't expand the keep card into a full-page fold-out cheat sheet (one compact card); don't repeat the check formats from 3.1/3.2/3.4 visually — this one is a row of engraved bolts on the press rail.

- **Implementation hints:** `Ch37Build.tsx`; pure module `src/block/assemble.ts` exporting `CANONICAL_TYPES = ['LN', 'Attend', '+', 'LN', 'MLP', '+'] as const`, `TILES` (id, type, label, ariaLabel), `TRAY_START = ['mlp', 'plus-a', 'ln-a', 'ln-b', 'plus-b', 'attend']`, `findJam(slots)` returning `null | { index, kind: 'empty' | 'mismatch', placedType }` plus `JAM_MESSAGES` keyed by slot index and placed type (exact strings above), and `RUN_LEDGER` (computed from `X0, E1, E2` with LN copies precomputed and rounded to 2 dp) with unit tests covering: every wrong (slot, type) pair yields a message, canonical order returns null, `rotate`/`swap` transitions conserve the six tiles, and ledger final row equals `X2`. State: `picked: { from: 'tray' | 'slot'; id: string } | null`, `slots: (string | null)[6]` (tile ids), `tray: string[]`, `phase: 'assemble' | 'jammed' | 'proofed'`, `jamIndex: number | null`, `hasProofed: boolean` (keeps the keep card visible after `Reassemble`). Placement helper `placeInto(index)` handles empty placement, swap with an occupied slot, and returns displaced tile to the picked tile's origin. Render chase frame and blocks as seeded rough.js SVG with HTML button overlays (or HTML blocks with SVG textures) so focus and hit areas are native; run ledger as an HTML table/definition list with `aria-live` summary. Keep the six check bolts keyboard reachable at all times; respect reduced motion on all transitions and the proof sequence. Typography: keep-card rules, ledger notes and jam nudges use the body face (12–13px on small widths); reserve the hand face for short labels, headings and stamps (≤10 words).
