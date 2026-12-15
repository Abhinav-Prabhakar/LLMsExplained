# Lesson 2 — Words become vectors  (tab: "Vectors")

**Promise:** Every token gets a vector with meaning and a seat number — then a scratchpad layers write on.

**Story:** A token id is only a drawer number; Lesson 2 opens the drawer and pulls out its 64-number row. Rows gain meaning by being nudged together when tokens appear in similar company, but order is still invisible until a second table stamps each seat. Those stamped rows can wobble in size, so LayerNorm centres and rescales one row at a time with two learned dials. Finally, two transformer layers stop overwriting the row: each attention and MLP step adds its edit to the same scratchpad, keeping the original signal to the end.

**Visual world:** A stationer's desk built around one card-catalog cabinet: 256 tiny manila drawers and ruled index cards, perforated seat tickets riding a sentence rail, a steel ruler holding 64 paper bars, and a long till-roll receipt with gummed edit strips. Warm paper, ink, pencil, pen-blue, marker-red, and yellow highlighter; every prop sits open on the page or is taped down, never nested inside panels.

**Code thread:** `gpt2/embed.py` introduces `wte (256, 64)`, `wpe (64, 64)`, `x = wte[ids] + wpe[:T]`, and the scatter-add backward (`np.add.at`); `gpt2/norm.py` introduces `layer_norm(x, gamma, beta, eps=1e-5)` for `ln_1`, `ln_2`, and `ln_f`; `gpt2/block.py` begins the residual skeleton `x = x + sublayer(ln(x))`. The same names and shapes carry into the full `GPT.forward` in Lessons 3–5.

**Real result by the end:** `ids (B, T)` becomes `x (B, T, 64)` through both embedding tables, a tested row-wise LayerNorm, and a two-layer residual stream whose running row is added to, never replaced.

---

## 2.0 — Lookup · "Every token owns a row."

- **Intro (one line, shown under the title):** An embedding table is a cabinet of numbered drawers, one row per token.
- **Why this, now:** Lesson 1 left us with token ids: plain integers like `100`, plus a blueprint of the machine. The model cannot multiply an id into a useful guess, so the embedding table gives each id a 64-number row to learn.
- **Main visual:**
  - **608px:** Stage is 608px wide. Left (280px): a front-on card-catalog cabinet of 16 × 16 = 256 tiny drawers (13 × 11px cells, 2px gutters), labelled `wte · 256 drawers`, with drawer ids printed along the top and left edges every 16 (`0, 16, 32 ... 240`). Four 44px manila word tabs sit above the cabinet: `cat 99`, `dog 100`, `kitten 107`, `puppy 112`; each tab is the stand-in label for one of the four marked drawers, and the active tab is raised with a yellow highlighter swipe. The active drawer cell pops forward 4px; a blue pen arrow runs from it to the card. Right (296px): a ruled index card tilted -1.5 degrees, header `drawer 100 · "dog"` and `64 numbers`, body an 8 × 8 grid of the 64 values to two decimals (tabular figures, minus signs printed), footer stamp `ids = [[100]] -> x (1, 1, 64)`. Below both (full 608px, about 120px tall): a fold-out training strip with two rows, `BEFORE TRAINING` and `AFTER TRAINING`; each row has four mini ink-tiles (each an 8 × 8 grid in a 24px square) in order `cat`, `kitten`, `dog`, `puppy`. Before tags read `cat <-> kitten 0.03` and `dog <-> puppy -0.05`; After tags read `0.82` and `0.79` inside blue and red hand brackets, with `cat <-> dog: 0.02 -> 0.00` beneath. Stamp on the strip: `illustrative rows, real behavior`. A two-tab toggle `Card: Before / After` sits at the strip's left edge; default is `After`, the active stage gets the highlighter swipe, and the card header is stamped `before training` or `after training`.
  - **350px:** Word tabs become a 2 × 2 grid of 44px buttons above the cabinet; the 256-cell cabinet scales to 16 × 12px cells with 1px gutters (207px wide), centred. The card drops below at full stage width, still 8 × 8 numbers at 10.5px. The training strip stacks the two snapshots vertically: each has four 22px minis in one row with pair tags beneath; the `Before / After` toggle sits above them, 44px tall.
  - **280px:** Cabinet stays a centred 16 × 16 grid at 11 × 9px cells; edge numbers show only `0`, `128`, `240`. The card grid reflows to 4 columns × 16 rows (same 64 values in dimension order, labelled `4 × 16 view`) so every two-decimal number stays legible. The training strip snapshots stack; each snapshot keeps four 18px minis in one row with `cat <-> kitten 0.03` / `0.82` tags; the `cat <-> dog` arrow note moves under the After row. Word tabs wrap 2 × 2 at 120px each. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is `dog`, `After`: drawer 100 popped, card 100-after visible, both training snapshots fully drawn with brackets and tags. Normal motion: selecting a word pops the new cell and slides the old card off / new card on (180ms); switching stage crossfades the 8 × 8 grid (160ms) and moves the yellow swipe. Nothing loops. Under `prefers-reduced-motion`, every change swaps instantly and the default pose is the complete static state.
- **Interaction:**
  - State: `word` (`cat | dog | kitten | puppy`, default `dog`), `stage` (`before | after`, default `after`). The pulled drawer follows the word. No drag step.
  - Controls: four word tabs above the cabinet; two stage buttons `Before` / `After` on the training strip. Word tabs and stage buttons are real `<button>`s in roving-tabindex groups: Left/Right and Home/End move within a group, Enter/Space selects, tap does the same; minimum 44px height.
  - Transitions: choosing a word highlights its cell, pops that drawer, and replaces the card name, 64-number grid, and stage stamp; the matching mini tile in the training strip gets a pencil outline. Choosing `Before` / `After` swaps the card between the frozen before and after row for that word and moves the highlighter tab; both snapshots stay visible in the strip at all times.
  - Feedback: `aria-live="polite"` announces `"dog", id 100, after training. Row 100 pulled: 64 numbers.` The card grid is a `role="group"` with `aria-label="Row 100, 64 numbers in an 8 by 8 grid"`; every number is text. The cabinet is `role="img"` with `aria-label="Embedding table wte: 256 drawers in a 16 by 16 cabinet; drawer 100 is pulled."` On touch, the 44px word tabs are the tap alternative to opening a 13px drawer.
- **Copy:**
  - **Prose (82 words, including the intro; labels and feedback excluded):**
    - **Intro:** An embedding table is a cabinet of numbered drawers, one row per token.
    - **Subhead:** Pick a word. Pull its row.
    - **Paragraph 1:** Tiny GPT-2 has 256 drawers, one per byte. Each row holds 64 learned numbers; the id is just the drawer number.
    - **Small note under the word tabs:** Here four drawers wear word labels as stand-ins.
    - **Paragraph 2 (ends as the bridge):** At first the rows are noise. Training nudges rows used alike toward each other: cat with kitten, dog with puppy. The row gives a token meaning. It still has no idea where it sits.
  - **Labels and diagram text:** `wte · 256 drawers`; edge ticks `0, 16, 32 ... 240`; tabs `cat 99`, `dog 100`, `kitten 107`, `puppy 112`; arrow note `id 100 -> drawer 100 -> one row`; card `drawer 100 · "dog" · 64 numbers`; card footer `ids = [[100]] -> x (1, 1, 64)`; stamp `illustrative rows, real behavior`; strip `BEFORE TRAINING`, `AFTER TRAINING`; tags `cat <-> kitten 0.03 -> 0.82`, `dog <-> puppy -0.05 -> 0.79`, `cat <-> dog: 0.02 -> 0.00`; arrows `rows used alike drift together`, `one row = 64 numbers`, `256 drawers = 16 × 16`; toggle `Card: Before` / `Card: After`; card stamps `before training` / `after training`; view label at 280px `4 × 16 view`.
  - **Feedback strings (excluded from prose):** after select: `"cat", id 99, after training. Row 99 pulled: 64 numbers.` / `"dog", id 100, after training. Row 100 pulled: 64 numbers.` / `"kitten", id 107, after training. Row 107 pulled: 64 numbers.` / `"puppy", id 112, after training. Row 112 pulled: 64 numbers.` Before select: the same four strings with `before training` in place of `after training`.
- **Check yourself:**
  - **Format:** a torn `Withdrawal slip` clipped under the cabinet's bottom edge, in the flow of the page. Four pencil blanks in one sentence, not a framed quiz card.
  - **Prompt:** `A batch has 2 sentences of 3 tokens each: ids.shape == (2, 3). Fill the blanks: x = wte[ids] has shape ( __, __, __ ), and one row has __ numbers.`
  - **Inputs and controls:** four numeric inputs (labels for assistive tech: `batch size`, `sequence length`, `row width`, `numbers per row`), button `Check slip`, underlined text button `Show answer`.
  - **Answer:** `(2, 3, 64)` and `64`.
  - **Gentle nudges:** if the batch or sequence blank is wrong: `ids keeps both axes (B, T); wte[ids] only adds the row length at the end.` If the third or fourth blank is wrong (for example 256): `256 is the number of drawers. One drawer holds one row of 64 numbers.` If fields are empty: `Pencil a number in each blank, or show the answer.`
  - **Reveal:** `x has shape (2, 3, 64): six selected rows × 64 numbers = 384 numbers, all from wte.` On a correct check, a mint pencil tick appears and focus moves to the revealed line (`aria-live="polite"`). `Show answer` fills the blanks and shows the same reveal.
- **Python snippet:** `gpt2/embed.py` — lookup and scatter-add backward.

```python
import numpy as np

rng = np.random.default_rng(0)
wte = rng.normal(0, 0.02, (256, 64)).astype(np.float32)  # (vocab, C)
ids = np.array([[2, 5, 2], [7, 5, 1]])                    # (B=2, T=3)
x = wte[ids]                                              # (2, 3, 64)

dx = np.ones_like(x)                                      # dL/dx, (2, 3, 64)
dwte = np.zeros_like(wte)                                 # same shape as wte
np.add.at(dwte, ids, dx)                                  # scatter-add rows

print(x.shape, dwte.shape)
print(dwte[[2, 5, 7, 1], 0])
print(dwte.sum(), np.count_nonzero(dwte.sum(axis=1)))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
(2, 3, 64) (256, 64)
[2. 2. 1. 1.]
384.0 4
```

  - **Point at:** `x = wte[ids]` (one row copied into every `(b, t)` slot) and `np.add.at(dwte, ids, dx)` (tokens that appear twice, ids 2 and 5, collect two copies of their gradient; column 0 reads 2, 2, 1, 1 for rows 2, 5, 7, 1; all 64 columns sum to 384.0 across 4 used rows).
- **Numbers:**
  - Tiny GPT-2: `vocab_size = 256`, `block_size = 64`, `n_embd = 64`; `wte` shape `(256, 64)` = 16,384 parameters (16,384 of the model's 120,576 = 13.6%). Drawer cabinet: 16 × 16 = 256 cells; one row = 64 numbers = 8 × 8 grid; `ids = [[100]]` gives `x` shape `(1, 1, 64)`.
  - Sample stand-in ids: `cat = 99`, `dog = 100`, `kitten = 107`, `puppy = 112` (first-letter ASCII codes; stand-ins for byte tokens). Grid cell is `(id // 16, id % 16)`: 99 -> (6, 3), 100 -> (6, 4), 107 -> (6, 11), 112 -> (7, 0).
  - Frozen illustrative rows, ordered `[cat, dog, kitten, puppy]`, checked with NumPy:
    - `W_before = np.round(np.random.default_rng(7).normal(0, 0.5, (4, 64)), 2)`; cosine similarities: cat-kitten `0.0271 -> 0.03`, dog-puppy `-0.0477 -> -0.05`, cat-dog `0.0158 -> 0.02`; range `[-1.63, 1.12]`.
    - `W_after`: from `rng = np.random.default_rng(20)`, `g = rng.normal(0, 1, (8, 64))`; with `unit(v) = v / ||v||` and `orth(v, basis)` subtracting each projection `(v @ b) * b` then normalizing, build orthonormal `u_ck = unit(g[0])`, `u_dp = orth(g[1], [u_ck])`, `w_ck = orth(g[2], [u_ck, u_dp])`, `w_dp = orth(g[3], [u_ck, u_dp, w_ck])`; set `cat = u_ck`, `kitten = 0.82*u_ck + sqrt(1 - 0.82**2)*w_ck`, `dog = u_dp`, `puppy = 0.79*u_dp + sqrt(1 - 0.79**2)*w_dp`; then `W_after = 4.0 * np.round(rows, 2)`. Cosines: cat-kitten `0.8210 -> 0.82`, dog-puppy `0.7921 -> 0.79`, cat-dog `0.0008 -> 0.00`; range `[-1.36, 1.04]`; row norms `4.00–4.02`, std `0.49–0.50`.
    - Row spot checks (two decimals): dog before first 8 `[-0.29, -0.10, 0.45, 0.57, -0.66, -0.40, 0.32, -1.00]`; dog after first 8 `[-1.04, 0.20, -0.04, -1.16, -0.32, -0.32, 0.52, 0.12]`; cat after first 4 `[-0.16, 0.52, 0.64, 0.16]`; kitten after first 4 `[-0.08, 0.32, 0.36, -0.44]`; puppy after first 4 `[-1.24, 0.12, -0.40, -0.44]`.
  - Snippet values: `ids` shape `(2, 3)` = `[[2, 5, 2], [7, 5, 1]]`; `x` `(2, 3, 64)`; `dwte` `(256, 64)`; first column of rows `[2, 5, 7, 1]` = `[2., 2., 1., 1.]`; total gradient `384.0`; nonzero gradient rows `4`.
  - Check-yourself values: `(2, 3, 64)`; `2 × 3 = 6` selected rows; `6 × 64 = 384` numbers.
  - Display rule: every row value is shown to exactly two decimals; `-0.00` is normalized to `0.00`.
- **Hand-drawn details:**
  1. Blue pen arrow running from the active drawer cell to the index card, broken by a handwritten middle label `id 100 -> row 100 -> 64 numbers`.
  2. Strip of masking tape across the top-right corner of the index card with `64 numbers` in pen.
  3. Blue bracket and red bracket linking `cat <-> kitten` and `dog <-> puppy` in the After snapshot only, with a pencil swoosh underline under `drift together`.
  4. Red pencil circle around the pulled drawer cell, with a small arrow note `one drawer, one row`; the Before snapshot has no brackets, only two short pencil dashes between the pair tags.
- **Avoid:**
  - Do not redraw Book 01's drag-a-word-on-a-2D-map; meaning drift is shown by paired 8 × 8 row tiles, brackets, and cosine numbers, never movable dots.
  - Do not draw 256 separately readable large drawers or imply 16 big drawers: the visual is a true 16 × 16 grid of 256 tiny drawers, with only edge ticks labelled.
  - Do not imply word labels are Tiny GPT-2's literal tokens: the small note calls them stand-ins, and the code uses ids in `0..255`.
  - Do not rely on colour alone for similarity; the pair brackets always carry words and two-decimal cosine tags.
  - Do not present the illustrative rows as a real training run; stamp `illustrative rows, real behavior`.
- **Implementation hints:**
  - Component `EmbedCabinet.tsx`; state `word` and `stage`; CSS transitions cover the card and grid swaps. Freeze `W_before` and `W_after` as JSON arrays using the NumPy recipe in Numbers; build `ROWS_BEFORE` / `ROWS_AFTER` maps keyed by `cat/dog/kitten/puppy`.
  - Drawer grid as CSS grid `repeat(16, ...)` with `aria-hidden` on decorative cells; index cell by `id // 16`, `id % 16`. Mini 8 × 8 ink tiles: fill opacity `0.12 + 0.88 * abs(v) / maxAbs` plus a sign glyph in the accessible label; never colour-only.
  - Reuse `src/gpt2/kit`: `CodeBlock` (`label="embed.py"`, `output={...}`), `ShapeTag`, `MarginNote`, `CurvyArrow`. Keep copy in a constants map near the component; intro matches `src/content/gpt2.ts`.
  - Responsive with container queries on the chapter root (608 / 350 / 280); at 280px reflow card grid to 4 × 16; tabs wrap 2 × 2. Use `aria-live="polite"` for card announcements; roving focus on each tab group; focus-visible dashed pen-blue outline on every control. Set all sentences (including the withdrawal-slip prompt) in the body face; reserve Caveat/Patrick Hand for labels of ten words or fewer.

---

## 2.1 — Position · "Order needs a stamp."

- **Intro (one line, shown under the title):** Bag of words loses who did what to whom. A second table stamps every seat.
- **Why this, now:** Rows tell us which tokens appear, not who did what to whom. Without order, `dog bites man` and `man bites dog` hand the next layer the same bag of rows.
- **Main visual:**
  - **608px:** Stage is 608px wide. Top (about 560 × 150px): a horizontal ruled sentence rail with three fixed seat pockets `0`, `1`, `2`. Fixed to the rail under each pocket is a perforated ticket stub reading `seat 0`, `seat 1`, `seat 2`; stamps belong to seats, not token cards. A manila token card sits in each pocket, showing the word large and the id small: `dog 100`, `bites 98`, `man 109`; a pencil label above reads `dog bites man`. With stamps on, each stub shows a mini 64-number stamp strip and the badge `+ wpe[0]` / `+10`, `+ wpe[1]` / `+20`, `+ wpe[2]` / `+30` (first number only; note `dim 0 of 64 shown`). With stamps off, stubs show a pencil ghost outline in the empty stamp slot. Right margin at 608px: a small ticket book labelled `wpe` and `64 seat tickets × 64 numbers`, tickets `0`, `1`, `2` fanned. Under the rail left: the `Position stamps` switch and button `Swap seats 0 <-> 2`. Below them: an output slip `first number at each seat · dim 0 of 64` with three blue chips; beside it `x = wte[ids] + wpe[:3]` and shape tag `(1, 3, 64)`. When stamps are off, a blue pencil bag sketch groups the three values with `same bag {1, 2, 3} · order changed`; when on, a red bracket reads `seat stamps differ · rows change`.
  - **350px:** Three seats stay horizontal (~92px each): word cards 64 × 60px with 24px hand lettering, stubs reading `seat 0/1/2`, stamp badges stacked as `+ wpe[0]` over `+10`. The ticket book disappears; its fact becomes the margin note `wpe: 64 seat tickets × 64 numbers`. The switch and swap button become full-width 44px rows; the output slip spans the width with three chips and the equation/shape on one wrapped line; the bag or red bracket sits underneath.
  - **280px:** Three seats remain on one horizontal rail (~70px each): cards 62 × 54px with 21px hand lettering and 11px ids; stamp badges stay stacked `+ wpe[0]` over `+10`; fixed seat stubs keep `seat 0/1/2` under each. Controls stack full width; the three readout chips fit in one row; equation and shape wrap below; bag/red bracket follows. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is `dog bites man`, stamps ON, stubs stamped, readout `[11, 22, 33]`, `x (1, 3, 64)`. Normal motion: pressing swap slides the token cards along the rail (240ms ease-out) while the seat stubs and their stamps stay fixed; toggling stamps presses a rubber-stamp mark onto the stubs (160ms) and fades the badges. No loop. Under `prefers-reduced-motion`, the swap and stamp changes happen instantly with no slide; the labels and live text state the whole result.
- **Interaction:**
  - State: `swapped` (default `false`), `stamped` (default `true`). Seats are always `[0, 1, 2]`; tokens occupy seats left to right as `["dog", "bites", "man"]` or `["man", "bites", "dog"]` when swapped. Token ids `[100, 98, 109]`; base dim-0 values `dog = 1`, `bites = 2`, `man = 3`; dim-0 seat stamps `[10, 20, 30]` from `wpe[0..2]`.
  - Controls: `Position stamps` is a `<button role="switch" aria-checked>`; `Swap seats 0 <-> 2` is a `<button>` with accessible name `Swap seats 0 and 2: move dog to seat 2 and man to seat 0` (and the reverse when swapped). Both 44px tall, Enter/Space and tap; no drag.
  - Transitions: toggling stamps off removes the `+ wpe[seat]` badge from all three stubs, leaves the word/id cards put, swaps the dim-0 readout to `[1, 2, 3]` (normal) or `[3, 2, 1]` (swapped), and draws the blue bag sketch with `same bag {1, 2, 3} · order changed`. Toggling stamps back on restores badges and `[11, 22, 33]` / `[13, 22, 31]` with `seat stamps differ · rows change`. Swapping moves dog and man between the fixed seat stubs: dog goes from seat 0 stamp to seat 2 stamp, man from seat 2 stamp to seat 0 stamp, bites stays at seat 1.
  - Feedback (`aria-live="polite"`): initial or stamps-on normal: `Stamps on: dog 1 + 10 = 11, bites 2 + 20 = 22, man 3 + 30 = 33.` Stamps-on swapped: `Now man bites dog: man 3 + 10 = 13, bites 2 + 20 = 22, dog 1 + 30 = 31.` Stamps-off either order: `Stamps off: same bag {1, 2, 3}. dog bites man reads 1, 2, 3; man bites dog reads 3, 2, 1.` When toggling stamps back on, repeat the matching stamped announcement.
- **Copy:**
  - **Prose (101 words, including the intro; labels and feedback excluded):**
    - **Intro:** Bag of words loses who did what to whom. A second table stamps every seat.
    - **Subhead:** Stamp every seat.
    - **Paragraph 1:** A row says what a token is, not where it sat. Tiny GPT-2 keeps a second table, `wpe`, with one 64-number stamp for each seat from 0 to 63. It adds `wpe[seat]` to whichever token sits there.
    - **Paragraph 2:** Turn stamps off and swap dog with man. The bag of rows stays the same. Turn stamps on: seat 0 and seat 2 carry different stamps, so the rows change.
    - **Bridge:** Now the model can tell who bit whom.
    - **Small note under the rail:** Word labels are stand-ins; Tiny GPT-2 stamps bytes.
  - **Labels and diagram text:** `dog bites man` / `man bites dog`; cards `dog 100`, `bites 98`, `man 109`; stubs `seat 0`, `seat 1`, `seat 2`; stamps `+ wpe[0] +10`, `+ wpe[1] +20`, `+ wpe[2] +30`; `dim 0 of 64 shown`; `wpe · 64 seat tickets × 64 numbers`; switch `Position stamps`; button `Swap seats 0 <-> 2`; output label `first number at each seat · dim 0 of 64`; chips `[11] [22] [33]` and `[13] [22] [31]` (stamped) or `[1] [2] [3]` and `[3] [2] [1]` (unstamped); `x = wte[ids] + wpe[:3]`; shape `(1, 3, 64)`; bag sketch `same bag {1, 2, 3} · order changed`; red bracket `seat stamps differ · rows change`; `illustrative numbers, real behavior`.
  - **Feedback strings (excluded from prose):** `Stamps on: dog 1 + 10 = 11, bites 2 + 20 = 22, man 3 + 30 = 33.` / `Now man bites dog: man 3 + 10 = 13, bites 2 + 20 = 22, dog 1 + 30 = 31.` / `Stamps off: same bag {1, 2, 3}. dog bites man reads 1, 2, 3; man bites dog reads 3, 2, 1.`
- **Check yourself:**
  - **Format:** three perforated ticket tabs sticking out beneath the rail; tear one to check. They sit in the page flow like punched stubs, not inside a quiz panel.
  - **Prompt:** `Stamps are on. After dog and man swap seats, which token keeps the exact same row?`
  - **Tabs / options:** `bites`, `dog`, `man`.
  - **Answer:** `bites`.
  - **Gentle nudges:** on `dog`: `Dog moved from seat 0 to seat 2, so its stamp changed from +10 to +30.` On `man`: `Man moved from seat 2 to seat 0, so its stamp changed from +30 to +10.` Wrong tabs stay available to try again; a small underlined `Show me` appears after a miss.
  - **Reveal:** `bites keeps row 2 + 20 = 22: same token, same seat 1, same stamp.` Correct answer gets a mint pencil tick on the chosen tab and the reveal written underneath (`aria-live="polite"`).
- **Python snippet:** `gpt2/embed.py` — seat stamps and the bag-of-rows comparison.

```python
import numpy as np

wte = np.zeros((256, 64), dtype=np.float32)
wte[[100, 98, 109], 0] = [1.0, 2.0, 3.0]    # toy rows: dog, bites, man (dim 0)
wpe = np.zeros((64, 64), dtype=np.float32)
wpe[:3, 0] = [10.0, 20.0, 30.0]             # dim 0 of seat stamps 0, 1, 2

ids = np.array([[100, 98, 109]])            # dog bites man, (1, 3)
ids_swapped = np.array([[109, 98, 100]])    # man bites dog, (1, 3)
x = wte[ids] + wpe[:3]                      # (1, 3, 64)
x_swapped = wte[ids_swapped] + wpe[:3]

same_bag = np.array_equal(
    np.sort(wte[ids], axis=1), np.sort(wte[ids_swapped], axis=1))
print(x[0, :, 0], x_swapped[0, :, 0])
print(same_bag, np.array_equal(x, x_swapped))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
[11. 22. 33.] [13. 22. 31.]
True False
```

  - **Point at:** `x = wte[ids] + wpe[:3]` (the `(3, 64)` table slice broadcasts over the batch axis of `(1, 3, 64)`) and `np.sort(..., axis=1)` in `same_bag` (ignoring order makes the two base-row bags equal, while the stamped arrays differ).
- **Numbers:**
  - Tiny GPT-2: `block_size = 64`, so `wpe` shape `(64, 64)` = 4,096 parameters; 64 seats numbered `0..63`, each a 64-number stamp. `wte` + `wpe` = 16,384 + 4,096 = 20,480 parameters (17.0% of 120,576). Real GPT-2 small's `wpe` is `1024 × 768 = 786,432`.
  - Stand-in token ids: `dog = 100`, `bites = 98`, `man = 109`; orders `[100, 98, 109]` and `[109, 98, 100]`, each `ids (1, 3)` -> `x (1, 3, 64)`.
  - Toy dim-0 values for the snippet and visual: base rows `dog 1`, `bites 2`, `man 3`; seat stamps `wpe[0] = +10`, `wpe[1] = +20`, `wpe[2] = +30` (all other dims 0 in the snippet). Stamped dim 0: `dog bites man` = `[11, 22, 33]`; `man bites dog` = `[13, 22, 31]`. Unstamped dim 0: `[1, 2, 3]` vs `[3, 2, 1]`.
  - `bites` keeps row `2 + 20 = 22` in both orders; `dog` goes `1 + 10 = 11` -> `1 + 30 = 31`; `man` goes `3 + 30 = 33` -> `3 + 10 = 13`. `same_bag = True`; `np.array_equal(x, x_swapped) = False`.
  - Check-yourself values: `bites`, `2 + 20 = 22`; wrong-tab values `dog` `11 -> 31` and `man` `33 -> 13`.
  - Shape rule: `wte[ids]` is `(B, T, C)`; adding `wpe[:T]` of shape `(T, C)` broadcasts across `B`; per token the sum is `wte[id] + wpe[seat]`.
- **Hand-drawn details:**
  1. Rubber-stamp mark over each fixed seat stub, slightly rotated (`+ wpe[0]`, `+ wpe[1]`, `+ wpe[2]`), with a red double-ended arrow between seats 0 and 2 labelled `swap`.
  2. Blue curly brace under the stamped output values labelled `dim 0 only` so nobody reads three numbers as the whole vector.
  3. Pencil bag sketch beside the stamps-off readout, with all three base numbers inside and a small arrow `order changed` crossing it out.
  4. Paper tape strip along the rail labelled `seats hold the stamps, not the cards`, with a small arrow pointing to the fixed ticket stub.
- **Avoid:**
  - Do not say the unstamped outputs are the same array; the exact array is reordered. The bag (multiset) of base rows is the same, while with stamps the rows themselves differ.
  - Do not animate or imply the stamp moves with a token card; the card slides, the seat ticket and its stamp stay put.
  - Do not introduce sinusoidal position encodings; GPT-2 uses a learned `wpe` table of 64 rows for Tiny GPT-2.
  - Do not confuse token id (`100`) with seat number (`0`, `1`, `2`), and do not mention attention scores yet; Lesson 3 owns that.
  - Do not repeat 2.0's card-catalog cabinet or mini-grid fingerprint strip as the main composition; this scene is a rail card with ticket stubs.
- **Implementation hints:**
  - Component `PositionRail.tsx`; state `swapped` and `stamped`; derive `order = swapped ? ["man","bites","dog"] : ["dog","bites","man"]`, `base = {dog: 1, bites: 2, man: 3}`, `stamp = [10, 20, 30]`.
  - Render the three seat stubs as a fixed background grid and token cards as an animated layer above so the seat numbers visibly stay put. Values as `stamped ? base[t] + stamp[seat] : base[t]`. For reduced motion, switch `transition` off with CSS media query; keep focus on the swap button after toggling.
  - Use `CodeBlock` (`label="embed.py"`), `ShapeTag`, `MarginNote`, `CurvyArrow`. Keep toggle and swap labels exact; mark selected/mint states without colour-only cues (ticks and words). Check tabs as buttons with `aria-expanded` and a reveal paragraph controlled by it.
  - Responsive container queries: keep the 3-seat rail horizontal at all widths (minimum 62px card width at 280px), stack controls below 420px, hide the decorative `wpe` ticket book under 420px while keeping its margin-note fact. Every button/switch/tab has a visible dashed pen-blue focus ring. Set prompts and notes in the body face; hand-letter only labels of ten words or fewer.

---

## 2.2 — Norm · "One row at a time."

- **Intro (one line, shown under the title):** Before the math grows wild, every vector is centred and measured against a ruler.
- **Why this, now:** After adding `wte` and `wpe`, a row's numbers can sit far from zero or spread too wide. LayerNorm re-centres each row and rescales it before the block touches it.
- **Main visual:**
  - **608px:** Stage is 608px wide. A horizontal steel ruler (560px) spans the top with ticks from `-4` to `+4` and a blue zero baseline. 64 narrow paper bars stand on the zero line: 6px wide, 2px gaps, height scaled at 22px per unit. In Raw mode bars use the raw row values (all positive, `0.18` to `2.79`) around a red dashed mean line at `1.54`. In Normalized mode (gamma 1, beta 0) they straddle zero from `-1.92` to `+1.78` around a mean line at `0.00`. The mean line is a sliding paper clamp. Top-left: `Raw` / `Normalized` paper toggle. Right of the ruler: stamped readouts `mean 1.54` and `std 0.70` (Raw) or `mean 0.00` and `std 1.00` (Normalized). Under the ruler: two sliders side by side, `gamma · spread` (`0.0`–`1.5`, step `0.1`, default `1.0`) and `beta · shift` (`-1.0`–`+1.0`, step `0.1`, default `0.0`), each with a ghost tick at its default and two short notes: `one slider = all 64 here` and `real gamma/beta: 64 entries each`. A selected-dimension readout strip under the bars shows `d0 · raw 2.30 -> +1.09` in Normalized mode (or `d0 · raw 2.30` in Raw).
  - **350px:** All 64 bars remain, thinning to 3px wide with 1.5px gaps (288px total) at 18px per unit (144px ruler span); ruler labels thin to `-4, -2, 0, +2, +4`. Mean/std stamps sit in one row under the bars; the toggle stays two buttons in one 44px row. Sliders stack vertically full width; the two slider notes wrap below them; the selected-dimension readout remains one line.
  - **280px:** All 64 bars remain as 2.2px bars at ~3.6px pitch (230px wide) with 15px per unit (120px ruler span); ruler labels are just `-4`, `0`, `+4`. Mean/std stamps stack as two chips; toggle spans full width with two equal 44px buttons; sliders and their two notes stack full width; selected-dimension readout stays on one line at 12px. No horizontal scroll, no omitted bars.
  - **Motion and reduced motion:** Default static pose is `Raw`, gamma `1.0`, beta `0.0`, dim 0 selected: raw bars with the mean line at `1.54` and readout `mean 1.54 / std 0.70`. Normal motion: toggling Raw -> Normalized tweens bar heights and slides the mean clamp (260ms ease-out); slider changes update within 40ms; gamma -> 0 collapses the bars onto beta over 200ms. No ambient motion. Under `prefers-reduced-motion`, toggle and slider changes apply instantly; every value and label stays present.
- **Interaction:**
  - State: `mode` (`raw | normalized`, default `raw`), `gamma` (`1.0`), `beta` (`0.0`), `dim` (`0`). The raw row is fixed, 64 values from the formula in Numbers.
  - Controls: two-button `Raw` / `Normalized` toggle (`aria-pressed` on each); `gamma` and `beta` native `<input type="range">` controls with `aria-valuetext` (`gamma 1.0`, `beta 0.0`); bars in a roving-tabindex `role="group"` where Left/Right steps the selected dimension and Home/End jumps to `d0` / `d63`; tapping a bar selects it. Sliders stay enabled in Raw mode: moving either one switches the page to Normalized first so the change is visible immediately. All buttons and sliders have 44px touch height; no drag.
  - Transitions: Normalized computes `mu = mean(raw)`, `var = mean((raw - mu)^2)`, `z = (raw - mu) / sqrt(var + 1e-5)`, `out = gamma * z + beta`; the 64 bars and live mean/std are recomputed on every gamma/beta step. Raw always shows untransformed values and raw stats. A slider move while in Raw sets `mode = "normalized"` before applying the value and announcing the result. The readout must compute from the displayed 64 numbers (`mean(out)`, `std(out)`) so `gamma = 0.5` reads `std 0.50`, and `beta = 1.0` reads `mean 1.00`. Show `-0.00` as `0.00`.
  - Feedback (`aria-live="polite"`): Raw: `Raw row: mean 1.54, std 0.70.` Normalized default: `Normalized: mean 0.00, std 1.00.` For any slider move, announce the live two-decimal values in the exact form `gamma 0.5, beta 0.0: mean 0.00, std 0.50.` (swap in the current gamma, beta, mean and std). At gamma 0: `gamma is 0: every bar sits at beta. mean 0.00, std 0.00.` For dimension moves, use the exact form `dim 0: raw 2.30, out 1.09.` with the selected index and live two-decimal values (Raw mode drops the out part: `dim 0: raw 2.30.`).
- **Copy:**
  - **Prose (86 words, including the intro; labels and feedback excluded):**
    - **Intro:** Before the math grows wild, every vector is centred and measured against a ruler.
    - **Subhead:** Centre, then rescale.
    - **Paragraph 1:** One row at a time, LayerNorm subtracts the row's mean, then divides by its standard deviation. The bars stop leaning high and spread to a steady width.
    - **Paragraph 2:** Two learned dials remain: `gamma` stretches the spread, `beta` shifts the centre. Real ones have 64 values each; here one slider moves all 64 together.
    - **Paragraph 3 (bridge):** Tiny GPT-2 uses this before attention, before the MLP, and once at the end (`eps = 1e-5`).
  - **Labels and diagram text:** toggle `Raw` / `Normalized`; ruler ticks `-4 -3 -2 -1 0 +1 +2 +3 +4`; `mean 1.54`, `std 0.70`, `mean 0.00`, `std 1.00`; mean line label `mean`; sliders `gamma · spread` (`0.0`–`1.5`) and `beta · shift` (`-1.0`–`+1.0`); notes `one slider = all 64 here` and `real gamma/beta: 64 entries each`; dimension readout `d0 · raw 2.30 -> +1.09`; `eps = 1e-5`; `illustrative row, real LayerNorm`.
  - **Feedback strings (excluded from prose):** `Raw row: mean 1.54, std 0.70.` / `Normalized: mean 0.00, std 1.00.` / `gamma 0.5, beta 0.0: mean 0.00, std 0.50.` / `gamma is 0: every bar sits at beta. mean 0.00, std 0.00.` / `dim 0: raw 2.30, out 1.09.`
- **Check yourself:**
  - **Format:** inline prediction in the flow of the page — an underlined blank inside a sentence followed by three torn-paper word chips; choosing a chip also drives the live slider, so the check is a tiny simulation, not a bordered card.
  - **Prompt:** `With beta at 0, move gamma to 0. The 64 bars go ___.`
  - **Chips / options:** `flat at 0`, `all 1s`, `twice as tall`.
  - **Answer:** `flat at 0`.
  - **Gentle nudges:** on `all 1s`: `Ones would be beta = 1. Gamma multiplies; zero times anything is zero.` On `twice as tall`: `Larger gamma stretches the bars. What does a multiplier of zero do instead?` On any chip tap, the page switches to Normalized, sets `beta = 0.0`, and slides `gamma` to `0.0` so the bars visibly flatten; wrong picks see the nudge first, then the reveal.
  - **Reveal:** `Flat at 0: gamma × z + beta = 0 × z + 0 = 0. Every value is 0.00, mean 0.00, std 0.00. Nudge gamma back to 1 to bring them back.` A mint pencil tick marks the correct chip; `Try it again` resets `gamma = 1.0` and returns to Raw (`aria-live="polite"`).
- **Python snippet:** `gpt2/norm.py` — GPT-2 LayerNorm forward over `(B, T, C)`.

```python
import numpy as np

t = np.arange(64)
raw = np.round(1.5 + 0.9 * np.sin(0.37 * t + 0.4) + 0.45 * np.cos(0.91 * t), 2)
x = np.stack([raw, -0.5 * raw + 2.0])[None, :, :]       # (B=1, T=2, C=64)
gamma = np.ones(64, dtype=np.float32)                   # ln_1 gamma, (64,)
beta = np.zeros(64, dtype=np.float32)                   # ln_1 beta,  (64,)

def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

y = layer_norm(x, gamma, beta)                          # ln_f reuses this
print(x.shape, y.shape)
print(x[0, 0].mean().round(2), x[0, 0].std().round(2))
print(y[0, 0].mean().round(2), y[0, 0].std().round(2))
print(y[0, 1].mean().round(2), y[0, 1].std().round(2))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
(1, 2, 64) (1, 2, 64)
1.54 0.7
-0.0 1.0
0.0 1.0
```

  - **Point at:** `x.mean(axis=-1, keepdims=True)` / `x.var(axis=-1, keepdims=True)` (statistics run across the last axis, one row at a time; `var` is biased, `ddof=0`) and `np.sqrt(var + eps)` (the `1e-5` guard; `ln_f` calls the same function later). The second row confirms each row normalizes independently.
- **Numbers:**
  - Raw row: `t = np.arange(64)`; `raw = np.round(1.5 + 0.9*np.sin(0.37*t + 0.4) + 0.45*np.cos(0.91*t), 2)`. First 8: `[2.30, 2.40, 2.21, 1.99, 1.96, 2.13, 2.25, 2.08]`; min `0.18`, max `2.79`; mean `1.53515625` -> `1.54`; biased variance `0.4964812256`; std `0.7046142388` -> `0.70`.
  - Normalized at gamma 1, beta 0, eps `1e-5`: first 8 `[1.09, 1.23, 0.96, 0.65, 0.60, 0.84, 1.01, 0.77]`; min `-1.9232`, max `1.7809`; mean `-1.04e-17` -> `0.00`; std `0.9999899` -> `1.00`; dimension 0: `z = (2.30 - 1.53515625) / sqrt(0.4964812256 + 1e-5) = 1.0855` -> `+1.09`.
  - Slider behavior (verified): gamma `0.5`, beta `0.0` -> mean `0.00`, std `0.50`, range `[-0.96, 0.89]`; gamma `1.0`, beta `1.0` -> mean `1.00`, std `1.00`, range `[-0.92, 2.78]`; gamma `1.0`, beta `-1.0` -> mean `-1.00`, std `1.00`, range `[-2.92, 0.78]`; gamma `0.0`, beta `0.0` -> all zeros, mean `0.00`, std `0.00`; gamma `1.5`, beta `1.0` -> mean `1.00`, std `1.50`, range `[-1.88, 3.67]`; gamma `1.5`, beta `-1.0` -> range `[-3.88, 1.67]`. Fixed ruler `-4..+4` contains every slider extreme.
  - Snippet row 2: `-0.5 * raw + 2.0` has mean `1.2324` (`1.23`) and std `0.3523` (`0.35`), and normalizes to mean `0.0`, std `1.0`; printed `round` shows `0.7` and `-0.0`, so the UI uses `toFixed(2)` and maps `-0.00` to `0.00`.
  - LayerNorm parameters in Tiny GPT-2: each LN has `gamma (64,)` + `beta (64,)` = 128 params; `ln_1` + `ln_2` in 2 blocks + `ln_f` = 5 × 128 = 640 params (part of the 120,576 total). `eps = 1e-5`.
- **Hand-drawn details:**
  1. Red dashed pencil mean line with a sliding paper clamp; a blue pen arrow from the `beta` slider to the clamp labelled `shifts the centre`.
  2. Blue curly brace along the top of the bar row labelled `÷ std`, with a small arrow from the `gamma` slider to the spread labelled `stretches the spread`.
  3. Yellow-highlighted tape note stuck to the ruler's right end reading `eps = 1e-5`.
  4. Pencil zero line extended past the bars with an arrow note `0 stays 0`; on Raw mode a small red arrow note above the mean line reads `centre 1.54`.
- **Avoid:**
  - Do not call this batch norm or take statistics across tokens; LayerNorm normalizes across the 64 features of each row, separately for every `(b, t)` position.
  - Do not draw probabilities or force bars non-negative; normalized bars legitimately cross below zero.
  - Do not imply gamma and beta are single scalars in GPT-2; the sliders are teaching simplifications that move all 64 entries together.
  - Do not animate 64 bars as bouncing/jittering; one clean tween and a sliding mean clamp. Do not lose the raw values when switching modes.
  - Do not repeat a highlighter/spotlight interaction from Book 01; this is a ruler, bar row, and paper toggle. No bordered quiz card for the inline check.
- **Implementation hints:**
  - Component `NormRuler.tsx`; pure helper `layerNormRow(raw, gamma, beta, eps=1e-5)` in `src/gpt2/norm.ts` (mirrors snippet; unit-test `eps`, biased variance). State `mode`, `gamma`, `beta`, `dim`; compute `z` once from the frozen raw array, then `out` in a `useMemo`.
  - Bars as absolutely positioned `<div>`s or a single `<svg>` with 64 `<rect>`s, share scale `yToPx(y) = 100 - y * (22 or responsive)` over domain `[-4, 4]`. Mean line clamp at `yToPx(mean)`; readout `toFixed(2).replace("-0.00", "0.00")`.
  - Range inputs need visible labels, current-value text, 44px touch area, and an `onInput` handler that switches `mode` to Normalized before applying a value moved from Raw. Roving-tab bar group with a shared selected-dim readout; tap hit area at least 12px wide around each bar.
  - Use `CodeBlock` (`label="norm.py"`), `ShapeTag`, `MarginNote`, `HintMark` only if needed. Inline check chips are plain buttons inside the sentence flow; reset on `Try it again`. Responsive at 608 / 350 / 280 with container queries; zero horizontal scroll. Focus-visible dashed pen-blue ring on toggle, sliders, and selected bar; sentences in body face, only short labels hand-lettered.

---

## 2.3 — Residual · "A scratchpad that never gets erased."

- **Intro (one line, shown under the title):** Each layer reads one token's page and adds a small edit instead of replacing it.
- **Why this, now:** Attention and the MLP produce changes, not whole new tokens. GPT-2 keeps the running row intact and adds each change to it, so information from earlier steps can survive down the stack.
- **Main visual:**
  - **608px:** Stage is 608px wide. Left 330px: a long till-roll receipt with torn zigzag top and curled bottom, headed `token "cat" · id 99 · start x0`, showing `first 4 of 64 numbers` (`0.42, 1.79, -2.11, 2.00, ...`), `norm 9.00`, `cos(x, x0) 1.00`. Below the header, five cumulative lines are stacked like a running till receipt: line 0 `start`, then `attn · layer 1`, `MLP · layer 1`, `attn · layer 2`, `MLP · layer 2`; the script ends `ln_f reads this`. In Add mode every past line stays in ink and each new line carries a small gummed edit strip showing `+ strip k`, its first 4 numbers, and `norm 1.50`; the latest line shows the current cumulative first 4 numbers (`0.08, 1.32, -2.62, 2.07, ...` at step 4). In Replace mode earlier lines are ghosted, struck in red pencil, and stamped `ERASED`; the current line shows only `x = strip k` with that strip's first 4 numbers, and the header's `start x0` is crossed out. Right 250px: a two-position paper lever `Add to scratchpad` / `Replace scratchpad`. Below it, two hand-drawn gauges with dashed ghost ticks for the original signal: `norm ||x||` scale `0`–`12` with ghost at `9.00` and live marker at `9.48` (Add) or `1.50` (Replace); `cos(x, x0)` scale `0`–`1` with ghost at `1.00` and live marker at `0.95` (Add) or `0.00` (Replace); numeric stamps beside them read `norm 9.48`, `cos 0.95` or `norm 1.50`, `cos 0.00`. Under the gauges: formula slip `x = x + attn(ln_1(x))` for steps 1 and 3, `x = x + mlp(ln_2(x))` for steps 2 and 4; in Replace mode the `x +` is erased and struck through. Bottom: `Back`, `Next`, five step-tick buttons `0`–`4` with accessible names (`Step 0: start`, `Step 1: attention, layer 1`, `Step 2: MLP, layer 1`, `Step 3: attention, layer 2`, `Step 4: MLP, layer 2`), and `step 4 of 4`.
  - **350px:** Receipt sits on top at full width; each line wraps to two rows (step name + formula on the left, strip preview + norm/cos on the right). Mode toggle becomes a two-button 44px row; gauges sit side by side under the receipt (~145px each); formula slip moves directly under the gauges; Back/Next and step ticks follow.
  - **280px:** Receipt rows show step name plus `norm` and `cos`; the four-number strip previews for the active step appear on one `sample strip` line under the receipt, with the full formula on the next line. Mode toggle stacks two full-width 44px buttons; gauges stack full width; Back/Next sit side by side with ticks below and `step 4 of 4` still visible. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is Add mode, step 4: full receipt with all four strips pasted, gauges at `norm 9.48` / `cos 0.95` with ghost ticks at `9.00` / `1.00`, formula `x = x + mlp(ln_2(x))`. Normal motion: Next pastes the next strip with a 180ms slide-and-settle; Back lifts a strip away; switching Add/Replace recomputes the same step, strikes/ghosts rows, and eases gauge markers (200ms). No loop. Under `prefers-reduced-motion`, every change is instant and the default pose already contains the whole receipt and gauge state.
- **Interaction:**
  - State: `mode` (`add | replace`, default `add`), `step` (`0..4`, default `4`). The visual is one token's row `(1, 1, 64)`; in the batch route it is `(B, T, 64)`.
  - Fixed illustrative vectors: `x0` (step 0) and four 64-number edit strips `e1..e4` from the recipe in Numbers. Add at step `k`: `x_k = x0 + e1 + ... + ek` (`x_0 = x0`). Replace at step `k >= 1`: `x_k = ek` (each sublayer overwrites `x` with its strip; at step 0 `x_0 = x0`). `norm = round(||x_k||, 2)`; `cos = round((x_k · x0) / (||x_k|| ||x0||), 2)`.
  - Controls: two mode buttons (or one lever with two labelled ends) `Add to scratchpad` / `Replace scratchpad`; `Back` and `Next` buttons, disabled at steps 0 and 4 respectively; five step-tick buttons `0`–`4`, active tick marked with `aria-current="step"`. All 44px, Enter/Space and tap; no drag. Step ticks and Back/Next change `step`; mode can be toggled at any step.
  - Transitions: stepping shows lines `0..step` in ink (future lines stay as faint dotted label stubs so layout does not jump). In Add mode past lines remain fully legible; in Replace mode lines above the current one show `ERASED`, and at step `>= 1` the current line shows the active edit strip. Toggling Replace at step 0 shows the nudge `Step forward to see what replacing erases.` and leaves gauges at `9.00 / 1.00`; pressing Next then applies Replace at step 1.
  - Feedback (`aria-live="polite"`), exact strings by state:
    - Add step 0: `Step 0 of 4, start: norm 9.00, cos 1.00 with x0. Original signal still in the row.`
    - Add step 1: `Step 1 of 4, add: norm 9.13, cos 0.99 with x0. Original signal still in the row.`
    - Add step 2: `Step 2 of 4, add: norm 9.19, cos 0.98 with x0. Original signal still in the row.`
    - Add step 3: `Step 3 of 4, add: norm 9.31, cos 0.97 with x0. Original signal still in the row.`
    - Add step 4: `Step 4 of 4, add: norm 9.48, cos 0.95 with x0. Original signal still in the row.`
    - Replace step 0: `Step forward to see what replacing erases.`
    - Replace step 1: `Step 1 of 4, replace: norm 1.50, cos 0.00 with x0. Original row erased.`
    - Replace step 2: `Step 2 of 4, replace: norm 1.50, cos 0.00 with x0. Original row erased.`
    - Replace step 3: `Step 3 of 4, replace: norm 1.50, cos 0.00 with x0. Original row erased.`
    - Replace step 4: `Step 4 of 4, replace: norm 1.50, cos 0.00 with x0. Original row erased.`
    - Stepping Back in Add mode repeats that step's Add string.
- **Copy:**
  - **Prose (96 words, including the intro; labels and feedback excluded):**
    - **Intro:** Each layer reads one token's page and adds a small edit instead of replacing it.
    - **Subhead:** The page keeps every mark.
    - **Paragraph 1:** One token's row is the page. Attention writes a small change; the MLP writes another. Each change is added to the running row, so the original numbers are still in the sum.
    - **Paragraph 2:** Two Tiny GPT-2 layers make four edits: attention, MLP, attention, MLP. After the last one, `ln_f` reads a row that still carries the start.
    - **Paragraph 3:** Replacing throws the page away after every step. Adding lets the signal survive.
    - **Bridge:** This running page is the residual stream.
  - **Labels and diagram text:** receipt header `token "cat" · id 99 · start x0`; `first 4 of 64 numbers`; `norm 9.00`, `cos(x, x0) 1.00`; line labels `0 · start`, `1 · attn · layer 1`, `2 · MLP · layer 1`, `3 · attn · layer 2`, `4 · MLP · layer 2`, `ln_f reads this`; strip tags `+ strip 1` ... `+ strip 4`, `norm 1.50`; `ERASED`; mode buttons `Add to scratchpad`, `Replace scratchpad`; gauges `norm ||x||` (`0`, `9.00`, `12`) and `cos(x, x0)` (`0.00`, `1.00`, `1.00`); numeric readouts `norm 9.48`, `cos 0.95`, `norm 1.50`, `cos 0.00`; formulas `x = x0`, `x = x + attn(ln_1(x))`, `x = x + mlp(ln_2(x))`, replace forms `x = attn(ln_1(x))`, `x = mlp(ln_2(x))`; `x0 erased`; controls `Back`, `Next`, `step 4 of 4`; `illustrative strips, real residual rule`; `sample strip` at 280px.
  - **Feedback strings (excluded from prose):** all exact step strings are listed under Interaction; the default is `Step 4 of 4, add: norm 9.48, cos 0.95 with x0. Original signal still in the row.`, and its Replace twin is `Step 4 of 4, replace: norm 1.50, cos 0.00 with x0. Original row erased.`
- **Check yourself:**
  - **Format:** spot-the-bug on two pencil-written lines taped inside the receipt's curled lower edge; the code lines themselves are the tap targets, with a red-pencil margin for the reveal. No quiz card.
  - **Prompt:** `One of these lines erases the scratchpad. Tap the bug.`
  - **Options / lines:**
    - `A   x = x + attn(ln_1(x))`
    - `B   x = attn(ln_1(x))`
  - **Answer:** `B`.
  - **Gentle nudge:** on tapping `A`: `x + keeps the old page. Which line drops everything left of the plus?` Line A gets a small pencil squiggle, not an error mark; the learner can tap again. After one miss an underlined `Show the bug` appears.
  - **Reveal:** on `B`: mint pencil tick plus `Found it. Line B overwrites x with the attention output, so x0 and every earlier edit disappear: norm 1.50, cos 0.00. Line A keeps them: after step 1, norm 9.13, cos 0.99.` (`aria-live="polite"`). `Show the bug` highlights B and shows the same reveal.
- **Python snippet:** `gpt2/block.py` — four residual adds vs one replace, shapes and signal check.

```python
import numpy as np

rng = np.random.default_rng(21)
v = rng.normal(0, 1, 64)
x0 = np.round(9.0 * v / np.linalg.norm(v), 2)      # one token's starting row
x = x0[None, None, :].copy()                       # (B=1, T=1, C=64)

def cos(a, b):
    return round(float((a.ravel() @ b) / (np.linalg.norm(a) * np.linalg.norm(b))), 2)

for step in range(4):                              # 2 layers × (attn/ln_1, MLP/ln_2)
    e = rng.normal(0, 1, 64)
    e = e - x0 * (e @ x0) / (x0 @ x0)              # edit is orthogonal to x0
    strip = np.round(1.5 * e / np.linalg.norm(e), 2)
    x = x + strip                                  # ADD: x0 stays in x
    print(step + 1, round(float(np.linalg.norm(x)), 2), cos(x, x0))
x_replace = strip[None, None, :]                   # REPLACE bug: x0 is gone
print(x.shape, x_replace.shape, round(float(np.linalg.norm(x_replace)), 2), cos(x_replace, x0))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
1 9.13 0.99
2 9.19 0.98
3 9.31 0.97
4 9.48 0.95
(1, 1, 64) (1, 1, 64) 1.5 0.0
```

  - **Point at:** `x = x + strip` (same shape `(1, 1, 64)` before and after; the add keeps `x0` in the sum, so `cos` stays near 1 and norm grows slowly) and `x_replace = strip[None, None, :]` (the replace bug: shape stays valid but the start row is gone, norm drops to 1.5 and cosine to 0.0).
- **Numbers:**
  - Two layers × two sublayers = four edits (`attn`, `MLP`, `attn`, `MLP`); `x` shape `(1, 1, 64)` for one token / `(B, T, 64)` for a batch; `ln_1`, `ln_2`, then `ln_f` once at the end (pre-LN block form, completed in Lesson 4).
  - Vector recipe (verified with NumPy): `rng = np.random.default_rng(21)`; `v = rng.normal(0, 1, 64)`; `x0 = np.round(9.0 * v / ||v||, 2)`. First 8 of `x0`: `[0.42, 1.79, -2.11, 2.00, -0.06, -0.95, -0.95, -1.28]`; `||x0|| = 9.0026 -> 9.00`. Then four times: draw `e = rng.normal(0, 1, 64)`, orthogonalize against `x0` (`e -= x0 * (e @ x0) / (x0 @ x0)`), `strip = np.round(1.5 * e / ||e||, 2)`; first 4 entries: `e1 [0.15, 0.22, -0.05, 0.04]`, `e2 [-0.43, -0.28, -0.23, -0.20]`, `e3 [0.17, -0.28, -0.10, 0.13]`, `e4 [-0.23, -0.13, -0.13, 0.10]`; each strip norm `1.50` (actual `1.5021, 1.5044, 1.4992, 1.5012`), cosine with `x0` `0.00` (actual `0.0021, -0.0002, -0.0002, 0.0008`).
  - Cumulative path (all strips are fixed illustrative vectors computed on the additive path; Replace overwrites with the same strip so the comparison isolates add vs replace):

    | step | action | Add `norm` | Add `cos` | Replace `norm` | Replace `cos` |
    | --- | --- | --- | --- | --- | --- |
    | 0 | start `x0` | 9.00 | 1.00 | 9.00 | 1.00 |
    | 1 | `attn · layer 1` | 9.13 | 0.99 | 1.50 | 0.00 |
    | 2 | `MLP · layer 1` | 9.19 | 0.98 | 1.50 | 0.00 |
    | 3 | `attn · layer 2` | 9.31 | 0.97 | 1.50 | 0.00 |
    | 4 | `MLP · layer 2` | 9.48 | 0.95 | 1.50 | 0.00 |

  - Exact unrounded checks: step 1 norm `9.1302`, cos `0.9864`; step 2 `9.1890`, `0.9800`; step 3 `9.3133`, `0.9669`; step 4 `9.4809`, `0.9499`. Each `e` is built orthogonal to `x0` before rounding; rounding moves the Replace cosine by at most `0.0021`, so it always displays `0.00`.
  - Cumulative first 4 entries: step 1 `[0.57, 2.01, -2.16, 2.04]`; step 2 `[0.14, 1.73, -2.39, 1.84]`; step 3 `[0.31, 1.45, -2.49, 1.97]`; step 4 `[0.08, 1.32, -2.62, 2.07]`.
  - Gauge scales: norm `0`–`12` linear, ghost tick `9.00`; cosine `0.00`–`1.00` linear, ghost tick `1.00`. Steps `0..4`, default step `4`. Check-yourself values: line A step 1 `norm 9.13, cos 0.99`; line B `norm 1.50, cos 0.00`.
- **Hand-drawn details:**
  1. Perforated zigzag top and curled bottom on the receipt, with a blue pen arrow from the `x0` header line to the ghost tick at `9.00` / `1.00` labelled `same direction`.
  2. Red pencil diagonal strikes and `ERASED` stamp across earlier lines in Replace mode; in Add mode those same lines keep a small mint pencil note `x0 still here` beside the header.
  3. Paper lever for `Add` / `Replace` drawn as a physical switch with a red arrow pointing to `add` when active; the active side has a pencil underline, not colour alone.
  4. Gummed strip tabs overlapping the right edge of the receipt, each with `+ strip k` and a small strip of tape; in Replace mode the `+` is crossed out with red pencil.
- **Avoid:**
  - Do not draw the residual stream as a separate box or memory beside `x`; the running row `x` is the stream. Every edit keeps shape `(B, T, C)` and adds into `x`.
  - Do not write `x = x + attn(x)` in the formula slip; use pre-LN `x = x + attn(ln_1(x))` and `x = x + mlp(ln_2(x))` so Lesson 4 stays faithful.
  - Do not show Replace dropping norm to 0; it becomes the last edit strip (`norm 1.50`, `cos 0.00`), while the original signal is gone. At step 0, nothing has been replaced yet.
  - Do not imply Back physically erases strips in Add mode; Back is only scrolling back through time, and the default static pose is the complete step-4 receipt.
  - Do not reuse 2.0's card grid or 2.1's rail composition; this is one tall receipt with margin gauge hardware, not a panel.
  - Do not claim the illustrative edit strips come from real attention/MLP weights; label `illustrative strips, real residual rule`.
- **Implementation hints:**
  - Component `ResidualReceipt.tsx`; state `mode` (`add | replace`) and `step` (`0..4`, default 4). Freeze `X0` and `EDITS[4]` generated by the recipe; precompute `statesAdd[0..4]`, `statesReplace[0..4]`, first-4 previews, `norm`, `cos` in TypeScript so UI and snippet agree to two decimals.
  - Receipt lines can be a CSS grid with five rows; render `line 0..4` and dim future lines (`> step`) to pencil stubs; in Replace mode mark lines `< step` with `ERASED`. Formula slip reads from a lookup keyed by step and mode. Mode toggle buttons: `aria-pressed`; step ticks `aria-current="step"`; disable `Back` at 0 and `Next` at 4; after mode switch at step 0 show the nudge.
  - Gauges as small SVG tick rulers with numeric text stamps, so no colour-only reading; ghost ticks for `9.00` and `1.00`; gauge mapping `norm/12` and `cos` clamped. `aria-live="polite"` announces the step summary; no canvas.
  - Use `CodeBlock` (`label="block.py"`), `ShapeTag`, `MarginNote`, `CurvyArrow`. Responsive container queries: 608 two-column `[minmax(0, 330px) minmax(0, 1fr)]`, stack at 350; at 280 collapse receipt rows to name + norm/cos and show active step's `sample strip` + formula under the receipt. Keep reduced-motion static pose complete. Focus-visible dashed pen-blue ring on every button/tick; prompts and notes in body face, only short labels hand-lettered.
