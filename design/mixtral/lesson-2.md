# Lesson 2 — One road, every token  (tab: "Shared road")

**Promise:** Before any routing, every token boards the same road: embedding lookup, RMSNorm, RoPE, and grouped attention.

**Story:** Before any router picks an expert, every token has to become a vector and pass through layers that every token shares. Chapter 2.0 pulls each id's row from one embedding table and joins the residual stream. Chapter 2.1 levels that row with RMSNorm before every sublayer, keeping its direction instead of centring it. Chapter 2.2 rotates query and key pairs by seat number so dot products feel only the gap between seats. Chapter 2.3 shares each key/value head across four query heads, keeping the KV side of attention small. Together these four stops are the dense, shared road that the router and experts of Lesson 3 ride on.

**Visual world:** Open paper with four single-apparatus workbenches, each with its own prop: a 12-stamp rubber rack and three ticket stubs feeding a residual-stream line (2.0); a small combo practice amp with speaker grille, GAIN knob, floor HUM-CANCEL footswitch, two output needles and back-panel jacks (2.1); a brass surveyor's compass with two hinged sighting arms and pencil degree arcs (2.2); and shared paint tins in a rack, each tied by a string to its numbered brushes (2.3). Palette: paper, ink, pencil, pen-blue for Q and queries, marker-red for K and keys, yellow highlight for the active control, mint for a correct check. Only the amp is one container panel; every other prop sits directly on open paper. No railway, no card catalog, no bar chart, no mixer desk, no turntable, no reading lamps.

**Code thread:** Four small modules that become the shared half of the full layer in Lesson 4: `mixtral/embed_tickets.py` (`emb (12, 8)`, `ids = [3, 7, 3]`, `x = emb[ids]`); `mixtral/rmsnorm.py` (RMSNorm beside LayerNorm on `[3, 4]`, `eps = 1e-5`); `mixtral/rope.py` (`rot2(v, pos, base=1_000_000, dim=16, pair=0)` and relative dot products); `mixtral/gqa.py` (`rep = nh // nkv`, `np.repeat(k, rep, axis=1)`, causal mask, softmax `w`, `out`). Carried names: `ids`, `x`, `emb`, `q`, `k`, `v`, `rep`, `scores/w`, `out`; canonical shapes `ids (B, T)`, `x (B, T, d)`, `q (T, nh, hd)`, `k/v (T, nkv, hd)`, `w (heads, T, T)`, `out (T, nh, hd)`; `E` stays reserved for the 8 experts.

**Real result by the end:** The learner can explain and run, in NumPy only, the four shared-road helpers: a lookup that copies one row for every matching id (`x = emb[ids]`, `np.allclose(x[0], x[2])` True; toy table 96 numbers, Tiny embedding 16,384, real embedding 131,072,000); RMSNorm on `[3, 4]` (`[0.85, 1.13]`, RMS 3.5355) beside LayerNorm (`[-1.00, 1.00]`); RoPE with `q = [1, 0]`, `k = [0.6, 0.8]`, where gap 5 gives 0.9373 at seats `(1, 6)` and `(4, 9)` and gap 7 gives −0.0732; and grouped causal attention where `rep = nh // nkv` repeats 2 KV heads across 4 query heads, returning `out (5, 4, 16)` with every attention row summing to 1.0. In real Mixtral the same sharing keeps K and V at 4,194,304 parameters each and the KV cache at 128 KiB per token.

---

## 2.0 — Tickets · "Every token boards with a vector."

- **Intro (one line, shown under the title):** Before any routing, every token id pulls its row from the shared embedding table and joins the residual stream.
- **Why this, now:** An id like `3` is only an address; no matrix can multiply it usefully. Before any norm, attention, or router touches a token, the shared embedding table turns every id into a vector that the whole layer can read.
- **Main visual:**
  - **608px:** Stage 608px, open paper, no outer panel. Left column (296px): a 12-stamp rubber rack in a 4-column × 3-row grid, stamps numbered `0`–`11` on turned wooden handles with an ink-pad base. Header over the rack: `emb · 12 stamps × 8 numbers = 96`. The stamp matching the active stub's id lifts 4px with a pen-blue ring and a small tag `row {id} lifted` (default `row 3 lifted`; text cue, not colour only). Right column (296px): three ticket stubs stacked, each a 44px-tall `<button>` with a torn left edge and a printed strip to its right:
    - stub 0: `stub 0 · seat 0 · id 3`;
    - stub 1: `stub 1 · seat 1 · id 7`;
    - stub 2: `stub 2 · seat 2 · id 3`.
    Each strip is 4 columns × 2 rows of 8 tabular numbers (2 decimals, `12px`) on ruled paper. When stub 0 and stub 2 are both stamped, a blue pen bracket joins their strips on the right with the label `same row 3 — same 8 numbers`, and pencil ticks sit on all eight numbers of both strips. Under the stubs: button `Stamp all` (44px) and the shared `Toggle` (`id="mx2-table"`, label `Table`, offText `Table hidden`, onText `Table shown`, default off). Beneath everything, a horizontal blue pen line labelled `residual stream →` runs the stage width; each stamped strip has a short connector dropping onto it, and a shape tag at the right end reads `x (3, 8)`. Empty strips show a dashed pencil rectangle and the hint label `tap a stub to print its row`.
    Switching the `Table` toggle on opens a printed reference sheet in the flow below the scene (not a nested panel): title `emb · 12 rows × 8 numbers = 96`, then 12 numbered rows `0`–`11`, eight 2-decimal values each, tabular. The active stub's row is boxed in pen-blue with a dynamic label `row {id}` (default `row 3`); any row used by stamped stubs carries a pencil note listing them (e.g. `← stub 0, stub 2` on row 3, `← stub 1` on row 7).
  - **480px:** Rack narrows to 244px (3 columns × 4 rows of stamps); stubs and strips take 236px; strip numbers stay 4 × 2 at 11px; residual line and toggles unchanged; reference sheet rows read 8 across at 11px.
  - **350px:** Rack sits above the stubs as 6 columns × 2 rows (each stamp ≥ 44px tall); the three stubs span full width with strip numbers 4 × 2; `Stamp all` becomes a full-width 44px button; the `Table` toggle sits on its own 44px row; residual line becomes a labelled arrow `x (3, 8) → residual stream` under the stubs; reference sheet wraps to rows of 4 + 4 numbers at 11px.
  - **280px:** Rack stays 4 columns × 3 rows of 44px-tall stamps. Each stub is a full-width 44px button with its strip below it as two lines of four numbers (11px tabular); bracket note stacks under strip 2; `Stamp all` and `Table` toggle are full-width 44px rows; the stream line is a short arrow labelled `residual stream →`; the reference sheet reflows to 12 labelled rows, each 4 + 4 numbers at 11px. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is the unstamped scene: active stub 0 (stamp 3 lifted, tag `row 3 lifted`), all three strips blank, table closed, all controls, labels and the residual line fully visible. Normal motion: tapping a stub lands its ink stamp and fades the 8 numbers in (200ms ease-out, slight `translateY(-4px)` settle); `Stamp all` staggers the three stamps 120ms apart; turning the `Table` toggle on unfolds the sheet in 180ms. Nothing loops. Under `prefers-reduced-motion: reduce`, every strip, bracket and sheet appears instantly; CSS animations and transitions live only inside `@media (prefers-reduced-motion: no-preference)`.
- **Interaction:**
  - State: `activeStub` (`0 | 1 | 2`, default `0`), `stamped` (`boolean[3]`, default `[false, false, false]`), `showTable` (default `false`), `check` (`idle | miss | solved | revealed`), `liveMsg`. Fixed ids `[3, 7, 3]`.
  - Controls: three stub `<button>`s (`aria-pressed={activeStub === i}`, 44px tall, labels `Stub 0: seat 0, id 3, stamp row 3` etc.); `Stamp all` `<button>` (44px); shared `Toggle` `id="mx2-table"`, label `Table`, offText `Table hidden`, onText `Table shown` (`role="switch"`; wrap it so its tap area is 44px tall). Rack stamps are decorative props (`aria-hidden="true"`); the lift animation shows the active stub's stamp being pulled from the rack.
  - Transitions: tapping stub `i` sets `activeStub = i`, sets `stamped[i] = true`, prints row `ids[i]` on strip `i`, lifts the matching rack stamp, and highlights the matching row in the open table. Tapping an already-stamped stub re-presses the same ink stamp. `Stamp all` sets all three `stamped` entries true, prints all rows (stagger only under no-preference), and draws the bracket between stubs 0 and 2. The `Table` toggle opens/closes the 12 × 8 reference sheet and boxes the active row (updating the row label to `row {id}`).
  - Announcements (`aria-live="polite"`, one status line under the strips):
    - stub tap template: `Stub {i}: id {id} → row {id}, 8 numbers; x shape (3, 8).` If the other stub with the same id is also stamped, append ` Same row as stub {j}: both copy emb[{id}].`
    - exact examples: `Stub 0: id 3 → row 3, 8 numbers; x shape (3, 8).` / `Stub 1: id 7 → row 7, 8 numbers; x shape (3, 8).` / `Stub 2: id 3 → row 3, 8 numbers; x shape (3, 8). Same row as stub 0: both copy emb[3].`
    - `Stamp all`: `All stamped: ids [3, 7, 3] → x shape (3, 8). Rows 0 and 2 match: both are emb[3].`
    - table on: `Table open: 12 rows × 8 numbers, 96 weights. Row {id} is boxed.` (default `Row 3 is boxed.`); table off: `Table closed.`
  - Keyboard and tap: stubs, `Stamp all` and `Table` are native buttons/switch; Enter/Space activate, Tab order follows stubs 0 → 2, then `Stamp all`, then `Table`, then the check stamps. No drag; tap and keyboard drive the same handlers. Check feedback replaces the same single status line while a check stamp is tapped.
- **Copy:**
  - **Prose (73 words, including the intro; labels, diagram text, check prompt and feedback strings excluded; 91 words including the check prompt):**
    - **Intro:** Before any routing, every token id pulls its row from the shared embedding table and joins the residual stream.
    - **Subhead:** One table, every id.
    - **Paragraph 1:** Real Mixtral keeps 32,000 rows of 4,096 numbers; Tiny Mixtral keeps 256 × 64. Here, 12 stamps of 8 numbers keep the sums readable.
    - **Paragraph 2:** Row 3 is stored once. Both id-3 stubs copy the same eight numbers: same vector, two seats.
    - **Bridge:** Same row, same start. Next, every sublayer levels it.
  - **Labels and diagram text:** rack header `emb · 12 stamps × 8 numbers = 96`; stamp ids `0`–`11`; active tag `row {id} lifted` (default `row 3 lifted`); stubs `stub 0 · seat 0 · id 3`, `stub 1 · seat 1 · id 7`, `stub 2 · seat 2 · id 3`; hint `tap a stub to print its row`; buttons `Stamp all`; toggle labels `Table`, `Table hidden`, `Table shown`; bracket `same row 3 — same 8 numbers`; stream line `residual stream →`; shape `x (3, 8)`; table sheet title `emb · 12 rows × 8 numbers = 96`; row labels `0`–`11`, dynamic row label `row {id}` (default `row 3`), stub notes `← stub 0, stub 2` / `← stub 1`; footer `toy 12 × 8 table · tiny emb 256 × 64 = 16,384`; pencil margin note `real emb 32,000 × 4,096 = 131,072,000` with tiny underlined `untied head too`.
  - **Feedback strings (excluded from prose):** templates and examples listed under Interaction.
- **Check yourself:**
  - **Format:** a tear-off claim slip tucked under the strip column, in the page flow, headed `claim slip`; three ink-stamp answers sit on it as real 44px-tall buttons. Tap one to stamp the slip; nothing is wrapped in a bordered quiz card.
  - **Placement:** directly below the residual line, before the snippet.
  - **Prompt:** `Token id 3 appears twice in [3, 7, 3]. After the embedding lookup, are its two rows identical?`
  - **Options / answer:** stamp 1 `Yes — same id, same row`; stamp 2 `No — different seats, different rows`; stamp 3 `Only if positions match`. **Answer: `Yes — same id, same row`.**
  - **Gentle nudges (body font, pencil squiggle, no red X, never "Wrong"):** on `No — different seats, different rows`: `Position isn't added yet — lookup happens before RoPE.` On `Only if positions match`: `RoPE comes later in the layer; the lookup table doesn't know seats.` The tapped stamp gets a small pencil squiggle and stays live.
  - **Reveal:** `Yes. x = emb[ids] fetches row 3 twice: same 8 numbers, same vector; np.allclose(x[0], x[2]) is True.` On the correct stamp a drawn mint tick and the word `stamped` appear, and the reveal is written under the slip (`aria-live="polite"`). After one miss a real underlined text button `Show answer` (≥44px tap height) appears beside the status line; pressing it stamps the correct answer and shows the same reveal.
  - **Keyboard, tap and live region:** three real `<button>`s (min 44px tall, 8px apart, Tab, Enter/Space, tap); one `role="status" aria-live="polite"` line under the slip carries the nudge and reveal, with the real `Show answer` button (≥44px tall) beside it; focus stays on the tapped stamp.
  - **Retries:** all three stamps remain enabled after a miss and can be tapped again; a miss shows only the nudge, and a correct pick leaves the mint tick and reveal in place.
- **Python snippet:** S2.0 `tickets.py` — embedding lookup copies one row per id from a shared 12 × 8 table.

```python
import numpy as np

rng = np.random.default_rng(0)
emb = rng.normal(size=(12, 8))      # 12 rows, 8 numbers each: 96 params
ids = np.array([3, 7, 3])           # the same token id appears twice
x = emb[ids]                        # (3, 8) every token reads this shared table
print(emb.shape, x.shape, emb.size)
print(np.allclose(x[0], x[2]))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
(12, 8) (3, 8) 96
True
```

  - **Point at:** `emb = rng.normal(size=(12, 8))` (12 rows × 8 numbers = 96 weights, the whole toy table), `x = emb[ids]` (fancy indexing copies one whole row per id and stacks them into `(3, 8)`), and `np.allclose(x[0], x[2])` (True: stub 0 and stub 2 both copy row 3, so their eight numbers match exactly).
- **Numbers:**
  - Toy table (Python-verified, `default_rng(0).normal(size=(12, 8))`, rounded to 2 decimals for display, `-0.00` shown as `0.00`):
    - Row 0: `[0.13, -0.13, 0.64, 0.10, -0.54, 0.36, 1.30, 0.95]`
    - Row 1: `[-0.70, -1.27, -0.62, 0.04, -2.33, -0.22, -1.25, -0.73]`
    - Row 2: `[-0.54, -0.32, 0.41, 1.04, -0.13, 1.37, -0.67, 0.35]`
    - Row 3: `[0.90, 0.09, -0.74, -0.92, -0.46, 0.22, -1.01, -0.21]`
    - Row 4: `[-0.16, 0.54, 0.21, 0.36, -0.65, -0.13, 0.78, 1.49]`
    - Row 5: `[-1.26, 1.51, 1.35, 0.78, 0.26, -0.31, 1.46, 1.96]`
    - Row 6: `[1.80, 1.32, 0.36, -1.21, 0.00, 0.66, -1.29, 0.40]`
    - Row 7: `[0.43, 0.70, -1.18, -0.66, -0.44, -1.17, 1.74, -0.50]`
    - Row 8: `[0.33, -0.26, 1.58, 1.32, 0.63, -2.20, 0.05, 0.68]`
    - Row 9: `[1.00, -0.62, 1.82, -1.32, -0.66, 0.94, 0.05, 2.00]`
    - Row 10: `[0.19, -0.63, -0.38, -1.09, -1.28, 0.63, 0.58, 1.29]`
    - Row 11: `[-0.75, 1.69, -0.29, 1.57, -0.43, -0.74, 0.25, 1.03]`
  - Toy lookup values: ids `[3, 7, 3]`, `ids` shape `(3,)`, `x` shape `(3, 8)`; stub 0 and stub 2 both print row 3 `[0.90, 0.09, -0.74, -0.92, -0.46, 0.22, -1.01, -0.21]`; stub 1 prints row 7 `[0.43, 0.70, -1.18, -0.66, -0.44, -1.17, 1.74, -0.50]`; 12 × 8 = 96; snippet prints `(12, 8) (3, 8) 96` and `True`.
  - Tiny Mixtral (canon table): embedding `256 × 64 = 16,384` parameters; `d_model = 64`; untied lm_head `256 × 64 = 16,384` more.
  - Mixtral 8x7B (config + arithmetic): embedding `32,000 × 4,096 = 131,072,000` parameters; untied lm_head another `131,072,000` (`tie_word_embeddings: false`); the two tables together hold `262,144,000` weights. The real table has 32,000 rows, not 12; the toy is illustration only.
  - Residual stream: the lookup output `x` of shape `(B, T, d)` enters the pre-norm residual stream unchanged; no position is added at lookup (RoPE acts later on Q and K, chapter 2.2).
  - Check values: `[3, 7, 3]`, row 3 twice, `np.allclose(x[0], x[2])` True.
- **Hand-drawn details:**
  1. Ink smudge under rack stamp 3 and a small ink blot on the corner of stub 2, tying the duplicate id visually to the same stamp.
  2. Blue pen bracket joining strip 0 and strip 2 on the right, hand-lettered `same row 3 — same 8 numbers`, with pencil ticks on all eight numbers in both strips.
  3. Blue connector arrows dropping from the three strips into the horizontal residual-stream line, labelled `joins the stream`.
  4. Pencil margin note `real emb 32,000 × 4,096 = 131,072,000`, with a tiny underlined `untied head too`.
- **Avoid:**
  - Do not draw a card catalog, drawers, cloakroom, punch-card maker, BPE beads or a seat-ticket rail; this scene is a rubber-stamp rack, three stubs and one stream line.
  - Do not imply position is stamped here; lookup happens before RoPE. Never say the two id-3 rows differ because of seat.
  - Do not claim rows carry human-readable "meaning" or that the output head shares weights with `emb`; Mixtral's head is untied.
  - Do not present the toy 12-piece table as real Mixtral ids or vocab; keep the `toy table` label visible.
  - No "Wrong", no red X, no colour-only duplicate highlight (the bracket and `same row 3` words carry it).
- **Implementation hints:**
  - File `src/mixtral/chapters/lesson2/Ch2_0Tickets.tsx`; styles in `src/mixtral/chapters/lesson2/lesson.css` with prefix `.mx2-`; root `.mx2-tickets` with `container-type: inline-size`. Import `./lesson.css`.
  - State: `activeStub: number`, `stamped: boolean[]`, `showTable: boolean`, `check: "idle" | "miss" | "solved" | "revealed"`, `liveMsg: string`. Freeze `IDS = [3, 7, 3] as const` and `EMB` as the 12 × 8 array of 2-decimal numbers listed above (no RNG in JS); print the snippet `CodeBlock` verbatim with its `output` prop.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, ShapeTag, MarginNote` from `../../../gpt2/kit/ui`; `Toggle` from `../../../components/Toggle`; `roughRect, roughLine, roughEllipse, roughArrow` from `../../../lib/rough`; `TINY, MIXTRAL_8X7B` from `../../data` (for the 256 × 64 and 32,000 × 4,096 notes); `./lesson.css`.
  - Stub buttons: real `<button>`s with `aria-pressed`, `aria-describedby` → one `role="status" aria-live="polite"` line; `Stamp all` a native button; `Table` uses the shared `Toggle` wrapped in a 44px-tall row. `aria-hidden` on the decorative rack art. Mint tick = inline SVG path plus the word `stamped`. Keep all animation/transitions (stamp settle 200ms, stagger 120ms, sheet unfold 180ms) inside `@media (prefers-reduced-motion: no-preference)`; static pose defined outside. No `any`, no `console.log`.
  - Responsive container queries at 480 / 350 / 280: rack `grid-template-columns: repeat(4, 1fr)` at 608 and 280, `repeat(3, 1fr)` at 480, `repeat(6, 1fr)` at 350; strip numbers `grid-template-columns: repeat(4, 1fr)`; reference-sheet rows wrap to 4 + 4 at ≤350. Only the code block may scroll horizontally.

---

## 2.1 — RMSNorm · "Same clean ruler before each stop."

- **Intro (one line, shown under the title):** Every sublayer starts with RMSNorm: divide by the row's RMS, keep the direction, multiply by a learned gain.
- **Why this, now:** A row can arrive loud or quiet, shifted high or low. RMSNorm brings it to a steady level before attention or an expert block reads it, and does so without subtracting the mean, so its signs and direction survive.
- **Main visual:**
  - **608px:** Stage 608px. Left (332px): one combo practice amp drawn as a single panel (the chapter's only container): rounded cabinet with a hatched speaker grille on the lower half, control strip across the top labelled `SHARED ROAD · LEVEL AMP`. On the control strip, left to right: three input chip buttons `[3, 4]` (default), `[3, -4]`, `[1, 1]` (44px tall, `aria-pressed`); a `GAIN γ` control: a round knob with a pointer rotated `-120°` at γ 0.5 to `+120°` at γ 2.0, arc ticks labelled `0.5`, `1.0` (bold with a pencil `×1`), `1.5`, `2.0`, and the shared `Slider` (`0.5`–`2.0`, step `0.1`, value text `γ 1.0`) directly under the knob; and two output needle meters side by side on the grille edge labelled `out 0` and `out 1`, each a small round-cornered VU-style window showing a needle over a scale from `-2.5` to `+2.5`, with a large numeric stamp underneath (`+0.85` and `+1.13` in the default state; always printed as text, sign included for positives). Below the cabinet, on the floor: the `HUM CANCEL` footswitch drawn as a pedal (44px tall), using the shared `Toggle` (`id="mx2-hum"`, label `HUM CANCEL`, offText `off · RMSNorm`, onText `on · LayerNorm (centres)`) with its switch sitting on the pedal.
    Right column (256px): live readout stack in tabular figures: `RMS 3.5355` (input row's RMS, 4 dp), `mean 3.50` (input row's mean, 2 dp), `out [0.85, 1.13]` (2 dp, `-0.00` shown as `0.00`); formula slip under it: when HUM CANCEL is off `out = x / RMS × γ`, when on `out = (x − mean) / RMS(x − mean) × γ`; footnote `eps 1e-5`; pencil margin note `real: 2 × 4,096 per layer + final 4,096`. Tucked under the readout stack: the amp's `back panel · output jacks`, a paper strip with two round jack buttons `OUT A · [0.85, 1.13]` and `OUT B · [-1.00, 1.00]` (the check; see below).
  - **480px:** Amp spans full width (cabinet ~300px tall); readouts sit below in one three-item row (`RMS`, `mean`, `out`); formula slip and footnote follow; jacks stay side by side.
  - **350px:** Stacked full width: input chips in one row of three 44px buttons; knob + `Slider` full width; `HUM CANCEL` footswitch a full-width 44px row; two output meters side by side (~140px each); readouts stacked as three lines; formula wraps onto two lines; jacks two across, 44px tall.
  - **280px:** Controls full width: chips 3 across (≥ 84px × 44px, 11px tabular labels); knob 96px wide above the full-width slider with only tick labels `0.5`, `1.0`, `2.0`; footswitch full width, 44px tall; meters two across (~128px each) with numeric stamps at 14px; readouts stacked full width; formula wraps onto two lines at 12px; `OUT A` and `OUT B` become two full-width 44px buttons stacked. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is `x = [3, 4]`, HUM CANCEL off (RMSNorm), γ = 1.0: needles at `+0.85` and `+1.13`, readouts `RMS 3.5355`, `mean 3.50`, `out [0.85, 1.13]`, formula `out = x / RMS × γ`. Normal motion: changing chip, γ or the footswitch eases the two needles and knob pointer (≤ 300ms ease-out) and the numbers swap immediately; nothing loops. Under `prefers-reduced-motion: reduce`, needles and pointer snap instantly; every value is always present as text, and all controls stay usable.
- **Interaction:**
  - State: `xIdx` (`0 | 1 | 2`, default `0`), `centre` (`boolean`, default `false` = HUM CANCEL off = RMSNorm), `gamma` (`0.5`–`2.0`, step `0.1`, default `1.0`), `check`, `liveMsg`. Input rows: `[3, 4]`, `[3, -4]`, `[1, 1]`; `eps = 1e-5`.
  - Math (pure functions in `parts.tsx` or the component): `rms(v) = sqrt(mean(v²))`; RMSNorm `out = γ · x / sqrt(mean(x²) + eps)`; LayerNorm (HUM CANCEL on) `xc = x − mean(x); out = γ · xc / sqrt(mean(xc²) + eps)` — population variance of the centred row, so `[3, 4]` centres to `[-0.5, 0.5]` and yields `[-1.00, 1.00]`, never `[-0.71, 0.71]`. Displayed stats always come from the selected input chip: `RMS` = `sqrt(mean(x²))` to 4 dp (`3.5355`, `3.5355`, `1.0000`), `mean` = `mean(x)` to 2 dp (`3.50`, `-0.50`, `1.00`); `out` values to 2 dp with `-0.00 → 0.00`.
  - Controls: three chip `<button>`s (`aria-pressed`); shared `Slider` `id="mx2-gain"`, `label="GAIN γ"`, min `0.5`, max `2.0`, step `0.1`, `valueText={`γ ${gamma.toFixed(1)}`}`, native range arrows/Home/End; drawn knob is decorative and mirrors the slider; `HUM CANCEL` uses the shared `Toggle` (`id="mx2-hum"`, label `HUM CANCEL`, offText `off · RMSNorm`, onText `on · LayerNorm (centres)`; rendered as a real `role="switch"` button) wrapped on the pedal so its tap area is 44px tall (Enter/Space/tap); two jack `<button>`s for the check. No drag-only affordance.
  - Transitions: chip → updates input, `RMS`, `mean`, `out`, needles; γ → scales `out` and the knob pointer and needles; footswitch → swaps RMSNorm/LayerNorm, swings needles to the centred output and swaps the formula slip. Verified live states: `[3, 4]` off γ 1 → `out [0.85, 1.13]`; `[3, 4]` on γ 1 → `out [-1.00, 1.00]`; `[3, 4]` off γ 2 → `out [1.70, 2.26]`; `[3, 4]` on γ 2 → `out [-2.00, 2.00]`; `[3, -4]` off γ 1 → `out [0.85, -1.13]`; `[3, -4]` on γ 1 → `out [1.00, -1.00]`; `[1, 1]` off γ 1 → `out [1.00, 1.00]`; `[1, 1]` on γ 1 → `out [0.00, 0.00]`.
  - Feedback (`aria-live="polite"`, single status line under the back-panel jacks): template `{mode}: [{a}, {b}], RMS {rms}.` with `mode` = `RMSNorm` when HUM CANCEL is off and `LayerNorm` when on; `rms` = input RMS at 4 dp; `a`, `b` = output pair at 2 dp. Exact examples:
    - `RMSNorm: [0.85, 1.13], RMS 3.5355.` (canonical default)
    - `LayerNorm: [-1.00, 1.00], RMS 3.5355.`
    - `RMSNorm: [1.70, 2.26], RMS 3.5355.`
    - `RMSNorm: [0.85, -1.13], RMS 3.5355.`
    - `LayerNorm: [1.00, -1.00], RMS 3.5355.`
    - `RMSNorm: [1.00, 1.00], RMS 1.0000.`
    - `LayerNorm: [0.00, 0.00], RMS 1.0000.`
- **Copy:**
  - **Prose (78 words, including the intro; labels, diagram text, check prompt and feedback strings excluded; 95 words including the check prompt):**
    - **Intro:** Every sublayer starts with RMSNorm: divide by the row's RMS, keep the direction, multiply by a learned gain.
    - **Subhead:** Level the row, keep its direction.
    - **Paragraph 1:** A row can be loud or quiet, positive or negative. RMSNorm divides it by its RMS, so its size becomes 1, then multiplies by a learned gain. Nothing is subtracted: signs and direction stay.
    - **Paragraph 2:** The HUM CANCEL footswitch adds LayerNorm's step: subtract the mean. Every sublayer has its own RMSNorm, plus one final norm.
  - **Labels and diagram text:** cabinet `SHARED ROAD · LEVEL AMP`; chips `[3, 4]`, `[3, -4]`, `[1, 1]`; knob `GAIN γ`, ticks `0.5`, `1.0`, `×1`, `1.5`, `2.0`; footswitch `HUM CANCEL`, states `off · RMSNorm` / `on · LayerNorm (centres)`; meters `out 0`, `out 1`; readouts `RMS 3.5355`, `mean 3.50`, `out [0.85, 1.13]`; formulas `out = x / RMS × γ` and `out = (x − mean) / RMS(x − mean) × γ`; footnote `eps 1e-5`; margin note `real: 2 × 4,096 per layer + final 4,096`; jack strip `back panel · output jacks`, jacks `OUT A · [0.85, 1.13]`, `OUT B · [-1.00, 1.00]`; footer `gain is one dial here; real γ has 64 entries (Tiny) or 4,096 (8x7B)`.
  - **Feedback strings (excluded from prose):** template and seven examples listed under Interaction.
- **Check yourself:**
  - **Format:** amp output A/B jack pick — two labelled jack sockets on the amp's back-panel strip, in the flow of the page; tap a jack to plug the probe in. Not a quiz card.
  - **Placement:** directly under the readout/formula column, before the snippet.
  - **Prompt:** `For x = [3, 4], γ = 1, eps = 1e-5, which pair is the RMSNorm output?`
  - **Options / answer:** jack A `[0.85, 1.13]`; jack B `[-1.00, 1.00]`. **Answer: `[0.85, 1.13]`.**
  - **Gentle nudge:** on `[-1.00, 1.00]`: `That's LayerNorm: it subtracts the mean (3.5) first. RMSNorm never centres.` The jack gets a pencil squiggle and stays live; no red X, never "Wrong".
  - **Reveal:** `[0.85, 1.13]: divide by RMS = √((9+16)/2 + 1e-5) ≈ 3.5355, keeping both values positive. LayerNorm would give [-1.00, 1.00].` The chosen correct jack shows a plugged-in probe, a drawn mint tick and the word `matched`, with the reveal written in the status line under the jacks (`aria-live="polite"`). After one miss a real underlined text button `Show answer` (≥44px tap height) appears beside the status line; pressing it plugs jack A and shows the same reveal.
  - **Keyboard, tap and live region:** both jacks are real `<button>`s (44px tall, ≥ 8px apart, Tab, Enter/Space, tap); one `role="status" aria-live="polite"` line under the jacks holds the nudge, reveal or scene announcement, with the real `Show answer` button (≥44px tall) beside it; focus stays on the tapped jack.
  - **Retries:** jacks stay enabled after a miss; tapping jack A again keeps the mint tick and reveal; tapping jack B after solving moves the feedback back to the nudge (retry stays open).
- **Python snippet:** S2.1 `rmsnorm.py` — RMSNorm vs LayerNorm on `[3, 4]` with `eps = 1e-5`.

```python
import numpy as np

x = np.array([3.0, 4.0])
eps = 1e-5
rms = x / np.sqrt((x**2).mean() + eps)               # no centring: signs survive
xc = x - x.mean()
ln = xc / np.sqrt((xc**2).mean() + eps)              # LayerNorm centres first
print("rms", round(float(np.sqrt((x**2).mean())), 4))
print("RMSNorm", rms.round(2).tolist(), "LayerNorm", ln.round(2).tolist())
```

  - **Expected output (verified with `python3` + NumPy):**

```text
rms 3.5355
RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]
```

  - **Point at:** `rms = x / np.sqrt((x**2).mean() + eps)` (no `x - x.mean()` and no beta: both values stay positive; divide `[3, 4]` by RMS `3.5355` and you get `[0.85, 1.13]`), `xc = x - x.mean()` with `ln = xc / np.sqrt((xc**2).mean() + eps)` (the centring step: `[3, 4]` becomes `[-0.5, 0.5]`, then `[-1.0, 1.0]`), and the printed `RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]` (the snippet prints LayerNorm at 1 dp; the jacks show 2-dp `[-1.00, 1.00]` to line up with `[0.85, 1.13]`).
- **Numbers:**
  - `eps = 1e-5` (`MIXTRAL_8X7B.rmsEps`; Tiny Mixtral uses the same `1e-5`); both norms are pre-norm (applied to the sublayer input).
  - `[3, 4]`: mean `3.50`; RMS `sqrt(12.5) = 3.5355339…` → `3.5355`; RMSNorm γ 1: `[0.848528, 1.131371]` → `[0.85, 1.13]`; LayerNorm γ 1 (population variance): centred `[-0.5, 0.5]`, `sqrt(0.25 + 1e-5) = 0.50001`, `[-0.99998, 0.99998]` → `[-1.00, 1.00]`. A sample-variance mistake would give `[-0.71, 0.71]`; never show or imply that value.
  - `[3, -4]`: mean `-0.50`; RMS `3.5355`; RMSNorm γ 1 `[0.85, -1.13]`; LayerNorm γ 1 `[1.00, -1.00]`; RMSNorm γ 2 `[1.70, -2.26]`; LayerNorm γ 2 `[2.00, -2.00]`.
  - `[1, 1]`: mean `1.00`; RMS `1.0000`; RMSNorm `[1.00, 1.00]` at γ 1 (`[2.00, 2.00]` at γ 2); LayerNorm `[0.00, 0.00]` for every γ (the `eps` guard keeps the denominator finite).
  - Gain sweep on `[3, 4]` (all verified): RMSNorm γ 0.5 `[0.42, 0.57]`, γ 1.5 `[1.27, 1.70]`, γ 2.0 `[1.70, 2.26]`; LayerNorm γ 0.5 `[-0.50, 0.50]`, γ 1.5 `[-1.50, 1.50]`, γ 2.0 `[-2.00, 2.00]`. All outputs lie inside the meter range ±2.5.
  - Norm counts (canon + arithmetic): every layer has 2 RMSNorms (one before attention, one before the expert block) plus 1 final norm before the untied head. Tiny: `2 × 64 = 128` per layer, final `64`, total `2 × 128 + 64 = 320` (included in the 255,296). Real: `2 × 4,096 = 8,192` per layer, final `4,096`, total `32 × 8,192 + 4,096 = 266,240`. RMSNorm has a gain (weight) only, no bias and no beta.
  - Provenance: canon table (norm = RMSNorm eps 1e-5; no biases; pre-norm); config `rms_norm_eps: 1e-5`; all readout values Python-verified above.
- **Hand-drawn details:**
  1. Footswitch tag `HUM CANCEL` with a pencil arrow to the formula slip reading `subtract mean`; when the switch is off, a small crossed-out `− mean` pencil doodle sits beside `RMSNorm`.
  2. Chalk `×1` tick on the knob arc at γ 1.0 with a small pencil note `real gain has 64 entries` (and `4,096` at 8x7B beside it).
  3. Rubber-stamp `eps 1e-5` across the corner of the knob plate.
  4. Pencil bracket under the two output meters labelled `RMS 3.5355` with an arrow into the formula slip, and a small hand-lettered `no mean here` pointing at the denominator when HUM CANCEL is off.
- **Avoid:**
  - Do not reuse GPT-2 2.2's steel ruler, wobbly bar stack, sliding mean clamp or gamma/beta two-slider row; there are no bars and no ruler in this scene.
  - Do not look like Llama 3 2.1's studio compressor faceplate: no brass rack ears, no single TENSION VU with ghost tick, no dot-trace sheet, no rocker, no beta. This is one combo practice amp with grille, gain knob, floor footswitch, two output needles and back-panel jacks.
  - Never say RMSNorm subtracts the mean or centres the row; never use `[-0.71, 0.71]` for LayerNorm on `[3, 4]`.
  - Do not let needle position carry information alone: numeric stamps and the readout stack always show the values.
  - Do not imply `eps` visibly changes the outputs; it is only the denominator guard.
- **Implementation hints:**
  - File `src/mixtral/chapters/lesson2/Ch2_1RmsNorm.tsx`; styles in `lesson.css` with `.mx2-` prefix; root `.mx2-rmsnorm` (`container-type: inline-size`). Optionally put pure helpers in `lesson2/parts.tsx`.
  - State: `xIdx: 0 | 1 | 2` (default 0), `centre: boolean` (default `false`), `gamma: number` (default `1`), `check`, `liveMsg`. Constants `XS = [[3, 4], [3, -4], [1, 1]] as const`, `EPS = MIXTRAL_8X7B.rmsEps`.
  - Pure helpers: `rmsRow(x)`, `rmsNorm(x, gamma, eps)`, `layerNorm(x, gamma, eps)` (centre with population variance: `xc = x - mean; xc / sqrt(mean(xc**2) + eps) * gamma`), `fmt2(v)` normalising `-0.00` → `0.00`, `fmt4(v)`. Derive `out`, `inputRms`, `inputMean` in `useMemo`; build boundary nudge/reveal from the exact check strings above.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, MarginNote` from `../../../gpt2/kit/ui`; `Slider` from `../../../components/Slider`; `Toggle` from `../../../components/Toggle`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough`; `TINY, MIXTRAL_8X7B` from `../../data` (derive the gain-entry counts `64` / `4,096` from `TINY.dModel` / `MIXTRAL_8X7B.dModel` and `EPS = MIXTRAL_8X7B.rmsEps`; no unused imports); `./lesson.css`.
  - Knob visual: SVG arc + tick marks with seeded `roughLine` (`"mx2-knob-arc"`), pointer `<g>` rotated inline `-120 + ((gamma - 0.5) / 1.5) * 240` degrees; the real control is the shared `Slider` (`id="mx2-gain"`, label `GAIN γ`, min `0.5`, max `2.0`, step `0.1`, minLabel `0.5`, maxLabel `2.0`, valueText `γ ${gamma.toFixed(1)}`). Scope CSS so the range input is 44px tall with an enlarged thumb. Put `transition: transform 200ms ease-out` on the pointer and `transition: transform 300ms ease-out` on needles only inside `@media (prefers-reduced-motion: no-preference)`.
  - Needles: SVG `aria-hidden="true"` with needles rotated in `[-60°, +60°]` mapping value `[-2.5, +2.5]`; numeric stamps are HTML text. HUM CANCEL: shared `Toggle` (`id="mx2-hum"`, label `HUM CANCEL`, offText `off · RMSNorm`, onText `on · LayerNorm (centres)`) with its switch on the pedal art and its tap area wrapped to 44px tall. Chips and jacks are native `<button>`s with `aria-pressed` on chips; single `role="status" aria-live="polite"` line under the jacks; mint tick SVG + word `matched`. Container queries at 480 / 350 / 280; no horizontal scroll.

---

## 2.2 — RoPE · "Rotate by seat number."

- **Intro (one line, shown under the title):** Position is not added here. Query and key rows are rotated by an angle proportional to the token's seat.
- **Why this, now:** Attention scores come from a dot product between a query and a key. Rotating each pair inside Q and K by an angle set by seat makes that dot product depend on the gap between seats, with no position table added anywhere.
- **Main visual:**
  - **608px:** Stage 608px. Left column (300px): a brass surveyor's compass — a round dial 216px across with a brass rim, degree ticks every 30°, labels `0°`, `90°`, `180°`, `270°`, a dotted pencil baseline pointing east at `0°`, and one brass pin at the centre. Two hinged sighting arms pivot on the pin and are 100px long (both unit length since `q = [1, 0]`, `k = [0.6, 0.8]`): the pen-blue **Q arm** starts at `0°` and turns counter-clockwise to `qPos × step` radians; the marker-red **K arm** starts at `53.13°` (the direction of `[0.6, 0.8]`) and turns to `53.13° + kPos × step` radians. Each arm carries a small flag label at its tip (`Q · seat 1`, `K · seat 6`); a pencil arc between the two arms is labelled `angle between arms → q · k`; the pin label reads `pair {pair} · dim 16` (default `pair 0 · dim 16`). Under the compass, inside the same left column, sit the three compass-margin claims (the check, see below). Right column (288px): two-button selectors at top: `pair 0` / `pair 1` (default `pair 0`) and `base 1,000,000` / `base 10,000` (default `base 1,000,000`), each button 44px tall with `aria-pressed`; then `Q seat` and `K seat` controls, each a row of `−` button, shared `Slider` (`0`–`15`, step `1`, default `1` and `6`), `+` button; big tabular readout `q · k = 0.9373`; rotated-pair readouts `rot q [0.540, 0.841]` and `rot k [0.800, 0.600]` (3 dp, while `q · k` shows 4 dp); step strip `step = 1.000 rad/seat`; formula strip `angle = pos × base^(−2·pair/dim)` with `dim = 16`; note `q = [1, 0] · k = [0.6, 0.8]`; footer `seats 0–15 demo · real: 64 pairs, theta 1,000,000`.
  - **480px:** Compass 236px left; controls 236px right; `rot q` / `rot k` readouts wrap onto one line each; formula strip wraps to two lines.
  - **350px:** Compass centred (196px) on top with arm flags and the pencil arc; margin claims stack under the compass; controls span full width below: pair and base selectors as two 44px rows, each seat control as `−` / slider / `+` on one row, readouts and strip stacked.
  - **280px:** Compass 160px centred with degree labels only `0°` and `180°` (ticks stay); arm flags shorten to `Q 1` / `K 6` with the full labels as aria text; claims are three stacked full-width 44px buttons; pair and base selectors each two buttons across on 44px rows; each seat row is `−` (36px min) / native range / `+` (36px min) with the value shown above; `q · k = 0.9373` on one line at 18px; other readouts stack at 12px; formula wraps onto two lines. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is pair 0, base 1,000,000, Q seat 1, K seat 6: Q arm at 57.3°, K arm at 36.9° (mod 360°), dotted baseline, arc, flags, `q · k = 0.9373`, `rot q [0.540, 0.841]`, `rot k [0.800, 0.600]`, step `1.000 rad/seat`. Normal motion: changing a seat, pair or base rotates the arms smoothly (≤ 250ms ease-out) to the new angles; readouts update immediately; nothing loops. Under `prefers-reduced-motion: reduce`, the arms snap instantly to each new angle; every value is printed as text and all controls stay usable.
- **Interaction:**
  - State: `qPos` (`0`–`15`, default `1`), `kPos` (`0`–`15`, default `6`), `pair` (`0 | 1`, default `0`), `base` (`1_000_000 | 10_000`, default `1_000_000`), `check`, `liveMsg`. Fixed `q = [1, 0]`, `k = [0.6, 0.8]`, `dim = 16`.
  - Math: `step = base ** (-2 * pair / 16)` radians per seat; `rot2(v, pos)` uses angle `pos * step`; Q arm angle (CCW from east) = `qPos * step`; K arm angle = `atan2(0.8, 0.6) + kPos * step`; `gap = kPos − qPos` (signed: negative when Q sits ahead of K); `dot = rot2(q, qPos) · rot2(k, kPos)`, displayed to 4 decimals (normalise `-0.0000` → `0.0000`; print `-0.0732`, `-0.2432` with a hyphen-minus). `rot q` and `rot k` show the rotated 2-number pairs to 3 decimals. `pair 0` has `step = 1` for both bases; `base` changes only pair 1 and higher.
  - Controls: `pair 0` / `pair 1` and `base 1,000,000` / `base 10,000` are native `<button>`s with `aria-pressed`; `Q seat` and `K seat` use the shared `Slider` (`id="mx2-qseat"`, `id="mx2-kseat"`, min `0`, max `15`, step `1`, `valueText={`seat ${n}`}`, minLabel `0`, maxLabel `15`), each flanked by real `−` and `+` `<button>`s (accessible names `Decrease Q seat`, `Increase Q seat`, `Decrease K seat`, `Increase K seat`; disabled at 0 / 15; 40–44px, always visible). Native range arrows work. No drag.
  - Transitions: dragging or stepping a seat moves that arm and updates `gap`, rotated vectors and `q · k`; changing pair or base re-angles both arms by the new `step` and updates the step strip (`step = 1.000 rad/seat`, `0.1778 rad/seat` at pair 1 / base 1,000,000, `0.3162 rad/seat` at pair 1 / base 10,000) and the dot. Verified values: pair 0, any base — `(1, 6) 0.9373`, `(4, 9) 0.9373`, `(1, 8) -0.0732`, `(0, 0) 0.6000`, `(15, 10) -0.5969`, `(0, 15) -0.9760`; pair 1, base 1,000,000 — `(1, 6) -0.2432`, `(1, 8) -0.5657`, `(0, 0) 0.6000`, gap −5 `0.9993`, gap 15 `-0.8991`; pair 1, base 10,000 — `(1, 6) -0.8062`, `(4, 9) -0.8062`, `(1, 8) -1.0000`, gap −5 `0.7938`.
  - Feedback (`aria-live="polite"`, single status line directly under the compass margin claims at 608px, or under the stacked controls at ≤ 350px): template `Q seat {q}, K seat {k}, gap {gap}, pair {pair}, base {base}: q · k = {dot}.` Examples: `Q seat 1, K seat 6, gap 5, pair 0, base 1,000,000: q · k = 0.9373.` / `Q seat 4, K seat 9, gap 5, pair 0, base 1,000,000: q · k = 0.9373.` / `Q seat 1, K seat 8, gap 7, pair 0, base 1,000,000: q · k = -0.0732.` / `Q seat 1, K seat 6, gap 5, pair 1, base 1,000,000: q · k = -0.2432.` / `Q seat 1, K seat 6, gap 5, pair 1, base 10,000: q · k = -0.8062.` Check feedback writes into the same single status region.
- **Copy:**
  - **Prose (85 words, including the intro; labels, diagram text, check prompt and feedback strings excluded; 105 words including the check prompt):**
    - **Intro:** Position is not added here. Query and key rows are rotated by an angle proportional to the token's seat.
    - **Subhead:** Turn the arms, keep the gap.
    - **Paragraph 1:** Nothing is added to `x`. Only Q and K turn, pair by pair, by `seat × base^(−2·pair/dim)` radians; V stays put. Pair 0 turns 1 radian per seat (base doesn't matter); pair 1 turns 0.1778 or 0.3162.
    - **Paragraph 2:** Slide both seats forward three and both arms turn further, yet only the gap between their angles matters: `q · k` stays 0.9373.
  - **Labels and diagram text:** arm flags `Q · seat 1`, `K · seat 6`; pin label `pair {pair} · dim 16` (default `pair 0 · dim 16`); degree labels `0°`, `90°`, `180°`, `270°` (only `0°`, `180°` at 280px); arc note `angle between arms → q · k`; selectors `pair 0`, `pair 1`, `base 1,000,000`, `base 10,000`; sliders `Q seat`, `K seat`; stepper names `Decrease Q seat`, `Increase Q seat`, `Decrease K seat`, `Increase K seat`; readouts `q · k = 0.9373`, `rot q [0.540, 0.841]`, `rot k [0.800, 0.600]`, `step = 1.000 rad/seat`; formula `angle = pos × base^(−2·pair/dim)`, `dim = 16`; note `q = [1, 0] · k = [0.6, 0.8]`; stamp `no position added`; footer `seats 0–15 demo · real: 64 pairs, theta 1,000,000`; range ends `0`, `15`.
  - **Feedback strings (excluded from prose):** template and five examples listed under Interaction.
- **Check yourself:**
  - **Format:** compass margin claim pick — three pencil-written claims sit in the compass's margin beneath it (in the flow of the page, left-aligned, not a card); each claim is a 44px-tall `<button>` in body/handwriting style, and tapping one draws a hand-drawn pencil circle around it.
  - **Prompt:** `Query sits at seat 1, key at seat 6. Slide both forward +3 seats. What happens to their dot product?`
  - **Options / answer:** claim 1 `Unchanged — 0.9373`; claim 2 `It changes — both rotate faster`; claim 3 `It doubles`. **Answer: `Unchanged — 0.9373`.**
  - **Gentle nudges:** on `It changes — both rotate faster`: `Both arms turn further, but by the same amount: only the gap (5 seats) matters.` On `It doubles`: `Rotation preserves length; the dot product depends on the angle between the arms, not their seat numbers.` The tapped claim gets a small pencil squiggle and stays live; no red X, never "Wrong".
  - **Reveal:** `Unchanged: gap 5 gives 0.9373 for seats (1, 6) and (4, 9). Gap 7 gives -0.0732.` On the correct claim a mint tick is drawn beside it with the word `circled`, and the reveal appears in the status line (`aria-live="polite"`). After one miss a real underlined text button `Show answer` (≥44px tap height) appears beside the status line; pressing it circles the correct claim and shows the same reveal.
  - **Keyboard, tap and live region:** three real `<button>`s (44px tall, ≥ 8px apart, Tab, Enter/Space, tap); one `role="status" aria-live="polite"` line below the margin claims at 608px (below the stacked controls at ≤350px) carries nudge, reveal and scene announcements, with the real `Show answer` button (≥44px tall) beside it; focus stays on the chosen claim. The compass SVG is `aria-hidden="true"`; every value it shows is repeated in the text readouts.
  - **Retries:** all claims stay enabled after a miss; a later correct tap replaces the nudge with the reveal and mint tick.
- **Python snippet:** S2.2 `rope.py` — 2-D RoPE rotation for pair 0 with `base = 1_000_000`, `dim = 16`, and gap-only dot products.

```python
import numpy as np

def rot2(v, pos, base=1_000_000, dim=16, pair=0):
    ang = pos * base ** (-2 * pair / dim)         # pair 0: angle = pos radians
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q = np.array([1.0, 0.0])                          # query's first pair
k = np.array([0.6, 0.8])                          # key's first pair
print("rotate 0.5:", np.round(rot2(q, 0.5), 3).tolist())
a = rot2(q, 1) @ rot2(k, 6)                       # gap 5
b = rot2(q, 4) @ rot2(k, 9)                       # gap 5, both shifted by +3
c = rot2(q, 1) @ rot2(k, 8)                       # gap 7
print(round(float(a), 4), round(float(b), 4), round(float(c), 4))
```

  - **Expected output (verified with `python3` + NumPy):**

```text
rotate 0.5: [0.878, 0.479]
0.9373 0.9373 -0.0732
```

  - **Point at:** `ang = pos * base ** (-2 * pair / dim)` (pair 0 makes the exponent 0, so `ang = pos` radians regardless of base), `return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])` (a 2-D rotation of one pair; it preserves length), and the three dots: `a` at `(1, 6)` and `b` at `(4, 9)` both have gap 5 and both print `0.9373`, while `c` at `(1, 8)` has gap 7 and prints `-0.0732`.
- **Numbers:**
  - Toy vectors: `q = [1, 0]` (arm base angle `0°`, unit length), `k = [0.6, 0.8]` (base angle `atan2(0.8, 0.6) = 53.13°`, unit length), `dim = 16`; `base` options `1,000,000` and `10,000`; `pair 0` and `pair 1`; seats `0–15`.
  - Step angles: pair 0 = `1.0000 rad/seat` (57.30° per seat) for both bases; pair 1 = `1,000,000^(−2/16) = 0.1778 rad/seat` (10.19° per seat) and `10,000^(−2/16) = 0.3162 rad/seat` (18.12° per seat).
  - Default pose seats `(1, 6)`, pair 0: Q arm at `57.30°`; K arm base `53.13° + 343.77° = 396.90° ≡ 36.90°`; arm separation `20.39°`; `rot q = [0.54030, 0.84147] → [0.540, 0.841]`; `rot k = [0.79963, 0.60049] → [0.800, 0.600]`; `q · k = 0.9373` (`0.93730…`).
  - Snippet anchor: `rot2(q, 0.5)` = `[0.8776, 0.4794]` → `[0.878, 0.479]`; gap 5 at `(1, 6)` and `(4, 9)` = `0.9373`; gap 7 at `(1, 8)` = `-0.0732` (`-0.07325…`).
  - Verified table for the interactive readout (4 dp; Python-checked):
    - pair 0, both bases: `(0, 0) 0.6000`; `(1, 6) 0.9373`; `(4, 9) 0.9373`; `(1, 8) -0.0732`; `(15, 10) -0.5969`; `(0, 15) -0.9760`.
    - pair 1, base 1,000,000: `(0, 0) 0.6000`; `(1, 6) -0.2432`; `(4, 9) -0.2432`; `(1, 8) -0.5657`; `(15, 10) 0.9993`; `(0, 15) -0.8991`.
    - pair 1, base 10,000: `(0, 0) 0.6000`; `(1, 6) -0.8062`; `(4, 9) -0.8062`; `(1, 8) -1.0000` (raw `-0.99999975`); `(15, 10) 0.7938`; `(0, 15) 0.8182`.
  - Real config: `rope_theta = 1,000,000` (`MIXTRAL_8X7B.ropeTheta`); real `head_dim = 128` → `64` pairs; Tiny `head_dim = 16` → `8` pairs (the demo dial and snippet use pair 0 and pair 1 of 8); context `32,768` real / `64` tiny. RoPE is applied to Q and K only, never V; no position vector is added to `x`.
  - Provenance: canon table (RoPE theta 1,000,000, no bias, causal GQA) and config (`rope_theta: 1000000.0`); all dots and rotated pairs Python-verified.
- **Hand-drawn details:**
  1. Pencil degree arcs at the compass pin: one from the dotted 0° baseline to the Q arm labelled `+57.3°`, and one from a pencil tick at 53.1° (K's start direction) to the K arm labelled `+343.8°` K turn.
  2. Brass plate riveted to the compass base, hand-lettered `angle = pos × base^(−2·pair/dim)`.
  3. Pencil margin note `both +3 → gap stays 5` with an arrow pointing to the space between the two arm flags when `kPos − qPos = 5`.
  4. Tilted rubber stamp `no position added` across the compass rim, with a small pencil arrow `nothing added to x`.
- **Avoid:**
  - No added position vector and no `x = x + pos[seat]`; no seat-ticket stamps (GPT-2 2.1) and no turntable, platter, vinyl or listening-desk protractor (Llama 3 2.2); this is a brass surveyor's compass with hinged sighting arms.
  - Do not rotate or otherwise touch V; only Q and K rotate.
  - Do not say pair 0 depends on `base`; its exponent is 0, so its step is 1 rad/seat for both bases. `base` only changes pair 1 and higher. Do not use the raw coordinate index in the exponent; the pair index is `0..7` over `dim = 16`.
  - Do not draw both arms from 0°: the Q vector starts at 0°, the K vector starts at 53.13° (`[0.6, 0.8]`), so arm angle = `53.13° + kPos × step`.
  - Do not claim the dot stays fixed when the gap changes: gap 5 is 0.9373, gap 7 is -0.0732.
  - No "Wrong", no red X; never rely on arm colour alone (arm flags carry `Q` / `K` and seat numbers).
- **Implementation hints:**
  - File `src/mixtral/chapters/lesson2/Ch2_2RoPE.tsx`; styles in `lesson.css` with `.mx2-` prefix; root `.mx2-rope` (`container-type: inline-size`).
  - State: `qPos` (default 1), `kPos` (default 6), `pair: 0 | 1` (default 0), `base: 1_000_000 | 10_000` (default 1_000_000), `check`, `liveMsg`. Pure helpers `stepFor(pair, base)`, `rot2(v, pos, base, pair)`, `dotAt(qPos, kPos, pair, base)`, `fmt4` (normalise `-0.0000` → `0.0000`).
  - Controls: shared `Slider` for both seats (`id="mx2-qseat"`, `id="mx2-kseat"`, label `Q seat` / `K seat`, min `0`, max `15`, step `1`, minLabel `0`, maxLabel `15`, valueText `seat ${n}`) with a `−` and `+` `<button>` on each side (40–44px, disabled at bounds, always visible). Scope CSS so each range input is 44px tall with an enlarged thumb. Selector buttons `aria-pressed`. Compass drawn in SVG with `viewBox="0 0 220 220"`, pin at `(110, 110)`, dial radius 108, arm length 100, `aria-hidden="true"`; ticks via `roughLine` seeded `"mx2-compass-rim"`, arms seeded `"mx2-arm-q"` / `"mx2-arm-k"`; no `roughArc` exists, so draw the arc as an SVG arc path (or seeded `roughLine` segments) keyed with `"mx2-arm-arc"`. SVG y points down: arm rotation in SVG is `rotate(-{deg} 110 110)` with `deg = qPos * step * 180 / Math.PI` for Q and `53.130102 + kPos * step * 180 / Math.PI` for K. Put `transition: transform 250ms ease-out` on arm groups only inside `@media (prefers-reduced-motion: no-preference)`.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, MarginNote` from `../../../gpt2/kit/ui`; `Slider` from `../../../components/Slider`; `roughLine, roughEllipse, roughRect, roughArrow` from `../../../lib/rough`; `MIXTRAL_8X7B` from `../../data` (for `ropeTheta`; no unused imports); `./lesson.css`.
  - Claim buttons: three native `<button>`s (min 44px tall, full width at 280px, `aria-describedby` → single `role="status" aria-live="polite"` line); mint tick SVG + word `circled`; reveal from exact string. At 280px compass 160px with `0°`/`180°` labels only. No horizontal scroll.

---

## 2.3 — GQA · "Eight key-value heads, thirty-two queries."

- **Intro (one line, shown under the title):** Mixtral shares each key/value head across four query heads, so the KV side of attention stays small.
- **Why this, now:** Real Mixtral has 32 query heads. Storing a separate key head and value head for each would make the K/V weights and the KV cache four times larger; sharing one KV head across four query heads keeps all 32 queries while shrinking the KV side to a quarter.
- **Main visual:**
  - **608px:** Stage 608px. Left (348px): the paint-tin rack, headed `shared tins · KV heads`. Default `Real + GQA`: 8 tins in 2 rows of 4, each tin 80px wide with a lid band labelled `KV 0` … `KV 7`; four numbered brush `<button>`s stand in a 2 × 2 cluster on each tin (each 36 × 36px with 8px gaps, label `Q0` … `Q31`, tin `k` holds `Q4k … Q4k+3`; four 80px tins with 8px gutters fit 344px of the 348px column). A hand-drawn string loops from the four brush handles of each tin to the tin's handle. The selected brush lifts 6px with a pen-blue ring and its tin gets a double ring plus a paper tag `reads KV 1`. Above the rack, the live readout line reads `Q5 → KV1 (group 4)` (default selected head: Q5). Right (244px): two selector groups, each a pair of 44px-tall buttons with `aria-pressed`: size `Tiny (4 Q / 2 KV)` / `Real (32 Q / 8 KV)` (default Real) and wiring `GQA` / `MHA (own tin per brush)` (default GQA). Below them, the numbers panel (four tabular rows): `K params 4,194,304`, `V params 4,194,304`, `attention total 41,943,040`, `KV cache / token 128 KiB`; footnote `Q and O stay 16,777,216 each` (tiny: `4,096 each`); pencil note `causal mask hides future seats`.
    - `Tiny + GQA`: rack shows 2 tins (`KV 0`, `KV 1`), each with 2 brushes (`Q0, Q1` on tin 0; `Q2, Q3` on tin 1), strings loop each pair to its tin.
    - `Real + MHA`: the rack becomes a 4-column × 8-row grid of 32 private tins (each button ~81 × 44px, two lines: small `KV k`, bold `Qk`); each brush sits in its own labelled tin and there are no strings joining brushes. Selected tin ringed; readout `Q5 → KV5 (own tin)`.
    - `Tiny + MHA`: 4 private tins in one row (`KV 0 / Q0` … `KV 3 / Q3`), readout `Q3 → KV3 (own tin)`.
  - **480px:** GQA rack keeps 2 rows of 4 tins across the full width (tins grow to ~108px, brushes 44 × 44px with 8px gaps); the two selector groups sit side by side above it; the numbers panel moves below the rack as a 2 × 2 grid of readouts (`label` over `value`); footnote wraps.
  - **350px:** GQA rack 2 rows of 4 tins (each ~80px, brush buttons 36 × 36px with 8px gaps and `Q` labels at 11px; cluster 80px); MHA real grid 4 columns × 8 rows (buttons ~80 × 44px, 8px gaps); selectors are two full-width rows of two 44px buttons; numbers panel below as four rows (`label` left, value right).
  - **280px:** GQA renders as an 8-row labelled list (tiny: 2 rows): each row has the tin tag `KV k` on the left (40px) and its 2 or 4 brush buttons `Q…` in a row on the right (buttons ≥ 40 × 40px, 8px gaps, labels 12px; `4 × 40 + 3 × 8 = 184px` fits beside the tag). MHA real renders as a 4-column × 8-row grid of labelled buttons (`KV k` small over `Qk` bold, 44px tall, ~64px wide); tiny MHA is one row of four buttons. Each number row stacks label above value; footnote wraps. Every head and tin has a visible text label at every width; no unlabelled dots.
  - **Motion and reduced motion:** Default static pose is `Real + GQA`, selected `Q5 → KV1 (group 4)`: all 8 tins, strings, lifted brush, tin ring, readout and numbers visible. Normal motion: selecting a brush lifts it and draws the tin ring in ≤ 150ms ease-out; switching size or wiring swaps the rack contents with a 150ms fade; nothing loops and nothing spins. Under `prefers-reduced-motion: reduce`, ring and lift are instant; the static pose already shows the complete default state and every control stays usable.
- **Interaction:**
  - State: `mode` (`"real" | "tiny"`, default `"real"`), `wiring` (`"gqa" | "mha"`, default `"gqa"`), `activeHead` (`number`, default `5`), `check`, `liveMsg`. Groups: real `group = 4` (`heads 32`, `kvHeads 8`), tiny `group = 2` (`heads 4`, `kvHeads 2`).
  - Mapping: in GQA `kv = Math.floor(q / group)` (contiguous groups, matching `np.repeat(k, rep, axis=1)`; `Q0–Q3 → KV0`, `Q4–Q7 → KV1`, …, `Q28–Q31 → KV7`; tiny `Q0–Q1 → KV0`, `Q2–Q3 → KV1`). In MHA every query head has its own KV head: `kv = q`.
  - Controls: every brush (GQA: labelled `Q{q}`) and every private tin (MHA: labelled `KV {q}` / `Q{q}`) is a real `<button>` with `aria-pressed={activeHead === q}`, `aria-label="Query head {q}, reads KV head {kv}"` (GQA) or `"Query head {q}, own KV head {q}"` (MHA); min target 36 × 36px (aim 40–44px at 608px), ≥ 8px apart. Two-button selector groups for size and wiring (`aria-pressed`, 44px tall). No drag.
  - Transitions: tapping a brush/tin sets `activeHead = q`, highlights the brush and its tin (or private tin), and updates the readout and numbers in place. Switching size to Tiny clamps `activeHead` to ≤ 3 (if it was above 3, set it to 3). Switching wiring keeps `activeHead` and re-renders tins, readout, and numbers. All numbers are computed from `TINY` / `MIXTRAL_8X7B`: `kvParams = dModel * kHeads * headDim`, `attn = 2 * dModel * heads * headDim + 2 * kvParams` (Q + O + K + V), `kvTokenBytes = 2 * layers * kHeads * headDim * 2` (K and V, 2 bytes bf16), where `kHeads = wiring === "gqa" ? kvHeads : heads`.
  - Exact numbers by state:
    - Real GQA: K `4,194,304`, V `4,194,304`, attention total `41,943,040`, KV cache `128 KiB` per token.
    - Real MHA: K `16,777,216`, V `16,777,216`, attention total `67,108,864`, KV cache `512 KiB` per token.
    - Tiny GQA: K `2,048`, V `2,048`, attention total `12,288`, KV cache `256 B` per token.
    - Tiny MHA: K `4,096`, V `4,096`, attention total `16,384`, KV cache `512 B` per token.
  - Readout strings: selection shows `Q{q} → KV{kv} (group {group})` in GQA, `Q{q} → KV{kv} (own tin)` in MHA. Exact examples: default `Q5 → KV1 (group 4)`; tiny GQA `Q3 → KV1 (group 2)`; real MHA `Q5 → KV5 (own tin)`; tiny MHA `Q3 → KV3 (own tin)`.
  - Feedback (`aria-live="polite"`, single status line under the rack):
    - selection template: `Q{q} → KV{kv} (group {group}). K and V each {kv} params; attention {attn}; KV cache {cache} per token.` Examples: `Q5 → KV1 (group 4). K and V each 4,194,304 params; attention 41,943,040; KV cache 128 KiB per token.` / `Q3 → KV1 (group 2). K and V each 2,048 params; attention 12,288; KV cache 256 B per token.` / `Q5 → KV5 (own tin). K and V each 16,777,216 params; attention 67,108,864; KV cache 512 KiB per token.` / `Q3 → KV3 (own tin). K and V each 4,096 params; attention 16,384; KV cache 512 B per token.`
    - selector template: `{Size}, {GQA|MHA}: {heads} query heads over {kHeads} KV heads{frag}. K and V each {kv} params; attention {attn}; KV cache {cache} per token.` where `frag` is ` (group {group})` for GQA and `, one per query head` for MHA. Examples: `Real, GQA: 32 query heads over 8 KV heads (group 4). K and V each 4,194,304 params; attention 41,943,040; KV cache 128 KiB per token.` / `Real, MHA: 32 query heads over 32 KV heads, one per query head. K and V each 16,777,216 params; attention 67,108,864; KV cache 512 KiB per token.` / `Tiny, GQA: 4 query heads over 2 KV heads (group 2). K and V each 2,048 params; attention 12,288; KV cache 256 B per token.` / `Tiny, MHA: 4 query heads over 4 KV heads, one per query head. K and V each 4,096 params; attention 16,384; KV cache 512 B per token.`
- **Copy:**
  - **Prose (90 words, including the intro; labels, diagram text, check prompt and feedback strings excluded; 101 words including the check prompt):**
    - **Intro:** Mixtral shares each key/value head across four query heads, so the KV side of attention stays small.
    - **Subhead:** One tin, four brushes.
    - **Paragraph 1:** Each paint tin is one KV head; its brushes are the query heads that read it. Mixtral 8x7B shelves 8 tins with 32 brushes, four per tin; Tiny Mixtral shelves 2 tins with 4 brushes.
    - **Paragraph 2:** Flip to MHA and every brush gets its own tin. K and V grow four times — to 16,777,216 parameters each — and the cache per token rises from 128 KiB to 512 KiB.
  - **Labels and diagram text:** rack header `shared tins · KV heads`; tin labels `KV 0` … `KV 7` (MHA real: `KV 0` … `KV 31`); brush labels `Q0` … `Q31`; readouts `Q5 → KV1 (group 4)` / `Q5 → KV5 (own tin)`; selectors `Tiny (4 Q / 2 KV)`, `Real (32 Q / 8 KV)`, `GQA`, `MHA (own tin per brush)`; panel rows `K params`, `V params`, `attention total`, `KV cache / token`; footnote `Q and O stay 16,777,216 each` / `4,096 each`; note `causal mask hides future seats`; check labels `tin lid · blank`, stamps `4`, `8`, `32`, `stamped`; footer `bf16 cache · Tiny 2 layers · real 32 layers`.
  - **Feedback strings (excluded from prose):** templates and examples listed under Interaction.
- **Check yourself:**
  - **Format:** tin-lid number stamps — three rubber number stamps `4`, `8`, `32` sit beside the paint tins, and one blank tin lid (`tin lid · blank`) waits in the flow of the page; press one stamp onto the lid to make it your answer. Not a quiz card.
  - **Placement:** directly under the numbers panel / rack, before the snippet.
  - **Prompt:** `In Mixtral 8x7B, how many query heads read each KV head?`
  - **Options / answer:** stamp `4`; stamp `8`; stamp `32`. **Answer: `4`.**
  - **Gentle nudges:** on `8`: `8 is the number of KV heads. Queries outnumber them.` On `32`: `That's all the query heads; divide by the 8 KV heads.` The tapped stamp gets a small pencil squiggle and stays live; no red X, never "Wrong".
  - **Reveal:** `4 query heads share each of the 8 KV heads (32 ÷ 8 = 4). Tiny Mixtral: 4 queries share 2 KV heads (2 each).` On the correct stamp the lid is stamped `4` with a drawn mint tick and the word `stamped`, and the reveal appears in the status line under the lid (`aria-live="polite"`). After one miss a real underlined text button `Show answer` (≥44px tap height) appears beside the status line; pressing it stamps `4` and shows the same reveal.
  - **Keyboard, tap and live region:** three real `<button>`s (≥ 44 × 44px, ≥ 8px apart, Tab, Enter/Space, tap); single `role="status" aria-live="polite"` status line under the lid carries nudge and reveal, with the real `Show answer` button (≥44px tall) beside it; focus stays on the tapped stamp.
  - **Retries:** all three stamps stay enabled after a miss; you can stamp again; the correct answer holds the mint tick and reveal.
- **Python snippet:** S2.3 `gqa.py` — repeat 2 KV heads across 4 query heads, apply the causal mask, and check attention rows with `T = 5`, `nh = 4`, `nkv = 2`, `hd = 16`.

```python
import numpy as np

T, nh, nkv, hd = 5, 4, 2, 16
rng = np.random.default_rng(0)
q = rng.normal(size=(T, nh, hd))                     # (5, 4, 16)
k = rng.normal(size=(T, nkv, hd))                    # (5, 2, 16)
v = rng.normal(size=(T, nkv, hd))
rep = nh // nkv                                       # 2 query heads share each KV head
k = np.repeat(k, rep, axis=1)                         # (5, 4, 16)
v = np.repeat(v, rep, axis=1)
s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)     # (4, 5, 5)
s = s + np.triu(np.full((T, T), -1e9), 1)             # causal mask
w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = np.einsum("hts,shd->thd", w, v)                 # (5, 4, 16)
print(k.shape, s.shape, out.shape)
print(np.round(w.sum(-1), 3).tolist())
```

  - **Expected output (verified with `python3` + NumPy):**

```text
(5, 4, 16) (4, 5, 5) (5, 4, 16)
[[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
```

  - **Point at:** `rep = nh // nkv` (4 query heads ÷ 2 KV heads = 2 query heads per shared KV head; real Mixtral: 32 ÷ 8 = 4), `k = np.repeat(k, rep, axis=1)` and `v = np.repeat(v, rep, axis=1)` (the 2 KV heads are copied along the head axis to `(5, 4, 16)`, so heads 0–1 use KV0 and heads 2–3 use KV1; nothing is stored twice — the repeat is a read pattern), `s = s + np.triu(np.full((T, T), -1e9), 1)` (causal mask hides future seats), and the printed weight sums: each of the 4 heads × 5 query rows sums to `1.0`, so `out` is `(5, 4, 16)`.
- **Numbers:**
  - Config (canon / `data.ts`): real `heads = 32`, `kvHeads = 8`, `group = 4`, `headDim = 128`, `dModel = 4,096`, `layers = 32`; tiny `heads = 4`, `kvHeads = 2`, `group = 2`, `headDim = 16`, `dModel = 64`, `layers = 2`.
  - Real GQA (Python-verified): Q `4,096 × 32 × 128 = 16,777,216`; K `4,096 × 8 × 128 = 4,194,304`; V `4,194,304`; O `16,777,216`; attention total `41,943,040`; KV per layer per token `2 × 8 × 128 × 2 = 4,096 B`; KV per token `2 × 32 × 8 × 128 × 2 = 131,072 B = 128 KiB`; at 32,768 context `4.0 GiB`.
  - Real MHA (comparison toggle only): K `4,096 × 32 × 128 = 16,777,216`; V `16,777,216` (4× GQA); attention total `67,108,864` (`4 × 16,777,216`); KV per layer `16,384 B`; KV per token `524,288 B = 512 KiB` (4×); at 32,768 context `16.0 GiB`.
  - Tiny GQA: Q/O `4,096` each; K/V `64 × 2 × 16 = 2,048` each; attention total `12,288`; KV per token `2 × 2 × 2 × 16 × 2 = 256 B`. Tiny MHA: K/V `4,096` each; attention total `16,384`; KV per token `512 B`.
  - Head mapping in GQA is contiguous, matching `np.repeat(k, rep, axis=1)`: real `kv = floor(q / 4)` (`Q0–Q3 → KV0`, `Q4–Q7 → KV1`, …, `Q28–Q31 → KV7`; so `Q5 → KV1` and `Q3 → KV0`; the seed's illustrative string `Q3 → KV1 (group 4)` was an off-by-one — use `Q5 → KV1 (group 4)` as the default readout and `Q3 → KV1 (group 2)` for tiny); tiny `kv = floor(q / 2)`. MHA `kv = q`.
  - Snippet values: `T = 5`, `nh = 4`, `nkv = 2`, `hd = 16`, seed 0; `k` after repeat `(5, 4, 16)`; `s` `(4, 5, 5)`; `out` `(5, 4, 16)`; causal weight sums `1.0` for all 4 × 5 rows.
  - Provenance: canon table (query heads 4/32, KV heads 2/8, group 2/4, head dim 16/128, layers 2/32); paper: attention is shared; all parameter and cache numbers Python-verified above.
- **Hand-drawn details:**
  1. Hand-drawn string looping the four brush handles of each tin to the tin handle (two loops and a small bow), with the pencil note `K & V stored once per group` beside the selected tin.
  2. Pencil tag tied to the numbers panel reading `128 KiB/token`, and a crossed-out pencil note `4× cache for MHA` beside the MHA selector with `512 KiB` underlined.
  3. Paper tape strip across the rack's top corner lettered `shared tins · KV heads`, plus a pencil arrow from the selected brush `Q5` to the lid `KV 1`.
  4. Round lid stamp `4` with a mint tick on the check lid, and a small pencil bracket around the four brush labels of tin 0 marked `group 4`.
- **Avoid:**
  - Do not reuse GPT-2's library slips / four reading lamps, GPT-2's per-head card copies, or BERT's round-table; do not draw a radio patch bay or jacks (1.0) and never show per-head KV copies in GQA.
  - Mixtral is GQA, not MQA: 8 KV heads real / 2 tiny, not 1. Never present MHA as Mixtral's setting; MHA is a comparison toggle only.
  - Do not claim Q or O shrink, or that query heads are merged; each query head keeps its own Q and output, and only K/V are shared across a group.
  - Do not use unlabelled dots or tiny 8px dots for heads at any width; every brush and tin carries its number.
  - Do not confuse per-layer sharing with weight sharing across layers; K/V weights are per layer.
  - No "Wrong", no red X, no colour-only grouping: strings, tin labels and the readout text carry the grouping.
- **Implementation hints:**
  - File `src/mixtral/chapters/lesson2/Ch2_3Gqa.tsx`; styles in `lesson.css` with `.mx2-` prefix; root `.mx2-gqa` (`container-type: inline-size`).
  - State: `mode: "real" | "tiny"` (default `"real"`), `wiring: "gqa" | "mha"` (default `"gqa"`), `activeHead: number` (default `5`), `check`, `liveMsg`. Pure helpers `groupOf(mode)`, `kvOf(mode, wiring, q)`, `stats(mode, wiring)` returning `{ qParams, kvParams, attn, kvTokenBytes, kvTokenLabel }` computed from `TINY` and `MIXTRAL_8X7B`; format integers with a manual comma helper (locale-free); `cacheLabel(bytes) = bytes % 1024 === 0 ? `${bytes / 1024} KiB` : `${bytes} B``.
  - Render GQA as tin racks (`<ul>` or CSS grid of tin `<div>`s, each containing a labelled group of brush `<button>`s); render MHA as a grid of 32 (real) / 4 (tiny) private-tin `<button>`s. Buttons 36–44px, `aria-pressed={activeHead === q}`, explicit `aria-label` naming query and KV head. Strings as decorative SVG (`aria-hidden`, seeded `"mx2-tin-strings"`); tin ring via `roughEllipse` or CSS outline plus the text tag `reads KV {kv}`. No `Slider` or `Toggle` here: the two selector groups are button pairs with `aria-pressed`, 44px tall.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, MarginNote` from `../../../gpt2/kit/ui`; `roughEllipse, roughLine, roughRect, roughArrow` from `../../../lib/rough`; `TINY, MIXTRAL_8X7B` from `../../data`; `./lesson.css` (no unused imports).
  - Single `role="status" aria-live="polite"` status line below the rack; check stamps are native `<button>`s with `aria-describedby`; mint tick SVG + word `stamped`; reveal from exact string. Clamp `activeHead` to `Math.min(activeHead, heads - 1)` when switching to Tiny. Transitions ≤ 150ms only inside `@media (prefers-reduced-motion: no-preference)`; static pose outside. Container queries at 480 / 350 / 280; at ≤ 350px GQA removes the tin-can art in favour of labelled rows (tin tag + brush buttons), at 608 and 480 the tin art and strings are shown; no horizontal scroll.

---

## Lesson 2 verification notes (for the lead)

- Metadata: lesson title `One road, every token`, tab `Shared road`; chapter tabs `Tickets`, `RMSNorm`, `RoPE`, `GQA`; titles and intros copied verbatim from BRIEF.md's frozen tables.
- Prose word counts (whitespace tokens, intro + subhead + paragraphs + bridge; labels, diagram text, feedback and check copy excluded): 2.0 = 73, 2.1 = 78, 2.2 = 85, 2.3 = 90; including the check prompt: 91, 95, 105, 101 — all ≤ 110.
- All four snippet blocks are verbatim from the BRIEF snippet pack (S2.0–S2.3) and were executed with `python3` + NumPy; outputs pasted exactly as printed.
- Seed correction to carry into the build: 2.3's sample readout `Q3 → KV1 (group 4)` does not match contiguous GQA grouping (`np.repeat(k, rep, axis=1)`); this blueprint uses `Q5 → KV1 (group 4)` as the default real readout and `Q3 → KV1 (group 2)` for Tiny. Check copy and answer (`4`) are unchanged from the seed.
- 2.0's live feedback says `x shape (3, 8)` rather than the seed's shorthand `ids shape (3, 8)`; `ids` is `(3,)` and the lookup output `x = emb[ids]` is `(3, 8)`. Check copy and answer are unchanged.
- 2.1 follows the corrected map note: LayerNorm on `[3, 4]` is `[-1.00, 1.00]` (population variance); `[-0.71, 0.71]` never appears; the amp readout's `mean` is the input row mean `3.50`, and `RMS` is the input row RMS `3.5355`.
- 2.2 rounded readouts use direct 3-dp rounding of raw values: `rot k = [0.79963, 0.60049] → [0.800, 0.600]` (not double-rounded via 0.6005 → 0.601); `gap = kPos − qPos` is signed; the pin label template is `pair {pair} · dim 16`.
- 2.3's GQA brush targets are 36 × 36px with 8px gaps at 608/350 (four 80px tins fit the 348px/350px width), 44 × 44px at 480, 40 × 40px at 280; MHA real private tins are 81 × 44px at 608, 80 × 44px at 350, 64 × 44px at 280. All meet the ≥36px floor and ≥8px spacing.
- 2.1 uses the shared `Toggle` for `HUM CANCEL` (id `mx2-hum`, offText `off · RMSNorm`, onText `on · LayerNorm (centres)`) on the pedal art, wrapped to 44px tap height, plus shared `Slider`; 2.0/2.1/2.2/2.3 each keep one `role="status" aria-live="polite"` line and a separate real `Show answer` button (≥44px tall). Unused `ShapeTag` imports were removed from 2.1/2.2/2.3.
- 2.0's `Table` Toggle is named consistently (no stray `Show table` button copy), row tags/labels use `{id}` templates (`row {id} lifted`, `row {id}`, `← stub …`), and the footer/margin note split is footer `toy 12 × 8 table · tiny emb 256 × 64 = 16,384` + margin note `real emb 32,000 × 4,096 = 131,072,000` with `untied head too`.
- No tick/cross glyphs in check options; the correct answer is marked only by the bold `Answer:` line in the blueprint (the learner UI draws its own SVG mint tick plus words `stamped` / `matched` / `circled`).
