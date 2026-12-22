# Lesson 2 — Numbers that behave  (tab: "Clean signals")

**Promise:** Every token pulls a clean vector: RMSNorm scales it, RoPE turns its positions, and a protected residual stream carries it forward.

**Story:** Lesson 2 follows a token out of the ticket rack and into the residual stream. The coat-check counter shows that input rows come from `emb`, while output logits dot with a separate `lm_head`; nothing is tied. A studio compressor rack then levels the row without centring it, because Llama 3's RMSNorm divides by the root-mean-square and keeps no mean and no beta. Order is not stamped on with a position table: in the harbor radio room, two turntables rotate query/key pairs so the dot product depends only on the gap between seats. Finally, on the breakwater, a climbing rope shows each sublayer reading a clean normalised copy and clipping its edit onto the untouched original.

**Visual world:** Four harbor-at-dawn workrooms drawn on open paper, each with one physically specific apparatus: a coat-check ticket counter with two brass rails (`IN · emb`, `OUT · lm_head`); a radio-station studio compressor faceplate with one VU/tension needle, a two-way rocker and a rotary gamma dial; the radio room's listening desk with two record turntables and hand-drawn protractors; and the breakwater sea wall with a continuous climbing rope, brass carabiners and woven station tags. Palette: the brief tokens (paper, ink, pencil, pen-blue, marker-red, highlight yellow, mint), with pen-blue for `emb`/`q`/attention and marker-red for `lm_head`/`k`/SwiGLU. Motifs: punched ticket holes, braided rope, protractor arcs, masking-tape notes; the compressor faceplate in 2.1 is the only container panel, everything else sits directly on paper. Differs from GPT-2: no card-catalog cabinet or drawers, no wobbly bar stack, steel ruler or gamma/beta slider row, no seat-ticket rail, no till-roll receipt, no pasted paper edit slips. Differs from neighbours: 4.2 owns two filing cabinets and 6.1 owns pallet boxes (2.0 is a two-rail coat-check rack with hanging tickets); 5.1 owns hydraulic valves and 3.2 owns a radio patch bay with head-numbered jacks (2.1 is one compressor with a needle, 2.2 is turntables with no jacks or cords); 4.1 owns fat hoses on a plugboard (2.3 is a thin continuous climbing rope with carabiners and woven cloth strips).

**Code thread:** Four small modules mirror the four chapters: `llama3/embed.py` (`emb (vocab, C)`, `x = emb[ids]`, untied `lm_head (vocab, C)`, `logits = x @ lm_head.T`); `llama3/norm.py` (`rmsnorm(x, g, eps=1e-5)` with no mean and no beta, next to `layer_norm` for contrast); `llama3/rope.py` (`rope(v, pos, base=500_000)` on adjacent pairs `(2i, 2i+1)`, one helper shared by Q and K); `llama3/block.py` (pre-norm residual `x = x + attn(rmsnorm(x, g1))`, then `x = x + swiglu(rmsnorm(x, g2))`). Shared names: `ids, x, g, q, k, emb, lm_head, g1, g2`; shapes `ids (B, T)`, `x (B, T, 64)`, one head `(D = 16,)`, `logits (B, T, 256)`. These four helpers are imported unchanged into the full Tiny Llama forward pass in Lessons 3–5 and the 8B parameter counts in Lesson 6.

**Real result by the end:** The learner can explain and run an embedding lookup with a separate output head (Tiny: 16,384 + 16,384 = 32,768 parameters; 8B: 1,050,673,152 in the two tables, the untied head adding 525,336,576), a NumPy RMSNorm on the canon row (mean 0.40, RMS 1.00, std 0.92), a RoPE helper on `D = 16` with θ = 500,000 where every gap-3 pair returns `q · k = 2.182`, and a pre-norm residual stream whose norm moves 4.69 → 4.99 → 5.31 while health stays 0.99.

---

## 2.0 — Embedding · "Every token pulls one ticket."

- **Intro (one line, shown under the title):** The embedding table is a rack of 128,256 numbered tickets; each token id picks its row.
- **Why this, now:** Lesson 1 left `x` as an empty-shaped slot `(B, T, C)` in the pipeline. Before RMSNorm or RoPE can touch it, each token id has to pull a 64-number row out of a table; and Llama 3 keeps a second, separate table at the output end, so it is worth meeting both racks now.
- **Main visual:**
  - **608px:** Stage 608px, drawn as a coat-check counter on open paper (the two brass rails are the rack; no framed panel around them). Across the top, four word-ticket tabs (44px tall, ~128px each, punched hole on the left): `harbor 104`, `dawn 100`, `was 119`, `quiet 113`, with a small note under them: `stand-in ids (first-letter codes); real Llama 3 ids differ`. Below, two horizontal brass rails, 560px wide, one above the other, each drawn with seeded rough strokes and labelled at its left end: top `IN · emb · 128,256 tickets` (pen-blue), bottom `OUT · lm_head · 128,256 tickets` (marker-red). On each rail a small fan of punched stub heads runs along the rod around the active id (`… 102 [104] 105 106 …`, with a tail stub `… 128,255` at the far end); only the active stub is pulled down to hang in full from a brass hook at the left end, so the rail always reads as one rack of 128,256 stubs. The pulled IN ticket (about 250 × 112px, tilted -1°) reads `ticket 104 · row emb[104]`, `64 numbers · first 4 shown`, and shows its four preview numbers in a 2 × 2 tabular grid; the pulled OUT ticket reads `ticket 104 · row lm_head[104]`, `64 numbers · first 4 shown`, with its own four preview numbers. Untied (default): the OUT ticket carries a marker-red stamp `separate table`, and a pencil note between the tickets reads `same shape, different weights`. Shared: a blue pencil string with a bow ties the two hooks, the OUT ticket shows the same four numbers as IN with a stamp `tied · reuses emb`, and the note reads `one table, pulled twice`. Below the rails: the switch `Share rows?` (off `off · untied`, default; on `on · tied`) and a three-line ledger:
    - untied: `8B: emb 525,336,576 + lm_head 525,336,576 = 1,050,673,152` / `separate head adds 525,336,576 · model total 8,030,261,248` / `Tiny: 16,384 + 16,384 = 32,768`;
    - tied: `8B: one shared table of 525,336,576 (emb = lm_head)` / `head adds 0 · model total 7,504,924,672 · saves 525,336,576` / `Tiny: one shared table of 16,384 · model total 108,864 · saves 16,384`.
    Footer stamp on the ledger: `illustrative values, real untied head`.
  - **480px:** Tabs stay in one row of four (~110px each); ticket cards shrink to 210px wide; tucked stub fan shortens to three heads plus `… 128,255`; ledger wraps onto four lines; everything else stays side by side.
  - **350px:** Tabs wrap 2 × 2 (44px tall, ~160px each). Rails stay stacked full width; each pulled ticket spans the width with the title on the left and its 2 × 2 preview grid (11px tabular) on the right; the tucked stub fan is replaced by a single tail label `… 128,255` tucked behind the ticket; switch becomes a full-width 44px row; ledger lines stack at 14px.
  - **280px:** Tabs stay 2 × 2 (~128px each). Each ticket stacks title over a single row of four preview numbers at 11px tabular (no overflow); rails keep their labels at 20px handwriting; stamps `separate table` / `tied · reuses emb` remain words, not colour; switch full width 44px; ledger wraps to five lines at 13px. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is `harbor 104`, untied: both tickets hanging, both preview grids, `separate table` stamp, ledger lines, `Share rows?` off. Normal motion: choosing a tab slides the old tickets off the hooks and the new ones in (180ms ease-out); toggling `Share rows?` draws the pencil bow between the hooks (160ms) and swaps the OUT preview and stamp. No loops. Under `prefers-reduced-motion: reduce` every change is instant and the default pose already contains the whole state.
- **Interaction:**
  - State: `token` (`harbor | dawn | was | quiet`, default `harbor`), `shared` (`boolean`, default `false`). Frozen rows (first 4 of 64 values from the snippet run, 3 decimals): `harbor 104` emb `[0.006, 0.006, 0.003, 0.036]` / lm_head `[0.037, -0.030, -0.007, 0.037]`; `dawn 100` emb `[-0.015, 0.014, -0.017, -0.022]` / lm_head `[0.021, 0.023, -0.032, -0.008]`; `was 119` emb `[0.008, 0.045, 0.003, 0.012]` / lm_head `[-0.015, 0.027, 0.013, -0.010]`; `quiet 113` emb `[0.007, 0.029, -0.009, 0.010]` / lm_head `[0.018, 0.011, 0.012, 0.041]`. Format each value with 3 decimals and show `-0.000` as `0.000`.
  - Controls: the four token tabs are real `<button>`s in one roving-tabindex group (Left/Right and Home/End move focus and select, Enter/Space select, tap selects; min height 44px). `Share rows?` is the shared `Toggle` (`role="switch"`, `aria-checked`, Space/Enter, 44px). No drag.
  - Transitions: picking a token replaces both tickets' ids, preview grids and aria labels. `Share rows?` off shows `lm_head[id]` on the OUT ticket and the untied ledger; on mirrors the `emb[id]` preview onto the OUT ticket, draws the pencil bow, stamps `tied · reuses emb`, and swaps to the tied ledger. The IN ticket never changes with the switch.
  - Feedback (`aria-live="polite"`, one status region): untied template `"{word}", id {id}. In: emb row {id}. Out: lm_head row {id}, a separate table. 8B tables total 1,050,673,152; the separate head adds 525,336,576.` Tied template `Share rows on: "{word}", id {id}. Out reuses emb row {id}. One shared table of 525,336,576; 8B model total 7,504,924,672.` Exact instances: `"harbor", id 104. In: emb row 104. Out: lm_head row 104, a separate table. 8B tables total 1,050,673,152; the separate head adds 525,336,576.` and `Share rows on: "harbor", id 104. Out reuses emb row 104. One shared table of 525,336,576; 8B model total 7,504,924,672.` (swap word/id for `dawn 100`, `was 119`, `quiet 113`). The two ticket cards are each a `role="group"` with `aria-label` naming the row and its four shown values; the rail illustration is `role="img"` with `aria-label="Coat-check rack: two rails of 128,256 tickets, in for emb and out for lm_head"`.
- **Copy:**
  - **Prose (90 words, including intro and subhead; labels, check text and feedback excluded):**
    - **Intro:** The embedding table is a rack of 128,256 numbered tickets; each token id picks its row.
    - **Subhead:** One id, two racks.
    - **Paragraph 1:** Each id pulls row `emb[id]` from the input rack: 4,096 numbers in Llama 3 8B, 64 in Tiny Llama. `x = emb[ids]` stacks those rows into `(B, T, C)`.
    - **Paragraph 2:** At the other end, logits dot a row of `lm_head`. Llama 3 leaves the two racks untied: same shape on both, separate weights. The second table adds 525,336,576 parameters at 8B.
    - **Bridge (sits beside the switch):** Flip Share rows? to see the bill for tying them.
  - **Labels and diagram text:** tabs `harbor 104`, `dawn 100`, `was 119`, `quiet 113`; note `stand-in ids (first-letter codes); real Llama 3 ids differ`; rails `IN · emb · 128,256 tickets`, `OUT · lm_head · 128,256 tickets`; stub heads `… 102 [104] 105 106 …` and tail `… 128,255`; ticket cards `ticket 104 · row emb[104]`, `ticket 104 · row lm_head[104]`, `64 numbers · first 4 shown`; stamps `separate table`, `tied · reuses emb`; pencil notes `same shape, different weights`, `one table, pulled twice`; switch `Share rows?`, states `off · untied` / `on · tied`; ledger lines as listed under Main visual; tape `real Llama 3: untied`; footer `illustrative values, real untied head`.
  - **Feedback strings (excluded from prose):** the two templates and their four instances listed under Interaction.
- **Check yourself:**
  - **Format:** two tear-off ticket stubs clipped to the end of the OUT rail in the flow of the page (one white stub, one cream stub; not a framed quiz panel).
  - **Placement:** directly under the ledger, left-aligned with the OUT rail.
  - **Prompt:** `Final logits are rmsnorm(x, g_f) @ ___.T. Tap the row the dot product uses.`
  - **Options / answer:** stub 1 `emb row`; stub 2 `lm_head row`. **Answer: `lm_head row`.**
  - **Gentle nudges:** on `emb row`: `Input rows come from emb. Logits need lm_head's table.` (9 words, hand face; no red mark, never marked as an error; a pencil squiggle sits beside the tapped stub, which stays live).
  - **Reveal:** on `lm_head row`, a drawn mint tick stamp lands on the stub plus body text: `lm_head: the separate (128,256,4,096) output table. In Tiny Llama, rmsnorm(x, g_f) @ lm_head.T turns (B, T, 64) into (B, T, 256) logits.` After one miss an underlined text button `Show me` appears; pressing it stamps `lm_head row` and shows the same reveal.
  - **Keyboard, tap and live region:** both stubs are real `<button>`s (min 44px tall, Tab reachable, Enter/Space, tap). The chapter has exactly one `role="status" aria-live="polite"` region (visually the line under the stubs): nudge, reveal, `Show me` and rack announcements all write into it, never into a second live region; focus stays on the tapped stub.
  - **Retries:** options are never disabled; after a miss the learner can tap either stub again, and a correct pick leaves the mint tick and reveal in place.
- **Python snippet:** `llama3/embed.py` — input lookup from `emb`, separate `lm_head`, shapes and table size for Tiny Llama.

```python
import numpy as np

rng = np.random.default_rng(0)
vocab, C = 256, 64
emb = rng.normal(0, 0.02, (vocab, C)).astype(np.float32)      # (vocab, C)
lm_head = rng.normal(0, 0.02, (vocab, C)).astype(np.float32)  # (vocab, C), separate

ids = np.array([[104, 100, 119, 113]])      # stand-in ids, (B=1, T=4)
x = emb[ids]                                # (1, 4, 64): one row per id
logits = x @ lm_head.T                      # (1, 4, 256): dot with lm_head rows

print(x.shape, logits.shape)
print(np.round(emb[104, :4], 3), np.round(lm_head[104, :4], 3))
print(emb.size + lm_head.size)
```

  - **Expected output (verified with `python3` + NumPy 2.5.4):**

```text
(1, 4, 64) (1, 4, 256)
[0.006 0.006 0.003 0.036] [ 0.037 -0.03  -0.007  0.037]
32768
```

  - **Point at:** `x = emb[ids]` (each token id copies its `(C,)` row into `x`, giving `(1, 4, 64)`), and `logits = x @ lm_head.T` (the transpose dot-products each input row with `lm_head`'s `(vocab,)` columns; `emb` and `lm_head` are two separate arrays despite the same `(256, 64)` shape, so `emb.size + lm_head.size = 32768`; row 104 reads `[0.006, 0.006, 0.003, 0.036]` on the way in and `[0.037, -0.030, -0.007, 0.037]` on the way out).
- **Numbers:**
  - Llama 3 8B (`data.ts` `LLAMA3_8B`, BRIEF canon): `vocab = 128,256`, `dModel = 4,096`, `emb = 525,336,576`, `lmHead = 525,336,576`, both tables `1,050,673,152` (= 2 × 525,336,576), `untiedExtra = 525,336,576`, `tiedParams = 7,504,924,672` (= 8,030,261,248 − 525,336,576), `params = 8,030,261,248`, `finalNorm = 4,096`. Rack rail count `128,256` follows BRIEF canon.
  - Tiny Llama (`data.ts` `TINY`, BRIEF canon): `vocab = 256`, `dModel = 64`, `emb = 16,384`, `lmHead = 16,384`, both tables `32,768` (snippet prints `32768`); tied Tiny model total `108,864` (= 125,248 − 16,384), tied Tiny saving `16,384` (arithmetic on `TINY.params`, `TINY.emb`).
  - Stand-in ticket ids (first-letter ASCII, explicitly labelled stand-ins; not real Llama 3 token ids): `harbor 104` ('h'), `dawn 100` ('d'), `was 119` ('w'), `quiet 113` ('q'). Chosen within Tiny's 0–255 lab vocab and within 128,256.
  - Snippet values (run with Python 3 + NumPy 2.5.4): `rng = default_rng(0)`; `emb` then `lm_head` drawn in that order as `normal(0, 0.02, (256, 64)).astype(float32)`; `ids (1, 4)`; `x (1, 4, 64)`; `logits (1, 4, 256)`; row-104 previews `[0.006, 0.006, 0.003, 0.036]` vs `[0.037, -0.030, -0.007, 0.037]`; `emb.size + lm_head.size = 32768`. Ticket-card previews for the other three words come from the same arrays, first 4 entries each: `dawn 100` `[-0.015, 0.014, -0.017, -0.022]` / `[0.021, 0.023, -0.032, -0.008]`; `was 119` `[0.008, 0.045, 0.003, 0.012]` / `[-0.015, 0.027, 0.013, -0.010]`; `quiet 113` `[0.007, 0.029, -0.009, 0.010]` / `[0.018, 0.011, 0.012, 0.041]` (rounded 3 decimals from the same run).
  - Design choices (not canon facts): short stub fan around the active id plus a tail stub `… 128,255` per rail, preview `first 4 of 64`, 3-decimal display, 2 × 2 grid at 608, 4 × 1 row at 280.
- **Hand-drawn details:**
  1. Blue pencil string with a bow joining the two rail hooks when `Share rows?` is on; the OUT ticket is then tied to the IN ticket visually, not just by colour.
  2. Marker-red rubber-stamp `separate table` at a slight angle across the untied OUT ticket, paired with the pencil note `same shape, different weights` between the tickets.
  3. Blue dashed arrow from the `IN · emb` rail label down to the formula-style equation `x = emb[ids]`, and a red dashed arrow from the `OUT · lm_head` rail label to the ledger's `lm_head` term.
  4. A strip of masking tape over the ledger's right end labelled `real Llama 3: untied` with a small pencil underline under `525,336,576` in the untied ledger line.
- **Avoid:**
  - Do not reuse GPT-2 2.0's card-catalog cabinet, numbered drawers or drifting-vector mini-map; this is a coat-check rack with hanging tickets on two rails. Do not reuse 4.2's filing cabinets or 6.1's pallet boxes.
  - Do not make `lm_head` look like a transposed or identical copy of `emb`: same shape, different numbers, and untied is the default because Llama 3 is untied. Only the optional toggle shows tying.
  - Do not claim real Llama 3 token ids for `harbor`, `dawn`, `was`, `quiet`; the stand-in note must stay visible. Do not print `256` as Llama 3's vocab; Tiny is 256, Llama 3 is 128,256.
  - Do not use a bordered quiz card; the check is two tear-off stubs at the rail end.
- **Implementation hints:**
  - File `src/llama3/chapters/lesson2/Ch2_0Ticket.tsx`; CSS in `./lesson.css` with `.ll2-` prefix (root `.ll2-ticket`, `container-type: inline-size`).
  - State: `token` (`"harbor" | "dawn" | "was" | "quiet"`, default `"harbor"`), `shared` (default `false`), `check` (`"idle" | "miss" | "solved"`, default `"idle"`), and one `liveMsg` string. Freeze the four preview rows as a `const ROWS` map straight from the blueprint. Derive ledger strings with `fmt`: `fmt(LLAMA3_8B.emb + LLAMA3_8B.lmHead)` = `1,050,673,152`, `fmt(LLAMA3_8B.untiedExtra)`, `fmt(LLAMA3_8B.tiedParams)`, `fmt(LLAMA3_8B.params)`, `fmt(TINY.emb + TINY.lmHead)`, `fmt(TINY.params - TINY.emb)`.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, ShapeTag, MarginNote` from `../../../gpt2/kit/ui`; `Toggle` from `../../../components/Toggle`; `Sketch` from `../../../components/Doodle`; `roughLine, roughRect` from `../../../lib/rough`; `TINY, LLAMA3_8B, fmt` from `../../data`; `./lesson.css`. Seed rail/string paths (`"ll2-rail-in"`, `"ll2-rail-out"`, `"ll2-string"`).
  - Token tabs: roving tabindex with `onKeyDown` handling ArrowLeft/ArrowRight/Home/End; tab buttons `role="tab"` inside `role="tablist"` or plain buttons with `aria-pressed` (pick one; plain buttons with `aria-pressed` and a group label is simplest). Check stubs are plain `<button>`s with `aria-describedby` pointing at the single `role="status"` feedback line; never disable after a miss. Mint tick is an inline SVG path + the word `stamped` for non-colour cue.
  - Responsive container queries at 480 / 350 / 280: preview grid `grid-template-columns: repeat(2, 1fr)` at 480+, single row of 4 at 280 with `font-variant-numeric: tabular-nums`. Gate transitions on `@media (prefers-reduced-motion: no-preference)`. No `any`, no `console.log`.

---

## 2.1 — RMSNorm · "Scale without centring."

- **Intro (one line, shown under the title):** Llama 3 drops the subtraction: RMSNorm divides a row by its root-mean-square, then a learned dial rescales it.
- **Why this, now:** A freshly pulled row can lean far from zero and vary in level (the canon row has mean 0.8 and RMS 2.0). Llama 3 wants a steady level before attention or SwiGLU reads it, but unlike GPT-2's LayerNorm it never subtracts the mean — knowing exactly what survives that choice is the point of this chapter.
- **Main visual:**
  - **608px:** Stage 608px. One studio compressor faceplate drawn on paper as a 560 × 150px rack unit (the single container panel in this lesson; readouts are stamped text on the metal face, not nested cards). Left: one round-ish `TENSION · RMS` VU meter (arc scale 0–3, ticks `0 1 2 3`, a pencil ghost tick at `2.00` labelled `in`, a live needle at the current RMS, and a numeric stamp below `RMS 1.00`). Centre: the mode rocker, two real 44px buttons `LayerNorm · subtract mean` and `RMSNorm · keep mean` (`aria-pressed`; default `RMSNorm`), and beneath it the rotary `gamma γ` dial (drawn knob with a pointer sweeping −120° to +120° from 0.5 to 2.0, tick labels `0.5`, `1.0`, `2.0`, value stamp `γ 1.00`, note `real g: 64 entries; one dial here`). Right: three readout stamps in a column: `mean 0.40`, `RMS 1.00`, `std 0.92` (default RMSNorm, γ = 1.0). Below the faceplate, the trace sheet: a faint dashed zero line, 8 hollow pencil dots joined by a dotted pencil polyline (the input row `-1.90, 2.50, 3.30, 0.70, -1.50, 0.30, 0.10, 2.90`) and 8 filled pen-blue dots joined by a solid polyline (the output row `-0.95, 1.25, 1.65, 0.35, -0.75, 0.15, 0.05, 1.45`), vertical range -3.5 to +3.5, labelled `input row (pencil) -> output row (ink)` and `8 of 64 dims shown`. The selected test point carries an outer pencil ring and a short probe line to its readout. Under the trace: one row of eight 44px test-point buttons `TP 1` … `TP 8` (roving tabindex; the dots above are decorative, the buttons are the hit areas), then the readout line `TP 1 · in -1.90 -> out -0.95`. A strip of tape on the rack ear reads `eps = 1e-5`; footer stamp `canon row, real RMSNorm`.
  - **480px:** Faceplate keeps the meter left (190px), rocker and gamma dial in the centre column, readouts right in a 3-chip row under the rocker if space is tight; trace spans full width; eight TP buttons stay in one row (~52px each, 44px tall); readout one line at 14px.
  - **350px:** Faceplate ears disappear. Meter (170px wide) sits on the left of the rocker (two stacked 44px buttons), gamma dial sits under the meter with the readouts as three chips beside it. Trace spans full width. TP buttons reflow to a 4 × 2 grid (each ≥ 60 × 44px); readout stays one line at 13px; note wraps under the dial.
  - **280px:** Everything stacks full width: meter (240px wide, centred), rocker as a two-button 44px row with short visible labels `LayerNorm` / `RMSNorm` (accessible names keep `subtract mean` / `keep mean`), gamma dial above one row of three readout chips (`mean`, `RMS`, `std` at 12px), full-width trace with 8 dots ~30px apart (dots non-interactive), 4 × 2 TP grid (≥ 62 × 44px), readout at 12px, tape note and footer wrapping. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is RMSNorm, γ 1.0, TP 1 selected: needle at 1.00 with ghost tick at 2.00, trace showing both rows, readouts `mean 0.40`, `RMS 1.00`, `std 0.92`, readout `TP 1 · in -1.90 -> out -0.95`. Normal motion: switching mode or moving γ eases the needle and redraws the output polyline (180ms ease-out); changing TP slides the probe ring (120ms). No ambient loops. Under `prefers-reduced-motion: reduce`, all changes apply instantly and the default pose is complete.
- **Interaction:**
  - State: `mode` (`rms | layer`, default `rms`), `gamma` (`0.5`–`2.0`, step `0.1`, default `1.0`), `tp` (`0`–`7`, default `0`). Fixed row `X = [-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9]`, `eps = 1e-5` (`TINY.eps`).
  - Math: `rms = sqrt(mean(X^2) + eps)`; RMSNorm `out = gamma * X / rms`; LayerNorm `out = gamma * (X - mean(X)) / sqrt(var(X) + eps)` with biased `var`; stats `mean = out.mean()`, `RMS = sqrt(mean(out^2))`, `std = out.std()` (biased), all shown to 2 decimals with `-0.00` shown as `0.00`. Because RMSNorm has no centring, `mean(out) = gamma * 0.40`; LayerNorm pins `mean(out)` at `0.00`.
  - Controls: the two rocker buttons (`aria-pressed`, 44px, Enter/Space/tap); the `gamma γ` native `<input type="range" min="0.5" max="2.0" step="0.1">` visually wrapped as a rotary knob with a visible text label and value stamp `γ 1.00` (`aria-valuetext="gamma 1.0"`, 44px touch band, arrows/Home/End work); eight TP buttons in a roving-tabindex group (Left/Right/Home/End move and select; tap selects; 44px). No beta control and no drag.
  - Transitions: pressing `LayerNorm · subtract mean` switches the output polyline to the centred row, readouts to `mean 0.00`, `RMS 1.00`, `std 1.00` at γ 1.0, and TP readout to `TP 1 · in -1.90 -> out -1.47`; `RMSNorm · keep mean` returns to the uncentred row (`mean 0.40`, `RMS 1.00`, `std 0.92`). Turning γ scales the output about zero in both modes (RMSNorm γ 0.5 → `mean 0.20, RMS 0.50, std 0.46`; LayerNorm γ 2.0 → `mean 0.00, RMS 2.00, std 2.00`). The ghost tick stays fixed at input RMS `2.00`; the needle always tracks output RMS.
  - Feedback (`aria-live="polite"`, one status region): mode or γ change template `{mode}, gamma {g}: mean {mean}, RMS {rms}, std {std}.` Exact examples: `RMSNorm, gamma 1.0: mean 0.40, RMS 1.00, std 0.92.` / `LayerNorm, gamma 1.0: mean 0.00, RMS 1.00, std 1.00.` / `RMSNorm, gamma 0.5: mean 0.20, RMS 0.50, std 0.46.` / `LayerNorm, gamma 2.0: mean 0.00, RMS 2.00, std 2.00.` TP change template `TP {n}: in {in}, out {out}.` Examples: `TP 1: in -1.90, out -0.95.` / `TP 1: in -1.90, out -1.47.` (RMSNorm and LayerNorm at γ 1.0).
- **Copy:**
  - **Prose (95 words, including intro and subhead; labels, check text and feedback excluded):**
    - **Intro:** Llama 3 drops the subtraction: RMSNorm divides a row by its root-mean-square, then a learned dial rescales it.
    - **Subhead:** Level, don't centre.
    - **Paragraph 1:** GPT-2's LayerNorm subtracts the row's mean first. Llama 3 deletes that subtraction and keeps no beta. RMSNorm just divides by the row's root-mean-square, `sqrt(mean(x^2) + eps)`, with `eps = 1e-5`.
    - **Paragraph 2:** A learned gain `g` (64 numbers in Tiny Llama, 4,096 at 8B) rescales each dimension; here one gamma dial turns all 64 together. With no centring, the mean survives, divided by the same factor: 0.8 becomes 0.40.
    - **Bridge:** Cleaner rows, fewer moving parts; next, positions.
  - **Labels and diagram text:** meter `TENSION · RMS`, scale `0 1 2 3`, ghost tick `in 2.00`, stamp `RMS 1.00`; rocker `LayerNorm · subtract mean` / `RMSNorm · keep mean` (short visible at 280px: `LayerNorm` / `RMSNorm`); dial `gamma γ`, ticks `0.5 1.0 2.0`, value `γ 1.00`, note `real g: 64 entries; one dial here`; hand notes `turns all 64 together`, `mean 0.8 -> 0.40, divided by 2`, struck-out `− mean` doodle; readouts `mean 0.40`, `RMS 1.00`, `std 0.92` (live); trace `input row (pencil) -> output row (ink)`, `8 of 64 dims shown`; test points `TP 1` … `TP 8`; readout `TP 1 · in -1.90 -> out -0.95`; tape `eps = 1e-5`; footer `canon row, real RMSNorm`.
  - **Feedback strings (excluded from prose):** the templates and four examples listed under Interaction.
- **Check yourself:**
  - **Format:** three small stamped metal label tiles pressed onto the label strip at the compressor's lower right, in the flow of the page (`0.40`, `0.00`, `1.00`); tap one tile to press it onto the blank, no quiz card.
  - **Placement:** directly below the trace readout, before the snippet.
  - **Prompt:** `A row has mean 0.8 and RMS 2.0. After RMSNorm with γ = 1, its new mean is ___.`
  - **Options / answer:** tile 1 `0.40`; tile 2 `0.00`; tile 3 `1.00`. **Answer: `0.40`** (and RMS 1.00).
  - **Gentle nudges:** on `0.00`: `LayerNorm subtracts the mean. Dividing halves 0.8 to 0.40.` (9 words, hand face). On `1.00`: `1.00 is the RMS. Dividing by 2 halves the mean.` (10 words, hand face; no red X, never marked as an error; the tapped tile gets a pencil squiggle and stays live).
  - **Reveal:** on `0.40`, a mint drawn tick is stamped into the tile plus body text: `Mean 0.40, RMS 1.00. Dividing every entry by 2 halves the mean too: 0.8 ÷ 2 = 0.40. LayerNorm would give mean 0.00 and std 1.00.` After one miss, underlined text button `Show me` appears; pressing it stamps `0.40` and shows the same reveal.
  - **Keyboard, tap and live region:** the tiles are three real `<button>`s (min 44 × 44px, Tab, Enter/Space, tap). The chapter has exactly one `role="status" aria-live="polite"` region (visually the line under the tiles): nudge, reveal, `Show me` and rack announcements all write into it, never into a second live region; focus stays on the chosen tile.
  - **Retries:** all tiles stay enabled after a miss and can be pressed again; once correct, the mint stamp and reveal hold.
- **Python snippet:** `llama3/norm.py` — RMSNorm vs LayerNorm on the canon row; prints mean, RMS and std before and after.

```python
import numpy as np
x = np.array([-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9])  # one toy row, 8 of 64 dims
g = 1.0

def rmsnorm(x, g, eps=1e-5):                # no mean subtraction, no beta
    return g * x / np.sqrt(np.mean(x ** 2) + eps)

def layer_norm(x, eps=1e-5):                # for comparison: centring left in
    return (x - x.mean()) / np.sqrt(x.var() + eps)

def stats(v):
    return f"mean={v.mean():.2f} rms={np.sqrt(np.mean(v**2)):.2f} std={v.std():.2f}"

nn, ln = rmsnorm(x, g), layer_norm(x)
print("before   ", stats(x))
print("rmsnorm  ", stats(nn))
print("layernorm", stats(ln))
print(nn.round(2))
```

  - **Expected output (verified with `python3` + NumPy 2.5.4):**

```text
before    mean=0.80 rms=2.00 std=1.83
rmsnorm   mean=0.40 rms=1.00 std=0.92
layernorm mean=0.00 rms=1.00 std=1.00
[-0.95  1.25  1.65  0.35 -0.75  0.15  0.05  1.45]
```

  - **Point at:** `return g * x / np.sqrt(np.mean(x ** 2) + eps)` (no `x - x.mean()`, no beta; `g` multiplies after the division, so mean and scale both keep their sign and shrink together), and the `layernorm` line `(x - x.mean()) / np.sqrt(x.var() + eps)` (the centring Llama 3 dropped: its `mean` prints `0.00` while `rmsnorm` prints `0.40`). The printed `nn.round(2)` row `[-0.95  1.25  1.65  0.35 -0.75  0.15  0.05  1.45]` is the same row drawn on the scope.
- **Numbers:**
  - Canon row (BRIEF canon; snippet input): `[-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9]`; mean `0.80`, RMS `2.00`, std `1.83` (`1.8330`).
  - RMSNorm, γ = 1, `eps = 1e-5` (BRIEF canon + snippet run): `[-0.95, 1.25, 1.65, 0.35, -0.75, 0.15, 0.05, 1.45]`; mean `0.40` (`0.3999995`), RMS `1.00` (`0.99999875`), std `0.92` (`0.9165`).
  - LayerNorm, γ = 1, β = 0, `eps = 1e-5` (snippet run; comparison only): `[-1.47, 0.93, 1.36, -0.05, -1.25, -0.27, -0.38, 1.15]`; mean `0.00`, RMS `1.00`, std `1.00`.
  - Per-test-point values `in -> RMSNorm out / LayerNorm out` (snippet run, 2 decimals): TP 1 `-1.90 -> -0.95 / -1.47`; TP 2 `2.50 -> 1.25 / 0.93`; TP 3 `3.30 -> 1.65 / 1.36`; TP 4 `0.70 -> 0.35 / -0.05`; TP 5 `-1.50 -> -0.75 / -1.25`; TP 6 `0.30 -> 0.15 / -0.27`; TP 7 `0.10 -> 0.05 / -0.38`; TP 8 `2.90 -> 1.45 / 1.15`.
  - Dial sweep (verified with NumPy on the same row): RMSNorm γ 0.5 → mean `0.20`, RMS `0.50`, std `0.46`; γ 1.5 → mean `0.60`, RMS `1.50`, std `1.37`; γ 2.0 → mean `0.80`, RMS `2.00`, std `1.83`. LayerNorm γ 0.5 → mean `0.00`, RMS `0.50`, std `0.50`; γ 2.0 → mean `0.00`, RMS `2.00`, std `2.00`. Extremes across both modes and the whole dial (`-2.95..3.30`) stay within the trace range ±3.5 and the VU scale 0–3.
  - Canon knob values (`data.ts`, BRIEF): `TINY.eps = 1e-5`, `LLAMA3_8B.eps = 1e-5`; `g` length `64` in Tiny (`TINY.dModel`) and `4,096` at 8B (`LLAMA3_8B.dModel`). Llama 3 RMSNorm has no mean subtraction and no beta, and no biases anywhere (BRIEF). Check values: mean `0.8`, RMS `2.0`, tiles `0.40`, `0.00`, `1.00`; reveal uses `0.8 ÷ 2 = 0.40`.
  - Design choices (not canon facts): γ dial range `0.5–2.0`, step `0.1`; VU scale `0–3`; trace range `-3.5..+3.5`; 8 of 64 dims shown; 2-decimal display.
- **Hand-drawn details:**
  1. Pencil ghost tick on the VU arc at `2.00` labelled `in`, with a small blue pen arrow from the live needle to the numeric stamp `RMS 1.00` so needle and number are read together.
  2. Under the rocker, a marker-red pencil underline beneath the active mode word and a small crossed-out `− mean` doodle next to the RMSNorm side, showing the subtraction struck from the recipe (strike drawn as a squiggle, not a glyph).
  3. Rotary pointer on the gamma dial with a hand-drawn arc from 0.5 to 2.0 and the arrow note `turns all 64 together` (4 words), plus a pencil calculation beside the mean stamp: `mean 0.8 -> 0.40, divided by 2` (7 words).
  4. Masking-tape note `eps = 1e-5` on the rack ear; a small pencil probe line linking the ringed TP 1 dot to the readout `TP 1 · in -1.90 -> out -0.95`.
- **Avoid:**
  - Do not reuse GPT-2 2.2's wobbly bar stack, steel ruler, mean-clamp or two-slider gamma/beta row; this chapter is one compressor faceplate with a VU needle, a rocker, a rotary dial and a dot-trace (no bars, no ruler, no beta).
  - Do not say RMSNorm centres the row; its output mean is 0.40, not 0.00. Do not label RMSNorm's `std` as 1.00 (it is 0.92 on this row); `RMS` is the 1.00.
  - Do not imply Llama 3 has a single scalar gamma; 64 entries in Tiny and 4,096 at 8B — the dial is a teaching stand-in that turns them together. Do not add a beta control.
  - Do not look like 5.1's valve wall or 2.0's ticket rack: one meter, no pipes or valves, no tickets or rails; no box-inside-box beyond the single faceplate.
- **Implementation hints:**
  - File `src/llama3/chapters/lesson2/Ch2_1RmsNorm.tsx`; shared pure math in `parts.tsx` (`rmsnormRow`, `layerNormRow`, `rowStats`, `fmt2` mapping `-0.00` → `0.00`); CSS `.ll2-` prefix, root `.ll2-norm` with `container-type: inline-size`.
  - State: `mode` (`"rms" | "layer"`, default `"rms"`), `gamma` (number, default `1.0`), `tp` (0–7, default `0`), one `liveMsg`, check state (`"idle" | "miss" | "solved"`). Constants `X = [-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9]`, `EPS = TINY.eps`. Compute `out` in `useMemo`; stats from displayed `out` via `fmt2`.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, MarginNote, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse` from `../../../lib/rough`; `TINY` from `../../data`; `./lesson.css`. Draw meter arc, tick marks, knob pointer and trace in SVG; paths seeded (`"ll2-norm-arc"`, `"ll2-norm-trace"`).
  - Gamma control: native `<input type="range" id="ll2-gamma" ...>` for keyboard/touch, visually overlaid on or sitting under the drawn knob; rotate the knob pointer via inline `transform: rotate(...deg)` and display `γ {gamma.toFixed(1)}`; `aria-valuetext={`gamma ${gamma.toFixed(1)}`}`. Mode buttons `aria-pressed`; TP group `role="group" aria-label="Test points"` with roving tabindex and Arrow/Home/End handling; `onChange` updates `liveMsg` using the exact templates. Trace SVG `aria-hidden` with the readout line carrying the values as text.
  - Check tiles: three `<button>`s with `aria-describedby` → single `role="status" aria-live="polite"` line; nudge map keyed by tile; mint drawn tick SVG + word `stamped`. Container queries 480 / 350 / 280 (rocker short labels at 280, TP grid 4 × 2 at ≤350, readout chips wrap). Gate needle/knob transitions with `@media (prefers-reduced-motion: no-preference)`. No `any`, no `console.log`.

---

## 2.2 — RoPE · "Positions turn the dial."

- **Intro (one line, shown under the title):** Llama 3 doesn't add a position vector. It rotates each Q/K pair by an angle set by the token's seat.
- **Why this, now:** Attention scores are dot products between a query and a key, and the model needs to know how far apart their seats are. GPT-2 added a learned position vector to each row; Llama 3 has no position table at all. Instead it turns pairs inside Q and K, so the geometry of the dot product itself depends on the gap.
- **Main visual:**
  - **608px:** Stage 608px, the harbor radio room's listening desk drawn open on paper (no panel, no boxed cards). A taped formula strip across the top reads `angle_i = seat × θ^(−2i/16)`, `Tiny head: D = 16 → 8 pairs · 8B: D = 128 → 64 pairs`, with `θ = 500,000` in pen-blue. Under it, two record turntables side by side (each ~270px wide): left platter labelled `Q · query` in pen-blue, right platter `K · key` in marker-red. Each platter is a 180px circle with a hand-drawn 360° protractor rim (ticks every 30°, labels `0°`, `90°`, `180°`, `270°`), a centre spindle label (`q · seat 2` / `k · seat 5`), and 8 spokes radiating from the spindle (`i = 0..7`): the `i0` spoke is a thick pen arrow, the other seven are thin pencil spokes with small `i1`…`i7` tick labels at the rim. Each spoke is rotated by `seat × θ^(−2i/16)` radians. Between the platters, a brass linkage bar joins the two spindles with a hand label `gap 3`. Under each platter: the seat value stamp `seat 2` / `seat 5`, a `−` / `+` stepper pair (44px buttons, disabled at 0 and 15) flanking the shared `Slider` labelled `q seat` / `k seat` (min 0, max 15, step 1) with value text `q seat 2` / `k seat 5`. Below both: the θ two-button switch `θ = 500,000` (default, `aria-pressed="true"`) / `θ = 10,000`; then a readout strip with three tabular items `gap 3`, `q · k 2.182`, and `pair 0 · q 2.000 rad · k 5.000 rad`; beneath it the note `seats 0–15 demo · Tiny context 64` and the footer `illustrative vectors, real RoPE`.
  - **480px:** Platters shrink to 155px diameter; formula strip wraps to two lines; steppers + slider sit in one row under each platter; readout strip wraps the angle line onto a second row.
  - **350px:** Formula strip full width. Turntables stay side by side (~160px each; platter 136px, protractor ticks every 45° with labels `0°`, `90°`, `180°`, `270°`); spokes keep the thick `i0` and thin higher spokes. Controls stack: `q seat` stepper + slider full width, then `k seat` stepper + slider full width. θ switch is a two-button 44px row; readout strip shows `gap 3` and `q · k 2.182` on line one, angles on line two at 13px.
  - **280px:** Turntables stay side by side (~126px each; platter 116px; protractor labels only `0°` and `180°`; 8 spokes still drawn). `Q` / `K` labels sit above the platters, seat numbers below. Linkage bar collapses to a short bracket labelled `gap 3` between platters. Formula wraps onto two lines at 12px. Each seat control is a full-width 44px row (minus button, a compact range input, plus button). θ buttons each 44px tall on one row with visible labels `θ 500,000` / `θ 10,000`. Readout `gap 3 · q·k 2.182` on one line at 14px, angles below at 12px wrapping rather than clipping. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is Q seat 2, K seat 5, θ = 500,000: spokes at their angles, thick `i0` arrows visible, linkage `gap 3`, `q · k 2.182`, pair-0 readout. Normal motion: a seat change rotates that platter's spokes (160ms ease-out); toggling θ swings the thin `i ≥ 1` spokes to the new angles (200ms) and updates `q · k`; nothing loops. Under `prefers-reduced-motion: reduce`, every change snaps instantly and the default pose already shows all numbers.
- **Interaction:**
  - State: `qPos` (`0`–`15`, default `2`), `kPos` (`0`–`15`, default `5`), `theta` (`500000 | 10000`, default `500000`), one `liveMsg`, check state. Frozen vectors `Q` and `K` (16 numbers each) are the two `default_rng(0).normal(size=16)` draws in order (listed in Numbers; rounded to 12 decimals, verified to leave every 3-decimal dot unchanged). `gap = kPos − qPos`. Live values from the shared helper `rope(v, pos, base)`: `angle_i = pos * base ** (-2*i/16)` radians for pair `i = 0..7`; pair `(a, b) = (v[2i], v[2i+1])` rotates to `(a cos − b sin, a sin + b cos)`; `q · k = rope(Q, qPos) · rope(K, kPos)`, displayed to 3 decimals. Pair-0 angle readout shows raw radians `qPos.toFixed(3)` and `kPos.toFixed(3)` (pair 0 has exponent 0, so one radian per seat under both θ values).
  - Controls: `q seat` and `k seat` are shared `Slider` range inputs (`min 0 max 15 step 1`, 44px touch band, `aria-valuetext="q seat 2"`), each paired with two real 44px stepper buttons `−` and `+` (accessible names `Decrease q seat`, `Increase q seat`, `Decrease k seat`, `Increase k seat`; disabled at 0 / 15). θ buttons are real `<button>`s with `aria-pressed`. No drag-only affordance.
  - Transitions: moving a seat or switching θ updates the platter rotation, linkage label `gap {gap}`, readout `gap`, `q · k`, and pair-0 angles in place. Verified live values: `(2, 5)` θ 500,000 → `2.182`; `(2, 5)` θ 10,000 → `1.919`; both seats +10: `(12, 15)` → `2.182` (both θ values); `(7, 12)` → `1.778` at 500,000 / `1.419` at 10,000; `(12, 12)` → `2.472` at both θ values.
  - Feedback (`aria-live="polite"`, one status region): template `Query seat {q}, key seat {k}, gap {gap}, theta {theta}: q dot k {dot}.` Examples: `Query seat 2, key seat 5, gap 3, theta 500,000: q dot k 2.182.` and `Query seat 2, key seat 5, gap 3, theta 10,000: q dot k 1.919.` Check nudges and reveal replace this one message when a check pin is pressed (never two live regions at once).
- **Copy:**
  - **Prose (97 words, including intro and subhead; labels, check text and feedback excluded):**
    - **Intro:** Llama 3 doesn't add a position vector. It rotates each Q/K pair by an angle set by the token's seat.
    - **Subhead:** Turn, don't add.
    - **Paragraph 1:** GPT-2 added a learned position vector to every row. Llama 3 leaves `x` alone and rotates queries and keys instead. Each 16-number Tiny head holds eight pairs; pair `i` turns by `seat × 500,000^(−2i/16)` radians.
    - **Paragraph 2:** Pair 0 turns one radian per seat; the last pairs barely move. Dot a rotated query with a rotated key and only their gap survives. Slide both platters together: `q · k` stays 2.182. Switch θ to 10,000: 1.919.
  - **Labels and diagram text:** formula strip `angle_i = seat × θ^(−2i/16)`, `Tiny head: D = 16 → 8 pairs · 8B: D = 128 → 64 pairs`; platter titles `Q · query`, `K · key`; spindle labels `q · seat 2`, `k · seat 5`; protractor labels `0° 90° 180° 270°` (only `0° 180°` at 280px); spokes `i0` … `i7`; linkage `gap 3`; seat stamps `seat 2`, `seat 5`; steppers `−`, `+`; sliders `q seat`, `k seat`; θ buttons `θ = 500,000`, `θ = 10,000`; readout `gap 3`, `q · k 2.182`, `pair 0 · q 2.000 rad · k 5.000 rad`; note `seats 0–15 demo · Tiny context 64`; margin note `same gap, same q·k`; hand notes `one radian per seat`, `slide both: same dot`, rosette `i = 0..7`; footer `illustrative vectors, real RoPE`.
  - **Feedback strings (excluded from prose):** the template and two examples listed under Interaction.
- **Check yourself:**
  - **Format:** three metal index pins set into a strip on the desk under the key platter (labelled `seat 7`, `seat 9`, `seat 12`), in the flow of the page; tap a pin to push it down, no quiz card.
  - **Placement:** directly under the readout strip, aligned with the K platter.
  - **Prompt:** `Query at seat 2, key at seat 5 (gap 3), θ = 500,000. Keep the same key vector but move it to seat 12. Tap the query seat that gives the same q · k.`
  - **Options / answer:** pin 1 `seat 7`; pin 2 `seat 9`; pin 3 `seat 12`. **Answer: `seat 9`.**
  - **Pressing any pin drives the desk:** set θ to `500,000`, K seat to `12`, and Q seat to the chosen seat so the learner sees the real dot (seat 7 → 1.778, seat 9 → 2.182, seat 12 → 2.472).
  - **Gentle nudges:** on `seat 7`: `Gap 5 gives 1.778, not 2.182. Aim for gap 3.` (10 words, hand face). On `seat 12`: `Gap 0 gives 2.472, the unrotated dot. Find gap 3.` (10 words, hand face; the pressed pin gets a pencil ring and stays live; no red X, never marked as an error).
  - **Reveal:** on `seat 9`, a mint drawn tick is stamped on the pin plus body text: `Seat 9: 12 − 9 = 3, the same gap. Rotating both q and k by the same extra seats changes nothing, so q · k is still 2.182.` After one miss an underlined text button `Show me` appears; pressing it sets Q 9, K 12, θ 500,000 and shows the same reveal.
  - **Keyboard, tap and live region:** the three pins are real `<button>`s (≥ 44px, Tab, Enter/Space, tap). The chapter has exactly one `role="status" aria-live="polite"` region (visually the line under the pins) showing the nudge, reveal, `Show me` or seat summary; pin presses write only check feedback into it so seat changes and check messages never double-announce. Focus stays on the pressed pin.
  - **Retries:** pins stay enabled after a miss; pressing another pin moves the platters and updates the feedback. Once solved, the mint stamp and reveal hold.
- **Python snippet:** `llama3/rope.py` — RoPE on one Tiny head (`D = 16`, θ = 500,000), `q` and `k` from `default_rng(0)`; shows gap-only dots.

```python
import numpy as np
rng = np.random.default_rng(0)
q = rng.normal(size=16)                      # one query head, D = 16
k = rng.normal(size=16)                      # one key head, D = 16
BASE, D = 500_000, 16                        # Llama 3 rope theta

def rope(v, pos, base=BASE):
    i = np.arange(D // 2)                    # pair index 0..7
    ang = pos * base ** (-2 * i / D)         # angle per pair
    a, b = v[0::2], v[1::2]                  # (v[2i], v[2i+1])
    out = np.empty_like(v)
    out[0::2] = a * np.cos(ang) - b * np.sin(ang)
    out[1::2] = a * np.sin(ang) + b * np.cos(ang)
    return out
def dot(p, s):
    return round(float(rope(q, p) @ rope(k, s)), 3)
print(dot(2, 5), dot(12, 15))
print(dot(7, 12), dot(9, 12), dot(12, 12))
```

  - **Expected output (verified with `python3` + NumPy 2.5.4):**

```text
2.182 2.182
1.778 2.182 2.472
```

  - **Point at:** `i = np.arange(D // 2)` with `ang = pos * base ** (-2 * i / D)` (the exponent uses the pair index `i = 0..7`, so pair 0 turns `pos` radians and pair 7 turns only `pos × 500,000^(−14/16)` radians), and the two print lines (`(2, 5)` and `(12, 15)` both have gap 3 and both print `2.182`; `(12, 12)` has gap 0 so the rotations cancel and the dot returns to `2.472`; `(7, 12)` has gap 5 and drops to `1.778`).
- **Numbers:**
  - Tiny head (`data.ts` `TINY`; BRIEF canon): `headDim = 16` → 8 pairs, `ropeTheta = 500,000`; Tiny `block = 64` (context), `dModel = 64`. Llama 3 8B (`LLAMA3_8B`): `headDim = 128` → 64 pairs, same `ropeTheta = 500,000`, context 8,192 (label only). Contrast preset `θ = 10,000` is required by the matrix/BUILD toggle.
  - Frozen head vectors (snippet run, `default_rng(0)` two draws of `normal(size=16)` in order, rounded to 12 decimals for TS): `Q = [0.125730221093, -0.132104863291, 0.640422650443, 0.104900117153, -0.535669373161, 0.361595054909, 1.30400004513, 0.947080963129, -0.703735235807, -1.265421471046, -0.623274462537, 0.041325979347, -2.325030774639, -0.218791663933, -1.245910947253, -0.732267354703]`; `K = [-0.544258982857, -0.316300156369, 0.411630536374, 1.042513369443, -0.128534662944, 1.36646347055, -0.665194673487, 0.351510070093, 0.903470181652, 0.094012297761, -0.743499249354, -0.921725376258, -0.457725825667, 0.22019512347, -1.009618183539, -0.209175574872]`. Verified: with these 12-decimal values, every 3-decimal dot below matches the full-precision snippet run.
  - Dots at θ = 500,000 (BRIEF anchors + snippet run): `(2, 5) = 2.182` (raw `2.1816865554650913`), `(12, 15) = 2.182` (raw `2.181686555465091`), `(7, 12) = 1.778`, `(9, 12) = 2.182`, `(12, 12) = 2.472`; gap 3 holds for every shifted pair `(p, p + 3)`, p = 0..6, all `2.182`.
  - Dots at θ = 10,000 (snippet formula re-run with `base = 10_000`): `(2, 5) = 1.919`, `(12, 15) = 1.919`, `(7, 12) = 1.419`, `(9, 12) = 1.919`, `(12, 12) = 2.472`.
  - Pair-0 angles (exponent 0 → one radian per seat, identical for both θ): seat 2 = `2.000 rad` (`114.6°`), seat 5 = `5.000 rad` (`286.5°`), seat 9 = `9.000 rad` (`155.7°` mod 360°), seat 12 = `12.000 rad` (`327.5°` mod 360°). Pair-1 angles for the visual opening of thin spokes: seat 2 `0.388 rad` (`22.2°`) at 500,000 vs `0.632 rad` (`36.2°`) at 10,000; seat 5 `0.970 rad` (`55.6°`) vs `1.581 rad` (`90.6°`); seat 12 `2.327 rad` (`133.3°`) vs `3.795 rad` (`217.4°`). Pair 7 turns `0.000021 rad` at seat 2 (500,000) vs `0.000632 rad` (10,000).
  - Design choices (not canon facts): demo seats `0–15`, protractor ticks every 30° at 608 / 45° at 350, 3-decimal dots, 3-decimal radian readout, 2-decimal angles only in explanatory text.
- **Hand-drawn details:**
  1. Thick pen-blue arrow for spoke `i0` on the Q platter with a hand-drawn protractor arc sweeping from 0° to the arrow and the margin label `one radian per seat` (4 words); the K platter repeats the arc in marker-red.
  2. Brass linkage bar between the two spindles, drawn as a rough double line with a tape label `gap 3` at its centre, and a pencil bracket under the two platters reading `slide both: same dot` (4 words).
  3. Small pencil rosette sketch beside the formula strip showing `i = 0..7` spokes fanning tighter at 500,000 and wider at 10,000, with a marker-red underline under the active θ button.
  4. Note beside the readout `same gap, same q·k` with a blue arrow to `2.182`, and a small pencil ear/turntable brake doodle on the desk corner (decorative, non-interactive).
- **Avoid:**
  - Do not reuse GPT-2 2.1's seat-ticket rail, stamp table, `wpe`, swap-sentence demo or any learned position table: Llama 3 adds nothing to `x` here. Do not reuse 3.2's radio patch bay or jacks; these are two turntables with protractors, no cords.
  - Do not rotate `x` or `v`: only Q and K are rotated (this snippet uses one head; attention recomputes `q` and `k` per head later in 3.3).
  - Do not make the exponent mistake of using raw coordinate index: pair index is `i = 0..7`, angle `pos * base ** (-2 * i / D)` with `D = 16`. With the wrong index, `(2, 5)` prints `2.471` instead of the verified `2.182`.
  - Do not depend on colour alone for Q vs K: letters `Q` / `K`, titles and pen/marker strokes all differ. Do not imply pair 0 changes with θ; only pairs `i ≥ 1` change, which is exactly why `(12, 12)` stays `2.472` and `(2, 5)` moves 2.182 → 1.919.
- **Implementation hints:**
  - File `src/llama3/chapters/lesson2/Ch2_2Rope.tsx`; pure helpers in `parts.tsx` (`rope(vec, pos, base)`, `dotAt(qPos, kPos, theta)` using `D = TINY.headDim`, default theta `TINY.ropeTheta`, frozen `Q`, `K` arrays above); CSS `.ll2-` prefix, root `.ll2-rope` with `container-type: inline-size`.
  - State: `qPos` (2), `kPos` (5), `theta` (`500000 | 10000`), `liveMsg`, check state (`idle | miss | solved | revealed`). Compute `dot = dotAt(qPos, kPos, theta)` and format `toFixed(3)`; `gap = kPos - qPos` (may be negative; display with a real minus sign, e.g. `gap -2`). Compute spoke angles per platter: `angle_i = pos * theta ** (-2 * i / TINY.headDim)` radians; place each spoke at `(cx + r * Math.cos(angle_i), cy - r * Math.sin(angle_i))` so 0° sits right and 90° sits up on the protractor (in SVG `rotate`, use `-angle_i * 180 / Math.PI` deg). Pair 0 is a thick arrow (`id="ll2-q-i0"` pen-blue, `id="ll2-k-i0"` marker-red), pairs 1–7 thinner pencil strokes with opacity taper.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Slider` from `../../../components/Slider`; `Py, MarginNote, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughEllipse, roughArrow` from `../../../lib/rough`; `TINY` from `../../data`; `./lesson.css`. Seed protractor rim ticks (`"ll2-q-protractor"`, `"ll2-k-protractor"`) and the linkage bar (`"ll2-gap-bar"`).
  - Events: slider `onChange` and stepper clicks both call one `setSeat(which, next)` that clamps 0–15 and writes the live summary; θ buttons set `theta` and write the live summary. Check pins: on press set `theta = 500000`, `kPos = 12`, `qPos = seat`, set check state, and write only the nudge/reveal string into `liveMsg` (so the summary is not also announced). Mint tick SVG + word `stamped` on the solved pin; `Show me` underlined text button after a miss.
  - Container queries at 480 / 350 / 280 (protractor tick density, platter size, stacked controls, wrapping formula and readout). Gate spoke transitions and any needle motion on `@media (prefers-reduced-motion: no-preference)`; default pose is complete without them. No `any`, no `console.log`.

---

## 2.3 — Residual · "A clean line to write on."

- **Intro (one line, shown under the title):** Each Llama layer reads a normalised copy of the stream, then adds its edit back to the untouched original.
- **Why this, now:** RMSNorm and RoPE make the signal well-behaved, but a stack of layers must not overwrite that signal at every step. Llama 3's blocks are pre-norm residual blocks: each sublayer reads a clean normalised copy of `x`, computes its edit, and adds the edit into `x` itself, so the original row stays on the line all the way to the final norm.
- **Main visual:**
  - **608px:** Stage 608px, the breakwater sea wall on open paper (no container panel). Left (340px): a continuous vertical climbing rope anchored at the top to a brass ring labelled `start x0 · norm 4.69`, running down to a small red finish flag labelled `next layer ->`. The rope is drawn as a thick two-strand braided line in ink with knot marks. Two clip stations sit along it:
    - Station 1 (upper): a brass carabiner clipped around the rope holding a pen-blue woven tag `1 · attn(rmsnorm(x, g1))`, labelled `station 1 · attention`.
    - Station 2 (lower): a brass carabiner clipped around the rope holding a marker-red woven tag `2 · swiglu(rmsnorm(x, g2))`, labelled `station 2 · SwiGLU`.
    Beside the rope a pencil arrow note reads `clean copy read, edit clipped on`. A small woven flag at the rope's foot reads `2 layers: this pair repeats once`. Right (240px): open-paper controls: the two-button mode switch `Add to the line` (default, `aria-pressed="true"`) / `Replace the line`; depth controls `Back` and `Next` (44px, disabled at step 0 and 2), three ticks `0`, `1`, `2` (`aria-current="step"`), and `step 2 of 2`; the round brass rope health meter (140px dial, arc 0.00–1.00, ticks `0.00`, `0.50`, `1.00`, pencil ghost tick at `1.00`, live needle at health, stamp `health 0.99`), captioned `health · cos(x, x0)`; and the readout `norm 5.31` with the live formula line `x = x + swiglu(rmsnorm(x, g2))`. Footer `illustrative edits, real residual rule`.
    In Add mode: the whole rope from anchor to flag stays in ink; clipped carabiners sit on the rope up to the current step; the anchor tag carries the mint pencil note `x0 still on the line`. In Replace mode at step ≥ 1: a red pencil cut gap opens in the rope immediately above the active station; the rope and carabiners above the cut fade to ghost pencil, the anchor tag is stamped `DETACHED`, and only the active station's carabiner stays clipped below the cut (stations above the cut are shown unclipped). At step 0 no carabiners are clipped and both modes show the intact rope; Replace at step 0 carries a hand-face margin note beside the rope reading `Nothing replaced yet. Step forward to see the drop.`
  - **480px:** Rope column 250px, controls 230px; metre dial shrinks to 120px; station tags wrap onto two lines inside their width; readout stacks `norm` over formula.
  - **350px:** Rope panel spans the full width on top (height ~190px): vertical rope at x = 36px, the two carabiner station tags to its right (~260px wide, tags wrap the expression across two lines if needed); arrow note moves above the rope. Controls below full width: mode switch as a two-button 44px row; Back / Next + ticks on one row with `step 2 of 2`; health dial (120px) and readout side by side; formula line underneath.
  - **280px:** Rope panel full width at top: rope at x = 26px, station tags ~205px wide with `overflow-wrap: anywhere` at 12px mono so expressions stay inside the column; `start x0 · norm 4.69` wraps under the anchor ring. Mode switch stacks as two full-width 44px buttons; Back / Next row above ticks row, `step 2 of 2` visible; health dial centred (130px) with `norm` readout below it; formula line wraps at 12px. No horizontal scroll.
  - **Motion and reduced motion:** Default static pose is Add mode, step 2: continuous inked rope, both carabiners clipped, `x0 still on the line`, health needle 0.99 with ghost tick at 1.00, `norm 5.31`, formula `x = x + swiglu(rmsnorm(x, g2))`. Normal motion: `Next` slides the next carabiner onto the rope (180ms) and eases the needle (200ms); `Back` lifts the top carabiner off; switching to Replace draws the cut above the active station (160ms), fades the upper rope and swings the needle down. No loops. Under `prefers-reduced-motion: reduce`, every change is instant and the default pose already contains the full state.
- **Interaction:**
  - State: `mode` (`add | replace`, default `add`), `step` (`0 | 1 | 2`, default `2`), one `liveMsg`, check state. The row is one token's stream row `(C = 64)`; in a batch it is `(B, T, 64)`.
  - Fixed toy functions (identical to the snippet): `x0 = linspace(-1, 1, 64)`; `g1 = g2 = ones(64)`; `rmsnorm(x, g, eps=1e-5) = g * x / sqrt(mean(x^2) + eps)`; `attn(x) = 0.20 * roll(x, 1) − 0.15 * x`; `swiglu(x) = 0.20 * tanh(x) − 0.10 * roll(x, −1)` (`np.roll(x, 1)` shifts each entry right by one, wrapping the last to the front; `np.roll(x, -1)` shifts left). Add path: `x_0 = x0`; `x_1 = x0 + attn(rmsnorm(x0, g1))`; `x_2 = x_1 + swiglu(rmsnorm(x_1, g2))`. Replace path: `y_0 = x0`; `y_1 = attn(rmsnorm(x0, g1))`; `y_2 = swiglu(rmsnorm(y_1, g2))`. Displayed `norm = ||v||` to 2 decimals; `health = cos(v, x0) = (v · x0) / (||v|| ||x0||)` clamped only for negative zero, displayed to 2 decimals.
  - Verified table (all values from the snippet recipe run with NumPy):

    | step | action | Add norm | Add health | Replace norm | Replace health |
    | --- | --- | --- | --- | --- | --- |
    | 0 | start `x0` | 4.69 | 1.00 | 4.69 | 1.00 |
    | 1 | `attn(rmsnorm(x, g1))` | 4.99 | 0.99 | 0.72 | 0.35 |
    | 2 | `swiglu(rmsnorm(x, g2))` | 5.31 | 0.99 | 0.69 | 0.16 |

  - Controls: two mode buttons (`aria-pressed`, 44px); `Back` and `Next` buttons (44px, disabled at 0 / 2), three step-tick buttons `0`, `1`, `2` (`aria-current="step"`, 44px). Enter/Space and tap; no drag.
  - Transitions: step ticks and Back/Next change `step`; mode buttons change `mode` at any step. At step 0 both modes keep the rope intact with no carabiners and read `x = x0`; in Replace mode at step 0 a static hand-face margin note beside the rope reads `Nothing replaced yet. Step forward to see the drop.` (not part of the live region). Formula line by state: step 0 `x = x0`; Add step 1 `x = x + attn(rmsnorm(x, g1))`; Add step 2 `x = x + swiglu(rmsnorm(x, g2))`; Replace step 1 `x = attn(rmsnorm(x, g1))`; Replace step 2 `x = swiglu(rmsnorm(x, g2))`.
  - Feedback (`aria-live="polite"`, one status region), exact strings:
    - Add step 0: `Step 0 of 2, add: start row, norm 4.69, health 1.00. x0 on the line.`
    - Add step 1: `Step 1 of 2, add attention: norm 4.99, health 0.99. x0 still on the line.`
    - Add step 2: `Step 2 of 2, add SwiGLU: norm 5.31, health 0.99. x0 still on the line.`
    - Replace step 0: `Step 0 of 2, replace: nothing dropped yet. Step forward to see the cut.`
    - Replace step 1: `Step 1 of 2, replace attention: norm 0.72, health 0.35. x0 detached.`
    - Replace step 2: `Step 2 of 2, replace SwiGLU: norm 0.69, health 0.16. x0 detached.`
    - Pressing Back in Add mode repeats the matching Add string; pressing a step tick repeats that state's string.
- **Copy:**
  - **Prose (104 words, including intro and subhead; labels, check text and feedback excluded):**
    - **Intro:** Each Llama layer reads a normalised copy of the stream, then adds its edit back to the untouched original.
    - **Subhead:** Keep the line.
    - **Paragraph 1:** Attention and SwiGLU never edit the rope. Each reads a clean copy, `rmsnorm(x, g1)` then `rmsnorm(x, g2)`, and writes its change from that copy.
    - **Paragraph 2:** A plus clips the change onto the original line: `x = x + attn(rmsnorm(x, g1))`. The original stays underneath, so the norm only edges from 4.69 to 5.31 and health holds at 0.99.
    - **Paragraph 3:** Replace cuts the line: after one swap, norm 0.72 and health 0.35.
    - **Bridge:** Tiny Llama repeats this pair in layer 2, carrying one clean signal down.
  - **Labels and diagram text:** anchor `start x0 · norm 4.69`; stations `station 1 · attention`, `station 2 · SwiGLU`; tags `1 · attn(rmsnorm(x, g1))`, `2 · swiglu(rmsnorm(x, g2))`; notes `clean copy read, edit clipped on`, `x0 still on the line`, `DETACHED`, `2 layers: this pair repeats once`, `next layer ->`; mode buttons `Add to the line`, `Replace the line`; depth `Back`, `Next`, ticks `0 1 2`, `step 2 of 2`; dial caption `health · cos(x, x0)`, ticks `0.00 0.50 1.00`, ghost tick `start`, stamps `health 0.99`, `norm 5.31` (live); formulas as listed under Interaction; replace step 0 note `Nothing replaced yet. Step forward to see the drop.`; footer `illustrative edits, real residual rule`.
  - **Feedback strings (excluded from prose):** the six exact strings listed under Interaction.
- **Check yourself:**
  - **Format:** three woven webbing strips hanging from a brass gear loop clipped beside the rope's foot in the flow of the page, each embroidered with its number and expression (cloth strips, not paper slips): `strip 1` / `attn(rmsnorm(x, g1))`, `strip 2` / `rmsnorm(x, g1)`, `strip 3` / `x`. Tap a strip to clip it onto the empty carabiner loop; no quiz card.
  - **Placement:** directly beneath the rope panel and above the snippet.
  - **Prompt:** `One clip is missing: x = x + ___. Tap the strip that completes the line.`
  - **Options / answer:** strip 1 `attn(rmsnorm(x, g1))`; strip 2 `rmsnorm(x, g1)`; strip 3 `x`. **Answer: strip 1.**
  - **Gentle nudges:** on strip 2: `That is the clean copy, not the edit attention returns.` (10 words, hand face). On strip 3: `That doubles the line to 2x and adds no edit.` (10 words, hand face; the tapped strip gets a pencil ring and stays live; no red X, never marked as an error).
  - **Reveal:** on strip 1, a mint drawn tick is embroidered/stamped on the strip plus body text: `Strip 1: attn(rmsnorm(x, g1)). The norm makes a clean copy to read, attention writes the edit, and the add clips it onto the original line.` After one miss an underlined text button `Show me` appears; pressing it clips strip 1 and shows the same reveal.
  - **Keyboard, tap and live region:** the three strips are real `<button>`s (min 44px tall, Tab, Enter/Space, tap). The chapter has exactly one `role="status" aria-live="polite"` region (visually the line below the loop): step summaries, nudge, reveal and `Show me` all write into it, never into a second live region; focus stays on the pressed strip.
  - **Retries:** strips stay enabled after a miss; a later correct press shows the mint tick and reveal. Once correct, the stamp and reveal remain.
- **Python snippet:** `llama3/block.py` — two deterministic residual adds with toy `attn` and `swiglu`; prints the row norm before, between and after.

```python
import numpy as np

x0 = np.linspace(-1.0, 1.0, 64)             # starting stream row, (C=64,)
g1 = g2 = np.ones(64)                        # norm gains

def rmsnorm(x, g, eps=1e-5):
    return g * x / np.sqrt(np.mean(x ** 2) + eps)
def attn(x):                                 # toy attention edit
    return 0.20 * np.roll(x, 1) - 0.15 * x
def swiglu(x):                               # toy feed-forward edit
    return 0.20 * np.tanh(x) - 0.10 * np.roll(x, -1)

x = x0.copy()
print("start   ", round(float(np.linalg.norm(x)), 2))
x = x + attn(rmsnorm(x, g1))                 # read a clean copy, add the edit
print("+ attn  ", round(float(np.linalg.norm(x)), 2))
x = x + swiglu(rmsnorm(x, g2))
print("+ swiglu", round(float(np.linalg.norm(x)), 2))
```

  - **Expected output (verified with `python3` + NumPy 2.5.4):**

```text
start    4.69
+ attn   4.99
+ swiglu 5.31
```

  - **Point at:** `x = x + attn(rmsnorm(x, g1))` (the `rmsnorm` call makes a clean copy for attention to read; `x +` adds the edit while keeping the original row, so the norm only edges 4.69 → 4.99) and `x = x + swiglu(rmsnorm(x, g2))` (the second sublayer reads the updated stream through `g2` and adds into the same row; norm ends 5.31, cosine health 0.99, not overwritten).
- **Numbers:**
  - Snippet values (run with Python 3 + NumPy 2.5.4): `x0 = np.linspace(-1.0, 1.0, 64)` — first 4 entries `[-1.000, -0.968, -0.937, -0.905]`, `||x0|| = 4.6915 → 4.69`, RMS `0.5864`. Add path: `||x1|| = 4.9892 → 4.99`, `cos(x1, x0) = 0.9909 → 0.99`; `||x2|| = 5.3080 → 5.31`, `cos(x2, x0) = 0.9876 → 0.99`. Edit norms: `||attn(rmsnorm(x0, g1))|| = 0.7172`. Replace path: `||y1|| = 0.7172 → 0.72`, `cos(y1, x0) = 0.3518 → 0.35`; `||y2|| = 0.6862 → 0.69`, `cos(y2, x0) = 0.1565 → 0.16`. First 4 of the first edit: `[0.597, -0.093, -0.091, -0.088]`.
  - Toy function definitions are part of this blueprint (blueprint snippet run); they are labelled illustrative edits, not real weights.
  - Model canon (`data.ts` `TINY`, BRIEF canon): `dModel = 64` (so `g1`, `g2` are `(64,)`), `layers = 2` (this scene shows layer 1's pair; layer 2 repeats it), `block = 64`, `params = 125,248` (not shown as a scene number). Llama 3 8B has 32 layers (BRIEF canon; not needed on screen). Pre-norm form `x = x + sublayer(rmsnorm(x, g))` with no biases anywhere (BRIEF canon).
  - Check values: strip 1 `attn(rmsnorm(x, g1))`, strip 2 `rmsnorm(x, g1)`, strip 3 `x` (from matrix); sheet numbers 4.69, 4.99, 5.31, 0.72, 0.69, 1.00, 0.99, 0.35, 0.16 are all from the verified table above.
  - Design choices (not canon facts): depth shown 0–2 (layer 1's two sublayers), health dial `cos(x, x0)` scale 0.00–1.00, gauge ticks `0.00 / 0.50 / 1.00`, 2-decimal display.
- **Hand-drawn details:**
  1. Red pencil cut gap across the rope immediately above the active carabiner in Replace mode, with two frayed rope ends; the `start x0` tag is rubber-stamped `DETACHED` and the upper rope fades to ghost pencil. In Add mode the same anchor tag keeps the mint pencil note `x0 still on the line`.
  2. Brass carabiners drawn with a gate: clipped ones have the gate closed and a small mint pencil tick beside the gate (shape + mark, not colour alone); unclipped ones above a cut hang open and faded.
  3. Pencil ghost tick at `1.00` on the health dial, with a small blue arrow from the `start x0` anchor ring down to that ghost tick labelled `start`; live needle drawn thicker with a numeric stamp so needle and number agree.
  4. Woven station tags tied to the carabiners with a short thread, plus the bowline knot doodle at the rope's foot and the flag label `next layer ->`.
- **Avoid:**
  - Do not reuse GPT-2 2.3's till-roll receipt, running lines or pasted paper edit strips; this is a continuous climbing rope with brass carabiners, a dial and woven cloth strips — no paper slips. Do not reuse 4.1's fat hoses and plugboard (thin rope, no plugs, no RUN lever) or 5.1's valve wall.
  - Do not write `x = x + attn(x)` or `x = x + swiglu(x)`: each sublayer reads a normalised copy, so the formula must show `rmsnorm(x, g1)` / `rmsnorm(x, g2)` inside. Do not add a beta or bias to RMSNorm.
  - Do not imply Replace yields a zero row or zero norm: replace step 1 gives norm 0.72, health 0.35; step 2 gives norm 0.69, health 0.16. At step 0 nothing has been replaced yet in either mode.
  - Do not claim Tiny Llama has only one sublayer pair total: the scene shows layer 1's attention + SwiGLU pair, and Tiny Llama repeats it in layer 2 (2 layers × 2 sublayers = 4 edits in the full block, developed in 4.1). Do not draw the residual stream as a separate memory box beside the rope: the rope is `x`.
- **Implementation hints:**
  - File `src/llama3/chapters/lesson2/Ch2_3Residual.tsx`; pure helpers in `parts.tsx` (`rmsnorm`, `attn`, `swiglu`, `norm`, `cosTo`, `roll`); CSS `.ll2-` prefix, root `.ll2-residual` with `container-type: inline-size`.
  - State: `mode` (`"add" | "replace"`, default `"add"`), `step` (0–2, default 2), one `liveMsg`, check state (`idle | miss | solved | revealed`). Generate `X0` as `Array.from({ length: 64 }, (_, i) => -1 + (2 * i) / 63)` (matches `np.linspace(-1.0, 1.0, 64)`). Precompute `e1 = attn(rmsnorm(X0))`, `x1 = X0 + e1`, `e2 = swiglu(rmsnorm(x1))`, `x2 = x1 + e2`, `y2 = swiglu(rmsnorm(e1))`; verify in a unit test that `norm(x1)=4.99`, `norm(x2)=5.31`, `norm(e1)=0.72`, `norm(y2)=0.69`, `cosTo(x2, X0)=0.99`, `cosTo(e1, X0)=0.35`, `cosTo(y2, X0)=0.16`.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py, MarginNote, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughArrow, roughEllipse` from `../../../lib/rough`; `Sketch` from `../../../components/Doodle`; `TINY` from `../../data`; `./lesson.css`. Seed rope/carabiner/dial paths (`"ll2-rope"`, `"ll2-carabiner-1"`, `"ll2-carabiner-2"`, `"ll2-dial-arc"`).
  - Rope SVG: path segments split at the cut; in Replace at step ≥ 1 render upper segments with ghost pencil opacity and the lower active segment in ink; carabiners as small SVG groups with open/closed gate states. Mode buttons `aria-pressed`; `Back`/`Next` `disabled` at bounds; ticks `aria-current="step"`; every state change writes exactly one exact feedback string from the list to `liveMsg`. After switching to Replace at step 0 also show the visible hand-face nudge `Nothing replaced yet. Step forward to see the drop.`
  - Check strips: three `<button>`s with two-line content (`strip n` + expression, `overflow-wrap: anywhere`); single `role="status" aria-live="polite"` line; mint SVG tick + word `stamped`. Container queries at 480 / 350 / 280 (rope panel stacks above controls at ≤350, mode buttons stack at 280, compact dial). Gate transitions on `@media (prefers-reduced-motion: no-preference)`. No `any`, no `console.log`.
