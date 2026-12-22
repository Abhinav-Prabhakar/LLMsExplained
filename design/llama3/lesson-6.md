# Lesson 6 — Generate, cache, scale  (tab: "Serve at size")

**Promise:** Sample with taste, cache fewer keys with GQA, turn the dials to 8.03B, and fold the whole build onto one field-guide page.

**Story:** The machine is trained and a row of six odds is waiting; the last job is to serve it. First you draw a token on purpose — temperature, top-k, top-p and one seeded uniform on the canonical row (6.0). Then you stop recomputing the past by caching each token's keys and values, and see GQA shrink a 4 GiB rack to 1 GiB (6.1). With sampling and caching in hand, you slide seven measurements until Tiny Llama becomes the real 8B machine and stamp it 8,030,261,248 (6.2). Last, you fold the entire build — tokens, RoPE, grouped attention, SwiGLU, training, sampling and cache — onto one lighthouse field guide you can keep (6.3).

**Visual world:** "The dawn watch on the harbor." Four different places share the same notebook paper, ink and pencil, never the same composition: (6.0) a lab drip stand with a brass funnel on a sliding rail and six glass tubes whose widths are the odds, plus a perforated paper strip; (6.1) a quay warehouse pallet rack holding stencilled `128 KiB` boxes, with a hung manifest clipboard and a tied manila shipping tag; (6.2) an architect's drafting sheet taped to a table, with seven ruled scales, a ruled title block, a drawn slide rule, brass calipers and an `8B exact` stamp; (6.3) a keeper's fold-out field guide: one continuous harbor-lighthouse elevation, brass plaques with leader ticks, a builder's slate, an open logbook with a pre-ticked checklist, and one clipped reminder card. Palette stays the notebook's (`paper #FBF7EE`, `paper-2 #F4EEE0`, `ink #23201C`, `pencil #6E675E`, `pen-blue #2F5D8C`, `marker-red #C8462F`, `highlight #F6D64A`, `mint #BFE3C6`) plus brass-ochre pencil shading for plaques, tanks and calipers. Roles recur: pen-blue = keys/values, water, residual stair and arrows; marker-red = trimmed tubes, stamps and cut marks; yellow highlight = the winning tube, the active preset, the active plaque; mint = drawn ticks and confirmation. No emoji, no Unicode tick/cross glyphs, no box-inside-box (only 6.2's drafting sheet and 6.3's poster sheet are panels). Deliberately unlike GPT-2's Lesson 6: no raffle drum, ticket stubs on a wire, cut tickets or cumulative strip; no serving hatch, K/V card tray or two-lane odometers; no rotary radio dials, knife-switch vocab lever, target card or curling receipt tape; and the poster has no board-game horizontal bands, no numbered pencil rings, no vertical red `TRAIN IT` strip and no "Six sentences to keep". Also unlike its Course 02 neighbours: 6.0's glass tubes are not 1.0's accordion strip or 4.3's fanned cards; 6.1's uniform boxes are not 2.0's ticket rack or 4.2's cabinets; 6.2's drafting sheet is not 1.3's workbench, 6.1's rack or 5.2's kiln chart; 6.3's continuous elevation is not 1.3's parts tray.

**Code thread:** Lesson 6 lives in `src/llama3/chapters/lesson6/` (four chapter components, optional `parts.tsx`, `lesson.css`):
- `sampling.py` → `sample(logits, rng, temp=1.0, top_k=6, top_p=1.0)`: temperature → top-k → top-p → renormalize → seeded draw. The UI mirrors it with `softmaxAt` from `data.ts`, the hardcoded `default_rng(0)` uniform stream `SEED_U`, and an explicit greedy branch (no `T = 0` division).
- `kv_cache.py` → `kv_bytes(heads, layers, head_dim, bytes_per)` and `show(...)`: bytes per token and totals for 8B MHA, 8B GQA and Tiny, with the recompute-vs-cache pass counters `n(n+1)/2` vs `n`.
- `scale.py` → `count_params(vocab, C, L, H, KV, F)`: one parameter counter with `D = C // H`, GQA `wk`/`wv`, SwiGLU `3·C·F`, norms `2C`, untied `emb` + `lm_head`, no biases. Same formula powers every 6.2 readout and the check totals.
- `recap.py` → whole-model config summary (params, head_dim, KV per token and at full context) plus the canonical seeded pick; the same numbers feed the 6.3 plaque reminders.
- Shared names and shapes stay exact: `ids (B, T)`, `x (B, T, C)`, `q (B, T, H, D) → (B, H, T, D)`, `k, v (B, T, KV, D) → (B, KV, T, D)`, `k_rep, v_rep (B, H, T, D)`, `scores, attn (B, H, T, T)`, `logits, probs (B, T, vocab)`; weights `emb, lm_head, wq, wk, wv, wo, w_gate, w_up, w_down, g1, g2, g_f`; dims `B, T, C, H, KV, D, F, vocab` with `D = C // H`. The canonical row stays `prompt "the harbor at dawn was"`, `tokens [" quiet"," calm"," still"," empty"," bright"," loud"]`, `logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`, T=1 probs `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]`.

**Real result by the end:** The learner can run a NumPy sampler with temperature, top-k, top-p and a seeded draw that reproduces `" calm"` under `default_rng(0)`; calculate the KV cache in bytes and explain why GQA makes it four times smaller (128 KiB/token, 1 GiB at 8,192, vs 4 GiB for MHA); reproduce the three parameter counts (Tiny 125,248; Llama 3 8B 8,030,261,248; 70B 70,553,706,496) and the two doubling experiments from one `count_params`; and keep one field-guide sheet that explains and recalls the whole Llama 3 build.

---

## 6.0 — Sampling · "Draw from the funnel, with taste."

- **Intro (one line, shown under the title):** Temperature softens or sharpens the odds; top-p trims the tail. Then Llama 3 draws one token and keeps going.

- **Why this, now:** The forward pass ends in six logits for the next token after `"the harbor at dawn was"`. Taking the widest tube every time is greedy and repeats the same safe line forever; serving means softening or sharpening the odds, trimming the tail, then actually drawing — the step that feeds all later generation.

- **Main visual:** **Lab funnel & drip stand** — an open-paper lab bench scene, no frame, ~630px tall at 608px. Six glass tubes carry the renormalized odds as their *widths*; a brass funnel slides along a rail to the draw's uniform `u` and drips into the tube beneath it.
  - *Prompt slip (top-left, ~260px wide):* a torn paper slip typed `the harbor at dawn was`; under it a pencil note `logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`; a curved pencil arrow from the slip to the funnel mouth labelled `six next-token odds`.
  - *Stand and rail (full 608px, ~280px tall):* pencil uprights at both ends and a crossbar rail near the top; tick labels `0` and `1` at the rail's ends (pencil). The **brass funnel** (60px mouth, 38px tall, 44px hit area if tapped) sits on the rail with a small hand tag tied to it reading `u = 0.6370` (updates to the last drawn `u`). Its horizontal position tracks `u` across the kept tubes' span (with all six kept, `rackLeft + u × rackWidth`), so it always hovers over the tube that `u` selects and never over a trimmed stub.
  - *Six glass tubes (rack directly under the rail, 560px wide, 170px tall):* side by side with 6px gaps; kept tube width = `q_i × (rack width − gaps − trimmed stub widths)` where `q` is the renormalized odd, so kept tubes fill the rack in proportion to chance. Trimmed tubes collapse to a narrow empty dashed stub (18px at 608, 12px at 480/350, 6px at 280) with a pencil stopper, their legend word struck through and tagged `trimmed`; they hold no chance. Kept tubes are drawn as hand-sketched glass cylinders filled to a shared liquid level with pale pen-blue wash; the width, not the height, is the chance. A pencil dimension arrow above the rack reads `width = chance after renormalizing`.
  - *Tube labels:* a 3×2 legend grid directly under the rack (three columns × two rows, row-major in candidate order), tied to each tube centre by a thin pencil leader line so narrow tubes (`bright` 5.2%, `loud` 2.6%) never collide with their labels. Each cell stacks the token word in Patrick Hand 20px (`quiet`, `calm`, `still`, `empty`, `bright`, `loud`, from `CANONICAL.words`) over its chance in 14px body numerals (`42.4%` at defaults; always 1 decimal, including aria text).
  - *Readout line under the rack:* left `kept 6 of 6 · mass 1.000 → 1.000` (live; pre-renormalization kept mass to 3 dp → `1.000`); right, permanent pencil note `always greedy → " quiet"`.
  - *Controls (two columns 300px | 284px, 24px gutter):* left = three shared `Slider`s with 44px touch tracks and `−`/`+` 44×44px steppers beside each label: `Temperature` (0.0–2.0, step 0.1, default 1.0; value reads `1.0`, or `0.0 · greedy` at 0; end marks `0.0` and `2.0`), `Top-k` (1–6, step 1, default 6; value `all 6` at 6 else the number; end marks `1` and `all 6`), `Top-p` (0.10–1.00, step 0.05, default 1.00; value `off` at 1.00 else `0.90`; end marks `0.10` and `1.00`). Right = shared `Toggle` labelled `Greedy` with states `sampling` / `greedy`; a primary doodle button `Drip` (48px tall, small droplet doodle at left); an underlined `Reset` text button; and beneath them the **paper strip**.
  - *Paper strip:* a narrow printer-paper strip with perforation dots down both edges (a lab printout, not a ticket and never a cumulative strip): header `paper strip · default_rng(0)`; each completed draw prints one line `#1  u 0.6370  →  " calm"  25.7%` (draw number, 4-dp uniform, picked token with leading space, its renormalized percent at draw time). Printed lines stay as history when sliders move. Text scrolls only if > 4 lines; newest line is last.
  - *Dynamic funnel note:* beside the funnel tag, a small live line `same u → " calm"` shows what the last `u` would pick under the current odds (e.g. at T = 0.5 it reads `same u → " quiet"`).
  - **480px:** rack fills 480px, 4px gaps; prompt slip and logits note sit side by side on one top row; controls 250px | 206px with 20px gutter; tube labels stay the 3×2 leader-line legend grid under the tubes; paper strip under the right column; funnel tag stays; check tiles stay one row of three (~149px tiles, 12px gaps, mini racks scaled to ~118×54px).
  - **350px:** single column: prompt slip full width, rack full width with 3px gaps, 3×2 legend grid (16px hand words stacked over 12px body percentages), readout line wraps in two lines, three sliders full width (44px tracks) with steppers at the right of each label row, then `Greedy` toggle, `Drip` full width (48px), `Reset`, check tiles stacked full width (mini rack left, neutral caption right, ≥ 64px tall), paper strip full width (each draw wraps as `#1  u 0.6370` / `→ " calm" 25.7%`).
  - **280px:** rack 280px wide with 2px gaps, trimmed stubs 6px; legend grid 3 columns (15px hand words stacked over 12px body percentages); prompt slip full width; logits note wraps to two lines; slider end marks 11px, value wraps beneath its label if needed; steppers stay 44×44; check tiles stack vertically full width (≥ 64px tall each, mini rack left, neutral caption right).
  - **Animates (no-preference only):** slider change → tube widths and funnel position ease 160ms, percentages tick over; Drip → funnel slides to the new `u` over 200ms, a pen-blue drop forms and falls 180ms into the tube beneath, that tube's liquid dips and settles 120ms, and the new strip line prints with a 70ms fade; Reset snaps everything back. No ambient loop.
  - **Static reduced-motion pose:** defaults loaded and draw 1 printed: T = 1.0, k = 6 (`all 6`), p = 1.00 (`off`), greedy off; kept 6 of 6, tubes at widths 42.4 / 25.7 / 15.6 / 8.6 / 5.2 / 2.6%; funnel parked at `u = 0.6370` over the `calm` tube (quiet spans 0–0.4238 of the rack, calm 0.4238–0.6809); funnel tag `u = 0.6370`; dynamic note `same u → " calm"`; readout `kept 6 of 6 · mass 1.000 → 1.000`; paper strip showing `#1  u 0.6370  →  " calm"  25.7%`; check unanswered. Under reduced motion every control and Drip updates instantly with no slide, fall, print fade or ease.

- **Interaction:**
  - **State:** `T` (0.0–2.0 step 0.1, default 1.0), `k` (1–6, default 6), `p` (0.10–1.00 step 0.05, default 1.00), `greedy` (default false), `drawsUsed` (starts at 1 because draw 1 is pre-printed; max 12), `printed` (array of strip entries; initial one entry for draw 1; each entry stores `{n, u, tokenIndex, pctAtDraw}`), check state (separate). Hardcoded stream `SEED_U = [0.6370, 0.2698, 0.0410, 0.0165, 0.8133, 0.9128, 0.6066, 0.7295, 0.5436, 0.9351, 0.8159, 0.0027]`; never call `Math.random()`.
  - **Odds computation, in this order:** (1) `effectiveGreedy = greedy || T === 0`; if true → `keep = [0]`, `q = [1,0,0,0,0,0]`, `massBefore = 1`. (2) Else `p1 = softmaxAt(T)` (from `data.ts`; T ≥ 0.1 here, so the clamp never fires). (3) `order = argsort descending stable` (logits are strictly descending, so `[0,1,2,3,4,5]`; compute anyway). (4) top-k: `topK = order.slice(0, k)`. (5) top-p only when `p < 1.00`: `cum = cumsum(p1[topK])`; find the smallest `m` (1..k) with `cum[m-1] ≥ p − 1e-12`, or `m = k` if none; `keep = topK.slice(0, m)` (always at least the top tube; if the top-k mass is below `p`, all `k` stay). (6) `massBefore = sum(p1[keep])`; `q_i = p1_i / massBefore` for kept tubes and 0 for the rest. (7) pick index = first index where `cumsum(q) ≥ u` (identical to `np.searchsorted(np.cumsum(q), u)` in the snippet).
  - **Controls:**
    - Three sliders (native range, arrow keys step by step size, Home/End jump to ends); `−`/`+` buttons nudge one step (T ±0.1, k ±1, p ±0.05) and are 44×44px. When `greedy === true`, all three sliders receive `disabled` and a small pencil note `dials off while greedy` appears above them; turning Greedy off restores stored values.
    - `Greedy` toggle: on → `quiet` 100%, other tubes trimmed, funnel note reads `same u → " quiet"`. Off → previous T/k/p apply again.
    - `Drip` (Enter/Space or tap): `u = SEED_U[drawsUsed]`; compute pick under the current `q`; append `#{drawsUsed + 1}  u {u.toFixed(4)}  →  "{token}"  {pct}%` where `pct = (q[pick] * 100).toFixed(1)`; increment `drawsUsed`. When `drawsUsed === 12`, `Drip` becomes disabled and reads `stream done — reset`. Tapping the funnel or the rack is a pointer shortcut for the same handler (not a separate tab stop).
    - `Reset`: restores T = 1.0, k = 6, p = 1.00, greedy = false, clears printed lines back to the single pre-printed draw 1 (`u = 0.6370 → " calm" 25.7%`), `drawsUsed = 1`. Check state untouched.
  - **Transitions:** moving a slider/toggle never advances the draw. The funnel stays at the last drawn `u` (its perch follows the kept span); tube widths change under it, and the `same u → …` note updates (e.g. last `u = 0.6370`: `" calm"` at T = 1.0, `" quiet"` at T = 0.5, `" still"` at T = 1.5, `" calm"` at T = 0.7 with top-p 0.90).
  - **Exact nudges (pencil caption under the readout, one at a time, priority top→bottom; all ≤ 10 words):**
    1. `greedy === true`: `Greedy locks the funnel: quiet, 100%, every drop.`
    2. `T === 0`: `T = 0.0: quiet takes everything. That is greedy.`
    3. `k === 1`: `Top-k 1 is greedy in disguise.`
    4. `T === 2.0 && k === 6 && p === 1.00`: `T = 2.0: loud climbs to 7.2%.`
    5. `T === 0.7 && k === 6 && p === 0.90`: `Kept 3 of 6; top-p 0.90 cuts after still.`
    6. `T === 1.0 && k === 6 && p === 0.90`: `Kept 4 of 6: empty pushes past 0.90.`
    7. `kept.length === 1` (and none of 1–6): `One tube left: it renormalizes to 100%.`
  - **Accessibility / live region:** one visually hidden `role="status" aria-live="polite" aria-atomic="true"` element per chapter. It receives: on Drip `Draw {n}: u {u.toFixed(4)}, picked "{token}" at {pct} percent.`; on check activation the check feedback text. Slider changes are not announced through it (native range announces its own value; `aria-valuetext` on each slider reads e.g. `Temperature 1.0`, `Top-k all 6`, `Top-p off`). Tube legend is real HTML text (not only SVG text), so the six words and percentages are always readable. Visible caption line (not a live region) shows the current nudge.
  - **Keyboard:** Tab order = Temperature slider → its − / + buttons → Top-k slider → its − / + → Top-p slider → its − / + → Greedy toggle → Drip → Reset → the three check tiles. Enter/Space activate buttons and toggle; visible focus ring is the shell's 2.5px dashed pen-blue outline; focus stays on Drip after a draw.
  - **Tap:** sliders 44px tall; steppers, toggle and buttons ≥ 44px; check tiles ≥ 88px tall at ≥ 350px and ≥ 64px tall stacked at 280px; Drip 48px tall. No hover-only information.

- **Copy:**
  - Heading: `Draw from the funnel, with taste.`
  - Intro: `Temperature softens or sharpens the odds; top-p trims the tail. Then Llama 3 draws one token and keeps going.`
  - Paragraph above the rack: `Taking the widest tube every time writes the same safe line forever. Temperature bends the odds, top-k and top-p trim the tail, and one uniform number picks a tube.`
  - Paragraph under the rack (above controls): `Cut tubes keep no chance. Whatever survives is renormalized, stretching back to fill 1, and the funnel slides to u.`
  - Labels and arrow notes: prompt `the harbor at dawn was`; `logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`; `six next-token odds`; rail `0` / `1`; funnel tag `u = 0.6370`; `same u → " calm"`; `width = chance after renormalizing`; tube words `quiet` `calm` `still` `empty` `bright` `loud`; `trimmed`; `kept 6 of 6 · mass 1.000 → 1.000`; `always greedy → " quiet"`; control labels `Temperature`, `Top-k`, `Top-p`; values `1.0` / `0.0 · greedy` / `all 6` / `off` / `0.90`; `dials off while greedy`; toggle `Greedy` with `sampling` / `greedy`; buttons `Drip`, `Reset`, `stream done — reset`; strip header `paper strip · default_rng(0)`; strip line `#1  u 0.6370  →  " calm"  25.7%`; `press Drip`.
  - Nudges: the seven exact strings under Interaction.
  - Caption/bridge: `One drop drawn; feed it back and repeat. Next: why each repeat need not re-read the past.`
  - *(Prose count: 6 + 19 + 29 + 20 + 17 = 91 words, excluding code, labels, arrow notes and feedback strings.)*

- **Check yourself:** Format: **tap the tube rack** — three mini tube-rack diagrams drawn as buttons directly on the open paper under the stand/controls (no card, no border, no panel). At 608px they sit in one row (three ~180px tiles, 16px gaps); at 350/280px they stack full width with the mini rack at left and a neutral caption at right.
  - Prompt (handwritten, 9 words): `Temperature drops to 0. Which rack do you get?`
  - Options (each a real `<button>` with a mini rack SVG, `aria-pressed`, ≥ 44px tall, drawn at ~140×64px at 608px):
    - **Tile 1 — flat rack:** six tubes of equal width (1/6 each), full pale-blue wash. `aria-label="Flat rack: six equal tubes"`; caption `flat`.
    - **Tile 2 — leaning rack:** six tubes at T = 1 odds, widths 42.4 / 25.7 / 15.6 / 8.6 / 5.2 / 2.6%, the first labelled `quiet`. `aria-label="Leaning rack: six tubes stepping down from wide to narrow"`; caption `leaning`.
    - **Tile 3 — one full tube:** a single full-width tube labelled `quiet` with 100%, then five dashed empty tubes with pencil stoppers. `aria-label="One full tube labelled quiet, five empty tubes"`; caption `one full tube`.
  - Correct answer: **Tile 3 — all mass on `" quiet"` at 100%.**
  - On Tile 3: mint drawn tick stamp over the tile + body-font reveal beneath:
    `All mass on " quiet" — 100%. As T → 0 the sharpest logit takes every drop; that is greedy.`
  - On Tile 1 (miss): pencil nudge (hand, 9 words): `Flat is high T; near zero the gaps stretch.`
  - On Tile 2 (miss): pencil nudge (hand, 10 words): `Leaning is T = 1. At zero, quiet takes all.`
  - Retries: all three tiles stay live; choosing another tile replaces the nudge with that tile's feedback; no wrong state is stored, no red X, no "Wrong". Keyboard: the three tiles are ordinary buttons in tab order, Enter/Space selects; feedback text goes into the chapter's single `aria-live="polite"` status region and is also shown visibly beneath the tiles.

- **Python snippet:** `sampling.py` — tested with `python3` + NumPy 2.5.4 (18 lines).

```python
# sampling.py — temperature, top-k, top-p, then one seeded default_rng(0) draw
import numpy as np

tokens = [" quiet", " calm", " still", " empty", " bright", " loud"]
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])          # (6,)
def sample(logits, rng, temp=1.0, top_k=6, top_p=1.0):
    p = np.exp((logits - logits.max()) / temp); p /= p.sum()
    order = np.argsort(-p, kind="stable")[:top_k]           # top-k survivors
    order = order[:np.searchsorted(np.cumsum(p[order]), top_p - 1e-12) + 1]
    q = np.zeros_like(p); q[order] = p[order]; q /= q.sum() # renormalized (6,)
    i = int(np.searchsorted(np.cumsum(q), rng.random()))    # one seeded draw
    return np.flatnonzero(q), q, tokens[i]

kept, q, pick = sample(logits, np.random.default_rng(0))
print("default", kept, "->", np.round(q[kept], 3), "picked", repr(pick))
kept, q, pick = sample(logits, np.random.default_rng(0), 0.7, 6, 0.90)
print("kept", kept.tolist(), "->", np.round(q[kept], 3))
print("picked", repr(pick))
```

  - Expected output (verified):
    ```
    default [0 1 2 3 4 5] -> [0.424 0.257 0.156 0.086 0.052 0.026] picked ' calm'
    kept [0, 1, 2] -> [0.578 0.283 0.139]
    picked ' calm'
    ```
  - Point at: `order = order[:np.searchsorted(np.cumsum(p[order]), top_p - 1e-12) + 1]` — top-p keeps the smallest ranked prefix whose odds reach `top_p`, always keeping the crossing tube (at T = 0.7, p = 0.90 the cumsums are 0.5266, 0.7844, 0.9106, so tubes 0–2 survive); and `i = int(np.searchsorted(np.cumsum(q), rng.random()))` — one uniform number from `default_rng(0)` (u = 0.6370) walked along the renormalized odds; both calls use a fresh `default_rng(0)` so each starts at u = 0.6370. `np.argmax(logits)` = 0 is greedy (`" quiet"`), identical to T → 0 or top-k 1. The UI clamps T to 0.1 when not greedy; the T = 0 case is the explicit one-hot branch.

- **Numbers:** every value verified with `python3` + NumPy 2.5.4 and against `BRIEF.md` / `data.ts`.
  - Canonical row (`CANONICAL` in `data.ts`, BRIEF § "One canonical next-token distribution"): prompt `"the harbor at dawn was"`; tokens `[" quiet", " calm", " still", " empty", " bright", " loud"]`; logits `[3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`. At T = 1 (`softmaxAt(1)` full precision): `[0.423805, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772]` = display `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]` = 42.4 / 25.7 / 15.6 / 8.6 / 5.2 / 2.6%. The unrounded six odds sum to 1.
  - Key settings (order: quiet, calm, still, empty, bright, loud; `u = 0.6370` is draw 1's uniform):

    | Setting (T, k, p) | Kept indices | q (renormalized) | Mass before renorm | Pick at u = 0.6370 |
    | --- | --- | --- | --- | --- |
    | Greedy or T = 0.0 | [0] | 1, 0, 0, 0, 0, 0 | 1.000 | " quiet" (100%) |
    | 1.0, 6, 1.00 (default) | [0,1,2,3,4,5] | 0.4238, 0.2571, 0.1559, 0.0856, 0.0519, 0.0258 | 1.000 | " calm" (25.7%) |
    | 0.5, 6, 1.00 | [0,1,2,3,4,5] | 0.6399, 0.2354, 0.0866, 0.0261, 0.0096, 0.0024 | 1.000 | " quiet" (64.0%) |
    | 0.7, 6, 1.00 | [0,1,2,3,4,5] | 0.5266, 0.2578, 0.1262, 0.0536, 0.0262, 0.0096 | 1.000 | " calm" (25.8%) |
    | 0.7, 6, 0.90 (snippet run) | [0,1,2] | 0.578, 0.283, 0.139, 0, 0, 0 (exact 0.5783, 0.2831, 0.1386) | 0.911 (0.9106) | " calm" (28.3%) |
    | 1.0, 6, 0.90 | [0,1,2,3] | 0.4595, 0.2787, 0.1690, 0.0928, 0, 0 | 0.922 | " calm" |
    | 1.0, 3, 1.00 | [0,1,2] | 0.5065, 0.3072, 0.1863, 0, 0, 0 | 0.837 | " calm" |
    | 1.0, 6, 0.80 | [0,1,2] | 0.5065, 0.3072, 0.1863, 0, 0, 0 | 0.837 | " calm" |
    | 1.5, 6, 1.00 | [0,1,2,3,4,5] | 0.3361, 0.2408, 0.1726, 0.1157, 0.0829, 0.0520 | 1.000 | " still" |
    | 2.0, 6, 1.00 | [0,1,2,3,4,5] | 0.2914, 0.2270, 0.1768, 0.1310, 0.1020, 0.0719 | 1.000 | " still" |
    | 0.1, 6, 1.00 | [0,1,2,3,4,5] | 0.9933, 0.0067, 0, 0, 0, 0 | 1.000 | " quiet" |
    | 0.5, 6, 0.80 | [0,1] | 0.7311, 0.2689, 0, 0, 0, 0 | 0.875 | " quiet" |
  - Other display percentages: T = 0.5 → 64.0, 23.5, 8.7, 2.6, 1.0, 0.2; T = 0.7 → 52.7, 25.8, 12.6, 5.4, 2.6, 1.0; T = 1.5 → 33.6, 24.1, 17.3, 11.6, 8.3, 5.2; T = 2.0 → 29.1, 22.7, 17.7, 13.1, 10.2, 7.2 (used in the T = 2.0 nudge: loud 7.19% → 7.2%); T = 0.1 → 99.3, 0.7, 0.0, 0.0, 0.0, 0.0.
  - Top-p prefix cutoffs at k = 6 over every reachable slider value (step 0.05; p = 1.00 = no cut), verified by `cumsum`:
    - T = 0.5: 0.10–0.60 → 1 kept; 0.65–0.85 → 2; 0.90–0.95 → 3; 1.00 → 6. (Cumsum edges: 0.6399, 0.8753, 0.9620, 0.9880, 0.9976, 1.0000.)
    - T = 0.7: 0.10–0.50 → 1; 0.55–0.75 → 2; 0.80–0.90 → 3; 0.95 → 4; 1.00 → 6. (Edges: 0.5266, 0.7844, 0.9106, 0.9641, 0.9904, 1.0000.)
    - T = 1.0: 0.10–0.40 → 1; 0.45–0.65 → 2; 0.70–0.80 → 3; 0.85–0.90 → 4; 0.95 → 5; 1.00 → 6. (Edges: 0.4238, 0.6809, 0.8368, 0.9223, 0.9742, 1.0000.)
    - T = 1.5: 0.10–0.30 → 1; 0.35–0.55 → 2; 0.60–0.70 → 3; 0.75–0.85 → 4; 0.90 → 5; 0.95–1.00 → 6. (Edges: 0.3361, 0.5769, 0.7495, 0.8651, 0.9480, 1.0000.)
    - T = 2.0: 0.10–0.25 → 1; 0.30–0.50 → 2; 0.55–0.65 → 3; 0.70–0.80 → 4; 0.85–0.90 → 5; 0.95–1.00 → 6. (Edges: 0.2914, 0.5184, 0.6952, 0.8261, 0.9281, 1.0000.)
    - Top-k (any T): keeps ranks `< k` before top-p; if top-p is then applied, the cutoff is searched over the top-k survivors (e.g. T = 1.0, k = 3, p = 0.90 keeps all 3 since 0.8368 < 0.90; T = 0.7, k = 2, p = 0.90 keeps both, mass 0.7844).
  - Seeded stream: first 12 draws of `np.random.default_rng(0).random(12)`, rounded to 4 dp as listed in BRIEF (full precision values in parentheses): `0.6370` (0.636962), `0.2698` (0.269787), `0.0410` (0.040974), `0.0165` (0.016528), `0.8133` (0.813270), `0.9128` (0.912756), `0.6066` (0.606636), `0.7295` (0.729497), `0.5436` (0.543625), `0.9351` (0.935072), `0.8159` (0.815854), `0.0027` (0.002739). The 4-dp stream produces the same picks as the full-precision stream at every setting in the table above.
  - Draw log at defaults with the 4-dp stream (reset, then Drip repeatedly): #1 u 0.6370 → " calm" (25.7%); #2 0.2698 → " quiet" (42.4%); #3 0.0410 → " quiet"; #4 0.0165 → " quiet"; #5 0.8133 → " still" (15.6%); #6 0.9128 → " empty" (8.6%); #7 0.6066 → " calm"; #8 0.7295 → " still"; #9 0.5436 → " calm"; #10 0.9351 → " bright" (5.2%); #11 0.8159 → " still"; #12 0.0027 → " quiet".
  - Same u = 0.6370 under other settings (for tests): T = 0.5 → " quiet"; T = 0.7, k = 6, p = 0.90 → " calm"; T = 1.5 → " still"; T = 2.0 → " still"; T = 1.0, k = 3 → " calm"; T = 1.0, p = 0.90 → " calm"; T = 0.5, p = 0.80 → " quiet"; greedy or T = 0 → " quiet".
  - Check values: flat rack = 1/6 each (16.7%); leaning rack = T = 1.0 odds 42.4 / 25.7 / 15.6 / 8.6 / 5.2 / 2.6%; T → 0 = `" quiet"` 100%, five tubes trimmed.
  - Snippet totals: default kept `[0 1 2 3 4 5]`, q `[0.424 0.257 0.156 0.086 0.052 0.026]`, pick `' calm'` at u = 0.6370; T = 0.7, p = 0.90 kept `[0, 1, 2]`, q `[0.578 0.283 0.139]`, pick `' calm'` (verified output above).

- **Hand-drawn details:**
  1. The **funnel rail** carries a pencil tick at the last `u` with a hand-drawn `u` arrow pointing down the funnel's mouth; both rail ends are labelled `0` and `1` in pencil so the "slides to u" mechanic is visible on the drawing, not explained in prose.
  2. Each trimmed tube gets a **pencil stopper cap** and a struck-through legend word plus a small `trimmed` tag — removal is shown by shape and word, never colour alone.
  3. The **dimension arrow** above the rack (`width = chance after renormalizing`) spans the widest and a narrow tube with small ticks, reinforcing that width, not liquid height, carries the odd.
  4. The **paper strip** has perforation dots along both edges and a torn top edge; the newest line is underlined in red pencil, and the greedy note `always greedy → " quiet"` sits just above it as a standing comparison.

- **Avoid:**
  - Do not reuse GPT-2 6.0's raffle drum, ticket stubs on a wire, ticket-cutting scissors, cumulative 0→1 strip with boundary flags, "ticket slip", `Draw a token`, or the seed-7 log; no tickets anywhere.
  - Do not show pre-renormalization odds on the tubes. After top-p 0.90 at T = 0.7, `quiet` is 57.8%, not 52.7%; the raw kept mass (0.911) appears only in the `kept … mass` readout.
  - Do not imply top-p keeps a fixed number of tubes (at T = 1.0, p = 0.90 it keeps four; at T = 0.7 it keeps three) or that a trimmed tube keeps any chance.
  - Do not call `softmaxAt(0)` or divide by zero: greedy and T = 0 branch to the one-hot first. Never use `Math.random()`.
  - Do not mark trimmed vs kept by colour alone (stopper + struck word + `trimmed` tag + zero width).
  - Do not turn the check into a bordered QuizCard; the three mini racks are drawn on the open page.

- **Implementation hints:**
  - Files: `Ch6_0Sampling.tsx`, shared helpers/constants in `parts.tsx`, styles in `lesson.css` (`.ll6-` prefix, root `.ll6-ch0` with `container-type: inline-size`).
  - Imports: `Slider` from `../../../components/Slider`; `Toggle` from `../../../components/Toggle`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `Swoosh` / `Sketch` from `../../../components/Doodle` if useful; `SEED_U` and pure math in `parts.tsx`; data from `CANONICAL`, `softmaxAt` in `../../data`; `usePrefersReducedMotion` from `../../../home/useReducedMotion` for the funnel glide (or gate everything purely in CSS `@media (prefers-reduced-motion: no-preference)`).
  - Pure helper in `parts.tsx`: `computeSampling(T, k, p, greedy, logits = CANONICAL.logits)` returning `{ q, keep, massBefore, isGreedy }` — mirror the snippet exactly (`searchsorted(cum, p - 1e-12) + 1` on the top-k survivors) and unit-check the Numbers table (especially T = 0.7/p = 0.90 and T = 1.0/p = 0.90). `pickIndex(q, u)` = linear scan first `cumsum ≥ u`.
  - Rendering: one SVG for the stand, rail, funnel and six tubes (tube x/widths from cumulative `q`, gaps constant; trimmed stubs fixed 18/12/6px at 608/480–350/280), with the HTML legend grid/percentages beneath so text is selectable and screen-readable; funnel x = keptLeft + u × keptSpan (equals `rackLeft + u × rackWidth` when all six tubes are kept; stubs sit to the right); drop animation via a CSS class gated in `@media (prefers-reduced-motion: no-preference)`. Paper strip as real HTML list (newest entry `aria-current` optional).
  - Container breakpoints: base ≥ 560px; `@container (max-width: 560px)` for 480; `@container (max-width: 380px)` for 350; `@container (max-width: 300px)` for 280. Only the code slip may scroll sideways.
  - Accessibility: sliders get `aria-valuetext` (e.g. `Temperature 1.0`, `Top-k all 6`, `Top-p off 0.95`, `Temperature 0.0 greedy`); stepper buttons get `aria-label="Decrease Temperature"` / `"Increase Temperature"` etc.; check tiles use `aria-pressed`; single `role="status"` live region for Drip and check messages.

---

## 6.1 — KV cache · "Cache less with shared keys."

- **Intro (one line, shown under the title):** Generation caches each token's keys and values. GQA makes that cache four times smaller.

- **Why this, now:** You can now draw a token, but generating even ten tokens the naive way recomputes the keys and values of every earlier token at every step. They never change once written, so storing them is exact; and because Llama 3's GQA stores only 8 KV heads per layer instead of 32, the stored pile is four times smaller than full multi-head attention.

- **Main visual:** **Quay warehouse pallet rack** — an open-paper warehouse scene, no frame, ~560px tall at 608px. Pallets are built from **one box = 128 KiB**; a box is exactly one token of 8B GQA cache, so the rack's height in boxes *is* the memory.
  - *Preset plates (top row, full width, three buttons ≥ 44px tall):* stencilled crate-lid plates `MHA · 32 KV`, `GQA · 8 KV`, `Tiny · 2 KV`; active plate gets a yellow highlighter swipe and ink underline; `aria-pressed`. A small tag beside the active plate shows the dtype: `bf16` for MHA/GQA (2 bytes per number) and `float32` for Tiny (4 bytes, matching the lab).
  - *Rack (left column, 356px wide, ~420px tall):* two pencil uprights and eight horizontal shelf beams, 46px per shelf, bay 0 at the bottom through bay 7 at the top (tiny bay ticks `0`–`7` on the left upright). One filled shelf = 1,024 tokens of context. Filled shelves (count = `ctx / 1024`, stacked from bay 0 up) each hold:
    - **GQA:** one pallet stack drawn as three stencilled boxes (`128 KiB` on the front box) + label `1,024 boxes · 128 MiB`.
    - **MHA:** four small pallet stacks side by side (so 4× the boxes is visible) + label `4 pallets · 4,096 boxes · 512 MiB`.
    - Empty shelves are bare beams with a faint pencil `empty`.
    - **Tiny preset:** the rack collapses to a single shelf bay holding one stencilled `128 KiB` box drawn in outline with its left quarter filled yellow + hatched at 64 tokens, labelled `32 KiB = ¼ box` and `64 × 512 B`; no other shelves (at shorter contexts the fill fraction and labels follow the live rule under Interaction).
  - *Manifest clipboard (right column, 228px wide, top-aligned to the rack):* a drawn clipboard with a brass clip and ruled lines (a prop, not a bordered UI card):
    - header `manifest · KV cache`; big hand total `1 GiB`; under it `1,073,741,824 bytes`;
    - `128 KiB / token`; formula line `2 × 32 layers × 8 KV heads × 128 × 2 B`;
    - ruled divider; three counter lines: `passes with cache` → `8,192`; `passes if recomputed` → `33,558,528`; `saved` → `33,550,336`.
    - MHA values: `4 GiB`, `4,294,967,296 bytes`, `512 KiB / token`, `2 × 32 layers × 32 KV heads × 128 × 2 B`, counters `8,192`, `33,558,528`, `33,550,336` (pass counts depend on tokens only, not heads).
    - Tiny values: `32 KiB`, `32,768 bytes`, `512 B / token`, `2 × 2 layers × 2 KV heads × 16 × 4 B`, counters `64`, `2,080`, `2,016`.
  - *Context control (full width, under rack + manifest):* shared `Slider` labelled `context (tokens)` with live value `8,192`; range 0–8,192 step 1,024 with marks `0`, `2,048`, `4,096`, `6,144`, `8,192` for MHA/GQA; when Tiny is selected the range is 0–64 step 1 with marks `0`, `16`, `32`, `48`, `64` and value `64`. Track 44px touch height.
  - *Live pencil caption (one line under the rack, ≤ 10 words, preset-dependent):* `One 128 KiB box per token; 1,024 boxes a shelf.` (GQA, ctx > 0) · `Four boxes per token; 4,096 on each shelf.` (MHA, ctx > 0) · `Tiny's whole window is a quarter of one box.` (Tiny, ctx > 0) · `No tokens cached yet: slide the context up.` (ctx = 0, any preset).
  - *Shipping-tag check (below the caption):* a manila tag with a reinforced hole, drawn twine looping up to the rack's leg; on the tag the prompt and three ink-stamp tiles `1 GiB`, `4 GiB`, `16 GiB`; the check is deliberately independent of the current preset/slider state (it always asks about GQA at 8,192).
  - **480px:** grid 286px | 174px with 20px gutter; rack shelves 42px tall; manifest text 13px with counter labels wrapping above their values; context slider full width; tag full width below.
  - **350px:** single column: three preset plates in one row (each ~108px wide, two-line labels `MHA` / `32 KV`); full-width rack with 38px shelves, shelf labels shortened to `1,024 × 128 KiB` for GQA and `4 × 1,024 boxes` for MHA; the manifest becomes ruled readout lines on the page (clip drawn at the left edge), big total 34px, formula and counters wrapping as label/value pairs; context slider below (44px track); tag below with prompt and the three stamp tiles in one row ≥ 44px tall.
  - **280px:** shelf rows 34px; MHA still draws four mini stacks (20px wide each, 3px gaps) with the `4 × 1,024 boxes` label; manifest counters stack one per line (`passes with cache 8,192` / `if recomputed 33,558,528` / `saved 33,550,336`); preset plates show `MHA` / `32 KV`, `GQA` / `8 KV`, `Tiny` / `2 KV`; slider marks `0`, `4,096`, `8,192` (Tiny `0`, `32`, `64`); tag tiles wrap if needed but stay ≥ 44px tall; no horizontal scroll.
  - **Animates (no-preference only):** switching preset → racks and stacks settle with a 160ms ease-out and 60ms stagger, total counts up 180ms; moving the context slider → new shelves/pallets appear or lift instantly while dragging (no tween), counters update live; nothing loops.
  - **Static reduced-motion pose:** **8B GQA at context 8,192**: full rack of 8 shelves each holding one pallet (`1,024 boxes · 128 MiB`), total `1 GiB` / `1,073,741,824 bytes`, `128 KiB / token`, formula `2 × 32 layers × 8 KV heads × 128 × 2 B`, counters `8,192` / `33,558,528` / `33,550,336`, context label `8,192`, caption `One 128 KiB box per token; 1,024 boxes a shelf.`, tag unanswered. Under reduced motion every preset switch and slider move updates instantly with no stagger, count-up or settle.

- **Interaction:**
  - **State:** `preset` = `"mha" | "gqa" | "tiny"` (default `"gqa"`), `ctx` (default `8192`), check choice (separate). Preset switch sets `ctx = preset === "tiny" ? 64 : 8192`.
  - **Derived values:** `layers = preset === "tiny" ? 2 : 32`; `kvHeads = preset === "mha" ? 32 : preset === "gqa" ? 8 : 2`; `D = preset === "tiny" ? 16 : 128`; `bytesPer = preset === "tiny" ? 4 : 2`; `perToken = 2 × layers × kvHeads × D × bytesPer`; `totalBytes = perToken × ctx`; `shelves = preset === "tiny" ? (ctx > 0 ? 1 : 0) : ctx / 1024`; `palletTokens = 1024`; GQA boxes = `ctx`; MHA boxes = `4 × ctx`; recompute passes = `ctx × (ctx + 1) / 2`; cached passes = `ctx`; saved = `recompute − ctx`. Use `KV` and `fmt` from `data.ts` for 8B/Tiny canon values, `LLAMA3_8B.kvHeads` etc.
  - **Controls:**
    - Preset plates: real `<button aria-pressed>`; Enter/Space selects; switching resets `ctx` to that preset's full context (8,192 or 64).
    - Context slider: native range; Arrow keys step size (1,024 for 8B presets, 1 for Tiny), Home/End jump to 0 / max; `aria-valuetext` e.g. `8,192 tokens`. For Tiny, update the box fill fraction = `ctx / 256` of the 128 KiB box (= `ctx / 64 × 0.25`) and the bracket label / readout bytes live (`ctx × 512 B`, shown in B and KiB; at 64 tokens `32 KiB = ¼ box` and `64 × 512 B`).
    - No other controls; the rack/manifest are read-only drawings with real HTML text.
  - **Exact caption strings** (replaces the previous one; all ≤ 10 words): listed under Main visual (4 strings).
  - **Check interactions:** the three stamp tiles are `<button>`s with `aria-pressed`; feedback replaces the previous one; all tiles stay live.
  - **Live region:** one `role="status" aria-live="polite" aria-atomic="true"` per chapter. On preset switch: `{MHA|GQA|Tiny} at {ctx} tokens: {total}.` (e.g. `GQA at 8,192 tokens: 1 GiB.`); on check activation the check feedback text. Context slider changes are announced natively by the range input (set `aria-valuetext`); do not duplicate them in the live region.
  - **Keyboard:** Tab order = preset plates (3) → context slider → the three tag stamp tiles. Focus ring is the shell's 2.5px dashed pen-blue outline; focus stays on the slider after arrow keys and on the plate after switching.
  - **Tap:** plates, tiles and buttons ≥ 44px tall; slider track 44px; no drag-only controls, no hover-only info.

- **Copy:**
  - Heading: `Cache less with shared keys.`
  - Intro: `Generation caches each token's keys and values. GQA makes that cache four times smaller.`
  - Paragraph above the rack: `To generate token ten, attention needs keys and values for every token before it. Without help it recomputes them all; with a cache it stores each once.`
  - Paragraph under the scene (above the tag): `GQA keeps 8 KV heads per layer instead of 32, then copies each four times while computing. Fewer boxes, same logits.`
  - Labels and arrow notes: preset plates `MHA · 32 KV`, `GQA · 8 KV`, `Tiny · 2 KV`; dtype `bf16` / `float32`; rack stencil `KV CACHE · 128 KiB BOXES`; bay ticks `0`–`7`; box stencil `128 KiB`; shelf labels `1,024 boxes · 128 MiB` (GQA), `4 pallets · 4,096 boxes · 512 MiB` (MHA), `empty`; Tiny `32 KiB = ¼ box`, `64 × 512 B`; manifest `manifest · KV cache`, `1 GiB`, `1,073,741,824 bytes`, `128 KiB / token`, `512 KiB / token`, `512 B / token`, `2 × 32 layers × 8 KV heads × 128 × 2 B`, `passes with cache`, `passes if recomputed`, `saved`; control `context (tokens)`; tag `shipping tag`; stamp tiles `1 GiB`, `4 GiB`, `16 GiB`.
  - Per-state captions: the four exact strings under Main visual.
  - Caption/bridge: `Cache warm. Next: stack the layers and widen the tower until Tiny becomes 8B.`
  - *(Prose count: 5 + 14 + 27 + 21 + 14 = 81 words, excluding code, labels, diagram text, captions and feedback strings.)*

- **Check yourself:** Format: **shipping tag with stamp tiles** — the manila tag tied to the rack's leg directly on the open page (no card, no panel); the prompt in hand at the top of the tag, three ink-stamp tile buttons (`1 GiB`, `4 GiB`, `16 GiB`) beneath it.
  - Prompt (handwritten, 7 words): `Full GQA rack, 8,192 tokens. Shipping weight?`
  - Options: `1 GiB` · `4 GiB` · `16 GiB` (each a real `<button>` ≥ 44px tall, `aria-pressed`).
  - Correct answer: **`1 GiB`**.
  - On `1 GiB`: mint drawn tick stamp across the tag + body-font reveal below the tag:
    `1 GiB. 8,192 tokens × 128 KiB = 1,073,741,824 bytes. GQA stores 8 shared KV heads, not 32.`
  - On `4 GiB` (miss): pencil nudge (hand, 10 words): `4 GiB is MHA's 32 KV heads. GQA stores 8.`
  - On `16 GiB` (miss): pencil nudge (hand, 8 words): `One token is 128 KiB. Multiply by 8,192.`
  - Retries: tiles stay live; selecting another replaces the feedback; no wrong state kept, no red X, no "Wrong". Keyboard: ordinary buttons in tab order, Enter/Space; feedback goes to the single `aria-live` status region and is shown visibly.

- **Python snippet:** `kv_cache.py` — tested with `python3` + NumPy 2.5.4 (15 lines).

```python
# kv_cache.py — bytes cached per token, for three setups
def kv_bytes(heads, layers, head_dim, bytes_per):
    return 2 * heads * layers * head_dim * bytes_per      # K and V, every layer

def show(name, heads, layers, head_dim, bytes_per, ctx):
    per = kv_bytes(heads, layers, head_dim, bytes_per)
    total = per * ctx
    if per >= 1024:
        print(f"{name:10s} {per:>6,} B/token = {per // 1024:>3} KiB | {ctx} tokens = {total:,} B = {total // 2**30} GiB")
    else:
        print(f"{name:10s} {per:>6,} B/token | {ctx} tokens = {total:,} B = {total // 1024} KiB")

show("8B MHA", 32, 32, 128, 2, 8192)   # 32 KV heads, fp16/bf16
show("8B GQA", 8, 32, 128, 2, 8192)    # 8 shared KV heads, fp16/bf16
show("Tiny", 2, 2, 16, 4, 64)          # 2 KV heads, 2 layers, float32
```

  - Expected output (verified):
    ```
    8B MHA     524,288 B/token = 512 KiB | 8192 tokens = 4,294,967,296 B = 4 GiB
    8B GQA     131,072 B/token = 128 KiB | 8192 tokens = 1,073,741,824 B = 1 GiB
    Tiny          512 B/token | 64 tokens = 32,768 B = 32 KiB
    ```
  - Point at: `return 2 * heads * layers * head_dim * bytes_per` — exactly K and V, every layer, every KV head, every head_dim number (for 8B: 2 × 8 × 32 × 128 × 2 = 131,072 bytes = 128 KiB per token); and the three call lines — only `heads` changes between MHA and GQA (32 → 8, a 4× cut), while Tiny swaps `head_dim` 16, 2 layers, 2 KV heads and `float32` (4 bytes) for 512 B/token and 32 KiB at 64 tokens. Passing `heads = 32` gives the full-MHA counterfactual 4 GiB.

- **Numbers:** every value verified with `python3` + NumPy 2.5.4 and against `BRIEF.md` / `data.ts`.
  - Presets (bytes per token = `2 × layers × kvHeads × D × bytesPer`):

    | Preset | KV heads | Layers | head_dim | bytes/number | Per token | One 1,024-token shelf | At full context | Boxes at full context |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | MHA (8B, 32 KV) | 32 | 32 | 128 | 2 (bf16) | 524,288 B = 512 KiB | 4 pallets · 4,096 boxes · 512 MiB | 8,192 tok: 4,294,967,296 B = 4 GiB | 32,768 |
    | GQA (8B, 8 KV) | 8 | 32 | 128 | 2 (bf16) | 131,072 B = 128 KiB | 1 pallet · 1,024 boxes · 128 MiB | 8,192 tok: 1,073,741,824 B = 1 GiB | 8,192 |
    | Tiny (2 KV) | 2 | 2 | 16 | 4 (float32) | 512 B | — (64-token window: 32,768 B = 32 KiB = ¼ of one 128 KiB box) | 64 tok: 32,768 B = 32 KiB | ¼ box |

  - 8B GQA / MHA totals at reachable contexts (step 1,024): ctx 0 → 0 / 0; 1,024 → 128 MiB / 512 MiB; 2,048 → 256 MiB / 1 GiB; 3,072 → 384 MiB / 1.5 GiB; 4,096 → 512 MiB / 2 GiB; 5,120 → 640 MiB / 2.5 GiB; 6,144 → 768 MiB / 3 GiB; 7,168 → 896 MiB / 3.5 GiB; 8,192 → 1 GiB / 4 GiB. (GQA bytes = ctx × 131,072; MHA bytes = ctx × 524,288; 1 MiB = 1,048,576 B; 1 GiB = 1,073,741,824 B.)
  - Tiny at ctx 0–64: bytes = ctx × 512; at 16 → 8 KiB; 32 → 16 KiB; 48 → 24 KiB; 64 → 32 KiB (fill fraction of the 128 KiB box = ctx / 256, i.e. ¼ at 64).
  - Pass counters (`recompute = n(n+1)/2`, `cache = n`, `saved = recompute − n`):

    | Tokens n | Passes if recomputed | Passes with cache | Saved |
    | --- | --- | --- | --- |
    | 0 | 0 | 0 | 0 |
    | 64 (Tiny full) | 2,080 | 64 | 2,016 |
    | 1,024 | 524,800 | 1,024 | 523,776 |
    | 2,048 | 2,098,176 | 2,048 | 2,096,128 |
    | 4,096 | 8,390,656 | 4,096 | 8,386,560 |
    | 8,192 | 33,558,528 | 8,192 | 33,550,336 |

  - 8B MHA/GQA equal-pass fact: pass counters depend only on tokens, so GQA and MHA show identical counters; only memory (per-token bytes, boxes, GiB) changes.
  - 70B (poster cross-reference only; `LLAMA3_70B.kvBytesPerToken`): 2 × 80 × 8 × 128 × 2 = 327,680 B = 320 KiB/token; at 8,192 = 2,684,354,560 B = 2.5 GiB.
  - Check values: GQA at 8,192 = 1,073,741,824 B = 1 GiB; MHA at 8,192 = 4 GiB; 16 GiB is not any single-rack value (4 × MHA).
  - Snippet output numbers: MHA 524,288 B/token = 512 KiB, 4,294,967,296 B = 4 GiB; GQA 131,072 B/token = 128 KiB, 1,073,741,824 B = 1 GiB; Tiny 512 B/token, 64 tokens = 32,768 B = 32 KiB (verified output above).

- **Hand-drawn details:**
  1. Every box on the rack is stencilled `128 KiB` with a rough crate X-brace, and each shelf carries a small pencilled `1,024 tokens` tick on the left upright — so a full 8,192-token rack visibly equals eight shelves of 1,024 boxes.
  2. The **manifest clipboard** has a drawn brass clip and a torn bottom edge with the three counter lines underlined in pencil; the `saved` line gets a red-pencil arrow into the margin labelled `≈ 4,096× fewer passes` at full context (33,558,528 ÷ 8,192 = 4,096.5).
  3. On the **Tiny preset**, the single 128 KiB box has its left quarter filled yellow-and-hatched with a bracket labelled `32 KiB` and a tiny `64 × 512 B` margin note — Tiny's whole cache is visibly a quarter of one 8B box.
  4. The **shipping tag** has a drawn twine loop around the rack's leg and a punched eyelet; the selected stamp tile gets an inked rectangle and the reveal gets a mint tick, while the tag stays tied to the GQA rack regardless of which preset is displayed.

- **Avoid:**
  - Do not reuse GPT-2 6.1's serving hatch, two lanes of ghost slips, odometers, K/V cards in a tray, or step-by-step token-passes story; here the counter is per context length and the drawing is a pallet rack of uniform boxes. No cards, no tickets, no straw/warehouse-keeper characters.
  - Do not say the cache changes the output: cached and uncached logits are identical; only stores and recomputation change.
  - Do not call the cache "memory of meaning" or hidden state; it is the per-layer `k` and `v` arrays already computed by `wk` and `wv` (shaped `(B, KV, T, D)` after repeat/reshape conventions).
  - Do not mix dtypes: Tiny is float32 (512 B/token, 32 KiB at 64), 8B MHA/GQA are fp16/bf16 (2 bytes per number). Always say which.
  - Do not let the Tiny context slider run to 8,192; its real window is 64 tokens.
  - Do not use seconds or "faster" claims; counters count token-passes.
  - Do not wrap the rack or manifest in bordered UI panels; they are drawings on the page, and the tag is a tag.

- **Implementation hints:**
  - Files: `Ch6_1KvCache.tsx`, shared helpers/constants in `parts.tsx`, styles `.ll6-` in `lesson.css` (root `.ll6-ch1`, `container-type: inline-size`).
  - Imports: `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `Sketch`, `Swoosh` from `../../../components/Doodle`; `KV`, `TINY`, `LLAMA3_8B`, `fmt` from `../../data`; `usePrefersReducedMotion` from `../../../home/useReducedMotion` if count-up is implemented in JS (or keep all motion in CSS behind `prefers-reduced-motion: no-preference`).
  - Pure helpers in `parts.tsx`: `KV_PRESETS` (mha/gqa/tiny config + labels), `kvForPreset(preset, ctx)` returning `{ perToken, totalBytes, shelves, boxes, perShelfMiB, recompute, cached, saved }`; `passesNoCache(n) = n*(n+1)/2`; `fmtBytesBinary(bytes)` (`B`/`KiB`/`MiB`/`GiB` with exact integers for the big bytes line); unit-check the totals table above (8,192 GQA = 1,073,741,824; MHA = 4,294,967,296; Tiny 64 = 32,768).
  - Rendering: one SVG rack per state (or eight shelf components rendered from `shelves`), with pallet boxes drawn from seeded `roughRect`/`roughLine` calls using stable seeds like `` `ll6-rack-${preset}-${bay}-${i}` ``; manifest as HTML with the clip SVG above it; context slider below the grid; tag as an HTML block with a twine SVG curving to the rack.
  - Container breakpoints: ≥ 560px two-column grid (`grid-template-columns: minmax(0, 1fr) 228px; gap: 24px`, leaving the 356px rack); `@container (max-width: 560px)` → 480 rules (286px | 174px with 20px gap); `@container (max-width: 380px)` → stacked 350 rules; `@container (max-width: 300px)` → 280 rules. No sideways overflow at 280px.
  - Accessibility: presets as `<button aria-pressed>` inside a `role="group" aria-label="KV cache preset"`; stamp tiles in `role="group" aria-label="Shipping weight answers"`; hidden numeric summaries of shelf counts are not needed if shelf labels are real HTML text; `aria-valuetext` on the context slider (`"8,192 tokens"`); one `role="status"` live region.

---

## 6.2 — 8B dials · "Turn Tiny into Llama 3 8B."

- **Intro (one line, shown under the title):** Grow the layers, widen the model, add KV sharing, and the parameter count climbs to 8.03 billion.

- **Why this, now:** Everything built in the lab is the real Llama 3 architecture at pocket scale: Tiny Llama's 125,248 numbers use the same shapes and quirks as the 8B model. Sliding seven measurements turns Tiny into 8,030,261,248 parameters and shows which knobs cost memory — and which one barely moves the total.

- **Main visual:** **Architect's drafting table: the scale study sheet** — an open-paper scene ~700px tall at 608px. Unlike 6.1's rack or GPT-2's radio bench, the instruments are a taped drafting sheet with ruled scales, a printed title block, a slide rule and brass calipers.
  - *Preset brass tags (above the sheet, row of three buttons ≥ 44px tall):* `Tiny Llama · 125,248`, `Llama 3 8B · 8.03B`, `Llama 3 70B · 70.55B`; active tag gets a yellow highlighter swipe + ink underline; touching any slider switches to manual and clears the active tag (unless the config exactly equals a preset, in which case that tag is highlighted).
  - *Drafting sheet (the chapter's single container panel, 608px wide, ~588px tall):* `paper-2` sheet with two masking-tape strips (top-left, bottom-right), slightly irregular ruled edge, no inner bordered cards.
    - Title top-left: `Scale study · Llama 3` (hand, 24px); pencil-ink body formula line `D = width ÷ Q heads · KV width = KV heads × D`.
    - **Six ruled scales (left 356px, two columns of three, each ~166px wide):** `layers` (2–80, step 1), `width (d_model)` (64–8,192, step 64), `Q heads` (1–64, step 1), `KV heads` (1–32, step 1), `hidden (FFN)` (176–28,672, step 16), `vocab` (256–256,512, step 256). Each scale = hand label + live value in body numerals (`layers` `32`, `width (d_model)` `4,096`, …), a native range input styled as a ruled scale with a brass vernier thumb (44px touch height; shared `Slider` is fine inside a `.ll6-scale` wrapper), and min/max pencil ticks (`2` / `80`, `64` / `8,192`, `1` / `64`, `1` / `32`, `176` / `28,672`, `256` / `256,512`).
    - **Title block (right 216px, aligned to the scales):** ruled directly on the sheet with horizontal rule lines and a heavy top rule (no extra border or card): heading `Llama 3 · scale study`; ledger rows (label left, value right, comma-grouped via `fmt`):
      - `emb` → `525,336,576`
      - `lm_head` → `525,336,576`
      - `layers` → `32 × 218,112,000` with the product `6,979,584,000` on a second line
      - `g_f` → `4,096`
      - `total` → `8,030,261,248` (bold, hand numerals 20px)
      - `BF16 weights` → `16.06 GB (14.96 GiB)`
      - `KV cache` → `1 GiB at 8,192 tokens` with sub-line `128 KiB / token · head_dim 128 · KV group 4`
      - For the Tiny Llama architecture (at any context) the weights row reads `float32` → `489.25 KiB` and the KV row reads `{ctx × 512 B} at {ctx} tokens` / `512 B / token · head_dim 16 · KV group 2` (at 64 tokens: `32 KiB at 64 tokens`). For other valid configs the weights row is `BF16` with `GB = total×2/1e9` (2 dp) and `GiB = total×2/2^30` (2 dp), shown as `X.XX GB (Y.YY GiB)` when ≥ 1 GB, else `X.XX MB`; the KV row uses `fmtKv(totalBytes) + " at " + fmt(ctx) + " tokens"` plus per-token bytes.
    - **8B exact stamp:** when the live config equals 8B exactly, a marker-red double-rule stamp rotated −6° lands over the title block's lower-right corner reading `8B exact` with `8,030,261,248` small beneath. Moving any slider off 8B lifts it instantly (fade 120ms only in no-preference).
    - **Context scale (bottom inside sheet, full width):** seventh ruled scale `context` (64–8,192, step 64) with live value `8,192`, end marks `64` and `8,192`, mid ticks `2,048`, `4,096`; under it the pencil note `KV cache counted at this context.`
    - **Drawn props:** a pencil **slide rule** (two ruled strips with a sliding cursor window and tiny log ticks) lies along the sheet's bottom-left edge; a pair of **brass calipers** clamps the sheet's top-right corner. Both are seeded rough.js drawings, non-interactive; hidden below 350px except a 20px strip of the slide rule along the bottom edge.
  - *Live pencil nudge (under the sheet, one line, ≤ 10 words; exact strings in Interaction).*
  - *Check — two change-order slips (under the nudge, on open paper, no panel):* manila/torn slips A and B, each a real `<button>` (~280×112px at 608px, 24px gutter; stacked at ≤ 380px).
  - **480px:** sheet fills 480px; scales grid left 286px (two columns of ~132px) + title block 166px; ledger type 12.5px with `layers` product wrapped under its label; slide rule shortened, calipers kept small at the corner; slips 2 columns of 228px or stacked if tight; preset tags stay in one row with full names (`Tiny Llama · 125,248`, `Llama 3 8B · 8.03B`, `Llama 3 70B · 70.55B`).
  - **350px:** single column: preset tags in one row with full names (two-line labels if needed), sheet title + formula, then the six ruled scales (layers through vocab) full width (each ~50px tall with label + value on one row, range below, end marks 11px), then the title block as ruled ledger rows (two-line rows where needed: `layers` label, `32 × 218,112,000`, `6,979,584,000`), then the seventh context scale last; stamp sits inline over the total row instead of overlapping text; slide rule drawn as a 20px strip along the bottom edge; calipers omitted; check slips stack full width.
  - **280px:** same single column; title block rows wrap into two lines (`label` then `value`); preset tags shorten to `Tiny · 125k`, `8B · 8.03B`, `70B · 70.55B` (aria-labels keep exact counts and names); stamp inline rotated −3°; scale end marks 10.5–11px; nudge wraps to two lines; no horizontal scroll.
  - **Animates (no-preference only):** preset tag → values update instantly (thumb snaps; optional 180ms count on title-block integers), stamp lands 140ms scale 1.1 → 1 with a 2px sheet dip, highlighter swipe on the active tag 160ms; slider drag/keys follow instantly; no ambient motion.
  - **Static reduced-motion pose:** **Llama 3 8B** preset active, all seven scales at 8B values, stamp `8B exact` visible on the title block, ledger reading `emb 525,336,576`, `lm_head 525,336,576`, `layers 32 × 218,112,000 = 6,979,584,000`, `g_f 4,096`, `total 8,030,261,248`, `BF16 weights 16.06 GB (14.96 GiB)`, `KV cache 1 GiB at 8,192 tokens`, sub-line `128 KiB / token · head_dim 128 · KV group 4`; nudge `8B exact: 1,050,673,152 + 6,979,584,000 + 4,096.`; check slips unanswered. Under reduced motion everything changes instantly with no land, count-up or fade.

- **Interaction:**
  - **State:** `cfg = { vocab: 128256, ctx: 8192, C: 4096, layers: 32, heads: 32, kvHeads: 8, hidden: 14336 }`, `preset: "8b" | "tiny" | "70b" | null` (default `"8b"`), check choice (separate).
  - **Presets (buttons; set all seven fields; then set `preset` id):**

    | Tag | vocab | ctx | C (width) | layers | Q heads | KV heads | hidden | head_dim | group | parameters | weights | KV at ctx |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | Tiny Llama | 256 | 64 | 64 | 2 | 4 | 2 | 176 | 16 | 2 | 125,248 | float32 500,992 B = 489.25 KiB | 512 B/tok; 32 KiB at 64 |
    | Llama 3 8B | 128,256 | 8,192 | 4,096 | 32 | 32 | 8 | 14,336 | 128 | 4 | 8,030,261,248 | BF16 16,060,522,496 B = 16.06 GB (14.96 GiB) | 128 KiB/tok; 1 GiB at 8,192 |
    | Llama 3 70B | 128,256 | 8,192 | 8,192 | 80 | 64 | 8 | 28,672 | 128 | 8 | 70,553,706,496 | BF16 141.11 GB (131.42 GiB) | 320 KiB/tok; 2.5 GiB at 8,192 |

  - **Derived live values:** `wholeHeads = C % heads === 0`; `wholeGroups = heads % kvHeads === 0`; `valid = wholeHeads && wholeGroups`; when valid: `D = C / heads`, `attn = 2·C·C + 2·C·(kvHeads·D)`, `ffn = 3·C·hidden`, `layer = attn + ffn + 2·C`, `emb = vocab·C`, `lmHead = vocab·C`, `layersTotal = layers·layer`, `total = 2·emb + layersTotal + C`; `tinyArch = vocab === 256 && C === 64 && layers === 2 && heads === 4 && kvHeads === 2 && hidden === 176` (context never changes precision); `weightBytes = total × (tinyArch ? 4 : 2)`; `kvPerToken = 2 × layers × kvHeads × D × (tinyArch ? 4 : 2)`; `kvTotal = kvPerToken × ctx`. `exactTiny = tinyArch && ctx === 64`; `exact8b` = `{vocab:128256, C:4096, layers:32, heads:32, kvHeads:8, hidden:14336, ctx:8192}`; `exact70b` matches the 70B row. When invalid (or not whole), the title block shows `—` for numbers, the stamp hides, and the warning nudge speaks.
  - **Controls:** seven native range inputs (shared `Slider` inside `.ll6-scale`): arrow keys step, Home/End jump to min/max; each change recomputes everything and sets `preset` to the matching preset id if the config equals one, else `null`. No drag-only controls. Preset tags are `<button aria-pressed>`.
  - **Slider ranges/steps (all preset values sit on these grids):** layers 2–80 step 1; width 64–8,192 step 64; Q heads 1–64 step 1; KV heads 1–32 step 1; hidden 176–28,672 step 16; vocab 256–256,512 step 256; context 64–8,192 step 64.
  - **Exact nudges (pencil line under the sheet, one at a time, priority top→bottom; all ≤ 10 words):**
    1. `!wholeHeads`: `Width ÷ Q heads isn't whole; adjust width or heads.` (e.g. 4,096 ÷ 3)
    2. `wholeHeads && !wholeGroups`: `KV heads must divide Q heads evenly.`
    3. `tinyArch`: `Tiny Llama: 125,248 numbers, 489.25 KiB in float32.`
    4. `exact8b`: `8B exact: 1,050,673,152 + 6,979,584,000 + 4,096.`
    5. `cfg equals 8B with vocab 256,512`: `Double vocab: +1,050,673,152, new total 9,080,934,400.`
    6. `cfg equals 8B with C 8,192 and heads 64`: `Double width: +10,177,744,896, new total 18,208,006,144.`
    7. otherwise none.
  - **Check interaction:** slips A and B are buttons (`aria-pressed`); selecting B reveals the answer, selecting A shows the nudge; both stay live so retries are free.
  - **Live region:** one `role="status" aria-live="polite" aria-atomic="true"` per chapter. On preset switch announce `{name}: {params} parameters.`; on check selection announce that check's feedback text. Slider changes are announced natively by the range inputs (`aria-valuetext` e.g. `width 4,096`); the nudge line is visible text, not a second live region. Invalid warnings are also announced through the same status region when validity changes.
  - **Keyboard:** Tab order = preset tags (3) → seven scales in DOM order (layers, width, Q heads, KV heads, hidden, vocab, context) → check slips A, B. Focus ring = shell's 2.5px dashed pen-blue outline; focus stays on the slider while stepping.
  - **Tap:** preset tags, slips and buttons ≥ 44px tall; range tracks 44px tall; no hover-only info.

- **Copy:**
  - Heading: `Turn Tiny into Llama 3 8B.`
  - Intro: `Grow the layers, widen the model, add KV sharing, and the parameter count climbs to 8.03 billion.`
  - Paragraph above the sheet: `Tiny Llama is the same machine at pocket scale. Slide the seven measurements and watch the parameter count, the BF16 weight file and the KV cache redraw themselves.`
  - Paragraph under the sheet (above the check): `No biases, no mean in RMSNorm, and emb and lm_head stay separate: both end tables are counted.`
  - Labels: preset tags `Tiny Llama · 125,248`, `Llama 3 8B · 8.03B`, `Llama 3 70B · 70.55B`; sheet `Scale study · Llama 3`; formula `D = width ÷ Q heads · KV width = KV heads × D`; scales `layers`, `width (d_model)`, `Q heads`, `KV heads`, `hidden (FFN)`, `vocab`, `context`; title-block rows `emb`, `lm_head`, `layers`, `g_f`, `total`, `BF16 weights`, `float32`, `KV cache`, `head_dim 128 · KV group 4`, `KV cache counted at this context.`; stamp `8B exact` / `8,030,261,248`; slip A lines `A · Double vocab`, `128,256 → 256,512 rows`, `emb and lm_head each add 128,256 × 4,096`; slip B lines `B · Double d_model`, `4,096 → 8,192 wide`, `head_dim fixed at 128 → 64 Q heads`, `8 KV heads · hidden 14,336 · 32 layers`; pencil note pointing at slip B `head_dim stays 128 → 64 Q heads`.
  - Nudges: the exact strings under Interaction.
  - Caption/bridge: `The dials land on 8,030,261,248. Unfold the last sheet and take it with you.`
  - *(Prose count: 6 + 17 + 28 + 17 + 14 = 82 words, excluding code, labels, formulas, slip text and feedback strings.)*

- **Check yourself:** Format: **two change-order slips** — torn paper amendment slips laid side by side under the drafting sheet (no card, no panel), each slip a real `<button>` (≥ 44px tall; whole slip is the hit area).
  - Prompt (handwritten, 8 words): `Fixed 8B shape: which change adds more parameters?`
  - Pencil arrow note (hand, 6 words, pointing at slip B): `head_dim stays 128 → 64 Q heads`
  - Slips (exact text):
    - **Slip A:** `A · Double vocab` / `128,256 → 256,512 rows` / `emb and lm_head each add 128,256 × 4,096`
    - **Slip B:** `B · Double d_model` / `4,096 → 8,192 wide` / `head_dim fixed at 128 → 64 Q heads` / `8 KV heads · hidden 14,336 · 32 layers`
  - Correct answer: **Slip B — d_model** (doubling width).
  - On Slip B: mint drawn tick stamped on slip B + body-font reveal beneath the slips:
    `d_model. Doubling width with head_dim fixed at 128 (64 Q heads), 8 KV heads, hidden 14,336 and 32 layers adds 10,177,744,896 → 18,208,006,144. Doubling vocab adds 1,050,673,152 → 9,080,934,400.`
  - On Slip A (miss): pencil nudge (hand, 8 words): `Vocab stretches two tables; width stretches every layer.`
  - Retries: both slips stay live; selecting the other replaces the feedback; no wrong state is stored, no red X, no "Wrong". Keyboard: two buttons in tab order, Enter/Space; feedback goes to the single `aria-live` status region and is shown visibly.

- **Python snippet:** `scale.py` — tested with `python3` (no third-party libraries needed beyond the stdlib for this one; output re-verified with the repo's Python 3; 18 lines).

```python
# scale.py — Llama 3 parameter counter: no biases, untied head
def count_params(vocab, C, L, H, KV, F):
    D = C // H
    layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C   # attn + SwiGLU + g1,g2
    return 2 * vocab * C + L * layer + C                       # emb + lm_head + blocks + g_f

CFG = {"Tiny": (256, 64, 2, 4, 2, 176), "8B": (128256, 4096, 32, 32, 8, 14336),
       "70B": (128256, 8192, 80, 64, 8, 28672)}                # vocab, C, L, H, KV, F
for name, cfg in CFG.items():
    p = count_params(*cfg)
    print(f"{name:4s} {p:>13,}  " + (f"BF16 {p * 2 / 1e6:.2f} MB" if p < 1e9 else f"BF16 {p * 2 / 1e9:.2f} GB"))
v, C, L, H, KV, F = CFG["8B"]; D = C // H
layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C
p8 = count_params(v, C, L, H, KV, F)
print(f"8B emb {v*C:,} | layer {layer:,} | x{L} {L*layer:,} | norm {C:,}")
print(f"8B total {p8:,} | BF16 {p8*2/1e9:.2f} GB")
print(f"2x vocab {count_params(2*v, C, L, H, KV, F):,} (+{count_params(2*v, C, L, H, KV, F)-p8:,})")
print(f"2x width {count_params(v, 2*C, L, 2*H, KV, F):,} (+{count_params(v, 2*C, L, 2*H, KV, F)-p8:,})")
```

  - Expected output (verified):
    ```
    Tiny       125,248  BF16 0.25 MB
    8B   8,030,261,248  BF16 16.06 GB
    70B  70,553,706,496  BF16 141.11 GB
    8B emb 525,336,576 | layer 218,112,000 | x32 6,979,584,000 | norm 4,096
    8B total 8,030,261,248 | BF16 16.06 GB
    2x vocab 9,080,934,400 (+1,050,673,152)
    2x width 18,208,006,144 (+10,177,744,896)
    ```
  - Point at: `layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C` — `wq` and `wo` are both `C×C` (query heads split `C` into `H` slices of `D`, so `wq` is always `C×C`), `wk` and `wv` are each `C × (KV·D)` (8 KV heads × 128 = 1,024 columns for 8B, giving 4,194,304 each), SwiGLU is `3 × C × F`, and the two RMSNorm gains are `2C`; no biases and no beta. And `return 2 * vocab * C + L * layer + C` — `emb` and `lm_head` are two separate `vocab × C` tables, plus the final norm `g_f`. In the `2x width` call, `2*C` and `2*H` keep `D = (2C)/(2H) = 128` fixed (64 Q heads), while `KV = 8`, `F = 14,336` and `L = 32` stay 8B's. Tiny prints `BF16 0.25 MB` because the snippet always multiplies by 2 bytes; the UI shows Tiny's canon float32 489.25 KiB on the tiny preset.

- **Numbers:** every value verified with `python3` and against `BRIEF.md` / `data.ts`.
  - Presets and breakdowns:

    | Config | vocab | ctx | C | layers | Q heads | KV heads | D | group | hidden | emb (= lm_head) | per layer (attn + ffn + norms) | layers total | g_f | total |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | Tiny Llama | 256 | 64 | 64 | 2 | 4 | 2 | 16 | 2 | 176 | 16,384 | 46,208 (12,288 + 33,792 + 128) | 92,416 | 64 | 125,248 |
    | Llama 3 8B | 128,256 | 8,192 | 4,096 | 32 | 32 | 8 | 128 | 4 | 14,336 | 525,336,576 | 218,112,000 (41,943,040 + 176,160,768 + 8,192) | 6,979,584,000 | 4,096 | 8,030,261,248 |
    | Llama 3 70B | 128,256 | 8,192 | 8,192 | 80 | 64 | 8 | 128 | 8 | 28,672 | 1,050,673,152 | 855,654,400 (150,994,944 + 704,643,072 + 16,384) | 68,452,352,000 | 8,192 | 70,553,706,496 |

  - 8B sub-matrices: `wq` 4,096×4,096 = 16,777,216; `wk` 4,096×1,024 = 4,194,304; `wv` 4,096×1,024 = 4,194,304; `wo` 4,096×4,096 = 16,777,216 (sum 41,943,040). `w_gate`, `w_up`, `w_down` each 4,096×14,336 = 58,720,256 (3 × = 176,160,768). Norms `g1`, `g2` each 4,096 (8,192). Sum: 525,336,576 + 525,336,576 + 32×218,112,000 + 4,096 = 8,030,261,248. Tied counterfactual (drop `lm_head`): 7,504,924,672 = 7.50B, saving 525,336,576. BF16 bytes 16,060,522,496 = 16.06 GB decimal = 14.96 GiB.
  - Tiny sub-matrices: `wq` 64×64 = 4,096; `wk`, `wv` 64×32 = 2,048 each; `wo` 64×64 = 4,096 (12,288); SwiGLU each 64×176 = 11,264 (33,792); norms 128; layer 46,208; 2 layers 92,416; emb + lm_head 16,384 each; g_f 64; total 125,248. Float32 weights 125,248 × 4 = 500,992 B = 489.25 KiB. Tiny KV: 512 B/token, 32,768 B = 32 KiB at 64.
  - 70B: attn 150,994,944 (`wq`, `wo` 8,192×8,192 = 67,108,864 each; `wk`, `wv` 8,192×1,024 = 8,388,608 each); ffn 704,643,072 (3 × 8,192×28,672 = 3 × 234,881,024); norms 16,384; layer 855,654,400; 80 layers = 68,452,352,000; emb = lm_head = 1,050,673,152; g_f 8,192; total 70,553,706,496. BF16 141,107,412,992 B = 141.11 GB (131.42 GiB). KV 327,680 B = 320 KiB/token; 2.5 GiB at 8,192.
  - Doubling experiments at fixed 8B shape (from `scale.py` run and confirmed by Python):
    - **Double vocab** (128,256 → 256,512; all else 8B): +2 × 525,336,576 = **+1,050,673,152**; new total **9,080,934,400**.
    - **Double d_model** (4,096 → 8,192) with **head_dim fixed at 128** → 64 Q heads, 8 KV heads, hidden fixed 14,336, 32 layers, vocab 128,256, ctx 8,192: `wq` and `wo` each grow 4× to 8,192×8,192 = 67,108,864, while `wk` and `wv` each grow 2× to 8,192×1,024 = 8,388,608, so `attn` rises from 41,943,040 to 67,108,864 + 8,388,608 + 8,388,608 + 67,108,864 = 150,994,944 per layer. SwiGLU doubles (3 × 8,192×14,336 = 352,321,536), norms double to 16,384, layer = 150,994,944 + 352,321,536 + 16,384 = 503,332,864; 32 layers = 16,106,651,648; emb + lm_head = 2,101,346,304; g_f 8,192; **+10,177,744,896**; new total **18,208,006,144**.
    - If Q heads were left at 32 (head_dim 256): 18,744,877,056, increase 10,714,615,808 — the screen states head_dim is fixed so this case never appears as the answer.
    - If hidden also doubled (to 28,672): 29,482,295,296, increase 21,452,034,048.
  - Float32 bytes for 8B if ever shown: not needed; the sheet uses BF16 only (16.06 GB). `fmt` is used for integer counts and bytes; GB/GiB use `.toFixed(2)`; `fmt(16.06)` must not be used.
  - KV formatting helper rule: bytes ≥ 2^30 → `(bytes/2^30)` up to 2 decimals trimming trailing zeros (`1 GiB`, `1.25 GiB`, `2.5 GiB`); ≥ 2^20 → whole MiB (`512 MiB`); ≥ 2^10 → whole KiB (`32 KiB`); else whole B (`512 B`).
  - Check values: Slip A +1,050,673,152 → 9,080,934,400; Slip B +10,177,744,896 → 18,208,006,144.
  - Snippet output: Tiny 125,248 (BF16 0.25 MB), 8B 8,030,261,248 (BF16 16.06 GB), 70B 70,553,706,496 (BF16 141.11 GB), 8B emb / layer / layers / norm lines, 2x vocab, 2x width (verified output above).

- **Hand-drawn details:**
  1. The **8B exact stamp** is a marker-red double-rule rubber stamp (`8B exact` + `8,030,261,248`) rotated −6° over the title block corner; it only exists when the live config is exactly 8B, so it works as a visual receipt for the learner's dial setting.
  2. Each ruled scale has a tiny **brass vernier thumb** drawn as a caliper jaw over the track and pencil end ticks; the active preset tag gets a highlighter swipe and the manual tag is cleared with a small pencil slash — no radio buttons.
  3. The **slide rule** along the bottom edge and the **brass calipers** over the top-right corner are drawn as measuring instruments on the drafting table (seeded rough paths); they carry tiny ticks `64`, `176`, `4,096`, `14,336` as an in-world echo of the scale endpoints.
  4. On the title block, the `layers` row is bracketed with a hand-drawn multiplication sign `× 32` and the total row gets a pencilled double underline; when the config is invalid, the numbers are replaced by pencil dashes `—`.

- **Avoid:**
  - Do not reuse GPT-2 6.2's radio bench, rotary pointer dials, knife-switch vocabulary lever, taped target card, curling receipt tape, `MATCH` stamp or "five dials to small" copy; no receipts, no dials.
  - Do not reuse 1.3's workbench parts tray, balance scale or numbered blueprint, or 6.1's pallet rack; this is a flat drafting sheet with horizontal ruled scales.
  - Do not say Q heads leave the parameter count unchanged: `wq` and `wo` stay `C×C` when heads split the width, but `wk` and `wv` have width `KV·D` with `D = C / H`, so Q heads change the count through `D`; validate whole `D` and whole groups.
  - Do not hardcode preset totals separately from `count_params`; every readout, the stamp condition and the check totals must come from the same function. (The snippet duplicates the `layer` expression for the breakdown line — keep UI using one helper `countParams(cfg)` that returns the breakdown.)
  - Do not state or imply the doubling answer without its assumptions: on screen Slip B must say `head_dim fixed at 128 → 64 Q heads`, `8 KV heads`, `hidden 14,336`, `32 layers`.
  - Do not show BF16 GB without the GiB parenthetical on the 8B readout, and never render GB values with `fmt`.
  - Do not invent a warmup step count or any training fact here.
  - Do not put a bordered panel inside the drafting sheet; the title block is ruled lines on the sheet itself.

- **Implementation hints:**
  - Files: `Ch6_2Scale.tsx`, shared helpers/constants in `parts.tsx`, styles `.ll6-` in `lesson.css` (root `.ll6-ch2`, `container-type: inline-size`).
  - Imports: `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `Sketch`, `Swoosh` from `../../../components/Doodle`; `roughLine`, `roughRect`, `roughArrow` from `../../../lib/rough`; `TINY`, `LLAMA3_8B`, `LLAMA3_70B`, `KV`, `fmt` from `../../data`; `usePrefersReducedMotion` from `../../../home/useReducedMotion` only if the stamp/count-up is JS-driven (prefer CSS-gated transitions).
  - Pure helpers in `parts.tsx`: `SCALES_62` (key, label, min, max, step, endLabels), `PRESETS_62` (id, tag, ariaLabel, config), `countParams(cfg)` → `{ valid, reason, D, group, emb, lmHead, attn, ffn, norms, layer, layersTotal, finalNorm, total, weightBytes, weightLabel, kvPerToken, kvTotal, kvLabel, perTokenLabel, tinyArch, exactTiny, exact8b, exact70b }`; `isExact8b(cfg)`; `isDoubleVocab8b(cfg)`; `isDoubleWidth8b(cfg)`; `fmtGiB`, `fmtKv`. Unit-check: presets reproduce 125,248 / 8,030,261,248 / 70,553,706,496; `valid` false for (4,096, 3, 8) and (4,096, 32, 7); double-vocab and double-width configs return the check totals; BF16 8B = 16.06 GB / 14.96 GiB; Tiny at ctx 32 keeps float32 489.25 KiB and 512 B/token (16 KiB total).
  - Rendering: drafting sheet as one `.ll6-sheet` container (paper-2, tape strips as pseudo-elements, seeded rough border/edge); seven `Slider`s inside `.ll6-scale` wrappers; title block as a `<dl>` styled with rule lines (not a card); slide rule and calipers as absolutely positioned SVGs at the sheet edges (hidden ≤ 380px except slide-rule strip); stamp as an HTML element positioned over the title block (inline over the total at ≤ 380px) with `aria-hidden="true"` (the exact state is already in the nudge text and status region).
  - Container breakpoints: base ≥ 560px; `@container (max-width: 560px)` → 480 two-column 286/166; `@container (max-width: 380px)` → 350 single column; `@container (max-width: 300px)` → 280 wrapping rows. Ensure native range inputs have ≥ 44px height at every width and `aria-valuetext` like `width 4,096`.
  - Accessibility: preset tags `<button aria-pressed>`; check slips `<button aria-pressed>`; title block values are real text; single `role="status"` live region; announce invalid warnings once on validity change.

---

## 6.3 — One page · "Llama 3, on one page."

- **Intro (one line, shown under the title):** Fold it out. Every piece of Tiny Llama and Llama 3 8B in one drawing.

- **Why this, now:** Sampling, caching and the 8B dials are in hand. The last beat folds the whole build into one durable object — a keeper's fold-out field guide drawn as a single harbor-lighthouse elevation, with every number you met printed on the drawing and a brass plaque at each part to explain how it works. No quiz: the checklist is a record of work already done, and the poster is the reference and the reward.

- **Main visual:** **The lighthouse keeper's fold-out field guide** — one tall sheet, a true pull-out poster, visually unrelated to GPT-2's board-game-band sheet. One continuous **harbor-lighthouse elevation** at dawn, read from sky to beacon to tower cutaway to breakwater and harbor to the open logbook at the foot; no horizontal full-width bands, no pencil rings, no ring markers of any kind. All key numbers live permanently on the sheet as real HTML/readable text so a 608px screenshot stands alone.
  - **Sheet at 608px (~608 × 1,690px):** `paper-2` ground with faint paper grain, subtle soft shadow and slightly irregular drawn edges on two sides; **two masking-tape strips** (top-left and bottom-right corners, rotated ±4°); a **brass eyelet with a twine loop** at top centre (it hangs like a keeper's guide); a curled dog-ear at the bottom-right corner. **Tri-fold creases:** two faint vertical dashed lines at 33.3% and 66.6% with small pencil `fold` ticks at the top and bottom edges (no horizontal crease, no cross). No outer frame box; no grid of panels — one continuous scene; the sheet grows with the logbook (never clips checklist or card).
  - **Header in the sky (top-left, y ≈ 28–104):** title `Llama 3, on one page` (hand/Caveat 40px), subtitle `A keeper's field guide to the 8B guesser.` (hand 18px), corner stamp top-right `Building LLM · Course 02 · Lesson 6` (hand 13px inside a rough stamp outline), reading hint under subtitle in body 13px `Tap or hover a plaque for the keeper's note.`
  - **Sky and beacon (y ≈ 110–340):** pale dawn wash and a low sketched sun behind the beam (no band edge); three pencil gull marks. The tower's **lantern room** sits at x ≈ 170–330, y ≈ 140–255: roof and finial, gallery rail, glass panes with a faceted lamp/lens and a rotating bracket (no concentric rings). The **prompt pennant** flies from a short flagpole on the lantern roof: a swallow-tail pennant hand-lettered `the harbor at dawn was` (13px) with a pencil arrow `ids (B, T)`; plaque **A** beside it. Labels around the lantern room: `g_f → rmsnorm`, `lm_head 128,256 × 4,096 = 525,336,576`, `untied: a separate table from emb`, `logits (B, T, 128,256)`, `tied would save 525,336,576 → 7.50B`; plaque **J** at x ≈ 338, y ≈ 200 pointing to the lantern; plaque **F** at x ≈ 150, y ≈ 165 pointing to the turning lens with pencil label `turning lens · RoPE: angle = pos × 500,000^(−2i/128)`.
  - **The beam — sampling (sweeping right from the lens, x ≈ 330–596, y ≈ 130–335):** six rays fan out to the right; each ray's angular width is proportional to its T = 1 chance, so `quiet` is the widest and `loud` a thin sliver. Six labels at the ray ends (body 13px, stacked top→bottom in candidate order): `quiet 42.4%`, `calm 25.7%`, `still 15.6%`, `empty 8.6%`, `bright 5.2%`, `loud 2.6%`. Above the beam (pencil-ink body 12.5px): `logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`. Below the beam (pencil-ink body 12.5px, two lines): `T = 0.7 + top-p 0.90: keep [0, 1, 2] → [0.578, 0.283, 0.139] → " calm" (u = 0.6370)` and `greedy → " quiet"`. Plaque **K** sits inside the beam at x ≈ 470, y ≈ 250 with a leader tick to the ray fan.
  - **Tower shaft cutaway (x ≈ 160–340, y ≈ 255–830):** tapering masonry tower, outer wall on the left, right side cut away to show two full floors (`floor 31` near y ≈ 330–470 and `floor 0` near y ≈ 600–740) with a dashed `⋮` between and a pencil bracket on the right labelled `× 32 layers`. A pen-blue **residual stair** zigzags up the centre from the base vault to the lantern landing, with a small `+` at each floor landing; pencil label along the lower stair `residual stream: x + edit`; plaque **D** at x ≈ 190, y ≈ 560.
    - Each cutaway floor is split into two rooms: **left, attention room** (x ≈ 180–252): `RMSNorm g1`, three pipes/coils `Q`, `K`, `V`, a small causal shutter triangle with its upper-right shaded out and `−∞ ahead`, a softmax fan, a mixer, `wo`, `+ stair`; **right, SwiGLU room** (x ≈ 258–336): `RMSNorm g2`, a sluice with two inlets `w_gate` (drawn with a small SiLU gate wheel) and `w_up`, merging through `×` into `w_down`, `+ stair`.
    - Callouts flank the tower with leader arrows into the floors (HTML text blocks; keep clear of the plaque hit areas):
      - Left callout column (x ≈ 18–152, y ≈ 360–560): `wq 4,096 × 4,096`, `wk 4,096 × 1,024`, `wv 4,096 × 1,024`, `wo 4,096 × 4,096`, `32 Q heads · 8 KV heads · d 128`, `each KV head shared by 4 Q heads`, `scores = QKᵀ / √128`, `attn 41,943,040 per layer`. Plaque **E** at x ≈ 158, y ≈ 390 pointing at the attention room; plaque **G** at x ≈ 236, y ≈ 440 pointing at the causal shutter/softmax.
      - Right callout column (x ≈ 352–594, y ≈ 360–600): `w_gate`, `w_up`: `4,096 → 14,336`, `w_down`: `14,336 → 4,096`, `3 × 58,720,256 = 176,160,768 per layer`, `no biases anywhere`; then the layer ledger beside the `× 32` bracket: `one layer = 41,943,040 + 176,160,768 + 8,192 = 218,112,000`, `× 32 = 6,979,584,000`. Plaque **H** at x ≈ 340, y ≈ 655 pointing at the SwiGLU room; plaque **I** at x ≈ 346, y ≈ 525 pointing at the bracket ledger.
    - Tiny pencil notes on the tower: `g1, g2 2 × 4,096 = 8,192`, `Tiny layer 46,208 (× 2 = 92,416)`.
  - **Breakwater and base vault (y ≈ 830–940):** rough rock plinth spanning the sheet width under the tower. At the tower base (x ≈ 150–352) a cutaway vault holds the **embedding store**: `emb 128,256 × 4,096 = 525,336,576`, with a small hoist lifting one row up into the stair, labelled `emb[id] → x (B, T, 4,096)` and `ids (B, T)`; `Tiny emb 256 × 64 = 16,384`. Plaque **C** at x ≈ 118, y ≈ 855 pointing at the vault.
  - **Quay warehouse (far left, x ≈ 16–146, y ≈ 875–1,000):** small drawn shed with stacked stencilled token crates (no tickets) and a pulley; labels `128,256 pieces`, `128,000 BPE + 256 specials (IDs 128,000–128,255)`, `lab Tiny: 256 raw bytes`, and a small pencil note `15T+ tokens · 3.94 chars/token (English sample)`. Plaque **B** at x ≈ 24, y ≈ 905.
  - **Oil tanks — KV cache (right, x ≈ 404–594, y ≈ 850–985):** two squat cylindrical tanks stencilled `K` and `V` joined by a pipe to the tower, on a low drawn cradle; text block beside/below: `KV cache · one pass per new token`, `GQA: 128 KiB/token · 1 GiB at 8,192 tokens`, `MHA (32 KV): 4 GiB at 8,192`, `70B: 320 KiB/token · 2.5 GiB at 8,192`, `Tiny: 512 B/token · 32 KiB at 64`. Plaque **L** at x ≈ 470, y ≈ 862 pointing at the tanks.
  - **Scale dock and cargo crates (right waterfront, x ≈ 384–594, y ≈ 990–1,125):** a small pier with a crane hook lifting two cargo crates: big crate `8B · Llama 3` with label `8,030,261,248 params · BF16 16.06 GB (14.96 GiB) · 32 layers · 4,096 wide · 8,192 ctx`; tall stack `70B · 70,553,706,496 params · BF16 141.11 GB (131.42 GiB) · 80 layers · 8,192 wide · 64 Q / 8 KV · hidden 28,672`; pencil note under crane `tied 8B: 7,504,924,672 (7.50B) · saves 525,336,576`; `no biases · untied head · θ 500,000 · eps 1e-5`.
  - **Harbor water and Tiny Llama tender (left/centre water, y ≈ 990–1,205):** wavy pen-blue water lines with small reflections under the dock, tanks and boat. A small **tender rowboat** with a bow lantern floats at x ≈ 24–180, y ≈ 1,020–1,085; hull label `Tiny Llama · 125,248 params`; a towed spec tag beside it: `2 layers · 64 wide · 4 Q / 2 KV · d 16`, `hidden 176 · ctx 64 · vocab 256 raw bytes`, `float32 489.25 KiB · KV 512 B/token, 32 KiB at 64`. Plaque **M** at x ≈ 150, y ≈ 1,020 pointing at the tender.
  - **Builder's slate (centre foreground, x ≈ 196–368, y ≈ 1,075–1,165, leaning on the breakwater):** a small dark slate board drawn as a prop (chalk lines, no bordered card) with four lines:
    - `loss = −ln 0.423805 = 0.858 · ppl 2.36`
    - `dlogits = p − one-hot = [−0.576, 0.257, 0.156, 0.086, 0.052, 0.026]`
    - `AdamW: β1 0.9 · β2 0.95 · eps 1e-8 · wd 0.1`
    - `LR: peak 3e-4 · linear warmup → cosine to 0.1×`
    Plaque **N** at x ≈ 374, y ≈ 1,095 pointing at the slate.
  - **Keeper's logbook (foreground, y ≈ 1,205–1,625, ~420px tall and auto-growing to fit wrapped content):** an open logbook drawn on the sheet bottom (two curved pages with a shaded gutter, page edges and ribbon marker — a drawn object, not bordered cards).
    - Left page (x ≈ 28–332): heading `You built it` (hand 22px) and **fourteen pre-ticked items** in two columns of seven (order left column 1–7 then right column 8–14; each with a drawn mint square and ink tick; 12.5px body, line-height 1.45; rows wrap naturally, no clipping) — exact items below.
    - Right page (x ≈ 344–584): the **single active reminder card**, a ruled index card clipped to the page with a drawn brass bulldog clip (tilt −1°). Card heading (hand 17px, wraps to two lines if needed) `Keeper's note · A — Prompt`; reminder text in body 14px/1.5 on faint ruled lines (card min-height ~270px at 608px so swaps never jump and the longest reminder fits). Only this one card is shown; its content swaps with the active plaque. The card has `aria-live="polite"`.
  - **Footer (y ≈ 1,640–1,676):** left `One job · 8,030,261,248 numbers · one NumPy array at a time.`; right `Building LLM · Course 02 · Re-building Llama 3 from scratch`; tiny body-font caps line beneath: `vocab 128,256 · ctx 8,192 · d_model 4,096 · layers 32 · Q 32 · KV 8 · d 128 · hidden 14,336 · θ 500,000 · eps 1e-5 · no biases · untied head`.
  - **Plaques (14 total, A–N; each a real `<button>` seamlessly drawn as a small brass plate with a stencilled letter + short engraved title, bolted corner dots, and a short pencil leader tick to its part; visual plate ~30px tall and variable width, hit area ≥ 44×44px; exact titles/reminders below).** Active plaque: yellow highlighter swipe under the letter, bolder engraved title, plate lifts 2px, its leader tick doubles to 2.5px ink; inactive plaques keep ink letter and 1.25px pencil leader (never colour-only, never hidden). Default active = A.
  - **Below the sheet (outside the poster):** plain underlined text button `Print the field guide` (calls `window.print()`), then the 14-line recap snippet in a `CodeBlock` with its output.
  - **480px (stacked layout — `PosterStack` for all widths < 560px):** sheet fills 480px; tri-fold creases and eyelet hidden; title 34px, subtitle 16px, hint 13px; the elevation becomes four vertically stacked drawn vignettes, each followed by its HTML labels/numbers and a wrapped row of its brass plaque buttons (≥ 44px tall, 3–4 per row): (1) sky & beacon with prompt pennant, lens and beam fan; (2) tower cutaway with two floors, stair and layer ledger; (3) breakwater, quay warehouse, embedding vault, oil tanks, cargo crates and Tiny tender, all labels as HTML rows; (4) builder's slate. Logbook becomes: reminder card full width at top of the logbook section (heading + text, min-height 170px), then `You built it` in two columns (rows wrap, auto-height), then footer wrapping to two lines. No text below 12.5px.
  - **350px:** same stack; title 28px; plaque rows wrap 3 per row with the letter + title (wrapping to two lines if needed, min-height 44px); each vignette's SVG scales to full width (viewBox-based, no tiny embedded text — every number is HTML text beneath its vignette); beam legend becomes a 3×2 grid (`quiet 42.4%`, `calm 25.7%`, … 13px); checklist single column with hanging ticks; reminder card full width (min-height 200px); footer stacks two lines; slide-rule/caliper props omitted.
  - **280px:** same stack; title 26px; subtitle wraps; plaque buttons wrap 2 per row, min-height 44px, full titles (`A · Prompt`, …; title wraps); spec labels wrap to two lines each; beam odds grid 2 columns × 3 rows (12.5px); checklist items wrap with hanging indent; reminder card body 14px, min-height 250px; footer colophon wraps to three lines; no horizontal scrolling anywhere on the poster (only the code slip below may scroll).
  - **Animates (no-preference only):** the first time the sheet is ≥ 35% in view (IntersectionObserver, once), the tower outline and beam ink draw on over 400ms ease-out and the plaque plates settle in (200ms each, 60ms stagger); then everything is still — no loop, no parallax, no float. Hover/focus on a plaque: its leader tick thickens over 160ms, other leader ticks stay pencil, and the reminder card text swaps with a 120ms fade-up. Tapping pins/unpins. Under reduced motion the draw-on is skipped.
  - **Static reduced-motion pose:** the complete sheet with every line, label, number, tick and plaque rendered at final weight; plaque **A** active and unpinned (`aria-pressed="false"`) and the reminder card showing `Keeper's note · A — Prompt` with A's reminder; hover, focus, tap and arrow keys still change the active plaque and card instantly, with no draw-on, fade or stagger.

- **Interaction:**
  - **Main interaction (pull-out field guide plaques):** state `active` (`"A"`–`"N"`, default `"A"`) and `pinnedLetter` (`"A"`–`"N" | null`, default `null`).
    - *Hover* (mouse only: `event.pointerType === "mouse"`): sets `active` to the hovered plaque and swaps the card; on pointer leave, `active` returns to `pinnedLetter` if one exists, else stays on the last active plaque (never blanks).
    - *Click / tap:* if `pinnedLetter === id`, unpins it (`pinnedLetter = null`; `id` stays active); otherwise pins the tapped plaque (`active = id`, `pinnedLetter = id`). Touch has no hover, so a tap always sets the active card.
    - *Keyboard:* all fourteen plaques form one roving-tabindex group (`role="group" aria-label="Field guide plaques"`): Tab enters on the active plaque; Left/Right/Up/Down move focus + `active` in A→N order; Home/End jump to A/N; Enter/Space toggles pin on the active plaque (`pinnedLetter = pinnedLetter === active ? null : active`); Escape clears pin (`pinnedLetter = null`). Each is a `<button>` with `aria-label="Plaque {letter}: {title}"` and `aria-pressed={pinnedLetter === letter}`. Focus ring inherited (2.5px dashed pen-blue).
    - *Reminder card:* `aria-live="polite"`, text `Keeper's note · {letter} — {title}` + reminder; debounce hover-driven updates by 250ms so sweeping across plaques does not chatter. All plaques are ≥ 44×44px hit areas at every width; no hover-only information exists (the card text is always visible for the active plaque, and every key number is also printed on the sheet).
  - **No quiz** in this chapter: no tiles to pick, no blanks, no dare. The `You built it` checklist boxes are drawn ink ticks (decorative, not buttons, `aria-hidden` on the tick glyphs, items as plain list text).
  - **Print control:** `Print the field guide` calls `window.print()`; `@media print` hides app chrome, the print button and the code block, removes the sheet shadow, sets the sheet to full page width with `break-inside: avoid`, and keeps the active card text visible. Test a PDF print to confirm labels do not clip.
  - **Live region:** the reminder card itself is the chapter's single `aria-live="polite"` region (debounced); no other live region.
  - **Titles and reminders (exact strings):**
    - **A · Prompt** (pennant on the lantern roof): `"the harbor at dawn was" arrives as ids (B, T). The model never sees letters: it only guesses the next token, then appends it and repeats.`
    - **B · Tokens** (quay warehouse crates): `128,256 pieces = 128,000 BPE + 256 specials (IDs 128,000–128,255). <|eot_id|> (128009) ends a chat turn; <|end_of_text|> (128001) ends the document. Our lab Tiny Llama reads 256 raw bytes.`
    - **C · Embedding vault** (tower base hoist): `emb is 128,256 × 4,096 = 525,336,576 numbers. A token id picks one row, so ids (B, T) become x (B, T, 4,096). Tiny's emb is 256 × 64 = 16,384.`
    - **D · Residual stair + RMSNorm** (spiral stair through tower): `Each sublayer reads rmsnorm(x, g) = x / √(mean(x²) + 1e-5) × g — no mean subtracted, no beta — and adds its edit back to the untouched stream.`
    - **E · Grouped attention** (cutaway attention room): `wq (4,096×4,096) and wo (4,096×4,096) sit beside wk and wv (4,096×1,024): 32 Q heads and 8 KV heads of 128 numbers each, every KV head copied 4× at compute time. Attention totals 41,943,040 per layer.`
    - **F · Turning lens (RoPE)** (lantern lens): `Position turns each Q/K pair: angle = pos × 500,000^(−2i/128), applied to (2i, 2i+1) before the dot product. θ = 500,000, the same as Tiny Llama.`
    - **G · Causal shutter + softmax** (shutter on the attention room): `scores = QKᵀ / √128. A causal lid sets every seat ahead to −∞, then softmax turns each row into weights summing to 1. No future token can leak back.`
    - **H · SwiGLU sluice** (sluice room in the tower): `gate = silu(x · w_gate) meets up = x · w_up, then w_down narrows 14,336 → 4,096. Three matrices of 4,096 × 14,336 = 58,720,256 each: 176,160,768 per layer, no biases.`
    - **I · Layer ledger** (bracket beside the tower): `One layer = 41,943,040 (attention) + 176,160,768 (SwiGLU) + 8,192 (g1, g2) = 218,112,000. Times 32 layers = 6,979,584,000. Tiny layers are 46,208 each.`
    - **J · Final norm + untied head** (lantern room): `The stair ends at rmsnorm(x, g_f), then logits = x @ lm_head.T gives (B, T, 128,256). lm_head is a second 525,336,576-number table, not emb. Tying them would save 525,336,576 and total 7,504,924,672 (7.50B).`
    - **K · Sampling beam** (six-ray beam in the sky): `Six candidates from "the harbor at dawn was": logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]. At T = 1: 42.4, 25.7, 15.6, 8.6, 5.2, 2.6%. At T = 0.7 with top-p 0.90: keep quiet, calm, still → [0.578, 0.283, 0.139]; u = 0.6370 picks " calm".`
    - **L · KV cache tanks** (oil tanks on the breakwater): `Serving caches K and V for each new token: 2 × 32 layers × 8 KV heads × 128 × 2 bytes = 128 KiB per token, 1 GiB at 8,192 tokens. Full MHA (32 KV heads) would be 4 GiB. 70B: 320 KiB/token, 2.5 GiB at 8,192. Tiny: 512 B/token, 32 KiB at 64.`
    - **M · Tiny Llama tender** (rowboat in the harbor): `Tiny Llama: 125,248 parameters, 2 layers, 64 wide, 4 Q heads, 2 KV heads, head_dim 16, hidden 176, context 64, vocab 256 raw bytes. Float32 weights: 500,992 bytes = 489.25 KiB; KV 512 B/token, 32 KiB at 64.`
    - **N · Builder's slate** (slate on the breakwater): `Training: loss = −ln 0.423805 = 0.858, perplexity 2.36. Gradient at the logits = p − one-hot = [−0.576, 0.257, 0.156, 0.086, 0.052, 0.026]. AdamW: β1 0.9, β2 0.95, eps 1e-8, weight decay 0.1; peak LR 3e-4, linear warmup then cosine to 0.1× peak.`
  - **`You built it` checklist (exact 14 items, all pre-ticked with drawn ink ticks over mint squares, order left column 1–7 then right column 8–14):**
    1. `Tokens: 128,256 = 128,000 BPE + 256 specials`
    2. `emb lookup: (B, T) ids → (B, T, C) rows`
    3. `RMSNorm: no mean, no beta; eps 1e-5`
    4. `RoPE: Q/K pairs rotated, θ 500,000`
    5. `Q, K, V and wo projections, no biases`
    6. `Causal scores ÷ √head_dim, masked, softmaxed`
    7. `GQA: 32 Q heads share 8 KV heads (Tiny 4 / 2)`
    8. `SwiGLU: silu(x·w_gate) × (x·w_up) · w_down`
    9. `Pre-norm block with residual adds, × 2 / × 32`
    10. `Final RMSNorm + untied lm_head → logits`
    11. `Cross-entropy 0.858, perplexity 2.36`
    12. `Backprop through gate and norm; AdamW + cosine`
    13. `Sampling: temperature, top-k, top-p, seeded u`
    14. `KV cache: 128 KiB/token, 1 GiB at 8,192 (GQA)`

- **Copy:**
  - Heading: `Llama 3, on one page.`
  - Intro: `Fold it out. Every piece of Tiny Llama and Llama 3 8B in one drawing.`
  - Paragraph above the poster: `One job, one machine, one sheet. Tap or hover a brass plaque, or arrow through them; the keeper's note swaps while the drawing stays put.`
  - Poster text: title `Llama 3, on one page`; subtitle `A keeper's field guide to the 8B guesser.`; corner stamp `Building LLM · Course 02 · Lesson 6`; reading hint `Tap or hover a plaque for the keeper's note.`; logbook heading `You built it`; checklist items, plaque titles/reminders, labels and numbers exactly as listed under Main visual and Interaction; footer `One job · 8,030,261,248 numbers · one NumPy array at a time.` / `Building LLM · Course 02 · Re-building Llama 3 from scratch`; spec line `vocab 128,256 · ctx 8,192 · d_model 4,096 · layers 32 · Q 32 · KV 8 · d 128 · hidden 14,336 · θ 500,000 · eps 1e-5 · no biases · untied head`.
  - Bridge line under the sheet, above the code: `That is the whole build. The recap below is the same field guide in fourteen lines.`
  - *(Prose count: 5 + 15 + 25 + 16 = 61 words, excluding poster labels, plaque reminders, checklist items and code.)*

- **Check yourself:** None. This chapter deliberately has no quiz, no dare, no blank and no tile to pick. The `You built it` checklist is a record of work already completed (all fourteen boxes pre-ticked), and the brass plaques with their single active reminder card are a reading aid, not an assessment.

- **Python snippet:** `recap.py` — tested with `python3` + NumPy 2.5.4 (14 lines). It is the field guide in one runnable summary: parameter count, head_dim, KV bytes per token and at full context for Tiny and 8B, the Tiny shape trail, and the canonical seeded pick.

```python
# recap.py — Tiny Llama and Llama 3 8B on one page
import numpy as np
def count_params(v, C, L, H, KV, F):                    # no biases, untied head
    return 2 * v * C + L * (2 * C * C + 2 * C * KV * (C // H) + 3 * C * F + 2 * C) + C
T  = dict(v=256, C=64, L=2, H=4, KV=2, F=176, ctx=64, b=4)          # Tiny: float32 KV
L3 = dict(v=128256, C=4096, L=32, H=32, KV=8, F=14336, ctx=8192, b=2)  # 8B: bf16 KV
for name, m in [("Tiny", T), ("Llama 3 8B", L3)]:
    D = m["C"] // m["H"]; per = 2 * m["L"] * m["KV"] * D * m["b"]   # K and V, every layer
    p = count_params(m["v"], m["C"], m["L"], m["H"], m["KV"], m["F"])
    print(f"{name:10s} {p:>13,} params | D {D:>3} | KV {per:>7,} B/token, {per*m['ctx']:,} B at {m['ctx']}")
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2]); probs = np.exp(logits - 3.0); probs /= probs.sum()
u = np.random.default_rng(0).random()
pick = [" quiet", " calm", " still", " empty", " bright", " loud"][int(np.searchsorted(np.cumsum(probs), u))]
print(f"Tiny trail (1,5): x (1,5,{T['C']}) -> logits (1,5,{T['v']}) | u={u:.4f} -> {pick!r}")
```

  - Expected output (verified):
    ```
    Tiny             125,248 params | D  16 | KV     512 B/token, 32,768 B at 64
    Llama 3 8B 8,030,261,248 params | D 128 | KV 131,072 B/token, 1,073,741,824 B at 8192
    Tiny trail (1,5): x (1,5,64) -> logits (1,5,256) | u=0.6370 -> ' calm'
    ```
  - Point at: `count_params` — the entire architecture in one line (two `vocab × C` tables, `L` layers of `wq/wo` `C×C` + `wk/wv` `C × (KV·D)` + SwiGLU `3·C·F` + two norms `2C`, plus final norm `C`); and the last two lines — the canonical six odds at T = 1 drawn with `default_rng(0)`'s first uniform `u = 0.636962 → 0.6370`, landing in the `calm` segment (quiet cumulative 0.4238, calm 0.6809) and printing `' calm'`, exactly as in 6.0. The shape trail `x (1,5,64) → logits (1,5,256)` is the Tiny config's promised output for a batch of 5 tokens (B = 1, T = 5); it is a config summary, not a forward pass.

- **Numbers:** every value on the poster and in the snippet is taken from `BRIEF.md`, `src/llama3/data.ts`, the tested snippets above, or plain arithmetic from those values; re-verified with `python3` + NumPy 2.5.4.
  - Architecture / canon table:

    | Knob | Tiny Llama | Llama 3 8B | Llama 3 70B |
    | --- | --- | --- | --- |
    | vocab_size | 256 (raw bytes, lab) | 128,256 (128,000 BPE + 256 specials) | 128,256 |
    | context | 64 | 8,192 | 8,192 |
    | d_model | 64 | 4,096 | 8,192 |
    | layers | 2 | 32 | 80 |
    | Q heads | 4 | 32 | 64 |
    | KV heads (group) | 2 (2) | 8 (4) | 8 (8) |
    | head_dim | 16 | 128 | 128 |
    | SwiGLU hidden | 176 | 14,336 | 28,672 |
    | RoPE θ / eps / biases / head | 500,000 / 1e-5 / none / untied | same | same |
    | parameters | 125,248 | 8,030,261,248 | 70,553,706,496 |
    | emb = lm_head | 16,384 | 525,336,576 | 1,050,673,152 |
    | per layer (attn + ffn + norms) | 46,208 (12,288 + 33,792 + 128) | 218,112,000 (41,943,040 + 176,160,768 + 8,192) | 855,654,400 (150,994,944 + 704,643,072 + 16,384) |
    | layers total + final norm | 92,416 + 64 | 6,979,584,000 + 4,096 | 68,452,352,000 + 8,192 |
    | weights | float32 500,992 B = 489.25 KiB | BF16 16,060,522,496 B = 16.06 GB (14.96 GiB) | BF16 141.11 GB (131.42 GiB) |
    | KV cache | 512 B/tok; 32 KiB at 64 | 128 KiB/tok; 1 GiB at 8,192 (MHA 4 GiB) | 320 KiB/tok; 2.5 GiB at 8,192 |

  - 8B sub-matrices: `wq` 16,777,216; `wk` 4,194,304; `wv` 4,194,304; `wo` 16,777,216; SwiGLU each 58,720,256. Tied counterfactual 7,504,924,672 = 7.50B; saving 525,336,576. 8B scale: `1/√128`.
  - Tokenizer facts: 128,256 = 128,000 base tokens (100,000 from tiktoken + 28,000 added for non-English text) + 256 specials (IDs 128,000–128,255); special IDs `<|begin_of_text|>` 128000, `<|end_of_text|>` 128001, `<|start_header_id|>` 128006, `<|end_header_id|>` 128007, `<|eom_id|>` 128008, `<|eot_id|>` 128009; English compression 3.94 chars/token on an English sample; ~15T+ multilingual tokens; 8B peak LR 3e-4 (linear warmup, cosine decay to 0.1× peak; no 8B warmup step count is published, and none appears on the sheet).
  - Canonical distribution (poster and snippet): prompt `"the harbor at dawn was"`; logits `[3.0, 2.5, 2.0, 1.4, 0.9, 0.2]`; T = 1 probs `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]` = 42.4 / 25.7 / 15.6 / 8.6 / 5.2 / 2.6%; T = 0.7 + top-p 0.90 keeps `[0, 1, 2]` → `[0.578, 0.283, 0.139]` and picks `" calm"` at `u = 0.6370`; greedy → `" quiet"`. (Matches the 6.0 snippet run.)
  - Training numbers on slate: `−ln(0.423805) = 0.858481 → 0.858`; perplexity `e^0.858 = 2.35957 → 2.36`; CE gradient `p − one-hot = [−0.576, 0.257, 0.156, 0.086, 0.052, 0.026]`; AdamW β1 0.9, β2 0.95, eps 1e-8, weight decay 0.1; peak LR 3e-4; warmup linear, cosine decay to 0.1× peak (Llama 3 recipe per BRIEF; no warmup step count stated).
  - KV numbers: GQA 128 KiB/token, 1 GiB at 8,192; MHA 512 KiB/token, 4 GiB at 8,192; 70B 320 KiB/token, 2.5 GiB at 8,192; Tiny 512 B/token, 32 KiB at 64.
  - Snippet run values: Tiny 125,248; D 16; KV 512 B/token, 32,768 B at 64; 8B 8,030,261,248; D 128; KV 131,072 B/token, 1,073,741,824 B at 8192; shapes `(1,5,64) → (1,5,256)`; `u = 0.636962` (printed 0.6370) → `' calm'`.
  - Checklist numbers: 0.858, 2.36, ε = 1e-5, θ = 500,000, 128 KiB/token, 1 GiB at 8,192, 32 Q / 8 KV heads.

- **Hand-drawn details:**
  1. **Fourteen brass plaques** bolted to the drawing with rounded corners, corner screw dots, a stencilled letter and a short engraved title, each with a pencil leader tick to its part — the active plaque gets a yellow highlighter swipe and a doubled leader tick (shape + weight, not colour alone). No numbered pencil rings anywhere.
  2. **The residual stair** is drawn as one continuous pen-blue line climbing the cutaway tower with a hand-drawn `+` at every floor landing; at the top it ends at `g_f` inside the lantern room, visually tying Lessons 2–4 together in one stroke.
  3. **The six-ray beam** is drawn as wedge-shaped dawn rays from the lantern lens whose widths are the T = 1 odds — the widest ray carries `quiet 42.4%` and the thin edge ray `loud 2.6%` — with a pencil arrow from `u = 0.6370` landing in the `calm` ray.
  4. **The logbook** is drawn as an open two-page book with page-edge curves, a gutter shadow and a red ribbon marker; its right page holds the single ruled reminder card under a brass bulldog clip (tilted −1°), while the left page's fourteen ink ticks sit inside mint squares.

- **Avoid:**
  - Do not copy GPT-2 6.3's layout or copy moves: no horizontal board-game bands, no numbered pencil ring hotspots, no red vertical `TRAIN IT` margin strip, no `Six sentences to keep`, no logits bars + raffle row, no torn margin "note strip" pinned by a red dot — the reminder card is a clipped ruled index card on the logbook, the hotspot markers are brass plaques, and the art is a continuous vertical lighthouse elevation, not bands. Also no scissors tear-line / `CheatSheet` look.
  - No perpendicular bands (no full-width horizontal divider rules cutting the poster into rows) and no rings/concentric-circle markers; the elevation flows continuously from sky to beacon to tower to rocks to water to logbook.
  - Do not build the poster as a grid of bordered cards; the logbook, slate, tanks and crates are drawn objects on one sheet. No box-inside-box.
  - Do not hide any required number only inside a plaque reminder; the sheet must stand alone in a 608px screenshot. Every plaque reminder may add explanation but must not be the only place a canon number appears.
  - Do not add a quiz, dare, checklist interaction or "guess first" card; the checklist is pre-ticked and non-interactive (`aria-hidden` ticks).
  - Do not use prose paragraphs on the poster: labels, short plaque titles, the reminder card and the checklist only; checklist/reminder text in body font, never in Patrick Hand beyond short labels (≤ 10 words).
  - Do not change the facts to fit the metaphor: no biases, RMSNorm has no mean and no beta, head is untied, RoPE θ = 500,000, GQA 8 KV heads shared 4×, tied counterfactual 7.50B, Tiny is our 125,248-parameter raw-byte lab model (not the separate 1.1B TinyLlama project), and no invented 8B warmup step count.
  - Do not animate on scroll in a loop, use parallax, or replay the draw-on on every re-entry.

- **Implementation hints:**
  - Files: `Ch6_3OnePage.tsx`, constants/helpers in `parts.tsx`, styles `.ll6-` in `lesson.css` (root `.ll6-ch3`, `container-type: inline-size`).
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `MarginNote` from `../../../gpt2/kit/ui`; `Sketch`, `Swoosh` from `../../../components/Doodle`; `roughLine`, `roughRect`, `roughEllipse`, `roughArrow` from `../../../lib/rough`; `usePrefersReducedMotion` from `../../../home/useReducedMotion`; `PROMPT`, `CANONICAL`, `TINY`, `LLAMA3_8B`, `LLAMA3_70B`, `KV`, `fmt`, `softmaxAt` from `../../data`.
  - Data in `parts.tsx`: `PLAQUES` (letter, title, reminder, wide `{x, y}` anchor, stack unit `sky | tower | quay | slate`, leader target id), `CHECKLIST` (14 strings), `POSTER_FACTS` (derived from `TINY` / `LLAMA3_8B` / `LLAMA3_70B` / `KV` / `CANONICAL` where possible; never retype conflicting numbers), `KV_PLAQUE_TEXTS`, `RECAP_SNIPPET` + `RECAP_OUTPUT` strings matching `recap.py` and its verified output exactly.
  - Layout: render **two layout components from the same data** — `PosterWide` (container ≥ 560px; a 608-unit relative sheet: seeded rough.js SVG art layer + HTML text blocks + absolutely positioned plaque `<button>`s + HTML logbook grid at the bottom) and `PosterStack` (< 560px; four vertically stacked SVG vignettes, each followed by its HTML labels and a wrapped row of plaque buttons; reminder card above the checklist in the logbook section). Every plaque is a real DOM `<button>` in both layouts.
  - Interaction: roving tabindex (`tabIndex={active === p.letter ? 0 : -1}`) with a key handler on the group (`ArrowLeft/Right/Up/Down`, `Home`, `End`, `Enter`/`Space` toggle `pinnedLetter`, `Escape` clear it); `onPointerEnter` only when `pointerType === "mouse"`; `onFocus` sets active; `onClick` toggles pin (`pinnedLetter === p.letter ? null : p.letter`, `active = p.letter`); `aria-pressed={pinnedLetter === p.letter}`; on pointer leave from the group `active = pinnedLetter ?? active`; reminder card is the single `aria-live="polite"` region with 250ms debounce on hover-driven changes; active leader lines get `is-lit` classes (stroke-width 2.5px ink), others stay pencil — never removed.
  - Motion: `IntersectionObserver` on the sheet adds a one-time `is-drawn` class at 35% visibility and disconnects; all draw-on/stagger/fade CSS lives inside `@media (prefers-reduced-motion: no-preference)`; static base pose outside the query shows the finished poster with plaque A active. No JS timers except the debounce (cleared on unmount).
  - Print CSS: `@media print { ... }` hides app chrome, `Print the field guide` and the code block, removes sheet shadow/tapes (or keeps them faint), sets the sheet to full page width with `break-inside: avoid`, and forces the active card visible. Test a PDF print.
  - Container breakpoints: base ≥ 560px; `@container (max-width: 560px)` switches to `PosterStack` (480 tuning); `@container (max-width: 380px)` for 350; `@container (max-width: 300px)` for 280. Check no sideways overflow at 280px, all plaque hit areas ≥ 44×44px, no text below 12px, and that a full-sheet screenshot at 608px contains every fact (title, numbers, checklist, footer).
  - Accessibility: plaques `aria-label="Plaque A: Prompt"` etc.; logbook ticks `aria-hidden="true"`; checklist as a real `<ul>` with visually drawn ticks; no duplicate live region (card is the only one).
