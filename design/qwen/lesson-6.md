# Lesson 6 — Closing time at the market  (tab: "Closing time")

**Promise:** Sample with temperature, top-k and top-p, size the KV cache, turn the dials to 7B, 72B and the 0.5B–72B family, and fold the whole market onto one page.

**The four beats:** The stalls are closing and one sentence still has to be finished (hook); choose a lantern with temperature, top-k, top-p and a seeded draw, then count the two handcarts of K/V cache and turn nine steelyard scales from Tiny to 72B (mechanism); keep the grouped-query cache, truncation order and untied-head arithmetic straight (nuance); run the snippets and fold the whole market onto one field-guide page (build/use it).

---

## 6.0 — Sampling · "Pick a lantern, not the brightest."

**Intro (one line, shown under the title):** Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps the stall talking.
**Snippet:** S6.0 — Sampling, cumulative bands and top-p truncation (`6.0_sampling.py`)

```python
import numpy as np

cands = [" stall", " gate", " ledger", " crate", " shutters", " curtain"]
logits = np.array([3.2, 2.6, 2.1, 1.5, 1.0, 0.3])
draws = np.random.default_rng(0).random(6)        # fixed stream, first draw 0.636962

def softmax(z):                                    # max-shifted, always
    e = np.exp(z - z.max())
    return e / e.sum()

def keep_top_p(probs, p):
    keep, mass = [], 0.0
    for i in np.argsort(-probs):                   # best first
        keep.append(int(i)); mass += probs[i]
        if mass >= p: break                        # crossing lantern is kept
    keep = sorted(keep)
    return keep, probs[keep] / probs[keep].sum()

p = softmax(logits)                                # T = 1
cum = np.cumsum(np.round(p, 6)); cum[-1] = 1.0     # bands the rail shows
u = draws[0]                                       # first draw, 0.636962
print("T=1 probs:", [f"{v:.3f}" for v in p])
print("cumulative:", [f"{v:.6f}" for v in cum])
print("draws:", [f"{v:.6f}" for v in draws])
print(f"u {u:.6f} ->", repr(cands[int(np.searchsorted(cum, u, side="right"))]),
      "| greedy ->", repr(cands[int(logits.argmax())]))
q = softmax(logits / 0.7)                          # sharper T
print("T=0.7 probs:", [f"{v:.3f}" for v in q])
keep, r = keep_top_p(q, 0.90)                      # top-p 0.90 at T = 0.7
print("top-p 0.90 keeps", keep, "renorm", [f"{v:.3f}" for v in r])
rc = np.cumsum(np.round(r, 6)); rc[-1] = 1.0
print(f"u {u:.6f} top-p pick ->", repr(cands[keep[int(np.searchsorted(rc, u, side="right"))]]))
```

**Snippet output (exact):**

```text
T=1 probs: ['0.448', '0.246', '0.149', '0.082', '0.050', '0.025']
cumulative: ['0.448392', '0.694475', '0.843732', '0.925646', '0.975329', '1.000000']
draws: ['0.636962', '0.269787', '0.040974', '0.016528', '0.813270', '0.912756']
u 0.636962 -> ' gate' | greedy -> ' stall'
T=0.7 probs: ['0.562', '0.239', '0.117', '0.050', '0.024', '0.009']
top-p 0.90 keeps [0, 1, 2] renorm ['0.613', '0.260', '0.127']
u 0.636962 top-p pick -> ' gate'
```

**Prose (≤ 110 words):**

Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps the stall talking.

*Hand line above the lanterns (hand face):* `Bands are odds; one draw picks.`

Six sky lanterns rise over the lane, one per candidate, each carrying a band as wide as its probability. Temperature divides the logits before softmax: low T sharpens, high T flattens. Top-k keeps the best k. Top-p walks best-first and keeps the lantern that carries the mass past p, then renormalises. The first draw from the seeded stream lights its band; greedy lights the widest. At T 0.70, top-p 0.90 keeps " stall", " gate" and " ledger" at 0.613, 0.260 and 0.127.

(108 words: intro 19 + hand line 6 + body 83. Labels, diagram text, feedback strings and code excluded.)

**Primary interaction:**

Sky-lantern release over the lane at closing time. Six sky lanterns float left to right in `CANONICAL.tokens` order (`" stall"`, `" gate"`, `" ledger"`, `" crate"`, `" shutters"`, `" curtain"`); each kept lantern carries a paper band whose width is proportional to its current kept probability (8px floor for legibility, with the 3-dp probability printed under every label so the floor never carries a value). A small brass truncation gate sits at the far left of the row; a wind vane on its post carries the current draw from the fixed seeded stream. The draw picks the lantern whose cumulative band holds it; greedy skips the draw and lights the widest band. Reset returns every control to default.

- **Controls (all native inputs/buttons, keyboard and tap):**
  1. `Temperature` slider (`Slider`, id `qw6-10-temp`, label `Temperature`, min 0.05, max 2.00, step 0.05, default 1.00, valueText `1.00`, minLabel `0.05`, maxLabel `2.00`).
  2. `top-k` stepper: label `top-k`, native `−` / `+` buttons (≥44×44px, aria-label `Top-k, one fewer` / `Top-k, one more`), value 1…6, default 6; readout `6` with pencil note `all six` when 6, otherwise `keeps {k}`.
  3. `Top-p` slider (`Slider`, id `qw6-10-topp`, label `Top-p`, min 0.50, max 1.00, step 0.05, default 1.00, valueText `1.00`).
  4. `Pick mode` toggle (`Toggle`, id `qw6-10-greedy`, label `Pick mode`, offText `Draw`, onText `Greedy`, default off).
  5. `Next draw` button (native `<button>`, ≥44×44px, id `qw6-10-next-draw`) with readout `draw {n} of 6 · {u}`; default `draw 1 of 6 · 0.636962`. Pressing it advances to the next value of the fixed stream and wraps from 6 back to 1. The stream is the hardcoded first six draws of `np.random.default_rng(0)`: `[0.636962, 0.269787, 0.040974, 0.016528, 0.813270, 0.912756]`; the UI never calls `Math.random()`. While Pick mode is `Greedy`, the button is disabled (`disabled`, dimmed) with the pencil note `not used in greedy`, and no draw is consumed.
  6. `Reset` button (≥44px): T 1.00, top-k 6, top-p 1.00, Pick mode Draw, draw 1 of 6 (u 0.636962).
- **Order of operations (state this in a label):** temperature clamps at 0.05 and divides the six canonical logits → max-shifted softmax over all six → top-k keeps the k highest probabilities (ties by lower index), returned in candidate order → top-p walks that kept set best-first, keeps each lantern in turn, and stops once the running mass reaches or exceeds top-p (the lantern that crosses top-p is kept; at least one is always kept), then returns the kept set in candidate order → kept probabilities are renormalised to sum to 1 → cumulative bands are summed over the renormalised kept probabilities in candidate order. Cut lanterns are not renormalised and never receive the draw.
- **Draw and greedy:** in Draw mode, the lit lantern is the first kept lantern with `u < cumulative band end` (equivalent to `np.searchsorted(cum, u, side="right")`). In Greedy mode the lit lantern is the kept lantern with the largest probability (ties by lower index) and the draw is not used; the `Next draw` button stays visible but disabled with the note `not used in greedy`.
- **Visible readouts:** under each kept lantern the quoted token and its 3-dp probability; under each cut lantern the tag `cut` instead of a number. The cumulative paper rail under the bands prints bounds to 6 dp, default `0 · 0.448392 · 0.694475 · 0.843732 · 0.925646 · 0.975329 · 1.000000`. After a pick a red-pencil bracket spans the lit lantern's band on the rail; a yellow highlighter stripe sits behind its label, a mint drawn tick marks it, and a clipped tag reads `lit`. In Draw mode a pencil arrow runs from a `draw 1 · 0.636962` tag to the bracket and the readout strip reads `u 0.636962 → " gate"` with sub-line `band 0.448392 → 0.694475`. In Greedy mode the tag reads `greedy`, no `u` tag or bracket appears, and the readout reads `greedy → " stall"` with sub-line `no draw`. When any lantern is cut, a pencil line under the rail names them: `cut: " crate", " shutters", " curtain"`.
- **Default pose:** T 1.00, top-k 6, top-p 1.00, Draw mode, draw 1 of 6 (u 0.636962). Bands at canonical odds `0.448 / 0.246 / 0.149 / 0.082 / 0.050 / 0.025`; `" gate"` lit; readout `u 0.636962 → " gate"` / `band 0.448392 → 0.694475`.
- **Verified states:**
  - Greedy on at any kept set: `" stall"` lit (largest logit 3.2), readout `greedy → " stall"` / `no draw`.
  - T 0.50, top-k 6, top-p 1.00: probabilities `0.685, 0.206, 0.076, 0.023, 0.008, 0.002`; cumulative `0.684615, 0.890817, 0.966674, 0.989522, 0.997927, 1.000000`; draw 0.636962 lights `" stall"`, band `0 → 0.684615`.
  - T 0.70, top-k 6, top-p 0.90: keeps indices 0–2 (`" stall"`, `" gate"`, `" ledger"`), renormalised `0.613, 0.260, 0.127` (exact 0.612700, 0.260013, 0.127287); rail `0 · 0.612700 · 0.872713 · 1.000000`; cut `" crate"`, `" shutters"`, `" curtain"`; draw 0.636962 lights `" gate"`, band `0.612700 → 0.872713`.
  - T 1.00, top-k 6, top-p 0.90: keeps indices 0–3 (`" crate"` is the crossing lantern and stays); renormalised `0.484, 0.266, 0.161, 0.088` (exact 0.484410, 0.265850, 0.161246, 0.088494); rail `0 · 0.484410 · 0.750260 · 0.911506 · 1.000000`; cut `" shutters"`, `" curtain"`; draw 0.636962 lights `" gate"`, band `0.484410 → 0.750260`.
  - Top-k 3 at T 1.00, top-p 1.00: keeps `" stall"`, `" gate"`, `" ledger"` at `0.531, 0.292, 0.177` (exact 0.531439, 0.291660, 0.176901); rail `0 · 0.531439 · 0.823099 · 1.000000`; draw 0.636962 lights `" gate"`.
  - Top-k 2 at T 1.00: keeps `" stall"`, `" gate"` at `0.646, 0.354`; rail `0 · 0.645656 · 1.000000`; draw 0.636962 lights `" stall"` (falling below 0.645656).
  - Top-k 1: keeps only `" stall"` at `1.000`, rail `0 · 1.000000`; lit `" stall"`.
  - T 0.70, top-k 6, top-p 1.00: `0.562, 0.239, 0.117, 0.050, 0.024, 0.009`; bands `0.562012, 0.800515, 0.917272, 0.966821, 0.991077, 1.000000`; draw 0.636962 lights `" gate"`, band `0.562012 → 0.800515`.
  - T 2.00, top-k 6, top-p 1.00: `0.302, 0.224, 0.174, 0.129, 0.100, 0.071`; bands `0.301875, 0.525510, 0.699677, 0.828703, 0.929189, 1.000000`; draw 0.636962 lights `" ledger"`, band `0.525510 → 0.699677`.
- **Motion (no-preference only):** changing T, top-k, top-p or mode eases band widths 180ms and cuts/fades lanterns 150ms; pressing `Next draw` slides the wind-vane streak and red bracket to the new band 160ms; a new pick settles its tag scale 1.15 → 1 over 150ms and gives a 180ms brightness flash; readout digits cross-fade 120ms. Nothing loops, no ambient drift.
- **Reduced-motion static pose:** the page loads in the default pose with `" gate"` already lit, bracket and `draw 1 · 0.636962` tag drawn, and the readout filled; sky lanterns sit at fixed resting heights. Every control works identically and instantly, with no ease, slide, flash or stamp animation.
- **Keyboard / tap:** DOM order: Temperature slider, top-k `−`, top-k `+`, Top-p slider, Pick mode toggle, Next draw button, Reset, then the six check lantern buttons. Sliders take arrows/Home/End; buttons take Enter/Space; focus stays on the operated control; the shared dashed pen-blue `:focus-visible` ring is never removed. One `aria-live="polite"` node at the chapter root (see Check) carries all announcements: setting changes announce `T {T}, top-k {k}, top-p {p}, {draw {n} u {u} | greedy}: {lit token} lit, band {lo} to {hi}.` plus ` Cut: {tokens}.` when any are cut; default announcement `T 1.00, top-k 6, top-p 1.00, draw 1 u 0.636962: " gate" lit, band 0.448392 to 0.694475.` The same single node announces check feedback, never two messages at once.

**Visual composition:**

Open Field Notes paper, no outer frame and no box-inside-box. At 608px the upper two-thirds is the closing sky over the lane: a low pencil-stroke roofline along the bottom edge, six sky lanterns rising in a loose arc at staggered heights with small tassels, each trailing a wide paper band like a streamer (band width ∝ probability, 8px–92px); the quoted token sits under each lantern in ink mono with its 3-dp probability in pencil mono beneath. The brass truncation gate is a small two-post arch at far left (one post carries the brass wind vane with the `draw 1 of 6 · 0.636962` value); cut lanterns are drawn as faint dashed outlines with a pencil slash and a `cut` tag. The cumulative rail runs under the whole row as a long pencil rule with tick labels every band boundary; a red-pencil bracket and a `draw 1 · 0.636962` tag sit on it at the lit band. Under the rail is the one-line readout strip, then the controls in one row (Temperature, top-k, Top-p, Pick mode, Next draw, Reset; wrap to two rows at 480px), then the check strip's six fixed lantern buttons with two pencil step tabs, then the body copy, then the `.code-slip`.

- **480px:** lanterns shrink to staggered heights in a 200px sky; bands stay proportional with labels 11px mono; brass gate and wind vane sit at left; readout and rail full width; controls wrap to a two-column grid (Temperature + Top-p, top-k + Pick mode, Next draw + Reset); check lanterns stay in one row of six (each ≥44px).
- **350px:** sky height 176px; token labels 10px and values 9px mono; cumulative rail keeps every boundary in 9px mono and wraps to two lines if needed; controls stack full width; check lanterns in one row of six with ≥44px width and 8px gaps, wrapping to 3 × 2 if the row cannot hold 6 × 44px.
- **280px:** the sky is replaced by a **vertical streamer list**: six stacked rows, one per candidate, each row holding the quoted token at left, a horizontal paper band whose length is the kept probability (or a dashed `cut` stub), the 3-dp value at right, and a `lit` / `cut` word tag at the row end. The cumulative rail prints beneath as a wrapped two-line mono strip with the `draw 1 · 0.636962` tag beside it; the brass gate and vane compress to a two-row header with the draw value in text. Controls, readout and check buttons are all full-width rows ≥44px tall; no horizontal scroll; every value visible; check lanterns become six full-width rows ≥44px tall with ≥8px gaps.

**Check:**

- **Format:** Ordered two-tap on the six fixed sky-lantern buttons directly under the readout strip (above the body copy). Each is one native `<button>` (≥44×44px at 608/480/350; full-width ≥44px rows at 280px; ≥8px gaps) labelled with the quoted token; no frame and no quiz card. Two pencil step tabs sit above the row: `1 · draw 0.636962` and `2 · greedy`; the active tab is underlined in pen-blue, a solved tab shows a drawn mint tick and the word `stamped`. The check always runs on its own fixed default state (T = 1, top-k 6, top-p 1, Draw mode, first draw u = 0.636962) and never reads the scene controls.
- **Prompt (body font, exact):** `At default T = 1 with the first draw u = 0.636962: first tap the lantern the draw reaches, then tap the greedy lantern.`
- **Options (left to right, candidate order):** `" stall"` · `" gate"` · `" ledger"` · `" crate"` · `" shutters"` · `" curtain"`.
- **Step 1 correct → `" gate"`:** the `" gate"` button locks with a mint drawn tick, tab 1 reads `stamped`, and the body-font line `u = 0.636962 lands past " stall" (0.448392) and inside " gate" (ends 0.694475), so the first draw picks " gate".` appears, followed by `Step 1 stamped. Now tap the lantern greedy picks.` Step 2 becomes active.
- **Step 1 miss nudges (exact, pencil note in body font; every miss covered; retries stay open):**
  - `" stall"`: `" stall" holds 0 to 0.448392; u = 0.636962 falls past it. Add the bands cumulatively.`
  - `" ledger"`: `" ledger" ends at 0.843732; u = 0.636962 lands earlier, inside the second band.`
  - `" crate"`: `" crate" ends at 0.925646; u = 0.636962 lands much earlier.`
  - `" shutters"`: `" shutters" ends at 0.975329; u = 0.636962 lands much earlier.`
  - `" curtain"`: `" curtain" holds only 0.975329 to 1.000000; u = 0.636962 lands in the second band.`
- **Step 2 correct → `" stall"`:** the `" stall"` button locks with a mint drawn tick (step 1 stays stamped) and the final body-font reveal appears: `u = 0.636962 lands on " gate" (band 0.448392 → 0.694475), then greedy picks " stall" (largest logit 3.2, p 0.448).`
- **Step 2 miss nudges (exact, pencil note in body font; every miss covered; retries stay open):**
  - `" gate"`: `Greedy takes the single widest band, not " gate" at 0.246.`
  - `" ledger"`: `Greedy takes the single widest band: " stall" at 0.448, not " ledger".`
  - `" crate"`: `Greedy takes the single widest band: " stall" at 0.448, not " crate".`
  - `" shutters"`: `Greedy takes the single widest band: " stall" at 0.448, not " shutters".`
  - `" curtain"`: `Greedy takes the single widest band: " stall" at 0.448, not " curtain".`
- **Retries, order, keyboard, targets, live region:** all six buttons remain enabled at all times. A miss on step 1 does not consume step 2 and resets both taps (step 2 is not yet open); the miss shows its pencil nudge and the step-1 tab stays active. After step 1 is correct it stays stamped while step 2 runs; a miss on step 2 leaves step 1 stamped and only nudges. Once both are solved, mint ticks, tabs and reveal persist; pressing any lantern afterwards re-announces the solved reveal without clearing anything. Miss feedback is paired with a short 2° quiver (no motion under reduced motion) and a text nudge; never a red mark or colour-only signal. Keyboard: Tab across the six lanterns in candidate order, Enter/Space picks, focus stays on the pressed button; solved focus may move to the reveal only on a hit. All announced text (step prompt, nudge or reveal) goes through the single chapter `aria-live="polite"` region, one message per action.

**Numbers:** Canonical tokens and logits `[3.2, 2.6, 2.1, 1.5, 1.0, 0.3]` — BRIEF § One canonical next-token distribution and `CANONICAL` in `data.ts`. Exact softmax probabilities: `0.448392, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672` → 3-dp display `0.448, 0.246, 0.149, 0.082, 0.050, 0.025` (sum 1.000). Cumulative 6-dp from displayed odds: `0.448392, 0.694475, 0.843732, 0.925646, 0.975329, 1.000000` — snippet run. Fixed stream `np.random.default_rng(0).random(6)` = `[0.636962, 0.269787, 0.040974, 0.016528, 0.813270, 0.912756]` (BRIEF § Verified anchors — Sampling: first draw 0.636962); first draw 0.636962 → `" gate"` (after 0.448392, before 0.694475); greedy → `" stall"`. Top-p keeps the crossing lantern (best-first until the running mass ≥ top-p): at T 0.70, top-p 0.90 keeps indices 0–2, exact renormalisation `0.612700, 0.260013, 0.127287` → 3-dp `0.613, 0.260, 0.127` (sum 1.000), bands `0.612700, 0.872713, 1.000000`, and the first draw 0.636962 lands in `" gate"` — BRIEF § Verified anchors — Sampling. At T 1.00, top-p 0.90 keeps indices 0–3 (`" crate"` crosses), exact renormalisation `0.484410, 0.265850, 0.161246, 0.088494` → 3-dp `0.484, 0.266, 0.161, 0.088`, bands `0.484410, 0.750260, 0.911506, 1.000000`. Temperature 0.50, 0.70, 2.00 probabilities and cumulative bands, top-k 3 (`0.531439, 0.291660, 0.176901`), top-k 2 (`0.645656, 0.354344`), top-k 1 (`1.000`) — all verified with Python 3.13 + NumPy 2.3.1 with the snippet's inclusive top-p helper. Temperature clamps at 0.05, matching `softmaxAt` in `data.ts`.

**Hand-drawn details:** (1) Brass truncation gate at left with two notches labelled `top-k` and `top-p` and a pencil arrow from the `top-p` notch to the first cut lantern; a cut lantern keeps a pencil slash plus the `cut` word. (2) Red-pencil bracket on the cumulative rail under the lit band with the `draw 1 · 0.636962` tag and a small wind-vane arrow pointing at the band's left edge; mint drawn tick and yellow highlighter on the lit lantern. (3) Pencil slips on the sky: `bands = renormalised odds` under the rail, `greedy skips the draw` beside the Pick mode toggle, `top-p keeps the crossing lantern` by the top-p slider. (4) A small brass tag on the gate post reading `T divides the logits` with an arrow to the first lantern band.

**Avoid:** No raffle drum, ticket stubs, marbles, jars, funnels, drip tubes or prisms (GPT-2 6.0, Llama 3 6.0, Gemma 6.0); no beams or spectroscope. Do not reuse 4.3's six odds lanterns sitting on the counter with vertical bars — 6.0's lanterns float in the night sky at staggered heights and carry horizontal paper band streamers, picked by a seeded draw along a cumulative rail. Do not use `Math.random()`; draws come only from the hardcoded first six values of `default_rng(0)` starting 0.636962. Greedy must not use or advance the draw. Do not apply top-p before top-k; top-p keeps the lantern that carries the mass past p (at T 0.70, top-p 0.90 keeps `" stall"`, `" gate"`, `" ledger"`); do not say temperature changes the logits, it divides them. Never show 3-dp probabilities that sum to 0.999 when a sum is claimed; renormalise exactly and print 3 dp. No red X, no failure wording, no quiz card. No backtick glyphs in rendered copy.

**Implementation hints:** Builder file `src/qwen/chapters/lesson6/Ch6_0Sampling.tsx` (+ `lesson6/parts.tsx`, `lesson6/lesson.css`, CSS prefix `.qw6-`). Imports from data: `CANONICAL`, `softmaxAt`, `softmax`, `fmt`; UI: `CodeBlock`, `Py`, `MarginNote`; `Slider`, `Toggle`; seeded rough helpers; `usePrefersReducedMotion` only if any JS timing is added. Constants: `DRAWS = [0.636962, 0.269787, 0.040974, 0.016528, 0.813270, 0.912756]` (first six of `default_rng(0)`, hardcoded; no randomness in render). State: `temp` (1), `topK` (6), `topP` (1), `greedy` (false), `drawIdx` (0); `u = DRAWS[drawIdx]`; `Next draw` does `drawIdx = (drawIdx + 1) % 6` and is `disabled` while `greedy`. Pure helpers in `parts.tsx`: `filterOdds(logits, T, k, topP)` implementing T clamp (0.05) → max-shifted softmax → top-k → top-p (walk best-first, push each lantern, stop once running mass ≥ topP, always keep at least one) → renormalise, returning `{keep, probs}` in candidate order; `cumulative6(probs)` summing `Math.round(p*1e6)/1e6` with last band forced to 1; `pickByDraw(probs, u)` = first index with `u < cum[i]` (searchsorted right), clamped; `greedyPick(probs, keep)` = max prob, ties lower index. Verified: default keep `[0..5]`, probs `[0.448392, 0.246083, 0.149257, 0.081914, 0.049683, 0.024672]`, first draw 0.636962 → index 1 (`" gate"`); T 0.5 → index 0; T 0.7 top-p 0.90 → keep `[0, 1, 2]` probs `[0.612700, 0.260013, 0.127287]`, 0.636962 → index 1 (`" gate"`); T 1.0 top-p 0.90 → keep `[0, 1, 2, 3]` probs `[0.484410, 0.265850, 0.161246, 0.088494]`. Check state separate: `step: 1 | 2 | "done"` (1), `firstPicked: number | null`, `nudge: string | null`, `solved: boolean`; check uses the same kept helper and `DRAWS[0]` at default settings, independent of scene state. One `aria-live="polite"` node at the chapter root fed by a single `announce(msg)` helper (scene + check). Motion keyframes `qw6-10-*` only inside `@media (prefers-reduced-motion: no-preference)`; complete static pose lives in base CSS. Root `container-type: inline-size`; container queries 480 / 350 / 280 (at 280 render the vertical streamer list instead of the sky SVG). Check buttons are real HTML buttons; `CodeBlock` gets the exact `6.0_sampling.py` code, `label="6.0_sampling.py"`, and the seven-line output above. Both `filterOdds` and any `data.ts` helper path must keep the crossing lantern (T 0.7, top-p 0.90 → `[0, 1, 2]`).

---

## 6.1 — KV cache · "Two handcarts of memory."

**Intro (one line, shown under the title):** Generation caches keys and values. Qwen 2.5's grouped attention stores 4 KV heads per layer — 56 KiB per token.
**Snippet:** 7B KV cache bill (`6.0_kv_cache.py`)

```python
L, n_kv, hd, ctx = 28, 4, 128, 131_072
per_token = 2 * L * n_kv * hd * 2                  # K and V, bf16: 2 bytes
print("per token:", per_token, "B =", per_token // 1024, "KiB")
print("at 8,192:", per_token * 8192 // 1024**2, "MiB")
print("at 131,072:", round(per_token * ctx / 1024**3, 1), "GiB")
print("if full MHA (28 KV heads):", round(per_token * ctx * 7 / 1024**3), "GiB at 131,072")
```

**Snippet output (exact):**

```text
per token: 57344 B = 56 KiB
at 8,192: 448 MiB
at 131,072: 7.0 GiB
if full MHA (28 KV heads): 49 GiB at 131,072
```

**Prose (≤ 110 words):**

Generation caches keys and values. Qwen 2.5's grouped attention stores 4 KV heads per layer — 56 KiB per token.

*Hand line above the carts (hand face):* `Two carts, one cached token.`

Generating one token at a time reuses every earlier key and value, so generation stores them. Each layer stacks one crate of 4 KV-head bundles on the K cart and one on the V cart; 28 layers, 28 crates. One token costs 2 × 28 × 4 × 128 × 2 = 57,344 B, or 56 KiB. That is 448 MiB at 8,192 tokens and 7.0 GiB at 131,072. Full multi-head attention with 28 KV heads needs 49 GiB.

(104 words: intro 20 + hand line 5 + body 79. Labels, diagram text, feedback strings and code excluded.)

**Primary interaction:**

At closing time two loaded bamboo handcarts stand side by side in the handcart yard, labelled `K` and `V`. Each cart carries a stack of 28 flat crates (one per layer) and each crate holds 4 tied KV-head bundles. A yellow context tape measure runs beneath the carts; a brass tally counter stands to the right; the KV-heads stepper swaps the carts between grouped attention (4 heads) and the full multi-head counterfactual (28 heads). Every readout is derived live.

- **Controls:**
  1. `Context` slider (`Slider`, id `qw6-11-ctx`, label `Context`, min 0, max 131,072, step 1, default 131,072, valueText `{fmt(tokens)} tokens`, minLabel `0`, maxLabel `131,072`). Three preset chips beneath it (`0`, `8,192`, `131,072`, native buttons ≥44px tall, `aria-pressed` when equal) jump the slider.
  2. `KV heads` stepper: label `KV heads`, native `−` / `+` buttons (≥44×44px, aria-label `Fewer KV heads` / `More KV heads`), stops `4` and `28`, default 4; pencil note beneath `4 grouped · 28 full MHA`.
  3. `Reset` button (≥44px): context 131,072, KV heads 4.
- **Fixed facts shown on props:** carts labelled `K` and `V`; brace note `28 layers`; crate tag `one crate = one layer`; bundle note `4 bundles = 4 KV heads`; bundle tag `one bundle = 256 B/token`; tape ticks `0`, `8,192`, `131,072`; cart foot plates `K cart 28 KiB/token` and `V cart 28 KiB/token` (at 28 heads: `196 KiB/token` each); pencil note `bf16 · 2 bytes per number`.
- **Readouts (brass tally counter, two drum windows):**
  - `per token` → `56 KiB` at 4 KV heads, `392 KiB` at 28 KV heads. Computed as `2 × 28 × kvHeads × 128 × 2 bytes`; printed as integer KiB.
  - `total at {fmt(tokens)} tokens` → `fmtCache(bytes)` where `bytes = perToken × tokens`. Display rule: 0 → `0 KiB`; below 1 MiB → integer KiB; below 1 GiB → MiB as integer when whole, else one decimal; 1 GiB and above → GiB to one decimal. Examples: `0 KiB` at 0 tokens, `56 MiB` at 1,024, `448 MiB` at 8,192, `3.5 GiB` at 65,536, `7.0 GiB` at 131,072 (4 heads). At 28 heads: `3,136 MiB` at 8,192, `49.0 GiB` at 131,072.
  - Cart fill gauges: a slim vertical lit strip beside each cart filled to `tokens ÷ 131,072` of its height, labelled `tokens held`; crates always show the fixed 28 layers regardless of context.
- **Default pose:** context 131,072, KV heads 4. Counter reads `per token 56 KiB` and `total at 131,072 tokens 7.0 GiB`; both carts full; tape carriage at the right end; pencil note `7.0 GiB`.
- **Verified states:** context 8,192 → `448 MiB`; context 1,024 → `56 MiB`; context 0 → `0 KiB`; context 65,536 → `3.5 GiB`; context 131,072 with 28 KV heads → per token `392 KiB`, total `49.0 GiB`; context 8,192 with 28 KV heads → `3,136 MiB`; context 0 with 28 heads → `0 KiB` (per token still `392 KiB`).
- **Motion (no-preference only):** tape carriage slides 180ms; tally-counter drums roll 150ms on value change; fill gauges ease 200ms; leaning `+` / `−` presses on the stepper settle the head bundles 120ms. Nothing loops.
- **Reduced-motion static pose:** the page loads in the default pose (context 131,072, 4 KV heads, `56 KiB` per token, `7.0 GiB` total) with tape carriage and full gauges already drawn; every control updates values and windows instantly with no roll, slide or ease.
- **Keyboard / tap:** DOM order: Context slider, preset chips `0` → `8,192` → `131,072`, KV heads `−` then `+`, Reset, then the check stepper buttons. Native inputs/buttons; arrows/Home/End move the slider; Enter/Space press buttons; focus stays on the operated control; shared dashed pen-blue `:focus-visible` ring never removed. One `aria-live="polite"` node at the chapter root (shared with check): scene announcements read `7B, bf16, {fmt(tokens)} tokens, {kvHeads} KV heads: {perToken} per token, {total} total.` Default: `7B, bf16, 131,072 tokens, 4 KV heads: 56 KiB per token, 7.0 GiB total.`

**Visual composition:**

Open paper, no outer frame or box-inside-box. At 608px two bamboo handcarts sit left and centre (~190px tall each, hand-drawn bamboo poles, two spoked wheels, a raised handle, small paper lanterns hooked on the handles) loaded with 28 thin flat crates drawn as layered edge slats with a wooden brace; four tied bundle ends show at the top of each stack. `K` and `V` paper tags hang from the handles. A slim fill gauge pole stands beside each cart. To the right is the brass tally counter: a small wooden box face with two drum windows labelled `per token` and `total at 131,072 tokens`, plus a pencil line `K 28 KiB + V 28 KiB = 56 KiB` (recomputed live). The yellow context tape measure runs under both carts with ticks at `0`, `8,192`, `131,072` and a brass carriage; controls sit loose on paper under the tape; the check strip sits directly under the tally counter. The `.code-slip` follows the body copy.

- **480px:** carts shrink to ~150px tall side by side (~150px wide each); crates and bundle ends stay visible; tape runs full width; tally counter spans full width beneath with its two windows side by side; controls in a 2-column grid (Context slider + chips, KV heads + Reset); check strip full width.
- **350px:** carts side by side (~130px wide each, ~132px tall) with `K` / `V` tags and stack text `28 crates · 4 bundles`; bundle detail reduced to 4 drawn dots per stack; tape full width; tally counter two full-width rows; controls single column full width; check strip rows full width.
- **280px:** carts become two stacked compact blocks (`K cart` then `V cart`, each with a mini crate stack, `28 crates × 4 bundles` text, and its `28 KiB/token` foot plate); fill gauges sit beside each block; the tape prints as a wrapped two-line mono strip with tick labels; tally counter rows stack (`per token 56 KiB`, `total 7.0 GiB`); controls full width; check flip-counters become two full-width rows with `−` / `+` at the row ends (≥44px). No horizontal scroll; every value visible.

**Check:**

- **Format:** Two flip-counter steppers on a narrow paper strip clipped directly under the brass tally counter, above the body copy. Each window is a split-flap digit panel with `−` and `+` native buttons (≥44×44px, spaced ≥8px) at its ends and a unit label: window 1 `KiB / token`, stops `[28, 56, 112, 392]`, start `28`; window 2 `total · GiB`, stops `[3.5, 7.0, 14.0, 49.0]`, start `3.5` (displayed `3.5`, `7.0`, `14.0`, `49.0` with the unit `GiB` on the strip). Buttons disable only at their stop-list ends. No frame, no quiz card. 608/480/350px: two windows in one row; ≤280px: each window is a full-width row with its buttons at the ends.
- **Prompt (body font, exact):** `For Qwen2.5-7B at 131,072 tokens in bf16, set the two flip-counters: KiB per token and total cache.`
- **Correct setting:** `56` KiB per token and `7.0` GiB total. The check passes automatically as soon as both windows hold those values.
- **Reveal (body font, with a mint drawn tick stamped across the strip):** `2 × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 57,344 B = 56 KiB per token; × 131,072 tokens = 7.0 GiB. Full MHA at 28 KV heads would need 49 GiB.`
- **Miss nudges (ordered rules so every pair of window values is covered; body font pencil note; shown once a stepper has moved; retries stay open):**
  1. per token is `56` and total is not `7.0`: `56 KiB per token is right. Spread it over 131,072 tokens: 56 KiB × 131,072 = 7.0 GiB.`
  2. total is `7.0` and per token is not `56`: `7.0 GiB is right. Divide by 131,072 tokens: 7.0 GiB over 131,072 is 56 KiB per token.`
  3. per token is `28`: `28 KiB per token is one cart — K alone or V alone. Both carts count: 28 + 28 = 56 KiB per token.`
  4. total is `3.5`: `3.5 GiB is one cart's share at 131,072 tokens. Both carts double it to 7.0 GiB.`
  5. per token is `392` or total is `49.0`: `392 KiB per token and 49.0 GiB are full MHA with 28 KV heads. 7B shares 4 KV heads (group 7): 56 KiB and 7.0 GiB.`
  6. per token is `112` or total is `14.0`: `112 KiB per token and 14.0 GiB count 4 bytes per number, fp32. Qwen2.5-7B ships bf16 at 2 bytes, so halve it.`
  7. fallback: `Per token: 2 (K and V) × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 56 KiB; at 131,072 tokens that is 7.0 GiB.`
- **Retries, keyboard, targets, live region:** all stepper buttons stay focusable and operable at all times (disabled only at their own stop ends). Each press announces the current pair and either its nudge or the reveal through the single chapter `aria-live="polite"` node (one message per action), e.g. `KiB per token 28, total 3.5 GiB. {nudge}`. The solved state (mint tick + reveal) persists if the learner keeps stepping; later steps still flip the windows and announce the new pair without clearing the tick and reveal. Keyboard: Tab to `KiB/token −`, `+`, `total −`, `+`; Enter/Space steps; focus stays on the pressed button; windows are output text. Targets ≥44×44px, gaps ≥8px; digit-roll animation only under no-preference motion. Never a red mark or colour-only signal.

**Numbers:** All values from BRIEF § Canon: Tiny Qwen and Qwen 2.5, `KV`, `TINY`, `QWEN25_7B` in `data.ts`, re-verified with Python 3.13 + NumPy 2.3.1. 7B bf16: `2 × 28 × 4 × 128 × 2 = 57,344 B = 56 KiB/token`; one cart = `28,672 B = 28 KiB/token`; one crate on each cart = `4 × 128 × 2 = 1,024 B = 1 KiB/token`; one bundle = `128 × 2 = 256 B/token`; totals: 0 tokens `0 KiB`, 1,024 `56 MiB`, 8,192 `448 MiB`, 65,536 `3.5 GiB`, 131,072 `7.0 GiB` (7,516,192,768 B). Full MHA counterfactual (28 KV heads): `401,408 B = 392 KiB/token`; `3,136 MiB` at 8,192; `49.0 GiB` at 131,072 (snippet prints `49 GiB`). Tiny fp32 lab cache for the note/reveal: `512 B/token`, `32 KiB` at 64 (BRIEF § Canon). Check stops and answers as listed in Check.

**Hand-drawn details:** (1) A pencil brace across each stack lettered `28 layers` and a small pasteboard tag `one crate = one layer` with an arrow to a single slat; a taped slip `K and V only · no scores` on the K cart handle. (2) Four tied bundle ends drawn on top of each stack with a loop arrow labelled `4 bundles = 4 KV heads` and a tag `one bundle = 256 B/token`. (3) The yellow context tape with a brass carriage and a red-pencil bracket from `0` to the carriage labelled `{fmt(tokens)} tokens`; a dashed pencil line at the 8,192 tick labelled `448 MiB`. (4) On the tally counter, a red-pencil box around `7.0 GiB` when the head count is 4 and a pencil note `28 heads → 49.0 GiB` crossing to the stepper's `28` stop when the counterfactual is on.

**Avoid:** No hold shelf, shelving, pallet rack, boxes/cards/odometers (GPT-2 6.1, Llama 3 6.1); no mullioned window, sashes, panes or jars (Gemma 6.1); no crates stacked like 5.0/5.1 props. 6.1's crates ride on two bamboo handcarts and are counted by a context tape and tally counter. Never say the cache stores attention scores or softmax weights: K and V only. Do not show 392 KiB or 49 GiB as the default 7B numbers; those are the 28-KV-head counterfactual reached by the stepper. Do not say grouped attention forgets tokens. bf16 is 2 bytes; fp32 is 4 bytes and belongs only to the Tiny lab note. The context slider is tokens, not bytes. No red X, no failure wording, no quiz card, no backtick glyphs in rendered copy.

**Implementation hints:** Builder file `src/qwen/chapters/lesson6/Ch6_1KvCache.tsx` (+ `lesson6/parts.tsx`, `lesson6/lesson.css`, `.qw6-` prefix). Imports from data: `KV`, `TINY`, `QWEN25_7B`, `fmt`; UI: `CodeBlock`, `Py`, `MarginNote`; `Slider`; seeded rough helpers; `usePrefersReducedMotion` only if JS timing is added. `parts.tsx` helpers: `kvCache({layers: QWEN25_7B.layers, kvHeads, headDim: QWEN25_7B.headDim, tokens, width: 2})` returning `{perToken, total}`; `fmtCache(bytes)` per the display rule above (use `Math.round` for MiB one-decimal); `fmtPerToken(bytes)` → integer KiB. State: `tokens` (131072), `kvHeads` (4), check state `perIdx` (0 → 28), `totalIdx` (0 → 3.5), `touched` (false), `solved` (false). Check stops `[28, 56, 112, 392]` and `[3.5, 7.0, 14.0, 49.0]`; solved when `perIdx === 1 && totalIdx === 1`; ordered nudge rules in Check. `CodeBlock` gets the exact code, `label="6.0_kv_cache.py"`, and the four-line output above. One `aria-live="polite"` node at root fed by `announce()`. Static pose complete in base CSS; digit-roll keyframes `qw6-11-*` only under `@media (prefers-reduced-motion: no-preference)`. Root `container-type: inline-size`; container queries at 480 / 350 / 280 as in Visual composition. Never import `tinyRun.json`.

---

## 6.2 — Scale · "From Tiny to 72B in nine dials."

**Intro (one line, shown under the title):** Turn layers, width, heads, KV heads, head_dim, hidden and vocab; Tiny 125,504, 7B 7.6 billion, 72B 72.7 billion.
**Snippet:** S6.2 — 7B vs 72B bf16 bytes (`6.2_scale72b.py`)

```python
small, big = 7_615_616_512, 72_706_203_648
bs = small * 2; bb = big * 2                       # bf16: 2 bytes per parameter
print(f"7B:  {bs:,} B = {bs / 1e9:.2f} GB = {bs / 1024**3:.2f} GiB")
print(f"72B: {bb:,} B = {bb / 1e9:.2f} GB = {bb / 1024**3:.2f} GiB")
print("ratio:", round(big / small, 2), "| bf16 bytes match:", bb == 145_412_407_296)
```

**Snippet output (exact):**

```text
7B:  15,231,233,024 B = 15.23 GB = 14.19 GiB
72B: 145,412,407,296 B = 145.41 GB = 135.43 GiB
ratio: 9.55 | bf16 bytes match: True
```

**Prose (≤ 110 words):**

Turn layers, width, heads, KV heads, head_dim, hidden and vocab; Tiny 125,504, 7B 7.6 billion, 72B 72.7 billion.

*Hand line above the beam (hand face):* `Nine scales weigh one recipe.`

Every Qwen 2.5 model runs the same recipe: layers of biased Q, K and V, grouped attention, SwiGLU, and an untied head except on 0.5B to 3B. Nine scales hold the dials; eight model lanterns snap them to presets. Params are two vocab × width tables (one if tied), a final norm, and L layers. 7B holds 7,615,616,512 weights: 15.23 GB in bf16. 72B holds 72,706,203,648, exactly 9.55× more and 145,412,407,296 B, the Hugging Face index size.

(100 words: intro 18 + hand line 5 + body 77. Labels, diagram text, feedback strings and code excluded.)

**Primary interaction:**

A stall-side wooden beam at closing time carries nine hanging brass steelyard scales, one per dial, and a row of eight model lanterns above a propped chalk spec board. Each scale's pan holds a paper tag with its dial name and current value. Moving any slider or switch updates the scales, the parameter count, the bf16 size and the KV cache line live; pressing a preset lantern snaps all nine dials to that model; Reset reloads 7B.

- **Nine scales / dials:**
  1. `Layers` slider (`Slider`, id `qw6-12-layers`, label `Layers`, min 1, max 80, step 1, default 28, valueText integer).
  2. `d_model` slider (`Slider`, id `qw6-12-dmodel`, label `d_model`, min 64, max 8,192, step 64, default 3,584, valueText `fmt`).
  3. `Heads` slider (`Slider`, id `qw6-12-heads`, label `Heads`, min 1, max 64, step 1, default 28).
  4. `KV heads` slider (`Slider`, id `qw6-12-kv`, label `KV heads`, min 1, max 64, step 1, default 4; when Heads is lowered below KV heads, KV heads is clamped to Heads, minimum 1).
  5. `Head dim` slider (`Slider`, id `qw6-12-headdim`, label `Head dim`, min 16, max 256, step 16, default 128).
  6. `Hidden` slider (`Slider`, id `qw6-12-hidden`, label `Hidden`, min 16, max 32,768, step 16, default 18,944, valueText `fmt`).
  7. `Vocab` slider (`Slider`, id `qw6-12-vocab`, label `Vocab`, min 256, max 262,144, step 64, default 152,064, valueText `fmt`).
  8. `Tied head` toggle (`Toggle`, id `qw6-12-tied`, label `Tied head`, offText `Untied`, onText `Tied`, default off).
  9. `Q/K/V biases` toggle (`Toggle`, id `qw6-12-biases`, label `Q/K/V biases`, offText `Off`, onText `On`, default on).
- **Eight preset model lanterns** (native buttons ≥44×44px, `aria-pressed` when all nine dials exactly equal that preset, `aria-label="Load {name} model"`), in order: `Tiny`, `0.5B`, `1.5B`, `3B`, `7B`, `14B`, `32B`, `72B`. Preset values `(layers, d_model, heads, KV heads, head_dim, hidden, vocab, tied, biases)`:
  - Tiny: `(2, 64, 4, 2, 16, 176, 256, untied, on)`
  - 0.5B: `(24, 896, 14, 2, 64, 4864, 151936, tied, on)`
  - 1.5B: `(28, 1536, 12, 2, 128, 8960, 151936, tied, on)`
  - 3B: `(36, 2048, 16, 2, 128, 11008, 151936, tied, on)`
  - 7B: `(28, 3584, 28, 4, 128, 18944, 152064, untied, on)`
  - 14B: `(48, 5120, 40, 8, 128, 13824, 152064, untied, on)`
  - 32B: `(64, 5120, 40, 8, 128, 27648, 152064, untied, on)`
  - 72B: `(80, 8192, 64, 8, 128, 29568, 152064, untied, on)`
  When the dials match no preset, no lantern is pressed and a pencil note beside the row reads `custom recipe`. A `Reset` button (≥44px) loads 7B.
- **Counting formula (one source for scales and chalk board):** `attn = 2·d·heads·head_dim + 2·d·kvHeads·head_dim + (biases ? (heads + 2·kvHeads)·head_dim : 0)`; `swiglu = 3·d·hidden`; `norms = 2·d`; `layer = attn + swiglu + norms`; `total = (tied ? vocab·d : 2·vocab·d) + d + layers·layer`; `bf16 = total · 2`; `kvBytesPerToken = 2·layers·kvHeads·head_dim·2`.
- **Chalk spec board (mono, chalk lines):**
  - `params {fmt(total)}`
  - weights: for Tiny preset `weights fp32 502,016 B = 490.25 KiB`; otherwise `weights bf16 {fmt(bf16)} B = {GB} GB / {GiB} GiB` (GB = bytes/1e9 to 2 dp; GiB = bytes/1024³ to 2 dp).
  - `layer {fmt(layer)} = attn {fmt(attn)} + SwiGLU {fmt(swiglu)} + norms {fmt(norms)}`
  - KV line: for Tiny preset `KV fp32 512 B/token · 32 KiB at 64`; for 0.5B–3B `KV bf16 {kvKiB} KiB/token · {kvGiBFullContext in MiB} MiB at {block}`; for 7B–72B `KV bf16 {kvKiB} KiB/token · {kvGiBFullContext} GiB at {block}`.
  - `tied {yes|no} · biases {on|off}`
  - On the 72B preset only, an extra chalk line: `72B vs 7B = 9.55×`.
- **Default pose:** 7B preset loaded: dials `(28, 3584, 28, 4, 128, 18944, 152064, Untied, On)`; `7B` lantern pressed; board reads `params 7,615,616,512`, `weights bf16 15,231,233,024 B = 15.23 GB / 14.19 GiB`, `layer 233,057,792 = attn 29,364,736 + SwiGLU 203,685,888 + norms 7,168`, `KV bf16 56 KiB/token · 7 GiB at 131,072`, `tied no · biases on`.
- **Preset readouts (verified with Python):**

  | Preset | params | bf16 bytes | GB / GiB | layer = attn + SwiGLU + norms | KV |
  | --- | ---: | ---: | --- | --- | --- |
  | Tiny | 125,504 | fp32 502,016 B | 490.25 KiB | 46,336 = 12,416 + 33,792 + 128 | fp32 512 B/token · 32 KiB at 64 |
  | 0.5B | 494,032,768 | 988,065,536 | 0.99 / 0.92 | 14,912,384 = 1,836,160 + 13,074,432 + 1,792 | 12 KiB/token · 384 MiB at 32,768 |
  | 1.5B | 1,543,714,304 | 3,087,428,608 | 3.09 / 2.88 | 46,797,824 = 5,507,072 + 41,287,680 + 3,072 | 28 KiB/token · 896 MiB at 32,768 |
  | 3B | 3,085,938,688 | 6,171,877,376 | 6.17 / 5.75 | 77,076,992 = 9,439,744 + 67,633,152 + 4,096 | 36 KiB/token · 1,152 MiB at 32,768 |
  | 7B | 7,615,616,512 | 15,231,233,024 | 15.23 / 14.19 | 233,057,792 = 29,364,736 + 203,685,888 + 7,168 | 56 KiB/token · 7 GiB at 131,072 |
  | 14B | 14,770,033,664 | 29,540,067,328 | 29.54 / 27.51 | 275,268,608 = 62,921,728 + 212,336,640 + 10,240 | 192 KiB/token · 24 GiB at 131,072 |
  | 32B | 32,763,876,352 | 65,527,752,704 | 65.53 / 61.03 | 487,605,248 = 62,921,728 + 424,673,280 + 10,240 | 256 KiB/token · 32 GiB at 131,072 |
  | 72B | 72,706,203,648 | 145,412,407,296 | 145.41 / 135.43 | 877,684,736 = 151,005,184 + 726,663,168 + 16,384 | 320 KiB/token · 40 GiB at 131,072 |

- **Motion (no-preference only):** loading a preset eases slider thumbs 220ms and swaps board lines 120ms; scale pans swing 180ms as values change; a preset lantern glows brighter when pressed; tapping a check lantern settles its mint tick 150ms. Nothing loops.
- **Reduced-motion static pose:** same default 7B pose with every value already printed; preset loads, slider moves and check taps update instantly with no ease, swing or fade.
- **Keyboard / tap:** DOM order: eight preset lanterns `Tiny` → `0.5B` → `1.5B` → `3B` → `7B` → `14B` → `32B` → `72B`, then sliders in order Layers, d_model, Heads, KV heads, Head dim, Hidden, Vocab, then Tied head toggle, Q/K/V biases toggle, Reset, then the three check price lanterns `7B`, `32B`, `72B`. Native inputs/buttons; arrows/Home/End on sliders, Enter/Space on buttons and switches; focus stays on the operated control; shared dashed pen-blue `:focus-visible` ring never removed. One `aria-live="polite"` node at the chapter root (shared with check): preset loads announce a full summary, e.g. `7B: 7,615,616,512 parameters. bf16 15.23 GB, 14.19 GiB. Layer 233,057,792. KV 56 KiB per token. Untied, biases on.`; slider moves announce `Custom recipe: {fmt(total)} parameters, bf16 {GB} GB, {GiB} GiB, KV {kv} per token.` and append `Matches {name}.` when exact.

**Visual composition:**

Open paper, no outer frame. At 608px a long wooden stall-side beam spans the top with eight paper model lanterns hanging from short strings in a row (each ~58×52px with its name in mono on the paper body, ≥44px hit area; the active preset gets a yellow highlighter swipe and mint dot). Below the beam hang nine brass steelyard scales at staggered lengths (about 54px each): a top ring, a slim rod with tick notches, a sliding brass poise, and a shallow pan holding a paper tag with the dial name and value (e.g. `layers 28`, `d_model 3,584`). The seven sliders sit beneath the scales in a two-column rack (4 left, 3 right) with the two toggles in a small block beside the last column. The chalk spec board (one slate, ~250px wide, the chapter's only container panel) is propped at the right of the sliders, with chalk lines and a small chalk duster below. Under the sliders and board is the check strip's prompt and its three fixed price lanterns, then the body copy, then the `.code-slip`.

- **480px:** beam with eight lanterns wraps 4 × 2 if needed (each ≥44px); nine scales in one row of nine compact tags (`name` over `value`, 10px mono) or a 5 + 4 wrap; sliders in two columns (~220px each); chalk board full width under the sliders; check lanterns in one row of three.
- **350px:** preset lanterns in a 4 × 2 grid (each ≥48px tall); scales compact to a 3 × 3 grid of paper tags; sliders single column full width; toggles and Reset full width; chalk board full width with every line wrapped; check lanterns in one row of three (≥44px).
- **280px:** preset lanterns in a 2 × 4 grid (each ≥48px tall); scales as a 3 × 3 grid of tags (≥44px); sliders single column; toggles and Reset full width; chalk board lines stacked and wrapped with no truncation; check price lanterns become three full-width rows ≥44px tall with ≥8px gaps. No horizontal scroll; every value visible; no rotary dials or knobs anywhere (scales and sliders only).

**Check:**

- **Format:** Tap the model lantern — three fixed price-check paper lanterns hang from a short bamboo twig directly under the prompt (below the chalk board, above the body copy), separate from the eight preset lanterns. Each is one native `<button>` (≥44×44px, ≥8px gaps; full-width rows at 280px) labelled `7B`, `32B`, `72B` in mono; tapping answers the check and never changes the dials or presets. Preset lanterns load recipes and never answer the check. No frame, no quiz card.
- **Prompt (body font, exact):** `Tap the model lantern whose bf16 weights are 145,412,407,296 B.`
- **Options (left to right):** `7B` · `32B` · `72B`.
- **Correct answer → `72B`:** a mint drawn tick stamps across the `72B` price lantern and the body-font reveal appears: `72B: 72,706,203,648 params × 2 bytes = 145,412,407,296 B bf16 — the exact total_size in the Hugging Face model index. That is 145.41 GB / 135.43 GiB.`
- **Miss nudges (exact, pencil note in body font; every miss covered; retries stay open):**
  - `7B`: `7B is 7,615,616,512 params → 15,231,233,024 B bf16. You need a model about 9.55× larger.`
  - `32B`: `32B is 32,763,876,352 params → 65,527,752,704 B bf16. Tap the largest lantern.`
- **Retries, keyboard, targets, live region:** all three price lanterns stay enabled at all times. Each tap announces its nudge or the reveal through the single chapter `aria-live="polite"` node (one message per action). A miss shows no stamp and only its pencil nudge with a short 2° tilt (no motion under reduced motion). Once `72B` is tapped, the mint tick and reveal persist; tapping another price lantern afterwards re-announces the solved reveal without clearing the tick or reveal. Keyboard: Tab to the three price lanterns in order `7B` → `32B` → `72B`, Enter/Space taps, focus stays on the pressed lantern. Targets ≥44px tall, gaps ≥8px.

**Numbers:** Parameters, layers, bf16 bytes, GB/GiB and KV values from BRIEF § Canon: Tiny Qwen and Qwen 2.5, the family table, and `TINY`, `QWEN25_7B`, `QWEN25_72B`, `QWEN25_FAMILY`, `KV` in `data.ts`; all preset totals re-computed and verified with Python 3.13 + NumPy 2.3.1 using the formula above (exact match for all eight presets). 7B: `7,615,616,512` params; `15,231,233,024 B = 15.23 GB = 14.19 GiB`; layer `233,057,792`. 72B: `72,706,203,648` params; `145,412,407,296 B = 145.41 GB = 135.43 GiB`; layer `877,684,736`; ratio `72,706,203,648 / 7,615,616,512 = 9.55`; `145,412,407,296` equals the Hugging Face model index `total_size` (`True`). 32B bf16 `65,527,752,704 B`. Tiny: `125,504` params; layer `46,336 = 12,416 + 33,792 + 128`; fp32 `502,016 B = 490.25 KiB`; fp32 KV `512 B/token`, `32 KiB` at 64 (BRIEF § Canon + `TINY`). 0.5B–3B tied with vocab `151,936`; 7B–72B untied with vocab `152,064`; RoPE θ `1,000,000` everywhere; eps `1e-6` for 0.5B–7B and `1e-5` for 14B–72B (noted on a small chalk line when 14B/32B/72B is loaded: `eps 1e-5`). The 72B `emb` value is not printed on the page; totals are the canon values.

**Hand-drawn details:** (1) A pencil arrow from the `72B` chalk line `72,706,203,648` to the 72B preset lantern, and a red-chalk double underline under `9.55×` when 72B is loaded. (2) On the `Tied head` scale, a small pencil drawing of two linked table tags (`emb` and `lm_head`) when tied, and two separate tags when untied; note `0.5B–3B tied`. (3) A taped slip on the chalk board `biases add 3,584 + 512 + 512` when 7B is loaded, replaced by the current `(heads + 2·kvHeads)·head_dim` sum for other dials. (4) Each scale pan has a small chalk tick showing the current dial value; a red-pencil bracket joins `Heads` and `KV heads` scales with the note `group = heads ÷ KV heads` (7B: `group 7`).

**Avoid:** No radio dials, rotary knobs, drafting table, type-case wall, recipe plaques or hanging part tags (GPT-2 6.2, Llama 3 6.2, BERT 6.2, Gemma 6.2, Qwen 1.3, Qwen 3.1). Steelyard scales are linear brass weighing rods hanging from a beam, not rotary dials; the eight preset lanterns hang on the beam and snap all nine dials, unlike 1.1's eave string, 1.3's stock rail, 2.0's lookup rack, 2.3's canopy or 4.3's counter lanterns. Preset lanterns must not answer the check and price lanterns must not change dials. Do not invent Qwen 2.5 facts beyond the brief (no benchmarks, tokens, or context claims beyond the canon). Do not print `fmt` on GB/GiB decimals; use two decimals. Do not call Tiny's tied state "tied"; Tiny is untied. No red X, no failure wording, no backtick glyphs in rendered copy.

**Implementation hints:** Builder file `src/qwen/chapters/lesson6/Ch6_2Scale.tsx` (+ `lesson6/parts.tsx`, `lesson6/lesson.css`, `.qw6-` prefix). Imports from data: `TINY`, `QWEN25_7B`, `QWEN25_72B`, `QWEN25_FAMILY`, `KV`, `fmt`; UI: `CodeBlock`, `Py`, `MarginNote`; `Slider`, `Toggle`; seeded rough helpers; `usePrefersReducedMotion` only if JS timing added. `parts.tsx`: `PRESETS` built from `TINY` + `QWEN25_FAMILY` rows (name, layers, dModel, heads, kvHeads, headDim, hidden, vocab, tied, biases); `count(cfg)` returning `{attn, swiglu, norms, layer, total, bf16}` exactly as the formula above; `presetMatch(state)` comparing all nine dials; `fmtGB(bytes)`, `fmtGiB(bytes)`; `kvDisplay(cfg)`; `chalkLines(state)`. State: the seven numbers + `tied` + `biases` (default 7B), check state `nudge: string | null`, `solved: boolean`, `tapped: string | null`. Sliders for `heads` clamp `kvHeads`; `vocab` slider max 262,144 step 64; `hidden` step 16 allows 176; `headDim` step 16 allows 16 and 64. Tap handlers: preset lanterns set all nine dials; price lanterns only answer. Chalk board is the chapter's single container panel; no box-inside-box elsewhere. One `aria-live="polite"` node at root fed by `announce()`. Keyframes `qw6-12-*` only inside `@media (prefers-reduced-motion: no-preference)`. Root `container-type: inline-size`; container queries 480 / 350 / 280 as in Visual composition. `CodeBlock` with exact `6.2_scale72b.py` code, `label="6.2_scale72b.py"`, output = the three lines above. Never import `tinyRun.json`.

---

## 6.3 — One page · "The market, on one page."

**Intro (one line, shown under the title):** Fold it out. Every piece of Tiny Qwen and the Qwen2.5 family in one night-market field guide.
**Snippet:** S6.3 — Whole-model recap (`6.3_one_page.py`)

```python
import numpy as np

V, d, L, nq, nkv, hd, h = 256, 64, 2, 4, 2, 16, 176
ids = np.zeros((2, 5), dtype=int)                  # (2, 5) token ids
x = np.zeros((2, 5, V)) @ np.zeros((V, d))         # (2, 5, 64)
q = (x @ np.zeros((d, nq * hd)) + np.zeros(nq * hd)).reshape(2, 5, nq, hd)  # Q with bias
k = x @ np.zeros((d, nkv * hd)) + np.zeros(nkv * hd)
logits = x @ np.zeros((V, d)).T                    # (2, 5, 256) untied head
per_layer = d * nq * hd + nq * hd + 2 * (d * nkv * hd + nkv * hd) + d * d + 3 * d * h + 2 * d
total = 2 * V * d + d + L * per_layer
print("tiny total:", total, "| layer:", per_layer)
print("ids", ids.shape, "-> x", x.shape, "-> q", q.shape, "-> logits", logits.shape)
print("tiny blocks total:", L * per_layer, "| 7B total:", 7615616512)
```

**Snippet output (exact):**

```text
tiny total: 125504 | layer: 46336
ids (2, 5) -> x (2, 5, 64) -> q (2, 5, 4, 16) -> logits (2, 5, 256)
tiny blocks total: 92672 | 7B total: 7615616512
```

**Prose (≤ 110 words):**

Fold it out. Every piece of Tiny Qwen and the Qwen2.5 family in one night-market field guide.

*Hand line at the sheet's top-left (hand face):* `Tap a lantern; read its reminder.`

The whole market on one page, gate to handcart yard. At the gate, 256 raw byte ids pull rows from a 256 × 64 table. The lantern row trims them with RMSNorm and turns pairs with RoPE at θ = 1,000,000. The stall lane holds 28 stalls; one lit stall shows a block: biased Q/K/V, grouped attention, SwiGLU, two residual adds. The counter keeps six odds, loss and AdamW. The handcart yard caches K and V, then scales to 72B. You built it.

(106 words: intro 17 + hand line 6 + body 83. Labels, diagram text, reminder-card strings, checklist lines and code excluded.)

**Primary interaction:**

A three-panel fold-out night-market plan at closing time. The poster is already unfolded; the learner taps (or clicks, or uses Enter/Space on) one of twelve **word-labelled paper-lantern hotspots** — each ringed by a drawn hotspot ring — spread along the lane from the gate to the handcart yard. The active hotspot swaps the single reminder card beneath the map, and the card's own `aria-live="polite"` region announces the reminder. There is no quiz, no timer, no slider, no stepper and no fold/unfold control; the pre-ticked `You built it` checklist is static text.

- **Twelve hotspot rings — paper-lantern buttons, word-labelled, never numbered.** Each hotspot is one native `<button>` (hit area ≥44×44px at every width, `aria-pressed={active === id}`, `aria-label="Lantern: {label}"`): a drawn paper lantern (rounded paper body, top and bottom caps, rib lines, short tassel) inside a drawn pencil hotspot ring that marks the target, with its word label as real HTML text in mono on a small paper chip. Hover or focus only strengthens the ring and shows a peek underline; it never swaps the card, so touch, keyboard and mouse behave the same. A tap/click/Enter/Space sets the active hotspot; the active lantern gets a second pencil ring, a mint centre dot and a pen-blue pointer line drawn to the reminder card. DOM order follows the map route:

  | # | word label | zone | lantern centre (x%, y%) | label band |
  | --- | --- | --- | --- | --- |
  | 1 | `tokens & embedding` | Gate sign | 9.5, 46 | middle (two-line chip) |
  | 2 | `norm & RoPE` | Lantern row | 25, 44 | middle |
  | 3 | `GQA` | Stall lane | 38, 25 | above |
  | 4 | `Q/K/V biases` | Stall lane | 43, 73 | below |
  | 5 | `SwiGLU` | Stall lane | 50.5, 24 | above |
  | 6 | `residual` | Stall lane | 56, 73 | below |
  | 7 | `untied head` | Stall lane | 60.5, 42 | middle |
  | 8 | `loss` | Counter | 71, 26 | above |
  | 9 | `AdamW` | Counter | 77, 72 | below |
  | 10 | `sampling` | Counter | 81.5, 29 | above |
  | 11 | `KV cache` | Handcart yard | 90.5, 71 | below |
  | 12 | `scale` | Handcart yard | 94.5, 28 | above |

- **One reminder card:** directly under the map at 608px sits the chapter's single reminder card — one ruled index card (~430px wide, tilted −1°, two tape strips on its top edge, a mint corner tab lettered `reminder`). It is the only card on the page and its content swaps with the active hotspot: heading = the hotspot word label in bold mono; 2–3 body lines (exact strings below); footer in pencil `stall: {zone}`. The card carries the chapter's one `aria-live="polite"` region and announces `Reminder: {label}. {plain-text lines}` on every change. Default active hotspot (and reduced-motion static pose): `tokens & embedding`.
- **Reminder card contents (exact strings; heading in bold mono, lines in body font, formulas via `Py`, footer pencil):**
  1. **`tokens & embedding`** — `Qwen 2.5: 152,064 pieces; Tiny lab reads 256 raw byte ids.` · `x = emb[ids]: one 64-number row per id, shape (2, 5, 64) for B=2, T=5. Prompt "the lantern merchant opened the" is just byte ids in.` · `emb is 256 × 64 = 16,384 numbers; the untied lm_head is a second 16,384.` — footer `stall: gate sign`.
  2. **`norm & RoPE`** — `RMSNorm: x / √(mean(x²) + eps) * g, eps 1e-6; no mean centring. Gains g1, g2 per block plus final norm: 64 each, 128 per block.` · `RoPE: pair p at seat t turns by t * 1,000,000 ** (-2p / 64) radians.` · `131,072 seats: pair 0 at the last seat is 131,071.0 rad; pair 31 is 0.2018 rad.` — footer `stall: lantern row`.
  3. **`GQA`** — `4 query heads share 2 KV heads (group 2); 7B has 28 Q / 4 KV (group 7).` · `Scale 1/√16 = 1/4 on Tiny; 1/√128 ≈ 0.0884 on 7B.` — footer `stall: stall lane`.
  4. **`Q/K/V biases`** — `One learned bias on Q, K and V only: 64 + 32 + 32 = 128 per block; 256 total.` · `7B: 3,584 + 512 + 512 = 4,608 per layer, 129,024 over 28 layers.` · `Tiny Llama 125,248 → Tiny Qwen 125,504: exactly +256.` — footer `stall: stall lane`.
  5. **`SwiGLU`** — `silu(x @ Wg) * (x @ Wu), then @ Wd; no bias inside.` · `Hidden 176 on Tiny (33,792 numbers), 18,944 on 7B (203,685,888).` — footer `stall: stall lane`.
  6. **`residual`** — `x = x + attn(rmsnorm(x, g1)); x = x + swiglu(rmsnorm(x, g2)).` · `Two blocks on Tiny, 28 on 7B; one block is 46,336 numbers.` — footer `stall: stall lane`.
  7. **`untied head`** — `logits = rmsnorm(x, final) @ lm_head.T: (2, 5, 64) → (2, 5, 256).` · `Tiny 16,384 + 16,384; 7B lm_head 544,997,376, tied saves the same.` — footer `stall: stall lane`.
  8. **`loss`** — `Cross-entropy on " stall": p 0.448392, loss 0.802088, ppl 2.23.` · `dlogits = probs − onehot: −0.552 for " stall".` — footer `stall: counter`.
  9. **`AdamW`** — `Lab recipe: 700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999.` · `One step: w 0.50 → 0.3995. Run: loss 5.513595 → 0.075409; "the lantern merchant opened the stall."` — footer `stall: counter`.
  10. **`sampling`** — `T divides logits; top-k keeps k; top-p walks best-first and keeps the lantern that carries the mass past p, then renormalises.` · `First draw 0.636962 → " gate"; greedy → " stall". At T 0.70, top-p 0.90 keeps " stall", " gate", " ledger" at 0.613, 0.260, 0.127.` — footer `stall: counter`.
  11. **`KV cache`** — `K and V only: 2 × 28 layers × 4 KV heads × 128 × 2 bytes = 56 KiB/token.` · `448 MiB at 8,192 tokens; 7.0 GiB at 131,072; full MHA 28 heads 49 GiB.` · `Tiny fp32: 512 B/token, 32 KiB at 64.` — footer `stall: handcart yard`.
  12. **`scale`** — `Tiny 125,504 · 0.5B–72B share the recipe; 0.5B–3B are tied, 7B–72B untied.` · `7B 7,615,616,512 (15.23 GB / 14.19 GiB); 72B 72,706,203,648 (145.41 GB / 135.43 GiB), 9.55×.` — footer `stall: handcart yard`.
- **Pre-ticked `You built it` checklist:** a torn notebook slip (~165px wide at 608px, taped beside the reminder card on the right; below the card at narrower widths) headed `You built it` in the hand face with a double pencil underline and the pencil note `all stamped`. Ten static lines (`<ul>`/`<li>`, not buttons, not checkboxes), each preceded by a drawn mint SVG tick (`aria-hidden="true"`): (1) `Tiny Qwen: 125,504 params · 502,016 B fp32`; (2) `one layer: 12,416 attn + 33,792 SwiGLU + 128 norms = 46,336`; (3) `emb + untied lm_head: 16,384 + 16,384 · final norm 64`; (4) `prompt "the lantern merchant opened the" → (2, 5) ids`; (5) `ids (2, 5) → x (2, 5, 64) → q (2, 5, 4, 16) → logits (2, 5, 256)`; (6) `two blocks: 92,672 · Tiny total 125,504 · 7B total 7,615,616,512`; (7) `Q/K/V biases: 128 per block · 256 total · Tiny Llama +256`; (8) `canonical odds: " stall" 0.448 · loss 0.802 · ppl 2.23`; (9) `first draw 0.636962 → " gate" · greedy → " stall"`; (10) `7B: 56 KiB/token · 448 MiB at 8,192 · 7.0 GiB at 131,072 · 72B 145.41 GB`.
- **Initial pose & reduced-motion static pose (identical):** sheet unfolded; all twelve word-labelled lantern buttons visible inside their hotspot rings; active hotspot `tokens & embedding` with the pen-blue pointer line running from its lantern to the reminder card; card showing the `tokens & embedding` reminder; checklist fully ticked. No timers and no auto-anything; every fact is visible in this static pose.
- **Motion (no-preference only):** on changing the active hotspot the pointer line redraws 200ms (stroke-dashoffset), the new lantern's second ring draws 150ms, and the card lines fade in 120ms. Nothing loops; no fold or unfold animation.
- **Keyboard / tap:** DOM order: the twelve lantern buttons in table order, then the static reminder card and checklist (not focusable). Tab/Shift+Tab moves through the lanterns; Enter/Space sets the active hotspot; focus stays on the pressed lantern; the shared dashed pen-blue `:focus-visible` ring is never removed. Hover/focus only peeks; touch taps set the card. One `aria-live="polite"` region only (on the reminder card), so nothing is announced twice.

**Visual composition:**

One wide landscape paper sheet — a **three-panel fold-out night-market plan at closing time**, the chapter's only full-page poster and single container panel (a drawing sheet, not a box-in-a-box), about 608 × 420px at 608px, with two dashed pencil vertical fold lines at one-third and two-thirds of the width, small `fold` tabs at the top and bottom edges of each crease, a dog-eared bottom-right corner and two tape strips on the left edge. Panel 1 (0–33%) holds the `Gate sign` and `Lantern row` zones; panel 2 (33–67%) holds the `Stall lane`; panel 3 (67–100%) holds the `Counter` and `Handcart yard`. It is a **map of the lane** (slightly tilted plan view with rooflines folded back, not a straight elevation cutaway and not glassworks): dusk paper sky band at the top, the lane as a gently curving double-pencil road running left to right, stalls, awnings and lantern strings drawn in ink and pencil, warm yellow highlighter glow pools under lanterns, and a closing-time pencil hatch along the lane edges. Five zone captions in pencil caps sit along the bottom edge of the sheet: `Gate sign` · `Lantern row` · `Stall lane` · `Counter` · `Handcart yard`.

- **Zone 1 — `Gate sign` (left, 0–17%):** a bamboo entrance arch with a cloth sign reading `the lantern merchant`; a hanging board of 256 small tick marks labelled `256 byte ids`; a gate lantern inside a hotspot ring (`tokens & embedding`) beside a row of paper slips pulling from a tall table chest. A small red-pencil `start` arrow points along the lane.
- **Zone 2 — `Lantern row` (17–33%):** a sagging string line of paper lanterns over the lane with a hanging brass flame-trim collar and a swivel-hook pole pair with painted seat marks; one ringed lantern at mid-row (`norm & RoPE`).
- **Zone 3 — `Stall lane` (33–67%):** a long lane of **28 small stall roofs** (14 per side, counted by a tiny `28 stalls = 28 layers` pencil note); one stall near the middle has its roof folded open and lit, showing a cutaway interior: two stacked block shelves, brass weights labelled `bq bk bv` on three of the shelves, a small two-garland SwiGLU rack, and a rope loop for the residual adds; a small exit signboard with a separate second table (`untied head`). Ringed lanterns `GQA`, `Q/K/V biases`, `SwiGLU`, `residual` and `untied head` sit along this stretch.
- **Zone 4 — `Counter` (67–86%):** the stall counter with six small odds lanterns along its edge, a price tag hanging above (`loss`), two small hanging chalk ledgers (`AdamW`), and a wind vane with a draw dial (`sampling`).
- **Zone 5 — `Handcart yard` (86–100%):** two parked bamboo handcarts labelled `K` and `V` stacked with flat crates (`KV cache`) beside a small beam of hanging scales (`scale`).
- **Pencil margin notes on the plan:** `from gate to handcart yard` (5 words) beside the top-left tape; `word labels, no numbers` (4 words) near the bottom-right `fold` tab; `closing time` (2 words) in the top-right corner. Hotspot labels are real HTML text on paper chips; at 608px every label chip clears its same-band neighbours by at least 16px and every ring sits ≥44px across.
- **480px:** the plan stays one continuous folded sheet scaled to the container (~480 × 332px, viewBox preserved); hotspot buttons keep ≥44px hit areas and their rings; label chips drop to 10px mono and wrap to two short lines where needed (`tokens & embedding` on two lines); reminder card full width beneath; checklist slip full width below the card. No overlap, no horizontal scroll.
- **350px:** the plan **turns its route vertical** — five stacked zone panels in route order (`Gate sign`, `Lantern row`, `Stall lane`, `Counter`, `Handcart yard`), each a short landscape strip of the same map art (SVG viewBox slices) with its word-labelled lantern buttons as a wrapped two-column grid directly under the strip (gate 1, lantern row 1, stall lane 5 in a 2-column grid, counter 3 in a 2-column grid, handcart yard 2), each ≥44px tall with ≥8px gaps and its drawn ring. Reminder card full width; checklist below. No horizontal scroll.
- **280px:** same five stacked zone panels; each zone's lantern buttons become full-width rows (≥44px tall: ring and lantern glyph at left, label beside it, the active row showing a word tag `open` beside its ring); reminder card full width with lines wrapped; checklist lines wrap with ticks at the left; fold tabs dropped; every value and label visible.

**Check:** None — finale. No quiz, no options, no nudges, no retry state and no feedback node. The only self-check is the pre-ticked `You built it` checklist (static `<ul>`, ten drawn mint ticks, never interactive). The single `aria-live="polite"` region belongs to the reminder card.

**Numbers:** From BRIEF § Canon: Tiny Qwen and Qwen 2.5, the family table, `TINY`, `QWEN25_7B`, `QWEN25_72B`, `QWEN25_FAMILY`, `KV` in `data.ts`, and the tested `6.3_one_page.py` output, re-verified with Python 3.13 + NumPy 2.3.1. Tiny: `125,504` params; layer `46,336 = attn 12,416 + SwiGLU 33,792 + norms 128`; two blocks `92,672`; embedding `16,384`; untied lm_head `16,384`; final norm `64`; fp32 `502,016 B = 490.25 KiB`; biases `128` per block, `256` total; Tiny Llama `125,248`; `+256`; KV fp32 `512 B/token`, `32 KiB` at 64. Prompt shapes: `ids (2, 5) → x (2, 5, 64) → q (2, 5, 4, 16) → logits (2, 5, 256)`. 7B: `7,615,616,512` params; lm_head `544,997,376`; `4,608` biases per layer; `129,024` total; `56 KiB/token`; `448 MiB` at 8,192; `7.0 GiB` at 131,072; full MHA `49 GiB`; `15.23 GB / 14.19 GiB`. 72B: `72,706,203,648` params; `145.41 GB / 135.43 GiB`; ratio `9.55×`. RoPE: θ `1,000,000`; last-seat pair 0 `131,071.0 rad`; pair 31 `0.2018 rad`; context `131,072` seats. RMSNorm eps `1e-6`. Canonical odds/loss/ppl and grad from BRIEF § One canonical next-token distribution. Lab recipe (700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999), one-step `0.3995`, run `5.513595 → 0.075409`, sample `the lantern merchant opened the stall.` — BRIEF § Lab training recipe and Lab JSON contract (quoted only as recap; 6.3 does not import `tinyRun.json`). Sampling values from the 6.0 snippet and BRIEF § Verified anchors — Sampling: first draw 0.636962 → `" gate"`; greedy → `" stall"`; at T 0.70, top-p 0.90 keeps `[0, 1, 2]` at `0.613, 0.260, 0.127`. All 12 reminder-card sets and 10 checklist lines above trace to these numbers; no new digits are introduced.

**Hand-drawn details:** (1) A red-pencil route arrow with small ticks running from the `start` mark at the gate, past the 28 stall roofs, to the handcart yard; a pencil circle around the one lit stall with the label `one stall = one layer`. (2) The open stall interior shows two stacked block shelves, three brass weights lettered `bq bk bv` on Q/K/V shelves only, two small garlands with a dimmer notch, and a rope loop labelled `+ x` twice for the two residual adds. (3) At the counter, the six odds lanterns carry a pen-blue cumulative bracket with `0.448392` and `0.694475` ticks and a small `draw 0.636962` tag on the second lantern. (4) At the handcart yard, a pencil tag on each cart reads `K 28 KiB` and `V 28 KiB` with a joining bracket `56 KiB/token`, and a tiny `9.55×` arrow points from the scale beam back toward the stall lane.

**Avoid:** No numbered rings, banded horizontal poster, board-game track or red strip; no lighthouse, mirrored door, signal box, or glassworks cutaway/elevation with dunes, furnaces, lehrs or lenses (GPT-2 6.3, Llama 3 6.3, BERT 6.3, Mixtral 6.3, Gemma 6.3). 6.3 is a three-panel fold-out **night-market lane plan** at closing time with twelve word-labelled paper-lantern hotspots inside drawn hotspot rings; the lane runs through a gate arch, a lantern string, 28 stall roofs, a counter and a handcart yard, drawn as a plan-like map with roof lines folded back, not a straight industrial elevation. Do not reuse the trace of 4.3's counter checkout as the centrepiece — 4.3 is a forward-pass step-through; 6.3 is a static fold-out plan. No quiz, no check chrome, no live region other than the reminder card, no numbered hotspots, no emoji or tick glyphs in copy (ticks are drawn SVG paths). No backtick glyphs in rendered copy. No extra Qwen facts beyond the brief.

**Implementation hints:** Builder file `src/qwen/chapters/lesson6/Ch6_3OnePage.tsx` (+ `lesson6/parts.tsx`, `lesson6/lesson.css`, `.qw6-` prefix). Imports from data: `PROMPT`, `CANONICAL`, `TINY`, `QWEN25_7B`, `QWEN25_72B`, `QWEN25_FAMILY`, `KV`, `fmt`; UI: `CodeBlock`, `Py`, `MarginNote`; seeded rough helpers; `usePrefersReducedMotion` only if transitions are done in JS. `parts.tsx` constants: `HOTSPOTS` (12 entries `{id, label, zone, x, y, band}` in table order), `REMINDERS` (heading, lines[], footer), `CHECKLIST` (10 strings). State: `active` (default `"tokens & embedding"`), nothing else; no quiz state. Plan drawn as one inline SVG (viewBox e.g. `0 0 608 420`) with seeded rough paths for the lane, gate arch, lantern strings, 28 stall roofs, open stall, counter, handcart yard and the two fold creases at one-third and two-thirds; hotspot buttons are real HTML `<button>` elements absolutely positioned by percentage over the SVG (at 608px) or rendered as grids/rows inside the stacked zone panels at ≤350px (keep the same DOM order; never hide a hotspot). Each hotspot button draws its paper lantern inside a pencil hotspot ring (≥44px) so the ring itself is the pressable target. Reminder card is the only card; checklist is static `<ul>` with drawn mint SVG ticks (`aria-hidden`). One `aria-live="polite"` node on the reminder card; announce `Reminder: {label}. {plain lines}` on change only (not on first mount if preferred; include the full default text in the card body). Pointer line: SVG path from the active hotspot anchor to the card's top edge; redraw with stroke-dashoffset inside `@media (prefers-reduced-motion: no-preference)` only, keyframes `qw6-13-*`; static pose shows the complete default line. Root `container-type: inline-size`; container queries at 480 / 350 / 280 as in Visual composition; no horizontal scroll at any width. `CodeBlock` gets the exact `6.3_one_page.py` code, `label="6.3_one_page.py"`, output = the three lines above. Do not import `tinyRun.json`.
