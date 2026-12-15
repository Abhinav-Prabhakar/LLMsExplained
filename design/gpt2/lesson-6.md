# Lesson 6 — Generate, then scale up  (tab: "Generate")

**Promise:** Turn GPT-2's logits into text you chose on purpose, make generation cheap with a cache, dial the knobs until they are the real 124M GPT-2, and keep the whole machine on one fold-out page.

**Story:** You have a model that outputs logits; now you learn to use it. First you pick a token from the distribution instead of always taking the winner (6.0), because a model that never draws from the tail writes like a metronome. Then you fix the obvious waste in generation — re-reading the whole prefix at every step — with a KV cache (6.1). With sampling and caching in hand, the only thing between your Tiny GPT-2 and the real thing is scale, so you turn four dials and a vocabulary lever until the counter reads 124,439,808 (6.2). Finally you fold the whole machine — forward pass, training strip, and six sentences — onto one poster you can keep (6.3).

**Visual world:** "The back room of the field notebook." Four workbenches on the same paper-and-ink desk, never the same composition twice: (6.0) a raffle counter with six upright ticket stubs on a wire, a cumulative ticket strip and a printed ticket slip; (6.1) a serving hatch with two reading lanes, brass odometer counters and a two-shelf K/V card tray; (6.2) a radio bench with four rotary pointer dials in a row, a knife-switch vocabulary lever, a taped target card, brass preset tags and a curling receipt tape; (6.3) a fold-out field-guide poster taped at the corners, creased into panels, with a red-pencil `TRAIN IT` margin strip and pencil-ringed hotspots. Palette stays the notebook's (`paper #FBF7EE`, `paper-2 #F4EEE0`, `ink #23201C`, `pencil #6E675E`, `pen-blue #2F5D8C`, `marker-red #C8462F`, `highlight #F6D64A`, `mint #BFE3C6`). Roles recur: yellow highlight = what won or matched; pen-blue = keys, cache cards, arrows; marker-red = cuts, the no-cache lane, the margin strip; mint = confirmed ticks and stamps. No emoji; no box-inside-box.

**Code thread:** Lesson files under `src/gpt2/` (new course code; snippets live in `src/gpt2/snippets/` or the lesson folder):
- `sampling.py` → `next_token(logits, rng, temperature, top_k, top_p)`: temperature → top-k → top-p → renormalize → seeded draw.
- `kv_cache.py` → `cached_step(x, layers, cache)`: one new token against per-layer `(K, V)` trays.
- `gpt2_params.py` → `CONFIGS`, `count_params(vocab, ctx, n, n_layer)`: single source of truth for every parameter count in 6.2 and 6.3.
- `recap.py` → `gpt2(ids)`: ten numbered steps of the whole forward pass plus one sampled token.

Names carried forward from Lessons 2–5 stay exact: `wte, wpe, c_attn, c_proj, c_fc, ln_1, ln_2, ln_f`; shapes `ids (B, T)`, `x (B, T, C)`, `q/k/v (B, T, C)`, `scores (B, nh, T, T)`, `logits (B, T, vocab)`. The canonical six-candidate distribution (`"the cat sat on the"`, logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`) is reused verbatim in 6.0 and 6.3; the seed-7 uniform stream is the single source of every draw shown in 6.0.

**Real result by the end:** A tested NumPy sampler with temperature, top-k, top-p and a seeded draw; a cached single-token decode step; a live config bench that lands exactly on GPT-2 small (12 layers, 12 heads, 768 wide, 1,024 context, 50,257 vocab → 124,439,808 parameters, 474.7 MiB in float32); and a fold-out poster of the whole machine that reads on its own and fits a screenshot.

---

## 6.0 — Sampling · "Pick a token, not always the top one."

- **Intro (one line, shown under the title):** `A language model doesn't hand you one word. It hands you a raffle.`
- **Why this, now:** The model has finished its one job — producing a `logits` row for the next token. Taking the top row every time gives the same flat completion forever; before generation can be useful (6.1) or full-size (6.2), it has to be a real draw.
- **Main visual:** **The raffle counter** — an open-paper scene, no frame, ~560px tall at 608px, in four bands.
  - *Prompt strip (top-left):* a torn paper strip hand-lettered `the cat sat on the`, with a pencil arrow curving down to the ticket rail labelled `next token?`.
  - *Ticket rail (center, full 608px, ~250px tall):* six upright paper ticket stubs on a pencil wire, 56px wide, 14px gaps, left→right in rank order (they are already sorted best→worst): `" mat"`, `" rug"`, `" floor"`, `" sofa"`, `" bed"`, `" moon"`. Stub height = `12px + 168px × q_i` (max 180px for q = 1). Each kept stub shows a dotted perforated top edge, the token in hand font (24px) at the top, its renormalized chance in 28px numerals below (`42.8%`), and a tiny rank numeral 1–6 in the corner. Kept tickets are solid ink on `paper-2` with a pen-blue foot line. A cut ticket folds down to a 14px dashed-outline stub with a red-pencil scissor nick, the word `cut` under it, and its label struck through in pencil; it has no height and can never win. Pencil height arrow at the rail's right edge: `height = chance after renorm`.
  - *Cumulative ticket strip (directly under the rail, full width, 40px):* one long strip divided into segments proportional to the renormalized `q`; scale labels `0` and `1` at the ends; boundary values printed small beneath each kept edge (`0.428`, `0.663`, `0.821`, `0.916`, `0.974`, `1.000` at defaults); the strip label sits left: `cumulative strip (0 → 1)`. A red-pencil marker flag rides on top, labelled `u = 0.6251` (last draw), and stops inside the winning segment, which receives a yellow highlighter swipe.
  - *Control row (two columns, 300px | 276px, 24px gutter):* left column = three stacked sliders (Temperature 0.0–2.0 step 0.1; Top-k 1–6 step 1; Top-p 0.10–1.00 step 0.05). Each has a hand-lettered label, a live value at the label's right (`1.0`, `all 6`, `off`), tick marks at both ends, and small `−` / `+` steppers beside the label. Right column = the `Draw a token` doodle button (48px tall, small ticket-drum doodle at its left), an underlined `Reset` text button, and the **ticket slip** below: a torn receipt that starts ~72px tall and grows as lines print: `ticket slip` header, `DRAW 1 · u = 0.6251`, `→ " rug" (0.428 – 0.663)`, then two standing comparison rows `greedy → " mat"` and `sampled → " rug"`. Under the rail, left, a permanent pencil note: `greedy pick: " mat" (same every time)`.
  - *Nudges:* one pencil caption at a time under the ticket strip (strings in Interaction); otherwise none.
  - **350px:** rail tickets 40px wide, 6px gaps, max height 120px; chances print as whole percents (43%, 23%, 16%, 10%, 6%, 3%); only kept boundary values print under the strip; marker flag still labelled. Controls become one column: three sliders full width (44px touch track), `Draw a token` full width (48px), ticket slip below; the margin dare moves under the slip. Arrow notes shorten to `height = chance` and `cut before the draw`.
  - **280px:** tickets 34px wide, 3px gaps, max height 104px, token labels 15px, `%` 13px; Top-k/Top-p value reads wrap beneath their labels; slip lines wrap to two lines each; no horizontal scroll.
  - **Animates (no-preference only):** slider change → stub heights and strip segments ease 160ms, cut stubs fold 160ms; Draw → marker flag glides along the strip to u in 420ms `cubic-bezier(0.2, 0.7, 0.2, 1)`, the winning stub lifts 4px with a highlighter swipe, slip lines print with 80ms stagger. No ambient loop.
  - **Static reduced-motion pose:** defaults loaded and draw 1 printed: T = 1.0, k = 6, p = 1.00, stubs at 42.8 / 23.5 / 15.7 / 9.6 / 5.8 / 2.6%, marker flag resting at u = 0.6251 inside `" rug"`, slip reading `DRAW 1 · u = 0.6251 → " rug"`, comparison rows `greedy → " mat"` / `sampled → " rug"`. Slider changes and draws update every value instantly, with no glide, fold, lift or stagger.

- **Interaction:**
  - **State:** `T` (0.0–2.0, default 1.0), `k` (1–6, default 6), `p` (0.10–1.00, default 1.00), `drawIndex` (starts at 1 = initial pose already drawn; each press consumes the next stream value; after 12 the button disables), `markerU` = U[drawIndex − 1].
  - **Computation, in this order:** if `T === 0` → greedy: `q` is one-hot on the argmax (`" mat"`), all others cut, skip the rest. Else `p1 = softmax(logits / T)`; rank order is fixed `best → worst`; top-k keeps ranks `< k`; top-p (only if `p < 1`) computes `cum = cumsum(p1 × keep)` and keeps the smallest prefix whose `cum ≥ p − 1e-9`, always keeping the crossing ticket and at least one ticket; then `q = kept p1 / sum(kept p1)`. The line under the rail beside the strip reads `kept 4 of 6 · mass 0.916 → 1.000`.
  - **Controls:**
    - Three native range sliders with 44px tracks; Arrow keys step by the step size, Home/End jump to min/max. `−` / `+` buttons flank each label for one-step nudges (T ±0.1, k ±1, p ±0.05) and are keyboard-reachable.
    - `Draw a token` (Enter/Space or tap): reads `u = SEED_U[drawIndex − 1]`; picks the first token whose cumulative `q` exceeds `u`; prints slip lines; increments `drawIndex`. At `drawIndex = 12` the button disables and reads `drum empty — reset`. Tapping a ticket stub is a shortcut for the same handler.
    - `Reset`: returns to the initial state (defaults + draw 1 at u = 0.6251, `drawIndex = 1`).
  - **Transitions:** moving any slider does not advance the draw; the marker stays at the last `u` on the re-divided strip, so the same draw can be read against new tickets (e.g., at u = 0.6251: `" rug"` at T = 1.0, `" mat"` at T = 0.5, `" floor"` at T = 1.5). The top ticket's label is always circled in pencil as the greedy pick, so greedy vs sampled is visible on the drawing and on the slip at every moment.
  - **Exact nudges (pencil caption, one at a time, priority top→bottom):**
    1. `T = 0`: `T = 0: one ticket keeps everything. That's greedy.`
    2. `k = 1` (and T > 0): `top-k 1 is greedy in disguise.`
    3. `T = 2.0` (slider maximum): `T = 2.0: the long shots grow — " moon" is up to 7.2%.`
    4. top-p or top-k leaves only `" mat"`: `Only " mat" fits: on its own it is already {p_mat}%.` (the percentage is computed live so it stays true at any temperature; 42.8% at T = 1.0).
    5. `p = 0.85` at `T = 1.0`: `Kept 4 of 6: three tickets reach 0.821; sofa pushes past 0.85 (0.916).`
    6. `p = 0.85` at `T = 0.5`: `At T = 0.5, top-p 0.85 keeps just two tickets: 0.663, then 0.863.`
    7. `k = 4` at `T = 1.0`: `Top-k 4 and top-p 0.85 keep the same four tickets here: 0.467, 0.256, 0.172, 0.104.`
  - **Slip lines after each draw (exact format):** line 1 `DRAW {n} · u = {u to 4 dp}`; line 2 `→ "{token}" ({lo} – {hi})` where lo/hi are the cumulative bounds to 3 dp; rows `greedy → " mat"` and `sampled → "{token}"`. When the sampled token equals greedy (always at T = 0, top-k 1, or a lucky draw at u < 0.4281), a small mint stamp `same as greedy` prints at the slip's foot.
  - **Keyboard:** Tab order = Temperature slider → its −/+ buttons → Top-k slider → its −/+ → Top-p slider → its −/+ → Draw → Reset → the dare's token buttons. Visible focus = 2.5px dashed pen-blue outline on every control. After activating Draw, focus stays on Draw; the slip and nudge share one `aria-live="polite"` region so the result is read once.
  - **Tap:** all buttons and sliders ≥ 44px tall; steppers are 44×44px; no hover-only information; hovering the strip shows `u` only as a tooltip duplicate of the visible label.

- **Copy:**
  - Heading: `Pick a token, not always the top one.`
  - Intro: `A language model doesn't hand you one word. It hands you a raffle.`
  - Paragraph above the rail: `Always taking the top bar sounds safe, until every prompt ends the same sensible way. Sampling lets the long shots win sometimes — on purpose.`
  - Paragraph under the rail (above controls): `Temperature reshapes the bars. Top-k and top-p tear up tickets before the draw. Whatever survives is renormalized: its chances stretch back to fill 1.`
  - Arrow notes and labels: `the cat sat on the` → `next token?`; `height = chance after renorm`; `← sharper · flatter →`; `keep the k best`; `smallest pile reaching p`; `cumulative strip (0 → 1)`; `Temperature`, `Top-k`, `Top-p`; values `1.0`, `all 6`, `off`, `0.0`; readout `kept 4 of 6 · mass 0.916 → 1.000`; buttons `Draw a token`, `Reset`; slip labels `ticket slip`, `DRAW 1 · u = 0.6251`, `→ " rug" (0.428 – 0.663)`, `greedy → " mat"`, `sampled → " rug"`, `same as greedy`, `cut`, `drum empty — reset`; note `greedy pick: " mat" (same every time)`.
  - Nudges: the seven exact strings listed under Interaction.
  - Caption/bridge: `Six logits, three knobs, one draw. Next: producing those logits without re-reading the page.`
  - *(Prose count: 6 + 13 + 25 + 24 + 15 = 83 words, excluding labels, arrow notes and feedback strings.)*

- **Check yourself:** Format: **margin dare** — an inline simulation check written in the right margin beside the Temperature slider at 608px (pencil arrow pointing at the T slider), or directly under the ticket slip at 350/280px. No card, no border.
  - Prompt (handwritten): `Dare: what if Temperature hits 0? Who wins every draw?`
  - Choices: the six token words as pencil-underlined inline buttons: `" mat"` · `" rug"` · `" floor"` · `" sofa"` · `" bed"` · `" moon"`.
  - On `" mat"`: mint underline + highlighter swipe; reveal beneath: `" mat" — yes. At T = 0 the top bar takes all the mass: 100%, every draw. That's greedy.`
  - On any other token: the Temperature slider glides to 0 (snaps under reduced motion), the rail visibly collapses to `" mat"` at 100% with the other five cut, and the reveal reads: `Watch the tickets: at T = 0 every bar but " mat" folds to nothing. That's greedy. Try again.` The learner can then tap `" mat"`, slide T back up and keep exploring; no wrong state is stored.

- **Python snippet:** `sampling.py` — tested with `python3` (NumPy 2.5.4).

```python
# sampling.py — temperature, then top-k, then top-p, then one seeded draw
import numpy as np

tokens = [" mat", " rug", " floor", " sofa", " bed", " moon"]
logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # (6,)

def next_token(logits, rng, temperature=1.0, top_k=None, top_p=None):
    p = np.exp((logits - logits.max()) / temperature)
    p /= p.sum()                                    # (6,) after temperature
    order = np.argsort(-p, kind="stable")
    keep = np.ones(len(p), dtype=bool)
    if top_k is not None:
        keep[order[top_k:]] = False                 # drop all but the k best
    if top_p is not None:
        cum = np.cumsum(p * keep)
        keep &= cum <= top_p + 1e-12
        keep[order[np.argmax(cum >= top_p)]] = True # keep the crossing ticket
    q = np.where(keep, p, 0.0)
    q /= q.sum()                                    # (6,) renormalized tail
    u = rng.random()                                # one number from the drum
    i = int(np.searchsorted(np.cumsum(q), u))       # walk the ticket strip
    return tokens[i], q, u

rng = np.random.default_rng(7)
for name, kw in [("plain", {}), ("T=0.5", {"temperature": 0.5}),
                 ("top-k=3", {"top_k": 3}), ("top-p=0.85", {"top_p": 0.85})]:
    tok, q, u = next_token(logits, rng, **kw)
    print(f"{name:10s} u={u:.4f} -> {tok!r:8s} q={np.round(q, 3)}")
```

  - Expected output (verified):
    ```
    plain      u=0.6251 -> ' rug'   q=[0.428 0.235 0.157 0.096 0.058 0.026]
    T=0.5      u=0.8972 -> ' floor' q=[0.663 0.2   0.09  0.033 0.012 0.002]
    top-k=3    u=0.7757 -> ' rug'   q=[0.522 0.286 0.192 0.    0.    0.   ]
    top-p=0.85 u=0.2252 -> ' mat'   q=[0.467 0.256 0.172 0.104 0.    0.   ]
    ```
  - Point at: `keep[order[np.argmax(cum >= top_p)]] = True` — top-p keeps the smallest pile whose total reaches p, *including* the ticket that crosses p; and `np.searchsorted(np.cumsum(q), u)` — one uniform number walked along the cumulative strip (same distribution as `rng.choice(6, p=q)`, which draws through a different RNG call). Greedy is `int(np.argmax(logits))` → `0` (`" mat"`), identical to `top_k=1`.

- **Numbers:** verified with `python3` + NumPy 2.5.4.
  - Canonical inputs: tokens `[" mat", " rug", " floor", " sofa", " bed", " moon"]`; logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`. At T = 1, uncut: `[0.428088, 0.234940, 0.157485, 0.095519, 0.057935, 0.026032]` = `[42.81%, 23.49%, 15.75%, 9.55%, 5.79%, 2.60%]`.
  - Renormalized probabilities `q` at key settings (order: mat, rug, floor, sofa, bed, moon):

    | Setting | Kept | q (mat, rug, floor, sofa, bed, moon) | Kept mass before renorm |
    | --- | --- | --- | --- |
    | Greedy (T = 0, or top-k = 1) | mat | 1.0000, 0, 0, 0, 0, 0 | — |
    | T = 0.5, no cut | all 6 | 0.6630, 0.1997, 0.0897, 0.0330, 0.0121, 0.0025 | 1 |
    | T = 1.0, no cut (default) | all 6 | 0.4281, 0.2349, 0.1575, 0.0955, 0.0579, 0.0260 | 1 |
    | T = 1.5, no cut | all 6 | 0.3367, 0.2257, 0.1729, 0.1239, 0.0888, 0.0521 | 1 |
    | T = 2.0, no cut | all 6 | 0.2912, 0.2157, 0.1766, 0.1375, 0.1071, 0.0718 | 1 |
    | T = 1.0, top-k = 3 | mat, rug, floor | 0.5217, 0.2863, 0.1919, 0, 0, 0 | 0.8205 |
    | T = 1.0, top-k = 4 | mat, rug, floor, sofa | 0.4673, 0.2565, 0.1719, 0.1043, 0, 0 | 0.9160 |
    | T = 1.0, top-k = 5 | mat … bed | 0.4395, 0.2412, 0.1617, 0.0981, 0.0595, 0 | 0.9740 |
    | T = 1.0, top-p = 0.85 | mat, rug, floor, sofa | 0.4673, 0.2565, 0.1719, 0.1043, 0, 0 | 0.9160 |
    | T = 0.5, top-k = 3 | mat, rug, floor | 0.6961, 0.2097, 0.0942, 0, 0, 0 | 0.9524 |
    | T = 0.5, top-p = 0.85 | mat, rug | 0.7685, 0.2315, 0, 0, 0, 0 | 0.8627 |
    | T = 1.5, top-k = 3 | mat, rug, floor | 0.4579, 0.3070, 0.2351, 0, 0, 0 | 0.7353 |
    | T = 1.5, top-p = 0.85 | mat, rug, floor, sofa | 0.3919, 0.2627, 0.2012, 0.1442, 0, 0 | 0.8592 |
    | T = 2.0, top-p = 0.85 | mat … bed | 0.3137, 0.2324, 0.1903, 0.1482, 0.1154, 0 | 0.9282 |

  - Percentages for the non-default rows (for tooltips/aria): T = 0.5 → 66.30, 19.97, 8.97, 3.30, 1.21, 0.25; T = 1.5 → 33.67, 22.57, 17.29, 12.39, 8.88, 5.21; T = 2.0 → 29.12, 21.57, 17.66, 13.75, 10.71, 7.18; T = 0.1 → 99.75, 0.25, 0.00, 0.00, 0.00, 0.00. Note `top-k = 4` and `top-p = 0.85` coincide at T = 1.0 (both keep four tickets with identical q); at T = 1.5, top-p 0.85 keeps four while top-k 3 keeps three — good contrast to mention in the build notes, not required in copy.
  - Top-p cutoffs at every reachable slider value (step 0.05; p = 1.00 = no cut), verified by `cumsum`:
    - T = 1.0: 0.10–0.40 → 1 kept; 0.45–0.65 → 2; 0.70–0.80 → 3; 0.85–0.90 → 4; 0.95 → 5; 1.00 → 6. (Cumulative edges: 0.4281, 0.6630, 0.8205, 0.9160, 0.9740, 1.0000.)
    - T = 0.5: 0.10–0.65 → 1; 0.70–0.85 → 2; 0.90–0.95 → 3; 1.00 → 6. (Edges: 0.6630, 0.8627, 0.9524, 0.9854, 0.9975, 1.0000.)
    - T = 1.5: 0.10–0.30 → 1; 0.35–0.55 → 2; 0.60–0.70 → 3; 0.75–0.85 → 4; 0.90 → 5; 0.95–1.00 → 6. (Edges: 0.3367, 0.5624, 0.7353, 0.8592, 0.9479, 1.0000.)
    - T = 2.0: 0.10–0.25 → 1; 0.30–0.50 → 2; 0.55–0.65 → 3; 0.70–0.80 → 4; 0.85–0.90 → 5; 0.95–1.00 → 6. (Edges: 0.2912, 0.5069, 0.6835, 0.8211, 0.9282, 1.0000.)
  - Seed-7 uniform stream (`np.random.default_rng(7).random(12)`, rounded to 6 dp; hardcode these 12 values in the UI): `[0.625095, 0.897214, 0.775686, 0.225207, 0.300166, 0.873553, 0.005265, 0.821228, 0.797069, 0.467935, 0.303032, 0.278426]`.
  - Draw log (reset, then press Draw four times; verified against the uniform stream and the rounded stream gives identical picks):

    | Setting | D1 u = 0.6251 | D2 u = 0.8972 | D3 u = 0.7757 | D4 u = 0.2252 |
    | --- | --- | --- | --- | --- |
    | T = 1.0, k = 6, p = 1.00 | rug (0.428–0.663) | sofa (0.821–0.916) | floor (0.663–0.821) | mat (0–0.428) |
    | T = 0.5 | mat (0–0.663) | floor (0.863–0.952) | rug (0.663–0.863) | mat (0–0.663) |
    | T = 1.5 | floor (0.562–0.735) | bed (0.859–0.948) | sofa (0.735–0.859) | mat (0–0.337) |
    | T = 1.0, top-k = 3 | rug (0.522–0.808) | floor (0.808–1.0) | rug (0.522–0.808) | mat (0–0.522) |
    | T = 1.0, top-p = 0.85 | rug (0.467–0.724) | sofa (0.896–1.0) | floor (0.724–0.896) | mat (0–0.467) |
    | T = 0.5, top-k = 3 | mat (0–0.696) | rug (0.696–0.906) | rug (0.696–0.906) | mat (0–0.696) |
    | T = 0.5, top-p = 0.85 | mat (0–0.769) | rug (0.769–1.0) | rug (0.769–1.0) | mat (0–0.769) |
    | T = 1.5, top-p = 0.85 | rug (0.392–0.655) | sofa (0.856–1.0) | floor (0.655–0.856) | mat (0–0.392) |
    | T = 0 (greedy) | mat | mat | mat | mat |

  - Check-yourself values: at T = 0, `q = [1, 0, 0, 0, 0, 0]` (`" mat"` 100%).

- **Hand-drawn details:**
  1. A red-pencil **ticket spike** at the left of the rail, labelled `cut before the draw`, holding the torn stubs that top-k/top-p removed — cut tickets leave the rail but stay visible as a physical pile, so `kept 4 of 6` can be counted at a glance.
  2. At top-p = 0.85, T = 1.0, a pencil curly brace brackets the `" sofa"` segment boundary with the note `crosses 0.85 → stays` — teaching the crossing-ticket rule on the drawing itself.
  3. The **marker flag** on the strip is drawn as a small torn tag with a ticket-punch hole and the draw number written inside (`#2`), so successive draws read as a raffle log, not an abstract cursor.
  4. A pencil circle is always drawn around the top ticket's label with a short note `greedy pick`; the sampled winner is underlined in red on the slip. The greedy-vs-sampled contrast lives on the paper, never in a panel.

- **Avoid:**
  - Do not re-teach softmax (5.0 did); name it once and move on. No `exp` formulas on the page — the snippet carries them.
  - Do not show pre-renormalization probabilities on the rail. After top-k = 3 at T = 1, `" mat"` is `52.2%`, not `42.8%`; the raw kept mass (`0.820`) appears only in the `kept … mass` line.
  - Do not imply top-p keeps a fixed number of tickets, or that a cut ticket retains any chance.
  - Do not mark cut vs kept with colour alone (dashed stub + `cut` word + struck label, plus height).
  - Do not loop or bounce the drum; no `T = 0` division by zero in code (branch to greedy before dividing).
  - Do not use a bordered quiz card for the dare; no folder tabs, no QuizCard look from Book 01.

- **Implementation hints:**
  - Pure helpers in `src/gpt2/sampling.ts`: `softmaxT(logits, T)`, `applyTopK(p, k, order)`, `applyTopP(p, keep, order, pKeep)`, `renormalize(p, keep)`, `drawFrom(q, u)`; unit tests pin the whole Numbers table, especially boundary pairs (0.42/0.43, 0.82/0.83 at T = 1; 0.66/0.70 at T = 0.5) and the seed-7 draw log.
  - Constants: `TOKENS`, `LOGITS`, `SEED_U` (12 numbers above). `drawIndex` starts at 1; `Reset` restores defaults + draw 1. Guard top-p `cum >= p − 1e-9`; ignore top-p when `p === 1.00` (treat as no cut).
  - Components: `TicketRail` (one SVG for stubs/wire/labels, or SVG bars + HTML labels), `CumulativeStrip` (SVG segments + flag), `TicketSlip` (HTML), shared kit `Slider` for the three native ranges, small `Stepper` buttons. No new panel container; the scene sits directly on the page paper.
  - Formatting: 1-decimal percent at ≥ 560px, integer percent below; aria labels always include the 1-decimal value. Round stub heights from `q`; enforce `min-height: 12px` for kept tickets so labels never collide.
  - Motion: gate all transitions in `@media (prefers-reduced-motion: no-preference)`; use the existing `useReducedMotion` hook for the flag glide (skip to final position under reduced motion).
  - First paint must already show the complete static pose (draw 1) so a screenshot reads as a full story.

---

## 6.1 — KV cache · "Don't read the whole page again."

- **Intro (one line, shown under the title):** `The model already read the page. A cache stops it reading it again.`
- **Why this, now:** You can now draw a token, but generating even ten tokens the naive way re-reads the whole line at every step: 55 token-passes for 10 tokens. Keys and values never change once computed, so hiding them on a tray is exact, small, and the first place where "bigger model" shows up as memory.
- **Main visual:** **The serving hatch** — an open-paper counter scene, ~540px tall at 608px.
  - *Sentence shelf (top):* ten numbered slots on a pencil shelf, 52px wide each. Slot 1 is the prompt `The` (always visible); tokens are written in as steps run: `The · cat · sat · on · the · mat · by · the · door · .`. Above the shelf a small hand label: `Step t: read token t → predict token t+1`. Unreached slots are pencil blanks (`2 … 10`).
  - *The block silhouette (middle-left):* a hand-sketched rounded rectangle (a drawing of the model, not a UI panel) labelled `blocks ×2`, shared by both lanes.
  - *Lane A — top, marker-red, `Whole page again — no cache`:* at step t, a row of t ghost slips (carbon copies of the first t tokens, each scribbled `again`) slides into the block; at step 10 they are a fanned stack of ten. On exit, a brass odometer counter labelled `token-passes · no cache` turns to the running total (step 1→10: 1, 3, 6, 10, 15, 21, 28, 36, 45, 55), with a small flip tag above it showing this step's cost (`+4 this step`). Arrow note on the lane: `read 1, 2, 3 … t tokens`.
  - *Lane B — bottom, pen-blue, `Cached — read each token once`:* at step t, one slip enters the block; two cards per layer drop out to the K/V tray at the right (K in pen-blue, V in marker-red, each card edge stamped `t·K·L0`, `t·V·L0`, `t·K·L1`, `t·V·L1`). Counter `token-passes · cached` climbs 1→10 with flip tag `+1 this step`. Arrow note: `one K + one V per layer, kept`.
  - *K/V tray (right column, ~150px wide, with the context ruler along its outer edge):* a wooden two-shelf tray drawn directly on the paper, shelves labelled `layer 0` (top) and `layer 1` (bottom); each shelf holds one K card and one V card edge per token, so after step t each shelf shows 2t cards (t = 10 → 20 per shelf, 40 total). Under the tray: `stored: 2,560 numbers (10 KiB)` and the per-step increment `+256 numbers (1 KiB)`. Pencil note on the tray's rim: `K and V never change once written`.
  - *Context ruler (outer edge of the right column, vertical, 18px wide × 300px tall):* ticks at 0, 256, 512, 768, 1,024; a yellow highlighter bracket fills 0 → 10, labelled `10 tokens here — room for 1,024`; at its foot two pencil lines: `context window: 1,024 tokens` / `Tiny GPT-2, full window: 1.0 MiB · GPT-2 small, full window: 72 MiB`.
  - *Controls row (bottom):* `Step` (primary doodle button), `Play` / `Pause`, `Reset`; a row of ten tiny numbered step ticks under the lanes (`1 … 10`) showing progress and clickable to jump; a torn label at the right that stamps in at step 10: `10 tokens · 55 reads vs 10 reads · 45 saved`.
  - *Pencil caption line* under the lanes shows the per-step feedback strings below (one at a time).
  - **350px:** The shelf wraps in the same 10 slots at 32px each (fits 350 minus padding). Lanes stack vertically with the block silhouette once at each lane's left; in Lane A the ghost stack collapses to one slip drawn with a folded corner and a count tag (`× t` when t ≥ 2, `read 1..t tokens`); counters become large hand numerals at each lane's right (`10` / `55` at the end) with the `+t` / `+1` tag under the lane label. K/V tray sits under Lane B as one row (layer 0 | layer 1) showing stacked card edges with a count (`20 + 20 cards`); stored numbers line beneath. Context ruler becomes a horizontal 0–1,024 line with the same notes. Controls: `Step`, `Play/Pause`, `Reset` in one row (min 44px tall), step ticks become `step 4 of 10` with `‹ ›` buttons.
  - **280px:** Same stack; counters move directly under their lane labels; the `+256 numbers` increment wraps under the tray; the sentence shelf uses 26px slots with 2px gaps (278px total) and never wraps; step label reads `step 4 / 10`.
  - **Animates (no-preference only):** Step → in Lane A t ghost slips slide into the block and leave with a small pencil puff (~200ms, 30ms stagger), odometer digits roll 160ms; in Lane B one slip slides in, four cards (2 layers × K, V) drop into the tray shelves 180ms with 60ms stagger. `Play` auto-advances every 900ms and stops at step 10. Nothing animates while idle.
  - **Static reduced-motion pose:** step 10 complete: the full sentence sits on the shelf, counters rest at `55` and `10`, tray shows `stored: 2,560 numbers (10 KiB)`, stamp label `10 tokens · 55 reads vs 10 reads · 45 saved` is visible, `Step` is disabled and reads `Done`, `Play` reads `Replay`. Stepping and replaying work instantly with no slide or drop animation; every intermediate number is reachable.

- **Interaction:**
  - **State:** `step` 0–10 (initial 0: only `The` written, both counters 0, tray empty), `playing` (initial false), plus the check inputs (separate). The shelf is always visible with slot 1 filled.
  - **Step semantics:** step t reads token t and predicts token t+1 — after step t the shelf shows tokens up to `min(t + 1, 10)`. Counters after step t: no cache `t(t+1)/2`; cached `t`; tray cards `4t` (2 layers × K,V); stored numbers `256t` (bytes `1024t`, i.e. `t` KiB).
  - **Controls:**
    - `Step`: advances `step` by 1; disabled at 10 (`Done`).
    - `Play` / `Pause`: toggles a 900ms interval that advances `step` until 10 (auto-pause at 10; at 10 the button reads `Replay` and restarts from 0 then plays). `Reset`: `step = 0`, `playing = false`.
    - Step ticks `1..10` (buttons; roving tabindex with Left/Right/Home/End): jump straight to step j and pause.
    - Hover/focus on the tray at any step ≥ 1 shows the same text that is printed in its caption (no hidden info); hover/focus on the ruler likewise.
  - **Live readout (`aria-live="polite"`, once per step):** `Step 4: no cache +4, total 10. Cached +1, total 4. Tray: 16 cards, 1,024 numbers.` At step 10: `Step 10: no cache +10, total 55. Cached +1, total 10. Tray: 40 cards, 2,560 numbers. Saved: 45 passes.`
  - **Exact per-step captions (pencil line under the lanes; replaces the previous one):**
    - Step 0: `Press Step. Each step reads one more token and predicts the next.`
    - Step 1: `Step 1 costs the same both ways: one token.`
    - Steps 2–9: `Step {t}: no cache reads {t} tokens again; the cache reads 1 and files +4 cards (256 numbers).`
    - Step 4 only, appended in hand: `Without a cache, step 4 re-reads four tokens to add one.`
    - Step 10: `Ten tokens: 55 reads the old way, 10 with the tray. You saved 45.`
  - **Keyboard:** Tab order = shelf (not focusable) → `Step` → `Play/Pause` → `Reset` → step ticks (one tab stop, arrows move) → check inputs. Space/Enter activate buttons and ticks; focus stays on `Play` while toggling. Focus ring: 2.5px dashed pen-blue.
  - **Tap:** all buttons ≥ 44px; tapping any written token slot k jumps to step k (same handler as tick k); tapping the tray toggles nothing — its numbers are always visible as text.

- **Copy:**
  - Heading: `Don't read the whole page again.`
  - Intro: `The model already read the page. A cache stops it reading it again.`
  - Paragraph above the shelf: `To read token 10, the model needs tokens 1 through 9. Without help it re-reads the whole line — every token, every layer — at every step.`
  - Paragraph under the shelf (above controls): `Keys and values don't change once computed. Keep them on a tray and each new token costs one pass through the blocks: its own.`
  - Labels and arrow notes: `Step t: read token t → predict token t+1`; lane labels `Whole page again — no cache` / `Cached — read each token once`; `blocks ×2`; `token-passes · no cache`; `token-passes · cached`; `+4 this step`; `+1 this step`; `read 1, 2, 3 … t tokens`; `one K + one V per layer, kept`; `K/V tray`; `layer 0`; `layer 1`; `K and V never change once written`; `stored: 2,560 numbers (10 KiB)`; `+256 numbers (1 KiB)`; `10 tokens here — room for 1,024`; margin note `10 of 1,024 — room for 102× more`; `context window: 1,024 tokens`; `Tiny GPT-2, full window: 1.0 MiB · GPT-2 small, full window: 72 MiB`; buttons `Step`, `Play`, `Pause`, `Reset`, `Done`, `Replay`; stamp `10 tokens · 55 reads vs 10 reads · 45 saved`.
  - Per-step captions: exact strings listed under Interaction.
  - Caption/bridge: `One pass per new token. Now the spare knobs: how big should the machine be?`
  - *(Prose count: 6 + 13 + 25 + 24 + 15 = 83 words, excluding labels, arrow notes and feedback strings.)*

- **Check yourself:** Format: **fill the tally** — an inline pencil slip directly below the controls on open paper (no border, no card), styled like two blank odometer windows waiting for digits.
  - Prompt (handwritten): `Cover the counters. Ten tokens, one at a time: how many token-passes?`
  - Inputs: two inline counter-window fields with `−` / `+` steppers (step 1, min 0, max 999) and a small underlined `Check` button: `no cache [   ]` and `with cache [   ]`. Both accept typing (`inputmode="numeric"`) and arrow keys.
  - Answers: no cache **55**, with cache **10**.
  - Feedback (one line beneath, `aria-live="polite"`):
    - Both correct (mint tick on both windows): `55 and 10. Saved: 45 passes. Now try 16 tokens: 136 and 16.` plus a secondary underlined reveal `Show the arithmetic` → `no cache: 1 + 2 + … + 10 = 55 · cached: 1 per token = 10 · saved 45`.
    - `(45, 10)`: `45 counts only the re-reads. Add the 10 first reads: 55.`
    - `(55, 55)`: `The cache is the small number: one pass per token, so 10.`
    - `(55, 9)` or `(55, 11)`: `With a cache each token is read once — including the first: 10.`
    - `(10, 55)` (swapped): `Swap them: the cache is the small number.`
    - Empty input(s): `Fill both windows first.`
    - Any other no-cache value with cache = 10: `Add the reads step by step: 1 + 2 + 3 + … + 10. Pair the ends: five 11s → 55.`
    - Any other cached value: `One token enters the blocks per step: 10 steps, 10 passes.`
    - Any other pair: `Check each window on its own: the cache counts one pass per token; the old way counts the whole page every time.`

- **Python snippet:** `kv_cache.py` — tested with `python3` (NumPy 2.5.4).

```python
# kv_cache.py — one new token per step; past K/V stay on the tray
import numpy as np

def cached_step(x, layers, cache):
    """x: (1, 1, C) the new token's row; cache: per layer (K, V) of shape (1, t, C)."""
    for l, (wk, wv) in enumerate(layers):
        k, v = x @ wk, x @ wv                      # (1, 1, C) only the new token
        K, V = cache[l]
        cache[l] = (np.concatenate([K, k], axis=1), np.concatenate([V, v], axis=1))  # (1, t+1, C)
        K, V = cache[l]
        scores = x @ K.transpose(0, 2, 1) / np.sqrt(x.shape[-1])  # (1, 1, t)
        w = np.exp(scores - scores.max()); w /= w.sum(-1, keepdims=True)
        x = x + w @ V                              # (1, 1, C) + residual
    return x, cache

rng = np.random.default_rng(0)
T, C, L = 10, 8, 2                              # 10 tokens, width 8, 2 toy layers
layers = [(rng.normal(0, .3, (C, C)), rng.normal(0, .3, (C, C))) for _ in range(L)]
cache = [(np.zeros((1, 0, C)), np.zeros((1, 0, C))) for _ in range(L)]  # empty tray
x = rng.normal(size=(1, 1, C))                  # first token
for step in range(T):                           # passes = 10 (no cache would be 55)
    x, cache = cached_step(x, layers, cache)
print("stored per layer:", cache[0][0].shape, cache[0][1].shape, "| total cards:", 2 * L * T)
```

  - Expected output (verified): `stored per layer: (1, 10, 8) (1, 10, 8) | total cards: 40`
  - Point at: `cache[l] = (np.concatenate([K, k], axis=1), np.concatenate([V, v], axis=1))` — the tray grows by one column per layer and nothing already on it is touched; and `scores = x @ K.transpose(0, 2, 1) / np.sqrt(x.shape[-1])` — only the new token's single query row attends over the whole cached history. Toy sizes (10 tokens, width 8, 2 layers, single head per layer) keep the print small; in the real model `k` and `v` are the two thirds of `c_attn`'s output and each layer stores per-head slices of shape `(B, nh, T, head_dim)`.

- **Numbers:** verified with `python3` + NumPy 2.5.4.
  - Token-passes for T tokens read one at a time (no cache `T(T+1)/2`, cached `T`): T = 1 → 1 vs 1; T = 5 → 15 vs 5; T = 10 → 55 vs 10 (saved 45, 5.5× fewer passes); T = 16 → 136 vs 16 (saved 120, 8.5×); T = 64 → 2,080 vs 64 (saved 2,016, 32.5×); T = 1,024 → 524,800 vs 1,024 (saved 523,776, 512.5×). General ratio (no-cache passes ÷ cached passes) = `(T+1)/2`.
  - Demo step table (Tiny GPT-2 tray: 2 layers, 2 cards each = 4 cards, 64 numbers per card → 256 numbers = 1 KiB per token):

    | Step t | No-cache this step | No-cache total | Cached this step | Cached total | Cards on tray | Numbers stored | Bytes |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | 1 | 1 | 1 | 1 | 1 | 4 | 256 | 1 KiB |
    | 2 | 2 | 3 | 1 | 2 | 8 | 512 | 2 KiB |
    | 3 | 3 | 6 | 1 | 3 | 12 | 768 | 3 KiB |
    | 4 | 4 | 10 | 1 | 4 | 16 | 1,024 | 4 KiB |
    | 5 | 5 | 15 | 1 | 5 | 20 | 1,280 | 5 KiB |
    | 6 | 6 | 21 | 1 | 6 | 24 | 1,536 | 6 KiB |
    | 7 | 7 | 28 | 1 | 7 | 28 | 1,792 | 7 KiB |
    | 8 | 8 | 36 | 1 | 8 | 32 | 2,048 | 8 KiB |
    | 9 | 9 | 45 | 1 | 9 | 36 | 2,304 | 9 KiB |
    | 10 | 10 | 55 | 1 | 10 | 40 | 2,560 | 10 KiB |

  - KV cache at the full 1,024-token context, float32 (per layer K and V: `2 × 1,024 × n_embd × 4` bytes; total × n_layer):
    - Tiny GPT-2 (2 layers, 64 wide): 256 floats per token = 1,024 B (128 floats per layer per token); full 262,144 floats = 1,048,576 B = 1.0 MiB (131,072 floats per layer).
    - GPT-2 small (12 layers, 768 wide): 18,432 floats per token = 72 KiB; full 18,874,368 floats = 75,497,472 B = 72.0 MiB (75.50 MB).
    - GPT-2 medium (24, 1,024): 49,152 floats per token = 192 KiB; full 50,331,648 floats = 192.0 MiB.
    - GPT-2 large (36, 1,280): 92,160 floats per token = 360 KiB; full 94,371,840 floats = 360.0 MiB.
    - GPT-2 XL (48, 1,600): 153,600 floats per token = 600 KiB; full 157,286,400 floats = 600.0 MiB.
  - Check-yourself values: 10 tokens → 55 and 10 (saved 45); 16 tokens → 136 and 16 (saved 120).
  - Build note (for the lead, not for copy): if you instead count a 5-token prompt plus 10 *new* tokens, the honest totals are 95 token-passes without a cache (5 + 6 + … + 14) vs 14 with one (prefill 5 + 9 single-token steps). This chapter deliberately counts "10 tokens on the page, read one at a time" so the headline matches the assigned `T(T+1)/2` vs `T` = 55 vs 10; keep the shelf wording ("read token t") so the two framings never mix.

- **Hand-drawn details:**
  1. The two odometer counters have small brass-rim housings (the only little frames in the scene), with a small red-pencil arrow between them labelled `5.5× fewer reads at 10 tokens` once step 10 lands.
  2. Lane A's ghost slips are drawn as carbon copies with a red `again` scribble on each — re-reading is visible, not just counted; Lane B's single slip has no scribble.
  3. On the tray, every card edge is stamped with its token and layer (`4·K·L0`, `4·V·L0`); a small pencil `hold` tag is clipped to the tray rim, and the newest pair on each shelf sticks up 3px higher so growth is countable.
  4. On the context ruler, the 10-token highlighter mark gets a margin note: `10 of 1,024 — room for 102× more` (1,024 ÷ 10 = 102.4, floored to 102 whole copies).

- **Avoid:**
  - Do not say the cache changes the output: cached and uncached logits are identical; only the work differs.
  - Do not call the cache "memory of meaning" or hidden state; it is exactly the per-layer K and V arrays already computed by `c_attn`.
  - Do not use seconds or "5.5× faster" as a measured claim; the counter counts token-passes.
  - Do not start Lane A at 0 at step 1 — step 1 already reads one token.
  - Do not wrap the tray, counters or lanes in UI panels; they are drawings on the page, and the block silhouette is a sketch of the model, not a container.
  - Do not imply the cache is used during training; it exists only for generation.

- **Implementation hints:**
  - Pure helpers `src/gpt2/kvcache.ts`: `passesNoCache(t)`, `passesCached(t)`, `trayCards(t, layers = 2)`, `trayNumbers(t, layers = 2, nEmbd = 64)`; unit tests at t = 1, 4, 10, 16 and the full table above.
  - State: `step`, `playing`, plus check state; `useEffect` interval 900ms only when `playing && step < 10`, cleared on pause, reset, jump, unmount. Reaching 10 stops playback. Under `prefers-reduced-motion`, keep the same step cadence and snap all visuals (or step immediately on Play ticks).
  - Components: `SentenceShelf`, `LaneNoCache`, `LaneCached`, `KvTray`, `Odometer` (SVG), `ContextRuler`; seeded rough.js for all arrows and the block silhouette (fixed seed per element). Render card edges from `t`, not from an animation counter, so jumping to step 9 via a tick is always correct.
  - Responsive: CSS grid `minmax(0,1fr) 172px` at ≥ 560px (lanes + tray/ruler column); single column below 560px with the tray as one row and the ruler horizontal. No fixed heights that clip at 280px.
  - Accessibility: keep slot tokens and card counts as real text (visually hidden summary if drawn in SVG), single `aria-live` region announcing only the step summary, `aria-valuetext` style labels on tick buttons (`Step 4 of 10`).

---

## 6.2 — GPT-2 124M · "Turn the knobs up to GPT-2."

- **Intro (one line, shown under the title):** `Four dials stand between Tiny GPT-2 and the real thing.`
- **Why this, now:** Everything you built in the lab is the real architecture at small numbers. Before the poster, you turn the knobs that make it GPT-2 small — 12 layers, 12 heads, 768 wide, 1,024 context, 50,257 tokens — and watch the parameter counter and memory bill confirm 124,439,808.
- **Main visual:** **Dial-a-config bench** — an open-paper radio bench, ~640px tall at 608px.
  - *Layout at 608px (three bands):* (a) top row = target card on the left (296px) + readout board and receipt tape on the right (280px), 24px gutter; (b) full-width bench plank holding four dials and the vocab lever; (c) preset brass tags, then the check-yourself receipts.
  - *Target card (top-left, ~296×104px):* a taped index card tilted −1.5° with masking tape across its top edge and a dog-eared bottom-right corner. Hand-lettered header `Target card · GPT-2 small`; five pencil checkboxes with labels `layers 12`, `heads 12`, `width 768`, `context 1,024`, `vocab 50,257`; total line `= 124,439,808 parameters (≈ 124M) · float32: 474.7 MiB`. Each box ticks in mint ink the moment its value matches (60ms stagger, no motion under reduced motion); all five ticked = match. The nudge pencil note sits directly under the card.
  - *Readout board (top-right, 280px wide):* big hand-lettered `120,576` with `parameters` under it; beneath, `≈ 0.12M · float32 0.46 MiB (0.48 MB)`; a smaller pencil line `head_dim 16 · mlp 256`. When the split isn't whole it reads `head_dim 64 ÷ 12 — not a whole number` with the warning `Heads must split the width evenly.` (The count stays live because n_head doesn't change it.)
  - *Receipt tape (directly under the readout board, 280px wide, ~200px tall):* a curling paper strip from a slot, dotted tear edge, line-printer hand:
    ```
    wte (tied head)         38,597,376
    wpe                        786,432
    blocks  12 × 7,087,872  85,054,464
    ln_f                         1,536
    ──────────────────────────────────
    parameters             124,439,808
    ```
    For Tiny GPT-2 the same lines read `16,384 / 4,096 / 2 × 49,984 = 99,968 / 128 / 120,576`. Each number updates live while a dial turns (no tween while dragging; 260ms count-up on preset jumps).
  - *Bench plank (second band, full 608px):* a pencil plank line with two short legs at the ends. Four rotary pointer dials sit on the left 390px, each 88px in diameter on 98px centers: `layers` (n_layer), `heads` (n_head), `width` (n_embd), `context` (block_size). Each dial has a 270° tick arc, a needle, a large hand-lettered value beneath the hub (`12`, `768`), the label under that, and `−` / `+` stepper buttons flanking the value. Tracks span `layers 2–48 step 1`, `heads 1–25 step 1`, `width 64–1,600 step 64`, `context 64–1,024 step 64`. On each arc a pencil bracket marks the manual zone (`2–12`, `1–12`, `64–768`, `64–1,024`), labelled `Tiny → small`; the arc beyond the bracket is pencil-hatched (preset zone). This keeps the assigned manual ranges as the bracketed zone while letting the medium/large/XL presets park truthfully.
  - *Vocab lever (right end of the bench, ~190px wide):* a two-position knife switch on a small drawn plate, labelled `vocab`, with positions `bytes 256` and `BPE 50,257`; the handle points to the active side, and the active label is underlined in ink. Below it, a pencil note: `wte rows: vocab × width`.
  - *Preset brass tags (third band, under the bench, one row of five wrapping on small widths):* `Tiny GPT-2 · 120,576`, `GPT-2 small · 124M`, `GPT-2 medium · 355M`, `GPT-2 large · 774M`, `GPT-2 XL · 1.5B (1,558M)`. Active tag gets a yellow highlighter swipe and a small pencil `preset` flag; touching any dial or the lever clears the flag (manual mode). Small pencil line under the tags: `Names are rounded; the receipt is exact.`
  - *MATCH stamp:* when all five boxes tick, a marker-red double-ring rubber stamp rotated −7° lands over the top edge of the receipt tape, reading `MATCH` / `GPT-2 small` / `124,439,808`; the card's total gets a highlighter swipe. Moving any dial off the target lifts the stamp (fades 120ms; instantly under reduced motion) and unticks the affected box.
  - **350px:** Target card full width at top (two lines), then the readout board. Bench plank and rotary faces are replaced by four stacked horizontal sliders: label + live value row, native range track (44px touch), `−` / `+` buttons at the right. Vocab lever becomes two side-by-side toggle buttons `256 bytes` | `50,257 BPE` (role radios). Preset tags wrap to two rows, min height 44px. Receipt tape follows at full width; stamp sits inline above the readout total instead of overlapping the tape.
  - **280px:** Same stack; receipt lines wrap into `label` / `value` pairs (no clipped columns); preset tags shorten to `Tiny · 120,576`, `small · 124M`, `medium · 355M`, `large · 774M`, `XL · 1.5B (1,558M)`; warning line wraps under the sliders.
  - **Animates (no-preference only):** preset tag → needles sweep 220ms ease-out, integer readout counts 260ms, boxes tick with 60ms stagger, receipt reprints; stamp lands with 140ms scale 1.12 → 1 and a 2px bench dip. Dial drag/keys follow instantly. No ambient motion.
  - **Static reduced-motion pose:** initial state = Tiny GPT-2 at rest: dials 2 / 4 / 64 / 64, lever at `bytes 256`, readout `120,576`, `float32 0.46 MiB (0.48 MB)`, `head_dim 16 · mlp 256`, receipt lines for Tiny, no boxes ticked, no stamp. Under reduced motion, presets, ticks and the stamp appear with no sweep, count-up or land motion.

- **Interaction:**
  - **State:** `cfg = { vocab: 256, ctx: 64, nEmbd: 64, nHead: 4, nLayer: 2 }`; `preset = "tiny"` initially; `preset = null` in manual mode; selection state for the check-yourself receipts is separate (see below).
  - **Presets (buttons; set all five fields at once):**

    | Tag | vocab | ctx | n_embd | n_head | n_layer | Parameters | ≈ name | float32 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | Tiny GPT-2 | 256 | 64 | 64 | 4 | 2 | 120,576 | 0.12M | 0.46 MiB (0.48 MB) |
    | GPT-2 small | 50,257 | 1,024 | 768 | 12 | 12 | 124,439,808 | 124M | 474.70 MiB (497.76 MB) |
    | GPT-2 medium | 50,257 | 1,024 | 1,024 | 16 | 24 | 354,823,168 | 355M | 1,353.54 MiB (1,419.29 MB) |
    | GPT-2 large | 50,257 | 1,024 | 1,280 | 20 | 36 | 774,030,080 | 774M | 2,952.69 MiB (3,096.12 MB) |
    | GPT-2 XL | 50,257 | 1,024 | 1,600 | 25 | 48 | 1,557,611,200 | 1.5B (1,558M) | 5,941.82 MiB (6,230.44 MB) |

  - **Derived live values:** `headDim = nEmbd / nHead`; `mlp = 4 × nEmbd`; `wte = vocab × nEmbd`; `wpe = ctx × nEmbd`; `block = 12·nEmbd² + 13·nEmbd` (equivalently `2n + (3n²+3n) + (n²+n) + 2n + (4n²+4n) + (4n²+n)`); `total = vocab·nEmbd + ctx·nEmbd + nLayer·block + 2·nEmbd`; `MiB = total × 4 / 1,048,576`; `MB = total × 4 / 1,000,000`. Always label both units.
  - **Dial controls:** rotary SVG dials (≥ 560px) with pointer drag mapped across the 270° arc and snapping to step; keyboard on every dial: Left/Down −1 step, Right/Up +1 step, PageUp/PageDown ±4 steps, Home min, End max; `role="slider"`, `aria-valuemin/max/now`, `aria-valuetext` (`layers 12`). Below 560px: native `<input type="range">` with the same ranges and steps. `−` / `+` buttons are 44×44px and also keyboard-reachable. Dial/lever changes set `preset = null`.
  - **Vocab lever:** two buttons in a `role="radiogroup"` (`256 bytes`, `50,257 BPE`) with `aria-checked`; click/tap/Enter/Space selects.
  - **Match logic:** `matched = (nLayer === 12 && nHead === 12 && nEmbd === 768 && ctx === 1024 && vocab === 50257)`. Checkbox ticks are independent: `ctx === 1024`, `vocab === 50257`, etc. On `matched` turning true: stamp appears, `aria-live` announces `Match. GPT-2 small: 124,439,808 parameters, about 474.7 mebibytes in float32.`
  - **Exact nudges (pencil note under the target card, one at a time, priority top→bottom):**
    1. State equals Tiny preset: `Tiny GPT-2 starts here. Turn the dials, or take a preset tag.`
    2. `nEmbd % nHead !== 0`: `{nEmbd} ÷ {nHead} isn't a whole head. Heads must split the width evenly.`
    3. Four boxes ticked and vocab is 256: `Four ticks. The last one is the vocab lever: 256 bytes → 50,257 BPE.`
    4. Four boxes ticked and width ≠ 768: `{nEmbd} wide gives {total}. The card wants 768 — one step up.` (at 704: `704 wide gives 107,581,760. The card wants 768 — one step up.`)
    5. Four boxes ticked and context ≠ 1,024: `Context {ctx} gives {total}. The card wants 1,024.` (at 512: `Context 512 gives 124,046,592 — only 393,216 short. The card wants 1,024.`)
    6. `matched`: `MATCH. 12 × 7,087,872 + 38,597,376 + 786,432 + 1,536 = 124,439,808.`
    7. Any other non-matching manual config: none (the readout and receipt already speak). Any other preset: none.
  - **Keyboard:** Tab order = four dials/sliders → their `−`/`+` buttons (if steppers are placed in DOM after each dial) → vocab radios → preset tags → three check receipts. Focus ring = 2.5px dashed pen-blue. No drag-only actions.
  - **Tap:** presets, steppers and radios are real buttons with ≥ 44px targets; dial drag works with pointer capture on a 48px hit area wider than the 88px face.

- **Copy:**
  - Heading: `Turn the knobs up to GPT-2.`
  - Intro: `Four dials stand between Tiny GPT-2 and the real thing.`
  - Paragraph above the bench: `Tiny GPT-2 fits in your pocket: 2 layers, 64 numbers wide, 120,576 parameters. GPT-2 small is the same machine with every knob turned up.`
  - Paragraph under the bench (above preset tags): `Layers stack blocks. Heads split the width into equal slices. Context adds one position row per token. Vocabulary adds one row to the dictionary at both ends.`
  - Target card: `Target card · GPT-2 small` / `layers 12` `heads 12` `width 768` `context 1,024` `vocab 50,257` / `= 124,439,808 parameters (≈ 124M) · float32: 474.7 MiB`.
  - Dial and readout labels: `layers (n_layer)`, `heads (n_head)`, `width (n_embd)`, `context (block_size)`, `Tiny → small`, `vocab`, `bytes 256`, `BPE 50,257`, `wte rows: vocab × width`, `parameters`, `≈ 0.12M · float32 0.46 MiB (0.48 MB)`, `head_dim 16 · mlp 256`, `Heads must split the width evenly.`; receipt labels `wte (tied head)`, `wpe`, `blocks`, `ln_f`, `parameters`.
  - Preset tags: `Tiny GPT-2 · 120,576`, `GPT-2 small · 124M`, `GPT-2 medium · 355M`, `GPT-2 large · 774M`, `GPT-2 XL · 1.5B (1,558M)`; note `Names are rounded; the receipt is exact.`
  - Stamp: `MATCH` / `GPT-2 small` / `124,439,808`.
  - Nudges: exact strings under Interaction.
  - Caption/bridge: `That's the machine. Turn the page and unfold the whole thing.`
  - *(Prose count: 6 + 10 + 25 + 27 + 7 + 11 = 86 words, excluding labels, card text and feedback strings.)*

- **Check yourself:** Format: **which receipt is off?** — three torn receipt slips pinned in a zigzag row under the preset tags, directly on the paper (no card, no panel). Each slip is a button-like receipt (tap or Enter/Space).
  - Prompt (handwritten above the slips, pencil arrow to them): `One receipt doesn't match the card. Which one is off?`
  - Receipts (exact text, three slips):
    - **A:** `12 layers · 12 heads · 768 wide · 1,024 ctx · 50,257 vocab` → `= 124,439,808`
    - **B:** `12 layers · 12 heads · 768 wide · 1,024 ctx · 50,000 vocab` → `= 124,242,432`
    - **C:** `12 layers · 6 heads · 768 wide · 1,024 ctx · 50,257 vocab` → `= 124,439,808`
  - Answer: **B**.
  - On **B**: mint tick + red pencil circle around `50,000 vocab`; reveal beneath: `B is off. 50,000 vocab is 257 rows short: 257 × 768 = 197,376 parameters missing → 124,242,432.`
  - On **A**: gentle nudge: `Count A: 38,597,376 + 786,432 + 12 × 7,087,872 + 1,536 = 124,439,808. A matches the card. Look at the vocab on each slip.`
  - On **C**: gentle nudge: `Heads don't change the count: six heads of 128 use the same c_attn matrix as twelve heads of 64. C still totals 124,439,808. Check each slip's vocabulary.`
  - Selection can change freely; B always reveals the full explanation. No wrong state is stored.

- **Python snippet:** `gpt2_params.py` — tested with `python3` (NumPy not needed for this one; stdlib only).

```python
# gpt2_params.py — count parameters with GPT-2's biases and a tied LM head
CONFIGS = {  # name: (vocab, ctx, n_embd, n_head, n_layer)
    "Tiny GPT-2":   (256,   64,   64,  4,  2),
    "GPT-2 small":  (50257, 1024, 768, 12, 12),
    "GPT-2 medium": (50257, 1024, 1024, 16, 24),
    "GPT-2 large":  (50257, 1024, 1280, 20, 36),
    "GPT-2 XL":     (50257, 1024, 1600, 25, 48),
}

def count_params(vocab, ctx, n, n_layer):
    block = (2 * n                             # ln_1 (gamma, beta)
             + (3 * n * n + 3 * n)             # c_attn: W (n×3n) + b (3n)
             + (n * n + n)                     # attn c_proj: W + b
             + 2 * n                           # ln_2
             + (4 * n * n + 4 * n)             # c_fc: W (n×4n) + b (4n)
             + (4 * n * n + n))                # mlp c_proj: W + b
    return vocab * n + ctx * n + n_layer * block + 2 * n   # wte(tied) + wpe + ln_f

for name, (V, C, n, h, L) in CONFIGS.items():
    p = count_params(V, C, n, L)
    print(f"{name:12s} {p:>13,}  ({p/1e6:7.2f}M)  fp32 {p*4/2**20:8.1f} MiB")
```

  - Expected output (verified):
    ```
    Tiny GPT-2         120,576  (   0.12M)  fp32      0.5 MiB
    GPT-2 small    124,439,808  ( 124.44M)  fp32    474.7 MiB
    GPT-2 medium   354,823,168  ( 354.82M)  fp32   1353.5 MiB
    GPT-2 large    774,030,080  ( 774.03M)  fp32   2952.7 MiB
    GPT-2 XL     1,557,611,200  (1557.61M)  fp32   5941.8 MiB
    ```
    (The snippet prints MiB to one decimal, so Tiny shows `0.5 MiB`; the UI shows two decimals under 10 MiB: `0.46 MiB`, 482,304 bytes = 471 KiB. Both are the same 120,576 × 4 bytes.)
  - Point at: the six terms inside `block` — every bias is counted (`+ 3n`, `+ n`, `+ 4n`, `+ n`) and LayerNorm's `γ` and `β` are `2n` each; and the return line `vocab * n + ctx * n + n_layer * block + 2 * n` — `wte` is counted once because the LM head is tied (no second matrix, no output bias).

- **Numbers:** verified with `python3`. Per-component breakdown:

  | Config | vocab | ctx | n_embd | heads | head_dim | mlp | wte | wpe | block | blocks total | ln_f | total |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Tiny GPT-2 | 256 | 64 | 64 | 4 | 16 | 256 | 16,384 | 4,096 | 49,984 | 99,968 | 128 | 120,576 |
  | GPT-2 small | 50,257 | 1,024 | 768 | 12 | 64 | 3,072 | 38,597,376 | 786,432 | 7,087,872 | 85,054,464 | 1,536 | 124,439,808 |
  | GPT-2 medium | 50,257 | 1,024 | 1,024 | 16 | 64 | 4,096 | 51,463,168 | 1,048,576 | 12,596,224 | 302,309,376 | 2,048 | 354,823,168 |
  | GPT-2 large | 50,257 | 1,024 | 1,280 | 20 | 64 | 5,120 | 64,328,960 | 1,310,720 | 19,677,440 | 708,387,840 | 2,560 | 774,030,080 |
  | GPT-2 XL | 50,257 | 1,024 | 1,600 | 25 | 64 | 6,400 | 80,411,200 | 1,638,400 | 30,740,800 | 1,475,558,400 | 3,200 | 1,557,611,200 |

  - Totals check (row by row, verified in Python): Tiny 16,384 + 4,096 + 99,968 + 128 = 120,576; small 38,597,376 + 786,432 + 85,054,464 + 1,536 = 124,439,808; medium 51,463,168 + 1,048,576 + 302,309,376 + 2,048 = 354,823,168; large 64,328,960 + 1,310,720 + 708,387,840 + 2,560 = 774,030,080; XL 80,411,200 + 1,638,400 + 1,475,558,400 + 3,200 = 1,557,611,200. Blocks totals: 12 × 7,087,872 = 85,054,464; 24 × 12,596,224 = 302,309,376; 36 × 19,677,440 = 708,387,840; 48 × 30,740,800 = 1,475,558,400.
  - GPT-2 small block breakdown (n = 768): `ln_1 1,536` + `c_attn 1,771,776` (768×2,304 + 2,304) + `attn c_proj 590,592` (768×768 + 768) + `ln_2 1,536` + `c_fc 2,362,368` (768×3,072 + 3,072) + `mlp c_proj 2,360,064` (3,072×768 + 768) = `7,087,872`. Small total: `38,597,376 + 786,432 + 85,054,464 + 1,536 = 124,439,808`.
  - Float32 memory: Tiny 482,304 B = 0.46 MiB (0.48 MB); small 497,759,232 B = 474.70 MiB (497.76 MB); medium 1,419,292,672 B = 1,353.54 MiB (1,419.29 MB); large 3,096,120,320 B = 2,952.69 MiB (3,096.12 MB); XL 6,230,444,800 B = 5,941.82 MiB (6,230.44 MB). (1 MiB = 1,048,576 B; 1 MB = 1,000,000 B.)
  - Rounded names vs formula counts (honest framing): the released sizes are universally named 124M, 355M, 774M and 1.5B. Our formula with biases and tied head lands on 124,439,808 (+0.44M over 124M), 354,823,168 (−0.18M under 355M), 774,030,080 (+0.03M over 774M) and 1,557,611,200 (1,557.61M, i.e. 1,558M — 57.61M above 1.5B, which is why the XL tag reads `1.5B (1,558M)`). These exact counts match the published GPT-2 configurations to the parameter; the tag carries the rounded name, the receipt carries the exact number.
  - Near misses (for tests and nudges): 12/12/768/1,024 with vocab 256 → 86,039,040 (328.2 MiB); 12/11/768/1,024, vocab 50,257 → 124,439,808 (heads don't change the count); 12/12/704/1,024, vocab 50,257 → 107,581,760 (410.4 MiB); 12/12/768/512, vocab 50,257 → 124,046,592 (473.2 MiB); 12/12/768/1,024, vocab 50,000 → 124,242,432 (473.9 MiB).
  - Check-yourself numbers: 257 × 768 = 197,376; 124,439,808 − 197,376 = 124,242,432; c_attn = 768 × 2,304 + 2,304 = 1,771,776 (independent of head count); 512 × 768 = 393,216; 124,439,808 − 393,216 = 124,046,592.
  - KV cache at 1,024 context (float32, from 6.1, if a tooltip is wanted on the receipt): Tiny 1.0 MiB; small 72.0 MiB; medium 192.0 MiB; large 360.0 MiB; XL 600.0 MiB.

- **Hand-drawn details:**
  1. The **Target card** is physically taped (masking-tape strip, one dog-eared corner) and each matched box is hand-ticked in mint; on the first match, its total line receives a yellow highlighter swipe.
  2. Each dial arc carries a pencil **bracket** over the Tiny → small zone (`Tiny → small`) with hatching beyond it — the "turn the knobs up" path is drawn on the instrument itself, and preset-zone values never look like manual stops.
  3. The **vocab lever** is a knife switch on a small plate, with a pencil note `wte rows: vocab × width`; flipping it visibly adds the long row block to `wte` on the receipt.
  4. The **receipt tape** curls over the bench edge with a dotted tear edge and a drawn paper clip; when MATCH lands, the stamp overlaps the curl with two concentric rough rings and a punched `124,439,808` in its center.

- **Avoid:**
  - Do not say `n_head` changes the parameter count; it only changes `head_dim`. Receipt C in the check exists precisely to test this.
  - Do not hardcode preset totals separately from `count_params`; compute everything live from the config so dials, readout and receipt can never disagree.
  - Do not treat `1.5B` as exact; keep `1.5B (1,558M)` and `1,557,611,200`.
  - Do not show fp32 memory in MB without MiB (or vice versa) on the readout; label units always.
  - Do not let the match be preset-only: the manual route (dials + lever + steppers) must reach all five ticks, and the target card stays visible on small screens.
  - Do not add a bordered panel for the nudges or the check; slips, notes and receipts sit on the page paper. No folder tabs, no QuizCard.

- **Implementation hints:**
  - `src/gpt2/config.ts`: `PRESETS` array, `countParams(cfg)` returning `{ wte, wpe, lnF, block, blocksTotal, total, headDim, mlp, wholeHeads }`, `mib(total)`, `mb(total)`, `formatInt` via `Intl.NumberFormat("en-US")`. Unit tests pin all five totals, the checkbox thresholds, the near-miss table and `wholeHeads` for 768/12 vs 64/12.
  - `Dial` component: SVG ~96×96px at ≥ 560px: tick arc path, hatched preset-zone arc, bracket, needle rotated `-135 + 270 * (v - min) / (max - min)` degrees; pointer drag with `setPointerCapture` + snapping; `role="slider"`, `tabIndex={0}`, `aria-valuemin/max/now/valuetext`, `aria-label`; key handler for arrows/PageUp/PageDown/Home/End. Below 560px render a native `<input type="range">` sharing the same `value`, `min`, `max`, `step`, `onChange` API. Keep DOM order dial → `−`/`+` steppers so arrow keys aren't hijacked by buttons.
  - Vocab: `role="radiogroup"` with two `<button role="radio" aria-checked>`; preset tags: `<button aria-pressed={preset === id}>`; `preset` becomes `null` on any manual change.
  - Readout formatting: parameters always comma-grouped; MiB 2 decimals when < 10 else 1 decimal; MB 2 decimals. Count-up tween only when `!reducedMotion`; cancel on new change.
  - Stamp lives inside the readout/receipt wrapper (not overlapping the target card at ≥ 560px; inline above the total below 560px); announce match once via `aria-live="polite"` instead of letting the whole tape re-announce.

---

## 6.3 — One page · "GPT-2, on one page."

- **Intro (one line, shown under the title):** `Fold it out. Every piece you built, in one drawing.`
- **Why this, now:** Sampling, caching and the real config are in hand. The last beat compresses the whole course into one durable object you can screenshot, print, or redraw from memory — a field guide to the machine, with a place for every number you met, a margin strip for how it learned, and no quiz: the poster is the reward and the reference.
- **Main visual:** **The fold-out poster** — one tall sheet, a true pull-out field guide, visually unrelated to Book 01's tear-line cheat sheet.
  - **At 608px:** The sheet fills the full 608px content width (~1,180px tall), on `paper-2` with a faint paper grain, slightly irregular hand-drawn edge on two sides, soft paper shadow, and four masking-tape strips across the corners (rotated ±4°). Two faint dashed fold creases: one vertical at 50% and one horizontal at 66%, each with a tiny `fold` tick at the sheet edge. No outer frame box and no grid of panels — one continuous drawing on open paper.
  - **Header inside the sheet:** hand-lettered title `GPT-2, on one page` (40px), small hand subtitle `One job — guess the next token — from prompt to sample.`, a tiny stamp top-right `Course 01 · Lesson 6`, and the reading hint under the header: `Hover or tap a numbered circle for the reminder.` Directly below sits the **note strip**: a torn margin slip pinned by a red pencil dot, fixed 48px tall, default text `1 · Text first. The model never sees a word — only the pieces it is cut into.` It updates with the active hotspot (strings below).
  - **The schematic — one continuous route in three bands (wraps left→right like a board game):**
    - *Band 1 (text → logits, ~380px tall):*
      (1) torn prompt slip `the cat sat on the` → arrow `cut & look up` → (2) row of five token slips `"the" · " cat" · " sat" · " on" · " the"`, labelled `5 tokens · GPT-2 BPE · 50,257 pieces` → arrow `embed` → (3) embedding stack: five cards each drawn as two fused rows (a `wte` row and a `wpe` row) labelled `wte[ids] + wpe[:T]`, shape `(T, 768)`, fed by a tiny drawer cabinet `wte 50,257 × 768` and a seat-ticket roll `wpe 1,024 × 768` →
      (4) **the block cutaway** (centerpiece, ~230px tall, bracketed `× 12`): a hand-sketched workbench chain `ln_1` (ruler + two knobs `γ β`) → `c_attn` forking into three coloured tags `Q` (pen-blue), `K` (marker-red), `V` (yellow-filled) → fan into `12 heads × 64` → the causal mask drawn as a tiny lower-triangular grid with the upper-right stippled and crossed → `softmax` mini-bars per row → weighted mix → `c_proj` → `+` with a bypass rail from the cutaway's entrance → `ln_2` → `c_fc` widening wedge `768 → 3,072` → `GELU` mini soft-switch curve → `c_proj` narrowing wedge `3,072 → 768` → `+` with a second bypass rail. Bracket underneath: `× 12 blocks · 7,087,872 each · 85,054,464 total`. A small dotted loop around the bracket: `keep K and V on the tray; read only the new token`.
      → arrow `ln_f` → (5) **tied head**: the same `wte` drawer cabinet drawn a second time, joined to the first by a red dashed thread labelled `same rows, tied — no new matrix`; formula `logits = ln_f(x) @ wte.T`, shape `(T, 50,257)`, pointer `take the last row: (50,257,)`.
      → (6) **logits chart**: six vertical bars labelled `top 6 of 50,257 — illustrative` with tokens `" mat" " rug" " floor" " sofa" " bed" " moon"` and logits `3.0 2.4 2.0 1.5 1.0 0.2` → arrow `softmax ÷ T · top-k · top-p` → (7) **raffle tickets**: six stubs with chances `42.8 23.5 15.7 9.6 5.8 2.6%` and a red marker flag `u` → (8) output slip `next: " mat"` → a long dotted loop arrow from the output slip curling back along the bottom of Band 1 to the token row, labelled `append · keep K & V · read only the new token · stop at 1,024`. Along Band 1's right edge, a vertical context ruler `0 —— 1,024 tokens`.
    - *Band 2 (training strip + six sentences, ~290px tall):* The sheet's red margin rule runs down the left side. Turned vertically along it in red pencil, with a drawn paper clip at the top, is the **`TRAIN IT` margin strip**: `TRAIN IT` · `1 · Guess the next token.` → `2 · Loss = −log p(correct).` → `3 · Backprop: pass the blame backward.` → `4 · AdamW nudges every number: warmup, then cosine.` → `5 · Repeat.` and a small footer `canonical split: loss 0.848 · perplexity 2.34`. To its right, heading `Six sentences to keep`, then the six sentences hand-lettered on ruled lines, two columns × three rows (24px, line-height 1.4), each with one yellow highlighter swipe on its key word:
      1. `It has one job: guess the next token.` (swipe on `one job`)
      2. `Tokens are rows of numbers; position adds its own row.` (swipe on `position`)
      3. `Each block reads left, thinks with an MLP, adds back.` (swipe on `adds back`)
      4. `The same dictionary rows are the candidates at the end.` (swipe on `same dictionary rows`)
      5. `Training measures surprise, passes blame back, and nudges every knob.` (swipe on `nudges every knob`)
      6. `Sampling picks the words; a KV cache keeps it quick.` (swipe on `KV cache`)
    - *Band 3 (checklist + next steps, ~330px tall):* two columns on open paper, 60% | 40%.
      - Left column: heading `You built it`, twelve hand-ticked boxes (ink ticks over mint) in two sub-columns:
        1. `Text → ids: BPE (50,257); lab bytes (256)`
        2. `wte[ids] + wpe[:T]`
        3. `LayerNorm with γ and β`
        4. `Causal multi-head attention`
        5. `MLP with GELU (tanh approx)`
        6. `Pre-LN blocks with residual adds`
        7. `Stack × 12 + ln_f`
        8. `Tied LM head: x @ wte.T`
        9. `Softmax + cross-entropy (loss 0.848)`
        10. `Backprop + AdamW + warmup, cosine`
        11. `Temperature, top-k, top-p sampling`
        12. `KV cache: one pass per new token`
      - Right column: heading `Go next` with three hand-drawn arrows:
        1. `Train longer. More steps, more text, lower loss.`
        2. `Try real BPE: 50,257 pieces, same machine.`
        3. `Load the 124M weights and check your logits match.`
      **Footer band (bottom edge):** left `One job · 124,439,808 numbers · one NumPy array at a time.`; right `Building LLM · Course 01 · Re-building GPT-2 from scratch`; beneath in tiny pencil caps: `n_layer 12 · n_head 12 · n_embd 768 · block_size 1,024 · vocab_size 50,257`.
  - **Hotspots:** twelve pencil double-ring circles with hand numerals 1–12, each with a short pencil tick to its part (28px rings at 608px, hit area 36px). Short titles (used in `aria-label="Hotspot {n}: {title}"`): 1 `Prompt`, 2 `Tokens`, 3 `Embed + position`, 4 `ln_1`, 5 `Q, K, V and heads`, 6 `Causal mask + softmax`, 7 `Mix + c_proj + add`, 8 `ln_2`, 9 `MLP + GELU + add`, 10 `ln_f + tied head`, 11 `Sample`, 12 `Append + KV cache`. Where each ring sits on the drawing: 1 prompt slip · 2 token row · 3 `wte + wpe` stack · 4 `ln_1` · 5 `c_attn` Q/K/V fork and the 12-head fan · 6 causal mask + softmax · 7 weighted mix + attn `c_proj` + first residual `+` · 8 `ln_2` · 9 MLP wedges + GELU + mlp `c_proj` + second residual `+` and `× 12` bracket · 10 `ln_f` + tied head + logits shape · 11 logits bars + softmax/knobs + raffle + `u` · 12 output slip + append loop + KV tray + context ruler.
    Active state: pen-blue 2.5px ring, yellow highlighter wash inside, its path segment thickens to 3px pen-blue while the other route segments fade to 55% pencil. Note strip text for each (exact):
    1. `Text first. The model never sees a word — only the pieces it is cut into.`
    2. `Byte-level BPE: 50,257 ids. Our lab corpus skipped BPE and read 256 raw bytes.`
    3. `wte[ids] + wpe[:T]: one meaning row plus one position row per token. Shape (T, 768).`
    4. `ln_1 centres each row (mean 0, spread 1), then scales by γ and shifts by β.`
    5. `One c_attn matrix makes Q, K and V for every row, then splits them into 12 heads of 64.`
    6. `scores = Q·Kᵀ / √64. Add −∞ above the diagonal, then softmax each row to weights summing to 1.`
    7. `Blend V by the weights, join the 12 heads, apply c_proj, then add the block's input back.`
    8. `ln_2 gets the updated row ready for the MLP.`
    9. `c_fc 768 → 3,072, GELU, c_proj 3,072 → 768, add back. One block done — eleven to go.`
    10. `ln_f, then logits = x @ wte.T. The same wte rows are the candidates: no separate head matrix.`
    11. `Softmax with temperature, cut with top-k and top-p, then draw one ticket with u between 0 and 1.`
    12. `Append the token, file K and V on the tray, read only the new token next step. The window stops at 1,024.`
  - **Screenshot check:** every fact lives permanently on the sheet — title, subtitle, all stage labels, the six sentences, the train strip, all twelve ticks, footer. The note strip only adds explanation; nothing is hidden behind a hotspot. A 608px-wide capture of the sheet reads as a complete artifact.
  - **350px:** Sheet fills 350px; title 32px; note strip grows to two lines (min-height 64px). Band 1 reflows into a single vertical column top→bottom: prompt → tokens → embeddings → block cutaway (the chain `ln_1 → c_attn/QKV/12 heads → mask → softmax → mix → c_proj → + → ln_2 → c_fc → GELU → c_proj → +` runs vertically down the center, with both residual bypasses as pen-blue arrows on the right and the `× 12` bracket along the cutaway's right edge) → `ln_f` → tied head (same cabinet, red dashed thread running up to the embedding cabinet) → logits bars → raffle tickets → output slip → dotted loop arrow down the right margin. Band 2: the `TRAIN IT` strip becomes a horizontal red-pencil band across the top of the band (wraps to two lines, paper clip at left), six sentences single column at 21px. Band 3: checklist single column, then `Go next`. Fold creases hidden; hotspot rings 32px with 40px hit areas.
  - **280px:** Same vertical flow; logits and raffle mini-bars show whole percentages (`43 24 16 10 6 3%`); six sentences 19px, line-height 1.35; each highlighter swipe is a single underline-like stroke behind the key phrase; the block loop note wraps beneath the cutaway; the footer colophon wraps to two lines. No horizontal scrolling inside the poster; only the code block below scrolls horizontally.
  - **Animates (no-preference only):** The first time the sheet is ≥ 35% in view (IntersectionObserver), the main route ink line draws once along the bands (stroke-dasharray, 1.6s ease-out), hotspot rings pop in at 80ms stagger, then everything is still — no loop, no parallax, no float. Hover/focus on a hotspot thickens and recolours its path segment over 180ms, fades the rest, and swaps the note strip with a 120ms fade-up. Tapping pins/unpins.
  - **Static reduced-motion pose:** The complete poster with every path at final weight, hotspot 1 active, note strip reading reminder 1. Hover, focus, tap and arrow keys still change highlight and reminder instantly with no draw-on, fade or stagger.

- **Interaction:**
  - **Main interaction (hotspot field guide):** state `active` (1–12, default 1) and `pinned` (default false).
    - *Hover* (mouse/pen only, `pointerType === "mouse"`): sets `active` to the hovered hotspot and updates the note strip and path highlight; on pointer leave, `active` returns to the pinned hotspot if one exists, else stays on the last hovered/keyboard hotspot (never blanks).
    - *Click / tap:* pins the tapped hotspot (`active = id`, `pinned = true`); tapping the pinned hotspot again unpins it (it stays active); tapping another pins that one instead. On touch there is no hover, so a tap always sets the active reminder until another tap.
    - *Keyboard:* the twelve hotspots are one roving-tabindex group (`role="group"` with `aria-label="Poster hotspots"`): Tab enters on the active ring; Left/Right/Up/Down and Home/End move focus + `active`; Enter/Space toggles pin; Escape clears pin. Each ring is a `<button>` with `aria-label="Hotspot 5: Q, K, V and heads"` and `aria-pressed={pinned && active === id}`.
    - *Note strip:* `aria-live="polite"`, text format `{n} · {reminder}`; on hover-driven changes, debounce announcements by 250ms so sweeping across rings doesn't chatter.
    - *Path segments:* each hotspot maps to a `pathSegmentId` in the schematic; active segment → class `is-lit` (pen-blue, 3px, full opacity); others → `is-dim` (pencil, 55% opacity). Never colour alone: the active ring also grows a 3px outer pencil ring and its numeral bolds.
  - **Hover/tap alternative:** every hotspot is reachable by keyboard and tap; the note strip always shows the active reminder as real text; no interaction is required to read the schematic.
  - **Below the sheet (outside the poster):** a plain underlined text button `Print this page` (uses `window.print()`; no printer icon strip, distinct from Book 01's tool row) and the 10-step recap snippet.
  - **No quiz** in this chapter; checklist boxes are drawn ink ticks, not interactive checkboxes.

- **Copy:**
  - Heading: `GPT-2, on one page.`
  - Intro: `Fold it out. Every piece you built, in one drawing.`
  - Paragraph above the poster: `One job, one machine, one sheet. Hover or tap a numbered circle to read the reminder; the labels are everything you built.`
  - Poster text: title `GPT-2, on one page`; subtitle `One job — guess the next token — from prompt to sample.`; corner stamp `Course 01 · Lesson 6`; reading hint `Hover or tap a numbered circle for the reminder.`; note strip default `1 · Text first. The model never sees a word — only the pieces it is cut into.`; band labels and hotspot reminders exactly as listed in Main visual.
  - Margin strip: `TRAIN IT` · `1 · Guess the next token.` · `2 · Loss = −log p(correct).` · `3 · Backprop: pass the blame backward.` · `4 · AdamW nudges every number: warmup, then cosine.` · `5 · Repeat.` · `canonical split: loss 0.848 · perplexity 2.34`.
  - Six sentences, checklist, `Go next` lines and footer: exactly as listed in Main visual.
  - Bridge line under the sheet, above the code: `That's the whole machine. Keep the page; the code below is the same drawing in ten lines.`
  - *(Prose count: 4 + 10 + 22 + 17 = 53 words, excluding poster labels, sentences, checklist and code comments.)*

- **Check yourself:** None. This chapter deliberately has no quiz, no dare and no blank to fill; the `You built it` checklist is a record of work already done (all twelve boxes pre-ticked), and the hotspot note strip is a reading aid, not an assessment.

- **Python snippet:** `recap.py` — tested with `python3` (NumPy 2.5.4). Ten numbered steps: nine lines inside `gpt2(ids)` plus the two-line sampling step 10; the lines above `gpt2` are setup for toy sizes so the snippet runs in a blink.

```python
# recap.py — GPT-2's whole forward pass plus one sampled token (tiny sizes so it runs here)
import numpy as np
T, C, H, L, V, eps = 8, 16, 2, 2, 32, 1e-5
sm = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True)))
ln = lambda x, g: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * g
gelu = lambda x: .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x**3)))
rng = np.random.default_rng(0); w = lambda *s: rng.normal(0, .05, s); g = lambda: rng.normal(1, .02, C)
P = dict(wte=w(V, C), wpe=w(T, C), lnf=g(), blk=[dict(ln1=g(), qkv=w(C, 3*C), o=w(C, C), ln2=g(), fc=w(C, 4*C), proj=w(4*C, C)) for _ in range(L)])

def gpt2(ids):
    x = P["wte"][ids] + P["wpe"][:len(ids)]                             # 1 tokens + positions (T, C)
    for b in P["blk"]:                                                  # 2 pre-LN block, × L
        h = ln(x, b["ln1"]); q, k, v = np.split(h @ b["qkv"], 3, -1)    # 3 q, k, v (T, C)
        q, k, v = (a.reshape(-1, H, C // H).transpose(1, 0, 2) for a in (q, k, v))  # 4 (H, T, d)
        mask = np.triu(np.full((len(ids), len(ids)), -1e10), 1)         # 5 -1e10 above diagonal
        wts = sm(q @ k.transpose(0, 2, 1) / np.sqrt(C // H) + mask)      # 6 causal weights (H, T, T)
        x = x + (wts @ v).transpose(1, 0, 2).reshape(len(ids), C) @ b["o"]  # 7 mix V, add
        x = x + gelu(ln(x, b["ln2"]) @ b["fc"]) @ b["proj"]             # 8 MLP + add
    return ln(x, P["lnf"]) @ P["wte"].T                                # 9 tied logits (T, V)

logits = gpt2(np.array([1, 4, 2, 9, 0, 7, 3, 5]))                      # (8, 32)
p = sm(logits[-1])                                                     # 10 last-row probs (32,)
pick = int(np.searchsorted(p.cumsum(), np.random.default_rng(7).random()))  # u = 0.625095
print("logits", logits.shape, "| p sums to", round(float(p.sum()), 6), "| pick", pick)
```

  - Expected output (verified): `logits (8, 32) | p sums to 1.0 | pick 20`
  - Point at: `x = P["wte"][ids] + P["wpe"][:len(ids)]` (the same dictionary lookup opens the model and, at `return ln(x, P["lnf"]) @ P["wte"].T`, closes it — tied head, no second matrix, no bias); and step 10 `np.searchsorted(p.cumsum(), u)` (the whole machine ends in the same one-uniform draw as 6.0).
  - Mapping to the poster: 1 → step 1, 2 → steps 2–4, 3 → steps 5–8, 4 → step 9, 5 → step 10.

- **Numbers:** every value printed on the poster or in the snippet, verified with `python3` + NumPy 2.5.4:
  - Architecture: `vocab_size 50,257` = 256 byte tokens + 50,000 merges + 1 special; lab Tiny GPT-2 vocab 256; `block_size 1,024`; `n_embd 768`; `n_head 12`; `head_dim 64`; `n_layer 12`; `mlp 4 × 768 = 3,072`; scale `1/√64 = 1/8`; mask `−∞` (snippet uses `-1e10`, which is the same after softmax for these scores); `eps = 1e-5`; GELU tanh approximation `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`.
  - Parameter sums: `wte 50,257 × 768 = 38,597,376`; `wpe 1,024 × 768 = 786,432`; block `7,087,872`; `12 × 7,087,872 = 85,054,464`; `ln_f 1,536`; total `124,439,808` (≈ 124M). Tiny GPT-2: `120,576` (16,384 + 4,096 + 2 × 49,984 + 128). Verified by `gpt2_params.py`.
  - Shapes (batch B = 1 for the poster): prompt tokens `(T,)` with T = 5; `x (T, 768)`; `q, k, v (T, 768)` → per head `(12, T, 64)`; `scores (12, T, T)`; `logits (T, 50,257)`; last row `(50,257,)`. Snippet run: `logits (8, 32)`, `p` sums to `1.0`, draw `u = 0.625095`, `pick 20`.
  - Canonical distribution (from 6.0): logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`; probabilities `[42.8%, 23.5%, 15.7%, 9.6%, 5.8%, 2.6%]`; "top 6 of 50,257 — illustrative". Cross-entropy loss `0.848` on the `" mat"` split; `exp(0.848) = 2.335 → perplexity 2.34`.
  - Margin strip: loss `−log p(correct)`, backprop, AdamW with warmup + cosine decay, loss `0.848`, perplexity `2.34`.
  - Hotspot facts: 12 heads of 64; 768 → 3,072 → 768; block 7,087,872; 12 blocks; tied logits `(T, 50,257)`; sampling knobs; KV tray; context limit 1,024.

- **Hand-drawn details:**
  1. **Corner masking tape + fold creases:** four tape strips, one vertical crease and one horizontal crease with tiny `fold` ticks at the edges — the physical fold-out identity, deliberately unlike Book 01's scissors tear-line.
  2. **The `wte` cabinet appears twice** (embedding cabinet in Band 1 and candidate cabinet at the tied head), joined by a red dashed thread labelled `same rows, tied — no new matrix` — the weight tie is drawn as a physical object relationship, not a sentence.
  3. **Residual bypasses as pen-blue rails** that hop over each workbench inside the cutaway and land in hand-drawn `+` junctions; the big pencil brace under the cutaway carries `× 12` and the block arithmetic `12 × 7,087,872 = 85,054,464`.
  4. **`TRAIN IT` margin strip** hand-lettered vertically in red pencil along the red margin rule with a drawn paper clip at its top; the six sentences carry exactly one highlighter swipe each (on the key phrase only), plus pencil-ruled baselines beneath them.
  5. Hotspot rings are loose double-traced pencil circles with hand numerals; the active one gets a yellow wash and a slightly retraced outer ring (visible without colour).

- **Avoid:**
  - Do not copy Book 01's `CheatSheet` layout: no scissors + dashed tear-line header, no `RoughFrame` around the sheet, no two-column numbered step list with rough arrows, no yellow "sentences to keep" box, no printer-icon tool row, no `id="cheat-sheet"` styles reused.
  - Do not build the poster as a grid of bordered cards; it is one continuous schematic with brackets, arrows, bypass rails and margin notes.
  - Do not hide any required fact only in a hotspot note; the sheet must stand alone in a screenshot. Do not add a quiz or a "guess first" card.
  - Do not write paragraphs on the poster; only labels and the six sentences (each ≤ 10 words so the hand-lettered font stays legal).
  - Do not animate on scroll in a loop, use parallax, or replay the draw-on on every re-entry.
  - Do not take shortcuts that contradict the code: pre-LN only, LayerNorm has `γ` and `β`, GELU is the tanh approximation, the mask is additive before softmax, the tied head has no bias and no extra matrix, `wpe` rows are positions not tokens, BPE vocab is 50,257 not 50,000.
  - Do not imply the six-candidate bar chart is the full softmax; label it `top 6 of 50,257 — illustrative`.

- **Implementation hints:**
  - Data module `src/gpt2/poster.ts`: `POSTER_HOTSPOTS` (id, title, reminder, pathSegmentId, ring coordinates), `KEY_SENTENCES` (text + highlight phrase), `CHECKLIST`, `NEXT_STEPS`, `TRAIN_STEPS`, `POSTER_FACTS`; all numbers imported/derived where possible (`count_params` output for 124,439,808; canonical sampling helper for the six chances) so poster and lessons can't drift.
  - Layout: render **two layout components from the same data** — `PosterWide` (≥ 560px: a 608-unit-wide schematic SVG with seeded rough.js art, plus HTML text blocks and absolutely positioned hotspot `<button>`s over the SVG) and `PosterStack` (< 560px: vertical flow of small SVG units + HTML text, which keeps text legible and wrap-safe at 280px). Hotspot buttons stay real DOM buttons in both.
  - Interaction: roving tabindex (`tabIndex={active === id ? 0 : -1}`), key handler on the group; `onPointerEnter` only for `pointerType === "mouse"`; `onClick` toggles pin; `onFocus` sets active; `aria-pressed` reflects pinned state; note strip is one `aria-live="polite"` element with debounced text for hover sweeps.
  - Path segments in the SVG carry `data-segment` ids matching `POSTER_HOTSPOTS.pathSegmentId`; toggling `is-lit` / `is-dim` classes handles highlight with CSS transitions (stroke, opacity) gated in the no-preference media query; non-active segments keep ≥ 3:1 contrast against the sheet so the drawing never looks broken.
  - IntersectionObserver adds `is-drawn` once at 35% visibility and disconnects; seed every rough.js element id so redraws never jitter. Existing kit: `SketchIcons`, seeded rough helper (`src/lib/rough.ts` pattern), `useReducedMotion`.
  - Print CSS: `@media print` hides app chrome and the `Print this page` link, removes the sheet shadow, sets the poster to page width and `break-inside: avoid`; test a PDF print to confirm the vertical `TRAIN IT` strip doesn't clip.
  - QA at 608, 390 (350 content) and 320 (280 content): confirm no text under 13px, no clipped labels at fold edges, all 12 hotspots ≥ 36px/40px hit areas, and a full-sheet screenshot at 608px shows every section.
