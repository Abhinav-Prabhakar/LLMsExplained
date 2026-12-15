# Lesson 4 — The Llama block  (tab: "SwiGLU feed")

**Promise:** A gated SwiGLU feed-forward, a pre-norm block, a separate output head, and a full dry run to the canonical six odds.

**Story:** Attention lets each token read its neighbours, but it only ever averages rows the token already has; the feed-forward block is where a token gets to work on its own row. Llama 3 swaps the plain two-matrix MLP for a three-matrix SwiGLU — a SiLU gate multiplied into an up path, then narrowed by a down matrix — and drops every bias along the way. Around that feed and grouped attention it wraps a single pre-norm block: each sublayer reads a normalised copy of the stream, then adds its edit back to the untouched original. Stack 32 of those blocks, cap them with one last RMSNorm, and open a separate `lm_head` table instead of reusing `emb`. The lesson closes by stepping a prompt through every station of Tiny Llama, from 22 byte ids to the canonical six odds for `"the harbor at dawn was"`.

**Visual world:** Four distinct harbor-town workrooms at dawn, one per chapter: a brass-and-wood **SwiGLU mixing desk** with a sluice gate and three channel faders (4.0), a **plywood plumbing panel** of fat rubber hoses, brass sockets and a chunky RUN lever (4.1), a records-room corner of **two filing cabinets, a grid of 32 trays and a bolt-on brass meter** (4.2), and a stage manager's **cue sheet with a fanned envelope of curtain-call cards** (4.3). Palette stays on paper `#FBF7EE`, paper-2 `#F4EEE0`, ink `#23201C`, pencil `#6E675E`, pen-blue `#2F5D8C` for flow lines and hoses, marker-red `#C8462F` only for callout marks and sluice hardware, highlight `#F6D64A` for pinned selections, mint `#BFE3C6` for drawn tick stamps. No outer dashboard card; only 4.1's plugboard is a single container panel, and 4.3's cue sheet is one paper sheet with nothing boxed inside it. Differs from GPT-2 Lesson 4: no organ-pipe dimmer bank, GELU curve or leak story (4.0); no bypass conveyor, postcard or ruler gates (4.1); no drawer tower or voting booth tied to `wte` (4.2); no control-room snake track, run button or top-5 pane (4.3). Differs from Llama neighbours: no radio patch jacks or head numbers (3.2), no compressor VU (2.1), no valve wall (5.1), no kiln chart (5.2), no accordion strip (1.0), no glass tubes (6.0).

**Code thread:** New files: `lesson4/swiglu.py` (`silu`, the three SwiGLU matrices, `gate`, `up`, `h`), `lesson4/block.py` (`rmsnorm`, toy `attn`, `swiglu`, two-block pre-norm loop), `lesson4/head.py` (stack loop, final norm `g_f`, `logits = x @ lm_head.T`, `params` counter for Tiny and 8B), `lesson4/dryrun.py` (final RMSNorm + stable softmax over canonical logits). Weight names follow the brief everywhere: `emb (vocab, C)`, `lm_head (vocab, C)`, per layer `wq (C, C)`, `wk (C, KV·D)`, `wv (C, KV·D)`, `wo (C, C)`, `w_gate (C, F)`, `w_up (C, F)`, `w_down (F, C)`, gains `g1 (C,)`, `g2 (C,)`, final `g_f (C,)`; no biases. Tensors: `ids (B, T)`, `x (B, T, C)`, `gate, up (B, T, F)`, `h (B, T, C)`, `logits, probs (B, T, vocab)`. Carried forward: Lesson 3's grouped attention slots into the block as `attn`; Lesson 4's `g_f`, `lm_head` and `swiglu` are reused in Lesson 5's loss, backprop and training; Lesson 5.3's `tinyRun.json` is deliberately not imported here — 4.3 uses the canonical six odds.

**Real result by the end:** The learner can read and run a complete Tiny Llama forward pass shaped by the canonical prompt — 22 byte ids `(1, 22)` → embedding `(1, 22, 64)` → two pre-norm blocks → final RMSNorm → `lm_head` logits `(1, 22, 256)` → six candidate odds ` quiet 0.424, calm 0.257, still 0.156, empty 0.086, bright 0.052, loud 0.026` — and can explain the three SwiGLU matrices (33,792 numbers per Tiny layer), why each sublayer reads a normalised copy before its add, and why `lm_head` is a separate table that puts Llama 3 8B at 8,030,261,248 parameters instead of the tied 7,504,924,672.

---

## 4.0 — SwiGLU · "Three matrices, one gate."

- **Intro (one line, shown under the title):** Llama 3's feed-forward block has a gate, an up path, and a down path. The gate decides how much flows through.

- **Why this, now:** Attention mixes rows across seats; the feed-forward block is the one place each token chews on its own row alone. Llama 3 replaces GPT-2's two-matrix MLP with a three-matrix gated feed (SwiGLU), so before we wrap a block we need to see how one token's 64 numbers split through a 176-wide gate and up path, multiply, and narrow back to 64.

- **Main visual:** Stage 608px wide, ~410px tall, drawn open on the paper page (no outer card). Top-left hand-lettered desk plate **"Gate, up, down."**; top-right two-button view switch **`Desk`** | **`Matrices`** (`aria-pressed`, default `Desk`).
  - **Desk view:** One brass-and-wood **three-channel mixing console**. A cable bundle enters at left tagged **`x (5, 64)`** and splits at a pencil junction into two channel strips, **GATE** (left) and **UP** (middle), then merges at a round **`×`** junction and feeds the **DOWN** channel (right) before exiting at **`h (5, 64)`**.
    - **GATE channel:** a small brass matrix box labelled **`GATE · x @ w_gate → silu`** feeds a drawn **sluice gate** (brass frame, vertical sliding shutter plate with a lift handle); below it the tag **`gate (5, 176)`**. Small plate note **`SiLU: z × sigmoid(z)`** (no curve graph — this is hardware, not a function plot). A vertical fader rail (brushed ink ticks 0.0–1.5, brass knob) labelled **`Gate fader`** with live tag `1.0`; beneath it the `Toggle` labelled **`Gate flow`** with states **`on`** / **`off`** (default `on`).
    - **UP channel:** brass matrix box **`UP · x @ w_up`**, tag **`up (5, 176)`**, vertical **`Up fader`** (0.0–1.5, step 0.1, default `1.0`) with live tag `1.0`.
    - **Product node:** brass ring **`×`** where GATE and UP meet, with tag **`product (5, 176)`**; a short pen-blue cable carries it to the DOWN channel.
    - **DOWN channel:** brass matrix box **`DOWN · product @ w_down`**, vertical **`Down fader`** (0.0–1.5, step 0.1, default `1.0`), output tag **`h (5, 64)`** with a small taped plate **`at ×1.00: h[0,0] = −0.003`** and note **`edit → add to stream`**. A rubber-stamp tag **`no biases`** sits beside the down block. Rail note under the faders: **`unity 1.0 = real SwiGLU`**.
    - **Desk readout strip** under the console (body font): `Gain ×1.00`; when any fader moves it shows the product live, e.g. `Gain ×0.50`; when gate is off it reads `Gain ×0.00` with a pencil state label **`Gate off · product zero · edit silent`** beside the × junction. The sluice shutter drops shut; the flow dots stop; the DOWN output meter (five ink level ticks, not a VU needle) empties.
  - **Matrices view:** the console redraws as three open matrix grates (dot-grid rectangles, no card borders) with hand-ruled arrows matching the channels: **`w_gate (64, 176) · 11,264`**, **`w_up (64, 176) · 11,264`**, **`w_down (176, 64) · 11,264`**; beneath them two ledger lines: **`per layer: 3 × 11,264 = 33,792`** and **`no biases in any of the three`**; a second pair of lines reads **`Tiny: 64 → 176 → 64`**, **`8B each: 4,096 × 14,336 = 58,720,256`**, **`8B trio per layer: 176,160,768`**.
  - **Patch slip (check):** a torn cream slip taped to the desk's front edge, always visible in both views, carrying the three SwiGLU lines with a blank in line 2 (exact copy in Check yourself).
  - **Animation:** on load pen-blue flow lines draw on from `x` through both channels to `×` and down to `h` (≤380ms); fader drags move knobs and level ticks with a 120ms ease; closing the gate drops the shutter (180ms) and fades flow dots; Desk ↔ Matrices cross-fades (180ms). **Reduced-motion pose:** all flow lines fully drawn, gate open, all three faders parked at `1.0`, gain readout `Gain ×1.00`, `h (5, 64)` tag and `−0.003` plate visible, default `Desk` view complete; every toggle, fader and view switch acts instantly with no draw-on, slide or fade.
  - **480px:** still three channels across; input tag sits above the console, matrix boxes and sluice shrink slightly, vertical faders stay vertical with labels beside them; patch slip full width below; matrix-view labels wrap to two lines.
  - **350px:** console folds to two rows: top row GATE and UP side by side (each ~160px wide, horizontal native sliders under each strip, `Gate flow` toggle under the gate strip); `×` junction full width in the middle with `product (5, 176)` tag; bottom row DOWN channel full width with horizontal slider, `h (5, 64)` and the `−0.003` plate side by side. Matrices view folds to a three-row list (matrix, shape, count) with the two ledger lines beneath.
  - **280px:** single vertical column with pen-blue down-arrows: `x (5, 64)` → GATE strip (matrix box, sluice gate, `Gate flow` toggle, full-width slider) → UP strip (matrix box, full-width slider) → `×` junction → DOWN strip (matrix box, full-width slider) → `h (5, 64)` and readout; the patch slip spans full width, chips wrap onto two rows if needed. Matrices view collapses to the three rows with counts stacked under each name; no sideways scroll anywhere except the code slip.

- **Interaction:**
  - **Initial state:** `view = 'desk'`, `gateOn = true`, `gateLevel = 1.0`, `upLevel = 1.0`, `downLevel = 1.0`; readout `Gain ×1.00`; patch slip blank; check unanswered.
  - **Controls:**
    1. **View switch** (`Desk` / `Matrices`): two `<button>`s (each ≥44px tall) with `aria-pressed`; swaps the console drawing for the matrix ledger. Gain, faders and gate state persist when switching back.
    2. **Gate flow toggle** (`role="switch"`, `aria-checked = gateOn`, label `Gate flow`, states `on` / `off`): clicking/Enter/Space closes or opens the sluice gate. Closed makes effective gate level `0` regardless of the gate fader while preserving its position; the readout drops to `Gain ×0.00` and the desk shows `Gate off · product zero · edit silent`.
    3. **Three faders** (`Gate fader`, `Up fader`, `Down fader`): native range inputs (`<input type="range">`, min 0, max 1.5, step 0.1), each labelled, with visible tick rail and live value tag (`1.0`). Arrow keys step 0.1, Home = 0, End = 1.5 (native behaviour); Shift+arrows double-step where the browser supports it. `aria-valuetext` reads e.g. `Gate fader 1.0, edit gain 1.00`. Effective gain = `(gateOn ? gateLevel : 0) × upLevel × downLevel`, displayed as `Gain ×0.50` (two decimals). Faders at `1.0` with gate on are the real SwiGLU; the console scales flow, it does not change the weights.
    4. **Patch-slip chips** (check): described under Check yourself.
  - **State transitions:** `view` swaps drawing; `gateOn` flips shutter and zeroes flow; each fader updates its tag, the live gain readout, the DOWN level ticks (lit ticks clamped to the five marks: `Math.min(5, Math.round(gain * 5))`) and the `aria-valuetext`; `gateOff` overrides fader gain to 0.00.
  - **Feedback / status strings:**
    - Gate off state label on desk: `Gate off · product zero · edit silent`.
    - Gain readout (live): `Gain ×1.00`, `Gain ×0.50`, `Gain ×0.00`, etc.
    - Check nudges/reveal: exact strings under Check yourself.
  - **Keyboard and tap fallbacks:** every control is a native button, switch or range input; no dragging is required. Focus rings come from the shell; the sluice shutter and `aria-checked` / `aria-valuetext` carry state in words, never colour alone.
  - **aria-live:** one polite live region `.ll4-live` for the chapter; visually it holds the patch-slip feedback (nudge or reveal). Desk readouts are plain visible text plus native `aria-valuetext`; nothing is announced from two regions.

- **Copy:**
  - Intro: *"Llama 3's feed-forward block has a gate, an up path, and a down path. The gate decides how much flows through."*
  - Desk plate heading (Caveat): **"Gate, up, down."**
  - Paragraph 1 (body, upper-left above the desk): *"Each token fans from 64 numbers to 176 on two paths. The up path carries the value; the gate path decides how much of each value gets through. Multiply the two paths, then narrow back to 64."*
  - Paragraph 2 (body, below the desk above the patch slip): *"The gate is SiLU: each number multiplied by its own sigmoid. Positive values pass; negative ones shrink. No matrix here carries a bias."*
  - Caption / bridge at the end: *"Next: wrap this feed and attention in one pre-norm block."*
  - Labels and arrow notes: **`Desk`**, **`Matrices`**, **`x (5, 64)`**, **`GATE · x @ w_gate → silu`**, **`UP · x @ w_up`**, **`SiLU: z × sigmoid(z)`**, **`gate (5, 176)`**, **`up (5, 176)`**, **`×`**, **`product (5, 176)`**, **`DOWN · product @ w_down`**, **`h (5, 64)`**, **`edit → add to stream`**, **`no biases`**, **`at ×1.00: h[0,0] = −0.003`**, **`unity 1.0 = real SwiGLU`**, **`Gain ×1.00`**, **`Gate off · product zero · edit silent`**, **`Gate flow`** (`on` / `off`), **`Gate fader`**, **`Up fader`**, **`Down fader`**; matrix view: **`w_gate (64, 176) · 11,264`**, **`w_up (64, 176) · 11,264`**, **`w_down (176, 64) · 11,264`**, **`per layer: 3 × 11,264 = 33,792`**, **`no biases in any of the three`**, **`Tiny: 64 → 176 → 64`**, **`8B each: 4,096 × 14,336 = 58,720,256`**, **`8B trio per layer: 176,160,768`**.
  - **Prose count:** 94 words (intro + desk plate heading + two paragraphs + bridge), excluding labels, readouts, code and feedback strings.

- **Check yourself:**
  - **Format:** fill-the-blank patch slip taped across the desk's front edge: three lines of SwiGLU code with a blank in the second line; three torn chip buttons sit beneath the slip (not a quiz card).
  - **Placement:** directly under the mixing desk and above the Python snippet; visible in both Desk and Matrices views.
  - **Exact prompt (hand-lettered above the slip):** **"Fill the blank: which matrix is up?"**
  - **Slip text (CodeBlock-style mono, 3 lines):**
    ```
    gate = silu(x @ w_gate)
    up   = x @ ___
    h    = (gate * up) @ w_down
    ```
  - **Options / answer:** chips **`w_up`** (**correct**), **`w_gate`**, **`w_down`**.
  - **Reveal on `w_up` (aria-live, polite):** blank fills with `w_up`; a mint drawn tick is stamped beside the blank; body text: **"`w_up` widens x from (5, 64) to (5, 176) so it can meet the gate's output."**
  - **Gentle nudge on `w_gate` (hand face, ≤10 words, same live region):** **"The gate line already uses `w_gate`. Up widens x."**
  - **Gentle nudge on `w_down` (hand face, ≤10 words, same live region):** **"`w_down` narrows 176 back to 64. The blank widens x."**
  - **Keyboard / tap / retries:** the blank is a display slot showing `___` (a pencilled rectangle inside the slip, not a separate control); the three chips are real `<button>`s (≥44×44px, `aria-pressed`, inside `role="group" aria-label="Choose the up-path matrix"`), Tab-reachable, activated with Enter/Space or tap. A miss fills the blank with the picked chip name, shows only that chip's pencil nudge, and leaves every chip live; picking another chip replaces the blank and feedback. A correct pick stamps the mint tick beside the blank and keeps the reveal; all chips stay live, and any later tap keeps the reveal. Retries are free. Never a red mark, a cross glyph or a scolding word; state is carried by text + drawn tick.

- **Python snippet:** `lesson4/swiglu.py` — expected output: `(5, 64) -0.003`.
  ```python
  # swiglu.py — gated feed-forward in Tiny Llama: 64 -> 176 -> 64, x (5, 64)
  import numpy as np
  rng = np.random.default_rng(0)
  T, C, F = 5, 64, 176

  def silu(z):
      s = 1 / (1 + np.exp(-z))        # sigmoid kept in its own variable
      return z * s

  w_gate = rng.standard_normal((C, F)) * 0.02
  w_up   = rng.standard_normal((C, F)) * 0.02
  w_down = rng.standard_normal((F, C)) * 0.02
  x = rng.standard_normal((T, C))
  gate = silu(x @ w_gate)             # (5, 176)
  up   = x @ w_up                     # (5, 176)
  h    = (gate * up) @ w_down         # (5, 64)
  print(h.shape, round(float(h[0, 0]), 3))
  ```
  - Point at: **`gate = silu(x @ w_gate)`** (the gated path: SiLU multiplies each gate value by its own sigmoid, `s` kept separate so it is never confused with a matrix) and **`h = (gate * up) @ w_down`** (the elementwise product of the two 176-wide paths, then the down matrix narrowing back to 64; no biases on any of the three).

- **Numbers:** provenance in brackets.
  - Tiny dims: `T = 5`, `C = 64`, `F = 176`, seed `0` [snippet]. One matrix `64 × 176 = 11,264`; trio `3 × 11,264 = 33,792` per Tiny layer [data.ts `TINY.layerFfn`; brief breakdown]. `hidden 176` [data.ts `TINY.hidden`].
  - 8B dims: `d_model 4,096`, `hidden 14,336` [data.ts `LLAMA3_8B`]; each matrix `4,096 × 14,336 = 58,720,256`; trio `3 × 58,720,256 = 176,160,768` per layer [data.ts `LLAMA3_8B.layerFfn`; brief breakdown; arithmetic verified]. No biases in Tiny or 8B [brief canon].
  - Snippet run (seed 0; draws in order `w_gate`, `w_up`, `w_down`, `x`, all `standard_normal × 0.02` except `x` unscaled): `h.shape = (5, 64)`, `h[0, 0] = −0.0027138…` shown as **`−0.003`** [snippet run; probe run]. Gate range ≈ −0.168…0.366, up range ≈ −0.431…0.499 [probe; not shown in UI].
  - Readouts: `Gain ×1.00` at default faders (1.0 × 1.0 × 1.0) and `Gain ×0.00` when gate off [interaction state arithmetic]. `SiLU: z × sigmoid(z)` [brief convention `silu(z) = z * sigmoid(z)`].
  - Check answer `w_up` [matrix row]; miss chips `w_gate`, `w_down` [check].

- **Hand-drawn details:**
  1. A physical **sluice shutter** on the GATE channel — brass frame, ribbed lift handle, a painted waterline mark — that visibly drops shut when `Gate flow` turns off, so "gate decides how much flows" is a shutter, not a label.
  2. A pencil **×** junction ring with a small circled zero sketched beside it when the gate closes, plus the hand note **`Gate off · product zero · edit silent`** — the silent down channel is visible, not just stated.
  3. A torn patch slip with three lines of mono text held by two angled tape strips, with the blank drawn as a pencilled rectangle that a chip physically lands in.
  4. A small rubber-stamp rectangle **`no biases`** stamped at an angle next to `w_down`, repeated in the matrix ledger as **`no biases in any of the three`**.

- **Avoid:** the GPT-2 4.0 organ-pipe dimmer bank, the GELU-vs-ReLU curve, a negative-leak story or any GELU mention; drawing a function plot for SiLU (the sluice gate and formula plate carry it); calling the faders real Llama parameters — they are flow controls, unity 1.0 is the real block; implying the feed adds to the residual here (that is 4.1); adding biases; using a compressor-style VU needle (belongs to 2.1) or a card grid; letting a miss lock the chips or using a cross/red mark; showing rounded scaled `h[0,0]` values not pinned in Numbers (keep `−0.003` as the unity plate only and show gain separately).

- **Implementation hints:** `src/llama3/chapters/lesson4/Ch4_0SwiGlu.tsx`; local helpers in `lesson4/parts.tsx` (shared with 4.1–4.3). State: `view: 'desk' | 'matrices'`, `gateOn: boolean`, `gateLevel/upLevel/downLevel: number`, `picked: null | 'w_up' | 'w_gate' | 'w_down'`, `solved: boolean`. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `Slider` from `../../../components/Slider`; `Toggle` from `../../../components/Toggle`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` (stable seeds `ll4-0-desk`, `ll4-0-sluice`, `ll4-0-x`, `ll4-0-prod`, `ll4-0-patch`, etc.); `TINY, LLAMA3_8B, fmt` from `../../data`; `./lesson.css`. Do not use heavy CSS bouncy springs; gate movement is a 180ms transform gated inside `@media (prefers-reduced-motion: no-preference)`. Root class `ll4-0` with `container-type: inline-size`; all classes/keyframes prefixed `.ll4-` (e.g. `.ll4-desk`, `.ll4-sluice`, `.ll4-patch`, `@keyframes ll4-flow`). Vertical faders: draw the rail and brass knob, overlay a native `<input type="range">` rotated or styled with `writing-mode: vertical-lr; direction: rtl` at ≥480px and horizontal at 350px and below; always keep the native input focusable with a ≥44px hit height. Use `role="switch"` via `Toggle` for `Gate flow`; chips are real `<button aria-pressed>`s and the blank is a plain display slot; live feedback goes in `.ll4-live`. Verify the snippet output `(5, 64) -0.003` matches `swiglu.py`.

---

## 4.1 — Block · "Normalise, look, add. Again."

- **Intro (one line, shown under the title):** A Llama block is two pre-norm sublayers: grouped attention, then SwiGLU, each added back to the stream.

- **Why this, now:** We have the two sublayers now — grouped attention reads across seats, and the SwiGLU feed works each token alone. The block's job is to join them without replacing the stream: each sublayer reads a normalised copy, writes an edit, and the edit is added back to the untouched original. Seeing where the two RMSNorm valves sit is the whole difference between pre-norm and post-norm.

- **Main visual:** Stage 608px wide, ~440px tall. One hand-drawn **plywood plumbing panel** (~504×330px, the chapter's only container panel, brass corner screws, taped label **`Sublayer plumbing · one Llama block`**) sits on the page; to its right at 608px, with a ~16px gap, stands a **vertical signal meter** (~72×300px). Below both, directly on the page, sit the RUN lever and the check's three mini-diagrams.
  - **Inside the panel — two stacked hose circuits** sharing one stream:
    - **Row 1: `1 · Grouped attention`.** A brass manifold block labelled **`attn`** sits mid-row. From the left inlet **`x (5, 64)`**, the flow reaches a T-junction: the lower branch is a **fat ribbed pen-blue rubber hose** labelled **`residual x (unchanged)`** that runs under the manifold straight to a brass **`+`** junction; the upper branch passes a brass **socket** labelled **`BEFORE · reads x`**, which holds the hexagonal brass plug **`RMSNorm g1`** (default), then enters the `attn` manifold, then its output pipe meets the `+` junction. On the pipe leaving `+` sits the second brass socket labelled **`AFTER · reads x + edit`** (empty by default). After that pipe, an elbow drops down into Row 2.
    - **Row 2: `2 · SwiGLU feed`.** Same plumbing: the stream enters at left; lower residual hose labelled **`residual x (unchanged)`** arcs under the **`swiglu`** manifold to a second **`+`** junction; upper branch holds socket **`BEFORE · reads x`** with plug **`RMSNorm g2`** (default), then `swiglu`, then joins `+`; socket **`AFTER · reads x + edit`** sits on the exit pipe (empty by default). The exit elbow climbs to the right-side outlet tag **`out (5, 64) → next block`**.
    - **Plug placement visual:** when a plug is seated in `BEFORE`, the `AFTER` socket is an open dark brass ring and the pipe runs `x → [norm plug] → manifold → + → out`. When moved to `AFTER`, the `BEFORE` socket is open, the manifold reads raw `x`, and the exit pipe runs `+ → [norm plug] → out`. The residual hose never moves — it always carries the untouched `x` into `+`.
  - **RUN lever:** sits below the panel and meter, aligned to the right edge at wide widths and full width at narrow widths — a chunky brass knife-lever button labelled **`RUN`** with a small engraved note **`press to run`**; up = ready, down = ran. Pressing it (Enter/Space/tap) throws the lever down and settles the gauge. Moving any plug resets the lever to up and dims the gauge readout.
  - **Vertical signal meter** (right of panel at 608px, below panel at narrower widths): a tall glass tube gauge with ink ticks **`6, 7, 8, 9, 10`** labelled **`signal meter · mean row L2 norm`**; a pencil dash at **`8.576`** labelled **`start`**; a bracket at **`8`** labelled **`√64 = 8`**; a marker needle / fill column and top numeric tag showing `after 2 blocks: —` before RUN, then the reading. Tiny label **`toy check · seed 0`** under the gauge.
  - **Status line** under the panel (body font): exact strings in Interaction.
  - **Animation:** pressing RUN draws a 320ms pen-blue flow pulse along the hoses and the gauge needle settles to the reading (≤320ms); moving a plug lifts and re-seats it in 160ms while the residual hose stays put; lever throws in 150ms. **Reduced-motion pose:** both plugs already seated in `BEFORE` sockets, residual hoses fully drawn, lever up, gauge needle parked at the pencil `start 8.576` mark with readout `after 2 blocks: —`, status line `Press RUN to read the meter.`; pressing RUN jumps the lever down and needle straight to the result with no pulse or travel, and moves plugs instantly.
  - **480px:** panel ~360px wide with the vertical gauge (~64px wide) still beside it on the right; hoses shorten; socket labels wrap to two lines; check mini-diagrams remain a three-column row; status line full width.
  - **350px:** single column: panel full width (~318px); each row simplifies to a clean vertical stack of labels/hardware: `[x] → BEFORE socket → norm plug → attn → + (residual hose from x) → AFTER socket → out`; residual hoses draw as a right-side pen-blue side rail arcing around the manifold. RUN lever full width below panel; gauge becomes a horizontal tube gauge under the lever (ticks 6–10, needle vertical) with readout tag; check mini-diagrams stack one per row, numbered 1–3.
  - **280px:** panel full width (~248px); transformer blocks and sockets use full-width rows (label above part), residual hose drawn as a narrow pen-blue right rail labelled **`residual x`**; plugs are 44px round brass buttons; socket labels shorten only by wrapping (never reword); RUN lever full width 44px tall; gauge horizontal 248px wide with ticks 6, 8, 10 labelled and a readout line beneath; three mini-diagrams stack vertically full width, each at least 56px tall.

- **Interaction:**
  - **Initial state:** `placement = { attn: 'before', feed: 'before' }` (Llama 3's pre-norm wiring), `ran = false`; status line `Press RUN to read the meter.`; gauge readout `after 2 blocks: —`, needle at pencil `start 8.576`; check unanswered.
  - **Controls:**
    1. **Brass plugs / sockets (two norms):** for each sublayer, the plug **`RMSNorm g1`** / **`RMSNorm g2`** is a real `<button role="switch" aria-checked={placement === 'before'}>` labelled e.g. `RMSNorm 1 placement: before sublayer` (checked) / `after add` (unchecked); clicking/tapping/Enter/Space toggles between sockets. Each plug also supports pointer drag (pointer capture) onto the visible sockets, each of which is a real `<button>` (`Socket BEFORE for RMSNorm 1`, `Socket AFTER for RMSNorm 1`) with ≥44px hit area; tapping a socket seats the plug there. Dragging is never required. Changing any placement sets `ran = false`, pops the RUN lever up, dims the gauge readout to `after 2 blocks: —`, and sets status to `Wiring changed — press RUN.`
    2. **RUN lever:** a real `<button>` labelled `RUN` (≥44px tall, thick brass lever); press/Enter/Space sets `ran = true`, throws the lever down, and updates the gauge and status line to the pinned reading for the current `(attn, feed)` placement. Focus stays on the lever.
  - **State transitions / pinned readings:** running the two-block toy wiring with the snippet's seed-0 weights gives exactly four readings (hardcode these; see Numbers):

    | Attention norm | Feed norm | Gauge readout `after 2 blocks` | Status line |
    | --- | --- | --- | --- |
    | before | before | `8.752` | `Pre-norm, as Llama 3 wires it: both norms read the stream first. Row norm 8.576 → 8.752 after two blocks.` |
    | before | after | `8.000` | `Attention reads a normalised copy; the feed's norm sits after its add and pins the row norm at 8.000.` |
    | after | before | `8.001` | `Attention's norm sits after its add; the feed still reads a normalised copy. Row norm ends at 8.001.` |
    | after | after | `8.000` | `Both norms sit after their adds, re-scaling every sum: row norm pinned at 8.000.` |

  - **Gauge geometry:** linear scale 6.0–10.0; tick marks at 6, 7, 8, 9, 10; pencil `start` mark at 8.576; bracket at 8 (`√64 = 8`); needle angle = `(value − 6) / 4` of the arc/tube span; readout text is always present so the needle is never the only carrier. Before RUN, needle rests at 8.576 with `—` readout.
  - **Keyboard and tap fallbacks:** plugs, sockets and RUN are real buttons; plugs expose `role="switch"` and `aria-checked`; sockets expose `aria-pressed`; no gesture depends on drag; focus rings from the shell; gauge SVG has `role="img"` and `aria-label` updated to `Signal meter, mean row norm after two blocks: 8.752, start 8.576`.
  - **aria-live:** one `.ll4-live` `role="status" aria-live="polite"` live node receives only the message that just changed (status line or check feedback); the visible status line and check feedback slots mirror that string as plain text, so nothing is double-announced.

- **Copy:**
  - Intro: *"A Llama block is two pre-norm sublayers: grouped attention, then SwiGLU, each added back to the stream."*
  - Paragraph 1 (body, above the panel on the left): *"One block runs two sublayers in a row. First attention looks across positions; then the SwiGLU feed lets each token think alone. Each sublayer reads a normalised copy of the stream and adds its edit back to the untouched original."*
  - Paragraph 2 (body, below the panel above the check diagrams): *"That is pre-norm: each RMSNorm sits at the entrance, not after the add. Tiny Llama stacks two blocks; Llama 3 8B stacks thirty-two."*
  - Caption / bridge at the end: *"Next: stack the blocks and open the separate output head."*
  - Labels: **`Sublayer plumbing · one Llama block`**, **`x (5, 64)`**, **`residual x (unchanged)`**, **`1 · Grouped attention`**, **`2 · SwiGLU feed`**, **`attn`**, **`swiglu`**, **`+`**, **`BEFORE · reads x`**, **`AFTER · reads x + edit`**, **`RMSNorm g1`**, **`RMSNorm g2`**, **`out (5, 64) → next block`**, **`RUN`**, **`press to run`**, **`signal meter · mean row L2 norm`**, **`6`**, **`7`**, **`8`**, **`9`**, **`10`**, **`start 8.576`**, **`√64 = 8`**, **`after 2 blocks: —`**, **`after 2 blocks: 8.752`**, **`toy check · seed 0`**, **`ran`**.
  - **Prose count:** 90 words (intro + two paragraphs + bridge), excluding labels, status/feedback strings, code and check copy.

- **Check yourself:**
  - **Format:** tap-a-mini-diagram — three small hose-style schematic buttons in a row on a torn strip below the panel, numbered **1**, **2**, **3** in hand-drawn circles (the numerals are text, not colour), each with its formula caption printed beneath the tiny drawing.
  - **Placement:** directly below the panel/status line and above the Python snippet.
  - **Exact prompt (hand-lettered margin above the strip):** **"Which mini-diagram shows how attention joins?"**
  - **Diagrams / answer (order is binding: left→right at ≥480px, top→bottom at ≤350px):**
    1. **Diagram 1 — `attn(rmsnorm(x))`:** mini drawing shows `x → norm → attn → out` with no residual hose back to a `+`.
    2. **Diagram 2 — `x + attn(rmsnorm(x))`:** mini drawing shows `x` splitting: one branch through `norm → attn → +`, one residual hose straight to `+`. **Correct.**
    3. **Diagram 3 — `rmsnorm(x + attn(x))`:** mini drawing shows raw `x` into `attn`, `+` with residual `x`, then `norm` on the exit pipe.
  - **Reveal on Diagram 2 (aria-live, polite):** mint drawn tick stamped on diagram 2; body text: **"Diagram 2: attention reads rmsnorm(x), and its edit is added back to the untouched x."**
  - **Gentle nudge on Diagram 1 (hand face, ≤10 words, same live region):** **"No residual add here: attention's edit would replace x."**
  - **Gentle nudge on Diagram 3 (hand face, ≤10 words, same live region):** **"That is post-norm. Llama 3 reads a normalised x first."**
  - **Keyboard / tap / retries:** each mini-diagram is a real `<button aria-pressed>` (≥44px tall, ≥96px wide at 280px, full width if stacked) in `role="group" aria-label="Which wiring joins attention?"`, accessible name includes number and formula, e.g. `Diagram 2: x plus attn of rmsnorm of x`; Enter/Space/tap selects. Misses show only that diagram's hand-written nudge and leave all three diagrams live; picking another replaces the feedback. Correct stamps diagram 2 with the drawn tick and keeps the explanation; all diagrams stay live and any later tap keeps the reveal. Never a red mark, a cross glyph or a scolding word. Retries are free and the answer is reachable by retry.

- **Python snippet:** `lesson4/block.py` — expected output: `(5, 64) 8.576 8.752`.
  ```python
  # block.py — two pre-norm blocks around one 5-token row: x (5, 64) -> (5, 64)
  import numpy as np
  rng, T, C, F = np.random.default_rng(0), 5, 64, 176
  def rmsnorm(x, g, eps=1e-5):
      return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
  def silu(z): s = 1 / (1 + np.exp(-z)); return z * s
  def attn(x):                                  # toy stand-in for 3.3's grouped attention
      s = x @ x.T / np.sqrt(C) + np.triu(np.full((T, T), -np.inf), 1)
      a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
      return a @ x @ p['wo']
  p = {k: rng.standard_normal(sh) * 0.02 for k, sh in
       {'w_gate': (C, F), 'w_up': (C, F), 'w_down': (F, C), 'wo': (C, C)}.items()}
  def swiglu(x):
      gate = silu(x @ p['w_gate']); return (gate * (x @ p['w_up'])) @ p['w_down']
  x = rng.standard_normal((T, C)); before = np.linalg.norm(x, axis=-1).mean()
  for _ in range(2):
      x = x + attn(rmsnorm(x, np.ones(C))); x = x + swiglu(rmsnorm(x, np.ones(C)))
  print(x.shape, round(float(before), 3), round(float(np.linalg.norm(x, axis=-1).mean()), 3))
  ```
  - Point at: **`x = x + attn(rmsnorm(x, ...)); x = x + swiglu(rmsnorm(x, ...))`** (each sublayer reads a normalised copy and the edit is added back to the untouched `x`, twice per block for two blocks) and **`rmsnorm(x, g)`** (`g * x / sqrt(mean(x²) + eps)`: no mean subtraction, no beta; `np.ones(C)` stands in for the learned gains `g1`, `g2`). `attn` is a deliberately small causal stand-in for 3.3's grouped attention so the loop stays inside 18 lines; shapes and norms are the point.

- **Numbers:** provenance in brackets.
  - Tiny dims: `T = 5`, `C = 64`, `H = 4`, `KV = 2`, `D = 16`, `F = 176`, `eps = 1e-5`, `layers = 2` [data.ts `TINY`; brief]. `√64 = 8` [arithmetic: RMSNorm with all-ones gain gives per-row L2 norm `sqrt(C)`].
  - Snippet run (seed 0; draws in order `w_gate (64,176)`, `w_up (64,176)`, `w_down (176,64)`, `wo (64,64)`, all `standard_normal × 0.02`, then `x (5,64)`): mean per-row L2 norm before `8.576`, after two pre-norm blocks `8.752`; output shape `(5, 64)` [snippet run].
  - Four wiring readings (same seed and draw order, toggling each norm before sublayer vs after add; probe run):

    | Wiring | Mean row norm after 2 blocks (rounded) | Exact probe value |
    | --- | --- | --- |
    | before / before (pre-norm) | `8.752` | `8.752151316397775` |
    | before / after | `8.000` | `7.999961684161377` |
    | after / before | `8.001` | `8.000938688076408` |
    | after / after | `8.000` | `7.999960009681258` |

    Hardcode `{bb: 8.752, ba: 8.000, ab: 8.001, aa: 8.000}` for the gauge so the browser never needs to reproduce NumPy's RNG. [probe run of the exact snippet wiring; verified]
  - Snippet code lines: `attn`, `rmsnorm`, `swiglu`, `x`, `g1/g2` stand-in `np.ones(C)`, `-np.inf` causal mask [brief Python conventions; snippet].
  - Check options: `attn(rmsnorm(x))`, `x + attn(rmsnorm(x))`, `rmsnorm(x + attn(x))`; correct diagram 2 [matrix row]; no biases, RMSNorm no mean and no beta [brief canon].

- **Hand-drawn details:**
  1. Two **fat ribbed rubber hoses** (pen-blue double strokes with short rib ticks, ~8px wide) arcing beneath the manifolds from the raw `x` inlet to each `+` junction, labelled **`residual x (unchanged)`** — visibly bypassing the norm plug and the manifold.
  2. Brass **hex plugs** with an etched `g1` / `g2`, seated in a socket ring with two brass pin marks; the empty socket is a dark pencilled hole ringed in ink and labelled `BEFORE · reads x` or `AFTER · reads x + edit`, so moving a plug is a physical re-seat, not a toggle light.
  3. A chunky **knife-lever RUN switch** with pivot screw and a 30° pencil throw arc; after throw, a hand-lettered **`ran`** tag appears beside it and the lever rests down.
  4. Vertical gauge with a pencil scribble **`start 8.576`** and an ink bracket **`√64 = 8`** at the resting norm mark, so pre-norm's gentle `8.576 → 8.752` drift and post-norm's pinned `8.000` are read against the same ruler.

- **Avoid:** GPT-2 4.1's bypass conveyor, cream postcard, workshops or sliding brass ruler gates; 3.2's radio patch bay or any thin cables labelled by head number (hoses are fat, unnumbered, and carry whole 64-wide rows); 5.1's hydraulic valve wall (no pressure dials or reverse-flow arrows); 5.2's kiln chart; claiming pre-norm keeps the row norm fixed (the toy run grows 8.576 → 8.752; post-norm pins it to 8.000); building a 12-layer stabilisation chart (that is GPT-2's beat, not this one's); saying "before the add" while drawing the plug after the sublayer; making drag the only way to move plugs; treating the toy gauge numbers as trained Tiny Llama outputs (label `toy check · seed 0`).

- **Implementation hints:** `src/llama3/chapters/lesson4/Ch4_1Block.tsx`; state: `placement: { attn: 'before' | 'after'; feed: 'before' | 'after' }` (default `before/before`), `ran: boolean`, `drag: null | 'attn' | 'feed'` (pointer drag only; sockets/plug toggle still work without it), `pickedDiagram: 0 | 1 | 2 | null`, `solvedDiagram: boolean`. Pinned readings const `WIRING_READINGS = { bb: 8.752, ba: 8.0, ab: 8.001, aa: 8.0 }` and `START_NORM = 8.576` in `lesson4/parts.tsx`; render every gauge readout with `.toFixed(3)` so the numbers print as `8.000`, `8.001`, `8.752` and match the status strings. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `MarginNote`, `Py` from `../../../gpt2/kit/ui`; `RoughFrame` from `../../../components/Doodle`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`ll4-1-panel`, `ll4-1-hose-a`, `ll4-1-hose-f`, `ll4-1-gauge`, `ll4-1-plug-1`, `ll4-1-plug-2`, `ll4-1-lever`, `ll4-1-diag-1`, `ll4-1-diag-2`, `ll4-1-diag-3`); `TINY` from `../../data`; `./lesson.css`. Root `.ll4-1` with `container-type: inline-size`; all selectors/keyframes prefixed `.ll4-` (keyframes `ll4-flow-pulse`, `ll4-lever-drop`, `ll4-needle`). The plug is a `<button role="switch">`; sockets are `<button>`s; suppress click-after-drag double fire by tracking pointer movement threshold (~6px). The RUN lever uses CSS transition on `transform` only under `@media (prefers-reduced-motion: no-preference)`. The gauge SVG: draw tube, 5 ticks, pencil start dash, bracket, needle group rotated via inline style; include `<title>`/`aria-label` with the live value. One `.ll4-live` `role="status" aria-live="polite"` node (visually hidden if needed) announces only the most recently changed status or check string; mirror it in the visible status-line and check-feedback slots. Do not import `tinyRun.json`.

---

## 4.2 — Head · "Stack, polish, then a separate head."

- **Intro (one line, shown under the title):** Llama 3 stacks 32 blocks, applies one last RMSNorm, and multiplies by a separate output matrix. Nothing is tied.

- **Why this, now:** A block edits rows; depth is just stacking that edit, and at the top the model must turn one 64-number row into scores over the whole vocabulary. GPT-2 reused its embedding table as the output head; Llama 3 does not. Keeping `lm_head` separate is a headline fact you can count: it costs 525,336,576 numbers at 8B and puts the model at 8.03 billion instead of 7.50 billion.

- **Main visual:** Stage 608px wide, ~470px tall, open on the page (no outer card); three columns at 608px with a check strip below.
  - **Left column (~184px): two filing cabinets** side by side, each ~88×176px, drawn as three-drawer filing cabinets with brass pulls and label holders.
    - Cabinet 1: label plate **`emb (128,256 × 4,096)`**, count **`525,336,576`**, small tag **`input lookup`**.
    - Cabinet 2: label plate **`lm_head (128,256 × 4,096)`**, count **`525,336,576`**, small tag **`output scores`**.
    - A hand-lettered banner taped across the tops of both cabinets reads **"Nothing is tied."**
    - When the switch is set to tied (off): cabinet 2 switches to dashed pencil outline with tag **`shares emb rows`** and its count plate reads **`not counted`**, with a pencilled arrow from the `emb` cabinet to the ghosted `lm_head` cabinet; cabinet stays in place (no layout shift).
    - Under the cabinets, a torn **ledger strip**: **`8B total: 8,030,261,248 · 8.03B`** when separate (default) or **`8B total: 7,504,924,672 · 7.50B`** when tied, with a small second line **`Tiny: 125,248 untied · 108,864 tied`** and, only when tied, a pencil tag slotted in at the right **`saved 525,336,576`**.
    - Toggle below the ledger: `Toggle` label **`Output head`**, `offText` **`tied · counterfactual`**, `onText` **`separate · Llama 3`** (checked = separate by default).
  - **Centre column (~196px): the tray stack.** A 4-column × 8-row grid of **32 tray buttons** (each 44×44px, 4px gaps, total 188×380px), each drawn as a shallow wooden/steel file tray front with a lip and its number `1`–`32` hand-inked. A brass cap plate across the top of the stack reads **`g_f · final RMSNorm · 4,096`** with a small polish swirl. Selecting a tray slides its face forward 4px and lays a highlight-yellow stripe across its lip (plus a soft ink ring); all 32 cost the same. Above the grid: **`32 identical trays · 218,112,000 each`**. Below it a readout strip (body font): **`Tray 1 · 218,112,000 = attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192`** updating its tray number on selection; a pen-blue arrow leaves the cap plate toward the meter labelled **`x after g_f →`**.
  - **Right column (~196px): the brass candidate dot-product meter.** An arc dial with ticks **`0, 1, 2, 3`**, needle parked at **`3.00`**, readout plate **`" quiet" · 3.00`**; two incoming pencil arrows labelled **`x after g_f (1, 4,096)`** and **`lm_head row " quiet"`**; small note **`one of 128,256 rows`**. Ticks and numeric tag carry the reading; needle alone never does.
  - **Check strip (below the three columns):** hand-lettered prompt **"Which 8B count does Llama 3 ship?"** above two loose **brass cabinet label plates** (real buttons, ≥44px tall, each ~128×52px with corner screws): Plate A **`7.50B`** with small hand note **`tied`**; Plate B **`8.03B`** with small hand note **`untied`**.
  - **Feedback lines:** ledger feedback sits beneath the toggle (body font); check feedback sits beneath the plates. Both visible slots mirror the chapter's single `.ll4-live` polite live node as plain text (see Interaction).
  - **Animation:** toggling tied/untied cross-fades cabinet 2 between solid ink and dashed pencil (≤220ms) and counts the ledger total over 280ms (only when motion allowed; `usePrefersReducedMotion` guards the JS counter); selecting a tray lifts it 4px (100ms); meter needle draws on once (300ms). **Reduced-motion pose:** separate/untied default fully drawn — both cabinets solid, banner readable, ledger `8,030,261,248`, tray 1 lifted with stripe, meter needle at 3.00, plates unpicked; toggles and tray clicks swap states instantly, numbers jump without counting, needle appears at rest.
  - **480px:** two-column top row: cabinets (170px) left, meter (~260px) right; tray grid moves below full width as **8 columns × 4 rows** (8×44 + 7×4 = 380px wide); tray readout below; ledger + toggle full width; check plates side by side.
  - **350px:** single column: cabinets side by side (~150px wide each, ~140px tall; banner above them), ledger strip + toggle, tray grid **6 columns × 6 rows** (last row holds 2 trays; 6×44 + 5×4 = 284px wide, centered), tray readout (wraps), meter compact full width (~86px tall arc), check plates side by side (~160px wide each, 52px tall).
  - **280px:** cabinets side by side at 132px wide each (8px gap, fits 272px) with plates wrapping (`emb`, `(128,256 × 4,096)`, `525,336,576`); banner above; ledger, toggle, tray grid **6 columns × 6 rows with 2px gaps** (6×44 + 5×2 = 274px, fits 280px), tray readout below; meter full width with readout plate and ticks stacked; check plates stack vertically full width, each ≥44px tall; no horizontal page overflow.

- **Interaction:**
  - **Initial state:** `separate = true` (untied as Llama 3 ships), `tray = 1`, check unanswered; ledger `8B total: 8,030,261,248 · 8.03B`; feedback line `Separate tables, as Llama 3 ships: 1,050,673,152 for emb + lm_head, and 8,030,261,248 in total.`
  - **Controls:**
    1. **Output head switch** (`Toggle`, `role="switch"`, label `Output head`, states `tied · counterfactual` / `separate · Llama 3`): off (tied) turns cabinet 2 into the dashed ghost with `shares emb rows` / `not counted`, ledger total becomes `7,504,924,672 · 7.50B`, saving tag `saved 525,336,576`; on restores separate numbers. Feedback line updates to `Tied counterfactual: one table does both jobs, saving 525,336,576 and leaving 7,504,924,672.` (tied) or the default string (separate). The meter and tray counts stay unchanged (head math is the same).
    2. **Tray grid:** 32 real `<button>`s in a roving-tabindex grid (`aria-pressed` on selected; arrow keys move by 1 cell, Home/End jump to tray 1/32, Enter/Space or tap selects). Selecting tray `k` updates the readout `Tray k · 218,112,000 = attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192`; all trays share one count so only the tray number and its lifted visual change. Accessible name: `Tray 12 of 32, 218,112,000 parameters`.
    3. **Check plates:** described under Check yourself.
  - **State transitions:** `separate` swaps the ledger totals and cabinet 2 styling; the check plates stay fixed as options A/B, independent of the toggle. `tray` updates the highlight and readout. Only the message that changes on an action (ledger feedback or check feedback) is written to the single `.ll4-live` polite live node; the visible ledger and check slots mirror that string as plain text, so every change is announced once.
  - **Exact feedback strings:**
    - Separate (default): `Separate tables, as Llama 3 ships: 1,050,673,152 for emb + lm_head, and 8,030,261,248 in total.`
    - Tied: `Tied counterfactual: one table does both jobs, saving 525,336,576 and leaving 7,504,924,672.`
    - Tray readout: `Tray {k} · 218,112,000 = attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192` for `k = 1…32`.
    - Check nudges/reveal: exact strings under Check yourself.
  - **Keyboard and tap fallbacks:** toggle, tray buttons and check plates are real buttons; tray grid supports arrows/Home/End; nothing depends on hover or drag; focus ring from the shell. State is never colour-only: tied ghost uses dashed outline + words `shares emb rows` / `not counted`; selected tray has a stripe, lift, ring and readout text.
  - **aria-live:** one `.ll4-live` `role="status" aria-live="polite"` live node receives only the message that just changed (ledger feedback or check feedback); the visible ledger feedback line and check feedback slot mirror the same text as plain, non-live text, so nothing is double-announced. Tray selection relies on its own button `aria-pressed` state and the visible readout text.

- **Copy:**
  - Intro: *"Llama 3 stacks 32 blocks, applies one last RMSNorm, and multiplies by a separate output matrix. Nothing is tied."*
  - Hand-lettered banner: **"Nothing is tied."**
  - Paragraph 1 (body, above the cabinets/ledger): *"Two tables open the show. `emb` turns token ids into rows; `lm_head` is a second table that scores every possible next token. Llama 3 never ties them together."*
  - Paragraph 2 (body, above the check strip, full width): *"Between them sit 32 identical trays, one per pre-norm block — two trays for Tiny Llama. After the last tray, one RMSNorm polishes the row and the separate head turns it into scores."*
  - Caption / bridge at the end: *"Next: run one prompt through every stage to six odds."*
  - Labels and readouts: **`Nothing is tied.`**, **`emb (128,256 × 4,096)`**, **`lm_head (128,256 × 4,096)`**, **`525,336,576`**, **`input lookup`**, **`output scores`**, **`shares emb rows`**, **`not counted`**, **`8B total: 8,030,261,248 · 8.03B`**, **`8B total: 7,504,924,672 · 7.50B`**, **`Tiny: 125,248 untied · 108,864 tied`**, **`saved 525,336,576`**, **`Output head`** (`tied · counterfactual` / `separate · Llama 3`), **`32 identical trays · 218,112,000 each`**, **`g_f · final RMSNorm · 4,096`**, **`x after g_f →`**, tray numbers **`1`–`32`**, **`Tray 1 · 218,112,000 = attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192`**, meter ticks **`0`**, **`1`**, **`2`**, **`3`**, **`" quiet" · 3.00`**, **`x after g_f (1, 4,096)`**, **`lm_head row " quiet"`**, **`one of 128,256 rows`**, plates **`7.50B`** (**`tied`**) and **`8.03B`** (**`untied`**), prompt **`Which 8B count does Llama 3 ship?`**
  - **Prose count:** 92 words (intro + banner + two paragraphs + bridge), excluding labels, readouts, feedback strings, code and check copy.

- **Check yourself:**
  - **Format:** tap-a-brass-plate — two loose cabinet label plates (not a quiz card) resting below the meter with the hand-lettered prompt above them.
  - **Placement:** check strip beneath the three columns, above the Python snippet; plates sit toward the right at wide widths and stack full width at 280px.
  - **Exact prompt (hand-lettered):** **"Which 8B count does Llama 3 ship?"**
  - **Options / answer:** Plate A **`7.50B`** (`tied`); Plate B **`8.03B`** (`untied`) — **Plate B is correct**.
  - **Reveal on `8.03B` (aria-live, polite):** mint drawn tick stamped into Plate B's corner; body text: **"8.03B = 8,030,261,248: Llama 3 keeps lm_head separate from emb, while tying would save 525,336,576 and land at 7,504,924,672."**
  - **Gentle nudge on `7.50B` (hand face, ≤10 words, same live region):** **"That's the tied counterfactual: Llama 3 keeps `lm_head` separate."**
  - **Keyboard / tap / retries:** both plates are real `<button aria-pressed>`s (≥44px tall, ≥120px wide; stacked full width at 280px) in `role="group" aria-label="Which 8B count does Llama 3 ship?"`, Tab-reachable, Enter/Space/tap activates. A miss shows the nudge and leaves both plates live; tapping the other replaces the feedback. Correct stamps Plate B with the drawn tick and keeps the explanation; both plates stay live and any later tap keeps the reveal; never a red mark, a cross glyph or a scolding word. Answer is independent of the toggle state.

- **Python snippet:** `lesson4/head.py` — expected output: `(1, 5, 64) (1, 5, 256)` then `Tiny 125,248 | 8B 8,030,261,248`.
  ```python
  # head.py — stack 2 blocks, final RMSNorm, untied lm_head
  import numpy as np
  rng = np.random.default_rng(0)
  V, C, L, F = 256, 64, 2, 176
  def rmsnorm(x, g, eps=1e-5): return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
  def block(x, p): return x + rmsnorm(x, p['g']) @ p['w'] @ p['w'].T * 0.02
  def params(V, C, L, H, KV, F):
      D = C // H; attn = 2 * C * C + 2 * C * KV * D
      return 2 * V * C + C + L * (attn + 3 * C * F + 2 * C)
  emb = rng.standard_normal((V, C)) * 0.02
  lm_head = rng.standard_normal((V, C)) * 0.02      # separate, not tied to emb
  blocks = [{'g': np.ones(C), 'w': rng.standard_normal((C, C))} for _ in range(L)]
  x = emb[np.array([[0, 1, 2, 3, 4]])]              # ids (1, 5) -> (1, 5, 64)
  for p in blocks: x = block(x, p)                  # stack the L blocks
  x = rmsnorm(x, np.ones(C))                        # g_f: polish once at the top
  logits = x @ lm_head.T                            # (1, 5, 256)
  print(x.shape, logits.shape)
  print(f"Tiny {params(256, 64, 2, 4, 2, 176):,} | 8B {params(128256, 4096, 32, 32, 8, 14336):,}")
  ```
  - Point at: **`logits = x @ lm_head.T`** (the final polished row `(1, 5, 64)` dots with the separate `lm_head` table `(64, 256)` to give `(1, 5, 256)` logits, no bias) and **`print(f"Tiny {params(...):,} | 8B {params(...):,}")`** (the counter adds `2·V·C` for `emb` + `lm_head`, `C` for `g_f`, and per layer `wq + wk + wv + wo + 3·C·F + 2·C`, reproducing Tiny `125,248` and 8B `8,030,261,248`). `block` is a tiny shape-preserving residual edit standing in for the full block so the stack loop and head stay in focus.

- **Numbers:** provenance in brackets.
  - **Tiny Llama:** `emb` 256×64 = 16,384; `lm_head` 256×64 = 16,384; final norm `g_f` 64; 2 layers × 46,208 = 92,416; total **125,248** [data.ts `TINY`: `emb`, `lmHead`, `finalNorm`, `layers`, `layer`, `layersTotal`, `params`; brief breakdown]. Tied counterfactual for Tiny = `125,248 − 16,384 = 108,864` [derived from data.ts fields; UI ledger line].
  - **Llama 3 8B:** `emb` 128,256×4,096 = 525,336,576; `lm_head` 128,256×4,096 = 525,336,576; both tables `1,050,673,152` [data.ts `LLAMA3_8B.emb`, `lmHead`, arithmetic]. Final norm `g_f` 4,096. Layers: 32 × 218,112,000 = 6,979,584,000 [data.ts `LLAMA3_8B.layer`, `layers`, `layersTotal`]. Total **8,030,261,248** (`8.03B`) [data.ts `LLAMA3_8B.params`]. Tied counterfactual **7,504,924,672** (`7.50B`), saving **525,336,576** (`≈ 525M`) [data.ts `LLAMA3_8B.tiedParams`, `untiedExtra`; brief]. Tray breakdown: attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192 = 218,112,000 [data.ts `LLAMA3_8B.layerAttn`, `layerFfn`, `layerNorms`, `layer`; brief].
  - **Meter:** candidate token `" quiet"` logit `3.0` → readout `3.00` [data.ts `CANONICAL.tokens[0]`, `CANONICAL.logits[0]`; brief canonical table]. `128,256` lm_head rows [data.ts `LLAMA3_8B.vocab`]. Ticks 0–3 [display range].
  - **Snippet run:** `x.shape (1, 5, 64)`, `logits.shape (1, 5, 256)`, `Tiny 125,248`, `8B 8,030,261,248` [snippet run; seed 0; dims `T=5`, `V=256`, `C=64`, `L=2`, `H=4`, `KV=2`, `F=176` for Tiny, `V=128256`, `C=4096`, `L=32`, `H=32`, `KV=8`, `F=14336` for 8B]. Note `fmt` prints integers with commas; `8.03B` and `7.50B` are the shortened labels from the matrix [matrix row; `fmt` contract].
  - **Check:** Plate A `7.50B`, Plate B `8.03B`, correct `8.03B`, reveal `8,030,261,248` vs `7,504,924,672` [matrix row; data.ts].

- **Hand-drawn details:**
  1. A taped paper banner **"Nothing is tied."** strung across the tops of both cabinets with two strips of masking tape — the headline fact as a physical sign, not a subtitle.
  2. When tied, cabinet 2 turns into a **dashed pencil ghost** with a pencilled arrow drawn from the `emb` cabinet to the output socket, and a small slotted tag **`saved 525,336,576`** pushed into the ledger strip — showing the counterfactual saving without changing the real answer.
  3. The **32-tray grid** with one tray lip pulled forward and a highlight-yellow swipe across its number, plus a polish-swirl engraved on the brass **`g_f · final RMSNorm · 4,096`** cap plate.
  4. A bolted **brass arc meter** on the right with a knurled zero screw, handwritten `3.00` tag and two incoming arrows labelled by source row — the meter reads the separate head's product on one candidate row.

- **Avoid:** GPT-2 4.2's drawer tower, voting booth, index cards or tied-to-`wte` headline ("nothing is tied" is the headline here, and the counterfactual is clearly labelled); 2.0's two-sided ticket rack; 4.3's six-card fan; saying Llama 3 shares or copies `emb` rows into `lm_head`; presenting `7.50B` as the shipped count; using `fmt(16.06)` style truncation for losses/GB (use `fmt` only for integer counts); adding a 70B column (6.2 owns 70B) or BF16 sizes; drawing 32 tiny unclickable tray lines (every tray must be a ≥44px button); colour-only tied state (dashed outline + words + `not counted` required); misleading "525M" without the exact `525,336,576` once on stage.

- **Implementation hints:** `src/llama3/chapters/lesson4/Ch4_2Head.tsx`; state: `separate: boolean` (default `true`; Toggle `checked={separate}`), `tray: number` (1–32, default 1), `rovingTray: number` (focus index, default 1), `picked: null | 'tied' | 'untied'`, `solved: boolean`. Data imports: `TINY, LLAMA3_8B, CANONICAL, fmt` from `../../data`; derive totals: `separate ? LLAMA3_8B.params : LLAMA3_8B.tiedParams`, `TINY.params - TINY.lmHead` = 108,864; never retype magic totals. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `Toggle` from `../../../components/Toggle`; `usePrefersReducedMotion` from `../../../home/useReducedMotion` (guards the optional ledger count animation); `roughLine, roughRect, roughEllipse, roughArrow` with stable seeds (`ll4-2-cab-emb`, `ll4-2-cab-head`, `ll4-2-tray-grid`, `ll4-2-meter-arc`, `ll4-2-plate-a`, `ll4-2-plate-b`, `ll4-2-banner`); `./lesson.css`. Root `.ll4-2` with `container-type: inline-size`; all classes/keyframes prefixed `.ll4-` (`@keyframes ll4-tray-lift`, `ll4-ghost-fade`). Tray grid: CSS grid with `grid-template-columns: repeat(4, 44px)` → container queries `@container (max-width: 520px)` 8 columns / `@container (max-width: 400px)` 6 columns (2px gap at ≤320px); each tray `width:44px; height:44px; min-width:44px; min-height:44px`; arrow-key roving tabindex handler computes grid column count from current breakpoint (or use a simple 0..31 index neighbor mapping matching the active column count). One `.ll4-live` `role="status" aria-live="polite"` node (visually hidden if needed) announces only the most recently changed ledger or check string; mirror it in the visible slots. Do not implement the cabinet tied transition as unmount/remount (avoid layout shift).

---

## 4.3 — Dry run · "From ids to six odds."

- **Intro (one line, shown under the title):** Follow a prompt all the way through Tiny Llama and read its six next-token probabilities.

- **Why this, now:** Every piece of the forward pass exists now: byte ids, the embedding lookup, pre-norm blocks, final RMSNorm, untied head, softmax. This chapter is the curtain call — step a real prompt through Tiny Llama's stations, peek at the last seat's 64-number row, then read the canonical six-candidate odds. No training run yet: that is Lesson 5, and its lab JSON is not used here.

- **Main visual:** Stage 608px wide, ~500px tall. One cream **stage manager's cue sheet** (a single paper sheet, ~580×470px, two punched holes at left, a strip of masking tape along the top edge; no boxes nested inside it) sits on the page. On the sheet:
  - **Header:** torn tape note at top-left in Caveat **"22 bytes in, six odds out."**; beside it a small mono slate `prompt: "the harbor at dawn was"` and label **`22 bytes`**.
  - **Cue strip (top, ~64px tall):** six torn ticket tabs in a straight row with short dashed pen-blue stage-blocking arrows between them. Each tab is a real `<button role="tab">` (≥44px tall, ~84px wide) with a big hand number + label and a tiny shape subtitle:
    1. **`1 ids`** — `(1, 22)`
    2. **`2 emb`** — `(1, 22, 64)`
    3. **`3 block 1`** — `(1, 22, 64)`
    4. **`4 block 2`** — `(1, 22, 64)`
    5. **`5 g_f`** — `(1, 22, 64)`
    6. **`6 head`** — `(1, 22, 256)`
    Active tab is pinned with a highlight-yellow tape strip and `aria-selected="true"` / `aria-current="step"`. Below the strip, subtle text buttons **`← Previous cue`** and **`Next cue →`** (real buttons, ≥44px tall; Previous disabled at cue 1, Next disabled at cue 6) allow stepping without touching the tabs.
  - **Station stage (middle, ~150px tall, directly on the sheet, no inner card):**
    1. **`ids`:** a torn ticket strip of 22 byte tiles spelling `t h e ␣ h a r b o r ␣ a t ␣ d a w n ␣ w a s` (space shown as `␣`), with label **`22 raw bytes → ids (1, 22)`** and hand note **`Tiny Llama reads bytes`**.
    2. **`emb`:** formula **`x = emb[ids]`** with shape tags `ids (1, 22)` → **`x (1, 22, 64)`**, a small fan of 64 ticks labelled **`64 numbers per seat`**, and tag **`emb · 16,384`**.
    3. **`block 1`:** a compact horizontal mini-flow strip `rmsnorm → grouped attention → + → rmsnorm → SwiGLU → +` (simple labelled chips/arrows, not the 4.1 plugboard), label **`pre-norm block`**, output tag **`out (1, 22, 64)`**.
    4. **`block 2`:** same mini-flow strip, hand note **`same wiring, fresh weights`**, output tag **`out (1, 22, 64)`**.
    5. **`g_f`:** formula **`x = rmsnorm(x, g_f)`**, tag **`g_f (64,)`**, output shape **`(1, 22, 64)`**; a **peek flap** button labelled **`Peek last row`** (`aria-expanded`, `aria-controls`; becomes **`Hide row`** when open). Closed: a taped paper flap. Open: a hand-drawn strip of **64 vertical ticks** across a pencil zero baseline (positive values rise in ink, negative fall below in pen-blue), readout **`last seat · 64 numbers · RMS 1.000`**, smaller line **`first six: −0.628, 0.154, −0.782, 2.207, −0.663, −0.426`** and a tiny provenance tag **`snippet seed-0 row`**. The 64 heights come from the pinned `ROW64` array in Numbers.
    6. **`head`:** formula **`logits = rmsnorm(x, g_f) @ lm_head.T`**, output **`(1, 22, 256)`**, label **`last seat: 256 scores`**, tag **`lm_head (256 × 64) · 16,384`**; a hand-drawn pen-blue arrow curves down from the `head` line to the envelope labelled **`softmax over six candidates →`**. The arrow is visible only when station 6 is active and is drawn statically (no animation) under reduced motion.
  - **Curtain-call envelope and six-card fan (lower half, ~180px tall):** an opened cream envelope with its torn flap folded down, hand-lettered on the flap **`curtain call · six candidates`**, and a highlight-yellow stripe along the fold. Six candidate cards fan out above the envelope in a gentle arc (rotations `−10°` to `+10°`, ~84×112px each, slight 6px overlap, tokens in Caveat, logit and probability printed clearly). Fixed left→right display order (deliberately not sorted, so the check needs reading):
    ` still` (logit `2.0`, prob `0.156`) · ` loud` (`0.2`, `0.026`) · ` quiet` (`3.0`, `0.424`) · ` bright` (`0.9`, `0.052`) · ` calm` (`2.5`, `0.257`) · ` empty` (`1.4`, `0.086`).
    Under the fan, a small stamp/tag reads **`six odds sum to 1`**. Hand-lettered check prompt sits on the envelope flap above the cards: **"Tap the second-most-likely card."**
  - **Feedback slot:** under the envelope on the sheet's lower margin (hand-face nudges; body-face reveal with mint drawn tick stamped on the correct card and rank numerals 1–6 pencilled on all cards).
  - **Animation:** cue strip arrows draw on load (≤380ms); switching stations cross-fades the station stage (180ms); cue 6 draws the bent arrow to the envelope (200ms); peek flap unfolds (180ms); cards have a tiny 4px lift when cue 6 is first reached (180ms); rank stamps pop on reveal (160ms). **Reduced-motion pose:** complete static cue sheet — cue 1 active (`ids`), full 22-tile byte strip visible, all six cue tabs and shapes visible, envelope open with all six cards already fanned and readable, check prompt visible, peek flap closed, no arrows mid-draw; every station change, flap open/close and stamp appears instantly with no animations or transitions.
  - **480px:** cue strip stays 6 tabs across but narrower (~68px each, labels may wrap to two lines: `block 1`); stage height auto (~160px); six cards shrink to ~72×100px with 4px overlap, still one arc; envelope ~420px wide; fonts for probabilities stay ≥0.8rem; prompt above flap.
  - **350px:** cue strip becomes a 3 × 2 grid of tabs in order 1–3 / 4–6 (each ≥44px tall, ~104px wide; no arrow dashes); step buttons full-width split row; station stage full width (22 byte tiles wrap to two rows of 11, tiles 24×26px; peek strip 64 ticks across ~300px; formulas wrap); envelope flap becomes a torn header band above the fan; six cards become a 3-column × 2-row grid (each ~104×84px, token + logit + prob stacked) still in fixed display order left→right, top→bottom.
  - **280px:** cue tabs 3 × 2 grid (~88×44px); step buttons side by side full width (each ~132×44px); stage full width: 22 byte tiles wrap to two rows of 11 (20×24px tiles, `␣` visible), peek strip 64 ticks across 248px (~3.8px pitch), readout wraps; formulas use 0.78rem mono and wrap; card grid becomes **2 columns × 3 rows** (each ~132×64px, ≥44px tall: token in Caveat, `logit 2.0 · prob 0.156` in body/mono), order preserved row-major; envelope flap header band above; no horizontal page overflow (only the code slip may scroll).

- **Interaction:**
  - **Initial state:** `station = 0` (`ids`), `peekOpen = false`, check unanswered; envelope cards already fanned and tappable; cue 1 active.
  - **Controls:**
    1. **Cue tabs (six):** `role="tablist"` with `role="tab"`, `aria-selected`, `tabIndex` roving (0 for active, −1 for others); ←/→ move and select adjacent cues, Home selects cue 1, End selects cue 6; Enter/Space selects the focused tab; click/tap selects directly. Selecting a cue updates the stage content and resets `peekOpen` to false when leaving cue 5.
    2. **Step buttons:** `← Previous cue` / `Next cue →` change `station` by ±1 (clamped 0–5); disabled at ends (`disabled`, native). Not styled as a RUN lever; small text buttons with hand-drawn arrow glyphs as characters `←` / `→`.
    3. **Peek flap (cue 5 only):** `<button aria-expanded={peekOpen} aria-controls="ll4-3-peek">` toggles `peekOpen`; shows `Peek last row` / `Hide row`; opens the 64-tick strip and readout; Enter/Space/tap toggles.
    4. **Six candidate cards:** real `<button>`s for the check, described under Check yourself. Fixed DOM order = fixed display order `[still, loud, quiet, bright, calm, empty]` = `CANONICAL` index order `[2, 5, 0, 4, 1, 3]`.
  - **State transitions:** `station` 0–5 swaps the stage illustration; cue 6 makes the pen-blue arrow to the envelope visible; envelope cards never hide; `peekOpen` opens/closes the tick strip; check picks set `picked` (card id) and `solved` (true only for `calm`).
  - **Feedback strings:** exact nudges/reveal under Check yourself.
  - **Keyboard and tap fallbacks:** every control is a button or tab; no drag, hover-only affordance or scroll-jacking; cards have ≥44px targets at all widths; focus ring from the shell; active cue indicated by tape stripe + `aria-selected` + bold numeral (not colour alone); peek readout text always present.
  - **aria-live:** single `.ll4-live` `aria-live="polite"` region visually holding the check feedback under the envelope; cue changes are communicated by tab semantics (`aria-selected`) and the stage content, not echoed in the live region. Peek toggle is communicated by `aria-expanded` and readout presence.

- **Copy:**
  - Intro: *"Follow a prompt all the way through Tiny Llama and read its six next-token probabilities."*
  - Tape-note heading (Caveat): **"22 bytes in, six odds out."**
  - Paragraph 1 (body, beside the cue sheet header above the cue strip): *"Every piece now takes its cue in one line. The prompt's 22 bytes become rows, two blocks edit them in place, and one last RMSNorm polishes the final seat."*
  - Paragraph 2 (body, above the envelope on the cue sheet or immediately above the sheet at narrow widths): *"A separate head turns that 64-number row into 256 scores. Softmax over the six candidates gives the odds: ` quiet` leads at 0.424; ` calm` follows at 0.257."*
  - Caption / bridge at the end: *"That is the whole forward pass. Next lesson: what those odds cost when the answer is quiet."*
  - Labels and arrow notes: **`22 bytes in, six odds out.`**, **`prompt: "the harbor at dawn was"`**, **`22 bytes`**, cue tabs **`1 ids`**, **`2 emb`**, **`3 block 1`**, **`4 block 2`**, **`5 g_f`**, **`6 head`** with shapes **`(1, 22)`**, **`(1, 22, 64)`**, **`(1, 22, 256)`**; **`← Previous cue`**, **`Next cue →`**; station labels **`22 raw bytes → ids (1, 22)`**, **`Tiny Llama reads bytes`**, **`x = emb[ids]`**, **`x (1, 22, 64)`**, **`64 numbers per seat`**, **`emb · 16,384`**, **`rmsnorm → grouped attention → + → rmsnorm → SwiGLU → +`**, **`pre-norm block`**, **`out (1, 22, 64)`**, **`same wiring, fresh weights`**, **`x = rmsnorm(x, g_f)`**, **`g_f (64,)`**, **`Peek last row`** / **`Hide row`**, **`last seat · 64 numbers · RMS 1.000`**, **`first six: −0.628, 0.154, −0.782, 2.207, −0.663, −0.426`**, **`snippet seed-0 row`**, **`logits = rmsnorm(x, g_f) @ lm_head.T`**, **`(1, 22, 256)`**, **`last seat: 256 scores`**, **`lm_head (256 × 64) · 16,384`**, **`softmax over six candidates →`**, **`curtain call · six candidates`**, six card labels with token/logit/prob (` still` · `2.0` · `0.156`; ` loud` · `0.2` · `0.026`; ` quiet` · `3.0` · `0.424`; ` bright` · `0.9` · `0.052`; ` calm` · `2.5` · `0.257`; ` empty` · `1.4` · `0.086`), **`six odds sum to 1`**, prompt **`Tap the second-most-likely card.`**
  - **Prose count:** 93 words (intro + tape-note heading + two paragraphs + bridge), excluding labels, card values, code and feedback strings.

- **Check yourself:**
  - **Format:** tap-the-card directly on the six fanned candidate cards spilling from the curtain-call envelope (no separate quiz panel). Prompt is hand-lettered on the envelope flap.
  - **Placement:** lower half of the cue sheet, always visible at every station.
  - **Exact prompt:** **"Tap the second-most-likely card."**
  - **Options / answer:** six cards in fixed display order with exact values:
    1. ` still` — logit `2.0`, prob `0.156`
    2. ` loud` — logit `0.2`, prob `0.026`
    3. ` quiet` — logit `3.0`, prob `0.424`
    4. ` bright` — logit `0.9`, prob `0.052`
    5. ` calm` — logit `2.5`, prob `0.257` — **correct**
    6. ` empty` — logit `1.4`, prob `0.086`
  - **Reveal on ` calm` (aria-live, polite):** mint drawn tick stamped on the ` calm` card; rank numerals 1–6 pencilled on all six cards (`1 quiet`, `2 calm`, `3 still`, `4 empty`, `5 bright`, `6 loud`); body text: **"` calm` is second at 0.257, behind ` quiet` at 0.424. Ranking: 0.424 > 0.257 > 0.156 > 0.086 > 0.052 > 0.026."**
  - **Gentle nudge on ` quiet` (hand face, ≤10 words, same live region):** **"Highest at 0.424. Find the runner-up at 0.257."**
  - **Gentle nudge on ` still` (hand face, ≤10 words, same live region):** **"Third at 0.156. The runner-up holds 0.257."**
  - **Gentle nudge on ` empty` (hand face, ≤10 words, same live region):** **"Fourth at 0.086. The second-highest probability is 0.257."**
  - **Gentle nudge on ` bright` (hand face, ≤10 words, same live region):** **"Fifth at 0.052. Aim higher: the runner-up holds 0.257."**
  - **Gentle nudge on ` loud` (hand face, ≤10 words, same live region):** **"Smallest card at 0.026. The runner-up holds 0.257."**
  - **Keyboard / tap / retries:** each card is a real `<button>` with accessible name e.g. ` calm, logit 2.5, probability 0.257` (≥44px in both dimensions at every width; grid 2×3 at 280px), Tab-reachable in DOM order, Enter/Space/tap selects. A miss places only that card's pencil nudge under the envelope and leaves all six cards live; picking another card replaces the nudge with the new nudge or reveal. Correct stamps the mint tick + rank numerals and keeps the reveal; further taps keep the reveal, never a failure state. Never a red mark, a cross glyph or a scolding word. Retries are free.

- **Python snippet:** `lesson4/dryrun.py` — expected output: `logits (1, 5, 256)` then ` quiet [0.424 0.257 0.156 0.086 0.052 0.026] sum: 1.0`.
  ```python
  # dryrun.py — final RMSNorm, untied head, stable softmax over canonical logits
  import numpy as np
  np.set_printoptions(precision=3, suppress=True)
  rng = np.random.default_rng(0)
  V, C = 256, 64
  x = rng.standard_normal((1, 5, C))             # stream after 2 blocks: (1, 5, 64)
  g_f = np.ones(C)
  lm_head = rng.standard_normal((V, C)) * 0.02   # separate head, untied
  def rmsnorm(x, g, eps=1e-5):
      return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
  logits_all = rmsnorm(x, g_f) @ lm_head.T       # (1, 5, 256)
  print("logits", logits_all.shape)
  logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # canonical six, hand-worked
  e = np.exp(logits - logits.max())                     # stable softmax
  probs = e / e.sum()
  names = [" quiet", " calm", " still", " empty", " bright", " loud"]
  print(names[int(probs.argmax())], probs.round(3), "sum:", round(float(probs.sum()), 6))
  ```
  - Point at: **`logits_all = rmsnorm(x, g_f) @ lm_head.T`** (final RMSNorm then the separate head: `(1, 5, 64) @ (64, 256) → (1, 5, 256)`; `x` here is a toy 5-token post-block stream) and **`e = np.exp(logits - logits.max()); probs = e / e.sum()`** (stable softmax over the canonical six logits; the printed array is rounded to three decimals, while `sum: 1.0` is the sum of the unrounded probabilities because the rounded odds sum to 1.001).

- **Numbers:** provenance in brackets.
  - Prompt `"the harbor at dawn was"` = **22 characters** → 22 raw bytes for Tiny Llama (`vocab 256`) → `ids (1, 22)`; after embedding `(1, 22, 64)`; after 2 blocks `(1, 22, 64)`; after `g_f` `(1, 22, 64)`; logits `(1, 22, 256)` [data.ts `PROMPT`, `TINY.vocab`, `TINY.dModel`, `TINY.layers`; brief "22 characters"; canon lab-vs-real tokenizer note]. Tiny `emb` 16,384 and `lm_head` 16,384 [data.ts `TINY.emb`, `TINY.lmHead`]; `g_f (64,)` [data.ts `TINY.finalNorm`].
  - Canonical six (hand-worked table, order ` quiet, calm, still, empty, bright, loud`):
    - logits `[3.0, 2.5, 2.0, 1.4, 0.9, 0.2]` [data.ts `CANONICAL.logits`; brief].
    - probs rounded `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]` [data.ts `CANONICAL.probs`; brief].
    - full probs `[0.423805, 0.257051, 0.155909, 0.085565, 0.051898, 0.025772]`; unrounded sum `1.0`; rounded odds sum to `1.001` by rounding, so say "the six odds sum to 1" and print the unrounded sum [brief; snippet run prints `sum: 1.0`; `softmaxAt(1)` from data.ts gives full precision in UI]. Target is index 0 ` quiet` [data.ts `CANONICAL.target`]; loss/perplexity belong to 5.0 and are not shown here.
    - Reveal ranking `0.424 > 0.257 > 0.156 > 0.086 > 0.052 > 0.026` [matrix row; data.ts].
  - Snippet run (seed 0; `x (1, 5, 64)` drawn first, then `lm_head (256, 64) × 0.02`; `g_f = np.ones(64)`): `logits_all.shape = (1, 5, 256)`; printed ` quiet [0.424 0.257 0.156 0.086 0.052 0.026] sum: 1.0` [snippet run]. Snippet keeps the lesson's 5-token toy stream; the scene uses the prompt's 22 bytes for its station shapes.
  - Peek residual strip (last seat of the toy stream after `rmsnorm(x, g_f)` with `g_f = 1`, seed 0, same draw order as `dryrun.py`): 64 numbers, RMS `1.000`, L2 norm `8.000`, first six `[−0.628, 0.154, −0.782, 2.207, −0.663, −0.426]`, min `−3.550`, max `2.593`; full rounded array `ROW64` (probe run, exact `x` from snippet):

    ```
    [-0.628, 0.154, -0.782, 2.207, -0.663, -0.426, -1.003, -0.326,
     -0.006, 0.722, -0.574, -0.175, -1.333, -0.779, 2.593, 0.98,
     -0.735, -1.258, -0.918, -0.02, 0.033, -0.7, -1.211, 1.338,
     0.425, -0.352, -0.208, -0.498, -2.763, 0.109, -1.007, -0.944,
     -0.602, 0.689, -1.101, -1.35, 0.602, 0.71, -0.902, 0.529,
     -0.274, 0.284, -1.187, 0.784, 1.132, 0.599, 0.525, -3.55,
     0.245, -0.024, -0.138, -0.593, 0.052, 0.388, -0.248, -0.436,
     1.157, -1.04, 0.969, 0.166, -0.757, -0.273, -0.866, 0.635]
    ```

    [probe run of exact 4.3 snippet seed-0 stream; verify RMS = 1.000, norm = 8.000] Label the strip `snippet seed-0 row` so it is not mistaken for a trained model's hidden state.
  - Card display order indices `[2, 5, 0, 4, 1, 3]` into `CANONICAL` (fixed fan order) [blueprint interaction spec]; `six odds sum to 1` [brief].

- **Hand-drawn details:**
  1. A torn **envelope** with its flap folded down and a highlight-yellow tape stripe along the fold, hand-lettered **`curtain call · six candidates`** — the cards physically spill from it in a wide arc, distinct from 1.0's accordion strip and 6.0's glass tubes.
  2. Six cards with slightly curled corners and pencilled drop shadows, each showing token, logit and probability; on a correct answer, numbered **rank stamps 1–6** land in their top corners like stage-call order.
  3. A bent pen-blue stage arrow from the **`6 head`** stage to the envelope labelled **`softmax over six candidates →`**, and short dashed pen-blue arrows between cue tabs along the top of the sheet.
  4. The **peek flap** on the `g_f` station: a taped paper flap that opens to reveal 64 hand-inked ticks around a pencil zero baseline, with a hand under-bracket on `first six`.

- **Avoid:** GPT-2 4.3's control-room snake track, run button, status lamps, luggage-tag shape labels or top-5 bar pane; 4.1's RUN lever or plumbing; 1.0's accordion strip; 6.0's funnel and tubes; importing `tinyRun.json` or showing any trained-run numbers (the lab run belongs to 5.3); claiming the prompt is 5 tokens in the scene (Tiny Llama reads 22 bytes; the snippet's `(1, 5, 256)` is its toy stream); treating the rounded 1.001 sum as an error (state "the six odds sum to 1" and print the unrounded sum 1.0); showing probabilities as colour-only bars; ranking cards sorted left-to-right before the check (fixed display order needs reading); hiding the check at a later station or auto-skipping stations; using loss or perplexity numbers here (5.0 owns them); emoji or tick/cross glyphs.

- **Implementation hints:** `src/llama3/chapters/lesson4/Ch4_3DryRun.tsx`; state: `station: number` (0–5, default 0), `peekOpen: boolean` (false), `picked: string | null` (token word), `solved: boolean`. Data imports: `PROMPT, CANONICAL, TINY, softmaxAt, fmt` from `../../data`; **do not import `tinyRun.json`**. Derive station shapes from `PROMPT.length` (22), `TINY.dModel` (64), `TINY.vocab` (256), `TINY.layers` (2). Card labels: use `CANONICAL.tokens[i]` with `white-space: pre` so leading spaces show (or display in quotes); odds from `CANONICAL.probs[i].toFixed(3)`; logits from `CANONICAL.logits[i].toFixed(1)`; sum tag computed from `softmaxAt(1).reduce((a, b) => a + b, 0)` (shows 1) and never from rounded probs. Fan display order `FAN_ORDER = [2, 5, 0, 4, 1, 3]`. Peek ticks: hardcode `ROW64` const in `lesson4/parts.tsx`; map value `v` to tick height `|v| / 3.55 × 26px` around baseline, up for `v ≥ 0` (ink) and down for `v < 0` (pen-blue); label the row `snippet seed-0 row`. Tabs: `role="tablist"`, roving tabindex, ←/→/Home/End; panels referenced by `aria-controls` / `id`; cue 6 arrow element with `aria-hidden="true"`. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `ShapeTag`, `MarginNote` from `../../../gpt2/kit/ui`; `RoughFrame` optional for the sheet edge, `roughLine, roughRect, roughEllipse, roughArrow` with stable seeds (`ll4-3-sheet`, `ll4-3-envelope`, `ll4-3-card-<idx>`, `ll4-3-peek`, `ll4-3-arrow`, `ll4-3-tab-<n>`); `./lesson.css`. Root `.ll4-3` with `container-type: inline-size`; all classes/keyframes prefixed `.ll4-` (`@keyframes ll4-card-lift`, `ll4-arrow-draw`, `ll4-stamp`). Use CSS transforms for the fan and grid breakpoints; keep DOM order unchanged when switching from the arc fan to the 3×2/2×3 grid so keyboard order stays the fixed fan display order. Motion guarded inside `@media (prefers-reduced-motion: no-preference)`; no JS timers except optional settle; any timer must check `usePrefersReducedMotion()` and clean up on unmount. Single `.ll4-live` polite region under the envelope for check nudges/reveal.
