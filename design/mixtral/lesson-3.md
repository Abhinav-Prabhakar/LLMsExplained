# Lesson 3 — Pick two, weigh them  (tab: "The router")

**Promise:** Each expert is a SwiGLU block; a tiny router scores all 8, keeps the top 2, softmaxes them, and blends their edits.

**Story:** Eight experts sit in every layer, so first we open one bench to see what an expert actually is: a SwiGLU block with a gate (SiLU), an up branch and a down projection, copied eight times with no bias (3.0). Next a tiny auction decides which two benches work on a token: a learned matrix `Wr` scores all 8 experts, the two highest bids win, and softmax runs over only those two logits so the gates sum to 1 (3.1). Then two honey jars pour their edits into one measuring jug — each edit scaled by its gate, blended, and added to the residual stream (3.2). The lesson ends at a sorting bench, reading the whole sparse layer line by line in a short NumPy function and stepping its state across eight expert bins (3.3). The function and its return values carry straight into dispatch, stacking and the selective backward pass.

**Visual world:** The shared notebook desk (`#FBF7EE` paper, `#F4EEE0` paper-2, `#23201C` ink, `#6E675E` pencil, `#F6D64A` highlighter, `#C8462F` marker-red, `#2F5D8C` pen-blue, `#BFE3C6` mint) with four new props and no repeating compositions: (3.0) a chalk-sketched **flour mill** — two feed hoppers (GATE with a curved SiLU chute, UP), a mixing trough, one millstone (DOWN), and a rubber copy stamp; (3.1) an **auction board** — eight bid slips hung on a wire, a cloth winner's purse with two compartments, and a grey-pencil "All-8 first" alternate path; (3.2) **two honey jars** (E0, E2) with chalked lip weights tipped into one graduated measuring jug, and a residual stream line underneath; (3.3) a **sorting bench** — a taped-in ruled code slip, four token slips on a tray, eight numbered expert bins, and four torn step strips underneath for the check. None of these are GPT-2's library/folding screen/reading lamps, Llama 3's tailor mat/slatted shutter/patch bay/microscope, BERT's props, or the other Mixtral chapters' switchboard, ticket roll, clothesline, scale bench, stamp rack, amp, compass, paint tins, market baskets, canteen benches, switch house, back stairs, ledger, S-curve, rain gauges, station board, cable spools, supermarket checkouts, tally sheet or fold-out wiring poster. Tiny Mixtral numbers throughout: `d = 64`, `h = 64`, `E = 8`, `k = 2`; toy snippet shapes `(5, 64)`, `(1, 64)` / `(64, 8)`, `(4, 8)` are labelled as toys beside the real 8x7B shapes.

**Code thread:** Four runnable snippets (`NumPy + stdlib` only, copied verbatim from the BRIEF pack and each run before writing): **S3.0 `expert.py`** (`silu`, `swiglu(x, Wg, Wu, Wd)`); **S3.1 `router.py`** (`softmax`, `argsort` top-2, full-8 vs selected-2 softmax); **S3.2 `blend.py`** (`g`, `E0`, `E2`, `blend`, `resid + blend`, `tensordot` check); **S3.3 `moe_layer.py`** (`silu`, `moe_layer(x, Wr, Wgu, Wd, k=2)` returning `y, logits, top2, gates`). Names are locked to the shared conventions: `x (B, T, d)`, `Wr (d, E)` router, `Wg (d, h)`, `Wu (d, h)`, `Wd (h, d)`, stacked `Wgu (E, 2, d, h)`, `logits (T, E)`, `top2 (T, k)`, `gates (T, k)`, `y (T, d)`, `E = 8` experts, `k = 2`. `moe_layer` is the function Lesson 4 calls per token and Lesson 5 differentiates.

**Real result by the end:** The learner can describe one SwiGLU expert and count its 12,288 parameters, explain why Mixtral applies softmax after keeping the top two (gates sum to 1; all-8 first gives 0.578), blend two gated expert edits and add the blend to the residual stream, and run or explain `moe_layer(x, Wr, Wgu, Wd, k=2)`: `(4, 8)` tokens in, `y (4, 8)`, `logits (4, 8)`, `top2 (4, 2)`, `gates (4, 2)` out, every gate row summing to `1.0`, unchosen expert slots exactly `0.0`, and `y[0] = [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]`.

---

## 3.0 — Expert · "One SwiGLU bench, eight copies."

- **Intro (one line, shown under the title):** Each expert is a full SwiGLU feed-forward block: gate, up, down. Mixtral builds eight separate ones in every layer.

- **Why this, now:** Before choosing between experts we need to know what one expert does. In Mixtral every layer keeps its shared attention and replaces the single dense feed-forward block with eight separate SwiGLU experts. Each expert is small and self-contained: a gate matrix `Wg` followed by SiLU, an up matrix `Wu`, an elementwise product, and a down matrix `Wd`, with no biases. The mill makes the two branches and the elementwise product physical before any router exists.

- **Main visual:** Open desk paper, a flour mill drawn left to right; **no outer frame, no card** (the mill is a single open illustration, not a box around boxes).
  - **608px:** input slip at far left (~74px) labelled `x (5, 64)` with the arrow note `5 tokens, 64 numbers each`; the slip splits into two feed hoppers side by side (~150px each): **GATE** on the left, with a curved chalk **SiLU chute** over its mouth (`SiLU(z) = z / (1 + e⁻ᶻ)`, note `SiLU smooths the gate`) and tags `x @ Wg` / `Wg (64, 64)`; **UP** on the right with tags `x @ Wu` / `Wu (64, 64)`. Both hoppers drop into a **mixing trough** (~220 × 66px) with a dotted `⊗` cross and the label `multiply elementwise` under the formula `silu(x @ Wg) ⊙ (x @ Wu) → (5, 64)`. The trough feeds one **millstone** (~105px wide) labelled **DOWN** (`@ Wd → (5, 64)`, `Wd (64, 64)`), and the millstone pours into output slip `y (5, 64)` (~74px); the flow row fits 608px with 8–10px gaps (74 + 150 + 150 + 105 + 74 + 4 gaps ≈ 583px). Under the mill, a ruled bench strip lists `Wg (64, 64) · Wu (64, 64) · Wd (64, 64) = 12,288 params per bench` and `real: 176,160,768 each`. Below the bench strip, aligned right, a rubber **copy stamp** block reads `1 bench = 12,288 params` or `×8 copies per layer = 98,304`, with the two-end control `1 bench` / `8 benches` beneath it. A small pinned tag reads `no bias`. Station buttons are the actual labels `GATE`, `UP`, `DOWN` (44px tall) sitting on each station; `Send the batch` is a doodle button directly below the input slip. A live readout line under the mill shows the active station's formula, shape and parameter count.
  - **480px:** the mill row tightens (input slip 86px, hoppers ~190px total, millstone 110px, output slip 60px = ~446px + gaps, fits 480px); the bench strip wraps to two lines; copy stamp and toggle sit under the mill; all labels stay visible at 12–13px.
  - **350px:** two rows — row 1: input slip + GATE and UP hoppers side by side; row 2: trough → DOWN millstone → output slip; bench strip wraps under, copy stamp and toggle full-width beneath.
  - **280px:** vertical flow — `x (5, 64)` slip, GATE hopper row full width, UP hopper row full width, trough row, DOWN millstone row, `y (5, 64)` slip; copy stamp and toggle stacked full width; every station label is text (no icon-only buttons); readout wraps with 2-line allowance.
  - **Motion & reduced-motion static pose:** In the default static pose, GATE is active (pen-blue ring + yellow highlighter swipe), the mill is fully drawn with all labels and both branch tags, copies = 1, and the readout reads `GATE · x @ Wg → SiLU · (5, 64) · 4,096 params`. Under `@media (prefers-reduced-motion: no-preference)`, choosing a station gives its ring a 180ms settle and moving flow dashes run along the arrows (400ms, 3 repeats only while `Send the batch` runs); `Send the batch` walks GATE → UP → trough → DOWN → final readout in four 300ms steps with the arrows streaming. Under reduced motion there are no timers or moving dashes: station selection swaps instantly, and `Send the batch` jumps straight to the final readout `y (5, 64) · 12,288 params per bench` (plus `· 8 benches = 98,304` when copies = 8). No information is lost in the reduced pose: all formulas, shapes and counts are always printed as text.

- **Interaction:**
  - **Initial state:** `active = "gate"`, `copies = 1`, `running = false`.
  - **Controls:**
    1. Station buttons `GATE`, `UP`, `DOWN` in a `role="group" aria-label="Choose a mill station"`, each a native `<button aria-pressed>` (44px tall, 10px gap). Selecting one sets `active` and updates the readout: GATE → `GATE · x @ Wg → SiLU · (5, 64) · 4,096 params`; UP → `UP · x @ Wu · (5, 64) · 4,096 params`; DOWN → `DOWN · mixed row @ Wd · (5, 64) · 4,096 params`. The `aria-live="polite"` announcement is: GATE "GATE: x times Wg, then SiLU. Shape (5, 64). 4,096 parameters."; UP "UP: x times Wu. Shape (5, 64). 4,096 parameters."; DOWN "DOWN: the mixed row times Wd. Shape (5, 64). 4,096 parameters."
    2. `Send the batch` native `<button>`: with motion allowed it sets `running = true`, moves the highlight GATE (0ms) → UP (300ms) → trough/⊗ (600ms) → DOWN (900ms), then sets `active = "all"`, `running = false` at 1200ms, with the millstone spilling into `y (5, 64)` and the final readout `y (5, 64) · 12,288 params per bench` (if copies = 8, append `· 8 benches = 98,304`). Announce "Batch done: y has shape (5, 64). 12,288 parameters per bench." (+ " 8 benches: 98,304." when copies = 8). Under reduced motion (`usePrefersReducedMotion()`), no timers are set: the click jumps immediately to the same final state and announcement. The button is `disabled` while running; timeouts are cleared on unmount. No auto-play, no loop.
    3. Copies toggle: `Toggle` (`id="mx3-copies"`, label `"Expert copies"`, `offText="1 bench"`, `onText="8 benches"`, `checked={copies === 8}`). `1 bench` → stamp `1 bench = 12,288 params`, bench total `12,288`; `8 benches` → stamp `×8 copies per layer = 98,304`, bench total `98,304`, seven faint ghost bench outlines appear behind the stamp as a static drawing. Announce "1 bench: 12,288 parameters." / "8 benches: 98,304 expert parameters per layer."
  - **State transitions:** Station taps while `running` are ignored (the running batch finishes; `Send the batch` is disabled while running); `Send the batch` never changes `copies`; the copies toggle never changes `active`; pressing a station after a completed batch returns to that station's readout. When `active === "all"` after a batch all three station buttons read `aria-pressed="false"`. Clicking `Send the batch` at 8 benches replays the flow for the batch and ends with the 8-bench totals.
  - **Keyboard and tap:** every control is a native `<button>`, the `Toggle` switch, or `Send the batch`; Tab/Enter/Space work natively; visible dashed pen-blue focus ring untouched; touch taps do the same; all information is text, never colour alone. The non-interactive mill illustration (SVG layer) carries `role="img"` with an `aria-label` summarising the path: "Flour mill: x (5, 64) feeds GATE (x @ Wg, then SiLU) and UP (x @ Wu); they multiply elementwise in the trough; DOWN (x @ Wd) returns y (5, 64). One bench has 12,288 parameters." The GATE/UP/DOWN buttons are separate HTML buttons in their own `role="group"` outside the `role="img"` element so they stay exposed to assistive tech. Single `aria-live="polite"` status element.

- **Copy:**
  - **Prose (95 words counted, including intro, scene heading, helper, bridge and check prompt):**
    - Intro: "Each expert is a full SwiGLU feed-forward block: gate, up, down. Mixtral builds eight separate ones in every layer."
    - Scene heading (hand-lettered, Caveat, 6 words): "One SwiGLU bench, copied eight times."
    - Paragraph 1 (body font, beneath the hoppers): "A token row arrives with 64 numbers. Gate and up each make 64 new numbers; SiLU smooths the gate, and the two multiply elementwise in the trough."
    - Paragraph 2 (body font, beneath the trough): "One millstone mixes those 64 products back to 64. Gate, up, down: 12,288 weights, no bias."
    - Helper (small body font beside the station buttons): "Tap a station, or send the batch."
    - Bridge (body font, end of chapter): "Eight copies, one per expert. Next: who picks between them?"
    - Check prompt: "Which piece is copied 8 times in every Mixtral layer?"
  - **Labels & diagram text (excluded from count; render code spans in `Py`/monospace, never show backtick glyphs):** `x (5, 64)`; `5 tokens, 64 numbers each`; `GATE`; `UP`; `DOWN`; `SiLU chute`; `SiLU(z) = z / (1 + e⁻ᶻ)`; `x @ Wg`; `x @ Wu`; `Wg (64, 64)`; `Wu (64, 64)`; `Wd (64, 64)`; `silu(x @ Wg) ⊙ (x @ Wu)`; `multiply elementwise`; `@ Wd → (5, 64)`; `y (5, 64)`; `Wg (64, 64) · Wu (64, 64) · Wd (64, 64) = 12,288 params per bench`; `real: 176,160,768 each`; `4,096 params each`; `1 bench = 12,288 params`; `×8 copies per layer = 98,304`; `1 bench` / `8 benches`; `Send the batch`; `no bias`; readout strings `GATE · x @ Wg → SiLU · (5, 64) · 4,096 params`, `UP · x @ Wu · (5, 64) · 4,096 params`, `DOWN · mixed row @ Wd · (5, 64) · 4,096 params`, `y (5, 64) · 12,288 params per bench`; check tags `SwiGLU feed-forward expert`, `GQA attention block`, `Router matrix`; stamp mark `×8`; `Tiny (5, 64) · real y (B, T, 4096)` (small caption under the bench strip).
  - **Handwriting notes (all ≤ 10 words; Patrick Hand only, never sentences):** `SiLU smooths the gate` (4); `4,096 each` (2); `8 × 12,288 = 98,304` (3 words/number groups); `no bias` (2); `one bench = 12,288` (3).

- **Check yourself:** Format: **copy-stamp target pick** — three hanging part tags (buttons) on a short wire in the page flow after the bridge, not a quiz card; the rubber `×8` copy stamp hovers above them and presses onto the chosen tag.
  - **Prompt:** "Which piece is copied 8 times in every Mixtral layer?"
  - **Options / answer:** three tag buttons, each ≥44px tall, 10px apart, in a `role="group" aria-label="Choose the copied piece"`: **`SwiGLU feed-forward expert`** (correct) / `GQA attention block` / `Router matrix`. Tapping a tag presses the `×8` stamp onto it (`aria-pressed="true"` on the chosen tag; the others return to `false`).
  - **On correct:** the stamp lands on the SwiGLU tag with a mint pencil tick; body-font feedback/reveal announces via `aria-live="polite"`: "The SwiGLU expert: gate (SiLU), up, down — 12,288 params each in Tiny, 176,160,768 each in real Mixtral, eight per layer."
  - **Gentle nudges (pencil ring around the chosen tag, no cross, never "Wrong"):**
    - `GQA attention block`: "Attention stays shared — one GQA block per layer."
    - `Router matrix`: "One tiny router per layer (64×8 in Tiny) feeds all eight experts."
  - **Retries open:** all three tags stay enabled; tapping another tag moves the stamp and shows that tag's nudge or the reveal. No stored miss count, no red X, no colour-only state — feedback text names the tag and the stamp mark changes. The feedback sits in body font (Atkinson Hyperlegible), not long handwriting. Keyboard: native `<button>`s, Tab/Enter/Space, `aria-pressed`, single `aria-live="polite"` region; touch taps identical.

- **Python snippet:** S3.0 `expert.py`. Runnable as printed, tested with `python3` + NumPy.

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def swiglu(x, Wg, Wu, Wd):
    return (silu(x @ Wg) * (x @ Wu)) @ Wd        # (T, h) ⊙ (T, h) → (T, d)

T, d, h = 5, 64, 64
rng = np.random.default_rng(0)
Wg, Wu, Wd = (rng.normal(scale=0.1, size=s) for s in ((d, h), (d, h), (h, d)))
x = rng.normal(size=(T, d))                      # 5 tokens, 64 numbers each
y = swiglu(x, Wg, Wu, Wd)
print(y.shape, Wg.size + Wu.size + Wd.size)
```

  - **Expected output (verified with python3 + NumPy):**
    ```text
    (5, 64) 12288
    ```
  - **Point at:** `return (silu(x @ Wg) * (x @ Wu)) @ Wd` — GATE goes through `silu`, then multiplies the UP branch elementwise (not added), and DOWN mixes the 64 products back to 64 numbers; and `Wg.size + Wu.size + Wd.size` — three `64 × 64` matrices = `3 × 4,096 = 12,288` parameters for one bench. No biases anywhere; `x` is 5 tokens × 64 numbers and the seed-0 weights are stand-ins. Show the in-code comment labels as printed (`(T, h) ⊙ (T, h) → (T, d)` and `5 tokens, 64 numbers each`). `CodeBlock` `label="expert.py"` with the verified output string; caption under the slip: `S3.0 · expert.py · one bench`.

- **Numbers:** every value traced to BRIEF.md canon, `src/mixtral/data.ts` (`TINY`, `MIXTRAL_8X7B`), HF config/paper provenance, or the verified snippet run above.
  - Toy dims: `T = 5`, `d = 64` (`TINY.dModel`), `h = 64` (`TINY.expertHidden`), `E = 8` (`TINY.experts`), `k = 2` (`TINY.topK`).
  - Weight shapes: `Wg, Wu, Wd` each `(64, 64)`; 5 inputs → `(5, 64)` at every station and at `y`; product is `(5, 64) ⊙ (5, 64) → (5, 64)`.
  - Parameters per bench: `64 × 64 = 4,096` per matrix; `3 × 4,096 = 12,288`; per layer `8 × 12,288 = 98,304`; 2 layers `196,608` expert params (BRIEF arithmetic; snippet prints `12288`).
  - Real Mixtral 8x7B: `d = 4096`, `h = 14336`; one expert `3 × 4096 × 14336 = 176,160,768`; eight per layer `8 × 176,160,768 = 1,409,286,144`; 32 layers `45,097,156,608` expert params (96.6% of total) — HF `config.json` dims `hidden_size 4096`, `intermediate_size 14336`, `num_local_experts 8`; `hidden_act: silu`; no biases.
  - Router contrast referenced in nudges: Tiny `64 × 8 = 512`; real `4096 × 8 = 32,768` (BRIEF per-layer shared arithmetic; verified `64*8=512`, `4096*8=32768` with python3).
  - Snippet output `(5, 64) 12288` verified by running the exact snippet with python3 + NumPy 2.5.4.
  - Note `y (B, T, 4096)` is the real 8x7B output shape per sublayer addition (Tiny `(B, T, 64)`); shown as a small caption, not used in computation.

- **Hand-drawn details:**
  1. A curved chalk **SiLU chute** drawn over the GATE hopper mouth with a tiny flattened S-stroke and the equation `SiLU(z) = z / (1 + e⁻ᶻ)`, tied by an arrow to the note `SiLU smooths the gate`.
  2. A dotted **`⊗` cross** at the mouth of the mixing trough where GATE and UP meet, underlined by the chalk formula `silu(x @ Wg) ⊙ (x @ Wu)` — carrying the elementwise product meaning.
  3. The **rubber copy stamp** block: `×8 copies per layer = 98,304` inked in marker-red with a double hand-drawn outline, plus seven faint pencilled ghost-bench outlines behind it when `8 benches` is selected, and the pencil arithmetic `8 × 12,288 = 98,304` beneath.
  4. A small pinned tag stamped **`no bias`** clipped beside the mill, and a chalk tally under the bench strip: `4,096 × 3 = 12,288`.

- **Avoid:** GELU/ReLU curves or dimmer banks (GPT-2 organ pipes/dimmers), a three-channel mixing desk (Llama 3), book-press/valve metaphors (BERT); calling an expert a "model"; drawing the branches as added rather than multiplied; showing biases; implying the eight experts share one set of weights; putting the mill inside a bordered card or nested boxes; relying on colour alone to mark the active station; any long sentence in Patrick Hand.

- **Implementation hints:** Builder files `src/mixtral/chapters/lesson3/Ch3_0Expert.tsx` and `lesson.css` (shared within the lesson; optional `parts.tsx`). Import `./lesson.css`; render inside `<main class="chapter">` only (no `<h1>`, no repeated intro). Imports: `TINY, MIXTRAL_8X7B` from `../../data`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `ShapeTag, MarginNote, Py` from `../../../gpt2/kit/ui`; `Toggle` from `../../../components/Toggle`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`mx3-mill-gate`, `mx3-mill-up`, `mx3-mill-trough`, `mx3-mill-down`, `mx3-copy-stamp`, `mx3-silu-chute`); `usePrefersReducedMotion` from `../../../home/useReducedMotion` for the `Send the batch` timers (clear timeout on unmount; when reduced, jump directly to the end state). State: `active: "gate" | "up" | "down" | "all"` (default `"gate"`), `copies: 1 | 8` (default `1`), `running: boolean` (default `false`). Derive `perBench = 3 * TINY.dModel * TINY.expertHidden` (= 12,288), `perLayer = TINY.experts * perBench` (= 98,304), `realPerBench = 3 * MIXTRAL_8X7B.dModel * MIXTRAL_8X7B.expertHidden` (= 176,160,768). Render the mill with positioned HTML/SVG on open paper (no `RoughFrame`/`RoughBox` container). Local CSS classes and `@keyframes` all prefixed `.mx3-`; put every animation/transition inside `@media (prefers-reduced-motion: no-preference)`. Use `container-type: inline-size` on the chapter root with breakpoints ~560px (480 layout), ~400px (350 layout), ~320px (280 layout); CSS grid reflows from the flow row → 2 rows → single column. Buttons ≥44px tall at 608/480px, ≥40px at 350px, ≥36px at 280px with ≥8px gaps; give the shared `Toggle` a ≥44px tap area via `.mx3-` wrapper CSS. Single `aria-live="polite"` status element for both scene and check. Never copy the canonical numbers as literals where `../../data` exports them.

---

## 3.1 — Router · "Eight scores, two winners."

- **Intro (one line, shown under the title):** A tiny learned matrix scores every expert for each token. Keep the top two scores, then softmax only those two.

- **Why this, now:** With eight experts in every layer, something has to choose two for each token. Mixtral's router is just one tiny learned matrix `Wr` of shape `(d, E)`: multiply the token row by it and you get eight logits, one bid per expert. Keep the two highest bids, then run softmax over **only those two** logits so the gates renormalize to sum to 1. Doing softmax over all eight first and then picking two leaves the chosen weights summing to 0.578 — the trap this chapter makes visible. With Tiny `d = 64, E = 8` the router has only 512 numbers; real 8x7B uses 4096 × 8 = 32,768.

- **Main visual:** An auction board on open paper: eight bid slips on a wire, a cloth winner's purse, and a grey-pencil alternate path; **no outer frame, no card, no drum**.
  - **608px:** a two-column spread. Left ~58% (~350px): a gently sagging wire with eight bid-slip buttons in expert order in **2 rows of 4** (each ~72 × 68px, ≥8px gaps), showing the expert id and the canonical logit to one decimal: `E0 2.1`, `E1 0.4`, `E2 1.6`, `E3 −0.3`, `E4 0.9`, `E5 1.2`, `E6 −0.8`, `E7 0.1` (use a true minus glyph `−` in UI). Selected slips get a pencil star and a pen-blue clip; unselected slips hang slightly askew. An arrow from a token-row tag `x (1, 64)` into the wire is labelled `x @ Wr`, with tape tags `Wr (64, 8) · 512 numbers` and `real: Wr (4096, 8) · 32,768`. Right ~42%: the **winner's purse**, a cloth pouch with two labelled compartments and a drawstring; header `Winner's purse`, sub-label `softmax over these two only` (top-2 mode) or `all-8 softmax, two picked` (all-8 mode); compartments show `E0 0.622` and `E2 0.378` with a ruled sum line `sum 1.000` in top-2 mode. Above the board: the mode control (`Toggle`: off `Top-2 then softmax`, on `All-8 first (compare)`), the button `Keep top 2`, and the button `Show all 8 softmax` (`aria-pressed`). Under the wire, full width: the grey-pencil alternate path drawn as a light ruled strip — `All-8 first` → `[0.360, 0.218]` with pencil bracket `sum 0.578 — not Mixtral` and a dashed pencil cross over the bracket, plus the handwritten note `weights don't sum to 1 — not what Mixtral does`. When `Show all 8 softmax` is on, each slip gains a small second line `8-way 0.360` … `8-way 0.049`; in all-8 mode these are always shown and the alternate path gets a marker-red underline instead of a cross.
  - **480px:** board left ~275px with slips in **2 rows of 4** (~60px wide, ≥48px tall), purse right ~180px; alternate path below full width; buttons wrap in one line under the board.
  - **350px:** stacked — slips 2 rows of 4, then purse full width, then alternate path; mode toggle and buttons wrap with ≥8px gaps; every slip ≥44px tall.
  - **280px:** eight full-width score rows (each ~44px tall: `E0 · 2.1` left, chosen star/8-way value right), then purse full width with two compartments side by side (`E0 0.622` / `E2 0.378`) and the sum line, then alternate path strip, then full-width buttons; numeric labels only, no unlabelled dots.
  - **Motion & reduced-motion static pose:** The static pose on load is top-2 mode with experts **0 and 2** nominated, slips 0 and 2 carrying stars and clipped to the purse lines, purse reading `E0 0.622 | E2 0.378` with `sum 1.000`, the grey-pencil `All-8 first` path drawn with `[0.360, 0.218]` and `sum 0.578 — not Mixtral`. Under `@media (prefers-reduced-motion: no-preference)`, a newly nominated slip slides toward its purse slot in ≤300ms and the purse numbers cross-fade in 150ms; switching to all-8 mode fades in the eight values and draws the 0.578 bracket in ≤300ms. Reduced motion: all swaps are instant, no slides or fades; every number and path label is present in the static pose.

- **Interaction:**
  - **Initial state:** `picked = [0, 2]` (in nomination/compartment order), `mode = "top2"`, `showAll = false`. Gate values derive live as `softmax(picked.map((i) => ROUTER.logits[i]))`; full eight-way values derive as `softmax(ROUTER.logits)` (3 dp display matches `ROUTER.fullProbs`).
  - **Controls:**
    1. **Bid slips** (8 native `<button aria-pressed>` in `role="group" aria-label="Nominate two experts"`): tapping an unselected slip appends it; if two are already nominated, the oldest drops and the new slip takes the second slot; tapping a nominated slip removes it. The purse always lists compartments in nomination order, with expert ids printed (`E0 0.622`, `E2 0.378`).
       - Two nominated in top-2 mode, canonical `[0, 2]`: purse `E0 0.622 | E2 0.378`, `sum 1.000`; announcement exact — "Top-2 softmax: 0.622 and 0.378, sum 1.0." Other pairs use the same template, e.g. experts 0 and 5 → "Top-2 softmax: 0.711 and 0.289, sum 1.0." (0.711/0.289 from `softmax([2.1, 1.2])`).
       - One nominated: in top-2 mode the purse shows that expert at `1.000`, the empty compartment as `—`, sum line `1.000`, and sub-label `one slip: weight 1.000`; in all-8 mode it shows that slip's full-8 weight (e.g. `E0 0.360`), empty `—`, and sum line equal to that weight (e.g. `0.360`). Announcement (replace the example's expert id 0 and weight 0.360 with the nominated slip's): top-2 "One slip chosen: expert 0 gets 1.000."; all-8 "All-8 first: expert 0 gets 0.360. Weights don't sum to 1; not what Mixtral does." (No helper prose inside the scene beyond the short helper "Tap two slips to nominate them." shown when fewer than two are selected.)
       - Zero nominated: compartments `— | —`, sum line `—` in either mode; announcement "No slips chosen. Tap up to two slips." (status text only).
    2. **`Keep top 2`** native `<button>`: sets `picked = [0, 2]` in that order, sets `mode = "top2"`, leaves `showAll` unchanged; announcement "Top-2 softmax: 0.622 and 0.378, sum 1.0."
    3. **Mode toggle** (`Toggle`, `id="mx3-mode"`, label `"Router softmax order"`, `offText="Top-2 then softmax"`, `onText="All-8 first (compare)"`, `checked={mode === "all8"}`): in all-8 mode the purse shows the full-8 softmax values of the currently nominated slips, e.g. canonical pair `[0, 2]` → `E0 0.360 | E2 0.218`, bracket `sum 0.578 — not Mixtral`; all eight 8-way values appear under the slips; the grey-pencil path becomes the active reading and its strip mirrors the current selection (for a noncanonical two-slip pair: that pair's two full-8 weights and unrounded sum with bracket `sum {sum} — not Mixtral`; with fewer than two slips, the canonical `[0.360, 0.218]` / `sum 0.578 — not Mixtral` stays dimmed), and the handwritten note `weights don't sum to 1 — not what Mixtral does` is inked in. Announcement canonical: "All-8 first: experts 0 and 2 get 0.360 and 0.218, sum 0.578. Weights don't sum to 1; not what Mixtral does." For another pair, same template with that pair's full-8 values (3 dp) and their sum computed from unrounded weights before `.toFixed(3)` (e.g. experts 5 and 4 → 0.146 and 0.108, exact sum 0.2548 → sum 0.255; the rounded parts add to 0.254). Switching back to top-2 announces the top-2 line for the current selection (the one-slip or zero-slip line when fewer than two are nominated).
    4. **`Show all 8 softmax`** native toggle button (`aria-pressed={showAll || mode === "all8"}`): in top-2 mode it toggles the `8-way` second lines under every bid slip; in all-8 mode the values stay visible, the button stays enabled and reads `aria-pressed="true"`, and tapping it leaves the values on and announces "Full 8-way softmax is already shown in All-8 first mode." Announce on/off in top-2 mode: "Full 8-way softmax: 0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049." / "Full 8-way softmax hidden."
  - **State transitions:** Nominating slips never changes `mode`; the mode toggle leaves `showAll` unchanged and never changes `picked`; `Keep top 2` resets pair and mode and leaves `showAll` unchanged. Rounding is always 3 decimals via `toFixed(3)`; sums use full-precision values before rounding. Canonical full-8 values printed in expert order: `0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049`; selected canonical pair in top-2 mode: `0.622, 0.378` (sum `1.000`); same pair under all-8: `0.360, 0.218` (sum `0.578`).
  - **Keyboard and tap:** all slips, buttons and the mode switch are native controls; Enter/Space activate, Tab moves focus, visible dashed pen-blue focus ring untouched; no drag, no hover-only values. The decorative wire SVG and the non-interactive purse carry `role="img"` summary `aria-label`s; the eight slip buttons sit in their own `role="group"` outside any `role="img"` subtree so they remain exposed to assistive tech. Single `aria-live="polite"` status element shared by scene and check.

- **Copy:**
  - **Prose (106 words counted, including intro, scene heading, helper, bridge and check prompt):**
    - Intro: "A tiny learned matrix scores every expert for each token. Keep the top two scores, then softmax only those two."
    - Scene heading (hand-lettered, Caveat, 8 words): "Eight bids. Two winners. Weigh only those two."
    - Paragraph 1 (body font, under the wire): "A token's row meets the router matrix Wr, once per expert. Each result is a logit: one bid per expert."
    - Paragraph 2 (body font, under the purse): "Keep the two highest bids, then softmax only those two. Their gates sum to 1. Softmax all 8 first and they sum to 0.578."
    - Helper (small body font, shown when fewer than two slips are nominated): "Tap two slips to nominate them."
    - Bridge (body font, end of chapter): "Two gates, two experts. Next: how their edits blend."
    - Check prompt: "Top-2 logits are 2.0 and 1.0. After softmax over only those two, what gate does the 2.0 expert get?"
  - **Labels & diagram text (excluded from count; render code spans in `Py`/monospace, never backtick glyphs):** `E0 2.1`, `E1 0.4`, `E2 1.6`, `E3 −0.3`, `E4 0.9`, `E5 1.2`, `E6 −0.8`, `E7 0.1`; full-8 lines `8-way 0.360`, `8-way 0.066`, `8-way 0.218`, `8-way 0.033`, `8-way 0.108`, `8-way 0.146`, `8-way 0.020`, `8-way 0.049`; `x (1, 64)`; `x @ Wr`; `Wr (64, 8) · 512 numbers`; `real: Wr (4096, 8) · 32,768`; `Winner's purse`; `softmax over these two only`; `all-8 softmax, two picked`; `E0 0.622`; `E2 0.378`; `sum 1.000`; `one slip: weight 1.000`; `E0 0.360`; `E2 0.218`; `sum 0.578 — not Mixtral`; `All-8 first`; `[0.360, 0.218]`; `Show all 8 softmax`; `Keep top 2`; `Top-2 then softmax`; `All-8 first (compare)`; `softmax over only the top two`; check slips `0.731`, `0.881`, `0.500`; slot tag `logit 2.0`.
  - **Handwriting notes (all ≤ 10 words; Patrick Hand only):** `only these two` (3); `62 / 38` (2); `Wr: 64×8 = 512` (3); `sum 0.578 — not Mixtral` (4); `weights don't sum to 1 — not what Mixtral does` (9).

- **Check yourself:** Format: **purse-slip gate pick** — three torn bid slips sitting in the page flow after the bridge, just below the purse, not in a bordered card; drop one slip into the purse's single gate slot.
  - **Prompt:** "Top-2 logits are 2.0 and 1.0. After softmax over only those two, what gate does the 2.0 expert get?"
  - **Options / answer:** three torn slip buttons in a `role="group" aria-label="Choose the gate for the 2.0 expert"`, each ≥44px tall, 10px apart: **`0.731`** (correct) / `0.881` / `0.500`. Tapping a slip drops it into the purse-mouth slot below (`aria-pressed="true"` on the chosen slip; a small `logit 2.0` tag on the slot shows which expert the gate belongs to).
  - **On correct:** the slip sits in the slot with a mint pencil tick and a small `0.731` stamp; body-font feedback/reveal announces via `aria-live="polite"`: "0.731 = e² / (e² + e¹) = e / (e + 1). Softmax over only the top two renormalizes their weights to sum to 1."
  - **Gentle nudges (light pencil ring around the dropped slip, no cross, never "Wrong"; body font):**
    - `0.881`: "That's e²/(e²+e⁰) — the weight if the other logit were 0. Here the gap is 1.0."
    - `0.500`: "Only if the two logits tied. Softmax gives the larger score more than half."
  - **Retries open:** all three slips stay enabled; tapping another slip swaps it into the slot and shows that slip's nudge or the reveal. No miss count, no red X, no colour-only state (numbers are printed on slips and the slot label changes). Keyboard: native `<button>`s, Tab/Enter/Space, `aria-pressed`, single `aria-live="polite"` region; touch taps identical.

- **Python snippet:** S3.1 `router.py`. Runnable as printed, tested with `python3` + NumPy.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1])
top2 = np.argsort(-logits)[:2]                   # [0 2]
full = softmax(logits)
pick = softmax(logits[top2])
print("top-2 experts:", top2)
print("full 8-way:", np.round(full, 3).tolist())
print("all-8 then pick 2:", np.round(full[top2], 3).tolist(), "sum", round(float(full[top2].sum()), 3))
print("pick 2 then softmax:", np.round(pick, 3).tolist(), "sum", round(float(pick.sum()), 3))
```

  - **Expected output (verified with python3 + NumPy):**
    ```text
    top-2 experts: [0 2]
    full 8-way: [0.36, 0.066, 0.218, 0.033, 0.108, 0.146, 0.02, 0.049]
    all-8 then pick 2: [0.36, 0.218] sum 0.578
    pick 2 then softmax: [0.622, 0.378] sum 1.0
    ```
  - **Point at:** `top2 = np.argsort(-logits)[:2]` — `argsort` returns expert **ids** `[0 2]`, not weights; `pick = softmax(logits[top2])` — softmax runs on just those two logits, so `z.max()` and `z.sum()` range over two numbers and the result sums to 1.0; compare `full[top2]` in the third line — softmaxing all 8 first leaves `[0.36, 0.218]` summing to `0.578`, not 1. Show in-code labels `[0 2]` as printed. `CodeBlock` `label="router.py"` with the verified 4-line output.

- **Numbers:** every value traced to BRIEF.md canon ("Canonical router vector"), `src/mixtral/data.ts` (`ROUTER`, `softmax`), HF config / paper provenance, or verified with python3 + NumPy.
  - Canonical router logits: `[2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1]`; top-2 ids `[0, 2]` with scores `2.1` and `1.6`; gates = softmax over `[2.1, 1.6]` = `[0.622459, 0.377541]` → displayed `0.622 / 0.378` (4 dp `0.6225 / 0.3775`); sum `1.0`.
  - Full 8-way softmax: `[0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049]` (3 dp; exact from snippet `[0.360, 0.0658, 0.2183, 0.0327, 0.1084, 0.1464, 0.0198, 0.0487]`); taking experts 0 and 2 from it gives `[0.360, 0.218]` with sum `0.578` (not 1) — canonical contrast, never Mixtral's gate.
  - Nominated-pair examples (computed live with the same `softmax`, verified): experts 0 & 5 (`2.1, 1.2`) → `[0.711, 0.289]`; experts 5 & 4 (`1.2, 0.9`) → `[0.574, 0.426]`, full-8 values `0.146` and `0.108` with unrounded sum `0.2548` → `0.255` (rounded parts add to `0.146 + 0.108 = 0.254`, so always sum unrounded); experts 0 & 1 (`2.1, 0.4`) → `[0.846, 0.154]`; one expert → `1.000`.
  - Check values: `softmax([2.0, 1.0]) = [0.731059, 0.268941]` → `0.731`; `softmax([2.0, 0.0]) = [0.880797, 0.119203]` → `0.881` (the "forgot the second logit is 1.0" trap); tie `softmax([1.0, 1.0]) = [0.5, 0.5]` → `0.500`.
  - Router sizes: Tiny `d × E = 64 × 8 = 512` numbers; real 8x7B `4096 × 8 = 32,768`; no bias (HF config; paper `G(x) = Softmax(TopK(x·Wg))`, `num_local_experts: 8`, `num_experts_per_tok: 2`).
  - Snippet output (4 lines) verified by running the exact snippet with python3 + NumPy.

- **Hand-drawn details:**
  1. Pencil **stars and double rings** on the two winning slips (0 and 2), with their strings drawn converging into the purse mouth and a small arrow token → 8 scores labelled `x @ Wr`.
  2. The purse split inked as a **62 / 38** tag directly above the decimal compartments `0.622 | 0.378`, so the ratio and the exact weights sit side by side.
  3. A **dashed pencil cross** over the `All-8 first` bracket `sum 0.578 — not Mixtral`, with the margin note `weights don't sum to 1 — not what Mixtral does`; in all-8 mode the cross turns into a live marker-red underline.
  4. A small tape tag on the wire: `Wr: 64×8 = 512`, and a pencil bracket around the two winner slips labelled `only these two`.

- **Avoid:** showing full 8-way softmax as Mixtral's gate; raffle drums, samplers, ticket punches or auction gavels (GPT-2/Llama 3/BERT forbidden props); claiming the router has a bias; claiming experts specialize by topic or domain (paper §5 reports no obvious domain specialization); treating `top2` ids as probabilities; saying softmax is applied before top-2; hiding why weights sum to 1; relying on colour alone for selected slips; putting the board inside a card; any "Wrong" or red X in the check.

- **Implementation hints:** Builder files `src/mixtral/chapters/lesson3/Ch3_1Router.tsx` and `lesson.css`. Import `./lesson.css`; render inside `<main class="chapter">` only. Imports: `ROUTER, softmax` from `../../data` (compute `FULL = softmax(ROUTER.logits)` and `gatesFor = (ids: number[]) => softmax(ids.map((i) => ROUTER.logits[i]))`; never retype canonical logits/full probs); `CodeBlock` from `../../../gpt2/kit/CodeBlock` (`label="router.py"`, verified 4-line `output`); `Toggle` from `../../../components/Toggle` (`id="mx3-mode"`, `offText="Top-2 then softmax"`, `onText="All-8 first (compare)"`); `ShapeTag, MarginNote, Py` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`mx3-auction-wire`, `mx3-purse-body`, `mx3-purse-drawstring`, `mx3-slip-string`, `mx3-pencil-bracket`). State: `picked: number[]` (default `[0, 2]`), `mode: "top2" | "all8"` (default `"top2"`), `showAll: boolean` (default `false`). Nomination helper: `if (picked.includes(i)) remove i; else [...picked, i].slice(-2)`. Format every gate/full value with `.toFixed(3)`; sum top-2 as `1.000` when two slips nominated, and sum full-8 from unrounded values before `.toFixed(3)`. No JS timers or autoplay → no `usePrefersReducedMotion` needed; CSS transitions/animations go only inside `@media (prefers-reduced-motion: no-preference)` with the complete static pose defined outside. Local CSS classes and `@keyframes` prefixed `.mx3-`; `container-type: inline-size` on root; breakpoints ~560px (480 layout), ~400px (350 layout), ~320px (280 layout); grid 58/42 (2 rows of 4 slips) → 2 rows of 4 slips beside purse at 480 → stacked at 350 → 8 vertical rows at 280. Targets ≥44px at 608/480px, ≥40px at 350px, ≥36px at 280px, gap ≥8px; wrap the shared `Toggle` in a `.mx3-` container so its switch row has a ≥44px tap area. Single `aria-live="polite"` status element.

---

## 3.2 — Blend · "Two answers, weighted and added."

- **Intro (one line, shown under the title):** Two weights set the mix. Each chosen expert returns a 64-number edit; blend both and add the result to the stream.

- **Why this, now:** The router has picked two experts and given each a gate summing to 1. Each chosen expert runs its SwiGLU bench on the token row and returns a 64-number edit, the same width as the residual stream. Mixtral scales each edit by its gate, adds the two scaled edits into one blend (`g0·E0 + g1·E2`), and adds that blend to the token's arriving row. Weighting before adding is what makes this a convex mix that keeps the stream's scale; a straight unweighted add (`E0 + E2`) is not a mix. The next chapter writes this exact step inside `moe_layer`.

- **Main visual:** Open paper bench with two honey jars, one measuring jug and a residual stream line; **no outer frame, no card, no faders or knobs**.
  - **608px:** upper stage in three columns: jar **E0** left (~170px wide), measuring jug centre (~150px), jar **E2** right (~170px). Each jar is a glass jar with honey level proportional to its gate, tilted inward with a drawn pour stream into the jug. Jar lip chalk labels: `E0` + `g0 = 0.6225` (left), `E2` + `g1 = 0.3775` (right); vector tag under each jar: `E0 [1.2, -0.4, 0.7, 0.3]`, `E2 [-0.6, 0.8, 0.2, -0.5]`, with pencil note `first 4 of 64 numbers`. Pour streams are labelled `× 0.6225` and `× 0.3775` (when straight add is on: `× 1` and `× 1` with text tag `gates bypassed` on the jar lips). The jug has graduation ticks and a reading window: header `blend = g0·E0 + g1·E2`, mono row `[0.5205, 0.053, 0.5112, -0.002]`, bracket `g0 + g1 = 1`. When straight add is on, the jug row reads `[0.6, 0.4, 0.9, -0.2]` and the handwritten note `sums to 1? no — not a mix` appears beside the jug. Lower stage, full width: a horizontal residual stream line drawn as a double pencil rail. On it: a tag `resid [0.5, 0.5, -0.5, -0.5]` arriving from the left, a hand-drawn `+` junction where an arrow from the jug drops (labelled `edit lands on stream`), and a stream readout `new stream = resid + blend` with mono row `[1.02, 0.553, 0.011, -0.502]` on the right. Controls below/right: `g0` slider (`0` to `1`, step `0.0005`, default `0.6225`, ends `0 (all E2)` / `1 (all E0)` and live readout `g0 = 0.6225`), live formula `g1 = 1 − g0` with `g1 = 0.3775`, button `Reset to router gates`, Toggle `Weighted blend` / `Straight add`, Toggle `Blend only` / `Add residual`.
  - **480px:** jars narrow to ~130px each with jug ~120px in one row; vector tags wrap to 2×2 numeric pairs under each jar; stream line full width beneath; controls in a two-column wrap under the stream.
  - **350px:** stacked — E0 and E2 jars side by side, jug below full width with pour arrows pointing down into it, stream line below, controls stacked full width; pour labels stay beside each stream; labels E0 and E2 always visible.
  - **280px:** numeric rows full width, each row labelled: `E0 · g0 0.6225` with `[1.2, -0.4, 0.7, 0.3]` in a 2×2 wrap; `E2 · g1 0.3775` with `[-0.6, 0.8, 0.2, -0.5]`; `jug blend` with the 4-number row wrapped 2×2; `resid` row; `stream` row; small jar/jug sketches (each ≤72px tall) sit above their rows purely as illustration and carry `aria-hidden`; slider and toggles full width, ≥44px targets; labels E0/E2 never dropped.
  - **Motion & reduced-motion static pose:** Static pose on load: `g0 = 0.6225`, `g1 = 0.3775`, weighted blend, residual on; both jars tilted with chalk lips `0.6225` / `0.3775`, jug reading `[0.5205, 0.053, 0.5112, -0.002]`, `g0 + g1 = 1`, stream reading `[1.02, 0.553, 0.011, -0.502]`, residual `[0.5, 0.5, -0.5, -0.5]`. Under `@media (prefers-reduced-motion: no-preference)` only, honey levels, jar tilt and jug level ease in ≤300ms (numbers cross-fade ≤150ms) when the slider, toggles or reset change; the pour stream is a static dashed path (no looping animation). Reduced motion: every change swaps numbers, levels and tilt arcs instantly; no information is lost because every value is printed as text (levels are redundant cues).

- **Interaction:**
  - **Initial state:** `g0 = 0.6225`, `straight = false`, `residual = true`. Constants from the snippet: `E0 = [1.2, -0.4, 0.7, 0.3]`, `E2 = [-0.6, 0.8, 0.2, -0.5]`, `RESID = [0.5, 0.5, -0.5, -0.5]`. `g1 = 1 - g0`. `gatedBlend = E0.map((v, i) => g0 * v + g1 * E2[i])` (keep unrounded for the residual add; round only for display). `jug = straight ? E0 + E2 : gatedBlend`. `stream = residual ? RESID.map((r, i) => r + jug[i]) : jug`.
  - **Display formatting (matches the tested snippet):** weighted jug 4 dp trimmed of trailing zeros → default `[0.5205, 0.053, 0.5112, -0.002]`; straight add 1 dp → `[0.6, 0.4, 0.9, -0.2]`; stream with residual 3 dp trimmed → default `[1.02, 0.553, 0.011, -0.502]`, straight+residual `[1.1, 0.9, 0.4, -0.7]`; blend-only stream equals the jug row (4 dp or 1 dp accordingly). Jar lips always 4 dp (`g0.toFixed(4)`, `g1.toFixed(4)`).
  - **Controls:**
    1. **`g0` slider** (`Slider` from `../../../components/Slider`, `id="mx3-g0"`, label `g0 weight on E0`, `min=0`, `max=1`, `step=0.0005`, `valueText="g0 = " + g0.toFixed(4)`, `minLabel="0 (all E2)"`, `maxLabel="1 (all E0)"`). Native range keyboard arrows/Home/End work; on change update `g0`, `g1`, jar levels, lips, pour labels, jug and stream live. Announcements via `aria-live="polite"`: e.g. at default "g0 0.6225, g1 0.3775. Blend [0.5205, 0.053, 0.5112, -0.002]. Stream [1.02, 0.553, 0.011, -0.502]."; at `g0 = 0.5` → "g0 0.5000, g1 0.5000. Blend [0.3, 0.2, 0.45, -0.1]. Stream [0.8, 0.7, -0.05, -0.6]."; at `0` → jug `[-0.6, 0.8, 0.2, -0.5]`; at `1` → jug `[1.2, -0.4, 0.7, 0.3]`. While `straight` is on, the slider still moves the chalk lips (gates are visible) but the jug and stream ignore the gates and show the straight-add result; announcement then says "Straight add ignores gates: [0.6, 0.4, 0.9, -0.2]." (with residual on, append " Stream [1.1, 0.9, 0.4, -0.7].") and the lips carry the text tag `gates bypassed`.
    2. **`Reset to router gates`** native `<button>`: sets `g0 = 0.6225` (derived from `softmax([2.1, 1.6])[0]` rounded to 4 dp), `straight = false`, `residual = true`; announces "Reset to router gates: g0 0.6225, g1 0.3775. Blend [0.5205, 0.053, 0.5112, -0.002]."
    3. **Straight-add toggle** (`Toggle`, `id="mx3-straight"`, label `"Straight add (unweighted)"`, `offText="Weighted blend"`, `onText="Straight add"`, `checked={straight}`): when on, jug reads `[0.6, 0.4, 0.9, -0.2]`, formula label swaps to `straight add = E0 + E2`, pour labels `× 1` / `× 1`, lip tag `gates bypassed`, and the handwritten note `sums to 1? no — not a mix` appears; stream recomputes (`[1.1, 0.9, 0.4, -0.7]` with residual, `[0.6, 0.4, 0.9, -0.2]` without). Announcement on: "Straight add: [0.6, 0.4, 0.9, -0.2]. Sums to 1? No — not a mix." Off: "Weighted blend: [0.5205, 0.053, 0.5112, -0.002]." (plus stream value when residual is on).
    4. **Add-residual toggle** (`Toggle`, `id="mx3-residual"`, label `"Add residual"`, `offText="Blend only"`, `onText="Add residual"`, `checked={residual}`): when off, stream shows the jug reading and the residual tag reads `residual waits` with the `+` junction dashed; when on, stream shows `resid + jug`. Announcement on: "With residual: stream [1.02, 0.553, 0.011, -0.502]." (or straight `[1.1, 0.9, 0.4, -0.7]`); off: "Blend only: stream shows [0.5205, 0.053, 0.5112, -0.002]." (or `[0.6, 0.4, 0.9, -0.2]`).
  - **State transitions:** Slider never changes toggles; toggles never change `g0`; `Reset` changes all three. When `straight` is on, show the exact note `sums to 1? no — not a mix`; when off, hide it. When `residual` is off, keep the residual row visible with tag `residual waits` (so its values are never lost). All values printed as text; state never colour-only.
  - **Keyboard and tap:** native range input (slider) plus two native switch buttons (`Toggle`) and one native button (`Reset`); native range arrows/Home/End; Tab order E0/E2 labels read as text; no drag-only, no hover-only; controls ≥44px tall at 608/480px, ≥40px at 350px, ≥36px at 280px. All values are real text; the decorative jar and jug SVG sketches are `aria-hidden="true"`. Single `aria-live="polite"` status element shared by scene and check.

- **Copy:**
  - **Prose (97 words counted, including intro, scene heading, bridge and check prompt):**
    - Intro: "Two weights set the mix. Each chosen expert returns a 64-number edit; blend both and add the result to the stream."
    - Scene heading (hand-lettered, Caveat, 7 words): "Two honey jars, one jug, one stream."
    - Paragraph 1 (body font, under the jars): "Expert 0 and expert 2 each return a 64-number edit. Their gates pour: 0.6225 of E0 and 0.3775 of E2, mixed in one jug."
    - Paragraph 2 (body font, under the jug): "Slide g0 to change the pour. The blend lands on the token's stream by addition, never by a straight unweighted sum."
    - Bridge (body font, end of chapter): "One more piece: the whole sparse layer in NumPy."
    - Check prompt: "The router gives expert 0 a weight of 0.622. What weight does expert 2 get?"
  - **Labels & diagram text (excluded from count; render code spans in `Py`/monospace, never backtick glyphs):** `E0`; `E2`; `g0 = 0.6225`; `g1 = 0.3775`; `E0 [1.2, -0.4, 0.7, 0.3]`; `E2 [-0.6, 0.8, 0.2, -0.5]`; `× 0.6225`; `× 0.3775`; `× 1`; `gates bypassed`; `blend = g0·E0 + g1·E2`; `straight add = E0 + E2`; `g0 + g1 = 1`; `[0.5205, 0.053, 0.5112, -0.002]`; `[0.6, 0.4, 0.9, -0.2]`; `resid [0.5, 0.5, -0.5, -0.5]`; `+`; `new stream = resid + blend`; `[1.02, 0.553, 0.011, -0.502]`; `residual waits`; `g0 weight on E0`; `0 (all E2)`; `1 (all E0)`; `g1 = 1 − g0`; `Reset to router gates`; `Weighted blend`; `Straight add`; `Blend only`; `Add residual`; `jug`; `stream`; check readings `0.378`, `0.622`, `0.500`.
  - **Handwriting notes (all ≤ 10 words; Patrick Hand only):** `first 4 of 64 numbers` (5); `62% E0 · 38% E2` (4); `weights sum to 1` (4); `sums to 1? no — not a mix` (7); `edit lands on stream` (4); `two edits, one jug` (4).

- **Check yourself:** Format: **jug-reading pick** — three chalk readings written beside the measuring jug in the page flow after the bridge (no card, no border); tap one reading to circle it in chalk.
  - **Prompt:** "The router gives expert 0 a weight of 0.622. What weight does expert 2 get?"
  - **Options / answer:** three chalk-text `<button>`s in a `role="group" aria-label="Choose expert 2's gate"`, each ≥44px tall, ≥16px apart: **`0.378`** (correct) / `0.622` / `0.500`. Tapping one draws a chalk circle around it (`aria-pressed="true"`; selected reading gets bold weight as well as the ring, never colour alone).
  - **On correct:** mint pencil tick beside the circled reading; body-font feedback/reveal announces via `aria-live="polite"`: "g2 = 1 − 0.622 = 0.378. Softmax over the top two gives [0.622, 0.378], summing to 1."
  - **Gentle nudges (pencil circle around chosen reading, no cross, never "Wrong"; body font):**
    - `0.622`: "That's expert 0's share. The two chosen gates must add to 1."
    - `0.500`: "Only if the router were indifferent."
  - **Retries open:** all three readings stay enabled; tapping another moves the chalk circle and shows that reading's nudge or the reveal. No miss count, no red X. Keyboard: native `<button>`s, Tab/Enter/Space, `aria-pressed`, single `aria-live="polite"` region; touch taps identical.

- **Python snippet:** S3.2 `blend.py`. Runnable as printed, tested with `python3` + NumPy.

```python
import numpy as np

g = np.array([0.6225, 0.3775])                 # softmax over top-2 logits [2.1, 1.6]
E0 = np.array([1.2, -0.4, 0.7, 0.3])           # expert 0's edit, first 4 of 64 numbers
E2 = np.array([-0.6, 0.8, 0.2, -0.5])          # expert 2's edit, first 4 of 64 numbers
blend = g[0] * E0 + g[1] * E2                  # gates sum to 1
resid = np.array([0.5, 0.5, -0.5, -0.5])       # the token's row arriving at the sublayer
print("blend:", np.round(blend, 4).tolist())
print("blend[0] =", round(float(g[0] * E0[0] + g[1] * E2[0]), 4))
print("straight add:", np.round(E0 + E2, 1).tolist(), "| with residual:", np.round(resid + blend, 3).tolist())
print(np.allclose(blend, np.tensordot(g, [E0, E2], axes=1)))
```

  - **Expected output (verified with python3 + NumPy):**
    ```text
    blend: [0.5205, 0.053, 0.5112, -0.002]
    blend[0] = 0.5205
    straight add: [0.6, 0.4, 0.9, -0.2] | with residual: [1.02, 0.553, 0.011, -0.502]
    True
    ```
  - **Point at:** `blend = g[0] * E0 + g[1] * E2` — each edit is scaled by its gate before adding, and because the gates sum to 1 the result stays on the same scale (the in-code label `# gates sum to 1`); `resid + blend` in the third print — the residual add that lands the blended edit on the stream; and `np.allclose(blend, np.tensordot(g, [E0, E2], axes=1))` prints `True`, showing the same weighted sum written as a dot over the two edits. Only the first 4 of 64 numbers are shown; `g` is the 4-dp gate pair from the canonical router logits `[2.1, 1.6]`. `CodeBlock` `label="blend.py"` with the verified 4-line output.

- **Numbers:** every value traced to BRIEF.md canon, `src/mixtral/data.ts` (`ROUTER`, `softmax`, `TINY`, `MIXTRAL_8X7B`), or verified with python3 + NumPy.
  - Gates: `g = [0.6225, 0.3775]` = softmax over top-2 logits `[2.1, 1.6]` at 4 dp (exact `[0.622459, 0.377541]`; 3-dp display `0.622 / 0.378`); reset default derived with `softmax([ROUTER.logits[0], ROUTER.logits[2]])[0]` = `0.622459…` → `0.6225`.
  - Vector slices (first 4 of 64): `E0 = [1.2, -0.4, 0.7, 0.3]`; `E2 = [-0.6, 0.8, 0.2, -0.5]`; `resid = [0.5, 0.5, -0.5, -0.5]`. (`E0`/`E2` are illustrative 4-number slices of a 64-number edit; Tiny d = 64, real d = 4,096.)
  - Blend (weighted, default): `[0.5205, 0.053, 0.5112, -0.002]`; `blend[0] = 0.5205`; verified by snippet output; `tensordot` check `True`.
  - Straight add: `[0.6, 0.4, 0.9, -0.2]` (weights would be `1` and `1`, summing to 2, not 1 → not a convex mix).
  - With residual: `[1.02, 0.553, 0.011, -0.502]`; straight + residual: `[1.1, 0.9, 0.4, -0.7]`.
  - Slider states verified with python3: `g0 = 0.5` → blend `[0.3, 0.2, 0.45, -0.1]`, stream `[0.8, 0.7, -0.05, -0.6]`; `g0 = 1` → blend = `E0`; `g0 = 0` → blend = `E2`; 4-dp display from `g0.toFixed(4)` / `g1.toFixed(4)`.
  - Check values: `g2 = 1 − 0.622 = 0.378`; distractors `0.622` (expert 0's own share) and `0.500` (tie).
  - Dimensions: each chosen expert returns `d` numbers — `64` in Tiny (`TINY.dModel`), `4,096` in real 8x7B (`MIXTRAL_8X7B.dModel`).
  - Snippet output (4 lines) verified by running the exact snippet with python3 + NumPy.

- **Hand-drawn details:**
  1. Tilt arcs on both honey jars with chalk `62% E0 · 38% E2` written beneath them, framed against the exact lip weights `0.6225` / `0.3775`.
  2. Pencil graduation ticks up the side of the measuring jug with a bracket `g0 + g1 = 1` spanning the two pour streams.
  3. A curved arrow from the jug's spout down to the `+` junction on the stream line, tagged `edit lands on stream`.
  4. A crossed-out pencil note beside the straight-add toggle reading `sums to 1? no — not a mix`, with a tiny `1 + 1 = 2` scratched beside the weights.

- **Avoid:** faders, knobs, mixing desks, radio desks, dimmers or BERT ink swatches; using full 8-way softmax weights `[0.360, 0.218]` as gates; presenting straight add as an equally valid mix; adding the blend before the gates sum to 1; saying the residual replaces the blend; colour-only jar distinction; showing all 64 numbers; nesting a card inside another panel; any sentence in Patrick Hand; any "Wrong" or red X.

- **Implementation hints:** Builder files `src/mixtral/chapters/lesson3/Ch3_2Blend.tsx` and `lesson.css`. Import `./lesson.css`; render inside `<main class="chapter">` only. Imports: `ROUTER, softmax` from `../../data` (derive reset default `RESET_G0 = Number(softmax([ROUTER.logits[0], ROUTER.logits[2]])[0].toFixed(4))` = `0.6225`); `Slider` from `../../../components/Slider` (`id="mx3-g0"`, `min=0`, `max=1`, `step=0.0005`); `Toggle` from `../../../components/Toggle` twice (`id="mx3-straight"` and `id="mx3-residual"`); `CodeBlock` from `../../../gpt2/kit/CodeBlock` (`label="blend.py"`, verified 4-line `output`); `MarginNote, Py, ShapeTag` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughEllipse, roughArrow` from `../../../lib/rough` with stable seeds (`mx3-jar-e0`, `mx3-jar-e2`, `mx3-jug-body`, `mx3-pour-e0`, `mx3-pour-e2`, `mx3-stream-rail`). Helper for Python-like output: `roundTo(x, dp)` nudges tiny binary noise before formatting — `const adj = x < 0 ? x + 1e-9 : x - 1e-9; const n = Number(adj.toFixed(dp)); return Object.is(n, -0) ? 0 : n;` — so JS matches NumPy (`(1.0205000000000002).toFixed(3)` gives `"1.021"` without the nudge; with it, `1.02`); `fmtVec(v, dp)` joins with `", "` inside brackets (verified in JS: weighted jug `[0.5205, 0.053, 0.5112, -0.002]`, stream `[1.02, 0.553, 0.011, -0.502]`, straight `[0.6, 0.4, 0.9, -0.2]`, straight+residual `[1.1, 0.9, 0.4, -0.7]`). Compute blends **unrounded** from `g0`, round only for text. State: `g0: number` (default `RESET_G0`), `straight: boolean` (default `false`), `residual: boolean` (default `true`). Levels/tilt derived from `g0` (`--mx3-level` CSS custom property or inline style height/width). CSS custom property `--mx3-honey: #e6b450` paired with text labels; local classes and `@keyframes` prefixed `.mx3-`; wrap all transitions/animations in `@media (prefers-reduced-motion: no-preference)` with the complete static pose outside. No JS timers → no `usePrefersReducedMotion` needed. `container-type: inline-size` on root; breakpoints ~560px (480 layout), ~400px (350 layout), ~320px (280 layout); jars + jug + stream grid collapses to full-width numeric rows at 280px with E0/E2 labels always present. Targets ≥44px at 608/480px, ≥40px at 350px, ≥36px at 280px, gaps ≥8px; enlarge the native range thumb and wrap the shared `Toggle`s in `.mx3-` CSS so every control meets that target height. Mark decorative jar/jug illustrations `aria-hidden="true"`. Single `aria-live="polite"` status element.

---

## 3.3 — In NumPy · "Top-2 routing, line by line."

- **Intro (one line, shown under the title):** A whole sparse layer in one short function: score, choose two, blend, and return both output and router logits.

- **Why this, now:** The mill, the auction and the jug are one function. `moe_layer` takes token rows `x (T, d)`, a router matrix `Wr (d, E)`, stacked expert weights `Wgu (E, 2, d, h)` (gate and up) and `Wd (E, h, d)` (down), and `k = 2`. Four lines score every expert and turn only the chosen logits into gates; then a loop over experts gives each expert its rows, computes their SwiGLU edit, scales by each token's gate and scatter-adds into `y`. Stepping it against the sorting bench ties each line to a shape and to what moves in and out of the eight bins, and the `k` selector shows the same code handles `k = 1`, `2` or `4` (Mixtral uses 2). The function returns `y, logits, top2, gates` — exactly what dispatch (Lesson 4) and the selective backward pass (Lesson 5) need. No bug toggles, no magnifier: read the real function, step it, order its stages.

- **Main visual:** A sorting bench on open paper: a ruled code slip on the left, eight expert bins and a token tray on the right, four torn step strips underneath the bench for the check; **no enclosing frame, no magnifier, no bug switches, no split-flap board, no market wicker baskets**.
  - **608px:** two columns, code left ~55% (~330px), bench right ~45% (~260px), separated by a pencil rule (not a border panel). Left: kit `CodeBlock` with the S3.3 code shown **verbatim** (33 displayed lines), `label="moe_layer.py"`, `activeLine` and `highlightLines` driven by the Step controls, and the verified output caption below via the `output` prop. Above the code slip: a small ruled stage strip `Step 0 of 6 · ready` (updates). Above/below code: controls row — `Step`, `Back`, `Reset` buttons (≥44px tall) and `k` chips `k = 1`, `k = 2`, `k = 4` (`aria-pressed`, default `k = 2`). Right: top token tray with four static token slips `t0`–`t3` (read-only labels, not buttons) and shape tag `x (4, 8)`; under it a compact 4 × 8 score grid `logits (4, 8)` (appears from Step 1; 3-dp values); the **8 expert bins** arranged 4 × 2 (E0–E3 top row, E4–E7 bottom row) with bin numbers always printed; each bin shows token chips assigned to it with their gate weight (e.g. at k = 2 final: E1 `t0 0.465`, `t3 0.458`; E2 `t0 0.535`, `t3 0.542`; E4 `t2 0.462`; E5 `t1 0.517`, `t2 0.538`; E6 `t1 0.483`; E0, E3, E7 empty with `0`); below the bins, a ruled readout strip with exactly the snippet's final lines as labels: `(4, 8) (4, 8) (4, 2) (4, 2)`, `gate sums: [1.0, 1.0, 1.0, 1.0]`, `top2: [[2, 1], [5, 6], [5, 4], [2, 1]]`, `y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]`, `weights token 0 (8 slots): [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]` — filled progressively per step, placeholders `—` before their step. A numbered weight row `0 1 2 3 4 5 6 7` for token 0 sits under the bins with only chosen slots inked. Real-shape caption at the bottom: `Tiny here: Wr (8, 8), Wgu (8, 2, 8, 16), Wd (8, 16, 8) · real 8x7B: Wr (4096, 8), Wgu (8, 2, 4096, 14336), Wd (8, 14336, 4096)`.
  - **480px:** two columns stay side by side — code column tightens (~250px, internal horizontal scroll only inside `CodeBlock`), bench ~200px with bins in **2 columns × 4 rows**; step/k controls wrap in one row above the code; readout lines wrap in the strip.
  - **350px:** stacked — controls row, code slip full width with its output, token tray + bins in **2 columns × 4 rows** below, readout strip under bins; the pencil underline marker stays under the active code line.
  - **280px:** controls wrap into two rows (`Step`, `Back`, `Reset`; `k = 1 / 2 / 4`); code slip full width and scrolls horizontally **inside `CodeBlock` only**; bins below in **2 columns × 4 rows**, each bin ≥56px tall with bin number and token chips; token tray wraps; readout rows use word-break/scroll within their own row (never page overflow); check strips full-width buttons stacked in their strip bank. No fixed 330px/260px widths; all columns use `minmax(0, 1fr)` and `min-width: 0`.
  - **Motion & reduced-motion static pose:** Default pose on load is **Step 0 (`ready`)**: code active line 6 (`def moe_layer(x, Wr, Wgu, Wd, k=2):`), `k = 2`, tokens `t0`–`t3` on the tray with `x (4, 8)`, eight numbered bins empty, readout placeholders `—`, and the verified output caption (for `k = 2`) visible under the code slip. Under `@media (prefers-reduced-motion: no-preference)`, moving the highlight between code lines fades the yellow bar in ≤200ms and newly placed token chips settle into bins in ≤200ms (no looping, no autoplay). Reduced motion: each Step/Back/Reset/k change swaps the highlight, bins and readouts instantly (no fades, no chip travel); Step/Back/Reset always work, no timers exist, and the complete information is present in code, output caption, bins and readout at every step.

- **Interaction:**
  - **State:** `step: 0..6` (default `0`), `k: 1 | 2 | 4` (default `2`), `order: string[]` (check strips, default `[]`), plus check feedback derived from `order`. Verified per-k tables (from the same snippet with `k` passed in; default output strings shown verbatim below under Python snippet):
    - `k = 2` (default): `top2 = [[2, 1], [5, 6], [5, 4], [2, 1]]`; gates rows `[[0.535, 0.465], [0.517, 0.483], [0.538, 0.462], [0.542, 0.458]]`; `w_full[0] = [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]`; `y[0] = [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]`; bin counts `[0, 2, 2, 0, 1, 2, 1, 0]`.
    - `k = 1`: `top2 = [[2], [5], [5], [2]]`; gates rows all `[1.0]`; `w_full[0] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]`; `y[0] = [0.013, 0.001, -0.013, -0.014, -0.003, 0.011, 0.015, 0.005]`; bin counts `[0, 0, 2, 0, 0, 2, 0, 0]`.
    - `k = 4`: `top2 = [[2, 1, 7, 3], [5, 6, 0, 4], [5, 4, 6, 0], [2, 1, 3, 7]]`; gates rows (3 dp display) `[[0.296, 0.257, 0.230, 0.217], [0.273, 0.255, 0.241, 0.231], [0.299, 0.256, 0.235, 0.210], [0.291, 0.245, 0.242, 0.222]]`; `w_full[0] = [0.0, 0.257, 0.296, 0.217, 0.0, 0.0, 0.0, 0.23]`; `y[0] = [0.007, -0.0, -0.007, -0.007, -0.001, 0.007, 0.008, 0.002]`; bin counts `[2, 2, 2, 2, 2, 2, 2, 2]` (bins: E0 t1,t2; E1 t0,t3; E2 t0,t3; E3 t0,t3; E4 t1,t2; E5 t1,t2; E6 t1,t2; E7 t0,t3).
  - **Step stages (`Step`, `Back`, `Reset`):** `Step` increments `step` (max 6; disabled at 6); `Back` decrements (min 0; disabled at 0); `Reset` sets `step = 0` (and keeps `k` and check state). Code highlight map (line numbers are the displayed `CodeBlock` line numbers 1–33 of the verbatim snippet):
    - **Step 0 · ready:** `activeLine = 6`, `highlightLines = []`. Tokens on tray, bins empty, readouts `—`. Announce "Step 0 of 6: ready. x has shape (4, 8). Press Step."
    - **Step 1 · score:** `activeLine = 7`, `highlightLines = [7]`. Score grid appears with the four `logits` rows (default k-independent values, 3 dp: `t0 [-0.111, 0.352, 0.492, 0.18, -0.298, -0.502, -0.244, 0.238]`, `t1 [0.131, -0.124, -0.266, -0.163, 0.09, 0.26, 0.191, -0.053]`, `t2 [0.073, -0.316, -0.415, -0.132, 0.272, 0.426, 0.188, -0.222]`, `t3 [-0.153, 0.216, 0.386, 0.201, -0.169, -0.384, -0.246, 0.118]`); readout `logits (4, 8)` filled. Announce "Step 1 of 6: logits = x @ Wr, shape (4, 8). One score per expert per token."
    - **Step 2 · pick top-k:** `activeLine = 8`, `highlightLines = [8]`. Token slips show chosen expert ids; bins receive token chips (no weights yet, chip shows `?`); `top2:` readout filled for current `k`; announce "Step 2 of 6: picked top k experts per token. top2 row 0: [2, 1]." (dynamic for k; k = 1 `[2]`, k = 4 `[2, 1, 7, 3]`).
    - **Step 3 · softmax chosen:** `activeLine = 11`, `highlightLines = [9, 10, 11]`. Gates appear in `gates` readout and as weights under each token chip in bins; `gate sums: [1.0, 1.0, 1.0, 1.0]`; `weights token 0 (8 slots)` row filled and the 8-slot weight strip under the bins inks only chosen slots; announce "Step 3 of 6: softmax over chosen logits only. Gates token 0: [0.535, 0.465]; every row sums to 1.0. Unchosen slots keep 0." (dynamic k: k = 1 `[1.0]`, k = 4 `[0.296, 0.257, 0.230, 0.217]`).
    - **Step 4 · zero y:** `activeLine = 12`, `highlightLines = [12]`. Readout shows `y = zeros` shape `(4, 8)` and `y[0]: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`. Announce "Step 4 of 6: y starts as zeros, shape (4, 8)."
    - **Step 5 · expert loop:** `activeLine = 18`, `highlightLines = [13, 14, 15, 16, 17, 18]`. `y[0]` readout fills with the current k's verified 3-dp values; bins keep weighted chips with an ink arrow from the loop line to the bins. Announce "Step 5 of 6: each expert runs its rows, weights them by gates, and scatter-adds into y. y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]." (dynamic k).
    - **Step 6 · return:** `activeLine = 19`, `highlightLines = []`. Shape line `(4, 8) (4, 8) (4, 2) (4, 2)` (dynamic shapes `(4, k)` for k columns) and all readouts complete. Announce "Step 6 of 6: returns y, logits, top2, gates: shapes (4, 8), (4, 8), (4, 2), (4, 2)." (dynamic k).
  - **`k` chips:** `k = 1`, `k = 2`, `k = 4` (`role="group" aria-label="Choose top-k"`, native `<button aria-pressed>`). Changing `k` keeps `step` where it is and re-derives every value from the precomputed per-k tables (so at Step 6 the bins and readouts immediately rerun with the new k; at Step 0 only the output caption and shape labels update). Output caption switches to that k's exact verified Python output (shown in Python snippet section). Announce "k = 4. Top-k row 0: [2, 1, 7, 3]; gates row 0: [0.296, 0.257, 0.230, 0.217]; every row sums to 1.0." / k = 1: "k = 1. Top-k row 0: [2]; gates row 0: [1.0]; every row sums to 1.0."
  - **Copy note:** the code variable is named `top2` regardless of `k`; visible labels call the readout `top2:` to match the snippet output exactly, while the UI label nearby says `chosen (4, k)` so `k = 4` does not confuse.
  - **Keyboard and tap:** Step/Back/Reset and k chips are native buttons (Tab/Enter/Space, `aria-pressed` on k; disabled buttons skipped in tab order; visible focus ring untouched); the code slip lines are **not** clickable (`onLineClick` not passed), state is never visible only through code highlight — bins and readout strip print every value; the check strips are native buttons below (see Check yourself). Single `aria-live="polite"` status element shared by bench, steps and check. Touch targets ≥44px tall at 608px, ≥40px at 350px, ≥36px at 280px with ≥8px gaps.

- **Copy:**
  - **Prose (98 words counted, including intro, scene heading, helper, bridge and check prompt):**
    - Intro: "A whole sparse layer in one short function: score, choose two, blend, and return both output and router logits."
    - Scene heading (hand-lettered, Caveat, 6 words): "Eight bins, four tokens, one loop."
    - Paragraph 1 (body font, under the code slip): "Watch moe_layer run: score all 8 experts, keep the top k, softmax only the chosen logits so each token's gates sum to 1."
    - Paragraph 2 (body font, under the bins): "Then each expert takes its rows, runs its SwiGLU edit, and scatters the gate-weighted result into y. Unchosen slots stay 0."
    - Helper (small body font beside the strip bank): "Tap a strip to place; tap again to remove."
    - Bridge (body font, end of chapter): "That is the whole routed layer. Next: many tokens, eight queues."
    - Check prompt: "Tap the four strips in the order moe_layer runs."
  - **Labels & diagram text (excluded from count; render code spans in `Py`/monospace, never backtick glyphs):** code slip label `moe_layer.py`; buttons `Step`, `Back`, `Reset`; `k = 1`, `k = 2`, `k = 4`; stage strip `Step 0 of 6 · ready`, `Step 1 of 6 · score`, `Step 2 of 6 · pick top-k`, `Step 3 of 6 · softmax chosen`, `Step 4 of 6 · zero y`, `Step 5 of 6 · expert loop`, `Step 6 of 6 · return`; `x (4, 8)`; `t0`, `t1`, `t2`, `t3`; `logits (4, 8)`; `chosen (4, k)`; `gates (4, k)`; `y (4, 8)`; bins `E0`–`E7`; `weights token 0 (8 slots)`; `0 1 2 3 4 5 6 7`; `y = zeros`; `top2:`; `gate sums:`; `y[0]:`; output lines `(4, 8) (4, 8) (4, 2) (4, 2)`, `gate sums: [1.0, 1.0, 1.0, 1.0]`, `top2: [[2, 1], [5, 6], [5, 4], [2, 1]]`, `y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]`, `weights token 0 (8 slots): [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]`; `Tiny here: Wr (8, 8), Wgu (8, 2, 8, 16), Wd (8, 16, 8)`; `real 8x7B: Wr (4096, 8), Wgu (8, 2, 4096, 14336), Wd (8, 14336, 4096)`; check strips `score all 8`, `pick top-2`, `softmax the chosen 2`, `blend & scatter`; `Run order`; `Placed 1 of 4` style status (aria only).
  - **Handwriting notes (all ≤ 10 words; Patrick Hand only):** `rows sum to 1` (4); `only chosen logits` (3); `unchosen slots stay 0` (4); `keeps k ids` (3); `each expert takes its rows` (5); `one pass per expert` (4).

- **Check yourself:** Format: **tap-to-order four step strips** — four torn paper strips lie under the sorting bench in the page flow after the bridge, not a card; tap them in run order, tap a placed strip to take it back.
  - **Prompt:** "Tap the four strips in the order `moe_layer` runs."
  - **Strips (initial strip-bank order):** `blend & scatter`, `score all 8`, `softmax the chosen 2`, `pick top-2` — four native `<button>`s, each ≥44px tall, ≥10px apart, in a `role="group" aria-label="Order the moe_layer steps"`. Placing a strip stamps its run number (1–4) on the strip, sets `aria-pressed="true"`, and prints it in the numbered `Run order` row `1 → 2 → 3 → 4` (each placed strip stays in its fixed bank position so focus never moves; tapping it removes its number from the run order and closes the gap). Retry taps simply remove and re-place; nothing is locked.
  - **Correct order:** `score all 8` → `pick top-2` → `softmax the chosen 2` → `blend & scatter`.
  - **Feedback on every placement:** compare the placed sequence with the expected order at each position.
    - If the first placed strip is not `score all 8`: light pencil circle around that strip's number; body-font nudge in the polite live region: "Start where a token meets the router matrix Wr."
    - If the first is `score all 8` and the second is not `pick top-2`: pencil circle; nudge: "Scores come first; then choose the two largest."
    - If the first two are right and the third is not `softmax the chosen 2`: pencil circle; nudge: "Now turn only those two scores into weights that sum to 1."
    - A correct prefix shows a small mint pencil tick and the live-region progress line "Placed n of 4: <strip>." (status only).
    - On the fourth strip placed with all four in the correct order: mint tick across all four strips and body-font reveal announced via `aria-live="polite"`: "score → pick top-2 → softmax chosen 2 → blend & scatter: `x @ Wr`, `argsort(...)[:, :k]`, softmax on `take_along_axis`, then expert rows weighted and added into `y`."
    - Removing a strip updates the run order and re-evaluates the remaining sequence (a remaining mismatch keeps its nudge; a clean prefix shows the progress line; empty shows no feedback).
  - **Retries open / no shaming:** no red X, never "Wrong", no miss count, no colour-only state — placed strips show printed numerals and `aria-pressed`, feedback names the stage in text, and every strip stays enabled. Keyboard: native `<button>`s, Tab/Enter/Space, `aria-pressed`; touch taps identical. Targets ≥44px, gaps ≥10px.

- **Python snippet:** S3.3 `moe_layer.py` (verbatim; 33 displayed lines). Runnable as printed, tested with `python3` + NumPy.

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def moe_layer(x, Wr, Wgu, Wd, k=2):
    logits = x @ Wr                                      # (T, E)
    top2 = np.argsort(-logits, axis=-1)[:, :k]           # (T, k)
    z = np.take_along_axis(logits, top2, axis=-1)        # selected logits only
    gates = np.exp(z - z.max(-1, keepdims=True))
    gates = gates / gates.sum(-1, keepdims=True)         # (T, k), rows sum to 1
    y = np.zeros_like(x)                                 # (T, d)
    for e in range(Wr.shape[1]):                         # each expert gets its rows
        rows, slot = np.where(top2 == e)
        if len(rows) == 0:
            continue
        h = silu(x[rows] @ Wgu[e, 0]) * (x[rows] @ Wgu[e, 1])   # (m, hidden)
        y[rows] += gates[rows, slot, None] * (h @ Wd[e])        # weight & scatter
    return y, logits, top2, gates

T, d, h, E = 4, 8, 16, 8
x = 1.2 * np.sin(np.arange(T * d)).reshape(T, d)             # deterministic
Wr = 0.5 * np.cos(np.arange(d * E)).reshape(d, E)
Wgu = 0.4 * np.sin(np.arange(E * 2 * d * h)).reshape(E, 2, d, h)
Wd = 0.4 * np.cos(np.arange(E * h * d)).reshape(E, h, d)
y, logits, top2, gates = moe_layer(x, Wr, Wgu, Wd)
w_full = np.zeros((T, E))                                    # unchosen experts keep weight 0
np.put_along_axis(w_full, top2, gates, axis=1)
print(y.shape, logits.shape, top2.shape, gates.shape)
print("gate sums:", np.round(gates.sum(1), 3).tolist())
print("top2:", top2.tolist())
print("y[0]:", np.round(y[0], 3).tolist())
print("weights token 0 (8 slots):", np.round(w_full[0], 3).tolist())
```

  - **Expected output (verified with python3 + NumPy; default `k = 2`):**
    ```text
    (4, 8) (4, 8) (4, 2) (4, 2)
    gate sums: [1.0, 1.0, 1.0, 1.0]
    top2: [[2, 1], [5, 6], [5, 4], [2, 1]]
    y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]
    weights token 0 (8 slots): [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]
    ```
  - **Verified outputs for the `k` chips (same snippet called with `k`; paste these exact strings in the `output` prop per k):**
    - `k = 1`:
      ```text
      (4, 8) (4, 8) (4, 1) (4, 1)
      gate sums: [1.0, 1.0, 1.0, 1.0]
      top2: [[2], [5], [5], [2]]
      y[0]: [0.013, 0.001, -0.013, -0.014, -0.003, 0.011, 0.015, 0.005]
      weights token 0 (8 slots): [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
      ```
    - `k = 4`:
      ```text
      (4, 8) (4, 8) (4, 4) (4, 4)
      gate sums: [1.0, 1.0, 1.0, 1.0]
      top2: [[2, 1, 7, 3], [5, 6, 0, 4], [5, 4, 6, 0], [2, 1, 3, 7]]
      y[0]: [0.007, -0.0, -0.007, -0.007, -0.001, 0.007, 0.008, 0.002]
      weights token 0 (8 slots): [0.0, 0.257, 0.296, 0.217, 0.0, 0.0, 0.0, 0.23]
      ```
  - **Point at:** `top2 = np.argsort(-logits, axis=-1)[:, :k]` — `argsort` returns expert ids, **not** probabilities (`[:, :k]` keeps the first k columns, the pencil-bracketed `[:, :k]`); `z = np.take_along_axis(logits, top2, axis=-1)` — gathers only the selected logits so softmax runs over just those k; `gates = gates / gates.sum(-1, keepdims=True)` — each token's chosen gates sum to 1 (`gate sums: [1.0, 1.0, 1.0, 1.0]`); `rows, slot = np.where(top2 == e)` with `y[rows] += gates[rows, slot, None] * (h @ Wd[e])` — each expert runs SwiGLU (`silu(x Wg) * (x Wu)`) only on its rows, multiplies by that token's gate, and adds into `y`; and `return y, logits, top2, gates` — output plus router logits, ids and gates (Lesson 4/5 use all four). Show in-code comment labels as printed (`(T, E)`, `(T, k)`, `selected logits only`, `(T, k), rows sum to 1`, `(T, d)`, `each expert gets its rows`, `(m, hidden)`, `weight & scatter`, `unchosen experts keep weight 0`). `CodeBlock` `label="moe_layer.py"`, `activeLine`/`highlightLines` from steps, `output={OUT_BY_K[k]}`, **no** `onLineClick`.

- **Numbers:** every value comes from the verified S3.3 snippet output (run with python3 + NumPy for `k = 1, 2, 4`) or BRIEF.md canon / `src/mixtral/data.ts`.
  - Toy dims: `T = 4`, `d = 8`, `h = 16`, `E = 8`, `k = 2`; deterministic trig inputs (no RNG): `x = 1.2 sin(arange(T*d))`, `Wr = 0.5 cos(arange(d*E))`, `Wgu = 0.4 sin(arange(E*2*d*h))`, `Wd = 0.4 cos(arange(E*h*d))`; not trained weights.
  - Shapes (default k = 2): `x (4, 8)`, `logits (4, 8)`, `top2 (4, 2)`, `gates (4, 2)`, `y (4, 8)`, `Wr (8, 8)`, `Wgu (8, 2, 8, 16)`, `Wd (8, 16, 8)`; k variants `(4, 1)`/`(4, 1)` and `(4, 4)`/`(4, 4)`.
  - Default k = 2: `gate sums: [1.0, 1.0, 1.0, 1.0]`; `top2: [[2, 1], [5, 6], [5, 4], [2, 1]]`; gates 3 dp `[[0.535, 0.465], [0.517, 0.483], [0.538, 0.462], [0.542, 0.458]]`; `y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]`; `w_full[0]: [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]`; bin counts `[0, 2, 2, 0, 1, 2, 1, 0]` (sum 8 assignments = 4 tokens × 2); bin contents E1 t0 0.465 t3 0.458; E2 t0 0.535 t3 0.542; E4 t2 0.462; E5 t1 0.517 t2 0.538; E6 t1 0.483.
  - Logits 3 dp (4 × 8): as listed in Step 1 above (from `logits = x @ Wr`; computed with `np.round(logits, 3).tolist()` so values like `0.18` and `-0.502` print as Python prints them).
  - `k = 1`: top2 `[[2], [5], [5], [2]]`; gates rows all `[1.0]`; `y[0]: [0.013, 0.001, -0.013, -0.014, -0.003, 0.011, 0.015, 0.005]`; `w_full[0]: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]`; counts `[0, 0, 2, 0, 0, 2, 0, 0]`.
  - `k = 4`: top2 `[[2, 1, 7, 3], [5, 6, 0, 4], [5, 4, 6, 0], [2, 1, 3, 7]]`; gates rows `[[0.296, 0.257, 0.230, 0.217], [0.273, 0.255, 0.241, 0.231], [0.299, 0.256, 0.235, 0.210], [0.291, 0.245, 0.242, 0.222]]` (3 dp; exact unrounded row sums 1.0); `y[0]: [0.007, -0.0, -0.007, -0.007, -0.001, 0.007, 0.008, 0.002]`; `w_full[0]: [0.0, 0.257, 0.296, 0.217, 0.0, 0.0, 0.0, 0.23]`; counts `[2, 2, 2, 2, 2, 2, 2, 2]`.
  - Real 8x7B shapes: `Wr (4096, 8)`, `Wgu (8, 2, 4096, 14336)` (per expert, `Wg` and `Wu` are each `4096 × 14336 = 58,720,256`, stacked = `117,440,512`), `Wd (8, 14336, 4096)` (per expert `14336 × 4096 = 58,720,256`); per-expert total `3 × 4096 × 14336 = 176,160,768`; all 8 experts per layer `1,409,286,144`; `d_model 4096`, `expertHidden 14336`, `E = 8`, `k = 2`, no biases (HF config / BRIEF canon).
  - All four output blocks (k = 2 from the verbatim snippet; k = 1 and k = 4 from the same snippet called with `k`) were produced with python3 + NumPy and copied character-for-character, including `-0.0` and `0.23` where NumPy prints them.

- **Hand-drawn details:**
  1. A pencil bracket drawn around `[:, :k]` on the code slip with a tiny margin note `keeps k ids` and a dotted arrow to the `top2` readout.
  2. A small 8-slot weight strip (`0`–`7`) under the bins for token 0 with only chosen slots inked (`0.465` in slot 1, `0.535` in slot 2 by default) and the others pencilled `0.0`; a rubber stamp reading `rows sum to 1` sits between the gate-sums readout and the strip.
  3. A looping pencil arrow from the `for e in range(Wr.shape[1]):` line into the eight bins, labelled `each expert takes its rows`, with tiny `m` tags on rows routed to an expert (E1 receives 2 rows, etc.).
  4. A moving pencil underline beneath the active code line (local `.mx3-` marker or the kit's active-line highlight), a tick and `done` stamp beside `return y, logits, top2, gates` at Step 6, and `unchosen slots stay 0` pencilled under the weight strip.

- **Avoid:** GPT-2's annotated code walker with bug-toggle switches; Llama 3's execution microscope/magnifier; BERT's split-flap board; 4.0's market-stall wicker baskets or conveyor (keep the bench bins flat and numbered); calling `top2` probabilities or saying `argsort` weights scores; showing unchosen experts with non-zero weights; softmax over all 8; autoplay timers or auto-advancing steps; clickable code lines acting as the only control; horizontal page overflow at 280px (code may scroll only inside `CodeBlock`); hiding bins or readouts at 280px; any "Wrong", red X, or colour-only state; any sentence set in Patrick Hand.

- **Implementation hints:** Builder files `src/mixtral/chapters/lesson3/Ch3_3InNumpy.tsx` and `lesson.css`. Import `./lesson.css`; render inside `<main class="chapter">` only. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `ShapeTag, MarginNote, Py` from `../../../gpt2/kit/ui`; `roughLine, roughRect, roughArrow` from `../../../lib/rough` with stable seeds (`mx3-bench-bins`, `mx3-bin-arrow`, `mx3-weight-strip`, `mx3-bench-rule`); `ROUTER, TINY, MIXTRAL_8X7B` from `../../data` only if needed for reference captions (the S3.3 numbers are local to the snippet, not in `data.ts`). State: `step: 0 | 1 | 2 | 3 | 4 | 5 | 6` (default `0`), `k: 1 | 2 | 4` (default `2`), `order: string[]` (default `[]`), `checkMsg: string` (derived or stored for live region). Define `CODE` as an exact template literal copy of the S3.3 snippet (33 lines, no edits, no trailing newline needed); define `ACTIVE_BY_STEP = [6, 7, 8, 11, 12, 18, 19]` and `HIGHLIGHT_BY_STEP = [[], [7], [8], [9, 10, 11], [12], [13, 14, 15, 16, 17, 18], []]`; render `<CodeBlock code={CODE} label="moe_layer.py" activeLine={ACTIVE_BY_STEP[step]} highlightLines={HIGHLIGHT_BY_STEP[step]} output={OUT_BY_K[k]} />` (do **not** pass `onLineClick`; no bug toggles). Define typed constants: `LOGITS` (4 × 8, 3 dp rows as printed above), `BY_K` keyed `1 | 2 | 4` with `{ top2, gates, gateSums: [1,1,1,1], wFull0, y0, counts, bins, output, shapes }`; `OUT_BY_K` strings exactly as the three verified output blocks. `k` chips are buttons with `aria-pressed`; keep the typed variable name `top2` in readout labels to match output, label the shape chip `chosen (4, k)`. Bins: CSS grid `repeat(4, minmax(0, 1fr))` at ≥560px (608 layout), `repeat(2, minmax(0, 1fr))` below ~560px (480, 350 and 280 layouts, two columns of four); no fixed pixel widths wider than parent; code column `minmax(0, 1.1fr)` / bench column `minmax(0, 0.9fr)`; stack the two columns below ~400px (350 and 280 layouts). Check strips: stable DOM order, `order` array of strip ids; helper `expected = ["score", "pick", "softmax", "blend"]`; find first mismatch index `i = order.findIndex((id, idx) => id !== expected[idx])`: if `i === -1` and `order.length === 4` it is solved; if `i === -1` and length < 4 show the progress line; if `i >= 0` show the nudge for i (0, 1 or 2) from the blueprint and circle that strip's number. No JS timers → no `usePrefersReducedMotion` needed; every animation/transition inside `@media (prefers-reduced-motion: no-preference)`, static pose outside. Local classes and `@keyframes` prefixed `.mx3-`. Single `aria-live="polite"` status element (use it for step announcements, k announcements and check feedback; do not double-announce).
