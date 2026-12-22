# Lesson 6 — Fine-tune, then scale  (tab: "Use the reader")

**Promise:** A classification head on [CLS], sentence-pair tasks, scaling to BERT-base 110M, and a one-page two-way manual.
**Story:** The reader is trained; now put it to work. Swap the pretraining heads for one small classification head on the pooled [CLS] row and watch full fine-tuning outpace a frozen backbone (6.0). Pack a second sentence after [SEP] with segment 1 so the same [CLS] summary can answer questions about a pair (6.1). Turn the six architecture dials from Tiny to BERT-base and BERT-large, watching all 110,106,428 numbers recompute in a hanging ledger (6.2). Last, fold the whole two-way reader onto a single poster sheet to keep (6.3).
**Visual world:** "The bindery's front counter and the reading room it serves." Four distinct places on the shared notebook paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`), marker-red (`#C8462F`), highlighter yellow (`#F6D64A`) and mint (`#BFE3C6`), with brass-ochre pencil shading for bench fittings, key-tags, dials and ruled paper props. 6.0 is a brass two-chute verdict bench with wax-seal probability dies and a rubber trainable stamp; 6.1 is an open two-page spread with a ribbon bookmark, brass-clipped pages and a pinned attention-weight strip; 6.2 is a printer's type-case wall with six brass dials over labelled cases and a tall hanging ledger; 6.3 is the course's only fold-out poster, a mirrored architectural elevation of double doors opened into a two-way reading room with twelve brass key-tags on strings. Roles recur: pen-blue = the `[CLS]` summary path, sight lines and arrow tags; marker-red = ribbon, stamp ink and creases; yellow highlighter = active preset, step and tag; mint = drawn ticks and confirmation. No emoji, no tick or cross glyphs, no box-inside-box (6.3's poster sheet is the only container panel in the course). Deliberately unlike GPT-2 and Llama 3: no voting booth, ballot slips, raffle drum, funnel or sampling tubes for 6.0 (and no hotel imagery; 4.2's reception desks stay in the lobby); no library slips, hold shelf, pallet rack or ticket cards for 6.1; no radio bench, rotary pointers, curling receipt, drafting table, calipers or slide rule for 6.2; and 6.3 has no horizontal board-game bands, no numbered pencil rings, no red `TRAIN IT` strip, no lighthouse field guide and no Mixtral plan. Its neighbours stay distinct too: 6.0's two-chute bench is not 2.2's three-bin postal sorter, 4.2's desks or 5.1's cloakroom doors; 6.1's open book is not 1.2's film strip, 1.3's cutaway or 6.3's poster; 6.2's type-case wall is not 1.3's cutaway model, 1.1's composing stick or 4.2's directory wall; 6.3 is the only fold-out.
**Code thread:** Lesson 6 lives in `src/bert/chapters/lesson6/` (`Ch6_0Classify.tsx`, `Ch6_1Pairs.tsx`, `Ch6_2Scale.tsx`, `Ch6_3OnePage.tsx`, optional `parts.tsx`, `lesson.css`):
- `classify.py` → `cls = x[:, 0]`, `pooled = tanh(cls @ Wp + bp)`, `logits = pooled @ Wc + bc`, head count `C * K + K` (2-class base 1,538; Tiny 2-class 130; base 3-class 2,307). Shapes: `x (B, T, C)`, `cls (B, C)`, `pooled (B, C)`, `logits (B, K)`.
- `pairs.py` → `segs` (0 for A and its `[SEP]`, 1 after the first `[SEP]`), `pos = np.arange(len(segs))`, `pooled @ Wn + bn` → NSP logits `(2,)`; head params `C * 2 + 2 = 1,538`. The UI uses pinned 14-slot pair rows (6 + 1 + 5 + 1 + 1 = 14 tokens).
- `scale.py` → `count_bert(V, C, L, I, P=512)` returning `layer, backbone, pooler, mlm, nsp, total`; base 110,106,428, fp32 420.0 MiB, Tiny 129,798, large 336,226,108. `P` in the signature is the max-position count, not the position-embedding table `P` of 2.0.
- `one_page.py` → `bert_params(V, C, L, H, I, P=512)` with the whole build in one return line, plus the 8-token recap sequence `[CLS] the cat sat on the [MASK] [SEP]` (ids `[101, 1996, 4937, 2938, 2006, 1996, 103, 102]`), segments `{0}`, max position 7.
- Shared names and shapes stay exact: `ids, segs, pos, mask (T,)` or `(B, T)`; `x (B, T, C)`; `cls (B, C)`; `pooled (B, C)`; `logits, probs (B, K)`; weights `E (V, C)`, `P (max_pos, C)`, `S (2, C)`, `Wp (C, C)`, `bp (C,)`, `Wc (C, K)`, `bc (K,)`, `Wn (C, K)`, `bn (K,)`, `Wd (C, C)`, `bd (C,)`, `b_dec (V,)`; dims `B, T, C, H, D = C // H, I, V, K`. BERT keeps its biases everywhere, post-LN blocks, bidirectional attention, tied MLM decoder and ε 1e-12 in teaching (the Tiny lab uses 1e-5). Pinned probability/weight fixtures (6.0, 6.1) are local constants and are never regenerated from logits or random numbers in the browser; 6.2's live ledger and 6.3's displayed counts/MiB are computed in TS from `TINY`, `BERT_BASE`, `BERT_LARGE` and `fmt` in `src/bert/data.ts` through the single `countParts` / `formatMib` helpers.
**Real result by the end:** The learner can explain and run a classification head on the pooled `[CLS]` row (`C × K + K`: 1,538 for 2 classes, 2,307 for 3, 130 on Tiny) and say why full fine-tuning trains 109,483,778 numbers while a frozen backbone leaves only 1,538; pack a 14-slot sentence pair with segments 0/1 and send its pooled `[CLS]` row through a 1,538-number pair head for an IsNext / NotNext verdict; reproduce 129,798, 110,106,428 and 336,226,108 (420.0 and 1,282.6 MiB in float32) from `count_bert` and explain why heads split `C` without adding parameters; and keep one fold-out sheet that recalls the whole two-way reader from WordPiece to a filled blank.

---

## 6.0 — Classify · "One small head on top."

- **Intro (one line, shown under the title):** For sentiment or topic, BERT adds a tiny classification head to the pooled [CLS] row and fine-tunes every weight.

- **Why this, now:** Pretraining left two heads (MLM and NSP) that are no longer what a sentiment or topic task needs. Fine-tuning throws those heads away and bolts on a tiny task head that reads the pooled `[CLS]` row — one `[CLS]` summary, a 768 × K matrix and K biases. Seeing how few numbers that head has, and how many move during full fine-tuning versus a frozen backbone, is the first practical use of the reader.

- **Main visual:** **Brass two-chute verdict bench** — an open-paper scene, no container panel and no framed UI cards, ~470px tall at 608px. A low brass sorting bench spans the page: its front rail carries an engraved formula plate, and its right/left halves open into two brass chutes labelled `positive` (left) and `negative` (right). Two opinion cards ride a shallow brass slide rail above the chutes, each showing two wax-seal probability seals; the leading seal carries a pen-blue arrow and text tag pointing down toward its chute.
  - **Cards (top row, 2 columns × 276px, 20px gutter, ~156px tall):** each is a thick cream card drawn with a rough ink edge and held by a small brass clip at top centre. Card A header `A · the mat was warm`; card B header `B · the film was dull` (hand 18px header, body sentence). Under each header, two wax-seal seals in fixed class order `[positive, negative]`: each seal is a 74px scalloped wax disc drawn as inline SVG, with class name in hand 13px (`positive` / `negative`) above its 3dp probability in body numerals 17px (`0.924`, `0.076`, …), plus a 74 × 6px ink fill bar beneath the disc whose width = `p × 100%`. The leading seal (strictly larger probability in every pinned state) is drawn 6% larger with a double ink ring, bold numeral, and a small pen-blue curved arrow + text tag `→ positive` or `→ negative` pointing at it; never colour alone. A hand margin note `class order: positive, negative` is pencilled on the open paper just under card A's seals, left of the bench.
  - **Bench and chutes (under the cards, ~230px tall, full 608px):** the brass bench top is drawn with seeded rough strokes, rivets and a darker brass front rail. Two chute mouths open under the cards: a wide shallow brass trough slopes down-left into a tray stamped `positive` (x ≈ 128–274) and a mirrored trough slopes down-right into a tray stamped `negative` (x ≈ 334–480), separated by a central brass divider and a small maker's plate. Chute labels are hand 20px ink, stamped on the trays; a tiny drawn arrow on each tray lip reinforces the direction. The cards stay put on their brass slide rail in every state; the leading arrow tag and seal emphasis carry the verdict, and the bench geometry stays fixed in both modes.
  - **Formula plate (engraved on the front rail, body 13.5px, centred):** `[CLS] → pooler tanh → Wc, bc (768 × 2 + 2 = 1,538)`; immediately beneath it on a small taped slip in hand 14px: `Tiny 2-class head: 130`. A pencil calculation `768 × 2 + 2 = 1,538` is scribbled beside the plate, with a bracket over the `Wc` term.
  - **Controls and readout (directly under the bench, flex-wrap, 12px gap):** left: shared `Toggle` with label `Backbone`, checked `Full fine-tune`, unchecked `Freeze backbone` (default on/checked); middle: a `role="group" aria-label="Training step"` of three real buttons `Step 0`, `Step 1`, `Step 2` (default `Step 2`, `aria-pressed` on the active step, yellow highlighter swipe + ink underline); right: the **trainable stamp**, a drawn rough rubber-stamp outline rotated −2° holding small hand label `trainable` above a large body numeral (`109,483,778` when full, `1,538` when frozen; formatted via `fmt`). At 608 the three groups share one row when the shared `Toggle` fits; otherwise the stamp wraps to a right-aligned second line. No overflow.
  - **480px:** cards stack above the bench (each full width, ~440px, seals still side by side); bench chutes stay two columns; `Toggle` and three steps share one row, stamp readout drops below the bench right-aligned; formula wraps to two lines.
  - **350px:** card header 16px; seals become a two-row list per card (each row: 28px mini wax disc + class label + 48px ink bar + 3dp value, row ≥ 36px tall); bench compacts to two labelled chute trays (`positive` left, `negative` right); `Toggle` full width on its own row; three step buttons across (each ≥ 44px tall); trainable stamp below bench; formula wraps across two lines.
  - **280px:** cards compact (10px padding, header 15px, seal list 13px labels and 15px values, 38px bars); chutes compact two half-width trays; step buttons 3 across each ≥ 44px tall; formula wraps across three lines at 13px; stamp number 20px and fits `109,483,778`; margin note wraps beside seals; nothing clipped.
  - **Animates (only under `prefers-reduced-motion: no-preference`):** changing step or toggling Backbone fades the probability numerals and eases the seal bar widths over 140ms; the leading arrow tag fades 100ms; no card motion, no wax-stamp press, no looping.
  - **Static reduced-motion pose:** `Full fine-tune`, `Step 2`; card A seals `positive 0.924` (leading, double ink ring, arrow tag `→ positive`) and `negative 0.076`; card B seals `positive 0.076` and `negative 0.924` (leading, arrow tag `→ negative`); chutes `positive` / `negative` labelled; formula `[CLS] → pooler tanh → Wc, bc (768 × 2 + 2 = 1,538)`; `Tiny 2-class head: 130`; pencil formula `768 × 2 + 2 = 1,538` and margin note `class order: positive, negative` visible; trainable stamp `trainable 109,483,778`; check unanswered. Under reduced motion every step/toggle change updates instantly with no fade or width ease.

- **Interaction:**
  - **State:** `full: boolean` (default `true`) via shared `Toggle`; `step: 0 | 1 | 2` (default `2`); check state `{ pick: "1538" | "2304" | "2307" | null }` kept separate. Nothing uses `Math.random()`.
  - **Pinned table `PROBS[card][mode][step]`** (class order `[positive, negative]`; copied into `parts.tsx`/component from canon, never regenerated):

    | Card | Mode | Step 0 | Step 1 | Step 2 |
    | --- | --- | --- | --- | --- |
    | A · the mat was warm | Full fine-tune | `[0.574, 0.426]` | `[0.786, 0.214]` | `[0.924, 0.076]` |
    | A · the mat was warm | Freeze backbone | `[0.574, 0.426]` | `[0.646, 0.354]` | `[0.690, 0.310]` |
    | B · the film was dull | Full fine-tune | `[0.426, 0.574]` | `[0.214, 0.786]` | `[0.076, 0.924]` |
    | B · the film was dull | Freeze backbone | `[0.426, 0.574]` | `[0.354, 0.646]` | `[0.310, 0.690]` |

  - **Derived values:** `pA = PROBS.A[full ? "full" : "frozen"][step]`; `pB = PROBS.B[...]`; for each card `lead = p[0] > p[1] ? 0 : 1` (strict in every state; tie fallback to index 0), leading class name `CLS_NAMES[lead]` (`positive` / `negative`), leading tag `→ positive` / `→ negative`. `headParams = BERT_BASE.embd * 2 + 2` (1,538); `trainable = full ? BERT_BASE.backbone + BERT_BASE.pooler + headParams : headParams` → `109,483,778` or `1,538`; render with `fmt`. Probability labels use `p.toFixed(3)`.
  - **Controls:**
    - `Toggle` `Backbone`: `id="b6-backbone"`, `label="Backbone"`, `checked={full}`, `onChange={setFull}`, `offText="Freeze backbone"`, `onText="Full fine-tune"`; `role="switch"`, wrapped in a ≥ 44px hit row (the shared switch is 32px tall — pad or wrap it via scoped CSS). Turning it off freezes backbone + pooler, leaving only the 1,538-number head trainable; both cards' seals update to the frozen column at the current step, and the stamp flips to `1,538`. Turning it back on restores the full column and `109,483,778`.
    - Step buttons: three real `<button type="button">` inside `role="group" aria-label="Training step"`, labels `Step 0`, `Step 1`, `Step 2`, default `Step 2`; `aria-pressed={step === i}`; Enter/Space selects; ≥ 44px tall and ≥ 64px wide at 608px, 3 across ≥ 44px tall at 280px. Selecting a step updates both cards' seals at once. At Step 0 both modes show identical seals (`[0.574, 0.426]` / `[0.426, 0.574]`), since no training has happened yet; by Step 2 full fine-tuning reaches `0.924 / 0.076` while frozen reaches only `0.690 / 0.310`.
    - Cards, seals, chutes, formula and stamp are plain outputs (not buttons). No drag. Readout is plain output, no live region (reserved for the check).
  - **Keyboard / focus:** DOM order = `Toggle Backbone` → `Step 0` → `Step 1` → `Step 2` → check option buttons. Shared dashed pen-blue `:focus-visible` ring; focus stays on the control after activation. Enter/Space activate buttons and toggle; no pointer-only affordance.
  - **Live region:** one visually hidden `role="status" aria-live="polite" aria-atomic="true"` node, used only by the check. Scene changes are not announced through it (Toggle and `aria-pressed` steps announce themselves).

- **Copy:**
  - Heading (shell): `One small head on top.`
  - Intro (shell): For sentiment or topic, BERT adds a tiny classification head to the pooled [CLS] row and fine-tunes every weight.
  - **Body paragraph (only prose; 62 words):** Fine-tuning swaps the pretraining heads for one small task head. Take the pooled [CLS] row — a 768-number summary of the whole review — and pass it through a 768 × 2 matrix plus a bias. That head holds just 1,538 numbers. Then train everything: 109,483,778 weights. Freeze the backbone and only the 1,538 head moves — slower to adapt, much cheaper.
  - **Labels and strings (excluded from prose word count):** card headers `A · the mat was warm`, `B · the film was dull`; card sentences `the mat was warm`, `the film was dull`; chutes `positive`, `negative`; toggle label `Backbone`, states `Freeze backbone` / `Full fine-tune`; step buttons `Step 0`, `Step 1`, `Step 2`; group label `Training step`; trainable readout `trainable`; head formula `[CLS] → pooler tanh → Wc, bc (768 × 2 + 2 = 1,538)`; tiny note `Tiny 2-class head: 130`; margin note `class order: positive, negative`; leading arrow tags `→ positive` / `→ negative`; pencil note `768 × 2 + 2 = 1,538`.
  - Prose count: 62 words (body paragraph; excluding labels, code and feedback strings). No extra caption or bridge line.

- **Check yourself:** Format: **three brass number plates** laid on the open paper under the bench, no frame and no quiz panel. Placement: below the controls and above the code snippet. Prompt sits directly above the plates in body font 16px (it is a 14-word sentence, so never Patrick Hand); each plate is a real `<button type="button">` (min-height 48px; at 608px min-width 92px, rough brass plate with bolted corner dots; flex-wrap below so at 280px all three fit three-across with ≥44px width and ≥48px height and never overflow), `aria-pressed` on the most recent selection, Enter/Space selects.
  - **Prompt:** BERT-base gets a 3-class task head. How many numbers are in that head alone?
  - **Options (exact labels, left to right):** `1,538` · `2,304` · `2,307` (group `role="group" aria-label="Numbers in a 3-class head"`).
  - **Correct answer:** `2,307`.
  - **Nudges (body font 15px with a small drawn pencil arrow, never a red X, never a failure word such as 'wrong'):**
    - On `1,538`: `1,538 is the 2-class head (768 × 2 + 2). Three classes need another column plus its bias.`
    - On `2,304`: `That's 768 × 3 — the weights alone. Don't forget the 3 bias numbers.`
  - **On `2,307` (correct):** mint drawn inline-SVG tick stamp over the plate + body-font explanation: `Yes — 768 × 3 + 3 = 2,307. A 2-class head was 1,538; a 3-class head adds 769 numbers.`
  - **Reveal (body font below the plates, shown with the correct state):** `K classes need 768 × K + K: 2 classes → 1,538; 3 classes → 2,307. In full fine-tuning all 109,483,778 numbers train; freezing the backbone leaves only the head.`
  - **Retries / live region:** all three plates stay enabled; picking another plate replaces the nudge or correct state immediately; no failure is stored. Visible feedback text is announced once through the chapter's single `aria-live="polite"` status node (do not duplicate into a second region). Keyboard: plates are ordinary buttons in tab order; focus stays on the pressed plate for instant retry. Secondary controls all ≥ 44px.

- **Python snippet:** `classify.py` — tested with `python3` + NumPy 2.5.4 (13 lines).

  ```python
  import numpy as np

  rng = np.random.default_rng(0)
  B, T, C, K = 2, 6, 768, 2
  x = rng.normal(0, 0.2, (B, T, C))               # encoder output
  Wp, bp = rng.normal(0, 0.1, (C, C)), np.zeros(C)
  Wc, bc = rng.normal(0, 0.1, (C, K)), np.zeros(K)
  cls = x[:, 0]                                   # [CLS] row only
  pooled = np.tanh(cls @ Wp + bp)                 # pooler -> (B, C)
  logits = pooled @ Wc + bc                       # task head -> (B, K)
  print(cls.shape, pooled.shape, logits.shape)
  print("logits:", np.round(logits, 2).tolist())
  print("head params:", C * K + K, "| tiny 2-class:", 64 * 2 + 2, "| base 3-class:", 768 * 3 + 3)
  ```

  Exact output:

  ```
  (2, 768) (2, 768) (2, 2)
  logits: [[-1.27, 2.48], [2.24, -0.11]]
  head params: 1538 | tiny 2-class: 130 | base 3-class: 2307
  ```

  Point at: `cls = x[:, 0]` — only the `[CLS]` slot at index 0 feeds the pooler and task head; the pooler applies `tanh(cls @ Wp + bp)` before `Wc, bc`. And `C * K + K` — one weight column plus one bias per class: 2 classes → 1,538, 3 classes → 2,307, Tiny 2-class → 130. The snippet uses random weights, so `logits [[-1.27, 2.48], [2.24, -0.11]]` is a shape demo and is not the UI verdicts (those are the pinned table above).

- **Numbers:** every value below is from `BRIEF.md` canon / `src/bert/data.ts` or from the verified snippet run.
  - **Pinned probabilities** (canon; class order `[positive, negative]`): Card A full `[0.574, 0.426]` → `[0.786, 0.214]` → `[0.924, 0.076]`; Card A frozen `[0.574, 0.426]` → `[0.646, 0.354]` → `[0.690, 0.310]`; Card B full `[0.426, 0.574]` → `[0.214, 0.786]` → `[0.076, 0.924]`; Card B frozen `[0.426, 0.574]` → `[0.354, 0.646]` → `[0.310, 0.690]`. Every pair sums to 1.000; displayed with `.toFixed(3)` (`0.924`, `0.076`, …).
  - **Head counts:** formula `C × K + K`; base 2-class `768 × 2 + 2 = 1,538`; base 3-class `768 × 3 + 3 = 2,307`; weights-only decoy `768 × 3 = 2,304`; extra for a third class `2,307 − 1,538 = 769`; Tiny 2-class `64 × 2 + 2 = 130`.
  - **Trainable counts:** full fine-tune = `BERT_BASE.backbone` 108,891,648 + `BERT_BASE.pooler` 590,592 + head 1,538 = **109,483,778**; frozen backbone = **1,538** (the head only; pooler is frozen with the backbone). Pooler itself is `768² + 768 = 590,592`; pooled `[CLS]` row is 768 numbers.
  - **Snippet run:** shapes `(2, 768) (2, 768) (2, 2)`; random logits `[[-1.27, 2.48], [2.24, -0.11]]`; head line `1538 | tiny 2-class: 130 | base 3-class: 2307`.
  - **Scaling rule for the UI:** `PROBS` is a pinned local constant; never recompute probabilities from logits in the browser. Use `fmt` for `109,483,778`, `1,538`, `130` etc.; never pass probabilities or MiB through `fmt`.

- **Hand-drawn details:**
  1. **Two brass chutes with stamped tray labels** (`positive` left, `negative` right) and rivets; the leading wax seal carries a pen-blue curved arrow + `→ positive` / `→ negative` tag and a double ink ring, so direction is carried by shape, arrow and text rather than colour.
  2. **Pencil formula bracket** on the bench rail under the engraved formula plate: `768 × 2 + 2 = 1,538` with a small brace splitting `Wc` (768 × 2) from `bc` (+2).
  3. **Rubber trainable stamp** drawn as a rough rotated outline reading `trainable` over `109,483,778`, flipping to `1,538` when the backbone is frozen — a stamp, not a bordered card.
  4. **Taped slip** at the bench foot reading `Tiny 2-class head: 130` and a margin note `class order: positive, negative` pinned beside card A's seals.

- **Avoid:**
  - Do not reuse GPT-2 4.2 / 6.0 voting-booth or raffle props (ballot box, voting slips, drum, tally) or Llama 3 6.0 funnel-and-tube imagery.
  - Do not resemble 4.2's two reception desks or reading-room directory wall, 2.2's three-bin postal sorter, or 5.1's cloakroom wall; no hotel imagery anywhere.
  - Do not confuse the raw `[CLS]` row `x[:, 0]` with the pooled row `tanh(cls @ Wp + bp)`; the head reads the pooled row.
  - Do not omit the pooler from the full trainable count (backbone + pooler + head = 109,483,778, not 108,893,186) and do not say freezing leaves the pooler trainable (it leaves only the 1,538 head).
  - Never swap the class order: always `[positive, negative]` on both cards and in copy. Do not show Step 0 differing between full and frozen.
  - Do not say the probabilities "prove" the model understands sentiment; the pinned values are an illustrative fine-tuning trace. No claim about benchmark accuracy.
  - Do not add a second live region or mark a miss in red or with a cross glyph.

- **Implementation hints:**
  - Files: `src/bert/chapters/lesson6/Ch6_0Classify.tsx`, shared constants/helpers in `parts.tsx`, styles in `lesson.css` under `.b6-ch0` with `container-type: inline-size`.
  - Imports: `useState` from `"react"`; `CodeBlock` from `"../../../gpt2/kit/CodeBlock"`; `Toggle` from `"../../../components/Toggle"`; `Py`, `MarginNote` from `"../../../gpt2/kit/ui"` only if used; `BERT_BASE`, `fmt` from `"../../data"`; `roughLine`, `roughRect`, `roughArrow`, `roughEllipse` from `"../../../lib/rough"` if drawing the bench; `usePrefersReducedMotion` from `"../../../home/useReducedMotion"` only if a JS timer is added (prefer CSS-only transitions inside `@media (prefers-reduced-motion: no-preference)`); `import "./lesson.css"`. Import only what is used (`noUnusedLocals`).
  - Local data/helpers in `parts.tsx`: `PROBS_60` keyed by card `A | B` and mode `full | frozen`, each `[ [p0, p1], [p0, p1], [p0, p1] ]`; `CLASS_NAMES_60 = ["positive", "negative"] as const`; `leadOf(pair)`; `trainable60(full)` using `BERT_BASE.backbone + BERT_BASE.pooler + (BERT_BASE.embd * 2 + 2)` vs `BERT_BASE.embd * 2 + 2`; `CLASSIFY_PY` and `CLASSIFY_OUT` strings for `CodeBlock`. Unit-check `trainable60(true) === 109483778`, `trainable60(false) === 1538`, and that every pinned pair sums to 1.
  - Rendering: bench, cards, wax seals, chutes and stamp as HTML + inline SVG/rough helpers (seals as scalloped SVG circles with a `<title>` or adjacent plain text; cards as `<article>`-like divs, not buttons). Keep the Ch6 root scoped `.b6-ch0`; container queries `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)`.
  - Accessibility: `Toggle` `id="b6-backbone"`, wrapped in a ≥ 44px hit row; step group `role="group" aria-label="Training step"`; each step `aria-pressed`; check plates `aria-pressed` with `aria-label` equal to the visible number; single visually hidden `role="status" aria-live="polite" aria-atomic="true"` for check feedback only; verify probabilities shown as `p.toFixed(3)` and integers via `fmt`; focus stays put on click/keyboard; no `Math.random()`; all visual state distinguishable by text/arrow/ring/weight, never colour alone.

---

## 6.1 — Pairs · "Two sentences, one verdict."

- **Intro (one line, shown under the title):** Put sentence B after [SEP] with segment 1. [CLS] reads both together — enough for next-sentence or entailment.

- **Why this, now:** A single-sentence classifier cannot answer whether sentence B follows sentence A or whether A entails B. BERT already knows how to pack a pair into one row; stamp segment 1 on everything after the first `[SEP]`, let bidirectional attention read across both sentences, and one pooled `[CLS]` summary feeds a tiny pair head for the IsNext / NotNext verdict.

- **Main visual:** **Open two-page spread with ribbon bookmark** — an open-paper scene, no container panel, ~430px tall at 608px. Two cream pages sit on the desk with rough pencil edges, stacked-page hints and a shaded gutter; a marker-red ribbon bookmark hangs down the gutter between them. The left page is 344px wide, the gutter 20px and the right page 244px (total 608px). No inner framed panels; the pages are drawn objects, and the controls, verdict bars and weight strip sit directly on the page paper.
  - **Left page (344px, padding 6px):** top row holds the shared `Toggle` labelled `Segment stamps` (checked by default, states `Off` / `On`) aligned right. Under it, the **14-slot pair row** in a 7-column × 2-row grid (column gap 4px, row gap 12px; each slot button 44px wide × 62px tall, `aria-pressed` when selected, rough ink slot outline, selected slot gets an ink ring + yellow highlighter corner). Row 1 holds slots 0–6 (`[CLS]`, `the`, `cat`, `sat`, `on`, `the`, `mat`), row 2 holds slots 7–13 (`[SEP]`, then the selected B card's five words, then `[SEP]`). Every slot shows a tiny pencil position numeral at top-left (0–13), the token in hand 13px (body for `[SEP]`/`[CLS]`), and, when `Segment stamps` is on, a drawn segment stamp at bottom-centre: segment `0` is a round stamp, segment `1` is a square stamp, each containing its numeral `0` or `1` (shape + numeral, not colour alone). Toggling `Segment stamps` off removes the stamps (slots keep their height so nothing jumps); verdicts and readout do not change. Under the row: hand note `positions 0–13 · slot 0 [CLS]` (pencil 14px) and, beside the row break at slot 8, the margin note `segment 1 starts after the first [SEP]` (hand 15px) with a small pencil bracket from slot 7 (the first `[SEP]`, closing sentence A) to slot 8. Below that, the **slot readout** as four labelled fields in one row (wrapping at narrow widths): `token`, `segment`, `position`, `mask` with visible values separated by pencil dots — default `[CLS] · segment 0 · position 0 · mask 1`; slot 8 on the default card gives `it · segment 1 · position 8 · mask 1`; slot 13 gives `[SEP] · segment 1 · position 13 · mask 1`. No token ids appear anywhere in this chapter. The lower half of the left page stays open paper carrying a long pen-blue pencil arrow from slot 0's `[CLS]` across the gutter to the verdict panel on page B.
  - **Right page (244px, padding 8px):** top: three **B-card buttons** stacked full width, each a real `<button type="button">` ≥ 44px tall with rough card edge (`it slept in the sun`, `the stock market fell hard`, `the cat flew to Mars`; default first, `aria-pressed` on the active card, active card gets ink underline + yellow swipe). Below them the **verdict panel**: two hand-drawn bar rows labelled `IsNext` and `NotNext`; each row has the label, a 112px × 12px track with ink bar width `p × 100%` (so `0.860` fills 86%, `0.140` fills 14%), and its 3dp number (`.toFixed(3)`, e.g. `0.860`, `0.140`) printed beside the bar; verdict bars are plain outputs. Below the verdict, heading `[CLS] weights · pinned` (hand 15px) with pencil note `fixed illustrative weights` (hand 13px) and the **14-cell weight strip** in a 7 × 2 grid (cells 30px × 34px, gap 3px): each cell shows the weight `.toFixed(2)` (`0.04`, `0.05`, `0.18`, `0.10`, `0.03`, `0.04`, `0.12`, `0.04`, `0.20`, `0.10`, `0.02`, `0.03`, `0.05`, `0.00`). Pencil brackets under cells 0–7 (`A 0.60`) and cells 8–13 (`B 0.40`) total the halves; cell 0 is circled in pen-blue and its pencil arrow points across the gutter to the verdict panel, tying the pooled `[CLS]` row to the verdict. The weights are the same on every B card and are labelled `fixed illustrative weights` so they are never read as computed from the new B text.
  - **480px:** the right page moves below the left page in one column; left page full width with pair row 7 + 7 and toggle; below it a two-column row of B cards (left, 236px) and verdict panel (right, ~184px); pinned weight strip full width below (7 × 2 cells, 34px cells); ribbon becomes a short tab at the top of the single-column layout.
  - **350px:** pair row wraps in 2 rows of 7 compact slots (44px × 52px, 2px gap = 320px); B cards stack as full-width buttons; verdict bars full width; weight strip stays a 14-cell 7 × 2 mini-grid with 11px values; readout fields wrap as needed; notes wrap naturally.
  - **280px:** slots become a 2-column × 7-row grid of full-width buttons (≥ 44px tall, DOM order 0–13 reading row-major; token left, segment stamp right); B cards 3 full-width rows; verdict bars stack (label above, bar full width, number right); readout becomes a definition list (2 × 2 fields `token`, `segment`, `position`, `mask`); pinned weights become a 2-column × 7-row grid (row-major slots 0–13) with slot number and value labels (`0 · 0.04` … `13 · 0.00`) and the totals `A 0.60` / `B 0.40` beneath; no horizontal overflow.
  - **Animates (only under `prefers-reduced-motion: no-preference`):** switching B card or slot eases verdict bar widths over 160ms and fades the selected slot's ink ring/highlight 100ms; no page-turn, no ribbon motion, no looping.
  - **Static reduced-motion pose:** default B card `it slept in the sun`, `Segment stamps` on, slot 0 selected (`[CLS]`), full 14-slot row visible (`[CLS] the cat sat on the mat [SEP] it slept in the sun [SEP]`), readout `[CLS] · segment 0 · position 0 · mask 1`, verdict `IsNext 0.860` / `NotNext 0.140` with bars at 86% / 14%, pinned weights strip and totals `A 0.60` / `B 0.40`; notes `positions 0–13 · slot 0 [CLS]`, `segment 1 starts after the first [SEP]` and `fixed illustrative weights` visible; check unanswered. Under reduced motion every B-card, slot and toggle change snaps instantly with no easing.

- **Interaction:**
  - **State:** `card: 0 | 1 | 2` (default `0`); `slot: number` 0–13 (default `0`); `stamps: boolean` (default `true`); check state `{ pick: "cls" | "sep1" | "it" | "mat" | null }` separate.
  - **Pinned constants:**
    - `PAIR_A = ["[CLS]", "the", "cat", "sat", "on", "the", "mat", "[SEP]"]` (8 tokens, slots 0–7).
    - `PAIR_CARDS = [{ b: "it slept in the sun", isNext: 0.86, notNext: 0.14 }, { b: "the stock market fell hard", isNext: 0.11, notNext: 0.89 }, { b: "the cat flew to Mars", isNext: 0.24, notNext: 0.76 }]` (each B exactly 5 words → every pair row is 14 tokens).
    - `PAIR_WEIGHTS = [0.04, 0.05, 0.18, 0.10, 0.03, 0.04, 0.12, 0.04, 0.20, 0.10, 0.02, 0.03, 0.05, 0.00]` (length 14, fixed on every B card).
  - **Derived values:** `bWords = PAIR_CARDS[card].b.split(" ")`; `tokens = [...PAIR_A, ...bWords, "[SEP]"]` (length 14). For slot `i`: `token = tokens[i]`; `segment = i <= 7 ? 0 : 1`; `position = i`; `mask = 1`. Verdict display numbers use `.toFixed(3)`: card 0 `0.860 / 0.140`; card 1 `0.110 / 0.890`; card 2 `0.240 / 0.760`. Bar width percentages = `p * 100` (86.0, 14.0, 11.0, 89.0, 24.0, 76.0). Weight totals: `A 0.60` (slots 0–7, 8 cells), `B 0.40` (slots 8–13, 6 cells); cell values `.toFixed(2)`.
  - **Controls:**
    - 14 slot buttons (real `<button type="button">`): `aria-pressed={slot === i}`, ≥ 44px in both dimensions at every width, `aria-label` e.g. `slot 0: [CLS], segment 0, position 0, mask 1` (include `selected` when active); selecting updates the readout and the pen-blue highlight; selecting slot ≥ 8 on another card shows that card's token at that position (e.g. slot 8 is `it` on card 0, `the` on cards 1 and 2; slot 13 is always `[SEP]`).
    - Three B-card buttons: `aria-pressed={card === i}`, ≥ 44px tall, Enter/Space selects; changes slots 8–12 text, the verdict bars/numbers, and leaves segments/positions/mask and pinned weights unchanged.
    - Shared `Toggle` `Segment stamps`: `id="b6-stamps"`, `label="Segment stamps"`, `checked={stamps}`, `onChange={setStamps}`, `offText="Off"`, `onText="On"`, wrapped in a ≥ 44px hit row (the shared switch is 32px tall — pad or wrap it via scoped CSS); hides/shows segment stamps on every slot without changing the readout, verdict or weights.
    - No drag. B cards and slots are the only scene controls; verdict bars, weight cells and readout are plain outputs. Live region is reserved for the check.
  - **Transitions:** switching card/slot/toggle snaps logically (CSS ease ≤ 160ms only under no-preference). Slot selection persists across card changes.
  - **Accessibility:** keyboard order = `Segment stamps` toggle → 14 slot buttons in order 0–13 → three B-card buttons → check options. Shared dashed pen-blue focus ring; Enter/Space activate. Text labels and numbers accompany every coloured bar/stamp. One visually hidden `role="status" aria-live="polite" aria-atomic="true"` node for the check only; the readout is a plain `<dl>`/`<output>`, not a live region.

- **Copy:**
  - Heading (shell): `Two sentences, one verdict.`
  - Intro (shell): Put sentence B after [SEP] with segment 1. [CLS] reads both together — enough for next-sentence or entailment.
  - **Body paragraph (only prose; 57 words):** Some tasks need two sentences together. Put sentence A first, then [SEP], then sentence B — same packed row, same encoder. The segment stamp changes from 0 to 1 at B. A single [CLS] row reads across both pages; its pooled vector feeds a tiny head that decides IsNext / NotNext, or entailment. Same reader, new question.
  - **Labels and strings (excluded from prose word count):** sentence A `the cat sat on the mat`; B cards `it slept in the sun`, `the stock market fell hard`, `the cat flew to Mars`; toggle `Segment stamps` (states `Off` / `On`); weights heading `[CLS] weights · pinned`; totals `A 0.60` / `B 0.40`; verdict labels `IsNext` / `NotNext`; verdict numbers `0.860`, `0.140`, `0.110`, `0.890`, `0.240`, `0.760`; slot readout fields `token`, `segment`, `position`, `mask`; readout strings `[CLS] · segment 0 · position 0 · mask 1`, `it · segment 1 · position 8 · mask 1`, `[SEP] · segment 1 · position 13 · mask 1`; note `positions 0–13 · slot 0 [CLS]`; note `fixed illustrative weights`; margin note `segment 1 starts after the first [SEP]`; segment stamps `0` / `1`; weight values `0.04` `0.05` `0.18` `0.10` `0.03` `0.04` `0.12` `0.04` `0.20` `0.10` `0.02` `0.03` `0.05` `0.00`.
  - Prose count: 57 words (body paragraph; excluding labels, code and feedback strings). No extra caption or bridge line.

- **Check yourself:** Format: **four page tabs** laid on the open paper just under the spread — torn cream index tabs with a folded corner, arranged in a row at 608px (2 × 2 at ≤ 350px, stacked at 280px if needed), no frame and no quiz panel. Placement: below the spread and above the code snippet. Prompt sits directly above the tabs in body font 16px (it is a 10-word sentence, so never Patrick Hand). Each tab is a real `<button type="button">` ≥ 48px tall, `aria-pressed` on the most recent pick, Enter/Space selects.
  - **Prompt:** `Tap the token whose pooled row feeds the pair head.`
  - **Options (exact labels, left to right):** `[CLS]` · `first [SEP]` · `it` · `mat` (group `role="group" aria-label="Token that feeds the pair head"`).
  - **Correct answer:** `[CLS]`.
  - **Nudges (body font 15px with a small drawn pencil arrow; never a red X, never a failure word such as 'wrong'):**
    - On `first [SEP]`: `The first [SEP] closes sentence A. The pooler reads slot 0 — the [CLS] row.`
    - On `it`: `it is an ordinary token in sentence B. Only one slot is set aside as the summary.`
    - On `mat`: `mat ends sentence A; the summary token sits before it at slot 0.`
  - **On `[CLS]` (correct):** mint drawn inline-SVG tick stamp on the `[CLS]` tab + body-font explanation: `Yes — pooled [CLS] (tanh([CLS] @ Wp + bp)) feeds the NSP / pair head.`
  - **Reveal (body font below the tabs, shown with the correct state):** `Slot 0 [CLS] holds the pair summary; the head is pooled @ Wn + bn with 1,538 numbers (768 × 2 + 2).`
  - **Retries / live region:** all four tabs stay enabled; picking another tab replaces the nudge or correct state; nothing is stored as failure. Visible feedback is announced once through the chapter's single `aria-live="polite"` status node. Keyboard: tabs are ordinary buttons in tab order; focus stays on the pressed tab. Every option ≥ 44px tall.

- **Python snippet:** `pairs.py` — tested with `python3` + NumPy 2.5.4 (10 lines).

  ```python
  import numpy as np

  rng = np.random.default_rng(0)
  segs = np.array([0, 0, 0, 0, 1, 1, 1])          # [CLS] the cat [SEP] it slept [SEP]
  pos  = np.arange(len(segs))
  pooled = np.tanh(rng.normal(0, 0.5, 768))       # pooled [CLS] row, (768,)
  Wn, bn = rng.normal(0, 0.05, (768, 2)), np.zeros(2)
  logits = pooled @ Wn + bn                       # NSP head -> (2,)
  print("segs", segs.tolist(), "| pos", pos.tolist())
  print("nsp logits", np.round(logits, 2).tolist(), "| head params:", 768 * 2 + 2)
  ```

  Exact output:

  ```
  segs [0, 0, 0, 0, 1, 1, 1] | pos [0, 1, 2, 3, 4, 5, 6]
  nsp logits [-0.14, 0.15] | head params: 1538
  ```

  Point at: `segs = np.array([0, 0, 0, 0, 1, 1, 1])` — segment 1 begins immediately after the first `[SEP]` (slot 4 in the toy 7-token pair; slot 8 in the 14-slot UI pair); `pooled @ Wn + bn` — the pair head reads the same pooled `[CLS]` row and holds `768 × 2 + 2 = 1,538` numbers. The snippet is a 7-token toy pair with random weights; its logits `[-0.14, 0.15]` are a shape demo, not the UI verdicts (pinned above).

- **Numbers:** every value below is from `BRIEF.md` canon or the verified snippet run.
  - **Pair geometry:** sentence A `the cat sat on the mat` (6 words) + sentence B (5 words on all three cards); each 14-slot row = 1 `[CLS]` + 6 A words + 1 `[SEP]` + 5 B words + 1 `[SEP]` = 14 tokens. Segments: slots 0–7 → `0` (8 slots: `[CLS]` through the first `[SEP]`); slots 8–13 → `1` (6 slots: B's five words plus the final `[SEP]`). Positions 0–13; mask all `1`; no padding. Example rows: card 0 `[CLS] the cat sat on the mat [SEP] it slept in the sun [SEP]`; card 1 `[CLS] the cat sat on the mat [SEP] the stock market fell hard [SEP]`; card 2 `[CLS] the cat sat on the mat [SEP] the cat flew to Mars [SEP]`.
  - **Pinned `[CLS]` weights** (fixed illustrative fixture, length 14): `[0.04, 0.05, 0.18, 0.10, 0.03, 0.04, 0.12, 0.04, 0.20, 0.10, 0.02, 0.03, 0.05, 0.00]`. Sum = 1.00; sentence A subtotal (slots 0–7) = 0.60; sentence B subtotal (slots 8–13) = 0.40; displayed as `A 0.60` / `B 0.40` with cells at 2dp and the pencil note `fixed illustrative weights`. Same on every B card by construction — not computed from B text.
  - **Pinned verdicts** (3dp display): `it slept in the sun` IsNext 0.860 / NotNext 0.140 (86% / 14%); `the stock market fell hard` 0.110 / 0.890 (11% / 89%); `the cat flew to Mars` 0.240 / 0.760 (24% / 76%). Each pair sums to 1.000.
  - **Head count:** NSP / pair head `768 × 2 + 2 = 1,538` (same shape and count as the 2-class classification head of 6.0).
  - **Snippet run:** `segs [0, 0, 0, 0, 1, 1, 1] | pos [0, 1, 2, 3, 4, 5, 6]` and `nsp logits [-0.14, 0.15] | head params: 1538` (toy 7-token pair, random weights, seed 0; not UI verdicts).
  - **Readout:** no ids shown; three verified examples: slot 0 → `[CLS] · segment 0 · position 0 · mask 1`; slot 8 default card → `it · segment 1 · position 8 · mask 1`; slot 13 → `[SEP] · segment 1 · position 13 · mask 1`.

- **Hand-drawn details:**
  1. **Ribbon bookmark** in marker-red hangs down the gutter between page A and page B, poking below the page edge — the pair's physical boundary, not a panel divider.
  2. **Segment stamps 0/1** on every slot: round stamp for `0`, square stamp for `1`, numeral inside both — so the switch from A to B is readable by shape, numeral and position, never colour alone; the first `[SEP]` (slot 7) visibly carries round `0`, and slot 8 carries square `1`.
  3. **Pencil arrow** from the circled slot 0 (`[CLS]`) across the gutter into the verdict panel, plus a small pencil bracket from slot 7 to slot 8 labelled `segment 1 starts after the first [SEP]`.
  4. **Circled weight totals** `A 0.60` and `B 0.40` under the pinned weight grid, with pencil brackets grouping cells 0–7 and 8–13.

- **Avoid:**
  - Do not reuse GPT-2 3.0 library slips or 5.3 text box, Llama 6.1 pallet rack / ticket cards, or BERT 1.2's film strip, 1.3's cutaway model or 6.3's fold-out poster. This is an open book spread, not a strip or a card tray.
  - Do not claim `[SEP]` is pooled: the pooler reads slot 0, the `[CLS]` row. Do not say `it` or `mat` summarize the pair.
  - Do not claim the pinned `[CLS]` weights are derived from each B card; they are a fixed illustrative fixture (label `fixed illustrative weights`). Do not recompute them or change them when the card changes.
  - Never show a segment id `2`; `type_vocab_size` is 2 (`0` for A and its `[SEP]`, `1` for B and its closing `[SEP]`). Do not show token ids in the slot readout.
  - Do not swap verdict labels or use 2dp numbers for verdicts (use 3dp: `0.860`, `0.140`, …); weights use the pinned 2dp values (`0.04`, …).
  - Do not add `[MASK]` tokens or masked-LM language here; fine-tuning pairs have no masks. Do not add a second live region or mark misses in red.

- **Implementation hints:**
  - Files: `src/bert/chapters/lesson6/Ch6_1Pairs.tsx`, shared constants/helpers in `parts.tsx`, styles in `lesson.css` under `.b6-ch1` with `container-type: inline-size`.
  - Imports: `useState` from `"react"`; `CodeBlock` from `"../../../gpt2/kit/CodeBlock"`; `Toggle` from `"../../../components/Toggle"`; `Py`, `MarginNote` from `"../../../gpt2/kit/ui"` only if used; `roughLine`, `roughRect`, `roughArrow`, `roughEllipse` from `"../../../lib/rough"` if drawing pages/ribbon; `usePrefersReducedMotion` from `"../../../home/useReducedMotion"` only if a JS timer is added (prefer CSS-only transitions gated on `prefers-reduced-motion: no-preference`); `import "./lesson.css"`. No `data.ts` import is needed unless you display a canonical count; keep literal `1,538` in the check reveal.
  - Local data/helpers in `parts.tsx`: `PAIR_A`, `PAIR_CARDS`, `PAIR_WEIGHTS`, `pairTokens(b)`, `segmentOf(i) = i <= 7 ? 0 : 1`, `positionOf(i) = i`, `maskOf(i) = 1`, `weightSums()` returning `{ a: 0.60, b: 0.40 }`; `PAIRS_PY`, `PAIRS_OUT` strings. Unit-check `pairTokens(PAIR_CARDS[i].b).length === 14` for all three cards, `PAIR_WEIGHTS.length === 14`, sum `1.00`, first 8 sum `0.60`, last 6 sum `0.40`.
  - Rendering: spread as CSS grid `344px 20px minmax(0, 1fr)` at 608px, stacking under the `@container (max-width: 480px)` query; pair row grid `repeat(7, 44px)` at 608/480/350 (compact 44 × 52 with 2px gap at ≤ 350px), `repeat(2, minmax(0, 1fr))` at ≤ 300px for the 280 layout (DOM order 0–13 keeps reading order). Slot buttons carry `aria-pressed` and an `aria-label` with token, segment, position, mask. Ribbon as inline SVG/pseudo-element. Weight strip cells are plain divs with values `.toFixed(2)`. Toggle `id="b6-stamps"`.
  - Container queries: `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)` scoped under `.b6-ch1`. Single visually hidden `role="status" aria-live="polite" aria-atomic="true"` node for check feedback; readout plain output (not live). Check tabs `aria-pressed`; no `Math.random()`; all targets ≥ 44px at 280px; no horizontal overflow.

---

## 6.2 — Scale · "Turn the knobs up to BERT-base."

- **Intro (one line, shown under the title):** Twelve layers, 768 wide, 12 heads, 30,522 pieces. Watch 110M numbers appear as you turn each dial.

- **Why this, now:** Tiny BERT (2 layers, 64 wide, 260 pieces, 129,798 numbers) and `bert-base-uncased` are the same architecture at different sizes. Six architecture dials — layers, width, heads, FFN size, vocabulary and context length — drive one live ledger built from the parameter-count formulas, so the learner sees where 110,106,428 numbers come from and discovers that the 12 encoder layers outweigh the embeddings.

- **Main visual:** **Printer's type-case wall with six brass dials and a tall hanging ledger** — an open-paper scene, no container panel, ~470px tall at 608px. A wooden type-case cabinet (356px wide) stands on the left; a ruled paper ledger (228px wide) hangs from a brass nail and two cords on the right; a 24px gutter separates them. Preset plates sit above the stage; nothing is wrapped in a bordered UI panel, and the ledger is a drawn sheet on the page.
  - **Preset row (above the stage, left-aligned, flex-wrap, 8px gap):** three brass plate buttons `Tiny`, `BERT-base`, `BERT-large`, each a real `<button type="button">` with min-height 40px (secondary control, ≥ 36px), `aria-pressed` when the live config exactly equals that preset. Active plate gets a yellow highlighter swipe and ink underline; default `Tiny`. Touching any slider updates the config and derives the pressed preset by equality (none pressed when in between).
  - **Type-case wall (left, 356px):** a rough ink-and-pencil wooden cabinet with six horizontal cases stacked top→bottom in fixed order: `layers`, `hidden size`, `heads`, `FFN size`, `vocab`, `max positions`. Each case (~64px tall) has a case lip label (hand 18px) on the left, a cream value tag on the right in body 700 16px showing the live value (`fmt`-formatted: `2`, `64`, `4`, `256`, `260`, `64` at default), and beneath it a native range input styled as a brass dial: 44px touch height, faint ruled track, visible 22px round brass thumb (CSS radial gradient/inline SVG), pencil end ticks at the slider min and max (10.5px). Empty type-sort compartments are pencilled behind the dials for texture (decorative, `aria-hidden`). Ranges and steps: `layers` 2–24 step 1 (default 2, end labels `2` / `24`); `hidden size` 64–1,024 step 64 (64, `64` / `1,024`); `heads` 4–16 step 4 (4, `4` / `16`); `FFN size` 256–4,096 step 256 (256, `256` / `4,096`); `vocab` 260–30,522 step 1 (260, `260` / `30,522`); `max positions` 64–512 step 64 (64, `64` / `512`). Each slider's `valueText` includes the label and formatted value (e.g. `layers 12`, `hidden size 768`, `vocab 30,522`, `max positions 512`).
  - **Hanging ledger (right, 228px):** a sheet of paper hung from a drawn brass nail at top centre by two ink cords, with faint ruled lines and no outer box. Heading `type ledger` (hand 20px). Five ruled part rows, each with part label left (hand 16px), its formula as a small body/pencil 11px sub-line (not the hand face; wraps at 228px), and its integer value right in body 700 15px via `fmt`:
    - `embeddings` — formula `emb = V·C + P·C + 2C + 2C`
    - `encoder layers` — formula `layer = 4(C² + C) + 4C + (C·I + I) + (I·C + C)` with the compact line `encoder layers = L · layer` beneath it
    - `pooler` — formula `pooler = C² + C`
    - `MLM head` — formula `mlm = C² + C + 2C + V`
    - `NSP head` — formula `nsp = 2C + 2`
    Beneath a double rule: `total` row (label left, value right in 22px bold, e.g. `110,106,428`, with formula sub-line `total = emb + L·layer + pooler + mlm + nsp`), `fp32` row (label left, value right e.g. `420.0 MiB`), `head_dim` row (label left, value right e.g. `64`, with sub-line `C / H = 768 / 12`). Footer pencil note on the ledger: `1 MiB = 1,048,576 bytes` (hand 12.5px). The total and every part are live outputs from one pure counter.
  - **Default Tiny values:** `embeddings` `20,992`; `encoder layers` `99,968`; `pooler` `4,160`; `MLM head` `4,548`; `NSP head` `130`; `total` `129,798`; `fp32` `0.5 MiB`; `head_dim` `16` with sub-line `C / H = 64 / 4`; no stamp; no large note.
  - **Exact BERT-base values:** `23,837,184`; `85,054,464`; `590,592`; `622,650`; `1,538`; `total` `110,106,428`; `fp32` `420.0 MiB`; `head_dim` `64` with `C / H = 768 / 12`. When all six values exactly match BERT-base, a hand-drawn double-rule stamp rotated −5° in marker-red ink reading `exact BERT-base` lands over the lower-right of the ledger; it is absent for every other config.
  - **BERT-large values:** `31,782,912`; `302,309,376`; `1,049,600`; `1,082,170`; `2,050`; `total` `336,226,108`; `fp32` `1,282.6 MiB`; `head_dim` `64` with `C / H = 1,024 / 16`; pencil note `paper rounds to 340M` beside the total (hand 14px) and the arrow note `paper rounds 336,226,108 to 340M` pencilled along the ledger foot. No `exact BERT-base` stamp.
  - **Not-whole heads:** when `C % H !== 0`, `head_dim` shows the decimal quotient to 2dp with a text tag: e.g. `hidden size` 64 with `heads` 12 gives `5.33`, sub-line `C / H = 64 / 12`, and tag `· not whole` (text + dashed underline, not colour alone). No stamp in this state. `fmt` is never applied to the decimal or to MiB; a local `formatMib(total)` computes `(total * 4 / 1024**2).toFixed(1)` and inserts a comma only in the integer part for display (`1,282.6`), without calling `fmt` on a decimal.
  - **Wall note:** at the cabinet foot, hand pencil note `heads split C; they don't add parameters` (7 words).
  - **480px:** ledger moves below the type-case wall; dials arrange in 2 columns × 3 rows (~213px wide each); presets stay above (wrap if needed); ledger full width with ruled part rows; check slips below.
  - **350px:** single column; dials 1 column full width; ledger full width; preset row wraps; formula sub-lines inside the ledger hidden to keep rows compact (the formulas remain in the snippet); end ticks 11px; check slips stack full width.
  - **280px:** each dial stacks with label + live value on one row above the full-width slider; ledger compact (label left, number right, wraps if needed; formulas hidden); `total` set at ~1.5rem (24px) so `336,226,108` still fits on one line inside the ledger; stamp/note wraps beneath the total (stamp rotated −3°, allowed to wrap to two lines); check slips stack full width; no horizontal scroll.
  - **Animates (only under `prefers-reduced-motion: no-preference`):** preset click fades ledger integers with a short 160ms count-up and lands the stamp with a 120ms scale 1.08 → 1; slider dragging/keys update values immediately; no ambient motion, no looping.
  - **Static reduced-motion pose:** default `Tiny` preset active; all six sliders at Tiny values; ledger showing `20,992`, `99,968`, `4,160`, `4,548`, `130`, `total 129,798`, `fp32 0.5 MiB`, `head_dim 16` / `C / H = 64 / 4`; formula sub-lines, end ticks, wall note `heads split C; they don't add parameters` and footer note `1 MiB = 1,048,576 bytes` visible; no stamp; no large note; check unanswered. Under reduced motion all slider/preset changes snap instantly with no count-up or stamp scale.

- **Interaction:**
  - **State:** `config: { V: number; C: number; L: number; H: number; I: number; P: number }`; default Tiny from `TINY` fields `{ V: TINY.vocab, C: TINY.embd, L: TINY.layers, H: TINY.heads, I: TINY.intermediate, P: TINY.maxPos }` → `{ 260, 64, 2, 4, 256, 64 }`; check state separate.
  - **Presets (buttons; set all six fields):**

    | Preset | V (vocab) | C (hidden size) | L (layers) | H (heads) | I (FFN size) | P (max positions) | Source |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | Tiny | 260 | 64 | 2 | 4 | 256 | 64 | `TINY` |
    | BERT-base | 30522 | 768 | 12 | 12 | 3072 | 512 | `BERT_BASE` |
    | BERT-large | 30522 | 1024 | 24 | 16 | 4096 | 512 | `BERT_LARGE` |

  - **Pure helper `countParts(cfg)`** in `parts.tsx` (mirror `scale.py`, all integer arithmetic):
    - `emb = V*C + P*C + 2*C + 2*C`
    - `layer = 4*(C*C + C) + 4*C + (C*I + I) + (I*C + C)`
    - `enc = L * layer`
    - `pooler = C*C + C`
    - `mlm = C*C + C + 2*C + V`
    - `nsp = 2*C + 2`
    - `total = emb + enc + pooler + mlm + nsp`
    - `mib = total * 4 / 1024**2`; `mibLabel = formatMib(total)` → `.toFixed(1)` with thousands comma on the integer part, then `" MiB"` appended (`0.5 MiB`, `420.0 MiB`, `1,282.6 MiB`).
    - `whole = C % H === 0`; `headDim = whole ? fmt(C / H) : (C / H).toFixed(2)`; sub-line `C / H = ${fmt(C)} / ${H}`; when `!whole`, append tag `· not whole` (and for `64 / 12` the value reads `5.33`).
    - `exactBase = V === BERT_BASE.vocab && C === BERT_BASE.embd && L === BERT_BASE.layers && H === BERT_BASE.heads && I === BERT_BASE.intermediate && P === BERT_BASE.maxPos`; `exactLarge` the same against `BERT_LARGE`; `activePreset` derived by comparing to `TINY`, `BERT_BASE`, `BERT_LARGE` presets.
  - **Controls:**
    - Six shared `Slider` components (`id`, `label`, `min`, `max`, `step`, `value`, `onChange`, `minLabel`, `maxLabel`, `valueText`) with the exact labels `layers`, `hidden size`, `heads`, `FFN size`, `vocab`, `max positions` and the ranges/steps listed under Main visual. Each change updates one config key and recomputes everything. Native arrow keys step, Home/End jump to ends (provided by native range input); track height 44px.
    - Three preset `<button type="button">` with `aria-pressed`; Enter/Space sets config. Never disable presets. Manual slider edit that returns to a preset value re-presses that preset via equality.
    - No drag-only control; no hover-only information. Ledger, stamp and wall note are plain outputs; no live region for them (the single live region is reserved for the check).
  - **Transitions:** all recomputation is synchronous on state change; optional count-up/stamp scale only under no-preference via `usePrefersReducedMotion()` check or CSS animation. Do not animate under `reduce`.
  - **Keyboard / focus:** Tab order = three presets (`Tiny`, `BERT-base`, `BERT-large`) → six sliders in case order (`layers`, `hidden size`, `heads`, `FFN size`, `vocab`, `max positions`) → two check slips. Focus ring is the shared dashed pen-blue outline; focus stays on the slider/preset after change.
  - **Accessibility:** each slider's `aria-valuetext` reads label + formatted value (`layers 2`, `hidden size 64`, `vocab 30,522`, …); preset buttons `aria-pressed`; ledger values are real HTML text; stamp as inline element/SVG text (not a modal, not a live region); one `role="status" aria-live="polite" aria-atomic="true"` node for the check only. No `Math.random()`.

- **Copy:**
  - Heading (shell): `Turn the knobs up to BERT-base.`
  - Intro (shell): Twelve layers, 768 wide, 12 heads, 30,522 pieces. Watch 110M numbers appear as you turn each dial.
  - **Body paragraph (only prose; 54 words):** Six dials turn Tiny BERT into a real one. Turn the layers, width, heads, feed-forward size, vocabulary and context length. The ledger recalculates on every click: embeddings, layers, pooler, MLM head, NSP head. Match the BERT-base preset and the stamp lands at 110,106,428 numbers — 420.0 MiB in float32. Keep going to BERT-large: 336,226,108.
  - **Labels and strings (excluded from prose word count):** dials `layers`, `hidden size`, `heads`, `FFN size`, `vocab`, `max positions`; presets `Tiny`, `BERT-base`, `BERT-large`; ledger heading `type ledger`; five parts `embeddings`, `encoder layers`, `pooler`, `MLM head`, `NSP head`; total `total`; memory `fp32`; split `head_dim`; stamp `exact BERT-base`; large note `paper rounds to 340M`; arrow note `paper rounds 336,226,108 to 340M`; note `heads split C; they don't add parameters`; note `1 MiB = 1,048,576 bytes`; not-whole tag `· not whole`; formula lines `emb = V·C + P·C + 2C + 2C`, `layer = 4(C² + C) + 4C + (C·I + I) + (I·C + C)`, `encoder layers = L · layer`, `pooler = C² + C`, `mlm = C² + C + 2C + V`, `nsp = 2C + 2`, `total = emb + L·layer + pooler + mlm + nsp`; ledger sub-line format `C / H = 64 / 4` (and `C / H = 64 / 12` with `5.33` in the not-whole state); values shown above.
  - Prose count: 54 words (body paragraph; excluding labels, code, formulas and feedback strings). No extra caption or bridge line.

- **Check yourself:** Format: **two specimen slips** laid side by side under the wall and ledger on the open paper — long cream type-case labels with a punched brass eyelet, no frame and no quiz panel. Placement: below the stage and above the code snippet. Prompt in body font 16px (a full sentence, so never Patrick Hand): `At BERT-base, which adds more numbers: embeddings or the 12 encoder layers?` The two slips sit in a `role="group" aria-label="Which adds more numbers at BERT-base"`. Each slip is a real `<button type="button">` (min-height 56px, full slip is the hit area, body 15px), `aria-pressed` on the most recent pick; Enter/Space selects. The check is fixed to BERT-base and independent of the live slider/preset state.
  - **Options (exact labels):**
    - Slip 1: `Embeddings · 23,837,184`
    - Slip 2: `12 encoder layers · 85,054,464`
  - **Correct answer:** `12 encoder layers · 85,054,464`.
  - **Nudge on `Embeddings · 23,837,184` (body font 15px with a small drawn pencil arrow; never a red X, never a failure word such as 'wrong'):** `Embeddings hold 23,837,184 numbers — a lot, but 12 layers each hold 7,087,872: 12 × 7,087,872 = 85,054,464.`
  - **On `12 encoder layers · 85,054,464` (correct):** mint drawn inline-SVG tick stamp on the slip + body-font explanation: `Yes — 12 × 7,087,872 = 85,054,464, more than three times the 23,837,184 embeddings.`
  - **Reveal (body font below the slips, shown with the correct state):** `Encoder layers dominate: 85,054,464 vs 23,837,184 embeddings at BERT-base. Heads split the width; they don't change the count.`
  - **Retries / live region:** both slips stay enabled; picking the other replaces the nudge or correct state; no failure stored. Visible feedback is announced once through the chapter's single `aria-live="polite"` status node. Keyboard: slips are ordinary buttons in tab order; focus stays on the pressed slip. Targets ≥ 44px.

- **Python snippet:** `scale.py` — tested with `python3` + NumPy 2.5.4 (17 lines; no NumPy needed — integer counts plus `round` for MiB).

  ```python
  def count_bert(V, C, L, I, P=512):
      emb = V * C + P * C + 2 * C + 2 * C          # tokens + positions + segments + LN
      layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
      backbone = emb + L * layer
      pooler = C * C + C
      mlm = C * C + C + 2 * C + V                 # dense + bias + LN + tied-decoder bias
      nsp = C * 2 + 2
      return layer, backbone, pooler, mlm, nsp, backbone + pooler + mlm + nsp

  layer, backbone, pooler, mlm, nsp, total = count_bert(30522, 768, 12, 3072)
  print("per layer", layer)
  print("backbone", backbone)
  print("with pooler", backbone + pooler)
  print("MLM head extra", mlm)
  print("with NSP", total)
  print("fp32 MiB", round(total * 4 / 1024**2, 1))
  print("tiny", count_bert(260, 64, 2, 256, 64)[-1], "| large", count_bert(30522, 1024, 24, 4096)[-1])
  ```

  Exact output:

  ```
  per layer 7087872
  backbone 108891648
  with pooler 109482240
  MLM head extra 622650
  with NSP 110106428
  fp32 MiB 420.0
  tiny 129798 | large 336226108
  ```

  Point at: `layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)` — four attention matrices with their biases (4 × (C² + C)), two LayerNorm pairs (4C), the widening FFN with bias (C·I + I) and the narrowing FFN with bias (I·C + C); no `H` appears because heads split `C` instead of adding parameters. And `round(total * 4 / 1024**2, 1)` — float32 weights in MiB (`420.0` at base; `1024**2 = 1,048,576` bytes, never 1,000,000). The `P=512` argument is the max-position count, not the position-embedding table `P` from 2.0.

- **Numbers:** every value below is from `BRIEF.md` canon / `src/bert/data.ts` (`TINY`, `BERT_BASE`, `BERT_LARGE`) or the verified snippet run.
  - **Preset purpose:**
    - Default Tiny (129,798 params, fp32 519,192 B = 0.5 MiB, head_dim 16).
    - BERT-base / `bert-base-uncased` (110,106,428 params, fp32 440,425,712 B = 420.0 MiB, head_dim 64).
    - BERT-large / `bert-large-uncased` (336,226,108 params, fp32 1,344,904,432 B = 1,282.6 MiB, head_dim 64; the paper rounds this to 340M and it is the same architecture, never a different count).
  - **Five-part breakdown and totals** (`fmt` for integers; MiB = `total * 4 / 1048576` shown to 1dp):

    | Preset | embeddings | encoder layers | pooler | MLM head (extra) | NSP head | total | fp32 | head_dim |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | Tiny | 20,992 | 2 × 49,984 = 99,968 | 4,160 | 4,548 | 130 | 129,798 | 0.5 MiB | 16 |
    | BERT-base | 23,837,184 | 12 × 7,087,872 = 85,054,464 | 590,592 | 622,650 | 1,538 | 110,106,428 | 420.0 MiB | 64 |
    | BERT-large | 31,782,912 | 24 × 12,596,224 = 302,309,376 | 1,049,600 | 1,082,170 | 2,050 | 336,226,108 | 1,282.6 MiB | 64 |

  - **Sums (verified with Python):** Tiny `20,992 + 99,968 + 4,160 + 4,548 + 130 = 129,798`; base `23,837,184 + 85,054,464 + 590,592 + 622,650 + 1,538 = 110,106,428`; large `31,782,912 + 302,309,376 + 1,049,600 + 1,082,170 + 2,050 = 336,226,108`.
  - **Float32 bytes / MiB:** 129,798 × 4 = 519,192 B → 0.4951 MiB → `0.5`; 110,106,428 × 4 = 440,425,712 B → 420.0227 MiB → `420.0`; 336,226,108 × 4 = 1,344,904,432 B → 1,282.6008 MiB → `1,282.6` (display comma is presentation only; helper `formatMib` does `.toFixed(1)` then groups the integer part; `fmt` is never called on MiB or decimal head_dim).
  - **Formulas:** `emb = V·C + P·C + 2C + 2C`; `layer = 4(C² + C) + 4C + (C·I + I) + (I·C + C)`; `encoder layers = L · layer`; `pooler = C² + C`; `mlm = C² + C + 2C + V`; `nsp = 2C + 2`; `total = emb + L·layer + pooler + mlm + nsp` (equivalently `emb + enc + pooler + mlm + nsp`, where `enc = L · layer`). Heads `H` do not enter the count; `head_dim = C / H` (64 / 4 = 16; 768 / 12 = 64; 1024 / 16 = 64). Not-whole example: 64 / 12 = 5.33 with tag `· not whole`. Slider grids contain every preset value.
  - **Base vs embeddings check:** encoder layers 85,054,464 vs embeddings 23,837,184 (ratio 3.568…, "more than three times"); per-layer 7,087,872 × 12 = 85,054,464.
  - **Snippet run:** `per layer 7087872`; `backbone 108891648`; `with pooler 109482240`; `MLM head extra 622650`; `with NSP 110106428`; `fp32 MiB 420.0`; `tiny 129798 | large 336226108`.

- **Hand-drawn details:**
  1. **Six brass dials** with radials/tick marks set over the type-case lips; each case shows pencil end ticks (`2`–`24`, `64`–`1,024`, `4`–`16`, `256`–`4,096`, `260`–`30,522`, `64`–`512`) so ranges are visible on the drawing. No radio-bench pointers or knobs.
  2. **Ruled hanging ledger** with a drawn brass nail/two cords, horizontal ruling, a double rule above the total, and the `encoder layers` row showing `L · layer` so the multiplication is legible.
  3. **Hand-drawn double-rule stamp** `exact BERT-base` rotated −5° in marker-red ink, present only when the six dials match BERT-base exactly; plus a pencil arrow note `paper rounds 336,226,108 to 340M` and hand note `paper rounds to 340M` when the config is BERT-large.
  4. **Pencil note** `heads split C; they don't add parameters` at the cabinet foot, and `1 MiB = 1,048,576 bytes` at the ledger foot; the `· not whole` tag carries a dashed underline in addition to text.

- **Avoid:**
  - Do not reuse GPT-2 6.2's radio bench, rotary pointer dials, knife-switch vocabulary lever, taped target card, curling receipt tape or `MATCH` stamp; do not reuse Llama 6.2's architect's drafting table, calipers or slide rule; do not resemble 1.3's cutaway display model, 1.1's composing stick or 4.2's reception desks/directory wall.
  - Do not call MiB "MB", and never compute with 1,000,000; use `1024**2 = 1,048,576`. Do not apply `fmt` to MiB strings or decimal `head_dim` values (it would turn `0.5` into `1`).
  - Do not say heads add parameters: `wq, wk, wv, wo` stay `C × C`; heads split `C` into `H` slices of `D = C / H`. Do not hide the `· not whole` case when `C % H !== 0`; show the decimal quotient and text tag.
  - Never present 340M as a different weight count or as a different architecture; it is the paper's rounding of 336,226,108. Never claim BERT has no biases or is pre-LN; every count in the ledger includes biases.
  - Do not hardcode preset totals separately from `countParts(cfg)`; every readout, stamp condition and check explanation must trace to the one helper. Do not claim better accuracy or invent speed/benchmark claims.
  - Do not let count-up run under `prefers-reduced-motion: reduce`; avoid a modal or bordered panel around the ledger/stamp; no draft markers or placeholder numbers.

- **Implementation hints:**
  - Files: `src/bert/chapters/lesson6/Ch6_2Scale.tsx`, shared helpers/constants in `parts.tsx`, styles in `lesson.css` under `.b6-ch2` with `container-type: inline-size`.
  - Imports: `useState` (and `useMemo` if desired) from `"react"`; `Slider` from `"../../../components/Slider"`; `CodeBlock` from `"../../../gpt2/kit/CodeBlock"`; `Py`, `MarginNote` from `"../../../gpt2/kit/ui"` only if used; `TINY`, `BERT_BASE`, `BERT_LARGE`, `fmt` from `"../../data"`; `roughLine`, `roughRect`, `roughArrow` from `"../../../lib/rough"` if drawing the cabinet/ledger; `usePrefersReducedMotion` from `"../../../home/useReducedMotion"` only if count-up is JS-driven (prefer CSS-gated transitions); `import "./lesson.css"`. Import only what is used.
  - Local helpers in `parts.tsx`: `SCALES_62` (key, label, min, max, step, endLabels, valueText(value)); `PRESETS_62` (from `TINY`, `BERT_BASE`, `BERT_LARGE` fields); `countParts(cfg)` returning `{ emb, layer, enc, pooler, mlm, nsp, total, mib, mibLabel, headDim, whole, exactBase, exactLarge, activePreset }`; `formatMib(total)`; `sameCfg(a, b)`; `SCALE_PY`, `SCALE_OUT`. Unit-check: `countParts(tinyCfg).total === 129798`, `countParts(baseCfg).total === 110106428` and `mibLabel === "420.0 MiB"`, `countParts(largeCfg).total === 336226108` and `mibLabel === "1,282.6 MiB"`, `countParts({ ...tinyCfg, H: 12 }).headDim === "5.33"` and `whole === false`, each preset breakdown matches the Numbers table.
  - Rendering: stage CSS grid `minmax(0, 1fr) 228px`, gap 24px at 608px (single column under the `@container (max-width: 480px)` query); raise each shared `Slider` range input to a ≥ 44px touch height with scoped CSS (`.b6-ch2 input[type="range"] { height: 2.5rem; }`); `.b6-ch2-round` wrapper around each shared `Slider` for brass thumb/track styling (custom properties all `.b6-`-prefixed); ledger as `<dl>` ruled with borders on rows (not a card); stamp as inline HTML/SVG text positioned over the ledger, toggled by `exactBase` (not `aria-live`); large note toggled by `exactLarge`.
  - Container queries: `@container (max-width: 480px)` (ledger below, dials 2 columns), `@container (max-width: 350px)` (1 column, hide formula sub-lines), `@container (max-width: 280px)` (compact ledger, stacked value-above-slider rows, wrapped stamp). Verify `336,226,108` fits on one line at 24px within 252px content width at 280.
  - Accessibility: native range inputs with `aria-valuetext` (e.g. `hidden size 768`); preset buttons `aria-pressed`; check slips `aria-pressed`; single visually hidden `role="status" aria-live="polite" aria-atomic="true"` for check feedback only; no `Math.random()`; every colour cue (active preset, stamp, not-whole tag) paired with text/highlight/underline/ring.

---

## 6.3 — One page · "BERT, on one page."

- **Intro (one line, shown under the title):** Fold it out. The whole two-way reader, from WordPiece to a filled blank, on one sheet.

- **Why this, now:** The reader has been built, trained, fine-tuned and scaled. The final beat gives the learner a single durable object to keep: a fold-out poster whose drawing carries every major idea and number, whose twelve brass key-tags swap one-line reminders, and whose pre-ticked checklist records what was built. There is no quiz: the poster is a reference and a reward.

- **Main visual:** **Fold-out poster: the two-way reading room** — the series-signature fold-out and the **only container panel in the course**, one tall outer sheet with fold creases and no inner bordered boxes. The art is an original mirrored architectural elevation of double doors swung open into a two-way reading room: two symmetric door leaves, a central round arch with keystone and rosette fanlight, radial floor reading tables, shelves on the side walls, a catalogue cabinet in the centre aisle, and pen-blue lines of sight crossing both ways through the open doors. At 608px the sheet is ~608px wide × ~1,320px tall, ground `paper-2` (`#F4EEE0`) with faint grain, soft shadow, slightly irregular drawn edges; three faint dashed pencil fold creases (one vertical down the mirror axis x = 304 and two horizontal at ~33% and ~66% of the sheet height, with tiny hand `fold` ticks at the edges); no inner box or frame anywhere on the sheet.
  - **Margin strip (top of sheet, y ≈ 12–36):** a ruled strip with a double pencil rule beneath and hand-lettered `Building LLM · Course 03 · Re-building BERT` (hand 13px, left-aligned).
  - **Header (y ≈ 44–124):** hand-lettered poster heading `BERT · one page` (Caveat 40px) top-left; subtitle `the two-way reader` (hand 19px) beneath; tag hint `Tap a tag · A–L` (body 13px, pencil) under that; under the header a body 12.5px paper meta line wrapping as needed: `Devlin et al. 2019 · 3.3B words · 1,000,000 steps · 256 sequences × up to 512 tokens`.
  - **Elevation art (y ≈ 132–752, SVG viewBox `0 0 608 620`, `role="img"` with an aria-label describing the mirrored two-way reading room; decorative paths `aria-hidden`):**
    - Façade and arch: outer moulding spans x ≈ 112–496, arch shoulder y ≈ 120, central round arch opening x ≈ 154–454 rising to y ≈ 60; keystone block at (304, 62–96); rosette fanlight circle centre (304, 188) r ≈ 34 with radial spokes. No lamps or lenses.
    - Mirrored halves: left side wall x ≈ 112–176 with four shelf boards (y 250–520) filled with sketched book spines, left door leaf hinged at x ≈ 176 and swung inward as a panelled trapezoid toward x ≈ 272 (panels, brass handle ring near (260, 420)), and a half-round radial reading table with an open book near (220, 512); the right half is the same geometry rendered with `<g transform="translate(608 0) scale(-1 1)">` so left and right literally mirror. Threshold/floor lines at y ≈ 560 and 574.
    - Centre aisle (drawn once, unmirrored): pen-blue sight-line arcs cross in both directions through the doorway — one from the left shelves (140, 330) through centre (304, 370) to the right reading table (388, 512) with an arrowhead at the right end, and its mirror from the right shelves (468, 330) through centre to the left reading table (220, 512) with an arrowhead at the left end (two-way reading). A small wooden catalogue cabinet sits on the centre axis x ≈ 278–330, y ≈ 470–552 with six tiny brass pulls (drawn object, not the GPT-2 card-catalog prop and with no loose cards).
    - **Twelve brass key-tags A–L** are overlay HTML buttons positioned over the art wrapper along the outer jambs: six on the left in a vertical column at x ≈ 14–74, six mirrored on the right at x ≈ 534–594, aligned to the same six rows (y ≈ 196, 272, 348, 424, 500, 576 in viewBox units). Each tag is a small brass tag (~58 × 30px visual) with clipped corners, a punched eyelet, a hand-drawn curved string rising to a peg on the outer arch moulding, and a hand label `A · Pack` etc.; hit area ≥ 60 × 44px. At > 350px these overlay tags are pointer shortcuts only (`tabIndex={-1}`, `aria-hidden="true"`), synced visually to the active letter; the legend below is the single keyboard and screen-reader set. Labels in order: left jamb (top→bottom) `A · Pack`, `B · Pieces`, `C · Stamps`, `D · Masks`, `E · Full grid`, `F · Heads`; right jamb (top→bottom) `G · Block`, `H · Pooler`, `I · Tied decoder`, `J · Recipe`, `K · Task head`, `L · Scale`. Active tag: ink ring around the tag, bolder label, its string thickened to 2px ink; inactive tags keep pencil strings. Default active **A**. Tags are not colour-only: ring + weight + underline carry active state visually, and legend buttons also set `aria-pressed`.
  - **Legend (below the drawing, inside the sheet, no box):** the single keyboard/screen-reader control set, always rendered: a 6 × 2 grid of twelve real `<button type="button">` controls at 608px and 480px with the same labels (`A · Pack` … `L · Scale`), each ≥ 44px tall, row-major A–F then G–L; at 350px it becomes 4 × 3; at 280px 3 × 4. Each legend button carries `aria-label={`${letter} · ${short} — show reminder`}` and `aria-pressed={active === letter}` and updates together with the overlay tags. Active legend button gets a yellow highlighter swipe + ink underline + bold label.
  - **Reminder slot (below the legend, full width, ruled top and bottom in pencil — rules only, not a bordered box):** shows a small hand prefix `A · Pack` followed by the active reminder sentence in body font 15.5px/1.5; default active A → `A · Pack` + A's exact reminder line from Copy (only the active reminder is rendered in the slot, never all twelve at once). Minimum height 66px at ≥ 480px so swaps do not jump; grows naturally at narrow widths. This slot is the chapter's single `aria-live="polite"` region.
  - **Checklist `You built it`:** heading hand-lettered 22px; an 8-item read-only `<ul>` in two columns × 4 at 608px and 480px (items 1–4 left, 5–8 right), single column at ≤ 350px. Each item has a drawn inline-SVG mint square with an ink tick (not a checkbox, not focusable) plus visually hidden text `done` for screen readers, then the item text in body 14px. Exact items, in order: `WordPiece + specials`; `One packed sequence (segments 0/1)`; `Three stamps + LayerNorm`; `15% masking + pad masks`; `Full bidirectional attention`; `Multi-head attention + Wo`; `Post-LN block with GELU FFN`; `Pooler + tied MLM decoder + task head`.
  - **Sizes strip (below the checklist):** three ruled lines/pills without boxes, body 14px, values computed from `TINY`, `BERT_BASE`, `BERT_LARGE` via `fmt` and `.toFixed(1)` MiB:
    - `Tiny 129,798 · 0.5 MiB`
    - `BERT-base 110,106,428 · 420.0 MiB`
    - `BERT-large 336,226,108 · 1,282.6 MiB (paper rounds to 340M)`
    At 608px Tiny and BERT-base share the first line (flex-wrap) and BERT-large wraps to the second; at 480px wrapped as needed; at 350px and 280px stacked single lines. Hand-drawn pencil circles sit around `129,798` and `110,106,428`.
  - **Next builds (bottom of sheet, body 13px pencil):** `Next build: Course 04 — Re-building Mixtral. Earlier: GPT-2 (01), Llama 3 (02).`
  - **480px:** sheet fills 480px; elevation SVG scales to full width (~490px tall), overlay tags remain as HTML buttons above 350px positioned by percentage over the art wrapper and keep a ≥ 60 × 44px hit area (never scaled below 44px); header 34px, subtitle 16px; legend 6 × 2 below drawing; reminder slot full width; checklist two columns; sizes strip wraps; paper meta wraps; creases remain faint.
  - **350px:** drawing becomes a compact static elevation (SVG scales to 350px wide, ~330px tall, no tiny embedded text); overlay tags are hidden with `display: none` via container query so only the legend buttons operate the reminder; legend becomes 4 × 3 grid of 44px hotspots; reminder slot below wraps naturally; checklist single column; sizes strip stacked lines; header 28px; margin strip wraps if needed; no horizontal overflow.
  - **280px:** legend 3 × 4 grid (each ≥ 44px); reminder slot wraps to 3–4 lines; sizes strip stacked lines; checklist compact (13px body, hanging ticks); paper meta wraps to 3 lines; sheet padding 14px; title 26px; subtitle wraps; no horizontal scrolling anywhere on the sheet (only the code slip below may scroll).
  - **Animates (only under `prefers-reduced-motion: no-preference`):** the sheet settles in on mount with a 260ms opacity/translateY fade (CSS only, no loop, no parallax, no swaying tags); changing the active tag fades the reminder text over 120ms and thickens the active string over 140ms. No IntersectionObserver timers needed.
  - **Static reduced-motion pose:** complete sheet at final weight, all creases, drawing lines, labels, tags and ticks visible; active tag **A** (ink ring, bold label, inked string, legend button highlighted), reminder slot showing `A · Pack` and A's reminder; checklist fully pre-ticked; sizes strip, paper meta, margin strip and next builds visible; no unfold, fade or string transition. Clicking/tapping an overlay tag or clicking/tapping/Enter/Space on a legend button still swaps the reminder instantly.

- **Interaction:**
  - **State:** `active: Letter` (`"A"`–`"L"`, default `"A"`). No quiz state, no check choice, no `solved` flag, no failure state.
  - **Controls:** Twelve brass overlay key-tags (rendered as HTML `<button type="button">` at container widths > 350px; hidden with `display: none` at ≤ 350px) are pointer shortcuts only: each has `tabIndex={-1}` and `aria-hidden="true"`, so it is never a tab stop or a duplicate screen-reader control. The 6 × 2 legend (always rendered) is the single keyboard/screen-reader set: each legend button is a real `<button type="button">` with `aria-label={`${letter} · ${short} — show reminder`}` (e.g. `A · Pack — show reminder`) and `aria-pressed={active === letter}`. Clicking/tapping either an overlay tag or a legend button, or pressing Enter/Space on a legend button, sets `active` to that letter; the reminder slot updates to that letter's exact line; both sets update their ink ring / underline / bold active styling together. All 12 overlay tags have ≥ 60 × 44px hit areas where rendered; all 12 legend buttons have ≥ 44 × 44px hit areas at every width.
  - **Keyboard:** tab order = legend buttons A–L (row-major A–F then G–L) → later shell controls. At > 350px overlay tags remain non-focusable pointer shortcuts (`tabIndex={-1}`, `aria-hidden="true"`); at ≤ 350px they are `display: none`, and only the 12 legend buttons operate the reminder. Shared dashed pen-blue `:focus-visible` ring; focus stays on the pressed legend button after activation. Home/End/arrow roving is optional, not required; ordinary Tab/Enter/Space is the path.
  - **Reminder live region:** the reminder slot itself is the chapter's single `role="status" aria-live="polite" aria-atomic="true"` region; changing `active` replaces its text and announces the new reminder once. No other live region exists in the chapter.
  - **No check:** deliberately no quiz, no prompt, no options, no nudges, no reveal, no answer state, no mint/red correctness marks. The checklist is a read-only list of completed work: `<ul>` with drawn inline-SVG ticks, items as plain text, each tick accompanied by visually hidden text `done`; nothing in the checklist is a button, checkbox or link.
  - **No drag, no hover-only information:** every reminder is reachable by tap/click on either set and by keyboard Enter/Space on the legend buttons; the full drawing and all numbers are static visible text/SVG.

- **Copy:**
  - Heading (shell): `BERT, on one page.`
  - Intro (shell): Fold it out. The whole two-way reader, from WordPiece to a filled blank, on one sheet.
  - **Body paragraph (only prose; 54 words):** Fold it out. Twelve brass key-tags hold the whole two-way reader, from WordPiece to a filled blank. Tap a tag to read its one-line reminder. The checklist is a record of what you built, not a test. You have the whole reader now: 129,798 Tiny numbers, 110,106,428 in BERT-base, and a route to 336,226,108.
  - **Poster labels and fixed strings (excluded from prose word count):** poster heading `BERT · one page`; subtitle `the two-way reader`; tag hint `Tap a tag · A–L`; checklist heading `You built it`; margin strip `Building LLM · Course 03 · Re-building BERT`; fold ticks `fold`; tag labels `A · Pack`, `B · Pieces`, `C · Stamps`, `D · Masks`, `E · Full grid`, `F · Heads`, `G · Block`, `H · Pooler`, `I · Tied decoder`, `J · Recipe`, `K · Task head`, `L · Scale`; aria-label template `{letter} · {short} — show reminder` (e.g. `A · Pack — show reminder`); checklist items `WordPiece + specials`, `One packed sequence (segments 0/1)`, `Three stamps + LayerNorm`, `15% masking + pad masks`, `Full bidirectional attention`, `Multi-head attention + Wo`, `Post-LN block with GELU FFN`, `Pooler + tied MLM decoder + task head`; sizes strip lines `Tiny 129,798 · 0.5 MiB`, `BERT-base 110,106,428 · 420.0 MiB`, `BERT-large 336,226,108 · 1,282.6 MiB (paper rounds to 340M)`; paper meta `Devlin et al. 2019 · 3.3B words · 1,000,000 steps · 256 sequences × up to 512 tokens`; next builds `Next build: Course 04 — Re-building Mixtral. Earlier: GPT-2 (01), Llama 3 (02).`
  - **Reminder lines (exact, active slot content for tags A–L; not repeated elsewhere on the poster):**
    - A: `One packed sequence: [CLS] A [SEP] B [SEP], segments 0/1.`
    - B: `30,522 pieces; rare words split into ## tails (un · ##play · ##able).`
    - C: `Input = E(ids) + P(pos) + S(seg), then LayerNorm. Base: 23,837,184.`
    - D: `15% chosen: 80% [MASK], 10% random, 10% same; pads masked to 0.`
    - E: `Full attention: every token queries every token. No causal curtain.`
    - F: `12 heads × 64 dims; weights (T, 12, 64) → merge (T, 768) → Wo.`
    - G: `Attention → add → LN; FFN 768 → 3,072 → GELU → 768 → add → LN.`
    - H: `tanh([CLS] @ Wp + bp) → 590,592 params at base; feeds sentence tasks.`
    - I: `Dense → GELU → LN → dot with E.T (+ b_dec). Tied, extra 622,650.`
    - J: `Adam, lr 1e-4, 10,000-step warmup, linear decay, 1M steps, MLM + NSP.`
    - K: `Swap the head: [CLS] → pooler → 1,538 params for 2 classes.`
    - L: `Tiny: 129,798 params, 2 layers. Base: 110,106,428, 12 layers.`
  - Prose count: 54 words (body paragraph only; excluding poster labels, reminder lines, checklist items, sizes strip, paper meta and code). No extra caption or bridge line; the poster replaces a bridge.

- **Check yourself:** **None.** This chapter deliberately has no quiz, no prompt, no options, no nudges, no reveal, no answer state and no red marks. The `You built it` checklist is a read-only record of what the learner built (all eight boxes pre-ticked with drawn inline-SVG ticks and hidden `done` text), and the twelve brass key-tags (pointer shortcuts) plus their matching legend buttons are reading controls for the reminder slot, not an assessment. The chapter's single `aria-live="polite"` region carries only the active reminder.

- **Python snippet:** `one_page.py` — tested with `python3` + NumPy 2.5.4 (13 lines; only built-ins are used).

  ```python
  def bert_params(V, C, L, H, I, P=512):
      emb = V * C + P * C + 2 * C + 2 * C
      layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
      pooler = C * C + C
      mlm = C * C + C + 2 * C + V
      return emb + L * layer + pooler + mlm + C * 2 + 2

  ids  = [101, 1996, 4937, 2938, 2006, 1996, 103, 102]      # [CLS] the cat sat on the [MASK] [SEP]
  segs = [0] * len(ids)
  pos  = list(range(len(ids)))
  print("tokens:", len(ids), "| segments unique:", set(segs), "| max pos:", max(pos))
  print("Tiny BERT:", bert_params(260, 64, 2, 4, 256, 64), "params")
  print("BERT-base:", bert_params(30522, 768, 12, 12, 3072), "params")
  ```

  Exact output:

  ```
  tokens: 8 | segments unique: {0} | max pos: 7
  Tiny BERT: 129798 params
  BERT-base: 110106428 params
  ```

  Point at: `return emb + L * layer + pooler + mlm + C * 2 + 2` — the whole architecture in one line (five parts, with `C * 2 + 2` for the NSP head); notice `H` sits in the signature because heads split `C` but never enters the sum. And `segs = [0] * len(ids)` — a single sequence carries only segment 0 with positions 0–7 for its 8 tokens (`[CLS] the cat sat on the [MASK] [SEP]`, ids `[101, 1996, 4937, 2938, 2006, 1996, 103, 102]`). This is a recap, not a forward pass.

- **Numbers:** every value on the poster and in the snippet is from `BRIEF.md` / `src/bert/data.ts` (`TINY`, `BERT_BASE`, `BERT_LARGE`), the verified snippet run, or plain arithmetic on those values.
  - **Recap sequence:** ids `[101, 1996, 4937, 2938, 2006, 1996, 103, 102]` = `[CLS] the cat sat on the [MASK] [SEP]`; tokens 8; segments unique `{0}`; max position 7; single sequence (no segment 1, no padding). Tokens verified from the real 30,522-piece vocab.
  - **Sizes strip:** Tiny 129,798 params → fp32 519,192 B = 0.5 MiB (0.4951 rounded to 1dp `0.5`); BERT-base 110,106,428 → 440,425,712 B = 420.0 MiB (420.0227); BERT-large 336,226,108 → 1,344,904,432 B = 1,282.6 MiB (1,282.6008; paper rounds to 340M, same architecture). 1 MiB = 1,048,576 bytes. Values computed in TS from `TINY.params`, `BERT_BASE.params`, `BERT_LARGE.params` with `fmt` for integers and the shared `formatMib` helper from 6.2 using `.toFixed(1)` plus thousands comma on the integer part and appending ` MiB` (never `fmt` on decimals).
  - **Reminder numbers cross-checked against canon:** A `[CLS] A [SEP] B [SEP]`, segments 0/1; B 30,522 WordPiece pieces and `unplayable` → `un · ##play · ##able`; C base embeddings 23,837,184 (`E` 30,522 × 768 = 23,440,896 + `P` 512 × 768 = 393,216 + `S` 2 × 768 = 1,536 + LN 1,536); D 15% chosen, 80% `[MASK]` / 10% random / 10% same, pads masked to weight 0; E full bidirectional attention, no causal mask; F 12 heads × 64 dims = 768, weights `(T, 12, 64)` → merge `(T, 768)` → `Wo`; G FFN 768 → 3,072 (4 × 768) → GELU → 768 with post-LN add-then-normalise; H pooler `tanh([CLS] @ Wp + bp)` = 590,592 params (768² + 768); I MLM head dense → GELU → LN → `@ E.T` (+ b_dec), tied, extra 622,650 (590,592 + 1,536 + 30,522); J paper recipe: Adam, lr 1e-4, 10,000-step warmup, linear decay, 1,000,000 steps, MLM + NSP (do not say AdamW here; the lab's AdamW is a separate provenance detail); K 2-class task head 768 × 2 + 2 = 1,538; L Tiny 129,798 (2 layers) and base 110,106,428 (12 layers).
  - **Paper meta facts:** Devlin et al. 2019 (arXiv:1810.04805); 3.3B words (BookCorpus 800M + English Wikipedia 2,500M); 1,000,000 steps; 256 sequences of up to 512 tokens (never state 128,000 tokens/batch as arithmetic).
  - **Snippet run:** `tokens: 8 | segments unique: {0} | max pos: 7`; `Tiny BERT: 129798 params`; `BERT-base: 110106428 params`.

- **Hand-drawn details:**
  1. **Fold creases** across the poster: dashed pencil vertical crease on the mirror axis plus two horizontal creases, each with small hand `fold` ticks at the sheet edges — the fold-out is visibly a folded sheet, not a web card.
  2. **Twelve brass key-tags on strings** along both jambs, each with clipped corners, eyelet, hand letter + short word, and a curved string to the arch; the active tag gets an ink ring, bolder label and a thickened string (ring + weight, not colour alone).
  3. **Drawn mint ticks** on the eight-item checklist: inline-SVG rounded squares with ink ticks, each paired with visually hidden `done` text; the list stays a plain read-only list, never checkboxes.
  4. **Ruled margin strip** with hand-lettered `Building LLM · Course 03 · Re-building BERT` and pencilled circles around `129,798` and `110,106,428` on the sizes strip, echoing the two counts the learner built.

- **Avoid:**
  - Do not clone the GPT-2 fold-out poster: no horizontal board-game bands, no numbered pencil rings or ring markers, no vertical red `TRAIN IT` strip, no GPT-2 poster copy. Do not reuse Llama 3's harbor-lighthouse field guide, the planned Mixtral plan, or BERT 1.3's cutaway model/parts tray. The art is a new mirrored architectural double-door / two-way reading-room elevation.
  - No quiz, no check tiles, no nudges, no answer state, no red marks of any kind. Do not make the `You built it` checklist interactive, and do not use checkbox inputs or buttons for it.
  - No box inside the poster: the sheet is the only container panel; creases, rules, legend buttons, reminder slot and checklist sit directly on it without inner bordered cards. Only the code slip below the sheet may scroll horizontally.
  - Do not repeat the 12 reminder lines verbatim elsewhere in the copy block or on the poster; only the active reminder appears in the slot. Keep the margin strip `Building LLM · Course 03 · Re-building BERT` and next-builds line exact.
  - Do not call the paper's optimizer AdamW in reminder J (paper: Adam + L2 weight decay 0.01; the course builds AdamW — keep that distinction); do not present 340M as a different count; do not use `128,000 tokens/batch` arithmetic.
  - Do not make any tag or legend button depend on colour alone; ring, bold weight, underline and legend `aria-pressed` must pair with the highlight. No emoji or tick/cross glyphs (ticks are drawn SVG). No hotel imagery. No `Math.random()`.

- **Implementation hints:**
  - Files: `src/bert/chapters/lesson6/Ch6_3OnePage.tsx`, shared constants/helpers in `parts.tsx`, styles in `lesson.css` under `.b6-ch3` with `container-type: inline-size`.
  - Imports: `useState` from `"react"`; `CodeBlock` from `"../../../gpt2/kit/CodeBlock"`; `TINY`, `BERT_BASE`, `BERT_LARGE`, `fmt` from `"../../data"`; `roughLine`, `roughRect`, `roughEllipse` from `"../../../lib/rough"` only if used for creases/edges; `import "./lesson.css"`. No `Slider`/`Toggle`/checkbox imports; no `usePrefersReducedMotion` needed if all motion is CSS-gated inside `@media (prefers-reduced-motion: no-preference)`. Import only what is used.
  - Local data/helpers in `parts.tsx`: `LETTERS_63 = ["A","B","C","D","E","F","G","H","I","J","K","L"] as const`; `TAGS_63: { letter, short }[]`; `REMINDERS_63: Record<Letter, { short: string; line: string }>`; `CHECKLIST_63` (8 exact strings, with `Multi-head attention + Wo`); `SIZES_63` computed from `TINY`/`BERT_BASE`/`BERT_LARGE` params via `fmt` and the shared `formatMib` helper from 6.2 (returns full labels `0.5 MiB`, `420.0 MiB`, `1,282.6 MiB`; large line appends ` (paper rounds to 340M)`); `ONE_PAGE_PY`, `ONE_PAGE_OUT`.
  - Rendering: `.b6-ch3-sheet` is the single poster container: `background: var(--color-paper-2)`, subtle grain, shadow, padding 22px at 608px; fold creases as absolutely positioned dashed pseudo-elements / SVG lines with `pointer-events: none`; art as inline `<svg viewBox="0 0 608 620" role="img" aria-label="...">` inside a `position: relative` wrapper; mirror right-side architecture elements with `<g transform="translate(608 0) scale(-1 1)">`; overlay key-tags as real HTML `<button type="button" tabIndex={-1} aria-hidden="true">` elements inside `.b6-ch3-tags` absolutely positioned at percentages (left 2.3%/right 2.3%, six row tops), `min-width: 60px; min-height: 44px`; legend grid `.b6-ch3-legend` (always rendered in DOM; base `display: grid; grid-template-columns: repeat(6, minmax(0, 1fr))` for 6 × 2 at 608 and 480) with legend `<button type="button">` elements carrying `aria-pressed` and `aria-label`; `@container (max-width: 350px) { .b6-ch3-tags { display: none; } .b6-ch3-legend { grid-template-columns: repeat(4, minmax(0, 1fr)); } }`, `@container (max-width: 300px) { .b6-ch3-legend { grid-template-columns: repeat(3, minmax(0, 1fr)); } }`; 480 query adjusts header sizes, legend 6 × 2, checklist 2 columns, sizes wrap.
  - Accessibility: reminder slot has `role="status" aria-live="polite" aria-atomic="true"` and is the only live region; the legend buttons are the single keyboard/screen-reader set with `aria-pressed={active === letter}` and `aria-label={`${letter} · ${short} — show reminder`}`; overlay key-tags mirror only the visual active state and are `tabIndex={-1}` + `aria-hidden="true"` at > 350px (and `display: none` at ≤ 350px); render reminder prefix + line as real text; checklist `<ul>` with `aria-hidden="true"` on the drawn tick SVG and `<span className="b6-sr">done</span>` (define `.b6-sr` visually-hidden helper in `lesson.css`); all interactive controls ≥ 44px; no focusable checklist items; no `Math.random()`; no horizontal page overflow at 280px (test long lines `BERT-large 336,226,108 · 1,282.6 MiB (paper rounds to 340M)` and paper meta wrapping).
