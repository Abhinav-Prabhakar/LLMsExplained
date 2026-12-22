# Lesson 1 — The lantern merchant's guesser  (tab: "First stall")

**Promise:** Same next-token job, new market: 256 raw byte ids, grouped attention, SwiGLU, RoPE at a million, and biases on Q, K and V — all mapped onto a 125,504-parameter Tiny Qwen.

**The four beats:** Hook — 1.0 opens on the lane's single job, guessing the next token, with one brass bias weight on a stationary two-row cart; Mechanism — 1.1 cuts phrases into paper-lantern pieces with a greedy 16-piece phrasebook; Nuance — 1.2 stamps every array's shape along the cart, including 4 query heads sharing 2 KV heads; Build/use — 1.3 tallies Tiny Qwen's 125,504 numbers on a lantern stock rail and isolates its 256 Q/K/V biases.

## 1.0 — First bid · "The next token, one bid."

**Intro (one line, shown under the title):** Qwen 2.5 still does one job: guess the next token. Meet the night market where every stall serves that guess.

**Snippet:** S1.0 — Bias lands on every token (`1.0_bias.py`)

```python
import numpy as np

x = np.array([[1.0, 0.5], [2.0, -1.0]])          # two tokens, two numbers each
Wq = np.array([[0.5, -0.5], [0.25, 1.0]])       # a toy query projection
bq = np.array([0.1, -0.2])                      # one learned bias, 2 numbers
q = x @ Wq + bq                                 # bias adds to every token
print("x @ Wq:", np.round(x @ Wq, 3).tolist())
print("plus bias:", np.round(q, 3).tolist())
print("shift is same:", np.round(q - x @ Wq, 3).tolist())
```

**Snippet output (exact):**

```text
x @ Wq: [[0.625, 0.0], [0.75, -2.0]]
plus bias: [[0.725, -0.2], [0.85, -2.2]]
shift is same: [[0.1, -0.2], [0.1, -0.2]]
```

**Prose (≤ 110 words):** Intro: "Qwen 2.5 still does one job: guess the next token. Meet the night market where every stall serves that guess." · Hand line: "Hang the bias weight; every row shifts." · Body: "A model reads a prompt and bids on the next token. Qwen 2.5 runs a dense decoder stack at the night market; every stall serves that bid." / "This cart shows one trick: a learned bias vector added to a projection. Two token rows ride `x @ Wq`. Hang the brass `bq` weight and both rows shift by `[0.1, −0.2]`." · Taped note: "Toy projection: fixed numbers, not a trained run." · Bridge: "Before a row reaches any cart, text must be cut into tokens." (106 words)

**Primary interaction:** One stationary night-market handcart under a single lit paper lantern. A two-row rack on the cart bed holds paper slips for row 0 and row 1; one brass weight labelled `bq` hangs on the cart's top crossbar. The learner touches four kinds of native controls (all ≥44 × 44 px, spaced ≥8 px); one read-only plaque reports the result:

1. **Brass weight `bq`** — a real `<button aria-pressed>`, default pressed (`biasOn = true`, state tag `hung`; off shows tag `off hook` and the weight drawn resting on the cart's side hook inside a dashed pencil ring at its empty hang spot). Tapping toggles the bias on/off.
2. **Row 0 slip** (`row 0 · x = [1.0, 0.5]`, `aria-pressed={selected === 0}`, default selected) and **Row 1 slip** (`row 1 · x = [2.0, −1.0]`, default off). Each button shows its input vector and its live biased query `q = [0.725, −0.200]` / `q = [0.850, −2.200]` when `bq` is hung, or `q = [0.625, 0.000]` / `q = [0.750, −2.000]` when `bq` is off. Tapping a row pins the readout plaque to it; the selected row carries a red-pencil bracket at its left edge plus a highlighter-yellow stripe.
3. **Readout plaque (read-only)** on the cart's front lip (non-interactive, mono, 3 dp): `x @ Wq`, `bias`, and `q = x @ Wq + bq` for the selected row. Default row 0 with `bq` hung: `x @ Wq = [0.625, 0.000]`, `bias = [0.100, −0.200]`, `q = [0.725, −0.200]`. Row 1 with `bq` hung: `[0.750, −2.000]`, `[0.100, −0.200]`, `[0.850, −2.200]`. With `bq` off the plaque reads `x @ Wq = [0.625, 0.000] · bias = off · q = [0.625, 0.000]` (row 1: `[0.750, −2.000]`, `bias = off`, `q = [0.750, −2.000]`). A pencil line under it reads `shift [0.100, −0.200] · same on both rows` when hung and `no shift · weight on the hook` when off.
4. **Three crate lids** on the cart's footboard — real `<button aria-expanded>`s, each painted in mono with one candidate query vector, in order: `[0.625, 0.000]`, `[0.725, −0.200]`, `[0.850, −2.200]`. Tapping lifts a lid (toggles `aria-expanded`) to show the paper slip inside: a mint drawn tick and the reveal on the correct lid, a pencil nudge on the other two (see Check). All three stay enabled at every state.
5. **Reset cart** — secondary button, sets `biasOn = true`, `selected = 0`, lowers all lids; disabled only when already at that state; a solved tick and reveal persist.

**Labels on screen:** `bq`, `hung`, `off hook`, `row 0`, `row 1`, `x @ Wq`, `bias`, `q = x @ Wq + bq`, `shift [0.100, −0.200] · same on both rows`, `no shift · weight on the hook`, `Reset cart`, the three lid vectors above, tape label `toy projection`, pencil note `tap a row to read it`, pencil hand label `one bias, same shift`, the check prompt and feedback strings. `Wq = [[0.5, −0.5], [0.25, 1.0]]` is pinned as a small pencil slip on the cart frame so the check is self-contained.

**Default state / reset:** `biasOn = true`, `selected = 0`, no lid open, no tick or feedback; readout `x @ Wq = [0.625, 0.000] · bias = [0.100, −0.200] · q = [0.725, −0.200]`; pencil line `shift [0.100, −0.200] · same on both rows`. `Reset cart` restores this and nothing else; the check tick/reveal survives reset.

**Reduced-motion static pose:** identical to the default pose — weight on the crossbar, both row slips printed, readout complete, three closed lids, front paper lantern lit and still. Weight toggle, row selection, lid lift and reset all swap text and states instantly; no slide, swing, glow pulse or drop (motion exists only inside `@media (prefers-reduced-motion: no-preference)`). Every vector, shift and feedback string is readable in the static pose.

**Visual composition:** On open paper, one night-market handcart drawn side-on as the single container-like prop (no frame around it; no box-inside-box). Top-left, a single lit paper lantern hangs from a crooked bamboo bracket with a warm-yellow wash, a few ink rib lines and one drawn flame curl; it is the only light over the cart. The cart is bamboo: frame, two spoked wheels, two pull handles at the right, a plank bed. On the bed, the two-row slip rack: row 0 slip above row 1 slip, each a cream paper slip with mono `x = [...]` on the left and `q = [...]` on the right; the selected slip has a red-pencil bracket at its left edge and a yellow highlighter stripe. A brass weight drawn as a squat bell with a ring handle sits at the top crossbar, labelled `bq`; two pen-blue threads run from the ring to both row slips with small knot tee marks. The readout plaque is a loose paper sheet pinned to the cart's front lip; under it, the pencil shift line. `Wq = ...` is pinned on the cart's right frame. Under the wheels/footboard, three shallow wooden crates stand in one row, each with a hinged lid, a brass knob and the painted vector label. A tape label `toy projection` sits on the right handle. Four hand-drawn details only (see below), lots of blank paper around the cart.

- **608px:** cart spans ~540px; lantern hangs above its left quarter; readout plaque spans the cart lip; three crates in one row (~170 × 92 px each) with lids ≥64 px tall.
- **480px:** lantern and cart hold; row-slip mono may wrap to two lines; readout plaque spans full width directly under the cart; crates stay 3 across, each ≥88 × 56 px.
- **350px:** weight moves above the rack on a short hook line; both row slips stack full width; readout wraps one value per line; three crates stay 3 across (≥56 px tall), with the vector wrapping to two lines on a lid; check prompt prints full width.
- **280px:** lantern above the cart; the weight becomes a full-width ≥44 px-tall bar above the rows; both row slips are full-width ≥52 px-tall buttons stacked; readout lines stack one per line; the three crate lids become three full-width ≥48 px-tall rows (knob left, vector right); no horizontal scroll and no target under 44 px.
- **Pencil prompt placement:** the check prompt is a pencil-ruled line under the readout plaque, above the crates; body paragraph 1 sits under the crates.

**Check:** Lift-three-crate-lids on the cart's footboard; the lids are the three options (no quiz panel, no frame).
- **Prompt (exact, body font; vectors in mono):** With x `[[1.0, 0.5], [2.0, −1.0]]`, Wq `[[0.5, −0.5], [0.25, 1.0]]` and bq `[0.1, −0.2]`, lift the lid showing row 0's biased query.
- **Options (in order, native `<button aria-expanded>` lids, ≥44 px in both dimensions at every width):** `[0.625, 0.000]` · `[0.725, −0.200]` **(correct)** · `[0.850, −2.200]`.
- **Miss nudges (exact, body-font pencil notes on the slip inside each crate; no red X, no scolding word):**
  - Lid `[0.625, 0.000]`: "That is row 0 before the bias: `[1.0, 0.5] @ Wq = [0.625, 0.000]`. Add the hung weight `[0.100, −0.200]`."
  - Lid `[0.850, −2.200]`: "That is row 1 with `bq`: `[0.750, −2.000] + [0.100, −0.200]`. Row 0 gets the same shift."
- **Hit reveal (body font, inside the correct lid with a mint hand-drawn tick):** "Row 0: `[1.0, 0.5] @ Wq = [0.625, 0.000]`, plus `bq = [0.100, −0.200]`, gives `[0.725, −0.200]`."
- **Keyboard / tap:** DOM order is weight `bq` → row 0 → row 1 → lid 0 → lid 1 → lid 2 → `Reset cart`. Tab/Shift+Tab walks those native buttons; Enter/Space activates; focus stays on the pressed control; the shared 2.5 px dashed pen-blue `:focus-visible` ring is never removed. Lids toggle open/closed with `aria-expanded`; a miss never disables a lid; once solved, the mint tick and reveal persist even if the lid is closed or the cart is reset, and opening any lid afterwards re-announces the solved reveal. One `aria-live="polite"` region (`id="qw1-10-status"`, visually hidden, at chapter root) carries both scene updates and check feedback; there is never a second live region.
- **Live-region text:** opening a miss lid announces its nudge verbatim; opening the correct lid announces `Mint tick. Row 0: [1.0, 0.5] @ Wq = [0.625, 0.000], plus bq = [0.100, −0.200], gives [0.725, −0.200].` Weight/row toggles announce the readout change, e.g. `Weight off. Row 0: x @ Wq = [0.625, 0.000], bias off, q = [0.625, 0.000].` or `Row 1. x @ Wq = [0.750, −2.000], bias = [0.100, −0.200], q = [0.850, −2.200].` Reset announces `Cart reset: weight hung, row 0 selected, lids closed.`

**Numbers:** All from BRIEF § "Tested snippet pack" S1.0 and § "Verified check/demo anchors" 1.0, re-run with Python 3.13 + NumPy. Inputs: row 0 `x = [1.0, 0.5]`, row 1 `x = [2.0, −1.0]`; `Wq = [[0.5, −0.5], [0.25, 1.0]]`; `bq = [0.1, −0.2]`. `x @ Wq` gives row 0 `[0.625, 0.000]` and row 1 `[0.750, −2.000]` (snippet prints `[[0.625, 0.0], [0.75, -2.0]]`). Adding `bq` gives `[[0.725, −0.200], [0.850, −2.200]]` (snippet prints `[[0.725, -0.2], [0.85, -2.2]]`). Shift `q − x @ Wq` is `[0.100, −0.200]` on both rows (snippet prints `[[0.1, -0.2], [0.1, -0.2]]`). Check options: `[0.625, 0.000]`, `[0.725, −0.200]` (correct), `[0.850, −2.200]`. UI readouts show computed values to 3 dp with `−`; the verbatim snippet output keeps ASCII `-`. This is a fixed toy projection, not a Qwen run and not `CANONICAL` next-token odds.

**Hand-drawn details:** (1) Two pen-blue threads from the brass weight's ring to both row slips with tiny knot tee marks, plus the pencil hand label `one bias, same shift`. (2) A dashed pencil ring on the cart's side hook marking where the weight rests when off, with a short curved pencil arrow from the crossbar; the `off hook` tag hangs on that hook. (3) A red-pencil bracket and highlighter-yellow stripe on whichever row slip is selected, and a red-pencil brace under the readout's `q` line. (4) A masking-tape strip lettered `toy projection` on the right handle, and a single lantern on a bamboo bracket with a drawn flame curl.

**Avoid:** No railway switchyard, tracks, levers or train cars (GPT-2 1.0); no accordion/fortune strip (Llama 3 1.0); no two-beam reading lamp (BERT 1.0); no telephone exchange, stools or cords (Mixtral 1.0); no velvet mat and glass lens discs (Gemma 1.0); no cards, catalog drawers, library slips or quiz panel. Keep the cart stationary and distinct from 1.2's five-basket shape cart and 4.0's moving lane cart. Never imply `bq` shifts rows differently, is per-token, or belongs to one row only; never describe the toy projection as a real Qwen layer or use `CANONICAL` logits here. Never rely on colour alone for selected row or lid state (pair the stripe with the bracket and tags). Never mark a miss with a red X, red border or scolding word; keep retries open.

**Implementation hints:** Builder file `src/qwen/chapters/lesson1/Ch1_0NextToken.tsx`. Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `MarginNote` from `../../../gpt2/kit/ui`; `roughLine`, `roughRect`, `roughEllipse`, `roughArrow` from `../../../lib/rough`. No `data.ts` import and no `Slider`/`Toggle` needed: local constants `X`, `WQ`, `BQ`, `LIDS` (values above) and pure helpers `matmul2`, `biased(row, on)` returning the 3-dp strings. State: `biasOn` (true), `selected` (0 | 1, default 0), `open: Set<number>` (empty), `solved` (false), `status` (single live-region message). Check logic: tapping lid `i` toggles it in `open` and, on opening, announces the nudge (i = 0, 2) or sets `solved = true` and announces the reveal (i = 1). One `aria-live="polite"` region `qw1-10-status` at root; no second region. Root `container-type: inline-size`; container queries at 480 / 350 / 280; every class, keyframe and custom property prefixed `qw1-10-` or `qw1-`; no bare element selectors. Seeded rough seeds `qw1-10-cart`, `qw1-10-lantern`, `qw1-10-weight`, `qw1-10-row-0/1`, `qw1-10-crate-0/1/2`; overlay real `<button>`s for weight, both rows, three lids and reset (no SVG-only hit areas). Lid lift / weight drop transitions only inside `@media (prefers-reduced-motion: no-preference)`; static base pose already complete. Embed `CodeBlock` with `label="1.0_bias.py"` and the exact 3-line output above.

## 1.1 — Tokens · "152,064 pieces on the stall."

**Intro (one line, shown under the title):** Qwen 2.5's vocabulary holds 152,064 token pieces; the Tiny lab reads 256 raw bytes instead.

**Snippet:** S1.1 — Toy phrasebook tokenizer (`1.1_tokens.py`)

```python
piece = {"Ġthe": 0, "Ġlantern": 1, "Ġmer": 2, "chant": 3, "Ġstall": 4,
         "Ġ开": 5, "门": 6, "Ġ": 7, "t": 8, "h": 9, "e": 10, "l": 11,
         "a": 12, "n": 13, "r": 14, "s": 15}     # a toy 16-piece phrasebook

def encode(text):
    s = "".join("Ġ" if c == " " else c for c in text)  # byte-level marks spaces
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):          # greedy longest phrasebook hit
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    return out, [piece.get(p, 0) for p in out]

for text in ["the lantern merchant", "stall 开门"]:
    toks, ids = encode(text)
    print(toks, ids, "count", len(ids))
```

**Snippet output (exact):**

```text
['t', 'h', 'e', 'Ġlantern', 'Ġmer', 'chant'] [8, 9, 10, 1, 2, 3] count 6
['s', 't', 'a', 'l', 'l', 'Ġ开', '门'] [15, 8, 12, 11, 11, 5, 6] count 7
```

**Prose (≤ 110 words):** Intro: "Qwen 2.5's vocabulary holds 152,064 token pieces; the Tiny lab reads 256 raw bytes instead." · Hand line: "Cut the phrase; one lantern per piece." · Body: "Real Qwen 2.5 carries 152,064 token pieces. This toy phrasebook holds 16 pieces, ids 0–15, illustrative only." / "Greedy matching starts at the left and takes the longest piece the table holds at each step. Spaces become `Ġ`, and a character the table lacks becomes `<unk>` and stays dark." · Taped note: "Tiny lab: raw byte ids 0–255, no merge table." · Bridge: "Pieces become ids. Next, watch those ids ride the cart as arrays." (91 words)

**Primary interaction:** A stall eave with a string of twelve paper lanterns hung under a bamboo rail; a brass grab-hook rides the rail above them; a toy phrasebook hangs below as sixteen small wooden tags. Three phrase chips and one text input choose the phrase; **Cut** lights the lanterns piece by piece.

- **Phrase chips** — three native `<button>`s, `aria-pressed` on the active one, order: `the lantern merchant` (default), `stall 开门`, `lantern gate`. Tapping a chip sets the phrase, clears the input, clears the lit lanterns and returns the hook to the left.
- **Typed phrase** — a labelled `<input type="text">` with visible label `Type a phrase`, placeholder `up to 12 characters`, `maxLength={12}`; typing sets the phrase (spaces become `Ġ` internally), clears the lit lanterns and returns the hook to the left. An empty or blank input disables `Cut`. Chips never auto-fill the input.
- **Cut** — primary button. Runs the greedy longest-match encoder identical to `1.1_tokens.py` over the current phrase and lights one lantern per piece, left to right. The brass hook moves along the rail above the lantern being lit. `Cut` stays enabled whenever the phrase is non-blank; pressing it again clears and re-lights from the left.
- **Reset lanterns** — secondary button; clears the lit lanterns and returns the hook to the left; disabled when nothing is lit.
- **The string** — twelve blank paper lanterns in a row (positions 1–12), each with a cream strip where the piece text is written and a small dangling tag for the id. Before `Cut`, strips show pencil dots `...` and lanterns are unlit. After `Cut`: each piece lights its lantern warm yellow and writes its piece text in mono on the strip with its id in the little tag (`t` / `8`, `h` / `9`, …). A piece `<unk>` (id 0) stays dark: dashed pencil outline, strip reads `<unk>`, tag reads `0`, and a pencil note beneath reads `stays dark · not in phrasebook`.
- **Readout strip** under the lantern string: before `Cut`, `no cut yet`; after, `{n} pieces · ids [...]`, with ` · one dark` inserted when any `<unk>` is present. Default example: `6 pieces · ids [8, 9, 10, 1, 2, 3]`; `stall 开门`: `7 pieces · ids [15, 8, 12, 11, 11, 5, 6]`; `lantern gate`: `12 pieces · one dark · ids [11, 12, 13, 8, 10, 14, 13, 7, 0, 12, 8, 10]`.
- **Phrasebook tag string** — sixteen small wooden tags hanging in two rows of eight, static text, each showing its piece in mono and its id in a small circle: `Ġthe 0`, `Ġlantern 1`, `Ġmer 2`, `chant 3`, `Ġstall 4`, `Ġ开 5`, `门 6`, `Ġ 7`, `t 8`, `h 9`, `e 10`, `l 11`, `a 12`, `n 13`, `r 14`, `s 15`.

**Labels on screen:** chips `the lantern merchant`, `stall 开门`, `lantern gate`; input label `Type a phrase`, placeholder `up to 12 characters`; buttons `Cut`, `Reset lanterns`; readout `no cut yet`, `{n} pieces · ids [...]`, ` · one dark`; pencil notes `press Cut`, `longest piece first`, `one lantern per piece`, `stays dark · not in phrasebook`; every phrasebook tag and lit-lantern piece/id; tiny tag `toy phrasebook · 16`; check prompt and feedback strings.

**Default state / reset:** phrase `the lantern merchant` with its chip pressed, input empty showing placeholder, no lit lanterns, hook resting at the far left, readout `no cut yet`; `Reset lanterns` disabled; no feedback. Reset clears lights only; the current phrase remains selected; a solved check tick persists.

**Reduced-motion static pose:** identical to the default pose; pressing `Cut` swaps instantly to the fully lit string with every piece strip, id tag, `<unk>` dashed outline, hook at the right end of the lit run, and the readout printed — no slide, no stagger, no lighting fade. Chips, typing and `Reset lanterns` swap instantly too. Every piece, id, count and note is visible in the static pose.

**Visual composition:** On open paper, a stall eave: a long bamboo beam across the top with a rail mounted above the lantern string. Twelve paper lanterns hang in one string from short twisted cords; each lantern is a round paper body with two bamboo rib arcs, a top and bottom cap, a blank cream strip across its belly and a small tag hanging on a thread below. The brass grab-hook is a small hook on a brass collar riding the rail; a pencil double-arrow on the rail is lettered `one lantern per piece`. Lower left, the toy phrasebook: sixteen small wooden tags threaded on two twine strings in two rows of eight, each tag a little rounded wood rectangle with the piece in mono on top and its id ink-stamped in a small circle below; a tiny tag reads `toy phrasebook · 16`. Lower right, the controls: the three phrase chips in one row, the labelled input row (input + `Cut` + `Reset lanterns`), and the paper readout strip pinned under them. The check prompt is a pencil-ruled line on the counter under the controls; three bamboo tally tags on a short cord sit beside it. No frame around the scene; the eave and counter are drawn directly on the paper (no box-inside-box).

- **608px:** lantern string spans the width with twelve ~42 px lanterns in a row; phrasebook tags in 2 rows of 8 under the left; chips in one row of three under the right; below them the input, `Cut`, `Reset lanterns` and readout strip; prompt + three tally tags in one row at the bottom.
- **480px:** lanterns shrink to ~34 px (piece text small mono, may wrap on the strip); phrasebook stays 2 × 8; chips stay one row; input and buttons share a row if room, otherwise buttons wrap; readout wraps in whole tokens; tally tags stay 3 across.
- **350px:** the lantern string wraps to **two lines of six**, with a pencil `fold` tick on the string at the break (never drawn like a cut); phrasebook becomes a 4 × 4 grid of wooden tags; chips wrap; input full width; `Cut` and `Reset lanterns` share a row (≥44 px tall); tally tags stay 3 across (each ≥56 × 48 px).
- **280px:** the lantern string becomes a **vertical column of up to twelve rows** under the eave (each row: small lantern glyph left, piece mono in the middle, id tag right; unlit rows show dashed empty lanterns); phrasebook becomes a 2-column list of 8 rows (static text, piece left, id right); chips stack full width (≥44 px tall); input full width; `Cut` and `Reset lanterns` stack full width (≥44 px tall); readout prints under them; three tally tags stack full width (≥44 px tall). No horizontal scroll; every piece, id and note remains visible.
- **Pencil prompt placement:** prompt line directly above the three bamboo tally tags, below the readout; body copy follows.

**Check:** Tap the bamboo tally tag with the piece count. Three bamboo tally tags hang from a short cord under the readout — each a real `<button>` (≥44 × 44 px at every width, ≥56 × 48 px at 608 px), painted in mono with one number in order: `5` · `6` · `7` **(correct: 7)**. Tapping a tag toggles its selected state (pencil circle drawn on it); feedback is announced in the chapter's single live region and written in the check line beside the tags.

- **Prompt (exact, body font; the phrase in mono):** Tap the bamboo tally tag with the piece count for `stall 开门`.
- **Options in order:** `5` · `6` · `7` **(correct)**.
- **Miss nudges (exact, body-font pencil notes; no red X, no scolding word):**
  - `5`: "That is `stall` alone: `s t a l l`. The `Ġ开` and `门` add two more pieces."
  - `6`: "That is `the lantern merchant`, also six pieces. `stall 开门` splits as `s t a l l Ġ开 门`."
- **Hit reveal (body font, with a mint hand-drawn tick on the `7` tag):** "Seven pieces: `s t a l l Ġ开 门` → ids `[15, 8, 12, 11, 11, 5, 6]`."
- **Keyboard / tap:** DOM order is three chips → phrase input → `Cut` → `Reset lanterns` → tally tags `5`, `6`, `7`. Tab/Shift+Tab walks those controls; Enter/Space activates; typing works in the input; focus stays on the pressed tag so retries are immediate; shared 2.5 px dashed pen-blue `:focus-visible` ring is never removed. All three tags stay enabled; a miss gives its pencil nudge and keeps the prompt open; the mint tick and reveal persist once `7` is chosen, and tapping another tag afterwards re-announces the solved reveal without clearing them. One `aria-live="polite"` region (`id="qw1-11-status"`, visually hidden, at chapter root) carries both scene updates and check feedback; no second live region.
- **Live-region text:** phrase chip / typing: `"{phrase}" chosen. Press Cut.` · `Cut` on default: `"the lantern merchant": 6 pieces — t, h, e, Ġlantern, Ġmer, chant. Ids 8, 9, 10, 1, 2, 3.` · on `stall 开门`: `"stall 开门": 7 pieces — s, t, a, l, l, Ġ开, 门. Ids 15, 8, 12, 11, 11, 5, 6.` · on `lantern gate`: `"lantern gate": 12 pieces, one dark — l, a, n, t, e, r, n, Ġ, <unk>, a, t, e. Ids 11, 12, 13, 8, 10, 14, 13, 7, 0, 12, 8, 10.` · `Reset lanterns`: `Lanterns cleared. Press Cut.` · check miss: the nudge verbatim; hit: `Mint tick. Seven pieces: s t a l l Ġ开 门 → ids 15, 8, 12, 11, 11, 5, 6.`

**Numbers:** Real Qwen 2.5 vocabulary for 7B is 152,064 token pieces (BRIEF § Canon; `QWEN25_7B.vocab`; 0.5B–3B use 151,936, not needed on screen). Tiny lab reads 256 raw byte ids (`TINY.vocab`), no BPE. Toy phrasebook: 16 entries, ids 0–15 exactly as in S1.1; re-ran with Python 3.13 and got the same output: `"the lantern merchant"` → `['t', 'h', 'e', 'Ġlantern', 'Ġmer', 'chant']`, ids `[8, 9, 10, 1, 2, 3]`, count 6; `"stall 开门"` → `['s', 't', 'a', 'l', 'l', 'Ġ开', '门']`, ids `[15, 8, 12, 11, 11, 5, 6]`, count 7 (check answer); `"lantern gate"` → `['l', 'a', 'n', 't', 'e', 'r', 'n', 'Ġ', '<unk>', 'a', 't', 'e']`, ids `[11, 12, 13, 8, 10, 14, 13, 7, 0, 12, 8, 10]`, count 12, one `<unk>` for `g` (id 0). Check options: 5 = `stall` alone (no 开门); 6 = `the lantern merchant`; 7 = correct. `Ġ` is U+0120, rendered pen-blue; `开门` are kept as-is. The toy ids are illustrative and not Qwen's real token ids.

**Hand-drawn details:** (1) A pencil double-arrow along the bamboo rail with the hand label `one lantern per piece`, and tiny tick notches on the rail above every lit lantern. (2) A warm-yellow wash and a small drawn wick flame on each lit lantern; the `<unk>` lantern gets a dashed pencil outline, no wash, and the note `stays dark · not in phrasebook`. (3) Twine loops through every wooden phrasebook tag with a brass tack at each corner, and a tiny tag lettered `toy phrasebook · 16`. (4) The three tally tags drawn as split bamboo slats with a punched hole, cord loop and two grain strokes each; a short pencil underline `how many pieces?` sits under the prompt.

**Avoid:** No bead-string BPE press, beads or tally board (GPT-2 1.1); no punch-card label maker or hole punch (Llama 3 1.1); no composing stick (BERT 1.1); no SentencePiece cabinet wall and comb (Gemma 1.1); no clothesline and pegs (Mixtral 1.1); no quiz panel. Do not claim toy ids are Qwen 2.5's real ids or that `Ġ` is a separate letter token here (it only marks a space; the toy table happens to contain a standalone `Ġ` piece, id 7). Do not describe `<unk>` as dark by colour alone (dashed outline plus `<unk>` text plus note). Do not make the input accept more than 12 characters (keeps the lantern string at 12) and do not auto-fill the input from chips. Do not reuse 1.3's vertical stock rail or 6.2's preset lanterns; keep the 1.1 string on the eave, lighting pieces. Never draw a red X or write a scolding label; keep every tag, chip and control live for retries.

**Implementation hints:** Builder file `src/qwen/chapters/lesson1/Ch1_1Tokens.tsx`. Imports: `CodeBlock`; `Py`, `MarginNote`; `roughLine`, `roughRect`, `roughEllipse`, `roughArrow`; optional `TINY` from `../../data` if displaying 256. Local constants in `parts.tsx`: `PIECE` (16 entries exactly matching S1.1 order and values), `CHIPS = ["the lantern merchant", "stall 开门", "lantern gate"]`, `LANTERNS = 12`, plus pure `encode(text)` copying the snippet (mark spaces as `Ġ`, greedy longest match, `<unk>` id 0). State: `phrase` (`"the lantern merchant"`), `typed` (`""`), `cut` (`false`), `picked` (`string | null`), `solved` (`false`), `status`. On chip or input change: clear `cut` (and lit list); `Cut` computes `{pieces, ids}` and sets `cut`; `Reset lanterns` clears. Render 12 lantern slots; `pieces[i]` fills slot `i`; if `pieces.length > 12`, clamp by the input maxLength (chips are ≤12 pieces) and never overflow. Phrasebook tags render from `PIECE` sorted by id. Check: tapping tally `n` announces nudge for 5/6 or sets `solved` and announce reveal for 7. One `aria-live="polite"` region `qw1-11-status`; no second region. `CodeBlock` with `label="1.1_tokens.py"` and the exact 2-line output. CSS: root `container-type: inline-size`, container queries at 480 / 350 / 280, all classes/keyframes/custom props prefixed `qw1-11-` or `qw1-`; seeded seeds `qw1-11-eave`, `qw1-11-lantern-{0..11}`, `qw1-11-hook`, `qw1-11-tag-{id}`, `qw1-11-tally-{n}`. Hook slide + lantern light stagger only inside `@media (prefers-reduced-motion: no-preference)` (≤360 ms total, 60 ms per lantern); the reduced base pose is fully lit with hook placed at the last lit lantern. Real `<button>`s for chips, `Cut`, `Reset lanterns`, tally tags; real labelled `<input>`; keep `Ġ` as U+0120 and `开门` exact.

## 1.2 — Shapes · "Rows ride the cart in arrays."

**Intro (one line, shown under the title):** A batch of token ids rides the Qwen pipeline; every stall stamps its shape onto the cart.

**Snippet:** S1.2 — Qwen shapes with GQA (`1.2_shapes.py`)

```python
import numpy as np

B, T, d, nq, nkv, hd = 2, 5, 64, 4, 2, 16
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, d))                     # (2, 5, 64)
Wq, Wk, Wv = (rng.normal(scale=0.1, size=s) for s in
              ((d, nq * hd), (d, nkv * hd), (d, nkv * hd)))
q = (x @ Wq).reshape(B, T, nq, hd)                 # (2, 5, 4, 16)
k = (x @ Wk).reshape(B, T, nkv, hd)                # (2, 5, 2, 16)
v = (x @ Wv).reshape(B, T, nkv, hd)
print(x.shape, q.shape, k.shape, v.shape)
print("query heads per kv head:", nq // nkv)
print("7B group:", 28 // 4)
```

**Snippet output (exact):**

```text
(2, 5, 64) (2, 5, 4, 16) (2, 5, 2, 16) (2, 5, 2, 16)
query heads per kv head: 2
7B group: 7
```

**Prose (≤ 110 words):** Intro: "A batch of token ids rides the Qwen pipeline; every stall stamps its shape onto the cart." · Hand line: "Five baskets, five shapes, one cart." · Body: "A batch of token ids is a grid `(B, T)`. Embedding turns it into `x`, one 64-number row per token." / "Queries split 64 into four heads of 16: `(B, T, 4, 16)`. Keys and values share two KV heads: `(B, T, 2, 16)`. The exit writes 256 scores per slot." · Taped note: "Tiny Qwen: vocab 256, 64 wide, 4 Q / 2 KV heads." · Bridge: "Shapes are the plan. Next, count every number Tiny Qwen installs." (96 words)

**Primary interaction:** A bamboo handcart carrying **five woven baskets** in pipeline order — `ids`, `x`, `q`, `k, v`, `logits` — with a tall bamboo-pole flag beside it. Two B/T steppers set the toy batch dimensions; tapping any basket flips its hanging paper shape tag; the tall flag carries the 4-query-to-2-KV bracket.

- **B and T steppers** — two labelled stepper groups, `B` and `T`, each a `−` button, a mono value, and a `+` button (native `<button>`s, ≥44 × 44 px; `aria-label`s `Decrease B`, `Increase B`, `Decrease T`, `Increase T`). Ranges: B 1…4, T 1…8; defaults B = 2, T = 5; minus disabled at 1, plus disabled at the top. Changing either updates all five shape tags and the chalk chain readout; the flag stays fixed (head counts only).
- **Five baskets** — each a native `<button aria-pressed>` in order `ids`, `x`, `q`, `k, v`, `logits`, stage name painted on the rim. Each has a paper shape tag hanging on twine; front face shows the live shape in mono, back face shows a short role note. Default: all tags show their shape face; tapping a basket flips its tag to the back (role note) and back again on the next tap; the last-flipped basket carries a red-pencil underline. Shapes for current B, T:
  - `ids` → `(B, T)` → default `(2, 5)`; back note `token ids, before the table`.
  - `x` → `(B, T, 64)` → default `(2, 5, 64)`; back note `one 64-number row per token`.
  - `q` → `(B, T, 4, 16)` → default `(2, 5, 4, 16)`; back note `4 query heads of 16`.
  - `k, v` → `(B, T, 2, 16)` → default `(2, 5, 2, 16)`; back note `2 shared KV heads of 16`.
  - `logits` → `(B, T, 256)` → default `(2, 5, 256)`; back note `256 next-token scores per slot`.
- **Tall flag** — a triangular pennant on a bamboo pole at the right of the cart, reading `4 Q · 2 KV` in mono with a pen-blue bracket joining the four queries to two KV marks (`2 each`). Static; a pencil note tied to the pole reads `7B: 28 Q / 4 KV → 7 each`.
- **Chalk chain strip** — a thin chalkboard strip under the cart's front lip (non-interactive), showing the live chain: `ids (2, 5) → x (2, 5, 64) → q (2, 5, 4, 16) → k, v (2, 5, 2, 16) → logits (2, 5, 256)`.
- **Reset B, T** — secondary button; sets B = 2, T = 5 and folds all tags back to their shape face; disabled when already at defaults with no flipped tags; never clears a solved check tick/reveal.

**Labels on screen:** stepper labels `B`, `T`, `−`, `+`; `Reset B, T`; basket names `ids`, `x`, `q`, `k, v`, `logits`; live shapes; back notes as above; flag labels `4 Q · 2 KV`, `2 each`, pencil pole note `7B: 28 Q / 4 KV → 7 each`; chalk chain strip; pencil label `shapes follow B, T`; check prompt and feedback strings.

**Default state / reset:** B = 2, T = 5, no tag flipped, default chain readout printed, no tick/feedback. `Reset B, T` restores B/T and folds tags back; a solved tick and reveal persist.

**Reduced-motion static pose:** identical to the default pose — steppers show 2 and 5, all five shape tags face forward with `(2, 5)`, `(2, 5, 64)`, `(2, 5, 4, 16)`, `(2, 5, 2, 16)`, `(2, 5, 256)`, chalk chain and flag complete. Taps swap tag faces, stepper values and readout instantly; no tag swing, no flip rotation, no bounce (rotation only inside `@media (prefers-reduced-motion: no-preference)`).

**Visual composition:** On open paper, a deeper bamboo handcart drawn side-on with two spoked wheels and two pull handles at the left, carrying five woven baskets in a single row on its plank bed. Each basket is a rounded woven bowl with crosshatch weave strokes, a rim band carrying its stage name in mono, and a paper tag hanging on a twine loop from its front rim; tags hang below the rim and show the live shape in mono. The B and T steppers sit on the handlebar end as two small brass button plates (`− 2 +`, `− 5 +`), labelled `B` and `T`. Beside the cart's right edge, a tall bamboo pole rises above the cart with a small triangular pennant; the pennant carries `4 Q · 2 KV` and the drawn bracket with two `2 each` ticks; a small paper slip tied to the pole reads `7B: 28 Q / 4 KV → 7 each`. A chalkboard strip nailed to the cart's front lip shows the live chain; `Reset B, T` sits on a little paper slip under the cart lip. The check prompt is a pencil-ruled line under the cart; body copy follows. Four hand-drawn details only. No frame around the scene; the cart is the single anchor (no box-inside-box).

- **608px:** five baskets across (~100 px each) with hanging shape tags fully readable on one line; steppers on the left handlebar; flag at right; chalk strip and `Reset B, T` in one row beneath.
- **480px:** five baskets stay in one row (~82 px each); shape tags wrap to two lines inside the tag (`(2, 5,` / `4, 16)`); steppers row moves under the cart; flag remains at the right; chalk strip wraps; check prompt full width.
- **350px:** baskets move to a **3 + 2 grid** on the cart bed (ids, x, q on top; k, v and logits below); each keeps its hanging tag under it; steppers and `Reset B, T` share rows; flag text stacks `4 Q` / `2 KV` / `2 each`; chalk chain wraps.
- **280px:** five baskets become a **single-column list of five rows** (each a full-width ≥52 px-tall button: basket name left, shape tag right; on flip the role note occupies the right cell and the tag outline flips to a dashed note card); steppers are full-width rows (`B − 2 +`, `T − 5 +`, each button ≥44 px); `Reset B, T` is full width; the flag text sits above the list; chalk chain prints as stacked lines; no horizontal scroll, no target under 44 px.
- **Pencil prompt placement:** prompt line under the chalk strip/`Reset B, T`, above body paragraph 1.

**Check:** Tap-the-basket-tag check; the baskets' hanging tags are the check options. The check anchor is B = 2, T = 5; if B or T has been moved, a tap gives the gentle guard nudge below and the check stays open. At B = 2, T = 5, tapping a basket flips its tag as usual and announces the nudge or the reveal; the correct basket also receives a mint tick stamp at the tag's corner.

- **Prompt (exact, body font; shapes in mono):** With B = 2 and T = 5, tap the basket whose tag reads the query shape `(2, 5, 4, 16)`.
- **Options in order (the three tagged candidate shapes):**
  1. `x` basket, tag `(2, 5, 64)` — distractor.
  2. `q` basket, tag `(2, 5, 4, 16)` — **correct**.
  3. `k, v` basket, tag `(2, 5, 2, 16)` — distractor.
  The `ids` basket `(2, 5)` and `logits` basket `(2, 5, 256)` are also tappable and receive guard nudges so no tap goes unexplained.
- **Miss nudges (exact, body-font pencil notes; no red X, no scolding word):**
  - Tap `x` `(2, 5, 64)`: "That is `x`: one 64-number row per token. The query splits 64 into 4 heads of 16."
  - Tap `k, v` `(2, 5, 2, 16)`: "Keys and values keep only 2 KV heads. Queries have 4 heads of 16."
  - Tap `ids` `(2, 5)`: "That is the token-id grid, `(B, T)`; no head axis yet."
  - Tap `logits` `(2, 5, 256)`: "That is the exit: 256 next-token scores per slot."
  - Tap any basket when B ≠ 2 or T ≠ 5: "Set B = 2 and T = 5 first; the tags follow the cart."
- **Hit reveal (body font, with mint hand-drawn tick on the `q` tag):** "Queries: `q = (x @ Wq).reshape(B, T, 4, 16)` gives `(2, 5, 4, 16)`. Keys and values keep 2 KV heads, `(2, 5, 2, 16)`."
- **Keyboard / tap:** DOM order is `B −`, `B +`, `T −`, `T +`, `Reset B, T`, then baskets `ids`, `x`, `q`, `k, v`, `logits`. Tab/Shift+Tab walks those native buttons; Enter/Space activates (and flips the tag / answers); focus stays on the pressed control; shared 2.5 px dashed pen-blue `:focus-visible` ring never removed. All baskets stay enabled at all times; a miss keeps the check open; once `q` is tapped at B = 2, T = 5, the mint tick and reveal persist through further flips, stepper changes and `Reset B, T`; tapping any basket afterwards (while B = 2, T = 5) re-announces the solved reveal without clearing it. One `aria-live="polite"` region (`id="qw1-12-status"`, visually hidden, at chapter root) carries scene and check feedback; never a second region.
- **Live-region text:** stepper change: `B 2, T 5. ids (2, 5), x (2, 5, 64), q (2, 5, 4, 16), k, v (2, 5, 2, 16), logits (2, 5, 256).` (with live values) · basket flip: `q tag flipped: 4 query heads of 16.` / `q tag back: (2, 5, 4, 16).` · `Reset B, T`: `Cart reset: B 2, T 5, tags folded back.` · check miss: nudge verbatim; hit: `Mint tick. Queries: q = (x @ Wq).reshape(B, T, 4, 16) gives (2, 5, 4, 16). Keys and values keep 2 KV heads, (2, 5, 2, 16).`

**Numbers:** From BRIEF § "Tested snippet pack" S1.2 and § "Canon" plus `TINY` in `data.ts`: default `B = 2`, `T = 5`, `d = 64`, `nq = 4`, `nkv = 2`, `hd = 16`, vocab 256. Default shapes: `ids (2, 5)`; `x (2, 5, 64)`; `q (2, 5, 4, 16)`; `k (2, 5, 2, 16)`; `v (2, 5, 2, 16)`; `logits (2, 5, 256)` (untied head width = vocab 256; 6.3 shows the same chain). Group counts: Tiny `4 query / 2 KV = 2` queries per KV head (`nq // nkv`); 7B `28 // 4 = 7` (snippet output `query heads per kv head: 2`, `7B group: 7`). Stepper bounds B 1…4, T 1…8 are UI-only display caps, not model facts. Snippet output printed above is exact from a Python 3.13 + NumPy run.

**Hand-drawn details:** (1) Crosshatch weave strokes on every basket and twine loops tying the paper shape tags to the rims; a small bent twine kink shows the tag's flip side. (2) A pen-blue bracket on the pennant running from four small Q rings down to two KV rings, with a pencil tick `2 each`; a tied paper slip below carries `7B: 28 Q / 4 KV → 7 each`. (3) A red-pencil underline under the last-flipped basket's name and small pen-blue arrows between baskets along the cart bed showing the left-to-right pipeline order. (4) A chalk-dust smudge and a pencil label `shapes follow B, T` on the chalk chain strip; a tiny hand-drawn flagpole base lashed to the cart with two rope wraps.

**Avoid:** No conveyor belt (GPT-2 1.2); no folded sleeves or accordion strip (Llama 3 1.2); no film strip or light table (BERT 1.2); no clothesline and pegs (Mixtral 1.2); no kiln trays (Gemma 1.2); no quiz panel or bordered round-cornered quiz card. The cart is stationary — 4.0's cart is the one that moves down the lane; this cart must not show 1.0's two-row slip rack, brass `bq` weight or crate lids (1.2 is five baskets + one flag + B/T steppers). Do not say keys/values have 4 heads, do not show `q` as `(2, 5, 64)`, do not claim `logits` is `(2, 5, 64)`, and do not present `B = 2, T = 5` as a training batch fact (toy display dimensions). No red X, no red border, no scolding word; never rely on colour alone for the flipped tag (pair with text swap and pencil bracket).

**Implementation hints:** Builder file `src/qwen/chapters/lesson1/Ch1_2Shapes.tsx`. Imports: `CodeBlock`; `Py`, `MarginNote`; rough helpers. May import `TINY` from `../../data` (heads 4, kvHeads 2, headDim 16, dModel 64, vocab 256) instead of hardcoding; local `STAGES` array (`id, name, render(B,T), backNote`) and pure `shapeStrings(B, T)`. State: `B` (2), `T` (5), `flipped: Set<string>` (empty), `lastFlipped` (string | null), `solved` (false), `status`. Stepper handlers clamp to 1…4 / 1…8; `Reset B, T` resets both and `flipped`. Check logic: on basket tap, flip it; if B !== 2 || T !== 5 → guard message; else if id === "q" → `solved = true` + reveal; else nudge by id (map above). Keep DOM order as above; one `aria-live="polite"` region `qw1-12-status`. Container queries at 480 / 350 / 280, root `container-type: inline-size`; classes/keyframes/custom props prefixed `qw1-12-` or `qw1-`; tag flip via CSS 220 ms `qw1-12-flip` only inside `@media (prefers-reduced-motion: no-preference)`, base styles show the state text without needing animation; seeded seeds `qw1-12-cart`, `qw1-12-basket-{stage}`, `qw1-12-tag-{stage}`, `qw1-12-flag`, `qw1-12-pole`, `qw1-12-chain`. Overlay real `<button>`s for steppers, baskets and reset. `CodeBlock` with `label="1.2_shapes.py"` and the exact 3-line output above.

## 1.3 — Inventory · "Tiny Qwen, 125,504 numbers."

**Intro (one line, shown under the title):** Tiny Qwen on the stall rail: 125,504 numbers, two layers, and every Qwen 2.5 trick in miniature.

**Snippet:** S1.3 — Counting Tiny Qwen (`1.3_count_tiny.py`)

```python
d, h, L, V, nq, nkv, hd = 64, 176, 2, 256, 4, 2, 16
qkv = d * (nq * hd) + (nq * hd)                   # Q matrix + Q bias
kv = 2 * (d * (nkv * hd) + (nkv * hd))            # K and V, each with a bias
o = d * d                                         # output projection, no bias
mlp = 3 * d * h                                   # SwiGLU gate, up, down
layer = qkv + kv + o + mlp + 2 * d                # + two RMSNorm gains
total = 2 * V * d + d + L * layer                 # emb + untied head + final norm
bias = L * (nq * hd + 2 * nkv * hd)
print("per layer:", layer, "| biases:", bias)
print("Tiny Qwen:", total, "| Tiny Llama:", total - bias, "| +", bias)
```

**Snippet output (exact):**

```text
per layer: 46336 | biases: 256
Tiny Qwen: 125504 | Tiny Llama: 125248 | + 256
```

**Prose (≤ 110 words):** Intro: "Tiny Qwen on the stall rail: 125,504 numbers, two layers, and every Qwen 2.5 trick in miniature." · Hand line: "Light each group; watch the chalk total." · Body: "Count every number installed. Two layers carry attention matrices, a SwiGLU and two RMSNorm gains each; embedding and the untied head hold 256 × 64 apiece." / "Bias-free, the five groups total 125,248. Switch `biases` on and Q, K and V add 128 per layer — 256 more, for 125,504." · Taped note: "Per layer 46,336; fp32 502,016 B = 490.25 KiB." · Bridge: "Next: one token id lights a row from the embedding table." (93 words)

**Primary interaction:** A bamboo stall rail with **five paper lanterns** hanging from it, each painted with one part group's whole-model count (bias-free); a chalk tally board sits on the counter below; a brass `biases` toggle adds 256 in red ink; three answer lanterns on the counter's front hooks answer the check.

- **Five stock lanterns** — native `<button aria-pressed>`s in order, all unlit by default, each a paper lantern with name (hand face), whole-model count (large mono), and a pencil sub-label:
  1. `embedding` — `16,384` — `256 × 64`
  2. `untied head` — `16,384` — `256 × 64`
  3. `attention` — `24,576` — `2 × 12,288`
  4. `SwiGLU` — `67,584` — `2 × 33,792`
  5. `norms` — `320` — `2 × 128 + 64`
  Tapping toggles a lantern lit/unlit. Lit: warm-yellow wash, drawn wick flame, a pencil tick beside the count, and the count is added to the chalk total; unlit: cream paper with diagonal hatching and no flame.
- **`biases` toggle** — a real `<button role="switch" aria-checked>` (or shared `Toggle`), visible label `biases`, off text `off`, on text `+ 256`; default off. When on, the chalk board inserts a red-pencil `+ 256` addend line before the total (e.g. all five lit + on: `125,248 + 256 = 125,504`; all five lit + off: `125,248`). A red hand note beside the toggle reads `Q/K/V only: 128 × 2 layers`.
- **Chalk tally board** on the counter below: heading `running total`; big chalk-mono running total (`0` default, `16,384`, `32,768`, …, `125,248` with all five lit and `biases` off, `125,504` with `biases` on); pencil footnote `per layer 46,336 = attention 12,416 + SwiGLU 33,792 + norms 128`; tape slip under the counter `fp32 502,016 B = 490.25 KiB`. Default board shows `0` with pencil hint `tap lanterns to tally`.
- **Clear tally** — secondary button; sets all lanterns unlit and `biases` off; disabled when nothing is lit and biases is off; never clears a solved check tick/reveal.
- **Three answer lanterns** on brass cup-hooks along the counter's front edge, smaller than the stock lanterns, labels `output bias`, `Q/K/V biases`, `final norm` in that order — check options (see Check). Native `<button>`s, ≥44 × 44 px at every width.
- **Running total rule:** `total = sum(count of lit stock lanterns) + (biasesOn ? 256 : 0)`, formatted with `fmt()` from `data.ts`. The red `+ 256` is written in red-pencil ink and the addend line is always visible when `biases` is on (never colour alone: the on tag reads `+ 256`, the chalk line reads `+ 256`, and the red note names Q/K/V).

**Labels on screen:** stock lantern names/counts/sub-labels (`embedding`, `16,384`, `256 × 64`, `untied head`, `attention`, `24,576`, `2 × 12,288`, `SwiGLU`, `67,584`, `2 × 33,792`, `norms`, `320`, `2 × 128 + 64`); `lit` pencil tick; `biases`, `off`, `+ 256`, red note `Q/K/V only: 128 × 2 layers`; chalk board `running total`, `0`, `+ 256`, pencil hint `tap lanterns to tally`, footnote `per layer 46,336 = attention 12,416 + SwiGLU 33,792 + norms 128`; tape slip `fp32 502,016 B = 490.25 KiB`; `Clear tally`; answer lanterns `output bias`, `Q/K/V biases`, `final norm`; check prompt and feedback strings.

**Default state / reset:** all five stock lanterns unlit, `biases` off, total `0`, `Clear tally` disabled, no tick/feedback. `Clear tally` returns to this state (including `biases` off) while leaving a solved check tick/reveal in place.

**Reduced-motion static pose:** identical to the default pose — rail, five hatching-marked unlit lanterns with painted counts, `biases` off, board `0` with hint, three unlit answer lanterns, tape slip. Tapping a lantern or the toggle swaps lit/unlit styling, the flame, the red `+ 256` line and the total instantly; no sway, flicker, chalk roll or glow (motion only inside `@media (prefers-reduced-motion: no-preference)`).

**Visual composition:** On open paper, a stall front at night: a bamboo rail spans the top, with five paper lanterns hanging on short cords; each lantern has a curved paper body, bamboo rib arcs, a top cap and bottom cap, the group name in hand face near the top, the large count in mono at the center, and the pencil sub-label on a strip at the bottom. Below, a wooden counter spans the width; propped on it is a dark chalk slate board with chalk-white mono figures, a thin chalk tray holding two chalk stubs, and a red pencil lying beside the `biases` toggle. The `biases` toggle is drawn as a brass knife-switch lever on a small wood plinth at the board's right, with `off` and `+ 256` tags beside it and the red hand note `Q/K/V only: 128 × 2 layers`. Beneath the board on the board's foot, the pencil footnote; on the counter's front apron, the check prompt in pencil-ruled body type and below it the three small answer lanterns hanging from brass J-hooks on short cords, labels painted in hand face. Under the counter hangs a paper tape slip `fp32 502,016 B = 490.25 KiB`. No outer frame, no box-inside-box; the rail, counter and slate are drawn straight on the paper.

- **608px:** five stock lanterns across (~98 px each), counts large and readable; chalk board ~420 px wide on the counter with `biases` toggle beside it; footnote inside the board's bottom edge; three answer lanterns in one row under the prompt (~150 × 64 px each).
- **480px:** lanterns shrink to ~82 px with counts and sub-labels still on the lantern face; chalk board spans full width; toggle and `Clear tally` share a row under it; answer lanterns stay 3 across (≥96 × 56 px).
- **350px:** stock lanterns wrap to **3 + 2** on two short rail segments (still vertical hanging lanterns); chalk board full width, toggle and `Clear tally` in one row; answer lanterns stay 3 across (≥88 × 56 px, labels wrap); footnote wraps.
- **280px:** five stock lanterns become a **single-column list of five rows** (each full-width ≥56 px-tall button: small lantern glyph with flame left, name + sub-label in the middle, count right, pencil tick when lit); chalk board full width with stacked lines; `biases` toggle full width ≥44 px; `Clear tally` full width; three answer lanterns stack as full-width ≥48 px-tall rows; tape slip prints under the counter; no horizontal scroll, no target under 44 px.
- **Pencil prompt placement:** on the counter apron directly under the chalk board, above the three answer lanterns; body paragraph 1 under the counter's tape slip.

**Check:** Tap-the-lantern check; the three small answer lanterns on the counter's front hooks are the options. Each is a native `<button aria-pressed>` (≥44 px both dimensions everywhere); tapping one lights it with a pencil ring and writes feedback in the check line beside the prompt.

- **Prompt (exact, body font; Tiny Llama / Tiny Qwen in plain body text):** Tap the lantern that is 0 on Tiny Llama but 256 on Tiny Qwen.
- **Options in order:** `output bias` · `Q/K/V biases` **(correct)** · `final norm`.
- **Miss nudges (exact, body-font pencil notes; no red X, no scolding word):**
  - `output bias`: "Qwen puts biases only on Q, K and V; the untied exit head has none."
  - `final norm`: "The final norm gain is 64 numbers, present in both Tiny Qwen and Tiny Llama."
- **Hit reveal (body font, with a mint hand-drawn tick on the `Q/K/V biases` lantern):** "Q/K/V biases: 64 + 32 + 32 = 128 per layer, 256 across two layers. Tiny Llama 125,248 → Tiny Qwen 125,504."
- **Keyboard / tap:** DOM order is the five stock lanterns in order (embedding, untied head, attention, SwiGLU, norms) → `biases` toggle → `Clear tally` → answer lanterns `output bias`, `Q/K/V biases`, `final norm`. Tab/Shift+Tab walks native controls; Enter/Space activates the switch/buttons; focus stays on the pressed control; shared 2.5 px dashed pen-blue `:focus-visible` ring never removed. Answer lanterns stay enabled at all times; a miss shows its pencil nudge and keeps the check open; once `Q/K/V biases` is chosen, the mint tick and reveal persist through toggling stock lanterns, flipping `biases` and `Clear tally`; tapping any answer lantern afterwards re-announces the solved reveal without clearing the tick. One `aria-live="polite"` region (`id="qw1-13-status"`, visually hidden, at chapter root) carries scene and check feedback; no second region.
- **Live-region text:** stock lantern on: `embedding lit: +16,384. Running total 16,384.` · off: `embedding unlit: −16,384. Running total 0.` · `biases` on: `Biases on: +256 in red. Running total {total}.` · off: `Biases off. Running total {total}.` · `Clear tally`: `Tally cleared: 0.` · check miss: nudge verbatim; hit: `Mint tick. Q/K/V biases: 64 + 32 + 32 = 128 per layer, 256 across two layers. Tiny Llama 125,248 → Tiny Qwen 125,504.`

**Numbers:** From BRIEF § "Tested snippet pack" S1.3, § "Canon — Tiny Qwen" and `TINY` in `data.ts` (all recomputed): embedding `16,384` (256 × 64); untied head `16,384` (256 × 64); attention matrices bias-free `24,576` across two layers (`2 × 12,288`; per layer Q 4,096 + K 2,048 + V 2,048 + O 4,096 = 12,288); attention with biases `24,832` (`2 × 12,416`, where 12,416 = 12,288 + 128); SwiGLU `67,584` (`2 × 33,792`; 33,792 = 3 × 64 × 176); norms `320` (`2 × 128 + 64`: two RMSNorm gains per layer plus the final norm); bias-free five-group subtotal `125,248`; Q/K/V biases `256` (`64 + 32 + 32 = 128` per layer × 2 layers; matches S1.3 `biases: 256`); grand total `125,504`; per layer `46,336` (`12,416 + 33,792 + 128`); two layers `92,672`; Tiny Llama comparison `125,248` and `+256`; fp32 size `502,016 B = 490.25 KiB` (`TINY.fp32Bytes`, `TINY.fp32KiB`). Check options: `output bias` (0 on both; Qwen has no output bias), `final norm` (64 on both), `Q/K/V biases` (0 on Tiny Llama, 256 on Tiny Qwen). `fmt()` from `data.ts` prints thousands separators.

**Hand-drawn details:** (1) The chalk board's `+ 256` line written in red pencil with a small red arrow feeding into the chalk total and a red hand tag `biases on`; pair with the numeric line, never colour alone. (2) Lit stock lanterns get a drawn wick flame curl and a pencil tick beside the painted count; unlit lanterns have diagonal pencil hatching and slack cords. (3) Three small answer lanterns hang from brass J-hooks with a tiny tassel each; a pencil bracket groups them under the prompt line. (4) The `biases` toggle drawn as a brass knife-switch lever on a plinth, with `off`/`+ 256` tags; a red-pencil underline under the board's per-layer footnote and the tape slip `fp32 502,016 B = 490.25 KiB` under the counter.

**Avoid:** No exploded blueprint (GPT-2 1.3); no pegboard or brass part tags (Gemma 1.3); no cutaway display model or parts counter (BERT 1.3); no parts tray (Llama 3 1.3); no kitchen or weighing scale (Mixtral); no abacus (3.2); no hanging chalk ledgers (5.2); no eave string lighting pieces (1.1) or preset model lanterns (6.2); no quiz panel. Do not double count biases: the five stock lanterns are bias-free, and the red `+ 256` adds them exactly once. Do not paint `attention` as `24,832` on the stock lantern (the bias-free group total is `24,576`; the per-layer `12,416` appears only in the footnote). Do not claim `output bias` exists in Qwen (it does not) or that `final norm` differs between Tiny Llama and Tiny Qwen. Do not describe Tiny Llama's `125,248` as a tied-head figure. Never rely on colour alone for lit/red states; never draw a red X, red border or scolding word; keep retries open.

**Implementation hints:** Builder file `src/qwen/chapters/lesson1/Ch1_3Inventory.tsx`. Imports: `CodeBlock`; `Py`, `MarginNote`; `Toggle` from `../../../components/Toggle`; rough helpers; `fmt` and `TINY` from `../../data`. Local constants: `STOCK` array (id, name, count, sub, perLayerNote) using `TINY.emb` (16,384), `TINY.lmHead` (16,384), `2 * (TINY.layerAttn - TINY.biasLayer)` (24,576) or explicit formulas from `TINY`: attention per layer without biases = `TINY.layerAttn − TINY.biasLayer` (12,288); SwiGLU `TINY.layerSwiGLU * 2` (67,584); norms `TINY.layerNorms * 2 + TINY.finalNorm` (320); `BIAS_TOTAL = TINY.biasTotal` (256). State: `lit: Set<string>` (empty), `biases` (false), `picked: string | null`, `solved` (false), `status`. Derived: `litSum = sum(STOCK[i].count for lit)`, `total = litSum + (biases ? TINY.biasTotal : 0)`. `Clear tally` clears `lit` and `biases`; `biases` uses `Toggle` with `id="qw1-13-biases"`, `label="biases"`, `offText="off"`, `onText="+ 256"`. One `aria-live="polite"` region `qw1-13-status`; no second region. CSS root `container-type: inline-size`, container queries at 480 / 350 / 280, classes/keyframes/custom props prefixed `qw1-13-` or `qw1-`; seeded seeds `qw1-13-rail`, `qw1-13-stock-{id}`, `qw1-13-slate`, `qw1-13-hook-{id}`, `qw1-13-answer-{id}`, `qw1-13-tape`. Real `<button>`s for five stock lanterns, `Clear tally`, three answer lanterns; `Toggle` renders a real switch. Flame flicker/sway only inside `@media (prefers-reduced-motion: no-preference)` (subtle, non-looping on tap); base pose complete without motion. `CodeBlock` with `label="1.3_count_tiny.py"` and the exact 2-line output above.
