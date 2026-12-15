# Book 02 — Tokens & Embeddings  (id: "embeddings")

**Promise:** Before a model can guess a single word, it must turn your text into slips, numbers, and points on a map — and this book shows you every cut.

**Story:** Book 02 opens at the Word Butcher's counter, where a customer's sentence arrives as a paper tape and the model still cannot read a thing. Each chapter takes one physical step: snip the tape into shelf-sized pieces (2.1), hang a numbered tag on every slip (2.2), pull the row of numbers behind each tag (2.3), pin words onto the meaning map and test its arrows (2.4), clip numbered positions onto each slip so order survives (2.5), and watch neighbours re-ink a word's coat (2.6). 2.7 ties the five stations together into the front half of the machine, with a keep card to carry into Book 03, where attention turns those context-tinted rows into a conversation.

**Visual world:** The Word Butcher's Map, drawn in ink and pencil on the shared Field Notes paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`), marker-red (`#C8462F`), highlight yellow (`#F6D64A`) and mint (`#BFE3C6`), with Book 02's cloth green `#4E735F` as the extra accent: green-handled scissors, green pencil boxes on the map, green twine and green knot/underline marks. Props stay inside one shop: a wooden counter, a brass bell, a top-down chopping block, a wall shelf rack, manila tags with string, a tall open ledger, a hanging tag with a pulled measuring tape, brass dials, a torn-grid wall map with brass pins and red thread arrows, a ticket rail with spring clips, two order tickets under a reading lens, a wrapping-paper fold-out, and one manila keep card. What stays fixed across all eight chapters: the `␣` notch always marks a leading space (rendered as a small pen-blue open box on the front edge of a slip); the counter's 42-slip toy shelf and the canonical order `the␣unbelievable␣bread` recur unchanged; every chapter ends with a green twine bridge line leading to the next station. No bordered panels, no box-inside-box: scenes are drawn paper props on open paper, and each chapter has at most one big visual and one check set into the page.

**Real result by the end:** A learner who can explain why tokenizers cut text into subword pieces (and why `␣bread` and `bread` are different shelf cards), read a token ID as an address on a 50,257-piece shelf rather than a size or a meaning, describe an embedding as a row of numbers (768 of them per piece in GPT-2 small) that acts as a coordinate, explain why nearby dots and repeated arrow-steps carry relationship (with the caveat that not every step lines up), explain why positions must be added so order survives, distinguish a fixed shelf row from the context-shaped vector a later layer hands on, and lay out the five front-half stations in order — text → tokens → IDs → rows + position → contextual vectors — on a keep card.

---

## Shared toy counter data (use in every chapter)

Everything marked "toy" is a small hand-built dataset for paper; it is internally consistent across 2.1–2.7 and is **not** claimed to be GPT-2 output. Real-model facts are limited to those verified from `design/gpt2/BRIEF.md` and listed under "Real facts" below. Store all of this once in `data.ts` and import it into every chapter so numbers never drift.

**Canonical order (2.0, 2.1, 2.2, 2.7):**
- Tape string: `the␣unbelievable␣bread` (22 characters: 20 letters + 2 `␣` space notches; 3 words). In code the `␣` is the literal character stored in token strings and rendered as the pen-blue notch span.
- Canonical cut gaps (after character index, 1-based): 3, 6, 12, 16 → slips `the | ␣un | believ | able | ␣bread` (5 slips).
- Whole-word cut: `the | ␣unbelievable | ␣bread` (3 slips; `␣unbelievable` is not on the shelf).
- Letter cut: 20 single-letter slips (each `␣` folds onto the next letter as in `␣u`, `␣b`).
- IDs of the five slips: `the` 41, `␣un` 5, `believ` 8, `able` 3, `␣bread` 12.
- Increments to test: `the␣unbeliev` + `able␣bread` → slips `the`, `␣unbeliev`, `able␣bread` (neither of the last two is on the shelf).

**Shelf excerpt (toy shelf holds 42 slips, IDs 0–41; unlisted entries are never shown):**

| piece | ID | where shown |
| --- | --- | --- |
| `a` | 1 | 2.2 ledger, 2.6 tickets |
| `able` | 3 | 2.1, 2.2, 2.7 |
| `␣un` | 5 | 2.1, 2.2, 2.7 |
| `␣giant` | 6 | 2.1 rack, 2.2 ledger |
| `believ` | 8 | 2.1, 2.2, 2.7 |
| `ing` | 10 | 2.1 rack only |
| `␣bread` | 12 | 2.0–2.3, 2.7 |
| `␣bites` | 14 | 2.5 |
| `␣man` | 17 | 2.5 |
| `␣hammer` | 19 | 2.1 rack, 2.3 |
| `dog` | 21 | 2.5 |
| `␣bank` | 23 | 2.2 ledger, 2.6 |
| `␣toast` | 27 | 2.1 rack, 2.3 |
| `bread` | 37 | 2.1 rack + check (no-notch counterpart; never in the 10-row ledger excerpt) |
| `the` | 41 | 2.0–2.2, 2.7 |

Visible ledger rows in 2.2 (sorted by ID): `1 a`, `3 able`, `5 ␣un`, `6 ␣giant`, `8 believ`, `12 ␣bread`, `19 ␣hammer`, `23 ␣bank`, `27 ␣toast`, `41 the`. Sorting the tagged order by ID gives `able 3, ␣un 5, believ 8, ␣bread 12, the 41`.

**Toy rows (8 numbers each, index 1–8; formatted with true minus U+2212):**

| piece | ID | cells 1–8 |
| --- | --- | --- |
| `␣bread` | 12 | +0.7, +0.6, +0.2, −0.3, +0.5, +0.1, −0.4, +0.3 |
| `␣toast` | 27 | +0.6, +0.7, +0.3, −0.2, +0.4, +0.2, −0.3, +0.4 |
| `␣hammer` | 19 | −0.6, −0.5, +0.1, +0.7, −0.4, +0.5, +0.2, −0.6 |
| `dog` | 21 | +0.5, +0.1, −0.2, +0.4, 0.0, −0.1, +0.3, +0.2 |
| `␣man` | 17 | +0.2, +0.5, +0.1, +0.1, +0.4, +0.2, −0.1, +0.3 |
| `␣bites` | 14 | +0.1, +0.3, +0.6, +0.2, −0.2, +0.3, +0.1, 0.0 |
| `␣bank` | 23 | +0.1, 0.0, −0.2, +0.2, +0.3, −0.1, 0.0, +0.2 |
| `the` | 41 | +0.3, −0.1, +0.4, +0.2, 0.0, +0.3, −0.2, +0.1 |
| `␣river` (neighbour, 2.6) | — | +0.6, +0.4, +0.2, −0.2, 0.0, +0.6, −0.2, +0.2 |
| `␣floods` (neighbour, 2.6) | — | +0.4, +0.6, 0.0, −0.4, +0.2, +0.4, −0.2, 0.0 |
| `␣savings` (neighbour, 2.6) | — | −0.4, +0.6, −0.2, +0.6, 0.0, −0.4, +0.4, −0.2 |
| `␣lends` (neighbour, 2.6) | — | −0.6, +0.4, −0.2, +0.4, +0.2, −0.6, +0.2, 0.0 |

**Position stamps (2.5, clips 1–3):** clip 1 = `+0.1, 0.0, +0.2, 0.0, +0.1, 0.0, 0.0, +0.1`; clip 2 = `0.0, +0.1, 0.0, +0.1, 0.0, +0.1, 0.0, 0.0`; clip 3 = `+0.2, 0.0, +0.1, 0.0, 0.0, +0.1, +0.1, 0.0`. Input at clip *i* = word row + stamp *i*, cell by cell.

**Neighbour wash (2.6, toy):** `washA = ½ × (␣river + ␣floods) = [+0.5, +0.5, +0.1, −0.3, +0.1, +0.5, −0.2, +0.1]`; `washB = ½ × (␣savings + ␣lends) = [−0.5, +0.5, −0.2, +0.5, +0.1, −0.5, +0.3, −0.1]`. With `t = slider / 100`: `coat = shelf ␣bank + t × wash`. At `t = 1`: coat A = `[+0.6, +0.5, −0.1, −0.1, +0.4, +0.4, −0.2, +0.3]`, coat B = `[−0.4, +0.5, −0.4, +0.7, +0.4, −0.6, +0.3, +0.1]`. Coat gap (sum of absolute differences A vs B): 0% → 0.00, 25% → 0.95, 50% → 1.90, 75% → 2.85, 100% → 3.80.

**Map coordinates (toy 2D; 2.4; the space notch is hidden on the map):**

| word | x | y | state |
| --- | --- | --- | --- |
| cat | −0.70 | 0.35 | pinned |
| kitten | −0.48 | 0.55 | pinned (arrow tip from cat) |
| dog | −0.35 | 0.20 | pinned |
| bread | 0.70 | 0.60 | pinned (= cells 1–2 of `␣bread` row, tying 2.3 to 2.4) |
| toast | 0.60 | 0.70 | pinned (= cells 1–2 of `␣toast` row) |
| flour | 0.82 | 0.46 | pinned |
| hammer | −0.60 | −0.50 | pinned (= cells 1–2 of `␣hammer` row) |
| nail | −0.72 | −0.38 | pinned |
| brick | −0.50 | −0.68 | pinned |
| puppy | −0.13 | 0.40 | loose → target; equals dog + (0.22, 0.20) |
| butter | 0.84 | 0.70 | loose → target |
| saw | −0.82 | −0.64 | loose → target |

Arrow offset: `(+0.22, +0.20)` for `cat → kitten` and `dog → puppy`. Huddles: pets {cat, kitten, dog, puppy}; bakery {bread, toast, flour, butter}; tools {hammer, nail, brick, saw}.

**Real facts (GPT-2 small, the only real-model numbers in Book 02):** vocabulary = 50,257 pieces, IDs 0–50,256; embedding width = 768 numbers per row; the row table holds 50,257 × 768 = 38,597,376 numbers; context window = 1,024 positions, 0–1,023; position table holds 1,024 × 768 = 786,432 numbers; 12 transformer blocks follow this front half. Verified with Python and consistent with `design/gpt2/BRIEF.md`.

**Shared builder conventions:** CSS prefix `.b2-`; chapter components `Ch20Counter.tsx` … `Ch27Build.tsx` beside `data.ts`, each rendered inside the shared `<main class="chapter">` (lead wires shell, routes, registry). rough.js with fixed seeds per element (book range 200–299), roughness 1.2–1.8 for shapes and ~2.2 for arrows. Breakpoints by container width: 608 / 480 / 350 / 280px. Every chapter: one `aria-live="polite"` status node, `useReducedMotion()` gate on all motion, dashed pen-blue focus rings, hand face (`Caveat`/`Patrick Hand`) only on strings of ≤10 words. Render `␣` as `<span class="b2-notch" role="img" aria-label="space">␣</span>` (or a visually hidden "space") so screen readers say "space bread". Format signed numbers with U+2212 and always one decimal (two decimals on the 2.6 coat strips).

---

## 2.0 — Counter · "Your words arrive as a paper tape."

- **Intro (one line, shown under the title):** A language model cannot read. At this counter, every sentence is cut into slips, tagged with numbers, and pinned on a map before the machine sees it.

- **Why this, now:** Frame the whole book as one journey through the shop and plant the destination (the meaning map) in the same glance as the first step (the cut). The hook should feel like the opening scene of a shop, not a definition.

- **Main visual:** The counter panorama on open paper (no panel around it).
  - **608px:** A wooden counter runs across the lower half of a 608×360 scene. On the left sits a brass counter bell (push button on top, three hand-drawn ring arcs when struck) beside a twine-tied spool feeding a long paper tape. Across the wall at upper right hangs the corkboard **meaning map**: a torn sheet of cream grid paper with a title card `the meaning map`, a small compass rose, and three empty pencil rings. Along the counter front edge, three chalk marks read `1 cut`, `2 tag`, `3 pin`. A small tag tied to the spool reads `not numbers yet`.
  - **Initial pose (stop 0):** The intact tape `the␣unbelievable␣bread` (pen-blue notches at the two `␣` positions) runs from the spool to the middle of the counter. All three chalk marks are pale pencil-grey. Map board empty. Live readout on the brass plaque under the bell: `stop 0 of 3`.
  - **Stop 1 — Cut:** Green-handled scissors appear; the tape breaks into five slips laid in a row above chalk mark 1: `the`, `␣un`, `believ`, `able`, `␣bread`; chalk mark 1 inks in green. A pencil offcut curl lies at the counter edge.
  - **Stop 2 — Tag:** Five manila tags with string loop onto the slips: `41`, `5`, `8`, `3`, `12`; chalk mark 2 inks in; the slips nudge right to sit above mark 2.
  - **Stop 3 — Pin:** From each slip a narrow number strip unrolls upward to the map board and becomes a brass pin: `␣bread` lands near a faint pencilled pin labelled `toast`; `the`, `␣un`, `believ`, `able` scatter elsewhere on the grid. Chalk mark 3 inks in; a mint round stamp lands on the map title card: `first job: cut & index`.
  - **Arrow notes:** Pen-blue arrow from the spool label `not numbers yet` to the tape; pencil arrow from the tape to the bell with `the only thing the customer gives`; red underline under the map title `the meaning map`.
  - **Motion (no-preference):** Each press: bell button dips 3px and ring arcs ripple out (240ms); tape slides/snips right (280ms ease-out); scissors snip and slips fall (120ms); tags stamp with 60ms stagger; number strips run up to the board and pins drop with 80ms stagger. After stop 3, the mint stamp thumps down (140ms) and the bell settles. Under `prefers-reduced-motion: reduce`, every stop swaps instantly with no ripple, slide, or stagger; all slips, tags, pins, and notes are present as text.
  - **350px:** Scene becomes 350×420: map board moves to a top band (full width, ~140px tall), counter below with the bell at left and compact tape (15px cells, 22 cells ≈ 250px); chalk marks wrap beneath the tape as `1 cut · 2 tag · 3 pin`; buttons sit full-width below the scene.
  - **280px:** Three stacked bands: map board (280×120), tape + bell (280×110), slips/tags row (wraps to two lines). Chalk marks become a single row of small chips under the slips; `Ring the bell` and `Next hand` are stacked 44px rows.

- **Interaction:**
  - **Initial state:** `step = 0`. Live region: `Stop 0 of 3. Ring the bell or press Next hand.`
  - **Controls:** (1) **Brass bell button** — the SVG bell is overlaid by a real `<button aria-label="Ring the bell: next hand">`; Enter/Space or tap rings it. (2) **`Next hand`** doodled push-button. (3) **`Start over`** pencil underline link (shown once `step > 0`; jumps straight back to stop 0 from any stop). Both primary controls do the same thing so the bell is never a trap.
  - **State transitions (one press = one stop):**
    - `0 → 1`: bell dips, tape cuts, slips fall. Feedback: `Hand one: cut. Five slips from one tape. The model still can't read a single one.` Button label stays `Next hand`.
    - `1 → 2`: tags stamp. Feedback: `Hand two: tag. Every slip gets a number from the shelf ledger.` 
    - `2 → 3`: pins drop on the map, mint stamp lands. Feedback: `Hand three: pin. Each tag points to a row of numbers — a spot on the map. That is the first job.` `Next hand` button label changes to `Back to the start`; bell label becomes `Ring again: back to the start`.
    - `3 → 0` (either control or `Start over`): everything returns to the intact-tape pose. Feedback: `Back to the start. The tape is just text again.`
  - **aria-live:** One polite region carries the stop count and each feedback line; the plaque under the bell (`stop 0 of 3` … `stop 3 of 3`) is plain text for sighted keyboard users.
  - **Keyboard / tap:** Both controls are native buttons in DOM order (bell, then `Next hand`/`Back to the start`, then the `Start over` link when shown), each with the dashed focus ring. No drag, no hover-only information; slips, tags, pin labels, and notes are real text nodes outside the SVG or in an accessible list beneath it.

- **Copy:**
  - *Intro (body):* A language model cannot read. At this counter, every sentence is cut into slips, tagged with numbers, and pinned on a map before the machine sees it.
  - *Hand line above the counter:* `Ring the bell. One hand at a time.`
  - *Arrow notes / labels (hand face):* `not numbers yet` · `the only thing the customer gives` · `the meaning map` · `first job: cut & index` · chalk marks `1 cut · 2 tag · 3 pin` · plaque `stop 0 of 3`.
  - *Body paragraph 1:* The model never sees this tape. Before anything else, the counter turns it into numbers it can place: cutting, tagging, pinning.
  - *Body paragraph 2:* Three hands, one order. Each chapter below is one of them, slowed down.
  - *Check copy:* hand prompt `Before you ring: what does the model get?`; stubs `The letters, one by one` · `Numbers, once the counter cuts and tags it` · `The meaning, straight away`; reveal `B. Numbers only — and only after the counter cuts the text into slips and tags each one. No meaning comes with them; the rows behind those numbers are where meaning starts to show up.`
  - *Bridge at end of chapter (to 2.1):* First hand: the scissors. Where should a sentence be cut?
  - *Prose budget:* 69 words (intro 27 + hand line 8 + body 34); bridge excluded.

- **Check yourself:**
  - **Format:** Margin stubs — three torn order stubs tucked into the **right margin** at 608px (stacked and lightly fanned, each with a pencil stub-hole at the top); at ≤480px they sit in a row below the counter buttons.
  - **Prompt (hand face on the top stub):** `Before you ring: what does the model get?`
  - **Stubs (each a real `<button aria-expanded>`):** A `The letters, one by one` · B `Numbers, once the counter cuts and tags it` · C `The meaning, straight away`.
  - **Answer & reveal:** B. Tapping A or C turns that stub to a pencil nudge: A → `Scissors hand over slips, not letters. Numbers come next.`; C → `Ask again after the pins land.` The learner can turn any stub over; turning B shows the full reveal: `B. Numbers only — and only after the counter cuts the text into slips and tags each one. No meaning comes with them; the rows behind those numbers are where meaning starts to show up.` Turning a stub back toggles it off; no lockout, no red X.
  - **Keyboard / tap:** Stubs are native buttons in reading order; `aria-expanded` reflects state; the nudge/reveal text appears on the reverse side (visible text, not an image) and is announced in the polite live region.

- **Numbers:** Toy shelf 42 slips (IDs 0–41); tape `the␣unbelievable␣bread` = 22 characters, 20 letters, 3 words; 5 slips; tags `41, 5, 8, 3, 12`; stops 0–3 (3 hands). All from shared data; verified with Python.

- **Hand-drawn details:** (1) The spool's pencil tag `not numbers yet` is tied with real green twine that runs along the counter edge to the map board, tying both halves of the hook together. (2) The bell has a small dent and two pencil shine marks; its ring arcs are three hand-drawn curves that grow with each stop. (3) Chalk marks `1 cut · 2 tag · 3 pin` are smudged with a thumb-print at the edge of each stroke until inked green. (4) The mint stamp `first job: cut & index` lands off-centre and slightly rotated on the map title card, with a double ring.

- **Avoid:** Do not imply the model "reads" or "understands"; do not preview 768, parallel arrows, or the word "embedding" beyond "a row of numbers"; no sticky-note hook, no prediction flap, no railway/conveyor imagery, no bordered panel; the bell and `Next hand` must never diverge in behaviour.

- **Implementation hints:** `Ch20Counter.tsx`; `const STOPS = 4` (0–3); state `step`; `advance = () => setStep(s => (s + 1) % 4)`; feedback table indexed by new step; SVG viewBox `0 0 608 360` with refs for tape/slip groups and HTML buttons positioned over the bell; rough.js seeds 200–206; `useReducedMotion()`; the plaque and feedback live in HTML, not SVG `<text>` only.

---

## 2.1 — Tokens · "Cut it into pieces, not words."

- **Intro (one line, shown under the title):** A tokenizer snips text into pieces taken from a fixed shelf. Pieces are the size that works.

- **Why this, now:** Whole words would need an endless shelf and still miss new words; single letters make every sentence a long queue of slips. Subword pieces are the practical middle, and cutting by hand shows why the cuts land where they do.

- **Main visual:** Top-down flat-lay of the chopping block.
  - **608px:** A pale wooden chopping board fills the middle of the page (rough-drawn rounded rectangle with faint wavy pencil grain, kiss marks from the knife, and two paper offcut curls at the lower-left corner). Across the board, 22 character cells (25px each, 550px total) spell `the␣unbelievable␣bread` in the hand face; the `␣` cells are drawn as pen-blue three-sided notches. A pencil rail runs 14px above the tape carrying a green-handled pair of scissors (red pivot screw) whose open blades point at the current gap; a brass cursor knob slides along the rail. Placed cuts show as short red pencil ticks crossing the tape, and a small torn preview tag beside the scissors reads the two prospective slips, e.g. `left: ␣un ✓ · next: believ …`. Above the board, a loop of green twine holds **ten shelf cards** in a row: `the`, `␣un`, `believ`, `able`, `␣bread`, `bread`, `␣giant`, `ing`, `␣toast`, `␣hammer`. Every card with a notch shows the same open box on its left edge; `␣bread` and `bread` hang side by side with a red pencil bracket under them reading `two different cards`. Below the board sits a shallow metal tray with a pencil counter `slips: 0`.
  - **Initial pose:** Scissors at gap 0 (before `t`); no ticks; tray empty; no preview until the cursor moves.
  - **After `Cut the tape`:** Slips drop left-to-right into the tray, each checked against the rack's shelf set: on-shelf slips get a small green pin dot; off-shelf slips get a red wavy underline **and** the text `not on the shelf`. Tray counter updates (`slips: 5`). When all slips are on the shelf (the canonical cut): mint stamp `order up · 5 slips` lands on the tray lip, and a pencil comparison line prints under the tray: `whole words: 3 slips, 1 missing · letters: 20 slips · pieces: 5 slips, all on the shelf`.
  - **Motion (no-preference):** Cursor hops gap to gap (120ms); a cut tick snaps down (90ms) with a tiny paper nick; `Cut the tape` zips the scissors along the tape (240ms), slips drop into the tray with 60ms stagger. Under reduced motion, everything jumps straight to its state; ticks, preview tag, slips and notes are identical text.
  - **350px:** Shelf rack wraps to two rows of five cards above the board; tape cells 14px (308px wide); tray slips wrap onto a second line; scissors still ride the rail above the tape; `Snip here` and `Cut the tape` become full-width 44px buttons under the tray.
  - **280px:** Tape cells 11px (242px wide) inside a 44px-tall tape hit strip; shelf rack becomes a two-column grid of cards (five rows); scissors shrink to a small marker on the rail; tray slips wrap; buttons stacked full-width; preview tag moves to a fixed line under the tape so it never overlaps the rack.

- **Interaction:**
  - **Initial state:** `cursor = 0` (gap before first character), `ticks = new Set()`, `cutDone = false`, `slips = []`. Live: `Scissors at the start. Move along the tape, snip at gaps, then cut the tape.`
  - **Controls:** (1) **Tape cursor** — one focusable widget (`role="group"`, `aria-label="Paper tape"`, roving via arrow keys): Left/Right move the cursor gap by gap (gaps 1–21 between characters, plus the ends at 0 and 22); Home/End jump to the ends. Pointer/tap on a character column or gap jumps the cursor to the nearest gap. (2) **`Snip here`** button (or Enter/Space on the tape): toggles a cut tick at the current gap; pressing on an existing tick removes it. (3) **`Cut the tape`** button: runs `cutAt(text, ticks)`, animates the zip, fills the tray, evaluates. (4) **`Clear ticks`** pencil link: removes ticks, empties the tray, resets evaluation, keeps cursor where it is. Changing a tick after a cut leaves the old tray result dimmed with the note `ticks changed — cut again` until `Cut the tape` is pressed.
  - **State transitions / exact feedback:**
    - Moving the cursor: preview tag updates (no live-region chatter on every move; the cursor's visible gap label and the preview tag carry it, and `aria-live="off"` on preview). Preview rules: `left` = slice from previous tick (or start) to cursor, `next` = slice from cursor to next tick (or end); empty slices show `—`; each slice gets `✓` if it is in the shelf set, else `…`; a slice that starts or ends inside a `␣`-led piece is called out: `a space rides on the front of the next slip`.
    - Pressing `Snip here`: tick snaps (or un-snaps); if a tick leaves an isolated `␣` (slice === `␣`), preview says `a space can't sit alone — it rides on the front of the next slip`. Live: `Snip at gap 6. Preview: left ␣un, on the shelf.`
    - `Cut the tape` with all slips on shelf and count = 5: mint stamp, comparison line, live: `Five slips, every one on the shelf: the, space un, believ, able, space bread. That's the cut.` Feedback text: `Five slips, every one on the shelf. That's the order.`
    - `Cut the tape` with off-shelf slips: first off-shelf slip gets the note `"␣unbe" isn't on the shelf. Look for a cut where both sides are cards on the rack.` (substituted with the actual slip); live: `{k} of {n} slips are on the shelf. Keep cutting.` (e.g. `1 of 3 slips are on the shelf. Keep cutting.`); on-shelf slips show their green pin dot and ✓. Tray keeps every slip visible.
    - `Cut the tape` with invalid/edge slices (empty from adjacent ticks): ticks normalise by splitting only at distinct gap indices so no empty slice is produced; the `␣`-alone case is caught by the shelf check (`␣` is not a card) and gets the specific space note.
  - **Keyboard / tap fallback:** Full keyboard via tape arrows + Space/Enter + Tab to `Cut the tape`; full pointer/tap via tapping a column (nearest gap), `Snip here`, `Cut the tape`. No drag anywhere. Focus rings: dashed pen-blue around the tape, buttons, and links.

- **Copy:**
  - *Intro (body):* A tokenizer snips text into pieces taken from a fixed shelf. Pieces are the size that works.
  - *Hand line above the rack:* `Snip where the shelf has a card.`
  - *Arrow notes / labels (hand face):* `space rides on the front` (arrow to the notch) · `two different cards` (bracket under `␣bread` and `bread`) · `not on the shelf` (off-shelf slips) · `order up · 5 slips` (stamp).
  - *Small print line under the tray (body face, pencil):* `whole words: 3 slips, 1 missing · letters: 20 slips · pieces: 5 slips, all on the shelf`.
  - *Body paragraph 1:* Whole words would need a card for every word ever written, and new words would still stop the line. Letters work, but a twenty-letter word becomes twenty slips.
  - *Body paragraph 2:* Pieces sit between: common chunks stay whole, rare words come apart. The space rides on the front of the next piece, so `␣bread` and `bread` are two different cards. GPT-2 small keeps 50,257 of them.
  - *Check copy:* hand prompt `One slip is wrong for this tape. Tap it.`; body lead `The apprentice cut this order and wrote the slips down.`; slips `the` · `␣un` · `believ` · `able` · `bread`; reveal `That last slip is bread, but the tape reads ␣bread. The space rides on the piece, so the shelf keeps bread and ␣bread as two different cards.`
  - *Bridge at end of chapter (to 2.2):* Five slips, every one on the shelf. Now each needs a tag.
  - *Prose budget:* 87 words (intro 17 + hand line 7 + body 63); bridge excluded.

- **Check yourself:**
  - **Format:** Spot-the-bug — the apprentice's strip, a narrow taped paper strip pinned **below the tray** (full width at ≤480px). It reprints the same tape cut into five slips, but written with one slip wrong: `the` · `␣un` · `believ` · `able` · `bread`.
  - **Prompt (hand face):** `One slip is wrong for this tape. Tap it.` Body lead: `The apprentice cut this order and wrote the slips down.`
  - **Options:** the five slips are buttons in a row.
  - **Answer:** the last slip, `bread` (notch missing). If the learner taps `the`, `␣un`, `believ`, or `able`: that slip wobbles 2px and a pencil nudge appears: `That one matches the tape. Look for a slip where the space got lost.` No red X. Tapping `bread`: a green pencil circle and mint tick land on it, reveal prints: `That last slip is bread, but the tape reads ␣bread. The space rides on the piece, so the shelf keeps bread and ␣bread as two different cards.` Tapping another slip afterwards moves the note; the check is never locked.
  - **Keyboard / tap:** five native buttons in order; Enter/Space selects; nudge/reveal in the polite live region; the notch is drawn on every correct slip so the bug is visible, not colour-coded.

- **Numbers:** tape 22 characters incl. 2 notches, 20 letters, 3 words; canonical cut gaps {3, 6, 12, 16} → 5 slips; whole-word cut 3 slips (`␣unbelievable` missing); letter cut 20 slips; rack 10 cards; shelf 42 slips; GPT-2 small vocabulary 50,257. The canonical 5-slip cut is the only way to split the tape into rack cards at all (checked exhaustively over the rack's 10 cards), so "every slip on the shelf" always means the 5-slip cut; other cuts verified with Python: gaps {3, 16} → `the`, `␣unbelievable`, `␣bread`; gaps {3, 8} → `the`, `␣unbe`, `lievable␣bread`; gaps {4} → `the␣`, `unbelievable␣bread`.

- **Hand-drawn details:** (1) Green-handled scissors with a red pivot screw and two short pencil motion arcs behind the handles. (2) The pen-blue `␣` notch is a tiny three-sided box printed on the tape, the rack cards, and each slip's front edge; it is the chapter's recurring mark. (3) Paper offcut spirals and a few eraser crumbs sit at the board's lower-left corner. (4) The mint `order up` stamp is a double-ring circle with a tiny scissors silhouette inside.

- **Avoid:** No beads, no merge press, no BPE merge-count training — the shelf is given and cuts are matched to it, never learned by pair frequency. Do not attribute the toy pieces `␣un / believ / able` to GPT-2's real tokenizer; GPT-2 appears only as the verified 50,257 figure. Never draw a token without its notch when a space is present, and never use the phrase "the model understands words". Do not put the rack, board, or tray inside UI cards.

- **Implementation hints:** `Ch21Tokens.tsx`; `TAPE = "the␣unbelievable␣bread"`; `RACK = ["the","␣un","believ","able","␣bread","bread","␣giant","ing","␣toast","␣hammer"]`; full shelf set `SHELF` in `data.ts` (42 entries; only the displayed ones matter); pure helpers `cutAt(ticks)` → string[], `previewSlices(cursor, ticks)`, `judge(slips)` → `{ok, offShelf, firstOff}`; state `{cursor, ticks:Set<number>, cutDone, slips, stamped}`; cell width via CSS custom property `--b2-cell` (25 / 14 / 11px); preview tag in HTML for wrapping; rough.js seeds 210–219; `.b2-` prefix.

---

## 2.2 — IDs · "Every slip gets a number."

- **Intro (one line, shown under the title):** Each piece on the shelf has an address. The tag is a number you can look up, nothing more.

- **Why this, now:** Having pieces isn't enough; the machine needs a way to point at one. Showing numbers as shelf addresses blocks the two natural mistakes — reading the number as a size or as a meaning.

- **Main visual:** The order spike, the ledger, and the order line (vertical composition).
  - **608px:** A three-column layout on open paper, `132px | minmax(0,1fr) | 164px` with 12px gaps.
    - **Left — the order spike:** a vertical metal spike on a wooden foot holding the five untagged slips from 2.1, top to bottom: `the`, `␣un`, `believ`, `able`, `␣bread`. Each slip is a button-sized paper slip with a punched hole and its notch drawn on the front edge.
    - **Centre — the open ledger:** a tall standing ledger with two hand-ruled columns headed `ID` and `slip` (green column rules, slightly off-square, a coffee ring on the lower corner). Ten rows in the hand face: `1 a`, `3 able`, `5 ␣un`, `6 ␣giant`, `8 believ`, `12 ␣bread`, `19 ␣hammer`, `23 ␣bank`, `27 ␣toast`, `41 the`. A brass straight-edge pointer lies horizontally across the ledger and slides down the rows. Under the ledger foot a pencil note: `our shelf: 42 slips, 0–41 · GPT-2 small: 50,257 slips, 0–50,256`.
    - **Right — the order line:** a green twine stretched between two brass nails with five dotted empty slots; under it a pencil caption `tag each slip`. As slips are tagged they slide onto the line left-to-right in sentence order: `the` with tag `41`, `␣un` with `5`, `believ` with `8`, `able` with `3`, `␣bread` with `12`. Below the line, a torn ticket prints `[41, 5, 8, 3, 12]` when all five are hung, and a brass toggle switch plate labelled `sort by number` sits beneath with its lever down (off).
  - **Initial pose:** All five slips on the spike, untagged; pointer at the ledger's top margin; order line empty (five dotted slots); toggle disabled until at least two slips are tagged.
  - **All tagged pose:** Order line reads `the 41 · ␣un 5 · believ 8 · able 3 · ␣bread 12`; sentence strip beneath reads `the␣unbelievable␣bread`; mint pencil note on the ledger margin: `five numbers: one address per slip.` On `sort by number` ON: slips re-hang ascending (`able 3 · ␣un 5 · believ 8 · ␣bread 12 · the 41`); sentence strip beneath shows the slips with visible separators, `able | ␣un | believ | ␣bread | the`, with a red pencil note `sorted by address: no longer a sentence`.
  - **Arrow notes:** At the ledger rows `6 ␣giant` and `41 the`, a red bracket says `bigger number ≠ bigger thing`; pencil arrow from the rows to `address, not a size`; under the sorted strip, `no longer a sentence`.
  - **Motion (no-preference):** Tapping a slip: the slip lifts slightly, the brass pointer slides down the `slip` column to the matching row (200ms), the row gets a green pencil box, a manila tag with the number snaps onto the slip's string (90ms pop), and the slip slides to its slot on the order line (220ms). Sorting: slips hop to ascending slots with 60ms stagger. Under reduced motion: all states appear instantly with identical text.
  - **480px:** Spike slips become a horizontal row of five chips above the ledger; ledger full width; order line + sort toggle below.
  - **350px:** Same stacked order with a tighter ledger (rows 32px tall, hand text 19px); order line wraps to two lines of 3 + 2 slips; the check scrap moves below the sort toggle.
  - **280px:** Spike chips wrap 3 + 2 (each 44px tall); ledger rows 28px tall with 17px hand text; tags sit above each slip label on the order line; sort toggle and its sentence strip stack full-width; nothing scrolls sideways.

- **Interaction:**
  - **Initial state:** `tagged = []` (sentence order), `sorted = false`. Live: `Five slips on the spike. Tap a slip to look it up in the ledger.`
  - **Controls:** (1) **Five slip buttons** on the spike (shuffle-free DOM order: `the`, `␣un`, `believ`, `able`, `␣bread`); Enter/Space or tap tags the slip. Once tagged, its spike button becomes disabled/dimmed with the checkmark label `tagged`. (2) **`Sort by number` switch** — a button with `role="switch"` `aria-checked`; enabled when `tagged.length ≥ 2`; toggling reorders the order line and updates the sentence strip. (3) **`Start over`** pencil link: resets tags and sort.
  - **Transitions / exact feedback:**
    - Tagging `the`: pointer stops at row 41; tag `41` stamps; feedback: `the → 41. Tag 41.` Live same.
    - Tagging `␣un`: pointer stops at row 5; feedback: `␣un → 5. Short piece, small address — don't read anything into it.`
    - Tagging `believ`: `believ → 8. Tag 8.`
    - Tagging `able`: `able → 3. Tag 3.`
    - Tagging `␣bread`: `␣bread → 12. Tag 12. Five tags, one per slip. Five numbers: one address per slip.` Live adds: `Sort by number is now available.`
    - Sort ON: slips reorder; sentence strip shows `able | ␣un | believ | ␣bread | the`; note: `Sorted by address. Same five slips, no longer a sentence.` Live: `Sorted by address: able 3, space un 5, believ 8, space bread 12, the 41.`
    - Sort OFF: restores `the | ␣un | believ | able | ␣bread`; note: `Back in reading order: the unbelievable bread.` Live same.
    - `Start over`: clears tags, disables sort, resets feedback.
  - **Keyboard / tap fallback:** Native buttons, DOM order matches visual order (top-to-bottom on mobile); sort is a switch button operable with Enter/Space; no drag; pointer animation is decorative. Focus moves to the next untagged slip after a tag (or stays on the sort switch when the last slip is tagged), with focus ring visible.

- **Copy:**
  - *Intro (body):* Each piece on the shelf has an address. The tag is a number you can look up, nothing more.
  - *Hand line on the ledger top:* `Look up the slip. Stamp its tag.`
  - *Arrow notes / labels (hand face):* `address, not a size` · `bigger number ≠ bigger thing` · `tag each slip` · `sorted by address: no longer a sentence` · `sort by number` (switch plate).
  - *Small print note under the ledger foot (body face, pencil):* `our shelf: 42 slips, 0–41 · GPT-2 small: 50,257 slips, 0–50,256`.
  - *Body paragraph 1:* That is the whole job of a token ID: an address on the shelf. On our little shelf `the` is 41 and `␣giant` is 6. The bigger number belongs to the smaller word.
  - *Body paragraph 2:* IDs keep every piece distinct and nothing more. Sort an order by its IDs and the sentence falls apart, because addresses carry no meaning.
  - *Check copy:* hand prompt `Renumbered: ␣bread goes from 12 to 50,256.`; body prompt `Tap the slip whose row of numbers changes.`; options `the — 41 — +0.3, −0.1, +0.4, …` · `␣hammer — 19 — −0.6, −0.5, +0.1, …` · `␣bread — 12 → 50,256 — +0.7, +0.6, +0.2, …` · `none of them`; reveal `None. The row belongs to the piece; the number only says where to find it. A bigger address is just a different hook, not a bigger or better row.`
  - *Bridge at end of chapter (to 2.3):* Addresses point at something. Here is what they point at.
  - *Prose budget:* 83 words (intro 19 + hand line 7 + body 57); bridge excluded.

- **Check yourself:**
  - **Format:** Tap-the-slip trap — a torn ledger scrap taped at the **bottom-right of the ledger** (below the sort switch at ≤480px). It carries three slip rows and a torn corner option.
  - **Prompt:** Hand face `Renumbered: ␣bread goes from 12 to 50,256.` Body: `Tap the slip whose row of numbers changes.`
  - **Options (four buttons):** (1) `the` — ID 41 — row preview `+0.3, −0.1, +0.4, …`; (2) `␣hammer` — ID 19 — `−0.6, −0.5, +0.1, …`; (3) `␣bread` — ID 12 → 50,256 — `+0.7, +0.6, +0.2, …`; (4) a torn corner scrap lettered `none of them`.
  - **Answer:** `none of them`. Tapping any of the three slips wobbles it gently and prints the nudge: `A tag is an address. Renumbering the hook doesn't repaint the row hanging on it.` The slip stays selectable; tapping `none of them` draws a green pencil circle around the torn corner and reveals: `None. The row belongs to the piece; the number only says where to find it. A bigger address is just a different hook, not a bigger or better row.` Then the nudge line for wrong picks gains a second line: `The row's numbers are unchanged — only its shelf address moved.`
  - **Keyboard / tap:** Four native buttons in DOM order; selection marked by green circle + ✓ text, not colour alone; reveal announced in the live region; free to change choice.

- **Numbers:** Ledger rows and IDs exactly as in the shared table; tagged order IDs `[41, 5, 8, 3, 12]`; sorted IDs `[3, 5, 8, 12, 41]`; toy shelf 42 slips (0–41); GPT-2 small vocab 50,257 (0–50,256); check row previews reuse cells 1–3 of `␣bread` and `␣hammer` rows and a toy `the` row `[+0.3, −0.1, +0.4, …]`. Verified with Python.

- **Hand-drawn details:** (1) Green-ruled ledger columns drawn with a ruler, slightly off-square, plus a coffee ring on the lower corner and a pencil doodle of a tiny door marked `41` next to a big arrow. (2) Each tag is a small manila tag with a red-reinforced hole and a string loop; numbers are written in fat marker. (3) The brass pointer has a little brass knob and a shadow that falls across the active row. (4) The `sort by number` switch plate is a small brass rectangle with two screws and the lever drawn in green pencil when on.

- **Avoid:** No card catalog, pigeonholes, or numbered drawers (GPT-2 course prop); do not let the ledger feel like a wall of boxes. Do not say IDs are random; they are shelf addresses (assigned by the tokenizer, often in merge order, which we simply do not read meaning into). No bordered quiz panel; the scrap is torn paper on the page.

- **Implementation hints:** `Ch22Ids.tsx`; `LEDGER = [{id:1,piece:"a"}, …]` from `data.ts`; `TOKENS = ["the","␣un","believ","able","␣bread"]`; `idOf(piece)`; state `{tagged: string[], sorted: boolean}`; `ordered = sorted ? [...tagged].sort((a,b)=>idOf(a)-idOf(b)) : tagged`; pointer y = ledger row index for the looked-up piece; focus management after each tag; rough.js seeds 220–229; `.b2-` prefix.

---

## 2.3 — Vectors · "Every tag pulls out a row of numbers."

- **Intro (one line, shown under the title):** A tag is only a hook. Behind it hangs a row of numbers: the piece's coordinates in meaning space.

- **Why this, now:** IDs are addresses; now we open what sits behind the address. Two numbers from a row are enough to place a word on paper, and pulling different words' rows shows that some land close together — the fact the next chapter turns into a map.

- **Main visual:** The hanging tag, its pulled measuring tape, two brass dials, and a map corner (vertical left + control column right).
  - **608px:** Two columns on open paper, `minmax(0, 1.15fr) | minmax(0, 0.85fr)` with a 16px gap.
    - **Left — tag and tape:** A manila tag hangs from a brass hook on a green-painted rail: `␣bread` in the hand face, with `12` in the tag's corner. From the tag's reinforced hole a white paper measuring tape (tick marks along both edges, brass eyelet at the top) unrolls straight down, printed as **eight stacked cells** (≈40px each): each cell shows its index, the signed one-decimal number, and a small horizontal bar drawn left or right of a centre zero tick (bar length ∝ |value|; sign also printed as `+`/`−`). Cells chosen as `x` and `y` are boxed in green pencil with a small `x` / `y` tab on the tape edge. A torn clipping taped to the tape foot reads `GPT-2 small: 50,257 rows × 768 numbers`; a small pencil note beside the tape reads `two numbers of eight; the real row has 768`.
    - **Right — controls and map corner:** Top: three word tabs hanging from small nails: `␣bread 12`, `␣toast 27`, `␣hammer 19`; the active tab wears a green pencil ring. Middle: a small wooden plate carrying two brass rotary **dials**, each with eight tick marks around the rim, a green pointer tick, and a hand-lettered centre label `x` and `y`; readout beneath: `x = cell 1 (+0.7) · y = cell 2 (+0.6)` with a pencil sub-line `viewing 2 of 8 cells`. Bottom: a square **map corner** — pencil axes crossing at zero, dotted grid, range −1 to +1, arrows on both axes — holding brass pins for every visited word (`␣bread` brass, `␣toast` blue, `␣hammer` red), each with a tiny oval head, pencil shadow, and name label. Beneath the grid a live pencil distance note (appears once ≥2 words are visited): `␣bread ↔ ␣toast: 0.14 · ␣bread ↔ ␣hammer: 1.70`.
  - **Initial pose:** `word = ␣bread`, `xCell = 1`, `yCell = 2`, `visited = [␣bread]`; tape shows `␣bread`'s eight values; cells 1 and 2 boxed as `x` and `y`; one pin on the corner at (0.7, 0.6); no distance note yet. Tape caption: `one row: eight numbers on our toy shelf.`
  - **After visiting all three words:** Three pins on the corner; default dials show `␣bread` (0.7, 0.6) and `␣toast` (0.6, 0.7) almost touching, `␣hammer` (−0.6, −0.5) far off; note `␣toast ↔ ␣hammer: 1.70`; a short pencil line under the distance note: `close rows land close.`
  - **Motion (no-preference):** Switching word: tape curls up and re-prints (200ms); its pin drops in with a 240ms settle (no bounce over 400ms). Turning a dial: the green box slides to the new cell, pins glide to their new coordinates (250ms spring), the readout ticks. Under reduced motion, values, boxes and pins jump instantly; everything is printed as text.
  - **480px:** Stacks: tag + tape (tape cells in a 2×4 grid, full width), then word tabs in a row, then dials side-by-side, then map corner centred (max 300px), then the distance note.
  - **350px:** Tape 2×4 grid of 38px cells under the tag; word tabs three equal chips; dials row; map corner 280px square.
  - **280px:** Tape 4×2 grid of compact cells (22px tall, index + number + bar); word tabs wrap 2 + 1 as 44px buttons; each dial becomes a full-width row `x  [ − ]  cell 1  [ + ]` with 44px steppers; map corner 240px square; distance note stacks two lines.

- **Interaction:**
  - **Initial state:** `{word: "␣bread", xCell: 1, yCell: 2, visited: ["␣bread"]}`. Live: `␣bread row pulled. Cell 1 is plus 0.7, cell 2 is plus 0.6.`
  - **Controls:** (1) **Three word tabs** (`␣bread`, `␣toast`, `␣hammer`) as buttons with `aria-pressed` on the active one; Enter/Space or tap selects; switching adds the word to `visited` (visited persists so pins accumulate for comparison). (2) **`x` dial** — native `<input type="range" min="1" max="8" step="1">` styled with the brass knob in the dial (arrow keys change cell, Home/End jump to 1/8), plus 44px `−` / `+` stepper buttons for touch; `aria-label="x: choose a cell of the row"`, `aria-valuetext="cell 1, value plus 0.7"`. (3) **`y` dial** identical. **The dials never share a cell:** if a change would set `xCell === yCell`, the dial being moved skips to the next cell (8 wraps to 1), with the pencil note `x and y use two different cells`; the readout always shows two distinct cells (`x = cell 1 · y = cell 2`). No error state.
  - **Transitions / exact feedback:**
    - Select `␣toast`: tape values swap to `+0.6, +0.7, +0.3, −0.2, +0.4, +0.2, −0.3, +0.4`; pin drops at (0.6, 0.7); note appears: `␣bread ↔ ␣toast: 0.14 · ␣toast ↔ ␣hammer: 1.70`. Live: `␣toast row: cell 1 is plus 0.6, cell 2 is plus 0.7. It lands 0.14 from ␣bread.`
    - Select `␣hammer`: values `−0.6, −0.5, +0.1, +0.7, −0.4, +0.5, +0.2, −0.6`; pin at (−0.6, −0.5); note shows all three distances: `␣bread ↔ ␣toast: 0.14 · ␣bread ↔ ␣hammer: 1.70 · ␣toast ↔ ␣hammer: 1.70`. Live: `␣hammer row pulled. It lands 1.70 from ␣bread. Close rows land close; far rows land far.`
    - Turn either dial: chosen cells get `x`/`y` boxes; pins for all visited words move to `(row[xCell], row[yCell])` (the active word's tape shows which cells are in use); readout updates; distance note recomputes to 2 decimals. Live on `change` (not every input tick): e.g. `Cells 4 and 7: bread and toast are 0.14 apart; hammer is 1.03 from toast and 1.17 from bread.` A persistent pencil label under the distance note (always visible once ≥3 pins visited): `whichever two different cells you pick, ␣bread and ␣toast stay 0.14 apart; ␣hammer never gets closer than 0.36.`
  - **Keyboard / tap fallback:** Native buttons, native range inputs (keyboard arrows), steppers for touch; pins are also listed as text in the distance note; focus ring on dials is a dashed pen-blue ring around the dial face. No drag.

- **Copy:**
  - *Intro (body):* A tag is only a hook. Behind it hangs a row of numbers: the piece's coordinates in meaning space.
  - *Hand line near the tag:* `Pull the tag. Read the row.`
  - *Paper slip (hand face, pinned under the dials):* `row = shelf[12]` with pencil sub-note `ask for address 12, get its row`.
  - *Arrow notes / labels (hand face):* `tag 12 → its row` · `cell 1 → x · cell 2 → y` · `viewing 2 of 8 cells` · `two numbers of eight; the real row has 768` · `close rows land close` · clipping `GPT-2 small: 50,257 rows × 768 numbers` · `real GPT-2 small row: 768 numbers`.
  - *Body paragraph 1:* A tag stores nothing but an address, yet it leads to a full row: eight numbers on our toy shelf, 768 in GPT-2 small. Read two cells as a flat coordinate and the row becomes a dot.
  - *Body paragraph 2:* Notice where the dots land. `␣bread` and `␣toast` crowd together; `␣hammer` sits far off. Words used in similar places end up with similar numbers.
  - *Check copy:* hand prompt `Tap the two pins closest on a map.`; body `Each tag shows the first two numbers of its row.`; pins `A (0.2, −0.5)` · `B (0.7, 0.1)` · `C (0.3, −0.4)`; reveal `A and C: 0.14 apart. Close numbers, close neighbours.`
  - *Bridge at end of chapter (to 2.4):* One dot is a coincidence. A dozen dots start to look like a map.
  - *Prose budget:* 86 words (intro 19 + hand line 6 + body 61); bridge excluded.

- **Check yourself:**
  - **Format:** Click-the-pair — a small taped "loose pins" card placed at the **bottom-left, beneath the tape** (below the map corner at ≤480px). Three brass pins with tags.
  - **Prompt (hand face):** `Tap the two pins closest on a map.` Body: `Each tag shows the first two numbers of its row.`
  - **Options:** Pin A `(0.2, −0.5)` · Pin B `(0.7, 0.1)` · Pin C `(0.3, −0.4)` — each a toggle button with its numbers printed on the tag.
  - **Answer:** A and C (distance √0.02 ≈ 0.14; A–B ≈ 0.78; B–C ≈ 0.64). Selecting any two: if A + C, green twine wraps the pair, a mint knot lands, and the note reads `A and C: 0.14 apart. Close numbers, close neighbours.` Any other pair: nudge `Compare the numbers cell by cell. One pair nearly matches on both.` No lockout; selecting a third pin replaces the older selection (first-in, first-out).
  - **Keyboard / tap:** Three toggle buttons (`aria-pressed`); two selected at most; feedback in the live region; twine + text label mark the correct pair (not colour alone).

- **Numbers:** Rows as in shared table. Because `x ≠ y`, there are 28 distinct cell pairs (56 ordered pairs; distance is symmetric). Verified facts: `␣bread ↔ ␣toast` = 0.141 in every one of the 28 pairs (every cell differs by exactly 0.1); minimum distance from `␣hammer` to either across all 28 pairs = 0.361 (cells 3 & 6: toast–hammer; bread–hammer minimum 0.412, also cells 3 & 6), so `␣hammer` never gets closer than 0.36; default cells 1 & 2 → bread–toast 0.14, bread–hammer 1.70, toast–hammer 1.70; cells 4 & 7 → bread–toast 0.14, bread–hammer 1.17, toast–hammer 1.03. Check pins: AC = 0.141, AB = 0.781, BC = 0.640. GPT-2 small: 768 numbers per row, 50,257 rows, 50,257 × 768 = 38,597,376. All verified with Python. (For reference: if the two dials were allowed to share a cell, bread–hammer at cell 3 would sit 0.141 apart — hence the distinct-cell rule.)

- **Hand-drawn details:** (1) Green twine tag string through a brass reinforcement ring, with the tag hanging very slightly crooked. (2) Brass dials with eight hand-lettered ticks, a green pointer tick, and a knurled rim suggested by five short strokes. (3) Map-corner pins have oval heads with pencil shadows and tiny paper name flags planted beside them. (4) The clipping at the tape foot is taped on with two crossed strips of masking tape and printed in a typewriter-ish hand face.

- **Avoid:** Do not imply the dials change the row — say `viewing 2 of 8 cells`; the dials only choose which two numbers to look at. Don't claim the row "is" two-dimensional or that the map corner is the full embedding. Do not echo the GPT-2 course's card-catalog drawers or array-shape conveyor. No sliders that edit numbers here (numbers are fixed; only the view moves).

- **Implementation hints:** `Ch23Vectors.tsx`; `ROWS` from `data.ts`; state `{word, xCell, yCell, visited:Set<string>}`; helpers `row(word)`, `coord(word, cell) = row[cell-1]`, `fmtSigned(n)`, `dist(a,b)`; map corner projection `px = cx + x*scale`, `py = cy − y*scale` with scale = 0.42 × grid width and grid lines at −1, −0.5, 0, 0.5, 1; both dials are real range inputs; one helper `clampDistinct(axis, v)` implements the no-shared-cell skip (`v === other ? (v % 8) + 1 : v`) for range input and steppers alike; `aria-live` announcements only on `change`/word click; rough.js seeds 230–239; `.b2-` prefix.

---

## 2.4 — Map · "Words used alike pin near each other."

- **Intro (one line, shown under the title):** On the meaning map, distance is likeness. Words used in the same kinds of sentences huddle together, and sometimes a step repeats.

- **Why this, now:** 2.3 hinted that close rows belong to words used alike; the map scales that hint into a tool and adds direction as relationship — with an honest caveat that only some arrows line up.

- **Main visual:** The wall meaning map (full-width radial composition).
  - **608px:** A torn sheet of cream grid wrapping-paper taped to the wall with four masking-tape corners (landscape, 608×400). Top-left: hand-lettered title `the meaning map (a sketch)` with pencil sub-line `closer = used alike`. Faint 24px dot grid across the sheet; a pencil margin note reads `space notches hidden on the map`. Bottom-right: a small pencil axis mark and note `2 of the 768 directions, flattened`. Bottom-centre, in the open paper between the tools huddle and the right corner: a torn manila **loose-pin tray** taped onto the sheet holding three loose brass pins on tags: `puppy`, `butter`, `saw`, plus a separate red-thread **twin arrow** with a tiny tag on its tail reading `drag me` (with a pencil sub-line `place the pins first` until all three pins are placed).
  - **Pinned words (9), plain ink dots with brass pin heads and hand-written labels offset around them:** pets huddle upper-left: `cat` (−0.70, 0.35), `kitten` (−0.48, 0.55), `dog` (−0.35, 0.20); bakery huddle upper-right: `bread` (0.70, 0.60), `toast` (0.60, 0.70), `flour` (0.82, 0.46); tools huddle lower-left: `hammer` (−0.60, −0.50), `nail` (−0.72, −0.38), `brick` (−0.50, −0.68). No cluster is outlined or shaded — the huddles show only as dots sitting close, with wide empty paper between them.
  - **Red thread arrow:** from `cat` to `kitten`, drawn as a twisted red double-line with an arrowhead and the red pencil label `grown → young`.
  - **After placing pins:** each placed pin snaps to its target and two short green twine stitches tie it to its two nearest pinned neighbours, with a tiny hand-lettered caption beside the pin: puppy → `keeps company: dog, kitten`; butter → `keeps company: bread, toast`; saw → `keeps company: hammer, nail`.
  - **Twin arrow:** dragging its tail ring snaps it to the nearest pinned word; the arrow keeps the original length and angle (+0.22, +0.20). Tail on `dog` → tip lands on `puppy`, turns solid red, gets a mint tick and label `same step`. Tail on `bread` → dashed ghost arrow tip lands at (0.92, 0.80) — 0.13 from butter's target but on no pin — with the pencil note `the same step from bread lands on no pin`.
  - **Motion (no-preference):** pins follow pointer / keyboard ghost with a light spring; a correct drop drops 2px and stitches draw on (180ms stroke-dash); a miss shows a wobble and the pin slides back to the tray (220ms); twin arrow snaps with a 160ms spring. Under reduced motion, pins, stitches, arrows and notes appear instantly.
  - **480px:** Map becomes 480×470 portrait via the projection helper; loose-pin tray becomes a full-width strip directly under the map with three pins side by side and the twin arrow beside them.
  - **350px:** Map 350×520; title 22px; labels 14px with tiny leader ticks where dots crowd; tray pins wrap to two rows.
  - **280px:** Map 280×460; labels 13px; tray pins become three stacked 44px rows (`puppy — tap to pick up, then tap the map`); twin arrow becomes a select-then-tap-word control: tapping the arrow and then any pinned word sets its tail (a pencil label says `tap the arrow, then tap a word`).

- **Interaction:**
  - **Initial state:** 9 pinned words; `placed = {}`; `selected = null` (which loose pin or `"arrow"` is in hand); twin arrow locked (`locked = true` until all three pins are placed). Live: `Three loose pins in the tray. Pick up a pin and place it on the map.`
  - **Controls:**
    1. **Loose pins** (`puppy`, `butter`, `saw`) — each a draggable button. Pointer: press and drag a ghost pin across the map; release to drop. Keyboard: focus a pin, Space/Enter picks it up (selection ring), arrow keys move the ghost pin by 0.05 map units, Enter/Space drops it, Escape returns it to the tray. Tap fallback: tap a pin to pick it up, then tap anywhere on the map to drop it.
    2. **Twin arrow handle** (unlocks when all three pins are placed; until then its tag shows `place the pins first`): pointer drag the tail; keyboard: Tab to the arrow, arrows move the tail, Enter drops (tail snaps to nearest pinned word within 0.18); tap fallback: tap the arrow, then tap a pinned word to snap the tail there.
  - **Drop rules and exact feedback (`judgeDrop(word, x, y)`):** targets and radius `r = 0.30`: `puppy` → (−0.13, 0.40); `butter` → (0.84, 0.70); `saw` → (−0.82, −0.64).
    - Within 0.30 of own target: snap to target, draw two green stitches to the two nearest pinned neighbours (puppy → dog & kitten; butter → bread & toast; saw → hammer & nail), mark placed, feedback: `puppy` → `puppy keeps company with dog and kitten.`; `butter` → `butter joins bread and toast.`; `saw` → `saw joins hammer and nail.` Live same. These targets are ≥0.69 from every other cluster, so the radius can never snap into a wrong huddle.
    - Outside radius, if dropped nearer another huddle than its own target's huddle: targeted nudge, e.g. `A saw beside the bread? Tools sit lower-left — try nearer hammer.` / `Butter among the pets? Try nearer bread and toast.` / `A puppy by the hammers? Try nearer dog.` Pin slides back to the tray.
    - Outside radius and not near a huddle: general nudge: `butter isn't used like that. Try nearer its friends: bread, toast.` (friends substituted per word: puppy → `dog, kitten`; saw → `hammer, nail`). Pin returns to tray; nothing is lost or disabled.
    - After the third pin is placed: live `All pins placed. Now drag the twin arrow's tail onto a word.` Arrow's tag flips from `drag me` to `try me`.
    - Twin arrow dropped with tail snapping to word `w`: tip = `w + (0.22, 0.20)`. If tip lands within 0.03 of a pinned word (only `cat → kitten` and `dog → puppy`, both exact, 0.0): solid arrow + mint tick + label `same step`. Tail `dog` → tip on `puppy`: feedback `cat → kitten and dog → puppy point the same way: the same step. Some steps line up like this; plenty don't.` Tail `cat` → tip on `kitten`: `That's the arrow we started with. Try dog.` Any other tail (e.g. `bread` → tip (0.92, 0.80); `saw` → tip (−0.60, −0.44), 0.06 from hammer — near, not on): dashed ghost arrow, note `the same step from bread lands on no pin. Try a grown pet.` (word substituted). Arrow returns to the tray.
  - **Keyboard / tap fallback:** described above; every pin, target and note has a text equivalent; no information lives only in position or colour (labels, stitch lines plus captions, solid vs dashed arrow plus word labels).

- **Copy:**
  - *Intro (body):* On the meaning map, distance is likeness. Words used in the same kinds of sentences huddle together, and sometimes a step repeats.
  - *Hand line on the map corner:* `Pin the loose words. Then try the red arrow.`
  - *Arrow notes / labels (hand face):* `closer = used alike` · `grown → young` · `same step` · `drag me` · `place the pins first` · `the same step from bread lands on no pin` · pencil margin note `space notches hidden on the map` · `2 of the 768 directions, flattened`.
  - *Body paragraph 1:* Each dot is a word's row squashed onto two directions so we can see it. Words that keep the same company, like `bread` and `toast` or `hammer` and `nail`, land near each other.
  - *Body paragraph 2:* Sometimes a whole step repeats: `cat` to `kitten` matches `dog` to `puppy` in length and angle. On real maps some steps line up like this; plenty do not.
  - *Check copy:* hand prompt `Tie each word to its ring.`; body `Which neighbourhood does each new slip belong to?`; slips `jam` · `plank` · `pony`; rings `A` (bakery), `B` (tools), `C` (pets); reveal lines `jam sits by bread: sweet things you spread.` · `plank sits by hammer: things you build with.` · `pony sits by dog: animals people keep.`
  - *Bridge at end of chapter (to 2.5):* So far the map has no room for order. It gets one next.
  - *Prose budget:* 92 words (intro 22 + hand line 9 + body 61); bridge excluded.

- **Check yourself:**
  - **Format:** Matching thread — three loose slips and three chalk rings drawn at the **edges of the map sheet** (608px: slip strip along the lower-right margin, rings A/B/C chalked just outside the bakery, tools and pets huddles); at ≤480px the slips and rings sit in a row under the map.
  - **Prompt (hand face):** `Tie each word to its ring.` Body: `Which neighbourhood does each new slip belong to?`
  - **Options:** slips `jam`, `plank`, `pony` (buttons); rings A (beside bread/toast/flour), B (beside hammer/nail/brick), C (beside cat/dog/kitten/puppy) (buttons).
  - **Answer:** `jam → A`, `plank → B`, `pony → C`. Tap a slip (a green twine end appears on it, live `jam picked up. Now tap a ring.`), tap a ring: correct ties a green twine line with a knot and prints the reveal line for that pair; wrong ring sags the twine and springs it back with the nudge `plank among the pets? Ask which words share its sentences.` No lockout. All three tied → mint stamp `three threads, three neighbourhoods`. Tapping a tied slip unties it and returns the twine end.
  - **Keyboard / tap:** Slip and ring are native buttons; Tab reaches all six in DOM order (slips then rings); selection announced; ties visible as twine + word label (`jam — bakery`), not colour alone.

- **Numbers:** 12 map words with exact coordinates from shared data (world box x ∈ [−0.82, 0.84], y ∈ [−0.70, 0.70]); `puppy` = `dog` + (0.22, 0.20) = `kitten` − `cat` offset, arrow offset (+0.22, +0.20); drop radius 0.30; arrow snap radius 0.18; tip match 0.03 (cat→kitten and dog→puppy are exact 0.0; every other tail's tip is farther than 0.03 from any pin — the closest are saw's tip at 0.06 from hammer and bread's at 0.13 from butter — so no other tail counts as `same step`); keyboard step 0.05. Verified with Python: all three targets sit ≥ 0.69 from every other cluster (puppy 0.79, butter 1.29, saw 0.96); every map word's nearest neighbours are huddle-mates, and the two nearest pinned neighbours (the ones stitched and named in captions) are puppy → dog 0.30 & kitten 0.38 (then cat 0.57); butter → bread 0.17 & toast 0.24 (then flour 0.24); saw → hammer 0.26 & nail 0.28 (then brick 0.32); `bread` + offset = (0.92, 0.80), far from any pin. Clearly a toy sketch, not GPT-2 output.

- **Hand-drawn details:** (1) Torn grid paper with four masking-tape corners, one corner curling up with a pencil shadow. (2) Red thread arrows drawn as a twisted double line with a tail ring and a pin-prick hole; the twin arrow carries a tiny `drag me` tag. (3) Green stitches end in hand-tied knot dots and the company captions are written at a slight wander along the stitch. (4) A pencil scale bar styled as a baker's ruler in the bottom-right corner reads `nearer = more alike`, beside a tiny compass doodle drawn as a rolling pin.

- **Avoid:** Don't claim this 2D map is computed from GPT-2 weights or that every analogy works; keep the caveat line in the body copy. Use `cat/dog → kitten/puppy` rather than the overused king/queen example. Do not let true pins be dragged away (only loose slips move), and avoid the GPT-2 course's blueprint, lamps, or card drawers.

- **Implementation hints:** `Ch24Map.tsx`; `POINTS` and `LOOSE` from `data.ts`; `project(x, y, w, h)` maps world box x∈[−0.95, 1.0], y∈[−0.85, 0.90] into SVG pixels with 28px padding (aspect-correct: same scale on both axes using `min(w/1.95, h/1.75)`); state `{placed: Record<string, boolean>, selected: 'puppy'|'butter'|'saw'|'arrow'|null, arrowTail: string|null, ghost: {x,y}|null}`; pointer events on an SVG overlay with `getBoundingClientRect` inverse mapping; keyboard ghost movement in world units; helpers `judgeDrop`, `nearestCluster`, `judgeArrow`; rough.js seeds 240–249; `.b2-` prefix.

---

## 2.5 — Position · "Same slips, new order, new meaning."

- **Intro (one line, shown under the title):** Move the same slips into a new order and the sentence changes. Without a position signal, the model gets one bag of rows.

- **Why this, now:** Everything so far treats each piece on its own or on the map; shuffle the pieces and the sentence changes, yet an order-blind bag of rows would not notice. Position is the missing coordinate and the last thing added before a vector enters the transformer.

- **Main visual:** The order rail (horizontal band with slips hanging vertically).
  - **608px:** A brass ticket rail runs across the top of the scene with three spring clips hanging from it; each clip is a brass tag painted with a green numeral: `1`, `2`, `3`. Clipped under the clips are three paper slips (≈180px wide × 200px tall, gaps 16px): initially `dog`, `␣bites`, `␣man`. Each slip is drawn as a tall card: the word in big hand lettering at the top; a ruled line labelled `row` with three cells + `…` (`dog`: `+0.5  +0.1  −0.2 …`; `␣bites`: `+0.1  +0.3  +0.6 …`; `␣man`: `+0.2  +0.5  +0.1 …`); below it a dashed empty box labelled `clip ?` when stamps are off; when stamps are on, a green-ruled `+ stamp` line appears (`clip 1`: `+0.1  0.0  +0.2 …`; `clip 2`: `0.0  +0.1  0.0 …`; `clip 3`: `+0.2  0.0  +0.1 …`) and an `= sum` line (`+0.6  +0.1  0.0 …`, etc.). The clip number stays with the clip, never with the slip.
  - Below the rail: a long narrow reading strip in the hand face showing the sentence as text: `dog bites man` (updates with every swap); for `man bites dog` a tiny red dog-bite doodle (a dog head with tooth marks) appears at the right end, and a pencil note `same slips, new meaning` is underlined in marker-red.
  - Below-left: the **position-stamp switch** — a brass light-switch doodle with a small plate reading `position stamps`, states `off` / `on`. Below-right: a pencil bracket note that reads `stamps off: same bag of 3 rows — no order` when off and `stamps on: each clip leaves its mark` when on. A torn paper slip at the lower-left corner carries the pseudo-line `input = word row + clip stamp`.
  - **Initial pose:** slips `[dog, ␣bites, ␣man]` on clips 1–3; stamps off; reading strip `dog bites man`; per-slip strips show only the row line and the dashed `clip ?` box; bracket note as above; `Reset order` ghost link hidden until the order changes.
  - **Motion (no-preference):** Swapping slips: the two slips lift and arc to each other's clips (260ms spring); reading strip reprints. Flipping stamps on: green stamp pads thump onto each slip with 120ms stagger and stamp/sum lines slide in; flipping off: lines fold up. Under reduced motion: instant swap and instant strip appearance, same text.
  - **480px:** Rail keeps three slips side by side but narrower (≈140px each) and strips use 13px numerals; reading strip, switch and bracket note stack below; check tickets sit under the bracket note.
  - **350px:** On the rail, slips shrink to word-only cards (≈104px wide, 60px tall); all numbers drop into three full-width strip rows beneath the rail, one per clip: `clip 1 · dog   row +0.5 +0.1 −0.2  + stamp +0.1 0.0 +0.2  = +0.6 +0.1 0.0` (stamp/sum hidden when off).
  - **280px:** Word-only slips (≈84px wide) across the rail with 44px swap buttons beneath each (`◀` / `▶`); strip rows wrap to two lines each (`clip 1 · dog` / `row … + stamp … = …`); reading strip wraps; switch is a full-width 44px row.

- **Interaction:**
  - **Initial state:** `order = ["dog","␣bites","␣man"]` (indices into the three slips), `stampsOn = false`. Live: `Three slips on clips one, two, three. Swap them, or switch the position stamps on.`
  - **Controls:**
    1. **Slips on the rail** — each a draggable button. Pointer: drag a slip onto another clip → the two slips swap. Keyboard: focus a slip, Left/Right arrows swap it with its neighbour immediately; Enter/Space picks up (selection ring), Left/Right moves it, Enter drops, Escape cancels. Tap fallback: tap slip A (lifts, pencil ring), tap slip B → they swap; tapping A again cancels.
    2. **`Position stamps` switch** — a button with `role="switch"` `aria-checked`; Enter/Space or tap.
    3. **`Reset order`** pencil link (appears once the order differs from the default): restores `dog, ␣bites, ␣man`.
  - **State transitions / exact feedback:**
    - Swap with stamps OFF (e.g. tap `dog`, tap `␣man` → `[␣man, ␣bites, dog]`): slips trade clips; each slip's `clip ?` box stays dashed (clip numbers stay on the rail); reading strip becomes `man bites dog` + dog-bite doodle. Feedback: `Swapped. Same bag of three rows, different order — and with stamps off, nothing marks which slip came first.` Live same. For any other order the reading strip joins the words with spaces (`bites dog man`, etc.) and the swap note stays generic.
    - Switch stamps ON (default order): stamp and sum lines appear: clip 1 `dog`: row `+0.5 +0.1 −0.2` + stamp `+0.1 0.0 +0.2` = `+0.6 +0.1 0.0`; clip 2 `␣bites`: `+0.1 +0.3 +0.6` + `0.0 +0.1 0.0` = `+0.1 +0.4 +0.6`; clip 3 `␣man`: `+0.2 +0.5 +0.1` + `+0.2 0.0 +0.1` = `+0.4 +0.5 +0.2`. Feedback: `Stamped. Clip 1 always adds the same strip, so dog in first place and dog in third place stop looking alike.` Live same.
    - Switch stamps ON while order is `␣man, ␣bites, dog`: sums are clip 1 `␣man` = `+0.3 +0.5 +0.3`; clip 2 `␣bites` = `+0.1 +0.4 +0.6`; clip 3 `dog` = `+0.7 +0.1 −0.1`. Feedback: `New order, new sums: the stamps stayed on their clips and every word moved under a different strip.` Live: `Clip one man: plus 0.3, plus 0.5, plus 0.3. Clip two bites: plus 0.1, plus 0.4, plus 0.6. Clip three dog: plus 0.7, plus 0.1, minus 0.1.`
    - Swap with stamps ON: stamps remain attached to clips 1–3; words change strips; sums recompute cell by cell; feedback: `The stamps stayed put. The words changed seats, so every sum changed.`
    - Switch stamps OFF after swaps: stamp/sum lines fold away; rows stay with their slips; note returns to the bag line.
  - **Keyboard / tap fallback:** native buttons for slips and switch; keyboard swapping via arrows; 44px tap targets at 280px via `◀ ▶` buttons; all numbers printed as text so nothing depends on motion or colour.

- **Copy:**
  - *Intro (body):* Move the same slips into a new order and the sentence changes. Without a position signal, the model gets one bag of rows.
  - *Hand line above rail:* `Swap the slips, then flip the stamps on.`
  - *Paper slip (hand face, torn, lower-left):* `input = word row + clip stamp`.
  - *Arrow notes / labels (hand face):* `clip number = position` (arrow to the clip numerals) · `the same row, just moved` · `rows + stamps` · `position stamps` (switch plate) · `same slips, new meaning` · `stamps off: same bag of 3 rows — no order` · `stamps on: each clip leaves its mark` · foot note `GPT-2 small keeps 1,024 position stamps, 0–1,023`.
  - *Body paragraph 1:* Each clip owns a position: 1, 2, 3. On its own, a slip's row knows nothing about where it hangs. With stamps off, `dog bites man` and `man bites dog` hand the model the very same three rows.
  - *Body paragraph 2:* Switch the stamps on and every slip gains a small extra strip, one pattern per position, added number by number. Now the order survives.
  - *Check copy:* hand prompt `Which ticket is the twin?`; body `Stamps are off. Tap the order the model cannot tell apart from dog bites man.`; tickets `A · the dog bites the man` · `B · man bites dog` · `C · dog bites dog`; reveal `B. Same three slips — dog, ␣bites, ␣man — in a different order. With stamps off, the model receives the same bag of rows. A and C have different slips.`
  - *Bridge at end of chapter (to 2.6):* Order is settled. But one word in two sentences still needs a closer look.
  - *Prose budget:* 93 words (intro 23 + hand line 8 + body 62); bridge excluded.

- **Check yourself:**
  - **Format:** Spot-the-twin — three small order tickets tucked **under the reading strip** (below the bracket note at ≤480px), each a button with its sentence printed in the hand face.
  - **Prompt:** Hand face `Which ticket is the twin?` Body: `Stamps are off. Tap the order the model cannot tell apart from dog bites man.`
  - **Options:** A `the dog bites the man` · B `man bites dog` · C `dog bites dog`.
  - **Answer:** B. Tapping A: gentle wobble + nudge `Count the slips: five, not three — the and ␣the are extra pieces.` Tapping C: nudge `dog twice is a different bag. Look for the same three slips, reordered.` Tapping B: mint stamp `twin` lands on the ticket, green bracket draws around the three slips, reveal: `B. Same three slips — dog, ␣bites, ␣man — in a different order. With stamps off, the model receives the same bag of rows. A and C have different slips.` Choices stay open; trying another ticket moves the note and keeps the reveal text for reference.
  - **Keyboard / tap:** three native buttons; Enter/Space selects; feedback in the live region; correct ticket marked with stamp + `twin` label (not colour alone).

- **Numbers:** Rows, stamps and sums from shared data, verified with Python. Default order sums (first 3 cells shown, `…` for cells 4–8): `+0.6 +0.1 0.0`, `+0.1 +0.4 +0.6`, `+0.4 +0.5 +0.2`. Swapped `␣man ␣bites dog` sums: `+0.3 +0.5 +0.3`, `+0.1 +0.4 +0.6`, `+0.7 +0.1 −0.1`. Bag without stamps in both orders: `{ +0.5 +0.1 −0.2, +0.1 +0.3 +0.6, +0.2 +0.5 +0.1 }` (full 8-d rows in `data.ts`). GPT-2 small: 1,024 positions (0–1,023); position table 1,024 × 768 = 786,432 numbers. Verified with Python.

- **Hand-drawn details:** (1) Three spring clips drawn with coiled wire and green numerals on small brass tags; the clips are visually anchored to the rail so they never move when slips swap. (2) Stamp lines are green-ruled cells with a faint dot-grid texture, clearly the same shape as row cells. (3) A tiny red dog-bite doodle (dog head, three tooth marks) sits beside the reading strip only for `man bites dog`. (4) The brass switch has a small hand-lettered plate `position stamps` with `off` and `on` pencilled at the two lever positions.

- **Avoid:** Not numbered seat tickets or date-stamped rail cards (GPT-2 course prop) — positions are clip numbers on a shop order rail and additive number strips. Don't claim the model's attention output is identical in every detail; the precise claim is that the **input** is the same bag of rows with no order signal. Don't say positions carry meaning by themselves, and don't drag trigonometry into it — GPT-2 learns these strips as rows.

- **Implementation hints:** `Ch25Position.tsx`; `WORDS = {"dog", "␣bites", "␣man"}` and `STAMPS = [clip1, clip2, clip3]` from `data.ts`; `order` is an array of slip keys; `sumAt(i) = add(WORDS[order[i]], STAMPS[i])`; helpers `swap(order, i, j)`, `sentence(order)` strips the leading `␣` from each slip and joins with spaces (`[dog, ␣bites, ␣man]` → `dog bites man`); state `{order, stampsOn, picked: number|null}`; drag with pointer events on the slips plus keyboard/tap swap; `aria-live` for every state change; rough.js seeds 250–259; `.b2-` prefix.

---

## 2.6 — Senses · "Neighbours cut a word's coat."

- **Intro (one line, shown under the title):** A row on the shelf holds still. In a sentence, neighbours mix their rows into a word's, so `␣bank` wears one coat beside `␣river` and another beside `␣savings`.

- **Why this, now:** Up to here each word owned one fixed row, yet `bank` needs two meanings and a static row cannot supply them. This chapter is the door into attention: the vector handed on to later layers is coloured by the company a word keeps.

- **Main visual:** Two order tickets under the counter lens, with a shelf-row card, a coat rack and a brass lever (stacked two-row composition).
  - **608px:** Two columns on open paper, `minmax(0, 1fr) | 196px` with a 16px gap.
    - **Left — the two tickets:** Two paper order tickets hang from a short green twine line with two brass clips, stacked vertically and tilted in opposite directions by ~1°. **Ticket A (top):** four joined cells `a | ␣river | ␣bank | ␣floods`; the third cell `␣bank` is boxed in green pencil. A brass **reading lens** (ring with green-tinted glass highlight and wooden handle) rests over `␣bank`; wavy pen-blue pencil **wash rays** fan from `␣river` and `␣floods` onto `␣bank`; under the ticket a pen-blue tag reads `water-side coat` and a pencil company line reads `company: river, floods`. **Ticket B (bottom):** `a | ␣savings | ␣bank | ␣lends` — `␣bank` is again the third cell. When A is active, B is drawn in lighter pencil with its lower-right corner folded up, still fully readable; when B becomes active, the lens slides to B's `␣bank`, the ink weights swap, wash rays turn highlight-yellow, the tag reads `money-side coat`, and the company line reads `company: savings, lends`.
    - **Right — inspector column:** Pinned with a brass tack at the top: the **shelf row card** for `␣bank` (ID 23), pencil-inked, fixed: an 8-cell 4×2 grid `+0.10  0.00  −0.20  +0.20 / +0.30  −0.10  0.00  +0.20`, labelled `shelf row — never moves`. Under it, the **coat strips**: two stacked 4×2 grids labelled `river-bank coat` (blue bracket) and `bank-loan coat` (yellow bracket); cells that differ from the shelf row (more than 0.004) get a small green underline so the change is visible without colour. Under the strips: a pencil readout `gap between the coats: 3.80` and a small label `shelf row + neighbours' mix`. The active ticket's coat strip is inked solid; the other sits in softer pencil but stays live and legible.
    - **Bottom-left — the lever:** A brass lever mounted on a curved quadrant with five notches marked `0`, `25`, `50`, `75`, `100%`; a small plate reads `neighbours' say`. Default at `100%`. A small pencil print note beside it (body face, not hand): `toy lever: mixes in half of each neighbour's row. Real models do this with attention, layer after layer.`
  - **Initial pose:** Ticket A active, lever at 100%. Shelf row `+0.10 0.00 −0.20 +0.20 / +0.30 −0.10 0.00 +0.20`; river-bank coat `+0.60 +0.50 −0.10 −0.10 / +0.40 +0.40 −0.20 +0.30`; bank-loan coat `−0.40 +0.50 −0.40 +0.70 / +0.40 −0.60 +0.30 +0.10`; gap `3.80`; wash rays full strength; company line `company: river, floods`.
  - **At lever 0%:** wash rays vanish, both coat strips show the shelf row cell for cell, no green underlines, gap `0.00`, and a pencil print note (body face) appears across the coat rack: `0%: both banks wear the plain shelf row. One row, two senses — no way to tell them apart.`
  - **At 25 / 50 / 75%:** coat values update to two decimals (see Numbers), gap reads `0.95` / `1.90` / `2.85`, wash-ray opacity scales with the lever, and the note changes to `25%: the coats start to part.` / `50%: half the mix.` / `75%: nearly full coats.` Live announcements are made on slider release (`change`), not on every `input` step while dragging, to keep screen readers usable; the visual numbers still update live.
  - **Motion (no-preference):** Flipping tickets: the active ticket squares up, the lens slides to the other ticket's `␣bank` (220ms), wash rays redraw (180ms stroke-dash), ink weights swap. Dragging the lever: knob follows the notch, rays fade in/out with the value, coat digits update directly. Under reduced motion: tickets swap instantly, rays appear/disappear, all numbers identical.
  - **350px:** Single column: Ticket A, Ticket B (both readable, active one inked), then inspector strips: shelf row card full width, the two coat strips side by side in two columns (each 4×2 grid), gap readout, lever as a full-width 44px-tall range with five notch labels underneath.
  - **280px:** Tickets use 11px hand cells in a single row each (they fit: `a ␣savings ␣bank ␣lends` ≈ 200px); inspector strips stack one per row; coat numbers use 12px tabular numerals; lever full width with `0` and `100%` labels at the ends and current % above the thumb; toy-recipe note wraps beneath.

- **Interaction:**
  - **Initial state:** `ticket = "A"`, `say = 100`. Live: `Ticket A: a river bank floods. Neighbours' say is 100 percent. The river-bank coat is plus 0.60, plus 0.50, minus 0.10, minus 0.10, plus 0.40, plus 0.40, minus 0.20, plus 0.30.`
  - **Controls:**
    1. **Two ticket buttons** (each ticket is a `<button>` with `aria-pressed`; Enter/Space or tap flips; Left/Right arrow keys on the ticket group also flip). The active ticket is the one under the lens.
    2. **`Neighbours' say` lever** — a native `<input type="range" min="0" max="100" step="25" value="100">` styled as the brass lever; arrow keys move one notch (25), Home/End go to 0/100; `aria-valuetext="100 percent"`; touch drag is native on the 44px-tall track; tick labels `0 25 50 75 100%` are printed under the track.
  - **Transitions / exact feedback:**
    - Flip to B (any lever value): lens moves to B's `␣bank`; wash rays turn highlight-yellow from `␣savings` and `␣lends`; coat strips highlight switches to `bank-loan coat`; feedback: `Ticket B: a savings bank lends. Its ␣bank wears the money-side coat.` Live: `Ticket B active. Neighbours' say 100 percent. Bank-loan coat: minus 0.40, plus 0.50, minus 0.40, plus 0.70, plus 0.40, minus 0.60, plus 0.30, plus 0.10.`
    - Lever to 0: both coats equal shelf row; rays disappear; note `0%: both banks wear the plain shelf row. One row, two senses — no way to tell them apart.`; gap `0.00`. Live: `Neighbours' say 0 percent. Both coats equal the shelf row. The coats are identical.`
    - Lever to 25 / 50 / 75: coats and gap update per the table; note lines as above; live on release: `Neighbours' say 50 percent. River-bank coat plus 0.35, plus 0.25, minus 0.15, plus 0.05, plus 0.35, plus 0.15, minus 0.10, plus 0.25. Gap between the coats 1.90.` (values substituted from the table).
    - Lever to 100: coats return to initial values; gap `3.80`; feedback: `Full mix. On the shelf they share one row; in a sentence their coats part.` Live same + coat values.
    - Flipping at 0%: tickets change, lens and company lines change, but both coat strips stay equal to the shelf row; note stays the 0% line, plus half-line `flip the ticket: same coat, because neighbours have no say at 0%.`
  - **Keyboard / tap fallback:** Native buttons and native range input; no drag-only control; every number and label is text; focus rings dashed pen-blue; wash rays are decorative (`aria-hidden="true"`) because the coat strips and notes carry the full meaning.

- **Copy:**
  - *Intro (body):* A row on the shelf holds still. In a sentence, neighbours mix their rows into a word's, so `␣bank` wears one coat beside `␣river` and another beside `␣savings`.
  - *Hand line above the tickets:* `Flip the ticket. Watch the coat change.`
  - *Paper slip (hand face, pinned under the lever):* `coat = shelf row + mix × neighbours`.
  - *Arrow notes / labels (hand face):* `shelf row — never moves` · `water-side coat` · `money-side coat` · `company: river, floods` · `company: savings, lends` · `neighbours' say` · `gap between the coats: 3.80` · `shelf row + neighbours' mix` · the lever notes `25%: the coats start to part.` · `50%: half the mix.` · `75%: nearly full coats.` · `100%: full mix`.
  - *Pencil print notes (body face, not hand):* `0%: both banks wear the plain shelf row. One row, two senses — no way to tell them apart.` · `toy lever: mixes in half of each neighbour's row. Real models do this with attention, layer after layer.`
  - *Body paragraph 1:* On the shelf, `␣bank` has one row. In a sentence its neighbours lend it their numbers, so the vector passed on to the next layer leans toward the water or toward the lender.
  - *Body paragraph 2:* That is the door into attention: neighbours decide how much of their row to mix in. Book 01 showed the mixing; now you see why it matters.
  - *Check copy:* hand prompt `Two tickets, one ␣bank. Does its shelf row change?`; options `changes` · `stays the same`; reveal `Stays the same. The shelf row never moves. What changes is the coat it hands on after attention: neighbours mix their rows in.`
  - *Bridge at end of chapter (to 2.7):* You have every piece of the front half. Let's tie them together.
  - *Prose budget:* 95 words (intro 28 + hand line 7 + body 60); bridge excluded.

- **Check yourself:**
  - **Format:** Margin prediction — a taped-corner pencil note tucked into the **left margin** at 608px (below the tickets at ≤480px). The note's lower-right corner is taped down as a liftable flap.
  - **Prompt (hand face on the note):** `Two tickets, one ␣bank. Does its shelf row change?`
  - **Options:** two pencil check-box buttons: `changes` · `stays the same`.
  - **Answer:** `stays the same`. Choosing either option lifts the taped corner (180ms rotate; instant under reduced motion) and shows the reveal: `Stays the same. The shelf row never moves. What changes is the coat it hands on after attention: neighbours mix their rows in.` If the learner chose `changes`, the reveal carries an extra first line: `Look at the card labelled "never moves" — that is the shelf row. You spotted the coat changing, which is the next layer's work.` If they chose `stays the same`, a mint tick and `exactly` pencil note appear. Both options remain clickable; switching options swaps the targeted line.
  - **Keyboard / tap:** two buttons with `aria-pressed`; the corner is an `aria-expanded` region toggled by choosing; reveal in the polite live region.

- **Numbers:** All coat values, gaps and notes from the shared data table, verified with Python:
  - Shelf `␣bank`: `+0.1, 0.0, −0.2, +0.2, +0.3, −0.1, 0.0, +0.2`.
  - At 0%: both coats = shelf row; gap 0.00.
  - At 25%: A `+0.23, +0.12, −0.18, +0.12, +0.33, +0.02, −0.05, +0.23`; B `−0.02, +0.12, −0.25, +0.33, +0.33, −0.23, +0.07, +0.18`; gap 0.95.
  - At 50%: A `+0.35, +0.25, −0.15, +0.05, +0.35, +0.15, −0.10, +0.25`; B `−0.15, +0.25, −0.30, +0.45, +0.35, −0.35, +0.15, +0.15`; gap 1.90.
  - At 75%: A `+0.47, +0.38, −0.12, −0.02, +0.38, +0.28, −0.15, +0.28`; B `−0.28, +0.38, −0.35, +0.57, +0.38, −0.47, +0.22, +0.12`; gap 2.85.
  - At 100%: A `+0.60, +0.50, −0.10, −0.10, +0.40, +0.40, −0.20, +0.30`; B `−0.40, +0.50, −0.40, +0.70, +0.40, −0.60, +0.30, +0.10`; gap 3.80.
  - Display formatting: always two decimals on coat strips. Coats and gaps are **precomputed literal tables** in `data.ts` (the ten rows above, generated once with Python from `SHELF_BANK` and literal `WASH_A` / `WASH_B` and Python's banker's rounding); do not recompute and round at runtime, because JS `Math.round` rounds half-values differently (`0.125` → 0.13 vs 0.12) and the displayed strips would drift from the blueprint. Gap per notch: `0.00 / 0.95 / 1.90 / 2.85 / 3.80` (equals `say × 3.80`). `fmt2(v)` may defensively normalise `−0.00` → `0.00`.
  - Sentences: `a ␣river ␣bank ␣floods` and `a ␣savings ␣bank ␣lends`, with `␣bank` at position 3 in both. GPT-2 small: 12 blocks, 768 numbers per vector (from `design/gpt2/BRIEF.md`).

- **Hand-drawn details:** (1) The reading lens is a brass ring with a green-tinted glass crescent highlight and a short wooden handle wrapped in twine; its shadow falls across the slips. (2) Wash rays are wavy coloured-pencil strokes with arrowheads (pen-blue from `␣river`/`␣floods`, highlight-yellow from `␣savings`/`␣lends`) that shorten as the lever drops. (3) Coat strips are hand-ruled 4×2 grids; any cell that moved off the shelf value earns a small green pencil underline, so the change reads without colour. (4) The lever sits in a curved brass quadrant with five notches and a tiny plate `neighbours' say`; the thumb is a round brass knob with a pencil highlight.

- **Avoid:** Don't say the embedding lookup itself is contextual — the input to the first block is shelf row + position stamp; attention layers then produce context-shaped vectors. Call the lever a toy stand-in, never "how attention works"; no attention weights or score math (Book 01 and Book 03 own that); no "the model understands bank"; do not let the check look like a bordered quiz panel.

- **Implementation hints:** `Ch26Senses.tsx`; from `data.ts`: `SHELF_BANK`, `NEIGH = {river, floods, savings, lends}`, `WASH_A`, `WASH_B`, precomputed `COATS = {A: {0: [...], 25: [...], 50: [...], 75: [...], 100: [...]}, B: {...}}` and `GAPS = {0: "0.00", 25: "0.95", 50: "1.90", 75: "2.85", 100: "3.80"}` (literal values exactly as in Numbers; no runtime rounding); state `{ticket: "A"|"B", say: 100}`; format helper `fmt2(v)` handles `−0.00` → `0.00`; range input + ticket buttons; underlines computed as `Math.abs(COATS[ticket][say][i] − SHELF_BANK[i]) > 0.004`; wash-ray opacity = `say/100`; `aria-live` on ticket flip and slider `change`; rough.js seeds 260–269; `.b2-` prefix.

---

## 2.7 — Build it · "Tie the front half together."

- **Intro (one line, shown under the title):** Five stations turn raw text into context-shaped vectors. Lay them out in order and tie the twine.

- **Why this, now:** Each earlier chapter added one station; assembling them in order tests whether the learner knows what hands what to what — and produces the keep card they carry into Book 03.

- **Main visual:** The wrapping-paper fold-out (winding path).
  - **608px:** A long sheet of butcher wrapping paper unrolls down the page in a loose S-curve, taped at the corners (rough-drawn torn edges, faint dot grid). At the top-left, a green twine **spool** hangs on a brass nail, its loose end pinned to an eyelet labelled `text`. Five **station cards** sit scattered along and around the S-path in shuffled positions (clockwise from top-right: `Look up`, `Tag`, `Wash`, `Cut`, `Stamp`), each card an ink-stamped rectangle with a small hand-drawn icon echoing its chapter, a title, a one-line output, and a brass eyelet in its corner:
    - `Cut` — scissors over tape — `tape → 5 slips` — output `tokens: the · ␣un · believ · able · ␣bread`
    - `Tag` — price-tag gun / ledger line — `slips → 41 5 8 3 12` — output `IDs: 41 · 5 · 8 · 3 · 12`
    - `Look up` — hanging tag pulling a numeric tape — `tags → rows of numbers` — output `rows: 5 strips of numbers`
    - `Stamp` — three numbered clips — `rows + clip numbers` — output `+ position: 5 sums`
    - `Wash` — lens and green wash rays — `neighbours mixed in` — output `contextual: 5 coats, shaped by neighbours`
    At the bottom of the sheet a long narrow **output strip** prints the running chain (two lines max): starts `text: the␣unbelievable␣bread`; each correct tie appends `→ tokens: …`, `→ IDs: …`, `→ rows: 5 strips`, `→ + position: 5 sums`, `→ contextual: 5 coats`. A small step counter beside the spool reads `station 0 of 5`.
    At the bottom-right, half-tucked under the sheet's edge, sits the manila **keep card** (see Check yourself), peeking out with its two smudged blanks visible; when the fifth station is tied it slides out fully and a mint double-ring stamp `front half tied` thumps onto the sheet beside the spool.
  - **Initial pose:** 0 of 5 stations tied; twine only from the spool to the `text` eyelet; no station eyelet connected; output strip shows the raw tape; keep card peeking (tappable to pull out at any time).
  - **Motion (no-preference):** Correct tie: a green twine segment zips along a Bezier from the previous eyelet to the chosen station's eyelet (200ms stroke-dash), ties a small bow-knot, the card straightens 1° and gets a green pencil ring around its eyelet, and a new chip prints on the output strip (90ms). Wrong tie: twine shoots halfway toward the tapped card, sags into a catenary droop, and snaps back (160ms) while a pencil nudge appears beside the last tied eyelet (stays until the next tap). Final tie: all five bows pulse once, the mint stamp lands, and the keep card slides out (260ms). Under reduced motion: twine segments, output chips, nudges, stamp and keep card appear instantly.
  - **480px:** Sheet becomes a single column; station cards stack in the same shuffled order (`Look up`, `Tag`, `Wash`, `Cut`, `Stamp`); the twine runs as a vertical green line down the left gutter from the spool, with knots at tied cards; output strip sits under the cards; keep card full width below.
  - **350px:** Same column; each card is a compact two-line row (icon 36px, title + output line); twine gutter 18px; step counter beside the spool; output strip wraps to three lines.
  - **280px:** Cards become 44px-min rows (icon 28px, title, one-line output at 13px hand face); twine is a 3px green line with knot dots lining the left edge; the S-curve, paper edges and tape corners simplify to a single torn-paper column; keep card full width; no horizontal scroll.

- **Interaction:**
  - **Initial state:** `step = 0`; `tied = []`; visual card order shuffled `["lookup", "tag", "wash", "cut", "stamp"]`; correct order `["cut", "tag", "lookup", "stamp", "wash"]`. Live: `Twine starts at the text. Tap the next station in the front half.`
  - **Controls:** **Five station-card buttons** (Enter/Space or tap). Tied cards get a green bow knot, a small `tied` stamp, and `aria-disabled="true"` (still focusable; tapping a tied card gives the relevant nudge rather than doing nothing silently). Last tied card carries `aria-current="step"`. Once all five are tied, tapping any card (or the spool) simply repeats the full-chain completion line in the live region. **`Untie all`** pencil link (shown once `step > 0`) is the only reset: it clears twine, output strip and step counter; keep-card blanks stay as filled (the card is separate). The twine drawing is decorative (`aria-hidden`), while the output strip and step counter are real text.
  - **Correct ties and exact feedback:**
    - Step 0 → tap `Cut`: twine ties to `Cut`; output appends `→ tokens: the · ␣un · believ · able · ␣bread`; feedback `Cut first: 5 tokens, all on the shelf.`
    - Step 1 → tap `Tag`: appends `→ IDs: 41 · 5 · 8 · 3 · 12`; feedback `Tag: every token gets its shelf address.`
    - Step 2 → tap `Look up`: appends `→ rows: 5 strips of numbers`; feedback `Look up: each address pulls a row.`
    - Step 3 → tap `Stamp`: appends `→ + position: 5 sums`; feedback `Stamp: each row gets its clip number, added on.`
    - Step 4 → tap `Wash`: appends `→ contextual: 5 coats, shaped by neighbours`; mint stamp `front half tied`; keep card slides out; feedback `Front half tied: text, tokens, IDs, rows plus position, contextual vectors.` Live repeats the full chain.
  - **Wrong-tie nudges (exact strings; nudge prints beside the last tied eyelet and is announced):**

    | Expected next | Tapped | Pencil nudge |
    | --- | --- | --- |
    | Cut | Tag | `Nothing to tag yet. The scissors go first.` |
    | Cut | Look up | `No address to look up yet. Cut the tape into slips first.` |
    | Cut | Stamp | `A clip stamp needs a row. Cut the tape first.` |
    | Cut | Wash | `No slips to shade yet. Cut the tape first.` |
    | Tag | Cut | `That hand is done. What does each slip need next?` |
    | Tag | Look up | `Lookups need addresses. Tag each slip first.` |
    | Tag | Stamp | `A clip stamp needs a row, and rows need addresses. Tag first.` |
    | Tag | Wash | `Too soon for coats. Tag the slips first.` |
    | Look up | Cut | `Already cut. Each tag points somewhere — follow it.` |
    | Look up | Tag | `Already tagged. Pull the rows behind the tags.` |
    | Look up | Stamp | `Stamping comes after the rows exist. Look up the tags next.` |
    | Look up | Wash | `Not yet. First pull each tag's row of numbers.` |
    | Stamp | Cut | `That hand is done. Give the five rows their clip numbers.` |
    | Stamp | Tag | `That hand is done. Give the five rows their clip numbers.` |
    | Stamp | Look up | `That hand is done. Give the five rows their clip numbers.` |
    | Stamp | Wash | `Before neighbours mix in, each slip needs its clip number — otherwise order is lost.` |
    | Wash | Cut | `One hand left: mix in the neighbours' rows.` |
    | Wash | Tag | `One hand left: mix in the neighbours' rows.` |
    | Wash | Look up | `One hand left: mix in the neighbours' rows.` |
    | Wash | Stamp | `Stamps are on. One hand left: mix in the neighbours' rows.` |

    (Visual shuffle order and nudge table are keyed by card id, not by DOM position, so the same table works at every breakpoint.)
  - **Keyboard / tap fallback:** All five cards are native buttons in DOM order (the shuffled visual order), fully keyboard operable; tapping a tied card produces the "already done" nudge for its step; `Untie all` is a button-style link. No drag required.

- **Copy:**
  - *Intro (body):* Five stations turn raw text into context-shaped vectors. Lay them out in order and tie the twine.
  - *Hand line on the sheet:* `Start at the spool. Tap the next station.`
  - *Paper slip (hand face, clipped under the spool):* `text → tokens → IDs → rows + position → contextual vectors`.
  - *Arrow notes / labels (hand face):* `one loop of twine = the front half` · `five stations, one order` · `keep the card for Book 03` · station card labels and output lines exactly as in Main visual · counter `station 0 of 5` · stamp `front half tied`.
  - *Body paragraph 1:* Every station hands something to the next. Text becomes slips, slips become addresses, addresses pull rows, clips stamp positions, and neighbours mix in to make each row's coat.
  - *Body paragraph 2:* When the twine is tied, the machine has what Book 03's blocks expect: one contextual vector per token, in order.
  - *Check copy:* hand prompt `Two smudges. Stamp the missing words.`; card text `THE FRONT HALF` · `text → [ 1 ] → IDs → rows + [ 2 ] → contextual rows` · foot `Field Notes · Book 02 · keep for Book 03`; stamps `tokens` · `positions` · `pins`; reveal (filled card) `text → tokens → IDs → rows + positions → contextual rows` + mint corner stamp `kept`.
  - *Bridge at end of chapter (to Book 03):* Next book: attention and the transformer block put these coated rows to work.
  - *Prose budget:* 73 words (intro 17 + hand line 8 + body 48); bridge excluded.

- **Check yourself:**
  - **Format:** Fill-in-the-blank stamps on the **keep card** — a slightly tea-stained manila "Field Card" with a punched hole and green twine loop, peeking out at the sheet's **bottom-right** from the start (tap it to pull it out early) and sliding out fully when the twine is tied; at ≤480px it sits full-width under the output strip. Three loose rubber stamps rest on the paper beside it: `tokens`, `positions`, `pins`.
  - **Prompt (hand face on card):** `Two smudges. Stamp the missing words.`
  - **Card blanks:** `[ 1 ]` between `text →` and `→ IDs`; `[ 2 ]` between `rows +` and `→ contextual rows`.
  - **Answer:** blank 1 = `tokens`; blank 2 = `positions`.
  - **Interaction:** Tap a blank to make it "wet" (green pencil box + live `Blank 1 ready. Pick a stamp.`), then tap one of the three stamps to press it in (Enter/Space works; drag is optional, never required). Wrong stamp: the ink wobbles into a smudge, the stamp pops back into place, and a nudge prints beside the card — blank 1 with `positions`: `IDs need pieces to number, not positions. What falls out of the scissors?`; blank 1 with `pins`: `Pins live on the map. What falls out of the scissors?`; blank 2 with `tokens`: `Tokens are counted already. What did the clips add to every row?`; blank 2 with `pins`: `Pins live on the map. What did the clips add to every row?` Right stamp: green ✓ over the blank, live `Blank 1 stamped: tokens.` When both are right: a mint corner stamp `kept` lands on the card and the live region reads the full chain: `Card complete: text, tokens, IDs, rows plus positions, contextual rows.` A small `Smudge again` link clears both blanks and the `kept` stamp. If the learner taps a stamp before choosing a blank, the first unfilled blank is selected automatically.
  - **Keyboard / tap:** blanks are buttons (`aria-pressed` for the wet one); stamps are buttons; live announcements for blank selection, stamp result, nudge, and completion; correct state marked by ✓ + filled word + `kept` stamp (not colour alone).

- **Numbers:** Pipeline outputs from shared data: `the␣unbelievable␣bread` → 5 tokens → IDs `41 · 5 · 8 · 3 · 12` → 5 rows of 8 toy numbers (768 real numbers in GPT-2 small) → +5 position stamps → 5 contextual rows; GPT-2 small has 12 transformer blocks after this front half, 768 numbers per vector. All consistent with 2.0–2.6; verified with Python. No new numbers introduced.

- **Hand-drawn details:** (1) The green twine spool at the top-left has a loose end pinned by a brass tack and a few coils drawn in looped pencil outline. (2) Each station card is an ink-stamp rectangle (uneven double border) with a tiny icon echoing its chapter: green scissors for Cut, a tag gun for Tag, a hanging tag with a tape for Look up, three numbered clips for Stamp, a lens with wash rays for Wash. (3) The keep card is manila with a punched hole, a tea-ring corner, and a green twine loop threaded through the hole. (4) The mint stamp `front half tied` (and `kept` on the card) are double-ring stamps landing off-centre and slightly rotated, like a real hand stamp.

- **Avoid:** Do not turn the final interaction into Book 01's pipeline tile drag or a code walker; the twine-tap order and the keep-card stamp check are deliberately different. Introduce no new concepts (no layers, logits, softmax, attention weights); stop at contextual vectors. No bordered quiz panels — the keep card is a paper prop set into the page.

- **Implementation hints:** `Ch27Build.tsx`; from `data.ts`: `ORDER = ["cut","tag","lookup","stamp","wash"]`, `SHUFFLED = ["lookup","tag","wash","cut","stamp"]`, `CHAIN_CHIPS` (strings per step), `NUDGES[expected][tapped]`; state `{step, nudges: string|null, blank: "one"|"two"|null, filled: {one: string|null, two: string|null}, cardOpen: boolean}`; pure `tryTie(cardId)` → `{ok, nudge?}`; `untieAll()` resets twine state only; twine segments computed from SVG eyelet coordinates for `[textEyelet, ...tiedEyelets]` with quadratic Bezier sag amplitude for the wrong-tie animation; keep-card slide via transform/opacity gated by `useReducedMotion()`; rough.js seeds 270–279; `.b2-` prefix.
