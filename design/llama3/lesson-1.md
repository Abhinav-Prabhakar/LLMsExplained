# Lesson 1 — The 8B guesser  (tab: "New llama")

**Promise:** Same next-token job, new machinery: 128,256 tokens, grouped attention, SwiGLU and RoPE, mapped onto a 125,248-parameter Tiny Llama.

**Story:** Lesson 1 sets the harbor scene and introduces the new machine. 1.0 keeps the single next-token job in view on a dock board, where splicing an ending onto an accordion strip visibly re-weights six prediction cards. 1.1 shows what the machine reads: Llama 3's 128,256-piece shelf, built by a merge queue the learner runs, plus the special-token stamps that mark a chat turn. 1.2 sends a batch of ids down a folded route map so GQA and RoPE arrive as new turns in the road, with shape tags sliding into paper sleeves. 1.3 weighs every part of the 125,248-parameter Tiny Llama on a workbench scale, so each piece met in Lessons 2–6 already has a number and a place.

**Visual world:** Four separate harbor-work places on the shared Field Notes paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`), pencil (`#6E675E`), pen-blue (`#2F5D8C`) construction arrows, marker-red (`#C8462F`) callouts and stamps, highlighter yellow (`#F6D64A`) for "you are here", and mint (`#BFE3C6`) for confirmations. 1.0 is a weathered dock board at dawn carrying a short accordion oracle strip and six paper prediction cards. 1.1 is a punch-card label maker with a brass feed slot, an alphabetical pair index, and a shelf of brass special-token stamps. 1.2 is a long cream route map folded in zig-zag, its stops fitted with paper sleeves for shape tags. 1.3 is a hardware workbench: a brass balance scale, a wooden parts tray, and a pencilled parts ledger. None copies GPT-2's switchyard, bead press, conveyor or exploded blueprint sheet, and none shares chrome with a neighbour: 1.0's loose accordion strip is short and free-standing while 1.2's route strip is long, creased and sleeved; 1.1's laminator is not 2.0's ticket rack; 1.3's bench is not 6.2's drafting table.

**Code thread:** Four small files under `llama3/`: `next_token.py` (stable softmax and argmax over the canonical six logits), `bpe.py` (`fuse` plus a six-merge BPE loop and encode, stdlib `Counter` only), `shapes.py` (`emb[ids]`, q reshape to heads, GQA k/v slices, logits shape), and `config.py` (`count_params` for Tiny Llama and Llama 3 8B with no biases and an untied head). This lesson fixes the vocabulary reused in Lessons 2–6: `ids (B, T)`, `x (B, T, C)`, `q (B, T, H, D)`, `k, v (B, T, KV, D)`, `logits (B, T, vocab)`; weights `emb, lm_head, wq, wk, wv, wo, w_gate, w_up, w_down, g1, g2, g_f`; dims `B, T, C, H, KV, D, F, vocab`.

**Real result by the end:** A learner who can explain and run the outer frame of Llama 3: compute the canonical six odds from raw logits (` quiet` 0.424 top), say why context moves them, run six BPE merges and encode `" shells sand"` into five pieces, name the six special-token IDs, trace a `(2, 5)` batch to q `(2, 5, 4, 16)`, k/v `(2, 5, 2, 16)` and logits `(2, 5, 256)`, and run `count_params` to get 125,248 for Tiny Llama and 8,030,261,248 for Llama 3 8B.

---

## 1.0 — Next token · "It still only guesses one token."

- **Intro (one line, shown under the title):** Llama 3 is an 8-billion-parameter next-token machine. The job is familiar; the machinery is new.

- **Why this, now:** Llama 3 keeps GPT-2's single job — read the tokens so far and return odds for the next one — while multiplying the machinery around it. This opening beat shows the job is unchanged and that the odds depend on the whole prompt; the canonical six-odd table from `data.ts` returns by hand in 4.3, 5.0, 5.1 and 6.0.

- **Main visual:** Dock board with folded accordion oracle strip (open paper; the dock board is the chapter's single container panel, with no frames inside it).
  - **608px:** A horizontal weathered dock plank spans the page, drawn with pencil plank seams, two nail heads and a faint wax-pencil tide line. Lying flat on the board at left is the **accordion oracle strip**, a cream strip folded in two hinged panels: panel one reads `the harbor at dawn was`; panel two is a blank dotted fold reading `splice an ending here`. Below the prompt end of the strip sit two ending cards tucked under a taped paper band: card `Strip A` (` so loud that the gulls fled before`) and card `Strip B` (` almost perfectly`). To the right of the strip, six **prediction cards** lie in one row in canonical order: ` quiet`, ` calm`, ` still`, ` empty`, ` bright`, ` loud`. Each card carries the token in the hand face, its odds in mono (`0.424` … `0.026`), and a marker-red underline whose width is `100 × p` percent of the card (minimum 4%); beside the row a pencil note reads `length = odds`. The leading card wears a brass paperclip and a pencil circle tagged `top pick`. A small `Fold back` button sits at the strip's right hinge.
  - **Complete static pose (neutral):** Strip shows only `the harbor at dawn was` and the empty fold; prediction cards read `0.424`, `0.257`, `0.156`, `0.086`, `0.052`, `0.026`; `top pick` sits on ` quiet`; a red pencil brace under the row is labelled `six candidate cards`; a pencil note under the row reads `toy re-weight: six base logits nudged by the chosen ending`; the pen-blue arrow into the fold reads `splice an ending here`.
  - **Spliced pose A:** The fold panel carries ` so loud that the gulls fled before`; prediction cards read `0.067`, `0.165`, `0.149`, `0.122`, `0.091`, `0.406` in the same card order; `top pick` moves to ` loud`.
  - **Spliced pose B:** The fold panel carries ` almost perfectly`; cards read `0.688`, `0.187`, `0.084`, `0.028`, `0.011`, `0.001`; `top pick` stays on ` quiet`.
  - **Motion (no-preference):** Choosing a card unfolds the accordion hinge and splices the ending in (~260ms ease-out); underline widths and odds tween for 240ms; the paperclip slides to the new top card. `Fold back` folds the ending away (~200ms). Under `prefers-reduced-motion: reduce`, the strip, six odds, underline widths and paperclip jump straight to the new pose with no unfold or tween; every number is text, so no information is lost.
  - **480px:** Dock board narrows; prediction cards wrap to 3 columns × 2 rows; ending cards stay side by side; strip stays on one line.
  - **350px:** Prediction cards 2 columns × 3 rows; ending cards stack as full-width 48px rows; strip wraps to two lines (`the harbor at dawn was` / fold panel); plank ends are trimmed.
  - **280px:** Everything single column: prompt panel above fold panel; ending cards full-width ≥48px; six prediction cards become six static single-line rows (token left, odds right, thin underline bar underneath at `100 × p`% width) — all six stay visible with no horizontal scroll; `Fold back` ≥44px.

- **Interaction:**
  - **Initial state:** No ending spliced; canonical odds; `top pick` on ` quiet`; scene live status: "Prompt only: quiet leads at 0.424. Pick Strip A or Strip B."
  - **Controls:** Two ending-card `<button>`s (`Strip A`, `Strip B`, each ≥44px tall, `aria-pressed` when spliced), one `Fold back` `<button>` (≥44px, disabled when nothing is spliced). The six prediction cards are display-only, not buttons.
  - **Transitions:**
    - *Choose Strip A:* splice ` so loud that the gulls fled before`; prediction cards become `[0.067, 0.165, 0.149, 0.122, 0.091, 0.406]`; `top pick` moves to ` loud`; live status: "Strip A spliced. loud leads at 0.406; quiet falls to 0.067."
    - *Choose Strip B:* splice ` almost perfectly`; cards become `[0.688, 0.187, 0.084, 0.028, 0.011, 0.001]`; `top pick` stays on ` quiet`; live status: "Strip B spliced. quiet leads at 0.688."
    - *Switch directly A ↔ B:* the spliced deck swaps and cards re-weight to the new deck in one step, with no intermediate neutral state.
    - *Fold back:* strip returns to the empty fold and canonical odds; live status: "Ending folded away. quiet leads at 0.424."
  - **Keyboard / tap:** Ending cards and `Fold back` are native buttons in DOM order (Enter/Space). Shared dashed pen-blue `:focus-visible` ring. No drag or hover-only affordance; every number is printed text. One `aria-live="polite"` scene status node, separate from the check's own feedback node so nothing is announced twice.

- **Copy:**
  - *Intro (body font, shell):* Llama 3 is an 8-billion-parameter next-token machine. The job is familiar; the machinery is new.
  - *Hand line above the dock board (hand face):* `Splice an ending. Watch the six cards re-weight.`
  - *Body paragraph 1 (under the board):* Same job as before: read the tokens so far, hand back six odds for what comes next.
  - *Body paragraph 2:* Splice a different ending onto the prompt and the six cards move. The context changes, so the guess changes.
  - *Bridge to 1.1:* Before the guess, the text must become tokens. Llama 3 keeps 128,256 of them.
  - *Diagram labels (excluded from prose word count):* prompt panel `the harbor at dawn was` · empty fold `splice an ending here` · card tops `Strip A` / `Strip B` · card additions ` so loud that the gulls fled before` / ` almost perfectly` · six card tokens ` quiet` ` calm` ` still` ` empty` ` bright` ` loud` · paperclip and pencil circle `top pick` · brace note `six candidate cards` · pencil note `toy re-weight: six base logits nudged by the chosen ending` · arrow note `length = odds` · control `Fold back` · aria-labels `Splice Strip A: so loud that the gulls fled before`, `Splice Strip B: almost perfectly`.
  - *Prose word count:* 73 words (intro 15 + hand line 8 + body paragraphs 36 + bridge 14).

- **Check yourself:**
  - **Format:** Inline tap-a-strip check on open paper directly under the dock board: two taped paper strips as buttons (no frame, no card), with the prompt as a pencil margin line above them. 608px: side by side; ≤480px: stacked full-width.
  - **Placement:** Directly below the dock board and above body paragraph 1. A short pen-blue arrow from the check's prompt to the dock's ending cards ties the two together.
  - **Prompt (body font):** `Tap the extension that makes " quiet" less likely.`
  - **Options (native buttons, ≥48px tall, full strip width):**
    - **Strip A:** `…was so loud that the gulls fled before`
    - **Strip B:** `…was almost perfectly`
  - **Correct answer:** Strip A. A mint hand-drawn tick stamp lands on Strip A's tape; body-font reveal under the strips: "A. Context moves the odds: the loud ending drops ` quiet` to 0.067, while ` almost perfectly` lifts it to 0.688."
  - **Miss on Strip B (hand nudge printed under the strips, no red X, no "Wrong"):** "` almost perfectly` suits ` quiet`. Try the loud ending." A small drawn pencil arrow points from the nudge to Strip B; Strip B stays pressable and Strip A stays available.
  - **Retries and live region:** Both strips stay enabled. Every tap before solving announces its nudge or reveal through the check's `aria-live="polite"` node. Once A is chosen, the mint stamp and reveal persist; pressing B afterward does not erase them and simply re-announces the solved reveal. Keyboard: Tab reaches both strips, Enter/Space picks; focus stays on the pressed strip for an immediate retry.

- **Python snippet:** `llama3/next_token.py` (8 lines including blank, NumPy only).
  ```python
  import numpy as np

  words  = [" quiet", " calm", " still", " empty", " bright", " loud"]
  logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])     # raw scores for "the harbor at dawn was"
  z = logits - logits.max()                              # stable softmax: shift by the max
  probs = np.exp(z) / np.exp(z).sum()                    # six odds, summing to 1
  np.set_printoptions(precision=3, suppress=True)
  print(words[probs.argmax()], np.round(probs, 3))       # top pick " quiet" and six odds
  ```
  - **Expected output (verified with `python3` + NumPy 2.5.4):**
    ```
     quiet [0.424 0.257 0.156 0.086 0.052 0.026]
    ```
  - **Labels to point at in the code:** `z = logits - logits.max()` — "shift by the largest score so `exp` never overflows"; `print(words[probs.argmax()], np.round(probs, 3))` — "argmax reads the top card, ` quiet`; the six odds sum to 1."

- **Numbers:** Prompt `"the harbor at dawn was"` (22 characters), tokens `CANONICAL.tokens`, logits `[3.0, 2.5, 2.0, 1.4, 0.9, 0.2]` and display probs `[0.424, 0.257, 0.156, 0.086, 0.052, 0.026]` from `CANONICAL` in `src/llama3/data.ts`; output line re-verified by the snippet run (the six odds sum to 1; unrounded float sum `0.9999999999999999`). "8-billion-parameter" and 128,256 tokens from `LLAMA3_8B.params` / `LLAMA3_8B.vocab` and BRIEF § Canon. Strip A/B toy re-weight: stable softmax over `CANONICAL.logits` plus fixed card shifts — A `[-2.2, -0.8, -0.4, 0.0, +0.2, +2.4]` → `[0.067, 0.165, 0.149, 0.122, 0.091, 0.406]`; B `[+1.4, +0.6, +0.3, -0.2, -0.6, -2.0]` → `[0.688, 0.187, 0.084, 0.028, 0.011, 0.001]` — computed and verified with Python, and labelled on the board as a toy re-weight, not a Llama 3 forward pass. Underline width `100 × p`% of card width, minimum 4%; tween 240ms.

- **Hand-drawn details:** (1) Pen-blue arrow from the two ending cards into the blank fold labelled `splice an ending here`. (2) Red pencil curly brace under the six prediction cards labelled `six candidate cards`, with a small centre tick. (3) Brass paperclip plus pencil circle around the leading card, tagged `top pick`; both move when the lead changes. (4) Pencil plank seams, two nail heads and a wavy tide line on the dock board (dock, not gauge).

- **Avoid:** No GPT-2 1.0 props — no rails, switch levers, station boards, signal posts or ticket roll; the prediction cards are paper cards with underline bars, not signs. Never call the toy re-weight Llama 3's real output: it is labelled a toy. Do not say ` quiet` becomes zero under Strip A (it is 0.067) or that Strip B is wrong English (it is a fragment that pulls toward ` quiet`). Do not unpack the softmax formula or bring in training hyperparameters here; do not say the model "believes" or "understands".

- **Implementation hints:** `Ch1_0NextToken.tsx`; import `{ CANONICAL, PROMPT }` from `../../data`; define `ENDINGS` in `parts.tsx` with `{id, label, add, deltas}` using the blueprint's fixed shifts, and compute display odds with a local stable-softmax helper `softmax(CANONICAL.logits.map((v, i) => v + deltas[i]))` so UI and blueprint agree (neutral odds read `CANONICAL.probs`). State: `spliced: "none" | "A" | "B"`, `checkPick: "A" | "B" | null`, `solved: boolean`. Render the snippet with `CodeBlock` from `../../../gpt2/kit/CodeBlock` (label `next_token.py`, exact output) and use `{ Py, MarginNote }` from `../../../gpt2/kit/ui` as needed. Render the dock board as one container panel with seeded rough helpers from `../../../lib/rough` (`roughLine`, `roughRect`, `roughArrow`; stable seeds `ll10-plank`, `ll10-brace`, `ll10-clip`, `ll10-arrow`). Import `usePrefersReducedMotion` from `../../../home/useReducedMotion`; it adds `.ll1-10-no-tween` when reduce is preferred, and CSS transitions on underline width sit inside `@media (prefers-reduced-motion: no-preference)`. CSS lives in `lesson.css`; root `container-type: inline-size` with `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)`; every class `.ll1-`, every keyframe `ll1-`. Ending cards and strips are real `<button type="button">`; keep the scene status node and the check feedback node as distinct `aria-live="polite"` regions.

---

## 1.1 — Tokens · "128,256 pieces on the shelf."

- **Intro (one line, shown under the title):** Llama 3's tokenizer grew to 128,256 pieces, including special tokens that mark turns.

- **Why this, now:** After the one-job hook, the learner needs to know what the machine actually reads. Running a small BPE merge queue makes "vocabulary" a made thing rather than a fact to memorise, while the special-token stamps introduce the chat markers, the 128,256-piece shelf Llama 3 adds on top of GPT-2's 50,257, and the lab's raw-byte vocabulary (stated here once so Lesson 5's training run makes sense).

- **Main visual:** Punch-card label maker / ticket laminator with brass slot (open paper; the label-maker body is the chapter's single container panel, with the strip, press bar and queue tags printed directly on its face and no sub-panels inside).
  - **608px:** A chunky punch-card label maker drawn in ink and pencil with a brass feed slot at its left edge and a small brass press bar above the strip. Inside the machine, top: a punch-card strip of seven word rows — `␣shells` ×3, `␣kelp` ×2, `␣sand` ×1, `␣sails` ×1 — each row a cream card band divided into punched cells, one cell per current piece; a leading space is always an open-box cell `␣`; fused pieces are joined by a small brass crimp bridge into one wider cell. Below the strip: the **merge queue**, an alphabetical index rack of queue tags (3 columns at 608px), each a brass-cornered `<button>` showing the two adjacent pieces with ` + ` (`␣ + s`) and its count in a punched corner (`5`). Tags are ordered alphabetically by merged text with `␣` before letters — never by count. Machine plate at the strip's foot: `Tap the busiest pair. Tie? First in the index.` Counters: `merges done: 0 / 6` · `piece types: 11 → 17`. A `New strip` button (≥44px) resets the machine.
  - **Initial queue (alphabetical by merged label, 14 tags, piece + piece → count):** `␣ + k` 2 · `␣ + s` 5 · `a + i` 1 · `a + n` 1 · `e + l` 5 · `h + e` 3 · `i + l` 1 · `k + e` 2 · `l + l` 3 · `l + p` 2 · `l + s` 4 · `n + d` 1 · `s + a` 2 · `s + h` 3. (Displays use the open-box glyph `␣` for a leading space; the snippet uses real spaces.)
  - **Complete static pose (initial):** Seven rows of single-byte cells; the 14 tags listed above in alphabetical order with counts; `merges done: 0 / 6`; `piece types: 11 → 17`; machine plate `Tap the busiest pair. Tie? First in the index.`; brass press bar parked at the left of the strip.
  - **Completion pose (after six merges):** Strip reads `␣shells` ×3 (single cells), `␣ | k | el | p` ×2, `␣s | a | n | d`, `␣s | a | i | ls`; the queue rack is replaced by a mint stamp `six merges done` and a taped encode slip: `" shells sand"` → `␣shells | ␣s | a | n | d` · `12 bytes → 5 pieces`; hand note under the strip: `␣kelp, ␣sand, ␣sails stay split`; counters read `merges done: 6 / 6` · `piece types: 17`.
  - **Brass stamp shelf (a single brass ledge on open paper under the machine, not inside it and not a second panel):** stamped header `special tokens · IDs 128,000–128,255`, then six brass-stamped display tiles in ID order in a 3 × 2 grid at 608px: `<|begin_of_text|>` 128000 · `<|end_of_text|>` 128001 · `<|start_header_id|>` 128006 · `<|end_header_id|>` 128007 · `<|eom_id|>` 128008 · `<|eot_id|>` 128009. Shelf plate: `128,256 = 128,000 base + 256 special`; pencil sub-line: `base = 100,000 tiktoken + 28,000 non-English`. Printed plate below: `3.94 chars/token on an English sample, up from Llama 2's 3.17`. Taped lab note (body font, small): `Our Tiny Llama lab reads raw bytes (256 pieces), so training fits on a laptop.`
  - **Motion (no-preference):** On a correct pick, the brass press bar travels across the strip (220ms ease-out); matching cells across all rows crimp into one cell with a 60ms stagger; queue tags fade into their new alphabetical slots (120ms). On a wrong pick, the chosen tag dips 2px and returns; nothing else moves. Under `prefers-reduced-motion: reduce`, the press bar does not travel, cells render already fused, the queue swaps instantly, and the wrong-pick dip is omitted.
  - **480px:** Queue rack 3 columns; stamp shelf stays 3 × 2; strip rows stay single-line; check tiles 2 × 2.
  - **350px:** Machine becomes one column (strip above queue in 2 columns); counters inline; stamp shelf 2 columns × 3 rows; lab note full width; check tiles 2 × 2.
  - **280px:** Queue tags become full-width 44px rows (pair left, count right); punch-card cells shrink to 24px wide (7 cells = 168px, fits with the row label); stamp shelf becomes six compact single-column rows; check tiles stack full-width ≥48px; encode slip wraps; no sideways overflow.

- **Interaction:**
  - **Initial state:** Corpus rows `␣shells` ×3, `␣kelp` ×2, `␣sand`, `␣sails`; every piece is a single-byte cell; 14 queue tags in alphabetical order; `merges done: 0 / 6`; scene live status: "Merge 1 of 6. Tap the busiest pair in the index."
  - **Controls:** Each queue tag is a `<button>` (≥44px tall, full tag hit area). `New strip` resets to step 1. Tags re-render in alphabetical order after each merge.
  - **Rule (pure function in `parts.tsx`):** Count every adjacent pair across all seven word rows weighted by row multiplicity. Winner = highest count; tie → alphabetically first merged string with space before letters. Fuse every non-overlapping copy left-to-right in every row; repeat for six merges. Mirrors `min(counts, key=lambda p: (-counts[p], "".join(p)))` in the snippet.
  - **Correct sequence, winning tags and exact feedback (feedback strings excluded from prose budget):**
    1. `␣ + s` (5), tied with `e + l` (5) → "Tied at 5 — space sorts first. Fused: ␣s ×5."
    2. `e + l` (5), unique top → "el ×5: three in ␣shells, two in ␣kelp. Fused: el."
    3. `l + s` (4), unique top → "ls ×4. ␣shells and ␣sails both end in ls."
    4. `␣s + h` (3), tied with `el + ls` (`ells`) and `h + el` (`hel`) at 3 → "Tied at 3 — space sorts first. Fused: ␣sh ×3."
    5. `␣sh + el` (3), tied with `el + ls` (`ells`) at 3 → "Tied at 3 — space sorts first. Fused: ␣shel ×3."
    6. `␣shel + ls` (3), unique top → "Six merges done. ␣shells is one piece; ␣kelp, ␣sand and ␣sails stay split."
  - **Wrong-pick nudges (no state change, no penalty; `{picked}` and `{top}` use the would-be merged label so they match the strip, e.g. `␣s` for tag `␣ + s`):**
    - Fewer than the top count: "`{picked}` has `{n}`; `{top}` has `{topN}`. Pick the busiest." (e.g. step 1 tapping `␣ + k`: "`␣k` has 2; `␣s` has 5. Pick the busiest.")
    - Tied at the top count but later alphabetically: "Tied at `{n}` — `{top}` comes first in the index." (e.g. step 1 tapping `e + l`: "Tied at 5 — `␣s` comes first in the index.")
  - **After completion:** Queue rack swaps to the mint stamp and encode slip; `New strip` restores step 1. The stamp shelf and check stay unchanged below.
  - **Keyboard / tap:** Queue tags are native buttons in DOM order (alphabetical); Enter/Space presses. Shared dashed pen-blue focus ring; after each correct pick, focus moves to the first queue tag in the new index (or to the mint stamp region with `tabindex="-1"` on completion). No drag. One `aria-live="polite"` scene status node, separate from the check's feedback node.

- **Copy:**
  - *Intro (body font, shell):* Llama 3's tokenizer grew to 128,256 pieces, including special tokens that mark turns.
  - *Hand line above the label maker:* `Run the merge queue: tap the busiest pair.`
  - *Body paragraph 1:* BPE starts from bytes and fuses the most frequent neighbouring pair, six times. Ties go to the alphabetically first pair.
  - *Body paragraph 2:* Llama 3's shelf holds 128,256 pieces: 128,000 base tokens (100,000 tiktoken plus 28,000 for non-English) and 256 special tokens, IDs 128,000–128,255. On an English sample it averages 3.94 characters per token, up from Llama 2's 3.17.
  - *Lab note (body font, taped under the shelf):* Our Tiny Llama lab reads raw bytes (256 pieces), so training fits on a laptop.
  - *Bridge to 1.2:* Pieces become ids. Next: the shapes those ids ride in.
  - *Diagram labels (excluded from prose word count):* strip counts `×3`, `×2`; machine plate `Tap the busiest pair. Tie? First in the index.`; counters `merges done: 0 / 6`, `merges done: 6 / 6`, `piece types: 11 → 17`, `piece types: 17`; arrow notes `pieces feed in here`, `index order — count in the corner`, `3 copies fuse`; completion `six merges done`, `␣kelp, ␣sand, ␣sails stay split`, encode slip `" shells sand"` → `␣shells | ␣s | a | n | d` · `12 bytes → 5 pieces`; shelf header `special tokens · IDs 128,000–128,255`; shelf plate `128,256 = 128,000 base + 256 special`; pencil sub-line `base = 100,000 tiktoken + 28,000 non-English`; compression plate `3.94 chars/token on an English sample, up from Llama 2's 3.17`; control `New strip`. All leading spaces render as the open-box glyph `␣`.
  - *Prose word count:* 102 words (intro 13 + hand line 8 + body paragraphs 56 + lab note 15 + bridge 10).

- **Check yourself:**
  - **Format:** Four inked special-token tiles laid on open paper in a shallow brass stamp tray directly under the shelf (tap a tile; no frame, no quiz card). 608px: one row of four; ≤480px: 2 × 2; ≤350px: 2 × 2; ≤280px: single column.
  - **Placement:** Below the brass stamp shelf and lab note, before the bridge line.
  - **Prompt (body font, pencil margin line above the tiles):** `Which special token ends a chat turn? Tap its stamped tile.`
  - **Options (each a native button, ≥48px tall, showing token text and ID in mono):**
    - `<|end_of_text|>` 128001 — miss nudge (hand): "Closes the whole document. Which stamp ends only one turn?"
    - `<|eot_id|>` 128009 — **correct**
    - `<|start_header_id|>` 128006 — miss nudge (hand): "Opens a header. Find the stamp that closes a turn."
    - `<|begin_of_text|>` 128000 — miss nudge (hand): "Starts the whole prompt. Find the turn-ending stamp."
  - **Correct reveal:** A mint hand-drawn stamp lands beside the `<|eot_id|>` tile; body-font reveal: "`<|eot_id|>` (128009) ends a chat turn. `<|end_of_text|>` (128001) closes the whole document."
  - **Retries and live region:** All four tiles stay enabled. Every tap before solving announces its nudge or reveal through the check's `aria-live="polite"` node; the nudge appears as a pencil note beside the tapped tile paired with a small drawn pencil arrow (never colour alone). After a correct tap, the mint stamp and reveal persist and the other tiles remain focusable without clearing them; any tap after solving re-announces the solved reveal. Keyboard: Tab across the four tiles in DOM order, Enter/Space selects; focus stays put for instant retry.

- **Python snippet:** `llama3/bpe.py` (18 lines including blank, stdlib `Counter` only).
  ```python
  from collections import Counter

  def fuse(parts, pair):
      pair = "".join(pair); out, i = [], 0
      while i < len(parts):
          hit = i + 1 < len(parts) and parts[i] + parts[i+1] == pair
          out.append(pair if hit else parts[i]); i += 2 if hit else 1
      return out
  ws = [list(w) for w in [" shells"]*3 + [" kelp"]*2 + [" sand"] + [" sails"]]
  merges = []
  for _ in range(6):
      counts = Counter((a, b) for w in ws for a, b in zip(w, w[1:]))
      pair = min(counts, key=lambda p: (-counts[p], "".join(p)))  # ties: alphabetical
      merges += [("".join(pair), counts[pair])]; ws = [fuse(w, pair) for w in ws]
  enc = list(" shells sand")
  for pair, _ in merges: enc = fuse(enc, pair)
  print("merges:", merges)
  print("encoded:", len(enc), "->", " | ".join(t.replace(" ", "␣") for t in enc))
  ```
  - **Expected output (verified with `python3` 3.15 + stdlib only):**
    ```
    merges: [(' s', 5), ('el', 5), ('ls', 4), (' sh', 3), (' shel', 3), (' shells', 3)]
    encoded: 5 -> ␣shells | ␣s | a | n | d
    ```
    (`' s'`, `' sh'`, `' shel'`, `' shells'` each begin with a real space — the `␣` cell. `encode` applies merges in rank order, so ` shells` fuses whole while ` sand` splits into `␣s | a | n | d`.)
  - **Labels to point at in the code:** `pair = min(counts, key=lambda p: (-counts[p], "".join(p)))` — "highest count wins; ties go to the alphabetically first pair"; `for pair, _ in merges: enc = fuse(enc, pair)` — "encoding replays the same six fusions in rank order."

- **Numbers:** Toy corpus `" shells" ×3 + " kelp" ×2 + " sand" + " sails"` = 7 words, 42 bytes (21 + 10 + 5 + 6); 11 initial byte symbols (`␣ a d e h i k l n p s`); 6 merges → 17 token types. Merge sequence with counts: `␣s` 5 (tie over `el` 5), `el` 5, `ls` 4, `␣sh` 3 (tie over `ells`, `hel` 3), `␣shel` 3 (tie over `ells` 3), `␣shells` 3 — verified by the snippet run. Initial queue counts verified by Python trace mirroring `bpe.py`: `␣k` 2, `␣s` 5, `ai` 1, `an` 1, `el` 5, `he` 3, `il` 1, `ke` 2, `ll` 3, `lp` 2, `ls` 4, `nd` 1, `sa` 2, `sh` 3; step-2 top `el` 5; step-3 top `ls` 4; step-4 top tie at 3 (`␣sh`, `ells`, `hel`); step-5 top tie at 3 (`␣shel`, `ells`); step-6 top `␣shells` 3. Encode `" shells sand"`: 12 bytes → 5 pieces (`␣shells`, `␣s`, `a`, `n`, `d`). Llama 3 tokenizer (BRIEF § Canon; Llama 3 paper §3.2): 128,256 = 128,000 base (100,000 tiktoken + 28,000 non-English) + 256 special tokens, IDs 128,000–128,255; special IDs `<|begin_of_text|>` 128000, `<|end_of_text|>` 128001, `<|start_header_id|>` 128006, `<|end_header_id|>` 128007, `<|eom_id|>` 128008, `<|eot_id|>` 128009; English compression 3.94 vs 3.17 characters/token on an English sample. Lab vocabulary `TINY.vocab = 256` raw bytes.

- **Hand-drawn details:** (1) Brass feed slot at the machine's left edge with a pen-blue arrow labelled `pieces feed in here`. (2) Queue rack header pencilled on a brass plate: `index order — count in the corner`, with a small red tick on the winning tag after each merge. (3) Red bracket spanning the three `␣shells` rows labelled `3 copies fuse`, and a pencil note under the final strip `␣kelp, ␣sand, ␣sails stay split`. (4) Mint stamp `six merges done` landing in the queue rack's corner on the sixth merge.

- **Avoid:** No GPT-2 1.1 props: no beads, charms, tally marks, chalkboard, or corpus `" low lower lowest"`. Do not sort the queue by count (that makes the pick trivial) and do not resolve ties arbitrarily — the visible alphabetical index is the tie-break. Do not claim this toy BPE is Llama 3's exact tokenizer: Llama 3's real 128,000 base tokens and 256 specials are stated beside it, while the lab trains on raw bytes (vocab 256). Never confuse `<|end_of_text|>` (whole document) with `<|eot_id|>` (end of chat turn), and never invent special-token IDs beyond the six verified ones.

- **Implementation hints:** `Ch1_1Tokens.tsx`; import `{ LLAMA3_8B, TINY, fmt }` from `../../data` for `fmt(LLAMA3_8B.vocab)` (128,256) and `TINY.vocab` (256). Keep the toy BPE in `parts.tsx`: build `ws` from `[" shells"]*3 + [" kelp"]*2 + [" sand"] + [" sails"]` and export a pure `bpeTrace()` computed at module load returning per-step `{rows, queue, winner, counts, merges, ties}`; `queue` lists pairs alphabetically by merged string (space before letters in JS `<`) for display, rendering each pair's two pieces with ` + ` and `␣`, while `winner` picks count desc then merged string asc, mirroring `bpe.py`'s `min` key; use the merged label for feedback strings. Never hardcode step queues; derive them so the strip, counts and snippet cannot drift. State: `step: 0..6`, `lastPick` (for nudge text), `checkPick`, `solved`; `New strip` resets only the machine to `step = 0`, leaving the stamp shelf and check intact. Render cells with a shared `<Piece>` helper showing `␣` for a leading space. Special-token constants live in `parts.tsx` (`SPECIALS = [{tok, id}, ...]`, the six verified IDs) because `data.ts` does not export them. Render the snippet with `CodeBlock` from `../../../gpt2/kit/CodeBlock` (label `bpe.py`, exact output) and use `{ Py, MarginNote, ShapeTag }` from `../../../gpt2/kit/ui` as needed. Seeded rough helpers from `../../../lib/rough` draw the machine (`ll11-body`, `ll11-slot`, `ll11-press`). Import `usePrefersReducedMotion` from `../../../home/useReducedMotion`; it gates the press-bar travel and stagger, and all CSS transitions/keyframes sit inside `@media (prefers-reduced-motion: no-preference)`. CSS lives in `lesson.css`; all classes `.ll1-`, keyframes `ll1-`; root `container-type: inline-size` with `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)`; after each correct pick move focus to the first new queue tag via a ref (or to the completion region with `tabindex="-1"`); keep scene status and check feedback in separate `aria-live="polite"` nodes.

---

## 1.2 — Shapes · "Arrays with a seat belt."

- **Intro (one line, shown under the title):** A batch of token ids rides the Llama pipeline. GQA and RoPE add new turns to the road.

- **Why this, now:** With tokens as ids, the next question is what shape those ids travel in. A folded route map gives every stop a permanent symbolic shape (`(B, T, C)`) and a sliding numeric tag that updates with live B and T toggles, so the learner can predict shapes before writing a matmul, while marking the two new Llama 3 turns — RoPE inside `D` and GQA's 2 KV heads — that Lessons 2 and 3 take apart.

- **Main visual:** Long folded paper route map with paper sleeves (open paper; no container panel — panels, sleeves and tags are loose paper objects).
  - **608px:** A cream route map folded in zig-zag spans the page: six panels in 3 columns × 2 rows, numbered 1–6, joined by a dashed pen-blue route line with arrows that walks 1 → 2 → 3, bends down a drawn fold crease, then 4 → 5 → 6. Each panel carries a number badge, an operation strip in mono, a permanent symbolic shape inked in pencil, and a **paper sleeve** at its foot (a small pocket drawn in half-open profile). Narrow cream shape tags (flat paper slips, no hole or string) printed with the live numeric shape (e.g. `(2, 5, 64)`) slide down into the sleeves. Visited stops hold a tag; unvisited sleeves show a dotted slip outline with `?`. The active panel wears a highlighter-yellow corner flag `you are here` and a small red pin. Above the map, a control row: `Toggle` B (`B = 1` ↔ `B = 2`, default 2), `Toggle` T (`T = 3` ↔ `T = 5`, default 5), `Next panel →` button (relabelled `Start over` on panel 6), and `Reset strip` button. Pencil margin note by the toggles: `B = prompts, T = seats`.
  - **Panel data (symbolic shape · numeric at B=2, T=5 · hand job label · mono formula):**
    1. `ids` — `(B, T)` — `(2, 5)` — `one id per seat` — `ids (B, T)`
    2. `emb[ids]` — `(B, T, C)` — `(2, 5, 64)` — `each id picks a 64-number row` — `x = emb[ids]`
    3. `q` — `(B, T, H, D)` — `(2, 5, 4, 16)` — `64 splits into 4 heads of 16` — `q = (x @ wq).reshape(B, T, H, D)`
    4. `k, v` — `(B, T, KV, D)` — `(2, 5, 2, 16)` — `2 KV heads: GQA's turn` — `k, v = reshape(x @ wk), reshape(x @ wv)`
    5. `w_gate` — `(B, T, F)` — `(2, 5, 176)` — `SwiGLU gate widens to 176` — `gate = silu(x @ w_gate)`
    6. `logits` — `(B, T, vocab)` — `(2, 5, 256)` — `untied head scores all 256` — `logits = rmsnorm(x, g_f) @ lm_head.T`
  - **Hand arrow notes (≤ 10 words each):** beside panel 3 `RoPE rotates pairs inside D`; beside panel 4 `KV = 2, copied twice later`; beside panel 5 `F = 176, the hidden size`; beside panel 6 `untied head: separate matrix`; above the tag stack `shape tags slide in`.
  - **Complete static pose (initial):** B = 2, T = 5, panel 1 active with tag `(2, 5)` seated in sleeve 1; sleeves 2–6 show dotted `?` slips; all six symbolic shapes, formulas and job notes printed; `Next panel →` ready.
  - **Completed pose (panel 6 reached):** all six sleeves hold their tags (at default toggles: `(2, 5)` · `(2, 5, 64)` · `(2, 5, 4, 16)` · `(2, 5, 2, 16)` · `(2, 5, 176)` · `(2, 5, 256)`).
  - **Motion (no-preference):** Advancing or clicking a panel moves the red pin along the dashed route (~220ms ease-out) and slides the active panel's tag into its sleeve (200ms ease-out); skipped tags appear already seated; Start over moves the pin back to panel 1 with tags staying put; Reset strip clears the tags and returns the pin to panel 1 without animation; toggling B or T swaps digits with a 120ms opacity cross-fade and no layout jump. Under `prefers-reduced-motion: reduce`, the pin jumps, tags are already seated, and digits swap with no fade; all text facts are identical.
  - **480px:** Panels stay 3 × 2 but formulas wrap to two lines; controls wrap into two rows (toggles together, buttons beneath).
  - **350px:** Panels become 2 columns × 3 rows (1–2 / 3–4 / 5–6) with the route line folding between rows; formulas wrap; toggles and buttons stack full-width.
  - **280px:** Panels become a single column of six stops; each panel header is a full-width ≥48px button showing number, operation name and symbolic shape; the active panel expands to show formula, job note and sleeve with seated tag; `Next panel →` / `Start over` and `Reset strip` are full-width ≥44px; no horizontal scroll.

- **Interaction:**
  - **Initial state:** B = 2, T = 5, panel 1 active, tag `(2, 5)` seated; numeric tags for panels 2–6 not yet seated (dotted `?` slips); symbolic shapes and formulas visible; scene live status: "Panel 1, ids: shape (2, 5). One id per seat; B prompts sit in front."
  - **Controls:** (1) Six panel header `<button>`s (click jumps to that panel, extends `reached` to it so tags seat through every panel up to it, and marks the active one with `aria-current="step"`). (2) `Next panel →` button advances one panel and seats its tag; at panel 6 it becomes `Start over`, which jumps to panel 1 while keeping all seated tags (`reached` stays 6) and current toggles, and returns its label to `Next panel →`. (3) `Reset strip` restores the defaults B = 2, T = 5, clears all tags back to panel 1 (`reached = 1`). (4) `Toggle` B and `Toggle` T (`role="switch"`, text labels `B = 1` / `B = 2` and `T = 3` / `T = 5`). All ≥44px tall.
  - **Transitions and exact live feedback** (panel sentences are written at the default B = 2, T = 5; whenever B or T differs, substitute the current numeric shape from `shapeFor` before announcing):
    - *Panel 1:* "Panel 1, ids: shape (2, 5). One id per seat; B prompts sit in front."
    - *Panel 2:* "Panel 2, emb[ids]: shape (2, 5, 64). Each id picks one 64-number row."
    - *Panel 3:* "Panel 3, q: shape (2, 5, 4, 16). (2, 5, 64) reshaped into 4 heads of 16; RoPE turns pairs inside D."
    - *Panel 4:* "Panel 4, k, v: shape (2, 5, 2, 16). Only 2 KV heads; GQA repeats each twice later."
    - *Panel 5:* "Panel 5, w_gate: shape (2, 5, 176). The SwiGLU gate widens each 64-wide row to 176."
    - *Panel 6:* "Panel 6, logits: shape (2, 5, 256). The untied head scores all 256 bytes."
    - *Click a panel header:* jumps to that panel (seating any newly reached tags) and announces that panel's sentence with current numeric shape.
    - *Start over (panel 6 button):* jumps to panel 1, keeps tags seated and current toggles, and repeats the Panel 1 sentence with current numeric shape (at default toggles, "Panel 1, ids: shape (2, 5). One id per seat; B prompts sit in front.").
    - *Toggle B or T:* numeric tags on all seated sleeves recompute immediately; live status: "B = {b}, T = {t}. {active panel name}: shape {shape}. B and T change the front slots; head, hidden and vocab sizes stay fixed." (e.g. B = 1, T = 3 → "B = 1, T = 3. q: shape (1, 3, 4, 16). …")
    - *Reset strip:* restores B = 2, T = 5 and all tags to panel 1; live status: "Back to panel 1, ids: shape (2, 5)."
  - **Live shape rule:** `shapeFor(panel, B, T)` → 1: `(B, T)`; 2: `(B, T, 64)`; 3: `(B, T, 4, 16)`; 4: `(B, T, 2, 16)`; 5: `(B, T, 176)`; 6: `(B, T, 256)`.
  - **Keyboard / tap:** Panel headers, Next/Reset and both toggles are native controls in DOM order (Enter/Space; the switch toggles on Space/Enter). Every target ≥44px; shared dashed pen-blue focus ring. No drag: tags slide automatically. One `aria-live="polite"` scene status node, separate from the check's feedback node.

- **Copy:**
  - *Intro (body font, shell):* A batch of token ids rides the Llama pipeline. GQA and RoPE add new turns to the road.
  - *Hand line above the map:* `Follow the route panel by panel.`
  - *Body paragraph 1:* B prompts ride in front; T seats follow. Only the last axes widen as the road turns.
  - *Body paragraph 2:* RoPE turns pairs inside each 16-number head; GQA keeps just 2 KV heads and copies them later.
  - *Bridge to 1.3:* Six stops, one machine. Next: its parts list, weighed.
  - *Diagram labels (excluded from prose word count):* panel numbers `1`–`6`; operation strips `ids` · `x = emb[ids]` · `q = (x @ wq).reshape(B, T, H, D)` · `k, v = reshape(x @ wk), reshape(x @ wv)` · `gate = silu(x @ w_gate)` · `logits = rmsnorm(x, g_f) @ lm_head.T`; operation names `ids` · `emb[ids]` · `q` · `k, v` · `w_gate` · `logits`; symbolic shapes `(B, T)` · `(B, T, C)` · `(B, T, H, D)` · `(B, T, KV, D)` · `(B, T, F)` · `(B, T, vocab)`; hand jobs `one id per seat` · `each id picks a 64-number row` · `64 splits into 4 heads of 16` · `2 KV heads: GQA's turn` · `SwiGLU gate widens to 176` · `untied head scores all 256`; arrow notes `RoPE rotates pairs inside D` · `KV = 2, copied twice later` · `F = 176, the hidden size` · `untied head: separate matrix` · `shape tags slide in`; flags and controls `you are here` · `fold` · `B = prompts, T = seats` · `B = 1` / `B = 2` · `T = 3` / `T = 5` · `Next panel →` · `Start over` · `Reset strip` · `?`.
  - *Prose word count:* 67 words (intro 18 + hand line 6 + body paragraphs 34 + bridge 9).

- **Check yourself:**
  - **Format:** Inline shape slot on a taped single-prompt sleeve slip placed directly under the map (no frame): a dotted sleeve outline on the left and three paper shape chips on a strip at right that slide in when tapped. The check slip is its own fixed slip, independent of the map's live B/T toggles. 608px: sleeve left, chips right in a row; ≤480px: sleeve on top, chips wrap 2 + 1; ≤350px: same 2 + 1 wrap under the sleeve; ≤280px: chips stack full-width ≥48px.
  - **Placement:** Directly under the map and above body paragraph 1; a pen-blue arrow links the slip's label to panel 5's sleeve.
  - **Prompt (body font):** `Five seats, one prompt: tap the shape that slides into w_gate's sleeve.`
  - **Sleeve label (hand):** `one prompt only — B dropped` · `w_gate → (T, __)`.
  - **Options (native buttons, ≥48px):** `(T, 64)` · `(T, 32)` · `(T, 176)`.
  - **Correct answer:** `(T, 176)` — a mint tick lands on the chip as it seats in the sleeve; body-font reveal under the slip: "Right: `w_gate` lifts each 64-wide row to the 176-wide SwiGLU hidden size, the same shape as `x @ w_up`."
  - **Miss nudges (hand notes printed beside the sleeve with a small drawn pencil arrow, no red X, no "Wrong"):**
    - `(T, 64)`: "That's the row going in. `w_gate` widens it to 176."
    - `(T, 32)`: "That's K/V's width. The gate widens the row to 176."
  - **Retries and live region:** Chips stay enabled at all times. Each tap announces its nudge or reveal through the check's `aria-live="polite"` node; a wrong chip quivers 2px and returns to the tray (no quiver under reduced motion), then can be tapped again. After a correct tap, the mint tick and reveal persist while other chips remain focusable without clearing them; any tap after solving re-announces the solved reveal. Keyboard: Tab to each chip, Enter/Space seats it; focus remains on that chip.

- **Python snippet:** `llama3/shapes.py` (16 lines including blank, NumPy only).
  ```python
  import numpy as np

  B, T, C, H, KV, vocab = 2, 5, 64, 4, 2, 256
  D = C // H                                          # head_dim = 16
  rng = np.random.default_rng(0)
  emb = rng.normal(0, 0.02, (vocab, C))               # (256, 64)
  wq = rng.normal(0, 0.02, (C, C)); wk = rng.normal(0, 0.02, (C, KV * D))
  wv = rng.normal(0, 0.02, (C, KV * D)); lm_head = rng.normal(0, 0.02, (vocab, C))
  ids = np.array([[116, 104, 101, 32, 104],           # "the h"  (2, 5)
                  [ 97, 114,  98, 111, 114]])         # "arbor"
  x = emb[ids]                                        # (2, 5, 64)
  q = (x @ wq).reshape(B, T, H, D)                    # (2, 5, 4, 16)
  k = (x @ wk).reshape(B, T, KV, D); v = (x @ wv).reshape(B, T, KV, D)
  logits = x @ lm_head.T                              # (B, T, 256)
  print("ids", ids.shape, "x", x.shape, "q_before", (x @ wq).shape, "q", q.shape)
  print("k", k.shape, "v", v.shape, "logits", logits.shape)
  ```
  - **Expected output (verified with `python3` + NumPy 2.5.4):**
    ```
    ids (2, 5) x (2, 5, 64) q_before (2, 5, 64) q (2, 5, 4, 16)
    k (2, 5, 2, 16) v (2, 5, 2, 16) logits (2, 5, 256)
    ```
  - **Labels to point at in the code:** `q = (x @ wq).reshape(B, T, H, D)` — "same 64 numbers per seat, split into 4 heads of 16"; `k = (x @ wk).reshape(B, T, KV, D)` — "only 2 KV heads: GQA's narrower turn."

- **Numbers:** `B = 2`, `T = 5`, `C = 64`, `H = 4`, `KV = 2`, `D = C // H = 16`, `vocab = 256`, `F = 176` — from `TINY` in `src/llama3/data.ts` and BRIEF § Canon. `ids` rows `[116, 104, 101, 32, 104]` ("the h") and `[97, 114, 98, 111, 114]` ("arbor") are the first ten bytes of `PROMPT` ("the harbor at dawn was"), split 5 + 5, verified with Python. Shapes `(2, 5)`, `(2, 5, 64)`, `(2, 5, 4, 16)`, `(2, 5, 2, 16)`, `(2, 5, 176)`, `(2, 5, 256)` verified by the snippet run (`q_before (2, 5, 64)` printed). Live toggles: B ∈ {1, 2}, T ∈ {3, 5}; all other axes fixed (64, 4, 16, 2, 176, 256). Check chips `(T, 64)`, `(T, 32)`, `(T, 176)`: 64 = C (row width), 32 = `KV × D = 2 × 16` (k/v width per seat), 176 = F (SwiGLU hidden) — from BRIEF matrix and `TINY`. RoPE is named only; its angle and θ = 500,000 are taught in Lesson 2.2.

- **Hand-drawn details:** (1) Pencil fold creases between panel columns and rows, with `fold` tick marks where the dashed route line bends. (2) Each sleeve is drawn as a half-open paper pocket with a pen-blue arrow from the tag stack labelled `shape tags slide in`. (3) Red pencil bracket around panel 4's `(B, T, KV, D)` with the note `KV = 2, copied twice later`. (4) Highlighter-yellow corner flag on the active panel lettered `you are here`, pinned by a small red pin head.

- **Avoid:** No GPT-2 1.2 props: no conveyor, suitcases, parcels, luggage tags, rubber-stamp tray, or station boards. Do not draw RoPE as changing any shape (it rotates inside `D`); never offer `(T, 64)` or `(T, 32)` as correct for `w_gate`; do not imply GQA stores repeated KV heads at projection time (only 2 KV heads live in `wk`/`wv`; repeating happens later). Do not present `x @ lm_head.T` as the full forward pass — `x` here is the residual row that keeps shape `(B, T, 64)` through both blocks. Keep B/T toggles text-labelled, never colour-only; do not make Next the only way to navigate.

- **Implementation hints:** `Ch1_2Shapes.tsx`; import `{ TINY }` from `../../data` (derive 64, 4, 2, 16, 176, 256 from `TINY.dModel`, `TINY.heads`, `TINY.kvHeads`, `TINY.headDim`, `TINY.hidden`, `TINY.vocab`), `{ Toggle }` from `../../../components/Toggle`, seeded rough helpers from `../../../lib/rough` (`roughLine`, `roughRect`, `roughArrow`; stable seeds `ll12-route-1` … `ll12-fold-1` …), `usePrefersReducedMotion` from `../../../home/useReducedMotion`, and `CodeBlock` from `../../../gpt2/kit/CodeBlock` (label `shapes.py`, exact output) with `{ Py, ShapeTag, MarginNote }` from `../../../gpt2/kit/ui` as needed. Pure helpers in `parts.tsx`: `PANELS` array `{id, name, formula, symbolic, job}` and `shapeFor(panel, b, t)`; state `{b: 1 | 2, t: 3 | 5, active: 1..6, reached: 1..6, checkPick: "(T, 64)" | "(T, 32)" | "(T, 176)" | null}`. `Next panel →` flips to `Start over` at panel 6; Start over sets `active = 1` only (tags stay), Reset strip restores `b = 2, t = 5, active = 1, reached = 1`. Tag slide and pin travel use CSS transforms gated by `usePrefersReducedMotion()` and `@media (prefers-reduced-motion: no-preference)`; render panel status through one template that substitutes `shapeFor(active, b, t)` so toggled shapes are announced correctly. The check strip renders a dotted sleeve `(T, __)` plus three `<button>` chips, independent of b/t. CSS lives in `lesson.css`; root `container-type: inline-size`; `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)`; every class `.ll1-`, every keyframe `ll1-`; keep scene status and check feedback in separate `aria-live="polite"` nodes.

---

## 1.3 — Blueprint · "Tiny Llama, 125,248 numbers."

- **Intro (one line, shown under the title):** Here is every part of Tiny Llama spread flat: 125,248 numbers, two layers, and every Llama 3 trick in miniature.

- **Why this, now:** With the token shelf and the shape road in hand, the learner can read a full parts list without intimidation. Weighing the same six part kinds at Tiny and 8B scale shows where parameters actually live, and that "which part is heavier?" flips between the two sizes, while the part kinds return in Lessons 2–4 and are trained in Lesson 5 so the rest of the course feels like assembly rather than mystery.

- **Main visual:** Hardware workbench with parts tray and live balance scale (open paper; the shallow wooden parts tray is the chapter's single container panel; the scale, controls, ledger and silhouette check sit on open paper — no outer frame around the bench and no nested boxes).
  - **608px:** Top centre: a brass **balance scale** — a painted central post on a small foot, a horizontal brass beam (tilting up to ±10°), and two shallow pans hanging from the beam ends by pencil strings: **pan A** (left) and **pan B** (right). Each pan stays level regardless of beam tilt. Above each pan hangs a paper tag (a button while the pan holds a part; plain text `empty` otherwise) naming its part and exact count (`emb · 16,384`); a pencil pointer labelled `heavier` points at the lower pan; when balanced it points at the centre post and carries a small `level` tag. Below the scale: a control strip — two pan-selector `<button>`s `pan A` / `pan B` (`aria-pressed`, active pan also carries a yellow paper tag `loading →`), a `clear pans` button (≥44px), and a two-button mode switch `Tiny` | `Llama 3 8B` (`aria-pressed`). Below left: the **parts tray**, a shallow wooden tray holding six numbered part blocks in 3 columns × 2 rows. Each block is a `<button>` (≥48px tall) with number badge, part name, arithmetic line and count in mono, e.g. `4 · layer SwiGLU trio` / `3 × 64 × 176 = 33,792`. A small brass `on pan` tag marks any part currently seated on a pan. Below right (open paper): the **parts ledger**, written in pencil with the active mode's numbers:
    - Tiny: `emb 16,384` · `lm_head 16,384` · `2 × layer 92,416` with sub-line `one layer: attn 12,288 + SwiGLU 33,792 + norms 128 = 46,208` · `g_f 64` · total plate `TOTAL 125,248 PARAMETERS` · margin notes `no biases anywhere` · `untied head: two tables` · `float32: 489.25 KiB`.
    - Llama 3 8B: `emb 525,336,576` · `lm_head 525,336,576` · `32 × layer 6,979,584,000` with sub-line `one layer: attn 41,943,040 + SwiGLU 176,160,768 + norms 8,192 = 218,112,000` · `g_f 4,096` · total plate `TOTAL 8,030,261,248 PARAMETERS` · margin notes `no biases anywhere` · `untied head: two tables` · `BF16: 16.06 GB`.
    - Pencil note at the ledger head: `layer = attn + SwiGLU + norms`.
  - **Complete static pose (initial, Tiny mode):** Pan A holds `emb` (`256 × 64 = 16,384`); pan B holds `layer attn` (`12,288`); beam tilted −10° (left pan lower) with `heavier` at pan A; active pan = pan A; all six part blocks show Tiny arithmetic; ledger totals 125,248.
  - **8B mode pose:** The same two seated parts swap to 8B counts (`emb` 525,336,576 vs `layer attn` 41,943,040); part blocks and ledger swap to 8B arithmetic and total 8,030,261,248; beam stays left-heavy.
  - **Motion (no-preference):** Loading or clearing a pan tips the beam to its new angle (280ms ease-out) while the pans slide vertically to stay hanging; the mode switch cross-fades numbers (160ms) and re-tips the beam. Under `prefers-reduced-motion: reduce`, beam, pans, tags and numbers jump to the new state instantly with no cross-fade.
  - **480px:** Scale centred top; control strip wraps to two rows; tray 2 columns × 3 rows; ledger drops below the tray at full width; check silhouettes side by side.
  - **350px:** Pans shrink to ~96px; tray becomes a single column of six full-width blocks; mode switch and pan selectors go full width; ledger single column with counts right-aligned; check silhouettes stack full-width.
  - **280px:** Scale beam spans content width with compact pans; six part blocks are full-width rows (number badge + name on line 1, count right-aligned, arithmetic wrapping beneath); ledger lines wrap without overflow; all buttons ≥44px; check silhouettes full-width stacked; no sideways scroll.

- **Interaction:**
  - **Initial state:** Tiny mode; pan A = `emb` 16,384; pan B = `layer attn` 12,288; beam left-heavy; active pan A; scene live status: "Pan A: emb, 16,384. Pan B: layer attn, 12,288. Pan A is heavier."
  - **Controls:** (1) Six numbered part `<button>`s in the tray (`aria-pressed` true while on a pan). (2) Each loaded pan's paper tag is also a `<button>` (≥44px, aria-label `Take emb off pan A`, with part and pan substituted); an empty pan's `empty` tag is plain text. Plus pan-selector buttons `pan A` / `pan B` (`aria-pressed`). (3) `clear pans` button. (4) Mode switch buttons `Tiny` / `Llama 3 8B` (`aria-pressed`).
  - **State transitions:**
    - **Pan-status sentence:** both pans empty → "Both pans empty. Balanced."; otherwise `"Pan A: {part or empty}{, count}. Pan B: {part or empty}{, count}. {heavier}"`, where an empty pan reads `empty` with no count and `{heavier}` is "Pan A is heavier.", "Pan B is heavier.", or "Balanced." when counts match.
    - *Tap part P in the tray (P not on a pan):* loads P into the active pan, replacing any part already there (which comes off that pan and loses its `on pan` tag); active pan flips to the other pan automatically. Live status follows the pan-status sentence, e.g. "Pan A: layer SwiGLU trio, 33,792. Pan B: layer attn, 12,288. Pan A is heavier."; equal counts (e.g. `emb` vs `lm_head`) → "... Balanced."; empty other pan → "Pan A: layer SwiGLU trio, 33,792. Pan B: empty. Pan A is heavier."; both empty → "Both pans empty. Balanced."
    - *Tap a loaded pan tag or a tray block already on a pan:* takes that part off its pan (its tray block loses the `on pan` tag and returns to unpressed); beam re-tips; active pan unchanged; live status follows the pan-status sentence (or "Both pans empty. Balanced." when the last part leaves).
    - *Tap pan A / pan B:* sets the active pan for the next load; no beam change; status: "Pan A selected. Tap a part to load it." / "Pan B selected. Tap a part to load it."
    - *Tap `clear pans`:* both parts leave their pans, beam level; status: "Both pans empty. Balanced."
    - *Tap `Llama 3 8B`:* swaps every part block, ledger line and total plate to 8B numbers; pans keep their part identities with new counts; beam re-tips; status: "Llama 3 8B mode: 8,030,261,248 parameters. " followed by the pan-status sentence (with default pans: "Pan A: emb, 525,336,576. Pan B: layer attn, 41,943,040. Pan A is heavier.").
    - *Tap `Tiny`:* swaps back to Tiny numbers; status: "Tiny mode: 125,248 parameters. " followed by the pan-status sentence (with default pans: "Pan A: emb, 16,384. Pan B: layer attn, 12,288. Pan A is heavier.").
  - **Beam rule:** `tilt = leftHeavy ? -10 : rightHeavy ? 10 : 0` degrees; pan A count > pan B count → left-heavy; empty pan counts 0; equal counts → level with `level` tag. Pans translate vertically with the beam ends (drop ≈ beamHalf × sin 10°, about 27px at 608px, scaling with container width).
  - **Part blocks (Tiny / 8B exact numbers from `TINY` and `LLAMA3_8B`):**
    1. `emb` — `256 × 64 = 16,384` / `128,256 × 4,096 = 525,336,576`
    2. `lm_head` — `256 × 64 = 16,384` / `128,256 × 4,096 = 525,336,576` · tag `separate, untied`
    3. `layer attn` — `wq 4,096 + wk 2,048 + wv 2,048 + wo 4,096 = 12,288` / `wq 16,777,216 + wk 4,194,304 + wv 4,194,304 + wo 16,777,216 = 41,943,040` · tags `4 Q / 2 KV heads` / `32 Q / 8 KV heads`
    4. `layer SwiGLU trio` — `3 × 64 × 176 = 33,792` / `3 × 4,096 × 14,336 = 176,160,768` · tag `w_gate + w_up + w_down`
    5. `layer norms` — `g1 + g2 = 2 × 64 = 128` / `g1 + g2 = 2 × 4,096 = 8,192`
    6. `final norm` — `g_f = 64` / `g_f = 4,096`
  - **Keyboard / tap:** All controls are native buttons in DOM order; Enter/Space activates. Shared dashed pen-blue focus ring; every target ≥44px. No drag: tap/tab only. One `aria-live="polite"` scene status node, separate from the check's feedback node.

- **Copy:**
  - *Intro (body font, shell):* Here is every part of Tiny Llama spread flat: 125,248 numbers, two layers, and every Llama 3 trick in miniature.
  - *Hand line above the scale:* `Load two parts, watch the beam tip.`
  - *Body paragraph 1:* Tiny Llama uses the same parts list as Llama 3, shrunk to fit a laptop: raw bytes, two layers, no biases, untied head.
  - *Body paragraph 2:* Weigh anything against anything. At Tiny size one SwiGLU trio outweighs the embedding table; at 8B, embeddings win.
  - *Bridge to Lesson 2:* Next, Lesson 2 opens part 1: each token id pulls one 64-number row from emb.
  - *Diagram labels (excluded from prose word count):* `parts tray` · `parts ledger` · `pan A` · `pan B` · `loading →` · `clear pans` · `heavier` · `level` · `empty` · `Tiny` · `Llama 3 8B` · `on pan` · `layer = attn + SwiGLU + norms` · `no biases anywhere` · `untied head: two tables` · `separate, untied` · `w_gate + w_up + w_down` · `4 Q / 2 KV heads` · `32 Q / 8 KV heads` · `TOTAL 125,248 PARAMETERS` · `TOTAL 8,030,261,248 PARAMETERS` · `float32: 489.25 KiB` · `BF16: 16.06 GB` · ledger arithmetic lines from the Main visual.
  - *Prose word count:* 83 words (intro 20 + hand line 7 + body paragraphs 41 + bridge 15).

- **Check yourself:**
  - **Format:** Two cardboard silhouette cut-outs pinned along the bench edge under the tray (tap a silhouette; no frame, no quiz card). 608px and 480px side by side; ≤350px stacked full-width; ≤280px full-width stacked.
  - **Placement:** Directly below the tray and ledger, above the bridge paragraph.
  - **Prompt (body font):** `Tiny Llama: tap the heavier silhouette.`
  - **Options (native buttons, ≥56px tall, each showing a drawn part silhouette plus arithmetic):**
    - **A silhouette:** one wide slab outline — `emb` — `256 × 64 = 16,384`
    - **B silhouette:** three stacked thin slabs — `one layer's SwiGLU trio` — `3 × 64 × 176 = 33,792`
  - **Correct answer:** Silhouette B. A mint hand-drawn tick stamp lands on silhouette B; body-font reveal under the cut-outs: "B. At Tiny size the trio weighs 33,792 against emb's 16,384. Flip to 8B and it reverses: emb 525,336,576 outweighs one layer's SwiGLU trio 176,160,768."
  - **Miss on silhouette A (hand nudge printed under the cut-outs with a small drawn pencil arrow, no red X, no "Wrong"):** "Three 64×176 slabs total 33,792 — more than emb's 16,384." Silhouette A stays pressable, and the scale above stays usable for checking.
  - **Retries and live region:** Both silhouettes remain enabled. Each tap announces its nudge or reveal through the check's `aria-live="polite"` node; the mint stamp and reveal persist once B is chosen, and tapping A afterwards does not clear them (it re-announces the solved reveal). Keyboard: Tab to A and B, Enter/Space picks; focus stays on the pressed silhouette.

- **Python snippet:** `llama3/config.py` (14 lines including blank, pure Python).
  ```python
  def count_params(vocab, cfg):
      C, H, KV, D, F, L = (cfg[k] for k in ("C", "H", "KV", "D", "F", "L"))
      assert D == C // H
      emb = lm_head = vocab * C                       # untied: two separate tables
      attn = C * C + 2 * (C * KV * D) + C * C          # wq, wk, wv, wo (no biases)
      ffn = 3 * C * F                                  # w_gate, w_up, w_down
      layer = attn + ffn + 2 * C                       # + g1, g2
      total = emb + lm_head + L * layer + C            # + final norm g_f
      return {"emb": emb, "lm_head": lm_head, "attn": attn, "ffn": ffn, "layer": layer, "total": total}

  tiny = count_params(256, dict(C=64, H=4, KV=2, D=16, F=176, L=2))
  llama = count_params(128256, dict(C=4096, H=32, KV=8, D=128, F=14336, L=32))
  print("Tiny:", tiny)
  print("8B:", llama)
  ```
  - **Expected output (verified with `python3` 3.15, pure Python):**
    ```
    Tiny: {'emb': 16384, 'lm_head': 16384, 'attn': 12288, 'ffn': 33792, 'layer': 46208, 'total': 125248}
    8B: {'emb': 525336576, 'lm_head': 525336576, 'attn': 41943040, 'ffn': 176160768, 'layer': 218112000, 'total': 8030261248}
    ```
  - **Labels to point at in the code:** `emb = lm_head = vocab * C` — "untied head: two separate tables, both counted"; `layer = attn + ffn + 2 * C` — "norms are single vectors g1 and g2, and Llama 3 has no biases."

- **Numbers:** All from `TINY` and `LLAMA3_8B` in `src/llama3/data.ts` and BRIEF § Canon, re-verified by `config.py`. Tiny: `emb` 256 × 64 = 16,384; `lm_head` 256 × 64 = 16,384; `wq` 64 × 64 = 4,096, `wk` 64 × 32 = 2,048, `wv` 64 × 32 = 2,048, `wo` 64 × 64 = 4,096 → attn 12,288; SwiGLU 3 × (64 × 176 = 11,264) = 33,792; norms g1 + g2 = 128; one layer 12,288 + 33,792 + 128 = 46,208; 2 layers 92,416; `g_f` 64; total 16,384 + 16,384 + 92,416 + 64 = 125,248; float32 125,248 × 4 = 500,992 bytes = 489.25 KiB (binary KiB, 1,024 bytes). 8B: `emb` = `lm_head` 128,256 × 4,096 = 525,336,576; attn wq 16,777,216 + wk 4,194,304 + wv 4,194,304 + wo 16,777,216 = 41,943,040; SwiGLU 3 × 58,720,256 = 176,160,768; norms 8,192; layer 218,112,000; 32 layers 6,979,584,000; `g_f` 4,096; total 8,030,261,248; BF16 16.06 GB decimal (`LLAMA3_8B.bf16GB`). Check values: emb 16,384 vs SwiGLU trio 33,792; at 8B emb 525,336,576 vs trio 176,160,768 (BRIEF verified anchors). Beam tilt ±10°, transition 280ms; drop ≈ beamHalf × sin(10°).

- **Hand-drawn details:** (1) Pencil pointer labelled `heavier` aimed at the lower pan; when balanced it aims at the centre post and carries a small `level` tag. (2) Yellow paper tag `loading →` clipped to the active pan selector. (3) Pencil double-underline beneath the total plate, with each loaded part's ledger line highlighted by a yellow highlighter stroke (no strike-through; the ledger still adds up). (4) Red pencil margin notes `no biases anywhere` and `untied head: two tables`; a brass `on pan` tag on any seated part block.

- **Avoid:** No GPT-2 1.3 exploded blueprint sheet, drag-to-order slips, or route-stub footer; no `WHAT WE'LL TRAIN` stamp; not 6.2's drafting table (no sliders, calipers or slide rule). Do not draw the parts tray inside a second bordered workbench frame. Never call Tiny Llama the separate 1.1B TinyLlama project; never round 8B to "8 billion exactly" (it is 8,030,261,248); do not omit `g1`/`g2` from a layer or `g_f` from the total; do not imply Tiny and 8B share weights (they share the parts list only); never hide counts behind hover.

- **Implementation hints:** `Ch1_3Blueprint.tsx`; import `{ TINY, LLAMA3_8B, fmt }` from `../../data`. Export `PARTS` in `parts.tsx` derived from `TINY` and `LLAMA3_8B`: `[{id, num, name, tinyTag?, bigTag?, tiny: {arith, count}, big: {arith, count}}]` — build arithmetic strings from constants (e.g. `` `${fmt(TINY.vocab)} × ${TINY.dModel} = ${fmt(TINY.emb)}` ``) so no hand-retyped number drifts, and assert the derived `total` equals `TINY.params` and `LLAMA3_8B.params`. State: `{mode: "tiny" | "big", panA: PartId | null, panB: PartId | null, activePan: "A" | "B", checkPick: "A" | "B" | null, solved: boolean}`. Add a pure `panStatus(mode, panA, panB)` helper returning the exact pan-status sentence for the scene's `aria-live="polite"` node; derive `tilt` from its counts (zeros for empty pans) and scale pan drop with a CSS variable or SVG viewBox so the beam stays proportional at every width. Ledger lines map over `PARTS` with the layer sub-row expanded; `fmt` only for integer counts; render KiB as `(TINY.params * 4 / 1024).toFixed(2)` and GB as `LLAMA3_8B.bf16GB.toFixed(2)`. Render the snippet with `CodeBlock` from `../../../gpt2/kit/CodeBlock` (label `config.py`, exact output) and use `{ Py, ShapeTag, MarginNote }` from `../../../gpt2/kit/ui` as needed. Seeded rough helpers from `../../../lib/rough` draw scale, tray and blocks (`ll13-post`, `ll13-beam`, `ll13-pan-a`, `ll13-tray`). Import `usePrefersReducedMotion` from `../../../home/useReducedMotion`; it gates beam/pan transitions and the number cross-fade, and all CSS transitions/keyframes sit inside `@media (prefers-reduced-motion: no-preference)`. CSS lives in `lesson.css`; root `container-type: inline-size` with `@container (max-width: 480px)`, `@container (max-width: 350px)`, `@container (max-width: 280px)`; every class `.ll1-`, every keyframe `ll1-`. Silhouette check uses `<button>`s with its own `aria-live="polite"` feedback node, separate from the scene status.
