# Lesson 1 — The prediction machine  (tab: "Next token")

**Promise:** A language model has exactly one job — guess the next token — and this lesson traces the whole chain from text to tokens to shaped arrays to the 120,576-parameter Tiny GPT-2 we will build.

**Story:** Lesson 1 is the map before the hike. 1.0 frames the single job — given some text, output odds over what comes next — and shows that the model hands back a distribution, not a verdict. 1.1 asks how text becomes discrete pieces at all, running real byte-level BPE on a toy corpus so "token" stops being a buzzword. 1.2 sends a batch of token IDs down a miniature pipeline so every later chapter's shapes (`ids (B, T)`, `x (B, T, C)`, `logits (B, T, vocab)`) already feel familiar. 1.3 lays out the complete exploded Tiny GPT-2 blueprint and the six-lesson route, so every part the learner meets later already has a home on the sheet.

**Visual world:** Four physically different workshop scenes on the shared Field Notes paper (`#FBF7EE`), desk (`#ECE3D0`), ink (`#23201C`) and pencil (`#6E675E`), with pen-blue (`#2F5D8C`) arrows and construction lines, marker-red (`#C8462F`) callouts and stamps, highlight yellow (`#F6D64A`) for "you are here", and mint (`#BFE3C6`) for confirmations. 1.0 is a night-shift railway switchyard with brass levers, rails and a printed ticket. 1.1 is a bead-string workbench with a brass merge press and a chalk tally board. 1.2 is a luggage conveyor with suitcases and manila shape tags on string. 1.3 is a fold-out workshop blueprint with an exploded stack, a manila parts tray and a red rubber stamp. No torn-paper question box, no bordered QuizCard, no sticky-note selection panel.

**Code thread:** Four small files under `gpt2/`: `next_token.py` (canonical logits → softmax → weighted draw), `bpe.py` (`train_bpe` merge/encode loop), `shapes.py` (`wte[ids]`, `x @ wte.T`, stable softmax), `config.py` (`count_params` for Tiny GPT-2 and GPT-2 small). This lesson fixes the vocabulary reused verbatim in Lessons 2–6: `ids (B, T)`, `x (B, T, C)`, `logits (B, T, vocab)`, and the parameter names `wte, wpe, ln_1, c_attn, c_proj, ln_2, c_fc, ln_f`.

**Real result by the end:** A learner who can explain and run the whole outer loop: compute the canonical six-way next-token distribution from logits (` mat` at 0.428), speak the byte-level BPE merge loop and its leading-space rule (`" token"` ≠ `"token"`), state the shape at every stop of the pipeline for a `(2, 5)` batch, and run `count_params` to get 120,576 for Tiny GPT-2 and 124,439,808 for GPT-2 small.

---

## 1.0 — Next token · "It only guesses the next token."

- **Intro (one line, shown under the title):** A language model does one thing, over and over: read the text so far and guess what comes next.

- **Why this, now:** Everyone has met autocomplete; naming its single job turns GPT-2 from magic into an elaboration of one question. The six-candidate odds table shown here is the canonical distribution reused in Lessons 4.3, 5.0, 5.1 and 6.0, so meeting it first as a picture makes the later maths feel like an old friend.

- **Main visual:** Night-shift railway switchyard on open paper (no panel around it).
  - **608px:** A single track enters from the left carrying a flatbed railcar whose side is a paper strip lettered in the hand face: `the cat sat on the ___`. A small signal post stands beside it. At centre is a brass switch lever; from it six tracks fan rightward to six station boards, top to bottom: `mat`, `rug`, `floor`, `sofa`, `bed`, `moon`.
  - **Initial pose:** All six rails are identical thin double lines with sleepers; every station board carries a paper tag reading `?`. The switch lever is upright.
  - **Revealed pose (after any branch is chosen or "Show odds" is switched on):** Track rails widen to `2 + 14 × p` px (mat 8.0, rug 5.3, floor 4.2, sofa 3.3, bed 2.8, moon 2.4). Tags drop onto the boards reading `0.428`, `0.235`, `0.157`, `0.096`, `0.058`, `0.026`. A tall buffer stop is drawn at the end of `mat`'s track, a tiny stub for `moon`.
  - **Completion ticket:** Below the yard sits a torn paper ticket strip (caption in pencil: "completion ticket"). Empty state shows a dotted blank: `the cat sat on the ______`. After a branch is chosen it prints `the cat sat on the mat.` with the chosen word underlined in marker-red and a small round rubber stamp beside it: `next token: mat` (text inside the stamp follows the chosen word).
  - **Pen notes:** Arrow from the prompt car to the switch, hand-lettered `the only input`. Red curly bracket spanning the six tag positions, `six possible next words`. After the reveal, an arrow to the `mat` track: `busiest line = highest odds`.
  - **Motion (no-preference):** Choosing a branch pivots the lever 120ms, the railcar rolls along the chosen curve (~450ms ease-in-out) leaving a short pencil motion line, tags drop in with a 70ms stagger, ticket text prints at once. "Roll the switch" reuses the same travel. Under `prefers-reduced-motion: reduce`, the lever and car jump to the chosen board instantly, rail widths and tags appear without stagger, and all information is identical because every percentage is printed as text.
  - **350px:** The yard rotates to a vertical fan. Prompt car at top, switch lever beneath it, then six stacked rows: station board + word on the left, a horizontal rail bar (thickness `4 + 40 × p` px) in the middle, percentage tag on the right. Initial state shows `?` and equal thin bars. Ticket strip stays full-width below.
  - **280px:** Tracks become six full-width tap rows (min-height 44px): word, `?`/percentage, and a 4–14px rail bar. The railcar shrinks to a small red marker beside the chosen row; the prompt strip sits above the rows. No horizontal scroll, no target under 44px.

- **Interaction:**
  - **Initial state:** Railcar at the switch; switch lever; six branch buttons (`mat`, `rug`, `floor`, `sofa`, `bed`, `moon`); "Show odds" toggle off; ticket blank; `aria-live="polite"` region reads: "Pick a branch."
  - **Controls:** (1) Six station boards, each a `<button>` positioned over its SVG board (not SVG-only) with `aria-label="Send the train to 'mat'"`. (2) A sketched light-switch toggle labelled **Show odds** (`aria-pressed`). (3) A doodled push-button labelled **Roll the switch** that samples one branch using the canonical probabilities.
  - **Transitions:**
    - *Choose branch i:* lever turns toward track `i`; car moves there; "Show odds" flips on; rails widen; all six tags drop; ticket prints `the cat sat on the <word>.` and stamp updates; `aria-live` feedback per branch:
      - `mat`: "0.428 — the busiest line. 'mat' fits best."
      - `rug`: "0.235 — second busiest. A rug works fine on a floor."
      - `floor`: "0.157 — likely and grammatical, just less common here."
      - `sofa`: "0.096 — a believable next word; a quieter branch."
      - `bed`: "0.058 — possible, if the cat is sleepy."
      - `moon`: "0.026 — a long shot, not a zero. Unlikely is not forbidden."
    - *Toggle "Show odds" on/off:* reveals or hides tags and rail widths without moving the car or clearing the ticket. When hidden after a pick, rails return to equal width and tags show `?`; tickets stay.
    - *Roll the switch:* draws branch `i` with probability `p_i`, routes the car there, prints the ticket, sets feedback: "Chance picked 'floor' (p 0.157). Low tracks still get trains." (word and probability substituted). If the draw repeats the current branch, the tag pulses once and the same line is announced. No loss, no "wrong" state. Draws use `Math.random()` in the browser; the Python snippet uses `default_rng(0)` so its printed roll (`rug`) is repeatable.
  - **Keyboard / tap:** Station boards and both buttons are native buttons in DOM order with the shared 2.5px dashed pen-blue `:focus-visible` ring. Enter/Space chooses a branch or toggles odds. No drag or hover-only affordance; every piece of the diagram has a text equivalent in tags and ticket.

- **Copy:**
  - *Intro (body font):* A language model does one thing, over and over: read the text so far and guess what comes next.
  - *Hand line above the yard (hand face):* Send the train down one branch.
  - *Arrow notes (hand face):* `the only input` · `six possible next words` · `busiest line = highest odds`
  - *Controls (hand face labels):* Show odds · Roll the switch
  - *Body paragraph 1 (shown under the diagram):* It doesn't hand you one word. It hands you six odds — `mat` 0.428, `moon` 0.026 — then picks.
  - *Body paragraph 2:* That's GPT-2's whole job: text in, next-word odds out. Everything else in the machine makes those odds less wrong.
  - *Bridge at end of chapter (to 1.1):* First, the machine needs a clean way to cut text into tokens.
  - *Ticket caption (pencil, small):* completion ticket. Words shown as `" mat"` in code labels use a leading space because GPT-2 tokens keep the space attached (see 1.1).

- **Check yourself:**
  - **Format:** Taped margin flap — click-to-reveal prediction (no options, no quiz card).
  - **Placement:** Right margin at 608px (a paper flap taped at the top edge, pencil curl on its corner); below the ticket at ≤390px, full content width.
  - **Prompt (hand face on the flap front, 7 words):** Same five words twice — same six odds?
  - **Tap/Enter on flap:** lifts the flap (180ms rotate; instant under reduced motion) and reveals in body font: "Yes — identical. The model only multiplies numbers; nothing is random unless you roll the switch. For another ending, change the prompt or sample (Lesson 6)."
  - **Gentle nudge (edge note printed under the flap back):** "If you guessed a new ending: randomness enters only when you roll the switch."
  - **Answer:** Same odds every time for the same prompt and weights; variation requires a different prompt or sampling. `aria-expanded` on the flap button; `aria-live="polite"` announces the reveal. Lifting again closes it.

- **Python snippet:** `gpt2/next_token.py` (9 lines, NumPy only).
  ```python
  import numpy as np

  words  = [" mat", " rug", " floor", " sofa", " bed", " moon"]
  logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # one raw score per candidate
  probs  = np.exp(logits - logits.max())              # subtract max for stability
  probs /= probs.sum()                                # six odds, summing to 1
  print(words[probs.argmax()], np.round(probs, 3))    # top pick: " mat"
  rng = np.random.default_rng(0)
  print("roll:", words[rng.choice(len(words), p=probs)])  # let chance pick
  ```
  - **Expected output (verified with `python3` + NumPy):**
    ```
     mat [0.428 0.235 0.157 0.096 0.058 0.026]
    roll:  rug
    ```
  - **Labels to point at in the code:** `probs /= probs.sum()` — "raw scores in, six odds out"; `rng.choice(len(words), p=probs)` — "the model hands you weights; a draw turns them into one word".

- **Numbers:** Prompt `"the cat sat on the"`; tokens `[" mat", " rug", " floor", " sofa", " bed", " moon"]`; logits `[3.0, 2.4, 2.0, 1.5, 1.0, 0.2]`; probabilities `[0.428, 0.235, 0.157, 0.096, 0.058, 0.026]` (sum 1.0, verified); argmax `" mat"`; rail widths `2 + 14p` px at 608px and `4 + 40p` px bar at small widths; seeded draw with `default_rng(0)` returns `rug`. All canonical values come from `design/gpt2/BRIEF.md` § "One canonical next-token distribution" and were re-derived here with NumPy.

- **Hand-drawn details:** (1) Pen-blue arrow from the prompt car to the switch labelled `the only input` — the model gets nothing else. (2) Red curly bracket over the six branch positions labelled `six possible next words`. (3) Marker-red underline on the chosen word in the ticket plus a round rubber stamp `next token: mat` (word updates). (4) Pencil tally along the bottom edge of the yard: `0.428 + 0.235 + 0.157 + 0.096 + 0.058 + 0.026 = 1`, written as a check that the branches account for every possibility.

- **Avoid:** Do not imply the model "believes" or "understands"; do not say it always outputs `mat` (that is the greedy pick, and sampling is Lesson 6); do not show randomness coming from the model itself — only "Roll the switch" rolls dice. Do not reuse Book 01's torn-paper sticky-note hook or the "guess first" QuizCard; do not teach the softmax formula here beyond "raw scores in, odds out"; do not draw token labels without the leading-space dot/box, or the 1.1 reveal will look like a contradiction.

- **Implementation hints:** `Ch10NextToken.tsx`; export `CANONICAL` (tokens, logits, probs) from a shared `src/gpt2/data.ts` so 4.3, 5.0, 5.1 and 6.0 import the same numbers. Render the yard as one seeded rough.js SVG (straight prompt rail, six cubic/quadratic Béziers, station boards) with real HTML `<button>` elements absolutely positioned on the boards for focus and hit areas. Track width from `2 + 14 * p`; on narrow containers switch to the vertical list layout via container query. `useReducedMotion()` disables car travel and tag stagger. Announce state changes via one `aria-live="polite"` status node. Seedable PRNG helper optional for classroom demos; default to `Math.random`.

---

## 1.1 — BPE · "Cut text into tokens."

- **Intro (one line, shown under the title):** GPT-2 can't read letters. A tokenizer cuts text into tokens from a fixed dictionary.

- **Why this, now:** After 1.0's "next word" picture, the learner needs to know what a "word" even is to the model. Byte-level BPE explains why GPT-2 has 50,257 tokens, why `" token"` (leading space) and `"token"` are different tokens, and why a small byte-level lab model is a fair stand-in that trains on a laptop.

- **Main visual:** The merge press — a toy bead-string workbench on open paper.
  - **608px:** A wooden tray holds three bead-string columns: `" low"` ×3, `" lower"` ×2, `" lowest"` ×1 (each column shows one string plus a hand-lettered count tag `×3`, `×2`, `×1`). Each base symbol is a round wooden bead with its letter in the hand face; the leading space is a small pen-blue open-box spacer bead `␣` wired first on every string. To the right sits a brass press arm (lever + heavy block) on a rivet, resting raised. Below the strings, a chalk tally board lists current neighbouring pairs in **first-seen order** (left to right, never sorted by count), each as a chip: the two beads joined by `+`, tally marks, and a digit count. A tape label on the board frame reads: `tie? leftmost wins`.
  - **Fusion:** When the learner picks the winning chip, the press arm swings down (180ms) over the tray; every matching adjacent bead pair in every column clamps into one **charm** — a wider brass-capped capsule showing the fused label (e.g. `␣l`, later `␣low`). The tally board recomputes with the new symbols. A small counter in the corner: `merge 1 of 7`, and `vocabulary: 8 → 15`.
  - **Initial pair board (step 1, first-seen order):** `␣ + l` 6 · `l + o` 6 · `o + w` 6 · `w + e` 3 · `e + r` 2 · `e + s` 1 · `s + t` 1.
  - **Completion pose (after 7 presses):** Columns read `␣low`, `␣lower`, `␣lowest`, each a single charm. A mint stamp lands: `one charm per word`. A foot strip reads `31 bytes → 6 tokens`. Two pinned index cards appear below:
    - Card A (GPT-2): shows two beads strings side by side, `␣` bead + `token` charm vs `token` charm with no space bead, labelled `"␣token"` and `"token"`, and the line `256 bytes + 50,000 merges + 1 end-of-text token = 50,257 tokens`.
    - Card B (lab note): a small taped slip: `Tiny GPT-2 reads raw bytes (256 tokens) so training fits on a laptop.`
  - **Motion (no-preference):** press arm swings 180ms down and back; clamped beads pop to charm state with 60ms stagger; wrong pick: arm shudders 2px and returns without merging. `prefers-reduced-motion: reduce`: arm stays raised, state swaps instantly, every count and label identical.
  - **350px:** Bead columns stack vertically (three rows: string + count tag), tally chips wrap into a 2-column grid, the two GPT-2/lab cards stack full-width, press arm becomes a small hand icon beside the board heading.
  - **280px:** Each tally chip becomes a full-width 44px-tall row: pair on the left, tally marks in the middle, count on the right. Beads shrink to 22px; the three strings sit on three rows. Cards stack; text wraps, nothing scrolls sideways.

- **Interaction:**
  - **Initial state:** 8 base symbols (`␣, l, o, w, e, r, s, t`); columns `" low"` ×3, `" lower"` ×2, `" lowest"` ×1; pair chips in first-seen order with counts above; `merge 1 of 7`; `aria-live` instruction: "Tap the busiest pair."
  - **Controls:** Each tally chip is a `<button>` (Enter/Space or tap presses it). A small "Reset press" tool button (circular arrow doodle) returns to step 1.
  - **Rule (implemented as pure function):** count every adjacent symbol pair across all columns weighted by multiplicity. Winner = highest count; tie → the pair whose first occurrence appears earliest left-to-right across the corpus (columns in order: `" low"`, `" lower"`, `" lowest"`). Merging fuses all non-overlapping copies left-to-right in every column, adds the new symbol to the vocabulary strip, and advances the counter.
  - **Correct press sequence and exact feedback (after the 7 presses; feedback strings excluded from prose budget):**
    1. `␣ + l` ×6 → `␣l`. "Tied at 6 — leftmost wins. Fused: ␣l."
    2. `␣l + o` ×6 → `␣lo`. "Tied at 6 again — leftmost. Fused: ␣lo."
    3. `␣lo + w` ×6 → `␣low`. "␣low ×6. The space stays glued to the front."
    4. `␣low + e` ×3 → `␣lowe`. "␣lowe ×3. Not a word — and that's fine. Frequency decides."
    5. `␣lowe + r` ×2 → `␣lower`. "␣lower ×2. Now 'lower' is one charm."
    6. `␣lowe + s` ×1 → `␣lowes`. "Tied at 1 — ␣lowe + s is leftmost. Fused: ␣lowes."
    7. `␣lowes + t` ×1 → `␣lowest`. "Done: every word is one charm. 31 bytes became 6 tokens."
  - **Wrong-pick nudges (no state change, no penalty):**
    - Pick a count-6 pair that lost a tie (`l + o` or `o + w` at step 1; `o + w` at step 2): "Tied at 6, but `␣ + l` is seen first, left to right. It presses first."
    - Pick a lower-count pair (`w + e` at step 1 or 3, `e + r` at step 1, etc.): "Count the tallies: `w + e` has 3, `␣ + l` has 6. The press only fuses the busiest pair." (counts substituted from current board).
  - **After completion:** pair board is replaced by the vocabulary ledger (`8 base + 7 merges = 15 tokens: ␣, l, o, w, e, r, s, t, ␣l, ␣lo, ␣low, ␣lowe, ␣lower, ␣lowes, ␣lowest`) plus the said-aloud tiny-model note and GPT-2 `"␣token"` vs `"token"` cards. Reset restores the board.
  - **Keyboard / tap:** Every chip is a native button; focus ring shared 2.5px dashed pen-blue. After a correct press, focus moves to the newly added vocabulary chip (or stays on the board summary heading with `tabindex="-1"`), and `aria-live` announces the feedback. No drag needed.

- **Copy:**
  - *Intro (body font):* GPT-2 can't read letters. A tokenizer cuts text into tokens from a fixed dictionary.
  - *Hand line above the workbench:* Run the merge press.
  - *Body paragraph:* Byte-level BPE starts from raw symbols — letters and a space bead `␣`. Count neighbouring pairs, fuse the busiest, repeat.
  - *Diagram labels (hand face, excluded from prose budget):* `tie? leftmost wins` · `frequency, not spelling` · `␣lowe is a normal stop` · `space bead ␣ sticks to the front` · `one charm per word` · `31 bytes → 6 tokens` · `merge 1 of 7` · `vocabulary: 8 → 15`
  - *GPT-2 note (body font, pinned card A):* GPT-2 does 50,000 merges on 256 bytes, plus an end-of-text token: 50,257 tokens. Spaces stick to the front: `"␣token"` ≠ `"token"`.
  - *Card A sub-labels:* `"␣token"` (space bead + t-o-k-e-n) · `"token"` (no space bead) · `two different tokens` · `256 bytes + 50,000 merges + 1 end-of-text = 50,257` · pencil note: `GPT-2 prints the space bead as Ġ`.
  - *Lab note (card B, body font):* Tiny GPT-2 reads raw bytes (256 tokens) so training fits on a laptop.
  - *Bridge at end of chapter (to 1.2):* Tokens are IDs. Next, a batch of them becomes arrays.

- **Check yourself:**
  - **Format:** Spot-the-bug tally strip (tap the wrongly tagged row; not MCQ, no quiz card).
  - **Placement:** Directly under the workbench once the press is complete (or reachable at any time by a "Check the apprentice" tab that does not block the press); at 608px it sits beside the completed columns, at ≤390px below the cards.
  - **Hand micro-line:** Find the wrong tag.
  - **Prompt (body font):** Two presses in. Tap the pair the apprentice wrongly tagged 'press me'.
  - **Snapshot shown:**
    - Bead strips: `␣lo w` ×3 · `␣lo w e r` ×2 · `␣lo w e s t` ×1
    - Apprentice rows: `␣lo + w` — 6 tallies · `w + e` — 3 tallies, tagged with a red flag `press me: e loves w` · `e + r` — 2 · `e + s` — 1 · `s + t` — 1
  - **Answer:** Tap the `w + e` row (or its `press me` flag). Reveal: "Right — `␣lo + w` has 6 tallies, `w + e` only 3. Counts decide." A mint stamp `caught` lands on the row; the board shows the press fusing `␣lo + w` → `␣low`.
  - **Gentle nudge on tapping a correct row (e.g. `␣lo + w`):** "That pair really is the busiest — but the apprentice skipped it. Find the pair he wrongly tagged." Tapping correct rows never locks the check; retries are free and announced via `aria-live="polite"`.

- **Python snippet:** `gpt2/bpe.py` (18 lines, stdlib only).
  ```python
  from collections import Counter

  def train_bpe(words, n_merges):
      words, rules = [list(w) for w in words], []
      for _ in range(n_merges):
          counts = Counter(p for w in words for p in zip(w, w[1:]))
          pair, n = counts.most_common()[0]          # ties: first seen left to right
          rules.append(("".join(pair), n))
          for k, w in enumerate(words):              # fuse every copy of pair
              out, i = [], 0
              while i < len(w):
                  hit = w[i:i + 2] == list(pair)
                  out.append(w[i] + w[i+1] if hit else w[i]); i += 2 if hit else 1
              words[k] = out
      return rules, ["".join(w) for w in words]

  rules, toks = train_bpe([" low"]*3 + [" lower"]*2 + [" lowest"], 7)
  print(rules); print(toks)
  ```
  - **Expected output (verified with `python3`):**
    ```
    [(' l', 6), (' lo', 6), (' low', 6), (' lowe', 3), (' lower', 2), (' lowes', 1), (' lowest', 1)]
    [' low', ' low', ' low', ' lower', ' lower', ' lowest']
    ```
    (`' l'` begins with a real space — the `␣` bead. `Counter.most_common()` keeps first-seen order for equal counts, which matches the `tie? leftmost wins` rule.)
  - **Labels to point at in the code:** `counts.most_common()[0]` — "busiest pair; ties go to the pair seen first"; `hit = w[i:i + 2] == list(pair)` — "fuse every copy, in every word".

- **Numbers:** Corpus `" low" ×3 + " lower" ×2 + " lowest" ×1` = 6 words, 31 raw bytes (3×4 + 2×6 + 1×7) → 6 tokens. Base alphabet 8 symbols (`␣ e l o r s t w`); 7 merges → 15 token types. Merge sequence with counts: `␣l` 6, `␣lo` 6, `␣low` 6, `␣lowe` 3, `␣lower` 2, `␣lowes` 1 (tie-break over `s+t`), `␣lowest` 1 — verified by trace and the snippet. Spot-the-bug snapshot after two presses: `␣lo + w` 6, `w + e` 3, `e + r` 2, `e + s` 1, `s + t` 1. GPT-2: 256 raw byte tokens + 50,000 merges + 1 `<|endoftext|>` token = 50,257 vocab; leading space encoded as `Ġ` (drawn as `␣`). Tiny GPT-2 lab reads raw bytes 0–255 (vocab 256).

- **Hand-drawn details:** (1) Tape label on the tallies: `tie? leftmost wins`, with a tiny arrow to the leftmost tied pair. (2) Brass press arm with arrow note `press = fuse every copy`. (3) The `␣` spacer bead drawn as a dotted open box wired in front of each string, with arrow `sticks to the front`. (4) Red comparison bracket linking `"␣token"` and `"token"` on card A, stamped `two IDs`.

- **Avoid:** Don't let the tally board be sorted by count — that makes the primary interaction trivial; keep first-seen order so the learner reads tallies. Don't imply BPE merges meaningful morphemes or whole words (frequency only; `␣lowe` and `␣lowes` are honest intermediate charms). Don't say "256 + 50,000 = 50,257" without the `<|endoftext|>` token. Don't show `" token"` vs `"token"` without the visible space bead, and don't reuse Book 01's scissors/torn-paper sentence strip. Don't imply the lab model uses BPE — it reads raw bytes.

- **Implementation hints:** `Ch11Bpe.tsx` + pure `src/gpt2/bpe.ts` exporting `trainBpe(words, n)` returning per-step `{pair, count, wordsBefore, wordsAfter, tallyBoard}` traces computed at module load (mirror the Python tie-break: iterate pairs in first-seen order, choose `count > bestCount` only, never `>=`). Chips render in first-seen order. Components: `Bead` (letter / `SpaceBead` `␣`), `Charm` (capsule), `PressArm`, `TallyChip`, `Gpt2Card`. Keep focus after a press using a ref to the updated chip list or the live status; include a Reset tool. Cards A and B use body font; only short labels use the hand face.

---

## 1.2 — Tensors · "Everything is an array of numbers."

- **Intro (one line, shown under the title):** The model never sees words. It moves arrays down a line; every array wears its shape on a tag.

- **Why this, now:** Once text is IDs, the learner needs to see that "thinking" is shaped grids passing through operations whose shapes change predictably. Knowing three shapes — `(B, T)`, `(B, T, C)`, `(B, T, vocab)` — makes every later chapter's code readable, and a luggage-tag metaphor keeps the bookkeeping concrete before any linear algebra appears.

- **Main visual:** Shape-tag luggage run — a parcel conveyor with four stations on open paper.
  - **608px:** A pencil-drawn conveyor belt runs left to right through four stations: **IDs** (ticket window), **Lookup** (a small wall of `wte` pigeonholes with a `256 × 64` plaque), **Matmul** (a score press with a `64 → 256` pencil gauge), **Softmax** (a rack of 256 tiny envelopes). Two suitcase-shaped parcels (B = 2) ride the belt; the selected station is marked by a highlighter-yellow band behind it plus a pencil `▲ you are here` arrow (never colour alone). Each station carries its own pre-printed luggage tag showing its constant shape, so the whole chain reads at a glance: `(2, 5)` → `(2, 5, 64)` → `(2, 5, 256)` → `(2, 5, 256)`.
  - **Hanging station tag:** Below the belt hangs one large manila luggage tag on a string (the chapter's single slip-style panel, punched hole, no quiz frame) for the selected station. It holds: a big shape stamp, a one-line job in the hand face (≤ 10 words), a taped code slip in monospace, and a small contents diagram:
    - **IDs:** two rows of five luggage tags with the byte values `116 104 101 32 99` and `99 97 116 32 115`, with tiny pencil letters underneath: `t h e ␣ c` and `c a t ␣ s`.
    - **Lookup:** each of the five tags swapped for a strip of 64 pencil ticks; label `each ID → one row of 64 numbers`.
    - **Matmul:** each 64-tick strip passing through the gauge and fanning into a strip of 256 score ticks; label `64 numbers scored against 256 rows`.
    - **Softmax:** each 256-tick strip becomes 256 little filled envelopes with a seal `row sum = 1.000000`; pencil caption `untrained: every slot ≈ 0.004`.
  - **Margin note (pencil, taped to the right of Matmul):** `two blocks sit between Lookup and Matmul — shape stays (B, T, 64)`. A glossary pencil note at top margin: `tensor (n.): an array with a shape`.
  - **Motion (no-preference):** selecting a station slides a small red parcel marker along the belt (250ms ease-out) and thunks the shape stamp (100ms); contents ticks draw on. `prefers-reduced-motion: reduce`: marker jumps to the station, tag swaps instantly, no stamp thunk; all text and shapes are present.
  - **350px:** Conveyor rotates vertical — four stacked station tabs along a dashed chute line; the parcel marker sits beside the selected tab; the station tag opens directly below the selected stop, full width. All four constant shapes remain visible in the tabs (`(2,5)`, `(2,5,64)`, `(2,5,256)`, `(2,5,256)`).
  - **280px:** Station tabs become four full-width 44px rows labelled `IDs`, `Lookup`, `Matmul`, `Softmax` with their shape in small mono text; only the selected stop's tag and contents show beneath. The 2×5 contents grid wraps to two short rows; no horizontal scroll.

- **Interaction:**
  - **Initial state:** Station 1 (IDs) selected; parcel marker at IDs; station tag showing `ids` contents, shape `(B, T) = (2, 5)`, job and code line; `aria-live` region: "Station 1, IDs: shape (2, 5). Five plain integers per prompt — addresses, not meaning yet."
  - **Controls:** (1) Four station tabs in a roving-tabindex tablist (`role="tablist"`, Arrow Left/Right/Home/End move focus and select, Enter/Space selects; tap selects). (2) One doodled button under the tag: **Next station →**, which advances 1→2→3→4 and relabels to **Back to IDs** at station 4.
  - **Transitions:** Selecting station `k` moves the parcel marker (or jumps under reduced motion), swaps the tag, and announces via `aria-live="polite"`:
    1. **IDs** — shape stamp `(B, T) = (2, 5)` — hand job: `Two prompts, five integer tags each.` — code: `ids = np.array([[116, 104, 101, 32, 99], [99, 97, 116, 32, 115]])` — note: "Plain integers: row numbers in the vocabulary. No meaning yet."
    2. **Lookup** — shape stamp `(B, T, C) = (2, 5, 64)` — hand job: `Each ID picks one 64-number row.` — code: `x = wte[ids]` — note: "Each of the ten IDs swaps for one row of `wte`, the embedding table."
    3. **Matmul** — shape stamp `(B, T, vocab) = (2, 5, 256)` — hand job: `Every row is scored 256 ways.` — code: `logits = x @ wte.T` — note: "Each 64-number row is dotted with all 256 rows of `wte` — one raw score per possible next byte. In the full machine, two blocks rewrite the row before this stop; the shape is still `(B, T, 64)`. No bias on the tied head."
    4. **Softmax** — shape stamp `(B, T, vocab) = (2, 5, 256)` — hand job: `Scores become chances that add to one.` — code: `e = np.exp(logits - logits.max(-1, keepdims=True))` / `probs = e / e.sum(-1, keepdims=True)` — note: "Same shape, new meaning: every row of 256 is non-negative and sums to 1. Untrained, every slot sits near 1/256 ≈ 0.004; training is what makes one slot light up."
  - **Keyboard / tap:** Station tabs and the Next button are native controls with shared focus ring; no drag. Enter/Space on a tab selects it. Status changes announced in the polite live region; the tag region is `aria-labelledby` the active tab and `aria-live="polite"`.

- **Copy:**
  - *Intro (body font):* The model never sees words. It moves arrays down a line; every array wears its shape on a tag.
  - *Hand line above the belt:* Follow the parcel down the belt.
  - *Body paragraph 1:* Every stop changes values or shape, never secretly. Three shapes carry the whole course.
  - *Shape ribbon labels (mono + hand):* `ids (B, T)` → `x (B, T, C)` → `logits (B, T, vocab)` → `probs (B, T, vocab)`
  - *Body paragraph 2:* `B` prompts ride together; each has `T` positions. So `(B, T, vocab)` holds one row of 256 next-token odds per position, per prompt.
  - *Station hand labels:* `IDs` · `Lookup` · `Matmul` · `Softmax`; button: `Next station →` / `Back to IDs`; margin pencil notes: `two blocks sit between Lookup and Matmul — shape stays (B, T, 64)` · `tensor (n.): an array with a shape` · `each ID → one row of 64 numbers` · `64 numbers scored against 256 rows` · `row sum = 1.000000` · `untrained: every slot ≈ 0.004`.
  - *Bridge at end of chapter (to 1.3):* That is the shape journey, minus two blocks in the middle. Time to meet the machine.

- **Check yourself:**
  - **Format:** Rubber-stamp tray — fill-the-shape (press one of four rubber stamps onto a blank parcel tag).
  - **Placement:** Below the conveyor/tag, presented as a stamp rack on the desk (no bordered quiz panel): a blank tag with a dotted shape box and four wooden-handled stamps in a 2×2 tray.
  - **Hand micro-line:** Say the shape.
  - **Prompt (body font):** One prompt of 8 tokens, 64-wide. Leaving Matmul: stamp its shape.
  - **Stamps (options):** `(1, 8, 64)` · `(1, 8, 256)` · `(8, 64)` · `(1, 256)` — each a `<button>`.
  - **On press:** the chosen stamp leaves an ink impression on the blank tag and `aria-live` gives feedback; wrong impressions fade to a pencilled "try again" mark and the stamp returns to the tray (no penalty).
    - Correct `(1, 8, 256)`: mint ink impression; reveal: "Stamped: `(B, T, vocab) = (1, 8, 256)`. Matmul adds a 256-score row per position; softmax keeps that shape."
    - `(1, 8, 64)`: "That's the parcel arriving. Matmul scores each 64-number row against 256 vocabulary rows."
    - `(8, 64)`: "You dropped the batch slot — one prompt still keeps its leading 1: `(1, …)`."
    - `(1, 256)`: "That squeezed out the 8 positions. Every position gets its own 256 scores."
  - **Keyboard / tap:** stamps are native buttons in DOM order (one Tab stop each, Enter/Space presses); tray wraps 2×2 at 280px with ≥44px targets; focus stays on the tray so retries are immediate.

- **Python snippet:** `gpt2/shapes.py` (14 lines, NumPy only).
  ```python
  import numpy as np

  B, T, C, vocab = 2, 5, 64, 256
  rng = np.random.default_rng(0)
  wte = rng.normal(0, 0.02, (vocab, C))           # the embedding table (256, 64)
  ids = np.array([[116, 104, 101, 32, 99],        # bytes for "the c"   (2, 5)
                  [ 99,  97, 116, 32, 115]])      # bytes for "cat s"
  x      = wte[ids]                               # (2, 5, 64)   lookup
  logits = x @ wte.T                              # (2, 5, 256)  matmul
  e      = np.exp(logits - logits.max(-1, keepdims=True))
  probs  = e / e.sum(-1, keepdims=True)           # (2, 5, 256)  softmax
  print(ids.shape, x.shape, logits.shape, probs.shape)
  print(np.round(probs.sum(-1), 6).tolist())      # every row sums to 1
  print(round(float(probs.max()), 4), "vs 1/256 =", round(1/256, 4))
  ```
  - **Expected output (verified with `python3` + NumPy):**
    ```
    (2, 5) (2, 5, 64) (2, 5, 256) (2, 5, 256)
    [[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
    0.004 vs 1/256 = 0.0039
    ```
  - **Labels to point at in the code:** `x = wte[ids]` — "fancy indexing: every ID swaps for one row"; `logits = x @ wte.T` — "last axis 64 meets 64; out comes a new last axis of 256".

- **Numbers:** `B = 2`, `T = 5`, `C = 64`, `vocab = 256`. Byte IDs: row 1 `[116, 104, 101, 32, 99]` (`"the c"`), row 2 `[99, 97, 116, 32, 115]` (`"cat s"`). Shapes: `(2, 5)` → `(2, 5, 64)` → `(2, 5, 256)` → `(2, 5, 256)`. Every probability row sums to 1.0 (verified). With `default_rng(0)` and `N(0, 0.02)` weights, the largest probability is `0.004` (exact 1/256 = 0.00390625) — an untrained model shrugs. Check-yourself: `(B, T, vocab) = (1, 8, 256)` for one 8-token prompt.

- **Hand-drawn details:** (1) Manila luggage tag on a string with punched hole and a big rubber-stamped shape; shape text is always written out in mono beside the stamp. (2) Pen-blue dotted leader under the belt with handwritten notes `B = parcels`, `T = tags per parcel`. (3) Pencil gauge on the Matmul press reading `64 → 256`. (4) A red oval stamp on Softmax: `same shape, sharper numbers`, with the pencil sum check `1.000000` under each row.

- **Avoid:** Don't draw 256 individual numbers in a row that overflows — use tick strips and printed counts (`256`). Don't reuse 1.0's rails/trains; this is a conveyor with parcels. Don't let `T = 5` read as "5 words" in a tokenizer sense — in the byte-level lab, 5 tokens are 5 bytes; say "tokens/positions". Don't present `x @ wte.T` as the complete trained forward pass without the margin note that two blocks precede it. Don't say "probability of the next word" for Tiny GPT-2 (its vocabulary is 256 raw bytes). Don't make Next the only way to navigate; direct station clicks always work.

- **Implementation hints:** `Ch12Tensors.tsx`; data array `STATIONS = [{id, name, shape, shapeNums, job, code, note}]`; station tablist with roving tabindex and `aria-controls`; marker positioned by CSS `translateX`/`translateY` per container layout (container queries at ~600px and ~380px). `useReducedMotion()` to skip slide/thunk. The hanging tag replays a short CSS stamp-in when it changes, gated on motion preference. The byte-tag grid maps over the actual `ids` constant so the visual and the snippet agree. Stamp tray keeps `pressed` result in state and never disables wrong stamps permanently.

---

## 1.3 — Blueprint · "Meet the machine we're building."

- **Intro (one line, shown under the title):** Here is the whole machine on one sheet: Tiny GPT-2, 120,576 numbers, none of them trained yet.

- **Why this, now:** With tokens and shapes in hand, the learner can read an exploded parts list without intimidation. Seeing all 120,576 numbers accounted for — and each tied to the lesson that builds it — turns the remaining five lessons into assembly rather than mystery.

- **Main visual:** Exploded blueprint + parts tray.
  - **608px:** A wide cream-blueprint sheet with faint pencil grid and pen-blue outlines. Five parts float apart left → right along dotted assembly lines, with pencil dimension ticks between them:
    1. **`wte`** — a tall drawer cabinet (256 tiny drawers, each holding 64 digits), label `256 × 64 = 16,384`.
    2. **`wpe`** — a strip of 64 numbered seat stamps, label `64 × 64 = 4,096`.
    3. **`2 × block`** — a cutaway transformer block with a second shadow copy behind it labelled `×2`; inside the cutaway, labels `ln_1`, `c_attn`, `c_proj`, `ln_2`, `c_fc`, `mlp.c_proj`; outside label `2 × 49,984 = 99,968`.
    4. **`ln_f`** — a final centring ruler plate, label `128`.
    5. **`tied head`** — a ghost outline of `wte` with a curved arrow from the output back to it, lettered `same table, read backwards`; label `+0`; beside it a small block arrow `logits (B, T, 256)` → `softmax`.
    - Dotted ghost outline of the assembled machine sits along the bottom of the drawing; on its right, the **total plate**: `TOTAL 120,576 PARAMETERS`, with pencil line `16,384 + 4,096 + 99,968 + 128 = 120,576` and a small comparison slip: `GPT-2 small: 124,439,808 — about 1,032× bigger`.
  - **Parts tray (the chapter's single container panel):** A manila tray directly under the blueprint. Left column: selected part name, shape, arithmetic, count, and `built in Lesson N`. Right column: its one-line job in the hand face (≤ 10 words). **Default state (nothing selected):** "Whole machine — 120,576 parameters · 0 trained". A red rubber stamp in the tray corner reads **WHAT WE'LL TRAIN**, with sub-line `every one of these numbers starts as noise`. On the first part selection the stamp lands once with a 160ms thud; under reduced motion it is already printed. Selecting a part adds a red pencil tick beside its line in the total ledger.
  - **Six-lesson route strip:** Six ticket stubs pinned along the bottom edge, 3 columns × 2 rows at 608px, each a link to its lesson: `01 Next token — the one job` (flagged with a highlighter-yellow `you are here` pennant), `02 Vectors — rows, seats, LayerNorm, residual adds`, `03 Attention — who looks at whom`, `04 Block — read, think, add, tie the head`, `05 Training — loss, backprop, AdamW, real run`, `06 Generate — sampling, KV cache, dial up to GPT-2 124M`.
  - **Motion (no-preference):** selecting a part lifts it 4px with a highlighter-yellow halo, draws a red leader line to the tray (150ms) and swaps the tray copy; stamp thud once. `prefers-reduced-motion: reduce`: highlight and tray swap instantly, stamp static, leader line static, all copy identical.
  - **350px:** The blueprint collapses to a vertical exploded stack in a ~300px-tall SVG: `wte` + `wpe` row → `block ×2` cutaway → `ln_f` → `tied head`; same five hotspots, ≥44px hit areas. Parts tray full-width beneath; route stubs in 2 columns.
  - **280px:** The SVG is replaced by five visible stacked part buttons (each ≥48px tall: name + count) that remain the hotspots, with the total plate above them; tray below; route becomes a single-column list of six rows. Nothing shrinks below 44px and nothing overflows.

- **Interaction:**
  - **Initial state:** Whole blueprint visible; no part selected; parts tray shows the whole-machine summary; total plate reads `120,576`; route strip visible with stub 01 flagged `you are here`; stamp pre-printed in tray text (visual thud on first selection only).
  - **Controls:** Five part hotspots, implemented as real `<button>` elements overlaid on the SVG (or the stacked list buttons at 280px). Roving tabindex: Arrow keys move, Enter/Space selects, tap selects. Selecting the active part again, or pressing the tray's small `×` (label "Back to whole machine"), returns to the summary. Route stubs are native links/buttons.
  - **State transitions and exact tray content per part:**
    - **`wte`** — shape `(256, 64)` — `256 × 64 = 16,384` — hand job: `One 64-number row per byte.` — body: "The embedding table. Row `id` holds the 64 numbers that stand for byte `id`." — badge: `Built in Lesson 2`.
    - **`wpe`** — shape `(64, 64)` — `64 × 64 = 4,096` — hand job: `One 64-number row per seat.` — body: "Position embeddings. Row `t` is added to the token at position `t` so word order matters." — badge: `Built in Lesson 2`.
    - **`2 × block`** — shape `(B, T, 64) → (B, T, 64)` — one block `49,984`, two `99,968` — hand job: `Attention reads; MLP thinks; both add back.` — body: "Two identical-shaped blocks. Each has its own weights. Sub-rows: `ln_1` 128 · `c_attn` 64×192+192 = 12,480 · `c_proj` 64×64+64 = 4,160 · `ln_2` 128 · `c_fc` 64×256+256 = 16,640 · `mlp.c_proj` 256×64+64 = 16,448. Total per block 49,984." — badges: `Built in Lessons 3–4`; margin tick: `Biggest single matrix: c_fc, 16,640`.
    - **`ln_f`** — shape gamma `(64,)` + beta `(64,)` — `64 + 64 = 128` — hand job: `Final centring and scaling.` — body: "Final LayerNorm before the last read-out: one learned shift and scale per 64-wide feature." — badge: `Built in Lesson 4`.
    - **`tied head`** — shape `(64, 256) = wte.T` — `+0 parameters` — hand job: `Scores every byte. Reuses wte.` — body: "No new matrix and no bias: the final 64-number row is dotted with all 256 rows of `wte`, giving `logits (B, T, 256)` for softmax." — badge: `Built in Lesson 4; scaled up in Lesson 6`.
  - **Ledger text (always visible in total plate; selected part's line ticked in red):** `wte 16,384 + wpe 4,096 + 2 × 49,984 + ln_f 128 = 120,576`.
  - **Keyboard / tap:** Hotspots are native buttons in DOM order; shared 2.5px dashed pen-blue focus ring; tray changes announced via `aria-live="polite"` ("wte, 16,384 parameters, built in Lesson 2"). Route links have `:focus-visible` rings and clear labels.

- **Copy:**
  - *Intro (body font):* Here is the whole machine on one sheet: Tiny GPT-2, 120,576 numbers, none of them trained yet.
  - *Hand line above the blueprint:* Tap any part to read its job.
  - *Body paragraph:* Same architecture as GPT-2 small, shrunk until training fits on a laptop. Nothing is hand-set: every number starts as noise and is nudged by training.
  - *Total plate labels:* `TOTAL 120,576 PARAMETERS` · `16,384 + 4,096 + 99,968 + 128 = 120,576` · `GPT-2 small: 124,439,808 — about 1,032× bigger` · `471 KiB in float32`
  - *Stamp (hand face):* `WHAT WE'LL TRAIN` / sub-line in body font: "every one of these numbers starts as noise" · tray default: `Whole machine — 120,576 parameters · 0 trained`
  - *Arrow/label notes (hand face):* `same table, read backwards` · `×2` · `one row per byte` · `one row per seat` · `biggest single matrix: c_fc, 16,640`
  - *Route strip heading (hand face):* `the route` — stubs: `01 Next token · the one job` (pennant: `you are here`); `02 Vectors · rows, seats, LayerNorm, residual adds`; `03 Attention · who looks at whom`; `04 Block · read, think, add, tie the head`; `05 Training · loss, backprop, AdamW, real run`; `06 Generate · sampling, KV cache, dial up to GPT-2 124M`.
  - *Bridge at end of chapter (to Lesson 2):* Next, Lesson 2 opens the leftmost part: `wte`, where a row of 64 numbers learns to mean something.

- **Check yourself:**
  - **Format:** Drag-to-order assembly slips (torn paper slips with snap slots; tap-to-swap fallback; not a quiz).
  - **Placement:** Below the parts tray and above the route strip; one line of five numbered slots, slips start shuffled: `[tied head] [wte + wpe] [softmax] [2 × block] [ln_f]`.
  - **Hand micro-line:** Put it back in order.
  - **Prompt (body font):** Five slips fell out of the blueprint. Put a token's journey in assembly order.
  - **Slips (exact text):**
    - A: `wte[ids] + wpe — pull rows, add seat stamps`
    - B: `2 × block — attention + MLP, twice`
    - C: `ln_f — final LayerNorm`
    - D: `h @ wte.T — tied head scores all 256 bytes`
    - E: `softmax — 256 odds that sum to 1`
  - **Correct order:** A → B → C → D → E.
  - **Interaction / feedback:** Auto-check after each move (never blocks retries; slips stay movable). Gentle nudges attached to the misplaced slip:
    - D before B: "The blocks rewrite the 64-number row before the tied head scores it."
    - C before B: "`ln_f` is the final coat: it runs once, after both blocks."
    - E before D: "Softmax turns scores into odds — the tied head makes the scores first."
    - A after B: "Seat stamps are added on the way in, before any block reads the row."
    - Any other inversion: "Check the blueprint assembly line: rows and seat stamps first, then blocks, then `ln_f`, then scores, then odds."
  - **Reveal on correct order (mint hand-drawn check + body text):** "Assembled. That is the whole forward pass: Lessons 2 to 4 build each slip, Lesson 5 trains them, Lesson 6 turns odds into text."
  - **Keyboard / tap:** Slips are `<button>`s. Pointer drag reorders with snap; touch fallback is tap one slip then tap another to swap; keyboard: Enter/Space picks up a slip, Left/Right moves it, Enter/Space drops it, Escape cancels. `aria-live` announces positions ("pickup: tied head, position 1 of 5"; "moved to position 2"). Reduced motion: slips jump between slots with no spring.

- **Python snippet:** `gpt2/config.py` (14 lines, pure Python).
  ```python
  def count_params(cfg):
      V, T, C, H, L = (cfg[k] for k in ("vocab", "ctx", "embd", "mlp", "layers"))
      ln = 2 * C                                   # gamma + beta per LayerNorm
      block = 2 * ln + (C * 3*C + 3*C) + (C * C + C) + (C * H + H) + (H * C + C)
      parts = {"wte": V*C, "wpe": T*C, "blocks": L*block, "ln_f": ln}
      return parts, sum(parts.values())

  tiny = dict(vocab=256, ctx=64, embd=64, mlp=256, layers=2)
  gpt2 = dict(vocab=50257, ctx=1024, embd=768, mlp=3072, layers=12)
  parts, total = count_params(tiny)
  per_block = parts["blocks"] // tiny["layers"]
  print(parts, "per block:", per_block)   # wte 16384, wpe 4096, blocks 99968, ln_f 128
  print("Tiny GPT-2:", total)             # 120576
  print("GPT-2 small:", count_params(gpt2)[1])  # 124439808 (tied head adds 0)
  ```
  - **Expected output (verified with `python3`):**
    ```
    {'wte': 16384, 'wpe': 4096, 'blocks': 99968, 'ln_f': 128} per block: 49984
    Tiny GPT-2: 120576
    GPT-2 small: 124439808
    ```
  - **Labels to point at in the code:** `block = 2 * ln + (C * 3*C + 3*C) + ...` — "each bias adds the width it feeds (GPT-2 has biases)"; comment `tied head adds 0` — "the LM head reuses `wte`, so it costs nothing extra".

- **Numbers:** Tiny GPT-2 config: `vocab_size 256`, `block_size (context) 64`, `n_embd 64`, `n_head 4` (head_dim 16), `n_layer 2`, MLP hidden `256` (= 4 × 64), dropout `0.0` in lab (`0.1` in GPT-2). Breakdown: `wte` 256×64 = 16,384; `wpe` 64×64 = 4,096; one block = `ln_1` 128 + `c_attn` 64×192+192 = 12,480 + `c_proj` 64×64+64 = 4,160 + `ln_2` 128 + `c_fc` 64×256+256 = 16,640 + `mlp.c_proj` 256×64+64 = 16,448 = 49,984; two blocks 99,968; `ln_f` 128; total 120,576 (verified). Float32 size: 120,576 × 4 = 482,304 bytes = 471 KiB. GPT-2 small: `wte` 38,597,376 + `wpe` 786,432 + 12 × 7,087,872 (85,054,464) + `ln_f` 1,536 = 124,439,808 (≈ 475 MiB float32); ratio 124,439,808 / 120,576 = 1,032.04 → "about 1,032×". All verified with `python3`.

- **Hand-drawn details:** (1) Dotted assembly lines with small pencil snap-notches showing the order parts join. (2) Red rubber stamp `WHAT WE'LL TRAIN` rotated −4° over the tray corner, with a small ink pad drawn beside it. (3) Ghost arrow from the output back to `wte` lettered `same table, read backwards` and stamped `+0`. (4) Pen-blue margin calculation `16,384 + 4,096 + 99,968 + 128 = 120,576` with a double underline, each line getting a red tick when its part is inspected. (5) Highlighter-yellow pennant on route stub 01 lettered `you are here`.

- **Avoid:** Don't call Tiny GPT-2 "GPT-2" without "same architecture, smaller numbers"; don't say Tiny GPT-2 is 124M (it is 120,576; GPT-2 small is 124,439,808); don't omit the bias terms from block arithmetic; don't draw the tied head as a separate 16,384-parameter matrix; don't reuse the 1.2 conveyor or 1.0 switchyard; don't make the route stubs or the parts tray look like a quiz card; don't hide the parameter counts behind hover-only tooltips.

- **Implementation hints:** `Ch13Blueprint.tsx`; export `LESSON_PARTS` array (`id, name, shape, arithmetic, count, jobHand, jobBody, lessonBadge, subRows`) and `LESSON_ROUTE` stub data. SVG blueprint with seeded rough.js paths; overlay real HTML `<button>` hotspots (absolutely positioned in % of the SVG box) for reliable focus and ≥44px targets; at ≤300px container width render the list-button fallback instead of the SVG. Roving tabindex across parts; tray `aria-live="polite"`; stamp thud gated by `useReducedMotion()`. Route stubs are links wired by the lead to lesson hashes (`#gpt2/lesson-2` … `#gpt2/lesson-6`). Compute "1,032×" and "471 KiB" from the constants rather than hardcoding string maths. The check component (`OrderSlips`) takes an array of five slips and renders drag + tap-swap + keyboard move with live-region announcements.
