# Field Notes Books 02–07 — Blueprint Review

**Scope.** `BRIEF.md`, `BUILD.md`, and `book-2.md` … `book-7.md`, checked against the sync target `src/content/fieldnotes.ts`. All 48 chapters were read in full; the shared tables, trajectories, seeds, and parameter counts were recomputed in Python; all 48 tab/title/intro triples were extracted. No blueprint or source file was changed.

**Verdict: not ready to build — 4 blocking issues.** The conceptual spine is strong: the series arc is coherent, the toy datasets are unusually well specified, and almost every number I recomputed matches. The blockers are one source-of-truth sync failure, one explicit anti-repetition contract the checks do not meet, and two copy/math errors a learner would hit immediately. Fix those and the blueprints are buildable as written.

---

## Critical issues (must fix)

### 1. `src/content/fieldnotes.ts` is not synced to the blueprints

`src/content/fieldnotes.ts:3-4` says the tab / title / intro strings are synced from `design/fieldnotes/book-N.md`. They are not:

- **48/48 intros differ.** Every chapter ships an editorial paraphrase, not the blueprint line.
- **44/48 titles differ.** Only 3.0, 3.6, 4.2, and 4.3 match.
- **20/48 tabs differ.** Examples: 2.0 `Hook` → `Counter` (`:39`), 3.1 `Norm` → `LayerNorm` (`:59`), 4.6 `Adam` → `Momentum` (`:83`), 5.2 `Temp` → `Dial` (`:98`), 7.0 `Hook` → `Bench` (`:134`), 7.4 `Assistant` → `Reply` (`:138`).

The shell renders this metadata, so the built pages will show the paraphrases and generic tabs (`Hook`, `Build it`) rather than the reviewed copy. **Fix:** replace the 48 chapter entries in `FIELD_BOOKS` (`src/content/fieldnotes.ts:29-144`) with the values in the table below; update or delete the sync claim on lines 3–4. Keep the four matching titles. Book 07's blueprints wrap intros in quotes — strip the wrapper. Preserve `␣` as the literal open-box character the renderer turns into a space notch.

### 2. The check-format uniqueness contract is not met

`BRIEF.md:191-200` requires every chapter to have **its own** primary interaction and **its own** "Check yourself" format, with only occasional 2–4 option picks. The physical props are varied, but the answer mechanics repeat heavily:

| Check format | Chapters | Count |
| --- | --- | --- |
| Matching thread | 2.4 (book-2.md:356), 3.3 (book-3.md:236), 4.6 (book-4.md:401), 5.6 (book-5.md:386), 6.7 (book-6.md:341) | 5 |
| Spot-the-bug | 2.1 (book-2.md:184), 3.5 (book-3.md:357), 4.3 (book-4.md:220), 5.7 (book-5.md:451), 6.5 (book-6.md:239) | 5 |
| Lift-the-flap | 3.6 (book-3.md:418), 4.2 (book-4.md:159), 5.2 (book-5.md:174), 6.0 (book-6.md:44), 7.6 (book-7.md:236); plus 2.6's liftable corner (book-2.md:474) | 5–6 |
| Fill-in-the-blank / stamp | 2.7 (book-2.md:568), 3.0 (book-3.md:62), 4.7 (book-4.md:463), 6.4 (book-6.md:191); plus 5.5's stepper fill-in (book-5.md:338), 6.1's gap-fill (book-6.md:76) | 4–6 |
| Single-answer tap | 2.2, 2.5, 3.1, 3.4, 3.7, 4.4, 5.1, 6.6, 7.1, 7.2, 7.3, 7.4, 7.5 | 13 |
| Drag-to-order | 4.1 (book-4.md:102), 5.4 (book-5.md:278) | 2 |

Book 07 is the worst case: **7.0–7.5 are six consecutive pick-style checks** — 7.0 tap-two, then five straight single-answer picks (7.1 shape tag, 7.2 sparkline, 7.3 rack slip, 7.4 reply slip, 7.5 lamp). Only 7.6's flaps and 7.7's rubric break the pattern. The single-answer group is 13 chapters (27% of the series), well past "only occasionally"; 3.7 even offers six options and 7.3 five.

This is not an art-direction problem — the worlds are distinct and several chapters are excellent (5.0–5.7 is the most varied book). It is an answer-mechanic problem. **Fix:** reduce each 5× family to one or two uses and the single-answer group to roughly five. Keep the best-fit instance of each (e.g. 6.7 for matching, 2.1 or 5.7 for spot-the-bug, 6.0 or 7.6 for flaps, 6.4 for stamping). For Book 07 specifically, keep 7.3's predict-the-pick and replace 7.2, 7.4, 7.5 with a stepper fill-in (w/loss after three steps), a pocket sort (raw continuation vs clipped vs judged), and a margin tally (how many strips point at the sampler vs the data). Those fit the existing props without new worlds.

### 3. Book 04 4.1 teaches a false "doubled" loss drop

`book-4.md:91` says after a double: `"Doubled: loss fell by 0.69."` with the parenthetical `(exact: −ln(p/2) = −ln p + ln 2)`. But `Double chance` caps at 0.99 (`book-4.md:89`), and the initial state is `p = 0.50` (`book-4.md:77, 84`). The first click therefore goes 0.50 → 0.99:

```
loss before = 0.6931
loss after  = 0.01005
drop        = 0.6831   // caption says 0.69
```

The identity is exact only while `2p ≤ 0.99`. At `p = 0.60` the actual drop is 0.5008; at `p = 0.99` it is zero, yet the caption still says 0.69. This is the default interaction state, so a learner sees the wrong number on the first press. **Fix:** compute the before/after losses from the capped `p` and print the real delta to two decimals; or branch on `2p ≤ 0.99` ("fell by 0.69") versus the cap ("capped at 99%: fell by 0.50"). Add unit tests for p = 0.50, 0.60, and 0.99.

### 4. Book 03 3.1's hand line contradicts the dial targets

`book-3.md:110` prints `Set the bed to zero. Set the gauge to one.` But the dials already start at subtract 0 / divide 1 (`book-3.md:97-98`), while the targets are subtract 6 / divide 4. Read literally, the hand line tells the learner to keep the initial values that leave the row unchanged — the opposite of the task. The body below says "bed … until its mean is 0" and "gauge … until its spread is 1", which is the correct instruction, so the hand line is the odd one out. **Fix:** `Mean to zero. Spread to one.` (6 words) and let the body carry the mechanism.

---

## Nice-to-haves

- **2.6 rounding provenance and gap metric.** At 75%, A cell 4 is `−0.02` (`book-2.md:486`); Python `round(-0.025, 2)` is `−0.03` (float representation, not a true half-even tie). The "generated once with Python … banker's rounding" claim at `book-2.md:488` is therefore not exact. The printed gap is an **L1 / sum-of-absolute-differences** gap: at 100% the eight displayed differences sum to 3.80; the Euclidean gap is ≈1.74. Name the metric in the blueprint, and either change the cell to `−0.03` (then the rounded 75% rows' L1 becomes 2.86) or keep `−0.02` and soften the provenance claim. Add a unit test for the eight cells at each notch.
- **7.5's top-k advice is misleading.** `book-7.md:209` says "trim to top-k so the picker can vary." Top-k trims the tail; it does not warm the top mass. With k > 1 it can permit variation among the kept cards, but it will not break a 97% loop. Warming T is the real lever. If top-k is mentioned, say "keep k > 1" or drop it. The same wording appears in the aria-live string on the same line.
- **Two hand labels exceed BUILD's ≤10-word guidance.** 3.4 (`book-3.md:291`) is 11 words: "Pull the comb. Watch 8 numbers widen, soften, and come back." 3.6 (`book-3.md:411`) is 12: "Slide the loupe along the stack. Watch the shape tag never change." Each sentence is short, so the BRIEF sentence rule is met, but the labels are longer than BUILD's hand-label guidance. Trim to "Pull the comb. Watch 8 widen and return." and "Slide the loupe. The shape tag never changes."
- **Stated prose totals drift by 1–3 words.** All 48 chapters are under 110 (max 103, 4.6), so nothing is blocking. If the counts are used as tests, recompute a few: 7.3 says 87 (`book-7.md:145`), a whitespace count gives ~89; 4.0 says 74 (`book-4.md:46`), ~71; 4.2 says 96 (`book-4.md:157`), ~94.
- **Formatting drift for tooling.** `book-3.md:1` says "Book 3" and `book-6.md:1` says "Book 6" while the siblings are zero-padded. Book 07 quotes every intro (e.g. `book-7.md:76, 96, 116`), so a naive sync imports the quotes. 7.0's check opens `Format **tap-two**` (`book-7.md:86`) without the colon used elsewhere. Normalise before any scripted metadata extraction.
- **Primary-interaction clusters.** Three hand cranks (3.0, 5.4, 7.1), three assemble-the-stations scenes (2.7, 3.7, 7.0), and three brass dials (3.1, 5.2, 7.3). The worlds and props differ enough to read as motifs rather than reskins, but the contract asks for a distinct primary interaction; vary one in each cluster at build time (e.g. make 5.4 a pull-cord step and 3.7 a clamp-and-pull).

---

## Technical accuracy spot-checks

| Area | Recomputed | Result |
| --- | --- | --- |
| Book 02 | Tape 22 chars; gaps 3/6/12/16; IDs 41/5/8/3/12; 8-d rows; position sums; coat table; gaps 0.95/1.90/2.85/3.80 | Pass, except 2.6's one rounding cell; name the gap metric (L1) |
| Book 03 | LN row `[1,2,3,5,6,8,9,14]`: mean 6, population variance 16, std 4; normalized row `[−1.25,−1,−0.75,−0.25,0,0.5,0.75,2]`; causal 5×5: 15 open / 10 masked; 8 = 2 heads × 4; MLP 8→32→8; GPT-2 768→3072→768, 4,722,432 params/block; residual sums; 12 blocks; 124,439,808 total params | Pass |
| Book 04 | 4.1 example `w=−ln2` → p=1/3, loss 1.0986; secant table; valley trajectories; batch errors sum 0, average slope −4.0; plain/ballast/governed finals; 4.7 1.10→0.08 | Pass, except 4.1's capped-double feedback |
| Book 05 | Maybe Fan 36.2/24.2/18.0/12.0/6.6/3.0; T=0.5 `sang` 0.4%; top-p 0.85 keeps 5 cards; cache 39 vs 9 (4.3×) and 85 vs 13 (6.5×); mulberry32 vectors | Pass |
| Book 06 | Template odds 0.46/0.27/0.18/0.09 (sum 1.00); SFT; expected scores 2.70/3.30/4.05/4.24; KL anchoring; RLHF/DPO description; rubric rows | Pass |
| Book 07 | 12,288 params / 48 KiB: piece table 2,304 + seat table 192 + 2×4,872 + final LN 48; untied 14,688; `w*=3.2315`, `L*=0.9125`; odds at T 0.3/1.0/1.6; seed traces; template seats 5/8/7 | Pass; 7.5 wording nit only |

The major conceptual claims are accurate: BPE as fixed-shelf pieces (not "words"), embedding lookup as address → row, position as a stamp added to rows, contextual mixing as attention, LayerNorm per token (not per sentence), causal masking before softmax, multi-head slicing, GELU MLP, residual adds, cross-entropy as surprise, backprop as blame, SGD/momentum/Adam with bias correction, temperature/top-k/top-p, KV caching, seeded PRNGs, chat templates, SFT, preference → reward → policy, KL anchoring, DPO, and the 12,288-parameter Pocket GPT arithmetic. The technical spine is in good shape.

---

## Copy, accessibility, and metadata rules

- **Prose budget:** 48/48 under 110 words (stated 61–103; max 4.6 at 103). No over-budget chapter.
- **Exact copy present:** every chapter has an intro, hand line, body, bridge, and full check copy (prompt, options/answer, nudge, reveal). No summaries in place of copy.
- **Emoji:** none. The only pictographs are typographic `✓` and `×`, always paired with words — acceptable and not colour-only.
- **Hand font:** no hand-line sentence exceeds ~10 words; two labels exceed BUILD's ≤10-word total guidance (see nice-to-haves).
- **Placeholders:** no `TBD`/`TODO`; the blanks I found are intentional props (`READ → [ ? ] → ADD BACK`, `the ___`, `Book ?` flaps).
- **QuizCard:** none. Checks live in margins, flaps, tickets, slips, ledgers, racks, and certificates; no bordered quiz panel.
- **Feedback:** no punitive red X and no "Wrong" verdict; several blueprints explicitly say "no red X." Spot-the-bug uses the word "wrong" only to describe the buggy item, not to scold the learner. 6.5's red pencil X strikes the fooled slip as the correct reveal, not the learner's answer.
- **Keyboard / tap / reduced motion:** all 48 chapters state keyboard and tap paths and a reduced-motion pose; checks use native buttons/inputs or keyboard-operable drag alternatives, and dynamic feedback is in polite live regions. Pass.
- **Metadata format:** all 48 tabs are ≤11 characters (max 11, 6.3 `Preferences`); all titles are 4–8 words. No tab or title violations.

---

## Chapter metadata (sync target)

Copy these values into `src/content/fieldnotes.ts`. Tabs ≤11; titles 4–8 words. Book 07's blueprints wrap intros in quotes; the table strips them. `␣` is the literal open-box character used for a space notch.

### Book 02 — Tokens & Embeddings

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 2.0 | Counter | Your words arrive as a paper tape. | A language model cannot read. At this counter, every sentence is cut into slips, tagged with numbers, and pinned on a map before the machine sees it. |
| 2.1 | Tokens | Cut it into pieces, not words. | A tokenizer snips text into pieces taken from a fixed shelf. Pieces are the size that works. |
| 2.2 | IDs | Every slip gets a number. | Each piece on the shelf has an address. The tag is a number you can look up, nothing more. |
| 2.3 | Vectors | Every tag pulls out a row of numbers. | A tag is only a hook. Behind it hangs a row of numbers: the piece's coordinates in meaning space. |
| 2.4 | Map | Words used alike pin near each other. | On the meaning map, distance is likeness. Words used in the same kinds of sentences huddle together, and sometimes a step repeats. |
| 2.5 | Position | Same slips, new order, new meaning. | Move the same slips into a new order and the sentence changes. Without a position signal, the model gets one bag of rows. |
| 2.6 | Senses | Neighbours cut a word's coat. | A row on the shelf holds still. In a sentence, neighbours mix their rows into a word's, so ␣bank wears one coat beside ␣river and another beside ␣savings. |
| 2.7 | Build it | Tie the front half together. | Five stations turn raw text into context-shaped vectors. Lay them out in order and tie the twine. |

### Book 03 — The Transformer Block

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 3.0 | Hook | A workshop with one rule. | Every language model repeats one small workshop. Step inside. |
| 3.1 | LayerNorm | Keep every row on a sane scale. | Before the heavy rollers, each card's numbers are centred and measured. |
| 3.2 | Look left | Each card may only look left. | The top shelf binds earlier cards into the current one. Future cards stay shuttered. |
| 3.3 | Heads | Several readers, one stitched note. | Split each row into slices. Several readers bind their own notes, then the press stitches them back. |
| 3.4 | MLP | Each card thinks on its own. | Attention gathered from other cards. Now every card gets a private turn in a wider bed. |
| 3.5 | Residual | Add an edit, keep the page. | A red ribbon carries each card's original numbers around the shelves, then adds them back. |
| 3.6 | Stack | Same shape in, same shape out. | One block nudges a card. Stack twelve, and the same row keeps refining. |
| 3.7 | Build it | Assemble one block, run a card. | Lock the pre-LN block's stations into the chase in order, then run one card. |

### Book 04 — Training & Gradients

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 4.0 | Untrained | An untrained model guesses wildly. | Before any training, the dials sit wherever chance put them — and the guesses show it. |
| 4.1 | Loss | How wrong was that guess? | A guess is a split of 100% across the words that could come next. |
| 4.2 | Slope | Which way is downhill? | A slope answers one question: nudge the dial a little — how much does the miss change? |
| 4.3 | Backprop | Pass the blame backward. | The loss is a complaint. Backprop works out how much of it belongs to each dial. |
| 4.4 | Step size | How big should a step be? | Knowing the way downhill is not enough. You also have to choose how far to move. |
| 4.5 | Batches | One card wobbles; a batch steadies. | Real training rarely has one tidy example. Each example tugs the slope a little differently. |
| 4.6 | Momentum | Faster, steadier, then ease off. | Plain descent is a careful walker. Ballast, a governor, and a clock help it move faster and settle. |
| 4.7 | Run loop | Run the loop yourself. | One dial, two words, six loops. Everything from this book fits in a line. |

### Book 05 — Sampling & Generation

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 5.0 | Odds | The model hands you a fan of maybe. | A fan of cards, each holding a next word — and nobody has picked one yet. |
| 5.1 | Greedy | Always taking the top gets dull. | Two ways to choose a card: always the top, or a roll of loaded dice. |
| 5.2 | Dial | One dial bends the odds hotter or colder. | Same six scores, one brass dial: turn it and watch the fan change its mood. |
| 5.3 | Trim | Trim the tail before you roll. | Two trimming rules for the unlikely tail: count the cards, or spend a probability budget. |
| 5.4 | Loop | A picked word becomes the next prompt. | One step writes a word. Then the whole longer tape goes back in. |
| 5.5 | Cache | Remember the past instead of rereading it. | Generation has a memory trick: keep notes on the past instead of rereading the tape. |
| 5.6 | Seeds | Same seed, same story, every time. | A seed is the starting number for the dice. Set it and the rolls repeat. |
| 5.7 | Build | Build a tiny paragraph machine. | A starter, two knobs, and a printer: your turn to write a tiny paragraph. |

### Book 06 — Alignment & Chat

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 6.0 | Complete | A completion is not yet an answer. | A raw model keeps the page going. An assistant is trained to answer you. |
| 6.1 | Template | A chat is a tagged transcript. | Roles and tags fold a whole conversation into one line of tokens. |
| 6.2 | Imitation | Learn by copying good replies. | Show the model finished replies and tune it to make them more likely. |
| 6.3 | Preferences | Easier to pick than to write. | Graders don't need the perfect answer to know which draft is better. |
| 6.4 | Reward | Give 'better' a score, then steer. | A scorer learns from the picks; a dial steers the policy toward higher scores. |
| 6.5 | Anchor | Chase the score, keep the anchor. | An anchor keeps a reward chase from drifting into nonsense. |
| 6.6 | Red team | Probe it, score it, test again. | Test slips, a rubric, and stubborn red-teaming keep a model honest in use. |
| 6.7 | Assemble | From raw draft to helpful reply. | Line up the levers, walk one prompt through them, and keep the card. |

### Book 07 — Capstone: Build a Tiny GPT

| # | Tab | Title | Intro |
| --- | --- | --- | --- |
| 7.0 | Bench | Six parts and an empty press. | Everything you learned is on this bench. One frame is empty. |
| 7.1 | Forward | Follow one strip through the press. | One strip, six stations, one crank. Watch its shape tag. |
| 7.2 | Train | Proof it, blame it, nudge it. | One knob, one proof strip, a real loop. |
| 7.3 | Odds | Turn the dial, pull the lever. | Trained odds meet a dial, a seed, and a pull. |
| 7.4 | Reply | Turn continuation into a reply. | Same press. One clip in, one judge out. |
| 7.5 | Debug | Read a bad strip like a clue. | Five bad prints. Five lamps. Find the cause. |
| 7.6 | One page | The whole press on one sheet. | Everything you built, open on a single sheet. |
| 7.7 | Keep on | Stamp it, then build the next one. | A checklist, a certificate, and a bench for what's next. |

---

## Interaction and check uniqueness

**Primary interactions.** The series is visually distinct, and most chapters have a clear own verb: snip (2.1), sort (2.2), pin (2.4), swap (2.5), flip (2.6), tie (2.7), crank (3.0), wash (3.1), mask (3.2), split (3.3), squeeze (3.4), add back (3.5), loupe (3.6), assemble (3.7), roll (4.0), halve/double (4.1), shrink the run (4.2), pass blame (4.3), stride (4.4), deal (4.5), release the gate (4.6), run the loop (4.7), pull a card (5.0), roll a die (5.1), dial (5.2), trim (5.3), step the crank (5.4), scrub (5.5), twin seeds (5.6), build a sampler (5.7), flip the desk (6.0), pack the tape (6.1), trace (6.2), two-up (6.3), steer (6.4), drag the boat (6.5), test bench (6.6), line up the levers (6.7), seat the parts (7.0), crank the belt (7.1), proof (7.2), dial and pull (7.3), clip and judge (7.4), pull lamps (7.5), tap the sheet (7.6), tick and stamp (7.7). The only real clusters are the three cranks, three station assemblies, and three brass dials noted above; no chapter is a reskin of Book 01's sticky-note hook, spotlight slider, paint mixing, head switcher, or pipeline drag, and none reuses the GPT-2 course's railway switchyard, bead-string BPE press, luggage conveyor, exploded blueprint, or code walker. The closest call is 2.7/3.7/7.0's station assembly versus Book 01's pipeline drag; the twine lacing, chase blocks, and socket seating keep them distinct, so do not let a builder reduce them to tile drags.

**Check formats.** The named formats are diverse in Books 02–06 but not across the series: matching thread 5×, spot-the-bug 5×, lift-the-flap 5× (+2.6's liftable corner), fill-in/stamp 4–6×, and 13 single-answer taps. Book 05 is the model to copy: eight chapters, eight distinct formats (estimate dial, click-the-tape, lift-the-flap, trim-the-fan, drag-to-order, stepper fill-in, matching thread, spot-the-bug), with no within-book repeat. Book 02 is close behind (margin stubs, spot-the-bug, tap-the-slip, click-the-pair, matching, spot-the-twin, margin prediction, fill-in stamps), though 2.0 and 2.6 both use a margin reveal. Book 03 has eight named formats but three single-answer taps (3.1, 3.4, 3.7). Book 04 has eight distinct within-book formats; its drag-to-order is the only other one in the series. Book 06 has eight distinct within-book formats, but three of them are cross-book repeats (6.0 flap, 6.5 spot-the-bug, 6.7 matching). Book 07 is the outlier: six consecutive pick-style checks from 7.0 to 7.5, then two distinct formats (flaps, rubric). The fix is a check-level design pass, not a rewrite of the worlds.
