# GPT-2 course blueprint review

Audit of `design/gpt2/BRIEF.md`, `design/gpt2/lesson-1.md` … `lesson-6.md`, checked against `src/content/gpt2.ts`, `src/gpt2/data.ts`, `src/gpt2/lab/tinyRun.json`, and the copy/anti-repetition rules in `BRIEF.md` and `design/fieldnotes/BRIEF.md`.

## Verdict

**Changes required before build, with 5 blocking critical issues.** The blueprints are technically sound and unusually well specified: all 24 Python snippets were executed locally (Python 3 + NumPy 2.5.4) and matched their stated outputs; the canonical distribution (`" mat"` 0.428, loss 0.848, ppl 2.34), Tiny config (120,576), GPT-2 small (124,439,808), vocab 256 vs 50,257, attention shapes, pre-LN/GELU/tied-head/KV-cache/AdamW details, and the real-run values in 5.3 agree everywhere. Every chapter has the required blueprint sections, an explicit reduced-motion state, keyboard/tap fallbacks in its main interaction, prose under 110 words, no emoji, no TBD placeholders beyond the intentionally wired `tinyRun.json` fields, and no Book 01 Field Notes reskins or box-in-box panels.

However, the build should not start until the 5 critical contradictions below are fixed: 12 chapter intros and 3 lesson promises have drifted from `src/content/gpt2.ts`, 6.0's fixed readout contradicts its own defaults, 5.1's primary button label says the opposite of what it does, 5.3 specifies two different formats for checkpoint loss, and 5.3's bug check contradicts the live 24-cell batch strip it attaches to.

## Critical issues (must fix)

### 1. Metadata drift: 12 chapter intros and 3 lesson promises differ from `src/content/gpt2.ts`

- **Where:** Blueprint intros at `design/gpt2/lesson-1.md:17,95,190,275`; `lesson-5.md:22,136,254,400`; `lesson-6.md:23,184,325,482`. Lesson promises at `lesson-1.md:3`, `lesson-5.md:3`, `lesson-6.md:3`. Current catalogue at `src/content/gpt2.ts:39,45,51,57,63,167,173,179,185,191,199,205,211,217,223`.
- **What:** All 24 chapter tabs and titles match, and all 12 L2–L4 intros match, but every L1, L5 and L6 intro is a different sentence (full comparison in the metadata table below). Lesson-level promises also differ for L1, L5 and L6. Lesson tabs/titles match for all six lessons.
- **Why it matters:** The catalogue is what the route/home/index renders before a chapter opens. A learner would see one intro on the card and a different one under the built chapter title; `src/content/gpt2.test.ts` has no blueprint-sync assertion, so nothing currently catches it.
- **Fix:** Treat the blueprints as canonical (the new intros are more concrete and match their scenes), copy the 12 blueprint intros into `src/content/gpt2.ts` lines 45–63, 173–191, 205–223, and either copy the three blueprint promises or shorten them to match the catalogue (L1 `lesson-1.md:3`, L5 `lesson-5.md:3`, L6 `lesson-6.md:3`). Keep the blueprint intro line as the single source and consider a test that snapshots `GPT2_LESSONS` against the agreed copy.

### 2. 6.0 fixed readout says `kept 4 of 6 · mass 0.916` on a screen whose defaults keep all six

- **Where:** `design/gpt2/lesson-6.md:38` (computation says the line beside the strip reads `kept 4 of 6 · mass 0.916 → 1.000`) and `:61` (exact copy lists the same readout); defaults at `:29` (`1.0`, `all 6`, `off`), static pose at `:34`, and default boundary values at `:28` (`0.428, 0.663, 0.821, 0.916, 0.974, 1.000`). The 4-kept state only occurs at `p = 0.85` (`:49`).
- **What:** At the default `T = 1.0`, `k = 6`, `p = 1.00`, all six tickets are kept and the kept mass is `1.000`. The hard-coded readout claims four kept and mass `0.916` (which is the cumulative mass through `" sofa"` at `p = 0.85`). This is visible on first load and in the reduced-motion pose.
- **Why it matters:** A learner who reads the readout against the drawing on first load sees six solid tickets and a `1.000` strip beside text saying 4 of 6 and 0.916, undermining trust in the one place the chapter explains renormalization.
- **Fix:** Make the readout dynamic: `kept {keptCount} of 6 · mass {keptMass.toFixed(3)} → 1.000`, computed from the kept set after top-k/top-p. At defaults it reads `kept 6 of 6 · mass 1.000 → 1.000`; at `p = 0.85, T = 1.0` it reads `kept 4 of 6 · mass 0.916 → 1.000`. Update `:38` rule and the `:61` copy example to the default string, and keep the `p = 0.85` nudge at `:49` as is.

### 3. 5.1 primary button says `← Back one step` but advances forward

- **Where:** `design/gpt2/lesson-5.md:153` (primary button `← Back one step` **advances `stage + 1`**, disabled at stage 4 with label unchanged); `:156` (Stage 1 copy: `Press "Back one step" to hand out the first blame.`); `:178` (label repeated in copy list).
- **What:** The arrow, the word "Back", and the rail's "blame travels backward" framing all say the control moves toward Loss/earlier, while the handler moves `1 → 2 → 3 → 4` (toward the exit). Stage 1's instruction then tells the learner to press it to hand out the first blame, which only makes sense as a forward action.
- **Why it matters:** The only primary action in the chapter is mislabeled; a learner following the stage copy expects to go back and instead gets Stage 2, and the button never changes label to explain itself.
- **Fix:** Rename the button to `Next step →` (or `Forward to blame →` if keeping the pun) in `:153`, `:156` and `:178`, and update the Stage 1 line to `Press "Next step" to hand out the first blame.` Disabled state at stage 4 can read `End of the return trip` or keep `Next step →` disabled. If backward travel is desired, implement an actual `stage − 1` button and add a separate forward control — do not leave a backward label on a forward handler.

### 4. 5.3 checkpoint sample stamp has two incompatible loss formats

- **Where:** `design/gpt2/lesson-5.md:409` (`step {{checkpoint.step}} · loss {{checkpoint.loss}}`), `:420` (`stamp reads step {checkpoint.step} · loss {checkpoint.loss}`), `:439` (copy placeholder `step {{checkpoint.step}} · loss {{checkpoint.loss}}`) vs wiring table `:550` (`loss.toFixed(3)`). Playhead and pennant already use fixed 3 decimals at `:424`, `:436`, `:552–553`.
- **What:** Raw `tinyRun.json` losses have six decimals (`5.545592`, `1.748372`, `0.415141`, `0.148014`, `0.093966`, `0.078682`), so following the copy lines prints `loss 5.545592` while the wiring table and every neighbouring tag render `5.546`, `1.748`, etc. The pre-checkpoint fallback at `:420` also writes `{loss}` without saying it should be `toFixed(3)`.
- **Why it matters:** Two builders following two equally explicit lines in the same blueprint will produce different sample stamps; mismatch with the playhead tag and `aria-valuetext` looks like a data bug on screen.
- **Fix:** Use `loss {checkpoint.loss.toFixed(3)}` in `:420`, change `:409` and `:439` to `step {{checkpoint.step}} · loss {{checkpoint.loss.toFixed(3)}}` (or state "formatted as in the wiring table" and keep the raw placeholder), and make the no-checkpoint fallback explicitly `loss {loss.toFixed(3)}` to match `:553`.

### 5. 5.3 check-yourself says the live 24-cell batch strip is a fixed 8-cell buggy strip

- **Where:** Live strip at `design/gpt2/lesson-5.md:408` (24 cells, header `y · targets = x shifted by one`) and `:421` (`x = bytes.slice(pos, pos + win)`, `y = bytes.slice(pos + 1, pos + 1 + win)` — always correctly shifted, sliding with `playIdx`). Check at `:446` ("When `Show batches` is on, the batch strip … is shown in its buggy state with 8 cells per row" and fixed toy rows `t h e ␣ c a t ␣` / `t h e ␣ c a t ␣`) and `:451` (claims it is a focused excerpt of the 24-cell window). State `bugFixed` appears at `:418` but no interaction rule ever renders a buggy state or explains how `bugFixed` alters Row 4.
- **What:** At 608px Row 4 is 24 cells, not 8; its bytes come from `tinyRun.corpus` at `pos`, not from the toy phrase `the cat sat on the mat. `; its y row is already shifted correctly by `:421`; and its header `y · targets = x shifted by one` would be false while showing the bug. The check also only exists when `Show batches` is on, so a learner with the toggle off never encounters it, and moving the playhead changes the strip underneath the bug prompt. `:451`'s "focused excerpt" does not describe the 24-cell desktop strip or reconcile `pos` with a fixed 8-byte excerpt.
- **Why it matters:** This is the chapter's only check and its main conceptual payoff (`y` is `x` shifted by one). As written, the implementer must either corrupt the live data window (breaking `x`/`y` truth and the playhead slide) or build a second strip the blueprint does not lay out.
- **Fix (preferred):** Give the check its own fixed 8-cell "batch slip" rendered under or beside Row 4 — torn paper, own caption `batch slip · toy text`, rows `t h e ␣ c a t ␣` / buggy copy, independent of `playIdx`, `pos`, and `Show batches`; keep Row 4 always correct and sliding. Then remove `bugFixed` from Row 4 (or scope it to the slip) and delete the `:451` excerpt claim. **Alternative:** keep the check inside Row 4 but specify explicitly that while `bugFixed === false` Row 4 is locked to the 8-cell toy excerpt, its header swaps to `y · targets (slipped)`, the playhead does not move the window, and `Show batches` defaults on or the check has its own reveal — more states and more fragile than a separate slip.

## Nice-to-haves

- **Tick glyphs in L3 (`design/gpt2/lesson-3.md:407–410,459,521–522`).** The verify card and labels use the `✓` character (`out (2, 5, 64) ✓`, mint `✓` stamp). It is not an emoji, but if the no-symbol/lettering rule is read strictly, draw a small SVG tick or use `pass` / drawn stamp instead so it stays in the hand-drawn voice.
- **`tinyRun.json` schema omits two real fields (`lesson-5.md:417,562`; `BRIEF.md:300–303`).** The file also has `final_sample` and `next_token`. Neither is used by any chapter, so this is harmless, but the consumed-shape type and BRIEF schema should either mark them optional or note they are unused.
- **`params 120,576` chip is hardcoded (`lesson-5.md:405,435`).** The prose says header chips are sourced from `tinyRun.config` with fallbacks, but the wiring table `:533–554` has no `config.params` row and the copy hardcodes `params 120,576`. Add a `{{config.params}}` placeholder with fallback `120,576` (and a wiring row), or reword the claim to say five chips come from `config` and params is fixed by the spec.
- **L2 check sections lack an explicit keyboard/tap line.** Interactions do state keyboard/tap at `lesson-2.md:26,113,199,288`, but the check blocks at `:38–44` (2.0), `:126–132` (2.1) and `:312–320` (2.3) do not repeat keyboard/tap fallbacks the way L1/L3–L6 checks do. Add one line per check ("native buttons/inputs, Tab/Enter/Space, ≥44px targets" etc.).
- **5.0 implied-logit rounding mismatch (`lesson-5.md:113–121` vs `:124`).** `:124` declares 2 decimals for implied logit (matching UI copy `logit 3.00` at `:27,52,56`), but the table prints 3 decimals (`-3.617`, `3.000`, `4.676`, …). Standardise the table to 2 dp or correct the rounding note.
- **6.2 prose-count annotation (`lesson-6.md:388`).** It claims `6 + 10 + 25 + 27 + 7 + 11 = 86`; the visible prose items are heading 6 + intro 10 + paragraph 1 (24 words, not 25) + paragraph 2 27 + bridge 11 = 78, and the 7-word item is not identified. Still comfortably under 110; fix the annotation so reviewers trust the counts.
- **4.0 "barely lit" wording (`lesson-4.md:51–55`).** Option A is GELU `−0.008` and B is GELU `−0.127`; "barely lit" / "most negative z" is defensible (A is closest to off, and the nudge on B explains it), but "dimmest / closest to off" would remove any hesitation. Optionally note in the B nudge why B still leaks.
- **4.1 35× vs 41× (`lesson-4.md:149,165,178`).** Both are numerically right (block 1: 7.437/0.215 ≈ 34.6; final block: 7.437/0.182 ≈ 40.9). Add a few words at `:165` ("41× by the top block") so side-by-side labels do not look contradictory.
- **`BRIEF.md` typos.** `:65` and `:152` say "Lesson 5.4" where the lesson is 5.3 (Train); `:166` reads show `" token"` vs `" token"` where the leading space is not visible in Markdown — use `␣token` vs `token` or escaped leading space.

## Chapter metadata table

Blueprint headings are `## N.M — tab · "title"`; intros below are the exact blueprint copy (quotes/backticks stripped). `gpt2.ts` column gives `src/content/gpt2.ts` line and match status: **differs** = catalogue string is a different sentence; **match** = identical.

| Ch | Tab | Chapter title | Blueprint intro (exact) | `src/content/gpt2.ts` |
| --- | --- | --- | --- | --- |
| 1.0 | Next token | It only guesses the next token. | A language model does one thing, over and over: read the text so far and guess what comes next. | **differs** (`:45`) |
| 1.1 | BPE | Cut text into tokens. | GPT-2 can't read letters. A tokenizer cuts text into tokens from a fixed dictionary. | **differs** (`:51`) |
| 1.2 | Tensors | Everything is an array of numbers. | The model never sees words. It moves arrays down a line; every array wears its shape on a tag. | **differs** (`:57`) |
| 1.3 | Blueprint | Meet the machine we're building. | Here is the whole machine on one sheet: Tiny GPT-2, 120,576 numbers, none of them trained yet. | **differs** (`:63`) |
| 2.0 | Lookup | Every token owns a row. | An embedding table is a cabinet of numbered drawers, one row per token. | match (`:77`) |
| 2.1 | Position | Order needs a stamp. | Bag of words loses who did what to whom. A second table stamps every seat. | match (`:83`) |
| 2.2 | Norm | One row at a time. | Before the math grows wild, every vector is centred and measured against a ruler. | match (`:89`) |
| 2.3 | Residual | A scratchpad that never gets erased. | Each layer reads one token's page and adds a small edit instead of replacing it. | match (`:95`) |
| 3.0 | Q · K · V | Three projections, three jobs. | One row is multiplied by three weight matrices: what I seek, what I advertise, what I hand over. | match (`:109`) |
| 3.1 | Mask | No peeking ahead. | Scale the scores, fold a screen over the future, then let softmax share out the looks. | match (`:115`) |
| 3.2 | 4 heads | Four conversations at once. | Split 64 numbers into four heads of 16, let each look differently, then merge. | match (`:121`) |
| 3.3 | In NumPy | Attention, line by line. | Read the whole causal multi-head function, one shape at a time. | match (`:127`) |
| 4.0 | GELU | A softer switch. | Each token widens to 256 numbers, passes through a soft gate, and narrows back. | match (`:141`) |
| 4.1 | Block | Read, think, add. | LayerNorm first, attention and MLP second, and the original row added back both times. | match (`:147`) |
| 4.2 | Tie head | Stack the blocks, share the dictionary. | Stack layers, polish once with ln_f, then compare the result with every row of wte. | match (`:153`) |
| 4.3 | Dry run | Run the whole thing. | Follow one prompt from token ids to six next-token probabilities. | match (`:159`) |
| 5.0 | Loss | How surprised were you? | Six probabilities, one right answer. Loss asks how much probability went to the truth. | **differs** (`:173`) |
| 5.1 | Backprop | Pass the blame backward. | Loss is one number. Backpropagation hands every weight a tiny return slip: nudge this way. | **differs** (`:179`) |
| 5.2 | AdamW | Two notebooks and a clock. | Gradients give directions. AdamW picks the stride: two running averages, a pull toward zero, and a clock. | **differs** (`:185`) |
| 5.3 | Train | Press play. | The real Tiny GPT-2 lab run. Scrub the tape and watch noise turn into text. | **differs** (`:191`) |
| 6.0 | Sampling | Pick a token, not always the top one. | A language model doesn't hand you one word. It hands you a raffle. | **differs** (`:205`) |
| 6.1 | KV cache | Don't read the whole page again. | The model already read the page. A cache stops it reading it again. | **differs** (`:211`) |
| 6.2 | GPT-2 124M | Turn the knobs up to GPT-2. | Four dials stand between Tiny GPT-2 and the real thing. | **differs** (`:217`) |
| 6.3 | One page | GPT-2, on one page. | Fold it out. Every piece you built, in one drawing. | **differs** (`:223`) |

Summary: 24/24 tabs match, 24/24 titles match, 12/24 intros differ (all of L1, L5, L6), 12/24 match (all of L2–L4).

**Lesson-level metadata:** all six lesson tabs and titles match (`gpt2.ts:37–38,69–70,101–102,133–134,165–166,197–198`). Lesson promises differ for three of six:

| Lesson | Blueprint (`lesson-N.md:3`) | `src/content/gpt2.ts` | Status |
| --- | --- | --- | --- |
| 1 | A language model has exactly one job — guess the next token — and this lesson traces the whole chain from text to tokens to shaped arrays to the 120,576-parameter Tiny GPT-2 we will build. | GPT-2 does one thing: guess what comes next. First, turn text into numbers it can chew. (`:39`) | **differs** |
| 2 | Every token gets a vector with meaning and a seat number — then a scratchpad layers write on. | same (`:71`) | match |
| 3 | Each token asks a question, posts a label, shares its page — and may only look left. | same (`:103`) | match |
| 4 | A small nonlinear brain, a shortcut around it, and a head tied to the dictionary. | same (`:135`) | match |
| 5 | Measure how surprised the model was, pass that blame backward through every operation, let AdamW turn it into careful nudges, and press play on a real Tiny GPT-2 run that learns to write. | Measure the surprise, pass the blame backward, and nudge every number. (`:167`) | **differs** |
| 6 | Turn GPT-2's logits into text you chose on purpose, make generation cheap with a cache, dial the knobs until they are the real 124M GPT-2, and keep the whole machine on one fold-out page. | Turn logits into text, stop rereading the past, and dial the knobs up to GPT-2. (`:199`) | **differs** |

## Interaction / check uniqueness matrix

Legend: "bug check" marks the four spot/plant-the-bug checks; "conveyor" marks the three conveyor-adjacent scenes. All rows are inline on open paper unless noted.

| Ch | Primary interaction / visual metaphor | Check-yourself format | Distinctness / flags |
| --- | --- | --- | --- |
| 1.0 | Railway switchyard: six station boards on probability rails, brass switch lever and `Roll the switch` draw | Taped margin flap, click-to-reveal prediction ("Same five words twice — same six odds?") | Unique; sets up branch/draw without teaching softmax |
| 1.1 | Bead-string workbench: byte-level BPE merges with brass press arm, tally board, GPT-2 vs lab cards | Spot-the-bug tally strip, tap the wrongly tagged row | **bug check #1**; distinct tally-strip visual |
| 1.2 | Shape-tag luggage run: parcel conveyor with four stations (embedding → matmul → softmax shapes), manila tags | Rubber-stamp tray fill-the-shape: press one of four stamps onto blank parcel tag | **conveyor #1**; distinct from 4.1/5.1 |
| 1.3 | Exploded workshop blueprint + parts tray, assembly slips, route strip | Drag-to-order assembly slips (5 order slots, tap-to-swap fallback, start shuffled) | Unique; drag-order is course-setup not Book 01 pipeline drag |
| 2.0 | Card-catalog cabinet: 256 drawers, active drawer pops to ruled index card, before/after training strip | Torn withdrawal slip with four numeric fill-in blanks + `Check slip` / `Show answer` | Unique; check lacks explicit keyboard/tap sentence |
| 2.1 | Position stamp rail: tokens at seats, position table stamps, swap seats demo | Three perforated ticket tabs, tear one to choose which token keeps its row | Unique physical-option check; check lacks explicit keyboard/tap sentence |
| 2.2 | Normalization ruler: bars centred/rescaled with gamma/beta controls | Inline sentence blank + three torn word chips that also drive live slider | Unique simulation-check hybrid |
| 2.3 | Scratchpad/receipt residual layer: `x + edit`, stale layer erased vs kept | Spot-the-bug on two pencil code lines inside receipt's curled edge | **bug check #2**; check lacks explicit keyboard/tap sentence |
| 3.0 | Library desk: one row × three weight matrices (`q`, `k`, `v`) as library cards/stamps | Ink-stamp true/false (`v` helps decide attention?) with two tilted stamp buttons | Unique |
| 3.1 | 6×6 score grid with wooden folding room-divider screen hiding future triangle | Click-the-cell on a fresh compact 6×6 grid (row `on`, choose future cell); roving arrows/Home/End | Distinct grid interaction; not 3.3's code walker |
| 3.2 | Four reading lamps on a rail over sentence + shape lane, split/merge four heads | Reading log with four inline selects (`choose one` placeholder) each with mini pattern tile | Unique; select-based check |
| 3.3 | `attention.py` code walker (20 lines, line-by-line stages/shapes) + fold-out schematic + verify card | Plant-the-bug tabs (3 chips) + click-to-reveal symptom strip; Run check replays verify card | **bug check #3**; distinct from 3.1 grid (code walker vs cell grid) |
| 4.0 | Reactor/dimmer bank with draggable probe along GELU curve, A/B/C flagged dimmers | Tap-the-flagged-dimmer A/B/C (which ends up barely lit?); flags peel to reveal | Unique; wording note in nice-to-haves |
| 4.1 | Conveyor diagram + graph-paper strip chart (pre-LN vs post-LN residual block, bypass, norms 35×/41×) | Flip-the-order-ticket (Pre-LN: `norm → add` vs `add → norm`) | **conveyor #2**; distinct from 1.2 (has bypass + chart + flip tickets) |
| 4.2 | Layer tower (2 vs 12 drawers) + voting booth vs `wte` ranking (tied vs separate head, `ln_f`) | Fill-the-shape parcel tag: tap number chips into `logits (__, __, __)` blanks | Unique chip-fill check |
| 4.3 | Snake-shaped control-room track dry run, stations from ids to six probabilities | Choose-the-next-station: three physical signboards (`ln_f`, `wte + wpe`, `softmax`) at station 6 | Unique; station choice vs 1.2 station-shape click |
| 5.0 | Surprise-o-meter: six probability bars, draggable brass weight, semicircular loss gauge, receipt, ruler slider | Torn-slip visual pair: compare Slip A (`p = 0.80`, loss 0.223) vs Slip B (`p = 0.15`, loss 1.897) | Unique visual pair; gentle stamps, no red X |
| 5.1 | Reverse conveyor: belt with returns trolley moving 4 stations (`Loss → Softmax → Dot product → Into the block`) | Inline sign-prediction slip under `" rug"` returns slip, two arrow-stamp buttons (`↑ +0.235` / `↓ −0.235`) | **conveyor #3**; distinct from 1.2/4.1; critical button-label fix |
| 5.2 | Hiker's valley: 1-D loss bowl, hiker position, AdamW notebooks, clock, levers | Two-lever prediction strip: `lr = 0` and `lr = 2.0`, three torn outcome tags each, `Test the levers` | Unique; gentle nudge per lever |
| 5.3 | Lab bench tape recorder: loss strip chart + play/scrub, sample printout strip, `train.py` code slip tabs, live batch strip | Spot-the-bug on batch strip (8-cell copy-of-x y row, tap wrong y byte or `Show the fix`) | **bug check #4**; **critical conflict** with live 24-cell strip (Critical 5) |
| 6.0 | Raffle counter: six ticket stubs on rail, cumulative ticket strip, T/k/p sliders, ticket slip, seeded draw | Margin dare: which token wins at T = 0? Six inline token buttons; wrong token animates T to 0 and says "Try again" | Unique; gentle (no wrong state stored); critical default-readout fix |
| 6.1 | Serving hatch: recompute wear vs cached tray, token counters, serving window | Fill-the-tally: two odometer-style counter inputs (`no cache`, `with cache`) + `Check` | Unique numeric-entry check |
| 6.2 | Dial-a-config radio bench: four dials/sliders, presets, target card, three receipts, `MATCH` stamp | Which receipt is off? Three torn receipt slips (tap or Enter/Space), gentle nudge on wrong | Unique; gentle selection helper |
| 6.3 | Fold-out poster: one tall sheet, 12 hotspots, recap.py snippet, `You built it` checklist | **None** — deliberate no-quiz per `BRIEF.md` ("No quiz"); checklist + hotspot notes are reading aids (`lesson-6.md:548,560`) | Fits BRIEF; no check added |

### Anti-repetition conclusions

- **No Book 01 Field Notes reskins.** No QuizCard clone, no bordered quiz panel, no sticky-note selection hook, no spotlight slider, no mixing palette, no head switcher, no pipeline drag. The only "sticky note" is a small in-scene prop on 5.3's code tab (`same AdamW step as 5.2`, `lesson-5.md:410`), not a loop hook. All 24 primary interactions follow their assigned `BRIEF.md` patterns.
- **Conveyor cluster (1.2, 4.1, 5.1).** Three scenes use conveyor-adjacent imagery, but the compositions and interactions are clearly different: 1.2 is a luggage/parcel conveyor with manila shape tags for tensor shapes; 4.1 adds two workshops, a bypass shortcut and a strip chart of row norms; 5.1 runs a reverse belt with a returns trolley through four backprop stations. Acceptable, but the build should keep their palettes/props visually distinct so the conveyor motif does not read as a repeated template.
- **Bug-check density (1.1, 2.3, 3.3, 5.3).** Four of 24 checks are bug-themed: tally-strip wrong tag (1.1), two pencil code lines in a receipt edge (2.3), three plant-the-bug chips + symptom strip (3.3), and batch strip byte (5.3). Each presentation is visually distinct; the count is on the high side but defensible for a code-building course. Fixing 5.3 with a separate fixed "batch slip" (Critical 5) also helps it read as its own format.
- **3.3 vs 3.1.** Clearly distinct: 3.1 is click-a-cell on a compact score grid with a folding screen; 3.3 is a 20-line code walker paired with a schematic, verify card and plant-the-bug strip.
- **Other inline checks.** Physical/inline mini-picks (3.0 stamps, 3.2 selects, 4.0 dimmers, 4.1 tickets, 4.2 chips, 4.3 signboards, 5.0 slip pair, 5.1 sign stamps, 5.2 levers, 6.0 tokens, 6.2 receipts) share an open-paper, gentle feedback language but no two share the same control shape or artwork. No red X, "Wrong" labels, or punishing failure states; wrong picks nudge or reveal and remain retryable. 6.3 has no check as assigned.
- **Panel count.** No box-in-box violations found. Chapters use open paper with at most one earned container/slip (e.g. 1.2 manila tags, 1.3 parts tray, 4.0 graph-paper slip, 3.3 single verify card/slip, 6.2 torn receipts); no stacked bordered panels.
- **Accessibility copy.** Every chapter specifies reduced-motion behaviour and no-information-loss swapping; main interactions state keyboard and tap fallbacks. Only the three L2 check sections lack a repeat keyboard/tap line (listed in nice-to-haves). All hand-lettered sentences are ≤10 words; all prose blocks are ≤110 words.
