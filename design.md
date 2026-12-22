ROLE
You are a senior front-end engineer and interaction designer. You are building a
small, polished, single-purpose educational web app. Prioritize craft, clarity,
and delight over feature count.

GOAL
Build an interactive site that teaches how ATTENTION works inside an LLM
(the scaled dot-product attention mechanism, through to multi-head attention).
Audience: a curious adult who is not a mathematician and has never read a
transformer paper. Success = they can explain attention to a friend afterward.

=====================================================================
CONCEPT
=====================================================================
Frame the whole site as a hand-drawn field notebook that the learner is
co-writing. Tone: warm, curious, second person, zero hype, no emoji.

The experience is built on PREDICT → REVEAL. Before any mechanism is shown,
the learner guesses. Their guess is displayed next to "what the model does,"
and the contrast is the lesson. No answer is ever marked wrong — wrong
answers get a gentle hand-written nudge that explains the intuition.

The site is organized as 7 short chapters. Each chapter is a tight,
self-contained beat: a question as its title, a diagram, one meaningful
interaction, one micro-question. How the learner moves between chapters
(tabs, a next button, a scroll narrative, a map, a page-turn) is YOUR
decision — pick whichever best serves the predict-then-reveal rhythm and the
notebook metaphor, and state your choice and reasoning in one line before you
build.

=====================================================================
CONTENT SPINE (build exactly these 7 chapters)
=====================================================================
Use ONE toy sentence throughout, e.g.
  "The cat sat on the mat because it was tired."
Precompute an illustrative attention matrix and hardcode it. Numbers must be
internally consistent everywhere they appear and must produce patterns that
support the lesson (e.g. "it" attends strongly to "cat"). Label them once,
subtly, as "illustrative numbers, real behavior."

0. HOOK — "You already do this."
   Sentence on a torn-paper strip: "The trophy didn't fit in the suitcase
   because it was too big." Three sticky notes: trophy / suitcase / can't tell.
   Learner picks. Reveal: whatever you picked, you just weighed which words
   mattered. That's attention. Hand-drawn arrow: "→ this whole site is just
   that, but with numbers."
   Interaction: sticky-note selection → reveal.

1. TOKENS — "What does the model actually see?"
   The sentence as a strip of puzzle pieces; drag a scissors line to chop it.
   Show that "tired." becomes one piece, and that the model never sees letters.
   Interaction: drag-to-split. Micro-question: how many pieces?

2. MEANING AS POSITION — "How does a word hold meaning?"
   Words as dots on a scribbled 2D map (cat / dog / kitten / mat / tired).
   Learner drags one dot; nearest neighbors redraw. Then show the same idea
   with a little arrow from origin (this arrow = the vector).
   Interaction: drag dots. Micro-question: which is closest to "kitten"?

3. QUERY & KEY — "Who's asking? Who's answering?"
   Each token gets two doodles: a question bubble (Q) and a name tag (K).
   Hover a token → its question and its tag appear. Then a rotatable arrow:
   rotate "it"'s query arrow and watch its score with "cat" rise and fall.
   Teach: score = how much two arrows point the same way.
   Interaction: hover-reveal + rotate dial. Micro-question: which token is
   "it" most likely asking about?

4. SPOTLIGHT (the signature moment) — "How much should I look?"
   Token row. Hover/tap a token → a highlighter sweeps across the others,
   opacity proportional to attention weight. Next to it, weights as
   hand-drawn bars that sum to 1. A "temperature / sharpness" slider that
   redistributes the bars live.
   Interaction: spotlight hover + sharpness slider. Micro-question: which
   word gets the biggest highlight for "it", and why does that make sense?

5. MIXING — "What comes out the other end?"
   Each token's value (V) as a blob of paint. Animate the weighted blend of
   paints into a NEW token that flows out of the box — the token that now
   "understands" the sentence. Contrast: uniform weights = muddy grey;
   pointed weights = clear color.
   Interaction: toggle uniform/pointed weights and watch the output change.
   Micro-question: what happens to the output if all weights are equal?

6. MANY SPOTLIGHTS — "One isn't enough."
   Toggle 1 head ↔ 4 heads. Each head is a differently colored highlighter
   with its own pattern (one tracks "who did what", one tracks "what 'it'
   refers to", one tracks nearby words). Let the learner switch heads and
   see the sentence re-highlighted in that head's color.
   Include one sticky note: "in a real model there are dozens of heads, and
   they run at once." Optional second sticky: causal masking ("future words
   are hidden").
   Interaction: head toggle + per-head highlight. Micro-question: match each
   head to the pattern it seems to track.

7. PUT IT TOGETHER — "Now you build it."
   Drag labeled doodle tiles (tokens → vectors → Q/K/V → scores → softmax →
   weighted sum → output) into the right order. Then a 3-question recap and
   a final "cheat sheet" page you can screenshot: the whole pipeline as one
   hand-drawn diagram with the 5 key sentences.

=====================================================================
DESIGN SYSTEM
=====================================================================
Feel: a well-loved paper notebook, drawn in pen and marker, not a website
wearing a costume. Hand-drawn, but disciplined — generous whitespace, strong
hierarchy, never cluttered.

Palette
  paper      #FBF7EE   (page / sheet)
  paper-2    #F4EEE0   (sticky / panels)
  desk       #ECE3D0   (surface beneath the notebook)
  tab        #F1E9D9   (resting index tabs)
  ink        #23201C   (primary text & strokes)
  pencil     #6E675E   (secondary text, faint construction lines)
  pen-blue   #2F5D8C   (arrows, Q)
  marker-red #C8462F   (accents, K, callouts)
  highlight  #F6D64A   (highlighter, use multiply blend so it sits over text)
  mint       #BFE3C6   (correct / confirmation)

Type
  Body + UI: Atkinson Hyperlegible or Nunito, 18–20px base, 1.6 line-height.
  Labels, diagram text, arrows, sticky notes, chapter titles: Caveat or
  Patrick Hand. Never use the handwritten face for sentences longer than
  ~10 words. Chapter titles may be hand-lettered SVG.

Hand-drawn rendering
  Use rough.js for all boxes, arrows, circles, underlines.
  roughness 1.2–1.8 for shapes, ~2.2 for arrows, bowing 1.
  CRITICAL: set a fixed seed per element so redraws don't jitter. Nothing is
  more nauseating than a wobbling diagram.
  Add a subtle paper grain (CSS noise or SVG filter) and faint dotted grid,
  very low contrast — background texture, not foreground.
  Hand-drawn swoosh underlines under key terms. Arrows with tapered ends.
  Buttons look like doodled boxes or sticky notes; hover = tiny rotate
  (≤1.5deg) + slight lift + a pencil cursor.

Motion
  Draw-on animation via stroke-dasharray for arrows and underlines.
  Stagger reveals 60–120ms. Springs for draggable objects, 200–400ms.
  Nothing bouncy over 400ms. No parallax. No scroll-jacking.
  Full prefers-reduced-motion path: everything appears instantly, all
  interactions still work.

Text budget
  ≤ 120 words of prose per screen; most screens under 60. If a paragraph
  can become an annotation with an arrow, do that instead.

=====================================================================
INTERACTION TOOLKIT (use these, don't invent 20 more)
=====================================================================
- Predict-then-reveal card ("Your guess" vs "What the model does")
- Hover/tap-to-highlight spotlight on a token row
- Sliders (sharpness/temperature, head count) with live redraw
- Draggables (tokens, dots, pipeline tiles) with snap + spring
- Rotatable dial (query arrow angle → score)
- Toggles drawn as light switches
- Micro-quizzes: 2–4 options, non-punishing, hand-written nudge on miss
- Step-through "next" that draws the next annotation
Every interactive element must be keyboard operable and have a visible
focus state that fits the hand-drawn aesthetic (a sketched outline).

=====================================================================
LIBRARY HOMEPAGE (as built in src/home/, styles in src/home/home.css)
=====================================================================
Idea: the site is a small lending library of cloth-bound field notebooks.
Seven thin books teach "build an LLM from the ground up", read in order.
All seven Field Notes books (Book 01 How Attention Works, plus Books 02–07
at #embeddings, #block, #training, #sampling, #alignment, #capstone) are
live, and a second "Building LLM" workshop series sits below the shelf
with six live courses — Course 01 Re-building GPT-2, Course 02
Re-building Llama 3, Course 03 Re-building BERT, Course 04
Re-building Mixtral, Course 05 Re-building Qwen 2.5 and Course 06
Re-building Gemma 2 from scratch — on one shelf at #build, followed by
a fold-out comparison poster of all six. The homepage is the library
desk, almost wordless.

Routing (src/lib/route.ts, unit tested in src/lib/route.test.ts):
  "" / "#" / "#/" / "#home" / "#library" → homepage
  "#attention", "#attention/0"…"#attention/7" → Book 01 chapters
  legacy "#0"…"#7" → matching Book 01 chapter
  "#embeddings" | "#block" | "#training" | "#sampling" | "#alignment"
    | "#capstone" with optional "/<0-7>" → Field Notes Books 02–07
  "#<course>" (→ lesson 1, chapter 0) and
  "#<course>/<lesson 1-6>/<chapter 0-3>" for course in gpt2, llama3,
    bert, mixtral, qwen, gemma → Building LLM course chapters; bad
    lesson → 1/0, bad chapter → 0
  unknown hash → homepage; bad chapter number (#attention/12) → 0
  lessonHash(n), bookHash(book, n), buildCourseHash(course, lesson,
  chapter) (and the gpt2Hash alias) build canonical hashes clamped to
  their ranges.
  In-page homepage scrolling uses buttons + scrollIntoView so the hash
  never fights the router. document.title updates per route; route
  changes focus the page h1 (or #home-title), close the compact drawer
  and scroll to top, but never on first load. All six course shells
  and Field Notes book shells manage their own focus/scroll on route
  change.

Page anatomy (top to bottom):
  1. Top bar — open-book mark + "Field Notes"; in-page buttons "The shelf",
     "Building LLM" and "How it works" (shown ≥720px); yellow
     "Start reading" CTA. "Building LLM" scrolls to #build.
  2. Hero, an open cloth-bound Book 01 on the desk:
     - Left leaf: "Build an LLM, from the ground up." with a hand-drawn
       highlighter swipe; one-line promise; "start here" red arrow note;
       dark "Open Book 01" pill + "Browse the shelf" underlined button.
     - Right leaf: dog-eared corner, pulsing green dot, "Book 01 · How
       attention works", and the live AttentionPlayground: tokens whose
       highlighter backgrounds show attention weights, ink arcs to the
       top five listeners, red arcs for the hot it→cat / tired→cat
       pairs, a torn-paper tag with the top word + weight, and an "auto"
       replay chip. Until touched (or paused / reduced motion), the
       spotlight cycles it → cat → tired every 2.8s. Tokens are a
       roving-tabindex group: arrows, Home/End, Enter/Space all work.
     - Cover furniture: red ribbon bookmark (swings gently), 8 chapter
       tabs (right edge ≥1120px, wrapped chips below the book under
       that), and a yellow desk pencil. Deep blue book cloth with woven
       texture and layered page shadows.
  3. The shelf — featured Book 01 cover (larger, with vignette plate,
     title, ribbon; hovering lifts the cover and slides the ruled
     library card out beneath) beside its stamp, title, blurb and "Read
     Book 01" CTA. Below, the six other books — 02 Tokens & Embeddings,
     03 The Transformer Block, 04 Training & Gradients, 05 Sampling &
     Generation, 06 Alignment & Chat, 07 Capstone: Build a Tiny GPT — in
     a 2/3-column grid, each a live link to `#<book>/0` with its own
     cloth colour, number, 220×170 hand-drawn SVG vignette in a cream
     plate, title, short blurb and a "read it" stamp (the section note
     reads "Seven thin books, read in order. All seven are ready.").
     Wooden shelf boards sit under every cover.
  4. Inside Book 01 — an illustrated contents card (rough frame, dotted
     paper, "8 chapters" round stamp) listing all eight chapters with a
     32×32 glyph, name, teaser line and arrow; links go straight to
     #attention/N. Two columns fill down the left then right (0–3 | 4–7)
     at ≥760px.
  5. How each book works — three ink props on paper stages, labels only:
     lift-the-flap "Predict, then lift"; volvelle + sliding index tab
     "Turn, drag, play"; manila pocket with rising marked page "Keep the
     page".
  6. Closing pocket — manila checkout pocket holding a library card
     (Field Notes · Lending Library, No. 01, title, 8 tick boxes reading
     0–7, "free · eight short chapters", START stamp). IntersectionObserver
     deals the card once at 35% visibility: card slides up, checks tick
     in 60ms stagger, START stamp lands, pocket dips. The whole pocket
     is one link to #attention/0. Under reduced motion the card starts
     dealt. "Start with one sentence." headline + one-line note.
  7. Building LLM workshop shelf (#build, src/home/BuildShelf.tsx +
     build.css) — a second series below the Field Notes shelf, styled as
     a workbench corner of the same library. Heading "Building LLM" with
     crossed ruler-and-pencil crest and "workshop notes, Python + NumPy"
     tagline. Six live cloth-bound volumes stand on one bench shelf
     (3 × 2 at ≥1060px, stacked below): Re-building GPT-2, Llama 3,
     BERT, Mixtral, Qwen 2.5 and Gemma 2 from scratch, each a link to
     its first chapter with its own cloth colour (Qwen deep plum, Gemma
     teal), cover plate vignette, ribbon and "live" stamp. Under every
     cover: the title, blurb, meta line, "Start <model>" CTA, and a
     ruled six-lesson index ("Inside the build · start anywhere") with
     each lesson linking straight to `#<course>/<n>/0`. Upcoming
     courses are still supported as static covers with "in the bindery"
     stamp and no links, but all six courses are live at #gpt2, #llama3,
     #bert, #mixtral, #qwen and #gemma. No horizontal overflow at 320px.
  8. Fold-out comparison poster (src/home/SeriesPoster.tsx + home.css)
     — "The series, opened flat": one folded ruled sheet holding six
     columns, one per course, on a shared log parameter ruler (100K to
     50B; Mixtral shows installed vs active), the real Tiny loss spark
     read from each course's lab JSON, and a small hand-drawn glyph for
     the attention/routing design. Each cell carries accessible
     role="img" labels plus a text summary, and "Open the build" links
     to the course. Folds stack below 900px.
  9. Colophon footer (open-book mark, one line on type/source, GitHub
     link) and a fixed 40px pause toggle bottom-right.

Vignette signatures (cover-plate stories, ~4.8–5.8s gentle loops):
  01 Attention — highlighter on "it", ink threads to "cat" and "tired",
     "looking" note. Base pose: "it" highlighted, threads drawn.
  02 Tokens & Embeddings — "The Word Butcher's Map": scissors snip the
     tape, scraps fly to map dots labelled cat / dog / tea.
  03 The Transformer Block — "The Bookbinder's Press": two-shelf press,
     token cards, blue arcs, rollers, red residual ribbon, yellow "+".
  04 Training & Gradients — "Rolling Down the Margin": loss curve, a
     yellow bead hops down, nudges the book spines on the right.
  05 Sampling & Generation — "The Maybe Fan": probability cards fan,
     the yellow card pops out, a new dash is written.
  06 Alignment & Chat — "The Red-Pencil Reply": draft is struck out,
     feedback tab, pencil, reply bubble with mint check stamp.
  07 Capstone — "The Pocket Press": tape in, dial turns, red belt runs,
     crank turns, word strip slides out with a yellow bookmark flag.
  Qwen 2.5 cover — "The Lantern Stall": dusk market awning, three paper
     lanterns on a sagging string, moon and brass bias weights; the
     middle lantern halo breathes.
  Gemma 2 cover — "The Glass Furnace": furnace glow and two shaped
     lenses (near window / far window); the firebox breathes.

Motion & pause:
  Homepage CSS defines the complete static pose first. Every entrance
  and loop lives inside @media (prefers-reduced-motion: no-preference),
  so reduced motion is the still illustration with all content present.
  The fixed toggle (.motion-toggle, aria-pressed) adds .motion-paused to
  the homepage root, which pauses every ambient loop and the
  playground's auto-cycle; the playground's user-driven arc draw-ins
  still run, and the auto chip lets the user restart the cycle.
  Checkout deals immediately under reduced motion. Hover lifts and
  colour transitions remain.

=====================================================================
UI SHELL & NAVIGATION (as built in src/App.tsx + src/index.css)
=====================================================================
Navigation model: a loose notebook sheet resting on a desk, with index
tabs on its edge. Rationale in one line: the tabs keep every beat visible
at a glance like a real notebook's index, while the page-turn footer
keeps the linear predict → reveal lesson one thumb-tap away.
The lesson lives at "#attention/<chapter>" (legacy "#0"–"#7" still
resolve); the sheet's "The shelf" breadcrumb returns to the homepage.

Why this instead of a top tab bar:
  - A top row of tabs reads as a web-app toolbar; with eight items it
    must wrap or shrink to stay on one line, and it fights the notebook
    metaphor. Edge tabs look native to the object and the active one can
    widen and carry highlighter yellow without reflowing anything.
  - Sequential reading stays primary: Back / progress dots / Next live at
    the foot of every page, so a learner following the story never has
    to scroll up to find the next chapter. Random access is the rail's
    job, secondary and always visible on desktop.

Shell geometry (chapters never know about the shell):
  Desktop ≥ 1080px  sheet 832px wide, pushed 172px left of centre to
                    clear a right-edge rail of 8 index tabs (resting
                    156px, active 168px, tab 42–44px tall, 7px gaps).
  < 1080px (compact) the sheet still grows to 832px at ≥900px, but the
                    rail is replaced by one tab sticking out of the
                    sheet's top-left corner showing the current chapter
                    number, name and chevron. Tapping it opens a
                    "Contents" drawer inside the sheet listing all
                    chapters with titles. Escape, an outside tap, or
                    tabbing out closes it; Escape returns focus to the
                    tab.
  Two loose sheets peek from behind the current sheet (pseudo-elements),
  with a red notebook margin rule (left 62px desktop, 22px ≥640px) and
  paper grain over a very faint 24px dot grid.

Content width contract (keep exact when touching the shell):
  280px at 320px viewport · 350px at 390px · 480px at 640px ·
  608px at 768px and up (the original max-w-3xl column).
  Implemented with sheet padding 13px base / 55px ≥640px / 111px ≥900px
  and 1px sheet borders; stage padding 6px base / 24px ≥640px.
  At ≥1080px the rail sits at left: 100% of the 832px notebook, top
  104px; the active tab overlaps the sheet edge by 2px.

Tabs & type:
  Index tabs use Patrick Hand 1.25rem with Caveat chapter numbers. Active
  tab = highlight yellow, 2px ink border, bold; resting tabs = tab
  stock, soft ink border. The compact chapter tab uses the same recipe
  at 40px tall, 11px top radii. Focus-visible stays the shared 2.5px
  dashed pen-blue outline.
  Lesson header is a breadcrumb, not an eyebrow: open-book mark + "The
  shelf" link (#home, .shelf-crumb) on the left, running head "Book 01
  · How attention works" in Patrick Hand on the right (hidden <640px).
  The old tagline and "Chapter X of 7" line are gone.

Copy & control trims (fewer eyebrows, more pictures):
  - QuizCard opens with a yellow "?" speech-bubble doodle + hand-lettered
    "guess first"; no uppercase eyebrow.
  - Ch3 draws Q as a rough speech bubble with a "?" badge and tail, and
    K as a red-framed name tag with a punched hole and string; labels
    live inside the drawings.
  - Ch1 cut/tape actions are icon-over-label tools (scissors, tape).
  - Ch7 steps are manila folder tabs numbered 1–3 with icons; the label
    only shows on the active tab (full name in aria-label + title).
    Cheat sheet opens with a dashed tear-line + scissors instead of an
    eyebrow, and print is a printer icon-over-label tool.
  - Extra helper sentences were cut in Ch0, Ch1, Ch2, Ch3, Ch4, Ch5,
    Ch6 and Ch7; keyboard hints move to title/aria-label where visual
    space is precious.

Keyboard & motion:
  - Rail tabs come first in DOM order; on compact widths the chapter tab
    is first inside the sheet, so Tab reaches navigation before content.
  - Changing route focuses the new <h1> (tabIndex -1) — or #home-title on
    the homepage — scrolls to top, and lessons play a 300ms page-in
    (opacity + 8px rise). Initial page load does not steal focus.
    document.title is "<tab> · How Attention Works — Field Notes" on
    lessons and "Field Notes — build an LLM from the ground up" on home.
  - Shell transitions are colour/border/shadow and a 6px width nudge,
    160–200ms; everything collapses to instant under
    prefers-reduced-motion.
  - The footer shows ← Back (disabled at chapter 0), 8 progress dots on
    ≥640px, and the next chapter by name; the last page offers an anchor
    "Back to the shelf →" pointing at #home.

=====================================================================
BUILDING LLM SERIES (as built in src/build/ and src/{gpt2,llama3,bert,mixtral}/)
=====================================================================
A second, separate series of hands-on build courses in the same notebook
language, six volumes × 6 lessons × 4 chapters = 144 chapters. Every
chapter is a drawn scene, a tiny interaction, a verified Python + NumPy
snippet, and an inline check. All six share one shell:

Course shell (src/build/Course.tsx + src/gpt2/course.css):
  Same notebook-on-a-desk geometry and content-width contract as Field
  Notes. Two navigation layers:
    - ≥1080px: six lesson divider tabs across the top edge (two-digit
      number + short lesson name) and a right-edge rail of the four
      chapter tabs for the active lesson. Footer Back/Next crosses
      lesson boundaries; 24-tick progress (6 groups × 4) shows the whole
      course; the last chapter offers "Back to the library →".
    - compact: one chapter tab at top-left and a Lesson N/6 pill at
      top-right both open one shared Contents drawer holding all six
      lessons and the active lesson's four chapters. Escape, outside
      tap, or switching route closes it; Escape returns focus.
  Header: "The library" crumb (#home), running head "Building LLM ·
  <course title>" ≥700px, lesson pill as needed. A header
  "Search the library" button opens the global search overlay. Every
  visited chapter gets a mint tick in the lesson tabs, chapter rail,
  Contents drawer and lesson index (src/components/ProgressMarks.tsx,
  src/lib/progress.ts; localStorage key fieldnotes.progress.v1). Lesson
  1 chapter 0 also renders the SeriesBridge slip ("what changed since
  the previous course") above the chapter. Course-specific drawer ids
  and labels keep all six shells distinct.
  Route changes focus the h1, scroll to top, update document.title to
  "<chapter tab> · <short title> — Field Notes". Reduced motion: all
  scenes rest in a complete static pose and skip timers/loops.
  Each course directory holds data.ts (course canon + lab config),
  registry.tsx, lab/tinyRun.json with a test, and
  chapters/lessonN/ChN_M*.tsx with a scoped lesson.css (prefixes .llN-
  for Llama 3, .bN- for BERT, .mxN- for Mixtral, .lN- for GPT-2, .qwN-
  for Qwen 2.5, .gmN- for Gemma 2).
  Chapter interaction/check formats are unique per chapter across all
  six courses (railway switchyard + flap, bead-string BPE press + tally
  strip, shape-tag luggage run + stamp tray, exploded blueprint + slip
  ordering, and so on; see design/*/lesson-*.md and design/gpt2/REVIEW.md).
  Original GPT-2 shell files (src/gpt2/Gpt2Course.tsx + course.css) are
  now a thin wrapper over the generic shell.
  Shared kit lives in src/gpt2/kit/ (CodeBlock, python.ts highlighter +
  tests, ui.tsx, kit.css) and is reused unchanged by all six courses.

Course 01 — Re-building GPT-2 (src/content/gpt2.ts, src/gpt2/data.ts):
  Lesson 01 Next token — The prediction machine: next token, BPE,
    tensors/shapes, exploded blueprint of the machine.
  Lesson 02 Vectors — Words become vectors: embedding lookup, position
    stamps, LayerNorm, residual stream.
  Lesson 03 Attention — The attention trick: Q/K/V, causal mask, four
    heads, the NumPy function line by line.
  Lesson 04 Block — The transformer block: GELU + MLP, pre-LN block and
    residual bypass, stacking + tied head, full dry run on one prompt.
  Lesson 05 Training — Training from scratch: cross-entropy loss,
    backprop, AdamW, real Tiny GPT-2 run playback.
  Lesson 06 Generate — Generate & scale: temperature / top-k / top-p
    sampling, KV cache, scaling dials to GPT-2 small, one-page recap.
  Shared canon: byte-level toy vocab 256, block 64, embd 64, 4 heads,
  2 layers, MLP 256 → 120,576 parameters for Tiny GPT-2; real GPT-2
  small = 124,439,808 parameters; prompt "the cat sat on the" →
  [" mat"," rug"," floor"," sofa"," bed"," moon"] with logits
  [3.0, 2.4, 2.0, 1.5, 1.0, 0.2], probs
  [0.428, 0.235, 0.157, 0.096, 0.058, 0.026], loss 0.848, ppl 2.34.
  Real lab run (scripts/tiny_gpt2_lab.py → src/gpt2/lab/tinyRun.json,
  tested by tinyRun.test.ts): 120,576 params, gradient-check max rel
  error 8.1e-7, 800 steps, loss 5.5456 → 0.078682, 81 loss points,
  6 checkpoints (0/80/200/400/600/800), deterministic final sample.

Course 02 — Re-building Llama 3 (src/content/llama3.ts, src/llama3/data.ts):
  Lesson 01 New llama — The 8B guesser: next token, 128,256-piece
    tokenizer, array shapes, Tiny Llama blueprint.
  Lesson 02 Clean signals — Embedding lookup, RMSNorm, RoPE dials,
    residual stream.
  Lesson 03 Grouped look — Q/K/V, scaled causal mask, GQA sharing,
    attention in NumPy line by line.
  Lesson 04 SwiGLU feed — gated SwiGLU, pre-norm block, separate untied
    head, full dry run to six odds.
  Lesson 05 Training run — cross-entropy loss, backprop, AdamW warmup +
    cosine schedule, real Tiny Llama run playback.
  Lesson 06 Serve at size — top-p sampling, GQA KV cache, 8B dials,
    one-page field guide.
  Shared canon: Tiny 125,248 params (vocab 128,256, d_model 64, 2 layers,
  4 query / 2 KV heads, hidden 176, θ 500,000); Llama 3 8B =
  8,030,261,248 params, 70B = 70,553,706,496 params; canonical prompt
  "the harbor at dawn was" → six odds topped by " quiet" 0.803278,
  loss 0.858, ppl 2.36.
  Real lab run (scripts/tiny_llama_lab.py → src/llama3/lab/tinyRun.json):
  700 steps, loss 5.5056 → 0.070651, 73 loss points, 6 checkpoints
  (0/70/175/350/525/700), final sample contains "the harbor at dawn was
  quiet".

Course 03 — Re-building BERT (src/content/bert.ts, src/bert/data.ts):
  Lesson 01 Blank filler — fill-the-blank next-token contrast, WordPiece
    and ## pieces, one packed sequence, Tiny BERT blueprint.
  Lesson 02 Three stamps — token + segment + position sums, post-
    LayerNorm, 80/10/10 masking, padding masks.
  Lesson 03 Both ways — Q/K/V without a causal curtain, full score grid,
    12 heads, bidirectional attention in NumPy.
  Lesson 04 Encoder — GELU, post-LN encoder block, tied MLM decoder +
    pooler, full dry run to the canonical fill.
  Lesson 05 Pretraining — masked-only MLM loss, tied-embedding
    backprop, AdamW schedule, real Tiny BERT run playback.
  Lesson 06 Use the reader — classification head, sentence pairs,
    scaling to BERT-base, one-page two-way manual.
  Shared canon: Tiny 129,798 params (vocab 260, hidden 64, 2 layers,
  4 heads, FFN 256, max pos 64, ε 1e-5 lab / 1e-12 teaching); BERT-base
  110,106,428 params, BERT-large 336,226,108; canonical prompt
  "[CLS] the cat sat on the [MASK] [SEP]" → "mat" with 0.998207
  probability, loss 0.813.
  Real lab run (scripts/tiny_bert_lab.py → src/bert/lab/tinyRun.json):
  1,500 steps, loss 5.5591 → 0.088986, 153 loss points, 6 checkpoints
  (0/150/375/750/1125/1500), fill test target/prediction "mat".

Course 04 — Re-building Mixtral (src/content/mixtral.ts, src/mixtral/data.ts):
  Lesson 01 Two experts — switchboard with 8 experts and top-2 routing,
    32,000-piece SentencePiece tokens, shapes, Tiny Mixtral blueprint.
  Lesson 02 Shared road — embedding tickets, RMSNorm, RoPE, GQA with
    32 query / 8 KV heads.
  Lesson 03 The router — SwiGLU expert bench, router top-2 softmax,
    weighted blend, top-2 routing in NumPy.
  Lesson 04 Load & stack — batch dispatch/scatter, load balancing and
    optional aux loss, layer stack, dry run.
  Lesson 05 Training mix — selective blame, gate gradients, AdamW with
    load gauge, real Tiny Mixtral run playback.
  Lesson 06 Serve the mix — shared KV cache, batching for expert stacks,
    scaling to 8x7B, one-page signal-box field guide.
  Shared canon: Tiny 255,296 total / 107,840 active params (8 experts,
  top-2, d_model 64, hidden 64, 2 layers, vocab 256); Mixtral 8x7B
  46,702,792,704 total / 12,879,925,248 active; router gates
  [0.622, 0.378]; canonical prompt "the train pulled into the" → six
  odds topped by " station", loss 0.816, ppl 2.26.
  Real lab run (scripts/tiny_mixtral_lab.py → src/mixtral/lab/tinyRun.json):
  700 steps, loss 5.5697 → 0.076482, 73 loss points, 6 checkpoints
  (0/70/175/350/525/700), expert load sum 4,096 across all 8 experts,
  final sample contains "the train pulled into the station".

Course 05 — Re-building Qwen 2.5 (src/content/qwen.ts, src/qwen/data.ts):
  Lesson 01 First stall — The next-token guesser: next token, 152K vocab
    and Qwen's tokenizer pieces, array shapes, Tiny Qwen blueprint.
  Lesson 02 Lantern row — Embedding lookup, RMSNorm, RoPE θ 1,000,000,
    grouped attention layout.
  Lesson 03 Wick & mirror — SwiGLU hidden 176, the learned Q/K/V biases
    (128 per layer, 256 total), parameter tallies, full block.
  Lesson 04 Stall frame — Stack, RoPE positions, untied lm_head, dry run.
  Lesson 05 Paying up — Cross-entropy loss, backprop through biases,
    AdamW warmup + cosine, real Tiny Qwen run playback.
  Lesson 06 Closing time — Sampling, GQA KV cache, scaling to 7B/72B,
    one-page night-market convergence map.
  Shared canon: Tiny 125,504 params (exactly 256 more than Tiny Llama:
    vocab 256, d_model 64, 2 layers, 4 Q / 2 KV heads, head_dim 16,
    SwiGLU hidden 176, RoPE θ 1,000,000, eps 1e-6, Q/K/V biases only,
    untied lm_head; 502,016 B fp32); Qwen2.5-7B 7,615,616,512 params
    (tied 7,070,619,136; 15.23 GB bf16); Qwen2.5-72B 72,706,203,648;
    family 0.5B–72B listed. Canonical prompt "the lantern merchant
    opened the" → [" stall"," gate"," ledger"," crate"," shutters",
    " curtain"], probs [0.448392, 0.246083, 0.149257, 0.081914, 0.049683,
    0.024672], loss 0.802088, ppl 2.23.
  Real lab run (scripts/tiny_qwen_lab.py → src/qwen/lab/tinyRun.json):
  700 steps, loss 5.513595 → 0.075409, 73 loss points, 6 checkpoints
  (0/70/175/350/525/700), final sample contains "the lantern merchant
  opened the stall."; top " stall" p 0.809585.

Course 06 — Re-building Gemma 2 (src/content/gemma.ts, src/gemma/data.ts):
  Lesson 01 First pane — Next token, Gemma's tokenizer/catalogue,
    shapes, Tiny Gemma blueprint (separate vs tied lm_head).
  Lesson 02 Ground glass — Embedding ×8 scale, RMSNorm (1 + w), RoPE
    θ 10,000, sandwich pre/post norms.
  Lesson 03 Through glass — Unbiased Q/K/V, sliding-window local
    layer 0 (window 8) + global layer 1, attention softcap 50, softmax
    in NumPy.
  Lesson 04 Furnace cell — GeGLU with tanh-approximated GELU hidden
    256, block with four norms, tied head, final softcap 30, dry run.
  Lesson 05 Firing run — Cross-entropy loss, backprop, AdamW, real Tiny
    Gemma run playback.
  Lesson 06 Showroom — Sampling, KV cache steppers (2B 104 KiB/token,
    capped 624 MiB), scaling to 2B/9B/27B, one-page glassworks cutaway.
  Shared canon: Tiny 139,840 params (vocab 256, d_model 64, 2 layers
    alternating local window 8 + global, 4 Q / 2 KV, head_dim 16, GeGLU
    hidden 256, embedding ×8, RMSNorm eps 1e-6 with (1+w), five norms,
    attention softcap 50, final softcap 30, tied head, no biases; 559,360 B
    fp32); Gemma 2 2B 2,614,341,888 params (untied 3,204,165,888), 9B
    9,241,705,984, 27B 27,227,128,320; 2B KV 104 KiB/token capped
    624 MiB, 9B 336 KiB/token capped 2,016 MiB, 27B 368 KiB/token
    capped 2,208 MiB. Canonical prompt "the glassblower shaped the" →
    [" lens"," bowl"," vase"," pane"," bead"," flame"], probs [0.439104,
    0.266330, 0.146165, 0.080217, 0.044024, 0.024161], loss 0.823020,
    ppl 2.28.
  Real lab run (scripts/tiny_gemma_lab.py → src/gemma/lab/tinyRun.json):
  700 steps, loss 5.54448 → 0.074257, 73 loss points, 6 checkpoints
  (0/70/175/350/525/700), final sample contains "the glassblower shaped
  the lens."; top " lens" p 0.797743.

Shared snippet rules: Python + NumPy + stdlib only; every chapter snippet
was run and its printed output matches the blueprint; code blocks use the
small custom highlighter in src/gpt2/kit/python.ts with tests. Every
course ends with a fold-out "One page" field guide poster (the allowed
series signature).

Library features shared by the shell (src/components/ + src/lib/):
  - Progress (src/lib/progress.ts, progress.test.ts): {visited, last,
    updatedAt} in localStorage fieldnotes.progress.v1; App marks every
    canonical route hash (not home) on route change. Home's
    ContinueReading slip shows the last chapter's live title from the
    search index, a visited-count meter and "Clear progress".
  - Series bridge (src/content/seriesChanges.ts + test,
    src/components/SeriesBridge.tsx): six entries, each with title,
    lead, facts, carousel "kept from" line and route chain; rendered
    only on lesson 1 chapter 0. GPT-2 opens as "Series start"; Gemma 2
    is stitched from Qwen 2.5.
  - Global search (src/lib/searchIndex.ts + test, src/lib/searchOverlay.ts,
    src/components/SearchOverlay.tsx): 248 entries across all books and
    courses (chapter entries, plus featured starting points); overlay
    dialog with combobox/listbox semantics, optimistic focus trap,
    scroll lock and polite status; opens from header buttons, ⌘/Ctrl+K,
    or "/" outside inputs; Escape closes and restores focus; picking a
    result navigates.

=====================================================================
FIELD NOTES BOOKS 02–07 (as built in src/books/)
=====================================================================
The remaining six Field Notes books are now live at the routes above:
  02 Tokens & Embeddings (#embeddings, green) — The Word Butcher's Map
  03 The Transformer Block (#block, red) — The Bookbinder's Press
  04 Training & Gradients (#training, ochre) — Rolling Down the Margin
  05 Sampling & Generation (#sampling, teal) — The Maybe Fan
  06 Alignment & Chat (#alignment, plum) — The Red-Pencil Reply
  07 Capstone: Build a Tiny GPT (#capstone, charcoal) — The Pocket Press
Each book has 8 chapters (0–7) with its own 8-chapter story, shared toy
data, and a distinct primary interaction and check format per chapter
(design/fieldnotes/book-N.md; audit in design/fieldnotes/REVIEW.md).
Book 01 (#attention) and its shell/chapters are untouched.

Catalogue & shell:
  src/content/fieldnotes.ts holds each book's number, title, blurb,
  cloth colours, promise, and its 8 chapters' tab/title/intro synced
  from the blueprints; chapter strings are unit tested
  (fieldnotes.test.ts), and route round-trips are covered in route.test.ts.
  src/books/FieldBook.tsx + book.css render the same notebook-on-a-desk:
  eight right-edge chapter tabs ≥1080px, or a compact chapter tab that
  opens an 8-chapter Contents drawer with the book's cloth dot, promise
  and chapter titles (Escape/outside tap/focus-out closes it). Header
  shows "The shelf" crumb + running head "Book 0N · Title" (≥700px).
  Footer: Back (disabled at 0), 8 progress ticks (≥560px), Next named
  chapter; at chapter 7 it carries on to the next book's chapter 0,
  and Book 07 ends with "Back to the shelf →". Route changes focus the
  h1, scroll to top, and set document.title to
  "<chapter tab> · <book title> — Field Notes". Chapter scenes live in
  src/books/<id>/ (Ch0.tsx–Ch7.tsx, book.css `.bN-`-prefixed, local
  helpers, tests where math is pure) and register in src/books/registry.tsx.
  As with everything else, reduced-motion shows a complete static pose,
  every interaction is keyboard/tap operable, and checks are inline parts
  of the page with gentle hand-written nudges (no red X, no QuizCard).

=====================================================================
TECH
=====================================================================
React + Vite + TypeScript. rough.js for drawing. Framer Motion or GSAP for
animation. No 3D, no WebGL, no heavy charting library.
If the environment cannot run a build step, fall back to a single
self-contained HTML file with vanilla JS + rough.js from CDN — state which
you did.

Architecture
  /src/content/chapters.ts   Book 01 copy, questions, answers
  /src/content/courses.ts    the Field Notes shelf catalogue + teasers
  /src/content/fieldnotes.ts Field Notes Books 02–07 catalogue (synced)
  /src/content/gpt2.ts       GPT-2 course metadata (lessons/chapters)
  /src/content/llama3.ts     Llama 3 course metadata (lessons/chapters)
  /src/content/bert.ts       BERT course metadata (lessons/chapters)
  /src/content/mixtral.ts    Mixtral course metadata (lessons/chapters)
  /src/content/qwen.ts       Qwen 2.5 course metadata (lessons/chapters)
  /src/content/gemma.ts      Gemma 2 course metadata (lessons/chapters)
  /src/content/buildCourses.ts Building LLM shelf catalogue (6 live volumes)
  /src/content/seriesChanges.ts "What changed since…" bridge copy + test
  /src/lib/progress.ts       saved-progress store (localStorage) + test
  /src/lib/searchIndex.ts    whole-library search index + test
  /src/lib/searchOverlay.ts  open/close/query store for the search dialog
  /src/lib/attention.ts      pure functions: score, softmax, weightedSum,
                             sharpness scaling — with unit tests
  /src/lib/route.ts          tiny hash router + route tests for all series
  /src/home/                 homepage: Home, HeroBook, AttentionPlayground,
                             Shelf, BuildShelf, Vignettes, InsideBook,
                             ChapterGlyph, Method, Checkout, BookMark,
                             ContinueReading, SeriesPoster, home.css,
                             build.css
  /src/build/Course.tsx      generic Building LLM course shell (lessons,
                             chapter rail, compact Contents drawer)
  /src/gpt2/                 GPT-2 course wrapper (Gpt2Course, course.css),
                             shared kit (CodeBlock, Python highlighter,
                             kit.css, data.ts), lab data (tinyRun.json +
                             test), chapters/lesson1…lesson6, registry.tsx
  /src/llama3/               Llama 3 course: Llama3Course, data.ts,
                             registry.tsx, lab/tinyRun.json + test,
                             chapters/lesson1…lesson6 (+ lesson.css)
  /src/bert/                 BERT course: BertCourse, data.ts, registry.tsx,
                             lab/tinyRun.json + test, chapters/lesson1…lesson6
  /src/mixtral/              Mixtral course: MixtralCourse, data.ts,
                             registry.tsx, lab/tinyRun.json + test,
                             chapters/lesson1…lesson6
  /src/qwen/                 Qwen 2.5 course: QwenCourse, data.ts,
                             registry.tsx, lab/tinyRun.json + test,
                             chapters/lesson1…lesson6 (+ lesson.css)
  /src/gemma/                Gemma 2 course: GemmaCourse, data.ts,
                             registry.tsx, lab/tinyRun.json + test,
                             chapters/lesson1…lesson6 (+ lesson.css)
  /src/books/                Field Notes Books 02–07 shell (FieldBook,
                             book.css, registry.tsx) + per-book dirs
                             embeddings/, block/, training/, sampling/,
                             alignment/, capstone/
  /src/components/           Doodle primitives (RoughBox, RoughArrow,
                             StickyNote, Highlighter, Slider, QuizCard,
                             SketchIcons) plus library chrome
                             (SearchOverlay, SeriesBridge, ProgressMarks,
                             library.css)
  /src/chapters/             Book 01 chapter components
  /scripts/tiny_gpt2_lab.py  reproducible real Tiny GPT-2 training run
  /scripts/tiny_llama_lab.py reproducible real Tiny Llama training run
  /scripts/tiny_bert_lab.py  reproducible real Tiny BERT training run
  /scripts/tiny_mixtral_lab.py reproducible real Tiny Mixtral training run
  /scripts/tiny_qwen_lab.py  reproducible real Tiny Qwen 2.5 training run
  /scripts/tiny_gemma_lab.py reproducible real Tiny Gemma 2 training run
  /scripts/qa_smoke.py       Playwright live-site QA harness
  /design/                   briefs, blueprints, builder contracts and
                             review notes for all series
Keep pure math/data tested; keep all copy out of components.

No backend. No auth. No analytics. No external network calls except fonts
(self-host them if possible).

=====================================================================
ACCESSIBILITY & RESPONSIVENESS
=====================================================================
- Works at 375px wide, one-handed. Drag interactions get tap fallbacks.
- Body text contrast ≥ 4.5:1. Never rely on color alone to convey meaning.
- aria-live for reveals and quiz feedback; proper labels on all controls.
- prefers-reduced-motion fully honored.
- First meaningful paint < 1.5s; no layout shift on font load.

=====================================================================
ACCEPTANCE CRITERIA
=====================================================================
1. All 7 chapters exist, in order, each with ≥1 interaction and ≥1 question.
2. The spotlight interaction in chapter 4 feels like the centerpiece — smooth,
   instant, obviously connected to the numbers beside it.
3. Attention numbers are identical everywhere they appear on the site.
4. Nothing wobbles or jitters on redraw; all rough.js elements are seeded.
5. Full keyboard path through the entire site.
6. Reduced-motion mode loses no information.
7. Usable at 375px.
8. A final cheat-sheet page that stands alone as a screenshot.
9. No console errors, no network calls except fonts.

=====================================================================
PROCESS
=====================================================================
1. First, output a short plan: the chapter-by-chapter content outline, the
   component inventory, the design tokens, the exact toy sentence + the
   attention matrix you'll hardcode, and your chosen navigation model with a
   one-line rationale. Keep it under one page.
2. Then build the doodle primitive library and the attention math with tests,
   before any chapter.
3. Then build chapters in order, verifying each against the acceptance
   criteria as you go.
4. Finally, do a QA pass: keyboard-only run-through, 375px run-through,
   reduced-motion run-through. Report what you checked.

Ask me a question only if something is truly blocking. Otherwise pick a
sensible default, note it in one line, and keep moving.

NON-GOALS
Do not explain backprop, training, tokenizers, positional encodings,
layer norm, or full transformer blocks. One sticky note may mention they
exist. Do not build a real model. Do not add a blog, an about page, a
newsletter box, or a dark mode.