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
Book 01, How Attention Works, is live; Books 02–07 sit on the shelf as
future signatures. The homepage is the library desk, almost wordless.

Routing (src/lib/route.ts, unit tested in src/lib/route.test.ts):
  "" / "#" / "#/" / "#home" / "#library" → homepage
  "#attention", "#attention/0"…"#attention/7" → lesson chapters
  legacy "#0"…"#7" → matching chapter
  unknown hash → homepage; bad chapter number (#attention/12) → 0
  lessonHash(n) builds "#attention/N" clamped to 0…7.
  In-page homepage scrolling uses buttons + scrollIntoView so the hash
  never fights the router. document.title updates per route; route
  changes focus the page h1 (or #home-title), close the compact drawer
  and scroll to top, but never on first load.

Page anatomy (top to bottom):
  1. Top bar — open-book mark + "Field Notes"; in-page buttons "The shelf"
     and "How it works" (shown ≥720px); yellow "Start reading" CTA.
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
     Book 01" CTA. Below, six upcoming covers in a 2/3-column grid, each
     with its own cloth colour, number, 220×170 hand-drawn SVG vignette
     in a cream plate, title, short blurb and status stamp ("up next" /
     "in the bindery"). Wooden shelf boards sit under every cover.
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
  7. Colophon footer (open-book mark, one line on type/source, GitHub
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
TECH
=====================================================================
React + Vite + TypeScript. rough.js for drawing. Framer Motion or GSAP for
animation. No 3D, no WebGL, no heavy charting library.
If the environment cannot run a build step, fall back to a single
self-contained HTML file with vanilla JS + rough.js from CDN — state which
you did.

Architecture
  /src/content/chapters.ts   all chapter copy, questions, answers
  /src/content/courses.ts    the 7-book shelf catalogue + chapter teasers
  /src/lib/attention.ts      pure functions: score, softmax, weightedSum,
                             sharpness scaling — with unit tests
  /src/lib/route.ts          tiny hash router + route tests
  /src/home/                 homepage: Home, HeroBook, AttentionPlayground,
                             Shelf, Vignettes, InsideBook, ChapterGlyph,
                             Method, Checkout, BookMark, home.css
  /src/components/           Doodle primitives (RoughBox, RoughArrow,
                             StickyNote, Highlighter, Slider, QuizCard,
                             SketchIcons)
  /src/chapters/             one component per chapter
Keep attention math pure and tested; keep all copy out of components.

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