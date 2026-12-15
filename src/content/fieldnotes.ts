// The main Field Notes series — Books 02–07. Book 01 (How Attention Works)
// keeps its own shell and metadata in `content/chapters.ts`.
//
// Chapter tab / title / intro strings are synced from the book blueprints in
// `design/fieldnotes/book-N.md` (see design/fieldnotes/REVIEW.md).

import type { BookId } from "../lib/route";

export interface FieldChapterMeta {
  /** 0-based, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface FieldBookMeta {
  id: BookId;
  book: string;
  title: string;
  blurb: string;
  cloth: string;
  clothDark: string;
  /** One-line promise shown in the contents drawer. */
  promise: string;
  chapters: FieldChapterMeta[];
}

export const FIELD_BOOKS: FieldBookMeta[] = [
  {
    id: "embeddings",
    book: "02",
    title: "Tokens & Embeddings",
    blurb: "Words become pieces, then points on a map.",
    cloth: "#4E735F",
    clothDark: "#385646",
    promise: "Cut text into pieces, give every piece a number, and watch meaning become a map.",
    chapters: [
      {
        num: 0,
        tab: "Counter",
        title: "Your words arrive as a paper tape.",
        intro:
          "A language model cannot read. At this counter, every sentence is cut into slips, tagged with numbers, and pinned on a map before the machine sees it.",
      },
      {
        num: 1,
        tab: "Tokens",
        title: "Cut it into pieces, not words.",
        intro: "A tokenizer snips text into pieces taken from a fixed shelf. Pieces are the size that works.",
      },
      {
        num: 2,
        tab: "IDs",
        title: "Every slip gets a number.",
        intro: "Each piece on the shelf has an address. The tag is a number you can look up, nothing more.",
      },
      {
        num: 3,
        tab: "Vectors",
        title: "Every tag pulls out a row of numbers.",
        intro: "A tag is only a hook. Behind it hangs a row of numbers: the piece's coordinates in meaning space.",
      },
      {
        num: 4,
        tab: "Map",
        title: "Words used alike pin near each other.",
        intro:
          "On the meaning map, distance is likeness. Words used in the same kinds of sentences huddle together, and sometimes a step repeats.",
      },
      {
        num: 5,
        tab: "Position",
        title: "Same slips, new order, new meaning.",
        intro: "Move the same slips into a new order and the sentence changes. Without a position signal, the model gets one bag of rows.",
      },
      {
        num: 6,
        tab: "Senses",
        title: "Neighbours cut a word's coat.",
        intro:
          "A row on the shelf holds still. In a sentence, neighbours mix their rows into a word's, so ␣bank wears one coat beside ␣river and another beside ␣savings.",
      },
      {
        num: 7,
        tab: "Build it",
        title: "Tie the front half together.",
        intro: "Five stations turn raw text into context-shaped vectors. Lay them out in order and tie the twine.",
      },
    ],
  },
  {
    id: "block",
    book: "03",
    title: "The Transformer Block",
    blurb: "Attention, a small brain, and a shortcut around both.",
    cloth: "#A94835",
    clothDark: "#843426",
    promise: "Open one transformer block and see how tokens read, think, and keep what they already knew.",
    chapters: [
      { num: 0, tab: "Hook", title: "A workshop with one rule.", intro: "Every language model repeats one small workshop. Step inside." },
      {
        num: 1,
        tab: "LayerNorm",
        title: "Keep every row on a sane scale.",
        intro: "Before the heavy rollers, each card's numbers are centred and measured.",
      },
      {
        num: 2,
        tab: "Look left",
        title: "Each card may only look left.",
        intro: "The top shelf binds earlier cards into the current one. Future cards stay shuttered.",
      },
      {
        num: 3,
        tab: "Heads",
        title: "Several readers, one stitched note.",
        intro: "Split each row into slices. Several readers bind their own notes, then the press stitches them back.",
      },
      {
        num: 4,
        tab: "MLP",
        title: "Each card thinks on its own.",
        intro: "Attention gathered from other cards. Now every card gets a private turn in a wider bed.",
      },
      {
        num: 5,
        tab: "Residual",
        title: "Add an edit, keep the page.",
        intro: "A red ribbon carries each card's original numbers around the shelves, then adds them back.",
      },
      {
        num: 6,
        tab: "Stack",
        title: "Same shape in, same shape out.",
        intro: "One block nudges a card. Stack twelve, and the same row keeps refining.",
      },
      {
        num: 7,
        tab: "Build it",
        title: "Assemble one block, run a card.",
        intro: "Lock the pre-LN block's stations into the chase in order, then run one card.",
      },
    ],
  },
  {
    id: "training",
    book: "04",
    title: "Training & Gradients",
    blurb: "Guess, measure the miss, nudge the weights.",
    cloth: "#B4842C",
    clothDark: "#8D6520",
    promise: "Watch a wild guess turn into a useful weight by measuring the miss and rolling downhill.",
    chapters: [
      {
        num: 0,
        tab: "Untrained",
        title: "An untrained model guesses wildly.",
        intro: "Before any training, the dials sit wherever chance put them — and the guesses show it.",
      },
      {
        num: 1,
        tab: "Loss",
        title: "How wrong was that guess?",
        intro: "A guess is a split of 100% across the words that could come next.",
      },
      {
        num: 2,
        tab: "Slope",
        title: "Which way is downhill?",
        intro: "A slope answers one question: nudge the dial a little — how much does the miss change?",
      },
      {
        num: 3,
        tab: "Backprop",
        title: "Pass the blame backward.",
        intro: "The loss is a complaint. Backprop works out how much of it belongs to each dial.",
      },
      {
        num: 4,
        tab: "Step size",
        title: "How big should a step be?",
        intro: "Knowing the way downhill is not enough. You also have to choose how far to move.",
      },
      {
        num: 5,
        tab: "Batches",
        title: "One card wobbles; a batch steadies.",
        intro: "Real training rarely has one tidy example. Each example tugs the slope a little differently.",
      },
      {
        num: 6,
        tab: "Momentum",
        title: "Faster, steadier, then ease off.",
        intro: "Plain descent is a careful walker. Ballast, a governor, and a clock help it move faster and settle.",
      },
      {
        num: 7,
        tab: "Run loop",
        title: "Run the loop yourself.",
        intro: "One dial, two words, six loops. Everything from this book fits in a line.",
      },
    ],
  },
  {
    id: "sampling",
    book: "05",
    title: "Sampling & Generation",
    blurb: "One word at a time, with a little luck.",
    cloth: "#3F6E72",
    clothDark: "#2D5054",
    promise: "Turn a row of odds into a sentence by picking, feeding back, and rolling again.",
    chapters: [
      {
        num: 0,
        tab: "Odds",
        title: "The model hands you a fan of maybe.",
        intro: "A fan of cards, each holding a next word — and nobody has picked one yet.",
      },
      {
        num: 1,
        tab: "Greedy",
        title: "Always taking the top gets dull.",
        intro: "Two ways to choose a card: always the top, or a roll of loaded dice.",
      },
      {
        num: 2,
        tab: "Dial",
        title: "One dial bends the odds hotter or colder.",
        intro: "Same six scores, one brass dial: turn it and watch the fan change its mood.",
      },
      {
        num: 3,
        tab: "Trim",
        title: "Trim the tail before you roll.",
        intro: "Two trimming rules for the unlikely tail: count the cards, or spend a probability budget.",
      },
      {
        num: 4,
        tab: "Loop",
        title: "A picked word becomes the next prompt.",
        intro: "One step writes a word. Then the whole longer tape goes back in.",
      },
      {
        num: 5,
        tab: "Cache",
        title: "Remember the past instead of rereading it.",
        intro: "Generation has a memory trick: keep notes on the past instead of rereading the tape.",
      },
      {
        num: 6,
        tab: "Seeds",
        title: "Same seed, same story, every time.",
        intro: "A seed is the starting number for the dice. Set it and the rolls repeat.",
      },
      {
        num: 7,
        tab: "Build",
        title: "Build a tiny paragraph machine.",
        intro: "A starter, two knobs, and a printer: your turn to write a tiny paragraph.",
      },
    ],
  },
  {
    id: "alignment",
    book: "06",
    title: "Alignment & Chat",
    blurb: "A raw completion learns to become a helpful reply.",
    cloth: "#8A536F",
    clothDark: "#674052",
    promise: "Turn an autocomplete into an assistant by teaching it from examples, preferences, and careful feedback.",
    chapters: [
      {
        num: 0,
        tab: "Complete",
        title: "A completion is not yet an answer.",
        intro: "A raw model keeps the page going. An assistant is trained to answer you.",
      },
      {
        num: 1,
        tab: "Template",
        title: "A chat is a tagged transcript.",
        intro: "Roles and tags fold a whole conversation into one line of tokens.",
      },
      {
        num: 2,
        tab: "Imitation",
        title: "Learn by copying good replies.",
        intro: "Show the model finished replies and tune it to make them more likely.",
      },
      {
        num: 3,
        tab: "Preferences",
        title: "Easier to pick than to write.",
        intro: "Graders don't need the perfect answer to know which draft is better.",
      },
      {
        num: 4,
        tab: "Reward",
        title: "Give 'better' a score, then steer.",
        intro: "A scorer learns from the picks; a dial steers the policy toward higher scores.",
      },
      {
        num: 5,
        tab: "Anchor",
        title: "Chase the score, keep the anchor.",
        intro: "An anchor keeps a reward chase from drifting into nonsense.",
      },
      {
        num: 6,
        tab: "Red team",
        title: "Probe it, score it, test again.",
        intro: "Test slips, a rubric, and stubborn red-teaming keep a model honest in use.",
      },
      {
        num: 7,
        tab: "Assemble",
        title: "From raw draft to helpful reply.",
        intro: "Line up the levers, walk one prompt through them, and keep the card.",
      },
    ],
  },
  {
    id: "capstone",
    book: "07",
    title: "Capstone: Build a Tiny GPT",
    blurb: "Assemble every piece into a small machine that writes.",
    cloth: "#35322D",
    clothDark: "#23201C",
    promise: "Bring every piece from Books 01–06 together into one small machine that writes, answers, and can be improved.",
    chapters: [
      {
        num: 0,
        tab: "Bench",
        title: "Six parts and an empty press.",
        intro: "Everything you learned is on this bench. One frame is empty.",
      },
      {
        num: 1,
        tab: "Forward",
        title: "Follow one strip through the press.",
        intro: "One strip, six stations, one crank. Watch its shape tag.",
      },
      { num: 2, tab: "Train", title: "Proof it, blame it, nudge it.", intro: "One knob, one proof strip, a real loop." },
      { num: 3, tab: "Odds", title: "Turn the dial, pull the lever.", intro: "Trained odds meet a dial, a seed, and a pull." },
      { num: 4, tab: "Reply", title: "Turn continuation into a reply.", intro: "Same press. One clip in, one judge out." },
      { num: 5, tab: "Debug", title: "Read a bad strip like a clue.", intro: "Five bad prints. Five lamps. Find the cause." },
      {
        num: 6,
        tab: "One page",
        title: "The whole press on one sheet.",
        intro: "Everything you built, open on a single sheet.",
      },
      {
        num: 7,
        tab: "Keep on",
        title: "Stamp it, then build the next one.",
        intro: "A checklist, a certificate, and a bench for what's next.",
      },
    ],
  },
];

export function getFieldBook(id: BookId): FieldBookMeta {
  return FIELD_BOOKS.find((b) => b.id === id) ?? FIELD_BOOKS[0];
}

export function getFieldChapter(id: BookId, chapter: number): FieldChapterMeta {
  const b = getFieldBook(id);
  return b.chapters.find((c) => c.num === chapter) ?? b.chapters[0];
}
