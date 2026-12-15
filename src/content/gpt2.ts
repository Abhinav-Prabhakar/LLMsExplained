// The Building LLM series — Course 01: Re-building GPT-2 from scratch.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface Gpt2ChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface Gpt2LessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: Gpt2ChapterMeta[];
}

export const GPT2_COURSE = {
  id: "gpt2",
  series: "Building LLM",
  seriesNo: "01",
  title: "Re-building GPT-2 from scratch",
  shortTitle: "GPT-2 from scratch",
  blurb: "Build a GPT-2 that trains, writes, and fits in your head — Python and NumPy only.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#gpt2/1/0",
} as const;

export const GPT2_LESSONS: Gpt2LessonMeta[] = [
  {
    num: 1,
    tab: "Next token",
    title: "The prediction machine",
    promise: "A language model has exactly one job — guess the next token — and this lesson traces the whole chain from text to tokens to shaped arrays to the 120,576-parameter Tiny GPT-2 we will build.",
    chapters: [
      {
        num: 0,
        tab: "Next token",
        title: "It only guesses the next token.",
        intro: "A language model does one thing, over and over: read the text so far and guess what comes next.",
      },
      {
        num: 1,
        tab: "BPE",
        title: "Cut text into tokens.",
        intro: "GPT-2 can't read letters. A tokenizer cuts text into tokens from a fixed dictionary.",
      },
      {
        num: 2,
        tab: "Tensors",
        title: "Everything is an array of numbers.",
        intro: "The model never sees words. It moves arrays down a line; every array wears its shape on a tag.",
      },
      {
        num: 3,
        tab: "Blueprint",
        title: "Meet the machine we're building.",
        intro: "Here is the whole machine on one sheet: Tiny GPT-2, 120,576 numbers, none of them trained yet.",
      },
    ],
  },
  {
    num: 2,
    tab: "Vectors",
    title: "Words become vectors",
    promise: "Every token gets a vector with meaning and a seat number — then a scratchpad layers write on.",
    chapters: [
      {
        num: 0,
        tab: "Lookup",
        title: "Every token owns a row.",
        intro: "An embedding table is a cabinet of numbered drawers, one row per token.",
      },
      {
        num: 1,
        tab: "Position",
        title: "Order needs a stamp.",
        intro: "Bag of words loses who did what to whom. A second table stamps every seat.",
      },
      {
        num: 2,
        tab: "Norm",
        title: "One row at a time.",
        intro: "Before the math grows wild, every vector is centred and measured against a ruler.",
      },
      {
        num: 3,
        tab: "Residual",
        title: "A scratchpad that never gets erased.",
        intro: "Each layer reads one token's page and adds a small edit instead of replacing it.",
      },
    ],
  },
  {
    num: 3,
    tab: "Attention",
    title: "Attention, written out",
    promise: "Each token asks a question, posts a label, shares its page — and may only look left.",
    chapters: [
      {
        num: 0,
        tab: "Q · K · V",
        title: "Three projections, three jobs.",
        intro: "One row is multiplied by three weight matrices: what I seek, what I advertise, what I hand over.",
      },
      {
        num: 1,
        tab: "Mask",
        title: "No peeking ahead.",
        intro: "Scale the scores, fold a screen over the future, then let softmax share out the looks.",
      },
      {
        num: 2,
        tab: "4 heads",
        title: "Four conversations at once.",
        intro: "Split 64 numbers into four heads of 16, let each look differently, then merge.",
      },
      {
        num: 3,
        tab: "In NumPy",
        title: "Attention, line by line.",
        intro: "Read the whole causal multi-head function, one shape at a time.",
      },
    ],
  },
  {
    num: 4,
    tab: "Block",
    title: "The transformer block",
    promise: "A small nonlinear brain, a shortcut around it, and a head tied to the dictionary.",
    chapters: [
      {
        num: 0,
        tab: "GELU",
        title: "A softer switch.",
        intro: "Each token widens to 256 numbers, passes through a soft gate, and narrows back.",
      },
      {
        num: 1,
        tab: "Block",
        title: "Read, think, add.",
        intro: "LayerNorm first, attention and MLP second, and the original row added back both times.",
      },
      {
        num: 2,
        tab: "Tie head",
        title: "Stack the blocks, share the dictionary.",
        intro: "Stack layers, polish once with ln_f, then compare the result with every row of wte.",
      },
      {
        num: 3,
        tab: "Dry run",
        title: "Run the whole thing.",
        intro: "Follow one prompt from token ids to six next-token probabilities.",
      },
    ],
  },
  {
    num: 5,
    tab: "Training",
    title: "Training from scratch",
    promise: "Measure how surprised the model was, pass that blame backward through every operation, let AdamW turn it into careful nudges, and press play on a real Tiny GPT-2 run that learns to write.",
    chapters: [
      {
        num: 0,
        tab: "Loss",
        title: "How surprised were you?",
        intro: "Six probabilities, one right answer. Loss asks how much probability went to the truth.",
      },
      {
        num: 1,
        tab: "Backprop",
        title: "Pass the blame backward.",
        intro: "Loss is one number. Backpropagation hands every weight a tiny return slip: nudge this way.",
      },
      {
        num: 2,
        tab: "AdamW",
        title: "Two notebooks and a clock.",
        intro: "Gradients give directions. AdamW picks the stride: two running averages, a pull toward zero, and a clock.",
      },
      {
        num: 3,
        tab: "Train",
        title: "Press play.",
        intro: "The real Tiny GPT-2 lab run. Scrub the tape and watch noise turn into text.",
      },
    ],
  },
  {
    num: 6,
    tab: "Generate",
    title: "Generate, then scale up",
    promise: "Turn GPT-2's logits into text you chose on purpose, make generation cheap with a cache, dial the knobs until they are the real 124M GPT-2, and keep the whole machine on one fold-out page.",
    chapters: [
      {
        num: 0,
        tab: "Sampling",
        title: "Pick a token, not always the top one.",
        intro: "A language model doesn't hand you one word. It hands you a raffle.",
      },
      {
        num: 1,
        tab: "KV cache",
        title: "Don't read the whole page again.",
        intro: "The model already read the page. A cache stops it reading it again.",
      },
      {
        num: 2,
        tab: "GPT-2 124M",
        title: "Turn the knobs up to GPT-2.",
        intro: "Four dials stand between Tiny GPT-2 and the real thing.",
      },
      {
        num: 3,
        tab: "One page",
        title: "GPT-2, on one page.",
        intro: "Fold it out. Every piece you built, in one drawing.",
      },
    ],
  },
];

export function getGpt2Lesson(lesson: number): Gpt2LessonMeta {
  return GPT2_LESSONS.find((l) => l.num === lesson) ?? GPT2_LESSONS[0];
}

export function getGpt2Chapter(lesson: number, chapter: number): Gpt2ChapterMeta {
  const l = getGpt2Lesson(lesson);
  return l.chapters.find((c) => c.num === chapter) ?? l.chapters[0];
}
