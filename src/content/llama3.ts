// The Building LLM series — Course 02: Re-building Llama 3.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface Llama3ChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface Llama3LessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: Llama3ChapterMeta[];
}

export const LLAMA3_COURSE = {
  id: "llama3",
  series: "Building LLM",
  seriesNo: "02",
  title: "Re-building Llama 3",
  shortTitle: "Llama 3 from scratch",
  blurb: "Same one job — guess the next token — rebuilt as an 8-billion-parameter Llama 3 machine, one NumPy array at a time.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#llama3/1/0",
} as const;

export const LLAMA3_LESSONS: Llama3LessonMeta[] = [
  {
    num: 1,
    tab: "New llama",
    title: "The 8B guesser",
    promise: "Same next-token job, new machinery: 128,256 tokens, grouped attention, SwiGLU and RoPE, mapped onto a 125,248-parameter Tiny Llama.",
    chapters: [
      {
        num: 0,
        tab: "Next token",
        title: "It still only guesses one token.",
        intro: "Llama 3 is an 8-billion-parameter next-token machine. The job is familiar; the machinery is new.",
      },
      {
        num: 1,
        tab: "Tokens",
        title: "128,256 pieces on the shelf.",
        intro: "Llama 3's tokenizer grew to 128,256 pieces, including special tokens that mark turns.",
      },
      {
        num: 2,
        tab: "Shapes",
        title: "Arrays with a seat belt.",
        intro: "A batch of token ids rides the Llama pipeline. GQA and RoPE add new turns to the road.",
      },
      {
        num: 3,
        tab: "Blueprint",
        title: "Tiny Llama, 125,248 numbers.",
        intro: "Here is every part of Tiny Llama spread flat: 125,248 numbers, two layers, and every Llama 3 trick in miniature.",
      },
    ],
  },
  {
    num: 2,
    tab: "Clean signals",
    title: "Numbers that behave",
    promise: "Every token pulls a clean vector: RMSNorm scales it, RoPE turns its positions, and a protected residual stream carries it forward.",
    chapters: [
      {
        num: 0,
        tab: "Embedding",
        title: "Every token pulls one ticket.",
        intro: "The embedding table is a rack of 128,256 numbered tickets; each token id picks its row.",
      },
      {
        num: 1,
        tab: "RMSNorm",
        title: "Scale without centring.",
        intro: "Llama 3 drops the subtraction: RMSNorm divides a row by its root-mean-square, then a learned dial rescales it.",
      },
      {
        num: 2,
        tab: "RoPE",
        title: "Positions turn the dial.",
        intro: "Llama 3 doesn't add a position vector. It rotates each Q/K pair by an angle set by the token's seat.",
      },
      {
        num: 3,
        tab: "Residual",
        title: "A clean line to write on.",
        intro: "Each Llama layer reads a normalised copy of the stream, then adds its edit back to the untouched original.",
      },
    ],
  },
  {
    num: 3,
    tab: "Grouped look",
    title: "Attention, shared in groups",
    promise: "Q, K and V projections, a scaled causal mask, GQA sharing, and all of Llama 3's attention written out in NumPy.",
    chapters: [
      {
        num: 0,
        tab: "Q · K · V",
        title: "Three cuts of one vector.",
        intro: "One row meets four matrices: query, key, value, and a final mixer. Llama 3 adds no biases here.",
      },
      {
        num: 1,
        tab: "Mask",
        title: "Only look back — and scale.",
        intro: "Scores are dot products divided by √head_dim. A causal lid hides every seat that hasn't happened yet.",
      },
      {
        num: 2,
        tab: "GQA",
        title: "Four queries share one key.",
        intro: "Llama 3 has 32 query heads but only 8 key/value heads. Each KV pair is copied four times to save memory.",
      },
      {
        num: 3,
        tab: "In NumPy",
        title: "Grouped attention, line by line.",
        intro: "All of Llama 3's attention in one function: project, reshape, rotate, share, mask, mix.",
      },
    ],
  },
  {
    num: 4,
    tab: "SwiGLU feed",
    title: "The Llama block",
    promise: "A gated SwiGLU feed-forward, a pre-norm block, a separate output head, and a full dry run to the canonical six odds.",
    chapters: [
      {
        num: 0,
        tab: "SwiGLU",
        title: "Three matrices, one gate.",
        intro: "Llama 3's feed-forward block has a gate, an up path, and a down path. The gate decides how much flows through.",
      },
      {
        num: 1,
        tab: "Block",
        title: "Normalise, look, add. Again.",
        intro: "A Llama block is two pre-norm sublayers: grouped attention, then SwiGLU, each added back to the stream.",
      },
      {
        num: 2,
        tab: "Head",
        title: "Stack, polish, then a separate head.",
        intro: "Llama 3 stacks 32 blocks, applies one last RMSNorm, and multiplies by a separate output matrix. Nothing is tied.",
      },
      {
        num: 3,
        tab: "Dry run",
        title: "From ids to six odds.",
        intro: "Follow a prompt all the way through Tiny Llama and read its six next-token probabilities.",
      },
    ],
  },
  {
    num: 5,
    tab: "Training run",
    title: "Training an 8B recipe",
    promise: "Measure surprise, send blame back through gate and norm, follow AdamW's warmup-and-cosine clock, and press play on a real Tiny Llama run.",
    chapters: [
      {
        num: 0,
        tab: "Loss",
        title: "How much did the surprise cost?",
        intro: "The right answer was quiet. Cross-entropy takes the probability Llama 3 gave it and reads off the surprise.",
      },
      {
        num: 1,
        tab: "Backprop",
        title: "Only the chosen path gets blame.",
        intro: "Blame flows back through every add, norm, gate, and rotation. It starts at softmax: probability minus one-hot.",
      },
      {
        num: 2,
        tab: "AdamW",
        title: "A schedule for a long climb.",
        intro: "Llama 3 warms up, then follows a cosine slope downward. AdamW keeps two running notebooks for every weight.",
      },
      {
        num: 3,
        tab: "Train",
        title: "Press play on Tiny Llama.",
        intro: "A real Tiny Llama training run: loss falls, and the blank verse turns into a harbor sentence.",
      },
    ],
  },
  {
    num: 6,
    tab: "Serve at size",
    title: "Generate, cache, scale",
    promise: "Sample with taste, cache fewer keys with GQA, turn the dials to 8.03B, and fold the whole build onto one field-guide page.",
    chapters: [
      {
        num: 0,
        tab: "Sampling",
        title: "Draw from the funnel, with taste.",
        intro: "Temperature softens or sharpens the odds; top-p trims the tail. Then Llama 3 draws one token and keeps going.",
      },
      {
        num: 1,
        tab: "KV cache",
        title: "Cache less with shared keys.",
        intro: "Generation caches each token's keys and values. GQA makes that cache four times smaller.",
      },
      {
        num: 2,
        tab: "8B dials",
        title: "Turn Tiny into Llama 3 8B.",
        intro: "Grow the layers, widen the model, add KV sharing, and the parameter count climbs to 8.03 billion.",
      },
      {
        num: 3,
        tab: "One page",
        title: "Llama 3, on one page.",
        intro: "Fold it out. Every piece of Tiny Llama and Llama 3 8B in one drawing.",
      },
    ],
  },
];

export function getLlama3Lesson(num: number): Llama3LessonMeta {
  return LLAMA3_LESSONS.find((lesson) => lesson.num === num) ?? LLAMA3_LESSONS[0];
}

export function getLlama3Chapter(lessonNum: number, chapterNum: number): Llama3ChapterMeta {
  const lesson = getLlama3Lesson(lessonNum);
  return lesson.chapters.find((chapter) => chapter.num === chapterNum) ?? lesson.chapters[0];
}
