// The Building LLM series — Course 05: Re-building Qwen 2.5.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface QwenChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface QwenLessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: QwenChapterMeta[];
}

export const QWEN_COURSE = {
  id: "qwen",
  series: "Building LLM",
  seriesNo: "05",
  title: "Re-building Qwen 2.5",
  shortTitle: "Qwen 2.5 from scratch",
  blurb: "Grouped attention, SwiGLU, a million-base RoPE and trained Q/K/V biases — 125,504 numbers at Tiny scale, 72B at the top.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#qwen/1/0",
} as const;

export const QWEN_LESSONS: QwenLessonMeta[] = [
  {
    num: 1,
    tab: "First stall",
    title: "The lantern merchant's guesser",
    promise: "Same next-token job, new market: 256 raw byte ids, grouped attention, SwiGLU, RoPE at a million, and biases on Q, K and V — all mapped onto a 125,504-parameter Tiny Qwen.",
    chapters: [
      {
        num: 0,
        tab: "First bid",
        title: "The next token, one bid.",
        intro: "Qwen 2.5 still does one job: guess the next token. Meet the night market where every stall serves that guess.",
      },
      {
        num: 1,
        tab: "Tokens",
        title: "152,064 pieces on the stall.",
        intro: "Qwen 2.5's vocabulary holds 152,064 token pieces; the Tiny lab reads 256 raw bytes instead.",
      },
      {
        num: 2,
        tab: "Shapes",
        title: "Rows ride the cart in arrays.",
        intro: "A batch of token ids rides the Qwen pipeline; every stall stamps its shape onto the cart.",
      },
      {
        num: 3,
        tab: "Inventory",
        title: "Tiny Qwen, 125,504 numbers.",
        intro: "Tiny Qwen on the stall rail: 125,504 numbers, two layers, and every Qwen 2.5 trick in miniature.",
      },
    ],
  },
  {
    num: 2,
    tab: "Lantern row",
    title: "Rows lit along the lane",
    promise: "Every token id pulls a row from the stall's tables, RMSNorm keeps its direction, RoPE turns pairs at θ = 1,000,000, and four query heads share two KV heads.",
    chapters: [
      {
        num: 0,
        tab: "Lanterns",
        title: "One id lights one lantern.",
        intro: "Each token id lights its own lantern from the stall's table and carries that row into the residual stream.",
      },
      {
        num: 1,
        tab: "RMSNorm",
        title: "The flame keeps its shape.",
        intro: "RMSNorm divides each row by its root-mean-square, then scales by a learned gain — eps 1e-6 in Qwen 2.5.",
      },
      {
        num: 2,
        tab: "RoPE",
        title: "Seats turn the swivel hook.",
        intro: "Qwen 2.5 rotates each query/key pair by an angle set by the token's seat, with θ = 1,000,000.",
      },
      {
        num: 3,
        tab: "Groups",
        title: "Seven queries, one wick.",
        intro: "Qwen2.5-7B shares each KV head across seven query heads; Tiny Qwen pairs four query heads with two KV heads.",
      },
    ],
  },
  {
    num: 3,
    tab: "Wick & mirror",
    title: "Light through biased glass",
    promise: "Three projections carry their own learned biases, grouped attention shares two KV heads, and a scale of 1/4 writes Tiny Qwen's attention out in NumPy.",
    chapters: [
      {
        num: 0,
        tab: "SwiGLU",
        title: "A gate that multiplies.",
        intro: "Qwen 2.5's feed-forward block gates an up path with a SiLU gate, then projects down — hidden width 18,944 on 7B.",
      },
      {
        num: 1,
        tab: "Biases",
        title: "A brass weight on Q, K, V.",
        intro: "Qwen 2.5 adds one learned bias vector to each query, key and value projection — and nowhere else in the block.",
      },
      {
        num: 2,
        tab: "Tallies",
        title: "4,608 weights per layer.",
        intro: "Count every bias number in one 7B layer — 3,584 on Q, 512 on K, 512 on V — then across all 28 layers.",
      },
      {
        num: 3,
        tab: "Block",
        title: "One stall, through and through.",
        intro: "All of one Tiny Qwen block in a single function: RMSNorm, biased Q/K/V, grouped attention, SwiGLU, two adds.",
      },
    ],
  },
  {
    num: 4,
    tab: "Stall frame",
    title: "The stall's working frame",
    promise: "Two residual adds wrap attention and a SwiGLU through two RMSNorms; 28 blocks stack on one stream, then an untied head reads out six odds.",
    chapters: [
      {
        num: 0,
        tab: "Stack",
        title: "Two stalls, one stream.",
        intro: "A token's row rides the residual stream through two Tiny Qwen blocks; each stall adds its edit and passes it on.",
      },
      {
        num: 1,
        tab: "Positions",
        title: "131,072 seats, one pole.",
        intro: "Qwen2.5-7B reads 131,072 tokens; RoPE with θ = 1,000,000 keeps every seat's angles finite and smooth.",
      },
      {
        num: 2,
        tab: "Head",
        title: "The untied exit sign.",
        intro: "Qwen2.5-7B unties its output head from the embedding table, adding a second 152,064 × 3,584 matrix at the exit.",
      },
      {
        num: 3,
        tab: "Dry run",
        title: "The prompt reaches six odds.",
        intro: "Follow a 31-byte prompt through Tiny Qwen and read its six next-token probabilities at the stall counter.",
      },
    ],
  },
  {
    num: 5,
    tab: "Paying up",
    title: "Taking the loss, paying it back",
    promise: "Measure surprise, send blame back through softmax and into the Q, K and V biases, follow the lab's AdamW recipe, and press play on a real Tiny Qwen run.",
    chapters: [
      {
        num: 0,
        tab: "Loss",
        title: "What the right bid cost.",
        intro: "The right answer was ' stall'. Cross-entropy takes the probability Qwen gave it and reads off the surprise.",
      },
      {
        num: 1,
        tab: "Backprop",
        title: "Blame rides the bias home.",
        intro: "Blame flows back from softmax through the output head and into each Q, K and V bias, summed over every token.",
      },
      {
        num: 2,
        tab: "AdamW",
        title: "Two ledgers, one recipe.",
        intro: "The lab's warmup-and-cosine schedule drives AdamW while two running ledgers steer each weight, over 700 steps.",
      },
      {
        num: 3,
        tab: "Playback",
        title: "A real run, haggled down.",
        intro: "A real Tiny Qwen training run: loss falls, blank slips turn into a night-market sentence.",
      },
    ],
  },
  {
    num: 6,
    tab: "Closing time",
    title: "Closing time at the market",
    promise: "Sample with temperature, top-k and top-p, size the KV cache, turn the dials to 7B, 72B and the 0.5B–72B family, and fold the whole market onto one page.",
    chapters: [
      {
        num: 0,
        tab: "Sampling",
        title: "Pick a lantern, not the brightest.",
        intro: "Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps the stall talking.",
      },
      {
        num: 1,
        tab: "KV cache",
        title: "Two handcarts of memory.",
        intro: "Generation caches keys and values. Qwen 2.5's grouped attention stores 4 KV heads per layer — 56 KiB per token.",
      },
      {
        num: 2,
        tab: "Scale",
        title: "From Tiny to 72B in nine dials.",
        intro: "Turn layers, width, heads, KV heads, head_dim, hidden and vocab; Tiny 125,504, 7B 7.6 billion, 72B 72.7 billion.",
      },
      {
        num: 3,
        tab: "One page",
        title: "The market, on one page.",
        intro: "Fold it out. Every piece of Tiny Qwen and the Qwen2.5 family in one night-market field guide.",
      },
    ],
  },
];

export function getQwenLesson(num: number): QwenLessonMeta {
  return QWEN_LESSONS.find((lesson) => lesson.num === num) ?? QWEN_LESSONS[0];
}

export function getQwenChapter(lessonNum: number, chapterNum: number): QwenChapterMeta {
  const lesson = getQwenLesson(lessonNum);
  return lesson.chapters.find((chapter) => chapter.num === chapterNum) ?? lesson.chapters[0];
}
