// The Building LLM series — Course 04: Re-building Mixtral from scratch.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface MixtralChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface MixtralLessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: MixtralChapterMeta[];
}

export const MIXTRAL_COURSE = {
  id: "mixtral",
  series: "Building LLM",
  seriesNo: "04",
  title: "Re-building Mixtral from scratch",
  shortTitle: "Mixtral from scratch",
  blurb: "Eight experts, pick two — 46.7 billion parameters installed, 12.9 billion awake, built one NumPy array at a time.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#mixtral/1/0",
} as const;

export const MIXTRAL_LESSONS: MixtralLessonMeta[] = [
  {
    num: 1,
    tab: "Two experts",
    title: "Eight benches, two picked",
    promise: "A token picks 2 of 8 expert benches in every layer, while attention, norms, and embeddings stay shared.",
    chapters: [
      {
        num: 0,
        tab: "Switchboard",
        title: "One token, two experts.",
        intro: "Mixtral keeps the same next-token job but swaps each feed-forward block for eight experts and a tiny switchboard.",
      },
      {
        num: 1,
        tab: "Tokens",
        title: "32,000 pieces on a ticket roll.",
        intro: "Mixtral uses a 32,000-piece SentencePiece vocabulary, with <s> at the start and </s> at the end.",
      },
      {
        num: 2,
        tab: "Shapes",
        title: "One vector, fanned into two experts.",
        intro: "A token's row leaves the router as two branches of shape (T, 64) and rejoins as one.",
      },
      {
        num: 3,
        tab: "Blueprint",
        title: "Tiny Mixtral, 255,296 numbers.",
        intro: "Here is Tiny Mixtral on the bench: 255,296 numbers in all, but only 107,840 wake up for any one token.",
      },
    ],
  },
  {
    num: 2,
    tab: "Shared road",
    title: "One road, every token",
    promise: "Before any routing, every token boards the same road: embedding lookup, RMSNorm, RoPE, and grouped attention.",
    chapters: [
      {
        num: 0,
        tab: "Tickets",
        title: "Every token boards with a vector.",
        intro: "Before any routing, every token id pulls its row from the shared embedding table and joins the residual stream.",
      },
      {
        num: 1,
        tab: "RMSNorm",
        title: "Same clean ruler before each stop.",
        intro: "Every sublayer starts with RMSNorm: divide by the row's RMS, keep the direction, multiply by a learned gain.",
      },
      {
        num: 2,
        tab: "RoPE",
        title: "Rotate by seat number.",
        intro: "Position is not added here. Query and key rows are rotated by an angle proportional to the token's seat.",
      },
      {
        num: 3,
        tab: "GQA",
        title: "Eight key-value heads, thirty-two queries.",
        intro: "Mixtral shares each key/value head across four query heads, so the KV side of attention stays small.",
      },
    ],
  },
  {
    num: 3,
    tab: "The router",
    title: "Pick two, weigh them",
    promise: "Each expert is a SwiGLU block; a tiny router scores all 8, keeps the top 2, softmaxes them, and blends their edits.",
    chapters: [
      {
        num: 0,
        tab: "Expert",
        title: "One SwiGLU bench, eight copies.",
        intro: "Each expert is a full SwiGLU feed-forward block: gate, up, down. Mixtral builds eight separate ones in every layer.",
      },
      {
        num: 1,
        tab: "Router",
        title: "Eight scores, two winners.",
        intro: "A tiny learned matrix scores every expert for each token. Keep the top two scores, then softmax only those two.",
      },
      {
        num: 2,
        tab: "Blend",
        title: "Two answers, weighted and added.",
        intro: "Two weights set the mix. Each chosen expert returns a 64-number edit; blend both and add the result to the stream.",
      },
      {
        num: 3,
        tab: "In NumPy",
        title: "Top-2 routing, line by line.",
        intro: "A whole sparse layer in one short function: score, choose two, blend, and return both output and router logits.",
      },
    ],
  },
  {
    num: 4,
    tab: "Load & stack",
    title: "Dispatch, balance, stack",
    promise: "Batch tokens into expert queues, keep the load balanced, stack a full layer, and dry-run six tokens.",
    chapters: [
      {
        num: 0,
        tab: "Dispatch",
        title: "Many tokens, eight queues.",
        intro: "In a batch, tokens route on their own. Systems group them by expert, run one stack, then scatter results back.",
      },
      {
        num: 1,
        tab: "Balance",
        title: "Avoid the crowded bench.",
        intro: "If tokens crowd one expert, other benches starve. A balancing loss helps; the paper doesn't say Mixtral used one.",
      },
      {
        num: 2,
        tab: "Stack",
        title: "Attention, then the switchboard — twice.",
        intro: "A layer is shared GQA attention, then a routed expert block, each with RMSNorm and a residual add. Stack 2 or 32.",
      },
      {
        num: 3,
        tab: "Dry Run",
        title: "A prompt takes the back stairs.",
        intro: "Follow six tokens through Tiny Mixtral: two experts per token per layer, ending in the canonical next-token odds.",
      },
    ],
  },
  {
    num: 5,
    tab: "Training mix",
    title: "Training the mixture",
    promise: "Cross-entropy blame reaches only the chosen experts and their gates; AdamW steps every weight while load is watched.",
    chapters: [
      {
        num: 0,
        tab: "Credit",
        title: "Blame only visits the chosen.",
        intro: "Cross-entropy still measures surprise, but blame is selective: only the two chosen experts and their gates get it.",
      },
      {
        num: 1,
        tab: "Gate grad",
        title: "Nudge the router's taste.",
        intro: "Gates are softmax over the top two logits. Blame nudges a gate down; unchosen logits get zero gradient.",
      },
      {
        num: 2,
        tab: "Training",
        title: "Optimizer plus a load gauge.",
        intro: "AdamW updates every weight — experts, router, shared layers — while a load histogram catches a starved bench.",
      },
      {
        num: 3,
        tab: "Train",
        title: "Press play on Tiny Mixtral.",
        intro: "A real Tiny Mixtral run: loss drops, samples become a station sentence, and every expert keeps getting work.",
      },
    ],
  },
  {
    num: 6,
    tab: "Serve the mix",
    title: "Serve the mixture",
    promise: "Cache only shared attention, batch to fill expert stacks, scale up to real 8x7B numbers, and fold it all onto one page.",
    chapters: [
      {
        num: 0,
        tab: "KV cache",
        title: "Only the shared part gets cached.",
        intro: "Experts never get their own KV cache. Shared attention costs 128 KiB per token across all 32 layers.",
      },
      {
        num: 1,
        tab: "Batching",
        title: "Why a crowd makes sparse cheaper.",
        intro: "One token wakes 2 experts per layer, but a GPU hates tiny chores. In a batch, the busiest queue sets the pace.",
      },
      {
        num: 2,
        tab: "Scale",
        title: "Dial up the real Mixtral.",
        intro: "Eight experts, pick two, 32 layers, 4096 wide, 32,000 pieces. Total climbs to 46.7B while active stays at 12.9B.",
      },
      {
        num: 3,
        tab: "One page",
        title: "Mixtral, on one page.",
        intro: "Fold it out. The whole switchboard, from token ticket to next-station odds, with real 8x7B numbers in the margin.",
      },
    ],
  },
];

export function getMixtralLesson(num: number): MixtralLessonMeta {
  return MIXTRAL_LESSONS.find((lesson) => lesson.num === num) ?? MIXTRAL_LESSONS[0];
}

export function getMixtralChapter(lessonNum: number, chapterNum: number): MixtralChapterMeta {
  const lesson = getMixtralLesson(lessonNum);
  return lesson.chapters.find((chapter) => chapter.num === chapterNum) ?? lesson.chapters[0];
}
