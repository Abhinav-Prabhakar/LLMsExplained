// The Building LLM series — Course 06: Re-building Gemma 2.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface GemmaChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface GemmaLessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: GemmaChapterMeta[];
}

export const GEMMA_COURSE = {
  id: "gemma",
  series: "Building LLM",
  seriesNo: "06",
  title: "Re-building Gemma 2",
  shortTitle: "Gemma 2 from scratch",
  blurb: "Local windows, global glances and soft-capped logits — 2.6 billion parameters built one NumPy array at a time.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#gemma/1/0",
} as const;

export const GEMMA_LESSONS: GemmaLessonMeta[] = [
  {
    num: 1,
    tab: "First pane",
    title: "The glassworks guesser",
    promise: "Same next-token job, new glassworks: 256 raw byte ids, grouped attention, GeGLU, sandwich norms, softcaps and tied rows, all mapped onto a 139,840-parameter Tiny Gemma.",
    chapters: [
      {
        num: 0,
        tab: "One guess",
        title: "The next lens, one guess.",
        intro: "Gemma 2 still does one job: guess the next token. Meet the glassworks where every piece is built around that guess.",
      },
      {
        num: 1,
        tab: "Catalog",
        title: "256,000 lenses in the catalog.",
        intro: "Gemma 2's SentencePiece vocabulary holds 256,000 pieces; the Tiny lab reads raw bytes instead.",
      },
      {
        num: 2,
        tab: "Shapes",
        title: "Rows ride the bench in arrays.",
        intro: "A batch of token ids rides the Gemma pipeline; each stage stamps its shape on the glass.",
      },
      {
        num: 3,
        tab: "Parts list",
        title: "Tiny Gemma, 139,840 numbers.",
        intro: "Tiny Gemma on the pegboard: 139,840 numbers, two layers, and every Gemma 2 trick in miniature.",
      },
    ],
  },
  {
    num: 2,
    tab: "Ground glass",
    title: "Rows ground clean",
    promise: "Every token id pulls a row from the catalog, scaled by 8; unit-offset RMSNorm trims it, RoPE turns its pairs, and a sandwich of norms carries the glass forward.",
    chapters: [
      {
        num: 0,
        tab: "Embedding",
        title: "A catalog row, magnified ×8.",
        intro: "Each token id picks one row from the catalog, scaled by √64 = 8 on the way in.",
      },
      {
        num: 1,
        tab: "RMSNorm",
        title: "Zero means one.",
        intro: "RMSNorm divides a row by its root-mean-square, then applies (1 + w) — and w starts at zero.",
      },
      {
        num: 2,
        tab: "RoPE",
        title: "Seats turn the pair.",
        intro: "Gemma 2 rotates each query/key pair by an angle set by the token's seat, with θ = 10,000.",
      },
      {
        num: 3,
        tab: "Sandwich",
        title: "Clean on both sides.",
        intro: "Every Gemma 2 sublayer is wrapped in two RMSNorms: a pre-norm before it and a post-norm after it.",
      },
    ],
  },
  {
    num: 3,
    tab: "Through glass",
    title: "Attention through glass",
    promise: "Three unbiased projections, near and far attention windows, a 50·tanh score cap, and all of Gemma 2's attention written out in NumPy.",
    chapters: [
      {
        num: 0,
        tab: "Q · K · V",
        title: "Three projections, no biases.",
        intro: "One row meets four matrices: query, key, value and output. Gemma 2 adds no bias; 4 query heads share 2 KV heads.",
      },
      {
        num: 1,
        tab: "Windows",
        title: "Near layer, then far layer.",
        intro: "Layer 0 looks only 8 tokens back; layer 1 sees the whole prompt. The attention width differs from the row width.",
      },
      {
        num: 2,
        tab: "Softcap",
        title: "Squeeze the scores, not the odds.",
        intro: "Gemma 2 squashes every attention score with 50·tanh(x/50) before masking and softmax.",
      },
      {
        num: 3,
        tab: "In NumPy",
        title: "Attention, window by window.",
        intro: "All of Gemma 2's attention in one function: project, reshape, rotate, cap, mask, mix.",
      },
    ],
  },
  {
    num: 4,
    tab: "Furnace cell",
    title: "The furnace cell",
    promise: "A tanh-gated GeGLU feed-forward, four norms around two adds, a tied output head with its own 30·tanh cap, and a full dry run to the canonical six odds.",
    chapters: [
      {
        num: 0,
        tab: "GeGLU",
        title: "Two bellows, one gate.",
        intro: "Gemma 2's feed-forward block multiplies a tanh-GELU gate by an up path, then sends the result down.",
      },
      {
        num: 1,
        tab: "Block",
        title: "Four dials around two adds.",
        intro: "A Gemma 2 layer is attention and GeGLU, each wrapped in pre- and post-norms, added back to the stream.",
      },
      {
        num: 2,
        tab: "Tied head",
        title: "The catalog closes the loop.",
        intro: "Gemma 2 ties its output head to the embedding catalog, then caps the final logits with 30·tanh(x/30).",
      },
      {
        num: 3,
        tab: "Dry run",
        title: "The prompt reaches six odds.",
        intro: "Follow a 26-byte prompt all the way through Tiny Gemma and read its six next-token probabilities.",
      },
    ],
  },
  {
    num: 5,
    tab: "Firing run",
    title: "Firing the workshop",
    promise: "Measure surprise, send blame back through the softcaps and the tied catalog, follow the lab's own AdamW recipe, and press play on a real Tiny Gemma run.",
    chapters: [
      {
        num: 0,
        tab: "Loss",
        title: "What the right lens cost.",
        intro: "The right answer was ' lens'. Cross-entropy takes the probability Gemma 2 gave it and reads off the surprise.",
      },
      {
        num: 1,
        tab: "Backprop",
        title: "Blame runs back through glass.",
        intro: "Blame flows back through the softcaps, the tied catalog, every norm and every tanh, starting at softmax.",
      },
      {
        num: 2,
        tab: "AdamW",
        title: "Our recipe, two running ledgers.",
        intro: "The lab's own warmup-and-cosine schedule drives AdamW, while two running ledgers steer each weight.",
      },
      {
        num: 3,
        tab: "Train",
        title: "A real run, cooled to a sentence.",
        intro: "A real Tiny Gemma training run: loss falls, blank glass turns into a glassworks sentence.",
      },
    ],
  },
  {
    num: 6,
    tab: "Showroom",
    title: "Showroom at the dunes",
    promise: "Sample with temperature, top-k and top-p, size a two-sash KV cache, turn the dials to 2B, 9B and 27B, and fold the whole glassworks onto one field-guide page.",
    chapters: [
      {
        num: 0,
        tab: "Sampling",
        title: "Split the beam, pick one.",
        intro: "Temperature, top-k and top-p reshape the odds; then one seeded draw picks a token and keeps going.",
      },
      {
        num: 1,
        tab: "KV cache",
        title: "Two sashes, two sizes.",
        intro: "Generation caches keys and values. Gemma 2 alternates local and global attention, so the cache grows in two sizes.",
      },
      {
        num: 2,
        tab: "Scale",
        title: "Three finished lenses: 2B, 9B, 27B.",
        intro: "Grow the layers, widen the row, set the query scale, and the count climbs to 2B, 9B and 27B.",
      },
      {
        num: 3,
        tab: "One page",
        title: "The glassworks, on one page.",
        intro: "Fold it out. Every piece of Tiny Gemma and the three Gemma 2 sizes in one glassworks drawing.",
      },
    ],
  },
];

export function getGemmaLesson(num: number): GemmaLessonMeta {
  return GEMMA_LESSONS.find((lesson) => lesson.num === num) ?? GEMMA_LESSONS[0];
}

export function getGemmaChapter(lessonNum: number, chapterNum: number): GemmaChapterMeta {
  const lesson = getGemmaLesson(lessonNum);
  return lesson.chapters.find((chapter) => chapter.num === chapterNum) ?? lesson.chapters[0];
}
