// The Building LLM series — Course 03: Re-building BERT.
// Metadata only; each chapter's copy lives with its component or in its blueprint.

export interface BertChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface BertLessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: BertChapterMeta[];
}

export const BERT_COURSE = {
  id: "bert",
  series: "Building LLM",
  seriesNo: "03",
  title: "Re-building BERT",
  shortTitle: "BERT from scratch",
  blurb: "A two-way encoder that reads both sides of a blank and fills it in.",
  lessons: 6,
  chaptersPerLesson: 4,
  chapters: 24,
  href: "#bert/1/0",
} as const;

export const BERT_LESSONS: BertLessonMeta[] = [
  {
    num: 1,
    tab: "Blank filler",
    title: "The two-way reader",
    promise: "BERT reads both sides of a blank: WordPiece pieces, one packed sequence, and the Tiny BERT blueprint.",
    chapters: [
      {
        num: 0,
        tab: "Fill blank",
        title: "It reads the whole sentence at once.",
        intro: "BERT doesn't continue text. It reads both sides of a blank and guesses what belongs there.",
      },
      {
        num: 1,
        tab: "WordPiece",
        title: "Words break into pieces.",
        intro: "WordPiece keeps common words whole and splits rare ones into ## pieces — a spelling in a 30,522-piece vocabulary.",
      },
      {
        num: 2,
        tab: "One row",
        title: "Two sentences, one row of slots.",
        intro: "BERT reads a sentence pair as one sequence: [CLS] A [SEP] B [SEP], with each slot stamped A or B.",
      },
      {
        num: 3,
        tab: "Blueprint",
        title: "Tiny BERT, 129,798 numbers.",
        intro: "Here is Tiny BERT on the bench: 129,798 numbers with two heads on top — one for blanks, one for next-sentence.",
      },
    ],
  },
  {
    num: 2,
    tab: "Three stamps",
    title: "One row, three stamps",
    promise: "Token + segment + position sums, post-LayerNorm, the 80/10/10 masking rule, and padding masks.",
    chapters: [
      {
        num: 0,
        tab: "Sum",
        title: "Three lookup tables, added.",
        intro: "Every slot looks up a word row, a position row, and a segment row — then adds the three vectors.",
      },
      {
        num: 1,
        tab: "LayerNorm",
        title: "Post-norm first, then out.",
        intro: "BERT normalises the sum before layer 1, and again after every sublayer is added back. That is post-LN.",
      },
      {
        num: 2,
        tab: "80/10/10",
        title: "Hide, swap, or leave alone.",
        intro: "BERT picks 15% of tokens as targets: 80% become [MASK], 10% a random token, 10% stay unchanged.",
      },
      {
        num: 3,
        tab: "Padding",
        title: "Ignore the padding.",
        intro: "Padding keeps batches rectangular, but pad slots aren't words. An attention mask stops real tokens looking at them.",
      },
    ],
  },
  {
    num: 3,
    tab: "Both ways",
    title: "Attention with no curtain",
    promise: "QKV with full visibility, the full score grid, 12 heads, and bidirectional attention in NumPy.",
    chapters: [
      {
        num: 0,
        tab: "Q · K · V",
        title: "Questions, keys, values — no curtain.",
        intro: "Each token projects a query, key, and value. Since BERT reads both ways, every token may question every other.",
      },
      {
        num: 1,
        tab: "Scores",
        title: "A full grid of looks.",
        intro: "With no future to hide, the score matrix is a full square: every row spreads its attention over every token.",
      },
      {
        num: 2,
        tab: "12 heads",
        title: "Twelve readers, one table.",
        intro: "BERT-base splits 768 numbers into 12 heads of 64. Each head reads the whole sentence with its own questions.",
      },
      {
        num: 3,
        tab: "In NumPy",
        title: "Bidirectional attention, line by line.",
        intro: "One function: project, split into heads, score every pair, mask the padding, and merge.",
      },
    ],
  },
  {
    num: 4,
    tab: "Encoder",
    title: "The encoder stack",
    promise: "GELU feed-forward, post-LN encoder blocks, pooler + tied MLM decoder, and a full dry run to the canonical fill-in.",
    chapters: [
      {
        num: 0,
        tab: "GELU",
        title: "A smoother switch.",
        intro: "The feed-forward block widens each token 768 → 3,072, bends it through GELU, and narrows back to 768.",
      },
      {
        num: 1,
        tab: "Block",
        title: "Look, add, clamp — twice.",
        intro: "Each BERT layer runs attention, adds it back, applies LayerNorm, then does the same with the feed-forward block.",
      },
      {
        num: 2,
        tab: "Output",
        title: "Pool the [CLS], then share the dictionary.",
        intro: "Pool [CLS] for sentences. For masked words: dense + GELU + LayerNorm, then dot with the shared embedding matrix.",
      },
      {
        num: 3,
        tab: "Dry run",
        title: "Fill the blank, end to end.",
        intro: "One [CLS] the cat sat on the [MASK] [SEP] goes through Tiny BERT and comes out as six candidate probabilities.",
      },
    ],
  },
  {
    num: 5,
    tab: "Pretraining",
    title: "Learning to fill blanks",
    promise: "Loss only at masked slots, gradients into the tied dictionary, AdamW/warmup/linear decay, and the real Tiny BERT run.",
    chapters: [
      {
        num: 0,
        tab: "MLM loss",
        title: "Pay only at the blanks.",
        intro: "BERT computes a probability for every token, but the loss only counts the positions it chose to hide.",
      },
      {
        num: 1,
        tab: "Tie back",
        title: "Blame returns to the shared dictionary.",
        intro: "The same embedding matrix is used at the front and the back. Backprop adds the blame from both doors.",
      },
      {
        num: 2,
        tab: "Optimizer",
        title: "Warm up, then wind down.",
        intro: "BERT trained with Adam at lr 1e-4: a 10,000-step linear warmup, then linear decay, plus weight decay 0.01.",
      },
      {
        num: 3,
        tab: "Train",
        title: "Press play on Tiny BERT.",
        intro: "A real Tiny BERT training run: the loss falls and the blanks start getting filled correctly.",
      },
    ],
  },
  {
    num: 6,
    tab: "Use the reader",
    title: "Fine-tune, then scale",
    promise: "A classification head on [CLS], sentence-pair tasks, scaling to BERT-base 110M, and a one-page two-way manual.",
    chapters: [
      {
        num: 0,
        tab: "Classify",
        title: "One small head on top.",
        intro: "For sentiment or topic, BERT adds a tiny classification head to the pooled [CLS] row and fine-tunes every weight.",
      },
      {
        num: 1,
        tab: "Pairs",
        title: "Two sentences, one verdict.",
        intro: "Put sentence B after [SEP] with segment 1. [CLS] reads both together — enough for next-sentence or entailment.",
      },
      {
        num: 2,
        tab: "Scale",
        title: "Turn the knobs up to BERT-base.",
        intro: "Twelve layers, 768 wide, 12 heads, 30,522 pieces. Watch 110M numbers appear as you turn each dial.",
      },
      {
        num: 3,
        tab: "One page",
        title: "BERT, on one page.",
        intro: "Fold it out. The whole two-way reader, from WordPiece to a filled blank, on one sheet.",
      },
    ],
  },
];

export function getBertLesson(num: number): BertLessonMeta {
  return BERT_LESSONS.find((lesson) => lesson.num === num) ?? BERT_LESSONS[0];
}

export function getBertChapter(lessonNum: number, chapterNum: number): BertChapterMeta {
  const lesson = getBertLesson(lessonNum);
  return lesson.chapters.find((chapter) => chapter.num === chapterNum) ?? lesson.chapters[0];
}
