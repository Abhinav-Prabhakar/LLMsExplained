// All copy, questions, answers, and nudges live here. Components stay copy-free.

import type { HeadId } from "../lib/model";

export const SENTENCE = "The cat sat on the mat because it was tired.";

export interface Chapter {
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export const CHAPTERS: Chapter[] = [
  {
    num: 0,
    tab: "Hook",
    title: "You already do this.",
    intro: "Read the sentence once. Then guess before you look.",
  },
  {
    num: 1,
    tab: "Tokens",
    title: "What does the model actually see?",
    intro: "The model never reads a sentence the way you do. It reads pieces.",
  },
  {
    num: 2,
    tab: "Meaning",
    title: "How does a word hold meaning?",
    intro: "Each word becomes a point. Words used in similar ways land near each other.",
  },
  {
    num: 3,
    tab: "Query & key",
    title: "Who's asking? Who's answering?",
    intro: "Every word asks a question and wears a name tag. A score compares the two.",
  },
  {
    num: 4,
    tab: "Spotlight",
    title: "How much should I look?",
    intro: "Pick a word. Its spotlight shows how much it looks at every other word.",
  },
  {
    num: 5,
    tab: "Mixing",
    title: "What comes out the other end?",
    intro: "Every word carries a color of meaning. Attention decides how much of each one gets mixed in.",
  },
  {
    num: 6,
    tab: "Many heads",
    title: "One isn't enough.",
    intro: "Attention runs several times at once. Each run looks for a different pattern.",
  },
  {
    num: 7,
    tab: "Build it",
    title: "Now you build it.",
    intro: "Put the pipeline in order, check yourself, then keep the cheat sheet.",
  },
];

export const HOOK = {
  sentence: "The trophy didn't fit in the suitcase because it was too big.",
  prompt: "Your guess: what does “it” point to?",
  choices: ["trophy", "suitcase", "can't tell"],
  reveal:
    "Whatever you picked, you just weighed which words mattered. Nobody checked a grammar rule. “Too big” and “didn't fit” pulled your attention toward one noun.",
  arrow: "this whole site is just that, but with numbers.",
  whatItDoes: "What the model does:",
};

export interface QuizOption {
  label: string;
  correct?: boolean;
  nudge?: string;
}

export interface QuizSpec {
  id: string;
  question: string;
  options: QuizOption[];
  reveal: string;
}

export const QUIZ_TOKENS: QuizSpec = {
  id: "tokens",
  question: "How many pieces does the model see in this sentence?",
  options: [
    { label: "About 10: one per word", correct: true },
    {
      label: "One per letter",
      nudge: "Letters are too small to start from. Cut the strip at the word gaps and count again.",
    },
    {
      label: "Just 1: it's one sentence",
      nudge: "Try cutting the strip through every gap, then count the pieces again.",
    },
  ],
  reveal:
    "Here each word is one piece, and “tired.” keeps its full stop. Real tokenizers sometimes split rare words into smaller pieces, so counts vary. The model never reads letters; it works with the piece IDs.",
};

export const QUIZ_MEANING: QuizSpec = {
  id: "meaning",
  question: "On the starting map, which word is closest to “kitten”?",
  options: [
    { label: "cat", correct: true },
    {
      label: "dog",
      nudge: "Dogs and kittens are both pets, so you'd guess dog. The map follows how words are used, and here kitten sits right beside cat.",
    },
    {
      label: "mat",
      nudge: "Mat is far down the map from kitten. Drag the dots and watch which neighbor stays closest.",
    },
  ],
  reveal:
    "Words used in similar ways end up near each other. That's the whole trick of a meaning map, and the arrow from the origin is the word written as numbers.",
};

export const QK: Record<string, { q: string; k: string }> = {
  The: { q: "Which noun is coming?", k: "I'm a helper word." },
  cat: { q: "What did I do?", k: "I'm a doer: a cat." },
  sat: { q: "Who did the sitting?", k: "I'm an action." },
  on: { q: "Where, relative to what?", k: "I'm a place word." },
  the: { q: "Which thing is next?", k: "I introduce a thing." },
  mat: { q: "What is this on?", k: "I'm a thing you can sit on." },
  because: { q: "Why did this happen?", k: "I link to a reason." },
  it: { q: "Which noun am I?", k: "I'm a pronoun, a stand-in." },
  was: { q: "Who is in this state?", k: "I describe a state." },
  "tired.": { q: "Who is tired?", k: "I describe a feeling." },
};

export const QUIZ_QK: QuizSpec = {
  id: "qk",
  question: "Which token is “it” most likely asking about?",
  options: [
    { label: "The", nudge: "“The” is a helper word. “It” needs a thing to point at." },
    { label: "cat", correct: true },
    {
      label: "mat",
      nudge: "The mat is close by, but the one that was tired is the animal, not the mat.",
    },
    {
      label: "tired.",
      nudge: "“Tired” describes the thing. “It” is looking for who is tired.",
    },
  ],
  reveal:
    "“It” asks “which noun am I?” and the cat's name tag answers best. Next chapter, those scores turn into weights.",
};

export const QUIZ_SPOTLIGHT: QuizSpec = {
  id: "spotlight",
  question: "For “it”, which word gets the biggest highlight?",
  options: [
    { label: "cat", correct: true },
    {
      label: "tired.",
      nudge: "“Tired” is the clue, but the thing “it” points back to is the cat.",
    },
    {
      label: "The",
      nudge: "“The” is common and says little about what “it” means.",
    },
  ],
  reveal:
    "“It” refers back to the cat, so the spotlight lands there. “Tired.” still gets a fair share, because the sentence tells you why.",
};

export const QUIZ_MIXING: QuizSpec = {
  id: "mixing",
  question: "What happens to the output if every weight is equal?",
  options: [
    { label: "Every word gets the same muddy average", correct: true },
    {
      label: "Each word keeps its own color",
      nudge: "That would need each word to pick only itself. Equal weights blend everything.",
    },
    {
      label: "The sentence gets shorter",
      nudge: "Nothing is removed. Equal weights change the blend, not the number of words.",
    },
  ],
  reveal:
    "Equal weights average everything, so every word gets the same blend. “It” loses the cat, and the color goes muddy.",
};

export const MIX_TEXT = {
  uniform: "Every paint went in equally. The result is a muddy, grey-brown average.",
  pointed: "Most of the paint is cat's blue. The result is a clear, blue-slate color.",
};

export const PIPELINE = [
  { id: "tokens", label: "Tokens", note: "Split the text into pieces" },
  { id: "vectors", label: "Vectors", note: "Each piece becomes a list of numbers" },
  { id: "qkv", label: "Q / K / V", note: "Three views of each vector: ask, tag, content" },
  { id: "scores", label: "Scores", note: "Q · K: how well two arrows line up" },
  { id: "softmax", label: "Softmax", note: "Scores become weights that add to 1" },
  { id: "weighted", label: "Weighted sum", note: "Blend the values by their weights" },
  { id: "output", label: "Output", note: "A new vector that knows its context" },
];

/** Starting order for the drag exercise (indexes into PIPELINE). */
export const SCRAMBLE = [3, 0, 5, 6, 1, 4, 2];

export const PIPELINE_NUDGE =
  "Look at what each step needs. You can't score anything until queries and keys exist, and those come from vectors.";
export const PIPELINE_YES = "Yes. Tokens come first, the output comes last, and the middle is the attention machinery.";

export const HEAD_NAMES: Record<HeadId, string> = {
  A: "who did what",
  B: "what “it” refers to",
  C: "nearby words",
  D: "linking words",
};

export const PATTERN_OPTIONS: string[] = [
  "nearby words",
  "linking words",
  "who did what",
  "what “it” refers to",
];

export const HEAD_NUDGE: Record<HeadId, string> = {
  A: "Pick “sat” and watch which noun lights up. Actions reach for their doers.",
  B: "Pick “it”. Look for the head that lights up the cat.",
  C: "This head mostly looks just left and right of its word.",
  D: "Pick “because”. Which word does this head pull toward?",
};

export const HEAD_NOTES = {
  many: "In a real model there are dozens of heads, and they run at once.",
  causal: "Optional: when a model writes text, future words are hidden. Each word can only look left.",
};

export const RECAP: QuizSpec[] = [
  {
    id: "recap-query",
    question: "What does a query represent?",
    options: [
      { label: "What this token is looking for", correct: true },
      {
        label: "How the word is spelled",
        nudge: "Spelling is not in the picture. A query is a question the word asks.",
      },
      {
        label: "The final score",
        nudge: "A score is what you get by comparing a query with a key. The query is the question itself.",
      },
    ],
    reveal: "That's the idea. The query asks, the key answers, and the score is how well they match.",
  },
  {
    id: "recap-softmax",
    question: "Why does softmax matter?",
    options: [
      { label: "It turns scores into positive weights that add up to 1", correct: true },
      {
        label: "It makes the sentence longer",
        nudge: "Softmax changes numbers, not words. Think about what the bars on the spotlight page added up to.",
      },
      {
        label: "It deletes weak matches",
        nudge: "Weak matches get small weights, but they are not deleted. Every token still contributes a little.",
      },
    ],
    reveal: "Softmax makes the scores into a fair split: every word gets a share, and the shares add to 1.",
  },
  {
    id: "recap-head",
    question: "What is a head?",
    options: [
      { label: "One attention pattern; many run side by side", correct: true },
      {
        label: "A separate model",
        nudge: "A head is one way of looking at the same sentence, not a whole model.",
      },
      {
        label: "A word in the sentence",
        nudge: "A head is a way of looking, not a word. Each head makes its own weights for the same sentence.",
      },
    ],
    reveal: "Each head finds a different pattern. Together they give the model several views at once.",
  },
];

export const CHEAT_SENTENCES = [
  "Each word becomes a list of numbers: a vector.",
  "The query asks what a word needs; the key says what it offers.",
  "A score is how much two arrows point the same way.",
  "Softmax turns scores into weights that are positive and add to 1.",
  "The output blends the values by weight, so “it” can carry “cat”.",
];
