// Lesson-1 bridge notes for every Building LLM course.
//
// Each course's first chapter opens with one "what changed since the previous
// course" slip: what the new model keeps, what it swaps, and the concrete
// dials that moved. Numbers are the verified canon used by the course data
// modules and design briefs.

export type SeriesCourseId = "gpt2" | "llama3" | "bert" | "mixtral" | "qwen" | "gemma";

export interface SeriesChangeFact {
  label: string;
  value: string;
}

export interface SeriesChange {
  /** Course this bridge sits in front of (lesson 1, chapter 0). */
  course: SeriesCourseId;
  /** Previous course in the series, or null for the first build. */
  from: SeriesCourseId | null;
  /** Display names for the route chip, in order. */
  route: [string] | [string, string];
  /** Heading. For courses 02–06 this always starts "What changed since …". */
  title: string;
  lead: string;
  facts: SeriesChangeFact[];
  /** Label + sentence for the thread that stays constant. */
  carryLabel: string;
  carry: string;
}

export const SERIES_CHANGES: SeriesChange[] = [
  {
    course: "gpt2",
    from: null,
    route: ["GPT-2"],
    title: "Start here: the bench for every build",
    lead: "Every course in this series rebuilds one next-token machine from scratch. Course 01 sets the bench with GPT-2 Small and its 120,576-parameter Tiny twin.",
    facts: [
      { label: "Reference", value: "124,439,808 params · 12 layers · 768 wide · 12 heads" },
      { label: "Attention", value: "Causal multi-head attention, learned positions, 1,024-token context" },
      { label: "Block", value: "LayerNorm → attention → GELU MLP (4× wide) with residual adds" },
      { label: "Head", value: "Tied: embedding and lm_head share one 50,257 × 768 matrix" },
    ],
    carryLabel: "Brought forward",
    carry: "The Tiny bench, manual gradients, cross-entropy surprise, and AdamW — repeated in every course that follows.",
  },
  {
    course: "llama3",
    from: "gpt2",
    route: ["GPT-2", "Llama 3"],
    title: "What changed since GPT-2",
    lead: "Llama 3 keeps GPT-2's decoder-only stack and next-token job, then swaps almost every part inside the block. The 8B reference model is 8,030,261,248 parameters; Tiny Llama puts every new trick on one desk at 125,248.",
    facts: [
      { label: "Size & tokens", value: "8,030,261,248 params · 32 layers · 4,096 wide · 128,256 tokens" },
      { label: "Attention", value: "GQA: 32 query heads share 8 KV heads; RoPE θ 500,000 replaces learned positions" },
      { label: "Block", value: "RMSNorm (no bias, eps 1e-5) + SwiGLU, hidden 14,336" },
      { label: "Head", value: "Untied lm_head adds 525,336,576 params on top of the embedding table" },
    ],
    carryLabel: "Kept from GPT-2",
    carry: "Decoder-only layers, residual stream, causal masking, a tiny lab model trained end to end.",
  },
  {
    course: "bert",
    from: "llama3",
    route: ["Llama 3", "BERT"],
    title: "What changed since Llama 3",
    lead: "BERT flips the job. There is no next-token guess and no causal mask: every token reads both sides and the model learns to fill blanks. BERT-base is 110,106,428 parameters; Tiny BERT is 129,798.",
    facts: [
      { label: "Direction", value: "Bidirectional encoder · 12 layers · 768 wide · 12 heads" },
      { label: "Tokens", value: "30,522 WordPiece pieces plus [CLS], [SEP], [MASK]; 512 learned positions" },
      { label: "Objective", value: "Masked language modeling on 15% of slots + next-sentence prediction" },
      { label: "Block", value: "LayerNorm before attention and GELU MLP (3,072 hidden); no RoPE, no GQA" },
      { label: "Heads", value: "Pooled [CLS] classification head + an MLM head tied to the embedding table" },
    ],
    carryLabel: "Kept from Llama 3",
    carry: "The embedding lookup, residual stream, multi-head attention arithmetic, and gradients by hand.",
  },
  {
    course: "mixtral",
    from: "bert",
    route: ["BERT", "Mixtral"],
    title: "What changed since BERT",
    lead: "Mixtral returns to causal next-token prediction and keeps the Llama 3 block — RoPE, GQA, RMSNorm, SwiGLU — then swaps each dense feed-forward block for eight experts and a router that picks two.",
    facts: [
      { label: "Reference", value: "Mixtral 8x7B: 46,702,792,704 params, only 12,879,925,248 active per token" },
      { label: "Routing", value: "8 SwiGLU experts per layer + a router; top-2 gating blends only 2 edits" },
      { label: "Shared parts", value: "Causal GQA (32 Q / 8 KV, head_dim 128), RoPE θ 1,000,000, RMSNorm" },
      { label: "Cache", value: "KV stays dense: 128 KiB/token bf16, 4 GiB at 32,768 tokens" },
      { label: "Tiny", value: "255,296 total params · 107,840 active (42.2%, 2.37×)" },
    ],
    carryLabel: "Kept from BERT",
    carry: "Token embeddings, multi-head attention, residual adds, and the same careful backward pass — now with sparse credit assignment.",
  },
  {
    course: "qwen",
    from: "mixtral",
    route: ["Mixtral", "Qwen 2.5"],
    title: "What changed since Mixtral",
    lead: "Qwen 2.5 puts the switchboard away: one dense decoder block, shaped like Llama 3, plus something Llama left out — learned biases on the Q, K and V projections.",
    facts: [
      { label: "Reference", value: "Qwen2.5-7B: 7,615,616,512 params · 28 layers · 3,584 wide · 152,064 tokens" },
      { label: "Attention", value: "GQA 28 Q / 4 KV (group 7), head_dim 128, RoPE θ 1,000,000" },
      { label: "Biases", value: "Q, K, V only: 4,608 bias numbers per layer on 7B; none in output or SwiGLU" },
      { label: "Block & head", value: "SwiGLU hidden 18,944 · RMSNorm eps 1e-6 · untied lm_head" },
      { label: "Cache", value: "bf16 KV 56 KiB/token → 448 MiB at 8,192, 7 GiB at 131,072 tokens" },
      { label: "Tiny", value: "125,504 params — exactly 256 more than Tiny Llama, all Q/K/V biases" },
    ],
    carryLabel: "Kept from Mixtral",
    carry: "The causal decoder job, GQA, SwiGLU, RoPE and RMSNorm; the router and expert benches are gone.",
  },
  {
    course: "gemma",
    from: "qwen",
    route: ["Qwen 2.5", "Gemma 2"],
    title: "What changed since Qwen 2.5",
    lead: "Gemma 2 stays dense and causal, then changes the lens: local sliding-window attention alternates with global attention, logits pass through softcaps, and every block gets four RMSNorms.",
    facts: [
      { label: "Reference", value: "Gemma 2 2B: 2,614,341,888 params · 26 layers · 2,304 wide · 256,000 tokens" },
      { label: "Lenses", value: "Layer 0 local sliding window 4,096, layer 1 global causal; alternates, 8,192 context" },
      { label: "Softcaps", value: "Attention logits 50·tanh(s/50), final logits 30·tanh(z/30)" },
      { label: "Block", value: "GeGLU (tanh GELU) · RMSNorm weights 1+w · 4 norms per layer · no biases" },
      { label: "Tie & scale", value: "Tiny 139,840 params; embeddings ×√d_model tied to lm_head; attention width 8×256 = 2,048 ≠ hidden 2,304" },
      { label: "KV cache", value: "104 KiB/token bf16 → 832 MiB at 8,192; 624 MiB if local layers keep only 4,096" },
    ],
    carryLabel: "Kept from Qwen 2.5",
    carry: "Dense causal decoder blocks, GQA, RoPE, SwiGLU-style gated MLP, and the next-token cross-entropy objective.",
  },
];

const BY_COURSE = new Map(SERIES_CHANGES.map((entry) => [entry.course, entry]));

export function seriesChangeFor(course: string): SeriesChange | undefined {
  return BY_COURSE.get(course as SeriesCourseId);
}
