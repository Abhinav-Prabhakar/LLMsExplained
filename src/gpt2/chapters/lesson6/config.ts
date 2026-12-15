// Lesson 6.2 — one source of truth for every GPT-2 parameter count on the bench.
import { GPT2_SMALL, TINY } from "../../data";

export interface Gpt2Config {
  vocab: number;
  ctx: number;
  nEmbd: number;
  nHead: number;
  nLayer: number;
}

export type PresetId = "tiny" | "small" | "medium" | "large" | "xl";

export interface Preset {
  id: PresetId;
  name: string;
  tag: string;
  tagShort: string;
  cfg: Gpt2Config;
  approx: string;
}

export const PRESETS: Preset[] = [
  {
    id: "tiny",
    name: "Tiny GPT-2",
    tag: "Tiny GPT-2 · 120,576",
    tagShort: "Tiny · 120,576",
    cfg: { vocab: TINY.vocab, ctx: TINY.block, nEmbd: TINY.embd, nHead: TINY.heads, nLayer: TINY.layers },
    approx: "0.12M",
  },
  {
    id: "small",
    name: "GPT-2 small",
    tag: "GPT-2 small · 124M",
    tagShort: "small · 124M",
    cfg: {
      vocab: GPT2_SMALL.vocab,
      ctx: GPT2_SMALL.block,
      nEmbd: GPT2_SMALL.embd,
      nHead: GPT2_SMALL.heads,
      nLayer: GPT2_SMALL.layers,
    },
    approx: "124M",
  },
  {
    id: "medium",
    name: "GPT-2 medium",
    tag: "GPT-2 medium · 355M",
    tagShort: "medium · 355M",
    cfg: { vocab: 50257, ctx: 1024, nEmbd: 1024, nHead: 16, nLayer: 24 },
    approx: "355M",
  },
  {
    id: "large",
    name: "GPT-2 large",
    tag: "GPT-2 large · 774M",
    tagShort: "large · 774M",
    cfg: { vocab: 50257, ctx: 1024, nEmbd: 1280, nHead: 20, nLayer: 36 },
    approx: "774M",
  },
  {
    id: "xl",
    name: "GPT-2 XL",
    tag: "GPT-2 XL · 1.5B (1,558M)",
    tagShort: "XL · 1.5B (1,558M)",
    cfg: { vocab: 50257, ctx: 1024, nEmbd: 1600, nHead: 25, nLayer: 48 },
    approx: "1.5B (1,558M)",
  },
];

export const TINY_CFG: Gpt2Config = PRESETS[0].cfg;

export interface ParamBreakdown {
  wte: number;
  wpe: number;
  block: number;
  blocksTotal: number;
  lnF: number;
  total: number;
  headDim: number;
  headExact: number;
  mlp: number;
  wholeHeads: boolean;
}

export function countParams(cfg: Gpt2Config): ParamBreakdown {
  const { vocab, ctx, nEmbd: n, nHead, nLayer } = cfg;
  const wte = vocab * n;
  const wpe = ctx * n;
  const block = 2 * n + (3 * n * n + 3 * n) + (n * n + n) + 2 * n + (4 * n * n + 4 * n) + (4 * n * n + n);
  const blocksTotal = nLayer * block;
  const lnF = 2 * n;
  const total = wte + wpe + blocksTotal + lnF;
  const headExact = n / nHead;
  return {
    wte,
    wpe,
    block,
    blocksTotal,
    lnF,
    total,
    headDim: headExact,
    headExact,
    mlp: 4 * n,
    wholeHeads: n % nHead === 0,
  };
}

export function mib(total: number): number {
  return (total * 4) / 1048576;
}

export function mb(total: number): number {
  return (total * 4) / 1_000_000;
}

const intFmt = new Intl.NumberFormat("en-US");

export function fmtInt(n: number): string {
  return intFmt.format(Math.round(n));
}

/** MiB: two decimals under 10 MiB, one decimal (comma-grouped) above. */
export function fmtMiB(total: number): string {
  const v = mib(total);
  if (v < 10) return v.toFixed(2);
  return v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

/** MB: always two decimals, comma-grouped. */
export function fmtMB(total: number): string {
  return mb(total).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

/** Mega-parameter approximation for the readout line. */
export function fmtApproxM(total: number): string {
  const v = total / 1_000_000;
  return total < 1_000_000 ? v.toFixed(2) : v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

export function sameCfg(a: Gpt2Config, b: Gpt2Config): boolean {
  return a.vocab === b.vocab && a.ctx === b.ctx && a.nEmbd === b.nEmbd && a.nHead === b.nHead && a.nLayer === b.nLayer;
}

export interface DialSpec {
  key: "nLayer" | "nHead" | "nEmbd" | "ctx";
  label: string;
  keyName: string;
  min: number;
  max: number;
  step: number;
  /** Manual (Tiny → small) bracketed zone. */
  bracketMin: number;
  bracketMax: number;
}

export const DIALS: DialSpec[] = [
  { key: "nLayer", label: "layers", keyName: "n_layer", min: 2, max: 48, step: 1, bracketMin: 2, bracketMax: 12 },
  { key: "nHead", label: "heads", keyName: "n_head", min: 1, max: 25, step: 1, bracketMin: 1, bracketMax: 12 },
  { key: "nEmbd", label: "width", keyName: "n_embd", min: 64, max: 1600, step: 64, bracketMin: 64, bracketMax: 768 },
  { key: "ctx", label: "context", keyName: "block_size", min: 64, max: 1024, step: 64, bracketMin: 64, bracketMax: 1024 },
];

export const TARGET = {
  nLayer: 12,
  nHead: 12,
  nEmbd: 768,
  ctx: 1024,
  vocab: 50257,
} as const;

export const MATCH_TOTAL = 124_439_808;
export const MATCH_MIB = 474.7;
