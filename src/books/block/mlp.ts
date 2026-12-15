// 3.4 MLP helpers — 8 → 32 → 8, soft gate, squeeze.

export type MlpCard = "spine" | "glued" | "the";

export const MLP_CARD_ORDER: MlpCard[] = ["spine", "glued", "the"];

export const MLP_CARDS: Record<MlpCard, { id: MlpCard; word: string; pos: number; long: string }> = {
  spine: { id: "spine", word: "spine", pos: 5, long: "spine 5" },
  glued: { id: "glued", word: "glued", pos: 3, long: "glued 3" },
  the: { id: "the", word: "the", pos: 4, long: "the 4" },
};

export const GATE_CODES: Record<MlpCard, string> = {
  spine: "02120221212111121021012212202201",
  glued: "21120120101220111020012022122111",
  the: "10000102102120112102011121221110",
};

export const GATE_OUTPUTS: Record<MlpCard, number[]> = {
  spine: [2, -1, 3, 1, 0, 4, -2, 2],
  glued: [1, 2, -1, 3, 1, -1, 2, 0],
  the: [-1, 1, 2, 0, -2, 3, 1, 1],
};

export type GateState = "open" | "half" | "damped";

export function gateStateAt(code: string, col: number, row: number): GateState {
  // Column-major: each column of 4 rollers belongs to one incoming tick.
  const ch = code.charAt(col * 4 + row);
  if (ch === "2") return "open";
  if (ch === "1") return "half";
  return "damped";
}

export function countGate(code: string): { open: number; half: number; damped: number } {
  let open = 0;
  let half = 0;
  let damped = 0;
  for (const ch of code) {
    if (ch === "2") open += 1;
    else if (ch === "1") half += 1;
    else damped += 1;
  }
  return { open, half, damped };
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** 0 before 55%, easing to 1 at 100%: the 32 streams converge into 8 comb teeth. */
export function converge(p: number): number {
  if (p <= 55) return 0;
  const t = clamp((p - 55) / 45, 0, 1);
  return t * t * (3 - 2 * t);
}

export const BED = {
  cols: 8,
  rows: 4,
  width: 320,
  height: 372,
  x: (j: number) => 26 + j * 38.3,
  inputY: 6,
  rollerY: (r: number) => 44 + r * 30,
  rollerR: 7,
  gateY: 156,
  vaneY: 166,
  streamTop: 178,
  combTop: 200,
  combBottom: 264,
};

export interface StreamLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  col: number;
  row: number;
}

/** 32 streams from the gate vanes down to the comb, shortening and converging with progress. */
export function lowerStreams(progress: number): StreamLine[] {
  const p = clamp(progress, 0, 100);
  const c = converge(p);
  const yEnd = BED.combTop + (BED.combBottom - BED.combTop) * (p / 100);
  const out: StreamLine[] = [];
  for (let j = 0; j < BED.cols; j += 1) {
    const cx = BED.x(j);
    for (let r = 0; r < BED.rows; r += 1) {
      const x1 = cx + (r - 1.5) * 8;
      const x2 = x1 + (cx - x1) * c;
      out.push({ x1, y1: BED.streamTop, x2, y2: yEnd, col: j, row: r });
    }
  }
  return out;
}

/** Fan streams from the 8 incoming ticks to the 32 rollers. */
export function fanStreams(): StreamLine[] {
  const out: StreamLine[] = [];
  for (let j = 0; j < BED.cols; j += 1) {
    const cx = BED.x(j);
    for (let r = 0; r < BED.rows; r += 1) {
      out.push({
        x1: cx,
        y1: BED.inputY,
        x2: cx + (r - 1.5) * 4,
        y2: BED.rollerY(r),
        col: j,
        row: r,
      });
    }
  }
  return out;
}

/** GELU (tanh approximation as used in GPT-2). */
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}
