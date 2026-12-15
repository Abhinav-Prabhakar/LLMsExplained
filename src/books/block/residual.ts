// 3.5 Residual stream helpers — verified rows.
import { fmtInt } from "./data";

export const X0 = [1, 2, 3, 5, 6, 8, 9, 14];
export const E1 = [1, 0, 0, -1, 0, 1, -1, 1];
export const E2 = [0, -1, 1, 1, 0, 0, 1, -1];

export function addRows(a: number[], b: number[]): number[] {
  return a.map((x, i) => x + b[i]);
}

export const X1 = addRows(X0, E1); // [2, 2, 3, 4, 6, 9, 8, 15]
export const X2 = addRows(X1, E2); // [2, 1, 4, 5, 6, 9, 9, 14]

export type ResidualMode = "add" | "replace";
export type ResidualTab = "attn" | "mlp";

export interface PageState {
  row: number[];
  ghosts: number[] | null;
  equation: string;
  status: string;
  equationKind: "sum" | "replace";
}

const rowStr = (xs: number[]) => xs.map(fmtInt).join(" ");

const EQ_ATTN = `${rowStr(X1)} = ${rowStr(X0)} + ${rowStr(E1)}`;
const EQ_MLP = `${rowStr(X2)} = ${rowStr(X0)} + ${rowStr(E1)} + ${rowStr(E2)}`;

export function pageFor(mode: ResidualMode, tab: ResidualTab): PageState {
  if (mode === "add") {
    if (tab === "attn") {
      return {
        row: X1,
        ghosts: X0,
        equation: EQ_ATTN,
        equationKind: "sum",
        status: "After attention: original row plus edit 1.",
      };
    }
    return {
      row: X2,
      ghosts: X0,
      equation: EQ_MLP,
      equationKind: "sum",
      status: "After the MLP: two edits added; the original is still underneath.",
    };
  }
  if (tab === "attn") {
    return {
      row: E1,
      ghosts: null,
      equation: "page = edit 1 only",
      equationKind: "replace",
      status: "Replace: the page is now only the attention edit. The original is gone.",
    };
  }
  return {
    row: E2,
    ghosts: null,
    equation: "page = edit 2 only",
    equationKind: "replace",
    status: "Replace: even the first edit is gone. Only the last edit remains.",
  };
}

export const INITIAL_STATUS = "Add: the original row rides the ribbon and is added at each plus.";

export const CHECK_LINES = [
  { id: "A", label: "A", text: "page ← page + attention(LN(page))" },
  { id: "B", label: "B", text: "page ← attention(LN(page))" },
  { id: "C", label: "C", text: "page ← page + MLP(LN(page))" },
] as const;

export const CHECK_NUDGES: Record<string, string> = {
  A: "A keeps the page and adds the attention edit. That's the ribbon at work.",
  C: "C is the MLP's add — same rule, second shelf.",
};
