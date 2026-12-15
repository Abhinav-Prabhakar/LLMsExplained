// Fixed toy B for Book 04 (4.4–4.6): a tidy stand-in valley L = ½(w − 4)².

export function valleyLoss(w: number) {
  const d = w - 4;
  return 0.5 * d * d;
}

export function valleySlope(w: number) {
  return w - 4;
}

export function stepOnce(w: number, lr: number) {
  return w - lr * (w - 4);
}

export const STRIDES = [
  { id: "tiptoe", label: "Tiptoe", lr: 0.02, blurb: "Tiptoe: small, careful, slow." },
  { id: "stroll", label: "Stroll", lr: 0.3, blurb: "Stroll: steady." },
  { id: "long", label: "Long", lr: 1.2, blurb: "Long: one stride carries it just past the floor." },
  { id: "leap", label: "Leap", lr: 2.1, blurb: "Leap: huge — watch it overshoot." },
] as const;

export type StrideId = (typeof STRIDES)[number]["id"];

export interface ValleyState {
  step: number;
  w: number;
  loss: number;
}

export function makeTrace(lr: number): ValleyState[] {
  const states: ValleyState[] = [];
  let w = 0;
  for (let step = 0; step <= 8; step++) {
    states.push({ step, w, loss: valleyLoss(w) });
    w = stepOnce(w, lr);
  }
  return states;
}

export const TRACES: Record<StrideId, ValleyState[]> = {
  tiptoe: makeTrace(0.02),
  stroll: makeTrace(0.3),
  long: makeTrace(1.2),
  leap: makeTrace(2.1),
};

export const RESULT_STAMPS: Record<StrideId, string> = {
  tiptoe: "barely moved",
  stroll: "landed",
  long: "one hop over, then settled",
  leap: "flew out",
};
