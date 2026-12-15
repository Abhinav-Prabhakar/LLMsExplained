// Lesson 6.1 — the serving-hatch tally. Pure helpers, no React.

export const SENTENCE = ["The", "cat", "sat", "on", "the", "mat", "by", "the", "door", "."] as const;
export const END_STEP = 10;
export const LAYERS = 2;
export const WIDTH = 64;

/** Token-passes after t steps without a cache: 1 + 2 + … + t. */
export function passesNoCache(t: number): number {
  return (t * (t + 1)) / 2;
}

/** Token-passes with a cache: one new token per step. */
export function passesCached(t: number): number {
  return t;
}

/** K/V cards on the tray after t steps (2 layers × K, V × t tokens). */
export function trayCards(t: number, layers = LAYERS): number {
  return layers * 2 * t;
}

/** Numbers stored in the tray after t steps (64 numbers per card). */
export function trayNumbers(t: number, layers = LAYERS, width = WIDTH): number {
  return trayCards(t, layers) * width;
}

/** Bytes stored in the tray after t steps, float32. */
export function trayBytes(t: number, layers = LAYERS, width = WIDTH): number {
  return trayNumbers(t, layers, width) * 4;
}

export function kibi(n: number): string {
  return n.toLocaleString("en-US");
}
