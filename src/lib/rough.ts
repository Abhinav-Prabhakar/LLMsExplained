// rough.js helpers. Every drawable is seeded from a stable string key,
// so the same element always draws the same wobble (no jitter on redraw).

import rough from "roughjs";

const gen = rough.generator();
type Opts = NonNullable<Parameters<typeof gen.rectangle>[4]>;
type Drawable = ReturnType<typeof gen.line>;

export interface PathSpec {
  d: string;
  stroke: string;
  strokeWidth: number;
  fill: string;
}

export interface SketchOpts {
  seed: string;
  stroke?: string;
  strokeWidth?: number;
  roughness?: number;
  fill?: string;
}

export function seedOf(key: string): number {
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 2147483646) + 1;
}

function opts(o: SketchOpts): Opts {
  return {
    seed: seedOf(o.seed),
    roughness: o.roughness ?? 1.4,
    bowing: 1,
    stroke: o.stroke ?? "#23201C",
    strokeWidth: o.strokeWidth ?? 1.8,
    fill: o.fill,
    fillStyle: "hachure",
    hachureGap: 7,
    fillWeight: 1,
  };
}

function specs(d: Drawable): PathSpec[] {
  return gen.toPaths(d).map((p) => ({
    d: p.d,
    stroke: p.stroke,
    strokeWidth: p.strokeWidth,
    fill: p.fill ?? "none",
  }));
}

export function roughRect(x: number, y: number, w: number, h: number, o: SketchOpts): PathSpec[] {
  return specs(gen.rectangle(x, y, w, h, opts(o)));
}

export function roughLine(x1: number, y1: number, x2: number, y2: number, o: SketchOpts): PathSpec[] {
  return specs(gen.line(x1, y1, x2, y2, opts(o)));
}

export function roughEllipse(cx: number, cy: number, w: number, h: number, o: SketchOpts): PathSpec[] {
  return specs(gen.ellipse(cx, cy, w, h, opts(o)));
}

/** Arrow: rough shaft plus two rough head strokes. Arrows default to roughness 2.2. */
export function roughArrow(x1: number, y1: number, x2: number, y2: number, o: SketchOpts): PathSpec[] {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const len = Math.min(14, Math.hypot(x2 - x1, y2 - y1) * 0.25);
  const shaft = specs(gen.line(x1, y1, x2, y2, opts({ ...o, roughness: o.roughness ?? 2.2 })));
  const head = (spread: number) =>
    specs(
      gen.line(
        x2,
        y2,
        x2 - len * Math.cos(ang + spread),
        y2 - len * Math.sin(ang + spread),
        opts({ ...o, seed: `${o.seed}:head${spread}`, roughness: 1.2 })
      )
    );
  return [...shaft, ...head(0.45), ...head(-0.45)];
}
