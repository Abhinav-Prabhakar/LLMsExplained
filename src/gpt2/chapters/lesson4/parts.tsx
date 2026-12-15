import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import type { PathSpec } from "../../../lib/rough";

/** Width of a chapter root, tracked with ResizeObserver (content-width breakpoints). */
export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(608);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setWidth(el.clientWidth || 608);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** Static rough.js paths (no draw-on animation, so reduced motion is safe). */
export function Rough({ paths, className }: { paths: PathSpec[]; className?: string }) {
  return (
    <g className={className}>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

/** Format with a true minus sign and 3 decimals (no "-0.000"). */
export function fmt3(n: number): string {
  const r = Math.round(n * 1000) / 1000;
  const v = Object.is(r, -0) || Math.abs(r) < 0.0005 ? 0 : r;
  return (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(3);
}

/** Format with a true minus sign and 2 decimals (no "-0.00"). */
export function fmt2(n: number): string {
  const r = Math.round(n * 100) / 100;
  const v = Object.is(r, -0) || Math.abs(r) < 0.005 ? 0 : r;
  return (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2);
}

/** Explicit sign, 2 decimals: "+2.81", "−0.35". */
export function signed2(n: number): string {
  const r = Math.round(n * 100) / 100;
  const v = Math.abs(r) < 0.005 ? 0 : r;
  return (v < 0 ? "\u2212" : "+") + Math.abs(v).toFixed(2);
}

/** GPT-2's tanh approximation of GELU. */
export function geluTanh(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

export function fmtInt(n: number): string {
  return n.toLocaleString("en-US");
}
