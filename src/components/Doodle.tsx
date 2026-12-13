import { useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { roughLine, roughRect, type PathSpec } from "../lib/rough";

/** Renders rough.js paths with a draw-on animation (stroke-dasharray, pathLength=1). */
export function Sketch({ paths }: { paths: PathSpec[] }) {
  return (
    <g>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
          pathLength={1}
          className="draw"
        />
      ))}
    </g>
  );
}

interface RoughFrameProps {
  seed: string;
  roughness?: number;
  stroke?: string;
  inset?: number;
}

/**
 * A hand-drawn border that fills its positioned parent. Place it inside a `relative` element.
 * It measures the parent's offset size, so it works for any box.
 */
export function RoughFrame({ seed, roughness = 1.5, stroke = "#23201C", inset = 3 }: RoughFrameProps) {
  const ref = useRef<SVGSVGElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });

  useLayoutEffect(() => {
    const parent = ref.current?.parentElement;
    if (!parent) return;
    const measure = () => setSize({ w: parent.offsetWidth, h: parent.offsetHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(parent);
    return () => ro.disconnect();
  }, []);

  const paths = useMemo(
    () =>
      size.w > inset * 2 + 4 && size.h > inset * 2 + 4
        ? roughRect(inset, inset, size.w - inset * 2, size.h - inset * 2, {
            seed,
            roughness,
            stroke,
            strokeWidth: 1.8,
          })
        : [],
    [size.w, size.h, seed, roughness, stroke, inset]
  );

  return (
    <svg
      ref={ref}
      aria-hidden="true"
      focusable="false"
      className="pointer-events-none absolute inset-0"
      width={size.w}
      height={size.h}
      viewBox={`0 0 ${size.w} ${size.h}`}
    >
      <Sketch paths={paths} />
    </svg>
  );
}

/** A doodled box around arbitrary content. */
export function RoughBox({
  seed,
  className = "",
  style,
  children,
}: {
  seed: string;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}) {
  return (
    <div className={`relative ${className}`} style={style}>
      <RoughFrame seed={seed} />
      {children}
    </div>
  );
}

/** A hand-drawn swoosh under a key word. */
export function Swoosh({
  seed,
  children,
  color = "#C8462F",
}: {
  seed: string;
  children: ReactNode;
  color?: string;
}) {
  return (
    <span className="relative inline-block whitespace-nowrap">
      {children}
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 100 10"
        preserveAspectRatio="none"
        className="pointer-events-none absolute -bottom-2 left-0 h-2.5 w-full overflow-visible"
      >
        <Sketch paths={roughLine(0, 6, 100, 4, { seed, stroke: color, strokeWidth: 2.2, roughness: 1.2 })} />
      </svg>
    </span>
  );
}
