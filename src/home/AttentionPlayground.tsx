import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CAT, IT, TIRED, TOKENS, attentionRow } from "../lib/model";
import { formatWeight, rgba } from "../lib/attention";
import { usePrefersReducedMotion } from "./useReducedMotion";

const HIGHLIGHT = "#F6D64A";
const AUTO_QUERIES = [IT, CAT, TIRED];
const AUTO_MS = 2800;
const HALF = 16;

type Pt = { x: number; y: number };

/**
 * A small live slice of the attention lesson: pick any word and watch its
 * highlighter and ink threads reach the words it leans on. Until someone
 * touches it, the spotlight cycles through "it", "cat" and "tired." on its own.
 */
export function AttentionPlayground({ paused = false }: { paused?: boolean }) {
  const reduced = usePrefersReducedMotion();
  const [active, setActive] = useState(IT);
  const [autoOn, setAutoOn] = useState(true);
  const [touched, setTouched] = useState(false);
  const [centers, setCenters] = useState<Pt[]>([]);
  const wrapRef = useRef<HTMLDivElement>(null);
  const tokenRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const autoIndex = useRef(0);

  const weights = attentionRow(active, 1);
  const maxW = Math.max(...weights);
  const top = weights.indexOf(maxW);
  const playing = autoOn && !touched && !reduced && !paused;

  // Cycle the automatic spotlight until someone takes the wheel.
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      autoIndex.current = (autoIndex.current + 1) % AUTO_QUERIES.length;
      setActive(AUTO_QUERIES[autoIndex.current]);
    }, AUTO_MS);
    return () => window.clearInterval(id);
  }, [playing]);

  const measure = useCallback(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const wr = wrap.getBoundingClientRect();
    const next = TOKENS.map((_, i) => {
      const el = tokenRefs.current[i];
      if (!el) return { x: 0, y: 0 };
      const r = el.getBoundingClientRect();
      return { x: r.left - wr.left + r.width / 2, y: r.top - wr.top + r.height / 2 };
    });
    setCenters((prev) =>
      prev.length === next.length &&
      prev.every((p, i) => Math.abs(p.x - next[i].x) < 0.5 && Math.abs(p.y - next[i].y) < 0.5)
        ? prev
        : next
    );
  }, []);

  useLayoutEffect(() => {
    measure();
    const wrap = wrapRef.current;
    if (!wrap) return;
    const ro = new ResizeObserver(measure);
    ro.observe(wrap);
    if (document.fonts?.ready) void document.fonts.ready.then(measure);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [measure]);

  const pick = useCallback((i: number) => {
    setTouched(true);
    setActive(i);
  }, []);

  const onTokenKey = (i: number, e: KeyboardEvent<HTMLButtonElement>) => {
    let next = i;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % TOKENS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + TOKENS.length) % TOKENS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = TOKENS.length - 1;
    else return;
    e.preventDefault();
    pick(next);
    tokenRefs.current[next]?.focus();
  };

  const arcs = useMemo(() => {
    if (centers.length !== TOKENS.length) return [];
    const from = centers[active];
    // The five strongest listeners keep the drawing legible; the highlighter carries the rest.
    const topTargets = weights
      .map((w, i) => ({ w, i }))
      .filter((d) => d.i !== active)
      .sort((a, b) => b.w - a.w)
      .slice(0, 5);

    return topTargets.map(({ w, i }) => {
      const to = centers[i];
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const dist = Math.hypot(dx, dy);
      const sameRow = Math.abs(dy) < HALF;
      let d: string;
      if (sameRow) {
        const sy = from.y - HALF + 2;
        const ey = to.y - HALF + 2;
        const lift = 26 + Math.min(46, Math.abs(dx) * 0.18 + dist * 0.08);
        d = `M ${from.x} ${sy} Q ${(from.x + to.x) / 2} ${Math.min(sy, ey) - lift} ${to.x} ${ey}`;
      } else {
        const up = dy < 0;
        const sy = from.y + (up ? -HALF + 1 : HALF - 1);
        const ey = to.y + (up ? HALF - 1 : -HALF + 1);
        const bow = up ? -10 : 10;
        d = `M ${from.x} ${sy} Q ${(from.x + to.x) / 2} ${(sy + ey) / 2 + bow} ${to.x} ${ey}`;
      }
      const ratio = maxW > 0 ? w / maxW : 0;
      const hot = (active === IT && i === CAT) || (active === TIRED && i === CAT);
      return {
        key: `${active}-${i}`,
        d,
        width: 0.9 + ratio * 2.5,
        opacity: 0.25 + ratio * 0.7,
        stroke: hot ? "#C8462F" : "#2F5D8C",
        delay: Math.min(140, dist * 0.12),
      };
    });
  }, [active, centers, maxW, weights]);

  return (
    <div className="ap">
      <div aria-hidden="true" className="ap-tag" key={`tag-${active}`}>
        <span className="ap-tag-dot" />
        {TOKENS[top]} <span className="tabular-nums">{formatWeight(maxW)}</span>
      </div>

      <div ref={wrapRef} className="ap-stage">
        <svg aria-hidden="true" focusable="false" className="ap-arcs">
          {arcs.map((a) => (
            <path
              key={a.key}
              d={a.d}
              fill="none"
              stroke={a.stroke}
              strokeWidth={a.width}
              strokeLinecap="round"
              opacity={a.opacity}
              pathLength={1}
              className="ap-arc"
              style={{ animationDelay: `${a.delay}ms` }}
            />
          ))}
        </svg>

        <div role="group" aria-label="Word spotlight: pick a word to see where it looks" className="ap-tokens">
          {TOKENS.map((t, i) => {
            const ratio = maxW > 0 ? weights[i] / maxW : 0;
            const isActive = i === active;
            return (
              <button
                key={t + i}
                ref={(el) => {
                  tokenRefs.current[i] = el;
                }}
                type="button"
                tabIndex={isActive ? 0 : -1}
                aria-pressed={isActive}
                aria-label={`${t}: weight ${formatWeight(weights[i])}`}
                onPointerEnter={() => pick(i)}
                onFocus={() => pick(i)}
                onClick={() => pick(i)}
                onKeyDown={(e) => onTokenKey(i, e)}
                className="ap-token"
                style={{ backgroundColor: rgba(HIGHLIGHT, 0.07 + ratio * 0.76) }}
              >
                {t}
              </button>
            );
          })}
        </div>
      </div>

      <div className="ap-foot">
        <span className="ap-hint" aria-hidden="true">
          <svg viewBox="0 0 20 20" className="h-5 w-5">
            <path
              d="M7 11V4.6a1.3 1.3 0 0 1 2.6 0V9m0-.4a1.3 1.3 0 0 1 2.6.2v1m0-.4a1.3 1.3 0 0 1 2.6.3v3.1c0 3-2 5.2-4.8 5.2-2.5 0-3.6-1.3-4.8-3.4L4 12.2a1.3 1.3 0 0 1 2.1-1.5L7 11Z"
              fill="#FBF7EE"
              stroke="#23201C"
              strokeWidth="1.4"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          </svg>
          tap a word
        </span>
        {(touched || paused) && (
          <button
            type="button"
            className="ap-auto"
            onClick={() => {
              setTouched(false);
              setAutoOn(true);
              setActive(AUTO_QUERIES[autoIndex.current]);
            }}
            aria-label="Play the automatic spotlight again"
            title="Auto-play"
          >
            <svg aria-hidden="true" focusable="false" viewBox="0 0 20 20" className="h-4 w-4">
              <path
                d="M4 10a6 6 0 1 0 2-4.5M4 4v3.2h3.2"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            auto
          </button>
        )}
      </div>
    </div>
  );
}
