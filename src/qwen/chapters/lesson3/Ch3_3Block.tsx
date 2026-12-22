import { useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY, fmt } from "../../data";
import {
  CANDIDATES_33,
  CORRECT_33,
  LINE_INFO_33,
  MintTick,
  NUDGES_33,
  REVEAL_33,
  RoughPaths,
  S33_CODE,
  S33_OUTPUT,
  STEP_ORDER,
} from "./parts";
import "./lesson.css";

const MARGIN_LABELS = [
  { line: 14, text: "bk on K" },
  { line: 15, text: "bv on V" },
  { line: 20, text: "Wo: no bias" },
] as const;

const MARKED_LINES = [13, 14, 15, 20] as const;

function lineAnnouncement(n: number): string {
  const info = LINE_INFO_33[n];
  if (!info) return `Line ${n}: setup.`;
  return `Line ${n}: ${info.name}, shape ${info.shape}, first values ${info.samples.join(", ")}.`;
}

function isCandidate(n: number): n is 13 | 14 | 20 {
  return n === 13 || n === 14 || n === 20;
}

export default function Ch3_3Block() {
  const [activeLine, setActiveLine] = useState(12);
  const [picked, setPicked] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(() => lineAnnouncement(12));
  const [cursorTop, setCursorTop] = useState(0);
  const [tagTops, setTagTops] = useState<Record<number, number>>({});
  const [outRing, setOutRing] = useState<{ left: number; top: number; width: number; height: number } | null>(
    null
  );
  const wrapRef = useRef<HTMLDivElement>(null);
  const revealRef = useRef<HTMLDivElement>(null);

  const paths = useMemo(
    () => ({
      counter: roughLine(4, 6, 604, 6, {
        seed: "qw3-33-counter",
        stroke: "#6e675e",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
      bracket: roughLine(6, 2, 6, 398, {
        seed: "qw3-33-bracket",
        stroke: "#b8862f",
        strokeWidth: 2.4,
        roughness: 1.2,
      }),
      lantern: roughEllipse(14, 31, 19, 24, {
        seed: "qw3-33-lantern",
        stroke: "#7a5a20",
        strokeWidth: 1.8,
        roughness: 1.4,
        fill: "#f6d64a",
      }),
      slate: roughRect(3, 3, 276, 238, {
        seed: "qw3-33-slate",
        stroke: "#d5cbb4",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      outring: roughEllipse(50, 20, 96, 32, {
        seed: "qw3-33-outring",
        stroke: "#a43b27",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
    }),
    []
  );

  useLayoutEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    let alive = true;
    const measure = () => {
      if (!alive) return;
      const wrapRect = wrap.getBoundingClientRect();
      const lines = wrap.querySelectorAll<HTMLElement>(".code-slip-body > .code-line-btn");
      const active = lines[activeLine - 1];
      if (active) {
        const r = active.getBoundingClientRect();
        setCursorTop(r.top - wrapRect.top + r.height / 2);
      }
      const tops: Record<number, number> = {};
      for (const n of MARKED_LINES) {
        const el = lines[n - 1];
        if (el) {
          const r = el.getBoundingClientRect();
          tops[n] = r.top - wrapRect.top + r.height / 2;
        }
      }
      setTagTops(tops);
      const pre = wrap.querySelector<HTMLElement>(".code-output pre");
      const textNode = pre?.firstChild;
      if (pre && textNode && textNode.nodeType === Node.TEXT_NODE) {
        const raw = textNode.textContent ?? "";
        const idx = raw.indexOf("46336");
        if (idx >= 0) {
          const range = document.createRange();
          range.setStart(textNode, idx);
          range.setEnd(textNode, idx + 5);
          const rr = range.getBoundingClientRect();
          const pr = pre.getBoundingClientRect();
          if (rr.width > 0) {
            setOutRing({
              left: Math.max(0, rr.left - wrapRect.left - 7),
              top: rr.top - wrapRect.top - 4,
              width: Math.min(rr.width + 14, pr.width + 14),
              height: rr.height + 8,
            });
          }
        }
      }
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(wrap);
    document.fonts?.ready.then(measure).catch(() => undefined);
    return () => {
      alive = false;
      ro.disconnect();
    };
  }, [activeLine]);

  const goTo = (n: number) => {
    setActiveLine(n);
    setLive(lineAnnouncement(n));
  };

  const handleLine = (n: number) => {
    setActiveLine(n);
    if (!isCandidate(n)) {
      setLive(lineAnnouncement(n));
      return;
    }
    setPicked(n);
    if (n === CORRECT_33) {
      setSolved(true);
      setFeedback(REVEAL_33);
      setLive(REVEAL_33);
      window.requestAnimationFrame(() => revealRef.current?.focus());
    } else {
      setSolved(false);
      const msg = NUDGES_33[n] ?? "";
      setFeedback(msg);
      setLive(msg);
    }
  };

  const step = () => {
    const next = STEP_ORDER.find((l) => l > activeLine) ?? 12;
    goTo(next);
  };

  const reset = () => {
    goTo(12);
  };

  const onWalkerKey = (e: KeyboardEvent<HTMLDivElement>) => {
    let target: number | null = null;
    if (e.key === "ArrowDown") {
      target = STEP_ORDER.find((l) => l > activeLine) ?? activeLine;
    } else if (e.key === "ArrowUp") {
      const prev = [...STEP_ORDER].reverse().find((l) => l < activeLine);
      target = prev ?? activeLine;
    } else if (e.key === "Home") {
      target = 12;
    } else if (e.key === "End") {
      target = 22;
    }
    if (target === null) return;
    e.preventDefault();
    if (target === activeLine) return;
    goTo(target);
    window.requestAnimationFrame(() => {
      const btn = wrapRef.current?.querySelector<HTMLButtonElement>(
        `.code-slip-body > .code-line-btn:nth-child(${target})`
      );
      btn?.focus();
    });
  };

  const info = LINE_INFO_33[activeLine];

  return (
    <div className="qw3-33-wrap">
      <div className="qw3-33">
        <p className="qw3-hand qw3-33-handline">
          A lantern walks the paper; the slate reads each line.
        </p>

        <p className="qw3-33-prompt">Tap the highlighted line that adds Q&apos;s bias to the query.</p>

        <div className="qw3-33-layout">
          <div
            className={`qw3-33-scrollbox${solved ? " is-solved" : ""}`}
            ref={wrapRef}
            onKeyDown={onWalkerKey}
          >
            <div className="qw3-33-roller" aria-hidden="true" />
            <p className="qw3-33-bracketnote">one block · 5 tokens × 64</p>
            <div className="qw3-33-wire" aria-hidden="true">
              <svg viewBox="0 0 12 400" preserveAspectRatio="none" focusable="false">
                <RoughPaths paths={paths.bracket} />
              </svg>
            </div>
            <span className="qw3-33-cursor" style={{ top: `${cursorTop}px` }} aria-hidden="true">
              <svg viewBox="0 0 28 52" className="qw3-33-lanternsvg" focusable="false">
                <path d="M14 0 C 13 5, 15 8, 14 12" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
                <rect x="8" y="12" width="12" height="4" rx="1.2" fill="#7a5a20" />
                <RoughPaths paths={paths.lantern} />
                <path d="M14 19.5 C 10 24, 10 38, 14 42.5" fill="none" stroke="rgba(122,90,32,0.55)" strokeWidth="1.1" />
                <path d="M14 19.5 C 18 24, 18 38, 14 42.5" fill="none" stroke="rgba(122,90,32,0.55)" strokeWidth="1.1" />
                <rect x="9.5" y="42.6" width="9" height="3.4" rx="1.1" fill="#7a5a20" />
                <line x1="14" y1="46" x2="14" y2="51" stroke="#a43b27" strokeWidth="1.5" strokeLinecap="round" />
              </svg>
            </span>
            <CodeBlock
              code={S33_CODE}
              label="3.3_block.py"
              output={S33_OUTPUT}
              onLineClick={handleLine}
              activeLine={activeLine}
              highlightLines={[13, 14, 20]}
              className="qw3-33-code"
            />
            {CANDIDATES_33.map((n) => (
              <span
                key={n}
                className={`qw3-33-tag${solved && n === CORRECT_33 ? " is-hit" : ""}`}
                style={{ top: `${tagTops[n] ?? 0}px` }}
                aria-hidden="true"
              >
                <span className="qw3-33-tagtext">line {n}</span>
                {solved && n === CORRECT_33 ? <MintTick className="qw3-33-tagtick" /> : null}
              </span>
            ))}
            {MARGIN_LABELS.map((m) => (
              <span
                key={m.line}
                className={`qw3-33-margin${m.line !== 15 ? " is-raised" : ""}`}
                style={{ top: `${tagTops[m.line] ?? 0}px` }}
                aria-hidden="true"
              >
                {m.text}
              </span>
            ))}
            {outRing ? (
              <span
                className="qw3-33-outring"
                style={{
                  left: `${outRing.left}px`,
                  top: `${outRing.top}px`,
                  width: `${outRing.width}px`,
                  height: `${outRing.height}px`,
                }}
                aria-hidden="true"
              >
                <svg viewBox="0 0 100 40" preserveAspectRatio="none" focusable="false">
                  <RoughPaths paths={paths.outring} />
                </svg>
              </span>
            ) : null}
          </div>

          <div className="qw3-33-slate">
            <svg className="qw3-33-slatesvg" viewBox="0 0 282 244" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughPaths paths={paths.slate} />
            </svg>
            <span className="qw3-33-slatetitle">shape slate</span>
            {info ? (
              <>
                <div className="qw3-33-srow qw3-33-srow-top">
                  <span className="qw3-33-sline">line {activeLine}</span>
                  <span className="qw3-33-svar">{info.name}</span>
                </div>
                <div className="qw3-33-srow">
                  <span className="qw3-33-sk">shape</span>
                  <span className="qw3-33-shapeval">
                    <ShapeTag tone="blue">{info.shape}</ShapeTag>
                  </span>
                </div>
                <div className="qw3-33-srow qw3-33-srow-sample">
                  <span className="qw3-33-sk">first 3:</span>
                  <span className="qw3-33-ssamples">[{info.samples.join(", ")}]</span>
                </div>
                <div className="qw3-33-snote">{info.note}</div>
              </>
            ) : (
              <div className="qw3-33-srow qw3-33-srow-top">
                <span className="qw3-33-sline">setup · line {activeLine}</span>
              </div>
            )}
            <div className="qw3-33-sfoot">
              <span>{`T = 5 · d = ${TINY.dModel} · seed 0 run`}</span>
              <span>{`${fmt(TINY.layer)} params per block`}</span>
            </div>
          </div>

          <div className="qw3-33-controls">
            <button
              type="button"
              className="doodle-btn qw3-33-btn"
              onClick={step}
              disabled={activeLine === 22}
            >
              Step
            </button>
            <button type="button" className="doodle-btn qw3-33-btn" onClick={reset}>
              Reset
            </button>
          </div>

          <div
            className={`qw3-33-feedback${solved ? " is-hit" : picked !== null ? " is-miss" : ""}`}
            ref={revealRef}
            tabIndex={-1}
          >
            {feedback ? (
              solved ? (
                <>
                  <MintTick className="qw3-feedback-tick" />
                  <span>
                    <Py>{'q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16)'}</Py>. Line 13 adds bq to every
                    query row, then splits the 64 numbers into 4 heads of 16. K and V have their own
                    biases; Wo and SwiGLU have none.
                  </span>
                </>
              ) : (
                <span>{feedback}</span>
              )
            ) : null}
          </div>

          <p className="qw3-body qw3-33-body qw3-33-body1">
            Step <Py>block()</Py> top to bottom. A normalized row splits into biased queries, keys and
            values; four query heads share two KV heads, scale by 1/4, mask the future, mix, add. A
            second RMSNorm feeds SwiGLU, then another add.
          </p>

          <p className="qw3-body qw3-33-body qw3-33-body2">
            Every weight sits in <Py>p</Py>: {fmt(TINY.layer)} numbers per block, {fmt(TINY.params)}{" "}
            for the whole two-block model. <Py>Wo</Py> and SwiGLU carry no biases.
          </p>
        </div>

        <div className="qw3-33-counter" aria-hidden="true">
          <svg viewBox="0 0 608 14" preserveAspectRatio="none" focusable="false">
            <RoughPaths paths={paths.counter} />
          </svg>
        </div>

        <p className="qw3-bridge">Next: two of these stalls stack on one stream.</p>

        <p className="qw3-sr" aria-live="polite">{live}</p>
      </div>
    </div>
  );
}
