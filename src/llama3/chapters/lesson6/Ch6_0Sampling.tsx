import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { CANONICAL, PROMPT, softmaxAt } from "../../data";
import {
  LabSlider,
  LabSwitch,
  SAMPLING_CODE,
  SAMPLING_OUT,
  SEED_U,
  TickStamp,
  computeSampling,
  pctText,
  pickIndex,
  quoteToken,
} from "./parts";
import "./lesson.css";

interface StripEntry {
  n: number;
  u: number;
  tokenIndex: number;
  pctAtDraw: number;
}

const DEFAULT_ODDS = computeSampling(1.0, 6, 1.0, false);
const FIRST_PICK = pickIndex(DEFAULT_ODDS.q, SEED_U[0]);
const INITIAL_ENTRY: StripEntry = {
  n: 1,
  u: SEED_U[0],
  tokenIndex: FIRST_PICK,
  pctAtDraw: DEFAULT_ODDS.q[FIRST_PICK],
};

const NUDGE_GREEDY = "Greedy locks the funnel: quiet, 100%, every drop.";
const NUDGE_T0 = "T = 0.0: quiet takes everything. That is greedy.";
const NUDGE_K1 = "Top-k 1 is greedy in disguise.";
const NUDGE_T2 = "T = 2.0: loud climbs to 7.2%.";
const NUDGE_T07 = "Kept 3 of 6; top-p 0.90 cuts after still.";
const NUDGE_T10 = "Kept 4 of 6: empty pushes past 0.90.";
const NUDGE_ONE = "One tube left: it renormalizes to 100%.";

const CHECK_PROMPT = "Temperature drops to 0. Which rack do you get?";
const CHECK_NUDGE_1 = "Flat is high T; near zero the gaps stretch.";
const CHECK_NUDGE_2 = "Leaning is T = 1. At zero, quiet takes all.";
const CHECK_REVEAL =
  'All mass on " quiet" — 100%. As T → 0 the sharpest logit takes every drop; that is greedy.';

const eq = (a: number, b: number) => Math.abs(a - b) < 1e-9;

function rackGeometry(width: number) {
  if (width <= 310) return { w: width, gap: 2, stub: 6 };
  if (width <= 390) return { w: width, gap: 3, stub: 12 };
  if (width <= 520) return { w: width, gap: 4, stub: 12 };
  return { w: width, gap: 6, stub: 18 };
}

function MiniRack({ kind }: { kind: 1 | 2 | 3 }) {
  const baseline = 57;
  if (kind === 1) {
    const w = (120 - 5 * 3) / 6;
    return (
      <svg viewBox="0 0 140 64" className="ll6-0-mini" aria-hidden="true" focusable="false">
        {Array.from({ length: 6 }, (_, i) => (
          <g key={i}>
            <rect x={10 + i * (w + 3)} y={10} width={w} height={baseline - 10} rx={2} fill="#fbf7ee" />
            <rect
              x={10 + i * (w + 3) + 1.5}
              y={27}
              width={w - 3}
              height={baseline - 29}
              rx={1.5}
              fill="#c9dcee"
            />
            <rect
              x={10 + i * (w + 3)}
              y={10}
              width={w}
              height={baseline - 10}
              rx={2}
              fill="none"
              stroke="#23201c"
              strokeWidth="1.4"
            />
          </g>
        ))}
        <line x1={6} y1={baseline} x2={134} y2={baseline} stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === 2) {
    const q = softmaxAt(1);
    const avail = 120 - 5 * 2;
    const widths = q.map((v) => v * avail);
    const xs: number[] = [];
    let x = 10;
    widths.forEach((w) => {
      xs.push(x);
      x += w + 2;
    });
    return (
      <svg viewBox="0 0 140 64" className="ll6-0-mini" aria-hidden="true" focusable="false">
        {widths.map((w, i) => (
          <g key={i}>
            <rect x={xs[i]} y={10} width={w} height={baseline - 10} rx={2} fill="#fbf7ee" />
            <rect x={xs[i] + 1} y={27} width={Math.max(0.6, w - 2)} height={baseline - 29} rx={1} fill="#c9dcee" />
            <rect
              x={xs[i]}
              y={10}
              width={w}
              height={baseline - 10}
              rx={2}
              fill="none"
              stroke="#23201c"
              strokeWidth="1.3"
            />
          </g>
        ))}
        <text x={12} y={8} className="ll6-0-mini-label">
          quiet
        </text>
        <line x1={6} y1={baseline} x2={134} y2={baseline} stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }
  const fullW = 76;
  return (
    <svg viewBox="0 0 140 64" className="ll6-0-mini" aria-hidden="true" focusable="false">
      <rect x={8} y={8} width={fullW} height={baseline - 8} rx={2} fill="#fbf7ee" />
      <rect x={10} y={25} width={fullW - 4} height={baseline - 27} rx={1.5} fill="#c9dcee" />
      <rect x={8} y={8} width={fullW} height={baseline - 8} rx={2} fill="none" stroke="#23201c" strokeWidth="1.5" />
      <text x={46} y={39} textAnchor="middle" className="ll6-0-mini-label is-strong">
        quiet
      </text>
      <text x={46} y={51} textAnchor="middle" className="ll6-0-mini-label">
        100%
      </text>
      {Array.from({ length: 5 }, (_, i) => {
        const x = 8 + fullW + 5 + i * 8;
        return (
          <g key={i}>
            <rect
              x={x}
              y={18}
              width={4}
              height={baseline - 18}
              fill="none"
              stroke="#6e675e"
              strokeWidth="1.1"
              strokeDasharray="2 2"
            />
            <rect x={x - 1.2} y={12} width={6.4} height={5} rx={1} fill="#6e675e" />
          </g>
        );
      })}
      <line x1={6} y1={baseline} x2={134} y2={baseline} stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

export default function Ch6_0Sampling() {
  const [T, setT] = useState(1.0);
  const [k, setK] = useState(6);
  const [p, setP] = useState(1.0);
  const [greedy, setGreedy] = useState(false);
  const [drawsUsed, setDrawsUsed] = useState(1);
  const [printed, setPrinted] = useState<StripEntry[]>([INITIAL_ENTRY]);
  const [dropTick, setDropTick] = useState(0);
  const [resetKey, setResetKey] = useState(0);
  const [status, setStatus] = useState("");
  const [checkPick, setCheckPick] = useState<1 | 2 | 3 | null>(null);

  const rackRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLOListElement>(null);
  const [rackW, setRackW] = useState(560);

  useLayoutEffect(() => {
    const el = rackRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.getBoundingClientRect().width;
      if (w > 0) setRackW(w);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = stripRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [printed]);

  const odds = useMemo(() => computeSampling(T, k, p, greedy), [T, k, p, greedy]);
  const { q, keep, massBefore } = odds;
  const lastU = printed[printed.length - 1].u;
  const lastNowIndex = pickIndex(q, lastU);
  const keptSet = useMemo(() => new Set(keep), [keep]);
  const stubCount = q.length - keep.length;
  const canDrip = drawsUsed < 12;

  const geo = useMemo(() => rackGeometry(rackW), [rackW]);

  const layout = useMemo(() => {
    const { w, gap, stub } = geo;
    const avail = Math.max(0, w - gap * (q.length - 1) - stub * stubCount);
    let x = 0;
    const centers: number[] = [];
    for (let i = 0; i < q.length; i++) {
      const tw = keptSet.has(i) ? q[i] * avail : stub;
      centers.push(x + tw / 2);
      x += tw + gap;
    }
    const keptSpan = keep.length > 0 ? avail + (keep.length - 1) * gap : 0;
    const funnelPx = lastU * keptSpan;
    return {
      centers,
      legendX: centers.map((_, i) => ((i % 3 + 0.5) / 3) * w),
      funnelPx,
    };
  }, [geo, q, keptSet, keep.length, stubCount, lastU]);
  const funnelPx = layout.funnelPx;
  const labelLeft = Math.min(Math.max(funnelPx, 78), Math.max(78, geo.w - 78));

  let nudge = "";
  if (greedy) nudge = NUDGE_GREEDY;
  else if (T === 0) nudge = NUDGE_T0;
  else if (k === 1) nudge = NUDGE_K1;
  else if (eq(T, 2.0) && k === 6 && eq(p, 1.0)) nudge = NUDGE_T2;
  else if (eq(T, 0.7) && k === 6 && eq(p, 0.9)) nudge = NUDGE_T07;
  else if (eq(T, 1.0) && k === 6 && eq(p, 0.9)) nudge = NUDGE_T10;
  else if (keep.length === 1) nudge = NUDGE_ONE;

  const drip = () => {
    if (!canDrip) return;
    const u = SEED_U[drawsUsed];
    const pick = pickIndex(q, u);
    const n = drawsUsed + 1;
    const pctAtDraw = q[pick];
    setPrinted((prev) => [...prev, { n, u, tokenIndex: pick, pctAtDraw }]);
    setDrawsUsed(n);
    setDropTick((t) => t + 1);
    setStatus(
      `Draw ${n}: u ${u.toFixed(4)}, picked "${CANONICAL.tokens[pick]}" at ${pctText(q, pick).replace(
        "%",
        ""
      )} percent.`
    );
  };

  const reset = () => {
    setT(1.0);
    setK(6);
    setP(1.0);
    setGreedy(false);
    setPrinted([INITIAL_ENTRY]);
    setDrawsUsed(1);
    setDropTick(0);
    setResetKey((k) => k + 1);
  };

  const pickCheck = (n: 1 | 2 | 3) => {
    setCheckPick(n);
    if (n === 3) setStatus(CHECK_REVEAL);
    else if (n === 1) setStatus(CHECK_NUDGE_1);
    else setStatus(CHECK_NUDGE_2);
  };

  const tempDisplay = T === 0 ? "0.0 · greedy" : T.toFixed(1);
  const tempAria = T === 0 ? "Temperature 0.0 greedy" : `Temperature ${T.toFixed(1)}`;
  const kDisplay = k === 6 ? "all 6" : String(k);
  const kAria = k === 6 ? "Top-k all 6" : `Top-k ${k}`;
  const pDisplay = p >= 1 ? "off" : p.toFixed(2);
  const pAria = p >= 1 ? "Top-p off" : `Top-p ${p.toFixed(2)}`;
  const pickedNow = pickIndex(q, lastU);

  return (
    <div className="ll6-ch0">
      <p className="ll6-body">
        Taking the widest tube every time writes the same safe line forever. Temperature bends the odds,
        top-k and top-p trim the tail, and one uniform number picks a tube.
      </p>

      <section className="ll6-0-scene" aria-label="Lab funnel and six glass tubes on a drip stand">
        <div className="ll6-0-topline">
          <div className="ll6-0-prompt">
            <div className="ll6-0-slip">
              <span className="ll6-0-slip-text">{PROMPT}</span>
            </div>
            <p className="ll6-0-logits">logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]</p>
          </div>
          <div className="ll6-0-arrownote" aria-hidden="true">
            <svg viewBox="0 0 200 54" className="ll6-0-arrowsvg" focusable="false">
              <path
                d="M8 10 C 46 2, 96 10, 150 40"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.7"
                strokeLinecap="round"
              />
              <path
                d="M138 38 150 40 144 29"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>six next-token odds</span>
          </div>
        </div>

        <div className="ll6-0-stand">
          <svg
            className="ll6-0-stand-svg"
            viewBox="0 0 608 100"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <line x1="8" y1="0" x2="8" y2="100" stroke="#6e675e" strokeWidth="3" vectorEffect="non-scaling-stroke" strokeLinecap="round" />
            <line x1="600" y1="0" x2="600" y2="100" stroke="#6e675e" strokeWidth="3" vectorEffect="non-scaling-stroke" strokeLinecap="round" />
          </svg>
          <span className="ll6-0-rail" aria-hidden="true" />
          <span className="ll6-0-rail-end ll6-0-rail-end-0" aria-hidden="true">0</span>
          <span className="ll6-0-rail-end ll6-0-rail-end-1" aria-hidden="true">1</span>

          <div
            key={resetKey}
            className="ll6-0-racklayer"
            style={{
              "--ll6-0-gap": `${geo.gap}px`,
              "--ll6-0-stub": `${geo.stub}px`,
            } as CSSProperties}
          >
            <span className="ll6-0-railmark" style={{ left: `${funnelPx}px` }} aria-hidden="true" />

            <span
              className={`ll6-0-funnel-click${canDrip ? " is-live" : ""}`}
              style={{ left: `${funnelPx}px` }}
              onClick={drip}
              aria-hidden="true"
            >
              <svg viewBox="0 0 60 46" className="ll6-0-funnel-svg" focusable="false">
                <path d="M24 2 h12 v8 h-12 z" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.5" />
                <path d="M6 12 h48 l-18 20 h-12 z" fill="#e3c271" stroke="#6b5218" strokeWidth="1.8" strokeLinejoin="round" />
                <path d="M10 15 h40" stroke="#f5e3ae" strokeWidth="1.4" />
                <path d="M24 32 h12 v10 h-12 z" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.6" />
                <path d="M27 43 l3 3 3 -3" fill="none" stroke="#2f5d8c" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
            </span>
            <div className="ll6-0-funnel-labels" style={{ left: `${labelLeft}px` }}>
              <span className="ll6-0-tag">u = {lastU.toFixed(4)}</span>
              <span className="ll6-0-sameu">
                same u → &quot;{CANONICAL.tokens[lastNowIndex]}&quot;
              </span>
            </div>

            {dropTick > 0 && (
              <span
                key={dropTick}
                className="ll6-0-drop"
                style={{ left: `${funnelPx}px` }}
                aria-hidden="true"
              />
            )}

            <div className="ll6-0-dim" aria-hidden="true">
              <span className="ll6-0-dim-label">width = chance after renormalizing</span>
              <svg viewBox="0 0 560 12" preserveAspectRatio="none" className="ll6-0-dim-svg" focusable="false">
                <line x1="4" y1="6" x2="556" y2="6" stroke="#6e675e" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
                <path d="M4 6 l8 -4 v8 z M556 6 l-8 -4 v8 z" fill="#6e675e" />
                <line x1="4" y1="1" x2="4" y2="11" stroke="#6e675e" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
                <line x1="556" y1="1" x2="556" y2="11" stroke="#6e675e" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
              </svg>
            </div>

            <div
              ref={rackRef}
              className={`ll6-0-rack${canDrip ? " is-live" : ""}`}
              onClick={drip}
              aria-hidden="true"
            >
              {CANONICAL.words.map((word, i) => {
                const isKept = keptSet.has(i);
                const isPicked = dropTick > 0 && pickedNow === i;
                return (
                  <div
                    key={word}
                    className={`ll6-0-tube${isKept ? "" : " is-trimmed"}`}
                    style={
                      isKept
                        ? { flexGrow: q[i], flexBasis: 0 }
                        : { flexGrow: 0, flexBasis: "var(--ll6-0-stub)" }
                    }
                  >
                    {isKept && (
                      <span
                        key={isPicked ? `dip-${dropTick}` : "idle"}
                        className={`ll6-0-liquid${isPicked ? " is-dipped" : ""}`}
                      />
                    )}
                    {!isKept && <span className="ll6-0-stopper" />}
                  </div>
                );
              })}
            </div>

            <svg
              className="ll6-0-leaders"
              width={geo.w}
              height={26}
              viewBox={`0 0 ${geo.w} 26`}
              aria-hidden="true"
              focusable="false"
            >
              {layout.centers.map((cx, i) => (
                <g key={i}>
                  <line
                    x1={cx}
                    y1="0"
                    x2={layout.legendX[i]}
                    y2="26"
                    stroke="#6e675e"
                    strokeWidth="1.1"
                  />
                  <circle cx={cx} cy="1.5" r="1.8" fill="#6e675e" />
                </g>
              ))}
            </svg>

            <div className="ll6-0-legend" role="list" aria-label="Six next-token odds">
              {CANONICAL.words.map((word, i) => {
                const isKept = keptSet.has(i);
                return (
                  <div
                    key={word}
                    role="listitem"
                    className={`ll6-0-legcell${isKept ? "" : " is-trimmed"}`}
                  >
                    <span className="ll6-0-legword">{word}</span>
                    {isKept ? (
                      <span className="ll6-0-legpct">
                        <span key={pctText(q, i)} className="ll6-0-pct">
                          {pctText(q, i)}
                        </span>
                      </span>
                    ) : (
                      <span className="ll6-0-legtrim">trimmed</span>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="ll6-0-readout">
              <span className="ll6-0-kept">
                kept {keep.length} of 6 · mass {massBefore.toFixed(3)} → 1.000
              </span>
              <span className="ll6-0-always">always greedy → &quot; quiet&quot;</span>
            </div>
            <p className="ll6-0-nudge" aria-live="off">
              {nudge}
            </p>
          </div>
        </div>
      </section>

      <p className="ll6-body ll6-0-p2">
        Cut tubes keep no chance. Whatever survives is renormalized, stretching back to fill 1, and the
        funnel slides to u.
      </p>

      <div className="ll6-0-work">
        <div className="ll6-0-dials">
          <p className="ll6-0-dials-note">{greedy ? "dials off while greedy" : ""}</p>
          <LabSlider
            id="ll6-temp"
            label="Temperature"
            min={0}
            max={2}
            step={0.1}
            value={T}
            onChange={(v) => setT(Math.round(v * 10) / 10)}
            valueText={tempDisplay}
            ariaValueText={tempAria}
            minLabel="0.0"
            maxLabel="2.0"
            disabled={greedy}
            stepper={{ decLabel: "Decrease Temperature", incLabel: "Increase Temperature" }}
          />
          <LabSlider
            id="ll6-topk"
            label="Top-k"
            min={1}
            max={6}
            step={1}
            value={k}
            onChange={(v) => setK(Math.round(v))}
            valueText={kDisplay}
            ariaValueText={kAria}
            minLabel="1"
            maxLabel="all 6"
            disabled={greedy}
            stepper={{ decLabel: "Decrease Top-k", incLabel: "Increase Top-k" }}
          />
          <LabSlider
            id="ll6-topp"
            label="Top-p"
            min={0.1}
            max={1}
            step={0.05}
            value={p}
            onChange={(v) => setP(Math.round(v * 100) / 100)}
            valueText={pDisplay}
            ariaValueText={pAria}
            minLabel="0.10"
            maxLabel="1.00"
            disabled={greedy}
            stepper={{ decLabel: "Decrease Top-p", incLabel: "Increase Top-p" }}
          />
        </div>

        <div className="ll6-0-side">
          <LabSwitch
            id="ll6-greedy"
            label="Greedy"
            checked={greedy}
            onChange={setGreedy}
            offText="sampling"
            onText="greedy"
          />
          <button type="button" className="ll6-0-drip" onClick={drip} disabled={!canDrip}>
            <svg viewBox="0 0 18 24" className="ll6-0-dropicon" aria-hidden="true" focusable="false">
              <path
                d="M9 2 C 9 2, 16 11, 16 16 A 7 7 0 0 1 2 16 C 2 11, 9 2, 9 2 Z"
                fill="#bfe3c6"
                stroke="#2f5d8c"
                strokeWidth="1.7"
                strokeLinejoin="round"
              />
            </svg>
            <span>{canDrip ? "Drip" : "stream done — reset"}</span>
          </button>
          <span className="ll6-0-press">press Drip</span>
          <button type="button" className="ll6-0-reset" onClick={reset}>
            Reset
          </button>
        </div>

        <section className="ll6-0-check" aria-label="Check yourself: temperature drops to zero">
          <p className="ll6-0-check-prompt">{CHECK_PROMPT}</p>
          <div className="ll6-0-tiles" role="group" aria-label="Three mini tube racks">
            <button
              type="button"
              className={`ll6-0-tile${checkPick === 1 ? " is-picked" : ""}`}
              aria-pressed={checkPick === 1}
              aria-label="Flat rack: six equal tubes"
              onClick={() => pickCheck(1)}
            >
              <MiniRack kind={1} />
              <span className="ll6-0-tilecap">flat</span>
            </button>
            <button
              type="button"
              className={`ll6-0-tile${checkPick === 2 ? " is-picked" : ""}`}
              aria-pressed={checkPick === 2}
              aria-label="Leaning rack: six tubes stepping down from wide to narrow"
              onClick={() => pickCheck(2)}
            >
              <MiniRack kind={2} />
              <span className="ll6-0-tilecap">leaning</span>
            </button>
            <button
              type="button"
              className={`ll6-0-tile${checkPick === 3 ? " is-picked is-correct" : ""}`}
              aria-pressed={checkPick === 3}
              aria-label="One full tube labelled quiet, five empty tubes"
              onClick={() => pickCheck(3)}
            >
              <MiniRack kind={3} />
              <span className="ll6-0-tilecap">one full tube</span>
              {checkPick === 3 && <TickStamp className="ll6-0-tile-tick" />}
            </button>
          </div>
          <div className="ll6-0-checkfeedback">
            {checkPick === 3 && (
              <p className="ll6-0-reveal">
                <TickStamp className="ll6-0-reveal-tick" />
                <span>{CHECK_REVEAL}</span>
              </p>
            )}
            {checkPick === 1 && <p className="ll6-0-miss">{CHECK_NUDGE_1}</p>}
            {checkPick === 2 && <p className="ll6-0-miss">{CHECK_NUDGE_2}</p>}
          </div>
        </section>

        <aside className="ll6-0-strip" aria-label="Paper strip of drawn tokens">
          <div className="ll6-0-strip-head">paper strip · default_rng(0)</div>
          <ol className="ll6-0-strip-list" ref={stripRef}>
            {printed.map((entry, idx) => {
              const isLast = idx === printed.length - 1;
              return (
                <li
                  key={entry.n}
                  className={`ll6-0-strip-line${isLast ? " is-last" : ""}`}
                  aria-current={isLast ? "true" : undefined}
                >
                  <span className="ll6-0-strip-a">{`#${entry.n}  u ${entry.u.toFixed(4)}`}</span>
                  <span className="ll6-0-strip-b">
                    {`  →  "${CANONICAL.tokens[entry.tokenIndex]}"  ${(entry.pctAtDraw * 100).toFixed(1)}%`}
                  </span>
                </li>
              );
            })}
          </ol>
        </aside>
      </div>

      <p className="ll6-body ll6-0-bridge">
        One drop drawn; feed it back and repeat. Next: why each repeat need not re-read the past.
      </p>

      <section className="ll6-code" aria-label="Python: sampling with temperature, top-k, top-p and a seeded draw">
        <CodeBlock label="sampling.py" code={SAMPLING_CODE} output={SAMPLING_OUT} highlightLines={[9, 11]} />
        <ul className="ll6-points">
          <li>
            <Py>order = order[:np.searchsorted(np.cumsum(p[order]), top_p - 1e-12) + 1]</Py> — top-p keeps
            the smallest ranked prefix whose odds reach <Py>top_p</Py>, always keeping the crossing tube
            (at T = 0.7, p = 0.90 the cumsums are 0.5266, 0.7844, 0.9106, so tubes 0–2 survive).
          </li>
          <li>
            <Py>i = int(np.searchsorted(np.cumsum(q), rng.random()))</Py> — one uniform number from{" "}
            <Py>default_rng(0)</Py> (u = 0.6370) walked along the renormalized odds; both calls use a fresh{" "}
            <Py>default_rng(0)</Py> so each starts at u = 0.6370. <Py>np.argmax(logits)</Py> = 0 is greedy (
            {quoteToken("quiet")}), identical to T → 0 or top-k 1. The UI clamps T to 0.1 when not greedy;
            the T = 0 case is the explicit one-hot branch.
          </li>
        </ul>
      </section>

      <div className="ll6-sr-only" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </div>
    </div>
  );
}
