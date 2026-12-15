import { useCallback, useRef, useState, type CSSProperties } from "react";
import "./book.css";
import { fmtFixed, fmtTrim } from "./data";
import {
  CHECK_ROWS,
  LN_DIVIDE_RANGE,
  LN_RAW,
  LN_SUBTRACT_RANGE,
  formatRow,
  normaliseRow,
} from "./norm";
import { MintStamp, ToolButton } from "./parts";

const INITIAL_STATUS =
  "Subtract with the bed until the mean reads 0. Divide with the gauge until the spread reads 1.";

const CHECK_CORRECT =
  "Mean 0, spread 1. A is flat (mean 2, spread 0); C sits at mean 0.5, spread 0.5.";
const CHECK_NUDGES: Record<string, string> = {
  A: "Every sort is the same height. No mean to fix, but no spread either.",
  C: "Close: the numbers sit half a step off zero and half as narrow as they should be.",
};

const RAW_STR = formatRow(LN_RAW);

function roundStep(v: number, min: number, max: number): number {
  const r = Math.round(v * 4) / 4;
  return Math.max(min, Math.min(max, r));
}

function polar(cx: number, cy: number, r: number, deg: number): [number, number] {
  const a = (deg * Math.PI) / 180;
  return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
}

export default function Ch1() {
  const [subtract, setSubtract] = useState(0);
  const [divide, setDivide] = useState(1);
  const [status, setStatus] = useState(INITIAL_STATUS);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [wrongN, setWrongN] = useState(0);
  const flags = useRef({ meanOnly: false, spreadOnly: false, hit: false });

  const norm = normaliseRow(LN_RAW, subtract, divide);

  const apply = useCallback((nextSub: number, nextDiv: number) => {
    const ns = roundStep(nextSub, LN_SUBTRACT_RANGE.min, LN_SUBTRACT_RANGE.max);
    const nd = roundStep(nextDiv, LN_DIVIDE_RANGE.min, LN_DIVIDE_RANGE.max);
    const next = normaliseRow(LN_RAW, ns, nd);
    const prev = flags.current;
    const meanOnly = next.meanHit && !next.spreadHit;
    const spreadOnly = next.spreadHit && !next.meanHit;
    let milestone = "";
    if (next.hit && !prev.hit) {
      milestone = "Squared: mean 0, spread 1. The press can read this card now.";
    } else if (meanOnly && !prev.meanOnly) {
      milestone = "Centred. Now divide until the spread reads 1.";
    } else if (spreadOnly && !prev.spreadOnly) {
      milestone = "Spread is 1. Now subtract until the mean reads 0.";
    }
    flags.current = { meanOnly, spreadOnly, hit: next.hit };
    if (milestone) setStatus(milestone);
    else if (prev.hit && !next.hit) setStatus("");
    setSubtract(ns);
    setDivide(nd);
  }, []);

  const refit = () => {
    flags.current = { meanOnly: false, spreadOnly: false, hit: false };
    setSubtract(0);
    setDivide(1);
    setStatus(INITIAL_STATUS);
  };

  const tryRow = (id: string) => {
    if (solved) return;
    if (id === "B") {
      setSolved(true);
      setFeedback(CHECK_CORRECT);
    } else {
      setWrongN((n) => n + 1);
      setFeedback(CHECK_NUDGES[id]);
    }
  };

  const scaledStr = formatRow(norm.scaled);
  const centredStr = formatRow(norm.centred);

  // Chart geometry: gauge window −2..+2 around a centre zero line; max bar = 42% of plot height.
  const maxPct = 42;
  const meanClamped = Math.max(-2, Math.min(2, norm.mean));
  const meanTop = 50 - (meanClamped / 2) * maxPct;

  // Dial geometry
  const spreadT = Math.max(0, Math.min(1, norm.spread / 3));
  const needleDeg = 150 + spreadT * 240;
  const [nx, ny] = polar(60, 62, 36, needleDeg);
  const ticks = [0, 0.5, 1, 1.5, 2, 2.5, 3];
  const targetDeg = 150 + (1 / 3) * 240;
  const [tx1, ty1] = polar(60, 62, 42, targetDeg);
  const [tx2, ty2] = polar(60, 62, 52, targetDeg);

  const barStyle = (v: number): CSSProperties => {
    const c = Math.max(-2, Math.min(2, v));
    const h = Math.max(1.5, (Math.abs(c) / 2) * maxPct);
    return c >= 0 ? { height: `${h}%`, bottom: "50%" } : { height: `${h}%`, top: "50%" };
  };

  return (
    <div className={`b3-ch b3-ln${norm.hit ? " is-hit" : ""}`}>
      <p className="b3-hand b3-ln-hand">Mean to zero. Spread to one.</p>

      <div className="b3-ln-bench">
        {/* Taped ledger strip */}
        <div className="b3-ln-ledger" aria-label="Live ledger strip">
          <span className="b3-tape b3-ln-tape" aria-hidden="true" />
          <div className="b3-ln-lrow">
            <span className="b3-ln-llabel">raw</span>
            <span className="b3-ln-lvals">
              {RAW_STR.map((v, i) => (
                <span key={i}>{v}</span>
              ))}
            </span>
          </div>
          <div className="b3-ln-lrow">
            <span className="b3-ln-llabel">centred</span>
            <span className="b3-ln-lvals">
              {centredStr.map((v, i) => (
                <span key={i}>{v}</span>
              ))}
            </span>
          </div>
          <div className={`b3-ln-lrow b3-ln-lrow--scaled${norm.hit ? " is-boxed" : ""}`}>
            <span className="b3-ln-llabel">scaled</span>
            <span className="b3-ln-lvals">
              {scaledStr.map((v, i) => (
                <span key={i}>{v}</span>
              ))}
            </span>
          </div>
        </div>

        {/* Composing stick: sorts + BED dial */}
        <div className="b3-ln-stick">
          <div className="b3-ln-stickhead">
            <span className="b3-ln-cardname">
              <span className="b3-tokcard-corner">5</span> spine
            </span>
            <span className="b3-ln-sticknote">each card washed alone — neighbours not consulted</span>
            {norm.hit && <MintStamp className="b3-ln-stamp">squared</MintStamp>}
          </div>

          <div className="b3-ln-chart">
            <div className="b3-ln-plot">
              <span className="b3-ln-zero" aria-hidden="true" />
              <span
                className="b3-ln-meanline"
                style={{ top: `${meanTop}%` }}
                aria-hidden="true"
              >
                <span className="b3-ln-flag">mean {fmtTrim(norm.mean)}</span>
              </span>
              <div
                className="b3-ln-sorts"
                role="img"
                aria-label={`spine 5's scaled row: ${scaledStr.join(", ")}`}
              >
                {norm.scaled.map((v, i) => (
                  <div key={i} className="b3-ln-sortcol">
                    <span
                      className={`b3-ln-bar${v < 0 ? " is-neg" : ""}`}
                      style={barStyle(v)}
                    />
                  </div>
                ))}
              </div>
            </div>
            <div className="b3-ln-gaugeblock" aria-hidden="true">
              <span style={{ top: "8%" }}>+2</span>
              <span style={{ top: "29%" }}>+1</span>
              <span style={{ top: "50%" }}>0</span>
              <span style={{ top: "71%" }}>−1</span>
              <span style={{ top: "92%" }}>−2</span>
            </div>
            <div className="b3-ln-vallabels" aria-hidden="true">
              {scaledStr.map((v, i) => (
                <span key={i}>{v}</span>
              ))}
            </div>
            <div className="b3-ln-gaugefoot" aria-hidden="true">
              gauge
            </div>
          </div>

          <div className="b3-ln-dial b3-ln-dial--bed">
            <div className="b3-ln-dialhead">
              <label htmlFor="b3-ln-bed" className="b3-ln-dialname">
                BED · subtract
              </label>
              <span className="b3-ln-window" aria-hidden="true">
                − {fmtFixed(subtract, 2)}
              </span>
            </div>
            <div className="b3-ln-dialctrl">
              <button
                type="button"
                className="b3-ln-step"
                aria-label="Subtract less, minus 0.25"
                onClick={() => apply(subtract - 0.25, divide)}
              >
                −
              </button>
              <input
                id="b3-ln-bed"
                type="range"
                className="b3-ln-range"
                min={LN_SUBTRACT_RANGE.min}
                max={LN_SUBTRACT_RANGE.max}
                step={LN_SUBTRACT_RANGE.step}
                value={subtract}
                aria-label="Bed: subtract from every number"
                aria-valuetext={`subtract ${fmtTrim(subtract)} of 14`}
                aria-describedby="b3-ln-readouts"
                onChange={(e) => apply(Number(e.target.value), divide)}
              />
              <button
                type="button"
                className="b3-ln-step"
                aria-label="Subtract more, plus 0.25"
                onClick={() => apply(subtract + 0.25, divide)}
              >
                +
              </button>
            </div>
          </div>
        </div>

        {/* Gauge side: needle dial, readouts, GAUGE dial */}
        <div className="b3-ln-side">
          <div className="b3-ln-dialwrap">
            <svg
              className={`b3-ln-needle${norm.spreadHit ? " is-ok" : ""}`}
              viewBox="0 0 120 124"
              role="img"
              aria-label={`Spread dial reading ${fmtFixed(norm.spread, 2)}, target 1.00`}
            >
              <circle cx="60" cy="62" r="54" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
              <circle cx="60" cy="62" r="50" fill="none" stroke="#C9973F" strokeWidth="3.5" />
              {ticks.map((t) => {
                const deg = 150 + (t / 3) * 240;
                const [x1, y1] = polar(60, 62, 43, deg);
                const [x2, y2] = polar(60, 62, 49, deg);
                return (
                  <line
                    key={t}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke="#23201C"
                    strokeWidth={t % 1 === 0 ? 1.9 : 1.1}
                    strokeLinecap="round"
                  />
                );
              })}
              <line
                x1={tx1}
                y1={ty1}
                x2={tx2}
                y2={ty2}
                className="b3-ln-notch"
                stroke="#4E8F60"
                strokeWidth="4.5"
                strokeLinecap="round"
              />
              <circle cx={tx2} cy={ty2} r="5" className="b3-ln-notch-dot" />
              <line
                x1="60"
                y1="62"
                x2={nx}
                y2={ny}
                stroke="#C8462F"
                strokeWidth="3"
                strokeLinecap="round"
                className="b3-ln-needleline"
              />
              <circle cx="60" cy="62" r="5.5" fill="#C9973F" stroke="#23201C" strokeWidth="1.8" />
              <text x="60" y="88" textAnchor="middle" className="b3-ln-dialtext">
                spread (std)
              </text>
              <text x={tx2 + 2} y={ty2 - 8} textAnchor="middle" className="b3-ln-dialtarget">
                1.00
              </text>
            </svg>
          </div>

          <dl className="b3-ln-readouts" id="b3-ln-readouts">
            <div className="b3-ln-readout">
              <dt>mean</dt>
              <dd>
                <span className="b3-ln-readval">{fmtFixed(norm.mean, 2)}</span>
                <span className="b3-ln-arrow" aria-hidden="true">
                  →
                </span>
                <span className="b3-ln-target">target 0</span>
                <span
                  className={`b3-ln-tickbox${norm.meanHit ? " is-in" : ""}`}
                  aria-hidden="true"
                >
                  {norm.meanHit ? "✓" : ""}
                </span>
                <span className="b3-sr">{norm.meanHit ? "within target" : "not at target yet"}</span>
              </dd>
            </div>
            <div className="b3-ln-readout">
              <dt>spread</dt>
              <dd>
                <span className="b3-ln-readval">{fmtFixed(norm.spread, 2)}</span>
                <span className="b3-ln-arrow" aria-hidden="true">
                  →
                </span>
                <span className="b3-ln-target">target 1</span>
                <span
                  className={`b3-ln-tickbox${norm.spreadHit ? " is-in" : ""}`}
                  aria-hidden="true"
                >
                  {norm.spreadHit ? "✓" : ""}
                </span>
                <span className="b3-sr">{norm.spreadHit ? "within target" : "not at target yet"}</span>
              </dd>
            </div>
          </dl>

          <div className="b3-ln-dial b3-ln-dial--gauge">
            <div className="b3-ln-dialhead">
              <label htmlFor="b3-ln-divide" className="b3-ln-dialname">
                GAUGE · divide by
              </label>
              <span className="b3-ln-window" aria-hidden="true">
                ÷ {fmtFixed(divide, 2)}
              </span>
            </div>
            <div className="b3-ln-dialctrl">
              <button
                type="button"
                className="b3-ln-step"
                aria-label="Divide by less, minus 0.25"
                onClick={() => apply(subtract, divide - 0.25)}
              >
                −
              </button>
              <input
                id="b3-ln-divide"
                type="range"
                className="b3-ln-range"
                min={LN_DIVIDE_RANGE.min}
                max={LN_DIVIDE_RANGE.max}
                step={LN_DIVIDE_RANGE.step}
                value={divide}
                aria-label="Gauge: divide every number by"
                aria-valuetext={`divide by ${fmtTrim(divide)}`}
                aria-describedby="b3-ln-readouts"
                onChange={(e) => apply(subtract, Number(e.target.value))}
              />
              <button
                type="button"
                className="b3-ln-step"
                aria-label="Divide by more, plus 0.25"
                onClick={() => apply(subtract, divide + 0.25)}
              >
                +
              </button>
            </div>
          </div>

          <div className="b3-ln-tools">
            <ToolButton onClick={refit}>Refit</ToolButton>
            <span className="b3-ln-toolnote">targets: mean 0 · spread 1</span>
          </div>
        </div>

        {/* Bench inspection ticket */}
        <div className="b3-ln-ticket">
          <span className="b3-tape b3-ln-ticket-tape" aria-hidden="true" />
          <p className="b3-ln-ticket-prompt">Which row is ready for the heavy rollers? Tap it.</p>
          <div className="b3-ln-rows">
            {CHECK_ROWS.map((row) => (
              <div key={row.id} className="b3-ln-checkrow">
                <button
                  type="button"
                  className={`b3-ln-rowbtn${solved && row.id === "B" ? " is-passed" : ""}`}
                  onClick={() => tryRow(row.id)}
                  aria-label={`Row ${row.id}: ${row.values.map(fmtTrim).join(", ")}`}
                >
                  <span className="b3-ln-rowid">{row.label}</span>
                  <span className="b3-ln-rowvals">
                    {row.values.map((v, i) => (
                      <span key={i}>{fmtTrim(v)}</span>
                    ))}
                  </span>
                </button>
                {solved && row.id === "B" && (
                  <span className="b3-ln-verdict" aria-hidden="true">
                    mean 0 · spread 1
                  </span>
                )}
              </div>
            ))}
          </div>
          {solved && <MintStamp className="b3-ln-pass">passes</MintStamp>}
          <p className="b3-ln-feedback" aria-live="polite" aria-atomic="true">
            {feedback}
            {feedback && !solved ? (wrongN % 2 === 1 ? "\u200B" : "") : ""}
          </p>
        </div>

        {/* Notes + GPT-2 stamp */}
        <div className="b3-ln-notes">
          <p className="b3-ln-margin">each card washed alone — neighbours not consulted</p>
          <div className="b3-ln-gptstamp">
            <p className="b3-ln-gptmain">GPT-2: before attention, before MLP, once at the end</p>
            <p className="b3-ln-gptfoot">then × γ + β (learned)</p>
          </div>
          <p className="b3-ln-calc" aria-hidden="true">
            sum 48 ÷ 8 = mean 6 · variance 128 ÷ 8 = 16 · spread 4
          </p>
        </div>
      </div>

      <p className="b3-status b3-ln-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          A raw row can sit anywhere: mean 6, spread 4. The bed slides the whole row until its mean is 0. The
          gauge squeezes it until its spread is 1.
        </p>
        <p>
          Every card is squared on its own, so no card's numbers leak into another's. Learned scale and shift (γ,
          β), starting at 1 and 0, can stretch it back.
        </p>
      </div>

      <p className="b3-bridge">Squared rows roll into the top shelf, where attention binds earlier cards in.</p>
    </div>
  );
}
