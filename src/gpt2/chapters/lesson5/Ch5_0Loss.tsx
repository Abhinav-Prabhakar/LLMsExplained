import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py } from "../../kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  L5_LOGITS,
  L5_TOKENS,
  P_MAX,
  P_MIN,
  TICKS,
  activeTick,
  bandOf,
  fmtPct,
  impliedLogitText,
  needleAngle,
  roundP,
  scoop,
  snapTick,
  type EyebrowPose,
} from "./math";
import { LOSS_OUT, LOSS_PY } from "./snippets";
import "./lesson.css";

function Brows({ pose, className = "" }: { pose: EyebrowPose; className?: string }) {
  return (
    <svg className={`l5-brows ${className}`.trim()} viewBox="0 0 160 44" aria-hidden="true" focusable="false">
      <g className={`l5-brow${pose === "flat" ? " is-on" : ""}`}>
        <path d="M24 27 Q44 23 68 26" />
        <path d="M92 26 Q116 23 136 27" />
      </g>
      <g className={`l5-brow${pose === "mild" ? " is-on" : ""}`}>
        <path d="M24 29 Q44 15 68 22" />
        <path d="M92 22 Q116 15 136 29" />
      </g>
      <g className={`l5-brow${pose === "high" ? " is-on" : ""}`}>
        <path d="M22 31 Q42 4 68 20" />
        <path d="M92 20 Q118 4 138 31" />
      </g>
      <g className={`l5-brow${pose === "hairline" ? " is-on" : ""}`}>
        <path d="M20 33 Q38 -3 68 13" />
        <path d="M92 13 Q122 -3 140 33" />
      </g>
    </svg>
  );
}

const DIAL_TICKS = Array.from({ length: 8 }, (_, i) => {
  const a = (-70 + (140 / 7) * i) * (Math.PI / 180);
  const r = 80;
  const inner = 71;
  const label = 94;
  return {
    i,
    x1: 100 + Math.sin(a) * inner,
    y1: 108 - Math.cos(a) * inner,
    x2: 100 + Math.sin(a) * r,
    y2: 108 - Math.cos(a) * r,
    lx: 100 + Math.sin(a) * label,
    ly: 108 - Math.cos(a) * label,
  };
});

function SurpriseDial({ angle, pose, loss, swinging }: { angle: number; pose: EyebrowPose; loss: number; swinging: boolean }) {
  return (
    <div className="l5-dial">
      <p className="l5-gauge-title">surprise-o-meter</p>
      <Brows pose={pose} className="l5-brows-dial" />
      <svg
        className="l5-dial-svg"
        viewBox="0 0 200 132"
        role="img"
        aria-label={`Surprise-o-meter: loss ${loss.toFixed(3)} on a scale from 0 to 7.`}
      >
        <path className="l5-dial-arc" d="M 24.82 80.64 A 80 80 0 0 1 175.18 80.64" />
        {DIAL_TICKS.map((t) => (
          <g key={t.i}>
            <line className="l5-dial-tick" x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} />
            <text className="l5-dial-num" x={t.lx} y={t.ly + 4} textAnchor="middle">
              {t.i}
            </text>
          </g>
        ))}
        <g
          className={`l5-needle${swinging ? " is-swinging" : ""}`}
          style={{ transform: `rotate(${angle}deg)`, transformOrigin: "100px 108px", transformBox: "view-box" }}
        >
          <line x1="100" y1="108" x2="100" y2="38" />
          <polygon points="100,30 95,42 105,42" />
        </g>
        <circle className="l5-dial-hub" cx="100" cy="108" r="6" />
        <text className="l5-dial-loss" x="100" y="126" textAnchor="middle">
          loss
        </text>
      </svg>
    </div>
  );
}

function ThermoMeter({ loss, pose }: { loss: number; pose: EyebrowPose }) {
  const share = Math.min(100, (loss / 7) * 100);
  return (
    <div className="l5-thermo" role="img" aria-label={`Surprise-o-meter: loss ${loss.toFixed(3)} on a scale from 0 to 7.`}>
      <Brows pose={pose} className="l5-brows-thermo" />
      <div className="l5-thermo-body">
        <div className="l5-thermo-track">
          <span className="l5-thermo-fill" style={{ width: `${share}%` }} />
          <span className="l5-thermo-needle" style={{ left: `${share}%` }} />
        </div>
        <div className="l5-thermo-ticks" aria-hidden="true">
          {Array.from({ length: 8 }, (_, i) => (
            <span key={i} style={{ left: `${(i / 7) * 100}%` }}>
              {i}
            </span>
          ))}
        </div>
      </div>
      <span className="l5-thermo-loss">loss</span>
    </div>
  );
}

export default function Ch5_0Loss() {
  const reduced = usePrefersReducedMotion();
  const [pMat, setPMat] = useState(0.4281);
  const [pairPick, setPairPick] = useState<"a" | "b" | null>(null);
  const [dragging, setDragging] = useState(false);
  const [booted, setBooted] = useState(reduced);
  const [swinging, setSwinging] = useState(false);
  const [liveText, setLiveText] = useState("");

  const frameRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ pointerId: number; grabOffset: number } | null>(null);

  const s = scoop(pMat);
  const band = bandOf(pMat);
  const angle = needleAngle(s.loss);
  const nearTick = activeTick(pMat);
  const valueText = `share ${pMat.toFixed(3)} — loss ${s.loss.toFixed(3)}`;

  // First-view needle swing (skipped when motion is reduced).
  useEffect(() => {
    if (reduced) {
      setBooted(true);
      setSwinging(false);
      return;
    }
    setBooted(false);
    setSwinging(true);
    const raf = window.requestAnimationFrame(() => setBooted(true));
    const timer = window.setTimeout(() => setSwinging(false), 540);
    return () => {
      window.cancelAnimationFrame(raf);
      window.clearTimeout(timer);
    };
  }, [reduced]);

  // Throttled polite announcement on drag end / key press.
  useEffect(() => {
    const id = window.setTimeout(() => {
      setLiveText(`p of mat ${pMat.toFixed(3)}, loss ${s.loss.toFixed(3)}, perplexity ${s.ppl.toFixed(2)}`);
    }, 180);
    return () => window.clearTimeout(id);
  }, [pMat, s.loss, s.ppl]);

  const onKeyAdjust = useCallback(
    (e: KeyboardEvent<HTMLElement>) => {
      const jump = e.shiftKey ? 0.01 : 0.001;
      let next: number | null = null;
      switch (e.key) {
        case "ArrowLeft":
        case "ArrowDown":
          next = pMat - jump;
          break;
        case "ArrowRight":
        case "ArrowUp":
          next = pMat + jump;
          break;
        case "PageDown":
          next = pMat - 0.05;
          break;
        case "PageUp":
          next = pMat + 0.05;
          break;
        case "Home":
          next = P_MIN;
          break;
        case "End":
          next = P_MAX;
          break;
        default:
          return;
      }
      e.preventDefault();
      setPMat(roundP(next));
    },
    [pMat]
  );

  const onWeightDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const frame = frameRef.current;
    if (!frame) return;
    const rect = frame.getBoundingClientRect();
    const anchorY = rect.bottom - pMat * rect.height;
    dragRef.current = { pointerId: e.pointerId, grabOffset: e.clientY - anchorY };
    e.currentTarget.setPointerCapture(e.pointerId);
    e.currentTarget.focus({ preventScroll: true });
    setDragging(true);
  };

  const onWeightMove = (e: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    const frame = frameRef.current;
    if (!drag || drag.pointerId !== e.pointerId || !frame) return;
    const rect = frame.getBoundingClientRect();
    const anchorY = e.clientY - drag.grabOffset;
    setPMat(roundP((rect.bottom - anchorY) / rect.height));
  };

  const onWeightUp = (e: PointerEvent<HTMLDivElement>, snap: boolean) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    setDragging(false);
    if (snap) setPMat((cur) => snapTick(cur));
  };

  const showStamps = pairPick !== null;
  const pickA = pairPick === "a";

  return (
    <div className="l5-scene l5-loss">
      <div className="l5-prompt-strip">
        <span>the cat sat on </span>
        <br className="l5-br-sm" />
        <span>the ___</span>
      </div>

      <div className="l5-top">
        <div className="l5-rack-wrap">
          <div className="l5-rack">
            {L5_TOKENS.map((tok, i) => {
              const isMat = i === 0;
              const p = s.probs[i];
              const logitTag = isMat
                ? `implied logit ${impliedLogitText(s.impliedLogit)}`
                : `logit ${L5_LOGITS[i].toFixed(2)}`;
              return (
                <div key={tok} className={`l5-col${isMat ? " is-mat" : ""}`}>
                  <div className="l5-col-head">
                    {isMat && (
                      <span className="l5-ribbon">
                        correct <span aria-hidden="true">✓</span>
                      </span>
                    )}
                    <span className="l5-tok">{`"${tok}"`}</span>
                  </div>
                  <div className="l5-frame" ref={isMat ? frameRef : undefined}>
                    <span className="l5-frame-line" aria-hidden="true" />
                    <span
                      className={`l5-bar ${isMat ? "l5-bar-mat" : "l5-bar-other"}`}
                      style={{ height: `${p * 100}%` }}
                      aria-hidden="true"
                    />
                    {!isMat && pMat >= 1 - 1e-9 && <span className="l5-bare-tick" aria-hidden="true" />}
                    {isMat && (
                      <div
                        className={`l5-weight${dragging ? " is-dragging" : ""}`}
                        role="slider"
                        tabIndex={0}
                        aria-label='brass weight — share of probability given to " mat"'
                        aria-valuemin={P_MIN}
                        aria-valuemax={P_MAX}
                        aria-valuenow={pMat}
                        aria-valuetext={valueText}
                        style={{ bottom: `${pMat * 100}%` }}
                        onPointerDown={onWeightDown}
                        onPointerMove={onWeightMove}
                        onPointerUp={(e) => onWeightUp(e, true)}
                        onPointerCancel={(e) => onWeightUp(e, false)}
                        onKeyDown={onKeyAdjust}
                      >
                        <svg viewBox="0 0 36 24" aria-hidden="true" focusable="false">
                          <rect x="2" y="3" width="32" height="18" rx="4" />
                          <path d="M8 7v10M12 7v10M24 7v10M28 7v10" />
                          <path d="M16 10l2-2 2 2M16 14l2 2 2-2" />
                        </svg>
                      </div>
                    )}
                  </div>
                  <div className="l5-pct">{fmtPct(p)}</div>
                  <div className={`l5-logit${isMat ? " is-mat" : ""}`}>{logitTag}</div>
                </div>
              );
            })}
          </div>
          <div className="l5-drag-note">
            <svg className="l5-drag-arrow" viewBox="0 0 54 30" aria-hidden="true" focusable="false">
              <path d="M4 24 C 8 8, 28 2, 48 10" />
              <path d="M39 3 L49 10 L39 18" />
            </svg>
            <span>drag to move probability onto " mat"</span>
          </div>
        </div>

        <div className="l5-gauge-col">
          <SurpriseDial angle={booted ? angle : -70} pose={band.pose} loss={s.loss} swinging={swinging} />
          <ThermoMeter loss={s.loss} pose={band.pose} />
          <div className="l5-receipt-wrap">
            <svg className="l5-gauge-arrow" viewBox="0 0 34 34" aria-hidden="true" focusable="false">
              <path d="M6 4 C 22 3, 31 12, 23 28" />
              <path d="M17 23 L23 29 L28 21" />
            </svg>
            <div className="l5-receipt">
              <div className="l5-receipt-line">p(" mat") = {pMat.toFixed(3)}</div>
              <div className="l5-receipt-line l5-receipt-loss">loss = -ln p = {s.loss.toFixed(3)}</div>
              <div className="l5-receipt-line">perplexity = e^loss = {s.ppl.toFixed(2)}</div>
              <div className="l5-receipt-line l5-receipt-logit">
                implied logit for " mat" = {impliedLogitText(s.impliedLogit)}
              </div>
            </div>
          </div>
          <p className="l5-gauge-caption">{band.caption}</p>
        </div>

        <div className="l5-formula">
          <p className="l5-formula-line">
            <svg className="l5-formula-arrow" viewBox="0 0 16 18" aria-hidden="true" focusable="false">
              <path d="M8 16V3M3 8l5-5 5 5" />
            </svg>
            <span>softmax: p = e^z / Σ e^z · the six shares add to 1</span>
          </p>
          <p className="l5-formula-line">
            loss = -ln p(<span className="l5-hl">correct</span>)
          </p>
        </div>
      </div>

      <div className="l5-ruler">
        <div className="l5-ruler-head">
          <label htmlFor="mat-share" className="l5-ruler-label">
            share of probability given to " mat"
          </label>
          <output htmlFor="mat-share" className="l5-ruler-value">
            p = {pMat.toFixed(3)}
          </output>
        </div>
        <div className="l5-ruler-track">
          <input
            id="mat-share"
            className="l5-range"
            type="range"
            min={P_MIN}
            max={P_MAX}
            step={0.0001}
            value={pMat}
            aria-valuetext={valueText}
            onChange={(e) => setPMat(roundP(Number(e.target.value)))}
            onKeyDown={onKeyAdjust}
          />
        </div>
        <div className="l5-ruler-ends" aria-hidden="true">
          <span>0.001</span>
          <span>1.000</span>
        </div>
        <div className="l5-ticks" role="group" aria-label="Probability scoop ticks">
          {TICKS.map((t) => {
            const pressed = Math.abs(pMat - t.value) < 0.0006;
            return (
              <button
                key={t.id}
                type="button"
                className={`l5-tick${pressed ? " is-on" : ""}`}
                aria-pressed={pressed}
                onClick={() => setPMat(t.value)}
              >
                <span className="l5-tick-long">{t.long}</span>
                <span className="l5-tick-short">{t.short}</span>
              </button>
            );
          })}
        </div>
        <p className="l5-pin-note">{nearTick ? nearTick.note : ""}</p>
      </div>

      <section className="l5-pair" aria-label="Check yourself">
        <p className="l5-pair-prompt">Which slip carries the lower loss?</p>
        <div className="l5-slips">
          <button
            type="button"
            className={`l5-slip l5-slip-a${pickA ? " is-right" : ""}`}
            aria-label="Slip A: gave mat 80 percent"
            aria-pressed={pickA}
            onClick={() => setPairPick("a")}
          >
            <span className="l5-slip-head">Slip A</span>
            <span className="l5-slip-prompt">the cat sat on the ___</span>
            <span className="l5-mini" aria-hidden="true">
              <span className="l5-mini-bar">
                <span className="l5-mini-fill l5-mini-mat" style={{ height: "80%" }} />
              </span>
              <span className="l5-mini-bar">
                <span className="l5-mini-fill l5-mini-rest" style={{ height: "20%" }} />
              </span>
            </span>
            <span className="l5-mini-labels" aria-hidden="true">
              <span>" mat"</span>
              <span>rest</span>
            </span>
            <span className="l5-slip-read">p(" mat") = 0.80 · rest 0.20</span>
            {pickA && (
              <svg className="l5-slip-swoosh" viewBox="0 0 100 9" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <path d="M2 6 Q28 1 55 4 T98 3" />
              </svg>
            )}
            {showStamps && <span className="l5-stamp l5-stamp-a">loss -ln(0.80) = 0.223</span>}
          </button>

          <button
            type="button"
            className="l5-slip l5-slip-b"
            aria-label="Slip B: gave mat 15 percent"
            aria-pressed={pairPick === "b"}
            onClick={() => setPairPick("b")}
          >
            <span className="l5-slip-head">Slip B</span>
            <span className="l5-slip-prompt">the cat sat on the ___</span>
            <span className="l5-mini" aria-hidden="true">
              <span className="l5-mini-bar">
                <span className="l5-mini-fill l5-mini-mat" style={{ height: "15%" }} />
              </span>
              <span className="l5-mini-bar">
                <span className="l5-mini-fill l5-mini-rest" style={{ height: "85%" }} />
              </span>
            </span>
            <span className="l5-mini-labels" aria-hidden="true">
              <span>" mat"</span>
              <span>rest</span>
            </span>
            <span className="l5-slip-read">p(" mat") = 0.15 · rest 0.85</span>
            {showStamps && <span className="l5-stamp l5-stamp-b">loss -ln(0.15) = 1.897</span>}
          </button>
        </div>
        <div className="l5-pair-fb" aria-live="polite">
          {pairPick && (
            <p className={`l5-feedback ${pickA ? "g-feedback-good" : "g-feedback-nudge"}`}>
              {pickA
                ? "Right. 80% on the truth costs only 0.223 of surprise. Slip B's 15% costs 1.897."
                : 'Look only at " mat"\'s share: 15% means -ln(0.15) = 1.897, far more surprise than 80% (0.223).'}
            </p>
          )}
          {pairPick && (
            <p className="l5-pair-reveal">Same right answer, same prompt. Only the share given to " mat" changed.</p>
          )}
        </div>
      </section>

      <div className="l5-sr" aria-live="polite" aria-atomic="true">
        {liveText}
      </div>

      <div className="l5-prose">
        <p>The last row holds six raw scores, called logits. Softmax turns them into shares: exponentiate each, then divide by the total.</p>
        <p>
          Now look only at the right answer, <Py>" mat"</Py>. Surprise is <Py>-log p</Py>: certain on the truth scores 0; a sliver
          scores huge. Perplexity, <Py>e^loss</Py>, is that surprise without the logarithm — 2.34 here.
        </p>
        <p>
          Drag probability onto <Py>" mat"</Py> and watch the gauge. Loss isn't a scold for wrongness — it measures how surprised the
          truth made the model.
        </p>
      </div>

      <CodeBlock code={LOSS_PY} label="loss.py" output={LOSS_OUT} className="l5-code" />
      <p className="l5-bridge">One number per guess. Next: how it reaches every weight.</p>
    </div>
  );
}
