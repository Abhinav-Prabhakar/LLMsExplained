import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, MintTick, RoundStamp } from "./parts";
import { clamp, fmtNum } from "./toy";
import { RESULT_STAMPS, STRIDES, TRACES, type StrideId } from "./valley";
import "./book.css";

const VG = { W: 600, H: 200, padL: 34, padR: 14, top: 8, baseY: 184, lossMax: 9.2 };
const vx = (w: number) => VG.padL + ((w + 6) / 19) * (VG.W - VG.padL - VG.padR);
const vyRaw = (loss: number) => VG.baseY - (loss / VG.lossMax) * (VG.baseY - VG.top);
const pctX = (w: number) => `${(vx(w) / VG.W) * 100}%`;
const pctYRaw = (loss: number) => `${(vyRaw(loss) / VG.H) * 100}%`;

const CURVE = TRACES.stroll.length
  ? (() => {
      let d = "";
      for (let i = 0; i <= 90; i++) {
        const w = -6 + (19 * i) / 90;
        const loss = 0.5 * (w - 4) ** 2;
        d += `${i === 0 ? "M" : "L"}${vx(w).toFixed(2)} ${vyRaw(loss).toFixed(2)}`;
      }
      return d;
    })()
  : "";
const AREA = `${CURVE} L${vx(13).toFixed(2)} ${VG.baseY} L${vx(-6).toFixed(2)} ${VG.baseY} Z`;

const W_TICKS = [0, 2, 4, 6, 8] as const;
const LOSS_TICKS = [0, 2, 4, 8] as const;

const CHECK_PROMPT = "From w = 1, you take one Leap (stride 2.1). Where do you land?";
const CHECK_REVEAL =
  "Leap: stride 2.1 × slope 3.0 = 6.3 to the right. 1 + 6.3 = 7.3 — up the far wall (loss 5.45, worse than 4.50).";
const NUDGE_FLOOR =
  "4.0 is the floor, but the bead doesn't aim at the floor — it steps by stride × slope. Slope at w = 1 is −3, so the step is 2.1 × 3 = 6.3.";
const NUDGE_NEAR =
  "You moved right but not far enough: the stride multiplies the whole slope, 2.1 × 3 = 6.3, so from w = 1 you land at 1 + 6.3 = 7.3.";
const STUBS = [
  { id: "3.7", label: "w = 3.7" },
  { id: "4.0", label: "w = 4.0" },
  { id: "7.3", label: "w = 7.3" },
] as const;

function BootMark({ index }: { index: number }) {
  const rotations = [-9, -3, 5, 14];
  const scales = [0.72, 0.86, 1.02, 1.25];
  return (
    <svg
      className="b4-c4-bootsvg"
      viewBox="0 0 40 46"
      aria-hidden="true"
      focusable="false"
      style={{
        transform: `rotate(${rotations[index]}deg) scale(${scales[index]})`,
      }}
    >
      {index === 3 ? (
        <g stroke="#c8462f" strokeWidth="1.5" strokeLinecap="round" opacity="0.75">
          <line x1="3" y1="16" x2="0.5" y2="13" />
          <line x1="2" y1="21" x2="-1.5" y2="20" />
          <line x1="3" y1="26" x2="0" y2="27.5" />
        </g>
      ) : null}
      <path
        d="M20 3 C25.5 3 28.5 7.5 28.5 14.5 L28.5 27 C28.5 31 25.5 33.5 21 33.5 C16.5 33.5 13 30.5 12 25.5 L10.5 18 C9.8 13 13.5 3 20 3 Z"
        fill="currentColor"
      />
      <path d="M16.5 37 C19 35.5 22.5 35.5 25 37 C26.5 39.5 25.5 43 22.5 44 C19.5 45 16 43.5 15 41 C14.3 39.3 15 37.8 16.5 37 Z" fill="currentColor" />
    </svg>
  );
}

export default function Ch4() {
  const reduced = usePrefersReducedMotion();
  const [strideId, setStrideId] = useState<StrideId>("stroll");
  const strideRef = useRef<StrideId>("stroll");
  const [step, setStep] = useState(0);
  const stepRef = useRef(0);
  const [hopping, setHopping] = useState(false);
  const [walking, setWalking] = useState(false);
  const walkingRef = useRef(false);
  const [live, setLive] = useState("Stroll, step 0.30. w 0.00, loss 8.00.");

  const [checkSolved, setCheckSolved] = useState(false);
  const [checkNudge, setCheckNudge] = useState("");
  const [wiggleStub, setWiggleStub] = useState<string | null>(null);

  const walkTimer = useRef<number | null>(null);
  const hopSettleTimer = useRef<number | null>(null);
  const wiggleTimer = useRef<number | null>(null);

  const clearTimers = () => {
    if (walkTimer.current !== null) {
      window.clearTimeout(walkTimer.current);
      walkTimer.current = null;
    }
    if (hopSettleTimer.current !== null) {
      window.clearTimeout(hopSettleTimer.current);
      hopSettleTimer.current = null;
    }
  };

  useEffect(
    () => () => {
      clearTimers();
      if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    },
    []
  );

  const stride = STRIDES.find((s) => s.id === strideId) ?? STRIDES[1];
  const trace = TRACES[strideId];
  const cur = trace[step];
  const currentOffstage = cur.w < -6 || cur.w > 13 || cur.loss > VG.lossMax;

  const setStepBoth = (n: number) => {
    stepRef.current = n;
    setStep(n);
  };

  const announceStep = (sid: StrideId, n: number) => {
    const st = TRACES[sid][n];
    const label = STRIDES.find((s) => s.id === sid)?.label ?? "";
    if (sid === "leap" && n === 1) {
      setLive("Step 1: w 8.40, loss 9.68 — higher than the start.");
    } else if (sid === "tiptoe" && n === 8) {
      setLive("Eight tiptoes: w 0.60, loss 5.79 — still on the wall.");
    } else {
      setLive(`Step ${n}, ${label}: w ${fmtNum(st.w, 2)}, loss ${st.loss.toFixed(2)}.`);
    }
  };

  const cancelMotion = () => {
    clearTimers();
    walkingRef.current = false;
    setWalking(false);
    setHopping(false);
  };

  const chooseStride = (id: StrideId) => {
    if (id === strideId) return;
    cancelMotion();
    strideRef.current = id;
    setStrideId(id);
    setStepBoth(0);
    const s = STRIDES.find((x) => x.id === id) ?? STRIDES[1];
    setLive(`${s.label}, step ${s.lr.toFixed(2)}. Fresh start at w 0. ${s.blurb}`);
  };

  const onStrideKey = (e: ReactKeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % STRIDES.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx - 1 + STRIDES.length) % STRIDES.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = STRIDES.length - 1;
    if (next === null) return;
    e.preventDefault();
    const nextId = STRIDES[next].id;
    chooseStride(nextId);
    const group = e.currentTarget.parentElement;
    group?.querySelectorAll<HTMLButtonElement>('[role="radio"]')[next]?.focus();
  };

  const oneStep = () => {
    if (walkingRef.current || stepRef.current >= 8) return;
    const next = stepRef.current + 1;
    if (reduced) {
      setStepBoth(next);
      announceStep(strideRef.current, next);
      return;
    }
    if (hopSettleTimer.current !== null) window.clearTimeout(hopSettleTimer.current);
    setHopping(true);
    setStepBoth(next);
    announceStep(strideRef.current, next);
    hopSettleTimer.current = window.setTimeout(() => {
      hopSettleTimer.current = null;
      if (!walkingRef.current) setHopping(false);
    }, strideRef.current === "leap" ? 270 : 255);
  };

  const walkEight = () => {
    if (walkingRef.current || stepRef.current >= 8) return;
    if (reduced) {
      setStepBoth(8);
      announceStep(strideRef.current, 8);
      return;
    }
    clearTimers();
    const sid = strideRef.current;
    walkingRef.current = true;
    setWalking(true);
    setHopping(true);
    const tick = () => {
      if (!walkingRef.current) return;
      const next = Math.min(8, stepRef.current + 1);
      setStepBoth(next);
      announceStep(sid, next);
      if (next >= 8) {
        walkingRef.current = false;
        walkTimer.current = window.setTimeout(() => {
          walkTimer.current = null;
          setWalking(false);
          setHopping(false);
        }, 185);
      } else {
        walkTimer.current = window.setTimeout(tick, 170);
      }
    };
    tick();
  };

  const resetWalk = () => {
    if (stepRef.current === 0 && !walkingRef.current) return;
    cancelMotion();
    setStepBoth(0);
    setLive(`${stride.label}, step ${stride.lr.toFixed(2)}. w 0.00, loss 8.00.`);
  };

  /* ----- geometry for trail, bead, edge tag ----- */

  const clampPoint = (w: number, loss: number) => {
    const x = clamp(vx(w), 16, VG.W - 16);
    const y = clamp(vyRaw(loss), 14, VG.baseY);
    const off = w < -6 || w > 13 || loss > VG.lossMax;
    return { x, y, off };
  };

  const startPoint = clampPoint(0, 8);
  const landings = trace.slice(1, step + 1).map((st, i) => ({
    step: i + 1,
    w: st.w,
    loss: st.loss,
    ...clampPoint(st.w, st.loss),
  }));
  const beadPoint = clampPoint(cur.w, cur.loss);

  const trailPoints = [startPoint, ...landings];
  const trailPath = trailPoints
    .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(" ");

  const offLandings = landings.filter((l) => l.off);
  const leapArcs =
    strideId === "leap" && offLandings.length > 1
      ? offLandings.slice(1).map((l, idx) => {
          const prev = offLandings[idx];
          const cx = (prev.x + l.x) / 2;
          const cy = Math.max(2, Math.min(prev.y, l.y) - 12);
          return {
            key: l.step,
            d: `M${prev.x.toFixed(1)} ${prev.y.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${l.x.toFixed(1)} ${l.y.toFixed(1)}`,
            ex: l.x,
            ey: l.y,
            dir: l.x >= prev.x ? 1 : -1,
          };
        })
      : [];

  const edgeTagLeft = clamp((beadPoint.x / VG.W) * 100, 27, 73);
  const showStamp = step === 8 || (strideId === "leap" && cur.loss > 8);
  const stampText = RESULT_STAMPS[strideId];

  const tapStub = (id: string) => {
    if (checkSolved) return;
    if (id === "7.3") {
      setCheckSolved(true);
      setCheckNudge("");
      setWiggleStub(null);
      setLive(CHECK_REVEAL);
      return;
    }
    const msg = id === "4.0" ? NUDGE_FLOOR : NUDGE_NEAR;
    setCheckNudge(msg);
    setLive(msg);
    setWiggleStub(id);
    if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    wiggleTimer.current = window.setTimeout(() => setWiggleStub(null), reduced ? 0 : 330);
  };

  const motionClass = hopping ? (walking ? " is-walking is-hopping" : " is-hopping") : "";

  return (
    <div className={`b4-root b4-ch4${motionClass}`}>
      <div className="b4-c4-stage">
        <div className="b4-c4-valleyarea">
          <div className="b4-c4-valley">
            <svg className="b4-c4-svg" viewBox="0 0 600 200" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <defs>
                <linearGradient id="b4c4-wash" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0" stopColor="#B4842C" stopOpacity="0.38" />
                  <stop offset="0.7" stopColor="#D9B15E" stopOpacity="0.22" />
                  <stop offset="1" stopColor="#D9B15E" stopOpacity="0.1" />
                </linearGradient>
                <pattern id="b4c4-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(-38)">
                  <line x1="0" y1="0" x2="0" y2="9" stroke="#B4842C" strokeWidth="1.05" opacity="0.5" />
                </pattern>
                <pattern id="b4c4-hatch-heavy" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-38)">
                  <line x1="0" y1="0" x2="0" y2="6" stroke="#8d6520" strokeWidth="1.25" opacity="0.6" />
                </pattern>
                <linearGradient id="b4c4-fade" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0" stopColor="#FBF7EE" stopOpacity="0" />
                  <stop offset="0.45" stopColor="#FBF7EE" stopOpacity="0.15" />
                  <stop offset="1" stopColor="#FBF7EE" stopOpacity="0.94" />
                </linearGradient>
                <clipPath id="b4c4-areaclip">
                  <path d={AREA} />
                </clipPath>
                <clipPath id="b4c4-plotclip">
                  <rect x="0" y="8" width="600" height="178" />
                </clipPath>
                <clipPath id="b4c4-topclip">
                  <rect x="0" y="8" width="600" height="92" />
                </clipPath>
              </defs>

              <g clipPath="url(#b4c4-plotclip)">
                <path d={AREA} fill="url(#b4c4-wash)" />
                <g clipPath="url(#b4c4-areaclip)">
                  <rect x="0" y="8" width="600" height="178" fill="url(#b4c4-hatch)" opacity="0.72" />
                  <g clipPath="url(#b4c4-topclip)">
                    <rect x="0" y="8" width="600" height="92" fill="url(#b4c4-hatch-heavy)" opacity="0.78" />
                  </g>
                  <rect x="0" y="8" width="600" height="178" fill="url(#b4c4-fade)" />
                </g>
                <path d={CURVE} fill="none" stroke="#8d6520" strokeWidth="2.8" strokeLinecap="round" />
              </g>

              <path d="M30 188 L30 14 M30 14 l-4 8 M30 14 l4 8" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
              <path d="M32 186 L592 186 M592 186 l-9 -4 M592 186 l-9 4" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />

              {strideId === "leap" && step > 0 ? (
                <g aria-hidden="true">
                  <g fill="rgba(251,247,238,0.85)" stroke="#6e675e" strokeWidth="1.3">
                    <circle cx="32" cy="36" r="7" />
                    <circle cx="41" cy="29" r="8.5" />
                    <circle cx="51" cy="35" r="6.5" />
                    <circle cx="568" cy="30" r="7" />
                    <circle cx="558" cy="24" r="8.5" />
                    <circle cx="549" cy="31" r="6" />
                  </g>
                  {leapArcs.map((a) => (
                    <g key={a.key}>
                      <path d={a.d} fill="none" stroke="#c8462f" strokeWidth="1.7" strokeDasharray="5 4" strokeLinecap="round" />
                      <path
                        d={`M${(a.ex - a.dir * 7).toFixed(1)} ${(a.ey - 4).toFixed(1)} L${a.ex.toFixed(1)} ${a.ey.toFixed(1)} L${(a.ex - a.dir * 7).toFixed(1)} ${(a.ey + 4).toFixed(1)}`}
                        fill="none"
                        stroke="#c8462f"
                        strokeWidth="1.7"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </g>
                  ))}
                </g>
              ) : null}

              {step > 0 ? (
                <path d={trailPath} fill="none" stroke="#23201c" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" opacity="0.6" />
              ) : null}

              {/* valley floor tick */}
              <line x1={vx(4)} y1={VG.baseY - 7} x2={vx(4)} y2={VG.baseY + 4} stroke="#6e675e" strokeWidth="1.6" />
            </svg>

            <span className="b4-c4-xlabel b4-hand" aria-hidden="true">
              dial w →
            </span>
            <span className="b4-c4-ylabel b4-hand" aria-hidden="true">
              loss
            </span>

            {W_TICKS.map((t) => (
              <span key={t} className="b4-c4-xtick b4-hand" style={{ left: pctX(t) }} aria-hidden="true">
                {t}
              </span>
            ))}
            {LOSS_TICKS.map((l) => (
              <span key={l} className="b4-c4-ytick b4-hand" style={{ top: pctYRaw(l) }} aria-hidden="true">
                {l}
              </span>
            ))}

            <span className="b4-c4-toynote b4-hand">toy valley: loss = ½(w − 4)²</span>
            <span className="b4-c4-floorlabel b4-hand">valley floor: w = 4</span>
            <span className="b4-c4-downhill b4-hand" aria-hidden="true">
              downhill →
            </span>

            <span
              className="b4-c4-startring"
              style={{ left: `${(startPoint.x / VG.W) * 100}%`, top: `${(startPoint.y / VG.H) * 100}%` }}
              aria-hidden="true"
            />

            {landings.map((l) => (
              <span
                key={l.step}
                className={`b4-c4-landing${l.off ? " is-offstage" : ""}`}
                style={{ left: `${(l.x / VG.W) * 100}%`, top: `${(l.y / VG.H) * 100}%` }}
                aria-hidden="true"
              >
                <span className="b4-c4-dot" />
                <span className="b4-c4-bootmark" aria-hidden="true">
                  <svg viewBox="0 0 20 24" focusable="false">
                    <path
                      d="M10 1.5 C13 1.5 14.6 4 14.6 7.4 L14.6 13.6 C14.6 15.7 13 17 10.7 17 C8.3 17 6.5 15.5 6 12.9 L5.2 9.2 C4.8 6.6 6.7 1.5 10 1.5 Z"
                      fill="currentColor"
                    />
                    <path d="M8.4 19 C9.7 18.2 11.5 18.2 12.8 19 C13.6 20.3 13 22.3 11.4 22.9 C9.8 23.4 7.9 22.6 7.4 21.3 C7 20.4 7.5 19.6 8.4 19 Z" fill="currentColor" />
                  </svg>
                </span>
                <span className="b4-c4-stepnum b4-hand">{l.step}</span>
              </span>
            ))}

            {currentOffstage ? (
              <span className="b4-c4-edgetag b4-hand" style={{ left: `${edgeTagLeft}%` }}>
                w = {fmtNum(cur.w, 2)} → loss {cur.loss.toFixed(2)}
              </span>
            ) : null}

            <span
              className={`b4-c4-bead${currentOffstage ? " is-offstage" : ""}`}
              style={{ left: `${(beadPoint.x / VG.W) * 100}%`, top: `${(beadPoint.y / VG.H) * 100}%` }}
              aria-hidden="true"
            >
              <span className="b4-c4-beadarc">
                <span className="b4-bead">
                  <span className="b4-bead-face" />
                </span>
              </span>
            </span>
          </div>
        </div>

        <aside className="b4-c4-side">
          <div className="b4-c4-readout">
            <span className="b4-c4-rstep b4-hand">step {step} / 8</span>
            <span className="b4-c4-rval b4-hand">
              <span className="b4-c4-rlabel">w</span> {fmtNum(cur.w, 2)}
            </span>
            <span className="b4-c4-rval b4-hand">
              <span className="b4-c4-rlabel">loss</span> {cur.loss.toFixed(2)}
            </span>
            {showStamp ? (
              <RoundStamp tone={strideId === "leap" ? "red" : "mint"} className="b4-c4-stamp">
                {stampText}
              </RoundStamp>
            ) : null}
          </div>

          <section className="b4-c4-check" aria-label="Check yourself">
            <p className="b4-c4-checkprompt">{CHECK_PROMPT}</p>
            <div className="b4-c4-stubs">
              {STUBS.map((stub) => {
                const correct = checkSolved && stub.id === "7.3";
                return (
                  <button
                    key={stub.id}
                    type="button"
                    className={`b4-c4-stub b4-hand${correct ? " is-correct" : ""}${wiggleStub === stub.id ? " is-wiggle" : ""}`}
                    aria-disabled={checkSolved}
                    aria-pressed={correct}
                    onClick={() => tapStub(stub.id)}
                  >
                    {correct ? <MintTick className="b4-c4-stubtick" /> : null}
                    <span>{stub.label}</span>
                    {correct ? (
                      <svg className="b4-c4-stubarc" viewBox="0 0 42 16" aria-hidden="true" focusable="false">
                        <path d="M3 13 C10 2 29 1 39 8" fill="none" stroke="#23402c" strokeWidth="1.6" strokeLinecap="round" strokeDasharray="3 2.5" />
                        <path d="M34 4 l5 4 -6 2" fill="none" stroke="#23402c" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    ) : null}
                  </button>
                );
              })}
            </div>
            {checkSolved ? (
              <p className="b4-c4-checkreveal">{CHECK_REVEAL}</p>
            ) : checkNudge ? (
              <p className="b4-c4-checknudge">{checkNudge}</p>
            ) : null}
          </section>
        </aside>

        <div className="b4-c4-below">
          <div className="b4-c4-stridecard">
            <p className="b4-c4-handline b4-hand">Pick a stride, then step.</p>
            <div className="b4-c4-stridehead b4-hand">step size (learning rate)</div>
            <div className="b4-c4-strides" role="radiogroup" aria-label="Step size">
              {STRIDES.map((s, i) => {
                const active = s.id === strideId;
                return (
                  <button
                    key={s.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    tabIndex={active ? 0 : -1}
                    className={`b4-c4-stride b4-hand${active ? " is-active" : ""} is-boot-${s.id}`}
                    onClick={() => chooseStride(s.id)}
                    onKeyDown={(e) => onStrideKey(e, i)}
                  >
                    <span className="b4-c4-bootwrap">
                      <BootMark index={i} />
                    </span>
                    <span className="b4-c4-stridelabel">
                      {s.label} {s.lr.toFixed(2)}
                    </span>
                  </button>
                );
              })}
            </div>
            <p className="b4-c4-slotenote b4-hand">at w = 0, slope = −4</p>
          </div>

          <div className="b4-c4-actions">
            <button
              type="button"
              className="b4-c4-btn b4-c4-btn-primary"
              disabled={step >= 8 || walking}
              onClick={oneStep}
            >
              One step
            </button>
            <button type="button" className="b4-c4-btn" disabled={step >= 8 || walking} onClick={walkEight}>
              Walk 8
            </button>
            <button type="button" className="b4-c4-btn" disabled={step === 0 && !walking} onClick={resetWalk}>
              Reset
            </button>
          </div>
        </div>
      </div>

      <div className="b4-prose b4-c4-prose">
        <p>
          The learning rate is your stride. Each step moves the bead by the stride times the slope: at w = 0 the slope
          is −4, so a stride of 0.30 carries it 1.2 to the right.
        </p>
        <p>
          Too small and you creep. Too large and you leap over the valley and land higher than before. The right stride
          lands you on the floor.
        </p>
        <Bridge>One valley, one example at a time is tidy. Real examples disagree — and that wobble matters.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
