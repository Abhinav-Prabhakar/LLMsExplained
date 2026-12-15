import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Bridge, LiveRegion } from "./parts";
import {
  STATIONS,
  W_MAX,
  W_MIN,
  clamp,
  curvePath,
  fmtNum,
  fmtSigned,
  lossFromW,
  sigmoid,
  type StationId,
} from "./toy";
import "./book.css";

const RUNS = [1, 0.5, 0.25, 0.1] as const;
const GEO = { W: 400, H: 230, padL: 34, padT: 12, plotW: 352, baseY: 198, lossMax: 2.4 };

const xOf = (w: number) => GEO.padL + ((w - W_MIN) / (W_MAX - W_MIN)) * GEO.plotW;
const yOf = (loss: number) => GEO.padT + (1 - clamp(loss, 0, GEO.lossMax) / GEO.lossMax) * (GEO.baseY - GEO.padT);
const yRaw = (loss: number) => GEO.padT + (1 - loss / GEO.lossMax) * (GEO.baseY - GEO.padT);
const pctX = (w: number) => `${(xOf(w) / GEO.W) * 100}%`;
const pctY = (loss: number) => `${(yOf(loss) / GEO.H) * 100}%`;

const HILL_CURVE = curvePath(xOf, yOf, W_MIN, W_MAX, lossFromW, 80);
const HILL_AREA = `${HILL_CURVE} L${xOf(W_MAX)} ${GEO.baseY} L${xOf(W_MIN)} ${GEO.baseY} Z`;

const STATION_CAPTIONS: Record<StationId, string> = {
  A: "Steep: a small nudge buys a big drop.",
  B: "Medium: steady progress.",
  C: "Nearly flat: a small nudge barely helps.",
};

const FLAPS = [
  {
    id: "f1",
    front: "At w = 1, is the slope positive or negative?",
    back: "Negative: about −0.27. A nudge right lowers the loss.",
    nudge: "Look at B or C: the hill falls as you move right here.",
  },
  {
    id: "f2",
    front: "So which way do you roll?",
    back: "Right — toward bigger w. Downhill.",
    nudge: "A negative slope means bigger w goes down.",
  },
] as const;

function fmtRunLive(run: number) {
  if (run === 1) return "1";
  if (run === 0.25) return "0.25";
  return run.toFixed(1);
}

function fmtRunScratch(run: number) {
  if (run === 0.25) return "0.25";
  return run.toFixed(1);
}

export default function Ch2() {
  const [stationId, setStationId] = useState<StationId>("B");
  const [runIdx, setRunIdx] = useState(0);
  const [showTangent, setShowTangent] = useState(false);
  const [animKey, setAnimKey] = useState(0);
  const [openFlaps, setOpenFlaps] = useState<Record<string, boolean>>({ f1: false, f2: false });
  const [live, setLive] = useState("Station B, w = 0. Run 1: rise −0.380, slope −0.38.");

  const liveTimer = useRef<number | null>(null);
  const leverRef = useRef<HTMLDivElement>(null);
  const notchRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const leverDrag = useRef({ active: false, pid: -1 });

  useEffect(
    () => () => {
      if (liveTimer.current !== null) window.clearTimeout(liveTimer.current);
    },
    []
  );

  const station = STATIONS.find((s) => s.id === stationId) ?? STATIONS[1];
  const w = station.w;
  const run = RUNS[runIdx];
  const w2 = w + run;
  const L1 = lossFromW(w);
  const L2 = lossFromW(w2);
  const rise = L2 - L1;
  const slope = rise / run;
  const trueSlope = sigmoid(w) - 1;
  const runScratch = fmtRunScratch(run);

  const P1 = { x: xOf(w), y: yOf(L1) };
  const P2 = { x: xOf(w2), y: yOf(L1) };
  const P3 = { x: xOf(w2), y: yOf(L2) };
  const dx = P3.x - P1.x;
  const dy = P3.y - P1.y;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const ext = Math.max(5, Math.min(10, len * 0.26));
  const plankA = { x: P1.x - ux * ext, y: P1.y - uy * ext };
  const plankB = { x: P3.x + ux * ext, y: P3.y + uy * ext };
  const perp = { x: -uy, y: ux };
  const grainA = { x: plankB.x + perp.x * 4, y: plankB.y + perp.y * 4 };
  const grainB = { x: plankB.x - perp.x * 4, y: plankB.y - perp.y * 4 };
  const shave = { x: plankB.x + perp.x * 11 + ux * 3, y: plankB.y + perp.y * 11 + uy * 3 };

  const baseTicks = Array.from({ length: 9 }).map((_, i) => ({
    x: P1.x + ((P2.x - P1.x) * i) / 8,
    y: P1.y,
  }));

  const tWt1 = Math.max(W_MIN, w - 1.5);
  const tWt2 = Math.min(W_MAX, w + 1.5);
  const tY1 = yRaw(L1 + trueSlope * (tWt1 - w));
  const tY2 = yRaw(L1 + trueSlope * (tWt2 - w));

  const stationCaption = STATION_CAPTIONS[stationId];
  const runCaption =
    run === 1
      ? "A wide run draws a plank, not the hill's own tilt."
      : run === 0.1
        ? "Shrink the run and the plank hugs the hill."
        : "";

  const clearLiveTimer = () => {
    if (liveTimer.current !== null) {
      window.clearTimeout(liveTimer.current);
      liveTimer.current = null;
    }
  };

  const announce = (msg: string, delay = 0) => {
    clearLiveTimer();
    if (delay > 0) {
      liveTimer.current = window.setTimeout(() => setLive(msg), delay);
    } else {
      setLive(msg);
    }
  };

  const announceChange = (id: StationId, rIdx: number) => {
    const st = STATIONS.find((s) => s.id === id) ?? STATIONS[1];
    const r = RUNS[rIdx];
    const l1 = lossFromW(st.w);
    const l2 = lossFromW(st.w + r);
    const rs = l2 - l1;
    const sl = rs / r;
    const wl = st.w === 0 ? "0" : fmtNum(st.w, 1);
    announce(
      `Station ${id}, w = ${wl}. Run ${fmtRunLive(r)}: rise ${fmtSigned(rs, 3)}, slope ${fmtSigned(sl, 2)}.`,
      120
    );
  };

  const chooseStation = (id: StationId) => {
    if (id === stationId) return;
    setStationId(id);
    announceChange(id, runIdx);
  };

  const chooseRunIdx = (idx: number) => {
    const next = clamp(idx, 0, RUNS.length - 1);
    if (next === runIdx) return;
    setRunIdx(next);
    setAnimKey((k) => k + 1);
    announceChange(stationId, next);
  };

  const onRadioKey = (e: ReactKeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % RUNS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx - 1 + RUNS.length) % RUNS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = RUNS.length - 1;
    if (next === null) return;
    e.preventDefault();
    chooseRunIdx(next);
    notchRefs.current[next]?.focus();
  };

  const pickNotchFromPointer = (clientX: number, clientY: number) => {
    const lever = leverRef.current;
    const first = notchRefs.current[0];
    const last = notchRefs.current[3];
    if (!lever || !first || !last) return;
    const r0 = first.getBoundingClientRect();
    const r3 = last.getBoundingClientRect();
    const horizontal = Math.abs(r3.left - r0.left) > Math.abs(r3.top - r0.top);
    let frac: number;
    if (horizontal) {
      const start = r0.left;
      const end = r3.right;
      frac = (clientX - start) / Math.max(1, end - start);
    } else {
      const start = r0.top;
      const end = r3.bottom;
      frac = (clientY - start) / Math.max(1, end - start);
    }
    const idx = clamp(Math.floor(frac * RUNS.length), 0, RUNS.length - 1);
    chooseRunIdx(idx);
  };

  const onLeverDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    leverDrag.current = { active: true, pid: e.pointerId };
    e.currentTarget.setPointerCapture(e.pointerId);
    pickNotchFromPointer(e.clientX, e.clientY);
  };
  const onLeverMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = leverDrag.current;
    if (!d.active || d.pid !== e.pointerId) return;
    pickNotchFromPointer(e.clientX, e.clientY);
  };
  const onLeverUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = leverDrag.current;
    if (!d.active || d.pid !== e.pointerId) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const toggleTangent = () => {
    const next = !showTangent;
    setShowTangent(next);
    announce(next ? `Tangent on: true slope ${fmtNum(trueSlope, 2)}.` : "Tangent off.");
  };

  const toggleFlap = (id: string) => {
    const willOpen = !openFlaps[id];
    setOpenFlaps((prev) => ({ ...prev, [id]: willOpen }));
    if (willOpen) {
      const flap = FLAPS.find((f) => f.id === id);
      if (flap) announce(flap.back);
    }
  };

  const tangentLabelX = clamp((xOf(w) / GEO.W) * 100 + 2, 4, 50);
  const tangentLabelY = clamp(((yOf(L1) / GEO.H) * 100) - 15, 3, 78);

  const leverStyle = { "--notch": runIdx } as CSSProperties;

  return (
    <div className="b4-root b4-ch2">
      <div className="b4-c2-stage">
        <div className="b4-c2-hillcol">
          <div className="b4-c2-hill">
            <svg className="b4-c2-svg" viewBox="0 0 400 230" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <defs>
                <linearGradient id="b4c2-wash" x1="0" x2="1" y1="0" y2="0">
                  <stop offset="0" stopColor="#B4842C" stopOpacity="0.42" />
                  <stop offset="0.55" stopColor="#D9B15E" stopOpacity="0.24" />
                  <stop offset="1" stopColor="#D9B15E" stopOpacity="0.08" />
                </linearGradient>
                <pattern id="b4c2-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-36)">
                  <line x1="0" y1="0" x2="0" y2="8" stroke="#B4842C" strokeWidth="1.1" opacity="0.55" />
                </pattern>
                <pattern id="b4c2-hatch-dark" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(-36)">
                  <line x1="0" y1="0" x2="0" y2="5.5" stroke="#8d6520" strokeWidth="1.25" opacity="0.62" />
                </pattern>
                <clipPath id="b4c2-areaclip">
                  <path d={HILL_AREA} />
                </clipPath>
                <clipPath id="b4c2-steepclip">
                  <rect x="34" y="0" width={xOf(0.6) - 34} height="230" />
                </clipPath>
                <clipPath id="b4c2-plotclip">
                  <rect x="0" y="0" width="400" height="202" />
                </clipPath>
              </defs>

              <path d={HILL_AREA} fill="url(#b4c2-wash)" />
              <g clipPath="url(#b4c2-areaclip)">
                <rect x="34" y="0" width="352" height="198" fill="url(#b4c2-hatch)" opacity="0.55" />
                <g clipPath="url(#b4c2-steepclip)">
                  <rect x="34" y="0" width="352" height="198" fill="url(#b4c2-hatch-dark)" />
                </g>
              </g>

              <path d="M34 196 L34 20 M34 20 l-4 8 M34 20 l4 8" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
              <path d="M34 198 L390 198 M390 198 l-9 -4 M390 198 l-9 4" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
              {[-2, -1, 0, 1, 2, 3, 4].map((t) => (
                <line key={t} x1={xOf(t)} y1="198" x2={xOf(t)} y2="203" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" />
              ))}
              {[1, 2].map((l) => (
                <line key={l} x1="34" y1={yOf(l)} x2="38" y2={yOf(l)} stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" />
              ))}

              <path d={HILL_CURVE} fill="none" stroke="#8d6520" strokeWidth="2.8" strokeLinecap="round" />

              {showTangent ? (
                <g key={`tangent-${showTangent}-${animKey}`} clipPath="url(#b4c2-plotclip)">
                  <line
                    className="b4-c2-tangentline"
                    x1={xOf(tWt1)}
                    y1={tY1}
                    x2={xOf(tWt2)}
                    y2={tY2}
                    stroke="#6e675e"
                    strokeWidth="1.9"
                    strokeDasharray="6 5"
                    strokeLinecap="round"
                  />
                </g>
              ) : null}

              <g key={`dyn-${animKey}`} className="b4-c2-dynamic">
                <line
                  className="b4-c2-basedraw"
                  x1={P1.x}
                  y1={P1.y}
                  x2={P2.x}
                  y2={P2.y}
                  stroke="#2f5d8c"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                />
                {baseTicks.map((t, i) => (
                  <line
                    key={i}
                    x1={t.x}
                    y1={t.y + 1.5}
                    x2={t.x}
                    y2={t.y + 5.5}
                    stroke="#6e675e"
                    strokeWidth="1.1"
                    strokeLinecap="round"
                  />
                ))}

                <line
                  className="b4-c2-risedraw"
                  x1={P2.x}
                  y1={P2.y}
                  x2={P2.x}
                  y2={P3.y}
                  stroke="#c8462f"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <line x1={P2.x - 5} y1={P2.y} x2={P2.x + 5} y2={P2.y} stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                <line x1={P2.x - 5} y1={P3.y} x2={P2.x + 5} y2={P3.y} stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                <path
                  d={`M${P2.x - 4.5} ${P3.y - 7} L${P2.x} ${P3.y} L${P2.x + 4.5} ${P3.y - 7}`}
                  fill="none"
                  stroke="#c8462f"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />

                <g className="b4-c2-plank">
                  <line
                    x1={plankA.x}
                    y1={plankA.y}
                    x2={plankB.x}
                    y2={plankB.y}
                    stroke="#23201c"
                    strokeWidth="9"
                    strokeLinecap="butt"
                  />
                  <line
                    x1={plankA.x}
                    y1={plankA.y}
                    x2={plankB.x}
                    y2={plankB.y}
                    stroke="#d9b15e"
                    strokeWidth="6.2"
                    strokeLinecap="butt"
                  />
                  <line
                    x1={grainA.x}
                    y1={grainA.y}
                    x2={grainB.x}
                    y2={grainB.y}
                    stroke="#23201c"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                  <path
                    d={`M${shave.x} ${shave.y} c3 -2 6 0 5 3 c-1 2 -4 2 -4 0`}
                    fill="none"
                    stroke="#8d6520"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                  />
                </g>

                <circle cx={P2.x} cy={P2.y} r="3" fill="#2f5d8c" />
                <circle cx={P3.x} cy={P3.y} r="3" fill="#c8462f" />
              </g>
            </svg>

            <span className="b4-c2-axlabel b4-c2-ylabel b4-hand" aria-hidden="true">
              loss
            </span>
            <span className="b4-c2-axlabel b4-c2-xlabel b4-hand" aria-hidden="true">
              dial w →
            </span>
            <span className="b4-c2-steepword b4-hand" aria-hidden="true">
              steep
            </span>
            <span className="b4-c2-flatword b4-hand" aria-hidden="true">
              flat
            </span>

            {STATIONS.map((s) => {
              const active = s.id === stationId;
              const ls = lossFromW(s.w);
              const label = s.w === 0 ? "0" : fmtNum(s.w, 1);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`b4-c2-flag${active ? " is-active" : ""}`}
                  style={{ left: pctX(s.w), top: pctY(ls) }}
                  aria-pressed={active}
                  aria-label={`Station ${s.id}, w = ${label}`}
                  onClick={() => chooseStation(s.id)}
                >
                  <span className="b4-c2-flagpole" aria-hidden="true" />
                  <span className="b4-c2-flagcloth b4-hand" aria-hidden="true">
                    {s.id}
                  </span>
                  <span className="b4-c2-footprint" aria-hidden="true" />
                </button>
              );
            })}

            <span
              className="b4-c2-bead b4-bead"
              style={{ left: pctX(w), top: pctY(L1) }}
              aria-hidden="true"
            >
              <span className="b4-bead-face" />
            </span>

            <span className="b4-c2-runlabel b4-hand" style={{ left: `${((P1.x + P2.x) / 2 / GEO.W) * 100}%`, top: pctY(L1) }} aria-hidden="true">
              run
            </span>
            <span
              className="b4-c2-riselabel b4-hand"
              style={{ left: pctX(w2), top: `${(((P2.y + P3.y) / 2) / GEO.H) * 100}%` }}
              aria-hidden="true"
            >
              rise {fmtSigned(rise, 3)}
            </span>

            {showTangent ? (
              <span
                className="b4-c2-tangentlabel b4-hand"
                style={{ left: `${tangentLabelX}%`, top: `${tangentLabelY}%` }}
                aria-hidden="true"
              >
                tangent = true slope {fmtNum(trueSlope, 2)}
              </span>
            ) : null}
          </div>
        </div>

        <div className="b4-c2-pad">
          <p className="b4-c2-handline b4-hand">Shrink the run. Watch the plank settle.</p>

          <div className="b4-c2-scratch">
            <div className="b4-c2-scratchhead b4-hand">slope = rise ÷ run</div>
            <div className="b4-c2-scratchlines">
              <div className="b4-c2-scratch-line b4-hand">
                run{" "}
                <span>
                  {run === 1 ? (
                    <>
                      1<span className="b4-c2-runzero">.0</span>
                    </>
                  ) : (
                    runScratch
                  )}
                </span>
              </div>
              <div className="b4-c2-scratch-line b4-hand">
                rise <span>{fmtSigned(rise, 3)}</span>
              </div>
              <div className="b4-c2-scratch-line b4-hand">
                slope <span>{fmtSigned(slope, 2)}</span>
              </div>
            </div>
            {run === 0.1 ? (
              <div className="b4-c2-hug b4-hand">hugging the tangent → {fmtNum(trueSlope, 2)}</div>
            ) : null}
          </div>

          <div className="b4-c2-controls">
            <div
              ref={leverRef}
              className="b4-c2-lever"
              role="radiogroup"
              aria-label="Run length"
              style={leverStyle}
              onPointerDown={onLeverDown}
              onPointerMove={onLeverMove}
              onPointerUp={onLeverUp}
              onPointerCancel={onLeverUp}
            >
              <div className="b4-c2-leverbtns">
                {RUNS.map((r, i) => {
                  const active = i === runIdx;
                  return (
                    <button
                      key={r}
                      ref={(el) => {
                        notchRefs.current[i] = el;
                      }}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      tabIndex={active ? 0 : -1}
                      className={`b4-c2-notch b4-hand${active ? " is-active" : ""}`}
                      onClick={() => chooseRunIdx(i)}
                      onKeyDown={(e) => onRadioKey(e, i)}
                    >
                      {r === 1 ? "1" : r === 0.5 ? "0.5" : r === 0.25 ? "0.25" : "0.1"}
                    </button>
                  );
                })}
              </div>
              <span className="b4-c2-arm" aria-hidden="true" />
              <span className="b4-c2-pivot" aria-hidden="true" />
            </div>

            <button
              type="button"
              role="switch"
              aria-checked={showTangent}
              className={`b4-c2-switch${showTangent ? " is-on" : ""}`}
              onClick={toggleTangent}
            >
              <span className="b4-c2-switchtrack" aria-hidden="true">
                <span className="b4-c2-switchknob" />
              </span>
              <span className="b4-c2-switchlabel b4-hand">show tangent</span>
            </button>
          </div>

          <p className="b4-c2-stationcap b4-hand">{stationCaption}</p>
          <p className="b4-c2-runcap b4-hand">{runCaption}</p>
        </div>

        <aside className="b4-c2-check" aria-label="Check yourself">
          <span className="b4-c2-checkfold" aria-hidden="true" />
          {FLAPS.map((flap) => {
            const open = !!openFlaps[flap.id];
            return (
              <button
                key={flap.id}
                type="button"
                className={`b4-c2-flap${open ? " is-open" : ""}`}
                aria-expanded={open}
                aria-label={flap.front}
                onClick={() => toggleFlap(flap.id)}
              >
                <span className="b4-c2-flapface" aria-hidden={open}>
                  <span className="b4-hand b4-c2-flapfront">{flap.front}</span>
                  <span className="b4-c2-flapfold" aria-hidden="true" />
                </span>
                <span className="b4-c2-flapback" aria-hidden={!open}>
                  <span className="b4-c2-flapanswer">{flap.back}</span>
                  <span className="b4-c2-flapnudge">{flap.nudge}</span>
                </span>
              </button>
            );
          })}
        </aside>
      </div>

      <div className="b4-prose b4-c2-prose">
        <p>
          Pick a spot and a run. The rise in loss divided by the run is the slope — negative here, because the hill
          falls as you move right. That sign is your direction.
        </p>
        <p>
          The size of the slope is the steepness: steep at A, gentle at C. Make the run tiny and the answer stops
          changing. That limit is the derivative.
        </p>
        <p>Negative slope: roll right. Near zero: you are close to level.</p>
        <Bridge>A big model has billions of dials. How does each one learn its share of the blame?</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
