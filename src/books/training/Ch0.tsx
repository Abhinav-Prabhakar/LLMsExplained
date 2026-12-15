import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, RoughRing } from "./parts";
import {
  W_MAX,
  W_MIN,
  W_TRAINED,
  W_UNTRAINED,
  clamp,
  curvePath,
  fmtNum,
  lossFromW,
  roundPercents,
  sigmoid,
} from "./toy";
import "./book.css";

const GEO = { W: 400, H: 200, padL: 34, top: 12, plotW: 352, baseY: 160, plotH: 148, lossMax: 2.4 };
const AXIS_TICKS = [-2, -1, 0, 1, 2, 3, 4] as const;

const xOf = (w: number) => GEO.padL + ((w - W_MIN) / (W_MAX - W_MIN)) * GEO.plotW;
const yOf = (loss: number) => GEO.top + (1 - clamp(loss, 0, GEO.lossMax) / GEO.lossMax) * GEO.plotH;
const pctX = (w: number) => `${(xOf(w) / GEO.W) * 100}%`;
const pctY = (loss: number) => `${(yOf(loss) / GEO.H) * 100}%`;
const leanFor = (w: number) => -6 + ((w - W_MIN) / (W_MAX - W_MIN)) * 12;

const HILL_CURVE = curvePath(xOf, yOf, W_MIN, W_MAX, lossFromW, 80);
const HILL_AREA = `${HILL_CURVE} L${xOf(W_MAX)} ${GEO.baseY} L${xOf(W_MIN)} ${GEO.baseY} Z`;

export default function Ch0() {
  const reduced = usePrefersReducedMotion();
  const [w, setW] = useState(W_UNTRAINED);
  const wRef = useRef(W_UNTRAINED);
  const [foundCoinFlip, setFoundCoinFlip] = useState(false);
  const foundRef = useRef(false);
  const [dareNudge, setDareNudge] = useState("");
  const [live, setLive] = useState("Untrained: moon 67%, mat 33%. Loss 1.10.");
  const [hopping, setHopping] = useState(false);

  const plotRef = useRef<HTMLDivElement>(null);
  const beadRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const knobRef = useRef<HTMLSpanElement>(null);
  const dragRef = useRef({ active: false, pid: -1 });
  const liveTimer = useRef<number | null>(null);
  const hopTimer = useRef<number | null>(null);
  const [thread, setThread] = useState<{ x1: number; y1: number; x2: number; y2: number; w: number; h: number } | null>(null);

  const p = sigmoid(w);
  const loss = lossFromW(w);
  const [matPct, moonPct] = roundPercents(p);
  const leader: "mat" | "moon" | null = p > 0.5 ? "mat" : p < 0.5 ? "moon" : null;
  const blank: "mat" | "moon" | "coin" = p > 0.505 ? "mat" : p < 0.495 ? "moon" : "coin";
  const isUntrained = Math.abs(w - W_UNTRAINED) < 0.005;
  const isTrained = Math.abs(w - W_TRAINED) < 0.005;
  const lean = leanFor(w);

  const clearLiveTimer = () => {
    if (liveTimer.current !== null) {
      window.clearTimeout(liveTimer.current);
      liveTimer.current = null;
    }
  };
  const announceNow = (msg: string) => {
    clearLiveTimer();
    setLive(msg);
  };
  const announceLater = (msg: string) => {
    clearLiveTimer();
    liveTimer.current = window.setTimeout(() => setLive(msg), 150);
  };

  useEffect(
    () => () => {
      if (liveTimer.current !== null) window.clearTimeout(liveTimer.current);
      if (hopTimer.current !== null) window.clearTimeout(hopTimer.current);
    },
    []
  );

  const applyW = (raw: number, source: "drag" | "key" | "preset", preset?: "untrained" | "trained") => {
    const next = clamp(Math.round(raw * 100) / 100, W_MIN, W_MAX);
    const prev = wRef.current;
    if (next === prev && source !== "preset") return;
    const prevInCoin = Math.abs(prev) <= 0.04 && foundRef.current;
    const nextP = sigmoid(next);
    const nextLoss = lossFromW(next);
    const [mPct, nPct] = roundPercents(nextP);
    const inCoin = Math.abs(next) <= 0.04;
    wRef.current = next;
    setW(next);

    if (inCoin && !foundRef.current) {
      foundRef.current = true;
      setFoundCoinFlip(true);
      setDareNudge("");
      announceNow("Found it: w = 0.00, a 50–50 split, loss 0.69.");
      return;
    }
    if (source === "preset" && preset === "trained") {
      announceNow("Trained spot: mat 92%, moon 8%, loss 0.08.");
      return;
    }
    if (source === "preset" && preset === "untrained") {
      announceNow("Untrained: moon 67%, mat 33%. Loss 1.10.");
      return;
    }
    if (inCoin && !prevInCoin) {
      announceNow("Even split: 50–50, loss 0.69.");
      return;
    }
    const msg = `w ${fmtNum(next, 2)}: moon ${nPct}%, mat ${mPct}%. Loss ${nextLoss.toFixed(2)}.`;
    if (source === "drag") announceLater(msg);
    else announceNow(msg);
  };

  const goPreset = (kind: "untrained" | "trained") => {
    if (reduced) {
      setHopping(false);
    } else {
      setHopping(true);
      if (hopTimer.current !== null) window.clearTimeout(hopTimer.current);
      hopTimer.current = window.setTimeout(() => setHopping(false), 300);
    }
    applyW(kind === "untrained" ? W_UNTRAINED : W_TRAINED, "preset", kind);
  };

  const wFromClientX = (clientX: number) => {
    const rect = plotRef.current?.getBoundingClientRect();
    if (!rect) return wRef.current;
    const vx = ((clientX - rect.left) / rect.width) * GEO.W;
    const raw = W_MIN + ((vx - GEO.padL) / GEO.plotW) * (W_MAX - W_MIN);
    return raw;
  };

  const onPlotDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    dragRef.current = { active: true, pid: e.pointerId };
    e.currentTarget.setPointerCapture(e.pointerId);
    setHopping(false);
    beadRef.current?.focus({ preventScroll: true });
    applyW(wFromClientX(e.clientX), "drag");
  };
  const onPlotMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d.active || d.pid !== e.pointerId) return;
    applyW(wFromClientX(e.clientX), "drag");
  };
  const onPlotUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d.active || d.pid !== e.pointerId) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const onBeadKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    const step = e.shiftKey ? 0.25 : 0.05;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = wRef.current - step;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next = wRef.current + step;
    else if (e.key === "PageDown") next = wRef.current - 0.5;
    else if (e.key === "PageUp") next = wRef.current + 0.5;
    else if (e.key === "Home") next = W_MIN;
    else if (e.key === "End") next = W_MAX;
    if (next === null) return;
    e.preventDefault();
    setHopping(false);
    const snapped = clamp(Math.round(next * 100) / 100, W_MIN, W_MAX);
    if (Math.abs(snapped - wRef.current) < 1e-9) return;
    applyW(snapped, "key");
  };

  const checkSpot = () => {
    if (Math.abs(wRef.current) <= 0.04) {
      if (!foundRef.current) {
        foundRef.current = true;
        setFoundCoinFlip(true);
      }
      setDareNudge("");
      announceNow("Found it: w = 0.00, a 50–50 split, loss 0.69.");
      return;
    }
    const msg =
      wRef.current > 0.04
        ? "Too far right: mat is ahead now. Slide left until both tabs match."
        : "Too far left: moon is still ahead. Slide right until both tabs match.";
    setDareNudge(msg);
    announceNow(msg);
  };

  // Red thread from the bead's flag to the spine's brass knob, measured on the page.
  useLayoutEffect(() => {
    const measure = () => {
      const stage = stageRef.current;
      const plot = plotRef.current;
      const knob = knobRef.current;
      if (!stage || !plot || !knob) return;
      const s = stage.getBoundingClientRect();
      const pl = plot.getBoundingClientRect();
      const k = knob.getBoundingClientRect();
      const l = lossFromW(wRef.current);
      const x1 = pl.left - s.left + (xOf(wRef.current) / GEO.W) * pl.width;
      const y1 = pl.top - s.top + (yOf(l) / GEO.H) * pl.height - 22;
      const x2 = k.left + k.width / 2 - s.left;
      const y2 = k.top + k.height / 2 - s.top;
      setThread({ x1, y1, x2, y2, w: s.width, h: s.height });
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (stageRef.current) ro.observe(stageRef.current);
    const t = hopping && !reduced ? window.setTimeout(measure, 300) : null;
    return () => {
      ro.disconnect();
      if (t !== null) window.clearTimeout(t);
    };
  }, [w, hopping, reduced]);

  const threadPath = useMemo(() => {
    if (!thread) return "";
    const dx = thread.x2 - thread.x1;
    const sag = Math.abs(dx) < 40 ? 26 : 18;
    return `M${thread.x1.toFixed(1)} ${thread.y1.toFixed(1)} C${(thread.x1 + dx * 0.35).toFixed(1)} ${(thread.y1 - sag).toFixed(1)} ${(thread.x2 - dx * 0.25).toFixed(1)} ${(thread.y2 - sag - 8).toFixed(1)} ${thread.x2.toFixed(1)} ${thread.y2.toFixed(1)}`;
  }, [thread]);

  const lossTagLeft = clamp((xOf(w) / GEO.W) * 100, 15, 85);
  const valuetext = `dial w ${fmtNum(w, 2)}: moon ${moonPct}%, mat ${matPct}%, loss ${loss.toFixed(2)}`;

  const spines = [
    { id: "s1", tone: "ink", extra: true },
    { id: "s2", tone: "pale-ochre", extra: false },
    { id: "w", tone: "ochre", extra: false },
    { id: "s3", tone: "paper", extra: true },
    { id: "s4", tone: "pale-ink", extra: false },
  ];

  return (
    <div className={`b4-root b4-ch0${hopping ? " is-hopping" : ""}`}>
      <p className="b4-c0-handline b4-hand">Park the bead anywhere.</p>

      <div className={`b4-c0-guessrow${blank === "coin" ? " has-coin" : ""}`}>
        <div
          className={`b4-c0-tab b4-c0-tab-mat${leader === "mat" ? " is-leader" : ""}`}
          aria-label={`mat ${matPct}%`}
        >
          <span className="b4-c0-tabword">mat</span>
          <span className="b4-c0-tabpct">{matPct}%</span>
          <span className="b4-c0-tabbar" aria-hidden="true">
            <span style={{ width: `${p * 100}%` }} />
          </span>
          {leader === "mat" ? <span className="b4-c0-ahead b4-hand">ahead</span> : null}
        </div>

        <div className="b4-c0-strip">
          <span className="b4-c0-sentence">
            the cat sat on the{" "}
            <span className={`b4-c0-blank is-${blank}`}>
              {blank === "mat" ? (
                <span key="mat" className="b4-c0-word is-mat">
                  mat.
                </span>
              ) : blank === "moon" ? (
                <span key="moon" className="b4-c0-word is-moon">
                  moon.
                </span>
              ) : (
                <span className="b4-c0-blankcoin">
                  ___
                  <span className="b4-c0-coin b4-hand">coin flip</span>
                </span>
              )}
            </span>
          </span>
        </div>

        <div
          className={`b4-c0-tab b4-c0-tab-moon${leader === "moon" ? " is-leader" : ""}`}
          aria-label={`moon ${moonPct}%`}
        >
          <span className="b4-c0-tabword">moon</span>
          <span className="b4-c0-tabpct">{moonPct}%</span>
          <span className="b4-c0-tabbar" aria-hidden="true">
            <span style={{ width: `${(1 - p) * 100}%` }} />
          </span>
          {leader === "moon" ? <span className="b4-c0-ahead b4-hand">ahead</span> : null}
        </div>
      </div>

      <div className="b4-c0-stage" ref={stageRef}>
        {thread ? (
          <svg
            className="b4-c0-threadsvg"
            viewBox={`0 0 ${thread.w} ${thread.h}`}
            width={thread.w}
            height={thread.h}
            aria-hidden="true"
            focusable="false"
          >
            <path d={threadPath} fill="none" stroke="#c8462f" strokeWidth="1.7" strokeDasharray="5 4" strokeLinecap="round" />
            <circle cx={thread.x1} cy={thread.y1} r="3" fill="#c8462f" />
            <circle cx={thread.x2} cy={thread.y2} r="3" fill="#c8462f" />
          </svg>
        ) : null}

        <div className="b4-c0-hillcol">
          <div
            className="b4-c0-plot"
            ref={plotRef}
            onPointerDown={onPlotDown}
            onPointerMove={onPlotMove}
            onPointerUp={onPlotUp}
            onPointerCancel={onPlotUp}
          >
            <svg className="b4-c0-svg" viewBox="0 0 400 200" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <defs>
                <linearGradient id="b4c0-wash" x1="0" x2="1" y1="0" y2="0">
                  <stop offset="0" stopColor="#B4842C" stopOpacity="0.42" />
                  <stop offset="0.55" stopColor="#D9B15E" stopOpacity="0.24" />
                  <stop offset="1" stopColor="#D9B15E" stopOpacity="0.08" />
                </linearGradient>
                <pattern id="b4c0-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-36)">
                  <line x1="0" y1="0" x2="0" y2="8" stroke="#B4842C" strokeWidth="1.1" opacity="0.55" />
                </pattern>
                <pattern id="b4c0-hatch-dark" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(-36)">
                  <line x1="0" y1="0" x2="0" y2="5.5" stroke="#8d6520" strokeWidth="1.25" opacity="0.62" />
                </pattern>
                <clipPath id="b4c0-areaclip">
                  <path d={HILL_AREA} />
                </clipPath>
                <clipPath id="b4c0-steepclip">
                  <rect x="34" y="0" width={xOf(0.6) - 34} height="200" />
                </clipPath>
              </defs>

              <path d={HILL_AREA} fill="url(#b4c0-wash)" />
              <g clipPath="url(#b4c0-areaclip)">
                <rect x="34" y="0" width="352" height="160" fill="url(#b4c0-hatch)" opacity="0.55" />
                <g clipPath="url(#b4c0-steepclip)">
                  <rect x="34" y="0" width="352" height="160" fill="url(#b4c0-hatch-dark)" />
                </g>
              </g>

              {/* pencil axes */}
              <path d="M34 158 L34 14 M34 14 l-4 8 M34 14 l4 8" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
              <path d="M34 160 L386 160 M386 160 l-9 -4 M386 160 l-9 4" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
              {AXIS_TICKS.map((t) => (
                <line key={t} x1={xOf(t)} y1="160" x2={xOf(t)} y2="165.5" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
              ))}

              <path d={HILL_CURVE} fill="none" stroke="#8d6520" strokeWidth="2.8" strokeLinecap="round" />

              {/* pen-blue roll arrow hugging the slope */}
              <path
                d={`M${xOf(0)} ${yOf(lossFromW(0)) - 15} C${xOf(0.7)} ${yOf(lossFromW(0.7)) - 17} ${xOf(1.6)} ${yOf(lossFromW(1.6)) - 16} ${xOf(2.35)} ${yOf(lossFromW(2.35)) - 11}`}
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2.1"
                strokeLinecap="round"
              />
              <path
                d={`M${xOf(2.35)} ${yOf(lossFromW(2.35)) - 11} l-9 -1.5 M${xOf(2.35)} ${yOf(lossFromW(2.35)) - 11} l-4 6.5`}
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2.1"
                strokeLinecap="round"
              />

              {foundCoinFlip ? (
                <g>
                  <ellipse cx={xOf(0)} cy={yOf(lossFromW(0))} rx="16" ry="11.5" fill="rgba(191,227,198,0.62)" />
                  <RoughRing cx={xOf(0)} cy={yOf(lossFromW(0))} rx={15} ry={11} stroke="#2f6b45" strokeWidth={2.2} seed="b4-c0-found" />
                </g>
              ) : null}
            </svg>

            <span className="b4-c0-axlabel b4-hand b4-c0-ylabel">loss</span>
            <span className="b4-c0-axlabel b4-hand b4-c0-xlabel">dial w →</span>
            {AXIS_TICKS.map((t) => (
              <span
                key={t}
                className={`b4-c0-ticklabel b4-hand${Math.abs(t) === 1 || t === 3 ? " b4-c0-tick-opt" : ""}`}
                style={{ left: pctX(t) }}
                aria-hidden="true"
              >
                {fmtNum(t, 0)}
              </span>
            ))}

            <span className="b4-c0-rollnote b4-hand" aria-hidden="true">
              roll = train
            </span>

            {/* landmark flags */}
            <div
              className="b4-c0-landmark is-start"
              style={{ left: `${(xOf(W_UNTRAINED) / GEO.W) * 100 - 2.5}%`, top: pctY(lossFromW(W_UNTRAINED)) }}
              aria-hidden="true"
            >
              <span className="b4-c0-pole" />
              <span className="b4-c0-flag" />
              <span className="b4-c0-landlabel b4-hand">start · untrained</span>
            </div>
            <div
              className="b4-c0-landmark is-trained"
              style={{ left: `${(xOf(W_TRAINED) / GEO.W) * 100 + 2}%`, top: pctY(lossFromW(W_TRAINED)) }}
              aria-hidden="true"
            >
              <span className="b4-c0-pole" />
              <span className="b4-c0-flag" />
              <span className="b4-c0-landlabel b4-hand">trained</span>
            </div>

            {foundCoinFlip ? (
              <div className="b4-c0-found" aria-hidden="true">
                <span className="b4-c0-foundstamp b4-hand">coin flip</span>
                <span className="b4-c0-foundlabel b4-hand">w = 0 · 50/50 · loss 0.69</span>
              </div>
            ) : null}

            <div
              ref={beadRef}
              className="b4-c0-bead"
              role="slider"
              tabIndex={0}
              aria-label="Dial w"
              aria-valuemin={W_MIN}
              aria-valuemax={W_MAX}
              aria-valuenow={Number(w.toFixed(2))}
              aria-valuetext={valuetext}
              style={{ left: pctX(w), top: pctY(loss) }}
              onKeyDown={onBeadKey}
            >
              <span className="b4-c0-beadflag" aria-hidden="true" />
              <span className="b4-bead-face" aria-hidden="true" />
            </div>

            <span className="b4-c0-losstag b4-hand" style={{ left: `${lossTagLeft}%` }} aria-hidden="true">
              loss {loss.toFixed(2)}
            </span>
          </div>

          <p className="b4-c0-hillnote b4-hand">one dial, two candidate words: mat vs moon</p>
        </div>

        <aside className="b4-c0-side">
          <div className="b4-c0-check">
            <span className="b4-c0-checkarrow" aria-hidden="true">
              <svg viewBox="0 0 46 30" focusable="false">
                <path d="M42 24 C30 24 18 18 6 6" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
                <path d="M13 5 l-7 1 1 7" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <p className="b4-c0-dare">Dare: park the bead where mat and moon split evenly.</p>
            <button type="button" className="b4-linkbtn b4-hand" onClick={checkSpot}>
              Check this spot
            </button>
            {dareNudge && !foundCoinFlip ? <p className="b4-c0-darenudge">{dareNudge}</p> : null}
            {foundCoinFlip ? (
              <p className="b4-c0-darereveal">
                Halfway down from the start. At 50–50, loss is 0.69 — one slip of surprise.
              </p>
            ) : null}
          </div>

          <div className="b4-c0-shelf">
            <div className="b4-c0-spines" aria-hidden="true">
              {spines.map((s) =>
                s.id === "w" ? (
                  <span key="w" className="b4-c0-spine b4-c0-spinew" style={{ transform: `rotate(${lean.toFixed(2)}deg)` }}>
                    <span className="b4-c0-spine-letter">w</span>
                    <span className="b4-c0-knob" ref={knobRef} />
                  </span>
                ) : (
                  <span key={s.id} className={`b4-c0-spine b4-c0-spine-${s.tone}${s.extra ? " b4-c0-spine-extra" : ""}`}>
                    …
                  </span>
                )
              )}
              <span className="b4-c0-wlabel b4-hand">w = {fmtNum(w, 2)}</span>
            </div>
            <div className="b4-c0-shelfboard" aria-hidden="true" />
            <p className="b4-c0-shelfcaption b4-hand">every spine is a weight; a real model has billions</p>
          </div>

          <div className="b4-c0-presets" role="group" aria-label="Preset spots">
            <button
              type="button"
              className="b4-c0-chip b4-hand"
              aria-pressed={isUntrained}
              onClick={() => goPreset("untrained")}
            >
              {isUntrained ? <span aria-hidden="true">✓ </span> : null}
              untrained
            </button>
            <button
              type="button"
              className="b4-c0-chip b4-hand"
              aria-pressed={isTrained}
              onClick={() => goPreset("trained")}
            >
              {isTrained ? <span aria-hidden="true">✓ </span> : null}
              trained
            </button>
          </div>
        </aside>
      </div>

      <div className="b4-prose b4-c0-prose">
        <p>
          Each spot on the hill is one dial setting and one guess. High on the hill, the model is confident and
          wrong: <em>the cat sat on the moon</em>.
        </p>
        <p>
          Training is not cleverer than this. It rolls the bead downhill — guess, measure the miss, nudge the
          dial — until the guess sharpens into <em>mat</em>.
        </p>
        <Bridge>Before the bead can roll, the model needs a way to measure how badly it guessed.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
