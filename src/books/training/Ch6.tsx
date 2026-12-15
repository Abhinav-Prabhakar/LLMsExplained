import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, MintTick, RoundStamp } from "./parts";
import { RACE, RACE_STEPS, clockAngle, fmtGovernedLoss } from "./race";
import "./book.css";

const G = {
  W: 608,
  H: 220,
  x0: 74,
  x1: 592,
  laneH: 64,
  lanes: [8, 72, 136] as const,
  lossMax: 8,
};

const xOf = (w: number) => G.x0 + (clampW(w) / 6.2) * (G.x1 - G.x0);
const clampW = (w: number) => Math.max(0, Math.min(6.2, w));
const yInLane = (loss: number, laneIdx: number) => {
  const top = G.lanes[laneIdx];
  const yTop = top + 4;
  const yBot = top + 60;
  const l = Math.max(0, Math.min(G.lossMax, loss));
  return yBot - (l / G.lossMax) * (yBot - yTop);
};
const xPct = (w: number) => `${(xOf(w) / G.W) * 100}%`;
const yPct = (loss: number, laneIdx: number) =>
  `${((yInLane(loss, laneIdx) - G.lanes[laneIdx]) / G.laneH) * 100}%`;

const laneCurvePath = (laneIdx: number) => {
  let d = "";
  for (let i = 0; i <= 80; i++) {
    const w = (6.2 * i) / 80;
    const loss = 0.5 * (w - 4) ** 2;
    d += `${i === 0 ? "M" : "L"}${xOf(w).toFixed(2)} ${yInLane(loss, laneIdx).toFixed(2)}`;
  }
  return d;
};
const LANE_CURVES = [laneCurvePath(0), laneCurvePath(1), laneCurvePath(2)];
const LANE_AREAS = LANE_CURVES.map(
  (d, i) => `${d} L${G.x1} ${G.lanes[i] + 64} L${G.x0} ${G.lanes[i] + 64} Z`
);

const LANE_DEFS = [
  { id: "plain", name: "Plain", tag: "Plain · step 0.08", color: "#6e675e", data: RACE.plain },
  {
    id: "ballast",
    name: "Ballast",
    tag: "Ballast · step 0.05 · ring 0.9",
    color: "#8d6520",
    data: RACE.ballast,
  },
  {
    id: "governed",
    name: "Governed",
    tag: "Governed · clock, peak 0.70",
    color: "#2f5d8c",
    data: RACE.governed,
  },
] as const;

const STAMP_INFO = [
  { label: "still rolling", tone: "ink" as const },
  { label: "fast, then overshot", tone: "red" as const },
  { label: "settled", tone: "mint" as const },
];

const fmtLaneLoss = (laneIdx: number, loss: number) =>
  laneIdx === 2 ? fmtGovernedLoss(loss) : loss.toFixed(2);

const INITIAL_LIVE = "Step 0 of 12. All three beads at loss 8.00.";
const COMPLETE_LIVE =
  "Twelve steps. Plain: loss 1.08, still rolling. Ballast: loss 1.62 — fastest at step 8 (0.04), then overshot. Governed: loss 0.003, settled.";

const stepLive = (k: number) => {
  const i = Math.min(k, RACE_STEPS);
  return `Step ${k}. Plain ${fmtLaneLoss(0, RACE.plain.loss[i])}, ballast ${fmtLaneLoss(
    1,
    RACE.ballast.loss[i]
  )}, governed ${fmtLaneLoss(2, RACE.governed.loss[i])}.`;
};

/* ---------------- matching check data ---------------- */

type PropId = "ballast" | "governor" | "clock";
type JobId = "stride" | "direction" | "warmup";

const PROPS: Array<{ id: PropId; label: string }> = [
  { id: "ballast", label: "Ballast ring" },
  { id: "governor", label: "Governor's rulers" },
  { id: "clock", label: "Clock" },
];

const JOBS: Array<{ id: JobId; label: string }> = [
  { id: "stride", label: "Each dial gets its own stride size." },
  { id: "direction", label: "Remembers recent direction and speed." },
  { id: "warmup", label: "Warm-up, then ease off the stride." },
];

const ANSWERS: Record<PropId, JobId> = {
  ballast: "direction",
  governor: "stride",
  clock: "warmup",
};

const NUDGES: Record<string, string> = {
  "ballast|stride":
    "Ballast is one ring for every dial: it remembers direction. Which part measures how hard each dial has been shoved?",
  "governor|direction":
    "The governor measures the size of shoves, not their direction. What carries the bead through dips?",
  "clock|stride":
    "The clock changes the stride over time for every dial; the ruler differs from dial to dial.",
  "ballast|warmup": "Warm-up is a schedule for all dials — look for the clock.",
  "governor|warmup": "Which prop is a schedule drawn around 12, 3 and 5?",
  "clock|direction":
    "The clock doesn't remember slopes; it sets how big the stride is at each step.",
};

function PropDoodle({ id }: { id: PropId }) {
  if (id === "ballast") {
    return (
      <svg className="b4-c6-doodle" viewBox="0 0 34 26" aria-hidden="true" focusable="false">
        <circle cx="17" cy="13" r="9" fill="none" stroke="#46413a" strokeWidth="4" />
        <circle cx="17" cy="13" r="9" fill="none" stroke="#8a8175" strokeWidth="1" strokeDasharray="2 2.4" />
        <path d="M24 8 l4 -3 M26 6 l3 0" stroke="#6e675e" strokeWidth="1" fill="none" strokeLinecap="round" />
      </svg>
    );
  }
  if (id === "governor") {
    return (
      <svg className="b4-c6-doodle" viewBox="0 0 34 26" aria-hidden="true" focusable="false">
        <path d="M12 22 V8" stroke="#6e521d" strokeWidth="1.8" strokeLinecap="round" />
        <path d="M12 9 L5 4 M12 9 L19 4" stroke="#b4842c" strokeWidth="1.7" strokeLinecap="round" />
        <circle cx="5" cy="4" r="2.8" fill="#d9b15e" stroke="#6e521d" strokeWidth="1" />
        <circle cx="19" cy="4" r="2.8" fill="#d9b15e" stroke="#6e521d" strokeWidth="1" />
        <path d="M22 12 H32 M22 12 v3 M25 12 v2 M28 12 v3 M31 12 v2" stroke="#6e675e" strokeWidth="1.2" fill="none" strokeLinecap="round" />
      </svg>
    );
  }
  return (
    <svg className="b4-c6-doodle" viewBox="0 0 34 26" aria-hidden="true" focusable="false">
      <circle cx="17" cy="13" r="10" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.6" />
      <path d="M17 13 V6 M17 13 L22 16" stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M17 3 v2 M27 13 h-2 M7 13 h2" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round" />
    </svg>
  );
}

export default function Ch6() {
  const reduced = usePrefersReducedMotion();
  const [step, setStep] = useState(0);
  const stepRef = useRef(0);
  const [open, setOpen] = useState(false);
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(false);
  const [live, setLive] = useState(INITIAL_LIVE);
  const timer = useRef<number | null>(null);

  const clearTimer = () => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
  };

  const stopPlaying = () => {
    clearTimer();
    playingRef.current = false;
    setPlaying(false);
  };

  const setStepBoth = (n: number) => {
    stepRef.current = n;
    setStep(n);
  };

  const oneMove = () => {
    if (playingRef.current || stepRef.current >= RACE_STEPS) return;
    const next = stepRef.current + 1;
    setOpen(true);
    setStepBoth(next);
    setLive(next >= RACE_STEPS ? COMPLETE_LIVE : stepLive(next));
  };

  const releaseGate = () => {
    if (playingRef.current || stepRef.current >= RACE_STEPS) return;
    clearTimer();
    setOpen(true);
    if (reduced) {
      setStepBoth(RACE_STEPS);
      setLive(COMPLETE_LIVE);
      return;
    }
    playingRef.current = true;
    setPlaying(true);
    const tick = () => {
      if (!playingRef.current) return;
      const next = Math.min(RACE_STEPS, stepRef.current + 1);
      setStepBoth(next);
      if (next >= RACE_STEPS) {
        playingRef.current = false;
        setPlaying(false);
        timer.current = null;
        setLive(COMPLETE_LIVE);
        return;
      }
      setLive(stepLive(next));
      timer.current = window.setTimeout(tick, 170);
    };
    timer.current = window.setTimeout(tick, 160);
  };

  const resetRace = () => {
    if (stepRef.current === 0) return;
    stopPlaying();
    setOpen(false);
    setStepBoth(0);
    setLive(INITIAL_LIVE);
  };

  const gateOpen = open || step > 0;

  /* ---------------- matching check state ---------------- */

  const [links, setLinks] = useState<Record<PropId, JobId | null>>({
    ballast: null,
    governor: null,
    clock: null,
  });
  const [selected, setSelected] = useState<PropId | null>(null);
  const [dragLine, setDragLine] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);
  const [wrongPair, setWrongPair] = useState<{ prop: PropId; job: JobId } | null>(null);
  const [nudge, setNudge] = useState<string | null>(null);
  const [hookPos, setHookPos] = useState<Record<string, { x: number; y: number }>>({});

  const boardRef = useRef<HTMLDivElement>(null);
  const propRefs = useRef<Partial<Record<PropId, HTMLSpanElement | null>>>({});
  const jobRefs = useRef<Partial<Record<JobId, HTMLSpanElement | null>>>({});
  const dragRef = useRef<{ propId: PropId } | null>(null);
  const suppressClick = useRef(false);
  const wrongTimer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
      if (wrongTimer.current !== null) window.clearTimeout(wrongTimer.current);
    },
    []
  );

  const measure = () => {
    const board = boardRef.current;
    if (!board) return;
    const br = board.getBoundingClientRect();
    const next: Record<string, { x: number; y: number }> = {};
    (Object.keys(propRefs.current) as PropId[]).forEach((id) => {
      const el = propRefs.current[id];
      if (!el) return;
      const r = el.getBoundingClientRect();
      next[`p:${id}`] = { x: r.left + r.width / 2 - br.left, y: r.top + r.height / 2 - br.top };
    });
    (Object.keys(jobRefs.current) as JobId[]).forEach((id) => {
      const el = jobRefs.current[id];
      if (!el) return;
      const r = el.getBoundingClientRect();
      next[`j:${id}`] = { x: r.left + r.width / 2 - br.left, y: r.top + r.height / 2 - br.top };
    });
    setHookPos(next);
  };

  useEffect(() => {
    measure();
    const board = boardRef.current;
    const ro = new ResizeObserver(() => measure());
    if (board) ro.observe(board);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    measure();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [links]);

  const tryLink = (propId: PropId, jobId: JobId) => {
    if (links[propId]) return;
    if ((Object.values(links) as Array<JobId | null>).includes(jobId)) return;
    const prop = PROPS.find((p) => p.id === propId);
    const job = JOBS.find((j) => j.id === jobId);
    if (!prop || !job) return;
    if (ANSWERS[propId] === jobId) {
      const next: Record<PropId, JobId | null> = { ...links, [propId]: jobId };
      setLinks(next);
      setSelected(null);
      setNudge(null);
      setWrongPair(null);
      const jobLower = job.label.charAt(0).toLowerCase() + job.label.slice(1);
      setLive(`${prop.label} tied to: ${jobLower}`);
      return;
    }
    const msg = NUDGES[`${propId}|${jobId}`] ?? "";
    setNudge(msg);
    setLive(msg);
    if (!reduced) {
      setWrongPair({ prop: propId, job: jobId });
      if (wrongTimer.current !== null) window.clearTimeout(wrongTimer.current);
      wrongTimer.current = window.setTimeout(() => {
        wrongTimer.current = null;
        setWrongPair(null);
      }, 480);
    }
  };

  const chooseProp = (propId: PropId) => {
    if (links[propId]) return;
    setNudge(null);
    setWrongPair(null);
    setSelected((prev) => (prev === propId ? null : propId));
  };

  const chooseJob = (jobId: JobId) => {
    if ((Object.values(links) as Array<JobId | null>).includes(jobId)) return;
    if (!selected) return;
    tryLink(selected, jobId);
  };

  const startDrag = (e: ReactPointerEvent<HTMLSpanElement>, propId: PropId) => {
    if (links[propId]) return;
    const board = boardRef.current;
    const hook = propRefs.current[propId];
    if (!board || !hook) return;
    e.preventDefault();
    e.stopPropagation();
    suppressClick.current = true;
    const br = board.getBoundingClientRect();
    const hr = hook.getBoundingClientRect();
    const x1 = hr.left + hr.width / 2 - br.left;
    const y1 = hr.top + hr.height / 2 - br.top;
    dragRef.current = { propId };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* pointer capture not essential for tap fallback */
    }
    setSelected(propId);
    setNudge(null);
    setWrongPair(null);
    setDragLine({ x1, y1, x2: e.clientX - br.left, y2: e.clientY - br.top });
  };

  const moveDrag = (e: ReactPointerEvent<HTMLSpanElement>) => {
    if (!dragRef.current) return;
    const board = boardRef.current;
    if (!board) return;
    const br = board.getBoundingClientRect();
    setDragLine((prev) =>
      prev ? { ...prev, x2: e.clientX - br.left, y2: e.clientY - br.top } : prev
    );
  };

  const endDrag = (e: ReactPointerEvent<HTMLSpanElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    setDragLine(null);
    const target = document.elementFromPoint(e.clientX, e.clientY) as HTMLElement | null;
    const jobEl = target?.closest<HTMLElement>("[data-job-id]");
    const jobId = jobEl?.dataset.jobId as JobId | undefined;
    if (jobId) tryLink(drag.propId, jobId);
    window.setTimeout(() => {
      suppressClick.current = false;
    }, 0);
  };

  const cancelDrag = () => {
    dragRef.current = null;
    setDragLine(null);
    window.setTimeout(() => {
      suppressClick.current = false;
    }, 0);
  };

  const onPropClick = (propId: PropId) => {
    if (suppressClick.current) return;
    chooseProp(propId);
  };

  /* ---------------- derived render helpers ---------------- */

  const noteText =
    step >= 8
      ? "Ballast hits the floor first, then sails past it."
      : step >= 1
        ? "Warm-up makes the governed bead start behind Plain — then it overtakes."
        : "";

  const govSlope = step > 0 ? RACE.governed.w[step - 1] - 4 : -4;
  const spread = Math.max(0.2, Math.min(1, Math.abs(govSlope) / 4));
  const armAngle = 0.42 + spread * 0.72;
  const ballDX = Math.sin(armAngle) * 9.2;
  const ballDY = -7 - Math.cos(armAngle) * 8;
  const angle = clockAngle(step, RACE_STEPS);

  const buildTrail = (laneIdx: number) => {
    if (step <= 0) return null;
    const lane = LANE_DEFS[laneIdx].data;
    let d = "";
    const dots: Array<{ x: number; y: number }> = [];
    for (let k = 0; k <= step; k++) {
      const x = xOf(lane.w[k]);
      const y = yInLane(lane.loss[k], laneIdx);
      d += `${k === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
      if (k > 0) dots.push({ x, y });
    }
    return { d, dots };
  };

  const threads: Array<{ key: string; d: string }> = [];
  PROPS.forEach((p) => {
    const jid = links[p.id];
    if (!jid) return;
    const a = hookPos[`p:${p.id}`];
    const b = hookPos[`j:${jid}`];
    if (!a || !b) return;
    const dx = b.x - a.x;
    const d = `M${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + dx * 0.4).toFixed(1)} ${(a.y + 14).toFixed(1)}, ${(
      a.x +
      dx * 0.6
    ).toFixed(1)} ${(b.y + 14).toFixed(1)}, ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    threads.push({ key: `${p.id}-${jid}`, d });
  });

  let wrongD: string | null = null;
  if (wrongPair) {
    const a = hookPos[`p:${wrongPair.prop}`];
    const b = hookPos[`j:${wrongPair.job}`];
    if (a && b) {
      const dx = b.x - a.x;
      wrongD = `M${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + dx * 0.35).toFixed(1)} ${(a.y + 26).toFixed(
        1
      )}, ${(a.x + dx * 0.65).toFixed(1)} ${(b.y + 26).toFixed(1)}, ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    }
  }

  return (
    <div className="b4-root b4-ch6">
      <p className="b4-c6-handline b4-hand">Same valley, same twelve moves.</p>
      <div className="b4-c6-arena">
        <div className="b4-c6-canvas">
          <svg
            className="b4-c6-svg"
            viewBox={`0 0 ${G.W} ${G.H}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <defs>
              <linearGradient id="b4c6-wash" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0" stopColor="#B4842C" stopOpacity="0.34" />
                <stop offset="0.7" stopColor="#D9B15E" stopOpacity="0.2" />
                <stop offset="1" stopColor="#D9B15E" stopOpacity="0.1" />
              </linearGradient>
              <pattern id="b4c6-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(-38)">
                <line x1="0" y1="0" x2="0" y2="9" stroke="#B4842C" strokeWidth="1.05" opacity="0.48" />
              </pattern>
              {G.lanes.map((top, i) => (
                <clipPath key={i} id={`b4c6-laneclip-${i}`}>
                  <rect x={G.x0 - 4} y={top} width={G.W - G.x0 + 4} height={64} />
                </clipPath>
              ))}
            </defs>

            {/* lane dividers */}
            <line x1="14" y1="72" x2="598" y2="72" stroke="#6e675e" strokeWidth="1.3" strokeDasharray="5 5" opacity="0.55" />
            <line x1="14" y1="136" x2="598" y2="136" stroke="#6e675e" strokeWidth="1.3" strokeDasharray="5 5" opacity="0.55" />

            {/* floor line */}
            <line
              x1={xOf(4)}
              y1="8"
              x2={xOf(4)}
              y2="202"
              stroke="#6e675e"
              strokeWidth="1.4"
              strokeDasharray="2 4"
              opacity="0.5"
            />

            {/* three valley slopes */}
            {LANE_CURVES.map((d, i) => (
              <g key={i} clipPath={`url(#b4c6-laneclip-${i})`}>
                <path d={LANE_AREAS[i]} fill="url(#b4c6-wash)" />
                <path d={LANE_AREAS[i]} fill="url(#b4c6-hatch)" opacity="0.6" />
                <path d={d} fill="none" stroke="#8d6520" strokeWidth="2.3" strokeLinecap="round" />
              </g>
            ))}

            {/* wooden gate + brass latch bar */}
            <g className={`b4-c6-gate${gateOpen ? " is-open" : ""}`}>
              <rect x="52" y="4" width="9" height="196" rx="2" fill="#b08a5a" stroke="#23201c" strokeWidth="1.4" />
              <path d="M55 12 V192 M58 26 V160" fill="none" stroke="#8a6a40" strokeWidth="1" opacity="0.55" strokeLinecap="round" />
              <g className="b4-c6-gatebar">
                <rect x="61.5" y="10" width="5" height="188" rx="2.5" fill="#d9b15e" stroke="#6e521d" strokeWidth="1.3" />
                <circle cx="64" cy="15" r="3.2" fill="#efd58d" stroke="#6e521d" strokeWidth="1.2" />
                <circle cx="64" cy="102" r="2.5" fill="#b4842c" stroke="#6e521d" strokeWidth="1.2" />
              </g>
            </g>

            {/* trails and landing dots */}
            {LANE_DEFS.map((lane, laneIdx) => {
              const trail = buildTrail(laneIdx);
              if (!trail) return null;
              return (
                <g key={lane.id}>
                  <path
                    d={trail.d}
                    fill="none"
                    stroke={lane.color}
                    strokeWidth={laneIdx === 2 ? 2.2 : 1.8}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    opacity="0.9"
                  />
                  {trail.dots.map((pt, k) => (
                    <circle
                      key={k}
                      cx={pt.x}
                      cy={pt.y}
                      r="2.7"
                      fill="#23201c"
                      stroke="#fbf7ee"
                      strokeWidth="1"
                    />
                  ))}
                </g>
              );
            })}
          </svg>

          <span className="b4-c6-counter b4-hand">step {step} / 12</span>
          <span className="b4-c6-floorflag b4-hand" style={{ left: `${(xOf(4) / G.W) * 100}%` }}>
            <span className="b4-c6-flagicon" aria-hidden="true" />
            floor
          </span>

          {LANE_DEFS.map((lane, laneIdx) => {
            const w = lane.data.w[step];
            const loss = lane.data.loss[step];
            const hero = laneIdx === 2;
            return (
              <div
                key={lane.id}
                className={`b4-c6-lane is-${lane.id}`}
                style={
                  {
                    top: `${(G.lanes[laneIdx] / G.H) * 100}%`,
                    height: `${(G.laneH / G.H) * 100}%`,
                    "--lane-i": laneIdx,
                  } as CSSProperties
                }
              >
                <span className="b4-c6-lanetag b4-hand">{lane.tag}</span>

                {laneIdx === 1 && step >= 8 && step < 12 ? (
                  <span className="b4-c6-bestnote b4-hand" style={{ "--bx": xPct(RACE.ballast.w[8]) } as CSSProperties}>
                    best: 0.04
                  </span>
                ) : null}

                <span
                  className="b4-c6-bead"
                  style={{ "--bx": xPct(w), "--by": yPct(loss, laneIdx) } as CSSProperties}
                  aria-hidden="true"
                >
                  <span
                    className="b4-c6-beadinner"
                    key={`${lane.id}-${step}`}
                    style={{ "--lane-i": laneIdx } as CSSProperties}
                  >
                    <span className="b4-bead">
                      <span className="b4-bead-face" />
                    </span>
                    {laneIdx >= 1 ? <span className="b4-c6-ring" /> : null}
                    {laneIdx === 1 ? <span className="b4-c6-tag9 b4-hand">0.9</span> : null}
                    {hero ? (
                      <svg
                        className="b4-c6-gov"
                        viewBox="-14 -19 28 21"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <line x1="0" y1="0" x2="0" y2="-7" stroke="#6e521d" strokeWidth="1.6" strokeLinecap="round" />
                        <line
                          x1="0"
                          y1="-7"
                          x2={-ballDX}
                          y2={ballDY}
                          stroke="#b4842c"
                          strokeWidth="1.6"
                          strokeLinecap="round"
                        />
                        <line
                          x1="0"
                          y1="-7"
                          x2={ballDX}
                          y2={ballDY}
                          stroke="#b4842c"
                          strokeWidth="1.6"
                          strokeLinecap="round"
                        />
                        <circle cx={-ballDX} cy={ballDY} r="2.5" fill="#d9b15e" stroke="#6e521d" strokeWidth="1" />
                        <circle cx={ballDX} cy={ballDY} r="2.5" fill="#d9b15e" stroke="#6e521d" strokeWidth="1" />
                        <circle cx="0" cy="-7" r="1.7" fill="#e4c173" stroke="#6e521d" strokeWidth="1" />
                      </svg>
                    ) : null}
                  </span>
                </span>

                {step >= RACE_STEPS ? (
                  <span
                    className="b4-c6-result"
                    style={{ "--bx": xPct(w), "--by": yPct(loss, laneIdx) } as CSSProperties}
                  >
                    <RoundStamp tone={STAMP_INFO[laneIdx].tone} className="b4-c6-resultstamp">
                      {STAMP_INFO[laneIdx].label}
                    </RoundStamp>
                    <span className="b4-c6-resultloss b4-hand">loss {fmtLaneLoss(laneIdx, loss)}</span>
                  </span>
                ) : (
                  <span
                    className="b4-c6-losstag b4-hand"
                    style={{ "--bx": xPct(w), "--by": yPct(loss, laneIdx) } as CSSProperties}
                  >
                    loss {fmtLaneLoss(laneIdx, loss)}
                  </span>
                )}
              </div>
            );
          })}
        </div>

        {noteText ? <p className="b4-c6-note b4-hand">{noteText}</p> : null}

        <div className="b4-c6-clockwrap" aria-hidden="true">
          <div className="b4-c6-clockleft">
            <div className="b4-c6-clockchips b4-hand">
              <span>warm-up</span>
              <span>full stride</span>
              <span>cool-down</span>
            </div>
            <span className="b4-c6-biastag b4-hand">early readings scaled up (bias correction)</span>
          </div>
          <div className="b4-c6-clockright">
            <div className="b4-c6-clockface">
              <svg viewBox="0 0 100 100" className="b4-c6-clocksvg" focusable="false">
                <circle cx="50" cy="50" r="46" fill="#FBF7EE" stroke="#23201c" strokeWidth="3" />
                <circle cx="50" cy="50" r="41.5" fill="none" stroke="#d9b15e" strokeWidth="1.4" />
                {Array.from({ length: 12 }, (_, i) => {
                  const a = (i * 30 * Math.PI) / 180;
                  const x1 = 50 + Math.sin(a) * 37;
                  const y1 = 50 - Math.cos(a) * 37;
                  const x2 = 50 + Math.sin(a) * 42;
                  const y2 = 50 - Math.cos(a) * 42;
                  return (
                    <line
                      key={i}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke="#6e675e"
                      strokeWidth={i % 3 === 0 ? 2 : 1.1}
                      strokeLinecap="round"
                    />
                  );
                })}
                <text x="50" y="22" textAnchor="middle" dominantBaseline="middle" className="b4-c6-clocknum">
                  12
                </text>
                <text x="83" y="52" textAnchor="middle" dominantBaseline="middle" className="b4-c6-clocknum">
                  3
                </text>
                <text x="71" y="80" textAnchor="middle" dominantBaseline="middle" className="b4-c6-clocknum">
                  5
                </text>
                <g
                  className="b4-c6-clockhand"
                  style={{ transform: `rotate(${angle}deg)`, transformOrigin: "50px 50px" }}
                >
                  <line x1="50" y1="55" x2="50" y2="19" stroke="#23201c" strokeWidth="3.2" strokeLinecap="round" />
                  <path d="M47 22 L50 15 L53 22 Z" fill="#23201c" />
                </g>
                <circle cx="50" cy="50" r="4.2" fill="#d9b15e" stroke="#23201c" strokeWidth="1.6" />
              </svg>
            </div>
            <span className="b4-c6-clockcap b4-hand">clock = stride schedule</span>
          </div>
        </div>

        <div className="b4-c6-inset" aria-hidden="true">
          <span className="b4-c6-insetcaption b4-hand">its own ruler</span>
          <div className="b4-c6-dialrow">
            <div className="b4-c6-dial">
              <span className="b4-c6-knob" />
              <span className="b4-c6-ruler is-short">
                <span className="b4-c6-zigzag" />
                <span className="b4-c6-rulertag b4-hand">0.2×</span>
              </span>
              <span className="b4-c6-diallabel b4-hand">
                <span className="b4-c6-dialfull">dial A · short ruler 0.2×</span>
                <span className="b4-c6-dialshort">dial A: short ruler</span>
              </span>
            </div>
            <div className="b4-c6-dial">
              <span className="b4-c6-knob" />
              <span className="b4-c6-ruler is-long">
                <span className="b4-c6-calmline" />
                <span className="b4-c6-rulertag b4-hand">1.0×</span>
              </span>
              <span className="b4-c6-diallabel b4-hand">
                <span className="b4-c6-dialfull">dial B · long ruler 1.0×</span>
                <span className="b4-c6-dialshort">dial B: long ruler</span>
              </span>
            </div>
          </div>
        </div>

        <div className="b4-c6-actions">
          <button
            type="button"
            className={`b4-c6-btn b4-c6-btn-primary${gateOpen ? " is-open" : ""}`}
            disabled={playing || step >= RACE_STEPS}
            aria-busy={playing}
            aria-pressed={gateOpen}
            onClick={releaseGate}
          >
            <span className="b4-c6-latch" aria-hidden="true" />
            Release gate
          </button>
          <button
            type="button"
            className="b4-c6-btn"
            disabled={playing || step >= RACE_STEPS}
            onClick={oneMove}
          >
            One move
          </button>
          <button type="button" className="b4-c6-btn" disabled={step === 0} onClick={resetRace}>
            Reset
          </button>
        </div>
      </div>

      <p className="b4-c6-footnote b4-hand">toy race: hand-tuned settings</p>

      <section
        className="b4-c6-check"
        aria-label="Check yourself"
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            setSelected(null);
            setDragLine(null);
          }
        }}
      >
        <p className="b4-c6-checkprompt b4-hand">Tie each part to its job.</p>

        <div className="b4-c6-matchboard" ref={boardRef}>
          <svg className="b4-c6-threadsvg" aria-hidden="true" focusable="false">
            {threads.map((t) => (
              <path key={t.key} d={t.d} className="b4-c6-thread" />
            ))}
            {wrongD ? <path d={wrongD} className="b4-c6-thread is-wrong" /> : null}
            {dragLine ? (
              <line
                x1={dragLine.x1}
                y1={dragLine.y1}
                x2={dragLine.x2}
                y2={dragLine.y2}
                className="b4-c6-dragthread"
              />
            ) : null}
          </svg>

          <div className="b4-c6-col b4-c6-props">
            {PROPS.map((p) => {
              const linked = links[p.id] !== null;
              const isSel = selected === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  className={`b4-c6-part b4-c6-prop${isSel ? " is-selected" : ""}${linked ? " is-tied" : ""}`}
                  aria-pressed={isSel}
                  aria-disabled={linked}
                  onClick={() => onPropClick(p.id)}
                >
                  <span className="b4-c6-propdoodle">
                    <PropDoodle id={p.id} />
                  </span>
                  <span className="b4-c6-partlabel b4-hand">{p.label}</span>
                  {linked ? <MintTick className="b4-c6-parttick" /> : null}
                  <span
                    className={`b4-c6-hook is-right${linked ? " is-tied" : ""}`}
                    ref={(el) => {
                      propRefs.current[p.id] = el;
                    }}
                    onPointerDown={(e) => startDrag(e, p.id)}
                    onPointerMove={moveDrag}
                    onPointerUp={endDrag}
                    onPointerCancel={cancelDrag}
                    aria-hidden="true"
                  />
                </button>
              );
            })}
          </div>

          <div className="b4-c6-col b4-c6-jobs">
            {JOBS.map((j) => {
              const linkedProp = (Object.keys(links) as PropId[]).find((k) => links[k] === j.id);
              const linked = Boolean(linkedProp);
              return (
                <button
                  key={j.id}
                  type="button"
                  data-job-id={j.id}
                  className={`b4-c6-part b4-c6-job${linked ? " is-tied" : ""}${
                    selected && linked ? " is-locked" : ""
                  }`}
                  aria-disabled={linked}
                  onClick={() => chooseJob(j.id)}
                >
                  <span
                    className={`b4-c6-hook is-left${linked ? " is-tied" : ""}`}
                    ref={(el) => {
                      jobRefs.current[j.id] = el;
                    }}
                    aria-hidden="true"
                  />
                  <span className="b4-c6-jobtext">{j.label}</span>
                  {linked ? <MintTick className="b4-c6-parttick" /> : null}
                </button>
              );
            })}
          </div>
        </div>

        {nudge ? <p className="b4-c6-checknudge">{nudge}</p> : null}
      </section>

      <div className="b4-prose b4-c6-prose">
        <p>
          Ballast is momentum: a running average of recent slopes that carries the bead through flat spots and smooths
          jitter. The governor reads how hard each dial has been shoved and gives it its own ruler — short strides for
          jumpy dials, long for calm ones.
        </p>
        <p>
          The clock is the learning-rate schedule: warm-up opens the stride gently, then a slow cool-down eases the bead
          onto the floor. Ballast plus governor is the heart of Adam; the clock is set on top.
        </p>
        <Bridge>Enough theory. Take the one dial from page one and run the whole loop yourself.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
