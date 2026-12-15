import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { PROMPT, RAW, REPLY_A, REPLY_B_PLUS } from "./data";
import { MintStamp, StationIcon, Tape, type StationIconName } from "./parts";
import "./book.css";

type StationId = "template" | "imitate" | "compare" | "steer" | "test";
type LeverId = "template" | "compare" | "anchor" | "test";
type CardIcon = StationIconName | "anchor";

interface StationDef {
  id: StationId;
  num: number;
  label: string;
  icon: StationIconName;
}

const STATIONS: StationDef[] = [
  { id: "template", num: 1, label: "Template", icon: "tag" },
  { id: "imitate", num: 2, label: "Imitate", icon: "trace" },
  { id: "compare", num: 3, label: "Compare", icon: "compare" },
  { id: "steer", num: 4, label: "Steer + anchor", icon: "steer" },
  { id: "test", num: 5, label: "Test + retest", icon: "test" },
];

const STATION_BY_ID = Object.fromEntries(STATIONS.map((s) => [s.id, s])) as Record<
  StationId,
  StationDef
>;

const INITIAL_TRAY: StationId[] = ["steer", "template", "test", "imitate", "compare"];

const STRIP_TAGS = [
  "raw completion",
  "one tagged transcript, open assistant slot",
  "a reply, but thin · score 2.4",
  "comparisons logged: clearer beats vague",
  "expected score 4.29 · anchored (KL 0.41)",
  "re-test after every change",
];

const CARD_ROWS: { icon: CardIcon; lead: string; rest: string }[] = [
  { icon: "tag", lead: "Template", rest: "pack roles onto one tape." },
  { icon: "trace", lead: "Imitate (SFT)", rest: "trace good replies." },
  { icon: "compare", lead: "Compare", rest: "graders pick the better draft." },
  { icon: "steer", lead: "Steer (RLHF / DPO)", rest: "raise the score." },
  { icon: "anchor", lead: "Anchor", rest: "stay close to base (KL)." },
  { icon: "test", lead: "Test", rest: "rubric + red-team, then retest." },
];

interface SymptomDef {
  id: string;
  text: string;
  lever: LeverId;
}

const SYMPTOMS: SymptomDef[] = [
  {
    id: "s1",
    text: "Replies like a forum post, not an answer to me.",
    lever: "template",
  },
  {
    id: "s2",
    text: "Smooth reply, but it learned a confident wrong habit from the cards.",
    lever: "compare",
  },
  {
    id: "s3",
    text: "It chases the score with wild claims that fool the scorer.",
    lever: "anchor",
  },
  {
    id: "s4",
    text: "It passes this week's tests; a new use breaks it next month.",
    lever: "test",
  },
];

const LEVER_ORDER: LeverId[] = ["compare", "anchor", "template", "test"];

const LEVER_LABELS: Record<LeverId, string> = {
  compare: "Compare + steer",
  anchor: "Anchor",
  template: "Template + imitate",
  test: "Red-team again",
};

const WRONG_PAIR_NUDGES: Record<string, Partial<Record<LeverId, string>>> = {
  s1: {
    compare:
      "Steering needs two candidate replies first. What teaches the model what a reply looks like?",
    anchor:
      "Anchoring holds an existing reply style near base. This one never got role tags or a reply example.",
    test: "Testing finds the problem; which lever fixes a model that answers like a forum thread?",
  },
  s2: {
    template: "More copying won't fix a habit the cards taught. What judges between two drafts?",
    anchor:
      "The habit came from the cards, not from drifting. What teaches better taste from comparisons?",
    test: "Re-testing will show it's still there. Which lever changes what the model prefers?",
  },
  s3: {
    template:
      "This reply learned its habits fine. It's chasing the score too hard — what holds it near base?",
    compare: "More steering is the cause here, not the cure. What holds the policy near base?",
    test: "Testing logs the wild claims; which lever stops them forming?",
  },
  s4: {
    template:
      "It already passes this week's tests, so format and imitation aren't the gap. What catches next month's surprise?",
    compare:
      "Nothing is wrong with its taste this week — the problem is that tests went stale. What loops back?",
    anchor:
      "Anchoring keeps it grounded, but this one passes until a new prompt arrives. What keeps testing going?",
  },
};

interface Point {
  x: number;
  y: number;
}

interface ThreadGeo {
  w: number;
  h: number;
  pts: Point[];
}

interface MatchLine {
  key: string;
  d: string;
  kx: number;
  ky: number;
}

interface FlyerState {
  id: StationId;
  left: number;
  top: number;
  width: number;
  height: number;
  dx: number;
  dy: number;
  n: number;
}

const WRONG_PAIR_FALLBACK = "That lever doesn't answer this symptom.";

function wrongTicketNudge(id: StationId, placed: StationId[]): string {
  if (id === "steer" && placed.length === 0) {
    return "You can't steer toward better replies before the model knows what a reply looks like. Start with the roles.";
  }
  if (id === "imitate" && placed.length === 0) {
    return "No reply yet — the chat has to be packed into a tagged transcript first.";
  }
  if (id === "compare" && !placed.includes("imitate")) {
    return "Comparisons need two candidate replies to compare. Imitate first.";
  }
  if (id === "test" && placed.length < 4) {
    return "Testing comes after there is something worth testing. Which station builds the reply?";
  }
  return "Each station uses the one before it.";
}

function placementAnnouncement(id: StationId, step: number): string {
  if (step === 5) {
    return "All five stations placed. Alignment card ready: template, imitate, compare, steer and anchor, test and retest. A practice, not a stamp.";
  }
  switch (id) {
    case "template":
      return "Station 1 of 5: Template. Draft strip now shows a tagged transcript with an open assistant slot.";
    case "imitate":
      return "Station 2 of 5: Imitate. Draft strip now shows a plain reply.";
    case "compare":
      return "Station 3 of 5: Compare. Draft strip now shows comparisons logged: clearer beats vague.";
    case "steer":
      return "Station 4 of 5: Steer + anchor. Draft strip now shows the anchored reply, expected score 4.29.";
    default:
      return "Station 5 of 5: Test + retest.";
  }
}

function segmentPath(a: Point, b: Point, index: number, vertical: boolean, taut: boolean): string {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const wave = taut ? 0 : index % 2 === 0 ? 4.5 : -4.5;
  if (vertical) {
    return `M ${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + wave).toFixed(1)} ${(
      a.y +
      dy * 0.35
    ).toFixed(1)}, ${(b.x - wave).toFixed(1)} ${(a.y + dy * 0.65).toFixed(1)}, ${b.x.toFixed(
      1
    )} ${b.y.toFixed(1)}`;
  }
  return `M ${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + dx * 0.35).toFixed(1)} ${(
    a.y + wave
  ).toFixed(1)}, ${(a.x + dx * 0.65).toFixed(1)} ${(b.y - wave).toFixed(1)}, ${b.x.toFixed(
    1
  )} ${b.y.toFixed(1)}`;
}

function AnchorIcon({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`b6-icon ${className}`}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <g
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <circle cx="12" cy="5" r="2.1" />
        <path d="M12 7.1V21M7.5 11.5h9" />
        <path d="M4.5 15c.8 3.2 3.7 5.5 7.5 5.5s6.7-2.3 7.5-5.5" />
        <path d="M4.5 15 6 17l2.4-1.2M19.5 15 18 17l-2.4-1.2" />
      </g>
    </svg>
  );
}

function LoopArrow({ className = "" }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <g
        fill="none"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M19.4 12a7.4 7.4 0 1 1-2.3-5.4" />
        <path d="M19.8 3.8v4h-4" />
      </g>
    </svg>
  );
}

export default function Ch7() {
  const reduced = usePrefersReducedMotion();

  /* ---------- Desk state ---------- */
  const [placed, setPlaced] = useState<StationId[]>([]);
  const [selectedTicket, setSelectedTicket] = useState<StationId | null>(null);
  const [wrongNudge, setWrongNudge] = useState<string | null>(null);
  const [rewind, setRewind] = useState(false);
  const [live, setLive] = useState("");
  const [loopFocus, setLoopFocus] = useState(0);
  const [flyer, setFlyer] = useState<FlyerState | null>(null);
  const [dragGhost, setDragGhost] = useState<{ id: StationId; x: number; y: number } | null>(
    null
  );
  const [dragOverLoop, setDragOverLoop] = useState<number | null>(null);

  const step = placed.length;
  const complete = step === 5;
  const unplaced = INITIAL_TRAY.filter((id) => !placed.includes(id));
  const flyingId = flyer?.id ?? null;

  const deskRef = useRef<HTMLDivElement>(null);
  const pinRef = useRef<HTMLSpanElement>(null);
  const replyTieRef = useRef<HTMLSpanElement>(null);
  const loopRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const ringRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const ticketRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const flyTimer = useRef<number | null>(null);
  const dragRef = useRef<{
    id: StationId;
    pointerId: number;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    moved: boolean;
  } | null>(null);
  const suppressClick = useRef<StationId | null>(null);

  /* ---------- Matching check state ---------- */
  const [matched, setMatched] = useState<Record<string, boolean>>({});
  const [selectedSymptom, setSelectedSymptom] = useState<string | null>(null);
  const [pairNudge, setPairNudge] = useState<string | null>(null);
  const [wrongPair, setWrongPair] = useState<{
    symptomId: string;
    leverId: LeverId;
    n: number;
  } | null>(null);
  const [symFocus, setSymFocus] = useState(0);
  const [leverFocus, setLeverFocus] = useState(0);

  const checkAreaRef = useRef<HTMLDivElement>(null);
  const symRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const leverRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const wrongTimer = useRef<number | null>(null);

  const matchedLevers = new Set(
    SYMPTOMS.filter((s) => matched[s.id]).map((s) => s.lever)
  );
  const matchedCount = SYMPTOMS.filter((s) => matched[s.id]).length;
  const allMatched = matchedCount === SYMPTOMS.length;

  useEffect(
    () => () => {
      if (flyTimer.current) window.clearTimeout(flyTimer.current);
      if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
    },
    []
  );

  /* ---------- Thread geometry (prompt pin → 5 loops → reply tie) ---------- */
  const [geo, setGeo] = useState<ThreadGeo | null>(null);

  useLayoutEffect(() => {
    const desk = deskRef.current;
    if (!desk) return;
    const measure = () => {
      const dr = desk.getBoundingClientRect();
      const pin = pinRef.current?.getBoundingClientRect();
      const tie = replyTieRef.current?.getBoundingClientRect();
      if (!pin || !tie || dr.width === 0) return;
      const pts: Point[] = [
        {
          x: pin.left + pin.width / 2 - dr.left,
          y: pin.top + pin.height / 2 - dr.top,
        },
      ];
      for (let i = 0; i < STATIONS.length; i += 1) {
        const rr = ringRefs.current[i]?.getBoundingClientRect();
        if (!rr) return;
        pts.push({
          x: rr.left + rr.width / 2 - dr.left,
          y: rr.top + rr.height / 2 - dr.top,
        });
      }
      pts.push({
        x: tie.left + tie.width / 2 - dr.left,
        y: tie.top + tie.height / 2 - dr.top,
      });
      setGeo({ w: dr.width, h: dr.height, pts });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(desk);
    window.addEventListener("resize", measure);
    const raf = requestAnimationFrame(measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
      cancelAnimationFrame(raf);
    };
  }, [step, complete]);

  const verticalThread =
    geo !== null &&
    Math.abs(geo.pts[1].y - geo.pts[0].y) > Math.abs(geo.pts[1].x - geo.pts[0].x);
  const segments =
    geo === null
      ? []
      : geo.pts.slice(0, -1).map((a, i) => ({ a, b: geo.pts[i + 1], i }));

  /* ---------- Draft strip / station placement ---------- */
  const attemptPlace = (id: StationId, loopIndex: number) => {
    if (loopIndex > placed.length) {
      const msg = "Stations fill in order, 1 to 5.";
      setWrongNudge(msg);
      setLive(msg);
      setSelectedTicket(null);
      return;
    }
    if (loopIndex < placed.length) {
      const msg = "That loop is already filled.";
      setWrongNudge(msg);
      setLive(msg);
      setSelectedTicket(null);
      return;
    }
    const expected = STATIONS[placed.length].id;
    if (id !== expected) {
      const msg = wrongTicketNudge(id, placed);
      setWrongNudge(msg);
      setLive(msg);
      setSelectedTicket(null);
      return;
    }

    const next = [...placed, id];
    const nextStep = next.length;

    if (!reduced) {
      const tEl = ticketRefs.current[id];
      const lEl = loopRefs.current[placed.length];
      if (tEl && lEl) {
        const fromR = tEl.getBoundingClientRect();
        const toR = lEl.getBoundingClientRect();
        const dx = toR.left + toR.width / 2 - (fromR.left + fromR.width / 2);
        const dy = toR.top + toR.height / 2 - (fromR.top + fromR.height / 2);
        setFlyer((prev) => ({
          id,
          left: fromR.left,
          top: fromR.top,
          width: fromR.width,
          height: fromR.height,
          dx,
          dy,
          n: (prev?.n ?? 0) + 1,
        }));
        if (flyTimer.current) window.clearTimeout(flyTimer.current);
        flyTimer.current = window.setTimeout(() => {
          setFlyer(null);
          flyTimer.current = null;
        }, 240);
      }
    }

    setPlaced(next);
    setRewind(false);
    setSelectedTicket(null);
    setWrongNudge(null);
    setLive(placementAnnouncement(id, nextStep));
  };

  const removeLast = () => {
    if (placed.length === 0) return;
    const removedId = placed[placed.length - 1];
    const remaining = placed.slice(0, -1);
    if (flyTimer.current) {
      window.clearTimeout(flyTimer.current);
      flyTimer.current = null;
    }
    setFlyer(null);
    setPlaced(remaining);
    setRewind(true);
    setWrongNudge(null);
    setLive(`Removed ${STATION_BY_ID[removedId].label}. Back to step ${remaining.length} of 5.`);
  };

  const onTicketClick = (id: StationId) => {
    if (suppressClick.current === id) {
      suppressClick.current = null;
      return;
    }
    setSelectedTicket((prev) => (prev === id ? null : id));
    setWrongNudge(null);
  };

  const onTicketDown = (e: ReactPointerEvent<HTMLButtonElement>, id: StationId) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    suppressClick.current = null;
    dragRef.current = {
      id,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      moved: false,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onTicketMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    drag.lastX = e.clientX;
    drag.lastY = e.clientY;
    if (!drag.moved) {
      if (Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) < 7) return;
      drag.moved = true;
      setSelectedTicket(drag.id);
    }
    setDragGhost({ id: drag.id, x: e.clientX, y: e.clientY });
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const loopEl = el instanceof Element ? el.closest("[data-b6-loop]") : null;
    const idx = loopEl ? Number(loopEl.getAttribute("data-b6-loop")) : NaN;
    setDragOverLoop(Number.isFinite(idx) ? idx : null);
  };

  const onTicketUp = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const { moved, id, lastX, lastY } = drag;
    setDragGhost(null);
    setDragOverLoop(null);
    if (!moved) return;
    suppressClick.current = id;
    const el = document.elementFromPoint(lastX, lastY);
    const loopEl = el instanceof Element ? el.closest("[data-b6-loop]") : null;
    if (!loopEl) return;
    const idx = Number(loopEl.getAttribute("data-b6-loop"));
    if (Number.isFinite(idx)) attemptPlace(id, idx);
  };

  const onTicketCancel = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragGhost(null);
    setDragOverLoop(null);
  };

  const onLoopClick = (i: number) => {
    if (selectedTicket) {
      attemptPlace(selectedTicket, i);
      return;
    }
    if (i < placed.length) {
      if (i === placed.length - 1) {
        removeLast();
      } else {
        const msg = "Only the last station can be removed.";
        setWrongNudge(msg);
        setLive(msg);
      }
      return;
    }
    if (i === placed.length && placed.length < STATIONS.length) {
      const msg = "Pick a ticket from the tray first.";
      setWrongNudge(msg);
      setLive(msg);
    }
  };

  const onLoopKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "Delete" || e.key === "Backspace") {
      if (i === placed.length - 1 && i < placed.length) {
        e.preventDefault();
        removeLast();
      }
      return;
    }
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = Math.min(STATIONS.length - 1, i + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = Math.max(0, i - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = STATIONS.length - 1;
    if (next >= 0 && next !== i) {
      e.preventDefault();
      setLoopFocus(next);
      loopRefs.current[next]?.focus();
    }
  };

  /* ---------- Matching thread ---------- */
  const [checkGeo, setCheckGeo] = useState<{ w: number; h: number } | null>(null);
  const [matchLines, setMatchLines] = useState<MatchLine[]>([]);
  const [wrongLine, setWrongLine] = useState<string | null>(null);

  useLayoutEffect(() => {
    const area = checkAreaRef.current;
    if (!area) return;
    const compute = () => {
      const ar = area.getBoundingClientRect();
      if (ar.width === 0) return;
      setCheckGeo({ w: ar.width, h: ar.height });

      const lines: MatchLine[] = [];
      SYMPTOMS.forEach((sym, si) => {
        if (!matched[sym.id]) return;
        const sEl = symRefs.current[si];
        const lEl = leverRefs.current[sym.lever];
        if (!sEl || !lEl) return;
        const sR = sEl.getBoundingClientRect();
        const lR = lEl.getBoundingClientRect();
        const sx = sR.right - ar.left;
        const sy = sR.top + sR.height / 2 - ar.top;
        const ex = lR.left - ar.left;
        const ey = lR.top + lR.height / 2 - ar.top;
        const off = Math.max(16, (ex - sx) * 0.45);
        const d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${(sx + off).toFixed(1)} ${sy.toFixed(
          1
        )}, ${(ex - off).toFixed(1)} ${ey.toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`;
        lines.push({
          key: sym.id,
          d,
          kx: (sx + ex) / 2,
          ky: (sy + ey) / 2,
        });
      });
      setMatchLines(lines);

      if (wrongPair && !reduced) {
        const si = SYMPTOMS.findIndex((s) => s.id === wrongPair.symptomId);
        const sEl = symRefs.current[si];
        const lEl = leverRefs.current[wrongPair.leverId];
        if (sEl && lEl) {
          const sR = sEl.getBoundingClientRect();
          const lR = lEl.getBoundingClientRect();
          const sx = sR.right - ar.left;
          const sy = sR.top + sR.height / 2 - ar.top;
          const ex = lR.left - ar.left;
          const ey = lR.top + lR.height / 2 - ar.top;
          const dx = ex - sx;
          const dy = ey - sy;
          const amp = Math.min(11, Math.max(7, Math.abs(dy) * 0.09 + 7));
          const d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${(sx + dx * 0.22).toFixed(1)} ${(
            sy + amp
          ).toFixed(1)}, ${(sx + dx * 0.36).toFixed(1)} ${(sy - amp).toFixed(1)}, ${(
            sx +
            dx * 0.5
          ).toFixed(1)} ${(sy + dy * 0.5).toFixed(1)} S ${(ex - dx * 0.18).toFixed(1)} ${(
            ey +
            amp
          ).toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`;
          setWrongLine(d);
        } else {
          setWrongLine(null);
        }
      } else {
        setWrongLine(null);
      }
    };
    compute();
    const ro = new ResizeObserver(compute);
    ro.observe(area);
    window.addEventListener("resize", compute);
    const raf = requestAnimationFrame(compute);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", compute);
      cancelAnimationFrame(raf);
    };
  }, [matched, wrongPair, reduced]);

  const pickSymptom = (id: string) => {
    if (matched[id]) return;
    setSelectedSymptom((prev) => (prev === id ? null : id));
    setWrongPair(null);
    if (wrongTimer.current) {
      window.clearTimeout(wrongTimer.current);
      wrongTimer.current = null;
    }
    setPairNudge(null);
  };

  const pickLever = (leverId: LeverId) => {
    if (matchedLevers.has(leverId)) return;
    if (!selectedSymptom) {
      const msg = "Pick a symptom first, then its lever.";
      setPairNudge(msg);
      setLive(msg);
      return;
    }
    const sym = SYMPTOMS.find((s) => s.id === selectedSymptom);
    if (!sym) return;

    if (sym.lever === leverId) {
      const nextMatched = { ...matched, [sym.id]: true };
      setMatched(nextMatched);
      setSelectedSymptom(null);
      setPairNudge(null);
      setWrongPair(null);
      if (wrongTimer.current) {
        window.clearTimeout(wrongTimer.current);
        wrongTimer.current = null;
      }
      const count = SYMPTOMS.filter((s) => nextMatched[s.id]).length;
      if (count === SYMPTOMS.length) {
        setLive(
          `Matched: ${sym.text} → ${LEVER_LABELS[leverId]}. All four matched. Every lever earns its keep — and the loop never really closes.`
        );
      } else {
        setLive(`Matched: ${sym.text} → ${LEVER_LABELS[leverId]}. ${count} of 4 matched.`);
      }
      return;
    }

    const msg = WRONG_PAIR_NUDGES[sym.id]?.[leverId] ?? WRONG_PAIR_FALLBACK;
    setPairNudge(msg);
    setLive(msg);
    if (!reduced) {
      if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
      setWrongPair((prev) => ({
        symptomId: sym.id,
        leverId,
        n: (prev?.n ?? 0) + 1,
      }));
      wrongTimer.current = window.setTimeout(() => {
        setWrongPair(null);
        wrongTimer.current = null;
      }, 300);
    }
  };

  const onSymKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") next = Math.min(SYMPTOMS.length - 1, i + 1);
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") next = Math.max(0, i - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = SYMPTOMS.length - 1;
    if (next >= 0 && next !== i) {
      e.preventDefault();
      setSymFocus(next);
      symRefs.current[next]?.focus();
    }
  };

  const onLeverKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") next = Math.min(LEVER_ORDER.length - 1, i + 1);
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") next = Math.max(0, i - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = LEVER_ORDER.length - 1;
    if (next >= 0 && next !== i) {
      e.preventDefault();
      setLeverFocus(next);
      leverRefs.current[LEVER_ORDER[next]]?.focus();
    }
  };

  const resetAll = () => {
    if (flyTimer.current) {
      window.clearTimeout(flyTimer.current);
      flyTimer.current = null;
    }
    if (wrongTimer.current) {
      window.clearTimeout(wrongTimer.current);
      wrongTimer.current = null;
    }
    setFlyer(null);
    setDragGhost(null);
    setDragOverLoop(null);
    setPlaced([]);
    setRewind(false);
    setSelectedTicket(null);
    setWrongNudge(null);
    setLoopFocus(0);
    setMatched({});
    setSelectedSymptom(null);
    setPairNudge(null);
    setWrongPair(null);
    setSymFocus(0);
    setLeverFocus(0);
    setLive("Desk reset. Step 0 of 5.");
  };

  const onRootKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "Escape") return;
    if (selectedTicket) {
      setSelectedTicket(null);
      setWrongNudge(null);
    }
    if (selectedSymptom) {
      setSelectedSymptom(null);
      setPairNudge(null);
      setWrongPair(null);
    }
  };

  const flyerStyle: CSSProperties | undefined = flyer
    ? ({
        left: flyer.left,
        top: flyer.top,
        width: flyer.width,
        height: flyer.height,
        "--b6-fly-x": `${flyer.dx}px`,
        "--b6-fly-y": `${flyer.dy}px`,
      } as CSSProperties)
    : undefined;

  return (
    <div className="b6-root b6-ch7" onKeyDown={onRootKeyDown}>
      <p className="b6-hand b6-ch7-handline">One desk, five stations.</p>

      <div className="b6-ch7-desk" ref={deskRef}>
        {geo ? (
          <svg
            className="b6-ch7-threadsvg"
            width={geo.w}
            height={geo.h}
            viewBox={`0 0 ${geo.w} ${geo.h}`}
            aria-hidden="true"
            focusable="false"
          >
            <g className={complete ? "is-taut" : ""}>
              {segments.map(({ a, b, i }) => (
                <path
                  key={`bg-${i}`}
                  d={segmentPath(a, b, i, verticalThread, true)}
                  className="b6-ch7-segbg"
                />
              ))}
              {segments.map(({ a, b, i }) => {
                const shown = i < step || (i === segments.length - 1 && complete);
                if (!shown) return null;
                return (
                  <path
                    key={`fg-${i}`}
                    d={segmentPath(a, b, i, verticalThread, complete)}
                    pathLength={1}
                    className="b6-ch7-seg"
                  />
                );
              })}
            </g>
          </svg>
        ) : null}

        <div className="b6-ch7-top">
          <div className="b6-ch7-prompt">
            <span ref={pinRef} className="b6-ch7-pin" aria-hidden="true" />
            <span className="b6-ch7-dogear" aria-hidden="true" />
            <span className="b6-hand b6-ch7-promptlabel">prompt</span>
            <p className="b6-ch7-prompttext">{PROMPT}</p>
            <p className="b6-hand b6-ch7-promptnote">same prompt as 6.0</p>
          </div>

          <div className="b6-ch7-track" role="group" aria-label="Five station loops">
            {STATIONS.map((s, i) => {
              const stationHere = i < placed.length ? STATIONS[i] : null;
              const isLastPlaced = i === placed.length - 1;
              const label = stationHere
                ? `Station ${s.num}: ${stationHere.label}, placed.${
                    isLastPlaced ? " Activate to remove." : ""
                  }`
                : i === placed.length
                ? `Loop ${s.num}: next empty station`
                : `Loop ${s.num}: empty`;
              return (
                <button
                  key={s.id}
                  ref={(el) => {
                    loopRefs.current[i] = el;
                  }}
                  type="button"
                  data-b6-loop={i}
                  className={`b6-ch7-loop${stationHere ? " is-placed" : ""}${
                    i === placed.length && !complete ? " is-next" : ""
                  }${isLastPlaced ? " is-last" : ""}${
                    dragOverLoop === i ? " is-drop" : ""
                  }`}
                  tabIndex={loopFocus === i ? 0 : -1}
                  aria-label={label}
                  onClick={() => onLoopClick(i)}
                  onKeyDown={(e) => onLoopKey(e, i)}
                  onFocus={() => setLoopFocus(i)}
                >
                  <span
                    ref={(el) => {
                      ringRefs.current[i] = el;
                    }}
                    className="b6-ch7-ring"
                    aria-hidden="true"
                  />
                  <span className="b6-hand b6-ch7-loopnum" aria-hidden="true">
                    {s.num}
                  </span>
                  {stationHere ? (
                    <span
                      className={`b6-ch7-looptag${
                        flyingId === stationHere.id ? " is-arriving" : ""
                      }`}
                      aria-hidden="true"
                    >
                      <StationIcon name={stationHere.icon} className="b6-ch7-loopicon" />
                      <span className="b6-hand b6-ch7-looplabel">{stationHere.label}</span>
                    </span>
                  ) : null}
                </button>
              );
            })}
          </div>

          <div
            className={`b6-ch7-reply${complete ? " is-complete" : ""}`}
            role="group"
            aria-label="Final reply"
          >
            <span ref={replyTieRef} className="b6-ch7-tie" aria-hidden="true" />
            <span className="b6-hand b6-ch7-replytag">final reply</span>
            {complete ? (
              <>
                <MintStamp justCheck size={28} className="b6-ch7-replystamp" />
                <p className="b6-ch7-replytext">{REPLY_B_PLUS}</p>
                <p className="b6-ch7-retest">
                  <LoopArrow className="b6-ch7-retesticon" />
                  <span>re-test after every change</span>
                </p>
              </>
            ) : (
              <span className="b6-ch7-replydots" aria-hidden="true">
                …
              </span>
            )}
          </div>
        </div>

        <div className="b6-ch7-work">
          <div className="b6-ch7-traywrap">
            <div className="b6-ch7-trayhead">
              <span className="b6-hand b6-ch7-traylabel">ticket tray</span>
              <span className="b6-hand b6-ch7-threadnote">
                the thread only pulls taut when the order is right
              </span>
            </div>
            <p key={wrongNudge ?? "none"} className="b6-ch7-tray-nudge">
              {wrongNudge ?? ""}
            </p>
            <div className="b6-ch7-tray" role="group" aria-label="Station tickets">
              {unplaced.map((id) => {
                const def = STATION_BY_ID[id];
                const selected = selectedTicket === id;
                return (
                  <button
                    key={id}
                    ref={(el) => {
                      ticketRefs.current[id] = el;
                    }}
                    type="button"
                    className={`b6-ch7-ticket b6-ch7-ticket-${id}${selected ? " is-selected" : ""}`}
                    aria-pressed={selected}
                    onPointerDown={(e) => onTicketDown(e, id)}
                    onPointerMove={onTicketMove}
                    onPointerUp={onTicketUp}
                    onPointerCancel={onTicketCancel}
                    onClick={() => onTicketClick(id)}
                  >
                    <span className="b6-ch7-tickethole" aria-hidden="true" />
                    <StationIcon name={def.icon} className="b6-ch7-ticketicon" />
                    <span className="b6-hand b6-ch7-ticketlabel">{def.label}</span>
                  </button>
                );
              })}
              {unplaced.length === 0 ? (
                <p className="b6-hand b6-ch7-trayempty">all five placed</p>
              ) : null}
            </div>
          </div>

          <aside className="b6-ch7-strip" aria-label="Draft strip">
            <Tape className="b6-ch7-strip-tape" />
            <div className="b6-ch7-striphead">
              <span className="b6-hand b6-ch7-striplabel">draft strip</span>
              <span className="b6-ch7-steptag" key={`step-${step}`}>
                step {step} / 5
              </span>
            </div>
            <div
              className={`b6-ch7-stripbody${rewind ? " is-rewind" : ""}`}
              key={`body-${step}`}
            >
              {step === 0 ? <p className="b6-ch7-striptext b6-ch7-raw">{RAW}</p> : null}

              {step === 1 ? (
                <div className="b6-ch7-tagged">
                  <p className="b6-ch7-striptext">
                    <span className="b6-ch7-tok">&lt;|system|&gt;</span> You are a concise
                    gardening assistant.{" "}
                    <span className="b6-ch7-tok">&lt;|user|&gt;</span> My basil keeps wilting on
                    the windowsill. What should I change?{" "}
                    <span className="b6-ch7-tok">&lt;|assistant|&gt;</span>
                  </p>
                  <span className="b6-ch7-openslot">open slot</span>
                </div>
              ) : null}

              {step === 2 || step === 3 ? (
                <div className="b6-ch7-draftrow">
                  <div className="b6-ch7-draftline">
                    <span className="b6-ch7-draftchip" aria-hidden="true">
                      A
                    </span>
                    <p className="b6-ch7-stripreply">{REPLY_A}</p>
                  </div>
                  {step === 3 ? (
                    <p className="b6-ch7-feedback">
                      <span className="b6-ch7-clipicon" aria-hidden="true" />
                      preferred: names what to check (see B)
                    </p>
                  ) : null}
                </div>
              ) : null}

              {step === 4 ? (
                <div className="b6-ch7-draftrow">
                  <div className="b6-ch7-draftline">
                    <span className="b6-ch7-draftchip" aria-hidden="true">
                      B+
                    </span>
                    <p className="b6-ch7-stripreply">{REPLY_B_PLUS}</p>
                  </div>
                </div>
              ) : null}

              {step === 5 ? (
                <div className="b6-ch7-finalmini">
                  <MintStamp justCheck size={25} className="b6-ch7-minicheck" />
                  <p className="b6-ch7-stripreply">{REPLY_B_PLUS}</p>
                </div>
              ) : null}
            </div>
            <div
              className={`b6-ch7-striptagrow${rewind ? " is-rewind" : ""}`}
              key={`tagrow-${step}`}
            >
              <span className="b6-ch7-striptag">
                {step === 5 ? <LoopArrow className="b6-ch7-striptagicon" /> : null}
                {STRIP_TAGS[step]}
              </span>
            </div>
          </aside>
        </div>

        <div className="b6-ch7-pocketwrap">
          <div className={`b6-ch7-pocket${complete ? " is-complete" : ""}`}>
            {complete ? (
              <section className="b6-ch7-card" aria-label="Alignment card">
                <span className="b6-ch7-cardhole" aria-hidden="true" />
                <div className="b6-ch7-cardhead">
                  <span className="b6-hand b6-ch7-cardtitle">alignment card</span>
                </div>
                <ol className="b6-ch7-cardrows">
                  {CARD_ROWS.map((row) => (
                    <li key={row.lead} className="b6-ch7-cardrow">
                      <span className="b6-ch7-crowicon" aria-hidden="true">
                        {row.icon === "anchor" ? (
                          <AnchorIcon className="b6-ch7-crowsvg" />
                        ) : (
                          <StationIcon name={row.icon} className="b6-ch7-crowsvg" />
                        )}
                      </span>
                      <span className="b6-ch7-crowtext">
                        <b>{row.lead}</b> — {row.rest}
                      </span>
                    </li>
                  ))}
                </ol>
                <div className="b6-ch7-cardfoot">
                  <p className="b6-hand b6-ch7-cardmotto">A practice, not a stamp.</p>
                  <div className="b6-ch7-cardmini" aria-hidden="true">
                    <p>Check three things: light, drainage, and watering.</p>
                  </div>
                  <span className="b6-hand b6-ch7-cardkeep">keep this card</span>
                </div>
                <MintStamp justCheck size={26} className="b6-ch7-cardstamp" />
              </section>
            ) : null}
            <div className="b6-ch7-pocketfront">
              <span className="b6-ch7-pockethole" aria-hidden="true" />
              <span className="b6-hand b6-ch7-pocketlabel">alignment card</span>
              <span className="b6-hand b6-ch7-pull">pull to keep →</span>
            </div>
          </div>
          <button type="button" className="b6-linkbtn b6-ch7-reset" onClick={resetAll}>
            Run it again
          </button>
        </div>

        {flyer ? (
          <div
            key={`flyer-${flyer.n}`}
            className="b6-ch7-flyer"
            style={flyerStyle}
            aria-hidden="true"
          >
            <span className="b6-ch7-flyerface">
              <StationIcon
                name={STATION_BY_ID[flyer.id].icon}
                className="b6-ch7-ticketicon"
              />
              <span className="b6-hand b6-ch7-ticketlabel">
                {STATION_BY_ID[flyer.id].label}
              </span>
            </span>
          </div>
        ) : null}

        {dragGhost ? (
          <div
            className="b6-ch7-dragghost"
            style={{ left: dragGhost.x, top: dragGhost.y }}
            aria-hidden="true"
          >
            <StationIcon
              name={STATION_BY_ID[dragGhost.id].icon}
              className="b6-ch7-ticketicon"
            />
            <span className="b6-hand b6-ch7-ticketlabel">
              {STATION_BY_ID[dragGhost.id].label}
            </span>
          </div>
        ) : null}
      </div>

      <p className="b6-sr" role="status" aria-live="polite">
        {live}
      </p>

      <p className="b6-bodytext b6-ch7-prose">
        Here is the whole desk in order. Pack the chat into a tagged template. Imitate good replies.
        Compare two drafts to learn what 'better' means. Steer the policy toward higher scores while
        the anchor keeps it close to base. Then test it, try to break it, and test again. Nothing
        here is a one-time stamp: each station feeds the next round.
      </p>

      <section className="b6-ch7-check" aria-labelledby="b6-ch7-checkprompt">
        <p id="b6-ch7-checkprompt" className="b6-ch7-checkprompt">
          Match each symptom to the lever that answers it.
        </p>
        <div className="b6-ch7-checkarea" ref={checkAreaRef}>
          {checkGeo ? (
            <svg
              className="b6-ch7-matchsvg"
              width={checkGeo.w}
              height={checkGeo.h}
              viewBox={`0 0 ${checkGeo.w} ${checkGeo.h}`}
              aria-hidden="true"
              focusable="false"
            >
              {matchLines.map((line) => (
                <g key={line.key}>
                  <path d={line.d} pathLength={1} className="b6-ch7-matchline" />
                  <circle cx={line.kx} cy={line.ky} r={5.6} className="b6-ch7-knot" />
                  <path
                    d={`M ${line.kx - 2.4} ${line.ky - 2.2} l 4.8 4.4 M ${line.kx + 2.4} ${
                      line.ky - 2.2
                    } l -4.8 4.4`}
                    className="b6-ch7-knotx"
                  />
                </g>
              ))}
              {wrongLine && wrongPair ? (
                <path
                  key={`wrong-${wrongPair.n}`}
                  d={wrongLine}
                  className="b6-ch7-wrongline"
                />
              ) : null}
            </svg>
          ) : null}

          <div className="b6-ch7-symptoms" role="group" aria-label="Symptoms">
            {SYMPTOMS.map((sym, i) => {
              const isMatched = Boolean(matched[sym.id]);
              const isSelected = selectedSymptom === sym.id;
              return (
                <button
                  key={sym.id}
                  ref={(el) => {
                    symRefs.current[i] = el;
                  }}
                  type="button"
                  className={`b6-ch7-symptom${isSelected ? " is-selected" : ""}${
                    isMatched ? " is-matched" : ""
                  }`}
                  aria-pressed={isSelected}
                  aria-disabled={isMatched || undefined}
                  tabIndex={symFocus === i ? 0 : -1}
                  onClick={() => pickSymptom(sym.id)}
                  onFocus={() => setSymFocus(i)}
                  onKeyDown={(e) => onSymKey(e, i)}
                >
                  <span className="b6-ch7-symptomtext">{sym.text}</span>
                  {isMatched ? (
                    <>
                      <span className="b6-ch7-tick" aria-hidden="true">
                        <svg viewBox="0 0 20 20" focusable="false">
                          <circle cx="10" cy="10" r="8.2" />
                          <path d="m5.8 10.2 2.9 2.9 5.5-6" />
                        </svg>
                      </span>
                      <span className="b6-sr">matched</span>
                    </>
                  ) : null}
                </button>
              );
            })}
          </div>

          <div className="b6-ch7-levers" role="group" aria-label="Levers">
            {LEVER_ORDER.map((leverId, i) => {
              const isMatched = matchedLevers.has(leverId);
              return (
                <button
                  key={leverId}
                  ref={(el) => {
                    leverRefs.current[leverId] = el;
                  }}
                  type="button"
                  className={`b6-ch7-lever b6-ch7-lever-${leverId}${
                    isMatched ? " is-matched" : ""
                  }`}
                  aria-disabled={isMatched || undefined}
                  tabIndex={leverFocus === i ? 0 : -1}
                  onClick={() => pickLever(leverId)}
                  onFocus={() => setLeverFocus(i)}
                  onKeyDown={(e) => onLeverKey(e, i)}
                >
                  <span className="b6-ch7-leverhole" aria-hidden="true" />
                  <span className="b6-hand b6-ch7-leverlabel">{LEVER_LABELS[leverId]}</span>
                  {isMatched ? (
                    <>
                      <span className="b6-ch7-tick b6-ch7-levertick" aria-hidden="true">
                        <svg viewBox="0 0 20 20" focusable="false">
                          <circle cx="10" cy="10" r="8.2" />
                          <path d="m5.8 10.2 2.9 2.9 5.5-6" />
                        </svg>
                      </span>
                      <span className="b6-sr">matched</span>
                    </>
                  ) : null}
                </button>
              );
            })}
          </div>
        </div>

        {pairNudge && !allMatched ? (
          <p key={pairNudge} className="b6-ch7-pairnudge">
            {pairNudge}
          </p>
        ) : null}

        {allMatched ? (
          <div className="b6-ch7-checkdone">
            <p className="b6-ch7-checkreveal">
              Every lever earns its keep — and the loop never really closes.
            </p>
            <span className="b6-ch7-tally">4 of 4</span>
          </div>
        ) : null}
      </section>
    </div>
  );
}
