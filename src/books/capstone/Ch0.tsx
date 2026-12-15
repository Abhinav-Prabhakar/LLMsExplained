import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CLOTH } from "./pocket";
import { MintTick, PartIcon, type PartIconKind } from "./parts";
import "./book.css";

interface Part {
  id: string;
  book: "01" | "02" | "03" | "04" | "05" | "06";
  name: string;
  ariaName: string;
  job: string;
  cloth: string;
  icon: PartIconKind;
  tilt: number;
}

const PARTS: Part[] = [
  { id: "attention", book: "01", name: "Attention", ariaName: "Attention", job: "gather", cloth: CLOTH["01"], icon: "arcs", tilt: -2.4 },
  { id: "pieces", book: "02", name: "Pieces & map", ariaName: "Pieces and map", job: "cut & index", cloth: CLOTH["02"], icon: "scissors", tilt: 3.2 },
  { id: "block", book: "03", name: "Block", ariaName: "Block", job: "think", cloth: CLOTH["03"], icon: "block", tilt: -3 },
  { id: "training", book: "04", name: "Training", ariaName: "Training", job: "proof & nudge", cloth: CLOTH["04"], icon: "loss", tilt: 2.2 },
  { id: "sampling", book: "05", name: "Sampling", ariaName: "Sampling", job: "pick", cloth: CLOTH["05"], icon: "fan", tilt: -1.6 },
  { id: "alignment", book: "06", name: "Alignment", ariaName: "Alignment", job: "reply & check", cloth: CLOTH["06"], icon: "reply", tilt: 3.8 },
];

interface Socket {
  id: string;
  label: string;
  short: string;
  job: string;
  ariaNeeds: string;
  needs: string;
  ghost: PartIconKind;
  nudge: string;
}

const SOCKETS: Socket[] = [
  {
    id: "feed",
    label: "Tape feed",
    short: "feed",
    job: "cut & index",
    ariaNeeds: "cuts and indexes",
    needs: "pieces",
    ghost: "scissors",
    nudge: "This slot cuts and indexes. That's the scissors-and-map part, not this one.",
  },
  {
    id: "gatherer",
    label: "Gatherer",
    short: "gather",
    job: "gather",
    ariaNeeds: "gathers",
    needs: "attention",
    ghost: "arcs",
    nudge: "This slot asks who looks at whom.",
  },
  {
    id: "block",
    label: "Block",
    short: "think",
    job: "think",
    ariaNeeds: "thinks",
    needs: "block",
    ghost: "block",
    nudge: "This slot is the two-shelf press: gather, think, add back.",
  },
  {
    id: "gauge",
    label: "Proofing gauge",
    short: "proof",
    job: "proof & nudge",
    ariaNeeds: "proofs and nudges",
    needs: "training",
    ghost: "loss",
    nudge: "This slot measures the miss and nudges the knobs.",
  },
  {
    id: "odds",
    label: "Odds tray",
    short: "pick",
    job: "pick",
    ariaNeeds: "picks",
    needs: "sampling",
    ghost: "fan",
    nudge: "This slot turns scores into a pick.",
  },
  {
    id: "reply",
    label: "Reply clip",
    short: "reply",
    job: "reply & check",
    ariaNeeds: "replies and checks",
    needs: "alignment",
    ghost: "reply",
    nudge: "This slot wraps a prompt and checks the reply.",
  },
];

const CHIPS = [
  { id: "attention", label: "01 Attention" },
  { id: "pieces", label: "02 Pieces & map" },
  { id: "block", label: "03 Block" },
  { id: "training", label: "04 Training" },
  { id: "sampling", label: "05 Sampling" },
  { id: "alignment", label: "06 Alignment" },
];

/** Pure helper: can `partId` seat in `socketId`? */
export function seat(
  partId: string | null,
  socketId: string,
  seated: Record<string, string>
): { ok: boolean; nudge?: string; done: boolean } {
  const socket = SOCKETS.find((s) => s.id === socketId);
  if (!socket || seated[socketId]) return { ok: false, done: Object.keys(seated).length === PARTS.length };
  if (!partId || socket.needs !== partId) return { ok: false, nudge: socket.nudge, done: false };
  const next = { ...seated, [socketId]: partId };
  return { ok: true, done: Object.keys(next).length === PARTS.length };
}

const CHECK_REVEAL =
  "Attention gathers; the MLP half of Book 03's block thinks. Book 03 wraps both in norm and a shortcut.";
const CHECK_NUDGE =
  "One of those is right. Gathering comes from Book 01; thinking lives inside Book 03's block.";

export default function Ch0() {
  const [selected, setSelected] = useState<string | null>(null);
  const [seated, setSeated] = useState<Record<string, string>>({});
  const [hint, setHint] = useState("Pick a part from the tray.");
  const [shakeId, setShakeId] = useState<string | null>(null);
  const [picks, setPicks] = useState<string[]>([]);
  const [checkMsg, setCheckMsg] = useState<"" | "correct" | "wrong" | "limit">("");
  const [resetTick, setResetTick] = useState(0);

  const partRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const pressRef = useRef<HTMLDivElement>(null);
  const shakeTimer = useRef<number | null>(null);

  const count = Object.keys(seated).length;
  const done = count === PARTS.length;

  useEffect(() => () => {
    if (shakeTimer.current) window.clearTimeout(shakeTimer.current);
  }, []);

  useEffect(() => {
    if (resetTick > 0) partRefs.current[PARTS[0].id]?.focus();
  }, [resetTick]);

  function togglePart(id: string) {
    if (selected === id) {
      setSelected(null);
      setHint("Pick a part from the tray.");
    } else {
      setSelected(id);
      setHint("Now tap its socket.");
    }
  }

  function handleSocket(socketId: string) {
    const socket = SOCKETS.find((s) => s.id === socketId);
    if (!socket || seated[socketId]) return;
    if (!selected) {
      setHint("Pick a part from the tray.");
      return;
    }
    const result = seat(selected, socketId, seated);
    if (!result.ok) {
      setHint(result.nudge ?? "Pick a part from the tray.");
      setShakeId(socketId);
      if (shakeTimer.current) window.clearTimeout(shakeTimer.current);
      shakeTimer.current = window.setTimeout(() => setShakeId(null), 340);
      return;
    }
    const nextSeated = { ...seated, [socketId]: selected };
    setSeated(nextSeated);
    setSelected(null);
    if (result.done) {
      setHint("All six parts seated. The press is ready.");
      pressRef.current?.focus();
    } else {
      const n = Object.keys(nextSeated).length;
      setHint(`Seated: ${n} of 6.`);
      const nextPart = PARTS.find((p) => !Object.values(nextSeated).includes(p.id));
      if (nextPart) partRefs.current[nextPart.id]?.focus();
    }
  }

  function resetBench() {
    setSeated({});
    setSelected(null);
    setHint("Pick a part from the tray.");
    setShakeId(null);
    setResetTick((t) => t + 1);
  }

  function onBenchKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Escape" && selected) {
      setSelected(null);
      setHint("Pick a part from the tray.");
    }
  }

  function togglePick(id: string) {
    if (picks.includes(id)) {
      const next = picks.filter((x) => x !== id);
      setPicks(next);
      setCheckMsg("");
      return;
    }
    if (picks.length >= 2) {
      setCheckMsg("limit");
      return;
    }
    const next = [...picks, id];
    setPicks(next);
    if (next.length === 2) {
      const good = next.includes("attention") && next.includes("block");
      setCheckMsg(good ? "correct" : "wrong");
    } else {
      setCheckMsg("");
    }
  }

  const remaining = PARTS.filter((p) => !Object.values(seated).includes(p.id));

  return (
    <div className="b7-ch b7-bench" onKeyDown={onBenchKeyDown}>
      <div className="b7-bench-copy">
        <p className="b7-handline">Six parts. One pocket press. No spare screws.</p>
        <p className="b7-body">
          Books 01 to 06 each handed you a working part. Alone, each does one job. Bolted into the charcoal
          frame, they carry a strip from paper tape to a picked piece. Pick up a part, then tap the socket
          whose job matches it. Seat all six and the press wakes up.
        </p>
      </div>

      <div className="b7-bench-tray" role="group" aria-label="Parts bin">
        <p className="b7-bench-tray-label">Parts bin</p>
        <div className="b7-bench-slips">
          {remaining.map((p) => (
            <button
              key={p.id}
              ref={(el) => {
                partRefs.current[p.id] = el;
              }}
              type="button"
              className={`b7-bench-slip${selected === p.id ? " is-selected" : ""}`}
              style={{ "--b7-cloth": p.cloth, "--b7-tilt": `${p.tilt}deg` } as CSSProperties}
              aria-pressed={selected === p.id}
              aria-label={`Book ${p.book} part: ${p.ariaName}. Job: ${p.job}.`}
              onClick={() => togglePart(p.id)}
            >
              <span className="b7-bench-slip-band" aria-hidden="true" />
              <span className="b7-bench-slip-icon" aria-hidden="true">
                <PartIcon kind={p.icon} />
              </span>
              <span className="b7-bench-slip-text">
                <span className="b7-bench-slip-top">
                  <span className="b7-bench-slip-book">{p.book}</span> {p.name}
                </span>
                <span className="b7-bench-slip-job">· {p.job}</span>
              </span>
            </button>
          ))}
          {remaining.length === 0 && (
            <p className="b7-bench-tray-empty" aria-hidden="true">
              All parts seated.
            </p>
          )}
        </div>
      </div>

      <div
        className={`b7-bench-press${done ? " is-done" : ""}`}
        ref={pressRef}
        tabIndex={-1}
        role="group"
        aria-label="Pocket Press chassis"
      >
        <div className={`b7-bench-chassis${done ? " is-done" : ""}`}>
          <div className="b7-bench-belt" aria-hidden="true" />

          <div className="b7-bench-crankart" aria-hidden="true">
            <svg viewBox="0 0 48 48" focusable="false">
              <circle cx="24" cy="24" r="15" className="b7-bench-crank-hub" />
              <circle cx="24" cy="24" r="5" className="b7-bench-crank-pin" />
              <path d="M24 24L39 11" className="b7-bench-crank-arm" />
              <circle cx="39" cy="11" r="6" className="b7-bench-crank-knob" />
            </svg>
          </div>

          <div className="b7-bench-dialart" aria-hidden="true">
            <svg viewBox="0 0 54 54" focusable="false">
              <circle cx="27" cy="27" r="21" className="b7-bench-dial-face" />
              <path d="M12 22l3 2M42 22l-3 2M27 10v4" className="b7-bench-dial-ticks" />
              <path d="M27 27L36 19" className="b7-bench-dial-needle" />
              <circle cx="27" cy="27" r="3" className="b7-bench-dial-cap" />
            </svg>
          </div>

          <div className="b7-bench-flagart" aria-hidden="true">
            <span className="b7-bench-pole" />
            <svg className="b7-bench-flag" viewBox="0 0 34 24" focusable="false">
              <path d="M2 2h30l-7 10 7 10H2z" />
            </svg>
            <svg className="b7-bench-sparks" viewBox="0 0 30 18" focusable="false">
              <path d="M4 14l4-5M18 12l3-6" />
            </svg>
          </div>

          <div className="b7-bench-sockets" role="group" aria-label="Empty sockets">
            {SOCKETS.map((s) => {
              const partId = seated[s.id];
              const part = PARTS.find((p) => p.id === partId);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`b7-bench-socket b7-bench-sock-${s.id}${part ? " is-filled" : ""}${
                    shakeId === s.id ? " is-shaking" : ""
                  }`}
                  style={part ? ({ "--b7-cloth": part.cloth } as CSSProperties) : undefined}
                  aria-label={
                    part
                      ? `${s.label} socket. Filled: Book ${part.book} ${part.ariaName}.`
                      : `${s.label} socket. Needs the part that ${s.ariaNeeds}.`
                  }
                  disabled={done}
                  onClick={() => handleSocket(s.id)}
                >
                  {part ? (
                    <span key={part.id} className="b7-bench-sock-filled">
                      <span className="b7-bench-sock-well" aria-hidden="true">
                        <PartIcon kind={part.icon} />
                      </span>
                      <span className="b7-bench-sock-name">{part.name}</span>
                      <span className="b7-bench-tickbadge" aria-hidden="true">
                        <svg viewBox="0 0 16 16" focusable="false">
                          <path d="M3.5 8.4l3 3 6-6.5" />
                        </svg>
                      </span>
                    </span>
                  ) : (
                    <>
                      <span className="b7-bench-ghost" aria-hidden="true">
                        <PartIcon kind={s.ghost} />
                      </span>
                      <span className="b7-bench-sock-long">
                        {s.label}
                        <span className="b7-bench-sock-job"> · {s.job}</span>
                      </span>
                      <span className="b7-bench-sock-short">{s.short}</span>
                    </>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        <div className={`b7-bench-mouth${done ? " is-done" : ""}`} aria-hidden={!done}>
          <span className="b7-bench-teststrip">the cat sat on the → mat</span>
          <span className="b7-bench-readynote">Ready to turn the crank.</span>
        </div>

        <div className="b7-bench-plate">
          <span className="b7-bench-rivet b7-bench-rivet-tl" aria-hidden="true" />
          <span className="b7-bench-rivet b7-bench-rivet-tr" aria-hidden="true" />
          <span className="b7-bench-rivet b7-bench-rivet-bl" aria-hidden="true" />
          <p className="b7-bench-plate-text">
            POCKET GPT · 96 pieces · 8 seats · 24 wide · 2 blocks · 3 heads · 12,288 knobs
          </p>
          <span className="b7-bench-curl">48 hidden</span>
        </div>
      </div>

      <div className="b7-bench-counter">
        <div className="b7-bench-nut" aria-hidden="true">
          <svg viewBox="0 0 76 76" focusable="false">
            <path d="M38 4l29 16.5v35L38 72 9 55.5v-35z" className="b7-bench-nut-body" />
            <circle cx="38" cy="38" r="19" className="b7-bench-nut-hole" />
            <g className="b7-bench-nut-ticks">
              {[0, 1, 2, 3, 4, 5].map((i) => (
                <circle
                  key={i}
                  cx={38 + 26 * Math.cos((-90 + i * 60) * (Math.PI / 180))}
                  cy={38 + 26 * Math.sin((-90 + i * 60) * (Math.PI / 180))}
                  r="2.6"
                  className={i < count ? "is-on" : ""}
                />
              ))}
            </g>
          </svg>
          <span className="b7-bench-nut-count" key={count}>
            {count} / 6
          </span>
        </div>
        <div className="b7-bench-counter-text">
          <p className="b7-bench-seated-label">
            <span className="b7-bench-seated-num" key={`n-${count}`}>
              {count}
            </span>{" "}
            / 6 seated
          </p>
          <p className="b7-bench-hint" role="status" aria-live="polite">
            {hint}
          </p>
          {count > 0 && (
            <button type="button" className="b7-textbtn b7-bench-reset" onClick={resetBench}>
              Reset bench
            </button>
          )}
        </div>
      </div>

      <div className="b7-bench-receipt">
        <p className="b7-bench-receipt-label" aria-hidden="true">
          check yourself
        </p>
        <p className="b7-bench-check-prompt">
          A block has two working halves. Tap the half that gathers (Book 01), and the half that thinks (Book 03).
        </p>
        <div className="b7-bench-chips" role="group" aria-label="Block halves">
          {CHIPS.map((c) => (
            <button
              key={c.id}
              type="button"
              className="b7-bench-chip"
              aria-pressed={picks.includes(c.id)}
              onClick={() => togglePick(c.id)}
            >
              {c.label}
            </button>
          ))}
        </div>
        <p className="b7-bench-check-msg" role="status" aria-live="polite">
          {checkMsg === "correct" && (
            <>
              <MintTick className="b7-inline-tick" /> {CHECK_REVEAL}
            </>
          )}
          {checkMsg === "wrong" && CHECK_NUDGE}
          {checkMsg === "limit" && "Two rings is plenty — unring one first."}
        </p>
      </div>

      <p className="b7-bridge">Six parts seated. Now turn the crank and follow a strip.</p>
    </div>
  );
}
