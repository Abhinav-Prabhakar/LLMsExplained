import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import {
  REPLY_A,
  REPLY_B,
  REPLY_B_PINCH,
  REPLY_M,
  expectedScore,
} from "./data";
import { Tape } from "./parts";
import "./book.css";

const SCORES = [2.4, 3.4, 4.4];

interface Detent {
  draft: string;
  tagScore: string;
  p: [number, number, number];
}

const DETENTS: Detent[] = [
  { draft: REPLY_A, tagScore: "2.4", p: [0.75, 0.2, 0.05] },
  { draft: REPLY_M, tagScore: "3.4", p: [0.3, 0.5, 0.2] },
  { draft: REPLY_B, tagScore: "4.4", p: [0.05, 0.25, 0.7] },
  { draft: REPLY_B_PINCH, tagScore: "4.4", p: [0.01, 0.14, 0.85] },
];

const DIAL_ANGLES = [-45, -15, 15, 45];
const DIAL_LABELS = ["0 start", "1", "2", "3"];

const CX = 160;
const CY = 150;
const R = 104;

function gaugePoint(score: number, r: number) {
  const theta = Math.PI * (1 - score / 5);
  return { x: CX + r * Math.cos(theta), y: CY - r * Math.sin(theta), theta };
}

function handArc(r: number, wobble: number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 40; i += 1) {
    const s = (i / 40) * 5;
    const p = gaugePoint(s, r + Math.sin(i * 1.9) * wobble);
    pts.push(`${i === 0 ? "M" : "L"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`);
  }
  return pts.join(" ");
}

function trailPath(fromScore: number, toScore: number): string {
  const a = gaugePoint(fromScore, 90);
  const b = gaugePoint(toScore, 90);
  return `M${a.x.toFixed(1)} ${a.y.toFixed(1)} A90 90 0 0 1 ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
}

/* ---------- Stamp-the-blanks check ---------- */

type BlankId = "score" | "learn";

const BLANKS: { id: BlankId; correct: string; nudge: string }[] = [
  {
    id: "score",
    correct: "higher",
    nudge: "The dial leans toward scores that are higher.",
  },
  {
    id: "learn",
    correct: "comparisons",
    nudge: "The scorer never saw a rulebook — it saw graders' picks.",
  },
];

const STAMPS = ["higher", "lower", "comparisons", "rules"];
const REVEAL =
  "Right: higher scores, comparisons. The scorer is a learned stand-in, and the dial leans on it.";

function dialLabelPos(deg: number): CSSProperties {
  const rad = (deg * Math.PI) / 180;
  return {
    left: `${50 + Math.sin(rad) * 39.17}%`,
    top: `${56.31 - Math.cos(rad) * 45.63}%`,
  };
}

function DialMark({ deg, inner, outer }: { deg: number; inner: number; outer: number }) {
  const rad = (deg * Math.PI) / 180;
  const sin = Math.sin(rad);
  const cos = Math.cos(rad);
  return (
    <line
      x1={120 + inner * sin}
      y1={116 - inner * cos}
      x2={120 + outer * sin}
      y2={116 - outer * cos}
      stroke="#23201c"
      strokeWidth="2"
      strokeLinecap="round"
    />
  );
}

export default function Ch4() {
  const reduced = usePrefersReducedMotion();

  const [detent, setDetent] = useState(0);
  const detentRef = useRef(0);
  const [live, setLive] = useState("");

  const cur = DETENTS[detent];
  const expected = expectedScore(cur.p, SCORES);
  const expectedText = expected.toFixed(2);
  const full = Math.round(cur.p[2] * 100);
  const needleDeg = -90 + (expected / 5) * 180;
  const sftPoint = gaugePoint(2.7, 100);
  const sftOuter = gaugePoint(2.7, 111);
  const sftLabel = gaugePoint(2.7, 122);

  const go = (raw: number) => {
    const next = Math.max(0, Math.min(3, raw));
    if (next === detentRef.current) return;
    detentRef.current = next;
    setDetent(next);
    const d = DETENTS[next];
    const e = expectedScore(d.p, SCORES).toFixed(2);
    const f = Math.round(d.p[2] * 100);
    setLive(`Detent ${next}: expected score ${e}, full reply chance ${f}%.`);
  };

  /* ---------- Rotary dial drag ---------- */
  const faceRef = useRef<HTMLDivElement>(null);
  const dialDrag = useRef({ active: false, pid: -1 });
  const [draggingDial, setDraggingDial] = useState(false);

  const detentFromPointer = (clientX: number, clientY: number) => {
    const el = faceRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0) return null;
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * (116 / 206);
    const dx = clientX - cx;
    const dy = clientY - cy;
    if (Math.hypot(dx, dy) < 4) return null;
    const angle = (Math.atan2(dx, -dy) * 180) / Math.PI;
    let best = 0;
    let bestD = Infinity;
    DIAL_ANGLES.forEach((a, i) => {
      const diff = Math.abs(angle - a);
      if (diff < bestD) {
        bestD = diff;
        best = i;
      }
    });
    return best;
  };

  const onFaceDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== undefined && e.button !== 0) return;
    dialDrag.current = { active: true, pid: e.pointerId };
    setDraggingDial(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    const next = detentFromPointer(e.clientX, e.clientY);
    if (next !== null) go(next);
  };

  const onFaceMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dialDrag.current.active || e.pointerId !== dialDrag.current.pid) return;
    const next = detentFromPointer(e.clientX, e.clientY);
    if (next !== null) go(next);
  };

  const onFaceUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== dialDrag.current.pid) return;
    dialDrag.current.active = false;
    setDraggingDial(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const onFaceKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") next = detentRef.current + 1;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = detentRef.current - 1;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 3;
    if (next !== null) {
      e.preventDefault();
      go(next);
    }
  };

  const valuetext = `Detent ${detent}: expected score ${expectedText}, full reply chance ${full}%`;

  /* ---------- Stamp-the-blanks ---------- */

  const [picked, setPicked] = useState<string | null>(null);
  const [filled, setFilled] = useState<Record<BlankId, string | null>>({
    score: null,
    learn: null,
  });
  const [ghost, setGhost] = useState<{ blank: BlankId; stamp: string } | null>(null);
  const [nudge, setNudge] = useState<{ blank: BlankId; text: string } | null>(null);
  const [checkLive, setCheckLive] = useState("");
  const ghostTimer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (ghostTimer.current) window.clearTimeout(ghostTimer.current);
    },
    []
  );

  const allCorrect = BLANKS.every((b) => filled[b.id] === b.correct);

  const stampBlank = (blankId: BlankId) => {
    const blank = BLANKS.find((b) => b.id === blankId);
    if (!blank) return;
    if (!picked) {
      setCheckLive("Pick up a stamp first, then tap a blank.");
      return;
    }
    if (picked === blank.correct) {
      const next = { ...filled, [blankId]: picked };
      setFilled(next);
      setPicked(null);
      setNudge(null);
      setGhost(null);
      const done = BLANKS.every((b) => next[b.id] === b.correct);
      setCheckLive(
        done
          ? "Both blanks stamped. Right: higher scores, comparisons. The scorer is a learned stand-in, and the dial leans on it."
          : `Stamped “${picked}”. Correct.`
      );
    } else {
      setNudge({ blank: blankId, text: blank.nudge });
      setCheckLive(blank.nudge);
      setPicked(null);
      if (!reduced) {
        setGhost({ blank: blankId, stamp: picked });
        if (ghostTimer.current) window.clearTimeout(ghostTimer.current);
        ghostTimer.current = window.setTimeout(() => {
          setGhost(null);
          ghostTimer.current = null;
        }, 260);
      }
    }
  };

  const clearCheck = () => {
    if (ghostTimer.current) {
      window.clearTimeout(ghostTimer.current);
      ghostTimer.current = null;
    }
    setPicked(null);
    setFilled({ score: null, learn: null });
    setGhost(null);
    setNudge(null);
    setCheckLive("Card cleared.");
  };

  return (
    <div className="b6-root b6-ch4">
      <div className="b6-ch4-console">
        <div className="b6-ch4-platen">
          <span className="b6-hand b6-ch4-platenlabel">draft</span>
          <span className="b6-ch4-clip" aria-hidden="true" />
          <div className="b6-ch4-sheet">
            <span className="b6-hand b6-ch4-drafttag">this draft · {cur.tagScore}</span>
            <p key={detent} className="b6-ch4-drafttext">
              {cur.draft}
            </p>
            <div className="b6-ch4-chance">
              <span className="b6-hand b6-ch4-chancelabel">chance of the full reply</span>
              <div
                className="b6-ch4-track"
                role="img"
                aria-label={`Chance of the full reply: ${full}%`}
              >
                <span
                  className="b6-ch4-fill"
                  style={{ width: `${full}%` }}
                  aria-hidden="true"
                />
                <span
                  className="b6-ch4-chancedigit"
                  style={{ left: `clamp(21px, ${full}%, calc(100% - 21px))` }}
                  aria-hidden="true"
                >
                  {full}%
                </span>
              </div>
            </div>
          </div>
          <p className="b6-hand b6-ch4-platen-arrow">higher score, more likely preferred</p>
        </div>

        <div className="b6-ch4-gaugeblock">
          <div className="b6-ch4-gaugewrap">
            <svg
              viewBox="0 0 320 182"
              className="b6-ch4-gauge"
              aria-hidden="true"
              focusable="false"
            >
              <path
                d={handArc(98, 0)}
                fill="none"
                stroke="rgba(110,103,94,0.4)"
                strokeWidth="1.2"
                strokeLinecap="round"
              />
              <path
                d={handArc(R, 0.8)}
                fill="none"
                stroke="#23201c"
                strokeWidth="3"
                strokeLinecap="round"
              />
              {[0.5, 1.5, 2.5, 3.5, 4.5].map((s) => (
                <DialMark key={s} deg={((s / 5) * 180 - 90)} inner={103} outer={108} />
              ))}
              {[0, 1, 2, 3, 4, 5].map((s) => {
                const deg = (s / 5) * 180 - 90;
                const rad = (deg * Math.PI) / 180;
                const x1 = CX + 103 * Math.sin(rad);
                const y1 = CY - 103 * Math.cos(rad);
                const x2 = CX + 112 * Math.sin(rad);
                const y2 = CY - 112 * Math.cos(rad);
                const np = gaugePoint(s, 121);
                return (
                  <g key={s}>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke="#23201c"
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                    <text
                      x={np.x}
                      y={np.y + 3.5}
                      textAnchor="middle"
                      className="b6-ch4-gaugenum"
                    >
                      {s}
                    </text>
                  </g>
                );
              })}
              <text x={111} y={116} textAnchor="middle" className="b6-ch4-zone">
                weak
              </text>
              <text x={152} y={97} textAnchor="middle" className="b6-ch4-zone">
                fair
              </text>
              <text x={209} y={116} textAnchor="middle" className="b6-ch4-zone">
                strong
              </text>
              <line
                x1={sftOuter.x}
                y1={sftOuter.y}
                x2={sftPoint.x}
                y2={sftPoint.y}
                stroke="#23201c"
                strokeWidth="2"
                strokeLinecap="round"
              />
              <text x={sftLabel.x + 1} y={sftLabel.y - 3} className="b6-ch4-sftlabel">
                SFT start
              </text>
              {expected > 2.7 ? (
                <path
                  d={trailPath(2.7, expected)}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeDasharray="1 6"
                />
              ) : null}
              <g
                className="b6-ch4-needle"
                style={{ transform: `rotate(${needleDeg}deg)` }}
              >
                <rect x="153.5" y="136" width="13" height="17" rx="3.5" fill="#e9a9a0" stroke="#23201c" strokeWidth="1.6" />
                <rect x="155.2" y="127" width="9.6" height="10" fill="#cfc8b8" stroke="#23201c" strokeWidth="1.5" />
                <rect x="155.5" y="74" width="9" height="54" fill="#c8462f" stroke="#23201c" strokeWidth="1.6" />
                <line x1="155.5" y1="82" x2="164.5" y2="82" stroke="#23201c" strokeWidth="1.3" />
                <line x1="155.5" y1="120" x2="164.5" y2="120" stroke="#23201c" strokeWidth="1.3" />
                <polygon points="160,51 154.8,74 165.2,74" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" strokeLinejoin="round" />
                <polygon points="160,51 157.9,60 162.1,60" fill="#23201c" />
              </g>
              <circle cx="160" cy="150" r="6.5" fill="#f6d64a" stroke="#23201c" strokeWidth="1.8" />
              <circle cx="160" cy="150" r="1.8" fill="#23201c" />
              <path
                d="M58 158h204"
                stroke="rgba(35,32,28,0.42)"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
            {detent === 3 ? (
              <span className="b6-hand b6-ch4-topnote">top of the ladder — for now</span>
            ) : null}
          </div>
          <p className="b6-hand b6-ch4-gaugesource">trained on comparison slips (Ch 3)</p>
        </div>

        <div className="b6-ch4-odoblock">
          <span className="b6-hand b6-ch4-odolabel">expected score of policy</span>
          <div
            className="b6-ch4-odo"
            role="img"
            aria-label={`Expected score of policy: ${expectedText}`}
          >
            {expectedText.split("").map((ch, i) => (
              <span
                key={`${detent}-${i}`}
                className={`b6-ch4-ododigit${ch === "." ? " is-dot" : ""}`}
                aria-hidden="true"
              >
                {ch}
              </span>
            ))}
          </div>
        </div>

        <div className="b6-ch4-dialblock">
          <p className="b6-ch4-scorertab">
            scorer: learned from comparison slips — a stand-in for graders, not a truth meter
          </p>

          <div className="b6-ch4-dialwrap">
            <div
              ref={faceRef}
              className={`b6-ch4-dialface${draggingDial ? " is-dragging" : ""}`}
              role="slider"
              tabIndex={0}
              aria-label="Policy dial"
              aria-valuemin={0}
              aria-valuemax={3}
              aria-valuenow={detent}
              aria-valuetext={valuetext}
              onPointerDown={onFaceDown}
              onPointerMove={onFaceMove}
              onPointerUp={onFaceUp}
              onPointerCancel={onFaceUp}
              onKeyDown={onFaceKey}
            >
              <svg viewBox="0 0 240 206" className="b6-ch4-dialsvg" aria-hidden="true" focusable="false">
                <defs>
                  <radialGradient id="b6-ch4-brass" cx="36%" cy="30%" r="78%">
                    <stop offset="0" stopColor="#f8e7bb" />
                    <stop offset="0.58" stopColor="#ddb974" />
                    <stop offset="1" stopColor="#b78d4b" />
                  </radialGradient>
                </defs>
                <circle
                  cx="120"
                  cy="116"
                  r="66"
                  fill="none"
                  stroke="#23201c"
                  strokeWidth="1.8"
                  strokeDasharray="2.4 4.6"
                />
                <circle cx="120" cy="116" r="61" fill="url(#b6-ch4-brass)" stroke="#23201c" strokeWidth="2.2" />
                <circle cx="120" cy="116" r="53" fill="none" stroke="rgba(35,32,28,0.32)" strokeWidth="1.3" />
                {DIAL_ANGLES.map((a, i) => (
                  <g key={a}>
                    <DialMark deg={a} inner={46} outer={54} />
                    <circle
                      cx={120 + 50 * Math.sin((a * Math.PI) / 180)}
                      cy={116 - 50 * Math.cos((a * Math.PI) / 180)}
                      r="2.6"
                      fill={i === detent ? "#c8462f" : "#fbf7ee"}
                      stroke="#23201c"
                      strokeWidth="1.2"
                    />
                  </g>
                ))}
                <path
                  d="M41 153 A82 82 0 0 0 199 153"
                  fill="none"
                  stroke="#23201c"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
                <path
                  d="M199 153 l-1.5-8.5 M199 153 l8.2-2.6"
                  fill="none"
                  stroke="#23201c"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
                <text x="120" y="202" textAnchor="middle" className="b6-ch4-dialarrowtext">
                  more reward →
                </text>
                <g
                  className="b6-ch4-handle"
                  style={{ transform: `rotate(${DIAL_ANGLES[detent]}deg)` }}
                >
                  <rect
                    x="114.2"
                    y="66"
                    width="11.6"
                    height="46"
                    rx="5.4"
                    fill="#c8462f"
                    stroke="#23201c"
                    strokeWidth="1.8"
                  />
                  <circle cx="120" cy="64" r="9" fill="#f6d64a" stroke="#23201c" strokeWidth="1.8" />
                  <circle cx="120" cy="64" r="2.2" fill="#23201c" />
                </g>
                <circle cx="120" cy="116" r="14.5" fill="url(#b6-ch4-brass)" stroke="#23201c" strokeWidth="1.9" />
                <circle cx="120" cy="116" r="4.6" fill="#8f6a2b" stroke="#23201c" strokeWidth="1.3" />
              </svg>
            </div>
            {DIAL_ANGLES.map((a, i) => (
              <button
                key={a}
                type="button"
                className="b6-ch4-detentbtn"
                style={dialLabelPos(a)}
                aria-pressed={detent === i}
                aria-label={`Detent ${DIAL_LABELS[i]}`}
                onClick={() => go(i)}
              >
                <span className="b6-hand">{DIAL_LABELS[i]}</span>
              </button>
            ))}
          </div>

          <p className="b6-hand b6-ch4-dialnote">the dial = many small weight updates</p>

          <div className="b6-ch4-railfallback">
            <div className="b6-ch4-rail" role="group" aria-label="Policy dial detents">
              {DIAL_LABELS.map((label, i) => (
                <button
                  key={label}
                  type="button"
                  className="b6-ch4-railbtn"
                  aria-pressed={detent === i}
                  onClick={() => go(i)}
                >
                  {label}
                </button>
              ))}
            </div>
            <label htmlFor="b6-ch4-range" className="b6-sr">
              Policy dial
            </label>
            <input
              id="b6-ch4-range"
              type="range"
              className="b6-ch4-range"
              min={0}
              max={3}
              step={1}
              value={detent}
              aria-valuetext={valuetext}
              onChange={(e) => go(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="b6-ch4-routes">
          <Tape className="b6-ch4-routes-tape" />
          Routes: RLHF = scorer + RL nudges the policy · DPO = learn straight from chosen vs rejected
          pairs, no separate scorer. The dial stands for many small weight updates.
        </div>
      </div>

      {detent === 3 ? (
        <p className="b6-nudge b6-ch4-ladder">
          That's the top of the ladder on this tiny console. Next chapter: what happens when a policy
          chases a score too far?
        </p>
      ) : null}

      <p className="b6-sr" role="status" aria-live="polite">
        {live}
      </p>

      <div className="b6-ch4-bottom">
        <div className="b6-ch4-prosecol">
          <p className="b6-hand b6-ch4-handline">Picks become a scoreboard.</p>
          <p className="b6-bodytext b6-ch4-prose">
            First, train a reward model on the comparison slips. It reads a prompt and a draft and
            outputs a score: higher means more likely to be preferred. It is a learned stand-in for
            graders, not a truth meter. Then let the policy write drafts, score them, and adjust its
            weights toward higher scores. Two routes: RLHF trains this scorer and nudges with
            reinforcement learning; DPO skips the separate scorer and learns straight from chosen
            and rejected pairs.
          </p>
        </div>

        <div
          className="b6-ch4-check"
          onKeyDown={(e) => {
            if (e.key === "Escape" && picked) {
              e.preventDefault();
              setPicked(null);
              setCheckLive("Stamp put back.");
            }
          }}
        >
          <span className="b6-ch4-check-tape" aria-hidden="true" />
          <p className="b6-hand b6-ch4-checkprompt">Stamp the two blanks.</p>
          <div className="b6-ch4-loopcard">
            <p className="b6-ch4-cardline">
              The policy moves toward replies that score{" "}
              <button
                type="button"
                className={`b6-ch4-blank${filled.score ? " is-filled" : ""}`}
                aria-label={`Blank 1${filled.score ? `: ${filled.score}` : ", empty"}`}
                onClick={() => stampBlank("score")}
              >
                {filled.score ? (
                  <span className="b6-ch4-stampedtext">{filled.score}</span>
                ) : ghost?.blank === "score" ? (
                  <span className="b6-ch4-ghoststamp" aria-hidden="true">
                    {ghost.stamp}
                  </span>
                ) : (
                  <span className="b6-ch4-blankline" aria-hidden="true" />
                )}
              </button>
              .
            </p>
            <p className="b6-ch4-cardline">
              The scorer learned from human{" "}
              <button
                type="button"
                className={`b6-ch4-blank${filled.learn ? " is-filled" : ""}`}
                aria-label={`Blank 2${filled.learn ? `: ${filled.learn}` : ", empty"}`}
                onClick={() => stampBlank("learn")}
              >
                {filled.learn ? (
                  <span className="b6-ch4-stampedtext">{filled.learn}</span>
                ) : ghost?.blank === "learn" ? (
                  <span className="b6-ch4-ghoststamp" aria-hidden="true">
                    {ghost.stamp}
                  </span>
                ) : (
                  <span className="b6-ch4-blankline" aria-hidden="true" />
                )}
              </button>
              .
            </p>
          </div>

          <div className="b6-ch4-stamps" role="group" aria-label="Rubber stamps">
            {STAMPS.map((s) => (
              <button
                key={s}
                type="button"
                className="b6-ch4-stampbtn"
                aria-pressed={picked === s}
                onClick={() => setPicked((prev) => (prev === s ? null : s))}
              >
                {s}
              </button>
            ))}
          </div>

          <div className="b6-ch4-checkrow">
            <button type="button" className="b6-linkbtn b6-ch4-clear" onClick={clearCheck}>
              Clear
            </button>
            {picked ? (
              <span className="b6-ch4-pickednote">holding “{picked}” — tap a blank</span>
            ) : null}
          </div>

          {allCorrect ? (
            <p className="b6-ch4-reveal">{REVEAL}</p>
          ) : nudge ? (
            <p className="b6-ch4-checknudge">{nudge.text}</p>
          ) : null}
          <p className="b6-sr" role="status" aria-live="polite">
            {checkLive}
          </p>
        </div>
      </div>
    </div>
  );
}
