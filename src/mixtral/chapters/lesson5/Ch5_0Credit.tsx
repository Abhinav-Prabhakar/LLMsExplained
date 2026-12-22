import { useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, ROUTER, softmaxAt } from "../../data";
import "./lesson.css";

const P = softmaxAt(1);
const TOKENS: readonly string[] = CANONICAL.tokens;
const TOP: readonly number[] = ROUTER.top;
const GATES: readonly number[] = ROUTER.gates;
const CREDITS: number[] = Array.from({ length: 8 }, (_, i) => {
  const slot = TOP.indexOf(i);
  return slot >= 0 ? GATES[slot] : 0;
});

const signed = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;

const LEDGER_RULES = [1, 34, 66, 98, 125].flatMap((y, i) =>
  roughLine(0, y, 560, y, {
    seed: `mx5-0-ledger-${i}`,
    stroke: "rgba(110, 103, 94, 0.55)",
    strokeWidth: 1.1,
    roughness: 1.5,
  })
);

const LEDGER_COLS = [1, 2, 3, 4, 5].flatMap((i) =>
  roughLine((560 / 6) * i, 2, (560 / 6) * i, 124, {
    seed: `mx5-0-ledger-col-${i}`,
    stroke: "rgba(110, 103, 94, 0.36)",
    strokeWidth: 1,
    roughness: 1.3,
  })
);

function cordPair(x1: number, y1: number, x2: number, y2: number, seed: string) {
  return [
    ...roughLine(x1 - 1.4, y1, x2 - 1.4, y2, {
      seed,
      stroke: "#C8462F",
      strokeWidth: 2.2,
      roughness: 1.1,
    }),
    ...roughLine(x1 + 1.4, y1, x2 + 1.4, y2, {
      seed: `${seed}-b`,
      stroke: "#C8462F",
      strokeWidth: 1.5,
      roughness: 1.1,
    }),
  ];
}

const CORDS_WIDE = [
  ...cordPair(225, 6, 25.5, 74, "mx5-0-cord-0"),
  ...cordPair(225, 6, 139.5, 74, "mx5-0-cord-2"),
];
const CORDS_NARROW = [
  ...cordPair(175, 6, 40.75, 74, "mx5-0-cord-0-n"),
  ...cordPair(175, 6, 219.75, 74, "mx5-0-cord-2-n"),
];

const STUBS = [0, 1].map((i) =>
  roughRect(2, 2, 132, 42, {
    seed: i === 0 ? "mx5-0-stub-a" : "mx5-0-stub-b",
    stroke: "#23201C",
    strokeWidth: 1.6,
    roughness: 1.6,
  })
);
const RINGS = [0, 1].map((t) =>
  roughEllipse(40, 18, 74, 32, {
    seed: `mx5-0-ring-${t}`,
    stroke: "#C8462F",
    strokeWidth: 2,
    roughness: 1.3,
  })
);
const NOTE_ARROW = roughArrow(3, 20, 31, 7, {
  seed: "mx5-0-arrow",
  stroke: "#C8462F",
  strokeWidth: 2,
});

const CHECKS = [
  { id: "zero", label: "Zero" },
  { id: "one", label: "One" },
  { id: "gate", label: "Its gate value" },
] as const;

const STATION_GRAD = P.map((v, i) => v - (i === 0 ? 1 : 0));
const REVEAL_ZERO = `Zero. Only the two chosen experts and their gates get blame; on the correct target the logit gradient is p − onehot = [${STATION_GRAD.map(
  (v) => v.toFixed(3)
).join(", ")}].`;
const NUDGE_ONE = "A gate of 1 would mean the expert handled the whole output; unchosen means weight 0.";
const NUDGE_GATE = `Unchosen experts have weight 0, so their gate share is 0. Only the two chosen gates (${GATES[0].toFixed(3)}, ${GATES[1].toFixed(3)}) carry blame.`;

const CREDIT_PY = `import numpy as np

logits = np.array([3.1, 2.5, 2.0, 1.5, 1.0, 0.2])
e = np.exp(logits - logits.max()); p = e / e.sum()
target = 0                                   # " station" is the right next token
dlogits = p.copy(); dlogits[target] -= 1.0   # ∂loss/∂logits = p - onehot
g = np.array([0.62245933, 0.37754067])       # gates from selected logits [2.1, 1.6]
print("dlogits:", np.round(dlogits, 3).tolist())
print("blame split: E0 gets g =", round(float(g[0]), 3), "| E2 gets 1-g =", round(float(g[1]), 3))
print("unchosen experts get 0.000; target gradient =", round(float(p[target] - 1), 3))`;

const CREDIT_OUT = `dlogits: [-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]
blame split: E0 gets g = 0.622 | E2 gets 1-g = 0.378
unchosen experts get 0.000; target gradient = -0.558`;

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg className={`mx5-tick ${className}`.trim()} viewBox="0 0 20 18" aria-hidden="true" focusable="false">
      <path className="mx5-tick-halo" d="M3 10 L8 15 L17 3" />
      <path className="mx5-tick-line" d="M3 10 L8 15 L17 3" />
    </svg>
  );
}

export default function Ch5_0Credit() {
  const [target, setTarget] = useState<0 | 1>(0);
  const [returned, setReturned] = useState(false);
  const [pulseSeq, setPulseSeq] = useState(0);
  const [checkPick, setCheckPick] = useState<"zero" | "one" | "gate" | null>(null);
  const [status, setStatus] = useState("Pick a target, then pass credit back.");
  const [feedback, setFeedback] = useState<string | null>(null);
  const [announceSeq, setAnnounceSeq] = useState(0);
  const [checkSeq, setCheckSeq] = useState(0);
  const firstChipRef = useRef<HTMLButtonElement>(null);
  const solved = checkPick === "zero";

  const dlogits = P.map((v, i) => v - (i === target ? 1 : 0));

  const pickTarget = (t: 0 | 1) => {
    setTarget(t);
    setReturned(false);
    setStatus(`Target "${TOKENS[t]}" selected; press "Pass credit back".`);
    setAnnounceSeq((s) => s + 1);
  };

  const passCredit = () => {
    setReturned(true);
    setPulseSeq((s) => s + 1);
    const d = P.map((v, i) => v - (i === target ? 1 : 0));
    setStatus(
      `dlogits for "${TOKENS[target]}": ${d.map((v) => v.toFixed(3)).join(", ")}; E0 gets ${GATES[0].toFixed(
        3
      )}, E2 gets ${GATES[1].toFixed(3)}; others 0.000`
    );
    setAnnounceSeq((s) => s + 1);
  };

  const resetLedger = () => {
    setTarget(0);
    setReturned(false);
    setStatus(`Target "${TOKENS[0]}" selected; ledger cleared.`);
    setAnnounceSeq((s) => s + 1);
  };

  const pickCheck = (id: "zero" | "one" | "gate") => {
    setCheckPick(id);
    setFeedback(id === "zero" ? REVEAL_ZERO : id === "one" ? NUDGE_ONE : NUDGE_GATE);
    setCheckSeq((s) => s + 1);
  };

  const cordClass = `mx5-0-cords ${returned ? "mx5-is-returned" : ""}`.trim();

  return (
    <div className="mx5-scene mx5-0">
      <div className="mx5-prose">
        <p>
          Cross-entropy scores one guess by the probability it gave the right token. Its gradient is <Py>p − 1</Py> at
          the target, <Py>p</Py> elsewhere.
        </p>
      </div>

      <section className="mx5-0-page" aria-label="Return ledger">
        <div className="mx5-0-top">
          <div className="mx5-0-strip">the train pulled into the ___</div>
          <div className="mx5-0-targets" role="group" aria-label="Target token">
            {[0, 1].map((t) => {
              const active = target === t;
              return (
                <button
                  key={t}
                  type="button"
                  className={`mx5-0-target${active ? " mx5-is-active" : ""}`}
                  aria-pressed={active}
                  aria-label={`"${TOKENS[t]}"`}
                  onClick={() => pickTarget(t as 0 | 1)}
                >
                  <svg
                    className="mx5-0-stubbg"
                    viewBox="0 0 136 46"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    {STUBS[t].map((p, j) => (
                      <path
                        key={j}
                        d={p.d}
                        fill="none"
                        stroke={p.stroke}
                        strokeWidth={p.strokeWidth}
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                  </svg>
                  {active && (
                    <span className="mx5-0-ribbon" aria-hidden="true">
                      target
                      <svg viewBox="0 0 14 12" aria-hidden="true" focusable="false">
                        <path d="M1.5 6.5 L5 10 L12.5 1.8" />
                      </svg>
                    </span>
                  )}
                  <span className="mx5-0-tokq">{`"${TOKENS[t]}"`}</span>
                </button>
              );
            })}
          </div>
        </div>

        {target === 1 && <p className="mx5-0-ask">what if the target were harbor?</p>}

        <div className="mx5-0-table">
          <div className="mx5-0-rowlabs" aria-hidden="true">
            <span />
            <span>p</span>
            <span>dlogit</span>
          </div>
          <div className="mx5-0-cols">
            <svg
              className="mx5-0-rules"
              viewBox="0 0 560 126"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {LEDGER_COLS.map((p, i) => (
                <path
                  key={`col-${i}`}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              {LEDGER_RULES.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            {TOKENS.map((tok, i) => {
              const active = target === i;
              return (
                <div key={tok} className={`mx5-0-col${active ? " mx5-is-target" : ""}`}>
                  <div className="mx5-0-th">
                    <span className="mx5-0-thtok">{`"${tok}"`}</span>
                    {active && (
                      <svg className="mx5-0-headcheck" viewBox="0 0 16 14" aria-hidden="true" focusable="false">
                        <path d="M2 7 L6 11 L14 2" />
                      </svg>
                    )}
                  </div>
                  <div className="mx5-0-pc">
                    <span className="mx5-0-mlab">p</span>
                    <span>{P[i].toFixed(3)}</span>
                  </div>
                  <div className="mx5-0-dc">
                    <span className="mx5-0-mlab">dlogit</span>
                    <span className="mx5-0-dval">
                      {returned ? signed(dlogits[i]) : "___"}
                    </span>
                    {active && (
                      <>
                        <svg
                          className="mx5-0-ring"
                          viewBox="0 0 80 36"
                          preserveAspectRatio="none"
                          aria-hidden="true"
                          focusable="false"
                        >
                          {RINGS[target].map((p, j) => (
                            <path
                              key={j}
                              d={p.d}
                              fill="none"
                              stroke={p.stroke}
                              strokeWidth={p.strokeWidth}
                              vectorEffect="non-scaling-stroke"
                            />
                          ))}
                        </svg>
                        <span className="mx5-0-minus">−1</span>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="mx5-0-notes">
          <span className="mx5-0-note mx5-0-note-target">
            <svg className="mx5-0-arrow" viewBox="0 0 36 26" aria-hidden="true" focusable="false">
              {NOTE_ARROW.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <span>
              target: p − 1 = {P[target].toFixed(3)} − 1 = {dlogits[target].toFixed(3)}
            </span>
          </span>
          <span className="mx5-0-note mx5-0-note-rest">not target: p − 0 = +p</span>
        </div>

        <p className="mx5-0-q">For one token, how much cross-entropy gradient reaches an unchosen expert?</p>

        <div className="mx5-0-board">
          <div className="mx5-0-slots-area">
            <div className="mx5-0-route">top-2 of 8</div>
            <div className="mx5-0-slots">
              <svg
                key={`wide-${returned ? "r" : "i"}-${pulseSeq}`}
                className={`${cordClass} mx5-0-cords-wide`}
                viewBox="0 0 450 76"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                {CORDS_WIDE.map((p, i) => (
                  <path
                    key={i}
                    className={`mx5-0-cord${i >= 2 ? " mx5-0-cord-2" : ""}`}
                    d={p.d}
                    fill="none"
                    stroke={p.stroke}
                    strokeWidth={p.strokeWidth}
                    pathLength={1}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </svg>
              <svg
                key={`narrow-${returned ? "r" : "i"}-${pulseSeq}`}
                className={`${cordClass} mx5-0-cords-narrow`}
                viewBox="0 0 350 76"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                {CORDS_NARROW.map((p, i) => (
                  <path
                    key={i}
                    className={`mx5-0-cord${i >= 2 ? " mx5-0-cord-2" : ""}`}
                    d={p.d}
                    fill="none"
                    stroke={p.stroke}
                    strokeWidth={p.strokeWidth}
                    pathLength={1}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </svg>
              {CREDITS.map((credit, i) => {
                const chosen = TOP.includes(i);
                const isBlankSlot = i === 6;
                return (
                  <div
                    key={i}
                    className={`mx5-0-slot${chosen ? " mx5-is-chosen" : ""}${isBlankSlot ? " mx5-is-blank" : ""}`}
                  >
                    {chosen && <span className="mx5-0-cordtag">{credit.toFixed(3)}</span>}
                    <span className="mx5-0-slotname">E{i}</span>
                    <span className="mx5-0-slot-tag">{chosen ? "chosen" : "not chosen"}</span>
                    {isBlankSlot ? (
                      <button
                        type="button"
                        className="mx5-0-blank"
                        aria-label="Blank credit in slot E6; choose a chip"
                        onClick={() => firstChipRef.current?.focus()}
                      >
                        {checkPick === null && <span className="mx5-0-pencil">___</span>}
                        {checkPick === "zero" && (
                          <>
                            <span className="mx5-0-blankval">0.000</span>
                            <Tick />
                          </>
                        )}
                        {checkPick === "one" && <span className="mx5-0-missans">One</span>}
                        {checkPick === "gate" && <span className="mx5-0-missans">Its gate value</span>}
                      </button>
                    ) : (
                      <span className={`mx5-0-credit${returned && credit === 0 ? " mx5-is-zero" : ""}`}>
                        {!returned ? (
                          <span className="mx5-0-pencil">—</span>
                        ) : (
                          <span key={pulseSeq} className="mx5-0-pop" style={{ animationDelay: `${i * 60}ms` }}>
                            {credit.toFixed(3)}
                          </span>
                        )}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mx5-0-checkrail">
            <div className="mx5-0-answers" role="group" aria-label="Answer chips">
              {CHECKS.map((c, idx) => (
                <button
                  key={c.id}
                  ref={idx === 0 ? firstChipRef : undefined}
                  type="button"
                  className={`mx5-0-chip${checkPick === c.id ? " mx5-is-picked" : ""}${
                    checkPick === c.id && c.id !== "zero" ? " mx5-is-miss" : ""
                  }`}
                  aria-pressed={checkPick === c.id}
                  onClick={() => pickCheck(c.id)}
                >
                  {c.label}
                </button>
              ))}
            </div>
            <MarginNote tone="red" className="mx5-0-margin">
              only 2 cords carry blame
            </MarginNote>
          </div>
        </div>
      </section>

      <div className="mx5-prose">
        <p>
          This token ran only two experts. E0 and E2 carry weights 0.622 and 0.378 and split the blame; the six unchosen
          slots keep weight zero, so no cross-entropy blame reaches them on this path.
        </p>
        <p>Pick a target and pass the credit back. Every candidate column fills, but only the two chosen cords pull.</p>
      </div>

      <div className="mx5-0-controls">
        <button type="button" className="doodle-btn mx5-0-pass" onClick={passCredit}>
          Pass credit back
        </button>
        <button type="button" className="mx5-textbtn" onClick={resetLedger}>
          Reset
        </button>
      </div>

      <div className="mx5-0-live" aria-live="polite" aria-atomic="false">
        <p className="mx5-0-status" key={`status-${announceSeq}`}>
          {status}
        </p>
        {feedback && (
          <p key={`fb-${checkSeq}`} className={`g-feedback mx5-0-fb ${solved ? "g-feedback-good" : "g-feedback-nudge"}`}>
            {feedback}
          </p>
        )}
      </div>

      <CodeBlock code={CREDIT_PY} label="credit.py" output={CREDIT_OUT} className="mx5-code" />
      <p className="mx5-bridge">Next: how a gate feels that pull.</p>
    </div>
  );
}
