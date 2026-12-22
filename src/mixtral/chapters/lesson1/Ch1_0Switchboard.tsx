import { useState, type CSSProperties } from "react";
import { ROUTER, softmax } from "../../data";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { RoughG, Tick } from "./parts";
import "./lesson.css";

const PY_SWITCHBOARD = `import numpy as np

logits = np.array([2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1])  # one token, 8 experts
top2 = np.argsort(-logits)[:2]                                  # pick the two best
z = logits[top2]
e = np.exp(z - z.max())
gates = e / e.sum()                                             # softmax over top-2 only
print(top2, np.round(gates, 3))`;

const OUT_SWITCHBOARD = `[0 2] [0.622 0.378]`;

const CHECK_PROMPT_HEAD = "Complete the sentence: Mixtral keeps attention and norms; it swaps the ";
const CHECK_PROMPT_TAIL = " into eight experts.";
const CHECK_CHIPS = ["attention", "feed-forward block", "embedding table"] as const;
const CHECK_CORRECT = "feed-forward block";
const CHECK_REVEAL =
  "The feed-forward block. Each layer keeps one shared GQA attention block and replaces its FFN with 8 experts (2 chosen per token).";
const CHECK_NUDGES: Record<string, string> = {
  attention: "Attention stays shared — every token uses it.",
  "embedding table": "The embedding table is shared too; it's not what gets copied eight times.",
};

const SEAT_PATHS = ROUTER.logits.map((_, i) =>
  roughEllipse(27, 27, 38, 28, {
    seed: `mx1-10-stool-${i}`,
    stroke: "#23201C",
    strokeWidth: 1.9,
    roughness: 1.45,
  })
);

const SLIP_UNDERLINE = roughLine(4, 4, 116, 3, {
  seed: "mx1-10-bench",
  stroke: "#6E675E",
  strokeWidth: 1.2,
  roughness: 1.5,
});

function arcLift(i: number): number {
  return Math.round(30 * Math.sin((Math.PI * i) / 7));
}

function stoolJackY(e: number): number {
  return 68 - 14 * Math.sin((Math.PI * e) / 7);
}

function cordPath(e: number, socket: "A" | "B"): string {
  const sy = socket === "A" ? 25 : 35;
  const cx = 6.25 + 12.5 * e;
  const ey = stoolJackY(e);
  return `M 1 ${sy} C 15 ${sy}, ${(cx - 15).toFixed(2)} ${(ey - 12).toFixed(2)}, ${cx.toFixed(2)} ${ey.toFixed(2)}`;
}

export default function Ch1_0Switchboard() {
  const reduced = usePrefersReducedMotion();
  const [picked, setPicked] = useState<number[]>(() => (reduced ? [...ROUTER.top] : []));
  const [announce, setAnnounce] = useState(
    reduced
      ? "Experts 0 and 2 chosen — gates 0.622 and 0.378."
      : "Tap two expert jacks, or let the router choose."
  );
  const [announceTick, setAnnounceTick] = useState(0);

  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [checkMsg, setCheckMsg] = useState("");
  const [missedChip, setMissedChip] = useState<string | null>(null);
  const [missTick, setMissTick] = useState(0);

  const shown = [...picked].sort((a, b) => a - b);
  const rawGates =
    shown.length === 2
      ? softmax(shown.map((i) => ROUTER.logits[i]))
      : shown.length === 1
        ? [1]
        : [];
  const gates = rawGates.map((g) => g.toFixed(3));
  const gateSum =
    rawGates.length > 0
      ? rawGates.reduce((a, b) => a + Number(b.toFixed(3)), 0).toFixed(3)
      : "0.000";

  const gateFor = (expert: number): string | null => {
    const idx = shown.indexOf(expert);
    return idx >= 0 ? gates[idx] : null;
  };

  const readout =
    shown.length === 0
      ? "0 patched · tap two jacks, or let the router choose"
      : shown.length === 1
        ? `expert ${shown[0]} · gate 1.000 · patch one more`
        : `experts ${shown[0]} and ${shown[1]} · gates ${gates[0]}, ${gates[1]} · sum ${gateSum}`;

  const say = (text: string) => {
    setAnnounce(text);
    setAnnounceTick((t) => t + 1);
  };

  const announceFor = (next: number[]) => {
    const sh = [...next].sort((a, b) => a - b);
    if (sh.length === 0) return "No experts patched. Tap two jacks, or let the router choose.";
    if (sh.length === 1) return `Expert ${sh[0]} patched — gate 1.000. Patch one more.`;
    const g = softmax(sh.map((i) => ROUTER.logits[i])).map((v) => v.toFixed(3));
    return `Experts ${sh[0]} and ${sh[1]} chosen — gates ${g[0]} and ${g[1]}.`;
  };

  const tapStool = (i: number) => {
    let next: number[];
    if (picked.includes(i)) {
      next = picked.filter((x) => x !== i);
    } else if (picked.length < 2) {
      next = [...picked, i];
    } else {
      next = [picked[1], i];
    }
    setPicked(next);
    say(announceFor(next));
  };

  const chooseRouter = () => {
    setPicked([...ROUTER.top]);
    say("Experts 0 and 2 chosen — gates 0.622 and 0.378.");
  };

  const clearCords = () => {
    setPicked([]);
    say("No experts patched. Tap two jacks, or let the router choose.");
  };

  const chooseChip = (chip: string) => {
    setMissTick((t) => t + 1);
    if (chip === CHECK_CORRECT) {
      setCheckPick(chip);
      setSolved(true);
      setMissedChip(null);
      setCheckMsg(CHECK_REVEAL);
    } else if (solved) {
      setCheckMsg(CHECK_REVEAL);
    } else {
      setCheckPick(chip);
      setMissedChip(chip);
      setCheckMsg(CHECK_NUDGES[chip]);
    }
  };

  return (
    <div className="mx1-ch mx1-10">
      <p className="mx1-handline">Patch two stools. Only two warm up.</p>

      <div className="mx1-10-bench">
        <div className="mx1-10-slipcol">
          <div className="mx1-10-slip">
            <span className="mx1-10-tape" aria-hidden="true" />
            <span className="mx1-10-slip-hand">one token</span>
            <svg className="mx1-10-slip-underline" viewBox="0 0 120 8" aria-hidden="true" focusable="false">
              <RoughG paths={SLIP_UNDERLINE} />
            </svg>
            <span className="mx1-10-slip-mono">64 numbers</span>
            <span className="mx1-10-slip-mono-tiny">64 numbers · 2 sockets</span>
            <span className="mx1-10-sockets">
              <span className="mx1-10-socket">A</span>
              <span className="mx1-10-socket">B</span>
            </span>
          </div>
          {shown.length === 0 && <span className="mx1-10-tapnote">tap 2 jacks</span>}
        </div>

        <div className="mx1-10-stoolcol">
          {shown.length > 0 && (
            <svg
              className="mx1-10-cords"
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {shown.map((e, idx) => {
                const socket = idx === 0 ? "A" : "B";
                return (
                  <path
                    key={`mx1-10-cord-${e}-${socket}-${picked.join("")}`}
                    className="mx1-10-cord"
                    d={cordPath(e, socket)}
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth="2.4"
                    strokeLinecap="round"
                    pathLength={1}
                    vectorEffect="non-scaling-stroke"
                    style={{ animationDelay: `${idx * 60}ms` }}
                  />
                );
              })}
            </svg>
          )}
          {shown.length > 0 && (
            <svg
              className="mx1-10-cords-flat"
              viewBox="0 0 100 24"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {shown.map((e, idx) => (
                <path
                  key={`mx1-10-cord-flat-${e}-${idx}`}
                  className="mx1-10-cord"
                  d={`M 5 1 C 5 9, ${6.25 + 12.5 * e}, 10, ${6.25 + 12.5 * e} 23`}
                  fill="none"
                  stroke="#2F5D8C"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  pathLength={1}
                  vectorEffect="non-scaling-stroke"
                  style={{ animationDelay: `${idx * 60}ms` }}
                />
              ))}
            </svg>
          )}
          <span className="mx1-10-bus" aria-hidden="true" />

          <div className="mx1-10-stools">
            {ROUTER.logits.map((logit, i) => {
              const live = shown.includes(i);
              const gate = gateFor(i);
              const two = shown.length === 2;
              return (
                <button
                  key={i}
                  type="button"
                  className={`mx1-10-stool${live ? " mx1-is-live" : ""}`}
                  style={{ "--mx1-lift": `${arcLift(i)}px` } as CSSProperties}
                  aria-pressed={live}
                  aria-label={`Expert ${i}, score ${logit}`}
                  onClick={() => tapStool(i)}
                >
                  <span className="mx1-10-drop" aria-hidden="true" />
                  <span className="mx1-10-stub" aria-hidden="true" />
                  <span className="mx1-10-bellrow">
                    {live && (
                      <svg
                        key={`mx1-10-bell-${i}`}
                        className="mx1-10-bellart"
                        viewBox="0 0 44 30"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <path
                          d="M22 4 C 15 4, 13 11, 12 18 L 32 18 C 31 11, 29 4, 22 4 Z"
                          fill="#C9A24B"
                          stroke="#23201C"
                          strokeWidth="1.7"
                          strokeLinejoin="round"
                        />
                        <circle cx="22" cy="4" r="2.6" fill="#C9A24B" stroke="#23201C" strokeWidth="1.4" />
                        <path d="M22 18 L 22 22 M 19.5 23 L 24.5 23" stroke="#23201C" strokeWidth="1.7" strokeLinecap="round" />
                        <path d="M 6 8 C 3 12, 3 17, 6 21" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
                        <path d="M 38 8 C 41 12, 41 17, 38 21" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
                      </svg>
                    )}
                    {live && <span className="mx1-10-oncall">on call</span>}
                  </span>
                  <span className="mx1-10-seatwrap" aria-hidden="true">
                    <span className="mx1-10-yellow" />
                    <svg className="mx1-10-seatart" viewBox="0 0 54 50" focusable="false">
                      <ellipse cx="27" cy="28" rx="20" ry="15" fill="#FFFDF7" />
                      <RoughG paths={SEAT_PATHS[i]} />
                      <path
                        d="M 14 24 C 15 11, 39 11, 40 24"
                        fill="none"
                        stroke="#23201C"
                        strokeWidth="2"
                        strokeLinecap="round"
                      />
                      <rect x="10.5" y="20" width="6.5" height="10" rx="2.4" fill="#2F5D8C" stroke="#23201C" strokeWidth="1.4" />
                      <rect x="37" y="20" width="6.5" height="10" rx="2.4" fill="#2F5D8C" stroke="#23201C" strokeWidth="1.4" />
                    </svg>
                    <span className="mx1-10-num">{i}</span>
                  </span>
                  <span className="mx1-10-score">{logit}</span>
                  <span className="mx1-10-jackwrap" aria-hidden="true">
                    <svg viewBox="0 0 16 16" focusable="false">
                      <circle cx="8" cy="8" r="5.7" fill="#C9A24B" stroke="#23201C" strokeWidth="1.5" />
                      <circle cx="8" cy="8" r="2" fill="#23201C" />
                    </svg>
                  </span>
                  <span className="mx1-10-rowlabel">expert {i}</span>
                  <span
                    key={`mx1-10-tag-${i}-${gate ?? "off"}`}
                    className={`mx1-10-gate${gate ? " mx1-is-on" : " mx1-is-empty"}`}
                  >
                    {gate ?? "—"}
                    {gate && two && (
                      <svg className="mx1-10-gatetick" viewBox="0 0 12 10" aria-hidden="true" focusable="false">
                        <path d="M1 5 L4.5 8.5 L11 1.5" fill="none" stroke="#23201C" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    )}
                  </span>
                </button>
              );
            })}
          </div>

          <svg className="mx1-10-arc" viewBox="0 0 100 18" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <path d="M 1 3 C 24 15, 76 15, 99 3" fill="none" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
            <path d="M 3 6 C 25 17, 75 17, 97 6" fill="none" stroke="#6E675E" strokeWidth="1.1" strokeLinecap="round" strokeDasharray="5 5" vectorEffect="non-scaling-stroke" />
          </svg>

          {shown.length === 2 && (
            <div
              className="mx1-10-bracket"
              style={{
                left: `${((shown[0] + 0.5) / 8) * 100}%`,
                width: `${((shown[1] - shown[0]) / 8) * 100}%`,
              }}
              aria-hidden="true"
            >
              <svg viewBox="0 0 100 14" preserveAspectRatio="none" focusable="false">
                <path
                  d="M 1 2 C 1 10, 16 10, 30 10 L 70 10 C 84 10, 99 10, 99 2"
                  fill="none"
                  stroke="#C8462F"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
              <span className="mx1-10-bracket-label">2 of 8</span>
            </div>
          )}
        </div>

        <div className="mx1-10-caps">
          <span className="mx1-10-cap mx1-10-cap-logit">
            score slip = raw logit
            <svg viewBox="0 0 26 24" aria-hidden="true" focusable="false">
              <path d="M3 3 C 12 6, 18 12, 20 21 M 14 16 L 20 22 L 24 14" fill="none" stroke="#2F5D8C" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <span className="mx1-10-cap mx1-10-cap-gate">
            cord weight = gate
            <svg viewBox="0 0 26 16" aria-hidden="true" focusable="false">
              <path d="M2 5 C 10 3, 16 8, 23 9 M 17 4 L 24 9 L 17 13" fill="none" stroke="#2F5D8C" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <MarginNote tone="pencil" className="mx1-10-cap mx1-10-cap-warm">
            <svg viewBox="0 0 26 16" aria-hidden="true" focusable="false">
              <path d="M24 5 C 16 3, 10 8, 3 9 M 9 4 L 2 9 L 9 13" fill="none" stroke="#2F5D8C" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            only two stools warm
          </MarginNote>
        </div>

        <div className="mx1-10-bottom">
          <div className="mx1-10-readout">
            <span key={readout} className="mx1-10-readout-in">
              {readout}
            </span>
          </div>
          <div className="mx1-10-controls">
            <button type="button" className="mx1-btn mx1-btn-primary" onClick={chooseRouter}>
              Let the router choose
            </button>
            <button type="button" className="mx1-btn" onClick={clearCords} disabled={picked.length === 0}>
              Clear cords
            </button>
          </div>
        </div>
      </div>

      <p className="mx1-sr" role="status" aria-live="polite">
        <span key={announceTick}>{announce}</span>
      </p>

      <div className="mx1-10-check">
        <p className="mx1-10-check-prompt">
          {CHECK_PROMPT_HEAD}
          <span className={`mx1-10-blank${solved ? " mx1-is-solved" : ""}`}>
            {solved ? (
              <>
                <span className="mx1-10-blank-word">{CHECK_CORRECT}</span>
                <Tick className="mx1-10-blank-tick" />
              </>
            ) : (
              "______"
            )}
          </span>
          {CHECK_PROMPT_TAIL}
        </p>
        <div className="mx1-10-wordchips">
          {CHECK_CHIPS.map((chip) => (
            <button
              key={chip}
              type="button"
              className={`mx1-10-wordchip${solved && chip === CHECK_CORRECT ? " mx1-is-placed" : ""}`}
              onClick={() => chooseChip(chip)}
            >
              <span
                key={!solved && missedChip === chip ? missTick : 0}
                className={!solved && missedChip === chip ? "mx1-10-miss" : undefined}
              >
                {chip}
              </span>
            </button>
          ))}
        </div>
        <p className="mx1-10-checkmsg mx1-body-note" role="status" aria-live="polite">
          <span key={solved ? `solved-${missTick}` : `msg-${checkPick}-${missTick}`}>{checkMsg}</span>
        </p>
      </div>

      <div className="mx1-prose">
        <p className="mx1-para">
          Every Mixtral layer still runs attention, norms and embeddings for every token. It swaps
          one feed-forward block for eight expert benches.
        </p>
        <p className="mx1-para">
          A tiny router scores all eight, keeps the top two, then softmaxes only those two. Here the
          caller is one token; its two scores 2.1 and 1.6 become gates 0.622 and 0.378.
        </p>
      </div>

      <div className="mx1-code-wrap">
        <CodeBlock
          label="switchboard.py"
          code={PY_SWITCHBOARD}
          output={OUT_SWITCHBOARD}
          highlightLines={[4, 7]}
        />
        <ul className="mx1-code-notes">
          <li>
            <span className="mx1-code-ref">line 4</span>
            <Py>top2 = np.argsort(-logits)[:2]  # pick the two best</Py>
            <span className="mx1-note-body">
              — the minus sign turns <Py>argsort</Py> into a top-2 sort: largest score first
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 7</span>
            <Py>gates = e / e.sum()  # softmax over top-2 only</Py>
            <span className="mx1-note-body">
              — softmax runs on the two chosen scores alone, so the two gates sum to 1
            </span>
          </li>
        </ul>
      </div>

      <p className="mx1-bridge">Before a token reaches the switchboard, it has to be cut into tokens first.</p>
    </div>
  );
}
