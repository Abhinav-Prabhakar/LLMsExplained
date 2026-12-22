import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { MIXTRAL_8X7B, ROUTER, TINY, softmax } from "../../data";
import { RingDoodle, RoughPaths, StarDoodle, TickDoodle, logit1 } from "./parts";
import "./lesson.css";

const FULL = softmax(ROUTER.logits);
const WR_PARAMS = TINY.dModel * TINY.experts;
const REAL_WR_PARAMS = MIXTRAL_8X7B.dModel * MIXTRAL_8X7B.experts;
const f3 = (v: number) => v.toFixed(3);

type Mode = "top2" | "all8";

function selectionAnnouncement(ids: number[], mode: Mode): string {
  if (ids.length === 0) return "No slips chosen. Tap up to two slips.";
  if (mode === "top2") {
    if (ids.length === 1) return `One slip chosen: expert ${ids[0]} gets 1.000.`;
    const gates = softmax(ids.map((i) => ROUTER.logits[i]));
    return `Top-2 softmax: ${f3(gates[0])} and ${f3(gates[1])}, sum 1.0.`;
  }
  if (ids.length === 1) {
    return `All-8 first: expert ${ids[0]} gets ${f3(FULL[ids[0]])}. Weights don't sum to 1; not what Mixtral does.`;
  }
  const v0 = FULL[ids[0]];
  const v1 = FULL[ids[1]];
  return `All-8 first: experts ${ids[0]} and ${ids[1]} get ${f3(v0)} and ${f3(
    v1
  )}, sum ${f3(v0 + v1)}. Weights don't sum to 1; not what Mixtral does.`;
}

const ROUTER_CODE = `import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1])
top2 = np.argsort(-logits)[:2]                   # [0 2]
full = softmax(logits)
pick = softmax(logits[top2])
print("top-2 experts:", top2)
print("full 8-way:", np.round(full, 3).tolist())
print("all-8 then pick 2:", np.round(full[top2], 3).tolist(), "sum", round(float(full[top2].sum()), 3))
print("pick 2 then softmax:", np.round(pick, 3).tolist(), "sum", round(float(pick.sum()), 3))`;

const ROUTER_OUT = `top-2 experts: [0 2]
full 8-way: [0.36, 0.066, 0.218, 0.033, 0.108, 0.146, 0.02, 0.049]
all-8 then pick 2: [0.36, 0.218] sum 0.578
pick 2 then softmax: [0.622, 0.378] sum 1.0`;

const CHECK_PROMPT =
  "Top-2 logits are 2.0 and 1.0. After softmax over only those two, what gate does the 2.0 expert get?";
const CHECK_OPTS = [
  {
    val: "0.731",
    ok: true,
    msg: "0.731 = e² / (e² + e¹) = e / (e + 1). Softmax over only the top two renormalizes their weights to sum to 1.",
  },
  {
    val: "0.881",
    ok: false,
    msg: "That's e²/(e²+e⁰) — the weight if the other logit were 0. Here the gap is 1.0.",
  },
  {
    val: "0.500",
    ok: false,
    msg: "Only if the two logits tied. Softmax gives the larger score more than half.",
  },
] as const;

export default function Ch3_1Router() {
  const [picked, setPicked] = useState<number[]>([0, 2]);
  const [mode, setMode] = useState<Mode>("top2");
  const [showAll, setShowAll] = useState(false);
  const [checkPick, setCheckPick] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState("Top-2 softmax: 0.622 and 0.378, sum 1.0.");

  const paths = useMemo(
    () => ({
      wire: roughLine(2, 6, 348, 6, {
        seed: "mx3-auction-wire",
        stroke: "#6e675e",
        strokeWidth: 2,
        roughness: 1.8,
      }),
      purse: roughEllipse(60, 62, 104, 100, {
        seed: "mx3-purse-body",
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.5,
        fill: "#f0e6d2",
      }),
      drawstring: roughLine(16, 32, 104, 28, {
        seed: "mx3-purse-drawstring",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.5,
      }),
      stringA: roughLine(8, 18, 148, 76, {
        seed: "mx3-slip-string-a",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.8,
      }),
      stringB: roughLine(8, 112, 148, 92, {
        seed: "mx3-slip-string-b",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.8,
      }),
      bracket: roughLine(4, 12, 4, 74, {
        seed: "mx3-pencil-bracket",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.4,
      }),
      bracketTop: roughLine(4, 12, 18, 12, {
        seed: "mx3-pencil-bracket-top",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.4,
      }),
      bracketBot: roughLine(4, 74, 18, 74, {
        seed: "mx3-pencil-bracket-bot",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.4,
      }),
    }),
    []
  );

  const gates = softmax(picked.map((i) => ROUTER.logits[i]));
  const purseVals = mode === "top2" ? gates : picked.map((i) => FULL[i]);
  const slot0 = picked.length > 0 ? { id: picked[0], val: purseVals[0] } : null;
  const slot1 = picked.length > 1 ? { id: picked[1], val: purseVals[1] } : null;

  const sumStr =
    picked.length === 0
      ? "—"
      : mode === "top2"
        ? "1.000"
        : f3(picked.reduce((acc, i) => acc + FULL[i], 0));

  const subLabel =
    mode === "all8"
      ? "all-8 softmax, two picked"
      : picked.length === 1
        ? "one slip: weight 1.000"
        : "softmax over these two only";

  const purseAlt = `Winner's purse, ${subLabel}. ${
    slot0 ? `E${slot0.id} ${f3(slot0.val)}` : "empty"
  }, ${slot1 ? `E${slot1.id} ${f3(slot1.val)}` : "empty"}. Sum ${sumStr}.`;

  const showEight = showAll || mode === "all8";

  const altVals =
    mode === "all8" && picked.length === 2 ? picked.map((i) => FULL[i]) : [FULL[0], FULL[2]];
  const altSum = f3(altVals[0] + altVals[1]);
  const altDim = mode === "all8" && picked.length < 2;

  const tapSlip = (i: number) => {
    const next = picked.includes(i) ? picked.filter((x) => x !== i) : [...picked, i].slice(-2);
    setPicked(next);
    setLiveMsg(selectionAnnouncement(next, mode));
  };

  const keepTop2 = () => {
    setPicked([0, 2]);
    setMode("top2");
    setLiveMsg(selectionAnnouncement([0, 2], "top2"));
  };

  const changeMode = (on: boolean) => {
    const next: Mode = on ? "all8" : "top2";
    setMode(next);
    setLiveMsg(selectionAnnouncement(picked, next));
  };

  const toggleShowAll = () => {
    if (mode === "all8") {
      setLiveMsg("Full 8-way softmax is already shown in All-8 first mode.");
      return;
    }
    const next = !showAll;
    setShowAll(next);
    setLiveMsg(
      next
        ? `Full 8-way softmax: ${FULL.map((v) => f3(v)).join(", ")}.`
        : "Full 8-way softmax hidden."
    );
  };

  const pickCheck = (i: number) => {
    setCheckPick(i);
    setLiveMsg(CHECK_OPTS[i].msg);
  };

  return (
    <div className="mx3-router">
      <h2 className="mx3-subhead">Eight bids. Two winners. Weigh only those two.</h2>

      <section className="mx3-scene mx3-auction" aria-label="Router auction board">
        <div className="mx3-controls-bar">
          <div className="mx3-toggle-wrap">
            <Toggle
              id="mx3-mode"
              label="Router softmax order"
              checked={mode === "all8"}
              onChange={changeMode}
              offText="Top-2 then softmax"
              onText="All-8 first (compare)"
            />
          </div>
          <button type="button" className="mx3-btn" onClick={keepTop2}>
            Keep top 2
          </button>
          <button
            type="button"
            className="mx3-btn mx3-btn-toggle"
            aria-pressed={showEight}
            onClick={toggleShowAll}
          >
            Show all 8 softmax
          </button>
        </div>

        <div className="mx3-board">
          <div className="mx3-board-left">
            <div className="mx3-wire-head">
              <ShapeTag tone="blue">x (1, 64)</ShapeTag>
              <span className="mx3-xwr">
                <Py>x @ Wr</Py> →
              </span>
              <span className="mx3-wrtag">
                <Py>Wr (64, 8)</Py> · {WR_PARAMS} numbers
              </span>
              <span className="mx3-real">
                real: <Py>Wr (4096, 8)</Py> · {REAL_WR_PARAMS.toLocaleString("en-US")}
              </span>
            </div>
            <div className="mx3-wire">
              <svg
                viewBox="0 0 350 12"
                preserveAspectRatio="none"
                role="img"
                aria-label="Sagging wire carrying eight expert bid slips."
              >
                <RoughPaths paths={paths.wire} />
              </svg>
            </div>
            <span className="mx3-hand-note mx3-wr-note">
              <MarginNote tone="pencil">
                Wr: {TINY.dModel}×{TINY.experts} = {WR_PARAMS}
              </MarginNote>
            </span>

            <div className="mx3-slips" role="group" aria-label="Nominate two experts">
              {ROUTER.logits.map((logit, i) => {
                const selected = picked.includes(i);
                return (
                  <button
                    key={i}
                    type="button"
                    className={`mx3-bidslip${selected ? " mx3-is-picked" : ""}${
                      mode === "all8" ? " mx3-is-all8" : ""
                    }`}
                    aria-pressed={selected}
                    aria-describedby="mx3-1-live"
                    onClick={() => tapSlip(i)}
                  >
                    <span className="mx3-bidslip-main">
                      <span className="mx3-bidslip-e">E{i}</span>
                      <span className="mx3-bidslip-logit">{logit1(logit)}</span>
                    </span>
                    {selected && <StarDoodle className="mx3-bidslip-star" />}
                    {selected && <span className="mx3-bidslip-clip" aria-hidden="true" />}
                    {showEight && (
                      <span className="mx3-bidslip-eight">8-way {f3(FULL[i])}</span>
                    )}
                  </button>
                );
              })}
            </div>

            {picked.length < 2 && <p className="mx3-helper">Tap two slips to nominate them.</p>}
            {picked.length === 2 && (
              <span className="mx3-onlytwo">
                <svg viewBox="0 0 22 88" aria-hidden="true">
                  <RoughPaths paths={paths.bracket} />
                  <RoughPaths paths={paths.bracketTop} />
                  <RoughPaths paths={paths.bracketBot} />
                </svg>
                <MarginNote tone="blue">only these two</MarginNote>
              </span>
            )}
          </div>

          <div className="mx3-board-right">
            <div
              className={`mx3-purse${mode === "all8" ? " mx3-is-all8" : ""}${
                darkMode(picked)
              }`}
              role="img"
              aria-label={purseAlt}
            >
              <svg className="mx3-purse-cloth" viewBox="0 0 120 124" aria-hidden="true">
                <RoughPaths paths={paths.purse} />
                <RoughPaths paths={paths.drawstring} />
              </svg>
              <span className="mx3-purse-title">Winner's purse</span>
              <span className="mx3-purse-sub">{subLabel}</span>
              {mode === "top2" && picked.length === 2 && (
                <span className="mx3-purse-ratio">
                  {Math.round(gates[0] * 100)} / {Math.round(gates[1] * 100)}
                </span>
              )}
              <div className="mx3-purse-slots">
                <span className="mx3-purse-slot">{slot0 ? `E${slot0.id} ${f3(slot0.val)}` : "—"}</span>
                <span className="mx3-purse-slot">{slot1 ? `E${slot1.id} ${f3(slot1.val)}` : "—"}</span>
              </div>
              <span className="mx3-purse-sum">sum {sumStr}</span>
            </div>
          </div>

          {picked.length === 2 && (
            <svg className="mx3-board-strings" viewBox="0 0 600 150" aria-hidden="true">
              <RoughPaths paths={paths.stringA} />
              <RoughPaths paths={paths.stringB} />
            </svg>
          )}
        </div>

        <div
          className={`mx3-alt${mode === "all8" ? " mx3-is-active" : ""}${
            altDim ? " mx3-is-dim" : ""
          }`}
        >
          <span className="mx3-alt-title">All-8 first</span>
          <span className="mx3-alt-vals">[{altVals.map((v) => f3(v)).join(", ")}]</span>
          <span className="mx3-alt-bracket">
            sum {altSum} — not Mixtral
            {mode === "top2" && (
              <svg
                className="mx3-alt-cross"
                viewBox="0 0 100 30"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <line
                  x1="3"
                  y1="4"
                  x2="97"
                  y2="26"
                  stroke="#6e675e"
                  strokeWidth="1.7"
                  strokeDasharray="4 3"
                  strokeLinecap="round"
                />
                <line
                  x1="97"
                  y1="4"
                  x2="3"
                  y2="26"
                  stroke="#6e675e"
                  strokeWidth="1.7"
                  strokeDasharray="4 3"
                  strokeLinecap="round"
                />
              </svg>
            )}
          </span>
          <span className={`mx3-alt-note${mode === "all8" ? " mx3-is-inked" : ""}`}>
            weights don't sum to 1 — not what Mixtral does
          </span>
        </div>
      </section>

      <div className="mx3-prose">
        <p>
          A token's row meets the router matrix Wr, once per expert. Each result is a logit: one bid
          per expert.
        </p>
        <p>
          Keep the two highest bids, then softmax only those two. Their gates sum to 1. Softmax all 8
          first and they sum to 0.578.
        </p>
        <p className="mx3-bridge">Two gates, two experts. Next: how their edits blend.</p>
      </div>

      <section className="mx3-check mx3-gatecheck" aria-label="Check yourself: expert 2's gate">
        <p className="mx3-check-prompt">{CHECK_PROMPT}</p>
        <div className="mx3-answers" role="group" aria-label="Choose the gate for the 2.0 expert">
          {CHECK_OPTS.map((opt, i) => {
            const chosen = checkPick === i;
            return (
              <button
                key={opt.val}
                type="button"
                className={`mx3-answer mx3-gate-slip${chosen ? " mx3-is-picked" : ""}${
                  chosen && opt.ok ? " mx3-is-correct" : ""
                }${chosen && !opt.ok ? " mx3-is-nudge" : ""}`}
                aria-pressed={chosen}
                aria-describedby="mx3-1-live"
                onClick={() => pickCheck(i)}
              >
                {chosen && !opt.ok && (
                  <RingDoodle seed={`mx3-gate-ring-${i}`} className="mx3-answer-ring" />
                )}
                <span className="mx3-answer-val">{opt.val}</span>
                {chosen && opt.ok && <TickDoodle className="mx3-tick mx3-answer-tick" />}
              </button>
            );
          })}
        </div>
        <div className="mx3-gate-slot">
          <span className="mx3-slot-tag">logit 2.0</span>
          <span
            className={`mx3-slot-val${checkPick === 0 ? " mx3-is-correct" : checkPick !== null ? " mx3-is-nudge" : ""}`}
          >
            {checkPick === null ? "—" : CHECK_OPTS[checkPick].val}
          </span>
          {checkPick === 0 && <TickDoodle className="mx3-tick mx3-slot-tick" />}
          {checkPick === 0 && (
            <span className="mx3-slot-stamp" aria-hidden="true">
              0.731
            </span>
          )}
        </div>
        <p
          id="mx3-1-live"
          role="status"
          aria-live="polite"
          className={`mx3-live${checkPick === 0 ? " mx3-live-good" : checkPick !== null ? " mx3-live-nudge" : ""}`}
        >
          {liveMsg}
        </p>
      </section>

      <section className="mx3-code" aria-label="Python: router softmax">
        <CodeBlock label="router.py" code={ROUTER_CODE} output={ROUTER_OUT} />
        <ul className="mx3-points">
          <li>
            <Py>top2 = np.argsort(-logits)[:2]</Py> — <Py>argsort</Py> returns expert ids{" "}
            <Py>[0 2]</Py>, not weights.
          </li>
          <li>
            <Py>pick = softmax(logits[top2])</Py> — softmax runs on just those two logits, so{" "}
            <Py>z.max()</Py> and <Py>z.sum()</Py> range over two numbers and the result sums to 1.0.
          </li>
          <li>
            Compare <Py>full[top2]</Py> in the third line — softmaxing all 8 first leaves{" "}
            <Py>[0.36, 0.218]</Py> summing to <Py>0.578</Py>, not 1.
          </li>
        </ul>
      </section>
    </div>
  );
}

function darkMode(picked: number[]): string {
  return picked.length === 0 ? " mx3-is-empty" : "";
}
