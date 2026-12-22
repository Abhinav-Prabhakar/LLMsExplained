import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import { ROUTER, softmax } from "../../data";
import { RingDoodle, RoughPaths, TickDoodle, fmtVec } from "./parts";
import "./lesson.css";

const RESET_G0 = Number(softmax([ROUTER.logits[0], ROUTER.logits[2]])[0].toFixed(4));

const E0 = [1.2, -0.4, 0.7, 0.3] as const;
const E2 = [-0.6, 0.8, 0.2, -0.5] as const;
const RESID = [0.5, 0.5, -0.5, -0.5] as const;

function blendState(g0: number, straight: boolean, residual: boolean) {
  const g1 = 1 - g0;
  const gated = E0.map((v, i) => g0 * v + g1 * E2[i]);
  const straightAdd = E0.map((v, i) => v + E2[i]);
  const jug = straight ? straightAdd : gated;
  const stream = residual ? RESID.map((r, i) => r + jug[i]) : jug;
  const jugStr = fmtVec(jug, straight ? 1 : 4);
  const streamStr = residual ? fmtVec(stream, 3) : jugStr;
  return { g1, jugStr, streamStr };
}

const BLEND_CODE = `import numpy as np

g = np.array([0.6225, 0.3775])                 # softmax over top-2 logits [2.1, 1.6]
E0 = np.array([1.2, -0.4, 0.7, 0.3])           # expert 0's edit, first 4 of 64 numbers
E2 = np.array([-0.6, 0.8, 0.2, -0.5])          # expert 2's edit, first 4 of 64 numbers
blend = g[0] * E0 + g[1] * E2                  # gates sum to 1
resid = np.array([0.5, 0.5, -0.5, -0.5])       # the token's row arriving at the sublayer
print("blend:", np.round(blend, 4).tolist())
print("blend[0] =", round(float(g[0] * E0[0] + g[1] * E2[0]), 4))
print("straight add:", np.round(E0 + E2, 1).tolist(), "| with residual:", np.round(resid + blend, 3).tolist())
print(np.allclose(blend, np.tensordot(g, [E0, E2], axes=1)))`;

const BLEND_OUT = `blend: [0.5205, 0.053, 0.5112, -0.002]
blend[0] = 0.5205
straight add: [0.6, 0.4, 0.9, -0.2] | with residual: [1.02, 0.553, 0.011, -0.502]
True`;

const CHECK_PROMPT =
  "The router gives expert 0 a weight of 0.622. What weight does expert 2 get?";
const CHECK_OPTS = [
  {
    val: "0.378",
    ok: true,
    msg: "g2 = 1 − 0.622 = 0.378. Softmax over the top two gives [0.622, 0.378], summing to 1.",
  },
  {
    val: "0.622",
    ok: false,
    msg: "That's expert 0's share. The two chosen gates must add to 1.",
  },
  {
    val: "0.500",
    ok: false,
    msg: "Only if the router were indifferent.",
  },
] as const;

export default function Ch3_2Blend() {
  const [g0, setG0] = useState(RESET_G0);
  const [straight, setStraight] = useState(false);
  const [residual, setResidual] = useState(true);
  const [checkPick, setCheckPick] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState(
    "g0 0.6225, g1 0.3775. Blend [0.5205, 0.053, 0.5112, -0.002]. Stream [1.02, 0.553, 0.011, -0.502]."
  );

  const paths = useMemo(
    () => ({
      jarE0: roughRect(6, 10, 88, 102, {
        seed: "mx3-jar-e0",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.6,
      }),
      jarE2: roughRect(6, 10, 88, 102, {
        seed: "mx3-jar-e2",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.6,
      }),
      jugBody: roughRect(8, 8, 84, 104, {
        seed: "mx3-jug-body",
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      pourE0: roughArrow(18, 16, 80, 48, {
        seed: "mx3-pour-e0",
        stroke: "#a8761f",
        strokeWidth: 1.7,
        roughness: 1.8,
      }),
      pourE2: roughArrow(82, 16, 20, 48, {
        seed: "mx3-pour-e2",
        stroke: "#a8761f",
        strokeWidth: 1.7,
        roughness: 1.8,
      }),
      railTop: roughLine(2, 8, 598, 8, {
        seed: "mx3-stream-rail",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      railBottom: roughLine(2, 17, 598, 17, {
        seed: "mx3-stream-rail-b",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.7,
      }),
      drop: roughArrow(12, 4, 12, 40, {
        seed: "mx3-stream-drop",
        stroke: "#23201c",
        strokeWidth: 2,
        roughness: 1.4,
      }),
    }),
    []
  );

  const state = blendState(g0, straight, residual);
  const g1 = state.g1;
  const pctE0 = Math.round(g0 * 100);
  const pctE2 = Math.round(g1 * 100);

  const speakSlider = (v: number, straightV: boolean, residualV: boolean) => {
    const s = blendState(v, straightV, residualV);
    if (straightV) {
      return (
        `Straight add ignores gates: ${s.jugStr}.` +
        (residualV ? ` Stream ${s.streamStr}.` : "")
      );
    }
    return `g0 ${v.toFixed(4)}, g1 ${s.g1.toFixed(4)}. Blend ${s.jugStr}. Stream ${s.streamStr}.`;
  };

  const changeG0 = (v: number) => {
    const next = Math.min(1, Math.max(0, v));
    setG0(next);
    setLiveMsg(speakSlider(next, straight, residual));
  };

  const resetGates = () => {
    const s = blendState(RESET_G0, false, true);
    setG0(RESET_G0);
    setStraight(false);
    setResidual(true);
    setLiveMsg(
      `Reset to router gates: g0 ${RESET_G0.toFixed(4)}, g1 ${(1 - RESET_G0).toFixed(4)}. Blend ${s.jugStr}.`
    );
  };

  const toggleStraight = (on: boolean) => {
    const s = blendState(g0, on, residual);
    setStraight(on);
    setLiveMsg(
      on
        ? `Straight add: ${s.jugStr}. Sums to 1? No — not a mix.`
        : `Weighted blend: ${s.jugStr}.` + (residual ? ` Stream ${s.streamStr}.` : "")
    );
  };

  const toggleResidual = (on: boolean) => {
    const s = blendState(g0, straight, on);
    setResidual(on);
    setLiveMsg(
      on ? `With residual: stream ${s.streamStr}.` : `Blend only: stream shows ${s.jugStr}.`
    );
  };

  const pickCheck = (i: number) => {
    setCheckPick(i);
    setLiveMsg(CHECK_OPTS[i].msg);
  };

  return (
    <div className="mx3-blend">
      <h2 className="mx3-subhead">Two honey jars, one jug, one stream.</h2>

      <section className="mx3-scene mx3-blendstage" aria-label="Blend bench">
        <div className="mx3-mix">
          <div className={`mx3-jarcol mx3-jar-e0${straight ? " mx3-is-bypassed" : ""}`}>
            <div className="mx3-jar-art" aria-hidden="true">
              <svg className="mx3-jar-frame" viewBox="0 0 100 120" preserveAspectRatio="none">
                <RoughPaths paths={paths.jarE0} />
                <RoughPaths paths={paths.pourE0} />
              </svg>
              <span className="mx3-jar-inner">
                <span className="mx3-honey" style={{ height: `${Math.max(2, pctE0)}%` }} />
              </span>
            </div>
            <div className="mx3-jar-info">
              <span className="mx3-jar-name">E0</span>
              <span className="mx3-jar-lip">g0 = {g0.toFixed(4)}</span>
              {straight && <span className="mx3-bypass">gates bypassed</span>}
              <span className="mx3-pour-label">
                <span aria-hidden="true">→</span> × {straight ? "1" : g0.toFixed(4)}
              </span>
              <span className="mx3-jar-vec">
                <Py>E0 {fmtVec(E0, 1)}</Py>
              </span>
            </div>
          </div>

          <div className="mx3-jug">
            <span className="mx3-jug-name">jug</span>
            <span className="mx3-jug-head">
              {straight ? (
                <>
                  straight add = <Py>E0 + E2</Py>
                </>
              ) : (
                <>
                  blend = <Py>g0·E0 + g1·E2</Py>
                </>
              )}
            </span>
            <div className="mx3-jug-window">
              <span className="mx3-jug-ticks" aria-hidden="true" />
              <span className="mx3-jug-row">
                <Py>{state.jugStr}</Py>
              </span>
            </div>
            <span className="mx3-jug-bracket">
              <Py>g0 + g1 = 1</Py>
            </span>
            {straight ? (
              <span className="mx3-straight-notes">
                <MarginNote tone="red">sums to 1? no — not a mix</MarginNote>
                <MarginNote tone="pencil">1 + 1 = 2</MarginNote>
              </span>
            ) : (
              <MarginNote tone="pencil" className="mx3-sum-jug">
                weights sum to 1
              </MarginNote>
            )}
          </div>

          <div className={`mx3-jarcol mx3-jar-e2${straight ? " mx3-is-bypassed" : ""}`}>
            <div className="mx3-jar-art" aria-hidden="true">
              <svg className="mx3-jar-frame" viewBox="0 0 100 120" preserveAspectRatio="none">
                <RoughPaths paths={paths.jarE2} />
                <RoughPaths paths={paths.pourE2} />
              </svg>
              <span className="mx3-jar-inner">
                <span className="mx3-honey" style={{ height: `${Math.max(2, pctE2)}%` }} />
              </span>
            </div>
            <div className="mx3-jar-info">
              <span className="mx3-jar-name">E2</span>
              <span className="mx3-jar-lip">g1 = {g1.toFixed(4)}</span>
              {straight && <span className="mx3-bypass">gates bypassed</span>}
              <span className="mx3-pour-label">
                <span aria-hidden="true">←</span> × {straight ? "1" : g1.toFixed(4)}
              </span>
              <span className="mx3-jar-vec">
                <Py>E2 {fmtVec(E2, 1)}</Py>
              </span>
            </div>
          </div>
        </div>

        <div className="mx3-jar-foot">
          <MarginNote tone="pencil">first 4 of 64 numbers</MarginNote>
          <MarginNote tone="blue" className="mx3-percent">
            {pctE0}% E0 · {pctE2}% E2
          </MarginNote>
          <MarginNote tone="pencil" className="mx3-twoedits">
            two edits, one jug
          </MarginNote>
        </div>

        <div className="mx3-streamstage">
          <div className="mx3-droprow" aria-hidden="true">
            <svg className="mx3-drop-svg" viewBox="0 0 24 46">
              <RoughPaths paths={paths.drop} />
            </svg>
            <span className="mx3-dropnote">
              <MarginNote tone="pencil">edit lands on stream</MarginNote>
            </span>
          </div>
          <div className="mx3-streamhead">
            <span className="mx3-stream-title">
              {residual ? (
                <>
                  new stream = <Py>resid + blend</Py>
                </>
              ) : (
                <>
                  blend only: stream = <Py>blend</Py>
                </>
              )}
            </span>
            <span className="mx3-stream-tag">stream</span>
          </div>
          <div className="mx3-streamrail" aria-hidden="true">
            <svg viewBox="0 0 600 26" preserveAspectRatio="none">
              <RoughPaths paths={paths.railTop} />
              <RoughPaths paths={paths.railBottom} />
            </svg>
          </div>
          <div className="mx3-streamrow">
            <span className={`mx3-residtag${residual ? "" : " mx3-is-waiting"}`}>
              {residual ? (
                <Py>resid {fmtVec(RESID, 1)}</Py>
              ) : (
                <>
                  <strong>residual waits</strong> <Py>{fmtVec(RESID, 1)}</Py>
                </>
              )}
            </span>
            <span className={`mx3-junction${residual ? "" : " mx3-is-waiting"}`} aria-hidden="true">
              +
            </span>
            <span className="mx3-stream-readout">
              <span className="mx3-stream-small">stream</span>
              <Py>{state.streamStr}</Py>
            </span>
          </div>
        </div>
      </section>

      <div className="mx3-controls mx3-blendcontrols">
        <div className="mx3-slider-box">
          <Slider
            id="mx3-g0"
            label="g0 weight on E0"
            min={0}
            max={1}
            step={0.0005}
            value={g0}
            onChange={changeG0}
            minLabel="0 (all E2)"
            maxLabel="1 (all E0)"
            valueText={`g0 = ${g0.toFixed(4)}`}
          />
          <p className="mx3-g1line">
            <Py>g1 = 1 − g0</Py> → g1 = {g1.toFixed(4)}
          </p>
        </div>
        <div className="mx3-toggles">
          <div className="mx3-toggle-wrap">
            <Toggle
              id="mx3-straight"
              label="Straight add (unweighted)"
              checked={straight}
              onChange={toggleStraight}
              offText="Weighted blend"
              onText="Straight add"
            />
          </div>
          <div className="mx3-toggle-wrap">
            <Toggle
              id="mx3-residual"
              label="Add residual"
              checked={residual}
              onChange={toggleResidual}
              offText="Blend only"
              onText="Add residual"
            />
          </div>
          <button type="button" className="mx3-btn mx3-resetbtn" onClick={resetGates}>
            Reset to router gates
          </button>
        </div>
      </div>

      <div className="mx3-prose">
        <p>
          Expert 0 and expert 2 each return a 64-number edit. Their gates pour: 0.6225 of E0 and
          0.3775 of E2, mixed in one jug.
        </p>
        <p>
          Slide g0 to change the pour. The blend lands on the token's stream by addition, never by a
          straight unweighted sum.
        </p>
        <p className="mx3-bridge">One more piece: the whole sparse layer in NumPy.</p>
      </div>

      <section className="mx3-check mx3-jugcheck" aria-label="Check yourself: expert 2's gate">
        <p className="mx3-check-prompt">{CHECK_PROMPT}</p>
        <div className="mx3-readings" role="group" aria-label="Choose expert 2's gate">
          {CHECK_OPTS.map((opt, i) => {
            const chosen = checkPick === i;
            return (
              <button
                key={opt.val}
                type="button"
                className={`mx3-reading${chosen ? " mx3-is-picked" : ""}${
                  chosen && opt.ok ? " mx3-is-correct" : ""
                }`}
                aria-pressed={chosen}
                aria-describedby="mx3-2-live"
                onClick={() => pickCheck(i)}
              >
                {chosen && (
                  <RingDoodle
                    seed={`mx3-reading-ring-${i}`}
                    tone={opt.ok ? "chalk" : "pencil"}
                    className="mx3-reading-ring"
                  />
                )}
                <span className="mx3-reading-val">{opt.val}</span>
                {chosen && opt.ok && <TickDoodle className="mx3-tick mx3-reading-tick" />}
              </button>
            );
          })}
        </div>
        <p
          id="mx3-2-live"
          role="status"
          aria-live="polite"
          className={`mx3-live${checkPick === 0 ? " mx3-live-good" : checkPick !== null ? " mx3-live-nudge" : ""}`}
        >
          {liveMsg}
        </p>
      </section>

      <section className="mx3-code" aria-label="Python: weighted blend">
        <CodeBlock label="blend.py" code={BLEND_CODE} output={BLEND_OUT} />
        <ul className="mx3-points">
          <li>
            <Py>blend = g[0] * E0 + g[1] * E2</Py> — each edit is scaled by its gate before adding,
            and because the gates sum to 1 the result stays on the same scale (the in-code label{" "}
            <Py># gates sum to 1</Py>).
          </li>
          <li>
            <Py>resid + blend</Py> in the third print — the residual add that lands the blended edit
            on the stream.
          </li>
          <li>
            <Py>np.allclose(blend, np.tensordot(g, [E0, E2], axes=1))</Py> prints <Py>True</Py>,
            showing the same weighted sum written as a dot over the two edits. Only the first 4 of 64
            numbers are shown; <Py>g</Py> is the 4-dp gate pair from the canonical router logits{" "}
            <Py>[2.1, 1.6]</Py>.
          </li>
        </ul>
      </section>
    </div>
  );
}
