import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import {
  LOGIT_FOOT_43,
  PROMPT_TILES_43,
  SCREEN_ROWS_43,
  SOLVED_ANN_43,
  STATIONS_43,
  SUM_LINE_43,
  nudgeAnn43,
  stationAnn43,
  RoughPaths,
  Tick,
  type Live,
  type Station43,
} from "./parts";
import "./lesson.css";

const S4_3 = `import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])    # already after 30*tanh(x/30)
e = np.exp(logits - logits.max())
probs = e / e.sum()
print(tokens[int(probs.argmax())], np.round(probs, 3), f"sum {probs.sum():.3f}")
print("top-3", [(tokens[i], round(float(probs[i]), 3)) for i in np.argsort(-probs)[:3]])`;

const OUT_43 = ` lens [0.439 0.266 0.146 0.08  0.044 0.024] sum 1.000
top-3 [(' lens', 0.439), (' bowl', 0.266), (' vase', 0.146)]`;

const SCREEN_RING_43 = roughEllipse(100, 120, 190, 232, {
  seed: "gm4-13-screenring",
  stroke: "#fbf7ee",
  strokeWidth: 4.2,
  roughness: 1.6,
});

const SUM_UNDER_43 = [
  ...roughLine(2, 3, 218, 3, { seed: "gm4-13-sum1", stroke: "#4b443c", strokeWidth: 1.3, roughness: 1.1 }),
  ...roughLine(4, 7.5, 206, 7.5, { seed: "gm4-13-sum2", stroke: "#4b443c", strokeWidth: 1.2, roughness: 1.1 }),
];

const BRACKET_43 = [
  ...roughLine(4, 2, 4, 12, { seed: "gm4-13-brk1", stroke: "#C8462F", strokeWidth: 2.2, roughness: 1.2 }),
  ...roughLine(4, 12, 296, 12, { seed: "gm4-13-brk2", stroke: "#C8462F", strokeWidth: 2.2, roughness: 1.4 }),
  ...roughLine(296, 12, 296, 2, { seed: "gm4-13-brk3", stroke: "#C8462F", strokeWidth: 2.2, roughness: 1.2 }),
];

export default function Ch4_3DryRun() {
  const [active, setActive] = useState(0);
  const [solved, setSolved] = useState(false);
  const [lastWrong, setLastWrong] = useState<number | null>(null);
  const [scene, setScene] = useState<Live>({
    text: stationAnn43(0),
    seq: 0,
  });
  const [check, setCheck] = useState<Live>({ text: "", seq: 0 });

  const st = STATIONS_43[active];
  const sayScene = (text: string) => setScene((s) => ({ text, seq: s.seq + 1 }));
  const sayCheck = (text: string) => setCheck((c) => ({ text, seq: c.seq + 1 }));

  const back = () => {
    const next = Math.max(active - 1, 0);
    setActive(next);
    sayScene(stationAnn43(next));
  };

  const step = () => {
    const next = Math.min(active + 1, 7);
    setActive(next);
    sayScene(stationAnn43(next));
  };

  const reset = () => {
    setActive(0);
    sayScene("Reset: station 0, ids (1, 26).");
  };

  const tapCarrier = (n: number) => {
    setActive(n);
    if (n === 1) {
      setSolved(true);
      setLastWrong(null);
      sayCheck(SOLVED_ANN_43);
      return;
    }
    if (solved) {
      sayCheck(SOLVED_ANN_43);
      return;
    }
    setLastWrong(n);
    sayCheck(nudgeAnn43(n));
  };

  const carrier = (s: Station43, cls: string) => {
    const here = active === s.n;
    return (
      <button
        key={s.n}
        type="button"
        className={`${cls}${here ? " gm4-3-active" : ""}${solved && s.n === 1 ? " gm4-3-correct" : ""}`}
        aria-label={`Station ${s.n}: ${s.full}`}
        aria-pressed={here}
        onClick={() => tapCarrier(s.n)}
      >
        <span className="gm4-3-short gm4-hand">{s.short}</span>
        {here && <span className="gm4-3-here gm4-hand">here</span>}
        <span className="gm4-3-collar" aria-hidden="true">
          <span className="gm4-3-plate">{s.n}</span>
        </span>
        {solved && s.n === 1 && <Tick className="gm4-3-ptick" />}
      </button>
    );
  };

  return (
    <div className="gm4-scene gm4-3">
      <p className="gm4-handline">Slide carriers 0 to 7.</p>

      <div className="gm4-3-rig">
        <div className="gm4-3-top">
          <div className="gm4-3-slide" data-n={active} key={active}>
            <div className="gm4-3-slidehead">
              <span className="gm4-3-slidetitle gm4-hand">{st.title}</span>
              <span className="gm4-3-slidelabel gm4-mono">{st.full}</span>
              <ShapeTag tone="blue" className="gm4-3-shape">
                {st.shape}
              </ShapeTag>
            </div>

            {active === 0 && (
              <div className="gm4-3-tileswrap">
                <ol className="gm4-3-tiles" aria-label="Prompt bytes">
                  {PROMPT_TILES_43.map((t, i) => (
                    <li key={i} className="gm4-3-tile">
                      <span className="gm4-3-tchar gm4-mono">{t.ch}</span>
                      <span className="gm4-3-tid gm4-mono">{t.id}</span>
                    </li>
                  ))}
                </ol>
                <RoughPaths
                  paths={BRACKET_43}
                  viewBox="0 0 300 14"
                  preserveAspectRatio="none"
                  className="gm4-3-bracket"
                />
                <span className="gm4-3-bracketlbl gm4-mono">26 raw bytes</span>
              </div>
            )}

            <ul className="gm4-3-details">
              {st.details.map((d) => (
                <li key={d} className="gm4-3-detail gm4-mono">
                  {d}
                </li>
              ))}
            </ul>

            {active === 7 && <span className="gm4-3-capnote gm4-hand">already capped · no second tanh</span>}
          </div>

          <figure className="gm4-3-screen" data-arrived={active === 7}>
            <div className="gm4-3-screenhead">
              <figcaption className="gm4-3-screentitle gm4-hand">next token · last seat</figcaption>
              <span className="gm4-3-toppick gm4-hand">top pick</span>
            </div>
            <div className="gm4-3-rows">
              {SCREEN_ROWS_43.map((r) => (
                <div key={r.token} className={`gm4-3-row${r.top ? " gm4-3-toprow" : ""}`}>
                  <span className="gm4-3-tok gm4-mono">{r.quoted}</span>
                  <span className="gm4-3-prob gm4-mono">{r.probText}</span>
                  <span className="gm4-3-bar" aria-hidden="true">
                    <i style={{ width: `${r.widthPct.toFixed(1)}%` }} />
                  </span>
                </div>
              ))}
            </div>
            <div className="gm4-3-logitfoot gm4-mono">{LOGIT_FOOT_43}</div>
            <div className="gm4-3-sumline gm4-mono">{SUM_LINE_43}</div>
            <RoughPaths
              paths={SUM_UNDER_43}
              viewBox="0 0 220 10"
              preserveAspectRatio="none"
              className="gm4-3-sumunder"
            />
            {active === 7 && (
              <>
                <RoughPaths
                  paths={SCREEN_RING_43}
                  viewBox="0 0 200 240"
                  preserveAspectRatio="none"
                  className="gm4-3-screenring"
                />
                <span className="gm4-3-arrived gm4-hand">arrived</span>
              </>
            )}
          </figure>
        </div>

        <div className="gm4-3-controls">
          <div className="gm4-3-btns">
            <button type="button" className="doodle-btn gm4-3-btn" onClick={back} disabled={active === 0}>
              Back
            </button>
            <button type="button" className="doodle-btn gm4-3-btn gm4-3-primary" onClick={step} disabled={active === 7}>
              Step
            </button>
            <button type="button" className="doodle-btn gm4-3-btn gm4-3-reset" onClick={reset} disabled={active === 0}>
              Reset
            </button>
          </div>
          <p className="gm4-3-readout">
            station {active} of 7 · {st.full}
          </p>
        </div>

        <div className="gm4-3-railwide" role="group" aria-label="Bench stations">
          <span className="gm4-3-railbar" aria-hidden="true" />
          {STATIONS_43.map((s) => carrier(s, "gm4-3-carrier"))}
        </div>

        <div className="gm4-3-twrail" role="group" aria-label="Bench stations">
          <div className="gm4-3-trow">
            <span className="gm4-3-railbar" aria-hidden="true" />
            {STATIONS_43.slice(0, 4).map((s) => carrier(s, "gm4-3-tcarrier"))}
          </div>
          <div className="gm4-3-elbow">
            <svg viewBox="0 0 64 44" focusable="false" aria-hidden="true">
              <path
                d="M4 6 H38 C54 6 58 14 58 22 C58 30 54 38 38 38 H26"
                fill="none"
                stroke="#cfa64f"
                strokeWidth="7"
                strokeLinecap="round"
              />
              <path
                d="M4 6 H38 C54 6 58 14 58 22 C58 30 54 38 38 38 H26"
                fill="none"
                stroke="#5c4316"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
              <path d="M32 32 L24 38 L32 44" fill="none" stroke="#5c4316" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <MarginNote tone="pencil" className="gm4-3-elbow-note">
              to station 4
            </MarginNote>
          </div>
          <div className="gm4-3-trow">
            <span className="gm4-3-railbar" aria-hidden="true" />
            {STATIONS_43.slice(4, 8).map((s) => carrier(s, "gm4-3-tcarrier"))}
          </div>
        </div>

        <div className="gm4-3-vlist" role="group" aria-label="Bench stations">
          {STATIONS_43.map((s) => {
            const here = active === s.n;
            return (
              <button
                key={s.n}
                type="button"
                className={`gm4-3-vrow${here ? " gm4-3-vactive" : ""}${solved && s.n === 1 ? " gm4-3-correct" : ""}`}
                aria-label={`Station ${s.n}: ${s.full}`}
                aria-pressed={here}
                onClick={() => tapCarrier(s.n)}
              >
                <span className="gm4-3-vnum">{s.n}</span>
                <span className="gm4-3-vbody">
                  <span className="gm4-3-vshort gm4-hand">{s.short}</span>
                  <span className="gm4-3-vfull gm4-mono">{s.full}</span>
                  {here && <span className="gm4-3-vdetail gm4-mono">{s.details.join(" · ")}</span>}
                </span>
                {here && <span className="gm4-3-vhere gm4-hand">here</span>}
                {solved && s.n === 1 && <Tick className="gm4-3-vtick" />}
              </button>
            );
          })}
        </div>
      </div>

      <div className="gm4-sr" aria-live="polite" aria-atomic="true">
        <span key={scene.seq}>{scene.text}</span>
      </div>

      <section className="gm4-3-check" aria-label="Check yourself: the lookup station">
        <p className="gm4-3-prompt">Tap the station where 26 byte ids become 64-number rows, scaled by 8.</p>
        <div className="gm4-3-feedback">
          {solved ? (
            <p className="gm4-3-reveal">
              Station 1 — <Py>lookup ×8</Py>: each of the 26 byte ids picks a row of <Py>emb (256, 64)</Py>, scaled by
              √64 = 8, giving <Py>(1, 26, 64)</Py>. Station 0 is still <Py>ids (1, 26)</Py>.
            </p>
          ) : lastWrong !== null ? (
            <p className="gm4-3-nudge gm4-hand">{STATIONS_43[lastWrong].nudge}</p>
          ) : null}
          <div className="gm4-sr" aria-live="polite" aria-atomic="true">
            <span key={check.seq}>{check.text}</span>
          </div>
        </div>
      </section>

      <p className="gm4-prose">
        <Py>&quot;the glassblower shaped the&quot;</Py> is 26 raw bytes, <Py>ids (1, 26)</Py>, one byte per character.
        Station 1 pulls an <Py>emb</Py> row per id, scaled by √64 = 8. Two layers pass <Py>(1, 26, 64)</Py> through
        attention and GeGLU: four stations.
      </p>
      <p className="gm4-prose">
        Station 6 widens to 256 tied logits, already capped at 30. Station 7 softmaxes six candidate tokens:{" "}
        <Py>&quot; lens&quot;</Py> 0.439, <Py>&quot; bowl&quot;</Py> 0.266, <Py>&quot; vase&quot;</Py> 0.146. Rounded
        they sum to 0.999; unrounded, 1.000.
      </p>

      <CodeBlock code={S4_3} label="dry_run.py" output={OUT_43} className="gm4-code" />
      <p className="gm4-codenote">
        <Py>logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])    # already after 30*tanh(x/30)</Py> — the canonical six
        logits are final, post-softcap values; never apply the softcap again.{" "}
        <Py>print(tokens[int(probs.argmax())], np.round(probs, 3), f&quot;sum {`{probs.sum():.3f}`}&quot;)</Py> — the
        rounded odds sum to 0.999, while the unrounded sum prints 1.000; <Py> lens</Py> is the top pick.
      </p>
      <p className="gm4-bridge">The six odds are on the screen. Next: what &quot; lens&quot; cost.</p>
    </div>
  );
}
