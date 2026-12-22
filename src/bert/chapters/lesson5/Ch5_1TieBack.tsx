import { useState, type CSSProperties } from "react";
import { Toggle } from "../../../components/Toggle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse, roughLine, roughArrow, roughRect } from "../../../lib/rough";
import { slipsFor, showDec, sumFor, nonzero } from "./parts";
import "./lesson.css";

const TIE_CODE = `import numpy as np

ids = np.array([1, 4, 1])                        # token ids at 3 masked positions
dx_rows = np.array([[1.0, 2.0, 0.0, -1.0],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.0, 1.0, 3.0, 2.0]])       # upstream gradient per position
dE = np.zeros((6, 4))
np.add.at(dE, ids, dx_rows)                     # scatter-add: rows accumulate
print("row 1:", dE[1].tolist(), "row 4:", dE[4].tolist())
print("nonzero rows:", np.flatnonzero(dE.any(axis=1)).tolist())`;

const TIE_OUT = `row 1: [1.0, 3.0, 3.0, 1.0] row 4: [0.5, 0.5, 0.5, 0.5]
nonzero rows: [1, 4]`;

const CHECK_OPTS = ["0", "1", "2", "3"] as const;

const CHECK_FEEDBACK: Record<string, string> = {
  "2": "Yes — ids [1, 4, 1] touch hook 1 twice, and np.add.at sums both slips: [1, 3, 3, 1].",
  "0": "The input lookup uses E too, even with the tied decoder off. How many times does id 1 appear?",
  "1": "Id 1 appears twice in [1, 4, 1]. Each occurrence adds its own slip — they accumulate.",
  "3": "Only two positions hold id 1 (positions 0 and 2); id 4 lands on hook 4.",
};

const REVEAL =
  "Two slips on hook 1 add to [1, 3, 3, 1]; hook 4 gets one slip [0.5, 0.5, 0.5, 0.5]. np.add.at accumulates instead of overwriting.";

type RoughPath = ReturnType<typeof roughLine>[number];

function RoughPaths({ paths }: { paths: RoughPath[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

/* ---------- Doors ---------- */

function doorFrame(seed: string): RoughPath[] {
  return roughRect(6, 6, 152, 98, {
    seed,
    stroke: "#23201C",
    strokeWidth: 2.1,
    fill: "#E4D5B4",
    roughness: 1.5,
  });
}

function doorLeaf(seed: string): RoughPath[] {
  return [
    ...roughRect(20, 16, 124, 80, {
      seed: `${seed}:leaf`,
      stroke: "#23201C",
      strokeWidth: 1.7,
      fill: "#F1E5C8",
    }),
    ...roughRect(33, 26, 46, 26, {
      seed: `${seed}:p1`,
      stroke: "#6E675E",
      strokeWidth: 1.2,
    }),
    ...roughRect(85, 26, 46, 26, {
      seed: `${seed}:p2`,
      stroke: "#6E675E",
      strokeWidth: 1.2,
    }),
    ...roughRect(33, 60, 46, 26, {
      seed: `${seed}:p3`,
      stroke: "#6E675E",
      strokeWidth: 1.2,
    }),
    ...roughRect(85, 60, 46, 26, {
      seed: `${seed}:p4`,
      stroke: "#6E675E",
      strokeWidth: 1.2,
    }),
    ...roughLine(24, 22, 34, 90, { seed: `${seed}:g1`, stroke: "#6E675E", strokeWidth: 0.9 }),
    ...roughLine(130, 22, 140, 88, { seed: `${seed}:g2`, stroke: "#6E675E", strokeWidth: 0.9 }),
    ...roughLine(100, 18, 108, 94, { seed: `${seed}:g3`, stroke: "#6E675E", strokeWidth: 0.9 }),
    ...roughEllipse(132, 56, 9, 9, {
      seed: `${seed}:knob`,
      stroke: "#23201C",
      strokeWidth: 1.5,
      fill: "#F6D64A",
    }),
  ];
}

const DOOR_A_FRAME = doorFrame("b5-tie-door-a");
const DOOR_A_LEAF = doorLeaf("b5-tie-door-a");
const DOOR_B_FRAME = doorFrame("b5-tie-door-b");
const DOOR_B_LEAF = doorLeaf("b5-tie-door-b");

/* ---------- Hook rail, hooks, slips ---------- */

const RAIL_PATHS: RoughPath[] = [
  ...roughLine(2, 7, 428, 6, { seed: "b5-tie-rail", stroke: "#23201C", strokeWidth: 2.4 }),
  ...roughLine(2, 12, 428, 11, { seed: "b5-tie-rail:bot", stroke: "#6E675E", strokeWidth: 1.2 }),
  ...roughLine(30, 8, 120, 9, { seed: "b5-tie-rail:g1", stroke: "#6E675E", strokeWidth: 0.8 }),
  ...roughLine(210, 7, 310, 8, { seed: "b5-tie-rail:g2", stroke: "#6E675E", strokeWidth: 0.8 }),
];

function hookPlate(h: number): RoughPath[] {
  return roughEllipse(32, 19, 38, 26, {
    seed: `b5-tie-hook-${h}`,
    stroke: "#23201C",
    strokeWidth: 1.6,
    fill: "#F6D64A",
  });
}

function hookRing(h: number): RoughPath[] {
  return roughEllipse(32, 19, 44, 32, {
    seed: `b5-tie-hook-${h}:sel`,
    stroke: "#2F5D8C",
    strokeWidth: 1.9,
  });
}

function slipArt(seed: string): RoughPath[] {
  return [
    ...roughEllipse(15, 4, 5, 5, {
      seed,
      stroke: "#23201C",
      strokeWidth: 1.1,
      fill: "#FBF7EE",
    }),
    ...roughLine(15, 1, 15, 11, { seed: `${seed}:string`, stroke: "#6E675E", strokeWidth: 1 }),
  ];
}

const ONE_E_ARROW: RoughPath[] = roughArrow(50, 14, 8, 10, {
  seed: "b5-tie-one-arrow",
  stroke: "#2F5D8C",
  strokeWidth: 1.6,
});

function optRim(v: string): RoughPath[] {
  return roughEllipse(32, 32, 55, 55, {
    seed: `b5-tie-check-${v}`,
    stroke: "#23201C",
    strokeWidth: 1.8,
    fill: "#F6D64A",
  });
}

const TICK_RING: RoughPath[] = roughEllipse(28, 28, 46, 46, {
  seed: "b5-tie-tick",
  stroke: "#275A3A",
  strokeWidth: 2.4,
  fill: "#BFE3C6",
});

function countLabel(n: number): string {
  return n === 0 ? "empty" : n === 1 ? "1 slip" : `${n} slips`;
}

export default function Ch5_1TieBack() {
  const [inputOn, setInputOn] = useState(true);
  const [decoderOn, setDecoderOn] = useState(false);
  const [selected, setSelected] = useState(1);
  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [status, setStatus] = useState("");

  const noLitNote = decoderOn && !inputOn;
  const selectedSlips = slipsFor(selected, inputOn);
  const selectedDec = showDec(selected, inputOn, decoderOn);
  const sum = sumFor(selected, inputOn);
  const sumText = `[${sum.join(", ")}]`;
  const sumRowA = `[${sum.slice(0, 2).join(", ")}]`;
  const sumRowB = `[${sum.slice(2).join(", ")}]`;

  const onCheck = (opt: string) => {
    setCheckPick(opt);
    setStatus(`${CHECK_FEEDBACK[opt]} ${REVEAL}`);
  };

  const checkFeedback = checkPick === null ? "" : CHECK_FEEDBACK[checkPick];
  const checkCorrect = checkPick === "2";

  const renderHook = (h: number) => {
    const slips = slipsFor(h, inputOn);
    const dec = showDec(h, inputOn, decoderOn);
    const label = countLabel(slips.length);
    return (
      <div key={h} className="b5-tie-hookcell">
        <button
          type="button"
          className="b5-tie-hook"
          aria-pressed={selected === h}
          aria-label={`hook ${h}, ${label}`}
          onClick={() => setSelected(h)}
        >
          <svg className="b5-tie-hookart" viewBox="0 0 64 60" aria-hidden="true" focusable="false">
            <RoughPaths paths={hookPlate(h)} />
            {selected === h && <RoughPaths paths={hookRing(h)} />}
            <text x="32" y="24" textAnchor="middle" className="b5-tie-hooknum">
              {h}
            </text>
            <path
              d="M32 31 L32 46 C32 54 22 54 22 47"
              fill="none"
              stroke="#23201C"
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          </svg>
          <span className="b5-tie-count" aria-hidden="true">
            {label}
          </span>
        </button>
        <div className="b5-tie-slips">
          {slips.map((s, i) => (
            <div
              key={`${h}-${s.pos}`}
              className="b5-tie-slip"
              style={{ "--b5-tie-i": i } as CSSProperties}
            >
              <svg className="b5-tie-slipart" viewBox="0 0 30 14" aria-hidden="true" focusable="false">
                <RoughPaths paths={slipArt(`b5-tie-slip-${h}-${i}`)} />
              </svg>
              <span className="b5-tie-slip-pos">pos {s.pos}</span>
              <span className="b5-tie-slip-v">[{s.v.join(", ")}]</span>
            </div>
          ))}
          {dec && (
            <div
              className="b5-tie-slip b5-tie-slip-dec"
              style={{ "--b5-tie-i": slips.length } as CSSProperties}
            >
              <svg className="b5-tie-slipart" viewBox="0 0 30 14" aria-hidden="true" focusable="false">
                <RoughPaths paths={slipArt(`b5-tie-slip-${h}-dec`)} />
              </svg>
              <span className="b5-tie-dectag">dec</span>
              <span className="b5-tie-decblame">+ decoder blame</span>
            </div>
          )}
          {slips.length === 0 && !dec && <span className="b5-tie-empty">empty</span>}
        </div>
      </div>
    );
  };

  return (
    <div className="b5-tie">
      <p className="b5-sr" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </p>

      <p className="b5-tie-prose">
        The embedding matrix <Py>E</Py> is used twice: once when tokens look rows up on the way in, and
        again when the tied decoder scores every word on the way out. Backprop sends blame back through
        both uses. Each occurrence adds a gradient slip to its row — <Py>np.add.at</Py> sums them instead
        of overwriting.
      </p>

      <div className="b5-tie-wall">
        <div className="b5-tie-doors">
          <div className="b5-tie-door" data-on={inputOn}>
            <svg className="b5-tie-doorart" viewBox="0 0 164 108" aria-hidden="true" focusable="false">
              <RoughPaths paths={DOOR_A_FRAME} />
              <g className="b5-tie-leaf">
                <RoughPaths paths={DOOR_A_LEAF} />
              </g>
              <path
                className="b5-tie-ajararc"
                d="M 26 94 A 112 112 0 0 1 128 16"
                fill="none"
                stroke="#6E675E"
                strokeWidth="1.2"
                strokeDasharray="4 4"
              />
            </svg>
            <div className="b5-tie-doorctl">
              <span className="b5-tie-doorlabel">Input lookup</span>
              <div className="b5-tie-hit">
                <Toggle
                  id="b5-tie-input"
                  label="Input lookup"
                  checked={inputOn}
                  onChange={setInputOn}
                  offText="off"
                  onText="on"
                />
              </div>
            </div>
          </div>

          <div className="b5-tie-door" data-on={decoderOn}>
            <svg className="b5-tie-doorart" viewBox="0 0 164 108" aria-hidden="true" focusable="false">
              <RoughPaths paths={DOOR_B_FRAME} />
              <g className="b5-tie-leaf">
                <RoughPaths paths={DOOR_B_LEAF} />
              </g>
              <path
                className="b5-tie-ajararc"
                d="M 26 94 A 112 112 0 0 1 128 16"
                fill="none"
                stroke="#6E675E"
                strokeWidth="1.2"
                strokeDasharray="4 4"
              />
            </svg>
            <div className="b5-tie-doorctl">
              <span className="b5-tie-doorlabel">Tied decoder</span>
              <div className="b5-tie-hit">
                <Toggle
                  id="b5-tie-decoder"
                  label="Tied decoder"
                  checked={decoderOn}
                  onChange={setDecoderOn}
                  offText="off"
                  onText="on"
                />
              </div>
            </div>
          </div>
        </div>

        <div className="b5-tie-wallright">
          <div className="b5-tie-walltop">
            <div className="b5-tie-oneE">
              <svg viewBox="0 0 56 24" aria-hidden="true" focusable="false">
                <RoughPaths paths={ONE_E_ARROW} />
              </svg>
              <MarginNote tone="blue">one E, two doors</MarginNote>
            </div>
            <span className="b5-tie-idtag">ids [1, 4, 1]</span>
          </div>

          <div className="b5-tie-hookzone">
            <div className="b5-tie-hookgrid">
              <svg
                className="b5-tie-railart b5-tie-railart-top"
                viewBox="0 0 430 16"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <RoughPaths paths={RAIL_PATHS} />
              </svg>
              {[0, 1, 2].map(renderHook)}
              <svg
                className="b5-tie-railart b5-tie-railart-mid"
                viewBox="0 0 430 16"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <RoughPaths paths={RAIL_PATHS} />
              </svg>
              {[3, 4, 5].map(renderHook)}
            </div>

            {noLitNote && <p className="b5-tie-nolit">no lit row in this toy</p>}
          </div>

          <p className="b5-tie-wallnote">decoder scores every row; toy slips shown on lit hooks</p>
        </div>
      </div>

      <div className="b5-tie-traywrap">
        <div
          key={`${selected}-${inputOn}-${decoderOn}`}
          className="b5-tie-tray"
        >
          <div className="b5-tie-trayleft">
            <h3 className="b5-tie-trayhead">hook {selected} slips</h3>
            {selectedSlips.length > 0 ? (
              selectedSlips.map((s) => (
                <p key={s.pos} className="b5-tie-trayrow">
                  <span className="b5-tie-traypos">pos {s.pos}</span>
                  <span className="b5-tie-trayv">[{s.v.join(", ")}]</span>
                </p>
              ))
            ) : (
              <p className="b5-tie-emptyhook">empty hook</p>
            )}
            {selectedDec && (
              <p className="b5-tie-traydec">
                <span className="b5-tie-dectag">dec</span>
                <span>+ decoder blame</span>
              </p>
            )}
            {noLitNote && <p className="b5-tie-traynolit">no lit row in this toy</p>}
          </div>
          <div className="b5-tie-trayright">
            <div className="b5-tie-sum">
              <span className="b5-tie-sumlabel">sum</span>
              <span className="b5-tie-sumval">
                <span className="b5-tie-sumtext">{sumText}</span>
                <span className="b5-tie-sumgrid">
                  <span className="b5-tie-sumrow">{sumRowA}</span>
                  <span className="b5-tie-sumrow">{sumRowB}</span>
                </span>
              </span>
            </div>
            <p className="b5-tie-nonzero">nonzero rows {nonzero(inputOn)}</p>
            <span className="b5-tie-tapetag">np.add.at</span>
          </div>
        </div>
      </div>

      <section className="b5-tie-check" aria-label="Check yourself">
        <p className="b5-tie-prompt">
          <Py>Tied decoder</Py> is off and ids are <Py>[1, 4, 1]</Py>. How many slips land on hook 1?
        </p>
        <div className="b5-tie-ticket">
          <div className="b5-tie-opts">
            {CHECK_OPTS.map((v) => (
              <button
                key={v}
                type="button"
                className="b5-tie-opt"
                onClick={() => onCheck(v)}
              >
                <svg className="b5-tie-plateart" viewBox="0 0 64 64" aria-hidden="true" focusable="false">
                  <RoughPaths paths={optRim(v)} />
                </svg>
                <span className="b5-tie-optnum">{v}</span>
                {checkCorrect && v === "2" && (
                  <svg className="b5-tie-tickstamp" viewBox="0 0 56 56" aria-hidden="true" focusable="false">
                    <Sketch paths={TICK_RING} />
                    <path
                      d="M16 29 L24.5 38 L41 17"
                      fill="none"
                      stroke="#275A3A"
                      strokeWidth="3.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                )}
              </button>
            ))}
          </div>
        </div>
        {checkPick !== null && (
          <div className="b5-tie-feedbackwrap">
            <p className={`b5-tie-feedback ${checkCorrect ? "b5-is-good" : "b5-is-nudge"}`}>{checkFeedback}</p>
            <p className={`b5-tie-reveal ${checkCorrect ? "b5-is-ink" : "b5-is-pencil"}`}>{REVEAL}</p>
          </div>
        )}
      </section>

      <CodeBlock code={TIE_CODE} label="tie_back.py" output={TIE_OUT} className="b5-tie-code" />
    </div>
  );
}
