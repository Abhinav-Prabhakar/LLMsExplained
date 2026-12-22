import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughRect, roughEllipse, roughLine, roughArrow } from "../../../lib/rough";
import { BERT_BASE } from "../../data";
import {
  SLOTS,
  E_ROWS,
  P_ROWS,
  S_ROWS,
  SUMS,
  CHECK_NUDGES,
  Tick,
  Squiggle,
} from "./parts";
import "./lesson.css";

type PadKind = "e" | "p" | "s";
type OptionKey = "token" | "position" | "segment";

const PAD_META: Record<PadKind, { name: string; color: string }> = {
  e: { name: "E · token pad", color: "#2f5d8c" },
  p: { name: "P · position pad", color: "#23201c" },
  s: { name: "S · segment pad", color: "#c8462f" },
};

const PAD_PATHS = {
  e: [
    ...roughRect(8, 22, 134, 48, { seed: "b2-sum-pad-e", stroke: PAD_META.e.color, strokeWidth: 2.2 }),
    ...roughRect(50, 5, 50, 17, { seed: "b2-sum-pad-e:handle", stroke: PAD_META.e.color, strokeWidth: 2 }),
  ],
  p: [
    ...roughRect(8, 22, 134, 48, { seed: "b2-sum-pad-p", stroke: PAD_META.p.color, strokeWidth: 2.2 }),
    ...roughRect(50, 5, 50, 17, { seed: "b2-sum-pad-p:handle", stroke: PAD_META.p.color, strokeWidth: 2 }),
  ],
  s: [
    ...roughRect(8, 22, 134, 48, { seed: "b2-sum-pad-s", stroke: PAD_META.s.color, strokeWidth: 2.2 }),
    ...roughRect(50, 5, 50, 17, { seed: "b2-sum-pad-s:handle", stroke: PAD_META.s.color, strokeWidth: 2 }),
  ],
};

const PAD_ARROWS = {
  e: roughArrow(6, 2, 24, 18, { seed: "b2-sum-arrow-e", stroke: PAD_META.e.color, strokeWidth: 1.8 }),
  p: roughArrow(6, 2, 24, 18, { seed: "b2-sum-arrow-p", stroke: PAD_META.p.color, strokeWidth: 1.8 }),
  s: roughArrow(6, 2, 24, 18, { seed: "b2-sum-arrow-s", stroke: PAD_META.s.color, strokeWidth: 1.8 }),
};

const STRIP_OUTLINE = roughRect(2, 2, 596, 48, {
  seed: "b2-sum-strip",
  stroke: "#23201c",
  strokeWidth: 2,
  roughness: 1.1,
});

const CARD_FRAME = roughRect(3, 3, 134, 150, {
  seed: "b2-sum-card",
  stroke: "#23201c",
  strokeWidth: 1.8,
});

const SUM_CODE = `import numpy as np

rng = np.random.default_rng(0)
E = rng.integers(-2, 3, (12, 8))      # token rows
P = rng.integers(-2, 3, (16, 8))      # position rows
S = rng.integers(-2, 3, (2, 8))       # segment rows
ids  = np.array([1, 4, 7, 2, 9, 5, 2])
segs = np.array([0, 0, 0, 0, 1, 1, 1])
pos  = np.arange(len(ids))
x = E[ids] + P[pos] + S[segs]         # (7, 8)
print(x.shape, "slot4", x[4].tolist())
print("row sums", x.sum(1).tolist())`;

const SUM_OUT = `(7, 8) slot4 [4, 1, 2, 1, 0, 2, 2, -1]
row sums [0, -11, 7, 1, 11, -4, 3]`;

const CORRECT_MSG = "Yes — it opens sentence B, so its stamp is S[1], not S[0].";
const REVEAL_LINE =
  "E[2009] + P[4] + S[1] = [-2, -3, -2, 2, -2, -2, 2, -4]. The third stamp must be S[1].";

function StampShape({ kind, color }: { kind: PadKind; color: string }) {
  return (
    <svg viewBox="0 0 32 32" className="b2-sum-mark" aria-hidden="true" focusable="false">
      {kind === "e" && <circle cx="16" cy="16" r="10.5" fill="none" stroke={color} strokeWidth="2.4" />}
      {kind === "p" && (
        <rect x="5" y="6" width="22" height="20" rx="1.5" fill="none" stroke={color} strokeWidth="2.4" />
      )}
      {kind === "s" && (
        <path
          d="M9 5 H23 L29 16 L23 27 H9 L5 22 L10 16 L5 10 Z"
          fill="none"
          stroke={color}
          strokeWidth="2.4"
          strokeLinejoin="round"
        />
      )}
    </svg>
  );
}

function Imprint({ kind, text }: { kind: PadKind; text: string }) {
  const color = PAD_META[kind].color;
  return (
    <svg viewBox="0 0 120 52" className="b2-proof-imprint-svg" aria-hidden="true" focusable="false">
      {kind === "e" && (
        <Sketch
          paths={roughEllipse(60, 26, 104, 42, {
            seed: "b2-sum-imprint-e",
            stroke: color,
            strokeWidth: 2.4,
            roughness: 1.2,
          })}
        />
      )}
      {kind === "p" && (
        <Sketch
          paths={roughRect(9, 5, 102, 42, {
            seed: "b2-sum-imprint-p",
            stroke: color,
            strokeWidth: 2.4,
            roughness: 1.2,
          })}
        />
      )}
      {kind === "s" && (
        <Sketch
          paths={[
            ...roughLine(20, 6, 92, 6, { seed: "b2-sum-imprint-s1", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(92, 6, 114, 26, { seed: "b2-sum-imprint-s2", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(114, 26, 92, 46, { seed: "b2-sum-imprint-s3", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(92, 46, 20, 46, { seed: "b2-sum-imprint-s4", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(20, 46, 6, 36, { seed: "b2-sum-imprint-s5", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(6, 36, 20, 26, { seed: "b2-sum-imprint-s6", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(20, 26, 6, 16, { seed: "b2-sum-imprint-s7", stroke: color, strokeWidth: 2.4 }),
            ...roughLine(6, 16, 20, 6, { seed: "b2-sum-imprint-s8", stroke: color, strokeWidth: 2.4 }),
          ]}
        />
      )}
      <text x="60" y="31" textAnchor="middle" className="b2-proof-imprint-text" style={{ fill: color }}>
        {text}
      </text>
    </svg>
  );
}

export default function Ch2_0Sum() {
  const [slot, setSlot] = useState(4);
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missCount, setMissCount] = useState(0);
  const [liveMsg, setLiveMsg] = useState("");

  const row = SLOTS[slot];
  const eRow = E_ROWS[slot];
  const pRow = P_ROWS[slot];
  const sRow = S_ROWS[row.seg];
  const sum = SUMS[slot];

  const strippedPads: { key: PadKind; title: string; row: number[] }[] = [
    { key: "e", title: `E[${row.id}]`, row: eRow },
    { key: "p", title: `P[${slot}]`, row: pRow },
    { key: "s", title: `S[${row.seg}]`, row: sRow },
  ];

  const pick = (key: OptionKey) => {
    if (check === "solved") return;
    if (key === "segment") {
      setCheck("solved");
      setLiveMsg(CORRECT_MSG);
      return;
    }
    setCheck("miss");
    setMissCount((n) => n + 1);
    setLiveMsg(CHECK_NUDGES[key]);
  };

  const showMe = () => {
    setCheck("solved");
    setLiveMsg(CORRECT_MSG);
  };

  const pressed: OptionKey | null =
    check === "solved"
      ? "segment"
      : check === "miss"
        ? liveMsg === CHECK_NUDGES.token
          ? "token"
          : "position"
        : null;

  const options: { key: OptionKey; label: string; kind: PadKind; imprint: string }[] = [
    { key: "token", label: "Token", kind: "e", imprint: "E[2009]" },
    { key: "position", label: "Position", kind: "p", imprint: "P[4]" },
    { key: "segment", label: "Segment", kind: "s", imprint: "S[0]" },
  ];

  return (
    <div className="b2-sum">
      <div className="b2-sum-bench">
        <div className="b2-sum-strip-head">
          <span className="b2-sum-strip-label">{`toy 8-wide rows · base is ${BERT_BASE.embd} wide`}</span>
          <span className="b2-sum-tapeflag">
            <MarginNote tone="red" className="b2-sum-tapeflag-note">
              no mixing yet
            </MarginNote>
          </span>
        </div>

        <div className="b2-sum-slots-wrap">
          <svg
            className="b2-sum-strip-outline"
            viewBox="0 0 600 52"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <Sketch paths={STRIP_OUTLINE} />
          </svg>
          <div className="b2-sum-slots" role="group" aria-label="Pick a slot">
            {SLOTS.map((s, i) => (
              <button
                key={i}
                type="button"
                className={`b2-sum-slot${slot === i ? " is-active" : ""}`}
                aria-pressed={slot === i}
                aria-label={`slot ${i}: ${s.token}, segment ${s.seg}`}
                onClick={() => setSlot(i)}
              >
                <span className="b2-sum-slot-num">{i}</span>
                <span className="b2-sum-slot-token">{s.token}</span>
                <span className="b2-sum-slot-seg">{s.seg}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="b2-sum-padnote" aria-hidden="true">
          <svg viewBox="0 0 70 30" className="b2-sum-padnote-arrow" focusable="false">
            <Sketch
              paths={roughArrow(66, 6, 12, 24, {
                seed: "b2-sum-note-arrow",
                stroke: "#6e675e",
                strokeWidth: 1.8,
              })}
            />
          </svg>
          <MarginNote tone="pencil">one row from each table</MarginNote>
        </div>

        <div className="b2-sum-work">
          <div className="b2-sum-pads" aria-hidden="true">
            {(["e", "p", "s"] as const).map((kind) => (
              <div key={kind} className={`b2-sum-pad b2-sum-pad-${kind}`}>
                <svg viewBox="0 0 150 74" className="b2-sum-pad-svg" focusable="false">
                  <Sketch paths={PAD_PATHS[kind]} />
                  {kind === "e" && (
                    <circle cx="75" cy="46" r="13" fill="none" stroke={PAD_META.e.color} strokeWidth="2.6" />
                  )}
                  {kind === "p" && (
                    <rect x="61" y="34" width="28" height="24" fill="none" stroke={PAD_META.p.color} strokeWidth="2.6" />
                  )}
                  {kind === "s" && (
                    <path
                      d="M65 34 H85 L94 46 L85 58 H65 L59 52 L66 46 L59 40 Z"
                      fill="none"
                      stroke={PAD_META.s.color}
                      strokeWidth="2.6"
                      strokeLinejoin="round"
                    />
                  )}
                </svg>
                <span className="b2-sum-pad-name">
                  <StampShape kind={kind} color={PAD_META[kind].color} />
                  {PAD_META[kind].name}
                </span>
                <svg viewBox="0 0 32 22" className="b2-sum-pad-curl" focusable="false">
                  <Sketch paths={PAD_ARROWS[kind]} />
                </svg>
              </div>
            ))}
          </div>

          <div className="b2-sum-strips" key={`strips-${slot}`}>
            <svg className="b2-sum-brace" viewBox="0 0 14 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <path
                d="M10 2 C 4 2, 7 16, 7 50 C 7 84, 4 98, 10 98"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
            </svg>
            {strippedPads.map(({ key, title, row: nums }) => (
              <div key={key} className={`b2-sum-strip b2-sum-strip-${key}`}>
                <span className="b2-sum-strip-pad">
                  <StampShape kind={key} color={PAD_META[key].color} />
                  {PAD_META[key].name}
                </span>
                <span className="b2-sum-strip-label">
                  <StampShape kind={key} color={PAD_META[key].color} />
                  {title}
                </span>
                <div className="b2-sum-cells" role="group" aria-label={`${title}: ${nums.join(", ")}`}>
                  {nums.map((v, i) => (
                    <span key={i} className="b2-sum-cell">
                      {v}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="b2-sum-cardbox">
            <div className="b2-sum-card" key={`card-${slot}`}>
              <svg
                className="b2-sum-card-frame"
                viewBox="0 0 140 156"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <Sketch paths={CARD_FRAME} />
              </svg>
              <span className="b2-sum-card-title">sum = x</span>
              <div className="b2-sum-sumnums" role="group" aria-label={`sum = x: ${sum.join(", ")}`}>
                {sum.map((v, i) => (
                  <span key={i} className="b2-sum-sumnum">
                    {v}
                  </span>
                ))}
              </div>
            </div>
            <span className="b2-sum-handnote">
              <MarginNote tone="blue" className="b2-sum-handnote-text">
                sum = x
              </MarginNote>
            </span>
          </div>
        </div>

        <p className="b2-sum-readout">
          <span className="b2-sum-field">
            <span className="b2-sum-flabel">token</span> {row.token}
          </span>
          <span className="b2-sum-dot" aria-hidden="true">
            {" · "}
          </span>
          <span className="b2-sum-field">
            <span className="b2-sum-flabel">position</span> {slot}
          </span>
          <span className="b2-sum-dot" aria-hidden="true">
            {" · "}
          </span>
          <span className="b2-sum-field">
            <span className="b2-sum-flabel">segment</span> {row.seg}
          </span>
        </p>
      </div>

      <section className="b2-check b2-sum-check" aria-label="Check yourself: which stamp is wrong?">
        <p className="b2-check-prompt">
          <Py>it</Py> sits at slot 4. Its card is stamped with <Py>E[2009]</Py>, <Py>P[4]</Py> and{" "}
          <Py>S[0]</Py>. Which stamp is wrong?
        </p>
        <div className="b2-proof">
          {options.map((opt) => (
            <div key={opt.key} className={`b2-proof-opt b2-proof-opt-${opt.kind}`}>
              <Imprint kind={opt.kind} text={opt.imprint} />
              <button
                type="button"
                className={`b2-proof-btn${pressed === opt.key ? " is-pressed" : ""}`}
                aria-pressed={pressed === opt.key}
                aria-describedby="b2-sum-status"
                onClick={() => pick(opt.key)}
              >
                <span className="b2-proof-btn-label">{opt.label}</span>
                <span className="b2-proof-btn-mark">{opt.imprint}</span>
              </button>
              {check === "miss" && pressed === opt.key && <Squiggle className="b2-proof-squig" />}
            </div>
          ))}
          {check === "solved" && (
            <span className="b2-stamped">
              <Tick />
              stamped
            </span>
          )}
        </div>
        <div id="b2-sum-status" className="b2-check-status" role="status" aria-live="polite">
          {liveMsg && (
            <p className={`b2-feedback ${check === "solved" ? "b2-feedback-good" : "b2-feedback-nudge"}`}>
              {liveMsg}
            </p>
          )}
          {check === "solved" && <p className="b2-reveal-line">{REVEAL_LINE}</p>}
        </div>
        {missCount > 0 && check !== "solved" && (
          <button type="button" className="b2-linkbtn" onClick={showMe}>
            Show me
          </button>
        )}
      </section>

      <div className="b2-prose">
        <p>
          Each slot becomes one vector by looking up three rows: its token in E, its position in P, and its
          segment in S. Add the three rows. <span className="b2-red-under">No mixing yet</span> — just one row
          from each table, summed element by element.
        </p>
      </div>

      <section className="b2-code" aria-label="Python: three lookup tables, added">
        <CodeBlock label="sum.py" code={SUM_CODE} output={SUM_OUT} highlightLines={[9, 10]} />
        <ul className="b2-points">
          <li>
            <Py>x = E[ids] + P[pos] + S[segs]</Py> — three lookups, one add, shape <code>(7, 8)</code>.
          </li>
          <li>
            <Py>pos = np.arange(len(ids))</Py> — positions count from 0.
          </li>
        </ul>
      </section>
    </div>
  );
}
