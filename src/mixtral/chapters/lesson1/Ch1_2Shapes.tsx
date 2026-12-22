import { useState } from "react";
import { Toggle } from "../../../components/Toggle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  RoughG,
  SAMPLE_ROWS,
  SHEETS,
  PenArrow,
  Tick,
  modeAnnouncement,
  shapeOf,
  sheetAnnouncement,
  type SheetDef,
} from "./parts";
import "./lesson.css";

const PY_SHAPES = `import numpy as np

B, T, d, E, k = 2, 5, 64, 8, 2
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, d))                 # (2, 5, 64) token rows
Wr = rng.normal(scale=0.1, size=(d, E))        # (64, 8) router, 512 params
logits = x @ Wr                                # (2, 5, 8) one score per expert
top2 = np.argsort(-logits, axis=-1)[..., :k]   # (2, 5, 2) chosen expert ids
z = np.take_along_axis(logits, top2, axis=-1)
gates = np.exp(z - z.max(-1, keepdims=True))
gates = gates / gates.sum(-1, keepdims=True)   # (2, 5, 2) renormalized
print(x.shape, Wr.shape, logits.shape, top2.shape, gates.shape)
print(top2[0, 0], np.round(gates[0, 0], 3))`;

const OUT_SHAPES = `(2, 5, 64) (64, 8) (2, 5, 8) (2, 5, 2) (2, 5, 2)
[1 2] [0.552 0.448]`;

const CHECK_CHIPS = ["(2, 5, 8)", "(2, 5, 2)", "(64, 8)", "(2, 5, 64)"] as const;
type CheckChip = (typeof CHECK_CHIPS)[number];
const CHECK_CORRECT: CheckChip = "(2, 5, 8)";

/* ---------- Stable seeded line art ---------- */

const LINE_A = roughLine(0, 8, 304, 34, {
  seed: "mx1-12-line-a",
  stroke: "#5d564d",
  strokeWidth: 1.8,
  roughness: 1.25,
});
const LINE_B = roughLine(304, 34, 608, 8, {
  seed: "mx1-12-line-b",
  stroke: "#5d564d",
  strokeWidth: 1.8,
  roughness: 1.25,
});
const NAIL_L = roughEllipse(9, 9, 8, 8, {
  seed: "mx1-12-line-a-nail",
  stroke: "#23201C",
  strokeWidth: 1.6,
  roughness: 1.2,
  fill: "#c9a24b",
});
const NAIL_R = roughEllipse(599, 9, 8, 8, {
  seed: "mx1-12-line-b-nail",
  stroke: "#23201C",
  strokeWidth: 1.6,
  roughness: 1.2,
  fill: "#c9a24b",
});

const PEG_ART: Record<string, ReturnType<typeof roughRect>> = Object.fromEntries(
  SHEETS.map((s) => [
    s.id,
    [
      ...roughRect(4, 0, 11, 21, {
        seed: `mx1-12-peg-${s.id}`,
        stroke: "#23201C",
        strokeWidth: 1.8,
        roughness: 1.35,
        fill: "#e2c99a",
      }),
      ...roughLine(4, 10, 15, 10, {
        seed: `mx1-12-peg-${s.id}-line`,
        stroke: "#23201C",
        strokeWidth: 1.4,
        roughness: 1.2,
      }),
    ],
  ])
);

const KNOT_ART: Record<string, ReturnType<typeof roughEllipse>> = Object.fromEntries(
  SHEETS.map((s, i) => [
    s.id,
    roughEllipse(5, 5, 7, 6, {
      seed: `mx1-12-knot-${i}`,
      stroke: "#6E675E",
      strokeWidth: 1.4,
      roughness: 1.3,
    }),
  ])
);

const FORK_TRUNK = roughLine(2, 14, 15, 14, {
  seed: "mx1-12-fork",
  stroke: "#2F5D8C",
  strokeWidth: 1.8,
  roughness: 1.2,
});

function ShapeText({ sheet, shape }: { sheet: SheetDef; shape: string }) {
  const ring = sheet.id === "top2" || sheet.id === "gates";
  if (!ring) return <>{shape}</>;
  const at = shape.lastIndexOf("2");
  if (at < 0) return <>{shape}</>;
  return (
    <>
      {shape.slice(0, at)}
      <span className="mx1-12-lastaxis">2</span>
      {shape.slice(at + 1)}
    </>
  );
}

function TagBody({ sheet, single }: { sheet: SheetDef; single: boolean }) {
  const shape = shapeOf(sheet, single);
  const yours = sheet.id === "top2" ? 0 : sheet.id === "gates" ? 1 : -1;
  return (
    <div className="mx1-12-tagbody">
      <div className="mx1-12-taghead">
        <span className="mx1-12-tagname">{sheet.name}</span>
        <span className="mx1-12-tagshape">
          <ShapeText sheet={sheet} shape={shape} />
        </span>
      </div>
      <p className="mx1-12-tagjob">{sheet.job}</p>
      <div className="mx1-12-sampleslip">
        {SAMPLE_ROWS.map((row, i) => (
          <div key={row.sheet} className={`mx1-12-samplerow${i === yours ? " mx1-is-yours" : ""}`}>
            <span className="mx1-12-samplerowtext">{row.full}</span>
            {i === yours && (
              <span className="mx1-12-yours">
                <svg viewBox="0 0 22 15" aria-hidden="true" focusable="false">
                  <path
                    d="M21 8 C 14 3, 8 5, 3 11 M 9 10 L 2 12 L 5 5"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                your sheet
              </span>
            )}
          </div>
        ))}
      </div>
      {sheet.id === "Wr" && <span className="mx1-12-tagnote">512 params = 64 × 8</span>}
      {sheet.id === "y" && <span className="mx1-12-tagnote">same shape as x</span>}
    </div>
  );
}

export default function Ch1_2Shapes() {
  const [single, setSingle] = useState(false);
  const [active, setActive] = useState<string>("logits");
  const [activeTick, setActiveTick] = useState(0);
  const activeSheet = SHEETS.find((s) => s.id === active) ?? SHEETS[2];
  const [announce, setAnnounce] = useState(() => sheetAnnouncement(activeSheet, false));
  const [sceneTick, setSceneTick] = useState(0);

  const [solved, setSolved] = useState(false);
  const [checkKind, setCheckKind] = useState<CheckChip | "reveal" | null>(null);
  const [missed, setMissed] = useState<CheckChip | null>(null);
  const [missTick, setMissTick] = useState(0);

  const say = (text: string) => {
    setAnnounce(text);
    setSceneTick((t) => t + 1);
  };

  const pickSheet = (s: SheetDef) => {
    setActive(s.id);
    setActiveTick((t) => t + 1);
    say(sheetAnnouncement(s, single));
  };

  const toggleMode = (on: boolean) => {
    const nextSingle = !on;
    setSingle(nextSingle);
    say(modeAnnouncement(activeSheet, nextSingle));
  };

  const chooseChip = (chip: CheckChip) => {
    setMissTick((t) => t + 1);
    if (chip === CHECK_CORRECT) {
      setSolved(true);
      setMissed(null);
      setCheckKind("reveal");
    } else if (solved) {
      setCheckKind("reveal");
    } else {
      setMissed(chip);
      setCheckKind(chip);
    }
  };

  const feedback = (() => {
    if (checkKind === "reveal") {
      return (
        <>
          <Py>(2, 5, 8)</Py>: 2 batches × 5 tokens × 8 expert scores. <Py>top2</Py> and{" "}
          <Py>gates</Py> then become <Py>(2, 5, 2)</Py>.
        </>
      );
    }
    if (checkKind === "(2, 5, 2)") {
      return (
        <>
          That's <Py>top2</Py> after keeping two; logits still has one score for all 8.
        </>
      );
    }
    if (checkKind === "(64, 8)") {
      return <>That's the router matrix Wr, shared across every token.</>;
    }
    if (checkKind === "(2, 5, 64)") {
      return <>That's the token rows x entering the router.</>;
    }
    return null;
  })();

  return (
    <div className="mx1-ch mx1-12">
      <p className="mx1-handline">Tap a sheet. Read its peg tag.</p>

      <div className="mx1-12-togglewrap">
        <Toggle
          id="mx1-12-mode"
          label="Batch size"
          checked={!single}
          onChange={toggleMode}
          offText="Single token (1,1)"
          onText="Batch (2,5)"
        />
      </div>

      <div className="mx1-12-linewrap">
        <div className="mx1-12-lineart" aria-hidden="true">
          <svg viewBox="0 0 608 46" preserveAspectRatio="none" focusable="false">
            <RoughG paths={LINE_A} />
            <RoughG paths={LINE_B} />
            <RoughG paths={NAIL_L} />
            <RoughG paths={NAIL_R} />
            <path
              d="M232 31 C 238 23, 242 23, 247 29 M 258 32 C 263 25, 268 25, 273 30 M 352 31 C 357 23, 362 24, 367 29"
              fill="none"
              stroke="#6E675E"
              strokeWidth="1.2"
              strokeLinecap="round"
              strokeDasharray="2 4"
            />
          </svg>
        </div>
        <div className="mx1-12-lineart-two" aria-hidden="true">
          <svg viewBox="0 0 608 300" preserveAspectRatio="none" focusable="false">
            <path d="M4 18 C 100 62, 210 62, 302 26" fill="none" stroke="#5d564d" strokeWidth="2" strokeLinecap="round" />
            <path d="M306 182 C 400 224, 512 224, 604 182" fill="none" stroke="#5d564d" strokeWidth="2" strokeLinecap="round" />
            <path d="M300 27 C 316 80, 310 140, 300 181" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" strokeDasharray="4 5" />
            <circle cx="300" cy="105" r="7" fill="none" stroke="#6E675E" strokeWidth="1.5" />
            <circle cx="10" cy="20" r="5" fill="#c9a24b" stroke="#23201C" strokeWidth="1.4" />
            <circle cx="598" cy="180" r="5" fill="#c9a24b" stroke="#23201C" strokeWidth="1.4" />
          </svg>
        </div>

        <div className="mx1-12-sheets">
          {SHEETS.map((s) => {
            const shape = shapeOf(s, single);
            const isActive = active === s.id;
            return (
              <div
                key={s.id}
                className={`mx1-12-item mx1-12-item-${s.id}${isActive ? " mx1-is-active" : ""}`}
              >
                <button
                  type="button"
                  className="mx1-12-sheet"
                  aria-pressed={isActive}
                  aria-label={`${s.name} sheet, shape ${shape}`}
                  aria-controls={isActive ? `mx1-12-inline-${s.id}` : undefined}
                  onClick={() => pickSheet(s)}
                >
                  <span
                    key={isActive ? `peg-${activeTick}` : "peg"}
                    className="mx1-12-pegart"
                    aria-hidden="true"
                  >
                    <svg viewBox="0 0 18 22" focusable="false">
                      <RoughG paths={PEG_ART[s.id]} />
                    </svg>
                  </span>
                  <span className="mx1-12-sheetname">{s.name}</span>
                  <ShapeTag
                    tone={isActive || s.id === "Wr" ? "blue" : "plain"}
                    className="mx1-12-shape"
                  >
                    <ShapeText sheet={s} shape={shape} />
                  </ShapeTag>
                  <span className="mx1-12-itemtag" aria-hidden="true">
                    <svg className="mx1-12-tagknot" viewBox="0 0 10 10" focusable="false">
                      <RoughG paths={KNOT_ART[s.id]} />
                    </svg>
                    <span key={`${s.id}-${shape}-${single ? "s" : "b"}`} className="mx1-12-minitag">
                      <ShapeText sheet={s} shape={shape} />
                    </span>
                  </span>
                </button>
                {isActive && (
                  <div
                    key={`inline-${activeTick}-${single ? "s" : "b"}`}
                    id={`mx1-12-inline-${s.id}`}
                    className="mx1-12-inlinetag"
                  >
                    <TagBody sheet={s} single={single} />
                  </div>
                )}
              </div>
            );
          })}

          <div className="mx1-12-fork" aria-hidden="true">
            <svg viewBox="0 0 40 28" focusable="false">
              <RoughG paths={FORK_TRUNK} />
              <path
                d="M15 14 C 21 14, 22 6, 29 6 M 15 14 C 21 14, 22 22, 29 22 M 29 6 C 34 6, 35 14, 39 14 M 29 22 C 34 22, 35 14, 39 14"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span className="mx1-12-forklabel">fan to 2 experts, blend, rejoin</span>
          </div>
        </div>

        <div className="mx1-12-notes">
          <MarginNote tone="pencil" className="mx1-12-note mx1-12-note-wr">
            Wr is only 64×8 = 512 numbers
            <PenArrow className="mx1-12-penarrow" />
          </MarginNote>
          <MarginNote tone="pencil" className="mx1-12-note mx1-12-note-last">
            last axis changes, front axes stay
          </MarginNote>
        </div>
      </div>

      <div className="mx1-12-enlarged">
        <div
          key={`tag-${active}-${single ? "s" : "b"}-${activeTick}`}
          className="mx1-12-tagpaper"
        >
          <svg className="mx1-12-tagstring" viewBox="0 0 240 34" aria-hidden="true" focusable="false">
            <path
              d="M12 2 C 30 30, 110 32, 220 8"
              fill="none"
              stroke="#6E675E"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeDasharray="4 4"
            />
            <circle cx="12" cy="2" r="3.6" fill="#e2c99a" stroke="#23201C" strokeWidth="1.4" />
          </svg>
          <TagBody sheet={activeSheet} single={single} />
        </div>
      </div>

      <p className="mx1-sr" role="status" aria-live="polite">
        <span key={sceneTick}>{announce}</span>
      </p>

      <div className="mx1-12-check">
        <p className="mx1-12-check-prompt">
          A batch of 2×5 tokens meets the 8-expert router. What is the shape of <Py>logits</Py>?
        </p>

        <div className="mx1-12-checkstage">
          <div className="mx1-12-blankhang">
            <svg className="mx1-12-blanktwine" viewBox="0 0 54 22" aria-hidden="true" focusable="false">
              <path
                d="M4 3 C 12 20, 42 20, 50 3"
                fill="none"
                stroke="#6E675E"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeDasharray="3 4"
              />
            </svg>
            <span className={`mx1-12-blanktag${solved ? " mx1-is-solved" : ""}`}>
              {solved ? (
                <>
                  <span className="mx1-12-blanktext">(2, 5, 8)</span>
                  <Tick className="mx1-12-blanktick" />
                </>
              ) : (
                <span className="mx1-12-blanklabel">peg your tag here</span>
              )}
            </span>
            {solved && <span className="mx1-12-pegged">pegged</span>}
          </div>

          <div className="mx1-12-sparetags" role="group" aria-label="Spare shape tags">
            {CHECK_CHIPS.map((chip) => (
              <button
                key={chip}
                type="button"
                className={`mx1-12-chip${solved && chip === CHECK_CORRECT ? " mx1-is-placed" : ""}`}
                onClick={() => chooseChip(chip)}
              >
                <span className="mx1-12-chipknot" aria-hidden="true" />
                <span
                  key={!solved && missed === chip ? missTick : 0}
                  className={`mx1-12-chiplabel${!solved && missed === chip ? " mx1-is-miss" : ""}`}
                >
                  {chip}
                </span>
              </button>
            ))}
          </div>
        </div>

        <p className="mx1-12-checkmsg" role="status" aria-live="polite">
          <span key={`${checkKind}-${missTick}`}>{feedback}</span>
        </p>
      </div>

      <div className="mx1-prose">
        <p className="mx1-para">
          Front axes stay put: <Py>B</Py> prompts, <Py>T</Py> seats. The router scores every token
          on its own: <Py>(2, 5, 64)</Py> meets <Py>Wr (64, 8)</Py> to give{" "}
          <Py>logits (2, 5, 8)</Py>.
        </p>
        <p className="mx1-para">
          Keep two per token and the last axis shrinks: <Py>top2</Py> and <Py>gates</Py> are both{" "}
          <Py>(2, 5, 2)</Py>. Two 64-number edits blend and rejoin to <Py>y (2, 5, 64)</Py>.
        </p>
      </div>

      <div className="mx1-code-wrap">
        <CodeBlock
          label="shapes.py"
          code={PY_SHAPES}
          output={OUT_SHAPES}
          highlightLines={[6, 8, 11]}
        />
        <ul className="mx1-code-notes">
          <li>
            <span className="mx1-code-ref">line 6</span>
            <Py>Wr = rng.normal(scale=0.1, size=(d, E))        # (64, 8) router, 512 params</Py>
            <span className="mx1-note-body">
              — one router matrix shared by every token row; it has no batch or seat axis
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 8</span>
            <Py>top2 = np.argsort(-logits, axis=-1)[..., :k]   # (2, 5, 2) chosen expert ids</Py>
            <span className="mx1-note-body">
              — <Py>...</Py> keeps B and T, <Py>:k</Py> shrinks the last axis from 8 scores to 2 ids
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 11</span>
            <Py>gates = gates / gates.sum(-1, keepdims=True)   # (2, 5, 2) renormalized</Py>
            <span className="mx1-note-body">
              — softmax over the last axis only, so each token's two gates sum to 1
            </span>
          </li>
        </ul>
      </div>

      <p className="mx1-bridge">Six sheets, fixed shapes. Next: every number the whole Tiny Mixtral model stores.</p>
    </div>
  );
}
