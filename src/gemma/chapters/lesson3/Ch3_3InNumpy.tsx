import { useMemo, useState, type ChangeEvent } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  ATTENTION_CODE,
  ATTENTION_OUT,
  CHECK33_LABEL,
  CHECK33_PROMPT,
  CORRECT_LINE_33,
  HIGHLIGHT_LINES,
  LINE_OPTIONS,
  REVEAL_33,
  STATIONS,
  headAnnouncement,
  layerAnnouncement,
  probeLines,
  selectFeedback,
  stationAnnouncement,
  stationForLine,
  type Layer31,
  type StationDef,
  Paths,
} from "./parts";
import "./lesson.css";

const W = TINY.slidingWindow;
const LAST = STATIONS.length - 1;

export default function Ch3_3InNumpy() {
  const reduced = usePrefersReducedMotion();
  const [station, setStation] = useState(0);
  const [head, setHead] = useState(0);
  const [layer, setLayer] = useState<Layer31>(0);
  const [pick, setPick] = useState("");
  const [solved, setSolved] = useState(false);
  const [sceneMsg, setSceneMsg] = useState(() => stationAnnouncement(0, 0, 0));
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"nudge" | "solved">("nudge");
  const [checkCount, setCheckCount] = useState(0);

  const cur: StationDef = STATIONS[station];
  const lines = probeLines(station, head, layer);

  const art = useMemo(() => {
    const grain = Array.from({ length: 16 }, (_, i) => {
      const a = (i / 16) * Math.PI * 2 + 0.15;
      const r1 = 20 + (i % 3) * 3;
      const r2 = 39 + (i % 2) * 3;
      return roughLine(122 + Math.cos(a) * r1, 134 + Math.sin(a) * r1, 122 + Math.cos(a) * r2, 134 + Math.sin(a) * r2, {
        seed: `gm3-13-grain-${i}`,
        stroke: "#8a6a2f",
        strokeWidth: 1.2,
        roughness: 1.4,
      });
    }).flat();
    const stitch = Array.from({ length: 20 }, (_, i) => {
      const a = (i / 20) * Math.PI * 2;
      return roughLine(122 + Math.cos(a) * 40, 134 + Math.sin(a) * 40, 122 + Math.cos(a) * 45, 134 + Math.sin(a) * 45, {
        seed: `gm3-13-stitch-${i}`,
        stroke: "#6e675e",
        strokeWidth: 1.2,
        roughness: 0.5,
      });
    }).flat();
    const spokes = Array.from({ length: 6 }, (_, i) => {
      const a = (i / 6) * Math.PI * 2 + 0.3;
      return roughLine(52 + Math.cos(a) * 9, 246 + Math.sin(a) * 9, 52 + Math.cos(a) * 21, 246 + Math.sin(a) * 21, {
        seed: `gm3-13-spoke-${i}`,
        stroke: "#8a6a2f",
        strokeWidth: 1.2,
        roughness: 1,
      });
    }).flat();
    return {
      bed: [
        ...roughLine(10, 208, 186, 208, {
          seed: "gm3-13-bed-a",
          stroke: "#8a6a2f",
          strokeWidth: 3,
          roughness: 1.1,
        }),
        ...roughLine(10, 220, 186, 220, {
          seed: "gm3-13-bed-b",
          stroke: "#8a6a2f",
          strokeWidth: 3,
          roughness: 1.1,
        }),
        ...roughLine(84, 214, 182, 214, {
          seed: "gm3-13-bed-screw",
          stroke: "#6e675e",
          strokeWidth: 1.2,
          roughness: 1.2,
        }),
        ...roughLine(96, 202, 96, 226, {
          seed: "gm3-13-bed-tie-a",
          stroke: "#8a6a2f",
          strokeWidth: 2,
          roughness: 1,
        }),
        ...roughLine(140, 202, 140, 226, {
          seed: "gm3-13-bed-tie-b",
          stroke: "#8a6a2f",
          strokeWidth: 2,
          roughness: 1,
        }),
        ...roughLine(182, 202, 182, 226, {
          seed: "gm3-13-bed-tie-c",
          stroke: "#8a6a2f",
          strokeWidth: 2,
          roughness: 1,
        }),
        ...roughRect(158, 184, 14, 24, {
          seed: "gm3-13-bed-post",
          stroke: "#8a6a2f",
          strokeWidth: 1.6,
          roughness: 1.1,
          fill: "#b99a55",
        }),
      ],
      wheel: [
        ...roughEllipse(122, 134, 104, 104, {
          seed: "gm3-13-wheel",
          stroke: "#8a6a2f",
          strokeWidth: 2.4,
          roughness: 1.2,
          fill: "#c9a36a",
        }),
        ...roughEllipse(122, 134, 84, 84, {
          seed: "gm3-13-wheel-stitchline",
          stroke: "#6e675e",
          strokeWidth: 1.3,
          roughness: 1.6,
        }),
        ...grain,
        ...stitch,
        ...roughEllipse(122, 134, 28, 28, {
          seed: "gm3-13-wheel-hub",
          stroke: "#6e675e",
          strokeWidth: 1.6,
          roughness: 1.2,
          fill: "#b99a55",
        }),
      ],
      headstock: [
        ...roughRect(8, 86, 76, 110, {
          seed: "gm3-13-headstock",
          stroke: "#8a6a2f",
          strokeWidth: 2.2,
          roughness: 1.2,
          fill: "#d8b56a",
        }),
        ...roughRect(22, 72, 52, 16, {
          seed: "gm3-13-headstock-top",
          stroke: "#8a6a2f",
          strokeWidth: 1.8,
          roughness: 1.2,
          fill: "#c9a36a",
        }),
        ...roughRect(15, 102, 40, 28, {
          seed: "gm3-13-headstock-plate",
          stroke: "#6e675e",
          strokeWidth: 1.3,
          roughness: 1.1,
          fill: "#f6f0e3",
        }),
        ...roughLine(21, 111, 49, 111, {
          seed: "gm3-13-plate-line1",
          stroke: "#2f5d8c",
          strokeWidth: 1.6,
          roughness: 1,
        }),
        ...roughLine(21, 119, 41, 119, {
          seed: "gm3-13-plate-line2",
          stroke: "#6e675e",
          strokeWidth: 1.2,
          roughness: 1,
        }),
        ...roughLine(22, 142, 38, 152, {
          seed: "gm3-13-plate-line3",
          stroke: "#275a3a",
          strokeWidth: 1.6,
          roughness: 1,
        }),
        ...roughLine(38, 152, 54, 142, {
          seed: "gm3-13-plate-line4",
          stroke: "#275a3a",
          strokeWidth: 1.6,
          roughness: 1,
        }),
        ...roughLine(12, 176, 80, 176, {
          seed: "gm3-13-headstock-band",
          stroke: "#8a6a2f",
          strokeWidth: 1.6,
          roughness: 1,
        }),
        ...roughLine(20, 186, 72, 186, {
          seed: "gm3-13-headstock-foot",
          stroke: "#6e675e",
          strokeWidth: 1.3,
          roughness: 1,
        }),
      ],
      crank: [
        ...roughEllipse(52, 246, 68, 68, {
          seed: "gm3-13-crank",
          stroke: "#8a6a2f",
          strokeWidth: 2.4,
          roughness: 1.2,
          fill: "#c9a36a",
        }),
        ...roughEllipse(52, 246, 48, 48, {
          seed: "gm3-13-crank-inner",
          stroke: "#6e675e",
          strokeWidth: 1.4,
          roughness: 1.3,
        }),
        ...spokes,
        ...roughLine(52, 246, 88, 220, {
          seed: "gm3-13-crankarm",
          stroke: "#2f5d8c",
          strokeWidth: 4,
          roughness: 1,
        }),
        ...roughEllipse(93, 215, 20, 20, {
          seed: "gm3-13-crankhandle",
          stroke: "#6e675e",
          strokeWidth: 2,
          roughness: 1,
          fill: "#b99a55",
        }),
        ...roughEllipse(52, 246, 14, 14, {
          seed: "gm3-13-crankhub",
          stroke: "#23201c",
          strokeWidth: 1.8,
          roughness: 1,
          fill: "#d8b56a",
        }),
      ],
      slideframe: roughRect(3, 3, 394, 154, {
        seed: "gm3-13-slide",
        stroke: "#8a6a2f",
        strokeWidth: 1.6,
        roughness: 1.1,
      }),
      clamps: [
        ...roughRect(2, 14, 15, 132, {
          seed: "gm3-13-carriage-l",
          stroke: "#8a6a2f",
          strokeWidth: 1.6,
          roughness: 1,
          fill: "#d8b56a",
        }),
        ...roughRect(383, 14, 15, 132, {
          seed: "gm3-13-carriage-r",
          stroke: "#8a6a2f",
          strokeWidth: 1.6,
          roughness: 1,
          fill: "#d8b56a",
        }),
      ],
      tick: [
        ...roughLine(3, 12, 10, 19, { seed: "gm3-13-tick-a", stroke: "#275a3a", strokeWidth: 2.6 }),
        ...roughLine(10, 19, 24, 3, { seed: "gm3-13-tick-b", stroke: "#275a3a", strokeWidth: 2.6 }),
      ],
    };
  }, []);

  const goStation = (next: number) => {
    const s = Math.max(0, Math.min(LAST, next));
    setStation(s);
    setSceneMsg(stationAnnouncement(s, head, layer));
  };

  const pickHead = (h: number) => {
    setHead(h);
    setSceneMsg(headAnnouncement(h, station, layer));
  };

  const pickLayer = (L: Layer31) => {
    setLayer(L);
    setSceneMsg(layerAnnouncement(L));
  };

  const resetAll = () => {
    setStation(0);
    setHead(0);
    setLayer(0);
    setSceneMsg(stationAnnouncement(0, 0, 0));
  };

  const jumpToLine = (line: number) => {
    goStation(stationForLine(line));
  };

  const onSelect = (e: ChangeEvent<HTMLSelectElement>) => {
    const v = e.target.value;
    setCheckCount((n) => n + 1);
    if (solved) {
      setPick(CORRECT_LINE_33);
      setCheckKind("solved");
      setCheckMsg(REVEAL_33);
      return;
    }
    if (v === "") {
      setPick("");
      return;
    }
    const fb = selectFeedback(v);
    if (!fb) return;
    if (fb.kind === "solved") {
      setSolved(true);
      setPick(CORRECT_LINE_33);
      setCheckKind("solved");
      setCheckMsg(fb.text);
    } else {
      setPick("");
      setCheckKind("nudge");
      setCheckMsg(fb.text);
    }
  };

  return (
    <section className="gm3-root gm3-13" aria-label="Hand-cranked attention.py code walker">
      <p className="gm3-handline">Crank the lathe, one station at a time.</p>
      <p className="gm3-sr-only" aria-live="polite">
        {sceneMsg}
      </p>

      <div className="gm3-13-lathe">
        <svg className="gm3-13-latheart" viewBox="0 0 180 300" aria-hidden="true">
          <Paths paths={art.bed} />
          <Paths paths={art.wheel} />
          <Paths paths={art.headstock} />
          <g
            className="gm3-13-crankwheel"
            style={{ transform: `rotate(${station * 30}deg)`, transformOrigin: "52px 246px", transformBox: "view-box" }}
          >
            <Paths paths={art.crank} />
          </g>
          <path d="M 14 238 Q 1 210 21 190" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
          <path d="M 21 190 l -9 3 M 21 190 l 1 9" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
          <text x="5" y="184" fontSize="12" fill="#6e675e" fontFamily="Patrick Hand, Segoe Print, cursive">
            step
          </text>
        </svg>
      </div>

      <div className="gm3-13-code">
        <CodeBlock
          code={ATTENTION_CODE}
          label="attention.py"
          output={ATTENTION_OUT}
          activeLine={cur.line}
          highlightLines={HIGHLIGHT_LINES}
          onLineClick={jumpToLine}
        />
      </div>

      <div className={`gm3-13-carriage${solved ? " is-solved" : ""}`}>
        <svg className="gm3-13-carriageart" viewBox="0 0 400 160" preserveAspectRatio="none" aria-hidden="true">
          <Paths paths={art.clamps} />
        </svg>
        <div className="gm3-13-slide">
          <svg className="gm3-13-slideframe" viewBox="0 0 400 160" preserveAspectRatio="none" aria-hidden="true">
            <Paths paths={art.slideframe} />
          </svg>
          <div className="gm3-13-slidehead">
            <span className="gm3-13-stagelabel gm3-hand">{cur.label}</span>
            <ShapeTag tone="blue">{cur.shape}</ShapeTag>
            <span className="gm3-13-stationring gm3-mono">
              station {station + 1} of {STATIONS.length}
            </span>
          </div>
          <div className="gm3-13-caption gm3-mono">{cur.caption}</div>
          <div
            key={`${station}-${head}-${layer}`}
            className={`gm3-13-probe gm3-mono${reduced ? "" : " gm3-13-fade"}`}
          >
            {lines.map((ln, i) => (
              <span key={i} className="gm3-13-probeline">
                {ln}
              </span>
            ))}
          </div>
          {station === 7 && (
            <>
              <div className="gm3-13-slidenote gm3-hand">T = 5: same mask in both layers</div>
              <div className="gm3-13-slidenote gm3-hand">T = 5 fits the 8-seat window</div>
            </>
          )}
          {(station === 9 || station === 10) && <div className="gm3-13-slidenote gm3-hand">all 4 heads mixed</div>}
          <div className="gm3-13-blankrow">
            <span className="gm3-hand gm3-13-blanklabel">line 18:</span>
            {solved ? (
              <code className="gm3-13-blankfilled">{CORRECT_LINE_33}</code>
            ) : (
              <span className="gm3-13-blankdots" aria-hidden="true">
                · · · · · · · · · · · ·
              </span>
            )}
            <span className="gm3-13-capnote gm3-hand">cap before mask</span>
          </div>
          {solved && (
            <svg className="gm3-13-slidetick" viewBox="0 0 27 22" aria-hidden="true">
              <Paths paths={art.tick} />
            </svg>
          )}
        </div>
      </div>

      <div className="gm3-13-controls">
        <div className="gm3-13-steppers">
          <button type="button" className="gm3-13-btn" disabled={station === 0} onClick={() => goStation(station - 1)}>
            Back
          </button>
          <button type="button" className="gm3-13-btn" disabled={station === LAST} onClick={() => goStation(station + 1)}>
            Step
          </button>
          <button type="button" className="gm3-13-btn" onClick={resetAll}>
            Reset
          </button>
        </div>

        <div className="gm3-13-headsel">
          <span className="gm3-hand gm3-13-ctrl-label">Head</span>
          <div className="gm3-13-headdiscs" role="group" aria-label="Head">
            {Array.from({ length: TINY.heads }, (_, h) => (
              <button
                key={h}
                type="button"
                className={`gm3-13-headdisc${head === h ? " is-active" : ""}`}
                aria-pressed={head === h}
                aria-label={`Head ${h}`}
                onClick={() => pickHead(h)}
              >
                {h}
              </button>
            ))}
          </div>
          <span className="gm3-hand gm3-13-headrule">
            head {head} → KV {Math.floor(head / 2)}
          </span>
        </div>

        <div className="gm3-13-layersel">
          <div className="gm3-13-layerbtns" role="group" aria-label="Layer">
            <button
              type="button"
              className={`gm3-13-layertag${layer === 0 ? " is-active" : ""}`}
              aria-pressed={layer === 0}
              onClick={() => pickLayer(0)}
            >
              Layer 0 · local {W}
            </button>
            <button
              type="button"
              className={`gm3-13-layertag${layer === 1 ? " is-active" : ""}`}
              aria-pressed={layer === 1}
              onClick={() => pickLayer(1)}
            >
              Layer 1 · global
            </button>
          </div>
          <span className="gm3-13-formula gm3-mono">
            {layer === 0 ? `(j <= i) & (i - j < ${W})` : "(j <= i)"}
          </span>
        </div>
      </div>

      <div className="gm3-13-check">
        <p className="gm3-13-prompt">{CHECK33_PROMPT}</p>
        <div className="gm3-13-selectrow">
          <label htmlFor="gm3-13-line" className="gm3-13-selectlabel">
            {CHECK33_LABEL}
          </label>
          <select id="gm3-13-line" className="gm3-13-select" value={pick} onChange={onSelect}>
            <option value="">Choose a line…</option>
            {LINE_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </div>
        <p className={`gm3-check-msg gm3-13-checkmsg${checkKind === "nudge" ? " is-nudge" : " is-solved"}`} aria-live="polite">
          {checkMsg && <span key={checkCount}>{checkMsg}</span>}
        </p>
      </div>

      <div className="gm3-prose gm3-13-prose">
        <p>Tiny Gemma's whole attention pass runs on a batch of two rows of five seats. Each station is one step in order.</p>
        <p>
          Watch the order: scale by <Py>0.25</Py>, then cap with <Py>50·tanh</Py>, then mask, then softmax. With five seats
          both layers mask the same cells; the 8-seat window only bites past eight seats.
        </p>
        <p>The glass slide shows the chosen head and layer. All four heads mix at the end, and every output is finite.</p>
      </div>

      <div className="gm3-snippet">
        <ul className="gm3-points">
          <li>
            <Py>s = 50 * np.tanh(s / 50)</Py> — line 18: the softcap at 50, after the 0.25 scale on line 17 and before the
            mask and softmax
          </li>
          <li>
            <Py>allow = (j &lt;= i) if layer else ((j &lt;= i) &amp; (i - j &lt; 8))</Py> — line 20: layer 0 local window
            8, layer 1 global causal
          </li>
        </ul>
      </div>

      <div className="gm3-bridgewrap">
        <MarginNote tone="pencil">Next lesson: the GeGLU furnace between the sandwich norms.</MarginNote>
      </div>
    </section>
  );
}
