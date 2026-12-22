import { useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import { TINY } from "../../data";
import {
  CHECK31_PROMPT,
  CHECK31_REVEAL,
  GRID_T,
  TOTALS,
  WINDOWS_CODE,
  WINDOWS_OUT,
  announce31,
  check31,
  isVisible,
  visibleCols,
  type Layer31,
  Paths,
} from "./parts";
import "./lesson.css";

const W = TINY.slidingWindow;

function clampRow(v: number): number {
  return Math.max(0, Math.min(GRID_T - 1, v));
}

export default function Ch3_1Windows() {
  const [layer, setLayer] = useState<Layer31>(0);
  const [row, setRow] = useState(10);
  const [solved, setSolved] = useState(false);
  const [sceneMsg, setSceneMsg] = useState(() => announce31(10, 0));
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"nudge" | "solved">("nudge");
  const [checkCount, setCheckCount] = useState(0);

  const cellsRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  const art = useMemo(() => {
    return {
      frame: roughRect(4, 4, 592, 452, {
        seed: "gm3-11-frame",
        stroke: "#8a6a2f",
        strokeWidth: 2.2,
        roughness: 1.2,
      }),
      sash: roughRect(3, 3, 244, 64, {
        seed: "gm3-11-sash",
        stroke: "#8a6a2f",
        strokeWidth: 2.4,
        roughness: 1.1,
      }),
      track: Array.from({ length: 12 }, (_, i) =>
        roughLine(8, 14 + i * 28, 30, 14 + i * 28, {
          seed: `gm3-11-track-${i}`,
          stroke: "#6e675e",
          strokeWidth: 1.6,
          roughness: 1.1,
        })
      ),
      rowArrow: roughArrow(10, 6, 62, 24, {
        seed: "gm3-11-rowarrow",
        stroke: "#c8462f",
        strokeWidth: 1.9,
        roughness: 1.6,
      }),
      tick: [
        ...roughLine(3, 12, 10, 19, { seed: "gm3-11-tick-a", stroke: "#275a3a", strokeWidth: 2.6 }),
        ...roughLine(10, 19, 24, 3, { seed: "gm3-11-tick-b", stroke: "#275a3a", strokeWidth: 2.6 }),
      ],
    };
  }, []);

  const { L, R, count } = visibleCols(row, layer);
  const gridCells = useMemo(() => {
    const out: { i: number; j: number; vis: boolean }[] = [];
    for (let i = 0; i < GRID_T; i++) {
      for (let j = 0; j < GRID_T; j++) {
        out.push({ i, j, vis: isVisible(i, j, layer) });
      }
    }
    return out;
  }, [layer]);

  const goRow = (next: number, forLayer: Layer31 = layer) => {
    const r = clampRow(next);
    setRow(r);
    setSceneMsg(announce31(r, forLayer));
  };

  const changeLayer = (on: boolean) => {
    const next: Layer31 = on ? 1 : 0;
    setLayer(next);
    setSceneMsg(announce31(row, next));
  };

  const rowFromY = (clientY: number): number | null => {
    const el = cellsRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.height <= 0) return null;
    const frac = (clientY - rect.top) / rect.height;
    return clampRow(Math.floor(frac * GRID_T));
  };

  const dragFromPointer = (clientY: number) => {
    const next = rowFromY(clientY);
    if (next !== null && next !== row) goRow(next);
  };

  const onHandleKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    switch (e.key) {
      case "ArrowUp":
      case "ArrowLeft":
        next = row - 1;
        break;
      case "ArrowDown":
      case "ArrowRight":
        next = row + 1;
        break;
      case "PageUp":
        next = row - 4;
        break;
      case "PageDown":
        next = row + 4;
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = GRID_T - 1;
        break;
      default:
        return;
    }
    e.preventDefault();
    goRow(next);
  };

  const onHandlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = true;
    dragFromPointer(e.clientY);
  };
  const onHandlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (draggingRef.current) dragFromPointer(e.clientY);
  };
  const onHandlePointerEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const onTrackDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = true;
    dragFromPointer(e.clientY);
  };
  const onTrackMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (draggingRef.current) dragFromPointer(e.clientY);
  };
  const onTrackEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const tapCell = (j: number) => {
    setCheckCount((n) => n + 1);
    if (solved) {
      setCheckKind("solved");
      setCheckMsg(CHECK31_REVEAL);
      return;
    }
    const res = check31(row, layer, j);
    setCheckKind(res.kind);
    setCheckMsg(res.text);
    if (res.kind === "solved") setSolved(true);
  };

  const rowLine = row + 1;
  const readoutCols = count === 1 ? `column ${L}` : `columns ${L}–${R}`;
  const modeText = layer === 0 ? `local window ${W}` : "global";

  return (
    <section className="gm3-root gm3-11" aria-label="Sliding sash over a twelve by twelve score grid">
      <div className="gm3-11-top">
        <div className="gm3-11-toggle">
          <Toggle
            id="gm3-11-layer"
            label="Attention layer"
            checked={layer === 1}
            onChange={changeLayer}
            offText={`Layer 0 · local ${W}`}
            onText="Layer 1 · global"
          />
        </div>
        <p className="gm3-handline">Slide the sash, count the clear seats.</p>
      </div>

      <p className="gm3-sr-only" aria-live="polite">
        {sceneMsg}
      </p>

      <div className="gm3-11-stage">
        <button
          type="button"
          className="gm3-11-ctrl gm3-11-minus"
          disabled={row === 0}
          onClick={() => goRow(row - 1)}
        >
          Row −
        </button>

        <div className="gm3-11-window">
          <svg className="gm3-11-frameart" viewBox="0 0 600 460" preserveAspectRatio="none" aria-hidden="true">
            <Paths paths={art.frame} />
          </svg>
          <div className="gm3-11-slidetag gm3-hand" aria-hidden="true">
            slide the sash
          </div>
          <div className="gm3-11-notes-top">
            <MarginNote tone="pencil">2B width 2,048, not 2,304</MarginNote>
            <span className="gm3-hand gm3-11-windowtag">window {W} = current + {W - 1} before</span>
          </div>

          <div className="gm3-11-colhead" aria-hidden="true">
            <span className="gm3-11-corner" />
            {Array.from({ length: GRID_T }, (_, j) => (
              <span key={j} className="gm3-11-colnum">
                {j}
              </span>
            ))}
          </div>

          <div className="gm3-11-bodyrow">
            <div className="gm3-11-rowhead" aria-hidden="true">
              {Array.from({ length: GRID_T }, (_, i) => (
                <span key={i} className={`gm3-11-rownum${i === row ? " is-active" : ""}`}>
                  {i}
                </span>
              ))}
            </div>

            <div className="gm3-11-gridwrap">
              <div className="gm3-11-cellarea">
                <div className="gm3-11-cells" ref={cellsRef} aria-hidden="true">
                  {gridCells.map((c) => (
                    <span
                      key={`${c.i}-${c.j}`}
                      className={`gm3-11-gcell ${c.vis ? "is-clear" : "is-masked"}`}
                    />
                  ))}
                </div>
                <div className="gm3-11-frostgrid" aria-hidden="true">
                  {row > 0 && <span className="gm3-11-frost" style={{ gridRow: `1 / ${rowLine}`, gridColumn: "1 / 13" }} />}
                  {row < GRID_T - 1 && (
                    <span className="gm3-11-frost" style={{ gridRow: `${rowLine + 1} / 13`, gridColumn: "1 / 13" }} />
                  )}
                  {L > 0 && (
                    <span
                      className="gm3-11-frost"
                      style={{ gridRow: `${rowLine} / ${rowLine + 1}`, gridColumn: `1 / ${L + 1}` }}
                    />
                  )}
                  {R < GRID_T - 1 && (
                    <span
                      className="gm3-11-frost"
                      style={{ gridRow: `${rowLine} / ${rowLine + 1}`, gridColumn: `${R + 2} / 13` }}
                    />
                  )}
                  <span
                    className="gm3-11-slot"
                    style={{ gridRow: `${rowLine} / ${rowLine + 1}`, gridColumn: `${L + 1} / ${R + 2}` }}
                  />
                </div>
              </div>

              <div
                className="gm3-11-track"
                aria-hidden="true"
                onPointerDown={onTrackDown}
                onPointerMove={onTrackMove}
                onPointerUp={onTrackEnd}
                onPointerCancel={onTrackEnd}
                onClick={(e) => dragFromPointer(e.clientY)}
              >
                <svg viewBox="0 0 36 340" preserveAspectRatio="none" aria-hidden="true">
                  <Paths paths={art.track.flat()} />
                </svg>
              </div>

              <div className="gm3-11-handlelayer">
                <div
                  className="gm3-11-handle"
                  role="slider"
                  tabIndex={0}
                  aria-valuemin={0}
                  aria-valuemax={GRID_T - 1}
                  aria-valuenow={row}
                  aria-valuetext={`row ${row}`}
                  aria-label="Sash query row"
                  style={{ gridRow: `${rowLine} / ${rowLine + 1}`, gridColumn: "12 / 13" }}
                  onKeyDown={onHandleKey}
                  onPointerDown={onHandlePointerDown}
                  onPointerMove={onHandlePointerMove}
                  onPointerUp={onHandlePointerEnd}
                  onPointerCancel={onHandlePointerEnd}
                >
                  <span className="gm3-11-grip" aria-hidden="true" />
                </div>
              </div>
            </div>
          </div>

          <div className="gm3-11-rowcallout" aria-hidden="true">
            <span className="gm3-11-rowtag gm3-hand">row {row}</span>
            <svg viewBox="0 0 72 32" className="gm3-11-rowarrow">
              <Paths paths={art.rowArrow} />
            </svg>
          </div>
        </div>

        <button
          type="button"
          className="gm3-11-ctrl gm3-11-plus"
          disabled={row === GRID_T - 1}
          onClick={() => goRow(row + 1)}
        >
          Row +
        </button>

        <div className="gm3-11-readoutblock">
          <p className="gm3-11-readout gm3-mono">
            layer {layer} · {modeText} · row {row} · {readoutCols} · {count} visible of 12
          </p>
          <div className="gm3-11-readoutfoot">
            <span className="gm3-hand gm3-11-wtag">W = {W}</span>
            <span className="gm3-11-total">all 12 rows: {TOTALS[layer]} clear</span>
          </div>
        </div>

        <div className="gm3-11-checkprompt">
          <p className="gm3-11-prompt">{CHECK31_PROMPT}</p>
        </div>

        <div className="gm3-11-strip" role="group" aria-label={`Row ${row} cells`}>
          {Array.from({ length: GRID_T }, (_, j) => {
            const vis = isVisible(row, j, layer);
            const ticked = solved && row === 10 && j === 3;
            return (
              <button
                key={j}
                type="button"
                className={`gm3-11-cell${vis ? " is-clear" : " is-masked"}${ticked ? " is-ticked" : ""}`}
                aria-label={`Cell (${row}, ${j}), column ${j}, ${vis ? "visible" : "masked"} in layer ${layer}`}
                onClick={() => tapCell(j)}
              >
                <span className="gm3-11-cellnum">{j}</span>
                {vis ? (
                  <span className="gm3-11-dot" aria-hidden="true" />
                ) : (
                  <span className="gm3-11-maskword" aria-hidden="true">
                    masked
                  </span>
                )}
                {ticked && (
                  <svg className="gm3-11-tick" viewBox="0 0 27 22" aria-hidden="true">
                    <Paths paths={art.tick} />
                  </svg>
                )}
              </button>
            );
          })}
        </div>

        <p className={`gm3-check-msg gm3-11-checkmsg${checkKind === "nudge" ? " is-nudge" : " is-solved"}`} aria-live="polite">
          {checkMsg && (
            <span key={checkCount} className={checkKind === "nudge" ? "gm3-11-slideback" : ""}>
              {checkMsg}
            </span>
          )}
        </p>

        <div className="gm3-11-stripfoot" aria-hidden="true">
          <span className="gm3-11-stripbracket gm3-mono">
            row {row}: {L}
            {L === R ? "" : `–${R}`}
          </span>
          <span className="gm3-11-stripcount gm3-hand">{count} of 12</span>
        </div>
      </div>

      <div className="gm3-11-sliprow">
        <span className="gm3-11-tapedslip">real Gemma 2: local window 4,096</span>
      </div>

      <div className="gm3-prose gm3-11-prose">
        <p>
          Rows are queries; columns are keys. Gemma 2 alternates windows: <Py>layer 0</Py> sees the current seat plus at
          most 7 before it; <Py>layer 1</Py> sees the whole prompt.
        </p>
        <p>
          The sash's clear slot shows what one row can see. In layer 0, row 10 starts at column 3: seats 0, 1 and 2
          sit outside the 8-seat window. Layer 1 leaves columns 0 through 10 clear.
        </p>
      </div>

      <div className="gm3-snippet">
        <CodeBlock code={WINDOWS_CODE} label="windows.py" output={WINDOWS_OUT} />
        <ul className="gm3-points">
          <li>
            <Py>local = (j &lt;= i) &amp; (i - j &lt; W)</Py> — the current seat plus at most seven behind: layer 0 row 10
            starts at column 3
          </li>
          <li>
            <Py>far = (j &lt;= i)</Py> — layer 1 keeps every earlier seat, so row 10 starts at column 0.
          </li>
        </ul>
      </div>

      <div className="gm3-bridgewrap">
        <MarginNote tone="pencil">Next: the cap that squeezes each score before this mask.</MarginNote>
      </div>
    </section>
  );
}
