import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY } from "../../data";
import {
  CHECK_PANES,
  CHECK_PANE_CORRECT,
  DRAWERS,
  DRAWER_BY_ID,
  first3,
  RoughPaths,
  Tick,
} from "./parts";
import "./lesson.css";

const EMBEDDING_CODE = `import numpy as np

rng = np.random.default_rng(0)
emb = rng.normal(size=(256, 64))                 # (vocab, d_model), 16,384 params
ids = np.array([116, 103, 32])                   # b"t", b"g", b" " in raw bytes
raw = emb[ids]                                   # (3, 64) one catalog row per id
x = raw * np.sqrt(64)                            # scale by sqrt(d_model) = 8
print(raw.shape, x.shape, emb.size)
print(np.allclose(x[0], emb[116] * 8))
print(np.round(x[0, :3], 3))`;

const EMBEDDING_OUT = `(3, 64) (3, 64) 16384
True
[-7.131 -7.559  1.286]`;

const INITIAL_STATUS =
  "Drawer 116 open, byte t. Loupe \u00d78: block input starts -7.131, -7.559, 1.286. Output window stays raw emb: -0.891, -0.945, 0.161.";

function bare3(vals: readonly string[]): string {
  return vals.slice(0, 3).join(", ");
}

type PaneFeedback = "none" | "reveal" | "miss1" | "miss3";

export default function Ch2_0Embedding() {
  const [open, setOpen] = useState<116 | 103 | 32>(116);
  const [scale8, setScale8] = useState(true);
  const [status, setStatus] = useState({ msg: INITIAL_STATUS, n: 0 });
  const [openPane, setOpenPane] = useState<number | null>(null);
  const [missed, setMissed] = useState<number | null>(null);
  const [tiltPane, setTiltPane] = useState<number | null>(null);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: PaneFeedback; n: number }>({
    kind: "none",
    n: 0,
  });

  const announce = (msg: string) => setStatus((s) => ({ msg, n: s.n + 1 }));

  const art = useMemo(() => {
    const drawer = (id: number) =>
      roughRect(2, 2, 246, 58, {
        seed: `gm2-20-drawer-${id}`,
        stroke: "#5c544a",
        strokeWidth: 1.8,
        roughness: 1.4,
      });
    const handle = (id: number) => [
      ...roughLine(8, 8, 8, 21, {
        seed: `gm2-20-handle-${id}-l`,
        stroke: "#8b6a35",
        strokeWidth: 2.6,
        roughness: 1.1,
      }),
      ...roughLine(52, 8, 52, 21, {
        seed: `gm2-20-handle-${id}-r`,
        stroke: "#8b6a35",
        strokeWidth: 2.6,
        roughness: 1.1,
      }),
      ...roughLine(8, 8, 30, 5, {
        seed: `gm2-20-handle-${id}-a`,
        stroke: "#8b6a35",
        strokeWidth: 2.8,
        roughness: 1.1,
      }),
      ...roughLine(30, 5, 52, 8, {
        seed: `gm2-20-handle-${id}-b`,
        stroke: "#8b6a35",
        strokeWidth: 2.8,
        roughness: 1.1,
      }),
    ];
    return {
      cabinet: roughRect(2, 2, 246, 252, {
        seed: "gm2-20-cabinet",
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.6,
      }),
      drawer,
      handle,
      loupe: [
        ...roughEllipse(30, 30, 50, 50, {
          seed: "gm2-20-loupe",
          stroke: "#8b6a35",
          strokeWidth: 3,
          roughness: 1.2,
        }),
        ...roughLine(43, 43, 58, 58, {
          seed: "gm2-20-loupe-handle",
          stroke: "#8b6a35",
          strokeWidth: 4.2,
          roughness: 1,
        }),
        ...roughLine(19, 21, 29, 15, {
          seed: "gm2-20-loupe-glint",
          stroke: "#2f5d8c",
          strokeWidth: 1.5,
          roughness: 0.8,
        }),
      ],
      tray: roughRect(3, 3, 294, 102, {
        seed: "gm2-20-tray",
        stroke: "#b8ad9b",
        strokeWidth: 1.5,
        roughness: 1.5,
      }),
      output: roughRect(2, 2, 266, 84, {
        seed: "gm2-20-output",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.2,
      }),
      arrow: roughArrow(7, 10, 56, 10, {
        seed: "gm2-20-arrow",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.3,
      }),
    };
  }, []);

  const drawer = DRAWER_BY_ID[open];
  const shownVals = scale8 ? drawer.scaled : drawer.raw;

  const openDrawer = (id: 116 | 103 | 32) => {
    setOpen(id);
    const d = DRAWER_BY_ID[id];
    if (scale8) {
      announce(
        `Drawer ${d.id} open, byte ${d.name}. Loupe \u00d78: block input starts ${bare3(
          d.scaled
        )}. Output window stays raw emb: ${bare3(d.raw)}.`
      );
    } else {
      announce(
        `Drawer ${d.id} open, byte ${d.name}. Loupe \u00d71: catalog row starts ${bare3(
          d.raw
        )}. Output window stays raw emb: ${bare3(d.raw)}.`
      );
    }
  };

  const toggleScale = (next: boolean) => {
    setScale8(next);
    const d = DRAWER_BY_ID[open];
    if (next) {
      announce(
        `Loupe \u00d78: row ${d.id} scaled by 8; block input starts ${bare3(
          d.scaled
        )}. Output window stays raw emb.`
      );
    } else {
      announce(
        `Loupe \u00d71: raw catalog row ${d.id}; starts ${bare3(d.raw)}. Output window stays raw emb.`
      );
    }
  };

  const tapPane = (i: number) => {
    if (missed !== null && missed !== i) setTiltPane(missed);
    setPick(i);
    setOpenPane(i);
    if (i === CHECK_PANE_CORRECT) {
      setMissed(null);
      setSolved(true);
      setFeedback((f) => ({ kind: "reveal", n: f.n + 1 }));
    } else {
      setMissed(i);
      const kind: PaneFeedback = solved ? "reveal" : i === 0 ? "miss1" : "miss3";
      setFeedback((f) => ({ kind, n: f.n + 1 }));
    }
  };

  return (
    <div className="gm2-20" data-open={open}>
      <p className="gm2-hand gm2-20-hand">Pull a drawer. Turn the loupe.</p>

      <section className="gm2-20-stage" aria-label="Catalog cabinet">
        <div className="gm2-20-cab">
          <RoughPaths
            paths={art.cabinet}
            className="gm2-20-cab-art"
            viewBox="0 0 250 256"
            preserveAspectRatio="none"
          />
          <div className="gm2-20-rail">
            <span className="gm2-20-rail-label">
              catalog · emb ({TINY.vocab}, {TINY.dModel})
            </span>
          </div>
          <div className="gm2-20-drawers">
            {DRAWERS.map((d) => (
              <button
                key={d.id}
                type="button"
                className={`gm2-20-drawer gm2-20-drawer--${d.id}${
                  open === d.id ? " gm2-20-drawer--open" : ""
                }`}
                aria-expanded={open === d.id}
                aria-controls="gm2-20-tray"
                aria-label={`Drawer ${d.name}, byte ${d.id}`}
                onClick={() => openDrawer(d.id)}
              >
                <RoughPaths
                  paths={art.drawer(d.id)}
                  className="gm2-20-drawer-art"
                  viewBox="0 0 250 62"
                  preserveAspectRatio="none"
                />
                <span className="gm2-20-handle" aria-hidden="true">
                  <RoughPaths paths={art.handle(d.id)} viewBox="0 0 60 28" />
                </span>
                <span className="gm2-20-drawer-plate" aria-hidden="true">
                  <span className="gm2-20-plate-main">
                    {d.id === 32 ? (
                      <>
                        <span className="gm2-20-spaceq">" "</span>
                        <span> · 32</span>
                        <span className="gm2-20-spacebox" />
                      </>
                    ) : (
                      d.plate
                    )}
                  </span>
                  {d.id === 32 && <span className="gm2-20-spacelab">space</span>}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="gm2-20-side">
          <div className="gm2-20-loupe">
            <span className="gm2-20-loupe-art" aria-hidden="true">
              <RoughPaths paths={art.loupe} viewBox="0 0 64 64" />
            </span>
            <Toggle
              id="gm2-20-loupe"
              label="Loupe"
              checked={scale8}
              onChange={toggleScale}
              offText="×1"
              onText="×8"
            />
          </div>

          <div className="gm2-20-tray" id="gm2-20-tray" key={open}>
            <RoughPaths
              paths={art.tray}
              className="gm2-20-tray-art"
              viewBox="0 0 300 108"
              preserveAspectRatio="none"
            />
            <div className="gm2-20-tray-top">
              <span className="gm2-20-tray-tag">
                {scale8 ? "block input · ×8" : "catalog row · ×1"}
              </span>
              <MarginNote tone="pencil" className="gm2-20-tray-more">
                … {TINY.dModel - 8} more
              </MarginNote>
            </div>
            <div
              className="gm2-20-tray-nums"
              key={scale8 ? "x8" : "x1"}
              aria-hidden="true"
            >
              {shownVals.map((v, i) => (
                <span key={i} className="gm2-20-tray-num">
                  {v}
                </span>
              ))}
            </div>
            <p className="gm2-20-tray-foot">
              <MarginNote tone="pencil">
                first 8 of {TINY.dModel} shown
              </MarginNote>
            </p>
          </div>

          <p
            className="gm2-20-readout"
            key={`${open}-${scale8 ? "x8" : "x1"}`}
          >
            row {open} · {TINY.dModel} numbers · {scale8 ? "×8" : "×1"} → first
            3: {first3(shownVals)}
          </p>

          <div className="gm2-20-output">
            <div className="gm2-20-arrow-note" aria-hidden="true">
              <RoughPaths
                paths={art.arrow}
                className="gm2-20-arrow-art"
                viewBox="0 0 66 20"
              />
              <MarginNote tone="pencil" className="gm2-20-arrow-text">
                raw emb stays raw
              </MarginNote>
            </div>
            <div className="gm2-20-output-pane">
              <RoughPaths
                paths={art.output}
                className="gm2-20-output-art"
                viewBox="0 0 270 88"
                preserveAspectRatio="none"
              />
              <span className="gm2-20-output-head">output window</span>
              <span className="gm2-20-output-sub">output head · raw emb · ×1</span>
              <span className="gm2-20-output-vals">{first3(drawer.raw)}</span>
            </div>
          </div>
        </div>
      </section>

      <p id="gm2-20-live" className="gm2-sr-only" role="status" aria-live="polite">
        <span key={status.n}>{status.msg}</span>
      </p>

      <div className="gm2-check gm2-20-check">
        <p className="gm2-check-prompt">
          A byte 116 (<Py>t</Py>) row is <Py>[0.5, -1.0, 0.25, 0.75]</Py> before
          scaling. Which strip enters the block?
        </p>
        <div className="gm2-20-panes" role="group" aria-label="Frosted panes">
          {CHECK_PANES.map((p, i) => {
            const vals = p.text.slice(1, -1).split(", ");
            const isClear = openPane === i || (solved && i === CHECK_PANE_CORRECT);
            const isOk = solved && i === CHECK_PANE_CORRECT;
            return (
              <button
                key={p.text}
                type="button"
                className={`gm2-20-pane${isClear ? " gm2-20-pane--clear" : ""}${
                  missed === i ? " gm2-20-pane--miss" : ""
                }${tiltPane === i ? " gm2-20-pane--tilt" : ""}${
                  isOk ? " gm2-20-pane--ok" : ""
                }`}
                aria-label={`Frosted pane ${i + 1}: ${p.text}`}
                aria-pressed={pick === i}
                onClick={() => tapPane(i)}
                onAnimationEnd={() => setTiltPane((t) => (t === i ? null : t))}
              >
                <span className="gm2-20-pane-vec" aria-hidden="true">
                  <span>[</span>
                  {vals.map((v, k) => (
                    <span key={k}>
                      <span
                        className={`gm2-20-pane-val${
                          k === 0 ? " gm2-20-pane-val--first" : ""
                        }`}
                      >
                        {v}
                      </span>
                      {k < vals.length - 1 ? ", " : ""}
                    </span>
                  ))}
                  <span>]</span>
                </span>
                {isOk && (
                  <span className="gm2-20-pane-ok" aria-hidden="true">
                    <Tick />
                    <span>enters ×8</span>
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <p
          id="gm2-20-check-live"
          className="gm2-20-feedback"
          role="status"
          aria-live="polite"
        >
          {feedback.kind !== "none" && (
            <span key={feedback.n}>
              {feedback.kind === "reveal" && (
                <>
                  <Py>[4.0, -8.0, 2.0, 6.0]</Py>: each number times 8 — 0.5 → 4.0,
                  -1.0 → -8.0, 0.25 → 2.0, 0.75 → 6.0. That is emb[116] × √64; the
                  output head still reads raw emb.
                </>
              )}
              {feedback.kind === "miss1" &&
                "That's the catalog row untouched, ×1. The block input is scaled by √64 = 8."}
              {feedback.kind === "miss3" &&
                "That's the row divided by 8. The block input multiplies by 8 instead."}
            </span>
          )}
        </p>
      </div>

      <div className="gm2-prose">
        <p>
          A token id is only an address. <Py>emb[id]</Py> fetches one 64-number
          row from the tied catalog.
        </p>
        <p>
          Gemma 2 scales that row by √64 = 8 before the block reads it. The tied
          output head later uses raw <Py>emb</Py>, unscaled.
        </p>
        <p className="gm2-bridge">
          Every scaled row now meets the first trim: RMSNorm, with weights that
          start at zero.
        </p>
      </div>

      <section className="gm2-code" aria-label="Python: embedding lookup">
        <CodeBlock label="embedding.py" code={EMBEDDING_CODE} output={EMBEDDING_OUT} />
        <ul className="gm2-points">
          <li>
            <code className="gm2-code-inline">
              raw = emb[ids]  # (3, 64) one catalog row per id
            </code>{" "}
            — one integer id selects one whole 64-number row; no arithmetic yet.
          </li>
          <li>
            <code className="gm2-code-inline">
              x = raw * np.sqrt(64)  # scale by sqrt(d_model) = 8
            </code>{" "}
            — the row that enters the block is the stored row times 8; the output
            head later uses raw <Py>emb</Py>.
          </li>
          <li>
            <code className="gm2-code-inline">print(np.round(x[0, :3], 3))</code>{" "}
            — the first three numbers of byte 116's scaled row are{" "}
            <Py>-7.131, -7.559, 1.286</Py>.
          </li>
        </ul>
      </section>
    </div>
  );
}
