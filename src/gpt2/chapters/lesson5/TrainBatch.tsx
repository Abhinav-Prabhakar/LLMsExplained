import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { byteGlyph, batchWindow, EXCERPT_X, EXCERPT_Y_BUG, EXCERPT_Y_FIXED } from "./math";
import { useElementSize } from "./useElementSize";

/* ------------------------------------------------------------------ */
/* Live 24-cell sliding window (always correctly shifted, row 4).      */
/* ------------------------------------------------------------------ */

interface LiveBatchesProps {
  bytes: Uint8Array;
  playIdx: number;
  n: number;
  ringed: boolean;
}

const WIN = 24;

export function LiveBatches({ bytes, playIdx, n, ringed }: LiveBatchesProps) {
  const [ref, { w }] = useElementSize<HTMLDivElement>();
  const [pageStart, setPageStart] = useState(0);
  const [focus, setFocus] = useState(0);
  const cellRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const vis = w === 0 ? WIN : w < 300 ? 6 : w < 420 ? 8 : WIN;
  const maxStart = Math.max(0, WIN - vis);
  const win = batchWindow(bytes, playIdx, n);
  const xGlyphs = win.x.map(byteGlyph);
  const yGlyphs = win.y.map(byteGlyph);

  useEffect(() => {
    setPageStart((p) => Math.min(maxStart, Math.max(0, p)));
    setFocus((f) => Math.max(0, Math.min(WIN - 1, f)));
  }, [maxStart, vis]);

  const safeStart = Math.min(maxStart, pageStart);
  const visible: number[] = [];
  for (let i = safeStart; i < Math.min(WIN, safeStart + vis); i++) visible.push(i);

  const active = focus >= safeStart && focus < safeStart + vis ? focus : safeStart;
  const pageFor = (idx: number) => Math.min(maxStart, Math.floor(idx / vis) * vis);

  const goPage = (dir: -1 | 1) => {
    const next = Math.max(0, Math.min(maxStart, safeStart + dir * vis));
    setPageStart(next);
    setFocus(next);
  };

  const onCellKey = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = Math.min(WIN - 1, idx + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = Math.max(0, idx - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = WIN - 1;
    else return;
    e.preventDefault();
    setFocus(next);
    setPageStart(pageFor(next));
    window.requestAnimationFrame(() => cellRefs.current[next]?.focus());
  };

  const gridStyle = { gridTemplateColumns: `repeat(${vis}, minmax(0, 1fr))` } as CSSProperties;
  const pairNote = `x[${active}] "${xGlyphs[active] ?? "·"}" → y[${active}] "${yGlyphs[active] ?? "·"}"`;

  return (
    <div ref={ref} className={`l5-tr-batches${ringed ? " is-ringed" : ""}`}>
      <div className="l5-tr-batchrowhead">
        <span className="l5-tr-batchlabel">x · inputs (24 of 64 bytes shown)</span>
        <span className="l5-tr-ellipsis">… 64 bytes per window in the run</span>
      </div>
      <div className="l5-tr-batchcells" style={gridStyle} role="group" aria-label="x inputs. Use left and right arrows to spotlight a byte pair.">
        {visible.map((i) => (
          <button
            key={i}
            ref={(el) => {
              cellRefs.current[i] = el;
            }}
            type="button"
            className={`l5-tr-cell l5-tr-xcell${active === i ? " is-spot" : ""}`}
            tabIndex={active === i ? 0 : -1}
            aria-label={`x[${i}]: ${xGlyphs[i]}. Paired with y[${i}]: ${yGlyphs[i]}.`}
            onMouseEnter={() => setFocus(i)}
            onFocus={() => setFocus(i)}
            onKeyDown={(e) => onCellKey(e, i)}
          >
            {xGlyphs[i]}
          </button>
        ))}
      </div>

      <div className="l5-tr-batchrowhead l5-tr-yhead">
        <span className="l5-tr-batchlabel">y · targets = x shifted by one</span>
        <span className="l5-tr-pairnote" aria-live="polite">
          {pairNote}
        </span>
      </div>
      <div className="l5-tr-batchcells" style={gridStyle} role="group" aria-label="y targets, shifted by one from x">
        {visible.map((i) => (
          <span key={i} className={`l5-tr-cell l5-tr-ycell${active === i ? " is-spot" : ""}`} aria-hidden="true">
            {yGlyphs[i]}
          </span>
        ))}
      </div>

      {vis < WIN && (
        <div className="l5-tr-batchpager">
          <button
            type="button"
            className="l5-tr-pagebtn"
            aria-label="Previous batch cells"
            disabled={safeStart <= 0}
            onClick={() => goPage(-1)}
          >
            ‹
          </button>
          <span className="l5-tr-pagerange">
            cells {safeStart + 1}–{Math.min(WIN, safeStart + vis)} of 24
          </span>
          <button
            type="button"
            className="l5-tr-pagebtn"
            aria-label="Next batch cells"
            disabled={safeStart >= maxStart}
            onClick={() => goPage(1)}
          >
            ›
          </button>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Fixed 8-cell batch slip check (independent of the live window).     */
/* ------------------------------------------------------------------ */

export function BatchSlipCheck() {
  const [fixed, setFixed] = useState(false);
  const [nudge, setNudge] = useState(false);

  const xs = EXCERPT_X;
  const ys = fixed ? EXCERPT_Y_FIXED : EXCERPT_Y_BUG;

  const pickX = () => {
    if (fixed) return;
    setNudge(true);
  };

  const reveal = () => {
    setFixed(true);
    setNudge(false);
  };

  return (
    <section className={`l5-tr-slipcheck${fixed ? " is-fixed" : ""}`} aria-label="Check yourself: spot the slipped byte">
      <div className="l5-tr-sliphead">
        <span className="l5-tr-slipcap">batch slip · toy text</span>
        {!fixed && (
          <button type="button" className="l5-tr-showfix" onClick={reveal}>
            Show the fix
          </button>
        )}
      </div>
      <p className="l5-tr-slipprompt">
        This batch slipped: y should hold the next byte for each x. Tap the byte in y that is wrong.
      </p>

      <div className="l5-tr-slipgridwrap">
        <div
          className="l5-tr-slipgrid"
          style={{ gridTemplateColumns: "13px repeat(8, minmax(0, 1fr))" }}
        >
          <span className="l5-tr-slipaxis" aria-hidden="true">
            x
          </span>
          {xs.map((g, i) => (
            <button
              key={`x-${i}`}
              type="button"
              className="l5-tr-slipcell l5-tr-slipx"
              aria-label={`x[${i}]: ${g}. Input byte.`}
              onClick={pickX}
            >
              {g}
            </button>
          ))}

          <span className="l5-tr-slipaxis" aria-hidden="true" />
          {xs.map((_, i) => (
            <span key={`a-${i}`} className="l5-tr-sliparrow" aria-hidden="true">
              {fixed && (
                <svg viewBox="0 0 24 14" focusable="false">
                  <path className="l5-tr-arrowline" d="M 3 2 C 8 3, 14 7, 21 12" pathLength={1} />
                  <path className="l5-tr-arrowhead" d="M 15 11 L 21 12 L 19 6" />
                </svg>
              )}
            </span>
          ))}

          <span className="l5-tr-slipaxis" aria-hidden="true">
            y
          </span>
          {ys.map((g, i) => (
            <button
              key={`y-${i}`}
              type="button"
              className={`l5-tr-slipcell l5-tr-slipy${fixed ? " is-fixed" : ""}`}
              aria-label={
                fixed
                  ? `y[${i}]: ${g}. Correct next byte.`
                  : `y[${i}]: ${g}. Tap if this byte is wrong.`
              }
              onClick={reveal}
            >
              {g}
            </button>
          ))}
        </div>

        {fixed && <span className="l5-tr-fixedstamp">fixed ✓</span>}
      </div>

      <div className="l5-tr-slipfb" aria-live="polite">
        {nudge && !fixed && (
          <p className="l5-feedback g-feedback-nudge">
            x is right — those are the inputs. Look one row down: y[0] should be the byte after x[0], not x[0] itself.
          </p>
        )}
        {fixed && (
          <>
            <p className="l5-tr-slipnote">
              <span className="l5-tr-minttick" aria-hidden="true">
                ✓
              </span>{" "}
              y = data[pos + 1 : pos + 1 + T]. Every input byte predicts the byte that comes next.
            </p>
            <p className="l5-tr-pairing">
              Pairs: t → h · h → e · e → ␣ · ␣ → c · c → a · a → t · t → ␣ · ␣ → s
            </p>
          </>
        )}
      </div>
    </section>
  );
}
