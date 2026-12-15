import { lossOf, type AdamState, type SgdState } from "./math";
import { useElementSize } from "./useElementSize";

interface AdamPlotProps {
  adam: AdamState;
  sgd: SgdState;
  n: number;
  lr: number;
  wd: number;
  adamTrail: number[];
  sgdTrail: number[];
  scoreLive: string;
}

function HikerAdam() {
  return (
    <svg viewBox="0 0 48 52" aria-hidden="true" focusable="false">
      {/* cart with the two cloth notebooks */}
      <rect className="l5-adam-fill-paper" x="2" y="34" width="13" height="9" rx="1.6" />
      <rect className="l5-adam-book-m" x="4" y="25" width="5" height="9" rx="1" />
      <rect className="l5-adam-book-v" x="10" y="26" width="5" height="8" rx="1" />
      <circle className="l5-adam-wheel" cx="5" cy="45" r="2.5" />
      <circle className="l5-adam-wheel" cx="12" cy="45" r="2.5" />
      <path className="l5-adam-ink" d="M15 37 L21 30" />
      {/* hiker */}
      <path className="l5-adam-ink" d="M30 23 L29 35 M29 35 L24 48 M29 35 L34 48 M30 24 L21 30 M30 24 L39 28" />
      <circle className="l5-adam-fill-paper" cx="30" cy="16" r="5.2" />
      <path className="l5-adam-cap-red" d="M24.5 14 Q30 6 35.5 14 Z" />
      <path className="l5-adam-ink" d="M24 14 H37" />
      <path className="l5-adam-stick" d="M38 27 L42 49" />
    </svg>
  );
}

function HikerSgd() {
  return (
    <svg viewBox="0 0 26 52" aria-hidden="true" focusable="false">
      <path className="l5-adam-ink" d="M13 23 L13 35 M13 35 L8 48 M13 35 L18 48 M13 24 L7 30 M13 24 L19 30" />
      <circle className="l5-adam-fill-paper" cx="13" cy="16" r="5.2" />
      <path className="l5-adam-cap-blue" d="M7.5 14 Q13 6 18.5 14 Z" />
      <path className="l5-adam-ink" d="M7 14 H20" />
      {/* pencil tucked behind the ear */}
      <path className="l5-adam-pencil" d="M9 13 L4.6 8.5" />
      <circle className="l5-adam-pencil-tip" cx="4.4" cy="8.3" r="1.1" />
    </svg>
  );
}

export function AdamPlot({ adam, sgd, n, lr, wd, adamTrail, sgdTrail, scoreLive }: AdamPlotProps) {
  const [ref, { w, h }] = useElementSize<HTMLDivElement>();
  const measured = w > 10 && h > 10;
  const small = w < 595 || h < 220;

  const pl = small ? (w < 330 ? 26 : 30) : 40;
  const pr = small ? (w < 330 ? 14 : 18) : 26;
  const pt = small ? 16 : 20;
  const pb = small ? 42 : 46;
  const plotW = Math.max(10, w - pl - pr);
  const plotH = Math.max(10, h - pt - pb);
  const baseY = pt + plotH;
  const X = (ww: number) => pl + ((ww + 0.5) / 5) * plotW;
  const Y = (loss: number) => pt + plotH - (loss / 1.4) * plotH;

  const fsLabel = small ? (w < 330 ? 9.6 : 11) : 13;
  const fsUnder = small ? (w < 330 ? 8.6 : 9.8) : 10.8;

  // Curve polyline.
  let curve = "";
  if (measured) {
    for (let i = 0; i <= 48; i++) {
      const ww = -0.5 + (5 * i) / 48;
      curve += `${i === 0 ? "M" : "L"} ${X(ww).toFixed(1)} ${Y(lossOf(ww)).toFixed(1)} `;
    }
  }

  const aw = adam.w;
  const sw = sgd.w;
  const adamLoss = lossOf(aw);
  const sgdLoss = lossOf(sw);

  // Weight-decay rope from the 0 post to the cart.
  const rx0 = X(0);
  const ry0 = baseY - 14;
  const rx1 = X(aw) - 12;
  const ry1 = Y(adamLoss) - 17;
  const pull = lr * wd * Math.abs(aw);
  const ropeDist = Math.hypot(rx1 - rx0, ry1 - ry0);
  const showRope = n > 0 && Math.abs(aw) > 0.02 && ropeDist > 8;
  const droop = wd <= 0 ? 14 : Math.max(2, 10 - pull * 70);
  const rcx = (rx0 + rx1) / 2;
  const rcy = Math.min(baseY - 2, (ry0 + ry1) / 2 + 2 * droop);
  const ropePath = `M ${rx0.toFixed(1)} ${ry0.toFixed(1)} Q ${rcx.toFixed(1)} ${rcy.toFixed(1)} ${rx1.toFixed(1)} ${ry1.toFixed(1)}`;
  const ropeWidth = wd <= 0 ? 1.4 : 1.2 + Math.min(3.4, pull * 22);

  let tug: { x1: number; y1: number; x2: number; y2: number; head: string } | null = null;
  if (showRope && wd > 0) {
    const t = 0.52;
    const bx = (1 - t) * (1 - t) * rx0 + 2 * (1 - t) * t * rcx + t * t * rx1;
    const by = (1 - t) * (1 - t) * ry0 + 2 * (1 - t) * t * rcy + t * t * ry1;
    const dx = 2 * (1 - t) * (rcx - rx0) + 2 * t * (rx1 - rcx);
    const dy = 2 * (1 - t) * (rcy - ry0) + 2 * t * (ry1 - rcy);
    const mag = Math.hypot(dx, dy) || 1;
    const ux = -dx / mag;
    const uy = -dy / mag;
    const len = Math.min(26, 4 + pull * 160);
    const x2 = bx + ux * len;
    const y2 = by + uy * len;
    const ang = Math.atan2(uy, ux);
    const hs = 4.6;
    const h1x = x2 - hs * Math.cos(ang - 0.5);
    const h1y = y2 - hs * Math.sin(ang - 0.5);
    const h2x = x2 - hs * Math.cos(ang + 0.5);
    const h2y = y2 - hs * Math.sin(ang + 0.5);
    tug = { x1: bx, y1: by, x2, y2, head: `M ${h1x.toFixed(1)} ${h1y.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${h2x.toFixed(1)} ${h2y.toFixed(1)}` };
  }

  const flagX = X(3);
  const flagH = small ? 20 : 26;
  const x0 = X(0);
  const walkerOffsetA = small ? -6 : -8;
  const walkerOffsetS = small ? 8 : 9;
  const startLabelX = x0 + (small ? 16 : 18);

  // Desktop notebook cards and the ÷√v note.
  const nbW = 118;
  const nbH = 70;
  const nbTop = pt;
  const nbVLeft = w - pr - nbW;
  const nbMLeft = nbVLeft - 8 - nbW;

  return (
    <div className="l5-adam-plotwrap">
      <div ref={ref} className="l5-adam-plot">
        {measured && (
          <>
            <svg className="l5-adam-svg" width={w} height={h} aria-hidden="true" focusable="false">
              {/* axes */}
              <path className="l5-adam-axis" d={`M ${pl} ${pt} V ${baseY} H ${w - pr}`} />
              <text className="l5-adam-txt" x={pl - 4} y={pt + 12} textAnchor="end" fontSize={fsLabel - 1.5}>
                loss
              </text>
              <text className="l5-adam-txt" x={w - pr} y={baseY + 13} textAnchor="end" fontSize={fsLabel - 1.5}>
                w
              </text>

              {/* warm bowl */}
              <path className="l5-adam-curve" d={curve.trim()} pathLength={1} />

              {/* weight-decay rope */}
              {showRope && (
                <path
                  className={`l5-adam-rope${wd <= 0 ? " is-slack" : ""}`}
                  d={ropePath}
                  strokeWidth={ropeWidth}
                />
              )}
              {tug && (
                <g className="l5-adam-tug">
                  <line x1={tug.x1} y1={tug.y1} x2={tug.x2} y2={tug.y2} strokeWidth={Math.min(3.2, 1.2 + pull * 14)} />
                  <path d={tug.head} strokeWidth={Math.min(3.2, 1.2 + pull * 14)} />
                </g>
              )}

              {/* anchor post at 0 */}
              <line className="l5-adam-post" x1={x0} y1={baseY} x2={x0} y2={baseY - 15} />
              <circle className="l5-adam-postcap" cx={x0} cy={baseY - 15} r={2.6} />

              {/* flag at the bottom */}
              <line className="l5-adam-flagpole" x1={flagX} y1={baseY} x2={flagX} y2={baseY - flagH} />
              <path className="l5-adam-flag" d={`M ${flagX} ${baseY - flagH} L ${flagX + 15} ${baseY - flagH + 5} L ${flagX} ${baseY - flagH + 10} Z`} />

              {/* labels */}
              <text className="l5-adam-txt l5-adam-halo" x={startLabelX} y={Y(0.9) - 6} fontSize={fsLabel}>
                start · w = 0 · L = 0.90
              </text>
              <text
                className="l5-adam-txt l5-adam-halo"
                x={x0}
                y={h - 23}
                textAnchor={small ? "start" : "middle"}
                fontSize={fsLabel}
              >
                0 · weight-decay anchor
              </text>
              <text className="l5-adam-txt l5-adam-halo" x={flagX} y={h - 23} textAnchor="middle" fontSize={fsLabel}>
                bottom · w = 3 · L = 0
              </text>
              <text className="l5-adam-txt l5-adam-halo" x={pl} y={h - 6} fontSize={fsUnder}>
                weight decay · w ← w × (1 - lr·wd) · tug toward 0
              </text>
              <text
                className="l5-adam-txt l5-adam-formula"
                x={small ? w - pr : pl + plotW * 0.3}
                y={pt + (small ? 14 : 20)}
                textAnchor={small ? "end" : "start"}
                fontSize={small ? (w < 330 ? 11.5 : 13) : 14.5}
              >
                L(w) = 0.1 (w - 3)²
              </text>
              {showRope && ropeDist > 90 && (
                <text
                  className="l5-adam-txt l5-adam-ropeLabel"
                  x={(rx0 + rx1) / 2}
                  y={Math.min(baseY - 22, (ry0 + ry1) / 2 + droop + 4)}
                  textAnchor="middle"
                  fontSize={fsLabel - 2}
                >
                  weight decay
                </text>
              )}
            </svg>

            {/* dotted footprints */}
            <div className="l5-adam-trail" aria-hidden="true">
              {adamTrail.map((wv, i) => (
                <span
                  key={`fa-${i}`}
                  className="l5-adam-foot is-adam"
                  style={{
                    left: X(wv) + ((i % 3) - 1) * 2.4,
                    top: Y(lossOf(wv)) - (i % 2) * 1.6,
                  }}
                />
              ))}
              {sgdTrail.map((wv, i) => (
                <span
                  key={`fs-${i}`}
                  className="l5-adam-foot is-sgd"
                  style={{
                    left: X(wv) + ((i % 3) - 1) * 2.4,
                    top: Y(lossOf(wv)) + 2 + (i % 2) * 1.6,
                  }}
                />
              ))}
            </div>

            {/* walkers */}
            <div
              className="l5-adam-walker is-adam"
              style={{ left: X(aw) + walkerOffsetA, top: Y(adamLoss) }}
            >
              <div className="l5-adam-hop" key={`ha-${n}`}>
                <HikerAdam />
              </div>
            </div>
            <div
              className="l5-adam-walker is-sgd"
              style={{ left: X(sw) + walkerOffsetS, top: Y(sgdLoss) }}
            >
              <div className="l5-adam-hop" key={`hs-${n}`}>
                <HikerSgd />
              </div>
            </div>

            {!small && (
              <>
                <div className="l5-nb l5-nb-m" style={{ left: nbMLeft, top: nbTop, width: nbW, minHeight: nbH }}>
                  <div className="l5-nb-band l5-nb-band-m">momentum</div>
                  <div className="l5-nb-val">m = {adam.m.toFixed(4)}</div>
                  <div className="l5-nb-sub">running average of gradients</div>
                </div>
                <div className="l5-nb l5-nb-v" style={{ left: nbVLeft, top: nbTop, width: nbW, minHeight: nbH }}>
                  <div className="l5-nb-band l5-nb-band-v">variance</div>
                  <div className="l5-nb-val">v = {adam.v.toFixed(6)}</div>
                  <div className="l5-nb-sub">running average of squared gradients</div>
                </div>
                <div className="l5-adam-note" style={{ left: nbMLeft, top: nbTop + nbH + 6, width: nbW * 2 + 8 }}>
                  ÷ √v keeps the stride steady ↗
                </div>
              </>
            )}
          </>
        )}
      </div>

      <div className="l5-adam-chips">
        <span className="l5-chip l5-chip-m">momentum · m = {adam.m.toFixed(4)}</span>
        <span className="l5-chip l5-chip-v">variance · v = {adam.v.toFixed(6)}</span>
        <span className="l5-adam-note-small">÷ √v keeps the stride steady</span>
      </div>

      <div className="l5-adam-scorewrap">
        <div className="l5-adam-score">
          <p className="l5-adam-scoreline">
            <span className="l5-sc-a">step {n} ·</span>
            <span className="l5-sc-b l5-sc-adam">AdamW</span>
            <span className="l5-sc-c">w = {adam.w.toFixed(4)} ·</span>
            <span className="l5-sc-d">loss {adamLoss.toFixed(4)}</span>
          </p>
          <p className="l5-adam-scoreline">
            <span className="l5-sc-a">step {n} ·</span>
            <span className="l5-sc-b l5-sc-sgd">SGD</span>
            <span className="l5-sc-c">w = {sgd.w.toFixed(4)} ·</span>
            <span className="l5-sc-d">loss {sgdLoss.toFixed(4)}</span>
          </p>
        </div>
        <div className="l5-sr" aria-live="polite" aria-atomic="true">
          {scoreLive}
        </div>
      </div>
    </div>
  );
}
