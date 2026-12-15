import { useElementSize } from "./useElementSize";
import type { TrainCheckpoint, TrainPoint, TrainTab } from "./trainTypes";

interface TrainChartProps {
  points: TrainPoint[];
  checkpoints: TrainCheckpoint[];
  playIdx: number;
  n: number;
  step: number;
  loss: number;
  totalSteps: number;
  midStep: number;
  yMax: number;
  finalLoss: number | null;
  hasData: boolean;
  hasFlag: boolean;
  atEnd: boolean;
  activeTab: TrainTab;
  reduced: boolean;
}

function Recorder({ deg }: { deg: number }) {
  return (
    <svg className="l5-tr-recordersvg" viewBox="0 0 112 116" aria-hidden="true" focusable="false">
      <path className="l5-tr-rechandle" d="M30 22 C30 6, 82 6, 82 22" />
      <rect className="l5-tr-recbody" x="10" y="20" width="92" height="84" rx="9" />
      <rect className="l5-tr-recinset" x="19" y="31" width="74" height="43" rx="6" />
      <rect className="l5-tr-recslot" x="48" y="83" width="50" height="9" rx="3" />
      <path className="l5-tr-rectape" d="M58 87 C 78 89, 96 85, 112 87 L 112 94 C 94 92, 76 95, 58 92 Z" />
      {[
        { cx: 37, cy: 51 },
        { cx: 75, cy: 51 },
      ].map((r, i) => (
        <g key={i}>
          <circle className="l5-tr-reelrim" cx={r.cx} cy={r.cy} r="16" />
          <g
            className="l5-tr-reel"
            style={{
              transform: `rotate(${deg}deg)`,
              transformOrigin: `${r.cx}px ${r.cy}px`,
              transformBox: "view-box",
            }}
          >
            <path
              className="l5-tr-reelspoke"
              d={`M ${r.cx} ${r.cy - 12} V ${r.cy + 12} M ${r.cx - 12} ${r.cy} H ${r.cx + 12} M ${r.cx - 8.5} ${r.cy - 8.5} L ${r.cx + 8.5} ${r.cy + 8.5} M ${r.cx + 8.5} ${r.cy - 8.5} L ${r.cx - 8.5} ${r.cy + 8.5}`}
            />
            <circle className="l5-tr-reelhub" cx={r.cx} cy={r.cy} r="4" />
          </g>
        </g>
      ))}
      <circle className="l5-tr-recbtn" cx="26" cy="92" r="3.4" />
      <circle className="l5-tr-recbtn" cx="39" cy="92" r="3.4" />
    </svg>
  );
}

function ReelGlyph({ deg }: { deg: number }) {
  return (
    <svg className="l5-tr-reelglyph" viewBox="0 0 44 36" aria-hidden="true" focusable="false">
      <rect className="l5-tr-recbody" x="2" y="9" width="40" height="24" rx="5" />
      {[14, 30].map((cx) => (
        <g key={cx}>
          <circle className="l5-tr-reelrim" cx={cx} cy="19" r="7.5" />
          <g
            className="l5-tr-reel"
            style={{
              transform: `rotate(${deg}deg)`,
              transformOrigin: `${cx}px 19px`,
              transformBox: "view-box",
            }}
          >
            <path className="l5-tr-reelspoke" d={`M ${cx} 13 V 25 M ${cx - 6} 19 H ${cx + 6}`} />
          </g>
        </g>
      ))}
    </svg>
  );
}

export function TrainChart({
  points,
  checkpoints,
  playIdx,
  n,
  step,
  loss,
  totalSteps,
  midStep,
  yMax,
  finalLoss,
  hasData,
  hasFlag,
  atEnd,
  activeTab,
  reduced,
}: TrainChartProps) {
  const [ref, { w, h }] = useElementSize<HTMLDivElement>();
  const measured = w > 10 && h > 10;
  const small = w < 400;
  const pl = small ? (w < 290 ? 28 : 34) : 46;
  const pr = small ? 12 : 22;
  const pt = small ? 20 : 26;
  const pb = small ? 28 : 34;
  const plotW = Math.max(8, w - pl - pr);
  const plotH = Math.max(8, h - pt - pb);
  const baseY = pt + plotH;
  const safeYMax = Math.max(0.1, yMax);
  const X = (s: number) => pl + (Math.max(0, Math.min(totalSteps, s)) / Math.max(1, totalSteps)) * plotW;
  const Y = (l: number) => pt + plotH - (Math.max(0, Math.min(safeYMax, l)) / safeYMax) * plotH;

  let curve = "";
  if (measured && hasData) {
    curve = points
      .map(([s, l], i) => `${i === 0 ? "M" : "L"} ${X(s).toFixed(1)} ${Y(l).toFixed(1)}`)
      .join(" ");
  }

  const px = X(step);
  const py = Y(loss);
  const progress = n > 1 ? playIdx / (n - 1) : 0;
  const deg = reduced ? 0 : progress * 720;
  const tickFont = small ? (w < 290 ? 9.5 : 10.5) : 11.5;
  const labelFont = small ? 10 : 12;
  const tagLeft = measured ? Math.max(78, Math.min(w - 78, px)) : 0;
  const fSize = small ? (w < 290 ? 9 : 10) : 11;

  return (
    <div className="l5-tr-recwrap">
      <div className="l5-tr-reccol" aria-hidden="true">
        <Recorder deg={deg} />
      </div>

      <div className={`l5-tr-chartwrap${activeTab === "forward" ? " is-ringed" : ""}`}>
        <ReelGlyph deg={deg} />
        <div
          ref={ref}
          className="l5-tr-chart"
          role="img"
          aria-label={
            hasData
              ? `Loss chart: step ${step}, loss ${loss.toFixed(3)}. Final loss ${finalLoss !== null ? finalLoss.toFixed(3) : "—"}.`
              : "Loss chart loading."
          }
        >
          {measured && (
            <svg className="l5-tr-chartsvg" width={w} height={h} aria-hidden="true" focusable="false">
              <path className="l5-tr-axis" d={`M ${pl} ${pt} V ${baseY} H ${w - pr}`} />

              <text className="l5-tr-axistext" x={10} y={pt + plotH / 2} textAnchor="middle" fontSize={tickFont} transform={`rotate(-90 10 ${pt + plotH / 2})`}>
                loss
              </text>
              <text className="l5-tr-axistext" x={pl - 5} y={pt + 4} textAnchor="end" fontSize={tickFont}>
                {hasData ? safeYMax.toFixed(1) : "—"}
              </text>
              <text className="l5-tr-axistext" x={pl - 5} y={baseY - 2} textAnchor="end" fontSize={tickFont}>
                0
              </text>

              <text className="l5-tr-axistext" x={pl} y={baseY + 13} textAnchor="start" fontSize={tickFont}>
                0
              </text>
              <text className="l5-tr-axistext" x={X(midStep)} y={baseY + 13} textAnchor="middle" fontSize={tickFont}>
                {hasData ? midStep : "—"}
              </text>
              <text className="l5-tr-axistext" x={X(totalSteps)} y={baseY + 13} textAnchor="end" fontSize={tickFont}>
                {hasData ? totalSteps : "—"}
              </text>
              <text className="l5-tr-axistext" x={w - pr} y={baseY + (small ? 25 : 27)} textAnchor="end" fontSize={labelFont}>
                step
              </text>

              {hasData && <path className="l5-tr-curve" d={curve} pathLength={1} />}

              {hasData &&
                checkpoints.map((cp, i) => (
                  <circle
                    key={`${cp.step}-${i}`}
                    className="l5-tr-cpdot"
                    cx={X(cp.step)}
                    cy={Y(cp.loss)}
                    r={small ? 3 : 3.6}
                    style={{ animationDelay: `${i * 60}ms` }}
                  />
                ))}

              {hasData && hasFlag && finalLoss !== null && (
                <g className="l5-tr-flag">
                  <line x1={X(totalSteps)} y1={Y(finalLoss)} x2={X(totalSteps)} y2={Y(finalLoss) - (small ? 25 : 30)} />
                  <path
                    d={`M ${X(totalSteps)} ${Y(finalLoss) - (small ? 25 : 30)} H ${X(totalSteps) - (small ? 84 : 100)} V ${
                      Y(finalLoss) - (small ? 11 : 14)
                    } H ${X(totalSteps)} Z`}
                  />
                  <text
                    x={X(totalSteps) - 4}
                    y={Y(finalLoss) - (small ? 15 : 18)}
                    textAnchor="end"
                    fontSize={fSize}
                  >
                    final loss {finalLoss.toFixed(3)}
                  </text>
                </g>
              )}

              {hasData && (
                <g
                  className="l5-tr-playgroup"
                  style={{ transform: `translate(${px.toFixed(1)}px, ${py.toFixed(1)}px)` }}
                >
                  <line className="l5-tr-playline" x1={0} y1={pt - py} x2={0} y2={baseY - py} />
                  <path className="l5-tr-playtri" d="M 0 0 L -5.5 -11 L 5.5 -11 Z" />
                </g>
              )}

              {hasData && atEnd && finalLoss !== null && (
                <g
                  className="l5-tr-trainedsvg"
                  transform={`translate(${Math.max(6, X(totalSteps) - (small ? 142 : 158))}, ${
                    Y(finalLoss) - (small ? 53 : 62)
                  }) rotate(-4)`}
                >
                  <rect width={small ? 64 : 73} height={small ? 16 : 19} rx="3" />
                  <text x={(small ? 64 : 73) / 2} y={small ? 11.5 : 13.5} textAnchor="middle" fontSize={small ? 9 : 10.5}>
                    trained ✓
                  </text>
                </g>
              )}
            </svg>
          )}

          {measured && hasData && (
            <div
              className={`l5-tr-playtag${activeTab === "blame" || activeTab === "step" ? " is-ringed" : ""}`}
              style={{ left: tagLeft }}
            >
              <span className="l5-tr-playtagtext">
                step {step} · loss {loss.toFixed(3)}
              </span>
              {activeTab === "blame" && (
                <span className="l5-tr-tagnote l5-tr-blameNote">blame rides backward ←</span>
              )}
              {activeTab === "step" && (
                <span className="l5-tr-tagnote l5-tr-stepnote">same AdamW step as 5.2</span>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
