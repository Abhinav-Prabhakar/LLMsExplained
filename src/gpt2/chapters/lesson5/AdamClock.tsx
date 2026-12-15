import { CLOCK_TOTAL, lrAt, lrMult } from "./math";

interface AdamClockProps {
  clockOn: boolean;
  t: number;
  lr: number;
  onScrub: (value: number) => void;
  disabled?: boolean;
}

const VB_W = 360;
const VB_H = 56;
const PAD_L = 16;
const PAD_R = 8;
const BASE_Y = 41;
const TOP_Y = 5;
const PLOT_H = BASE_Y - TOP_Y;

function xOf(uiStep: number): number {
  return PAD_L + ((uiStep - 1) / 39) * (VB_W - PAD_L - PAD_R);
}

function yOf(mult: number): number {
  return BASE_Y - (mult / 1.1) * PLOT_H;
}

function buildPaths() {
  const steps: { ui: number; mult: number }[] = [];
  for (let ui = 1; ui <= CLOCK_TOTAL; ui++) {
    steps.push({ ui, mult: lrMult(ui - 1) });
  }
  const warm = steps.filter((s) => s.ui <= 8);
  const cosine = steps.filter((s) => s.ui >= 8);
  const warmPath = warm
    .map((s, i) => `${i === 0 ? "M" : "L"} ${xOf(s.ui).toFixed(1)} ${yOf(s.mult).toFixed(1)}`)
    .join(" ");
  const cosinePath = cosine
    .map((s, i) => `${i === 0 ? "M" : "L"} ${xOf(s.ui).toFixed(1)} ${yOf(s.mult).toFixed(1)}`)
    .join(" ");
  return { warmPath, cosinePath };
}

const PATHS = buildPaths();

function AlarmDial({ angle }: { angle: number }) {
  return (
    <svg className="l5-adam-dialsvg" viewBox="0 0 72 80" aria-hidden="true" focusable="false">
      <path className="l5-adam-dialbell" d="M15 17 C 12 7, 24 4, 29 12" />
      <path className="l5-adam-dialbell" d="M57 17 C 60 7, 48 4, 43 12" />
      <path className="l5-adam-dialleg" d="M23 66 L 18 76 M49 66 L 54 76" />
      <circle className="l5-adam-dialbody" cx="36" cy="42" r="25" />
      <circle className="l5-adam-dialface" cx="36" cy="42" r="19" />
      <circle className="l5-adam-dialnum" cx="36" cy="27" r="1.2" />
      <circle className="l5-adam-dialnum" cx="51" cy="42" r="1.2" />
      <circle className="l5-adam-dialnum" cx="36" cy="57" r="1.2" />
      <circle className="l5-adam-dialnum" cx="21" cy="42" r="1.2" />
      <g
        className="l5-adam-dialhand"
        style={{ transform: `rotate(${angle}deg)`, transformOrigin: "36px 42px", transformBox: "view-box" }}
      >
        <line className="l5-adam-dialhandline" x1="36" y1="42" x2="36" y2="28" />
        <line className="l5-adam-dialmin" x1="36" y1="42" x2="45" y2="47" />
      </g>
      <circle className="l5-adam-dialhub" cx="36" cy="42" r="2.4" />
    </svg>
  );
}

export function AdamClock({ clockOn, t, lr, onScrub, disabled = false }: AdamClockProps) {
  const idx = Math.min(t, CLOCK_TOTAL - 1);
  const done = clockOn && t >= CLOCK_TOTAL;
  const mult = lrMult(idx);
  const currentLr = lrAt(idx, lr);
  const angle = (idx / 39) * 360;
  const curX = xOf(idx + 1);
  const curY = yOf(mult);
  const readout = done
    ? "clock done · 40 of 40"
    : `${clockOn ? "" : "preview: "}step ${idx + 1} of 40 · lr ${currentLr.toFixed(4)} (${mult.toFixed(3)} × peak ${lr.toFixed(2)})`;

  return (
    <div className="l5-adam-clock">
      <div className="l5-adam-dialcol">
        <AlarmDial angle={angle} />
      </div>

      <div className="l5-adam-schedcol">
        <div className="l5-adam-schedhead">
          <span className="l5-adam-schedtitle">the LR clock</span>
          <span className="l5-adam-schedlabels l5-long">
            <span className="l5-adam-labwarm">warmup · linear</span>
            <span className="l5-adam-labcos">cosine · down to 10% of peak</span>
          </span>
          <span className="l5-adam-schedlabels l5-short">
            <span className="l5-adam-labwarm">steps 1–8 warmup</span>
            <span className="l5-adam-labcos">steps 9–40 cosine → 10%</span>
          </span>
        </div>

        <svg className="l5-adam-schedsvg" viewBox={`0 0 ${VB_W} ${VB_H}`} role="img" aria-hidden="true" focusable="false">
          <rect
            className="l5-adam-warmband"
            x={xOf(1) - 2}
            y={TOP_Y - 1}
            width={Math.max(0, xOf(8) - xOf(1) + 4)}
            height={PLOT_H + 4}
            rx="2"
          />
          <line className="l5-adam-schedaxis" x1={PAD_L} y1={BASE_Y} x2={VB_W - PAD_R} y2={BASE_Y} />
          <path className="l5-adam-schedwarm" d={PATHS.warmPath} pathLength={1} />
          <path className="l5-adam-schedcos" d={PATHS.cosinePath} pathLength={1} />
          <line className="l5-adam-schednowline" x1={curX} y1={TOP_Y} x2={curX} y2={BASE_Y} />
          <circle className="l5-adam-scheddot" cx={curX} cy={curY} r="3.1" />
          <text className="l5-adam-schedtick" x={xOf(1)} y={VB_H - 2} textAnchor="middle">
            1
          </text>
          <text className="l5-adam-schedtick" x={xOf(8)} y={VB_H - 2} textAnchor="middle">
            8
          </text>
          <text className="l5-adam-schedtick" x={xOf(40)} y={VB_H - 2} textAnchor="end">
            40
          </text>
        </svg>

        <div className="l5-adam-scrubrow">
          <label htmlFor="clock-scrub" className="l5-adam-scrublabel">
            run clock
          </label>
          <input
            id="clock-scrub"
            className="l5-adam-scrubic"
            type="range"
            min={0}
            max={39}
            step={1}
            value={idx}
            disabled={disabled}
            aria-valuetext={`clock step ${idx + 1}, lr ${currentLr.toFixed(4)}`}
            onChange={(e) => onScrub(Number(e.target.value))}
          />
        </div>
        <p className="l5-adam-clockread" aria-live="polite">
          {readout}
        </p>
      </div>
    </div>
  );
}
