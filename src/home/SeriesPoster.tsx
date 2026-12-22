import type { CSSProperties } from "react";
import gpt2Run from "../gpt2/lab/tinyRun.json";
import llama3Run from "../llama3/lab/tinyRun.json";
import bertRun from "../bert/lab/tinyRun.json";
import mixtralRun from "../mixtral/lab/tinyRun.json";
import qwenRun from "../qwen/lab/tinyRun.json";
import gemmaRun from "../gemma/lab/tinyRun.json";

/**
 * Homepage fold-out comparison poster: one folded sheet carrying the six
 * Building LLM courses side by side — verified parameter counts on a shared
 * log ruler, the real Tiny-lab loss curves from each course's lab JSON, and a
 * small hand-drawn attention / routing glyph for each design.
 */

type PosterKind = "gpt2" | "llama3" | "bert" | "mixtral" | "qwen" | "gemma";

interface PosterModel {
  id: PosterKind;
  courseNo: string;
  name: string;
  role: string;
  tiny: number;
  real: number;
  activeReal?: number;
  realLabel: string;
  tinyText: string;
  realText: string;
  activeText?: string;
  steps: number;
  loss: [number, number][];
  design: string;
  glyphLabel: string;
  href: string;
  lossNote: string;
}

const LOG_MIN = Math.log10(1e5);
const LOG_MAX = Math.log10(5e10);

function rangePct(n: number): number {
  const clamped = Math.max(1e5, Math.min(5e10, n));
  return ((Math.log10(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;
}

function lossPath(points: [number, number][]): string {
  if (points.length === 0) return "";
  const maxStep = Math.max(1, ...points.map(([step]) => step));
  const width = 136;
  const height = 40;
  return points
    .map(([step, loss], index) => {
      const x = 2 + (step / maxStep) * width;
      const clamped = Math.max(0, Math.min(6, loss));
      const y = 2 + ((6 - clamped) / 6) * height;
      return `${index === 0 ? "M" : "L"}${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(" ");
}

function endPoint(points: [number, number][]): { x: number; y: number } {
  const maxStep = Math.max(1, ...points.map(([step]) => step));
  const [step, loss] = points[points.length - 1] ?? [0, 0];
  const clamped = Math.max(0, Math.min(6, loss));
  return {
    x: 2 + (step / maxStep) * 136,
    y: 2 + ((6 - clamped) / 6) * 40,
  };
}

function asPoints(raw: number[][]): [number, number][] {
  return raw.map((pair) => [pair[0], pair[1]] as [number, number]);
}

const MODELS: PosterModel[] = [
  {
    id: "gpt2",
    courseNo: "01",
    name: "GPT-2",
    role: "Next token · decoder-only",
    tiny: 120576,
    real: 124439808,
    realLabel: "GPT-2 Small",
    tinyText: "120,576",
    realText: "124,439,808",
    steps: gpt2Run.loss_steps.length,
    loss: asPoints(gpt2Run.loss_steps),
    design: "Causal MHA · learned positions",
    glyphLabel: "Every token looks back along the row: causal multi-head attention with learned positions.",
    href: "#gpt2/1/0",
    lossNote: `${gpt2Run.loss_steps[gpt2Run.loss_steps.length - 1][0]} steps`,
  },
  {
    id: "llama3",
    courseNo: "02",
    name: "Llama 3",
    role: "Next token · dense decoder",
    tiny: 125248,
    real: 8030261248,
    realLabel: "Llama 3 8B",
    tinyText: "125,248",
    realText: "8,030,261,248",
    steps: llama3Run.loss_steps.length,
    loss: asPoints(llama3Run.loss_steps),
    design: "Causal GQA · RoPE · SwiGLU",
    glyphLabel: "Four query heads share two key-value heads: grouped-query attention with rotary positions.",
    href: "#llama3/1/0",
    lossNote: `${llama3Run.loss_steps[llama3Run.loss_steps.length - 1][0]} steps`,
  },
  {
    id: "bert",
    courseNo: "03",
    name: "BERT",
    role: "Fill blanks · encoder",
    tiny: 129798,
    real: 110106428,
    realLabel: "BERT-base",
    tinyText: "129,798",
    realText: "110,106,428",
    steps: bertRun.loss_steps.length,
    loss: asPoints(bertRun.loss_steps),
    design: "Bidirectional attention · no mask",
    glyphLabel: "Every token reads both sides of the row: bidirectional encoder attention with no causal mask.",
    href: "#bert/1/0",
    lossNote: `${bertRun.loss_steps[bertRun.loss_steps.length - 1][0]} steps`,
  },
  {
    id: "mixtral",
    courseNo: "04",
    name: "Mixtral",
    role: "Next token · sparse MoE",
    tiny: 255296,
    real: 46702792704,
    activeReal: 12879925248,
    realLabel: "Mixtral 8x7B",
    tinyText: "255,296",
    realText: "46,702,792,704",
    activeText: "12,879,925,248",
    steps: mixtralRun.loss_steps.length,
    loss: asPoints(mixtralRun.loss_steps),
    design: "Top-2 of 8 experts · shared GQA",
    glyphLabel: "A router sends each token to two of eight SwiGLU experts; attention stays dense and shared.",
    href: "#mixtral/1/0",
    lossNote: `${mixtralRun.loss_steps[mixtralRun.loss_steps.length - 1][0]} steps`,
  },
  {
    id: "qwen",
    courseNo: "05",
    name: "Qwen 2.5",
    role: "Next token · dense decoder",
    tiny: 125504,
    real: 7615616512,
    realLabel: "Qwen2.5-7B",
    tinyText: "125,504",
    realText: "7,615,616,512",
    steps: qwenRun.loss_steps.length,
    loss: asPoints(qwenRun.loss_steps),
    design: "Causal GQA · Q/K/V biases · RoPE 1M",
    glyphLabel: "Three projections carry a learned bias: Q, K and V each add a small vector before attention.",
    href: "#qwen/1/0",
    lossNote: `${qwenRun.loss_steps[qwenRun.loss_steps.length - 1][0]} steps`,
  },
  {
    id: "gemma",
    courseNo: "06",
    name: "Gemma 2",
    role: "Next token · local + global",
    tiny: 139840,
    real: 2614341888,
    realLabel: "Gemma 2 2B",
    tinyText: "139,840",
    realText: "2,614,341,888",
    steps: gemmaRun.loss_steps.length,
    loss: asPoints(gemmaRun.loss_steps),
    design: "Local/global attention · GeGLU · softcap",
    glyphLabel: "Alternating layers: a sliding local window, then a global view; logits are softened by a tanh cap.",
    href: "#gemma/1/0",
    lossNote: `${gemmaRun.loss_steps[gemmaRun.loss_steps.length - 1][0]} steps`,
  },
];

const TICKS = [1e5, 1e6, 1e9, 5e10];

function RulerDot({ className, value, label }: { className: string; value: number; label: string }) {
  return (
    <span
      className={`poster-dot ${className}`}
      style={{ left: `${rangePct(value)}%` }}
      title={label}
      aria-hidden="true"
    />
  );
}

function LossSpark({ model }: { model: PosterModel }) {
  const d = lossPath(model.loss);
  const end = endPoint(model.loss);
  const first = model.loss[0]?.[1] ?? 0;
  const last = model.loss[model.loss.length - 1]?.[1] ?? 0;
  return (
    <div className="poster-loss">
      <svg
        viewBox="0 0 140 44"
        className="poster-spark"
        role="img"
        aria-label={`Tiny ${model.name} training loss falls from ${first.toFixed(2)} to ${last.toFixed(2)} over ${model.lossNote}`}
      >
        <path d="M2 42h136" fill="none" stroke="rgba(110,103,94,.35)" strokeWidth="1" strokeDasharray="2 3" />
        <path d="M2 2h136" fill="none" stroke="rgba(110,103,94,.18)" strokeWidth="1" strokeDasharray="2 3" />
        <path d={d} fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx={end.x} cy={end.y} r="2.8" fill="#c8462f" stroke="#23201c" strokeWidth="1.1" />
      </svg>
      <p className="poster-loss-copy">
        <span>{first.toFixed(2)}</span>
        <span aria-hidden="true"> → </span>
        <span className="poster-loss-end">{last.toFixed(2)}</span>
        <span className="poster-loss-steps"> · {model.lossNote}</span>
      </p>
    </div>
  );
}

function PosterGlyph({ kind }: { kind: PosterKind }) {
  switch (kind) {
    case "gpt2":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          <path d="M22 46h136" stroke="#6e675e" strokeWidth="1.2" strokeDasharray="2 4" opacity=".55" />
          {[28, 58, 88, 118, 148].map((x, i) => (
            <g key={x}>
              <circle cx={x} cy={46} r={i === 4 ? 8 : 6} fill={i === 4 ? "#f6d64a" : "#fbf7ee"} stroke="#23201c" strokeWidth="1.8" />
              {i < 4 ? (
                <path d={`M${x} 32v-7m-2.5 2.5L${x} 25l2.5 2.5`} fill="none" stroke="#6e675e" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
              ) : null}
            </g>
          ))}
          {[28, 58, 88, 118].map((x) => (
            <path key={x} d={`M148 38 128 ${x === 28 ? 18 : x === 58 ? 22 : 30}`} fill="none" stroke="#2f5d8c" strokeWidth="1.4" strokeLinecap="round" opacity=".75" />
          ))}
          <path d="M148 38v16" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" />
          <circle cx={148} cy={54} r="2.2" fill="#c8462f" />
        </svg>
      );
    case "llama3":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          <g fill="#f4eee0" stroke="#23201c" strokeWidth="1.8">
            <circle cx="44" cy="22" r="7" />
            <circle cx="44" cy="50" r="7" />
          </g>
          <g fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8">
            <circle cx="134" cy="14" r="5.5" />
            <circle cx="134" cy="32" r="5.5" />
            <circle cx="134" cy="50" r="5.5" />
            <circle cx="134" cy="66" r="5.5" />
          </g>
          <g fill="none" stroke="#2f5d8c" strokeWidth="1.5" strokeLinecap="round">
            <path d="M51 20 128 13M51 23 128 31" />
            <path d="M51 49 128 51M51 52 128 65" stroke="#c8462f" />
          </g>
          <path d="M64 8c8-6 18-6 26 0M64 64c8-5 18-5 26 0" fill="none" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round" strokeDasharray="2 3" />
          <text x="24" y="25" className="poster-glyph-tag" fontSize="8" fill="#6e675e">KV</text>
          <text x="146" y="39" className="poster-glyph-tag" fontSize="8" fill="#6e675e">Q</text>
        </svg>
      );
    case "bert":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          <path d="M14 36h152" stroke="#6e675e" strokeWidth="1.2" strokeDasharray="2 4" opacity=".55" />
          {[28, 64, 100, 136].map((x, i) => (
            <g key={x}>
              <circle cx={x} cy="36" r={i === 2 ? 8 : 6} fill={i === 2 ? "#f6d64a" : "#fbf7ee"} stroke="#23201c" strokeWidth="1.8" />
              <path d={`M${x - 5} 18q5-7 10 0`} fill="none" stroke="#2f5d8c" strokeWidth="1.4" strokeLinecap="round" />
              <path d={`M${x + 5} 54q-5 7-10 0`} fill="none" stroke="#c8462f" strokeWidth="1.4" strokeLinecap="round" />
            </g>
          ))}
          <path d="M22 10h136M30 64h122" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round" opacity=".55" />
        </svg>
      );
    case "mixtral":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          <polygon points="30,36 58,22 58,50" fill="#f6d64a" stroke="#23201c" strokeWidth="1.7" strokeLinejoin="round" />
          <circle cx="12" cy="36" r="5" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
          {[
            [78, 12],
            [78, 30],
            [78, 48],
            [78, 66],
            [104, 12],
            [104, 30],
            [104, 48],
            [104, 66],
            [130, 12],
            [130, 30],
            [130, 48],
            [130, 66],
            [156, 12],
            [156, 30],
            [156, 48],
            [156, 66],
          ].map(([x, y], i) => {
            const hot = i === 1 || i === 8;
            return (
              <rect
                key={`${x}-${y}`}
                x={x - 7}
                y={y - 5}
                width="14"
                height="10"
                rx="2"
                fill={hot ? "#f6d64a" : "#fbf7ee"}
                stroke="#23201c"
                strokeWidth={hot ? "1.8" : "1.2"}
              />
            );
          })}
          <path d="M58 28c8 2 12 6 14 14M58 44c10 2 24 8 48 10" fill="none" stroke="#2f5d8c" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M58 34c16 0 32 2 68 2" fill="none" stroke="#c8462f" strokeWidth="1.3" strokeDasharray="2 3" strokeLinecap="round" />
        </svg>
      );
    case "qwen":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          {[
            ["Q", 18],
            ["K", 72],
            ["V", 126],
          ].map(([label, x]) => (
            <g key={label}>
              <rect x={x as number} y="20" width="36" height="26" rx="3" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
              <text x={(x as number) + 18} y="38" textAnchor="middle" className="poster-glyph-label" fontSize="14" fill="#23201c">
                {label}
              </text>
              <circle cx={(x as number) + 32} cy="26" r="6.5" fill="#f6d64a" stroke="#23201c" strokeWidth="1.5" />
              <text x={(x as number) + 32} y="29" textAnchor="middle" className="poster-glyph-plus" fontSize="9" fill="#23201c">
                +
              </text>
            </g>
          ))}
          <path d="M24 46v12M78 46v12M132 46v12" stroke="#6e675e" strokeWidth="1.4" strokeDasharray="2 3" />
          <path d="M24 58h108" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" />
          <circle cx="78" cy="58" r="3" fill="#f6d64a" stroke="#23201c" strokeWidth="1.3" />
        </svg>
      );
    case "gemma":
      return (
        <svg viewBox="0 0 180 72" className="poster-glyph-svg" aria-hidden="true" focusable="false">
          <rect x="10" y="10" width="104" height="18" rx="3" fill="rgba(246,214,74,.34)" stroke="#c8462f" strokeWidth="1.2" strokeDasharray="3 3" />
          {[18, 30, 42, 54, 66, 78, 90, 102].map((x, i) => (
            <circle key={`t${x}`} cx={x} cy="19" r="4.2" fill={i >= 4 && i <= 7 ? "#f6d64a" : "#fbf7ee"} stroke="#23201c" strokeWidth="1.3" />
          ))}
          <rect x="10" y="36" width="104" height="18" rx="3" fill="rgba(191,227,198,.45)" stroke="#2f5d8c" strokeWidth="1.2" />
          {[18, 30, 42, 54, 66, 78, 90, 102].map((x) => (
            <circle key={`g${x}`} cx={x} cy="45" r="4.2" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" />
          ))}
          <path d="M28 61c18 0 22-17 44-17s22-10 40-10" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" strokeDasharray="2 3" />
          <path d="M126 64h42" stroke="#6e675e" strokeWidth="1.2" />
          <path d="M128 36c6 0 12 4 18 14s12 14 20 14" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
          <path d="M128 24h40" stroke="#c8462f" strokeWidth="1.6" strokeDasharray="3 3" />
        </svg>
      );
  }
}

function PosterCell({ model }: { model: PosterModel }) {
  const tinyPct = rangePct(model.tiny);
  const realPct = rangePct(model.real);
  const startLoss = model.loss[0]?.[1] ?? 0;
  const finalLoss = model.loss[model.loss.length - 1]?.[1] ?? 0;
  const style = {
    "--tiny-left": `${tinyPct}%`,
    "--real-left": `${realPct}%`,
    "--span-width": `${Math.max(0, realPct - tinyPct)}%`,
  } as CSSProperties;

  return (
    <li className="poster-cell" data-model={model.id}>
      <div className="poster-cell-head">
        <span className="poster-no">No. {model.courseNo}</span>
        <h3 className="poster-model">{model.name}</h3>
        <p className="poster-role">{model.role}</p>
      </div>

      <div className="poster-block">
        <p className="poster-block-title">
          Parameters <span className="poster-block-note">shared log ruler</span>
        </p>
        <div
          className="poster-ruler"
          style={style}
          role="img"
          aria-label={`${model.name} parameter scale: Tiny lab model ${model.tinyText}; ${model.realLabel} ${model.realText}${model.activeText ? `, active ${model.activeText}` : ""}.`}
        >
          <span aria-hidden="true" className="poster-ruler-axis" />
          {TICKS.map((tick) => (
            <span key={tick} aria-hidden="true" className="poster-ruler-tick" style={{ left: `${rangePct(tick)}%` }} />
          ))}
          <span aria-hidden="true" className="poster-ruler-span" />
          <RulerDot className="poster-dot--tiny" value={model.tiny} label={`Tiny ${model.tinyText}`} />
          {model.activeReal ? (
            <RulerDot className="poster-dot--active" value={model.activeReal} label={`Active ${model.activeText}`} />
          ) : null}
          <RulerDot className="poster-dot--real" value={model.real} label={`${model.realLabel} ${model.realText}`} />
        </div>
        <div className="poster-ruler-labels" aria-hidden="true">
          {TICKS.map((tick) => (
            <span key={tick} style={{ left: `${rangePct(tick)}%` }}>
              {tick === 1e5 ? "100K" : tick === 1e6 ? "1M" : tick === 1e9 ? "1B" : "50B"}
            </span>
          ))}
        </div>
        <dl className="poster-params">
          <div>
            <dt>
              <span className="poster-key poster-key--tiny" aria-hidden="true" />
              Tiny
            </dt>
            <dd>{model.tinyText}</dd>
          </div>
          <div>
            <dt>
              <span className="poster-key poster-key--real" aria-hidden="true" />
              {model.realLabel}
            </dt>
            <dd>{model.realText}</dd>
          </div>
          {model.activeText ? (
            <div>
              <dt>
                <span className="poster-key poster-key--active" aria-hidden="true" />
                Active per token
              </dt>
              <dd>{model.activeText}</dd>
            </div>
          ) : null}
        </dl>
      </div>

      <div className="poster-block">
        <p className="poster-block-title">
          Tiny lab loss <span className="poster-block-note">0 → 6 scale</span>
        </p>
        <LossSpark model={model} />
        <p className="poster-sr-summary">
          Loss falls from {startLoss.toFixed(3)} to {finalLoss.toFixed(3)} over {model.lossNote}.
        </p>
      </div>

      <div className="poster-block poster-block--design">
        <p className="poster-block-title">
          Attention &amp; routing <span className="poster-block-note">one design move</span>
        </p>
        <div className="poster-glyph">
          <PosterGlyph kind={model.id} />
        </div>
        <p className="poster-design-copy">{model.design}</p>
        <p className="poster-sr-summary">{model.glyphLabel}</p>
      </div>

      <a href={model.href} className="poster-open">
        Open the build
        <svg aria-hidden="true" focusable="false" viewBox="0 0 24 14">
          <path
            d="M1 7h19M15 1.8 20.5 7 15 12.2"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </a>
    </li>
  );
}

export function SeriesPoster() {
  return (
    <section id="compare" aria-labelledby="series-poster-title" className="home-section poster-section series-poster">
      <div className="poster-sheet">
        <header className="poster-head">
          <div className="poster-head-top">
            <span className="poster-stamp" aria-hidden="true">
              fold-out · six builds
            </span>
            <span className="poster-fold-rule" aria-hidden="true" />
          </div>
          <h2 id="series-poster-title" className="poster-title">
            The series, opened flat.
          </h2>
          <p className="poster-lead">
            Six builds on one sheet: how far each real model jumps from its Tiny lab twin, the loss curve every
            Tiny model actually drew while training, and the one attention or routing move that makes each design
            its own.
          </p>
          <ul className="poster-legend" aria-label="Poster legend">
            <li>
              <span className="poster-key poster-key--tiny" aria-hidden="true" />
              Tiny lab model
            </li>
            <li>
              <span className="poster-key poster-key--real" aria-hidden="true" />
              Real reference model
            </li>
            <li>
              <span className="poster-key poster-key--active" aria-hidden="true" />
              Active per token (Mixtral)
            </li>
            <li className="poster-legend-note">Parameter ruler is logarithmic · Tiny losses share a 0–6 vertical scale</li>
          </ul>
        </header>
        <ol className="poster-grid" aria-label="Six Building LLM courses compared">
          {MODELS.map((model) => (
            <PosterCell key={model.id} model={model} />
          ))}
        </ol>
        <p className="poster-footnote">
          Tiny models train in a few seconds on raw UTF-8 bytes. Real counts, architectures and cache figures come
          from each model's released configuration; lessons 5.3 and 6.3 open the lab run and the full field guide.
        </p>
      </div>
    </section>
  );
}
