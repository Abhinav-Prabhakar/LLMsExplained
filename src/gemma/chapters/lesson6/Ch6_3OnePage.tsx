import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import {
  CHECKLIST,
  LENSES,
  MintCheck,
  RoughPaths,
  cssVars,
  reminderAnnouncement,
  type Lens,
  type ZoneId,
} from "./parts";
import "./lesson.css";

const ONE_PAGE_PY = `V, C, L, H, KV, D, F = 256, 64, 2, 4, 2, 16, 256
attn = C * H * D + 2 * C * KV * D + H * D * C
geglu = 3 * C * F
layer = attn + geglu + 4 * C
params = V * C + C + L * layer
print("tiny", params, "params,", params * 4, "bytes fp32")
print("one layer", attn, "attn +", geglu, "GeGLU +", 4 * C, "norms =", layer)
T = len(b"the glassblower shaped the")
print("ids", (1, T), "-> emb*8", (1, T, C), "-> logits", (1, T, V), "-> odds", (6,))
print("real: 2B 2614341888 / 9B 9241705984 / 27B 27227128320")`;

const ONE_PAGE_OUT = `tiny 139840 params, 559360 bytes fp32
one layer 12288 attn + 49152 GeGLU + 256 norms = 61696
ids (1, 26) -> emb*8 (1, 26, 64) -> logits (1, 26, 256) -> odds (6,)
real: 2B 2614341888 / 9B 9241705984 / 27B 27227128320`;

interface ZoneDef {
  id: ZoneId;
  caption: string;
  slice: string;
  cls: string;
}

const ZONES: readonly ZoneDef[] = [
  { id: "furnace", caption: "furnace shed", slice: "0 80 320 420", cls: "gm6-13-zfurnace" },
  { id: "lehr", caption: "annealing lehr", slice: "317 86 192 420", cls: "gm6-13-zlehr" },
  { id: "bench", caption: "lens bench", slice: "509 70 240 420", cls: "gm6-13-zbench" },
  { id: "showroom", caption: "showroom glasshouse", slice: "749 35 211 420", cls: "gm6-13-zshowroom" },
];

const CAPTIONS: readonly { label: string; cls: string }[] = [
  { label: "dunes", cls: "gm6-13-cap-dunes" },
  { label: "furnace shed", cls: "gm6-13-cap-shed" },
  { label: "annealing lehr", cls: "gm6-13-cap-lehr" },
  { label: "lens bench", cls: "gm6-13-cap-bench" },
  { label: "showroom glasshouse", cls: "gm6-13-cap-showroom" },
];

/* ---------- Seeded rough accents for the elevation ---------- */

const DUNE_GRASS = [
  30, 58, 96, 150, 214, 262, 300, 566, 610, 668, 720, 786, 838, 896, 940,
].map((x, i) => ({
  up: roughLine(x, 342, x - 4, 328 - (i % 3) * 2, {
    seed: `gm6-13-dune-${i}`,
    stroke: "#8a826f",
    strokeWidth: 1.2,
    roughness: 1.6,
  }),
  right: roughLine(x, 342, x + 5, 331, {
    seed: `gm6-13-dune-${i}:b`,
    stroke: "#8a826f",
    strokeWidth: 1.1,
    roughness: 1.5,
  }),
}));

const SHED_ART: PathSpec[] = [
  ...roughLine(28, 348, 28, 190, {
    seed: "gm6-13-shed",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.5,
  }),
  ...roughLine(288, 348, 288, 190, {
    seed: "gm6-13-shed:post",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.5,
  }),
  ...roughLine(20, 190, 154, 122, {
    seed: "gm6-13-shed:roof-l",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.4,
  }),
  ...roughLine(158, 122, 296, 190, {
    seed: "gm6-13-shed:roof-r",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.4,
  }),
];

const FURNACE_ART: PathSpec[] = roughRect(86, 228, 112, 116, {
  seed: "gm6-13-furnace",
  stroke: "#5a3a2b",
  strokeWidth: 1.8,
  roughness: 1.6,
});

const LEHR_ART: PathSpec[] = [
  ...roughLine(200, 270, 498, 262, {
    seed: "gm6-13-lehr",
    stroke: "#6e5445",
    strokeWidth: 1.5,
    roughness: 1.6,
  }),
  ...roughLine(204, 340, 498, 340, {
    seed: "gm6-13-lehr:floor",
    stroke: "#6e5445",
    strokeWidth: 1.5,
    roughness: 1.4,
  }),
];

const BENCH_ART: PathSpec[] = [
  ...roughLine(534, 289, 738, 289, {
    seed: "gm6-13-bench",
    stroke: "#5b3f26",
    strokeWidth: 1.8,
    roughness: 1.4,
  }),
  ...roughLine(544, 300, 544, 348, {
    seed: "gm6-13-bench:leg-a",
    stroke: "#5b3f26",
    strokeWidth: 1.6,
    roughness: 1.4,
  }),
  ...roughLine(724, 300, 724, 348, {
    seed: "gm6-13-bench:leg-b",
    stroke: "#5b3f26",
    strokeWidth: 1.6,
    roughness: 1.4,
  }),
  ...roughLine(544, 334, 724, 334, {
    seed: "gm6-13-bench:stretcher",
    stroke: "#8a6d43",
    strokeWidth: 1.3,
    roughness: 1.5,
  }),
];

const GLASSHOUSE_ART: PathSpec[] = [
  ...roughLine(752, 198, 855, 98, {
    seed: "gm6-13-glasshouse",
    stroke: "#3c4a44",
    strokeWidth: 1.8,
    roughness: 1.3,
  }),
  ...roughLine(855, 98, 958, 198, {
    seed: "gm6-13-glasshouse:roof",
    stroke: "#3c4a44",
    strokeWidth: 1.8,
    roughness: 1.3,
  }),
  ...roughLine(752, 198, 752, 348, {
    seed: "gm6-13-glasshouse:wall-l",
    stroke: "#3c4a44",
    strokeWidth: 1.8,
    roughness: 1.3,
  }),
  ...roughLine(958, 198, 958, 348, {
    seed: "gm6-13-glasshouse:wall-r",
    stroke: "#3c4a44",
    strokeWidth: 1.8,
    roughness: 1.3,
  }),
];

const GLASS_PANES: PathSpec[] = [
  ...roughRect(793, 204, 30, 28, {
    seed: "gm6-13-glass-1",
    stroke: "#7fa897",
    strokeWidth: 1.1,
    roughness: 1.4,
    fill: "#dff1e4",
  }),
  ...roughRect(826, 176, 26, 26, {
    seed: "gm6-13-glass-2",
    stroke: "#7fa897",
    strokeWidth: 1.1,
    roughness: 1.4,
    fill: "#dff1e4",
  }),
  ...roughRect(890, 204, 30, 28, {
    seed: "gm6-13-glass-3",
    stroke: "#7fa897",
    strokeWidth: 1.1,
    roughness: 1.4,
    fill: "#dff1e4",
  }),
  ...roughRect(922, 204, 26, 28, {
    seed: "gm6-13-glass-4",
    stroke: "#7fa897",
    strokeWidth: 1.1,
    roughness: 1.4,
    fill: "#dff1e4",
  }),
];

const LENS_RINGS: Record<string, PathSpec[]> = {};
for (const l of LENSES) {
  LENS_RINGS[l.id] = [
    ...roughEllipse(18, 18, 25, 25, {
      seed: `gm6-13-lens-${l.id}`,
      stroke: "#5f584f",
      strokeWidth: 1.3,
      roughness: 1.1,
    }),
    ...roughEllipse(18, 18, 14, 14, {
      seed: `gm6-13-lens-${l.id}:in`,
      stroke: "#8a8174",
      strokeWidth: 1.1,
      roughness: 1.1,
    }),
  ];
}

const HATCH_ANGLES = Array.from({ length: 10 }, (_, i) => (i / 10) * Math.PI * 2);

/* ---------- Small render helpers ---------- */

function pointerPath(lens: Lens): string {
  const x = (lens.x / 100) * 960;
  const y = (lens.y / 100) * 420;
  const cx = 0.35 * 960;
  const cy = 416;
  const midY = (y + cy) / 2;
  return `M ${x.toFixed(1)} ${y.toFixed(1)} C ${x.toFixed(1)} ${midY.toFixed(
    1
  )}, ${cx.toFixed(1)} ${(midY - 26).toFixed(1)}, ${cx.toFixed(1)} ${cy.toFixed(1)}`;
}

/** Wrap any formula substrings (longest first at the earliest position) in inline mono. */
function renderFormulas(line: string, codes: string[]): ReactNode[] {
  const ordered = [...codes].sort((a, b) => b.length - a.length);
  const out: ReactNode[] = [];
  let i = 0;
  let key = 0;
  while (i < line.length) {
    let bestIdx = -1;
    let bestCode = "";
    for (const c of ordered) {
      const idx = line.indexOf(c, i);
      if (idx < 0) continue;
      if (
        bestIdx < 0 ||
        idx < bestIdx ||
        (idx === bestIdx && c.length > bestCode.length)
      ) {
        bestIdx = idx;
        bestCode = c;
      }
    }
    if (bestIdx < 0) {
      out.push(line.slice(i));
      break;
    }
    if (bestIdx > i) out.push(line.slice(i, bestIdx));
    out.push(<Py key={`f${key++}`}>{bestCode}</Py>);
    i = bestIdx + bestCode.length;
  }
  return out;
}

function LensGlyph({ lens, active }: { lens: Lens; active: boolean }) {
  return (
    <svg
      className="gm6-13-lensglyph"
      viewBox="0 0 36 36"
      aria-hidden="true"
      focusable="false"
    >
      <RoughPaths paths={LENS_RINGS[lens.id]} />
      {HATCH_ANGLES.map((a, i) => {
        const x1 = 18 + Math.cos(a) * 12.4;
        const y1 = 18 + Math.sin(a) * 12.4;
        const x2 = 18 + Math.cos(a) * 15.2;
        const y2 = 18 + Math.sin(a) * 15.2;
        return (
          <line
            key={i}
            x1={x1.toFixed(2)}
            y1={y1.toFixed(2)}
            x2={x2.toFixed(2)}
            y2={y2.toFixed(2)}
            stroke="#6e675e"
            strokeWidth="1.1"
            strokeLinecap="round"
          />
        );
      })}
      {active && (
        <>
          <circle
            className="gm6-13-activering"
            cx="18"
            cy="18"
            r="15"
            pathLength={1}
            fill="none"
            stroke="#2f5d8c"
            strokeWidth="1.7"
          />
          <circle cx="18" cy="18" r="3.4" fill="#3f7a55" />
        </>
      )}
    </svg>
  );
}

/* ---------- Continuous cutaway elevation (shared by the full sheet and zone slices) ---------- */

function ElevationArt() {
  return (
    <g id="gm6-13-art">
      {/* sea-glass light bands */}
      <rect x="0" y="34" width="960" height="34" fill="#bfe3c6" opacity="0.2" />
      <rect x="0" y="88" width="960" height="22" fill="#bfe3c6" opacity="0.15" />
      <rect x="0" y="126" width="960" height="44" fill="#bfe3c6" opacity="0.1" />
      <path
        d="M0 326 C 34 296 72 290 112 312 C 148 288 190 286 230 308 C 262 292 294 294 320 318 L320 352 L0 352 Z"
        fill="#efe6d2"
        stroke="#c7bca8"
        strokeWidth="1.2"
      />
      {DUNE_GRASS.map((g, i) => (
        <g key={i}>
          <RoughPaths paths={g.up} />
          <RoughPaths paths={g.right} />
        </g>
      ))}

      {/* ground line */}
      <path d="M0 350 H960" stroke="#6e675e" strokeWidth="1.6" />
      <path d="M0 360 H960" stroke="#cfc5b3" strokeWidth="1" strokeDasharray="3 7" />

      {/* ----- Zone 1: furnace shed ----- */}
      <polygon
        points="16,184 156,112 300,184 294,199 156,132 22,199"
        fill="#cbb89a"
        stroke="#23201c"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <RoughPaths paths={SHED_ART} />
      <rect x="28" y="196" width="8" height="152" fill="#a9855a" stroke="#23201c" strokeWidth="1.5" />
      <rect x="284" y="196" width="8" height="152" fill="#a9855a" stroke="#23201c" strokeWidth="1.5" />
      {/* chimney */}
      <rect x="176" y="118" width="22" height="96" fill="#b98d6a" stroke="#23201c" strokeWidth="1.6" />
      <rect x="171" y="110" width="32" height="10" rx="2" fill="#8d6c4a" stroke="#23201c" strokeWidth="1.5" />
      <path d="M180 96 C 174 84 186 76 182 64" fill="none" stroke="#b9b2a4" strokeWidth="1.4" strokeDasharray="2 4" />
      {/* hopper with sand and catalog rows */}
      <polygon
        points="110,168 160,168 149,214 121,214"
        fill="#d9c9ae"
        stroke="#23201c"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M118 178 H152 M120 186 H150 M123 194 H147" stroke="#8a7d69" strokeWidth="1.1" />
      <rect x="127" y="198" width="7" height="8" fill="#f6d64a" stroke="#23201c" strokeWidth="0.9" />
      <rect x="137" y="196" width="8" height="8" fill="#bfe3c6" stroke="#23201c" strokeWidth="0.9" />
      <rect x="130" y="208" width="6" height="7" fill="#fbf7ee" stroke="#23201c" strokeWidth="0.9" />
      <line x1="136" y1="214" x2="136" y2="228" stroke="#23201c" strokeWidth="1.5" />
      {/* furnace */}
      <RoughPaths paths={FURNACE_ART} />
      <rect x="86" y="228" width="112" height="116" fill="none" stroke="#23201c" strokeWidth="1.8" />
      {[246, 264, 282, 300, 318, 336].map((y, i) => (
        <g key={y}>
          <line x1="88" y1={y} x2="196" y2={y} stroke="#9a6549" strokeWidth="1" />
          {[0, 1, 2, 3, 4].map((j) => (
            <line
              key={j}
              x1={i % 2 === 0 ? 104 + j * 20 : 96 + j * 20}
              y1={y}
              x2={i % 2 === 0 ? 104 + j * 20 : 96 + j * 20}
              y2={y + 18}
              stroke="#9a6549"
              strokeWidth="0.9"
            />
          ))}
        </g>
      ))}
      <path
        d="M120 344 L120 294 Q142 270 164 294 L164 344 Z"
        fill="#e8663c"
        stroke="#23201c"
        strokeWidth="1.6"
      />
      <path
        d="M128 344 L128 300 Q142 284 156 300 L156 344 Z"
        fill="#f9d66b"
        opacity="0.92"
      />
      <path d="M136 344 Q139 322 142 312 Q146 328 148 344 Z" fill="#fff4c4" opacity="0.85" />
      {/* two leather bellows */}
      <polygon
        points="46,306 84,292 92,330 54,340"
        fill="#8d5b3c"
        stroke="#23201c"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path d="M58 310 L66 332 M68 306 L76 329 M78 300 L85 326" stroke="#5e3a24" strokeWidth="1.1" />
      <line x1="84" y1="316" x2="104" y2="314" stroke="#23201c" strokeWidth="2.4" strokeLinecap="round" />
      <polygon
        points="236,306 198,292 190,330 228,340"
        fill="#8d5b3c"
        stroke="#23201c"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path d="M224 310 L216 332 M214 306 L206 329 M204 300 L197 326" stroke="#5e3a24" strokeWidth="1.1" />
      <line x1="198" y1="316" x2="178" y2="314" stroke="#23201c" strokeWidth="2.4" strokeLinecap="round" />

      {/* ----- Zone 2: annealing lehr (exits the shed's right wall) ----- */}
      <path
        d="M198 340 L198 292 Q198 262 300 258 Q394 258 500 264 L500 340 Z"
        fill="#c18464"
        stroke="#23201c"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <RoughPaths paths={LEHR_ART} />
      {[278, 294, 310, 326].map((y) => (
        <line key={y} x1="210" y1={y} x2="496" y2={y} stroke="#9a6549" strokeWidth="1" />
      ))}
      {[234, 266, 300, 336, 372, 410, 446, 482].map((x) => (
        <line key={x} x1={x} y1="270" x2={x} y2="340" stroke="#9a6549" strokeWidth="0.9" />
      ))}
      <path
        d="M304 340 L304 302 Q322 280 340 302 L340 340 Z"
        fill="#3a2f2a"
        stroke="#23201c"
        strokeWidth="1.6"
      />
      <path d="M312 340 L312 310 Q322 296 332 310 L332 340 Z" fill="#f6b23c" opacity="0.75" />
      {/* four brass norm collars wrapped around the arch */}
      {[352, 390, 442, 478].map((x) => (
        <g key={x}>
          <path
            d={`M ${x - 8} 340 L ${x - 8} 288 Q ${x} 268 ${x + 8} 288 L ${x + 8} 340`}
            fill="none"
            stroke="#23201c"
            strokeWidth="7.5"
            strokeLinecap="round"
          />
          <path
            d={`M ${x - 8} 340 L ${x - 8} 288 Q ${x} 268 ${x + 8} 288 L ${x + 8} 340`}
            fill="none"
            stroke="#b08d3f"
            strokeWidth="4.4"
            strokeLinecap="round"
          />
        </g>
      ))}
      {/* steel rollers along the lehr floor */}
      {Array.from({ length: 12 }, (_, i) => 358 + i * 11.5).map((x) => (
        <circle key={x} cx={x} cy="334" r="3.5" fill="#a7adb2" stroke="#23201c" strokeWidth="0.9" />
      ))}
      {/* side windows: narrow arched local (frosted) + wide clear global */}
      <path
        d="M360 320 L360 296 Q369 282 378 296 L378 320 Z"
        fill="#e7f1ec"
        stroke="#23201c"
        strokeWidth="1.5"
      />
      <path d="M363 300 L374 313 M363 308 L370 319 M367 296 L375 310" stroke="#9aa9a0" strokeWidth="1" />
      <rect x="402" y="292" width="36" height="30" fill="#dcecf2" stroke="#23201c" strokeWidth="1.5" />
      <path d="M406 318 L424 296 M414 318 L432 298" stroke="#ffffff" strokeWidth="2" opacity="0.8" />
      <line x1="420" y1="292" x2="420" y2="322" stroke="#23201c" strokeWidth="0.9" />

      {/* ----- Zone 3: lens bench ----- */}
      <polygon
        points="512,186 742,142 748,156 516,201"
        fill="#cbb89a"
        stroke="#23201c"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <rect x="520" y="196" width="8" height="152" fill="#a9855a" stroke="#23201c" strokeWidth="1.5" />
      <rect x="734" y="156" width="8" height="192" fill="#a9855a" stroke="#23201c" strokeWidth="1.5" />
      <line x1="532" y1="220" x2="554" y2="190" stroke="#8a6d43" strokeWidth="1.4" />
      {/* wooden bench */}
      <rect x="534" y="288" width="206" height="11" rx="2" fill="#b58a5a" stroke="#23201c" strokeWidth="1.6" />
      <RoughPaths paths={BENCH_ART} />
      <rect x="541" y="299" width="7" height="49" fill="#a9855a" stroke="#23201c" strokeWidth="1.3" />
      <rect x="723" y="299" width="7" height="49" fill="#a9855a" stroke="#23201c" strokeWidth="1.3" />
      {/* optical rail with two turning prism mounts */}
      <rect x="539" y="282" width="76" height="5" fill="#9aa0a5" stroke="#23201c" strokeWidth="1.2" />
      {[552, 592].map((x, i) => (
        <g key={x}>
          <rect x={x - 3} y="266" width="6" height="16" fill="#8d9399" stroke="#23201c" strokeWidth="1.1" />
          <polygon
            points={`${x - 12},266 ${x},242 ${x + 12},266`}
            fill="#dff1e4"
            stroke="#23201c"
            strokeWidth="1.4"
            strokeLinejoin="round"
          />
          <path
            d={`M ${x - 16} 250 Q ${x} 228 ${x + 16} 250`}
            fill="none"
            stroke="#c8462f"
            strokeWidth="1.3"
          />
          <path
            d={`M ${x + 16} 250 l -5 -1 l 3 -4`}
            fill="none"
            stroke="#c8462f"
            strokeWidth="1.3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          {i === 0 && (
            <line x1={x + 12} y1="252" x2="588" y2="246" stroke="#f6d64a" strokeWidth="1.6" />
          )}
        </g>
      ))}
      {/* glass-cutter scoring pane with diamond scribe */}
      <path
        d="M 628 286 L 676 286 L 668 250 L 620 250 Z"
        fill="#e4f2ea"
        stroke="#23201c"
        strokeWidth="1.5"
      />
      <line x1="645" y1="253" x2="654" y2="283" stroke="#c8462f" strokeWidth="1.2" strokeDasharray="3 3" />
      <polygon points="658,248 663,253 658,258 653,253" fill="#2f5d8c" stroke="#23201c" strokeWidth="1" />
      <line x1="662" y1="248" x2="674" y2="234" stroke="#23201c" strokeWidth="1.8" strokeLinecap="round" />
      {/* flyball governor on a lab stand */}
      <rect x="686" y="344" width="30" height="5" rx="2" fill="#8d9399" stroke="#23201c" strokeWidth="1.2" />
      <line x1="701" y1="344" x2="701" y2="250" stroke="#23201c" strokeWidth="2.2" />
      <circle cx="701" cy="248" r="3.4" fill="#b08d3f" stroke="#23201c" strokeWidth="1.2" />
      <line x1="701" y1="260" x2="685" y2="276" stroke="#23201c" strokeWidth="1.4" />
      <line x1="701" y1="260" x2="717" y2="276" stroke="#23201c" strokeWidth="1.4" />
      <circle cx="685" cy="278" r="6" fill="#b08d3f" stroke="#23201c" strokeWidth="1.3" />
      <circle cx="717" cy="278" r="6" fill="#b08d3f" stroke="#23201c" strokeWidth="1.3" />
      <rect x="695" y="304" width="12" height="6" rx="1.5" fill="#b08d3f" stroke="#23201c" strokeWidth="1.1" />
      {/* circular glass exit door, open back toward the furnace shed */}
      <circle cx="730" cy="286" r="19" fill="#dff1e4" stroke="#23201c" strokeWidth="1.9" />
      <circle cx="730" cy="286" r="13" fill="none" stroke="#3c4a44" strokeWidth="1.4" />
      <line x1="730" y1="267" x2="730" y2="305" stroke="#3c4a44" strokeWidth="1.2" />
      <line x1="711" y1="286" x2="749" y2="286" stroke="#3c4a44" strokeWidth="1.2" />
      <path d="M 749 274 Q 764 286 749 298" fill="none" stroke="#2f5d8c" strokeWidth="1.5" strokeDasharray="3 3" />
      <path d="M 760 286 L 748 286 M 748 286 l 4 -3 M 748 286 l 4 3" fill="none" stroke="#2f5d8c" strokeWidth="1.5" strokeLinecap="round" />

      {/* ----- Zone 4: showroom glasshouse ----- */}
      <path
        d="M 752 348 L 752 198 L 855 96 L 958 198 L 958 348 Z"
        fill="#f3f8f2"
        fillOpacity="0.72"
        stroke="#23201c"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <RoughPaths paths={GLASSHOUSE_ART} />
      <RoughPaths paths={GLASS_PANES} />
      {/* roof + wall glazing bars */}
      {[790, 825, 890, 925].map((x) => {
        const roofY = x < 855 ? 198 - ((x - 752) / 103) * 100 : 198 - ((958 - x) / 103) * 100;
        return (
          <g key={x}>
            <line x1={x} y1={roofY} x2={x} y2="348" stroke="#3c4a44" strokeWidth="1.3" />
          </g>
        );
      })}
      <line x1="752" y1="236" x2="958" y2="236" stroke="#3c4a44" strokeWidth="1.2" />
      <line x1="752" y1="276" x2="958" y2="276" stroke="#3c4a44" strokeWidth="1.2" />
      <line x1="752" y1="318" x2="958" y2="318" stroke="#3c4a44" strokeWidth="1.2" />
      <line x1="855" y1="96" x2="855" y2="348" stroke="#3c4a44" strokeWidth="1.4" />
      <circle cx="855" cy="152" r="15" fill="#dff1e4" stroke="#23201c" strokeWidth="1.4" />
      <path d="M 855 137 V 167 M 840 152 H 870 M 844 141 L 866 163 M 866 141 L 844 163" stroke="#3c4a44" strokeWidth="0.9" />
      {/* two-sash window in the left wall: frosted left, clear right */}
      <rect x="760" y="212" width="36" height="66" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
      <rect x="762" y="214" width="15" height="62" fill="#e4efe8" />
      <path d="M 763 220 L 776 244 M 763 232 L 776 256 M 763 244 L 776 268 M 763 256 L 774 278" stroke="#9aa9a0" strokeWidth="1" />
      <rect x="780" y="214" width="14" height="62" fill="#dcecf2" />
      <path d="M 782 272 L 792 236" stroke="#ffffff" strokeWidth="2" opacity="0.8" />
      <line x1="778" y1="212" x2="778" y2="278" stroke="#23201c" strokeWidth="1.7" />
      {/* brass spectroscope on a plinth + six beams onto a small dark card */}
      <rect x="802" y="306" width="34" height="38" fill="#d9c9ae" stroke="#23201c" strokeWidth="1.5" />
      <path d="M 808 344 L 808 310 L 828 310 L 828 344" fill="none" stroke="#b9ad97" strokeWidth="1" />
      <rect x="806" y="276" width="18" height="13" rx="4" fill="#b08d3f" stroke="#23201c" strokeWidth="1.4" />
      <polygon points="822,289 834,266 846,289" fill="#dff1e4" stroke="#23201c" strokeWidth="1.5" strokeLinejoin="round" />
      {[252, 258, 264, 270, 275, 280].map((y, i) => (
        <line
          key={y}
          x1="834"
          y1="279"
          x2="856"
          y2={y}
          stroke="#d9a91f"
          strokeWidth={i === 0 || i === 5 ? 1.1 : 1.6}
          strokeLinecap="round"
        />
      ))}
      <line x1="860" y1="284" x2="856" y2="344" stroke="#23201c" strokeWidth="1.4" />
      <line x1="880" y1="284" x2="884" y2="344" stroke="#23201c" strokeWidth="1.4" />
      <g transform="rotate(-1 870 266)">
        <rect x="856" y="246" width="28" height="38" rx="2" fill="#2b2a27" stroke="#23201c" strokeWidth="1.4" />
        {[252, 258, 264, 270, 275, 280].map((y) => (
          <line key={y} x1="859" y1={y} x2="881" y2={y} stroke="#f6d64a" strokeWidth="1.6" opacity="0.85" />
        ))}
      </g>
      {/* three finished lenses on brass stands + low catalog counter */}
      <rect x="892" y="316" width="60" height="28" fill="#b58a5a" stroke="#23201c" strokeWidth="1.5" />
      <line x1="892" y1="328" x2="952" y2="328" stroke="#8a6d43" strokeWidth="1" />
      <rect x="902" y="330" width="18" height="10" fill="#efe6d2" stroke="#6e675e" strokeWidth="0.9" />
      <rect x="926" y="330" width="18" height="10" fill="#efe6d2" stroke="#6e675e" strokeWidth="0.9" />
      {[
        { cx: 902, cy: 286, r: 7 },
        { cx: 920, cy: 284, r: 8 },
        { cx: 938, cy: 282, r: 9 },
      ].map((l) => (
        <g key={l.cx}>
          <line x1={l.cx} y1={l.cy + l.r} x2={l.cx} y2="316" stroke="#23201c" strokeWidth="1.6" />
          <line x1={l.cx - 5} y1="316" x2={l.cx + 5} y2="316" stroke="#b08d3f" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={l.cx} cy={l.cy} r={l.r} fill="#dff1e4" stroke="#23201c" strokeWidth="1.5" />
          <circle cx={l.cx} cy={l.cy} r={l.r - 3} fill="none" stroke="#7fa897" strokeWidth="0.9" />
          <path d={`M ${l.cx - l.r * 0.5} ${l.cy - l.r * 0.2} q ${l.r * 0.3} ${-l.r * 0.6} ${l.r * 0.8} ${-l.r * 0.5}`} fill="none" stroke="#ffffff" strokeWidth="1.4" />
        </g>
      ))}
    </g>
  );
}

export default function Ch6_3OnePage() {
  const [activeId, setActiveId] = useState("catalog");
  const activeLens = LENSES.find((l) => l.id === activeId) ?? LENSES[0];

  return (
    <div className="gm6-ch gm6-13">
      <div className="gm6-13-sheet">
        <span className="gm6-13-tape gm6-13-tape-a" aria-hidden="true" />
        <span className="gm6-13-tape gm6-13-tape-b" aria-hidden="true" />
        <span className="gm6-13-dogear" aria-hidden="true" />
        <span className="gm6-13-fold gm6-13-fold-a" aria-hidden="true" />
        <span className="gm6-13-fold gm6-13-fold-b" aria-hidden="true" />
        <span className="gm6-13-foldtab gm6-13-foldtab-ta" aria-hidden="true">fold</span>
        <span className="gm6-13-foldtab gm6-13-foldtab-tb" aria-hidden="true">fold</span>
        <span className="gm6-13-foldtab gm6-13-foldtab-ba" aria-hidden="true">fold</span>
        <span className="gm6-13-foldtab gm6-13-foldtab-bb" aria-hidden="true">fold</span>

        <div className="gm6-13-sheethead">
          <p className="gm6-13-handwrap">
            <span className="gm6-13-hand">Tap a lens; read its reminder.</span>
            <svg
              className="gm6-13-handline"
              viewBox="0 0 190 8"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths
                paths={roughLine(2, 4, 188, 5, {
                  seed: "gm6-13-sheet",
                  stroke: "#c8462f",
                  strokeWidth: 2,
                  roughness: 1.3,
                })}
              />
            </svg>
          </p>
          <span className="gm6-13-margin-note gm6-13-note-tl">from sand to showroom</span>
        </div>

        <svg className="gm6-13-artdefs" width="0" height="0" aria-hidden="true" focusable="false">
          <defs>
            <ElevationArt />
          </defs>
        </svg>

        <div className="gm6-13-stage">
          <svg
            className="gm6-13-artfull"
            viewBox="0 0 960 420"
            preserveAspectRatio="xMidYMid meet"
            aria-hidden="true"
            focusable="false"
          >
            <use href="#gm6-13-art" />
          </svg>

          {ZONES.map((zone) => {
            const zoneLenses = LENSES.filter((l) => l.zone === zone.id);
            return (
              <div key={zone.id} className={`gm6-13-zone ${zone.cls}`}>
                <span className="gm6-13-bandcap">
                  {zone.id === "furnace" && (
                    <span className="gm6-13-bandcap-dunes">dunes · </span>
                  )}
                  {zone.caption}
                </span>
                <svg
                  className="gm6-13-zoneslice"
                  viewBox={zone.slice}
                  preserveAspectRatio="xMidYMid slice"
                  aria-hidden="true"
                  focusable="false"
                >
                  <use href="#gm6-13-art" />
                </svg>
                {zoneLenses.map((lens) => {
                  const active = activeId === lens.id;
                  return (
                    <button
                      key={lens.id}
                      type="button"
                      data-lens={lens.id}
                      className={`gm6-13-lens gm6-13-pos-${lens.band}${
                        active ? " is-active" : ""
                      }`}
                      style={cssVars({
                        "--gm6-x": `${lens.x}%`,
                        "--gm6-y": `${lens.y}%`,
                      })}
                      aria-label={`Lens: ${lens.label}`}
                      aria-pressed={active}
                      onClick={() => setActiveId(lens.id)}
                    >
                      <span className="gm6-13-glyph">
                        <LensGlyph lens={lens} active={active} />
                      </span>
                      <span className="gm6-13-chiplabel">{lens.label}</span>
                      <span className="gm6-13-opentag" aria-hidden="true">
                        open
                      </span>
                    </button>
                  );
                })}
              </div>
            );
          })}

          <svg
            className="gm6-13-pointer"
            viewBox="0 0 960 420"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <path
              key={activeId}
              className="gm6-13-pointerline"
              pathLength={1}
              d={pointerPath(activeLens)}
              fill="none"
              stroke="#2f5d8c"
              strokeWidth="2.2"
              strokeLinecap="round"
            />
          </svg>

          <div className="gm6-13-captions" aria-hidden="true">
            {CAPTIONS.map((c) => (
              <span key={c.label} className={`gm6-13-cap ${c.cls}`}>
                {c.label}
              </span>
            ))}
          </div>
        </div>

        <div className="gm6-13-sheetfoot">
          <span className="gm6-13-margin-note gm6-13-note-br">word labels, no numbers</span>
        </div>
      </div>

      <div className="gm6-13-cardrow">
        <span className="gm6-13-cardclip" aria-hidden="true" />
        <article className="gm6-13-reminder">
          <span className="gm6-13-remtab">reminder</span>
          <span className="gm6-13-cardtape gm6-13-cardtape-a" aria-hidden="true" />
          <span className="gm6-13-cardtape gm6-13-cardtape-b" aria-hidden="true" />
          <p className="gm6-sr" role="status" aria-live="polite">
            <span key={activeId}>{reminderAnnouncement(activeLens)}</span>
          </p>
          <div key={activeId} className="gm6-13-reminner">
            <h3 className="gm6-13-remhead">{activeLens.label}</h3>
            <div className="gm6-13-remlines">
              {activeLens.lines.map((line, i) => (
                <p key={i} className="gm6-13-remline">
                  {renderFormulas(line, activeLens.codes)}
                </p>
              ))}
            </div>
            <p className="gm6-13-remfoot">{activeLens.footer}</p>
          </div>
        </article>

        <aside className="gm6-13-checklistwrap">
          <p className="gm6-13-checkhead">You built it</p>
          <p className="gm6-13-checknote">all stamped</p>
          <ul className="gm6-13-checklist">
            {CHECKLIST.map((item) => (
              <li key={item} className="gm6-13-checkitem">
                <MintCheck className="gm6-13-checktick" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </aside>
      </div>

      <p className="gm6-13-closing">
        The showroom samples, caches and sizes 2B, 9B and 27B. You built it.
      </p>

      <div className="gm6-prose">
        <p>
          This is the whole build, from sand to showroom. The furnace shed takes raw byte rows, scales
          them by √C, trims them with unit-offset RMSNorm and gates them through tanh-GELU GeGLU.
        </p>
        <p>
          The annealing lehr wraps each sublayer in sandwich norms and alternates local and global
          attention under a 50·tanh score cap. The lens bench turns seats, ties the head with a
          30·tanh logit cap, reads surprise and sends blame back.
        </p>
      </div>

      <div className="gm6-code">
        <CodeBlock
          label="one_page.py"
          code={ONE_PAGE_PY}
          output={ONE_PAGE_OUT}
          highlightLines={[5, 9]}
        />
        <ul className="gm6-code-notes">
          <li>
            <span className="gm6-code-ref">line 5</span>
            <Py>params = V * C + C + L * layer</Py>
            <span>
              {" "}
              — one tied catalog (256 × 64), one final norm (64), two layers of 61,696: 139,840
              parameters, 559,360 fp32 bytes
            </span>
          </li>
          <li>
            <span className="gm6-code-ref">line 9</span>
            <Py>{'print("ids", (1, T), "-> emb*8", (1, T, C), "-> logits", (1, T, V), "-> odds", (6,))'}</Py>
            <span>
              {" "}
              — the 26-byte prompt through the whole pipeline; the real totals match{" "}
              <Py>scale.py</Py>
            </span>
          </li>
        </ul>
      </div>
    </div>
  );
}
