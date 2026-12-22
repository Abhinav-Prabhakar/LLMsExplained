import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughLine } from "../../../lib/rough";
import { CANONICAL } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  MintTick,
  RoughPaths,
  TOKENS,
  UNIFORMS,
  WORDS,
  cssVars,
  cumulative,
  drawPick,
  filterOdds,
} from "./parts";
import "./lesson.css";

const SAMPLING_PY = `import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def keep_top_p(probs, p):
    keep, mass = [], 0.0
    for i in np.argsort(-probs):                   # best first
        keep.append(int(i)); mass += probs[i]
        if mass >= p: break
    keep = sorted(keep)
    return keep, probs[keep] / probs[keep].sum()

p0 = softmax(logits)
u0 = np.random.default_rng(0).random()
pick0 = tokens[int(np.searchsorted(np.cumsum(p0), u0))]
print(f"default: u {u0:.4f} ->{pick0}; greedy ->{tokens[int(logits.argmax())]}")

keep, q = keep_top_p(softmax(logits / 0.7), 0.90)
u = np.random.default_rng(0).random()
pick = tokens[keep[int(np.searchsorted(np.cumsum(q), u))]]
print("keep", keep, "renorm", np.round(q, 3), f"sum {q.sum():.3f}")
print(f"T=0.7 top-p 0.90: u {u:.4f} ->{pick}")`;

const SAMPLING_OUT = `default: u 0.6370 -> bowl; greedy -> lens
keep [0, 1, 2] renorm [0.589 0.288 0.122] sum 1.000
T=0.7 top-p 0.90: u 0.6370 -> bowl`;

const CHECK_PROMPT =
  "With T 1.00, top-k 6, top-p 1.00 and greedy off: first tap the beam u = 0.6370 lands on, then the beam greedy picks.";

const STEP1_RIGHT =
  'u = 0.6370 falls past " lens" (0.4391) and before " bowl" ends at 0.7054, so it lands on " bowl".';
const STEP2_PROMPT = "Step 1 stamped. Now tap the beam greedy picks.";
const FINAL_REVEAL =
  '" bowl" at u = 0.6370 (cumulative 0.4391 → 0.7054), then greedy picks " lens" (logit 3.1, 0.439).';

const STEP1_NUDGE: Record<number, string> = {
  0: '" lens" owns 0 to 0.4391; 0.6370 falls past it. Add the beam widths cumulatively.',
  2: '" vase" ends at 0.8516; 0.6370 lands earlier, inside the second beam\'s slice.',
  3: '" pane" ends at 0.9318; 0.6370 lands much earlier.',
  4: '" bead" ends at 0.9758; 0.6370 lands much earlier.',
  5: '" flame" owns only 0.9758 to 1.0000; 0.6370 lands in the second beam.',
};

const STEP2_NUDGE: Record<number, string> = {
  1: 'Greedy skips the draw: " bowl" is second at 0.266. Which beam is widest?',
  2: 'Greedy takes the single widest beam, not the third; " vase" is 0.146.',
  3: 'Greedy skips the draw and takes the widest beam: the largest logit, 3.1, not " pane".',
  4: 'Greedy skips the draw and takes the widest beam: the largest logit, 3.1, not " bead".',
  5: 'Greedy skips the draw and takes the widest beam: the largest logit, 3.1, not " flame".',
};

const TOPKS: ReadonlyArray<{ k: number; label: string }> = [
  { k: 6, label: "all 6" },
  { k: 3, label: "top 3" },
  { k: 1, label: "top 1" },
];

function describeSettings(
  temp: number,
  k: number,
  p: number,
  greedy: boolean,
  keep: number[],
  probs: number[]
): string {
  const kept = keep.map((idx, j) => `"${WORDS[idx]}" ${probs[j].toFixed(3)}`).join(", ");
  const cut = TOKENS.map((_, i) => i)
    .filter((i) => !keep.includes(i))
    .map((i) => `"${WORDS[i]}"`);
  return `T ${temp.toFixed(2)}, top-k ${k}, top-p ${p.toFixed(2)}, ${greedy ? "greedy" : "draw"}. Kept: ${kept}.${
    cut.length ? ` Cut: ${cut.join(", ")}.` : ""
  }`;
}

const INITIAL = filterOdds(CANONICAL.logits, 1, 6, 1);
const DRAW1_LIVE =
  'Draw 1: u 0.6370 lands on " bowl" — cumulative 0.4391 to 0.7054.';

// Beam fan geometry on the dark card (viewBox 430 × 116).
const APEX_X = 6;
const APEX_Y = 38;
const TIP_Y = 96;

function beamTipX(i: number): number {
  return ((i + 0.5) / 6) * 430;
}

export default function Ch6_0Sampling() {
  const reduced = usePrefersReducedMotion();
  const [temp, setTemp] = useState(1);
  const [topK, setTopK] = useState(6);
  const [topP, setTopP] = useState(1);
  const [greedy, setGreedy] = useState(false);
  const [drawIndex, setDrawIndex] = useState(() => (reduced ? 1 : 0));
  const [picked, setPicked] = useState<number | null>(() => (reduced ? 1 : null));
  const [sceneLive, setSceneLive] = useState(() =>
    reduced ? DRAW1_LIVE : describeSettings(1, 6, 1, false, INITIAL.keep, INITIAL.probs)
  );

  // Check state: step 1 → step 2 → 3 (done).
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [nudge, setNudge] = useState<string | null>(null);
  const [missIdx, setMissIdx] = useState<number | null>(null);
  const [missSeq, setMissSeq] = useState(0);
  const [tapSeq, setTapSeq] = useState(0);
  const [checkLive, setCheckLive] = useState("");

  const { keep, probs } = filterOdds(CANONICAL.logits, temp, topK, topP);
  const cum = cumulative(probs);

  const lastU = drawIndex > 0 ? UNIFORMS[(drawIndex - 1) % UNIFORMS.length] : null;
  const pickedWord = picked !== null ? WORDS[keep[picked]] : null;
  const sliceLo = picked !== null ? (picked === 0 ? 0 : cum[picked - 1]) : 0;
  const sliceHi = picked !== null ? cum[picked] : 0;

  const applySettings = (nextTemp: number, nextK: number, nextP: number, nextGreedy: boolean) => {
    setTemp(nextTemp);
    setTopK(nextK);
    setTopP(nextP);
    setGreedy(nextGreedy);
    setPicked(null);
    const f = filterOdds(CANONICAL.logits, nextTemp, nextK, nextP);
    setSceneLive(describeSettings(nextTemp, nextK, nextP, nextGreedy, f.keep, f.probs));
  };

  const fire = () => {
    if (greedy) {
      let best = 0;
      for (let j = 1; j < probs.length; j++) {
        if (probs[j] > probs[best]) best = j;
      }
      setPicked(best);
      setSceneLive(`Greedy picks "${WORDS[keep[best]]}" — no draw.`);
      return;
    }
    const u = UNIFORMS[drawIndex % UNIFORMS.length];
    const j = drawPick(probs, u);
    const n = drawIndex + 1;
    setPicked(j);
    setDrawIndex(n);
    const lo = j === 0 ? 0 : cum[j - 1];
    const hi = cum[j];
    setSceneLive(
      `Draw ${n}: u ${u.toFixed(4)} lands on "${WORDS[keep[j]]}" — cumulative ${lo.toFixed(4)} to ${hi.toFixed(4)}.`
    );
  };

  const restart = () => {
    setDrawIndex(0);
    setPicked(null);
    setSceneLive("Stream restarted. Next draw uses u 0.6370.");
  };

  const tapBeam = (i: number) => {
    setTapSeq((s) => s + 1);
    if (step === 3) {
      setCheckLive(FINAL_REVEAL);
      return;
    }
    if (step === 1) {
      if (i === 1) {
        setStep(2);
        setNudge(null);
        setMissIdx(null);
        setCheckLive(`${STEP1_RIGHT} ${STEP2_PROMPT}`);
      } else {
        setNudge(STEP1_NUDGE[i]);
        setMissIdx(i);
        setMissSeq((s) => s + 1);
        setCheckLive(STEP1_NUDGE[i]);
      }
      return;
    }
    if (i === 0) {
      setStep(3);
      setNudge(null);
      setMissIdx(null);
      setCheckLive(FINAL_REVEAL);
    } else {
      setNudge(STEP2_NUDGE[i]);
      setMissIdx(i);
      setMissSeq((s) => s + 1);
      setCheckLive(STEP2_NUDGE[i]);
    }
  };

  const leverTag =
    drawIndex === 0 ? (
      "u waits"
    ) : (
      <>
        draw {drawIndex} · u {lastU !== null ? lastU.toFixed(4) : ""}
        {drawIndex % UNIFORMS.length === 0 && <span className="gm6-10-ustream">stream restarts</span>}
      </>
    );

  const readoutMain =
    picked === null
      ? "u waits on the lever · widths = odds"
      : greedy
        ? `greedy → "${pickedWord}"`
        : `u ${lastU !== null ? lastU.toFixed(4) : ""} → "${pickedWord}"`;
  const readoutSub =
    picked === null ? "" : greedy ? "no draw" : `slice ${sliceLo.toFixed(4)} → ${sliceHi.toFixed(4)}`;

  const pickStyles =
    picked !== null && !greedy && lastU !== null
      ? {
          bracket: cssVars({
            "--gm6-ba": `${(sliceLo * 100).toFixed(2)}%`,
            "--gm6-bw": `${((sliceHi - sliceLo) * 100).toFixed(2)}%`,
          }),
          utar: cssVars({
            "--gm6-utar-x": `${(((sliceLo + sliceHi) / 2) * 100).toFixed(2)}%`,
          }),
        }
      : null;

  return (
    <div className="gm6-ch gm6-10">
      <p className="gm6-10-handwrap">
        <span className="gm6-10-hand">Split the odds, then draw once.</span>
        <svg className="gm6-10-handline" viewBox="0 0 200 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <RoughPaths paths={roughLine(2, 4, 198, 5, { seed: "gm6-10-hand", stroke: "#c8462f", strokeWidth: 2, roughness: 1.3 })} />
        </svg>
      </p>

      <div className="gm6-10-rig">
        <div className="gm6-10-headrow">
          <div className="gm6-10-art">
            <svg
              className="gm6-10-prism"
              viewBox="0 0 160 136"
              aria-hidden="true"
              focusable="false"
            >
              <defs>
                <linearGradient id="gm6-10-brass" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor="#d9b663" />
                  <stop offset="0.55" stopColor="#b08d3f" />
                  <stop offset="1" stopColor="#8d6c2b" />
                </linearGradient>
                <linearGradient id="gm6-10-glass" x1="0" y1="1" x2="1" y2="0">
                  <stop offset="0" stopColor="#bfe3c6" stopOpacity="0.75" />
                  <stop offset="1" stopColor="#e9f5ec" stopOpacity="0.55" />
                </linearGradient>
              </defs>
              {/* brass tube */}
              <rect x="4" y="58" width="82" height="34" rx="9" fill="url(#gm6-10-brass)" stroke="#23201c" strokeWidth="1.8" />
              <rect x="16" y="56" width="6" height="38" rx="2" fill="#8d6c2b" stroke="#23201c" strokeWidth="1.3" />
              <rect x="64" y="56" width="6" height="38" rx="2" fill="#8d6c2b" stroke="#23201c" strokeWidth="1.3" />
              <ellipse cx="85" cy="75" rx="4" ry="12" fill="#f6d64a" opacity="0.85" />
              {/* open glass prism */}
              <polygon points="86,106 112,42 142,106" fill="url(#gm6-10-glass)" stroke="#23201c" strokeWidth="1.9" strokeLinejoin="round" />
              <path d="M104 92 116 58 128 92" fill="none" stroke="#2f5d8c" strokeWidth="1.2" opacity="0.6" />
              <polygon points="112,42 132,18 148,44 128,54" fill="#dff1e4" fillOpacity="0.65" stroke="#23201c" strokeWidth="1.6" strokeLinejoin="round" />
              <line x1="121" y1="31" x2="131" y2="26" stroke="#23201c" strokeWidth="1.3" />
              <circle cx="112" cy="42" r="5.2" fill="url(#gm6-10-brass)" stroke="#23201c" strokeWidth="1.8" />
              <circle cx="112" cy="42" r="1.6" fill="#23201c" />
              {/* red pencil arc bending into the fan */}
              <path d="M84 80 Q102 88 116 78 T154 88" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeDasharray="4 4" strokeLinecap="round" />
              <path d="M148 82 155 88 146 90" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              {/* three faint fan ticks leaving the prism */}
              <line x1="142" y1="74" x2="158" y2="64" stroke="#f6d64a" strokeWidth="2" strokeLinecap="round" />
              <line x1="144" y1="80" x2="158" y2="84" stroke="#f6d64a" strokeWidth="2.4" strokeLinecap="round" />
              <line x1="142" y1="86" x2="158" y2="102" stroke="#f6d64a" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </div>

          <div className="gm6-10-actions">
            <button type="button" className="gm6-10-fire" onClick={fire}>
              <svg viewBox="0 0 52 56" aria-hidden="true" focusable="false">
                <rect x="4" y="45" width="44" height="8" rx="3" fill="#b08d3f" stroke="#23201c" strokeWidth="1.7" />
                <circle cx="24" cy="42" r="5.4" fill="#d9b663" stroke="#23201c" strokeWidth="1.7" />
                <line x1="24" y1="42" x2="37" y2="13" stroke="#23201c" strokeWidth="3.2" strokeLinecap="round" />
                <rect x="30" y="3" width="13" height="19" rx="5" transform="rotate(24 36 12)" fill="#a9763f" stroke="#23201c" strokeWidth="1.7" />
                <line x1="34" y1="8" x2="40" y2="6" stroke="#f3d9b0" strokeWidth="1.2" opacity="0.6" />
                <path d="M43 28 47 25 M45 33 49 32" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
              <span>Fire</span>
            </button>
            <button type="button" className="gm6-10-restart" onClick={restart}>
              Restart stream
            </button>
          </div>

          <span className="gm6-10-utag" aria-hidden="true">
            {leverTag}
          </span>
        </div>

        <div className="gm6-10-cardwrap">
          <div className="gm6-10-card">
            <div className="gm6-10-card-inner">
              <svg
                className="gm6-10-beams"
                viewBox="0 0 430 116"
                aria-hidden="true"
                focusable="false"
              >
                <defs>
                  <linearGradient id="gm6-10-beamgrad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0" stopColor="#fff6cf" stopOpacity="0.3" />
                    <stop offset="1" stopColor="#f6d64a" stopOpacity="0.95" />
                  </linearGradient>
                </defs>
                {TOKENS.map((_, i) => {
                  const tx = beamTipX(i);
                  const dx = tx - APEX_X;
                  const dy = TIP_Y - APEX_Y;
                  const len = Math.hypot(dx, dy);
                  const ang = (Math.atan2(dy, dx) * 180) / Math.PI;
                  const keptPos = keep.indexOf(i);
                  if (keptPos < 0) {
                    const sx = APEX_X + dx * 0.64;
                    const sy = APEX_Y + dy * 0.64;
                    return (
                      <g key={i} className="gm6-10-cutbeam">
                        <line x1={APEX_X} y1={APEX_Y} x2={tx} y2={TIP_Y} className="gm6-10-cutray" />
                        <line x1={sx - 5} y1={sy + 5} x2={sx + 5} y2={sy - 5} className="gm6-10-cutslash" />
                      </g>
                    );
                  }
                  const prob = probs[keptPos];
                  const endW = Math.max(8, prob * 60);
                  const half = endW / 80;
                  const isPicked = picked !== null && keep[picked] === i;
                  return (
                    <g key={i} transform={`translate(${APEX_X} ${APEX_Y}) rotate(${ang.toFixed(3)})`}>
                      <g
                        className={`gm6-10-beamg${isPicked ? " is-picked" : ""}`}
                        style={{ transform: `scaleY(${half.toFixed(4)})` }}
                      >
                        <polygon points={`0,-2 ${len.toFixed(2)},-40 ${len.toFixed(2)},40 0,2`} fill="url(#gm6-10-beamgrad)" />
                      </g>
                    </g>
                  );
                })}
                <circle cx={APEX_X + 2} cy={APEX_Y} r="5.5" fill="#f6d64a" opacity="0.9" />
              </svg>

              <div className="gm6-10-labels">
                {TOKENS.map((_, i) => {
                  const keptPos = keep.indexOf(i);
                  const kept = keptPos >= 0;
                  const isPicked = picked !== null && keep[picked] === i;
                  return (
                    <div
                      key={i}
                      className={`gm6-10-label${kept ? "" : " is-cut"}${isPicked ? " is-picked" : ""}`}
                    >
                      {isPicked && (
                        <span className="gm6-10-picktag">{greedy ? "greedy" : "picked"}</span>
                      )}
                      {isPicked && <MintTick className="gm6-10-btick" />}
                      <span className="gm6-10-token">"{WORDS[i]}"</span>
                      <span className="gm6-10-val">
                        {kept ? probs[keptPos].toFixed(3) : "cut"}
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="gm6-10-ruler" aria-hidden="true">
                {pickStyles && (
                  <span className="gm6-10-utar" style={pickStyles.utar}>
                    u {lastU !== null ? lastU.toFixed(4) : ""}
                  </span>
                )}
                <div className="gm6-10-ruler-axis">
                  {keep.map((_, j) => (
                    <span
                      key={j}
                      className="gm6-10-ruler-tick"
                      style={cssVars({
                        "--gm6-rx": `${(j === 0 ? 0 : cum[j - 1] * 100).toFixed(2)}%`,
                      })}
                    />
                  ))}
                  <span
                    className="gm6-10-ruler-tick gm6-10-ruler-tick-end"
                    style={cssVars({ "--gm6-rx": "100%" })}
                  />
                  {pickStyles && <span className="gm6-10-bracket" style={pickStyles.bracket} />}
                </div>
                <div className="gm6-10-ruler-cells">
                  {keep.map((_, j) => (
                    <span key={j} className="gm6-10-ruler-cell">
                      {j === 0 ? "0" : cum[j - 1].toFixed(4)}
                    </span>
                  ))}
                  <span className="gm6-10-ruler-end">{cum[cum.length - 1].toFixed(4)}</span>
                </div>
              </div>
            </div>
          </div>

          <span className="gm6-10-slip gm6-10-slip-widths" aria-hidden="true">
            widths = renormalized odds
          </span>

          {/* ≤280px vertical slice panel */}
          <div className="gm6-10-vlist">
            {TOKENS.map((_, i) => {
              const keptPos = keep.indexOf(i);
              const kept = keptPos >= 0;
              const isPicked = picked !== null && keep[picked] === i;
              const prob = kept ? probs[keptPos] : 0;
              return (
                <div
                  key={i}
                  className={`gm6-10-vrow${kept ? "" : " is-cut"}${isPicked ? " is-picked" : ""}`}
                >
                  <span className="gm6-10-vtoken">"{WORDS[i]}"</span>
                  <span className="gm6-10-vtrack" aria-hidden="true">
                    {kept ? (
                      <span
                        className="gm6-10-vbar"
                        style={cssVars({ "--gm6-p": prob.toFixed(4) })}
                      />
                    ) : (
                      <span className="gm6-10-vstub" />
                    )}
                  </span>
                  <span className="gm6-10-vval">{kept ? prob.toFixed(3) : ""}</span>
                  <span className="gm6-10-vtag">
                    {isPicked ? (greedy ? "greedy" : "picked") : kept ? "" : "cut"}
                  </span>
                </div>
              );
            })}
            <div className="gm6-10-vruler">
              <span>
                0 · {cum.map((c, j) => `${c.toFixed(4)}${j < cum.length - 1 ? " · " : ""}`)}
              </span>
              {picked !== null && !greedy && lastU !== null && (
                <span className="gm6-10-vutar">u {lastU.toFixed(4)}</span>
              )}
            </div>
          </div>

          <div className="gm6-10-readout">
            <span className="gm6-10-readmain">{readoutMain}</span>
            {readoutSub && <span className="gm6-10-readsub">{readoutSub}</span>}
          </div>
        </div>
      </div>

      <div className="gm6-10-controls">
        <div className="gm6-10-ctl gm6-10-ctl-temp">
          <Slider
            id="gm6-10-temp"
            label="Temperature"
            min={0.05}
            max={2}
            step={0.05}
            value={temp}
            onChange={(v) => applySettings(v, topK, topP, greedy)}
            minLabel="0.05"
            maxLabel="2.00"
            valueText={temp.toFixed(2)}
          />
        </div>
        <div className="gm6-10-ctl gm6-10-ctl-topk">
          <span className="gm6-10-ctllabel" id="gm6-10-topk-label">
            top-k
          </span>
          <div className="gm6-10-chips" role="group" aria-labelledby="gm6-10-topk-label">
            {TOPKS.map((t) => (
              <button
                key={t.k}
                type="button"
                className="gm6-10-chip"
                aria-pressed={topK === t.k}
                onClick={() => applySettings(temp, t.k, topP, greedy)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>
        <div className="gm6-10-ctl gm6-10-ctl-topp">
          <Slider
            id="gm6-10-topp"
            label="Top-p"
            min={0.5}
            max={1}
            step={0.05}
            value={topP}
            onChange={(v) => applySettings(temp, topK, v, greedy)}
            minLabel="0.50"
            maxLabel="1.00"
            valueText={topP.toFixed(2)}
          />
        </div>
        <div className="gm6-10-ctl gm6-10-ctl-mode">
          <Toggle
            id="gm6-10-mode"
            label="Pick mode"
            checked={greedy}
            onChange={(on) => applySettings(temp, topK, topP, on)}
            offText="Draw"
            onText="Greedy"
          />
        </div>
      </div>

      <div className="gm6-10-slips3" aria-hidden="true">
        <span className="gm6-10-slip gm6-10-slip-prism">prism bends, beam splits</span>
        <span className="gm6-10-slip gm6-10-slip-lever">greedy skips the draw</span>
        <span className="gm6-10-slip gm6-10-slip-topk">top-k cuts the tail</span>
      </div>

      <section className="gm6-10-check" aria-label="Check yourself">
        <div className="gm6-10-steptabs">
          <span
            className={`gm6-10-steptab${step === 1 ? " is-active" : ""}${step >= 2 ? " is-stamped" : ""}`}
          >
            1 · u = 0.6370
            {step >= 2 && (
              <>
                <MintTick className="gm6-10-steptick" /> <span className="gm6-10-stamped">stamped</span>
              </>
            )}
          </span>
          <span
            className={`gm6-10-steptab${step === 2 ? " is-active" : ""}${step === 3 ? " is-stamped" : ""}`}
          >
            2 · greedy
            {step === 3 && (
              <>
                <MintTick className="gm6-10-steptick" /> <span className="gm6-10-stamped">stamped</span>
              </>
            )}
          </span>
        </div>

        <p className="gm6-10-checkprompt">{CHECK_PROMPT}</p>

        <div className="gm6-10-checkbeams">
          {TOKENS.map((_, i) => {
            const locked = (step >= 2 && i === 1) || (step === 3 && i === 0);
            const isMiss = missIdx === i && nudge !== null;
            const stepLabel =
              step === 1
                ? "step 1: the beam u = 0.6370 lands on"
                : step === 2
                  ? "step 2: the beam greedy picks"
                  : "both steps stamped; tap to hear the reveal";
            return (
              <button
                key={i}
                type="button"
                className={`gm6-10-cbeam${locked ? " is-locked" : ""}`}
                aria-label={`"${WORDS[i]}" — ${stepLabel}`}
                onClick={() => tapBeam(i)}
              >
                <span key={isMiss ? `m${missSeq}` : "calm"} className={`gm6-10-cbeam-in${isMiss ? " is-miss" : ""}`}>
                  <span className="gm6-10-csliver" aria-hidden="true" />
                  <span className="gm6-10-cchip">"{WORDS[i]}"</span>
                  {locked && <MintTick className="gm6-10-ctick" />}
                </span>
              </button>
            );
          })}
        </div>

        <div className="gm6-10-checkstatus">
          {step === 1 && nudge && <p className="gm6-10-nudge">{nudge}</p>}
          {step >= 2 && <p className="gm6-10-step1note">{STEP1_RIGHT}</p>}
          {step === 2 && !nudge && <p className="gm6-10-stepnote">{STEP2_PROMPT}</p>}
          {step === 2 && nudge && <p className="gm6-10-nudge">{nudge}</p>}
          {step === 3 && (
            <p className="gm6-10-reveal">
              <MintTick className="gm6-10-revealtick" />
              <span>{FINAL_REVEAL}</span>
            </p>
          )}
        </div>
        <p className="gm6-sr" role="status" aria-live="polite">
          <span key={tapSeq}>{checkLive}</span>
        </p>
      </section>

      <p className="gm6-sr" role="status" aria-live="polite">
        {sceneLive}
      </p>

      <div className="gm6-prose">
        <p>
          After the tied head, Gemma 2 holds six odds. Temperature divides the logits, top-k keeps the
          best few, and top-p keeps the smallest set reaching p; the kept beams renormalize to sum to
          one.
        </p>
        <p>
          One uniform u from a seeded stream lands on a beam by cumulative width. Greedy skips the draw
          and takes the widest beam; firing again feeds the pick back in.
        </p>
      </div>

      <div className="gm6-code">
        <CodeBlock
          label="sampling.py"
          code={SAMPLING_PY}
          output={SAMPLING_OUT}
          highlightLines={[11, 12, 13, 14, 19, 20, 25]}
        />
        <ul className="gm6-code-notes">
          <li>
            <span className="gm6-code-ref">line 19</span>
            <Py>u0 = np.random.default_rng(0).random()</Py>
            <span>
              {" "}
              — the first uniform from seed 0 is 0.6370; the page uses this same fixed stream so browser
              draws match the snippet
            </span>
          </li>
          <li>
            <span className="gm6-code-ref">lines 11–14</span>
            <Py>keep, mass = [], 0.0</Py>
            <span>
              {" "}
              — walk best-first and keep the smallest set of tokens whose mass reaches p = 0.90, then
              renormalize
            </span>
          </li>
          <li>
            <span className="gm6-code-ref">lines 20, 25</span>
            <Py>np.searchsorted(np.cumsum(q), u)</Py>
            <span>
              {" "}
              — walk the cumulative widths and take the first beam boundary past u; 0.6370 lands on bowl
            </span>
          </li>
        </ul>
      </div>

      <p className="gm6-bridge">Next: generating token by token means caching keys and values.</p>
    </div>
  );
}
