import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { CANONICAL } from "../../data";
import {
  DRAWS,
  Live,
  Tick,
  cumulative6,
  filterOdds,
  greedyPick,
  pickByDraw,
  useSay,
} from "./parts";
import "./lesson.css";

const PY_SAMPLING = `import numpy as np

cands = [" stall", " gate", " ledger", " crate", " shutters", " curtain"]
logits = np.array([3.2, 2.6, 2.1, 1.5, 1.0, 0.3])
draws = np.random.default_rng(0).random(6)        # fixed stream, first draw 0.636962

def softmax(z):                                    # max-shifted, always
    e = np.exp(z - z.max())
    return e / e.sum()

def keep_top_p(probs, p):
    keep, mass = [], 0.0
    for i in np.argsort(-probs):                   # best first
        keep.append(int(i)); mass += probs[i]
        if mass >= p: break                        # crossing lantern is kept
    keep = sorted(keep)
    return keep, probs[keep] / probs[keep].sum()

p = softmax(logits)                                # T = 1
cum = np.cumsum(np.round(p, 6)); cum[-1] = 1.0     # bands the rail shows
u = draws[0]                                       # first draw, 0.636962
print("T=1 probs:", [f"{v:.3f}" for v in p])
print("cumulative:", [f"{v:.6f}" for v in cum])
print("draws:", [f"{v:.6f}" for v in draws])
print(f"u {u:.6f} ->", repr(cands[int(np.searchsorted(cum, u, side="right"))]),
      "| greedy ->", repr(cands[int(logits.argmax())]))
q = softmax(logits / 0.7)                          # sharper T
print("T=0.7 probs:", [f"{v:.3f}" for v in q])
keep, r = keep_top_p(q, 0.90)                      # top-p 0.90 at T = 0.7
print("top-p 0.90 keeps", keep, "renorm", [f"{v:.3f}" for v in r])
rc = np.cumsum(np.round(r, 6)); rc[-1] = 1.0
print(f"u {u:.6f} top-p pick ->", repr(cands[keep[int(np.searchsorted(rc, u, side="right"))]]))`;

const OUT_SAMPLING = `T=1 probs: ['0.448', '0.246', '0.149', '0.082', '0.050', '0.025']
cumulative: ['0.448392', '0.694475', '0.843732', '0.925646', '0.975329', '1.000000']
draws: ['0.636962', '0.269787', '0.040974', '0.016528', '0.813270', '0.912756']
u 0.636962 -> ' gate' | greedy -> ' stall'
T=0.7 probs: ['0.562', '0.239', '0.117', '0.050', '0.024', '0.009']
top-p 0.90 keeps [0, 1, 2] renorm ['0.613', '0.260', '0.127']
u 0.636962 top-p pick -> ' gate'`;

const TOKS = CANONICAL.tokens.map((t) => `"${t}"`);
const LIFT = [10, 0, 14, 4, 12, 2];

interface Scene {
  temp: number;
  topK: number;
  topP: number;
  greedy: boolean;
  drawIdx: number;
}

const DEFAULT_SCENE: Scene = { temp: 1, topK: 6, topP: 1, greedy: false, drawIdx: 0 };

function sceneParts(s: Scene) {
  const { keep, probs } = filterOdds(CANONICAL.logits, s.temp, s.topK, s.topP);
  const cum = cumulative6(probs);
  const u = DRAWS[s.drawIdx];
  const pos = s.greedy ? greedyPick(probs) : pickByDraw(probs, u);
  const lo = pos === 0 ? 0 : cum[pos - 1];
  const hi = cum[pos];
  const cut = CANONICAL.tokens.map((_, i) => i).filter((i) => !keep.includes(i));
  return { keep, probs, cum, u, pos, litIdx: keep[pos], lo, hi, cut };
}

function sceneAnnounce(s: Scene): string {
  const { keep, u, pos, lo, hi, cut } = sceneParts(s);
  const mode = s.greedy ? "greedy" : `draw ${s.drawIdx + 1} u ${u.toFixed(6)}`;
  let line = `T ${s.temp.toFixed(2)}, top-k ${s.topK}, top-p ${s.topP.toFixed(2)}, ${mode}: ${TOKS[keep[pos]]} lit, band ${lo.toFixed(6)} to ${hi.toFixed(6)}.`;
  if (cut.length > 0) line += ` Cut: ${cut.map((i) => TOKS[i]).join(", ")}.`;
  return line;
}

const STEP_PROMPT =
  "At default T = 1 with the first draw u = 0.636962: first tap the lantern the draw reaches, then tap the greedy lantern.";
const STEP1_OK =
  'u = 0.636962 lands past " stall" (0.448392) and inside " gate" (ends 0.694475), so the first draw picks " gate".';
const STEP1_NEXT = "Step 1 stamped. Now tap the lantern greedy picks.";
const STEP2_OK =
  'u = 0.636962 lands on " gate" (band 0.448392 → 0.694475), then greedy picks " stall" (largest logit 3.2, p 0.448).';

const NUDGE1: Record<number, string> = {
  0: '" stall" holds 0 to 0.448392; u = 0.636962 falls past it. Add the bands cumulatively.',
  2: '" ledger" ends at 0.843732; u = 0.636962 lands earlier, inside the second band.',
  3: '" crate" ends at 0.925646; u = 0.636962 lands much earlier.',
  4: '" shutters" ends at 0.975329; u = 0.636962 lands much earlier.',
  5: '" curtain" holds only 0.975329 to 1.000000; u = 0.636962 lands in the second band.',
};

const NUDGE2: Record<number, string> = {
  1: 'Greedy takes the single widest band, not " gate" at 0.246.',
  2: 'Greedy takes the single widest band: " stall" at 0.448, not " ledger".',
  3: 'Greedy takes the single widest band: " stall" at 0.448, not " crate".',
  4: 'Greedy takes the single widest band: " stall" at 0.448, not " shutters".',
  5: 'Greedy takes the single widest band: " stall" at 0.448, not " curtain".',
};

function SkyLantern({ cut, lit }: { cut: boolean; lit: boolean }) {
  return (
    <svg className="qw6-10-lant-svg" viewBox="0 0 56 68" aria-hidden="true" focusable="false">
      {!cut && <circle cx="28" cy="32" r="27" fill="#f6d64a" opacity={lit ? 0.34 : 0.16} />}
      <path
        d="M18 15 Q28 8 38 15 L41 44 Q28 52 15 44 Z"
        fill={cut ? "none" : lit ? "#fbe08a" : "#f5d27c"}
        stroke={cut ? "#6e675e" : "#23201c"}
        strokeWidth={cut ? 1.4 : 1.8}
        strokeDasharray={cut ? "4 4" : undefined}
        strokeLinejoin="round"
        opacity={cut ? 0.7 : 1}
      />
      <path d="M24 13 L24 46 M28 12 L28 48 M32 13 L32 46" fill="none" stroke={cut ? "#9a9287" : "#b0883a"} strokeWidth="1" />
      <rect
        x="19"
        y="11"
        width="18"
        height="4.5"
        rx="1.5"
        fill={cut ? "none" : "#3a2e22"}
        stroke={cut ? "#6e675e" : "none"}
        strokeWidth="1"
        strokeDasharray={cut ? "2 2" : undefined}
      />
      <rect
        x="21"
        y="46"
        width="14"
        height="4"
        rx="1.2"
        fill={cut ? "none" : "#3a2e22"}
        stroke={cut ? "#6e675e" : "none"}
        strokeWidth="1"
        strokeDasharray={cut ? "2 2" : undefined}
      />
      {!cut && <path d="M25 50 q3 9 0 14 M31 50 q3 9 0 14" fill="none" stroke="#c8462f" strokeWidth="1.3" strokeLinecap="round" />}
      {cut && <path d="M12 58 L44 10" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />}
    </svg>
  );
}

function TinyCheckLantern() {
  return (
    <svg className="qw6-10-cbtn-lant" viewBox="0 0 28 36" aria-hidden="true" focusable="false">
      <path d="M9 7 Q14 4 19 7 L20.5 22 Q14 26 7.5 22 Z" fill="#f7d77e" stroke="#23201c" strokeWidth="1.3" strokeLinejoin="round" />
      <path d="M12 6 V24 M16 6 V24" fill="none" stroke="#b0883a" strokeWidth="0.8" />
      <rect x="9" y="4.5" width="10" height="2.6" rx="1" fill="#3a2e22" />
      <rect x="10" y="23.5" width="8" height="2.4" rx="1" fill="#3a2e22" />
      <path d="M13 26 q2 5 0 8 M15 26 q2 5 0 8" fill="none" stroke="#c8462f" strokeWidth="1" strokeLinecap="round" />
    </svg>
  );
}

function GateArch() {
  return (
    <svg className="qw6-10-arch" viewBox="0 0 64 100" aria-hidden="true" focusable="false">
      <path d="M12 28 V96 M52 28 V96" fill="none" stroke="#8a6a2a" strokeWidth="4" strokeLinecap="round" />
      <path d="M8 30 Q32 8 56 30" fill="none" stroke="#b8862f" strokeWidth="4" strokeLinecap="round" />
      <path d="M12 26 Q32 10 52 26" fill="none" stroke="#6b5326" strokeWidth="1.2" />
      <line x1="12" y1="54" x2="24" y2="54" stroke="#23201c" strokeWidth="2" />
      <line x1="12" y1="78" x2="24" y2="78" stroke="#23201c" strokeWidth="2" />
      <line x1="52" y1="54" x2="40" y2="54" stroke="#23201c" strokeWidth="2" />
      <line x1="52" y1="78" x2="40" y2="78" stroke="#23201c" strokeWidth="2" />
      <text x="15" y="66" fontSize="8.5" fill="#6e675e" fontFamily="'Patrick Hand', cursive">
        top-k
      </text>
      <text x="15" y="90" fontSize="8.5" fill="#6e675e" fontFamily="'Patrick Hand', cursive">
        top-p
      </text>
      <circle cx="12" cy="28" r="3" fill="#b8862f" />
      <circle cx="52" cy="28" r="3" fill="#b8862f" />
    </svg>
  );
}

export default function Ch6_0Sampling() {
  const [scene, setScene] = useState<Scene>(DEFAULT_SCENE);
  const [msg, say] = useSay(sceneAnnounce(DEFAULT_SCENE));
  const [stage, setStage] = useState<1 | 2 | 3>(1);
  const [nudge, setNudge] = useState<string | null>(null);
  const [missKey, setMissKey] = useState(0);

  const update = (patch: Partial<Scene>) => {
    const next = { ...scene, ...patch };
    setScene(next);
    say(sceneAnnounce(next));
  };

  const nextDraw = () => {
    if (scene.greedy) return;
    update({ drawIdx: (scene.drawIdx + 1) % DRAWS.length });
  };

  const reset = () => {
    setScene(DEFAULT_SCENE);
    say(sceneAnnounce(DEFAULT_SCENE));
  };

  const { keep, probs, cum, u, litIdx, lo, hi, cut } = sceneParts(scene);
  const firstCut = cut.length > 0 ? cut[0] : null;
  const bounds = ["0", ...cum.map((c) => `· ${c.toFixed(6)}`)];
  const cutLine = cut.length > 0 ? `cut: ${cut.map((i) => TOKS[i]).join(", ")}` : "";
  const u6 = u.toFixed(6);
  const drawLabel = `draw ${scene.drawIdx + 1} of 6 · ${u6}`;
  const readMain = scene.greedy ? `greedy → ${TOKS[litIdx]}` : `u ${u6} → ${TOKS[litIdx]}`;
  const readSub = scene.greedy ? "no draw" : `band ${lo.toFixed(6)} → ${hi.toFixed(6)}`;

  const tapCheck = (i: number) => {
    if (stage === 3) {
      say(STEP2_OK);
      return;
    }
    if (stage === 1) {
      if (i === 1) {
        setStage(2);
        setNudge(null);
        say(`${STEP1_OK} ${STEP1_NEXT}`);
      } else {
        const n = NUDGE1[i];
        setNudge(n);
        setMissKey((k) => k + 1);
        say(n);
      }
      return;
    }
    if (i === 0) {
      setStage(3);
      setNudge(null);
      say(STEP2_OK);
    } else {
      const n = NUDGE2[i];
      setNudge(n);
      setMissKey((k) => k + 1);
      say(n);
    }
  };

  return (
    <div className="qw6-ch qw6-10">
      <p className="qw6-handline">Bands are odds; one draw picks.</p>

      <div className="qw6-10-scene">
        {/* Horizontal sky version */}
        <div className="qw6-10-sky">
          <div className="qw6-10-gate">
            <span className="qw6-10-gtag">
              T divides the logits
              <svg viewBox="0 0 30 12" aria-hidden="true" focusable="false">
                <path d="M2 8 C 10 3, 18 6, 27 5 M21 1 L28 5 L22 10" fill="none" stroke="#2f5d8c" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <GateArch />
            <div className={`qw6-10-vane${scene.greedy ? " is-dim" : ""}`}>
              <svg className="qw6-10-vane-arrow" viewBox="0 0 40 28" aria-hidden="true" focusable="false">
                <g style={{ ["--qw6-turn" as string]: `${(u * 220 - 110).toFixed(1)}deg` } as CSSProperties}>
                  <path d="M5 14 H34 M34 14 L26 8 M34 14 L26 20 M5 14 L11 9 M5 14 L11 19" fill="none" stroke="#23201c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </g>
                <circle cx="20" cy="14" r="3" fill="#b8862f" stroke="#23201c" strokeWidth="1" />
              </svg>
              <span className="qw6-10-vane-val">{scene.greedy ? "greedy" : `draw ${scene.drawIdx + 1} of 6 · ${u6}`}</span>
            </div>
          </div>

          <div className="qw6-10-lanterns">
            {CANONICAL.tokens.map((_, i) => {
              const kp = keep.indexOf(i);
              const kept = kp >= 0;
              const isLit = kept && i === litIdx;
              const w = kept ? Math.max(8, Math.round(probs[kp] * 92)) : 0;
              return (
                <div
                  key={i}
                  className={`qw6-10-lantern qw6-10-lant-${i}${kept ? "" : " is-cut"}${isLit ? " is-lit" : ""}`}
                  style={{ ["--qw6-lift" as string]: `${LIFT[i]}px` } as CSSProperties}
                >
                  <div className="qw6-10-lant-body">
                    <SkyLantern cut={!kept} lit={isLit} />
                    {isLit && <Tick className="qw6-10-lit-tick" />}
                    {isLit && <span className="qw6-10-lit-tag">lit</span>}
                  </div>
                  {kept ? (
                    <div className="qw6-10-band" style={{ width: `${w}px` }}>
                      <span className="qw6-10-band-rib" aria-hidden="true" />
                    </div>
                  ) : (
                    <div className="qw6-10-band-stub" />
                  )}
                  <span className={`qw6-10-tok${isLit ? " is-lit" : ""}`}>{TOKS[i]}</span>
                  {kept ? (
                    <span className="qw6-10-prob">{probs[kp].toFixed(3)}</span>
                  ) : (
                    <span className="qw6-10-prob qw6-10-prob-cut">cut</span>
                  )}
                </div>
              );
            })}
            {firstCut !== null && (
              <svg className="qw6-10-cut-arrow" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <path
                  d={`M 0 52 Q ${((firstCut + 0.5) / 6) * 50} 18 ${((firstCut + 0.5) / 6) * 100 - 1} 30`}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.3"
                  strokeDasharray="4 4"
                  vectorEffect="non-scaling-stroke"
                />
                <path
                  d={`M ${((firstCut + 0.5) / 6) * 100 - 7} 24 L ${((firstCut + 0.5) / 6) * 100 - 1} 30 L ${((firstCut + 0.5) / 6) * 100 - 8} 33`}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.3"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            )}
          </div>

          <div className="qw6-10-railwrap">
            <div className="qw6-10-rail">
              <div className="qw6-10-rail-track" aria-hidden="true">
                {cum.map((c, i) => (
                  <span key={i} className="qw6-10-rail-tick" style={{ left: `${c * 100}%` }} />
                ))}
                {!scene.greedy && (
                  <div
                    className="qw6-10-rail-bracket"
                    style={{ left: `${lo * 100}%`, width: `${Math.max(0, (hi - lo) * 100)}%` }}
                  />
                )}
              </div>
              {scene.greedy ? (
                <span className="qw6-10-draw-tag is-greedy">greedy</span>
              ) : (
                <span
                  className="qw6-10-draw-tag"
                  style={{ left: `clamp(46px, ${((lo + hi) / 2) * 100}%, calc(100% - 46px))` }}
                >
                  <svg viewBox="0 0 14 10" aria-hidden="true" focusable="false">
                    <path d="M7 1 V8 M3 5 L7 9 L11 5" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  draw {scene.drawIdx + 1} · {u6}
                </span>
              )}
            </div>
            <div className="qw6-10-bounds">
              {bounds.map((b, i) => (
                <span key={i}>{b}</span>
              ))}
            </div>
            <div className="qw6-10-railslips">
              <MarginNote tone="pencil" className="qw6-10-railslip">
                bands = renormalised odds
              </MarginNote>
              {cutLine && <p className="qw6-10-cutline">{cutLine}</p>}
            </div>
          </div>
        </div>

        {/* 280px vertical streamer list */}
        <div className="qw6-10-list">
          <div className="qw6-10-list-head">
            <span>T divides the logits</span>
            <span>{scene.greedy ? "greedy · no draw" : `draw ${scene.drawIdx + 1} of 6 · ${u6}`}</span>
          </div>
          {CANONICAL.tokens.map((_, i) => {
            const kp = keep.indexOf(i);
            const kept = kp >= 0;
            const isLit = kept && i === litIdx;
            const w = kept ? Math.max(8, Math.round(probs[kp] * 100)) : 0;
            return (
              <div key={i} className={`qw6-10-row${isLit ? " is-lit" : ""}${kept ? "" : " is-cut"}`}>
                <span className="qw6-10-rowtok">{TOKS[i]}</span>
                <span className="qw6-10-rowtrack">
                  {kept ? <span className="qw6-10-rowband" style={{ width: `${w}%` }} /> : <span className="qw6-10-rowstub" />}
                </span>
                <span className="qw6-10-rowval">{kept ? probs[kp].toFixed(3) : "cut"}</span>
                <span className={`qw6-10-rowtag${isLit ? " is-lit" : ""}${kept ? "" : " is-cut"}`}>
                  {isLit ? "lit" : kept ? "" : "cut"}
                </span>
              </div>
            );
          })}
          <div className="qw6-10-list-rail">
            <span className="qw6-10-bounds">
              {bounds.map((b, i) => (
                <span key={i}>{b}</span>
              ))}
            </span>
            <span className="qw6-10-list-u">{scene.greedy ? "greedy" : `draw ${scene.drawIdx + 1} · ${u6}`}</span>
          </div>
          {cutLine && <p className="qw6-10-cutline">{cutLine}</p>}
          <p className="qw6-10-list-note">bands = renormalised odds</p>
        </div>

        <div className="qw6-10-readout">
          <span className="qw6-10-read-main" key={readMain}>
            {readMain}
          </span>
          <span className="qw6-10-read-sub" key={readSub}>
            {readSub}
          </span>
        </div>
      </div>

      {/* Controls */}
      <p className="qw6-10-order">order: T clamp 0.05 → softmax → top-k → top-p crossing kept → renormalise</p>
      <div className="qw6-10-controls">
        <div className="qw6-10-ctl qw6-10-ctl-temp">
          <Slider
            id="qw6-10-temp"
            label="Temperature"
            min={0.05}
            max={2}
            step={0.05}
            value={scene.temp}
            onChange={(v) => update({ temp: v })}
            minLabel="0.05"
            maxLabel="2.00"
            valueText={scene.temp.toFixed(2)}
          />
        </div>

        <div className="qw6-10-ctl qw6-10-ctl-k">
          <span className="qw6-10-klabel">top-k</span>
          <div className="qw6-10-stepper">
            <button
              type="button"
              className="qw6-stepbtn"
              aria-label="Top-k, one fewer"
              disabled={scene.topK <= 1}
              onClick={() => update({ topK: scene.topK - 1 })}
            >
              −
            </button>
            <span className="qw6-10-kval">{scene.topK}</span>
            <button
              type="button"
              className="qw6-stepbtn"
              aria-label="Top-k, one more"
              disabled={scene.topK >= 6}
              onClick={() => update({ topK: scene.topK + 1 })}
            >
              +
            </button>
          </div>
          <MarginNote tone="pencil" className="qw6-10-knote">
            {scene.topK === 6 ? "all six" : `keeps ${scene.topK}`}
          </MarginNote>
        </div>

        <div className="qw6-10-ctl qw6-10-ctl-topp">
          <Slider
            id="qw6-10-topp"
            label="Top-p"
            min={0.5}
            max={1}
            step={0.05}
            value={scene.topP}
            onChange={(v) => update({ topP: v })}
            minLabel="0.50"
            maxLabel="1.00"
            valueText={scene.topP.toFixed(2)}
          />
          <MarginNote tone="pencil" className="qw6-10-note-topp">
            top-p keeps the crossing lantern
          </MarginNote>
        </div>

        <div className="qw6-10-ctl qw6-10-ctl-pick">
          <Toggle
            id="qw6-10-greedy"
            label="Pick mode"
            checked={scene.greedy}
            onChange={(v) => update({ greedy: v })}
            offText="Draw"
            onText="Greedy"
          />
          <MarginNote tone="pencil" className="qw6-10-note-pick">
            greedy skips the draw
          </MarginNote>
        </div>

        <div className="qw6-10-ctl qw6-10-ctl-draw">
          <button
            type="button"
            id="qw6-10-next-draw"
            className="qw6-10-drawbtn"
            disabled={scene.greedy}
            onClick={nextDraw}
          >
            Next draw
            <span className="qw6-10-drawbtn-val">{drawLabel}</span>
          </button>
          {scene.greedy && (
            <MarginNote tone="pencil" className="qw6-10-gust-note">
              not used in greedy
            </MarginNote>
          )}
        </div>

        <div className="qw6-10-ctl qw6-10-ctl-reset">
          <button type="button" className="qw6-10-reset" onClick={reset}>
            Reset
          </button>
        </div>
      </div>

      {/* Check strip */}
      <div className="qw6-10-check">
        <div className="qw6-10-tabs">
          <span className={`qw6-10-tab${stage === 1 ? " is-active" : ""}${stage >= 2 ? " is-stamped" : ""}`}>
            1 · draw 0.636962
            {stage >= 2 && (
              <span className="qw6-10-stamped">
                <Tick className="qw6-10-tab-tick" />
                stamped
              </span>
            )}
          </span>
          <span className={`qw6-10-tab${stage === 2 ? " is-active" : ""}${stage === 3 ? " is-stamped" : ""}`}>
            2 · greedy
            {stage === 3 && (
              <span className="qw6-10-stamped">
                <Tick className="qw6-10-tab-tick" />
                stamped
              </span>
            )}
          </span>
        </div>

        <p className="qw6-10-prompt">{STEP_PROMPT}</p>

        <div className="qw6-10-checkbtns">
          {CANONICAL.tokens.map((_, i) => {
            const locked1 = stage >= 2 && i === 1;
            const locked2 = stage === 3 && i === 0;
            const locked = locked1 || locked2;
            return (
              <button
                key={i}
                type="button"
                className={`qw6-10-cbtn${locked ? " is-locked" : ""}${i === 1 && stage === 1 ? " is-stage1" : ""}${i === 0 && stage === 2 ? " is-stage2" : ""}`}
                aria-label={`${TOKS[i]}${locked ? ", stamped" : ""}`}
                onClick={() => tapCheck(i)}
              >
                <TinyCheckLantern />
                <span className="qw6-10-cbtn-tok">{TOKS[i]}</span>
                {locked && <Tick className="qw6-10-cbtn-tick" />}
              </button>
            );
          })}
        </div>

        <div className={`qw6-10-feedback${nudge ? " is-nudge" : ""}`} key={`${stage}-${nudge ?? "clear"}-${missKey}`}>
          {stage === 1 && nudge && <p className="qw6-10-nudge">{nudge}</p>}
          {stage === 2 && (
            <>
              <p className="qw6-10-ok">
                <Tick className="qw6-10-ok-tick" />
                <span>{STEP1_OK}</span>
              </p>
              <p className="qw6-10-next">{STEP1_NEXT}</p>
              {nudge && <p className="qw6-10-nudge">{nudge}</p>}
            </>
          )}
          {stage === 3 && (
            <p className="qw6-10-reveal">
              <Tick className="qw6-10-ok-tick" />
              <span>{STEP2_OK}</span>
            </p>
          )}
        </div>
      </div>

      <Live msg={msg} />

      <div className="qw6-prose">
        <p className="qw6-para">
          Six sky lanterns rise over the lane, one per candidate, each carrying a band as wide as its
          probability. Temperature divides the logits before softmax: low T sharpens, high T flattens. Top-k
          keeps the best k. Top-p walks best-first and keeps the lantern that carries the mass past p, then
          renormalises. The first draw from the seeded stream lights its band; greedy lights the widest. At T
          0.70, top-p 0.90 keeps " stall", " gate" and " ledger" at 0.613, 0.260 and 0.127.
        </p>
      </div>

      <div className="qw6-code-wrap">
        <CodeBlock label="6.0_sampling.py" code={PY_SAMPLING} output={OUT_SAMPLING} />
      </div>
    </div>
  );
}
