import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import {
  ACTIVE_CHIP_41,
  CARRIER_PCT_41,
  SOLVED_ANN_41,
  STOPS_41,
  SWITCHES_41,
  switch41,
  RoughPaths,
  Tick,
  type ChipKey,
  type Live,
} from "./parts";
import { roughEllipse } from "../../../lib/rough";
import "./lesson.css";

const S4_1 = `import numpy as np

eps = 1e-6
def rmsnorm(z, w):
    return z / np.sqrt((z ** 2).mean(-1, keepdims=True) + eps) * (1 + w)

def gemma_layer(x, attn, mlp, n_in, n_post_a, n_pre_f, n_post_f):
    x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)       # attention sandwich
    x = x + rmsnorm(mlp(rmsnorm(x, n_pre_f)), n_post_f)     # GeGLU sandwich
    return x

rng = np.random.default_rng(0)
x = rng.normal(size=(1, 5, 64))
n = {k: np.zeros(64) for k in ["in", "post_a", "pre_f", "post_f"]}
for l in range(2):
    x = gemma_layer(x, lambda z: np.tanh(z), lambda z: 0.5 * z,
                    n["in"], n["post_a"], n["pre_f"], n["post_f"])
    print(f"layer {l} rms {np.sqrt((x ** 2).mean(-1)).mean():.3f}")
x = rmsnorm(x, np.zeros(64))                                # final_norm
print(x.shape, f"final rms {np.sqrt((x ** 2).mean(-1)).mean():.3f}")`;

const OUT_41 = `layer 0 rms 2.999
layer 1 rms 4.984
(1, 5, 64) final rms 1.000`;

type SwitchId = (typeof SWITCHES_41)[number]["id"];

/* Connector geometry: switch plates sit on the brick strip above the tunnel,
   collars sit on the cutaway below. Both are percentages of the rig. */
const TRACK_UNITS = 22.8;
const PLATE_X = [10, 30, 50, 70, 90];
const COLLAR_X: Record<SwitchId, number> = {
  input: (1.5 / TRACK_UNITS) * 100,
  post_attention: (3.5 / TRACK_UNITS) * 100,
  pre_feedforward: (5.5 / TRACK_UNITS) * 100,
  post_feedforward: (7.5 / TRACK_UNITS) * 100,
  final: (18.48 / TRACK_UNITS) * 100,
};

const NF_RING = roughEllipse(13, 24, 31, 54, {
  seed: "gm4-10-exit",
  stroke: "#C8462F",
  strokeWidth: 1.9,
  roughness: 1.6,
});

function Arrow() {
  return (
    <span className="gm4-1-arrow" aria-hidden="true">
      →
    </span>
  );
}

export default function Ch4_1Block() {
  const [pos, setPos] = useState(0);
  const [on, setOn] = useState<Set<string>>(() => new Set());
  const [solved, setSolved] = useState(false);
  const [lastWrong, setLastWrong] = useState<SwitchId | null>(null);
  const [scene, setScene] = useState<Live>({
    text: "Stop 0 of 5: x (1, 5, 64) enters at the mouth.",
    seq: 0,
  });
  const [check, setCheck] = useState<Live>({ text: "", seq: 0 });

  const sayScene = (text: string) => setScene((s) => ({ text, seq: s.seq + 1 }));
  const sayCheck = (text: string) => setCheck((c) => ({ text, seq: c.seq + 1 }));

  const step = () => {
    const next = Math.min(pos + 1, 5);
    setPos(next);
    sayScene(`Stop ${next} of 5: ${STOPS_41[next].readout}.`);
  };

  const reset = () => {
    setPos(0);
    sayScene("Reset: stop 0 of 5, x (1, 5, 64) enters at the mouth.");
  };

  const flip = (id: SwitchId) => {
    const wasOn = on.has(id);
    const next = new Set(on);
    if (wasOn) next.delete(id);
    else next.add(id);
    setOn(next);

    if (wasOn) {
      if (lastWrong === id) setLastWrong(null);
      if (solved) sayCheck(SOLVED_ANN_41);
      return;
    }
    if (id === "final") {
      setSolved(true);
      setLastWrong(null);
      sayCheck(SOLVED_ANN_41);
      return;
    }
    if (solved) {
      sayCheck(SOLVED_ANN_41);
      return;
    }
    setLastWrong(id);
    sayCheck(switch41(id).live ?? "");
  };

  const collar = (bay: 0 | 1, k: number, name: string, linkId: SwitchId) => (
    <div
      key={`c${bay}-${k}`}
      className={`gm4-1-item gm4-1-collaritem${on.has(linkId) ? " gm4-1-linked" : ""}`}
      data-collar={name}
    >
      <span className="gm4-1-ring" aria-hidden="true" />
      <span className="gm4-1-lbl">{name}</span>
    </div>
  );

  const station = (bay: 0 | 1, k: number, name: string) => (
    <div key={`s${bay}-${k}`} className="gm4-1-item gm4-1-stationitem">
      <span className="gm4-1-alcove" aria-hidden="true">
        <i />
      </span>
      <span className="gm4-1-lbl gm4-1-lbl-b">{name}</span>
    </div>
  );

  const plus = (bay: 0 | 1, k: number, hot: boolean) => (
    <div key={`p${bay}-${k}`} className={`gm4-1-item gm4-1-plusitem${hot ? " gm4-1-hot" : ""}`}>
      {hot && <span className="gm4-1-plusring" aria-hidden="true" />}
      <span className="gm4-1-plus" aria-hidden="true">
        +
      </span>
    </div>
  );

  const bayItems = (bay: 0 | 1) => [
    collar(bay, 0, "n_in", "input"),
    station(bay, 1, "attention"),
    collar(bay, 2, "n_post_a", "post_attention"),
    plus(bay, 3, pos === (bay === 0 ? 1 : 3)),
    collar(bay, 4, "n_pre_f", "pre_feedforward"),
    station(bay, 5, "GeGLU"),
    collar(bay, 6, "n_post_f", "post_feedforward"),
    plus(bay, 7, pos === (bay === 0 ? 2 : 4)),
  ];

  const rail = (bay: 0 | 1) => {
    const active = bay === 0 ? pos === 1 || pos === 2 : pos === 3 || pos === 4;
    return (
      <div key={`rail${bay}`} className="gm4-1-rail" data-bay={bay} data-active={active} aria-hidden="true">
        <svg viewBox="0 0 200 108" preserveAspectRatio="none" focusable="false">
          <path className="gm4-1-rail-line" d="M2 84 C4 42 20 24 46 24 L87.5 24 L87.5 102" />
          <path className="gm4-1-rail-head" d="M83 94 L87.5 103 L92 94" />
          <path className="gm4-1-rail-line" d="M87.5 24 C116 21 156 21 187.5 24 L187.5 102" />
          <path className="gm4-1-rail-head" d="M183 94 L187.5 103 L192 94" />
        </svg>
        {bay === 0 && (
          <span className="gm4-1-railnote gm4-hand" aria-hidden="true">
            add back to x
          </span>
        )}
      </div>
    );
  };

  const connectors = SWITCHES_41.map((s, i) => ({ id: s.id, x1: PLATE_X[i], x2: COLLAR_X[s.id] })).filter((c) =>
    on.has(c.id)
  );

  const chipHere = (key: ChipKey) => ACTIVE_CHIP_41[pos] === key;
  const chip = (key: ChipKey, label: string) => {
    const active = chipHere(key);
    return (
      <span key={key} className={`gm4-1-chip${active ? " gm4-1-chiphere" : ""}${label === "+" ? " gm4-1-chipplus" : ""}`}>
        {label}
        {active && <span className="gm4-1-heretag">carrier here</span>}
      </span>
    );
  };

  const plainChip = (label: string, k: string) => (
    <span key={`${k}-${label}`} className={`gm4-1-chip${label === "+" ? " gm4-1-chipplus" : ""}`}>
      {label}
    </span>
  );

  const pass1Band = pos <= 2;
  const pass2Band = pos >= 3;

  return (
    <div className="gm4-scene gm4-1">
      <p className="gm4-handline">Roll the row through both layers.</p>

      <div className="gm4-1-rig">
        <div className="gm4-1-controls">
          <div className="gm4-1-btns">
            <button type="button" className="doodle-btn gm4-1-btn" onClick={step} disabled={pos === 5}>
              Step
            </button>
            <button type="button" className="doodle-btn gm4-1-btn gm4-1-reset" onClick={reset} disabled={pos === 0}>
              Reset
            </button>
          </div>
          <span className="gm4-1-readout">
            stop {pos} of 5 · {STOPS_41[pos].readout}
          </span>
        </div>

        <div className="gm4-1-tunnel" data-pos={pos}>
          <div className="gm4-1-topwall">
            <span className="gm4-1-bayhead gm4-1-bayhead-0" aria-hidden="true">
              layer 0
            </span>
            <span className="gm4-1-bayhead gm4-1-bayhead-1" aria-hidden="true">
              layer 1
            </span>
            <span key={pos} className="gm4-1-eq">
              {STOPS_41[pos].eq}
            </span>
          </div>
          <div className="gm4-1-cut">
            <div className="gm4-1-track">
              <div className="gm4-1-mouth">
                <span className="gm4-1-brasstag gm4-hand">mouth</span>
                <span className="gm4-1-arch" aria-hidden="true" />
              </div>
              {bayItems(0)}
              <div className="gm4-1-pier" aria-hidden="true" />
              {bayItems(1)}
              <div className="gm4-1-exit">
                <div className="gm4-1-exitcol gm4-1-nfcol">
                  <div
                    className={`gm4-1-item gm4-1-collaritem${on.has("final") ? " gm4-1-linked" : ""}`}
                    data-collar="n_f"
                  >
                    <span className="gm4-1-ring" aria-hidden="true" />
                    <RoughPaths paths={NF_RING} viewBox="0 0 26 48" className="gm4-1-nfring" />
                    <span className="gm4-1-lbl">n_f</span>
                  </div>
                  <span className="gm4-1-finaltag gm4-hand">final_norm</span>
                </div>
                <div className="gm4-1-exitcol gm4-1-outcol">
                  <span className="gm4-1-tray" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                    <i />
                    <i />
                  </span>
                  <span className="gm4-1-outlbl">out (1, 5, 64)</span>
                </div>
              </div>
            </div>
            <div className="gm4-1-floor" aria-hidden="true" />
            <div className="gm4-1-plinth" aria-hidden="true" />
            {rail(0)}
            {rail(1)}
            <span className="gm4-1-nochalk" aria-hidden="true">
              no add here
            </span>
            <div className="gm4-1-carrier" style={{ left: `${CARRIER_PCT_41[pos]}%` }} aria-hidden="true">
              <span className="gm4-1-cticks">
                <i />
                <i />
                <i />
                <i />
                <i />
              </span>
              <span className="gm4-1-ctag">x (1, 5, 64)</span>
            </div>
          </div>
        </div>

        <div className="gm4-1-switchwrap">
          <div className="gm4-1-switchbrick">
            {SWITCHES_41.map((s) => {
              const isOn = on.has(s.id);
              const showNudge = !solved && lastWrong === s.id && isOn && s.nudge;
              return (
                <div key={s.id} className="gm4-1-switchitem" data-on={isOn}>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={isOn}
                    aria-label={`${s.label} norm switch`}
                    className={`gm4-1-switch${isOn ? " gm4-1-switch-on" : ""}`}
                    onClick={() => flip(s.id)}
                  >
                    <span className="gm4-1-plate" aria-hidden="true">
                      <span className="gm4-1-lever" />
                      {solved && s.id === "final" && <Tick className="gm4-1-switchtick" />}
                    </span>
                    <span className="gm4-1-switchlabel">{s.label}</span>
                    <span className="gm4-1-switchstate">{isOn ? "on" : "off"}</span>
                  </button>
                  {isOn && <span className="gm4-1-callout">{s.callout}</span>}
                  {showNudge && (
                    <span className="gm4-1-platenudge gm4-hand" aria-hidden="true">
                      {s.nudge}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="gm4-1-conns" aria-hidden="true">
          {connectors.map((c) => (
            <span className="gm4-1-conn" key={c.id}>
              <i className="gm4-1-conn-v1" style={{ left: `${c.x1}%` }} />
              <i
                className="gm4-1-conn-h"
                style={{ left: `${Math.min(c.x1, c.x2)}%`, width: `${Math.abs(c.x1 - c.x2)}%` }}
              />
              <i className="gm4-1-conn-v2" style={{ left: `${c.x2}%` }} />
              <i className="gm4-1-conn-dot" style={{ left: `${c.x2}%` }} />
            </span>
          ))}
        </div>

        {/* ≤350px: two passes of chips around a roller bend */}
        <div className="gm4-1-passes">
          <div className="gm4-1-bandhead">
            <span className="gm4-1-passlbl">layer 0</span>
            {pass1Band && <span className="gm4-1-chalk">{STOPS_41[pos].eq}</span>}
          </div>
          <div className="gm4-1-chiprow">
            {chip("mouth", "mouth")}
            <Arrow />
            {plainChip("n_in", "p1")}
            <Arrow />
            {plainChip("attention", "p1")}
            <Arrow />
            {plainChip("n_post_a", "p1")}
            <Arrow />
            {chip("add1", "+")}
            <Arrow />
            {plainChip("n_pre_f", "p1")}
            <Arrow />
            {plainChip("GeGLU", "p1")}
            <Arrow />
            {plainChip("n_post_f", "p1")}
            <Arrow />
            {chip("add2", "+")}
          </div>
          <div className="gm4-1-bendrow">
            <span className="gm4-1-bend">
              <svg viewBox="0 0 46 30" aria-hidden="true" focusable="false">
                <path
                  d="M4 4 C4 20 20 26 40 26"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <circle cx="12" cy="18" r="4" fill="#cfd3d4" stroke="#5c5650" strokeWidth="1.4" />
                <circle cx="24" cy="24" r="4" fill="#cfd3d4" stroke="#5c5650" strokeWidth="1.4" />
                <path d="M36 21 L42 26 L35 29" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <MarginNote tone="pencil" className="gm4-1-bendnote">
                roller bend
              </MarginNote>
            </span>
          </div>
          <div className="gm4-1-bandhead">
            {pass2Band ? <span className="gm4-1-chalk">{STOPS_41[pos].eq}</span> : <span className="gm4-1-passlbl">layer 1</span>}
          </div>
          <div className="gm4-1-chiprow">
            {plainChip("n_in", "p2")}
            <Arrow />
            {plainChip("attention", "p2")}
            <Arrow />
            {plainChip("n_post_a", "p2")}
            <Arrow />
            {chip("add1b", "+")}
            <Arrow />
            {plainChip("n_pre_f", "p2")}
            <Arrow />
            {plainChip("GeGLU", "p2")}
            <Arrow />
            {plainChip("n_post_f", "p2")}
            <Arrow />
            {chip("add2b", "+")}
            <Arrow />
            {plainChip("n_f", "p2")}
            <Arrow />
            {chip("out", "out (1, 5, 64)")}
          </div>
        </div>

        {/* ≤280px: three labelled brick bands */}
        <div className="gm4-1-bands">
          <div className="gm4-1-band">
            <div className="gm4-1-bandhead">
              <span className="gm4-1-passlbl">Layer 0</span>
              {pos <= 2 && <span className="gm4-1-chalk">{STOPS_41[pos].eq}</span>}
            </div>
            <div className="gm4-1-bandrow">
              {chip("mouth", "mouth")}
            </div>
            <div className="gm4-1-bandrow">
              {plainChip("n_in", "b0")}
              <Arrow />
              {plainChip("attention", "b0")}
              <Arrow />
              {plainChip("n_post_a", "b0")}
              <Arrow />
              {chip("add1", "+")}
            </div>
            <div className="gm4-1-bandrow">
              {plainChip("n_pre_f", "b0")}
              <Arrow />
              {plainChip("GeGLU", "b0")}
              <Arrow />
              {plainChip("n_post_f", "b0")}
              <Arrow />
              {chip("add2", "+")}
            </div>
          </div>
          <div className="gm4-1-band">
            <div className="gm4-1-bandhead">
              <span className="gm4-1-passlbl">Layer 1</span>
              {pass2Band && <span className="gm4-1-chalk">{STOPS_41[pos].eq}</span>}
            </div>
            <div className="gm4-1-bandrow">
              {plainChip("n_in", "b1")}
              <Arrow />
              {plainChip("attention", "b1")}
              <Arrow />
              {plainChip("n_post_a", "b1")}
              <Arrow />
              {chip("add1b", "+")}
            </div>
            <div className="gm4-1-bandrow">
              {plainChip("n_pre_f", "b1")}
              <Arrow />
              {plainChip("GeGLU", "b1")}
              <Arrow />
              {plainChip("n_post_f", "b1")}
              <Arrow />
              {chip("add2b", "+")}
            </div>
          </div>
          <div className="gm4-1-band">
            <div className="gm4-1-bandhead">
              <span className="gm4-1-passlbl">Exit</span>
              {pos === 5 && <span className="gm4-1-chalk">{STOPS_41[pos].eq}</span>}
            </div>
            <div className="gm4-1-bandrow">
              {plainChip("n_f", "b2")}
              <Arrow />
              {chip("out", "out (1, 5, 64)")}
            </div>
          </div>
        </div>
      </div>

      <div className="gm4-sr" aria-live="polite" aria-atomic="true">
        <span key={scene.seq}>{scene.text}</span>
      </div>

      <section className="gm4-1-check" aria-label="Check yourself: the norm outside a single layer">
        <p className="gm4-1-prompt">Flip the one switch whose norm is not inside a single layer.</p>
        <div className="gm4-1-feedback">
          {solved ? (
            <p className="gm4-1-reveal">
              <strong>final</strong>: <Py>final_norm</Py> comes after both layers and no add follows it. The other four —{" "}
              <Py>input_layernorm</Py>, <Py>post_attention_layernorm</Py>, <Py>pre_feedforward_layernorm</Py>,{" "}
              <Py>post_feedforward_layernorm</Py> — live inside each layer.
            </p>
          ) : lastWrong && on.has(lastWrong) ? (
            <p className="gm4-1-nudge gm4-hand">{switch41(lastWrong).nudge}</p>
          ) : null}
          <div className="gm4-sr" aria-live="polite" aria-atomic="true">
            <span key={check.seq}>{check.text}</span>
          </div>
        </div>
      </section>

      <p className="gm4-prose">
        Each layer runs two stations: attention, then GeGLU. Both are sandwiches. A pre-norm cleans the input, the
        station transforms it, a post-norm cleans the output, and the result is added back to <Py>x</Py>.
      </p>
      <p className="gm4-prose">
        Four collars per layer. After layer 1, one more norm, <Py>final_norm</Py>, cleans the row; nothing is added. Toy
        RMS: 2.999, then 4.984, then 1.000 at the exit.
      </p>

      <CodeBlock code={S4_1} label="block.py" output={OUT_41} className="gm4-code" />
      <p className="gm4-codenote">
        <Py>x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)</Py> is the attention sandwich: pre-norm feeds attention,
        post-norm wraps its output before the add back to <Py>x</Py>. <Py>x = rmsnorm(x, np.zeros(64))</Py> is{" "}
        <Py>final_norm</Py>: it runs after the stack, and no residual follows it; <Py>np.zeros(64)</Py> is the
        zero-initialised <Py>n_f</Py> so <Py>(1 + w)</Py> is 1.
      </p>
      <p className="gm4-bridge">Clean rows leave the lehr. Next: the exit door scores from the same catalog.</p>
    </div>
  );
}
