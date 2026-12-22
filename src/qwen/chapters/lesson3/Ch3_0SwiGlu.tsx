import { useMemo, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { QWEN25_7B, TINY, fmt, silu } from "../../data";
import {
  CHECK_30,
  INITIAL_30,
  LanternIcon,
  MintTick,
  NUDGES_30,
  REVEAL_30,
  RoughPaths,
  UP,
  fmtSigned,
  type CheckOption30,
} from "./parts";
import "./lesson.css";

const S30_CODE = `import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

T, d, h = 5, 64, 176
rng = np.random.default_rng(0)
Wg, Wu, Wd = (rng.normal(scale=0.1, size=s) for s in ((d, h), (d, h), (h, d)))
x = rng.normal(size=(T, d))                        # 5 tokens, 64 numbers
gate = silu(x @ Wg)                                # (5, 176)
up = x @ Wu                                        # (5, 176)
y = (gate * up) @ Wd                               # (5, 64)
print(gate.shape, y.shape, "params:", Wg.size + Wu.size + Wd.size)
print("first row[:3]:", np.round(y[0, :3], 3).tolist())`;

const S30_OUTPUT = `(5, 176) (5, 64) params: 33792
first row[:3]: [-0.289, 0.452, 0.277]`;

const MAX_PRODUCT = silu(4) * UP;

export default function Ch3_0SwiGlu() {
  const [z, setZ] = useState(-1);
  const [picked, setPicked] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(INITIAL_30);
  const revealRef = useRef<HTMLDivElement>(null);

  const gate = silu(z);
  const product = gate * UP;
  const zText = fmtSigned(z, 1);
  const gateText = fmtSigned(gate, 3);
  const productText = fmtSigned(product, 3);

  const gateGlow = Math.min(1, Math.abs(gate) / silu(4));
  const pointerDeg = -70 + ((z + 4) / 8) * 140;
  const outGlow = Math.min(1, Math.abs(product) / MAX_PRODUCT);
  const isNeg = product < 0;

  const paths = useMemo(
    () => ({
      eave: roughLine(6, 22, 594, 24, {
        seed: "qw3-30-eave",
        stroke: "#8a6a2f",
        strokeWidth: 8,
        roughness: 1.2,
      }),
      eaveEdge: roughLine(6, 31, 594, 32, {
        seed: "qw3-30-eave-edge",
        stroke: "#6e5624",
        strokeWidth: 1.4,
        roughness: 1.6,
      }),
      gateGarland: roughLine(2, 4, 298, 4, {
        seed: "qw3-30-gate-garland",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.4,
      }),
      upGarland: roughLine(2, 4, 298, 4, {
        seed: "qw3-30-up-garland",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.4,
      }),
      dimmer: roughEllipse(48, 48, 58, 58, {
        seed: "qw3-30-dimmer",
        stroke: "#7a5a20",
        strokeWidth: 2.2,
        roughness: 1.2,
        fill: "#c9973f",
      }),
      product: roughEllipse(60, 60, 96, 96, {
        seed: "qw3-30-product",
        stroke: "#7a5a20",
        strokeWidth: 2.4,
        roughness: 1.5,
      }),
      row: roughLine(4, 6, 596, 6, {
        seed: "qw3-30-row",
        stroke: "#8a6a2f",
        strokeWidth: 4,
        roughness: 1.4,
      }),
    }),
    []
  );

  const onSlide = (v: number) => {
    const g = silu(v);
    const p = g * UP;
    setZ(v);
    setLive(`z = ${fmtSigned(v, 1)}. SiLU gate ${fmtSigned(g, 3)}. Product ${fmtSigned(p, 3)}.`);
  };

  const onReset = () => {
    setZ(-1);
    setLive("z = −1.0. SiLU gate −0.269. Product −0.403.");
  };

  const onPick = (opt: CheckOption30) => {
    setPicked(opt.key);
    if (opt.correct) {
      setSolved(true);
      setFeedback(REVEAL_30);
      setLive(REVEAL_30);
      window.requestAnimationFrame(() => revealRef.current?.focus());
    } else {
      setSolved(false);
      const msg = NUDGES_30[opt.key] ?? "";
      setFeedback(msg);
      setLive(msg);
    }
  };

  return (
    <div className="qw3-30-wrap">
      <div className="qw3-30">
        <div className="qw3-30-eave" aria-hidden="true">
          <svg className="qw3-30-eavesvg" viewBox="0 0 600 54" preserveAspectRatio="none" focusable="false">
            <RoughPaths paths={paths.eave} />
            <RoughPaths paths={paths.eaveEdge} />
            <line x1="120" y1="15" x2="122" y2="33" className="qw3-30-eavenode" />
            <line x1="330" y1="15" x2="332" y2="33" className="qw3-30-eavenode" />
            <line x1="505" y1="16" x2="507" y2="33" className="qw3-30-eavenode" />
          </svg>
          <span className="qw3-30-eavewire is-left" />
          <span className="qw3-30-eavewire is-right" />
          <span className="qw3-30-eavelamp is-left"><LanternIcon /></span>
          <span className="qw3-30-eavelamp is-right"><LanternIcon /></span>
        </div>

        <p className="qw3-hand qw3-30-handline">Two garlands, one product, 64 output bulbs.</p>

        <div className="qw3-30-mix">
          {(["gate", "up"] as const).map((kind) => (
            <div key={kind} className={`qw3-30-garland qw3-30-${kind}`}>
              <div className="qw3-30-ghead">
                <span className="qw3-30-gname">{kind}</span>
                <span className="qw3-30-gform">
                  {kind === "gate" ? "gate = silu(z)" : "up = 1.5 (fixed)"}
                </span>
              </div>
              <div className="qw3-30-gstring" aria-hidden="true">
                <svg viewBox="0 0 300 8" preserveAspectRatio="none" focusable="false">
                  <RoughPaths paths={kind === "gate" ? paths.gateGarland : paths.upGarland} />
                </svg>
              </div>
              <div className="qw3-30-lanternrow">
                {Array.from({ length: 8 }, (_, i) => {
                  const probe = i === 0;
                  const gateProbe = probe && kind === "gate";
                  const style: CSSProperties | undefined = gateProbe
                    ? {
                        opacity: 0.4 + 0.6 * gateGlow,
                        filter: `drop-shadow(0 0 ${3 + gateGlow * 8}px rgba(246, 214, 74, ${0.2 + 0.6 * gateGlow}))`,
                      }
                    : undefined;
                  return (
                    <span
                      key={i}
                      className={`qw3-30-lantern${probe ? " is-probe" : ""}${i >= 6 ? " is-extra" : ""}${
                        gateProbe && gate < 0 ? " is-neg" : ""
                      }`}
                      style={style}
                    >
                      <LanternIcon />
                      {gateProbe && gate < 0 ? (
                        <span className="qw3-30-probering" aria-hidden="true" />
                      ) : null}
                      {gateProbe && gate < 0 ? (
                        <span className="qw3-30-lampminus" aria-hidden="true">−</span>
                      ) : null}
                    </span>
                  );
                })}
                <span className="qw3-30-more qw3-30-morewide">
                  {`+${TINY.hidden - 8} more · ${TINY.hidden} hidden`}
                </span>
                <span className="qw3-30-more qw3-30-morenarrow">{`+${TINY.hidden - 6} more`}</span>
              </div>
            </div>
          ))}

          <div className="qw3-30-pairtag">
            <span className="qw3-30-bracket" aria-hidden="true" />
            <span className="qw3-30-unit0">unit 0</span>
            <span className="qw3-30-pairtext">{`one hidden unit of ${TINY.hidden}`}</span>
          </div>

          <div className="qw3-30-dimcol">
            <div className="qw3-30-wheel">
              <svg viewBox="0 0 96 100" className="qw3-30-wheelsvg" aria-hidden="true" focusable="false">
                <path d="M14 74 A 42 42 0 0 1 82 74" className="qw3-30-arc" />
                <RoughPaths paths={paths.dimmer} />
                <circle cx="48" cy="48" r="26.5" className="qw3-30-wheelcap" />
                <circle cx="48" cy="48" r="19" className="qw3-30-wheelslot" />
                <g
                  className="qw3-30-pointergroup"
                  style={{ "--qw3-rot": `${pointerDeg}deg` } as CSSProperties}
                >
                  <line x1="48" y1="48" x2="48" y2="21" className="qw3-30-pointer" />
                  <circle cx="48" cy="23.5" r="4" className="qw3-30-pointerknob" />
                </g>
                <circle cx="48" cy="48" r="4.6" className="qw3-30-wheelpin" />
                <text x="8" y="95" className="qw3-30-dialmark">−</text>
                <text x="80" y="95" className="qw3-30-dialmark">+</text>
              </svg>
              <span className="qw3-30-wlabel">SiLU dimmer</span>
            </div>
            <svg className="qw3-30-note-arrow" viewBox="0 0 36 18" aria-hidden="true" focusable="false">
              <path d="M2 4 C 11 2, 22 5, 31 12" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
              <path d="M23 12.5 L31.5 12.6 L27.4 6" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <MarginNote tone="pencil" className="qw3-30-wnote">
              SiLU dims; keeps negatives
            </MarginNote>
            <div className="qw3-30-dimchips">
              <span className="qw3-30-chip">{`z = ${zText}`}</span>
              <span className="qw3-30-chip">{`silu(z) = ${gateText}`}</span>
              <span className="qw3-30-chip">up = 1.5</span>
              <span className={`qw3-30-chip${isNeg ? " is-neg" : ""}`}>{`gate × up = ${productText}`}</span>
            </div>
          </div>

          <div className={`qw3-30-prodcol${isNeg ? " is-neg" : ""}`}>
            <span className="qw3-30-plabel">product = gate × up</span>
            <div className="qw3-30-pbulb">
              <span className="qw3-30-phook" aria-hidden="true" />
              <span
                className="qw3-30-pglow"
                style={{ opacity: 0.22 + 0.78 * outGlow }}
                aria-hidden="true"
              />
              <svg className="qw3-30-pring" viewBox="0 0 120 120" aria-hidden="true" focusable="false">
                <RoughPaths paths={paths.product} />
              </svg>
              <span className="qw3-30-pval">{productText}</span>
              {isNeg ? (
                <span className="qw3-30-pminus" aria-hidden="true">
                  <span className="qw3-30-pminusmark">−</span>
                </span>
              ) : null}
            </div>
          </div>
        </div>

        <p className="qw3-30-hidden">
          {`176 hidden units · ${fmt(QWEN25_7B.hidden)} on 7B`}
        </p>

        <div className="qw3-30-lower">
          <div className="qw3-30-rail">
          <div className="qw3-30-railbar" aria-hidden="true">
            <svg viewBox="0 0 600 12" preserveAspectRatio="none" focusable="false">
              <RoughPaths paths={paths.row} />
            </svg>
          </div>
          <div className="qw3-30-railtop">
            <span className="qw3-30-railbulbs">64 output bulbs</span>
            <span className="qw3-30-railnote">each bulb = one output slot</span>
            <span className={`qw3-30-railval${isNeg ? " is-neg" : ""}`}>{productText}</span>
          </div>
          <div className="qw3-30-bulbs" aria-hidden="true">
            {Array.from({ length: 64 }, (_, i) => (
              <span
                key={i}
                className={`qw3-30-bulb${isNeg ? " is-neg" : ""}`}
                style={{ opacity: 0.24 + 0.76 * outGlow }}
              />
            ))}
          </div>
          <div className="qw3-30-slip">
            <span className="qw3-30-slipmono">y = (gate × up) @ Wd → (5, 64)</span>
            <span className="qw3-30-slipmono">first row[:3] = [−0.289, 0.452, 0.277]</span>
            <span className="qw3-30-slipnote">
              {`${fmt(TINY.layerSwiGLU)} params = 3 × ${TINY.dModel} × ${TINY.hidden}`}
            </span>
          </div>
        </div>

        <div className="qw3-30-controls">
          <div className="qw3-30-sliderbox">
            <div className="qw3-30-slider">
              <Slider
                id="qw3-30-z"
                label="Probe hidden unit z"
                min={-4}
                max={4}
                step={0.1}
                value={z}
                onChange={onSlide}
                minLabel="−4"
                maxLabel="4"
                valueText={`z ${zText}`}
              />
            </div>
            <button type="button" className="doodle-btn qw3-30-reset" onClick={onReset}>
              Reset
            </button>
          </div>
          <div className="qw3-30-chips">
            <span className="qw3-30-chip">{`z = ${zText}`}</span>
            <span className="qw3-30-chip">{`silu(z) = ${gateText}`}</span>
            <span className="qw3-30-chip">up = 1.5</span>
            <span className={`qw3-30-chip${isNeg ? " is-neg" : ""}`}>{`gate × up = ${productText}`}</span>
          </div>
        </div>
        </div>

        <div className="qw3-30-check">
          <div className="qw3-30-checkhead">
            <p className="qw3-30-prompt">
              Up is fixed at 1.5. Tap the product bulb that is negative at z = −1.
            </p>
            <span className="qw3-30-checkhand" aria-hidden="true">which product bulb?</span>
          </div>
          <div className="qw3-30-checkrail">
            {CHECK_30.map((opt) => {
              const isHit = solved && opt.correct;
              return (
                <button
                  key={opt.key}
                  type="button"
                  className={`qw3-30-opt${picked === opt.key ? " is-picked" : ""}${
                    isHit ? " is-hit" : ""
                  }`}
                  aria-label={opt.aria}
                  onClick={() => onPick(opt)}
                >
                  <span className="qw3-30-optwire" aria-hidden="true" />
                  <span className="qw3-30-optbulb" aria-hidden="true">
                    <span className="qw3-30-optval">{opt.label}</span>
                    {isHit ? <MintTick className="qw3-30-opttick" /> : null}
                  </span>
                </button>
              );
            })}
          </div>
          <div
            className={`qw3-30-feedback${solved ? " is-hit" : picked ? " is-miss" : ""}`}
            ref={revealRef}
            tabIndex={-1}
          >
            {feedback ? (
              <>
                {solved ? <MintTick className="qw3-feedback-tick" /> : null}
                <span>{feedback}</span>
              </>
            ) : null}
          </div>
        </div>

        <p className="qw3-body qw3-30-body">
          Tiny Qwen sends 5 token rows into twin garlands. Gate passes through a SiLU dimmer; up
          stays linear. The pair multiplies, then <Py>Wd</Py> gathers all 176 products into 64
          outputs.
        </p>

        <p className="qw3-body qw3-30-body">
          SiLU keeps small negatives: silu(−1) ≈ −0.269, so at up = 1.5 the product is −0.403. Three
          matrices, 33,792 weights, no biases.
        </p>

        <div className="qw3-30-code">
          <CodeBlock code={S30_CODE} label="3.0_swiglu.py" output={S30_OUTPUT} />
        </div>

        <p className="qw3-bridge">Next: brass weights on Q, K and V.</p>

        <p className="qw3-sr" aria-live="polite">{live}</p>
      </div>
    </div>
  );
}
