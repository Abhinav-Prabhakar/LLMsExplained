import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Slider } from "../../../components/Slider";
import { Sketch } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, softmaxAt } from "../../data";
import {
  RightStamp,
  TAG_CHECK,
  TAG_CORRECT,
  TAG_NUDGES,
  TAG_REVEAL,
  lossAt,
} from "./parts";
import "./lesson.css";

const PIN_RAW = softmaxAt(1)[0];
const PIN_P = Number(PIN_RAW.toFixed(6)); // 0.448392
const PIN_LOSS = -Math.log(PIN_RAW);
const PIN_LOSS_6 = PIN_LOSS.toFixed(6); // 0.802088
const DEFAULT_P = 0.4484;
const RESET_TEXT = `p ${DEFAULT_P.toFixed(3)}, loss ${lossAt(DEFAULT_P).toFixed(3)}, ppl ${(1 / DEFAULT_P).toFixed(2)}`;

const BEAM_PATHS = [
  ...roughLine(2, 13, 606, 11, { seed: "qw5-loss-beam", stroke: "#23201c", strokeWidth: 2, roughness: 1.5 }),
  ...roughLine(4, 8, 604, 7, { seed: "qw5-loss-beam-top", stroke: "#6e675e", strokeWidth: 1, roughness: 1.3 }),
  ...roughLine(4, 27, 604, 25, { seed: "qw5-loss-beam-bot", stroke: "#23201c", strokeWidth: 1.4, roughness: 1.5 }),
  ...roughLine(48, 15, 132, 15, { seed: "qw5-loss-beam-grain-a", stroke: "#6e675e", strokeWidth: 1, roughness: 1.6 }),
  ...roughLine(300, 18, 402, 18, { seed: "qw5-loss-beam-grain-b", stroke: "#6e675e", strokeWidth: 1, roughness: 1.6 }),
];

const PIN_PATHS = [
  ...roughEllipse(36, 26, 38, 30, { seed: "qw5-loss-pin", stroke: "#23201c", strokeWidth: 2, roughness: 1.1 }),
  ...roughEllipse(36, 26, 22, 18, { seed: "qw5-loss-pin-cap", stroke: "#23201c", strokeWidth: 1.4, roughness: 1 }),
  ...roughLine(36, 41, 38, 64, { seed: "qw5-loss-pin-needle", stroke: "#23201c", strokeWidth: 2, roughness: 1 }),
];

const STRING_PATHS = roughLine(4, 2, 4, 98, {
  seed: "qw5-loss-string",
  stroke: "#23201c",
  strokeWidth: 2,
  roughness: 1.1,
});

const TAG_PATHS = roughRect(3, 4, 98, 66, {
  seed: "qw5-loss-tag",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.3,
});

const ARROW_PATHS = roughArrow(11, 5, 11, 52, {
  seed: "qw5-loss-arrow",
  stroke: "#2f5d8c",
  strokeWidth: 1.8,
  roughness: 1.2,
});

const CLIP_PATHS = [
  ...roughRect(6, 4, 30, 16, { seed: "qw5-loss-clip", stroke: "#23201c", strokeWidth: 1.6, roughness: 1.1 }),
  ...roughEllipse(21, 12, 14, 8, { seed: "qw5-loss-clip-ring", stroke: "#23201c", strokeWidth: 1.2, roughness: 1 }),
];

const STRIP_ROWS = ["p 0.90 → 0.105", "p 0.20 → 1.609", "p 0.448392 → 0.802"];

const CODE = `import numpy as np

logits = np.array([3.2, 2.6, 2.1, 1.5, 1.0, 0.3])
e = np.exp(logits - logits.max()); p = e / e.sum()
target = 0                                          # " stall" is the right token
dlogits = p.copy(); dlogits[target] -= 1.0          # p - onehot
loss = -np.log(p[target])
print("probs:", [f"{v:.6f}" for v in p])
print("loss:", f"{loss:.6f}", "| ppl:", f"{np.exp(loss):.2f}")
print("grad:", [f"{v:.3f}" for v in dlogits])`;

const OUTPUT = `probs: ['0.448392', '0.246083', '0.149257', '0.081914', '0.049683', '0.024672']
loss: 0.802088 | ppl: 2.23
grad: ['-0.552', '0.246', '0.149', '0.082', '0.050', '0.025']`;

export default function Ch5_0Loss() {
  const [p, setP] = useState(DEFAULT_P);
  const [pick, setPick] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [seq, setSeq] = useState(0);
  const sliderWrapRef = useRef<HTMLDivElement>(null);

  const loss = lossAt(p);
  const ppl = 1 / p;
  const latest = useRef({ p, loss, ppl });
  latest.current = { p, loss, ppl };

  const say = (text: string) => {
    setStatus(text);
    setSeq((s) => s + 1);
  };

  useEffect(() => {
    const el = sliderWrapRef.current;
    if (!el) return;
    const onRelease = () => {
      const cur = latest.current;
      say(`p ${cur.p.toFixed(3)}, loss ${cur.loss.toFixed(3)}, ppl ${cur.ppl.toFixed(2)}`);
    };
    el.addEventListener("change", onRelease);
    return () => el.removeEventListener("change", onRelease);
  }, []);

  const reset = () => {
    setP(DEFAULT_P);
    say(RESET_TEXT);
  };

  const chooseTag = (index: number) => {
    const value = TAG_CHECK[index];
    setPick(value);
    say(`${TAG_NUDGES[index]} ${TAG_REVEAL}`);
  };

  const pickIndex = pick === null ? -1 : TAG_CHECK.indexOf(pick as (typeof TAG_CHECK)[number]);
  const picked = pickIndex >= 0;
  const hit = pickIndex === TAG_CORRECT;

  return (
    <div className="qw5-loss">
      <div className="qw5-50-scene">
        <div className="qw5-50-beam" aria-hidden="true">
          <svg viewBox="0 0 608 34" preserveAspectRatio="none">
            <Sketch paths={BEAM_PATHS} />
          </svg>
        </div>

        <div className="qw5-50-top" style={{ "--qw5-loss": loss } as CSSProperties}>
          <div className="qw5-50-pinblock">
            <div className="qw5-50-pinwrap" aria-hidden="true">
              <svg className="qw5-50-pin" viewBox="0 0 72 68">
                <circle cx="36" cy="26" r="15" className="qw5-50-brass" />
                <Sketch paths={PIN_PATHS} />
              </svg>
            </div>
            <div className="qw5-50-slip">
              <span className="qw5-50-hole" aria-hidden="true" />
              <span className="qw5-50-slipmain">{`p = ${PIN_P.toFixed(6)} → ${PIN_LOSS_6}`}</span>
              <span className="qw5-50-sliptarget">{`target "${CANONICAL.tokens[CANONICAL.target]}"`}</span>
            </div>
            <MarginNote tone="pencil" className="qw5-50-pinned">
              pinned
            </MarginNote>
          </div>

          <div className="qw5-50-rig">
            <span className="qw5-50-peg" aria-hidden="true" />
            <div className="qw5-50-drop">
              <svg className="qw5-50-stringsvg" viewBox="0 0 8 100" preserveAspectRatio="none" aria-hidden="true">
                <Sketch paths={STRING_PATHS} />
              </svg>
              <div className="qw5-50-tag">
                <svg className="qw5-50-tagoutline" viewBox="0 0 104 74" preserveAspectRatio="none" aria-hidden="true">
                  <Sketch paths={TAG_PATHS} />
                </svg>
                <span className="qw5-50-eyelet" aria-hidden="true" />
                <span className="qw5-50-tagline">{`loss ${loss.toFixed(3)}`}</span>
                <span className="qw5-50-tagline">{`ppl ${ppl.toFixed(2)}`}</span>
              </div>
            </div>
            <span className="qw5-50-arrow" aria-hidden="true">
              <svg viewBox="0 0 22 58">
                <Sketch paths={ARROW_PATHS} />
              </svg>
              <em>−ln p</em>
            </span>
          </div>
        </div>

        <div className="qw5-50-counter">
          <div className="qw5-50-strip">
            <svg className="qw5-50-clip" viewBox="0 0 42 24" aria-hidden="true">
              <Sketch paths={CLIP_PATHS} />
            </svg>
            <div className="qw5-50-striprows">
              {STRIP_ROWS.map((row) => (
                <span key={row} className="qw5-50-striprow">
                  {row}
                </span>
              ))}
            </div>
          </div>
          <p className="qw5-50-readout">
            {`p = ${p.toFixed(3)} · loss = ${loss.toFixed(3)} · ppl = ${ppl.toFixed(2)}`}
          </p>
        </div>
      </div>

      <div className="qw5-50-controls">
        <div className="qw5-50-sliderwrap" ref={sliderWrapRef}>
          <Slider
            id="qw5-loss-p"
            label="probability p"
            min={0.01}
            max={1.0}
            step={0.0001}
            value={p}
            onChange={setP}
            minLabel="0.01"
            maxLabel="1.0"
            valueText={`p ${p.toFixed(3)}`}
          />
          <div className="qw5-50-brackets" aria-hidden="true">
            <span className="qw5-50-tick" style={{ left: "19.19%" }}>
              <i />
              0.20
            </span>
            <span className="qw5-50-tick" style={{ left: "89.9%" }}>
              <i />
              0.90
            </span>
          </div>
        </div>
        <button type="button" className="doodle-btn qw5-50-reset" onClick={reset}>
          Reset to p 0.448
        </button>
      </div>

      <div className="qw5-50-check">
        <p className="qw5-50-prompt">Tap the tear-off tag that reads the surprise for p = 0.20.</p>
        <div className="qw5-50-twine" aria-hidden="true">
          <span className="qw5-50-twinelabel">p = 0.20</span>
        </div>
        <div className="qw5-50-tags" role="group" aria-label="Tear-off surprise tags">
          {TAG_CHECK.map((value, idx) => {
            const isHit = pick === value && idx === TAG_CORRECT;
            return (
              <button
                key={value}
                type="button"
                className={`qw5-50-tagbtn${isHit ? " qw5-is-hit" : ""}`}
                aria-label={`Tear-off tag ${value}: the surprise for p = 0.20`}
                aria-pressed={pick === value}
                onClick={() => chooseTag(idx)}
              >
                <span className="qw5-50-perf" aria-hidden="true" />
                <span className="qw5-50-tagbtnval">{value}</span>
                {isHit && <RightStamp className="qw5-50-tagstamp" />}
              </button>
            );
          })}
        </div>
        {picked && (
          <div className="qw5-50-feedback">
            <p className={hit ? "qw5-fb qw5-fb-hit" : "qw5-fb qw5-fb-miss"}>
              {TAG_NUDGES[pickIndex]}
            </p>
            <p className="qw5-reveal">{TAG_REVEAL}</p>
          </div>
        )}
      </div>

      <p role="status" aria-live="polite" aria-atomic="true" className="qw5-sr">
        <span key={seq}>{status}</span>
      </p>

      <div className="qw5-prose">
        <p>
          Cross-entropy turns the share Qwen gave the right token into a price: minus the natural log of that
          probability. A likely bid keeps the string short and the tag high; a long shot lets it hang low. The pin
          holds the canonical bid, <Py>p 0.448392</Py>. Perplexity is e raised to the loss, the same surprise without the
          logarithm. On the logits, the loss's slope is <Py>p minus one-hot</Py>: the target takes a negative share, every
          other token keeps its probability. Next: blame rides that slope back.
        </p>
      </div>

      <CodeBlock code={CODE} label="5.0_credit.py" output={OUTPUT} className="qw5-code" />
    </div>
  );
}
