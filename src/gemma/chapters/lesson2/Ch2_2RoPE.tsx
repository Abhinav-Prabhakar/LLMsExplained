import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY } from "../../data";
import {
  CHECK_K,
  CHECK_SEAT,
  f4,
  f5,
  numpyVec,
  PAIR0,
  PAIRK,
  pointerDeg,
  rotate2,
  RoughPaths,
  ropeAnnouncement,
  SEAT_DOTS,
  stepFor,
  Tick,
} from "./parts";
import "./lesson.css";

const ROPE_CODE = `import numpy as np

D, theta = 16, 10000
def rotate(v, pos, pair=1):
    ang = pos * theta ** (-2 * pair / D)       # pair 1 = dimensions 2 and 3
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q = np.array([1.0, 0.0])
k = np.array([0.8, 0.6])
print(f"step {theta ** (-2 / D):.5f}")
print("q@2", np.round(rotate(q, 2), 4), "k@5", np.round(rotate(k, 5), 4))
for qp, kp in [(2, 5), (2, 12), (9, 12)]:
    print(qp, kp, f"{rotate(q, qp) @ rotate(k, kp):.4f}")`;

const ROPE_OUT = `step 0.31623
q@2 [0.8066 0.5911] k@5 [-0.6082  0.7938]
2 5 -0.0214
2 12 -0.7874
9 12 -0.0214`;

const THETA_LABEL = `θ = ${String(TINY.ropeTheta).replace(/\B(?=(\d{3})+(?!\d))/g, ",")}`;
const SEATS = Array.from({ length: 16 }, (_, i) => i);
const INITIAL_STATUS = ropeAnnouncement(1, 2, 5);

type RopeFeedback = "none" | "reveal" | "nudge";

export default function Ch2_2RoPE() {
  const [pair, setPair] = useState<0 | 1>(1);
  const [qSeat, setQSeat] = useState(2);
  const [kSeat, setKSeat] = useState(5);
  const [status, setStatus] = useState({ msg: INITIAL_STATUS, n: 0 });
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [missed, setMissed] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<{ kind: RopeFeedback; idx: number; n: number }>({
    kind: "none",
    idx: 0,
    n: 0,
  });

  const announce = (msg: string) => setStatus((s) => ({ msg, n: s.n + 1 }));

  const art = useMemo(() => {
    const rail = [
      ...roughLine(2, 9, 598, 9, {
        seed: "gm2-22-rail-top",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.5,
      }),
      ...roughLine(2, 17, 598, 17, {
        seed: "gm2-22-rail-bottom",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.5,
      }),
    ];
    const mount = (stroke: string, key: string) => [
      ...roughEllipse(37, 37, 54, 54, {
        seed: `gm2-22-mount-${key}`,
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.4,
      }),
      ...roughLine(13, 64, 61, 64, {
        seed: `gm2-22-carriage-${key}`,
        stroke: "#8b6a35",
        strokeWidth: 2.4,
        roughness: 1.2,
      }),
      ...roughLine(37, 20, 50, 46, {
        seed: `gm2-22-prism-${key}-1`,
        stroke,
        strokeWidth: 1.8,
        roughness: 1.1,
      }),
      ...roughLine(50, 46, 24, 46, {
        seed: `gm2-22-prism-${key}-2`,
        stroke,
        strokeWidth: 1.8,
        roughness: 1.1,
      }),
      ...roughLine(24, 46, 37, 20, {
        seed: `gm2-22-prism-${key}-3`,
        stroke,
        strokeWidth: 1.8,
        roughness: 1.1,
      }),
    ];
    const pointer = (stroke: string, key: string) =>
      roughArrow(30, 30, 55, 30, {
        seed: `gm2-22-pointer-${key}`,
        stroke,
        strokeWidth: 2.4,
        roughness: 1.1,
      });
    const plate = [
      ...roughEllipse(80, 80, 140, 140, {
        seed: "gm2-22-plate",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.5,
      }),
      ...roughEllipse(80, 80, 122, 122, {
        seed: "gm2-22-plate-inner",
        stroke: "#b8ad9b",
        strokeWidth: 1.1,
        roughness: 1.1,
      }),
    ];
    const arrowQ = roughArrow(80, 80, 136, 80, {
      seed: "gm2-22-arrow-q",
      stroke: "#2f5d8c",
      strokeWidth: 2.8,
      roughness: 1.2,
    });
    const arrowK = roughArrow(80, 80, 136, 80, {
      seed: "gm2-22-arrow-k",
      stroke: "#23201c",
      strokeWidth: 2.8,
      roughness: 1.2,
    });
    const testRail = [
      ...roughRect(2, 2, 596, 112, {
        seed: "gm2-22-testrail",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.7,
      }),
      ...roughLine(18, 58, 582, 58, {
        seed: "gm2-22-testrail-line",
        stroke: "#b8ad9b",
        strokeWidth: 1.1,
        roughness: 1.1,
      }),
    ];
    const foldRail = [
      ...roughLine(10, 34, 252, 34, {
        seed: "gm2-22-fold-top",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.3,
      }),
      ...roughLine(10, 98, 252, 98, {
        seed: "gm2-22-fold-bottom",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.3,
      }),
      ...roughLine(252, 34, 272, 34, {
        seed: "gm2-22-fold-elbow-1",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.1,
      }),
      ...roughLine(272, 34, 272, 98, {
        seed: "gm2-22-fold-elbow-2",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.1,
      }),
      ...roughLine(272, 98, 252, 98, {
        seed: "gm2-22-fold-elbow-3",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.1,
      }),
    ];
    return {
      rail,
      mountQ: mount("#2f5d8c", "q"),
      mountK: mount("#23201c", "k"),
      pointerQ: pointer("#2f5d8c", "q"),
      pointerK: pointer("#23201c", "k"),
      plate,
      arrowQ,
      arrowK,
      testRail,
      foldRail,
    };
  }, []);

  const step = stepFor(pair);
  const qv = rotate2(PAIR0, qSeat, pair);
  const kv = rotate2(PAIRK, kSeat, pair);
  const dot = qv[0] * kv[0] + qv[1] * kv[1];
  const qDeg = pointerDeg(qSeat, pair);
  const kDeg = pointerDeg(kSeat, pair);
  const arrowQDeg = qSeat * step * (180 / Math.PI);
  const arrowKDeg =
    (Math.atan2(PAIRK[1], PAIRK[0]) * 180) / Math.PI + kSeat * step * (180 / Math.PI);
  const qLine = `q@${qSeat} ${numpyVec(qv, 4)}  angle ${f5(qSeat * step)} rad`;
  const kLine = `k@${kSeat} ${numpyVec(kv, 4)}  angle ${f5(kSeat * step)} rad`;
  const dotLine = `q·k  ${f4(dot)}`;

  const setSeats = (q: number, k: number, p: 0 | 1 = pair) => {
    const nq = Math.max(0, Math.min(15, q));
    const nk = Math.max(0, Math.min(15, k));
    setQSeat(nq);
    setKSeat(nk);
    announce(ropeAnnouncement(p, nq, nk));
  };

  const changePair = (p: 0 | 1) => {
    setPair(p);
    announce(ropeAnnouncement(p, qSeat, kSeat));
  };

  const tapSeat = (s: number) => {
    setPick(s);
    if (s === CHECK_SEAT) {
      setSolved(true);
      setMissed(null);
      setFeedback((f) => ({ kind: "reveal", idx: s, n: f.n + 1 }));
    } else {
      if (!solved) setMissed(s);
      setFeedback((f) => ({
        kind: solved ? "reveal" : "nudge",
        idx: s,
        n: f.n + 1,
      }));
    }
  };

  const seatPct = (seat: number) => `${(seat / 15) * 100}%`;
  const foldPct = (seat: number) => `${((seat % 8) / 7) * 100}%`;
  const pairDims = pair === 0 ? "0–1" : "2–3";

  return (
    <div className="gm2-22">
      <p className="gm2-hand gm2-22-hand">Step the prisms. Keep the gap.</p>

      <section className="gm2-22-stage" aria-label="Optical seat rail">
        <div className="gm2-22-head">
          <span className="gm2-22-theta gm2-mono">{THETA_LABEL}</span>
          <span className="gm2-22-step gm2-mono">
            {`pair ${pair} · step ${f5(step)} rad/seat`}
          </span>
        </div>

        <div className="gm2-22-rail-zone" aria-hidden="true">
          <div className="gm2-22-rail-inner">
            <RoughPaths
              paths={art.rail}
              className="gm2-22-rail-art"
              viewBox="0 0 600 26"
              preserveAspectRatio="none"
            />
            {SEATS.map((s) => (
              <span key={s} className="gm2-22-notch" style={{ left: seatPct(s) }}>
                <span className="gm2-22-notch-num gm2-mono">{s}</span>
              </span>
            ))}
            <div className="gm2-22-mount" style={{ left: seatPct(qSeat) }}>
              <span className="gm2-22-mount-art">
                <RoughPaths paths={art.mountQ} viewBox="0 0 74 74" />
              </span>
              <span
                className="gm2-22-pointer"
                style={{ transform: `rotate(${qDeg}deg)` }}
              >
                <RoughPaths paths={art.pointerQ} viewBox="0 0 60 60" />
              </span>
              <span className="gm2-22-degrees gm2-hand">0° 90° 180° 270°</span>
              <span className="gm2-22-mount-tag gm2-22-mount-tag--q gm2-mono">
                {`Q seat ${qSeat}`}
              </span>
            </div>
            <div className="gm2-22-mount" style={{ left: seatPct(kSeat) }}>
              <span className="gm2-22-mount-art">
                <RoughPaths paths={art.mountK} viewBox="0 0 74 74" />
              </span>
              <span
                className="gm2-22-pointer"
                style={{ transform: `rotate(${kDeg}deg)` }}
              >
                <RoughPaths paths={art.pointerK} viewBox="0 0 60 60" />
              </span>
              <span className="gm2-22-degrees gm2-hand">0° 90° 180° 270°</span>
              <span className="gm2-22-mount-tag gm2-22-mount-tag--k gm2-mono">
                {`K seat ${kSeat}`}
              </span>
            </div>
          </div>
        </div>

        <div className="gm2-22-fold-zone" aria-hidden="true">
          <div className="gm2-22-fold-rail">
            <RoughPaths
              paths={art.foldRail}
              className="gm2-22-fold-art"
              viewBox="0 0 280 128"
              preserveAspectRatio="none"
            />
            {[0, 1].map((row) => (
              <div
                key={row}
                className={`gm2-22-fold-row gm2-22-fold-row--${row === 0 ? "top" : "bottom"}`}
              >
                {Array.from({ length: 8 }, (_, j) => row * 8 + j).map((s) => (
                  <span
                    key={s}
                    className="gm2-22-fold-notch gm2-mono"
                    style={{ left: foldPct(s) }}
                  >
                    {s}
                  </span>
                ))}
                {(qSeat <= 7 ? 0 : 1) === row && (
                  <span
                    className="gm2-22-fold-mount gm2-22-fold-mount--q gm2-mono"
                    style={{ left: foldPct(qSeat) }}
                  >
                    <span className="gm2-22-fold-icon">
                      <RoughPaths paths={art.mountQ} viewBox="0 0 74 74" />
                    </span>
                    {`Q ${qSeat}`}
                  </span>
                )}
                {(kSeat <= 7 ? 0 : 1) === row && (
                  <span
                    className="gm2-22-fold-mount gm2-22-fold-mount--k gm2-mono"
                    style={{ left: foldPct(kSeat) }}
                  >
                    <span className="gm2-22-fold-icon">
                      <RoughPaths paths={art.mountK} viewBox="0 0 74 74" />
                    </span>
                    {`K ${kSeat}`}
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="gm2-22-controls">
          <div className="gm2-22-pairs">
            <div className="gm2-22-pair-btns" role="group" aria-label="Pair selector">
              {([0, 1] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`gm2-22-pair${pair === p ? " gm2-22-pair--on" : ""}`}
                  aria-pressed={pair === p}
                  onClick={() => changePair(p)}
                >
                  {`pair ${p}`}
                </button>
              ))}
            </div>
            <p className="gm2-22-caption gm2-hand">{`pair ${pair} = dims ${pairDims}`}</p>
          </div>

          <div className="gm2-22-steppers">
            <div className="gm2-22-stepper">
              <span className="gm2-22-stepper-label gm2-mono">{`Q seat ${qSeat}`}</span>
              <div className="gm2-22-stepper-btns">
                <button
                  type="button"
                  className="gm2-22-step-btn"
                  aria-label="Move query one seat earlier"
                  disabled={qSeat === 0}
                  onClick={() => setSeats(qSeat - 1, kSeat)}
                >
                  Q −
                </button>
                <button
                  type="button"
                  className="gm2-22-step-btn"
                  aria-label="Move query one seat later"
                  disabled={qSeat === 15}
                  onClick={() => setSeats(qSeat + 1, kSeat)}
                >
                  Q +
                </button>
              </div>
            </div>
            <div className="gm2-22-stepper">
              <span className="gm2-22-stepper-label gm2-mono">{`K seat ${kSeat}`}</span>
              <div className="gm2-22-stepper-btns">
                <button
                  type="button"
                  className="gm2-22-step-btn"
                  aria-label="Move key one seat earlier"
                  disabled={kSeat === 0}
                  onClick={() => setSeats(qSeat, kSeat - 1)}
                >
                  K −
                </button>
                <button
                  type="button"
                  className="gm2-22-step-btn"
                  aria-label="Move key one seat later"
                  disabled={kSeat === 15}
                  onClick={() => setSeats(qSeat, kSeat + 1)}
                >
                  K +
                </button>
              </div>
            </div>
          </div>
        </div>

        <div className="gm2-22-visual-row">
          <div className="gm2-22-plate-col">
            <div className="gm2-22-plate">
              <RoughPaths
                paths={art.plate}
                className="gm2-22-plate-art"
                viewBox="0 0 160 160"
              />
              <span
              className="gm2-22-arrow gm2-22-arrow--q"
              style={{ transform: `rotate(${arrowQDeg}deg)` }}
            >
              <RoughPaths paths={art.arrowQ} viewBox="0 0 160 160" />
            </span>
            <span
              className="gm2-22-arrow gm2-22-arrow--k"
              style={{ transform: `rotate(${arrowKDeg}deg)` }}
            >
              <RoughPaths paths={art.arrowK} viewBox="0 0 160 160" />
            </span>
              <span className="gm2-22-plate-dot" aria-hidden="true" />
              <span className="gm2-22-plate-tag gm2-22-plate-tag--q gm2-mono">
                {`q@${qSeat}`}
              </span>
              <span className="gm2-22-plate-tag gm2-22-plate-tag--k gm2-mono">
                {`k@${kSeat}`}
              </span>
            </div>
            <p className="gm2-22-gap gm2-hand">{`gap ${Math.abs(kSeat - qSeat)}`}</p>
          </div>

          <div className="gm2-22-readout" aria-label="Pair readout">
            <p className="gm2-mono gm2-22-line">{qLine}</p>
            <p className="gm2-mono gm2-22-line">{kLine}</p>
            <p className="gm2-mono gm2-22-line">{dotLine}</p>
          </div>
        </div>
      </section>

      <p id="gm2-22-live" className="gm2-sr-only" role="status" aria-live="polite">
        <span key={status.n}>{status.msg}</span>
      </p>

      <div className="gm2-check gm2-22-check">
        <p className="gm2-check-prompt">
          Query seat 2 and key seat 5 score −0.0214. With the key at seat 12, tap the query
          seat that scores −0.0214 again.
        </p>
        <p className="gm2-22-k-label gm2-hand">key fixed at seat 12</p>
        <div className="gm2-22-grid-wrap">
          <RoughPaths
            paths={art.testRail}
            className="gm2-22-test-art"
            viewBox="0 0 600 116"
            preserveAspectRatio="none"
          />
          <div className="gm2-22-grid" role="group" aria-label="Test rail seats">
            {SEATS.map((s) => {
              const isOk = solved && s === CHECK_SEAT;
              const isPick = pick === s;
              const isMiss = missed === s && !isOk;
              return (
                <button
                  key={s}
                  type="button"
                  className={`gm2-22-seat${isPick ? " gm2-22-seat--pick" : ""}${
                    isMiss ? " gm2-22-seat--miss" : ""
                  }${isOk ? " gm2-22-seat--ok" : ""}`}
                  aria-label={`Query seat ${s}`}
                  aria-pressed={isPick}
                  onClick={() => tapSeat(s)}
                >
                  <span className="gm2-22-seat-num gm2-mono">{s}</span>
                  {s === CHECK_K && (
                    <span className="gm2-22-kmark gm2-hand" aria-hidden="true">
                      K
                    </span>
                  )}
                  {isPick && !isOk && (
                    <span className="gm2-22-ghostmark gm2-hand" aria-hidden="true">
                      Q
                    </span>
                  )}
                  {isOk && (
                    <span className="gm2-22-okmark" aria-hidden="true">
                      <Tick />
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
        {pick !== null && (
          <p className="gm2-22-answer gm2-mono">{`Q@${pick} · K@${CHECK_K} = ${f4(
            SEAT_DOTS[pick]
          )}`}</p>
        )}
        <p
          id="gm2-22-check-live"
          className="gm2-22-feedback"
          role="status"
          aria-live="polite"
        >
          {feedback.kind === "reveal" && (
            <span key={feedback.n}>
              Seat 9 scores -0.0214: the key at 12 sits 3 seats ahead, just as it did at 5
              over 2. RoPE&apos;s dot depends on the gap alone.
            </span>
          )}
          {feedback.kind === "nudge" && (
            <span key={feedback.n}>
              {`Seat ${feedback.idx} scores ${f4(SEAT_DOTS[feedback.idx])}. Match the original 3-seat gap between query and key.`}
            </span>
          )}
        </p>
      </div>

      <div className="gm2-prose">
        <p>
          Each pair turns by seat × θ^(−2i/D), where i is the pair&apos;s index. Pair 0 steps 1
          radian a seat; pair 1 steps 0.31623.
        </p>
        <p>
          Rotate q and k, then take their dot product. Move both seats together and the dot
          stays the same: only the gap matters.
        </p>
        <p className="gm2-bridge">
          Turned pairs are ready for attention. First, the norm sandwich that wraps every
          sublayer.
        </p>
      </div>

      <section className="gm2-code" aria-label="Python: RoPE">
        <CodeBlock label="rope.py" code={ROPE_CODE} output={ROPE_OUT} />
        <ul className="gm2-points">
          <li>
            <code className="gm2-code-inline">
              ang = pos * theta ** (-2 * pair / D)  # pair 1 = dimensions 2 and 3
            </code>{" "}
            — each seat adds one step; pair 1&apos;s step is 0.31623 radians, while pair 0&apos;s
            is 10,000^0 = 1 radian.
          </li>
          <li>
            <code className="gm2-code-inline">
              return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
            </code>{" "}
            — a 2-D rotation of the pair; the same helper turns q and k.
          </li>
          <li>
            <code className="gm2-code-inline">
              {'print(qp, kp, f"{rotate(q, qp) @ rotate(k, kp):.4f}")'}
            </code>{" "}
            — the loop prints three dots: (2, 5) and (9, 12) share the same 3-seat gap and both
            give <Py>-0.0214</Py>; (2, 12) has a 10-seat gap and gives <Py>-0.7874</Py> — only
            the gap matters.
          </li>
        </ul>
      </section>
    </div>
  );
}
