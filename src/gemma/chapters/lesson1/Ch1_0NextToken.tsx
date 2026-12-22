import { useState, type CSSProperties } from "react";
import { CANONICAL } from "../../data";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  NUDGE_NOT_YET,
  NUDGES,
  REVEAL_10,
  Rich,
  RoughG,
  TILES,
  Tick,
  boardLogits,
  boardProbs,
  logitSlip,
  tileById,
  topIndex,
  type TileId,
} from "./parts";
import "./lesson.css";

const PY_NEXT_TOKEN = `import numpy as np

tokens = [" lens", " bowl", " vase", " pane", " bead", " flame"]
logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])   # final logits, after softcap
e = np.exp(logits - logits.max())
probs = e / e.sum()
for tok, p in zip(tokens, probs):
    print(f"{tok}: {p:.3f}")
loss = -np.log(probs[0])
print("top:", tokens[int(probs.argmax())], f" loss: {loss:.3f}  ppl: {np.exp(loss):.2f}")`;

const OUT_NEXT_TOKEN = ` lens: 0.439
 bowl: 0.266
 vase: 0.146
 pane: 0.080
 bead: 0.044
 flame: 0.024
top:  lens  loss: 0.823  ppl: 2.28`;

const PROMPT_BLOCKS = ["the", "glassblower", "shaped", "the"];

const DISC_ART = CANONICAL.tokens.map((_, i) =>
  roughEllipse(50, 50, 92, 92, {
    seed: `gm1-10-disc-${i}`,
    stroke: "#2F5D8C",
    strokeWidth: 2.1,
    roughness: 1.25,
  })
);

const RING_ART = CANONICAL.tokens.map((_, i) =>
  roughEllipse(50, 50, 92, 92, {
    seed: `gm1-10-ring-${i}`,
    stroke: "#bfb6a8",
    strokeWidth: 1.4,
    roughness: 1.1,
  })
);

const STRIP_ART = PROMPT_BLOCKS.map((_, i) =>
  roughRect(2, 2, 96, 40, {
    seed: `gm1-10-strip-${i}`,
    stroke: "#8a6d43",
    strokeWidth: 1.5,
    roughness: 1.35,
  })
);

const SLOT_ART = roughRect(2, 2, 96, 40, {
  seed: "gm1-10-strip-4",
  stroke: "#8a6d43",
  strokeWidth: 1.5,
  roughness: 1.35,
});

const VELVET_ART = roughRect(3, 3, 594, 294, {
  seed: "gm1-10-velvet",
  stroke: "#757282",
  strokeWidth: 1.4,
  roughness: 1.6,
});

const FLAG_ART = roughRect(3, 3, 64, 18, {
  seed: "gm1-10-flag",
  stroke: "#6b5326",
  strokeWidth: 1.4,
  roughness: 1.3,
});

const CLIP_ART = [
  ...roughLine(5, 4, 25, 3, { seed: "gm1-10-clip", stroke: "#7c6133", strokeWidth: 2, roughness: 1.2 }),
  ...roughLine(25, 3, 27, 13, { seed: "gm1-10-clip:side", stroke: "#7c6133", strokeWidth: 2, roughness: 1.2 }),
  ...roughEllipse(11, 8, 13, 11, { seed: "gm1-10-clip:loop", stroke: "#7c6133", strokeWidth: 1.7, roughness: 1.1 }),
];

const SLIP_ART = roughRect(3, 3, 174, 34, {
  seed: "gm1-10-slip",
  stroke: "#8a7a63",
  strokeWidth: 1.3,
  roughness: 1.2,
});

const BRACKET_ART = [
  ...roughLine(3, 2, 3, 9, { seed: "gm1-10-bracket", stroke: "#C8462F", strokeWidth: 1.8, roughness: 1.1 }),
  ...roughLine(3, 9, 57, 9, { seed: "gm1-10-bracket:base", stroke: "#C8462F", strokeWidth: 1.8, roughness: 1.1 }),
  ...roughLine(57, 9, 57, 2, { seed: "gm1-10-bracket:r", stroke: "#C8462F", strokeWidth: 1.8, roughness: 1.1 }),
];

const TILE_ART: Record<TileId, ReturnType<typeof roughRect>> = Object.fromEntries(
  TILES.map((t) => [
    t.id,
    roughRect(3, 3, 94, 74, {
      seed: `gm1-10-tile-${t.id}`,
      stroke: "#8a6d43",
      strokeWidth: 1.5,
      roughness: 1.3,
    }),
  ])
) as Record<TileId, ReturnType<typeof roughRect>>;

const BASE_P = CANONICAL.probs;
const BASE_READY = "Board ready: base prompt, six odds, lens leads at 0.439.";

export default function Ch1_0NextToken() {
  const [active, setActive] = useState<Set<TileId>>(() => new Set());
  const [announce, setAnnounce] = useState(BASE_READY);
  const [statusTick, setStatusTick] = useState(0);

  const [solved, setSolved] = useState(false);
  const [checkLine, setCheckLine] = useState("");
  const [checkTick, setCheckTick] = useState(0);
  const [missIdx, setMissIdx] = useState<number | null>(null);
  const [missTick, setMissTick] = useState(0);

  const logits = boardLogits(active);
  const probs = boardProbs(active);
  const top = topIndex(probs);
  const p3 = probs.map((p) => p.toFixed(3));
  const isCheckState = active.size === 1 && active.has("molten");

  const word0 = active.has("a") ? "a" : "the";
  const word1 = active.has("kiln") ? "kiln" : "glassblower";
  const word2 = active.has("cooled") ? "cooled" : "shaped";
  const words = [word0, word1, word2, "the"];
  const molten = active.has("molten");

  const say = (text: string) => {
    setAnnounce(text);
    setStatusTick((t) => t + 1);
  };

  const sayCheck = (text: string) => {
    setCheckLine(text);
    setCheckTick((t) => t + 1);
  };

  const toggleTile = (id: TileId) => {
    const next = new Set(active);
    const wasOn = next.has(id);
    if (wasOn) next.delete(id);
    else next.add(id);
    setActive(next);
    const t = tileById(id);
    const nextTop = topIndex(boardProbs(next));
    const p = boardProbs(next)[nextTop].toFixed(3);
    say(
      `${t.announce} ${wasOn ? "off" : "on"}. Top odds: ${CANONICAL.words[nextTop]} at ${p}.`
    );
  };

  const resetBoard = () => {
    setActive(new Set());
    say("Board reset: base prompt, six odds, lens leads at 0.439.");
  };

  const attemptDisc = (i: number) => {
    if (solved) {
      sayCheck(REVEAL_10);
      return;
    }
    if (!isCheckState) {
      setMissIdx(i);
      setMissTick((t) => t + 1);
      sayCheck(NUDGE_NOT_YET);
      return;
    }
    if (i === 1) {
      setSolved(true);
      setMissIdx(null);
      sayCheck(REVEAL_10);
      return;
    }
    setMissIdx(i);
    setMissTick((t) => t + 1);
    sayCheck(NUDGES[i]);
  };

  return (
    <div className="gm1-ch gm1-10">
      <p className="gm1-handline">Tap a tile. Watch the six lenses tip.</p>

      <div className="gm1-10-mat">
        <svg className="gm1-10-matframe" viewBox="0 0 600 300" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <RoughG paths={VELVET_ART} />
        </svg>
        <span className="gm1-10-tape" aria-hidden="true">toy re-weight</span>
        <span className="gm1-10-lip" aria-hidden="true">
          <span className="gm1-10-rivet" />
          <span className="gm1-10-rivet" />
        </span>

        <div className="gm1-10-strip" aria-label={`Prompt strip: ${words.join(" ")}${molten ? " molten" : ""}`}>
          {words.slice(0, 2).map((w, i) => (
            <div
              key={i}
              className={`gm1-10-block gm1-10-b${i}${i === 1 && w === "glassblower" ? " gm1-10-longword" : ""}`}
            >
              <svg className="gm1-10-rough" viewBox="0 0 100 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughG paths={STRIP_ART[i]} />
              </svg>
              <span key={w} className="gm1-10-word">{w}</span>
            </div>
          ))}
          <span className="gm1-10-fold" aria-hidden="true">fold</span>
          {words.slice(2).map((w, j) => {
            const i = j + 2;
            return (
              <div key={i} className={`gm1-10-block gm1-10-b${i}`}>
                <svg className="gm1-10-rough" viewBox="0 0 100 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                  <RoughG paths={STRIP_ART[i]} />
                </svg>
                <span key={w} className="gm1-10-word">{w}</span>
              </div>
            );
          })}
          <div key={molten ? "filled" : "slot"} className={`gm1-10-block gm1-10-slot${molten ? " is-filled" : ""}`}>
            <svg className="gm1-10-rough" viewBox="0 0 100 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughG paths={SLOT_ART} />
            </svg>
            <svg className="gm1-10-clip" viewBox="0 0 32 16" aria-hidden="true" focusable="false">
              <RoughG paths={CLIP_ART} />
            </svg>
            {molten ? (
              <span className="gm1-10-word gm1-10-ending">{" molten"}</span>
            ) : (
              <span className="gm1-10-cliphere">clip here</span>
            )}
          </div>
        </div>

        <div className="gm1-10-discs">
          {CANONICAL.tokens.map((tok, i) => {
            const p = probs[i];
            const isTop = i === top;
            const isBowlSolved = i === 1 && solved;
            const wobble = missIdx === i && missTick > 0;
            return (
              <button
                key={tok}
                type="button"
                className={`gm1-10-discbtn${isTop ? " is-top" : ""}${isBowlSolved ? " is-solved" : ""}`}
                onClick={() => attemptDisc(i)}
                aria-label={`'${tok}', odds ${p3[i]}`}
                style={{ "--gm1-10-p": p, "--gm1-10-p0": BASE_P[i] } as CSSProperties}
              >
                {isTop && (
                  <span key={`flag-${top}`} className="gm1-10-flag" aria-hidden="true">
                    <svg viewBox="0 0 70 24" preserveAspectRatio="none" focusable="false">
                      <RoughG paths={FLAG_ART} />
                    </svg>
                    <span className="gm1-10-flagtxt">top odds</span>
                  </span>
                )}
                <span key={wobble ? `wob-${missTick}` : "still"} className={`gm1-10-disczone${wobble ? " gm1-10-wobble" : ""}`}>
                  <span className="gm1-10-ring" aria-hidden="true">
                    <svg viewBox="0 0 100 100" focusable="false">
                      <RoughG paths={RING_ART[i]} />
                    </svg>
                  </span>
                  <span className="gm1-10-disc" aria-hidden="true">
                    <svg className="gm1-10-discart" viewBox="0 0 100 100" focusable="false">
                      <RoughG paths={DISC_ART[i]} />
                    </svg>
                  </span>
                  {isBowlSolved && <Tick className="gm1-10-disctick" />}
                </span>
                <span className="gm1-10-q">{`'${tok}'`}</span>
                <span className="gm1-10-oddsrow">
                  <span className="gm1-10-odds">{p3[i]}</span>
                  {isBowlSolved && <Tick className="gm1-10-oddstick" />}
                </span>
                {isTop && (
                  <span className="gm1-10-bracket" aria-hidden="true">
                    <svg viewBox="0 0 60 12" preserveAspectRatio="none" focusable="false">
                      <RoughG paths={BRACKET_ART} />
                    </svg>
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="gm1-10-matbottom">
          <span className="gm1-10-pencilnote">rounded odds; unrounded sum 1</span>
          <span className="gm1-10-slip">
            <svg viewBox="0 0 180 40" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughG paths={SLIP_ART} />
            </svg>
            <span className="gm1-10-sliptext">{logitSlip(logits)}</span>
          </span>
        </div>
      </div>

      <div className="gm1-10-apron">
        <div className="gm1-10-apron-top">
          <p className="gm1-10-prompt">
            <Rich text="With the toy ending ` molten` clipped on and no other tiles, tap the lens disc that takes top odds." />
          </p>
          <span className="gm1-10-carry">tile Δ → logits → softmax → odds</span>
        </div>

        <p className="gm1-10-checkmsg gm1-10-check" role="status" aria-live="polite">
          <span key={checkTick}>{checkLine ? <Rich text={checkLine} /> : ""}</span>
        </p>

        <div className="gm1-10-rack">
          {TILES.map((t) => {
            const on = active.has(t.id);
            return (
              <div key={t.id} className={`gm1-10-tilespot${on ? " is-on" : ""}`}>
                {t.id === "molten" && <span className="gm1-10-ghost" aria-hidden="true" />}
                <button
                  type="button"
                  className={`gm1-10-tile${on ? " is-on" : ""}`}
                  aria-pressed={on}
                  aria-label={`Toggle ${t.face}`}
                  onClick={() => toggleTile(t.id)}
                >
                  <svg className="gm1-10-tilerough" viewBox="0 0 100 80" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <RoughG paths={TILE_ART[t.id]} />
                  </svg>
                  {on && <span className="gm1-10-pin" aria-hidden="true" />}
                  {t.id === "molten" && (
                    <svg className="gm1-10-tileclip" viewBox="0 0 32 16" aria-hidden="true" focusable="false">
                      <RoughG paths={CLIP_ART} />
                    </svg>
                  )}
                  {on && <span className="gm1-10-ontag">{t.state}</span>}
                  <span className="gm1-10-tilebody">
                    <span className="gm1-10-tileface">{t.face}</span>
                    <span className="gm1-10-tilesub">{t.sub}</span>
                    <span className="gm1-10-deltaslip">
                      {t.slip}
                      {on && (
                        <svg className="gm1-10-deltatick" viewBox="0 0 18 12" aria-hidden="true" focusable="false">
                          <path d="M1 7 L6 11 L17 1" fill="none" stroke="#6E675E" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      )}
                    </span>
                  </span>
                </button>
              </div>
            );
          })}
          <button
            type="button"
            className="gm1-btn gm1-10-reset"
            onClick={resetBoard}
            disabled={active.size === 0}
          >
            Reset board
          </button>
        </div>
      </div>

      <p className="gm1-sr gm1-10-status" role="status" aria-live="polite">
        <span key={statusTick}>{announce}</span>
      </p>

      <div className="gm1-prose">
        <p className="gm1-para">
          Every model here ends the same way: read a prompt, score every candidate for the next
          piece, keep the top odds. Six candidates sit as glass lenses, sized by their odds.
        </p>
        <p className="gm1-para">
          <Rich text="Each tile adds a fixed nudge to the six logits, then softmax re-scores them. Clip on ` molten` and watch which lens leads." />
        </p>
        <p className="gm1-tapednote">Toy re-weight: fixed deltas, not a real forward pass.</p>
      </div>

      <div className="gm1-code-wrap">
        <CodeBlock
          label="next_token.py"
          code={PY_NEXT_TOKEN}
          output={OUT_NEXT_TOKEN}
          highlightLines={[5, 9]}
        />
        <ul className="gm1-code-notes">
          <li>
            <span className="gm1-code-ref">line 5</span>
            <Py>e = np.exp(logits - logits.max())</Py>
            <span className="gm1-note-body">
              {" — shift by the largest score before exponentiating, so the odds never overflow or underflow"}
            </span>
          </li>
          <li>
            <span className="gm1-code-ref">line 9</span>
            <Py>probs[0]</Py>
            <span className="gm1-note-body">
              {" — the target's probability, "}
              <code className="py-inline gm1-sp">{" lens"}</code>
              {" at 0.439, drives the loss and perplexity printed on the last line."}
            </span>
          </li>
        </ul>
      </div>

      <p className="gm1-bridge">Before the lenses can score a prompt, it must be cut into catalog pieces.</p>
    </div>
  );
}
