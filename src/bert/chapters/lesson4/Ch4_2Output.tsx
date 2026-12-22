import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughLine } from "../../../lib/rough";
import { BERT_BASE, CANONICAL, TINY, fmt } from "../../data";
import { Rough, TickStamp } from "./parts";
import "./lesson.css";

const MLM_CODE = `import math
import numpy as np

def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))

def layernorm(x, g, b, eps=1e-12):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

rng = np.random.default_rng(0)
V, C, T = 260, 64, 3
E = rng.normal(0, 0.1, (V, C))                  # shared embedding matrix
h = rng.normal(0, 1, (T, C))                    # 3 masked hidden states
Wd, bd = rng.normal(0, 0.1, (C, C)), np.zeros(C)
g, b = np.ones(C), np.zeros(C)
z = layernorm(gelu(h @ Wd + bd), g, b)          # dense -> GELU -> LayerNorm
logits = z @ E.T                                # tied decoder: weight is E
print(h.shape, z.shape, logits.shape)
print("tied extra tiny:", C * C + C + 2 * C + V, "| base:", 768 * 768 + 768 + 2 * 768 + 30522)`;

const MLM_OUT = `(3, 64) (3, 64) (3, 260)
tied extra tiny: 4548 | base: 622650`;

const ID_SLIPS = [
  { word: "the", id: "220" },
  { word: "cat", id: "43" },
  { word: "[MASK]", id: "259" },
] as const;

const PLAQUES = [
  { id: "E", name: "E (embedding matrix)" },
  { id: "Wd", name: "Wd (MLM dense)" },
  { id: "Wp", name: "Wp (pooler)" },
] as const;

type PlaqueId = (typeof PLAQUES)[number]["id"];

const NUDGES: Record<Exclude<PlaqueId, "E">, string> = {
  Wd: "Wd makes the query (h → dense → GELU → LN). The scores come from dotting that query with E's rows.",
  Wp: "Wp is the pooler for [CLS] sentence tasks (6.0), not the masked-word decoder.",
};
const CORRECT_1 =
  "Yes — the same E that looked up the input tokens now scores every vocabulary row: z @ E.T + b_dec.";
const CORRECT_2 =
  "logits = z @ E.T + b_dec. The decoder weight is E, so only a bias (b_dec, 260 tiny / 30,522 base) is new.";

const BASE_UNTIED_EXTRA = BERT_BASE.vocab * BERT_BASE.embd;
const TINY_UNTIED_EXTRA = TINY.vocab * TINY.embd;

const WALL_ROWS = Array.from({ length: 9 }, (_, i) => i);

function Machine({ kind }: { kind: "Wd" | "GELU" | "LN" }) {
  return (
    <span className="b4-2-machine">
      <svg viewBox="0 0 38 30" aria-hidden="true" focusable="false">
        {kind === "Wd" && (
          <>
            <rect x="4" y="5" width="30" height="20" rx="3" fill="#E3CDA4" stroke="#23201c" strokeWidth="1.4" />
            <circle cx="15" cy="15" r="5.2" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.4" />
            <circle cx="26" cy="15" r="5.2" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.4" />
            <path d="M15 15 L26 15" stroke="#5a4a33" strokeWidth="1.3" />
            <path d="M6 9 H32" stroke="#8a6a3f" strokeWidth="1.1" />
            <path d="M6 21 H32" stroke="#8a6a3f" strokeWidth="1.1" />
          </>
        )}
        {kind === "GELU" && (
          <>
            <path
              d="M5 25 L5 15 C5 7 11 4 19 4 C27 4 33 7 33 15 L33 25 Z"
              fill="#E3CDA4"
              stroke="#23201c"
              strokeWidth="1.4"
            />
            <path
              d="M11 23 L11 16 C11 11 14 9 19 9 C24 9 27 11 27 16 L27 23"
              fill="none"
              stroke="#5a4a33"
              strokeWidth="1.4"
            />
            <path d="M8 25 H30" stroke="#23201c" strokeWidth="1.6" />
          </>
        )}
        {kind === "LN" && (
          <>
            <path
              d="M8 5 V25 M8 6 H29 V12 H17 M8 24 H29 V18 H17"
              fill="none"
              stroke="#23201c"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path d="M20 15 H33" stroke="#5a4a33" strokeWidth="2.2" strokeLinecap="round" />
            <circle cx="34" cy="15" r="2.2" fill="#D9B78A" stroke="#23201c" strokeWidth="1.2" />
          </>
        )}
      </svg>
      <span className="b4-2-machine-name">{kind}</span>
    </span>
  );
}

export default function Ch4_2Output() {
  const [untied, setUntied] = useState(false);
  const [picked, setPicked] = useState<PlaqueId | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [feedbackKind, setFeedbackKind] = useState<"idle" | "nudge" | "ok">("idle");
  const [liveSeq, setLiveSeq] = useState(0);

  const mlm = untied ? BERT_BASE.mlmExtra + BASE_UNTIED_EXTRA : BERT_BASE.mlmExtra;
  const total = untied ? BERT_BASE.params + BASE_UNTIED_EXTRA : BERT_BASE.params;
  const tinyMlm = untied ? TINY.mlmExtra + TINY_UNTIED_EXTRA : TINY.mlmExtra;
  const tinyTotal = untied ? TINY.params + TINY_UNTIED_EXTRA : TINY.params;

  const announce = (text: string, kind: "nudge" | "ok") => {
    setFeedback(text);
    setFeedbackKind(kind);
    setLiveSeq((n) => n + 1);
  };

  const pickPlaque = (id: PlaqueId) => {
    if (solved) {
      if (id === "E") announce(`${CORRECT_1} ${CORRECT_2}`, "ok");
      return;
    }
    setPicked(id);
    if (id === "E") {
      setSolved(true);
      announce(`${CORRECT_1} ${CORRECT_2}`, "ok");
    } else {
      announce(NUDGES[id], "nudge");
    }
  };

  return (
    <div className={`b4-root b4-2${untied ? " is-untied" : ""}`}>
      <p className="b4-prose">
        Two desks share one directory. At the front, token ids read rows of E on the way in. At the back, a masked
        token&apos;s hidden row goes through a dense layer, GELU and LayerNorm, then dots against the same E to score
        every word. Pool [CLS] with tanh for sentence tasks. Untie the decoder and BERT-base grows by 23,440,896
        numbers.
      </p>

      <div className="b4-2-lobby">
        <div className="b4-2-pooler">
          <div className="b4-2-pooler-items">
            <span className="b4-2-pooled-slip">pooled</span>
            <svg className="b4-2-tanh" viewBox="0 0 52 30" role="img" aria-label="tanh S-curve">
              <line x1="3" y1="15" x2="49" y2="15" stroke="#6e675e" strokeWidth="0.9" strokeDasharray="2 2" />
              <path
                d="M5 25 C14 25 16 6 26 5 C36 4 38 5 47 5"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="b4-2-pooler-plate">pooler · tanh([CLS] @ Wp + bp) → sentence tasks (6.0)</div>
          <div className="b4-2-shelf" aria-hidden="true" />
        </div>

        <div className="b4-2-front">
          <div className="b4-2-desk-label">front desk · input lookup</div>
          <div className="b4-2-desk">
            <div className="b4-2-desk-top">
              <ul className="b4-2-slips" aria-label="Input token ids">
                {ID_SLIPS.map((slip) => (
                  <li key={slip.word} className="b4-2-slip">
                    <span className="b4-2-slip-word">{slip.word}</span>{" "}
                    <span className="b4-2-slip-id">{slip.id}</span>
                  </li>
                ))}
              </ul>
              <div className="b4-2-token-strip">the cat [MASK]</div>
            </div>
            <svg className="b4-2-wood" viewBox="0 0 164 26" preserveAspectRatio="none" aria-hidden="true">
              <Rough
                paths={[
                  ...roughLine(4, 8, 160, 7, { seed: "b4-2-front-desk", stroke: "#8a6a3f", strokeWidth: 1.5, roughness: 1.3 }),
                  ...roughLine(6, 18, 158, 19, { seed: "b4-2-front-desk-2", stroke: "#8a6a3f", strokeWidth: 1.2, roughness: 1.4 }),
                ]}
              />
            </svg>
          </div>
          <div className="b4-2-route b4-2-route-in">
            <svg viewBox="0 0 62 40" aria-hidden="true" focusable="false">
              <path
                d="M54 6 C48 16 34 24 13 30"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path d="M12 30 L20 25 M12 30 L21 34" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            <span className="b4-2-route-tag">in</span>
          </div>
        </div>

        <div className="b4-2-bay" aria-label="Directory wall E">
          <div className="b4-2-walls">
            <div className="b4-2-wall b4-2-wall-orig">
              <div className="b4-2-wall-header" aria-hidden="true">
                <span className="b4-2-wall-letter">E</span>
              </div>
              <div className="b4-2-wall-plate">
                E · {TINY.vocab} × {TINY.embd}
              </div>
              <div className="b4-2-wall-sheet" aria-hidden="true">
                {WALL_ROWS.map((i) => (
                  <span key={i} className={`b4-2-wall-row${i === 2 ? " is-pulled" : ""}`} />
                ))}
              </div>
              <div className="b4-2-wall-rail">
                <MarginNote tone="pencil" className="b4-2-wall-note">
                  same E at both doors
                </MarginNote>
              </div>
            </div>

            <div className="b4-2-wall b4-2-wall-copy" aria-hidden={!untied}>
              <div className="b4-2-wall-header">
                <span className="b4-2-wall-letter" aria-hidden="true">
                  E
                </span>
                <span className="b4-2-copy-tag">copy</span>
              </div>
              <div className="b4-2-wall-sheet" aria-hidden="true">
                {WALL_ROWS.map((i) => (
                  <span key={i} className={`b4-2-wall-row${i === 2 ? " is-pulled" : ""}`} />
                ))}
              </div>
              <div className="b4-2-price-tag">+{fmt(BASE_UNTIED_EXTRA)}</div>
            </div>
          </div>
        </div>

        <div className="b4-2-back">
          <div className="b4-2-desk-label">back desk · MLM decoder</div>
          <div className="b4-2-desk b4-2-desk-back">
            <div className="b4-2-machines">
              <span className="b4-2-slip-chip">h</span>
              <span className="b4-2-flow-arrow" aria-hidden="true">
                →
              </span>
              <div className="b4-2-machine-group">
                <span className="b4-2-bracket" aria-hidden="true" />
                <Machine kind="Wd" />
                <span className="b4-2-machine-arrow" aria-hidden="true">
                  →
                </span>
                <Machine kind="GELU" />
                <span className="b4-2-machine-arrow" aria-hidden="true">
                  →
                </span>
                <Machine kind="LN" />
              </div>
              <span className="b4-2-flow-arrow" aria-hidden="true">
                →
              </span>
              <span className="b4-2-slip-chip">z</span>
            </div>
            <div className="b4-2-back-rule" aria-hidden="true" />
            <svg className="b4-2-wood" viewBox="0 0 190 26" preserveAspectRatio="none" aria-hidden="true">
              <Rough
                paths={[
                  ...roughLine(4, 8, 186, 7, { seed: "b4-2-back-desk", stroke: "#8a6a3f", strokeWidth: 1.5, roughness: 1.3 }),
                  ...roughLine(6, 18, 184, 19, { seed: "b4-2-back-desk-2", stroke: "#8a6a3f", strokeWidth: 1.2, roughness: 1.4 }),
                ]}
              />
            </svg>
          </div>
          <div className="b4-2-route b4-2-route-score">
            <svg viewBox="0 0 76 44" aria-hidden="true" focusable="false">
              <path
                className="b4-2-score-tied"
                d="M8 34 C20 34 30 24 42 10"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path
                className="b4-2-score-tied"
                d="M42 10 L33 13 M42 10 L38 19"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path
                className="b4-2-score-untied"
                d="M8 34 C18 32 24 26 32 18"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path
                className="b4-2-score-untied"
                d="M32 18 L23 20 M32 18 L28 27"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
            <span className="b4-2-route-tag">score</span>
          </div>
        </div>

        <div className="b4-2-rail">
          <span className="b4-2-rail-string" aria-hidden="true" />
          <ol className="b4-2-cards" aria-label="Candidate logits">
            {CANONICAL.tokens.map((word, i) => (
              <li key={word} className="b4-2-card">
                <span className="b4-2-card-word">{word}</span>{" "}
                <span className="b4-2-card-logit">{CANONICAL.logits[i].toFixed(1)}</span>
              </li>
            ))}
          </ol>
          <span className="b4-2-rail-note">logits shown; probs come in 4.3</span>
        </div>

        <div className="b4-2-ledger">
          <div className="b4-2-ledger-lines">
            <div className="b4-2-ledger-main">
              MLM extra {fmt(mlm)} · total {fmt(total)}
            </div>
            <div className="b4-2-ledger-tiny">
              Tiny: {fmt(TINY.mlmExtra)} → {fmt(tinyMlm)} · {fmt(TINY.params)} → {fmt(tinyTotal)}
            </div>
          </div>
          <div className="b4-2-toggle">
            <span className="b4-2-toggle-label">Decoder</span>
            <Toggle
              id="b4-2-decoder"
              label="Decoder"
              checked={untied}
              onChange={setUntied}
              offText="Tied"
              onText="Untied"
            />
          </div>
        </div>
      </div>

      <div className="b4-2-check">
        <p className="b4-2-prompt">Which matrix scores the masked word in Tiny BERT?</p>
        <div
          className="b4-2-plaques"
          role="group"
          aria-label="Which matrix scores the masked word in Tiny BERT?"
        >
          {PLAQUES.map((plaque) => (
            <div key={plaque.id} className="b4-2-plaque-wrap">
              <button
                type="button"
                className={`b4-2-plaque${picked === plaque.id ? " is-picked" : ""}`}
                aria-label={plaque.name}
                aria-pressed={picked === plaque.id}
                onClick={() => pickPlaque(plaque.id)}
              >
                {plaque.id}
              </button>
              {plaque.id === "E" && solved && <TickStamp className="b4-2-tick" />}
            </div>
          ))}
        </div>
        <div
          className={`b4-2-feedback${feedbackKind === "ok" ? " is-ok" : feedbackKind === "idle" ? "" : " is-nudge"}`}
        >
          {feedbackKind === "ok" && feedback ? (
            <>
              <p className="b4-2-feedback-line">{CORRECT_1}</p>
              <p className="b4-2-feedback-line">{CORRECT_2}</p>
            </>
          ) : feedback ? (
            <p className="b4-2-feedback-line">{feedback}</p>
          ) : null}
        </div>
        <div className="b4-live" role="status" aria-live="polite">
          {feedback && liveSeq > 0 ? <span key={liveSeq}>{feedback}</span> : null}
        </div>
      </div>

      <div className="b4-2-code">
        <p className="b4-point">
          Point at <Py>logits = z @ E.T</Py> — the decoder weight is the embedding matrix <Py>E</Py>, not a new
          matrix; and <Py>C * C + C + 2 * C + V</Py> — only dense weight + dense bias + LayerNorm (γ and β) +
          decoder bias are extra (<Py>4548</Py> tiny, <Py>622650</Py> base). <Py>z = layernorm(gelu(h @ Wd + bd), g, b)</Py>{" "}
          runs dense → GELU → LayerNorm on three hidden rows; <Py>g, b = ones, zeros</Py> is the toy identity
          LayerNorm. The teaching snippet omits the decoder bias <Py>b_dec</Py> (its logits are <Py>z @ E.T</Py>); every
          count includes <Py>b_dec</Py>, and the full decoder is <Py>z @ E.T + b_dec</Py>.
        </p>
        <CodeBlock code={MLM_CODE} label="mlm_head.py" highlightLines={[17, 18, 20]} output={MLM_OUT} />
      </div>
    </div>
  );
}
