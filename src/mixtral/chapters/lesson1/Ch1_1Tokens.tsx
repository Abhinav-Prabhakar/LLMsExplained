import { Fragment, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  MonoMark,
  PenArrow,
  RoughG,
  SAMPLES,
  Tick,
  encode,
  handPieces,
  mark,
  type Sample,
} from "./parts";
import "./lesson.css";

const PY_TOKENS = `piece = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁the": 3, "▁train": 4,
         "▁station": 5, "▁mix": 6, "▁8": 7, "▁": 8, "t": 9, "h": 10, "e": 11,
         "r": 12, "a": 13, "i": 14, "n": 15, "s": 16, "o": 17, "m": 18, "u": 19,
         "c": 20, "x": 21, "7": 22, "B": 23}

def encode(text):
    s = "▁" + text.replace(" ", "▁")            # SentencePiece marks every space
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):          # greedy longest match
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    out = ["<s>"] + out + ["</s>"]              # ids 1 and 2 wrap the sequence
    return out, [piece[p] for p in out]

toks, ids = encode("the train")
print(toks); print(ids, "count", len(ids))
for text in ["station", "mixture", "8x7B"]:
    t, i = encode(text); print(t, i, len(i))`;

const OUT_TOKENS = `['<s>', '▁the', '▁train', '</s>']
[1, 3, 4, 2] count 4
['<s>', '▁station', '</s>'] [1, 5, 2] 3
['<s>', '▁mix', 't', 'u', 'r', 'e', '</s>'] [1, 6, 9, 19, 12, 11, 2] 7
['<s>', '▁8', 'x', '7', 'B', '</s>'] [1, 7, 21, 22, 23, 2] 6`;

const CHECK_CHIPS = ["7", "3", "12"] as const;
type CheckChip = (typeof CHECK_CHIPS)[number];

const SPOOL_L_END = roughEllipse(31, 48, 26, 86, {
  seed: "mx1-11-spool-left",
  stroke: "#23201C",
  strokeWidth: 1.9,
  roughness: 1.45,
});
const SPOOL_L_DRUM = roughRect(22, 22, 14, 52, {
  seed: "mx1-11-spool-left-drum",
  stroke: "#6E675E",
  strokeWidth: 1.3,
  roughness: 1.4,
});
const SPOOL_R_END = roughEllipse(15, 48, 26, 86, {
  seed: "mx1-11-spool-right",
  stroke: "#23201C",
  strokeWidth: 1.9,
  roughness: 1.45,
});
const SPOOL_R_DRUM = roughLine(15, 22, 15, 74, {
  seed: "mx1-11-spool-right-drum",
  stroke: "#6E675E",
  strokeWidth: 1.2,
  roughness: 1.4,
});

export default function Ch1_1Tokens() {
  const [sample, setSample] = useState<Sample>("the train");
  const [cuts, setCuts] = useState<Set<number>>(() => new Set());
  const [auto, setAuto] = useState(false);
  const [announce, setAnnounce] = useState(
    `"the train" on the roll: ▁the▁train. 1 piece on your roll. Tap gaps to cut, then Auto-cut.`
  );
  const [announceTick, setAnnounceTick] = useState(0);

  const [checkKind, setCheckKind] = useState<CheckChip | "reveal" | null>(null);
  const [solved, setSolved] = useState(false);
  const [missed, setMissed] = useState<CheckChip | null>(null);
  const [missTick, setMissTick] = useState(0);

  const enc = encode(sample);
  const chars = [...enc.s];
  const greedySet = new Set(enc.greedyGaps);
  const stray = [...cuts].filter((i) => !greedySet.has(i)).sort((a, b) => a - b);
  const strayCount = auto ? stray.length : 0;
  const firstStray = stray[0];
  const splitGap = Math.floor(chars.length / 2);
  const rawPieces = handPieces(enc.s, cuts);
  const k = cuts.size + 1;

  const say = (text: string) => {
    setAnnounce(text);
    setAnnounceTick((t) => t + 1);
  };

  const pickSample = (s: Sample) => {
    setSample(s);
    setCuts(new Set());
    setAuto(false);
    say(`"${s}" on the roll: ${mark(s)}. 1 piece on your roll. Tap gaps to cut, then Auto-cut.`);
  };

  const toggleGap = (g: number) => {
    const wasAuto = auto;
    const next = new Set(cuts);
    let placed: boolean;
    if (next.has(g)) {
      next.delete(g);
      placed = false;
    } else {
      next.add(g);
      placed = true;
    }
    setCuts(next);
    if (wasAuto) setAuto(false);
    const total = next.size + 1;
    const core = `${placed ? "Cut placed" : "Cut removed"} between characters ${g} and ${g + 1}: ${total} ${
      total === 1 ? "piece" : "pieces"
    } on your roll.`;
    say(wasAuto ? `Back to hand cuts. ${core}` : core);
  };

  const runAuto = () => {
    setAuto(true);
    const gs = new Set(enc.greedyGaps);
    const st = [...cuts].filter((i) => !gs.has(i));
    let msg = `"${sample}": ${enc.wrapped.length} pieces — ${enc.wrapped.join(", ")}. Ids ${enc.ids.join(", ")}.`;
    if (st.length === 0) {
      msg += " Your cuts match greedy.";
    } else {
      msg += ` ${st.length} stray ${st.length === 1 ? "cut" : "cuts"} kept for comparison: greedy reads as far as it can.`;
    }
    say(msg);
  };

  const clearCuts = () => {
    setCuts(new Set());
    setAuto(false);
    say("Cuts cleared: 1 piece on your roll.");
  };

  const chooseCheck = (chip: CheckChip) => {
    setMissTick((t) => t + 1);
    if (chip === "7") {
      setSolved(true);
      setMissed(null);
      setCheckKind("reveal");
    } else if (solved) {
      setCheckKind("reveal");
    } else {
      setMissed(chip);
      setCheckKind(chip);
    }
  };

  const feedback = (() => {
    if (checkKind === "reveal") {
      return (
        <>
          7 pieces:{" "}
          <Py>
            <MonoMark text="<s> ▁mix t u r e </s>" />
          </Py>{" "}
          → ids <Py>[1, 6, 9, 19, 12, 11, 2]</Py>.
        </>
      );
    }
    if (checkKind === "3") {
      return (
        <>
          That's <Py>station</Py> — one whole piece in the table; try <Py>mixture</Py>.
        </>
      );
    }
    if (checkKind === "12") {
      return (
        <>
          <Py>
            <MonoMark text="▁mix" />
          </Py>{" "}
          is one piece, then{" "}
          <Py>
            <MonoMark text="t · u · r · e" />
          </Py>{" "}
          are four more, plus <Py>{"<s>"}</Py> and <Py>{"</s>"}</Py>.
        </>
      );
    }
    return null;
  })();

  const renderGap = (g: number) => {
    const isGreedy = auto && greedySet.has(g);
    const isStray = auto && cuts.has(g) && !greedySet.has(g);
    const isCut = !auto && cuts.has(g);
    const cls = `mx1-11-gap${isGreedy ? " mx1-is-greedy" : ""}${isStray ? " mx1-is-stray" : ""}${
      isCut ? " mx1-is-cut" : ""
    }${g === splitGap ? " mx1-is-split" : ""}`;
    return (
      <button
        key={`gap-${g}`}
        type="button"
        className={cls}
        aria-label={`Cut between characters ${g} and ${g + 1}`}
        aria-pressed={cuts.has(g)}
        onClick={() => toggleGap(g)}
      >
        <span className="mx1-11-guide" aria-hidden="true" />
        <span className="mx1-11-notch" aria-hidden="true" />
        {isGreedy && (
          <span className="mx1-11-greedytick" aria-hidden="true">
            <Tick />
          </span>
        )}
        {g === splitGap && (
          <span className="mx1-11-fold" aria-hidden="true">
            fold
          </span>
        )}
      </button>
    );
  };

  return (
    <div className="mx1-ch mx1-11">
      <p className="mx1-handline">Mark cuts, then let greedy cut.</p>

      <div className="mx1-11-flow">
        <div className="mx1-11-chips" role="group" aria-label="Sample text">
          {SAMPLES.map((s) => (
            <button
              key={s}
              type="button"
              className={`mx1-11-sample${sample === s ? " mx1-is-active" : ""}`}
              aria-pressed={sample === s}
              onClick={() => pickSample(s)}
            >
              "{s}"
            </button>
          ))}
        </div>

        <div className="mx1-11-rollarea">
          <div className="mx1-11-scene">
            <svg className="mx1-11-spool mx1-11-spool-l" viewBox="0 0 48 96" aria-hidden="true" focusable="false">
              <RoughG paths={SPOOL_L_END} />
              <RoughG paths={SPOOL_L_DRUM} />
              <path d="M31 48 L 43 48 L 43 24" fill="none" stroke="#23201C" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx="43" cy="21" r="4.5" fill="#C9A24B" stroke="#23201C" strokeWidth="1.6" />
            </svg>

            <div className="mx1-11-rollpaper">
              <div className="mx1-11-rollwrap">
                {auto && (
                  <div className="mx1-11-colonly mx1-11-col-s" aria-hidden="true">
                    <span className="mx1-11-colpiece">
                      <MonoMark text="<s>" />
                    </span>
                    <span className="mx1-11-stamp">{enc.ids[0]}</span>
                  </div>
                )}

                <div className="mx1-11-rollcells" key={sample}>
                  {chars.map((ch, idx) => (
                    <Fragment key={idx}>
                      <span className={`mx1-11-cell${ch === "▁" ? " mx1-is-mark" : ""}`}>
                        {ch === "▁" && <span className="mx1-11-circle" aria-hidden="true" />}
                        <span className="mx1-11-ch">{ch === "▁" ? "\u2581" : ch}</span>
                      </span>
                      {idx < chars.length - 1 && renderGap(idx + 1)}
                      {idx < chars.length - 1 && idx + 1 === splitGap && (
                        <span className="mx1-11-break" aria-hidden="true" />
                      )}
                    </Fragment>
                  ))}
                </div>

                {auto && (
                  <div className="mx1-11-colonly mx1-11-col-pieces" aria-hidden="true">
                    <div className="mx1-11-colgroup">
                      {enc.inner.map((p, i) => (
                        <span key={i} className="mx1-11-colgroupitem">
                          <span className="mx1-11-colpiece">
                            <MonoMark text={p} />
                          </span>
                          <span className="mx1-11-stamp">{enc.innerIds[i]}</span>
                        </span>
                      ))}
                    </div>
                    <div className="mx1-11-col-eos">
                      <span className="mx1-11-colpiece">
                        <MonoMark text="</s>" />
                      </span>
                      <span className="mx1-11-stamp">{enc.ids[enc.ids.length - 1]}</span>
                    </div>
                  </div>
                )}
              </div>

              <div className="mx1-11-markspace">
                <svg viewBox="0 0 28 16" aria-hidden="true" focusable="false">
                  <path d="M25 13 C 18 12, 12 8, 5 4 M 12 3 L 4 4 L 8 11" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                marks a space
              </div>

              {auto && firstStray !== undefined && (
                <p
                  className="mx1-11-straynote"
                  style={
                    {
                      "--mx1-stray": `${Math.min(78, Math.max(8, (firstStray / enc.s.length) * 92))}%`,
                    } as CSSProperties
                  }
                >
                  <svg viewBox="0 0 22 20" aria-hidden="true" focusable="false">
                    <path d="M11 18 C 10 12, 9 8, 5 4 M 3 10 L 4 3 L 11 4" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  greedy reads as far as it can
                </p>
              )}
            </div>

            <svg className="mx1-11-spool mx1-11-spool-r" viewBox="0 0 32 96" aria-hidden="true" focusable="false">
              <RoughG paths={SPOOL_R_END} />
              <RoughG paths={SPOOL_R_DRUM} />
            </svg>
          </div>

          <p className="mx1-11-margin">
            <span className="mx1-11-margin-arrow">
              <PenArrow />
            </span>
            <MarginNote tone="pencil">32,000 stubs on the real roll</MarginNote>
          </p>
        </div>

        <div className="mx1-11-controls">
          <div className="mx1-11-ctrlbtns">
            <button type="button" className="mx1-btn mx1-btn-primary" onClick={runAuto}>
              Auto-cut
            </button>
            <button type="button" className="mx1-btn" onClick={clearCuts} disabled={cuts.size === 0 && !auto}>
              Clear cuts
            </button>
          </div>
          <div className="mx1-11-readout">
            {auto ? (
              <>
                <span key={`${sample}-${enc.wrapped.length}`} className="mx1-11-readmain">
                  {enc.wrapped.length} pieces
                </span>
                <span className="mx1-11-readsub mx1-11-mono">ids [{enc.ids.join(", ")}]</span>
              </>
            ) : (
              <>
                <span key={`${sample}-${k}`} className="mx1-11-readmain">
                  your roll: {k} {k === 1 ? "piece" : "pieces"}
                </span>
                <span className="mx1-11-readsub mx1-11-readsub-hand">wrappers add &lt;s&gt; and &lt;/s&gt;</span>
              </>
            )}
            {auto && strayCount === 0 && <span className="mx1-11-mintstamp">matches greedy</span>}
          </div>
        </div>
      </div>

      <div className="mx1-11-stubs">
        {auto ? (
          <>
            <span className="mx1-11-stubslabel">stubs</span>
            <div className="mx1-11-stubrow">
              {enc.wrapped.map((p, i) => (
                <span
                  key={`${sample}-${p}-${i}`}
                  className={`mx1-11-stub${i === 0 || i === enc.wrapped.length - 1 ? " mx1-is-end" : ""}`}
                  style={{ "--mx1-i": i } as CSSProperties}
                >
                  <span className="mx1-11-stubtext">
                    <MonoMark text={p} />
                  </span>
                  <span className="mx1-11-stamp">{enc.ids[i]}</span>
                </span>
              ))}
            </div>
          </>
        ) : (
          <>
            <span className="mx1-11-stubslabel">raw stubs</span>
            <div className="mx1-11-stubrow">
              {rawPieces.map((p, i) => (
                <Fragment key={`${sample}-${i}-${p}`}>
                  {i > 0 && <span className="mx1-11-pipe">|</span>}
                  <span className="mx1-11-stub">
                    <span className="mx1-11-stubtext">
                      <MonoMark text={p} />
                    </span>
                  </span>
                </Fragment>
              ))}
            </div>
            <span className="mx1-11-pencilnote">press Auto-cut to stamp ids</span>
          </>
        )}
      </div>

      <p className="mx1-11-note">Toy 24-piece table; real Mixtral has 32,000 pieces.</p>

      <p className="mx1-sr" role="status" aria-live="polite">
        <span key={announceTick}>{announce}</span>
      </p>

      <div className="mx1-11-check">
        <p className="mx1-11-check-prompt">
          Guess first: how many tokens does the toy tokenizer make of <Py>mixture</Py>?
        </p>
        <p className="mx1-11-fillline">
          mixture on the toy roll →{" "}
          <span className={`mx1-11-checkblank${solved ? " mx1-is-solved" : ""}`}>
            {solved ? (
              <>
                <span className="mx1-11-blanknum">7</span>
                <Tick className="mx1-11-blanktick" />
              </>
            ) : (
              "___"
            )}
          </span>{" "}
          pieces
        </p>
        <div className="mx1-11-checkchips">
          {CHECK_CHIPS.map((chip) => (
            <button
              key={chip}
              type="button"
              className={`mx1-11-checkchip${solved && chip === "7" ? " mx1-is-placed" : ""}`}
              onClick={() => chooseCheck(chip)}
            >
              <span
                key={!solved && missed === chip && chip === missed ? missTick : 0}
                className={!solved && missed === chip ? "mx1-11-miss" : undefined}
              >
                {chip}
              </span>
            </button>
          ))}
        </div>
        <p className="mx1-11-checkmsg mx1-body-note" role="status" aria-live="polite">
          <span key={`${checkKind}-${missTick}`}>{feedback}</span>
        </p>
      </div>

      <div className="mx1-prose">
        <p className="mx1-para">
          SentencePiece marks every space with <MonoMark text="▁" />. Greedy matching reads as far
          as it can, taking the longest piece in the table at each step.
        </p>
        <p className="mx1-para">
          Real Mixtral carries 32,000 pieces. Its <Py>{"<unk>"}</Py> 0, <Py>{"<s>"}</Py> 1 and{" "}
          <Py>{"</s>"}</Py> 2 match the toy. The toy wraps both ends to show 1 and 2; a real prompt
          starts with <Py>{"<s>"}</Py> and stops on <Py>{"</s>"}</Py> (<Py>add_eos_token</Py> false).
        </p>
      </div>

      <div className="mx1-code-wrap">
        <CodeBlock
          label="tokens.py"
          code={PY_TOKENS}
          output={OUT_TOKENS}
          highlightLines={[7, 10, 15]}
        />
        <ul className="mx1-code-notes">
          <li>
            <span className="mx1-code-ref">line 7</span>
            <Py>s = "▁" + text.replace(" ", "▁")  # SentencePiece marks every space</Py>
            <span className="mx1-note-body">
              — turn every space into the visible marker ▁ so the model knows where words begin
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 10</span>
            <Py>for j in range(len(s), i, -1):  # greedy longest match</Py>
            <span className="mx1-note-body">
              — try the longest slice first; take the first one in the table, then jump past it
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 15</span>
            <Py>out = ["&lt;s&gt;"] + out + ["&lt;/s&gt;"]  # ids 1 and 2 wrap the sequence</Py>
            <span className="mx1-note-body">
              — the toy wraps both ends; a real prompt starts with <Py>{"<s>"}</Py> and stops on{" "}
              <Py>{"</s>"}</Py>
            </span>
          </li>
        </ul>
      </div>

      <p className="mx1-bridge">Tokens become ids. Next: the shapes they ride through the router.</p>
    </div>
  );
}
