import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { QWEN25_7B, fmt } from "../../data";
import { Live, Mono, RoughG, TAGS, TapeNote, Tick, encode, useSay } from "./parts";
import "./lesson.css";

const PY_TOKENS = `piece = {"Ġthe": 0, "Ġlantern": 1, "Ġmer": 2, "chant": 3, "Ġstall": 4,
         "Ġ开": 5, "门": 6, "Ġ": 7, "t": 8, "h": 9, "e": 10, "l": 11,
         "a": 12, "n": 13, "r": 14, "s": 15}     # a toy 16-piece phrasebook

def encode(text):
    s = "".join("Ġ" if c == " " else c for c in text)  # byte-level marks spaces
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):          # greedy longest phrasebook hit
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    return out, [piece.get(p, 0) for p in out]

for text in ["the lantern merchant", "stall 开门"]:
    toks, ids = encode(text)
    print(toks, ids, "count", len(ids))`;

const OUT_TOKENS = `['t', 'h', 'e', 'Ġlantern', 'Ġmer', 'chant'] [8, 9, 10, 1, 2, 3] count 6
['s', 't', 'a', 'l', 'l', 'Ġ开', '门'] [15, 8, 12, 11, 11, 5, 6] count 7`;

const CHIPS = ["the lantern merchant", "stall 开门", "lantern gate"] as const;
const LANTERNS = 12;
const TALLIES = [5, 6, 7] as const;

const NUDGE_PLAIN: Record<number, string> = {
  5: "That is stall alone: s t a l l. The Ġ开 and 门 add two more pieces.",
  6: "That is the lantern merchant, also six pieces. stall 开门 splits as s t a l l Ġ开 门.",
};

const NUDGE_NODE: Record<number, ReactNode> = {
  5: (
    <>
      That is <Mono>stall</Mono> alone: <Mono>s t a l l</Mono>. The <Mono>Ġ开</Mono> and <Mono>门</Mono> add two
      more pieces.
    </>
  ),
  6: (
    <>
      That is <Mono>the lantern merchant</Mono>, also six pieces. <Mono>stall 开门</Mono> splits as{" "}
      <Mono>s t a l l Ġ开 门</Mono>.
    </>
  ),
};

const REVEAL_PLAIN = "Seven pieces: s t a l l Ġ开 门 → ids [15, 8, 12, 11, 11, 5, 6].";
const REVEAL_NODE = (
  <>
    Seven pieces: <Mono>s t a l l Ġ开 门</Mono> → ids <Mono>[15, 8, 12, 11, 11, 5, 6]</Mono>.
  </>
);

const EAVE_BEAM = roughLine(4, 18, 596, 14, {
  seed: "qw1-11-eave",
  stroke: "#6b5326",
  strokeWidth: 9,
  roughness: 1.5,
});
const EAVE_RAIL = roughLine(8, 34, 592, 31, {
  seed: "qw1-11-eave-rail",
  stroke: "#8a6d3b",
  strokeWidth: 3.2,
  roughness: 1.7,
});
const EAVE_NODES = [70, 195, 320, 448, 560].flatMap((x, i) =>
  roughLine(x, 8, x + 4, 28, {
    seed: `qw1-11-eave-node-${i}`,
    stroke: "#4d3b1c",
    strokeWidth: 1.4,
    roughness: 1.2,
  })
);
const SLOT_BODIES = Array.from({ length: LANTERNS }, (_, i) =>
  roughEllipse(24, 27, 33, 38, {
    seed: `qw1-11-lantern-${i}`,
    stroke: "currentColor",
    strokeWidth: 1.7,
    roughness: 1.4,
  })
);

function PieceText({ piece }: { piece: string }) {
  if (!piece.includes("Ġ")) return <>{piece}</>;
  const parts = piece.split("Ġ");
  return (
    <>
      {parts.map((part, i) => (
        <span key={i}>
          {i > 0 && <span className="qw1-11-g">Ġ</span>}
          {part}
        </span>
      ))}
    </>
  );
}

export default function Ch1_1Tokens() {
  const [phrase, setPhrase] = useState<string>(CHIPS[0]);
  const [activeChip, setActiveChip] = useState<string | null>(CHIPS[0]);
  const [typed, setTyped] = useState("");
  const [cut, setCut] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [msg, say] = useSay();

  const blank = phrase.trim().length === 0;
  const toks = cut && !blank ? encode(phrase) : null;
  const dark = toks ? toks.pieces.some((p) => p === "<unk>") : false;
  const shown = toks ? toks.pieces.slice(0, LANTERNS) : [];
  const shownIds = toks ? toks.ids.slice(0, LANTERNS) : [];
  const hookIndex = toks && shown.length > 0 ? shown.length - 1 : 0;

  const readout = toks
    ? `${shown.length} pieces${dark ? " · one dark" : ""} · ids [${shownIds.join(", ")}]`
    : "no cut yet";

  const pickChip = (chip: string) => {
    setPhrase(chip);
    setTyped("");
    setActiveChip(chip);
    setCut(false);
    say(`"${chip}" chosen. Press Cut.`);
  };

  const typePhrase = (v: string) => {
    setTyped(v);
    setPhrase(v);
    setActiveChip(null);
    setCut(false);
    if (v.trim()) say(`"${v}" chosen. Press Cut.`);
    else say("Blank phrase. Cut is off.");
  };

  const doCut = () => {
    if (blank) return;
    setCut(true);
    const t = encode(phrase);
    const d = t.pieces.some((p) => p === "<unk>");
    say(
      `"${phrase}": ${t.pieces.length} pieces${d ? ", one dark" : ""} — ${t.pieces.join(", ")}. Ids ${t.ids.join(", ")}.`
    );
  };

  const resetLanterns = () => {
    setCut(false);
    say("Lanterns cleared. Press Cut.");
  };

  const tapTally = (n: number) => {
    if (solved) {
      say(`Mint tick. ${REVEAL_PLAIN}`);
      return;
    }
    if (n === 7) {
      setPicked(7);
      setSolved(true);
      say(`Mint tick. ${REVEAL_PLAIN}`);
    } else {
      setPicked((p) => (p === n ? null : n));
      say(NUDGE_PLAIN[n]);
    }
  };

  const feedback: ReactNode = solved ? (
    <>
      <Tick className="qw1-11-feedback-tick" />
      <span>{REVEAL_NODE}</span>
    </>
  ) : picked === 5 || picked === 6 ? (
    <span>{NUDGE_NODE[picked]}</span>
  ) : null;

  return (
    <div className="qw1-ch qw1-11">
      <p className="qw1-handline">Cut the phrase; one lantern per piece.</p>

      <div className="qw1-11-scene">
        <div className="qw1-11-eave" aria-hidden="true">
          <svg viewBox="0 0 600 44" preserveAspectRatio="none" focusable="false">
            <RoughG paths={EAVE_BEAM} />
            <RoughG paths={EAVE_NODES} />
            <RoughG paths={EAVE_RAIL} />
          </svg>
        </div>

        <div className="qw1-11-stringwrap">
          <div className="qw1-11-railnote" aria-hidden="true">
            <svg viewBox="0 0 60 12" preserveAspectRatio="none" focusable="false">
              <path d="M3 6 L57 6 M8 2 L3 6 L8 10 M52 2 L57 6 L52 10" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <MarginNote tone="pencil">one lantern per piece</MarginNote>
          </div>

          <ol className="qw1-11-string" aria-label="Twelve lanterns">
            {Array.from({ length: LANTERNS }, (_, i) => {
              const piece = i < shown.length ? shown[i] : null;
              const id = i < shownIds.length ? shownIds[i] : null;
              const isUnk = piece === "<unk>";
              const lit = piece !== null && !isUnk;
              const isHook = i === hookIndex;
              return (
                <li
                  key={i}
                  className={`qw1-11-slot${lit ? " qw1-is-lit" : ""}${isUnk ? " qw1-is-unk" : ""}${
                    piece === null ? " qw1-is-blank" : ""
                  }`}
                >
                  {isHook && (
                    <span className="qw1-11-hook" aria-hidden="true">
                      <svg viewBox="0 0 30 26" focusable="false">
                        <rect x="6" y="1" width="18" height="7" rx="2" fill="#c9a24b" stroke="#23201c" strokeWidth="1.4" />
                        <path d="M15 8 L15 15 C15 22, 24 22, 24 16" fill="none" stroke="#23201c" strokeWidth="3.2" strokeLinecap="round" />
                        <path d="M15 8 L15 15 C15 22, 24 22, 24 16" fill="none" stroke="#c9a24b" strokeWidth="1.3" strokeLinecap="round" />
                      </svg>
                    </span>
                  )}
                  {lit && (
                    <svg className="qw1-11-notchtick" viewBox="0 0 12 8" aria-hidden="true" focusable="false">
                      <path d="M1 5 L4 7.5 L11 1" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  )}
                  <span className="qw1-11-body" aria-hidden="true">
                    <svg viewBox="0 0 48 54" focusable="false">
                      <ellipse className="qw1-11-lant-fill" cx="24" cy="27" rx="16" ry="19" />
                      <RoughG paths={SLOT_BODIES[i]} />
                      {piece === null && (
                        <ellipse
                          className="qw1-11-empty"
                          cx="24"
                          cy="27"
                          rx="17"
                          ry="20"
                          fill="none"
                          stroke="#6e675e"
                          strokeWidth="1.4"
                          strokeDasharray="4 3"
                        />
                      )}
                      {isUnk && (
                        <ellipse className="qw1-11-unkring" cx="24" cy="27" rx="18" ry="21" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeDasharray="4 3" />
                      )}
                      <ellipse cx="24" cy="27" rx="7" ry="19" fill="none" stroke="#8a733f" strokeWidth="1" />
                      <line x1="24" y1="8" x2="24" y2="46" stroke="#8a733f" strokeWidth="0.9" />
                      <rect x="18" y="4" width="12" height="5" rx="1.5" fill="#3a2e22" />
                      <rect x="19" y="45" width="10" height="4" rx="1.5" fill="#3a2e22" />
                      <path className="qw1-11-flame" d="M24 35 C 19.5 30.5, 25.5 26, 22 20.5 C 29.5 24, 29.5 31.5, 24 35 Z" />
                      <line x1="24" y1="0" x2="24" y2="5" stroke="#23201c" strokeWidth="1.2" />
                    </svg>
                  </span>
                  <span className={`qw1-11-strip${piece === null ? " qw1-is-blank" : ""}`}>
                    {piece === null ? (
                      <span aria-hidden="true">...</span>
                    ) : isUnk ? (
                      <Mono>&lt;unk&gt;</Mono>
                    ) : (
                      <PieceText piece={piece} />
                    )}
                  </span>
                  <span className="qw1-11-idtag">
                    {id === null ? <span aria-hidden="true">–</span> : id}
                  </span>
                </li>
              );
            })}
          </ol>

          <span className="qw1-11-fold" aria-hidden="true">
            fold
            <svg viewBox="0 0 18 14" focusable="false">
              <path d="M2 3 C 10 2, 14 6, 13 12 M 9 9 L 13 12 L 16 8" fill="none" stroke="#6e675e" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
        </div>

        {dark && (
          <p className="qw1-11-unknote">
            <svg viewBox="0 0 26 28" aria-hidden="true" focusable="false">
              <path d="M20 25 C 18 18, 12 14, 4 10 M 6 4 L 3 10 L 10 11" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            stays dark · not in phrasebook
          </p>
        )}

        <div className="qw1-11-lower">
          <div className="qw1-11-book">
            <div className="qw1-11-tags" aria-label="Toy phrasebook, sixteen pieces">
              {TAGS.map((t) => (
                <span key={t.id} className="qw1-11-tag">
                  <span className="qw1-11-tagp">
                    <PieceText piece={t.piece} />
                  </span>
                  <span className="qw1-11-tagid">{t.id}</span>
                </span>
              ))}
            </div>
            <div className="qw1-11-bookfoot">
              <span className="qw1-11-booktag">toy phrasebook · 16</span>
              <span className="qw1-11-longest" aria-hidden="true">
                <MarginNote tone="pencil">longest piece first</MarginNote>
              </span>
            </div>
          </div>

          <div className="qw1-11-controls">
            <div className="qw1-11-chips" role="group" aria-label="Phrase chips">
              {CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  className={`qw1-11-chip${activeChip === chip ? " qw1-is-on" : ""}`}
                  aria-pressed={activeChip === chip}
                  onClick={() => pickChip(chip)}
                >
                  {chip}
                </button>
              ))}
            </div>

            <div className="qw1-11-form">
              <label className="qw1-11-inputlabel" htmlFor="qw1-11-input">
                Type a phrase
              </label>
              <div className="qw1-11-inputline">
                <input
                  id="qw1-11-input"
                  className="qw1-11-input"
                  type="text"
                  value={typed}
                  placeholder="up to 12 characters"
                  maxLength={12}
                  autoComplete="off"
                  spellCheck={false}
                  onChange={(e) => typePhrase(e.target.value)}
                />
                <div className="qw1-11-btns">
                  <button type="button" className="qw1-btn qw1-btn-primary" onClick={doCut} disabled={blank}>
                    Cut
                  </button>
                  <button type="button" className="qw1-btn" onClick={resetLanterns} disabled={!cut}>
                    Reset lanterns
                  </button>
                </div>
              </div>
              <span className="qw1-11-presscut" aria-hidden="true">
                <MarginNote tone="pencil">press Cut</MarginNote>
                <svg viewBox="0 0 30 14" focusable="false">
                  <path d="M2 3 C 10 3, 18 6, 27 10 M 21 11 L 28 10 L 25 4" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
            </div>

            <div className="qw1-11-readout">
              <span className="qw1-11-pin" aria-hidden="true" />
              <span key={readout} className="qw1-11-readout-text">
                {readout}
              </span>
            </div>
          </div>
        </div>

        <div className="qw1-11-check">
          <div className="qw1-11-checkhead">
            <p className="qw1-11-prompt">
              Tap the bamboo tally tag with the piece count for <Mono>stall 开门</Mono>.
            </p>
            <span className="qw1-11-howmany" aria-hidden="true">
              how many pieces?
            </span>
          </div>
          <div className="qw1-11-tallies" role="group" aria-label="Tally tags">
            {TALLIES.map((n) => {
              const sel = solved ? n === 7 : picked === n;
              const isHit = solved && n === 7;
              return (
                <button
                  key={n}
                  type="button"
                  className={`qw1-11-tally${sel ? " qw1-is-sel" : ""}${isHit ? " qw1-is-hit" : ""}`}
                  aria-pressed={sel}
                  aria-label={`Tally tag ${n}`}
                  onClick={() => tapTally(n)}
                >
                  <span className="qw1-11-tally-hole" aria-hidden="true" />
                  <span className="qw1-11-tally-num">{n}</span>
                  {sel && (
                    <svg className="qw1-11-ring" viewBox="0 0 64 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                      <ellipse cx="32" cy="22" rx="29" ry="18" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
                    </svg>
                  )}
                  {isHit && <Tick className="qw1-11-tally-tick" />}
                </button>
              );
            })}
          </div>
          <p className="qw1-11-feedback">{feedback}</p>
        </div>
      </div>

      <Live id="qw1-11-status" msg={msg} />

      <div className="qw1-prose">
        <p className="qw1-para">
          Real Qwen 2.5 carries {fmt(QWEN25_7B.vocab)} token pieces. This toy phrasebook holds 16 pieces, ids
          0–15, illustrative only.
        </p>
        <p className="qw1-para">
          Greedy matching starts at the left and takes the longest piece the table holds at each step. Spaces
          become <Py>Ġ</Py>, and a character the table lacks becomes <Py>&lt;unk&gt;</Py> and stays dark.
        </p>
      </div>

      <TapeNote>Tiny lab: raw byte ids 0–255, no merge table.</TapeNote>

      <div className="qw1-code-wrap">
        <CodeBlock label="1.1_tokens.py" code={PY_TOKENS} output={OUT_TOKENS} highlightLines={[9, 10]} />
      </div>

      <p className="qw1-bridge">Pieces become ids. Next, watch those ids ride the cart as arrays.</p>
    </div>
  );
}
