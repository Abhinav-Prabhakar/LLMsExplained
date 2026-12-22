import { useState, type CSSProperties, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughLine, roughRect } from "../../../lib/rough";
import {
  DRAWERS,
  MonoMark,
  NUDGE_11,
  REVEAL_11,
  Rich,
  RoughG,
  SAMPLES,
  SPECIAL,
  Tick,
  encode,
  type Sample,
} from "./parts";
import "./lesson.css";

const PY_CATALOG = `piece = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "▁the": 4, "▁glass": 5,
         "▁gemma": 6, "▁": 7, "blow": 8, "er": 9, "2": 10, "7": 11, "b": 12, "t": 13,
         "h": 14, "e": 15, "g": 16, "l": 17, "a": 18, "s": 19, "m": 20, "o": 21,
         "w": 22, "r": 23, "d": 24}

def encode(text):
    s = "▁" + text.replace(" ", "▁")          # SentencePiece marks every space
    out, i = [], 0
    while i < len(s):
        for j in range(len(s), i, -1):        # greedy longest match
            if s[i:j] in piece:
                out.append(s[i:j]); i = j; break
        else:
            out.append("<unk>"); i += 1
    out = ["<bos>"] + out                     # id 2 starts the sequence
    return out, [piece[p] for p in out]

for text in ["the glassblower", "gemma 2", "27b"]:
    toks, ids = encode(text)
    print(toks, ids, len(ids))
print([piece[t] for t in ["<pad>", "<eos>", "<bos>", "<unk>"]])`;

const OUT_CATALOG = `['<bos>', '▁the', '▁glass', 'blow', 'er'] [2, 4, 5, 8, 9] 5
['<bos>', '▁gemma', '▁', '2'] [2, 6, 7, 10] 4
['<bos>', '▁', '2', '7', 'b'] [2, 7, 10, 11, 12] 5
[0, 1, 2, 3]`;

const FLAPS = ["3", "4", "5"] as const;
type Flap = (typeof FLAPS)[number];

const WALL_ART = roughRect(3, 3, 594, 694, {
  seed: "gm1-11-wall",
  stroke: "#7a5c34",
  strokeWidth: 2,
  roughness: 1.5,
});

const DRAWER_ART = DRAWERS.map((d) =>
  roughRect(2, 2, 96, 54, {
    seed: `gm1-11-drawer-${d.id}`,
    stroke: "#7a5c34",
    strokeWidth: 1.4,
    roughness: 1.25,
  })
);

const PLAQUE_ART = SPECIAL.map((s) =>
  roughRect(2, 2, 96, 34, {
    seed: `gm1-11-plaque-${s.tok}`,
    stroke: "#5f4b2c",
    strokeWidth: 1.3,
    roughness: 1.2,
  })
);

const BAND_ART = roughRect(2, 2, 556, 52, {
  seed: "gm1-11-band",
  stroke: "#8a7a63",
  strokeWidth: 1.4,
  roughness: 1.2,
});

const TRAY_ART = roughRect(2, 2, 556, 80, {
  seed: "gm1-11-tray",
  stroke: "#8a6d43",
  strokeWidth: 1.6,
  roughness: 1.3,
});

const FLAP_ART: Record<Flap, ReturnType<typeof roughRect>> = {
  "3": roughRect(3, 3, 94, 74, { seed: "gm1-11-flap-3", stroke: "#7a5c34", strokeWidth: 1.6, roughness: 1.3 }),
  "4": roughRect(3, 3, 94, 74, { seed: "gm1-11-flap-4", stroke: "#7a5c34", strokeWidth: 1.6, roughness: 1.3 }),
  "5": roughRect(3, 3, 94, 74, { seed: "gm1-11-flap-5", stroke: "#7a5c34", strokeWidth: 1.6, roughness: 1.3 }),
};

const COMB_ART = [
  ...roughLine(5, 6, 75, 5, { seed: "gm1-11-comb", stroke: "#8a6a34", strokeWidth: 3.2, roughness: 1.2 }),
  ...[8, 19, 30, 41, 52, 63, 74].flatMap((x, i) =>
    roughLine(x, 6, x - 1, 22, {
      seed: `gm1-11-comb:tooth-${i}`,
      stroke: "#8a6a34",
      strokeWidth: 2.2,
      roughness: 1.1,
    })
  ),
];

const HOOK_ART = roughLine(2, 10, 8, 2, {
  seed: "gm1-11-plaque-hook",
  stroke: "#7c6133",
  strokeWidth: 1.6,
  roughness: 1.1,
});

const CHECK_PROMPT =
  'Lift a flap: how many pieces (with `<bos>`) does the toy encoder give `"gemma 2"`?';

function bandNodes(s: string, gaps: readonly number[], run: boolean): ReactNode[] {
  const chars = [...s];
  const nodes: ReactNode[] = [];
  chars.forEach((ch, idx) => {
    const gapIdx = gaps.indexOf(idx);
    if (run && gapIdx >= 0) {
      nodes.push(
        <span
          key={`notch-${idx}`}
          className="gm1-11-notch"
          style={{ "--gm1-11-i": gapIdx } as CSSProperties}
          aria-hidden="true"
        />
      );
    }
    nodes.push(
      ch === "▁" ? (
        <span key={`c-${idx}`} className="gm1-11-bandmark">
          {"\u2581"}
        </span>
      ) : (
        <span key={`c-${idx}`} className="gm1-11-bandchar">
          {ch}
        </span>
      )
    );
  });
  return nodes;
}

export default function Ch1_1Catalog() {
  const [phrase, setPhrase] = useState("the glassblower");
  const [run, setRun] = useState(false);
  const [runTick, setRunTick] = useState(0);
  const [announce, setAnnounce] = useState('"the glassblower" loaded. Press Run comb.');
  const [statusTick, setStatusTick] = useState(0);

  const [open, setOpen] = useState<Set<Flap>>(() => new Set());
  const [solved, setSolved] = useState(false);
  const [checkLine, setCheckLine] = useState("");
  const [checkTick, setCheckTick] = useState(0);

  const enc = encode(phrase);

  const say = (text: string) => {
    setAnnounce(text);
    setStatusTick((t) => t + 1);
  };

  const sayCheck = (text: string) => {
    setCheckLine(text);
    setCheckTick((t) => t + 1);
  };

  const pickSample = (s: Sample) => {
    setPhrase(s);
    setRun(false);
    say(`"${s}" loaded from its drawer chip. Press Run comb.`);
  };

  const typePhrase = (raw: string) => {
    const next = raw.toLowerCase().slice(0, 24);
    setPhrase(next);
    setRun(false);
    if (next === "") say("Phrase empty. Type a phrase or pick a chip.");
    else say(`Typed "${next}". Press Run comb.`);
  };

  const runComb = () => {
    if (phrase === "") return;
    setRun(true);
    setRunTick((t) => t + 1);
    say(
      `"${phrase}": ${enc.tokens.length} pieces — ${enc.tokens.join(", ")}. Ids ${enc.ids.join(", ")}.`
    );
  };

  const lift = (n: Flap) => {
    const next = new Set(open);
    const opening = !next.has(n);
    if (opening) next.add(n);
    else next.delete(n);
    setOpen(next);
    const nowSolved = solved || (n === "4" && opening);
    if (n === "4" && opening) setSolved(true);
    sayCheck(nowSolved ? REVEAL_11 : n === "4" ? REVEAL_11 : NUDGE_11[n]);
  };

  return (
    <div className="gm1-ch gm1-11">
      <p className="gm1-handline">One phrase in, piece tiles out.</p>

      <div className="gm1-11-cabinet">
        <svg className="gm1-11-carcass" viewBox="0 0 600 700" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <RoughG paths={WALL_ART} />
        </svg>

        <div className="gm1-11-upper">
          <div className="gm1-11-wood">
            <div className="gm1-11-plate">Real Gemma 2 catalog: 256,000 pieces</div>
            <div className="gm1-11-drawers">
              {DRAWERS.map((d, i) => (
                <div key={d.id} className="gm1-11-drawer">
                  <svg className="gm1-11-drawerrough" viewBox="0 0 100 58" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <RoughG paths={DRAWER_ART[i]} />
                  </svg>
                  <span className="gm1-11-drawertok">
                    <MonoMark text={d.tok} />
                  </span>
                  <span className="gm1-11-drawerid">{d.id}</span>
                  <span className="gm1-11-pull" aria-hidden="true" />
                </div>
              ))}
            </div>
            <p className="gm1-11-wallnote">Toy catalog · 25 pieces · ids 0–24</p>
          </div>

          <div className="gm1-11-plaques">
            <p className="gm1-11-plaquehead">real special ids</p>
            <ul className="gm1-11-plaquelist">
              {SPECIAL.map((s, i) => (
                <li key={s.tok} className="gm1-11-plaque">
                  <svg className="gm1-11-plaqueart" viewBox="0 0 100 38" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <RoughG paths={PLAQUE_ART[i]} />
                  </svg>
                  <svg className="gm1-11-plaquehook" viewBox="0 0 12 12" aria-hidden="true" focusable="false">
                    <RoughG paths={HOOK_ART} />
                  </svg>
                  <span className="gm1-11-plaquetext">
                    <MonoMark text={s.tok} />
                    <span className="gm1-11-plaqueid">{s.id}</span>
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="gm1-11-rail">
          <div className="gm1-11-phraserow">
            <div className="gm1-11-chips">
              {SAMPLES.map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`gm1-11-chip${phrase === s ? " is-on" : ""}`}
                  aria-pressed={phrase === s}
                  onClick={() => pickSample(s)}
                >
                  {`"${s}"`}
                </button>
              ))}
            </div>
            <label className="gm1-11-inputwrap">
              <span className="gm1-11-inputlabel">Type a phrase</span>
              <input
                className="gm1-11-input"
                type="text"
                value={phrase}
                maxLength={24}
                placeholder="lower-case letters, 2 or 7"
                onChange={(e) => typePhrase(e.target.value)}
              />
            </label>
          </div>

          <div className="gm1-11-bandwrap">
            <svg className="gm1-11-combmini" viewBox="0 0 80 26" aria-hidden="true" focusable="false">
              <RoughG paths={COMB_ART} />
            </svg>
            <div
              className={`gm1-11-band${run ? " is-run" : ""}${phrase === "" ? " is-empty" : ""}`}
              style={{ "--gm1-11-chars": Math.max(enc.s.length, 1) } as CSSProperties}
            >
              <svg className="gm1-11-bandrough" viewBox="0 0 560 56" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughG paths={BAND_ART} />
              </svg>
              <div className="gm1-11-bandinner">
                <span className="gm1-11-bandtext">
                  {phrase === "" ? (
                    <span className="gm1-11-emptyband">type a phrase</span>
                  ) : (
                    <span key={`${phrase}-${runTick}`}>{bandNodes(enc.s, enc.gaps, run)}</span>
                  )}
                </span>
                <span key={`comb-${runTick}-${phrase}`} className="gm1-11-combwrap" aria-hidden="true">
                  <svg className="gm1-11-comb" viewBox="0 0 80 26" focusable="false">
                    <RoughG paths={COMB_ART} />
                  </svg>
                </span>
              </div>
            </div>
            <span className="gm1-11-markspace">
              <MarginNote tone="red">marks a space</MarginNote>
            </span>
          </div>

          <div className="gm1-11-runrow">
            <button type="button" className="gm1-btn gm1-btn-primary gm1-11-run" onClick={runComb} disabled={phrase === ""}>
              Run comb
            </button>
          </div>

          <div className="gm1-11-traywrap">
            <div className="gm1-11-tray">
              <svg className="gm1-11-trayrough" viewBox="0 0 560 84" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughG paths={TRAY_ART} />
              </svg>
              {run ? (
                <div key={`tiles-${runTick}`} className="gm1-11-tiles">
                  {enc.tokens.map((tok, i) => (
                    <span
                      key={`${tok}-${i}`}
                      className={`gm1-11-piecetile${tok === "<unk>" ? " is-unk" : ""}`}
                      style={{ "--gm1-11-i": i } as CSSProperties}
                    >
                      <span className="gm1-11-piecetok">
                        <MonoMark text={tok} />
                      </span>
                      <span className="gm1-11-idstamp">{enc.ids[i]}</span>
                      {tok === "<unk>" && <span className="gm1-11-unknote">not in toy table</span>}
                    </span>
                  ))}
                </div>
              ) : (
                <span className="gm1-11-pressnote">press Run comb</span>
              )}
            </div>
            <span className="gm1-11-longest">longest piece first</span>
            <div className="gm1-11-countslip" aria-hidden={!run}>
              {run && (
                <>
                  <span className="gm1-11-count">{enc.tokens.length} pieces</span>
                  <span className="gm1-11-idlist">{`ids [${enc.ids.join(", ")}]`}</span>
                </>
              )}
            </div>
          </div>

          <p className="gm1-11-note">Released configs list 256,000; some paper tables print 256,128.</p>
        </div>

        <div className="gm1-11-plinth">
          <p className="gm1-11-prompt">
            <Rich text={CHECK_PROMPT} />
          </p>
          <div className="gm1-11-flaps">
            {FLAPS.map((n) => {
              const isOpen = open.has(n);
              const reveal = n === "4";
              return (
                <div key={n} className={`gm1-11-flapwrap${isOpen ? " is-open" : ""}`}>
                  <button
                    type="button"
                    className="gm1-11-flap"
                    aria-expanded={isOpen}
                    aria-label={`Lift flap ${n} — ${n} pieces`}
                    onClick={() => lift(n)}
                  >
                    <svg className="gm1-11-flaprough" viewBox="0 0 100 80" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                      <RoughG paths={FLAP_ART[n]} />
                    </svg>
                    <span className="gm1-11-flapnum">{n}</span>
                    <span className="gm1-11-knob" aria-hidden="true" />
                    {reveal && solved && <Tick className="gm1-11-flaptick" />}
                  </button>
                  {isOpen && (
                    <div key={`slip-${n}`} className="gm1-11-slip">
                      {reveal ? (
                        <>
                          <Tick className="gm1-11-sliptick" />
                          <Rich text={REVEAL_11} />
                        </>
                      ) : (
                        <Rich text={NUDGE_11[n]} />
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <p className="gm1-11-checkmsg gm1-11-check" role="status" aria-live="polite">
            <span key={checkTick}>{checkLine ? <Rich text={checkLine} /> : ""}</span>
          </p>
        </div>
      </div>

      <p className="gm1-sr gm1-11-status" role="status" aria-live="polite">
        <span key={statusTick}>{announce}</span>
      </p>

      <div className="gm1-prose">
        <p className="gm1-para">
          SentencePiece marks every space with <Py>▁</Py>. Greedy matching starts at the
          left and takes the longest piece the table holds at each step.
        </p>
        <p className="gm1-para">
          The toy table here is illustrative: 25 pieces, ids 0–24. Only the four special ids 0–3 match
          Gemma 2; <Py>catalog.py</Py> runs this table.
        </p>
      </div>

      <div className="gm1-code-wrap">
        <CodeBlock
          label="catalog.py"
          code={PY_CATALOG}
          output={OUT_CATALOG}
          highlightLines={[7, 10, 15]}
        />
        <ul className="gm1-code-notes">
          <li>
            <span className="gm1-code-ref">line 7</span>
            <Py>{'s = "▁" + text.replace(" ", "▁")          # SentencePiece marks every space'}</Py>
            <span className="gm1-note-body">
              <Rich text=" — SentencePiece turns every space into the visible marker `▁`, and the toy encoder also starts the string with one" />
            </span>
          </li>
          <li>
            <span className="gm1-code-ref">line 10</span>
            <Py>for j in range(len(s), i, -1):        # greedy longest match</Py>
            <span className="gm1-note-body">
              {" — try the longest slice first; the first piece found in the table is taken, then the scan jumps past it"}
            </span>
          </li>
          <li>
            <span className="gm1-code-ref">line 15</span>
            <Py>{'out = ["<bos>"] + out                     # id 2 starts the sequence'}</Py>
            <span className="gm1-note-body">
              <Rich text=" — the toy prepends `<bos>` (id 2) only; it never appends `<eos>`." />
            </span>
          </li>
        </ul>
      </div>

      <p className="gm1-bridge">Pieces become ids. Next, watch those ids ride the Gemma pipeline as arrays.</p>
    </div>
  );
}
