import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py } from "../../kit/ui";
import {
  BASE_VOCAB,
  CORPUS,
  CORPUS_BYTES,
  CORPUS_TOKENS,
  STEPS,
  boardAt,
  columnsAt,
  pairKey,
  pairLabel,
  type PairCount,
} from "./bpe";
import {
  BeadString,
  Gpt2Card,
  LabCard,
  PressArm,
  PressHand,
  TallyMarks,
} from "./parts";
import "./lesson.css";

const FEEDBACK = [
  "Tied at 6 — leftmost wins. Fused: ␣l.",
  "Tied at 6 again — leftmost. Fused: ␣lo.",
  "␣low ×6. The space stays glued to the front.",
  "␣lowe ×3. Not a word — and that's fine. Frequency decides.",
  "␣lower ×2. Now 'lower' is one charm.",
  "Tied at 1 — ␣lowe + s is leftmost. Fused: ␣lowes.",
  "Done: every word is one charm. 31 bytes became 6 tokens.",
];

const PY_BPE = `from collections import Counter

def train_bpe(words, n_merges):
    words, rules = [list(w) for w in words], []
    for _ in range(n_merges):
        counts = Counter(p for w in words for p in zip(w, w[1:]))
        pair, n = counts.most_common()[0]          # ties: first seen left to right
        rules.append(("".join(pair), n))
        for k, w in enumerate(words):              # fuse every copy of pair
            out, i = [], 0
            while i < len(w):
                hit = w[i:i + 2] == list(pair)
                out.append(w[i] + w[i+1] if hit else w[i]); i += 2 if hit else 1
            words[k] = out
    return rules, ["".join(w) for w in words]

rules, toks = train_bpe([" low"]*3 + [" lower"]*2 + [" lowest"], 7)
print(rules); print(toks)`;

const OUT_BPE = `[(' l', 6), (' lo', 6), (' low', 6), (' lowe', 3), (' lower', 2), (' lowes', 1), (' lowest', 1)]
[' low', ' low', ' low', ' lower', ' lower', ' lowest']`;

const CHECK_STRIPS = [
  { symbols: ["␣lo", "w"], count: 3 },
  { symbols: ["␣lo", "w", "e", "r"], count: 2 },
  { symbols: ["␣lo", "w", "e", "s", "t"], count: 1 },
];

const CHECK_ROWS = [
  { a: "␣lo", b: "w", count: 6, wrong: false },
  { a: "w", b: "e", count: 3, wrong: true },
  { a: "e", b: "r", count: 2, wrong: false },
  { a: "e", b: "s", count: 1, wrong: false },
  { a: "s", b: "t", count: 1, wrong: false },
];

const CHECK_RIGHT = "Right — ␣lo + w has 6 tallies, w + e only 3. Counts decide.";
const CHECK_NUDGE =
  "That pair really is the busiest — but the apprentice skipped it. Find the pair he wrongly tagged.";

function symClass(sym: string): string {
  return `l1-cs${sym === "␣" ? " is-space" : ""}${sym.length > 1 ? " is-long" : ""}`;
}

export default function Ch1_1Bpe() {
  const [step, setStep] = useState(0);
  const [msg, setMsg] = useState("Tap the busiest pair.");
  const [msgKind, setMsgKind] = useState<"idle" | "good" | "nudge">("idle");
  const [arm, setArm] = useState<{ n: number; kind: "down" | "shake" }>({ n: 0, kind: "down" });
  const [openCheck, setOpenCheck] = useState(false);
  const [caught, setCaught] = useState(false);
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"idle" | "good" | "nudge">("idle");
  const focusNew = useRef(false);
  const newChipRef = useRef<HTMLSpanElement | null>(null);

  const complete = step === STEPS.length;
  const columns = columnsAt(step);
  const board = boardAt(step);
  const latestAdded = step > 0 ? STEPS[step - 1].added : null;
  const vocab: string[] = [...BASE_VOCAB, ...STEPS.slice(0, step).map((s) => s.added)];

  useEffect(() => {
    if (!focusNew.current) return;
    focusNew.current = false;
    newChipRef.current?.focus({ preventScroll: true });
  }, [step]);

  const press = (p: PairCount) => {
    if (complete) return;
    const cur = STEPS[step];
    const winner = { a: cur.pair[0], b: cur.pair[1] };
    if (p.key === pairKey(cur.pair[0], cur.pair[1])) {
      const next = step + 1;
      focusNew.current = true;
      setStep(next);
      setArm((a) => ({ n: a.n + 1, kind: "down" }));
      setMsg(FEEDBACK[step]);
      setMsgKind("good");
      if (next === STEPS.length) setOpenCheck(true);
      return;
    }
    setArm((a) => ({ n: a.n + 1, kind: "shake" }));
    if (p.count === cur.count) {
      setMsg(
        `Tied at ${cur.count}, but ${pairLabel(winner)} is seen first, left to right. It presses first.`
      );
    } else {
      setMsg(
        `Count the tallies: ${pairLabel(p)} has ${p.count}, ${pairLabel(winner)} has ${cur.count}. The press only fuses the busiest pair.`
      );
    }
    setMsgKind("nudge");
  };

  const reset = () => {
    setStep(0);
    setMsg("Tap the busiest pair.");
    setMsgKind("idle");
    setOpenCheck(false);
    setCaught(false);
    setCheckMsg("");
    setCheckKind("idle");
  };

  const checkTap = (row: (typeof CHECK_ROWS)[number]) => {
    if (row.wrong) {
      setCaught(true);
      setCheckMsg(CHECK_RIGHT);
      setCheckKind("good");
    } else {
      setCheckMsg(CHECK_NUDGE);
      setCheckKind("nudge");
    }
  };

  return (
    <div className="l1-ch l1-bpe">
      <p className="l1-handline l1-handline-top">Run the merge press.</p>

      <div className={`l1-workbench${complete ? " is-complete" : ""}`}>
        {/* wooden tray with bead strings + press arm */}
        <div className="l1-tray">
          <p className="l1-space-note">
            <svg viewBox="0 0 34 14" aria-hidden="true" focusable="false">
              <path
                d="M2 11 C 8 4, 16 3, 30 6 M 24 1 L 31 6 L 24 10"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            space bead ␣ sticks to the front
          </p>
          <div className="l1-tray-main">
            <div className="l1-tray-cols">
              {columns.map((symbols, i) => (
                <div className="l1-col" key={i}>
                  <BeadString
                    symbols={symbols}
                    added={latestAdded}
                    stepKey={step}
                    col={i}
                  />
                  <span className="l1-col-count">×{CORPUS[i].count}</span>
                </div>
              ))}
            </div>
            {!complete && (
              <div className="l1-arm-wrap">
                <PressArm pulse={arm.n} kind={arm.kind} />
                <span className="l1-arm-note">press = fuse every copy</span>
              </div>
            )}
          </div>
          {complete && (
            <div className="l1-tray-done">
              <span className="l1-mint-stamp">one charm per word</span>
              <p className="l1-foot-strip">
                {CORPUS_BYTES} bytes → {CORPUS_TOKENS} tokens
              </p>
            </div>
          )}

          {/* vocabulary strip */}
          <div className="l1-vocab">
            <span className="l1-vocab-label">vocabulary</span>
            <div className="l1-vocab-chips">
              {vocab.map((sym, i) => {
                const latest = i === vocab.length - 1 && step > 0;
                return (
                  <span
                    key={`${i}-${sym}`}
                    ref={latest ? newChipRef : undefined}
                    tabIndex={latest ? -1 : undefined}
                    className={`l1-vchip${sym.length > 1 ? " is-charm" : ""}${
                      sym === "␣" ? " is-space" : ""
                    }${latest ? " is-latest" : ""}`}
                  >
                    {sym}
                  </span>
                );
              })}
            </div>
          </div>
        </div>

        {/* counters + chalk tally board */}
        <div className="l1-board-wrap">
          <div className="l1-board-head">
            <span className="l1-press-hand-wrap">
              <PressHand pulse={arm.n} kind={arm.kind} />
              <span className="l1-arm-note">press = fuse every copy</span>
            </span>
            <span className="l1-counter">merge {Math.min(step + 1, STEPS.length)} of 7</span>
            <span className="l1-counter">vocabulary: 8 → 15</span>
            <button type="button" className="l1-reset" onClick={reset}>
              <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                <path
                  d="M19.5 12a7.5 7.5 0 1 1-2.4-5.5 M19.5 4.2 V9 h-4.8"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              Reset press
            </button>
          </div>

          <div className="l1-chalkboard">
            <span className="l1-board-tape">tie? leftmost wins</span>
            {complete ? (
              <div className="l1-ledger">
                <p className="l1-ledger-line">
                  8 base + 7 merges = 15 tokens: ␣, l, o, w, e, r, s, t, ␣l, ␣lo, ␣low, ␣lowe,
                  ␣lower, ␣lowes, ␣lowest
                </p>
              </div>
            ) : (
              <>
                <div className="l1-chalk-notes">
                  <span className="l1-chalk-note">frequency, not spelling</span>
                  {step >= 4 && (
                    <span className="l1-chalk-note l1-chalk-stop">␣lowe is a normal stop</span>
                  )}
                </div>
                <div className="l1-chips">
                  {board.map((p) => (
                    <button
                      key={p.key}
                      type="button"
                      className="l1-chip"
                      onClick={() => press(p)}
                      aria-label={`${p.a} plus ${p.b}, ${p.count} ${
                        p.count === 1 ? "tally" : "tallies"
                      }`}
                    >
                      <span className="l1-chip-pair">
                        <span className={symClass(p.a)}>{p.a}</span>
                        <span className="l1-plus">+</span>
                        <span className={symClass(p.b)}>{p.b}</span>
                      </span>
                      <span className="l1-chip-tally">
                        <TallyMarks n={p.count} />
                        <span className="l1-chip-count">{p.count}</span>
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>

          <p
            className={`l1-feedback g-feedback${
              msgKind === "good" ? " g-feedback-good" : msgKind === "nudge" ? " g-feedback-nudge" : ""
            }`}
            role="status"
            aria-live="polite"
          >
            {msg}
          </p>
        </div>

        {/* spot-the-bug check strip */}
        <div className="l1-check">
          <button
            type="button"
            className="l1-check-tab"
            aria-expanded={openCheck}
            aria-controls="l1-check-body"
            onClick={() => setOpenCheck((v) => !v)}
          >
            Check the apprentice
            <svg viewBox="0 0 12 8" aria-hidden="true" focusable="false">
              <path
                d="M1 1.5 6 6.5l5-5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>

          {openCheck && (
            <div id="l1-check-body" className="l1-check-body">
              <p className="l1-check-micro">Find the wrong tag.</p>
              <p className="l1-check-prompt">
                Two presses in. Tap the pair the apprentice wrongly tagged 'press me'.
              </p>

              <div className="l1-check-beads" aria-hidden="true">
                {CHECK_STRIPS.map((strip, i) => (
                  <span className="l1-check-strip" key={i}>
                    <BeadString symbols={strip.symbols} stepKey={-1} />
                    <span className="l1-col-count">×{strip.count}</span>
                  </span>
                ))}
              </div>

              <div className="l1-check-rows">
                {CHECK_ROWS.map((row) => (
                  <button
                    key={`${row.a}-${row.b}`}
                    type="button"
                    className={`l1-check-row${row.wrong ? " is-flag" : ""}${
                      row.wrong && caught ? " is-caught" : ""
                    }`}
                    onClick={() => checkTap(row)}
                  >
                    <span className="l1-check-pair">
                      <span className={symClass(row.a)}>{row.a}</span>
                      <span className="l1-plus">+</span>
                      <span className={symClass(row.b)}>{row.b}</span>
                    </span>
                    <span className="l1-check-tally">
                      <TallyMarks n={row.count} />
                      <span className="l1-check-count">{row.count}</span>
                    </span>
                    {row.wrong && <span className="l1-flag">press me: e loves w</span>}
                    {row.wrong && caught && <span className="l1-caught-stamp">caught</span>}
                  </button>
                ))}
              </div>

              {caught && (
                <div className="l1-fuse-demo">
                  <span className={symClass("␣lo")}>␣lo</span>
                  <span className="l1-plus">+</span>
                  <span className={symClass("w")}>w</span>
                  <span className="l1-fuse-arrow" aria-hidden="true">
                    →
                  </span>
                  <span className="l1-charm l1-charm-sm">␣low</span>
                </div>
              )}

              <p
                className={`l1-feedback l1-check-feedback g-feedback${
                  checkKind === "good"
                    ? " g-feedback-good"
                    : checkKind === "nudge"
                      ? " g-feedback-nudge"
                      : ""
                }`}
                role="status"
                aria-live="polite"
              >
                {checkMsg}
              </p>
            </div>
          )}
        </div>

        {/* completion cards */}
        {complete && (
          <div className="l1-cards">
            <Gpt2Card />
            <LabCard />
          </div>
        )}
      </div>

      <p className="l1-para l1-para-after">
        Byte-level BPE starts from raw symbols — letters and a space bead{" "}
        <span className="l1-glyph">␣</span>. Count neighbouring pairs, fuse the busiest, repeat.
      </p>

      <div className="l1-code-wrap">
        <CodeBlock
          label="gpt2/bpe.py"
          code={PY_BPE}
          output={OUT_BPE}
          highlightLines={[7, 12]}
        />
        <ul className="l1-code-notes">
          <li>
            <span className="l1-code-ref">line 7</span>
            <Py>counts.most_common()[0]</Py>
            <span className="l1-note-hand">busiest pair; ties go to the pair seen first</span>
          </li>
          <li>
            <span className="l1-code-ref">line 12</span>
            <Py>hit = w[i:i + 2] == list(pair)</Py>
            <span className="l1-note-hand">fuse every copy, in every word</span>
          </li>
        </ul>
        <p className="l1-lead-note">
          <span className="l1-mono-inline">' l'</span> begins with a real space — the ␣ bead.
          Counter.most_common() keeps first-seen order for equal counts, which matches the{" "}
          <span className="l1-hand-inline">tie? leftmost wins</span> rule.
        </p>
      </div>

      <p className="l1-bridge">
        <svg viewBox="0 0 36 16" aria-hidden="true" focusable="false">
          <path
            d="M2 9 C 10 7, 20 9, 32 8 M 26 3 L 33 8 L 26 13"
            fill="none"
            stroke="#2F5D8C"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        Tokens are IDs. Next, a batch of them becomes arrays.
      </p>
    </div>
  );
}
