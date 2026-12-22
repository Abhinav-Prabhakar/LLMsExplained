import { useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughRect, roughLine, roughEllipse } from "../../../lib/rough";
import { Tick, Squiggle } from "./parts";
import "./lesson.css";

type Fate = 0 | 1 | 2;
type CardId = "mask" | "random" | "same";
type BinId = "p80" | "p10r" | "p10s";
type TargetSlot = 5 | 6;

const STRIP = ["the", "cat", "sat", "on", "the", "warm", "red", "mat", "and", "it", "slept", "today"];
const BORROWED: Record<TargetSlot, string> = { 5: "today", 6: "cat" };
const TALLY = { mask: 73, random: 11, same: 16 };

const CARDS = ["mask", "random", "same"] as const;
const CARD_LABEL: Record<CardId, string> = {
  mask: "[MASK]",
  random: "random word",
  same: "same word",
};
const BINS = ["p80", "p10r", "p10s"] as const;
const BIN_LABEL: Record<BinId, string> = {
  p80: "80%",
  p10r: "10% random",
  p10s: "10% same",
};
const CORRECT: Record<CardId, BinId> = { mask: "p80", random: "p10r", same: "p10s" };
const STATE_TAG: Record<BinId, string> = {
  p80: "in 80% bin",
  p10r: "in 10% random bin",
  p10s: "in 10% same bin",
};
const SCENE_BIN_LABEL: Record<BinId, string> = {
  p80: "80% · [MASK]",
  p10r: "10% · random word",
  p10s: "10% · unchanged",
};
const NUDGES: Record<CardId, string> = {
  mask: "[MASK] must be filed in the 80% bin — it is the main fate.",
  random: "A borrowed word is the 10% random swap.",
  same: "Leaving the word unchanged is the third fate, 10%.",
};
const HINT = "Pick a fate card first, then tap a bin.";
const CORRECT_MSG =
  "Yes — 80% [MASK], 10% random word, 10% unchanged. The true target stays in the label either way.";
const REVEAL_LINE =
  "15% of tokens are chosen; each chosen token becomes [MASK] 80% of the time, a random word 10%, or stays the same 10%.";

const TALLY_COLS: { id: "mask" | "random" | "same"; count: number }[] = [
  { id: "mask", count: TALLY.mask },
  { id: "random", count: TALLY.random },
  { id: "same", count: TALLY.same },
];

const STRIP_OUTLINE = roughRect(2, 2, 596, 76, {
  seed: "b2-mask-strip",
  stroke: "#23201c",
  strokeWidth: 1.8,
  roughness: 1.1,
});

const CARD_FRAME = roughRect(2, 2, 216, 256, {
  seed: "b2-mask-card",
  stroke: "#6e675e",
  strokeWidth: 1.5,
  roughness: 1.1,
});

function binPaths(seed: string) {
  return [
    ...roughLine(8, 8, 132, 8, { seed: `${seed}:top`, stroke: "#23201c", strokeWidth: 1.8 }),
    ...roughLine(132, 8, 121, 100, { seed: `${seed}:right`, stroke: "#23201c", strokeWidth: 1.8 }),
    ...roughLine(121, 100, 19, 100, { seed: `${seed}:bottom`, stroke: "#23201c", strokeWidth: 1.8 }),
    ...roughLine(19, 100, 8, 8, { seed: `${seed}:left`, stroke: "#23201c", strokeWidth: 1.8 }),
  ];
}

const BIN_PATHS: Record<BinId, ReturnType<typeof binPaths>> = {
  p80: binPaths("b2-mask-bin-1"),
  p10r: binPaths("b2-mask-bin-2"),
  p10s: binPaths("b2-mask-bin-3"),
};

const MASK_CODE = `import numpy as np

tokens = ["the", "cat", "sat", "on", "the", "warm", "red", "mat", "and", "it", "slept", "today"]
rng = np.random.default_rng(1)
picked = np.sort(rng.choice(12, size=2, replace=False))   # 15% of 12 = 2 targets
u = rng.random(2)
fates = np.where(u < 0.80, "[MASK]", np.where(u < 0.90, "random token", "same"))
print("targets:", [tokens[i] for i in picked])
print("fates  :", fates.tolist())

rng = np.random.default_rng(0)
u = rng.random(100)
print("100 draws:", int((u < .8).sum()), "mask |", int(((u >= .8) & (u < .9)).sum()), "random |", int((u >= .9).sum()), "same")`;

const MASK_OUT = `targets: ['warm', 'red']
fates  : ['[MASK]', 'same']
100 draws: 73 mask | 11 random | 16 same`;

function displayState(slot: TargetSlot, fate: Fate): string {
  if (fate === 0) return "[MASK]";
  if (fate === 1) return `borrowed: ${BORROWED[slot]}`;
  return `unchanged: ${STRIP[slot]}`;
}

function targetAria(slot: TargetSlot, fate: Fate): string {
  const word = STRIP[slot];
  const describe = (f: Fate) =>
    f === 0 ? "[MASK]" : f === 1 ? `borrowed word ${BORROWED[slot]}` : `unchanged (${word})`;
  const now = fate === 1 ? `borrowed word ${BORROWED[slot]}` : describe(fate);
  const next = ((fate + 1) % 3) as Fate;
  return `slot ${slot}, ${word}: currently ${now}. Tap to cycle to ${describe(next)}.`;
}

export default function Ch2_2Masking() {
  const [fates, setFates] = useState<Record<TargetSlot, Fate>>({ 5: 0, 6: 2 });
  const [selectedCard, setSelectedCard] = useState<CardId | null>(null);
  const [placed, setPlaced] = useState<Record<CardId, BinId | null>>({
    mask: null,
    random: null,
    same: null,
  });
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missCount, setMissCount] = useState(0);
  const [liveMsg, setLiveMsg] = useState("");

  const n80 = Object.values(fates).filter((f) => f === 0).length;
  const n10r = Object.values(fates).filter((f) => f === 1).length;
  const n10s = Object.values(fates).filter((f) => f === 2).length;

  const slipsFor = (bin: BinId): string[] => {
    const wanted: Fate = bin === "p80" ? 0 : bin === "p10r" ? 1 : 2;
    const slots: TargetSlot[] = [5, 6];
    return slots
      .filter((s) => fates[s] === wanted)
      .map((s) =>
        bin === "p80"
          ? `slot ${s} · [MASK]`
          : bin === "p10r"
            ? `slot ${s} · borrowed word`
            : `slot ${s} · unchanged`
      );
  };

  const cycleFate = (slot: TargetSlot) => {
    setFates((prev) => ({ ...prev, [slot]: ((prev[slot] + 1) % 3) as Fate }));
  };

  const selectCard = (id: CardId) => {
    setSelectedCard((prev) => (prev === id ? null : id));
  };

  const placeInBin = (bin: BinId) => {
    if (selectedCard === null) {
      if (check !== "solved") setLiveMsg(HINT);
      return;
    }
    setPlaced((prev) => {
      const next = { ...prev };
      for (const c of CARDS) {
        if (next[c] === bin) next[c] = null;
      }
      next[selectedCard] = bin;
      return next;
    });
    setSelectedCard(null);
    if (check === "solved") {
      setCheck("idle");
      setLiveMsg("");
    }
  };

  const fileThem = () => {
    if (check === "solved") return;
    for (const card of CARDS) {
      if (placed[card] !== CORRECT[card]) {
        setCheck("miss");
        setMissCount((n) => n + 1);
        setLiveMsg(NUDGES[card]);
        return;
      }
    }
    setCheck("solved");
    setLiveMsg(CORRECT_MSG);
  };

  const showMe = () => {
    setPlaced({ mask: "p80", random: "p10r", same: "p10s" });
    setSelectedCard(null);
    setCheck("solved");
    setLiveMsg(CORRECT_MSG);
  };

  const onCheckKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key === "Escape") setSelectedCard(null);
  };

  const blamed: CardId | null =
    check === "miss" ? (CARDS.find((c) => liveMsg === NUDGES[c]) ?? null) : null;

  const binContent = (bin: BinId): string => {
    const owner = CARDS.find((c) => placed[c] === bin);
    return owner ? CARD_LABEL[owner] : "empty";
  };

  return (
    <div className="b2-mask">
      <div className="b2-mk-stripar">
        <div className="b2-mk-bracketrow" aria-hidden="true">
          <span className="b2-mk-chosen-top">
            <MarginNote tone="pencil">15% chosen</MarginNote>
          </span>
          <svg
            className="b2-mk-bracket"
            viewBox="0 0 100 12"
            preserveAspectRatio="none"
            focusable="false"
          >
            <path
              d="M4 3 C 4 9, 10 9, 16 9 L 84 9 C 90 9, 96 9, 96 3"
              fill="none"
              stroke="#6e675e"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
        </div>

        <div className="b2-mk-stripwrap">
          <svg
            className="b2-mk-strip-outline"
            viewBox="0 0 600 80"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <Sketch paths={STRIP_OUTLINE} />
          </svg>
          <div className="b2-mk-strip" role="group" aria-label="Sentence strip with two target slots">
            {STRIP.map((word, i) => {
              const isTarget = i === 5 || i === 6;
              if (isTarget) {
                const slot = i as TargetSlot;
                const fate = fates[slot];
                return (
                  <div key={i} className="b2-mk-cell b2-mk-cell-target">
                    <svg
                      viewBox="0 0 40 40"
                      className="b2-mk-tag"
                      aria-hidden="true"
                      focusable="false"
                    >
                      <Sketch
                        paths={
                          slot === 5
                            ? roughEllipse(20, 20, 36, 36, {
                                seed: "b2-mask-tag-5",
                                stroke: "#23201c",
                                strokeWidth: 1.5,
                                fill: "#fbf7ee",
                              })
                            : roughRect(2, 2, 36, 36, {
                                seed: "b2-mask-tag-6",
                                stroke: "#23201c",
                                strokeWidth: 1.5,
                                fill: "#fbf7ee",
                              })
                        }
                      />
                      <text x="20" y="23" textAnchor="middle" className="b2-mk-tagtext">
                        target
                      </text>
                    </svg>
                    <button
                      type="button"
                      className="b2-mk-target"
                      aria-label={targetAria(slot, fate)}
                      onClick={() => cycleFate(slot)}
                    >
                      <span className="b2-mk-slotnum">{i}</span>
                      <span key={fate} className={`b2-mk-state b2-mk-state-${fate}`}>
                        {displayState(slot, fate)}
                      </span>
                    </button>
                    <span className="b2-mk-lbl">label stays {word}</span>
                  </div>
                );
              }
              return (
                <div key={i} className="b2-mk-cell">
                  <span className="b2-mk-plain">
                    <span className="b2-mk-slotnum">{i}</span>
                    <span className="b2-mk-word">{word}</span>
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="b2-mk-stripnotes">
          <span className="b2-mk-note b2-mk-sample">
            <MarginNote tone="pencil">2 of 12 sampled here</MarginNote>
          </span>
          <span className="b2-mk-note b2-mk-chosen-small">
            <MarginNote tone="pencil">15% chosen</MarginNote>
          </span>
          <span className="b2-mk-note b2-mk-arrownote">
            <svg viewBox="0 0 40 20" className="b2-mk-arrownote-svg" aria-hidden="true" focusable="false">
              <path
                d="M4 17 C 12 8, 24 5, 36 5"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
              <path
                d="M30 1.5 36 5 31 9.5"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <MarginNote tone="pencil">label stays warm</MarginNote>
          </span>
          <span className="b2-mk-note b2-mk-never">
            <MarginNote tone="ink">label never moves</MarginNote>
          </span>
        </div>
      </div>

      <div className="b2-mk-lower">
        <div className="b2-mk-left">
          <div className="b2-mk-borrowed">
            <span className="b2-mk-borrowed-head">borrowed word</span>
            <span className="b2-mk-borrowed-text">slot 5: today · slot 6: cat</span>
          </div>

          <div className="b2-mk-bins">
            {BINS.map((bin) => (
              <div key={bin} className="b2-mk-bin" role="group" aria-label={SCENE_BIN_LABEL[bin]}>
                <svg
                  className="b2-mk-bin-svg"
                  viewBox="0 0 140 108"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path d="M8 8 H132 L121 100 H19 Z" fill="#e9dfc9" />
                  <Sketch paths={BIN_PATHS[bin]} />
                </svg>
                <span className="b2-mk-bin-label">{SCENE_BIN_LABEL[bin]}</span>
                <div className="b2-mk-bin-slips">
                  {slipsFor(bin).map((txt) => (
                    <span key={txt} className="b2-mk-slip">
                      {txt}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <p className="b2-mk-tally" aria-label={`Live tally: ${n80} in 80%, ${n10r} random, ${n10s} same`}>
            {`${n80} in 80% · ${n10r} random · ${n10s} same`}
          </p>
        </div>

        <div className="b2-mk-right">
          <div className="b2-mk-tallycard">
            <svg
              className="b2-mk-card-frame"
              viewBox="0 0 220 260"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={CARD_FRAME} />
            </svg>
            <span className="b2-mk-tape b2-mk-tape-a" aria-hidden="true" />
            <span className="b2-mk-tape b2-mk-tape-b" aria-hidden="true" />
            <p className="b2-mk-cardtitle">100 draws: 73 mask · 11 random · 16 same</p>
            <div className="b2-mk-tallycols">
              {TALLY_COLS.map((col) => (
                <div key={col.id} className="b2-mk-tallycol">
                  <div className="b2-mk-marks" aria-hidden="true">
                    {Array.from({ length: col.count }, (_, i) => (
                      <span key={i} className="b2-mk-mark" />
                    ))}
                  </div>
                  <span className="b2-mk-count">
                    {col.id} {col.count}
                  </span>
                </div>
              ))}
            </div>
          </div>
          <p className="b2-mk-cardcaption">fixed sample · seed 0</p>
          <span className="b2-mk-footnote">
            <MarginNote tone="pencil">fine-tuning has no [MASK]</MarginNote>
          </span>
        </div>
      </div>

      <section
        className="b2-check b2-mk-check"
        aria-label="Check yourself: sort the fate cards into the right bins"
        onKeyDown={onCheckKeyDown}
      >
        <p className="b2-check-prompt">Sort each fate card into the right bin, then press File them.</p>
        <div className="b2-mk-checkwrap">
          <div className="b2-mk-cards">
            {CARDS.map((card) => (
              <button
                key={card}
                type="button"
                className={`b2-mk-fatecard b2-mk-shape-${card}${selectedCard === card ? " is-selected" : ""}`}
                aria-pressed={selectedCard === card}
                aria-describedby="b2-mk-status"
                onClick={() => selectCard(card)}
              >
                <span className="b2-mk-fatecard-label">{CARD_LABEL[card]}</span>
                <span className="b2-mk-fatecard-state">
                  {placed[card] ? STATE_TAG[placed[card] as BinId] : "unfiled"}
                </span>
                {blamed === card && <Squiggle className="b2-mk-card-squig" />}
              </button>
            ))}
          </div>
          {check === "solved" && (
            <span className="b2-stamped b2-mk-stamped">
              <Tick />
              stamped
            </span>
          )}
        </div>

        <div className="b2-mk-checkbins">
          {BINS.map((bin) => (
            <button
              key={bin}
              type="button"
              className={`b2-mk-checkbin${selectedCard ? " is-ready" : ""}`}
              aria-label={`${BIN_LABEL[bin]} bin: ${binContent(bin)}`}
              aria-describedby="b2-mk-status"
              onClick={() => placeInBin(bin)}
            >
              <span className="b2-mk-checkbin-label">{BIN_LABEL[bin]}</span>
              <span className={`b2-mk-checkbin-content${binContent(bin) === "empty" ? " is-empty" : ""}`}>
                {binContent(bin)}
              </span>
            </button>
          ))}
        </div>

        <div className="b2-mk-actions">
          <button type="button" className="b2-btn" onClick={fileThem}>
            File them
          </button>
          {missCount > 0 && check !== "solved" && (
            <button type="button" className="b2-linkbtn" onClick={showMe}>
              Show me
            </button>
          )}
        </div>

        <div id="b2-mk-status" className="b2-check-status" role="status" aria-live="polite">
          {liveMsg && (
            <p className={`b2-feedback ${check === "solved" ? "b2-feedback-good" : "b2-feedback-nudge"}`}>
              {liveMsg}
            </p>
          )}
          {check === "solved" && <p className="b2-reveal-line">{REVEAL_LINE}</p>}
        </div>
      </section>

      <div className="b2-prose">
        <p>
          Before the encoder sees a sentence, BERT chooses about 15% of its tokens as targets. A chosen token
          is not always hidden: 80% of the time it becomes [MASK], 10% it is swapped for a random word, and
          10% it is left alone. Either way the label stays the original word.
        </p>
      </div>

      <section className="b2-code" aria-label="Python: 15% target draw and 80/10/10 fates">
        <CodeBlock label="masking.py" code={MASK_CODE} output={MASK_OUT} highlightLines={[7, 13]} />
        <ul className="b2-points">
          <li>
            The nested <Py>np.where</Py> thresholds (<Py>u &lt; 0.80</Py>, then <Py>u &lt; 0.90</Py>) — the
            80/10/10 split in two lines.
          </li>
          <li>
            The second seed block — the fixed 100-draw tally is a separate <Py>default_rng(0)</Py> sample (
            <Py>rng.random(100)</Py>), not the two targets' fates.
          </li>
        </ul>
      </section>
    </div>
  );
}
