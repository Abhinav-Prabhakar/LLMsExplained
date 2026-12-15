import { Fragment, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { BANDS, PROMPT, picks, rolls, type Word } from "./sampler";
import { MintStamp, PaperClip, SeedStepper } from "./parts";
import "./book.css";

const INITIALS = ["D", "R", "T", "S", "Sp", "Sa"];
type TagId = "seed7a" | "seed8" | "seed7b";
type ReceiptId = "r1" | "r2" | "r3";

const TAGS: { id: TagId; label: string; seed: number }[] = [
  { id: "seed7a", label: "seed 7", seed: 7 },
  { id: "seed8", label: "seed 8", seed: 8 },
  { id: "seed7b", label: "seed 7 (again)", seed: 7 },
];

const RECEIPT_WORDS: Record<ReceiptId, Word[]> = {
  r1: picks(8),
  r2: picks(7),
  r3: picks(7),
};

const RECEIPTS: { id: ReceiptId; label: string }[] = [
  { id: "r1", label: "R1" },
  { id: "r2", label: "R2" },
  { id: "r3", label: "R3" },
];

const REVEAL =
  "Seeds 7 and 7 print the same four picks: drifted, drifted, sang, turned. Seed 8's second roll 0.625 turns to `turned` instead of another `drifted`.";

const plain = (text: string) => text.replace(/`/g, "");

function CodeText({ text }: { text: string }) {
  return (
    <>
      {text.split("`").map((part, i) =>
        i % 2 === 1 ? (
          <span key={i} className="b5-code">
            {part}
          </span>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        )
      )}
    </>
  );
}

function isCorrect(tag: TagId, receipt: ReceiptId): boolean {
  if (tag === "seed8") return receipt === "r1";
  return receipt === "r2" || receipt === "r3";
}

function nudgeFor(tag: TagId, receipt: ReceiptId): string {
  if (tag === "seed8") {
    return "Seed 8's second roll is u = 0.625 — that lands on `turned` (0.604–0.784); seed 7's second roll 0.062 stays on `drifted`.";
  }
  void receipt;
  return "Seed 7's first roll is u = 0.012 → `drifted`, then 0.062 → `drifted` again; R1 turns on roll two.";
}

function randomSeed99(): number {
  if (typeof crypto !== "undefined" && "getRandomValues" in crypto) {
    const buf = new Uint32Array(1);
    const limit = Math.floor(4294967296 / 100) * 100;
    for (let tries = 0; tries < 8; tries++) {
      crypto.getRandomValues(buf);
      if (buf[0] < limit) return buf[0] % 100;
    }
  }
  return Math.floor(Math.random() * 100);
}

export default function Ch6() {
  const reduced = usePrefersReducedMotion();
  const [seedA, setSeedA] = useState(7);
  const [seedB, setSeedB] = useState(7);
  const [live, setLive] = useState("");

  const rollsA = rolls(seedA, 4);
  const rollsB = rolls(seedB, 4);
  const wordsA = rollsA.map((r) => r.word);
  const wordsB = rollsB.map((r) => r.word);
  const same = seedA === seedB;

  useEffect(() => {
    const id = window.setTimeout(() => {
      setLive(
        `Seed ${seedA} and seed ${seedB}: ${same ? "same rolls" : "different rolls"}. Tape A: ${wordsA.join(
          ", "
        )}. Tape B: ${wordsB.join(", ")}.`
      );
    }, 100);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seedA, seedB]);

  // ----- matching check -----
  const [held, setHeld] = useState<TagId | null>(null);
  const [links, setLinks] = useState<Partial<Record<TagId, ReceiptId>>>({});
  const [wrong, setWrong] = useState<{ tag: TagId; receipt: ReceiptId } | null>(null);
  const [attempts, setAttempts] = useState(0);
  const [showAnswer, setShowAnswer] = useState(false);
  const [matchNews, setMatchNews] = useState("");
  const [nudge, setNudge] = useState<string | null>(null);
  const [threads, setThreads] = useState<
    { key: string; x1: number; y1: number; x2: number; y2: number; ok: boolean }[]
  >([]);
  const [size, setSize] = useState({ w: 0, h: 0 });

  const checkRef = useRef<HTMLDivElement>(null);
  const tagRefs = useRef<Partial<Record<TagId, HTMLButtonElement | null>>>({});
  const recRefs = useRef<Partial<Record<ReceiptId, HTMLButtonElement | null>>>({});
  const wrongTimer = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
    };
  }, []);

  const completed = TAGS.every((t) => {
    const rid = links[t.id];
    return rid !== undefined && isCorrect(t.id, rid);
  });
  const wasComplete = useRef(false);

  useEffect(() => {
    if (completed && !wasComplete.current) {
      setMatchNews(`All three matched. ${plain(REVEAL)}`);
    }
    wasComplete.current = completed;
  }, [completed]);

  useLayoutEffect(() => {
    const wrap = checkRef.current;
    if (!wrap) return;
    const measure = () => {
      const box = wrap.getBoundingClientRect();
      setSize({ w: box.width, h: box.height });
      const next: { key: string; x1: number; y1: number; x2: number; y2: number; ok: boolean }[] = [];
      const push = (key: string, tag: TagId, rid: ReceiptId, ok: boolean) => {
        const t = tagRefs.current[tag]?.getBoundingClientRect();
        const r = recRefs.current[rid]?.getBoundingClientRect();
        if (!t || !r) return;
        next.push({
          key,
          x1: t.right - box.left - 12,
          y1: t.top - box.top + 17,
          x2: r.left - box.left + 9,
          y2: r.top - box.top + 17,
          ok,
        });
      };
      (Object.entries(links) as [TagId, ReceiptId][]).forEach(([tag, rid]) => {
        if (rid) push(`ok-${tag}-${rid}`, tag, rid, true);
      });
      if (wrong) push(`wrong-${wrong.tag}-${wrong.receipt}`, wrong.tag, wrong.receipt, false);
      setThreads(next);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(wrap);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [links, wrong, completed, held]);

  const receiptNumber = (rid: ReceiptId) => rid.slice(1);

  const dropWrongSoon = () => {
    if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
    wrongTimer.current = window.setTimeout(
      () => {
        setWrong(null);
        wrongTimer.current = null;
      },
      reduced ? 250 : 500
    );
  };

  const activateTag = (tagId: TagId) => {
    setNudge(null);
    if (links[tagId]) {
      setLinks((prev) => {
        const copy = { ...prev };
        delete copy[tagId];
        return copy;
      });
      setHeld(null);
      setMatchNews(`${TAGS.find((t) => t.id === tagId)?.label} unlinked. Thread removed.`);
      return;
    }
    setHeld(tagId);
    const tag = TAGS.find((t) => t.id === tagId);
    setMatchNews(`${tag?.label} held. Pick a receipt.`);
  };

  const activateReceipt = (rid: ReceiptId) => {
    const owner = (Object.entries(links) as [TagId, ReceiptId][]).find(([, r]) => r === rid)?.[0];
    if (owner) {
      setNudge(null);
      setLinks((prev) => {
        const copy = { ...prev };
        delete copy[owner];
        return copy;
      });
      setHeld(null);
      setMatchNews(`Receipt ${receiptNumber(rid)} unlinked. Thread removed.`);
      return;
    }
    if (!held) {
      setNudge(null);
      setMatchNews("Pick a seed tag first, then a receipt.");
      return;
    }
    const tag = TAGS.find((t) => t.id === held);
    if (!tag) return;
    if (isCorrect(held, rid)) {
      setLinks((prev) => {
        const copy: Partial<Record<TagId, ReceiptId>> = {};
        (Object.entries(prev) as [TagId, ReceiptId][]).forEach(([t, r]) => {
          if (r !== rid && t !== held) copy[t] = r;
        });
        copy[held] = rid;
        return copy;
      });
      const label = tag.label;
      setHeld(null);
      setWrong(null);
      setNudge(null);
      setMatchNews(`${label} connected to receipt ${receiptNumber(rid)} — matched.`);
      return;
    }
    // wrong match
    const message = nudgeFor(held, rid);
    setAttempts((n) => n + 1);
    setWrong({ tag: held, receipt: rid });
    setNudge(message);
    setMatchNews(plain(message));
    dropWrongSoon();
  };

  const undoThreads = () => {
    if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
    setLinks({});
    setHeld(null);
    setWrong(null);
    setShowAnswer(false);
    setNudge(null);
    setMatchNews("Undo thread. All threads cleared.");
  };

  const revealAnswer = () => {
    if (wrongTimer.current) window.clearTimeout(wrongTimer.current);
    setLinks({ seed7a: "r2", seed8: "r1", seed7b: "r3" });
    setHeld(null);
    setWrong(null);
    setShowAnswer(true);
    setNudge(null);
    setMatchNews(`${plain(REVEAL)} Same seed, same rolls.`);
  };

  const tickStyle = (u: number): CSSProperties => ({ left: `${u * 100}%` });

  return (
    <div className="b5-root b5-ch6">
      <p className="b5-handline b5-hand">
        Seed 7, again → same picks.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch6-punchrow">
        <SeedStepper id="b5-ch6-a" label="Seed A" value={seedA} onChange={setSeedA} />
        <div className="b5-ch6-punch" aria-hidden="true">
          <span className="b5-ch6-punch-wheel">
            <i>{String(seedA).padStart(2, "0")}</i>
            <i>{String(seedB).padStart(2, "0")}</i>
          </span>
          <span className="b5-ch6-punch-lever" />
          {same ? <span className="b5-ch6-burst">✳</span> : null}
        </div>
        <SeedStepper id="b5-ch6-b" label="Seed B" value={seedB} onChange={setSeedB} />
      </div>

      <div className="b5-ch6-punchunder">
        <button
          type="button"
          className="b5-btn b5-ch6-random"
          onClick={() => {
            const next = randomSeed99();
            setSeedB(next);
          }}
        >
          <svg viewBox="0 0 26 26" aria-hidden="true" focusable="false">
            <rect x="4" y="4" width="18" height="18" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.8" />
            <circle cx="9.5" cy="9.5" r="1.4" fill="#23201C" />
            <circle cx="16.5" cy="16.5" r="1.4" fill="#23201C" />
            <circle cx="16.5" cy="9.5" r="1.4" fill="#23201C" />
            <circle cx="9.5" cy="16.5" r="1.4" fill="#23201C" />
            <circle cx="13" cy="13" r="1.4" fill="#C8462F" />
          </svg>
          Random seed B
        </button>
        <p className="b5-ch6-note-main">seed changes the stream, not the prompt or the odds.</p>
      </div>
      <p className="b5-pencil-note b5-ch6-startnote">a seed is the starting number, not a new fan.</p>

      <div className="b5-ch6-ruler" aria-label="Zero to one ruler with both seeds' rolls">
        <div className="b5-ch6-legend" aria-hidden="true">
          <span><i className="b5-ch6-solid" /> solid: Seed A</span>
          <span><i className="b5-ch6-dashed" /> - - dashed: Seed B</span>
          <span className="b5-pencil-note">seed → stream</span>
        </div>
        <div className="b5-ch6-ruler-inner">
          <div className="b5-ch6-bands" aria-hidden="true">
            {BANDS.slice(0, 6).map((b, i) => (
              <span key={b} style={{ width: `${(BANDS[i + 1] - b) * 100}%` }}>
                <i className="b5-hand">{INITIALS[i]}</i>
              </span>
            ))}
          </div>
          <div className="b5-ch6-ticks" aria-hidden="true">
            {rollsA.map((r, i) => (
              <span key={`a-${i}`} className="b5-ch6-tick b5-is-a" style={tickStyle(r.u)} />
            ))}
            {rollsB.map((r, i) => (
              <span key={`b-${i}`} className="b5-ch6-tick b5-is-b" style={tickStyle(r.u)} />
            ))}
            {same ? <span className="b5-hand b5-ch6-abeq" style={tickStyle(rollsA[0].u)}>A=B</span> : null}
          </div>
          <div className="b5-ch6-bounds" aria-hidden="true">
            {BANDS.map((b) => (
              <span key={b} style={{ left: `${b * 100}%` }}>{b.toFixed(3)}</span>
            ))}
          </div>
        </div>
      </div>

      <p className="b5-pencil-note b5-ch6-realnote">
        toy model: exact. Real models: same prompt + settings + model version usually repeat.
      </p>

      <span className="b5-hand b5-ch6-sharedprompt">{PROMPT}</span>

      <div className={`b5-ch6-tapes-wrap${same ? " b5-is-same" : ""}`}>
        <div className="b5-ch6-receipt" aria-label={`Tape A, seed ${seedA}`} aria-describedby="b5-ch6-u-a">
          <span className="b5-ch6-clip" aria-hidden="true" />
          <span className="b5-ch6-tapehead b5-hand">Tape A</span>
          <p className="b5-ch6-reprompt">{PROMPT}</p>
          <ol key={`a-${seedA}`} className="b5-ch6-lines">
            {rollsA.map((r, i) => (
              <li key={i} style={{ animationDelay: `${i * 70}ms` }}>
                <span className="b5-hand b5-ch6-word">{r.word}</span>
                <em className="b5-ch6-u">u = {r.uStr}</em>
              </li>
            ))}
          </ol>
          <p id="b5-ch6-u-a" className="b5-ch6-ucap">
            u {rollsA.map((r) => r.uStr).join(" · ")}
          </p>
          <span className="b5-ch6-zig" aria-hidden="true" />
        </div>

        <div className="b5-ch6-verdict">
          {same ? (
            <>
              <span className="b5-ch6-stamp b5-hand">same rolls · same picks</span>
              <p className="b5-ch6-verdict-text">Same seed, same four rolls: same picks.</p>
            </>
          ) : (
            <>
              <span className="b5-ch6-diff b5-hand">different rolls · different picks</span>
              <p className="b5-ch6-verdict-text">
                Different seeds, different rolls. Seed {seedA} rolled {rollsA[0].uStr} first; seed {seedB} rolled{" "}
                {rollsB[0].uStr}.
              </p>
            </>
          )}
          {same ? <PaperClip className="b5-ch6-paperclip" /> : null}
        </div>

        <div className="b5-ch6-receipt" aria-label={`Tape B, seed ${seedB}`} aria-describedby="b5-ch6-u-b">
          <span className="b5-ch6-clip" aria-hidden="true" />
          <span className="b5-ch6-tapehead b5-hand">Tape B</span>
          <p className="b5-ch6-reprompt">{PROMPT}</p>
          <ol key={`b-${seedB}`} className="b5-ch6-lines">
            {rollsB.map((r, i) => (
              <li key={i} style={{ animationDelay: `${i * 70}ms` }}>
                <span className="b5-hand b5-ch6-word">{r.word}</span>
                <em className="b5-ch6-u">u = {r.uStr}</em>
              </li>
            ))}
          </ol>
          <p id="b5-ch6-u-b" className="b5-ch6-ucap">
            u {rollsB.map((r) => r.uStr).join(" · ")}
          </p>
          <span className="b5-ch6-zig" aria-hidden="true" />
        </div>
      </div>

      <aside className="b5-ch6-match" aria-label="Thread each seed tag to the receipt it printed">
        <p className="b5-ch6-match-prompt">
          Two receipts share a seed. Thread each seed tag to the receipt it printed. Tap a seed tag, then a receipt.
        </p>
        <div className="b5-ch6-matchboard" ref={checkRef}>
          <svg className="b5-ch6-threads" width={size.w} height={size.h} viewBox={`0 0 ${size.w} ${size.h}`} aria-hidden="true">
            {threads.map((t) => {
              const bend = Math.max(24, Math.abs(t.x2 - t.x1) * 0.45);
              return (
                <g key={t.key} className={`${t.ok ? "b5-is-ok" : "b5-is-wrong"}${showAnswer ? " b5-is-answer" : ""}`}>
                  <path
                    d={`M ${t.x1} ${t.y1} C ${t.x1 + bend} ${t.y1}, ${t.x2 - bend} ${t.y2}, ${t.x2} ${t.y2}`}
                    fill="none"
                    stroke={t.ok ? "#2F5D8C" : "#C8462F"}
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeDasharray={t.ok ? undefined : "4 4"}
                  />
                  {t.ok ? <circle cx={t.x2} cy={t.y2} r="5" fill="#BFE3C6" stroke="#23201C" strokeWidth="1.4" /> : null}
                </g>
              );
            })}
          </svg>

          <div className="b5-ch6-tags">
            {TAGS.map((tag) => {
              const linked = links[tag.id];
              return (
                <button
                  key={tag.id}
                  ref={(el) => {
                    tagRefs.current[tag.id] = el;
                  }}
                  type="button"
                  className={`b5-ch6-tag${held === tag.id ? " b5-is-held" : ""}${linked ? " b5-is-linked" : ""}`}
                  aria-pressed={held === tag.id}
                  aria-label={`${tag.label}${linked ? `, linked to receipt ${receiptNumber(linked)}` : ""}`}
                  onClick={() => activateTag(tag.id)}
                >
                  <span className="b5-hand b5-ch6-taglabel">{tag.label}</span>
                  <span className="b5-ch6-tag-hole" aria-hidden="true" />
                  {held === tag.id ? <em className="b5-hand">held</em> : null}
                  {linked ? <span className="b5-ch6-matched b5-hand">matched</span> : null}
                </button>
              );
            })}
          </div>

          <div className="b5-ch6-receipts">
            {RECEIPTS.map((rec) => {
              const linkedTag = (Object.entries(links) as [TagId, ReceiptId][]).find(([, r]) => r === rec.id)?.[0];
              const isWrong = wrong?.receipt === rec.id;
              return (
                <button
                  key={rec.id}
                  ref={(el) => {
                    recRefs.current[rec.id] = el;
                  }}
                  type="button"
                  className={`b5-ch6-stub${linkedTag ? " b5-is-linked" : ""}${isWrong && !reduced ? " b5-is-shaking" : ""}`}
                  aria-label={`Receipt ${receiptNumber(rec.id)}: ${RECEIPT_WORDS[rec.id].join(", ")}${linkedTag ? ", linked" : ""}`}
                  onClick={() => activateReceipt(rec.id)}
                >
                  <span className="b5-ch6-stubhead b5-hand">{rec.label}</span>
                  <span className="b5-ch6-stubwords">{RECEIPT_WORDS[rec.id].join(" · ")}</span>
                  <span className="b5-ch6-stubclip" aria-hidden="true" />
                  {linkedTag ? <span className="b5-ch6-matched b5-hand">matched</span> : null}
                </button>
              );
            })}
          </div>
        </div>

        <div className="b5-ch6-match-actions">
          <button type="button" className="b5-textbtn" onClick={undoThreads}>
            Undo thread
          </button>
          {attempts >= 2 && !completed && !showAnswer ? (
            <button type="button" className="b5-textbtn" onClick={revealAnswer}>
              Show answer
            </button>
          ) : null}
        </div>

        <div className="b5-ch6-match-result">
          {completed ? (
            <>
              <MintStamp label="same seed" size={62} className="b5-ch6-matchstamp" />
              <p className="b5-ch6-matchyes">Same seed, same rolls.</p>
            </>
          ) : null}
          {nudge && !completed && !showAnswer ? (
            <p className="b5-ch6-nudge">
              <CodeText text={nudge} />
            </p>
          ) : null}
          {completed || showAnswer ? (
            <p className="b5-pencil-note b5-ch6-reveal">
              <CodeText text={REVEAL} />
            </p>
          ) : null}
        </div>
        <div className="b5-sr" aria-live="polite">{matchNews}</div>
      </aside>

      <div className="b5-sr" aria-live="polite">{live}</div>

      <p className="b5-bodytext b5-prose">
        Random rolls look lawless, but a computer makes them from a small recipe: start with a number, the seed, then
        churn out a stream of values between 0 and 1. Feed those values to the 0–1 ruler and cards come out. Same
        prompt, same settings, same seed: the same stream, so the same picks. Change the seed and the stream changes,
        so the story wanders. That is why runs vary, and how to make one repeat when you need to compare or debug.
      </p>

      <p className="b5-bridge">The die, the dial, the trim, the loop, the notes: ready to build?</p>
    </div>
  );
}
