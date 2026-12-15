import { useState, type CSSProperties, type KeyboardEvent } from "react";
import { fmtPct, rowOdds, type BookNo } from "./pocket";
import { BookBadge, MintTick } from "./parts";
import "./book.css";

interface Station {
  id: "feed" | "lookup" | "block1" | "block2" | "readout" | "odds";
  name: string;
  books: BookNo[];
  tag: string;
  ariaShape: string;
  details: string[];
  caption: string;
}

const STATIONS: Station[] = [
  {
    id: "feed",
    name: "Tape feed",
    books: ["02"],
    tag: "(5)",
    ariaShape: "5",
    details: ["the · cat · sat · on · the"],
    caption: "Scissors cut the tape into 5 pieces: the · cat · sat · on · the. Shape: (5).",
  },
  {
    id: "lookup",
    name: "Lookup & seat",
    books: ["02"],
    tag: "(5 × 24)",
    ariaShape: "5 by 24",
    details: ["ids 12 · 27 · 41 · 33 · 12", "cut → address → row"],
    caption:
      "Each piece is an address: 12 · 27 · 41 · 33 · 12. Lookup gives 5 rows of 24 numbers. Seat stamps add position. Shape: (5 × 24).",
  },
  {
    id: "block1",
    name: "Block 1",
    books: ["03", "01"],
    tag: "(5 × 24)",
    ariaShape: "5 by 24",
    details: ["3 heads × 8", "Q K V · 15 shown, 10 masked"],
    caption:
      "Block 1 reads left only. Three heads gather; the MLP thinks wider (48); the red ribbon adds it back. Shape: (5 × 24) in, (5 × 24) out.",
  },
  {
    id: "block2",
    name: "Block 2",
    books: ["03", "01"],
    tag: "(5 × 24)",
    ariaShape: "5 by 24",
    details: ["same coat", "MLP 24 → 48 → 24"],
    caption: "Block 2 repeats the same coat. Same shape in, same shape out: (5 × 24).",
  },
  {
    id: "readout",
    name: "Read-out",
    books: ["03", "02"],
    tag: "(96)",
    ariaShape: "96",
    details: ["tied to the 96 × 24 piece table", "final norm · last row 24 → 96"],
    caption:
      "Final norm tidies all rows. The last row (24 numbers) meets the tied 96-row dictionary. Shape: (96) — one score per piece.",
  },
  {
    id: "odds",
    name: "Odds tray",
    books: ["05"],
    tag: "(96)",
    ariaShape: "96",
    details: ["softmax → odds", "flag: 7.3"],
    caption:
      "Softmax turns 96 scores into odds. Mat leads at 62.5%. The picker hasn't chosen yet — that's Book 05's job.",
  },
];

const STRIP_WORDS = ["the", "cat", "sat", "on", "the"];
const CHECK_TAGS = ["5 × 96", "96", "24"] as const;
const CHECK_NUDGES: Record<string, string> = {
  "5 × 96": "That's all five rows guessing at once. The press only asks the last row.",
  "24": "24 is the last row's width — the dictionary turns it into 96 scores.",
};
const CHECK_REVEAL = "96 logits — one score for every piece.";

function StationGlyph({ id }: { id: Station["id"] }) {
  if (id === "odds") {
    const odds = rowOdds("the", 1.0);
    return (
      <span className="b7-forward-oddsmini" aria-hidden="true">
        {odds.row.map(([name], i) => (
          <span className="b7-forward-oddsrow" key={name}>
            <span className="b7-forward-oddslabel">
              <span>{name}</span>
              <span>{fmtPct(odds.probs[i])}</span>
            </span>
            <span className="b7-forward-oddsbar">
              <span style={{ width: `${Math.max(4, odds.probs[i] * 100)}%` }} />
            </span>
          </span>
        ))}
        <span className="b7-forward-oddsrow b7-forward-oddsother">
          <span className="b7-forward-oddslabel">
            <span>other 91</span>
            <span>{fmtPct(odds.pOther)}</span>
          </span>
        </span>
      </span>
    );
  }
  const stroke = {
    fill: "none",
    stroke: "#23201C",
    strokeWidth: 1.5,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg className="b7-forward-glyph" viewBox="0 0 84 64" aria-hidden="true" focusable="false">
      {id === "feed" && (
        <g {...stroke}>
          <path d="M5 15h25l-2.5 5 2.5 5-2.5 5 2.5 5H5l2.5-5L5 25l2.5-5z" fill="#FBF7EE" />
          <path d="M45 13l18 17M63 13L45 30" />
          <circle cx="40" cy="13" r="3" />
          <circle cx="40" cy="30" r="3" />
          <g fill="#FBF7EE">
            <rect x="8" y="43" width="12" height="9" rx="1" />
            <rect x="23" y="43" width="12" height="9" rx="1" />
            <rect x="38" y="43" width="12" height="9" rx="1" />
            <rect x="53" y="43" width="12" height="9" rx="1" />
            <rect x="68" y="43" width="9" height="9" rx="1" />
          </g>
          <path d="M9 56h10M24 56h10M39 56h10M54 56h10" stroke="#4E735F" strokeWidth="2.4" />
        </g>
      )}
      {id === "lookup" && (
        <g {...stroke}>
          <text
            x="42"
            y="12"
            textAnchor="middle"
            fontSize="8.2"
            fontFamily="'Patrick Hand', cursive"
            fill="#23201C"
            stroke="none"
          >
            12 · 27 · 41 · 33 · 12
          </text>
          <path d="M20 16l8 8M64 16l-8 8" />
          <g fill="#FBF7EE">
            {Array.from({ length: 24 }, (_, i) => (
              <rect key={i} x={11 + (i % 6) * 10.2} y={30 + Math.floor(i / 6) * 6.6} width="7.6" height="4.2" rx="0.8" />
            ))}
          </g>
          <rect x="61" y="4" width="19" height="14" rx="2" fill="#F6D64A" />
          <path d="M65 11l3 3 6-6" strokeWidth="1.6" />
        </g>
      )}
      {id === "block1" && (
        <g {...stroke}>
          <path d="M12 24c1-6 5-9 8-10M26 24c0-8 4-13 9-14M42 24c2-7 7-11 12-11" stroke="#2F5D8C" strokeWidth="1.9" />
          <g fill="#FBF7EE">
            {[6, 21, 36, 51, 66].map((x) => (
              <rect key={x} x={x} y="25" width="11" height="8" rx="1.2" />
            ))}
          </g>
          <path d="M24 36h36l-7 12H31z" fill="#FBF7EE" />
          <path d="M31 48h22l-6 7H37z" fill="#FBF7EE" />
          <path d="M5 53c18 7 58 7 74 0" stroke="#C8462F" strokeWidth="2.4" />
          <path d="M42 50v9M37.5 54.5h9" stroke="#23201C" strokeWidth="2" />
        </g>
      )}
      {id === "block2" && (
        <g {...stroke}>
          <rect x="15" y="8" width="54" height="17" rx="3" fill="#FBF7EE" />
          <rect x="15" y="31" width="54" height="17" rx="3" fill="#FBF7EE" />
          <path d="M20 16.5h20M20 39.5h20" stroke="#A94835" strokeWidth="2.2" />
          <path d="M62 8v42c0 5-6 5-6 0" stroke="#C8462F" strokeWidth="2.4" />
          <circle cx="47" cy="16.5" r="2.2" fill="#F6D64A" />
          <circle cx="47" cy="39.5" r="2.2" fill="#F6D64A" />
          <path d="M58 26l4 3-4 3" />
        </g>
      )}
      {id === "readout" && (
        <g {...stroke}>
          <rect x="10" y="8" width="26" height="46" rx="2" fill="#FBF7EE" stroke="#4E735F" strokeWidth="1.7" />
          <path d="M15 15h16M15 20.5h16M15 26h16M15 31.5h16M15 37h16" stroke="#4E735F" opacity="0.65" />
          <rect x="15" y="43" width="16" height="7" fill="#F6D64A" />
          <path d="M39 45c7-10 16-10 21-3" strokeDasharray="2 3" />
          <rect x="60" y="8" width="18" height="46" rx="2" fill="#FBF7EE" stroke="#4E735F" strokeWidth="1.7" />
          <path d="M64 15h10M64 20.5h10M64 26h10M64 31.5h10M64 37h10M64 42.5h10M64 48h10" stroke="#4E735F" opacity="0.65" />
          <path d="M30 46.5h8" stroke="#2F5D8C" strokeWidth="1.8" />
        </g>
      )}
    </svg>
  );
}

function CrankArt() {
  return (
    <svg viewBox="0 0 72 72" aria-hidden="true" focusable="false" className="b7-forward-cranksvg">
      <circle cx="36" cy="36" r="30" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.8" />
      <circle cx="36" cy="36" r="23" fill="none" stroke="#B4842C" strokeWidth="2" strokeDasharray="2 5" />
      <g className="b7-forward-crankarm">
        <circle cx="36" cy="36" r="22" fill="#B4842C" stroke="#23201C" strokeWidth="1.8" />
        <circle cx="36" cy="36" r="7" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
        <path d="M36 36L58 16" stroke="#23201C" strokeWidth="3.4" strokeLinecap="round" />
        <circle cx="58" cy="16" r="8" fill="#E7C98C" stroke="#23201C" strokeWidth="1.8" />
      </g>
    </svg>
  );
}

export default function Ch1() {
  const [step, setStep] = useState(0);
  const [maxReached, setMaxReached] = useState(0);
  const [nudge, setNudge] = useState("");
  const [live, setLive] = useState("");

  const [picked, setPicked] = useState<string | null>(null);
  const [checkOk, setCheckOk] = useState(false);

  function stationSpeech(i: number) {
    const s = STATIONS[i];
    return `Station ${i + 1} of 6, ${s.name}. Shape ${s.ariaShape}.`;
  }

  function goTo(next: number, viaCrank = false) {
    const clamped = Math.max(0, Math.min(5, next));
    if (viaCrank && step >= 5) {
      const msg = "That's the end of the belt. The picker lives in 7.3.";
      setNudge(msg);
      setLive(msg);
      return;
    }
    setStep(clamped);
    setMaxReached((m) => Math.max(m, clamped));
    setNudge("");
    setLive(stationSpeech(clamped));
  }

  function advance() {
    if (step >= STATIONS.length - 1) {
      const msg = "That's the end of the belt. The picker lives in 7.3.";
      setNudge(msg);
      setLive(msg);
      return;
    }
    goTo(step + 1, true);
  }

  function onBeltKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      advance();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      goTo(step - 1);
    }
  }

  function pickTag(tag: string) {
    setPicked(tag);
    setCheckOk(tag === "96");
  }

  const active = STATIONS[step];

  return (
    <div className="b7-ch b7-forward">
      <div className="b7-forward-copy">
        <p className="b7-handline">Same shape in, same shape out.</p>
        <p className="b7-body">
          Turn the crank once and the strip moves one station. At each stop, read the shape tag hanging from
          the strip. Cutting turns a sentence into five pieces; lookup turns five pieces into five rows of
          numbers. The two blocks never change the shape. At the end, only the last row is asked to guess.
        </p>
      </div>

      <div className="b7-forward-bar" role="group" aria-label="Step through the belt">
        <button
          type="button"
          className="b7-forward-stepbtn"
          onClick={() => goTo(step - 1)}
          disabled={step === 0}
          aria-label="Back one station"
        >
          ◀
        </button>
        <button
          type="button"
          className="b7-forward-stepbtn"
          onClick={advance}
          aria-label="Turn the crank one station forward"
        >
          ▶
        </button>
      </div>

      <div className="b7-forward-stage">
        <div className="b7-forward-beltwrap" onKeyDown={onBeltKeyDown}>
          <button
            type="button"
            className="b7-forward-crank"
            onClick={advance}
            aria-label="Turn the crank one station forward"
          >
            <span
              className="b7-forward-crankbox"
              style={{ "--b7-turn": `${step * 45}deg` } as CSSProperties}
            >
              <CrankArt />
            </span>
            <span className="b7-forward-cranklabel">Turn the crank</span>
          </button>

          <div className="b7-forward-belt" role="group" aria-label="Belt stations">
            <ol className="b7-forward-stations">
              {STATIONS.map((s, i) => {
                const isActive = i === step;
                const visited = i <= maxReached;
                return (
                  <li key={s.id} className={`b7-forward-item${isActive ? " is-active" : ""}`}>
                    <button
                      type="button"
                      className={`b7-forward-station b7-forward-st-${s.id}`}
                      aria-current={isActive ? "step" : undefined}
                      aria-label={`Station ${i + 1}: ${s.name}. Shape ${s.tag}.`}
                      onClick={() => goTo(i)}
                    >
                      <span className="b7-forward-cardslot" aria-hidden="true">
                        {(i === 0 || i === 5) && (
                          <span className="b7-forward-inout">{i === 0 ? "IN" : "OUT"}</span>
                        )}
                        {isActive && (
                          <span key={`card-${step}`} className="b7-forward-card">
                            {STRIP_WORDS.map((w, wi) => (
                              <span key={wi} className="b7-forward-cardpiece">
                                {w}
                              </span>
                            ))}
                          </span>
                        )}
                      </span>

                      <span
                        key={`tag-${i}-${visited}`}
                        className={`b7-forward-tag${visited ? " is-revealed" : " is-blank"}${
                          isActive ? " is-swing" : ""
                        }`}
                        aria-hidden="true"
                      >
                        <span className="b7-forward-thread" />
                        <span className="b7-forward-tagpaper">{visited ? s.tag : "?"}</span>
                      </span>

                      <span className="b7-forward-stamp">
                        <span className="b7-forward-num" aria-hidden="true">
                          {i + 1}
                        </span>
                        <StationGlyph id={s.id} />
                        <span className="b7-forward-books" aria-hidden="true">
                          {s.books.map((b) => (
                            <BookBadge key={b} book={b} />
                          ))}
                        </span>
                      </span>

                      <span className="b7-forward-name">{s.name}</span>
                      <span className="b7-forward-detail">
                        {s.details.map((d) => (
                          <span key={d}>{d}</span>
                        ))}
                      </span>
                    </button>

                    {isActive && (
                      <p className="b7-forward-inlinenow">
                        <span className="b7-forward-now-label" aria-hidden="true">
                          now
                        </span>{" "}
                        {s.caption}
                      </p>
                    )}
                  </li>
                );
              })}
            </ol>
          </div>

          {step > 0 && (
            <button type="button" className="b7-forward-back" onClick={() => goTo(step - 1)}>
              Back one
            </button>
          )}
        </div>

        <div className="b7-forward-now">
          <span className="b7-forward-now-label">now</span>
          <p>{active.caption}</p>
          {nudge && <p className="b7-forward-nudge">{nudge}</p>}
        </div>

        <p className="b7-forward-margin">
          Q K V (5 × 8) · 3 heads · scores 5 × 5 per head · 15 shown, 10 masked · MLP 24 → 48 → 24
        </p>
        <p className="b7-forward-plate">12,288 knobs · 48 KiB</p>
      </div>

      <div className="b7-forward-check">
        <p className="b7-forward-check-prompt">
          Blank tag at Read-out: one row of 24 meets the 96-row dictionary. Which shape slides out?
        </p>
        <div className="b7-forward-tagstring" aria-hidden="true" />
        <div className="b7-forward-checktags" role="group" aria-label="Choose the Read-out shape">
          {CHECK_TAGS.map((tag) => (
            <button
              key={tag}
              type="button"
              className={`b7-forward-checktag${picked === tag ? " is-rung" : ""}${
                picked === tag && checkOk ? " is-ok" : ""
              }`}
              aria-pressed={picked === tag}
              onClick={() => pickTag(tag)}
            >
              <span className="b7-forward-checkthread" aria-hidden="true" />
              <span className="b7-forward-checkpaper">
                {tag}
                {picked === tag && checkOk && <MintTick className="b7-forward-checktick" />}
              </span>
            </button>
          ))}
        </div>
        <p className="b7-forward-checkmsg" role="status" aria-live="polite">
          {picked && checkOk && (
            <>
              <MintTick className="b7-inline-tick" /> {CHECK_REVEAL}
            </>
          )}
          {picked && !checkOk && CHECK_NUDGES[picked]}
        </p>
      </div>

      <p className="b7-bridge">It guesses. It hasn't learned yet. Time to proof it.</p>
      <div className="b7-sr" role="status" aria-live="polite">
        {live}
      </div>
    </div>
  );
}
