import { useState } from "react";
import { roughLine, roughRect } from "../../lib/rough";
import { CANONICAL_SLIPS, ID_OF, TAPE } from "./data";
import { Bridge, RoughPaths, ScissorsIcon, WithNotches } from "./parts";
import "./book.css";

const STOP_COUNT = 4;

const NEXT_FEEDBACK = [
  "Back to the start. The tape is just text again.",
  "Hand one: cut. Five slips from one tape. The model still can't read a single one.",
  "Hand two: tag. Every slip gets a number from the shelf ledger.",
  "Hand three: pin. Each tag points to a row of numbers — a spot on the map. That is the first job.",
];

const INITIAL_LIVE = "Stop 0 of 3. Ring the bell or press Next hand.";

const WIDE_PINS: Array<{ word: string; x: number; y: number; label: string; lx: number; ly: number }> = [
  { word: "the", x: 126, y: 42, label: "the", lx: 55, ly: 17 },
  { word: "␣un", x: 86, y: 82, label: "␣un", lx: 37.5, ly: 53 },
  { word: "believ", x: 114, y: 130, label: "believ", lx: 29, ly: 82.5 },
  { word: "able", x: 218, y: 120, label: "able", lx: 74, ly: 84 },
  { word: "␣bread", x: 166, y: 72, label: "␣bread", lx: 69, ly: 34 },
];

/** The wall map board — shared between the wide panorama and the compact band. */
function MapBoard({ step, uid }: { step: number; uid: string }) {
  const frame = roughRect(2, 2, 242, 156, {
    seed: `b2-201-map-${uid}`,
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.5,
  });
  return (
    <div className="b2-ch0-mapboard">
      <svg viewBox="0 0 246 160" aria-hidden="true" focusable="false">
        <defs>
          <pattern id={`b2-ch0-dots-${uid}`} width="11" height="11" patternUnits="userSpaceOnUse">
            <circle cx="1" cy="1" r="0.75" fill="rgba(110,103,94,0.38)" />
          </pattern>
        </defs>
        <rect x="1" y="1" width="244" height="158" rx="2" fill="#f7f0df" />
        <rect x="1" y="1" width="244" height="158" rx="2" fill={`url(#b2-ch0-dots-${uid})`} />
        <RoughPaths paths={frame} />
        <rect x="8" y="-3" width="26" height="10" fill="rgba(232,220,194,0.9)" transform="rotate(-7 21 2)" />
        <rect x="212" y="-3" width="26" height="10" fill="rgba(232,220,194,0.9)" transform="rotate(6 225 2)" />
        <rect x="8" y="153" width="26" height="10" fill="rgba(232,220,194,0.9)" transform="rotate(5 21 158)" />
        <rect x="214" y="153" width="26" height="10" fill="rgba(232,220,194,0.9)" transform="rotate(-6 227 158)" />
        <rect x="4.5" y="4.5" width="118" height="25" fill="#fffdf7" stroke="rgba(35,32,28,0.45)" strokeWidth="1.1" />
        {/* empty pencil rings */}
        <ellipse cx="136" cy="58" rx="20" ry="12" fill="none" stroke="#8b8378" strokeWidth="1.2" strokeDasharray="3 4" opacity="0.6" />
        <ellipse cx="148" cy="128" rx="16" ry="9" fill="none" stroke="#8b8378" strokeWidth="1.2" strokeDasharray="3 4" opacity="0.55" />
        <ellipse cx="208" cy="94" rx="14" ry="8" fill="none" stroke="#8b8378" strokeWidth="1.2" strokeDasharray="3 4" opacity="0.55" />
        {/* compass rose */}
        <g transform="translate(226 15)" stroke="#6e675e" strokeWidth="1.2" fill="none" opacity="0.8">
          <circle r="7" />
          <path d="M0 -10 2 -2 10 0 2 2 0 10 -2 2 -10 0 -2 -2Z" fill="rgba(246,214,74,0.35)" />
        </g>
        {/* faint pencilled toast pin */}
        <circle cx="204" cy="46" r="3.1" fill="none" stroke="#6e675e" strokeWidth="1.1" strokeDasharray="2 2" />
        <path d="M204 49v8" stroke="#6e675e" strokeWidth="1" opacity="0.6" />
        {step === 3 &&
          WIDE_PINS.map((p) => (
            <g key={p.word}>
              <ellipse cx={p.x + 1.6} cy={p.y + 6.5} rx="5" ry="2" fill="rgba(35,32,28,0.15)" />
              <circle cx={p.x} cy={p.y} r="4.3" fill="#d2a545" stroke="#23201c" strokeWidth="1.4" />
              <circle cx={p.x - 1.3} cy={p.y - 1.4} r="1.2" fill="rgba(255,255,255,0.65)" />
            </g>
          ))}
      </svg>
      <span className="b2-ch0-maptitle">
        <span>the meaning map</span>
      </span>
      <span className="b2-ch0-pinlabel is-toast" style={{ left: "86.5%", top: "19%" }}>
        toast
      </span>
      {step === 3 && (
        <>
          {WIDE_PINS.map((p) => (
            <span
              key={p.word}
              className="b2-ch0-pinlabel"
              style={{ left: `${p.lx}%`, top: `${p.ly}%` }}
            >
              <WithNotches text={p.label} />
            </span>
          ))}
          <span className="b2-ch0-mapstamp">
            <span>first job:</span>
            <span>cut &amp; index</span>
          </span>
        </>
      )}
    </div>
  );
}

function BellSvg({
  uid,
  step,
  press,
  arcs,
  className,
}: {
  uid: string;
  step: number;
  press: number;
  arcs: number;
  className?: string;
}) {
  const gid = `b2-ch0-brass-${uid}`;
  const dx = arcs === 1 ? 16 : arcs === 2 ? 26 : 36;
  const arcY = arcs === 1 ? 220 : arcs === 2 ? 213 : 207;
  return (
    <g key={`${press}-${step}`} className={className}>
      <g className="b2-ch0-bell-g">
        <ellipse cx="64" cy="281" rx="40" ry="5" fill="rgba(35,32,28,0.16)" />
        <rect x="28" y="272" width="72" height="8" rx="3" fill={`url(#${gid})`} stroke="#23201c" strokeWidth="1.7" />
        <path
          d="M34 272 C34 250 46 232 64 232 C82 232 94 250 94 272 Z"
          fill={`url(#${gid})`}
          stroke="#23201c"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        <circle cx="64" cy="228" r="7" fill={`url(#${gid})`} stroke="#23201c" strokeWidth="1.7" />
        <path d="M70 245 q4 3 2 8" fill="none" stroke="rgba(35,32,28,0.38)" strokeWidth="1.4" strokeLinecap="round" />
        <path d="M42 258 q3-11 10-15" fill="none" stroke="rgba(255,250,232,0.7)" strokeWidth="2.4" strokeLinecap="round" />
        <path d="M48 263 q1-4 3-6" fill="none" stroke="rgba(255,250,232,0.55)" strokeWidth="1.8" strokeLinecap="round" />
      </g>
      {Array.from({ length: Math.min(arcs, nextArc(step)) }).map((_, i) => {
        const n = i + 1;
        const r = n === 1 ? 16 : n === 2 ? 26 : 36;
        const y = n === 1 ? 220 : n === 2 ? 213 : 207;
        return (
          <path
            key={n}
            className={`b2-ch0-arc a${n}`}
            d={`M${64 - r + 2} ${y} A${r} ${r} 0 0 1 ${64 + r - 2} ${y}`}
          />
        );
      })}
      {void dx}
      {void arcY}
    </g>
  );
}

function nextArc(step: number): number {
  return Math.max(0, step);
}

export default function Ch0() {
  const [step, setStep] = useState(0);
  const [press, setPress] = useState(0);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [openStubs, setOpenStubs] = useState<Record<string, boolean>>({});

  const advance = () => {
    const next = (step + 1) % STOP_COUNT;
    setStep(next);
    setPress((p) => p + 1);
    const fb = NEXT_FEEDBACK[next];
    setFeedback(fb);
    setLive(next === 0 ? `Stop 0 of 3. ${fb}` : `Stop ${next} of 3. ${fb}`);
  };

  const reset = () => {
    if (step === 0) return;
    setStep(0);
    setPress((p) => p + 1);
    const fb = NEXT_FEEDBACK[0];
    setFeedback(fb);
    setLive(`Stop 0 of 3. ${fb}`);
  };

  const bellLabel =
    step === 3 ? "Ring again: back to the start" : "Ring the bell: next hand";
  const goLabel = step === 3 ? "Back to the start" : "Next hand";

  const stubs = [
    {
      id: "A",
      front: "The letters, one by one",
      rev: "Scissors hand over slips, not letters. Numbers come next.",
    },
    {
      id: "B",
      front: "Numbers, once the counter cuts and tags it",
      rev: "B. Numbers only — and only after the counter cuts the text into slips and tags each one. No meaning comes with them; the rows behind those numbers are where meaning starts to show up.",
    },
    {
      id: "C",
      front: "The meaning, straight away",
      rev: "Ask again after the pins land.",
    },
  ];

  const toggleStub = (id: string, front: string, rev: string) => {
    const willOpen = !openStubs[id];
    setOpenStubs((prev) => ({ ...prev, [id]: willOpen }));
    setLive(willOpen ? `Stub ${id}: ${rev}` : `Stub ${id} turned back: ${front}.`);
  };

  const tapeCells = TAPE.split("");

  return (
    <div className="b2-root b2-ch0">
      <p className="b2-hand b2-ch0-handline">Ring the bell. One hand at a time.</p>

      {/* Wide panorama (container > 560px) */}
      <div className={`b2-ch0-pan is-step${step}`}>
        <svg className="b2-ch0-stage-svg" viewBox="0 0 608 360" aria-hidden="true" focusable="false">
          <defs>
            <linearGradient id="b2-ch0-brass-w" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#f6e4b0" />
              <stop offset="0.55" stopColor="#d8ac52" />
              <stop offset="1" stopColor="#b0853a" />
            </linearGradient>
            <linearGradient id="b2-ch0-wood-w" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="#e8d0a8" />
              <stop offset="0.68" stopColor="#dfc294" />
              <stop offset="0.69" stopColor="#d2b281" />
              <stop offset="1" stopColor="#c9a673" />
            </linearGradient>
          </defs>

          {/* wall band */}
          <rect x="0" y="0" width="608" height="222" fill="rgba(244,238,224,0.35)" />
          {/* wooden counter */}
          <rect x="2" y="222" width="604" height="136" rx="3" fill="url(#b2-ch0-wood-w)" />
          <RoughPaths
            paths={[
              ...roughLine(3, 222, 605, 222, { seed: "b2-200-counter-top", stroke: "#6e675e", strokeWidth: 1.6, roughness: 1.4 }),
              ...roughLine(3, 319, 605, 319, { seed: "b2-200-counter-edge", stroke: "rgba(110,103,94,0.65)", strokeWidth: 1.4, roughness: 1.5 }),
              ...roughLine(3, 357, 605, 357, { seed: "b2-200-counter-foot", stroke: "#6e675e", strokeWidth: 1.6, roughness: 1.4 }),
            ]}
          />
          <g fill="none" stroke="rgba(110,70,20,0.16)" strokeWidth="1.3" strokeLinecap="round">
            <path d="M22 238 C 96 234 150 242 228 238 S 360 235 430 239" />
            <path d="M330 258 C 390 254 450 262 520 257 S 570 260 598 257" />
            <path d="M18 294 C 70 290 130 298 196 293" />
            <path d="M420 333 C 470 329 520 337 588 332" />
            <path d="M30 342 C 70 338 110 346 150 342" />
          </g>
          {/* green twine along the counter edge to the map board */}
          <path
            d="M154 282 C 140 250 204 222 300 214 S 342 190 350 172"
            fill="none"
            stroke="#4e735f"
            strokeWidth="2.3"
            strokeLinecap="round"
          />
          <circle cx="350" cy="172" r="3.4" fill="#4e735f" />

          {/* spool */}
          <ellipse cx="154" cy="279" rx="28" ry="5" fill="rgba(35,32,28,0.15)" />
          <rect x="131" y="238" width="44" height="40" rx="5" fill="#f0e2c4" stroke="#23201c" strokeWidth="1.7" />
          <g stroke="#4e735f" strokeWidth="2.4" strokeLinecap="round">
            <path d="M134 245 H172" />
            <path d="M133 251 H173" />
            <path d="M134 257 H172" />
            <path d="M133 263 H173" />
            <path d="M134 269 H172" />
          </g>
          <ellipse cx="153" cy="234" rx="25" ry="7.5" fill="#f4e8cd" stroke="#23201c" strokeWidth="1.7" />
          <ellipse cx="153" cy="234" rx="5" ry="2.4" fill="#c9a673" stroke="#23201c" strokeWidth="1.2" />
          <path d="M153 234 C 148 214 126 204 116 190" fill="none" stroke="#4e735f" strokeWidth="1.8" strokeLinecap="round" />

          {/* paper cut-off curl when the tape is cut */}
          {step > 0 && (
            <g fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round">
              <path d="M292 326 C 304 314 318 318 318 330 C 318 340 304 342 300 334" />
              <path d="M318 330 C 328 322 340 328 336 338" opacity="0.6" />
            </g>
          )}

          {/* bell + arcs */}
          <BellSvg uid="w" step={step} press={press} arcs={step} className="b2-ch0-bell-wide" />

          {/* pencil arrow from the tape to the bell */}
          <g fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
            <path d="M206 180 C 180 208 122 198 86 226" />
            <path d="m98 214 -13 13 17 4" />
          </g>
          {/* pen-blue arrow from the spool tag to the tape */}
          <g fill="none" stroke="#2f5d8c" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
            <path d="M206 236 C 186 228 162 220 144 210" />
            <path d="m154 207 -11 3 7 10" />
          </g>
        </svg>

        {/* map board */}
        <div className="b2-ch0-boardwrap">
          <MapBoard step={step} uid="w" />
        </div>

        {/* tape */}
        {step === 0 && (
          <div className="b2-ch0-tape" role="img" aria-label="Paper tape: the unbelievable bread">
            {tapeCells.map((ch, i) =>
              ch === "␣" ? (
                <span key={i} className="b2-ch0-cell is-notch">
                  <WithNotches text="␣" />
                </span>
              ) : (
                <span key={i} className="b2-ch0-cell" aria-hidden="true">
                  {ch}
                </span>
              )
            )}
          </div>
        )}

        <ScissorsIcon className="b2-ch0-scissors-wide" />

        {/* pencil arrow label */}
        <span className="b2-ch0-arrowlabel is-pencil">the only thing the customer gives</span>

        {/* spool tag + arrow */}
        <span className="b2-ch0-arrownote-pencil b2-ch0-spooltag">not numbers yet</span>

        {/* slips + tags */}
        {step > 0 && (
          <div className={`b2-ch0-slips is-stop${step}`}>
            {CANONICAL_SLIPS.map((p) => (
              <span className="b2-ch0-slipwrap" key={p}>
                {step >= 2 && (
                  <span className="b2-ch0-sliptag" key={`tag-${step}`}>
                    {ID_OF[p]}
                  </span>
                )}
                <span className="b2-ch0-slip">
                  <WithNotches text={p} />
                </span>
              </span>
            ))}
          </div>
        )}

        {/* chalk marks */}
        <span className={`b2-ch0-chalk c1${step >= 1 ? " is-inked" : ""}`}>1 cut</span>
        <span className={`b2-ch0-chalk c2${step >= 2 ? " is-inked" : ""}`}>2 tag</span>
        <span className={`b2-ch0-chalk c3${step >= 3 ? " is-inked" : ""}`}>3 pin</span>

        {/* bell button over the drawing + plaque */}
        <button
          type="button"
          className="b2-ch0-bellbtn is-wide"
          aria-label={bellLabel}
          onClick={advance}
        />
        <span className="b2-ch0-plaque is-wide" aria-hidden="true">
          stop {step} of 3
        </span>
        <span className="b2-sr" aria-hidden="true">
          stop {step} of 3
        </span>
        <span className="b2-ch0-arrowlabel is-pencil b2-ch0-plaque-sr">
          stop {step} of 3
        </span>
      </div>

      {/* Compact scene (container <= 560px) */}
      <div className={`b2-ch0-compact is-step${step}`}>
        <div className="b2-ch0-c-map">
          <MapBoard step={step} uid="c" />
        </div>
        <div className="b2-ch0-c-counter">
          <div className="b2-ch0-c-bell">
            <button
              type="button"
              className="b2-ch0-c-bellbtn"
              aria-label={bellLabel}
              onClick={advance}
            >
              <svg viewBox="0 0 128 74" aria-hidden="true" focusable="false">
                <defs>
                  <linearGradient id="b2-ch0-brass-c" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stopColor="#f6e4b0" />
                    <stop offset="0.55" stopColor="#d8ac52" />
                    <stop offset="1" stopColor="#b0853a" />
                  </linearGradient>
                </defs>
                <g key={`${press}-${step}-c`}>
                  <g className="b2-ch0-bell-g">
                    <ellipse cx="64" cy="69" rx="38" ry="4.5" fill="rgba(35,32,28,0.16)" />
                    <rect x="30" y="60" width="68" height="8" rx="3" fill="url(#b2-ch0-brass-c)" stroke="#23201c" strokeWidth="1.7" />
                    <path
                      d="M35 60 C35 40 46 23 64 23 C82 23 93 40 93 60 Z"
                      fill="url(#b2-ch0-brass-c)"
                      stroke="#23201c"
                      strokeWidth="1.8"
                      strokeLinejoin="round"
                    />
                    <circle cx="64" cy="19" r="6.5" fill="url(#b2-ch0-brass-c)" stroke="#23201c" strokeWidth="1.7" />
                    <path d="M70 35 q4 3 2 8" fill="none" stroke="rgba(35,32,28,0.38)" strokeWidth="1.4" strokeLinecap="round" />
                    <path d="M43 48 q3-10 10-14" fill="none" stroke="rgba(255,250,232,0.7)" strokeWidth="2.3" strokeLinecap="round" />
                  </g>
                  {step >= 1 && (
                    <g fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" className="b2-ch0-arc a1">
                      <path d="M104 42 C 113 32 113 20 104 11" />
                    </g>
                  )}
                  {step >= 2 && (
                    <g fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" className="b2-ch0-arc a2">
                      <path d="M114 48 C 127 34 127 16 114 4" />
                    </g>
                  )}
                  {step >= 3 && (
                    <g fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" className="b2-ch0-arc a3">
                      <path d="M122 52 C 138 36 138 12 122 -2" />
                    </g>
                  )}
                </g>
              </svg>
            </button>
            <span className="b2-ch0-plaque">stop {step} of 3</span>
          </div>
          <div className="b2-ch0-c-tapearea">
            {step === 0 ? (
              <div className="b2-ch0-c-tape" role="img" aria-label="Paper tape: the unbelievable bread">
                {tapeCells.map((ch, i) =>
                  ch === "␣" ? (
                    <span key={i} className="b2-ch0-cell is-notch">
                      <WithNotches text="␣" />
                    </span>
                  ) : (
                    <span key={i} className="b2-ch0-cell" aria-hidden="true">
                      {ch}
                    </span>
                  )
                )}
              </div>
            ) : (
              <div className="b2-ch0-c-cut">
                <ScissorsIcon />
                <span>tape → 5 slips</span>
              </div>
            )}
            <div className="b2-ch0-chalkrow">
              <span className={`b2-ch0-chip${step >= 1 ? " is-inked" : ""}`}>1 cut</span>
              <span className={`b2-ch0-chip${step >= 2 ? " is-inked" : ""}`}>2 tag</span>
              <span className={`b2-ch0-chip${step >= 3 ? " is-inked" : ""}`}>3 pin</span>
            </div>
          </div>
        </div>
        {step > 0 && (
          <div className="b2-ch0-c-slips">
            {CANONICAL_SLIPS.map((p) => (
              <span className="b2-ch0-slipwrap" key={p}>
                {step >= 2 && (
                  <span className="b2-ch0-sliptag" key={`ctag-${step}`}>
                    {ID_OF[p]}
                  </span>
                )}
                <span className="b2-ch0-slip">
                  <WithNotches text={p} />
                </span>
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="b2-ch0-controls">
        <button type="button" className="b2-btn b2-btn-primary" onClick={advance}>
          {goLabel}
        </button>
        {step > 0 && (
          <button type="button" className="b2-link" onClick={reset}>
            Start over
          </button>
        )}
        <p className="b2-feedback b2-ch0-feedback">{feedback}</p>
      </div>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-ch0-lower">
        <div className="b2-ch0-stubs">
          <p className="b2-hand b2-ch0-stub is-prompt">
            Before you ring: what does the model get?
          </p>
          {stubs.map((s) => {
            const open = !!openStubs[s.id];
            return (
              <button
                key={s.id}
                type="button"
                className={`b2-ch0-stub${open ? " is-open" : ""}`}
                aria-expanded={open}
                onClick={() => toggleStub(s.id, s.front, s.rev)}
              >
                <span>
                  <span className="b2-ch0-stub-letter">{s.id}</span>
                  {s.front}
                </span>
                {open && <span className="b2-ch0-stub-rev">{s.rev}</span>}
              </button>
            );
          })}
        </div>

        <div className="b2-prose b2-ch0-prose">
          <p>
            The model never sees this tape. Before anything else, the counter turns it into
            numbers it can place: cutting, tagging, pinning.
          </p>
          <p>Three hands, one order. Each chapter below is one of them, slowed down.</p>
        </div>
      </div>

      <Bridge>First hand: the scissors. Where should a sentence be cut?</Bridge>
    </div>
  );
}
