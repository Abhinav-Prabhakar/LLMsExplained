import { useId, useState } from "react";
import { MintTick } from "./parts";
import "./book.css";

interface PromptDef {
  id: string;
  text: string;
  content: string;
  template: string[];
  seatsLabel: string;
  raw: string;
  clipped: string;
  judged: string;
  kept: string;
  struck: string;
  fallback?: string;
  judgeNote: string;
  judgePass: boolean;
}

const PROMPTS: PromptDef[] = [
  {
    id: "hello",
    text: "say hello .",
    content: "say hello",
    template: ["[user]", "say", "hello", ".", "[reply]"],
    seatsLabel: "5 pieces · 3 seats spare",
    raw: "say hello . the cat sat on the mat .",
    clipped: "hello . hello . hello .",
    judged: "hello .",
    kept: "hello . ",
    struck: "hello . hello .",
    judgeNote: "answers? yes · no loop? trimmed the echo · backed by its primer? yes",
    judgePass: true,
  },
  {
    id: "rain",
    text: "write a line about rain .",
    content: "write a line about rain",
    template: ["[user]", "write", "a", "line", "about", "rain", ".", "[reply]"],
    seatsLabel: "8 pieces · full",
    raw: "write a line about rain . the dog sat on the mat .",
    clipped: "the rain is soft . the rain is soft .",
    judged: "the rain is soft .",
    kept: "the rain is soft . ",
    struck: "the rain is soft .",
    judgeNote: "answers? yes · no loop? trimmed the echo · backed by its primer? yes",
    judgePass: true,
  },
  {
    id: "france",
    text: "tell me about france .",
    content: "tell me about france",
    template: ["[user]", "tell", "me", "about", "france", ".", "[reply]"],
    seatsLabel: "7 pieces · 1 seat spare",
    raw: "tell me about france . the cat sat on the mat .",
    clipped: "france is soft .",
    judged: "i do not know that one .",
    kept: "",
    struck: "france is soft .",
    fallback: "i do not know that one .",
    judgeNote: "answers? no · backed by its primer? no → fallback slip",
    judgePass: false,
  },
];

const SEAT_NOTE = "The clip eats seats in the 8-seat window.";
const SEAT_NOTE_RAIN = "full — the first reply piece pushes [user] out of view.";
const DISABLED_JUDGE_NOTE = "Clip the chat card on first — the judge reads replies, not raw tape.";
const SORT_PROMPT =
  "Pocket sort: file each slip for 'write a line about rain .' into the pocket it belongs in. Tap a slip, then tap a pocket.";
const SORT_SLIPS = [
  { id: "raw", text: "write a line about rain . the dog sat on the mat ." },
  { id: "clipped", text: "the rain is soft . the rain is soft ." },
  { id: "judged", text: "the rain is soft ." },
] as const;
const POCKETS = [
  { id: "raw", title: "Raw press", sub: "Lane A · continues the tape" },
  { id: "clipped", title: "Clipped draft", sub: "clip on, judge off" },
  { id: "judged", title: "Judged reply", sub: "clip and judge on" },
] as const;
const SORT_OK: Record<string, string> = {
  raw: "Raw press: it continues your line, but it never answered the ask.",
  clipped: "Clipped draft: reply-shaped, but the echo is still in it.",
  judged: "Judged reply: clipped, then judged — the echo is trimmed and it's ready to send.",
};
const SORT_NUDGES: Record<string, Record<string, string>> = {
  raw: {
    clipped: "Not clipped yet — that's raw tape, and it never answered the ask. Try the raw press pocket.",
    judged: "Nothing judged this slip. Raw tape only continues your line.",
  },
  clipped: {
    raw: "The clip shaped this into a reply; raw tape just continues. Try the clipped draft pocket.",
    judged: "Close — it's reply-shaped, but the echo is still in it. The judge trims that echo.",
  },
  judged: {
    raw: "The judge already trimmed this one — it's the reply ready to hand over.",
    clipped: "One step further: this is the judged reply, after the echo was trimmed.",
  },
};
const SORT_REVEAL = "Sorted. Raw tape continues, the clip shapes a reply, the judge trims the echo.";

export default function Ch4() {
  const uid = useId();
  const judgeNoteId = `${uid}-judge-note`;
  const clipNoteId = `${uid}-clip-note`;

  const [promptId, setPromptId] = useState("hello");
  const [clipOn, setClipOn] = useState(false);
  const [judgeOn, setJudgeOn] = useState(false);
  const [live, setLive] = useState("");

  const [placed, setPlaced] = useState<Record<string, string>>({});
  const [selectedSlip, setSelectedSlip] = useState<string | null>(null);
  const [sortMsg, setSortMsg] = useState("");

  const prompt = PROMPTS.find((p) => p.id === promptId) ?? PROMPTS[0];
  const passed = prompt.template.length;
  const judgedActive = clipOn && judgeOn;

  function choosePrompt(id: string) {
    setPromptId(id);
    const p = PROMPTS.find((x) => x.id === id) ?? PROMPTS[0];
    const lane = !clipOn ? p.raw : judgeOn ? p.judged : p.clipped;
    setLive(`Envelope: ${p.text}. Wrapped lane: ${lane}.`);
  }

  function toggleClip(next: boolean) {
    setClipOn(next);
    if (!next) setJudgeOn(false);
    setLive(
      next
        ? `Chat clip on. Template: user, ${prompt.content}, reply. Wrapped lane: ${prompt.clipped}.`
        : `Chat clip off. Wrapped lane: ${prompt.raw}.`
    );
  }

  function toggleJudge(next: boolean) {
    if (!clipOn) return;
    setJudgeOn(next);
    if (next) {
      setLive(
        prompt.fallback
          ? `Judge on. Fallback: ${prompt.judged}.`
          : `Judge on. Trimmed to: ${prompt.judged}.`
      );
    } else {
      setLive(`Judge off. Draft: ${prompt.clipped}.`);
    }
  }

  function resetDesk() {
    setPromptId("hello");
    setClipOn(false);
    setJudgeOn(false);
    setLive("Desk reset.");
  }

  function selectSortSlip(id: string) {
    if (placed[id]) return;
    const slip = SORT_SLIPS.find((s) => s.id === id);
    if (!slip) return;
    if (selectedSlip === id) {
      setSelectedSlip(null);
      setSortMsg("Slip back in the tray. Pick a slip, then choose its pocket.");
    } else {
      setSelectedSlip(id);
      setSortMsg(`Picked: ${slip.text} Now tap its pocket.`);
    }
  }

  function placeSortSlip(pocketId: string) {
    if (!selectedSlip) {
      setSortMsg(sortDone ? "All three slips are filed." : "Pick a slip first, then choose its pocket.");
      return;
    }
    const slip = SORT_SLIPS.find((s) => s.id === selectedSlip);
    if (!slip) return;
    if (slip.id !== pocketId) {
      setSortMsg(SORT_NUDGES[slip.id][pocketId]);
      return;
    }
    const nextPlaced = { ...placed, [slip.id]: pocketId };
    setPlaced(nextPlaced);
    setSelectedSlip(null);
    const allDone = SORT_SLIPS.every((s) => nextPlaced[s.id] === s.id);
    setSortMsg(allDone ? `${SORT_OK[slip.id]} ${SORT_REVEAL}` : SORT_OK[slip.id]);
  }

  const lanesJudgedHasFallback = judgedActive && Boolean(prompt.fallback);
  const remainingSlips = SORT_SLIPS.filter((s) => !placed[s.id]);
  const sortDone = remainingSlips.length === 0;

  return (
    <div className="b7-ch b7-dispatch">
      <div className="b7-dispatch-copy">
        <p className="b7-handline">A reply is a continuation, wrapped.</p>
        <p className="b7-body">
          A raw press only continues your tape. Clip the chat card on and it continues after a reply marker
          instead. That shapes a draft; it does not check it. The judge pass reads the draft against three
          simple questions: does it answer, does it loop, and is every claim backed by its primer? If not, the
          judge trims the echo or slips in the honest fallback. On a tiny press, alignment is mostly wrapper.
          Bigger assistants learn the habit in training.
        </p>
      </div>

      <div className="b7-dispatch-desk">
        <div className="b7-dispatch-feed">
          <div className={`b7-dispatch-clip${clipOn ? " is-on" : ""}`} aria-hidden="true">
            <svg viewBox="0 0 186 70" focusable="false">
              <g className="b7-dispatch-clipbody">
                <path d="M12 36c0-9 7-15 16-15h30l10 12-10 12H28c-9 0-16-7-16-9z" fill="#8A536F" stroke="#23201C" strokeWidth="1.8" />
                <path d="M58 21l14 12-14 12" fill="none" stroke="#23201C" strokeWidth="1.8" />
                <circle cx="27" cy="36" r="3.4" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                <circle cx="46" cy="36" r="3.4" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                <path d="M24 31c8-3 18-3 26 0" fill="none" stroke="#FBF7EE" strokeWidth="1.4" opacity="0.5" />
              </g>
              <g className="b7-dispatch-clipslips">
                <rect x="86" y="8" width="44" height="22" rx="3" fill="#8A536F" stroke="#23201C" strokeWidth="1.6" />
                <rect x="86" y="8" width="44" height="22" rx="3" fill="none" stroke="#FBF7EE" strokeWidth="1" strokeDasharray="2 3" opacity="0.6" />
                <text x="108" y="23.5" textAnchor="middle" fontSize="12" fontFamily="'Patrick Hand', cursive" fill="#FBF7EE">
                  [user]
                </text>
                <rect x="136" y="36" width="44" height="22" rx="3" fill="#8A536F" stroke="#23201C" strokeWidth="1.6" />
                <rect x="136" y="36" width="44" height="22" rx="3" fill="none" stroke="#FBF7EE" strokeWidth="1" strokeDasharray="2 3" opacity="0.6" />
                <text x="158" y="51.5" textAnchor="middle" fontSize="12" fontFamily="'Patrick Hand', cursive" fill="#FBF7EE">
                  [reply]
                </text>
              </g>
            </svg>
          </div>

          <div className="b7-dispatch-envelopes" role="group" aria-label="Prompt envelopes">
            {PROMPTS.map((p, i) => (
              <button
                key={p.id}
                type="button"
                className={`b7-dispatch-env${promptId === p.id ? " is-selected" : ""}`}
                aria-pressed={promptId === p.id}
                onClick={() => choosePrompt(p.id)}
              >
                <span className="b7-dispatch-envtab" aria-hidden="true">
                  {i + 1}
                </span>
                {promptId === p.id && (
                  <span className="b7-dispatch-envpin" aria-hidden="true">
                    <svg viewBox="0 0 26 16" focusable="false">
                      <path d="M3 8c0-3 3-5 6-5h9l5 5-5 5H9c-3 0-6-2-6-5z" fill="#B4842C" stroke="#23201C" strokeWidth="1.5" />
                      <circle cx="9" cy="8" r="1.6" fill="#FBF7EE" />
                    </svg>
                  </span>
                )}
                <span className="b7-dispatch-envtext">{p.text}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="b7-dispatch-controls">
          <label className="b7-dispatch-switch">
            <input
              type="checkbox"
              role="switch"
              checked={clipOn}
              aria-describedby={clipNoteId}
              onChange={(e) => toggleClip(e.target.checked)}
            />
            <span className={`b7-dispatch-lever${clipOn ? " is-on" : ""}`} aria-hidden="true">
              <svg viewBox="0 0 44 44" focusable="false">
                <rect x="4" y="32" width="36" height="8" rx="3" fill="#35322D" />
                <g className="b7-dispatch-leverarm">
                  <line x1="14" y1="33" x2="26" y2="12" stroke="#23201C" strokeWidth="4" strokeLinecap="round" />
                  <circle cx="27" cy="10" r="6.5" fill="#8A536F" stroke="#23201C" strokeWidth="1.6" />
                </g>
              </svg>
            </span>
            <span className="b7-dispatch-switchtext">Chat clip (Book 06)</span>
          </label>

          <label
            className={`b7-dispatch-switch b7-dispatch-switch-judge${!clipOn ? " is-locked" : ""}`}
            aria-describedby={clipOn ? clipNoteId : `${judgeNoteId} ${clipNoteId}`}
          >
            <input
              type="checkbox"
              role="switch"
              checked={judgeOn}
              disabled={!clipOn}
              onChange={(e) => toggleJudge(e.target.checked)}
            />
            <span className={`b7-dispatch-lever b7-dispatch-lever-judge${judgeOn ? " is-on" : ""}`} aria-hidden="true">
              <svg viewBox="0 0 44 44" focusable="false">
                <rect x="4" y="32" width="36" height="8" rx="3" fill="#35322D" />
                <g className="b7-dispatch-leverarm">
                  <line x1="14" y1="33" x2="26" y2="12" stroke="#23201C" strokeWidth="4" strokeLinecap="round" />
                  <circle cx="27" cy="10" r="6.5" fill="#3F6E72" stroke="#23201C" strokeWidth="1.6" />
                </g>
              </svg>
            </span>
            <span className="b7-dispatch-switchtext">Judge pass (Book 06)</span>
          </label>

          <button type="button" className="b7-textbtn b7-dispatch-reset" onClick={resetDesk}>
            Reset desk
          </button>

          {!clipOn && (
            <p id={judgeNoteId} className="b7-dispatch-locknote">
              {DISABLED_JUDGE_NOTE}
            </p>
          )}
        </div>

        {clipOn && (
          <div className="b7-dispatch-input">
            <div className="b7-dispatch-samplewrap">
              <div className="b7-dispatch-sample" aria-label={`Input sample: ${prompt.template.join(" ")}`}>
                {prompt.template.map((piece, i) => {
                  const isRole = piece === "[user]" || piece === "[reply]";
                  return (
                    <span key={`${piece}-${i}`} className={`b7-dispatch-samplepiece${isRole ? " is-role" : ""}`}>
                      {piece}
                    </span>
                  );
                })}
              </div>
              <div className="b7-dispatch-seats">
                <span className="b7-dispatch-holes" aria-hidden="true">
                  {Array.from({ length: 8 }, (_, i) => (
                    <span key={i} className={`b7-dispatch-hole${i < passed ? " is-filled" : ""}`} />
                  ))}
                </span>
                <span className="b7-dispatch-seatlabel">{prompt.seatsLabel}</span>
              </div>
            </div>
          </div>
        )}

        <p id={clipNoteId} className="b7-dispatch-seatnote">
          {SEAT_NOTE}
          {clipOn && promptId === "rain" ? ` ${SEAT_NOTE_RAIN}` : ""}
        </p>

        <div className="b7-dispatch-lanes">
          <div className="b7-dispatch-lane">
            <p className="b7-dispatch-lanelabel">
              <span className="b7-dispatch-laneletter">A</span> Raw press
            </p>
            <div className="b7-dispatch-tape">
              <span>{prompt.raw}</span>
            </div>
          </div>

          <div className={`b7-dispatch-laneb${judgedActive ? " has-judge" : ""}`}>
            <div className="b7-dispatch-lane">
              <p className="b7-dispatch-lanelabel">
                <span className="b7-dispatch-laneletter">B</span> Your wrapped press
              </p>
              {clipOn ? (
                <div className={`b7-dispatch-reply${judgeOn ? " is-judged" : " is-folded"}`}>
                  {!judgeOn && <span>{prompt.clipped}</span>}
                  {judgeOn && !prompt.fallback && (
                    <>
                      <span>{prompt.kept}</span>
                      <s className="b7-dispatch-struck">{prompt.struck}</s>
                    </>
                  )}
                  {judgeOn && prompt.fallback && (
                    <>
                      <s className="b7-dispatch-struck">{prompt.struck}</s>{" "}
                      <span className="b7-dispatch-fallbackline">{prompt.fallback}</span>
                    </>
                  )}
                </div>
              ) : (
                <>
                  <div className="b7-dispatch-tape">
                    <span>{prompt.raw}</span>
                  </div>
                  <p className="b7-dispatch-hint">Nothing added yet. Flip the chat clip.</p>
                </>
              )}
            </div>

            {judgedActive && (
              <aside className="b7-dispatch-judge" aria-label="Judge slip">
                <div className={`b7-dispatch-lamp${prompt.judgePass ? " is-pass" : " is-fallback"}`} aria-hidden="true">
                  <svg viewBox="0 0 96 72" focusable="false">
                    <rect x="14" y="58" width="42" height="8" rx="3" fill="#35322D" stroke="#23201C" strokeWidth="1.6" />
                    <path d="M34 58L46 28" fill="none" stroke="#23201C" strokeWidth="3" strokeLinecap="round" />
                    <circle cx="47" cy="30" r="4.5" fill="#B4842C" stroke="#23201C" strokeWidth="1.5" />
                    <path d="M46 28L64 16" fill="none" stroke="#23201C" strokeWidth="3" strokeLinecap="round" />
                    <path d="M52 12l26 2-10 22-22-8z" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
                    <circle cx="70" cy="25" r="8.5" className="b7-dispatch-lens" fill={prompt.judgePass ? "#BFE3C6" : "#FBF7EE"} stroke="#23201C" strokeWidth="1.8" />
                    <path d="M14 66c22-2 44-2 64-1" stroke="#FBF7EE" strokeWidth="2" opacity="0.5" />
                    <g className="b7-dispatch-pencil">
                      <line x1="20" y1="52" x2="62" y2="46" stroke="#C8462F" strokeWidth="4" strokeLinecap="round" />
                      <path d="M62 46l6-2-1 5z" fill="#E7C98C" stroke="#23201C" strokeWidth="1.2" strokeLinejoin="round" />
                    </g>
                  </svg>
                </div>
                <p className="b7-dispatch-rubric">answers? · no loop? · backed by its primer?</p>
                <p className={`b7-dispatch-judgenote${prompt.judgePass ? " is-pass" : " is-fallback"}`}>
                  {prompt.judgeNote}
                </p>
                <div className={`b7-dispatch-tray${lanesJudgedHasFallback ? " is-used" : ""}`}>
                  <span className="b7-dispatch-traylabel">fallback</span>
                  <span className="b7-dispatch-traytorn">i do not know that one .</span>
                </div>
              </aside>
            )}
          </div>
        </div>
      </div>

      <div
        className={`b7-dispatch-check b7-dispatch-sort${sortDone ? " is-done" : ""}`}
        onKeyDown={(e) => {
          if (e.key === "Escape" && selectedSlip) {
            setSelectedSlip(null);
            setSortMsg("Slip back in the tray. Pick a slip, then choose its pocket.");
          }
        }}
      >
        <p className="b7-dispatch-checkprompt">{SORT_PROMPT}</p>
        <div className="b7-dispatch-sorttray" role="group" aria-label="Reply slips to sort">
          {remainingSlips.length > 0 ? (
            remainingSlips.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`b7-dispatch-sortslip${selectedSlip === s.id ? " is-picked" : ""}`}
                aria-pressed={selectedSlip === s.id}
                onClick={() => selectSortSlip(s.id)}
              >
                <span className="b7-dispatch-sortgrip" aria-hidden="true" />
                <span className="b7-dispatch-slipchecktext">{s.text}</span>
              </button>
            ))
          ) : (
            <p className="b7-dispatch-sortempty">
              <MintTick className="b7-inline-tick" /> Every slip filed.
            </p>
          )}
        </div>
        <div className="b7-dispatch-pockets" role="group" aria-label="Pockets">
          {POCKETS.map((p) => {
            const filled = SORT_SLIPS.find((s) => placed[s.id] === p.id);
            const isReady = Boolean(selectedSlip) && !filled;
            return (
              <button
                key={p.id}
                type="button"
                className={`b7-dispatch-pocket${filled ? " is-filled" : ""}${
                  isReady ? " is-ready" : ""
                }${selectedSlip && !filled ? " is-target" : ""}`}
                onClick={() => placeSortSlip(p.id)}
                aria-label={`${p.title} pocket${filled ? `, holds: ${filled.text}` : ""}`}
              >
                <span className="b7-dispatch-pockethead">
                  <span className="b7-dispatch-pockettitle">{p.title}</span>
                  <span className="b7-dispatch-pocketsub">{p.sub}</span>
                </span>
                <span className="b7-dispatch-pocketslot">
                  {filled ? (
                    <span className="b7-dispatch-pocketcard">{filled.text}</span>
                  ) : (
                    <span className="b7-dispatch-pocketghost">
                      {selectedSlip ? "tap to file selected slip" : "empty pocket"}
                    </span>
                  )}
                </span>
              </button>
            );
          })}
        </div>
        <p className="b7-dispatch-checkmsg" role="status" aria-live="polite">
          {sortMsg && (
            <>
              {sortDone && <MintTick className="b7-inline-tick" />}{" "}
              {sortMsg}
            </>
          )}
        </p>
      </div>

      <p className="b7-dispatch-footnote">A simple stand-in for alignment: template in, rubric out.</p>
      <p className="b7-bridge">It answers now. What happens when it doesn't?</p>
      <div className="b7-sr" role="status" aria-live="polite">
        {live}
      </div>
    </div>
  );
}
