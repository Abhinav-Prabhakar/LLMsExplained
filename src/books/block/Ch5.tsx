import { useRef, useState, type KeyboardEvent } from "react";
import "./book.css";
import { fmtInt, fmtSigned } from "./data";
import {
  CHECK_LINES,
  CHECK_NUDGES,
  E1,
  E2,
  INITIAL_STATUS,
  pageFor,
  type ResidualMode,
  type ResidualTab,
} from "./residual";
import { MintStamp, PlusDisc } from "./parts";

const CHECK_CORRECT = "B overwrote the page with its edit. A and C keep the old numbers and add the new ones.";

const RIBBON_TAUT = "M 26 22 C 140 18, 300 26, 462 20";
const RIBBON_SLACK = "M 26 22 C 48 30, 62 92, 142 100 C 224 106, 292 84, 392 96";

function barPct(v: number): number {
  return 18 + ((Math.max(-2, Math.min(16, v)) + 2) / 18) * 72;
}

function StationGlyph({ kind }: { kind: "attn" | "mlp" }) {
  return (
    <svg viewBox="0 0 34 26" className="b3-res-glyph" aria-hidden="true" focusable="false">
      <rect x="2" y="2" width="30" height="22" rx="3" fill="#A94835" stroke="#23201C" strokeWidth="1.4" />
      <rect x="7" y="7" width="20" height="4" rx="1" fill="#FBF7EE" stroke="#23201C" strokeWidth="0.9" />
      {kind === "attn" ? (
        <>
          <path d="M10 15c5-5 9-5 14 0" fill="none" stroke="#2F5D8C" strokeWidth="1.8" strokeLinecap="round" />
          <circle cx="17" cy="18" r="1.8" fill="#F6D64A" stroke="#23201C" strokeWidth="0.8" />
        </>
      ) : (
        <>
          {Array.from({ length: 12 }).map((_, i) => (
            <circle key={i} cx={9 + (i % 6) * 3.2} cy={14 + Math.floor(i / 6) * 4.2} r="1" fill="#23201C" />
          ))}
          <circle cx="25.5" cy="17.5" r="2.2" fill="#F6D64A" stroke="#23201C" strokeWidth="0.8" />
        </>
      )}
    </svg>
  );
}

export default function Ch5() {
  const [mode, setMode] = useState<ResidualMode>("add");
  const [tab, setTab] = useState<ResidualTab>("mlp");
  const [status, setStatus] = useState(INITIAL_STATUS);

  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [wrongN, setWrongN] = useState(0);

  const tabRefs = useRef<Record<ResidualTab, HTMLButtonElement | null>>({ attn: null, mlp: null });

  const page = pageFor(mode, tab);
  const tabs: { id: ResidualTab; label: string }[] = [
    { id: "attn", label: "after attention" },
    { id: "mlp", label: "after MLP" },
  ];

  const toggleMode = () => {
    const next: ResidualMode = mode === "add" ? "replace" : "add";
    setMode(next);
    setStatus(pageFor(next, tab).status);
  };

  const selectTab = (next: ResidualTab) => {
    setTab(next);
    setStatus(pageFor(mode, next).status);
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % 2;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx + 1) % 2;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 1;
    else return;
    e.preventDefault();
    const id = tabs[next].id;
    selectTab(id);
    tabRefs.current[id]?.focus();
  };

  const tryLine = (id: string) => {
    if (solved) return;
    if (id === "B") {
      setSolved(true);
      setFeedback(CHECK_CORRECT);
    } else {
      setWrongN((n) => n + 1);
      setFeedback(CHECK_NUDGES[id]);
    }
  };

  const station = (key: "attn" | "mlp") => {
    const isAttn = key === "attn";
    const edits = isAttn ? E1 : E2;
    return (
      <div className="b3-res-station" data-station={key}>
        <div className="b3-res-sthead">
          <StationGlyph kind={key} />
          <span className="b3-res-stname">{isAttn ? "Attention edit" : "MLP edit"}</span>
        </div>
        <div
          className="b3-res-slip"
          aria-label={`${isAttn ? "Attention" : "MLP"} edit slip: ${edits.map(fmtSigned).join(" ")}`}
        >
          {edits.map((v, i) => (
            <span key={i} className={`b3-res-delta${v < 0 ? " is-neg" : v === 0 ? " is-zero" : ""}`}>
              <span className="b3-res-dbar" style={{ height: `${v === 0 ? 2 : 6 + Math.abs(v) * 12}px` }} aria-hidden="true" />
              <i>{fmtSigned(v)}</i>
            </span>
          ))}
        </div>
        <div className="b3-res-pluswrap">
          <PlusDisc className="b3-res-plus" />
          <span className="b3-res-buckle" aria-hidden="true" />
        </div>
        <span className="b3-res-cross" aria-hidden="true">
          ×
        </span>
      </div>
    );
  };

  return (
    <div className="b3-ch b3-res" data-mode={mode} data-tab={tab}>
      <p className="b3-hand b3-res-hand">Flip the lever. Watch what happens to the original row.</p>

      <div className="b3-res-bench">
        <div className="b3-res-stage">
          <div className="b3-res-tabrow">
            <div className="b3-res-tabs" role="tablist" aria-label="Stream page position">
              {tabs.map((t, idx) => {
                const active = tab === t.id;
                return (
                  <button
                    key={t.id}
                    id={`b3-res-tab-${t.id}`}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    aria-controls="b3-res-panel"
                    tabIndex={active ? 0 : -1}
                    ref={(el) => {
                      tabRefs.current[t.id] = el;
                    }}
                    className={`b3-res-tab${active ? " is-on" : ""}`}
                    onClick={() => selectTab(t.id)}
                    onKeyDown={(e) => onTabKey(e, idx)}
                  >
                    {t.label}
                  </button>
                );
              })}
            </div>
            <span className="b3-res-eqcap" aria-hidden="true">
              page ← page + edit
            </span>
          </div>

          <div className="b3-res-frame">
            <span className="b3-res-vribbon" aria-hidden="true">
              <span className="b3-res-vbobbin" />
            </span>

            <div className="b3-res-stations">
              {station("attn")}
              {station("mlp")}
            </div>

            <div className="b3-res-hribbon" aria-hidden="true">
              <span className="b3-bobbin b3-res-hbobbin" />
              <svg viewBox="0 0 480 64" preserveAspectRatio="none" className="b3-res-ribsvg">
                <path className="b3-res-rib b3-res-rib--taut" d={RIBBON_TAUT} stroke="#C8462F" strokeWidth="7" fill="none" vectorEffect="non-scaling-stroke" />
                <path className="b3-res-rib b3-res-rib--taut b3-res-stitch" d={RIBBON_TAUT} stroke="#F8EAD4" strokeWidth="4" strokeDasharray="5 7" fill="none" vectorEffect="non-scaling-stroke" />
                <path className="b3-res-rib b3-res-rib--slack" d={RIBBON_SLACK} stroke="#C8462F" strokeWidth="7" fill="none" vectorEffect="non-scaling-stroke" />
                <path className="b3-res-rib b3-res-rib--slack b3-res-stitch" d={RIBBON_SLACK} stroke="#F8EAD4" strokeWidth="4" strokeDasharray="5 7" fill="none" vectorEffect="non-scaling-stroke" />
              </svg>
            </div>

            <div className="b3-res-pagewrap">
              <div
                className={`b3-res-page${mode === "replace" ? " is-replace" : ""}`}
                id="b3-res-panel"
                role="tabpanel"
                aria-labelledby={`b3-res-tab-${tab}`}
              >
                <div className="b3-res-pagehead">
                  <span className="b3-res-pagetitle">
                    <span className="b3-tokcard-corner">5</span> spine 5 · stream page
                  </span>
                  <span className="b3-res-shapetag">
                    <span className="b3-hook-pin" aria-hidden="true" />
                    8 in, 8 out — always
                  </span>
                </div>

                <div className="b3-res-ticksgrid">
                  {page.row.map((v, i) => (
                    <div key={i} className="b3-res-tickcell">
                      <div className="b3-res-tickplot" aria-hidden="true">
                        {page.ghosts && (
                          <span className="b3-res-ghost" style={{ height: `${barPct(page.ghosts[i])}%` }} />
                        )}
                        <span className="b3-res-ink" style={{ height: `${barPct(v)}%` }} />
                      </div>
                      <span className="b3-res-tickval">{fmtInt(v)}</span>
                    </div>
                  ))}
                </div>

                <p className={`b3-res-ghostnote${mode === "replace" ? " is-lost" : ""}`}>
                  {mode === "add" ? "ghost ticks = original row" : "original lost"}
                </p>
              </div>

              <p className={`b3-res-equation${page.equationKind === "replace" ? " is-replace" : ""}`}>
                {page.equation}
              </p>
            </div>
          </div>
        </div>

        <div className="b3-res-leverbox">
          <span className="b3-res-levercap">residual</span>
          <button
            type="button"
            className="b3-res-lever"
            aria-pressed={mode === "add"}
            aria-label={
              mode === "add"
                ? "Residual mode: Keep and add, switch to Replace"
                : "Residual mode: Replace, switch to Keep and add"
            }
            onClick={toggleMode}
          >
            <span className="b3-res-notchrow" aria-hidden="true">
              <span className={`b3-res-notch${mode === "add" ? " is-on" : ""}`}>
                <i className="b3-res-ptr">▸</i>KEEP &amp; ADD
              </span>
              <span className={`b3-res-notch${mode === "replace" ? " is-on" : ""}`}>
                <i className="b3-res-ptr">▸</i>REPLACE
              </span>
            </span>
            <svg className="b3-res-leverarm" viewBox="0 0 66 58" aria-hidden="true" focusable="false">
              <rect x="10" y="44" width="46" height="11" rx="3" fill="#C9973F" stroke="#23201C" strokeWidth="1.5" />
              <line x1="18" y1="50" x2="48" y2="50" stroke="#23201C" strokeWidth="1" strokeDasharray="2 4" />
              <g className={`b3-res-arm${mode === "add" ? " is-up" : " is-down"}`}>
                <line x1="33" y1="46" x2="33" y2="10" stroke="#93702B" strokeWidth="7" strokeLinecap="round" />
                <line x1="33" y1="46" x2="33" y2="10" stroke="#E8C577" strokeWidth="3" strokeLinecap="round" />
                <circle cx="33" cy="9" r="6.5" fill="#A94835" stroke="#23201C" strokeWidth="1.6" />
              </g>
              <circle cx="33" cy="46" r="5.5" fill="#E8C577" stroke="#23201C" strokeWidth="1.6" />
            </svg>
          </button>
        </div>

        {/* Check yourself: spot-the-bug slip clipped at the edge */}
        <div className="b3-res-check">
          <span className="b3-res-clip" aria-hidden="true" />
          <p className="b3-res-checkprompt">Which line lets the edit wipe the page?</p>
          <div className="b3-res-lines" role="group" aria-label="Apprentice ledger lines">
            {CHECK_LINES.map((line) => {
              const struck = solved && line.id === "B";
              return (
                <div key={line.id} className="b3-res-linewrap">
                  <button
                    type="button"
                    className={`b3-res-line${struck ? " is-struck" : ""}`}
                    onClick={() => tryLine(line.id)}
                    aria-label={`Line ${line.id}: ${line.text}`}
                  >
                    <span className="b3-res-lineid">{line.id}</span>
                    <span className="b3-res-linetext">{line.text}</span>
                    {struck && <span className="b3-res-strike" aria-hidden="true" />}
                  </button>
                  {struck && (
                    <span className="b3-res-insert" aria-hidden="true">
                      + page
                    </span>
                  )}
                </div>
              );
            })}
          </div>
          {solved && <MintStamp className="b3-res-restored">shortcut restored</MintStamp>}
          <p className="b3-res-feedback" role="status" aria-live="polite">
            {feedback}
            {feedback && !solved ? (wrongN % 2 === 1 ? "\u200B" : "") : ""}
          </p>
        </div>

        <div className="b3-res-notes">
          <p className="b3-res-note">LN reads a copy; the page stays untouched (3.1)</p>
          <p className="b3-res-note b3-res-note--slots">
            <span className="b3-res-twoslot" aria-hidden="true">
              <span />
              <span />
              <i>×</i>
            </span>
            same 8 slots, added — never joined end to end
          </p>
          <p className="b3-res-note b3-res-note--adds">
            2 adds × 12 blocks = 24 adds
            <span>all on the same ribbon</span>
          </p>
          <p className="b3-res-caption">illustrative edits</p>
        </div>
      </div>

      <p className="b3-status b3-res-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          Each shelf writes an edit, not a replacement. The red ribbon keeps the card's own row and adds every edit
          onto it, number by number: page ← page + edit. A washed copy goes into the shelf; the page itself stays
          untouched.
        </p>
        <p>That growing page is the residual stream. Flip to Replace to see what the block would lose without it.</p>
      </div>

      <p className="b3-bridge">One block, two edits, same shape. Now stack twelve of them.</p>
    </div>
  );
}
