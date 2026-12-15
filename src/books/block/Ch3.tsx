import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import "./book.css";
import { fmtTrim } from "./data";
import {
  DESK_ARCS,
  HABIT_ORDER,
  HABITS,
  PATTERNS,
  PATTERN_NUDGES,
  PATTERN_ORDER,
  SLICES,
  STITCHED,
  patternAriaLabel,
  type HabitId,
  type PatternId,
  type ReaderId,
  type Stage,
} from "./heads";
import { MintStamp, ToolButton } from "./parts";

const INITIAL_STATUS = "Reader A takes numbers 1–4 and binds doer to action (solid arcs).";
const ON_MSG = "One 8-tick row. Nothing split yet.";
const SPLIT_A = "Reader A takes numbers 1–4 and binds doer to action (solid arcs).";
const SPLIT_B = "Reader B takes numbers 5–8 and binds each card to the one before (dashed arcs).";
const STITCHED_MSG = "Stitched 4 + 4 = 8, then mixed. Same shape as we started.";
const COMPLETE_LINE = "Four readers, four habits. Each head sees the same cards through its own slice.";

const STAGE_LABEL: Record<Stage, string> = { one: "One row", split: "Split", stitched: "Stitched" };
const STAGE_ORDER: Stage[] = ["one", "split", "stitched"];

interface ArcStripProps {
  arcs: [number, number][];
  variant: "solid" | "dashed";
  compact?: boolean;
  className?: string;
}

/** Five mini cards with pen-blue arcs; [source, reader] 1-based. */
function ArcStrip({ arcs, variant, compact = false, className = "" }: ArcStripProps) {
  const compactW = compact;
  const W = compactW ? 98 : 150;
  const centers = [0, 1, 2, 3, 4].map((i) => (compactW ? 11 + i * 19 : 15 + i * 30));
  const topY = compactW ? 29 : 26;
  const cardW = compactW ? 13 : 20;
  const cardH = compactW ? 14 : 16;
  const fontS = compactW ? 7.5 : 9.5;
  const dash = variant === "dashed" ? "4 3" : undefined;
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox={`0 0 ${W} 48`}
      className={`b3-heads-arcsvg ${className}`.trim()}
    >
      {arcs.map(([s, r], i) => {
        const xs = centers[s - 1];
        const xr = centers[r - 1];
        if (s === r) {
          return (
            <ellipse
              key={`${s}-${r}-${i}`}
              className="b3-heads-arc"
              cx={xs}
              cy={topY - (compactW ? 7 : 8)}
              rx={compactW ? 5 : 7}
              ry={compactW ? 5.5 : 6.5}
              fill="none"
              stroke="#2F5D8C"
              strokeWidth={compactW ? 1.5 : 2}
              strokeDasharray={dash}
            />
          );
        }
        const d = r - s;
        const midY = topY - (compactW ? 8 + d * 8 : 14 + d * 9);
        return (
          <g key={`${s}-${r}-${i}`}>
            <path
              className="b3-heads-arc"
              d={`M ${xs} ${topY} Q ${(xs + xr) / 2} ${midY} ${xr} ${topY}`}
              fill="none"
              stroke="#2F5D8C"
              strokeWidth={compactW ? 1.5 : 2.1}
              strokeLinecap="round"
              strokeDasharray={dash}
            />
            <circle cx={xr} cy={topY} r={compactW ? 1.6 : 2} fill="#2F5D8C" />
          </g>
        );
      })}
      {centers.map((cx, i) => (
        <g key={i}>
          <rect
            x={cx - cardW / 2}
            y={topY}
            width={cardW}
            height={cardH}
            rx="2.2"
            fill="#FFF9EC"
            stroke="#23201C"
            strokeWidth="1.2"
          />
          <text
            x={cx}
            y={topY + cardH * 0.72}
            textAnchor="middle"
            fontSize={fontS}
            fill="#23201C"
            fontFamily="Atkinson Hyperlegible, sans-serif"
          >
            {i + 1}
          </text>
        </g>
      ))}
    </svg>
  );
}

function ThreadSpool() {
  return (
    <svg className="b3-heads-spool" viewBox="0 0 46 48" aria-hidden="true" focusable="false">
      <ellipse cx="18" cy="26" rx="11" ry="13" fill="#B98552" stroke="#23201C" strokeWidth="1.6" />
      <ellipse cx="18" cy="26" rx="7.5" ry="10" fill="#3B3631" />
      <path d="M11 21c5 2 10 3 14 2M10.5 26c5 2 11 3 15 1.5M11.5 31c5 2 9 2 13 1" stroke="#BDB5A8" strokeWidth="0.9" fill="none" />
      <ellipse cx="18" cy="14" rx="11" ry="3.5" fill="#D8A874" stroke="#23201C" strokeWidth="1.4" />
      <path d="M32 6 L41 34" stroke="#23201C" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M32 6 L35 16" stroke="#6E675E" strokeWidth="1.2" strokeLinecap="round" />
      <ellipse cx="38.5" cy="27.5" rx="1.2" ry="3.4" transform="rotate(-16 38.5 27.5)" fill="#FBF7EE" stroke="#23201C" strokeWidth="0.8" />
    </svg>
  );
}

export default function Ch3() {
  const [stage, setStage] = useState<Stage>("split");
  const [reader, setReader] = useState<ReaderId>("A");
  const [status, setStatus] = useState(INITIAL_STATUS);

  // Matching-thread check state
  const [pickedSlip, setPickedSlip] = useState<PatternId | null>(null);
  const [matched, setMatched] = useState<Record<PatternId, HabitId | null>>({
    P1: null,
    P2: null,
    P3: null,
    P4: null,
  });
  const [wobble, setWobble] = useState<PatternId | null>(null);
  const [checkLive, setCheckLive] = useState("");
  const [threads, setThreads] = useState<{ id: PatternId; d: string }[]>([]);
  const [box, setBox] = useState({ w: 0, h: 0 });

  const deskRefs = useRef<Record<ReaderId, HTMLButtonElement | null>>({ A: null, B: null });
  const headerRef = useRef<HTMLParagraphElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const slipRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const tagRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const wobbleTimer = useRef<number | null>(null);

  const matchedCount = PATTERN_ORDER.filter((p) => matched[p]).length;
  const complete = matchedCount === 4;

  const stageMessage = (s: Stage, r: ReaderId) => {
    if (s === "one") return ON_MSG;
    if (s === "stitched") return STITCHED_MSG;
    return r === "A" ? SPLIT_A : SPLIT_B;
  };

  const changeStage = (next: Stage) => {
    setStage(next);
    setStatus(stageMessage(next, reader));
  };

  const cycleStage = (dir: 1 | -1) => {
    const i = STAGE_ORDER.indexOf(stage);
    const next = STAGE_ORDER[(i + dir + 3) % 3];
    changeStage(next);
  };

  const onLeverKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      cycleStage(1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      cycleStage(-1);
    } else if (e.key === "Home") {
      e.preventDefault();
      changeStage("one");
    } else if (e.key === "End") {
      e.preventDefault();
      changeStage("stitched");
    }
  };

  const pickReader = (r: ReaderId) => {
    setReader(r);
    setStatus(stageMessage(stage, r));
  };

  const onDeskKey = (e: KeyboardEvent<HTMLButtonElement>, r: ReaderId) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const next: ReaderId = r === "A" ? "B" : "A";
      pickReader(next);
      deskRefs.current[next]?.focus();
    }
  };

  // Measure thread curves between tied slips and tags.
  useLayoutEffect(() => {
    const wrap = bodyRef.current;
    if (!wrap) return;
    const measure = () => {
      const wr = wrap.getBoundingClientRect();
      const list: { id: PatternId; d: string }[] = [];
      for (const pid of PATTERN_ORDER) {
        const habit = matched[pid];
        if (!habit) continue;
        const s = slipRefs.current[pid];
        const t = tagRefs.current[habit];
        if (!s || !t) continue;
        const sr = s.getBoundingClientRect();
        const tr = t.getBoundingClientRect();
        const x1 = sr.right - wr.left;
        const y1 = sr.top + sr.height / 2 - wr.top;
        const x2 = tr.left - wr.left;
        const y2 = tr.top + tr.height / 2 - wr.top;
        let d: string;
        if (x2 > x1 - 8) {
          const dx = Math.max(16, (x2 - x1) * 0.45);
          d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
        } else {
          const bx = sr.left + sr.width / 2 - wr.left;
          const by = sr.bottom - wr.top;
          const tx = tr.left + tr.width / 2 - wr.left;
          const ty = tr.top - wr.top;
          d = `M ${bx} ${by} C ${bx} ${by + 24}, ${tx} ${ty - 24}, ${tx} ${ty}`;
        }
        list.push({ id: pid, d });
      }
      setThreads(list);
      setBox({ w: wrap.clientWidth, h: wrap.clientHeight });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(wrap);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [matched]);

  useEffect(
    () => () => {
      if (wobbleTimer.current !== null) window.clearTimeout(wobbleTimer.current);
    },
    []
  );

  const selectSlip = (pid: PatternId) => {
    if (matched[pid]) return;
    setPickedSlip(pid);
    setCheckLive("Slip chosen. Pick its habit tag.");
  };

  const attemptTag = (hid: HabitId) => {
    const alreadyUsed = PATTERN_ORDER.some((p) => matched[p] === hid);
    if (alreadyUsed) return;
    if (!pickedSlip) {
      setCheckLive("Pick a slip first, then tie its habit tag.");
      return;
    }
    const pid = pickedSlip;
    const pattern = PATTERNS[pid];
    if (pattern.habit === hid) {
      const nextMatched: Record<PatternId, HabitId | null> = { ...matched, [pid]: hid };
      setMatched(nextMatched);
      setPickedSlip(null);
      setWobble(null);
      const label = HABITS[hid].label;
      const allDone = PATTERN_ORDER.every((p) => nextMatched[p]);
      setCheckLive(allDone ? `Tied: ${label}. ${COMPLETE_LINE}` : `Tied: ${label}.`);
      window.setTimeout(() => {
        if (allDone) {
          headerRef.current?.focus();
        } else {
          const nextSlip = PATTERN_ORDER.find((p) => !nextMatched[p]);
          if (nextSlip) slipRefs.current[nextSlip]?.focus();
        }
      }, 30);
    } else {
      setCheckLive(PATTERN_NUDGES[pid]);
      setWobble(pid);
      if (wobbleTimer.current !== null) window.clearTimeout(wobbleTimer.current);
      wobbleTimer.current = window.setTimeout(() => {
        setWobble(null);
        wobbleTimer.current = null;
      }, 340);
    }
  };

  const unpick = () => {
    setMatched({ P1: null, P2: null, P3: null, P4: null });
    setPickedSlip(null);
    setWobble(null);
    setCheckLive("Unpicked. Tie each reader's arcs to the habit they follow.");
  };

  const isStitched = stage === "stitched";
  const isSplit = stage === "split";

  return (
    <div className="b3-ch b3-heads" data-stage={stage}>
      <p className="b3-hand b3-heads-hand">Split the row. Let two readers work. Stitch and mix.</p>

      <div className="b3-heads-layout">
        <div className="b3-heads-bench">
          <p className="b3-heads-margin b3-heads-margin--tl">same causal rule in every head (3.2)</p>

          {/* Fork + strips */}
          <div className="b3-heads-forkblock">
            <div className="b3-heads-inputwrap">
              <div className="b3-heads-inputstrip" aria-hidden="true">
                <span className="b3-heads-striplabel">spine 5</span>
                <span className="b3-heads-ticks b3-heads-ticks--8">
                  {STITCHED.map((v, i) => (
                    <span key={i} className="b3-heads-tick" style={{ height: `${10 + Math.abs(v) * 22}px` }} />
                  ))}
                </span>
              </div>
              <div className="b3-heads-splitstrips" aria-hidden="true">
                <div className="b3-heads-splitgroup">
                  <span className="b3-heads-sliptag">numbers 1–4</span>
                  <span className="b3-heads-ticks b3-heads-ticks--4">
                    {SLICES[0].map((v, i) => (
                      <span key={i} className="b3-heads-tick" style={{ height: `${10 + Math.abs(v) * 22}px` }} />
                    ))}
                  </span>
                </div>
                <svg className="b3-heads-forkicon" viewBox="0 0 44 46" aria-hidden="true" focusable="false">
                  <path d="M22 4 C 22 18, 8 18, 8 42" fill="none" stroke="#C9973F" strokeWidth="4" strokeLinecap="round" />
                  <path d="M22 4 C 22 18, 36 18, 36 42" fill="none" stroke="#C9973F" strokeWidth="4" strokeLinecap="round" />
                  <path d="M22 4 C 22 18, 8 18, 8 42" fill="none" stroke="#23201C" strokeWidth="1" strokeLinecap="round" opacity="0.5" />
                  <path d="M22 4 C 22 18, 36 18, 36 42" fill="none" stroke="#23201C" strokeWidth="1" strokeLinecap="round" opacity="0.5" />
                  <circle cx="22" cy="4" r="4" fill="#E8C577" stroke="#23201C" strokeWidth="1.4" />
                </svg>
                <div className="b3-heads-splitgroup">
                  <span className="b3-heads-sliptag">numbers 5–8</span>
                  <span className="b3-heads-ticks b3-heads-ticks--4">
                    {SLICES[1].map((v, i) => (
                      <span key={i} className="b3-heads-tick" style={{ height: `${10 + Math.abs(v) * 22}px` }} />
                    ))}
                  </span>
                </div>
              </div>
            </div>

            <div className="b3-heads-leverbox">
              <span className="b3-heads-levercap">fork</span>
              <button
                type="button"
                className="b3-heads-leverbtn"
                aria-label="Fork lever: One row, Split, Stitched"
                data-pos={STAGE_ORDER.indexOf(stage)}
                onClick={() => cycleStage(1)}
                onKeyDown={onLeverKey}
              >
                <span className="b3-heads-leverrail" aria-hidden="true" />
                <span className="b3-heads-leverknob" aria-hidden="true" />
                <span className="b3-heads-levernotches" aria-hidden="true">
                  {STAGE_ORDER.map((s) => (
                    <span key={s} className={s === stage ? "is-on" : ""}>
                      {STAGE_LABEL[s]}
                    </span>
                  ))}
                </span>
                <span className="b3-heads-levercur" aria-hidden="true">
                  {STAGE_LABEL[stage]}
                </span>
              </button>
            </div>
          </div>

          {/* Two reader desks */}
          <div className="b3-heads-deskswrap">
            <div className="b3-heads-desks" role="group" aria-label="Reader desks">
              {(["A", "B"] as ReaderId[]).map((id) => {
                const active = reader === id;
                const n = id === "A" ? 1 : 2;
                const showFlag = (isSplit || isStitched) && active;
                return (
                  <button
                    key={id}
                    type="button"
                    className={`b3-heads-desk${active ? " is-focus" : ""}`}
                    data-reader={id}
                    aria-pressed={active}
                    aria-label={`Reader ${id}, head ${n}`}
                    tabIndex={active ? 0 : -1}
                    ref={(el) => {
                      deskRefs.current[id] = el;
                    }}
                    onClick={() => pickReader(id)}
                    onKeyDown={(e) => onDeskKey(e, id)}
                  >
                    <span className="b3-heads-deskhead">
                      <b>
                        Reader {id} · head {n}
                      </b>
                      <i>{id === "A" ? "solid arcs" : "dashed arcs"}</i>
                    </span>
                    <ArcStrip
                      arcs={DESK_ARCS[id]}
                      variant={id === "A" ? "solid" : "dashed"}
                      className="b3-heads-deskarcs"
                    />
                    <span className="b3-heads-noteslip">
                      {SLICES[id === "A" ? 0 : 1].map((v, i) => (
                        <span key={i} className="b3-heads-noteval">
                          <span
                            className="b3-heads-notebar"
                            style={{ height: `${Math.max(4, Math.abs(v) * 22)}px` }}
                            aria-hidden="true"
                          />
                          {fmtTrim(v)}
                        </span>
                      ))}
                    </span>
                    {showFlag && <span className="b3-heads-noteflag">this reader's note</span>}
                  </button>
                );
              })}
            </div>
            {isSplit && (
              <p className="b3-heads-desknote" aria-hidden="true">
                {reader === "A" ? "binder → glued, glued → spine" : "The → binder → glued → the → spine"}
              </p>
            )}
            {stage === "one" && <p className="b3-heads-notsplit">not split yet</p>}
            <p className="b3-heads-legend">
              <span>
                <i className="b3-heads-linekey is-solid" aria-hidden="true" /> solid arcs: Reader A
              </span>
              <span>
                <i className="b3-heads-linekey is-dashed" aria-hidden="true" /> dashed arcs: Reader B
              </span>
            </p>
          </div>

          {/* Stitching seam + mix roller + output */}
          <div className="b3-heads-seamblock">
            <ThreadSpool />
            <div className="b3-heads-seamrow">
              <div className="b3-heads-stitchwrap">
                <div className="b3-heads-stitchslips" aria-hidden="true">
                  <div className="b3-heads-stitchslip">
                    {SLICES[0].map((v, i) => (
                      <span key={i} className="b3-heads-stitchval">
                        <span className="b3-heads-stitchbar" style={{ height: `${10 + Math.abs(v) * 20}px` }} />
                        {fmtTrim(v)}
                      </span>
                    ))}
                  </div>
                  <div className="b3-heads-stitchslip">
                    {SLICES[1].map((v, i) => (
                      <span key={i} className="b3-heads-stitchval">
                        <span className="b3-heads-stitchbar" style={{ height: `${10 + Math.abs(v) * 20}px` }} />
                        {fmtTrim(v)}
                      </span>
                    ))}
                  </div>
                  <svg className="b3-heads-threadsvg" viewBox="0 0 36 70" aria-hidden="true" focusable="false">
                    {Array.from({ length: 7 }).map((_, i) => (
                      <g key={i} className="b3-heads-stitch" style={{ animationDelay: `${i * 40}ms` }}>
                        <path
                          d={`M 5 ${5 + i * 9.6} C 12 ${8 + i * 9.6}, 24 ${7 + i * 9.6}, 31 ${11 + i * 9.6}`}
                          fill="none"
                          stroke="#2B2723"
                          strokeWidth="1.9"
                          strokeLinecap="round"
                        />
                        <circle cx="7" cy={5.6 + i * 9.6} r="0.9" fill="#FBF7EE" opacity="0.6" />
                      </g>
                    ))}
                  </svg>
                </div>
                <p className="b3-heads-seamlabel">4 + 4 = 8, in order (A then B)</p>
              </div>

              <div className="b3-heads-rollerwrap">
                <span className={`b3-heads-roller${isStitched ? " is-turn" : ""}`} aria-hidden="true" />
                <span className="b3-heads-wtag" aria-hidden="true">
                  W_O
                </span>
                <span className="b3-heads-mixlabel">output mix (learned)</span>
              </div>

              <div className="b3-heads-output">
                <div className="b3-heads-outcard">
                  <span className="b3-heads-outhead">spine 5</span>
                  <span className="b3-heads-outticks" aria-hidden="true">
                    {STITCHED.map((v, i) => (
                      <span key={i} className="b3-heads-outtick">
                        <span className="b3-heads-outbar" style={{ height: `${8 + Math.abs(v) * 20}px` }} />
                        <i>{fmtTrim(v)}</i>
                      </span>
                    ))}
                  </span>
                  <span className="b3-heads-ribbontag">edit → +</span>
                </div>
                <span className="b3-heads-sametag">same shape</span>
              </div>
            </div>
            <p className="b3-heads-mixnote">the mix trades readers' notes — learned, not hand-wired</p>
            <p className="b3-heads-gptnote">
              GPT-2 small: 768 = 12 heads × 64
              <span>each head reads its own slice</span>
            </p>
            <p className="b3-heads-caption">illustrative numbers</p>
          </div>
        </div>

        {/* Check yourself: matching thread on a cloth strip */}
        <div className="b3-heads-check" data-complete={complete || undefined}>
          <span className="b3-tape b3-heads-check-tape" aria-hidden="true" />
          <div className="b3-heads-checkhead">
            <p className="b3-heads-checkprompt" ref={headerRef} tabIndex={-1}>
              Tie each reader's arcs to the habit they follow.
            </p>
            {complete && <MintStamp className="b3-heads-stitchstamp">stitched</MintStamp>}
          </div>
          <ToolButton className="b3-heads-unpick" onClick={unpick}>
            Unpick
          </ToolButton>

          <div className="b3-heads-checkbody" ref={bodyRef}>
            <div className="b3-heads-slips">
              {PATTERN_ORDER.map((pid) => {
                const tied = !!matched[pid];
                return (
                  <button
                    key={pid}
                    type="button"
                    className={`b3-heads-slipbtn${pickedSlip === pid ? " is-picked" : ""}${
                      tied ? " is-tied" : ""
                    }${wobble === pid ? " is-wobble" : ""}`}
                    aria-pressed={pickedSlip === pid}
                    aria-label={patternAriaLabel(pid)}
                    disabled={tied}
                    ref={(el) => {
                      slipRefs.current[pid] = el;
                    }}
                    onClick={() => selectSlip(pid)}
                  >
                    <ArcStrip arcs={PATTERNS[pid].arcs} variant="solid" compact />
                    <span className="b3-heads-slipid">{pid}</span>
                  </button>
                );
              })}
            </div>

            <div className="b3-heads-tags">
              {HABIT_ORDER.map((hid) => {
                const tied = PATTERN_ORDER.some((p) => matched[p] === hid);
                return (
                  <button
                    key={hid}
                    type="button"
                    className={`b3-heads-tagbtn${tied ? " is-tied" : ""}`}
                    disabled={tied}
                    ref={(el) => {
                      tagRefs.current[hid] = el;
                    }}
                    onClick={() => attemptTag(hid)}
                  >
                    {HABITS[hid].label}
                  </button>
                );
              })}
            </div>

            {threads.length > 0 && (
              <svg
                className="b3-heads-threadlayer"
                width={box.w}
                height={box.h}
                viewBox={`0 0 ${Math.max(1, box.w)} ${Math.max(1, box.h)}`}
                aria-hidden="true"
                focusable="false"
              >
                {threads.map((t) => (
                  <path
                    key={`${t.id}-${matched[t.id]}`}
                    className="b3-heads-tiedthread"
                    d={t.d}
                    fill="none"
                    stroke="#2B2723"
                    strokeWidth="2"
                    strokeLinecap="round"
                    pathLength={1}
                  />
                ))}
              </svg>
            )}
          </div>

          <p className="b3-heads-feedback" role="status" aria-live="polite">
            {checkLive}
          </p>
        </div>
      </div>

      <p className="b3-status b3-heads-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          One reader gives one pattern. So the top shelf divides each 8-number row into two slices of 4. Reader A
          and Reader B each run their own causal attention on the same cards and write a 4-number note.
        </p>
        <p>
          The press stitches the notes in order (4 + 4 = 8) and passes them through one learned mix. GPT-2 small
          runs 12 heads of 64 numbers each.
        </p>
      </div>

      <p className="b3-bridge">Attention has gathered. The bottom shelf now thinks each card through alone.</p>
    </div>
  );
}
