import { Fragment, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughEllipse, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import {
  MICROCOPY,
  OUTPUT_3,
  PANE,
  SRC_3,
  TRAIL,
  Tick,
  NudgeFace,
  mappingTag,
  stageOf,
  trailIndexForLine,
} from "./parts";
import "./lesson.css";

const CHIPS = [
  { label: "(B, T, 4, 16)", nudge: "" },
  { label: "(B, T, 2, 16)", nudge: "K and V use two KV heads, not four." },
  { label: "(B, T, 64)", nudge: "That is x @ wq before the head split." },
  { label: "(B, 4, T, 16)", nudge: "That is after transpose. Reshape splits 64 first." },
] as const;
const REVEAL =
  "Yes. Before the transpose, q is (B, T, 4, 16): batch, token, head, 16 numbers. The transpose moves the head axis next to batch.";

/** q and k, v share one ticket group below 600px. */
const TRAIL_GROUPS: readonly (readonly number[])[] = [[0], [1, 2], [3], [4], [5], [6]];

const SCOPE_PATHS: PathSpec[] = [
  ...roughEllipse(64, 128, 84, 14, { seed: "scope-base", stroke: "#8a6f4a", strokeWidth: 2.4, roughness: 1.5 }),
  ...roughLine(92, 118, 92, 36, { seed: "scope-arm", stroke: "#8a6f4a", strokeWidth: 4.2, roughness: 1.2 }),
  ...roughLine(92, 36, 72, 36, { seed: "scope-arm-top", stroke: "#8a6f4a", strokeWidth: 4.2, roughness: 1.2 }),
  ...roughRect(50, 22, 30, 50, { seed: "scope-tube", stroke: "#6e675e", strokeWidth: 2.2, roughness: 1.3 }),
  ...roughEllipse(65, 80, 38, 15, { seed: "scope-ring", stroke: "#9a7b3f", strokeWidth: 3, roughness: 1.4 }),
  ...roughEllipse(34, 78, 20, 20, { seed: "scope-knob", stroke: "#8a6f4a", strokeWidth: 2.2, roughness: 1.6 }),
  ...roughLine(34, 68, 34, 60, { seed: "scope-knob-stem", stroke: "#8a6f4a", strokeWidth: 2, roughness: 1.2 }),
];

function Ink({ paths }: { paths: PathSpec[] }) {
  return (
    <g>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

function speak(values: readonly string[]): string {
  return values.map((v) => v.replace(/\u2212inf/g, "minus infinity").replace(/\u2212/g, "minus ")).join(", ");
}

/** Fill the templated head references in a caption: head h, h // 2, (h % 2) + 1. */
function resolveCaption(caption: string, head: number): string {
  return caption
    .replace(/h \/\/ 2/g, `${Math.floor(head / 2)}`)
    .replace(/\(h % 2\) \+ 1/g, `${(head % 2) + 1}`)
    .replace(/head h/g, `head ${head}`);
}

export default function Ch3_3InNumpy() {
  const [activeLine, setActiveLine] = useState(9);
  const [head, setHead] = useState(0);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [hasMoved, setHasMoved] = useState(false);
  const reduced = usePrefersReducedMotion();

  const pane = PANE[activeLine];
  const stage = stageOf(activeLine);
  const values = pane.byHead ? pane.byHead[head] : pane.fixed ?? [];
  const caption = resolveCaption(pane.caption, head);
  const rawTag = mappingTag(activeLine, head);
  const tag = rawTag && rawTag !== caption ? rawTag : pane.extraTag ?? null;
  const activeTrail = trailIndexForLine(activeLine);

  function isNoHead(line: number, h: number): boolean {
    return mappingTag(line, Math.floor(h / 2) * 2) === null && PANE[line].noHead === true;
  }

  function announceLine(line: number, h: number) {
    const p = PANE[line];
    const v = p.byHead ? p.byHead[h] : p.fixed ?? [];
    const t = mappingTag(line, h) ?? p.extraTag;
    const cap = resolveCaption(p.caption, h);
    const parts = [`Line ${line}.`, stageOf(line) + "."];
    if (p.title !== "—") parts.push(p.title + ".");
    if (p.title === "—") {
      if (cap === "no head axis here") parts.push("No head axis here.");
      else {
        if (v.length > 0) parts.push("First values: " + speak(v) + ".");
        if (t) parts.push(t + ".");
        if (isNoHead(line, h)) parts.push("No head axis here.");
      }
      setAnnouncement(parts.join(" "));
      return;
    }
    if (cap !== "no head axis here") parts.push(cap + ".");
    if (t && t !== cap) parts.push(t + ".");
    else if (isNoHead(line, h)) parts.push("No head axis here.");
    if (v.length > 0) parts.push("First values: " + speak(v) + ".");
    setAnnouncement(parts.join(" "));
  }

  function chooseLine(line: number) {
    if (line !== activeLine) setHasMoved(true);
    setActiveLine(line);
    announceLine(line, head);
  }

  function chooseHead(h: number) {
    if (h !== head) setHasMoved(true);
    setHead(h);
    const m = mappingTag(activeLine, h);
    const tagText = m
      ? m.replace("←", "reads").replace(/ · /g, ", ")
      : pane.extraTag ?? resolveCaption(pane.caption, h);
    setAnnouncement(
      `Head ${h}. Line ${activeLine}. ${stage}. ${pane.title === "—" ? "" : pane.title + ". "}${tagText}. First values: ${speak(
        pane.byHead ? pane.byHead[h] : pane.fixed ?? []
      )}.`
    );
  }

  function chooseChip(i: number) {
    setPick(i);
    if (i === 0) {
      setSolved(true);
      setAnnouncement(REVEAL);
    } else {
      setAnnouncement(CHIPS[i].nudge);
    }
  }

  const miss = pick !== null && pick !== 0 && !solved;

  return (
    <div className="ll3-root ll3-np">
      <h2 className="ll3-scene-head">Under the microscope: every line has a shape.</h2>

      <section className="ll3-np-scroll" aria-label="Fold-out ruled scroll under a brass microscope">
        <span className="ll3-np-tape ll3-np-tape-l" aria-hidden="true" />
        <span className="ll3-np-tape ll3-np-tape-r" aria-hidden="true" />
        <span className="ll3-np-perf" aria-hidden="true" />
        <span className="ll3-np-curl" aria-hidden="true" />

        <div className="ll3-np-cols">
          <div className="ll3-np-code">
            <CodeBlock
              label="attention.py"
              code={SRC_3}
              activeLine={activeLine}
              onLineClick={chooseLine}
              output={OUTPUT_3}
            />
            <span className="ll3-np-verified" aria-hidden="true">
              <Tick />
              <Tick />
              <Tick />
            </span>
          </div>

          <div className="ll3-np-lens">
            <div className="ll3-np-scope" aria-hidden="true">
              <svg viewBox="0 0 130 140" focusable="false">
                <Ink paths={SCOPE_PATHS} />
                <path d="M65 90 48 116" fill="none" stroke="#6e675e" strokeWidth="1" strokeDasharray="3 4" />
                <path d="M65 90 82 116" fill="none" stroke="#6e675e" strokeWidth="1" strokeDasharray="3 4" />
              </svg>
              {hasMoved && !reduced && <span className="ll3-np-glint" key={activeLine} />}
            </div>
            <div className="ll3-np-lens-top">
              <span className="ll3-np-stage">{stage}</span>
              <span className="ll3-np-lineno">line {activeLine}</span>
            </div>
            <p className="ll3-np-title">{pane.title}</p>
            <div
              className={`ll3-np-values${hasMoved ? " is-updated" : ""}`}
              key={`${activeLine}-${head}`}
            >
              {values.map((v, i) => (
                <span key={i}>{v}</span>
              ))}
            </div>
            <p className="ll3-np-caption">{caption}</p>
            {tag && <p className="ll3-np-tag">{tag}</p>}
            {isNoHead(activeLine, head) && caption !== "no head axis here" && (
              <p className="ll3-np-nohead">no head axis here</p>
            )}
            {(activeLine === 13 || activeLine === 14) && (
              <MarginNote tone="pencil" className="ll3-np-stored">
                stored once
              </MarginNote>
            )}
            <span className="ll3-np-batch-note">batch 0 · seat 4</span>
            <div className="ll3-np-heads" role="group" aria-label="Choose a query head">
              {[0, 1, 2, 3].map((h) => (
                <button
                  key={h}
                  type="button"
                  className={`ll3-np-head${head === h ? " is-sel" : ""}`}
                  aria-pressed={head === h}
                  onClick={() => chooseHead(h)}
                >
                  Head {h}
                </button>
              ))}
            </div>
            <p
              className={`ll3-np-micro${hasMoved ? " is-updated" : ""}`}
              key={activeLine}
            >
              {MICROCOPY[activeLine]}
            </p>
          </div>
        </div>

        <p className="ll3-body ll3-np-p1">
          Click any line. The lens shows its stage, its shape, and the first numbers for the head you
          choose.
        </p>

        <div className="ll3-np-trail-block">
          <span className="ll3-np-trail-lab">shape trail</span>
          <div className="ll3-np-trail">
            {TRAIL_GROUPS.map((group, gi) => (
              <span
                className={`ll3-np-ticket-group${group.length > 1 ? " is-pair" : ""}`}
                key={group.join("-")}
              >
                {group.map((ti, k) => {
                  const t = TRAIL[ti];
                  const isActive = ti === activeTrail;
                  return (
                    <Fragment key={t.label}>
                      {k > 0 && (
                        <span className="ll3-np-pair-link" aria-hidden="true">
                          →
                        </span>
                      )}
                      <button
                        type="button"
                        className={`ll3-np-ticket${isActive ? " is-active" : ""}`}
                        aria-current={isActive ? "true" : undefined}
                        aria-label={`Jump to shape ${t.label}, line ${t.line}`}
                        onClick={() => chooseLine(t.line)}
                      >
                        <span className="ll3-np-ticket-hole" aria-hidden="true" />
                        {t.label}
                      </button>
                    </Fragment>
                  );
                })}
                {gi < TRAIL_GROUPS.length - 1 && (
                  <span className="ll3-np-arrow" aria-hidden="true">
                    →
                  </span>
                )}
              </span>
            ))}
          </div>
          <p className="ll3-body ll3-np-p2">
            <Py>rope</Py> turns <Py>q</Py> and <Py>k</Py> by seat. Keys and values are stored twice,
            then repeated across four query heads for the dot product.
          </p>
        </div>

        <section className="ll3-np-check" aria-label="Check yourself">
          <span className="ll3-np-check-tape ll3-np-check-tape-l" aria-hidden="true" />
          <span className="ll3-np-check-tape ll3-np-check-tape-r" aria-hidden="true" />
          <p className="ll3-np-check-lab">fill the blank</p>
          <p className="ll3-check-prompt">
            Which shape fills the reshape blank in <Py>q = (x @ wq).reshape(___)</Py>?
          </p>
          <p className="ll3-np-blank-line">
            <span>q = (x @ wq).reshape(</span>
            <span className={`ll3-np-blank${solved ? " is-filled" : ""}`}>
              {solved ? "(B, T, 4, 16)" : "____"}
            </span>
            <span>).transpose(0, 2, 1, 3)</span>
          </p>
          <div className="ll3-np-chips" role="group" aria-label="Choose the reshape shape">
            {CHIPS.map((chip, i) => (
              <button
                key={chip.label}
                type="button"
                className={`ll3-np-chip${pick === i ? " is-picked" : ""}${miss && pick === i ? " is-circled" : ""}`}
                aria-pressed={pick === i}
                onClick={() => chooseChip(i)}
              >
                {chip.label}
              </button>
            ))}
          </div>
          {solved && (
            <div className="ll3-np-good">
              <Tick />
              <p>
                Yes. Before the transpose, q is (B, T, 4, 16): batch, token, head, 16 numbers. The
                transpose moves the head axis next to batch.
              </p>
              <span className="ll3-stamp" aria-hidden="true">
                reshaped
              </span>
            </div>
          )}
          {miss && (
            <p className="ll3-check-nudge">
              <NudgeFace />
              <span>{CHIPS[pick].nudge}</span>
            </p>
          )}
        </section>
      </section>

      <p className="ll3-bridge">
        Attention is built. Next: the gated SwiGLU feed-forward that follows it in the block.
      </p>

      <p className="ll3-sr-only" role="status" aria-live="polite">
        {announcement}
      </p>
    </div>
  );
}
