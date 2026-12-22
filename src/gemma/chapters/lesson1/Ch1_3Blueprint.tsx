import { Fragment, useState, type CSSProperties } from "react";
import { GEMMA2_2B, TINY, fmt } from "../../data";
import { Toggle } from "../../../components/Toggle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  IMPOSTOR,
  REVEAL_13,
  REAL_IDS,
  Rich,
  RoughG,
  TAGS,
  Tick,
  fullTotal,
  groupHeading,
  needleAngle,
  nudgeForTag,
  tagCountLine,
  tagShape,
  totalFor,
  type Mode,
  type TagDef,
  type TagGroup,
} from "./parts";
import "./lesson.css";

const PY_COUNT = `V, C, L, H, KV, D, F = 256, 64, 2, 4, 2, 16, 256
attn = C * H * D + 2 * C * KV * D + H * D * C      # q, k, v, o: 12,288
geglu = 3 * C * F                                  # gate, up, down: 49,152
norms = 4 * C                                      # four collars per layer
layer = attn + geglu + norms                       # 61,696
emb = V * C                                        # one tied table: 16,384
total = emb + C + L * layer                        # emb + final norm + layers
print(attn, geglu, norms, layer)
print(emb, C, total, total * 4, total * 4 / 1024)`;

const OUT_COUNT = `12288 49152 256 61696
16384 64 139840 559360 546.25`;

const ORDER: Record<string, number> = {
  emb: 2,
  n_f: 3,
  lm_head: 4,
  wq: 11,
  wk: 12,
  wv: 13,
  wo: 14,
  w_gate: 21,
  w_up: 22,
  w_down: 23,
  n_in: 31,
  n_post_a: 32,
  n_pre_f: 33,
  n_post_f: 34,
};

const HEADING_ORDER: Record<TagGroup, number> = {
  whole: 1,
  attention: 10,
  geglu: 20,
  norms: 30,
};

const BOARD_ART = roughRect(3, 3, 594, 494, {
  seed: "gm1-13-board",
  stroke: "#8a7d66",
  strokeWidth: 1.8,
  roughness: 1.5,
});

const CHAIN_ART = [
  ...roughEllipse(10, 10, 10, 18, { seed: "gm1-13-chain", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1.1 }),
  ...roughEllipse(10, 28, 10, 18, { seed: "gm1-13-chain:2", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1.1 }),
  ...roughEllipse(10, 46, 10, 18, { seed: "gm1-13-chain:3", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1.1 }),
];

const DIAL_ART = [
  ...roughEllipse(70, 70, 132, 132, { seed: "gm1-13-dial", stroke: "#6b5326", strokeWidth: 2.1, roughness: 1.3 }),
  ...roughEllipse(70, 70, 112, 112, { seed: "gm1-13-dial:inner", stroke: "#8a6d43", strokeWidth: 1.1, roughness: 1.2 }),
];

const NEEDLE_ART = roughLine(4, 46, 4, 4, {
  seed: "gm1-13-needle",
  stroke: "#C8462F",
  strokeWidth: 2.6,
  roughness: 1.1,
});

const PAN_ART = [
  ...roughLine(5, 5, 85, 5, { seed: "gm1-13-pan", stroke: "#6b5326", strokeWidth: 2, roughness: 1.2 }),
  ...roughLine(5, 5, 24, 28, { seed: "gm1-13-pan:l", stroke: "#6b5326", strokeWidth: 1.8, roughness: 1.2 }),
  ...roughLine(85, 5, 66, 28, { seed: "gm1-13-pan:r", stroke: "#6b5326", strokeWidth: 1.8, roughness: 1.2 }),
  ...roughLine(24, 28, 66, 28, { seed: "gm1-13-pan:base", stroke: "#6b5326", strokeWidth: 1.8, roughness: 1.2 }),
];

const LEDGER_ART = roughRect(3, 3, 194, 114, {
  seed: "gm1-13-ledger",
  stroke: "#8a7a63",
  strokeWidth: 1.4,
  roughness: 1.2,
});

const TAG_ART = Object.fromEntries(
  [...TAGS, IMPOSTOR].map((t) => [
    t.id,
    roughRect(2, 2, 96, 56, {
      seed: `gm1-13-tag-${t.id}`,
      stroke: "#6b5326",
      strokeWidth: 1.4,
      roughness: 1.2,
    }),
  ])
) as Record<string, ReturnType<typeof roughRect>>;

const HOOK_ART = Object.fromEntries(
  [...TAGS, IMPOSTOR].map((t) => [
    t.id,
    roughEllipse(8, 8, 13, 13, {
      seed: `gm1-13-hook-${t.id}`,
      stroke: "#7c6133",
      strokeWidth: 1.6,
      roughness: 1.1,
    }),
  ])
) as Record<string, ReturnType<typeof roughEllipse>>;

const WEIGHT_ART = Array.from({ length: 13 }, (_, i) =>
  roughEllipse(14, 10, 24, 10, {
    seed: `gm1-13-weight-${i}`,
    stroke: "#6b5326",
    strokeWidth: 1.5,
    roughness: 1.1,
  })
);

const TICKS = [
  { label: "0", angle: -60 },
  { label: "¼", angle: -30 },
  { label: "½", angle: 0 },
  { label: "¾", angle: 30 },
  { label: "full", angle: 60 },
];

function TagCountLine({ tag, mode }: { tag: TagDef; mode: Mode }) {
  const line = tagCountLine(tag, mode);
  const at = line.indexOf(" × ");
  if (at < 0) return <span className="gm1-13-count">{line}</span>;
  return (
    <>
      <span className="gm1-13-count">{line.slice(0, at)}</span>
      <span className="gm1-13-counttimes">{line.slice(at)}</span>
    </>
  );
}

export default function Ch1_3Blueprint() {
  const [mode, setMode] = useState<Mode>("tiny");
  const [hung, setHung] = useState<Set<string>>(() => new Set());
  const [announce, setAnnounce] = useState(
    "Tiny Gemma: 0 numbers on the scale, 0 of 13 real tags hung."
  );
  const [statusTick, setStatusTick] = useState(0);

  const [solved, setSolved] = useState(false);
  const [checkLine, setCheckLine] = useState("");
  const [checkTick, setCheckTick] = useState(0);

  const total = totalFor(hung, mode);
  const n = hung.size;
  const complete = n === 13;
  const label = mode === "tiny" ? "Tiny Gemma" : "Gemma 2 2B";
  const angle = needleAngle(total, mode);
  const winnerIds = REAL_IDS.filter((id) => hung.has(id));
  const completion =
    mode === "tiny"
      ? `fp32 weights ${fmt(TINY.fp32Bytes)} B = ${TINY.fp32KiB.toFixed(2)} KiB`
      : `bf16 weights ${fmt(GEMMA2_2B.bf16Bytes)} B = ${GEMMA2_2B.bf16GB.toFixed(2)} GB / ${GEMMA2_2B.bf16GiB.toFixed(2)} GiB`;

  const say = (text: string) => {
    setAnnounce(text);
    setStatusTick((t) => t + 1);
  };

  const sayCheck = (text: string) => {
    setCheckLine(text);
    setCheckTick((t) => t + 1);
  };

  const toggleMode = (next: Mode) => {
    setMode(next);
    const nextLabel = next === "tiny" ? "Tiny Gemma" : "Gemma 2 2B";
    say(`${nextLabel}: ${fmt(totalFor(hung, next))} numbers on the scale, ${hung.size} of 13 real tags hung.`);
  };

  const hangAll = () => {
    const next = new Set<string>(REAL_IDS);
    setHung(next);
    say(`All 13 real tags hung. ${label}: ${fmt(totalFor(next, mode))} numbers on the scale.`);
  };

  const clearPan = () => {
    setHung(new Set());
    say("Pan cleared. 0 numbers on the scale, 0 of 13 real tags hung.");
  };

  const tapReal = (tag: TagDef) => {
    const next = new Set(hung);
    if (next.has(tag.id)) next.delete(tag.id);
    else next.add(tag.id);
    setHung(next);
    const nextTotal = totalFor(next, mode);
    if (solved) sayCheck(`Running total ${fmt(nextTotal)}, ${next.size} of 13 real tags hung.`);
    else sayCheck(`${nudgeForTag(tag, mode)} Running total ${fmt(nextTotal)}.`);
  };

  const tapImpostor = () => {
    setSolved(true);
    sayCheck(REVEAL_13);
  };

  const renderTag = (tag: TagDef) => {
    const isHung = hung.has(tag.id);
    const shape = tagShape(tag, mode);
    return (
      <button
        key={tag.id}
        type="button"
        className={`gm1-13-tag${isHung ? " is-hung" : ""}`}
        aria-pressed={isHung}
        onClick={() => tapReal(tag)}
        style={{ order: ORDER[tag.id] }}
      >
        <svg className="gm1-13-tagrough" viewBox="0 0 100 60" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <RoughG paths={TAG_ART[tag.id]} />
        </svg>
        <svg className="gm1-13-hook" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
          <RoughG paths={HOOK_ART[tag.id]} />
        </svg>
        <span className="gm1-13-hole" aria-hidden="true">
          {isHung && (
            <svg className="gm1-13-holetick" viewBox="0 0 14 10" focusable="false">
              <path d="M2 5 L5.5 8.5 L12 1.5" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
        </span>
        <span className="gm1-13-tagname">{tag.name}</span>
        <span key={`shape-${mode}`} className="gm1-13-tagshape">{shape}</span>
        <span key={`count-${mode}`} className="gm1-13-tagcountline">
          <TagCountLine tag={tag} mode={mode} />
        </span>
        {isHung && <span className="gm1-13-onscale">on scale</span>}
      </button>
    );
  };

  const groups: TagGroup[] = ["whole", "attention", "geglu", "norms"];
  const byGroup: Record<TagGroup, TagDef[]> = {
    whole: TAGS.filter((t) => t.group === "whole"),
    attention: TAGS.filter((t) => t.group === "attention"),
    geglu: TAGS.filter((t) => t.group === "geglu"),
    norms: TAGS.filter((t) => t.group === "norms"),
  };

  return (
    <div className="gm1-ch gm1-13">
      <p className="gm1-handline">Tap tags onto the scale. Read the total.</p>

      <div className="gm1-13-controls">
        <div className="gm1-13-togglewrap">
          <Toggle
            id="gm1-13-mode"
            label="Model"
            checked={mode === "2b"}
            onChange={(on) => toggleMode(on ? "2b" : "tiny")}
            offText="Tiny Gemma"
            onText="Gemma 2 2B"
          />
        </div>
        <div className="gm1-13-ctrlbtns">
          <button type="button" className="gm1-btn" onClick={hangAll} disabled={n === 13}>
            Hang all
          </button>
          <button type="button" className="gm1-btn" onClick={clearPan} disabled={n === 0}>
            Clear pan
          </button>
        </div>
      </div>

      <div className="gm1-13-stage">
        <div className="gm1-13-board">
          <svg className="gm1-13-boardart" viewBox="0 0 600 500" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <RoughG paths={BOARD_ART} />
          </svg>
          <div className="gm1-13-tags">
            {groups.map((g) => (
              <Fragment key={g}>
                <p className="gm1-13-grouphead" style={{ order: HEADING_ORDER[g] }}>
                  {groupHeading(g, mode)}
                </p>
                {byGroup[g].map(renderTag)}
              </Fragment>
            ))}
            <button
              type="button"
              className={`gm1-13-tag gm1-13-impostor${solved ? " is-solved" : ""}`}
              onClick={tapImpostor}
              style={{ order: ORDER[IMPOSTOR.id] }}
            >
              <svg className="gm1-13-tagrough" viewBox="0 0 100 60" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughG paths={TAG_ART[IMPOSTOR.id]} />
              </svg>
              <svg className="gm1-13-hook" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
                <RoughG paths={HOOK_ART[IMPOSTOR.id]} />
              </svg>
              <span className="gm1-13-hole" aria-hidden="true" />
              <span className="gm1-13-tagname">{IMPOSTOR.name}</span>
              <span key={`shape-${mode}`} className="gm1-13-tagshape">{tagShape(IMPOSTOR, mode)}</span>
              <span key={`count-${mode}`} className="gm1-13-tagcountline">
                <TagCountLine tag={IMPOSTOR} mode={mode} />
              </span>
              {!solved && <span className="gm1-13-qmark" aria-hidden="true">?</span>}
              {solved && (
                <>
                  <Tick className="gm1-13-imptick" />
                  <span className="gm1-13-notapart">not a part</span>
                </>
              )}
            </button>
          </div>
          <span className="gm1-13-nobias">no bias tags here</span>
          <div className="gm1-13-promptwrap">
            <p className="gm1-13-prompt">
              <Rich text="One tag on this pegboard is NOT a Tiny Gemma part. Tap it." />
            </p>
            <p className="gm1-13-checkmsg gm1-13-check" role="status" aria-live="polite">
              <span key={checkTick}>{checkLine ? <Rich text={checkLine} /> : ""}</span>
            </p>
          </div>
        </div>

        <div className="gm1-13-scalecol">
          <div className="gm1-13-scale">
            <svg className="gm1-13-chain" viewBox="0 0 20 64" aria-hidden="true" focusable="false">
              <RoughG paths={CHAIN_ART} />
            </svg>
            <div className="gm1-13-dialwrap">
              <div className="gm1-13-dial">
                <svg className="gm1-13-dialart" viewBox="0 0 140 140" aria-hidden="true" focusable="false">
                  <RoughG paths={DIAL_ART} />
                </svg>
                {TICKS.map((t) => (
                  <span
                    key={t.label}
                    className="gm1-13-ticklabel"
                    style={{ "--gm1-13-a": `${t.angle}deg` } as CSSProperties}
                    aria-hidden="true"
                  >
                    {t.label}
                  </span>
                ))}
                <svg
                  className="gm1-13-needle"
                  viewBox="0 0 8 48"
                  style={{ transform: `rotate(${angle.toFixed(2)}deg)` }}
                  aria-hidden="true"
                  focusable="false"
                >
                  <RoughG paths={NEEDLE_ART} />
                </svg>
                <span key={`${mode}-${total}`} className="gm1-13-hub">{fmt(total)}</span>
              </div>
              <span className="gm1-13-fullnote">{`full = ${fmt(fullTotal(mode))}`}</span>
            </div>
            <div className="gm1-13-panwrap" aria-hidden="true">
              <span className="gm1-13-string gm1-13-string-l" />
              <span className="gm1-13-string gm1-13-string-c" />
              <span className="gm1-13-string gm1-13-string-r" />
              <span className="gm1-13-pan">
                <svg className="gm1-13-panart" viewBox="0 0 90 34" preserveAspectRatio="none" focusable="false">
                  <RoughG paths={PAN_ART} />
                </svg>
                {winnerIds.map((id) => {
                  const idx = REAL_IDS.indexOf(id);
                  return (
                    <svg
                      key={id}
                      className="gm1-13-weight"
                      viewBox="0 0 28 16"
                      style={{ "--gm1-13-i": idx } as CSSProperties}
                      focusable="false"
                    >
                      <RoughG paths={WEIGHT_ART[idx]} />
                    </svg>
                  );
                })}
              </span>
            </div>
          </div>
          <p className="gm1-13-tiednote">
            <svg className="gm1-13-tiedarrow" viewBox="0 0 34 16" aria-hidden="true" focusable="false">
              <path d="M2 13 C 9 4, 22 2, 31 6 M 25 2 L 31 6 L 25 11" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            tied: reused as the output head
          </p>

          <div className="gm1-13-ledger">
            <svg className="gm1-13-ledgerart" viewBox="0 0 200 120" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughG paths={LEDGER_ART} />
            </svg>
            <span className="gm1-13-ledgerhead">running total</span>
            <span key={`${mode}-${total}`} className="gm1-13-ledgertotal">
              {fmt(total)}
            </span>
            <span className="gm1-13-ledgercount">{`${n} of 13 tags hung`}</span>
            {complete && <span className="gm1-13-complete">{completion}</span>}
          </div>
        </div>
      </div>

      <p className="gm1-sr gm1-13-status" role="status" aria-live="polite">
        <span key={statusTick}>{announce}</span>
      </p>

      <div className="gm1-prose">
        <p className="gm1-para">
          Every weight hangs here: one tied embedding table, one final norm, and two layers of
          attention, GeGLU and four norm collars.
        </p>
        <p className="gm1-para">
          Hang all thirteen real tags for 139,840. Flip to Gemma 2 2B and the same parts total
          2,614,341,888. There is no separate <Py>lm_head</Py>: the output head is tied to <Py>emb</Py>.
        </p>
      </div>

      <div className="gm1-code-wrap">
        <CodeBlock
          label="count_params.py"
          code={PY_COUNT}
          output={OUT_COUNT}
          highlightLines={[2, 7]}
        />
        <ul className="gm1-code-notes">
          <li>
            <span className="gm1-code-ref">line 2</span>
            <Py>{"attn = C * H * D + 2 * C * KV * D + H * D * C      # q, k, v, o: 12,288"}</Py>
            <span className="gm1-note-body">
              {" — four attention matrices with no biases: 4,096 + 2,048 + 2,048 + 4,096 = 12,288 per layer."}
            </span>
          </li>
          <li>
            <span className="gm1-code-ref">line 7</span>
            <Py>{"total = emb + C + L * layer                        # emb + final norm + layers"}</Py>
            <span className="gm1-note-body">
              {" — one tied table ("}
              <Py>emb</Py>
              {"), one final norm ("}
              <Py>C</Py>
              {"), two layers of 61,696 = 139,840."}
            </span>
          </li>
        </ul>
      </div>

      <p className="gm1-bridge">Every tag is named. Next, Lesson 2 lifts the first one: the embedding lookup.</p>
    </div>
  );
}
