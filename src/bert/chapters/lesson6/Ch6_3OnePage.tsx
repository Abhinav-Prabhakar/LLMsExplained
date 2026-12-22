import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { BERT_BASE, TINY, fmt } from "../../data";
import {
  CHECKLIST_63,
  ONE_PAGE_OUT,
  ONE_PAGE_PY,
  REMINDERS_63,
  SIZES_63,
  TAGS_63,
  type Letter63,
} from "./parts";
import "./lesson.css";

/** Vertical centres of the six overlay-tag rows in the 608 x 620 art viewBox. */
const TAG_Y_63 = [196, 272, 348, 424, 500, 576] as const;

const SHELF_Y_63 = [320, 390, 460, 520] as const;
const BOOK_FILLS_63 = ["#EFE3C8", "#E4D4B4", "#F6EFDF", "#DCE7F0"] as const;

interface Book63 {
  x: number;
  y: number;
  w: number;
  h: number;
  fill: string;
}

const SHELF_BOOKS_63: Book63[] = [];
for (let r = 0; r < SHELF_Y_63.length; r++) {
  const shelfY = SHELF_Y_63[r];
  const widths = [8, 6, 9, 7, 6, 9, 7, 8];
  let x = 120;
  for (let c = 0; c < widths.length; c++) {
    const w = widths[c] - 1;
    if (x + w > 171) break;
    const h = 24 + ((r * 5 + c * 7) % 13);
    SHELF_BOOKS_63.push({
      x,
      y: shelfY - h,
      w,
      h,
      fill: BOOK_FILLS_63[(r + c) % BOOK_FILLS_63.length],
    });
    x += widths[c];
  }
}

const ROSETTE_SPOKES_63 = Array.from({ length: 12 }, (_, i) => {
  const a = (Math.PI * 2 * i) / 12;
  return {
    x1: (304 + 10 * Math.cos(a)).toFixed(2),
    y1: (188 + 10 * Math.sin(a)).toFixed(2),
    x2: (304 + 32 * Math.cos(a)).toFixed(2),
    y2: (188 + 32 * Math.sin(a)).toFixed(2),
  };
});

const CABINET_PULLS_63 = [291.5, 316.5].flatMap((cx) =>
  [483.5, 510.5, 537.5].map((cy) => ({ cx, cy }))
);

/** One side (left) of the mirrored reading-room interior; mirrored with scale(-1 1). */
function HalfArt63() {
  return (
    <>
      <rect x={116} y={232} width={58} height={326} fill="#EFE5D2" stroke="#23201C" strokeWidth={1.6} />
      {SHELF_BOOKS_63.map((b, i) => (
        <rect
          key={i}
          x={b.x}
          y={b.y}
          width={b.w}
          height={b.h}
          fill={b.fill}
          stroke="#23201C"
          strokeWidth={1}
        />
      ))}
      {[298, 366, 436, 496].map((y) => (
        <line key={y} x1={118} y1={y} x2={172} y2={y} stroke="#23201C" strokeWidth={1.5} />
      ))}
      <line x1={116} y1={232} x2={174} y2={232} stroke="#23201C" strokeWidth={2} />
      <line x1={116} y1={556} x2={174} y2={556} stroke="#23201C" strokeWidth={2} />
      {[236, 280, 350, 374, 464, 518].map((y, i) => (
        <line
          key={i}
          x1={116}
          y1={y}
          x2={140}
          y2={y}
          stroke="#6E675E"
          strokeWidth={1}
          opacity={0.45}
        />
      ))}

      <path
        d="M176 232 L272 272 L272 484 L176 524 Z"
        fill="#F3EAD8"
        stroke="#23201C"
        strokeWidth={1.9}
        strokeLinejoin="round"
      />
      <path
        d="M192 276 L258 302 L258 356 L192 344 Z"
        fill="none"
        stroke="#23201C"
        strokeWidth={1.2}
      />
      <path
        d="M192 368 L258 380 L258 456 L192 472 Z"
        fill="none"
        stroke="#23201C"
        strokeWidth={1.2}
      />
      <circle cx={252} cy={418} r={8} fill="none" stroke="#23201C" strokeWidth={1.7} />
      <circle cx={252} cy={418} r={2} fill="#C9A24B" stroke="#23201C" strokeWidth={1} />

      <path
        d="M168 518 C168 532, 193 536, 214 536 C235 536, 260 532, 260 518 Z"
        fill="#DFC796"
        stroke="#23201C"
        strokeWidth={1.5}
      />
      <path
        d="M214 518 L176 522 M214 518 L186 531 M214 518 L214 535 M214 518 L242 531 M214 518 L252 522"
        fill="none"
        stroke="#6E675E"
        strokeWidth={1}
        opacity={0.7}
      />
      <path d="M188 531 L183 552 M240 531 L245 552 M180 553 H248" fill="none" stroke="#23201C" strokeWidth={1.5} />
      <path
        d="M194 501 L216 505 L216 517 L190 513 Z"
        fill="#FBF7EE"
        stroke="#23201C"
        strokeWidth={1.2}
        strokeLinejoin="round"
      />
      <path
        d="M216 505 L239 501 L244 513 L216 517 Z"
        fill="#FBF7EE"
        stroke="#23201C"
        strokeWidth={1.2}
        strokeLinejoin="round"
      />
    </>
  );
}

function SizeLine({
  text,
  circled,
}: {
  text: string;
  circled?: string;
}) {
  if (!circled || !text.includes(circled)) {
    return <span className="b6-ch3-sizeline">{text}</span>;
  }
  const at = text.indexOf(circled);
  const before = text.slice(0, at);
  const after = text.slice(at + circled.length);
  return (
    <span className="b6-ch3-sizeline">
      {before}
      <span className="b6-ch3-circled">
        <svg viewBox="0 0 120 38" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <path
            d="M10 8 C 32 2, 92 3, 112 11 C 118 19, 110 29, 88 32 C 60 36, 22 34, 8 27 C 0 19, 2 10, 10 8 Z"
            fill="none"
            stroke="#6E675E"
            strokeWidth={1.6}
            strokeLinecap="round"
          />
        </svg>
        <span>{circled}</span>
      </span>
      {after}
    </span>
  );
}

export default function Ch6_3OnePage() {
  const [active, setActive] = useState<Letter63>("A");
  const current = REMINDERS_63[active];

  return (
    <div className="b6-ch3">
      <div className="b6-ch3-sheet">
        <div className="b6-ch3-creases" aria-hidden="true">
          <span className="b6-ch3-crease b6-ch3-crease-v" />
          <span className="b6-ch3-crease b6-ch3-crease-h b6-ch3-crease-h1" />
          <span className="b6-ch3-crease b6-ch3-crease-h b6-ch3-crease-h2" />
          <span className="b6-ch3-fold b6-ch3-fold-top">fold</span>
          <span className="b6-ch3-fold b6-ch3-fold-bot">fold</span>
          <span className="b6-ch3-fold b6-ch3-fold-h1">fold</span>
          <span className="b6-ch3-fold b6-ch3-fold-h2">fold</span>
        </div>

        <div className="b6-ch3-margin">
          <span>Building LLM · Course 03 · Re-building BERT</span>
        </div>

        <header className="b6-ch3-head">
          <h2 className="b6-ch3-title">BERT · one page</h2>
          <p className="b6-ch3-subtitle">the two-way reader</p>
          <p className="b6-ch3-hint">Tap a tag · A–L</p>
          <p className="b6-ch3-meta">
            Devlin et al. 2019 · 3.3B words · 1,000,000 steps · 256 sequences × up to 512 tokens
          </p>
        </header>

        <div className="b6-ch3-art">
          <svg
            className="b6-ch3-svg"
            viewBox="0 0 608 620"
            role="img"
            aria-label="Mirrored architectural elevation of double doors swung open into a two-way reading room: bookshelves on both side walls, panelled door leaves, a round arch with keystone and rosette fanlight, radial reading tables with open books, a central catalogue cabinet, and pen-blue sight lines crossing both ways."
          >
            <g aria-hidden="true">
              <path
                d="M112 584 L112 120 L138 120 Q304 -20 470 120 L496 120 L496 584 Z"
                fill="#FAF4E6"
                stroke="#23201C"
                strokeWidth={1.9}
                strokeLinejoin="round"
              />
              <path
                d="M120 584 L120 132 L140 132 Q304 -2 468 132 L488 132 L488 584"
                fill="none"
                stroke="#6E675E"
                strokeWidth={1}
                opacity={0.5}
              />
              <path
                d="M154 560 L154 210 A150 150 0 0 1 454 210 L454 560 Z"
                fill="#FBF7EE"
                stroke="#23201C"
                strokeWidth={1.9}
              />
              <path
                d="M163 210 A141 141 0 0 1 445 210"
                fill="none"
                stroke="#6E675E"
                strokeWidth={1}
                opacity={0.45}
              />

              <circle cx={304} cy={188} r={34} fill="#F8F1DF" stroke="#23201C" strokeWidth={1.5} />
              <circle cx={304} cy={188} r={28} fill="none" stroke="#6E675E" strokeWidth={0.9} opacity={0.55} />
              {ROSETTE_SPOKES_63.map((s, i) => (
                <line
                  key={i}
                  x1={s.x1}
                  y1={s.y1}
                  x2={s.x2}
                  y2={s.y2}
                  stroke="#6E675E"
                  strokeWidth={1}
                />
              ))}
              <circle cx={304} cy={188} r={9} fill="#C9A24B" stroke="#23201C" strokeWidth={1.2} />

              <polygon
                points="292,62 316,62 311,96 297,96"
                fill="#E2CC98"
                stroke="#23201C"
                strokeWidth={1.8}
                strokeLinejoin="round"
              />
              <line x1={303} y1={64} x2={301} y2={94} stroke="#6E675E" strokeWidth={1} />
            </g>

            <g aria-hidden="true">
              <HalfArt63 />
            </g>
            <g transform="translate(608 0) scale(-1 1)" aria-hidden="true">
              <HalfArt63 />
            </g>

            <g aria-hidden="true">
              <line x1={112} y1={560} x2={496} y2={560} stroke="#23201C" strokeWidth={1.4} />
              <line x1={112} y1={574} x2={496} y2={574} stroke="#6E675E" strokeWidth={1.1} opacity={0.7} />
              <line x1={132} y1={584} x2={132} y2={560} stroke="#6E675E" strokeWidth={1} opacity={0.5} />
              <line x1={476} y1={584} x2={476} y2={560} stroke="#6E675E" strokeWidth={1} opacity={0.5} />

              <path
                d="M140 330 C210 345, 252 360, 304 370 C352 380, 374 446, 386 506"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth={2}
                strokeLinecap="round"
                opacity={0.85}
              />
              <path
                d="M386 506 L373 503 M386 506 L382 493"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                opacity={0.85}
              />
              <path
                d="M468 330 C398 345, 356 360, 304 370 C256 380, 234 446, 222 506"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth={2}
                strokeLinecap="round"
                opacity={0.85}
              />
              <path
                d="M222 506 L235 503 M222 506 L226 493"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                opacity={0.85}
              />

              <rect x={278} y={470} width={52} height={82} fill="#D8B77A" stroke="#23201C" strokeWidth={1.7} />
              <line x1={278} y1={478} x2={330} y2={478} stroke="#23201C" strokeWidth={1.2} />
              <line x1={304} y1={478} x2={304} y2={552} stroke="#23201C" strokeWidth={1} opacity={0.6} />
              {[478, 507, 534].map((y) => (
                <line key={y} x1={280} y1={y} x2={328} y2={y} stroke="#23201C" strokeWidth={1} opacity={0.6} />
              ))}
              {CABINET_PULLS_63.map((p, i) => (
                <circle
                  key={i}
                  cx={p.cx}
                  cy={p.cy}
                  r={1.9}
                  fill="#F1D48B"
                  stroke="#23201C"
                  strokeWidth={0.9}
                />
              ))}
            </g>

            {TAGS_63.map((t, i) => {
              const side = i < 6 ? "l" : "r";
              const y = TAG_Y_63[i % 6];
              const x1 = side === "l" ? 76 : 532;
              const cx = side === "l" ? 100 : 508;
              const pegX = side === "l" ? 116 : 492;
              const pegY = y - 30;
              const on = active === t.letter;
              return (
                <g
                  key={t.letter}
                  className={`b6-ch3-string${on ? " is-on" : ""}`}
                  aria-hidden="true"
                >
                  <path
                    d={`M${x1} ${y} Q ${cx} ${y - 8} ${pegX} ${pegY}`}
                    fill="none"
                    strokeLinecap="round"
                  />
                  <circle cx={pegX} cy={pegY} r={2.6} fill="#C9A24B" stroke="#23201C" strokeWidth={1.1} />
                </g>
              );
            })}
          </svg>

          <div className="b6-ch3-tags" aria-hidden="true">
            {TAGS_63.map((t, i) => {
              const on = active === t.letter;
              return (
                <button
                  key={t.letter}
                  type="button"
                  tabIndex={-1}
                  aria-hidden="true"
                  className={`b6-ch3-tag b6-ch3-tag-${i < 6 ? "l" : "r"}${on ? " is-on" : ""}`}
                  style={{ top: `calc(${((TAG_Y_63[i % 6] / 620) * 100).toFixed(3)}% - 22px)` }}
                  onClick={() => setActive(t.letter)}
                >
                  <span className="b6-ch3-tag-plate">
                    <svg className="b6-ch3-tag-eye" viewBox="0 0 10 10" aria-hidden="true" focusable="false">
                      <circle cx="5" cy="5" r="3.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.2" />
                    </svg>
                    <span className="b6-ch3-tag-label">
                      {t.letter} · {t.short}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="b6-ch3-legend" role="group" aria-label="Key tags A to L">
          {TAGS_63.map((t) => {
            const on = active === t.letter;
            return (
              <button
                key={t.letter}
                type="button"
                className={`b6-ch3-legbtn${on ? " is-on" : ""}`}
                aria-label={`${t.letter} · ${t.short} — show reminder`}
                aria-pressed={on}
                onClick={() => setActive(t.letter)}
              >
                <span className="b6-ch3-leglabel">
                  {t.letter} · {t.short}
                </span>
              </button>
            );
          })}
        </div>

        <div className="b6-ch3-reminder" role="status" aria-live="polite" aria-atomic="true">
          <span key={active} className="b6-ch3-rem-inner">
            <span className="b6-ch3-rem-prefix">
              {active} · {current.short}
            </span>{" "}
            <span className="b6-ch3-rem-line">{current.line}</span>
          </span>
        </div>

        <section className="b6-ch3-built" aria-labelledby="b6-ch3-built-head">
          <h3 id="b6-ch3-built-head" className="b6-ch3-subhead">
            You built it
          </h3>
          <ul className="b6-ch3-checklist">
            {CHECKLIST_63.map((item) => (
              <li key={item} className="b6-ch3-checkitem">
                <svg className="b6-ch3-checkbox" viewBox="0 0 22 22" aria-hidden="true" focusable="false">
                  <rect
                    x={2}
                    y={2}
                    width={18}
                    height={18}
                    rx={3}
                    fill="#BFE3C6"
                    stroke="#23201C"
                    strokeWidth={1.6}
                  />
                  <path
                    d="M6.5 11.5 L10 15 L16 7"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth={2.2}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span className="b6-sr">done</span>
                <span className="b6-ch3-checktext">{item}</span>
              </li>
            ))}
          </ul>
        </section>

        <div className="b6-ch3-sizes">
          <SizeLine text={SIZES_63[0]} circled={fmt(TINY.params)} />
          <SizeLine text={SIZES_63[1]} circled={fmt(BERT_BASE.params)} />
          <p className="b6-ch3-sizeline b6-ch3-sizeline-lg">{SIZES_63[2]}</p>
        </div>

        <p className="b6-ch3-next">
          Next build: Course 04 — Re-building Mixtral. Earlier: GPT-2 (01), Llama 3 (02).
        </p>
      </div>

      <p className="b6-body">
        Fold it out. Twelve brass key-tags hold the whole two-way reader, from WordPiece to a filled
        blank. Tap a tag to read its one-line reminder. The checklist is a record of what you built,
        not a test. You have the whole reader now: 129,798 Tiny numbers, 110,106,428 in BERT-base,
        and a route to 336,226,108.
      </p>

      <p className="b6-code-note">
        Point at <code className="b6-inline">return emb + L * layer + pooler + mlm + C * 2 + 2</code>{" "}
        — the whole architecture in one line (five parts, with{" "}
        <code className="b6-inline">C * 2 + 2</code> for the NSP head); notice{" "}
        <code className="b6-inline">H</code> sits in the signature because heads split{" "}
        <code className="b6-inline">C</code> but never enters the sum. And{" "}
        <code className="b6-inline">segs = [0] * len(ids)</code> — a single sequence carries only
        segment 0 with positions 0–7 for its 8 tokens (
        <code className="b6-inline">[CLS] the cat sat on the [MASK] [SEP]</code>, ids{" "}
        <code className="b6-inline">[101, 1996, 4937, 2938, 2006, 1996, 103, 102]</code>). This is
        a recap, not a forward pass.
      </p>
      <CodeBlock
        code={ONE_PAGE_PY}
        label="one_page.py"
        className="b6-code"
        highlightLines={[6, 10]}
        output={ONE_PAGE_OUT}
      />
    </div>
  );
}
