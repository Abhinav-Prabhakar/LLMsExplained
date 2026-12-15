import { useEffect, useRef, useState, type CSSProperties } from "react";
import "./book.css";
import { fmtInt } from "./data";
import {
  INITIAL_STATUS,
  STATION_ANNOUNCEMENTS,
  afterRow,
  beforeRow,
  proofNote,
  valuetextFor,
} from "./stack";
import { PressGlyph } from "./parts";

const PANELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

function tickHeight(v: number, ghost = false): number {
  const base = ghost ? 4 : 6;
  return Math.round(base + Math.max(0, v) * (ghost ? 3.6 : 4.2));
}

function TickRow({
  values,
  ghost,
  showValues,
  label,
}: {
  values: number[];
  ghost?: boolean;
  showValues?: boolean;
  label: string;
}) {
  return (
    <div className={`b3-stack-tickrow${ghost ? " is-before" : " is-after"}`}>
      <span className="b3-stack-rowlabel">{label}</span>
      <div
        className="b3-stack-ticks"
        role="img"
        aria-label={`${label}: ${values.map(fmtInt).join(", ")}`}
      >
        {values.map((v, i) => (
          <span key={i} className="b3-stack-tickcell">
            <span className="b3-stack-tickplot" aria-hidden="true">
              <span
                className="b3-stack-tickbar"
                style={{ height: `${tickHeight(v, ghost)}px` }}
              />
            </span>
            {showValues && <i className="b3-stack-tickval">{fmtInt(v)}</i>}
          </span>
        ))}
      </div>
    </div>
  );
}

function Loupe() {
  return (
    <svg viewBox="0 0 44 50" aria-hidden="true" focusable="false">
      <line x1="27" y1="29" x2="39" y2="45" stroke="#8A5C32" strokeWidth="7" strokeLinecap="round" />
      <line x1="26" y1="28" x2="38" y2="44" stroke="#B98552" strokeWidth="3.5" strokeLinecap="round" />
      <circle cx="18" cy="18" r="15" fill="#FBF7EE" fillOpacity="0.55" stroke="#23201C" strokeWidth="1.6" />
      <circle cx="18" cy="18" r="15" fill="none" stroke="#C9973F" strokeWidth="4" />
      <circle cx="18" cy="18" r="11.5" fill="none" stroke="#E8C577" strokeWidth="1.2" />
      <path d="M11 14 A 8.5 8.5 0 0 1 21 9.8" fill="none" stroke="#FBF7EE" strokeWidth="2" strokeLinecap="round" opacity="0.9" />
    </svg>
  );
}

function RibbonPath({ mid }: { mid?: boolean }) {
  if (mid) {
    return (
      <svg
        className="b3-stack-midribbon"
        viewBox="0 0 300 112"
        preserveAspectRatio="none"
        aria-hidden="true"
        focusable="false"
      >
        <path
          d="M 3 30 H 289 C 299 30, 299 40, 299 56 C 299 72, 299 82, 289 82 H 11"
          fill="none"
          stroke="#C8462F"
          strokeWidth="5"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M 3 30 H 289 C 299 30, 299 40, 299 56 C 299 72, 299 82, 289 82 H 11"
          fill="none"
          stroke="#F8EAD4"
          strokeWidth="2.6"
          strokeDasharray="5 7"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    );
  }
  return null;
}

export default function Ch6() {
  const [k, setK] = useState(0);
  const [status, setStatus] = useState(INITIAL_STATUS);
  const [tentOpen, setTentOpen] = useState(false);
  const firstRender = useRef(true);

  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    const id = window.setTimeout(() => {
      setStatus(STATION_ANNOUNCEMENTS[k]);
    }, 120);
    return () => window.clearTimeout(id);
  }, [k]);

  const setBlock = (next: number) => {
    setK(Math.max(0, Math.min(12, Math.round(next))));
  };

  const loupeLeft = k === 0 ? -6 : 32 + (k - 1) * 46;
  const before = beforeRow(k);
  const after = afterRow(k);
  const note = proofNote(k);
  const beforeLabel = k === 0 ? "pencil ghost: nothing yet" : "before";
  const afterLabel = "after";

  const toggleTent = () => setTentOpen((o) => !o);

  const panelButton = (n: number, extraClass = "") => (
    <button
      key={n}
      type="button"
      className={`b3-stack-panelbtn${k === n ? " is-active" : ""} ${extraClass}`.trim()}
      aria-label={`Show after block ${n}`}
      aria-current={k === n ? "true" : undefined}
      onClick={() => setBlock(n)}
    >
      <PressGlyph className="b3-stack-panelglyph" />
      <span className="b3-stack-numtag">{n}</span>
    </button>
  );

  const panelStamp = (n: number, extraClass = "") => (
    <span
      key={n}
      className={`b3-stack-panelstamp${k === n ? " is-active" : ""} ${extraClass}`.trim()}
      aria-hidden="true"
    >
      <PressGlyph className="b3-stack-panelglyph" />
      <span className="b3-stack-numtag">{n}</span>
    </span>
  );

  return (
    <div className="b3-ch b3-stack">
      <p className="b3-hand b3-stack-hand">Slide the loupe along the stack. Watch the shape tag never change.</p>

      <div className="b3-stack-shapebar">
        <span className="b3-stack-shapetag">
          <span className="b3-stack-pin" aria-hidden="true" />
          5 cards × 8 numbers
        </span>
        <span className="b3-stack-shapeeq" aria-hidden="true">
          =
        </span>
        <span className="b3-stack-shapetag">
          <span className="b3-stack-pin" aria-hidden="true" />
          5 cards × 8 numbers
        </span>
      </div>

      <div className="b3-stack-stripwrap">
        {/* Wide: one fixed row with a sliding brass loupe */}
        <div className="b3-stack-wide">
          <div className="b3-stack-railrow" aria-hidden="true">
            <span className="b3-stack-rail" />
            <span
              className="b3-stack-loupe"
              style={{ "--loupe-left": `${loupeLeft}px` } as CSSProperties}
            >
              <Loupe />
            </span>
          </div>
          <div className="b3-stack-row b3-stack-row--wide">
            <button
              type="button"
              className={`b3-stack-entry${k === 0 ? " is-active" : ""}`}
              aria-label="Show after block 0"
              aria-current={k === 0 ? "true" : undefined}
              onClick={() => setBlock(0)}
            >
              <span className="b3-stack-entrylabel">entry</span>
            </button>
            {PANELS.map((n) => panelButton(n))}
          </div>
          <div className="b3-stack-ribbonrow" aria-hidden="true">
            <span className="b3-stack-ribbonwide" />
            <span className="b3-stack-plusdisc">+</span>
            <span className="b3-stack-exitnote">final LN → readout</span>
          </div>
        </div>

        {/* Two rows of six: buttons between 480 and 583, decorative between 340 and 479 */}
        <div className="b3-stack-mid b3-stack-mid--btns">
          <div className="b3-stack-midhead">
            <button
              type="button"
              className={`b3-stack-midentry${k === 0 ? " is-active" : ""}`}
              aria-label="Show after block 0"
              aria-current={k === 0 ? "true" : undefined}
              onClick={() => setBlock(0)}
            >
              entry
            </button>
            <span className="b3-stack-midnote" aria-hidden="true">
              12 blocks
            </span>
          </div>
          <div className="b3-stack-midgrid">
            <RibbonPath mid />
            {PANELS.map((n) => panelButton(n, "b3-stack-panelbtn--mid"))}
          </div>
          <div className="b3-stack-exitrow" aria-hidden="true">
            <span className="b3-stack-plusdisc">+</span>
            <span className="b3-stack-exitnote">final LN → readout</span>
          </div>
        </div>

        <div className="b3-stack-mid b3-stack-mid--deco">
          <div className="b3-stack-midhead">
            <span
              className={`b3-stack-midentry${k === 0 ? " is-active" : ""}`}
              aria-hidden="true"
            >
              entry
            </span>
            <span className="b3-stack-midnote" aria-hidden="true">
              12 blocks
            </span>
          </div>
          <div className="b3-stack-midgrid">
            <RibbonPath mid />
            {PANELS.map((n) => panelStamp(n, "b3-stack-panelstamp--mid"))}
          </div>
          <div className="b3-stack-exitrow" aria-hidden="true">
            <span className="b3-stack-plusdisc">+</span>
            <span className="b3-stack-exitnote">final LN → readout</span>
          </div>
        </div>

        {/* Narrow: decorative single row of 12 stamped tags */}
        <div className="b3-stack-mini" aria-hidden="true">
          <span className={`b3-stack-minientry${k === 0 ? " is-active" : ""}`}>entry</span>
          <div className="b3-stack-minirow">
            {PANELS.map((n) => (
              <span key={n} className={`b3-stack-ministamp${k === n ? " is-active" : ""}`}>
                {n}
              </span>
            ))}
          </div>
          <div className="b3-stack-exitrow">
            <span className="b3-stack-plusdisc">+</span>
            <span className="b3-stack-exitnote">final LN → readout</span>
          </div>
        </div>
      </div>

      <p className="b3-stack-tally">2 adds × 12 blocks = 24 edits</p>

      {/* Slider + steppers carry interaction at every width */}
      <div className="b3-stack-controls">
        <button
          type="button"
          className="b3-stack-step"
          aria-label="Previous station"
          disabled={k === 0}
          onClick={() => setBlock(k - 1)}
        >
          −
        </button>
        <div className="b3-stack-sliderwrap">
          <span className="b3-stack-sliderrail" aria-hidden="true" />
          <input
            type="range"
            className="b3-stack-range"
            min={0}
            max={12}
            step={1}
            value={k}
            aria-label="Block position: 0 for entry through 12"
            aria-valuetext={valuetextFor(k)}
            onChange={(e) => setBlock(Number(e.target.value))}
          />
          <span className="b3-stack-sliderends" aria-hidden="true">
            <span>0</span>
            <span>6</span>
            <span>12</span>
          </span>
        </div>
        <button
          type="button"
          className="b3-stack-step"
          aria-label="Next station"
          disabled={k === 12}
          onClick={() => setBlock(k + 1)}
        >
          +
        </button>
      </div>

      <p className="b3-stack-gptnote">GPT-2 small: 12 blocks · GPT-2 XL: 48 blocks</p>

      {/* Magnified proof + lift-the-flap tent card */}
      <div className="b3-stack-proofrow">
        <section className="b3-stack-proof" aria-label={`Proof after block ${k}`}>
          <div className="b3-stack-proofhead">
            <p className="b3-stack-proofafter">after block {k}</p>
            <p className="b3-stack-legend">pencil = before · ink = after</p>
          </div>

          <div className="b3-stack-tickrows">
            <TickRow values={before} ghost label={beforeLabel} />
            <TickRow values={after} showValues label={afterLabel} />
          </div>

          <div className="b3-stack-prooffoot">
            <div className="b3-stack-proofnotes">
              <p className="b3-stack-proofnote">{note.line1}</p>
              {note.line2 && <p className="b3-stack-proofnote b3-stack-proofnote--sub">{note.line2}</p>}
            </div>
            <span key={k} className="b3-stack-proofstamp" aria-hidden="true">
              same shape
            </span>
          </div>

          <p className="b3-stack-caption">illustrative drift</p>
        </section>

        <div className={`b3-stack-tent${tentOpen ? " is-open" : ""}`}>
          <span className="b3-stack-tentfold" aria-hidden="true" />
          <button
            type="button"
            className="b3-stack-tentflap"
            aria-expanded={tentOpen}
            aria-controls="b3-stack-tent-inside"
            onClick={toggleTent}
          >
            <span className="b3-stack-tentkicker">block 13?</span>
            <span className="b3-stack-tentprompt">Bolt on block 13. What shape comes out?</span>
            <span className="b3-stack-tentcue" aria-hidden="true">
              {tentOpen ? "fold down ▴" : "lift the flap ▾"}
            </span>
          </button>
          <div
            id="b3-stack-tent-inside"
            className="b3-stack-tentinside"
            hidden={!tentOpen}
            role="status"
            aria-live="polite"
          >
            <p className="b3-stack-tentreveal">
              Still 5 cards × 8 numbers. Every block returns the same shape; in GPT-2 small each card stays 768
              numbers, however many blocks you stack.
            </p>
            <p className="b3-stack-tentnudge">
              If you guessed 6 cards or 9 numbers: edits add onto the same row; they do not widen it.
            </p>
          </div>
        </div>
      </div>

      <p key={status} className="b3-status b3-stack-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          A block takes five cards of 8 numbers and returns five cards of 8 numbers. So another block of the same
          design, with its own learned weights, can bolt on after it. GPT-2 small stacks 12; GPT-2 XL stacks 48.
        </p>
        <p>
          Each pass adds two edits to the ribbon. Early blocks tend to settle nearby structure; later blocks can
          carry wider context. Then a final LayerNorm washes a copy for the readout.
        </p>
      </div>

      <p className="b3-bridge">Time to lock the whole block into a chase and run one card yourself.</p>
    </div>
  );
}
