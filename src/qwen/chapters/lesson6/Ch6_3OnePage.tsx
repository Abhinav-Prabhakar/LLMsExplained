import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import {
  CHECKLIST,
  HOTSPOTS,
  MapSvg,
  Tick,
  ZONES,
  ZoneStrip,
  plainReminder,
  REMINDERS,
  useSay,
  type Hotspot,
  type Seg,
} from "./parts";
import "./lesson.css";

const PY_ONE_PAGE = `import numpy as np

V, d, L, nq, nkv, hd, h = 256, 64, 2, 4, 2, 16, 176
ids = np.zeros((2, 5), dtype=int)                  # (2, 5) token ids
x = np.zeros((2, 5, V)) @ np.zeros((V, d))         # (2, 5, 64)
q = (x @ np.zeros((d, nq * hd)) + np.zeros(nq * hd)).reshape(2, 5, nq, hd)  # Q with bias
k = x @ np.zeros((d, nkv * hd)) + np.zeros(nkv * hd)
logits = x @ np.zeros((V, d)).T                    # (2, 5, 256) untied head
per_layer = d * nq * hd + nq * hd + 2 * (d * nkv * hd + nkv * hd) + d * d + 3 * d * h + 2 * d
total = 2 * V * d + d + L * per_layer
print("tiny total:", total, "| layer:", per_layer)
print("ids", ids.shape, "-> x", x.shape, "-> q", q.shape, "-> logits", logits.shape)
print("tiny blocks total:", L * per_layer, "| 7B total:", 7615616512)`;

const OUT_ONE_PAGE = `tiny total: 125504 | layer: 46336
ids (2, 5) -> x (2, 5, 64) -> q (2, 5, 4, 16) -> logits (2, 5, 256)
tiny blocks total: 92672 | 7B total: 7615616512`;

function SegLine({ line }: { line: Seg[] }) {
  return (
    <>
      {line.map((s, i) =>
        s.py ? (
          <Py key={i}>{s.t}</Py>
        ) : (
          <span key={i}>{s.t}</span>
        )
      )}
    </>
  );
}

function LanternMark({ active }: { active: boolean }) {
  return (
    <svg viewBox="0 0 48 48" className="qw6-13-ring-svg" aria-hidden="true" focusable="false">
      <circle cx="24" cy="24" r="21" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeDasharray="3 3" className="qw6-13-ring1" />
      <circle cx="24" cy="24" r="16" fill="#f6d64a" opacity="0.2" />
      <path d="M17 14 Q24 10 31 14 L33 31 Q24 36 15 31 Z" fill="#f7d77e" stroke="#23201c" strokeWidth="1.4" strokeLinejoin="round" />
      <path d="M21 13 L20.5 33.5 M24 12 L24 34.5 M27 13 L27.5 33.5" fill="none" stroke="#b0883a" strokeWidth="0.9" />
      <rect x="18" y="11" width="12" height="3.2" rx="1" fill="#3a2e22" />
      <rect x="19" y="33.4" width="10" height="3" rx="1" fill="#3a2e22" />
      <path d="M22.5 36.6 q2 4.4 0 8 M25.5 36.6 q2 4.4 0 8" fill="none" stroke="#c8462f" strokeWidth="1.1" strokeLinecap="round" />
      {active && (
        <>
          <circle cx="24" cy="24" r="21" fill="none" stroke="#23201c" strokeWidth="1.8" className="qw6-13-ring2" />
          <circle cx="24" cy="24" r="3" fill="#3f7a55" className="qw6-13-dot" />
        </>
      )}
    </svg>
  );
}

function HotspotButton({
  h,
  active,
  onPick,
}: {
  h: Hotspot;
  active: boolean;
  onPick: () => void;
}) {
  const vars = {
    "--qw6-hx": `${h.x}%`,
    "--qw6-hy": `${h.y}%`,
    "--qw6-dx": `${h.dx ?? 0}px`,
  } as CSSProperties;
  return (
    <button
      type="button"
      className={`qw6-13-hot qw6-13-hot--${h.band}${active ? " is-active" : ""}`}
      style={vars}
      aria-pressed={active}
      aria-label={`Lantern: ${h.label}`}
      onClick={onPick}
    >
      <span className="qw6-13-ringwrap">
        <LanternMark active={active} />
      </span>
      <span className="qw6-13-hot-chip">{h.label}</span>
      <span className="qw6-13-open">open</span>
    </button>
  );
}

export default function Ch6_3OnePage() {
  const [active, setActive] = useState("tokens");
  const [msg, say] = useSay("");

  const activeHot = HOTSPOTS.find((h) => h.id === active) ?? HOTSPOTS[0];
  const reminder = REMINDERS[active];

  const pick = (id: string) => {
    const h = HOTSPOTS.find((x) => x.id === id);
    if (!h) return;
    setActive(id);
    say(`Reminder: ${h.label}. ${plainReminder(REMINDERS[id])}`);
  };

  const sx = (activeHot.x / 100) * 608;
  const sy = (activeHot.y / 100) * 420;
  const pointerPath = `M ${sx.toFixed(1)} ${(sy + 26).toFixed(1)} Q ${sx.toFixed(1)} 360 224 428`;

  return (
    <div className="qw6-ch qw6-13">
      <p className="qw6-handline">Tap a lantern; read its reminder.</p>

      <div className="qw6-13-stage">
        <div className="qw6-13-sheet">
          <MapSvg />
          <span className="qw6-13-tape qw6-13-tape-a" aria-hidden="true" />
          <span className="qw6-13-tape qw6-13-tape-b" aria-hidden="true" />
          {[33.333, 66.667].map((x) => (
            <span key={`fold-top-${x}`} className="qw6-13-fold qw6-13-fold-top" style={{ left: `${x}%` }} aria-hidden="true">
              fold
            </span>
          ))}
          {[33.333, 66.667].map((x) => (
            <span key={`fold-bottom-${x}`} className="qw6-13-fold qw6-13-fold-bottom" style={{ left: `${x}%` }} aria-hidden="true">
              fold
            </span>
          ))}
          <span className="qw6-13-mnote qw6-13-mnote-tl">from gate to handcart yard</span>
          <span className="qw6-13-mnote qw6-13-mnote-tr">closing time</span>
          <span className="qw6-13-mnote qw6-13-mnote-br">word labels, no numbers</span>
          {ZONES.map((z) => (
            <span key={z.id} className="qw6-13-sheetcap" style={{ left: `${z.capX}%` }}>
              {z.label}
            </span>
          ))}
        </div>

        <svg className="qw6-13-pointer" viewBox="0 0 608 420" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <path key={active} d={pointerPath} fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
          <circle cx={sx.toFixed(1)} cy={sy.toFixed(1)} r="3" fill="#3f7a55" />
        </svg>

        <div className="qw6-13-route">
          {ZONES.map((z) => {
            const zHot = HOTSPOTS.filter((h) => h.zone === z.label);
            return (
              <section key={z.id} className="qw6-13-zone">
                <div className="qw6-13-zstrip">
                  <ZoneStrip zone={z.id} />
                </div>
                <span className="qw6-13-zcap">{z.label}</span>
                <div className="qw6-13-zbtns">
                  {zHot.map((h) => (
                    <HotspotButton key={h.id} h={h} active={active === h.id} onPick={() => pick(h.id)} />
                  ))}
                </div>
              </section>
            );
          })}
        </div>
      </div>

      <div className="qw6-13-under">
        <article className="qw6-13-card">
          <span className="qw6-13-card-tape qw6-13-card-tape-a" aria-hidden="true" />
          <span className="qw6-13-card-tape qw6-13-card-tape-b" aria-hidden="true" />
          <span className="qw6-13-card-tab">reminder</span>
          <div className="qw6-13-card-body" key={active}>
            <p className="qw6-13-card-head">{reminder.heading}</p>
            {reminder.lines.map((line, i) => (
              <p key={i} className="qw6-13-card-line">
                <SegLine line={line} />
              </p>
            ))}
            <p className="qw6-13-card-foot">{reminder.footer}</p>
          </div>
          <p className="qw6-sr" role="status" aria-live="polite">
            <span key={msg.n}>{msg.text}</span>
          </p>
        </article>

        <aside className="qw6-13-slip">
          <div className="qw6-13-slip-headrow">
            <p className="qw6-13-slip-head">You built it</p>
            <span className="qw6-13-slip-note">all stamped</span>
          </div>
          <ul className="qw6-13-slip-list">
            {CHECKLIST.map((line, i) => (
              <li key={i}>
                <Tick className="qw6-13-slip-tick" />
                <span>{line}</span>
              </li>
            ))}
          </ul>
        </aside>
      </div>

      <div className="qw6-prose">
        <p className="qw6-para">
          The whole market on one page, gate to handcart yard. At the gate, 256 raw byte ids pull rows from a
          256 × 64 table. The lantern row trims them with RMSNorm and turns pairs with RoPE at θ = 1,000,000. The
          stall lane holds 28 stalls; one lit stall shows a block: biased Q/K/V, grouped attention, SwiGLU, two
          residual adds. The counter keeps six odds, loss and AdamW. The handcart yard caches K and V, then
          scales to 72B. You built it.
        </p>
      </div>

      <div className="qw6-code-wrap">
        <CodeBlock label="6.3_one_page.py" code={PY_ONE_PAGE} output={OUT_ONE_PAGE} />
      </div>
    </div>
  );
}
