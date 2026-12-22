import { useState } from "react";
import { TINY } from "../../data";
import { Toggle } from "../../../components/Toggle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  BUNDLES,
  RoughG,
  TINY_SUM,
  Tick,
  bundleCount,
  bundleSum,
  fmt,
  type BundleDef,
} from "./parts";
import "./lesson.css";

const PY_COUNT = `d, h, E, k, L, V, nq, nkv = 64, 64, 8, 2, 2, 256, 4, 2
hd = d // nq
attn = d * d + 2 * d * nkv * hd + d * d           # Q, K, V, O: 12,288
expert = 3 * d * h                                 # SwiGLU gate, up, down: 12,288
shared = attn + d * E + 2 * d                      # attention + router + 2 norms
layer = shared + E * expert                        # 111,232 installed per layer
total = 2 * V * d + d + L * layer                  # emb + untied head + final norm
active = 2 * V * d + d + L * (shared + k * expert) # two experts wake per token
print(layer, total, active, f"{active / total:.1%}")`;

const OUT_COUNT = `111232 255296 107840 42.2%`;

const SHARE = `${(TINY.activeShare * 100).toFixed(1)}%`;
const RATIO = `${TINY.ratio.toFixed(2)}×`;
const MODE_COUNT = BUNDLES.length;

const FLAP_VALUE: Record<1 | 2 | 3, number> = {
  1: TINY.layers * TINY_SUM.experts8,
  2: TINY_SUM.experts8,
  3: TINY_SUM.activeExpert,
};
const FLAP_NUDGE_2 = `That's one layer's experts (${TINY.experts} × ${fmt(TINY_SUM.expert)}).`;
const FLAP_NUDGE_3 = `That's only the two experts one token wakes per layer (${TINY.topK} × ${fmt(
  TINY_SUM.expert
)}).`;
const FLAP_REVEAL = `${fmt(FLAP_VALUE[1])} = ${TINY.layers} layers × ${
  TINY.experts
} experts × ${fmt(TINY_SUM.expert)}. Add shared parts and embeddings for ${fmt(
  TINY_SUM.total
)} installed; only ${fmt(TINY_SUM.active)} wake.`;

const FLAP_IDS = [1, 2, 3] as const;

/* ---------- Stable seeded bench art ---------- */

const SCALE_BASE = roughRect(24, 44, 172, 74, {
  seed: "mx1-13-scale",
  stroke: "#23201C",
  strokeWidth: 2,
  roughness: 1.35,
  fill: "#f2e7d1",
});
const DIAL_RING = roughEllipse(88, 76, 128, 128, {
  seed: "mx1-13-dial",
  stroke: "#23201C",
  strokeWidth: 1.7,
  roughness: 1.35,
  fill: "#fffdf7",
});
const PAN_ART = roughEllipse(110, 26, 190, 34, {
  seed: "mx1-13-pan",
  stroke: "#23201C",
  strokeWidth: 1.9,
  roughness: 1.3,
  fill: "#e9dcc2",
});
const NEEDLE_ART = roughLine(88, 76, 88, 26, {
  seed: "mx1-13-needle",
  stroke: "#c8462f",
  strokeWidth: 2.6,
  roughness: 1.2,
});
const TICKET_ART = roughRect(8, 6, 204, 160, {
  seed: "mx1-13-ticket",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.5,
  fill: "#fffdf7",
});
const FLAP_ART: Record<number, ReturnType<typeof roughRect>> = {
  1: roughRect(4, 5, 70, 38, {
    seed: "mx1-13-flap-1",
    stroke: "#23201C",
    strokeWidth: 1.5,
    roughness: 1.3,
    fill: "#f1e9d9",
  }),
  2: roughRect(4, 5, 70, 38, {
    seed: "mx1-13-flap-2",
    stroke: "#23201C",
    strokeWidth: 1.5,
    roughness: 1.3,
    fill: "#f1e9d9",
  }),
  3: roughRect(4, 5, 70, 38, {
    seed: "mx1-13-flap-3",
    stroke: "#23201C",
    strokeWidth: 1.5,
    roughness: 1.3,
    fill: "#f1e9d9",
  }),
};

const BUNDLE_ART: Record<string, ReturnType<typeof roughRect>> = Object.fromEntries(
  BUNDLES.map((b) => [
    b.id,
    [
      ...roughRect(4, 5, 70, 24, {
        seed: `mx1-13-bundle-${b.id}`,
        stroke: "#23201C",
        strokeWidth: 1.6,
        roughness: 1.45,
        fill: b.kind === "experts" ? "#ead8b6" : b.kind === "attn" ? "#e6e0d0" : "#f1e6d2",
      }),
      ...roughLine(35, 5, 35, 29, {
        seed: `mx1-13-bundle-${b.id}-twine`,
        stroke: "#8a6b3e",
        strokeWidth: 1.5,
        roughness: 1.3,
      }),
      ...roughLine(46, 4, 50, 30, {
        seed: `mx1-13-bundle-${b.id}-twine2`,
        stroke: "#8a6b3e",
        strokeWidth: 1.2,
        roughness: 1.3,
      }),
    ],
  ])
);

const TICKS = [
  { label: "0", deg: -60 },
  { label: "64k", deg: -30 },
  { label: "128k", deg: 0 },
  { label: "192k", deg: 30 },
  { label: "256k", deg: 60 },
] as const;

function polar(deg: number, r: number) {
  const rad = (deg * Math.PI) / 180;
  return { x: 88 + r * Math.sin(rad), y: 76 - r * Math.cos(rad) };
}

function BundleGlyphs({ excluded }: { excluded: Set<string> }) {
  return (
    <span className="mx1-13-panglyphs" aria-hidden="true">
      {BUNDLES.filter((b) => !excluded.has(b.id)).map((b) => (
        <span
          key={b.id}
          className={`mx1-13-panglyph${b.kind === "experts" ? " mx1-is-big" : ""}`}
        />
      ))}
    </span>
  );
}

export default function Ch1_3Blueprint() {
  const [mode, setMode] = useState<"installed" | "active">("installed");
  const [excluded, setExcluded] = useState<Set<string>>(() => new Set());
  const [lastToggled, setLastToggled] = useState<{ id: string; tick: number } | null>(null);

  const [announce, setAnnounce] = useState(
    () =>
      `Installed: ${fmt(bundleSum(false, new Set<string>()))} parameters. ${MODE_COUNT} of ${MODE_COUNT} bundles on pan. All eight experts in both layers counted.`
  );
  const [sceneTick, setSceneTick] = useState(0);

  const [openFlaps, setOpenFlaps] = useState<Set<number>>(() => new Set());
  const [lastFlap, setLastFlap] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedbackTick, setFeedbackTick] = useState(0);

  const active = mode === "active";
  const sum = bundleSum(active, excluded);
  const n = MODE_COUNT - excluded.size;
  const modeCap = active ? "Woke by one token" : "Installed";
  const modeLower = active ? "woke by one token" : "installed";
  const needle = -60 + (120 * sum) / TINY.params;
  const activeAngle = -60 + (120 * TINY.activeParams) / TINY.params;

  const say = (text: string) => {
    setAnnounce(text);
    setSceneTick((t) => t + 1);
  };

  const toggleBundle = (b: BundleDef) => {
    const next = new Set(excluded);
    const wasOn = !next.has(b.id);
    if (wasOn) next.add(b.id);
    else next.delete(b.id);
    setExcluded(next);
    setLastToggled((prev) => ({ id: b.id, tick: (prev?.tick ?? 0) + 1 }));
    const nextN = MODE_COUNT - next.size;
    const nextSum = bundleSum(active, next);
    if (nextN === 0) {
      say("Pan empty: 0 parameters. 0 of 11 bundles on pan.");
    } else if (wasOn) {
      say(
        `${b.short} set aside. ${modeCap}: ${fmt(nextSum)} parameters, ${nextN} of ${MODE_COUNT} bundles on pan.`
      );
    } else {
      say(
        `${b.short} on pan. ${modeCap}: ${fmt(nextSum)} parameters, ${nextN} of ${MODE_COUNT} bundles on pan.`
      );
    }
  };

  const toggleMode = (on: boolean) => {
    const nextMode = on ? "active" : "installed";
    setMode(nextMode);
    const nextSum = bundleSum(nextMode === "active", excluded);
    if (n === 0) {
      say("Pan empty: 0 parameters. 0 of 11 bundles on pan.");
    } else if (nextMode === "active") {
      say(
        `Woke by one token: ${fmt(nextSum)} parameters. ${n} of ${MODE_COUNT} bundles on pan.` +
          (n === MODE_COUNT ? ` ${SHARE} awake, ${RATIO} smaller.` : "")
      );
    } else {
      say(
        `Installed: ${fmt(nextSum)} parameters. ${n} of ${MODE_COUNT} bundles on pan.` +
          (n === MODE_COUNT ? " All 11 bundles on pan; all eight experts counted." : "")
      );
    }
  };

  const liftFlap = (flap: number) => {
    setOpenFlaps((prev) => {
      if (prev.has(flap)) return prev;
      const next = new Set(prev);
      next.add(flap);
      return next;
    });
    setLastFlap(flap);
    if (flap === 1) setSolved(true);
    setFeedbackTick((t) => t + 1);
  };

  const flapNudge = (flap: number | null): string => {
    if (flap === 2) return FLAP_NUDGE_2;
    if (flap === 3) return FLAP_NUDGE_3;
    return "";
  };
  const feedbackBody = solved ? FLAP_REVEAL : flapNudge(lastFlap);
  const feedbackPrefix =
    !solved && lastFlap !== null
      ? `Flap ${lastFlap}: ${fmt(FLAP_VALUE[lastFlap as 1 | 2 | 3])}. `
      : "";
  const subline =
    n === 0
      ? `pan empty · 0 of ${MODE_COUNT} bundles on pan`
      : `${modeLower} · ${n} of ${MODE_COUNT} bundles on pan`;

  return (
    <div className="mx1-ch mx1-13">
      <p className="mx1-handline">Tap a bundle on or off the pan.</p>

      <div className="mx1-13-togglewrap">
        <Toggle
          id="mx1-13-mode"
          label="Weight mode"
          checked={active}
          onChange={toggleMode}
          offText="Installed"
          onText="Woke by one token"
        />
      </div>

      <div className="mx1-13-layout">
        <div className="mx1-13-shared">
          <p className="mx1-13-grouphead">shared</p>
          <div className="mx1-13-bundles mx1-13-bundles-shared">
            {BUNDLES.filter((b) => b.group === "shared").map((b) => {
              const onPan = !excluded.has(b.id);
              const count = bundleCount(b, active);
              const primary = active ? b.activeTag : b.installedTag;
              return (
                <button
                  key={b.id}
                  type="button"
                  className={`mx1-13-bundle${onPan ? "" : " mx1-is-off"}${
                    lastToggled?.id === b.id ? " mx1-is-bumped" : ""
                  }`}
                  aria-pressed={onPan}
                  aria-label={`${b.short}, ${fmt(count)} parameters, ${onPan ? "on pan" : "set aside"}`}
                  onClick={() => toggleBundle(b)}
                >
                  <span
                    key={lastToggled?.id === b.id ? `cloth-${lastToggled.tick}` : "cloth"}
                    className="mx1-13-cloth"
                    aria-hidden="true"
                  >
                    <svg viewBox="0 0 78 34" focusable="false">
                      <RoughG paths={BUNDLE_ART[b.id]} />
                    </svg>
                  </span>
                  <span className="mx1-13-btext">
                    <span className="mx1-13-btag">{primary}</span>
                  </span>
                  <span className={`mx1-13-bstate${onPan ? " mx1-is-on" : " mx1-is-off"}`}>
                    {onPan ? "on pan" : "set aside"}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {(["layer1", "layer2"] as const).map((group) => (
          <div key={group} className={`mx1-13-layer mx1-13-${group}`}>
            <p className="mx1-13-grouphead">{group === "layer1" ? "Layer 1" : "Layer 2"}</p>
            <div className="mx1-13-bundles mx1-13-bundles-layer">
              {BUNDLES.filter((b) => b.group === group).map((b) => {
                const onPan = !excluded.has(b.id);
                const count = bundleCount(b, active);
                const primary = active ? b.activeTag : b.installedTag;
                return (
                  <button
                    key={b.id}
                    type="button"
                    className={`mx1-13-bundle${b.expert ? " mx1-is-experts" : ""}${
                      onPan ? "" : " mx1-is-off"
                    }${lastToggled?.id === b.id ? " mx1-is-bumped" : ""}`}
                    aria-pressed={onPan}
                    aria-label={`${b.short}, ${fmt(count)} parameters, ${onPan ? "on pan" : "set aside"}`}
                    onClick={() => toggleBundle(b)}
                  >
                    <span
                      key={lastToggled?.id === b.id ? `cloth-${lastToggled.tick}` : "cloth"}
                      className="mx1-13-cloth"
                      aria-hidden="true"
                    >
                      <svg viewBox="0 0 78 34" focusable="false">
                        <RoughG paths={BUNDLE_ART[b.id]} />
                      </svg>
                      {b.expert && active && <span className="mx1-13-clothhatch" />}
                    </span>
                    <span className="mx1-13-btext">
                      <span className="mx1-13-btag">{primary}</span>
                      {b.expert && (
                        <span className="mx1-13-bsub">
                          {active ? b.subActive : b.subInstalled}
                        </span>
                      )}
                      {b.expert && active && (
                        <>
                          <span className="mx1-13-bnote">{b.activeNote}</span>
                          <span className="mx1-13-tally" aria-hidden="true">
                            {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
                              <span
                                key={i}
                                className={`mx1-13-stroke${i < TINY.topK ? " mx1-is-inked" : " mx1-is-sleep"}`}
                              />
                            ))}
                          </span>
                        </>
                      )}
                    </span>
                    <span className={`mx1-13-bstate${onPan ? " mx1-is-on" : " mx1-is-off"}`}>
                      {onPan ? "on pan" : "set aside"}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}

        <div className="mx1-13-scalecol">
          <div className="mx1-13-machine">
            <div className="mx1-13-pan">
              <svg className="mx1-13-panart" viewBox="0 0 220 48" aria-hidden="true" focusable="false">
                <RoughG paths={PAN_ART} />
              </svg>
              <BundleGlyphs excluded={excluded} />
            </div>

            <div className="mx1-13-scalebody">
              <svg className="mx1-13-baseart" viewBox="0 0 220 132" aria-hidden="true" focusable="false">
                <RoughG paths={SCALE_BASE} />
              </svg>
              <div className="mx1-13-dialbox">
                <svg
                  className="mx1-13-dialart"
                  viewBox="0 0 176 152"
                  role="img"
                  aria-label="Kitchen scale dial from 0 to 256k"
                >
                  <RoughG paths={DIAL_RING} />
                  <g
                    transform={`rotate(${activeAngle} 88 76)`}
                    aria-hidden="true"
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                  >
                    <line x1="88" y1="22" x2="88" y2="27" />
                  </g>
                  <path
                    d="M 37.8 47 A 58 58 0 0 1 138.2 47"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                  {TICKS.map((t) => {
                    const outer = polar(t.deg, 64);
                    const inner = polar(t.deg, 57);
                    const lab = polar(t.deg, 70);
                    return (
                      <g key={t.label}>
                        <line
                          x1={outer.x}
                          y1={outer.y}
                          x2={inner.x}
                          y2={inner.y}
                          stroke="#23201C"
                          strokeWidth="2"
                          strokeLinecap="round"
                        />
                        <text
                          x={lab.x}
                          y={lab.y + 4}
                          textAnchor="middle"
                          fontSize="11"
                          fontFamily="ui-monospace, Menlo, monospace"
                          fill="#23201C"
                        >
                          {t.label}
                        </text>
                      </g>
                    );
                  })}
                  <text
                    x="168"
                    y="148"
                    textAnchor="end"
                    fontSize="12.5"
                    fontFamily="Patrick Hand, cursive"
                    fill="#6E675E"
                  >
                    255,296
                  </text>
                  <text
                    x="8"
                    y="148"
                    fontSize="12.5"
                    fontFamily="Patrick Hand, cursive"
                    fill="#6E675E"
                  >
                    107,840
                  </text>
                  <g
                    className="mx1-13-needle"
                    style={{ transform: `rotate(${needle}deg)`, transformOrigin: "88px 76px" }}
                  >
                    <RoughG paths={NEEDLE_ART} />
                    <circle cx="88" cy="76" r="6" fill="#C9A24B" stroke="#23201C" strokeWidth="1.8" />
                  </g>
                </svg>
              </div>
            </div>
          </div>

          <div className="mx1-13-ticket">
            {active && n === MODE_COUNT && (
              <svg
                className="mx1-13-sleeparrow"
                viewBox="0 0 24 54"
                aria-hidden="true"
                focusable="false"
              >
                <path
                  d="M21 4 C 7 9, 5 20, 13 27 C 20 33, 10 42, 4 45"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
                <path
                  d="M4 45 L 11 42 M4 45 L 8 51"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
              </svg>
            )}
            <div className="mx1-13-ticketpaper">
              <svg className="mx1-13-ticketart" viewBox="0 0 220 174" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughG paths={TICKET_ART} />
              </svg>
              <div className="mx1-13-ticketbody">
                <div className="mx1-13-ticketreadout">
                  <span key={`num-${mode}-${sum}`} className="mx1-13-ticketnum">
                    {fmt(sum)}
                  </span>
                  <span key={`sub-${subline}`} className="mx1-13-ticketsub">
                    {subline}
                  </span>
                  {n === MODE_COUNT &&
                    (active ? (
                      <span key="third-active" className="mx1-13-ticketthird">
                        {SHARE} awake · <span className="mx1-13-ratio">{RATIO}</span> smaller
                      </span>
                    ) : (
                      <span key="third-installed" className="mx1-13-ticketthird">
                        all eight experts in both layers counted
                      </span>
                    ))}
                </div>

                <p className="mx1-13-checkprompt">
                  One layer has 8 experts, 12,288 parameters each. How many expert parameters in
                  Tiny Mixtral's 2 layers?
                </p>

                <div className="mx1-13-flaps" role="group" aria-label="Check flaps">
                  {FLAP_IDS.map((flap) => {
                    const open = openFlaps.has(flap);
                    const value = fmt(FLAP_VALUE[flap]);
                    return (
                      <button
                        key={flap}
                        type="button"
                        className={`mx1-13-flap${open ? " mx1-is-open" : ""}`}
                        aria-expanded={open}
                        aria-label={
                          open
                            ? `Flap ${flap} of 3 — ${value}`
                            : `Flap ${flap} of 3 — lift to reveal this answer`
                        }
                        onClick={() => liftFlap(flap)}
                      >
                        <svg
                          className="mx1-13-flapart"
                          viewBox="0 0 78 48"
                          preserveAspectRatio="none"
                          aria-hidden="true"
                          focusable="false"
                        >
                          <RoughG paths={FLAP_ART[flap]} />
                        </svg>
                        <span className="mx1-13-flapface">
                          {open ? (
                            <span className="mx1-13-flapnum">{value}</span>
                          ) : (
                            <span className="mx1-13-flapno">{flap}</span>
                          )}
                          {open && flap === 1 && solved && (
                            <Tick className="mx1-13-flaptick" />
                          )}
                        </span>
                        <span className="mx1-13-flapfold" aria-hidden="true" />
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="mx1-13-checkareawrap">
              <p className="mx1-13-checkmsg" role="status" aria-live="polite">
                <span key={feedbackTick}>
                  {feedbackPrefix && <span className="mx1-sr">{feedbackPrefix}</span>}
                  {feedbackBody}
                </span>
              </p>
            </div>
          </div>
        </div>

        <div className="mx1-13-route">
          <span>6 lessons →</span>
          <span>Switchboard → Tokens → Shapes → Blueprint → … → One page</span>
        </div>

        <MarginNote tone="pencil" className="mx1-13-samenote">
          <svg viewBox="0 0 18 58" aria-hidden="true" focusable="false">
            <path
              d="M3 3 C 15 6, 15 22, 6 29 C 15 36, 15 52, 3 55"
              fill="none"
              stroke="#6E675E"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          same SIZE bench twice
        </MarginNote>
      </div>

      <p className="mx1-sr" role="status" aria-live="polite">
        <span key={sceneTick}>{announce}</span>
      </p>

      <div className="mx1-prose">
        <p className="mx1-para">
          Tiny Mixtral shrinks Mixtral's recipe to two layers, 64-wide rows and eight SwiGLU experts
          per layer, 12,288 numbers each.
        </p>
        <p className="mx1-para">
          Installed, every bundle counts: 255,296 numbers. For one token, six of eight experts per
          layer sleep: 107,840 wake, 42.2%, 2.37× smaller. Tiny Mixtral reads raw bytes (vocab 256)
          so training fits on a laptop.
        </p>
      </div>

      <div className="mx1-code-wrap">
        <CodeBlock
          label="count_tiny.py"
          code={PY_COUNT}
          output={OUT_COUNT}
          highlightLines={[5, 6, 8]}
        />
        <ul className="mx1-code-notes">
          <li>
            <span className="mx1-code-ref">line 5</span>
            <Py>shared = attn + d * E + 2 * d  # attention + router + 2 norms</Py>
            <span className="mx1-note-body">
              — one layer's shared stack: 12,288 + 512 + 128 = 12,928 numbers, awake for every token
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 6</span>
            <Py>layer = shared + E * expert  # 111,232 installed per layer</Py>
            <span className="mx1-note-body">
              — installed counts all 8 experts: 12,928 + 98,304 = 111,232
            </span>
          </li>
          <li>
            <span className="mx1-code-ref">line 8</span>
            <Py>active = 2 * V * d + d + L * (shared + k * expert)  # two experts wake per token</Py>
            <span className="mx1-note-body">
              — same shared parts and tables, but only k = 2 experts per layer: 107,840
            </span>
          </li>
        </ul>
      </div>

      <p className="mx1-bridge">Next, Lesson 2 takes the shared road: tickets, RMSNorm, RoPE, grouped attention.</p>
    </div>
  );
}
