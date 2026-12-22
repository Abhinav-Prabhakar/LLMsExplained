import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import {
  roughArrow,
  roughEllipse,
  roughLine,
  roughRect,
} from "../../../lib/rough";
import { CANONICAL, PROMPT, ROUTER, softmaxAt } from "../../data";
import { RoughPaths, Tick, samePair } from "./parts";
import "./lesson.css";

type Stage = 0 | 1 | 2 | 3;

interface FloorRoute {
  experts: readonly [number, number];
  gates: readonly [number, number];
}

interface Route {
  seat: number;
  token: string;
  floors: readonly [FloorRoute, FloorRoute];
}

const round2 = (v: number): number => Math.round(v * 100) / 100;

const ROUTES: readonly Route[] = [
  {
    seat: 0,
    token: "<s>",
    floors: [
      {
        experts: [ROUTER.top[0], ROUTER.top[1]],
        gates: [round2(ROUTER.gates[0]), round2(ROUTER.gates[1])],
      },
      { experts: [5, 1], gates: [0.57, 0.43] },
    ],
  },
  {
    seat: 1,
    token: "▁the",
    floors: [
      { experts: [4, 6], gates: [0.66, 0.34] },
      { experts: [2, 0], gates: [0.58, 0.42] },
    ],
  },
  {
    seat: 2,
    token: "▁train",
    floors: [
      { experts: [1, 3], gates: [0.71, 0.29] },
      { experts: [6, 4], gates: [0.55, 0.45] },
    ],
  },
  {
    seat: 3,
    token: "▁pulled",
    floors: [
      { experts: [7, 5], gates: [0.61, 0.39] },
      { experts: [7, 5], gates: [0.53, 0.47] },
    ],
  },
  {
    seat: 4,
    token: "▁into",
    floors: [
      { experts: [2, 4], gates: [0.68, 0.32] },
      { experts: [3, 1], gates: [0.60, 0.40] },
    ],
  },
  {
    seat: 5,
    token: "▁the",
    floors: [
      { experts: [0, 6], gates: [0.59, 0.41] },
      { experts: [4, 2], gates: [0.64, 0.36] },
    ],
  },
];

const REPEAT_SEAT =
  ROUTES.find((r) => samePair(r.floors[0].experts, r.floors[1].experts))?.seat ?? -1;

const TOKENS = CANONICAL.tokens;
const ODDS = CANONICAL.probs;
const FULL_ODDS = softmaxAt(1);

const STAGE_LABELS: readonly string[] = [
  "Landings loaded",
  "Layer 1: first doors open",
  "Layer 2: second doors open",
  "Top landing: six odds",
];

const REVEAL =
  "▁pulled keeps expert pair {5,7} on both floors (gates 0.61/0.39 then 0.53/0.47). Same pair, different layer weights.";

function tokenAnnounce(route: Route): string {
  const [f1, f2] = route.floors;
  return `${route.token}: floor 1 experts ${f1.experts[0]} and ${f1.experts[1]}, ${f1.gates[0].toFixed(
    2
  )}/${f1.gates[1].toFixed(2)}; floor 2 experts ${f2.experts[0]} and ${f2.experts[1]}, ${f2.gates[0].toFixed(
    2
  )}/${f2.gates[1].toFixed(2)}.`;
}

function detailLine(route: Route): string {
  const [f1, f2] = route.floors;
  return `${route.token}: floor 1 experts ${f1.experts[0]} and ${f1.experts[1]}, gates ${f1.gates[0].toFixed(
    2
  )}/${f1.gates[1].toFixed(2)} · floor 2 experts ${f2.experts[0]} and ${f2.experts[1]}, gates ${f2.gates[0].toFixed(
    2
  )}/${f2.gates[1].toFixed(2)}`;
}

function nudgeFor(seat: number): string {
  if (seat === 0) return "<s> picks {0,2} then {5,1} — no match.";
  if (seat === 1 || seat === 5) return "Each ▁the changes pairs between floors.";
  if (seat === 2) return "{1,3} on floor 1, {6,4} on floor 2.";
  if (seat === 4) return "{2,4} then {3,1}.";
  return REVEAL;
}

function floorIsOpen(seat: number, floorIndex: 0 | 1, stage: Stage, selectedToken: number | null): boolean {
  return selectedToken === seat || stage > floorIndex;
}

/* ---------- Rough drawings ---------- */

const STAIR_STEPS = [
  ...roughLine(4, 268, 58, 268, { seed: "mx4-3-stairs-0", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(58, 268, 58, 242, { seed: "mx4-3-stairs-1", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(58, 242, 106, 242, { seed: "mx4-3-stairs-2", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(106, 242, 106, 214, { seed: "mx4-3-stairs-3", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(106, 214, 158, 214, { seed: "mx4-3-stairs-4", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(158, 214, 158, 186, { seed: "mx4-3-stairs-5", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(158, 186, 210, 186, { seed: "mx4-3-stairs-6", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(210, 186, 210, 158, { seed: "mx4-3-stairs-7", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(210, 158, 262, 158, { seed: "mx4-3-stairs-8", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(262, 158, 262, 130, { seed: "mx4-3-stairs-9", stroke: "#8A7D6B", strokeWidth: 1.6 }),
  ...roughLine(262, 130, 326, 130, { seed: "mx4-3-stairs-10", stroke: "#8A7D6B", strokeWidth: 1.6 }),
];
const BOARD_BG = roughRect(2, 2, 300, 150, {
  seed: "mx4-3-board",
  stroke: "#8A7D6B",
  strokeWidth: 1.5,
  roughness: 1.6,
});
const DOOR_ARROW = roughArrow(2, 7, 18, 3, {
  seed: "mx4-3-arrow-1",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});
const PAIR_CIRCLE = roughEllipse(36, 14, 64, 22, {
  seed: "mx4-3-circle",
  stroke: "#6E675E",
  strokeWidth: 2,
  roughness: 1.5,
});
const ROUTE_RULE = roughLine(2, 3, 250, 4, {
  seed: "mx4-3-route-rule",
  stroke: "#8A7D6B",
  strokeWidth: 1.3,
  roughness: 1.5,
});

const DRY_RUN_PY = `import numpy as np

cands = [" station", " harbor", " tunnel", " siding", " bridge", " clouds"]
logits = np.array([3.1, 2.5, 2.0, 1.5, 1.0, 0.2])
e = np.exp(logits - logits.max())        # subtract max for stability
probs = e / e.sum()                      # six odds, summing to 1
print(np.round(probs, 3).tolist())
print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))`;

const DRY_RUN_OUT = `[0.442, 0.243, 0.147, 0.089, 0.054, 0.024]
' station' p = 0.442`;

function Star() {
  return (
    <svg className="mx4-3-star" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path
        d="M12 2.6 L14.8 8.7 L21.5 9.5 L16.5 14.1 L17.9 20.7 L12 17.4 L6.1 20.7 L7.5 14.1 L2.5 9.5 L9.2 8.7 Z"
        fill="#F6D64A"
        stroke="#23201C"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function Ch4_3DryRun() {
  const [stage, setStage] = useState<Stage>(0);
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
  const [selectedCandidate, setSelectedCandidate] = useState<number | null>(null);
  const [checkSolved, setCheckSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [announcement, setAnnouncement] = useState("");

  const selectedRoute = selectedToken === null ? null : ROUTES[selectedToken];

  const tapToken = (seat: number) => {
    const route = ROUTES[seat];
    setSelectedToken(seat);
    setAnnouncement(tokenAnnounce(route));
    if (seat === REPEAT_SEAT) {
      setCheckSolved(true);
      setFeedback(REVEAL);
    } else if (!checkSolved) {
      setFeedback(nudgeFor(seat));
    }
  };

  const step = () => {
    if (stage === 0) {
      setStage(1);
      setAnnouncement("Layer 1: six tokens, twelve expert doors open.");
    } else if (stage === 1) {
      setStage(2);
      setAnnouncement("Layer 2: six tokens, twelve expert doors open.");
    } else if (stage === 2) {
      setStage(3);
      setAnnouncement(
        `Next-token odds open: "${TOKENS[0]}" leads at ${ODDS[0].toFixed(3)}.`
      );
    }
  };

  const reset = () => {
    setStage(0);
    setSelectedToken(null);
    setSelectedCandidate(null);
    setCheckSolved(false);
    setFeedback("");
    setAnnouncement("Back to the landings.");
  };

  const pickCandidate = (i: number) => {
    setSelectedCandidate(i);
    setAnnouncement(`"${TOKENS[i]}": probability ${ODDS[i].toFixed(3)}.`);
  };

  const renderLanding = (route: Route) => {
    const selected = selectedToken === route.seat;
    const solvedHere = checkSolved && route.seat === REPEAT_SEAT;
    return (
      <div className="mx4-3-landing" key={route.seat}>
        <button
          type="button"
          className={`mx4-3-seat${selected ? " mx4-selected" : ""}${
            solvedHere ? " mx4-solved" : ""
          }`}
          aria-pressed={selected}
          aria-label={`Seat ${route.seat}, token ${route.token}`}
          onClick={() => tapToken(route.seat)}
        >
          <span className="mx4-3-seatnum">{route.seat}</span>
          <span className="mx4-3-seattoken">{route.token}</span>
          {solvedHere && <Tick className="mx4-3-seattick" />}
          <span className="mx4-3-minitags" aria-hidden="true">
            <span>
              floor 1 [{route.floors[0].experts[0]}, {route.floors[0].experts[1]}]
            </span>
            <span>
              floor 2 [{route.floors[1].experts[0]}, {route.floors[1].experts[1]}]
            </span>
          </span>
        </button>

        <div className="mx4-3-doorrows">
          {route.floors.map((floor, fi) => {
            const floorIndex = fi as 0 | 1;
            const open = floorIsOpen(route.seat, floorIndex, stage, selectedToken);
            const circled = checkSolved && route.seat === REPEAT_SEAT && open;
            return (
              <div
                className={`mx4-3-floorrow${open ? " mx4-open" : ""}${
                  circled ? " mx4-circled" : ""
                }`}
                key={fi}
              >
                <span className="mx4-3-floorlab">Layer {fi + 1}</span>
                <div
                  className="mx4-3-doors"
                  role="img"
                  aria-label={
                    open
                      ? `Layer ${fi + 1} experts ${floor.experts[0]} and ${floor.experts[1]}, gates ${floor.gates[0].toFixed(
                          2
                        )} and ${floor.gates[1].toFixed(2)}`
                      : `Layer ${fi + 1} doors closed`
                  }
                >
                  {[0, 1, 2, 3, 4, 5, 6, 7].map((door) => {
                    const slot =
                      floor.experts[0] === door ? 0 : floor.experts[1] === door ? 1 : -1;
                    const isOpen = open && slot >= 0;
                    return (
                      <span
                        key={door}
                        className={`mx4-3-door${isOpen ? " mx4-open" : ""}`}
                      >
                        {door}
                      </span>
                    );
                  })}
                </div>
                {open && (
                  <span className="mx4-3-openinfo" aria-hidden="true">
                    <RoughPaths
                      paths={DOOR_ARROW}
                      viewBox="0 0 20 10"
                      className="mx4-3-miniarrow"
                    />
                    <span className="mx4-3-gatepair">
                      {floor.gates[0].toFixed(2)} / {floor.gates[1].toFixed(2)}
                    </span>
                  </span>
                )}
                {circled && (
                  <span className="mx4-3-circledpair" aria-hidden="true">
                    <svg
                      className="mx4-3-paircircle"
                      viewBox="0 0 72 28"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      {PAIR_CIRCLE.map((p, i) => (
                        <path
                          key={i}
                          d={p.d}
                          fill="none"
                          stroke={p.stroke}
                          strokeWidth={p.strokeWidth}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                    </svg>
                    <span className="mx4-3-pairtag">
                      {`{${floor.experts[0]},${floor.experts[1]}}`}
                    </span>
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <div className="mx4-scene mx4-3">
      <div className="mx4-3-promptstrip">
        <span className="mx4-3-prompttag">prompt</span>
        <code className="mx4-3-prompttext">{`"${PROMPT}"`}</code>
        <span className="mx4-3-promptnote">slices shown whole · add_bos_token true</span>
        <MarginNote tone="pencil" className="mx4-3-seatnote">
          {"5 pieces + <s> = 6 seats"}
        </MarginNote>
      </div>

      <p className="mx4-prose mx4-3-p1">
        Six seats: <Py>{"<s>"}</Py> at seat 0, then five word pieces. Each token climbs both Tiny
        layers alone. On every floor it opens two of eight expert doors and blends their edits.
      </p>

      <div className="mx4-3-controls">
        <button
          type="button"
          className="mx4-3-step"
          onClick={step}
          disabled={stage === 3}
          aria-disabled={stage === 3}
        >
          Step
        </button>
        <button type="button" className="mx4-3-reset" onClick={reset}>
          Reset
        </button>
        <span className="mx4-3-stagelabel">{STAGE_LABELS[stage]}</span>
      </div>

      <div className="mx4-3-layout">
        <div className="mx4-3-left">
          <div className="mx4-3-leftflow">
            <div className="mx4-3-staircol">
              <div className="mx4-3-flight">
                <span className="mx4-3-doorsnote">8 doors · 2 open per token</span>
                <svg
                  className="mx4-3-stairs-bg"
                  viewBox="0 0 350 300"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  focusable="false"
                >
                  {STAIR_STEPS.map((p, i) => (
                    <path
                      key={i}
                      d={p.d}
                      fill="none"
                      stroke={p.stroke}
                      strokeWidth={p.strokeWidth}
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                </svg>
                <div className="mx4-3-landings">{ROUTES.map(renderLanding)}</div>
              </div>

              <div className="mx4-3-detail">
                <p className="mx4-3-detail-line">
                  {selectedRoute === null
                    ? "Tap a token, or press Step."
                    : detailLine(selectedRoute)}
                </p>
                {selectedRoute !== null && (
                  <div className="mx4-3-detail-doors" aria-hidden="true">
                    {selectedRoute.floors.map((floor, fi) => (
                      <div className="mx4-3-detail-floor" key={fi}>
                        <span className="mx4-3-detail-flab">floor {fi + 1}</span>
                        <div className="mx4-3-detail-chips">
                          {[0, 1, 2, 3, 4, 5, 6, 7].map((door) => {
                            const isOpen =
                              door === floor.experts[0] || door === floor.experts[1];
                            return (
                              <span
                                key={door}
                                className={`mx4-3-door${isOpen ? " mx4-open" : ""}`}
                              >
                                {door}
                              </span>
                            );
                          })}
                        </div>
                        <span className="mx4-3-detail-gates">
                          {floor.gates[0].toFixed(2)} / {floor.gates[1].toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <p className="mx4-3-checkprompt">
                Tap the one token whose expert pair repeats on both floors.
              </p>

              <div className="mx4-live mx4-3-live" aria-live="polite">
                {announcement && <span className="mx4-3-ann">{announcement}</span>}
                {feedback && <span className="mx4-3-fb">{feedback}</span>}
              </div>
            </div>

            <div className={`mx4-3-odds${stage === 3 ? " mx4-open" : " mx4-closed"}`}>
              <RoughPaths
                className="mx4-3-boardbg"
                paths={BOARD_BG}
                viewBox="0 0 304 154"
                preserveAspectRatio="none"
              />
              {stage < 3 ? (
                <div className="mx4-3-odds-flap">
                  <span className="mx4-3-odds-flaptitle">next-token odds · press Step</span>
                </div>
              ) : (
                <div className="mx4-3-odds-body">
                  <div className="mx4-3-odds-head">
                    <span className="mx4-3-odds-title">next-token odds</span>
                  </div>
                  <div className="mx4-3-bars" role="group" aria-label="Next-token odds">
                    {TOKENS.map((token, i) => {
                      const prob = ODDS[i];
                      const pct = (FULL_ODDS[i] / FULL_ODDS[0]) * 100;
                      const top = i === 0;
                      const selected = selectedCandidate === i;
                      return (
                        <button
                          key={token}
                          type="button"
                          className={`mx4-3-bar${selected ? " mx4-selected" : ""}${
                            top ? " mx4-top" : ""
                          }`}
                          aria-pressed={selected}
                          aria-label={`${`"${token}"`} probability ${prob.toFixed(3)}${
                            top ? ", top" : ""
                          }`}
                          onClick={() => pickCandidate(i)}
                        >
                          <span className="mx4-3-barhead">
                            <span className="mx4-3-bartok">{`"${token}"`}</span>
                            {top && <span className="mx4-3-top">top</span>}
                            <span className="mx4-3-barprob">{prob.toFixed(3)}</span>
                          </span>
                          <span className="mx4-3-bartrack" aria-hidden="true">
                            <span
                              className="mx4-3-barfill"
                              style={{ width: `${pct}%` }}
                            />
                            {top && <Star />}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="mx4-3-right">
          <p className="mx4-prose mx4-3-p2">
            Each floor has its own eight experts and its own weights. After the second landing, the
            last token&apos;s row becomes six next-token odds —{" "}
            <Py>{`"${CANONICAL.tokens[0]}"`}</Py> on top at 0.442.
          </p>

          <div className="mx4-3-route">
            <div className="mx4-3-routehead">
              <span className="mx4-3-routetitle">route table · 6 tokens · 24 expert visits</span>
            </div>
            <svg
              className="mx4-3-routerule"
              viewBox="0 0 254 8"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {ROUTE_RULE.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <table className="mx4-3-routetable">
              <thead>
                <tr>
                  <th scope="col">token</th>
                  <th scope="col">floor 1</th>
                  <th scope="col">floor 2</th>
                </tr>
              </thead>
              <tbody>
                {ROUTES.map((route) => {
                  const [f1, f2] = route.floors;
                  const selected = selectedToken === route.seat;
                  return (
                    <tr key={route.seat} className={selected ? "mx4-selected" : ""}>
                      <th scope="row">
                        <span className="mx4-3-rtoken">{route.token}</span>
                        <span className="mx4-3-rseat">{route.seat}</span>
                      </th>
                      <td>
                        <span className="mx4-3-celllab">floor 1</span>
                        <span className="mx4-3-cellpair">
                          [{f1.experts[0]}, {f1.experts[1]}]
                        </span>
                        <span className="mx4-3-cellgates">
                          <span className="mx4-3-celllab">gates</span>
                          <span className="mx4-3-cellvals">
                            {f1.gates[0].toFixed(2)} / {f1.gates[1].toFixed(2)}
                          </span>
                        </span>
                      </td>
                      <td>
                        <span className="mx4-3-celllab">floor 2</span>
                        <span className="mx4-3-cellpair">
                          [{f2.experts[0]}, {f2.experts[1]}]
                        </span>
                        <span className="mx4-3-cellgates">
                          <span className="mx4-3-celllab">gates</span>
                          <span className="mx4-3-cellvals">
                            {f2.gates[0].toFixed(2)} / {f2.gates[1].toFixed(2)}
                          </span>
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <div className="mx4-3-stamps">
              <ShapeTag tone="mint">6 seats · 2 layers · 2 experts</ShapeTag>
              <span className="mx4-3-stamp">24 expert visits</span>
            </div>
          </div>
        </div>
      </div>

      <CodeBlock
        code={DRY_RUN_PY}
        label="dry_run.py"
        output={DRY_RUN_OUT}
        className="mx4-code"
      />
      <p className="mx4-code-note">
        <Py>e = np.exp(logits - logits.max())</Py> subtracts the max before exponentiating, keeping
        the ratios stable.{" "}
        <Py>print(repr(cands[probs.argmax()]), "p =", round(float(probs.max()), 3))</Py> uses{" "}
        <Py>argmax</Py> to pick the top candidate and <Py>repr</Py> to make the leading space in{" "}
        <Py>{"' station'"}</Py> visible.
      </p>
      <p className="mx4-bridge">Next: send blame back down the stairs.</p>
    </div>
  );
}
