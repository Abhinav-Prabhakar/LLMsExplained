import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, MintTick } from "./parts";
import { STATIONS, fmtNum, fmtSigned, lossFromW, sigmoid, type StationId } from "./toy";
import "./book.css";

const round3 = (x: number) => Math.round(x * 1000) / 1000;
const STAGE_MS = 260;

const TAB_LABELS: Record<StationId, string> = {
  A: "A · w = −0.8",
  B: "B · w = 0",
  C: "C · w = 2",
};

const MIRA_PROMPT = "Mira tried w = 1. One tag has its sign upside down. Tap it.";
const MIRA_NUDGE_A = "A is fine: more chance for the right word means less loss, so p's slope is negative.";
const MIRA_NUDGE_C = "C is only the product of A and B. Find the link whose sign is wrong first.";
const MIRA_SOLVED_LINE =
  "Raising w raises p, so B is positive: +0.197. Then −1.368 × +0.197 = −0.269.";
const MIRA_REVEAL = "w = 1: p = 0.731, so the blame on w is −0.269 — still downhill to the right.";

interface StationCalc {
  id: StationId;
  w: number;
  wShort: string;
  p: number;
  loss: number;
  dLdp: number;
  dpdw: number;
  product: number;
}

function calcStation(id: StationId): StationCalc {
  const st = STATIONS.find((s) => s.id === id) ?? STATIONS[1];
  const p = sigmoid(st.w);
  const dLdp = round3(-1 / p);
  const dpdw = round3(p * (1 - p));
  return {
    id,
    w: st.w,
    wShort: st.w === 0 ? "0" : fmtNum(st.w, 1),
    p,
    loss: lossFromW(st.w),
    dLdp,
    dpdw,
    product: round3(dLdp * dpdw),
  };
}

export default function Ch3() {
  const reduced = usePrefersReducedMotion();
  const [stationId, setStationId] = useState<StationId>("B");
  const [passStage, setPassStage] = useState(0);
  const [passing, setPassing] = useState(false);
  const [live, setLive] = useState("Station B, w = 0. p 0.500. Local slopes −2.000 and +0.250.");

  const [miraSolved, setMiraSolved] = useState(false);
  const [miraNudge, setMiraNudge] = useState("");
  const [wiggleTag, setWiggleTag] = useState<"A" | "C" | null>(null);

  const timers = useRef<number[]>([]);
  const wiggleTimer = useRef<number | null>(null);

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearTimeout(t));
    timers.current = [];
  };

  useEffect(
    () => () => {
      clearTimers();
      if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    },
    []
  );

  const calc = calcStation(stationId);
  const passed = passStage === 3;

  const setStage = (stage: number) => {
    setPassStage(stage);
  };

  const chooseStation = (id: StationId) => {
    if (id === stationId) return;
    clearTimers();
    setPassing(false);
    setStage(0);
    setStationId(id);
    const c = calcStation(id);
    setLive(
      `Station ${id}, w = ${c.wShort}. p ${c.p.toFixed(3)}. Local slopes ${fmtSigned(c.dLdp, 3)} and ${fmtSigned(c.dpdw, 3)}.`
    );
  };

  const onTabKey = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const group = e.currentTarget.parentElement;
    if (!group) return;
    const buttons = Array.from(group.querySelectorAll<HTMLButtonElement>('[role="radio"]'));
    const idx = buttons.indexOf(e.currentTarget);
    if (idx < 0) return;
    const next = e.key === "ArrowRight" ? (idx + 1) % buttons.length : (idx - 1 + buttons.length) % buttons.length;
    buttons[next]?.focus();
  };

  const announcePassed = (c: StationCalc) => {
    setLive(`Blame back at w: ${fmtSigned(c.product, 3)}. Raise w to lower the loss.`);
  };

  const passItBack = () => {
    if (passing) return;
    clearTimers();
    const c = calcStation(stationId);
    if (reduced) {
      setPassing(false);
      setStage(3);
      announcePassed(c);
      return;
    }
    setPassing(true);
    setStage(0);
    timers.current = [
      window.setTimeout(() => {
        setStage(1);
      }, STAGE_MS),
      window.setTimeout(() => {
        setStage(2);
      }, STAGE_MS * 2),
      window.setTimeout(() => {
        setStage(3);
        setPassing(false);
        announcePassed(c);
      }, STAGE_MS * 3),
    ];
  };

  const tapMiraTag = (tag: "A" | "B" | "C") => {
    if (miraSolved) return;
    if (tag === "B") {
      setMiraSolved(true);
      setMiraNudge("");
      setWiggleTag(null);
      setLive(MIRA_SOLVED_LINE);
      return;
    }
    const msg = tag === "A" ? MIRA_NUDGE_A : MIRA_NUDGE_C;
    setMiraNudge(msg);
    setLive(msg);
    setWiggleTag(tag);
    if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    wiggleTimer.current = window.setTimeout(() => setWiggleTag(null), reduced ? 0 : 330);
  };

  const tabs = (key: string) => (
    <div className="b4-c3-tabs" role="radiogroup" aria-label="Station" key={key}>
      <span className="b4-c3-tabstrip" aria-hidden="true" />
      {STATIONS.map((s) => {
        const active = s.id === stationId;
        return (
          <button
            key={s.id}
            type="button"
            role="radio"
            aria-checked={active}
            tabIndex={active ? 0 : -1}
            className={`b4-c3-tab b4-hand${active ? " is-active" : ""}`}
            onClick={() => chooseStation(s.id)}
            onKeyDown={onTabKey}
          >
            <span className="b4-c3-knob" aria-hidden="true" />
            {TAB_LABELS[s.id]}
          </button>
        );
      })}
    </div>
  );

  const tagLoss = (extraClass = "") => (
    <div className={`b4-c3-tag b4-c3-tag-loss ${extraClass}`}>
      <span className="b4-c3-tagtext b4-hand">loss {calc.loss.toFixed(3)}</span>
      <span className="b4-c3-toohigh b4-hand">too high!</span>
    </div>
  );

  const tagP = (extraClass = "") => (
    <div className={`b4-c3-tag b4-c3-tag-p ${extraClass}`}>
      <span className="b4-c3-tagtext b4-hand">p(mat) {calc.p.toFixed(3)}</span>
      <span className="b4-c3-splitbar" aria-hidden="true">
        <span className="b4-c3-split-mat" style={{ width: `${calc.p * 100}%` }} />
        <span className="b4-c3-split-moon" style={{ width: `${(1 - calc.p) * 100}%` }} />
      </span>
    </div>
  );

  const tagW = (extraClass = "") => (
    <div className={`b4-c3-tag b4-c3-tag-w ${extraClass}`}>
      <span className="b4-c3-tagtext b4-hand">dial w {fmtNum(calc.w, 2)}</span>
      <span className="b4-c3-minispine b4-hand" aria-hidden="true">
        w
      </span>
    </div>
  );

  const card1 = (key: string) => (
    <div className={`b4-c3-card b4-c3-card1${passStage >= 1 ? " is-stamped" : ""}`} key={key}>
      <span className="b4-c3-cardpunches" aria-hidden="true" />
      <div className="b4-c3-cardhead b4-hand">
        local slope <span aria-hidden="true">→</span>
      </div>
      <div className="b4-c3-cardline b4-hand">
        p up 1 → loss down {fmtNum(Math.abs(calc.dLdp), 3)}
      </div>
      <div className="b4-c3-cardbig b4-hand">{fmtSigned(calc.dLdp, 3)}</div>
      <span className="b4-c3-xstamp b4-hand" aria-hidden="true">
        ×
      </span>
    </div>
  );

  const card2 = (key: string) => (
    <div className={`b4-c3-card b4-c3-card2${passStage >= 2 ? " is-stamped" : ""}`} key={key}>
      <span className="b4-c3-cardpunches" aria-hidden="true" />
      <div className="b4-c3-cardhead b4-hand">
        local slope <span aria-hidden="true">→</span>
      </div>
      <div className="b4-c3-cardline b4-hand">
        w up 1 → p up {fmtNum(Math.abs(calc.dpdw), 3)}
      </div>
      <div className="b4-c3-cardbig b4-hand">{fmtSigned(calc.dpdw, 3)}</div>
      <span className="b4-c3-xstamp b4-hand" aria-hidden="true">
        ×
      </span>
    </div>
  );

  const receipt = (key: string) => (
    <div className="b4-c3-receiptwrap" key={key}>
      <div className="b4-c3-receiptslot" aria-hidden="true" />
      {passed ? (
        <div className="b4-c3-receipt is-printed">
          <div className="b4-c3-receipttop b4-hand">blame on w</div>
          <div className="b4-c3-receiptmath b4-hand">
            1.000 × {fmtSigned(calc.dLdp, 3)} × {fmtSigned(calc.dpdw, 3)} ={" "}
            <strong>{fmtSigned(calc.product, 3)}</strong>
          </div>
          <div className="b4-c3-receiptnote b4-hand">nudge w up to lower loss</div>
        </div>
      ) : (
        <div className="b4-c3-receipt is-blank">
          <span className="b4-c3-receiptq b4-hand">?</span>
        </div>
      )}
      <span className="b4-c3-match b4-hand">
        match: slope from 4.2{passed ? ` (${fmtNum(sigmoid(calc.w) - 1, 2)})` : ""}
      </span>
    </div>
  );

  const crank = (key: string) => (
    <button
      key={key}
      type="button"
      className="b4-c3-crank"
      aria-busy={passing}
      aria-disabled={passing}
      onClick={passItBack}
    >
      <span className="b4-c3-crankhandle" aria-hidden="true" />
      <span className="b4-hand">Pass it back</span>
      <span className="b4-c3-crankturn b4-hand" aria-hidden="true">
        ↻
      </span>
    </button>
  );

  const miraCheck = (key: string) => (
    <section className="b4-c3-check" aria-label="Check yourself" key={key}>
      <p className="b4-c3-checkprompt">{MIRA_PROMPT}</p>
      <div className="b4-c3-miratags">
        <button
          type="button"
          className={`b4-c3-miratag b4-hand${wiggleTag === "A" ? " is-wiggle" : ""}`}
          aria-disabled={miraSolved}
          aria-label="Tag A: p up 1 gives loss down 1.368, negative 1.368."
          onClick={() => tapMiraTag("A")}
        >
          <span className="b4-c3-miraletter">A</span>
          <span className="b4-c3-mirabody">p ↑ 1 → loss ↓ 1.368</span>
          <span className="b4-c3-miranum">(−1.368)</span>
        </button>
        <button
          type="button"
          className={`b4-c3-miratag b4-hand${miraSolved ? " is-fixed" : ""}`}
          aria-disabled={miraSolved}
          aria-label={
            miraSolved
              ? "Tag B fixed: w up 1 gives p up 0.197, positive 0.197."
              : "Tag B: w up 1 gives p down 0.197, negative 0.197."
          }
          onClick={() => tapMiraTag("B")}
        >
          <span className="b4-c3-miraletter">B</span>
          <span className="b4-c3-mirabody">
            w ↑ 1 → p {miraSolved ? "↑" : "↓"} 0.197
          </span>
          <span className="b4-c3-miranum">{miraSolved ? "(+0.197)" : "(−0.197)"}</span>
          {miraSolved ? <MintTick className="b4-c3-miratick" /> : null}
        </button>
        <button
          type="button"
          className={`b4-c3-miratag b4-hand${wiggleTag === "C" ? " is-wiggle" : ""}`}
          aria-disabled={miraSolved}
          aria-label={miraSolved ? "Tag C: negative 1.368 times positive 0.197 equals negative 0.269." : "Tag C: blame on w is blank."}
          onClick={() => tapMiraTag("C")}
        >
          <span className="b4-c3-miraletter">C</span>
          {miraSolved ? (
            <span className="b4-c3-mirabody">−1.368 × +0.197 = −0.269</span>
          ) : (
            <span className="b4-c3-mirabody">blame on w = ?</span>
          )}
        </button>
      </div>
      {miraSolved ? (
        <p className="b4-c3-checkreveal">{MIRA_REVEAL}</p>
      ) : miraNudge ? (
        <p className="b4-c3-checknudge">{miraNudge}</p>
      ) : null}
    </section>
  );

  const blameslipNum = passStage === 0 ? "1.000" : passStage === 1 ? fmtSigned(calc.dLdp, 3) : fmtSigned(calc.product, 3);
  const slipNode = (
    <span className={`b4-c3-blameslip b4-hand is-stage-${passStage}`} aria-hidden="true">
      {blameslipNum}
    </span>
  );

  return (
    <div className="b4-root b4-ch3">
      <div className="b4-c3-vlayout">
        {tabs("v")}
        <p className="b4-c3-handline b4-hand">Follow the blame down.</p>
        <div className="b4-c3-chaingrid">
          <span className="b4-c3-vlabel b4-c3-vlabel-left" aria-hidden="true">
            <svg viewBox="0 0 16 34" focusable="false">
              <path d="M8 31 L8 5 M3 11 L8 5 L13 11" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="b4-c3-vtext b4-hand">computation</span>
          </span>
          <span className="b4-c3-vlabel b4-c3-vlabel-right" aria-hidden="true">
            <span className="b4-c3-vtext b4-hand">blame passes back</span>
            <svg viewBox="0 0 16 34" focusable="false">
              <path d="M8 3 L8 29 M3 23 L8 29 L13 23" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>

          <div className="b4-c3-stringlayer" aria-hidden="true">
            <span className="b4-c3-string" />
          </div>
          <div className="b4-c3-blameslip-layer" aria-hidden="true">
            {slipNode}
          </div>
          <span className="b4-c3-pulley b4-c3-pulley1" aria-hidden="true" />
          <span className="b4-c3-pulley b4-c3-pulley2" aria-hidden="true" />

          <div className="b4-c3-area-loss">{tagLoss()}</div>
          <div className="b4-c3-area-card1">{card1("v-card1")}</div>
          <div className="b4-c3-area-p">{tagP()}</div>
          <div className="b4-c3-area-card2">{card2("v-card2")}</div>
          <div className="b4-c3-area-w">{tagW()}</div>
          <div className="b4-c3-area-receipt">{receipt("v-receipt")}</div>
          <div className="b4-c3-area-crank">{crank("v-crank")}</div>
          <div className="b4-c3-area-check">{miraCheck("v-check")}</div>
        </div>
      </div>

      <div className="b4-c3-hlayout">
        {tabs("h")}
        <p className="b4-c3-handline b4-hand">Follow the blame down.</p>
        <div className="b4-c3-hchain">
          <span className="b4-c3-hstring" aria-hidden="true" />
          <span className="b4-c3-hpulley is-left" aria-hidden="true" />
          <span className="b4-c3-hpulley is-right" aria-hidden="true" />
          {tagW("b4-c3-htag")}
          {tagP("b4-c3-htag")}
          {tagLoss("b4-c3-htag")}
          <div className="b4-c3-hslip-layer" aria-hidden="true">
            {slipNode}
          </div>
        </div>
        <div className="b4-c3-harrows" aria-hidden="true">
          <span className="b4-c3-harrow-comp b4-hand">computation → w → p → loss</span>
          <span className="b4-c3-harrow-blame b4-hand">loss → p → w ← blame passes back</span>
        </div>
        <div className="b4-c3-hstack">
          {card1("h-card1")}
          {card2("h-card2")}
          {receipt("h-receipt")}
          {crank("h-crank")}
          {miraCheck("h-check")}
        </div>
      </div>

      <div className="b4-prose b4-c3-prose">
        <p>
          Each link has one small slope: nudge its input, see how its output moves. The loss link shrugs: raise p a
          little and I drop. The p link answers: raise w and I rise a little.
        </p>
        <p>
          Multiply the small slopes as blame walks backward: −2.000 × +0.250 = −0.500. That is exactly the hill's
          slope at w — the same −0.50 from the last page.
        </p>
        <Bridge>Now you know which way each dial should move. The next question is how far.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
