import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { Sketch } from "../../../components/Doodle";
import { roughLine } from "../../../lib/rough";
import { LLAMA3_8B, TINY, fmt } from "../../data";
import { Squiggle, Tick, fmt3, useRovingGroup } from "./parts";
import "./lesson.css";

const EMBED_CODE = `import numpy as np

rng = np.random.default_rng(0)
vocab, C = 256, 64
emb = rng.normal(0, 0.02, (vocab, C)).astype(np.float32)      # (vocab, C)
lm_head = rng.normal(0, 0.02, (vocab, C)).astype(np.float32)  # (vocab, C), separate

ids = np.array([[104, 100, 119, 113]])      # stand-in ids, (B=1, T=4)
x = emb[ids]                                # (1, 4, 64): one row per id
logits = x @ lm_head.T                      # (1, 4, 256): dot with lm_head rows

print(x.shape, logits.shape)
print(np.round(emb[104, :4], 3), np.round(lm_head[104, :4], 3))
print(emb.size + lm_head.size)`;

const EMBED_OUT = `(1, 4, 64) (1, 4, 256)
[0.006 0.006 0.003 0.036] [ 0.037 -0.03  -0.007  0.037]
32768`;

const TOKEN_KEYS = ["harbor", "dawn", "was", "quiet"] as const;
type TokenKey = (typeof TOKEN_KEYS)[number];

interface TicketRow {
  id: number;
  emb: readonly number[];
  lm: readonly number[];
}

const ROWS: Record<TokenKey, TicketRow> = {
  harbor: {
    id: 104,
    emb: [0.006, 0.006, 0.003, 0.036],
    lm: [0.037, -0.03, -0.007, 0.037],
  },
  dawn: {
    id: 100,
    emb: [-0.015, 0.014, -0.017, -0.022],
    lm: [0.021, 0.023, -0.032, -0.008],
  },
  was: {
    id: 119,
    emb: [0.008, 0.045, 0.003, 0.012],
    lm: [-0.015, 0.027, 0.013, -0.01],
  },
  quiet: {
    id: 113,
    emb: [0.007, 0.029, -0.009, 0.01],
    lm: [0.018, 0.011, 0.012, 0.041],
  },
};

const NUDGE_EMB = "Input rows come from emb. Logits need lm_head's table.";
const REVEAL =
  "lm_head: the separate (128,256,4,096) output table. In Tiny Llama, rmsnorm(x, g_f) @ lm_head.T turns (B, T, 64) into (B, T, 256) logits.";

const RAIL_IN_PATHS = roughLine(4, 7, 596, 7, {
  seed: "ll2-rail-in",
  stroke: "#9a7b3f",
  strokeWidth: 3.4,
  roughness: 1.7,
});
const RAIL_OUT_PATHS = roughLine(4, 7, 596, 7, {
  seed: "ll2-rail-out",
  stroke: "#9a7b3f",
  strokeWidth: 3.4,
  roughness: 1.7,
});
const STRING_PATHS = [
  ...roughLine(2, 32, 47, 37, { seed: "ll2-string", stroke: "#2f5d8c", strokeWidth: 2, roughness: 1.4 }),
  ...roughLine(73, 37, 118, 32, { seed: "ll2-string-right", stroke: "#2f5d8c", strokeWidth: 2, roughness: 1.4 }),
];

function untiedMessage(row: TicketRow, word: TokenKey): string {
  return `"${word}", id ${row.id}. In: emb row ${row.id}. Out: lm_head row ${row.id}, a separate table. 8B tables total ${fmt(
    LLAMA3_8B.emb + LLAMA3_8B.lmHead
  )}; the separate head adds ${fmt(LLAMA3_8B.untiedExtra)}.`;
}

function tiedMessage(row: TicketRow, word: TokenKey): string {
  return `Share rows on: "${word}", id ${row.id}. Out reuses emb row ${row.id}. One shared table of ${fmt(
    LLAMA3_8B.emb
  )}; 8B model total ${fmt(LLAMA3_8B.tiedParams)}.`;
}

const DEFAULT_MSG = untiedMessage(ROWS.harbor, "harbor");

export default function Ch2_0Ticket() {
  const [token, setToken] = useState<TokenKey>("harbor");
  const [shared, setShared] = useState(false);
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [hadMiss, setHadMiss] = useState(false);
  const [liveMsg, setLiveMsg] = useState(DEFAULT_MSG);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const solveByShow = useRef(false);

  const row = ROWS[token];
  const outRow = shared ? row.emb : row.lm;

  const tokenGroup = useRovingGroup<TokenKey>(TOKEN_KEYS, token, (next) => pickToken(next));

  function pickToken(next: TokenKey) {
    setToken(next);
    setLiveMsg(shared ? tiedMessage(ROWS[next], next) : untiedMessage(ROWS[next], next));
  }

  function pickShared(next: boolean) {
    setShared(next);
    setLiveMsg(next ? tiedMessage(row, token) : untiedMessage(row, token));
  }

  function pickStub(which: "emb" | "lm_head") {
    if (check === "solved") return;
    if (which === "lm_head") {
      setCheck("solved");
      setLiveMsg(REVEAL);
      return;
    }
    setHadMiss(true);
    setCheck("miss");
    setLiveMsg(NUDGE_EMB);
  }

  function showMe() {
    solveByShow.current = true;
    setCheck("solved");
    setLiveMsg(REVEAL);
  }

  useEffect(() => {
    if (check === "solved" && solveByShow.current) {
      solveByShow.current = false;
      statusRef.current?.focus();
    }
  }, [check]);

  const inValues = row.emb.map(fmt3).join(", ");
  const outValues = outRow.map(fmt3).join(", ");
  const statusClass = liveMsg === NUDGE_EMB ? " ll2-nudge" : liveMsg === REVEAL ? " ll2-reveal" : "";

  return (
    <div className="ll2-root ll2-ticket">
      <div className="ll2-prose">
        <h2 className="ll2-subhead">One id, two racks.</h2>
        <p>
          Each id pulls row <Py>emb[id]</Py> from the input rack: 4,096 numbers in Llama 3 8B, 64 in
          Tiny Llama. <Py>x = emb[ids]</Py> stacks those rows into <Py>(B, T, C)</Py>.
        </p>
        <p>
          At the other end, logits dot a row of <Py>lm_head</Py>. Llama 3 leaves the two racks
          untied: same shape on both, separate weights. The second table adds{" "}
          {fmt(LLAMA3_8B.untiedExtra)} parameters at 8B.
        </p>
      </div>

      <section className="ll2-stage" aria-label="Coat-check ticket rack">
        <div className="ll2-tabs-wrap">
          <div className="ll2-tabs" role="group" aria-label="Pick a token ticket">
            {TOKEN_KEYS.map((word) => (
              <button
                key={word}
                type="button"
                ref={tokenGroup.setRef(word)}
                tabIndex={tokenGroup.tabIndex(word)}
                aria-pressed={token === word}
                className={`ll2-tab${token === word ? " ll2-active" : ""}`}
                onClick={() => pickToken(word)}
                onKeyDown={tokenGroup.onKeyDown}
              >
                <span className="ll2-punch" aria-hidden="true" />
                <span className="ll2-tab-word">{word}</span>
                <span className="ll2-tab-id">{ROWS[word].id}</span>
              </button>
            ))}
          </div>
          <p className="ll2-standin">stand-in ids (first-letter codes); real Llama 3 ids differ</p>
        </div>

        <div
          className="ll2-rack-art"
          role="img"
          aria-label="Coat-check rack: two rails of 128,256 tickets, in for emb and out for lm_head"
        >
          <div className="ll2-rail">
            <div className="ll2-rail-head">
              <span className="ll2-rail-label ll2-rail-label-in">
                IN · emb · {fmt(LLAMA3_8B.vocab)} tickets
              </span>
              <svg className="ll2-arrow-dash ll2-arrow-blue" viewBox="0 0 34 16" aria-hidden="true" focusable="false">
                <path d="M2 8 C 10 8, 18 9, 29 8" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeDasharray="4 3" strokeLinecap="round" />
                <path d="M24 3.5 30 8 24 12.5" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="ll2-equation">x = emb[ids]</span>
            </div>
            <div className="ll2-rod">
              <svg className="ll2-rod-svg" viewBox="0 0 600 14" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <Sketch paths={RAIL_IN_PATHS} />
              </svg>
              <div className="ll2-stub-fan" aria-hidden="true">
                <span className="ll2-stub ll2-stub-prev2">… {row.id - 2}</span>
                <span className="ll2-stub ll2-stub-active">
                  [<strong>{row.id}</strong>]
                </span>
                <span className="ll2-stub ll2-stub-next1">{row.id + 1}</span>
                <span className="ll2-stub ll2-stub-next2">{row.id + 2} …</span>
                <span className="ll2-stub ll2-stub-tail">… {fmt(LLAMA3_8B.vocab - 1)}</span>
              </div>
              <span className="ll2-tail-mini" aria-hidden="true">
                … {fmt(LLAMA3_8B.vocab - 1)}
              </span>
            </div>
          </div>

          <div className="ll2-rail">
            <div className="ll2-rail-head">
              <span className="ll2-rail-label ll2-rail-label-out">
                OUT · lm_head · {fmt(LLAMA3_8B.vocab)} tickets
              </span>
              <svg className="ll2-arrow-dash ll2-arrow-red" viewBox="0 0 34 16" aria-hidden="true" focusable="false">
                <path d="M2 8 C 10 8, 18 9, 29 8" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeDasharray="4 3" strokeLinecap="round" />
                <path d="M24 3.5 30 8 24 12.5" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <div className="ll2-rod">
              <svg className="ll2-rod-svg" viewBox="0 0 600 14" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <Sketch paths={RAIL_OUT_PATHS} />
              </svg>
              <div className="ll2-stub-fan" aria-hidden="true">
                <span className="ll2-stub ll2-stub-prev2">… {row.id - 2}</span>
                <span className="ll2-stub ll2-stub-active">
                  [<strong>{row.id}</strong>]
                </span>
                <span className="ll2-stub ll2-stub-next1">{row.id + 1}</span>
                <span className="ll2-stub ll2-stub-next2">{row.id + 2} …</span>
                <span className="ll2-stub ll2-stub-tail">… {fmt(LLAMA3_8B.vocab - 1)}</span>
              </div>
              <span className="ll2-tail-mini" aria-hidden="true">
                … {fmt(LLAMA3_8B.vocab - 1)}
              </span>
            </div>
          </div>
        </div>

        <div className="ll2-tickets-row">
          <div
            key={`in-${token}`}
            className="ll2-ticket-card ll2-ticket-in"
            role="group"
            aria-label={`IN ticket: emb row ${row.id}, first four numbers ${inValues}`}
          >
            <span className="ll2-hook" aria-hidden="true" />
            <p className="ll2-ticket-title">ticket {row.id} · row emb[{row.id}]</p>
            <p className="ll2-ticket-sub">{TINY.dModel} numbers · first 4 shown</p>
            <div className="ll2-preview" aria-hidden="true">
              {row.emb.map((v, i) => (
                <span key={i} className="ll2-preview-num">
                  {fmt3(v)}
                </span>
              ))}
            </div>
          </div>

          <div className="ll2-between">
            {shared && (
              <svg className="ll2-bow" viewBox="0 0 120 56" aria-hidden="true" focusable="false">
                <Sketch paths={STRING_PATHS} />
                <path
                  d="M60 32 C 48 14, 32 14, 34 28 C 35 39, 51 39, 60 32 C 69 25, 85 25, 86 36 C 86 50, 70 50, 60 32 Z"
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <circle cx="60" cy="32" r="3.2" fill="#2f5d8c" />
              </svg>
            )}
            <MarginNote tone={shared ? "blue" : "pencil"} className="ll2-between-note">
              {shared ? "one table, pulled twice" : "same shape, different weights"}
            </MarginNote>
          </div>

          <div
            key={`out-${token}`}
            className="ll2-ticket-card ll2-ticket-out"
            role="group"
            aria-label={
              shared
                ? `OUT ticket: lm_head row ${row.id} reuses emb row ${row.id}, first four numbers ${outValues}`
                : `OUT ticket: lm_head row ${row.id}, first four numbers ${outValues}`
            }
          >
            <span className="ll2-hook" aria-hidden="true" />
            <p className="ll2-ticket-title">ticket {row.id} · row lm_head[{row.id}]</p>
            <p className="ll2-ticket-sub">{TINY.dModel} numbers · first 4 shown</p>
            <div className="ll2-preview" aria-hidden="true">
              {outRow.map((v, i) => (
                <span key={i} className="ll2-preview-num">
                  {fmt3(v)}
                </span>
              ))}
            </div>
            <span className={`ll2-out-stamp${shared ? " ll2-tied" : ""}`}>
              {shared ? "tied · reuses emb" : "separate table"}
            </span>
          </div>
        </div>

        <div className="ll2-switch-row">
          <div className="ll2-share-toggle">
            <span className="ll2-share-label">Share rows?</span>
            <Toggle
              id="ll2-share"
              label="Share rows?"
              checked={shared}
              onChange={pickShared}
              offText="off · untied"
              onText="on · tied"
            />
          </div>
          <p className="ll2-bridge">Flip Share rows? to see the bill for tying them.</p>
        </div>

        <div className="ll2-ledger">
          <svg className="ll2-ledger-arrow" viewBox="0 0 42 26" aria-hidden="true" focusable="false">
            <path d="M4 4 C 16 4, 30 12, 36 22" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeDasharray="4 3" strokeLinecap="round" />
            <path d="M29 19 37 23 35 14" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div className="ll2-ledger-lines">
            {shared ? (
              <>
                <p>8B: one shared table of {fmt(LLAMA3_8B.emb)} (emb = lm_head)</p>
                <p>
                  head adds 0 · model total {fmt(LLAMA3_8B.tiedParams)} · saves {fmt(LLAMA3_8B.untiedExtra)}
                </p>
                <p>
                  Tiny: one shared table of {fmt(TINY.emb)} · model total {fmt(TINY.params - TINY.emb)} · saves{" "}
                  {fmt(TINY.emb)}
                </p>
              </>
            ) : (
              <>
                <p>
                  8B: emb <span className="ll2-underline">{fmt(LLAMA3_8B.emb)}</span> +{" "}
                  <span className="ll2-lmterm">lm_head</span> {fmt(LLAMA3_8B.lmHead)} ={" "}
                  {fmt(LLAMA3_8B.emb + LLAMA3_8B.lmHead)}
                </p>
                <p>
                  separate head adds {fmt(LLAMA3_8B.untiedExtra)} · model total {fmt(LLAMA3_8B.params)}
                </p>
                <p>
                  Tiny: {fmt(TINY.emb)} + {fmt(TINY.lmHead)} = {fmt(TINY.emb + TINY.lmHead)}
                </p>
              </>
            )}
          </div>
          <span className="ll2-tape" aria-hidden="true">
            real Llama 3: untied
          </span>
          <p className="ll2-footer-stamp">illustrative values, real untied head</p>
        </div>

        <section className="ll2-check" aria-label="Check yourself">
          <p className="ll2-check-prompt">
            Final logits are rmsnorm(x, g_f) @ ___.T. Tap the row the dot product uses.
          </p>
          <div className="ll2-stubs" role="group" aria-label="Ticket stubs">
            <button
              type="button"
              className={`ll2-stub-btn ll2-stub-emb${check === "miss" ? " ll2-miss" : ""}`}
              aria-describedby="ll2-t0-status"
              onClick={() => pickStub("emb")}
            >
              <span>emb row</span>
              {check === "miss" && <Squiggle className="ll2-stub-squiggle" />}
            </button>
            <button
              type="button"
              className={`ll2-stub-btn ll2-stub-lm${check === "solved" ? " ll2-solved" : ""}`}
              aria-describedby="ll2-t0-status"
              onClick={() => pickStub("lm_head")}
            >
              <span>lm_head row</span>
              {check === "solved" && (
                <span className="ll2-stamped">
                  <Tick />
                  stamped
                </span>
              )}
            </button>
          </div>
          {hadMiss && check !== "solved" && (
            <button type="button" className="ll2-showme" onClick={showMe}>
              Show me
            </button>
          )}
          <p
            id="ll2-t0-status"
            role="status"
            aria-live="polite"
            ref={statusRef}
            tabIndex={-1}
            className={`ll2-status${statusClass}`}
          >
            {liveMsg}
          </p>
        </section>
      </section>

      <section className="ll2-code" aria-label="Python: embedding lookup">
        <CodeBlock label="llama3/embed.py" code={EMBED_CODE} output={EMBED_OUT} highlightLines={[9, 10]} />
        <div className="ll2-shapes">
          <ShapeTag tone="blue">x (1, 4, 64)</ShapeTag>
          <ShapeTag tone="red">logits (1, 4, 256)</ShapeTag>
          <ShapeTag>emb (256, 64)</ShapeTag>
          <ShapeTag>lm_head (256, 64)</ShapeTag>
        </div>
        <ul className="ll2-points">
          <li>
            <Py>x = emb[ids]</Py> — each token id copies its <Py>(C,)</Py> row into <Py>x</Py>, giving{" "}
            <Py>(1, 4, 64)</Py>.
          </li>
          <li>
            <Py>logits = x @ lm_head.T</Py> — the transpose dot-products each input row with{" "}
            <Py>lm_head</Py>&apos;s <Py>(vocab,)</Py> columns; <Py>emb</Py> and <Py>lm_head</Py> are two
            separate arrays despite the same <Py>(256, 64)</Py> shape, so{" "}
            <Py>emb.size + lm_head.size = 32768</Py>; row 104 reads{" "}
            <Py>[0.006, 0.006, 0.003, 0.036]</Py> on the way in and{" "}
            <Py>[0.037, -0.030, -0.007, 0.037]</Py> on the way out.
          </li>
        </ul>
      </section>
    </div>
  );
}
