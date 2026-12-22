import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { KV, QWEN25_7B, TINY, fmt } from "../../data";
import { Live, Tick, fmtCache, fmtPerToken, kvCache, useSay } from "./parts";
import "./lesson.css";

const PY_KV_CACHE = `L, n_kv, hd, ctx = 28, 4, 128, 131_072
per_token = 2 * L * n_kv * hd * 2                  # K and V, bf16: 2 bytes
print("per token:", per_token, "B =", per_token // 1024, "KiB")
print("at 8,192:", per_token * 8192 // 1024**2, "MiB")
print("at 131,072:", round(per_token * ctx / 1024**3, 1), "GiB")
print("if full MHA (28 KV heads):", round(per_token * ctx * 7 / 1024**3), "GiB at 131,072")`;

const OUT_KV_CACHE = `per token: 57344 B = 56 KiB
at 8,192: 448 MiB
at 131,072: 7.0 GiB
if full MHA (28 KV heads): 49 GiB at 131,072`;

const LAYERS = QWEN25_7B.layers;
const HEADDIM = QWEN25_7B.headDim;
const BLOCK = QWEN25_7B.block;
const CTX_STOPS = [0, 8192, 131072] as const;
const CHECK_PER = [28, 56, 112, 392] as const;
const CHECK_TOT = [3.5, 7.0, 14.0, 49.0] as const;

const CHECK_PROMPT =
  "For Qwen2.5-7B at 131,072 tokens in bf16, set the two flip-counters: KiB per token and total cache.";
const REVEAL =
  "2 × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 57,344 B = 56 KiB per token; × 131,072 tokens = 7.0 GiB. Full MHA at 28 KV heads would need 49 GiB.";

const NUDGES = [
  "56 KiB per token is right. Spread it over 131,072 tokens: 56 KiB × 131,072 = 7.0 GiB.",
  "7.0 GiB is right. Divide by 131,072 tokens: 7.0 GiB over 131,072 is 56 KiB per token.",
  "28 KiB per token is one cart — K alone or V alone. Both carts count: 28 + 28 = 56 KiB per token.",
  "3.5 GiB is one cart's share at 131,072 tokens. Both carts double it to 7.0 GiB.",
  "392 KiB per token and 49.0 GiB are full MHA with 28 KV heads. 7B shares 4 KV heads (group 7): 56 KiB and 7.0 GiB.",
  "112 KiB per token and 14.0 GiB count 4 bytes per number, fp32. Qwen2.5-7B ships bf16 at 2 bytes, so halve it.",
  "Per token: 2 (K and V) × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 56 KiB; at 131,072 tokens that is 7.0 GiB.",
];

function checkNudge(per: number, total: number): string {
  if (per === 56 && total !== 7.0) return NUDGES[0];
  if (total === 7.0 && per !== 56) return NUDGES[1];
  if (per === 28) return NUDGES[2];
  if (total === 3.5) return NUDGES[3];
  if (per === 392 || total === 49.0) return NUDGES[4];
  if (per === 112 || total === 14.0) return NUDGES[5];
  return NUDGES[6];
}

function sceneLine(tokens: number, kvHeads: number): string {
  const { perToken, total } = kvCache(LAYERS, kvHeads, HEADDIM, tokens, 2);
  return `7B, bf16, ${fmt(tokens)} tokens, ${kvHeads} KV heads: ${fmtPerToken(perToken)} per token, ${fmtCache(total)} total.`;
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

const SLAT_YS = Array.from({ length: LAYERS }, (_, i) => 140 - i * 3.15);

function CartSvg({ kvHeads }: { kvHeads: number }) {
  return (
    <svg className="qw6-11-cart-svg" viewBox="0 0 190 208" aria-hidden="true" focusable="false">
      <ellipse cx="98" cy="198" rx="82" ry="7" fill="#6e675e" opacity="0.16" />

      {/* handle + hooked paper lantern */}
      <path d="M156 160 L181 126" fill="none" stroke="#8a6a2a" strokeWidth="4.5" strokeLinecap="round" />
      <path d="M181 126 q2 7 -5 9" fill="none" stroke="#6e675e" strokeWidth="1.3" />
      <line x1="176" y1="135" x2="176" y2="142" stroke="#6e675e" strokeWidth="1.2" />
      <ellipse cx="176" cy="152" rx="7.5" ry="9.5" fill="#f7d77e" stroke="#23201c" strokeWidth="1.4" />
      <path d="M172 152 V161 M176 151 V162 M180 152 V161" fill="none" stroke="#b0883a" strokeWidth="0.9" />
      <rect x="172" y="142" width="8" height="2.6" fill="#3a2e22" />
      <rect x="172.8" y="161" width="6.4" height="2.4" fill="#3a2e22" />
      <circle cx="176" cy="152" r="16" fill="#f6d64a" opacity="0.18" />

      {/* bamboo posts */}
      <path d="M31 56 C30 96, 32 132, 30 164" fill="none" stroke="#8a6a2a" strokeWidth="4.5" strokeLinecap="round" />
      <path d="M159 56 C160 96, 158 132, 160 164" fill="none" stroke="#8a6a2a" strokeWidth="4.5" strokeLinecap="round" />
      {[74, 100, 126, 150].map((y) => (
        <g key={`joint-${y}`} stroke="#6b5326" strokeWidth="0.9">
          <line x1="27" y1={y} x2="35" y2={y} />
          <line x1="155" y1={y} x2="163" y2={y} />
        </g>
      ))}

      {/* bundle ends */}
      {kvHeads === 4
        ? [56, 80, 104, 128].map((x) => (
            <g key={`knot-${x}`}>
              <circle cx={x} cy="42" r="6.4" fill="#f7d77e" stroke="#23201c" strokeWidth="1.4" />
              <path d={`M${x - 6} 42 q6 -5 12 0 M${x - 6} 42 q6 5 12 0`} fill="none" stroke="#8a6a2a" strokeWidth="0.9" />
            </g>
          ))
        : Array.from({ length: kvHeads }, (_, i) => (
            <circle
              key={`bundle-dot-${i}`}
              cx={44 + (i % 14) * 7.8}
              cy={i < 14 ? 34 : 41}
              r="2.5"
              fill="#f7d77e"
              stroke="#23201c"
              strokeWidth="0.9"
            />
          ))}
      <line x1="48" y1="48" x2="146" y2="48" stroke="#8a6a2a" strokeWidth="2" strokeLinecap="round" />

      {/* 28 flat crates */}
      {SLAT_YS.map((y, i) => (
        <rect
          key={`slat-${i}`}
          x="42"
          y={y - 2.7}
          width="104"
          height="2.7"
          fill={i % 2 === 0 ? "#d9b37a" : "#e7cfa3"}
          stroke="#8a6a2a"
          strokeWidth="0.5"
        />
      ))}

      {/* wooden brace across the stack */}
      <rect x="86" y="46" width="14" height="98" rx="1.5" fill="#b0814c" stroke="#23201c" strokeWidth="1.2" />
      {[56, 72, 88, 104, 120, 136].map((y) => (
        <circle key={`nail-${y}`} cx="93" cy={y} r="1.5" fill="#4a3a22" />
      ))}

      {/* bed plank */}
      <path d="M22 163 C70 161, 130 164, 168 162" fill="none" stroke="#8a6a2a" strokeWidth="5.5" strokeLinecap="round" />
      <path d="M30 164 L30 176 M160 164 L160 176" fill="none" stroke="#8a6a2a" strokeWidth="3.2" strokeLinecap="round" />

      {/* two spoked wheels */}
      {[58, 134].map((cx) => (
        <g key={`wheel-${cx}`}>
          <circle cx={cx} cy="182" r="17" fill="#fbf7ee" stroke="#23201c" strokeWidth="3" />
          <circle cx={cx} cy="182" r="11" fill="none" stroke="#6e675e" strokeWidth="1" />
          {[0, 1, 2, 3, 4, 5].map((k) => {
            const a = (Math.PI * k) / 6;
            return (
              <line
                key={k}
                x1={cx - 15 * Math.cos(a)}
                y1={182 - 15 * Math.sin(a)}
                x2={cx + 15 * Math.cos(a)}
                y2={182 + 15 * Math.sin(a)}
                stroke="#23201c"
                strokeWidth="1.1"
              />
            );
          })}
          <circle cx={cx} cy="182" r="4" fill="#c9a24b" stroke="#23201c" strokeWidth="1" />
        </g>
      ))}
    </svg>
  );
}

function Cart({
  side,
  kvHeads,
  pct,
  isK,
}: {
  side: "K" | "V";
  kvHeads: number;
  pct: number;
  isK: boolean;
}) {
  const perCart = kvCache(LAYERS, kvHeads, HEADDIM, 1, 2).perToken / 2;
  const perCartLabel = fmtPerToken(perCart);
  return (
    <div className="qw6-11-cart">
      <div className="qw6-11-gauge" aria-hidden="true">
        <span className="qw6-11-gauge-fill" style={{ height: `${pct}%` }} />
      </div>
      <div className="qw6-11-cart-in">
        <div className="qw6-11-cart-art">
          <CartSvg kvHeads={kvHeads} />
          <span className="qw6-11-kvtag">{side}</span>
          {isK && <span className="qw6-11-slip">K and V only · no scores</span>}
          <span className="qw6-11-brace-note">28 layers</span>
          {isK && <span className="qw6-11-ctag">one crate = one layer</span>}
          {!isK && (
            <>
              <span className="qw6-11-bnote">
                {kvHeads} bundles = {kvHeads} KV heads
              </span>
              <span className="qw6-11-btag">one bundle = 256 B/token</span>
            </>
          )}
          <div className="qw6-11-mini" aria-hidden="true">
            <span className="qw6-11-mini-title">{side} cart</span>
            <span className="qw6-11-mini-stack" />
            <span className="qw6-11-mini-text">
              {LAYERS} crates × {kvHeads} bundles
            </span>
          </div>
        </div>
        <span className="qw6-11-stacktext">
          {LAYERS} crates · {kvHeads} bundles
        </span>
        <span className="qw6-11-foot">
          {side} cart {perCartLabel}/token
        </span>
      </div>
    </div>
  );
}

export default function Ch6_1KvCache() {
  const [tokens, setTokens] = useState<number>(BLOCK);
  const [kvHeads, setKvHeads] = useState(4);
  const [msg, say] = useSay(sceneLine(BLOCK, 4));
  const [perIdx, setPerIdx] = useState(0);
  const [totalIdx, setTotalIdx] = useState(0);
  const [touched, setTouched] = useState(false);
  const [solved, setSolved] = useState(false);
  const [nudge, setNudge] = useState<string | null>(null);
  const [missKey, setMissKey] = useState(0);

  const { perToken, total } = kvCache(LAYERS, kvHeads, HEADDIM, tokens, 2);
  const perTokenLabel = fmtPerToken(perToken);
  const totalLabel = fmtCache(total);
  const perCartLabel = fmtPerToken(perToken / 2);
  const pct = clamp((tokens / BLOCK) * 100, 0, 100);
  const at8k = fmtCache(kvCache(LAYERS, kvHeads, HEADDIM, 8192, 2).total);

  const changeCtx = (v: number) => {
    const t = clamp(Math.round(v), 0, BLOCK);
    setTokens(t);
    say(sceneLine(t, kvHeads));
  };
  const changeHeads = (h: 4 | 28) => {
    setKvHeads(h);
    say(sceneLine(tokens, h));
  };
  const reset = () => {
    setTokens(BLOCK);
    setKvHeads(4);
    say(sceneLine(BLOCK, 4));
  };

  const stepCheck = (which: "per" | "total", dir: -1 | 1) => {
    const np = which === "per" ? clamp(perIdx + dir, 0, CHECK_PER.length - 1) : perIdx;
    const nt = which === "total" ? clamp(totalIdx + dir, 0, CHECK_TOT.length - 1) : totalIdx;
    if (np === perIdx && nt === totalIdx) return;
    setPerIdx(np);
    setTotalIdx(nt);
    setTouched(true);
    const per = CHECK_PER[np];
    const tot = CHECK_TOT[nt];
    const hit = np === 1 && nt === 1;
    const head = `KiB per token ${per}, total ${tot.toFixed(1)} GiB.`;
    if (hit) {
      setSolved(true);
      setNudge(null);
      say(`${head} ${REVEAL}`);
    } else if (solved) {
      say(head);
    } else {
      const n = checkNudge(per, tot);
      setNudge(n);
      setMissKey((k) => k + 1);
      say(`${head} ${n}`);
    }
  };

  return (
    <div className="qw6-ch qw6-11">
      <p className="qw6-handline">Two carts, one cached token.</p>

      <div className="qw6-11-top">
        {/* carts + gauges */}
        <div className="qw6-11-carts">
          <div className="qw6-11-cartnotes">
            <MarginNote tone="pencil" className="qw6-11-heldnote">
              tokens held
            </MarginNote>
          </div>
          <div className="qw6-11-cartrow">
            <Cart side="K" kvHeads={kvHeads} pct={pct} isK />
            <Cart side="V" kvHeads={kvHeads} pct={pct} isK={false} />
          </div>
        </div>

        {/* brass tally counter */}
        <div className="qw6-11-tally">
          <div className="qw6-11-counter">
            <div className="qw6-11-window">
              <span className="qw6-11-wlabel">per token</span>
              <output className="qw6-11-wval" key={`per-${perTokenLabel}`}>
                {perTokenLabel}
              </output>
            </div>
            <div className={`qw6-11-window qw6-11-window-total${kvHeads === 4 ? " is-boxed" : ""}`}>
              <span className="qw6-11-wlabel">total at {fmt(tokens)} tokens</span>
              <output className="qw6-11-wval" key={`tot-${totalLabel}`}>
                {totalLabel}
              </output>
            </div>
            <p className="qw6-11-sumline">
              K {perCartLabel} + V {perCartLabel} = {perTokenLabel}
            </p>
            {kvHeads === 28 && <p className="qw6-11-cfnote">28 heads → 49.0 GiB</p>}
            <p className="qw6-11-bf16">bf16 · 2 bytes per number</p>
          </div>
        </div>

        {/* yellow context tape */}
        <div className="qw6-11-tape">
          <div className="qw6-11-tapebar" aria-hidden="true">
            <span className="qw6-11-tapebg" />
            <span className="qw6-11-tapedash" style={{ left: `${(8192 / BLOCK) * 100}%` }}>
              {at8k}
            </span>
            {CTX_STOPS.map((v) => (
              <span key={v} className="qw6-11-tapetick" style={{ left: `${(v / BLOCK) * 100}%` }}>
                <span className="qw6-11-tapeticklabel">{fmt(v)}</span>
              </span>
            ))}
            <span className="qw6-11-holdbracket" style={{ width: `${pct}%` }} />
            <span
              className="qw6-11-holdlabel"
              style={{ left: `clamp(44px, ${pct}%, calc(100% - 44px))` }}
            >
              {fmt(tokens)} tokens
            </span>
            <span className="qw6-11-carriage" style={{ left: `${pct}%` }} />
          </div>
          <div className="qw6-11-tapestrip">
            <span>0 · 8,192 · 131,072 tokens</span>
            <span>
              at 8,192 → {at8k} · held {fmt(tokens)} tokens
            </span>
          </div>
          <p className="qw6-11-tinynote">
            Tiny fp32: {KV.tinyBytesPerToken} B/token · {KV.tinyKib64} KiB at {TINY.block}
          </p>
        </div>

        {/* controls */}
        <div className="qw6-11-controls">
          <div className="qw6-11-ctl qw6-11-ctl-ctx">
            <Slider
              id="qw6-11-ctx"
              label="Context"
              min={0}
              max={BLOCK}
              step={1}
              value={tokens}
              onChange={changeCtx}
              minLabel="0"
              maxLabel="131,072"
              valueText={`${fmt(tokens)} tokens`}
            />
            <div className="qw6-11-chips">
              {CTX_STOPS.map((v) => (
                <button
                  key={v}
                  type="button"
                  className="qw6-11-chip"
                  aria-pressed={tokens === v}
                  onClick={() => changeCtx(v)}
                >
                  {fmt(v)}
                </button>
              ))}
            </div>
          </div>

          <div className="qw6-11-ctl qw6-11-ctl-kv">
            <span className="qw6-11-klabel">KV heads</span>
            <div className="qw6-11-kvrow">
              <div className="qw6-11-kvstepper">
                <button
                  type="button"
                  className="qw6-stepbtn"
                  aria-label="Fewer KV heads"
                  disabled={kvHeads <= 4}
                  onClick={() => changeHeads(4)}
                >
                  −
                </button>
                <span className="qw6-11-kvval">{kvHeads}</span>
                <button
                  type="button"
                  className="qw6-stepbtn"
                  aria-label="More KV heads"
                  disabled={kvHeads >= 28}
                  onClick={() => changeHeads(28)}
                >
                  +
                </button>
              </div>
              <MarginNote tone="pencil" className="qw6-11-kvnote">
                4 grouped · 28 full MHA
              </MarginNote>
            </div>
          </div>

          <div className="qw6-11-ctl qw6-11-ctl-reset">
            <button type="button" className="qw6-11-reset" onClick={reset}>
              Reset
            </button>
          </div>
        </div>

        {/* check strip */}
        <div className="qw6-11-check">
          <p className="qw6-11-prompt">{CHECK_PROMPT}</p>
          <div className="qw6-11-flips">
            <div className="qw6-11-flip">
              <button
                type="button"
                className="qw6-11-flipbtn"
                aria-label="Fewer KiB per token"
                disabled={perIdx === 0}
                onClick={() => stepCheck("per", -1)}
              >
                −
              </button>
              <div className="qw6-11-flipwin">
                <output className="qw6-11-flipnum" key={`fp-${perIdx}`}>
                  {CHECK_PER[perIdx]}
                </output>
                <span className="qw6-11-flipunit">KiB / token</span>
              </div>
              <button
                type="button"
                className="qw6-11-flipbtn"
                aria-label="More KiB per token"
                disabled={perIdx === CHECK_PER.length - 1}
                onClick={() => stepCheck("per", 1)}
              >
                +
              </button>
            </div>
            <div className="qw6-11-flip">
              <button
                type="button"
                className="qw6-11-flipbtn"
                aria-label="Smaller total cache"
                disabled={totalIdx === 0}
                onClick={() => stepCheck("total", -1)}
              >
                −
              </button>
              <div className="qw6-11-flipwin">
                <output className="qw6-11-flipnum" key={`ft-${totalIdx}`}>
                  {CHECK_TOT[totalIdx].toFixed(1)}
                </output>
                <span className="qw6-11-flipunit">total · GiB</span>
              </div>
              <button
                type="button"
                className="qw6-11-flipbtn"
                aria-label="Larger total cache"
                disabled={totalIdx === CHECK_TOT.length - 1}
                onClick={() => stepCheck("total", 1)}
              >
                +
              </button>
            </div>
          </div>

          <div className="qw6-11-feedback" key={`${nudge ?? "clear"}-${missKey}`}>
            {solved && (
              <div className="qw6-11-reveal">
                <Tick className="qw6-11-reveal-tick" />
                <p>{REVEAL}</p>
              </div>
            )}
            {!solved && touched && nudge && <p className="qw6-11-nudge">{nudge}</p>}
          </div>
        </div>
      </div>

      <Live msg={msg} />

      <div className="qw6-prose">
        <p className="qw6-para">
          Generating one token at a time reuses every earlier key and value, so generation stores them. Each
          layer stacks one crate of 4 KV-head bundles on the K cart and one on the V cart; 28 layers, 28
          crates. One token costs <Py>2 × 28 × 4 × 128 × 2 = 57,344 B</Py>, or 56 KiB. That is 448 MiB at
          8,192 tokens and 7.0 GiB at 131,072. Full multi-head attention with 28 KV heads needs 49 GiB.
        </p>
      </div>

      <div className="qw6-code-wrap">
        <CodeBlock label="6.0_kv_cache.py" code={PY_KV_CACHE} output={OUT_KV_CACHE} />
      </div>
    </div>
  );
}
