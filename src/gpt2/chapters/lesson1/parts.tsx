// Local visual pieces for Lesson 1.1 (the BPE merge press).

export function Sym({
  sym,
  isNew = false,
  delay = 0,
}: {
  sym: string;
  isNew?: boolean;
  delay?: number;
}) {
  const isSpace = sym === "␣";
  const isBead = sym.length === 1;
  const cls = `${isBead ? "l1-bead" : "l1-charm"}${isSpace ? " l1-bead-space" : ""}${
    isNew ? " is-new" : ""
  }`;
  return (
    <span className={cls} style={isNew ? { animationDelay: `${delay}ms` } : undefined}>
      {sym}
    </span>
  );
}

export function BeadString({
  symbols,
  added = null,
  stepKey = 0,
  col = 0,
}: {
  symbols: string[];
  added?: string | null;
  stepKey?: number;
  col?: number;
}) {
  return (
    <span className="l1-string">
      <span className="l1-wire" aria-hidden="true" />
      {symbols.map((sym, i) => (
        <Sym
          key={`${stepKey}-${i}-${sym}`}
          sym={sym}
          isNew={added !== null && sym === added}
          delay={col * 60 + i * 15}
        />
      ))}
    </span>
  );
}

export function TallyMarks({ n }: { n: number }) {
  const groups = Math.floor(n / 5);
  const rem = n % 5;
  const width = groups * 20 + rem * 4 + 2;
  const lines: { x1: number; y1: number; x2: number; y2: number; k: string }[] = [];
  for (let g = 0; g < groups; g++) {
    const ox = g * 20 + 2;
    for (let s = 0; s < 4; s++) {
      lines.push({ x1: ox + s * 4, y1: 2, x2: ox + s * 4, y2: 15, k: `g${g}s${s}` });
    }
    lines.push({ x1: ox - 1, y1: 13, x2: ox + 14, y2: 3, k: `g${g}d` });
  }
  for (let s = 0; s < rem; s++) {
    const x = groups * 20 + 2 + s * 4;
    lines.push({ x1: x, y1: 2, x2: x, y2: 15, k: `r${s}` });
  }
  return (
    <svg
      className="l1-tallymarks"
      width={width}
      height="17"
      viewBox={`0 0 ${width} 17`}
      aria-hidden="true"
      focusable="false"
    >
      {lines.map((l) => (
        <line
          key={l.k}
          x1={l.x1}
          y1={l.y1}
          x2={l.x2}
          y2={l.y2}
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
        />
      ))}
    </svg>
  );
}

export function PressArm({ pulse, kind }: { pulse: number; kind: "down" | "shake" }) {
  return (
    <svg
      key={pulse}
      className={`l1-press-arm${pulse > 0 ? (kind === "down" ? " is-down" : " is-shake") : ""}`}
      viewBox="0 0 136 124"
      aria-hidden="true"
      focusable="false"
    >
      <rect x="92" y="40" width="14" height="68" rx="4" fill="#B98A3C" stroke="#23201C" strokeWidth="2" />
      <line x1="99" y1="54" x2="99" y2="102" stroke="rgba(35,32,28,.25)" strokeWidth="1.4" />
      <rect x="72" y="104" width="54" height="12" rx="4" fill="#C9A24B" stroke="#23201C" strokeWidth="2" />
      <g className="l1-arm-swing" style={{ transformOrigin: "99px 46px" }}>
        <path d="M 99 46 L 46 25" fill="none" stroke="#23201C" strokeWidth="13" strokeLinecap="round" />
        <path d="M 99 46 L 46 25" fill="none" stroke="#C9A24B" strokeWidth="8" strokeLinecap="round" />
        <path d="M 98 44 L 118 27" fill="none" stroke="#23201C" strokeWidth="11" strokeLinecap="round" />
        <path d="M 98 44 L 118 27" fill="none" stroke="#C9A24B" strokeWidth="6.5" strokeLinecap="round" />
        <circle cx="121" cy="24" r="7.5" fill="#C9A24B" stroke="#23201C" strokeWidth="1.9" />
        <rect x="20" y="20" width="46" height="52" rx="5" fill="#C9A24B" stroke="#23201C" strokeWidth="2.2" />
        <rect x="27" y="27" width="32" height="34" rx="3" fill="none" stroke="rgba(35,32,28,.45)" strokeWidth="1.3" />
        <line x1="29" y1="37" x2="57" y2="37" stroke="rgba(35,32,28,.35)" strokeWidth="1.2" />
        <line x1="29" y1="51" x2="57" y2="51" stroke="rgba(35,32,28,.35)" strokeWidth="1.2" />
        <rect x="16" y="68" width="54" height="12" rx="3" fill="#B98A3C" stroke="#23201C" strokeWidth="2.1" />
        <line x1="24" y1="74" x2="62" y2="74" stroke="rgba(35,32,28,.35)" strokeWidth="1.2" />
      </g>
      <circle cx="99" cy="46" r="7.5" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
      <circle cx="99" cy="46" r="2.4" fill="#23201C" />
      <g stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" opacity="0.6">
        <line x1="24" y1="92" x2="18" y2="96" />
        <line x1="34" y1="98" x2="30" y2="103" />
        <line x1="46" y1="98" x2="48" y2="104" />
      </g>
    </svg>
  );
}

export function PressHand({ pulse, kind }: { pulse: number; kind: "down" | "shake" }) {
  return (
    <svg
      key={pulse}
      className={`l1-press-hand${pulse > 0 ? (kind === "down" ? " is-down" : " is-shake") : ""}`}
      viewBox="0 0 44 42"
      aria-hidden="true"
      focusable="false"
    >
      <g className="l1-hand-swing" style={{ transformOrigin: "22px 6px" }}>
        <rect x="14" y="5" width="16" height="11" rx="3" fill="#E7D3AC" stroke="#23201C" strokeWidth="1.7" />
        <rect x="8" y="16" width="28" height="8" rx="2.5" fill="#C9A24B" stroke="#23201C" strokeWidth="1.8" />
        <line x1="13" y1="29" x2="17" y2="29" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
        <line x1="21" y1="29" x2="25" y2="29" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
        <line x1="29" y1="29" x2="33" y2="29" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
      </g>
    </svg>
  );
}

export function Gpt2Card() {
  return (
    <article className="l1-card l1-card-gpt">
      <span className="l1-card-pin" aria-hidden="true" />
      <h3 className="l1-card-head">GPT-2</h3>
      <p className="l1-card-body">
        GPT-2 does 50,000 merges on 256 bytes, plus an end-of-text token: 50,257 tokens. Spaces
        stick to the front: "␣token" ≠ "token".
      </p>
      <div className="l1-token-compare">
        <div className="l1-token-strip">
          <span className="l1-string">
            <span className="l1-wire" aria-hidden="true" />
            <span className="l1-bead l1-bead-space">␣</span>
            <span className="l1-charm">token</span>
          </span>
          <p className="l1-token-label">"␣token"</p>
          <p className="l1-token-sub">space bead + t-o-k-e-n</p>
        </div>
        <div className="l1-token-strip">
          <span className="l1-string">
            <span className="l1-wire" aria-hidden="true" />
            <span className="l1-charm">token</span>
          </span>
          <p className="l1-token-label">"token"</p>
          <p className="l1-token-sub">no space bead</p>
        </div>
      </div>
      <div className="l1-token-verdict">
        <svg
          className="l1-verdict-bracket"
          viewBox="0 0 200 12"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <path
            d="M2 2 C 2 9, 10 8, 18 8 L 182 8 C 190 8, 198 9, 198 2"
            fill="none"
            stroke="#C8462F"
            strokeWidth="2"
            strokeLinecap="round"
          />
        </svg>
        <span className="l1-token-two">two different tokens</span>
      </div>
      <p className="l1-card-eq">256 bytes + 50,000 merges + 1 end-of-text = 50,257</p>
      <p className="l1-card-pencil">GPT-2 prints the space bead as Ġ</p>
    </article>
  );
}

export function LabCard() {
  return (
    <article className="l1-card l1-card-lab">
      <span className="l1-card-tape" aria-hidden="true" />
      <h3 className="l1-card-head">lab note</h3>
      <p className="l1-card-body">
        Tiny GPT-2 reads raw bytes (256 tokens) so training fits on a laptop.
      </p>
    </article>
  );
}
