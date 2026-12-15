import type { VignetteKind } from "../content/courses";

/**
 * Signature cover vignettes: one tiny hand-drawn scene per notebook in the
 * series. Each is pure SVG with CSS-only loops defined in home.css. Base poses
 * are the fully composed "reduced motion" still; loops only run while motion
 * is welcome.
 */
export function Vignette({ kind }: { kind: VignetteKind }) {
  switch (kind) {
    case "attention":
      return <AttentionVig />;
    case "embeddings":
      return <EmbeddingsVig />;
    case "block":
      return <BlockVig />;
    case "training":
      return <TrainingVig />;
    case "sampling":
      return <SamplingVig />;
    case "alignment":
      return <AlignmentVig />;
    case "capstone":
      return <CapstoneVig />;
  }
}

function AttentionVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-attention" aria-hidden="true" focusable="false">
      <g transform="rotate(-1.5 110 88)">
        <rect x="22" y="30" width="176" height="114" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
        <path d="M44 34v106" stroke="#C8462F" strokeWidth="1.3" opacity=".45" />
        <path d="M30 112h152M118 44v88" stroke="#6E675E" strokeWidth="1" opacity=".2" strokeDasharray="2 5" strokeLinecap="round" />
        <rect x="59" y="41" width="25" height="25" rx="5" fill="#F6D64A" opacity=".34" />
        <rect className="v-att-band" x="85" y="80" width="21" height="25" rx="5" fill="#F6D64A" />
        <text x="40" y="61" className="font-hand" fontSize="15" fill="#23201C">
          The cat sat on the mat
        </text>
        <text x="40" y="99" className="font-hand" fontSize="15" fill="#23201C">
          because it was tired.
        </text>
        <path d="M84 103q7 3.5 15 0" fill="none" stroke="#2F5D8C" strokeWidth="2.2" strokeLinecap="round" />
      </g>
      <path
        className="v-att-arc1"
        d="M86 82C52 18 34 34 66 50"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.2"
        strokeLinecap="round"
        pathLength="1"
      />
      <path
        className="v-att-arc2"
        d="M96 94C122 132 156 134 164 108"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.2"
        strokeLinecap="round"
        pathLength="1"
      />
      <text x="158" y="146" className="font-title" fontSize="16" fill="#A43B27" transform="rotate(-4 158 146)">
        looking
      </text>
      <path d="M168 130c-4 4-8 7-14 9" fill="none" stroke="#C8462F" strokeWidth="1.7" strokeLinecap="round" />
    </svg>
  );
}

function EmbeddingsVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-embeddings" aria-hidden="true" focusable="false">
      <g className="v-emb-tape">
        <rect x="2" y="80" width="40" height="20" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
        <path d="M12 84v12M22 84v12M32 84v12" stroke="#6E675E" strokeWidth="1.2" strokeDasharray="2 3" />
      </g>
      <g className="v-emb-cut">
        <rect x="0" y="0" width="11" height="20" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
      </g>
      <g className="v-emb-scissors">
        <g fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M74 92 50 78M74 92 50 106M74 92 90 78M74 92 90 106" />
          <circle cx="94" cy="74" r="5" fill="#FBF7EE" />
          <circle cx="94" cy="110" r="5" fill="#FBF7EE" />
        </g>
        <circle cx="74" cy="92" r="2" fill="#23201C" />
      </g>

      <g className="v-emb-scrap v-emb-scrap1">
        <rect x="-9" y="-6" width="18" height="12" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
        <circle cx="0" cy="0" r="2" fill="#C8462F" />
      </g>
      <g className="v-emb-scrap v-emb-scrap2">
        <rect x="-9" y="-6" width="18" height="12" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
        <circle cx="0" cy="0" r="2" fill="#2F5D8C" />
      </g>
      <g className="v-emb-scrap v-emb-scrap3">
        <rect x="-9" y="-6" width="18" height="12" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
        <circle cx="0" cy="0" r="2" fill="#B4842C" />
      </g>

      <g className="v-emb-map">
        <rect x="104" y="28" width="108" height="124" rx="4" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
        <path d="M156 32v116" stroke="#6E675E" strokeWidth="1.2" strokeDasharray="3 4" opacity=".5" />
        <path d="M114 138V40M114 138h92" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
        <path d="m114 44-3.5 7 7 0ZM202 138l-7-3.5 0 7Z" fill="#6E675E" />
        <g transform="translate(194 50)">
          <circle r="7" fill="none" stroke="#6E675E" strokeWidth="1.2" />
          <path d="M0-8 2.2 0 0 8-2.2 0Z" fill="#6E675E" />
        </g>
        <ellipse className="v-emb-halo" cx="132" cy="98" rx="16" ry="14" fill="#F6D64A" />
        <path
          className="v-emb-link"
          d="M139 93Q149 79 160 85"
          fill="none"
          stroke="#2F5D8C"
          strokeWidth="2"
          strokeDasharray="3.5 4"
          strokeLinecap="round"
          pathLength="1"
        />
        <g className="v-emb-dot v-emb-dot1">
          <circle cx="132" cy="98" r="5.5" fill="#C8462F" stroke="#23201C" strokeWidth="1.8" />
        </g>
        <g className="v-emb-dot v-emb-dot2">
          <circle cx="166" cy="86" r="5.5" fill="#2F5D8C" stroke="#23201C" strokeWidth="1.8" />
        </g>
        <g className="v-emb-dot v-emb-dot3">
          <circle cx="180" cy="118" r="5.5" fill="#B4842C" stroke="#23201C" strokeWidth="1.8" />
        </g>
        <text x="120" y="118" className="font-hand" fontSize="14" fill="#23201C">
          cat
        </text>
        <text x="174" y="92" className="font-hand" fontSize="14" fill="#23201C">
          dog
        </text>
        <text x="184" y="132" className="font-hand" fontSize="14" fill="#23201C">
          tea
        </text>
      </g>
    </svg>
  );
}

function BlockVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-block" aria-hidden="true" focusable="false">
      <g fill="none" stroke="#23201C" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M62 46v94M146 46v94M62 46h84M62 84h84M62 132h84" />
        <path d="M54 142h14M140 142h14" strokeWidth="3.4" />
      </g>
      <g className="v-blk-wheel">
        <circle cx="104" cy="30" r="13" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
        <path d="M104 19v22M93 30h22" stroke="#23201C" strokeWidth="2" strokeLinecap="round" />
        <circle cx="104" cy="30" r="3.4" fill="#F6D64A" stroke="#23201C" strokeWidth="1.6" />
      </g>

      <path className="v-blk-arc v-blk-arc1" d="M99 57C94 38 84 42 80 61" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" pathLength="1" />
      <path className="v-blk-arc v-blk-arc2" d="M109 57C114 38 124 42 128 61" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" pathLength="1" />

      <g className="v-blk-cards">
        <rect x="67" y="65" width="22" height="16" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <path d="M72 72h12" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />
        <rect className="v-blk-mid" x="93" y="59" width="22" height="22" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
        <path d="M98 67h12M98 73h8" stroke="#23201C" strokeWidth="1.5" strokeLinecap="round" />
        <rect x="119" y="65" width="22" height="16" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <path d="M124 72h12" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />
      </g>

      <g className="v-blk-roller v-blk-roller1">
        <circle cx="88" cy="108" r="10" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
        <path d="M82 108h12M88 102v12" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />
      </g>
      <g className="v-blk-roller v-blk-roller2">
        <circle cx="120" cy="108" r="10" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
        <path d="M114 108h12M120 102v12" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />
      </g>

      <path
        className="v-blk-ribbon"
        d="M12 116C34 116 42 138 68 138H132C156 138 174 132 174 108V86"
        fill="none"
        stroke="#C8462F"
        strokeWidth="3.2"
        strokeLinecap="round"
        pathLength="1"
      />

      <g className="v-blk-out">
        <rect x="172" y="56" width="32" height="30" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" />
        <rect x="178" y="63" width="20" height="5" rx="2" fill="#F6D64A" />
        <path d="M178 74h20M178 80h13" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />
      </g>

      <g className="v-blk-plus">
        <circle cx="160" cy="42" r="10" fill="#F6D64A" stroke="#23201C" strokeWidth="1.9" />
        <path d="M160 37v10M155 42h10" stroke="#23201C" strokeWidth="2.2" strokeLinecap="round" />
      </g>
      <text x="14" y="100" className="font-title" fontSize="15" fill="#6E675E">
        press
      </text>
    </svg>
  );
}

function TrainingVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-training" aria-hidden="true" focusable="false">
      <path d="M24 20V140H204" fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M24 15l-4 8h8M209 140l-8-4v8Z" fill="#23201C" />
      <text x="34" y="19" className="font-title" fontSize="16" fill="#6E675E">
        loss
      </text>
      <path
        d="M32 35C48 41 52 62 66 68S82 92 96 100 112 120 130 123"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
      <path
        className="v-trn-trail"
        d="M32 35C48 41 52 62 66 68S82 92 96 100 112 120 130 123"
        fill="none"
        stroke="#C8462F"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeDasharray="0.012 0.03"
        pathLength="1"
      />

      <rect className="v-trn-spine v-trn-sp1" x="148" y="110" width="10" height="30" rx="1.5" fill="#4E735F" stroke="#23201C" strokeWidth="1.8" />
      <path d="M150 118h6M150 126h6" stroke="#FBF7EE" strokeWidth="1.4" strokeLinecap="round" />
      <rect className="v-trn-spine v-trn-sp2" x="161" y="114" width="10" height="26" rx="1.5" fill="#A94835" stroke="#23201C" strokeWidth="1.8" />
      <path d="M163 121h6M163 128h6" stroke="#FBF7EE" strokeWidth="1.4" strokeLinecap="round" />
      <rect className="v-trn-spine v-trn-sp3" x="174" y="106" width="10" height="34" rx="1.5" fill="#B4842C" stroke="#23201C" strokeWidth="1.8" />
      <path d="M176 114h6M176 122h6" stroke="#FBF7EE" strokeWidth="1.4" strokeLinecap="round" />
      <rect className="v-trn-spine v-trn-sp4" x="187" y="118" width="10" height="22" rx="1.5" fill="#3F6E72" stroke="#23201C" strokeWidth="1.8" />
      <path d="M189 124h6M189 130h6" stroke="#FBF7EE" strokeWidth="1.4" strokeLinecap="round" />
      <text x="172" y="158" textAnchor="middle" className="font-title" fontSize="16" fill="#6E675E">
        nudge
      </text>

      <g className="v-trn-bead">
        <circle r="7" fill="#F6D64A" stroke="#23201C" strokeWidth="2" />
        <circle cx="-2" cy="-2" r="1.7" fill="#FBF7EE" />
      </g>
    </svg>
  );
}

function SamplingVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-sampling" aria-hidden="true" focusable="false">
      <rect x="12" y="14" width="196" height="142" rx="4" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" />
      <path d="M12 62h196M12 88h196M12 114h196M12 140h196" stroke="#6E675E" strokeWidth="1" opacity=".2" />
      <path d="M26 38h18M52 38h22M82 38h14M104 38h24" stroke="#23201C" strokeWidth="5" strokeLinecap="round" />
      <path className="v-smp-new" d="M140 38h20" stroke="#23201C" strokeWidth="5" strokeLinecap="round" />
      <text x="26" y="80" className="font-title" fontSize="17" fill="#6E675E">
        maybe
      </text>

      <path
        className="v-smp-arc"
        d="M150 60C170 42 158 32 140 36"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="1.8"
        strokeDasharray="3 4"
        strokeLinecap="round"
      />

      <g className="v-smp-card v-smp-c1">
        <rect x="0" y="0" width="46" height="28" rx="2.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <rect x="6" y="6" width="26" height="3" rx="1.5" fill="#2F5D8C" />
        <rect x="6" y="12.5" width="15" height="3" rx="1.5" fill="#2F5D8C" opacity=".7" />
        <rect x="6" y="19" width="9" height="3" rx="1.5" fill="#2F5D8C" opacity=".5" />
      </g>
      <g className="v-smp-card v-smp-c2">
        <rect x="0" y="0" width="46" height="28" rx="2.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <rect x="6" y="6" width="19" height="3" rx="1.5" fill="#2F5D8C" />
        <rect x="6" y="12.5" width="25" height="3" rx="1.5" fill="#2F5D8C" opacity=".7" />
        <rect x="6" y="19" width="11" height="3" rx="1.5" fill="#2F5D8C" opacity=".5" />
      </g>
      <g className="v-smp-card v-smp-c4">
        <rect x="0" y="0" width="46" height="28" rx="2.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <rect x="6" y="6" width="13" height="3" rx="1.5" fill="#2F5D8C" />
        <rect x="6" y="12.5" width="21" height="3" rx="1.5" fill="#2F5D8C" opacity=".7" />
        <rect x="6" y="19" width="16" height="3" rx="1.5" fill="#2F5D8C" opacity=".5" />
      </g>
      <g className="v-smp-card v-smp-c5">
        <rect x="0" y="0" width="46" height="28" rx="2.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <rect x="6" y="6" width="23" height="3" rx="1.5" fill="#2F5D8C" />
        <rect x="6" y="12.5" width="11" height="3" rx="1.5" fill="#2F5D8C" opacity=".7" />
        <rect x="6" y="19" width="14" height="3" rx="1.5" fill="#2F5D8C" opacity=".5" />
      </g>
      <g className="v-smp-card v-smp-c3">
        <rect x="0" y="0" width="46" height="28" rx="2.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.9" />
        <rect x="6" y="6" width="30" height="3" rx="1.5" fill="#23201C" />
        <rect x="6" y="12.5" width="17" height="3" rx="1.5" fill="#23201C" opacity=".72" />
        <rect x="6" y="19" width="9" height="3" rx="1.5" fill="#23201C" opacity=".5" />
      </g>

      <g className="v-smp-nib">
        <g transform="translate(121 23) rotate(-48)">
          <path d="M0 0-5 14 0 23 5 14Z" fill="#E7C98C" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
          <path d="M0 9v9" stroke="#23201C" strokeWidth="1.4" strokeLinecap="round" />
          <path d="M-5-9h10M-5-4h10M-5 1h10" stroke="#6E675E" strokeWidth="1.5" opacity=".7" />
        </g>
      </g>
    </svg>
  );
}

function AlignmentVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-alignment" aria-hidden="true" focusable="false">
      <text x="22" y="18" className="font-title" fontSize="15" fill="#6E675E">
        draft
      </text>
      <g className="v-ali-draft">
        <g transform="rotate(-2 82 50)">
          <rect x="20" y="26" width="124" height="48" rx="3" fill="#EFEAE0" stroke="#23201C" strokeWidth="1.9" />
          <path
            d="M32 40h38l10 5 12-5h38M32 54h28l8 4 10-4h44M32 64h52"
            fill="none"
            stroke="#6E675E"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path className="v-ali-strike" d="M28 42C62 46 96 48 136 56" fill="none" stroke="#C8462F" strokeWidth="2.8" strokeLinecap="round" pathLength="1" />
          <path className="v-ali-strike2" d="M30 60C66 60 98 66 130 68" fill="none" stroke="#C8462F" strokeWidth="2.4" strokeLinecap="round" pathLength="1" />
        </g>
      </g>

      <path className="v-ali-loop" d="M152 58c-4 16-18 22-26 10" fill="none" stroke="#C8462F" strokeWidth="2.1" strokeLinecap="round" pathLength="1" />
      <path className="v-ali-loop" d="m124 66 3-7 7 3" fill="none" stroke="#C8462F" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" pathLength="1" />

      <g transform="rotate(3 180 40)">
        <rect x="150" y="26" width="56" height="28" rx="3" fill="#E7C98C" stroke="#23201C" strokeWidth="1.9" />
        <text x="178" y="44" textAnchor="middle" className="font-title" fontSize="14" fill="#23201C">
          feedback
        </text>
      </g>

      <g className="v-ali-pencil">
        <g transform="translate(140 54) rotate(46)">
          <path d="M0 0-5-13H5Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
          <path d="M0 0-1.6-4.2H1.6Z" fill="#23201C" />
          <rect x="-5" y="-42" width="10" height="29" fill="#C8462F" stroke="#23201C" strokeWidth="1.8" />
          <rect x="-5.5" y="-51" width="11" height="9" rx="2" fill="#E9A9A0" stroke="#23201C" strokeWidth="1.8" />
          <path d="M-5-42h10" stroke="#23201C" strokeWidth="1.5" />
        </g>
      </g>

      <g className="v-ali-reply">
        <path
          d="M52 92H188Q200 92 200 104V138Q200 150 188 150H58L40 163 46 148Q40 145 40 136V104Q40 92 52 92Z"
          fill="#FBF7EE"
          stroke="#23201C"
          strokeWidth="2.1"
          strokeLinejoin="round"
        />
        <text x="56" y="113" className="font-title" fontSize="15" fill="#6E675E">
          reply
        </text>
        <path className="v-ali-line1" d="M96 109H180" fill="none" stroke="#2F5D8C" strokeWidth="2.6" strokeLinecap="round" pathLength="1" />
        <path className="v-ali-line2" d="M56 130H150" fill="none" stroke="#2F5D8C" strokeWidth="2.6" strokeLinecap="round" pathLength="1" />
      </g>

      <g className="v-ali-stamp">
        <circle cx="184" cy="142" r="13" fill="#BFE3C6" stroke="#23201C" strokeWidth="1.9" />
        <path d="m178 142 4.5 5 8-10" fill="none" stroke="#23201C" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      </g>
    </svg>
  );
}

function CapstoneVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-capstone" aria-hidden="true" focusable="false">
      <text x="12" y="70" className="font-title" fontSize="15" fill="#6E675E">
        in
      </text>
      <g className="v-cap-tape">
        <rect x="8" y="78" width="48" height="16" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
        <path d="M16 86h6M26 86h6M36 86h6M46 86h4" stroke="#2F5D8C" strokeWidth="2.4" strokeLinecap="round" />
      </g>

      <g className="v-cap-stack">
        <rect x="16" y="131" width="34" height="7" rx="1.5" fill="#8A536F" stroke="#23201C" strokeWidth="1.6" />
        <rect x="12" y="138" width="42" height="7" rx="1.5" fill="#3F6E72" stroke="#23201C" strokeWidth="1.6" />
        <rect x="18" y="145" width="33" height="7" rx="1.5" fill="#B4842C" stroke="#23201C" strokeWidth="1.6" />
      </g>

      <g className="v-cap-body">
        <rect x="58" y="46" width="86" height="74" rx="7" fill="#F4EEE0" stroke="#23201C" strokeWidth="2.4" />
        <path d="M72 62v42M130 62v42M72 62h58M72 84h58M72 104h58" fill="none" stroke="#6E675E" strokeWidth="1.8" strokeLinecap="round" />
        <rect x="78" y="68" width="12" height="9" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />
        <rect x="95" y="64" width="12" height="13" rx="1.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.5" />
        <rect x="112" y="68" width="12" height="9" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />
        <path d="M94 62Q88 52 82 66M102 62Q108 52 114 66" fill="none" stroke="#2F5D8C" strokeWidth="1.6" strokeLinecap="round" />
        <g className="v-cap-dial">
          <circle cx="100" cy="94" r="10" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
          <path d="M100 87v7l5 3M100 84v1M110 94h-1M100 104v-1M90 94h1" stroke="#23201C" strokeWidth="1.6" strokeLinecap="round" fill="none" />
        </g>
        <rect x="108" y="101" width="24" height="8" rx="2" fill="#23201C" />
      </g>

      <path className="v-cap-belt" d="M116 60H146Q158 60 158 72V98Q158 110 146 110H112" fill="none" stroke="#C8462F" strokeWidth="3.2" strokeLinecap="round" strokeDasharray="4 3" />

      <g className="v-cap-crank">
        <path d="M140 66 176 42" stroke="#23201C" strokeWidth="3" strokeLinecap="round" />
        <circle cx="178" cy="40" r="6.5" fill="#E7C98C" stroke="#23201C" strokeWidth="2" />
      </g>

      <g className="v-cap-strip">
        <g transform="rotate(10 126 104)">
          <rect x="126" y="104" width="76" height="20" rx="4" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
          <rect className="v-cap-w v-cap-w1" x="136" y="112" width="11" height="4" rx="2" fill="#23201C" />
          <rect className="v-cap-w v-cap-w2" x="153" y="112" width="14" height="4" rx="2" fill="#23201C" />
          <rect className="v-cap-w v-cap-w3" x="173" y="112" width="9" height="4" rx="2" fill="#23201C" />
        </g>
      </g>
      <g className="v-cap-flag">
        <path d="M193 113v15l6-4.2 6 4.2v-18Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
      </g>

      <path className="v-cap-spark v-cap-spark1" d="M70 30l2.6 6.4 6.4 2.6-6.4 2.6L70 48l-2.6-6.4L61 39l6.4-2.6Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" strokeLinejoin="round" />
      <path className="v-cap-spark v-cap-spark2" d="M196 22l2 4.8 4.8 2-4.8 2-2 4.8-2-4.8-4.8-2 4.8-2Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.3" strokeLinejoin="round" />

      <text x="180" y="164" className="font-title" fontSize="15" fill="#6E675E">
        out
      </text>
    </svg>
  );
}
