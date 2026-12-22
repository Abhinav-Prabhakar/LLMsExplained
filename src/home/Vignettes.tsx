import type { VignetteKind } from "../content/courses";
import type { BuildVignetteKind } from "../content/buildCourses";

/**
 * Signature cover vignettes: one tiny hand-drawn scene per notebook in the
 * series. Each is pure SVG with CSS-only loops defined in home.css (Field
 * Notes) and build.css (Building LLM). Base poses are the fully composed
 * "reduced motion" still; loops only run while motion is welcome.
 */
export function Vignette({ kind }: { kind: VignetteKind | BuildVignetteKind }) {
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
    case "gpt2":
      return <Gpt2Vig />;
    case "llama3":
      return <Llama3Vig />;
    case "bert":
      return <BertVig />;
    case "mixture":
      return <MixtureVig />;
    case "qwen":
      return <QwenVig />;
    case "gemma":
      return <GemmaVig />;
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

/* =====================================================================
   BUILDING LLM — cover vignettes for the boxed-set series.
   Base poses live in build.css; loops only run when motion is welcome.
   ===================================================================== */

/**
 * Small cover mark stamped on each volume and on its shelf label: a
 * next-token tile (GPT-2), a harbor lighthouse (Llama 3), a blank read from
 * both sides (BERT), and two of eight switchboard jacks (Mixtral).
 */
export function BuildMark({ kind }: { kind: BuildVignetteKind }) {
  const shared = {
    viewBox: "0 0 24 24",
    className: "build-mark",
    "aria-hidden": true,
    focusable: "false" as const,
  };

  if (kind === "gpt2") {
    return (
      <svg {...shared}>
        <rect x="2.6" y="6" width="12" height="12" rx="2.2" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path
          d="M5.7 12h8.6M11.4 9l3 3-3 3"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path d="m19 3.4.8 2.1 2.1.8-2.1.8-.8 2.1-.8-2.1-2.1-.8 2.1-.8Z" fill="currentColor" />
      </svg>
    );
  }

  if (kind === "llama3") {
    return (
      <svg {...shared}>
        <path d="M10.5 5.4h3l1.5 13H9Z" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" />
        <path d="M9.6 9.4h4.8M9.2 13.6h5.6" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        <path d="M10.3 5.4V3.2h3.4v2.2M9.4 2.8h5.2" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" />
        <path d="M9.2 4.4 5.6 2.9M14.8 4.4l3.6-1.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        <path
          d="M2.4 20.6c1.9-1.5 3.3-1.5 5.1 0s3.3 1.5 5.1 0 3.3-1.5 5.1 0c1.3 1 2.6 1 3.9.2"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
        />
      </svg>
    );
  }

  if (kind === "bert") {
    return (
      <svg {...shared}>
        <rect x="8.8" y="6.2" width="6.4" height="11.6" rx="1.7" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path
          d="M1.8 12h5M4.4 9.3 7 12l-2.6 2.7M22.2 12h-5M19.6 9.3 17 12l2.6 2.7"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    );
  }

  if (kind === "qwen") {
    return (
      <svg {...shared}>
        <path d="M12 1.6v2.2M8.4 4h7.2" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
        <path
          d="M8.6 5.9C6.4 7.6 5.4 9.7 5.4 12c0 3.3 2.5 5.4 6.6 5.4s6.6-2.1 6.6-5.4c0-2.3-1-4.4-3.2-6.1Z"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinejoin="round"
        />
        <path
          d="M12 6v10.6M9.3 7.2c-1 1.4-1.5 3-1.5 4.8s.5 3.4 1.5 4.6M14.7 7.2c1 1.4 1.5 3 1.5 4.8s-.5 3.4-1.5 4.6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
        <path d="M12 17.4v2.4M10.8 21.4h2.4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    );
  }

  if (kind === "gemma") {
    return (
      <svg {...shared}>
        <circle cx="12" cy="12" r="8.4" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path
          d="M7.6 14.8c2.6 0 3.1-5.4 6.5-5.4 1.6 0 2.4 1.2 3 2.6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
        />
        <path d="m16.1 5.6.6 1.6 1.6.6-1.6.6-.6 1.6-.6-1.6-1.6-.6 1.6-.6Z" fill="currentColor" />
      </svg>
    );
  }

  const rows = [4.8, 9.6, 14.4, 19.2];
  const cols = [16.4, 20.8];
  return (
    <svg {...shared}>
      <circle cx="3.5" cy="12" r="1.9" fill="currentColor" />
      <path
        d="M3.5 12C7.2 12 7.4 4.8 12 4.8h2.8M3.5 12C7.2 12 7.4 14.4 12 14.4h2.8"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      {rows.map((y) =>
        cols.map((x) => {
          const chosen = y === 4.8 && x === 16.4 ? true : y === 14.4 && x === 16.4;
          return (
            <circle
              key={`${x}-${y}`}
              cx={x}
              cy={y}
              r="1.7"
              fill={chosen ? "currentColor" : "none"}
              stroke="currentColor"
              strokeWidth="1.5"
            />
          );
        })
      )}
    </svg>
  );
}

/** Course 01 · GPT-2: prompt, a small stack of layers, and "mat" dropping into the next-token slot. */
function Gpt2Vig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-gpt2" aria-hidden="true" focusable="false">
      {/* drafting sheet */}
      <rect x="10" y="12" width="200" height="146" rx="4" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
      <path d="M23 17v136" stroke="#C8462F" strokeWidth="1.2" opacity=".32" />
      <path d="M29 48h110" stroke="#6E675E" strokeWidth="1" opacity=".26" strokeDasharray="2 5" strokeLinecap="round" />
      <path d="M29 147h162" stroke="#6E675E" strokeWidth="1" opacity=".2" strokeDasharray="2 5" strokeLinecap="round" />

      {/* prompt */}
      <text x="26" y="39.5" className="font-hand" fontSize="15.5" fill="#23201C">
        the cat sat on the
      </text>
      <path
        d="M128 36.5h12M135.5 33l4.5 3.5-4.5 3.5"
        fill="none"
        stroke="#6E675E"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* token slot + chosen tile */}
      <rect x="147" y="19" width="54" height="35" rx="5" fill="none" stroke="#6E675E" strokeWidth="1.3" strokeDasharray="3 4" opacity=".65" />
      <g transform="translate(149 23)">
        <rect className="v-g2-halo" x="-5" y="-5" width="60" height="36" rx="7" fill="#F6D64A" opacity=".35" />
        <g className="v-g2-tile">
          <rect x="0" y="0" width="50" height="28" rx="3.5" fill="#F6D64A" stroke="#23201C" strokeWidth="2.1" />
          <text x="25" y="20.5" textAnchor="middle" className="font-title" fontSize="21" fontWeight="600" fill="#23201C">
            mat
          </text>
        </g>
      </g>
      <text x="174" y="68" textAnchor="middle" className="font-hand" fontSize="12" fill="#6E675E">
        next token
      </text>
      <path
        className="v-g2-spark"
        d="M141 19.5l1.9 4.6 4.6 1.9-4.6 1.9-1.9 4.6-1.9-4.6-4.6-1.9 4.6-1.9Z"
        fill="#F6D64A"
        stroke="#23201C"
        strokeWidth="1.3"
        strokeLinejoin="round"
      />

      {/* transformer stack */}
      <rect x="31" y="58" width="86" height="19" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.9" />
      <rect x="39" y="64" width="9" height="7" rx="1.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.3" />
      <rect x="51" y="64" width="9" height="7" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <rect x="63" y="64" width="9" height="7" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <path d="M82 66h24M82 71h15" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      <rect x="27" y="84" width="94" height="19" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
      <rect className="v-g2-band" x="33" y="89" width="54" height="9" rx="2" fill="#F6D64A" />
      <path d="M38 93.5h8M50 93.5h8M62 93.5h8" stroke="#23201C" strokeWidth="1.5" strokeLinecap="round" opacity=".45" />
      <path d="M94 90h18M94 96h11" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      <rect x="31" y="110" width="86" height="19" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.9" />
      <circle cx="42" cy="119.5" r="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.4" />
      <circle cx="53" cy="119.5" r="3" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" />
      <circle cx="64" cy="119.5" r="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.4" />
      <path d="M75 116h32M75 122h20" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      {/* flow arrows up the stack */}
      <g fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M74 83.5V80M71.5 81.5 74 79l2.5 2.5" />
        <path d="M74 109.5V106M71.5 107.5 74 105l2.5 2.5" />
        <path d="M74 136.5V132.5M71.5 134 74 131.5l2.5 2.5" />
      </g>

      {/* input token chips */}
      <g fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6">
        <rect x="34" y="138" width="24" height="14" rx="2" />
        <rect x="62" y="138" width="24" height="14" rx="2" />
        <rect x="90" y="138" width="24" height="14" rx="2" />
      </g>
      <path d="M39 145h14M67 143h12M67 147h8M95 145h10" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />

      {/* next-token odds */}
      <text x="140" y="101" className="font-hand" fontSize="12" fill="#6E675E">
        odds
      </text>
      <rect className="v-g2-bar" x="140" y="107" width="48" height="8" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.5" />
      <rect x="140" y="120" width="30" height="8" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />
      <rect x="140" y="133" width="18" height="8" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />

      {/* stack -> next token */}
      <path className="v-g2-arrow" d="M117 63C130 63 139 57 144 46" fill="none" stroke="#2F5D8C" strokeWidth="2.2" strokeLinecap="round" pathLength="1" />
      <path
        className="v-g2-arrow"
        d="M139 50.5 144 45.5l.8 6.6"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        pathLength="1"
      />
    </svg>
  );
}

/** Course 02 · Llama 3: a tall decoder stack with a rope coiled around a rotary axis (RoPE). */
function Llama3Vig() {
  const coilY = [58, 72, 86, 100, 114];
  return (
    <svg viewBox="0 0 220 170" className="vig vig-llama3" aria-hidden="true" focusable="false">
      {/* harbor prompt */}
      <text x="20" y="22" className="font-hand" fontSize="12" fill="#6E675E">
        the harbor at dawn was
      </text>

      {/* rotary axis */}
      <path d="M166 38v100" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeDasharray="3 5" opacity=".5" strokeLinecap="round" />

      {/* rope strand tucking into the stack */}
      <path d="M147 86C133 86 130 100 110 100" fill="none" stroke="#23201C" strokeWidth="6.8" strokeLinecap="round" />
      <path d="M147 86C133 86 130 100 110 100" fill="none" stroke="#D2A65C" strokeWidth="3.4" strokeLinecap="round" />

      {/* decoder stack (four of thirty-two layers) */}
      <rect x="24" y="32" width="88" height="20" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" />
      <rect className="v-ll-band" x="30" y="36.5" width="52" height="11" rx="2" fill="#F6D64A" />
      <rect x="33" y="38" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <rect x="44" y="38" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <rect x="55" y="38" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <rect x="66" y="38" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <path d="M82 39h22M82 45h14" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      <rect x="20" y="60" width="96" height="20" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
      <circle cx="30" cy="70" r="3.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.4" />
      <circle cx="42" cy="70" r="3.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.4" />
      <circle cx="54" cy="70" r="3.2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" />
      <path d="M64 67h44M64 73h28" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      <rect x="22" y="88" width="92" height="20" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" />
      <rect x="30" y="94" width="9" height="4.5" rx="1.5" fill="#6E675E" opacity=".5" />
      <rect x="30" y="100.5" width="9" height="4.5" rx="1.5" fill="#6E675E" opacity=".32" />
      <rect x="43" y="94" width="9" height="4.5" rx="1.5" fill="#6E675E" opacity=".32" />
      <rect x="43" y="100.5" width="9" height="4.5" rx="1.5" fill="#6E675E" opacity=".5" />
      <rect x="56" y="94" width="14" height="11" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" />
      <path d="M78 96h26M78 101h18" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      <rect x="26" y="116" width="84" height="20" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
      <rect x="34" y="122" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <rect x="46" y="122" width="8" height="8" rx="1.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.3" />
      <rect x="58" y="122" width="8" height="8" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" />
      <path d="M74 123h26M74 129h16" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />

      {/* flow arrows up the stack */}
      <g fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M68 59.5V56.5M65.5 58 68 55.5l2.5 2.5" />
        <path d="M68 87.5V84.5M65.5 86 68 83.5l2.5 2.5" />
        <path d="M68 115.5V112.5M65.5 114 68 111.5l2.5 2.5" />
      </g>
      <text x="68" y="152" textAnchor="middle" className="font-title" fontSize="15" fontWeight="600" fill="#6E675E">
        32 layers
      </text>

      {/* RoPE coil */}
      {coilY.map((y, i) => (
        <g key={y} className={`v-ll-loop v-ll-loop${i + 1}`}>
          <path d={`M147 ${y}A19 6.5 0 0 1 185 ${y}`} fill="none" stroke="#23201C" strokeWidth="6.6" strokeLinecap="round" />
          <path d={`M147 ${y}A19 6.5 0 0 1 185 ${y}`} fill="none" stroke="#C99A4E" strokeWidth="3.2" strokeLinecap="round" />
          <path d={`M147 ${y}A19 6.5 0 0 0 185 ${y}`} fill="none" stroke="#23201C" strokeWidth="6.6" strokeLinecap="round" />
          <path d={`M147 ${y}A19 6.5 0 0 0 185 ${y}`} fill="none" stroke="#E7C98C" strokeWidth="3.2" strokeLinecap="round" />
          <path d={`M156.5 ${y + 4.8}l3.2-2.2M170 ${y + 5.6}l3.2-2.4`} fill="none" stroke="#8C6A3A" strokeWidth="1.3" strokeLinecap="round" />
        </g>
      ))}

      {/* loose rope end */}
      <path
        d="M185 114C196 119 200 130 192 138C187 143 179 141 178 135C177.5 131 181 128.5 184 131"
        fill="none"
        stroke="#23201C"
        strokeWidth="6.6"
        strokeLinecap="round"
      />
      <path
        d="M185 114C196 119 200 130 192 138C187 143 179 141 178 135C177.5 131 181 128.5 184 131"
        fill="none"
        stroke="#E7C98C"
        strokeWidth="3.2"
        strokeLinecap="round"
      />

      {/* rotation */}
      <text x="166" y="21" textAnchor="middle" className="font-title" fontSize="15" fontWeight="600" fill="#6E675E">
        RoPE
      </text>
      <path className="v-ll-arrow" d="M145 47C150 32 182 32 187 45" fill="none" stroke="#C8462F" strokeWidth="2.1" strokeLinecap="round" pathLength="1" />
      <path
        className="v-ll-arrow"
        d="M181.7 40.4 187 45l.8-6.9"
        fill="none"
        stroke="#C8462F"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
        pathLength="1"
      />
    </svg>
  );
}

/** Course 03 · BERT: two masked blanks in a sentence, with arrows reading in both directions. */
function BertVig() {
  return (
    <svg viewBox="0 0 220 170" className="vig vig-bert" aria-hidden="true" focusable="false">
      <g transform="rotate(-1.2 110 84)">
        <rect x="12" y="12" width="196" height="142" rx="3.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />

        {/* bidirectional reading arrows */}
        <path className="v-be-arrow1" d="M28 54C62 34 158 34 192 54" fill="none" stroke="#2F5D8C" strokeWidth="2.3" strokeLinecap="round" pathLength="1" />
        <path
          className="v-be-arrow1"
          d="M183.5 52.5 192 54l-4.5-7.5"
          fill="none"
          stroke="#2F5D8C"
          strokeWidth="2.3"
          strokeLinecap="round"
          strokeLinejoin="round"
          pathLength="1"
        />
        <path className="v-be-arrow2" d="M192 126C158 144 62 144 28 126" fill="none" stroke="#2F5D8C" strokeWidth="2.3" strokeLinecap="round" pathLength="1" />
        <path
          className="v-be-arrow2"
          d="M36.5 127.5 28 126l4.5 7.5"
          fill="none"
          stroke="#2F5D8C"
          strokeWidth="2.3"
          strokeLinecap="round"
          strokeLinejoin="round"
          pathLength="1"
        />

        {/* sentence with two masked blanks */}
        <text x="32" y="93.5" className="font-hand" fontSize="14.5" fill="#23201C">
          the
        </text>
        <rect x="55" y="75" width="34" height="28" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.9" />
        <text x="95" y="93.5" className="font-hand" fontSize="14.5" fill="#23201C">
          sat on the
        </text>
        <rect x="153" y="75" width="34" height="28" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.9" />

        <text className="v-be-q v-be-q1 font-title" x="72" y="95.5" textAnchor="middle" fontSize="20" fontWeight="600" fill="#6E675E">
          ?
        </text>
        <text className="v-be-q v-be-q2 font-title" x="170" y="95.5" textAnchor="middle" fontSize="20" fontWeight="600" fill="#6E675E">
          ?
        </text>

        <g className="v-be-fill v-be-fill1">
          <rect x="57" y="81.5" width="30" height="15" rx="2" fill="#F6D64A" />
          <text x="72" y="93.5" textAnchor="middle" className="font-hand" fontSize="14.5" fill="#23201C">
            cat
          </text>
        </g>
        <g className="v-be-fill v-be-fill2">
          <rect x="155" y="81.5" width="30" height="15" rx="2" fill="#F6D64A" />
          <text x="170" y="93.5" textAnchor="middle" className="font-hand" fontSize="14.5" fill="#23201C">
            mat
          </text>
        </g>
      </g>
    </svg>
  );
}

/** Course 04 · Mixtral: one token card goes through the gate to two of the expert drawers. */
function MixtureVig() {
  const drawers = [
    { n: 1, y: 26, picked: false },
    { n: 2, y: 58, picked: true },
    { n: 3, y: 90, picked: false },
    { n: 4, y: 122, picked: true },
  ];

  return (
    <svg viewBox="0 0 220 170" className="vig vig-mixture" aria-hidden="true" focusable="false">
      {/* expert cabinet */}
      <text x="168" y="13" textAnchor="middle" className="font-hand" fontSize="12.5" fill="#6E675E">
        experts
      </text>
      <rect x="128" y="20" width="80" height="134" rx="4" fill="#EFE6D3" stroke="#23201C" strokeWidth="2.2" />

      {/* glow behind the two chosen drawers */}
      <rect className="v-mx-glow v-mx-glow1" x="130" y="54" width="76" height="34" rx="6" fill="#F6D64A" opacity=".4" />
      <rect className="v-mx-glow v-mx-glow2" x="130" y="118" width="76" height="34" rx="6" fill="#F6D64A" opacity=".4" />

      {/* routes from the gate to drawers 2 and 4 */}
      <path
        className="v-mx-route v-mx-route1"
        d="M86.6 80.2C96 72 105 68 116 68.7C124 69.2 130 70.3 140 71"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.3"
        strokeLinecap="round"
        pathLength="1"
      />
      <path
        className="v-mx-route v-mx-route2"
        d="M86.6 97.8C96 108 105 131 117 134.1C124 135.7 130 135.6 140 135"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.3"
        strokeLinecap="round"
        pathLength="1"
      />

      {/* expert drawers */}
      {drawers.map((d) => {
        const cy = d.y + 13;
        return (
          <g key={d.n} className={d.picked ? `v-mx-drawer v-mx-d${d.n}` : "v-mx-drawer"}>
            <rect
              x="134"
              y={d.y}
              width="68"
              height="26"
              rx="2.5"
              fill={d.picked ? "#F6D64A" : "#FBF7EE"}
              stroke="#23201C"
              strokeWidth="1.8"
            />
            <text x="141" y={cy + 5} className="font-title" fontSize="15" fontWeight="600" fill="#23201C" opacity=".78">
              {d.n}
            </text>
            {d.picked ? (
              <text x="166" y={cy + 4.5} textAnchor="middle" className="font-hand" fontSize="13" fill="#23201C">
                cat
              </text>
            ) : (
              <path
                d={`M156 ${cy - 3}h22M156 ${cy + 3}h14`}
                stroke="#6E675E"
                strokeWidth="1.5"
                strokeLinecap="round"
                opacity=".4"
              />
            )}
            <circle cx="195" cy={cy} r="2.8" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
          </g>
        );
      })}

      {/* the one token being routed */}
      <g className="v-mx-token">
        <g transform="rotate(-2 30 88)">
          <rect x="8" y="73" width="44" height="30" rx="3.5" fill="#F6D64A" stroke="#23201C" strokeWidth="2.1" />
          <text x="30" y="93" textAnchor="middle" className="font-title" fontSize="20" fontWeight="600" fill="#23201C">
            cat
          </text>
        </g>
      </g>
      <text x="8" y="64" className="font-hand" fontSize="12" fill="#6E675E">
        one token
      </text>

      {/* gate valve */}
      <path d="M52 88h13.5" fill="none" stroke="#2F5D8C" strokeWidth="2.3" strokeLinecap="round" />
      <g className="v-mx-valve">
        <circle cx="78" cy="89" r="12.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
        <path d="M70.5 81.5l15 15M85.5 81.5l-15 15" fill="none" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" />
        <circle cx="78" cy="89" r="2.4" fill="#C8462F" stroke="#23201C" strokeWidth="1.3" />
      </g>
      <path d="M78 76.5V64" fill="none" stroke="#23201C" strokeWidth="2.4" strokeLinecap="round" />
      <g className="v-mx-wheel">
        <circle cx="78" cy="56" r="7.5" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.9" />
        <path d="M70.5 56h15" fill="none" stroke="#C8462F" strokeWidth="2.4" strokeLinecap="round" />
        <circle cx="78" cy="56" r="1.7" fill="#23201C" />
      </g>
      <text x="97" y="52" className="font-hand" fontSize="12.5" fill="#6E675E">
        gate
      </text>
    </svg>
  );
}

/** Course 05 · Qwen 2.5: a lantern merchant's stall at dusk — three glowing
 *  paper lanterns on a sagging string, plum awning, bamboo poles, a counter
 *  with a brass bias weight, under a crescent moon. */
function QwenVig() {
  const lanterns = [
    { x: 68, y: 54.2, w: 12.5, h: 19, fill: "#F6D64A" },
    { x: 110, y: 57, w: 16, h: 25, fill: "#F8DC78" },
    { x: 152, y: 54.2, w: 12.5, h: 19, fill: "#E9A94B" },
  ];

  return (
    <svg viewBox="0 0 220 170" className="vig vig-qwen" aria-hidden="true" focusable="false">
      {/* dusk sky panel */}
      <rect x="8" y="10" width="204" height="150" rx="6" fill="#332847" stroke="#23201C" strokeWidth="2.2" />
      <path d="M13.5 132h193v20a5.5 5.5 0 0 1-5.5 5.5H19a5.5 5.5 0 0 1-5.5-5.5Z" fill="#241B36" />

      {/* crescent moon and first stars */}
      <circle cx="189" cy="28" r="8.2" fill="#F6D64A" />
      <circle cx="193.4" cy="25.2" r="6.7" fill="#332847" />
      <g fill="#FBF7EE" opacity=".72">
        <circle cx="26" cy="26" r="1.1" />
        <circle cx="45" cy="20" r="0.85" />
        <circle cx="88" cy="24" r="0.95" />
        <circle cx="128" cy="19" r="0.8" />
        <circle cx="160" cy="25" r="1" />
        <circle cx="174" cy="38" r="0.7" />
      </g>

      {/* plum awning with scalloped valance */}
      <path
        d="M8 22h204v4.5A12.75 12.75 0 0 1 186.5 26.5A12.75 12.75 0 0 1 161 26.5A12.75 12.75 0 0 1 135.5 26.5A12.75 12.75 0 0 1 110 26.5A12.75 12.75 0 0 1 84.5 26.5A12.75 12.75 0 0 1 59 26.5A12.75 12.75 0 0 1 33.5 26.5A12.75 12.75 0 0 1 8 26.5Z"
        fill="#6B2D4E"
        stroke="#23201C"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path d="M9 21.8h202" stroke="#E05A4F" strokeWidth="2.2" strokeLinecap="round" />

      {/* bamboo poles */}
      <rect x="31" y="30" width="6.4" height="128" rx="2" fill="#C9A071" stroke="#23201C" strokeWidth="1.9" />
      <rect x="182.6" y="30" width="6.4" height="128" rx="2" fill="#C9A071" stroke="#23201C" strokeWidth="1.9" />
      <path
        d="M32 58h5M32 86h5M32 114h5M32 142h5M183 58h5M183 86h5M183 114h5M183 142h5"
        stroke="#8C6A3A"
        strokeWidth="1.4"
        strokeLinecap="round"
      />

      {/* lantern string */}
      <path d="M37.2 45Q110 69 182.8 45" fill="none" stroke="#E8D7B5" strokeWidth="1.5" strokeLinecap="round" />

      {/* lantern glow */}
      <circle className="v-qw-glow" cx="110" cy="72" r="30" fill="#F6D64A" opacity=".5" />
      <circle cx="68" cy="66" r="14" fill="#F6D64A" opacity=".09" />
      <circle cx="152" cy="66" r="14" fill="#F6D64A" opacity=".09" />

      {/* three paper lanterns */}
      {lanterns.map((l) => {
        const top = l.y + 4;
        const cy = top + l.h * 0.52;
        const bottom = top + l.h;
        return (
          <g key={l.x}>
            <path d={`M${l.x} ${l.y}v3.4`} fill="none" stroke="#E8D7B5" strokeWidth="1.3" strokeLinecap="round" />
            <rect x={l.x - 3.6} y={top - 2.2} width="7.2" height="3.2" rx="1" fill="#C99A4E" stroke="#23201C" strokeWidth="1.4" />
            <ellipse cx={l.x} cy={cy} rx={l.w} ry={l.h / 2} fill={l.fill} stroke="#23201C" strokeWidth="1.9" />
            <path
              d={`M${l.x} ${cy - l.h * 0.44}V${cy + l.h * 0.44}M${l.x - l.w * 0.42} ${cy - l.h * 0.32}Q${l.x - l.w * 0.72} ${cy} ${l.x - l.w * 0.42} ${cy + l.h * 0.32}M${l.x + l.w * 0.42} ${cy - l.h * 0.32}Q${l.x + l.w * 0.72} ${cy} ${l.x + l.w * 0.42} ${cy + l.h * 0.32}`}
              fill="none"
              stroke="#23201C"
              strokeWidth="1.1"
              strokeLinecap="round"
              opacity=".5"
            />
            <rect x={l.x - 3} y={bottom - 1.2} width="6" height="2.8" rx="1" fill="#C99A4E" stroke="#23201C" strokeWidth="1.4" />
            <path d={`M${l.x} ${bottom + 1.4}v6.4`} fill="none" stroke="#E05A4F" strokeWidth="1.7" strokeLinecap="round" />
            <circle cx={l.x} cy={bottom + 3.2} r="1.15" fill="#E05A4F" />
          </g>
        );
      })}

      {/* counter and stall front */}
      <rect x="25" y="122" width="170" height="11" rx="2.4" fill="#E5CFA3" stroke="#23201C" strokeWidth="2" />
      <path d="M39 127.2h26M150 126.5h24" stroke="#8C6A3A" strokeWidth="1.2" strokeLinecap="round" opacity=".65" />
      <rect x="29" y="133" width="162" height="26" rx="1.5" fill="#4B3225" stroke="#23201C" strokeWidth="2" />
      <path d="M38 139v14M170 139v14" stroke="#2C1C14" strokeWidth="1.4" strokeLinecap="round" opacity=".6" />

      {/* brass bias weights on the counter */}
      <g>
        <rect x="148" y="114" width="14" height="8" rx="1.5" fill="#C99A4E" stroke="#23201C" strokeWidth="1.4" />
        <path d="M151 114v-2.4h8v2.4" fill="none" stroke="#23201C" strokeWidth="1.3" strokeLinecap="round" />
        <rect x="162" y="116.5" width="12" height="5.5" rx="1.4" fill="#E0B76A" stroke="#23201C" strokeWidth="1.4" />
        <rect x="173.4" y="112" width="9.4" height="10" rx="1.5" fill="#C99A4E" stroke="#23201C" strokeWidth="1.4" />
        <circle cx="178.1" cy="115" r="1.1" fill="#23201C" opacity=".55" />
      </g>
      <text x="147" y="109" className="font-hand" fontSize="10.5" fill="#F4E8CC">
        bias
      </text>

      {/* pinned stall slip */}
      <g transform="rotate(-1.4 110 146)">
        <rect x="64" y="137.5" width="92" height="17" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />
        <circle cx="71" cy="146" r="1.5" fill="#C8462F" />
        <text x="113" y="150.6" textAnchor="middle" className="font-hand" fontSize="12" fill="#23201C">
          the lantern stall
        </text>
      </g>
    </svg>
  );
}

/** Course 06 · Gemma 2: a furnace blows a gather into two lenses — a near lens
 *  with a sliding window band and a far lens that sees the whole row — beside
 *  a brass softcap plate. */
function GemmaVig() {
  const nearHeights = [5, 7, 6, 9, 8, 10, 9, 11];
  const farHeights = [6, 9, 7, 10, 8, 11, 7, 9, 10, 6, 8, 7];

  return (
    <svg viewBox="0 0 220 170" className="vig vig-gemma" aria-hidden="true" focusable="false">
      {/* furnace */}
      <path
        d="M8 154V90c0-24 14-38 32-38s32 14 32 38v64Z"
        fill="#E2CFAD"
        stroke="#23201C"
        strokeWidth="2.2"
        strokeLinejoin="round"
      />
      <path d="M8 104h15M8 128h14M57 114h15M57 138h15" stroke="#8E7A5F" strokeWidth="1.5" strokeLinecap="round" opacity=".7" />
      <path d="M23 154v-52c0-16 7-26 17-26s17 10 17 26v52Z" fill="#3A2B22" stroke="#23201C" strokeWidth="2" strokeLinejoin="round" />
      <circle className="v-gm-glow" cx="40" cy="132" r="16" fill="#F6D64A" />
      <path d="M28 154c0-9 4-15 12-18 8 3 12 9 12 18Z" fill="#E9A57C" />
      <path d="M10 154h60" stroke="#23201C" strokeWidth="2.2" strokeLinecap="round" />

      {/* blowpipe and glowing gather */}
      <path d="M62 118 102 103" fill="none" stroke="#6E675E" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="63" cy="117.7" r="3" fill="#E7C98C" stroke="#23201C" strokeWidth="1.5" />
      <circle cx="105" cy="102" r="6.2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />

      {/* near lens: the window band covers only the last seats */}
      <circle cx="136" cy="86" r="24" fill="#E8F1F2" stroke="#23201C" strokeWidth="2.1" />
      <path d="M120 79A18 18 0 0 1 132 69" fill="none" stroke="#FFFFFF" strokeWidth="2.2" strokeLinecap="round" opacity=".85" />
      <rect x="135" y="79" width="21" height="18" rx="4" fill="#F6D64A" opacity=".78" />
      {nearHeights.map((h, i) => (
        <path
          key={`near-${i}`}
          d={`M${121 + i * 4.6} ${95.5 - h / 2}v${h}`}
          stroke="#23201C"
          strokeWidth="2"
          strokeLinecap="round"
          opacity={i < 4 ? 0.24 : 0.92}
        />
      ))}
      <text x="136" y="125" textAnchor="middle" className="font-hand" fontSize="12.5" fill="#5A534A">
        near
      </text>

      {/* far lens: the whole row is visible */}
      <circle cx="188" cy="86" r="24" fill="#E8F1F2" stroke="#23201C" strokeWidth="2.1" />
      <path d="M172 79A18 18 0 0 1 184 69" fill="none" stroke="#FFFFFF" strokeWidth="2.2" strokeLinecap="round" opacity=".85" />
      <rect x="169" y="80" width="38" height="16" rx="4" fill="#F6D64A" opacity=".62" />
      {farHeights.map((h, i) => (
        <path
          key={`far-${i}`}
          d={`M${172 + i * 3.1} ${94 - h / 2}v${h}`}
          stroke="#23201C"
          strokeWidth="1.8"
          strokeLinecap="round"
          opacity=".88"
        />
      ))}
      <text x="188" y="125" textAnchor="middle" className="font-hand" fontSize="12.5" fill="#5A534A">
        far
      </text>
      <path d="M160 84q1.5-3 4 0M164 84q1.5-3 4 0" fill="none" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />

      {/* brass softcap plate */}
      <g transform="rotate(-2 150 150)">
        <rect x="112" y="138" width="76" height="24" rx="3" fill="#E7C98C" stroke="#23201C" strokeWidth="1.8" />
        <path
          d="M118 155c12 0 14-10 26-10s14 8 24 8 10-4 14-5"
          fill="none"
          stroke="#23201C"
          strokeWidth="2"
          strokeLinecap="round"
        />
        <circle cx="118" cy="155" r="2" fill="#23201C" />
        <circle cx="182" cy="148" r="2" fill="#23201C" />
      </g>
      <text x="113" y="134" className="font-hand" fontSize="11.5" fill="#5A534A">
        softcap
      </text>
    </svg>
  );
}
