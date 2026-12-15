/** Small hand-drawn open-book mark with a highlighter bookmark. */
export function BookMark({ className = "h-8 w-9" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 40 34" className={className}>
      <path
        d="M4 9c5-2.4 10-2 15 1.6V29c-5-3.4-10-3.8-15-1.6V9Z"
        fill="#FBF7EE"
        stroke="#23201C"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path
        d="M36 9c-5-2.4-10-2-15 1.6V29c5-3.4 10-3.8 15-1.6V9Z"
        fill="#FBF7EE"
        stroke="#23201C"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path d="M20 10.8v17.8" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
      <path d="M25 4.5h6.2V15L28.1 12.6 25 15V4.5Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
      <path d="M8 14.5c2.6-.5 5 .1 7 1.3M8 19.2c2.6-.5 5 .1 7 1.3" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

/** A stubby pencil drawn in ink, used as a desk prop. */
export function DeskPencil({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 180 26" className={className}>
      <g transform="rotate(-4 90 13)">
        <rect x="28" y="6" width="122" height="14" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="2" />
        <path d="M28 6 8 13l20 7V6Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" strokeLinejoin="round" />
        <path d="M16 10.6 8 13l8 2.4V10.6Z" fill="#23201C" />
        <rect x="147" y="6" width="15" height="14" rx="3" fill="#E9A9A0" stroke="#23201C" strokeWidth="2" />
        <path d="M28 11h119M28 15h119" stroke="#23201C" strokeWidth="0.9" opacity="0.28" />
        <rect x="140" y="6" width="7" height="14" fill="#BEB6AA" stroke="#23201C" strokeWidth="1.6" />
      </g>
    </svg>
  );
}
