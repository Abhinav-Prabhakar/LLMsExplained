// Small pen-drawn tool icons. All are decorative: the visible label or aria-label carries the meaning.

interface IconProps {
  className?: string;
}

export function ScissorsIcon({ className = "h-8 w-10" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 40 30" className={className}>
      <g fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M10.5 20.4 22 15l15-7.5M10.5 9.6 22 15l15 7.5" />
        <circle cx="6.4" cy="22" r="4.3" fill="#FBF7EE" />
        <circle cx="6.4" cy="8" r="4.3" fill="#FBF7EE" />
      </g>
      <circle cx="22" cy="15" r="1.5" fill="#23201C" />
    </svg>
  );
}

export function TapeIcon({ className = "h-8 w-10" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 40 30" className={className}>
      <g stroke="#23201C" strokeLinejoin="round">
        <circle cx="12" cy="10" r="8.2" fill="#F6D64A" strokeWidth="2" />
        <circle cx="12" cy="10" r="3.1" fill="#FBF7EE" strokeWidth="1.6" />
        <path d="M9 17.4 35.5 25l1.4-5.3-26.4-7.5" fill="#FBF7EE" strokeWidth="1.8" />
      </g>
      <path d="m16.5 17.6 1-2.2M22.5 19.3l1-2.2M28.5 21l1-2.2" stroke="#C8462F" strokeWidth="1.7" strokeLinecap="round" />
    </svg>
  );
}

export function PrinterIcon({ className = "h-8 w-10" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 40 32" className={className}>
      <g fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 12V5h16v7" fill="#FBF7EE" />
        <rect x="5" y="12" width="30" height="12" rx="3" fill="#F6D64A" />
        <path d="M12 24h16v6H12z" fill="#FBF7EE" />
        <path d="M19 18h7" stroke="#2F5D8C" />
      </g>
      <circle cx="10" cy="16" r="1.4" fill="#23201C" />
    </svg>
  );
}

export function EyeIcon({ className = "h-6 w-8" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 36 24" className={className}>
      <path
        d="M3 12c4.5-6.5 10-9.5 15-9.5S28.5 5.5 33 12c-4.5 6.5-10 9.5-15 9.5S7.5 18.5 3 12Z"
        fill="#FBF7EE"
        stroke="#23201C"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <circle cx="18" cy="12" r="4.6" fill="#2F5D8C" stroke="#23201C" strokeWidth="1.8" />
      <circle cx="16.4" cy="10.4" r="1.4" fill="#FBF7EE" />
    </svg>
  );
}

/** Folder-tab doodles for the build-it chapter: order arrows, recap note, cheat-sheet page. */
export function OrderIcon({ className = "h-6 w-7" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 32 26" className={className}>
      <g fill="none" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M6 4h13M6 10h9M6 16h11" />
        <path d="M23 21V6m-4 4 4-4 4 4" stroke="#2F5D8C" />
      </g>
      <circle cx="4" cy="4" r="1.4" fill="#C8462F" />
      <circle cx="4" cy="10" r="1.4" fill="#C8462F" />
      <circle cx="4" cy="16" r="1.4" fill="#C8462F" />
    </svg>
  );
}

export function RecapIcon({ className = "h-6 w-7" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 32 26" className={className}>
      <path d="M7 3h19v18H17l-5 4v-4H7V3Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.9" strokeLinejoin="round" />
      <path d="M12.2 9.4c.2-1.6 1.4-2.6 3.2-2.5 1.6.1 2.7 1.1 2.7 2.5 0 1.9-2.5 2.1-2.9 3.9M15.1 16.2v.4" fill="none" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" />
    </svg>
  );
}

export function SheetIcon({ className = "h-6 w-7" }: IconProps) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 32 26" className={className}>
      <path d="M8 3h12l5 5v15H8V3Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" strokeLinejoin="round" />
      <path d="M20 3v5h5" fill="none" stroke="#23201C" strokeWidth="1.7" strokeLinejoin="round" />
      <path d="M12 12h9M12 16h6" stroke="#2F5D8C" strokeWidth="1.8" strokeLinecap="round" />
      <path d="M12 8.5h5" stroke="#C8462F" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}
