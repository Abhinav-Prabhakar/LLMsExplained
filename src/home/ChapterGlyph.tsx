/** Tiny chapter marks for the contents list. 32×32, pen lines with a single touch of colour. */

export function ChapterGlyph({ icon }: { icon: string }) {
  const common = {
    viewBox: "0 0 32 32",
    className: "chapter-glyph",
    "aria-hidden": true as const,
    focusable: "false" as const,
  };

  switch (icon) {
    case "hook":
      return (
        <svg {...common}>
          <path d="M21 5v13.5a6.5 6.5 0 0 1-13 0V15" fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" />
          <path d="M8 15v-4M5.5 12.5 8 15l2.5-2.5" fill="none" stroke="#C8462F" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="21" cy="5" r="2.2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.6" />
        </svg>
      );
    case "tokens":
      return (
        <svg {...common}>
          <rect x="4" y="11" width="9" height="10" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
          <rect x="19" y="11" width="9" height="10" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
          <path d="M16 6v20" stroke="#C8462F" strokeWidth="1.8" strokeDasharray="2.5 3" strokeLinecap="round" />
        </svg>
      );
    case "meaning":
      return (
        <svg {...common}>
          <path d="M5 26V6M5 26h22" fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M8 22 14 13" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" />
          <circle cx="14" cy="13" r="3.6" fill="#C8462F" stroke="#23201C" strokeWidth="1.6" />
          <circle cx="23" cy="9" r="2.6" fill="#F6D64A" stroke="#23201C" strokeWidth="1.6" />
          <circle cx="23" cy="20" r="2.4" fill="#BFE3C6" stroke="#23201C" strokeWidth="1.6" />
        </svg>
      );
    case "qk":
      return (
        <svg {...common}>
          <path d="M4 6h13v9H10l-3.5 3v-3H4V6Z" fill="#FBF7EE" stroke="#2F5D8C" strokeWidth="1.9" strokeLinejoin="round" />
          <text x="10.5" y="13.5" textAnchor="middle" className="font-title" fontSize="11" fontWeight="600" fill="#2F5D8C">
            ?
          </text>
          <path d="M19 17h9l2 5-2 5h-9l-2-5 2-5Z" fill="#FBF7EE" stroke="#C8462F" strokeWidth="1.9" strokeLinejoin="round" />
          <circle cx="20.5" cy="22" r="1.5" fill="#C8462F" />
        </svg>
      );
    case "spotlight":
      return (
        <svg {...common}>
          <rect x="6" y="16" width="20" height="8" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
          <path d="M16 12V4M8 13.5 5 8M24 13.5 27 8" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" />
          <circle cx="16" cy="7" r="2.4" fill="#C8462F" stroke="#23201C" strokeWidth="1.5" />
        </svg>
      );
    case "mixing":
      return (
        <svg {...common}>
          <circle cx="12" cy="13" r="7" fill="#F6D64A" opacity=".8" stroke="#23201C" strokeWidth="1.8" />
          <circle cx="20" cy="13" r="7" fill="#8EC5E8" opacity=".7" stroke="#23201C" strokeWidth="1.8" />
          <circle cx="16" cy="20" r="7" fill="#C8462F" opacity=".62" stroke="#23201C" strokeWidth="1.8" />
        </svg>
      );
    case "heads":
      return (
        <svg {...common}>
          <path d="M10 10c7 2 12 2 19 0M10 10c2 7 2 12 0 19M29 10c-2 7-2 12 0 19" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
          <circle cx="10" cy="10" r="4" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
          <circle cx="29" cy="10" r="4" fill="#F4A3B8" stroke="#23201C" strokeWidth="1.8" />
          <circle cx="10" cy="29" r="4" fill="#8EC5E8" stroke="#23201C" strokeWidth="1.8" />
          <circle cx="29" cy="29" r="4" fill="#C2B0E6" stroke="#23201C" strokeWidth="1.8" />
        </svg>
      );
    case "build":
      return (
        <svg {...common}>
          <rect x="7" y="4" width="18" height="24" rx="2.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" />
          <path d="m11 10 2.4 2.6L18 8M11 17h10M11 22h6" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <path d="m11 10 2.4 2.6L18 8" fill="none" stroke="#C8462F" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    default:
      return null;
  }
}
