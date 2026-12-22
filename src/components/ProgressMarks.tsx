/** Small hand-drawn read tick used beside visited chapters and finished lessons. */
export function ReadTick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`read-tick${className ? ` ${className}` : ""}`}
      viewBox="0 0 16 16"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="8" cy="8" r="6.4" />
      <path d="m4.7 8.2 2.2 2.2 4.3-4.7" />
    </svg>
  );
}
