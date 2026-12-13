interface ToggleProps {
  id: string;
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  offText: string;
  onText: string;
}

/** A light-switch toggle. Both states are written out in text, so meaning never depends on colour alone. */
export function Toggle({ id, label, checked, onChange, offText, onText }: ToggleProps) {
  return (
    <div className="flex flex-wrap items-center gap-3 font-hand text-xl">
      <span className={checked ? "text-pencil" : "font-bold"}>{offText}</span>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={`${label}: ${checked ? onText : offText}`}
        onClick={() => onChange(!checked)}
        className={`relative h-8 w-16 shrink-0 rounded-full border-2 border-ink transition-colors duration-200 ${
          checked ? "bg-highlight" : "bg-paper"
        }`}
      >
        <span
          aria-hidden="true"
          className={`absolute top-[3px] h-5 w-5 rounded-full bg-ink transition-transform duration-200 ${
            checked ? "translate-x-[34px]" : "translate-x-[3px]"
          }`}
        />
      </button>
      <span className={checked ? "font-bold" : "text-pencil"}>{onText}</span>
    </div>
  );
}
