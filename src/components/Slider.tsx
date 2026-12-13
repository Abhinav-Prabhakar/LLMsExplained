interface SliderProps {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
  minLabel: string;
  maxLabel: string;
  valueText: string;
}

/** A labelled range slider with a live readout. Keyboard arrows work natively. */
export function Slider({ id, label, min, max, step, value, onChange, minLabel, maxLabel, valueText }: SliderProps) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-3">
        <label htmlFor={id} className="font-hand text-xl">
          {label}
        </label>
        <output htmlFor={id} className="font-hand text-xl tabular-nums text-pen-blue">
          {valueText}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={valueText}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-8 w-full"
      />
      <div className="flex justify-between text-base text-pencil">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
    </div>
  );
}
