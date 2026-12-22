import { seriesChangeFor } from "../content/seriesChanges";

/**
 * Lesson-1 "what changed since the previous course" slip, rendered by the
 * generic BuildCourse shell above the first chapter of every course.
 */
export function SeriesBridge({ course }: { course: string }) {
  const change = seriesChangeFor(course);
  if (!change) return null;
  const isStart = change.from === null;
  const label = isStart ? "Series start" : "Series stitch";

  return (
    <aside className="series-bridge" data-bridge={`${change.from ?? "start"}-to-${change.course}`}>
      <span aria-hidden="true" className="series-bridge-tape" />
      <div className="series-bridge-top">
        <span className="series-bridge-kicker">{label}</span>
        <span className="series-bridge-route" aria-label={`${change.route.join(" to ")}`}>
          {change.route.map((name, index) => (
            <span key={name} className="series-bridge-route-step">
              {index > 0 ? (
                <svg aria-hidden="true" focusable="false" viewBox="0 0 26 12" className="series-bridge-arrow">
                  <path
                    d="M1 6h22M18 1.5 23 6l-5 4.5"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              ) : null}
              <span>{name}</span>
            </span>
          ))}
        </span>
      </div>

      <h2 className="series-bridge-title">{change.title}</h2>
      <p className="series-bridge-lead">{change.lead}</p>

      <dl className="series-bridge-facts">
        {change.facts.map((fact) => (
          <div key={fact.label} className="series-bridge-fact">
            <dt>{fact.label}</dt>
            <dd>{fact.value}</dd>
          </div>
        ))}
      </dl>

      <p className="series-bridge-carry">
        <span className="series-bridge-carry-label">{change.carryLabel}:</span> {change.carry}
      </p>
    </aside>
  );
}
