/**
 * How every notebook in the series works, told with three bookish props instead of paragraphs:
 * a lift-the-flap guess, a paper volvelle to turn, and a pocket that keeps the cheat-sheet page.
 */
export function Method() {
  return (
    <section id="method" aria-labelledby="method-title" className="home-section method-section">
      <div className="section-head">
        <h2 id="method-title" className="section-title">
          How each book works
        </h2>
      </div>

      <ul className="method-grid">
        <li className="method-item">
          <div className="method-stage">
            <svg viewBox="0 0 220 120" className="method-art method-flap" aria-hidden="true" focusable="false">
              <rect x="30" y="14" width="160" height="92" rx="5" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
              <path d="M58 106V96M162 106V96" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" opacity=".45" />
              <text x="112" y="80" textAnchor="middle" className="font-title" fontSize="42" fontWeight="600" fill="#2F5D8C">
                ?
              </text>
              <path className="m-flap-line" d="M76 92h64" stroke="#2F5D8C" strokeWidth="2.6" strokeLinecap="round" pathLength="1" />
              <path
                className="m-flap-check"
                d="m148 94 4.5 4.5 8-10"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                pathLength="1"
              />
              <g className="m-flap">
                <path d="M30 14h160v38c-42 9-118 9-160 0Z" fill="#F4EEE0" stroke="#23201C" strokeWidth="2.2" strokeLinejoin="round" />
                <path d="M48 30c18-3 32-3 46 0M130 30c14-2 28-2 40 0" stroke="#6E675E" strokeWidth="2" strokeLinecap="round" opacity=".55" />
                <text x="110" y="43" textAnchor="middle" className="font-title" fontSize="21" fontWeight="600" fill="#23201C">
                  guess
                </text>
              </g>
            </svg>
          </div>
          <p className="method-label">Predict, then lift</p>
        </li>

        <li className="method-item">
          <div className="method-stage">
            <svg viewBox="0 0 220 120" className="method-art method-turn" aria-hidden="true" focusable="false">
              <rect x="24" y="14" width="160" height="92" rx="5" fill="#FBF7EE" stroke="#23201C" strokeWidth="2.2" />
              <path d="M24 64h160M24 86h160" stroke="#6E675E" strokeWidth="1" opacity=".22" />
              <g className="m-tab">
                <path d="M174 34h30v27h-30" fill="#F6D64A" stroke="#23201C" strokeWidth="2" strokeLinejoin="round" />
                <path d="M183 44h11M183 50h11" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
              </g>
              <g className="m-dial">
                <circle cx="84" cy="60" r="31" fill="#F4EEE0" stroke="#23201C" strokeWidth="2.2" />
                <circle cx="84" cy="60" r="23" fill="none" stroke="#6E675E" strokeWidth="1.3" strokeDasharray="3 4" />
                <path d="M84 36v9M84 75v9M60 60h9M99 60h9" stroke="#6E675E" strokeWidth="2" strokeLinecap="round" />
                <path d="M84 60 107 47" stroke="#2F5D8C" strokeWidth="2.8" strokeLinecap="round" />
                <circle cx="84" cy="60" r="5" fill="#F6D64A" stroke="#23201C" strokeWidth="2" />
              </g>
              <rect x="74" y="52" width="20" height="13" rx="3" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
              <path d="M72 72h24" stroke="#2F5D8C" strokeWidth="2.4" strokeLinecap="round" opacity=".7" />
              <path d="M134 38h26M134 46h18" stroke="#6E675E" strokeWidth="2.2" strokeLinecap="round" opacity=".5" />
              <path
                className="m-drag"
                d="M122 100c14-9 25-19 31-33"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2"
                strokeDasharray="4 4"
                strokeLinecap="round"
              />
              <path d="m146 66 6 1-3 5" fill="none" stroke="#C8462F" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <p className="method-label">Turn, drag, play</p>
        </li>

        <li className="method-item">
          <div className="method-stage">
            <svg viewBox="0 0 220 120" className="method-art method-keep" aria-hidden="true" focusable="false">
              <g className="m-card">
                <path d="M156 8v34l7-5 7 5V8Z" fill="#C8462F" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
                <path d="M58 10h104a3 3 0 0 1 3 3v80H55V13a3 3 0 0 1 3-3Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" />
                <path d="M70 30h62M70 48h74M70 66h52" stroke="#F6D64A" strokeWidth="10" strokeLinecap="round" opacity=".9" />
                <path d="M70 30h58M70 48h56M70 66h38" stroke="#23201C" strokeWidth="1.7" strokeLinecap="round" opacity=".6" />
                <path d="M148 10h17v17Z" fill="#E7D9BE" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
              </g>
              <path
                d="M36 60l74 19 74-19v44a4 4 0 0 1-4 4H40a4 4 0 0 1-4-4Z"
                fill="#E7C98C"
                stroke="#23201C"
                strokeWidth="2.2"
                strokeLinejoin="round"
              />
              <path d="M48 70 110 86 172 70" fill="none" stroke="#8C6A3A" strokeWidth="1.5" strokeDasharray="4 4" opacity=".75" />
              <path d="M52 102h28M140 102h28" stroke="#8C6A3A" strokeWidth="1.5" strokeDasharray="4 4" opacity=".6" strokeLinecap="round" />
            </svg>
          </div>
          <p className="method-label">Keep the page</p>
        </li>
      </ul>
    </section>
  );
}
