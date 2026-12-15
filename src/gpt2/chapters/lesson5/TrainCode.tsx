import { Fragment, useEffect, useRef } from "react";
import { tokenizePythonLine } from "../../kit/python";
import { TAB_LINES, TRAIN_OUT, TRAIN_PY, TRAIN_TABS, type TrainTabId } from "./snippets";
import type { TrainTab } from "./trainTypes";

const CODE_LINES = TRAIN_PY.replace(/\n+$/, "")
  .split("\n")
  .map((line) => ({
    line,
    tokens: tokenizePythonLine(line),
  }));

interface TrainCodeProps {
  activeTab: TrainTab;
  onTabClick: (tab: TrainTabId) => void;
  reduced: boolean;
}

export function TrainCode({ activeTab, onTabClick, reduced }: TrainCodeProps) {
  const vpRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!activeTab) return;
    const vp = vpRef.current;
    if (!vp) return;
    const firstLine = TAB_LINES[activeTab][0];
    const raf = window.requestAnimationFrame(() => {
      const line = vp.querySelector<HTMLElement>(`[data-line="${firstLine}"]`);
      if (!line) return;
      const top = Math.max(0, line.offsetTop - 10);
      if (reduced) vp.scrollTop = top;
      else vp.scrollTo({ top, behavior: "smooth" });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [activeTab, reduced]);

  return (
    <figure className="l5-tr-codeslip">
      <figcaption className="l5-tr-codehead">
        <span className="l5-tr-codetitle">train.py · the loop</span>
        <span className="l5-tr-codehint">scroll for the rest of the loop</span>
      </figcaption>

      <div className="l5-tr-codebody">
        <div className="l5-tr-tabs" role="group" aria-label="Highlight training loop stages">
          {TRAIN_TABS.map((tab) => {
            const pressed = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                className={`l5-tr-tab${pressed ? " is-active" : ""}${tab.id === "step" ? " is-step" : ""}`}
                aria-pressed={pressed}
                aria-controls="train-code-viewport"
                onClick={() => onTabClick(tab.id)}
              >
                <span className="l5-tr-tabmain">
                  <span className="l5-tr-tabnum">{tab.num}</span>
                  <span className="l5-tr-tablabel">{tab.label}</span>
                </span>
                {tab.id === "step" && <span className="l5-tr-tabsticky">same AdamW step as 5.2</span>}
              </button>
            );
          })}
        </div>

        <div className="l5-tr-codewrap">
          <div
            id="train-code-viewport"
            ref={vpRef}
            className="l5-tr-codeviewport"
            tabIndex={0}
            role="region"
            aria-label="training loop code"
          >
            <div className="l5-tr-codelines">
              {CODE_LINES.map((item, i) => {
                const n = i + 1;
                const hi = activeTab !== null && TAB_LINES[activeTab].includes(n);
                return (
                  <div key={n} data-line={n} className={`l5-tr-codeline${hi ? " is-hi" : ""}`}>
                    <span className="l5-tr-lineno" aria-hidden="true">
                      {n}
                    </span>
                    <code className="l5-tr-codetext">
                      {item.tokens.length === 0 ? (
                        " "
                      ) : (
                        item.tokens.map((tok, j) => (
                          <Fragment key={j}>
                            <span className={`py-${tok.kind}`}>{tok.text}</span>
                          </Fragment>
                        ))
                      )}
                    </code>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <div className="l5-tr-outstrip" aria-label="Expected output">
        <span className="l5-tr-outtag">out</span>
        <pre>{TRAIN_OUT}</pre>
      </div>
    </figure>
  );
}
