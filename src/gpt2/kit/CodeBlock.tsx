import { Fragment, useEffect, useRef, useState, type CSSProperties } from "react";
import { tokenizePythonLine } from "./python";

interface CodeBlockProps {
  code: string;
  /** File name shown on the slip's tab, e.g. "attention.py". */
  label?: string;
  /** Interactive "code walker" mode: a line can be active and clicked. */
  activeLine?: number | null;
  onLineClick?: (line: number) => void;
  /** Static emphasis lines when the slip is not interactive. */
  highlightLines?: number[];
  /** Optional printed output strip under the code. */
  output?: string;
  className?: string;
  /** Hide the filename tab / copy button for an inline slip. */
  bare?: boolean;
  style?: CSSProperties;
}

/**
 * A taped-in code slip. No framed panel, no window chrome: just a ruled sheet of
 * paper with a filename tab, line numbers, and a quiet copy button. In walker
 * mode every line becomes a button so keyboard users can step through the code.
 */
export function CodeBlock({
  code,
  label = "python",
  activeLine = null,
  onLineClick,
  highlightLines = [],
  output,
  className = "",
  bare = false,
  style,
}: CodeBlockProps) {
  const lines = code.replace(/\n+$/, "").split("\n");
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    []
  );

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const interactive = typeof onLineClick === "function";
  const emphasis = new Set(highlightLines);

  return (
    <figure className={`code-slip${activeLine !== null ? " has-active" : ""} ${className}`.trim()} style={style}>
      {!bare && (
        <figcaption className="code-slip-head">
          <span className="code-slip-label">{label}</span>
          <button
            type="button"
            className="code-copy"
            onClick={copy}
            aria-label={copied ? "Code copied" : `Copy ${label}`}
            title={copied ? "Copied" : "Copy code"}
          >
            {copied ? "copied" : "copy"}
          </button>
        </figcaption>
      )}
      <div className="code-slip-body" role={interactive ? "group" : undefined} aria-label={interactive ? `${label} — pick a line` : undefined}>
        {lines.map((line, i) => {
          const n = i + 1;
          const isActive = activeLine === n;
          const isEmphasis = emphasis.has(n);
          const content = (
            <>
              <span className="code-ln" aria-hidden="true">
                {n}
              </span>
              <code className="code-text">
                {tokenizePythonLine(line).length === 0 ? (
                  " "
                ) : (
                  tokenizePythonLine(line).map((tok, j) => (
                    <Fragment key={j}>
                      <span className={`py-${tok.kind}`}>{tok.text}</span>
                    </Fragment>
                  ))
                )}
              </code>
            </>
          );

          if (interactive) {
            return (
              <button
                key={n}
                type="button"
                className={`code-line code-line-btn${isActive ? " is-active" : ""}${isEmphasis ? " is-marked" : ""}`}
                aria-pressed={isActive}
                aria-label={`Line ${n}: ${line.trim() || "blank"}`}
                onClick={() => onLineClick?.(n)}
              >
                {content}
              </button>
            );
          }

          return (
            <div key={n} className={`code-line${isActive || isEmphasis ? " is-active" : ""}`}>
              {content}
            </div>
          );
        })}
      </div>
      {output && (
        <div className="code-output" aria-label="Output">
          <span className="code-output-tag">out</span>
          <pre>{output}</pre>
        </div>
      )}
    </figure>
  );
}
