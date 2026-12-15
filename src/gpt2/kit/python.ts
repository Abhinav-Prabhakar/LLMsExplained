// A tiny dependency-free Python highlighter for the code slips in the GPT-2 course.
// It tokenises one line at a time; good enough for short NumPy snippets and easy to test.

export type PyTokenKind = "plain" | "kw" | "def" | "builtin" | "str" | "num" | "comment" | "op" | "punct";

export interface PyToken {
  text: string;
  kind: PyTokenKind;
}

const KEYWORDS = new Set([
  "def",
  "return",
  "for",
  "in",
  "if",
  "else",
  "elif",
  "while",
  "import",
  "from",
  "as",
  "class",
  "with",
  "not",
  "and",
  "or",
  "is",
  "lambda",
  "assert",
  "pass",
  "break",
  "continue",
  "yield",
  "None",
  "True",
  "False",
  "try",
  "except",
  "finally",
  "raise",
  "del",
  "global",
]);

const BUILTINS = new Set([
  "np",
  "range",
  "len",
  "print",
  "enumerate",
  "zip",
  "sum",
  "max",
  "min",
  "abs",
  "int",
  "float",
  "list",
  "dict",
  "tuple",
  "set",
  "bool",
  "bytes",
  "str",
  "isinstance",
  "sorted",
  "reversed",
  "open",
  "math",
  "re",
]);

const isIdentStart = (c: string) => /[A-Za-z_]/.test(c);
const isIdent = (c: string) => /[A-Za-z0-9_]/.test(c);
const isDigit = (c: string) => /[0-9]/.test(c);

/** Split one line of Python into coloured tokens. */
export function tokenizePythonLine(line: string): PyToken[] {
  const out: PyToken[] = [];
  let i = 0;
  let lastWord = "";

  const push = (text: string, kind: PyTokenKind) => {
    if (!text) return;
    const prev = out[out.length - 1];
    if (prev && prev.kind === kind && kind === "plain") prev.text += text;
    else out.push({ text, kind });
  };

  while (i < line.length) {
    const c = line[i];

    if (c === "#") {
      push(line.slice(i), "comment");
      break;
    }

    if (c === " " || c === "\t") {
      push(c, "plain");
      i += 1;
      continue;
    }

    if (c === '"' || c === "'") {
      const quote = c;
      let j = i + 1;
      while (j < line.length) {
        if (line[j] === "\\") {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      push(line.slice(i, j), "str");
      lastWord = "";
      i = j;
      continue;
    }

    if (isDigit(c) || (c === "." && isDigit(line[i + 1] ?? ""))) {
      const m = line.slice(i).match(/^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/);
      const text = m ? m[0] : c;
      push(text, "num");
      lastWord = "";
      i += text.length;
      continue;
    }

    if (isIdentStart(c)) {
      let j = i + 1;
      while (j < line.length && isIdent(line[j])) j += 1;
      const word = line.slice(i, j);
      let kind: PyTokenKind = "plain";
      if (KEYWORDS.has(word)) kind = "kw";
      else if (lastWord === "def" || lastWord === "class") kind = "def";
      else if (BUILTINS.has(word)) kind = "builtin";
      push(word, kind);
      lastWord = word;
      i = j;
      continue;
    }

    if ("+-*/@=<>!&|^~:%".includes(c)) {
      push(c, "op");
      lastWord = "";
      i += 1;
      continue;
    }

    push(c, "punct");
    lastWord = "";
    i += 1;
  }

  return out;
}
