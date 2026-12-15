import { describe, expect, it } from "vitest";
import { tokenizePythonLine } from "./python";

function kinds(line: string) {
  return tokenizePythonLine(line)
    .filter((t) => t.kind !== "plain")
    .map((t) => `${t.kind}:${t.text}`);
}

describe("tokenizePythonLine", () => {
  it("marks keywords, builtins and function names", () => {
    expect(kinds("def softmax(x):")).toEqual([
      "kw:def",
      "def:softmax",
      "punct:(",
      "punct:)",
      "op::",
    ]);
    expect(kinds("return np.exp(x)")).toEqual([
      "kw:return",
      "builtin:np",
      "punct:.",
      "punct:(",
      "punct:)",
    ]);
  });

  it("keeps comments and strings intact, including # inside strings", () => {
    expect(kinds('label = "a # b"  # note')).toEqual([
      "op:=",
      "str:\"a # b\"",
      "comment:# note",
    ]);
    expect(kinds("# whole line")).toEqual(["comment:# whole line"]);
  });

  it("handles numbers and operators", () => {
    expect(kinds("eps = 1e-5")).toEqual(["op:=", "num:1e-5"]);
    expect(kinds("x @ w.T / 8")).toEqual(["op:@", "punct:.", "op:/", "num:8"]);
  });
});
