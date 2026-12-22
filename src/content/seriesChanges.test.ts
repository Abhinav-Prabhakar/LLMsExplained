import { describe, expect, it } from "vitest";
import { SERIES_CHANGES, seriesChangeFor } from "./seriesChanges";

describe("Building LLM series bridge notes", () => {
  it("covers all six courses in series order", () => {
    expect(SERIES_CHANGES.map((entry) => entry.course)).toEqual([
      "gpt2",
      "llama3",
      "bert",
      "mixtral",
      "qwen",
      "gemma",
    ]);
    for (const id of ["gpt2", "llama3", "bert", "mixtral", "qwen", "gemma"]) {
      expect(seriesChangeFor(id)).toBeDefined();
    }
    expect(seriesChangeFor("nope")).toBeUndefined();
  });

  it("forms a single chain from GPT-2 through Gemma 2", () => {
    expect(SERIES_CHANGES[0].from).toBeNull();
    expect(SERIES_CHANGES.map((entry) => entry.from)).toEqual([
      null,
      "gpt2",
      "llama3",
      "bert",
      "mixtral",
      "qwen",
    ]);
    for (const entry of SERIES_CHANGES.slice(1)) {
      expect(entry.title.startsWith("What changed since ")).toBe(true);
      expect(entry.route).toHaveLength(2);
    }
    expect(SERIES_CHANGES[0].title.startsWith("Start here")).toBe(true);
  });

  it("keeps every bridge concrete and free of emoji", () => {
    for (const entry of SERIES_CHANGES) {
      expect(entry.lead.length).toBeGreaterThan(60);
      expect(entry.facts.length).toBeGreaterThanOrEqual(4);
      expect(entry.facts.length).toBeLessThanOrEqual(6);
      expect(entry.carry.length).toBeGreaterThan(30);
      for (const fact of entry.facts) {
        expect(fact.label.length).toBeGreaterThan(2);
        expect(fact.value.length).toBeGreaterThan(8);
        expect(fact.value).not.toMatch(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u);
      }
      expect(entry.lead).not.toMatch(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u);
    }
  });

  it("locks the headline parameter counts used on the homepage poster", () => {
    const text = (id: string) => JSON.stringify(seriesChangeFor(id));
    expect(text("llama3")).toContain("8,030,261,248");
    expect(text("bert")).toContain("110,106,428");
    expect(text("mixtral")).toContain("46,702,792,704");
    expect(text("mixtral")).toContain("12,879,925,248");
    expect(text("qwen")).toContain("7,615,616,512");
    expect(text("qwen")).toContain("125,504");
    expect(text("gemma")).toContain("2,614,341,888");
    expect(text("gemma")).toContain("139,840");
  });
});
