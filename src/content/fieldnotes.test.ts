import { describe, expect, it } from "vitest";
import { FIELD_BOOKS, getFieldBook, getFieldChapter } from "./fieldnotes";
import { bookHash, parseRoute } from "../lib/route";

describe("Field Notes Books 02–07 catalogue", () => {
  it("has six books of eight chapters with usable edge tabs", () => {
    expect(FIELD_BOOKS.map((b) => b.id)).toEqual([
      "embeddings",
      "block",
      "training",
      "sampling",
      "alignment",
      "capstone",
    ]);
    expect(FIELD_BOOKS.map((b) => b.book)).toEqual(["02", "03", "04", "05", "06", "07"]);

    for (const book of FIELD_BOOKS) {
      expect(book.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
      for (const ch of book.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(11);
        expect(ch.title.length).toBeGreaterThan(8);
        expect(ch.intro.length).toBeGreaterThan(12);
        expect(parseRoute(bookHash(book.id, ch.num))).toEqual({
          kind: "book",
          book: book.id,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first book or chapter for out-of-range lookups", () => {
    expect(getFieldBook("capstone").book).toBe("07");
    expect(getFieldChapter("block", 99).num).toBe(0);
    expect(getFieldChapter("alignment", 7).tab).toBe("Assemble");
  });
});
