import type { ComponentType } from "react";
import type { BookId } from "../lib/route";
import B6Ch0 from "./alignment/Ch0";
import B6Ch1 from "./alignment/Ch1";
import B6Ch2 from "./alignment/Ch2";
import B6Ch3 from "./alignment/Ch3";
import B6Ch4 from "./alignment/Ch4";
import B6Ch5 from "./alignment/Ch5";
import B6Ch6 from "./alignment/Ch6";
import B6Ch7 from "./alignment/Ch7";
import B7Ch0 from "./capstone/Ch0";
import B7Ch1 from "./capstone/Ch1";
import B7Ch2 from "./capstone/Ch2";
import B7Ch3 from "./capstone/Ch3";
import B7Ch4 from "./capstone/Ch4";
import B7Ch5 from "./capstone/Ch5";
import B7Ch6 from "./capstone/Ch6";
import B7Ch7 from "./capstone/Ch7";
import B2Ch0 from "./embeddings/Ch0";
import B2Ch1 from "./embeddings/Ch1";
import B2Ch2 from "./embeddings/Ch2";
import B2Ch3 from "./embeddings/Ch3";
import B2Ch4 from "./embeddings/Ch4";
import B2Ch5 from "./embeddings/Ch5";
import B2Ch6 from "./embeddings/Ch6";
import B2Ch7 from "./embeddings/Ch7";
import B3Ch0 from "./block/Ch0";
import B3Ch1 from "./block/Ch1";
import B3Ch2 from "./block/Ch2";
import B3Ch3 from "./block/Ch3";
import B3Ch4 from "./block/Ch4";
import B3Ch5 from "./block/Ch5";
import B3Ch6 from "./block/Ch6";
import B3Ch7 from "./block/Ch7";
import B4Ch0 from "./training/Ch0";
import B4Ch1 from "./training/Ch1";
import B4Ch2 from "./training/Ch2";
import B4Ch3 from "./training/Ch3";
import B4Ch4 from "./training/Ch4";
import B4Ch5 from "./training/Ch5";
import B4Ch6 from "./training/Ch6";
import B4Ch7 from "./training/Ch7";
import B5Ch0 from "./sampling/Ch0";
import B5Ch1 from "./sampling/Ch1";
import B5Ch2 from "./sampling/Ch2";
import B5Ch3 from "./sampling/Ch3";
import B5Ch4 from "./sampling/Ch4";
import B5Ch5 from "./sampling/Ch5";
import B5Ch6 from "./sampling/Ch6";
import B5Ch7 from "./sampling/Ch7";

/**
 * Registry for the 48 Field Notes chapters in Books 02–07. Each entry is
 * added as its book lands; unused slots show a quiet placeholder so the shell
 * and router compile while the other books are being bound.
 */
function Placeholder({ book, chapter }: { book: string; chapter: number }) {
  return (
    <p className="font-hand text-xl text-pencil">
      Book {book}, chapter {chapter} — still at the bindery.
    </p>
  );
}

const VIEWS: Record<string, ComponentType> = {
  "embeddings-0": B2Ch0,
  "embeddings-1": B2Ch1,
  "embeddings-2": B2Ch2,
  "embeddings-3": B2Ch3,
  "embeddings-4": B2Ch4,
  "embeddings-5": B2Ch5,
  "embeddings-6": B2Ch6,
  "embeddings-7": B2Ch7,
  "block-0": B3Ch0,
  "block-1": B3Ch1,
  "block-2": B3Ch2,
  "block-3": B3Ch3,
  "block-4": B3Ch4,
  "block-5": B3Ch5,
  "block-6": B3Ch6,
  "block-7": B3Ch7,
  "training-0": B4Ch0,
  "training-1": B4Ch1,
  "training-2": B4Ch2,
  "training-3": B4Ch3,
  "training-4": B4Ch4,
  "training-5": B4Ch5,
  "training-6": B4Ch6,
  "training-7": B4Ch7,
  "sampling-0": B5Ch0,
  "sampling-1": B5Ch1,
  "sampling-2": B5Ch2,
  "sampling-3": B5Ch3,
  "sampling-4": B5Ch4,
  "sampling-5": B5Ch5,
  "sampling-6": B5Ch6,
  "sampling-7": B5Ch7,
  "alignment-0": B6Ch0,
  "alignment-1": B6Ch1,
  "alignment-2": B6Ch2,
  "alignment-3": B6Ch3,
  "alignment-4": B6Ch4,
  "alignment-5": B6Ch5,
  "alignment-6": B6Ch6,
  "alignment-7": B6Ch7,
  "capstone-0": B7Ch0,
  "capstone-1": B7Ch1,
  "capstone-2": B7Ch2,
  "capstone-3": B7Ch3,
  "capstone-4": B7Ch4,
  "capstone-5": B7Ch5,
  "capstone-6": B7Ch6,
  "capstone-7": B7Ch7,
};

export function getFieldView(book: BookId, chapter: number): ComponentType {
  return VIEWS[`${book}-${chapter}`] ?? (() => <Placeholder book={book} chapter={chapter} />);
}
