import type { ComponentType } from "react";
import Ch1_0NextToken from "./chapters/lesson1/Ch1_0NextToken";
import Ch1_1Bpe from "./chapters/lesson1/Ch1_1Bpe";
import Ch1_2Tensors from "./chapters/lesson1/Ch1_2Tensors";
import Ch1_3Blueprint from "./chapters/lesson1/Ch1_3Blueprint";
import Ch2_0Lookup from "./chapters/lesson2/Ch2_0Lookup";
import Ch2_1Position from "./chapters/lesson2/Ch2_1Position";
import Ch2_2Norm from "./chapters/lesson2/Ch2_2Norm";
import Ch2_3Residual from "./chapters/lesson2/Ch2_3Residual";
import Ch3_0Qkv from "./chapters/lesson3/Ch3_0Qkv";
import Ch3_1Mask from "./chapters/lesson3/Ch3_1Mask";
import Ch3_2Heads from "./chapters/lesson3/Ch3_2Heads";
import Ch3_3InNumpy from "./chapters/lesson3/Ch3_3InNumpy";
import Ch4_0Gelu from "./chapters/lesson4/Ch4_0Gelu";
import Ch4_1Block from "./chapters/lesson4/Ch4_1Block";
import Ch4_2TieHead from "./chapters/lesson4/Ch4_2TieHead";
import Ch4_3DryRun from "./chapters/lesson4/Ch4_3DryRun";
import Ch5_0Loss from "./chapters/lesson5/Ch5_0Loss";
import Ch5_1Backprop from "./chapters/lesson5/Ch5_1Backprop";
import Ch5_2AdamW from "./chapters/lesson5/Ch5_2AdamW";
import Ch5_3Train from "./chapters/lesson5/Ch5_3Train";
import Ch6_0Sampling from "./chapters/lesson6/Ch6_0Sampling";
import Ch6_1KvCache from "./chapters/lesson6/Ch6_1KvCache";
import Ch6_2Scale from "./chapters/lesson6/Ch6_2Scale";
import Ch6_3OnePage from "./chapters/lesson6/Ch6_3OnePage";

/**
 * Registry for the 24 GPT-2 chapters. Entries are added as each lesson lands;
 * any slot not yet registered shows a quiet placeholder.
 */
function Placeholder({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <p className="font-hand text-xl text-pencil">
      Lesson {lesson}, chapter {chapter} — coming off the press.
    </p>
  );
}

const VIEWS: Record<string, ComponentType> = {
  "1-0": Ch1_0NextToken,
  "1-1": Ch1_1Bpe,
  "1-2": Ch1_2Tensors,
  "1-3": Ch1_3Blueprint,
  "2-0": Ch2_0Lookup,
  "2-1": Ch2_1Position,
  "2-2": Ch2_2Norm,
  "2-3": Ch2_3Residual,
  "3-0": Ch3_0Qkv,
  "3-1": Ch3_1Mask,
  "3-2": Ch3_2Heads,
  "3-3": Ch3_3InNumpy,
  "4-0": Ch4_0Gelu,
  "4-1": Ch4_1Block,
  "4-2": Ch4_2TieHead,
  "4-3": Ch4_3DryRun,
  "5-0": Ch5_0Loss,
  "5-1": Ch5_1Backprop,
  "5-2": Ch5_2AdamW,
  "5-3": Ch5_3Train,
  "6-0": Ch6_0Sampling,
  "6-1": Ch6_1KvCache,
  "6-2": Ch6_2Scale,
  "6-3": Ch6_3OnePage,
};

export function getGpt2View(lesson: number, chapter: number): ComponentType {
  return VIEWS[`${lesson}-${chapter}`] ?? (() => <Placeholder lesson={lesson} chapter={chapter} />);
}
