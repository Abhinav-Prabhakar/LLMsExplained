import type { ComponentType } from "react";
import Ch1_0FillBlank from "./chapters/lesson1/Ch1_0FillBlank";
import Ch1_1WordPiece from "./chapters/lesson1/Ch1_1WordPiece";
import Ch1_2OneSequence from "./chapters/lesson1/Ch1_2OneSequence";
import Ch1_3Blueprint from "./chapters/lesson1/Ch1_3Blueprint";
import Ch2_0Sum from "./chapters/lesson2/Ch2_0Sum";
import Ch2_1LayerNorm from "./chapters/lesson2/Ch2_1LayerNorm";
import Ch2_2Masking from "./chapters/lesson2/Ch2_2Masking";
import Ch2_3Padding from "./chapters/lesson2/Ch2_3Padding";
import Ch3_0Qkv from "./chapters/lesson3/Ch3_0Qkv";
import Ch3_1Scores from "./chapters/lesson3/Ch3_1Scores";
import Ch3_2Heads from "./chapters/lesson3/Ch3_2Heads";
import Ch3_3InNumpy from "./chapters/lesson3/Ch3_3InNumpy";
import Ch4_0Gelu from "./chapters/lesson4/Ch4_0Gelu";
import Ch4_1Block from "./chapters/lesson4/Ch4_1Block";
import Ch4_2Output from "./chapters/lesson4/Ch4_2Output";
import Ch4_3DryRun from "./chapters/lesson4/Ch4_3DryRun";
import Ch5_0Loss from "./chapters/lesson5/Ch5_0Loss";
import Ch5_1TieBack from "./chapters/lesson5/Ch5_1TieBack";
import Ch5_2Optimizer from "./chapters/lesson5/Ch5_2Optimizer";
import Ch5_3Train from "./chapters/lesson5/Ch5_3Train";
import Ch6_0Classify from "./chapters/lesson6/Ch6_0Classify";
import Ch6_1Pairs from "./chapters/lesson6/Ch6_1Pairs";
import Ch6_2Scale from "./chapters/lesson6/Ch6_2Scale";
import Ch6_3OnePage from "./chapters/lesson6/Ch6_3OnePage";

/** Registry for the 24 bert chapters. */
const VIEWS: Record<string, ComponentType> = {
  "1-0": Ch1_0FillBlank,
  "1-1": Ch1_1WordPiece,
  "1-2": Ch1_2OneSequence,
  "1-3": Ch1_3Blueprint,
  "2-0": Ch2_0Sum,
  "2-1": Ch2_1LayerNorm,
  "2-2": Ch2_2Masking,
  "2-3": Ch2_3Padding,
  "3-0": Ch3_0Qkv,
  "3-1": Ch3_1Scores,
  "3-2": Ch3_2Heads,
  "3-3": Ch3_3InNumpy,
  "4-0": Ch4_0Gelu,
  "4-1": Ch4_1Block,
  "4-2": Ch4_2Output,
  "4-3": Ch4_3DryRun,
  "5-0": Ch5_0Loss,
  "5-1": Ch5_1TieBack,
  "5-2": Ch5_2Optimizer,
  "5-3": Ch5_3Train,
  "6-0": Ch6_0Classify,
  "6-1": Ch6_1Pairs,
  "6-2": Ch6_2Scale,
  "6-3": Ch6_3OnePage,
};

export function getBertView(lesson: number, chapter: number): ComponentType {
  return VIEWS[`${lesson}-${chapter}`];
}
