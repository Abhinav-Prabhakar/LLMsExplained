import type { ComponentType } from "react";
import Ch1_0NextToken from "./chapters/lesson1/Ch1_0NextToken";
import Ch1_1Catalog from "./chapters/lesson1/Ch1_1Catalog";
import Ch1_2Shapes from "./chapters/lesson1/Ch1_2Shapes";
import Ch1_3Blueprint from "./chapters/lesson1/Ch1_3Blueprint";
import Ch2_0Embedding from "./chapters/lesson2/Ch2_0Embedding";
import Ch2_1RmsNorm from "./chapters/lesson2/Ch2_1RmsNorm";
import Ch2_2RoPE from "./chapters/lesson2/Ch2_2RoPE";
import Ch2_3Sandwich from "./chapters/lesson2/Ch2_3Sandwich";
import Ch3_0Qkv from "./chapters/lesson3/Ch3_0Qkv";
import Ch3_1Windows from "./chapters/lesson3/Ch3_1Windows";
import Ch3_2Softcap from "./chapters/lesson3/Ch3_2Softcap";
import Ch3_3InNumpy from "./chapters/lesson3/Ch3_3InNumpy";
import Ch4_0GeGlu from "./chapters/lesson4/Ch4_0GeGlu";
import Ch4_1Block from "./chapters/lesson4/Ch4_1Block";
import Ch4_2TiedHead from "./chapters/lesson4/Ch4_2TiedHead";
import Ch4_3DryRun from "./chapters/lesson4/Ch4_3DryRun";
import Ch5_0Loss from "./chapters/lesson5/Ch5_0Loss";
import Ch5_1Backprop from "./chapters/lesson5/Ch5_1Backprop";
import Ch5_2AdamW from "./chapters/lesson5/Ch5_2AdamW";
import Ch5_3Train from "./chapters/lesson5/Ch5_3Train";
import Ch6_0Sampling from "./chapters/lesson6/Ch6_0Sampling";
import Ch6_1KvCache from "./chapters/lesson6/Ch6_1KvCache";
import Ch6_2Scale from "./chapters/lesson6/Ch6_2Scale";
import Ch6_3OnePage from "./chapters/lesson6/Ch6_3OnePage";

/** Registry for the 24 Gemma 2 chapters. */
const VIEWS: Record<string, ComponentType> = {
  "1-0": Ch1_0NextToken,
  "1-1": Ch1_1Catalog,
  "1-2": Ch1_2Shapes,
  "1-3": Ch1_3Blueprint,
  "2-0": Ch2_0Embedding,
  "2-1": Ch2_1RmsNorm,
  "2-2": Ch2_2RoPE,
  "2-3": Ch2_3Sandwich,
  "3-0": Ch3_0Qkv,
  "3-1": Ch3_1Windows,
  "3-2": Ch3_2Softcap,
  "3-3": Ch3_3InNumpy,
  "4-0": Ch4_0GeGlu,
  "4-1": Ch4_1Block,
  "4-2": Ch4_2TiedHead,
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

export function getGemmaView(lesson: number, chapter: number): ComponentType {
  return VIEWS[`${lesson}-${chapter}`];
}
