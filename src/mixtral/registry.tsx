import type { ComponentType } from "react";
import Ch1_0Switchboard from "./chapters/lesson1/Ch1_0Switchboard";
import Ch1_1Tokens from "./chapters/lesson1/Ch1_1Tokens";
import Ch1_2Shapes from "./chapters/lesson1/Ch1_2Shapes";
import Ch1_3Blueprint from "./chapters/lesson1/Ch1_3Blueprint";
import Ch2_0Tickets from "./chapters/lesson2/Ch2_0Tickets";
import Ch2_1RmsNorm from "./chapters/lesson2/Ch2_1RmsNorm";
import Ch2_2RoPE from "./chapters/lesson2/Ch2_2RoPE";
import Ch2_3Gqa from "./chapters/lesson2/Ch2_3Gqa";
import Ch3_0Expert from "./chapters/lesson3/Ch3_0Expert";
import Ch3_1Router from "./chapters/lesson3/Ch3_1Router";
import Ch3_2Blend from "./chapters/lesson3/Ch3_2Blend";
import Ch3_3InNumpy from "./chapters/lesson3/Ch3_3InNumpy";
import Ch4_0Dispatch from "./chapters/lesson4/Ch4_0Dispatch";
import Ch4_1Balance from "./chapters/lesson4/Ch4_1Balance";
import Ch4_2Stack from "./chapters/lesson4/Ch4_2Stack";
import Ch4_3DryRun from "./chapters/lesson4/Ch4_3DryRun";
import Ch5_0Credit from "./chapters/lesson5/Ch5_0Credit";
import Ch5_1GateGrad from "./chapters/lesson5/Ch5_1GateGrad";
import Ch5_2Training from "./chapters/lesson5/Ch5_2Training";
import Ch5_3Train from "./chapters/lesson5/Ch5_3Train";
import Ch6_0KvCache from "./chapters/lesson6/Ch6_0KvCache";
import Ch6_1Batching from "./chapters/lesson6/Ch6_1Batching";
import Ch6_2Scale from "./chapters/lesson6/Ch6_2Scale";
import Ch6_3OnePage from "./chapters/lesson6/Ch6_3OnePage";

/** Registry for the 24 mixtral chapters. */
const VIEWS: Record<string, ComponentType> = {
  "1-0": Ch1_0Switchboard,
  "1-1": Ch1_1Tokens,
  "1-2": Ch1_2Shapes,
  "1-3": Ch1_3Blueprint,
  "2-0": Ch2_0Tickets,
  "2-1": Ch2_1RmsNorm,
  "2-2": Ch2_2RoPE,
  "2-3": Ch2_3Gqa,
  "3-0": Ch3_0Expert,
  "3-1": Ch3_1Router,
  "3-2": Ch3_2Blend,
  "3-3": Ch3_3InNumpy,
  "4-0": Ch4_0Dispatch,
  "4-1": Ch4_1Balance,
  "4-2": Ch4_2Stack,
  "4-3": Ch4_3DryRun,
  "5-0": Ch5_0Credit,
  "5-1": Ch5_1GateGrad,
  "5-2": Ch5_2Training,
  "5-3": Ch5_3Train,
  "6-0": Ch6_0KvCache,
  "6-1": Ch6_1Batching,
  "6-2": Ch6_2Scale,
  "6-3": Ch6_3OnePage,
};

export function getMixtralView(lesson: number, chapter: number): ComponentType {
  return VIEWS[`${lesson}-${chapter}`];
}
