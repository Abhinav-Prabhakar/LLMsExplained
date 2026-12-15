export interface TrainCheckpoint {
  step: number;
  loss: number;
  sample: string;
}

export type TrainPoint = [number, number];

export type TrainTab = "batch" | "forward" | "blame" | "step" | "sample" | null;
