import { BuildCourse } from "../build/Course";
import { GPT2_COURSE, GPT2_LESSONS } from "../content/gpt2";
import { gpt2Hash } from "../lib/route";
import { getGpt2View } from "./registry";

/** Course 01 shell: the generic Building LLM notebook wired to GPT-2. */
export function Gpt2Course({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: GPT2_COURSE,
        lessons: GPT2_LESSONS,
        hash: gpt2Hash,
        getView: getGpt2View,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
