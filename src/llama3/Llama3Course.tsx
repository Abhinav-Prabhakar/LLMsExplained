import { BuildCourse } from "../build/Course";
import { LLAMA3_COURSE, LLAMA3_LESSONS } from "../content/llama3";
import { buildCourseHash } from "../lib/route";
import { getLlama3View } from "./registry";

/** Course 02 shell: the generic Building LLM notebook wired to Llama 3. */
export function Llama3Course({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: LLAMA3_COURSE,
        lessons: LLAMA3_LESSONS,
        hash: (l, c) => buildCourseHash("llama3", l, c),
        getView: getLlama3View,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
