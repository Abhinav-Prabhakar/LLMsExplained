import { BuildCourse } from "../build/Course";
import { GEMMA_COURSE, GEMMA_LESSONS } from "../content/gemma";
import { buildCourseHash } from "../lib/route";
import { getGemmaView } from "./registry";

/** Course 06 shell: the generic Building LLM notebook wired to Gemma 2. */
export function GemmaCourse({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: GEMMA_COURSE,
        lessons: GEMMA_LESSONS,
        hash: (l, c) => buildCourseHash("gemma", l, c),
        getView: getGemmaView,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
