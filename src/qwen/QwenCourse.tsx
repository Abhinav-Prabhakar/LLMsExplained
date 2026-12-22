import { BuildCourse } from "../build/Course";
import { QWEN_COURSE, QWEN_LESSONS } from "../content/qwen";
import { buildCourseHash } from "../lib/route";
import { getQwenView } from "./registry";

/** Course 05 shell: the generic Building LLM notebook wired to Qwen 2.5. */
export function QwenCourse({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: QWEN_COURSE,
        lessons: QWEN_LESSONS,
        hash: (l, c) => buildCourseHash("qwen", l, c),
        getView: getQwenView,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
