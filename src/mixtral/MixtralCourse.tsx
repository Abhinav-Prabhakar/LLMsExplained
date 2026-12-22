import { BuildCourse } from "../build/Course";
import { MIXTRAL_COURSE, MIXTRAL_LESSONS } from "../content/mixtral";
import { buildCourseHash } from "../lib/route";
import { getMixtralView } from "./registry";

/** Course 04 shell: the generic Building LLM notebook wired to Mixtral. */
export function MixtralCourse({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: MIXTRAL_COURSE,
        lessons: MIXTRAL_LESSONS,
        hash: (l, c) => buildCourseHash("mixtral", l, c),
        getView: getMixtralView,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
