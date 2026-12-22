import { BuildCourse } from "../build/Course";
import { BERT_COURSE, BERT_LESSONS } from "../content/bert";
import { buildCourseHash } from "../lib/route";
import { getBertView } from "./registry";

/** Course 03 shell: the generic Building LLM notebook wired to BERT. */
export function BertCourse({ lesson, chapter }: { lesson: number; chapter: number }) {
  return (
    <BuildCourse
      course={{
        meta: BERT_COURSE,
        lessons: BERT_LESSONS,
        hash: (l, c) => buildCourseHash("bert", l, c),
        getView: getBertView,
      }}
      lesson={lesson}
      chapter={chapter}
    />
  );
}
