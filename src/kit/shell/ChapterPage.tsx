import { Link, useParams } from "react-router"
import { ArrowRight, CheckCircle2, Clock } from "lucide-react"
import { findChapter, findStageByChapter, lessonPath } from "@/curriculum/curriculum"
import { isLessonWritten, useCourse } from "./context"
import { useProgress } from "./progress"
import { NotFound } from "./NotFound"

export function ChapterPage() {
  const { chapter: chapterId } = useParams()
  const config = useCourse()
  const { isDone } = useProgress()

  const chapter = chapterId ? findChapter(chapterId) : undefined
  const stage = chapterId ? findStageByChapter(chapterId) : undefined
  if (!chapter) return <NotFound />

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="space-y-2 border-b pb-5">
        <div className="text-xs text-muted-foreground">
          <Link to="/" className="text-muted-foreground no-underline hover:text-foreground">
            首页
          </Link>
          {stage && <span> / {stage.title}</span>}
        </div>
        <h1 className="m-0 text-2xl font-semibold text-foreground">{chapter.title}</h1>
        <p className="m-0 text-sm leading-relaxed text-muted-foreground">{chapter.summary}</p>
      </div>

      <div className="flex flex-col gap-3">
        {chapter.lessons.map((lesson, idx) => {
          const key = `${chapter.id}/${lesson.slug}`
          const written = isLessonWritten(config, key)
          const done = isDone(key)
          return (
            <Link
              key={key}
              to={lessonPath(key)}
              className="group flex items-start justify-between gap-4 rounded-lg border bg-sunken p-4 no-underline transition-colors hover:bg-muted/60"
            >
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="tabular text-xs font-medium text-muted-foreground">
                    {String(idx + 1).padStart(2, "0")}
                  </span>
                  <span className="text-base font-semibold text-foreground">{lesson.title}</span>
                  <span className="rounded border bg-background px-1.5 py-0.5 text-[11px] text-muted-foreground">
                    {lesson.level}
                  </span>
                  {!written && (
                    <span className="rounded border px-1.5 py-0.5 text-[11px] text-muted-foreground">在写</span>
                  )}
                  {done && <CheckCircle2 className="h-4 w-4" style={{ color: "var(--c-good)" }} />}
                </div>
                <p className="m-0 text-sm text-muted-foreground">{lesson.summary}</p>
                <div className="flex items-center gap-1 text-xs text-muted-foreground tabular">
                  <Clock className="h-3.5 w-3.5" />
                  <span>约 {lesson.minutes} 分钟</span>
                </div>
              </div>
              <ArrowRight className="mt-1 h-4 w-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5" />
            </Link>
          )
        })}
      </div>
    </div>
  )
}
