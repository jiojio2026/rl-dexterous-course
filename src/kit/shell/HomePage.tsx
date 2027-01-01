import { Link } from "react-router"
import { ArrowRight, CheckCircle2, Clock } from "lucide-react"
import { chapterPath, lessonPath } from "@/curriculum/curriculum"
import { isLessonWritten, useCourse } from "./context"
import { useProgress } from "./progress"

export function HomePage() {
  const config = useCourse()
  const { isDone } = useProgress()
  const firstLesson = config.lessons[0]
  const totalMinutes = config.lessons.reduce((acc, l) => acc + l.minutes, 0)
  const writtenCount = config.lessons.filter((l) => isLessonWritten(config, l.key)).length

  return (
    <div className="mx-auto max-w-4xl space-y-10">
      <section className="space-y-4 border-b pb-8">
        <div className="inline-flex items-center gap-2 rounded-full border bg-sunken px-3 py-1 text-xs text-muted-foreground">
          <span>{config.subtitle}</span>
          <span>·</span>
          <span className="tabular">
            已上线 {writtenCount} / {config.lessons.length} 课
          </span>
        </div>
        <h1 className="m-0 text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
          {config.heroQuestion}
        </h1>
        <p className="max-w-2xl text-base leading-relaxed text-muted-foreground">{config.heroIntro}</p>
        {firstLesson && (
          <div className="flex flex-wrap items-center gap-3 pt-2">
            <Link
              to={lessonPath(firstLesson.key)}
              className="inline-flex items-center gap-2 rounded-md border border-accent bg-accent px-4 py-2 text-sm font-medium text-accent-foreground no-underline transition-opacity hover:opacity-90"
            >
              <span>从第一课开始</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <span className="inline-flex items-center gap-1 text-xs text-muted-foreground tabular">
              <Clock className="h-3.5 w-3.5" />
              全套规划约 {Math.round(totalMinutes / 60)} 小时
            </span>
          </div>
        )}
      </section>

      <section className="space-y-5">
        <div className="flex items-baseline justify-between">
          <h2 className="m-0 text-lg font-semibold text-foreground">六阶段学习路线</h2>
          <span className="text-xs text-muted-foreground">网页交互直觉 + Python 真实训练双轨道</span>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {config.stages.map((stage) => {
            const stageLessons = stage.chapters.flatMap((c) =>
              c.lessons.map((l) => ({ key: `${c.id}/${l.slug}`, ...l })),
            )
            const stageWritten = stageLessons.filter((l) => isLessonWritten(config, l.key)).length
            const stageDone = stageLessons.filter((l) => isDone(l.key)).length
            return (
              <div key={stage.id} className="flex flex-col justify-between rounded-lg border bg-sunken p-4">
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="m-0 text-sm font-semibold text-foreground">{stage.title}</h3>
                    <span
                      className="shrink-0 rounded border px-1.5 py-0.5 text-[11px] font-medium tabular"
                      style={
                        stageWritten === stageLessons.length
                          ? {
                              backgroundColor: "var(--surface-good)",
                              borderColor: "var(--border-good)",
                              color: "var(--c-good)",
                            }
                          : { color: "var(--muted-fg)" }
                      }
                    >
                      {stageWritten === stageLessons.length ? `已上线 ${stageWritten} 课` : `规划中 ${stageLessons.length} 课`}
                    </span>
                  </div>
                  <p className="m-0 text-xs leading-relaxed text-muted-foreground">{stage.summary}</p>
                </div>

                <div className="mt-4 space-y-2 border-t pt-3">
                  <div className="flex flex-wrap gap-1.5">
                    {stage.chapters.map((ch) => (
                      <Link
                        key={ch.id}
                        to={chapterPath(ch.id)}
                        className="rounded border bg-background px-2 py-0.5 text-xs text-foreground no-underline hover:bg-muted"
                      >
                        {ch.title}（{ch.lessons.length}）
                      </Link>
                    ))}
                  </div>
                  {stageDone > 0 && (
                    <div className="flex items-center gap-1 text-xs text-muted-foreground tabular">
                      <CheckCircle2 className="h-3.5 w-3.5" style={{ color: "var(--c-good)" }} />
                      <span>
                        已完成 {stageDone} / {stageLessons.length} 课
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      </section>
    </div>
  )
}
