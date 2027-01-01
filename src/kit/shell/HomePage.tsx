import { Link } from "react-router"
import { ArrowRight, CheckCircle2, Clock } from "lucide-react"
import clsx from "clsx"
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
    <div className="mx-auto max-w-5xl space-y-12 py-2">
      {/* 非对称首屏：左侧清晰命题与行动按钮，右侧嵌入真实交互体验 */}
      <section
        className={clsx(
          "border-b pb-10",
          config.heroVisual
            ? "grid grid-cols-1 items-center gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]"
            : "space-y-4",
        )}
      >
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground tabular">
            <span>{config.subtitle}</span>
            <span>·</span>
            <span>
              已上线 {writtenCount} / {config.lessons.length} 课
            </span>
            <span>·</span>
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3.5 w-3.5" />约 {Math.round(totalMinutes / 60)} 小时
            </span>
          </div>

          <h1 className="m-0 text-3xl font-semibold leading-tight tracking-tight text-foreground sm:text-4xl">
            {config.heroQuestion}
          </h1>

          <p className="m-0 max-w-xl text-sm leading-relaxed text-muted-foreground sm:text-base">
            {config.heroIntro}
          </p>

          {firstLesson && (
            <div className="flex flex-wrap items-center gap-3 pt-2">
              <Link
                to={lessonPath(firstLesson.key)}
                className="inline-flex h-11 items-center gap-2 rounded-lg border border-accent bg-accent px-5 text-sm font-medium text-accent-foreground no-underline transition-opacity hover:opacity-90"
              >
                <span>从第一课开始</span>
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to={chapterPath("pg")}
                className="inline-flex h-11 items-center rounded-lg border bg-sunken px-4 text-sm font-medium text-foreground no-underline transition-colors hover:bg-muted"
              >
                直达策略梯度与 PPO
              </Link>
            </div>
          )}
        </div>

        {config.heroVisual && <div className="min-w-0">{config.heroVisual}</div>}
      </section>

      {/* 六阶段路线 */}
      <section className="space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="m-0 text-lg font-semibold text-foreground">六阶段学习路线</h2>
          <span className="text-xs text-muted-foreground">网页交互实验 + Python 真实训练双轨道</span>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {config.stages.map((stage) => {
            const stageLessons = stage.chapters.flatMap((c) =>
              c.lessons.map((l) => ({ key: `${c.id}/${l.slug}`, ...l })),
            )
            const stageWritten = stageLessons.filter((l) => isLessonWritten(config, l.key)).length
            const stageDone = stageLessons.filter((l) => isDone(l.key)).length
            const allOnline = stageWritten === stageLessons.length

            return (
              <div key={stage.id} className="flex flex-col justify-between rounded-xl border bg-sunken p-5">
                <div className="space-y-2">
                  <div className="flex items-start justify-between gap-3">
                    <h3 className="m-0 text-sm font-semibold leading-snug text-foreground">{stage.title}</h3>
                    <span
                      className="shrink-0 text-xs font-medium tabular"
                      style={{ color: allOnline ? "var(--c-good)" : "var(--muted-fg)" }}
                    >
                      {allOnline ? `已上线 ${stageWritten} 课` : `规划中 ${stageLessons.length} 课`}
                    </span>
                  </div>
                  <p className="m-0 text-xs leading-relaxed text-muted-foreground">{stage.summary}</p>
                </div>

                <div className="mt-4 space-y-2.5 border-t pt-3">
                  <div className="flex flex-wrap gap-2">
                    {stage.chapters.map((ch) => (
                      <Link
                        key={ch.id}
                        to={chapterPath(ch.id)}
                        className="inline-flex h-7 items-center rounded-md border bg-background px-2.5 text-xs text-foreground no-underline transition-colors hover:bg-muted"
                      >
                        {ch.title}（{ch.lessons.length}）
                      </Link>
                    ))}
                  </div>
                  {stageDone > 0 && (
                    <div className="flex items-center gap-1.5 text-xs text-muted-foreground tabular">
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
