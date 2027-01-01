import * as React from "react"
import { Link, Outlet, useLocation } from "react-router"
import { BookOpen, Check, Menu, X } from "lucide-react"
import clsx from "clsx"
import { chapterPath, lessonPath } from "@/curriculum/curriculum"
import { isLessonWritten, useCourse } from "./context"
import { useProgress } from "./progress"

export function Shell() {
  const config = useCourse()
  const { pathname } = useLocation()
  const { isDone } = useProgress()
  const [menuOpen, setMenuOpen] = React.useState(false)

  React.useEffect(() => {
    setMenuOpen(false)
  }, [pathname])

  const writtenCount = config.lessons.filter((l) => isLessonWritten(config, l.key)).length
  const doneCount = config.lessons.filter((l) => isDone(l.key)).length

  const navContent = (
    <nav aria-label="课程目录" className="flex flex-col gap-5 px-3 py-4 text-sm">
      <div className="px-2">
        <Link to="/" className="flex items-center gap-2 font-semibold text-foreground no-underline">
          <BookOpen className="h-4 w-4 shrink-0" />
          <span>{config.name}</span>
        </Link>
        <p className="mt-1 text-xs text-muted-foreground">
          已上线 {writtenCount} / {config.lessons.length} 课 · 已学 {doneCount} 课
        </p>
      </div>

      {config.stages.map((stage) => (
        <div key={stage.id} className="flex flex-col gap-2">
          <div className="px-2 text-xs font-semibold text-muted-foreground">{stage.title}</div>
          {stage.chapters.map((chapter) => (
            <div key={chapter.id} className="flex flex-col gap-0.5">
              <Link
                to={chapterPath(chapter.id)}
                className={clsx(
                  "rounded-md px-2 py-1 text-xs font-medium no-underline transition-colors",
                  pathname === chapterPath(chapter.id)
                    ? "bg-muted text-foreground"
                    : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                )}
              >
                {chapter.title}
              </Link>
              <ul className="m-0 flex list-none flex-col gap-0.5 pl-2">
                {chapter.lessons.map((lesson) => {
                  const key = `${chapter.id}/${lesson.slug}`
                  const path = lessonPath(key)
                  const active = pathname === path
                  const written = isLessonWritten(config, key)
                  const finished = isDone(key)
                  return (
                    <li key={key}>
                      <Link
                        to={path}
                        className={clsx(
                          "flex items-center justify-between gap-2 rounded-md px-2 py-1 text-xs no-underline transition-colors",
                          active
                            ? "bg-accent font-medium text-accent-foreground"
                            : written
                              ? "text-foreground hover:bg-muted"
                              : "text-muted-foreground/70 hover:bg-muted/50",
                        )}
                      >
                        <span className="truncate">{lesson.title}</span>
                        {finished ? (
                          <Check className="h-3.5 w-3.5 shrink-0" style={{ color: active ? "var(--accent-fg)" : "var(--c-good)" }} />
                        ) : !written ? (
                          <span className="shrink-0 rounded border px-1 py-0 text-[10px] text-muted-foreground">在写</span>
                        ) : null}
                      </Link>
                    </li>
                  )
                })}
              </ul>
            </div>
          ))}
        </div>
      ))}
    </nav>
  )

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* 移动端顶栏 */}
      <header className="sticky top-0 z-30 flex items-center justify-between border-b bg-background px-4 py-2.5 lg:hidden">
        <Link to="/" className="flex items-center gap-2 text-sm font-semibold text-foreground no-underline">
          <BookOpen className="h-4 w-4" />
          <span>{config.name}</span>
        </Link>
        <button
          type="button"
          onClick={() => setMenuOpen((o) => !o)}
          aria-label={menuOpen ? "关闭目录" : "打开目录"}
          className="inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium text-foreground"
        >
          {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          <span>目录</span>
        </button>
      </header>

      {/* 移动端抽屉 */}
      {menuOpen && (
        <div className="fixed inset-0 z-20 flex bg-background/95 pt-12 lg:hidden">
          <div className="h-full w-full overflow-y-auto border-r bg-background pb-10">{navContent}</div>
        </div>
      )}

      <div className="mx-auto flex max-w-[1380px]">
        {/* 桌面端固定侧栏 */}
        <aside className="sticky top-0 hidden h-screen w-72 shrink-0 overflow-y-auto border-r bg-sunken lg:block">
          {navContent}
        </aside>

        {/* 主内容区 */}
        <main className="min-w-0 flex-1 px-5 py-8 sm:px-8 lg:px-12">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
