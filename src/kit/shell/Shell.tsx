import * as React from "react"
import { Link, Outlet, useLocation, useParams } from "react-router"
import {
  BookOpen,
  Check,
  Menu,
  MessageSquarePlus,
  Moon,
  PanelRightOpen,
  Sun,
  X,
} from "lucide-react"
import clsx from "clsx"
import { chapterPath, lessonPath } from "@/curriculum/curriculum"
import { isLessonWritten, useCourse } from "./context"
import { useNotes, useNotesPanel } from "./notes"
import { NotesRail } from "./NotesRail"
import { useProgress } from "./progress"
import { useTheme } from "./theme"

function isWideViewport(): boolean {
  if (typeof window === "undefined") return true
  return window.innerWidth >= 1280
}

function useWideViewport(): boolean {
  const [wide, setWide] = React.useState(() => isWideViewport())
  React.useEffect(() => {
    const onResize = () => setWide(isWideViewport())
    window.addEventListener("resize", onResize)
    return () => window.removeEventListener("resize", onResize)
  }, [])
  return wide
}

export function Shell() {
  const config = useCourse()
  const { pathname } = useLocation()
  const { chapter, slug } = useParams()
  const { isDone } = useProgress()
  const { openCount } = useNotes()
  const { desktopOpen, drawerOpen, setDesktopOpen, setDrawerOpen, togglePanel } = useNotesPanel()
  const { theme, toggle: toggleTheme } = useTheme()
  const [menuOpen, setMenuOpen] = React.useState(false)
  const isWide = useWideViewport()

  const currentLessonKey = chapter && slug ? `${chapter}/${slug}` : null

  React.useEffect(() => {
    setMenuOpen(false)
  }, [pathname])

  React.useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "j") {
        e.preventDefault()
        togglePanel(isWideViewport())
      } else if (e.key === "Escape" && drawerOpen) {
        setDrawerOpen(false)
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [togglePanel, drawerOpen, setDrawerOpen])

  const writtenCount = config.lessons.filter((l) => isLessonWritten(config, l.key)).length
  const doneCount = config.lessons.filter((l) => isDone(l.key)).length

  const navContent = (
    <div className="flex h-full flex-col bg-sunken">
      <div className="flex h-14 shrink-0 items-center justify-between border-b px-4">
        <Link to="/" className="flex items-center gap-2 text-sm font-semibold text-foreground no-underline">
          <BookOpen className="h-4 w-4 shrink-0 text-muted-foreground" />
          <span>{config.name}</span>
        </Link>
        <span className="tabular text-xs text-muted-foreground">
          {doneCount}/{writtenCount}
        </span>
      </div>

      <nav aria-label="课程目录" className="min-h-0 flex-1 overflow-y-auto px-3 py-4">
        <div className="space-y-6">
          {config.stages.map((stage) => (
            <section key={stage.id} className="space-y-2">
              <div className="px-2 text-xs font-semibold text-muted-foreground">{stage.title}</div>
              <div className="space-y-3">
                {stage.chapters.map((ch) => (
                  <div key={ch.id} className="space-y-0.5">
                    <Link
                      to={chapterPath(ch.id)}
                      className={clsx(
                        "flex h-8 items-center rounded-md px-2 text-xs font-medium no-underline transition-colors",
                        pathname === chapterPath(ch.id)
                          ? "bg-muted text-foreground"
                          : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                      )}
                    >
                      {ch.title}
                    </Link>
                    <ul className="m-0 flex list-none flex-col gap-0.5 pl-2">
                      {ch.lessons.map((lesson) => {
                        const key = `${ch.id}/${lesson.slug}`
                        const path = lessonPath(key)
                        const active = pathname === path
                        const written = isLessonWritten(config, key)
                        const finished = isDone(key)
                        return (
                          <li key={key}>
                            <Link
                              to={path}
                              className={clsx(
                                "flex h-8 items-center justify-between gap-2 rounded-md px-2 text-xs no-underline transition-colors",
                                active
                                  ? "bg-accent font-medium text-accent-foreground"
                                  : written
                                    ? "text-foreground hover:bg-muted"
                                    : "text-muted-foreground/75 hover:bg-muted/50",
                              )}
                            >
                              <span className="truncate">{lesson.title}</span>
                              {finished ? (
                                <Check
                                  className="h-3.5 w-3.5 shrink-0"
                                  style={{ color: active ? "var(--accent-fg)" : "var(--c-good)" }}
                                />
                              ) : !written ? (
                                <span className="shrink-0 text-xs text-muted-foreground">待写</span>
                              ) : null}
                            </Link>
                          </li>
                        )
                      })}
                    </ul>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      </nav>

      {/* 侧栏底部：外观切换与问题栏快捷入口 */}
      <div className="shrink-0 space-y-1 border-t p-3">
        <button
          type="button"
          onClick={() => togglePanel(isWideViewport())}
          className="flex h-8 w-full items-center justify-between rounded-md px-2 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <span className="inline-flex items-center gap-2">
            <MessageSquarePlus className="h-4 w-4 shrink-0" />
            <span>问题记录</span>
            {openCount > 0 && <span className="tabular font-medium text-foreground">{openCount}</span>}
          </span>
          <kbd className="keycap">⌘J</kbd>
        </button>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label={theme === "dark" ? "切换到浅色外观" : "切换到深色外观"}
          className="flex h-8 w-full items-center justify-between rounded-md px-2 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <span className="inline-flex items-center gap-2">
            {theme === "dark" ? (
              <Sun className="h-4 w-4 shrink-0" />
            ) : (
              <Moon className="h-4 w-4 shrink-0" />
            )}
            <span>{theme === "dark" ? "浅色外观" : "深色外观"}</span>
          </span>
        </button>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* 移动端顶栏 */}
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b bg-background px-4 lg:hidden">
        <Link to="/" className="flex items-center gap-2 text-sm font-semibold text-foreground no-underline">
          <BookOpen className="h-4 w-4 text-muted-foreground" />
          <span>{config.name}</span>
        </Link>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            aria-label="打开问题记录栏"
            className="inline-flex h-8 items-center gap-1.5 rounded-md border bg-sunken px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-muted"
          >
            <MessageSquarePlus className="h-4 w-4 text-muted-foreground" />
            <span>问题</span>
            {openCount > 0 && <span className="tabular font-semibold">{openCount}</span>}
          </button>
          <button
            type="button"
            onClick={() => setMenuOpen((o) => !o)}
            aria-label={menuOpen ? "关闭目录" : "打开目录"}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border bg-background px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-muted"
          >
            {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            <span>目录</span>
          </button>
        </div>
      </header>

      {/* 移动端左侧目录抽屉 */}
      {menuOpen && (
        <div className="fixed inset-0 z-20 flex bg-background pt-14 lg:hidden">
          <div className="h-full w-full overflow-y-auto">{navContent}</div>
        </div>
      )}

      {/* 桌面三栏外壳：左目录 + 中正文 + 右问题记录栏 */}
      <div className="mx-auto flex max-w-[1520px]">
        <aside className="sticky top-0 hidden h-screen w-[272px] shrink-0 border-r lg:block">
          {navContent}
        </aside>

        <div className="flex min-w-0 flex-1 flex-col">
          {/* 中等桌面（<xl）或宽屏已折叠问题栏时显示顶部轻量开关条 */}
          <div
            className={clsx(
              "sticky top-0 z-10 hidden h-12 items-center justify-end border-b bg-background/95 px-6 backdrop-blur-sm lg:flex",
              desktopOpen && "xl:hidden",
            )}
          >
            <button
              type="button"
              onClick={() => togglePanel(isWideViewport())}
              aria-label="展开问题记录栏"
              className="inline-flex h-8 items-center gap-2 rounded-md border bg-sunken px-3 text-xs font-medium text-foreground transition-colors hover:bg-muted"
            >
              <PanelRightOpen className="h-4 w-4 text-muted-foreground" />
              <span>问题记录</span>
              {openCount > 0 && <span className="tabular text-muted-foreground">{openCount}</span>}
              <kbd className="keycap">⌘J</kbd>
            </button>
          </div>

          <main className="min-w-0 flex-1 px-6 py-8 sm:px-8 lg:px-10">
            <Outlet />
          </main>
        </div>

        {/* 宽屏右侧常驻停靠的问题记录栏 */}
        {isWide && desktopOpen && (
          <aside
            aria-label="问题记录边框栏"
            className="sticky top-0 hidden h-screen w-80 shrink-0 border-l xl:block"
          >
            <NotesRail currentLessonKey={currentLessonKey} onClose={() => setDesktopOpen(false)} />
          </aside>
        )}
      </div>

      {/* 窄屏 / 移动端右侧滑出问题记录抽屉 */}
      {!isWide && drawerOpen && (
        <div className="fixed inset-0 z-40 flex justify-end xl:hidden">
          <div
            aria-hidden="true"
            onClick={() => setDrawerOpen(false)}
            className="fixed inset-0 bg-foreground/20"
          />
          <aside
            aria-label="问题记录抽屉"
            className="relative z-10 h-full w-full max-w-sm border-l bg-sunken"
            style={{ boxShadow: "var(--shadow-float)" }}
          >
            <NotesRail currentLessonKey={currentLessonKey} onClose={() => setDrawerOpen(false)} />
          </aside>
        </div>
      )}
    </div>
  )
}
