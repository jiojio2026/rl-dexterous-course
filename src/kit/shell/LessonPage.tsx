import * as React from "react"
import { Link, useParams } from "react-router"
import { MDXProvider } from "@mdx-js/react"
import { ArrowLeft, ArrowRight, Check, Clock, Construction, MessageSquarePlus } from "lucide-react"
import { chapterPath, findLesson, lessonPath, prevNext } from "@/curriculum/curriculum"
import { mdxComponents } from "../mdx"
import { useCourse } from "./context"
import { requestNoteDraft } from "./notes"
import { useProgress } from "./progress"
import { NotFound } from "./NotFound"

interface SelectionPopup {
  text: string
  top: number
  left: number
}

export function LessonPage() {
  const { chapter, slug } = useParams()
  const config = useCourse()
  const { isDone, toggle } = useProgress()

  const key = chapter && slug ? `${chapter}/${slug}` : ""
  const lesson = key ? findLesson(key) : undefined
  const loader = key ? config.modules[config.lessonModuleKey(key)] : undefined

  const [Content, setContent] = React.useState<React.ComponentType | null>(null)
  const [loading, setLoading] = React.useState<boolean>(Boolean(loader))
  const [error, setError] = React.useState<string | null>(null)
  const [selPopup, setSelPopup] = React.useState<SelectionPopup | null>(null)
  const articleRef = React.useRef<HTMLElement | null>(null)

  React.useEffect(() => {
    let cancelled = false
    setContent(null)
    setError(null)
    setSelPopup(null)
    if (!loader) {
      setLoading(false)
      return
    }
    setLoading(true)
    loader()
      .then((mod) => {
        if (!cancelled) {
          setContent(() => mod.default)
          setLoading(false)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err))
          setLoading(false)
        }
      })
    return () => {
      cancelled = true
    }
  }, [loader, key])

  React.useEffect(() => {
    const dismiss = () => setSelPopup(null)
    window.addEventListener("scroll", dismiss, { passive: true })
    return () => window.removeEventListener("scroll", dismiss)
  }, [])

  const inspectSelection = React.useCallback(() => {
    const root = articleRef.current
    if (!root || typeof window === "undefined") {
      setSelPopup(null)
      return
    }
    const sel = window.getSelection()
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      setSelPopup(null)
      return
    }
    const text = sel.toString().trim().replace(/\s+/g, " ")
    if (text.length < 4 || text.length > 280) {
      setSelPopup(null)
      return
    }
    const range = sel.getRangeAt(0)
    const common = range.commonAncestorContainer
    const containerEl = common.nodeType === 1 ? (common as Element) : common.parentElement
    if (!containerEl || !root.contains(containerEl) || containerEl.closest("[data-lab], [data-quiz]")) {
      setSelPopup(null)
      return
    }
    const rect = range.getBoundingClientRect()
    if (rect.width === 0 && rect.height === 0) {
      setSelPopup(null)
      return
    }
    const top = Math.max(12, rect.top - 40)
    const left = Math.min(Math.max(72, rect.left + rect.width / 2), window.innerWidth - 72)
    setSelPopup({ text, top, left })
  }, [])

  if (!lesson) return <NotFound />

  const { prev, next } = prevNext(lesson.key)
  const finished = isDone(lesson.key)

  const captureSelectionAsQuestion = () => {
    if (!selPopup) return
    requestNoteDraft({ lessonKey: lesson.key, quote: selPopup.text })
    setSelPopup(null)
    window.getSelection()?.removeAllRanges()
  }

  return (
    <div className="mx-auto max-w-[720px] space-y-6">
      <header className="space-y-3 border-b pb-5">
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
          <Link to="/" className="text-muted-foreground no-underline hover:text-foreground">
            首页
          </Link>
          <span>/</span>
          <Link to={chapterPath(lesson.chapter.id)} className="text-muted-foreground no-underline hover:text-foreground">
            {lesson.chapter.title}
          </Link>
        </div>

        <h1 className="m-0 text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">{lesson.title}</h1>
        <p className="m-0 text-sm leading-relaxed text-muted-foreground">{lesson.summary}</p>

        <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-muted-foreground">
          <span className="rounded border bg-sunken px-2 py-0.5 font-medium text-foreground">{lesson.level}</span>
          <span className="inline-flex items-center gap-1 tabular">
            <Clock className="h-3.5 w-3.5" />约 {lesson.minutes} 分钟
          </span>
          <button
            type="button"
            onClick={() => toggle(lesson.key)}
            className="ml-auto inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs font-medium transition-colors"
            style={
              finished
                ? {
                    backgroundColor: "var(--surface-good)",
                    borderColor: "var(--border-good)",
                    color: "var(--c-good)",
                  }
                : { backgroundColor: "var(--bg)", color: "var(--fg)" }
            }
          >
            <Check className="h-3.5 w-3.5" />
            <span>{finished ? "已标记为已读" : "标记为已读"}</span>
          </button>
        </div>
      </header>

      {!loader ? (
        <section className="space-y-3 rounded-xl border bg-sunken p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-foreground">
            <Construction className="h-4 w-4" style={{ color: "var(--c-reward)" }} />
            <span>这一课还在写</span>
          </div>
          <p className="m-0 text-sm leading-relaxed text-muted-foreground">
            当前第一版已完整上线第 1 至第 3 阶段（共 18 节课，覆盖强化学习基础、表格方法、深度强化学习与连续控制 PPO）。本课属于「{lesson.stage.title}」，大纲内容如下：
          </p>
          <p className="m-0 rounded-lg border bg-background px-3.5 py-2.5 text-sm text-foreground">
            {lesson.summary}
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            {lesson.keywords.map((kw) => (
              <span key={kw} className="rounded bg-muted px-2 py-0.5 text-xs text-muted-foreground">
                {kw}
              </span>
            ))}
          </div>
        </section>
      ) : loading ? (
        <div className="py-12 text-center text-sm text-muted-foreground">正在加载课文……</div>
      ) : error ? (
        <div
          className="rounded-lg border p-4 text-sm"
          style={{ backgroundColor: "var(--surface-bad)", borderColor: "var(--border-bad)" }}
        >
          加载课文失败：{error}
        </div>
      ) : Content ? (
        <MDXProvider components={mdxComponents}>
          <article
            ref={articleRef}
            onMouseUp={inspectSelection}
            onKeyUp={inspectSelection}
            className="lesson"
          >
            <Content />
          </article>
        </MDXProvider>
      ) : null}

      {/* 划词悬浮「记为疑问」按钮 */}
      {selPopup && (
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={captureSelectionAsQuestion}
          style={{
            top: selPopup.top,
            left: selPopup.left,
            transform: "translateX(-50%)",
            boxShadow: "var(--shadow-float)",
          }}
          className="fixed z-40 inline-flex h-8 items-center gap-1.5 rounded-md border border-accent bg-accent px-3 text-xs font-medium text-accent-foreground transition-opacity hover:opacity-90"
        >
          <MessageSquarePlus className="h-3.5 w-3.5" />
          <span>记为疑问</span>
        </button>
      )}

      <nav aria-label="上一课与下一课" className="grid grid-cols-1 gap-3 border-t pt-6 sm:grid-cols-2">
        {prev ? (
          <Link
            to={lessonPath(prev.key)}
            className="flex flex-col gap-1 rounded-xl border bg-sunken p-4 no-underline transition-colors hover:bg-muted/60"
          >
            <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
              <ArrowLeft className="h-3.5 w-3.5" />
              上一课
            </span>
            <span className="text-sm font-medium text-foreground">{prev.title}</span>
          </Link>
        ) : (
          <div />
        )}
        {next && (
          <Link
            to={lessonPath(next.key)}
            className="flex flex-col items-end gap-1 rounded-xl border bg-sunken p-4 text-right no-underline transition-colors hover:bg-muted/60"
          >
            <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
              下一课
              <ArrowRight className="h-3.5 w-3.5" />
            </span>
            <span className="text-sm font-medium text-foreground">{next.title}</span>
          </Link>
        )}
      </nav>
    </div>
  )
}
