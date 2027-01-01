import * as React from "react"
import { Link } from "react-router"
import {
  Check,
  CheckCircle2,
  Circle,
  Download,
  MessageSquarePlus,
  PanelRightClose,
  PencilLine,
  Trash2,
  X,
} from "lucide-react"
import clsx from "clsx"
import { findLesson, lessonPath } from "@/curriculum/curriculum"
import { Segmented } from "../lab/controls"
import {
  exportNotesMarkdown,
  useNotes,
  useNotesPanel,
  type QuestionNote,
} from "./notes"

type Scope = "lesson" | "open" | "all"

function formatLessonLabel(lessonKey: string): string {
  if (lessonKey === "general") return "课程通用"
  const found = findLesson(lessonKey)
  return found ? found.title : lessonKey
}

function NoteCard({
  note,
  showLessonLink,
  onToggleStatus,
  onUpdateAnswer,
  onDelete,
}: {
  note: QuestionNote
  showLessonLink: boolean
  onToggleStatus: (id: string) => void
  onUpdateAnswer: (id: string, answer: string, resolve?: boolean) => void
  onDelete: (id: string) => void
}) {
  const [editing, setEditing] = React.useState(false)
  const [answerDraft, setAnswerDraft] = React.useState(note.answer ?? "")

  React.useEffect(() => {
    setAnswerDraft(note.answer ?? "")
  }, [note.answer])

  const resolved = note.status === "resolved"
  const lesson = note.lessonKey !== "general" ? findLesson(note.lessonKey) : undefined

  const saveAnswer = (resolve = false) => {
    onUpdateAnswer(note.id, answerDraft, resolve)
    setEditing(false)
  }

  return (
    <article className="rounded-lg border bg-background p-3 text-sm">
      <div className="flex items-start gap-2">
        <button
          type="button"
          onClick={() => onToggleStatus(note.id)}
          aria-label={resolved ? "重新标为待巩固" : "标记为已搞懂"}
          className="mt-0.5 shrink-0 text-muted-foreground transition-colors hover:text-foreground"
        >
          {resolved ? (
            <CheckCircle2 className="h-4 w-4" style={{ color: "var(--c-good)" }} />
          ) : (
            <Circle className="h-4 w-4" />
          )}
        </button>

        <div className="min-w-0 flex-1 space-y-2">
          {showLessonLink && (
            <div>
              {lesson ? (
                <Link
                  to={lessonPath(lesson.key)}
                  className="inline-block max-w-full truncate rounded border bg-sunken px-2 py-0.5 text-xs text-muted-foreground no-underline transition-colors hover:bg-muted hover:text-foreground"
                >
                  {lesson.title}
                </Link>
              ) : (
                <span className="inline-block rounded border bg-sunken px-2 py-0.5 text-xs text-muted-foreground">
                  课程通用
                </span>
              )}
            </div>
          )}

          {note.quote && (
            <blockquote className="m-0 border-l-2 pl-2 text-xs leading-relaxed text-muted-foreground">
              {note.quote}
            </blockquote>
          )}

          <p
            className={clsx(
              "m-0 whitespace-pre-wrap break-words text-sm leading-relaxed",
              resolved ? "text-muted-foreground line-through" : "text-foreground",
            )}
          >
            {note.question}
          </p>

          {!editing && note.answer && (
            <div className="rounded-md border bg-sunken px-2.5 py-2 text-xs leading-relaxed text-foreground">
              <div className="mb-1 font-medium text-muted-foreground">复盘结论</div>
              <div className="whitespace-pre-wrap break-words">{note.answer}</div>
            </div>
          )}

          {editing ? (
            <div className="space-y-2 pt-1">
              <textarea
                rows={3}
                value={answerDraft}
                onChange={(e) => setAnswerDraft(e.target.value)}
                placeholder="写下想通后的结论、推导要点或代码对应处…"
                aria-label="复盘结论"
                className="w-full resize-y rounded-md border bg-sunken px-2.5 py-2 text-xs leading-relaxed text-foreground focus:border-accent focus:outline-none"
              />
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => saveAnswer(false)}
                  className="rounded-md border bg-background px-2.5 py-1 text-xs font-medium text-foreground transition-colors hover:bg-muted"
                >
                  保存
                </button>
                {!resolved && (
                  <button
                    type="button"
                    onClick={() => saveAnswer(true)}
                    className="rounded-md border border-accent bg-accent px-2.5 py-1 text-xs font-medium text-accent-foreground transition-opacity hover:opacity-90"
                  >
                    保存并已搞懂
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setAnswerDraft(note.answer ?? "")
                    setEditing(false)
                  }}
                  className="ml-auto px-1.5 py-1 text-xs text-muted-foreground transition-colors hover:text-foreground"
                >
                  取消
                </button>
              </div>
            </div>
          ) : (
            <div className="flex items-center justify-between pt-0.5 text-xs text-muted-foreground">
              <button
                type="button"
                onClick={() => setEditing(true)}
                className="inline-flex items-center gap-1 rounded py-0.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
              >
                <PencilLine className="h-3.5 w-3.5" />
                <span>{note.answer ? "编辑复盘" : "写复盘"}</span>
              </button>
              <button
                type="button"
                onClick={() => onDelete(note.id)}
                aria-label="删除问题"
                className="inline-flex items-center rounded p-1 text-muted-foreground transition-colors hover:text-foreground"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>
    </article>
  )
}

export function NotesRail({
  currentLessonKey,
  onClose,
}: {
  currentLessonKey: string | null
  onClose: () => void
}) {
  const { notes, openCount, addNote, toggleNoteStatus, updateNote, removeNote } = useNotes()
  const { draft, clearDraft } = useNotesPanel()

  const [scope, setScope] = React.useState<Scope>(currentLessonKey ? "lesson" : "open")
  const [question, setQuestion] = React.useState("")
  const [quote, setQuote] = React.useState("")
  const [exported, setExported] = React.useState(false)
  const inputRef = React.useRef<HTMLTextAreaElement | null>(null)

  React.useEffect(() => {
    if (!currentLessonKey && scope === "lesson") {
      setScope("open")
    }
  }, [currentLessonKey, scope])

  React.useEffect(() => {
    if (!draft) return
    if (draft.quote !== undefined) setQuote(draft.quote)
    if (draft.question !== undefined) setQuestion(draft.question)
    if (currentLessonKey && (!draft.lessonKey || draft.lessonKey === currentLessonKey)) {
      setScope("lesson")
    }
    inputRef.current?.focus()
    clearDraft()
  }, [draft, currentLessonKey, clearDraft])

  const lessonNotes = React.useMemo(
    () => (currentLessonKey ? notes.filter((n) => n.lessonKey === currentLessonKey) : []),
    [notes, currentLessonKey],
  )

  const visibleNotes = React.useMemo(() => {
    if (scope === "lesson" && currentLessonKey) return lessonNotes
    if (scope === "open") return notes.filter((n) => n.status === "open")
    return notes
  }, [scope, currentLessonKey, lessonNotes, notes])

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault()
    const created = addNote({
      lessonKey: currentLessonKey ?? "general",
      question,
      quote: quote || undefined,
    })
    if (created) {
      setQuestion("")
      setQuote("")
    }
  }

  const handleUpdateAnswer = (id: string, answer: string, resolve = false) => {
    updateNote(id, { answer })
    if (resolve) toggleNoteStatus(id)
  }

  const handleExport = () => {
    const md = exportNotesMarkdown(notes, formatLessonLabel)
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(md).catch(() => {})
    }
    if (typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = "rl-questions.md"
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
    }
    setExported(true)
    window.setTimeout(() => setExported(false), 1800)
  }

  const scopeOptions: { value: Scope; label: string }[] = currentLessonKey
    ? [
        { value: "lesson", label: `本课 (${lessonNotes.length})` },
        { value: "open", label: `待巩固 (${openCount})` },
        { value: "all", label: `全部 (${notes.length})` },
      ]
    : [
        { value: "open", label: `待巩固 (${openCount})` },
        { value: "all", label: `全部 (${notes.length})` },
      ]

  return (
    <div className="flex h-full flex-col bg-sunken text-foreground">
      {/* 顶部标题栏 */}
      <div className="flex h-14 shrink-0 items-center justify-between gap-2 border-b px-4">
        <div className="flex items-center gap-2">
          <MessageSquarePlus className="h-4 w-4 text-muted-foreground" />
          <span className="text-sm font-semibold">问题记录</span>
          <span className="tabular text-xs text-muted-foreground">{openCount} 待巩固</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleExport}
            disabled={notes.length === 0}
            aria-label="导出 Markdown"
            className="inline-flex h-8 items-center gap-1 rounded-md border bg-background px-2 text-xs font-medium text-foreground transition-colors hover:bg-muted disabled:opacity-40"
          >
            {exported ? <Check className="h-3.5 w-3.5" style={{ color: "var(--c-good)" }} /> : <Download className="h-3.5 w-3.5" />}
            <span>{exported ? "已导出" : "导出"}</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="收起问题记录栏"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <PanelRightClose className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* 新增问题表单 */}
      <form onSubmit={handleSubmit} className="shrink-0 space-y-2 border-b p-4">
        {quote && (
          <div className="flex items-start gap-2 rounded-md border bg-background px-2.5 py-2 text-xs text-muted-foreground">
            <span className="line-clamp-3 flex-1 leading-relaxed">「{quote}」</span>
            <button
              type="button"
              onClick={() => setQuote("")}
              aria-label="清除引文"
              className="shrink-0 rounded p-0.5 text-muted-foreground hover:text-foreground"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        <textarea
          ref={inputRef}
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
              e.preventDefault()
              handleSubmit()
            }
          }}
          placeholder={
            currentLessonKey
              ? "记下这节课卡住的问题，或在正文划词点「记为疑问」…"
              : "记下待巩固的问题，后续可回看复盘…"
          }
          aria-label="记录新问题"
          className="w-full resize-none rounded-md border bg-background px-3 py-2 text-sm leading-relaxed text-foreground placeholder:text-muted-foreground focus:border-accent focus:outline-none"
        />
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs text-muted-foreground">
            <kbd className="keycap">Ctrl</kbd> + <kbd className="keycap">↵</kbd> 提交
          </span>
          <button
            type="submit"
            disabled={!question.trim()}
            className="inline-flex h-8 items-center rounded-md border border-accent bg-accent px-3 text-xs font-medium text-accent-foreground transition-opacity hover:opacity-90 disabled:opacity-40"
          >
            记下问题
          </button>
        </div>
      </form>

      {/* 视角切换 */}
      <div className="shrink-0 border-b px-4 py-2.5">
        <Segmented
          ariaLabel="问题筛选范围"
          value={scope}
          onValueChange={setScope}
          options={scopeOptions}
        />
      </div>

      {/* 问题列表 */}
      <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto p-4">
        {visibleNotes.length === 0 ? (
          <div className="rounded-lg border border-dashed px-3 py-6 text-center text-xs leading-relaxed text-muted-foreground">
            {scope === "open"
              ? "当前没有待巩固的问题。学到卡点时随手记下来，回头逐条销项。"
              : scope === "lesson"
                ? "这节课还没有记录。选中正文任意句子即可一键带入，或在上方直接输入。"
                : "还没有问题记录。"}
          </div>
        ) : (
          visibleNotes.map((note) => (
            <NoteCard
              key={note.id}
              note={note}
              showLessonLink={scope !== "lesson"}
              onToggleStatus={toggleNoteStatus}
              onUpdateAnswer={handleUpdateAnswer}
              onDelete={removeNote}
            />
          ))
        )}
      </div>
    </div>
  )
}
