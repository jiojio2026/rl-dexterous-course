import * as React from "react"

export type NoteStatus = "open" | "resolved"

export interface QuestionNote {
  id: string
  lessonKey: string
  question: string
  quote?: string
  answer?: string
  status: NoteStatus
  createdAt: number
  updatedAt: number
}

export interface NoteDraft {
  lessonKey?: string
  question?: string
  quote?: string
  nonce: number
}

const STORAGE_KEY = "rl_leason_notes_v1"
const PANEL_KEY = "rl_leason_notes_open_v1"

function readNotes(): QuestionNote[] {
  if (typeof window === "undefined") return []
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter(
      (item): item is QuestionNote =>
        Boolean(item) &&
        typeof item.id === "string" &&
        typeof item.lessonKey === "string" &&
        typeof item.question === "string" &&
        (item.status === "open" || item.status === "resolved"),
    )
  } catch {
    return []
  }
}

function writeNotes(notes: QuestionNote[]): void {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(notes))
  } catch {
    // ignore storage errors
  }
}

function readDesktopOpen(): boolean {
  if (typeof window === "undefined") return true
  try {
    const raw = window.localStorage.getItem(PANEL_KEY)
    if (raw === "0") return false
    if (raw === "1") return true
    return true
  } catch {
    return true
  }
}

function writeDesktopOpen(open: boolean): void {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(PANEL_KEY, open ? "1" : "0")
  } catch {
    // ignore storage errors
  }
}

const noteListeners = new Set<() => void>()
const panelListeners = new Set<() => void>()

let desktopOpenState: boolean | null = null
let drawerOpenState = false
let draftState: NoteDraft | null = null
let draftSeq = 1

function getDesktopOpen(): boolean {
  if (desktopOpenState === null) desktopOpenState = readDesktopOpen()
  return desktopOpenState
}

function emitNotes() {
  for (const fn of noteListeners) fn()
}

function emitPanel() {
  for (const fn of panelListeners) fn()
}

function makeId(): string {
  return `n_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`
}

export function addNote(input: { lessonKey: string; question: string; quote?: string }): QuestionNote | null {
  const question = input.question.trim()
  if (!question) return null
  const quote = input.quote?.trim() || undefined
  const now = Date.now()
  const note: QuestionNote = {
    id: makeId(),
    lessonKey: input.lessonKey || "general",
    question,
    quote,
    status: "open",
    createdAt: now,
    updatedAt: now,
  }
  const next = [note, ...readNotes()]
  writeNotes(next)
  emitNotes()
  return note
}

export function toggleNoteStatus(id: string): void {
  const next = readNotes().map((n) =>
    n.id === id
      ? {
          ...n,
          status: (n.status === "open" ? "resolved" : "open") as NoteStatus,
          updatedAt: Date.now(),
        }
      : n,
  )
  writeNotes(next)
  emitNotes()
}

export function updateNote(id: string, patch: { question?: string; answer?: string }): void {
  const next = readNotes().map((n) => {
    if (n.id !== id) return n
    const q = patch.question !== undefined ? patch.question.trim() || n.question : n.question
    const a = patch.answer !== undefined ? patch.answer.trim() || undefined : n.answer
    return { ...n, question: q, answer: a, updatedAt: Date.now() }
  })
  writeNotes(next)
  emitNotes()
}

export function removeNote(id: string): void {
  const next = readNotes().filter((n) => n.id !== id)
  writeNotes(next)
  emitNotes()
}

export function clearAllNotesForTest(): void {
  writeNotes([])
  draftState = null
  drawerOpenState = false
  desktopOpenState = true
  emitNotes()
  emitPanel()
}

/** 从正文划词或随堂小题一键呼出问题栏并预填草稿。 */
export function requestNoteDraft(draft: { lessonKey?: string; question?: string; quote?: string }): void {
  draftState = { ...draft, nonce: draftSeq++ }
  const isWide = typeof window !== "undefined" && window.innerWidth >= 1280
  if (isWide) {
    desktopOpenState = true
    writeDesktopOpen(true)
    drawerOpenState = false
  } else {
    drawerOpenState = true
  }
  emitPanel()
}

export function clearNoteDraft(): void {
  draftState = null
  emitPanel()
}

export function setDesktopNotesOpen(open: boolean): void {
  desktopOpenState = open
  writeDesktopOpen(open)
  emitPanel()
}

export function setDrawerNotesOpen(open: boolean): void {
  drawerOpenState = open
  emitPanel()
}

export function toggleNotesPanel(isWideViewport: boolean): void {
  if (isWideViewport) {
    setDesktopNotesOpen(!getDesktopOpen())
  } else {
    setDrawerNotesOpen(!drawerOpenState)
  }
}

export function useNotes() {
  const [notes, setNotes] = React.useState<QuestionNote[]>(() => readNotes())

  React.useEffect(() => {
    const sync = () => setNotes(readNotes())
    noteListeners.add(sync)
    return () => {
      noteListeners.delete(sync)
    }
  }, [])

  const openCount = React.useMemo(() => notes.filter((n) => n.status === "open").length, [notes])

  return {
    notes,
    openCount,
    addNote,
    toggleNoteStatus,
    updateNote,
    removeNote,
  }
}

export function useNotesPanel() {
  const [, bump] = React.useState(0)

  React.useEffect(() => {
    const sync = () => bump((x) => x + 1)
    panelListeners.add(sync)
    return () => {
      panelListeners.delete(sync)
    }
  }, [])

  return {
    desktopOpen: getDesktopOpen(),
    drawerOpen: drawerOpenState,
    draft: draftState,
    setDesktopOpen: setDesktopNotesOpen,
    setDrawerOpen: setDrawerNotesOpen,
    togglePanel: toggleNotesPanel,
    clearDraft: clearNoteDraft,
  }
}

export function exportNotesMarkdown(
  notes: readonly QuestionNote[],
  getLessonTitle: (lessonKey: string) => string,
): string {
  if (notes.length === 0) {
    return "# 学习问题记录\n\n暂无记录。\n"
  }
  const groups = new Map<string, QuestionNote[]>()
  for (const note of notes) {
    const list = groups.get(note.lessonKey) ?? []
    list.push(note)
    groups.set(note.lessonKey, list)
  }

  const lines: string[] = [
    "# 强化学习课程 · 问题巩固清单",
    "",
    `- 总计：${notes.length} 条（待巩固 ${notes.filter((n) => n.status === "open").length} 条，已搞懂 ${notes.filter((n) => n.status === "resolved").length} 条）`,
    "",
  ]

  for (const [key, list] of groups.entries()) {
    lines.push(`## ${getLessonTitle(key)}`)
    lines.push("")
    for (const item of list) {
      const box = item.status === "resolved" ? "x" : " "
      lines.push(`- [${box}] ${item.question}`)
      if (item.quote) {
        lines.push(`  > ${item.quote.replace(/\s+/g, " ")}`)
      }
      if (item.answer) {
        lines.push(`  - 复盘：${item.answer.replace(/\n+/g, " ")}`)
      }
    }
    lines.push("")
  }
  return lines.join("\n")
}
