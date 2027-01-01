import * as React from "react"

const STORAGE_KEY = "rl_leason_done_v1"

function readSet(): Set<string> {
  if (typeof window === "undefined") return new Set()
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return new Set()
    const arr = JSON.parse(raw)
    return Array.isArray(arr) ? new Set(arr.filter((x) => typeof x === "string")) : new Set()
  } catch {
    return new Set()
  }
}

function writeSet(set: Set<string>): void {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify([...set]))
  } catch {
    // ignore storage errors
  }
}

const listeners = new Set<() => void>()

function emit() {
  for (const fn of listeners) fn()
}

export function useProgress() {
  const [done, setDone] = React.useState<Set<string>>(() => readSet())

  React.useEffect(() => {
    const sync = () => setDone(readSet())
    listeners.add(sync)
    return () => {
      listeners.delete(sync)
    }
  }, [])

  const toggle = React.useCallback((key: string) => {
    const next = readSet()
    if (next.has(key)) next.delete(key)
    else next.add(key)
    writeSet(next)
    setDone(next)
    emit()
  }, [])

  const isDone = React.useCallback((key: string) => done.has(key), [done])

  return { done, toggle, isDone }
}
