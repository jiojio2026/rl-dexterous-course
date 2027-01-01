import * as React from "react"

export type ThemeMode = "light" | "dark"

const STORAGE_KEY = "rl_leason_theme_v1"

function systemTheme(): ThemeMode {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return "light"
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"
}

function readStoredTheme(): ThemeMode | null {
  if (typeof window === "undefined") return null
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    return raw === "light" || raw === "dark" ? raw : null
  } catch {
    return null
  }
}

export function applyStoredTheme(): ThemeMode {
  const stored = readStoredTheme()
  const active = stored ?? systemTheme()
  if (typeof document !== "undefined") {
    if (stored) {
      document.documentElement.setAttribute("data-theme", stored)
    } else {
      document.documentElement.removeAttribute("data-theme")
    }
  }
  return active
}

export function useTheme() {
  const [theme, setTheme] = React.useState<ThemeMode>(() => applyStoredTheme())

  React.useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return
    const mq = window.matchMedia("(prefers-color-scheme: dark)")
    const onChange = () => {
      if (!readStoredTheme()) {
        setTheme(mq.matches ? "dark" : "light")
      }
    }
    mq.addEventListener?.("change", onChange)
    return () => mq.removeEventListener?.("change", onChange)
  }, [])

  const toggle = React.useCallback(() => {
    setTheme((prev) => {
      const next: ThemeMode = prev === "dark" ? "light" : "dark"
      const sys = systemTheme()
      try {
        if (next === sys) {
          window.localStorage.removeItem(STORAGE_KEY)
          document.documentElement.removeAttribute("data-theme")
        } else {
          window.localStorage.setItem(STORAGE_KEY, next)
          document.documentElement.setAttribute("data-theme", next)
        }
      } catch {
        document.documentElement.setAttribute("data-theme", next)
      }
      return next
    })
  }, [])

  return { theme, toggle }
}
