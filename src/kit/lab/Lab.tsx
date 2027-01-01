import * as React from "react"
import { RotateCcw } from "lucide-react"
import clsx from "clsx"

export interface LabProps {
  title: string
  hint?: string
  onReset?: () => void
  actions?: React.ReactNode
  children: React.ReactNode
}

export function Lab({ title, hint, onReset, actions, children }: LabProps) {
  return (
    <section
      data-lab
      className="@container my-6 overflow-clip rounded-xl border bg-background"
    >
      <header className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
        <div className="min-w-0 flex-1">
          <h3 className="m-0 text-sm font-semibold text-foreground">{title}</h3>
          {hint && <p className="m-0 mt-0.5 text-xs leading-normal text-muted-foreground">{hint}</p>}
        </div>
        {(actions || onReset) && (
          <div className="flex shrink-0 items-center gap-2">
            {actions}
            {onReset && (
              <button
                type="button"
                onClick={onReset}
                aria-label="恢复初始值"
                className="inline-flex items-center gap-1 rounded-md border bg-background px-2.5 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>恢复初始值</span>
              </button>
            )}
          </div>
        )}
      </header>
      <div className="divide-y divide-border">{children}</div>
    </section>
  )
}

export function LabStage({
  plain = false,
  className,
  children,
}: {
  plain?: boolean
  className?: string
  children: React.ReactNode
}) {
  return (
    <div className={clsx("px-4 py-4", !plain && "bg-sunken", className)}>
      {children}
    </div>
  )
}

export function LabControls({
  columns = 2,
  className,
  children,
}: {
  columns?: 1 | 2 | 3
  className?: string
  children: React.ReactNode
}) {
  const gridClass =
    columns === 1
      ? "grid-cols-1"
      : columns === 3
        ? "grid-cols-1 @md:grid-cols-2 @xl:grid-cols-3"
        : "grid-cols-1 @md:grid-cols-2"
  return <div className={clsx("grid gap-x-5 gap-y-3 px-4 py-3.5", gridClass, className)}>{children}</div>
}

export function LabReadouts({
  className,
  children,
}: {
  className?: string
  children: React.ReactNode
}) {
  return (
    <div
      className={clsx(
        "grid grid-cols-2 gap-x-4 gap-y-2.5 px-4 py-3 @md:flex @md:flex-wrap @md:items-baseline @md:gap-x-6",
        className,
      )}
    >
      {children}
    </div>
  )
}

export function Readout({
  label,
  value,
  color,
  sub,
}: {
  label: React.ReactNode
  value: string
  color?: string
  sub?: React.ReactNode
}) {
  return (
    <div className="min-w-[5.5rem]">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="tabular mt-0.5 text-base font-semibold leading-tight" style={color ? { color } : undefined}>
        {value}
      </div>
      {sub && <div className="mt-0.5 text-xs text-muted-foreground">{sub}</div>}
    </div>
  )
}

export type LabNoteTone = "neutral" | "good" | "warn" | "bad"

const TONE_STYLE: Record<LabNoteTone, React.CSSProperties> = {
  neutral: { backgroundColor: "var(--sunken)", color: "var(--fg)" },
  good: { backgroundColor: "var(--surface-good)", color: "var(--fg)" },
  warn: { backgroundColor: "var(--surface-warn)", color: "var(--fg)" },
  bad: { backgroundColor: "var(--surface-bad)", color: "var(--fg)" },
}

export function LabNote({
  tone = "neutral",
  children,
}: {
  tone?: LabNoteTone
  children: React.ReactNode
}) {
  return (
    <div className="px-4 py-2.5 text-sm leading-relaxed" style={TONE_STYLE[tone]}>
      {children}
    </div>
  )
}
