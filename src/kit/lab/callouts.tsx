import * as React from "react"
import { AlertTriangle, Info, Lightbulb } from "lucide-react"

interface CalloutProps {
  title?: string
  children: React.ReactNode
}

function Callout({
  title,
  defaultTitle,
  icon,
  surface,
  border,
  accent,
  children,
}: CalloutProps & {
  defaultTitle: string
  icon: React.ReactNode
  surface: string
  border: string
  accent: string
}) {
  return (
    <aside
      className="my-5 rounded-lg border px-4 py-3 text-sm leading-relaxed"
      style={{ backgroundColor: surface, borderColor: border }}
    >
      <div className="mb-1.5 flex items-center gap-1.5 font-semibold" style={{ color: accent }}>
        {icon}
        <span>{title ?? defaultTitle}</span>
      </div>
      <div className="[&>p:first-child]:mt-0 [&>p:last-child]:mb-0">{children}</div>
    </aside>
  )
}

export function Note({ title, children }: CalloutProps) {
  return (
    <Callout
      title={title}
      defaultTitle="补充说明"
      icon={<Info className="h-4 w-4 shrink-0" />}
      surface="var(--surface-info)"
      border="var(--border-info)"
      accent="var(--c-value)"
    >
      {children}
    </Callout>
  )
}

export function Tip({ title, children }: CalloutProps) {
  return (
    <Callout
      title={title}
      defaultTitle="工程提示"
      icon={<Lightbulb className="h-4 w-4 shrink-0" />}
      surface="var(--surface-good)"
      border="var(--border-good)"
      accent="var(--c-good)"
    >
      {children}
    </Callout>
  )
}

export function Warn({ title, children }: CalloutProps) {
  return (
    <Callout
      title={title}
      defaultTitle="常见陷阱"
      icon={<AlertTriangle className="h-4 w-4 shrink-0" />}
      surface="var(--surface-warn)"
      border="var(--border-warn)"
      accent="var(--c-reward)"
    >
      {children}
    </Callout>
  )
}

export function Figure({ caption, children }: { caption?: string; children: React.ReactNode }) {
  return (
    <figure className="my-6 rounded-lg border bg-sunken p-4">
      <div className="flex justify-center overflow-x-auto">{children}</div>
      {caption && <figcaption className="mt-2.5 text-center text-xs text-muted-foreground">{caption}</figcaption>}
    </figure>
  )
}
