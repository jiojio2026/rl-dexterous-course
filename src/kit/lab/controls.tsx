import * as React from "react"
import { Pause, Play } from "lucide-react"
import clsx from "clsx"
import { fixed } from "./format"
import { clamp } from "./math"
import type { Playback } from "./hooks"

export interface SliderFieldProps {
  label: React.ReactNode
  value: number
  onChange: (value: number) => void
  min: number
  max: number
  step?: number
  log?: boolean
  unit?: string
  format?: (value: number) => string
  color?: string
}

const LOG_STEPS = 1000

function toLogPos(value: number, min: number, max: number): number {
  const lo = Math.max(min, 1e-12)
  const hi = Math.max(max, lo * 1.0001)
  const v = clamp(value, lo, hi)
  return Math.round(((Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * LOG_STEPS)
}

function fromLogPos(pos: number, min: number, max: number, step?: number): number {
  const lo = Math.max(min, 1e-12)
  const hi = Math.max(max, lo * 1.0001)
  const t = clamp(pos / LOG_STEPS, 0, 1)
  let raw = lo * (hi / lo) ** t
  if (step && step > 0) {
    raw = Math.round(raw / step) * step
  }
  return clamp(raw, lo, hi)
}

function formatSliderValue(value: number, step?: number, unit?: string, format?: (v: number) => string): string {
  if (format) return format(value)
  if (!Number.isFinite(value)) return "—"
  let digits = 2
  if (step !== undefined && step >= 1) digits = 0
  else if (step !== undefined && step >= 0.1) digits = 1
  else if (step !== undefined && step < 0.01) digits = 3
  const num = fixed(value, digits)
  return unit ? `${num} ${unit}` : num
}

export function SliderField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  log = false,
  unit,
  format,
  color,
}: SliderFieldProps) {
  const id = React.useId()
  const display = formatSliderValue(value, step, unit, format)
  const inputMin = log ? 0 : min
  const inputMax = log ? LOG_STEPS : max
  const inputStep = log ? 1 : (step ?? (max - min) / 100)
  const inputVal = log ? toLogPos(value, min, max) : clamp(value, min, max)

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const num = Number(e.target.value)
    if (!Number.isFinite(num)) return
    if (log) {
      onChange(fromLogPos(num, min, max, step))
    } else {
      onChange(clamp(num, min, max))
    }
  }

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <label htmlFor={id} className="font-medium text-foreground">
          {label}
        </label>
        <span className="tabular font-semibold" style={color ? { color } : undefined}>
          {display}
        </span>
      </div>
      <input
        id={id}
        type="range"
        className="lab-range"
        min={inputMin}
        max={inputMax}
        step={inputStep}
        value={inputVal}
        onChange={handleChange}
        style={color ? ({ "--range-color": color } as React.CSSProperties) : undefined}
      />
    </div>
  )
}

export interface SwitchFieldProps {
  label: React.ReactNode
  checked: boolean
  onChange: (checked: boolean) => void
  hint?: string
}

export function SwitchField({ label, checked, onChange, hint }: SwitchFieldProps) {
  return (
    <div className="flex items-center justify-between gap-3 py-0.5">
      <div className="min-w-0">
        <div className="text-xs font-medium text-foreground">{label}</div>
        {hint && <div className="text-xs text-muted-foreground">{hint}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={typeof label === "string" ? label : "切换开关"}
        onClick={() => onChange(!checked)}
        className="relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors"
        style={{
          backgroundColor: checked ? "var(--accent)" : "var(--muted)",
          borderColor: checked ? "var(--accent)" : "var(--border-c)",
        }}
      >
        <span
          className={clsx(
            "inline-block h-4 w-4 rounded-full transition-transform",
            checked ? "translate-x-5" : "translate-x-1",
          )}
          style={{ backgroundColor: checked ? "var(--accent-fg)" : "var(--muted-fg)" }}
        />
      </button>
    </div>
  )
}

export interface SegmentedOption<T extends string> {
  value: T
  label: string
}

export function Segmented<T extends string>({
  value,
  onValueChange,
  options,
  ariaLabel,
}: {
  value: T
  onValueChange: (value: T) => void
  options: readonly SegmentedOption<T>[]
  ariaLabel?: string
}) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap rounded-md border bg-muted p-0.5"
    >
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onValueChange(opt.value)}
            className={clsx(
              "rounded px-2.5 py-1 text-xs font-medium transition-colors",
              active ? "bg-background text-foreground" : "text-muted-foreground hover:text-foreground",
            )}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}

export function ControlField({
  label,
  children,
}: {
  label: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <div className="text-xs font-medium text-foreground">{label}</div>
      <div className="flex flex-wrap items-center gap-2">{children}</div>
    </div>
  )
}

export function Button({
  variant = "secondary",
  className,
  type = "button",
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary"
}) {
  return (
    <button
      type={type}
      {...rest}
      className={clsx(
        "inline-flex items-center justify-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50",
        variant === "primary"
          ? "border-accent bg-accent text-accent-foreground hover:opacity-90"
          : "bg-background text-foreground hover:bg-muted",
        className,
      )}
    />
  )
}

export function PlayButton({ playback }: { playback: Playback }) {
  return (
    <Button onClick={playback.toggle} aria-label={playback.playing ? "暂停" : "播放"}>
      {playback.playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
      <span>{playback.playing ? "暂停" : "播放"}</span>
    </Button>
  )
}
