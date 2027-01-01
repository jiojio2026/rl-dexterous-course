import * as React from "react"
import { clamp, linspace, logspace } from "./math"
import { sig } from "./format"

export interface PlotAxis {
  min: number
  max: number
  log?: boolean
  label?: string
}

export interface PlotSeries {
  fn?: (x: number) => number
  points?: readonly [number, number][]
  label: string
  color: string
  dashed?: boolean
  step?: boolean
  area?: boolean
  bars?: boolean
}

export interface PlotMarker {
  x: number
  y: number
  label?: string
  color?: string
}

export interface PlotLine {
  x?: number
  y?: number
  label?: string
  color?: string
  dashed?: boolean
}

export interface PlotBand {
  x0: number
  x1: number
  label?: string
  color?: string
}

export interface PlotProps {
  height?: number
  x: PlotAxis
  y: PlotAxis
  series: readonly PlotSeries[]
  markers?: readonly PlotMarker[]
  lines?: readonly PlotLine[]
  bands?: readonly PlotBand[]
  ariaLabel?: string
}

function makeScale(axis: PlotAxis, px0: number, px1: number) {
  const isLog = Boolean(axis.log)
  const rawMin = isLog ? Math.max(axis.min, 1e-12) : axis.min
  const rawMax = isLog ? Math.max(axis.max, rawMin * 10) : axis.max === axis.min ? axis.min + 1 : axis.max
  const lo = isLog ? Math.log10(rawMin) : rawMin
  const hi = isLog ? Math.log10(rawMax) : rawMax
  const span = hi - lo || 1

  const toPx = (v: number): number | null => {
    if (!Number.isFinite(v)) return null
    if (isLog && v <= 0) return null
    const mapped = isLog ? Math.log10(v) : v
    if (!Number.isFinite(mapped)) return null
    const t = (mapped - lo) / span
    const px = px0 + t * (px1 - px0)
    return Number.isFinite(px) ? px : null
  }

  const ticks = (): number[] => {
    if (isLog) {
      const e0 = Math.ceil(lo)
      const e1 = Math.floor(hi)
      const out: number[] = []
      const step = Math.max(1, Math.ceil((e1 - e0) / 5))
      for (let e = e0; e <= e1; e += step) out.push(10 ** e)
      if (out.length === 0) out.push(rawMin, rawMax)
      return out
    }
    return linspace(rawMin, rawMax, 5)
  }

  return { toPx, ticks, rawMin, rawMax }
}

function formatTick(v: number, isLog?: boolean): string {
  if (!Number.isFinite(v)) return ""
  if (isLog) {
    const exp = Math.round(Math.log10(v))
    if (Math.abs(v - 10 ** exp) / Math.max(v, 1e-12) < 1e-3 && (exp >= 4 || exp <= -3)) {
      return `1e${exp}`
    }
  }
  if (Math.abs(v) >= 1e5) return v.toExponential(0)
  if (Math.abs(v) < 1e-10) return "0"
  return sig(v, 3)
}

function sampleSeries(s: PlotSeries, x: PlotAxis): [number, number][] {
  if (s.points) {
    return s.points.filter(([px, py]) => Number.isFinite(px) && Number.isFinite(py))
  }
  if (!s.fn) return []
  const xs = x.log ? logspace(Math.max(x.min, 1e-12), Math.max(x.max, 1e-11), 160) : linspace(x.min, x.max, 160)
  const out: [number, number][] = []
  for (const xv of xs) {
    const yv = s.fn(xv)
    if (Number.isFinite(xv) && Number.isFinite(yv)) {
      out.push([xv, yv])
    }
  }
  return out
}

export function Plot({
  height = 220,
  x,
  y,
  series,
  markers = [],
  lines = [],
  bands = [],
  ariaLabel,
}: PlotProps) {
  const wrapRef = React.useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = React.useState(520)

  React.useEffect(() => {
    const el = wrapRef.current
    if (!el || typeof ResizeObserver === "undefined") return
    const update = () => {
      const w = Math.floor(el.getBoundingClientRect().width)
      if (w >= 180) setWidth(w)
    }
    update()
    const obs = new ResizeObserver(update)
    obs.observe(el)
    return () => obs.disconnect()
  }, [])

  const padL = 52
  const padR = 16
  const padT = 14
  const padB = x.label ? 38 : 24
  const plotW = Math.max(100, width - padL - padR)
  const plotH = Math.max(80, height - padT - padB)
  const x0 = padL
  const x1 = padL + plotW
  const y0 = padT + plotH
  const y1 = padT

  const sx = makeScale(x, x0, x1)
  const sy = makeScale(y, y0, y1)
  const xTicks = sx.ticks()
  const yTicks = sy.ticks()

  const baseY = (() => {
    const zeroPx = y.log ? y0 : sy.toPx(0)
    return zeroPx === null ? y0 : clamp(zeroPx, y1, y0)
  })()

  const clipId = React.useId()

  return (
    <div ref={wrapRef} className="w-full">
      {series.length > 0 && (
        <div className="mb-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
          {series.map((s, idx) => (
            <span key={idx} className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-3.5 shrink-0"
                style={{
                  borderBottom: s.bars ? undefined : `2px ${s.dashed ? "dashed" : "solid"} ${s.color}`,
                  backgroundColor: s.bars ? s.color : undefined,
                  borderRadius: s.bars ? 2 : 0,
                  height: s.bars ? 8 : 2,
                }}
              />
              <span>{s.label}</span>
            </span>
          ))}
        </div>
      )}
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={ariaLabel ?? (y.label ? `${y.label} 曲线图` : "曲线图")}
        className="block w-full select-none overflow-visible"
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={x0} y={y1} width={plotW} height={plotH} />
          </clipPath>
        </defs>

        {/* 网格线与刻度 */}
        {yTicks.map((tv, i) => {
          const py = sy.toPx(tv)
          if (py === null) return null
          return (
            <g key={`yt-${i}`}>
              <line x1={x0} y1={py} x2={x1} y2={py} stroke="var(--border-c)" strokeWidth={1} />
              <text
                x={x0 - 6}
                y={py + 3.5}
                textAnchor="end"
                fontSize={11}
                fill="var(--muted-fg)"
                className="tabular"
              >
                {formatTick(tv, y.log)}
              </text>
            </g>
          )
        })}

        {xTicks.map((tv, i) => {
          const px = sx.toPx(tv)
          if (px === null) return null
          return (
            <g key={`xt-${i}`}>
              <line x1={px} y1={y1} x2={px} y2={y0} stroke="var(--border-c)" strokeWidth={1} strokeOpacity={0.6} />
              <text
                x={px}
                y={y0 + 14}
                textAnchor="middle"
                fontSize={11}
                fill="var(--muted-fg)"
                className="tabular"
              >
                {formatTick(tv, x.log)}
              </text>
            </g>
          )
        })}

        {/* 裁剪区内部：区间色带、参考线、曲线、柱状图、标记点 */}
        <g clipPath={`url(#${clipId})`}>
          {bands.map((b, idx) => {
            const bx0 = sx.toPx(b.x0)
            const bx1 = sx.toPx(b.x1)
            if (bx0 === null || bx1 === null) return null
            const left = clamp(Math.min(bx0, bx1), x0, x1)
            const right = clamp(Math.max(bx0, bx1), x0, x1)
            const w = Math.max(0, right - left)
            return (
              <g key={`band-${idx}`}>
                <rect
                  x={left}
                  y={y1}
                  width={w}
                  height={plotH}
                  fill={b.color ?? "var(--c-ref)"}
                  fillOpacity={0.14}
                />
                {b.label && w > 28 && (
                  <text
                    x={left + w / 2}
                    y={y1 + 14}
                    textAnchor="middle"
                    fontSize={11}
                    fill="var(--muted-fg)"
                  >
                    {b.label}
                  </text>
                )}
              </g>
            )
          })}

          {lines.map((ln, idx) => {
            const col = ln.color ?? "var(--c-ref)"
            const dash = ln.dashed === false ? undefined : "4 4"
            if (ln.x !== undefined) {
              const px = sx.toPx(ln.x)
              if (px === null) return null
              return (
                <g key={`ln-${idx}`}>
                  <line x1={px} y1={y1} x2={px} y2={y0} stroke={col} strokeWidth={1.2} strokeDasharray={dash} />
                  {ln.label && (
                    <text
                      x={clamp(px + 4, x0 + 4, x1 - 40)}
                      y={y1 + 14}
                      fontSize={11}
                      fill={col}
                    >
                      {ln.label}
                    </text>
                  )}
                </g>
              )
            }
            if (ln.y !== undefined) {
              const py = sy.toPx(ln.y)
              if (py === null) return null
              return (
                <g key={`ln-${idx}`}>
                  <line x1={x0} y1={py} x2={x1} y2={py} stroke={col} strokeWidth={1.2} strokeDasharray={dash} />
                  {ln.label && (
                    <text
                      x={x1 - 4}
                      y={clamp(py - 4, y1 + 12, y0 - 4)}
                      textAnchor="end"
                      fontSize={11}
                      fill={col}
                    >
                      {ln.label}
                    </text>
                  )}
                </g>
              )
            }
            return null
          })}

          {series.map((s, sIdx) => {
            const pts = sampleSeries(s, x)
            const mapped: [number, number][] = []
            for (const [pxv, pyv] of pts) {
              const px = sx.toPx(pxv)
              const py = sy.toPx(pyv)
              if (px !== null && py !== null) {
                mapped.push([clamp(px, x0 - 40, x1 + 40), clamp(py, y1 - 40, y0 + 40)])
              }
            }
            if (mapped.length === 0) return null

            if (s.bars) {
              const barW = clamp((plotW / Math.max(mapped.length, 1)) * 0.72, 2, 28)
              return (
                <g key={`s-${sIdx}`}>
                  {mapped.map(([px, py], i) => {
                    const top = Math.min(py, baseY)
                    const h = Math.max(1, Math.abs(baseY - py))
                    return (
                      <rect
                        key={i}
                        x={px - barW / 2}
                        y={top}
                        width={barW}
                        height={h}
                        fill={s.color}
                        fillOpacity={0.82}
                        rx={1.5}
                      />
                    )
                  })}
                </g>
              )
            }

            let d = ""
            for (let i = 0; i < mapped.length; i++) {
              const [px, py] = mapped[i]
              if (i === 0) {
                d += `M ${px.toFixed(2)} ${py.toFixed(2)}`
              } else if (s.step) {
                const prevY = mapped[i - 1][1]
                d += ` L ${px.toFixed(2)} ${prevY.toFixed(2)} L ${px.toFixed(2)} ${py.toFixed(2)}`
              } else {
                d += ` L ${px.toFixed(2)} ${py.toFixed(2)}`
              }
            }

            const areaD =
              s.area && mapped.length >= 2
                ? `${d} L ${mapped[mapped.length - 1][0].toFixed(2)} ${baseY.toFixed(2)} L ${mapped[0][0].toFixed(2)} ${baseY.toFixed(2)} Z`
                : null

            return (
              <g key={`s-${sIdx}`}>
                {areaD && <path d={areaD} fill={s.color} fillOpacity={0.14} stroke="none" />}
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={2}
                  strokeDasharray={s.dashed ? "5 4" : undefined}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              </g>
            )
          })}

          {markers.map((m, idx) => {
            const px = sx.toPx(m.x)
            const py = sy.toPx(m.y)
            if (px === null || py === null) return null
            const col = m.color ?? "var(--accent)"
            const cx = clamp(px, x0, x1)
            const cy = clamp(py, y1, y0)
            const anchorRight = cx > x1 - 75
            return (
              <g key={`m-${idx}`}>
                <circle cx={cx} cy={cy} r={4.5} fill={col} stroke="var(--bg)" strokeWidth={1.5} />
                {m.label && (
                  <text
                    x={anchorRight ? cx - 8 : cx + 8}
                    y={clamp(cy - 6, y1 + 12, y0 - 4)}
                    textAnchor={anchorRight ? "end" : "start"}
                    fontSize={11}
                    fontWeight={600}
                    fill={col}
                    className="tabular"
                  >
                    {m.label}
                  </text>
                )}
              </g>
            )
          })}
        </g>

        {/* 外边框 */}
        <rect x={x0} y={y1} width={plotW} height={plotH} fill="none" stroke="var(--border-c)" strokeWidth={1} />

        {/* 坐标轴标题 */}
        {x.label && (
          <text x={x0 + plotW / 2} y={height - 6} textAnchor="middle" fontSize={12} fill="var(--muted-fg)">
            {x.label}
          </text>
        )}
        {y.label && (
          <text
            x={14}
            y={y1 + plotH / 2}
            textAnchor="middle"
            fontSize={12}
            fill="var(--muted-fg)"
            transform={`rotate(-90 14 ${y1 + plotH / 2})`}
          >
            {y.label}
          </text>
        )}
      </svg>
    </div>
  )
}
