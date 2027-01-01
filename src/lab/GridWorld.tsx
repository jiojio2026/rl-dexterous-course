import * as React from "react"
import { clamp } from "@/kit/lab/math"
import { fixed } from "@/kit/lab/format"
import { trace } from "./colors"
import { ACTION_DELTAS, stateToRc } from "./rl/gridworld"

export type CellKind = "wall" | "goal" | "pit" | "cliff" | "start"

export interface GridWorldProps {
  rows: number
  cols: number
  kinds?: Record<number, CellKind>
  values?: readonly number[]
  showValues?: boolean
  valueDigits?: number
  /** 每个状态的贪心动作（单个动作索引 0..3 或动作数组）。 */
  arrows?: readonly (number | readonly number[] | null)[]
  /** 每个状态四个方向的概率（[上, 右, 下, 左]），用于按概率粗细画箭头。 */
  actionProbs?: readonly (readonly number[])[]
  /** 叠加在格子上的概率数字（例如转移概率）。 */
  cellProbs?: Record<number, number>
  labels?: Record<number, string>
  agent?: number
  selected?: number
  path?: readonly number[]
  cellSize?: number
  onCellClick?: (s: number) => void
  ariaLabel?: string
}

function arrowSegment(cx: number, cy: number, a: number, len: number): [number, number, number, number] {
  const [dr, dc] = ACTION_DELTAS[a]
  return [cx, cy, cx + dc * len, cy + dr * len]
}

export function GridWorld({
  rows,
  cols,
  kinds = {},
  values,
  showValues = true,
  valueDigits = 1,
  arrows,
  actionProbs,
  cellProbs,
  labels = {},
  agent,
  selected,
  path,
  cellSize,
  onCellClick,
  ariaLabel = "网格世界",
}: GridWorldProps) {
  const size = cellSize ?? (cols > 6 ? 44 : 66)
  const pad = 6
  const width = cols * size + pad * 2
  const height = rows * size + pad * 2
  const markerId = React.useId()

  let maxAbs = 0
  if (values) {
    for (const v of values) {
      if (Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v))
    }
  }
  if (maxAbs < 1e-6) maxAbs = 1

  const center = (s: number): [number, number] => {
    const [r, c] = stateToRc(s, cols)
    return [pad + c * size + size / 2, pad + r * size + size / 2]
  }

  const pathPoints =
    path && path.length > 1
      ? path
          .filter((s) => s >= 0 && s < rows * cols)
          .map((s) => {
            const [cx, cy] = center(s)
            return `${cx.toFixed(1)},${cy.toFixed(1)}`
          })
          .join(" ")
      : null

  return (
    <div className="flex justify-center overflow-x-auto">
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={ariaLabel}
        className="block max-w-full select-none"
      >
        <defs>
          <marker
            id={markerId}
            viewBox="0 0 10 10"
            refX="7"
            refY="5"
            markerWidth="5"
            markerHeight="5"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 8 5 L 0 9 z" fill="var(--c-policy)" />
          </marker>
        </defs>

        {Array.from({ length: rows * cols }, (_, s) => {
          const [r, c] = stateToRc(s, cols)
          const x = pad + c * size
          const y = pad + r * size
          const cx = x + size / 2
          const cy = y + size / 2
          const kind = kinds[s]
          const val = values?.[s]
          const prob = cellProbs?.[s]
          const isSelected = selected === s

          let fill = "var(--bg)"
          let fillOpacity = 1

          if (kind === "wall") {
            fill = "var(--muted-fg)"
            fillOpacity = 0.35
          } else if (kind === "goal") {
            fill = trace.good
            fillOpacity = 0.25
          } else if (kind === "pit" || kind === "cliff") {
            fill = trace.loss
            fillOpacity = 0.25
          } else if (prob !== undefined && prob > 0) {
            fill = trace.policy
            fillOpacity = clamp(0.12 + prob * 0.5, 0.12, 0.65)
          } else if (val !== undefined && Number.isFinite(val) && Math.abs(val) > 1e-6) {
            fill = val >= 0 ? trace.value : trace.loss
            fillOpacity = clamp((Math.abs(val) / maxAbs) * 0.42, 0.05, 0.45)
          }

          const rawArrows = arrows?.[s]
          const arrowList: number[] =
            rawArrows === undefined || rawArrows === null
              ? []
              : typeof rawArrows === "number"
                ? [rawArrows]
                : [...rawArrows]

          const probs = actionProbs?.[s]
          const customLabel = labels[s]

          return (
            <g
              key={s}
              onClick={onCellClick ? () => onCellClick(s) : undefined}
              role={onCellClick ? "button" : undefined}
              tabIndex={onCellClick ? 0 : undefined}
              aria-label={onCellClick ? `格子 ${r + 1} 行 ${c + 1} 列` : undefined}
              onKeyDown={
                onCellClick
                  ? (e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault()
                        onCellClick(s)
                      }
                    }
                  : undefined
              }
              style={onCellClick ? { cursor: "pointer" } : undefined}
            >
              <rect
                x={x + 1}
                y={y + 1}
                width={size - 2}
                height={size - 2}
                rx={4}
                fill="var(--bg)"
                stroke="none"
              />
              <rect
                x={x + 1}
                y={y + 1}
                width={size - 2}
                height={size - 2}
                rx={4}
                fill={fill}
                fillOpacity={fillOpacity}
                stroke={isSelected ? trace.reward : "var(--border-c)"}
                strokeWidth={isSelected ? 2.4 : 1}
              />

              {/* 策略箭头（单向或多向贪心） */}
              {kind !== "wall" &&
                arrowList.map((a) => {
                  const [x1, y1, x2, y2] = arrowSegment(cx, cy, a, size * 0.27)
                  return (
                    <line
                      key={a}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={trace.policy}
                      strokeWidth={1.8}
                      strokeLinecap="round"
                      markerEnd={`url(#${markerId})`}
                    />
                  )
                })}

              {/* 概率加权箭头 */}
              {kind !== "wall" &&
                probs &&
                probs.map((p, a) => {
                  if (!Number.isFinite(p) || p <= 0.01) return null
                  const len = size * (0.14 + 0.22 * clamp(p, 0, 1))
                  const [x1, y1, x2, y2] = arrowSegment(cx, cy, a, len)
                  return (
                    <line
                      key={a}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={trace.policy}
                      strokeWidth={1 + 2.6 * clamp(p, 0, 1)}
                      strokeOpacity={0.35 + 0.65 * clamp(p, 0, 1)}
                      strokeLinecap="round"
                      markerEnd={`url(#${markerId})`}
                    />
                  )
                })}

              {/* 格子文字 */}
              {customLabel ? (
                <text
                  x={cx}
                  y={cy + 4}
                  textAnchor="middle"
                  fontSize={size < 50 ? 10 : 12}
                  fontWeight={600}
                  fill="var(--fg)"
                  className="tabular"
                >
                  {customLabel}
                </text>
              ) : kind === "wall" ? (
                <text x={cx} y={cy + 4} textAnchor="middle" fontSize={11} fill="var(--muted-fg)">
                  墙
                </text>
              ) : prob !== undefined && prob > 0 ? (
                <text
                  x={cx}
                  y={cy + 4}
                  textAnchor="middle"
                  fontSize={12}
                  fontWeight={600}
                  fill="var(--fg)"
                  className="tabular"
                >
                  {fixed(prob * 100, 0)}%
                </text>
              ) : showValues && val !== undefined && Number.isFinite(val) ? (
                <text
                  x={cx}
                  y={arrowList.length > 0 ? y + size - 7 : cy + 4}
                  textAnchor="middle"
                  fontSize={size < 50 ? 10 : 11}
                  fontWeight={500}
                  fill="var(--fg)"
                  className="tabular"
                >
                  {fixed(val, valueDigits)}
                </text>
              ) : kind === "start" ? (
                <text x={cx} y={cy + 4} textAnchor="middle" fontSize={11} fill="var(--muted-fg)">
                  起点
                </text>
              ) : kind === "goal" ? (
                <text x={cx} y={cy + 4} textAnchor="middle" fontSize={11} fontWeight={600} fill={trace.good}>
                  终点
                </text>
              ) : kind === "cliff" ? (
                <text x={cx} y={cy + 4} textAnchor="middle" fontSize={10} fill={trace.loss}>
                  悬崖
                </text>
              ) : kind === "pit" ? (
                <text x={cx} y={cy + 4} textAnchor="middle" fontSize={11} fontWeight={600} fill={trace.loss}>
                  陷阱
                </text>
              ) : null}
            </g>
          )
        })}

        {/* 轨迹折线 */}
        {pathPoints && (
          <polyline
            points={pathPoints}
            fill="none"
            stroke={trace.reward}
            strokeWidth={2.5}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* 智能体圆点 */}
        {agent !== undefined && agent >= 0 && agent < rows * cols && (() => {
          const [cx, cy] = center(agent)
          return (
            <circle
              cx={cx}
              cy={cy}
              r={size * 0.16}
              fill={trace.reward}
              stroke="var(--bg)"
              strokeWidth={2}
            />
          )
        })()}
      </svg>
    </div>
  )
}
