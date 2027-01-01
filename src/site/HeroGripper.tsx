import * as React from "react"
import { Link } from "react-router"
import { ArrowRight, RotateCcw } from "lucide-react"
import { lessonPath } from "@/curriculum/curriculum"
import { trace } from "@/lab"

const SLOTS = 5
const START_POS = 1
const TARGET_POS = 3

/**
 * 首页首屏的可交互锚点：简化版 1D 夹爪对准抓取。
 * 让读者打开首页点三下，立刻感受到「状态 → 动作 → 奖励」的试错闭环。
 */
export function HeroGripper() {
  const [pos, setPos] = React.useState(START_POS)
  const [steps, setSteps] = React.useState(0)
  const [total, setTotal] = React.useState(0)
  const [lastReward, setLastReward] = React.useState<number | null>(null)
  const [caught, setCaught] = React.useState(false)

  const reset = () => {
    setPos(START_POS)
    setSteps(0)
    setTotal(0)
    setLastReward(null)
    setCaught(false)
  }

  const act = (action: "left" | "right" | "grasp") => {
    if (caught) return
    if (action === "left") {
      setPos((p) => Math.max(0, p - 1))
      setSteps((s) => s + 1)
      setTotal((t) => t - 1)
      setLastReward(-1)
      return
    }
    if (action === "right") {
      setPos((p) => Math.min(SLOTS - 1, p + 1))
      setSteps((s) => s + 1)
      setTotal((t) => t - 1)
      setLastReward(-1)
      return
    }
    setSteps((s) => s + 1)
    if (pos === TARGET_POS) {
      setTotal((t) => t + 10)
      setLastReward(10)
      setCaught(true)
    } else {
      setTotal((t) => t - 5)
      setLastReward(-5)
    }
  }

  return (
    <div className="overflow-clip rounded-xl border bg-sunken">
      <div className="flex items-center justify-between gap-2 border-b bg-background px-4 py-3">
        <div>
          <div className="text-sm font-semibold text-foreground">先点三下，让夹爪抓到方块</div>
          <div className="text-xs text-muted-foreground">每移动一步 −1，对准后抓 +10，抓空 −5</div>
        </div>
        <button
          type="button"
          onClick={reset}
          aria-label="重置首页演示"
          className="inline-flex h-8 items-center gap-1 rounded-md border bg-sunken px-2.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>重置</span>
        </button>
      </div>

      <div className="px-4 py-5">
        <svg
          width={380}
          height={120}
          viewBox="0 0 380 120"
          role="img"
          aria-label="五格导轨上的夹爪与方块"
          className="mx-auto block w-full max-w-[380px] select-none"
        >
          <line x1={38} y1={42} x2={342} y2={42} stroke="var(--border-c)" strokeWidth={3} />
          {Array.from({ length: SLOTS }, (_, i) => {
            const cx = 42 + i * 74
            const isTarget = i === TARGET_POS
            const isAgent = i === pos
            return (
              <g key={i}>
                <rect
                  x={cx - 26}
                  y={58}
                  width={52}
                  height={40}
                  rx={6}
                  fill={isTarget ? trace.good : "var(--bg)"}
                  fillOpacity={isTarget ? 0.16 : 1}
                  stroke={isAgent ? trace.reward : isTarget ? trace.good : "var(--border-c)"}
                  strokeWidth={isAgent ? 2.2 : 1.2}
                />
                <text x={cx} y={113} textAnchor="middle" fontSize={12} fill="var(--muted-fg)" className="tabular">
                  {i}
                </text>
                {isTarget && (
                  <rect
                    x={cx - 11}
                    y={68}
                    width={22}
                    height={20}
                    rx={3}
                    fill={trace.good}
                    fillOpacity={caught ? 0.95 : 0.72}
                  />
                )}
                {isAgent && (
                  <g>
                    <rect x={cx - 11} y={14} width={22} height={14} rx={3} fill={trace.reward} />
                    <line
                      x1={cx - 7}
                      y1={28}
                      x2={caught ? cx - 9 : cx - 12}
                      y2={50}
                      stroke={trace.reward}
                      strokeWidth={2.5}
                      strokeLinecap="round"
                    />
                    <line
                      x1={cx + 7}
                      y1={28}
                      x2={caught ? cx + 9 : cx + 12}
                      y2={50}
                      stroke={trace.reward}
                      strokeWidth={2.5}
                      strokeLinecap="round"
                    />
                  </g>
                )}
              </g>
            )
          })}
        </svg>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => act("left")}
              disabled={caught}
              className="inline-flex h-8 items-center rounded-md border bg-background px-3 text-xs font-medium text-foreground transition-colors hover:bg-muted disabled:opacity-40"
            >
              左移
            </button>
            <button
              type="button"
              onClick={() => act("right")}
              disabled={caught}
              className="inline-flex h-8 items-center rounded-md border bg-background px-3 text-xs font-medium text-foreground transition-colors hover:bg-muted disabled:opacity-40"
            >
              右移
            </button>
            <button
              type="button"
              onClick={() => act("grasp")}
              disabled={caught}
              className="inline-flex h-8 items-center rounded-md border border-accent bg-accent px-3.5 text-xs font-medium text-accent-foreground transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              抓
            </button>
          </div>

          <div className="flex items-center gap-4 text-xs tabular">
            <span className="text-muted-foreground">
              步数 <strong className="text-foreground">{steps}</strong>
            </span>
            <span className="text-muted-foreground">
              累计回报{" "}
              <strong style={{ color: total > 0 ? trace.good : total < 0 ? trace.loss : "var(--fg)" }}>
                {total > 0 ? `+${total}` : total}
              </strong>
            </span>
          </div>
        </div>
      </div>

      <div
        className="flex flex-wrap items-center justify-between gap-2 border-t px-4 py-2.5 text-xs leading-relaxed"
        style={{
          backgroundColor: caught
            ? "var(--surface-good)"
            : lastReward === -5
              ? "var(--surface-bad)"
              : "var(--bg)",
        }}
      >
        <span className="text-foreground">
          {caught
            ? `抓到了，用时 ${steps} 步（最优 3 步得 +8）。让 20 个关节自己摸出这套动作，就是强化学习。`
            : lastReward === -5
              ? `在位置 ${pos} 抓空了（−5），先移动到位置 ${TARGET_POS} 再抓。`
              : `当前状态 s = ${pos}，目标在 ${TARGET_POS}。环境只给分数，不给标准答案。`}
        </span>
        {caught && (
          <Link
            to={lessonPath("intro/what-is-rl")}
            className="inline-flex shrink-0 items-center gap-1 font-medium no-underline"
            style={{ color: trace.good }}
          >
            <span>进入第 1 课</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        )}
      </div>
    </div>
  )
}
