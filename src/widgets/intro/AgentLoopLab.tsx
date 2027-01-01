import * as React from "react"
import {
  Button,
  ControlField,
  Lab,
  LabControls,
  LabNote,
  LabReadouts,
  LabStage,
  Readout,
  fixed,
  int,
  mulberry32,
  trace,
  useSeed,
} from "@/lab"

export const TRACK_LEN = 7
export const START_POS = 1
export const TARGET_POS = 5
export const MAX_STEPS = 30

export type GripperAction = "left" | "right" | "grasp"

export interface StepRecord {
  t: number
  s: number
  a: GripperAction
  r: number
  sNext: number
  done: boolean
}

const ACTION_LABEL: Record<GripperAction, string> = {
  left: "左移",
  right: "右移",
  grasp: "抓",
}

export function stepGripper(
  pos: number,
  action: GripperAction,
  stepCount: number,
): { nextPos: number; reward: number; done: boolean; success: boolean } {
  const nextStep = stepCount + 1
  if (action === "left") {
    const nextPos = Math.max(0, pos - 1)
    return { nextPos, reward: -1, done: nextStep >= MAX_STEPS, success: false }
  }
  if (action === "right") {
    const nextPos = Math.min(TRACK_LEN - 1, pos + 1)
    return { nextPos, reward: -1, done: nextStep >= MAX_STEPS, success: false }
  }
  if (pos === TARGET_POS) {
    return { nextPos: pos, reward: 10, done: true, success: true }
  }
  return { nextPos: pos, reward: -5, done: nextStep >= MAX_STEPS, success: false }
}

export function evalRandomPolicy(episodes: number, seed: number): { avgReturn: number; successRate: number } {
  const rng = mulberry32(seed)
  const actions: GripperAction[] = ["left", "right", "grasp"]
  let totalReturn = 0
  let successes = 0

  for (let ep = 0; ep < episodes; ep++) {
    let pos = START_POS
    let steps = 0
    let done = false
    let epReturn = 0
    while (!done && steps < MAX_STEPS) {
      const a = actions[Math.floor(rng() * 3)]
      const res = stepGripper(pos, a, steps)
      pos = res.nextPos
      epReturn += res.reward
      done = res.done
      if (res.success) successes += 1
      steps += 1
    }
    totalReturn += epReturn
  }
  return {
    avgReturn: totalReturn / episodes,
    successRate: successes / episodes,
  }
}

export function AgentLoopLab() {
  const [pos, setPos] = React.useState(START_POS)
  const [done, setDone] = React.useState(false)
  const [success, setSuccess] = React.useState(false)
  const [history, setHistory] = React.useState<StepRecord[]>([])
  const [seed, reseed] = useSeed(2025)
  const [randomStats, setRandomStats] = React.useState<{ avgReturn: number; successRate: number } | null>(null)

  const totalReturn = history.reduce((acc, rec) => acc + rec.r, 0)
  const optimalReturn = 10 - (TARGET_POS - START_POS) // 4 步右移(-4) + 1 次抓(+10) = +6

  const resetEpisode = () => {
    setPos(START_POS)
    setDone(false)
    setSuccess(false)
    setHistory([])
  }

  const resetAll = () => {
    resetEpisode()
    setRandomStats(null)
  }

  const takeAction = (action: GripperAction) => {
    if (done) return
    const res = stepGripper(pos, action, history.length)
    const rec: StepRecord = {
      t: history.length,
      s: pos,
      a: action,
      r: res.reward,
      sNext: res.nextPos,
      done: res.done,
    }
    setPos(res.nextPos)
    setDone(res.done)
    setSuccess(res.success)
    setHistory((prev) => [...prev, rec])
  }

  const runRandomBenchmark = () => {
    const stats = evalRandomPolicy(100, seed)
    setRandomStats(stats)
    reseed()
  }

  const noteTone = success ? "good" : done ? "warn" : history.length > 0 && history[history.length - 1].r === -5 ? "bad" : "neutral"

  return (
    <Lab
      title="1D 夹爪对准实验台"
      hint="你是智能体：观察夹爪位置，点击「左移」「右移」「抓」，尽量用最少的步数抓到 5 号位的物体。"
      onReset={resetAll}
    >
      <LabStage>
        <div className="space-y-4">
          <div className="overflow-x-auto">
            <svg
              width={490}
              height={116}
              viewBox="0 0 490 116"
              role="img"
              aria-label="一维导轨上的夹爪与目标物体"
              className="mx-auto block max-w-full select-none"
            >
              {/* 导轨线 */}
              <line x1={35} y1={42} x2={455} y2={42} stroke="var(--border-c)" strokeWidth={3} />
              {Array.from({ length: TRACK_LEN }, (_, idx) => {
                const cx = 40 + idx * 68
                const isTarget = idx === TARGET_POS
                const isAgent = idx === pos
                return (
                  <g key={idx}>
                    <rect
                      x={cx - 26}
                      y={56}
                      width={52}
                      height={40}
                      rx={6}
                      fill={isTarget ? trace.good : "var(--bg)"}
                      fillOpacity={isTarget ? 0.16 : 1}
                      stroke={isAgent ? trace.reward : isTarget ? trace.good : "var(--border-c)"}
                      strokeWidth={isAgent ? 2.2 : 1.2}
                    />
                    <text x={cx} y={110} textAnchor="middle" fontSize={11} fill="var(--muted-fg)" className="tabular">
                      位置 {idx}
                    </text>
                    {isTarget && (
                      <rect
                        x={cx - 11}
                        y={66}
                        width={22}
                        height={20}
                        rx={3}
                        fill={trace.good}
                        fillOpacity={success ? 0.95 : 0.75}
                      />
                    )}
                    {isAgent && (
                      <g>
                        <rect x={cx - 10} y={14} width={20} height={14} rx={3} fill={trace.reward} />
                        <line x1={cx - 7} y1={28} x2={cx - 11} y2={48} stroke={trace.reward} strokeWidth={2.5} />
                        <line x1={cx + 7} y1={28} x2={cx + 11} y2={48} stroke={trace.reward} strokeWidth={2.5} />
                        <text x={cx} y={10} textAnchor="middle" fontSize={11} fontWeight={600} fill={trace.reward}>
                          夹爪
                        </text>
                      </g>
                    )}
                  </g>
                )
              })}
            </svg>
          </div>

          {/* 轨迹记录表 */}
          <div className="max-h-40 overflow-y-auto rounded-md border bg-background">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr className="border-b bg-muted text-muted-foreground">
                  <th className="px-2.5 py-1.5 text-left font-medium">步 t</th>
                  <th className="px-2.5 py-1.5 text-left font-medium">状态 s</th>
                  <th className="px-2.5 py-1.5 text-left font-medium">动作 a</th>
                  <th className="px-2.5 py-1.5 text-left font-medium">奖励 r</th>
                  <th className="px-2.5 py-1.5 text-left font-medium">下一状态 s&apos;</th>
                </tr>
              </thead>
              <tbody className="tabular">
                {history.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="px-2.5 py-3 text-center text-muted-foreground">
                      还没有动作。点击下方按钮开始一个回合（最优策略仅需 5 步，总回报 +{optimalReturn}）。
                    </td>
                  </tr>
                ) : (
                  history.slice(-8).map((rec) => (
                    <tr key={rec.t} className="border-b last:border-b-0">
                      <td className="px-2.5 py-1">{rec.t}</td>
                      <td className="px-2.5 py-1">{rec.s}</td>
                      <td className="px-2.5 py-1">{ACTION_LABEL[rec.a]}</td>
                      <td
                        className="px-2.5 py-1 font-medium"
                        style={{ color: rec.r > 0 ? trace.good : rec.r < -1 ? trace.loss : trace.reward }}
                      >
                        {rec.r > 0 ? `+${rec.r}` : rec.r}
                      </td>
                      <td className="px-2.5 py-1">{rec.sNext}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </LabStage>

      <LabControls columns={2}>
        <ControlField label="选择下一步动作">
          <Button onClick={() => takeAction("left")} disabled={done}>
            左移
          </Button>
          <Button onClick={() => takeAction("right")} disabled={done}>
            右移
          </Button>
          <Button variant="primary" onClick={() => takeAction("grasp")} disabled={done}>
            抓
          </Button>
          <Button onClick={resetEpisode}>新回合</Button>
        </ControlField>

        <ControlField label="对照基准">
          <Button onClick={runRandomBenchmark}>让随机策略跑 100 回合</Button>
        </ControlField>
      </LabControls>

      <LabReadouts>
        <Readout label="当前位置 s" value={int(pos)} color={trace.value} />
        <Readout label="已走步数" value={`${history.length} / ${MAX_STEPS}`} />
        <Readout
          label="本回合累计回报"
          value={totalReturn > 0 ? `+${totalReturn}` : `${totalReturn}`}
          color={totalReturn >= 0 ? trace.good : trace.reward}
        />
        <Readout
          label="随机策略平均回报（100 回合）"
          value={randomStats ? fixed(randomStats.avgReturn, 1) : "未运行"}
          color={trace.ref}
          sub={randomStats ? `成功率 ${fixed(randomStats.successRate * 100, 0)}%` : "点击按钮测基准"}
        />
      </LabReadouts>

      <LabNote tone={noteTone}>
        {success
          ? `抓到了。你用了 ${history.length} 步，累计回报 ${totalReturn > 0 ? `+${totalReturn}` : totalReturn}（理论最优是 +${optimalReturn}）。${randomStats ? `随机策略 100 回合平均只有 ${fixed(randomStats.avgReturn, 1)}。` : ""}`
          : done
            ? `已达到 ${MAX_STEPS} 步上限，回合被截断，累计回报 ${totalReturn}。点「新回合」再试一次。`
            : history.length > 0 && history[history.length - 1].r === -5
              ? `在位置 ${pos} 抓空了，扣 5 分。需要先把夹爪移到位置 ${TARGET_POS} 再抓。`
              : `夹爪在位置 ${pos}，目标物体在位置 ${TARGET_POS}。每移动一步扣 1 分，对准后抓取加 10 分。`}
      </LabNote>
    </Lab>
  )
}
