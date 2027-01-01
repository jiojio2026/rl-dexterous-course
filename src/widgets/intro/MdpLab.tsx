import * as React from "react"
import {
  ACTION_DELTAS,
  ACTION_NAMES,
  Button,
  ControlField,
  GridWorld,
  Lab,
  LabControls,
  LabNote,
  LabReadouts,
  LabStage,
  Readout,
  Segmented,
  SliderField,
  fixed,
  int,
  makeGrid,
  mulberry32,
  percent,
  rcToState,
  sampleStep,
  stateToRc,
  trace,
  useSeed,
  type CellKind,
  type GridMDP,
  type Transition,
} from "@/lab"

export const MDP_ROWS = 4
export const MDP_COLS = 4
export const MDP_WALLS = [5, 10] as const
export const MDP_GOAL = 15
export const MDP_DEFAULT_STATE = 6
export const MDP_DEFAULT_ACTION = 1 // 右
export const MDP_DEFAULT_SLIP = 0.2
export const MDP_SAMPLES_PER_BATCH = 1000

const WALL_SET = new Set<number>(MDP_WALLS)

export function makeMdpLabGrid(slip: number): GridMDP {
  return makeGrid({
    rows: MDP_ROWS,
    cols: MDP_COLS,
    walls: MDP_WALLS,
    terminals: { [MDP_GOAL]: 10 },
    stepReward: -1,
    slip,
    start: 0,
  })
}

export interface SampleStats {
  total: number
  counts: Record<number, number>
  freqs: Record<number, number>
  maxError: number
}

/** 从 (s, a) 按转移分布独立采样 total 次，返回各下一状态的频数、经验频率与最大误差。 */
export function sampleTransitions(
  mdp: GridMDP,
  s: number,
  a: number,
  total: number,
  seed: number,
): SampleStats {
  const n = Math.max(1, Math.floor(total))
  const rng = mulberry32(seed)
  const counts: Record<number, number> = {}
  const dist = mdp.P(s, a)
  for (const tr of dist) {
    counts[tr.s2] = 0
  }
  for (let i = 0; i < n; i++) {
    const res = sampleStep(mdp, s, a, rng)
    counts[res.s2] = (counts[res.s2] ?? 0) + 1
  }
  const freqs: Record<number, number> = {}
  let maxError = 0
  for (const tr of dist) {
    const f = (counts[tr.s2] ?? 0) / n
    freqs[tr.s2] = f
    const err = Math.abs(f - tr.p)
    if (err > maxError) maxError = err
  }
  return { total: n, counts, freqs, maxError }
}

function formatPctLabel(p: number): string {
  const pct = p * 100
  if (Math.abs(pct - Math.round(pct)) < 1e-6) {
    return `${Math.round(pct)}%`
  }
  return `${fixed(pct, 1)}%`
}

function stateCoord(s: number): string {
  const [r, c] = stateToRc(s, MDP_COLS)
  return `(${r}, ${c})`
}

function computeNeighborArrows(mdp: GridMDP, s: number, a: number): number[] {
  const probs = [0, 0, 0, 0]
  if (mdp.terminal(s) || mdp.walls.has(s)) return probs
  const outcomes: [number, number][] = [
    [1 - mdp.slip, a],
    [mdp.slip / 2, (a + 3) % 4],
    [mdp.slip / 2, (a + 1) % 4],
  ]
  const [r, c] = stateToRc(s, mdp.cols)
  for (const [prob, dir] of outcomes) {
    if (prob <= 0) continue
    const [dr, dc] = ACTION_DELTAS[dir]
    const nr = r + dr
    const nc = c + dc
    if (nr < 0 || nr >= mdp.rows || nc < 0 || nc >= mdp.cols) continue
    const ns = rcToState(nr, nc, mdp.cols)
    if (mdp.walls.has(ns)) continue
    probs[dir] += prob
  }
  return probs
}

export function MdpLab() {
  const [selected, setSelected] = React.useState<number>(MDP_DEFAULT_STATE)
  const [action, setAction] = React.useState<number>(MDP_DEFAULT_ACTION)
  const [slip, setSlip] = React.useState<number>(MDP_DEFAULT_SLIP)
  const [batches, setBatches] = React.useState<number>(1)
  const [seed, reseed] = useSeed(42)

  const mdp = React.useMemo(() => makeMdpLabGrid(slip), [slip])

  const dist: Transition[] = React.useMemo(() => {
    return [...mdp.P(selected, action)].sort((a, b) => b.p - a.p || a.s2 - b.s2)
  }, [mdp, selected, action])

  const sampleStats = React.useMemo(() => {
    const total = Math.min(batches, 20) * MDP_SAMPLES_PER_BATCH
    const derivedSeed = (seed + selected * 97 + action * 31 + Math.round(slip * 100) * 13) >>> 0
    return sampleTransitions(mdp, selected, action, total, derivedSeed)
  }, [mdp, selected, action, batches, seed, slip])

  const expectedReward = React.useMemo(
    () => dist.reduce((acc, tr) => acc + tr.p * tr.r, 0),
    [dist],
  )

  const kinds: Record<number, CellKind> = React.useMemo(() => {
    const map: Record<number, CellKind> = { [MDP_GOAL]: "goal" }
    for (const w of MDP_WALLS) map[w] = "wall"
    return map
  }, [])

  const cellProbs: Record<number, number> = React.useMemo(() => {
    const map: Record<number, number> = {}
    for (const tr of dist) {
      map[tr.s2] = tr.p
    }
    return map
  }, [dist])

  const labels: Record<number, string> = React.useMemo(() => {
    const map: Record<number, string> = { [MDP_GOAL]: "终点 +10" }
    for (const tr of dist) {
      const pct = formatPctLabel(tr.p)
      if (tr.s2 === selected) {
        map[tr.s2] = mdp.terminal(selected) ? `终点 ${pct}` : `原地 ${pct}`
      } else if (tr.s2 === MDP_GOAL) {
        map[tr.s2] = `终点 ${pct}`
      } else {
        map[tr.s2] = pct
      }
    }
    return map
  }, [dist, selected, mdp])

  const actionProbs: number[][] = React.useMemo(() => {
    const arr = Array.from({ length: mdp.nS }, () => [0, 0, 0, 0])
    arr[selected] = computeNeighborArrows(mdp, selected, action)
    return arr
  }, [mdp, selected, action])

  const stayProb = cellProbs[selected] ?? 0
  const isTerminal = mdp.terminal(selected)

  const handleCellClick = (s: number) => {
    if (WALL_SET.has(s)) return
    setSelected(s)
    setBatches(1)
  }

  const handleActionChange = (val: string) => {
    const next = Number(val)
    if (Number.isInteger(next) && next >= 0 && next < 4) {
      setAction(next)
      setBatches(1)
    }
  }

  const handleSlipChange = (val: number) => {
    setSlip(val)
    setBatches(1)
  }

  const handleReseed = () => {
    reseed()
    setBatches(1)
  }

  const handleReset = () => {
    setSelected(MDP_DEFAULT_STATE)
    setAction(MDP_DEFAULT_ACTION)
    setSlip(MDP_DEFAULT_SLIP)
    setBatches(1)
  }

  const noteTone = isTerminal ? "good" : stayProb > 0 ? "warn" : "neutral"
  const noteText = isTerminal
    ? `格子 s${selected} ${stateCoord(selected)} 是终止状态：无论选什么动作都以 100% 概率停留在原地，即时奖励为 0，回合结束。`
    : slip === 0
      ? `当前滑动概率为 0，转移是完全确定的：在 s${selected} 执行「${ACTION_NAMES[action]}」后以 100% 概率${stayProb > 0 ? "撞墙/撞边留在原地" : `进入 s${dist[0].s2}`}。把滑动调大试试随机转移。`
      : stayProb > 0
        ? `在 s${selected} ${stateCoord(selected)} 执行「${ACTION_NAMES[action]}」（slip = ${fixed(slip, 2)}）时，有 ${formatPctLabel(stayProb)} 的概率因撞墙或撞边界而弹回原地，相关分支的概率会自动合并到 P(s${selected} | s${selected}, ${ACTION_NAMES[action]})。`
        : `在 s${selected} ${stateCoord(selected)} 执行「${ACTION_NAMES[action]}」时，主方向占 ${formatPctLabel(1 - slip)}，左右两个垂直侧滑方向各占 ${formatPctLabel(slip / 2)}。采样 ${int(sampleStats.total)} 次后，经验频率与理论概率最大误差仅 ${percent(sampleStats.maxError, 1)}。`

  return (
    <Lab
      title="4×4 网格状态转移概率与采样实验台"
      hint="点击网格里任意非墙格子，切换动作并拖动滑动概率，对比理论转移概率 P(s' | s, a) 与蒙特卡洛经验频率。"
      onReset={handleReset}
      actions={
        <Button onClick={handleReseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <div className="grid grid-cols-1 items-start gap-4 @xl:grid-cols-2">
          <div className="flex flex-col items-center gap-2">
            <GridWorld
              rows={MDP_ROWS}
              cols={MDP_COLS}
              kinds={kinds}
              selected={selected}
              cellProbs={cellProbs}
              actionProbs={actionProbs}
              labels={labels}
              onCellClick={handleCellClick}
              ariaLabel="4×4 网格 MDP 转移概率图"
            />
            <div className="text-xs text-muted-foreground">
              橙框为当前状态 s{selected} {stateCoord(selected)}，紫色深浅与箭头粗细代表理论转移概率。
            </div>
          </div>

          <div className="space-y-3 rounded-md border bg-background p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-foreground">
                理论概率 vs 经验频率（N = {int(sampleStats.total)}）
              </span>
              <span className="flex items-center gap-3 text-muted-foreground">
                <span className="inline-flex items-center gap-1">
                  <span className="inline-block h-2 w-3 rounded-sm" style={{ backgroundColor: trace.policy }} />
                  理论 P
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="inline-block h-2 w-3 rounded-sm" style={{ backgroundColor: trace.reward }} />
                  经验频率
                </span>
              </span>
            </div>

            <div className="space-y-2.5">
              {dist.map((tr) => {
                const emp = sampleStats.freqs[tr.s2] ?? 0
                const cnt = sampleStats.counts[tr.s2] ?? 0
                const tag =
                  tr.s2 === MDP_GOAL ? "终点" : tr.s2 === selected ? "原地" : "邻格"
                return (
                  <div key={tr.s2} className="space-y-1 text-xs">
                    <div className="flex items-baseline justify-between gap-2 tabular">
                      <span className="font-medium text-foreground">
                        s{tr.s2} {stateCoord(tr.s2)}（{tag}，r = {tr.r > 0 ? `+${tr.r}` : tr.r}）
                      </span>
                      <span className="text-muted-foreground">
                        理论 {percent(tr.p, 1)} / 经验 {percent(emp, 1)}（{cnt} 次）
                      </span>
                    </div>
                    <div className="space-y-1">
                      <div className="h-2 w-full overflow-hidden rounded-sm bg-muted">
                        <div
                          className="h-full rounded-sm transition-all"
                          style={{ width: `${tr.p * 100}%`, backgroundColor: trace.policy }}
                        />
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-sm bg-muted">
                        <div
                          className="h-full rounded-sm transition-all"
                          style={{ width: `${emp * 100}%`, backgroundColor: trace.reward }}
                        />
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </LabStage>

      <LabControls columns={3}>
        <ControlField label="执行动作 a">
          <Segmented
            ariaLabel="执行动作"
            value={`${action}`}
            onValueChange={handleActionChange}
            options={ACTION_NAMES.map((name, idx) => ({ value: `${idx}`, label: name }))}
          />
        </ControlField>

        <SliderField
          label="侧滑概率 slip"
          value={slip}
          onChange={handleSlipChange}
          min={0}
          max={0.5}
          step={0.05}
          color={trace.policy}
        />

        <ControlField label="蒙特卡洛采样">
          <Button
            variant="primary"
            onClick={() => setBatches((b) => (b >= 20 ? 1 : b + 1))}
          >
            采样 1000 次
          </Button>
        </ControlField>
      </LabControls>

      <LabReadouts>
        <Readout label="当前状态 s" value={`s${selected} ${stateCoord(selected)}`} color={trace.value} />
        <Readout
          label="期望即时奖励 E[R]"
          value={expectedReward > 0 ? `+${fixed(expectedReward, 2)}` : fixed(expectedReward, 2)}
          color={expectedReward >= 0 ? trace.good : trace.reward}
        />
        <Readout label="累计采样次数 N" value={int(sampleStats.total)} color={trace.policy} />
        <Readout
          label="最大频率误差"
          value={percent(sampleStats.maxError, 2)}
          color={sampleStats.maxError < 0.025 ? trace.good : trace.reward}
          sub={`种子 ${seed}`}
        />
      </LabReadouts>

      <LabNote tone={noteTone}>{noteText}</LabNote>
    </Lab>
  )
}
