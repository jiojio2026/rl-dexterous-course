import {
  ACTION_DELTAS,
  makeGrid,
  rcToState,
  stateToRc,
  type GridMDP,
  type PolicySpec,
} from "@/lab/rl/gridworld"

export type EvalPolicyKind = "uniform" | "down-right"

/** 4×4 等概率随机策略：每个方向各占 0.25。 */
export const UNIFORM_POLICY: PolicySpec = () => [0.25, 0.25, 0.25, 0.25]

/**
 * 4×4「总往右下」策略：
 * 在内部格各以 0.5 概率向右或向下；贴最右列只向下，贴最底行只向右。
 * 保证从任意非终止格都在有限步内抵达右下角终点(15)，γ = 1 时也严格收敛。
 */
export const DOWN_RIGHT_POLICY: PolicySpec = (s: number) => {
  const [r, c] = stateToRc(s, 4)
  if (r < 3 && c < 3) return [0, 0.5, 0.5, 0]
  if (c === 3 && r < 3) return [0, 0, 1, 0]
  if (r === 3 && c < 3) return [0, 1, 0, 0]
  return [0, 0, 0, 0]
}

export function getEvalPolicy(kind: EvalPolicyKind): PolicySpec {
  return kind === "uniform" ? UNIFORM_POLICY : DOWN_RIGHT_POLICY
}

/**
 * 第 4 课（策略迭代与价值迭代）用的 5×5 网格：
 * 起点(5)与目标(9, +1)在同一行；陷阱(11, -1)紧挨着捷径(5→6→7→8→9)下方；
 * 墙在 [12, 13, 17]。低滑动时直接向右走 4 步捷径，高滑动时自动改走第 0 行 6 步安全绕路。
 */
export const VI_GRID_ROWS = 5
export const VI_GRID_COLS = 5
export const VI_START = 5
export const VI_GOAL = 9
export const VI_PIT = 11
export const VI_WALLS = [12, 13, 17] as const
export const VI_STEP_REWARD = -0.04

export function makeViGrid(slip: number): GridMDP {
  return makeGrid({
    rows: VI_GRID_ROWS,
    cols: VI_GRID_COLS,
    walls: VI_WALLS,
    terminals: { [VI_GOAL]: 1, [VI_PIT]: -1 },
    stepReward: VI_STEP_REWARD,
    slip,
    start: VI_START,
  })
}

export interface PolicyIterationResult {
  v: number[]
  policy: number[]
  iterations: number
  evalSweeps: number
}

/** 精确策略迭代（评估 + 改进交替直到策略稳定）。 */
export function policyIteration(
  mdp: GridMDP,
  gamma: number,
  evalTol = 1e-8,
  maxIters = 50,
  maxEvalSweeps = 500,
): PolicyIterationResult {
  const policy = new Array<number>(mdp.nS).fill(0)
  let v = new Array<number>(mdp.nS).fill(0)
  let iterations = 0
  let evalSweeps = 0

  for (let iter = 1; iter <= maxIters; iter++) {
    iterations = iter
    // 1. 策略评估
    for (let sweep = 0; sweep < maxEvalSweeps; sweep++) {
      evalSweeps += 1
      const next = new Array<number>(mdp.nS).fill(0)
      let maxDelta = 0
      for (let s = 0; s < mdp.nS; s++) {
        if (mdp.terminal(s) || mdp.walls.has(s)) continue
        const a = policy[s]
        let q = 0
        for (const tr of mdp.P(s, a)) {
          q += tr.p * (tr.r + (tr.done ? 0 : gamma * v[tr.s2]))
        }
        next[s] = q
        const d = Math.abs(q - v[s])
        if (d > maxDelta) maxDelta = d
      }
      v = next
      if (maxDelta < evalTol) break
    }

    // 2. 策略改进（保留原动作避免并列振荡）
    let stable = true
    for (let s = 0; s < mdp.nS; s++) {
      if (mdp.terminal(s) || mdp.walls.has(s)) continue
      const oldAction = policy[s]
      let bestQ = -Infinity
      let oldQ = -Infinity
      let bestA = oldAction
      for (let a = 0; a < mdp.nA; a++) {
        let q = 0
        for (const tr of mdp.P(s, a)) {
          q += tr.p * (tr.r + (tr.done ? 0 : gamma * v[tr.s2]))
        }
        if (a === oldAction) oldQ = q
        if (q > bestQ + 1e-12) {
          bestQ = q
          bestA = a
        }
      }
      if (bestQ - oldQ > 1e-9 && bestA !== oldAction) {
        policy[s] = bestA
        stable = false
      }
    }
    if (stable) break
  }

  return { v, policy, iterations, evalSweeps }
}

/** 沿贪心动作的无滑动理想路径追踪（若在 maxSteps 内抵达目标则返回路径，否则返回空数组）。 */
export function traceIntendedPath(
  mdp: GridMDP,
  arrows: readonly (readonly number[])[],
  start = mdp.start,
  maxSteps = 20,
): number[] {
  const path: number[] = [start]
  const visited = new Set<number>([start])
  let cur = start
  for (let i = 0; i < maxSteps; i++) {
    if (mdp.terminal(cur)) {
      return cur === VI_GOAL ? path : []
    }
    const acts = arrows[cur]
    if (!acts || acts.length === 0) return []
    const a = acts[0]
    const [r, c] = stateToRc(cur, mdp.cols)
    const [dr, dc] = ACTION_DELTAS[a]
    const nr = r + dr
    const nc = c + dc
    if (nr < 0 || nr >= mdp.rows || nc < 0 || nc >= mdp.cols) return []
    const ns = rcToState(nr, nc, mdp.cols)
    if (mdp.walls.has(ns) || visited.has(ns)) return []
    path.push(ns)
    visited.add(ns)
    cur = ns
    if (cur === VI_GOAL) return path
  }
  return []
}
