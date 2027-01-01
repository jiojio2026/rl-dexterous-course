import { ACTION_DELTAS, rcToState, stateToRc } from "@/lab/rl/gridworld"
import { argmaxRandTie, clamp, movingAverage, mulberry32 } from "@/kit/lab/math"

/* -------------------------------------------------------------------------- */
/*  5 状态随机游走（Sutton & Barto 例 6.2）                                     */
/* -------------------------------------------------------------------------- */

export const RANDOM_WALK_LABELS = ["A", "B", "C", "D", "E"] as const
export const RANDOM_WALK_STATES = 5
export const RANDOM_WALK_START = 2 // 状态 C
export const TRUE_RANDOM_WALK_VALUES: readonly number[] = [
  1 / 6,
  2 / 6,
  3 / 6,
  4 / 6,
  5 / 6,
]

export function rmsError(
  v: readonly number[],
  truth: readonly number[] = TRUE_RANDOM_WALK_VALUES,
): number {
  const n = Math.min(v.length, truth.length)
  if (n === 0) return 0
  let sumSq = 0
  for (let i = 0; i < n; i++) {
    const d = v[i] - truth[i]
    sumSq += d * d
  }
  return Math.sqrt(sumSq / n)
}

export interface RandomWalkEpisode {
  /** 从起点 C 开始访问到的所有非终止状态序列（0..4）。 */
  states: number[]
  /** 走出右端为 1，走出左端为 0（γ = 1，中间每步奖励均为 0）。 */
  reward: number
}

export function sampleRandomWalkEpisode(
  rng: () => number,
  maxSteps = 2000,
): RandomWalkEpisode {
  const states: number[] = []
  let s = RANDOM_WALK_START
  for (let step = 0; step < maxSteps; step++) {
    states.push(s)
    const dir = rng() < 0.5 ? -1 : 1
    const next = s + dir
    if (next < 0) return { states, reward: 0 }
    if (next >= RANDOM_WALK_STATES) return { states, reward: 1 }
    s = next
  }
  return { states, reward: 0 }
}

export interface FirstVisitMcHistory {
  /** snapshots[k] 为跑完第 k+1 回合后的 5 状态估值。 */
  snapshots: number[][]
  /** rms[k] 为跑完第 k+1 回合后的 RMS 误差。 */
  rms: number[]
  /** 每回合总回报（0 或 1）。 */
  episodeReturns: number[]
  /** 每回合步数。 */
  episodeLengths: number[]
  /** visitCounts[k] 为截至第 k+1 回合各状态首次访问累计次数。 */
  visitCounts: number[][]
}

/**
 * 首次访问蒙特卡洛（样本平均更新 V(s) ← V(s) + (1/N(s)) * (G - V(s))）。
 * 未访问过的状态保持中性初值 0.5；首次访问后即等于精确样本均值。
 */
export function runFirstVisitMc(episodes: number, seed: number): FirstVisitMcHistory {
  const nEp = Math.max(1, Math.floor(episodes))
  const rng = mulberry32(seed)
  const v = new Array<number>(RANDOM_WALK_STATES).fill(0.5)
  const counts = new Array<number>(RANDOM_WALK_STATES).fill(0)

  const snapshots: number[][] = []
  const rms: number[] = []
  const episodeReturns: number[] = []
  const episodeLengths: number[] = []
  const visitCounts: number[][] = []

  const seen = new Uint8Array(RANDOM_WALK_STATES)

  for (let ep = 0; ep < nEp; ep++) {
    const { states, reward } = sampleRandomWalkEpisode(rng)
    seen.fill(0)
    for (let i = 0; i < states.length; i++) {
      const s = states[i]
      if (seen[s]) continue
      seen[s] = 1
      counts[s] += 1
      v[s] += (reward - v[s]) / counts[s]
    }
    snapshots.push(v.slice())
    rms.push(rmsError(v))
    episodeReturns.push(reward)
    episodeLengths.push(states.length)
    visitCounts.push(counts.slice())
  }

  return { snapshots, rms, episodeReturns, episodeLengths, visitCounts }
}

export interface TdVsMcParams {
  alpha: number
  episodes?: number
  runs?: number
}

export interface TdVsMcResult {
  /** 索引 0..episodes，第 0 项为初始 V=0.5 时的 RMS 误差。 */
  tdRms: number[]
  mcRms: number[]
  /** 第 episodes 回合各状态（A..E）跨 runs 次运行的均方根误差。 */
  tdPerStateRmse: number[]
  mcPerStateRmse: number[]
  /** 第 episodes 回合各状态跨 runs 次运行的均值估计。 */
  tdFinalMeanV: number[]
  mcFinalMeanV: number[]
}

/**
 * 在 5 状态随机游走上对比 TD(0) 与常步长 MC（初始 V = 0.5，γ = 1）。
 * 同一轮独立运行中两者共享完全相同的采样轨迹，消除额外随机噪声。
 */
export function runTdVsMc(params: TdVsMcParams, seed: number): TdVsMcResult {
  const alpha = clamp(params.alpha, 0.001, 1)
  const episodes = Math.max(1, Math.floor(params.episodes ?? 100))
  const runs = Math.max(1, Math.floor(params.runs ?? 50))
  const rng = mulberry32(seed)

  const tdRmsSum = new Float64Array(episodes + 1)
  const mcRmsSum = new Float64Array(episodes + 1)
  const tdStateSqErr = new Float64Array(RANDOM_WALK_STATES)
  const mcStateSqErr = new Float64Array(RANDOM_WALK_STATES)
  const tdFinalSum = new Float64Array(RANDOM_WALK_STATES)
  const mcFinalSum = new Float64Array(RANDOM_WALK_STATES)

  const initRms = rmsError([0.5, 0.5, 0.5, 0.5, 0.5])

  for (let r = 0; r < runs; r++) {
    const vTd = [0.5, 0.5, 0.5, 0.5, 0.5]
    const vMc = [0.5, 0.5, 0.5, 0.5, 0.5]
    tdRmsSum[0] += initRms
    mcRmsSum[0] += initRms

    for (let ep = 1; ep <= episodes; ep++) {
      const { states, reward } = sampleRandomWalkEpisode(rng)
      const len = states.length

      // TD(0)：每走一步立刻自举更新
      for (let t = 0; t < len; t++) {
        const s = states[t]
        const target = t + 1 < len ? vTd[states[t + 1]] : reward
        vTd[s] += alpha * (target - vTd[s])
      }

      // 常步长 MC（Sutton 式 6.1）：回合结束后用实际回报 G 更新所经各步
      for (let t = 0; t < len; t++) {
        const s = states[t]
        vMc[s] += alpha * (reward - vMc[s])
      }

      tdRmsSum[ep] += rmsError(vTd)
      mcRmsSum[ep] += rmsError(vMc)
    }

    for (let s = 0; s < RANDOM_WALK_STATES; s++) {
      const dTd = vTd[s] - TRUE_RANDOM_WALK_VALUES[s]
      const dMc = vMc[s] - TRUE_RANDOM_WALK_VALUES[s]
      tdStateSqErr[s] += dTd * dTd
      mcStateSqErr[s] += dMc * dMc
      tdFinalSum[s] += vTd[s]
      mcFinalSum[s] += vMc[s]
    }
  }

  return {
    tdRms: Array.from(tdRmsSum, (x) => x / runs),
    mcRms: Array.from(mcRmsSum, (x) => x / runs),
    tdPerStateRmse: Array.from(tdStateSqErr, (x) => Math.sqrt(x / runs)),
    mcPerStateRmse: Array.from(mcStateSqErr, (x) => Math.sqrt(x / runs)),
    tdFinalMeanV: Array.from(tdFinalSum, (x) => x / runs),
    mcFinalMeanV: Array.from(mcFinalSum, (x) => x / runs),
  }
}

/* -------------------------------------------------------------------------- */
/*  4×12 悬崖行走（Sutton & Barto 例 6.6）：SARSA vs Q-learning                */
/* -------------------------------------------------------------------------- */

export const CLIFF_ROWS = 4
export const CLIFF_COLS = 12
export const CLIFF_STATES = CLIFF_ROWS * CLIFF_COLS
export const CLIFF_ACTIONS = 4
export const CLIFF_START = rcToState(3, 0, CLIFF_COLS) // 36
export const CLIFF_GOAL = rcToState(3, 11, CLIFF_COLS) // 47

export function isCliffCell(s: number): boolean {
  return s >= 37 && s <= 46
}

export interface CliffStepResult {
  s2: number
  /** 掉入悬崖前触碰的格子编号（用于轨迹可视化）。 */
  rawNext: number
  r: number
  done: boolean
  fell: boolean
}

export function stepCliff(s: number, a: number): CliffStepResult {
  if (s === CLIFF_GOAL) {
    return { s2: CLIFF_GOAL, rawNext: CLIFF_GOAL, r: 0, done: true, fell: false }
  }
  const [r, c] = stateToRc(s, CLIFF_COLS)
  const [dr, dc] = ACTION_DELTAS[a]
  const nr = clamp(r + dr, 0, CLIFF_ROWS - 1)
  const nc = clamp(c + dc, 0, CLIFF_COLS - 1)
  const ns = rcToState(nr, nc, CLIFF_COLS)
  if (isCliffCell(ns)) {
    return { s2: CLIFF_START, rawNext: ns, r: -100, done: false, fell: true }
  }
  if (ns === CLIFF_GOAL) {
    return { s2: CLIFF_GOAL, rawNext: CLIFF_GOAL, r: -1, done: true, fell: false }
  }
  return { s2: ns, rawNext: ns, r: -1, done: false, fell: false }
}

function selectEpsGreedy(
  q: Float64Array,
  s: number,
  epsilon: number,
  rng: () => number,
): number {
  if (rng() < epsilon) {
    return Math.floor(rng() * CLIFF_ACTIONS)
  }
  const offset = s * CLIFF_ACTIONS
  const slice = q.subarray(offset, offset + CLIFF_ACTIONS)
  return argmaxRandTie(slice, rng)
}

function maxQ(q: Float64Array, s: number): number {
  const offset = s * CLIFF_ACTIONS
  let best = q[offset]
  for (let a = 1; a < CLIFF_ACTIONS; a++) {
    const v = q[offset + a]
    if (v > best) best = v
  }
  return best
}

function deterministicGreedyAction(q: ArrayLike<number>, s: number): number | null {
  const offset = s * CLIFF_ACTIONS
  let best = -Infinity
  let bestA = 0
  let maxAbs = 0
  for (let a = 0; a < CLIFF_ACTIONS; a++) {
    const v = q[offset + a]
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v)
    if (v > best + 1e-12) {
      best = v
      bestA = a
    }
  }
  if (maxAbs < 1e-12) return null
  return bestA
}

export interface CliffSnapshot {
  path: number[]
  steps: number
  reachedGoal: boolean
  fell: boolean
  arrows: (number | null)[]
}

export function extractCliffSnapshot(q: ArrayLike<number>, maxPathSteps = 30): CliffSnapshot {
  const arrows: (number | null)[] = new Array(CLIFF_STATES).fill(null)
  for (let s = 0; s < CLIFF_STATES; s++) {
    if (isCliffCell(s) || s === CLIFF_GOAL) continue
    arrows[s] = deterministicGreedyAction(q, s)
  }

  const path: number[] = [CLIFF_START]
  const visited = new Set<number>([CLIFF_START])
  let s = CLIFF_START
  let reachedGoal = false
  let fell = false
  let steps = 0

  for (let i = 0; i < maxPathSteps; i++) {
    const a = arrows[s]
    if (a === null) break
    const res = stepCliff(s, a)
    steps += 1
    if (res.fell) {
      path.push(res.rawNext)
      fell = true
      break
    }
    path.push(res.s2)
    if (res.done) {
      reachedGoal = true
      break
    }
    if (visited.has(res.s2)) break
    visited.add(res.s2)
    s = res.s2
  }

  return { path, steps, reachedGoal, fell, arrows }
}

export type CliffAlgorithm = "sarsa" | "q-learning"

export interface CliffAlgoRun {
  returns: number[]
  smoothedReturns: number[]
  falls: number[]
  /** 索引 0..episodes（第 0 项为训练前全零 Q 表）。 */
  snapshots: CliffSnapshot[]
}

export interface CliffRunParams {
  epsilon: number
  alpha: number
  episodes?: number
  maxSteps?: number
  gamma?: number
  smoothWindow?: number
}

function trainCliffSingle(
  algo: CliffAlgorithm,
  params: CliffRunParams,
  seed: number,
): CliffAlgoRun {
  const epsilon = clamp(params.epsilon, 0, 1)
  const alpha = clamp(params.alpha, 0.001, 1)
  const episodes = Math.max(1, Math.floor(params.episodes ?? 500))
  const maxSteps = Math.max(10, Math.floor(params.maxSteps ?? 200))
  const gamma = clamp(params.gamma ?? 1, 0, 1)
  const smoothWindow = Math.max(1, Math.floor(params.smoothWindow ?? 20))

  const rng = mulberry32(seed)
  const q = new Float64Array(CLIFF_STATES * CLIFF_ACTIONS)
  const returns: number[] = []
  const falls: number[] = []
  const snapshots: CliffSnapshot[] = [extractCliffSnapshot(q)]

  for (let ep = 0; ep < episodes; ep++) {
    let s = CLIFF_START
    let a = selectEpsGreedy(q, s, epsilon, rng)
    let epReturn = 0
    let epFalls = 0

    for (let step = 0; step < maxSteps; step++) {
      const res = stepCliff(s, a)
      epReturn += res.r
      if (res.fell) epFalls += 1

      const idx = s * CLIFF_ACTIONS + a
      if (algo === "sarsa") {
        const nextA = res.done ? 0 : selectEpsGreedy(q, res.s2, epsilon, rng)
        const target = res.done ? res.r : res.r + gamma * q[res.s2 * CLIFF_ACTIONS + nextA]
        q[idx] += alpha * (target - q[idx])
        s = res.s2
        a = nextA
      } else {
        const target = res.done ? res.r : res.r + gamma * maxQ(q, res.s2)
        q[idx] += alpha * (target - q[idx])
        s = res.s2
        if (!res.done) {
          a = selectEpsGreedy(q, s, epsilon, rng)
        }
      }

      if (res.done) break
    }

    returns.push(epReturn)
    falls.push(epFalls)
    snapshots.push(extractCliffSnapshot(q))
  }

  return {
    returns,
    smoothedReturns: movingAverage(returns, smoothWindow),
    falls,
    snapshots,
  }
}

export interface CliffComparisonResult {
  sarsa: CliffAlgoRun
  qLearning: CliffAlgoRun
}

export function runCliffComparison(
  params: CliffRunParams,
  seed: number,
): CliffComparisonResult {
  return {
    sarsa: trainCliffSingle("sarsa", params, seed),
    qLearning: trainCliffSingle("q-learning", params, (seed ^ 0x9e3779b9) >>> 0),
  }
}
