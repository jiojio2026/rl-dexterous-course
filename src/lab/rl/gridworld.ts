import { clamp } from "@/kit/lab/math"

/** 动作顺序固定为：0 上、1 右、2 下、3 左（与 Python 版 rlcourse/gridworld.py 完全一致）。 */
export const ACTION_NAMES = ["上", "右", "下", "左"] as const
export const ACTION_DELTAS: readonly [number, number][] = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
]

export interface Transition {
  p: number
  s2: number
  r: number
  done: boolean
}

export interface GridSpec {
  rows: number
  cols: number
  walls?: readonly number[]
  /** 键为终止状态编号，值为「进入该终止格时获得的奖励」。 */
  terminals?: Record<number, number>
  stepReward?: number
  slip?: number
  start?: number
}

export interface GridMDP {
  rows: number
  cols: number
  nS: number
  nA: 4
  start: number
  stepReward: number
  slip: number
  walls: Set<number>
  terminals: Record<number, number>
  terminal: (s: number) => boolean
  P: (s: number, a: number) => Transition[]
}

export type PolicySpec = ((s: number) => readonly number[]) | readonly (readonly number[])[]

export function rcToState(r: number, c: number, cols: number): number {
  return r * cols + c
}

export function stateToRc(s: number, cols: number): [number, number] {
  return [Math.floor(s / cols), s % cols]
}

export function makeGrid(spec: GridSpec): GridMDP {
  const { rows, cols } = spec
  const nS = rows * cols
  const walls = new Set<number>(spec.walls ?? [])
  const terminals: Record<number, number> = { ...(spec.terminals ?? {}) }
  const stepReward = spec.stepReward ?? -1
  const slip = clamp(spec.slip ?? 0, 0, 1)
  const start = spec.start ?? 0

  const terminal = (s: number): boolean => Object.prototype.hasOwnProperty.call(terminals, s)

  const move = (s: number, a: number): number => {
    const [r, c] = stateToRc(s, cols)
    const [dr, dc] = ACTION_DELTAS[a]
    const nr = r + dr
    const nc = c + dc
    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) return s
    const ns = rcToState(nr, nc, cols)
    return walls.has(ns) ? s : ns
  }

  const P = (s: number, a: number): Transition[] => {
    if (terminal(s) || walls.has(s)) {
      return [{ p: 1, s2: s, r: 0, done: true }]
    }
    const outcomes: [number, number][] = [
      [1 - slip, a],
      [slip / 2, (a + 3) % 4],
      [slip / 2, (a + 1) % 4],
    ]
    const merged = new Map<number, Transition>()
    for (const [prob, dir] of outcomes) {
      if (prob <= 0) continue
      const s2 = move(s, dir)
      const done = terminal(s2)
      const r = done ? terminals[s2] : stepReward
      const prev = merged.get(s2)
      if (prev) {
        prev.p += prob
      } else {
        merged.set(s2, { p: prob, s2, r, done })
      }
    }
    return [...merged.values()]
  }

  return {
    rows,
    cols,
    nS,
    nA: 4,
    start,
    stepReward,
    slip,
    walls,
    terminals,
    terminal,
    P,
  }
}

/** Sutton & Barto 例 4.1：4×4 网格，左上角(0)与右下角(15)为终止状态，每步奖励 -1，无滑动。 */
export const SUTTON_4X4 = makeGrid({
  rows: 4,
  cols: 4,
  terminals: { 0: -1, 15: -1 },
  stepReward: -1,
  slip: 0,
  start: 5,
})

function actionProbsFor(pi: PolicySpec, s: number): readonly number[] {
  return typeof pi === "function" ? pi(s) : pi[s]
}

export interface SweepHistory {
  snapshots: number[][]
  deltas: number[]
  convergedAt: number
}

/** 同步策略评估：返回第 0 轮（全 0）到第 sweeps 轮的状态价值快照。 */
export function policyEvaluation(
  mdp: GridMDP,
  pi: PolicySpec,
  gamma: number,
  sweeps: number,
  tol = 1e-4,
): SweepHistory {
  const n = Math.max(0, Math.floor(sweeps))
  let v = new Array<number>(mdp.nS).fill(0)
  const snapshots: number[][] = [v.slice()]
  const deltas: number[] = [0]
  let convergedAt = n

  for (let k = 1; k <= n; k++) {
    const next = new Array<number>(mdp.nS).fill(0)
    let maxDelta = 0
    for (let s = 0; s < mdp.nS; s++) {
      if (mdp.terminal(s) || mdp.walls.has(s)) {
        next[s] = 0
        continue
      }
      const probs = actionProbsFor(pi, s)
      let val = 0
      for (let a = 0; a < mdp.nA; a++) {
        const pa = probs[a] ?? 0
        if (pa <= 0) continue
        let q = 0
        for (const tr of mdp.P(s, a)) {
          q += tr.p * (tr.r + (tr.done ? 0 : gamma * v[tr.s2]))
        }
        val += pa * q
      }
      next[s] = val
      const d = Math.abs(val - v[s])
      if (d > maxDelta) maxDelta = d
    }
    v = next
    snapshots.push(v.slice())
    deltas.push(maxDelta)
    if (convergedAt === n && maxDelta < tol) {
      convergedAt = k
    }
  }
  return { snapshots, deltas, convergedAt }
}

/** 同步价值迭代：返回每轮快照、最大变化量以及首次小于 tol 的轮数。 */
export function valueIteration(
  mdp: GridMDP,
  gamma: number,
  sweeps: number,
  tol = 1e-4,
): SweepHistory {
  const n = Math.max(0, Math.floor(sweeps))
  let v = new Array<number>(mdp.nS).fill(0)
  const snapshots: number[][] = [v.slice()]
  const deltas: number[] = [0]
  let convergedAt = n

  for (let k = 1; k <= n; k++) {
    const next = new Array<number>(mdp.nS).fill(0)
    let maxDelta = 0
    for (let s = 0; s < mdp.nS; s++) {
      if (mdp.terminal(s) || mdp.walls.has(s)) {
        next[s] = 0
        continue
      }
      let best = -Infinity
      for (let a = 0; a < mdp.nA; a++) {
        let q = 0
        for (const tr of mdp.P(s, a)) {
          q += tr.p * (tr.r + (tr.done ? 0 : gamma * v[tr.s2]))
        }
        if (q > best) best = q
      }
      next[s] = best
      const d = Math.abs(best - v[s])
      if (d > maxDelta) maxDelta = d
    }
    v = next
    snapshots.push(v.slice())
    deltas.push(maxDelta)
    if (convergedAt === n && maxDelta < tol) {
      convergedAt = k
    }
  }
  return { snapshots, deltas, convergedAt }
}

/** 针对价值函数 V，返回每个状态的所有贪心最优动作列表（并列误差 1e-7）。 */
export function greedy(mdp: GridMDP, v: readonly number[], gamma: number): number[][] {
  const out: number[][] = []
  for (let s = 0; s < mdp.nS; s++) {
    if (mdp.terminal(s) || mdp.walls.has(s)) {
      out.push([])
      continue
    }
    const qs: number[] = []
    let best = -Infinity
    for (let a = 0; a < mdp.nA; a++) {
      let q = 0
      for (const tr of mdp.P(s, a)) {
        q += tr.p * (tr.r + (tr.done ? 0 : gamma * v[tr.s2]))
      }
      qs.push(q)
      if (q > best) best = q
    }
    const acts: number[] = []
    for (let a = 0; a < mdp.nA; a++) {
      if (best - qs[a] <= 1e-7) acts.push(a)
    }
    out.push(acts)
  }
  return out
}

/** 按转移分布采样一步，返回 (s2, r, done)。 */
export function sampleStep(
  mdp: GridMDP,
  s: number,
  a: number,
  rng: () => number,
): { s2: number; r: number; done: boolean } {
  const dist = mdp.P(s, a)
  const u = rng()
  let acc = 0
  for (const tr of dist) {
    acc += tr.p
    if (u <= acc) return { s2: tr.s2, r: tr.r, done: tr.done }
  }
  const last = dist[dist.length - 1]
  return { s2: last.s2, r: last.r, done: last.done }
}
