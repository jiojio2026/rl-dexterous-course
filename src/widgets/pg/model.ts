/**
 * 第三阶段 · 策略梯度（pg）章节纯数学与算法模型（不依赖 React / DOM）。
 * 包含：
 * 1. 3 臂随机老虎机上的 Softmax REINFORCE
 * 2. 2 动作策略的基线降方差与无偏性估计
 * 3. 广义优势估计 GAE 与折扣回报计算
 * 4. 7 格走廊上的在线一步 Actor-Critic 与 REINFORCE 对比
 * 5. PPO 裁剪代理目标函数与梯度状态计算
 */
import { clamp, mean, mulberry32, randn, softmax, std } from "@/kit/lab/math"

/* -------------------------------------------------------------------------- */
/* 1. REINFORCE（3 臂随机老虎机）                                               */
/* -------------------------------------------------------------------------- */

export const REINFORCE_ARM_MEANS: readonly [number, number, number] = [0.4, 1.2, 0.7]

export interface ReinforceOptions {
  alpha: number
  batchSize: number
  steps?: number
  means?: readonly [number, number, number]
  noiseStd?: number
}

export interface ReinforceResult {
  probs: [number, number, number][]
  expectedReward: number[]
  batchMeanReward: number[]
  gradNorm: number[]
}

export function runReinforceBandit(opts: ReinforceOptions, seed: number): ReinforceResult {
  const alpha = clamp(opts.alpha, 1e-4, 2)
  const batchSize = Math.max(1, Math.min(256, Math.round(opts.batchSize)))
  const steps = Math.max(1, Math.min(2000, Math.round(opts.steps ?? 300)))
  const means = opts.means ?? REINFORCE_ARM_MEANS
  const noiseStd = opts.noiseStd ?? 1.0

  const rng = mulberry32(seed)
  const theta = [0, 0, 0]

  const initP = softmax(theta) as [number, number, number]
  const initExpR = initP[0] * means[0] + initP[1] * means[1] + initP[2] * means[2]

  const probs: [number, number, number][] = [initP]
  const expectedReward: number[] = [initExpR]
  const batchMeanReward: number[] = [initExpR]
  const gradNorm: number[] = [0]

  for (let step = 0; step < steps; step++) {
    const p = softmax(theta)
    let g0 = 0
    let g1 = 0
    let g2 = 0
    let rSum = 0

    for (let i = 0; i < batchSize; i++) {
      const u = rng()
      const a = u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2
      const r = means[a] + noiseStd * randn(rng)
      rSum += r
      g0 += r * ((a === 0 ? 1 : 0) - p[0])
      g1 += r * ((a === 1 ? 1 : 0) - p[1])
      g2 += r * ((a === 2 ? 1 : 0) - p[2])
    }

    g0 /= batchSize
    g1 /= batchSize
    g2 /= batchSize

    theta[0] = clamp(theta[0] + alpha * g0, -30, 30)
    theta[1] = clamp(theta[1] + alpha * g1, -30, 30)
    theta[2] = clamp(theta[2] + alpha * g2, -30, 30)

    const nextP = softmax(theta) as [number, number, number]
    probs.push(nextP)
    expectedReward.push(nextP[0] * means[0] + nextP[1] * means[1] + nextP[2] * means[2])
    batchMeanReward.push(rSum / batchSize)
    gradNorm.push(Math.hypot(g0, g1, g2))
  }

  return { probs, expectedReward, batchMeanReward, gradNorm }
}

/* -------------------------------------------------------------------------- */
/* 2. 基线降方差（2 动作固定策略）                                               */
/* -------------------------------------------------------------------------- */

export interface BaselineSamples {
  rewards: Float64Array
  scores: Float64Array
  meanReward: number
  trueGrad: number
  trueMeanReward: number
  optimalBaseline: number
  empiricalOptBaseline: number
}

export function sampleBaselineData(
  seed: number,
  n = 2000,
  p0 = 0.3,
  means: readonly [number, number] = [10.0, 8.0],
  noiseStd = 1.0,
): BaselineSamples {
  const count = Math.max(10, Math.round(n))
  const p = clamp(p0, 0.05, 0.95)
  const rng = mulberry32(seed)
  const rewards = new Float64Array(count)
  const scores = new Float64Array(count)

  let sumR = 0
  let sumRS2 = 0
  let sumS2 = 0

  for (let i = 0; i < count; i++) {
    const a = rng() < p ? 0 : 1
    const r = means[a] + noiseStd * randn(rng)
    // 2 动作 Logistic 策略 pi(a0)=sigma(theta) 的对数导数：a0 -> 1-p, a1 -> -p
    const s = a === 0 ? 1 - p : -p
    rewards[i] = r
    scores[i] = s
    sumR += r
    sumRS2 += r * s * s
    sumS2 += s * s
  }

  const trueGrad = p * (1 - p) * (means[0] - means[1])
  const trueMeanReward = p * means[0] + (1 - p) * means[1]
  // 理论上使 E[(R-b)^2 s^2] 最小的最优基线：b* = E[R s^2] / E[s^2] = (1-p)*mu0 + p*mu1
  const optimalBaseline = (1 - p) * means[0] + p * means[1]
  const empiricalOptBaseline = sumS2 > 1e-12 ? sumRS2 / sumS2 : sumR / count

  return {
    rewards,
    scores,
    meanReward: sumR / count,
    trueGrad,
    trueMeanReward,
    optimalBaseline,
    empiricalOptBaseline,
  }
}

export interface BaselineEval {
  gradMean: number
  gradVar: number
  gradStd: number
}

export function evaluateBaseline(samples: BaselineSamples, baseline: number): BaselineEval {
  const { rewards, scores } = samples
  const n = rewards.length
  if (n === 0) return { gradMean: 0, gradVar: 0, gradStd: 0 }

  let sumG = 0
  for (let i = 0; i < n; i++) {
    sumG += (rewards[i] - baseline) * scores[i]
  }
  const gradMean = sumG / n

  let sumSq = 0
  for (let i = 0; i < n; i++) {
    const d = (rewards[i] - baseline) * scores[i] - gradMean
    sumSq += d * d
  }
  const gradVar = sumSq / n
  return { gradMean, gradVar, gradStd: Math.sqrt(Math.max(0, gradVar)) }
}

export function baselineVarianceCurve(
  samples: BaselineSamples,
  bMin: number,
  bMax: number,
  points = 81,
): [number, number][] {
  const n = Math.max(2, Math.round(points))
  const out: [number, number][] = []
  for (let i = 0; i < n; i++) {
    const b = bMin + ((bMax - bMin) * i) / (n - 1)
    out.push([b, evaluateBaseline(samples, b).gradVar])
  }
  return out
}

/* -------------------------------------------------------------------------- */
/* 3. GAE（广义优势估计）                                                       */
/* -------------------------------------------------------------------------- */

export const GAE_DEMO_REWARDS: readonly number[] = [0.1, 0.1, 0.2, 0.0, 0.2, 0.1, 0.3, 1.5]
export const GAE_DEMO_BASE_VALUES: readonly number[] = [1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.6]
export const GAE_DEMO_ERROR_PATTERN: readonly number[] = [0.0, 1.0, -0.8, 0.7, -0.6, 0.5, -0.5, 0.4]
export const GAE_DEMO_DONES: readonly boolean[] = [false, false, false, false, false, false, false, true]

export interface GaeResult {
  deltas: number[]
  advantages: number[]
  returns: number[]
}

export function computeGae(
  rewards: readonly number[],
  values: readonly number[],
  dones: readonly boolean[],
  nextValue: number,
  gamma: number,
  lambda: number,
): GaeResult {
  const T = rewards.length
  const deltas = new Array<number>(T).fill(0)
  const advantages = new Array<number>(T).fill(0)
  const returns = new Array<number>(T).fill(0)

  let gae = 0
  for (let t = T - 1; t >= 0; t--) {
    const nonTerminal = dones[t] ? 0 : 1
    const vNext = t === T - 1 ? nextValue : values[t + 1]
    const delta = rewards[t] + gamma * vNext * nonTerminal - values[t]
    gae = delta + gamma * lambda * nonTerminal * gae
    deltas[t] = delta
    advantages[t] = gae
    returns[t] = gae + values[t]
  }

  return { deltas, advantages, returns }
}

export function computeDiscountedReturns(
  rewards: readonly number[],
  dones: readonly boolean[],
  nextValue: number,
  gamma: number,
): number[] {
  const T = rewards.length
  const out = new Array<number>(T).fill(0)
  let G = nextValue
  for (let t = T - 1; t >= 0; t--) {
    const nonTerminal = dones[t] ? 0 : 1
    G = rewards[t] + gamma * nonTerminal * G
    out[t] = G
  }
  return out
}

export function gaeWeights(steps: number, gamma: number, lambda: number): number[] {
  const out: number[] = []
  const factor = gamma * lambda
  for (let k = 0; k < steps; k++) {
    out.push(k === 0 ? 1 : factor ** k)
  }
  return out
}

/* -------------------------------------------------------------------------- */
/* 4. 7 格走廊：在线一步 Actor-Critic vs REINFORCE                              */
/* -------------------------------------------------------------------------- */

export const CORRIDOR_SIZE = 7
export const CORRIDOR_START = 3
export const CORRIDOR_STEP_COST = -0.01
export const CORRIDOR_MAX_STEPS = 50

export interface CorridorOptions {
  alphaActor: number
  alphaCritic: number
  episodes?: number
  runs?: number
  gamma?: number
}

export interface CorridorComparison {
  acMeanReturn: number[]
  acStdReturn: number[]
  rfMeanReturn: number[]
  rfStdReturn: number[]
  acLearnedV: number[]
  acRightProb: number[]
  rfRightProb: number[]
}

export function runCorridorComparison(opts: CorridorOptions, seed: number): CorridorComparison {
  const alphaActor = clamp(opts.alphaActor, 0.01, 1.0)
  const alphaCritic = clamp(opts.alphaCritic, 0.01, 1.0)
  const episodes = Math.max(10, Math.min(400, Math.round(opts.episodes ?? 120)))
  const runs = Math.max(1, Math.min(60, Math.round(opts.runs ?? 20)))
  const gamma = clamp(opts.gamma ?? 0.95, 0.5, 0.999)

  const runAlgo = (algo: "ac" | "rf", algoSeed: number) => {
    const rng = mulberry32(algoSeed)
    const perEpisode: number[][] = Array.from({ length: episodes }, () => new Array<number>(runs).fill(0))
    const finalV = new Array<number>(CORRIDOR_SIZE).fill(0)
    const finalRightProb = new Array<number>(CORRIDOR_SIZE).fill(0)

    for (let r = 0; r < runs; r++) {
      const theta: [number, number][] = Array.from({ length: CORRIDOR_SIZE }, () => [0, 0])
      const V = new Array<number>(CORRIDOR_SIZE).fill(0)

      for (let ep = 0; ep < episodes; ep++) {
        let s = CORRIDOR_START
        let epReturn = 0
        const trajS: number[] = []
        const trajA: number[] = []
        const trajR: number[] = []

        for (let step = 0; step < CORRIDOR_MAX_STEPS; step++) {
          const p = softmax(theta[s])
          const a = rng() < p[0] ? 0 : 1
          const ns = a === 0 ? s - 1 : s + 1
          const done = ns === 0 || ns === CORRIDOR_SIZE - 1
          const reward = CORRIDOR_STEP_COST + (ns === CORRIDOR_SIZE - 1 ? 1.0 : 0.0)
          epReturn += reward

          if (algo === "ac") {
            const vNext = done ? 0 : V[ns]
            const delta = reward + gamma * vNext - V[s]
            V[s] = clamp(V[s] + alphaCritic * delta, -10, 10)
            theta[s][0] = clamp(theta[s][0] + alphaActor * delta * ((a === 0 ? 1 : 0) - p[0]), -20, 20)
            theta[s][1] = clamp(theta[s][1] + alphaActor * delta * ((a === 1 ? 1 : 0) - p[1]), -20, 20)
          } else {
            trajS.push(s)
            trajA.push(a)
            trajR.push(reward)
          }

          s = ns
          if (done) break
        }

        if (algo === "rf") {
          let G = 0
          const returns = new Array<number>(trajR.length).fill(0)
          for (let t = trajR.length - 1; t >= 0; t--) {
            G = trajR[t] + gamma * G
            returns[t] = G
          }
          for (let t = 0; t < trajS.length; t++) {
            const st = trajS[t]
            const at = trajA[t]
            const Gt = returns[t]
            const p = softmax(theta[st])
            theta[st][0] = clamp(theta[st][0] + alphaActor * Gt * ((at === 0 ? 1 : 0) - p[0]), -20, 20)
            theta[st][1] = clamp(theta[st][1] + alphaActor * Gt * ((at === 1 ? 1 : 0) - p[1]), -20, 20)
          }
        }

        perEpisode[ep][r] = epReturn
      }

      for (let s = 0; s < CORRIDOR_SIZE; s++) {
        finalV[s] += V[s] / runs
        finalRightProb[s] += softmax(theta[s])[1] / runs
      }
    }

    return {
      meanReturn: perEpisode.map((arr) => mean(arr)),
      stdReturn: perEpisode.map((arr) => std(arr)),
      learnedV: finalV,
      rightProb: finalRightProb,
    }
  }

  // 两条算法使用独立确定性子种子，拖动 alphaCritic 时 REINFORCE 参照曲线保持不动
  const ac = runAlgo("ac", seed)
  const rf = runAlgo("rf", (seed ^ 0x9e3779b9) >>> 0)

  return {
    acMeanReturn: ac.meanReturn,
    acStdReturn: ac.stdReturn,
    rfMeanReturn: rf.meanReturn,
    rfStdReturn: rf.stdReturn,
    acLearnedV: ac.learnedV,
    acRightProb: ac.rightProb,
    rfRightProb: rf.rightProb,
  }
}

/* -------------------------------------------------------------------------- */
/* 5. PPO 裁剪代理目标                                                          */
/* -------------------------------------------------------------------------- */

export interface PpoClipEval {
  unclipped: number
  clipped: number
  objective: number
  gradR: number
  isClipped: boolean
}

export function ppoClipEval(r: number, advantage: number, epsilon: number): PpoClipEval {
  const eps = clamp(epsilon, 1e-4, 0.95)
  const ratio = Math.max(0, r)
  const rClipped = clamp(ratio, 1 - eps, 1 + eps)
  const unclipped = ratio * advantage
  const clipped = rClipped * advantage
  const objective = Math.min(unclipped, clipped)

  let isClipped = false
  let gradR = advantage
  if (advantage > 0) {
    isClipped = ratio > 1 + eps
    gradR = isClipped ? 0 : advantage
  } else if (advantage < 0) {
    isClipped = ratio < 1 - eps
    gradR = isClipped ? 0 : advantage
  } else {
    isClipped = false
    gradR = 0
  }

  return { unclipped, clipped, objective, gradR, isClipped }
}
