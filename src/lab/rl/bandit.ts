import { argmaxRandTie, mulberry32, randn } from "@/kit/lab/math"

export type BanditMethod = "eps-greedy" | "ucb" | "optimistic"

export interface BanditConfig {
  k?: number
  runs: number
  steps: number
  method: BanditMethod
  epsilon?: number
  c?: number
  q0?: number
  /** 步长；乐观初值默认 0.1（固定步长，符合 Sutton §2.6），其余默认样本平均 1/N。 */
  alpha?: number
}

export interface BanditResult {
  avgReward: number[]
  optAction: number[]
}

/** 10 臂老虎机测试台：各臂真实均值 q*(a) ~ N(0, 1)，每次拉动奖励 R ~ N(q*(a), 1)。 */
export function runBandits(cfg: BanditConfig, seed = 42): BanditResult {
  const k = cfg.k ?? 10
  const runs = Math.max(1, Math.floor(cfg.runs))
  const steps = Math.max(1, Math.floor(cfg.steps))
  const rng = mulberry32(seed)

  const rewardSum = new Float64Array(steps)
  const optSum = new Float64Array(steps)

  const qTrue = new Float64Array(k)
  const qEst = new Float64Array(k)
  const counts = new Int32Array(k)
  const scores = new Float64Array(k)

  const eps = cfg.epsilon ?? 0.1
  const c = cfg.c ?? 2
  const q0 = cfg.method === "optimistic" ? (cfg.q0 ?? 5) : 0
  const fixedAlpha = cfg.alpha ?? (cfg.method === "optimistic" ? 0.1 : 0)

  for (let run = 0; run < runs; run++) {
    let bestArm = 0
    let bestVal = -Infinity
    for (let a = 0; a < k; a++) {
      const m = randn(rng)
      qTrue[a] = m
      if (m > bestVal) {
        bestVal = m
        bestArm = a
      }
      qEst[a] = q0
      counts[a] = 0
    }

    for (let t = 0; t < steps; t++) {
      let action = 0
      if (cfg.method === "eps-greedy") {
        if (rng() < eps) {
          action = Math.floor(rng() * k)
        } else {
          action = argmaxRandTie(qEst, rng)
        }
      } else if (cfg.method === "ucb") {
        const logT = Math.log(t + 1)
        let unvisited = -1
        for (let a = 0; a < k; a++) {
          if (counts[a] === 0) {
            unvisited = a
            break
          }
          scores[a] = qEst[a] + c * Math.sqrt(logT / counts[a])
        }
        action = unvisited !== -1 ? unvisited : argmaxRandTie(scores, rng)
      } else {
        action = argmaxRandTie(qEst, rng)
      }

      const r = qTrue[action] + randn(rng)
      counts[action] += 1
      const stepSize = fixedAlpha > 0 ? fixedAlpha : 1 / counts[action]
      qEst[action] += stepSize * (r - qEst[action])

      rewardSum[t] += r
      if (action === bestArm) optSum[t] += 1
    }
  }

  const avgReward = new Array<number>(steps)
  const optAction = new Array<number>(steps)
  for (let t = 0; t < steps; t++) {
    avgReward[t] = rewardSum[t] / runs
    optAction[t] = optSum[t] / runs
  }
  return { avgReward, optAction }
}
