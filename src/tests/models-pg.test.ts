import { describe, expect, it } from "vitest"
import {
  GAE_DEMO_BASE_VALUES,
  GAE_DEMO_DONES,
  GAE_DEMO_REWARDS,
  REINFORCE_ARM_MEANS,
  computeDiscountedReturns,
  computeGae,
  evaluateBaseline,
  gaeWeights,
  ppoClipEval,
  runCorridorComparison,
  runReinforceBandit,
  sampleBaselineData,
} from "@/widgets/pg/model"

describe("pg models", () => {
  it("REINFORCE learns the optimal arm on the 3-arm stochastic bandit and lowers jitter with larger batch", () => {
    const res = runReinforceBandit({ alpha: 0.15, batchSize: 16, steps: 300 }, 42)
    expect(res.probs).toHaveLength(301)
    const last = res.probs[300]
    expect(last[0] + last[1] + last[2]).toBeCloseTo(1, 8)
    // 臂 2（索引 1，均值 1.2）应成为最高概率动作
    expect(last[1]).toBeGreaterThan(0.75)
    expect(res.expectedReward[300]).toBeGreaterThan(REINFORCE_ARM_MEANS[2] + 0.3)

    // batch=32 的梯度范数波动显著小于 batch=1
    const b1 = runReinforceBandit({ alpha: 0.1, batchSize: 1, steps: 200 }, 7)
    const b32 = runReinforceBandit({ alpha: 0.1, batchSize: 32, steps: 200 }, 7)
    const avgNorm1 = b1.gradNorm.slice(1, 50).reduce((a, b) => a + b, 0) / 49
    const avgNorm32 = b32.gradNorm.slice(1, 50).reduce((a, b) => a + b, 0) / 49
    expect(avgNorm32).toBeLessThan(avgNorm1)
  })

  it("baseline subtraction preserves unbiased gradient expectation while drastically reducing variance", () => {
    const samples = sampleBaselineData(42, 4000, 0.3, [10.0, 8.0], 1.0)
    const atZero = evaluateBaseline(samples, 0)
    const atMean = evaluateBaseline(samples, samples.meanReward)
    const atOpt = evaluateBaseline(samples, samples.empiricalOptBaseline)

    // 经验梯度均值应接近理论真值 0.3 * 0.7 * (10 - 8) = 0.42
    expect(samples.trueGrad).toBeCloseTo(0.42, 10)
    expect(Math.abs(atZero.gradMean - samples.trueGrad)).toBeLessThan(0.15)
    expect(Math.abs(atMean.gradMean - samples.trueGrad)).toBeLessThan(0.05)

    // 在平均奖励附近方差比无基线降低至少 20 倍
    expect(atMean.gradVar).toBeLessThan(atZero.gradVar / 20)
    expect(atOpt.gradVar).toBeLessThanOrEqual(atMean.gradVar + 1e-12)
  })

  it("GAE matches hand-computed example and satisfies exact λ=0 and λ=1 identities", () => {
    // 手算 3 步小例子：r = [1, 0, 2], V = [0.5, 1.0, 0.8], terminal at t=2, γ=0.9, λ=0.5
    // δ2 = 2 + 0 - 0.8 = 1.2
    // δ1 = 0 + 0.9 * 0.8 - 1.0 = -0.28
    // δ0 = 1 + 0.9 * 1.0 - 0.5 = 1.4
    // A2 = 1.2
    // A1 = -0.28 + 0.45 * 1.2 = 0.26
    // A0 = 1.4 + 0.45 * 0.26 = 1.517
    const rewards = [1, 0, 2]
    const values = [0.5, 1.0, 0.8]
    const dones = [false, false, true]
    const gae = computeGae(rewards, values, dones, 0, 0.9, 0.5)

    expect(gae.deltas[0]).toBeCloseTo(1.4, 12)
    expect(gae.deltas[1]).toBeCloseTo(-0.28, 12)
    expect(gae.deltas[2]).toBeCloseTo(1.2, 12)

    expect(gae.advantages[2]).toBeCloseTo(1.2, 12)
    expect(gae.advantages[1]).toBeCloseTo(0.26, 12)
    expect(gae.advantages[0]).toBeCloseTo(1.517, 12)

    // 断言 λ = 1 时 A_t^GAE === G_t - V(s_t)（误差 < 1e-10）
    const gamma = 0.95
    const gae1 = computeGae(GAE_DEMO_REWARDS, GAE_DEMO_BASE_VALUES, GAE_DEMO_DONES, 0, gamma, 1.0)
    const mcReturns = computeDiscountedReturns(GAE_DEMO_REWARDS, GAE_DEMO_DONES, 0, gamma)
    for (let t = 0; t < GAE_DEMO_REWARDS.length; t++) {
      expect(Math.abs(gae1.advantages[t] - (mcReturns[t] - GAE_DEMO_BASE_VALUES[t]))).toBeLessThan(1e-10)
    }

    // 断言 λ = 0 时 A_t^GAE === δ_t（误差 < 1e-10）
    const gae0 = computeGae(GAE_DEMO_REWARDS, GAE_DEMO_BASE_VALUES, GAE_DEMO_DONES, 0, gamma, 0.0)
    for (let t = 0; t < GAE_DEMO_REWARDS.length; t++) {
      expect(Math.abs(gae0.advantages[t] - gae0.deltas[t])).toBeLessThan(1e-10)
    }

    // 权重数组检查：k=0 时权重必为 1（即使 λ=0）
    expect(gaeWeights(4, 0.95, 0)).toEqual([1, 0, 0, 0])
    expect(gaeWeights(3, 0.9, 0.5)[2]).toBeCloseTo(0.45 ** 2, 12)
  })

  it("corridor Actor-Critic learns monotonic value function and approaches optimal return", () => {
    const res = runCorridorComparison({ alphaActor: 0.25, alphaCritic: 0.4, episodes: 120, runs: 20 }, 42)
    expect(res.acMeanReturn).toHaveLength(120)
    expect(res.rfMeanReturn).toHaveLength(120)

    const acFinal = res.acMeanReturn.slice(90).reduce((a, b) => a + b, 0) / 30
    const rfFinal = res.rfMeanReturn.slice(90).reduce((a, b) => a + b, 0) / 30
    expect(acFinal).toBeGreaterThan(0.88)
    expect(rfFinal).toBeGreaterThan(0.88)

    // Critic 学到从左到右递增的状态价值：V(1) < V(3) < V(5)
    expect(res.acLearnedV[1]).toBeLessThan(res.acLearnedV[3])
    expect(res.acLearnedV[3]).toBeLessThan(res.acLearnedV[5])
    expect(res.acRightProb[3]).toBeGreaterThan(0.85)
  })

  it("PPO clipped objective clips only overly optimistic updates and zeros gradient there", () => {
    const eps = 0.2
    // A = +1：r > 1 + eps 被截断，梯度为 0；r < 1 - eps 不截断，梯度仍为 +1
    const posClipped = ppoClipEval(1.5, 1, eps)
    expect(posClipped.isClipped).toBe(true)
    expect(posClipped.objective).toBeCloseTo(1.2, 10)
    expect(posClipped.gradR).toBe(0)

    const posActive = ppoClipEval(0.5, 1, eps)
    expect(posActive.isClipped).toBe(false)
    expect(posActive.objective).toBeCloseTo(0.5, 10)
    expect(posActive.gradR).toBe(1)

    // A = -1：r < 1 - eps 被截断，梯度为 0；r > 1 + eps 不截断，梯度仍为 -1
    const negClipped = ppoClipEval(0.5, -1, eps)
    expect(negClipped.isClipped).toBe(true)
    expect(negClipped.objective).toBeCloseTo(-0.8, 10)
    expect(negClipped.gradR).toBe(0)

    const negActive = ppoClipEval(1.5, -1, eps)
    expect(negActive.isClipped).toBe(false)
    expect(negActive.objective).toBeCloseTo(-1.5, 10)
    expect(negActive.gradR).toBe(-1)
  })
})
