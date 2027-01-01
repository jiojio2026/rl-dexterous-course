import { describe, expect, it } from "vitest"
import { mean } from "@/kit/lab/math"
import {
  CLIFF_GOAL,
  CLIFF_START,
  TRUE_RANDOM_WALK_VALUES,
  rmsError,
  runCliffComparison,
  runFirstVisitMc,
  runTdVsMc,
  stepCliff,
} from "@/widgets/tabular/model"

describe("tabular models", () => {
  it("random walk true values match [1/6, 2/6, 3/6, 4/6, 5/6]", () => {
    expect(TRUE_RANDOM_WALK_VALUES).toHaveLength(5)
    for (let i = 0; i < 5; i++) {
      expect(TRUE_RANDOM_WALK_VALUES[i]).toBeCloseTo((i + 1) / 6, 10)
    }
    expect(rmsError([0.5, 0.5, 0.5, 0.5, 0.5])).toBeCloseTo(Math.sqrt(1 / 18), 10)
  })

  it("first-visit MC converges toward true random walk values within 500 episodes", () => {
    const hist = runFirstVisitMc(500, 42)
    expect(hist.snapshots).toHaveLength(500)
    expect(hist.rms).toHaveLength(500)

    const finalRms = hist.rms[499]
    const finalV = hist.snapshots[499]
    expect(finalRms).toBeLessThan(0.06)
    for (let s = 0; s < 5; s++) {
      expect(Math.abs(finalV[s] - TRUE_RANDOM_WALK_VALUES[s])).toBeLessThan(0.1)
    }
  })

  it("TD(0) achieves significantly lower RMS error than constant-alpha MC at alpha = 0.1", () => {
    const res = runTdVsMc({ alpha: 0.1, episodes: 100, runs: 50 }, 42)
    expect(res.tdRms).toHaveLength(101)
    expect(res.mcRms).toHaveLength(101)
    expect(res.tdRms[0]).toBeCloseTo(Math.sqrt(1 / 18), 6)
    expect(res.mcRms[0]).toBeCloseTo(Math.sqrt(1 / 18), 6)

    expect(res.tdRms[100]).toBeLessThan(0.12)
    expect(res.tdRms[100]).toBeLessThan(res.mcRms[100] - 0.04)
    expect(res.tdPerStateRmse[2]).toBeLessThan(res.mcPerStateRmse[2])
  })

  it("cliff walking dynamics handle normal steps, cliff falls, and goal termination", () => {
    // 从起点 (3,0) 向右走 (1) 掉入悬崖 (3,1) -> 回起点、奖 -100、未结束
    const fall = stepCliff(CLIFF_START, 1)
    expect(fall.fell).toBe(true)
    expect(fall.r).toBe(-100)
    expect(fall.s2).toBe(CLIFF_START)
    expect(fall.done).toBe(false)

    // 从 (2,11)=35 向下走 (2) 到达终点 (3,11)=47 -> 奖 -1、结束
    const goal = stepCliff(35, 2)
    expect(goal.fell).toBe(false)
    expect(goal.r).toBe(-1)
    expect(goal.s2).toBe(CLIFF_GOAL)
    expect(goal.done).toBe(true)
  })

  it("cliff walking: both learn to reach goal, SARSA gets higher online return, Q-learning finds shorter path", () => {
    const res = runCliffComparison({ epsilon: 0.1, alpha: 0.5, episodes: 500, maxSteps: 200 }, 42)

    const sarsaFinal = res.sarsa.snapshots[500]
    const qFinal = res.qLearning.snapshots[500]

    expect(sarsaFinal.reachedGoal).toBe(true)
    expect(qFinal.reachedGoal).toBe(true)

    // 后期（最后 100 回合）在线平均回报：SARSA 高于 Q-learning
    const sarsaLate = mean(res.sarsa.returns.slice(400))
    const qLate = mean(res.qLearning.returns.slice(400))
    expect(sarsaLate).toBeGreaterThan(qLate + 10)
    expect(sarsaLate).toBeGreaterThan(-40)

    // 贪心路径长度：Q-learning 贴悬崖走最短（13 步），SARSA 绕上方安全路径更长
    expect(qFinal.steps).toBe(13)
    expect(sarsaFinal.steps).toBeGreaterThan(qFinal.steps)
  })

  it("handles extreme parameter bounds cleanly without NaN or Infinity", () => {
    for (const alpha of [0.01, 0.3]) {
      const td = runTdVsMc({ alpha, episodes: 100, runs: 50 }, 7)
      expect(td.tdRms.every(Number.isFinite)).toBe(true)
      expect(td.mcRms.every(Number.isFinite)).toBe(true)
    }

    for (const [epsilon, alpha] of [
      [0.01, 0.05],
      [0.3, 0.8],
    ]) {
      const cliff = runCliffComparison({ epsilon, alpha, episodes: 500, maxSteps: 200 }, 7)
      expect(cliff.sarsa.smoothedReturns.every(Number.isFinite)).toBe(true)
      expect(cliff.qLearning.smoothedReturns.every(Number.isFinite)).toBe(true)
    }
  })
})
