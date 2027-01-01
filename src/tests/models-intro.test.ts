import { describe, expect, it } from "vitest"
import { runBandits } from "@/lab/rl/bandit"
import { SUTTON_4X4, makeGrid, sampleStep } from "@/lab/rl/gridworld"
import { mulberry32 } from "@/kit/lab/math"
import { evalRandomPolicy, stepGripper } from "@/widgets/intro/AgentLoopLab"
import { makeMdpLabGrid, sampleTransitions } from "@/widgets/intro/MdpLab"
import {
  NEAR_VS_FAR_CROSSOVER,
  PRESET_FAR_REWARDS,
  PRESET_GOAL_REWARDS,
  PRESET_NEAR_REWARDS,
  computeReturnsBackward,
  effectiveHorizon,
} from "@/widgets/intro/DiscountLab"

describe("intro models", () => {
  it("1D gripper optimal trajectory achieves +6 and beats random policy", () => {
    let pos = 1
    let steps = 0
    let ret = 0
    for (let i = 0; i < 4; i++) {
      const r = stepGripper(pos, "right", steps)
      pos = r.nextPos
      ret += r.reward
      steps += 1
      expect(r.done).toBe(false)
    }
    const g = stepGripper(pos, "grasp", steps)
    ret += g.reward
    expect(g.done).toBe(true)
    expect(g.success).toBe(true)
    expect(ret).toBe(6)

    const rand = evalRandomPolicy(200, 123)
    expect(rand.avgReturn).toBeLessThan(0)
  })

  it("10-arm bandit: eps=0.1 achieves higher optimal action rate than greedy eps=0 at step 1000", () => {
    const greedy = runBandits({ runs: 200, steps: 1000, method: "eps-greedy", epsilon: 0 }, 42)
    const eps01 = runBandits({ runs: 200, steps: 1000, method: "eps-greedy", epsilon: 0.1 }, 42)
    const ucb = runBandits({ runs: 200, steps: 1000, method: "ucb", c: 2 }, 42)

    expect(eps01.optAction[999]).toBeGreaterThan(greedy.optAction[999] + 0.15)
    expect(ucb.avgReward[999]).toBeGreaterThan(greedy.avgReward[999])
  })

  it("gridworld transition probabilities sum to 1 and match slip specification", () => {
    const mdp = makeGrid({ rows: 4, cols: 4, walls: [5], terminals: { 15: 1 }, stepReward: -0.04, slip: 0.2 })
    for (let s = 0; s < mdp.nS; s++) {
      for (let a = 0; a < mdp.nA; a++) {
        const dist = mdp.P(s, a)
        const total = dist.reduce((acc, tr) => acc + tr.p, 0)
        expect(total).toBeCloseTo(1, 8)
      }
    }
    // From state 6 (row 1, col 2) moving right (1): right->7 (0.8), up->2 (0.1), down->10 (0.1)
    const dist = mdp.P(6, 1)
    const byState = new Map(dist.map((t) => [t.s2, t.p]))
    expect(byState.get(7)).toBeCloseTo(0.8, 8)
    expect(byState.get(2)).toBeCloseTo(0.1, 8)
    expect(byState.get(10)).toBeCloseTo(0.1, 8)

    // Sampling produces valid states
    const rng = mulberry32(7)
    for (let i = 0; i < 50; i++) {
      const res = sampleStep(SUTTON_4X4, 5, i % 4, rng)
      expect(res.s2).toBeGreaterThanOrEqual(0)
      expect(res.s2).toBeLessThan(16)
    }
  })

  it("MdpLab transition probabilities merge wall bounces and empirical frequencies match theory", () => {
    const mdp = makeMdpLabGrid(0.2)
    // s6 moving right: 0.8->7, 0.1->2 (up), 0.1->6 (wall 10 bounce)
    const dist6 = new Map(mdp.P(6, 1).map((tr) => [tr.s2, tr.p]))
    expect(dist6.get(7)).toBeCloseTo(0.8, 8)
    expect(dist6.get(2)).toBeCloseTo(0.1, 8)
    expect(dist6.get(6)).toBeCloseTo(0.1, 8)

    // s11 moving down: 0.8->15 (goal +10), 0.2->11 (right boundary + wall 10 merged)
    const dist11 = new Map(mdp.P(11, 2).map((tr) => [tr.s2, tr.p]))
    expect(dist11.get(15)).toBeCloseTo(0.8, 8)
    expect(dist11.get(11)).toBeCloseTo(0.2, 8)

    const stats = sampleTransitions(mdp, 6, 1, 2000, 42)
    expect(stats.total).toBe(2000)
    expect(stats.maxError).toBeLessThan(0.05)
  })

  it("DiscountLab backward returns, crossover at gamma ≈ 0.918, and finite horizon at 0.999", () => {
    // [-1, -1, +10] with gamma=0.9 => G2=10, G1=8.0, G0=6.2
    const g = computeReturnsBackward([-1, -1, 10], 0.9)
    expect(g[2]).toBeCloseTo(10, 8)
    expect(g[1]).toBeCloseTo(8.0, 8)
    expect(g[0]).toBeCloseTo(6.2, 8)

    // Goal preset at gamma=1 equals +1
    expect(computeReturnsBackward(PRESET_GOAL_REWARDS, 1.0)[0]).toBeCloseTo(1.0, 8)

    // Crossover between near (+1 at step 3) and far (+10 at step 30)
    expect(NEAR_VS_FAR_CROSSOVER).toBeCloseTo(0.918257, 5)
    expect(computeReturnsBackward(PRESET_NEAR_REWARDS, 0.9)[0]).toBeGreaterThan(
      computeReturnsBackward(PRESET_FAR_REWARDS, 0.9)[0],
    )
    expect(computeReturnsBackward(PRESET_FAR_REWARDS, 0.95)[0]).toBeGreaterThan(
      computeReturnsBackward(PRESET_NEAR_REWARDS, 0.95)[0],
    )

    // Safe finite horizon at boundary gamma=0.999 and gamma=0
    expect(effectiveHorizon(0)).toBeCloseTo(1, 8)
    expect(effectiveHorizon(0.999)).toBeCloseTo(1000, 4)
  })
})
