import { describe, expect, it } from "vitest"
import { SUTTON_4X4, greedy, policyEvaluation, valueIteration } from "@/lab/rl/gridworld"
import {
  DOWN_RIGHT_POLICY,
  UNIFORM_POLICY,
  VI_GOAL,
  VI_PIT,
  VI_START,
  makeViGrid,
  policyIteration,
  traceIntendedPath,
} from "@/widgets/dp/model"

describe("dp models", () => {
  it("SUTTON_4X4 uniform policy evaluation converges to Sutton & Barto Example 4.1 row 0 ≈ [0, -14, -20, -22]", () => {
    const res = policyEvaluation(SUTTON_4X4, UNIFORM_POLICY, 1.0, 200, 1e-4)
    const v = res.snapshots[200]
    const expectedRow0 = [0, -14, -20, -22]
    for (let c = 0; c < 4; c++) {
      expect(Math.abs(v[c] - expectedRow0[c])).toBeLessThan(0.01)
    }
    expect(res.deltas[200]).toBeLessThan(1e-4)
    expect(res.convergedAt).toBeLessThan(200)
  })

  it("SUTTON_4X4 down-right policy converges cleanly at gamma = 1 without diverging", () => {
    const res = policyEvaluation(SUTTON_4X4, DOWN_RIGHT_POLICY, 1.0, 200, 1e-4)
    const v = res.snapshots[200]
    // Manhattan distance to terminal 15: row 0 is [0, -5, -4, -3]
    expect(v[0]).toBeCloseTo(0, 6)
    expect(v[1]).toBeCloseTo(-5, 6)
    expect(v[2]).toBeCloseTo(-4, 6)
    expect(v[3]).toBeCloseTo(-3, 6)
    expect(v[14]).toBeCloseTo(-1, 6)
    expect(v[15]).toBeCloseTo(0, 6)
    expect(res.convergedAt).toBeLessThanOrEqual(10)
  })

  it("5x5 risk grid: value iteration and policy iteration agree on optimal values and policies", () => {
    for (const slip of [0.0, 0.2, 0.3, 0.4]) {
      const mdp = makeViGrid(slip)
      const gamma = 0.95
      const vi = valueIteration(mdp, gamma, 100, 1e-6)
      const vVi = vi.snapshots[100]
      const piVi = greedy(mdp, vVi, gamma)
      const piRes = policyIteration(mdp, gamma)

      for (let s = 0; s < mdp.nS; s++) {
        expect(Math.abs(vVi[s] - piRes.v[s])).toBeLessThan(1e-4)
        if (!mdp.terminal(s) && !mdp.walls.has(s)) {
          expect(piVi[s]).toContain(piRes.policy[s])
        }
      }
      expect(piRes.iterations).toBeLessThanOrEqual(10)
    }
  })

  it("5x5 risk grid: low slip takes shortcut past pit, high slip detours safely around pit", () => {
    const gamma = 0.95

    // Low slip (0.0): straight right shortcut [5, 6, 7, 8, 9]
    const mdpLow = makeViGrid(0.0)
    const vLow = valueIteration(mdpLow, gamma, 100, 1e-6).snapshots[100]
    const arrowsLow = greedy(mdpLow, vLow, gamma)
    expect(arrowsLow[VI_START]).toEqual([1]) // 右
    expect(arrowsLow[6]).toEqual([1]) // 右（贴近陷阱 11 上方）
    const pathLow = traceIntendedPath(mdpLow, arrowsLow, VI_START)
    expect(pathLow).toEqual([5, 6, 7, 8, 9])

    // High slip (0.3): safe upper detour [5, 0, 1, 2, 3, 4, 9] avoiding pit 11 and cell 6
    const mdpHigh = makeViGrid(0.3)
    const vHigh = valueIteration(mdpHigh, gamma, 100, 1e-6).snapshots[100]
    const arrowsHigh = greedy(mdpHigh, vHigh, gamma)
    expect(arrowsHigh[VI_START]).toEqual([0]) // 上
    expect(arrowsHigh[6]).toEqual([0]) // 上（远离陷阱 11）
    const pathHigh = traceIntendedPath(mdpHigh, arrowsHigh, VI_START)
    expect(pathHigh).toEqual([5, 0, 1, 2, 3, 4, 9])
    expect(pathHigh).not.toContain(VI_PIT)
    expect(pathHigh[pathHigh.length - 1]).toBe(VI_GOAL)
  })
})
