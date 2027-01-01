import { describe, expect, it } from "vitest"
import {
  SHADOW_HAND_ACTIONS,
  computeActionExplosion,
  fitRbfModel,
  formatDurationZh,
  formatSciCount,
  lookupMlpSnapshot,
  solveLinearSystem,
  trainMlpTrajectory,
} from "@/widgets/approx/model"

describe("approx models", () => {
  it("Gaussian elimination solves exact linear systems and stays finite on singular inputs", () => {
    const x = solveLinearSystem(
      [
        [2, 1, -1],
        [-3, -1, 2],
        [-2, 1, 2],
      ],
      [8, -11, -3],
    )
    expect(x[0]).toBeCloseTo(2, 8)
    expect(x[1]).toBeCloseTo(3, 8)
    expect(x[2]).toBeCloseTo(-1, 8)

    const singular = solveLinearSystem(
      [
        [1, 1],
        [1, 1],
      ],
      [2, 2],
    )
    expect(singular.every((v) => Number.isFinite(v))).toBe(true)
  })

  it("RBF ridge regression fits target accurately at K=8, sigma=0.12 and stays finite at slider extremes", () => {
    const good = fitRbfModel({ k: 8, sigma: 0.12, n: 60, seed: 42 })
    expect(good.testMse).toBeLessThan(0.05)
    expect(Number.isFinite(good.trainMse)).toBe(true)

    const underfit = fitRbfModel({ k: 2, sigma: 0.4, n: 60, seed: 42 })
    expect(underfit.testMse).toBeGreaterThan(good.testMse)

    // Extreme slider corners must never produce NaN or Infinity
    for (const k of [2, 30]) {
      for (const sigma of [0.03, 0.4]) {
        for (const n of [10, 120]) {
          const res = fitRbfModel({ k, sigma, n, seed: 7 })
          expect(Number.isFinite(res.trainMse)).toBe(true)
          expect(Number.isFinite(res.testMse)).toBe(true)
          expect(res.curvePoints.every(([sx, sy]) => Number.isFinite(sx) && Number.isFinite(sy))).toBe(true)
        }
      }
    }
  })

  it("MLP trajectory converges on sin(pi*x) and detects divergence cleanly at large lr", () => {
    const t0 = performance.now()
    const traj = trainMlpTrajectory({ hiddenSize: 8, lr: 0.05, seed: 42 })
    const elapsedDefault = performance.now() - t0
    expect(elapsedDefault).toBeLessThan(150)

    const startSnap = lookupMlpSnapshot(traj, 0)
    const endSnap = lookupMlpSnapshot(traj, 3000)
    expect(traj.diverged).toBe(false)
    expect(endSnap.trainLoss).toBeLessThan(startSnap.trainLoss * 0.2)
    expect(endSnap.testMse).toBeLessThan(0.03)

    // Worst-case size H=32 must stay well within 300ms budget
    const t1 = performance.now()
    const big = trainMlpTrajectory({ hiddenSize: 32, lr: 0.05, seed: 42 })
    expect(performance.now() - t1).toBeLessThan(300)
    expect(big.snapshots).toHaveLength(61)

    // Huge learning rate triggers safe divergence handling without NaN (both default H=8 and H=32)
    for (const h of [8, 32]) {
      const div = trainMlpTrajectory({ hiddenSize: h, lr: 1.0, seed: 42 })
      expect(div.diverged).toBe(true)
      expect(div.divergedStep).not.toBeNull()
      for (const s of div.snapshots) {
        expect(Number.isFinite(s.trainLoss)).toBe(true)
        expect(Number.isFinite(s.testMse)).toBe(true)
        expect(s.predPoints.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y))).toBe(true)
      }
    }
  })

  it("Action explosion computes exact exponential scaling up to 11^24 without overflow", () => {
    const def = computeActionExplosion(6, 3)
    expect(def.actionCount).toBe(729)
    expect(def.shadowActions).toBe(3 ** 24)
    expect(SHADOW_HAND_ACTIONS).toBe(282429536481)

    const extreme = computeActionExplosion(24, 11)
    expect(Number.isFinite(extreme.actionCount)).toBe(true)
    expect(extreme.actionCount).toBeCloseTo(9.849732675807611e24, -15)
    expect(formatSciCount(SHADOW_HAND_ACTIONS)).toBe("2.82 × 10¹¹")
    expect(formatSciCount(729)).toBe("729")
    expect(formatDurationZh(SHADOW_HAND_ACTIONS / 1e6)).toContain("天")
    expect(formatDurationZh(extreme.evalSeconds)).toContain("年")
  })
})
