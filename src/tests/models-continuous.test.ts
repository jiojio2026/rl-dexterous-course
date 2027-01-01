import { describe, expect, it } from "vitest"
import {
  JOINT_MAX,
  JOINT_MIN,
  erf,
  expectedSquashedAction,
  gaussianEntropy,
  integrateSquashedPdf,
  mapActionToJoint,
  normalCdf,
  runQuadraticGD,
  sampleSquashedCurve,
  saturationProbability,
  squashedLogProb,
  squashedPdf,
} from "@/widgets/continuous/model"

describe("continuous models: tanh-squashed Gaussian policy", () => {
  it("erf and normalCdf match standard normal reference values", () => {
    expect(erf(0)).toBeCloseTo(0, 6)
    expect(normalCdf(0)).toBeCloseTo(0.5, 6)
    expect(normalCdf(1.959964)).toBeCloseTo(0.975, 4)
    expect(normalCdf(-1.959964)).toBeCloseTo(0.025, 4)
  })

  it("squashed density integrates to 1 across diverse (mu, logStd) pairs", () => {
    const cases: [number, number][] = [
      [0, -1.0],
      [0, 0.0],
      [0.5, -0.3],
      [-1.5, -0.5],
      [2.0, 0.2],
      [3.0, -2.0],
      [-2.5, 0.8],
      [0.0, 1.0],
    ]
    for (const [mu, logStd] of cases) {
      const std = Math.exp(logStd)
      const integral = integrateSquashedPdf(mu, std)
      expect(Math.abs(integral - 1), `mu=${mu}, logStd=${logStd}`).toBeLessThan(0.03)
    }
  })

  it("squashedLogProb matches log(squashedPdf(tanh(u))) and stays finite at boundaries", () => {
    const mu = 0.7
    const std = Math.exp(-0.2)
    for (const u of [-2.5, -0.8, 0, 0.5, 1.9, 3.0]) {
      const a = Math.tanh(u)
      const lp = squashedLogProb(u, mu, std)
      const pdf = squashedPdf(a, mu, std)
      expect(Math.exp(lp)).toBeCloseTo(pdf, 6)
    }
    expect(squashedPdf(1, 0, 1)).toBe(0)
    expect(squashedPdf(-1, 0, 1)).toBe(0)
    expect(squashedPdf(0.9999999999999, 2, 1)).toBe(0)

    const pts = sampleSquashedCurve(3, Math.exp(1), 4.0)
    for (const [x, y] of pts) {
      expect(Number.isFinite(x)).toBe(true)
      expect(Number.isFinite(y)).toBe(true)
      expect(y).toBeLessThanOrEqual(4.0)
    }
  })

  it("computes entropy, saturation rate, and mapped joint mean accurately", () => {
    expect(gaussianEntropy(0)).toBeCloseTo(0.5 * Math.log(2 * Math.PI * Math.E), 6)
    expect(expectedSquashedAction(0, 1)).toBeCloseTo(0, 6)
    expect(mapActionToJoint(-1)).toBeCloseTo(JOINT_MIN, 8)
    expect(mapActionToJoint(1)).toBeCloseTo(JOINT_MAX, 8)

    const lowSat = saturationProbability(0, Math.exp(-1))
    const highSat = saturationProbability(2.5, Math.exp(0))
    expect(lowSat).toBeLessThan(0.01)
    expect(highSat).toBeGreaterThan(0.7)

    const meanJoint = mapActionToJoint(expectedSquashedAction(0.5, Math.exp(-0.3)))
    expect(meanJoint).toBeGreaterThan(0.65)
    expect(meanJoint).toBeLessThan(1.3)
  })
})

describe("continuous models: ill-conditioned quadratic and observation normalization", () => {
  it("unnormalized features have condition number 400 and diverge above lr = 0.005", () => {
    const slow = runQuadraticGD(0.004, false)
    expect(slow.conditionNumber).toBe(400)
    expect(slow.diverged).toBe(false)
    expect(slow.convergedStep).toBeNull()
    expect(slow.finalLoss).toBeGreaterThan(0.5)

    const div = runQuadraticGD(0.01, false)
    expect(div.diverged).toBe(true)
    for (const p of div.points) {
      expect(Number.isFinite(p.w1)).toBe(true)
      expect(Number.isFinite(p.w2)).toBe(true)
      expect(Number.isFinite(p.loss)).toBe(true)
    }

    const extreme = runQuadraticGD(1.0, false)
    expect(extreme.diverged).toBe(true)
    expect(extreme.points.every((p) => Number.isFinite(p.w1) && Number.isFinite(p.w2))).toBe(true)
  })

  it("observation normalization lowers condition number to 1 and converges rapidly", () => {
    const fast = runQuadraticGD(0.25, true)
    expect(fast.conditionNumber).toBe(1)
    expect(fast.diverged).toBe(false)
    expect(fast.convergedStep).not.toBeNull()
    expect(fast.convergedStep!).toBeLessThan(20)
    expect(fast.finalLoss).toBeLessThan(1e-6)

    const oneStep = runQuadraticGD(1.0, true)
    expect(oneStep.diverged).toBe(false)
    expect(oneStep.convergedStep).toBe(1)
    expect(oneStep.finalLoss).toBeCloseTo(0, 10)
  })
})
