/**
 * continuous 章数学模型：
 * 1. 对角高斯策略与 tanh 有界压缩（含雅可比概率密度、精确饱和率与期望映射）。
 * 2. 病态二次损失上的梯度下降与观测归一化对比。
 */

export const JOINT_MIN = -0.3
export const JOINT_MAX = 1.6
export const SATURATION_THRESHOLD = 0.95

const SQRT_2PI = Math.sqrt(2 * Math.PI)
const HALF_LN_2PI_E = 0.5 * Math.log(2 * Math.PI * Math.E)

/** Abramowitz-Stegun 7.1.26 误差函数近似，最大绝对误差约 1.5e-7。 */
export function erf(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? 1 : x < 0 ? -1 : 0
  const sign = x < 0 ? -1 : 1
  const ax = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * ax)
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
  return sign * (1 - poly * Math.exp(-ax * ax))
}

/** 正态分布累计分布函数 Φ((x - μ) / σ)。 */
export function normalCdf(x: number, mu = 0, std = 1): number {
  const s = Math.max(std, 1e-8)
  return 0.5 * (1 + erf((x - mu) / (s * Math.SQRT2)))
}

/** 一维高斯概率密度 N(u | μ, σ²)。 */
export function normalPdf(u: number, mu: number, std: number): number {
  if (!Number.isFinite(u) || !Number.isFinite(mu) || !Number.isFinite(std)) return 0
  const s = Math.max(std, 1e-8)
  const z = (u - mu) / s
  const val = Math.exp(-0.5 * z * z) / (s * SQRT_2PI)
  return Number.isFinite(val) ? val : 0
}

/** 一维高斯微分熵 0.5 * ln(2πeσ²)（单位：nats）。 */
export function gaussianEntropy(logStd: number): number {
  return HALF_LN_2PI_E + logStd
}

/**
 * 经 a = tanh(u) 压缩后的概率密度：
 * p(a) = N(atanh(a) | μ, σ²) / (1 - a²)，在 |a| 接近 1 时安全返回 0，绝不除以零。
 */
export function squashedPdf(a: number, mu: number, std: number): number {
  if (!Number.isFinite(a) || !Number.isFinite(mu) || !Number.isFinite(std)) return 0
  const absA = Math.abs(a)
  if (absA >= 1 - 1e-12) return 0
  const oneMinusA2 = (1 - absA) * (1 + absA)
  if (oneMinusA2 <= 0) return 0
  const u = 0.5 * Math.log((1 + a) / (1 - a))
  const pdfU = normalPdf(u, mu, std)
  const val = pdfU / oneMinusA2
  return Number.isFinite(val) ? val : 0
}

function softplus(x: number): number {
  if (x > 30) return x
  if (x < -30) return Math.exp(x)
  return Math.log1p(Math.exp(x))
}

/** 数值稳定的 tanh 压缩高斯对数概率 log p(tanh(u))。 */
export function squashedLogProb(u: number, mu: number, std: number): number {
  const s = Math.max(std, 1e-8)
  const z = (u - mu) / s
  const logNormal = -0.5 * z * z - Math.log(s * SQRT_2PI)
  const logDetJacobian = 2 * (Math.LN2 - u - softplus(-2 * u))
  return logNormal - logDetJacobian
}

/** 饱和比例 P(|a| > threshold) = P(|u| > atanh(threshold))。 */
export function saturationProbability(
  mu: number,
  std: number,
  threshold = SATURATION_THRESHOLD,
): number {
  const clamped = Math.min(Math.max(threshold, 1e-6), 1 - 1e-9)
  const uCrit = 0.5 * Math.log((1 + clamped) / (1 - clamped))
  const leftTail = normalCdf(-uCrit, mu, std)
  const rightTail = 1 - normalCdf(uCrit, mu, std)
  return Math.min(1, Math.max(0, leftTail + rightTail))
}

/** 未压缩高斯越界比例 P(|u| > limit)。 */
export function outOfBoundsProbability(mu: number, std: number, limit = 1): number {
  const leftTail = normalCdf(-limit, mu, std)
  const rightTail = 1 - normalCdf(limit, mu, std)
  return Math.min(1, Math.max(0, leftTail + rightTail))
}

/** 确定性数值积分计算压缩动作均值 E[tanh(u)]，u ~ N(μ, σ²)。 */
export function expectedSquashedAction(mu: number, std: number, steps = 400): number {
  const s = Math.max(std, 1e-8)
  const zMax = 8
  const dz = (2 * zMax) / steps
  let acc = 0
  for (let i = 0; i <= steps; i++) {
    const z = -zMax + i * dz
    const w = i === 0 || i === steps ? 0.5 : 1
    const phi = Math.exp(-0.5 * z * z) / SQRT_2PI
    acc += w * Math.tanh(mu + s * z) * phi
  }
  const val = acc * dz
  return Math.min(1, Math.max(-1, val))
}

/** 将归一化动作 a ∈ [-1, 1] 线性映射到真实关节角范围 [low, high] (rad)。 */
export function mapActionToJoint(action: number, low = JOINT_MIN, high = JOINT_MAX): number {
  return low + 0.5 * (action + 1) * (high - low)
}

/**
 * 直接在动作坐标 a ∈ (-1, 1) 上用非均匀梯形积分检验 ∫_{-1}^{1} p(a) da = 1。
 * 网格点按 a_k = tanh(t_k) 在 ±1 附近加密，确保极端偏置或大方差时仍准确捕捉边界尖峰。
 */
export function integrateSquashedPdf(mu: number, std: number, steps = 2000): number {
  const tMax = 11
  const dt = (2 * tMax) / steps
  let prevA = Math.tanh(-tMax)
  let prevP = squashedPdf(prevA, mu, std)
  let area = 0
  for (let i = 1; i <= steps; i++) {
    const a = Math.tanh(-tMax + i * dt)
    const p = squashedPdf(a, mu, std)
    area += 0.5 * (prevP + p) * (a - prevA)
    prevA = a
    prevP = p
  }
  return area
}

/** 采样未压缩高斯密度曲线，供 Plot 渲染。 */
export function sampleGaussianCurve(
  mu: number,
  std: number,
  xMin: number,
  xMax: number,
  count = 200,
): [number, number][] {
  const out: [number, number][] = []
  const step = (xMax - xMin) / Math.max(1, count - 1)
  for (let i = 0; i < count; i++) {
    const x = xMin + i * step
    out.push([x, normalPdf(x, mu, std)])
  }
  return out
}

/**
 * 安全采样 tanh 压缩密度曲线，在 [-maxAbsA, maxAbsA] 内采样并在边界附近加密，
 * 同时将极大峰顶裁剪到 yCap 以防图形飞出坐标区。
 */
export function sampleSquashedCurve(
  mu: number,
  std: number,
  yCap: number,
  maxAbsA = 0.995,
): [number, number][] {
  const grid: number[] = []
  const edgeInner = 0.92
  const edgeSteps = 32
  const midSteps = 140

  for (let i = 0; i < edgeSteps; i++) {
    const t = i / edgeSteps
    grid.push(-maxAbsA + t * (maxAbsA - edgeInner))
  }
  for (let i = 0; i <= midSteps; i++) {
    const t = i / midSteps
    grid.push(-edgeInner + t * (2 * edgeInner))
  }
  for (let i = 1; i <= edgeSteps; i++) {
    const t = i / edgeSteps
    grid.push(edgeInner + t * (maxAbsA - edgeInner))
  }

  return grid.map((a) => [a, Math.min(squashedPdf(a, mu, std), yCap)])
}

/* -------------------------------------------------------------------------- */
/* 病态二次损失与观测归一化（ObsNormLab）                                         */
/* -------------------------------------------------------------------------- */

export const RAW_STD_ANGLE = 1
export const RAW_STD_VELOCITY = 20
export const INIT_WEIGHT_ERROR: readonly [number, number] = [-1.8, 0.9]
export const MAX_GD_STEPS = 80
export const TARGET_LOSS = 1e-3
export const DIVERGE_RADIUS = 50
export const DIVERGE_LOSS = 1e5

export interface QuadraticPoint {
  step: number
  w1: number
  w2: number
  loss: number
}

export interface QuadraticRun {
  normalized: boolean
  lr: number
  sigma1: number
  sigma2: number
  conditionNumber: number
  maxStableLr: number
  points: QuadraticPoint[]
  convergedStep: number | null
  diverged: boolean
  finalLoss: number
}

export function quadraticLoss(w1: number, w2: number, sigma1: number, sigma2: number): number {
  const l1 = sigma1 * sigma1
  const l2 = sigma2 * sigma2
  return 0.5 * (l1 * w1 * w1 + l2 * w2 * w2)
}

/**
 * 在 L(Δw₁, Δw₂) = 0.5 * (σ₁² Δw₁² + σ₂² Δw₂²) 上运行最多 maxSteps 步梯度下降。
 * 若单步越界发散，立即截断并标记 diverged = true，保证不产生 NaN 或 Infinity。
 */
export function runQuadraticGD(
  lr: number,
  normalized: boolean,
  maxSteps = MAX_GD_STEPS,
  init: readonly [number, number] = INIT_WEIGHT_ERROR,
): QuadraticRun {
  const safeLr = Number.isFinite(lr) && lr > 0 ? lr : 1e-4
  const sigma1 = 1
  const sigma2 = normalized ? 1 : RAW_STD_VELOCITY / RAW_STD_ANGLE
  const l1 = sigma1 * sigma1
  const l2 = sigma2 * sigma2
  const conditionNumber = Math.max(l1, l2) / Math.min(l1, l2)
  const maxStableLr = 2 / Math.max(l1, l2)

  let w1 = init[0]
  let w2 = init[1]
  const initLoss = quadraticLoss(w1, w2, sigma1, sigma2)
  const points: QuadraticPoint[] = [{ step: 0, w1, w2, loss: initLoss }]

  let convergedStep: number | null = initLoss <= TARGET_LOSS ? 0 : null
  let diverged = false
  let finalLoss = initLoss

  for (let step = 1; step <= maxSteps; step++) {
    const g1 = l1 * w1
    const g2 = l2 * w2
    const nw1 = w1 - safeLr * g1
    const nw2 = w2 - safeLr * g2
    const nLoss = quadraticLoss(nw1, nw2, sigma1, sigma2)
    const radius = Math.hypot(nw1, nw2)

    if (
      !Number.isFinite(nw1) ||
      !Number.isFinite(nw2) ||
      !Number.isFinite(nLoss) ||
      radius > DIVERGE_RADIUS ||
      nLoss > DIVERGE_LOSS
    ) {
      diverged = true
      const dir1 = nw1 - w1
      const dir2 = nw2 - w2
      const norm = Math.hypot(dir1, dir2)
      if (Number.isFinite(norm) && norm > 1e-12) {
        const scale = Math.min(3.5, norm) / norm
        points.push({
          step,
          w1: w1 + dir1 * scale,
          w2: w2 + dir2 * scale,
          loss: DIVERGE_LOSS,
        })
      }
      finalLoss = DIVERGE_LOSS
      break
    }

    w1 = nw1
    w2 = nw2
    finalLoss = nLoss
    points.push({ step, w1, w2, loss: nLoss })
    if (convergedStep === null && nLoss <= TARGET_LOSS) {
      convergedStep = step
    }
  }

  return {
    normalized,
    lr: safeLr,
    sigma1,
    sigma2,
    conditionNumber,
    maxStableLr,
    points,
    convergedStep,
    diverged,
    finalLoss,
  }
}

export interface ContourEllipse {
  level: number
  rx: number
  ry: number
}

/** 返回损失函数等高线椭圆半轴 (rx, ry)。 */
export function quadraticContours(normalized: boolean): ContourEllipse[] {
  const sigma1 = 1
  const sigma2 = normalized ? 1 : RAW_STD_VELOCITY / RAW_STD_ANGLE
  const l1 = sigma1 * sigma1
  const l2 = sigma2 * sigma2
  const levels = normalized
    ? [0.08, 0.32, 0.72, 1.28, 2.0, 2.88]
    : [0.5, 2, 8, 32, 128, 320, 720]
  return levels.map((level) => ({
    level,
    rx: Math.sqrt((2 * level) / l1),
    ry: Math.sqrt((2 * level) / l2),
  }))
}
