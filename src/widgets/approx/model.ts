/**
 * 第二阶段 · approx 章纯数学算法：
 * 1. 带岭正则项的 RBF 线性函数近似（高斯消元解正规方程）
 * 2. 1 -> H -> 1 多层感知机（tanh 隐藏层、线性输出、MSE、梯度裁剪与发散检测）
 * 3. 高自由度离散动作空间的指数爆炸与评估耗时计算
 */
import { clamp, linspace, mulberry32, randn } from "@/kit/lab/math"

/* -------------------------------------------------------------------------- */
/* 1. RBF 线性函数近似                                                         */
/* -------------------------------------------------------------------------- */

export function targetValueFn(s: number): number {
  return Math.sin(2 * Math.PI * s) + 0.4 * Math.cos(5 * Math.PI * s)
}

/** 列主元高斯消元求解 Ax = b，遇奇异主元时安全退化，保证不返回 NaN / Infinity。 */
export function solveLinearSystem(matrix: readonly (readonly number[])[], rhs: readonly number[]): number[] {
  const n = rhs.length
  if (n === 0) return []
  const a: number[][] = matrix.map((row) => row.slice())
  const b: number[] = rhs.slice()

  for (let col = 0; col < n; col++) {
    let pivotRow = col
    let maxAbs = Math.abs(a[col][col])
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(a[r][col])
      if (v > maxAbs) {
        maxAbs = v
        pivotRow = r
      }
    }
    if (pivotRow !== col) {
      const tmpRow = a[col]
      a[col] = a[pivotRow]
      a[pivotRow] = tmpRow
      const tmpB = b[col]
      b[col] = b[pivotRow]
      b[pivotRow] = tmpB
    }

    const pivot = a[col][col]
    if (!Number.isFinite(pivot) || Math.abs(pivot) < 1e-12) {
      a[col][col] = 1e-12
    }
    const safePivot = a[col][col]
    for (let r = col + 1; r < n; r++) {
      const factor = a[r][col] / safePivot
      if (!Number.isFinite(factor) || factor === 0) continue
      a[r][col] = 0
      for (let c = col + 1; c < n; c++) {
        a[r][c] -= factor * a[col][c]
      }
      b[r] -= factor * b[col]
    }
  }

  const x = new Array<number>(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let sum = b[r]
    for (let c = r + 1; c < n; c++) {
      sum -= a[r][c] * x[c]
    }
    const diag = a[r][r]
    const val = Math.abs(diag) < 1e-12 ? 0 : sum / diag
    x[r] = Number.isFinite(val) ? val : 0
  }
  return x
}

export interface RbfFitParams {
  k: number
  sigma: number
  n: number
  seed: number
  lambda?: number
  noiseStd?: number
}

export interface RbfFitResult {
  centers: number[]
  weights: number[]
  samples: [number, number][]
  truePoints: [number, number][]
  curvePoints: [number, number][]
  trainMse: number
  testMse: number
  predict: (s: number) => number
}

function rbfBasis(s: number, centers: readonly number[], invTwoSigma2: number, out: Float64Array): void {
  for (let k = 0; k < centers.length; k++) {
    const d = s - centers[k]
    out[k] = Math.exp(-d * d * invTwoSigma2)
  }
}

export function fitRbfModel(params: RbfFitParams): RbfFitResult {
  const k = clamp(Math.round(params.k), 1, 60)
  const sigma = clamp(params.sigma, 0.01, 2.0)
  const n = clamp(Math.round(params.n), 2, 500)
  const lambda = Math.max(1e-8, params.lambda ?? 1e-4)
  const noiseStd = params.noiseStd ?? 0.15

  const centers = k === 1 ? [0.5] : linspace(0, 1, k)
  const invTwoSigma2 = 1 / (2 * sigma * sigma)

  const rng = mulberry32(params.seed)
  const samples: [number, number][] = []
  for (let i = 0; i < n; i++) {
    const s = rng()
    const y = targetValueFn(s) + noiseStd * randn(rng)
    samples.push([s, y])
  }
  samples.sort((p, q) => p[0] - q[0])

  // 组装正规方程 (Phi^T Phi + lambda I) w = Phi^T y
  const ata: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0))
  const aty = new Array<number>(k).fill(0)
  const phi = new Float64Array(k)

  for (let i = 0; i < n; i++) {
    const [s, y] = samples[i]
    rbfBasis(s, centers, invTwoSigma2, phi)
    for (let r = 0; r < k; r++) {
      const pr = phi[r]
      aty[r] += pr * y
      const row = ata[r]
      for (let c = r; c < k; c++) {
        row[c] += pr * phi[c]
      }
    }
  }
  for (let r = 0; r < k; r++) {
    ata[r][r] += lambda
    for (let c = 0; c < r; c++) {
      ata[r][c] = ata[c][r]
    }
  }

  const weights = solveLinearSystem(ata, aty)

  const predict = (s: number): number => {
    let val = 0
    for (let j = 0; j < k; j++) {
      const d = s - centers[j]
      val += weights[j] * Math.exp(-d * d * invTwoSigma2)
    }
    return Number.isFinite(val) ? val : 0
  }

  let trainSq = 0
  for (let i = 0; i < n; i++) {
    const diff = predict(samples[i][0]) - samples[i][1]
    trainSq += diff * diff
  }
  const trainMse = trainSq / n

  const evalXs = linspace(0, 1, 200)
  let testSq = 0
  for (let i = 0; i < evalXs.length; i++) {
    const s = evalXs[i]
    const diff = predict(s) - targetValueFn(s)
    testSq += diff * diff
  }
  const testMse = testSq / evalXs.length

  const plotXs = linspace(0, 1, 121)
  const truePoints: [number, number][] = plotXs.map((s) => [s, targetValueFn(s)])
  const curvePoints: [number, number][] = plotXs.map((s) => [s, clamp(predict(s), -3, 3)])

  return {
    centers,
    weights,
    samples,
    truePoints,
    curvePoints,
    trainMse,
    testMse,
    predict,
  }
}

/* -------------------------------------------------------------------------- */
/* 2. 小型 MLP（1 -> H -> 1, tanh 隐藏层, 线性输出, MSE + 梯度裁剪）            */
/* -------------------------------------------------------------------------- */

export function mlpTargetFn(x: number): number {
  return Math.sin(Math.PI * x)
}

export interface MlpParams {
  hiddenSize: number
  lr: number
  seed: number
  maxSteps?: number
  snapshotInterval?: number
  sampleCount?: number
  noiseStd?: number
}

export interface MlpSnapshot {
  step: number
  trainLoss: number
  testMse: number
  predPoints: [number, number][]
  diverged: boolean
}

export interface MlpTrajectory {
  samples: [number, number][]
  truePoints: [number, number][]
  snapshots: MlpSnapshot[]
  lossCurve: [number, number][]
  diverged: boolean
  divergedStep: number | null
  snapshotInterval: number
  maxSteps: number
}

const MLP_GRAD_CLIP = 25.0
const MLP_DIVERGE_LOSS = 100.0
const MLP_GRID_COUNT = 65

export function trainMlpTrajectory(params: MlpParams): MlpTrajectory {
  const H = clamp(Math.round(params.hiddenSize), 1, 64)
  const lr = clamp(params.lr, 1e-5, 10)
  const maxSteps = Math.max(50, Math.round(params.maxSteps ?? 3000))
  const snapshotInterval = Math.max(10, Math.round(params.snapshotInterval ?? 50))
  const N = clamp(Math.round(params.sampleCount ?? 24), 8, 100)
  const noiseStd = params.noiseStd ?? 0.12

  const rng = mulberry32(params.seed)
  const xs = new Float64Array(N)
  const ys = new Float64Array(N)
  const samples: [number, number][] = []
  const baseXs = linspace(-0.94, 0.94, N)
  for (let i = 0; i < N; i++) {
    const jitter = (rng() - 0.5) * (1.4 / N)
    const x = clamp(baseXs[i] + jitter, -0.98, 0.98)
    const y = mlpTargetFn(x) + noiseStd * randn(rng)
    xs[i] = x
    ys[i] = y
    samples.push([x, y])
  }

  const gridX = linspace(-1, 1, MLP_GRID_COUNT)
  const gridTrue = new Float64Array(MLP_GRID_COUNT)
  const truePoints: [number, number][] = new Array(MLP_GRID_COUNT)
  for (let m = 0; m < MLP_GRID_COUNT; m++) {
    const tv = mlpTargetFn(gridX[m])
    gridTrue[m] = tv
    truePoints[m] = [gridX[m], tv]
  }

  // 参数初始化（tanh 适合让第一层权重与偏置覆盖 [-1, 1] 区间）
  const w1 = new Float64Array(H)
  const b1 = new Float64Array(H)
  const w2 = new Float64Array(H)
  let b2 = 0
  const invSqrtH = 1 / Math.sqrt(H)
  for (let j = 0; j < H; j++) {
    w1[j] = randn(rng) * 1.6
    b1[j] = (rng() * 2 - 1) * 1.1
    w2[j] = randn(rng) * invSqrtH
  }

  const hiddenAct = new Float64Array(N * H)
  const predTrain = new Float64Array(N)
  const dw1 = new Float64Array(H)
  const db1 = new Float64Array(H)
  const dw2 = new Float64Array(H)

  const evalGrid = (): { predPoints: [number, number][]; testMse: number } => {
    const pts: [number, number][] = new Array(MLP_GRID_COUNT)
    let sq = 0
    for (let m = 0; m < MLP_GRID_COUNT; m++) {
      const x = gridX[m]
      let yhat = b2
      for (let j = 0; j < H; j++) {
        yhat += w2[j] * Math.tanh(w1[j] * x + b1[j])
      }
      const safeY = Number.isFinite(yhat) ? yhat : 0
      const diff = safeY - gridTrue[m]
      sq += diff * diff
      pts[m] = [x, clamp(safeY, -3, 3)]
    }
    return {
      predPoints: pts,
      testMse: Math.min(MLP_DIVERGE_LOSS, sq / MLP_GRID_COUNT),
    }
  }

  const snapshots: MlpSnapshot[] = []
  const lossCurve: [number, number][] = []
  let diverged = false
  let divergedStep: number | null = null
  let lastGoodSnapshot: MlpSnapshot | null = null
  const scale = 2 / N

  for (let step = 0; step <= maxSteps; step++) {
    // 前向传播
    let lossSum = 0
    for (let i = 0; i < N; i++) {
      const x = xs[i]
      let yhat = b2
      const rowOff = i * H
      for (let j = 0; j < H; j++) {
        const h = Math.tanh(w1[j] * x + b1[j])
        hiddenAct[rowOff + j] = h
        yhat += w2[j] * h
      }
      predTrain[i] = yhat
      const err = yhat - ys[i]
      lossSum += err * err
    }
    const trainLoss = lossSum / N

    if (!Number.isFinite(trainLoss) || trainLoss > MLP_DIVERGE_LOSS) {
      diverged = true
      divergedStep = step
      lossCurve.push([step, MLP_DIVERGE_LOSS])
      break
    }

    if (step % 25 === 0) {
      lossCurve.push([step, clamp(trainLoss, 1e-4, MLP_DIVERGE_LOSS)])
    }

    if (step % snapshotInterval === 0) {
      const { predPoints, testMse } = evalGrid()
      const snap: MlpSnapshot = {
        step,
        trainLoss,
        testMse,
        predPoints,
        diverged: false,
      }
      snapshots.push(snap)
      lastGoodSnapshot = snap
    }

    if (step === maxSteps) break

    // 反向传播
    dw1.fill(0)
    db1.fill(0)
    dw2.fill(0)
    let db2 = 0

    for (let i = 0; i < N; i++) {
      const x = xs[i]
      const dOut = scale * (predTrain[i] - ys[i])
      db2 += dOut
      const rowOff = i * H
      for (let j = 0; j < H; j++) {
        const hj = hiddenAct[rowOff + j]
        dw2[j] += dOut * hj
        const dz = dOut * w2[j] * (1 - hj * hj)
        dw1[j] += dz * x
        db1[j] += dz
      }
    }

    // 全局梯度裁剪，防止单步溢出为 Infinity / NaN
    let normSq = db2 * db2
    for (let j = 0; j < H; j++) {
      normSq += dw1[j] * dw1[j] + db1[j] * db1[j] + dw2[j] * dw2[j]
    }
    const norm = Math.sqrt(normSq)
    const clipScale = norm > MLP_GRAD_CLIP && Number.isFinite(norm) ? MLP_GRAD_CLIP / norm : 1

    const effLr = lr * clipScale
    b2 -= effLr * db2
    for (let j = 0; j < H; j++) {
      w1[j] -= effLr * dw1[j]
      b1[j] -= effLr * db1[j]
      w2[j] -= effLr * dw2[j]
    }
  }

  // 若提前发散，补齐剩余步数的安全快照，保证滑块 O(1) 查表不越界
  const expectedCount = Math.floor(maxSteps / snapshotInterval) + 1
  if (snapshots.length < expectedCount) {
    const fallbackPts =
      lastGoodSnapshot?.predPoints ?? gridX.map((x) => [x, 0] as [number, number])
    const fallbackTestMse = lastGoodSnapshot?.testMse ?? MLP_DIVERGE_LOSS
    for (let idx = snapshots.length; idx < expectedCount; idx++) {
      snapshots.push({
        step: idx * snapshotInterval,
        trainLoss: MLP_DIVERGE_LOSS,
        testMse: fallbackTestMse,
        predPoints: fallbackPts,
        diverged: true,
      })
    }
  }

  return {
    samples,
    truePoints,
    snapshots,
    lossCurve,
    diverged,
    divergedStep,
    snapshotInterval,
    maxSteps,
  }
}

export function lookupMlpSnapshot(traj: MlpTrajectory, step: number): MlpSnapshot {
  const idx = clamp(Math.round(step / traj.snapshotInterval), 0, traj.snapshots.length - 1)
  return traj.snapshots[idx]
}

/* -------------------------------------------------------------------------- */
/* 3. 离散动作组合爆炸计算                                                     */
/* -------------------------------------------------------------------------- */

const SUPERSCRIPTS: Record<string, string> = {
  "0": "⁰",
  "1": "¹",
  "2": "²",
  "3": "³",
  "4": "⁴",
  "5": "⁵",
  "6": "⁶",
  "7": "⁷",
  "8": "⁸",
  "9": "⁹",
  "-": "⁻",
}

export function toSuperscript(n: number): string {
  return String(Math.round(n))
    .split("")
    .map((ch) => SUPERSCRIPTS[ch] ?? ch)
    .join("")
}

export function formatSciCount(value: number): string {
  if (!Number.isFinite(value) || value < 0) return "—"
  if (value < 1e5) {
    return Math.round(value).toLocaleString("en-US")
  }
  const exp = Math.floor(Math.log10(value))
  const mantissa = value / 10 ** exp
  return `${mantissa.toFixed(2)} × 10${toSuperscript(exp)}`
}

export function formatDurationZh(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—"
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(1)} 微秒`
  if (seconds < 1) return `${(seconds * 1e3).toFixed(2)} 毫秒`
  if (seconds < 60) return `${seconds.toFixed(2)} 秒`
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} 分钟`
  if (seconds < 86400) return `${(seconds / 3600).toFixed(1)} 小时`
  const days = seconds / 86400
  if (days < 365.25) return `${days.toFixed(1)} 天`
  const years = days / 365.25
  if (years < 1e4) return `${years.toFixed(1)} 年`
  const exp = Math.floor(Math.log10(years))
  const mantissa = years / 10 ** exp
  return `${mantissa.toFixed(2)} × 10${toSuperscript(exp)} 年`
}

export const SHADOW_HAND_DOF = 24
export const SHADOW_HAND_BINS = 3
export const SHADOW_HAND_ACTIONS = SHADOW_HAND_BINS ** SHADOW_HAND_DOF
export const Q_EVALS_PER_SEC = 1e6

export interface ActionExplosionResult {
  joints: number
  bins: number
  actionCount: number
  evalSeconds: number
  shadowActions: number
  shadowEvalSeconds: number
  curve: [number, number][]
  refCurve: [number, number][]
}

export function computeActionExplosion(joints: number, bins: number): ActionExplosionResult {
  const d = clamp(Math.round(joints), 1, 24)
  const b = clamp(Math.round(bins), 2, 11)
  const actionCount = b ** d
  const evalSeconds = actionCount / Q_EVALS_PER_SEC

  const curve: [number, number][] = []
  const refCurve: [number, number][] = []
  for (let i = 1; i <= 24; i++) {
    curve.push([i, b ** i])
    refCurve.push([i, SHADOW_HAND_BINS ** i])
  }

  return {
    joints: d,
    bins: b,
    actionCount,
    evalSeconds,
    shadowActions: SHADOW_HAND_ACTIONS,
    shadowEvalSeconds: SHADOW_HAND_ACTIONS / Q_EVALS_PER_SEC,
    curve,
    refCurve,
  }
}
