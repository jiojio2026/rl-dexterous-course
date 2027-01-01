/** 通用数值与确定性随机工具（不依赖 React / DOM）。 */

export function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo
  return Math.min(hi, Math.max(lo, v))
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function linspace(a: number, b: number, n: number): number[] {
  if (n <= 1) return [a]
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    out.push(a + ((b - a) * i) / (n - 1))
  }
  return out
}

export function logspace(a: number, b: number, n: number): number[] {
  const la = Math.log10(Math.max(a, 1e-12))
  const lb = Math.log10(Math.max(b, 1e-12))
  return linspace(la, lb, n).map((x) => 10 ** x)
}

/** 确定性 32 位伪随机数生成器，返回 [0, 1) 均匀随机数。 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Box-Muller 标准正态采样 N(0, 1)。 */
export function randn(rng: () => number): number {
  const u1 = Math.max(1e-12, rng())
  const u2 = rng()
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
}

/** 并列最大值时均匀随机打破平局。 */
export function argmaxRandTie(arr: ArrayLike<number>, rng: () => number): number {
  let best = -Infinity
  let count = 0
  let chosen = 0
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i]
    if (v > best + 1e-12) {
      best = v
      count = 1
      chosen = i
    } else if (Math.abs(v - best) <= 1e-12) {
      count++
      if (rng() < 1 / count) chosen = i
    }
  }
  return chosen
}

export function softmax(logits: readonly number[]): number[] {
  if (logits.length === 0) return []
  let m = -Infinity
  for (const x of logits) if (x > m) m = x
  const exps = logits.map((x) => Math.exp(clamp(x - m, -50, 50)))
  const s = exps.reduce((a, b) => a + b, 0)
  return s > 0 ? exps.map((e) => e / s) : logits.map(() => 1 / logits.length)
}

export function sum(arr: ArrayLike<number>): number {
  let s = 0
  for (let i = 0; i < arr.length; i++) s += arr[i]
  return s
}

export function mean(arr: ArrayLike<number>): number {
  return arr.length === 0 ? 0 : sum(arr) / arr.length
}

export function std(arr: ArrayLike<number>): number {
  if (arr.length === 0) return 0
  const m = mean(arr)
  let acc = 0
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m
    acc += d * d
  }
  return Math.sqrt(acc / arr.length)
}

export function movingAverage(arr: ArrayLike<number>, window: number): number[] {
  const w = Math.max(1, Math.floor(window))
  const out: number[] = []
  let running = 0
  for (let i = 0; i < arr.length; i++) {
    running += arr[i]
    if (i >= w) running -= arr[i - w]
    out.push(running / Math.min(i + 1, w))
  }
  return out
}
