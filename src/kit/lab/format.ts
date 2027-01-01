/** 安全格式化工具：非有限数一律返回「—」，避免界面出现 NaN / Infinity。 */

export function fixed(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return "—"
  const rounded = Object.is(Math.round(v * 10 ** digits) / 10 ** digits, -0) ? 0 : v
  return rounded.toFixed(digits)
}

export function sig(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return "—"
  if (v === 0) return "0"
  return Number(v.toPrecision(digits)).toString()
}

export function percent(v: number, digits = 1): string {
  if (!Number.isFinite(v)) return "—"
  return `${fixed(v * 100, digits)}%`
}

export function int(v: number): string {
  if (!Number.isFinite(v)) return "—"
  return Math.round(v).toLocaleString("en-US")
}
