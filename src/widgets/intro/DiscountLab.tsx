import * as React from "react"
import {
  ControlField,
  Lab,
  LabControls,
  LabNote,
  LabReadouts,
  LabStage,
  Plot,
  Readout,
  Segmented,
  SliderField,
  Tex,
  fixed,
  percent,
  trace,
} from "@/lab"

export type DiscountPreset = "goal" | "near-vs-far" | "continuing"

/** 预设 1：前 9 步每步 -1，第 10 步（k = 9）终点 +10，共 10 步。 */
export const PRESET_GOAL_REWARDS: readonly number[] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, 10]

/** 预设 2A：第 3 步（k = 2）获得 +1。 */
export const PRESET_NEAR_REWARDS: readonly number[] = Array.from({ length: 30 }, (_, k) => (k === 2 ? 1 : 0))

/** 预设 2B：第 30 步（k = 29）获得 +10。 */
export const PRESET_FAR_REWARDS: readonly number[] = Array.from({ length: 30 }, (_, k) => (k === 29 ? 10 : 0))

/** 预设 3：持续任务，每步 +1（展示前 40 步）。 */
export const PRESET_CONTINUING_STEPS = 40
export const PRESET_CONTINUING_REWARDS: readonly number[] = Array.from(
  { length: PRESET_CONTINUING_STEPS },
  () => 1,
)

/** 预设 2 理论分界点：γ^2 · 1 = γ^29 · 10 => γ^27 = 0.1 => γ ≈ 0.918257。 */
export const NEAR_VS_FAR_CROSSOVER = Math.pow(0.1, 1 / 27)

/** 倒推递推 G_t = r_t + γ G_{t+1}，返回所有时刻的折扣回报数组。 */
export function computeReturnsBackward(rewards: readonly number[], gamma: number): number[] {
  const n = rewards.length
  const g = new Array<number>(n).fill(0)
  let running = 0
  for (let t = n - 1; t >= 0; t--) {
    running = rewards[t] + gamma * running
    g[t] = running
  }
  return g
}

/** 计算每步的折现贡献 γ^k · r_k。 */
export function discountedContributions(rewards: readonly number[], gamma: number): number[] {
  const out = new Array<number>(rewards.length)
  let weight = 1
  for (let k = 0; k < rewards.length; k++) {
    out[k] = weight * rewards[k]
    weight *= gamma
  }
  return out
}

/** 有效视野 1 / (1 - γ)，对 γ >= 1 做了安全保护。 */
export function effectiveHorizon(gamma: number): number {
  const denom = Math.max(1 - gamma, 1e-6)
  return 1 / denom
}

export function DiscountLab() {
  const [preset, setPreset] = React.useState<DiscountPreset>("near-vs-far")
  const [gamma, setGamma] = React.useState<number>(0.9)

  const horizon = effectiveHorizon(gamma)

  // 预设 1 数据
  const goalContribs = React.useMemo(
    () => discountedContributions(PRESET_GOAL_REWARDS, gamma),
    [gamma],
  )
  const goalReturns = React.useMemo(
    () => computeReturnsBackward(PRESET_GOAL_REWARDS, gamma),
    [gamma],
  )
  const goalG0 = goalReturns[0]
  const goalTerminalContrib = goalContribs[9]

  // 预设 2 数据
  const nearG0 = gamma * gamma * 1
  const farG0 = Math.pow(gamma, 29) * 10
  const preferFar = farG0 > nearG0 + 1e-9
  const bothZero = gamma === 0

  // 预设 3 数据
  const contContribs = React.useMemo(
    () => discountedContributions(PRESET_CONTINUING_REWARDS, gamma),
    [gamma],
  )
  const contPartialCurve = React.useMemo(() => {
    const pts: [number, number][] = []
    let acc = 0
    for (let k = 0; k < contContribs.length; k++) {
      acc += contContribs[k]
      pts.push([k, acc])
    }
    return pts
  }, [contContribs])
  const contPartialSum = contPartialCurve[contPartialCurve.length - 1][1]
  const contInfiniteSum = horizon
  const contCoverage = contInfiniteSum > 0 ? contPartialSum / contInfiniteSum : 0

  const handleReset = () => {
    setPreset("near-vs-far")
    setGamma(0.9)
  }

  let noteTone: "neutral" | "good" | "warn" = "neutral"
  let noteText = ""

  if (preset === "goal") {
    if (goalG0 < 0) {
      noteTone = "warn"
      noteText = `当前 γ = ${fixed(gamma, 3)}（有效视野 ${fixed(horizon, 1)} 步）：第 10 步的 +10 折现后只剩 +${fixed(goalTerminalContrib, 2)}，抵不过前 9 步的每步 -1，导致总回报 G₀ = ${fixed(goalG0, 2)} 为负。把 γ 提高到 0.98 以上试试。`
    } else {
      noteTone = "good"
      noteText = `当前 γ = ${fixed(gamma, 3)}（有效视野 ${fixed(horizon, 1)} 步）：终点 +10 折现后仍保留 +${fixed(goalTerminalContrib, 2)}，覆盖了路上的时间惩罚，总回报 G₀ = +${fixed(goalG0, 2)}。`
    }
  } else if (preset === "near-vs-far") {
    if (bothZero) {
      noteTone = "warn"
      noteText = `γ = 0 时智能体完全短视，只看第 1 步（k = 0）的即时奖励。第 3 步的 +1 和第 30 步的 +10 折现后都是 0，两者无法区分。`
    } else if (preferFar) {
      noteTone = "good"
      noteText = `当前 γ = ${fixed(gamma, 3)} 高于理论分界点 0.918，偏好「远处 +10」：远处方案 G₀ = ${fixed(farG0, 3)} 大于近处方案 G₀ = ${fixed(nearG0, 3)}。更长的有效视野（${fixed(horizon, 1)} 步）让智能体愿意多等 27 步换取大额回报。`
    } else {
      noteTone = "neutral"
      noteText = `当前 γ = ${fixed(gamma, 3)} 低于理论分界点 0.918，偏好「近处 +1」：近处方案 G₀ = ${fixed(nearG0, 3)} 高于远处方案 G₀ = ${fixed(farG0, 3)}。再等 27 步的折现因子 γ²⁷ = ${fixed(Math.pow(gamma, 27), 3)} 小于 0.1，把 +10 缩水到了 +1 以下。`
    }
  } else {
    noteTone = gamma >= 0.99 ? "warn" : "neutral"
    noteText = `每步恒定 +1 的持续任务中，无穷级数之和为 1 / (1 - γ) = ${fixed(contInfiniteSum, 1)}。当前前 40 步已累积 ${fixed(contPartialSum, 2)}（占无穷总和的 ${percent(contCoverage, 1)}）${gamma >= 0.99 ? "；γ 越接近 1，远期奖励权重越大，训练时的回报方差也会同步放大。" : "。"}`
  }

  const contPlotMaxY = Math.max(42, Math.min(contInfiniteSum * 1.12, 120))
  const showAsymptote = contInfiniteSum <= contPlotMaxY

  return (
    <Lab
      title="折扣回报与有效视野实验台"
      hint="切换三种奖励序列，拖动折扣因子 γ，观察每步折现贡献 γᵏrₖ 与总回报 G₀ 的变化。"
      onReset={handleReset}
    >
      <LabStage>
        {preset === "goal" && (
          <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
            <Plot
              height={215}
              x={{ min: -0.5, max: 9.5, label: "步数索引 k（第 k+1 步）" }}
              y={{ min: -1.4, max: 10.5, label: "单步折现贡献 γᵏrₖ" }}
              lines={[{ y: 0, color: trace.ref, dashed: false }]}
              series={[
                {
                  points: goalContribs.map((v, k) => [k, v] as [number, number]),
                  label: "每步折现贡献 γᵏrₖ",
                  color: trace.reward,
                  bars: true,
                },
              ]}
            />
            <Plot
              height={215}
              x={{ min: 0, max: 1, label: "折扣因子 γ" }}
              y={{ min: -9, max: 3, label: "总回报 G₀(γ)" }}
              lines={[
                { y: 0, color: trace.ref, dashed: true },
                { x: gamma, color: trace.policy, dashed: true, label: `γ=${fixed(gamma, 3)}` },
              ]}
              markers={[{ x: gamma, y: goalG0, label: `G₀=${fixed(goalG0, 2)}`, color: trace.value }]}
              series={[
                {
                  fn: (g) => computeReturnsBackward(PRESET_GOAL_REWARDS, g)[0],
                  label: "G₀(γ) 随 γ 变化",
                  color: trace.value,
                },
              ]}
            />
          </div>
        )}

        {preset === "near-vs-far" && (
          <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
            <Plot
              height={215}
              x={{ min: 0, max: 31, label: "步数索引 k（第 3 步 k=2 vs 第 30 步 k=29）" }}
              y={{ min: 0, max: 10.5, label: "折现贡献 γᵏrₖ" }}
              series={[
                {
                  points: [[2, nearG0]],
                  label: `近处 +1（第 3 步）= ${fixed(nearG0, 2)}`,
                  color: trace.reward,
                  bars: true,
                },
                {
                  points: [[29, farG0]],
                  label: `远处 +10（第 30 步）= ${fixed(farG0, 2)}`,
                  color: trace.value,
                  bars: true,
                },
              ]}
            />
            <Plot
              height={215}
              x={{ min: 0.75, max: 1.0, label: "折扣因子 γ（放大 0.75–1.0 区间）" }}
              y={{ min: 0, max: 10.5, label: "初始回报 G₀(γ)" }}
              lines={[
                { x: NEAR_VS_FAR_CROSSOVER, color: trace.ref, dashed: true, label: "γ≈0.918" },
                ...(gamma >= 0.75
                  ? [{ x: gamma, color: trace.policy, dashed: true }]
                  : []),
              ]}
              markers={[
                {
                  x: NEAR_VS_FAR_CROSSOVER,
                  y: NEAR_VS_FAR_CROSSOVER * NEAR_VS_FAR_CROSSOVER,
                  label: "交点",
                  color: trace.good,
                },
              ]}
              series={[
                {
                  fn: (g) => g * g,
                  label: "近处 +1：γ²",
                  color: trace.reward,
                },
                {
                  fn: (g) => 10 * Math.pow(g, 29),
                  label: "远处 +10：10γ²⁹",
                  color: trace.value,
                },
              ]}
            />
          </div>
        )}

        {preset === "continuing" && (
          <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
            <Plot
              height={215}
              x={{ min: -0.5, max: PRESET_CONTINUING_STEPS - 0.5, label: "步数索引 k（前 40 步）" }}
              y={{ min: 0, max: 1.1, label: "单步折现权重 γᵏ" }}
              series={[
                {
                  points: contContribs.map((v, k) => [k, v] as [number, number]),
                  label: "折现贡献 γᵏ · 1",
                  color: trace.reward,
                  bars: true,
                },
              ]}
            />
            <Plot
              height={215}
              x={{ min: 0, max: PRESET_CONTINUING_STEPS - 1, label: "已累加步数 k" }}
              y={{ min: 0, max: contPlotMaxY, label: "部分和 Σ γⁱ" }}
              lines={
                showAsymptote
                  ? [{ y: contInfiniteSum, color: trace.good, dashed: true, label: `1/(1-γ)=${fixed(contInfiniteSum, 1)}` }]
                  : []
              }
              series={[
                {
                  points: contPartialCurve,
                  label: "前 k+1 步部分和",
                  color: trace.value,
                  area: true,
                },
              ]}
            />
          </div>
        )}
      </LabStage>

      <LabControls columns={2}>
        <ControlField label="奖励序列预设">
          <Segmented
            ariaLabel="奖励序列预设"
            value={preset}
            onValueChange={setPreset}
            options={[
              { value: "goal", label: "每步 -1，第 10 步 +10" },
              { value: "near-vs-far", label: "近处 +1 vs 远处 +10" },
              { value: "continuing", label: "持续任务每步 +1" },
            ]}
          />
        </ControlField>

        <SliderField
          label={<>折扣因子 <Tex>{"\\gamma"}</Tex></>}
          value={gamma}
          onChange={setGamma}
          min={0}
          max={0.999}
          step={0.001}
          color={trace.policy}
        />
      </LabControls>

      <LabReadouts>
        {preset === "goal" && (
          <>
            <Readout
              label={<>总折扣回报 <Tex>{"G_0"}</Tex></>}
              value={goalG0 >= 0 ? `+${fixed(goalG0, 3)}` : fixed(goalG0, 3)}
              color={goalG0 >= 0 ? trace.good : trace.loss}
            />
            <Readout
              label="终点折现贡献 γ⁹·10"
              value={`+${fixed(goalTerminalContrib, 3)}`}
              color={trace.reward}
            />
            <Readout label="无折扣总和 (γ=1)" value="+1.000" color={trace.ref} />
            <Readout
              label={<>有效视野 <Tex>{"1/(1-\\gamma)"}</Tex></>}
              value={`${fixed(horizon, 1)} 步`}
              color={trace.policy}
            />
          </>
        )}

        {preset === "near-vs-far" && (
          <>
            <Readout
              label="近处 +1（第 3 步）G₀"
              value={fixed(nearG0, 3)}
              color={trace.reward}
            />
            <Readout
              label="远处 +10（第 30 步）G₀"
              value={fixed(farG0, 3)}
              color={trace.value}
            />
            <Readout
              label="当前更偏好"
              value={bothZero ? "无差别 (均为 0)" : preferFar ? "远处 +10" : "近处 +1"}
              color={bothZero ? trace.ref : preferFar ? trace.good : trace.reward}
              sub="分界点 γ ≈ 0.918"
            />
            <Readout
              label={<>有效视野 <Tex>{"1/(1-\\gamma)"}</Tex></>}
              value={`${fixed(horizon, 1)} 步`}
              color={trace.policy}
            />
          </>
        )}

        {preset === "continuing" && (
          <>
            <Readout
              label="前 40 步累计回报"
              value={fixed(contPartialSum, 2)}
              color={trace.value}
            />
            <Readout
              label={<>无穷级数 <Tex>{"1/(1-\\gamma)"}</Tex></>}
              value={fixed(contInfiniteSum, 1)}
              color={trace.good}
            />
            <Readout
              label="前 40 步占比"
              value={percent(contCoverage, 1)}
              color={trace.reward}
            />
            <Readout
              label={<>有效视野 <Tex>{"1/(1-\\gamma)"}</Tex></>}
              value={`${fixed(horizon, 1)} 步`}
              color={trace.policy}
            />
          </>
        )}
      </LabReadouts>

      <LabNote tone={noteTone}>{noteText}</LabNote>
    </Lab>
  )
}
