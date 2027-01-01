import * as React from "react"
import {
  Lab,
  LabControls,
  LabNote,
  LabReadouts,
  LabStage,
  Plot,
  Readout,
  SliderField,
  Tex,
  fixed,
  trace,
} from "@/lab"
import {
  GAE_DEMO_BASE_VALUES,
  GAE_DEMO_DONES,
  GAE_DEMO_ERROR_PATTERN,
  GAE_DEMO_REWARDS,
  computeGae,
  gaeWeights,
} from "./model"

export function GaeLab() {
  const [valueError, setValueError] = React.useState(0.6)
  const [gamma, setGamma] = React.useState(0.95)
  const [lambda, setLambda] = React.useState(0.95)

  const calc = React.useMemo(() => {
    const values = GAE_DEMO_BASE_VALUES.map(
      (v, i) => v + valueError * GAE_DEMO_ERROR_PATTERN[i],
    )
    const cur = computeGae(GAE_DEMO_REWARDS, values, GAE_DEMO_DONES, 0, gamma, lambda)
    const td1 = computeGae(GAE_DEMO_REWARDS, values, GAE_DEMO_DONES, 0, gamma, 0)
    const mc = computeGae(GAE_DEMO_REWARDS, values, GAE_DEMO_DONES, 0, gamma, 1)
    const weights = gaeWeights(GAE_DEMO_REWARDS.length, gamma, lambda)
    const contributions = weights.map((w, k) => w * cur.deltas[k])
    return { values, cur, td1, mc, weights, contributions }
  }, [valueError, gamma, lambda])

  const weightPoints = React.useMemo(
    () => calc.weights.map((w, k): [number, number] => [k, w]),
    [calc],
  )
  const contribPoints = React.useMemo(
    () => calc.contributions.map((c, k): [number, number] => [k, c]),
    [calc],
  )

  const maxAbsContrib = React.useMemo(() => {
    let m = 0.5
    for (const c of calc.contributions) {
      if (Math.abs(c) > m) m = Math.abs(c)
    }
    return m * 1.15
  }, [calc])

  const aCur = calc.cur.advantages[0]
  const aTd = calc.td1.advantages[0]
  const aMc = calc.mc.advantages[0]
  const tailWeight = calc.weights[calc.weights.length - 1]

  const tone =
    lambda === 0 && valueError >= 0.4
      ? "warn"
      : lambda === 1
        ? "neutral"
        : "good"

  const noteText =
    lambda === 0
      ? `λ = 0 时，GAE 退化为单步 TD 优势 δ₀ = ${fixed(aTd, 3)}，后续 7 步权重全部归零。它完全看不到第 7 步的 +1.5 延迟奖励，且直接承受 V(s₁) 的估值误差（试着拖动「价值估计误差」滑块）。`
      : lambda === 1
        ? `λ = 1 时，所有中间状态价值估计 V(s₁)…V(s₇) 在递推中完全抵消，A₀ 精确等于蒙特卡洛回报减基线 G₀ − V(s₀) = ${fixed(aMc, 3)}。无论怎么拖动「价值估计误差」，MC 优势都纹丝不动，但在长随机轨迹上会引入高方差。`
        : `当前 λ = ${fixed(lambda, 2)}，末步 TD 残差权重为 (γλ)⁷ = ${fixed(tailWeight, 3)}。A₀^GAE = ${fixed(aCur, 3)} 介于单步 TD（${fixed(aTd, 3)}）与蒙特卡洛（${fixed(aMc, 3)}）之间，用指数衰减压低远期噪声，同时大幅削弱单步估值误差。`

  return (
    <Lab
      title="GAE 权重衰减与偏差—方差插值（8 步固定轨迹）"
      hint="轨迹在第 7 步获得 +1.5 末步奖励。调节价值估计误差、γ 与 λ，对比单步 TD、GAE 与 MC 优势。"
      onReset={() => {
        setValueError(0.6)
        setGamma(0.95)
        setLambda(0.95)
      }}
    >
      <LabStage>
        <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
          <Plot
            height={210}
            x={{ min: -0.6, max: 7.6, label: "步偏移 k" }}
            y={{ min: 0, max: 1.05, label: "TD 残差权重 (γλ)^k" }}
            series={[
              { points: weightPoints, label: "权重 (γλ)^k", color: trace.policy, bars: true },
            ]}
          />
          <Plot
            height={210}
            x={{ min: -0.6, max: 7.6, label: "步偏移 k" }}
            y={{ min: -maxAbsContrib, max: maxAbsContrib, label: "加权贡献 (γλ)^k · δ_k" }}
            series={[
              { points: contribPoints, label: "各步贡献 (γλ)^k δ_k", color: trace.value, bars: true },
            ]}
            lines={[{ y: 0, color: trace.ref }]}
          />
        </div>
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label="价值估计误差幅度"
          value={valueError}
          onChange={setValueError}
          min={0}
          max={2}
          step={0.05}
          color={trace.loss}
        />
        <SliderField
          label={<>折扣因子 <Tex>{"\\gamma"}</Tex></>}
          value={gamma}
          onChange={setGamma}
          min={0.5}
          max={0.99}
          step={0.01}
          color={trace.value}
        />
        <SliderField
          label={<>GAE 系数 <Tex>{"\\lambda"}</Tex></>}
          value={lambda}
          onChange={setLambda}
          min={0}
          max={1}
          step={0.05}
          color={trace.policy}
        />
      </LabControls>

      <LabReadouts>
        <Readout label={<>当前 <Tex>{"A_0^{\\text{GAE}}"}</Tex></>} value={fixed(aCur, 3)} color={trace.policy} />
        <Readout label={<><Tex>{"\\lambda = 0"}</Tex>（1 步 TD）</>} value={fixed(aTd, 3)} color={trace.loss} />
        <Readout label={<><Tex>{"\\lambda = 1"}</Tex>（MC 回报减 V）</>} value={fixed(aMc, 3)} color={trace.good} />
        <Readout label={<>末步权重 <Tex>{"(\\gamma\\lambda)^7"}</Tex></>} value={fixed(tailWeight, 3)} color={trace.value} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
