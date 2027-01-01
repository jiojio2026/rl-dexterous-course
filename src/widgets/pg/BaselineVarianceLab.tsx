import * as React from "react"
import {
  Button,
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
  useSeed,
} from "@/lab"
import { baselineVarianceCurve, evaluateBaseline, sampleBaselineData } from "./model"

const SAMPLE_COUNT = 2000
const B_MIN = -4
const B_MAX = 16

export function BaselineVarianceLab() {
  const [baseline, setBaseline] = React.useState(0)
  const [seed, reseed] = useSeed(42)

  const samples = React.useMemo(
    () => sampleBaselineData(seed, SAMPLE_COUNT, 0.3, [10.0, 8.0], 1.0),
    [seed],
  )

  const curve = React.useMemo(
    () => baselineVarianceCurve(samples, B_MIN, B_MAX, 81),
    [samples],
  )

  const cur = React.useMemo(() => evaluateBaseline(samples, baseline), [samples, baseline])
  const atZero = React.useMemo(() => evaluateBaseline(samples, 0), [samples])

  const maxVar = React.useMemo(() => {
    let m = 1
    for (const [, v] of curve) if (v > m) m = v
    return m
  }, [curve])

  const reduction = atZero.gradVar / Math.max(cur.gradVar, 1e-6)
  const distFromOpt = Math.abs(baseline - samples.empiricalOptBaseline)

  const tone =
    distFromOpt <= 1.5
      ? "good"
      : cur.gradVar > atZero.gradVar * 0.6
        ? "warn"
        : "neutral"

  const noteText =
    distFromOpt <= 1.5
      ? `当前基线 b = ${fixed(baseline, 1)} 接近平均奖励 ${fixed(samples.meanReward, 2)}（理论最优基线约 ${fixed(samples.optimalBaseline, 1)}），梯度方差已降至 ${fixed(cur.gradVar, 2)}，比无基线（b = 0 时 ${fixed(atZero.gradVar, 2)}）缩小了 ${fixed(reduction, 1)} 倍，而经验梯度均值 ${fixed(cur.gradMean, 3)} 仍紧贴理论真值 ${fixed(samples.trueGrad, 2)}。`
      : baseline === 0
        ? `无基线（b = 0）时，两个动作的奖励都远大于 0，导致所有采样梯度幅值极大，方差高达 ${fixed(cur.gradVar, 2)}。向右把 b 拖到平均奖励 ${fixed(samples.meanReward, 2)} 附近，观察方差骤降而梯度均值几乎不动。`
        : `无论把 b 拖到哪里，梯度经验均值 ${fixed(cur.gradMean, 3)} 始终围绕理论真值 ${fixed(samples.trueGrad, 2)} 波动（无偏性），但 b 偏离平均奖励越远，梯度方差沿抛物线二次上升。`

  return (
    <Lab
      title="基线降方差与无偏性验证（2000 次蒙特卡洛采样）"
      hint="固定策略 π(a₁)=0.3, π(a₂)=0.7，两臂奖励均值分别为 10 与 8（含标准正态噪声）。拖动基线 b 观察梯度均值与方差。"
      onReset={() => setBaseline(0)}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <Plot
          height={230}
          x={{ min: B_MIN, max: B_MAX, label: "基线 b" }}
          y={{ min: 0, max: maxVar * 1.08, label: "梯度估计方差 Var(g)" }}
          series={[
            { points: curve, label: "经验梯度方差 Var(g)", color: trace.loss, area: true },
          ]}
          lines={[
            { x: samples.meanReward, label: `平均奖励 ${fixed(samples.meanReward, 2)}`, color: trace.good },
          ]}
          markers={[
            { x: baseline, y: cur.gradVar, label: `b=${fixed(baseline, 1)}`, color: trace.value },
          ]}
        />
      </LabStage>

      <LabControls columns={1}>
        <SliderField
          label={<>基线 <Tex>{"b"}</Tex></>}
          value={baseline}
          onChange={setBaseline}
          min={B_MIN}
          max={B_MAX}
          step={0.2}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label="梯度经验均值"
          value={fixed(cur.gradMean, 3)}
          color={trace.value}
          sub={`理论真值 ${fixed(samples.trueGrad, 2)}`}
        />
        <Readout
          label="梯度经验方差"
          value={fixed(cur.gradVar, 2)}
          color={trace.loss}
          sub={`b = 0 时为 ${fixed(atZero.gradVar, 2)}`}
        />
        <Readout
          label="样本平均奖励"
          value={fixed(samples.meanReward, 2)}
          color={trace.good}
        />
        <Readout
          label="相对 b = 0 方差缩减"
          value={`${fixed(reduction, 1)}×`}
          color={reduction >= 5 ? trace.good : trace.ref}
        />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
