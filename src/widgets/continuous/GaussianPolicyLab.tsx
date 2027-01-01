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
  SwitchField,
  Tex,
  fixed,
  percent,
  trace,
} from "@/lab"
import {
  JOINT_MAX,
  JOINT_MIN,
  expectedSquashedAction,
  gaussianEntropy,
  mapActionToJoint,
  normalPdf,
  outOfBoundsProbability,
  sampleGaussianCurve,
  sampleSquashedCurve,
  saturationProbability,
} from "./model"

const DEFAULT_MU = 0.5
const DEFAULT_LOG_STD = -0.3
const PEAK_CAP = 3.8

export function GaussianPolicyLab() {
  const [mu, setMu] = React.useState(DEFAULT_MU)
  const [logStd, setLogStd] = React.useState(DEFAULT_LOG_STD)
  const [squashed, setSquashed] = React.useState(true)

  const std = Math.exp(logStd)
  const entropy = gaussianEntropy(logStd)
  const satProb = saturationProbability(mu, std)
  const oobProb = outOfBoundsProbability(mu, std, 1)

  const actionMean = React.useMemo(
    () => (squashed ? expectedSquashedAction(mu, std) : mu),
    [mu, std, squashed],
  )
  const jointMean = mapActionToJoint(actionMean)

  const { fullGaussian, zoomGaussian, squashedPoints, yMaxFull, yMaxZoom } = React.useMemo(() => {
    const fullG = sampleGaussianCurve(mu, std, -4, 4, 200)
    const zoomG = sampleGaussianCurve(mu, std, -1, 1, 160)
    const sqPts = sampleSquashedCurve(mu, std, PEAK_CAP, 0.995)

    const peakG = normalPdf(mu, mu, std)
    const peakSq = sqPts.reduce((m, [, y]) => Math.max(m, y), 0)

    const fullTop = squashed ? Math.max(peakG, peakSq) : peakG
    const zoomTop = squashed ? Math.max(peakSq, zoomG.reduce((m, [, y]) => Math.max(m, y), 0)) : Math.max(peakG, 0.6)

    return {
      fullGaussian: fullG,
      zoomGaussian: zoomG,
      squashedPoints: sqPts,
      yMaxFull: Math.min(PEAK_CAP, Math.max(1.0, Math.ceil(fullTop * 1.15 * 5) / 5)),
      yMaxZoom: Math.min(PEAK_CAP, Math.max(1.0, Math.ceil(zoomTop * 1.15 * 5) / 5)),
    }
  }, [mu, std, squashed])

  const tone = squashed
    ? satProb > 0.4
      ? "warn"
      : satProb <= 0.08
        ? "good"
        : "neutral"
    : oobProb > 0.1
      ? "warn"
      : "neutral"

  const noteText = squashed
    ? satProb > 0.4
      ? `饱和比例达到 ${percent(satProb, 1)}（超过 40%）：大量动作挤在 ±1 边界附近（对应关节限位 ${fixed(JOINT_MIN, 1)} / ${fixed(JOINT_MAX, 1)} rad）。此处 tanh'(u) = 1 − a² 接近 0，策略梯度几乎消失，训练会明显变慢。`
      : satProb <= 0.08
        ? `动作概率集中在安全活动区内，饱和比例仅 ${percent(satProb, 1)}，映射后手指关节均值 ${fixed(jointMean, 2)} rad，梯度传导顺畅。`
        : `经 tanh 压缩后，原本落在 [-1, 1] 之外的尾部概率全部折回边界附近；当前 E[a] = ${fixed(actionMean, 2)}（映射关节角 ${fixed(jointMean, 2)} rad），饱和比例 ${percent(satProb, 1)}。`
    : oobProb > 0.1
      ? `关闭 tanh 压缩后，有 ${percent(oobProb, 1)} 的采样动作落在 [-1, 1] 之外。若直接硬裁剪到关节限位 [${fixed(JOINT_MIN, 1)}, ${fixed(JOINT_MAX, 1)}] rad，策略计算的对数概率会与实际执行动作失配。`
      : `当前方差较小且均值居中，未压缩高斯仅有 ${percent(oobProb, 1)} 的尾部越过 ±1；试着增大 |μ| 或 log σ，观察越界质量如何迅速上升。`

  return (
    <Lab
      title="高斯策略与 tanh 有界压缩实验台"
      hint="拖动均值 μ 与对数标准差 log σ，开关 tanh 压缩，观察概率密度如何被压进合法区间并影响饱和率。"
      onReset={() => {
        setMu(DEFAULT_MU)
        setLogStd(DEFAULT_LOG_STD)
        setSquashed(true)
      }}
    >
      <LabStage>
        <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
          <Plot
            height={220}
            x={{ min: -4, max: 4, label: "原始动作 u / 压缩动作 a" }}
            y={{ min: 0, max: yMaxFull, label: "概率密度" }}
            ariaLabel="原始高斯分布与 tanh 压缩分布全局对比"
            lines={[
              { x: -1, label: "-1", color: trace.loss, dashed: true },
              { x: 1, label: "+1", color: trace.loss, dashed: true },
            ]}
            series={
              squashed
                ? [
                    { points: fullGaussian, label: "压缩前 N(u | μ, σ²)", color: trace.ref, dashed: true },
                    { points: squashedPoints, label: "压缩后 p(a)", color: trace.policy, area: true },
                  ]
                : [{ points: fullGaussian, label: "未压缩 N(u | μ, σ²)", color: trace.policy, area: true }]
            }
          />

          <Plot
            height={220}
            x={{ min: -1, max: 1, label: "合法区间 [-1, 1]（对应 -0.3 至 1.6 rad）" }}
            y={{ min: 0, max: yMaxZoom, label: "局部密度（峰顶限幅）" }}
            ariaLabel="合法动作区间内概率密度放大图"
            bands={
              squashed
                ? [
                    { x0: -1, x1: -0.95, color: trace.loss },
                    { x0: 0.95, x1: 1, color: trace.loss },
                  ]
                : []
            }
            lines={
              squashed
                ? [{ x: actionMean, label: `E[a]=${fixed(actionMean, 2)}`, color: trace.good, dashed: true }]
                : mu >= -1 && mu <= 1
                  ? [{ x: mu, label: `μ=${fixed(mu, 2)}`, color: trace.good, dashed: true }]
                  : []
            }
            series={
              squashed
                ? [
                    { points: zoomGaussian, label: "未压缩参考", color: trace.ref, dashed: true },
                    { points: squashedPoints, label: "压缩后 p(a)", color: trace.policy, area: true },
                  ]
                : [{ points: zoomGaussian, label: "区间内 N(u)", color: trace.policy, area: true }]
            }
          />
        </div>
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label={
            <>
              均值 <Tex>{"\\mu"}</Tex>
            </>
          }
          value={mu}
          onChange={setMu}
          min={-3}
          max={3}
          step={0.1}
          color={trace.policy}
        />

        <SliderField
          label={
            <>
              对数标准差 <Tex>{"\\log\\sigma"}</Tex>
            </>
          }
          value={logStd}
          onChange={setLogStd}
          min={-2}
          max={1}
          step={0.1}
          color={trace.second}
        />

        <SwitchField
          label="启用 tanh 有界压缩"
          hint="开启后通过 a = tanh(u) 将输出压回 (-1, 1)"
          checked={squashed}
          onChange={setSquashed}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label={
            <>
              标准差 <Tex>{"\\sigma"}</Tex>
            </>
          }
          value={fixed(std, 3)}
          color={trace.second}
        />
        <Readout label="高斯微分熵" value={`${fixed(entropy, 2)} nats`} color={trace.value} />
        <Readout
          label={squashed ? "饱和比例 P(|a| > 0.95)" : "越界比例 P(|u| > 1)"}
          value={percent(squashed ? satProb : oobProb, 1)}
          color={(squashed ? satProb > 0.4 : oobProb > 0.1) ? trace.loss : trace.reward}
        />
        <Readout
          label="手指关节动作均值"
          value={`${fixed(jointMean, 2)} rad`}
          color={trace.good}
          sub={
            squashed
              ? `E[a] = ${fixed(actionMean, 2)}，限位 [-0.3, 1.6] rad`
              : `未压缩映射 μ，可能越出 [-0.3, 1.6] rad`
          }
        />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
