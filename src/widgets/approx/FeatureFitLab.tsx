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
import { fitRbfModel } from "./model"

export function FeatureFitLab() {
  const [k, setK] = React.useState(8)
  const [sigma, setSigma] = React.useState(0.12)
  const [n, setN] = React.useState(40)
  const [seed, reseed] = useSeed(42)

  const fit = React.useMemo(
    () => fitRbfModel({ k, sigma, n, seed }),
    [k, sigma, n, seed],
  )

  const overfitRatio = fit.testMse / Math.max(fit.trainMse, 1e-4)
  const isOverfit = k >= 16 && overfitRatio > 2.2 && fit.testMse > 0.04
  const isNarrowGap = sigma < 0.06 && k <= 10 && fit.testMse > 0.08
  const isUnderfit = fit.testMse > 0.08 && !isOverfit

  const tone = isOverfit ? "bad" : isUnderfit ? "warn" : fit.testMse < 0.025 ? "good" : "neutral"

  const noteText = isOverfit
    ? `当前特征数 K = ${k} 相对样本数 N = ${n} 偏多：训练 MSE 压到 ${fixed(fit.trainMse, 4)}，但测试网格 MSE 涨到 ${fixed(fit.testMse, 4)}，拟合曲线在追逐采样噪声（过拟合）。`
    : isNarrowGap
      ? `基函数宽度 σ = ${fixed(sigma, 2)} 过窄，相邻径向基之间出现覆盖空洞，函数在空洞处塌回零，泛化失效。`
      : isUnderfit
        ? `当前表达能力不足（K = ${k}、σ = ${fixed(sigma, 2)}），拟合曲线过于平滑，跟不上目标函数的细微起伏（欠拟合）。`
        : `K = ${k} 个宽度 σ = ${fixed(sigma, 2)} 的径向基仅用 ${k} 个权重就以 ${fixed(fit.testMse, 4)} 的测试 MSE 逼近了连续函数，在未采样的位置也能平滑泛化。`

  return (
    <Lab
      title="RBF 线性函数近似实验台"
      hint="橙色圆点为带噪采样点，灰色虚线为真实价值 V(s)，蓝色实线为岭回归拟合结果。"
      onReset={() => {
        setK(8)
        setSigma(0.12)
        setN(40)
      }}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <Plot
          height={240}
          x={{ min: 0, max: 1, label: "连续状态 s" }}
          y={{ min: -1.9, max: 1.9, label: "状态价值 V(s)" }}
          series={[
            { points: fit.truePoints, label: "真实价值 V(s)", color: trace.ref, dashed: true },
            { points: fit.curvePoints, label: `RBF 拟合 (K=${k})`, color: trace.value },
          ]}
          markers={fit.samples.map(([x, y]) => ({
            x,
            y,
            color: trace.reward,
          }))}
          ariaLabel="RBF 线性近似拟合曲线图"
        />
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label={<>RBF 个数 <Tex>{"K"}</Tex></>}
          value={k}
          onChange={setK}
          min={2}
          max={30}
          step={1}
          color={trace.value}
        />
        <SliderField
          label={<>基函数宽度 <Tex>{"\\sigma"}</Tex></>}
          value={sigma}
          onChange={setSigma}
          min={0.03}
          max={0.4}
          step={0.01}
          color={trace.policy}
        />
        <SliderField
          label={<>带噪样本数 <Tex>{"N"}</Tex></>}
          value={n}
          onChange={setN}
          min={10}
          max={120}
          step={5}
          color={trace.reward}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="训练 MSE" value={fixed(fit.trainMse, 4)} color={trace.reward} />
        <Readout
          label="测试网格 MSE"
          value={fixed(fit.testMse, 4)}
          color={fit.testMse < 0.025 ? trace.good : fit.testMse > 0.08 ? trace.loss : trace.value}
        />
        <Readout label="待学参数量" value={`${k} 个权重`} color={trace.value} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabReadouts>
        <Readout
          label="维度灾难对照"
          value="24 维状态、每维 10 格 → 10²⁴ 个表格项"
          color={trace.loss}
          sub="线性近似用固定个数的参数替代随维度指数膨胀的状态表"
        />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
