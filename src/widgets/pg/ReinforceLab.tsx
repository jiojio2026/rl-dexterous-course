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
  percent,
  trace,
  useSeed,
} from "@/lab"
import { REINFORCE_ARM_MEANS, runReinforceBandit } from "./model"

const TOTAL_STEPS = 300

export function ReinforceLab() {
  const [alpha, setAlpha] = React.useState(0.1)
  const [batchSize, setBatchSize] = React.useState(8)
  const [stepK, setStepK] = React.useState(150)
  const [seed, reseed] = useSeed(42)

  const sim = React.useMemo(
    () => runReinforceBandit({ alpha, batchSize, steps: TOTAL_STEPS }, seed),
    [alpha, batchSize, seed],
  )

  const k = Math.min(TOTAL_STEPS, Math.max(0, Math.round(stepK)))
  const curP = sim.probs[k]
  const curExpR = sim.expectedReward[k]

  const series0 = React.useMemo(
    () => sim.probs.map((p, idx): [number, number] => [idx, p[0]]),
    [sim],
  )
  const series1 = React.useMemo(
    () => sim.probs.map((p, idx): [number, number] => [idx, p[1]]),
    [sim],
  )
  const series2 = React.useMemo(
    () => sim.probs.map((p, idx): [number, number] => [idx, p[2]]),
    [sim],
  )

  const tone =
    batchSize === 1
      ? "warn"
      : curP[1] >= 0.8
        ? "good"
        : alpha >= 0.4
          ? "warn"
          : "neutral"

  const noteText =
    k === 0
      ? "初始参数全为 0，Softmax 输出均匀分布（每根臂概率都是 33.3%）。向右拖动迭代步数 k 观察策略演变。"
      : batchSize === 1
        ? `当前批大小 batch = 1，单次带噪采样直接推动参数更新。虽然长期方向指向最优臂 2，但三条概率曲线抖动剧烈；把 batch 调到 32 可以明显看到曲线变得平滑。`
        : curP[1] >= 0.8
          ? `到第 ${k} 步时，最优臂 2（均值 ${REINFORCE_ARM_MEANS[1]}）的概率已经升至 ${percent(curP[1], 1)}，当前策略期望回报为 ${fixed(curExpR, 2)}（最优上限 ${fixed(REINFORCE_ARM_MEANS[1], 2)}）。`
          : alpha >= 0.4
            ? `学习率 α = ${fixed(alpha, 2)} 偏大，单步梯度噪声容易把策略推偏，导致概率曲线大幅震荡甚至短暂锁死在次优臂上。`
            : `第 ${k} 步时，最优臂 2 的概率为 ${percent(curP[1], 1)}。继续推进步数 k 或适度增大 batch，可更稳健地向最优臂集中。`

  return (
    <Lab
      title="3 臂随机老虎机上的 Softmax REINFORCE"
      hint="真实均值依次为 0.4、1.2、0.7（叠加标准正态噪声）。对比 batch = 1 与 batch = 32 的方差差异。"
      onReset={() => {
        setAlpha(0.1)
        setBatchSize(8)
        setStepK(150)
      }}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <Plot
          height={230}
          x={{ min: 0, max: TOTAL_STEPS, label: "训练迭代步数 k" }}
          y={{ min: 0, max: 1, label: "动作概率 π(a)" }}
          series={[
            { points: series0, label: `臂 1（均值 ${REINFORCE_ARM_MEANS[0]}）`, color: trace.second },
            { points: series1, label: `臂 2（均值 ${REINFORCE_ARM_MEANS[1]}，最优）`, color: trace.good },
            { points: series2, label: `臂 3（均值 ${REINFORCE_ARM_MEANS[2]}）`, color: trace.reward },
          ]}
          lines={[{ x: k, label: `k=${k}`, color: trace.policy }]}
          markers={[{ x: k, y: curP[1], color: trace.good }]}
        />
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label={<>学习率 <Tex>{"\\alpha"}</Tex></>}
          value={alpha}
          onChange={setAlpha}
          min={0.01}
          max={0.5}
          step={0.01}
          color={trace.policy}
        />
        <SliderField
          label="批大小 batch"
          value={batchSize}
          onChange={setBatchSize}
          min={1}
          max={64}
          step={1}
          color={trace.value}
        />
        <SliderField
          label={<>训练迭代步数 <Tex>{"k"}</Tex></>}
          value={stepK}
          onChange={setStepK}
          min={0}
          max={TOTAL_STEPS}
          step={1}
          color={trace.good}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="当前迭代步 k" value={`${k}`} />
        <Readout label="最优臂 2 概率" value={percent(curP[1], 1)} color={trace.good} />
        <Readout label="臂 1 / 臂 3 概率" value={`${percent(curP[0], 1)} / ${percent(curP[2], 1)}`} color={trace.second} />
        <Readout label="策略期望回报" value={fixed(curExpR, 3)} color={trace.value} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
