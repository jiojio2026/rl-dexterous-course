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
  trace,
} from "@/lab"
import { ppoClipEval } from "./model"

type AdvSign = "pos" | "neg"

export function PpoClipLab() {
  const [sign, setSign] = React.useState<AdvSign>("pos")
  const [epsilon, setEpsilon] = React.useState(0.2)
  const [ratio, setRatio] = React.useState(1.0)

  const advantage = sign === "pos" ? 1 : -1
  const cur = ppoClipEval(ratio, advantage, epsilon)

  const lo = 1 - epsilon
  const hi = 1 + epsilon
  const clipBand =
    advantage > 0
      ? { x0: hi, x1: 2, label: "梯度截断为 0", color: trace.loss }
      : { x0: 0, x1: lo, label: "梯度截断为 0", color: trace.loss }

  const tone = cur.isClipped ? "warn" : "good"

  const noteText =
    advantage > 0
      ? cur.isClipped
        ? `当前为好动作（A = +1），但概率比 r = ${fixed(ratio, 2)} 已超过上界 1 + ε = ${fixed(hi, 2)}。目标函数被削平为常数 ${fixed(cur.objective, 2)}，对 r 的梯度归零，PPO 及时刹停，防止把该动作概率一步推得过高。`
        : ratio < lo
          ? `当前为好动作（A = +1）且 r = ${fixed(ratio, 2)} 落在 1 − ε 下方。由于取 min，这一侧不会被裁剪，梯度仍为 +1，继续把过低的动作概率拉回来。`
          : `当前为好动作（A = +1），概率比 r = ${fixed(ratio, 2)} 处于信任区间 [${fixed(lo, 2)}, ${fixed(hi, 2)}] 内，对 r 的梯度为 +1，策略正常提高该动作的概率。`
      : cur.isClipped
        ? `当前为坏动作（A = −1），概率比 r = ${fixed(ratio, 2)} 已跌破下界 1 − ε = ${fixed(lo, 2)}。目标函数被削平为 ${fixed(cur.objective, 2)}，对 r 的梯度归零，阻止策略对该动作做过度惩罚。`
        : ratio > hi
          ? `当前为坏动作（A = −1）且 r = ${fixed(ratio, 2)} 跑到了 1 + ε 上方。由于取 min，坏动作概率变大这一侧不会被裁剪，梯度仍为 −1，立刻把它压回安全范围。`
          : `当前为坏动作（A = −1），概率比 r = ${fixed(ratio, 2)} 处于信任区间 [${fixed(lo, 2)}, ${fixed(hi, 2)}] 内，对 r 的梯度为 −1，策略正常压低该动作的概率。`

  return (
    <Lab
      title="PPO 裁剪代理目标 L^CLIP(r) 与梯度刹停区"
      hint="切换好/坏动作优势符号，拖动裁剪半径 ε 与概率比 r，观察 min 运算如何只在「过度乐观」一侧截断梯度。"
      onReset={() => {
        setSign("pos")
        setEpsilon(0.2)
        setRatio(1.0)
      }}
    >
      <LabStage>
        <Plot
          height={240}
          x={{ min: 0, max: 2, label: "概率比 r = π_θ(a|s) / π_old(a|s)" }}
          y={{ min: -2.2, max: 2.2, label: "代理目标值" }}
          bands={[clipBand]}
          lines={[
            { x: 1, label: "r=1", color: trace.ref },
            { x: lo, color: trace.ref },
            { x: hi, color: trace.ref },
            { y: 0, color: trace.ref },
          ]}
          series={[
            {
              fn: (x) => x * advantage,
              label: "未裁剪目标 r·A",
              color: trace.ref,
              dashed: true,
            },
            {
              fn: (x) => ppoClipEval(x, advantage, epsilon).objective,
              label: "PPO 裁剪目标 L^CLIP(r)",
              color: trace.policy,
            },
          ]}
          markers={[
            {
              x: ratio,
              y: cur.objective,
              label: `(${fixed(ratio, 2)}, ${fixed(cur.objective, 2)})`,
              color: cur.isClipped ? trace.loss : trace.good,
            },
          ]}
        />
      </LabStage>

      <LabControls columns={3}>
        <ControlField label="优势函数符号">
          <Segmented
            ariaLabel="优势函数符号"
            value={sign}
            onValueChange={setSign}
            options={[
              { value: "pos", label: "A = +1（好动作）" },
              { value: "neg", label: "A = -1（坏动作）" },
            ]}
          />
        </ControlField>

        <SliderField
          label={<>裁剪半径 <Tex>{"\\varepsilon"}</Tex></>}
          value={epsilon}
          onChange={setEpsilon}
          min={0.05}
          max={0.5}
          step={0.01}
          color={trace.loss}
        />

        <SliderField
          label={<>当前概率比 <Tex>{"r"}</Tex></>}
          value={ratio}
          onChange={setRatio}
          min={0.1}
          max={2.0}
          step={0.02}
          color={trace.policy}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="当前概率比 r" value={fixed(ratio, 2)} color={trace.policy} />
        <Readout label="代理目标值" value={fixed(cur.objective, 3)} color={trace.value} />
        <Readout
          label={<>对 <Tex>{"r"}</Tex> 的梯度</>}
          value={fixed(cur.gradR, 1)}
          color={cur.isClipped ? trace.loss : trace.good}
        />
        <Readout
          label="更新状态"
          value={cur.isClipped ? "已裁剪刹停" : "正常推进"}
          color={cur.isClipped ? trace.loss : trace.good}
        />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
