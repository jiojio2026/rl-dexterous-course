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
  trace,
} from "@/lab"
import {
  SHADOW_HAND_ACTIONS,
  SHADOW_HAND_BINS,
  SHADOW_HAND_DOF,
  computeActionExplosion,
  formatDurationZh,
  formatSciCount,
  toSuperscript,
} from "./model"

export function ActionExplosionLab() {
  const [joints, setJoints] = React.useState(6)
  const [bins, setBins] = React.useState(3)

  const res = React.useMemo(() => computeActionExplosion(joints, bins), [joints, bins])

  const tone =
    res.actionCount <= 1000
      ? "good"
      : res.actionCount <= 1e6
        ? "warn"
        : "bad"

  const noteText =
    res.actionCount <= 1000
      ? `当前仅有 ${formatSciCount(res.actionCount)} 个离散动作（${bins}${toSuperscript(joints)}），DQN 输出层还能轻松枚举全部动作并取 argmax。`
      : res.actionCount <= 1e6
        ? `动作数已涨到 ${formatSciCount(res.actionCount)}，单步前向推理与 argmax 扫描开始吃力，且绝大部分动作组合在训练中几乎从未被采样到。`
        : `离散动作数达到 ${formatSciCount(res.actionCount)}，即便每秒评估 100 万次 Q 值，单步选动作也要耗时 ${formatDurationZh(res.evalSeconds)}。面对 24 自由度灵巧手，把每个关节离散化再跑 DQN 根本行不通，必须转向第三阶段的连续策略梯度方法。`

  const isShadowExact = joints === SHADOW_HAND_DOF && bins === SHADOW_HAND_BINS
  const markers = [
    {
      x: joints,
      y: res.actionCount,
      color: trace.loss,
      label: `当前 ${bins}${toSuperscript(joints)}`,
    },
    ...(isShadowExact
      ? []
      : [
          {
            x: SHADOW_HAND_DOF,
            y: SHADOW_HAND_ACTIONS,
            color: trace.policy,
            label: "Shadow Hand (24×3)",
          },
        ]),
  ]

  return (
    <Lab
      title="离散动作空间的指数爆炸计算器"
      hint="纵轴为对数坐标：关节自由度 D 线性增加时，离散动作总数 Bᴰ 沿直线指数攀升。"
      onReset={() => {
        setJoints(6)
        setBins(3)
      }}
    >
      <LabStage>
        <Plot
          height={240}
          x={{ min: 1, max: 24, label: "关节自由度数 D" }}
          y={{ min: 1, max: 1e25, log: true, label: "离散动作总数" }}
          series={[
            {
              points: res.refCurve,
              label: "基准：每关节 3 档 (3ᴰ)",
              color: trace.ref,
              dashed: true,
            },
            {
              points: res.curve,
              label: `当前：每关节 ${bins} 档 (${bins}ᴰ)`,
              color: trace.loss,
            },
          ]}
          lines={[
            { y: 1e6, label: "1 秒扫描上限 (10⁶)", color: trace.good, dashed: true },
          ]}
          markers={markers}
          ariaLabel="离散动作总数随自由度指数增长对数图"
        />
      </LabStage>

      <LabControls columns={2}>
        <SliderField
          label={<>关节数 <Tex>{"D"}</Tex></>}
          value={joints}
          onChange={setJoints}
          min={1}
          max={24}
          step={1}
          color={trace.loss}
        />
        <SliderField
          label={<>每关节离散档位 <Tex>{"B"}</Tex></>}
          value={bins}
          onChange={setBins}
          min={2}
          max={11}
          step={1}
          color={trace.policy}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label={<>当前动作数 <Tex>{"B^D"}</Tex></>}
          value={formatSciCount(res.actionCount)}
          color={res.actionCount > 1e6 ? trace.loss : trace.value}
          sub={`${bins}${toSuperscript(joints)}`}
        />
        <Readout
          label="每秒算 100 万次 Q 值需耗时"
          value={formatDurationZh(res.evalSeconds)}
          color={res.evalSeconds >= 1 ? trace.loss : trace.good}
          sub="仅计算单个控制步的 argmax"
        />
        <Readout
          label="Shadow Hand（24 自由度 × 3 档）"
          value={formatSciCount(res.shadowActions)}
          color={trace.policy}
          sub={`单步枚举需 ${formatDurationZh(res.shadowEvalSeconds)}`}
        />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
