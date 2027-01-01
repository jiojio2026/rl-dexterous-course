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
import { lookupMlpSnapshot, trainMlpTrajectory } from "./model"

const MAX_STEPS = 3000
const STEP_INTERVAL = 50

function formatLr(v: number): string {
  if (v < 0.01) return v.toFixed(4)
  if (v < 0.1) return v.toFixed(3)
  return v.toFixed(2)
}

export function MlpLab() {
  const [hiddenSize, setHiddenSize] = React.useState(8)
  const [lr, setLr] = React.useState(0.05)
  const [step, setStep] = React.useState(1000)
  const [seed, reseed] = useSeed(42)

  const traj = React.useMemo(
    () =>
      trainMlpTrajectory({
        hiddenSize,
        lr,
        seed,
        maxSteps: MAX_STEPS,
        snapshotInterval: STEP_INTERVAL,
        sampleCount: 24,
      }),
    [hiddenSize, lr, seed],
  )

  const snap = lookupMlpSnapshot(traj, step)
  const paramCount = hiddenSize * 3 + 1
  const isDivergedHere = snap.diverged || (traj.diverged && traj.divergedStep !== null && step >= traj.divergedStep)
  const isUnderfit = !isDivergedHere && hiddenSize <= 2 && step >= 500 && snap.testMse > 0.08
  const isSlow = !isDivergedHere && lr <= 0.005 && step >= 500 && snap.testMse > 0.08

  const tone = isDivergedHere
    ? "bad"
    : isUnderfit || isSlow
      ? "warn"
      : snap.testMse < 0.02
        ? "good"
        : "neutral"

  const noteText = isDivergedHere
    ? `学习率 η = ${formatLr(lr)} 过大，在第 ${traj.divergedStep ?? step} 步附近出现梯度爆炸与损失发散（MSE 超过 100），训练已自动截断以防数值溢出。调低学习率即可恢复稳定。`
    : isUnderfit
      ? `隐藏单元数 H = ${hiddenSize} 太小，只能拼出少量 tanh 折弯，难以同时表达正弦波的波峰与波谷（欠拟合）。`
      : isSlow
        ? `学习率 η = ${formatLr(lr)} 偏小，第 ${step} 步仍在缓慢下降，需要更多步数或适度提高学习率。`
        : step === 0
          ? "第 0 步是随机初始化的网络输出，还没有经过任何梯度更新。向右拖动「训练步数」观察反向传播如何逐轮把曲线掰向真实正弦波。"
          : `1 → ${hiddenSize} → 1 网络（共 ${paramCount} 个参数）在第 ${step} 步的测试 MSE 降至 ${fixed(snap.testMse, 4)}，已自动学出平滑的非线性表示。`

  const markerStep = isDivergedHere && traj.divergedStep !== null ? traj.divergedStep : step
  const markerLoss = isDivergedHere ? 100 : Math.max(1e-4, Math.min(100, snap.trainLoss))

  return (
    <Lab
      title="浏览器内小型 MLP 训练台（1 → H → 1, tanh）"
      hint="预计算 0–3000 步完整梯度下降轨迹，拖动「训练步数」可实时回放拟合与损失演化。"
      onReset={() => {
        setHiddenSize(8)
        setLr(0.05)
        setStep(1000)
      }}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
          <Plot
            height={220}
            x={{ min: -1, max: 1, label: "输入状态 x" }}
            y={{ min: -1.7, max: 1.7, label: "输出预测 ŷ" }}
            series={[
              { points: traj.truePoints, label: "真实函数 sin(πx)", color: trace.ref, dashed: true },
              {
                points: snap.predPoints,
                label: `MLP 输出 (第 ${step} 步)`,
                color: isDivergedHere ? trace.loss : trace.value,
              },
            ]}
            markers={traj.samples.map(([x, y]) => ({
              x,
              y,
              color: trace.reward,
            }))}
            ariaLabel="MLP 曲线拟合图"
          />
          <Plot
            height={220}
            x={{ min: 0, max: MAX_STEPS, label: "训练步数" }}
            y={{ min: 1e-3, max: 100, log: true, label: "训练 MSE（对数）" }}
            series={[
              { points: traj.lossCurve, label: "训练 MSE 损失", color: trace.loss },
            ]}
            lines={[{ x: markerStep, color: trace.policy, dashed: true }]}
            markers={[
              {
                x: markerStep,
                y: markerLoss,
                color: trace.policy,
                label: isDivergedHere ? "发散截断" : `步 ${step}`,
              },
            ]}
            ariaLabel="MLP 训练损失曲线图"
          />
        </div>
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label={<>隐藏单元 <Tex>{"H"}</Tex></>}
          value={hiddenSize}
          onChange={setHiddenSize}
          min={1}
          max={32}
          step={1}
          color={trace.value}
        />
        <SliderField
          label={<>学习率 <Tex>{"\\eta"}</Tex></>}
          value={lr}
          onChange={setLr}
          min={1e-3}
          max={1}
          log
          format={formatLr}
          color={trace.policy}
        />
        <SliderField
          label="训练步数"
          value={step}
          onChange={setStep}
          min={0}
          max={MAX_STEPS}
          step={STEP_INTERVAL}
          color={trace.reward}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label="当前训练 MSE"
          value={isDivergedHere ? "> 100（发散）" : fixed(snap.trainLoss, 4)}
          color={isDivergedHere ? trace.loss : trace.reward}
        />
        <Readout
          label="测试网格 MSE"
          value={isDivergedHere ? "发散" : fixed(snap.testMse, 4)}
          color={isDivergedHere ? trace.loss : snap.testMse < 0.02 ? trace.good : trace.value}
        />
        <Readout label="可训练参数" value={`${paramCount} 个`} color={trace.value} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
