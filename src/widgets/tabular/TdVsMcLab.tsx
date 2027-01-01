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
import { RANDOM_WALK_LABELS, runTdVsMc } from "./model"

const EPISODES = 100
const RUNS = 50

export function TdVsMcLab() {
  const [alpha, setAlpha] = React.useState(0.1)
  const [seed, reseed] = useSeed(42)

  const result = React.useMemo(
    () => runTdVsMc({ alpha, episodes: EPISODES, runs: RUNS }, seed),
    [alpha, seed],
  )

  const tdCurve: [number, number][] = result.tdRms.map((v, ep) => [ep, v])
  const mcCurve: [number, number][] = result.mcRms.map((v, ep) => [ep, v])
  const tdStatePts: [number, number][] = result.tdPerStateRmse.map((v, i) => [i + 1, v])
  const mcStatePts: [number, number][] = result.mcPerStateRmse.map((v, i) => [i + 1, v])

  const initRms = result.tdRms[0]
  const tdEnd = result.tdRms[EPISODES]
  const mcEnd = result.mcRms[EPISODES]
  const gap = mcEnd - tdEnd

  const maxCurve = Math.max(...result.tdRms, ...result.mcRms, initRms)
  const curveYMax = Math.max(0.3, Math.ceil((maxCurve + 0.02) * 10) / 10)

  const maxState = Math.max(...result.tdPerStateRmse, ...result.mcPerStateRmse)
  const stateYMax = Math.max(0.3, Math.ceil((maxState + 0.02) * 10) / 10)

  const stateMarkers = mcStatePts.map(([x, y], i) => ({
    x,
    y,
    label: RANDOM_WALK_LABELS[i],
    color: trace.reward,
  }))

  const tone =
    alpha >= 0.22
      ? "warn"
      : gap > 0.03
        ? "good"
        : "neutral"

  const noteText =
    alpha >= 0.22
      ? `学习率 α = ${fixed(alpha, 2)} 偏大：常步长 MC 直接追逐 0/1 整回合回报，剧烈震荡导致第 100 回合 RMS 误差高达 ${fixed(mcEnd, 3)}（甚至高于初始误差 ${fixed(initRms, 3)}）；TD(0) 借助一步自举平抑了方差，误差仍保持在 ${fixed(tdEnd, 3)}。`
      : alpha <= 0.03
        ? `学习率 α = ${fixed(alpha, 2)} 较小时，两种算法在 100 回合内都收敛偏慢（TD(0) 为 ${fixed(tdEnd, 3)}，MC 为 ${fixed(mcEnd, 3)}）。适当调大 α 到 0.1 左右，就能看到 TD(0) 明显拉开差距。`
        : `在 α = ${fixed(alpha, 2)} 下，第 100 回合 TD(0) 的平均 RMS 误差为 ${fixed(tdEnd, 3)}，显著低于常步长 MC 的 ${fixed(mcEnd, 3)}。右图还能看出，MC 的误差在中间状态 C 处最大——因为从 C 出发左/右各占一半，完整回报方差最高。`

  return (
    <Lab
      title="TD(0) vs 常步长 MC（5 状态随机游走，50 次独立运行平均）"
      hint="所有状态从 V = 0.5 起步。拖动学习率 α，观察单步自举与完整回合回报在收敛速度与方差上的差异。"
      onReset={() => setAlpha(0.1)}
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
            x={{ min: 0, max: EPISODES, label: "回合数" }}
            y={{ min: 0, max: curveYMax, label: "平均 RMS 误差" }}
            series={[
              { points: mcCurve, label: `常步长 MC（α=${fixed(alpha, 2)}）`, color: trace.reward },
              { points: tdCurve, label: `TD(0)（α=${fixed(alpha, 2)}）`, color: trace.value },
            ]}
            lines={[
              {
                y: initRms,
                label: `初始误差 ${fixed(initRms, 3)}`,
                color: trace.ref,
                dashed: true,
              },
            ]}
            ariaLabel="TD(0) 与常步长蒙特卡洛的 RMS 误差随回合数变化对比"
          />
          <Plot
            height={220}
            x={{ min: 1, max: 5, label: "状态（1=A, 2=B, 3=C, 4=D, 5=E）" }}
            y={{ min: 0, max: stateYMax, label: "第 100 回合单状态 RMSE" }}
            series={[
              { points: mcStatePts, label: "常步长 MC", color: trace.reward },
              { points: tdStatePts, label: "TD(0)", color: trace.value },
            ]}
            markers={stateMarkers}
            ariaLabel="第 100 回合 5 个状态上 TD(0) 与常步长 MC 的均方根误差对比"
          />
        </div>
      </LabStage>

      <LabControls columns={1}>
        <SliderField
          label={
            <>
              学习率 <Tex>{"\\alpha"}</Tex>
            </>
          }
          value={alpha}
          onChange={setAlpha}
          min={0.01}
          max={0.3}
          step={0.01}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="TD(0) 第 100 回合 RMS" value={fixed(tdEnd, 3)} color={trace.value} />
        <Readout label="常步长 MC 第 100 回合 RMS" value={fixed(mcEnd, 3)} color={trace.reward} />
        <Readout
          label="误差优势（MC − TD）"
          value={fixed(gap, 3)}
          color={gap > 0 ? trace.good : trace.loss}
        />
        <Readout label="初始 RMS（V = 0.5）" value={fixed(initRms, 3)} color={trace.ref} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
