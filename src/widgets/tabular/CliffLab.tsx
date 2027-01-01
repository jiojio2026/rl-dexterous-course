import * as React from "react"
import {
  Button,
  ControlField,
  GridWorld,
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
  mean,
  sum,
  trace,
  useSeed,
  type CellKind,
} from "@/lab"
import {
  CLIFF_COLS,
  CLIFF_GOAL,
  CLIFF_ROWS,
  CLIFF_START,
  runCliffComparison,
  type CliffAlgorithm,
} from "./model"

const MAX_EPISODES = 500
const MAX_STEPS_PER_EPISODE = 200

const CLIFF_KINDS: Record<number, CellKind> = (() => {
  const kinds: Record<number, CellKind> = {
    [CLIFF_START]: "start",
    [CLIFF_GOAL]: "goal",
  }
  for (let s = 37; s <= 46; s++) {
    kinds[s] = "cliff"
  }
  return kinds
})()

function downsampleSeries(arr: readonly number[], stride = 2): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i < arr.length; i += stride) {
    out.push([i + 1, arr[i]])
  }
  if ((arr.length - 1) % stride !== 0) {
    out.push([arr.length, arr[arr.length - 1]])
  }
  return out
}

export function CliffLab() {
  const [algo, setAlgo] = React.useState<CliffAlgorithm>("sarsa")
  const [epsilon, setEpsilon] = React.useState(0.1)
  const [alpha, setAlpha] = React.useState(0.5)
  const [episode, setEpisode] = React.useState(MAX_EPISODES)
  const [seed, reseed] = useSeed(42)

  const result = React.useMemo(
    () =>
      runCliffComparison(
        {
          epsilon,
          alpha,
          episodes: MAX_EPISODES,
          maxSteps: MAX_STEPS_PER_EPISODE,
          smoothWindow: 20,
        },
        seed,
      ),
    [epsilon, alpha, seed],
  )

  const sarsaCurve = React.useMemo(
    () => downsampleSeries(result.sarsa.smoothedReturns, 2),
    [result],
  )
  const qCurve = React.useMemo(
    () => downsampleSeries(result.qLearning.smoothedReturns, 2),
    [result],
  )

  const activeRun = algo === "sarsa" ? result.sarsa : result.qLearning
  const activeLabel = algo === "sarsa" ? "SARSA" : "Q-learning"
  const snapshot = activeRun.snapshots[episode]

  const sarsaLateMean = React.useMemo(
    () => mean(result.sarsa.returns.slice(MAX_EPISODES - 100)),
    [result],
  )
  const qLateMean = React.useMemo(
    () => mean(result.qLearning.returns.slice(MAX_EPISODES - 100)),
    [result],
  )
  const sarsaFalls = React.useMemo(() => sum(result.sarsa.falls), [result])
  const qFalls = React.useMemo(() => sum(result.qLearning.falls), [result])

  const pathStatus =
    episode === 0
      ? "未训练"
      : snapshot.reachedGoal
        ? `${snapshot.steps} 步（到达终点）`
        : snapshot.fell
          ? `第 ${snapshot.steps} 步坠崖`
          : `未到达（${snapshot.steps} 步）`

  const tone =
    episode === 0
      ? "neutral"
      : !snapshot.reachedGoal
        ? "warn"
        : "good"

  const noteText =
    episode === 0
      ? "第 0 回合尚未开始训练，所有动作价值 Q(s, a) 均为 0。向右拖动「训练到第 k 回合」滑块，观察 SARSA 与 Q-learning 如何学出截然不同的路径。"
      : !snapshot.reachedGoal
        ? `训练到第 ${episode} 回合时，${activeLabel} 的纯贪心策略尚未稳定打通到终点的路径。继续增加训练回合数或调大 α，观察路径收敛。`
        : algo === "q-learning"
          ? snapshot.steps === 13
            ? `第 ${episode} 回合时，Q-learning 的贪心路径只需 13 步，紧贴悬崖边缘走最短路。因为它用 max Q(S', a') 做异策略更新，不把训练时的 ε-贪心探索风险算进价值里，所以在线训练掉崖 ${qFalls} 次，后 100 回合均分 ${fixed(qLateMean, 1)}（SARSA 为 ${fixed(sarsaLateMean, 1)}）。`
            : `第 ${episode} 回合时，Q-learning 已学会 ${snapshot.steps} 步到达终点，继续训练会收敛到紧贴悬崖的 13 步最短路。它用 max Q(S', a') 做异策略更新，全过程掉崖 ${qFalls} 次，后 100 回合均分 ${fixed(qLateMean, 1)}。`
          : snapshot.steps > 13
            ? `第 ${episode} 回合时，SARSA 的贪心路径长度为 ${snapshot.steps} 步，主动向上绕开悬崖。因为它用实际执行的 ε-贪心动作 A' 做同策略更新，把探索掉崖的 −100 风险写进了贴崖格子的 Q 值里，全过程掉崖 ${sarsaFalls} 次，后 100 回合均分 ${fixed(sarsaLateMean, 1)}（Q-learning 为 ${fixed(qLateMean, 1)}）。`
            : `当前探索概率 ε = ${fixed(epsilon, 2)} 很小，探索掉崖的期望代价低，同策略 SARSA 也贴近了 ${snapshot.steps} 步最短路。把 ε 调大到 0.10 以上，就能看到 SARSA 明显向上绕开悬崖。`

  const plotLines = episode > 0 ? [{ x: episode, color: trace.ref, dashed: true }] : []
  const plotMarkers =
    episode > 0
      ? [
          {
            x: episode,
            y: result.sarsa.smoothedReturns[episode - 1],
            color: trace.good,
          },
          {
            x: episode,
            y: result.qLearning.smoothedReturns[episode - 1],
            color: trace.value,
          },
        ]
      : []

  return (
    <Lab
      title="4×12 悬崖行走：SARSA（同策略）vs Q-learning（异策略）"
      hint="普通每步 −1，掉进底行悬崖 −100 并送回起点。切换算法查看贪心路径，并拖动 ε、α 与训练回合对比在线收益。"
      onReset={() => {
        setAlgo("sarsa")
        setEpsilon(0.1)
        setAlpha(0.5)
        setEpisode(MAX_EPISODES)
      }}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <div className="flex flex-col gap-4">
          <div>
            <div className="mb-2 flex items-center justify-between text-xs text-muted-foreground">
              <span>
                当前显示：<strong className="text-foreground">{activeLabel}</strong>（第 {episode} 回合贪心路径与策略箭头）
              </span>
              <span className="tabular">{pathStatus}</span>
            </div>
            <GridWorld
              rows={CLIFF_ROWS}
              cols={CLIFF_COLS}
              cellSize={40}
              kinds={CLIFF_KINDS}
              arrows={snapshot.arrows}
              path={snapshot.path}
              agent={snapshot.path[snapshot.path.length - 1]}
              showValues={false}
              ariaLabel={`${activeLabel} 在悬崖行走第 ${episode} 回合的贪心路径`}
            />
          </div>

          <Plot
            height={210}
            x={{ min: 1, max: MAX_EPISODES, label: "训练回合" }}
            y={{ min: -120, max: 0, label: "每回合回报（20 回合滑动平均）" }}
            series={[
              { points: sarsaCurve, label: "SARSA（同策略）", color: trace.good },
              { points: qCurve, label: "Q-learning（异策略）", color: trace.value },
            ]}
            lines={plotLines}
            markers={plotMarkers}
            ariaLabel="SARSA 与 Q-learning 每回合回报滑动平均曲线对比"
          />
        </div>
      </LabStage>

      <LabControls columns={2}>
        <ControlField label="显示贪心路径">
          <Segmented
            ariaLabel="选择算法查看贪心路径"
            value={algo}
            onValueChange={setAlgo}
            options={[
              { value: "sarsa", label: "SARSA" },
              { value: "q-learning", label: "Q-learning" },
            ]}
          />
        </ControlField>

        <SliderField
          label="训练到第 k 回合"
          value={episode}
          onChange={setEpisode}
          min={0}
          max={MAX_EPISODES}
          step={1}
          color={algo === "sarsa" ? trace.good : trace.value}
        />

        <SliderField
          label={
            <>
              探索概率 <Tex>{"\\varepsilon"}</Tex>
            </>
          }
          value={epsilon}
          onChange={setEpsilon}
          min={0.01}
          max={0.3}
          step={0.01}
          color={trace.policy}
        />

        <SliderField
          label={
            <>
              学习率 <Tex>{"\\alpha"}</Tex>
            </>
          }
          value={alpha}
          onChange={setAlpha}
          min={0.05}
          max={0.8}
          step={0.05}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label={`${activeLabel} 贪心路径`}
          value={pathStatus}
          color={algo === "sarsa" ? trace.good : trace.value}
        />
        <Readout
          label="SARSA 后 100 回合均分"
          value={fixed(sarsaLateMean, 1)}
          color={trace.good}
        />
        <Readout
          label="Q-learning 后 100 回合均分"
          value={fixed(qLateMean, 1)}
          color={trace.value}
        />
        <Readout
          label="累计掉崖（SARSA / Q）"
          value={`${sarsaFalls} / ${qFalls}`}
          color={trace.loss}
        />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
