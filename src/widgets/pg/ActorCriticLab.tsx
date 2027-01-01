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
  mean,
  percent,
  trace,
  useSeed,
} from "@/lab"
import { runCorridorComparison } from "./model"

const EPISODES = 120
const RUNS = 20
const OPTIMAL_RETURN = 0.97

export function ActorCriticLab() {
  const [alphaActor, setAlphaActor] = React.useState(0.25)
  const [alphaCritic, setAlphaCritic] = React.useState(0.4)
  const [seed, reseed] = useSeed(42)

  const sim = React.useMemo(
    () =>
      runCorridorComparison(
        { alphaActor, alphaCritic, episodes: EPISODES, runs: RUNS, gamma: 0.95 },
        seed,
      ),
    [alphaActor, alphaCritic, seed],
  )

  const acPoints = React.useMemo(
    () => sim.acMeanReturn.map((r, i): [number, number] => [i + 1, r]),
    [sim],
  )
  const rfPoints = React.useMemo(
    () => sim.rfMeanReturn.map((r, i): [number, number] => [i + 1, r]),
    [sim],
  )
  const vPoints = React.useMemo(
    () => [1, 2, 3, 4, 5].map((s): [number, number] => [s, sim.acLearnedV[s]]),
    [sim],
  )

  const acLate = mean(sim.acMeanReturn.slice(90))
  const rfLate = mean(sim.rfMeanReturn.slice(90))
  const acEarly = mean(sim.acMeanReturn.slice(0, 20))
  const rfEarly = mean(sim.rfMeanReturn.slice(0, 20))

  const tone =
    alphaCritic <= 0.08
      ? "warn"
      : acLate >= 0.92
        ? "good"
        : "neutral"

  const noteText =
    alphaCritic <= 0.08
      ? `Critic 学习率 α_critic = ${fixed(alphaCritic, 2)} 过小，价值估计 V(s) 滞后于策略更新（右图可见中间格 V(3) 仅 ${fixed(sim.acLearnedV[3], 2)}），自举偏差把 Actor-Critic 的末期回报拖到 ${fixed(acLate, 2)}，明显慢于 REINFORCE（${fixed(rfLate, 2)}）。`
      : alphaCritic < alphaActor
        ? `当前 α_critic 小于 α_actor，Critic 追不上 Actor 的变化节奏。在这个 7 格短走廊里，前 20 回合 AC 均分 ${fixed(acEarly, 2)} 略低于 REINFORCE（${fixed(rfEarly, 2)}），把 α_critic 调大到 ≥ α_actor 能明显加快 Critic 价值回传。`
        : `前 20 回合因为 V(s) 从 0 启动需要逐格回传（冷启动偏差），AC 均分（${fixed(acEarly, 2)}）略慢于直接看整条回报的 REINFORCE（${fixed(rfEarly, 2)}）；一旦 Critic 在右图学出单调递增的价值坡度，AC 便迅速追平并稳定收敛至 ${fixed(acLate, 2)}（最优回报 ${OPTIMAL_RETURN}）。`

  return (
    <Lab
      title="7 格走廊：在线一步 Actor-Critic 对比 REINFORCE（20 次运行平均）"
      hint="位置 0..6，从中间位置 3 出发；右端 6 得 +1，左端 0 得 0，每步 -0.01。观察 α_critic 如何左右自举偏差与收敛速度。"
      onReset={() => {
        setAlphaActor(0.25)
        setAlphaCritic(0.4)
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
            height={215}
            x={{ min: 1, max: EPISODES, label: "训练回合数" }}
            y={{ min: 0, max: 1.05, label: "平均回合回报" }}
            series={[
              { points: rfPoints, label: "REINFORCE（蒙特卡洛）", color: trace.reward, dashed: true },
              { points: acPoints, label: "在线一步 Actor-Critic", color: trace.policy },
            ]}
            lines={[{ y: OPTIMAL_RETURN, label: `最优 ${OPTIMAL_RETURN}`, color: trace.good }]}
          />
          <Plot
            height={215}
            x={{ min: 0.4, max: 5.6, label: "走廊状态 s（左端 0 为 0，右端 6 为 +1）" }}
            y={{ min: -0.05, max: 1.05, label: "Critic 学到的 V(s)" }}
            series={[
              { points: vPoints, label: "第 120 回合 V(s)", color: trace.value, bars: true },
            ]}
            lines={[{ y: 0, color: trace.ref }]}
          />
        </div>
      </LabStage>

      <LabControls columns={2}>
        <SliderField
          label={<>Actor 学习率 <Tex>{"\\alpha_{\\text{actor}}"}</Tex></>}
          value={alphaActor}
          onChange={setAlphaActor}
          min={0.05}
          max={0.6}
          step={0.05}
          color={trace.policy}
        />
        <SliderField
          label={<>Critic 学习率 <Tex>{"\\alpha_{\\text{critic}}"}</Tex></>}
          value={alphaCritic}
          onChange={setAlphaCritic}
          min={0.02}
          max={0.8}
          step={0.02}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="AC 末 30 回合均分" value={fixed(acLate, 3)} color={trace.policy} />
        <Readout label="REINFORCE 末 30 回合均分" value={fixed(rfLate, 3)} color={trace.reward} />
        <Readout label="AC 起点向右概率" value={percent(sim.acRightProb[3], 1)} color={trace.good} />
        <Readout label="Critic 起点估计 V(3)" value={fixed(sim.acLearnedV[3], 2)} color={trace.value} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
