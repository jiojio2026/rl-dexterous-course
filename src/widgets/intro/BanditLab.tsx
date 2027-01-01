import * as React from "react"
import {
  Button,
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
  percent,
  runBandits,
  trace,
  useSeed,
  type BanditMethod,
} from "@/lab"

const RUNS = 200
const STEPS = 1000

function downsample(arr: readonly number[], stride = 5): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i < arr.length; i += stride) {
    out.push([i + 1, arr[i]])
  }
  if ((arr.length - 1) % stride !== 0) {
    out.push([arr.length, arr[arr.length - 1]])
  }
  return out
}

export function BanditLab() {
  const [method, setMethod] = React.useState<BanditMethod>("eps-greedy")
  const [epsilon, setEpsilon] = React.useState(0.1)
  const [c, setC] = React.useState(2)
  const [q0, setQ0] = React.useState(5)
  const [seed, reseed] = useSeed(42)

  const greedyBaseline = React.useMemo(
    () => runBandits({ runs: RUNS, steps: STEPS, method: "eps-greedy", epsilon: 0 }, seed),
    [seed],
  )

  const active = React.useMemo(
    () =>
      runBandits(
        {
          runs: RUNS,
          steps: STEPS,
          method,
          epsilon,
          c,
          q0,
        },
        seed,
      ),
    [method, epsilon, c, q0, seed],
  )

  const activeLabel =
    method === "eps-greedy"
      ? `ε-greedy (ε=${fixed(epsilon, 2)})`
      : method === "ucb"
        ? `UCB (c=${fixed(c, 1)})`
        : `乐观初值 (Q₀=${fixed(q0, 1)})`

  const finalReward = active.avgReward[STEPS - 1]
  const finalOpt = active.optAction[STEPS - 1]
  const greedyReward = greedyBaseline.avgReward[STEPS - 1]
  const greedyOpt = greedyBaseline.optAction[STEPS - 1]

  const tone =
    method === "eps-greedy" && epsilon === 0
      ? "warn"
      : method === "eps-greedy" && epsilon >= 0.35
        ? "warn"
        : finalOpt > greedyOpt + 0.15
          ? "good"
          : "neutral"

  const noteText =
    method === "eps-greedy"
      ? epsilon === 0
        ? "纯贪心策略（ε = 0）一旦早早踩到一根凑合的臂，就再也不试其他臂了，最终只在一小部分任务里选到最优臂。"
        : epsilon >= 0.35
          ? `ε = ${fixed(epsilon, 2)} 偏大：虽然很快能发现最优臂，但每一步仍有 ${percent(epsilon, 0)} 的概率随机瞎拉，把长期平均奖励拖低了。`
          : `ε = ${fixed(epsilon, 2)} 在探索与利用之间取得了折中：第 1000 步选到最优臂的比例达到 ${percent(finalOpt, 1)}，明显高于纯贪心的 ${percent(greedyOpt, 1)}。`
      : method === "ucb"
        ? `UCB 优先拉动「估计值高」或「试得太少」的臂。c = ${fixed(c, 1)} 时第 1000 步平均奖励 ${fixed(finalReward, 2)}，最优臂比例 ${percent(finalOpt, 1)}。`
        : `把所有臂的初值都设为高估的 Q₀ = ${fixed(q0, 1)}，每次拉完发现「现实不如预期」，就会自动转去试还没拉过的臂。前几十步出现明显探索波峰，随后收敛。`

  return (
    <Lab
      title="10 臂老虎机测试台（200 次独立运行平均）"
      hint="切换探索策略并拖动超参数，对比虚线的纯贪心（ε = 0）基线。"
      onReset={() => {
        setMethod("eps-greedy")
        setEpsilon(0.1)
        setC(2)
        setQ0(5)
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
            height={210}
            x={{ min: 1, max: STEPS, label: "步数 t" }}
            y={{ min: 0, max: 1.8, label: "平均奖励" }}
            series={[
              { points: downsample(greedyBaseline.avgReward), label: "纯贪心 (ε=0)", color: trace.ref, dashed: true },
              { points: downsample(active.avgReward), label: activeLabel, color: trace.reward },
            ]}
          />
          <Plot
            height={210}
            x={{ min: 1, max: STEPS, label: "步数 t" }}
            y={{ min: 0, max: 100, label: "最优动作比例 (%)" }}
            series={[
              {
                points: downsample(greedyBaseline.optAction).map(([x, y]) => [x, y * 100]),
                label: "纯贪心 (ε=0)",
                color: trace.ref,
                dashed: true,
              },
              {
                points: downsample(active.optAction).map(([x, y]) => [x, y * 100]),
                label: activeLabel,
                color: trace.policy,
              },
            ]}
          />
        </div>
      </LabStage>

      <LabControls columns={2}>
        <ControlField label="探索策略">
          <Segmented
            ariaLabel="探索策略"
            value={method}
            onValueChange={setMethod}
            options={[
              { value: "eps-greedy", label: "ε-greedy" },
              { value: "ucb", label: "UCB" },
              { value: "optimistic", label: "乐观初值" },
            ]}
          />
        </ControlField>

        {method === "eps-greedy" && (
          <SliderField
            label={<>探索概率 <Tex>{"\\varepsilon"}</Tex></>}
            value={epsilon}
            onChange={setEpsilon}
            min={0}
            max={0.5}
            step={0.01}
            color={trace.policy}
          />
        )}

        {method === "ucb" && (
          <SliderField
            label={<>探索系数 <Tex>{"c"}</Tex></>}
            value={c}
            onChange={setC}
            min={0.1}
            max={4}
            step={0.1}
            color={trace.policy}
          />
        )}

        {method === "optimistic" && (
          <SliderField
            label={<>初始估计 <Tex>{"Q_0"}</Tex></>}
            value={q0}
            onChange={setQ0}
            min={0}
            max={10}
            step={0.5}
            color={trace.policy}
          />
        )}
      </LabControls>

      <LabReadouts>
        <Readout label="第 1000 步平均奖励" value={fixed(finalReward, 2)} color={trace.reward} />
        <Readout label="纯贪心平均奖励" value={fixed(greedyReward, 2)} color={trace.ref} />
        <Readout label="选到最优臂比例" value={percent(finalOpt, 1)} color={trace.policy} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
