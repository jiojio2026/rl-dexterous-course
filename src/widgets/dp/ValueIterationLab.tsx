import * as React from "react"
import {
  ACTION_NAMES,
  GridWorld,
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
  greedy,
  trace,
  valueIteration,
  type CellKind,
} from "@/lab"
import {
  VI_GOAL,
  VI_GRID_COLS,
  VI_GRID_ROWS,
  VI_PIT,
  VI_START,
  VI_WALLS,
  makeViGrid,
  policyIteration,
  traceIntendedPath,
} from "./model"

const MAX_SWEEPS = 100
const DEFAULT_SLIP = 0.0
const DEFAULT_GAMMA = 0.95
const DEFAULT_SWEEP = 40

const KINDS: Record<number, CellKind> = {
  [VI_START]: "start",
  [VI_GOAL]: "goal",
  [VI_PIT]: "pit",
  [VI_WALLS[0]]: "wall",
  [VI_WALLS[1]]: "wall",
  [VI_WALLS[2]]: "wall",
}

const LABELS: Record<number, string> = {
  [VI_GOAL]: "目标 +1",
  [VI_PIT]: "陷阱 -1",
}

export function ValueIterationLab() {
  const [slip, setSlip] = React.useState<number>(DEFAULT_SLIP)
  const [gamma, setGamma] = React.useState<number>(DEFAULT_GAMMA)
  const [sweep, setSweep] = React.useState<number>(DEFAULT_SWEEP)

  const mdp = React.useMemo(() => makeViGrid(slip), [slip])

  const viHistory = React.useMemo(
    () => valueIteration(mdp, gamma, MAX_SWEEPS, 1e-4),
    [mdp, gamma],
  )

  const piResult = React.useMemo(
    () => policyIteration(mdp, gamma),
    [mdp, gamma],
  )

  const v = viHistory.snapshots[sweep] ?? viHistory.snapshots[0]
  const delta = viHistory.deltas[sweep] ?? 0

  const greedyArrows = React.useMemo(
    () => (sweep > 0 ? greedy(mdp, v, gamma) : Array.from({ length: mdp.nS }, () => [])),
    [mdp, v, gamma, sweep],
  )

  const optimalArrows = React.useMemo(
    () => greedy(mdp, viHistory.snapshots[MAX_SWEEPS], gamma),
    [mdp, viHistory, gamma],
  )

  const activePath = React.useMemo(
    () => (sweep > 0 ? traceIntendedPath(mdp, greedyArrows, VI_START) : []),
    [mdp, greedyArrows, sweep],
  )

  const deltaPoints = React.useMemo(() => {
    const pts: [number, number][] = []
    for (let k = 1; k <= MAX_SWEEPS; k++) {
      pts.push([k, Math.max(viHistory.deltas[k], 1e-6)])
    }
    return pts
  }, [viHistory])

  const startActions = optimalArrows[VI_START] ?? []
  const takesDetour = startActions.includes(0) && !startActions.includes(1)
  const curStartActs = greedyArrows[VI_START] ?? []
  const curDetour = curStartActs.includes(0) && !curStartActs.includes(1)
  const curShortcut = curStartActs.includes(1) && !curStartActs.includes(0)
  const startActionLabel =
    curStartActs.length === 0
      ? "未定"
      : curDetour
        ? "上（绕路避险）"
        : curShortcut
          ? "右（贴边捷径）"
          : curStartActs.map((a) => ACTION_NAMES[a]).join(" / ")

  const handleReset = () => {
    setSlip(DEFAULT_SLIP)
    setGamma(DEFAULT_GAMMA)
    setSweep(DEFAULT_SWEEP)
  }

  const noteTone = sweep === 0 ? "neutral" : takesDetour ? "good" : "neutral"
  const noteText =
    sweep === 0
      ? "第 0 轮全部价值为 0，尚未规划策略。向右拖动扫描轮数 k，观察目标 +1 的正价值如何沿贝尔曼最优更新传回起点。"
      : takesDetour
        ? `当前滑动概率 slip = ${fixed(slip, 2)} 较高，如果贴着陷阱(-1)上方横穿捷径，向右走时有 ${fixed((slip / 2) * 100, 1)}% 的概率直接滑进陷阱。最优策略自动放弃 4 步捷径，改从起点向上走第 0 行的 6 步安全绕路避开陷阱。`
        : `当前滑动概率 slip = ${fixed(slip, 2)} 较低，滑落陷阱的期望代价小于多走 2 步的时间和折扣损失，最优策略直接从起点向右横穿 4 步捷径。把 slip 调高到 0.20–0.40，观察路线自动绕开陷阱。`

  return (
    <Lab
      title="5×5 风险网格：价值迭代与最优避险实验台"
      hint="拖动滑动概率 slip、折扣因子 γ 和扫描轮数 k，观察热力图、贪心箭头与橙色最优路线的切换。"
      onReset={handleReset}
    >
      <LabStage>
        <div className="grid grid-cols-1 items-center gap-4 @xl:grid-cols-2">
          <div className="flex flex-col items-center gap-2">
            <GridWorld
              rows={VI_GRID_ROWS}
              cols={VI_GRID_COLS}
              kinds={KINDS}
              labels={LABELS}
              values={v}
              valueDigits={2}
              arrows={greedyArrows}
              path={activePath}
              cellSize={58}
              ariaLabel="5×5 网格价值迭代热力图与最优策略箭头"
            />
            <div className="text-xs text-muted-foreground">
              起点在第 2 行第 1 列(s5)，每步 -0.04；目标 +1，陷阱 -1，橙线为起点出发的贪心路线。
            </div>
          </div>

          <Plot
            height={225}
            x={{ min: 1, max: MAX_SWEEPS, label: "价值迭代扫描轮数 k" }}
            y={{ min: 1e-5, max: 1.5, log: true, label: "max|ΔV|（对数刻度）" }}
            lines={[
              { y: 1e-4, color: trace.good, dashed: true, label: "收敛线 1e-4" },
              ...(sweep >= 1 ? [{ x: sweep, color: trace.policy, dashed: true }] : []),
            ]}
            markers={
              sweep >= 1
                ? [
                    {
                      x: sweep,
                      y: Math.max(delta, 1e-5),
                      label: `k=${sweep}`,
                      color: trace.value,
                    },
                  ]
                : []
            }
            series={[
              {
                points: deltaPoints,
                label: "每轮最大贝尔曼残差 max|ΔV|",
                color: trace.value,
              },
            ]}
          />
        </div>
      </LabStage>

      <LabControls columns={3}>
        <SliderField
          label="侧滑概率 slip"
          value={slip}
          onChange={setSlip}
          min={0}
          max={0.5}
          step={0.05}
          color={trace.loss}
        />

        <SliderField
          label={<>折扣因子 <Tex>{"\\gamma"}</Tex></>}
          value={gamma}
          onChange={setGamma}
          min={0.5}
          max={0.99}
          step={0.01}
          color={trace.policy}
        />

        <SliderField
          label={<>扫描轮数 <Tex>{"k"}</Tex></>}
          value={sweep}
          onChange={setSweep}
          min={0}
          max={MAX_SWEEPS}
          step={1}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label="VI 收敛所需轮数"
          value={`${viHistory.convergedAt} 轮`}
          color={trace.value}
          sub={`策略迭代仅需 ${piResult.iterations} 轮策略改进`}
        />
        <Readout
          label="起点价值 Vₖ(s5)"
          value={v[VI_START] >= 0 ? `+${fixed(v[VI_START], 3)}` : fixed(v[VI_START], 3)}
          color={v[VI_START] >= 0 ? trace.good : trace.loss}
        />
        <Readout
          label="起点贪心动作"
          value={startActionLabel}
          color={curDetour ? trace.good : curShortcut ? trace.reward : trace.ref}
        />
        <Readout
          label="当前 max|ΔV|"
          value={sweep === 0 ? "初始全 0" : fixed(delta, 4)}
          color={delta < 1e-4 && sweep > 0 ? trace.good : trace.ref}
        />
      </LabReadouts>

      <LabNote tone={noteTone}>{noteText}</LabNote>
    </Lab>
  )
}
