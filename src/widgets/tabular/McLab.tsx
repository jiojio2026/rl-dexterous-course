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
  fixed,
  trace,
  useSeed,
} from "@/lab"
import {
  RANDOM_WALK_LABELS,
  TRUE_RANDOM_WALK_VALUES,
  runFirstVisitMc,
} from "./model"

const MAX_EPISODES = 500
const TRUE_POINTS: [number, number][] = TRUE_RANDOM_WALK_VALUES.map((v, i) => [i + 1, v])

function downsampleRms(rms: readonly number[], stride = 2): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i < rms.length; i += stride) {
    out.push([i + 1, rms[i]])
  }
  if ((rms.length - 1) % stride !== 0) {
    out.push([rms.length, rms[rms.length - 1]])
  }
  return out
}

export function McLab() {
  const [episodes, setEpisodes] = React.useState(50)
  const [seed, reseed] = useSeed(42)

  const history = React.useMemo(() => runFirstVisitMc(MAX_EPISODES, seed), [seed])
  const rmsPoints = React.useMemo(() => downsampleRms(history.rms, 2), [history])

  const idx = Math.min(MAX_EPISODES - 1, Math.max(0, episodes - 1))
  const curV = history.snapshots[idx]
  const curRms = history.rms[idx]
  const curReturn = history.episodeReturns[idx]
  const curLen = history.episodeLengths[idx]
  const curCounts = history.visitCounts[idx]

  const estPoints: [number, number][] = curV.map((v, i) => [i + 1, v])
  const stateMarkers = curV.map((v, i) => ({
    x: i + 1,
    y: v,
    label: RANDOM_WALK_LABELS[i],
    color: trace.value,
  }))

  const tone = episodes <= 15 ? "warn" : curRms <= 0.06 ? "good" : "neutral"
  const noteText =
    episodes <= 15
      ? `前 ${episodes} 个回合样本太少，单回合回报只有 0 或 1 两种极端取值，首次访问样本均值剧烈抖动（当前 RMS = ${fixed(curRms, 3)}），右侧或左侧边缘状态甚至还没被访问几次。`
      : curRms <= 0.06
        ? `跑满 ${episodes} 个回合后，5 个状态都积累了足够多的完整回报，首次访问样本均值（V ← V + (G − V)/N）稳步贴近真值直线 [0.17, 0.33, 0.50, 0.67, 0.83]，RMS 误差降到 ${fixed(curRms, 3)}。`
        : `第 ${episodes} 回合时估计曲线已显出左低右高的趋势（RMS = ${fixed(curRms, 3)}），但因为每回合回报是高方差的 0/1 采样，换一个种子会看到明显起伏；继续向右拉动回合数可观察收敛。`

  return (
    <Lab
      title="5 状态随机游走：首次访问蒙特卡洛（样本平均更新）"
      hint="每回合从中间状态 C 出发，等概率左/右移动；走出右端得 +1，走出左端得 0（γ = 1）。拖动回合数观察估值收敛。"
      onReset={() => setEpisodes(50)}
      actions={
        <Button onClick={reseed} aria-label="换一个种子">
          换一个种子
        </Button>
      }
    >
      <LabStage>
        <div className="mb-4 flex flex-wrap items-center justify-center gap-1.5 text-xs">
          <span className="rounded border bg-background px-2 py-1 text-muted-foreground">
            左端（0）
          </span>
          {RANDOM_WALK_LABELS.map((label, i) => (
            <React.Fragment key={label}>
              <span className="text-muted-foreground">—</span>
              <div
                className="flex flex-col items-center rounded border bg-background px-2.5 py-1"
                style={i === 2 ? { borderColor: trace.value } : undefined}
              >
                <span className="font-semibold text-foreground">
                  {label}
                  {i === 2 ? "（起点）" : ""}
                </span>
                <span className="tabular font-semibold" style={{ color: trace.value }}>
                  {fixed(curV[i], 2)}
                </span>
                <span className="tabular text-muted-foreground">
                  真值 {fixed(TRUE_RANDOM_WALK_VALUES[i], 2)} · N={curCounts[i]}
                </span>
              </div>
            </React.Fragment>
          ))}
          <span className="text-muted-foreground">—</span>
          <span
            className="rounded border bg-background px-2 py-1 font-medium"
            style={{ color: trace.good }}
          >
            右端（+1）
          </span>
        </div>

        <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
          <Plot
            height={220}
            x={{ min: 1, max: 5, label: "状态（1=A, 2=B, 3=C, 4=D, 5=E）" }}
            y={{ min: 0, max: 1, label: "状态价值 V(s)" }}
            series={[
              { points: TRUE_POINTS, label: "真值 V*(s)", color: trace.ref, dashed: true },
              {
                points: estPoints,
                label: `首次访问 MC（第 ${episodes} 回合）`,
                color: trace.value,
              },
            ]}
            markers={stateMarkers}
            ariaLabel="5 状态随机游走蒙特卡洛估值与真值对比"
          />
          <Plot
            height={220}
            x={{ min: 1, max: MAX_EPISODES, label: "回合数" }}
            y={{ min: 0, max: 0.6, label: "RMS 误差" }}
            series={[
              { points: rmsPoints, label: "首次访问 MC RMS 误差", color: trace.loss },
            ]}
            lines={[{ x: episodes, color: trace.ref, dashed: true }]}
            markers={[
              {
                x: episodes,
                y: curRms,
                label: fixed(curRms, 3),
                color: trace.value,
              },
            ]}
            ariaLabel="首次访问蒙特卡洛 RMS 误差随回合数变化曲线"
          />
        </div>
      </LabStage>

      <LabControls columns={1}>
        <SliderField
          label="回合数"
          value={episodes}
          onChange={setEpisodes}
          min={1}
          max={MAX_EPISODES}
          step={1}
          color={trace.value}
        />
      </LabControls>

      <LabReadouts>
        <Readout label="当前回合" value={`${episodes} / ${MAX_EPISODES}`} />
        <Readout label="当前 RMS 误差" value={fixed(curRms, 3)} color={trace.loss} />
        <Readout
          label={`第 ${episodes} 回合结果`}
          value={`G = ${curReturn}（${curLen} 步）`}
          color={curReturn > 0 ? trace.good : trace.ref}
        />
        <Readout label="更新公式" value="首次访问 1/N(s)" color={trace.value} />
        <Readout label="随机种子" value={`${seed}`} />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
