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
  SwitchField,
  Tex,
  clamp,
  fixed,
  trace,
} from "@/lab"
import {
  MAX_GD_STEPS,
  TARGET_LOSS,
  quadraticContours,
  runQuadraticGD,
} from "./model"

const DEFAULT_LR = 0.004
const DEFAULT_NORM = false

const SVG_W = 340
const SVG_H = 240
const PAD_L = 44
const PAD_R = 16
const PAD_T = 14
const PAD_B = 34
const WORLD_SPAN = 2.4

function formatLr(v: number): string {
  if (!Number.isFinite(v)) return "—"
  if (v < 0.01) return fixed(v, 4)
  if (v < 0.1) return fixed(v, 3)
  return fixed(v, 2)
}

export function ObsNormLab() {
  const [normalized, setNormalized] = React.useState(DEFAULT_NORM)
  const [lr, setLr] = React.useState(DEFAULT_LR)

  const run = React.useMemo(() => runQuadraticGD(lr, normalized, MAX_GD_STEPS), [lr, normalized])
  const contours = React.useMemo(() => quadraticContours(normalized), [normalized])
  const clipId = React.useId()

  // 等比例坐标映射，使同心圆呈正圆、400 倍峡谷呈真实长宽比
  const plotW = SVG_W - PAD_L - PAD_R
  const plotH = SVG_H - PAD_T - PAD_B
  const scale = Math.min(plotW, plotH) / (2 * WORLD_SPAN)
  const cx = PAD_L + plotW / 2
  const cy = PAD_T + plotH / 2
  const toX = (w1: number) => cx + clamp(w1, -50, 50) * scale
  const toY = (w2: number) => cy - clamp(w2, -50, 50) * scale

  const pathD = React.useMemo(() => {
    return run.points
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${toX(p.w1).toFixed(2)} ${toY(p.w2).toFixed(2)}`)
      .join(" ")
  }, [run.points, scale, cx, cy])

  const lossSeries = React.useMemo<[number, number][]>(
    () => run.points.map((p) => [p.step, clamp(Math.max(p.loss, 1e-5), 1e-5, 1e4)]),
    [run.points],
  )

  const firstPt = run.points[0]
  const lastPt = run.points[run.points.length - 1]
  const trajColor = run.diverged ? trace.loss : trace.reward

  const tone = run.diverged
    ? "bad"
    : run.convergedStep !== null
      ? "good"
      : normalized
        ? "neutral"
        : "warn"

  const noteText = run.diverged
    ? `学习率 η = ${formatLr(lr)} 超过了当前稳定上限 ${fixed(run.maxStableLr, 3)}，梯度在陡峭的关节速度方向反复过冲并迅速发散。打开「观测归一化」后，稳定上限会扩大 400 倍至 2.0。`
    : run.convergedStep !== null
      ? `${normalized ? "观测归一化将等高线变成同心圆" : "当前学习率落在稳定区间内"}：仅用 ${run.convergedStep} 步即达到目标损失（≤ ${TARGET_LOSS}），轨迹沿梯度径直指向最优点。`
      : normalized
        ? `观测归一化已经把条件数从 400 降到 1，等高线变为同心圆且彻底消除了锯齿震荡；现在可以把学习率大胆提高到 0.1 至 0.5，观察十几步内快速收敛。`
        : `未归一化时特征尺度相差 20 倍（条件数 κ = 400），等高线被压成窄长峡谷：η 稍大就在陡壁（Δw₂）剧烈锯齿震荡甚至发散，η 调小则在平坦方向（Δw₁）走满 ${MAX_GD_STEPS} 步依然距最优点很远。`

  const ticks = [-2, -1, 0, 1, 2]

  return (
    <Lab
      title="观测归一化与病态损失地形实验台"
      hint="对比未归一化（角度 ~1 rad、速度 ~20 rad/s，条件数 400）与归一化（条件数 1）下的梯度下降轨迹。"
      onReset={() => {
        setNormalized(DEFAULT_NORM)
        setLr(DEFAULT_LR)
      }}
    >
      <LabStage>
        <div className="grid grid-cols-1 gap-4 @xl:grid-cols-2">
          <div className="w-full">
            <div className="mb-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-3.5" style={{ backgroundColor: trace.value }} />
                <span>损失等高线</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-3.5" style={{ backgroundColor: trajColor }} />
                <span>{run.diverged ? "发散轨迹（已截断）" : "梯度下降轨迹"}</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: trace.good }}
                />
                <span>最优点 (0, 0)</span>
              </span>
            </div>

            <svg
              viewBox={`0 0 ${SVG_W} ${SVG_H}`}
              role="img"
              aria-label="二维损失函数等高线与梯度下降轨迹"
              className="block h-[220px] w-full select-none"
            >
              <defs>
                <clipPath id={clipId}>
                  <rect x={PAD_L} y={PAD_T} width={plotW} height={plotH} />
                </clipPath>
              </defs>

              {ticks.map((t) => {
                const px = toX(t)
                const py = toY(t)
                const inX = px >= PAD_L && px <= PAD_L + plotW
                const inY = py >= PAD_T && py <= PAD_T + plotH
                return (
                  <g key={`grid-${t}`}>
                    {inX && (
                      <>
                        <line
                          x1={px}
                          y1={PAD_T}
                          x2={px}
                          y2={PAD_T + plotH}
                          stroke="var(--border-c)"
                          strokeWidth={t === 0 ? 1.2 : 0.8}
                          strokeOpacity={t === 0 ? 0.9 : 0.55}
                        />
                        <text
                          x={px}
                          y={PAD_T + plotH + 14}
                          textAnchor="middle"
                          fontSize={10.5}
                          fill="var(--muted-fg)"
                          className="tabular"
                        >
                          {t}
                        </text>
                      </>
                    )}
                    {inY && (
                      <>
                        <line
                          x1={PAD_L}
                          y1={py}
                          x2={PAD_L + plotW}
                          y2={py}
                          stroke="var(--border-c)"
                          strokeWidth={t === 0 ? 1.2 : 0.8}
                          strokeOpacity={t === 0 ? 0.9 : 0.55}
                        />
                        <text
                          x={PAD_L - 6}
                          y={py + 3.5}
                          textAnchor="end"
                          fontSize={10.5}
                          fill="var(--muted-fg)"
                          className="tabular"
                        >
                          {t}
                        </text>
                      </>
                    )}
                  </g>
                )
              })}

              <g clipPath={`url(#${clipId})`}>
                {contours.map((c, idx) => (
                  <ellipse
                    key={`c-${idx}`}
                    cx={cx}
                    cy={cy}
                    rx={Math.min(c.rx * scale, 2000)}
                    ry={Math.min(c.ry * scale, 2000)}
                    fill="none"
                    stroke={trace.value}
                    strokeWidth={1.1}
                    strokeOpacity={0.48}
                  />
                ))}

                <path
                  d={pathD}
                  fill="none"
                  stroke={trajColor}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />

                {run.points.slice(1, 20).map((p) => (
                  <circle
                    key={`pt-${p.step}`}
                    cx={toX(p.w1)}
                    cy={toY(p.w2)}
                    r={2.1}
                    fill={trajColor}
                  />
                ))}

                <circle
                  cx={toX(firstPt.w1)}
                  cy={toY(firstPt.w2)}
                  r={4.2}
                  fill={trace.policy}
                  stroke="var(--bg)"
                  strokeWidth={1.5}
                />

                <circle
                  cx={cx}
                  cy={cy}
                  r={4.2}
                  fill={trace.good}
                  stroke="var(--bg)"
                  strokeWidth={1.5}
                />

                {!run.diverged && (
                  <circle
                    cx={toX(lastPt.w1)}
                    cy={toY(lastPt.w2)}
                    r={3.5}
                    fill={trace.reward}
                    stroke="var(--bg)"
                    strokeWidth={1.2}
                  />
                )}
              </g>

              <rect
                x={PAD_L}
                y={PAD_T}
                width={plotW}
                height={plotH}
                fill="none"
                stroke="var(--border-c)"
                strokeWidth={1}
              />

              <text
                x={PAD_L + plotW / 2}
                y={SVG_H - 5}
                textAnchor="middle"
                fontSize={11.5}
                fill="var(--muted-fg)"
              >
                关节角权重误差 Δw₁
              </text>
              <text
                x={12}
                y={PAD_T + plotH / 2}
                textAnchor="middle"
                fontSize={11.5}
                fill="var(--muted-fg)"
                transform={`rotate(-90 12 ${PAD_T + plotH / 2})`}
              >
                速度权重误差 Δw₂
              </text>
            </svg>
          </div>

          <Plot
            height={220}
            x={{ min: 0, max: MAX_GD_STEPS, label: "梯度下降步数" }}
            y={{ min: 1e-4, max: 1e4, log: true, label: "二次损失 L" }}
            ariaLabel="梯度下降损失变化曲线"
            lines={[{ y: TARGET_LOSS, label: "目标 1e-3", color: trace.good, dashed: true }]}
            series={[
              {
                points: lossSeries,
                label: normalized ? "归一化后损失" : "未归一化损失",
                color: trajColor,
              },
            ]}
          />
        </div>
      </LabStage>

      <LabControls columns={2}>
        <SwitchField
          label="观测归一化"
          hint="开启后将特征 x₁、x₂ 标准化到零均值、单位方差"
          checked={normalized}
          onChange={setNormalized}
        />

        <SliderField
          label={
            <>
              学习率 <Tex>{"\\eta"}</Tex>（对数刻度）
            </>
          }
          value={lr}
          onChange={setLr}
          min={1e-4}
          max={1}
          log
          format={formatLr}
          color={trace.reward}
        />
      </LabControls>

      <LabReadouts>
        <Readout
          label="收敛所需步数"
          value={
            run.diverged
              ? "发散"
              : run.convergedStep !== null
                ? `${run.convergedStep} 步`
                : `超过 ${MAX_GD_STEPS} 步`
          }
          color={run.diverged ? trace.loss : run.convergedStep !== null ? trace.good : trace.reward}
          sub={`目标损失 ≤ ${TARGET_LOSS}`}
        />
        <Readout
          label="最终损失"
          value={
            run.diverged
              ? "发散截断"
              : run.finalLoss < 1e-3
                ? run.finalLoss.toExponential(1)
                : fixed(run.finalLoss, 3)
          }
          color={run.diverged ? trace.loss : trace.value}
        />
        <Readout
          label={
            <>
              特征条件数 <Tex>{"\\kappa(H)"}</Tex>
            </>
          }
          value={`${Math.round(run.conditionNumber)}`}
          color={normalized ? trace.good : trace.loss}
          sub={`稳定上限 η < ${fixed(run.maxStableLr, 3)}`}
        />
      </LabReadouts>

      <LabNote tone={tone}>{noteText}</LabNote>
    </Lab>
  )
}
