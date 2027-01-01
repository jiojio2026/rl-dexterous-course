import * as React from "react"
import {
  ControlField,
  GridWorld,
  Lab,
  LabControls,
  LabNote,
  LabReadouts,
  LabStage,
  Plot,
  Readout,
  SUTTON_4X4,
  Segmented,
  SliderField,
  Tex,
  fixed,
  policyEvaluation,
  trace,
  type CellKind,
} from "@/lab"
import { getEvalPolicy, type EvalPolicyKind } from "./model"

const MAX_SWEEPS = 200
const DEFAULT_SWEEP = 20
const DEFAULT_GAMMA = 1.0

const KINDS: Record<number, CellKind> = {
  0: "goal",
  15: "goal",
}

const LABELS: Record<number, string> = {
  0: "终点 0",
  15: "终点 0",
}

export function PolicyEvalLab() {
  const [policyKind, setPolicyKind] = React.useState<EvalPolicyKind>("uniform")
  const [gamma, setGamma] = React.useState<number>(DEFAULT_GAMMA)
  const [sweep, setSweep] = React.useState<number>(DEFAULT_SWEEP)

  const history = React.useMemo(
    () => policyEvaluation(SUTTON_4X4, getEvalPolicy(policyKind), gamma, MAX_SWEEPS, 1e-4),
    [policyKind, gamma],
  )

  const v = history.snapshots[sweep] ?? history.snapshots[0]
  const delta = history.deltas[sweep] ?? 0

  const deltaPoints = React.useMemo(() => {
    const pts: [number, number][] = []
    for (let k = 1; k <= MAX_SWEEPS; k++) {
      pts.push([k, Math.max(history.deltas[k], 1e-6)])
    }
    return pts
  }, [history])

  const handleReset = () => {
    setPolicyKind("uniform")
    setGamma(DEFAULT_GAMMA)
    setSweep(DEFAULT_SWEEP)
  }

  const converged = sweep >= history.convergedAt && delta < 1e-4
  const noteTone = sweep === 0 ? "neutral" : converged ? "good" : "neutral"

  const noteText =
    sweep === 0
      ? "第 0 轮全部状态价值初始化为 0。向右拖动扫描轮数 k，观察每步 -1 的代价如何通过贝尔曼期望方程传遍整个网格。"
      : policyKind === "uniform"
        ? converged
          ? `等概率随机策略在第 ${history.convergedAt} 轮达到收敛阈值（max|ΔV| < 1e-4）。当 γ = ${fixed(gamma, 2)} 时，第一行价值稳定在 [0, ${fixed(v[1], 1)}, ${fixed(v[2], 1)}, ${fixed(v[3], 1)}]${gamma === 1 ? "，与 Sutton & Barto 例 4.1 精确吻合" : ""}。`
          : `当前已完成第 ${sweep} 轮扫描，最大更新幅度 max|ΔV| = ${fixed(delta, 4)}。继续增大 k，等概率随机策略会因为四处乱逛需要一百多轮才彻底收敛。`
        : `「总往右下」策略只朝着右下角终点(15)前进，第 ${history.convergedAt} 轮就迅速收敛。注意左上终点旁的 s1 价值是 ${fixed(v[1], 1)}——策略评估只衡量给定策略的好坏，不会自动替它改走左边的近终点。`

  return (
    <Lab
      title="Sutton 4×4 网格策略评估实验台"
      hint="切换被评估策略与折扣因子 γ，拖动扫描轮数 k，观察 Vₖ(s) 热力图与最大变化量 max|ΔV| 的收敛过程。"
      onReset={handleReset}
    >
      <LabStage>
        <div className="grid grid-cols-1 items-center gap-4 @xl:grid-cols-2">
          <div className="flex flex-col items-center gap-2">
            <GridWorld
              rows={4}
              cols={4}
              kinds={KINDS}
              labels={LABELS}
              values={v}
              valueDigits={1}
              ariaLabel="Sutton 4×4 网格状态价值热力图"
            />
            <div className="text-xs text-muted-foreground">
              左上角(s0)与右下角(s15)为终止格，每步奖励 -1，无滑动。
            </div>
          </div>

          <Plot
            height={220}
            x={{ min: 1, max: MAX_SWEEPS, label: "扫描轮数 k" }}
            y={{ min: 1e-5, max: 2, log: true, label: "max|ΔV|（对数刻度）" }}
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
                label: "每轮最大价值变化 max|ΔV|",
                color: trace.value,
              },
            ]}
          />
        </div>
      </LabStage>

      <LabControls columns={3}>
        <ControlField label="待评估策略 π">
          <Segmented
            ariaLabel="待评估策略"
            value={policyKind}
            onValueChange={setPolicyKind}
            options={[
              { value: "uniform", label: "等概率随机" },
              { value: "down-right", label: "总往右下" },
            ]}
          />
        </ControlField>

        <SliderField
          label={<>折扣因子 <Tex>{"\\gamma"}</Tex></>}
          value={gamma}
          onChange={setGamma}
          min={0.5}
          max={1.0}
          step={0.05}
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
          label="当前 max|ΔV|"
          value={sweep === 0 ? "初始全 0" : fixed(delta, 4)}
          color={converged ? trace.good : trace.reward}
          sub={`收敛轮数：第 ${history.convergedAt} 轮`}
        />
        <Readout label="V(s1)（第 1 行第 2 列）" value={fixed(v[1], 2)} color={trace.value} />
        <Readout label="V(s2)（第 1 行第 3 列）" value={fixed(v[2], 2)} color={trace.value} />
        <Readout label="V(s3)（右上角）" value={fixed(v[3], 2)} color={trace.value} />
      </LabReadouts>

      <LabNote tone={noteTone}>{noteText}</LabNote>
    </Lab>
  )
}
