# 课程编写规范

本规范改编自 Ohmwork 的编写契约，结合强化学习与机器人灵巧手抓握的教学特点做了调整。一节课包含三个部分：

- 课程正文：`src/content/<章 id>/<课 slug>.mdx`
- 交互组件：`src/widgets/<章 id>/<组件名>Lab.tsx`（本章独有的纯数学算法放 `src/widgets/<章 id>/model.ts`）
- Python 脚本：`python/lessons/<章 id>/<slug_下划线>.py`（附 `python/tests/test_<章 id>.py`）

标题、摘要、难度和阅读时长由页面从 `src/curriculum/curriculum.ts` 读取，**MDX 里不要写一级标题，也不要写 frontmatter**。

## 一节课的结构

```mdx
import { SomeLab } from "@/widgets/<章 id>/SomeLab"

开头一段：直接点明这节课解决什么问题，为什么重要。不寒暄。

## 第一个核心概念

先给画面和直觉，再给数学公式；每个公式后面紧跟一个带真实数字的算例。

<SomeLab />

实验之后用两三句话点破「刚才看到了什么」。

<Quiz
  question="……"
  options={["……", "……", "……"]}
  answer={1}
  explain="……"
/>

## 放到灵巧手上

把这个概念对应到机器人灵巧手抓握任务里：它决定状态、动作、奖励、仿真还是算法选型中的哪一块。

## 动手跑代码

说明如何运行本课对应的 Python 脚本：

```bash
cd python && python3 -m lessons.<章 id>.<slug_下划线>
```

交代终端会打印什么、生成的图像保存在 `python/out/` 的哪个文件里，以及如何加 `--quick` 快速验证。

## 小结

- 三到五条，每条一句话，提炼可以立刻带走的结论。
```

### 硬性要求

- 每节课至少 **1 个 `<Lab>`** 交互组件，至少 **2 个 `<Quiz>`**，最后一个二级标题必须是 `## 小结`。
- 正文控制在 **900–1800 个汉字**，内容扎实但不冗长。
- 先直觉后公式；每条核心公式后配一个带具体数字的手算例子。
- 关键结论和对比尽量放进表格与小结，方便复习时快速扫读。
- 技术事实以 Sutton & Barto《Reinforcement Learning: An Introduction》（第 2 版）、Schulman 等人的 GAE（2015）与 PPO（2017）、Mnih 等人的 DQN（2015）、OpenAI 的 Dactyl（2018 / 2019）为准。拿不准的数值和结论不要写。

### 语气与格式

- 直接、口语化、短句。不用「让我们」「首先……其次……」「值得注意的是」等套话，不用感叹号，不用 emoji。
- 术语第一次出现时加粗并附英文，例如：**马尔可夫决策过程**（Markov Decision Process, MDP）；之后保持同一称呼。
- 中文与英文、数字之间加空格；物理量数字和单位之间加空格（如 `20 rad/s`、`0.01 s`）；百分号与度数不加空格（如 `95%`、`30°`）。
- 全角中文标点，引号统一用「」。

### MDX 语法注意事项

- 正文里的 `{`、`}`、`<` 会被 MDX 当作 JSX 表达式或标签。需要写出这些字符时放入行内代码、数学公式，或改用中文表述（写「小于 0.1」比写「< 0.1」更安全）。
- KaTeX 公式里的花括号不受影响（如 `$Q_{t+1}(a)$` 合法）；行内公式用 `$...$`，独立公式用 `$$` 各占一行。
- `<Note>`、`<Tip>`、`<Warn>`、`<Figure>`、`<Quiz>` 等自定义组件的开闭标签各占一行，不要缩进。
- Markdown 表格单元格里不要出现未转义的竖线 `|`（例如条件概率在表格中改写为 `P(s' | s, a)` 时应写进 `$P(s' \mid s, a)$` 并用 `\mid`）。

## 交互组件规范

组件全部为 React 函数组件（TypeScript），统一从 `@/lab` 导入工具零件与颜色变量。

```tsx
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
```

### 设计原则

- **一个组件只讲一件事**：核心控件保持在 2–4 个，拖动后主画面和读数立即给出明确因果反馈。
- **模型是真的**：所有数据由真实算法和公式计算，不摆拍。核心算法抽到 `model.ts` 或 `src/lab/rl/`，并配单元测试。
- **确定性种子**：所有随机实验都通过 `useSeed` + `mulberry32` 驱动，并提供「换一个种子」按钮，确保结果可复现又可观察随机方差。
- **预计算 + 进度滑块**：涉及多回合或多步训练的实验，在 `useMemo` 里把整段训练轨迹算完并存下关键快照，用「训练到第 k 回合 / 步」滑块让读者任意前后拖动，避免定时器失控。
- **性能预算**：默认参数下计算耗时应小于 50 ms，滑块推至两端时小于 300 ms，避免测试超时或拖动卡顿。
- **边界安全**：滑块推到最小值和最大值、按钮反复点击时，绝不出现 `NaN`、`Infinity`、`undefined` 或 SVG 非法坐标。
- **解释状态**：`<LabNote>` 随当前状态动态给出结论；参数越界或发散时切换 `tone="warn"` 或 `tone="bad"`。

### 颜色规范

严禁在组件代码里写十六进制色值、`rgb()` 或 `hsl()`（设计守卫测试会拦截）。所有数据颜色统一从 `trace` 取值：

| 变量 | 颜色 | 学科含义 |
| --- | --- | --- |
| `trace.value` | 蓝 | 状态价值 $V$、动作价值 $Q$、正向估计 |
| `trace.reward` | 橙 | 即时奖励 $R$、回报 $G$、收益曲线 |
| `trace.policy` | 紫 | 策略 $\pi$、动作概率、采样分布 |
| `trace.loss` | 红 | 误差、损失、TD 误差、负向惩罚与陷阱 |
| `trace.good` | 绿 | 最优值、成功、目标区域 |
| `trace.ref` | 灰 | 基准线、真值参考、贪心对照 |
| `trace.second` / `third` / `fourth` | 青 / 粉 / 琥珀 | 多曲线对比时的辅助序列 |

## Python 代码轨道规范

- 单文件、可读性优先（CleanRL 风格），只把环境和绘图工具放到 `python/rlcourse/` 复用，算法主体直接写在 `python/lessons/<章>/<slug_下划线>.py` 中，方便从头读到尾。
- 文件开头用中文 docstring 写明对应的课程与核心内容。
- 提供 `main(argv=None)` 入口，使用 `argparse` 支持 `--quick`、`--seed`、`--out` 参数。
- 运行结束后在终端打印简明结果表，并把核心图保存到 `python/out/`。
- `--quick` 模式必须在 20 秒内跑完，供 `pytest` 冒烟调用。
- 不依赖 `scipy`（避免与 NumPy 2 冲突）；画图统一通过 `rlcourse.plotting`（内部设置非交互 `Agg` 后端与可写的 `MPLCONFIGDIR`）。

## 提交前检查

```bash
npx tsc --noEmit
npx vitest run src/tests/lessons.test.tsx -t "<章 id>/"
npx vitest run src/tests/models-<章 id>.test.ts
npx vitest run src/tests/design-guard.test.ts
cd python && python3 -m pytest -q tests/test_<章 id>.py
```
