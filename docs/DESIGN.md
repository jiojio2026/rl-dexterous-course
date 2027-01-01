# 设计系统与颜色语义

本站的视觉规范参考 Ohmwork 的克制风格：平卡片、1 px 细线分隔、无装饰阴影、无 emoji，所有颜色由 `src/index.css` 统一管理并自动跟随系统的浅色 / 深色外观（`prefers-color-scheme`）。

## 唯一色源原则

`src/tests/design-guard.test.ts` 会扫描 `src/widgets`、`src/content`、`src/lab`、`src/kit` 下所有 `.ts` / `.tsx` / `.mdx` 文件，**禁止出现任何硬编码的十六进制色值、`rgb()` 或 `hsl()`**。

需要使用颜色时：

- **界面结构色**：使用 Tailwind 语义类（`bg-background`、`bg-sunken`、`bg-muted`、`text-foreground`、`text-muted-foreground`、`border`、`bg-accent`、`text-accent-foreground`）。
- **学科数据色**：从 `@/lab` 导入 `trace`，例如 `color={trace.value}`。
- **提示底色与边框**：在 `kit` 内部使用 `var(--surface-good|warn|bad|info)` 与 `var(--border-good|warn|bad|info)`。

## 学科数据颜色语义表

为了让读者跨章节形成肌肉记忆，同类物理或数学量在全站始终使用固定颜色（Python 绘图的 `rlcourse/plotting.py` 也保持同样配色）：

| Token | 导入名 | 浅色 / 深色色系 | 对应强化学习概念 |
| --- | --- | --- | --- |
| `--c-value` | `trace.value` | 蓝 | 状态价值 $V(s)$、动作价值 $Q(s, a)$、近似拟合曲线 |
| `--c-reward` | `trace.reward` | 橙 | 即时奖励 $R_t$、折扣回报 $G_t$、轨迹与智能体位置 |
| `--c-policy` | `trace.policy` | 紫 | 策略 $\pi(a \mid s)$、动作概率、转移箭头与探索率 |
| `--c-loss` | `trace.loss` | 红 | 误差、损失、TD 残差、陷阱、悬崖与发散警示 |
| `--c-good` | `trace.good` | 绿 | 最优策略、目标格、成功抓取、优势为正区域 |
| `--c-ref` | `trace.ref` | 灰 | 理论真值、纯贪心基线、未裁剪目标与参考虚线 |
| `--c-second` | `trace.second` | 青 | 多曲线对比时的第二条序列 |
| `--c-third` | `trace.third` | 粉 | 多曲线对比时的第三条序列 |
| `--c-fourth` | `trace.fourth` | 琥珀 | 多曲线对比时的第四条序列 |

## 实验卡片结构

每个交互实验使用 `<Lab>` 外框，内部分为四层并以 1 px 边框自然分隔，不在卡片内再嵌套带边框的卡片：

1. `<LabStage>`：下沉底色（`bg-sunken`），放 `<Plot>`、`<GridWorld>` 或自定义 SVG。
2. `<LabControls>`：基于 CSS 容器查询（`@container`）的控件网格，窄屏自动叠成一列。
3. `<LabReadouts>`：使用 `.tabular` 等宽数字对齐的实时读数条。
4. `<LabNote tone>`：根据当前状态输出一句明确结论，异常或越界时切换 `warn` 或 `bad`。
