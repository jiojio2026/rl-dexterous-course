# RL · 灵巧手抓握交互式课程（`rl_leason`）

**[在线开始学习 →](https://jiojio2026.github.io/rl-dexterous-course/)**

参考 [Ohmwork](https://github.com/linjiejim/ohmwork) 的课程架构与写作契约构建的强化学习课程：一边用**可拖动参数的交互式网页实验**建立直觉，一边用**可独立运行的 Python / PyTorch 脚本**真跑训练，最终目标是从最基础的原理出发，训练一个**机器人灵巧手抓握模型**。

- 架构复盘见 [docs/OHMWORK_REVIEW.md](docs/OHMWORK_REVIEW.md)
- 写课与组件规范见 [docs/AUTHORING.md](docs/AUTHORING.md)
- 开发、测试与加课流程见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)
- 视觉 token 与学科配色语义见 [docs/DESIGN.md](docs/DESIGN.md)

## 课程大纲（6 阶段 · 32 节课）

当前第一版已完整编写并跑通**第 1 至第 3 阶段（共 18 节课 + 18 个 Python 脚本）**；第 4 至第 6 阶段（14 节课）已全部登记进 `src/curriculum/curriculum.ts` 目录中，页面可正常访问并展示规划摘要。

| 阶段 | 状态 | 章节 | 讲什么 |
| --- | --- | --- | --- |
| **第一阶段 · 强化学习的基本问题** | 已上线（6 课） | 问题与术语（4）· 价值与规划（2） | 智能体循环、多臂老虎机、MDP、折扣回报、贝尔曼方程、价值迭代与策略迭代 |
| **第二阶段 · 从经验中学习** | 已上线（6 课） | 表格方法（3）· 函数近似与深度强化学习（3） | 蒙特卡洛、TD(0)、Q-learning 与 SARSA、RBF 线性近似、MLP、DQN 与高维离散动作爆炸 |
| **第三阶段 · 策略优化** | 已上线（6 课） | 策略梯度（4）· 连续控制（2） | REINFORCE、基线与 GAE、Actor-Critic、PPO 裁剪目标、高斯策略与 tanh 压缩、向量化环境与观测归一化实战 |
| **第四阶段 · 机器人与仿真** | 规划中（5 课） | 物理仿真基础（3）· 机器人控制与接触（2） | 刚体时间步与接触、MuJoCo 与 MJCF 建模、正运动学与雅可比、PD 动作空间、摩擦锥与力闭合 |
| **第五阶段 · 灵巧手抓握** | 规划中（5 课） | 抓握任务与训练（5） | 搭三指抓握环境、奖励塑形与防作弊、CPU 上 PPO 训三指手抓方块、课程学习与域随机化、失败模式归因 |
| **第六阶段 · 走向真机** | 规划中（4 课） | 规模化训练与真机部署（4） | GPU 千环境并行（MJX / Isaac Lab）、Shadow/Allegro/LEAP 灵巧手、非对称 Actor-Critic 与师生蒸馏、Sim-to-Real 安全部署 |

## 快速开始：网页交互课

需要 Node.js 20+（推荐 22 / 24）：

```bash
npm install
npm run dev      # 默认启动在 http://localhost:5280
```

网页内置**右侧问题记录栏**（快捷键 `⌘J` / `Ctrl+J` 开关）：支持按课记录卡点、选中课文划词一键「记为疑问」、随堂小题答错后一键记入、写复盘结论并标记「已搞懂」，以及一键导出为 Markdown；侧栏底部支持手动切换浅色 / 深色外观。

运行类型检查、全部课程冒烟测试、纯数学模型测试、设计守卫与生产构建：

```bash
npx tsc --noEmit
npm test
npm run build
```

## 快速开始：Python 训练轨道

Python 脚本集中在 `python/` 下，采用 CleanRL 风格单文件组织，方便从头读完并在 CPU 上直接复现。详细脚本目录见 [python/README.md](python/README.md)。

```bash
# PyTorch 请按机器是否有 GPU 参照 pytorch.org 安装；其余依赖：
pip3 install --user -r python/requirements.txt

# 跑单元测试与全章 --quick 冒烟
cd python && python3 -m pytest -q

# 运行单节课脚本（结果图输出到 python/out/）
python3 -m lessons.intro.bandits
python3 -m lessons.approx.dqn
python3 -m lessons.pg.ppo --env CartPole-v1
python3 -m lessons.continuous.ppo_continuous
```

## 算力分工建议（CPU → 5070 笔记本 → 4090 48GB 台式机）

灵巧手训练在不同学习阶段对硬件的需求差异很大，不必一上来就折腾大型 GPU 集群：

| 阶段 / 任务 | 推荐机器 | 理由与最佳实践 |
| --- | --- | --- |
| **第 1–3 阶段（原理、CartPole、Pendulum）** | 任意多核 CPU | 状态维度低、网络小（64×64 或 128×128 MLP），PyTorch CPU 几十秒即可收敛；排查梯度与实现 bug 反而比 GPU 更直接 |
| **第 4–5 阶段前期（MJCF 建模、三指手调试、可视回放）** | **RTX 5070 笔记本** | 适合本地交互式 MuJoCo 渲染窗口调试接触、微调奖励权重、快速跑 8–32 个 CPU/GPU 环境做小规模验证 |
| **第 5 阶段后期与第 6 阶段（Shadow/Allegro/LEAP + 域随机化）** | **RTX 4090 48GB 台式机** | 20+ 自由度多指接触与大规模域随机化需要数千万至上亿交互步。48GB 显存适合用 **MuJoCo Playground / MJX**（或 **Isaac Lab**）一次性并行 2048–8192 个物理环境，把按天计的训练压到十几分钟，同时留足显存放特权观测和非对称 Critic |

## 第 4–6 阶段路线图

1. **物理建模打底（第四阶段）**：从单刚体与库仑摩擦讲起，亲手写一份带位置执行器和指尖接触传感器的 MJCF 手部模型，把「PD 目标角 vs 力矩控制」与「力闭合」讲透。
2. **CPU 跑通简化灵巧手（第五阶段）**：先用 9 自由度三指手在 CPU 多进程 MuJoCo 里练通「接近 → 接触 → 抬起 → 稳住」整条奖励塑形、课程学习与失败模式排错闭环。
3. **GPU 规模化与真机落地（第六阶段）**：把同一套 PPO 思想迁移到 MJX / MuJoCo Playground 与 Isaac Lab，换上 Shadow / Allegro / LEAP 等真实手部模型，加入非对称 Actor-Critic（Critic 看物体精确位姿与接触力、Actor 只看本体与有限观测）、师生蒸馏与系统辨识，最终安全部署到真手。
