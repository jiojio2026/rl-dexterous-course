# Python 训练代码轨道

本目录存放与网页课程一一对应的可运行 Python 脚本。风格借鉴 CleanRL：除共用环境与画图工具放在 `rlcourse/` 外，每个算法都写成**单文件、可直接从头读完**的脚本，避免层层抽象掩盖强化学习的关键实现细节。

## 环境与注意事项

- **PyTorch**：本机已预装在 `~/.local`；若迁移到带 NVIDIA GPU 的 5070 / 4090 机器，请按 [pytorch.org](https://pytorch.org/get-started/locally/) 安装对应 CUDA 版本。
- **其他依赖**：`pip3 install --user -r requirements.txt`（包含 `numpy`、`matplotlib`、`gymnasium>=1.0`、`mujoco>=3.0`、`pytest`）。
- **不使用 `scipy`**：部分 Linux 系统自带的旧版 `scipy` 与 NumPy 2 不兼容，本目录所有代码均不依赖 `scipy`。
- **无头绘图与缓存**：`rlcourse/plotting.py` 自动启用 `Agg` 后端；当 `~/.config/matplotlib` 不可写时自动把 `MPLCONFIGDIR` 指向 `python/.mplcache`，图片统一输出到 `python/out/`。

## 公共命令行参数

所有课程脚本均支持以下参数：

- `--quick`：缩减迭代次数或总步数（保证 20 秒内跑完），用于快速验证与 `pytest` 冒烟。
- `--seed <int>`：固定随机种子，保证实验可复现。
- `--out <dir>`：指定输出图片目录（默认 `python/out/`）。

## 第 1–3 阶段脚本清单

在 `python/` 目录下运行：

```bash
# 运行全部单元测试与 --quick 冒烟
python3 -m pytest -q

# 第一阶段：问题与术语、价值与规划
python3 -m lessons.intro.what_is_rl
python3 -m lessons.intro.bandits
python3 -m lessons.intro.mdp
python3 -m lessons.intro.return_discount
python3 -m lessons.dp.value_functions
python3 -m lessons.dp.value_iteration

# 第二阶段：表格方法、函数近似与 DQN
python3 -m lessons.tabular.monte_carlo
python3 -m lessons.tabular.td_learning
python3 -m lessons.tabular.q_learning
python3 -m lessons.approx.function_approx
python3 -m lessons.approx.neural_nets
python3 -m lessons.approx.dqn                   # 支持 --no-replay --no-target 消融

# 第三阶段：策略梯度与连续控制 PPO
python3 -m lessons.pg.reinforce
python3 -m lessons.pg.baseline_gae
python3 -m lessons.pg.actor_critic
python3 -m lessons.pg.ppo --env CartPole-v1     # 同时支持 --env Pendulum-v1
python3 -m lessons.continuous.gaussian_policy
python3 -m lessons.continuous.ppo_continuous    # 默认 Pendulum-v1，也可加 --env InvertedPendulum-v5
```
