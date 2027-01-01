"""
对应课程：tabular/td-learning（时序差分：边走边学）
内容：复现 Sutton & Barto 图 6.2 右，在 5 状态随机游走上比较不同学习率 α 下
TD(0) 与常步长蒙特卡洛（Constant-α MC）的 RMS 误差收敛曲线。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.plotting import COLORS, plt, save, setup_style
from rlcourse.tabular import (
    RANDOM_WALK_STATES,
    rms_error,
    sample_random_walk_episode,
)


def run_td_vs_mc(
    alpha: float,
    episodes: int = 100,
    runs: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """在同一随机游走轨迹流上对比 TD(0) 与常步长 MC，返回 (td_rms, mc_rms)。"""
    rng = np.random.default_rng(seed)
    td_rms_sum = np.zeros(episodes + 1, dtype=np.float64)
    mc_rms_sum = np.zeros(episodes + 1, dtype=np.float64)
    init_v = np.full(RANDOM_WALK_STATES, 0.5, dtype=np.float64)
    init_rms = rms_error(init_v)

    for _ in range(runs):
        v_td = init_v.copy()
        v_mc = init_v.copy()
        td_rms_sum[0] += init_rms
        mc_rms_sum[0] += init_rms

        for ep in range(1, episodes + 1):
            states, reward = sample_random_walk_episode(rng)
            n = len(states)

            # TD(0)：每走一步立刻自举更新
            for t in range(n):
                s = states[t]
                target = v_td[states[t + 1]] if t + 1 < n else reward
                v_td[s] += alpha * (target - v_td[s])

            # 常步长 MC（Sutton 式 6.1）：回合结束后用实际回报 G 更新所经各步
            for s in states:
                v_mc[s] += alpha * (reward - v_mc[s])

            td_rms_sum[ep] += rms_error(v_td)
            mc_rms_sum[ep] += rms_error(v_mc)

    return td_rms_sum / runs, mc_rms_sum / runs


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="5 状态随机游走：TD(0) vs 常步长 MC")
    parser.add_argument("--quick", action="store_true", help="减少独立运行次数用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="输出图片目录")
    args = parser.parse_args(argv)

    episodes = 100
    runs = 30 if args.quick else 100

    td_configs = [
        (0.05, COLORS["second"], "-"),
        (0.10, COLORS["value"], "-"),
        (0.15, COLORS["policy"], "-"),
    ]
    mc_configs = [
        (0.01, COLORS["fourth"], "--"),
        (0.02, COLORS["reward"], "--"),
        (0.03, COLORS["third"], "--"),
        (0.04, COLORS["loss"], "--"),
        (0.10, COLORS["ref"], ":"),
    ]

    results: dict[str, float] = {}
    setup_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    xs = np.arange(0, episodes + 1)

    print(f"=== tabular/td-learning (episodes={episodes}, runs={runs}, seed={args.seed}) ===")
    print(f"{'Method':<16} | {'Alpha':>6} | {'Ep-100 RMS':>10}")
    print("-" * 40)

    for alpha, color, ls in td_configs:
        td_rms, _ = run_td_vs_mc(alpha=alpha, episodes=episodes, runs=runs, seed=args.seed)
        key = f"td_{alpha:.2f}"
        results[key] = float(td_rms[-1])
        print(f"{'TD(0)':<16} | {alpha:6.2f} | {td_rms[-1]:10.4f}")
        ax.plot(xs, td_rms, color=color, linestyle=ls, linewidth=2.0, label=f"TD(0) alpha={alpha:.2f}")

    for alpha, color, ls in mc_configs:
        _, mc_rms = run_td_vs_mc(alpha=alpha, episodes=episodes, runs=runs, seed=args.seed)
        key = f"mc_{alpha:.2f}"
        results[key] = float(mc_rms[-1])
        print(f"{'Constant-a MC':<16} | {alpha:6.2f} | {mc_rms[-1]:10.4f}")
        ax.plot(xs, mc_rms, color=color, linestyle=ls, linewidth=1.7, label=f"MC alpha={alpha:.2f}")

    ax.set_xlabel("Walks / Episodes")
    ax.set_ylabel("Empirical RMS Error (averaged over states)")
    ax.set_ylim(0.0, 0.28)
    ax.set_title("5-State Random Walk: TD(0) vs Constant-alpha MC (Sutton Fig. 6.2)")
    ax.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "td_learning", args.out)
    print(f"Saved plot -> {out_path}")
    return results


if __name__ == "__main__":
    main()
