"""
对应课程：tabular/monte-carlo（蒙特卡洛：用完整回合估价值）
内容：在 Sutton & Barto 例 6.2 的 5 状态随机游走上实现首次访问蒙特卡洛（样本平均更新），
打印各状态估计值与真值对比表，并绘制估值收敛图与 RMS 误差曲线。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.plotting import COLORS, plt, save, setup_style
from rlcourse.tabular import (
    RANDOM_WALK_LABELS,
    RANDOM_WALK_STATES,
    TRUE_RANDOM_WALK_VALUES,
    rms_error,
    sample_random_walk_episode,
)


def first_visit_mc(
    episodes: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """运行首次访问蒙特卡洛（增量样本平均），返回 (snapshots, rms_history, visit_counts)。"""
    rng = np.random.default_rng(seed)
    v = np.full(RANDOM_WALK_STATES, 0.5, dtype=np.float64)
    counts = np.zeros(RANDOM_WALK_STATES, dtype=np.int64)

    snapshots = np.zeros((episodes, RANDOM_WALK_STATES), dtype=np.float64)
    rms_hist = np.zeros(episodes, dtype=np.float64)

    for ep in range(episodes):
        states, reward = sample_random_walk_episode(rng)
        seen: set[int] = set()
        for s in states:
            if s in seen:
                continue
            seen.add(s)
            counts[s] += 1
            v[s] += (reward - v[s]) / counts[s]
        snapshots[ep] = v
        rms_hist[ep] = rms_error(v)

    return snapshots, rms_hist, counts


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description="5 状态随机游走：首次访问蒙特卡洛")
    parser.add_argument("--quick", action="store_true", help="缩减回合数用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="输出图片目录")
    args = parser.parse_args(argv)

    episodes = 200 if args.quick else 500
    snapshots, rms_hist, counts = first_visit_mc(episodes=episodes, seed=args.seed)
    final_v = snapshots[-1]
    final_rms = float(rms_hist[-1])

    print(f"=== tabular/monte-carlo (episodes={episodes}, seed={args.seed}) ===")
    print(f"{'State':<6} | {'Est V(s)':>10} | {'True V*(s)':>10} | {'Abs Err':>10} | {'Visits':>8}")
    print("-" * 56)
    for i, label in enumerate(RANDOM_WALK_LABELS):
        truth = float(TRUE_RANDOM_WALK_VALUES[i])
        est = float(final_v[i])
        print(f"{label:<6} | {est:10.4f} | {truth:10.4f} | {abs(est - truth):10.4f} | {int(counts[i]):8d}")
    print(f"Final RMS Error: {final_rms:.4f}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    x_states = np.arange(RANDOM_WALK_STATES)
    ax1.plot(
        x_states,
        TRUE_RANDOM_WALK_VALUES,
        color=COLORS["ref"],
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markersize=4,
        label="True V*(s)",
    )
    checkpoints = [
        (min(10, episodes), COLORS["fourth"], "10 ep"),
        (min(50, episodes), COLORS["second"], "50 ep"),
        (episodes, COLORS["value"], f"{episodes} ep"),
    ]
    for ep_mark, color, lbl in checkpoints:
        ax1.plot(
            x_states,
            snapshots[ep_mark - 1],
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=4.5,
            label=f"First-visit MC ({lbl})",
        )
    ax1.set_xticks(x_states)
    ax1.set_xticklabels(RANDOM_WALK_LABELS)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("State")
    ax1.set_ylabel("Estimated Value V(s)")
    ax1.set_title("5-State Random Walk: Value Estimates")
    ax1.legend(fontsize=8)

    xs_ep = np.arange(1, episodes + 1)
    ax2.plot(xs_ep, rms_hist, color=COLORS["loss"], linewidth=1.8, label="First-visit MC RMS")
    ax2.scatter([episodes], [final_rms], color=COLORS["value"], zorder=4, s=36)
    ax2.set_xlabel("Episodes")
    ax2.set_ylabel("RMS Error")
    ax2.set_ylim(0.0, max(0.5, float(np.max(rms_hist)) * 1.1))
    ax2.set_title("First-Visit MC Convergence")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "monte_carlo", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "final_v": final_v,
        "final_rms": final_rms,
        "true_v": TRUE_RANDOM_WALK_VALUES.copy(),
    }


if __name__ == "__main__":
    main()
