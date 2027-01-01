"""
对应课程：intro/bandits（多臂老虎机：探索与利用）
内容：复现 Sutton & Barto 图 2.2 的 10 臂测试台，对比纯贪心、ε-greedy、UCB 与乐观初值。
"""

from __future__ import annotations

import argparse
from typing import Sequence

from rlcourse.bandit import run_bandits
from rlcourse.plotting import COLORS, plt, save, setup_style


def main(argv: Sequence[str] | None = None) -> dict[str, tuple[float, float]]:
    parser = argparse.ArgumentParser(description="10 臂老虎机测试台对比实验")
    parser.add_argument("--quick", action="store_true", help="减少独立运行次数用于快速测试")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    runs = 40 if args.quick else 300
    steps = 400 if args.quick else 1000

    configs = [
        ("Greedy (eps=0)", dict(method="eps-greedy", epsilon=0.0), COLORS["ref"], "--"),
        ("eps-greedy (0.01)", dict(method="eps-greedy", epsilon=0.01), COLORS["second"], "-"),
        ("eps-greedy (0.1)", dict(method="eps-greedy", epsilon=0.1), COLORS["reward"], "-"),
        ("UCB (c=2)", dict(method="ucb", c=2.0), COLORS["policy"], "-"),
        ("Optimistic (Q0=5)", dict(method="optimistic", q0=5.0), COLORS["good"], "-"),
    ]

    results = {}
    print(f"=== intro/bandits (runs={runs}, steps={steps}, seed={args.seed}) ===")
    print(f"{'Method':<20} | {'Final Reward':>12} | {'Optimal Action':>14}")
    print("-" * 54)

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    xs = list(range(1, steps + 1))

    for label, kwargs, color, ls in configs:
        avg_r, opt_a = run_bandits(runs=runs, steps=steps, seed=args.seed, **kwargs)
        results[label] = (float(avg_r[-1]), float(opt_a[-1]))
        print(f"{label:<20} | {avg_r[-1]:12.3f} | {opt_a[-1] * 100:13.1f}%")
        ax1.plot(xs, avg_r, label=label, color=color, linestyle=ls, linewidth=1.8)
        ax2.plot(xs, opt_a * 100.0, label=label, color=color, linestyle=ls, linewidth=1.8)

    ax1.set_xlabel("Steps")
    ax1.set_ylabel("Average Reward")
    ax1.set_title("10-Armed Testbed: Average Reward")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Steps")
    ax2.set_ylabel("% Optimal Action")
    ax2.set_ylim(0, 100)
    ax2.set_title("10-Armed Testbed: Optimal Action")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "bandits", args.out)
    print(f"Saved plot -> {out_path}")
    return results


if __name__ == "__main__":
    main()
