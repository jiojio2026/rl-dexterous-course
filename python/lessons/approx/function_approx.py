"""
对应课程：approx/function-approx（从表格到函数：特征与线性近似）
内容：实现 Sutton & Barto 例 9.1 的 1000 状态随机游走 + 10 组状态聚合半梯度 TD(0)，
     对比动态规划真实状态价值与聚合近似价值，并保存拟合与学习曲线图。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.approx import (
    RandomWalk1000,
    compute_random_walk_true_values,
    state_aggregation_group,
)
from rlcourse.plotting import COLORS, plt, save, setup_style


def run_semi_gradient_td0(
    episodes: int = 3000,
    alpha: float = 0.015,
    n_groups: int = 10,
    seed: int = 42,
    true_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]]]:
    """在 1000 状态随机游走上运行带状态聚合的半梯度 TD(0)。"""
    env = RandomWalk1000(n_states=1000, max_step=100)
    rng = np.random.default_rng(seed)
    weights = np.zeros(n_groups, dtype=np.float64)
    group_size = env.n_states // n_groups
    rmse_history: list[tuple[int, float]] = []
    eval_every = max(1, episodes // 50)

    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        while not done:
            g = state_aggregation_group(s, env.n_states, n_groups)
            s_next, reward, done = env.step(rng)
            if done:
                target = reward
            else:
                g_next = state_aggregation_group(s_next, env.n_states, n_groups)
                target = reward + weights[g_next]
            # 状态聚合的特征为 one-hot 向量，半梯度 TD(0) 只更新当前分组权重
            weights[g] += alpha * (target - weights[g])
            s = s_next

        if true_values is not None and (ep % eval_every == 0 or ep == episodes or ep == 1):
            approx_vals = np.repeat(weights, group_size)
            rmse = float(np.sqrt(np.mean((approx_vals - true_values) ** 2)))
            rmse_history.append((ep, rmse))

    approx_values = np.repeat(weights, group_size)
    return weights, approx_values, rmse_history


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="Sutton 例 9.1：1000 状态随机游走状态聚合半梯度 TD(0)")
    parser.add_argument("--quick", action="store_true", help="减少回合数用于快速冒烟测试")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.015)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    episodes = args.episodes if args.episodes is not None else (600 if args.quick else 3000)
    n_groups = 10
    group_size = 100

    true_values = compute_random_walk_true_values(n_states=1000, max_step=100)
    weights, approx_values, rmse_history = run_semi_gradient_td0(
        episodes=episodes,
        alpha=args.alpha,
        n_groups=n_groups,
        seed=args.seed,
        true_values=true_values,
    )

    rmse = float(np.sqrt(np.mean((approx_values - true_values) ** 2)))
    best_piecewise = np.repeat(
        [float(np.mean(true_values[g * group_size : (g + 1) * group_size])) for g in range(n_groups)],
        group_size,
    )
    best_rmse = float(np.sqrt(np.mean((best_piecewise - true_values) ** 2)))

    print(f"=== approx/function-approx (episodes={episodes}, alpha={args.alpha}, seed={args.seed}) ===")
    print(f"{'Group':>5} | {'States':>11} | {'True Mean V':>11} | {'TD(0) Approx':>12} | {'Abs Error':>9}")
    print("-" * 60)
    for g in range(n_groups):
        lo = g * group_size + 1
        hi = (g + 1) * group_size
        true_mean = float(np.mean(true_values[lo - 1 : hi]))
        est = float(weights[g])
        print(f"{g + 1:5d} | {lo:4d} - {hi:4d} | {true_mean:11.4f} | {est:12.4f} | {abs(est - true_mean):9.4f}")
    print("-" * 60)
    print(f"Overall RMSE = {rmse:.4f}  (10-bin piecewise constant lower bound = {best_rmse:.4f})")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    states = np.arange(1, 1001)

    ax1.plot(states, true_values, label="True value v_pi(s)", color=COLORS["ref"], linestyle="--", linewidth=1.8)
    ax1.step(states, approx_values, where="mid", label="Semi-gradient TD(0) (10 groups)", color=COLORS["value"], linewidth=2.0)
    ax1.set_xlabel("State s (1 .. 1000)")
    ax1.set_ylabel("Value Estimate")
    ax1.set_title("1000-State Random Walk: State Aggregation")
    ax1.legend(fontsize=8.5)

    eps_x = [p[0] for p in rmse_history]
    rmse_y = [p[1] for p in rmse_history]
    ax2.plot(eps_x, rmse_y, label="TD(0) RMSE", color=COLORS["loss"], linewidth=1.9)
    ax2.axhline(best_rmse, label=f"10-bin lower bound ({best_rmse:.3f})", color=COLORS["good"], linestyle="--", linewidth=1.4)
    ax2.set_xlabel("Episodes")
    ax2.set_ylabel("RMSE vs True Value")
    ax2.set_title("Semi-gradient TD(0) Convergence")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = save(fig, "function_approx", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "rmse": rmse,
        "best_piecewise_rmse": best_rmse,
        "episodes": float(episodes),
    }


if __name__ == "__main__":
    main()
