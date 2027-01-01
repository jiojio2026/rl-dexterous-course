"""
对应课程：tabular/q-learning（Q-learning 与 SARSA）
内容：复现 Sutton & Barto 例 6.6 的 4×12 悬崖行走，对比同策略 SARSA 与异策略 Q-learning
的在线学习曲线与贪心路径差异。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.plotting import COLORS, plt, save, setup_style
from rlcourse.tabular import (
    CLIFF_ACTIONS,
    CLIFF_CELLS,
    CLIFF_COLS,
    CLIFF_GOAL,
    CLIFF_ROWS,
    CLIFF_START,
    CLIFF_STATES,
    cliff_state_to_rc,
    cliff_step,
    eps_greedy_action,
    extract_cliff_greedy_path,
    moving_average,
)


def train_sarsa(
    episodes: int = 500,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    max_steps: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """同策略 SARSA 控制：返回 (q_table, episode_returns)。"""
    rng = np.random.default_rng(seed)
    q = np.zeros((CLIFF_STATES, CLIFF_ACTIONS), dtype=np.float64)
    returns = np.zeros(episodes, dtype=np.float64)

    for ep in range(episodes):
        s = CLIFF_START
        a = eps_greedy_action(q, s, epsilon, rng)
        ep_ret = 0.0

        for _ in range(max_steps):
            s2, r, done, _ = cliff_step(s, a)
            ep_ret += r
            if done:
                q[s, a] += alpha * (r - q[s, a])
                break
            a2 = eps_greedy_action(q, s2, epsilon, rng)
            q[s, a] += alpha * (r + gamma * q[s2, a2] - q[s, a])
            s, a = s2, a2

        returns[ep] = ep_ret

    return q, returns


def train_q_learning(
    episodes: int = 500,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    max_steps: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """异策略 Q-learning 控制：返回 (q_table, episode_returns)。"""
    rng = np.random.default_rng(seed)
    q = np.zeros((CLIFF_STATES, CLIFF_ACTIONS), dtype=np.float64)
    returns = np.zeros(episodes, dtype=np.float64)

    for ep in range(episodes):
        s = CLIFF_START
        ep_ret = 0.0

        for _ in range(max_steps):
            a = eps_greedy_action(q, s, epsilon, rng)
            s2, r, done, _ = cliff_step(s, a)
            ep_ret += r
            target = r if done else r + gamma * float(np.max(q[s2]))
            q[s, a] += alpha * (target - q[s, a])
            s = s2
            if done:
                break

        returns[ep] = ep_ret

    return q, returns


def _plot_cliff_paths(ax, sarsa_path: list[int], q_path: list[int]) -> None:
    for r in range(CLIFF_ROWS):
        for c in range(CLIFF_COLS):
            s = r * CLIFF_COLS + c
            if s in CLIFF_CELLS:
                face = COLORS["loss"]
                alpha = 0.28
            elif s == CLIFF_GOAL:
                face = COLORS["good"]
                alpha = 0.28
            elif s == CLIFF_START:
                face = COLORS["ref"]
                alpha = 0.22
            else:
                face = "white"
                alpha = 1.0
            rect = plt.Rectangle((c, CLIFF_ROWS - 1 - r), 1, 1, facecolor=face, alpha=alpha, edgecolor="#cbd5e1")
            ax.add_patch(rect)

    ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(11.5, 0.5, "G", ha="center", va="center", fontsize=10, fontweight="bold", color=COLORS["good"])
    ax.text(6.0, 0.5, "CLIFF (-100)", ha="center", va="center", fontsize=9, fontweight="bold", color=COLORS["loss"])

    def to_xy(path: list[int], dy: float) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for s in path:
            r, c = cliff_state_to_rc(s)
            xs.append(c + 0.5)
            ys.append(CLIFF_ROWS - 1 - r + 0.5 + dy)
        return xs, ys

    sx, sy = to_xy(sarsa_path, 0.08)
    qx, qy = to_xy(q_path, -0.08)
    ax.plot(sx, sy, color=COLORS["good"], linewidth=2.4, marker="o", markersize=4, label=f"SARSA ({len(sarsa_path) - 1} steps)")
    ax.plot(qx, qy, color=COLORS["value"], linewidth=2.2, linestyle="--", marker="s", markersize=3.8, label=f"Q-learning ({len(q_path) - 1} steps)")

    ax.set_xlim(0, CLIFF_COLS)
    ax.set_ylim(0, CLIFF_ROWS)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Learned Greedy Paths (4x12 Cliff Walking)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.5)


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description="4×12 悬崖行走：SARSA vs Q-learning")
    parser.add_argument("--quick", action="store_true", help="减少独立运行次数用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="输出图片目录")
    args = parser.parse_args(argv)

    episodes = 500
    runs = 10 if args.quick else 50
    alpha = 0.5
    epsilon = 0.1

    sarsa_ret_sum = np.zeros(episodes, dtype=np.float64)
    q_ret_sum = np.zeros(episodes, dtype=np.float64)
    rep_sarsa_q: np.ndarray | None = None
    rep_q_q: np.ndarray | None = None

    for i in range(runs):
        run_seed = args.seed + i * 97
        qs, rs = train_sarsa(episodes=episodes, alpha=alpha, epsilon=epsilon, seed=run_seed)
        qq, rq = train_q_learning(episodes=episodes, alpha=alpha, epsilon=epsilon, seed=run_seed + 10007)
        sarsa_ret_sum += rs
        q_ret_sum += rq
        if i == 0:
            rep_sarsa_q = qs
            rep_q_q = qq

    sarsa_avg = sarsa_ret_sum / runs
    q_avg = q_ret_sum / runs

    assert rep_sarsa_q is not None and rep_q_q is not None
    sarsa_path, sarsa_ok, _ = extract_cliff_greedy_path(rep_sarsa_q)
    q_path, q_ok, _ = extract_cliff_greedy_path(rep_q_q)

    sarsa_late = float(np.mean(sarsa_avg[-100:]))
    q_late = float(np.mean(q_avg[-100:]))
    sarsa_steps = len(sarsa_path) - 1
    q_steps = len(q_path) - 1

    print(f"=== tabular/q-learning (episodes={episodes}, runs={runs}, eps={epsilon}, alpha={alpha}, seed={args.seed}) ===")
    print(f"{'Algorithm':<12} | {'Late-100 Return':>15} | {'Greedy Steps':>12} | {'Reached Goal':>12}")
    print("-" * 60)
    print(f"{'SARSA':<12} | {sarsa_late:15.2f} | {sarsa_steps:12d} | {str(sarsa_ok):>12}")
    print(f"{'Q-learning':<12} | {q_late:15.2f} | {q_steps:12d} | {str(q_ok):>12}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.05, 1.35]})

    xs = np.arange(1, episodes + 1)
    ax1.plot(xs, moving_average(sarsa_avg, 10), color=COLORS["good"], linewidth=1.9, label="SARSA (on-policy)")
    ax1.plot(xs, moving_average(q_avg, 10), color=COLORS["value"], linewidth=1.9, label="Q-learning (off-policy)")
    ax1.set_xlabel("Episodes")
    ax1.set_ylabel("Sum of Rewards per Episode")
    ax1.set_ylim(-100, 0)
    ax1.set_title(f"Cliff Walking Online Return ({runs}-run avg)")
    ax1.legend(fontsize=8.5)

    _plot_cliff_paths(ax2, sarsa_path, q_path)

    fig.tight_layout()
    out_path = save(fig, "q_learning", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "sarsa_late_return": sarsa_late,
        "q_late_return": q_late,
        "sarsa_path_steps": sarsa_steps,
        "q_path_steps": q_steps,
        "sarsa_reached_goal": sarsa_ok,
        "q_reached_goal": q_ok,
    }


if __name__ == "__main__":
    main()
