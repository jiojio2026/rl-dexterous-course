"""
对应课程：intro/mdp（马尔可夫决策过程）
内容：构造带墙与终点的 4×4 网格 MDP，打印关键状态动作对的理论转移概率表，
并通过蒙特卡洛采样 1000 次对比经验频率与理论转移概率 P(s' | s, a)。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.gridworld import ACTION_NAMES, ACTION_NAMES_ZH, GridMDP, make_grid, sample_step
from rlcourse.plotting import COLORS, plt, save, setup_style

MDP_WALLS = (5, 10)
MDP_GOAL = 15


def build_mdp(slip: float = 0.2) -> GridMDP:
    return make_grid(
        rows=4,
        cols=4,
        walls=MDP_WALLS,
        terminals={MDP_GOAL: 10.0},
        step_reward=-1.0,
        slip=slip,
        start=0,
    )


def sample_transition_freq(
    mdp: GridMDP,
    s: int,
    a: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[dict[int, float], dict[int, float], float]:
    """采样 n_samples 次，返回 (理论概率字典, 经验频率字典, 最大绝对误差)。"""
    dist = mdp.P(s, a)
    theo = {tr.s2: tr.p for tr in dist}
    counts = {tr.s2: 0 for tr in dist}
    for _ in range(n_samples):
        s2, _, _ = sample_step(mdp, s, a, rng)
        counts[s2] = counts.get(s2, 0) + 1
    emp = {s2: counts.get(s2, 0) / n_samples for s2 in theo}
    max_err = max(abs(emp[s2] - theo[s2]) for s2 in theo)
    return theo, emp, max_err


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="4×4 网格 MDP 转移表与蒙特卡洛采样对比")
    parser.add_argument("--quick", action="store_true", help="减少采样次数用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    n_samples = 300 if args.quick else 1000
    slip = 0.2
    mdp = build_mdp(slip=slip)
    rng = np.random.default_rng(args.seed)

    print(f"=== intro/mdp (4x4 grid, walls={MDP_WALLS}, goal={MDP_GOAL}, slip={slip}, N={n_samples}, seed={args.seed}) ===")
    key_pairs = [
        (6, 1, "s6 (1,2) + right"),
        (11, 2, "s11 (2,3) + down"),
        (0, 0, "s0 (0,0) + up"),
    ]

    for s, a, title in key_pairs:
        dist = sorted(mdp.P(s, a), key=lambda tr: (-tr.p, tr.s2))
        exp_r = sum(tr.p * tr.r for tr in dist)
        print(f"\n[{title} / 动作={ACTION_NAMES_ZH[a]}] E[R] = {exp_r:+.2f}")
        print(f"  {'s_next':<8} | {'coord':<7} | {'P(s2|s,a)':>10} | {'reward':>7} | {'done':<5}")
        print("  " + "-" * 48)
        for tr in dist:
            rc = mdp.state_to_rc(tr.s2)
            print(f"  s{tr.s2:<7d} | {str(rc):<7} | {tr.p:10.3f} | {tr.r:+7.1f} | {str(tr.done):<5}")

    # 重点对两个状态动作对画理论 vs 经验频率对比图
    plot_cases = [
        (6, 1, f"s6 + {ACTION_NAMES[1]} (wall bounce)"),
        (11, 2, f"s11 + {ACTION_NAMES[2]} (goal + double bounce)"),
    ]

    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    summary: dict[str, float] = {"n_samples": float(n_samples)}

    print(f"\n=== Monte Carlo Sampling (N={n_samples}) ===")
    for ax, (s, a, label) in zip(axes, plot_cases):
        theo, emp, max_err = sample_transition_freq(mdp, s, a, n_samples, rng)
        states = sorted(theo.keys(), key=lambda st: (-theo[st], st))
        theo_vals = [theo[st] for st in states]
        emp_vals = [emp[st] for st in states]
        x = np.arange(len(states))
        w = 0.36

        ax.bar(x - w / 2, theo_vals, width=w, color=COLORS["policy"], alpha=0.9, label="Theory P(s'|s,a)")
        ax.bar(x + w / 2, emp_vals, width=w, color=COLORS["reward"], alpha=0.85, label=f"Empirical (N={n_samples})")

        tick_labels = []
        for st in states:
            tag = "goal" if st == MDP_GOAL else ("stay" if st == s else "next")
            tick_labels.append(f"s{st}\n({tag})")
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Probability")
        ax.set_title(f"{label}\nmax error = {max_err:.3f}")
        ax.legend(fontsize=8)

        key = f"s{s}_a{a}_max_err"
        summary[key] = float(max_err)
        print(f"  {label:<36} | max |emp - theory| = {max_err:.4f}")

    fig.tight_layout()
    out_path = save(fig, "mdp", args.out)
    print(f"Saved plot -> {out_path}")
    return summary


if __name__ == "__main__":
    main()
