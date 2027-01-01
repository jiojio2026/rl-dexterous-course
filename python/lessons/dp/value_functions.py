"""
对应课程：dp/value-functions（价值函数与贝尔曼方程）
内容：在 Sutton & Barto 例 4.1 的 4×4 网格上运行同步迭代策略评估，
对比等概率随机策略与「总往右下」策略，打印 4×4 价值表并保存热力图与收敛曲线。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.gridworld import SUTTON_4X4, policy_evaluation
from rlcourse.plotting import COLORS, plt, save, setup_style


def uniform_policy(s: int) -> list[float]:
    _ = s
    return [0.25, 0.25, 0.25, 0.25]


def down_right_policy(s: int) -> list[float]:
    """内部格各 0.5 向右/向下，右边界向下、下边界向右，确保 γ=1 时有限步抵达终点 15。"""
    r, c = divmod(s, 4)
    if r < 3 and c < 3:
        return [0.0, 0.5, 0.5, 0.0]
    if c == 3 and r < 3:
        return [0.0, 0.0, 1.0, 0.0]
    if r == 3 and c < 3:
        return [0.0, 1.0, 0.0, 0.0]
    return [0.0, 0.0, 0.0, 0.0]


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description="Sutton 4×4 网格策略评估")
    parser.add_argument("--quick", action="store_true", help="快速运行模式（保持收敛精度）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)
    _ = args.seed

    sweeps = 200
    gamma = 1.0

    uni_snaps, uni_deltas, uni_conv = policy_evaluation(SUTTON_4X4, uniform_policy, gamma, sweeps, tol=1e-4)
    dr_snaps, dr_deltas, dr_conv = policy_evaluation(SUTTON_4X4, down_right_policy, gamma, sweeps, tol=1e-4)

    v_uni = uni_snaps[-1].reshape(4, 4)
    v_dr = dr_snaps[-1].reshape(4, 4)

    print(f"=== dp/value-functions (SUTTON_4X4, gamma={gamma}, sweeps={sweeps}) ===")
    print(f"\n[Uniform Random Policy] converged at sweep {uni_conv} (tol=1e-4), final delta={uni_deltas[-1]:.2e}")
    for row in v_uni:
        print("  " + "  ".join(f"{val:7.2f}" for val in row))

    print(f"\n[Down-Right Policy] converged at sweep {dr_conv} (tol=1e-4), final delta={dr_deltas[-1]:.2e}")
    for row in v_dr:
        print("  " + "  ".join(f"{val:7.2f}" for val in row))

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # 左图：等概率随机策略收敛后的状态价值热力图
    im = ax1.imshow(v_uni, cmap="coolwarm", vmin=-24, vmax=0)
    for r in range(4):
        for c in range(4):
            s = r * 4 + c
            label = "T\n0.0" if s in (0, 15) else f"{v_uni[r, c]:.1f}"
            ax1.text(c, r, label, ha="center", va="center", fontsize=10, fontweight="bold", color="#111827")
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_title("Converged $V_\\pi(s)$ (Uniform Random, $\\gamma=1$)")
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # 右图：max|ΔV| 收敛曲线（对数纵轴）
    ks = np.arange(1, sweeps + 1)
    ax2.semilogy(ks, np.maximum(uni_deltas[1:], 1e-12), color=COLORS["value"], linewidth=2.0, label=f"Uniform (conv={uni_conv})")
    ax2.semilogy(ks, np.maximum(dr_deltas[1:], 1e-12), color=COLORS["good"], linewidth=2.0, label=f"Down-Right (conv={dr_conv})")
    ax2.axhline(1e-4, color=COLORS["ref"], linestyle="--", linewidth=1.2, label="tol = 1e-4")
    ax2.set_xlabel("Sweep $k$")
    ax2.set_ylabel(r"$\max_s |V_k(s) - V_{k-1}(s)|$")
    ax2.set_ylim(1e-6, 5)
    ax2.set_title("Iterative Policy Evaluation Convergence")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "value_functions", args.out)
    print(f"\nSaved plot -> {out_path}")

    return {
        "uniform_v": uni_snaps[-1],
        "down_right_v": dr_snaps[-1],
        "uniform_conv": uni_conv,
        "down_right_conv": dr_conv,
    }


if __name__ == "__main__":
    main()
