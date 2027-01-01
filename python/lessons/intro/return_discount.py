"""
对应课程：intro/return-discount（回报与折扣）
内容：用倒推递推 G_t = r_t + γ G_{t+1} 计算各时刻折扣回报，
并绘制「近处 +1（第 3 步）vs 远处 +10（第 30 步）」的 G_0(γ) 交点图与折现权重衰减曲线。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.plotting import COLORS, plt, save, setup_style

NEAR_VS_FAR_CROSSOVER = float(0.1 ** (1.0 / 27.0))


def compute_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """倒推递推计算所有时刻的折扣回报：G_t = r_t + gamma * G_{t+1}。"""
    n = len(rewards)
    returns = np.zeros(n, dtype=np.float64)
    running = 0.0
    for t in range(n - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def make_presets() -> dict[str, list[float]]:
    goal = [-1.0] * 9 + [10.0]
    near = [0.0] * 30
    near[2] = 1.0  # 第 3 步 (k=2)
    far = [0.0] * 30
    far[29] = 10.0  # 第 30 步 (k=29)
    continuing = [1.0] * 40
    return {"goal": goal, "near": near, "far": far, "continuing": continuing}


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="折扣回报倒推计算与近远偏好交点实验")
    parser.add_argument("--quick", action="store_true", help="缩减曲线采样点用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)
    _ = args.seed  # 本实验为确定性数学计算

    presets = make_presets()
    demo_gammas = [0.5, 0.8, 0.9, 0.918, 0.95, 0.99]

    print(f"=== intro/return-discount (crossover gamma* = 0.1^(1/27) = {NEAR_VS_FAR_CROSSOVER:.6f}) ===")
    print(f"{'gamma':>6} | {'1/(1-g)':>8} | {'Goal G0':>8} | {'Near G0':>8} | {'Far G0':>8} | {'Preference':<10}")
    print("-" * 64)

    for g in demo_gammas:
        g_goal = compute_returns(presets["goal"], g)[0]
        g_near = compute_returns(presets["near"], g)[0]
        g_far = compute_returns(presets["far"], g)[0]
        pref = "Far +10" if g_far > g_near else "Near +1"
        print(f"{g:6.3f} | {1.0 / (1.0 - g):8.1f} | {g_goal:+8.3f} | {g_near:8.3f} | {g_far:8.3f} | {pref:<10}")

    # 展示一条 3 步序列 [-1, -1, +10] 在 gamma=0.9 下的倒推全过程
    sample_r = [-1.0, -1.0, 10.0]
    sample_g = compute_returns(sample_r, 0.9)
    print(f"\nBackward recursion demo r={sample_r}, gamma=0.9 -> G={np.round(sample_g, 3).tolist()}")

    n_pts = 80 if args.quick else 250
    gammas = np.linspace(0.75, 0.999, n_pts)
    near_curve = np.array([compute_returns(presets["near"], float(g))[0] for g in gammas])
    far_curve = np.array([compute_returns(presets["far"], float(g))[0] for g in gammas])

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # 左图：近处 +1 vs 远处 +10 交点图
    ax1.plot(gammas, near_curve, color=COLORS["reward"], linewidth=2.0, label="Near +1 (step 3): $\\gamma^2$")
    ax1.plot(gammas, far_curve, color=COLORS["value"], linewidth=2.0, label="Far +10 (step 30): $10\\gamma^{29}$")
    cross_y = NEAR_VS_FAR_CROSSOVER**2
    ax1.axvline(NEAR_VS_FAR_CROSSOVER, color=COLORS["ref"], linestyle="--", linewidth=1.2)
    ax1.scatter([NEAR_VS_FAR_CROSSOVER], [cross_y], color=COLORS["good"], zorder=5, s=45)
    ax1.annotate(
        f"$\\gamma^* \\approx {NEAR_VS_FAR_CROSSOVER:.3f}$",
        xy=(NEAR_VS_FAR_CROSSOVER, cross_y),
        xytext=(0.82, 3.2),
        arrowprops={"arrowstyle": "->", "color": COLORS["good"]},
        fontsize=9,
        color=COLORS["good"],
    )
    ax1.set_xlabel("Discount factor $\\gamma$")
    ax1.set_ylabel("Initial return $G_0(\\gamma)$")
    ax1.set_title("Near (+1 at step 3) vs Far (+10 at step 30)")
    ax1.legend(fontsize=8)

    # 右图：不同 gamma 的权重衰减曲线 gamma^k
    ks = np.arange(40)
    for g, col in ((0.8, COLORS["loss"]), (0.9, COLORS["reward"]), (0.95, COLORS["policy"]), (0.99, COLORS["value"])):
        ax2.plot(ks, g**ks, color=col, linewidth=1.8, label=f"$\\gamma={g}$ (H={1 / (1 - g):.0f})")
    ax2.set_xlabel("Step delay $k$")
    ax2.set_ylabel("Discount weight $\\gamma^k$")
    ax2.set_title("Discount Weight Decay over Horizon")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "return_discount", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "crossover": NEAR_VS_FAR_CROSSOVER,
        "near_090": float(compute_returns(presets["near"], 0.90)[0]),
        "far_090": float(compute_returns(presets["far"], 0.90)[0]),
        "near_095": float(compute_returns(presets["near"], 0.95)[0]),
        "far_095": float(compute_returns(presets["far"], 0.95)[0]),
        "sample_g0": float(sample_g[0]),
    }


if __name__ == "__main__":
    main()
