"""
对应课程：continuous/gaussian-policy（连续动作：高斯策略与 tanh 压缩）
内容：用 PyTorch torch.distributions.Normal 实现 tanh 有界压缩高斯与数值稳定的
雅可比对数概率修正，验证解析压缩密度积分等于 1 且与蒙特卡洛采样频率一致。
"""

from __future__ import annotations

import argparse
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from rlcourse.plotting import COLORS, plt, save, setup_style

JOINT_MIN = -0.3
JOINT_MAX = 1.6


def squashed_log_prob_torch(
    u: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
) -> torch.Tensor:
    """用 torch.distributions.Normal 计算带数值稳定雅可比修正的 log p(tanh(u))。"""
    std = torch.exp(log_std)
    dist = Normal(mu, std)
    log_prob_u = dist.log_prob(u)
    # 数值稳定恒等式：log(1 - tanh(u)^2) = 2 * (ln(2) - u - softplus(-2u))
    log_det_jacobian = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return log_prob_u - log_det_jacobian


def squashed_log_prob_direct(u: np.ndarray, mu: float, log_std: float) -> np.ndarray:
    """直接套用解析密度公式 log N(u | mu, std^2) - log(1 - tanh(u)^2)。"""
    std = math.exp(log_std)
    z = (u - mu) / std
    log_normal = -0.5 * z * z - math.log(std * math.sqrt(2.0 * math.pi))
    a = np.tanh(u)
    one_minus_a2 = np.clip((1.0 - np.abs(a)) * (1.0 + np.abs(a)), 1e-15, None)
    return log_normal - np.log(one_minus_a2)


def squashed_pdf_numpy(a: np.ndarray, mu: float, log_std: float) -> np.ndarray:
    """计算压缩后动作密度 p(a) = N(atanh(a) | mu, sigma^2) / (1 - a^2)。"""
    std = math.exp(log_std)
    a_arr = np.asarray(a, dtype=np.float64)
    out = np.zeros_like(a_arr)
    mask = np.abs(a_arr) < (1.0 - 1e-12)
    valid = a_arr[mask]
    u = np.arctanh(valid)
    pdf_u = np.exp(-0.5 * ((u - mu) / std) ** 2) / (std * math.sqrt(2.0 * math.pi))
    out[mask] = pdf_u / ((1.0 - np.abs(valid)) * (1.0 + np.abs(valid)))
    return out


def integrate_squashed_pdf(mu: float, log_std: float, steps: int = 2000) -> float:
    """直接在动作空间 a ∈ (-1, 1) 上用边界加密梯形公式积分检验 ∫ p(a) da ≈ 1。"""
    t = np.linspace(-11.0, 11.0, steps + 1)
    a_grid = np.tanh(t)
    p_grid = squashed_pdf_numpy(a_grid, mu, log_std)
    return float(np.trapezoid(p_grid, a_grid))


def map_action_to_joint(a: np.ndarray | float, low: float = JOINT_MIN, high: float = JOINT_MAX) -> np.ndarray | float:
    return low + 0.5 * (a + 1.0) * (high - low)


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(description="高斯策略与 tanh 压缩雅可比修正验证")
    parser.add_argument("--quick", action="store_true", help="减少蒙特卡洛样本数用于快速测试")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_samples = 8_000 if args.quick else 60_000
    cases = [
        ("Moderate (mu=0.5, log_std=-0.3)", 0.5, -0.3),
        ("Wide / Bimodal (mu=0.0, log_std=0.7)", 0.0, 0.7),
        ("Saturated (mu=2.0, log_std=-0.3)", 2.0, -0.3),
    ]

    print(f"=== continuous/gaussian_policy (samples={n_samples}, seed={args.seed}) ===")
    print(f"{'Case':<38} | {'Integral':>8} | {'Max LP Err':>10} | {'Sat >0.95':>9} | {'Joint Mean':>10}")
    print("-" * 88)

    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    results: dict[str, dict[str, float]] = {}

    a_plot = np.concatenate(
        [
            np.linspace(-0.995, -0.92, 40, endpoint=False),
            np.linspace(-0.92, 0.92, 200, endpoint=False),
            np.linspace(0.92, 0.995, 41),
        ]
    )

    for ax, (label, mu, log_std) in zip(axes, cases):
        std = math.exp(log_std)
        mu_t = torch.tensor(mu, dtype=torch.float64)
        log_std_t = torch.tensor(log_std, dtype=torch.float64)
        dist = Normal(mu_t, torch.exp(log_std_t))

        u_samples = dist.rsample((n_samples,))
        a_samples = torch.tanh(u_samples)

        # 用 torch 稳定公式与解析公式核对对数概率
        u_check = torch.linspace(-4.0, 4.0, 200, dtype=torch.float64)
        lp_torch = squashed_log_prob_torch(u_check, mu_t, log_std_t).numpy()
        lp_direct = squashed_log_prob_direct(u_check.numpy(), mu, log_std)
        max_lp_err = float(np.max(np.abs(lp_torch - lp_direct)))

        integral = integrate_squashed_pdf(mu, log_std)
        a_np = a_samples.numpy()
        sat_rate = float(np.mean(np.abs(a_np) > 0.95))
        joint_mean = float(map_action_to_joint(float(np.mean(a_np))))

        results[label] = {
            "integral": integral,
            "max_log_prob_err": max_lp_err,
            "saturation_rate": sat_rate,
            "joint_mean_rad": joint_mean,
        }
        print(
            f"{label:<38} | {integral:8.4f} | {max_lp_err:10.2e} | "
            f"{sat_rate * 100:8.1f}% | {joint_mean:7.3f} rad"
        )

        # 绘制蒙特卡洛直方图 + 解析压缩密度 + 未压缩高斯参考
        ax.hist(
            a_np,
            bins=50,
            range=(-1.0, 1.0),
            density=True,
            color=COLORS["policy"],
            alpha=0.28,
            label="MC samples a=tanh(u)",
        )
        p_a = np.minimum(squashed_pdf_numpy(a_plot, mu, log_std), 4.5)
        p_u = np.exp(-0.5 * ((a_plot - mu) / std) ** 2) / (std * math.sqrt(2.0 * math.pi))
        ax.plot(a_plot, p_a, color=COLORS["policy"], linewidth=2.0, label="Analytical p(a)")
        ax.plot(a_plot, p_u, color=COLORS["ref"], linestyle="--", linewidth=1.4, label="Unsquashed N(u)")
        ax.axvspan(-1.0, -0.95, color=COLORS["loss"], alpha=0.10)
        ax.axvspan(0.95, 1.0, color=COLORS["loss"], alpha=0.10)
        ax.set_xlim(-1.02, 1.02)
        ax.set_ylim(0, min(4.6, max(1.2, float(np.max(p_a)) * 1.15)))
        ax.set_title(f"{label}\nsat={sat_rate * 100:.1f}%, E[q]={joint_mean:.2f} rad", fontsize=9.5)
        ax.set_xlabel("Action a in (-1, 1)")
        if ax is axes[0]:
            ax.set_ylabel("Density")
            ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out_path = save(fig, "gaussian_policy", args.out)
    print(f"Saved plot -> {out_path}")
    return results


if __name__ == "__main__":
    main()
