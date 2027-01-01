"""
对应课程：pg/baseline-gae（基线、优势函数与 GAE）
内容：
1. 验证策略梯度减去状态基线后的无偏性与方差抛物线缩减效应。
2. 在已知真实价值的随机马尔可夫链上，定量测量 GAE 随 λ ∈ [0, 1] 的偏差²、方差与总 MSE 权衡。
图像保存到 python/out/baseline_gae.png。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.pg import compute_gae
from rlcourse.plotting import COLORS, plt, save, setup_style


def run_baseline_experiment(n_samples: int, seed: int) -> dict[str, object]:
    """2 动作策略 π(a1)=0.3, π(a2)=0.7，均值 [10, 8]，标准正态噪声。"""
    rng = np.random.default_rng(seed)
    p0 = 0.3
    means = np.array([10.0, 8.0])
    actions = (rng.random(n_samples) >= p0).astype(int)
    rewards = means[actions] + rng.normal(0.0, 1.0, size=n_samples)
    scores = np.where(actions == 0, 1.0 - p0, -p0)

    true_grad = p0 * (1.0 - p0) * (means[0] - means[1])
    mean_r = float(np.mean(rewards))
    b_opt_emp = float(np.sum(rewards * scores**2) / np.sum(scores**2))

    bs = np.linspace(-4.0, 16.0, 81)
    grad_means = np.empty_like(bs)
    grad_vars = np.empty_like(bs)
    for i, b in enumerate(bs):
        g = (rewards - b) * scores
        grad_means[i] = float(np.mean(g))
        grad_vars[i] = float(np.var(g))

    def eval_b(b: float) -> tuple[float, float]:
        g = (rewards - b) * scores
        return float(np.mean(g)), float(np.var(g))

    return {
        "bs": bs,
        "grad_means": grad_means,
        "grad_vars": grad_vars,
        "true_grad": float(true_grad),
        "mean_r": mean_r,
        "b_opt_emp": b_opt_emp,
        "at_zero": eval_b(0.0),
        "at_mean": eval_b(mean_r),
        "at_opt": eval_b(b_opt_emp),
    }


def run_gae_bias_variance(
    n_trajs: int,
    horizon: int = 15,
    gamma: float = 0.95,
    noise_std: float = 1.2,
    seed: int = 42,
) -> dict[str, object]:
    """
    在长度为 horizon 的线性马尔可夫链上，每步真实期望奖励为 0.5（叠加高斯噪声），
    在起点 s_0 选定好动作（首步期望奖励多 +1.0），真实优势 A*(s_0, a_0) = +1.0。
    Critic 估值带有系统偏差 V_hat(s_t) = V*(s_t) + bias_pattern[t]。
    对比不同 λ ∈ [0, 1] 下 A_0^GAE 的偏差²、方差与 MSE。
    """
    rng = np.random.default_rng(seed)

    # 每步基准期望奖励 0.5，精确计算各步真实状态价值 V*(s_t)
    base_r = 0.5
    true_v = np.zeros(horizon, dtype=np.float64)
    g_acc = 0.0
    for t in range(horizon - 1, -1, -1):
        g_acc = base_r + gamma * g_acc
        true_v[t] = g_acc

    # 动作 a_0 让第 0 步期望奖励增加 +1.0，其余步服从当前策略，因此精确优势 A* = +1.0
    true_advantage = 1.0
    # 构造不完美的 Critic：对中间状态存在系统高估/低估误差（s_0 处基线误差为 0）
    v_bias = np.zeros(horizon, dtype=np.float64)
    v_bias[1:] = np.array([0.85 * ((-1) ** (k // 2)) for k in range(horizon - 1)])
    v_hat = true_v + v_bias

    # 批量采样 (horizon, n_trajs)
    rewards = base_r + rng.normal(0.0, noise_std, size=(horizon, n_trajs))
    rewards[0] += true_advantage
    values = np.broadcast_to(v_hat[:, None], (horizon, n_trajs)).copy()
    dones = np.zeros((horizon, n_trajs), dtype=np.float64)
    dones[-1] = 1.0

    lambdas = np.array([0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.96, 1.0])
    bias_sq = np.empty_like(lambdas)
    variances = np.empty_like(lambdas)
    mses = np.empty_like(lambdas)

    for i, lam in enumerate(lambdas):
        adv, _ = compute_gae(rewards, values, dones, next_value=0.0, gamma=gamma, gae_lambda=float(lam))
        a0 = adv[0]
        b = float(np.mean(a0) - true_advantage)
        var = float(np.var(a0))
        bias_sq[i] = b * b
        variances[i] = var
        mses[i] = b * b + var

    best_idx = int(np.argmin(mses))
    return {
        "lambdas": lambdas,
        "bias_sq": bias_sq,
        "variances": variances,
        "mses": mses,
        "best_lambda": float(lambdas[best_idx]),
        "best_mse": float(mses[best_idx]),
    }


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="Baseline variance reduction & GAE bias-variance demo")
    parser.add_argument("--quick", action="store_true", help="减少采样次数用于快速验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    n_samples = 4000 if args.quick else 20000
    n_trajs = 200 if args.quick else 1200

    base_res = run_baseline_experiment(n_samples=n_samples, seed=args.seed)
    gae_res = run_gae_bias_variance(n_trajs=n_trajs, seed=args.seed + 100)

    mean0, var0 = base_res["at_zero"]
    mean_r_g, var_r = base_res["at_mean"]
    mean_opt, var_opt = base_res["at_opt"]
    var_ratio = var0 / max(var_r, 1e-12)

    print(f"=== pg/baseline-gae (samples={n_samples}, trajs={n_trajs}, seed={args.seed}) ===")
    print(f"True policy gradient = {base_res['true_grad']:.3f}, sample mean reward = {base_res['mean_r']:.3f}")
    print(f"{'Baseline b':<18} | {'Grad Mean':>10} | {'Grad Var':>10}")
    print("-" * 44)
    print(f"{'b = 0 (none)':<18} | {mean0:10.4f} | {var0:10.4f}")
    print(f"{'b = mean(R)':<18} | {mean_r_g:10.4f} | {var_r:10.4f}")
    print(f"{'b = b* (opt)':<18} | {mean_opt:10.4f} | {var_opt:10.4f}")
    print(f"Variance reduction at b=mean(R): {var_ratio:.1f}x")
    print()
    print(f"{'GAE lambda':>10} | {'Bias^2':>10} | {'Variance':>10} | {'Total MSE':>10}")
    print("-" * 48)
    for lam, b2, v, m in zip(
        gae_res["lambdas"], gae_res["bias_sq"], gae_res["variances"], gae_res["mses"]
    ):
        print(f"{lam:10.2f} | {b2:10.4f} | {v:10.4f} | {m:10.4f}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    ax1.plot(base_res["bs"], base_res["grad_vars"], color=COLORS["loss"], linewidth=2.0, label="Empirical Var(g)")
    ax1.axvline(base_res["mean_r"], color=COLORS["good"], linestyle="--", linewidth=1.4, label=f"Mean R = {base_res['mean_r']:.2f}")
    ax1.scatter([0.0, base_res["mean_r"]], [var0, var_r], color=[COLORS["loss"], COLORS["good"]], zorder=5)
    ax1.set_xlabel("Baseline b")
    ax1.set_ylabel("Gradient Variance Var(g)")
    ax1.set_title(f"Baseline Variance Reduction ({var_ratio:.0f}x lower at mean R)")
    ax1.legend(fontsize=8.5)

    lams = gae_res["lambdas"]
    ax2.plot(lams, gae_res["bias_sq"], color=COLORS["loss"], linestyle="--", marker="o", markersize=4, label="Bias^2")
    ax2.plot(lams, gae_res["variances"], color=COLORS["value"], linestyle="--", marker="s", markersize=4, label="Variance")
    ax2.plot(lams, gae_res["mses"], color=COLORS["policy"], linewidth=2.2, marker="d", markersize=5, label="Total MSE")
    ax2.set_xlabel("GAE lambda")
    ax2.set_ylabel("Error / Variance")
    ax2.set_title(f"GAE Bias-Variance Tradeoff (best lambda={gae_res['best_lambda']:.2f})")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = save(fig, "baseline_gae", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "true_grad": float(base_res["true_grad"]),
        "grad_mean_at_mean_r": mean_r_g,
        "var_at_zero": var0,
        "var_at_mean_r": var_r,
        "var_reduction": var_ratio,
        "best_lambda": float(gae_res["best_lambda"]),
        "best_mse": float(gae_res["best_mse"]),
        "mse_at_0": float(gae_res["mses"][0]),
        "mse_at_1": float(gae_res["mses"][-1]),
    }


if __name__ == "__main__":
    main()
