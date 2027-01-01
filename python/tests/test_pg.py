"""第三阶段策略梯度（pg）章算法数学性质与脚本冒烟测试。"""

from pathlib import Path

import numpy as np

from rlcourse.pg import compute_discounted_returns, compute_gae
from lessons.pg import actor_critic, baseline_gae, ppo, reinforce


def test_gae_hand_computed_and_exact_endpoints():
    # 手算 3 步小例子：r = [1, 0, 2], V = [0.5, 1.0, 0.8], terminal at t=2, γ=0.9, λ=0.5
    rewards = np.array([1.0, 0.0, 2.0])
    values = np.array([0.5, 1.0, 0.8])
    dones = np.array([0.0, 0.0, 1.0])

    adv, ret = compute_gae(rewards, values, dones, next_value=0.0, gamma=0.9, gae_lambda=0.5)
    np.testing.assert_allclose(adv, np.array([1.517, 0.26, 1.2]), atol=1e-12)
    np.testing.assert_allclose(ret, adv + values, atol=1e-12)

    # 8 步轨迹上核对 λ=1 精确等于 G_t - V(s_t)（误差 < 1e-10），λ=0 精确等于 δ_t
    r8 = np.array([0.1, 0.1, 0.2, 0.0, 0.2, 0.1, 0.3, 1.5])
    v8 = np.array([1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.6])
    d8 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    gamma = 0.95

    adv1, ret1 = compute_gae(r8, v8, d8, next_value=0.0, gamma=gamma, gae_lambda=1.0)
    mc_returns = compute_discounted_returns(r8, d8, next_value=0.0, gamma=gamma)
    assert float(np.max(np.abs(adv1 - (mc_returns - v8)))) < 1e-10
    assert float(np.max(np.abs(ret1 - mc_returns))) < 1e-10

    adv0, _ = compute_gae(r8, v8, d8, next_value=0.0, gamma=gamma, gae_lambda=0.0)
    expected_deltas = r8 + gamma * np.append(v8[1:], 0.0) * (1.0 - d8) - v8
    assert float(np.max(np.abs(adv0 - expected_deltas))) < 1e-10


def test_gae_batched_2d_with_mid_rollout_resets():
    # 2D (T=4, N=2)，包含中途回合结束与未终止自举
    r = np.array([[1.0, 0.5], [2.0, -0.5], [0.5, 1.0], [1.5, 2.0]])
    v = np.array([[0.3, 0.2], [0.6, 0.1], [0.4, 0.5], [0.8, 0.9]])
    d = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    next_v = np.array([0.7, 0.4])
    gamma = 0.9

    adv1, ret1 = compute_gae(r, v, d, next_value=next_v, gamma=gamma, gae_lambda=1.0)
    mc = compute_discounted_returns(r, d, next_value=next_v, gamma=gamma)
    assert float(np.max(np.abs(adv1 - (mc - v)))) < 1e-10
    assert float(np.max(np.abs(ret1 - mc))) < 1e-10


def test_pg_demo_scripts_quick(tmp_path: Path):
    res_rf = reinforce.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res_rf["last20_mean"] > 0.0
    assert (tmp_path / "reinforce.png").exists()

    res_bg = baseline_gae.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert abs(res_bg["grad_mean_at_mean_r"] - res_bg["true_grad"]) < 0.06
    assert res_bg["var_reduction"] > 15.0
    assert res_bg["best_mse"] < max(res_bg["mse_at_0"], res_bg["mse_at_1"])
    assert (tmp_path / "baseline_gae.png").exists()

    res_ac = actor_critic.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res_ac["episodes"] >= 1.0
    assert (tmp_path / "actor_critic.png").exists()

    res_ppo_disc = ppo.main(["--env", "CartPole-v1", "--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res_ppo_disc["episodes"] >= 1.0
    assert (tmp_path / "ppo.png").exists()

    # 验证连续动作空间（Pendulum-v1）分支也能正常运行
    pend_dir = tmp_path / "pendulum"
    res_ppo_cont = ppo.main(["--env", "Pendulum-v1", "--quick", "--seed", "7", "--out", str(pend_dir)])
    assert res_ppo_cont["episodes"] >= 1.0
    assert (pend_dir / "ppo.png").exists()
