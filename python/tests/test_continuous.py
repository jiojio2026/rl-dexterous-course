"""continuous 章算法性质校验与脚本冒烟测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rlcourse.continuous import RunningMeanStd
from lessons.continuous import gaussian_policy, ppo_continuous


def test_squashed_gaussian_density_integrates_to_one():
    cases = [
        (0.0, -1.0),
        (0.0, 0.0),
        (0.5, -0.3),
        (-1.5, -0.5),
        (2.0, 0.2),
        (3.0, -2.0),
        (-2.5, 0.8),
        (0.0, 1.0),
    ]
    for mu, log_std in cases:
        area = gaussian_policy.integrate_squashed_pdf(mu, log_std)
        assert abs(area - 1.0) < 0.03, f"mu={mu}, log_std={log_std}, area={area}"


def test_torch_squashed_log_prob_matches_direct_formula():
    u_np = np.linspace(-4.5, 4.5, 120, dtype=np.float64)
    u_t = torch.from_numpy(u_np)
    for mu, log_std in [(0.0, -0.5), (0.8, -0.2), (-1.4, 0.4)]:
        lp_torch = gaussian_policy.squashed_log_prob_torch(
            u_t,
            torch.tensor(mu, dtype=torch.float64),
            torch.tensor(log_std, dtype=torch.float64),
        ).numpy()
        lp_direct = gaussian_policy.squashed_log_prob_direct(u_np, mu, log_std)
        assert np.allclose(lp_torch, lp_direct, atol=1e-6)

        # 同时核对 exp(log_prob) 与直接坐标变换密度 p(tanh(u)) 一致
        pdf_from_lp = np.exp(lp_torch)
        pdf_direct = gaussian_policy.squashed_pdf_numpy(np.tanh(u_np), mu, log_std)
        assert np.allclose(pdf_from_lp, pdf_direct, rtol=1e-5, atol=1e-6)


def test_running_mean_std_tracks_batch_moments():
    rng = np.random.default_rng(123)
    data = rng.normal(loc=[2.5, -10.0, 0.3], scale=[1.0, 20.0, 0.5], size=(2000, 3))
    rms = RunningMeanStd(shape=(3,))
    for start in range(0, len(data), 100):
        rms.update(data[start : start + 100])

    assert np.allclose(rms.mean, np.mean(data, axis=0), atol=1e-2)
    assert np.allclose(rms.var, np.var(data, axis=0), rtol=1e-2)

    normed = rms.normalize(data)
    assert np.allclose(np.mean(normed, axis=0), 0.0, atol=0.05)
    assert np.allclose(np.std(normed, axis=0), 1.0, atol=0.05)


def test_continuous_demo_scripts_quick(tmp_path: Path):
    res_gp = gaussian_policy.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert (tmp_path / "gaussian_policy.png").exists()
    for metrics in res_gp.values():
        assert abs(metrics["integral"] - 1.0) < 0.03
        assert metrics["max_log_prob_err"] < 1e-6

    res_ppo = ppo_continuous.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert (tmp_path / "ppo_continuous.png").exists()
    assert res_ppo["total_steps"] == 4096
    assert int(res_ppo["episodes"]) >= 1
    assert np.isfinite(float(res_ppo["final_return"]))
