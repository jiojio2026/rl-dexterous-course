"""第二阶段（approx）函数近似、神经网络与 DQN 的算法性质及脚本冒烟测试。"""

from pathlib import Path

import numpy as np

from lessons.approx import dqn, function_approx, neural_nets
from rlcourse.approx import compute_random_walk_true_values, state_aggregation_group


def test_random_walk_true_values_symmetry():
    v = compute_random_walk_true_values(n_states=1000, max_step=100)
    assert v.shape == (1000,)
    # 中心状态对称，左右端点价值相反且接近 -1 与 +1
    assert abs(v[499] + v[500]) < 1e-6
    assert np.max(np.abs(v + v[::-1])) < 1e-6
    assert v[0] < -0.8
    assert v[-1] > 0.8
    assert state_aggregation_group(1) == 0
    assert state_aggregation_group(100) == 0
    assert state_aggregation_group(101) == 1
    assert state_aggregation_group(1000) == 9


def test_function_approx_quick(tmp_path: Path):
    res = function_approx.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert np.isfinite(res["rmse"])
    assert res["rmse"] < 0.25
    assert (tmp_path / "function_approx.png").exists()


def test_neural_nets_quick(tmp_path: Path):
    res = neural_nets.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res["grad_check_err"] < 1e-3
    assert res["test_mse"] < 0.05
    assert (tmp_path / "neural_nets.png").exists()


def test_dqn_quick_and_ablations(tmp_path: Path):
    res = dqn.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res["episodes"] > 0
    assert np.isfinite(res["last20_return"])
    assert res["replay"] == 1.0
    assert res["target"] == 1.0
    assert (tmp_path / "dqn.png").exists()

    # 验证消融开关均可正常运行无异常
    res_no_replay = dqn.main(["--steps", "500", "--no-replay", "--seed", "7", "--out", str(tmp_path)])
    assert res_no_replay["replay"] == 0.0
    assert res_no_replay["target"] == 1.0

    res_no_target = dqn.main(["--steps", "500", "--no-target", "--seed", "7", "--out", str(tmp_path)])
    assert res_no_target["replay"] == 1.0
    assert res_no_target["target"] == 0.0
