"""第二章（dp）动态规划算法性质与脚本冒烟测试。"""

from pathlib import Path

import numpy as np

from rlcourse.gridworld import SUTTON_4X4, greedy, policy_evaluation, value_iteration
from lessons.dp import value_functions, value_iteration as vi_lesson


def test_sutton_4x4_policy_evaluation_converges():
    snaps, deltas, conv = policy_evaluation(SUTTON_4X4, value_functions.uniform_policy, 1.0, 200, tol=1e-4)
    v = snaps[-1]
    expected_row0 = np.array([0.0, -14.0, -20.0, -22.0])
    assert np.all(np.abs(v[:4] - expected_row0) < 0.01)
    assert deltas[-1] < 1e-4
    assert conv < 200

    # 总往右下策略在 γ = 1 时也能快速收敛而不发散
    dr_snaps, _, dr_conv = policy_evaluation(SUTTON_4X4, value_functions.down_right_policy, 1.0, 200, tol=1e-4)
    assert np.allclose(dr_snaps[-1][:4], [0.0, -5.0, -4.0, -3.0], atol=1e-6)
    assert dr_conv <= 10


def test_vi_and_pi_agree_and_high_slip_avoids_pit():
    gamma = 0.95
    for slip in (0.0, 0.2, 0.3, 0.4):
        mdp = vi_lesson.make_risk_grid(slip)
        vi_snaps, _, _ = value_iteration(mdp, gamma, 100, tol=1e-6)
        v_vi = vi_snaps[-1]
        pi_vi = greedy(mdp, v_vi, gamma)

        v_pi, pi_det, pi_iters, _ = vi_lesson.policy_iteration(mdp, gamma)
        assert np.max(np.abs(v_vi - v_pi)) < 1e-4
        for s in range(mdp.nS):
            if not mdp.terminal(s) and s not in mdp.walls:
                assert pi_det[s] in pi_vi[s]
        assert pi_iters <= 10

    # 低滑动走捷径（起点向右 [5, 6, 7, 8, 9]），高滑动绕路避开陷阱（起点向上 [5, 0, 1, 2, 3, 4, 9]）
    mdp_low = vi_lesson.make_risk_grid(0.0)
    v_low = value_iteration(mdp_low, gamma, 100, tol=1e-6)[0][-1]
    arrows_low = greedy(mdp_low, v_low, gamma)
    assert arrows_low[vi_lesson.VI_START] == [1]
    assert vi_lesson.trace_path(mdp_low, arrows_low) == [5, 6, 7, 8, 9]

    mdp_high = vi_lesson.make_risk_grid(0.3)
    v_high = value_iteration(mdp_high, gamma, 100, tol=1e-6)[0][-1]
    arrows_high = greedy(mdp_high, v_high, gamma)
    assert arrows_high[vi_lesson.VI_START] == [0]
    assert arrows_high[6] == [0]
    assert vi_lesson.trace_path(mdp_high, arrows_high) == [5, 0, 1, 2, 3, 4, 9]


def test_dp_demo_scripts_quick(tmp_path: Path):
    res1 = value_functions.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert np.all(np.abs(res1["uniform_v"][:4] - np.array([0.0, -14.0, -20.0, -22.0])) < 0.01)
    assert (tmp_path / "value_functions.png").exists()

    res2 = vi_lesson.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res2["slip_0"]["max_diff"] < 1e-4
    assert res2["slip_3"]["max_diff"] < 1e-4
    assert res2["slip_0"]["path"] == [5, 6, 7, 8, 9]
    assert res2["slip_3"]["path"] == [5, 0, 1, 2, 3, 4, 9]
    assert (tmp_path / "value_iteration.png").exists()
