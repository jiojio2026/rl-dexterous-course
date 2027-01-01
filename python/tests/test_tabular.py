"""第二阶段第一章（tabular）算法性质与脚本冒烟测试。"""

from pathlib import Path

import numpy as np

from lessons.tabular import monte_carlo, q_learning, td_learning
from rlcourse.tabular import (
    CLIFF_GOAL,
    CLIFF_START,
    TRUE_RANDOM_WALK_VALUES,
    cliff_step,
    extract_cliff_greedy_path,
)


def test_random_walk_true_values_and_first_visit_mc():
    expected = np.array([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6], dtype=np.float64)
    np.testing.assert_allclose(TRUE_RANDOM_WALK_VALUES, expected, atol=1e-12)

    snapshots, rms_hist, _ = monte_carlo.first_visit_mc(episodes=500, seed=42)
    assert snapshots.shape == (500, 5)
    assert rms_hist[-1] < 0.06
    assert np.max(np.abs(snapshots[-1] - expected)) < 0.1


def test_td0_beats_constant_alpha_mc_at_alpha_01():
    td_rms, mc_rms = td_learning.run_td_vs_mc(alpha=0.1, episodes=100, runs=50, seed=42)
    assert len(td_rms) == 101
    assert len(mc_rms) == 101
    assert td_rms[100] < 0.12
    assert td_rms[100] < mc_rms[100] - 0.04


def test_cliff_walking_sarsa_vs_q_learning():
    s2, r, done, fell = cliff_step(CLIFF_START, 1)
    assert (s2, r, done, fell) == (CLIFF_START, -100.0, False, True)

    s2, r, done, fell = cliff_step(35, 2)
    assert (s2, r, done, fell) == (CLIFF_GOAL, -1.0, True, False)

    q_sarsa, ret_sarsa = q_learning.train_sarsa(episodes=500, alpha=0.5, epsilon=0.1, seed=42)
    q_ql, ret_ql = q_learning.train_q_learning(episodes=500, alpha=0.5, epsilon=0.1, seed=42)

    sarsa_path, sarsa_ok, _ = extract_cliff_greedy_path(q_sarsa)
    ql_path, ql_ok, _ = extract_cliff_greedy_path(q_ql)

    assert sarsa_ok
    assert ql_ok
    assert len(ql_path) - 1 == 13
    assert len(sarsa_path) - 1 > len(ql_path) - 1
    assert float(np.mean(ret_sarsa[-100:])) > float(np.mean(ret_ql[-100:])) + 10.0


def test_tabular_demo_scripts_quick(tmp_path: Path):
    res_mc = monte_carlo.main(["--quick", "--seed", "42", "--out", str(tmp_path)])
    assert float(res_mc["final_rms"]) < 0.12
    assert (tmp_path / "monte_carlo.png").exists()

    res_td = td_learning.main(["--quick", "--seed", "42", "--out", str(tmp_path)])
    assert res_td["td_0.10"] < res_td["mc_0.10"] - 0.04
    assert (tmp_path / "td_learning.png").exists()

    res_ql = q_learning.main(["--quick", "--seed", "42", "--out", str(tmp_path)])
    assert res_ql["sarsa_reached_goal"] is True
    assert res_ql["q_reached_goal"] is True
    assert int(res_ql["q_path_steps"]) == 13
    assert int(res_ql["sarsa_path_steps"]) > int(res_ql["q_path_steps"])
    assert float(res_ql["sarsa_late_return"]) > float(res_ql["q_late_return"]) + 10.0
    assert (tmp_path / "q_learning.png").exists()
