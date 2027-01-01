"""第一章（intro）算法性质与脚本冒烟测试。"""

from pathlib import Path

import numpy as np

from rlcourse.bandit import run_bandits
from rlcourse.gridworld import SUTTON_4X4, make_grid, sample_step
from lessons.intro import bandits, mdp as mdp_lesson, return_discount, what_is_rl


def test_bandit_exploration_beats_greedy():
    _, opt_greedy = run_bandits(runs=150, steps=600, method="eps-greedy", epsilon=0.0, seed=42)
    _, opt_eps = run_bandits(runs=150, steps=600, method="eps-greedy", epsilon=0.1, seed=42)
    assert opt_eps[-1] > opt_greedy[-1] + 0.15


def test_gridworld_transitions_and_sampling():
    mdp = make_grid(4, 4, walls=[5], terminals={15: 1.0}, step_reward=-0.04, slip=0.2)
    for s in range(mdp.nS):
        for a in range(mdp.nA):
            dist = mdp.P(s, a)
            assert abs(sum(tr.p for tr in dist) - 1.0) < 1e-8
    rng = np.random.default_rng(0)
    s2, _, _ = sample_step(SUTTON_4X4, 5, 1, rng)
    assert 0 <= s2 < 16


def test_intro_demo_scripts_quick(tmp_path: Path):
    res1 = what_is_rl.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res1["heuristic_return"] == 6.0
    assert res1["heuristic_success"] == 1.0
    assert (tmp_path / "what_is_rl.png").exists()

    res2 = bandits.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res2["eps-greedy (0.1)"][1] > res2["Greedy (eps=0)"][1]
    assert (tmp_path / "bandits.png").exists()

    res3 = mdp_lesson.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert res3["s6_a1_max_err"] < 0.1
    assert res3["s11_a2_max_err"] < 0.1
    assert (tmp_path / "mdp.png").exists()

    res4 = return_discount.main(["--quick", "--seed", "7", "--out", str(tmp_path)])
    assert abs(res4["crossover"] - 0.918257) < 1e-4
    assert res4["near_090"] > res4["far_090"]
    assert res4["far_095"] > res4["near_095"]
    assert abs(res4["sample_g0"] - 6.2) < 1e-8
    assert (tmp_path / "return_discount.png").exists()
