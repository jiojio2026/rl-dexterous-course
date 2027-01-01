"""10 臂老虎机测试台：语义与前端 src/lab/rl/bandit.ts 一致。"""

from __future__ import annotations

import numpy as np


def _argmax_rand_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    max_val = np.max(values)
    ties = np.flatnonzero(np.abs(values - max_val) <= 1e-12)
    return int(ties[0]) if len(ties) == 1 else int(rng.choice(ties))


def run_bandits(
    runs: int = 200,
    steps: int = 1000,
    k: int = 10,
    method: str = "eps-greedy",
    epsilon: float = 0.1,
    c: float = 2.0,
    q0: float = 0.0,
    alpha: float | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """运行多臂老虎机实验，返回 (avg_reward[steps], opt_action_rate[steps])。"""
    rng = np.random.default_rng(seed)
    rewards_sum = np.zeros(steps, dtype=np.float64)
    opt_sum = np.zeros(steps, dtype=np.float64)

    init_q = q0 if method == "optimistic" else 0.0
    fixed_alpha = alpha if alpha is not None else (0.1 if method == "optimistic" else 0.0)

    for _ in range(runs):
        q_true = rng.normal(0.0, 1.0, size=k)
        best_arm = int(np.argmax(q_true))
        q_est = np.full(k, init_q, dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)

        for t in range(steps):
            if method == "eps-greedy":
                if rng.random() < epsilon:
                    action = int(rng.integers(0, k))
                else:
                    action = _argmax_rand_tie(q_est, rng)
            elif method == "ucb":
                unvisited = np.flatnonzero(counts == 0)
                if len(unvisited) > 0:
                    action = int(unvisited[0])
                else:
                    scores = q_est + c * np.sqrt(np.log(t + 1) / counts)
                    action = _argmax_rand_tie(scores, rng)
            elif method == "optimistic":
                action = _argmax_rand_tie(q_est, rng)
            else:
                raise ValueError(f"Unknown bandit method: {method}")

            r = float(q_true[action] + rng.normal(0.0, 1.0))
            counts[action] += 1
            step_size = fixed_alpha if fixed_alpha > 0.0 else 1.0 / counts[action]
            q_est[action] += step_size * (r - q_est[action])

            rewards_sum[t] += r
            if action == best_arm:
                opt_sum[t] += 1.0

    return rewards_sum / runs, opt_sum / runs
