"""第二阶段 · approx 章共享环境：Sutton & Barto 例 9.1 的 1000 状态随机游走。"""

from __future__ import annotations

import numpy as np


class RandomWalk1000:
    """Sutton & Barto (第 2 版) 例 9.1：1000 状态随机游走环境。

    非终止状态编号为 1..1000，初始状态为 500。每步等概率向左或向右移动，
    步长在 1..100 之间均匀随机采样。越过 1（<= 0）到达左端点获得奖励 -1，
    越过 1000（>= 1001）到达右端点获得奖励 +1，其余转移奖励为 0。
    """

    def __init__(self, n_states: int = 1000, max_step: int = 100) -> None:
        self.n_states = n_states
        self.max_step = max_step
        self.start_state = n_states // 2
        self.state = self.start_state

    def reset(self) -> int:
        self.state = self.start_state
        return self.state

    def step(self, rng: np.random.Generator) -> tuple[int, float, bool]:
        direction = -1 if rng.random() < 0.5 else 1
        delta = int(rng.integers(1, self.max_step + 1))
        next_state = self.state + direction * delta
        if next_state <= 0:
            self.state = 0
            return 0, -1.0, True
        if next_state > self.n_states:
            self.state = self.n_states + 1
            return self.n_states + 1, 1.0, True
        self.state = next_state
        return next_state, 0.0, False


def compute_random_walk_true_values(
    n_states: int = 1000,
    max_step: int = 100,
    tol: float = 1e-10,
    max_iters: int = 10000,
) -> np.ndarray:
    """用动态规划迭代策略评估精确求解 1000 状态随机游走的真实状态价值 v_pi(1..n)。"""
    # 带边界填充数组：左侧 max_step 格为 -1，右侧 max_step 格为 +1
    padded = np.zeros(n_states + 2 * max_step, dtype=np.float64)
    padded[:max_step] = -1.0
    padded[max_step + n_states :] = 1.0
    padded[max_step : max_step + n_states] = np.linspace(-1.0, 1.0, n_states)

    scale = 1.0 / (2.0 * max_step)
    idx = np.arange(max_step, max_step + n_states)

    for _ in range(max_iters):
        # 利用前缀和在 O(n_states) 内求每个状态左右各 max_step 格的价值和
        csum = np.concatenate(([0.0], np.cumsum(padded)))
        left_sum = csum[idx] - csum[idx - max_step]
        right_sum = csum[idx + max_step + 1] - csum[idx + 1]
        new_vals = (left_sum + right_sum) * scale
        diff = float(np.max(np.abs(new_vals - padded[max_step : max_step + n_states])))
        padded[max_step : max_step + n_states] = new_vals
        if diff < tol:
            break

    return padded[max_step : max_step + n_states].copy()


def state_aggregation_group(state: int, n_states: int = 1000, n_groups: int = 10) -> int:
    """把状态 1..n_states 均匀映射到 0..(n_groups - 1) 组。"""
    group_size = n_states // n_groups
    g = (state - 1) // group_size
    return min(max(g, 0), n_groups - 1)
