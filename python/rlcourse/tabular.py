"""第二阶段第一章（表格方法）共用环境与工具：5 状态随机游走与 4×12 悬崖行走。"""

from __future__ import annotations

import numpy as np

from rlcourse.gridworld import ACTION_DELTAS

# ---------------------------------------------------------------------------
# 5 状态随机游走（Sutton & Barto 例 6.2）
# ---------------------------------------------------------------------------

RANDOM_WALK_LABELS = ("A", "B", "C", "D", "E")
RANDOM_WALK_STATES = 5
RANDOM_WALK_START = 2  # 状态 C
TRUE_RANDOM_WALK_VALUES = np.array(
    [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0],
    dtype=np.float64,
)


def rms_error(
    v: np.ndarray,
    truth: np.ndarray = TRUE_RANDOM_WALK_VALUES,
) -> float:
    """计算状态价值估计与真值之间的均方根误差（RMS）。"""
    diff = np.asarray(v, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def sample_random_walk_episode(
    rng: np.random.Generator,
    max_steps: int = 2000,
) -> tuple[list[int], float]:
    """从状态 C 采样一条 5 状态随机游走轨迹，返回 (states, terminal_reward)。"""
    states: list[int] = []
    s = RANDOM_WALK_START
    for _ in range(max_steps):
        states.append(s)
        step = -1 if rng.random() < 0.5 else 1
        nxt = s + step
        if nxt < 0:
            return states, 0.0
        if nxt >= RANDOM_WALK_STATES:
            return states, 1.0
        s = nxt
    return states, 0.0


# ---------------------------------------------------------------------------
# 4×12 悬崖行走（Sutton & Barto 例 6.6）
# ---------------------------------------------------------------------------

CLIFF_ROWS = 4
CLIFF_COLS = 12
CLIFF_STATES = CLIFF_ROWS * CLIFF_COLS
CLIFF_ACTIONS = 4
CLIFF_START = 3 * CLIFF_COLS + 0  # (3, 0) -> 36
CLIFF_GOAL = 3 * CLIFF_COLS + 11  # (3, 11) -> 47
CLIFF_CELLS = frozenset(range(37, 47))


def cliff_state_to_rc(s: int) -> tuple[int, int]:
    return divmod(s, CLIFF_COLS)


def cliff_rc_to_state(r: int, c: int) -> int:
    return r * CLIFF_COLS + c


def cliff_step(s: int, a: int) -> tuple[int, float, bool, bool]:
    """执行悬崖行走一步，返回 (s2, reward, done, fell)。"""
    if s == CLIFF_GOAL:
        return CLIFF_GOAL, 0.0, True, False
    r, c = cliff_state_to_rc(s)
    dr, dc = ACTION_DELTAS[a]
    nr = min(max(r + dr, 0), CLIFF_ROWS - 1)
    nc = min(max(c + dc, 0), CLIFF_COLS - 1)
    ns = cliff_rc_to_state(nr, nc)
    if ns in CLIFF_CELLS:
        return CLIFF_START, -100.0, False, True
    if ns == CLIFF_GOAL:
        return CLIFF_GOAL, -1.0, True, False
    return ns, -1.0, False, False


def argmax_rand_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    max_val = float(np.max(values))
    ties = np.flatnonzero(np.abs(values - max_val) <= 1e-12)
    return int(ties[0]) if len(ties) == 1 else int(rng.choice(ties))


def eps_greedy_action(
    q: np.ndarray,
    s: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, q.shape[1]))
    return argmax_rand_tie(q[s], rng)


def extract_cliff_greedy_path(
    q: np.ndarray,
    max_steps: int = 30,
) -> tuple[list[int], bool, bool]:
    """从起点沿当前 Q 表的确定性贪心策略行走，返回 (path, reached_goal, fell)。"""
    path = [CLIFF_START]
    visited = {CLIFF_START}
    s = CLIFF_START
    reached_goal = False
    fell = False

    for _ in range(max_steps):
        row = q[s]
        if float(np.max(np.abs(row))) < 1e-12:
            break
        a = int(np.argmax(row))
        s2, _, done, step_fell = cliff_step(s, a)
        if step_fell:
            fell = True
            break
        path.append(s2)
        if done:
            reached_goal = True
            break
        if s2 in visited:
            break
        visited.add(s2)
        s = s2

    return path, reached_goal, fell


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """计算因果滑动平均，输出与输入等长。"""
    w = max(1, int(window))
    arr = np.asarray(values, dtype=np.float64)
    out = np.empty_like(arr)
    running = 0.0
    for i, val in enumerate(arr):
        running += float(val)
        if i >= w:
            running -= float(arr[i - w])
        out[i] = running / min(i + 1, w)
    return out
