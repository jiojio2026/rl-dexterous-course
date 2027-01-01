"""网格世界 MDP：语义与前端 src/lab/rl/gridworld.ts 完全一致。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

# 动作顺序固定：0 上、1 右、2 下、3 左
ACTION_NAMES = ("up", "right", "down", "left")
ACTION_NAMES_ZH = ("上", "右", "下", "左")
ACTION_DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class Transition:
    p: float
    s2: int
    r: float
    done: bool


class GridMDP:
    """有限状态网格马尔可夫决策过程。"""

    def __init__(
        self,
        rows: int,
        cols: int,
        walls: Iterable[int] = (),
        terminals: dict[int, float] | None = None,
        step_reward: float = -1.0,
        slip: float = 0.0,
        start: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.nS = rows * cols
        self.nA = 4
        self.walls = frozenset(walls)
        self.terminals = dict(terminals or {})
        self.step_reward = float(step_reward)
        self.slip = float(np.clip(slip, 0.0, 1.0))
        self.start = int(start)

    def terminal(self, s: int) -> bool:
        return s in self.terminals

    def rc_to_state(self, r: int, c: int) -> int:
        return r * self.cols + c

    def state_to_rc(self, s: int) -> tuple[int, int]:
        return divmod(s, self.cols)

    def _move(self, s: int, a: int) -> int:
        r, c = self.state_to_rc(s)
        dr, dc = ACTION_DELTAS[a]
        nr, nc = r + dr, c + dc
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            return s
        ns = self.rc_to_state(nr, nc)
        return s if ns in self.walls else ns

    def P(self, s: int, a: int) -> list[Transition]:
        if self.terminal(s) or s in self.walls:
            return [Transition(1.0, s, 0.0, True)]
        outcomes = (
            (1.0 - self.slip, a),
            (self.slip / 2.0, (a + 3) % 4),
            (self.slip / 2.0, (a + 1) % 4),
        )
        merged: dict[int, list] = {}
        for prob, direction in outcomes:
            if prob <= 0.0:
                continue
            s2 = self._move(s, direction)
            done = self.terminal(s2)
            r = self.terminals[s2] if done else self.step_reward
            if s2 in merged:
                merged[s2][0] += prob
            else:
                merged[s2] = [prob, r, done]
        return [Transition(p, s2, r, done) for s2, (p, r, done) in merged.items()]


def make_grid(
    rows: int,
    cols: int,
    walls: Iterable[int] = (),
    terminals: dict[int, float] | None = None,
    step_reward: float = -1.0,
    slip: float = 0.0,
    start: int = 0,
) -> GridMDP:
    return GridMDP(
        rows=rows,
        cols=cols,
        walls=walls,
        terminals=terminals,
        step_reward=step_reward,
        slip=slip,
        start=start,
    )


SUTTON_4X4 = make_grid(
    rows=4,
    cols=4,
    terminals={0: -1.0, 15: -1.0},
    step_reward=-1.0,
    slip=0.0,
    start=5,
)


PolicyLike = Callable[[int], Sequence[float]] | Sequence[Sequence[float]] | np.ndarray


def _probs_for(pi: PolicyLike, s: int) -> Sequence[float]:
    return pi(s) if callable(pi) else pi[s]


def policy_evaluation(
    mdp: GridMDP,
    pi: PolicyLike,
    gamma: float,
    sweeps: int,
    tol: float = 1e-4,
) -> tuple[list[np.ndarray], list[float], int]:
    """同步策略评估：返回 (snapshots, deltas, converged_at)。"""
    v = np.zeros(mdp.nS, dtype=np.float64)
    snapshots = [v.copy()]
    deltas = [0.0]
    converged_at = sweeps

    for k in range(1, sweeps + 1):
        nxt = np.zeros(mdp.nS, dtype=np.float64)
        max_delta = 0.0
        for s in range(mdp.nS):
            if mdp.terminal(s) or s in mdp.walls:
                continue
            probs = _probs_for(pi, s)
            val = 0.0
            for a in range(mdp.nA):
                pa = float(probs[a])
                if pa <= 0.0:
                    continue
                q = sum(tr.p * (tr.r + (0.0 if tr.done else gamma * v[tr.s2])) for tr in mdp.P(s, a))
                val += pa * q
            nxt[s] = val
            max_delta = max(max_delta, abs(val - v[s]))
        v = nxt
        snapshots.append(v.copy())
        deltas.append(max_delta)
        if converged_at == sweeps and max_delta < tol:
            converged_at = k
    return snapshots, deltas, converged_at


def value_iteration(
    mdp: GridMDP,
    gamma: float,
    sweeps: int,
    tol: float = 1e-4,
) -> tuple[list[np.ndarray], list[float], int]:
    """同步价值迭代：返回 (snapshots, deltas, converged_at)。"""
    v = np.zeros(mdp.nS, dtype=np.float64)
    snapshots = [v.copy()]
    deltas = [0.0]
    converged_at = sweeps

    for k in range(1, sweeps + 1):
        nxt = np.zeros(mdp.nS, dtype=np.float64)
        max_delta = 0.0
        for s in range(mdp.nS):
            if mdp.terminal(s) or s in mdp.walls:
                continue
            best = -float("inf")
            for a in range(mdp.nA):
                q = sum(tr.p * (tr.r + (0.0 if tr.done else gamma * v[tr.s2])) for tr in mdp.P(s, a))
                if q > best:
                    best = q
            nxt[s] = best
            max_delta = max(max_delta, abs(best - v[s]))
        v = nxt
        snapshots.append(v.copy())
        deltas.append(max_delta)
        if converged_at == sweeps and max_delta < tol:
            converged_at = k
    return snapshots, deltas, converged_at


def greedy(mdp: GridMDP, v: np.ndarray, gamma: float) -> list[list[int]]:
    """返回每个状态的所有贪心最优动作列表。"""
    out: list[list[int]] = []
    for s in range(mdp.nS):
        if mdp.terminal(s) or s in mdp.walls:
            out.append([])
            continue
        qs = [
            sum(tr.p * (tr.r + (0.0 if tr.done else gamma * v[tr.s2])) for tr in mdp.P(s, a))
            for a in range(mdp.nA)
        ]
        best = max(qs)
        out.append([a for a, q in enumerate(qs) if best - q <= 1e-7])
    return out


def sample_step(mdp: GridMDP, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
    """按转移概率采样一步，返回 (s2, r, done)。"""
    dist = mdp.P(s, a)
    probs = [tr.p for tr in dist]
    idx = int(rng.choice(len(dist), p=probs))
    tr = dist[idx]
    return tr.s2, tr.r, tr.done
