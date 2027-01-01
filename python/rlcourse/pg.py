"""策略梯度（pg）章通用纯数值工具：GAE、折扣回报与随机种子设定。"""

from __future__ import annotations

import random
import numpy as np


def set_seed(seed: int) -> None:
    """统一固定 Python、NumPy 与 PyTorch（若已安装）的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        # 小型 MLP 在 CPU 上单线程运行可避免 OpenMP 线程同步开销，提速数倍
        torch.set_num_threads(1)
    except ImportError:
        pass


def compute_gae(
    rewards: np.ndarray | list[float],
    values: np.ndarray | list[float],
    dones: np.ndarray | list[float] | list[bool],
    next_value: np.ndarray | float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算广义优势估计 GAE 与目标回报（支持 1D (T,) 和 2D (T, N) 批量轨迹）。

    参数：
        rewards: 形状 (T,) 或 (T, N)，每步即时奖励 r_t
        values:  形状与 rewards 相同，当前状态价值估计 V(s_t)
        dones:   形状与 rewards 相同，1/True 表示第 t 步之后回合结束（含终止或重置边界）
        next_value: 标量或形状 (N,)，轨迹末尾下一状态价值 V(s_T)
        gamma: 折扣因子
        gae_lambda: GAE 平滑系数 λ ∈ [0, 1]

    返回：
        (advantages, returns)，其中 returns = advantages + values
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(dones, dtype=np.float64)
    next_v = np.asarray(next_value, dtype=np.float64)

    T = r.shape[0]
    advantages = np.zeros_like(r, dtype=np.float64)
    gae = np.zeros_like(r[0], dtype=np.float64)

    for t in range(T - 1, -1, -1):
        non_terminal = 1.0 - d[t]
        v_next = next_v if t == T - 1 else v[t + 1]
        delta = r[t] + gamma * v_next * non_terminal - v[t]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae

    returns = advantages + v
    return advantages, returns


def compute_discounted_returns(
    rewards: np.ndarray | list[float],
    dones: np.ndarray | list[float] | list[bool],
    next_value: np.ndarray | float = 0.0,
    gamma: float = 0.99,
) -> np.ndarray:
    """计算精确折扣蒙特卡洛回报 G_t（支持 1D (T,) 或 2D (T, N)）。"""
    r = np.asarray(rewards, dtype=np.float64)
    d = np.asarray(dones, dtype=np.float64)
    G = np.array(next_value, dtype=np.float64, copy=True)
    if r.ndim == 2 and G.ndim == 0:
        G = np.full(r.shape[1], float(next_value), dtype=np.float64)

    T = r.shape[0]
    returns = np.zeros_like(r, dtype=np.float64)
    for t in range(T - 1, -1, -1):
        non_terminal = 1.0 - d[t]
        G = r[t] + gamma * non_terminal * G
        returns[t] = G
    return returns


__all__ = ["compute_discounted_returns", "compute_gae", "set_seed"]
