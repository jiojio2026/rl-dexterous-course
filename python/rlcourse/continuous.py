"""连续控制复用工具：并行 Welford / Chan 在线归一化（RunningMeanStd）。"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """使用并行 Welford / Chan 算法在线追踪多维特征的均值与方差。"""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        """用一批观测（形状 `(B, *shape)` 或单个观测 `(*shape)`）更新统计量。"""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.mean.shape):
            arr = arr[np.newaxis, ...]
        batch_count = int(arr.shape[0])
        if batch_count == 0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(
        self,
        x: np.ndarray,
        clip: float | None = 10.0,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """按当前滑动统计量标准化并可选裁剪到 [-clip, clip]。"""
        arr = np.asarray(x, dtype=np.float64)
        normed = (arr - self.mean) / np.sqrt(self.var + eps)
        if clip is not None:
            normed = np.clip(normed, -clip, clip)
        return normed.astype(np.float32)


__all__ = ["RunningMeanStd"]
