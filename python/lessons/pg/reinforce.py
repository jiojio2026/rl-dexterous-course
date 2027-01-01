"""
对应课程：pg/reinforce（策略梯度与 REINFORCE）
内容：用 PyTorch 在 CartPole-v1 上实现单文件 REINFORCE（蒙特卡洛策略梯度），
观察策略直接优化过程，并将回报曲线保存到 python/out/reinforce.png。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rlcourse.pg import set_seed
from rlcourse.plotting import COLORS, plt, save, setup_style


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def moving_average(values: list[float], window: int = 20) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(len(arr)):
        start = max(0, i + 1 - window)
        out[i] = (cumsum[i + 1] - cumsum[start]) / (i + 1 - start)
    return out


def train_reinforce(
    episodes: int = 450,
    gamma: float = 0.99,
    lr: float = 3e-3,
    batch_episodes: int = 4,
    seed: int = 42,
) -> list[float]:
    set_seed(seed)
    env = gym.make("CartPole-v1")
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)

    policy = PolicyNet(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    ep_returns: list[float] = []
    batch_log_probs: list[torch.Tensor] = []
    batch_returns: list[float] = []

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        log_probs: list[torch.Tensor] = []
        rewards: list[float] = []

        done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            logits = policy(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            obs, reward, terminated, truncated, _ = env.step(int(action.item()))
            log_probs.append(dist.log_prob(action))
            rewards.append(float(reward))
            done = terminated or truncated

        ep_returns.append(sum(rewards))

        # 反向计算完整回合折扣回报 G_t
        G = 0.0
        disc_returns: list[float] = []
        for r in reversed(rewards):
            G = r + gamma * G
            disc_returns.append(G)
        disc_returns.reverse()

        batch_log_probs.extend(log_probs)
        batch_returns.extend(disc_returns)

        if ep % batch_episodes == 0 or ep == episodes:
            ret_t = torch.as_tensor(batch_returns, dtype=torch.float32)
            # 批次内中心化与缩放相当于减去常数基线并稳定学习率尺度
            if ret_t.numel() > 1:
                ret_t = (ret_t - ret_t.mean()) / (ret_t.std() + 1e-8)
            log_p_t = torch.stack(batch_log_probs)
            loss = -(log_p_t * ret_t).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_log_probs.clear()
            batch_returns.clear()

    env.close()
    return ep_returns


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="PyTorch REINFORCE on CartPole-v1")
    parser.add_argument("--quick", action="store_true", help="缩减回合数用于快速冒烟测试")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    episodes = args.episodes if args.episodes is not None else (40 if args.quick else 450)
    returns = train_reinforce(episodes=episodes, seed=args.seed)
    ma = moving_average(returns, window=20)

    first20 = float(np.mean(returns[: min(20, len(returns))]))
    last20 = float(np.mean(returns[-min(20, len(returns)) :]))
    best = float(np.max(returns))

    print(f"=== pg/reinforce on CartPole-v1 (episodes={episodes}, seed={args.seed}) ===")
    print(f"{'Metric':<22} | {'Value':>10}")
    print("-" * 36)
    print(f"{'First 20 ep mean':<22} | {first20:10.1f}")
    print(f"{'Last 20 ep mean':<22} | {last20:10.1f}")
    print(f"{'Best episode return':<22} | {best:10.1f}")

    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(1, len(returns) + 1)
    ax.plot(xs, returns, color=COLORS["reward"], alpha=0.35, linewidth=1.0, label="Episode Return")
    ax.plot(xs, ma, color=COLORS["policy"], linewidth=2.0, label="20-ep Moving Avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title("REINFORCE on CartPole-v1")
    ax.legend(fontsize=9)
    fig.tight_layout()

    out_path = save(fig, "reinforce", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "episodes": float(episodes),
        "first20_mean": first20,
        "last20_mean": last20,
        "best_return": best,
    }


if __name__ == "__main__":
    main()
