"""
对应课程：approx/dqn（DQN：经验回放与目标网络）
内容：在 Gymnasium CartPole-v1 上用 PyTorch 实现单文件 CleanRL 风格 DQN，
     支持 --no-replay 和 --no-target 消融开关，展示两大稳定器的作用。
"""

from __future__ import annotations

import argparse
import random
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from rlcourse.plotting import COLORS, plt, save, setup_style


class QNetwork(nn.Module):
    """两层隐藏层的动作价值网络 Q_theta(s, a)。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """固定容量循环经验回放缓冲区（预分配 NumPy 数组，采样无额外开销）。"""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = 1.0 if terminated else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminated[idx]),
        )


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    frac = min(1.0, step / max(1, decay_steps))
    return start + frac * (end - start)


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="CartPole-v1 单文件 PyTorch DQN（支持经验回放与目标网络消融）")
    parser.add_argument("--quick", action="store_true", help="缩短步数用于快速冒烟测试")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=None, help="覆盖总环境交互步数")
    parser.add_argument("--no-replay", action="store_true", help="关闭经验回放（在线单步更新）")
    parser.add_argument("--no-target", action="store_true", help="关闭目标网络（用在线网络直接算 TD 目标）")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    use_replay = not args.no_replay
    use_target = not args.no_target
    total_steps = args.steps if args.steps is not None else (4000 if args.quick else 60000)

    # 小批量全连接网络在 CPU 上使用单线程能显著减少同步开销
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env = gym.make("CartPole-v1")
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)

    gamma = 0.99
    lr = 1e-3
    batch_size = 64
    replay_capacity = 20000
    learning_starts = min(1000, max(batch_size, total_steps // 6)) if use_replay else 1
    train_freq = 4 if use_replay else 1
    target_update_freq = 250
    eps_start = 1.0
    eps_end = 0.05
    eps_decay_steps = min(15000, max(1000, total_steps // 3))

    q_net = QNetwork(obs_dim, act_dim, hidden=128)
    target_net = QNetwork(obs_dim, act_dim, hidden=128)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    buffer = ReplayBuffer(replay_capacity, obs_dim)

    obs, _ = env.reset(seed=args.seed)
    obs = np.asarray(obs, dtype=np.float32)

    episode_returns: list[float] = []
    episode_end_steps: list[int] = []
    loss_steps: list[int] = []
    loss_values: list[float] = []
    ep_return = 0.0

    mode_str = f"replay={'ON' if use_replay else 'OFF'}, target={'ON' if use_target else 'OFF'}"
    print(f"=== approx/dqn CartPole-v1 (steps={total_steps}, {mode_str}, seed={args.seed}) ===")

    log_interval = max(1000, total_steps // 6)
    for step in range(1, total_steps + 1):
        eps = linear_epsilon(step, eps_start, eps_end, eps_decay_steps)
        if rng.random() < eps:
            action = int(rng.integers(0, act_dim))
        else:
            with torch.no_grad():
                q_vals = q_net(torch.from_numpy(obs).unsqueeze(0))
                action = int(torch.argmax(q_vals, dim=1).item())

        next_obs_raw, reward, terminated, truncated, _ = env.step(action)
        next_obs = np.asarray(next_obs_raw, dtype=np.float32)
        ep_return += float(reward)

        if use_replay:
            buffer.add(obs, action, float(reward), next_obs, terminated)

        if step >= learning_starts and step % train_freq == 0:
            if use_replay:
                b_obs, b_act, b_rew, b_next, b_term = buffer.sample(batch_size, rng)
            else:
                b_obs = torch.from_numpy(obs).unsqueeze(0)
                b_act = torch.tensor([action], dtype=torch.int64)
                b_rew = torch.tensor([float(reward)], dtype=torch.float32)
                b_next = torch.from_numpy(next_obs).unsqueeze(0)
                b_term = torch.tensor([1.0 if terminated else 0.0], dtype=torch.float32)

            q_pred = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
            bootstrap_net = target_net if use_target else q_net
            with torch.no_grad():
                next_q_max = bootstrap_net(b_next).max(dim=1).values
                td_target = b_rew + gamma * (1.0 - b_term) * next_q_max

            loss = loss_fn(q_pred, td_target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
            optimizer.step()

            if step % 100 == 0:
                loss_steps.append(step)
                loss_values.append(float(loss.item()))

        if use_target and step % target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        if terminated or truncated:
            episode_returns.append(ep_return)
            episode_end_steps.append(step)
            ep_return = 0.0
            obs_raw, _ = env.reset()
            obs = np.asarray(obs_raw, dtype=np.float32)
        else:
            obs = next_obs

        if step % log_interval == 0 or step == total_steps:
            recent = episode_returns[-20:] if episode_returns else [ep_return]
            print(
                f"step {step:6d} | episodes {len(episode_returns):4d} | "
                f"eps {eps:.2f} | last-20 avg return {np.mean(recent):6.1f}"
            )

    env.close()

    last20_return = float(np.mean(episode_returns[-20:])) if episode_returns else float(ep_return)
    max_return = float(max(episode_returns)) if episode_returns else float(ep_return)
    print(f"Summary -> episodes={len(episode_returns)}, last20_avg={last20_return:.1f}, max={max_return:.1f}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    if episode_returns:
        ax1.plot(episode_end_steps, episode_returns, color=COLORS["reward"], alpha=0.35, linewidth=1.1, label="Episode return")
        window = min(20, len(episode_returns))
        kernel = np.ones(window) / window
        smooth = np.convolve(episode_returns, kernel, mode="valid")
        ax1.plot(
            episode_end_steps[window - 1 :],
            smooth,
            color=COLORS["value"],
            linewidth=2.1,
            label=f"Moving avg ({window} eps)",
        )
    ax1.axhline(200.0, color=COLORS["good"], linestyle="--", linewidth=1.4, label="Target threshold (200)")
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Episode Return")
    ax1.set_title(f"CartPole-v1 DQN ({mode_str})")
    ax1.legend(fontsize=8.5)

    if loss_steps:
        ax2.plot(loss_steps, loss_values, color=COLORS["loss"], linewidth=1.6, label="Smooth L1 TD loss")
        ax2.legend(fontsize=8.5)
    ax2.set_xlabel("Environment Steps")
    ax2.set_ylabel("TD Loss")
    ax2.set_title("DQN TD Loss")

    fig.tight_layout()
    out_path = save(fig, "dqn", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "steps": float(total_steps),
        "episodes": float(len(episode_returns)),
        "last20_return": last20_return,
        "max_return": max_return,
        "replay": 1.0 if use_replay else 0.0,
        "target": 1.0 if use_target else 0.0,
    }


if __name__ == "__main__":
    main()
