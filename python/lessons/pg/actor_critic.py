"""
对应课程：pg/actor-critic（Actor-Critic）
内容：用 PyTorch 在 CartPole-v1 上实现单文件同步优势 Actor-Critic（A2C），
采用多环境并行 n 步自举更新与熵正则化，并将曲线保存到 python/out/actor_critic.png。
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


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCriticNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    def act_and_value(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        value = self.critic(obs).squeeze(-1)
        return action, dist.log_prob(action), dist.entropy(), value

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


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


def train_a2c(
    total_steps: int = 80_000,
    num_envs: int = 8,
    n_steps: int = 32,
    gamma: float = 0.99,
    lr: float = 2.5e-3,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    seed: int = 42,
) -> tuple[list[int], list[float], list[float]]:
    set_seed(seed)
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make("CartPole-v1") for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.n)

    model = ActorCriticNet(obs_dim, act_dim, hidden=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    obs, _ = envs.reset(seed=seed)
    running_ret = np.zeros(num_envs, dtype=np.float64)
    ep_steps: list[int] = []
    ep_returns: list[float] = []
    value_losses: list[float] = []

    global_step = 0
    num_updates = max(1, total_steps // (num_envs * n_steps))

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = frac * lr
        log_probs_buf: list[torch.Tensor] = []
        values_buf: list[torch.Tensor] = []
        entropies_buf: list[torch.Tensor] = []
        rewards_buf = np.zeros((n_steps, num_envs), dtype=np.float32)
        dones_buf = np.zeros((n_steps, num_envs), dtype=np.float32)

        for t in range(n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            actions, log_probs, entropies, values = model.act_and_value(obs_t)

            next_obs, rewards, terms, truncs, infos = envs.step(actions.detach().numpy())
            dones = np.logical_or(terms, truncs)

            # 对因时间上限截断的回合做末状态价值自举
            boot_rewards = rewards.astype(np.float32).copy()
            if np.any(truncs) and "final_obs" in infos:
                final_obs = infos["final_obs"]
                with torch.no_grad():
                    for i in range(num_envs):
                        if truncs[i] and not terms[i] and final_obs[i] is not None:
                            v_fin = float(model.value(torch.as_tensor(final_obs[i], dtype=torch.float32)).item())
                            boot_rewards[i] += gamma * v_fin

            log_probs_buf.append(log_probs)
            values_buf.append(values)
            entropies_buf.append(entropies)
            rewards_buf[t] = boot_rewards
            dones_buf[t] = dones.astype(np.float32)

            global_step += num_envs
            running_ret += rewards
            for i in range(num_envs):
                if dones[i]:
                    ep_steps.append(global_step)
                    ep_returns.append(float(running_ret[i]))
                    running_ret[i] = 0.0

            obs = next_obs

        # n 步自举目标回报 R_t = r_t + γ R_{t+1}
        with torch.no_grad():
            next_v = model.value(torch.as_tensor(obs, dtype=torch.float32)).numpy()

        returns_np = np.zeros((n_steps, num_envs), dtype=np.float32)
        R = next_v.copy()
        for t in range(n_steps - 1, -1, -1):
            R = rewards_buf[t] + gamma * (1.0 - dones_buf[t]) * R
            returns_np[t] = R

        returns_t = torch.as_tensor(returns_np, dtype=torch.float32)
        values_t = torch.stack(values_buf)
        log_probs_t = torch.stack(log_probs_buf)
        entropies_t = torch.stack(entropies_buf)

        advantages = returns_t - values_t.detach()
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        policy_loss = -(log_probs_t * advantages).mean()
        value_loss = 0.5 * ((returns_t - values_t) ** 2).mean()
        entropy_loss = entropies_t.mean()

        loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        value_losses.append(float(value_loss.item()))

    envs.close()
    return ep_steps, ep_returns, value_losses


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="PyTorch A2C on CartPole-v1")
    parser.add_argument("--quick", action="store_true", help="减少总步数用于快速冒烟测试")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    total_steps = args.steps if args.steps is not None else (4_096 if args.quick else 80_000)
    ep_steps, ep_returns, value_losses = train_a2c(total_steps=total_steps, seed=args.seed)

    last20 = float(np.mean(ep_returns[-min(20, len(ep_returns)) :])) if ep_returns else 0.0
    best = float(np.max(ep_returns)) if ep_returns else 0.0

    print(f"=== pg/actor_critic (A2C) on CartPole-v1 (steps={total_steps}, seed={args.seed}) ===")
    print(f"{'Metric':<22} | {'Value':>10}")
    print("-" * 36)
    print(f"{'Completed episodes':<22} | {len(ep_returns):10d}")
    print(f"{'Last 20 ep mean':<22} | {last20:10.1f}")
    print(f"{'Best episode return':<22} | {best:10.1f}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    if ep_returns:
        ma = moving_average(ep_returns, window=20)
        ax1.plot(ep_steps, ep_returns, color=COLORS["reward"], alpha=0.32, linewidth=1.0, label="Episode Return")
        ax1.plot(ep_steps, ma, color=COLORS["policy"], linewidth=2.0, label="20-ep Moving Avg")
        ax1.legend(fontsize=8.5)
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Return")
    ax1.set_title("A2C on CartPole-v1")

    ax2.plot(np.arange(1, len(value_losses) + 1), value_losses, color=COLORS["value"], linewidth=1.4)
    ax2.set_xlabel("Update Iteration")
    ax2.set_ylabel("Critic MSE Loss")
    ax2.set_title("Critic Value Loss")

    fig.tight_layout()
    out_path = save(fig, "actor_critic", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "total_steps": float(total_steps),
        "episodes": float(len(ep_returns)),
        "last20_mean": last20,
        "best_return": best,
    }


if __name__ == "__main__":
    main()
