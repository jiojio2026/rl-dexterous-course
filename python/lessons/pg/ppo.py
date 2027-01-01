"""
对应课程：pg/ppo（PPO：每次只走一小步）
内容：CleanRL 风格单文件 PyTorch PPO，同时支持离散（如 CartPole-v1）
与连续（如 Pendulum-v1）动作空间，采用向量化环境、正交初始化、GAE 与裁剪目标。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from rlcourse.pg import compute_gae, set_seed
from rlcourse.plotting import COLORS, plt, save, setup_style


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class PPOAgent(nn.Module):
    """同时支持 Discrete 与 Box 动作空间的独立 Actor-Critic 网络。"""

    def __init__(self, obs_space: gym.Space, act_space: gym.Space, hidden: int = 64) -> None:
        super().__init__()
        obs_dim = int(np.prod(obs_space.shape))
        self.is_continuous = isinstance(act_space, gym.spaces.Box)

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

        if self.is_continuous:
            act_dim = int(np.prod(act_space.shape))
            self.actor_mean = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, act_dim), std=0.01),
            )
            self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        else:
            act_dim = int(act_space.n)
            self.actor = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, act_dim), std=0.01),
            )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_continuous:
            mean = self.actor_mean(obs)
            logstd = self.actor_logstd.expand_as(mean).clamp(-5.0, 2.0)
            dist = Normal(mean, torch.exp(logstd))
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
        else:
            logits = self.actor(obs)
            dist = Categorical(logits=logits)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

        return action, log_prob, entropy, self.get_value(obs)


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


def train_ppo(
    env_id: str = "CartPole-v1",
    total_steps: int = 120_000,
    num_envs: int = 8,
    num_steps: int = 128,
    update_epochs: int = 4,
    minibatch_size: int = 64,
    lr: float = 5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    seed: int = 42,
) -> dict[str, object]:
    set_seed(seed)
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make(env_id) for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs_space = envs.single_observation_space
    act_space = envs.single_action_space
    is_cont = isinstance(act_space, gym.spaces.Box)
    if is_cont:
        act_low = np.asarray(act_space.low, dtype=np.float32)
        act_high = np.asarray(act_space.high, dtype=np.float32)

    agent = PPOAgent(obs_space, act_space, hidden=64)
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    batch_size = num_envs * num_steps
    num_updates = max(1, total_steps // batch_size)
    mb_size = min(minibatch_size, batch_size)

    obs_buf = np.zeros((num_steps, num_envs) + obs_space.shape, dtype=np.float32)
    act_shape = act_space.shape if is_cont else ()
    act_buf = np.zeros((num_steps, num_envs) + act_shape, dtype=np.float32 if is_cont else np.int64)
    logp_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    rew_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    done_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    val_buf = np.zeros((num_steps, num_envs), dtype=np.float32)

    obs, _ = envs.reset(seed=seed)
    running_ret = np.zeros(num_envs, dtype=np.float64)
    ep_steps: list[int] = []
    ep_returns: list[float] = []
    clip_fracs: list[float] = []
    global_step = 0

    for update in range(1, num_updates + 1):
        # 线性学习率退火
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = frac * lr

        for t in range(num_steps):
            obs_buf[t] = obs
            with torch.no_grad():
                action, log_prob, _, value = agent.get_action_and_value(torch.as_tensor(obs, dtype=torch.float32))
            act_np = action.numpy()
            env_action = np.clip(act_np, act_low, act_high) if is_cont else act_np

            next_obs, rewards, terms, truncs, infos = envs.step(env_action)
            dones = np.logical_or(terms, truncs)

            # 对时间上限截断做末状态价值自举，避免把截断误当成死亡
            boot_rewards = rewards.astype(np.float32).copy()
            if np.any(truncs) and "final_obs" in infos:
                final_obs = infos["final_obs"]
                with torch.no_grad():
                    for i in range(num_envs):
                        if truncs[i] and not terms[i] and final_obs[i] is not None:
                            v_fin = float(agent.get_value(torch.as_tensor(final_obs[i], dtype=torch.float32)).item())
                            boot_rewards[i] += gamma * v_fin

            act_buf[t] = act_np
            logp_buf[t] = log_prob.numpy()
            rew_buf[t] = boot_rewards
            done_buf[t] = dones.astype(np.float32)
            val_buf[t] = value.numpy()

            global_step += num_envs
            running_ret += rewards
            for i in range(num_envs):
                if dones[i]:
                    ep_steps.append(global_step)
                    ep_returns.append(float(running_ret[i]))
                    running_ret[i] = 0.0

            obs = next_obs

        with torch.no_grad():
            next_val = agent.get_value(torch.as_tensor(obs, dtype=torch.float32)).numpy()

        adv_np, ret_np = compute_gae(
            rew_buf, val_buf, done_buf, next_val, gamma=gamma, gae_lambda=gae_lambda
        )

        b_obs = torch.as_tensor(obs_buf.reshape((-1,) + obs_space.shape), dtype=torch.float32)
        b_act = torch.as_tensor(
            act_buf.reshape((-1,) + act_shape),
            dtype=torch.float32 if is_cont else torch.long,
        )
        b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32)
        b_adv = torch.as_tensor(adv_np.reshape(-1), dtype=torch.float32)
        b_ret = torch.as_tensor(ret_np.reshape(-1), dtype=torch.float32)

        inds = np.arange(batch_size)
        update_clips: list[float] = []

        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, mb_size):
                mb = inds[start : start + mb_size]
                _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))

                with torch.no_grad():
                    update_clips.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))

                mb_adv = b_adv[mb]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean()

                loss = pg_loss + vf_coef * v_loss - ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

        clip_fracs.append(float(np.mean(update_clips)))

    envs.close()
    return {
        "ep_steps": ep_steps,
        "ep_returns": ep_returns,
        "clip_fracs": clip_fracs,
        "total_steps": global_step,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="Single-file PyTorch PPO (Discrete & Continuous)")
    parser.add_argument("--env", type=str, default="CartPole-v1", help="Gymnasium 环境名，如 CartPole-v1 或 Pendulum-v1")
    parser.add_argument("--steps", type=int, default=None, help="总环境交互步数")
    parser.add_argument("--quick", action="store_true", help="快速冒烟测试模式（约 4096 步）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    if args.quick:
        total_steps = args.steps if args.steps is not None else 4_096
        num_envs, num_steps = 4, 64
    else:
        total_steps = args.steps if args.steps is not None else 120_000
        num_envs, num_steps = 8, 128

    ent_coef = 0.0 if "Pendulum" in args.env else 0.01
    res = train_ppo(
        env_id=args.env,
        total_steps=total_steps,
        num_envs=num_envs,
        num_steps=num_steps,
        ent_coef=ent_coef,
        seed=args.seed,
    )

    ep_steps: list[int] = res["ep_steps"]
    ep_returns: list[float] = res["ep_returns"]
    clip_fracs: list[float] = res["clip_fracs"]
    actual_steps: int = res["total_steps"]

    last20 = float(np.mean(ep_returns[-min(20, len(ep_returns)) :])) if ep_returns else 0.0
    best = float(np.max(ep_returns)) if ep_returns else 0.0

    print(f"=== pg/ppo on {args.env} (steps={actual_steps}, seed={args.seed}) ===")
    print(f"{'Metric':<22} | {'Value':>10}")
    print("-" * 36)
    print(f"{'Completed episodes':<22} | {len(ep_returns):10d}")
    print(f"{'Last 20 ep mean':<22} | {last20:10.1f}")
    print(f"{'Best episode return':<22} | {best:10.1f}")
    print(f"{'Mean clip fraction':<22} | {float(np.mean(clip_fracs)):10.3f}")

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    if ep_returns:
        ma = moving_average(ep_returns, window=20)
        ax1.plot(ep_steps, ep_returns, color=COLORS["reward"], alpha=0.30, linewidth=1.0, label="Episode Return")
        ax1.plot(ep_steps, ma, color=COLORS["policy"], linewidth=2.0, label="20-ep Moving Avg")
        if args.env == "CartPole-v1":
            ax1.axhline(400, color=COLORS["good"], linestyle="--", linewidth=1.2, label="Target 400")
        ax1.legend(fontsize=8.5)
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Return")
    ax1.set_title(f"PPO on {args.env}")

    ax2.plot(np.arange(1, len(clip_fracs) + 1), clip_fracs, color=COLORS["loss"], linewidth=1.6)
    ax2.set_xlabel("Update Iteration")
    ax2.set_ylabel("Clip Fraction")
    ax2.set_ylim(0, max(0.3, float(np.max(clip_fracs)) * 1.15))
    ax2.set_title("PPO Policy Clip Fraction")

    fig.tight_layout()
    out_path = save(fig, "ppo", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "total_steps": float(actual_steps),
        "episodes": float(len(ep_returns)),
        "last20_mean": last20,
        "best_return": best,
        "mean_clip_frac": float(np.mean(clip_fracs)),
    }


if __name__ == "__main__":
    main()
