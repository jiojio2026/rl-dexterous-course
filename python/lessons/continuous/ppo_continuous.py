"""
对应课程：continuous/ppo-practice（PPO 实战：向量化环境、归一化与调参）
内容：CleanRL 单文件风格的连续控制 PPO，包含 SyncVectorEnv 并行采样、
RunningMeanStd 在线观测归一化、折扣回报缩放、时间截断 final_obs 自举、
GAE 优势估计与小批量归一化、正交初始化、梯度裁剪与学习率线性退火。
默认训练 Pendulum-v1，也可通过 --env InvertedPendulum-v5 切换到 MuJoCo。
"""

from __future__ import annotations

import argparse
import time
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from rlcourse.continuous import RunningMeanStd
from rlcourse.plotting import COLORS, plt, save, setup_style


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ContinuousActorCritic(nn.Module):
    """64-64 Tanh 对角高斯 Actor-Critic，动作输出在 [-1, 1] 归一化尺度。"""

    def __init__(self, obs_dim: int, act_dim: int, init_log_std: float = 0.0) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), init_log_std))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        log_std = torch.clamp(self.actor_logstd.expand_as(mean), -5.0, 2.0)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(x).squeeze(-1)
        return action, log_prob, entropy, value


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-12:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def make_env_fn(env_id: str):
    def _thunk():
        return gym.make(env_id)

    return _thunk


def main(argv: Sequence[str] | None = None) -> dict[str, float | int | str]:
    parser = argparse.ArgumentParser(description="带观测归一化的连续控制 PPO")
    parser.add_argument("--env", type=str, default="Pendulum-v1", help="Gymnasium 连续控制环境名")
    parser.add_argument("--steps", type=int, default=None, help="总环境交互步数")
    parser.add_argument("--quick", action="store_true", help="快速冒烟模式（4096 步）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    is_pendulum = args.env.startswith("Pendulum")
    num_envs = 8
    num_steps = 256
    batch_size = num_envs * num_steps  # 2048
    minibatch_size = 64
    update_epochs = 10
    clip_coef = 0.2
    vf_coef = 0.5
    ent_coef = 0.0
    max_grad_norm = 0.5
    gae_lambda = 0.95

    gamma = 0.9 if is_pendulum else 0.99
    init_lr = 1e-3 if is_pendulum else 3e-4
    default_steps = 204_800 if is_pendulum else 163_840
    total_steps = 4096 if args.quick else (args.steps if args.steps is not None else default_steps)
    num_updates = max(1, total_steps // batch_size)
    effective_steps = num_updates * batch_size

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env_fn(args.env) for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs_space = envs.single_observation_space
    act_space = envs.single_action_space
    assert isinstance(obs_space, gym.spaces.Box) and isinstance(act_space, gym.spaces.Box)

    obs_dim = int(np.prod(obs_space.shape))
    act_dim = int(np.prod(act_space.shape))
    act_low = act_space.low.astype(np.float32)
    act_high = act_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_half = 0.5 * (act_high - act_low)

    agent = ContinuousActorCritic(obs_dim, act_dim, init_log_std=0.0).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=init_lr, eps=1e-5)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    ret_rms = RunningMeanStd(shape=())
    running_ret = np.zeros(num_envs, dtype=np.float64)
    ep_return_acc = np.zeros(num_envs, dtype=np.float64)

    raw_obs, _ = envs.reset(seed=args.seed)
    raw_obs = raw_obs.reshape(num_envs, obs_dim)
    obs_rms.update(raw_obs)
    next_obs = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

    obs_buf = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

    episode_steps: list[int] = []
    episode_returns: list[float] = []
    diag_steps: list[int] = []
    diag_kl: list[float] = []
    diag_clip: list[float] = []
    diag_ent: list[float] = []
    diag_ev: list[float] = []

    global_step = 0
    t0 = time.time()

    print(
        f"=== continuous/ppo_continuous (env={args.env}, steps={effective_steps}, "
        f"gamma={gamma}, lr={init_lr}, seed={args.seed}) ==="
    )
    print(f"{'Step':>8} | {'Last10 Ret':>10} | {'ApproxKL':>9} | {'ClipFrac':>8} | {'Entropy':>8} | {'ExplVar':>7}")
    print("-" * 66)

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / num_updates
        optimizer.param_groups[0]["lr"] = init_lr * frac

        for step in range(num_steps):
            global_step += num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, log_prob, _, value = agent.get_action_and_value(next_obs)
            act_buf[step] = action
            logp_buf[step] = log_prob
            val_buf[step] = value

            # 将策略动作从归一化 [-1, 1] 尺度线性映射到环境真实动作区间并裁剪
            env_action = np.clip(
                act_mid + act_half * action.cpu().numpy(),
                act_low,
                act_high,
            ).astype(act_space.dtype)
            if act_space.shape != (act_dim,):
                env_action = env_action.reshape((num_envs, *act_space.shape))

            next_raw_obs, raw_rewards, terms, truncs, infos = envs.step(env_action)
            next_raw_obs = next_raw_obs.reshape(num_envs, obs_dim)
            dones = np.logical_or(terms, truncs)

            # 记录未缩放的真实回合回报
            ep_return_acc += raw_rewards
            for i in range(num_envs):
                if dones[i]:
                    episode_steps.append(global_step)
                    episode_returns.append(float(ep_return_acc[i]))
                    ep_return_acc[i] = 0.0

            # 折扣回报滑动标准差缩放奖励（不减均值）
            running_ret = running_ret * gamma + raw_rewards
            ret_rms.update(running_ret)
            scaled_rewards = np.clip(
                raw_rewards / np.sqrt(ret_rms.var + 1e-8),
                -10.0,
                10.0,
            ).astype(np.float32)
            running_ret[dones] = 0.0

            # 时间上限截断时使用 final_obs 自举价值，防止无限视野任务偏差
            if np.any(truncs) and "final_obs" in infos:
                final_obs_arr = infos["final_obs"]
                has_final = infos.get("_final_obs", truncs)
                for i in range(num_envs):
                    if truncs[i] and not terms[i] and has_final[i]:
                        f_obs = np.asarray(final_obs_arr[i], dtype=np.float32).reshape(1, obs_dim)
                        f_norm = torch.as_tensor(obs_rms.normalize(f_obs), dtype=torch.float32, device=device)
                        with torch.no_grad():
                            terminal_v = float(agent.get_value(f_norm).item())
                        scaled_rewards[i] += gamma * terminal_v

            rew_buf[step] = torch.as_tensor(scaled_rewards, dtype=torch.float32, device=device)

            obs_rms.update(next_raw_obs)
            next_obs = torch.as_tensor(obs_rms.normalize(next_raw_obs), dtype=torch.float32, device=device)
            next_done = torch.as_tensor(dones.astype(np.float32), dtype=torch.float32, device=device)

        # 计算 GAE 优势与回报目标
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_val = next_value
                else:
                    next_nonterminal = 1.0 - done_buf[t + 1]
                    next_val = val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_nonterminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        inds = np.arange(batch_size)
        clip_fracs: list[float] = []
        approx_kl = 0.0
        ent_mean = 0.0

        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start : start + minibatch_size]
                _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb_inds], b_act[mb_inds])
                log_ratio = new_logp - b_logp[mb_inds]
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_fracs.append(float(((ratio - 1.0).abs() > clip_coef).float().mean().item()))

                mb_adv = b_adv[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - b_ret[mb_inds]) ** 2).mean()
                ent_loss = entropy.mean()
                ent_mean = float(ent_loss.item())

                loss = pg_loss + vf_coef * v_loss - ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

        ev = explained_variance(b_val.cpu().numpy(), b_ret.cpu().numpy())
        clip_frac = float(np.mean(clip_fracs)) if clip_fracs else 0.0

        diag_steps.append(global_step)
        diag_kl.append(approx_kl)
        diag_clip.append(clip_frac)
        diag_ent.append(ent_mean)
        diag_ev.append(ev)

        log_every = max(1, num_updates // 10)
        if update == 1 or update % log_every == 0 or update == num_updates:
            recent = float(np.mean(episode_returns[-10:])) if episode_returns else float("nan")
            print(
                f"{global_step:8d} | {recent:10.1f} | {approx_kl:9.4f} | "
                f"{clip_frac:8.3f} | {ent_mean:8.3f} | {ev:7.3f}"
            )

    envs.close()
    elapsed = time.time() - t0

    initial_return = float(np.mean(episode_returns[:10])) if episode_returns else 0.0
    final_return = float(np.mean(episode_returns[-10:])) if episode_returns else 0.0

    # 绘制四联训练诊断面板
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))

    ax_ret = axes[0, 0]
    if episode_returns:
        ax_ret.plot(episode_steps, episode_returns, color=COLORS["reward"], alpha=0.25, linewidth=0.9, label="Episode Return")
        win = min(15, max(1, len(episode_returns) // 5))
        kernel = np.ones(win) / win
        smooth = np.convolve(episode_returns, kernel, mode="valid")
        ax_ret.plot(
            episode_steps[win - 1 :],
            smooth,
            color=COLORS["reward"],
            linewidth=2.0,
            label=f"Moving Avg ({win})",
        )
    ax_ret.set_title(f"{args.env}: Episode Return (final10={final_return:.1f})")
    ax_ret.set_xlabel("Env Steps")
    ax_ret.set_ylabel("Return")
    ax_ret.legend(fontsize=8)

    ax_kl = axes[0, 1]
    ax_kl.plot(diag_steps, diag_kl, color=COLORS["loss"], linewidth=1.7, label="Approx KL")
    ax_kl.plot(diag_steps, diag_clip, color=COLORS["second"], linewidth=1.7, label="Clip Fraction")
    ax_kl.set_title("Policy Step Diagnostics (Approx KL & Clip Fraction)")
    ax_kl.set_xlabel("Env Steps")
    ax_kl.set_ylabel("Value")
    ax_kl.legend(fontsize=8)

    ax_ent = axes[1, 0]
    ax_ent.plot(diag_steps, diag_ent, color=COLORS["policy"], linewidth=1.8, label="Gaussian Entropy")
    ax_ent.set_title("Policy Exploration (Differential Entropy)")
    ax_ent.set_xlabel("Env Steps")
    ax_ent.set_ylabel("Entropy (nats)")
    ax_ent.legend(fontsize=8)

    ax_ev = axes[1, 1]
    ax_ev.plot(diag_steps, diag_ev, color=COLORS["value"], linewidth=1.8, label="Explained Variance")
    ax_ev.axhline(0.0, color=COLORS["ref"], linestyle="--", linewidth=1.0)
    ax_ev.set_ylim(-0.5, 1.05)
    ax_ev.set_title("Critic Fit Quality (Explained Variance)")
    ax_ev.set_xlabel("Env Steps")
    ax_ev.set_ylabel("EV")
    ax_ev.legend(fontsize=8)

    fig.tight_layout()
    out_path = save(fig, "ppo_continuous", args.out)
    print(
        f"Done in {elapsed:.1f}s | episodes={len(episode_returns)} | "
        f"init10={initial_return:.1f} -> final10={final_return:.1f} | saved -> {out_path}"
    )

    return {
        "env": args.env,
        "total_steps": effective_steps,
        "episodes": len(episode_returns),
        "initial_return": initial_return,
        "final_return": final_return,
        "final_explained_var": diag_ev[-1] if diag_ev else 0.0,
        "out_path": str(out_path),
    }


if __name__ == "__main__":
    main()
