"""
对应课程：intro/what-is-rl（从试错中学习：智能体、环境与奖励）
内容：用 Gymnasium 风格的 reset()/step() 实现 1D 夹爪对准抓取环境，
对比随机策略与手写规则策略的累计回报、步数和成功率。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.plotting import COLORS, plt, save, setup_style


class Gripper1DEnv:
    """7 格导轨夹爪环境：起点 1，物体在 5，动作 0=左移、1=右移、2=抓。"""

    def __init__(self, track_len: int = 7, start_pos: int = 1, target_pos: int = 5, max_steps: int = 30) -> None:
        self.track_len = track_len
        self.start_pos = start_pos
        self.target_pos = target_pos
        self.max_steps = max_steps
        self.pos = start_pos
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        _ = seed
        self.pos = self.start_pos
        self.steps = 0
        return self.pos, {"target": self.target_pos}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        self.steps += 1
        terminated = False
        success = False
        if action == 0:  # 左移
            self.pos = max(0, self.pos - 1)
            reward = -1.0
        elif action == 1:  # 右移
            self.pos = min(self.track_len - 1, self.pos + 1)
            reward = -1.0
        elif action == 2:  # 抓
            if self.pos == self.target_pos:
                reward = 10.0
                terminated = True
                success = True
            else:
                reward = -5.0
        else:
            raise ValueError(f"Invalid action: {action}")

        truncated = (not terminated) and (self.steps >= self.max_steps)
        return self.pos, reward, terminated, truncated, {"success": success}


def run_policy(env: Gripper1DEnv, policy_fn, episodes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int64)
    successes = np.zeros(episodes, dtype=np.float64)

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        ep_ret = 0.0
        steps = 0
        while not done:
            action = policy_fn(obs, info, rng)
            obs, reward, terminated, truncated, step_info = env.step(action)
            ep_ret += reward
            steps += 1
            done = terminated or truncated
            if step_info.get("success"):
                successes[ep] = 1.0
        returns[ep] = ep_ret
        lengths[ep] = steps
    return returns, lengths, successes


def random_policy(obs: int, info: dict, rng: np.random.Generator) -> int:
    _ = obs, info
    return int(rng.integers(0, 3))


def heuristic_policy(obs: int, info: dict, rng: np.random.Generator) -> int:
    _ = rng
    target = info["target"]
    if obs < target:
        return 1
    if obs > target:
        return 0
    return 2


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="1D 夹爪对准抓取环境：随机策略 vs 规则策略")
    parser.add_argument("--quick", action="store_true", help="缩减回合数以快速运行")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="输出图片目录")
    args = parser.parse_args(argv)

    episodes = 40 if args.quick else 200
    rng = np.random.default_rng(args.seed)
    env = Gripper1DEnv()

    rand_ret, rand_len, rand_suc = run_policy(env, random_policy, episodes, rng)
    heur_ret, heur_len, heur_suc = run_policy(env, heuristic_policy, episodes, rng)

    print(f"=== intro/what-is-rl (episodes={episodes}, seed={args.seed}) ===")
    print(f"{'Policy':<14} | {'Avg Return':>10} | {'Avg Steps':>9} | {'Success Rate':>12}")
    print("-" * 55)
    print(f"{'Random':<14} | {rand_ret.mean():10.2f} | {rand_len.mean():9.1f} | {rand_suc.mean() * 100:11.1f}%")
    print(f"{'Rule-based':<14} | {heur_ret.mean():10.2f} | {heur_len.mean():9.1f} | {heur_suc.mean() * 100:11.1f}%")

    setup_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(rand_ret, bins=20, color=COLORS["ref"], alpha=0.75, label=f"Random (mean={rand_ret.mean():.1f})")
    ax.axvline(heur_ret.mean(), color=COLORS["good"], linewidth=2.4, label=f"Optimal rule (+{heur_ret.mean():.1f})")
    ax.set_xlabel("Episode Return")
    ax.set_ylabel("Episode Count")
    ax.set_title("1D Gripper Alignment: Random Policy vs Optimal Rule")
    ax.legend()
    out_path = save(fig, "what_is_rl", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "random_return": float(rand_ret.mean()),
        "heuristic_return": float(heur_ret.mean()),
        "heuristic_success": float(heur_suc.mean()),
    }


if __name__ == "__main__":
    main()
