"""
对应课程：dp/value-iteration（策略迭代与价值迭代）
内容：在 5×5 风险网格上实现并对比价值迭代（VI）与策略迭代（PI），
验证两者收敛到相同的最优价值与最优策略，并展示高滑动概率下最优路线自动绕开陷阱。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from rlcourse.gridworld import ACTION_DELTAS, ACTION_NAMES_ZH, GridMDP, greedy, make_grid, value_iteration
from rlcourse.plotting import COLORS, plt, save, setup_style

VI_WALLS = (12, 13, 17)
VI_START = 5
VI_GOAL = 9
VI_PIT = 11
VI_STEP_REWARD = -0.04


def make_risk_grid(slip: float) -> GridMDP:
    """5×5 风险网格：低滑动走第 1 行 4 步捷径，高滑动改走第 0 行 6 步安全绕路。"""
    return make_grid(
        rows=5,
        cols=5,
        walls=VI_WALLS,
        terminals={VI_GOAL: 1.0, VI_PIT: -1.0},
        step_reward=VI_STEP_REWARD,
        slip=slip,
        start=VI_START,
    )


def policy_iteration(
    mdp: GridMDP,
    gamma: float,
    eval_tol: float = 1e-8,
    max_iters: int = 50,
    max_eval_sweeps: int = 500,
) -> tuple[np.ndarray, list[int], int, int]:
    """策略迭代：交替执行精确策略评估与贪心策略改进，返回 (V*, pi*, iters, total_eval_sweeps)。"""
    policy = [0] * mdp.nS
    v = np.zeros(mdp.nS, dtype=np.float64)
    iterations = 0
    total_eval_sweeps = 0

    for it in range(1, max_iters + 1):
        iterations = it
        # 1. 策略评估
        for _ in range(max_eval_sweeps):
            total_eval_sweeps += 1
            nxt = np.zeros(mdp.nS, dtype=np.float64)
            max_delta = 0.0
            for s in range(mdp.nS):
                if mdp.terminal(s) or s in mdp.walls:
                    continue
                a = policy[s]
                q = sum(tr.p * (tr.r + (0.0 if tr.done else gamma * v[tr.s2])) for tr in mdp.P(s, a))
                nxt[s] = q
                max_delta = max(max_delta, abs(q - v[s]))
            v = nxt
            if max_delta < eval_tol:
                break

        # 2. 策略改进
        stable = True
        for s in range(mdp.nS):
            if mdp.terminal(s) or s in mdp.walls:
                continue
            old_a = policy[s]
            qs = [
                sum(tr.p * (tr.r + (0.0 if tr.done else gamma * v[tr.s2])) for tr in mdp.P(s, a))
                for a in range(mdp.nA)
            ]
            best_q = max(qs)
            best_a = int(np.argmax(qs))
            if best_q - qs[old_a] > 1e-9 and best_a != old_a:
                policy[s] = best_a
                stable = False
        if stable:
            break

    return v, policy, iterations, total_eval_sweeps


def trace_path(mdp: GridMDP, arrows: Sequence[Sequence[int]], max_steps: int = 20) -> list[int]:
    path = [mdp.start]
    visited = {mdp.start}
    cur = mdp.start
    for _ in range(max_steps):
        if mdp.terminal(cur) or not arrows[cur]:
            break
        a = arrows[cur][0]
        r, c = mdp.state_to_rc(cur)
        dr, dc = ACTION_DELTAS[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < mdp.rows and 0 <= nc < mdp.cols):
            break
        ns = mdp.rc_to_state(nr, nc)
        if ns in mdp.walls or ns in visited:
            break
        path.append(ns)
        visited.add(ns)
        cur = ns
        if cur == VI_GOAL:
            break
    return path


def _draw_grid_panel(ax, mdp: GridMDP, v: np.ndarray, arrows: Sequence[Sequence[int]], title: str) -> None:
    grid_v = v.reshape(mdp.rows, mdp.cols).copy()
    for special in (*mdp.walls, VI_GOAL, VI_PIT):
        sr, sc = mdp.state_to_rc(special)
        grid_v[sr, sc] = np.nan

    im = ax.imshow(grid_v, cmap="YlGnBu", vmin=0.0, vmax=1.05)
    for s in range(mdp.nS):
        r, c = mdp.state_to_rc(s)
        if s in mdp.walls:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#9ca3af", alpha=0.85))
            ax.text(c, r, "WALL", ha="center", va="center", fontsize=8, fontweight="bold", color="#374151")
        elif s == VI_GOAL:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=COLORS["good"], alpha=0.22))
            ax.text(c, r, "GOAL\n+1", ha="center", va="center", fontsize=9, fontweight="bold", color=COLORS["good"])
        elif s == VI_PIT:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=COLORS["loss"], alpha=0.22))
            ax.text(c, r, "PIT\n-1", ha="center", va="center", fontsize=9, fontweight="bold", color=COLORS["loss"])
        else:
            txt_color = "#ffffff" if v[s] > 0.72 else "#111827"
            arrow_color = "#fde047" if v[s] > 0.72 else COLORS["policy"]
            ax.text(c, r + 0.30, f"{v[s]:+.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_color)
            for a in arrows[s]:
                dr, dc = ACTION_DELTAS[a]
                ax.annotate(
                    "",
                    xy=(c + dc * 0.28, r + dr * 0.28 - 0.08),
                    xytext=(c, r - 0.08),
                    arrowprops={"arrowstyle": "->", "color": arrow_color, "lw": 1.7},
                )
            if s == VI_START:
                ax.text(c - 0.36, r - 0.34, "S", fontsize=8, fontweight="bold", color=COLORS["reward"])

    # 绘制从起点出发的贪心路线
    path = trace_path(mdp, arrows)
    if len(path) > 1:
        xs = [mdp.state_to_rc(st)[1] for st in path]
        ys = [mdp.state_to_rc(st)[0] for st in path]
        ax.plot(xs, ys, color=COLORS["reward"], linewidth=2.4, alpha=0.9)

    ax.set_xticks(range(mdp.cols))
    ax.set_yticks(range(mdp.rows))
    ax.set_title(title)
    ax.grid(False)
    return im


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description="5×5 风险网格：策略迭代与价值迭代对比")
    parser.add_argument("--quick", action="store_true", help="快速模式")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)
    _ = args.seed

    gamma = 0.95
    vi_sweeps = 100
    slips = (0.0, 0.3)

    print(f"=== dp/value-iteration (5x5 risk grid, gamma={gamma}) ===")
    print(
        f"{'slip':>5} | {'VI conv':>7} | {'PI iters':>8} | {'V*(start)':>9} | "
        f"{'max|V_VI-V_PI|':>14} | {'start act':>9} | path"
    )
    print("-" * 86)

    results: dict[str, object] = {}
    panels = []

    for slip in slips:
        mdp = make_risk_grid(slip)
        vi_snaps, _, vi_conv = value_iteration(mdp, gamma, vi_sweeps, tol=1e-4)
        v_vi = vi_snaps[-1]
        pi_vi = greedy(mdp, v_vi, gamma)

        v_pi, pi_det, pi_iters, pi_eval_sweeps = policy_iteration(mdp, gamma)
        max_diff = float(np.max(np.abs(v_vi - v_pi)))
        path = trace_path(mdp, pi_vi)
        act_str = "/".join(ACTION_NAMES_ZH[a] for a in pi_vi[VI_START])

        print(
            f"{slip:5.2f} | {vi_conv:7d} | {pi_iters:8d} | {v_vi[VI_START]:+9.4f} | "
            f"{max_diff:14.2e} | {act_str:>9} | {path}"
        )

        key = f"slip_{int(round(slip * 10))}"
        results[key] = {
            "v_vi": v_vi,
            "v_pi": v_pi,
            "pi_vi": pi_vi,
            "pi_det": pi_det,
            "max_diff": max_diff,
            "vi_conv": vi_conv,
            "pi_iters": pi_iters,
            "pi_eval_sweeps": pi_eval_sweeps,
            "path": path,
        }
        panels.append((mdp, v_vi, pi_vi, slip))

    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for ax, (mdp, v_vi, pi_vi, slip) in zip(axes, panels):
        mode = "Shortcut past pit" if slip < 0.15 else "Safe upper detour"
        _draw_grid_panel(ax, mdp, v_vi, pi_vi, f"slip = {slip:.1f} ({mode})")

    fig.tight_layout()
    out_path = save(fig, "value_iteration", args.out)
    print(f"\nSaved plot -> {out_path}")
    return results


if __name__ == "__main__":
    main()
