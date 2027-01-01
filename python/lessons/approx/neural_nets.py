"""
对应课程：approx/neural-nets（神经网络：够用就好）
内容：用 PyTorch 实现 1 -> H -> 1 多层感知机（tanh 隐藏层、线性输出、MSE 损失），
     演示 loss.backward() 自动求导、有限差分梯度核验与梯度下降拟合带噪正弦曲线。
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np
import torch
from torch import nn

from rlcourse.plotting import COLORS, plt, save, setup_style


class TinyMLP(nn.Module):
    """单隐藏层 MLP（1 -> H -> 1），与网页端实验台结构完全一致。"""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def check_autograd_against_finite_diff(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-5,
) -> float:
    """用双精度中心有限差分验证 PyTorch loss.backward() 计算的梯度是否准确。"""
    model_f64 = TinyMLP(hidden_size=model.net[0].out_features).double()
    model_f64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    x64 = x.double()
    y64 = y.double()

    loss_fn = nn.MSELoss()
    model_f64.zero_grad()
    loss = loss_fn(model_f64(x64), y64)
    loss.backward()

    max_err = 0.0
    with torch.no_grad():
        for param in model_f64.parameters():
            assert param.grad is not None
            autograd_flat = param.grad.detach().clone().reshape(-1)
            p_flat = param.reshape(-1)
            for idx in range(p_flat.numel()):
                orig = float(p_flat[idx].item())
                p_flat[idx] = orig + eps
                loss_plus = float(loss_fn(model_f64(x64), y64).item())
                p_flat[idx] = orig - eps
                loss_minus = float(loss_fn(model_f64(x64), y64).item())
                p_flat[idx] = orig
                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                err = abs(num_grad - float(autograd_flat[idx].item()))
                if err > max_err:
                    max_err = err
    return max_err


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description="PyTorch 小型 MLP 自动求导与拟合演示")
    parser.add_argument("--quick", action="store_true", help="减少训练步数用于快速冒烟测试")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    steps = args.steps if args.steps is not None else (500 if args.quick else 1500)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # 构造与浏览器实验台一致的带噪正弦数据
    n_samples = 30
    x_np = np.linspace(-0.95, 0.95, n_samples) + rng.uniform(-0.025, 0.025, size=n_samples)
    x_np = np.clip(x_np, -1.0, 1.0)
    y_np = np.sin(np.pi * x_np) + rng.normal(0.0, 0.12, size=n_samples)

    x_train = torch.tensor(x_np, dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)

    grid_np = np.linspace(-1.0, 1.0, 200)
    grid_true = np.sin(np.pi * grid_np)
    x_grid = torch.tensor(grid_np, dtype=torch.float32).unsqueeze(1)
    y_grid_true = torch.tensor(grid_true, dtype=torch.float32).unsqueeze(1)

    model = TinyMLP(hidden_size=args.hidden)
    grad_check_err = check_autograd_against_finite_diff(model, x_train, y_train)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    train_losses: list[float] = []
    test_losses: list[float] = []
    step_axis: list[int] = []

    print(f"=== approx/neural-nets (1 -> {args.hidden} -> 1, lr={args.lr}, steps={steps}, seed={args.seed}) ===")
    print(f"Autograd vs finite-difference max abs error: {grad_check_err:.2e}")
    print(f"{'Step':>6} | {'Train MSE':>10} | {'Test MSE':>10}")
    print("-" * 34)

    log_every = max(1, steps // 5)
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        pred = model(x_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == steps:
            with torch.no_grad():
                t_mse = float(loss_fn(model(x_grid), y_grid_true).item())
            step_axis.append(step)
            train_losses.append(float(loss.item()))
            test_losses.append(t_mse)

        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                t_mse = float(loss_fn(model(x_grid), y_grid_true).item())
            print(f"{step:6d} | {float(loss.item()):10.5f} | {t_mse:10.5f}")

    with torch.no_grad():
        grid_pred = model(x_grid).squeeze(1).numpy()
        final_train_mse = float(loss_fn(model(x_train), y_train).item())
        final_test_mse = float(loss_fn(model(x_grid), y_grid_true).item())

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    ax1.plot(grid_np, grid_true, label="True sin(pi*x)", color=COLORS["ref"], linestyle="--", linewidth=1.8)
    ax1.scatter(x_np, y_np, label="Noisy samples", color=COLORS["reward"], s=24, alpha=0.85, zorder=3)
    ax1.plot(grid_np, grid_pred, label=f"MLP (H={args.hidden})", color=COLORS["value"], linewidth=2.1)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title("PyTorch TinyMLP Curve Fitting")
    ax1.legend(fontsize=8.5)

    ax2.semilogy(step_axis, train_losses, label="Train MSE", color=COLORS["loss"], linewidth=1.9)
    ax2.semilogy(step_axis, test_losses, label="Test MSE (vs true)", color=COLORS["value"], linestyle="--", linewidth=1.7)
    ax2.set_xlabel("Gradient Steps")
    ax2.set_ylabel("MSE Loss (log scale)")
    ax2.set_title("Backpropagation Training Curve")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = save(fig, "neural_nets", args.out)
    print(f"Saved plot -> {out_path}")

    return {
        "grad_check_err": grad_check_err,
        "train_mse": final_train_mse,
        "test_mse": final_test_mse,
    }


if __name__ == "__main__":
    main()
