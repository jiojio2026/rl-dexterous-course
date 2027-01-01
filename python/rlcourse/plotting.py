"""Matplotlib 无头绘图工具：自动处理可写缓存目录并统一保存到 python/out/。"""

from __future__ import annotations

import os
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PYTHON_ROOT / "out"
CACHE_DIR = PYTHON_ROOT / ".mplcache"


def _ensure_mpl_config() -> None:
    if "MPLCONFIGDIR" in os.environ:
        return
    default_cfg = Path.home() / ".config" / "matplotlib"
    writable = False
    try:
        if default_cfg.exists():
            writable = os.access(default_cfg, os.W_OK)
        else:
            writable = os.access(default_cfg.parent, os.W_OK)
    except OSError:
        writable = False
    if not writable:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(CACHE_DIR)


_ensure_mpl_config()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# 与网页端 src/index.css 保持一致的配色语义
COLORS = {
    "value": "#2563eb",
    "reward": "#ea580c",
    "policy": "#7c3aed",
    "loss": "#dc2626",
    "ref": "#71717a",
    "good": "#16a34a",
    "second": "#0891b2",
    "third": "#db2777",
    "fourth": "#d97706",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "figure.dpi": 130,
        }
    )


def save(fig: plt.Figure, name: str, out_dir: str | Path | None = None) -> Path:
    """将图像保存到 python/out/<name>.png（自动补全扩展名与目录）。"""
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".png") else f"{name}.png"
    path = target_dir / filename
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    return path


__all__ = ["COLORS", "DEFAULT_OUT_DIR", "plt", "save", "setup_style"]
