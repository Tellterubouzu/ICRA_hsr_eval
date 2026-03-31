from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sanitize_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return sanitized or "unknown"


def plot_episode_trajectories(
    output_path: str | Path,
    *,
    task: str,
    episode_index: int,
    timestamps: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    joint_names: list[str] | tuple[str, ...],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(joint_names), 1, figsize=(16, max(2 * len(joint_names), 8)), sharex=True)
    if len(joint_names) == 1:
        axes = [axes]
    for idx, joint_name in enumerate(joint_names):
        ax = axes[idx]
        ax.plot(timestamps, pred[:, idx], label=f"{joint_name} (pred)")
        ax.plot(timestamps, gt[:, idx], label=f"{joint_name} (gt)")
        ax.set_ylabel(joint_name)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("timestamp")
    fig.suptitle(f"{task} | episode {episode_index}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
