from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import tyro
from tqdm.auto import tqdm

from icra_hsr_eval.evaluation.episode_dataset import EpisodeSequence
from icra_hsr_eval.evaluation.episode_dataset import LocalLeRobotMetadata
from icra_hsr_eval.evaluation.metrics import aggregate_records, compute_joint_scales, per_joint_metrics
from icra_hsr_eval.evaluation.plotting import plot_episode_trajectories, sanitize_name
from icra_hsr_eval.evaluation.reporting import write_csv
from icra_hsr_eval.evaluation.specs import load_model_spec
from icra_hsr_eval.policies.policy_config import create_policy_from_checkpoint


@dataclasses.dataclass
class Args:
    model_spec: Path
    checkpoint: Path
    dataset_root: Path
    output_dir: Path
    episodes: list[int] = dataclasses.field(default_factory=list)
    episodes_file: Path | None = None
    max_episodes: int | None = None
    plot_limit: int | None = None
    save_trajectory_csv: bool = True
    seed: int = 0
    num_steps: int | None = None
    log_level: str = "INFO"


def _read_episode_indices(path: Path) -> list[int]:
    tokens = re.findall(r"\d+", path.read_text())
    return [int(x) for x in tokens]


def _resolve_episode_indices(args: Args, total_episodes: int) -> list[int]:
    if args.episodes_file is not None:
        episode_indices = _read_episode_indices(args.episodes_file)
    elif args.episodes:
        episode_indices = list(args.episodes)
    else:
        episode_indices = list(range(total_episodes))
    episode_indices = [ep for ep in episode_indices if 0 <= ep < total_episodes]
    if args.max_episodes is not None:
        episode_indices = episode_indices[: args.max_episodes]
    return episode_indices


def _make_trajectory_rows(timestamps: np.ndarray, pred: np.ndarray, gt: np.ndarray, joint_names: list[str]) -> list[dict]:
    rows = []
    for idx, t in enumerate(timestamps.tolist()):
        row = {"timestep_index": idx, "timestamp": float(t)}
        for joint_idx, joint_name in enumerate(joint_names):
            row[f"{joint_name}_pred"] = float(pred[idx, joint_idx])
            row[f"{joint_name}_gt"] = float(gt[idx, joint_idx])
        rows.append(row)
    return rows


def main(args: Args) -> None:
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    spec = load_model_spec(args.model_spec)
    sample_kwargs = {"num_steps": args.num_steps or spec.inference.num_steps}
    policy, resolved_step_dir, _ = create_policy_from_checkpoint(
        spec,
        args.checkpoint,
        sample_kwargs=sample_kwargs,
        seed=args.seed,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    joint_names = list(spec.data.joint_names)
    total_episodes = LocalLeRobotMetadata(args.dataset_root).total_episodes
    episode_indices = _resolve_episode_indices(args, total_episodes)
    logging.info("Evaluating %d episodes using checkpoint %s", len(episode_indices), resolved_step_dir)

    trajectories: list[dict] = []
    plot_budget = args.plot_limit
    for episode_index in tqdm(episode_indices, desc="Evaluating episodes"):
        with EpisodeSequence(args.dataset_root, episode_index) as episode:
            timestamps: list[float] = []
            pred_actions: list[np.ndarray] = []
            gt_actions: list[np.ndarray] = []
            for frame in episode.iter_frames():
                obs = {
                    "head_rgb": frame.head_rgb,
                    "hand_rgb": frame.hand_rgb,
                    "state": frame.state,
                    "prompt": frame.prompt,
                }
                pred = policy.infer(obs)["actions"]
                pred_step = np.asarray(pred[0], dtype=np.float32)[: len(joint_names)]
                gt_step = np.asarray(frame.gt_action, dtype=np.float32)[: len(joint_names)]
                timestamps.append(frame.timestamp)
                pred_actions.append(pred_step)
                gt_actions.append(gt_step)

            pred_arr = np.stack(pred_actions, axis=0)
            gt_arr = np.stack(gt_actions, axis=0)
            ts_arr = np.asarray(timestamps, dtype=np.float32)
            task_name = episode.task
            trajectories.append(
                {
                    "episode_index": episode_index,
                    "task": task_name,
                    "timestamps": ts_arr,
                    "pred": pred_arr,
                    "gt": gt_arr,
                }
            )

            task_dir = output_dir / "plots" / sanitize_name(task_name)
            if plot_budget is None or plot_budget > 0:
                plot_episode_trajectories(
                    task_dir / f"episode_{episode_index:06d}.png",
                    task=task_name,
                    episode_index=episode_index,
                    timestamps=ts_arr,
                    pred=pred_arr,
                    gt=gt_arr,
                    joint_names=joint_names,
                )
                if plot_budget is not None:
                    plot_budget -= 1

            if args.save_trajectory_csv:
                traj_dir = output_dir / "trajectories" / sanitize_name(task_name)
                write_csv(
                    traj_dir / f"episode_{episode_index:06d}.csv",
                    _make_trajectory_rows(ts_arr, pred_arr, gt_arr, joint_names),
                )

    scales = compute_joint_scales([traj["gt"] for traj in trajectories])
    scale_vec = scales["scale"]

    common = {
        "checkpoint_input_path": str(args.checkpoint.expanduser().resolve()),
        "resolved_checkpoint_step_dir": str(resolved_step_dir),
        "model_spec": str(args.model_spec.expanduser().resolve()),
        "dataset_root": str(args.dataset_root.expanduser().resolve()),
    }

    joint_scales_rows = []
    for idx, joint_name in enumerate(joint_names):
        joint_scales_rows.append(
            {
                **common,
                "joint_name": joint_name,
                "q01": float(scales["q01"][idx]),
                "q99": float(scales["q99"][idx]),
                "scale": float(scale_vec[idx]),
            }
        )

    episode_joint_rows = []
    episode_score_rows = []
    for traj in trajectories:
        metrics = per_joint_metrics(traj["pred"], traj["gt"], scale_vec)
        for joint_idx, joint_name in enumerate(joint_names):
            episode_joint_rows.append(
                {
                    **common,
                    "task": traj["task"],
                    "episode_index": int(traj["episode_index"]),
                    "joint_name": joint_name,
                    "num_frames": int(traj["gt"].shape[0]),
                    "cumulative_abs_error": float(metrics["cae"][joint_idx]),
                    "normalized_cumulative_abs_error": float(metrics["ncae"][joint_idx]),
                    "mae": float(metrics["mae"][joint_idx]),
                    "rmse": float(metrics["rmse"][joint_idx]),
                    "normalized_mae": float(metrics["nmae"][joint_idx]),
                    "normalized_rmse": float(metrics["nrmse"][joint_idx]),
                    "joint_score": float(metrics["score"][joint_idx]),
                }
            )
        episode_score_rows.append(
            {
                **common,
                "task": traj["task"],
                "episode_index": int(traj["episode_index"]),
                "num_frames": int(traj["gt"].shape[0]),
                "mean_joint_score": float(np.mean(metrics["score"])),
                "mean_normalized_rmse": float(np.mean(metrics["nrmse"])),
                "mean_normalized_mae": float(np.mean(metrics["nmae"])),
            }
        )

    task_joint_rows = aggregate_records(episode_joint_rows, [
        "checkpoint_input_path",
        "resolved_checkpoint_step_dir",
        "model_spec",
        "dataset_root",
        "task",
        "joint_name",
    ])
    global_joint_rows = aggregate_records(episode_joint_rows, [
        "checkpoint_input_path",
        "resolved_checkpoint_step_dir",
        "model_spec",
        "dataset_root",
        "joint_name",
    ])

    task_scores = []
    task_to_joint_rows: dict[str, list[dict]] = {}
    for row in task_joint_rows:
        task_to_joint_rows.setdefault(str(row["task"]), []).append(row)
    for task, rows in sorted(task_to_joint_rows.items()):
        worst_joint = max(rows, key=lambda r: float(r["normalized_rmse"]))
        task_scores.append(
            {
                **common,
                "task": task,
                "num_joints": len(rows),
                "mean_joint_score": float(np.mean([float(r["joint_score"]) for r in rows])),
                "mean_normalized_rmse": float(np.mean([float(r["normalized_rmse"]) for r in rows])),
                "mean_normalized_mae": float(np.mean([float(r["normalized_mae"]) for r in rows])),
                "total_cumulative_abs_error": float(np.sum([float(r["cumulative_abs_error"]) for r in rows])),
                "worst_joint_name": str(worst_joint["joint_name"]),
                "worst_joint_normalized_rmse": float(worst_joint["normalized_rmse"]),
            }
        )

    summary = {
        "num_episodes": len(trajectories),
        "checkpoint_input_path": common["checkpoint_input_path"],
        "resolved_checkpoint_step_dir": common["resolved_checkpoint_step_dir"],
        "model_spec": common["model_spec"],
        "dataset_root": common["dataset_root"],
        "overall_mean_joint_score": float(np.mean([float(r["joint_score"]) for r in global_joint_rows])) if global_joint_rows else None,
        "overall_mean_normalized_rmse": float(np.mean([float(r["normalized_rmse"]) for r in global_joint_rows])) if global_joint_rows else None,
    }

    write_csv(output_dir / "joint_scales.csv", joint_scales_rows)
    write_csv(output_dir / "episode_joint_metrics.csv", episode_joint_rows)
    write_csv(output_dir / "episode_scores.csv", episode_score_rows)
    write_csv(output_dir / "task_joint_metrics.csv", task_joint_rows)
    write_csv(output_dir / "task_scores.csv", task_scores)
    write_csv(output_dir / "global_joint_metrics.csv", global_joint_rows)
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logging.info("Finished evaluation. Results written to %s", output_dir)


if __name__ == "__main__":
    main(tyro.cli(Args))
