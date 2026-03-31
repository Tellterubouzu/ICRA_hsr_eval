from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def compute_joint_scales(ground_truth: Iterable[np.ndarray], *, eps: float = 1e-6) -> dict[str, np.ndarray]:
    stacked = np.concatenate([np.asarray(arr, dtype=np.float64) for arr in ground_truth], axis=0)
    q01 = np.quantile(stacked, 0.01, axis=0)
    q99 = np.quantile(stacked, 0.99, axis=0)
    scale = np.maximum(q99 - q01, eps)
    return {"q01": q01, "q99": q99, "scale": scale}


def joint_score_from_nrmse(nrmse: float) -> float:
    return 100.0 / (1.0 + float(nrmse))


def per_joint_metrics(pred: np.ndarray, gt: np.ndarray, scales: np.ndarray) -> dict[str, np.ndarray]:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(gt, dtype=np.float64)
    abs_err = np.abs(err)
    sq_err = np.square(err)
    mae = np.mean(abs_err, axis=0)
    rmse = np.sqrt(np.mean(sq_err, axis=0))
    cae = np.sum(abs_err, axis=0)
    nmae = mae / scales
    nrmse = rmse / scales
    ncae = cae / scales
    score = np.asarray([joint_score_from_nrmse(x) for x in nrmse], dtype=np.float64)
    return {
        "cae": cae,
        "mae": mae,
        "rmse": rmse,
        "ncae": ncae,
        "nmae": nmae,
        "nrmse": nrmse,
        "score": score,
    }


def aggregate_records(records: list[dict], group_keys: list[str]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    output: list[dict] = []
    for key, rows in grouped.items():
        total_frames = sum(int(r["num_frames"]) for r in rows)
        total_cae = sum(float(r["cumulative_abs_error"]) for r in rows)
        total_ncae = sum(float(r["normalized_cumulative_abs_error"]) for r in rows)
        weighted_mae = sum(float(r["mae"]) * int(r["num_frames"]) for r in rows) / max(total_frames, 1)
        weighted_rmse = np.sqrt(
            sum((float(r["rmse"]) ** 2) * int(r["num_frames"]) for r in rows) / max(total_frames, 1)
        )
        weighted_nmae = sum(float(r["normalized_mae"]) * int(r["num_frames"]) for r in rows) / max(total_frames, 1)
        weighted_nrmse = np.sqrt(
            sum((float(r["normalized_rmse"]) ** 2) * int(r["num_frames"]) for r in rows) / max(total_frames, 1)
        )
        result = {k: v for k, v in zip(group_keys, key, strict=True)}
        result.update(
            {
                "num_frames": total_frames,
                "cumulative_abs_error": total_cae,
                "normalized_cumulative_abs_error": total_ncae,
                "mae": weighted_mae,
                "rmse": weighted_rmse,
                "normalized_mae": weighted_nmae,
                "normalized_rmse": weighted_nrmse,
                "joint_score": joint_score_from_nrmse(weighted_nrmse),
            }
        )
        output.append(result)
    return output
