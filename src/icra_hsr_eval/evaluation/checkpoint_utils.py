from __future__ import annotations

import logging
from pathlib import Path

from icra_hsr_eval.shared import normalize as _normalize


def resolve_checkpoint_step_dir(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path).expanduser().resolve()
    if path.name == "params":
        return path.parent
    if (path / "params").exists():
        return path
    step_dirs = sorted((p for p in path.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if step_dirs:
        resolved = step_dirs[-1]
        logging.info("Resolved latest checkpoint step dir: input=%s resolved=%s", path, resolved)
        return resolved
    raise FileNotFoundError(
        f"Could not resolve a checkpoint step directory from {checkpoint_path}. Expected either a step dir containing 'params' or an experiment dir with numeric step subdirectories."
    )


def load_checkpoint_norm_stats(step_dir: str | Path, asset_id: str):
    step_dir = Path(step_dir)
    norm_dir = step_dir / "assets" / asset_id
    return _normalize.load(norm_dir)
