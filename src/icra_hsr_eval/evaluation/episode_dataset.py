from __future__ import annotations

import dataclasses
import io
import json
import logging
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq

from icra_hsr_eval.evaluation.video_reader import IndexedVideoReader


@dataclasses.dataclass(frozen=True)
class EpisodeFrame:
    episode_index: int
    task: str
    prompt: str
    timestep_index: int
    timestamp: float
    head_rgb: np.ndarray
    hand_rgb: np.ndarray
    state: np.ndarray
    gt_action: np.ndarray


class LocalLeRobotMetadata:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.tasks = self._load_tasks()

    def _load_tasks(self) -> dict[int, str]:
        tasks_path = self.root / "meta" / "tasks.jsonl"
        tasks: dict[int, str] = {}
        if not tasks_path.exists():
            return tasks
        with tasks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tasks[int(row["task_index"])] = str(row["task"])
        return tasks

    @property
    def fps(self) -> int:
        return int(self.info["fps"])

    @property
    def total_episodes(self) -> int:
        return int(self.info["total_episodes"])

    @property
    def chunks_size(self) -> int:
        return int(self.info["chunks_size"])

    @property
    def data_path(self) -> str:
        return str(self.info["data_path"])

    @property
    def video_path(self) -> str | None:
        return self.info.get("video_path")

    @property
    def features(self) -> dict[str, dict[str, Any]]:
        return dict(self.info["features"])

    @property
    def camera_keys(self) -> tuple[str, ...]:
        keys = []
        for name, spec in self.features.items():
            if spec.get("dtype") in {"video", "image"}:
                keys.append(name)
        return tuple(keys)

    def _format_path(self, template: str, *, episode_index: int, video_key: str | None = None) -> Path:
        chunk = episode_index // self.chunks_size
        kwargs = {
            "episode_index": episode_index,
            "episode_chunk": chunk,
            "chunk_index": chunk,
            "chunk_idx": chunk,
            "file_index": episode_index,
        }
        if video_key is not None:
            kwargs["video_key"] = video_key
        return Path(template.format(**kwargs))

    def parquet_path(self, episode_index: int) -> Path:
        return self.root / self._format_path(self.data_path, episode_index=episode_index)

    def video_file(self, episode_index: int, video_key: str) -> Path:
        if self.video_path is None:
            raise ValueError("Dataset metadata does not define video_path")
        return self.root / self._format_path(self.video_path, episode_index=episode_index, video_key=video_key)


def _decode_image_payload(root: Path, payload: Any) -> np.ndarray:
    from PIL import Image

    if isinstance(payload, np.ndarray):
        return payload
    if isinstance(payload, dict):
        raw_bytes = payload.get("bytes") or payload.get("byte")
        path = payload.get("path")
        if raw_bytes is not None:
            return np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
        if path:
            image_path = Path(path)
            if not image_path.is_absolute():
                image_path = root / image_path
            return np.asarray(Image.open(image_path).convert("RGB"))
    if isinstance(payload, str):
        image_path = Path(payload)
        if not image_path.is_absolute():
            image_path = root / image_path
        from PIL import Image

        return np.asarray(Image.open(image_path).convert("RGB"))
    raise ValueError(f"Unsupported image payload type: {type(payload)}")


def _column_to_numpy(values: list[Any]) -> np.ndarray:
    if not values:
        return np.asarray([])
    if isinstance(values[0], (list, tuple, np.ndarray)):
        return np.asarray(values)
    return np.asarray(values)


def combine_hsr_actions(state_diff: np.ndarray, relative: np.ndarray) -> np.ndarray:
    arm = state_diff[..., :5]
    gripper = relative[..., 5:6]
    head = state_diff[..., 6:8]
    base = relative[..., -3:]
    return np.concatenate([arm, gripper, head, base], axis=-1)


class EpisodeSequence:
    def __init__(self, root: str | Path, episode_index: int):
        self.meta = LocalLeRobotMetadata(root)
        self.root = self.meta.root
        self.episode_index = int(episode_index)
        self._table = self._load_table()
        self.length = int(len(self._table["timestamp"]))
        task_idx = int(self._table.get("task_index", np.zeros((self.length,), dtype=np.int64))[0])
        self.task = self.meta.tasks.get(task_idx, f"task_{task_idx}")
        prompts = self._table.get("prompt")
        if prompts is None or len(prompts) == 0:
            self.prompt = self.task
        else:
            first_prompt = prompts[0]
            self.prompt = str(first_prompt if first_prompt is not None else self.task)
        self._video_readers: dict[str, IndexedVideoReader] = {}
        self._image_columns = {
            key for key, spec in self.meta.features.items() if spec.get("dtype") == "image"
        }
        self._video_columns = {
            key for key, spec in self.meta.features.items() if spec.get("dtype") == "video"
        }
        logging.info(
            "Loaded episode parquet: episode=%d length=%d task=%s path=%s",
            self.episode_index,
            self.length,
            self.task,
            self.meta.parquet_path(self.episode_index),
        )

    def _load_table(self) -> dict[str, Any]:
        parquet_path = self.meta.parquet_path(self.episode_index)
        parquet_file = pq.ParquetFile(parquet_path)
        available = set(parquet_file.schema.names)
        requested = [
            "timestamp",
            "prompt",
            "task_index",
            "observation.state",
            "action.state_diff",
            "action.relative",
        ]
        for key in self.meta.camera_keys:
            if self.meta.features[key].get("dtype") == "image":
                requested.append(key)
        columns = [name for name in requested if name in available]
        table = parquet_file.read(columns=columns, use_threads=False)
        output: dict[str, Any] = {}
        for name in table.column_names:
            output[name] = table.column(name).to_pylist()
        output["timestamp"] = np.asarray(output["timestamp"], dtype=np.float32)
        output["observation.state"] = _column_to_numpy(output["observation.state"]).astype(np.float32)
        output["action.state_diff"] = _column_to_numpy(output["action.state_diff"]).astype(np.float32)
        output["action.relative"] = _column_to_numpy(output["action.relative"]).astype(np.float32)
        if "task_index" in output:
            output["task_index"] = np.asarray(output["task_index"], dtype=np.int64)
        return output

    def _get_image(self, key: str, timestep_index: int) -> np.ndarray:
        if key in self._video_columns:
            reader = self._video_readers.get(key)
            if reader is None:
                path = self.meta.video_file(self.episode_index, key)
                reader = IndexedVideoReader(path)
                self._video_readers[key] = reader
                logging.info(
                    "Opened episode video reader: episode=%d key=%s path=%s",
                    self.episode_index,
                    key,
                    path,
                )
            return reader.read(timestep_index)
        payloads = self._table[key]
        return _decode_image_payload(self.root, payloads[timestep_index])

    def iter_frames(self) -> Iterator[EpisodeFrame]:
        states = self._table["observation.state"]
        gt_actions = combine_hsr_actions(self._table["action.state_diff"], self._table["action.relative"])
        timestamps = self._table["timestamp"]
        for t in range(self.length):
            yield EpisodeFrame(
                episode_index=self.episode_index,
                task=self.task,
                prompt=self.prompt,
                timestep_index=t,
                timestamp=float(timestamps[t]),
                head_rgb=self._get_image("observation.image.head", t),
                hand_rgb=self._get_image("observation.image.hand", t),
                state=np.asarray(states[t], dtype=np.float32),
                gt_action=np.asarray(gt_actions[t], dtype=np.float32),
            )

    def close(self) -> None:
        for reader in self._video_readers.values():
            reader.close()
        self._video_readers.clear()

    def __enter__(self) -> "EpisodeSequence":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
