from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import yaml

from icra_hsr_eval.models import pi0_config


@dataclasses.dataclass(frozen=True)
class InferenceSpec:
    num_steps: int = 10


@dataclasses.dataclass(frozen=True)
class DataSpec:
    robot: str = "toyota_hsr"
    asset_id: str = "airoa_hsr"
    use_quantile_norm: bool = True
    default_prompt: str | None = None
    adapt_to_pi: bool = True
    convert_gripper: bool = False
    joint_names: tuple[str, ...] = (
        "arm_lift_joint",
        "arm_flex_joint",
        "arm_roll_joint",
        "wrist_flex_joint",
        "wrist_roll_joint",
        "gripper",
        "head_pan_joint",
        "head_tilt_joint",
        "base_x",
        "base_y",
        "base_theta",
    )


@dataclasses.dataclass(frozen=True)
class ModelConfigSpec:
    type: str = "pi0"
    pi05: bool = True
    action_dim: int = 32
    action_horizon: int = 16
    max_token_len: int = 200
    dtype: str = "bfloat16"
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"

    def to_config(self) -> pi0_config.Pi0Config:
        if self.type != "pi0":
            raise ValueError(f"Unsupported model type for JAX evaluation repo: {self.type}")
        return pi0_config.Pi0Config(
            pi05=self.pi05,
            action_dim=self.action_dim,
            action_horizon=self.action_horizon,
            max_token_len=self.max_token_len,
            dtype=self.dtype,
            paligemma_variant=self.paligemma_variant,
            action_expert_variant=self.action_expert_variant,
        )


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    model: ModelConfigSpec
    data: DataSpec
    inference: InferenceSpec = dataclasses.field(default_factory=InferenceSpec)


def _coerce_dataclass(cls, data: dict[str, Any]):
    field_names = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in data.items() if k in field_names}
    return cls(**filtered)


def load_model_spec(path: str | pathlib.Path) -> ModelSpec:
    path = pathlib.Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid model spec YAML at {path}")
    model = _coerce_dataclass(ModelConfigSpec, raw.get("model", {}))
    data = _coerce_dataclass(DataSpec, raw.get("data", {}))
    inference = _coerce_dataclass(InferenceSpec, raw.get("inference", {}))
    name = str(raw.get("name", path.stem))
    return ModelSpec(name=name, model=model, data=data, inference=inference)
