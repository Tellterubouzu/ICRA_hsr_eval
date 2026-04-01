from __future__ import annotations

import dataclasses

import einops
import numpy as np
from PIL import Image

from icra_hsr_eval import transforms


@dataclasses.dataclass(frozen=True)
class HSRInputs(transforms.DataTransformFn):
    """Transforms raw Toyota HSR observations into openpi model inputs."""

    action_dim: int
    adapt_to_pi: bool = True
    convert_gripper: bool = False

    def __call__(self, data: dict) -> dict:
        data = _decode_hsr(data, adapt_to_pi=self.adapt_to_pi, convert_gripper=self.convert_gripper)
        state = transforms.pad_to_dim(data["state"], self.action_dim)
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": np.zeros_like(data["hand_rgb"]),
                "left_wrist_0_rgb": data["hand_rgb"],
                "right_wrist_0_rgb": data["head_rgb"],
            },
            "image_mask": {
                "base_0_rgb": np.False_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi, convert_gripper=self.convert_gripper)
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class HSROutputs(transforms.DataTransformFn):
    adapt_to_pi: bool = True
    convert_gripper: bool = False

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :16])
        actions = _decode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
        return {
            "actions": _encode_actions(
                actions,
                adapt_to_pi=self.adapt_to_pi,
                convert_gripper=self.convert_gripper,
            )
        }


def _normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def _gripper_to_angular(value):
    value = _unnormalize(value, min_val=0, max_val=0.032) + 0.01844

    def linear_to_radian(linear_position, arm_length, horn_radius):
        inner = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return np.arcsin(np.clip(inner, -1.0, 1.0))

    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)
    return _normalize(value, min_val=0.4, max_val=1.5)


def _gripper_from_angular(value):
    value = _unnormalize(value, min_val=0.4, max_val=1.5)
    return _normalize(value, min_val=1.0, max_val=0.0)


def _gripper_from_angular_inv(value):
    value = _unnormalize(value, min_val=1.0, max_val=0.0)
    return _normalize(value, min_val=0.4, max_val=1.5)


def _decode_hsr(data: dict, *, adapt_to_pi: bool = False, convert_gripper: bool = False) -> dict:
    state = np.asarray(data["state"])
    state = _decode_state(state, adapt_to_pi=adapt_to_pi, convert_gripper=convert_gripper)

    if "actions" in data:
        actions = np.asarray(data["actions"])
        actions = _decode_actions(actions, adapt_to_pi=adapt_to_pi)
        data["actions"] = actions

    def convert_image(img):
        img = np.asarray(img)
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        if img.ndim == 3 and img.shape[0] == 3:
            img = einops.rearrange(img, "c h w -> h w c")
        img = Image.fromarray(img)
        img = img.resize((224, 224), Image.Resampling.BICUBIC)
        return np.array(img)

    data["head_rgb"] = convert_image(data["head_rgb"])
    data["hand_rgb"] = convert_image(data["hand_rgb"])
    data["state"] = state
    return data


def _decode_state(state: np.ndarray, *, adapt_to_pi: bool = False, convert_gripper: bool = False) -> np.ndarray:
    if not adapt_to_pi:
        return state
    new_state = np.zeros(shape=(14,), dtype=np.float32)
    aligned_ids = [0, 1, 2, 3, 4, 6, 11, 12]
    new_state[aligned_ids] = state
    if convert_gripper:
        new_state[6] = _gripper_to_angular(new_state[6])
    return new_state


def _decode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if not adapt_to_pi:
        return actions
    new_actions = np.zeros(shape=(actions.shape[0], 16), dtype=np.float32)
    aligned_ids = [0, 1, 2, 3, 4, 6, 11, 12, 13, 14, 15]
    new_actions[:, aligned_ids] = actions
    return new_actions


def _decode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if not adapt_to_pi:
        return actions
    aligned_ids = [0, 1, 2, 3, 4, 6, 11, 12, 13, 14, 15]
    return actions[:, aligned_ids]


def _encode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False, convert_gripper: bool = False) -> np.ndarray:
    if adapt_to_pi and convert_gripper:
        actions[:, 5] = _gripper_from_angular(actions[:, 5])
    return actions


def _encode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False, convert_gripper: bool = False) -> np.ndarray:
    if adapt_to_pi and convert_gripper:
        actions[:, 6] = _gripper_from_angular_inv(actions[:, 6])
    return actions
