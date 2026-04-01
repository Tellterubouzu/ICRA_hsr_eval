from __future__ import annotations

from collections.abc import Sequence
import pathlib
from typing import Any

import jax
import jax.numpy as jnp

import icra_hsr_eval.transforms as transforms
from icra_hsr_eval.evaluation import checkpoint_utils
from icra_hsr_eval.evaluation import specs as eval_specs
from icra_hsr_eval.models import model as _model
from icra_hsr_eval.policies import hsr_policy
from icra_hsr_eval.policies.policy import Policy


def build_hsr_transforms(
    spec: eval_specs.ModelSpec,
    norm_stats: dict[str, transforms.NormStats],
) -> tuple[Sequence[transforms.DataTransformFn], Sequence[transforms.DataTransformFn]]:
    tokenizer = _model_tokenizer(spec.model.max_token_len)
    input_transforms: list[transforms.DataTransformFn] = [
        transforms.InjectDefaultPrompt(spec.data.default_prompt),
        hsr_policy.HSRInputs(
            action_dim=spec.model.action_dim,
            adapt_to_pi=spec.data.adapt_to_pi,
            convert_gripper=spec.data.convert_gripper,
        ),
        transforms.Normalize(norm_stats, use_quantiles=spec.data.use_quantile_norm),
        transforms.ResizeImages(height=224, width=224),
        transforms.TokenizePrompt(tokenizer=tokenizer, discrete_state_input=spec.model.pi05),
        transforms.PadStatesAndActions(model_action_dim=spec.model.action_dim),
    ]
    output_transforms: list[transforms.DataTransformFn] = [
        transforms.Unnormalize(norm_stats, use_quantiles=spec.data.use_quantile_norm),
        hsr_policy.HSROutputs(
            adapt_to_pi=spec.data.adapt_to_pi,
            convert_gripper=spec.data.convert_gripper,
        ),
    ]
    return input_transforms, output_transforms


def _model_tokenizer(max_len: int):
    from icra_hsr_eval.models import tokenizer as _tokenizer

    return _tokenizer.PaligemmaTokenizer(max_len=max_len)


def create_policy_from_checkpoint(
    spec: eval_specs.ModelSpec,
    checkpoint_path: pathlib.Path | str,
    *,
    sample_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[Policy, pathlib.Path, dict[str, transforms.NormStats]]:
    step_dir = checkpoint_utils.resolve_checkpoint_step_dir(checkpoint_path)
    params_dir = step_dir / "params"
    params = _model.restore_params(params_dir, dtype=jnp.bfloat16)
    model = spec.model.to_config().load(params)
    norm_stats = checkpoint_utils.load_checkpoint_norm_stats(step_dir, spec.data.asset_id)
    input_transforms, output_transforms = build_hsr_transforms(spec, norm_stats)
    policy = Policy(
        model,
        rng=jax.random.key(seed),
        transforms=input_transforms,
        output_transforms=output_transforms,
        sample_kwargs=sample_kwargs or {"num_steps": spec.inference.num_steps},
        metadata={"model_spec": spec.name, "checkpoint_step_dir": str(step_dir)},
    )
    return policy, step_dir, norm_stats
