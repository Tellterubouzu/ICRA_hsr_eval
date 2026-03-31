# Evaluation repo notes

## What this repo adds

- JAX-only offline evaluation pipeline for Toyota HSR openpi checkpoints
- Frame-index-based LeRobot local dataset reader
- Trajectory plotting against ground truth
- Raw and normalized joint metrics
- CSV reporting for episode / task / joint summaries
- YAML model specs for full fine-tune and LoRA checkpoints

## What was removed from the base repo

- `client/`
- `server/`
- `runtime_core/`
- `deploy/`
- `packages/policy-client/`
- `src/openpi/models_pytorch/`
- Docker / websocket / ROS serving utilities
- training-only scripts and loaders that are not needed for offline evaluation

## Main entry point

- `scripts/evaluate_checkpoint.py`

## Main new modules

- `src/openpi/evaluation/specs.py`
- `src/openpi/evaluation/checkpoint_utils.py`
- `src/openpi/evaluation/episode_dataset.py`
- `src/openpi/evaluation/video_reader.py`
- `src/openpi/evaluation/metrics.py`
- `src/openpi/evaluation/plotting.py`
- `src/openpi/evaluation/reporting.py`
