# openpi HSR JAX evaluation repo

Toyota HSR 用に学習した **JAX/openpi checkpoint** を、LeRobot 形式の評価 episode に対して **offline 推論**し、

- GT と予測軌跡の比較 plot
- episode / task / joint ごとの誤差 CSV
- task ごとの正規化スコア

を出力するための軽量評価 repo です。

この repo は添付の `airoa-evaluation-ICRA-devel-debug_lerobot_dataset` をベースに、

- **JAX-only** に整理
- **PyTorch / websocket / ROS / policy-client** を削除
- **HSR 向け offline evaluator** を追加

したものです。

## 特徴

- **JAX checkpoint 専用**
- **frame-index ベース**で動画を読むため、timestamp drift がある curated dataset でも比較的頑健
- `configs/model_specs/*.yaml` を差し替えるだけで、full finetune / LoRA / 将来の派生 checkpoint に対応しやすい
- 比較指標として、raw error に加えて **GT quantile range で正規化した NMAE / NRMSE / joint score** を出力

## 削除したもの

以下は評価用途に不要なため削除しています。

- `client/`
- `server/`
- `runtime_core/`
- `packages/policy-client/`
- `src/openpi/models_pytorch/`
- websocket / Docker 実行物
- 学習用 optimizer / train script / RLDS loader 一式

## 評価の考え方

各 timestep で

1. `head_rgb`, `hand_rgb`, `state`, `prompt(task)` を入力
2. model から action chunk を推論
3. **chunk の先頭 action** を GT action と比較

します。

GT action は dataset 内の

- `action.state_diff`
- `action.relative`

から HSR 11 次元 action

- `arm_lift_joint`
- `arm_flex_joint`
- `arm_roll_joint`
- `wrist_flex_joint`
- `wrist_roll_joint`
- `gripper`
- `head_pan_joint`
- `head_tilt_joint`
- `base_x`
- `base_y`
- `base_theta`

に変換して比較します。

## 正規化された比較指標

関節ごとのスケール差を吸収するため、評価対象全体の GT から

- `q01`
- `q99`
- `scale = max(q99 - q01, eps)`

を計算し、

- `MAE`
- `RMSE`
- `cumulative_abs_error`
- `normalized_mae = MAE / scale`
- `normalized_rmse = RMSE / scale`
- `normalized_cumulative_abs_error = CAE / scale`

を出力します。

joint score は

- `joint_score = 100 / (1 + normalized_rmse)`

です。

## インストール

```bash
pip install -e .
```

## 使い方

### Full fine-tune checkpoint

```bash
python scripts/evaluate_checkpoint.py \
  --model-spec configs/model_specs/pi05_airoa_hsr_full.yaml \
  --checkpoint /path/to/checkpoints/pi05_airoa_hsr_full/exp_name/8000 \
  --dataset-root /path/to/eval_dataset \
  --episodes-file eval_episodes.txt \
  --output-dir outputs/pi05_airoa_hsr_full_eval
```

### LoRA checkpoint

```bash
python scripts/evaluate_checkpoint.py \
  --model-spec configs/model_specs/pi05_airoa_hsr_lora.yaml \
  --checkpoint /path/to/checkpoints/pi05_airoa_hsr_lora/exp_name/8000 \
  --dataset-root /path/to/eval_dataset \
  --episodes-file eval_episodes.txt \
  --output-dir outputs/pi05_airoa_hsr_lora_eval
```

### 直接 episode を指定

```bash
python scripts/evaluate_checkpoint.py \
  --model-spec configs/model_specs/pi05_airoa_hsr_full.yaml \
  --checkpoint /path/to/checkpoint \
  --dataset-root /path/to/eval_dataset \
  --episodes 13919 13920 13921 \
  --output-dir outputs/debug_eval
```

## 出力

- `plots/<task>/episode_<id>.png`
- `trajectories/<task>/episode_<id>.csv`
- `joint_scales.csv`
- `episode_joint_metrics.csv`
- `episode_scores.csv`
- `task_joint_metrics.csv`
- `task_scores.csv`
- `global_joint_metrics.csv`
- `run_summary.json`

## checkpoint 解決ルール

`--checkpoint` には次のどちらも渡せます。

- `.../<step>` の step ディレクトリ
- `.../exp_name` の experiment ディレクトリ

experiment ディレクトリを渡した場合は、**最大の numeric step** を自動選択します。

## 注意

- この repo は **JAX checkpoint** 専用です。
- dataset 読み込みは **LeRobot local dataset root** を想定しています。
- 動画比較は **frame index ベース**です。timestamp ベース比較ではありません。
- `FASTTokenizer` 系は評価対象外です。pi0.5 HSR checkpoint を主対象にしています。
