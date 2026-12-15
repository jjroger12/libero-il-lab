#!/usr/bin/env bash
# probe37d: eval_task.sh + 第4参种子基址 (默认1000), 其余逐字一致
set -euo pipefail
TASK_ID=${1:?}; N=${2:?}; CKPT=${3:?}; SEED=${4:-1000}
SEEDFLAG="--seed"
OUT="outputs/eval_goal_${TASK_ID}_$(date +%m%d_%H%M%S)_s${SEED}"
echo "OUT=$OUT"
export HF_HUB_OFFLINE=1
lerobot-eval \
  --env.type=libero --env.task=libero_goal --env.task_ids="[${TASK_ID}]" \
  --eval.n_episodes="$N" --eval.batch_size=1 \
  --env.observation_height=256 --env.observation_width=256 \
  --policy.path="$CKPT" \
  --output_dir="$OUT" \
  "${SEEDFLAG}=${SEED}"
