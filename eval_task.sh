#!/usr/bin/env bash
# 结案配方 (task8 实测 9/10): 不设 fps(默认20), 不动任何 processor 文件
# 用法: ./eval_task.sh <task_id> <n_episodes> [checkpoint]
set -euo pipefail
TASK_ID=${1:?用法: eval_task.sh <task_id> <n_episodes> [checkpoint]}
N=${2:?缺少 n_episodes}
CKPT=${3:-Harrysunshine/libero-act-sim-goal}
OUT="outputs/eval_goal_${TASK_ID}_$(date +%m%d_%H%M)"
export HF_HUB_OFFLINE=1
lerobot-eval \
  --env.type=libero --env.task=libero_goal --env.task_ids="[${TASK_ID}]" \
  --eval.n_episodes="$N" --eval.batch_size=1 \
  --env.observation_height=256 --env.observation_width=256 \
  --policy.path="$CKPT" \
  --output_dir="$OUT"
