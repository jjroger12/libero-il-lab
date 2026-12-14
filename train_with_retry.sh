#!/usr/bin/env bash
set -uo pipefail
cd ~/libero-il-lab
export HF_HUB_OFFLINE=0
ulimit -n 65535 2>/dev/null || true
B=128
TID=$(python -c "import json;print(json.load(open('/tmp/target_task.json'))['env_task_id'])")
[ "$TID" = "8" ] || { echo "TID=$TID 非 8, 拒绝启动"; exit 1; }
for attempt in 1 2 3; do
  STEPS=$((243200 / B))
  OUT=outputs/train_task${TID}_b${B}
  echo "=== 尝试 $attempt: steps=$STEPS out=$OUT $(date +%H:%M:%S) ==="
  python run_train.py --steps "$STEPS" --batch_size "$B" --save_freq 475 --output_dir "$OUT" > train_full.log 2>&1
  RC=$?
  if [ "$RC" -eq 0 ] && [ -d "$OUT/checkpoints/last/pretrained_model" ]; then
    echo "$OUT" > /tmp/train_dir.txt
    echo "=== 训练正常结束 (rc=0 且 checkpoint 已验证): $OUT $(date +%H:%M:%S) ==="; exit 0
  fi
  grep -qi "out of memory" train_full.log && { B=$((B/2)); [ "$B" -lt 8 ] && exit 1; continue; }
  echo "=== 训练失败 (rc=$RC), 非 OOM ==="; tail -15 train_full.log; exit "$RC"
done
exit 1
