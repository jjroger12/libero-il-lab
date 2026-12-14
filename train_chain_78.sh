#!/usr/bin/env bash
# chain_78: 四臂补齐链 DP×10 + c10×3 | nohup 安全 | 幂等可断点续跑
set -u
cd ~/libero-il-lab
LOG=chain_78.log
say(){ echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }
declare -A SRC=( [0]=train_g19_b128 [1]=train_task1_b128 [2]=train_g14_b128 [3]=train_g12_b128
  [4]=train_g18_b128 [5]=train_g15_b128 [6]=train_g13_b128 [7]=train_g16_b128
  [8]=train_task8_b128 [9]=train_g11_b128 )
write_fuel(){ python - "${SRC[$1]}" <<'PY'
import json, sys
c = json.load(open(f"outputs/{sys.argv[1]}/checkpoints/last/pretrained_model/train_config.json"))
tid = (c.get("env", {}).get("task_ids") or [None])[0]
json.dump({"episodes": c["dataset"]["episodes"], "env_task_id": tid}, open("/tmp/target_task.json", "w"))
print(f"{len(c['dataset']['episodes'])} eps tid={tid}")
PY
}
ckpt_last(){ if [ -d "$1/checkpoints/last/pretrained_model" ]; then echo "$1/checkpoints/last/pretrained_model";
  else ls -d "$1"/checkpoints/0*/pretrained_model 2>/dev/null | sort | tail -1; fi; }
train_one(){ local arm=$1 cli=$2 dir steps freq
  if [ "$arm" = dp ]; then dir=outputs/dp_task${cli}_b64; steps=3800; freq=950
  else dir=outputs/c10_task${cli}_b128; steps=1900; freq=475; fi
  local final="$dir/checkpoints/$(printf '%06d' "$steps")"
  [ -d "$final/pretrained_model" ] && { say "SKIP train $arm task$cli (末步 ckpt 在盘)"; return 0; }
  say "FUEL $arm task$cli <- $(write_fuel "$cli")"
  if [ "$arm" = dp ]; then
    python run_train_arm.py --policy_type diffusion --batch_size 64 --steps $steps --save_freq $freq \
      --output_dir "$dir" >> log_train_dp_task$cli.txt 2>&1
  else
    python run_train_arm.py --policy_type act --chunk_size 10 --steps $steps --save_freq $freq \
      --output_dir "$dir" >> log_train_c10_task$cli.txt 2>&1
  fi
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -d "$final/pretrained_model" ]; then say "FAIL train $arm task$cli rc=$rc 双验未过 -> 停链"; return 1; fi
  python - "$dir" "$arm" "$cli" <<'PY' | tee -a "$LOG"
import json, sys, glob
d, arm, cli = sys.argv[1:4]
f = sorted(glob.glob(d + "/checkpoints/*/pretrained_model/train_config.json"))
p = json.load(open(f[-1]))["policy"]
if arm == "c10": print(f"[receipt] c10 task{cli}: chunk={p['chunk_size']} nas={p['n_action_steps']}")
else: print(f"[receipt] dp task{cli}: nas={p.get('n_action_steps')} horizon={p.get('horizon')} lr={p.get('optimizer_lr')}")
PY
  say "DONE train $arm task$cli"
}
eval_one(){ local arm=$1 cli=$2 dir log
  [ "$arm" = dp ] && dir=outputs/dp_task${cli}_b64 || dir=outputs/c10_task${cli}_b128
  log=log_eval_${arm}_task${cli}.txt
  grep -q "Success rate" "$log" 2>/dev/null && { say "SKIP eval $arm task$cli"; return 0; }
  local ckpt; ckpt=$(ckpt_last "$dir")
  [ -z "$ckpt" ] && { say "NO ckpt $arm task$cli"; return 1; }
  bash eval_task.sh "$cli" 50 "$ckpt" > "$log" 2>&1 || true
  say "EVAL $arm task$cli: $(grep -o 'Success rate[^,}]*' "$log" | tail -1)"
}

say "=== chain_78 点火 | GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1) ==="
# 阶段0: DP 首训 task8 -> 双验 -> L1 计时 -> L2 正式判决兼冒烟门
train_one dp 8 || exit 1
if ! grep -q "Success rate" log_smoke5_dp_task8.txt 2>/dev/null; then
  t0=$(date +%s)
  bash eval_task.sh 8 5 "$(ckpt_last outputs/dp_task8_b64)" > log_smoke5_dp_task8.txt 2>&1 || true
  say "L1 smoke5 dp8: $(grep -o 'Success rate[^,}]*' log_smoke5_dp_task8.txt | tail -1) | $(( $(date +%s) - t0 ))s"
fi
eval_one dp 8
n=$(grep -oE "\([0-9]+/50" log_eval_dp_task8.txt 2>/dev/null | tail -1 | tr -dc '0-9')
if [ "${n:-0}" -lt 3 ]; then say "HALT: L2 冒烟门未过 (${n:-0}/50 < 3) — 停链保算力, 贴 log 排查"; exit 1; fi
say "冒烟门过: dp task8 = ${n}/50 -> 放行其余 9 训"
# 阶段1: DP 其余 9 (每任务 train->eval 落格)
for cli in 0 1 2 3 4 5 6 7 9; do
  train_one dp "$cli" || { say "HALT at dp task$cli"; exit 1; }
  eval_one dp "$cli"
done
say "DP 十训十评齐 — 进入 c10 尾链"
# 阶段2: c10 × 3 (task1/8/0)
for cli in 1 8 0; do
  train_one c10 "$cli" || { say "HALT at c10 task$cli"; exit 1; }
  eval_one c10 "$cli"
done
say "=== chain_78 收官: DP×10 + c10×3, 13 训 13 评全落格 ==="
