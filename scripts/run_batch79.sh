#!/bin/bash
exec 9>"$HOME/libero-il-lab/outputs/batch79/.lock"; flock -n 9 || { echo "BATCH ALREADY RUNNING - stop"; exit 1; }
pgrep -f lerobot-eval >/dev/null && { echo "eval in field - kill first"; exit 1; }
set -u
DPSTEP="003800"   # ← 从①屏上抄; 空着跑 = 闸开火, 这就是要的
[ -n "$DPSTEP" ] || { echo "DPSTEP 空—停: 先跑内层 ls"; exit 1; }
mkdir -p outputs/batch79
declare -A G=( [0]=g19 [3]=g12 [5]=g15 [6]=g13 [9]=g11 )
for t in 0 3 5 6 9; do
  for arm in a n d; do
    case $arm in
      a) CK="outputs/train_${G[$t]}_b128/checkpoints/001900/pretrained_model"; TAG=a;;
      n) CK="outputs/variants/n10_${G[$t]}_b128"; TAG=n10;;
      d) CK="outputs/dp_task${t}_b64/checkpoints/${DPSTEP}/pretrained_model"; TAG=dp;;
    esac
    for s in 0 1 2; do
      L="outputs/batch79/${TAG}_t${t}_s${s}"
      [ -f "$L.done" ] && continue
      bash eval_pair79.sh "$t" 50 "$CK" "$s" > "$L.log" 2>&1
      grep -q "End of eval" "$L.log" && touch "$L.done"
    done
  done
done
echo "batch79 done"
