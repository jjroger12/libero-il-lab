#!/bin/bash
cd ~/libero-il-lab || exit 1
# 闸1: 轮询到双哨兵齐 (done=45 且 batch79 done) — "提前跑审计"的结构性终结
while :; do
  n=$(ls outputs/batch79/*.done 2>/dev/null | wc -l)
  grep -q "batch79 done" outputs/batch79/nohup4.log 2>/dev/null && [ "$n" -eq 45 ] && break
  sleep 60
done
# 闸2: 静场 — 非空即停 (exit 1 只杀本脚本, 终端无恙)
pgrep -af "lerobot-eval|eval_pair79|run_batch79" && { echo "场未净—停"; exit 1; } || echo 场上干净
# 终审计 (严格判据; 期望 {(1,(50,),True): 45})
python3 - <<'PY'
import re, glob, collections
hist = collections.Counter()
for f in sorted(glob.glob("outputs/batch79/*.log")):
    if not re.match(r".*/(a|n10|dp)_t\d+_s\d+\.log$", f): continue
    txt = open(f, errors="replace").read()
    arrs = re.findall(r"'successes': \[([^\]]*)\]", txt)
    L = [len(x.split(",")) for x in arrs]
    same = len(set(x.replace(" ", "") for x in arrs)) == 1
    hist[(txt.count("End of eval"), tuple(L), same)] += 1
print("45格签名分布:", dict(hist))
PY
# 终审 (期望 750×3)
bash verdict_79.sh
