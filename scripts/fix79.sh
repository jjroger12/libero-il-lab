#!/bin/bash
cd ~/libero-il-lab || exit 1
kill 4138748 4140745 2>/dev/null
pkill -f run_batch79.sh 2>/dev/null          # ← 上贴漏环: 包装本身 (R1/R2 幸存即它挡闸)
pkill -f eval_pair79.sh 2>/dev/null; pkill -f lerobot-eval 2>/dev/null
sleep 3
pgrep -af "lerobot-eval|eval_pair79|run_batch79" && { echo "场上未净—停, 手工清"; exit 1; } || echo 场上干净
python3 - <<'PY'
import re
cells = [f"{a}_t{t}_s{s}" for a in ("a","n10","dp") for t in (0,3,5,6,9) for s in (0,1,2)]
bad = []
for c in cells:
    try: txt = open(f"outputs/batch79/{c}.log", errors="replace").read()
    except FileNotFoundError: bad.append(c); continue
    arrs = re.findall(r"'successes': \[([^\]]*)\]", txt)
    L = [len(x.split(",")) for x in arrs]
    same = len(set(x.replace(" ", "") for x in arrs)) == 1
    if not (txt.count("End of eval") == 1 and L == [50] and same): bad.append(c)
print("待补:", bad)
open("/tmp/redo79.txt","w").write("\n".join(bad))
PY
while read c; do [ -n "$c" ] && rm -f "outputs/batch79/${c}.done" "outputs/batch79/${c}.log"; done < /tmp/redo79.txt
nohup bash run_batch79.sh > outputs/batch79/nohup4.log 2>&1 &
echo "终跑PID=$!"
