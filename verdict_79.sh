#!/usr/bin/env bash
# verdict_79: 集级配对 McNemar exact 双侧 | 数据: batch79/*.log (successes 数组) | 与预注册页逐字对齐
python3 - <<'PY'
import re, glob, collections
from math import comb
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k+1)) / 2**n)
D = collections.defaultdict(dict)   # D[(臂, task)][基址] = [bool]*50
for f in sorted(glob.glob("outputs/batch79/*.log")):
    m = re.match(r".*/(a|n10|dp)_t(\d+)_s(\d+)\.log$", f)
    if not m: continue
    arrs = re.findall(r"'successes': \[([^\]]*)\]", open(f, errors="replace").read())
    if arrs:
        D[(m.group(1), int(m.group(2)))][int(m.group(3))] = \
            [x.strip() == "True" for x in arrs[0].split(",")]
for X, Y in [("a","dp"), ("a","n10"), ("n10","dp")]:
    b = c = n = 0
    for t in [0, 3, 5, 6, 9]:
        for s in [0, 1, 2]:
            x, y = D.get((X, t), {}).get(s), D.get((Y, t), {}).get(s)
            if not x or not y or len(x) != len(y): continue
            b += sum(1 for i in range(len(x)) if x[i] and not y[i])   # X成功Y失败
            c += sum(1 for i in range(len(x)) if not x[i] and y[i])   # X失败Y成功
            n += len(x)
    print(f"{X} vs {Y}: 配对 {n} (预注册750) | b={b} c={c} | McNemar p={mcnemar(b, c):.2e}")
PY
