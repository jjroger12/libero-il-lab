#!/usr/bin/env bash
# verdict_78: DP+c10 自动并表 | A/n10 从 campaign77 记录人工并入
grep "\[receipt\]" chain_78.log
python - <<'PY'
import re, math
log = open("chain_78.log").read()
rows = re.findall(r"EVAL (\w+) task(\d+): Success rate ([0-9.]+)% \((\d+)/50", log)
def wilson(k, n=50, z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h, c+h
arm={"dp":{},"c10":{}}
for a,t,pct,k in rows: arm[a][int(t)]=int(k)
print("task | DP (k/50, CI95) | c10")
for t in range(10):
    d=arm["dp"].get(t); c=arm["c10"].get(t)
    lo,hi=wilson(d) if d is not None else (0,0)
    ds=f"{d}/50 {100*d/50:.0f}% [{100*lo:.0f},{100*hi:.0f}]" if d is not None else "-"
    cs=f"{c}/50 {100*c/50:.0f}%" if c is not None else "—"
    print(f"task{t} | {ds} | {cs}")
for a in ("dp","c10"):
    ks=sum(arm[a].values()); n=50*len(arm[a]); lo,hi=wilson(ks,n)
    print(f"{a}: {ks}/{n} = {100*ks/n:.1f}% (CI95 {100*lo:.1f}-{100*hi:.1f}%)")
PY
