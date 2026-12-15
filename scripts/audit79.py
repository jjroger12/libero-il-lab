import re, glob, collections
hist = collections.Counter()
for f in sorted(glob.glob("outputs/batch79/*.log")):
    if not re.match(r".*/(a|n10|dp)_t\d+_s\d+\.log$", f): continue
    txt = open(f, errors="replace").read()
    arrs = re.findall(r"'successes': \[([^\]]*)\]", txt)
    L = [len(x.split(",")) for x in arrs]
    same = len(set(x.replace(" ", "") for x in arrs)) == 1
    hist[(txt.count("End of eval"), tuple(L), same)] += 1
print("45格签名分布:", dict(hist))     # 期望 {(1, (50,), True): 45}
