import re
def n_succ(p):
    a = re.findall(r"'successes': \[([^\]]*)\]", open(p, errors="replace").read())
    return sum(1 if x.strip().lower() in ("1","1.0","true") else 0 for x in a[0].split(","))
print("task | n10−a (点, 3seed均值 | 极差)")
for t in (0,3,5,6,9):
    d = [(n_succ(f"outputs/batch79/n10_t{t}_s{s}.log") - n_succ(f"outputs/batch79/a_t{t}_s{s}.log"))/50*100 for s in (0,1,2)]
    print(f"t{t} | {sum(d)/3:+.1f} | ({min(d):+.1f} ~ {max(d):+.1f})")
