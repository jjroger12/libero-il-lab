import re, random
random.seed(79)
def succ(p):
    a = re.findall(r"'successes': \[([^\]]*)\]", open(p, errors="replace").read())
    assert len(a) == 1, p
    v = [1 if x.strip().lower() in ("1","1.0","true") else 0 for x in a[0].split(",")]
    assert len(v) == 50, p
    return v
cells = [(t,s) for t in (0,3,5,6,9) for s in (0,1,2)]
for x,y in (("a","dp"),("a","n10"),("n10","dp")):
    d = [sum(succ(f"outputs/batch79/{x}_t{t}_s{s}.log"))/50 - sum(succ(f"outputs/batch79/{y}_t{t}_s{s}.log"))/50 for t,s in cells]
    pt = sum(d)/15
    bs = sorted(sum(random.choices(d, k=15))/15 for _ in range(10000))
    print(f"{x} vs {y}: 差={pt*100:+.2f}点 95%CI=[{bs[250]*100:+.2f}, {bs[9749]*100:+.2f}]")
