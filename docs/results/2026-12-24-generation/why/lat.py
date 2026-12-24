import sqlite3, statistics as st
def load(db):
    c = sqlite3.connect(db); names = dict(c.execute("select id, value from StringIds"))
    return [(s, e, names[n]) for s, e, n in c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
def show(name, v):
    v = sorted(v); n = len(v)
    print(f"{name}: n={n} mean {sum(v)/n:.1f}  p5 {v[n//20]:.1f} p25 {v[n//4]:.1f} p50 {v[n//2]:.1f} p75 {v[3*n//4]:.1f} p95 {v[19*n//20]:.1f} us")
    h = [0]*26
    for x in v: h[min(25, int(x//10))] += 1
    print("   per 10 us:", h)
k = load("ath.sqlite"); pf = max(s for s, e, n in k if n.startswith(("ex_mma", "q8_mma"))); d = [x for x in k if x[0] > pf]
r = None; v = []; gg = []; dn = None
for s, e, n in d:
    if n == "route_reg": r = e
    if n == "expert_down": dn = e
    if n == "merge_kernel" and r: v.append((s - r)/1e3); gg.append((s - dn)/1e3); r = None
show("athanor, router's end -> CPU result in (merge)", v); show("athanor, GPU idle in it", gg)
k = load("str.sqlite"); pf = max(s for s, e, n in k if any(t in n.lower() for t in ("prefill", "gemm", "pf_", "prompt", "mma"))); d = [x for x in k if x[0] > pf]
r = None; v = []; w = None
for s, e, n in d:
    if n == "route_topk_logits": r = e
    if n == "copy_rows_from_mapped_kernel" and r: v.append((s - r)/1e3); r = None
show("Strata, router's end -> CPU result in", v)
