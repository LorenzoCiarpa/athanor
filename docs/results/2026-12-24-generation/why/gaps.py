import sqlite3, collections
NT = 256
def load(db):
    c = sqlite3.connect(db); names = dict(c.execute("select id, value from StringIds"))
    return [(s, e, names[n]) for s, e, n in c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
def union(iv):
    b = 0; ce = 0
    for s, e in iv:
        if e > ce: b += e - max(s, ce); ce = e
    return b
k = load("ath.sqlite"); pf = max(s for s, e, n in k if n.startswith(("ex_mma", "q8_mma"))); d = [x for x in k if x[0] > pf]
win = (max(e for _, e, _ in d) - d[0][0]) / 1e6 / NT
g = collections.defaultdict(lambda: [0, 0, 0]); ce = d[0][1]; prev = d[0][2]
for s, e, n in d[1:]:
    gap = s - ce
    if gap > 0:
        a = g[(prev, n)]; a[0] += gap; a[1] += 1; a[2] = max(a[2], gap)
    if e > ce: ce, prev = e, n
print(f"athanor: window {win:.2f}, busy {union([(s,e) for s,e,_ in d])/1e6/NT:.2f} ms/token; idle by place:")
for (a, b), (t, m, mx) in sorted(g.items(), key=lambda x: -x[1][0])[:10]:
    print(f"   {a:>18s} -> {b:18s} {t/1e6/NT:6.3f} ms/token  {m/NT:6.1f}/token  {t/m/1e3:6.1f} us each")
i = next(i for i in range(len(d)//2, len(d)) if d[i][2] == "route_reg")
print("one MoE layer of athanor (us from the router):")
for s, e, n in d[i:i+16]: print(f"   {(s-d[i][0])/1e3:7.1f} .. {(e-d[i][0])/1e3:7.1f}  {n}")
k = load("str.sqlite")
pf = max(s for s, e, n in k if any(t in n.lower() for t in ("prefill", "gemm", "pf_", "prompt", "mma"))); d = [x for x in k if x[0] > pf]
win = (max(e for _, e, _ in d) - d[0][0]) / 1e6 / NT
W = "wait_flag_ge_kernel"
real = [(s, e) for s, e, n in d if n != W]; wait = [(s, e) for s, e, n in d if n == W]
ur = union(real) / 1e6 / NT; ua = union([(s, e) for s, e, _ in d]) / 1e6 / NT
print(f"\nStrata: window {win:.2f}; real kernels summed {sum(e-s for s,e in real)/1e6/NT:.2f}, their union {ur:.2f} (overlap {sum(e-s for s,e in real)/1e6/NT-ur:.2f}); waiting kernels summed {sum(e-s for s,e in wait)/1e6/NT:.2f}, of it with nothing else running {ua-ur:.2f}; idle {win-ua:.2f} ms/token")
i = next(i for i in range(len(d)//2, len(d)) if d[i][2] == "route_topk_logits")
print("one MoE layer of Strata (us from the router):")
for s, e, n in d[i-3:i+38]: print(f"   {(s-d[i][0])/1e3:7.1f} .. {(e-d[i][0])/1e3:7.1f}  {n}")
