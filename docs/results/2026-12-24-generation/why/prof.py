import sqlite3, sys, collections
db, kind, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
cols = [r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
k = c.execute("select start, end, shortName, gridX*gridY*gridZ, streamId, globalPid from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
# decode window: the last ntok tokens; a token = one run of the sampling / head kernel with the largest single duration class
cnt = collections.Counter(names[r[2]] for r in k)
if kind == "ath":
    pf = max(r[0] for r in k if names[r[2]].startswith(("ex_mma", "q8_mma")))
    dk = [r for r in k if r[0] > pf]
else:
    # the prompt ends at the last long gap-free prompt kernel: take kernels after the last kernel whose name says prefill/gemm
    pf = max([r[0] for r in k if any(s in names[r[2]].lower() for s in ("prefill", "gemm", "pf_", "prompt", "mma"))] or [0])
    dk = [r for r in k if r[0] > pf]
t0, t1 = dk[0][0], max(r[1] for r in dk)
busy = 0; ce = 0
for s, e, *_ in dk:
    if e > ce:
        busy += e - max(s, ce); ce = e
tot = sum(r[1] - r[0] for r in dk)
print(f"{kind}: window {(t1-t0)/1e6:.0f} ms, {ntok} tokens: {(t1-t0)/1e6/ntok:.2f} ms/token traced; GPU busy {busy/1e6/ntok:.2f} ms/token, kernels summed {tot/1e6/ntok:.2f} ms/token, {len(dk)/ntok:.0f} kernels/token, streams {sorted(collections.Counter(r[4] for r in dk).items(), key=lambda x:-x[1])[:6]}")
g = collections.defaultdict(lambda: [0, 0])
for r in dk:
    a = g[names[r[2]]]; a[0] += r[1] - r[0]; a[1] += 1
for n, (d, m) in sorted(g.items(), key=lambda x: -x[1][0])[:34]:
    print(f"  {n[:60]:60s} {d/1e3/ntok:8.1f} us/token {m/ntok:7.1f}/token {d/m/1e3:7.2f} us each")
