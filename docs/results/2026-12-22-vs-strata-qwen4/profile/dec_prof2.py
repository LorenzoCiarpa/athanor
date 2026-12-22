import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
k = c.execute("select start, end, shortName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
last_pf = max(r[0] for r in k if names[r[2]].startswith(("ex_mma", "q8_mma")))
dk = [r for r in k if r[0] > last_pf]
g = collections.defaultdict(list)
for s, e, n, gx, gy, gz, bx in dk:
    if names[n] in ("q8_gemv", "gemv_one", "route_kernel", "norm_kernel", "expert_up", "expert_down"):
        g[(names[n], gx, gy, gz, bx)].append(e - s)
for key, v in sorted(g.items(), key=lambda kv: -sum(kv[1]))[:16]:
    print(key, f"n/token={len(v)/128:.1f} avg={sum(v)/len(v)/1e3:.1f}us total/token={sum(v)/128/1e3:.1f}us")
