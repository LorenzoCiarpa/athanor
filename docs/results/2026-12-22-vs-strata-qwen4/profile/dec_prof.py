import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
k = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
m = c.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
# decode region: after the last prefill expert kernel (ex_mma / q8_mma)
last_pf = max(s for s, e, n in k if names[n].startswith(("ex_mma", "q8_mma")))
dk = [(s, e, names[n]) for s, e, n in k if s > last_pf]
t0, t1 = dk[0][0], dk[-1][1]
busy, cur_s, cur_e = 0, None, None
for s, e, _ in dk:
    if cur_e is None or s > cur_e:
        if cur_e is not None: busy += cur_e - cur_s
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
busy += cur_e - cur_s
per = collections.Counter(); cnt = collections.Counter()
for s, e, n in dk:
    per[n] += e - s; cnt[n] += 1
# tokens: count of the lm head / sample kernel
toks = max(cnt.values()) // 1
wall = (t1 - t0) / 1e6
print(f"decode window {wall:.1f} ms, GPU busy {busy/1e6:.1f} ms ({100*busy/(t1-t0):.0f}%)")
for n, v in per.most_common(14):
    print(f"  {n:40s} {v/1e6:8.1f} ms  {cnt[n]:6d} launches")
dm = [(s, e, kind, b) for s, e, kind, b in m if s > last_pf]
h2d = sum(b for s, e, kind, b in dm if kind == 1); d2h = sum(b for s, e, kind, b in dm if kind == 2)
print(f"copies in decode: H2D {h2d/1e6:.1f} MB in {sum(e-s for s,e,kd,b in dm if kd==1)/1e6:.1f} ms, D2H {d2h/1e6:.2f} MB, n={len(dm)}")
