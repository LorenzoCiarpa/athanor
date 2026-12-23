import re, sys
# summarize "serve:" lines: per API, turns, prompt new tokens, prefill s, decode tokens and s
pat = re.compile(r"serve: (\w+)( stream)? (think|no-think): prompt (\d+) \((\d+) cached\) in (-?[\d.]+) s, (\d+) out in ([\d.]+) s \(([\d.]+)/s\), (\w+)")
for path in sys.argv[1:]:
    rows = [m.groups() for m in map(pat.search, open(path)) if m]
    by = {}
    for api, _, th, p, c, ps, o, ds, r, fin in rows:
        d = by.setdefault(api, [0, 0, 0, 0.0, 0, 0.0, 0])
        d[0] += 1; d[1] += int(p); d[2] += int(p) - int(c); d[3] += float(ps); d[4] += int(o); d[5] += float(ds)
        d[6] = max(d[6], int(p))
    print(path)
    drops = sum(1 for r in rows if int(r[4]) > 0 and int(r[3]) - int(r[4]) > 1000)
    small = [float(r[5]) for r in rows if int(r[4]) > 0 and int(r[3]) - int(r[4]) < 64]
    mid = [float(r[5]) for r in rows if int(r[4]) > 0 and 64 <= int(r[3]) - int(r[4]) <= 2000]
    print(f"  resumed turns: {len(small)} with <64 new tokens (prompt {sum(small)/max(len(small),1):.2f} s each), "
          f"{len(mid)} with 64-2000 ({sum(mid)/max(len(mid),1):.2f} s each); {drops} fell back far")
    for api, d in by.items():
        print(f"  {api}: {d[0]} turns, prompt new {d[2]} of {d[1]} tokens (largest {d[6]}), prompt time {d[3]:.1f} s, "
              f"{d[4]} out in {d[5]:.1f} s ({d[4]/max(d[5],1e-9):.1f}/s)")
