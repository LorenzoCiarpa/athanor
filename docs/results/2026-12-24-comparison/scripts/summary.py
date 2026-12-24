import json,glob,os,re,statistics as st,sys
b=os.path.expanduser('~/bench-final')
f=sorted(glob.glob(b+'/users/athanor-q4/r1-u4*'))
print(f); print(open([x for x in f if x.endswith('json')][0]).read()[:900])
rx=re.compile(r'(\S+) round (\d+): (\d+) users: (\d+) tokens in ([\d.]+) s = ([\d.]+) tok/s; TTFT median ([\d.]+) s; between tokens median ([\d.]+) ms; a user.s decode median ([\d.]+) tok/s; errors (\d+)')
rows={}
for l in open(b+'/merged.log'):
    m=rx.search(l)
    if m: rows.setdefault((m[1],int(m[3])),[]).append([float(x) for x in m.groups()[3:]])
print('\nlabel users n | tokens(min) agg med[min-max] | ttft | decode | err')
for k,v in rows.items():
    c=list(zip(*v)); f=lambda i,d=1:f'{st.median(c[i]):.{d}f} [{min(c[i]):.{d}f}-{max(c[i]):.{d}f}]'
    print(k[0],k[1],len(v),'|',int(min(c[0])),int(max(c[0])),'|',f(2),'|',f(3,2),'|',f(5),'|',int(sum(c[6])))
ax=re.compile(r'(\S+) round (\d+): (\w+) (\S+) (PASS|FAIL\S*) (\d+)s exit=(\S+)')
ag={}
for l in open(b+'/merged.log'):
    m=ax.search(l)
    if m: ag.setdefault((m[1],m[3]),{}).setdefault(m[4],[]).append((m[5],int(m[6]),m[7]))
print()
for k,t in ag.items():
    n=sum(len(x) for x in t.values()); p=sum(y[0]=='PASS' for x in t.values() for y in x)
    tot=[sum(x[i][1] for x in t.values()) for i in range(min(len(x) for x in t.values()))]
    print(k,f'{p}/{n}','round totals',tot,'| task medians',{a:st.median(y[1] for y in x) for a,x in t.items()},[ (a,y) for a,x in t.items() for y in x if y[0]!='PASS'])
