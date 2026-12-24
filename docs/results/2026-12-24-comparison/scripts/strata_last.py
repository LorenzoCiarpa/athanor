import re
L=open("/tmp/strata_engine.log").read().split("\n")
rx=re.compile(r"prompt ([\d,]+) tokens = ([\d,]+) reused \+ ([\d,]+) read in ([\d.]+) ms.*?, ([\d,]+) generated in ([\d.]+) ms.*?drafts accepted (\d+) of (\d+)")
r=[[float(x.replace(",","")) for x in m.groups()] for m in map(rx.search,L) if m]
# last session starts at the last 23-token prompt
i=max(k for k,x in enumerate(r) if x[0]==23)
r=r[i:]
print(len(r),"turns; read",sum(x[2] for x in r),"in",sum(x[3] for x in r)/1e3,"s; generated",sum(x[4] for x in r),"in",sum(x[5] for x in r)/1e3,"s; drafts",sum(x[6] for x in r),"of",sum(x[7] for x in r))
for x in r[:24]: print([int(v) for v in x])
big=[x for x in r if x[2]>4000]; print("big",len(big),[int(x[2]) for x in big])
