import re
# Strata Qwen4: engine log; llama: print_timing; athanor: serve lines
B='/home/ciarpa/bench-final/agents/'
rx=re.compile(r'prompt ([\d,]+) tokens = ([\d,]+) reused \+ ([\d,]+) read in ([\d.]+) ms.*?, ([\d,]+) generated in ([\d.]+) ms.*?drafts accepted (\d+) of (\d+)')
n=lambda s:float(s.replace(',',''))
r=[[n(x) for x in m.groups()] for m in map(rx.search,open('/tmp/strata_engine.log')) if m]
def show(name,rows):
    # rows: prompt, reused, read, prompt_ms, gen, gen_ms
    big=[x for x in rows if x[2]>4000]
    print(f"{name}: turns {len(rows)}, prompt {sum(x[0] for x in rows):.0f}, read {sum(x[2] for x in rows):.0f} in {sum(x[3] for x in rows)/1e3:.1f} s, generated {sum(x[4] for x in rows):.0f} in {sum(x[5] for x in rows)/1e3:.1f} s; turns reading >4000: {len(big)} ({sum(x[2] for x in big):.0f} tokens, {sum(x[3] for x in big)/1e3:.1f} s)")
show('strata-q4',r)
if r: print('  drafts',sum(x[6] for x in r),'of',sum(x[7] for x in r))
p=re.compile(r"serve: (\w+)(?: stream)? (?:think|no-think): prompt (\d+) \((\d+) cached\) in (-?[\d.]+) s, (\d+) out in ([\d.]+) s")
for e in ('athanor-q4','athanor-m5'):
    rows=[]
    for m in map(p.search,open(B+e+'/server.log')):
        if m: a,c,s,o,t=map(float,m.groups()[1:]); rows.append([a,c,a-c,s*1e3,o,t*1e3])
    show(e,rows)
pe=re.compile(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens'); ev=re.compile(r' eval time =\s*([\d.]+) ms /\s*(\d+) tokens')
rows=[];cur=None
for l in open(B+'llama-q4/server.log'):
    m=pe.search(l)
    if m: cur=(float(m[1]),int(m[2])); continue
    m=ev.search(l)
    if m and cur: rows.append([cur[1],0,cur[1],cur[0],int(m[2]),float(m[1])]); cur=None
show('llama-q4',rows)
