import json, os, sys
D = os.path.expanduser("~/bench-final/gen/")
def L(n):
    p = D + n
    return [x["text"] for x in json.load(open(p))] if os.path.exists(p) else None
def det(t): return sum(len(set(t[12 + 6 * i:18 + 6 * i])) for i in range(3))
def cmp(a, b):
    x, y = L(a), L(b)
    if not x or not y: print("missing", a, b); return
    print(f"{a:28s} {b:28s} same {sum(p == q for p, q in zip(x, y)):2d}/30; distinct texts per 3x6 repeats: {det(x)}, {det(y)} (3 = deterministic)")
cmp("q4-ath-off/run.json", "mix/old.json"); cmp("q4-ath-off/run.json", "mix/new-q4.json"); cmp("q4-ath-off/run.json", "mix/s2-q4.json"); cmp("mix/s2-q4.json", "mix/f-q4.json")
cmp("mix/f-q4.json", "mix/f-q4-mtp.json"); cmp("mix/f-q4-mtp.json", "mix/s3-q4-mtp.json")
print()
cmp("m5-ath-off/run.json", "mix/m5-old.json"); cmp("m5-ath-off/run.json", "mix/new-m5.json"); cmp("m5-ath-off/run.json", "mix/s2-m5.json"); cmp("m5-ath-off/run.json", "mix/f-m5.json")
cmp("m5-ath-off/run.json", "m5-ath-mtp/run.json"); cmp("m5-ath-off/run.json", "mix/m5-mtp-old.json"); cmp("mix/new-m5.json", "mix/new-m5-mtp.json"); cmp("mix/f-m5.json", "mix/f-m5-mtp.json")
print(); cmp("mix/f-q4.json", "mix/g-q4-mtp.json"); cmp("mix/f-m5.json", "mix/g-m5-mtp.json")
for m in ("q4","m5"):
    a,b=(json.load(open(D+"mix/"+n+".json")) for n in ("f-"+m,"g-"+m+"-mtp"))
    for x,y in zip(a,b):
        if x["text"]!=y["text"]:
            i=next((i for i,(p,q) in enumerate(zip(x["text"],y["text"])) if p!=q),-1); print("  ",m,x["cond"],x["kind"],x["prompt_tokens"],"differ at char",i,"of",len(x["text"]))
a,b=(json.load(open(D+"mix/"+n+".json")) for n in ("s2-q4","f-q4"))
print("s2/f differ:",[(x["cond"],x["kind"],x["prompt_tokens"]) for x,y in zip(a,b) if x["text"]!=y["text"]])
