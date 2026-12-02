import json, glob, os
ROOT = os.path.expanduser("~/sgmn-loop")

def esc(mb, tgt_hist_key=None):
    """from a mech block: return N1,N2,e1,e2 using ok[] and n_seen_distr"""
    ok = mb.get("ok"); nsd = mb.get("n_seen_distr")
    if ok is None or nsd is None:
        return None
    assert len(ok) == len(nsd)
    N = {1:0, 2:0}; E = {1:0, 2:0}
    for o, k in zip(ok, nsd):
        if k in (1,2):
            N[k] += 1
            if not o: E[k] += 1        # ok==False ⇒ escape (argmin picked an unseen value)
    return N[1], N[2], E[1], E[2]

def w_hat(N1,N2,e1,e2):
    p1, p2 = e1/N1, e2/N2
    w1 = (1-p1)*2/p1
    w2 = (1-p2)*1/(2*p2)
    return p1, p2, w1, w2, w2/w1

print("="*104)
print("前提核 P124-A：qset 555 的候选集在 dose=0 与 dose=600 是否相同（n_seen_distr 逐 seed 比对）")
print("="*104)
by = {}
for f in sorted(glob.glob(os.path.join(ROOT, "dir119/out/cells/*.json"))):
    d = json.load(open(f)); dose, seed = d["dose"], d["seed"]
    mb = (d.get("mech_by_mult") or {}).get("10000")
    by.setdefault(seed, {})[dose] = {
        "hist": d.get("n_seen_hist"),
        "nsd": mb.get("n_seen_distr"),
        "nsd_hash": hash(tuple(mb.get("n_seen_distr") or [])),
        "n": mb.get("n"),
    }
ok_all = True
for s in sorted(by):
    r = by[s]
    same_hist = r[0]["hist"] == r[600]["hist"]
    same_nsd  = r[0]["nsd"] == r[600]["nsd"]
    same_n    = r[0]["n"] == r[600]["n"]
    ok_all &= same_hist and same_nsd and same_n
    print(f"  seed {s}: hist_eq={same_hist}  nsd_eq={same_nsd}  n_eq={same_n}  n={r[600]['n']}  hist={r[600]['hist']}")
print(f"\n  ⇒ 前提核 {'PASS' if ok_all else 'FAIL'}：候选集跨 dose 可匹配 = {ok_all}")

print()
print("="*104)
print("qset 555-only 的模型无关读数（不pool 556/557/558），mult=10000，按 seed 分层")
print("="*104)
for dose in (600, 0):
    tot = [0,0,0,0]; rows=[]
    for f in sorted(glob.glob(os.path.join(ROOT, f"dir119/out/cells/*_{dose}_*.json"))):
        d = json.load(open(f))
        mb = (d.get("mech_by_mult") or {}).get("10000")
        r = esc(mb)
        if r is None: continue
        rows.append((d["seed"],)+r); tot = [a+b for a,b in zip(tot, r)]
    print(f"\n  dose={dose}")
    for s,a,b,c,e in rows:
        p1,p2,w1,w2,ratio = w_hat(a,b,c,e)
        print(f"    seed {s}: N1={a} N2={b} e1={c} e2={e}  p1={p1:.4f} p2={p2:.4f}  w2/w1={ratio:.4f}")
    N1,N2,e1,e2 = tot
    p1,p2,w1,w2,ratio = w_hat(N1,N2,e1,e2)
    print(f"    POOLED:     N1={N1} N2={N2} e1={e1} e2={e2}  p1={p1:.5f} p2={p2:.5f}  "
          f"w1={w1:.4f} w2={w2:.4f}  ★ w2/w1={ratio:.4f}")
