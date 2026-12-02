import sys, os
ROOT = os.path.expanduser("~/sgmn-loop")
sys.path.insert(0, os.path.join(ROOT, "dir124"))
import mech124 as M

def wh(N1,N2,e1,e2):
    p1,p2 = e1/N1, e2/N2
    return p1,p2,(1-p1)*2/p1,(1-p2)/(2*p2)

print("="*112)
print("★ qset 异质性分解（dose=600, mult=10000）—— D-155 修了 seed 合并，但仍跨 qset 合并")
print("="*112)
ctx = M.build_ctx(600)
print(f"{'口径':<26}{'N1':>5}{'N2':>5}{'e1':>5}{'e2':>5}{'m':>5}{'p1':>9}{'p2':>9}{'w1':>9}{'w2':>9}{'w2/w1':>8}{'p_two':>12}{'used':>5}")
print("-"*112)

def show(tag, rngs, axis):
    c = dict(ctx); c["rngs"] = tuple(rngs)
    st = M.strata_of(c, axis); obs = M.stratum_obs(c, st)
    N1=sum(o["N1"] for o in obs); N2=sum(o["N2"] for o in obs)
    e1=sum(o["e1"] for o in obs); e2=sum(o["e2"] for o in obs)
    res = M.strat_test(obs, axis=axis, side="two")
    p1,p2,w1,w2 = wh(N1,N2,e1,e2)
    print(f"{tag:<26}{N1:>5}{N2:>5}{e1:>5}{e2:>5}{e1+e2:>5}{p1:>9.5f}{p2:>9.5f}{w1:>9.4f}{w2:>9.4f}"
          f"{w2/w1:>8.4f}{res['p_two']:>12.6g}{str(res['strata_used']):>5}")
    return res, (N1,N2,e1,e2), w2/w1

# 单 qset，按 seed 分层（每个 qset 内部 9 层）
for r in M.ALL_RNGS:
    show(f"qset {r} (seed 分层)", (r,), "seed")

print("-"*112)
# 四题集合并，seed 分层（= D-155 的 J124-1）
show("4-qset, seed分层 (=J124-1)", M.ALL_RNGS, "seed")
# 按 qset 分层（4 层，每层跨 9 seed）
show("4-qset, qset分层", M.ALL_RNGS, "qset")
# 双向分层（36 层）
show("4-qset, seed×qset 分层", M.ALL_RNGS, "both")

print()
print("="*112)
print("★ 逐 qset 的 N1/N2 结构差异（为什么合并危险）")
print("="*112)
ns = ctx["ns"]
for r in M.ALL_RNGS:
    n1 = sum(1 for v in ns[r] if v==1); n2 = sum(1 for v in ns[r] if v==2)
    print(f"  qset {r}: n={len(ns[r])}  k=1 → {n1:>3}   k=2 → {n2:>3}   k=2 占比 {n2/(n1+n2):.3f}")

print()
print("="*112)
print("★ 555-only 的功效（能排除「555 无效应」吗？）")
print("="*112)
c = dict(ctx); c["rngs"] = (555,)
st = M.strata_of(c, "seed")
for ratio in (1.0, 1.2, 1.5, 2.0, 3.0):
    for u in (5.0, 10.0):
        pw = M.power(st, u=u, ratio=ratio, reps=20000, seed=M.MC_SEED)
        print(f"  ratio={ratio:<4} u={u:<5} 555-only 功效 = {pw:.4f}")
    print()
