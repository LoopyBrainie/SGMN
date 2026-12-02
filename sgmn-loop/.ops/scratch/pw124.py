import sys, os
ROOT = os.path.expanduser("~/sgmn-loop")
sys.path.insert(0, os.path.join(ROOT, "dir124"))
import mech124 as M, mech123 as M3

print("="*100)
print("① 各口径的 û（由 m 解出）与是否落在 u>=1 定义域内（DEF-124-01 的检查）")
print("="*100)
for dose in (600, 0):
    ctx = M.build_ctx(dose)
    for rngs, tag in (((555,), "555-only"), (M.ALL_RNGS, "4-qset")):
        c = dict(ctx); c["rngs"] = tuple(rngs)
        if dose == 0 and tuple(rngs) != (555,):
            continue
        st = M.strata_of(c, "seed"); obs = M.stratum_obs(c, st)
        out = []
        for o in obs:
            m = o["e1"] + o["e2"]
            if m <= 0:
                out.append(f"{o['key'][-8:]}:m=0"); continue
            th = M3.theta_of(m, o["N1"], o["N2"])
            # invert: theta = N1*p1(u)/m  -> solve u from theta
            u = None
            lo, hi = 1e-6, 1e6
            f = lambda uu: (o["N1"]*M3.P1(uu))/m - th
            if f(lo)*f(hi) < 0:
                for _ in range(200):
                    mid = 0.5*(lo+hi)
                    if f(lo)*f(mid) <= 0: hi = mid
                    else: lo = mid
                u = 0.5*(lo+hi)
            out.append(f"{o['key'][-8:]}:u={u:.2f}" if u else f"{o['key'][-8:]}:u=ND")
        print(f"  dose={dose:>4} {tag:<10} " + "  ".join(out))

print()
print("="*100)
print("② 555-only 的功效（dose=600 结构）—— 能排除「555 无效应」吗？")
print("="*100)
ctx = M.build_ctx(600); c = dict(ctx); c["rngs"] = (555,)
for ratio in (1.0, 1.2, 1.5, 2.0, 2.5):
    line = f"  ratio={ratio:<4}"
    for u in (2.0, 5.0, 10.0):
        pw = M.power(c, axis="seed", u=u, ratio=ratio, reps=20000, seed=M.MC_SEED)
        line += f"   u={u:<5}: {pw:.4f}"
    print(line)

print()
print("="*100)
print("③ 4-qset 的功效（对照：J124-1 的 0.8685 @ u=9.2, ratio=1.96）")
print("="*100)
ctx4 = M.build_ctx(600)
for ratio in (1.0, 1.5, 2.0):
    line = f"  ratio={ratio:<4}"
    for u in (5.0, 9.2, 15.0):
        pw = M.power(ctx4, axis="seed", u=u, ratio=ratio, reps=20000, seed=M.MC_SEED)
        line += f"   u={u:<5}: {pw:.4f}"
    print(line)

print()
print("="*100)
print("④ 若把 c2 (556/557/558) 建到别的 dose，机会数会是多少？")
print("   机会数只由结构决定（n_seen 直方图），与训练无关 ⇒ 可以直接算")
print("="*100)
ctx600 = M.build_ctx(600)
ns = ctx600["ns"]
for r in M.ALL_RNGS:
    print(f"  qset {r}: k=1 → {sum(1 for v in ns[r] if v==1):>3}   k=2 → {sum(1 for v in ns[r] if v==2):>3}")
tot1 = sum(sum(1 for v in ns[r] if v==1) for r in M.ALL_RNGS)
tot2 = sum(sum(1 for v in ns[r] if v==2) for r in M.ALL_RNGS)
print(f"  单 seed 合计: N1={tot1} N2={tot2}  ⇒ 9 seed: N1={9*tot1} N2={9*tot2}")
print(f"  ⇒ 任一 dose 只要建了 c2，4-qset 口径的机会数与 dose=600 **完全相同**")
