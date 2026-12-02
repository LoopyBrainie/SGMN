import sys, os
ROOT = os.path.expanduser("~/sgmn-loop")
sys.path.insert(0, os.path.join(ROOT, "dir124"))
import mech124 as M

def w_hat(N1, N2, e1, e2):
    p1, p2 = e1/N1, e2/N2
    w1 = (1-p1)*2/p1; w2 = (1-p2)*1/(2*p2)
    return p1, p2, w1, w2, w2/w1

print("="*104)
print("锚点表：qset 555-ONLY vs 四题集合并（mult=10000），用 mech124 自身代码路径")
print("="*104)
hdr = f"{'regime':<28}{'N1':>5}{'N2':>5}{'e1':>5}{'e2':>5}{'p1':>9}{'p2':>9}{'w1':>9}{'w2':>9}{'w2/w1':>8}{'p_two':>12}"
print(hdr); print("-"*104)

rows_by = {}
for dose in (600, 0):
    for rngs, tag in (((555,), "555-only"), (None, "4-qset pooled")):
        ctx = M.build_ctx(dose); ctx = dict(ctx)
        if rngs: ctx["rngs"] = rngs
        st = M.strata_of(ctx, "seed"); obs = M.stratum_obs(ctx, st)
        N1 = sum(o["N1"] for o in obs); N2 = sum(o["N2"] for o in obs)
        e1 = sum(o["e1"] for o in obs); e2 = sum(o["e2"] for o in obs)
        if N1 == 0 or N2 == 0 or e1 == 0 or e2 == 0:
            print(f"{('dose=%d %s'%(dose,tag)):<28}  读数退化 e1={e1} e2={e2}（无法算比值）")
            continue
        p1,p2,w1,w2,r = w_hat(N1,N2,e1,e2)
        res = M.strat_test(obs, axis="seed", side="two")
        rows_by[(dose,tag)] = dict(N1=N1,N2=N2,e1=e1,e2=e2,p1=p1,p2=p2,w1=w1,w2=w2,
                                   ratio=r, p_two=res["p_two"], S=res["S"], m=res["m"],
                                   ES=res["expect"], dir=res["direction"], used=res["strata_used"])
        print(f"{('dose=%d %s'%(dose,tag)):<28}{N1:>5}{N2:>5}{e1:>5}{e2:>5}{p1:>9.5f}{p2:>9.5f}"
              f"{w1:>9.4f}{w2:>9.4f}{r:>8.4f}{res['p_two']:>12.6g}")

print()
print("="*104)
print("★ 跨 dose 的【匹配】比较（必须同口径，否则不可比）")
print("="*104)
a = rows_by.get((600,"555-only")); b = rows_by.get((0,"555-only"))
if a and b:
    print(f"  555-only:  dose=0  w2/w1 = {b['ratio']:.4f}   →   dose=600  w2/w1 = {a['ratio']:.4f}"
          f"   （变化 {a['ratio']-b['ratio']:+.4f}）")
    print(f"             dose=0  w1={b['w1']:.4f} w2={b['w2']:.4f};  dose=600 w1={a['w1']:.4f} w2={a['w2']:.4f}")
    print(f"             p_two: dose=0 {b['p_two']:.6g} (S={b['S']}, m={b['m']}); "
          f"dose=600 {a['p_two']:.6g} (S={a['S']}, m={a['m']}, used={a['used']})")
print()
print("  ★ 结论：555-only 的 dose=600 效应（w2/w1 = %.4f）远小于四题集合并（%.4f）"
      % (a['ratio'] if a else float('nan'), rows_by[(600,"4-qset pooled")]['ratio']))
print("    ⇒ 剂量扫描若只用 555（唯一能跨 dose 匹配的口径），检验的是一个**弱得多**的效应。")

print()
print("="*104)
print("m 的规模（决定功效）：每 seed 的 m 与总 m")
print("="*104)
for dose in (600,0):
    for rngs, tag in (((555,), "555-only"), (None, "4-qset pooled")):
        ctx = M.build_ctx(dose); ctx = dict(ctx)
        if rngs: ctx["rngs"] = rngs
        st = M.strata_of(ctx,"seed"); obs = M.stratum_obs(ctx, st)
        print(f"  dose={dose} {tag:<16} m_s = {[o['m'] for o in obs]}  Σm={sum(o['m'] for o in obs)}")
