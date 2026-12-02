import sys, os, json
ROOT = os.path.expanduser("~/sgmn-loop")
sys.path.insert(0, os.path.join(ROOT, "dir124"))
import mech124 as M

def w_hat(N1, N2, e1, e2):
    p1, p2 = e1/N1, e2/N2
    w1 = (1-p1)*2/p1
    w2 = (1-p2)*1/(2*p2)
    return p1, p2, w1, w2, w2/w1

print("="*100)
print("qset 555-ONLY 锚点（用 mech124 自身的 build_ctx / strata_of / stratum_obs 代码路径）")
print("★ 555-only 的理由：dose=0 归档没有 c2 ⇒ 只有 555；要跨 dose 匹配就必须只用 555")
print("="*100)
for dose in (600, 0):
    ctx = M.build_ctx(dose)
    ctx = dict(ctx); ctx["rngs"] = (555,)          # ★ 强制 555-only
    st = M.strata_of(ctx, "seed")
    obs = M.stratum_obs(ctx, st)
    N1 = sum(o["N1"] for o in obs); N2 = sum(o["N2"] for o in obs)
    e1 = sum(o["e1"] for o in obs); e2 = sum(o["e2"] for o in obs)
    print(f"\n--- dose={dose} ---   rngs={ctx['rngs']}  n_cells={len(ctx['cells'])}")
    for o in obs:
        print(f"   {o['key']:<18} N1={o['N1']:>3} N2={o['N2']:>3} e1={o['e1']:>3} e2={o['e2']:>3} m={o['m']:>3}")
    p1,p2,w1,w2,r = w_hat(N1,N2,e1,e2)
    print(f"   POOLED N1={N1} N2={N2} e1={e1} e2={e2}  p1={p1:.5f} p2={p2:.5f} "
          f" w1={w1:.4f} w2={w2:.4f}  ★ w2/w1={r:.4f}")
    # 分层检验（同一统计量，AXIS=seed, SIDE=two）
    res = M.strat_test(dose, axis="seed", side="two")
    print(f"   strat_test(seed,two): S={res['S']} m={res['m']} E[S]={res['E_S']:.4f} "
          f"p_two={res['p_two']:.6g} dir={res['direction']} strata_used={res['strata_used']}")
    print(f"   （上面这个是 4-qset 口径；555-only 口径见下）")
