import math
def P1(u): return 2.0/(u+2.0)
def P2(u): return 1.0/(2.0*u+1.0)

def solve_relax(m, n1, n2):
    """u in (0, inf):  f(u) = n1*P1(u)+n2*P2(u) - m,  strictly decreasing.
       f(0+) = n1+n2 ;  f(inf) = 0 ."""
    if m <= 0: return None
    if m >= n1+n2: return 0.0
    lo, hi = 1e-12, 1e12
    for _ in range(300):
        mid = math.sqrt(lo*hi) if lo>0 else 0.5*hi
        if n1*P1(mid)+n2*P2(mid) - m > 0: lo = mid
        else: hi = mid
    return math.sqrt(lo*hi)

print("="*96)
print("① 放宽求解器：手算工作例与旧夹紧的对照")
print("="*96)
for (n1,n2,m) in [(23,20,35), (23,20,22), (23,20,36), (68,99,133)]:
    hi_old = n1*P1(1.0)+n2*P2(1.0)
    hi_new = n1+n2
    u = solve_relax(m,n1,n2)
    th_new = n1*P1(u)/m
    th_old = n1*P1(1.0)/m
    flag = "旧夹紧触发" if m >= hi_old else "旧域内"
    print(f"  (n1={n1},n2={n2},m={m}): hi_old={hi_old:.4f} hi_new={hi_new}  [{flag}]")
    print(f"      u_relax={u:.10f}   θ_relax={th_new:.10f}   θ_old_clamped={th_old:.10f}   Δ={th_new-th_old:+.10f}")
    # 校验
    print(f"      校验 n1*P1(u)+n2*P2(u) = {n1*P1(u)+n2*P2(u):.10f}  (须 == m={m})")

print()
print("="*96)
print("② 连续性：u=1 两侧应连续（旧版在 u=1 处不连续，因为它截断了 u<1 的解）")
print("="*96)
n1,n2 = 23,20
for m in (21, 21.5, 22, 22.5, 23, 25):
    u = solve_relax(m,n1,n2)
    print(f"  m={m:<6} u_relax={u:.8f}   θ_relax={n1*P1(u)/m:.8f}")

print()
print("="*96)
print("③ J125-1 的功效：27 层（3 新 dose × 9 seed），每层 N1=68 N2=99")
print("="*96)
import numpy as np
def strat_pmf(m, th):
    ks = np.arange(m+1)
    logc = np.array([math.lgamma(m+1)-math.lgamma(k+1)-math.lgamma(m-k+1) for k in ks])
    return np.exp(logc + ks*math.log(th) + (m-ks)*math.log(1-th))

def convolve(ms, ths):
    pmf = np.array([1.0])
    for m,th in zip(ms,ths):
        if m<=0: continue
        pmf = np.convolve(pmf, strat_pmf(m,th))
    return pmf

def two_sided(pmf, obs):
    cut = pmf[obs]*(1+1e-9)+1e-300
    return float(pmf[pmf<=cut].sum())

def power(reps, ratio, u, seed=20261250):
    rng = np.random.default_rng(seed)
    p1, p2 = P1(u), P2(ratio*u)
    rej = 0
    for _ in range(reps):
        # draw per-stratum e1,e2 then rebuild per-stratum theta from its own m
        S = 0; ms=[]; ths=[]
        for _s in range(27):
            e1 = rng.binomial(68, p1); e2 = rng.binomial(99, p2)
            m = e1+e2
            if m<=0: continue
            uu = solve_relax(m,68,99)
            ths.append(68*P1(uu)/m); ms.append(m); S += e1
        pmf = convolve(ms,ths)
        if S >= len(pmf): continue
        if two_sided(pmf,S) <= 0.05: rej += 1
    return rej/reps

for ratio in (1.0, 1.5, 1.96, 2.5):
    print(f"  ratio={ratio:<5} reps=400 -> power ≈ {power(400, ratio, 9.2):.4f}")
