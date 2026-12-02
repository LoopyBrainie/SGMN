import sys, os
ROOT = os.path.expanduser("~/sgmn-loop")
sys.path.insert(0, os.path.join(ROOT, "dir124"))
import mech124 as M, mech123 as M3

_orig = M.build_ctx

def patched(dose, rngs=(555,)):
    c = dict(_orig(dose)); c["rngs"] = tuple(rngs); return c

print("="*100)
print("② 555-only 的功效（dose=600 结构；Σm=41 ⇒ 机会数只有 4-qset 的 0.31 倍）")
print("="*100)
M.build_ctx = patched
for ratio in (1.0, 1.2, 1.5, 2.0, 2.5):
    line = f"  ratio={ratio:<4}"
    for u in (2.0, 5.0, 10.0):
        pw = M.power(axis="seed", u=u, ratio=ratio, reps=20000, seed=M.MC_SEED, dose=600)
        line += f"   u={u:<4}: {pw:.4f}"
    print(line)
print()
print("  水平（ratio=1）: ", f"{M.level(axis='seed', u=9.2, reps=20000, dose=600):.4f}")

print()
print("="*100)
print("③ 4-qset 的功效（对照：J124-1 的 0.8685 @ u=9.2, ratio=1.96）")
print("="*100)
M.build_ctx = _orig
for ratio in (1.0, 1.5, 1.96, 2.0):
    line = f"  ratio={ratio:<5}"
    for u in (5.0, 9.2, 15.0):
        pw = M.power(axis="seed", u=u, ratio=ratio, reps=20000, seed=M.MC_SEED, dose=600)
        line += f"   u={u:<4}: {pw:.4f}"
    print(line)

print()
print("="*100)
print("④ 若把 c2 建到别的 dose：4-qset 口径的机会数只由结构决定，与 dose=600 完全相同")
print("="*100)
ctx600 = _orig(600); ns = ctx600["ns"]
for r in M.ALL_RNGS:
    n1 = sum(1 for v in ns[r] if v == 1); n2 = sum(1 for v in ns[r] if v == 2)
    print(f"  qset {r}: k=1 → {n1:>3}   k=2 → {n2:>3}")
t1 = sum(sum(1 for v in ns[r] if v == 1) for r in M.ALL_RNGS)
t2 = sum(sum(1 for v in ns[r] if v == 2) for r in M.ALL_RNGS)
print(f"  单 seed: N1={t1} N2={t2} ⇒ 9 seed: N1={9*t1} N2={9*t2}（= 612/891，与 dose=600 相同）")

print()
print("="*100)
print("⑤ 若只用 555-only 做剂量扫描，dose=600 点的功效（运行点 ratio=1.21, u≈11）")
print("="*100)
M.build_ctx = patched
for u in (5.0, 11.0, 20.0):
    pw = M.power(axis="seed", u=u, ratio=1.2143, reps=20000, seed=M.MC_SEED, dose=600)
    print(f"  u={u:<5} ratio=1.2143  ⇒ 555-only 功效 = {pw:.4f}")
M.build_ctx = _orig
