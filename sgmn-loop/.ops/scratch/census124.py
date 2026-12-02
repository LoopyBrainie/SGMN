import json, glob, os, collections

ROOT = os.path.expanduser("~/sgmn-loop")

print("="*100)
print("① 逐候选泄漏读数普查：哪些目录有 pick_argmin / n_seen_hist / cand_seen")
print("="*100)
hits = collections.Counter()
for dirpath, _, files in os.walk(ROOT):
    if any(s in dirpath for s in ("/.git", "/out/", "nodes", ".ops/pkg")) and "/out/" not in dirpath:
        continue
    for f in files:
        if not f.endswith(".json"):
            continue
        p = os.path.join(dirpath, f)
        try:
            txt = open(p, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if "pick_argmin" in txt or "n_seen_hist" in txt or "cand_seen" in txt:
            hits[os.path.dirname(p)] += 1
for k in sorted(hits):
    print(f"  {hits[k]:4d}  {os.path.relpath(k, ROOT)}")

print()
print("="*100)
print("② dir119 cells：每 cell 的 dose / seed，以及可用的 (block, mult) 组合")
print("="*100)
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "dir119/out/cells/*.json"))):
    d = json.load(open(f))
    dose, seed = d.get("dose"), d.get("seed")
    mbys = d.get("mech_by_mult") or {}
    mults_555 = tuple(sorted(mbys.keys(), key=float))
    c2 = d.get("c2") or {}
    mults_c2 = tuple(sorted(c2.keys(), key=float))
    qsets_c2 = tuple(sorted({q for m in c2.values() if isinstance(m, dict) for q in m}))
    rows.append(dict(file=os.path.basename(f), dose=dose, seed=seed,
                     mults_555=mults_555, mults_c2=mults_c2, qsets_c2=qsets_c2,
                     n555=(mbys.get("10000") or {}).get("n"),
                     hist=d.get("n_seen_hist"),
                     prior_n=d.get("prior_n"), evw=d.get("eval_writes"),
                     wbs=d.get("W_bitwise_same")))

print(f"{'file':<30}{'dose':>6}{'seed':>10}{'n555':>6}{'nprior':>7}{'evalW':>7}{' Wbit':>6}  qsets_c2")
for r in rows:
    print(f"{r['file']:<30}{str(r['dose']):>6}{str(r['seed']):>10}{str(r['n555']):>6}"
          f"{str(r['prior_n']):>7}{str(r['evw']):>7}{str(r['wbs']):>6}  {r['qsets_c2']}")

print()
print("  555 块可用 mult:", sorted({m for r in rows for m in r['mults_555']}, key=float))
print("  c2  块可用 mult:", sorted({m for r in rows for m in r['mults_c2']}, key=float))
print("  dose 取值:", sorted({str(r['dose']) for r in rows}))
print("  seed 取值:", sorted({r['seed'] for r in rows}))

print()
print("="*100)
print("③ 每个 (dose, block, mult) 的可用观测数（层 = seed）")
print("="*100)
inv = collections.Counter()
for r in rows:
    for m in r["mults_555"]:
        inv[(str(r["dose"]), "555", m)] += 1
    for m in r["mults_c2"]:
        for q in r["qsets_c2"]:
            inv[(str(r["dose"]), q, m)] += 1
for k in sorted(inv):
    print(f"  dose={k[0]:>4}  block={k[1]:<5} mult={k[2]:>7}  → {inv[k]} 个 seed")

print()
print("="*100)
print("④ 结论所需：哪些是【训练态 dose>0】且【未与 D-154/D-155 共用】(D-154/155 用 dose=600, mult=10000)")
print("="*100)
used = {("600", "555", "10000"), ("600", "556", "10000"), ("600", "557", "10000"), ("600", "558", "10000")}
trained = [k for k in inv if k[0] != "0"]
unused_trained = [k for k in trained if k not in used]
print(f"  训练态 (dose>0) 观测组总数 = {len(trained)}")
print(f"  其中已被 D-154/155 用过   = {len([k for k in trained if k in used])}")
print(f"  训练态但未用过            = {len(unused_trained)}")
for k in sorted(unused_trained):
    print(f"    - dose={k[0]} block={k[1]} mult={k[2]}  ({inv[k]} seeds)")
print()
print(f"  训练态 dose 取值 = {sorted({k[0] for k in trained})}")
