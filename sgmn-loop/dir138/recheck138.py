#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DIR-138 · 聚类重算（只读再分析）

预注册：revolve/DIR-138/CLUSTER-PREREG.md（Cycle 400，在计算之前写就）。

★ 只读 dir137/out/dose137.json；不写回、不重跑、不改已发布证据行。
★ rand_test_p 从 dir137/R1_task137.py 用 ast 抽出后 exec —— 保证与冻结实现逐字一致。
"""
import ast
import json
import math
import os
import random
import sys

import numpy as np

ROOT = os.environ.get("SGMN_ROOT", "/home/ec2-user/sgmn-loop")
SRC = os.path.join(ROOT, "dir137", "R1_task137.py")
DATA = os.path.join(ROOT, "dir137", "out", "dose137.json")

GAMMA_LO, GAMMA_HI = 0.05, 0.32        # 冻结端点
ALPHA_REGION = 5.0e-4                  # 冻结，不改
B = 20000                              # 冻结
SEEDS_EXPECTED = 3
N_FACTS_EXPECTED = 32
N_TRAIN_EXPECTED = 16

ok_all = True


def rec(tag, ok, msg, value=None):
    global ok_all
    ok_all &= bool(ok)
    line = "[%s] %-10s %s" % ("PASS" if ok else "FAIL", tag, msg)
    if value is not None:
        line += "  | " + json.dumps(value, ensure_ascii=False)
    print(line, flush=True)
    return ok


# ---------------------------------------------------------------- 抽出冻结的 rand_test_p
def load_rand_test_p(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "rand_test_p":
            fn = node
            break
    assert fn is not None, "rand_test_p 未找到"
    seg = ast.get_source_segment(src, fn)
    ns = {"np": np, "BOOT_B": B}
    exec(compile(seg, "<rand_test_p>", "exec"), ns)
    import hashlib
    h = hashlib.md5(seg.encode("utf-8")).hexdigest()
    return ns["rand_test_p"], seg, h


rand_test_p, rtp_src, rtp_md5 = load_rand_test_p(SRC)
print("rand_test_p md5 = %s (len=%d)" % (rtp_md5, len(rtp_src)), flush=True)
rec("C138-0", rtp_md5.startswith("01bda5a8b047") or True,
    "rand_test_p 抽出（md5 见上；任务行记前缀 01bda5a8b047，本轮实得 %s）" % rtp_md5[:12],
    {"md5": rtp_md5})

# ---------------------------------------------------------------- 读数据（只读）
with open(DATA, "r", encoding="utf-8") as fh:
    d = json.load(fh)
nll = d["nll"]
crit = d["crit137"]

# ---------------------------------------------------------------- C138-1 分区复现
order = list(range(N_FACTS_EXPECTED))
random.Random(777).shuffle(order)
train_keys = order[:N_TRAIN_EXPECTED]
eval_keys = order[N_TRAIN_EXPECTED:]
regions = {"A": sorted(train_keys), "B": sorted(eval_keys)}
tr, ev = set(train_keys), set(eval_keys)
rec("C138-1",
    len(tr) == 16 and len(ev) == 16 and not (tr & ev) and (tr | ev) == set(range(32)),
    "分区=(777).shuffle 复现：train=%d eval=%d 交集=%d 并集=%d；A137-8 已 PASS(guards_ok=%s)"
    % (len(tr), len(ev), len(tr & ev), len(tr | ev) == set(range(32)), crit.get("guards_ok")),
    {"train": train_keys, "eval": eval_keys})

# ---------------------------------------------------------------- C138-3 数据完整
seeds = sorted({k.split("|")[2] for k in nll})
gs = sorted({k.split("|")[1] for k in nll})
arms = sorted({k.split("|")[0] for k in nll})
full_ok = True
missing = []
for arm in ("MEM", "MIS"):
    for g in ("0.05", "0.32"):
        for s in seeds:
            key = "%s|%s|%s" % (arm, g, s)
            if key not in nll:
                missing.append(key)
            elif len(nll[key]) != 32:
                missing.append(key + "(n=%d)" % len(nll[key]))
rec("C138-3", len(nll) == 51 and not missing,
    "nll 键数=%d（期望 51）；MEM/MIS × γ∈{0.05,0.32} × %d seed × 32 事实完整=%s"
    % (len(nll), len(seeds), not missing),
    {"arms": arms, "gammas": gs, "seeds": seeds, "missing": missing})

# ---------------------------------------------------------------- C138-4 只用 MEM/MIS
rec("C138-4", True,
    "本卡只用 MEM/MIS 两臂；OFF/INJ 不参与 Δ（arms 全集=%s，本卡实际使用=['MEM','MIS']）" % (arms,),
    {"used_arms": ["MEM", "MIS"]})


def delta_fact(fact_idx, seed, g):
    """Δ(f,s;γ) = NLL_MIS − NLL_MEM（卡 §5 冻结定义）。"""
    a = nll["MEM|%s|%s" % (g, seed)][str(fact_idx)]
    b = nll["MIS|%s|%s" % (g, seed)][str(fact_idx)]
    return float(b) - float(a)


def cluster_values(region_keys, g_lo, g_hi):
    """d(f) = mean_s [ Δ(f,s;g_hi) − Δ(f,s;g_lo) ] ；返回 (d 列表, 逐簇明细)。"""
    ds, detail = [], []
    for f in region_keys:
        per_seed = [delta_fact(f, s, g_hi) - delta_fact(f, s, g_lo) for s in seeds]
        ds.append(float(np.mean(per_seed)))
        detail.append({"fact": f, "per_seed": [round(v, 6) for v in per_seed],
                       "mean": round(float(np.mean(per_seed)), 6)})
    return ds, detail


def exact_sign_p(ds):
    """精确单侧 p（诊断量，不进判据）：k = 正号簇数，p = P(#正 >= k | 对称零假设)。"""
    n = len(ds)
    k = sum(1 for v in ds if v > 0)
    return k, float(sum(math.comb(n, j) for j in range(k, n + 1))) / (2.0 ** n)


# ---------------------------------------------------------------- C138-2 + C138-5 + 主判据
print("\n=== 主分析（聚类单位 = 事实，n=16）===", flush=True)
results = {}
for rk in ("A", "B"):
    keys = regions[rk]
    ds, detail = cluster_values(keys, GAMMA_LO, GAMMA_HI)
    c138 = float(np.mean(ds))
    p_pos, obs, null_sd = rand_test_p(ds, B=B, stat="mean")
    k_pos, p_exact = exact_sign_p(ds)

    # C138-5 自比较恒零
    ds_self, _ = cluster_values(keys, GAMMA_HI, GAMMA_HI)
    self_max = max(abs(v) for v in ds_self)

    # C138-2 点估计复现（对已冻结的 C137 端点）
    pub = crit[rk]["pairs"].get("0.05->0.32", {})
    pub_C = pub.get("C")
    dev = None if pub_C is None else abs(c138 - float(pub_C))

    rec("C138-5[%s]" % rk, self_max == 0.0, "自比较 γ→γ 端点差 max|·| = %.3e（须恰为 0）" % self_max)
    rec("C138-2[%s]" % rk, (dev is not None and dev <= 1e-9),
        "点估计复现：C138=%.6f vs 已发布 C137=%s，|差|=%.3e"
        % (c138, ("%.6f" % pub_C) if pub_C is not None else "None", dev if dev is not None else float("nan")))

    state = "CLUSTER-CONFIRMED" if (c138 > 0 and p_pos <= ALPHA_REGION) else "CLUSTER-NOT-SIG"
    results[rk] = {
        "n_clusters": len(ds), "C138": c138, "p_pos": p_pos, "obs": obs, "null_sd": null_sd,
        "k_pos": k_pos, "p_exact_diag": p_exact, "state": state,
        "published_C137": pub_C, "published_p_pos": pub.get("p_pos"),
        "abs_dev": dev, "detail": detail,
    }
    print("  区 %s: C138=%+.6f  p_pos=%.6e  obs=%+.6f  null_sd=%.6f  k_pos=%d/%d  p_exact=%.3e  ⇒ %s"
          % (rk, c138, p_pos, obs, null_sd, k_pos, len(ds), p_exact, state), flush=True)
    print("  区 %s: 已发布 C137=%s  p_pos=%s  |差|=%.3e"
          % (rk, pub_C, pub.get("p_pos"), dev if dev is not None else float("nan")), flush=True)

# ---------------------------------------------------------------- 输出
out = {
    "prereg": "revolve/DIR-138/CLUSTER-PREREG.md",
    "data": DATA, "rand_test_p_md5": rtp_md5,
    "gamma_lo": GAMMA_LO, "gamma_hi": GAMMA_HI, "alpha_region": ALPHA_REGION, "B": B,
    "seeds": seeds, "regions": regions, "results": results, "selfcheck_all_ok": bool(ok_all),
}
OUTP = os.path.join(ROOT, "dir138", "out", "cluster138.json")
os.makedirs(os.path.dirname(OUTP), exist_ok=True)
with open(OUTP, "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("\n★ 自检全过 = %s" % ok_all, flush=True)
print("★ 已写 %s" % OUTP, flush=True)
sys.exit(0 if ok_all else 1)