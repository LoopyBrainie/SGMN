#!/usr/bin/env python3
"""`P136-0K5` —— 逐键末态残差由**键的内容**决定，还是由**写入位置**决定？

★ 派生方式（与 `P136-0K4` 同法）：`import probe136k3_interval as K3` 并**直接调用
  `K3.run_cell(11, seed)`** ⇒ **零行装置代码**；本卡只加**写序排列**这一自变量与测量层。

★★ 唯一改动点：`J.TRAIN_KEYS[seed]` 的前 `15` 项（写序）。
  ★ 顺序**必须**是（否则置换被静默丢掉，四个臂会变成同一格）：
    ① `J.ensure(seed)`   → 此时才写入 `TRAIN_KEYS[seed]`
    ② 覆写前 `15` 项为 `π_a`
    ③ `K3.run_cell(11, seed)` → 其内部 `ensure(seed)` 因 `seed in BASE` 提前返回，不再覆盖
    ④ `finally` 复原并逐位核对

用法：
  --stage-a                 代数夹具 + 排列夹具（不跑装置）
  --probe                   只打印四个排列与奇偶改变数（不跑装置）
  --one <seed> <a>          跑一格（★ 正式读数：逐格独立进程）
  --agg                     汇总判决
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import probe136k3_interval as K3                                    # noqa: E402
import probe136j_baseline as J                                     # noqa: E402

M_FILL = 11                      # ⇒ P = NK + 11 = 15
P = 15
SEEDS = (20261028, 20261029, 20261030)
# ★★★ `REV 1.2` §2.2 冻结。选取规则 `R-PERM`（写定于挑选之前，只看功效、不看读数）：
#   「从 5001 起向上逐个数，取第一个满足 parity_flips(seed) >= 6 的 7 个 seed」。
#   ⇒ 机械产出 5001,5002,5003,5004,5005,**5008**,**5009**；跳过 5006/5007（各只改 4 个，无功效）。
#   ★ 此处**硬编码**作为记录；`A5-2` 独立重算并逐项核对（改列表不同步改规则 ⇒ 红）。
PERM_SEEDS = (5001, 5002, 5003, 5004, 5005, 5008, 5009)  # a=1..7
N_ARR = 1 + len(PERM_SEEDS)      # a=0 恒等 + 7 个置换 = 8 个排列
NULL_DRAWS = 2000                # ★ REV1.1 §3.3 冻结
NULL_SEED = 6001
Q_CONTENT = 0.95                 # P5-1：Δ_obs ≤ q95(null)
Q_POSITION = 0.99                # F5-a：Δ_obs ≥ q99(null)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")

# ---- 判据阈值（★ 卡 §4.1 冻结，不得更改）------------------------------------
PARITY_FLIP_MIN = 6              # `A5-2` 每个置换至少改变的键数
# ★ `DEF-136K5-001/002`：`VKEY_MIN`、`DPARITY_*` **全部删除** —— 它们无判别力（见 REV1.1 §0）。
#   判据改用「`Δ_obs` 对零假设分位点」，程序见 `null_quantiles()`。
WORKED_DELTA = 0.29286           # `A5-3` 工作示例（4 位小量输入）

# ★ `P136-0K4` 的锚（`A5-4`：a=0 必须逐位重现）。
#   取三层全量，与 `dir136/out/p136k4_P15_<seed>.json` 的 `per_layer[*]["r"]` 同源。
K4_R = {
    20261028: {
        "8":  [0.5575, 0.1618, 0.4613, 0.0755, 0.6525, 0.1400, 0.2189, 0.0909,
               0.3871, 0.0804, 0.1384, 0.0363, 0.3168, 0.0761, 0.2917],
    },
    20261029: {
        "8":  [0.5908, 0.1884, 0.5015, 0.0960, 0.7006, 0.1607, 0.2371, 0.1084,
               0.4177, 0.0861, 0.1521, 0.0411, 0.3298, 0.0748, 0.3017],
    },
    20261030: {
        "8":  [0.5833, 0.1788, 0.4849, 0.0884, 0.6822, 0.1490, 0.2309, 0.1006,
               0.4028, 0.0866, 0.1483, 0.0402, 0.3306, 0.0717, 0.2974],
    },
}


# ------------------------------------------------------------------ 残差抽取
# ★ 与 `P136-0K4` 的 `per_key_residuals` **逐字相同**（它当时是 `0K4` 的局部函数，不在 `K3` 里）。
#   口径：末循环内 `slot == s` 那次写的 `r_norm` ⇒ 逐槽末态残差 `r[0..p-1]`。
#   ★ 任何缺槽/重复槽 ⇒ `None`（**不得**用部分槽凑数）。
def per_key_residuals(seq, p=P):
    if len(seq) < p:
        return None
    got = {}
    for t in seq[-p:]:
        s = int(t["slot"])
        if s in got:
            return None
        got[s] = float(t["r_norm"])
    if sorted(got) != list(range(p)):
        return None
    return [got[s] for s in range(p)]


# ------------------------------------------------------------------ 排列
def perm_of(a):
    """`a=0` 恒等；`a=1..3` 用冻结种子洗牌。返回 `perm`，含义：**槽 `i` 放 canonical 键 `perm[i]`**。"""
    base = list(range(P))
    if a == 0:
        return base
    p = list(base)
    random.Random(PERM_SEEDS[a - 1]).shuffle(p)
    return p


def pos_of(perm):
    """`pos[c]` = canonical 键 `c` 所在的槽号（`perm` 的逆）。"""
    pos = [0] * P
    for i, c in enumerate(perm):
        pos[c] = i
    return pos


def parity_flips(perm):
    """该排列改变了多少个键的**槽号奇偶性**（`A5-2` 用）。"""
    pos = pos_of(perm)
    return sum(1 for c in range(P) if pos[c] % 2 != c % 2)


# ------------------------------------------------------------------ 统计量
def delta_parity(r, perm=None):
    """`Δ`：**槽**奇偶两组的**均值**之差（绝对）。

    `r[i]` = 槽 `i` 的残差。
    `perm=None` ⇒ 按**槽号** i 的奇偶分组（即 `0K4` 的口径）。
    `perm≠None` ⇒ 按**键 canonical 下标的奇偶**分组（用于「奇偶性是否跟着键走」）。
    ★ 卡 §3.2 的**正式定义用均值差，不用上中位**（避免比值在分母趋零时不稳定）。
    """
    if perm is None:
        ev = [r[i] for i in range(0, P, 2)]
        od = [r[i] for i in range(1, P, 2)]
    else:
        pos = pos_of(perm)
        ev = [r[pos[c]] for c in range(P) if c % 2 == 0]
        od = [r[pos[c]] for c in range(P) if c % 2 == 1]
    return abs(_mean(ev) - _mean(od))


def _mean(vs):
    vs = [v for v in vs if v is not None]
    return sum(vs) / len(vs) if vs else None


def _var(vs):
    vs = [v for v in vs if v is not None]
    if len(vs) < 2:
        return None
    m = _mean(vs)
    return sum((v - m) ** 2 for v in vs) / (len(vs) - 1)


def key_profile(R):
    """键画像 `mu_c` = `median_{a=0..N_ARR-1} R[a][c]`（`REV1.1` §3.3，零假设的输入）。"""
    cs = sorted(next(iter(R.values())).keys())
    return {c: J._med([R[a][c] for a in sorted(R)]) for c in cs}


def delta_of_slots(r_by_slot):
    """`Δ` = |mean(偶槽) − mean(奇槽)|（`REV1.1` §3.2；**均值差，非上中位**）。"""
    ev = [r_by_slot[i] for i in range(0, P, 2)]
    od = [r_by_slot[i] for i in range(1, P, 2)]
    return abs(_mean(ev) - _mean(od))


def delta_at(R, a):
    """排列 `a` 下、按**槽**分组的 `Δ`。`R[a][c]` 按 `pos_a(c)` 摆回槽位。"""
    perm = perm_of(a)
    by_slot = [None] * P
    for i, c in enumerate(perm):
        by_slot[i] = R[a][c]
    return delta_of_slots(by_slot)


def null_quantiles(profile, k, draws=NULL_DRAWS, seed=NULL_SEED):
    """零假设分布（`REV1.1` §3.3）：残差只跟键走 ⇒ 键画像随机放槽。

    每次抽 `k` 个随机排列，算 `Δ` 均值 ⇒ 返回 `(q50, q95, q99, max, obs_all)`。
    """
    base = list(range(P))
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        acc = []
        for _ in range(k):
            pm = list(base)
            rng.shuffle(pm)
            by_slot = [profile[pm[i]] for i in range(P)]
            acc.append(delta_of_slots(by_slot))
        vals.append(_mean(acc))
    vals.sort()

    def q(x):
        return vals[int(x * (len(vals) - 1))]
    return q(0.50), q(0.95), q(0.99), vals[-1], vals


def delta_obs(R):
    """`Δ_obs = mean_{a=1..N_ARR-1} Δ(a)`（★ `a=0` **不参与**，`DEF-136K5-001`）。"""
    ks = [a for a in sorted(R) if a != 0]
    return _mean([delta_at(R, a) for a in ks]), {a: delta_at(R, a) for a in sorted(R)}


# ------------------------------------------------------------------ 代数夹具
def algebra_selftest():
    """★ 每个夹具都配**能真的失败**的负例（`DEF-136K4-002` 的教训）。"""
    res = []

    def rec(name, ok, detail):
        res.append({"name": name, "ok": bool(ok), "detail": detail})
        print("  %-46s %s  %s" % (name, "PASS" if ok else "★FAIL", detail))

    # ---- A5-3 工作示例（用 4 位小量的 `0K4` 实测行，纯代数）
    r30 = K4_R[20261030]["8"]
    d = delta_parity(r30, perm=None)
    rec("A5-3 工作示例 Δ(0)=0.29286", abs(d - WORKED_DELTA) < 1e-5,
        "got=%.6f 期望=%.5f" % (d, WORKED_DELTA))

    # 负例：若误用**上中位**而非均值 ⇒ 必须不同（证明口径不是随便写的）
    ev = sorted([r30[i] for i in range(0, P, 2)])
    od = sorted([r30[i] for i in range(1, P, 2)])
    d_med = abs(ev[len(ev) // 2] - od[len(od) // 2])
    rec("A5-3 负例 用上中位会得到别的数", abs(d_med - WORKED_DELTA) > 1e-3,
        "median版=%.6f（必须 ≠ 均值版）" % d_med)

    # ---- A5-1 双射：每个排列的 pos 都是 1..15 上的双射
    ok_bij = all(sorted(pos_of(perm_of(a))) == list(range(P)) for a in range(N_ARR))
    rec("A5-1 pos_a 是双射（%d 排列）" % N_ARR, ok_bij, "sorted(pos)==range(15)")
    # 负例：故意造一个非双射（两个键同槽）⇒ 必须被抓
    bad = list(range(P)); bad[3] = bad[2]
    ok_bad = not (sorted(bad) == list(range(P)))
    rec("A5-1 负例 非双射被抓到", ok_bad, "重复槽号 ⇒ sorted≠range(15)")

    # ---- A5-2 每个置换至少改 6 个键的奇偶性
    flips = {a: parity_flips(perm_of(a)) for a in range(1, N_ARR)}
    rec("A5-2 七置换都≥6键改奇偶", all(v >= PARITY_FLIP_MIN for v in flips.values()),
        "flips=%s 门槛=%d" % (flips, PARITY_FLIP_MIN))
    # 负例：恒等排列改 0 个 ⇒ 若拿 a=0 当置换，检验力为零，必须被这条挡住
    rec("A5-2 负例 恒等排列改0个<6", parity_flips(perm_of(0)) < PARITY_FLIP_MIN,
        "恒等 flips=%d" % parity_flips(perm_of(0)))
    # ★ REV1.2 §2.3：硬编码列表必须 == 规则 `R-PERM` 的机械产出（改一处而不同步 ⇒ 红）
    _by_rule, _sd = [], 5001
    while len(_by_rule) < len(PERM_SEEDS):
        _pp = list(range(P))
        random.Random(_sd).shuffle(_pp)
        _ps = [0] * P
        for _i, _c in enumerate(_pp):
            _ps[_c] = _i
        if sum(1 for _c in range(P) if _ps[_c] % 2 != _c % 2) >= PARITY_FLIP_MIN:
            _by_rule.append(_sd)
        _sd += 1
    rec("A5-2b 硬编码 == 规则 R-PERM 产出", tuple(_by_rule) == tuple(PERM_SEEDS),
        "规则=%s 代码=%s" % (_by_rule, list(PERM_SEEDS)))
    # 负例：少一个种子 ⇒ 比较必须不等（证明该断言能真的失败）
    rec("A5-2b 负例 少一个种子会被抓到",
        tuple(_by_rule) != tuple(PERM_SEEDS[:-1]), "truncated 比较必须不等")

    # ---- A5-9 零假设分布自检（REV1.1 §4.4 新增）：三条，各自都能真的翻错
    prof = {c: K4_R[20261030]["8"][c] for c in range(P)}
    q50, q95, q99, mx, _ = null_quantiles(prof, k=N_ARR - 1, draws=800)
    rec("A5-9a 画像的零假设分位数量级", abs(q50 - 0.083) <= 0.02 and abs(q99 - 0.138) <= 0.02,
        "q50=%.4f(≈0.083) q99=%.4f(≈0.138) q95=%.4f" % (q50, q99, q95))

    # ① 恒定画像 ⇒ Δ 必须≈0 ⇒ 落在 q95 内（内容主导的极端形态）
    flat = {c: 0.25 for c in range(P)}
    d_flat = delta_of_slots([flat[perm_of(1)[i]] for i in range(P)])
    _, q95f, _, _, _ = null_quantiles(flat, k=N_ARR - 1, draws=400)
    rec("A5-9b 恒定画像 Δ≈0 且 ≤q95", d_flat < 1e-12 and d_flat <= q95f,
        "Δ=%.2e q95=%.2e" % (d_flat, q95f))

    # ② 位置主导构造：画像按**槽**交替 ⇒ 无论怎么置换，Δ 恒为画像差 ⇒ 必须 ≥q99
    pos_prof = [0.60 if i % 2 == 0 else 0.10 for i in range(P)]
    R_pos = {}
    for a in range(N_ARR):
        pm = perm_of(a)
        pos = pos_of(pm)
        # 键 c 落在槽 pos[c] ⇒ 取该槽的值（值跟槽走）
        R_pos[a] = {c: pos_prof[pos[c]] for c in range(P)}
    d_pos, _ = delta_obs(R_pos)
    prof_pos = key_profile(R_pos)
    _, _, q99p, mxp, _ = null_quantiles(prof_pos, k=N_ARR - 1, draws=800)
    rec("A5-9c 位置主导构造 Δ_obs ≥q99", d_pos >= q99p,
        "Δ_obs=%.4f q99=%.4f max=%.4f" % (d_pos, q99p, mxp))

    # ③ 内容主导构造：残差只跟键走 ⇒ Δ_obs 必须 ≤q95（**必须能判成内容**）
    R_ct = {a: {c: prof[c] for c in range(P)} for a in range(N_ARR)}
    d_ct, _ = delta_obs(R_ct)
    _, q95c, _, _, _ = null_quantiles(prof, k=N_ARR - 1, draws=800)
    rec("A5-9d 内容主导构造 Δ_obs ≤q95", d_ct <= q95c,
        "Δ_obs=%.4f q95=%.4f" % (d_ct, q95c))

    # ④ 两支必须真能分辨（否则判据无意义）
    rec("A5-9e 两支可分辨（距离>0.1）", abs(d_pos - d_ct) > 0.1,
        "位置版=%.4f 内容版=%.4f" % (d_pos, d_ct))

    ok = sum(1 for x in res if x["ok"])
    print("  代数夹具：PASS=%d FAIL=%d" % (ok, len(res) - ok))
    return res


# ------------------------------------------------------------------ 单格
def run_cell(seed, a):
    """一格：`TRAIN_KEYS[seed][:15]` 按 `π_a` 重排后跑 `K3.run_cell(11, seed)`。"""
    J.ensure(seed)                       # ★ 必须先 ensure：它才写入 TRAIN_KEYS
    original = list(J.TRAIN_KEYS[seed])
    perm = perm_of(a)
    base15 = original[:P]
    try:
        J.TRAIN_KEYS[seed] = [base15[j] for j in perm] + original[P:]
        rec = K3.run_cell(M_FILL, seed)
    finally:
        J.TRAIN_KEYS[seed] = original
    restored = list(J.TRAIN_KEYS[seed]) == original

    per_layer, ok_all = {}, True
    for li, pl in rec.get("per_layer", {}).items():
        seq = [t for t in J.TRACE if int(t["layer"]) == int(li)]
        r = per_key_residuals(seq, P)
        if r is None:
            per_layer[str(li)] = {"bad": True}
            ok_all = False
            continue
        per_layer[str(li)] = {"r": list(r)}

    # 跨层上中位 ⇒ 每键一个标量（按 canonical 下标索引）
    R = {}
    for c in range(P):
        vals = [v["r"][pos_of(perm)[c]] for v in per_layer.values() if "r" in v]
        R[c] = J._med(vals) if vals else None

    return {
        "cell": "P15", "a": a, "perm": perm, "seed": seed,
        "P": P, "steps": rec.get("steps"), "cycles": K3.CYCLES,
        "n_layers": rec.get("n_layers"), "w_calls": rec.get("w_calls"),
        "period": rec.get("period"), "frozen_hits": rec.get("frozen_hits"),
        "n_trace": rec.get("n_trace"), "n_trace_expected": rec.get("n_trace_expected"),
        "trace_ok": rec.get("trace_ok"),
        "u_dev_max": rec.get("u_dev_max"), "cap_bound_n": rec.get("cap_bound_n"),
        "cap_slack_min": rec.get("cap_slack_min"),
        "W_finite": rec.get("W_finite"), "diverged": rec.get("diverged"),
        "r_end_analyze": rec.get("r_end_analyze"),
        "restored": restored, "vector_ok": ok_all,
        "R": {str(c): R[c] for c in R},
        "per_layer": per_layer,
        "seconds": rec.get("seconds"),
    }


# ------------------------------------------------------------------ Stage A
def stage_a():
    print("=" * 96)
    print("P136-0K5 Stage A —— 代数夹具 + 排列夹具（不跑装置）")
    print("=" * 96)
    res = algebra_selftest()
    print("-" * 96)
    print("排列（★ 冻结；perm[i]=槽 i 放的 canonical 键）")
    for a in range(4):
        p = perm_of(a)
        print("  a=%d perm=%s  奇偶改变=%d" % (a, p, parity_flips(p)))
    ok = sum(1 for x in res if x["ok"])
    fail = len(res) - ok
    print("-" * 96)
    print("Stage A 汇总：PASS=%d  FAIL=%d  ⇒ %s" % (ok, fail, "全绿" if fail == 0 else "★有红"))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "p136k5_stage_a.json"), "w") as f:
        json.dump({"checks": res, "pass": ok, "fail": fail, "total": len(res)}, f, indent=1)
    return fail == 0


# ------------------------------------------------------------------ 汇总
def agg():
    import glob
    files = sorted(glob.glob(os.path.join(OUT_DIR, "p136k5_*_a*.json")))
    cells = {}
    for fp in files:
        d = json.load(open(fp))
        cells[(d["seed"], d["a"])] = d
    print("=" * 96)
    print("P136-0K5 汇总（REV 1.1）—— 逐键末态残差归「内容」还是「位置」（P=15，%d 排列 × 3 seed）"
          % N_ARR)
    print("=" * 96)
    need = [(sd, a) for sd in SEEDS for a in range(N_ARR)]
    miss = [k for k in need if k not in cells]
    if miss:
        print("★ 缺格 %d 个 ⇒ 不出判决（记 BAD，不得静默跳过）：%s" % (len(miss), miss))
        return 2

    rows = []
    for sd in SEEDS:
        print("\n--- seed %d ---" % sd)
        c0 = cells[(sd, 0)]
        anchor_ok = None
        got0 = c0.get("per_layer", {}).get("8", {}).get("r")
        if sd in K4_R and got0:
            anchor_ok = all(abs(g - e) <= 5e-5 for g, e in zip(got0, K4_R[sd]["8"]))
            print("  A5-4 a=0 vs 0K4 逐位重现：%s" % ("✓" if anchor_ok else "★红"))
        g_ok, g_bad = True, []
        for a in range(N_ARR):
            d = cells[(sd, a)]
            fh_exp = (d.get("n_layers") or 0) * ((d.get("steps") or 0) - P)
            for nm, ok in [
                ("steps==570", d.get("steps") == 570),
                ("period==15", d.get("period") == P),
                ("frozen_hits 恒等式", d.get("frozen_hits") == fh_exp),
                ("trace_ok", bool(d.get("trace_ok"))),
                ("cap_bound_n==0", d.get("cap_bound_n") == 0),
                ("|u-u*|<=1e-9", (d.get("u_dev_max") or 0) <= 1e-9),
                ("W_finite", bool(d.get("W_finite"))),
                ("not diverged", not d.get("diverged")),
                ("restored", bool(d.get("restored"))),
                ("vector_ok", bool(d.get("vector_ok"))),
            ]:
                if not ok:
                    g_ok = False
                    g_bad.append("a=%d %s" % (a, nm))
        print("  A5-5/6/7/8 守卫：%s%s"
              % ("✓ 全过" if g_ok else "★红", "" if g_ok else " " + str(g_bad)))

        R = {a: {int(c): v for c, v in cells[(sd, a)]["R"].items()} for a in range(N_ARR)}
        d_ob, d_each = delta_obs(R)
        prof = key_profile(R)
        q50, q95, q99, mx, _ = null_quantiles(prof, k=N_ARR - 1)
        v_key = _var([prof[c] for c in sorted(prof)])

        p51 = d_ob <= q95
        f5a = d_ob >= q99
        print("  Δ_obs = %.5f   （a=1..%d 均值）" % (d_ob, N_ARR - 1))
        print("  零假设 null：q50=%.4f q95=%.4f q99=%.4f max=%.4f"
              % (q50, q95, q99, mx))
        print("  P5-1 内容主导 Δ_obs≤q95 ? %s      F5-a 位置主导 Δ_obs≥q99 ? %s"
              % (p51, f5a))
        print("  Δ(a) 逐排列：%s"
              % " ".join("a%d=%.4f" % (a, d_each[a]) for a in sorted(d_each)))
        print("  [只报出] V_key=%.4g  μ_c=%s"
              % (v_key, " ".join("%.3f" % prof[c] for c in sorted(prof))))
        rows.append({"seed": sd, "d_obs": d_ob, "q50": q50, "q95": q95, "q99": q99,
                     "mx": mx, "p51": p51, "f5a": f5a, "v_key": v_key,
                     "anchor": anchor_ok, "guard": g_ok, "d_each": d_each})

    print("\n" + "=" * 96)
    all_ok = all(r["guard"] for r in rows)
    p51_all = all(r["p51"] for r in rows)
    f5a_any = any(r["f5a"] for r in rows)
    print("P5-1 内容主导 : %s   [Δ_obs=%s | q95=%s]"
          % ("✓ 三 seed 全过" if p51_all else "★未过",
             ["%.4f" % r["d_obs"] for r in rows],
             ["%.4f" % r["q95"] for r in rows]))
    print("F5-a 位置主导 : %s   [q99=%s]"
          % ("★触发" if f5a_any else "未触发", ["%.4f" % r["q99"] for r in rows]))
    print("A5-4 装置锚   : %s"
          % ("✓ a=0 与 0K4 逐位一致" if all(r["anchor"] in (True, None) for r in rows) else "★红"))
    print("守卫          : %s" % ("✓ 全过" if all_ok else "★红"))
    print("-" * 96)
    if not all_ok:
        v = "CENSORED（守卫失败，不出判决）"
    elif p51_all and not f5a_any:
        v = "CONFIRMED（内容主导）"
    elif f5a_any:
        v = "FALSIFIED(F5-a)（位置主导）"
    else:
        v = "AMBIGUOUS"
    print("★ 判决 = %s" % v)
    print("  [只报出·不进判决表] P5-2 奇偶是否消解：Δ(a=0) 与 置换均值 = %s / %s"
          % (" ".join("%.4f" % r["d_each"][0] for r in rows),
             " ".join("%.4f" % r["d_obs"] for r in rows)))
    print("=" * 96)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--one", nargs=2, metavar=("SEED", "A"))
    ap.add_argument("--agg", action="store_true")
    ns = ap.parse_args()

    if ns.stage_a:
        return 0 if stage_a() else 1
    if ns.probe:
        for a in range(4):
            p = perm_of(a)
            print("a=%d perm=%s 奇偶改变=%d" % (a, p, parity_flips(p)))
        return 0
    if ns.one:
        seed, a = int(ns.one[0]), int(ns.one[1])
        d = run_cell(seed, a)
        os.makedirs(OUT_DIR, exist_ok=True)
        fp = os.path.join(OUT_DIR, "p136k5_%d_a%d.json" % (seed, a))
        with open(fp, "w") as f:
            json.dump(d, f, indent=1)
        d_bar = delta_at({a: {int(c): v for c, v in d["R"].items()}}, a)
        print("K5 seed=%d a=%d steps=%s trace_ok=%s restored=%s  Δ=%.5f  %.1fs"
              % (seed, a, d["steps"], d["trace_ok"], d["restored"], d_bar or -1,
                 d.get("seconds") or -1), flush=True)
        print("   R[by canonical key] = %s"
              % " ".join("%.4f" % d["R"][str(c)] for c in range(P)), flush=True)
        return 0
    if ns.agg:
        return agg()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())