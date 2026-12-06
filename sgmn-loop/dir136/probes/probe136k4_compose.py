#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`P136-0K4` —— 「成分效应」的一般规律：`analyze` 的下降是**选择效应**还是**真耦合**？

★★ 依据：`revolve/P136-0K4-PREREG.md`（`REV 1.0` 冻结，阈值此后不得改动）。

★★ 派生方式：**`import probe136k3_interval as K3` 并直接调用其 `run_cell`**，而不是复制源码。
   ⇒ 写钩子、`u` 钉死、`eta`、两个 `*_perstep` 参考量、`J.TRACE` 的记录口径
     **全部是 `P136-0K3` 的同一批对象** ⇒ 本卡**零行**装置代码。
   ★ 本卡只新增**测量层**：逐键末态残差向量 `r[0..14]`、三个统计量、子集枚举。

★★ 唯一配置：`P = 15`（与 `0K3` 的 `M11` **逐字节同构**：`TRAIN_KEYS[:15]`、`CYCLES=38`、`steps=570`）。
   于是 `analyze` 口径可与 `0K3` 的 `M11` **逐 seed 精确对照** ⇒ 装置锚 `A4-6`。

★★ 全部 `q` 的子集枚举总数 `Σ C(15,q) = 2^15 = 32768` ⇒ 成本可忽略；
   这**就是**任务书要求的「乱序取键」对照，且比手挑一格**严格更强**（§2.3）。

用法：`--algebra-selftest` / `--stage-a` / `--one SEED` / `--all` / `--agg`
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import probe136k3_interval as K3                                    # noqa: E402
import probe136j_baseline as J                                     # noqa: E402

OUT = K3.OUT
SEEDS = K3.SEEDS
NK = K3.NK                    # 4 —— 原有键
P = 15                        # ★ 固定：= 0K3 的 M11（NK + 11 填充）
M_FILL = P - NK               # 11 —— 填充键数
CYCLES = K3.CYCLES            # 38
U_STAR = K3.U_STAR

# ---- 冻结阈值（pre-reg §4；此后不得改动）
REL_SPREAD_MIN = 0.30         # `P4-1`
SEL_RATIO_MAX = 0.75          # `P4-2`
COUPLE_TOL = 0.10             # `P4-3`
PREFIX_MIN_IN = 13            # `P4-4`（共 14 个 q：2..15）
ANCHOR_REL = 1e-6             # `A4-6`

# ---- 锚：`P136-0K3` 的逐 seed 实测（从 `dir136/out/p136k3_*.json` 读出的 `float64`）
K3_M11_ANALYZE = {
    20261028: 0.16177489073551565,
    20261029: 0.16676161769289383,
    20261030: 0.17768307657222715,
}
K3_M00_TRACKED = {
    20261028: 0.4287090625955315,
    20261029: 0.3807596633802646,
    20261030: 0.3951295153856427,
}


# ===================================================== 测量层（本卡唯一新增）
def per_key_residuals(seq, p=P):
    """★ pre-reg §2.2：末循环内 `slot == s` 的那次写的 `r_norm` ⇒ 逐键末态残差 `r[0..p-1]`。

    `seq` = 该层的逐写序列（按写序）。末循环 = 最后 `p` 条。
    ★ `slot = steps % period` 且批按 `keys` 顺序建 ⇒ 末循环内 `slot == s` 写的就是 `keys[s]`。
      该等值**不靠断言相信** —— 由 `A4-2`/`A4-3` 反证（见下）。
    ★ 若某槽缺失/重复 ⇒ 返回 `None`（**不得**用部分槽凑数）。
    """
    if len(seq) < p:
        return None
    tail = seq[-p:]
    got = {}
    for t in tail:
        s = int(t["slot"])
        if s in got:
            return None                     # 重复槽 ⇒ 残破
        got[s] = float(t["r_norm"])
    if sorted(got) != list(range(p)):
        return None                         # 缺槽 ⇒ 残破
    return [got[s] for s in range(p)]


def prefix_stats(r, q):
    """`M(q)` / `A(q)` / `X(q)`（pre-reg §2.3）。`r[0:q]` 的**前缀**。"""
    sub = r[:q]
    return J._med(sub), sum(sub) / len(sub), max(sub)


def band_of(r, q):
    """`band(q)`：遍历 `{0..len(r)-1}` 的**全部** `C(n,q)` 个 `q`-子集，取 `M(S)` 的 `p5/p50/p95`。

    ★ 这是「乱序取键」的**完整**对照（pre-reg §2.3），`C(15,4)=1365` 只是其中一档。
    ★ 注意：`M(S)` 用 `J._med`（**上中位**），与主判量**同口径**。
    """
    n = len(r)
    vals = sorted(J._med([r[i] for i in idx]) for idx in itertools.combinations(range(n), q))
    return _pct(vals, 5.0), _pct(vals, 50.0), _pct(vals, 95.0)


def _pct(sorted_vals, pct):
    """线性插值分位（值已排序）。空集 ⇒ `None`。"""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def analyse_vector(r):
    """给定逐键残差向量，算出本卡的全部统计量（纯函数 ⇒ 夹具可直接测）。"""
    n = len(r)
    per_q = {}
    for q in range(1, n + 1):
        m_, a_, x_ = prefix_stats(r, q)
        per_q[q] = {"M": m_, "A": a_, "X": x_}
    # band(q) 从 q=2 起（q=1 时 band 恒等于取值集合，无信息）
    for q in range(2, n + 1):
        lo, mid, hi = band_of(r, q)
        per_q[q].update({"b_p5": lo, "b_p50": mid, "b_p95": hi,
                         "in_band": (lo - 1e-15) <= per_q[q]["M"] <= (hi + 1e-15)})
    med_all = J._med(r)
    tr_med = J._med(r[:NK])
    fill_med = J._med(r[NK:])
    return {
        "r": [float(x) for x in r],
        "r_median": med_all, "r_min": min(r), "r_max": max(r),
        "tracked_median": tr_med, "filler_median": fill_med,
        "rel_spread": ((max(r) - min(r)) / med_all) if med_all else None,   # P4-1
        "sel_ratio": (fill_med / tr_med) if tr_med else None,               # P4-2
        "per_q": {str(k): v for k, v in per_q.items()},
        "x_monotone": all(per_q[q + 1]["X"] >= per_q[q]["X"] - 1e-15 for q in range(1, n)),
    }


# ------------------------------------------------------------------ 代数夹具
def algebra_selftest():
    """`A4-5a/b/c` —— 每条**必须能失败**（pre-reg §5 的可手算算例）。"""
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-40s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    # ---- A4-5a：§5 主算例（5 键、手算值逐项核对）
    r = [0.10, 0.50, 0.30, 0.90, 0.20]
    m2, a2, x2 = prefix_stats(r, 2)
    m_all, a_all, x_all = prefix_stats(r, 5)
    # P4-2 缩小版：nk=2 ⇒ median(r[0:2]) vs median(r[2:5])
    tr = J._med(r[:2])
    fl = J._med(r[2:])
    ratio = fl / tr
    rec("A4-5a median(前2)=0.50", abs(tr - 0.50) < 1e-12, "got=%.6f" % tr)
    rec("A4-5a median(后3)=0.30", abs(fl - 0.30) < 1e-12, "got=%.6f" % fl)
    rec("A4-5a P4-2 口径 0.60≤0.75", abs(ratio - 0.60) < 1e-12, "ratio=%.6f" % ratio)
    rec("A4-5a M(5)=0.30 A(5)=0.40 X(5)=0.90",
        abs(m_all - 0.30) < 1e-12 and abs(a_all - 0.40) < 1e-12 and abs(x_all - 0.90) < 1e-12,
        "M=%.6f A=%.6f X=%.6f" % (m_all, a_all, x_all))
    # band(4)：{0.50,0.30,0.50,0.30,0.50} ⇒ p5=0.30 p50=0.50 p95=0.50
    lo, mid, hi = band_of(r, 4)
    m4, _, _ = prefix_stats(r, 4)
    rec("A4-5a band(4) = 0.30/0.50/0.50",
        abs(lo - 0.30) < 1e-12 and abs(mid - 0.50) < 1e-12 and abs(hi - 0.50) < 1e-12,
        "p5=%.6f p50=%.6f p95=%.6f" % (lo, mid, hi))
    rec("A4-5a M(4)=0.50 ∈ band(4)", abs(m4 - 0.50) < 1e-12 and lo <= m4 <= hi,
        "M(4)=%.6f band=[%.6f,%.6f]" % (m4, lo, hi))
    rec("A4-5a rel_spread=2.667≥0.30", abs((max(r) - min(r)) / J._med(r) - 2.6667) < 1e-3,
        "rel_spread=%.4f" % ((max(r) - min(r)) / J._med(r)))

    # ---- A4-5b：★ 负例 —— 全等向量必须让 P4-1 与 P4-2 双双为红
    flat = [0.40] * 5
    rs_flat = (max(flat) - min(flat)) / J._med(flat)
    ratio_flat = J._med(flat[2:]) / J._med(flat[:2])
    rec("A4-5b 负例 rel_spread=0 <0.30", rs_flat < REL_SPREAD_MIN, "rel_spread=%.6f" % rs_flat)
    rec("A4-5b 负例 P4-2 比值=1.0 >0.75", ratio_flat > SEL_RATIO_MAX, "ratio=%.6f" % ratio_flat)

    # ---- A4-5c：★ 顺序无关性 —— `max`/`median`/`mean` 对集合的**置换不变**
    #   若实现误取「末 q 个」（而非任意子集），则 band 与逆序的 band 会不同。
    rev = list(reversed(r))
    ok_perm = True
    for q in (2, 3, 4, 5):
        b1 = band_of(r, q)
        b2 = band_of(rev, q)
        if any(abs(x - y) > 1e-12 for x, y in zip(b1, b2)):
            ok_perm = False
            break
    rec("A4-5c band 置换不变(顺序无关)", ok_perm,
        "C(5,q) 子集枚举对 r 与其逆序给出同一 band")
    #   ★ 真正的负例：若把 band 误实现成「只取前 q 个」，则 q=4 时 band 退化成单点 0.50，
    #     而**正确**实现给出 p5=0.30 ⇒ 断言 `|p5-0.30|<1e-12` 能把误实现抓红。
    #     ★ 本项初版写成 `p5 > 0.30+ε`（反向）⇒ 正确实现会红 ⇒ 已修。
    lo4, _, _ = band_of(r, 4)
    rec("A4-5c 负例(误取前缀 ⇒ band 退化)", abs(lo4 - 0.30) < 1e-12,
        "p5=%.6f（正确应为 0.30；若误取前缀则退化成 0.50 ⇒ 本项红）" % lo4)

    # ---- A4-5d：per_key_residuals 的窗口与残破检测
    seq = [{"slot": s % 5, "r_norm": float(10 * (i // 5) + s % 5)} for i, s in
           enumerate([0, 1, 2, 3, 4] * 3)]
    got = per_key_residuals(seq, p=5)
    rec("A4-5d 末循环逐槽抽取", got is not None and got == [20.0, 21.0, 22.0, 23.0, 24.0],
        "got=%s（末循环 = 第 3 圈）" % got)
    #   ★ 负例必须**真的**造成残破。初版用 `seq[:-1]`（去掉最后一条）——
    #     而 `[0,1,2,3,4]*3` 去掉末条后末 5 条仍是 `{4,0,1,2,3}` **槽齐全** ⇒ 该负例**不可能红**。
    #     改用「追加一条重复末条」⇒ 末 5 条槽变成 `{1,2,3,4,4}`（重复 + 缺槽）⇒ 必须返回 None。
    bad = seq + [seq[-1]]
    got_bad = per_key_residuals(bad, p=5)
    rec("A4-5d 负例 重复槽 ⇒ None", got_bad is None,
        "got=%s（重复末槽时必须 None；初版 seq[:-1] 槽仍齐全、抓不到）" % (got_bad,))

    print("  A4-5 汇总：PASS=%d FAIL=%d" % (rep["pass"], rep["fail"]), flush=True)
    rep["total"] = rep["pass"] + rep["fail"]
    return rep


# ------------------------------------------------------------------- 单格运行
def run_cell(seed):
    """一格：`P=15`、`CYCLES=38` ⇒ 与 `0K3` 的 `M11` **逐字节同构**（`m = 11`）。

    ★ 直接调用 `K3.run_cell(11, seed)` ⇒ **零行装置代码**；本函数只加测量层。
    """
    rec = K3.run_cell(M_FILL, seed)         # m = 11 ⇒ P = NK + 11 = 15
    per_layer = {}
    ok_all = True
    for li, pl in rec.get("per_layer", {}).items():
        seq = [t for t in J.TRACE if int(t["layer"]) == int(li)]
        r = per_key_residuals(seq, P)
        if r is None:
            per_layer[str(li)] = {"bad": True}
            ok_all = False
            continue
        an = analyse_vector(r)
        # ★ A4-2 / A4-3 的反证量（同一层同一次运行内的重算 vs `analyze`/`0K3` 的口径）
        an["recomputed_analyze"] = an["r_median"]
        an["recomputed_tracked"] = an["tracked_median"]
        an["j_analyze_r_end"] = pl.get("r_end")
        an["j_tracked_r_end"] = pl.get("r_end_tracked")
        per_layer[str(li)] = an

    # 跨层上中位（与 `0K3` 的 `_med2` 同口径）
    def _med_of(key):
        vals = [v[key] for v in per_layer.values()
                if isinstance(v, dict) and v.get(key) is not None]
        return J._med(vals) if vals else None

    out = {
        "cell": "P15", "P": P, "nk_tracked": NK, "n_filler": M_FILL,
        "cycles": CYCLES, "steps": rec.get("steps"), "seed": seed,
        "r_end_analyze": rec.get("r_end_analyze"),
        "r_end_tracked": rec.get("r_end_tracked"),
        "n_trace": rec.get("n_trace"), "n_trace_expected": rec.get("n_trace_expected"),
        "trace_ok": rec.get("trace_ok"),
        "w_calls": rec.get("w_calls"), "n_layers": rec.get("n_layers"),
        "period": rec.get("period"), "frozen_hits": rec.get("frozen_hits"),
        "u_dev_max": rec.get("u_dev_max"), "cap_bound_n": rec.get("cap_bound_n"),
        "cap_slack_min": rec.get("cap_slack_min"),
        "lam_snapshot": rec.get("lam_snapshot"),
        "W_finite": rec.get("W_finite"), "diverged": rec.get("diverged"),
        "seconds": rec.get("seconds"),
        # 逐键残差的跨层上中位（主判量的口径）
        "r_median": _med_of("r_median"),
        "rel_spread": _med_of("rel_spread"),
        "sel_ratio": _med_of("sel_ratio"),
        "tracked_median": _med_of("tracked_median"),
        "filler_median": _med_of("filler_median"),
        "x_monotone": all(v.get("x_monotone") for v in per_layer.values()
                          if isinstance(v, dict) and "x_monotone" in v),
        "vector_ok": ok_all,
        "per_layer": {k: {kk: vv for kk, vv in v.items() if kk != "per_q"}
                      for k, v in per_layer.items()},
        # ★ 层的键是 {8,12,16}（实测 A4-8 的 lam_snapshot），**没有** "0" ⇒
        #   取 int 最小的那一层作代表，不硬编码 "0"（`DEF-136K4-003`）。
        "per_q_ref": (per_layer[str(_first_layer(per_layer))]["per_q"]
                      if per_layer and _first_layer(per_layer) is not None else None),
        "per_q_layer": _first_layer(per_layer),
    }
    return out


def _parity(per_layer):
    """键序号奇偶性的残差对比（**事后探索量，不进判据**）。

    对每层分别取 even 槽 `{0,2,4,...}` 与 odd 槽 `{1,3,5,...}` 的上中位，再跨层取上中位。
    返回 `(even_med, odd_med, ratio)`，`ratio = odd / even`。
    """
    evs, ods = [], []
    for v in per_layer.values():
        if not isinstance(v, dict) or "r" not in v:
            continue
        r = v["r"]
        evs.append(J._med([r[i] for i in range(0, len(r), 2)]))
        ods.append(J._med([r[i] for i in range(1, len(r), 2)]))
    ev = J._med(evs) if evs else None
    od = J._med(ods) if ods else None
    return ev, od, ((od / ev) if (ev and od is not None) else None)


def _first_layer(per_layer):
    """层键是字符串化的 int（实测 {8,12,16}）⇒ 取最小者；无层 ⇒ None。"""
    ks = [int(k) for k, v in per_layer.items() if isinstance(v, dict) and "r" in v]
    return min(ks) if ks else None


# ------------------------------------------------------------------ Stage A
def stage_a():
    print("=" * 82)
    print("P136-0K4 Stage A —— 九条守卫（不产判据）")
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-42s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    # 先跑代数夹具
    alg = algebra_selftest()
    for c in alg["checks"]:
        rec(c["name"], c["ok"], c["detail"])

    # 一格（seed 0）
    r = run_cell(SEEDS[0])
    rec("A4-1 写次数", r["w_calls"] == r["n_layers"] * CYCLES * P,
        "w_calls=%s 期望=%s" % (r["w_calls"], r["n_layers"] * CYCLES * P))
    rec("A4-1b n_trace 完整", bool(r["trace_ok"]),
        "n_trace=%s 期望=%s" % (r["n_trace"], r["n_trace_expected"]))
    rec("A4-2 逐槽上中位 == analyze", _rel_ok(r["r_median"], r["r_end_analyze"], 1e-12),
        "recomputed=%.12f analyze=%.12f" % (r["r_median"] or -1, r["r_end_analyze"] or -1))
    rec("A4-3 tracked 前4槽 == r_end_tracked",
        _rel_ok(r["tracked_median"], r["r_end_tracked"], 1e-12),
        "recomputed=%.12f tracked=%.12f" % (r["tracked_median"] or -1, r["r_end_tracked"] or -1))
    rec("A4-4 X(q) 单调不降", bool(r["x_monotone"]), "x_monotone=%s" % r["x_monotone"])
    rec("A4-6 锚 == 0K3 的 M11", _rel_ok(r["r_end_analyze"], K3_M11_ANALYZE[SEEDS[0]], ANCHOR_REL),
        "got=%.12f ref=%.12f rel=%.2e"
        % (r["r_end_analyze"] or -1, K3_M11_ANALYZE[SEEDS[0]],
           _rel(r["r_end_analyze"], K3_M11_ANALYZE[SEEDS[0]])))
    #   ★★ `REV 1.1` 修 `DEF-136K4-001`：初版写作 `frozen_hits == 0` —— **错**。
    #     核 `0K3` 的六个格（`M00`/`M11` × 三 seed）实测：`frozen_hits` **严格等于**
    #     `n_layers * (steps - P)`（`M11`: 3*555=1665；`M00`: 3*148=444）——
    #     `FREEZE="both"` 下「首次循环无可冻结前值、之后每次都命中」是**正常行为**。
    #     ⇒ 换成**结构恒等式**（比 `==0` 更强：漏冻/多冻/错冻都会红）。
    fh_exp = (r["n_layers"] or 0) * ((r["steps"] or 0) - P)
    rec("A4-7 period==15 且 frozen_hits 恒等式",
        r["period"] == P and r["frozen_hits"] == fh_exp,
        "period=%s frozen_hits=%s 期望=%s(=n_layers*(steps-P))"
        % (r["period"], r["frozen_hits"], fh_exp))
    rec("A4-8 λ 快照", all(abs(v - K3.LAM) < 1e-12 for v in (r["lam_snapshot"] or {}).values()),
        "%s" % r["lam_snapshot"])
    rec("A4-9 u/cap 逐写守卫",
        (r["u_dev_max"] is not None and r["u_dev_max"] <= 1e-9)
        and r["cap_bound_n"] == 0
        and (r["cap_slack_min"] is not None and r["cap_slack_min"] > 0),
        "u_dev=%.2e cap_bound_n=%s slack_min=%.2e"
        % (r["u_dev_max"] or -1, r["cap_bound_n"], r["cap_slack_min"] or -1))
    rec("A4-10 逐键向量完整（无缺槽）", bool(r["vector_ok"]), "vector_ok=%s" % r["vector_ok"])

    print("=" * 82)
    print("Stage A 汇总：PASS=%d  FAIL=%d%s"
          % (rep["pass"], rep["fail"], "  ⇒ 全绿" if rep["fail"] == 0 else "  ⇒ ★有红"), flush=True)
    rep["total"] = rep["pass"] + rep["fail"]
    return rep


def _rel(a, b):
    if a is None or b is None:
        return float("inf")
    return abs(a - b) / max(abs(b), 1e-30)


def _rel_ok(a, b, tol):
    return _rel(a, b) <= tol


# --------------------------------------------------------------------- 汇总
def _load():
    out = {}
    for s in SEEDS:
        p = OUT / ("p136k4_P15_%d.json" % s)
        if p.exists():
            out[s] = json.loads(p.read_text())
    return out


def agg():
    d = _load()
    print("=" * 96)
    print("P136-0K4 汇总 —— 逐键末态残差 `r[0..14]` 与三个统计量（`P=15`）")
    rows = []
    for s in SEEDS:
        if s not in d:
            print("  ★缺 seed %d" % s)
            continue
        r = d[s]
        print("\n--- seed %d （P=%d steps=%s trace_ok=%s）---"
              % (s, r["P"], r["steps"], r["trace_ok"]))
        ref = r.get("per_q_layer")
        pl0 = r["per_layer"].get(str(ref)) if ref is not None else None
        if not pl0 or not r.get("per_q_ref"):
            print("  ★ 无可用层（per_q_layer=%s）" % ref)
            continue
        print("  代表层 = %s（实有层 %s）" % (ref, sorted(r["per_layer"], key=int)))
        vec = pl0["r"]
        print("  r[0..14] = %s" % ["%.4f" % x for x in vec])
        print("  原有键 median(r[0:4])  = %.6f   （0K3 的 M00 = %.6f）"
              % (pl0["tracked_median"], K3_M00_TRACKED[s]))
        print("  填充键 median(r[4:15]) = %.6f" % pl0["filler_median"])
        print("  P4-1 rel_spread = %.4f   (≥%.2f ? %s)"
              % (r["rel_spread"], REL_SPREAD_MIN, r["rel_spread"] >= REL_SPREAD_MIN))
        print("  P4-2 sel_ratio  = %.4f   (≤%.2f ? %s)"
              % (r["sel_ratio"], SEL_RATIO_MAX, r["sel_ratio"] <= SEL_RATIO_MAX))
        # ★★ `DEF-136K4-004`：`P4-3` 的参考量 `K3_M00_TRACKED` 是**跨层上中位**
        #   （`0K3` 的 `_med2("r_end_tracked")`）⇒ 比较时**必须**同样用跨层值。
        #   初版拿**代表层(8)单层**的 `median(r[0:4])` 去比跨层参考 ⇒ 苹果比橘子。
        #   ★ 独立依据：`A4-3` 已实测「跨层重算 == r_end_tracked」**逐位相等**（`1e-12`）。
        cross = r["tracked_median"]                     # 跨层（与 0K3 同口径，冻结一致）
        lay = pl0["tracked_median"]                     # 单层（仅供审计）
        coup = _rel(cross, K3_M00_TRACKED[s])
        coup_lay = _rel(lay, K3_M00_TRACKED[s])
        print("  P4-3 耦合偏差   = %.4f   (≤%.2f ? %s)  ← 跨层(冻结一致) 值=%.6f"
              % (coup, COUPLE_TOL, coup <= COUPLE_TOL, cross))
        print("       (审计) 单层(%s) 值=%.6f ⇒ 偏差 %.4f  ← 不用于判决；"
              "与跨层参考不可比（DEF-136K4-004）" % (ref, lay, coup_lay))
        # ---- 附：键序号奇偶性诊断（**报出即止**，事后探索量，不进任何判据）
        ev, od, par = _parity(r["per_layer"])
        print("  [探索·非判据] 奇偶性：even 上中位=%.6f  odd 上中位=%.6f  ratio=%.4f"
              % (ev or -1, od or -1, par if par is not None else -1))
        print("  %-4s %-9s %-9s %-9s %-22s %s" % ("q", "M(q)", "A(q)", "X(q)", "band(q) p5/p50/p95", "in?"))
        n_in = 0
        n_tot = 0
        for q in range(1, P + 1):
            c = r["per_q_ref"][str(q)]
            bs = ("%.4f/%.4f/%.4f" % (c["b_p5"], c["b_p50"], c["b_p95"])) if "b_p5" in c else "—"
            inm = c.get("in_band")
            if q >= 2:
                n_tot += 1
                n_in += 1 if inm else 0
            print("  %-4d %-9.4f %-9.4f %-9.4f %-22s %s"
                  % (q, c["M"], c["A"], c["X"], bs, "" if q < 2 else ("✓" if inm else "★外")))
        print("  P4-4 前缀代表性：%d/%d 个 q 在带内（门槛 %d/%d）⇒ %s"
              % (n_in, n_tot, PREFIX_MIN_IN, n_tot,
                 "PASS" if n_in >= PREFIX_MIN_IN else "FAIL"))
        rows.append({"seed": s, "rel_spread": r["rel_spread"], "sel_ratio": r["sel_ratio"],
                     "couple": coup, "couple_lay": coup_lay,
                     "prefix_in": n_in, "prefix_tot": n_tot,
                     "x_mono": r["x_monotone"]})

    print("\n" + "=" * 96)
    if len(rows) < len(SEEDS):
        print("★ 缺格 ⇒ 不出判决（记 BAD，不得静默跳过）")
        return
    p1 = all(x["rel_spread"] >= REL_SPREAD_MIN for x in rows)
    p2 = all(x["sel_ratio"] <= SEL_RATIO_MAX for x in rows)
    p3 = all(x["couple"] <= COUPLE_TOL for x in rows)
    p4 = all(x["prefix_in"] >= PREFIX_MIN_IN for x in rows)
    a4 = all(x["x_mono"] for x in rows)
    print("P4-1 异质性      : %s" % ("✓ 三 seed 全过" if p1 else "★红"))
    print("P4-2 选择效应    : %s" % ("✓ 三 seed 全过" if p2 else "★红"))
    print("P4-3 无耦合      : %s   [跨层口径｜单层偏差=%s]"
          % ("✓ 三 seed 全过" if p3 else "★红",
             ["%.4f" % x["couple_lay"] for x in rows]))
    print("P4-4 前缀代表性  : %s" % ("✓ 三 seed 全过" if p4 else "★红（辅助，不进判决表）"))
    print("A4-4 X(q) 单调   : %s" % ("✓" if a4 else "★红 ⇒ 整卡 INVALID"))
    print("-" * 96)
    if not a4:
        v = "INVALID（X(q) 不单调 ⇒ 子集取错）"
    elif not p1:
        v = "FALSIFIED(F4-c) —— 残差不异质 ⇒ 选择效应数学上不可能"
    elif not p2:
        v = "FALSIFIED(F4-a) —— 填充键不比原有键低 ⇒ 下降不是选择"
    elif not p3:
        v = "FALSIFIED(F4-b) —— 加键显著改变原有键 ⇒ 存在真耦合"
    else:
        v = "CONFIRMED —— H4-1 成立：下降是选择效应"
    print("★ 判决 = %s" % v)
    if p1 and p2 and p3 and not p4:
        print("  ★ 附注：P4-4 失败 ⇒ 前缀非典型，解释**仅限该前缀**（pre-reg §4.1 预先声明）")
    print("=" * 96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algebra-selftest", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--one", type=int, default=None, help="单格：seed")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()

    if a.algebra_selftest:
        rep = algebra_selftest()
        sys.exit(0 if rep["fail"] == 0 else 1)
    if a.stage_a:
        rep = stage_a()
        (OUT / "p136k4_stage_a.json").write_text(json.dumps(rep, indent=2))
        sys.exit(0 if rep["fail"] == 0 else 1)
    if a.one is not None:
        r = run_cell(a.one)
        (OUT / ("p136k4_P15_%d.json" % a.one)).write_text(json.dumps(r, indent=2))
        print("P15  seed=%d  analyze=%.6f  tracked=%.6f  rel_spread=%.4f  sel_ratio=%.4f  trace_ok=%s  %ss"
              % (a.one, r["r_end_analyze"] or -1, r["r_end_tracked"] or -1,
                 r["rel_spread"] or -1, r["sel_ratio"] or -1, r["trace_ok"], r["seconds"]))
        sys.exit(0)
    if a.all:
        for s in SEEDS:
            p = OUT / ("p136k4_P15_%d.json" % s)
            if p.exists():
                print("已有 seed %d，跳过" % s)
                continue
            r = run_cell(s)
            p.write_text(json.dumps(r, indent=2))
            print("P15  seed=%d  analyze=%.6f  sel_ratio=%.4f  trace_ok=%s"
                  % (s, r["r_end_analyze"] or -1, r["sel_ratio"] or -1, r["trace_ok"]))
        sys.exit(0)
    if a.agg:
        agg()
        sys.exit(0)
    ap.print_help()


if __name__ == "__main__":
    main()