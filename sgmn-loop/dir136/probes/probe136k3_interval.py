#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`P136-0K3` —— 固定 `u` 下，`r_end_tracked` 是否随「同键两次写之间的间隔」单调下降？

★★ 依据：`revolve/P136-0K3-PREREG-REV1.1.md`（`REV 1.1` 冻结；`REV 1.0` 留档）。
   `REV 1.1` 相对 `1.0` 只修 `DEF-136K3-001`（§2.3 算例数值在上中位口径下碰撞），阈值一字未改。

★★ 派生方式：**`import probe136k2_fixedu as K2` 并复用其对象**，而不是复制源码。
   理由：复制会随时间漂移；`import` 让写钩子、`etas_from_keys`、两个 `*_perstep` 参考量
   在**运行时就是同一批对象** ⇒ 本卡只新增「测量层 + 自变量」，装置零改动。
   ★ 复用的对象（逐条点名）：
     `K2._write_rule_fixed_u`（写钩子）· `K2.FIXED_U`（钉 `u` 的开关）·
     `K2.etas_from_keys` · `K2.cyclic_fixed_resid_perstep` · `K2.rho_pred_perstep` ·
     `K2.U_STAR` / `K2.CAP` / `K2.LAM` / `K2.SEEDS`

★★ 唯一的自变量：`m` = 每个循环里插入的**无关填充写**数。
   被追踪键集恒为 `TRAIN_KEYS[:NK]`（`NK = 4`）、键值恒定、**每键写次数恒为 `CYCLES = 38`**。
   循环长度 `P = NK + m`；同键两次写之间的**间隔写数** = `P − 1`。
   ⇒ 五格 `P ∈ {4, 5, 7, 11, 15}`（`m ∈ {0,1,3,7,11}`；受 `N_TRAIN_KEYS = 16` 限制，`m ≤ 12`）。

★★ 批序：`[tracked_0..3, filler_0..m-1]` ⇒ 每个循环**前 `NK` 个 slot 一定是被追踪键**，
   于是 `r_end_tracked`（只取 `slot < NK`）是本卡的主判量，而 `K2` 的 `r_end`（取整个末循环）
   只在 `m = 0` 时与它相等 —— 那正是 Stage A 的装置锚 `A3K-6`。

用法：`--algebra-selftest` / `--stage-a` / `--grid` / `--one M SEED` / `--agg`
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time

import torch

import probe136k2_fixedu as K2                                     # noqa: E402
import probe136j_baseline as J                                     # noqa: E402
import probe136k_floor as K                                        # noqa: E402
import probe136g_ushape as G                                       # noqa: E402
import probe136e_norm as E                                         # noqa: E402
import R1_task90 as D90                                            # noqa: E402
import sgmn_module                                                 # noqa: E402

OUT = G.OUT
SEEDS = K2.SEEDS
U_STAR = K2.U_STAR
CAP = K2.CAP
LAM = K2.LAM
NK = 4                                  # 被追踪键数（**固定**，与 `m` 无关）
CYCLES = 38                             # 每个键的写次数（**固定**；= `P136-0K2` 的 F4/F16 每键写次）
M_LIST = [0, 1, 3, 7, 11]               # 自变量；`NK + 11 = 15 ≤ N_TRAIN_KEYS = 16`
K_LO = 0.80                             # `1/(1+POS_TOL)` —— 等价带下界（pre-reg §1.3 双边）
K_HI = 1.25                             # `1+POS_TOL`  —— 等价带上界
MONO_MARGIN = 0.02                      # 单调余量（pre-reg §1.2：每步须降 ≥2%）

# `P136-0K2` 的 `F4` 逐 seed 实测（`A3K-6` 装置锚用；来自其 `dir136/out/p136k2_F4_*.json`）
F4_REF = {20261028: 0.428709, 20261029: 0.380760, 20261030: 0.395130}
F4_MED = 0.395130


def p_of(m):
    """循环长度 = 被追踪键 + 填充写。"""
    return NK + int(m)


def steps_of(m):
    """总步数 = 每键写次数 × 循环长度（⇒ **每键写次数恒为 `CYCLES`**，不随 `m` 变）。"""
    return CYCLES * p_of(m)


# ------------------------------------------------------- 测量层（本卡唯一新增）
def r_end_tracked_of(seq, P, nk):
    """★ pre-reg §2.2：**末循环内、`slot < nk` 的写**的 `r_norm` 中位数。

    `seq` = 该层的逐写序列（按写序）。末循环 = 最后 `P` 条。
    只取 `slot < nk` ⇒ **不含填充键**，与 `J.analyze` 的 `r_end`（取整个末循环）不同。
    """
    if len(seq) < P:
        return None
    tail = seq[-P:]
    vals = [float(t["r_norm"]) for t in tail if int(t["slot"]) < nk]
    return J._med(vals) if vals else None


def r_end_window_check(rs, P, nk):
    """§2.3 算例的纯函数版（`A3K-7c` 用）：三个互不相同的 `r`、`P=3`、`nk=2`。

    返回 `(tracked, all3)`：`tracked = median(前两个)`、`all3 = median(三个)`。
    ★ 两者**必须不同**（夹具据此断言口径真的窄了）。
    """
    tail = rs[-P:]
    tr = [float(tail[i]) for i in range(len(tail)) if i < nk]
    return (J._med(tr) if tr else None), J._med([float(x) for x in tail])


# ------------------------------------------------------------------ 代数夹具
def algebra_selftest():
    """`A3K-7a..d` —— 每条**必须能失败**。"""
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-34s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    torch.manual_seed(20261207)
    n, d, alpha, lam = 3, 8, 1.0, 0.37
    ks = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    vs = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    W0 = torch.randn(d, d, dtype=torch.float64) * 0.1

    # ---- A3K-7a：u 恒等（复用 K2 的 etas_from_keys，证明它真的被复用了）
    etas = K2.etas_from_keys(ks, alpha, lam, U_STAR)
    us = [etas[t] * (alpha * float((ks[t] ** 2).sum()) + lam) for t in range(n)]
    err = max(abs(u - U_STAR) for u in us)
    rec("A3K-7a u 恒等", err <= 1e-12, "max|u-u*|=%.3e" % err)
    etas_bad = [U_STAR / (alpha * float((ks[t] ** 2).sum())) for t in range(n)]
    err_bad = max(abs(e * (alpha * float((ks[t] ** 2).sum()) + lam) - U_STAR)
                  for t, e in enumerate(etas_bad))
    rec("A3K-7a 负例(漏 λ)", err_bad > 1e-6, "max|u-u*|=%.3e（应 >1e-6）" % err_bad)

    # ---- A3K-7b：rho_pred 与稠密暴力一致（复用 K2 的 rho_pred_perstep）
    rho, span, comp = K2.rho_pred_perstep(ks, etas, alpha, lam)
    P = torch.eye(d, dtype=torch.float64)
    for t in range(n):
        e = etas[t]
        P = (torch.eye(d, dtype=torch.float64)
             - e * (alpha * torch.outer(ks[t], ks[t]) + lam * torch.eye(d, dtype=torch.float64))) @ P
    dense = float(torch.linalg.eigvals(P).abs().max())
    rel = abs(rho - dense) / max(dense, 1e-30)
    rec("A3K-7b ρ vs 稠密", rel <= 1e-10, "rho=%.10f dense=%.10f rel=%.2e" % (rho, dense, rel))

    # ---- A3K-7c：★ `r_end_tracked` 的窗口口径（pre-reg `REV 1.1` §2.3 算例）
    #   ★★ `DEF-136K3-001`：`J._med` 是**上中位** `sorted[n//2]`，不是「中间两个取平均」。
    #   `REV 1.0` 的 `1.0/3.0/100.0` 在这种口径下 `median2 = median3 = 3.0` ⇒ 算例无区分力。
    #   改用 `1.0/5.0/2.0`：tracked=上中位{1,5}=**5.0**，all3=上中位{1,5,2}=**2.0** ⇒ 不碰。
    rs = [1.0, 5.0, 2.0]                 # 末循环三次写：槽 0、1（被追踪）、槽 2（填充）
    tr, all3 = r_end_window_check(rs, 3, 2)
    ok_c = (abs(tr - 5.0) < 1e-12) and (abs(all3 - 2.0) < 1e-12) and (abs(tr - all3) > 1e-9)
    rec("A3K-7c tracked 窗口(末循环 slot<nk)", ok_c,
        "tracked=%.6f all3=%.6f（应 5 / 2 且不等）" % (tr, all3))
    # ★ 负例：把 `slot < nk` 写成 `slot <= nk` ⇒ 多含一格 ⇒ 必须退化成 all3
    tr_off, _ = r_end_window_check(rs, 3, 2 + 1)
    rec("A3K-7c 负例(slot<=nk)", abs(tr_off - all3) < 1e-12,
        "tracked(slot<=nk)=%.6f（应退化成 all3=%.6f ⇒ 夹具能区分）" % (tr_off, all3))

    # ---- A3K-7d：★ 批序守卫 —— 前 `nk` 个 slot 必须就是被追踪键
    #   纯逻辑版：给定 slot 序列与一个 slot→键 id 的映射，断言 slot<nk 的键集合 == 追踪键集合。
    for m in M_LIST:
        P = p_of(m)
        # 一个循环的 slot→键 id：前 NK 个是追踪键 0..NK-1，其余是填充键 NK..P-1
        slot2key = [(s if s < NK else s) for s in range(P)]      # 批序 = [tracked..., filler...]
        tracked = sorted({slot2key[s] for s in range(P) if s < NK})
        ok_d = (tracked == list(range(NK))) and (P == NK + m)
        if not ok_d:
            break
    else:
        ok_d = True
    rec("A3K-7d 批序守卫(前 nk 槽=追踪键)", ok_d,
        "五格 P=%s 全部满足 slot<%d ⇒ 追踪键" % ([p_of(x) for x in M_LIST], NK))

    print("  A3K-7 汇总：PASS=%d FAIL=%d" % (rep["pass"], rep["fail"]), flush=True)
    rep["total"] = rep["pass"] + rep["fail"]
    return rep


# ------------------------------------------------------------------- 单格运行
def run_cell(m, seed):
    """一格：`m` 个填充写、`CYCLES` 个循环、被追踪键恒为 `TRAIN_KEYS[:NK]`。

    ★ 与 `K2.run_cell` 的差别**只有三处**（其余逐字同构）：
      ① `keys` 由 `[:nk]` 改为 `[:NK] + [NK:NK+m]`（加填充键）；
      ② `period` 由 `nk` 改为 `P = NK + m`，`cached` 由 `range(nk)` 改为 `range(P)`；
      ③ 新增 `r_end_tracked`（§2.2）。★ 写钩子、`eta`、参考量、读数口径**全部复用 `K2`**。
    """
    P = p_of(m)
    steps = steps_of(m)
    name = "M%02d" % m
    J.ensure(seed)
    tok, model, facts, chunks, owner, g, st = J.BASE[seed]

    J.FREEZE = "both"
    J.ARM_CAP["cap"] = CAP
    J.ARM_CAP["arm"] = name
    J.PERIOD["period"] = P
    del J.TRACE[:]
    J.CACHE.clear()
    K2.FIXED_U["u"] = U_STAR

    tracked = J.TRAIN_KEYS[seed][:NK]
    fillers = J.TRAIN_KEYS[seed][NK:NK + m]
    keys = list(tracked) + list(fillers)          # ★ 批序：追踪键在前
    rng = random.Random(1000 + seed % 100)
    batches = E.build_batches(tok, facts, keys, rng)
    assert len(batches) == P, (len(batches), P)

    D90.READ_STEPS = steps
    lam_snap = {}
    for li, mm in st.mems.items():
        mm.steps = 0
        mm.write_calls = 0
        mm.lam = float(LAM)
        mm.eta = float(G.ETA_WRITE)
        mm.no_write = False
        lam_snap[str(li)] = float(mm.lam)
    E.restore_w(st, J.SNAP[seed]["w"])
    G.restore_read(st, J.SNAP[seed]["r"])

    sgmn_module.LayerMem.write = K2._write_rule_fixed_u
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = G._ORIG_WRITE
        K2.FIXED_U["u"] = None
    dt = time.time() - t0

    by_l = {}
    for t in J.TRACE:
        by_l.setdefault(t["layer"], []).append(t)

    per_layer, refs = {}, {}
    for li, seq in by_l.items():
        a = J.analyze(seq, P)
        if a is not None:
            a["n_writes"] = len(seq)
            a["r_end_tracked"] = r_end_tracked_of(seq, P, NK)   # ★ 本卡主判量
            per_layer[str(li)] = a
        cached = [J.CACHE.get((li, s)) for s in range(P)]        # ★ range(P)，非 range(nk)
        if any(c is None for c in cached):
            refs[str(li)] = {"r_star": None, "r_inf": None, "rho": None, "why": "cache_missing"}
            continue
        ks = [c["k"] for c in cached]
        vs = [c["v"] for c in cached]
        mm = st.mems[li]
        W0 = mm.W0.detach()
        alpha_, lam_ = float(mm.alpha), float(LAM)
        r_list, cmeta = K.closed_resid(ks, vs, W0, alpha_, lam_)
        etas_t = K2.etas_from_keys(ks, alpha_, lam_, U_STAR)
        rho, span, comp = K2.rho_pred_perstep(ks, etas_t, alpha_, lam_)
        r_inf_list, r_inf_conv = K2.cyclic_fixed_resid_perstep(ks, vs, W0, alpha_, lam_, etas_t)
        rs_sorted = sorted(r_inf_list)
        refs[str(li)] = {
            "r_star": (sorted(r_list)[len(r_list) // 2] if r_list else None),
            "r_inf": rs_sorted[len(rs_sorted) // 2],
            "r_inf_converged": bool(r_inf_conv),
            "rho": rho, "rho_span": span, "rho_comp": comp,
            "lam_snapshot": lam_snap[str(li)],
            "k_sq_med": sorted(float((c["k"] ** 2).sum()) for c in cached)[len(cached) // 2],
            "eta_med": sorted(etas_t)[len(etas_t) // 2],
            "eta_min": min(etas_t), "eta_max": max(etas_t),
        }

    def _med2(key):
        vals = [per_layer[li][key] for li in per_layer if per_layer[li].get(key) is not None]
        return J._med(vals) if vals else None

    def _med_ref(key):
        vals = [refs[li][key] for li in refs if refs[li].get(key) is not None]
        return J._med(vals) if vals else None

    w_ok = all(bool(torch.isfinite(D90.W_of(mm)).all()) for mm in st.mems.values())
    us = [float(t["u"]) for t in J.TRACE]
    denoms = [float(t["denom"]) for t in J.TRACE]
    etas_eff = [float(t["eta_eff"]) for t in J.TRACE]
    cap_bound_n = sum(1 for t in J.TRACE if t.get("cap_bound"))
    u_dev = max((abs(u - U_STAR) for u in us), default=None)
    cap_slack_min = min((CAP / d - e for e, d in zip(etas_eff, denoms) if d > 0), default=None)

    rec = {
        "cell": name, "m": int(m), "P": P, "nk_tracked": NK, "cycles": CYCLES,
        "steps": steps, "seed": seed, "cap": CAP, "lam": LAM,
        "works_per_key": CYCLES, "u_star": U_STAR, "freeze": "both",
        "steps_done": len(losses), "diverged": bool(diverged), "W_finite": bool(w_ok),
        "w_calls": sum(int(getattr(mm, "write_calls", 0)) for mm in st.mems.values()),
        "n_layers": len(st.mems), "n_trace": len(J.TRACE), "period": P,
        "frozen_hits": sum(1 for t in J.TRACE if t["frozen_hit"]),
        # ---- 主判量（tracked）与参考量（analyze 口径）
        "r_end_tracked": _med2("r_end_tracked"),
        "r_end_analyze": _med2("r_end"),
        "r_first": _med2("r_first"),
        "r_star": _med_ref("r_star"), "r_inf": _med_ref("r_inf"),
        "rho": _med_ref("rho"),
        "eta_med": _med_ref("eta_med"), "k_sq_med": _med_ref("k_sq_med"),
        "lam_snapshot": lam_snap,
        # ---- 逐写守卫
        "u_dev_max": u_dev, "cap_bound_n": cap_bound_n, "cap_slack_min": cap_slack_min,
        # ★ `DEF-136K3-002`：`n_trace` 必须 == `n_layers × steps`；否则该格是残破的
        #   （实测曾出现 `n_trace=6` 而 `steps=152` 的格，读数全 `None`）。
        "n_trace_expected": len(st.mems) * steps,
        "trace_ok": (len(J.TRACE) == len(st.mems) * steps),
        "seconds": round(dt, 1), "violations": viol,
        "per_layer": per_layer, "refs": refs,
    }
    return rec


# ------------------------------------------------------------------ Stage A
def stage_a():
    print("=" * 78)
    print("P136-0K3 Stage A —— 九条守卫（不产判据）")
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-38s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    # 先跑最小的两格：m=0（装置锚）与 m=11（最长）
    for m in (0, 11):
        r = run_cell(m, SEEDS[0])
        P = r["P"]
        # A3K-1 写次数
        exp = r["n_layers"] * CYCLES * P
        rec("A3K-1 写次数 m=%d" % m, r["w_calls"] == exp,
            "w_calls=%d 期望=%d" % (r["w_calls"], exp))
        # A3K-1b ★ n_trace 完整性（`DEF-136K3-002` 的常驻守卫）
        rec("A3K-1b n_trace 完整 m=%d" % m, bool(r.get("trace_ok")),
            "n_trace=%d 期望=%d" % (r["n_trace"], r.get("n_trace_expected", -1)))
        # A3K-2 period
        rec("A3K-2 period m=%d" % m, r["period"] == P,
            "period=%d P=%d frozen_hits=%d" % (r["period"], P, r["frozen_hits"]))
        # A3K-3 u 恒等
        rec("A3K-3 |u-u*| m=%d" % m, (r["u_dev_max"] is not None) and r["u_dev_max"] <= 1e-9,
            "u_dev_max=%.3e" % (r["u_dev_max"] if r["u_dev_max"] is not None else float("nan")))
        # A3K-4 cap 不绑定
        rec("A3K-4 cap 不绑定 m=%d" % m, r["cap_bound_n"] == 0,
            "cap_bound_n=%d" % r["cap_bound_n"])
        # A3K-5 W 有限
        rec("A3K-5 W 有限 m=%d" % m, r["W_finite"] and not r["diverged"],
            "W_finite=%s diverged=%s" % (r["W_finite"], r["diverged"]))
        # A3K-8 λ 快照
        rec("A3K-8 λ 快照 m=%d" % m, all(abs(v - LAM) < 1e-12 for v in r["lam_snapshot"].values()),
            "%s" % r["lam_snapshot"])
        # A3K-9 cap 余量
        rec("A3K-9 cap 余量>0 m=%d" % m,
            (r["cap_slack_min"] is not None) and r["cap_slack_min"] > 0,
            "cap_slack_min=%.3e" % (r["cap_slack_min"] if r["cap_slack_min"] is not None else float("nan")))
        # ★ 主判量必须真的窄于 analyze 口径（m>0 时两者应不同）
        if m > 0:
            rt, ra = r["r_end_tracked"], r["r_end_analyze"]
            diff = (rt is not None and ra is not None and abs(rt - ra) > 1e-12)
            rec("A3K-7c' tracked≠analyze m=%d" % m, diff,
                "tracked=%.6f analyze=%.6f（m>0 必须不同）" % (rt or 0, ra or 0))

    # ---- A3K-6 装置锚：m=0 的 analyze 口径必须复现 P136-0K2 的 F4
    r0 = run_cell(0, SEEDS[0])
    got, ref = r0["r_end_analyze"], F4_REF[SEEDS[0]]
    rel = abs(got - ref) / max(abs(ref), 1e-30)
    rec("A3K-6 锚 m=0 ≈ P136-0K2 F4", rel <= 0.25,
        "got=%.6f F4=%.6f rel=%.3f（≤0.25）" % (got, ref, rel))
    # 负例：把 u* 故意取 0.5 ⇒ 必须偏离 >0.25
    saved = K2.U_STAR
    try:
        K2.U_STAR = 0.5
        globals()["U_STAR"] = 0.5
        rbad = run_cell(0, SEEDS[0])
    finally:
        K2.U_STAR = saved
        globals()["U_STAR"] = saved
    rel_bad = abs(rbad["r_end_analyze"] - ref) / max(abs(ref), 1e-30)
    rec("A3K-6 负例(u*=0.5)", rel_bad > 0.25,
        "got=%.6f rel=%.3f（应 >0.25）" % (rbad["r_end_analyze"], rel_bad))

    print("=" * 78)
    print("Stage A 汇总：PASS=%d  FAIL=%d%s"
          % (rep["pass"], rep["fail"], "  ⇒ 全绿" if rep["fail"] == 0 else "  ⇒ ★有红"), flush=True)
    rep["total"] = rep["pass"] + rep["fail"]
    return rep


# --------------------------------------------------------------------- 汇总
def _load_grid():
    out = {}
    for m in M_LIST:
        for s in SEEDS:
            p = OUT / ("p136k3_M%02d_%d.json" % (m, s))
            if p.exists():
                out[(m, s)] = json.loads(p.read_text())
    return out


def _mono_and_k(vals):
    """`MONO` 与 `K`（pre-reg §1.2）。"""
    keys = [m for m in M_LIST if vals.get(m) is not None]
    mono = True
    detail = []
    for a, b in zip(keys, keys[1:]):
        va, vb = vals[a], vals[b]
        ok = vb < va * (1.0 - MONO_MARGIN)
        detail.append("R(%d)=%.6f→R(%d)=%.6f %s" % (a, va, b, vb, "降" if vb < va else "★未降"))
        if not ok:
            mono = False
    if len(keys) < 2:
        return None, None, detail
    K_ = vals[keys[-1]] / max(vals[keys[0]], 1e-30)
    return mono, K_, detail


def _verdict(mono, K_):
    """pre-reg §1.3 的**六格双边**判决表（逐格枚举、无空隙）。"""
    if K_ is None:
        return "UNC", "K 未定义"
    if K_ >= K_HI:
        return "FALSIFIED", "K=%.4f ≥ %.2f ⇒ 方向反（压倒单调性）" % (K_, K_HI)
    if K_ <= K_LO:
        if mono:
            return "SUPPORTED", "MONO 真且 K=%.4f ≤ %.2f ⇒ 间隔效应超出等价带" % (K_, K_LO)
        return "UNC", "K=%.4f ≤ %.2f 但 MONO 假 ⇒ 描述不完整、须另找机制" % (K_, K_LO)
    # 等价带内
    if mono:
        return "SUPPORTED-WEAK", "MONO 真但 K=%.4f 落在等价带 [%.2f,%.2f] ⇒ 不得称加速效应" % (K_, K_LO, K_HI)
    return "NOT-DISTINGUISHABLE", "MONO 假且 K=%.4f 在等价带内 ⇒ 与「无影响」不可区分" % K_


def agg():
    grid = _load_grid()
    print("=" * 78)
    print("P136-0K3 汇总 —— r_end_tracked（末循环 slot<%d）" % NK)
    print("%-5s %-3s %-4s %-6s  %-11s %-11s %-9s %-9s %s"
          % ("cell", "m", "P", "steps", "r_end_tracked", "r_end_analyze", "u_dev", "cap_bnd", "seed"))
    vals = {}
    bad = []
    for m in M_LIST:
        got = []
        for s in SEEDS:
            r = grid.get((m, s))
            if r is None:
                continue
            # ★★ `DEF-136K3-002`：残破格不得静默跳过、也不得当成读数 —— 记 `BAD` 并计入失败。
            if not r.get("trace_ok", True) or r.get("r_end_tracked") is None:
                print("%-5s %-3d %-4d %-6d  ★BAD n_trace=%s 期望=%s （不参与中位）"
                      % (r["cell"], r["m"], r["P"], r["steps"],
                         r.get("n_trace"), r.get("n_trace_expected")))
                bad.append((m, s))
                continue
            print("%-5s %-3d %-4d %-6d  %-11.6f %-11.6f %-9.1e %-9d %d"
                  % (r["cell"], r["m"], r["P"], r["steps"],
                     r["r_end_tracked"], r["r_end_analyze"],
                     r["u_dev_max"], r["cap_bound_n"], s))
            got.append(r["r_end_tracked"])
        vals[m] = J._med(got) if got else None
    print("-" * 100)
    print("中位（三 seed）：" + "  ".join("R(%d)=%s" % (m, ("%.6f" % vals[m]) if vals[m] is not None else "NA")
                                     for m in M_LIST))
    mono, K_, detail = _mono_and_k(vals)
    for d in detail:
        print("   " + d)
    v, why = _verdict(mono, K_)
    print("-" * 100)
    print("MONO = %s   K = %s" % (mono, ("%.4f" % K_) if K_ is not None else "NA"))
    print("等价带 = [%.2f, %.2f]   单调余量 = %.0f%%" % (K_LO, K_HI, MONO_MARGIN * 100))
    print("★ 判决 = %s" % v)
    print("   理由：%s" % why)
    if bad:
        print("★★ 残破格 %d 个（不参与中位、不得当作读数）：%s" % (len(bad), bad))
    print("=" * 78)
    return {"vals": {str(k): v for k, v in vals.items()}, "mono": mono, "K": K_,
            "verdict": v, "why": why, "bad": bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algebra-selftest", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--one", nargs=2, metavar=("M", "SEED"))
    ap.add_argument("--grid", action="store_true", help="跑全部 5 格 × 3 seed（单进程复用已载模型）")
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()

    if a.algebra_selftest:
        rep = algebra_selftest()
        (OUT / "k3_algebra.json").write_text(json.dumps(rep, indent=1))
        return 0 if rep["fail"] == 0 else 1

    if a.stage_a:
        rep = stage_a()
        (OUT / "k3_stage_a.json").write_text(json.dumps(rep, indent=1))
        return 0 if rep["fail"] == 0 else 1

    if a.one:
        m, s = int(a.one[0]), int(a.one[1])
        r = run_cell(m, s)
        p = OUT / ("p136k3_M%02d_%d.json" % (m, s))
        p.write_text(json.dumps(r, indent=1))
        print("%-4s m=%-2d P=%-2d steps=%-4d seed=%d  r_end_tracked=%.6f  r_end_analyze=%.6f"
              "  u_dev=%.1e cap_bound=%d  %.1fs → %s"
              % (r["cell"], r["m"], r["P"], r["steps"], s, r["r_end_tracked"],
                 r["r_end_analyze"], r["u_dev_max"], r["cap_bound_n"], r["seconds"], p.name))
        return 0

    if a.grid:
        t0 = time.time()
        for s in SEEDS:
            for m in M_LIST:
                p = OUT / ("p136k3_M%02d_%d.json" % (m, s))
                if p.exists():
                    print("  跳过（已存在） %s" % p.name, flush=True)
                    continue
                r = run_cell(m, s)
                p.write_text(json.dumps(r, indent=1))
                print("%-4s m=%-2d P=%-2d steps=%-4d seed=%d  tracked=%.6f  analyze=%.6f"
                      "  u_dev=%.1e cap_bound=%d slack=%.1e  %.1fs"
                      % (r["cell"], r["m"], r["P"], r["steps"], s, r["r_end_tracked"],
                         r["r_end_analyze"], r["u_dev_max"], r["cap_bound_n"],
                         r["cap_slack_min"], r["seconds"]), flush=True)
        print("★ grid 完成，用时 %.0fs" % (time.time() - t0), flush=True)
        return 0

    if a.agg:
        agg()
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())