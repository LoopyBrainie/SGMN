"""`P136-0K2` —— **固定 `u`** 时，地板是否仍随 `n` 上升？

派生自 `dir136/probes/probe136k_floor.py`（`P136-0K`）：**装置构建、`analyze()` 读数、
冻结臂、种子、`closed_resid` 全部逐字沿用**（直接 `import` 上游，模型/数据/读数一行不改），
只改两件事（`P136-0K2-PREREG.md` §0/§2）：

  ① **独立变量**：不再扫 `λ`（`P136-0K` 已证 `λ` 与地板无关），改为**把 `u` 钉死**：
     `η_t := u* / (α‖k_t‖² + λ)` ⇒ `u_t = η_t(α‖k_t‖²+λ) ≡ u* = 0.1107` **恒定**，
     且 `u* < cap = 0.50` ⇒ **`cap` 永不绑定**（不是删掉 `cap`，是让它永不被选中）。
  ② **参考量改为逐写实到 `η`**：`r∞`/`ρ_pred` 用**逐步** `η_t`，不再用中位常数
     ⇒ 结构性避免 `DEF-136K-008`（旧版漏 `cap` 导致 `n≥4` 不收敛/低 5 个量级）。

★ 与上游的**唯一**代码差异：写钩子里 `eta_eff` 的来源（pre-reg §0 的 ①）；
  以及两个 `*_perstep` 参考函数（pre-reg §2.3 的 ②）。其余逐字同源。

用法：
    --algebra-selftest   `A2K-7`：pre-reg §3 的三条代数夹具（不建模型，秒级）
    --stage-a            `A2K-1..8` 八条守卫（短窗，不产判据）
    --one  <格> <seed>   单格 × 单 seed × 单进程（`DEF-136K-005`）
    --agg                纯算术判决（读 out/p136k2_*.json）
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
sys.path.insert(0, str(_here.parents[0] / "dir90"))

import probe136j_baseline as J                                     # noqa: E402
import probe136k_floor as K                                        # noqa: E402
import probe136g_ushape as G                                       # noqa: E402
import probe136e_norm as E                                         # noqa: E402
import R1_task90 as D90                                            # noqa: E402
import sgmn_module                                                 # noqa: E402

OUT = G.OUT
SEEDS = [20261028, 20261029, 20261030]
LAM = 0.05                      # `P136-0K` 已证 λ 与地板无关 ⇒ 本卡只用一值
U_STAR = 0.1107                 # `P136-0K` 的 `C1`(n=1) 实测 `u`（**不截断侧**）
CAP = 0.50                      # 与 `P136-0K` 同 cap；`u*=0.1107 < 0.5` ⇒ 永不绑定
POS_TOL = 0.25                  # 既有的等价带（`probe136k_floor.py:47` 同值）
Q_EQ = 1.25                     # pre-reg §1 三值判决的「≈1」上界（= 1+POS_TOL）
Q_FALSIFY = 2.0                 # pre-reg §1 的证伪阈值（沿用 V-K-3 的 2.0）

# `P136-0K` 的 `C1` 逐 seed 实测（`A2K-6` 装置完整性锚用；来自其 VERDICT §1.1）
C1_REF = {20261028: 0.010637, 20261029: 0.009241, 20261030: 0.007051}

# 三主格（`u` 恒定、`cap` 不绑定）+ 一锚格（自然 `u`、`cap` 绑定）
CELLS = [
    ("F1",  1,  LAM, 38,  True),      # 主格 + 装置完整性锚（n=1 时自然 u 恰为 u*）
    ("F4",  4,  LAM, 152, True),      # 主格（Q 的分母）
    ("F16", 16, LAM, 608, True),      # 主格（Q 的分子）
    ("A16", 16, LAM, 600, False),     # 装置锚（自然 u；不参与 Q）
]
MAIN = ("F1", "F4", "F16")

FIXED_U = {"u": None}           # None ⇒ 走上游自然语义（`min(eta, cap/denom)`）


# ---------------------------------------------------------------- 写钩子
def _write_rule_fixed_u(self, hs_in, drop_sg=False):
    """`J._write_rule_rec` 的**逐字同式**，**只改 `eta_eff` 的来源**。

    `FIXED_U["u"] is not None` ⇒ `eta_eff := u* / denom`（钉死 `u`，`cap` 永不触发）；
    否则逐字走上游的 `min(eta, cap/denom)`（`A16` 锚格用它复现上游量级）。
    ★ 冻结、`k`/`v` 构造、`u`/`r_abs`/`r_norm` 读数、更新式 —— 一行未改。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    agg = J._agg_of(getattr(self, "op", "mean"))
    k = (sgmn_module.sg(agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(agg(hf @ self.Pv), drop_sg)

    li = getattr(self, "_li", -1)
    slot = int(self.steps) % J.PERIOD["period"]
    hit = False
    if J.FREEZE != "none":
        key = (li, slot)
        got = J.CACHE.get(key)
        if got is None:
            J.CACHE[key] = {"k": k.detach().clone(), "v": v.detach().clone()}
        else:
            hit = True
            if J.FREEZE in ("both", "k"):
                k = got["k"]
            if J.FREEZE in ("both", "v"):
                v = got["v"]

    k_sq_pre = float((k ** 2).sum())
    denom = float(self.alpha) * k_sq_pre + float(self.lam)
    cap = J.ARM_CAP["cap"]

    # ★★★ 本卡唯一的实质改动：`u` 钉死时由 `u*` 反解 `eta`；否则逐字走上游。
    fixed = FIXED_U["u"]
    if fixed is not None and denom > 0 and math.isfinite(denom):
        eta_eff = float(fixed) / denom
        cap_bound = bool(eta_eff >= float(cap) / denom) if cap is not None else False
    else:
        eta_eff = float(self.eta)
        if cap is not None and denom > 0 and math.isfinite(denom):
            eta_eff = min(float(self.eta), float(cap) / denom)
        cap_bound = bool(cap is not None and eta_eff >= float(cap) / denom - 1e-18)

    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    resid = W @ k - v
    r_abs = float(resid.norm())
    v_norm = float(v.norm())
    r_norm = r_abs / max(v_norm, 1e-30)
    u = eta_eff * denom

    J.TRACE.append({"layer": li, "slot": slot, "no_write": bool(self.no_write),
                    "k": k.detach().clone(),
                    "v": v.detach().clone(), "u": u, "denom": denom,
                    "eta_eff": eta_eff, "r_abs": r_abs, "v_norm": v_norm,
                    "r_norm": r_norm, "frozen_hit": hit, "cap_bound": cap_bound})

    G_ = self.alpha * torch.outer(resid, k) + self.lam * (W - self.W0)
    self.write_calls += 1
    self.last_k_sq = k_sq_pre
    with torch.no_grad():
        if self.use_factorized:
            self.U.copy_(self.U - eta_eff * (G_ @ self.V))
            self.V.copy_(self.V - eta_eff * (G_.T @ self.U))
        else:
            self.Wfull = (self.Wfull - eta_eff * G_).detach().requires_grad_(True)
    self.steps += 1


# ------------------------------------------------- 逐写实到 η 的两个参考量
def cyclic_fixed_resid_perstep(ks, vs, W0, alpha, lam, etas, cycles=4000, tol=1e-13):
    """`r∞`：**逐写实到 `η`** 的循环写定点残差。

    与 `K.cyclic_fixed_resid` **逐字同式**，只把常数 `eta` 换成 `etas[t]`：
        `a_j' = (1−η_tλ)·a_j − η_t·α·M[t,j]·a_t − η_tλ·b_j`
    ⇒ 不再假设「所有写的 `η` 相同」（`DEF-136K-008` 的病根）。
    """
    n = len(ks)
    Kd = torch.stack(ks, 1).double()
    M = Kd.T @ Kd
    Vd = torch.stack(vs, 1).double()
    W0d = W0.double()
    b = Vd - W0d @ Kd
    a = W0d @ Kd - Vd
    prev = None
    conv = False
    for _ in range(cycles):
        for t in range(n):
            e = float(etas[t])
            a = (1.0 - e * lam) * a - e * alpha * torch.outer(a[:, t], M[t, :]) \
                - e * lam * b
        cur = float(a.norm())
        if prev is not None and abs(prev - cur) <= tol * max(cur, 1e-30):
            conv = True
            break
        prev = cur
    out = [float(a[:, j].norm() / max(float(Vd[:, j].norm()), 1e-30)) for j in range(n)]
    return out, conv


def rho_pred_perstep(ks, etas, alpha, lam):
    """一次完整循环的联合收缩谱半径，**逐写实到 `η`**（`K.rho_pred` 的同式推广）。"""
    n = len(ks)
    Kt = torch.stack(ks, dim=1)
    M = Kt.T @ Kt
    I = torch.eye(n, dtype=Kt.dtype, device=Kt.device)
    P = I.clone()
    comp = 1.0
    for t in range(n):
        e = float(etas[t])
        Gt = (1.0 - e * lam) * I - e * alpha * torch.outer(I[t], M[t, :])
        P = Gt @ P
        comp *= (1.0 - e * lam)
    span = float(torch.linalg.eigvals(P).abs().max())
    return max(span, abs(comp)), span, comp


def etas_from_keys(ks, alpha, lam, u):
    """`η_t := u / (α‖k_t‖² + λ)` —— pre-reg §0 的闭式。"""
    return [float(u) / (float(alpha) * float((k ** 2).sum()) + float(lam)) for k in ks]


# ------------------------------------------------------------------ 代数夹具
def algebra_selftest():
    """`A2K-7`：pre-reg §3 的三条夹具，每条都**必须能失败**。"""
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-30s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    torch.manual_seed(20261206)
    n, d, alpha, lam = 3, 8, 1.0, 0.37
    ks = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    vs = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    W0 = torch.randn(d, d, dtype=torch.float64) * 0.1

    # ① 恒等式 u_t = η_t(α‖k_t‖²+λ) ≡ u*；负例：把 denominator 漏掉 λ 必须不成立
    etas = etas_from_keys(ks, alpha, lam, U_STAR)
    us = [etas[t] * (alpha * float((ks[t] ** 2).sum()) + lam) for t in range(n)]
    err = max(abs(u - U_STAR) for u in us)
    rec("A2K-7a u 恒等", err <= 1e-12, "max|u-u*|=%.3e" % err)
    etas_bad = [U_STAR / (alpha * float((ks[t] ** 2).sum())) for t in range(n)]
    us_bad = [etas_bad[t] * (alpha * float((ks[t] ** 2).sum()) + lam) for t in range(n)]
    err_bad = max(abs(u - U_STAR) for u in us_bad)
    rec("A2K-7a 负例(漏 λ)", err_bad > 1e-6, "max|u-u*|=%.3e（应 >1e-6）" % err_bad)

    # ② ρ_pred 对照**稠密暴力**：直接连乘 d×d 因子
    rho, span, comp = rho_pred_perstep(ks, etas, alpha, lam)
    Kt = torch.stack(ks, dim=1)
    P = torch.eye(d, dtype=torch.float64)
    for t in range(n):
        e = etas[t]
        P = (torch.eye(d, dtype=torch.float64)
             - e * (alpha * torch.outer(ks[t], ks[t]) + lam * torch.eye(d, dtype=torch.float64))) @ P
    dense = float(torch.linalg.eigvals(P).abs().max())
    rel = abs(rho - dense) / max(dense, 1e-30)
    rec("A2K-7b ρ vs 稠密", rel <= 1e-10, "rho=%.10f dense=%.10f rel=%.2e" % (rho, dense, rel))
    # 负例：把逐写 η 全换成**第一写的 η**（即漏掉 per-step）⇒ 与稠密暴力必须不同
    rho_flat = rho_pred_perstep(ks, [etas[0]] * n, alpha, lam)[0]
    P2 = torch.eye(d, dtype=torch.float64)
    for t in range(n):
        e = etas[0]
        P2 = (torch.eye(d, dtype=torch.float64)
              - e * (alpha * torch.outer(ks[t], ks[t]) + lam * torch.eye(d, dtype=torch.float64))) @ P2
    dense2 = float(torch.linalg.eigvals(P2).abs().max())
    rec("A2K-7b 负例(常数 η)", abs(rho_flat - dense2) / max(dense2, 1e-30) <= 1e-10
        and abs(rho_flat - dense) / max(dense, 1e-30) > 1e-6,
        "常数η 与稠密一致但≠逐写值 ⇒ 夹具能区分")

    # ③ r∞ 对照**直迭代**（退化情形：所有 k 相同 ⇒ 逐写 η 也相同，可独立核对）
    # ★ `DEF-136K2-001`：本夹具初版**每轮只写一键**，而被测函数**每循环写满 `n` 键**
    #   ⇒ 两者不是同一个映射（实测 `9.246e-01` vs `1.108e-01`，差 8×）。
    #   修正：直迭代也必须**每循环写满 `n` 键**，才与 `cyclic_fixed_resid_perstep` 同构。
    # ★ `DEF-136K2-002`：本夹具第二版把 `k` 做成相同、**却把 `v` 留成三个不同向量**，
    #   而直迭代一律用 `vs[0]` ⇒ **两者不是同一个系统**（不是同一个映射的退化实例）。
    #   ⇒ 退化实例必须把 **`k` 与 `v` 都** 折叠成同一个值。
    kk = ks[0].clone()
    vv = vs[0].clone()
    ksame = [kk.clone() for _ in range(n)]
    vsame = [vv.clone() for _ in range(n)]
    etas_same = etas_from_keys(ksame, alpha, lam, U_STAR)
    r_list, conv = cyclic_fixed_resid_perstep(ksame, vsame, W0, alpha, lam, etas_same)
    W = W0.clone()
    for _ in range(6000):
        for t in range(n):                      # ★ 每循环写满 n 键（与受测函数同构）
            e = etas_same[t]
            resid = W @ kk - vv
            W = W - e * (alpha * torch.outer(resid, kk) + lam * (W - W0))
    resid = W @ kk - vv
    direct = float(resid.norm() / max(float(vv.norm()), 1e-30))
    rel3 = abs(r_list[0] - direct) / max(direct, 1e-30)
    rec("A2K-7c r∞ vs 直迭代", rel3 <= 1e-6 and conv,
        "r∞=%.3e direct=%.3e rel=%.2e conv=%s" % (r_list[0], direct, rel3, conv))

    print("\n  A2K-7 汇总：PASS=%d FAIL=%d" % (rep["pass"], rep["fail"]))
    return rep


# ------------------------------------------------------------------ 单格
def run_cell(cell_name, n_keys, lam, steps, seed, use_fixed_u=True):
    name, nk, lm, stp = cell_name, n_keys, lam, steps
    J.ensure(seed)
    tok, model, facts, chunks, owner, g, st = J.BASE[seed]

    J.FREEZE = "both"
    J.ARM_CAP["cap"] = CAP
    J.ARM_CAP["arm"] = name
    J.PERIOD["period"] = nk
    del J.TRACE[:]
    J.CACHE.clear()
    FIXED_U["u"] = U_STAR if use_fixed_u else None

    keys = J.TRAIN_KEYS[seed][:nk]
    rng = random.Random(1000 + seed % 100)
    batches = E.build_batches(tok, facts, keys, rng)
    assert len(batches) == nk, (len(batches), nk)

    D90.READ_STEPS = stp
    lam_snap = {}
    for li, m in st.mems.items():
        m.steps = 0
        m.write_calls = 0
        m.lam = float(lm)
        m.eta = float(G.ETA_WRITE)
        m.no_write = False
        lam_snap[str(li)] = float(m.lam)
    E.restore_w(st, J.SNAP[seed]["w"])
    G.restore_read(st, J.SNAP[seed]["r"])

    sgmn_module.LayerMem.write = _write_rule_fixed_u
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = G._ORIG_WRITE
        FIXED_U["u"] = None
    dt = time.time() - t0

    by_l = {}
    for t in J.TRACE:
        by_l.setdefault(t["layer"], []).append(t)

    per_layer, refs = {}, {}
    for li, seq in by_l.items():
        a = J.analyze(seq, nk)
        if a is not None:
            a["n_writes"] = len(seq)
            per_layer[str(li)] = a
        cached = [J.CACHE.get((li, s)) for s in range(nk)]
        if any(c is None for c in cached):
            refs[str(li)] = {"r_star": None, "r_inf": None, "rho": None, "why": "cache_missing"}
            continue
        ks = [c["k"] for c in cached]
        vs = [c["v"] for c in cached]
        m = st.mems[li]
        W0 = m.W0.detach()
        alpha_, lam_ = float(m.alpha), float(lm)
        r_list, cmeta = K.closed_resid(ks, vs, W0, alpha_, lam_)
        if r_list is None:
            refs[str(li)] = {"r_star": None, "r_inf": None, "rho": None,
                             "why": cmeta.get("reason")}
            continue
        r_list = sorted(r_list)
        r_star = r_list[len(r_list) // 2]
        # ★ 逐写实到 η（pre-reg §2.3）
        etas_t = etas_from_keys(ks, alpha_, lam_, U_STAR) if use_fixed_u \
            else [float(t["eta_eff"]) for t in seq[:nk]]
        rho, span, comp = rho_pred_perstep(ks, etas_t, alpha_, lam_)
        r_inf_list, r_inf_conv = cyclic_fixed_resid_perstep(ks, vs, W0, alpha_, lam_, etas_t)
        r_inf_sorted = sorted(r_inf_list)
        refs[str(li)] = {"r_star": r_star, "r_star_zero_branch": bool(cmeta["zero_branch"]),
                         "r_inf": r_inf_sorted[len(r_inf_sorted) // 2],
                         "r_inf_converged": bool(r_inf_conv),
                         "rho": rho, "rho_span": span, "rho_comp": comp,
                         "cond_M": cmeta.get("cond"), "r_star_path": cmeta.get("path"),
                         "lam_snapshot": lam_snap[str(li)],
                         "k_sq_med": sorted(float((c["k"] ** 2).sum()) for c in cached)[len(cached) // 2],
                         "eta_med": sorted(etas_t)[len(etas_t) // 2],
                         "eta_min": min(etas_t), "eta_max": max(etas_t)}

    def _med2(key):
        vals = [per_layer[li][key] for li in per_layer if per_layer[li].get(key) is not None]
        return J._med(vals) if vals else None

    def _med_ref(key):
        vals = [refs[li][key] for li in refs if refs[li].get(key) is not None]
        return J._med(vals) if vals else None

    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    nw_true = sum(1 for t in J.TRACE if t["no_write"])
    # ★ Stage A 的逐写证据（pre-reg §4）
    us = [float(t["u"]) for t in J.TRACE]
    denoms = [float(t["denom"]) for t in J.TRACE]
    etas_eff = [float(t["eta_eff"]) for t in J.TRACE]
    cap_bound_n = sum(1 for t in J.TRACE if t.get("cap_bound"))
    u_dev = max((abs(u - U_STAR) for u in us), default=None) if use_fixed_u else None
    cap_slack_min = min((CAP / d - e for e, d in zip(etas_eff, denoms) if d > 0), default=None)
    rec = {
        "cell": name, "n_keys": nk, "lam": lm, "steps": stp, "seed": seed,
        "cap": CAP, "freeze": "both", "fixed_u": bool(use_fixed_u),
        "u_star": U_STAR if use_fixed_u else None,
        "writes_per_key": (stp / nk) if nk else None,
        "steps_done": len(losses), "diverged": bool(diverged), "W_finite": bool(w_ok),
        "w_calls": sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values()),
        "n_layers": len(st.mems), "n_trace": len(J.TRACE), "period": nk,
        "frozen_hits": sum(1 for t in J.TRACE if t["frozen_hit"]),
        "nw_true": nw_true, "nw_frac": (nw_true / len(J.TRACE) if J.TRACE else None),
        "r_first": _med2("r_first"), "r_end": _med2("r_end"),
        "r_abs_first": _med2("r_abs_first"), "r_abs_end": _med2("r_abs_end"),
        "vnorm_ratio": _med2("vnorm_ratio"), "u_med": _med2("u_med"),
        "k_slot_reldiff": _med2("k_slot_reldiff"),
        "v_slot_reldiff": _med2("v_slot_reldiff"),
        "r_star": _med_ref("r_star"), "r_inf": _med_ref("r_inf"),
        "r_inf_converged": all(bool(refs[li].get("r_inf_converged")) for li in refs),
        "rho": _med_ref("rho"), "rho_span": _med_ref("rho_span"), "rho_comp": _med_ref("rho_comp"),
        "eta_med": _med_ref("eta_med"), "k_sq_med": _med_ref("k_sq_med"),
        "lam_snapshot": lam_snap,
        # Stage A 的逐写证据
        "u_dev_max": u_dev, "cap_bound_n": cap_bound_n, "cap_slack_min": cap_slack_min,
        "seconds": round(dt, 1), "violations": viol,
        "per_layer": per_layer, "refs": refs,
    }
    return rec


# ------------------------------------------------------------------ Stage A
def stage_a():
    print("=" * 78)
    print("P136-0K2 Stage A —— 八条守卫（不产判据）")
    print("=" * 78)
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-32s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    print("\n[1] 代数夹具（pre-reg §3 = A2K-7）")
    alg = algebra_selftest()
    rep["pass"] += alg["pass"]; rep["fail"] += alg["fail"]
    rep["checks"].extend(alg["checks"])

    print("\n[2] 装置守卫（短窗：每键 3 次写）")
    seed = SEEDS[0]
    for cell, nk, _lam, _stp, fixed in CELLS:
        short = 3 * nk
        try:
            r = run_cell("SA_" + cell, nk, LAM, short, seed, use_fixed_u=fixed)
        except Exception as exc:                        # noqa: BLE001
            rec("可运行 " + cell, False, repr(exc)[:150])
            continue
        tag = cell
        # A2K-1 写次数守恒
        rec("A2K-1 写次数 " + tag, r["w_calls"] == r["steps_done"] * r["n_layers"],
            "w_calls=%d steps=%d layers=%d" % (r["w_calls"], r["steps_done"], r["n_layers"]))
        # A2K-2 period == n_keys
        rec("A2K-2 period " + tag, r["period"] == nk and r["frozen_hits"] > 0,
            "period=%d hits=%d" % (r["period"], r["frozen_hits"]))
        # A2K-5 有限
        rec("A2K-5 W 有限 " + tag, r["W_finite"] and not r["diverged"]
            and r["r_end"] is not None and math.isfinite(r["r_end"]),
            "W_finite=%s diverged=%s r_end=%s"
            % (r["W_finite"], r["diverged"],
               ("%.4g" % r["r_end"]) if r["r_end"] is not None else "None"))
        # A2K-8 λ 快照
        rec("A2K-8 λ 快照 " + tag,
            all(abs(v - LAM) <= 1e-12 for v in r["lam_snapshot"].values()),
            str(r["lam_snapshot"]))
        if fixed:
            # ★★ A2K-3 u 逐写钉死 —— 本卡的修复本身
            rec("A2K-3 u≡u* " + tag,
                r["u_dev_max"] is not None and r["u_dev_max"] <= 1e-9,
                "max|u-u*|=%.3e" % (r["u_dev_max"] if r["u_dev_max"] is not None else float("nan")))
            # ★★ A2K-4 cap 从未绑定
            rec("A2K-4 cap 不绑定 " + tag,
                r["cap_bound_n"] == 0 and (r["cap_slack_min"] or 0) > 0,
                "cap_bound_n=%d slack_min=%.3e" % (r["cap_bound_n"], r["cap_slack_min"] or float("nan")))
        else:
            # 锚格：cap 应当**确实绑定**（正例，证明该守卫能区分）
            rec("A2K-4' 锚格 cap 绑定 " + tag, r["cap_bound_n"] > 0,
                "cap_bound_n=%d（应 >0）" % r["cap_bound_n"])

    print("\n[3] A2K-6 装置完整性锚：F1 必须复现 P136-0K 的 C1")
    try:
        r1 = run_cell("SA_F1full", 1, LAM, 38, seed, use_fixed_u=True)
        ref = C1_REF[seed]
        got = r1["r_end"]
        rel = abs(got - ref) / max(ref, 1e-30) if got is not None else float("inf")
        rec("A2K-6 F1≈C1", rel <= POS_TOL,
            "F1=%.6g C1=%.6g rel=%.3f (≤%.2f)" % (got, ref, rel, POS_TOL))
        # 负例：把 u* 故意取错（0.5）⇒ F1 必须偏离 C1（证明该守卫能失败）
        global U_STAR
        _keep = U_STAR
        U_STAR = 0.5
        try:
            rbad = run_cell("SA_F1bad", 1, LAM, 38, seed, use_fixed_u=True)
            relbad = abs(rbad["r_end"] - ref) / max(ref, 1e-30)
            rec("A2K-6 负例(u*=0.5)", relbad > POS_TOL,
                "r_end=%.6g rel=%.2f（应 >%.2f）" % (rbad["r_end"], relbad, POS_TOL))
        finally:
            U_STAR = _keep
    except Exception as exc:                            # noqa: BLE001
        rec("A2K-6 F1≈C1", False, repr(exc)[:150])

    print("\n" + "=" * 78)
    print("Stage A 汇总：PASS=%d  FAIL=%d  ⇒ %s"
          % (rep["pass"], rep["fail"], "全绿" if rep["fail"] == 0 else "★有红，禁止正式轮"))
    print("=" * 78)
    return rep


# ------------------------------------------------------------------ 汇总判决
def agg():
    files = sorted(OUT.glob("p136k2_*.json"))
    if not files:
        print("没有 p136k2_*.json")
        return
    cells = {}
    for f in files:
        d = json.loads(f.read_text())
        if d.get("cell", "").startswith("SA_"):
            continue
        cells.setdefault(d["cell"], {})[d["seed"]] = d

    print("=" * 92)
    print("P136-0K2 汇总 —— 固定 u=%.4f，cap=%.2f（不绑定）" % (U_STAR, CAP))
    print("=" * 92)
    print("%-5s %-3s %-10s %-10s %-10s %-10s %-10s"
          % ("格", "n", "r_end", "r_first", "r∞", "ρ_pred", "u_med"))
    rows = {}
    for cell in sorted(cells):
        per = cells[cell]
        rows[cell] = {s: per[s]["r_end"] for s in per}
        for s in sorted(per):
            d = per[s]
            print("%-5s %-3d %-10.6g %-10.6g %-10.4g %-10.6g %-10.6g  seed=%d"
                  % (cell, d["n_keys"], d["r_end"], d["r_first"],
                     d["r_inf"] if d["r_inf"] is not None else float("nan"),
                     d["rho"] if d["rho"] is not None else float("nan"),
                     d["u_med"], s))

    # ---- Q = median r_end(F16) / median r_end(F4)
    if "F4" in rows and "F16" in rows:
        import statistics
        m4 = statistics.median(rows["F4"].values())
        m16 = statistics.median(rows["F16"].values())
        Q = m16 / m4 if m4 else float("inf")
        print("\n" + "-" * 92)
        print("主判据量 Q = median r_end(F16)/median r_end(F4)")
        print("  median F4 = %.6g   median F16 = %.6g   Q = %.4f" % (m4, m16, Q))
        if Q <= Q_EQ:
            verdict = "CAP-COLLAPSE 成立（Q ≤ %.2f ⇒ n 不再是主导）" % Q_EQ
        elif Q >= Q_FALSIFY:
            verdict = "CAP-COLLAPSE 证伪（Q ≥ %.2f ⇒ 存在独立于 cap 的 n 效应）" % Q_FALSIFY
        else:
            verdict = "UNC（%.2f < Q < %.2f）" % (Q_EQ, Q_FALSIFY)
        print("  ⇒ %s" % verdict)
        # 逐 seed 比值（防中位吞掉反号）
        common = sorted(set(rows["F4"]) & set(rows["F16"]))
        if common:
            print("  逐 seed 比值：" + "  ".join(
                "%d:%.4f" % (s, rows["F16"][s] / rows["F4"][s]) for s in common
                if rows["F4"][s]))
    else:
        print("\n★ F4/F16 不全，无法算 Q")

    # ---- S4/S5 机制描述（不参与主判）
    print("\n" + "-" * 92)
    print("次要（机制描述，不参与主判）：S4 r_end/r∞ 解释力 · S5 ρ_pred 解释力")
    for cell in sorted(cells):
        for s in sorted(cells[cell]):
            d = cells[cell][s]
            if d["r_inf"] is None or not d["r_inf_converged"]:
                print("  %-5s seed=%d  S4: r∞ 未收敛 ⇒ UNC" % (cell, s))
                continue
            ratio = d["r_end"] / d["r_inf"] if d["r_inf"] else float("inf")
            s4 = "绿" if (1 / 10) <= ratio <= 10 else "红"
            nw = d["writes_per_key"] or 1
            obs = abs(math.log(d["r_end"] / d["r_first"])) / nw if d["r_first"] else float("nan")
            if not d["rho"] or d["rho"] <= 0:
                s5 = "UNC(ρ≤0)"
            else:
                lnr = math.log(d["rho"])
                ra_ok = abs(obs - lnr) <= 0.30 * abs(lnr)
                rb_ok = abs(obs - lnr / d["n_keys"]) <= 0.30 * abs(lnr / d["n_keys"])
                s5 = "绿" if (ra_ok and rb_ok) else ("UNC(两读法不一致)" if ra_ok != rb_ok else "红")
            print("  %-5s seed=%d  S4 %s (r_end/r∞=%.4g)   S5 %s (obs=%.4g ρ=%.6g)"
                  % (cell, s, s4, ratio, s5, obs, d["rho"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algebra-selftest", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--one", nargs=2, metavar=("CELL", "SEED"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()

    if a.algebra_selftest:
        r = algebra_selftest()
        sys.exit(0 if r["fail"] == 0 else 1)
    if a.stage_a:
        r = stage_a()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stage_a_p136k2.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        sys.exit(0 if r["fail"] == 0 else 1)
    if a.agg:
        agg(); return
    if a.one:
        cell, seed = a.one[0], int(a.one[1])
        spec = [c for c in CELLS if c[0] == cell]
        if not spec:
            print("未知格 %s；可选 %s" % (cell, [c[0] for c in CELLS])); sys.exit(2)
        name, nk, lam, stp, fixed = spec[0]
        r = run_cell(name, nk, lam, stp, seed, use_fixed_u=fixed)
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / ("p136k2_%s_%d.json" % (name, seed))
        p.write_text(json.dumps(r, indent=1, ensure_ascii=False))
        print("%-5s n=%-3d seed=%d  r_end=%.6g r∞=%.4g ρ=%.6g u_med=%.4g  %.1fs → %s"
              % (name, nk, seed, r["r_end"],
                 r["r_inf"] if r["r_inf"] is not None else float("nan"),
                 r["rho"] if r["rho"] is not None else float("nan"),
                 r["u_med"], r["seconds"], p.name), flush=True)
        return
    if a.all:
        for name, nk, lam, stp, fixed in CELLS:
            for sd in SEEDS:
                r = run_cell(name, nk, lam, stp, sd, use_fixed_u=fixed)
                OUT.mkdir(parents=True, exist_ok=True)
                p = OUT / ("p136k2_%s_%d.json" % (name, sd))
                p.write_text(json.dumps(r, indent=1, ensure_ascii=False))
                print("%-5s n=%-3d seed=%d  r_end=%.6g  %.1fs"
                      % (name, nk, sd, r["r_end"], r["seconds"]), flush=True)
        return
    ap.print_help()


if __name__ == "__main__":
    main()