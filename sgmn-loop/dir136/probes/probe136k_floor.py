"""`P136-0K` —— `≈0.10` 的地板由什么设定：`(a)` `16` 目标干涉/容量 vs `(b)` `λ` 正则驻点。

派生自 `dir136/probes/probe136j_baseline.py`（`P136-0J`）：**装置构建、写钩子、`analyze` 读数
逐字沿用**（直接 `import probe136j_baseline as J`，钩子/读数一行不改），只改两件事：
  ① **独立变量**：`n_keys × λ` 两轴（`P136-0K-PREREG.md` §4 + `REV 1.1` §2 的六格）；
  ② **新增两个参考量**（不碰 `r` 的定义）：
     `r*`      = 该格**闭式驻点**的相对残差（`W* = (αΣvkᵀ+λW0)(αΣkkᵀ+λI)⁻¹`）；
     `ρ_pred`  = 一次完整循环的**联合收缩谱半径**（`Π_t (I−η(αk_tk_tᵀ+λI))`）。

用法：
    --algebra-selftest   `A136K-5`/`A136K-7` 的代数夹具（不建模型，秒级）
    --stage-a            `A136K-1..9` 九条守卫（短窗，不产判据）
    --all                六格 × 三 seed 全跑
    --agg                纯算术判据（读 out/*.json）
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
import probe136g_ushape as G                                       # noqa: E402
import probe136e_norm as E                                         # noqa: E402
import R1_task90 as D90                                            # noqa: E402
import sgmn_module                                                 # noqa: E402

OUT = G.OUT
CAP = 0.50                      # `REV 1.1` §2：该档不绑定 ⇒ 更新退化为纯写规则
SEEDS = [20261028, 20261029, 20261030]
LAMS = (0.05, 0.01, 0.0)
POS_TOL = 0.25                  # `A16` 锚格与 `P136-0J` 的一致性带（`REV 1.1` §2）
REF_J = 0.137368                # `P136-0J` seed 20261028 `G050|both` 的 `r_end^S`

# `REV 1.1` §2：主判五格「每键写 38 次」；`A16` 锚格 `600` 步（与上游同口径）
# `REV 1.3` §1（`DEF-136K-006`）：`cap=0.50` 在 `n>=4` 精确绑定 ⇒ 必须补一组
# **`cap` 不绑定**的同 `n` 格，才能把「交织数」与「`cap` 截断」分开。
CAP_FREE = 1e6                  # 实际等于不截断（`u<=1` 恒成立）
CELLS = [
    ("C1",   1,  0.05, 38,  True,  CAP),
    ("C4",   4,  0.05, 152, True,  CAP),
    ("C16",  16, 0.05, 608, True,  CAP),
    ("L01",  16, 0.01, 608, True,  CAP),
    ("L00",  16, 0.0,  608, True,  CAP),
    ("U4",   4,  0.05, 152, False, CAP_FREE),
    ("U16",  16, 0.05, 608, False, CAP_FREE),
    ("A16",  16, 0.05, 600, False, CAP),
]


# ------------------------------------------------------------------ 闭式驻点
def closed_resid(ks, vs, W0, alpha, lam):
    """`r*`：`Σ` 梯度驻点（`REV 1.2` 起**只作对照列**，不参与判决）。

    ★ `DEF-136K-003`（`REV 1.2` §1）：`W*` 是**批梯度**不动点，`λ>0` 且 `n>1` 时
      **不是**循环写的定点 ⇒ 用 `r∞` 判据。本函数保留以作对照。

    返回 `(r_list, meta)`；不可计算时 `r_list=None` 且 `meta["reason"]` 说明原因
    （★ 不允许静默把 `UNC` 当 0，也不允许让一格算不出来就炸掉整轮）。
    """
    n = len(ks)
    Kd = torch.stack(ks, dim=1).double()                # (d,n) 全程 float64
    Vd = torch.stack(vs, dim=1).double()
    W0d = W0.double()
    if not (torch.isfinite(Kd).all() and torch.isfinite(Vd).all()):
        return None, {"reason": "non_finite_kv", "zero_branch": False, "cond": None}
    if lam == 0.0:
        return [0.0] * n, {"reason": None, "zero_branch": True, "cond": None}
    dev = Kd.device
    M = Kd.T @ Kd                                       # (n,n)
    A = lam * torch.eye(n, dtype=torch.float64, device=dev) + alpha * M
    cond = float(torch.linalg.cond(A)) if n > 1 else 1.0
    W0K = W0d @ Kd
    path = "inv"
    try:
        Minv = torch.linalg.inv(A)
    except Exception:                                   # noqa: BLE001
        Minv = torch.linalg.pinv(A)
        path = "pinv"
    out = []
    for j in range(n):
        e = torch.zeros(n, 1, dtype=torch.float64, device=dev)
        e[j, 0] = 1.0
        Me = M @ e
        left = alpha * (Vd @ Me) + lam * (W0d @ Kd[:, j:j + 1])
        right = (alpha * (Vd @ M) + lam * W0K) @ (Minv @ (alpha * Me))
        Wk = (left - right) / lam
        out.append(float((Wk.squeeze(1) - Vd[:, j]).norm() / max(float(Vd[:, j].norm()), 1e-30)))
    return out, {"reason": None, "zero_branch": False, "cond": cond, "path": path}


def cyclic_fixed_resid(ks, vs, W0, alpha, lam, eta, cycles=4000, tol=1e-13):
    """`r∞`：**循环写**的定点残差（`REV 1.2` §2 的新参考量）。

    把 `a_j := W k_j − v_j`、`b_j := v_j − W0 k_j` 代入一次 per-key 更新，得**封闭**仿射迭代
        `a_j' = (1−ηλ)·a_j − η·α·M[t,j]·a_t − ηλ·b_j`      `M = KᵀK`
    只在 `{a_j}`（`n` 个 `d` 维向量）上闭合 ⇒ 不碰 `d×d`。

    ★ `DEF-136K-002`：`Σ` 驻点 `W*` **不是**本迭代的不动点（装置一次只写一个键），
      故 `r*` 不是可达对象；`r∞` 才是。返回 `(每键相对残差列表, 是否收敛)`。
    """
    n = len(ks)
    Kd = torch.stack(ks, 1).double()
    M = Kd.T @ Kd                                                     # (n,n)
    Vd = torch.stack(vs, 1).double()
    W0d = W0.double()
    b = Vd - W0d @ Kd                                                 # (d,n)
    a = W0d @ Kd - Vd                                                 # W=W0 时 a_j = W0k_j − v_j
    prev = None
    conv = False
    for _ in range(cycles):
        for t in range(n):
            a = (1.0 - eta * lam) * a - eta * alpha * torch.outer(a[:, t], M[t, :]) \
                - eta * lam * b
        cur = float(a.norm())
        if prev is not None and abs(prev - cur) <= tol * max(cur, 1e-30):
            conv = True
            break
        prev = cur
    out = [float(a[:, j].norm() / max(float(Vd[:, j].norm()), 1e-30)) for j in range(n)]
    return out, conv


def rho_pred(ks, eta, alpha, lam):
    """一次完整循环的联合收缩谱半径（§3.2）。

    在 `span{k}` 上：`c' = (1−ηλ)c − ηα e_t (M c)_t`，`M = KᵀK` ⇒ 逐因子 `n×n`；
    在正交补上：逐因子标量 `(1−ηλ)`（循环后 `(1−ηλ)^n`）。
    """
    n = len(ks)
    K = torch.stack(ks, dim=1)
    M = K.T @ K
    P = torch.eye(n, dtype=K.dtype, device=K.device)
    for t in range(n):
        Gt = (1.0 - eta * lam) * torch.eye(n, dtype=K.dtype, device=K.device) \
             - eta * alpha * torch.outer(torch.eye(n, dtype=K.dtype, device=K.device)[t], M[t, :])
        P = Gt @ P
    ev = torch.linalg.eigvals(P).abs()
    span = float(ev.max())
    comp = float((1.0 - eta * lam) ** n)
    return max(span, comp), span, comp


# ------------------------------------------------------------------ 代数夹具
def algebra_selftest():
    """`A136K-5`（闭式 vs 迭代）与 `A136K-7`（`ρ_pred` vs 显式迭代）。

    ★ 两个夹具都必须**能失败**：`A136K-5` 的正例是「直接解」，负例是「把 λ 从式子漏掉」；
    `A136K-7` 的正例是「显式 16 步迭代」，负例是「把循环当成单键 `(1−u)^n`」。
    """
    torch.manual_seed(20261205)
    rep = {"pass": 0, "fail": 0, "checks": []}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-26s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    # ---- A136K-5（REV 1.2）：float64 稠密解 + 定点方程残差；「vs 迭代」按 DEF-136K-002 作废
    d, n = 6, 3
    W0 = torch.randn(d, d, dtype=torch.float64) / math.sqrt(d)
    ks = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    vs = [torch.randn(d, dtype=torch.float64) for _ in range(n)]
    alpha, lam, eta = 1.0, 0.37, 0.05
    r_closed, cmeta = closed_resid(ks, vs, W0, alpha, lam)
    zero_branch = bool(cmeta["zero_branch"])
    K = torch.stack(ks, 1); V = torch.stack(vs, 1)
    A = alpha * (K @ K.T) + lam * torch.eye(d, dtype=torch.float64)
    B = alpha * (V @ K.T) + lam * W0
    W_dense = torch.linalg.solve(A.T, B.T).T
    r_dense = [float((W_dense @ ks[j] - vs[j]).norm() / vs[j].norm()) for j in range(n)]
    e1 = max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(r_closed, r_dense))
    rec("A136K-5 closed vs dense(f64)", not zero_branch and e1 <= 1e-12, "rel=%.3e" % e1)
    g = alpha * sum(torch.outer(W_dense @ ks[t] - vs[t], ks[t]) for t in range(n)) \
        + lam * (W_dense - W0)
    den = alpha * sum(float((k ** 2).sum()) for k in ks) + lam
    gres = float(g.norm()) / (den * max(float(W_dense.norm()), 1e-30))
    rec("A136K-5 定点方程残差", gres <= 1e-10, "rel=%.3e" % gres)
    # 负例：漏掉 λ 项（把驻点写成 W*=(VKᵀ)(KKᵀ)⁻¹）必须被抓到
    W_bad = torch.linalg.lstsq(K.T, V.T).solution.T
    r_bad = [float((W_bad @ ks[j] - vs[j]).norm() / vs[j].norm()) for j in range(n)]
    rec("A136K-5 negative(λ 漏项)", max(abs(a - b) / max(abs(b), 1e-30)
                                       for a, b in zip(r_bad, r_closed)) > 1e-3,
        "max_rel=%.3e" % max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(r_bad, r_closed)))

    # ---- A136K-10：`r∞` 的 n 维仿射迭代 vs d×d 显式迭代（REV 1.2 §3）
    rinf, conv = cyclic_fixed_resid(ks, vs, W0, alpha, lam, eta)
    W = W0.clone()
    for _ in range(6000):
        for t in range(n):
            W = W - eta * (alpha * torch.outer(W @ ks[t] - vs[t], ks[t]) + lam * (W - W0))
    r_full = [float((W @ ks[j] - vs[j]).norm() / vs[j].norm()) for j in range(n)]
    e10 = max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(rinf, r_full))
    rec("A136K-10 r∞ vs d×d 迭代", conv and e10 <= 1e-8, "rel=%.3e conv=%s" % (e10, conv))
    rec("A136K-10 negative(r* ≠ r∞)",
        max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(r_closed, rinf)) > 1e-3,
        "r*=%.4g r∞=%.4g" % (sorted(r_closed)[1], sorted(rinf)[1]))
    # ---- A136K-11：λ=0 ⇒ r∞ 必须精确为 0（定理性）
    r0, conv0 = cyclic_fixed_resid(ks, vs, W0, alpha, 0.0, eta)
    rec("A136K-11 λ=0 ⇒ r∞=0", conv0 and max(r0) <= 1e-12, "max=%.3e conv=%s" % (max(r0), conv0))

    # ---- A136K-7：ρ_pred vs 显式循环迭代
    rho, span, comp = rho_pred(ks, eta, alpha, lam)
    if not zero_branch:
        Ws = W_dense
        E0 = W0 - Ws
        Ei = E0.clone()
        for t in range(n):
            Ei = Ei - eta * (alpha * torch.outer(Ei @ ks[t], ks[t]) + lam * Ei)
        num = float(Ei.norm() / E0.norm())
        # `ρ_pred` 是谱半径 ⇒ 只保证 `‖E_n‖ ≤ ρ^n‖E_0‖` 的界；用小规模多次随机取最大比
        ratios = []
        for _ in range(24):
            E0r = torch.randn(d, d, dtype=torch.float64)
            Er = E0r.clone()
            for t in range(n):
                Er = Er - eta * (alpha * torch.outer(Er @ ks[t], ks[t]) + lam * Er)
            ratios.append(float(Er.norm() / E0r.norm()))
        rec("A136K-7 rho_pred ≥ 实测比", rho >= max(ratios) - 1e-6,
            "rho=%.6f  max_ratio=%.6f" % (rho, max(ratios)))
        rec("A136K-7 rho_pred ≤ 实测比·1.25", max(ratios) >= rho / 1.25,
            "rho=%.6f  max_ratio=%.6f" % (rho, max(ratios)))
        # 负例：把循环误当单键 (1−u)^n
        u = eta * (alpha * float((ks[0] ** 2).sum()) + lam)
        wrong = (1.0 - u) ** n
        rec("A136K-7 negative(误当单键)", abs(wrong - rho) / rho > 0.05,
            "wrong=%.6f rho=%.6f" % (wrong, rho))
    return rep


# ------------------------------------------------------------------ 一格
def _writes_per_key(steps, n_keys):
    return steps // n_keys


def run_cell(cell_name, n_keys, lam, steps, seed, cap=CAP):
    name, nk, lm, stp, main = cell_name, n_keys, lam, steps, None
    J.ensure(seed)
    tok, model, facts, chunks, owner, g, st = J.BASE[seed]

    J.FREEZE = "both"                                   # `REV 1.1` §3：全部格子用冻结臂
    J.ARM_CAP["cap"] = cap
    J.ARM_CAP["arm"] = name
    J.PERIOD["period"] = nk
    del J.TRACE[:]
    J.CACHE.clear()

    keys = J.TRAIN_KEYS[seed][:nk]
    rng = random.Random(1000 + seed % 100)              # ★ 与上游逐字同源
    batches = E.build_batches(tok, facts, keys, rng)
    assert len(batches) == nk, (len(batches), nk)

    D90.READ_STEPS = stp
    lam_snap = {}
    for li, m in st.mems.items():
        m.steps = 0
        m.write_calls = 0
        m.lam = float(lm)                               # ★★ 必须在 J.run_arm 的复位之后
        m.eta = float(G.ETA_WRITE)
        m.no_write = False
        lam_snap[str(li)] = float(m.lam)
    E.restore_w(st, J.SNAP[seed]["w"])
    G.restore_read(st, J.SNAP[seed]["r"])

    sgmn_module.LayerMem.write = J._write_rule_rec
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = G._ORIG_WRITE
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
        # ---- 参考量：只用该层**被冻住**的 (k,v)
        cached = [J.CACHE.get((li, s)) for s in range(nk)]
        if any(c is None for c in cached):
            refs[str(li)] = {"r_star": None, "rho": None, "why": "cache_missing"}
            continue
        ks = [c["k"] for c in cached]
        vs = [c["v"] for c in cached]
        m = st.mems[li]
        W0 = m.W0.detach()
        r_list, cmeta = closed_resid(ks, vs, W0, float(m.alpha), float(lm))
        if r_list is None:
            refs[str(li)] = {"r_star": None, "r_inf": None, "rho": None,
                             "why": cmeta.get("reason")}
            continue
        zero_branch = bool(cmeta["zero_branch"])
        r_list = sorted(r_list)
        r_star = r_list[len(r_list) // 2]
        etas = sorted(t["eta_eff"] for t in seq)
        eta_med = etas[len(etas) // 2]
        rho, span, comp = rho_pred(ks, eta_med, float(m.alpha), float(lm))
        r_inf_list, r_inf_conv = cyclic_fixed_resid(ks, vs, W0, float(m.alpha),
                                                    float(lm), eta_med)
        r_inf_sorted = sorted(r_inf_list)
        refs[str(li)] = {"r_star": r_star, "r_star_zero_branch": bool(zero_branch),
                         "r_inf": r_inf_sorted[len(r_inf_sorted) // 2],
                         "r_inf_converged": bool(r_inf_conv),
                         "r_inf_conv_rate_ok": bool(r_inf_conv),
                         "rho": rho, "rho_span": span, "rho_comp": comp,
                         "cond_M": cmeta.get("cond"), "r_star_path": cmeta.get("path"),
                         "eta_med": eta_med, "lam_snapshot": lam_snap[str(li)],
                         "k_sq_med": sorted(float((c["k"] ** 2).sum()) for c in cached)[len(cached) // 2]}

    def _med2(key):
        vals = [per_layer[li][key] for li in per_layer if per_layer[li].get(key) is not None]
        return J._med(vals) if vals else None

    def _med_ref(key):
        vals = [refs[li][key] for li in refs if refs[li].get(key) is not None]
        return J._med(vals) if vals else None

    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    nw_true = sum(1 for t in J.TRACE if t["no_write"])
    rec = {
        "cell": name, "n_keys": nk, "lam": lm, "steps": stp, "seed": seed,
        "cap": cap, "freeze": "both",
        "writes_per_key": _writes_per_key(stp, nk),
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
        "rho": _med_ref("rho"),
        "rho_span": _med_ref("rho_span"), "rho_comp": _med_ref("rho_comp"),
        "eta_med": _med_ref("eta_med"), "k_sq_med": _med_ref("k_sq_med"),
        "lam_snapshot": lam_snap,
        "seconds": round(dt, 1), "violations": viol,
        "per_layer": per_layer, "refs": refs,
    }
    return rec


# ------------------------------------------------------------------ Stage A
def stage_a():
    print("=" * 78)
    print("P136-0K Stage A —— 九条守卫（不产判据）")
    print("=" * 78)
    rep = {"checks": [], "pass": 0, "fail": 0}

    def rec(name, ok, detail):
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        rep["pass" if ok else "fail"] += 1
        print("  %-30s %s  %s" % (name, "PASS" if ok else "★FAIL", detail), flush=True)

    print("\n[1] 代数夹具（A136K-5 / A136K-7）")
    alg = algebra_selftest()
    rep["pass"] += alg["pass"]; rep["fail"] += alg["fail"]
    rep["checks"].extend(alg["checks"])

    print("\n[2] 装置守卫（短窗：每键 3 次写）")
    seed = SEEDS[0]
    for nk in (1, 4, 16):
        short = 3 * nk
        try:
            r = run_cell("SA%d" % nk, nk, 0.05, short, seed)
        except Exception as exc:                        # noqa: BLE001
            rec("SA n=%d 可运行" % nk, False, repr(exc)[:150])
            continue
        tag = "n=%d" % nk
        rec("A136K-1 冻结生效 " + tag,
            (r["k_slot_reldiff"] is not None and r["k_slot_reldiff"] <= 1e-12
             and r["v_slot_reldiff"] is not None and r["v_slot_reldiff"] <= 1e-12),
            "k_rd=%.2e v_rd=%.2e"
            % (r["k_slot_reldiff"] if r["k_slot_reldiff"] is not None else float("nan"),
               r["v_slot_reldiff"] if r["v_slot_reldiff"] is not None else float("nan")))
        rec("A136K-2 结构 " + tag, r["period"] == nk and r["frozen_hits"] > 0,
            "period=%d hits=%d" % (r["period"], r["frozen_hits"]))
        rec("A136K-3 守恒 " + tag,
            r["w_calls"] == r["steps_done"] * r["n_layers"] and r["W_finite"] and not r["diverged"],
            "calls=%d steps=%d layers=%d" % (r["w_calls"], r["steps_done"], r["n_layers"]))
        rec("A136K-4 λ 覆盖 " + tag,
            all(abs(v - 0.05) < 1e-15 for v in r["lam_snapshot"].values()),
            "snap=%s" % r["lam_snapshot"])
        rec("A136K-6 反事实仍成立 " + tag, r["nw_frac"] == 1.0,
            "no_write=True 占比 %.4f"
            % (r["nw_frac"] if r["nw_frac"] is not None else float("nan")))
        rec("A136K-9 每键写次数 " + tag, r["writes_per_key"] == 3,
            "writes/key=%d (期望 3)" % r["writes_per_key"])

    print("\n[3] A136K-8：λ=0 格实测不得低于 r*（最小二乘是残差全局最优）")
    try:
        r0 = run_cell("SA_L00", 4, 0.0, 12, seed)
        rec("A136K-8 λ=0 方向性", (r0["r_end"] is not None and r0["r_star"] is not None
                                  and r0["r_end"] >= r0["r_star"] - 1e-9),
            "r_end=%.6g r_star=%.6g" % (r0["r_end"] if r0["r_end"] is not None else -1,
                                        r0["r_star"] if r0["r_star"] is not None else -1))
        rec("A136K-4 λ 覆盖 (λ=0)", all(v == 0.0 for v in r0["lam_snapshot"].values()),
            "snap=%s" % r0["lam_snapshot"])
    except Exception as exc:                            # noqa: BLE001
        rec("A136K-8 λ=0 方向性", False, repr(exc)[:150])

    print("\n" + "=" * 78)
    print("Stage A 合计：%d PASS / %d FAIL" % (rep["pass"], rep["fail"]))
    print("判决：%s" % ("绿 —— 可进正式轮" if rep["fail"] == 0 else "★ 红 —— 不得进正式轮"))
    print("=" * 78)
    p = OUT / "p136k_stageA.json"
    p.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  → %s" % p)
    return rep


# ------------------------------------------------------------------ 主
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algebra-selftest", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--one", action="store_true",
                    help="单格 × 单 seed，独立进程（DEF-136K-005：同进程连跑会状态泄漏）")
    ap.add_argument("--cell", default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    if a.algebra_selftest:
        algebra_selftest()
        return
    if a.stage_a:
        stage_a()
        return
    if a.one:
        assert a.cell and a.seed, "--one 需要 --cell 与 --seed"
        cell = [c for c in CELLS if c[0] == a.cell]
        assert cell, "未知格 %s" % a.cell
        c = cell[0]
        cap = c[5] if len(c) > 5 else CAP
        r = run_cell(c[0], c[1], c[2], c[3], a.seed, cap)
        print("  %-5s n=%-3d λ=%-5s steps=%-4d cap=%-8g seed=%d  r_end=%.6g r∞=%.4g "
              "r*=%.4g rho=%.6f u=%.4f"
              % (c[0], c[1], c[2], c[3], cap, a.seed,
                 r["r_end"] if r["r_end"] is not None else float("nan"),
                 r["r_inf"] if r["r_inf"] is not None else float("nan"),
                 r["r_star"] if r["r_star"] is not None else float("nan"),
                 r["rho"] if r["rho"] is not None else float("nan"),
                 r["u_med"] if r["u_med"] is not None else float("nan")), flush=True)
        p = OUT / ("p136k_%s_%d.json" % (c[0], a.seed))
        p.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print("  ✓ → %s" % p, flush=True)
        return
    if a.all or a.cell:
        want = CELLS if a.all else [c for c in CELLS if c[0] == a.cell]
        assert want, "未知格 %s" % a.cell
        seeds = [a.seed] if a.seed else SEEDS
        for cell in want:
            name, nk, lm, stp = cell[0], cell[1], cell[2], cell[3]
            cap = cell[5] if len(cell) > 5 else CAP
            recs = []
            for sd in seeds:
                r = run_cell(name, nk, lm, stp, sd, cap)
                recs.append(r)
                print("  %-5s n=%-3d λ=%-5s steps=%-4d seed=%d  r_end=%.6g r∞=%.4g r*=%.4g "
                      "rho=%.6f u=%.4f (%.0fs)"
                      % (name, nk, lm, stp, sd,
                         r["r_end"] if r["r_end"] is not None else float("nan"),
                         r["r_inf"] if r["r_inf"] is not None else float("nan"),
                         r["r_star"] if r["r_star"] is not None else float("nan"),
                         r["rho"] if r["rho"] is not None else float("nan"),
                         r["u_med"] if r["u_med"] is not None else float("nan"),
                         r["seconds"]), flush=True)
            p = OUT / ("p136k_%s.json" % name)
            p.write_text(json.dumps({"cell": name, "records": recs}, indent=1,
                                    ensure_ascii=False), encoding="utf-8")
            print("  ✓ → %s" % p, flush=True)
        return
    ap.error("需要 --stage-a / --all / --cell / --algebra-selftest 之一")


if __name__ == "__main__":
    main()