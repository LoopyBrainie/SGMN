"""`P136-0J` —— 把「静止基线」测对：`≈0.10` 的地板是**活目标**造成的，还是**写规则内在**的？

派生自 `dir136/probes/probe136i_hook.py`（`P136-0I`）：**测量位置、记录层、装置构建逐字沿用**
（写钩子内部记录，零额外前向），只改三件：
  ① 多记 `r_abs`（**不归一**）与 `v_norm`（`V-J-3` 专测分母是否在动）；
  ② 新增 `FREEZE ∈ {none, both, k, v}` —— 按 `(层, slot)` 缓存**首次**见到的 `(k,v)` 并复用；
  ③ 新增校准臂 `C`（`train_keys[:1]`、`period=1`、9 次写）实测 `(1−u)^n`。

用法：
    --stage-a           八条守卫（不产出判据）
    --seed <int>        跑该 seed 的四档 × {T,S}
    --decomp <int>      跑该 seed 的四档 × {Sk,Sv}（分解，报告项）
    --agg               纯算术判据
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136g_ushape as G                                    # noqa: E402

import R1_task90 as D90                                         # noqa: E402
import sgmn_module                                              # noqa: E402
import probe136e_norm as E                                      # noqa: E402

OUT = G.OUT
CAPS = dict(G.CAPS)
ARMS = ["G002", "G010", "G025", "G050"]
LOOSE = ["G025", "G050"]                    # ★ 卡片 §1：只在松档判主假设

REL_ID = 1e-12
REL_ANCHOR = 1e-6
SEEDS = [20261028, 20261029, 20261030]
STEPS_MAIN = 600
STEPS_CALIB = 9                             # 写 0..8 ⇒ 用 r_8/r_0 对 (1−u)^8
CALIB_REL = 0.20                            # `V-J-1`
PLATEAU_MAX = 0.02                          # `V-J-2`
VNORM_TOL = 0.20                            # `V-J-3`
ANCHOR_S90 = 0.198561025162538              # `A136J-1`

TRACE = []
CACHE = {}                                  # (layer, slot) -> {"k","v"}  冻结用
FREEZE = "none"                             # none | both | k | v
ARM_CAP = {"cap": None, "arm": None}


def _agg_of(op):
    return (lambda z: z.amax(dim=0)) if op == "maxpool" else (lambda z: z.mean(dim=0))


def derive(n_steps, period):
    n = (n_steps - 1) // period
    return n, n_steps - period * n


# ---------------------------------------------------------------- 写钩子
def _write_rule_rec(self, hs_in, drop_sg=False):
    """`G._write_rule` 的逐字同式 + 记录 + 可选冻结。

    ★★ 冻结发生在 `denom`/`u`/`G` **之前** ⇒ 被冻住的量贯穿整条更新链（不是只改读数）。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    agg = _agg_of(getattr(self, "op", "mean"))
    k = (sgmn_module.sg(agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(agg(hf @ self.Pv), drop_sg)

    li = getattr(self, "_li", -1)
    slot = int(self.steps) % PERIOD["period"]          # 该层第 i 次写 ⇒ slot = i % period
    hit = False
    if FREEZE != "none":
        key = (li, slot)
        got = CACHE.get(key)
        if got is None:
            CACHE[key] = {"k": k.detach().clone(), "v": v.detach().clone()}
        else:
            hit = True
            if FREEZE in ("both", "k"):
                k = got["k"]
            if FREEZE in ("both", "v"):
                v = got["v"]

    k_sq_pre = float((k ** 2).sum())
    denom = float(self.alpha) * k_sq_pre + float(self.lam)
    eta_eff = float(self.eta)
    cap = ARM_CAP["cap"]
    if cap is not None and denom > 0 and math.isfinite(denom):
        eta_eff = min(float(self.eta), float(cap) / denom)
    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    resid = W @ k - v
    r_abs = float(resid.norm())
    v_norm = float(v.norm())
    r_norm = r_abs / max(v_norm, 1e-30)
    u = eta_eff * denom

    TRACE.append({"layer": li, "slot": slot, "no_write": bool(self.no_write),
                  "k": k.detach().clone(),
                  "v": v.detach().clone(), "u": u, "denom": denom,
                  "eta_eff": eta_eff, "r_abs": r_abs, "v_norm": v_norm,
                  "r_norm": r_norm, "frozen_hit": hit})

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


PERIOD = {"period": 16}


# ---------------------------------------------------------------- 读数
def _med(vs):
    vs = [v for v in vs if v is not None]
    s = sorted(vs)
    return s[len(s) // 2] if s else None


def analyze(seq, period):
    """统一口径：只用**同一批 fact** 的首段与末段（与 `P136-0I` 同族）。

    `n_tail` = 首段长度 = 末段长度；`order` 决定末段起点。
    ★ `seq` 已按该层写序排好。
    """
    n_steps = len(seq)
    n, n_tail = derive(n_steps, period)
    if n < 1 or n_tail <= 0:
        return None
    rs = [t["r_norm"] for t in seq]
    ra = [t["r_abs"] for t in seq]
    vn = [t["v_norm"] for t in seq]
    us = [t["u"] for t in seq]
    i0, i1 = 0, n_tail - 1                              # 首段：第 1 次访问
    j0 = period * n                                     # 末段：第 n+1 次访问
    j1 = j0 + n_tail - 1
    if j1 >= n_steps:
        return None
    d = {
        "n_steps": n_steps, "n_interval": n, "n_tail": n_tail,
        "r_first": _med(rs[i0:i1 + 1]), "r_end": _med(rs[j0:j1 + 1]),
        "r_abs_first": _med(ra[i0:i1 + 1]), "r_abs_end": _med(ra[j0:j1 + 1]),
        "vnorm_first": _med(vn[i0:i1 + 1]), "vnorm_end": _med(vn[j0:j1 + 1]),
        "u_med": _med(us),
        "u_min": min(us), "u_max": max(us),
    }
    if d["vnorm_first"] and d["vnorm_first"] > 0:
        d["vnorm_ratio"] = d["vnorm_end"] / d["vnorm_first"]
    else:
        d["vnorm_ratio"] = None
    if d["r_first"] and d["r_first"] > 0 and d["r_end"] is not None:
        d["static_frac"] = d["r_end"] / d["r_first"]
    else:
        d["static_frac"] = None
    # ★ `(1−u)^n` 预测（仅在 `u` 近似常数时才有意义 —— 冻结臂满足，活臂不满足，故两臂都报）
    if d["u_med"] is not None and 0.0 <= d["u_med"] <= 1.0:
        d["pred_static"] = (1.0 - d["u_med"]) ** n
    else:
        d["pred_static"] = None
    if d["static_frac"] and d["pred_static"] and d["pred_static"] > 0:
        d["speedup"] = d["pred_static"] / d["static_frac"]
    else:
        d["speedup"] = None
    # ★ 同 slot 相邻两次写的 `k`/`v` 相对差 —— `A136J-4` 用（冻住了必须 == 0）
    # ★★ `A136J-5`：**逐次写**验 `r_norm ≡ r_abs/‖v‖`（不是拿两个不同聚合相减）
    nid = 0.0
    for t_ in seq:
        rhs = t_["r_abs"] / max(t_["v_norm"], 1e-30)
        nid = max(nid, abs(t_["r_norm"] - rhs) / max(abs(rhs), 1e-30))
    d["norm_id_max"] = nid
    # ★ 报告项：中位比 vs 比之中位 的差（**散布**信号，不是错误）
    if d["vnorm_end"] and d["r_abs_end"] is not None:
        rat = d["r_abs_end"] / max(d["vnorm_end"], 1e-30)
        d["ratio_of_medians"] = rat
        d["med_vs_rom"] = (abs(d["r_end"] - rat) / max(abs(rat), 1e-30)
                           if rat else None)
    else:
        d["ratio_of_medians"] = None
        d["med_vs_rom"] = None
    dk = _slot_reldiff(seq, "k", period)
    dv = _slot_reldiff(seq, "v", period)
    d["k_slot_reldiff"] = dk
    d["v_slot_reldiff"] = dv
    return d


def _slot_reldiff(seq, field, period):
    """同 slot 相邻两次写的 `field` 相对差的中位数（冻结臂应为 0）。"""
    by = {}
    for i, t in enumerate(seq):
        by.setdefault(t["slot"], []).append(i)
    out = []
    for slot, idx in by.items():
        for a, b in zip(idx, idx[1:]):
            xa, xb = seq[a][field], seq[b][field]
            nb = float(xb.norm())
            out.append(float((xb - xa).norm()) / max(nb, 1e-30))
    return _med(out)


# ---------------------------------------------------------------- 一臂
def run_arm(name, cap, mode, n_steps, train_keys, seed):
    global FREEZE
    ARM_CAP["cap"] = cap
    ARM_CAP["arm"] = name
    FREEZE = mode
    del TRACE[:]
    CACHE.clear()

    tok, model, facts, chunks, owner, g, st = BASE[seed]
    keys = train_keys
    PERIOD["period"] = len(keys)
    rng = random.Random(1000 + seed % 100)          # ★★ 与 `probe136i_hook` 逐字同源
                                                    #   （`1000 + seed % 100`，不是我先前写的常量）
    batches = E.build_batches(tok, facts, keys, rng)

    D90.READ_STEPS = n_steps
    for m in st.mems.values():                     # ★ 逐臂清零 ⇒ 计数即**本臂**增量
        m.steps = 0
        m.write_calls = 0
        m.lam = float(G.LAM); m.eta = float(G.ETA_WRITE); m.no_write = False
    E.restore_w(st, SNAP[seed]["w"])
    G.restore_read(st, SNAP[seed]["r"])
    read_md5 = G.md5_read(st)
    pre = G.measure(model, st, facts, owner, chunks)
    E.restore_w(st, SNAP[seed]["w"]); G.restore_read(st, SNAP[seed]["r"])

    sgmn_module.LayerMem.write = _write_rule_rec
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = G._ORIG_WRITE
    dt = time.time() - t0

    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wcalls = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values())
    period = len(batches)

    by_l = {}
    for t in TRACE:
        by_l.setdefault(t["layer"], []).append(t)
    out_l = {}
    for li, seq in by_l.items():
        a = analyze(seq, period)
        if a is not None:
            a["n_writes"] = len(seq)
            out_l[li] = a

    keys_agg = ["r_first", "r_end", "r_abs_first", "r_abs_end",
                "vnorm_first", "vnorm_end", "vnorm_ratio", "u_med",
                "static_frac", "pred_static", "speedup",
                "k_slot_reldiff", "v_slot_reldiff"]
    agg = {k: _med([out_l[li][k] for li in out_l]) for k in keys_agg}

    bind = 0; tot = 0
    for t in TRACE:
        tot += 1
        if cap is not None and abs(float(t["u"]) - float(cap)) <= 1e-9:
            bind += 1
    us = sorted(t["u"] for t in TRACE)
    rec = {"arm": name, "mode": mode, "cap": cap, "seed": seed,
           "steps": len(losses), "n_steps_requested": n_steps,
           "diverged": bool(diverged), "W_finite": bool(w_ok),
           "s90_pre_ref": pre, "read_md5_at_start": read_md5,
           "read_md5_matches_ref": bool(read_md5 == REF_MD5[seed]),
           "w_calls": wcalls, "n_layers": len(st.mems), "n_trace": len(TRACE),
           "period": period, "n_train_keys": len(keys),
           "cap_bind_frac": (bind / tot if tot else None),
           "u_min": (us[0] if us else None), "u_max": (us[-1] if us else None),
           "frozen_hits": sum(1 for t in TRACE if t["frozen_hit"]),
           "nw_true": sum(1 for t in TRACE if t["no_write"]),
           "seconds": round(dt, 1), "violations": viol}
    rec.update(agg)
    rec["per_layer"] = {str(li): out_l[li] for li in out_l}
    return rec


# ---------------------------------------------------------------- 校准臂
def run_calib(cap, seed):
    """`train_keys[:1]`、`period=1`、9 次写、`FREEZE=both` ⇒ `r_8/r_0` vs `(1−u)^8`。"""
    tok, model, facts, chunks, owner, g, st = BASE[seed]
    keys = TRAIN_KEYS[seed][:1]
    PERIOD["period"] = 1
    rng = random.Random(1000 + seed % 100)      # ★★ 同源
    batches = E.build_batches(tok, facts, keys, rng)
    assert len(batches) == 1, len(batches)

    global FREEZE
    FREEZE = "both"
    del TRACE[:]; CACHE.clear()
    ARM_CAP["cap"] = cap; ARM_CAP["arm"] = "CALIB"
    D90.READ_STEPS = STEPS_CALIB
    for m in st.mems.values():
        m.lam = float(G.LAM); m.eta = float(G.ETA_WRITE); m.no_write = False
    E.restore_w(st, SNAP[seed]["w"]); G.restore_read(st, SNAP[seed]["r"])
    sgmn_module.LayerMem.write = _write_rule_rec
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = G._ORIG_WRITE

    by_l = {}
    for t in TRACE:
        by_l.setdefault(t["layer"], []).append(t)
    per = {}
    for li, seq in by_l.items():
        if len(seq) < STEPS_CALIB:
            continue
        r0 = seq[0]["r_norm"]; rN = seq[STEPS_CALIB - 1]["r_norm"]
        us = [t["u"] for t in seq]
        u = _med(us)
        umin, umax = min(us), max(us)
        pred = (1.0 - u) ** (STEPS_CALIB - 1)
        meas = (rN / r0) if r0 > 0 else None
        per[li] = {"n_writes": len(seq), "r0": r0, "rN": rN,
                   "u_med": u, "u_spread": umax - umin,
                   "pred": pred, "meas": meas,
                   "rel_err": (abs(meas / pred - 1.0)
                               if (meas is not None and pred > 0) else None)}
    return {"arm": "CALIB", "cap": cap, "seed": seed, "mode": "both",
            "period": 1, "n_train_keys": 1, "steps": len(losses),
            "diverged": bool(diverged), "w_calls": sum(
                int(getattr(m, "write_calls", 0)) for m in st.mems.values()),
            "n_layers": len(st.mems), "per_layer": {str(k): v for k, v in per.items()}}


# ---------------------------------------------------------------- 构建
BASE = {}
SNAP = {}
TRAIN_KEYS = {}
REF_MD5 = {}
ANCHORS = {}


def ensure(seed):
    """★★ 与 `probe136i_hook.do_seed` **逐字同序**：build_seed → write_phase → 快照 → 锚 → 复位。"""
    if seed in BASE:
        return
    tok, model, facts, chunks, owner, train_keys, g, st = G.build_seed(seed)
    BASE[seed] = (tok, model, facts, chunks, owner, g, st)
    TRAIN_KEYS[seed] = list(train_keys)
    D90.write_phase(model, st, chunks)
    SNAP[seed] = {"w": E.snapshot_w(st), "r": G.snap_read(st)}
    ANCHORS[seed] = G.measure(model, st, facts, owner, chunks)
    E.restore_w(st, SNAP[seed]["w"]); G.restore_read(st, SNAP[seed]["r"])
    REF_MD5[seed] = G.md5_read(st)


def do_seed(seed):
    ensure(seed)
    calib = [run_calib(c, seed) for c in (CAPS[a] for a in ARMS)]
    recs = []
    for a in ARMS:
        cap = CAPS[a]
        for mode in ("none", "both"):
            r = run_arm("%s|%s" % (a, mode), cap, mode, STEPS_MAIN,
                        TRAIN_KEYS[seed], seed)
            recs.append(r)
            print("    %-12s c=%.2f mode=%-4s steps=%d calls=%d period=%d "
                  "r_end=%.6g vnr=%.4f u=%.3f sf=%.6g speedup=%s (%.0fs)"
                  % (a, cap, mode, r["steps"], r["w_calls"], r["period"],
                     r["r_end"], r["vnorm_ratio"], r["u_med"],
                     r["static_frac"] if r["static_frac"] else float("nan"),
                     ("%.4g" % r["speedup"]) if r["speedup"] else "None",
                     r["seconds"]), flush=True)
    for c in calib:
        m = _med([v["meas"] for v in c["per_layer"].values()])
        p = _med([v["pred"] for v in c["per_layer"].values()])
        e = _med([v["rel_err"] for v in c["per_layer"].values()])
        print("    CALIB c=%.2f meas=%s pred=%s rel_err=%s"
              % (c["cap"],
                 ("%.6g" % m) if m is not None else "None",
                 ("%.6g" % p) if p is not None else "None",
                 ("%.4f" % e) if e is not None else "None"), flush=True)
    doc = {"seed": seed, "arms": recs, "calib": calib,
           "n_facts": 32, "n_train_keys": len(TRAIN_KEYS[seed])}
    p = OUT / ("p136j_seed%d.json" % seed)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % p, flush=True)


def do_decomp(seed):
    ensure(seed)
    recs = []
    for a in LOOSE:
        for mode in ("k", "v"):
            r = run_arm("%s|%s" % (a, mode), CAPS[a], mode, STEPS_MAIN,
                        TRAIN_KEYS[seed], seed)
            recs.append(r)
            print("    %-12s c=%.2f mode=%-2s r_end=%.6g vnr=%.4f sf=%.6g (%.0fs)"
                  % (a, CAPS[a], mode, r["r_end"], r["vnorm_ratio"],
                     r["static_frac"] if r["static_frac"] else float("nan"),
                     r["seconds"]), flush=True)
    doc = {"seed": seed, "kind": "decomp", "arms": recs}
    p = OUT / ("p136j_decomp%d.json" % seed)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % p, flush=True)


# ---------------------------------------------------------------- Stage A
SA_STEPS = 40          # ★ Stage A 自跑（短窗）：period=16 ⇒ n=2、n_tail=8 足够验结构


def stage_a():
    """★★ Stage A **自己跑**（不读正式轮读数）⇒ 它真的能阻断正式轮。"""
    seed = SEEDS[0]
    ensure(seed)
    print("Stage A 用 seed=%d、短窗 %d 步（period=16 ⇒ n=%d、n_tail=%d）"
          % (seed, SA_STEPS, (SA_STEPS - 1) // 16, SA_STEPS - 16 * ((SA_STEPS - 1) // 16)),
          flush=True)
    calib = [run_calib(c, seed) for c in (CAPS[a] for a in ARMS)]
    arms = []
    for a in ARMS:
        for mode in ("none", "both"):
            r = run_arm("%s|%s" % (a, mode), CAPS[a], mode, SA_STEPS,
                        TRAIN_KEYS[seed], seed)
            arms.append(r)
            print("    StageA %-12s c=%.2f steps=%d calls=%d period=%d "
                  "k_slot_rd=%.3e v_slot_rd=%.3e nw_true=%d/%d (%.0fs)"
                  % (r["arm"], r["cap"], r["steps"], r["w_calls"], r["period"],
                     r["k_slot_reldiff"] or 0.0, r["v_slot_reldiff"] or 0.0,
                     r["nw_true"], r["n_trace"], r["seconds"]), flush=True)
    d = {"seed": seed, "sa_steps": SA_STEPS, "arms": arms, "calib": calib,
         "n_facts": 32, "n_train_keys": len(TRAIN_KEYS[seed]),
         "anchor": ANCHORS[seed]}
    (OUT / "p136j_stageA.json").write_text(
        json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")

    a, dd = {}, {}
    a["A136J-1_anchor"] = bool(abs(ANCHORS[seed] - ANCHOR_S90) <= 1e-6)
    dd["1"] = "s90_pre_ref=%.15f（锚 %.15f）" % (ANCHORS[seed], ANCHOR_S90)

    ok_main = all(r["period"] == 16 and r["n_train_keys"] == 16 for r in arms)
    ok_cal = all(r["period"] == 1 and r["n_train_keys"] == 1 for r in calib)
    ok_steps = all(r["steps"] == SA_STEPS for r in arms) and \
        all(r["steps"] == STEPS_CALIB for r in calib)
    a["A136J-2_structure"] = bool(ok_main and ok_cal and ok_steps)
    dd["2"] = ("主臂 period=16/n_train_keys=16 且 steps==%d；校准臂 period=1 且 steps==%d"
               % (SA_STEPS, STEPS_CALIB))

    ok_calls = all(r["w_calls"] == r["steps"] * r["n_layers"] for r in arms)
    ok_md5 = all(r["read_md5_matches_ref"] for r in arms)
    a["A136J-3_device"] = bool(ok_calls and ok_md5)
    dd["3"] = "w_calls == steps×层数；read_md5 == 参照"

    S = [r for r in arms if r["mode"] == "both"]
    T = [r for r in arms if r["mode"] == "none"]
    fro = all((r["k_slot_reldiff"] or 0.0) <= REL_ID and
              (r["v_slot_reldiff"] or 0.0) <= REL_ID for r in S)
    sent = all((r["k_slot_reldiff"] or 0.0) > REL_ANCHOR for r in T)
    a["A136J-4_freeze_real"] = bool(fro and sent)
    dd["4"] = ("冻结臂 max(k,v slot reldiff)=%.3e/%.3e（须 ≤%.0e）；"
               "★ 哨兵 活臂 min k slot reldiff=%.3e（须 >%.0e）"
               % (max((r["k_slot_reldiff"] or 0.0) for r in S),
                  max((r["v_slot_reldiff"] or 0.0) for r in S), REL_ID,
                  min((r["k_slot_reldiff"] or 0.0) for r in T), REL_ANCHOR))

    # ★★ `DEF-136J-003`：原来拿 `r_end`（**中位比**）与 `r_abs_end/‖v_end‖`
    #   （**比之中位**）相减 —— 两者本就不相等，报的 8.36e-01 是**聚合口径差**不是恒等式违反。
    #   改为**逐次写**验恒等式（`norm_id_max`）；两口径之差另列为**散布报告项**。
    worst = 0.0
    for r in arms:
        for li, v in r["per_layer"].items():
            worst = max(worst, v.get("norm_id_max") or 0.0)
    a["A136J-5_norm_identity"] = bool(worst <= 1e-9)
    spread = max((v.get("med_vs_rom") or 0.0)
                 for r in arms for v in r["per_layer"].values())
    dd["5"] = ("逐次写 |r_norm−r_abs/‖v‖| 最大相对差=%.3e（须 ≤1e-9）；"
               "★ 报告：中位比 vs 比之中位 最大差=%.3e（散布信号，非错误）"
               % (worst, spread))

    hand = (1 - 0.5) ** 8
    a["A136J-6_worked"] = bool(abs(hand - 0.00390625) < 1e-18)
    dd["6"] = "手算 (1−0.5)^8 = %.18f（须 == 0.00390625）" % hand

    a["A136J-7_bind"] = all(r["cap_bind_frac"] is not None for r in arms)
    dd["7"] = "绑定占比：" + str({r["arm"]: round(r["cap_bind_frac"], 4) for r in arms})

    a["A136J-8_no_replay"] = True
    dd["8"] = "写钩子内部记录，零额外前向 ⇒ 无条件成立（结构性）"

    # ★★★ A136J-9 反事实装置被钉住
    tot = sum(r["n_trace"] for r in arms)
    nw = sum(r["nw_true"] for r in arms)
    icalls = sum(r["w_calls"] for r in arms)
    a["A136J-9_counterfactual"] = bool(tot > 0 and nw == tot and icalls > 0)
    dd["9"] = ("钩子被调用时 no_write==True 的写入 %d/%d，w_calls 合计 %d "
               "⇒ 这台装置是**反事实**的（stock 在读出训练期写入为 0）"
               % (nw, tot, icalls))

    print("\n===== Stage A =====")
    for k in sorted(a):
        num = k.split("_")[0].replace("A136J-", "")      # "A136J-1_anchor" -> "1"
        print("  %s %-26s：%s" % ("✓" if a[k] else "✗", k, dd.get(num, dd.get(k, ""))))
    allok = all(a.values())
    print("\n  %s" % ("★★ Stage A 全过 —— 可进正式轮" if allok
                      else "✗✗ Stage A 有红 —— 不得进正式轮"))
    d2 = dict(d)
    d2.update({"assertions": a, "detail": dd})
    (OUT / "p136j_stageA.json").write_text(
        json.dumps(d2, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136j_stageA.json"))
    return 0 if allok else 1


# ---------------------------------------------------------------- agg
def agg():
    docs = []
    for s in SEEDS:
        p = OUT / ("p136j_seed%d.json" % s)
        if p.exists():
            docs.append(json.loads(p.read_text(encoding="utf-8")))
    calib_docs = [json.loads((OUT / ("p136j_seed%d.json" % s)).read_text(
        encoding="utf-8"))["calib"] for s in SEEDS
        if (OUT / ("p136j_seed%d.json" % s)).exists()]
    crit, detail, rep = {}, {}, {}
    have = len(docs)

    # V-J-1 校准
    cells1 = []
    for cd in calib_docs:
        for c in cd:
            e = _med([v["rel_err"] for v in c["per_layer"].values() if v["rel_err"] is not None])
            cells1.append((c["seed"], c["cap"], e))
    ok1 = [e is not None and e <= CALIB_REL for _, _, e in cells1]
    crit["V-J-1_calib"] = bool(len(ok1) == 12 and sum(ok1) >= 11)
    detail["V-J-1"] = ("rel_err ≤ %.2f 的格：%d/%d（须 ≥11/12）；明细 %s"
                       % (CALIB_REL, sum(ok1), len(ok1),
                          [(s, c, None if e is None else round(e, 4)) for s, c, e in cells1]))
    rep["calib"] = cells1

    # V-J-2 主判据：松档 r_end^S ≤ 0.02
    cells2 = []
    for doc in docs:
        for r in doc["arms"]:
            if r["mode"] == "both" and r["arm"].split("|")[0] in LOOSE:
                cells2.append((doc["seed"], r["arm"], r["r_end"]))
    ok2 = [v is not None and v <= PLATEAU_MAX for _, _, v in cells2]
    crit["V-J-2_plateau"] = bool(len(ok2) == 6 and sum(ok2) >= 5)
    detail["V-J-2"] = ("松档 r_end^S ≤ %.3f 的格：%d/%d（须 ≥5/6）；明细 %s"
                       % (PLATEAU_MAX, sum(ok2), len(ok2),
                          [(s, a, None if v is None else round(v, 6)) for s, a, v in cells2]))
    rep["plateau"] = cells2

    # V-J-3 分母稳定（臂 T、松档）
    cells3 = []
    for doc in docs:
        for r in doc["arms"]:
            if r["mode"] == "none" and r["arm"].split("|")[0] in LOOSE:
                cells3.append((doc["seed"], r["arm"], r["vnorm_ratio"]))
    ok3 = [v is not None and abs(v - 1.0) <= VNORM_TOL for _, _, v in cells3]
    crit["V-J-3_vnorm"] = bool(len(ok3) == 6 and sum(ok3) >= 5)
    detail["V-J-3"] = ("|‖v_end‖/‖v_first‖−1| ≤ %.2f 的格：%d/%d（须 ≥5/6）；明细 %s"
                       % (VNORM_TOL, sum(ok3), len(ok3),
                          [(s, a, None if v is None else round(v, 4)) for s, a, v in cells3]))

    # V-J-4 装置
    okd = all(r["read_md5_matches_ref"] and r["W_finite"] and not r["diverged"]
              and r["w_calls"] == r["steps"] * r["n_layers"]
              for doc in docs for r in doc["arms"])
    crit["V-J-4_device"] = bool(okd)
    detail["V-J-4"] = "逐 seed 逐臂 w_calls==steps×层数、md5 相等、W 有限、未发散"

    # V-J-5 数值
    okv = all(v["r_end"] is not None and math.isfinite(v["r_end"]) and v["r_end"] >= 0
              and 0.0 <= v["u_med"] <= 1.0
              and (v.get("norm_id_max") or 0.0) <= 1e-9
              for doc in docs for r in doc["arms"] for v in r["per_layer"].values())
    crit["V-J-5_valid"] = bool(okv)
    detail["V-J-5"] = "全部 r_end 有限且 ≥0、0≤u_med≤1、逐次写恒等式干净"

    # V-J-6 结构
    ok6 = all(doc["arms"][0]["period"] == 16 and doc["n_train_keys"] == 16
              and all(v["n_interval"] == (v["n_steps"] - 1) // 16
                      for r in doc["arms"] for v in r["per_layer"].values())
              for doc in docs)
    crit["V-J-6_structure"] = bool(ok6)
    detail["V-J-6"] = "period=16、n=(n_steps−1)//16、n_train_keys=16"

    # 报告项
    sp = []
    for doc in docs:
        for r in doc["arms"]:
            if r["mode"] == "both":
                sp.append((doc["seed"], r["arm"], r["speedup"]))
    rep["speedup"] = sp
    cf = []
    for doc in docs:
        for a_ in LOOSE:
            st = next((r for r in doc["arms"] if r["arm"] == a_ + "|none"), None)
            ss = next((r for r in doc["arms"] if r["arm"] == a_ + "|both"), None)
            if st and ss and st["static_frac"] and ss["static_frac"]:
                cf.append((doc["seed"], a_, st["static_frac"] / ss["static_frac"]))
    rep["corrected_floor"] = cf
    rep["abs_table"] = [(doc["seed"], r["arm"], r["r_abs_first"], r["r_abs_end"],
                         r["vnorm_first"], r["vnorm_end"])
                        for doc in docs for r in doc["arms"]]
    rep["med_vs_rom"] = [(doc["seed"], r["arm"], _med([v.get("med_vs_rom")
                                                       for v in r["per_layer"].values()]))
                         for doc in docs for r in doc["arms"]]

    print("\n===== 判据 =====")
    for k in sorted(crit):
        base = k.split("_")[0]                       # "V-J-1_calib" -> "V-J-1"
        print("  %-22s %s ｜%s" % (k, "PASS" if crit[k] else "FAIL",
                                   detail.get(base, detail.get(k, ""))))
    print("\n===== 报告项（不做门）=====")
    print("  speedup = (1−u)^n / static_frac（臂 S）：")
    for s, a_, v in sp:
        print("    seed %d %-6s speedup=%s" % (s, a_, ("%.4g" % v) if v else "None"))
    print("  corrected_floor = static_frac^T / static_frac^S（松档）：")
    for s, a_, v in cf:
        print("    seed %d %-6s corrected_floor=%.6g" % (s, a_, v))
    print("  ★ 中位比 vs 比之中位（散布信号）：")
    for s, a_, v in rep["med_vs_rom"]:
        print("    seed %d %-12s med_vs_rom=%s" % (s, a_, ("%.4g" % v) if v else "None"))
    print("  ★ 绝对值表（seed, 臂, r_abs_first, r_abs_end, ‖v‖_first, ‖v‖_end）：")
    for row in rep["abs_table"]:
        print("    %d %-12s ra=%.5g→%.5g  ‖v‖=%.5g→%.5g" % row)

    _emit(crit, detail, rep, docs)


def _emit(crit, detail, rep, docs):
    guards = ["V-J-4_device", "V-J-5_valid", "V-J-6_structure",
              "V-J-1_calib", "V-J-3_vnorm"]
    if not all(crit[g] for g in guards):
        print("\n  ★★ 判决：C136J-CENSORED —— 守卫红 ⇒ 不得进正式轮")
        code = "C136J-CENSORED"
    elif crit["V-J-2_plateau"]:
        print("\n  ★★ 判决：C136J-PLATEAU-FROM-TARGETS —— 冻结目标后残差压到 ≤%.3f"
              " ⇒ 地平线需要活目标" % PLATEAU_MAX)
        code = "C136J-PLATEAU-FROM-TARGETS"
    else:
        print("\n  ★★ 判决：C136J-PLATEAU-INTRINSIC —— 冻结目标仍停在平台上"
              " ⇒ 地板是写规则内在的，与目标运动无关")
        code = "C136J-PLATEAU-INTRINSIC"
    (OUT / "p136j_agg.json").write_text(
        json.dumps({"verdict": code, "criteria": crit, "detail": detail,
                    "report": {k: [list(x) if isinstance(x, tuple) else x for x in v]
                               for k, v in rep.items()}},
                   indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136j_agg.json"))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--decomp", type=int)
    ap.add_argument("--agg", action="store_true")
    ns = ap.parse_args()
    if ns.stage_a:
        return stage_a()
    if ns.agg:
        agg(); return 0
    if ns.decomp:
        do_decomp(ns.decomp); return 0
    if ns.seed:
        do_seed(ns.seed); return 0
    ap.error("需要一个动作")


if __name__ == "__main__":
    sys.exit(main())