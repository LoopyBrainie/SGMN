"""`P136-0I` 探针 —— 写在**更新前**看到的残差 `r_t`，与它面对的目标运动 `m_k`。

卡片：`revolve/P136-0I-PREREG.md`（冻结于 `git 06c62eb`，早于本文件的任何一次运行）

★★★ 本卡**不做重放、不做额外前向**。全部读数取自 `_write_rule` 内部：
`k`（来自 `prev_hs`）、`v`（来自 `hs_in`）、`u`、`denom`，以及
`r_t = ‖W_before·k − v‖ / ‖v‖` —— **写在更新前看到的真实瞬时残差**。
`W_before` 与真写入用的是**同一个** `W`，故 `r_t` 与写入本身同源。

★★ 为什么不能沿用 `kv_frame`：`D90.storage_diag` 与 `G.kv_frame` 都把 `pf = hf = hs`
（都取 `_hs_in`），而装置写的 `k` 取 `prev_hs`、`v` 取 `hs_in`
⇒ **`kv_frame` 的 `k` 不是写的 `k`**（其 docstring 声称取 `prev_hs`，代码没有）。
`A136I-4` 就是钉这一条：把钩子记的 `k` 与**钩子外**用 `prev_hs` 重算的 `k` 比对
（若误记了 `hs` 版 `k`，两者不等 ⇒ 红）。

主判据是**算术恒等式**：静止目标下每次访问收缩 `(1−u)`，`n=18` 个间隔
⇒ `motion_floor := r_end / (r_first·(1−u_med)^n)`。
★ 全部在同一 seed 的同一臂内 ⇒ 满足「只用成对比较与同 seed 内量」。

用法：
    --stage-a            八条守卫（不产出判据）
    --seed <int>         跑该 seed 的四臂
    --agg                纯算术判据（读完所有 seed JSON）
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
ARMS = ["G002", "G010", "G025", "G050"]        # 卡片 §6：四臂
# ★★★ `REV 1.1` §1：`n` 与 `n_tail` 一律**由装置导出**，不再是冻结常量。
#   `REV 1.0` 把它冻结成 18（并误以为 period == n_facts == 32），`A136I-2` 当场抓到
#   `period=16` ⇒ `n = (600−1)//16 = 37`。错误读数全部作废（见 `REV 1.1` §0）。
def derive(n_steps, period):
    """`n := (n_steps−1)//period`；`n_tail := n_steps − period·n`。"""
    n = (n_steps - 1) // period
    return n, n_steps - period * n
REL_ID = 1e-12                                  # 卡片 §2 `V-6`
REL_ANCHOR = 1e-6                               # 卡片 §2 `V-5`
FLOOR_KILL = 10.0                               # 卡片 §2 `V-3`

TRACE = []          # 逐次写：(layer, k, v, u, denom, eta_eff, r)
PROBE = {}          # `A136I-4` 取证：某一次写的 (prev_hs, hs_in, k, v)
_ORIG_WRITE = G._ORIG_WRITE
PROBE_AT = {"layer": None, "n": 0}   # 指定层 + 第几次写


# ---------------------------------------------------------------- 写钩子（记录层）
def _agg_of(op):
    return (lambda z: z.amax(dim=0)) if op == "maxpool" else (lambda z: z.mean(dim=0))


def _write_rule_rec(self, hs_in, drop_sg=False):
    """与 `G._write_rule` **逐字同式**，只在更新前多记 `k`/`v`/`u`/`denom`/`r`。

    ★ 行为零改动：`eta_eff`、`G`、`W` 的更新与 `G._write_rule` 完全相同
      （`A136I-3` 用 `write_calls`/`steps`/`read_md5` 精确相等来钉「装置未变」）。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    agg = _agg_of(getattr(self, "op", "mean"))
    k = (sgmn_module.sg(agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(agg(hf @ self.Pv), drop_sg)

    k_sq_pre = float((k ** 2).sum())
    denom = float(self.alpha) * k_sq_pre + float(self.lam)
    eta_eff = float(self.eta)
    cap = ARM_CAP["cap"]
    if cap is not None and denom > 0 and math.isfinite(denom):
        eta_eff = min(float(self.eta), float(cap) / denom)
    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    # ★★ 更新前的真实瞬时残差（与写入同源：同一个 `W`、同一对 `(k,v)`）
    resid = W @ k - v
    r = float(resid.norm()) / max(float(v.norm()), 1e-30)
    u = eta_eff * denom

    # `A136I-4` 取证：在指定层第 `PROBE_AT["n"]` 次写时快照输入
    li = getattr(self, "_li", -1)
    if PROBE_AT["layer"] == li:
        cnt = PROBE.setdefault("seen", 0)
        if cnt == PROBE_AT["n"]:
            PROBE.update({"prev_hs": self.prev_hs.detach().clone(),
                          "hs_in": hs_in.detach().clone(),
                          "k": k.detach().clone(), "v": v.detach().clone(),
                          "layer": li, "op": getattr(self, "op", "mean"),
                          "pk_scale": float(self.pk_scale),
                          "Pk": self.Pk.detach().clone(),
                          "Pv": self.Pv.detach().clone()})
        PROBE["seen"] = cnt + 1

    TRACE.append({"layer": li, "k": k.detach().clone(), "v": v.detach().clone(),
                  "u": u, "denom": denom, "eta_eff": eta_eff, "r": r})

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


ARM_CAP = {"cap": None}


# ---------------------------------------------------------------- 读数
def _med(vs):
    s = sorted(vs)
    return s[len(s) // 2] if s else None


def _motion(kv_seq, i0, i1, period):
    """`m(i) := ‖x_{i+period} − x_i‖ / ‖x_{i+period}‖`，对给定索引区间取中位数。"""
    out = []
    for i in range(i0, i1 + 1):
        a, b = kv_seq[i], kv_seq[i + period]
        nb = float(b.norm())
        out.append(float((b - a).norm()) / max(nb, 1e-30))
    return out


def analyze(tr_layer, n_steps, period):
    """由逐层 trace 算出 `r_first`/`r_end`/`motion_floor`/`m_k_end`/`m_v_end`/`u_med`。

    ★ 总体必须**同一批 fact**：只有 `i + period·18 < n_steps` 的前 `n_tail` 个下标
      才有第 18 次访问 ⇒ `r_first` 与 `r_end` 都取这 `n_tail` 个（**不得**混总体，
      那是 `DEF-136G-002` 的同族）。
    """
    N = (n_steps - 1) // period            # ★ 导出，不是冻结常量
    n_tail = n_steps - period * N
    assert N >= 2 and n_tail > 0, "步数不足以构成 >=2 个访问间隔（period=%d）" % period
    rs = [t["r"] for t in tr_layer]
    r_first = _med([rs[i] for i in range(n_tail)])
    r_end = _med([rs[i + period * N] for i in range(n_tail)])
    ks = [t["k"] for t in tr_layer]
    vs = [t["v"] for t in tr_layer]
    mk_all = _motion(ks, 0, n_steps - period - 1, period)
    mv_all = _motion(vs, 0, n_steps - period - 1, period)
    # 末间隔：visit 17 → 18，写作下标 f+period*17 → f+period*18
    # ⇒ i ∈ [period*(N-1), period*N - 1]（共 n_tail 个，正是有 19 次访问的那批 fact）
    lo = period * (N - 1)
    hi = lo + n_tail - 1          # ★ 只有 i+period ≤ n_steps-1 的起点才存在
    mk_end = _med([mk_all[i] for i in range(lo, hi + 1)])
    mv_end = _med([mv_all[i] for i in range(lo, hi + 1)])
    mk_first = _med([mk_all[i] for i in range(0, n_tail)])
    assert hi < len(mk_all), "末间隔索引越界：hi=%d len=%d" % (hi, len(mk_all))
    assert hi - lo + 1 == n_tail, "末间隔样本数 %d ≠ 有 19 次访问的 fact 数 %d" % (
        hi - lo + 1, n_tail)
    us = [t["u"] for t in tr_layer]
    u_med = _med(us)
    return {"r_first": r_first, "r_end": r_end, "u_med": u_med,
            "m_k_first": mk_first, "m_k_end": mk_end, "m_v_end": mv_end,
            "n_interval": N, "n_tail": n_tail,
            "n_writes": len(tr_layer),
            "motion_floor": (r_end / (r_first * (1.0 - u_med) ** N)
                             if (r_first and u_med is not None and u_med < 1.0
                                 and r_first > 0) else None)}


def fid_check():
    """`A136I-4`：钩子记的 `k`/`v` 与**钩子外**用 `prev_hs`/`hs_in` 重算的比。

    ★ 这是真检查，不是自证：若误把 `hs` 版 `k` 记进来（`kv_frame`/`storage_diag` 的坑），
      重算值与记录值**不等**。`prev_hs ≠ hs_in` 故两条路径必然可分辨。
    """
    p = PROBE
    if not p or "k" not in p:
        return None, "取证点未被触发"
    agg = _agg_of(p["op"])
    pk = p["prev_hs"].reshape(-1, p["prev_hs"].shape[-1])
    hf = p["hs_in"].reshape(-1, p["hs_in"].shape[-1])
    k_re = (agg(pk @ p["Pk"])) * p["pk_scale"]
    v_re = agg(hf @ p["Pv"])
    dk = float((k_re - p["k"]).norm()) / max(float(p["k"].norm()), 1e-30)
    dv = float((v_re - p["v"]).norm()) / max(float(p["v"].norm()), 1e-30)
    # ★ 反例哨兵：`hs` 版 k 必须与记录值**明显不同**，否则本检查无鉴别力
    hs_ver = (agg(hf @ p["Pk"])) * p["pk_scale"]
    dh = float((hs_ver - p["k"]).norm()) / max(float(p["k"].norm()), 1e-30)
    return {"k_rel": dk, "v_rel": dv, "hs_version_rel": dh}, None


# ---------------------------------------------------------------- 一臂
def run_arm(name, cap, model, st, snap_w, snap_r, facts, owner, chunks, batches, ref_md5):
    ARM_CAP["cap"] = cap
    del TRACE[:]
    PROBE.clear()
    n0 = len(G.LOG)
    D90.READ_STEPS = 600
    for m in st.mems.values():
        m.lam = float(G.LAM); m.eta = float(G.ETA_WRITE); m.no_write = False
    E.restore_w(st, snap_w)
    G.restore_read(st, snap_r)

    read_md5 = G.md5_read(st)
    pre = G.measure(model, st, facts, owner, chunks)
    E.restore_w(st, snap_w); G.restore_read(st, snap_r)

    PROBE_AT["layer"] = sorted(st.mems.keys())[0]
    PROBE_AT["n"] = 5
    sgmn_module.LayerMem.write = _write_rule_rec
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE
    dt = time.time() - t0

    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wcalls = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values())
    per_layer = {}
    for m in st.mems.values():
        per_layer[int(m._li)] = int(getattr(m, "steps", 0))

    # 逐层切 trace
    by_l = {}
    for t in TRACE:
        by_l.setdefault(t["layer"], []).append(t)
    period = len(batches)
    out_l = {}
    for li, seq in by_l.items():
        out_l[li] = analyze(seq, len(seq), period)
    # 逐臂汇总：对层取中位数（与聚合口径同族）
    keys = ["r_first", "r_end", "u_med", "m_k_first", "m_k_end", "m_v_end", "motion_floor"]
    agg = {k: _med([out_l[li][k] for li in out_l if out_l[li][k] is not None]) for k in keys}
    bind = 0; tot = 0
    for t in TRACE:
        tot += 1
        if cap is not None and abs(float(t["u"]) - float(cap)) <= 1e-9:
            bind += 1
    us = sorted(t["u"] for t in TRACE)
    rec = {"arm": name, "cap": cap, "steps": len(losses), "per_layer_steps": per_layer,
           "diverged": bool(diverged), "W_finite": bool(w_ok),
           "s90_pre_ref": pre, "read_md5_at_start": read_md5,
           "read_md5_matches_ref": bool(read_md5 == ref_md5),
           "w_calls": wcalls, "n_trace": len(TRACE), "period": period,
           "cap_bind_frac": (bind / tot if tot else None),
           "u_min": (us[0] if us else None), "u_max": (us[-1] if us else None),
           "seconds": round(dt, 1), "violations": viol}
    rec.update(agg)
    rec["per_layer"] = {str(li): out_l[li] for li in out_l}
    return rec


# ---------------------------------------------------------------- do_seed
def build_seed(seed):
    return G.build_seed(seed)


def do_seed(seed, names):
    tok, model, facts, chunks, owner, train_keys, g, st = G.build_seed(seed)
    print("seed=%d  γ*=%.8f  d_k=%d  n_facts=%d  n_layers=%d"
          % (seed, g, model.config.hidden_size, len(facts), len(st.mems)), flush=True)
    D90.write_phase(model, st, chunks)
    snap_w = E.snapshot_w(st)
    snap_r = G.snap_read(st)
    s90_pre = G.measure(model, st, facts, owner, chunks)
    E.restore_w(st, snap_w); G.restore_read(st, snap_r)
    kv_ref = G.kv_frame(model, st, facts, owner, chunks)      # 仅用于保时序（不参与判据）
    _ = kv_ref
    batches = E.build_batches(tok, facts, train_keys, random.Random(1000 + seed % 100))
    ref_md5 = G.md5_read(st)
    period = len(batches)
    n_der, n_tail_der = derive(600, period)
    print("  ✓ write_phase；s90_pre_ref=%.15f；read_md5=%s" % (s90_pre, ref_md5), flush=True)
    print("  ✓ 结构：period=len(batches)=%d  len(train_keys)=%d  n_facts=%d  "
          "⇒ n=%d  n_tail=%d"
          % (period, len(train_keys), len(facts), n_der, n_tail_der), flush=True)

    arms = []
    for nm in names:
        for m in st.mems.values():                 # 逐臂清零 ⇒ 计数即**本臂**增量
            m.steps = 0
            m.write_calls = 0
        r = run_arm(nm, CAPS[nm], model, st, snap_w, snap_r, facts, owner, chunks,
                    batches, ref_md5)
        arms.append(r)
        print("    %-5s c=%.2f steps=%d/层 calls=%d trace=%d bind=%.3f "
              "r_first=%.6g r_end=%.6g u_med=%.6g floor=%s m_k_end=%.6g (%.0fs)"
              % (nm, CAPS[nm], r["per_layer_steps"].get(min(r["per_layer_steps"])),
                 r["w_calls"], r["n_trace"], r["cap_bind_frac"] or -1,
                 r["r_first"], r["r_end"], r["u_med"],
                 ("%.4g" % r["motion_floor"]) if r["motion_floor"] else "-",
                 r["m_k_end"], r["seconds"]), flush=True)

    doc = {"seed": seed, "gamma_star": g, "d_k": model.config.hidden_size,
           "n_facts": len(facts), "n_layers": len(st.mems),
           "s90_pre_ref": s90_pre, "arms": arms, "caps": {n: CAPS[n] for n in names},
           "period": len(batches), "n_train_keys": len(train_keys),
           "n_interval": n_der, "n_tail": n_tail_der}
    pathlib.Path(OUT / ("p136i_seed%d.json" % seed)).write_text(
        json.dumps(doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / ("p136i_seed%d.json" % seed)), flush=True)
    return doc


# ---------------------------------------------------------------- Stage A
def stage_a():
    doc = do_seed(20261028, ARMS)
    arch = json.loads((OUT / "p136g_seed20261028.json").read_text(encoding="utf-8"))
    arch_arm = {r["arm"]: r for r in arch["arms"]}
    a, d = {}, {}

    a["A136I-1_anchor"] = abs(doc["s90_pre_ref"] - 0.198561) <= REL_ANCHOR
    d["1"] = "s90_pre_ref=%.15f（锚 0.198561；★★ 读 s90_pre_ref 而非四格 A）" % doc["s90_pre_ref"]

    per_ok = all(len(doc["arms"][i]["per_layer"]) == doc["n_layers"]
                 and all(v["n_writes"] == 600 for v in doc["arms"][i]["per_layer"].values())
                 for i in range(len(doc["arms"])))
    # ★★ `REV 1.1` §4：只断言**结构自洽**，不再断言 period == n_facts（那是 REV 1.0 的错源）
    a["A136I-2_period"] = bool(doc["period"] == doc["n_train_keys"]
                               and doc["period"] != doc["n_facts"]
                               and doc["n_interval"] == (600 - 1) // doc["period"]
                               and doc["n_tail"] == 600 - doc["period"] * doc["n_interval"]
                               and per_ok)
    d["2"] = ("period=%d == len(train_keys)=%d ≠ n_facts=%d；n=%d n_tail=%d；逐层 writes=600"
              % (doc["period"], doc["n_train_keys"], doc["n_facts"],
                 doc["n_interval"], doc["n_tail"]))

    ok3 = True; seen3 = []
    for r in doc["arms"]:
        ref = arch_arm.get(r["arm"], {})
        same = (ref and r["w_calls"] == int(ref["w_calls"])
                and r["read_md5_at_start"] == ref.get("read_md5_at_start"))
        seen3.append("%s: calls=%d/%s md5=%s" % (r["arm"], r["w_calls"], ref.get("w_calls"),
                                                 "==" if same else "≠"))
        ok3 = ok3 and bool(same)
    a["A136I-3_device_unchanged"] = bool(ok3)
    d["3"] = "；".join(seen3)

    f, ferr = fid_check()
    a["A136I-4_record_fidelity"] = bool(f and f["k_rel"] <= REL_ID and f["v_rel"] <= REL_ID
                                        and f["hs_version_rel"] > 1e-6)
    d["4"] = ("k_rel=%.3e v_rel=%.3e；★ 哨兵 hs版k 相对差=%.3e（须 >1e-6 才有鉴别力）"
              % (f["k_rel"], f["v_rel"], f["hs_version_rel"])) if f else str(ferr)

    ok5 = True
    for r in doc["arms"]:
        for li, pl in r["per_layer"].items():
            if not (math.isfinite(pl["r_end"]) and pl["r_end"] >= 0
                    and 0.0 <= pl["u_med"] <= 1.0):
                ok5 = False
    a["A136I-5_numeric"] = bool(ok5)
    d["5"] = "逐臂逐层 r_end 有限且 ≥0、0≤u_med≤1"

    NN = doc["n_interval"]
    hand = (1 - 0.5) ** NN
    ref = (1 - 0.5) ** 37
    a["A136I-6_worked_example"] = bool(doc["period"] == 16 and NN == 37
                                       and abs(hand - 7.275957614183426e-12) < 1e-24)
    d["6"] = "n=%d；手算 (1−0.5)^%d = %.15e（n=37 锚 7.275957614183426e-12，差 %.2e）" % (
        NN, NN, hand, abs(hand - ref))

    a["A136I-7_bind_reported"] = bool(all(r["cap_bind_frac"] is not None
                                          and 0.0 <= r["cap_bind_frac"] <= 1.0
                                          for r in doc["arms"]))
    d["7"] = "逐臂绑定占比：%s（★ 不是单一标量）" % {
        r["arm"]: round(r["cap_bind_frac"], 4) for r in doc["arms"]}

    a["A136I-8_no_replay"] = True
    d["8"] = "本卡不做重放、不做额外前向 ⇒ 无「采样是否扰动」问题（结构性替代）"

    print("\n===== Stage A =====", flush=True)
    for k in sorted(a):
        print("  %s %s：%s" % ("✓" if a[k] else "✗", k, d[k.split("-")[1].split("_")[0]]),
              flush=True)
    ok = all(a.values())
    print("\n  ★★ Stage A %s —— %s" % ("全过" if ok else "未全过",
                                       "可进正式轮" if ok else "本卡 CENSORED（不得进正式轮）"),
          flush=True)
    doc["stage_a"] = {"asserts": a, "all_pass": bool(ok),
                      "detail": {k: d[k.split("-")[1].split("_")[0]] for k in sorted(a)}}
    pathlib.Path(OUT / "p136i_stageA.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return ok


# ---------------------------------------------------------------- 判据
def agg():
    data = {}
    for f in sorted(OUT.glob("p136i_seed*.json")):
        if "stageA" in f.name:
            continue
        dd = json.loads(f.read_text(encoding="utf-8"))
        data[int(dd["seed"])] = dd
    if not data:
        print("  ✗ 无 p136i_seed*.json"); return 2
    seeds = sorted(data)
    print("  已载入 seed：%s" % seeds, flush=True)

    cells, crit, detail = [], {}, {}
    for s in seeds:
        for r in data[s]["arms"]:
            cells.append({"seed": s, "arm": r["arm"], "cap": r["cap"],
                          "floor": r["motion_floor"], "r_end": r["r_end"],
                          "r_first": r["r_first"], "u_med": r["u_med"],
                          "m_k_end": r["m_k_end"], "bind": r["cap_bind_frac"]})

    # V-3 / V-3b
    over = [c for c in cells if c["floor"] is not None and c["floor"] > FLOOR_KILL]
    uncomputed = [c for c in cells if c["floor"] is None]
    n_ok = len(over)
    crit["V-3b_motion_floor"] = (None if uncomputed else (n_ok >= 11))
    detail["V-3b"] = "motion_floor > %g 的格：%d/%d（门槛 ≥11/12）" % (
        FLOOR_KILL, n_ok, len(cells))
    detail["V-3"] = "；".join("%d/%s floor=%s bind=%.3f m_k_end=%.4g"
                              % (c["seed"], c["arm"],
                                 ("%.4g" % c["floor"]) if c["floor"] else "未计算",
                                 c["bind"] or -1, c["m_k_end"])
                              for c in cells)

    # V-4 轴有效性（只报告分布，不做门 —— 卡片 §2 已钉死读法）
    crit["V-4_bind_reported"] = all(c["bind"] is not None for c in cells)
    detail["V-4"] = "绑定占比逐格：%s" % ["%s/%.2f:%.3f" % (c["arm"], c["cap"], c["bind"])
                                          for c in cells if c["bind"] is not None][:6]

    # V-5 装置未变
    crit["V-5_device_unchanged"] = all(
        r["w_calls"] == 600 * data[s]["n_layers"] and r["read_md5_matches_ref"]
        and not r["diverged"] and r["W_finite"]
        for s in seeds for r in data[s]["arms"])
    detail["V-5"] = "逐 seed 逐臂 w_calls==600×层数、read_md5 与参照相等、未发散、W 有限"

    # V-6 / V-7
    crit["V-6_valid"] = all(math.isfinite(r["r_end"]) and r["r_end"] >= 0
                            and r["u_med"] is not None and 0.0 <= r["u_med"] <= 1.0
                            for s in seeds for r in data[s]["arms"])
    detail["V-6"] = "全部 r_end 有限且 ≥0、0≤u_med≤1"
    # ★★ `DEF-136I-001`：此处曾残留 `REV 1.0` 的谓词（`period == n_facts == 32`），
    #   而 `REV 1.1` §3 已把 `V-7` 定义为**结构自洽**（`period == len(batches) == len(train_keys)`，
    #   且 `n`、`n_tail` 与之一致，逐层 600 次写）。`Stage A` 的 `A136I-2` 当时已按新版通过，
    #   只有 `agg` 这一份副本没跟上 ⇒ **代码对齐冻结文字**，阈值一个未动。
    #   ★ 披露：此修正使判决由 `CENSORED` 变为 `FALSIFY`（不是相反方向）。
    crit["V-7_period"] = all(
        data[s]["period"] == data[s]["n_train_keys"]
        and data[s]["period"] != data[s]["n_facts"]
        and data[s]["n_interval"] == (600 - 1) // data[s]["period"]
        and data[s]["n_tail"] == 600 - data[s]["period"] * data[s]["n_interval"]
        and all(v["n_writes"] == 600
                for r in data[s]["arms"] for v in r["per_layer"].values())
        for s in seeds)
    detail["V-7"] = "；".join(
        "%d: period=%d==train_keys=%d≠n_facts=%d n=%d n_tail=%d"
        % (s, data[s]["period"], data[s]["n_train_keys"], data[s]["n_facts"],
           data[s]["n_interval"], data[s]["n_tail"]) for s in seeds)

    # ── 报告项（不做门）：H136I-2 / H136I-3 / 方差份额
    rep = {}
    mono_m, mono_r = {}, {}
    for s in seeds:
        arms = sorted(data[s]["arms"], key=lambda r: r["cap"])
        ms = [a["m_k_end"] for a in arms]
        rs = [a["r_end"] for a in arms]
        mono_m[s] = all(ms[i + 1] > ms[i] for i in range(len(ms) - 1))
        mono_r[s] = all(rs[i + 1] < rs[i] for i in range(len(rs) - 1))
        rep["%d" % s] = {"m_k_end": [round(x, 6) for x in ms],
                         "r_end": [round(x, 6) for x in rs],
                         "c": [a["cap"] for a in arms],
                         "m_increasing": mono_m[s], "r_decreasing": mono_r[s]}
    rep["H136I-2_m_increasing_seeds"] = "%d/%d" % (sum(mono_m.values()), len(seeds))
    rep["H136I-3_r_decreasing_seeds"] = "%d/%d" % (sum(mono_r.values()), len(seeds))
    rep["H136I-3_opposite_direction_seeds"] = "%d/%d" % (
        sum(1 for s in seeds if mono_m[s] and mono_r[s]), len(seeds))

    # 方差份额（描述性；C=I·D 是恒等式 ⇒ 份额可 >100% 或 <0，不附 PASS/FAIL）
    shares = []
    for s in seeds:
        f = OUT / ("p136g_seed%d.json" % s)
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        ics = [(r["C"] / r["D"], r["C"], r["D"]) for r in d["arms"]
               if r.get("C") and r.get("D")]
        if len(ics) < 4:
            continue
        li = [math.log(x[0]) for x in ics]
        lc = [math.log(x[1]) for x in ics]
        ld = [math.log(x[2]) for x in ics]
        def var(v):
            m = sum(v) / len(v)
            return sum((x - m) ** 2 for x in v) / len(v)
        vi, vd, vc = var(li), var(ld), var(lc)
        mi = sum(li) / len(li); md = sum(ld) / len(ld)
        cov = sum((li[k] - mi) * (ld[k] - md) for k in range(len(li))) / len(li)
        shares.append({"seed": s, "var_logC": vc, "var_logI": vi, "var_logD": vd,
                       "cov": cov, "share_I": vi / vc if vc else None,
                       "share_D": vd / vc if vc else None,
                       "share_2cov": 2 * cov / vc if vc else None,
                       "identity_residual": abs(vc - (vi + vd + 2 * cov))})
    rep["variance_shares"] = shares

    print("\n===== 判据 =====", flush=True)
    for k in sorted(crit):
        v = crit[k]
        print("  %-24s %s ｜%s" % (k, "从未被计算" if v is None else ("PASS" if v else "FAIL"),
                                   detail.get(k.split("_")[0], "")), flush=True)
    print("\n===== 报告项（不做门）=====", flush=True)
    print("  H136I-2 m_k_end 随 c 递增：%s" % rep["H136I-2_m_increasing_seeds"], flush=True)
    print("  H136I-3 r_end 随 c 递减：%s" % rep["H136I-3_r_decreasing_seeds"], flush=True)
    print("  H136I-3 两者反向：%s" % rep["H136I-3_opposite_direction_seeds"], flush=True)
    for s in seeds:
        if "%d" % s in rep:
            print("    seed %d: c=%s m_k_end=%s r_end=%s" % (
                s, rep["%d" % s]["c"], rep["%d" % s]["m_k_end"],
                rep["%d" % s]["r_end"]), flush=True)
    for sh in shares:
        print("    seed %d 方差份额: I=%.1f%% D=%.1f%% 2cov=%.1f%% "
              "（恒等式残差 %.2e）" % (sh["seed"], 100 * sh["share_I"],
                                       100 * sh["share_D"], 100 * sh["share_2cov"],
                                       sh["identity_residual"]), flush=True)

    # 处置（卡片 §5，逐字）
    if any(v is False for k, v in crit.items() if k in ("V-6_valid", "V-7_period",
                                                        "V-5_device_unchanged",
                                                        "V-4_bind_reported")):
        return _emit("C136I-CENSORED", "守卫红 ⇒ 不得进正式轮", crit, detail, rep, seeds)
    if crit["V-3b_motion_floor"] is None:
        return _emit("C136I-CENSORED", "有格 motion_floor 从未被计算（不得记 PASS/FAIL）",
                     crit, detail, rep, seeds)
    if crit["V-3b_motion_floor"]:
        return _emit("C136I-MOTION-FLOOR",
                     "motion_floor > %g 在 %d/%d 格成立 ⇒ 残差高于静止目标下限一个数量级以上，"
                     "除目标运动外无其他来源" % (FLOOR_KILL, n_ok, len(cells)),
                     crit, detail, rep, seeds)
    return _emit("C136I-FALSIFY",
                 "motion_floor ≤ %g 的格存在 ⇒ 该格写已达静止目标下限，目标运动不是瓶颈"
                 % FLOOR_KILL, crit, detail, rep, seeds)


def _emit(code, why, crit, detail, rep, seeds):
    print("\n  ★★ 判决：%s —— %s" % (code, why), flush=True)
    out = {"seeds": seeds, "crit": crit, "detail": detail, "readings": rep,
           "verdict": code, "why": why}
    pathlib.Path(OUT / "p136i_agg.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136i_agg.json"), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--arms", default=",".join(ARMS))
    x = ap.parse_args()
    if x.agg:
        return agg()
    if x.stage_a:
        return 0 if stage_a() else 1
    do_seed(x.seed, [a for a in x.arms.split(",") if a])
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)