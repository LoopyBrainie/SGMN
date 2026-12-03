#!/usr/bin/env python3
"""`P136-0G` 正式探针 —— 见 `revolve/P136-0G-PREREG.md`（`git e45353d`，早于任何一次运行）。

用法（trainer）：
  /opt/pytorch/bin/python dir136/probes/probe136g_ushape.py --stage-a
  /opt/pytorch/bin/python dir136/probes/probe136g_ushape.py --seed 20261028 \
      --arms FROZEN,BASE,G002,G005,G010,G015,G020,G025,G035,G050
  /opt/pytorch/bin/python dir136/probes/probe136g_ushape.py --agg

★★ 与 `P136-0F` 的**唯一实质差别：测量层**（装置/写规则/臂结构逐字派生）。
   `P136-0F` 只量 `C = ||W_c k_dr - v_dr|| / ||v_dr||`（= 旧 `S90_post`）。
   本探针在每 seed 起点快照 `(k_ref, v_ref)`（`write_phase` 之后、任何训练之前），
   于每臂再算 `(k_dr, v_dr)`，从而得到 2x2 四格：

       A = ||W_0 k_ref - v_ref|| / ||v_ref||   （两者都不换 = S90_pre，臂无关）
       B = ||W_c k_ref - v_ref|| / ||v_ref||   （只换 W）
       C = ||W_c k_dr  - v_dr || / ||v_dr ||   （两者都换 = 旧 S90_post）
       D = ||W_0 k_dr  - v_dr || / ||v_dr ||   （只换 (k,v)）

   ⇒ `R_tot=C/A`、`R_W=B/A`、`R_kv=D/A`（同一分母 A ⇒ 三个比值彼此可比）。

★★ 零基线**由构造给出**：`FROZEN` 的 `w_move = 0.0` ⇒ `W_c == W_0` ⇒ 恒等式
   `R_W(FROZEN) == 1` 且 `R_kv(FROZEN) == R_tot(FROZEN)`（`A136G-2` 先验，逐位 `1e-12`）。
   若这两条不成立 ⇒ 我把 `W_0` 或 `ref` 帧拿错了 ⇒ 其余读数**全部作废**。
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "dir90", ROOT / "dir135", ROOT):
    sys.path.insert(0, str(_p))

import R1_task90 as D90                                        # noqa: E402
import sgmn_module                                             # noqa: E402

PROBES = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROBES))
import probe136e_norm as E                                     # noqa: E402

OUT = ROOT / "dir136" / "out"
ETA_WRITE = D90.ETA_WRITE
ALPHA, LAM = D90.ALPHA, D90.LAM

# ★ 步长上界档位（卡片 §6）
U_INV_E = 1.0 + math.exp(-1.0)                 # 1.3678794411714423（本卡不用，仅留档）
# ★ 卡片 §6：`CG` 八档（`P136-0F` 的补充读数显示 `c=0.35` 附近有极小，故铺满左支）
CAPS = {"G002": 0.02, "G005": 0.05, "G010": 0.10, "G015": 0.15,
        "G020": 0.20, "G025": 0.25, "G035": 0.35, "G050": 0.50}
CG = ["G002", "G005", "G010", "G015", "G020", "G025", "G035", "G050"]
TAU = 1e-6                                    # 平局带（卡片 §3.2）

ARM = {"name": "-", "cap": None}
LOG = []
_ORIG_WRITE = sgmn_module.LayerMem.write


def _write_rule(self, hs_in, drop_sg=False):
    """`η' = min(η, cap / (α‖k‖² + λ))`；`cap=None` ⇒ 不归一（`BASE`）。"""
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
            else (lambda z: z.mean(dim=0)))
    k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)

    k_sq_pre = float((k ** 2).sum())
    rms_in = math.sqrt(k_sq_pre / max(k.numel(), 1))
    denom = float(self.alpha) * k_sq_pre + float(self.lam)

    eta_eff = float(self.eta)
    cap = ARM["cap"]
    if cap is not None and denom > 0 and math.isfinite(denom):
        eta_eff = min(float(self.eta), float(cap) / denom)

    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
    u = eta_eff * denom

    self.write_calls += 1
    self.last_k_sq = float((k ** 2).sum())
    LOG.append({"arm": ARM["name"], "cap": cap, "layer": getattr(self, "_li", -1),
                "eta": float(self.eta), "eta_eff": eta_eff,
                "k_sq_pre": k_sq_pre, "rms_in": rms_in, "u": u,
                "contraction": 1.0 - u, "G_max": float(G.abs().max()),
                "finite": bool(torch.isfinite(k).all() and torch.isfinite(v).all()
                               and torch.isfinite(G).all())})
    with torch.no_grad():
        if self.use_factorized:
            self.U.copy_(self.U - eta_eff * (G @ self.V))
            self.V.copy_(self.V - eta_eff * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - eta_eff * G).detach().requires_grad_(True)
    self.steps += 1


def md5_read(st):
    h = hashlib.md5()
    for p in D90.read_params(st):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def snap_read(st):
    return [p.detach().clone() for p in D90.read_params(st)]


def restore_read(st, snap):
    for p, q in zip(D90.read_params(st), snap):
        p.data.copy_(q)


def kv_frame(model, st, facts, owner, chunks):
    """逐 (fact, layer) 的 `(k, v)`，口径与 `D90.storage_diag` **逐字相同**。

    `storage_diag` 只返回误差、不返回 `(k,v)`；本卡需要把同一个 `(k,v)` 与**两个** `W`
    各配一次（四格），故必须把 `(k,v)` 取出来。公式一字未改：
        k = (mean_rows(hs @ Pk)) * pk_scale ,  v = mean_rows(hs @ Pv)
    其中 `hs = st._hs_in[li]`，块号 `ci = owner.index(fi) + 1`（与 `storage_diag` 同）。
    """
    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    out = {}
    try:
        for fi in range(len(facts)):
            ci = owner.index(fi) + 1
            model(input_ids=chunks[ci].to(D90.DEV))
            cur = {}
            for li, m in st.mems.items():
                hs = st._hs_in[li]
                pf = hs.reshape(-1, hs.shape[-1])
                hf = hs.reshape(-1, hs.shape[-1])
                k = ((pf @ m.Pk).mean(dim=0)) * m.pk_scale
                v = (hf @ m.Pv).mean(dim=0)
                cur[li] = (k.detach().clone(), v.detach().clone())
            out[fi] = cur
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]
    return out


def _errs(kv, st, W_of):
    """把 `kv` 帧对每个 `W_of(m)` 算相对误差；聚合口径与 `storage_diag` 逐字相同：
    先按 fact 对层取均值，再对 fact 取中位数。"""
    per = {}
    for fi, cur in kv.items():
        e = {}
        for li, (k, v) in cur.items():
            m = st.mems[li]
            pred = W_of(m) @ k
            e[li] = float((pred - v).norm() / max(float(v.norm()), 1e-30))
        per[fi] = e
    return float(torch.tensor(
        [float(torch.tensor(list(e.values())).mean()) for e in per.values()]).median())


def four_cells(kv_ref, kv_dr, st, W0_of, Wc_of):
    """2x2：`A`(W0,ref) `B`(Wc,ref) `C`(Wc,dr) `D`(W0,dr)。"""
    return {"A": _errs(kv_ref, st, W0_of), "B": _errs(kv_ref, st, Wc_of),
            "C": _errs(kv_dr, st, Wc_of), "D": _errs(kv_dr, st, W0_of)}


def s90(model, st, facts, owner, chunks):
    med, _ = D90.storage_diag(model, st, facts, owner, chunks)
    return float(med)


def measure(model, st, facts, owner, chunks):
    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    try:
        return s90(model, st, facts, owner, chunks)
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]


def run_arm(name, cap, model, st, snap_w, snap_r, facts, owner, chunks, batches,
            ref_read_md5, kv_ref):
    """一臂。`cap is None` 且 `name=="FROZEN"` ⇒ 原文写（不生效）；其余装有规则探针。"""
    ARM.update({"name": name, "cap": cap})
    n0 = len(LOG)
    D90.READ_STEPS = 600
    for m in st.mems.values():
        m.lam = float(LAM)
        m.eta = float(ETA_WRITE)
        m.no_write = False
    E.restore_w(st, snap_w)
    restore_read(st, snap_r)                       # ★ 逐臂同起点（Wq/Wo/gamma）

    # A136F-6：臂间同一性（读侧参数已恢复 ⇒ md5 必须等于参照）
    read_md5_at_start = md5_read(st)
    w_md5_at_start = hashlib.md5(
        b"".join(D90.W_of(m).detach().cpu().numpy().tobytes()
                 for m in st.mems.values())).hexdigest()

    wc_before = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values())

    # ★ 每臂都测 S90_pre（不再是死代码；A136F-6 用它判起点同一性）
    pre = measure(model, st, facts, owner, chunks)
    E.restore_w(st, snap_w)
    restore_read(st, snap_r)

    if name == "FROZEN":
        sgmn_module.LayerMem.write = _ORIG_WRITE
    else:
        sgmn_module.LayerMem.write = _write_rule
    t0 = time.time()
    try:
        losses, viol, diverged = E._train(model, st, batches)
    except Exception as ex:                        # noqa: BLE001
        losses, viol, diverged = [], -1, True
        print("    ! 异常 %s: %s" % (name, ex), flush=True)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE
    dt = time.time() - t0

    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wcalls = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values()) - wc_before
    w_md5_after = hashlib.md5(
        b"".join(D90.W_of(m).detach().cpu().numpy().tobytes()
                 for m in st.mems.values())).hexdigest()
    try:
        wmv = float(E.w_move(st, snap_w))
    except Exception:                              # noqa: BLE001
        wmv = None

    post = None
    loss_after = None
    cells = {}
    if w_ok:
        try:
            # ★ 四格：`kv_ref` 是 seed 起点快照，`kv_dr` 是**本臂训练后**的帧。
            #   `W_0` 取 `snap_w[li]["Wfull"]`（`write_phase` 之后的 `W`），`W_c` 取当前 `W`。
            kv_dr = kv_frame(model, st, facts, owner, chunks)
            W0_of = lambda m: snap_w[m._li]["Wfull"]        # noqa: E731
            Wc_of = lambda m: D90.W_of(m)                   # noqa: E731
            cells = four_cells(kv_ref, kv_dr, st, W0_of, Wc_of)
            post = cells["C"]                  # `C` **就是**旧 `S90_post`（连续性）
            _ = measure(model, st, facts, owner, chunks)   # 与旧探针同一次 `measure`（保时序）
            # ★★ 不得在此 `restore_w`！`measure()` 不动 `W`，而 `restore_w` 会把 `W`
            #   复原成 `write_phase` 之后的值 ⇒ 那样测到的是**训练前**的损失。
            #   首版就是这里错：`loss_after` 全程读 `3.0873`（= `P136-0E` 的 `mean_before`），
            #   `W-2` 会在一个垃圾数上 PASS/FAIL。教训同 `DEF-136F-a-01`：
            #   **读到一个眼熟的数，先查它是不是别处的量。**
            for m in st.mems.values():
                m.no_write = True
            try:
                loss_after = sum(E.eval_losses(model, batches)) / len(batches)
            finally:
                for m in st.mems.values():
                    m.no_write = False
        except Exception as ex:                    # noqa: BLE001
            print("    ! 读数异常 %s: %s" % (name, ex), flush=True)

    recs = LOG[n0:]
    us = sorted(r["u"] for r in recs) if recs else []
    return {"arm": name, "cap": cap, "steps_done": len(losses),
            "diverged": bool(diverged), "W_finite": bool(w_ok),
            "s90_pre": pre, "s90_post": post, "loss_after": loss_after,
            "A": cells.get("A"), "B": cells.get("B"),
            "C": cells.get("C"), "D": cells.get("D"),
            "w_calls": wcalls, "w_move": wmv,
            "w_md5_changed": bool(w_md5_after != w_md5_at_start),
            "read_md5_at_start": read_md5_at_start,
            "read_md5_matches_ref": bool(read_md5_at_start == ref_read_md5),
            "u_max": (us[-1] if us else None),
            "u_med": (us[len(us) // 2] if us else None),
            "contraction_absmax": (max(abs(r["contraction"]) for r in recs) if recs else None),
            "rms_in_med": (sorted(r["rms_in"] for r in recs)[len(recs) // 2] if recs else None),
            "eta_eff_med": (sorted(r["eta_eff"] for r in recs)[len(recs) // 2] if recs else None),
            "seconds": round(dt, 1), "violations": viol}


def build_seed(seed):
    tok, model, facts, chunks, owner, train_keys = E.build()
    g = E.gamma_star(model, facts, chunks, {})
    st = D90.make_stack(gamma=g, no_write=False, seed=seed)
    for li, m in st.mems.items():
        m._li = li
    return tok, model, facts, chunks, owner, train_keys, g, st


def do_seed(seed, names, out_path):
    tok, model, facts, chunks, owner, train_keys, g, st = build_seed(seed)
    factorized = {li: bool(m.use_factorized) for li, m in st.mems.items()}
    print("seed=%d  γ*=%.8f  d_k=%d  factorized=%s"
          % (seed, g, model.config.hidden_size, factorized), flush=True)

    D90.write_phase(model, st, chunks)
    snap_w = E.snapshot_w(st)
    snap_r = snap_read(st)
    ref_read_md5 = md5_read(st)
    s90_pre_ref = measure(model, st, facts, owner, chunks)
    E.restore_w(st, snap_w)
    restore_read(st, snap_r)
    # ★★ `kv_ref`：`write_phase` 之后、**任何训练之前**的 `(k,v)` 帧（`A`/`B` 两格用它）
    kv_ref = kv_frame(model, st, facts, owner, chunks)
    _ = measure(model, st, facts, owner, chunks)      # `measure` 不动 W/kv，仅保时序
    print("  ✓ write_phase；S90_pre(A) = %.6f；read_md5 = %s；kv_ref 帧 %d facts"
          % (s90_pre_ref, ref_read_md5[:12], len(kv_ref)), flush=True)

    batches = E.build_batches(tok, facts, train_keys, random.Random(1000 + seed % 100))
    arms = []
    print("\n%-9s %-5s %-6s %-5s %-9s %-9s %-9s %-9s %-8s %-9s %-9s %-9s %-8s"
          % ("arm", "steps", "Wfin", "wcalls", "wmove", "A", "B", "C", "D",
             "loss", "R_W", "R_kv", "sec"), flush=True)
    for nm in names:
        cap = CAPS.get(nm)
        r = run_arm(nm, cap, model, st, snap_w, snap_r, facts, owner, chunks,
                    batches, ref_read_md5, kv_ref)
        arms.append(r)
        f = lambda v, fm="%.4f": (fm % v) if isinstance(v, (int, float)) and v == v else "-"
        a = r.get("A")
        rw = (r["B"] / a) if (a and r.get("B") is not None) else None
        rk = (r["D"] / a) if (a and r.get("D") is not None) else None
        print("%-9s %-5d %-6s %-5d %-9s %-9s %-9s %-9s %-9s %-8s %-9s %-9s %-8.0f"
              % (nm, r["steps_done"], r["W_finite"], r["w_calls"],
                 f(r["w_move"], "%.4g"), f(a), f(r.get("B")), f(r.get("C")),
                 f(r.get("D")), f(r["loss_after"]), f(rw, "%.5f"),
                 f(rk, "%.5f"), r["seconds"]), flush=True)

    # ★★ 必须**合并**，不得覆盖 —— 首版每次 `write_text` 都重写整个文件，于是
    #    一次只跑补充档的调用把该 seed 已跑完的 9 臂全抹掉了（`DEF-136F-003`）。
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "gamma_star": float(g), "d_k": model.config.hidden_size,
               "factorized": factorized, "u_inv_e": U_INV_E, "alpha": ALPHA, "lam": LAM,
               "eta_write": ETA_WRITE, "read_steps": D90.READ_STEPS,
               "s90_pre_ref": s90_pre_ref, "ref_read_md5": ref_read_md5,
               "cg": CG, "caps": CAPS, "arms": []}
    prev = pathlib.Path(out_path)
    if prev.exists():
        try:
            old_payload = json.loads(prev.read_text(encoding="utf-8"))
            payload["arms"] = list(old_payload.get("arms", []))
        except Exception:                          # noqa: BLE001
            pass
    keep = {r["arm"]: r for r in payload["arms"]}
    for r in arms:
        keep[r["arm"]] = r                          # 同名以本次为准
    payload["arms"] = list(keep.values())
    prev.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ✓ 读数 → %s" % out_path, flush=True)
    return arms


def stage_a():
    """卡片 §5 的 8 条守卫（`seed=20261028`，跑 FROZEN/BASE/G050 + 两个额外档）。"""
    seed = 20261028
    arms = do_seed(seed, ["FROZEN", "BASE", "G050", "G035"],
                   str(OUT / "p136g_stageA.json"))
    by = {r["arm"]: r for r in arms}
    G, detail = {}, {}
    d = json.loads(pathlib.Path(OUT / "p136g_stageA.json").read_text(encoding="utf-8"))
    A0 = d["s90_pre_ref"]

    G["A136G-1_object_anchor"] = abs(A0 - 0.198561) <= 1e-6
    detail["A136G-1"] = "S90_pre(A)=%.6f（锚 0.198561）" % A0

    fr = by["FROZEN"]
    rw = (fr["B"] / fr["A"]) if (fr.get("A") and fr.get("B") is not None) else None
    rk = (fr["D"] / fr["A"]) if (fr.get("A") and fr.get("D") is not None) else None
    rt = (fr["C"] / fr["A"]) if (fr.get("A") and fr.get("C") is not None) else None
    id1 = rw is not None and abs(rw - 1.0) <= 1e-12
    id2 = (rk is not None and rt is not None) and abs(rk - rt) <= 1e-12
    G["A136G-2_identity"] = bool(id1 and id2)
    detail["A136G-2"] = ("R_W(FROZEN)=%s（须 1.000000，|d|<=1e-12）· "
                         "R_kv=%s vs R_tot=%s（须逐位相等）"
                         % (("-" if rw is None else "%.15f" % rw),
                            ("-" if rk is None else "%.15f" % rk),
                            ("-" if rt is None else "%.15f" % rt)))

    c50 = by.get("G050", {}).get("C")
    G["A136G-3_continuity_anchor"] = (c50 is not None and abs(c50 - 0.7677) <= 1e-4)
    detail["A136G-3"] = "G050 的 C=%s（须复现 P136-0F 的 0.7677，容差 1e-4）" % (
        "-" if c50 is None else "%.6f" % c50)

    G["A136G-4_positive_control"] = bool(by["BASE"]["diverged"]
                                         or by["BASE"]["steps_done"] < 600
                                         or not by["BASE"]["W_finite"])
    detail["A136G-4"] = "BASE steps=%d W_finite=%s" % (
        by["BASE"]["steps_done"], by["BASE"]["W_finite"])

    wok = (fr["w_calls"] == 0 and fr["w_move"] in (0, 0.0))
    for nm in ("G050", "G035"):
        wok = wok and by[nm]["w_calls"] > 0 and by[nm]["w_md5_changed"]
    G["A136G-5_write_witness"] = bool(wok)
    detail["A136G-5"] = "FROZEN w_calls=%d w_move=%s；G050/G035 w_calls=%d/%d md5变=%s/%s" % (
        fr["w_calls"], fr["w_move"], by["G050"]["w_calls"], by["G035"]["w_calls"],
        by["G050"]["w_md5_changed"], by["G035"]["w_md5_changed"])

    pre_ok = all(r["s90_pre"] is not None and abs(r["s90_pre"] - A0) <= 1e-6
                 for r in arms if r["arm"] != "BASE")
    id_ok = all(r["read_md5_matches_ref"] for r in arms)
    G["A136G-6_arm_identity"] = bool(pre_ok and id_ok)
    detail["A136G-6"] = "逐臂 S90_pre 与全局差≤1e-6：%s；read_md5 全等于参照：%s" % (pre_ok, id_ok)

    cap_ok = []
    for nm in ("G050", "G035"):
        u, want = by[nm]["u_max"], CAPS[nm]
        cap_ok.append(u is not None and abs(u - want) <= 1e-6)
    G["A136G-7_cap_binds"] = all(cap_ok)
    detail["A136G-7"] = "G050 u_max=%s（须 0.5）· G035 u_max=%s（须 0.35）" % (
        by["G050"]["u_max"], by["G035"]["u_max"])

    G["A136G-8_not_factorized"] = not any(d["factorized"].values())
    detail["A136G-8"] = "factorized=%s" % d["factorized"]

    print("\n===== Stage A =====", flush=True)
    for k in sorted(G):
        print("  %s %s：%s" % ("✓" if G[k] else "✗", k, detail[k.split("_")[0]]), flush=True)
    ok = all(G.values())
    print("\n  ★★ Stage A %s —— %s"
          % ("全过" if ok else "未全过",
             "可进正式轮" if ok else "本卡 CENSORED（不得进正式轮）"), flush=True)
    d["stage_a"] = {"asserts": G, "detail": detail, "all_pass": bool(ok)}
    pathlib.Path(OUT / "p136g_stageA.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return ok


def _flat(vals):
    return (max(vals) - min(vals)) <= TAU


def _monotone(vals):
    d = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    return all(x >= -TAU for x in d) or all(x <= TAU for x in d)


def agg():
    """卡片 §3 的 `V-*`（纯算术，不跑装置）。"""
    files = sorted(OUT.glob("p136g_seed*.json"))
    data = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        data[int(d["seed"])] = d
    if not data:
        print("  ✗ 无 p136g_seed*.json"); return 2
    print("  已载入 seed：%s" % sorted(data), flush=True)
    seeds = sorted(data)
    A0 = {s: data[s]["s90_pre_ref"] for s in seeds}

    per = {}                                  # per[seed][arm] = dict
    for s in seeds:
        per[s] = {r["arm"]: r for r in data[s]["arms"]}

    def ratio(s, arm, key):
        r = per[s].get(arm)
        if not r or r.get(key) is None or not r.get("A"):
            return None
        return r[key] / r["A"]

    # ---- V-0 正对照
    v0 = all(per[s].get("BASE") and (per[s]["BASE"]["diverged"]
             or per[s]["BASE"]["steps_done"] < 600
             or not per[s]["BASE"]["W_finite"]) for s in seeds)

    # ---- V-1 稳定性（受规范化臂 = CG 八档；FROZEN 无写不参与）
    bad = []
    for s in seeds:
        for nm in CG:
            r = per[s].get(nm)
            if not r:
                bad.append("%d/%s 缺" % (s, nm)); continue
            if r["diverged"] or r["steps_done"] != 600 or not r["W_finite"]:
                bad.append("%d/%s" % (s, nm))
    v1 = not bad

    # ---- V-2 恒等式（每 seed 都要成立）
    id_bad = []
    for s in seeds:
        rw = ratio(s, "FROZEN", "B"); rk = ratio(s, "FROZEN", "D"); rt = ratio(s, "FROZEN", "C")
        if rw is None or abs(rw - 1.0) > 1e-12:
            id_bad.append("%d:R_W=%s" % (s, rw))
        if rk is None or rt is None or abs(rk - rt) > 1e-12:
            id_bad.append("%d:R_kv/R_tot=%s/%s" % (s, rk, rt))
    v2 = not id_bad

    # ---- V-3 形状（每 seed）
    def shape_of(s):
        """返回 `(argmin 档序, 是否通过, 说明)`。卡片 §3.2：argmin 严格在 `2..7`
        且**左右两侧各自严格单调** —— 左侧须**严格递减**（向 argmin 靠近），
        右侧须**严格递增**。

        ★★ 首版此处两处错（`DEF-136G-001`/`002`）：
          ① 左侧判成**严格递增** —— 但 `y[:k+1]` 从索引 0 走到 argmin，本来就该递减
             ⇒ 任何合法的内部极小都会被判「非单峰」；
          ② `V-3` 只统计「argmin 存不存在」，**没有**统计每个 seed 是否真的通过单峰检验。
        """
        vals = [ratio(s, nm, "C") for nm in CG]
        if any(v is None for v in vals):
            return None, False, "缺读数"
        y = list(vals)
        k = min(range(len(y)), key=lambda i: y[i])
        if k == 0 or k == len(y) - 1:
            return k, False, "argmin 在边界（第 %d/%d 档）" % (k + 1, len(y))
        left, right = y[:k + 1], y[k:]
        lm = all(left[i + 1] < left[i] - TAU for i in range(len(left) - 1))   # 向 argmin 递减
        rm = all(right[i + 1] > right[i] + TAU for i in range(len(right) - 1))  # 离开 argmin 递增
        if not (lm and rm):
            return k, False, "argmin=%d/%d 但两侧非严格单峰（左递减 %s · 右递增 %s）" % (
                k + 1, len(y), lm, rm)
        return k, True, "argmin=%d/%d，两侧严格单峰" % (k + 1, len(y))

    shape = {s: shape_of(s) for s in seeds}
    ks = [shape[s][0] for s in seeds]
    ok3 = [shape[s][1] for s in seeds]
    v3 = all(ok3) if all(k is not None for k in ks) else None

    # ---- V-4 跨 seed：极差 ≤2 档 + 只报区间与离散度
    if all(k is not None for k in ks) and ks:
        spread = max(ks) - min(ks)
        v4a = spread <= 2
        lo, hi = min(ks), max(ks)
        interval = [CAPS[CG[lo]], CAPS[CG[hi]]]
        disp = (interval[1] / interval[0] - 1.0) if interval[0] > 0 else None
    else:
        spread, v4a, interval, disp = None, False, None, None

    # ---- V-5 / V-6（用每 seed 的 c* 档；跨 seed 不一致时逐 seed 报，取「全 seed 一致」为 PASS 条件）
    v5s, v6s = {}, {}
    for s in seeds:
        k = shape[s][0]
        if k is None:
            v5s[s] = v6s[s] = None; continue
        nm = CG[k]
        rw = ratio(s, nm, "B"); rk = ratio(s, nm, "D")
        v5s[s] = (rw is not None and rw < 1 - 1e-3)
        v6s[s] = (rk is not None and rk > 1 + 1e-3)
    v5 = all(v is True for v in v5s.values()) if all(v is not None for v in v5s.values()) else None
    v6 = all(v is True for v in v6s.values()) if all(v is not None for v in v6s.values()) else None

    # ---- §3.5 无损伤（同 seed 成对）
    harm = []
    for s in seeds:
        fr = per[s].get("FROZEN")
        if not fr or fr["loss_after"] is None:
            harm.append("%d/FROZEN 缺" % s); continue
        for nm in CG:
            r = per[s].get(nm)
            if not r or r["loss_after"] is None:
                harm.append("%d/%s 缺" % (s, nm)); continue
            if r["loss_after"] > fr["loss_after"] + 0.02:
                harm.append("%d/%s(%.4f>%.4f+0.02)" % (s, nm, r["loss_after"], fr["loss_after"]))
    v7 = not harm

    detail = {"V-0": "BASE 全部失效" if v0 else "BASE 未失效",
              "V-1": "CG 八档 × %d seed 全部 600 步且 W 有限" % len(seeds) if v1 else str(bad[:4]),
              "V-2": "恒等式逐位成立" if v2 else str(id_bad[:4]),
              "V-3": "；".join("%d: %s" % (s, shape[s][2]) for s in seeds),
              "V-4": ("极差 %s 档 ≤2 ⇒ u*∈[%s, %s]，离散度 %s"
                      % (spread, interval[0] if interval else "-",
                         interval[1] if interval else "-",
                         "%.4f" % disp if disp is not None else "-")),
              "V-5": "；".join("%d:%s" % (s, v) for s, v in sorted(v5s.items())),
              "V-6": "；".join("%d:%s" % (s, v) for s, v in sorted(v6s.items())),
              "V-7": "全部同 seed 成对不超阈" if v7 else str(harm[:4])}

    crit = {"V-0_positive_control": v0, "V-1_stability": v1, "V-2_identity": v2,
            "V-3_shape_interior_min": (v3 if ks else None),
            "V-4a_seed_spread": (v4a if ks else None),
            "V-5_write_improves_W": v5, "V-6_harm_from_kv": v6,
            "V-7_no_harm_loss": v7}

    print("\n===== 四格读数（R = 该格 / A） =====", flush=True)
    for s in seeds:
        print("seed=%d  A=%.6f" % (s, A0[s]), flush=True)
        print("  %-7s %-9s %-9s %-9s %-9s %-9s %-9s" %
              ("arm", "A", "B", "C", "D", "R_W", "R_kv"), flush=True)
        for nm in ["FROZEN"] + CG:
            r = per[s].get(nm)
            f = lambda v, fm="%.6f": (fm % v) if isinstance(v, (int, float)) and v == v else "-"
            print("  %-7s %-9s %-9s %-9s %-9s %-9s %-9s"
                  % (nm, f(r.get("A") if r else None), f(r.get("B") if r else None),
                     f(r.get("C") if r else None), f(r.get("D") if r else None),
                     f(ratio(s, nm, "B"), "%.5f"), f(ratio(s, nm, "D"), "%.5f")), flush=True)

    print("\n===== 判据 =====", flush=True)
    for k in sorted(crit):
        v = crit[k]
        tag = "从未被计算" if v is None else ("PASS" if v else "FAIL")
        print("  %-27s %s ｜%s" % (k, tag, detail.get(k.split("_")[0], "")), flush=True)

    trig = []
    if not v0: trig.append("正对照 `BASE` 未失效")
    if not v1: trig.append("受规范化臂发散/未走满 600 步：%s" % bad[:3])
    if not v2: trig.append("**恒等式被破** ⇒ `W_0` 或 `ref` 帧拿错，其余读数作废：%s" % id_bad[:3])
    if not v7: trig.append("损失比 FROZEN 差超过 0.02：%s" % harm[:3])
    if v3 is False:
        bnd = [s for s in seeds if shape[s][0] in (0, len(CG) - 1)]
        nst = [s for s in seeds if not shape[s][1] and s not in bnd]
        if bnd:
            trig.append("`R_tot(c)` argmin 落在 `CG` 边界：seed %s" % bnd)
        if nst:
            trig.append("`R_tot(c)` 非严格单峰：seed %s" % nst)
    if v4a is False:
        trig.append("seed 极差 %s 档 > 2" % spread)
    if v5 is False:
        trig.append("`R_W(c*) >= 1` ⇒ 「写有用」被否")
    if v6 is False:
        trig.append("`R_kv(c*) <= 1` ⇒ 「伤害由 (k,v) 承载」被否")

    missing = [k for k in ("V-3_shape_interior_min", "V-4a_seed_spread", "V-5_write_improves_W",
                           "V-6_harm_from_kv") if crit.get(k) is None]
    if missing:
        code, why = "C136G-CENSORED", "P0：%s 从未被计算" % missing
    elif trig:
        code, why = "C136G-FALSIFY", "；".join(trig)
    else:
        code, why = "C136G-SHAPE", "R_tot 有内部极小；写改善 W；伤害由 (k,v) 承载"

    print("\n  ★★ 判决：%s —— %s" % (code, why), flush=True)
    out = {"seeds": seeds, "A": A0, "crit": crit, "detail": detail,
           "argmin_k": {str(s): shape[s][0] for s in seeds},
           "shape_ok": {str(s): shape[s][1] for s in seeds},
           "u_interval": interval, "dispersion": disp, "verdict": code, "why": why}
    pathlib.Path(OUT / "p136g_agg.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136g_agg.json"), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--arms", default="FROZEN,BASE," + ",".join(CG))
    a = ap.parse_args()
    if a.agg:
        return agg()
    if a.stage_a:
        return 0 if stage_a() else 1
    names = [x.strip() for x in a.arms.split(",") if x.strip()]
    do_seed(a.seed, names, str(OUT / ("p136g_seed%d.json" % a.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)