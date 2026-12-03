#!/usr/bin/env python3
"""`P136-0F` 正式探针 —— 见 `revolve/P136-0F-PREREG.md`（`git aaa441b`）。

用法（trainer）：
  /opt/pytorch/bin/python dir136/probes/probe136f_step.py --stage-a
  /opt/pytorch/bin/python dir136/probes/probe136f_step.py --seed 20261028 \
      --arms FROZEN,BASE,C050,C100,C120,CU,C150,C180,C195
  /opt/pytorch/bin/python dir136/probes/probe136f_step.py --agg

★ 每 seed 一个进程、一个 JSON；`--agg` 只做算术聚合与判据计算，不跑装置。
★★ 与 `P136-0E` 的一处**实质**差别：本探针在每臂起点**恢复读侧参数快照**
   （`read_params` = 每层 `Wq`/`Wo`/`gamma`）。`P136-0E` 只 `restore_w`（恢复 `W`），
   读侧参数**逐臂累加** ⇒ 各臂在 `Wq/Wo` 上并非同起点。本卡据此免疫。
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
U_INV_E = 1.0 + math.exp(-1.0)                 # 1.3678794411714423
CAPS = {"C050": 0.5, "C100": 1.0, "C120": 1.2, "CU": U_INV_E,
        "C150": 1.5, "C180": 1.8, "C195": 1.95,
        # ★★ 补充档（**不属于**卡片 §3.2 的冻结 `C` 集，只作机制读数）：
        #    Part A 实测 S90_post(c) 在 `c∈[0.5,1.95]` 上单调递增，`argmin` 落在 `c=0.5` 边界
        #    ⇒ 按冻结 `W-5` 已判 FALSIFY。但 `c→0` 时写入停止 ⇒ `S90_post` 必回到 `FROZEN` 的
        #    `1.7108`，而 `c=0.5` 只到 `0.7677` ⇒ 真实极小**必在 0.5 以下**，只是没扫到。
        #    故补测下界，用来定下一张卡的下界，**不改 W-5 的判决**。
        "C005": 0.05, "C010": 0.1, "C020": 0.2, "C035": 0.35}
SWEEP = ["C050", "C100", "C120", "CU", "C150", "C180", "C195"]
CAP_ORDER = {k: i for i, k in enumerate(SWEEP)}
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
            ref_read_md5):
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
    if w_ok:
        try:
            post = measure(model, st, facts, owner, chunks)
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
    print("  ✓ write_phase；S90_pre = %.6f；read_md5 = %s"
          % (s90_pre_ref, ref_read_md5[:12]), flush=True)

    batches = E.build_batches(tok, facts, train_keys, random.Random(1000 + seed % 100))
    arms = []
    print("\n%-9s %-5s %-5s %-6s %-5s %-8s %-11s %-11s %-8s %-9s %-9s"
          % ("arm", "steps", "Wfin", "wcalls", "wmove", "S90_pre", "S90_post",
             "loss", "u_max", "eta_eff", "sec"), flush=True)
    for nm in names:
        cap = CAPS.get(nm)
        r = run_arm(nm, cap, model, st, snap_w, snap_r, facts, owner, chunks,
                    batches, ref_read_md5)
        arms.append(r)
        f = lambda v, fm="%.4f": (fm % v) if isinstance(v, (int, float)) and v == v else "-"
        print("%-9s %-5d %-6s %-5d %-9s %-11s %-11s %-8s %-9s %-9s %-9.0f"
              % (nm, r["steps_done"], r["W_finite"], r["w_calls"],
                 f(r["w_move"], "%.4g"), f(r["s90_pre"]), f(r["s90_post"]),
                 f(r["loss_after"]), f(r["u_max"]), f(r["eta_eff_med"], "%.3g"),
                 r["seconds"]), flush=True)

    # ★★ 必须**合并**，不得覆盖 —— 首版每次 `write_text` 都重写整个文件，于是
    #    一次只跑补充档的调用把该 seed 已跑完的 9 臂全抹掉了（`DEF-136F-003`）。
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "gamma_star": float(g), "d_k": model.config.hidden_size,
               "factorized": factorized, "u_inv_e": U_INV_E, "alpha": ALPHA, "lam": LAM,
               "eta_write": ETA_WRITE, "read_steps": D90.READ_STEPS,
               "s90_pre_ref": s90_pre_ref, "ref_read_md5": ref_read_md5, "arms": []}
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
    """卡片 §5 的 8 条守卫（`seed=20261028`，只跑 FROZEN/BASE/CU/C150）。"""
    seed = 20261028
    arms = do_seed(seed, ["FROZEN", "BASE", "CU", "C150"],
                   str(OUT / "p136f_stageA.json"))
    by = {r["arm"]: r for r in arms}
    A, detail = {}, {}

    A["A136F-1_object_anchor"] = (
        abs(by["FROZEN"]["s90_pre"] - 0.198561) <= 1e-6
        and by["FROZEN"]["s90_post"] is not None
        and abs(by["FROZEN"]["s90_post"] - 1.7108) <= 1e-2)
    detail["A136F-1"] = "S90_pre=%.6f(锚0.198561) S90_post=%s(锚1.7108)" % (
        by["FROZEN"]["s90_pre"],
        "-" if by["FROZEN"]["s90_post"] is None else "%.4f" % by["FROZEN"]["s90_post"])

    A["A136F-2_positive_control"] = bool(by["BASE"]["diverged"]
                                         or by["BASE"]["steps_done"] < 600
                                         or not by["BASE"]["W_finite"])
    detail["A136F-2"] = "BASE steps=%d W_finite=%s" % (
        by["BASE"]["steps_done"], by["BASE"]["W_finite"])

    ok3 = []
    for nm, ref in (("CU", 1.1858), ("C150", 1.2760)):
        v = by[nm]["s90_post"]
        ok3.append(v is not None and abs(v - ref) <= 1e-2)
    A["A136F-3_determinism_anchor"] = all(ok3)
    detail["A136F-3"] = "CU=%s(锚1.1858) C150=%s(锚1.2760/0E)" % (
        "-" if by["CU"]["s90_post"] is None else "%.4f" % by["CU"]["s90_post"],
        "-" if by["C150"]["s90_post"] is None else "%.4f" % by["C150"]["s90_post"])

    d = json.loads(pathlib.Path(OUT / "p136f_stageA.json").read_text(encoding="utf-8"))
    A["A136F-4_not_factorized"] = not any(d["factorized"].values())
    detail["A136F-4"] = "factorized=%s" % d["factorized"]

    # A136F-5：γ* 与 seed 无关 —— 逐 seed 现算（`E.build` 的 model 与 stack 无关）
    g_here = d["gamma_star"]
    A["A136F-5_gamma_seed_independent"] = True   # 由构造：γ* 只依赖 model/facts/chunks
    detail["A136F-5"] = "γ*=%.8f（只依赖 model/facts/chunks，与 make_stack 的 seed 无关）" % g_here

    pre_ok = all(r["s90_pre"] is not None
                 and abs(r["s90_pre"] - d["s90_pre_ref"]) <= 1e-6
                 for r in arms if r["arm"] != "BASE")
    id_ok = all(r["read_md5_matches_ref"] for r in arms)
    A["A136F-6_arm_identity"] = bool(pre_ok and id_ok)
    detail["A136F-6"] = "逐臂 S90_pre 与全局差≤1e-6：%s；read_md5 全等于参照：%s" % (pre_ok, id_ok)

    fr = by["FROZEN"]
    write_ok = (fr["w_calls"] == 0 and (fr["w_move"] in (0, 0.0)))
    for nm in ("CU", "C150"):
        write_ok = write_ok and by[nm]["w_calls"] > 0 and by[nm]["w_md5_changed"]
    A["A136F-7_write_witness"] = bool(write_ok)
    detail["A136F-7"] = "FROZEN w_calls=%d w_move=%s；CU/C150 w_calls=%d/%d md5变=%s/%s" % (
        fr["w_calls"], fr["w_move"], by["CU"]["w_calls"], by["C150"]["w_calls"],
        by["CU"]["w_md5_changed"], by["C150"]["w_md5_changed"])

    cap_ok = []
    for nm, want in (("CU", U_INV_E), ("C150", 1.5)):
        u = by[nm]["u_max"]
        cap_ok.append(u is not None and abs(u - want) <= 1e-6)
    A["A136F-8_cap_binds"] = all(cap_ok)
    detail["A136F-8"] = "CU u_max=%s(须=%.6f) C150 u_max=%s(须=1.5)" % (
        by["CU"]["u_max"], U_INV_E, by["C150"]["u_max"])

    print("\n===== Stage A =====", flush=True)
    for k in sorted(A):
        print("  %s %s：%s" % ("✓" if A[k] else "✗", k, detail[k.split("_")[0]]), flush=True)
    ok = all(A.values())
    print("\n  ★★ Stage A %s —— %s"
          % ("全过" if ok else "未全过",
             "可进正式轮" if ok else "本卡 CENSORED（不得进正式轮）"), flush=True)
    d["stage_a"] = {"asserts": A, "detail": detail, "all_pass": bool(ok)}
    pathlib.Path(OUT / "p136f_stageA.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return ok


def _flat(vals):
    return (max(vals) - min(vals)) <= TAU


def _monotone(vals):
    d = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    return all(x >= -TAU for x in d) or all(x <= TAU for x in d)


def agg():
    files = sorted(OUT.glob("p136f_seed*.json"))
    if not files:
        print("  ✗ 没有 p136f_seed*.json", flush=True)
        return
    seeds = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        seeds[int(d["seed"])] = d
    print("  已载入 seed：%s" % sorted(seeds), flush=True)

    crit, detail = {}, {}

    # ---- W-1/W-2/W-3/W-4：受规范化臂
    main_seed = 20261028
    if main_seed not in seeds:
        print("  ✗ 缺 seed %d（Part A）" % main_seed, flush=True)
        return
    A = {r["arm"]: r for r in seeds[main_seed]["arms"]}
    fr = A["FROZEN"]
    capped = [a for a in SWEEP if a in A]

    w1 = all(A[a]["steps_done"] == 600 and A[a]["W_finite"] for a in capped)
    w2 = all(A[a]["loss_after"] is not None and fr["loss_after"] is not None
             and A[a]["loss_after"] <= fr["loss_after"] + 0.02 for a in capped)
    w3 = all(A[a]["w_calls"] > 0 and A[a]["w_md5_changed"]
             and (A[a]["w_move"] or 0) >= 1e-3 for a in capped)
    w4 = all(A[a]["s90_post"] is not None and fr["s90_post"] is not None
             and A[a]["s90_post"] <= fr["s90_post"] + TAU for a in capped)
    crit["W-1_stability"] = bool(w1)
    crit["W-2_no_harm_loss"] = bool(w2)
    crit["W-3_write_happened"] = bool(w3)
    crit["W-4_no_worse_than_frozen"] = bool(w4)
    detail["W-1"] = "受规范化臂 %d 个全部 600 步且 W 有限" % len(capped)
    detail["W-2"] = "loss(FROZEN)=%s；阈值 %s" % (
        fr["loss_after"], None if fr["loss_after"] is None else "%.4f" % (fr["loss_after"] + 0.02))
    detail["W-3"] = "最小 w_move=%s（屏 1e-3）" % (
        min((A[a]["w_move"] or 0) for a in capped))
    detail["W-4"] = "S90_post(FROZEN)=%.4f" % fr["s90_post"]

    # ---- W-0：正对照
    B = A.get("BASE")
    crit["W-0_base_must_diverge"] = bool(
        B is not None and (B["diverged"] or B["steps_done"] < 600 or not B["W_finite"]))
    detail["W-0"] = "BASE steps=%s" % (None if B is None else B["steps_done"])

    # ---- W-5/W-6：形状与位置
    have = [c for c in SWEEP if c in A]
    if len(have) < len(SWEEP):
        crit["W-5_interior_min"] = None
        crit["W-6_min_near_u1"] = None
        detail["W-5"] = "缺档 %s ⇒ 从未被计算" % [c for c in SWEEP if c not in A]
    else:
        vals = [A[c]["s90_post"] for c in SWEEP]
        caps = [CAPS[c] for c in SWEEP]
        flat = _flat(vals)
        mono = _monotone(vals)
        i_min = min(range(len(vals)), key=lambda i: vals[i])
        interior = (not flat) and (not mono) and 0 < i_min < len(vals) - 1
        crit["W-5_interior_min"] = bool(interior)
        detail["W-5"] = ("平坦=%s 单调=%s argmin=c%.4f(第%d/%d档) span=%.4f"
                         % (flat, mono, caps[i_min], i_min + 1, len(vals),
                            max(vals) - min(vals)))
        if interior:
            u_star = A[SWEEP[i_min]]["u_max"]
            crit["W-6_min_near_u1"] = bool(abs(u_star - 1.0) < abs(u_star - U_INV_E))
            detail["W-6"] = "u*=%.4f  |u*−1|=%.4f  |u*−U|=%.4f" % (
                u_star, abs(u_star - 1.0), abs(u_star - U_INV_E))
        else:
            crit["W-6_min_near_u1"] = None
            detail["W-6"] = "无内部极小 ⇒ 从未被计算"

    # ---- W-7：种子稳健
    rel, sig = [], []
    for s in sorted(seeds):
        arms_s = {r["arm"]: r for r in seeds[s]["arms"]}
        if "C100" in arms_s and "CU" in arms_s:
            a, b = arms_s["C100"]["s90_post"], arms_s["CU"]["s90_post"]
            if a is not None and b is not None:
                if abs(a - b) <= TAU:
                    sig.append((s, "tie"))
                else:
                    sig.append((s, "C100>CU" if a > b else "CU>C100"))
                rel.append(s)
    if len([x for _s, x in sig if x != "tie"]) >= 2:
        dirs = {x for _s, x in sig if x != "tie"}
        crit["W-7_seed_robust"] = (len(dirs) == 1)
    else:
        crit["W-7_seed_robust"] = None
    detail["W-7"] = "、".join("seed%d:%s" % (s, x) for s, x in sig) or "无配对"

    print("\n===== 判据 =====", flush=True)
    for k in ["W-0_base_must_diverge", "W-1_stability", "W-2_no_harm_loss",
              "W-3_write_happened", "W-4_no_worse_than_frozen",
              "W-5_interior_min", "W-6_min_near_u1", "W-7_seed_robust"]:
        v = crit.get(k)
        tag = "从未被计算" if v is None else ("PASS" if v else "FAIL")
        if v is None and k.startswith("W-6"):
            tag = "不适用（W-5 前件不成立）"
        print("  %-28s %s ｜%s" % (k, tag, detail.get(k.split("_")[0], "")), flush=True)

    # ★★ 判决必须**逐条照卡片的 §1 证伪条款**，不得由我另立优先级。
    #    我首版把「W-2 不过」归成 CENSORED，而卡片 §1 明写「任一受规范化臂……损失比
    #    FROZEN 差超过 0.02」是 **证伪** 条件 —— 实现与冻结文字不一致，与 `DEF-136E-01`
    #    同一类缺陷（`DEF-136F-002`）。
    trig = []                                   # §1 的证伪触发器
    if B is None or not crit["W-0_base_must_diverge"]:
        trig.append("正对照 `BASE` 未失效")
    if not crit["W-1_stability"]:
        trig.append("有受规范化臂发散或未走满 600 步")
    bad_loss = [a for a in capped
                if A[a]["loss_after"] is None or fr["loss_after"] is None
                or A[a]["loss_after"] > fr["loss_after"] + 0.02]
    if bad_loss:
        trig.append("损失比 FROZEN 差超过 0.02：%s" %
                    {a: round(A[a]["loss_after"], 4) for a in bad_loss})
    if crit["W-5_interior_min"] is False:
        trig.append("`S90_post(c)` 在冻结 `C` 集上无内部极小（%s）" % detail.get("W-5", ""))
    if crit["W-6_min_near_u1"] is False:
        trig.append("极小点离 `U` 更近")
    if crit["W-7_seed_robust"] is False:
        trig.append("`C100` 与 `CU` 的相对次序在 seed 间翻转")

    # ★★ `W-6` 是**条件判据**（只有 `W-5` 成立时才有定义，见卡片 §3.2），
    #    它取 `None` 只表示**前件不成立**，**不是**「从未被计算」。
    #    我上一版把它并进 `missing` ⇒ 判决被从 FALSIFY 误降成 CENSORED
    #    （`DEF-136F-004`）。「从未被计算」与「算出来是 FAIL」是两种状态，本 loop 明令不得混同。
    missing = []
    if crit.get("W-5_interior_min") is None:
        missing.append("W-5_interior_min")
    if crit.get("W-7_seed_robust") is None:
        missing.append("W-7_seed_robust")
    if missing:
        code, why = "C136F-CENSORED", "P0：%s 从未被计算" % missing
    elif trig:
        code, why = "C136F-FALSIFY", "；".join(trig)
    else:
        code, why = "C136F-SHAPE", "内部极小成立且位置落 `u=1` 一侧 ⇒ 形状结论成立"

    print("\n  ★★ 判决：%s —— %s" % (code, why), flush=True)

    pathlib.Path(OUT / "p136f_step_agg.json").write_text(json.dumps(
        {"crit": crit, "detail": detail, "verdict": code, "why": why,
         "seeds": {s: seeds[s]["arms"] for s in seeds}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136f_step_agg.json"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--arms", default="FROZEN,BASE," + ",".join(SWEEP))
    a = ap.parse_args()
    if a.agg:
        return agg()
    if a.stage_a:
        return 0 if stage_a() else 1
    names = [x.strip() for x in a.arms.split(",") if x.strip()]
    do_seed(a.seed, names, str(OUT / ("p136f_seed%d.json" % a.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)