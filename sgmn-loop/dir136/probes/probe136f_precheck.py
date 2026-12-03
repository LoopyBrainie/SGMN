#!/usr/bin/env python3
"""`P136-0F-a` 结构核（**开卡前置诊断**，非卡、无判据、无判决）

目的三条，全部为「先量清测量对象与阈值可达性，再冻结卡片」：

  ① 核实 `S90_pre` 与 `S90_post` 在本装置上到底是哪两个时刻的量。
     归档 `P136-0-STRUCTURE-CORE.md` §2 认定：`0.1999` 是**训练前**（`write_phase` 之后、
     读出训练之前）的量，`1.7108` 是**训练后**的量，且「`READ_STEPS 0→1` 就完成 87% 的崩落」。
     `P136-0F` 的任务行却把判据写成 `Z-3: S90post ≤ 0.1999` —— 若上述认定在本装置上也成立，
     该阈值对**任何**写规则都**不可达**（崩落由读出训练诱导，不由写规则决定），
     属 `A91-32` 同型缺陷（阈值在本原语上数学不可达）。本探针负责**判定这一点**。

  ② 给出 `S90_post` 的**可达**参照值：`FROZEN`（全程不写）在本装置上的 `S90_post`
     （`P136-0E` 已得 `1.7108`，此处作独立复现），作为「写入不得把可寻址性弄得比不写更差」
     的锚。

  ③ 试算 `P136-0F` 要冻结的**零自由常数**步长规则是否可能成立：
     `η' = min(η, U/(α‖k‖²+λ))`，`U = 1 + 1/e`。
     ★ 推导（不是拍的）：沿当前 `k` 的那个方向，递推乘子是 `1 − η'(α‖k‖²+λ)`
     （`P136-0D` §1：`kkᵀ` 只有一个非零特征值）。令 `u = η'(α‖k‖²+λ)`，
     要求**每步收缩不差于 `1/e`**，即 `|1−u| ≤ 1/e` ⇒ `u ≤ 1 + 1/e ≈ 1.367879`。
     上界只在 `u>1` 时起作用；`u<1` 时 `|1−u|<1` 自动满足，故**不抬高** `η`。
     ⇒ 除 `e` 之外**零自由常数**（对照 `P136-0E` 的 `C_ETA=1.5` 是拍的）。

★ 本探针**不产证据行**、**不改任何冻结判据**、**不做判决**。产物是 `revolve/P136-0F-a-PRECHECK.md`。

运行（trainer）：`/opt/pytorch/bin/python dir136/probes/probe136f_precheck.py`
"""
import json
import math
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "dir90", ROOT / "dir135", ROOT):
    sys.path.insert(0, str(_p))

import R1_task90 as D90                                        # noqa: E402
import sgmn_module                                             # noqa: E402

OUT = ROOT / "dir136" / "out"
PROBES = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROBES))
import probe136e_norm as E                                     # noqa: E402

SEED = E.SEED
RHO = E.RHO

# ★ 派生的步长上界（零自由常数）
U_INV_E = 1.0 + math.exp(-1.0)      # 1.3678794411714423

ARM = {"name": "-", "rule": None}
LOG = []
_ORIG_WRITE = sgmn_module.LayerMem.write


def _write_rule(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` 同序；只改 `η`（不夹 `k`、不改 `k`）。

    规则：
      None      —— 不规范化（`BASE`）
      "eta15"   —— `η' = min(η, 1.5/‖k‖²)`（`P136-0E` ①，`c=1.5` 是**拍的**）
      "inv_e"   —— `η' = min(η, U/(α‖k‖²+λ))`，`U = 1+1/e`（**零自由常数**）
    """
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

    rule = ARM["rule"]
    eta_eff = float(self.eta)
    denom = float(self.alpha) * k_sq_pre + float(self.lam)
    if rule == "eta15":
        if k_sq_pre > 0 and math.isfinite(k_sq_pre):
            eta_eff = min(float(self.eta), 1.5 / k_sq_pre)
    elif rule == "inv_e":
        if denom > 0 and math.isfinite(denom):
            eta_eff = min(float(self.eta), U_INV_E / denom)
    elif rule is not None:
        raise ValueError("unknown rule %r" % (rule,))

    k_sq = float((k ** 2).sum())
    rms_out = math.sqrt(k_sq / max(k.numel(), 1))

    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)

    self.write_calls += 1
    self.last_k_sq = k_sq
    u = eta_eff * denom                       # ★ 实测乘子参数
    LOG.append({"arm": ARM["name"], "rule": rule, "step": self.steps,
                "layer": getattr(self, "_li", -1),
                "eta": float(self.eta), "eta_eff": eta_eff,
                "k_sq_pre": k_sq_pre, "rms_in": rms_in, "rms_out": rms_out,
                "u": u, "contraction": 1.0 - u,
                "G_max": float(G.abs().max()),
                "finite": bool(torch.isfinite(k).all() and torch.isfinite(v).all()
                               and torch.isfinite(G).all())})

    with torch.no_grad():
        if self.use_factorized:
            self.U.copy_(self.U - eta_eff * (G @ self.V))
            self.V.copy_(self.V - eta_eff * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - eta_eff * G).detach().requires_grad_(True)
    self.steps += 1


def s90(model, st, facts, owner, chunks):
    med, _ = D90.storage_diag(model, st, facts, owner, chunks)
    return float(med)


def run_arm(name, mode, rule, model, st, snap, facts, owner, chunks, batches,
            read_steps, measure_pre=False):
    """一臂。

    ★★ `mode` 是**实质**区分，不是装饰 —— 我第一版把 `FROZEN` 与 `BASE` 都写成
      `rule=None`，两者因此都进了「原文写」分支 ⇒ **两臂都没写**，`BASE` 变成第二个
      `FROZEN`（`S90_post` 都是 `1.7108`）。而 `P136-0E` 的 `BASE` 是**规范化探针 +
      不规范化**，在第 `9` 步发散。故必须显式区分：
        "frozen" —— 原文写（autograd 下不生效）⇒ `W` 冻结在 `write_phase` 之后的值；
        "probe"  —— 装 `_write_rule`，`rule` 决定 `η`（`None` 即不规范化 = `P136-0E` 的 `BASE`）。
    """
    ARM.update({"name": name, "rule": rule})
    n_before = len(LOG)
    D90.READ_STEPS = int(read_steps)
    for m in st.mems.values():
        m.lam = float(D90.LAM)
        m.eta = float(D90.ETA_WRITE)
        m.no_write = False
    E.restore_w(st, snap)
    wc_before = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values())
    md5w_before = E.md5_w(st)

    pre = None
    if measure_pre:
        for m in st.mems.values():
            m.no_write = True
        pre = s90(model, st, facts, owner, chunks)
        for m in st.mems.values():
            m.no_write = False
        E.restore_w(st, snap)            # ★ 撤销量 S90 期间 prev_hs 的漂移

    if mode == "probe":
        sgmn_module.LayerMem.write = _write_rule
    else:
        sgmn_module.LayerMem.write = _ORIG_WRITE     # ★ 原文写（autograd 下不生效）
    try:
        losses, viol, diverged = E._train(model, st, batches)
    except Exception as e:                         # noqa: BLE001 —— 只记录
        losses, viol, diverged = [], -1, True
        print("    ! 异常 %s: %s" % (name, e), flush=True)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE

    steps_done = len(losses)
    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    # ★★ 写是否**真的**发生 —— 上一版缺这个见证，才让 `BASE` 冒充成 `FROZEN` 而没被当场发现
    write_calls = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values()) - wc_before
    md5_w_changed = (E.md5_w(st) != md5w_before)
    try:
        wmv = float(E.w_move(st, snap))
    except Exception:                        # noqa: BLE001
        wmv = None

    post = None
    try:
        for m in st.mems.values():
            m.no_write = True
        post = s90(model, st, facts, owner, chunks)
    finally:
        for m in st.mems.values():
            m.no_write = False

    recs = LOG[n_before:]
    us = sorted(r["u"] for r in recs) if recs else []
    return {"arm": name, "mode": mode, "rule": rule, "read_steps": int(read_steps),
            "steps_done": steps_done, "diverged": bool(diverged), "W_finite": w_ok,
            "s90_pre": pre, "s90_post": post,
            "write_calls": write_calls, "md5_w_changed": bool(md5_w_changed),
            "w_move": wmv, "n_writes": len(recs),
            "u_max": (us[-1] if us else None),
            "u_med": (us[len(us) // 2] if us else None),
            "contract_absmax": (max(abs(r["contraction"]) for r in recs) if recs else None),
            "rms_in_med": (sorted(r["rms_in"] for r in recs)[len(recs) // 2] if recs else None),
            "eta_eff_med": (sorted(r["eta_eff"] for r in recs)[len(recs) // 2] if recs else None),
            "G_max": (max(r["G_max"] for r in recs) if recs else None),
            "loss_last": (losses[-1] if losses else None),
            "violations": viol}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "p136f_precheck.json"))
    a = ap.parse_args()

    tok, model, facts, chunks, owner, train_keys = E.build()
    d_k = model.config.hidden_size
    g = E.gamma_star(model, facts, chunks, {})
    print("d_k=%d  γ*=%.8f  SEED=%d  ALPHA=%g  LAM=%g  ETA_WRITE=%.3g  U=1+1/e=%.9f"
          % (d_k, g, SEED, D90.ALPHA, D90.LAM, D90.ETA_WRITE, U_INV_E), flush=True)

    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    for _li, _m in st.mems.items():
        _m._li = _li

    D90.write_phase(model, st, chunks)
    snap = E.snapshot_w(st)
    print("  ✓ write_phase 完成", flush=True)

    batches = E.build_batches(tok, facts, train_keys, __import__("random").Random(1000 + SEED % 100))

    # ★ `S90_pre`：write_phase 之后、读出训练之前 —— 全臂共用同一个起点
    for m in st.mems.values():
        m.no_write = True
    s90_pre_ref = s90(model, st, facts, owner, chunks)
    for m in st.mems.values():
        m.no_write = False
    E.restore_w(st, snap)
    print("  ★ S90_pre（write_phase 之后、训练之前）= %.6f" % s90_pre_ref, flush=True)

    print("\n===== 臂 =====", flush=True)
    arms = []
    # ③ 零训练对照：必须与 S90_pre 逐位相同（容差 1e-9）
    arms.append(run_arm("ZERO_TRAIN", "frozen", None, model, st, snap, facts, owner, chunks,
                        batches, read_steps=0))
    # 一步训练：崩落是否在本装置上也在第 1 步完成
    arms.append(run_arm("ONE_STEP", "frozen", None, model, st, snap, facts, owner, chunks,
                        batches, read_steps=1))
    # ① FROZEN 锚（600 步、全程不写）
    arms.append(run_arm("FROZEN", "frozen", None, model, st, snap, facts, owner, chunks,
                        batches, read_steps=600))
    # ② 未规范化写（应复现 9 步失效）
    arms.append(run_arm("BASE", "probe", None, model, st, snap, facts, owner, chunks,
                        batches, read_steps=600))
    # ④ P136-0E ① 的连续锚（c=1.5，拍出来的）
    arms.append(run_arm("ETA15", "probe", "eta15", model, st, snap, facts, owner, chunks,
                        batches, read_steps=600))
    # ⑤ 本卡候选：零自由常数
    arms.append(run_arm("INV_E", "probe", "inv_e", model, st, snap, facts, owner, chunks,
                        batches, read_steps=600))

    print("\n%-11s %-7s %-6s %-5s %-5s %-6s %-11s %-11s %-6s %-8s %-9s %-9s"
          % ("arm", "mode", "rule", "rstep", "done", "Wfin", "S90_pre", "S90_post",
             "wcalls", "w_move", "u_max", "eta_eff"), flush=True)
    for r in arms:
        f = lambda v, fm="%.4f": (fm % v) if isinstance(v, (int, float)) and v == v else "-"
        print("%-11s %-7s %-6s %-5d %-5d %-6s %-11s %-11s %-6d %-8s %-9s %-9s"
              % (r["arm"], r["mode"], str(r["rule"]), r["read_steps"], r["steps_done"],
                 r["W_finite"], f(r["s90_pre"]), f(r["s90_post"]),
                 r["write_calls"], f(r["w_move"], "%.4g"),
                 f(r["u_max"]), f(r["eta_eff_med"], "%.3g")), flush=True)

    # ---- 三条结构结论（诊断，非判据）
    z = next(r for r in arms if r["arm"] == "ZERO_TRAIN")
    one = next(r for r in arms if r["arm"] == "ONE_STEP")
    fr = next(r for r in arms if r["arm"] == "FROZEN")
    con = {
        "S90_pre_ref": s90_pre_ref,
        "zero_train_matches_pre": (abs((z["s90_post"] or 0) - s90_pre_ref) <= 1e-9),
        "one_step_collapse": one["s90_post"],
        "one_step_frac_of_saturation": (None if not fr["s90_post"] else
                                        (one["s90_post"] - s90_pre_ref)
                                        / (fr["s90_post"] - s90_pre_ref)),
        "frozen_s90_post": fr["s90_post"],
        "S90post_le_01999_reachable_by_any_rule": False,   # 下面据实填
    }
    # ★ 可达性判定：若「一步即完成大部分崩落」成立，则 0.1999 对任何写规则都不可达
    con["S90post_le_01999_reachable_by_any_rule"] = not (
        con["zero_train_matches_pre"]
        and con["one_step_frac_of_saturation"] is not None
        and con["one_step_frac_of_saturation"] > 0.5)

    print("\n===== 结构结论（诊断，非判据）=====", flush=True)
    print("  ① 零训练对照与 S90_pre 逐位相同：%s（差=%.2e）"
          % (con["zero_train_matches_pre"],
             abs((z["s90_post"] or 0) - s90_pre_ref)), flush=True)
    print("  ② 一步训练的崩落占饱和值比例：%s"
          % ("-" if con["one_step_frac_of_saturation"] is None
             else "%.4f" % con["one_step_frac_of_saturation"]), flush=True)
    print("  ③ FROZEN 的 S90_post（可达参照）：%.4f" % con["frozen_s90_post"], flush=True)
    print("  ④ ⇒ 任务行所写 `Z-3: S90post ≤ 0.1999` 对任何写规则可达：%s"
          % con["S90post_le_01999_reachable_by_any_rule"], flush=True)
    print("  ⑤ 候选零常数规则 INV_E：steps=%d W_finite=%s S90_post=%s"
          % (next(r for r in arms if r["arm"] == "INV_E")["steps_done"],
             next(r for r in arms if r["arm"] == "INV_E")["W_finite"],
             next(r for r in arms if r["arm"] == "INV_E")["s90_post"]), flush=True)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(
        json.dumps({"d_k": d_k, "gamma_star": float(g), "seed": SEED,
                    "u_inv_e": U_INV_E, "alpha": D90.ALPHA, "lam": D90.LAM,
                    "eta_write": D90.ETA_WRITE, "arms": arms, "concl": con},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ✓ 读数 → %s" % a.out, flush=True)


if __name__ == "__main__":
    main()