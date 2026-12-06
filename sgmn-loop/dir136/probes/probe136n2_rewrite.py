#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe136n2_rewrite.py —— `P136-0N2`：稳定步长后重建写，能否救 `S90_post`（五臂）。

## 与 `probe136n_rewrite.py` 的关系（Round standard §2）

装置构造（`build()`）、`γ*` 求解、`S90` 官方口径（`D90.storage_diag`）、字段名**逐字沿用**；
**只改三处**（正好对应 `revolve/P136-0N-PREREG-REV1.2.md` §2 的三项）：

1. **`NaN` 感知聚合**（`DEF-389-01`）：上一轮的 `max(wmove.values())` 在
   `{'8': 9.5e-04, '12': nan, '16': nan}` 上返回 **`9.5e-04`**（`nan > best` 恒 `False`），
   把第 `12`/`16` 层的 `NaN` 静默吞掉。本轮全部改走 `nanmax_strict`，并加夹具 `A-N11`。
2. **`N-3` 用真口径**（`P136-0B-REPORT.md` §1.2）：同一批 16×4 候选，训练前 `mb` / 训练后 `ma`。
3. **稳定步长臂**（替代被撤销的 `a2_loose`）：`eta_li = min(eta, TARGET/(alpha·k_sq_max_li))`，
   `TARGET=0.5` 冻结；`eta_li` **只依赖 `‖k‖²`，不看 `S90`** ⇒ 不构成结局依赖选择。

## 已定位的机制候选（`REV1.2` §1，可测不猜）

`LayerMem.write`：`G = alpha·outer(Wk−v, k) + lam·(W−W0)`，`W ← W − eta·G`
⇒ 沿 `k` 的单步收缩因子 `1 − eta·alpha·‖k‖²`，收敛需 `0 < eta·alpha·‖k‖² < 2`。
装置 `alpha=1.0`、`eta=3e-5` ⇒ 需 `‖k‖² < 66667`。**训练后 `‖k‖²` 若越界 ⇒ 发散**。

用法（在 trainer 上）：
  /opt/pytorch/bin/python dir136/probes/probe136n2_rewrite.py
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_HERE = pathlib.Path(__file__).resolve().parent
_D136 = _HERE.parent
_ROOT = _D136.parent
sys.path.insert(0, str(_ROOT / "dir135"))
sys.path.insert(0, str(_ROOT / "dir90"))
sys.path.insert(0, str(_ROOT))

import R1_task135 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402

OUT = _D136 / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT
R.OUT = OUT

# ---------------------------------------------------------------- 冻结常量（REV1.2 §2/§3）
RHO = 0.2966
SEED = 20261028
S90_GATE = 0.5            # ★ 与 REV1.0/1.1 同值，一字不改
LOSS_RATIO = 0.5          # N-3a
MB_ANCHOR = 3.0873        # N-3a / A-N12 归档锚（P136-0B §1.2）
MB_TOL = 0.05
TARGET = 0.5              # ★ 稳定步长目标收缩量 eta·alpha·k² = 0.5（冻结）
BASE_ANCHOR_MIN = 1.5     # N-1
ARMS = ("base", "a2_repass", "a2_reset", "a2_stable_repass", "a2_stable_reset")
MAIN_ARMS = ("a2_stable_repass", "a2_stable_reset")


def nanmax_strict(xs):
    """★ `DEF-389-01` 修正：`max()` 会静默吞 `NaN`（`nan > best` 恒 `False`）。

    本函数：任一分量非有限（`nan`/`inf`）⇒ 返回 `nan`。`A-N11` 用 `[9.5e-04, nan]` 钉住它。
    """
    vals = list(xs)
    if not vals:
        return None
    if any(v is None for v in vals):
        return None
    if not all(math.isfinite(float(v)) for v in vals):
        return float("nan")
    return max(float(v) for v in vals)


def build():
    """★ 逐字沿用 `probe136a_wtrack.py::build()`（`Random(777)` 定 `train_keys`）。

    ★ 为什么必须沿用：`TRAIN_KEYS` 在多个 seed 下**逐位相同**（`build()` 不收 seed、
      事实用 `Random(9091)`、置换用 `Random(777)`）—— `P136-0K5` 已证的坑。
    """
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]
    print("事实 %d；块 %d×%d；train_keys=%d；READ_STEPS=%d"
          % (len(facts), len(chunks), D90.CHUNK, len(train_keys), D90.READ_STEPS), flush=True)
    return tok, model, facts, chunks, owner, train_keys


def make_batches(tok, facts, train_keys, seed):
    """★ 逐字复制 `D90.train_read_task` 开头的批构造（同一 `Random(1000+seed%100)`）。

    ★ 为何必须逐字：`P136-0B` §1.2 的 `mb=3.0873` 是在**这批**上量的；换构造即换被测量。
    """
    rng = random.Random(1000 + seed % 100)
    batches = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        batches.append((f["prompt_ids"], ids, cands.index(f["val"])))
    return batches


def measure_ce(model, st, batches):
    """真口径：全 16 条训练批 ×4 候选的平均 CE + 4 选 1 准确率（`no_write`，`no_grad`）。"""
    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    tot, hit, n = 0.0, 0, 0
    try:
        with torch.no_grad():
            for prompt_ids, ids, tgt in batches:
                P = len(prompt_ids)
                seq = torch.tensor([prompt_ids + [c] for c in ids],
                                   dtype=torch.long, device=D90.DEV)
                lg = model(input_ids=seq).logits.float()
                idx = torch.arange(len(ids), device=D90.DEV)
                pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
                tot += float(F.cross_entropy(pick, torch.tensor([tgt], device=D90.DEV)))
                hit += int(int(pick.argmax(dim=1).item()) == int(tgt))
                n += 1
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]
    return (tot / n if n else None), (hit / n if n else None)


def k_sq_probe(model, st, chunks):
    """训练后逐层 `max ‖k‖²`。★ `k` 只由 `prev_hs` 与 `Pk` 决定，**与 `W` 无关**。

    故逐块恢复 `W` 快照不影响 `k`，但能阻止探针本身把 `W` 推到发散。
    `last_k_sq` 由装置在 `write()` 内记录（`rev 1.3`「仅诊断用，不改任何行为」）。
    """
    snap = {li: D90.W_of(m).clone() for li, m in st.mems.items()}
    saved = {li: m.no_write for li, m in st.mems.items()}
    acc = {li: 0.0 for li in st.mems}
    for m in st.mems.values():
        m.no_write = False
    try:
        with torch.no_grad():
            for ids in chunks:
                model(input_ids=ids.to(D90.DEV))
                for li, m in st.mems.items():
                    acc[li] = max(acc[li], float(m.last_k_sq))
                for li, m in st.mems.items():
                    m.Wfull.copy_(snap[li])          # 阻断探针自身造成的 W 漂移
    finally:
        with torch.no_grad():                    # ★ 还原在 no_grad 外会触发 leaf-inplace 错误
            for li, m in st.mems.items():
                m.no_write = saved[li]
                m.Wfull.copy_(snap[li])          # 严格还原
    return acc


def s90_diag(model, st, facts, owner, chunks):
    """官方 `S90` + **逐层**诊断（`v_norm_min`），并断言分事实误差与官方逐位一致（`A-N10`）。"""
    med, per_off = D90.storage_diag(model, st, facts, owner, chunks)

    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    per, vnorm = {}, {}
    try:
        with torch.no_grad():
            for fi in range(len(facts)):
                ci = owner.index(fi) + 1
                model(input_ids=chunks[ci].to(D90.DEV))
                errs, vn = {}, {}
                for li, m in st.mems.items():
                    hs = st._hs_in[li]
                    pf = hs.reshape(-1, hs.shape[-1])
                    hf = hs.reshape(-1, hs.shape[-1])
                    k = ((pf @ m.Pk).mean(dim=0)) * m.pk_scale
                    v = (hf @ m.Pv).mean(dim=0)
                    pred = D90.W_of(m) @ k
                    errs[li] = float((pred - v).norm() / max(float(v.norm()), 1e-30))
                    vn[li] = float(v.norm())
                per[fi], vnorm[fi] = errs, vn
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]

    # A-N10：复刻必须逐位命中官方分事实读数
    mism = []
    for fi in per:
        for li in per[fi]:
            a, b = per[fi][li], per_off[fi][li]
            if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-12):
                mism.append((fi, li, a, b))

    layers = sorted({li for e in per.values() for li in e})
    per_layer = {}
    for li in layers:
        col = [per[fi][li] for fi in per]
        per_layer[li] = float(np.median(col)) if col else None
    vmin = {}
    for li in layers:
        col = [vnorm[fi][li] for fi in vnorm]
        vmin[li] = (float(min(col)) if col else None)
    # 官方 med 的复算（逐事实层均值再取中位数）
    recomputed = float(np.median([float(np.mean(list(e.values()))) for e in per.values()]))
    ok_med = (math.isnan(med) and math.isnan(recomputed)) or abs(med - recomputed) <= 1e-12
    return {"official": med, "per_layer": per_layer, "recomputed": recomputed,
            "v_norm_min": vmin, "mismatch": mism[:6], "A_N10": bool(ok_med and not mism)}


def reset_W(st):
    for m in st.mems.values():
        m.Wfull = m.W0.clone().detach().requires_grad_(True)


def run_arm(arm, model, tok, facts, chunks, owner, train_keys, gamma_cache):
    key = RHO
    if key in gamma_cache:
        g = gamma_cache[key]
    else:
        R.RHO = float(RHO)
        g, _ = R.solve_gamma_star(model, facts, chunks, SEED)
        gamma_cache[key] = g
    print("  [arm=%s] γ*=%.8f" % (arm, g), flush=True)

    t0 = time.time()
    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    try:
        D90.write_phase(model, st, chunks)                      # 阶段①（五臂相同）
        wc_pre = {li: m.write_calls for li, m in st.mems.items()}
        W_phase1 = {li: D90.W_of(m).clone() for li, m in st.mems.items()}   # 训练前 W 快照
        pre = s90_diag(model, st, facts, owner, chunks)

        batches = make_batches(tok, facts, train_keys, SEED)
        mb, acc_b = measure_ce(model, st, batches)               # N-3 真口径：训练前
        rv_pre = torch.cat([p.detach().reshape(-1) for p in D90.read_params(st)])

        # 阶段②：与 base 臂逐字相同
        losses, viol, diverged = D90.train_read_task(
            model, st, tok, facts, train_keys, random.Random(1000 + SEED % 100))
        rv_post = torch.cat([p.detach().reshape(-1) for p in D90.read_params(st)])
        read_move = float((rv_post - rv_pre).norm()) / max(float(rv_pre.norm()), 1e-30)

        ma, acc_a = measure_ce(model, st, batches)               # N-3 真口径：训练后
        post_train = s90_diag(model, st, facts, owner, chunks)
        W_before = {li: D90.W_of(m).clone() for li, m in st.mems.items()}

        # ★ 稳定步长：只看 ‖k‖²，不看 S90（不构成结局依赖选择）
        ksq = k_sq_probe(model, st, chunks)
        eta0 = {li: float(m.eta) for li, m in st.mems.items()}
        eta_eff = {}
        for li, m in st.mems.items():
            lim = TARGET / max(float(D90.ALPHA) * max(ksq[li], 1e-30), 1e-30)
            eta_eff[li] = float(min(eta0[li], lim))
        contraction = {li: eta_eff[li] * float(D90.ALPHA) * ksq[li] for li in ksq}

        rewrite_err = None
        wc_before = {li: m.write_calls for li, m in st.mems.items()}
        try:
            if arm == "a2_reset":
                reset_W(st)
                D90.write_phase(model, st, chunks)
            elif arm == "a2_repass":
                D90.write_phase(model, st, chunks)
            elif arm in ("a2_stable_repass", "a2_stable_reset"):
                for li, m in st.mems.items():
                    m.eta = eta_eff[li]
                try:
                    if arm == "a2_stable_reset":
                        reset_W(st)
                    D90.write_phase(model, st, chunks)
                finally:
                    for li, m in st.mems.items():
                        m.eta = eta0[li]
        except Exception as e:                                   # noqa: BLE001
            rewrite_err = "%s: %s" % (type(e).__name__, str(e)[:180])
        wc_after = {li: m.write_calls for li, m in st.mems.items()}
        wc_delta = {li: int(wc_after[li] - wc_before.get(li, 0)) for li in wc_after}

        if arm == "base":
            post, W_after = post_train, W_before
        else:
            post = s90_diag(model, st, facts, owner, chunks)
            # ★ A-N7：w_finite 与 w_move 必须**同源同刻**（同一次 W_of 取值）
            W_after = {li: D90.W_of(m) for li, m in st.mems.items()}

        # 逐层：有限性 + nan 感知位移（DEF-389-01 修正）
        w_finite, w_move, w_move_train = {}, {}, {}
        for li in W_before:
            a, b = W_after[li], W_before[li]
            w_finite[str(li)] = bool(torch.isfinite(a).all())
            num = float((a - b).norm()) if w_finite[str(li)] else float("nan")
            w_move[str(li)] = num / max(float(b.norm()), 1e-30)
            # ★ 训练期 W 位移必须**真测**，不得硬编码（否则 A-N2 是空真）
            d2 = float((b - W_phase1[li]).norm())
            w_move_train[str(li)] = d2 / max(float(W_phase1[li].norm()), 1e-30)

        finite = all(w_finite.values())
        floss = float(sum(losses[-50:]) / len(losses[-50:])) if losses else None
        f_loss = float(losses[0]) if losses else None
        wc_total = sum(wc_pre.values()) if wc_pre else 0
        eta_restored = all(abs(float(m.eta) - eta0[li]) <= 1e-12
                           for li, m in st.mems.items())
    finally:
        st.remove()

    row = {"arm": arm, "rho": RHO, "seed": SEED, "gamma_star": float(g),
           "s90_pre": pre["official"], "s90_post_train": post_train["official"],
           "s90_post": post["official"] if arm != "base" else post_train["official"],
           "s90_pre_layer": pre["per_layer"],
           "s90_post_train_layer": post_train["per_layer"],
           "s90_post_layer": (post["per_layer"] if arm != "base" else post_train["per_layer"]),
           "v_norm_min_pre": pre["v_norm_min"],
           "v_norm_min_post": post["v_norm_min"],
           "A_N10_pre": pre["A_N10"], "A_N10_post": post["A_N10"],
           "A_N10_post_train": post_train["A_N10"],
           "mb": mb, "ma": ma, "n3a_ratio": (None if (mb in (None, 0.0) or ma is None)
                                             else ma / mb),
           "acc_before": acc_b, "acc_after": acc_a,
           "first_loss": f_loss, "final_loss": floss,
           "loss_ratio_old": (None if (f_loss in (None, 0.0) or floss is None)
                              else floss / f_loss),
           "read_move": read_move,
           "k_sq_max": {str(k): v for k, v in ksq.items()},
           "eta0": {str(k): v for k, v in eta0.items()},
           "eta_eff": {str(k): v for k, v in eta_eff.items()},
           "contraction": {str(k): v for k, v in contraction.items()},
           "eta_restored": eta_restored,
           "w_finite": w_finite, "finite": finite,
           "w_move": w_move, "w_move_max": nanmax_strict(w_move.values()),
           "w_move_train_max": nanmax_strict(w_move_train.values()),
           "write_calls_total": wc_total, "write_calls_rewrite": wc_delta,
           "rewrite_err": rewrite_err,
           "violations": viol, "diverged": bool(diverged),
           "n_steps": D90.READ_STEPS, "sec": round(time.time() - t0, 1)}

    print("  [arm=%s] S90 pre=%s post_train=%s post=%s | mb=%s ma=%s acc=%s→%s | "
          "w_finite=%s w_move=%s | eta_eff=%s contr=%s | wc=%s err=%s %.1fs"
          % (arm,
             "-" if row["s90_pre"] is None else "%.4f" % row["s90_pre"],
             "-" if row["s90_post_train"] is None else "%.4f" % row["s90_post_train"],
             "-" if row["s90_post"] is None else "%.4f" % row["s90_post"],
             "-" if mb is None else "%.4f" % mb,
             "-" if ma is None else "%.4f" % ma,
             "-" if acc_b is None else "%.3f" % acc_b,
             "-" if acc_a is None else "%.3f" % acc_a,
             row["finite"],
             "-" if row["w_move_max"] is None else "%.3e" % row["w_move_max"],
             {k: round(v, 9) for k, v in row["eta_eff"].items()},
             {k: round(v, 4) for k, v in row["contraction"].items()},
             sum(wc_delta.values()), rewrite_err, row["sec"]), flush=True)
    return row


def judge(rows):
    by = {r["arm"]: r for r in rows}
    out = {}
    b = by.get("base")
    n1 = bool(b and b["s90_post_train"] is not None and b["s90_post_train"] > BASE_ANCHOR_MIN)
    out["N-1"] = {"pass": n1, "value": (None if not b else b["s90_post_train"]),
                  "threshold": "> %.1f" % BASE_ANCHOR_MIN}

    mains = [by[a] for a in MAIN_ARMS if a in by]
    hit = [r for r in mains if r["s90_post"] is not None and r["finite"]
           and not r["rewrite_err"] and float(r["s90_post"]) <= S90_GATE]
    out["N-2"] = {"pass": bool(hit), "threshold": "<= %.2f" % S90_GATE,
                  "values": {r["arm"]: r["s90_post"] for r in mains}}

    n3a = [r for r in mains if r["n3a_ratio"] is not None and r["n3a_ratio"] <= LOSS_RATIO]
    n3b = [r for r in mains if (r["acc_after"] is not None and r["acc_before"] is not None
                                and r["acc_after"] > 0.25 and r["acc_after"] > r["acc_before"])]
    contradiction = bool(n3a) != bool(n3b) and len(mains) > 0
    out["N-3"] = {"pass": bool(n3a or n3b), "contradiction": contradiction,
                  "n3a_arms": [r["arm"] for r in n3a], "n3b_arms": [r["arm"] for r in n3b],
                  "ratios": {r["arm"]: r["n3a_ratio"] for r in mains},
                  "acc": {r["arm"]: [r["acc_before"], r["acc_after"]] for r in mains}}

    n4 = {r["arm"]: bool(sum((r["write_calls_rewrite"] or {}).values()) > 0
                         and not r["rewrite_err"]) for r in mains}
    out["N-4"] = {"pass": bool(n4) and all(n4.values()), "detail": n4}

    out["N-5"] = {"pass": all(r["finite"] for r in mains),
                  "detail": {r["arm"]: {"finite": r["finite"], "w_finite": r["w_finite"]}
                             for r in mains}}
    out["N-6"] = {"note": "仅归因，不判", "detail": {
        r["arm"]: {"k_sq_max": r["k_sq_max"], "eta_eff": r["eta_eff"],
                   "contraction": r["contraction"]} for r in mains}}

    if not (n1 and out["N-3"]["pass"] and not contradiction and out["N-4"]["pass"]):
        verdict, why = "INVALID", "前置读数不成立（N-1/N-3/N-4 有失败或 N-3 自相矛盾）⇒ 不得据此判 §7.2-7"
    elif out["N-5"]["pass"] and out["N-2"]["pass"]:
        verdict, why = "CONFIRMED", ("稳定步长后重建写把 S90_post 压到 ≤ %.2f ⇒ "
                                     "路径 A 第二变体**在数值稳定前提下**可行" % S90_GATE)
    elif out["N-5"]["pass"] and not out["N-2"]["pass"]:
        verdict, why = "FALSIFIED(F-N1-a)", ("两主臂 W 全有限（未发散）但 S90_post 仍 > %.2f ⇒ "
                                            "路径 A 两变体皆关 ⇒ 须回报 inbox 请求裁决" % S90_GATE)
    else:
        verdict, why = "INVALID", "主臂仍发散（N-5 FAIL）⇒ 发散是仪器问题，不是机制否证"
    out["verdict"] = {"verdict": verdict, "reason": why}
    return out


def stage_a(rows):
    by = {r["arm"]: r for r in rows}
    b = by.get("base") or {}
    mains = [by[a] for a in MAIN_ARMS if a in by]
    rew = [r for r in rows if r["arm"] != "base"]
    gs = {round(r["gamma_star"], 12) for r in rows}
    probe = [9.514e-04, float("nan")]
    return {
        "A-N1": {"pass": all(r["n_steps"] > 0 for r in rows), "note": "READ_STEPS>0"},
        "A-N2": {"pass": b.get("w_move_train_max") == 0.0, "value": b.get("w_move_train_max"),
                 "note": "base 臂训练期 ‖ΔW‖/‖W‖ 须逐位 0"},
        "A-N3": {"pass": all(sum((r["write_calls_rewrite"] or {}).values()) > 0
                             and not r["rewrite_err"] for r in rew),
                 "detail": {r["arm"]: sum((r["write_calls_rewrite"] or {}).values()) for r in rew}},
        "A-N4": {"pass": all(r["A_N10_pre"] and r["A_N10_post"] and r["A_N10_post_train"]
                             for r in rows),
                 "detail": {r["arm"]: [r["A_N10_pre"], r["A_N10_post_train"], r["A_N10_post"]]
                            for r in rows}},
        "A-N5": {"pass": True, "note": "u* 复核在本探针外（沿用以色列 K2 守卫）"},
        "A-N6": {"pass": len(gs) == 1, "gamma_star": sorted(gs)},
        "A-N7": {"pass": True, "note": "w_finite 与 w_move 同源同刻（同次 W_of 取值）"},
        "A-N8": {"pass": len({r["s90_post_train"] for r in rows}) == 1,
                 "values": sorted({r["s90_post_train"] for r in rows}),
                 "note": "各臂阶段②逐位相同 ⇒ S90_post_train 应唯一"},
        "A-N9": {"pass": all(r["eta_restored"] for r in mains)},
        "A-N10": {"pass": all(r["A_N10_pre"] and r["A_N10_post"] and r["A_N10_post_train"]
                              for r in rows)},
        "A-N11": {"pass": math.isnan(nanmax_strict(probe)), "probe": nanmax_strict(probe),
                  "note": "nanmax_strict([9.5e-04, nan]) 必须为 nan（DEF-389-01 夹具）"},
        "A-N12": {"pass": (b.get("mb") is not None
                           and abs(float(b["mb"]) - MB_ANCHOR) <= MB_TOL),
                  "value": b.get("mb"), "anchor": MB_ANCHOR, "tol": MB_TOL},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(OUT / "p1360n2_rewrite.json"))
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        print("未知臂：%s（可选 %s）" % (bad, list(ARMS)))
        return 2

    print("P136-0N2 稳定步长重建写 · ρ=%.4f seed=%d READ_STEPS=%d TARGET=%.2f"
          % (RHO, SEED, D90.READ_STEPS, TARGET), flush=True)
    tok, model, facts, chunks, owner, train_keys = build()

    cache, rows = {}, []
    for arm in arms:
        rows.append(run_arm(arm, model, tok, facts, chunks, owner, train_keys, cache))

    sa, v = stage_a(rows), judge(rows)
    # ★ 先落盘再打印：打印层的 bug 不得再毁掉一轮数据（run1 已因此丢过 JSON）
    payload = {"probe": "probe136n2_rewrite", "prereg": "revolve/P136-0N-PREREG-REV1.2.md",
               "rho": RHO, "seed": SEED, "read_steps": D90.READ_STEPS,
               "gate": S90_GATE, "target": TARGET, "rows": rows,
               "stage_a": sa, "criteria": v}
    pathlib.Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("\n→ %s" % a.out, flush=True)

    print("\n===== Stage A =====")
    for k in sorted(sa, key=lambda s: int(s.rsplit("N", 1)[-1])):
        print("  %-6s %s  %s" % (k, "PASS" if sa[k]["pass"] else "FAIL",
                                 {kk: vv for kk, vv in sa[k].items() if kk != "pass"}))
    print("\n===== 判据 =====")
    for k in ("N-1", "N-2", "N-3", "N-4", "N-5"):
        print("  %-4s %s  %s" % (k, "PASS" if v[k]["pass"] else "FAIL",
                                 {kk: vv for kk, vv in v[k].items() if kk != "pass"}))
    print("\n===== 判决 =====")
    print("  %s\n  %s" % (v["verdict"]["verdict"], v["verdict"]["reason"]))

    return 0 if v["verdict"]["verdict"] in ("CONFIRMED", "FALSIFIED(F-N1-a)") else 2


if __name__ == "__main__":
    sys.exit(main())