#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe136_s90rho.py —— `DIR-136` 结构核（`P136-0`）：`S90` 对工作点比值 `rho` 的**曲线**。

为什么这个探针必须先跑（任务书 gap ③）
--------------------------------------
`D-168`（`DIR-135`）只在 **`rho = 0.2966` 一个点**上测过内容身份收益，而该点的
`S90 = 1.6785 – 1.7108`（归档 `gamma = 0.05` 时是 `0.1999`）⇒ **那个工作点上 `W` 里
没有可寻址的内容** ⇒ 其 `FALSIFY` **不得**读成「内容身份对任务无贡献」。
要重测收益，必须先把「`S90 <= 0.5`」的**可行域上界**（最大 `rho`）测出来，再在域内测收益。
本探针只做这件事，不测收益、不下判决。

装置复用（★ 逐字继承，不重写任何公式）
------------------------------------
  · `gamma*` 的求解：**直接调用** `R1_task135.solve_gamma_star`（不动点
    `gamma_{k+1} = rho·‖h̄(gamma_k)‖/‖m̄(gamma_k)‖`，`FP_TOL = 1e-6`，`FP_MAX = 6`）。
    它读模块全局 `RHO` ⇒ 本探针**只覆写 `R.RHO`**，不复制公式。
  · `S90` 的度量：**直接调用** `R1_task90.storage_diag`（`S90 = ‖W k_i - v_i‖ / ‖v_i‖`）。
  · `W` 到工作点：`R1_task90.write_phase`；读出训练：`R1_task90.train_read_task`。

★★ 唯一的顺序约束（`DEF-135-02` 的教训，不可换）
------------------------------------------------
`run_arm` 的顺序是 `make_stack → write_phase → train_read_task → storage_diag`
（`dir135/R1_task135.py:198-211`）⇒ **`S90` 是训练之后**的量。崩溃来自
「训练读出移动了写入时用的键」（`VERDICT` §3.2），不是写入失败。
⇒ 本探针在 `write_phase` 之后、`train_read_task` 之前**额外**取一次 `s90_pre`：
   **诊断量，不进判据**，用途是把「写入质量」与「训练诱导的键漂移」分开。
   若某点的 `s90_pre` 已经 > 0.5，则该点的问题不在回流。

判据 / 处置（★ 开卡前预注册，本轮只为 `P136-0` 定域，不作方向判决）
----------------------------------------------------------------
  · **可行域**：`S90_post <= 0.5`（冻结阈值，与任务书 gap ① 的进门守卫同值）。
  · **可行域上界** = 网格上 `S90_post <= 0.5` 的最大 `rho`；再在最后一个绿点与
    第一个红点之间**二分细化**到 `|Δrho| <= 1e-3`（`--refine`）。
  · **单调性**：`S90_post` 对 `rho` 须**单调不减**（本轮只校验并打印，不据此改判决）。
  · **保真锚点**：`rho = 0.2966` 且 `seed = 20261028` 时，`S90_post` 必须复现
    `D-168` 的 `MEM` 臂 `1.7108`（`--anchor` 判定，容差 `5e-2`）。★ `K9`：
    工作例由代码算出并打印，不手抄。

用法
----
  /opt/pytorch/bin/python dir136/probes/probe136_s90rho.py --anchor
  /opt/pytorch/bin/python dir136/probes/probe136_s90rho.py --rhos 0.0496,0.08,0.10,0.13,0.16,0.20,0.25,0.2966 --refine
"""
import argparse
import json
import pathlib
import random
import sys
import time

import torch

_HERE = pathlib.Path(__file__).resolve().parent      # dir136/probes
_D136 = _HERE.parent                                  # dir136
_ROOT = _D136.parent                                  # sgmn-loop
sys.path.insert(0, str(_ROOT / "dir135"))
sys.path.insert(0, str(_ROOT / "dir90"))
sys.path.insert(0, str(_ROOT))

import R1_task135 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402

OUT = _D136 / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT            # ★ import 会把 OUT 指到 dir90/out，立刻抢回（同 dir135 的做法）
R.OUT = OUT

# ---------------------------------------------------------------- 冻结常量（本探针只读）
S90_GATE = 0.5           # ★ 可行域阈值（= 任务书 gap ① 的进门守卫阈值，同值冻结）
ANCHOR_RHO = 0.2966      # `D-168` 的唯一工作点
ANCHOR_SEED = 20261028   # `D-168` 的 seed 之一
ANCHOR_S90 = 1.7108      # `D-168` `MEM` 臂 seed=20261028 的实测 `S90`
ANCHOR_TOL = 5e-2
REFINE_EPS = 1e-3


def s90_of(model, st, facts, owner, chunks):
    """取一次 `S90`（中位数）。★ 只做调用，不重写度量。"""
    v, _ = D90.storage_diag(model, st, facts, owner, chunks)
    return None if v is None else float(v)


def one_point(model, tok, facts, chunks, owner, train_keys, rho, seed):
    """一个 `rho` 点：解 `gamma*`，再按 `run_arm` 的**逐字顺序**取 `S90`。"""
    R.RHO = float(rho)                      # ★ 只覆写求解器读的那个全局量
    t0 = time.time()
    g, hist = R.solve_gamma_star(model, facts, chunks, seed)
    last = hist[-1]
    st = D90.make_stack(gamma=g, no_write=False, seed=seed)
    try:
        wc = D90.write_phase(model, st, chunks)
        pre = s90_of(model, st, facts, owner, chunks)          # ★ 诊断：训练之前
        losses, viol, diverged = D90.train_read_task(
            model, st, tok, facts, train_keys, random.Random(1000 + seed % 100))
        post = s90_of(model, st, facts, owner, chunks)         # ★ 判据量：训练之后
        finite = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
        wrel = {}
        for li, m in st.mems.items():
            W, W0 = D90.W_of(m), m.W0.detach()
            wrel[str(li)] = float((W - W0).norm() / max(float(W0.norm()), 1e-30))
        floss = float(sum(losses[-50:]) / len(losses[-50:])) if losses else None
    finally:
        st.remove()
    row = {"rho": float(rho), "seed": int(seed), "gamma_star": float(g),
           "ratio_final": (None if last.get("ratio_final") is None
                           else float(last["ratio_final"])),
           "converged_at": last.get("converged_at"),
           "s90_pre": pre, "s90_post": post,
           "final_loss": floss, "violations": viol, "diverged": bool(diverged),
           "finite": finite, "w_rel": wrel, "write_calls": wc,
           "sec": round(time.time() - t0, 1)}
    print("  [rho=%.6f seed=%d] γ*=%.8f ratio=%.6f conv=%s "
          "S90_pre=%s S90_post=%s div=%s %.1fs"
          % (row["rho"], row["seed"], row["gamma_star"],
             -1.0 if row["ratio_final"] is None else row["ratio_final"],
             row["converged_at"],
             "-" if pre is None else "%.4f" % pre,
             "-" if post is None else "%.4f" % post,
             row["diverged"], row["sec"]), flush=True)
    return row


def build():
    """★ 装置构造**逐字**照 `R1_task135.main()` 的取法，不另立口径。"""
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)                 # ★ 与 `R1_task135.main()` 同一个 777
    train_keys, eval_keys = order[:D90.N_TRAIN_KEYS], order[D90.N_TRAIN_KEYS:]
    print("事实 %d；块 %d×%d；train_keys=%d；eval_keys=%d"
          % (len(facts), len(chunks), D90.CHUNK, len(train_keys), len(eval_keys)),
          flush=True)
    return tok, model, facts, chunks, owner, train_keys


def summarize(rows, eps=REFINE_EPS):
    """单调性 + 可行域上界（按 `rho` 排序后只看**同 seed** 的 `s90_post`）。"""
    by_seed = {}
    for r in rows:
        if r["s90_post"] is None:
            continue
        by_seed.setdefault(r["seed"], []).append((r["rho"], r["s90_post"]))
    out = {}
    for sd, pts in by_seed.items():
        pts.sort()
        mono_viol = []
        for (r0, s0), (r1, s1) in zip(pts, pts[1:]):
            if s1 < s0 - 1e-12:                       # 只允许相等，不允许下降
                mono_viol.append([r0, s0, r1, s1])
        green = [r for r, s in pts if s <= S90_GATE]
        red = [r for r, s in pts if s > S90_GATE]
        out[str(sd)] = {
            "n_points": len(pts),
            "monotone_nondecreasing": not mono_viol,
            "monotone_violations": mono_viol,
            "max_green_rho": max(green) if green else None,
            "min_red_rho": min(red) if red else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", default="0.2966")
    ap.add_argument("--seeds", default=str(ANCHOR_SEED))
    ap.add_argument("--anchor", action="store_true",
                    help="只跑 0.2966/20261028 并断言 S90_post ≈ 1.7108")
    ap.add_argument("--refine", action="store_true",
                    help="在最后一个绿点与第一个红点之间二分细化")
    ap.add_argument("--out", default=str(OUT / "s90rho.json"))
    a = ap.parse_args()

    rhos = [float(x) for x in a.rhos.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    if a.anchor:
        rhos, seeds = [ANCHOR_RHO], [ANCHOR_SEED]

    tok, model, facts, chunks, owner, train_keys = build()
    rows, refine_log = [], []
    for sd in seeds:
        for rho in rhos:
            rows.append(one_point(model, tok, facts, chunks, owner,
                                  train_keys, rho, sd))
            _dump(a.out, {"rows": rows, "refine": refine_log})

    if a.refine:
        for sd in seeds:
            sm = summarize(rows)[str(sd)]
            lo, hi = sm["max_green_rho"], sm["min_red_rho"]
            if lo is None or hi is None:
                print("  [refine seed=%d] 网格两端未夹住阈值 ⇒ 跳过细化" % sd,
                      flush=True)
                continue
            while hi - lo > REFINE_EPS:
                mid = 0.5 * (lo + hi)
                r = one_point(model, tok, facts, chunks, owner, train_keys, mid, sd)
                rows.append(r)
                refine_log.append({"seed": sd, "rho": mid, "s90_post": r["s90_post"],
                                   "bracket": [lo, hi]})
                if r["s90_post"] is not None and r["s90_post"] <= S90_GATE:
                    lo = mid
                else:
                    hi = mid
                _dump(a.out, {"rows": rows, "refine": refine_log})
            print("  [refine seed=%d] 可行域上界 rho* ≈ %.6f（绿 %.6f / 红 %.6f）"
                  % (sd, lo, lo, hi), flush=True)

    sm = summarize(rows)
    res = {"dir": "DIR-136", "probe": "P136-0", "s90_gate": S90_GATE,
           "anchor": {"rho": ANCHOR_RHO, "seed": ANCHOR_SEED,
                      "s90_expect": ANCHOR_S90, "tol": ANCHOR_TOL},
           "summary": sm, "rows": rows, "refine": refine_log}
    _dump(a.out, res)

    print("\n=== S90_post 对 rho（判据量，训练之后）===", flush=True)
    for r in sorted(rows, key=lambda x: (x["seed"], x["rho"])):
        print("  seed=%d rho=%.6f γ*=%.6f S90_pre=%s S90_post=%s"
              % (r["seed"], r["rho"], r["gamma_star"],
                 "-" if r["s90_pre"] is None else "%.4f" % r["s90_pre"],
                 "-" if r["s90_post"] is None else "%.4f" % r["s90_post"]),
              flush=True)
    for sd, s in sm.items():
        print("  [seed=%s] 单调不减=%s 最大绿 rho=%s 最小红 rho=%s"
              % (sd, s["monotone_nondecreasing"], s["max_green_rho"],
                 s["min_red_rho"]), flush=True)

    if a.anchor:
        hit = [r for r in rows if r["seed"] == ANCHOR_SEED
               and abs(r["rho"] - ANCHOR_RHO) < 1e-9]
        got = hit[0]["s90_post"] if hit else None
        ok = got is not None and abs(got - ANCHOR_S90) <= ANCHOR_TOL
        print("\n★ 保真锚点：S90_post 实测 %s ⟷ D-168 记录 %.4f（容差 %.1e）⇒ %s"
              % ("None" if got is None else "%.4f" % got, ANCHOR_S90,
                 ANCHOR_TOL, "通过" if ok else "未通过"), flush=True)
        return 0 if ok else 1
    return 0


def _dump(path, obj):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())