#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe136_s90rho.py (v2) —— `DIR-136` 结构核（`P136-0`）：`S90` 的**两个轴**。

v1 → v2 的唯一改动：新增**读出训练预算轴**（`--read-steps`），并缓存 `gamma*`。
★ v1 原样留档为 `probe136_s90rho_v1.py`（`一切皆留档`），它的 ρ 轴读数在
  `dir136/out/s90rho.json`，v2 的读数另存 `dir136/out/s90rho_rsaxis.json`。

为什么需要两个轴（★ v1 实测逼出来的，不是预设）
----------------------------------------------
v1 在 `rho ∈ [0.0496, 0.2966]`（6 倍跨度）上实测：
    `S90_pre  ≈ 0.1986 – 0.1999`（**几乎不变**）
    `S90_post ≈ 1.6115 – 1.7540`（**几乎不变，且非单调**）
⇒ 「`S90` 对 `rho` 极敏感」这个前提**不成立**；`S90` 的 0.20 → 1.7 崩落
   **不是 `rho` 造成的**。`run_arm` 的顺序（`write_phase → train_read_task → storage_diag`）
   提示真因是**读出训练本身**。⇒ 本版加**因果对照**：
   把 `READ_STEPS` 从 `0` 扫到装置默认 `600`（`rho` 固定），
   **`READ_STEPS = 0` 时 `S90_post` 必须与 `S90_pre` 逐位相同**（无训练 ⇒ 无漂移）。
   这一条是本探针对「训练 vs 注入比」之争的**构造性见证**（`K6`）。

装置复用（★ 逐字继承，不重写任何公式）
------------------------------------
  · `gamma*`：**直接调用** `R1_task135.solve_gamma_star`（不动点，`FP_TOL = 1e-6`）。
    ★ 同一 `(rho, seed)` 的 `gamma*` **缓存复用** —— 换训练预算时**不得**重解，
      否则两个轴混在一起（`gamma*` 只由 `rho` 与装置决定，与训练预算无关）。
  · `S90`：**直接调用** `R1_task90.storage_diag`。
  · 写：`write_phase`；训练：`train_read_task`（默认 `READ_STEPS = 600`）。

★★ 顺序约束（`DEF-135-02` 的教训，不可换）
`run_arm` 的顺序是 `make_stack → write_phase → train_read_task → storage_diag`
（`dir135/R1_task135.py:198-211`）⇒ **`S90_post` 是训练之后**的量。
本探针在 `write_phase` 之后、训练之前**额外**取 `s90_pre`：**诊断量，不进判据**，
用途是把「写入质量」与「训练诱导的键漂移」分开。

判据 / 处置（★ 只为 `P136-0` 定域，不作方向判决）
· **可行域**：`S90_post <= 0.5`（冻结阈值，与任务书 gap ① 的进门守卫同值）。
· **上界** = 网格上满足该阈值的最大 `rho`；`--refine` 可在绿/红夹住时二分到 `1e-3`。
· **单调性**：只校验并打印，不据此改判决。
· **保真锚点**（`K9`，代码现算）：`rho = 0.2966, seed = 20261028` ⇒ `S90_post = 1.7108`。
· **零训练对照**：`READ_STEPS = 0` ⇒ `S90_post == S90_pre`（容差 `1e-9`）。

用法
----
  /opt/pytorch/bin/python dir136/probes/probe136_s90rho.py --anchor
  /opt/pytorch/bin/python dir136/probes/probe136_s90rho.py \
      --rhos 0.0496,0.08,0.10,0.12,0.15,0.20,0.25,0.2966
  /opt/pytorch/bin/python dir136/probes/probe136_s90rho.py \
      --rhos 0.2966 --read-steps 0,1,6,24,120,600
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
ZERO_TOL = 1e-9          # `READ_STEPS = 0` 时 pre/post 必须逐位相同
_G_CACHE = {}            # (rho, seed) -> (gamma*, ratio_final, converged_at)


def s90_of(model, st, facts, owner, chunks):
    """取一次 `S90`（中位数）。★ 只做调用，不重写度量。"""
    v, _ = D90.storage_diag(model, st, facts, owner, chunks)
    return None if v is None else float(v)


def one_point(model, tok, facts, chunks, owner, train_keys, rho, seed,
              read_steps=None):
    """一个 `(rho, read_steps)` 点。`read_steps = None` ⇒ 装置默认（`600`）。

    ★ 同一 `(rho, seed)` 的 `gamma*` 缓存复用：换训练预算时不得重解 `gamma*`。
    """
    key = (float(rho), int(seed))
    if key in _G_CACHE:
        g, ratio_final, conv_at = _G_CACHE[key]
        print("  [rho=%.6f seed=%d] 复用缓存 γ*=%.8f" % (rho, seed, g), flush=True)
    else:
        R.RHO = float(rho)                  # ★ 只覆写求解器读的那个全局量
        g, hist = R.solve_gamma_star(model, facts, chunks, seed)
        last = hist[-1]
        ratio_final = (None if last.get("ratio_final") is None
                       else float(last["ratio_final"]))
        conv_at = last.get("converged_at")
        _G_CACHE[key] = (g, ratio_final, conv_at)
    t0 = time.time()
    st = D90.make_stack(gamma=g, no_write=False, seed=seed)
    _rs_saved = D90.READ_STEPS
    if read_steps is not None:
        D90.READ_STEPS = int(read_steps)
    try:
        wc = D90.write_phase(model, st, chunks)
        pre = s90_of(model, st, facts, owner, chunks)          # ★ 诊断：训练之前
        if read_steps == 0:
            losses, viol, diverged = [], 0, False             # ★ 零训练对照
        else:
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
        D90.READ_STEPS = _rs_saved
    row = {"rho": float(rho), "seed": int(seed), "gamma_star": float(g),
           "read_steps": (None if read_steps is None else int(read_steps)),
           "ratio_final": ratio_final, "converged_at": conv_at,
           "s90_pre": pre, "s90_post": post,
           "final_loss": floss, "violations": viol, "diverged": bool(diverged),
           "finite": finite, "w_rel": wrel, "write_calls": wc,
           "sec": round(time.time() - t0, 1)}
    print("  [rho=%.6f rs=%s seed=%d] γ*=%.8f ratio=%.6f conv=%s "
          "S90_pre=%s S90_post=%s div=%s %.1fs"
          % (row["rho"], row["read_steps"], row["seed"], row["gamma_star"],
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
    print("事实 %d；块 %d×%d；train_keys=%d；eval_keys=%d；READ_STEPS 默认=%d"
          % (len(facts), len(chunks), D90.CHUNK, len(train_keys),
             len(eval_keys), D90.READ_STEPS), flush=True)
    return tok, model, facts, chunks, owner, train_keys


def summarize(rows):
    """按 `(seed, read_steps)` **分组**做单调性与可行域上界。

    ★ 必须分组：把训练预算不同的点混进同一条 `rho` 序列，会得到既非单调性、
      也非可行域的无意义读数（v2 新增轴的第一版就会犯这个错）。
    """
    groups = {}
    for r in rows:
        if r["s90_post"] is None:
            continue
        groups.setdefault("%d|rs=%s" % (r["seed"], r["read_steps"]),
                          []).append((r["rho"], r["s90_post"], r))
    out = {}
    for gk, pts in groups.items():
        pts.sort(key=lambda t: t[0])
        viol = []
        for (r0, s0, _), (r1, s1, _) in zip(pts, pts[1:]):
            if s1 < s0 - 1e-12:
                viol.append([r0, s0, r1, s1])
        green = [r for r, s, _ in pts if s <= S90_GATE]
        red = [r for r, s, _ in pts if s > S90_GATE]
        out[gk] = {"n_points": len(pts),
                   "monotone_nondecreasing": not viol, "monotone_violations": viol,
                   "max_green_rho": max(green) if green else None,
                   "min_red_rho": min(red) if red else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", default="0.2966")
    ap.add_argument("--seeds", default=str(ANCHOR_SEED))
    ap.add_argument("--read-steps", default="",
                    help="读出训练步数的覆写列表；空=装置默认；0=不训练（对照）")
    ap.add_argument("--anchor", action="store_true",
                    help="只跑 0.2966/20261028 并断言 S90_post ≈ 1.7108")
    ap.add_argument("--refine", action="store_true",
                    help="在最后一个绿点与第一个红点之间二分细化")
    ap.add_argument("--out", default=str(OUT / "s90rho.json"))
    a = ap.parse_args()

    rhos = [float(x) for x in a.rhos.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    rss = ([None if x.strip() in ("", "d", "default") else int(x)
            for x in a.read_steps.split(",")] if a.read_steps.strip() else [None])
    if a.anchor:
        rhos, seeds, rss = [ANCHOR_RHO], [ANCHOR_SEED], [None]

    tok, model, facts, chunks, owner, train_keys = build()
    rows, refine_log = [], []
    for sd in seeds:
        for rsi in rss:
            for rho in rhos:
                rows.append(one_point(model, tok, facts, chunks, owner,
                                      train_keys, rho, sd, read_steps=rsi))
                _dump(a.out, {"rows": rows, "refine": refine_log})

    if a.refine and len(rss) == 1:
        for sd in seeds:
            gk = "%d|rs=%s" % (sd, rss[0])
            sm = summarize(rows).get(gk)
            if not sm:
                continue
            lo, hi = sm["max_green_rho"], sm["min_red_rho"]
            if lo is None or hi is None:
                print("  [refine seed=%d] 网格两端未夹住阈值 ⇒ 跳过细化" % sd,
                      flush=True)
                continue
            while hi - lo > REFINE_EPS:
                mid = 0.5 * (lo + hi)
                r = one_point(model, tok, facts, chunks, owner, train_keys,
                              mid, sd, read_steps=rss[0])
                rows.append(r)
                refine_log.append({"seed": sd, "rho": mid,
                                   "s90_post": r["s90_post"], "bracket": [lo, hi]})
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
           "zero_train_tol": ZERO_TOL,
           "summary": sm, "rows": rows, "refine": refine_log}
    _dump(a.out, res)

    print("\n=== 逐点读数（S90_post 为判据量，S90_pre 为诊断量）===", flush=True)
    for r in sorted(rows, key=lambda x: (x["seed"], x["rho"],
                                         -1 if x["read_steps"] is None
                                         else x["read_steps"])):
        print("  seed=%d rs=%s rho=%.6f γ*=%.6f S90_pre=%s S90_post=%s"
              % (r["seed"], r["read_steps"], r["rho"], r["gamma_star"],
                 "-" if r["s90_pre"] is None else "%.4f" % r["s90_pre"],
                 "-" if r["s90_post"] is None else "%.4f" % r["s90_post"]),
              flush=True)
    for gk, s in sm.items():
        print("  [%s] 单调不减=%s 最大绿 rho=%s 最小红 rho=%s"
              % (gk, s["monotone_nondecreasing"], s["max_green_rho"],
                 s["min_red_rho"]), flush=True)

    rc = 0
    zero = [r for r in rows if r["read_steps"] == 0]
    for r in zero:
        same = (r["s90_pre"] is not None and r["s90_post"] is not None
                and abs(r["s90_post"] - r["s90_pre"]) <= ZERO_TOL)
        print("★ 零训练对照：rho=%.6f S90_pre=%s S90_post=%s（差 %s，容差 %.0e）⇒ %s"
              % (r["rho"],
                 "-" if r["s90_pre"] is None else "%.6f" % r["s90_pre"],
                 "-" if r["s90_post"] is None else "%.6f" % r["s90_post"],
                 "-" if (r["s90_pre"] is None or r["s90_post"] is None)
                 else "%.2e" % abs(r["s90_post"] - r["s90_pre"]),
                 ZERO_TOL, "通过" if same else "**未通过**"), flush=True)
        if not same:
            rc = 1

    if a.anchor:
        hit = [r for r in rows if r["seed"] == ANCHOR_SEED
               and abs(r["rho"] - ANCHOR_RHO) < 1e-9]
        got = hit[0]["s90_post"] if hit else None
        ok = got is not None and abs(got - ANCHOR_S90) <= ANCHOR_TOL
        print("\n★ 保真锚点：S90_post 实测 %s ⟷ D-168 记录 %.4f（容差 %.1e）⇒ %s"
              % ("None" if got is None else "%.4f" % got, ANCHOR_S90,
                 ANCHOR_TOL, "通过" if ok else "未通过"), flush=True)
        rc = 0 if ok else 1
    return rc


def _dump(path, obj):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())