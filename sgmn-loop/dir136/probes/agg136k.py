#!/usr/bin/env python3
"""`P136-0K` 正式轮汇总 —— 按 `REV 1.2`/`REV 1.3` 的冻结判据出 `V-K-1..V-K-6`。

设计要点（都是为了「不得追认」）：

1. **一格一进程**的产物（`p136k_<格>_<seed>.json`）逐个读，缺文件即该格 `UNC`
   —— **不得**用「没跑到」冒充「跑了且通过」。
2. `V-K-5` 的两条读法（`REV 1.3` §3）**都算都报**；只有两条同时绿才算绿。
3. `r∞ = 0`（`λ=0` 的定理值）时 `r_end/r∞` 为无穷 ⇒ `V-K-4` 该格按**红**记
   （不是 `UNC`：分母是**确定**的 `0`，不是没算出来）。
4. 所有阈值从卡片常量读，**不在本文件里另写一份**。
"""
import json
import math
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
SEEDS = [20261028, 20261029, 20261030]
MAIN5 = ["C1", "C4", "C16", "L01", "L00"]     # `REV 1.0` §6：主判五格
CTRL = ["U4", "U16"]                          # `REV 1.3` §2：cap 不绑定对照
ANCHOR = ["A16"]

# 冻结阈值（`REV 1.0` §6 + `REV 1.2` §3，一字不动）
TH_VK2 = 0.25          # r(λ=0)/r(λ=0.05) ≤ 0.25
TH_VK3_RATIO = 2.0     # r(n=16)/r(n=1) ≥ 2.0
TH_VK3_ABS = 0.05      # r(n=1, λ=0.05) ≤ 0.05
TH_VK4_LO, TH_VK4_HI = 0.1, 10.0
TH_VK5 = 0.30


def load(cell, seed):
    p = OUT / ("p136k_%s_%d.json" % (cell, seed))
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def med(v):
    v = [x for x in v if fin(x)]
    if not v:
        return None
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def cls(ok):
    return "绿" if ok else "红"


def main():
    recs = {}
    for c in MAIN5 + CTRL + ANCHOR:
        for s in SEEDS:
            r = load(c, s)
            if r is not None:
                recs[(c, s)] = r
    cells = MAIN5 + CTRL + ANCHOR
    print("=" * 96)
    print("P136-0K 正式轮汇总 —— 一格一进程产物 %d 份（期望 %d）"
          % (len(recs), len(cells) * len(SEEDS)))
    print("=" * 96)

    # ---------------- 原始读数表 ----------------
    print("\n[表 1] 原始读数（缺失=未跑，记 UNC，不当 0）")
    hdr = ("格", "n", "λ", "cap", "seed", "r_first", "r_end", "r∞", "r*", "rho", "u", "r/pk")
    print("  %-4s %-3s %-6s %-6s %-9s %-10s %-10s %-10s %-10s %-9s %-7s %s"
          % hdr)
    for c in cells:
        for s in SEEDS:
            r = recs.get((c, s))
            if r is None:
                print("  %-4s %-3s %-6s %-6s %-9d %s" % (c, "?", "?", "?", s, "★未跑（UNC）"))
                continue
            g = lambda k: ("%.4g" % r[k]) if fin(r.get(k)) else "—"   # noqa: E731
            print("  %-4s %-3d %-6g %-6g %-9d %-10s %-10s %-10s %-10s %-9s %-7s %s"
                  % (c, r["n_keys"], r["lam"], r.get("cap", 0.5), s,
                     g("r_first"), g("r_end"), g("r_inf"), g("r_star"),
                     g("rho"), g("u_med"), r.get("writes_per_key")))

    # ---------------- V-K-6 装置守恒（先做：它若红，别的都不必看） ----------------
    # ★ `V-K-6` 只判**主判五格 + 锚格**：`U4`/`U16` 是**故意**去掉 `cap` 的对照，
    #   它们发散**本身就是结论**（`cap` 是承重件），不是装置违规。
    print("\n[V-K-6] 装置守恒：w_calls == steps×层数 且 period == n_keys（限主判五格+锚格）")
    vk6 = {}
    for c in MAIN5 + ANCHOR:
        rows = [recs[(c, s)] for s in SEEDS if (c, s) in recs]
        if not rows:
            vk6[c] = None
            print("  %-4s ★ UNC（无读数）" % c)
            continue
        ok = all(r["w_calls"] == r["steps_done"] * r["n_layers"]
                 and r["period"] == r["n_keys"] and r["W_finite"] and not r["diverged"]
                 for r in rows)
        vk6[c] = ok
        print("  %-4s %s  calls=%s steps=%s layers=%s period/n=%s/%s finite=%s diverged=%s"
              % (c, "绿" if ok else "红",
                 [r["w_calls"] for r in rows], [r["steps_done"] for r in rows],
                 rows[0]["n_layers"], [r["period"] for r in rows],
                 [r["n_keys"] for r in rows],
                 all(r["W_finite"] for r in rows), any(r["diverged"] for r in rows)))

    # ---------------- V-K-2 λ 主导 ----------------
    print("\n[V-K-2] λ 主导：r(λ=0)/r(λ=0.05) ≤ %.2f（n=16，同 seed 同 n）" % TH_VK2)
    vk2_vals = []
    for s in SEEDS:
        a, b = recs.get(("L00", s)), recs.get(("C16", s))
        if not (a and b and fin(a["r_end"]) and fin(b["r_end"]) and b["r_end"] > 0):
            print("  seed %d ★ UNC" % s)
            continue
        q = a["r_end"] / b["r_end"]
        vk2_vals.append(q)
        print("  seed %d  r(λ=0)=%.6g / r(λ=0.05)=%.6g = %.6f  ⇒ %s"
              % (s, a["r_end"], b["r_end"], q, "绿" if q <= TH_VK2 else "红"))
    vk2_med = med(vk2_vals)
    vk2 = (vk2_med is not None and vk2_med <= TH_VK2)
    print("  ⇒ 中位 %.6f ⇒ V-K-2 %s（%s）"
          % (vk2_med if vk2_med is not None else float("nan"),
             cls(vk2) if vk2_med is not None else "UNC",
             "λ 设地板" if vk2 else "λ 不设地板"))

    # ---------------- V-K-3 容量/干涉（原格 + 干净对照格） ----------------
    print("\n[V-K-3] 容量/干涉：r(n=16)/r(n=1) ≥ %.1f 且 r(n=1,λ=0.05) ≤ %.2f"
          % (TH_VK3_RATIO, TH_VK3_ABS))
    vk3_vals = []
    for s in SEEDS:
        a, b = recs.get(("C1", s)), recs.get(("C16", s))
        if not (a and b and fin(a["r_end"]) and fin(b["r_end"]) and a["r_end"] > 0):
            print("  seed %d ★ UNC" % s)
            continue
        q = b["r_end"] / a["r_end"]
        vk3_vals.append((q, a["r_end"]))
        print("  seed %d  r(16)=%.6g / r(1)=%.6g = %.3f   且 r(1)=%.6g≤%.2f? %s"
              % (s, b["r_end"], a["r_end"], q, a["r_end"], TH_VK3_ABS,
                 "是" if a["r_end"] <= TH_VK3_ABS else "否"))
    vk3_ratio = med([q for q, _ in vk3_vals])
    vk3_abs = med([x for _, x in vk3_vals])
    vk3 = (vk3_ratio is not None and vk3_ratio >= TH_VK3_RATIO
           and vk3_abs is not None and vk3_abs <= TH_VK3_ABS)
    print("  ⇒ 比值中位 %s、r(1) 中位 %s ⇒ V-K-3 %s"
          % ("%.3f" % vk3_ratio if vk3_ratio else "UNC",
             "%.4g" % vk3_abs if vk3_abs else "UNC", cls(vk3)))

    print("\n  [V-K-3 的干净版本] `REV 1.3` §2.1：`cap` 不绑定下 r(U16)/r(U4)")
    vk3b = []
    for s in SEEDS:
        a, b = recs.get(("U4", s)), recs.get(("U16", s))
        if not (a and b and fin(a["r_end"]) and fin(b["r_end"]) and a["r_end"] > 0):
            print("  seed %d ★ UNC" % s)
            continue
        q = b["r_end"] / a["r_end"]
        vk3b.append(q)
        print("  seed %d  U4=%.6g U16=%.6g 比=%.3f  (u: %.4f / %.4f)"
              % (s, a["r_end"], b["r_end"], q, a["u_med"], b["u_med"]))
    vk3b_med = med(vk3b)
    print("  ⇒ 中位 %s（≥%.1f 才算容量主导）"
          % ("%.3f" % vk3b_med if vk3b_med else "UNC", TH_VK3_RATIO))
    print("  [cap 截断本身的贡献] C4 vs U4、C16 vs U16（同 n 同 λ，只差 cap）")
    for c, u in (("C4", "U4"), ("C16", "U16")):
        for s in SEEDS:
            a, b = recs.get((c, s)), recs.get((u, s))
            if not (a and b and fin(a["r_end"]) and fin(b["r_end"]) and b["r_end"] > 0):
                continue
            print("    seed %d  %s(cap=%.2g)=%.6g vs %s(cap=%.2g)=%.6g  比=%.4f"
                  % (s, c, a.get("cap", .5), a["r_end"], u, b.get("cap", .5),
                     b["r_end"], a["r_end"] / b["r_end"]))

    # ---------------- V-K-4 驻点/循环定点解释力 ----------------
    print("\n[V-K-4] 每格 1/%.0f ≤ r_end/r∞ ≤ %.0f（全 %d 格 × %d seed）"
          % (1 / TH_VK4_HI, TH_VK4_HI, len(MAIN5), len(SEEDS)))
    vk4_rows, vk4_any_unc, vk4_all_in = [], False, True
    for c in MAIN5:
        for s in SEEDS:
            r = recs.get((c, s))
            if r is None or not fin(r["r_end"]) or r.get("r_inf") is None:
                vk4_rows.append((c, s, None, "UNC"))
                vk4_any_unc = True
                vk4_all_in = False
                continue
            ri = r["r_inf"]
            if ri == 0.0:
                q, tag = float("inf"), "红（r∞=0 确定，分母非缺失）"
                vk4_all_in = False
            elif not math.isfinite(ri) or ri < 0:
                q, tag = float("nan"), "UNC（r∞ 非有限/发散）"
                vk4_any_unc = True
                vk4_all_in = False
            else:
                q = r["r_end"] / ri
                inband = TH_VK4_LO <= q <= TH_VK4_HI
                tag = "绿" if inband else "红"
                if not inband:
                    vk4_all_in = False
            vk4_rows.append((c, s, q, tag))
            print("  %-4s seed %d  r_end=%.6g / r∞=%.4g = %s  ⇒ %s"
                  % (c, s, r["r_end"], ri,
                     ("%.4g" % q) if (q == q and math.isfinite(q)) else ("∞" if q == float("inf") else "nan"),
                     tag))
    vk4 = "绿" if (vk4_all_in and not vk4_any_unc) else ("UNC" if vk4_any_unc and vk4_all_in else "红")
    print("  ⇒ V-K-4 %s（r* 对照列见下表，**不参与判决**）" % vk4)

    print("\n  [对照列] r_end/r*（`REV 1.2`：只报不判）")
    for c in MAIN5:
        for s in SEEDS:
            r = recs.get((c, s))
            if not (r and fin(r["r_end"]) and fin(r.get("r_star")) and r["r_star"] > 0):
                continue
            print("    %-4s seed %d  r_end/r* = %.4g" % (c, s, r["r_end"] / r["r_star"]))

    # ---------------- V-K-5 动力学解释力（两条读法） ----------------
    print("\n[V-K-5] 实测每次写衰减 vs ρ_pred —— `REV 1.3` §3 两条读法都算")
    print("        R_A = 比 ln ρ_pred（公式字面）；R_B = 比 ln(ρ_pred)/n（§3.2 散文）")
    vk5 = {}
    for c in MAIN5:
        oksA, oksB, rows = [], [], []
        for s in SEEDS:
            r = recs.get((c, s))
            if not (r and fin(r["r_end"]) and fin(r["r_first"])
                    and r["r_end"] > 0 and r["r_first"] > 0 and fin(r.get("rho"))):
                rows.append((s, None, None, None, None, "UNC"))
                continue
            n_w = r["writes_per_key"]
            rho, n = r["rho"], r["n_keys"]
            if rho <= 0 or rho >= 1:
                rows.append((s, None, None, None, None, "UNC（ρ_pred 不在 (0,1)）"))
                continue
            obs = abs(math.log(r["r_end"] / r["r_first"])) / n_w      # 每次写衰减
            predA = -math.log(rho)
            predB = -math.log(rho) / n
            okA = abs(obs - predA) <= TH_VK5 * abs(predA)
            okB = abs(obs - predB) <= TH_VK5 * abs(predB)
            oksA.append(okA)
            oksB.append(okB)
            rows.append((s, obs, predA, predB, okA, okB))
            print("  %-4s seed %d  obs=%.4e  predA=%.4e %s  predB=%.4e %s"
                  % (c, s, obs, predA, "绿" if okA else "红", predB, "绿" if okB else "红"))
        if not oksA:
            vk5[c] = "UNC"
        elif all(oksA) and all(oksB):
            vk5[c] = "绿"
        elif not any(oksA) and not any(oksB):
            vk5[c] = "红"
        else:
            vk5[c] = "UNC（两条读法不一致）"
        print("  %-4s ⇒ %s" % (c, vk5[c]))

    # ---------------- 判决 ----------------
    print("\n" + "=" * 96)
    print("判决（`REV 1.2` §4 表：V-K-4 × V-K-5）")
    print("=" * 96)
    vk5_green = all(vk5[c] == "绿" for c in MAIN5)
    vk5_red = all(vk5[c] == "红" for c in MAIN5)
    print("  V-K-2（λ 主导）       : %s%s" % (cls(vk2), "（%.4f）" % vk2_med if vk2_med else ""))
    print("  V-K-3（容量/干涉）    : %s（比 %s）" % (cls(vk3), "%.2f" % vk3_ratio if vk3_ratio else "UNC"))
    print("  V-K-3b（cap 不绑定）  : 比 %s" % ("%.2f" % vk3b_med if vk3b_med else "UNC"))
    print("  V-K-4（r∞ 解释力）    : %s" % vk4)
    print("  V-K-5（ρ_pred 解释力）: %s" % ("绿" if vk5_green else ("红" if vk5_red else "UNC")))
    print("  V-K-6（装置守恒）     : %s（限主判五格+锚格）"
          % ("绿" if all(v is True for v in vk6.values() if v is not None) else "红"))
    if vk4 == "绿":
        verdict = "地板 = 循环定点；归因由 V-K-2/V-K-3 定"
    elif vk5_green and vk4 == "红":
        verdict = "地板 = 动力学停滞（H136K-3），ρ_pred 定量解释"
    elif vk4 == "红" and vk5_red:
        verdict = "INCONCLUSIVE —— 点名为未知"
    else:
        verdict = "UNC —— 主判不得判绿（REV 1.2 §4 末行）"
    print("\n  ★ 结论：%s" % verdict)

    out = OUT / "p136k_agg.json"
    out.write_text(json.dumps({
        "cells": {c: {str(s): recs.get((c, s)) for s in SEEDS} for c in cells},
        "VK2": {"median": vk2_med, "green": vk2},
        "VK3": {"median": vk3_ratio, "abs": vk3_abs, "green": vk3},
        "VK3b": {"median": vk3b_med},
        "VK4": {"verdict": vk4, "rows": [(c, s, q, t) for c, s, q, t in vk4_rows]},
        "VK5": vk5, "VK6": vk6, "verdict": verdict,
    }, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("  → %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())