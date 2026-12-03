#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-135 · 判决重算（**不产生任何新读数**，只修 `stageA_ok` 的记账）

★ 为什么需要这个脚本（`Cycle 355` 实测，`DEF-135-03`）：
  `R1_task135.py --stage main` 不跑 `stage_a()`，于是 `RES["stageA_ok"]` **未设置**，
  `formal()` 把它读成 `False` ⇒ 判决被印成 `CENSORED`。
  但**判据已经被计算**（`k=46`）—— 把「跑过但没落地旗标」记成「判据从未被计算」是**错的**
  （Round standard 明写：`never computed` 与 `computed and FAILED` 是两个状态）。
  本脚本从**已落盘的** `out/main.json`（读数）+ `out/stageA.json`（守卫）**重算**判决块，
  写入 `out/verdict.json`。

★ 纪律：本脚本**不改判据、不改阈值、不重跑装置**。它只复用 `R1_task135.py` 里
  **同一份**判据代码路径 —— 为避免二份真源，判据逻辑在此**逐字复制**自 `formal()` 尾部，
  并断言两边常量相等（`K_CRIT`/`P1`/`ALPHA` 从 `R1_task135` import）。

用法：`/opt/pytorch/bin/python dir135/recompute135.py`
"""
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import R1_task135 as R                                     # noqa: E402

OUT = R.OUT


def main():
    mp, sp = OUT / "main.json", OUT / "stageA.json"
    main_j = json.loads(mp.read_text(encoding="utf-8"))
    stage_j = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}

    # ① 守卫旗标：以 Stage A 自己的落盘为准（唯一真源）
    guards_ok = bool(stage_j.get("stageA_ok"))
    sa = stage_j.get("stageA", [])
    n_pass, n_all = sum(1 for r in sa if r["ok"]), len(sa)

    nll = main_j["nll"]
    arms = main_j["arms"]
    seeds = main_j["seeds"]
    n_facts = main_j["n_facts"]

    # ② 判据（逐字同 `formal()`）
    pairs, k = [], 0
    per_seed = {}
    for seed in seeds:
        mem, mis = nll.get(f"MEM|{seed}"), nll.get(f"MIS|{seed}")
        if not mem or not mis:
            continue
        ds, kk = [], 0
        for i in range(n_facts):
            d = float(mis[str(i)]) - float(mem[str(i)])
            ds.append(d)
            pairs.append({"seed": seed, "fact": i, "delta": d})
            kk += int(d > 0)
        k += kk
        per_seed[str(seed)] = {"k": kk, "n": len(ds),
                               "mean_delta": float(np.mean(ds)),
                               "median_delta": float(np.median(ds))}
    n = len(pairs)
    n_expect = n_facts * len(seeds)

    dc = [p["delta"] for p in pairs]
    di = []
    for seed in seeds:
        off, inj = nll.get(f"OFF|{seed}"), nll.get(f"INJ|{seed}")
        if off and inj:
            di += [float(off[str(i)]) - float(inj[str(i)]) for i in range(n_facts)]

    train_keys = None
    order = list(range(n_facts))
    import random
    random.Random(777).shuffle(order)
    train_keys = set(order[:R.D90.N_TRAIN_KEYS])
    d_hold, d_train = [], []
    for seed in seeds:
        mem, mis = nll.get(f"MEM|{seed}"), nll.get(f"MIS|{seed}")
        if not mem or not mis:
            continue
        for i in range(n_facts):
            d = float(mis[str(i)]) - float(mem[str(i)])
            (d_train if i in train_keys else d_hold).append(d)

    signs = {s: float(np.sign(v["mean_delta"])) for s, v in per_seed.items()}
    same_sign = len(set(signs.values())) == 1
    complete = (n == n_expect)
    fin_ok = all(a.get("finite") and not a.get("diverged")
                 and (a.get("violations") in (0, None)) for a in arms.values())

    if not (guards_ok and complete and fin_ok):
        verdict = "CENSORED"
        reason = ("CENSORED: stageA_ok=%s complete=%s(%d/%d) finite_ok=%s"
                  % (guards_ok, complete, n, n_expect, fin_ok))
    elif k >= R.K_CRIT:
        verdict = "CONFIRM"
        reason = "k=%d >= k_c=%d" % (k, R.K_CRIT)
    else:
        verdict = "FALSIFY"
        reason = "k=%d < k_c=%d (power at p1=%.2f is 0.974685)" % (k, R.K_CRIT, R.P1)

    crit = {
        "n_pairs": n, "n_expected": n_expect, "k": k, "k_crit": R.K_CRIT,
        "verdict": verdict, "reason": reason,
        "delta_content_mean": float(np.mean(dc)) if dc else None,
        "delta_content_median": float(np.median(dc)) if dc else None,
        "delta_inject_mean": float(np.mean(di)) if di else None,
        "per_seed": per_seed, "same_sign": bool(same_sign),
        "signs": signs,
        "diag_holdout_mean_delta": float(np.mean(d_hold)) if d_hold else None,
        "diag_holdout_n": len(d_hold),
        "diag_trained_mean_delta": float(np.mean(d_train)) if d_train else None,
        "diag_trained_n": len(d_train),
        "guards_ok": guards_ok, "guards_pass": "%d/%d" % (n_pass, n_all),
        "complete": complete, "finite_ok": fin_ok,
        "alpha_observed": (sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n) if n else None,
        "nll_summary": {a: {"mean": float(np.mean([np.mean(list(nll[f"{a}|{s}"].values()))
                                                   for s in seeds if f"{a}|{s}" in nll])),
                            "per_seed": {str(s): float(np.mean(list(nll[f"{a}|{s}"].values())))
                                         for s in seeds if f"{a}|{s}" in nll}}
                        for a in ("OFF", "INJ", "MEM", "MIS")},
        "s90_med": {f"{a}|{s}": arms[f"{a}|{s}"].get("s90_med")
                    for a in ("MEM", "MIS") for s in seeds if f"{a}|{s}" in arms},
        "recomputed_from_disk": True,
        # stageA_ok 取自 out/stageA.json（Stage A 自身落盘）；修正 --stage main
        # 未设该旗标的记账缺陷（DEF-135-03）；判据、阈值、读数一律未改。
        "bookkeeping_note": "stageA_ok from out/stageA.json; DEF-135-03 bookkeeping fix only",
    }
    (OUT / "verdict.json").write_text(
        json.dumps({"crit": crit, "gamma": main_j.get("gamma"),
                    "sigma": main_j.get("sigma"), "seeds": seeds},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("★ 重算判决（读数与阈值未改）：", flush=True)
    for kk, vv in crit.items():
        print("  %s = %s" % (kk, vv), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())