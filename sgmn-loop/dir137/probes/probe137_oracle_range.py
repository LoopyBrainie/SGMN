#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""`P137-1` —— 装置**可用域**探针：`ORACLE` 项准确率 vs `γ`。

★ 为什么需要它（本探针的来由，非预设）：
  `Cycle 395` 的 `Stage A` 实测 `A137-7` 红：`ρ=0.15` 的 `ORACLE acc_item=1.0000`，
  而 `ρ=0.60`（`γ*=0.593`）只有 `0.6042`。
★ 机制（读装置源码得出，非猜）：`LayerMem.read()` 的注入是
  `m = Wo @ W @ Wq @ c` —— 由**输入**算出，`W = W0 + U Vᵀ`，而 `W0` 是**随机非零**矩阵。
  ⇒ **即使完全无写入**（`OFF`），读取路径仍在注入 `γ·m`，`m ≠ 0`。
  ⇒ `γ` 大到一定程度后，这个**与内容无关的基准注入**会压垮上下文读取。
★ 本探针**只读守卫量**（`ORACLE acc_item`），**不读**任何判据量（`NLL_MEM`/`NLL_MIS`/`Δ`）
  ⇒ 不构成对 `DIR-137` 判据的偷看（卡 §9 `K16`）。

产出：`dir137/out/oracle_range137.json`，含逐 `γ` 的 `acc_item` 与 `0.90` 门的位置。
"""
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent          # dir137/probes
_ROOT = _HERE.parent.parent                               # sgmn-loop
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "dir90"))
sys.path.insert(0, str(_ROOT / "dir137"))        # ★ R1_task137 在 dir137/ 下（首次漏了这行）

import R1_task137 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402

OUT = _ROOT / "dir137" / "out"
# ★★ `Cycle 395` 修（advisor 咬中的第 ① 条）：原版用 `GAMMAS` 里一个手写的 `0.593` 代表
#   `ρ=0.60`，但 `ρ=0.60` 的**实际** `γ*` 按 seed 是 `0.60139/0.58615/0.59165`（见 `rho.json`）
#   ⇒ 原版**不是在正式轮实际用的 `γ*` 上测的**，其「可用域 ρ≤0.2966」结论**不成立**。
#   ⇒ 改为：① 用**每个 (ρ,seed) 的实际 `γ*`** 逐点测；② 在 `0.2966–0.45` 之间**加密**定位边界。
#   ★ 仍只读 ORACLE 守卫量，**不读**任何判据量（`K16`）。
GRID_RHO = (0.05, 0.15, 0.2966, 0.45, 0.60)     # 冻结网格（用其实际 γ*）
DENSE_GAMMA = (0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44)   # 边界加密（γ 轴）
GAMMA_ZERO = 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    gate = 0.90
    rows = []

    # ---- ① γ=0 基线（定义上的尺子上限）
    acc, n, _ = R.run_oracle(tok, model, facts, GAMMA_ZERO)
    rows.append({"label": "gamma=0", "gamma": GAMMA_ZERO,
                 "acc_item": float(acc), "n_item": int(n)})
    print("  γ=0.0        acc_item=%.4f  n=%d" % (acc, n), flush=True)

    # ---- ② 冻结网格的**实际 γ***（逐 seed；用归档 rho.json，不重解）
    arch = json.loads((_ROOT / "dir136" / "out" / "rho.json").read_text(encoding="utf-8"))
    rr = (arch.get("rho_scan") or {}).get("rows") or {}
    print("\n=== 冻结网格实际 γ* 下逐点（每点取三 seed 的 γ* 各测一次）===", flush=True)
    for rho in GRID_RHO:
        per = rr.get(str(rho)) or {}
        for seed, v in sorted(per.items()):
            g = float(v["gamma_star"])
            acc, n, _ = R.run_oracle(tok, model, facts, g)
            rows.append({"label": "rho=%.4f|seed=%s" % (rho, seed), "rho": rho,
                         "seed": int(seed), "gamma": g,
                         "acc_item": float(acc), "n_item": int(n)})
            print("  ρ=%-7.4f seed=%-9s γ*=%.5f  acc_item=%.4f  %s"
                  % (rho, seed, g, acc, "≥0.90 ✔" if acc >= gate else "★<0.90"),
                  flush=True)

    # ---- ③ 边界加密（γ 轴；与 ρ 无关，纯定位装置能力边界）
    print("\n=== γ 轴边界加密（0.30–0.44）===", flush=True)
    for g in DENSE_GAMMA:
        acc, n, _ = R.run_oracle(tok, model, facts, g)
        rows.append({"label": "dense", "gamma": g,
                     "acc_item": float(acc), "n_item": int(n)})
        print("  γ=%.4f  acc_item=%.4f  %s"
              % (g, acc, "≥0.90 ✔" if acc >= gate else "★<0.90"), flush=True)

    ok = [r["gamma"] for r in rows if r["acc_item"] >= gate]
    bad = [r["gamma"] for r in rows if r["acc_item"] < gate]
    res = {"probe": "P137-1", "gate": gate, "rows": rows,
           "gamma_ok": ok, "gamma_bad": bad,
           "gamma_max_ok": max(ok) if ok else None,
           "gamma_min_bad": min(bad) if bad else None,
           "note": ("只读 ORACLE 守卫量，未读任何判据量（NLL_MEM/NLL_MIS/Δ）。"
                    "★ 离散点读数，**不**证明连续可用域；边界在 "
                    "gamma_max_ok 与 gamma_min_bad 之间，未测缝隙不得外推。")}
    (OUT / "oracle_range137.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  尺子可用（≥%.2f）的 γ: %s" % (gate, ok), flush=True)
    print("  尺子失效（<%.2f）的 γ: %s" % (gate, bad), flush=True)
    print("  ⇒ γ_max_ok = %s ; γ_min_bad = %s" % (res["gamma_max_ok"], res["gamma_min_bad"]),
          flush=True)
    print("  ★ 边界①：本探针只说明「该 γ 下模型还能读上下文」，**不**说明该 γ 下判据有解释力。",
          flush=True)
    print("  ★ 边界②：读数是**离散点**；边界在 γ_max_ok 与 γ_min_bad 之间，缝隙未测不得外推。",
          flush=True)
    print("  ★ 边界③：`acc_item<0.90` 只能称「按本卡门不可准入」，**不**得泛化为「读路径崩溃」。",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())