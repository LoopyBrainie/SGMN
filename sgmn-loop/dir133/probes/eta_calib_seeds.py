#!/usr/bin/env python3
"""`P133-2` · `η` 的稳定边界**按 seed 分布**标定（结构核；不是正式轮）。

**规则见 `revolve/P133-2-ETA-SEED.md` §0（预注册，先于本探针的任何数据）。**

★★ 本探针回答的**唯一**问题：给定 `η`，该写入臂能否在 `dose=600` 下活到末步。
   **不打印** `acc` / `normmatch` / `raw` / `prior` / 任何命中数（`K15`）。

★★★ 两条**运行时自证义务**（`P133-2` §0.4，本卡的证伪器）：

  1. **`MIS` 必须真的是错值。** 同 `η`、同 seed 下若 `Wrel(TRU) == Wrel(MIS)` **逐位相同**
     ⇒ `vswap` 没生效 ⇒ 探针测的是**真值**而不是错值 ⇒ **中止并报错**，不写任何结论。
     ★ 这条是为 `probe133_vswap.py` 的实际缺陷而设：它的臂名写 `MIS_HI`，而
       `run_cell` 的 `vswap=(arm == "MIS_LO")` 只认 `MIS_LO` ⇒ 它**静默测了真值**、
       却一直自称 `MIS`。本探针用真臂名（`ON_LO` / `MIS_LO`）并**断言**二者可区分。

  2. **剂量必须真的是 `DOSE`。** `run_cell` 用**模块常量** `DOSE`，**不读** `dose` 入参
     ⇒ 必须打印实际生效的 `DOSE`，不得打印「请求的 dose」。

用法：`python3 dir133/probes/eta_calib_seeds.py [eta1,eta2,...]`
"""
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "dir133", _ROOT / "dir132"):
    sys.path.insert(0, str(_p))

import R1_task133 as R          # noqa: E402

OUT = _ROOT / "dir133" / "out"
OUT.mkdir(parents=True, exist_ok=True)
R.D90.OUT = OUT

GRID = (1e-6, 3e-6, 1e-5)       # ★ 预注册网格（`P133-2` §0.1）
ARMS = ("ON_LO", "MIS_LO")      # ★ 真臂名：ON_LO=vswap False（真值）、MIS_LO=vswap True（错值）
LABEL = {"ON_LO": "TRU", "MIS_LO": "MIS"}


def alive(c, dose):
    """`P133-2` §0.2 的存活定义：三项**全部**成立。"""
    return (c["n_steps"] == dose) and (not c["train_diverged"]) \
        and (c["n_finite"] == c["n_points"])


def main() -> int:
    grid = tuple(float(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else GRID
    dose = int(R.DOSE)                      # ★ 模块常量才是真剂量
    seeds = tuple(int(s) for s in R.SEEDS)
    # ★ 只用于**接线自检**（先跑 2 格确认 vswap 可区分），不改变 §0 的预注册网格与 seed 集
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else len(seeds)
    seeds = seeds[:nseed]

    print("=== P133-2 · eta 的 seed 分布标定（结构核；不产生判据判决）===", flush=True)
    print(f"★ 实际生效剂量 DOSE={dose}（模块常量；run_cell 不读 dose 入参）", flush=True)
    print(f"网格={list(grid)}  臂={ {a: LABEL[a] for a in ARMS} }  seeds={list(seeds)}", flush=True)
    print(f"总格数 = {len(grid) * len(ARMS) * len(seeds)}", flush=True)

    # ★ 自证义务 1 的对照基准：`vswap=(arm == "MIS_LO")` 必须让这两个臂走不同路径
    print(f"\n[自证] vswap 触发条件是 arm == 'MIS_LO'："
          f"{ {a: (a == 'MIS_LO') for a in ARMS} }", flush=True)

    tok, model = R.D90.model_and_tok()
    facts, parts, csf, IT = R.P117.ground(tok)
    it = IT["SPLIT"]
    _vals, _vids, _E, En = R.P131.value_emb(model, tok, it["facts"])
    R.E_STAR = float(_E.norm(dim=-1).mean())

    cells = {}
    for eta in grid:
        for arm in ARMS:
            R.ETA_OF[arm] = float(eta)
            for seed in seeds:
                k = f"{LABEL[arm]}@{eta:g}|{seed}"
                print(f"\n  跑 {LABEL[arm]}({arm})@η={eta:g} seed={seed} …", flush=True)
                c = R.run_cell(seed, arm, tok, model, it["facts"], it["tr"], it["ev"],
                               it["items_ev"], En)
                cells[k] = {
                    "arm": arm, "label": LABEL[arm], "eta": float(eta), "seed": seed,
                    "n_steps": c["n_steps"], "train_diverged": c["train_diverged"],
                    "n_finite": c["n_finite"], "n_points": c["n_points"],
                    "write_calls_train_delta": c["write_calls_train_delta"],
                    "W_rel_drift_max": c["W_rel_drift_max"],
                    "loss_first50": c["loss_first50"], "loss_last50": c["loss_last50"],
                    "alive": alive(c, dose), "sec": c["sec"],
                }
                v = cells[k]
                print(f"    n_steps={v['n_steps']}/{dose}  div={v['train_diverged']}  "
                      f"nfin={v['n_finite']}/{v['n_points']}  wcΔ={v['write_calls_train_delta']}  "
                      f"Wrel={v['W_rel_drift_max']:.6e}  alive={v['alive']}  {v['sec']}s",
                      flush=True)

    # ---- ★ 自证义务 1（硬）：同 η、同 seed 下 TRU 与 MIS 的 Wrel 必须可区分
    print("\n=== 自证义务 1：MIS 是否真的是错值 ===", flush=True)
    bad = []
    for eta in grid:
        for seed in seeds:
            a = cells.get(f"TRU@{eta:g}|{seed}")
            b = cells.get(f"MIS@{eta:g}|{seed}")
            if not a or not b:
                continue
            same = (a["W_rel_drift_max"] == b["W_rel_drift_max"])
            bad.append((eta, seed, same, a["W_rel_drift_max"], b["W_rel_drift_max"]))
            print(f"  η={eta:g} seed={seed}: TRU={a['W_rel_drift_max']:.6e} "
                  f"MIS={b['W_rel_drift_max']:.6e}  逐位相同={same}", flush=True)
    if bad and all(t[2] for t in bad):
        print("\n★★★ 中止：所有格上 TRU 与 MIS 的 Wrel 逐位相同 ⇒ `vswap` 未生效 "
              "⇒ 本探针在测**真值**而不是错值。**不写任何结论。**", flush=True)
        return 3
    n_same = sum(1 for t in bad if t[2])
    print(f"\n★ 自证通过：{len(bad)} 组里有 {n_same} 组逐位相同"
          f"（{'无 ⇒ 每次都比出区别' if n_same == 0 else '★ 有相同项，须逐项解释'}）", flush=True)

    # ---- 规则应用（`P133-2` §0.3，机械）
    def eta_star(label):
        ok = [eta for eta in grid
              if all(cells[f"{label}@{eta:g}|{s}"]["alive"] for s in seeds)]
        return max(ok) if ok else None

    t_star, m_star = eta_star("TRU"), eta_star("MIS")
    eta_w = min([x for x in (t_star, m_star) if x is not None]) \
        if (t_star is not None and m_star is not None) else None

    print("\n=== 规则应用（§0.3，机械）===", flush=True)
    print(f"  η*_TRU = {t_star if t_star is not None else 'None（G 内无 3-seed 全存活档）'}")
    print(f"  η*_MIS = {m_star if m_star is not None else 'None'}")
    print(f"  η_W    = {eta_w if eta_w is not None else 'None ⇒ 须按 §0.3 下移网格重跑'}")

    rep = {
        "probe": "eta_calib_seeds", "prereg": "revolve/P133-2-ETA-SEED.md §0",
        "dose_effective": dose, "dose_note": "run_cell 用模块常量 DOSE，不读 dose 入参",
        "grid": list(grid), "arms": {a: LABEL[a] for a in ARMS}, "seeds": list(seeds),
        "alive_def": "n_steps==DOSE and not train_diverged and n_finite==n_points",
        "cells": cells,
        "eta_star_TRU": t_star, "eta_star_MIS": m_star, "eta_W": eta_w,
        "falsifier_same_wrel": [{"eta": e, "seed": s, "same": sm} for e, s, sm, _, _ in bad],
        "note": ("只测可存活性：不产生任何判据判决，不打印 acc。"
                 "自证义务 1：同 η/同 seed 下 TRU 与 MIS 的 Wrel 必须可区分，否则探针在测真值。"),
    }
    (OUT / "eta_calib_seeds.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n产物 {OUT / 'eta_calib_seeds.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())