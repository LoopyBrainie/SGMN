#!/usr/bin/env python3
"""DIR-133 · 结构核：`MIS`（值错配）臂在哪些 `η` 下可存活？

**为什么需要它**：`P133-0`（`dir133/probes/eta_calib.py`）标定的是**一致写入**（写自己那条事实的真值）
的稳定区间（`η <= 1e-5`）。但 `MIS_HI` 写的是**另一条事实**的值 ⇒ `W@k - v` 的误差项
**永不收缩**且每步换方向 ⇒ 累积的秩-1 更新互相冲突。smoke 实测：`MIS_HI@1e-5` 在 ~282 步发散
（`wcΔ=846/3`、`loss→nan`、`nfin=0/18`）⇒ 按卡片 §4.5 序 1 就是 `C133-CENSORED`。

★ 本探针**只测可存活性**，不测判据：输出 `n_steps / wrel / finite`，**不打印**任何 `acc` 或结论。

★ 派生自 `dir133/R1_task133.py` 的 `run_cell`：唯一改动 = 强制臂为 `MIS_HI`、`η` 由 argv 给。
  装置、训练器、剂量、seed、写入数量全部与正式轮逐字相同。

用法：`python3 dir133/probes/probe133_vswap.py [eta1,eta2,...] [dose]`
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


def main():
    etas = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1e-6", "1e-5"])]
    dose = int(sys.argv[2]) if len(sys.argv) > 2 else R.DOSE
    seed = int(R.SEEDS[0])
    print(f"=== probe133_vswap：MIS（值错配）在 η={etas} 下的可存活性；dose={dose}、seed={seed} ===",
          flush=True)

    tok, model = R.D90.model_and_tok()
    facts, parts, csf, IT = R.P117.ground(tok)
    it = IT["SPLIT"]
    _vals, _vids, _E, En = R.P131.value_emb(model, tok, it["facts"])
    R.E_STAR = float(_E.norm(dim=-1).mean())

    rows = {}
    for eta in etas:
        R.ETA_OF["MIS_HI"] = float(eta)
        print(f"\n  跑 MIS@η={eta:g} …", flush=True)
        c = R.run_cell(seed, "MIS_HI", tok, model, it["facts"], it["tr"], it["ev"],
                       it["items_ev"], En)
        rows[f"{eta:g}"] = {
            "eta": float(eta), "n_steps": c["n_steps"], "train_diverged": c["train_diverged"],
            "n_finite": c["n_finite"], "n_points": c["n_points"],
            "W_rel_drift_max": c["W_rel_drift_max"],
            "write_calls_train_delta": c["write_calls_train_delta"],
            "loss_first50": c["loss_first50"], "loss_last50": c["loss_last50"],
            "prior_n": c["prior_n"], "sec": c["sec"],
        }
        r = rows[f"{eta:g}"]
        print(f"    n_steps={r['n_steps']}/{dose}  diverged={r['train_diverged']}  "
              f"nfin={r['n_finite']}/{r['n_points']}  wcΔ={r['write_calls_train_delta']}  "
              f"Wrel={r['W_rel_drift_max']:.3e}  loss {r['loss_first50']}→{r['loss_last50']}  "
              f"{r['sec']}s", flush=True)

    # ---- 记录（结构核，不是判据）
    rep = {"probe": "probe133_vswap", "dose": dose, "seed": seed, "arms": "MIS_HI",
           "rows": rows,
           "note": ("只测可存活性：n_steps==dose 且未发散且全 finite ⇔ 该 η 下 MIS 臂可存活。"
                    "★ 不产生任何判据判决，不打印 acc。")}
    (OUT / "probe133_vswap.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n★ 结构核结论（只关于可存活性，不关于判据）：", flush=True)
    for k, r in rows.items():
        alive = (r["n_steps"] == dose) and (not r["train_diverged"]) \
            and r["n_finite"] == r["n_points"]
        print(f"   η={k}: {'可存活' if alive else '**删失**'}"
              f"（n_steps={r['n_steps']}、diverged={r['train_diverged']}、"
              f"nfin={r['n_finite']}/{r['n_points']}）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())