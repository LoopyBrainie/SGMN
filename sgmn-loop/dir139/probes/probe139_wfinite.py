#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-139 · `W→R→W_finite` 轮守卫探针 —— 读出训练后做一次**普通**有限重写，测 `S90_fin`

卡片：`revolve/DIR-139/DIRECTION_rev139_v13.md`（`REV 1.3`，`2026-12-08` 冻结）
用户授权（`Q-Cycle418-1` 答复第 2 条，原文照录）：
  「★ 唯一例外——本实验的**最后一个授权轮**：按取严先例（`DEF-136K2-003`），
   走完 `DIR-139` 冻结判决表内未执行的 `W→R→W_finite` 分支。同一卡、同一装置、同一判据，
   ≤2 个 cycle。无论结果正负：追加新证据行、结算 §7 以附录增补（旧文留档）、三闸门重跑重封。」

★★★ 本探针与 `probe139_c_repass.py`（`(c)` 轮）的关系 = **只改阶段③的性质**（卡 §12.1）：
  `(c)` 轮： make_stack → write_phase → train_read_task → storage_diag(→mid1)
              → rewrite_phase3（**guard-seeking**，逐层钳 η）→ storage_diag(→post)
              → train_read_task（R2）→ storage_diag(→mid2)
  本轮：    make_stack → write_phase → train_read_task → storage_diag(→mid1)
              → k_sq_probe（**写前先验**，自还原 W，不扰动）→ write_phase（**普通**，不钳 η）
              → storage_diag(→fin)
  ⇒ 差别**只有一处**：③ 由 `rewrite_phase3`（guard-seeking）改为 `write_phase`（普通），
    且**取消** `R2`（阶段数 4 → 3）。**没有**加判据、加网格、加种子、改任何阈值。

★★★ `W_finite` 的定义（一字不含糊，卡 §12.1）：
  `W_finite` ≡ `dir90.write_phase(model, st, chunks)` —— 模块自己的 `η = ETA_WRITE = 3e-5`、
  `ALPHA = 1.0`、`LAM = 0.05`，**不做任何 η 钳位**、**不设任何 guard 目标**、
  **不是** `rewrite_phase3`。「有限」= **一遍** 600 块的有限写 pass（不加任何预算）。

★★ 三条纪律（与 `probe139_c_repass.py` / `probe139_s90mid.py` 逐字相同）：
  1. **不读 `NLL`** —— 不构造 `make_eval_items`、不调 `measure_nll_by_fact`；
  2. **不判决** —— 只输出读数与**机械**裁决分支（`MECH-RESTORED` / `MECH-NOT-RESTORED` /
     `MECH-DIVERGENCE` / `MECH-STRADDLE` / `MECH-INVALID` 是**机械状态**，不是证据行判决）；
  3. **不扩权** —— 恰好一次普通写 pass、恰好三个阶段（卡 §12.7 第 11 条）。

★ 两个 `S90` 点（卡 §12.2，**逐字**）：
  · `S90_mid1` = ② 之后、③ 之前（**非门**，诊断；须逐位复现 `rev 1.1` 探针归档读数 ⇒ `A139-F1`）
  · `S90_fin`  = ③ 之后（★★ **本轮唯一的判据量**）
  两者全部由 `dir90.storage_diag(...)` 在**不同调用位置**量出 ⇒ 同一函数、同一组参数、同一把尺子。
  ★ 本轮**没有** `S90_post`、**没有** `S90_mid2`（那两点的存在前提是 `R2`，本轮没有 `R2`）。

★ 写侧稳定性**先验**（卡 §12.6，**写前**算、**不看**任何 `S90`）：
  单次写的误差因子 = `1 − c_ℓ`，`c_ℓ = η_ℓ·ALPHA·‖k‖²_ℓ`；`c_ℓ ≥ 1` ⇒ 该层单次写**放大**误差。
  `k_sq_probe` 逐块还原 `W` ⇒ **不扰动**状态；它是**先验量**，**预测**（**不决定**）结局。

★ `A139-F2` 的坑（已实测规避）：`k_sq_probe` 自己会 `write_calls += 600`
  （它把 `no_write` 置 False 跑前向）⇒ `write_calls` 的**增量基线必须取在 `k_sq_probe` 之后**，
  否则会把**探针自己**的 600 次写算进「③ 的写入量」⇒ 实测断言取 `Δ = 600`（③ 自己那一遍）。
"""
import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent          # dir139/probes
_ROOT = _HERE.parent.parent                              # sgmn-loop
sys.path.insert(0, str(_ROOT / "dir90"))
sys.path.insert(0, str(_ROOT / "dir137"))                # ★ k_sq_probe 在 dir137/R1_task137.py

import R1_task137 as R                                    # noqa: E402  只取 k_sq_probe（不调 crit137）
import R1_task90 as D90                                   # noqa: E402  冻结装置

OUT = _HERE.parent / "out"          # ★ dir139/out（不是 probes/out，见 DEF-408-03）
OUT.mkdir(exist_ok=True)

# 卡 §12.3 冻结网格与种子（与 `DIR-135`/`DIR-137`/`(c)` 轮**逐字相同**，不新扫）
GAMMA_GRID = [0.05, 0.15, 0.25, 0.32]
SEEDS_CHK = [20261028, 20261104, 7]
S90_GATE = 0.5

# 卡 §12.6「明显」的机械界（沿用 §11.6，先于读数写死）
OBV_FAIL = 2 * S90_GATE      # 1.0：min_seed ≥ 此值 ⇒ 明显不过
OBV_PASS = 0.7 * S90_GATE    # 0.35：max_seed ≤ 此值 ⇒ 明显过

# ★ `A139-F1` 的参照：rev 1.1 探针（`dir139/out/precheck139.json`）的 12 格归档读数，**逐位**。
#   来源：`probe139_s90mid.py` 的 `measure_s90_mid`；`(c)` 轮的 `S90_mid1` 已逐位复现同一组数。
ARCHIVE_MID1 = {
    "0.05|20261028": 1.6458884750803313,
    "0.05|20261104": 1.6445125117897987,
    "0.05|7":        1.7250785877307255,
    "0.15|20261028": 1.7173397118846574,
    "0.15|20261104": 1.7378830686211586,
    "0.15|7":        1.7287885546684265,
    "0.25|20261028": 1.7478092511494956,
    "0.25|20261104": 1.6412528107563653,
    "0.25|7":        1.7187304273247719,
    "0.32|20261028": 1.7386460130413375,
    "0.32|20261104": 1.715608892341455,
    "0.32|7":        1.694622258345286,
}

RES = {"dir": "DIR-139", "stage": "wfinite", "card": "rev 1.3",
       "pipeline": "W -> R -> W_finite -> S90_fin",
       "grid": list(GAMMA_GRID), "seeds": list(SEEDS_CHK), "s90_gate": S90_GATE,
       "obvious_bounds": {"fail_ge": OBV_FAIL, "pass_le": OBV_PASS},
       "archive_mid1": ARCHIVE_MID1,
       "rows": {}}
OWNER = {"owner": None}


def dump(name="probe139_wfinite.json"):
    p = OUT / name
    p.write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [dump] {p.relative_to(_ROOT)}", flush=True)


def _triple(model, st, facts, chunks):
    """在**当前时刻**量一次 `S90`，并算出三个口径。返回 (dev, pooled, per_layer, per)。

    ★ 与 `probe139_c_repass.py:_triple` / `probe139_s90mid.py:measure_s90_mid` 中同一段代码
      **逐字相同**（只是抽成函数复用两次）⇒ 两个点的读数出自**同一个尺子**。
    """
    dev, per = D90.storage_diag(model, st, facts, OWNER["owner"], chunks)
    pooled = float(np.median([v for e in per.values() for v in e.values()])) if per else float("nan")
    per_layer = {}
    if per:
        for li in sorted(next(iter(per.values())).keys()):
            per_layer[str(li)] = float(np.median([e[li] for e in per.values()]))
    return float(dev), pooled, per_layer, per


def measure_finite(tok, model, facts, chunks, write_facts, train_keys, gamma, seed):
    """跑 `W → R → W_finite`，在两个点各测一次 `S90`；**不读 `NLL`、不判决**。

    ★ 前两步与 `probe139_s90mid.py:measure_s90_mid` **逐字相同**（同一 rng 种子、
      同一 `train_keys`、同一组常量）⇒ `S90_mid1` 必须逐位复现 `A139-F1`。
    """
    import torch
    st = D90.make_stack(gamma=gamma, no_write=False, seed=seed)
    t0 = time.time()
    wc = D90.write_phase(model, st, chunks)                        # ① 写入（普通）
    l1, v1, d1 = D90.train_read_task(
        model, st, tok, write_facts, train_keys, random.Random(1000 + seed % 100))   # ② R1
    mid1, mid1_pool, mid1_pl, _ = _triple(model, st, write_facts, chunks)            # mid1（非门）
    t_mid1 = time.time()

    # ---- 写前先验（卡 §12.6）：η0、‖k‖²、c_ℓ = η0·ALPHA·‖k‖² ----
    eta0 = {str(li): float(m.eta) for li, m in st.mems.items()}
    ksq = R.k_sq_probe(model, st, chunks)                          # ★ 自还原 W ⇒ 不扰动状态
    wc_after_prior = {str(li): int(m.write_calls) for li, m in st.mems.items()}
    # ★ 键**一律用 str**（`ksq` 的原始键可能是 int）⇒ 落盘后 `--resume` 仍可复算（卡 §12.5 `A139-F4`）
    c_prior = {}
    for li in st.mems:
        k = float(ksq[li] if li in ksq else ksq[str(li)])
        c_prior[str(li)] = float(eta0[str(li)]) * float(D90.ALPHA) * k

    # ---- ③ W_finite：普通 write_phase（**不钳 η**、不设 guard 目标） ----
    D90.write_phase(model, st, chunks)
    wc_after_write = {str(li): int(m.write_calls) for li, m in st.mems.items()}
    wc_delta = {li: int(wc_after_write[li] - wc_after_prior[li]) for li in wc_after_write}
    eta1 = {str(li): float(m.eta) for li, m in st.mems.items()}
    fin, fin_pool, fin_pl, _ = _triple(model, st, write_facts, chunks)               # ★ fin = 判据量

    # ---- 装置健康 ----
    w_finite = {}
    w_norm = {}
    for li, m in st.mems.items():
        W = D90.W_of(m)
        w_finite[li] = bool(torch.isfinite(W).all())
        w_norm[li] = float(W.norm())
    st.remove()
    return {"gamma": gamma, "seed": seed,
            # ---- 判据量 ----
            "s90_fin": fin, "s90_fin_pooled": fin_pool, "s90_fin_per_layer": fin_pl,
            # ---- 诊断点 ----
            "s90_mid1": mid1, "s90_mid1_pooled": mid1_pool, "s90_mid1_per_layer": mid1_pl,
            # ---- 写侧先验（写前算） ----
            "eta0": eta0, "eta_after": eta1,
            "k_sq": {str(k): v for k, v in ksq.items()},
            "c_prior": {str(k): v for k, v in c_prior.items()},
            "write_calls_delta_wfinite": {str(k): v for k, v in wc_delta.items()},
            # ---- 装置健康 ----
            "w_finite": {str(k): v for k, v in w_finite.items()},
            "w_norm": {str(k): v for k, v in w_norm.items()},
            "s90_fin_is_finite": bool(fin == fin and abs(fin) != float("inf")),
            # ---- 非仪器故障的证据 ----
            "diverged": bool(d1), "violations": [v1],
            "nll_note": "本探针不读 NLL（卡 §12.7；探针纪律同 rev 1.0 §4）",
            "final_loss": [float(np.mean(l1[-50:])) if l1 else None],
            "write_calls": wc,
            "sec": round(time.time() - t0, 1),
            "sec_split": {"to_mid1": round(t_mid1 - t0, 1),
                          "mid1_to_end": round(time.time() - t0 - (t_mid1 - t0), 1)}}


def select(fin_by_gamma, pooled_by_gamma=None):
    """卡 §12.3 机械选点 + §12.4 五分支裁决（优先级逐字沿用卡 §12.4）。"""
    def _fin(v):
        return [x for x in v if x is not None and x == x and abs(x) != float("inf")]

    def _ok_strict(g):        # 读法 A：3 seed 全部 ≤ gate
        v = _fin(fin_by_gamma[g])
        return bool(v) and len(v) == len(fin_by_gamma[g]) and all(x <= S90_GATE for x in v)

    def _ok_median(g):        # 读法 B：3 seed 中位数 ≤ gate
        v = _fin(fin_by_gamma[g])
        return bool(v) and float(np.median(v)) <= S90_GATE

    okA = [g for g in GAMMA_GRID if _ok_strict(g)]
    okB = [g for g in GAMMA_GRID if _ok_median(g)]
    pickA = max(okA) if okA else None
    pickB = max(okB) if okB else None

    pickP = None
    if pooled_by_gamma:
        okP = [g for g in GAMMA_GRID
               if pooled_by_gamma[g] and all(x == x and abs(x) != float("inf")
                                             and x <= S90_GATE for x in pooled_by_gamma[g])]
        pickP = max(okP) if okP else None

    # 卡 §12.6「明显」的机械界
    allv = [x for g in GAMMA_GRID for x in _fin(fin_by_gamma[g])]
    any_nonfinite = any((x is None or x != x or abs(x) == float("inf"))
                         for g in GAMMA_GRID for x in fin_by_gamma[g])
    st = {"ok_strict": okA, "ok_median": okB,
          "pick_strict": pickA, "pick_median": pickB, "pick_pooled": pickP,
          "ambiguous": bool(pickA != pickB),
          "pooled_disagrees": bool(pickP is not None and pickP != pickA),
          "picked": pickA,
          "any_nonfinite_cell": bool(any_nonfinite),
          'rule': 'max γ with all-seed S90_fin_dev<=0.5 (dev口径,读法A严); 无则 INFEASIBLE-POWER'}
    if allv:
        st["min_all"], st["max_all"] = float(min(allv)), float(max(allv))
        st["obviously_fail"] = bool(min(allv) >= OBV_FAIL)
        st["obviously_pass"] = bool(max(allv) <= OBV_PASS)
    st["straddles_gate"] = bool(any(
        (min(_fin(fin_by_gamma[g])) <= S90_GATE < max(_fin(fin_by_gamma[g])))
        or (min(_fin(fin_by_gamma[g])) < S90_GATE <= max(_fin(fin_by_gamma[g])))
        for g in GAMMA_GRID if len(_fin(fin_by_gamma[g])) >= 1))

    # ★ §12.4 的五分支，按优先级**首次命中即定**
    if pickA is not None:
        st["mech_branch"] = "MECH-RESTORED"
    elif any_nonfinite:
        st["mech_branch"] = "MECH-DIVERGENCE"
    elif st["straddles_gate"]:
        st["mech_branch"] = "MECH-STRADDLE"
    else:
        st["mech_branch"] = "MECH-NOT-RESTORED"
    return st


def stage_a(rows):
    """卡 §12.5 的 `A139-F1..F4`（**阻断式**）。返回逐条明细。"""
    out = []
    # A139-F1：`S90_mid1` 逐位复现 rev 1.1 归档读数
    bad = []
    for k, v in rows.items():
        ref = ARCHIVE_MID1.get(k)
        if ref is None or v["s90_mid1"] != ref:
            bad.append({"cell": k, "got": v["s90_mid1"], "ref": ref})
    out.append(("A139-F1", "S90_mid1 逐位复现 rev 1.1 归档读数", not bad, bad))
    # A139-F2：③ 确实执行（逐层 Δ = 600；基线取在 k_sq_probe 之后 ⇒ 不含探针自己的 600）
    bad = [{"cell": k, "delta": v["write_calls_delta_wfinite"]}
           for k, v in rows.items()
           if any(int(x) != 600 for x in v["write_calls_delta_wfinite"].values())]
    out.append(("A139-F2", "③ 普通写确实执行：逐层 write_calls 增量 = 600", not bad, bad))
    # A139-F3：③ 未钳 η（逐层写前写后逐位相同）
    bad = [{"cell": k, "eta0": v["eta0"], "eta_after": v["eta_after"]}
           for k, v in rows.items()
           if any(abs(float(v["eta0"][li]) - float(v["eta_after"][li])) > 1e-12
                  for li in v["eta0"])]
    out.append(("A139-F3", "③ 未钳 η：逐层 |Δη| ≤ 1e-12（证明是普通写而非 rewrite_phase3）",
                not bad, bad))
    # A139-F4：写前先验已落盘且可复算（c_ℓ = η0·ALPHA·k_sq）
    bad = []
    for k, v in rows.items():
        for li in v["c_prior"]:
            want = float(v["eta0"][li]) * float(D90.ALPHA) * float(v["k_sq"][li])
            if abs(want - float(v["c_prior"][li])) > 1e-9 * max(abs(want), 1.0):
                bad.append({"cell": k, "layer": li, "want": want, "got": v["c_prior"][li]})
    out.append(("A139-F4", "写侧稳定性先验 c_ℓ = η0·ALPHA·‖k‖² 已落盘且可复算", not bad, bad))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="wfinite", choices=["wfinite"])
    ap.add_argument("--seeds", default="")
    ap.add_argument("--resume", default="", help="从已落盘 JSON 续跑，跳过已有格")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(SEEDS_CHK)
    RES["seeds"] = seeds
    if a.resume and pathlib.Path(a.resume).is_file():
        old = json.loads(pathlib.Path(a.resume).read_text(encoding="utf-8"))
        RES["rows"] = old.get("rows", {})
        print(f"★ 续跑：已载入 {len(RES['rows'])} 格", flush=True)

    tok, model = D90.model_and_tok()
    D90.SEEDS = list(seeds)
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    OWNER["owner"] = owner
    # ★ 与 `dir137.main` / `probe139_s90mid.py` / `probe139_c_repass.py` **逐字相同**的分区
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]

    print(f"事实 {len(facts)}；块 {len(chunks)}×{D90.CHUNK}；γ 网格 {GAMMA_GRID}；seeds {seeds}",
          flush=True)
    print("★★ `W_finite` 轮：W → R → **普通** write_phase → 测 `S90_fin`；"
          "**不读 NLL**、**不判决**", flush=True)
    print(f"★★ 守卫门 {S90_GATE}；明显不过界 min≥{OBV_FAIL}；明显过界 max≤{OBV_PASS}", flush=True)

    t_all = time.time()
    for gamma in GAMMA_GRID:
        for seed in seeds:
            key = f"{gamma}|{seed}"
            if key in RES["rows"]:
                print(f"  [skip] γ={gamma:.4f} seed={seed}（已有）", flush=True)
                continue
            print(f"  [f] γ={gamma:.4f} seed={seed} …", flush=True)
            row = measure_finite(tok, model, facts, chunks, facts, train_keys, gamma, seed)
            RES["rows"][key] = row
            dump()          # ★ 每条即落盘（`DEF-397-08` 教训）
            cmax = max(row["c_prior"].values()) if row["c_prior"] else float("nan")
            print(f"      mid1={row['s90_mid1']:.6f}（参照 {ARCHIVE_MID1.get(key)}）"
                  f" ★fin={row['s90_fin']:.6f} finite_W={row['w_finite']}"
                  f" max c_ℓ={cmax:.4g} Δwc={row['write_calls_delta_wfinite']}"
                  f" {row['sec']}s", flush=True)

    fin_by_gamma, pooled_by_gamma = {}, {}
    for g in GAMMA_GRID:
        fin_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_fin"] for s in seeds
                           if f"{g}|{s}" in RES["rows"]]
        pooled_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_fin_pooled"] for s in seeds
                              if f"{g}|{s}" in RES["rows"]]
    RES["selection"] = select(fin_by_gamma, pooled_by_gamma)

    # ★ Stage A（阻断式）：任一失败 ⇒ 整轮 `INVALID`
    sa = stage_a(RES["rows"])
    RES["stage_a"] = [{"id": i, "assert": t, "passed": bool(ok), "detail": det}
                      for (i, t, ok, det) in sa]
    all_ok = all(ok for (_i, _t, ok, _d) in sa)
    print("\n★ Stage A（卡 §12.5，阻断式）", flush=True)
    for (i, t, ok, det) in sa:
        print(f"  {'✓' if ok else '✗'} {i}: {t}" + ("" if ok else f"  ✗ {det[:3]}"), flush=True)

    print("\n★ `S90` 两点网格汇总（只此一张表，不含 NLL）", flush=True)
    print(f"  {'γ':>6}  " + "  ".join(f"s{s}:mid1/fin" for s in seeds), flush=True)
    for g in GAMMA_GRID:
        cells = []
        for s in seeds:
            r = RES["rows"].get(f"{g}|{s}")
            cells.append("  —  " if r is None else
                         f"{r['s90_mid1']:.3f}/{r['s90_fin']:.3f}")
        print(f"  {g:>6.2f}  " + "  ".join(cells), flush=True)

    sel = RES["selection"]
    print(f"\n★ 选点（判据量 = `S90_fin`）：读法A(严) ⇒ γ={sel['pick_strict']}"
          f"；读法B(中位) ⇒ γ={sel['pick_median']}；pooled ⇒ γ={sel['pick_pooled']}", flush=True)
    print(f"  歧义(seed聚合)={sel['ambiguous']} 歧义(聚合口径)={sel['pooled_disagrees']}"
          f" 跨门={sel.get('straddles_gate')} 非有限格={sel.get('any_nonfinite_cell')}", flush=True)
    print(f"  全域 min={sel.get('min_all')} max={sel.get('max_all')}"
          f" 明显不过={sel.get('obviously_fail')} 明显过={sel.get('obviously_pass')}", flush=True)
    print(f"★ 机械裁决分支（卡 §12.4 优先级）：**{sel['mech_branch']}**", flush=True)
    if sel["picked"] is None:
        print('★★ 机械选点：`INFEASIBLE-POWER`（网格内**无** γ 满足 `S90_fin ≤ 0.5`）', flush=True)
        RES["verdict_mechanical"] = "INFEASIBLE-POWER"
    else:
        print(f"★★ 机械选点：采纳工作点 γ={sel['picked']}（卡 §12.3 规则，先于读数冻结）", flush=True)
        RES["verdict_mechanical"] = "WORKPOINT-SELECTED"
    RES["stage_a_passed"] = bool(all_ok)
    if not all_ok:
        print("★★ Stage A 失败 ⇒ 整轮 `INVALID`（卡 §12.5；不许降点重跑）", flush=True)
    RES["sec_total"] = round(time.time() - t_all, 1)
    dump()
    print(f"\n★ 完成：{RES['sec_total']}s ⇒ dir139/out/probe139_wfinite.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
