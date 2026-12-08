#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-139 · `(c)` 轮守卫探针 —— `W → R → W* → R` 后测 `S90_mid2`

卡片：`revolve/DIR-139/DIRECTION_rev139_v12.md`（`REV 1.2`，`2026-12-08` 冻结）
用户授权（`Q-Cycle409-1` 答复第 2 条，原文）：
  「授权范围：**仅一轮 (c)**（`W→R→W*→R` 后测 `S90_mid`），**同一装置、同一判据、只改阶段顺序**；
   若结果落入第三态/歧义，才许在同一卡内补 `W→R→W_finite` 一轮作裁决。」

★★★ 本探针与 `probe139_s90mid.py` 的关系 = **只改测量层**（Round standard §2）
  `measure_s90_mid` 的流程：
      make_stack → write_phase → train_read_task → storage_diag
  本文件 `measure_c` 的流程：
      make_stack → write_phase → train_read_task → storage_diag(→mid1)
                 → rewrite_phase3 → storage_diag(→post)
                 → train_read_task → storage_diag(→mid2)
  ⇒ 前三步**逐字相同**；新增的只有「阶段③ + 第二次读出训练」这一对，以及随之多出的两次 `storage_diag`。
  ★ 这就是用户授权的「只改阶段顺序」：**没有加预算**（`READ_STEPS`/`READ_LR`/`CLIP`/`train_keys`
    全部逐字未动），只是把同一段读出训练**再走一遍**。

★★ 为何放在 `probes/` 且**不叫** `precheck139*.py`（沿用 `REV 1.1` 的 `DEF-408-02` 处置）：
  `K17` 的操作性判据是「`precheck|blind|struct` 命名的脚本，其 import 不得含 `R1_task*`」。
  本探针**必须** import `dir137/R1_task137.py` 才能拿到 `rewrite_phase3`（阶段③ 的唯一实现），
  且**必须** import 冻结装置 `dir90` 才能建栈跑前向 ⇒ 只要叫 `precheck*` 就必判 FAIL、无出路。
  ★ 先例（不是新发明）：`dir137/probes/probe137_oracle_range.py` 同样 `import R1_task137`，
    同处 `probes/`，`K17` 不扫它、`K21`（`probe*.py` 不得落 `dir*/` 根）也满足。
  ★ 实质约束不变：本文件**不调用** `crit137`（`R1_task137` 里的结局判定器），
    只调用 `rewrite_phase3` —— 与 `probe137_oracle_range.py` 同一用法。

★★ 三条纪律（与 `probe139_s90mid.py` 逐字相同）：
  1. **不读 `NLL`** —— 不构造 `make_eval_items`、不调 `measure_nll_by_fact`；
  2. **不判决** —— 只输出读数与一个**机械**选点结果，不含 `CONFIRM`/`FALSIFY` 字样
     （`INFEASIBLE-POWER` / `WORKPOINT-SELECTED` 是**机械选点状态**，不是判据结局）；
  3. **不扩权** —— 恰好一次 R2，参数与 R1 逐字相同（卡 §8′ 第 8 条）。

★★ 三个 `S90` 点（卡 §1.3.1，**逐字**）：
  · `S90_mid1` = ② 之后、③ 之前（**非门**，诊断；须与 `probe139_s90mid.py` 的 12 格逐位复现 ⇒ `A139-C1`）
  · `S90_post` = ③ 之后、②′ 之前（**恒等式**，`DEF-390-01`；**非门**，诊断）
  · `S90_mid2` = ②′ 之后（★ **本轮的守卫** ⇒ `A139-C2`）
  三者全部由 `dir90.storage_diag(...)` 在**不同调用位置**量出 ⇒ 同一函数、同一组参数、同一把尺子。

★ 选点规则（卡 §3.1′，**冻结、先于读数**）：
  对每个 `γ ∈ Γ` 测 3 seed 的 `S90_mid2`，选**满足「3 seed 全部 ≤ 0.5」的最大 `γ`**；
  无一满足 ⇒ `INFEASIBLE-POWER`（机械状态）。
★ 两处口径歧义（卡 §3.1′.1，**逐字沿用** `probe139_s90mid.py` 的预注册，不为本轮重拍）：
  · 聚合口径：选点用 `_dev`（与 `DIR-135` 的 `1.70` 锚同口径），`_pooled` 一并落盘；
  · 跨 seed 聚合：按**读法 A（严）**执行，两读法不一致 ⇒ `ambiguous=True` 留档。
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
sys.path.insert(0, str(_ROOT / "dir137"))                # ★ rewrite_phase3 在 dir137/R1_task137.py

import R1_task137 as R                                    # noqa: E402  只取 rewrite_phase3（不调 crit137）
import R1_task90 as D90                                   # noqa: E402  冻结装置

OUT = _HERE.parent / "out"          # ★ dir139/out（不是 probes/out，见 DEF-408-03）
OUT.mkdir(exist_ok=True)

# 卡 §3 冻结网格与种子（与 `DIR-135`/`DIR-137` 逐字相同，不新扫）
GAMMA_GRID = [0.05, 0.15, 0.25, 0.32]
SEEDS_CHK = [20261028, 20261104, 7]
S90_GATE = 0.5

# 卡 §1.5「明显」的机械界（先于读数写死）
OBV_FAIL = 2 * S90_GATE      # 1.0：min_seed ≥ 此值 ⇒ 明显不过
OBV_PASS = 0.7 * S90_GATE    # 0.35：max_seed ≤ 此值 ⇒ 明显过

RES = {"dir": "DIR-139", "stage": "c_repass", "card": "rev 1.2",
       "pipeline": "W -> R -> W* -> R -> S90_mid2",
       "grid": list(GAMMA_GRID), "seeds": list(SEEDS_CHK), "s90_gate": S90_GATE,
       "obvious_bounds": {"fail_ge": OBV_FAIL, "pass_le": OBV_PASS},
       "rows": {}}
OWNER = {"owner": None}


def dump(name="probe139_c.json"):
    p = OUT / name
    p.write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [dump] {p.relative_to(_ROOT)}", flush=True)


def _triple(model, st, facts, chunks):
    """在**当前时刻**量一次 `S90`，并算出三个口径。返回 (dev, pooled, per_layer, per)。

    ★ 与 `probe139_s90mid.py:measure_s90_mid` 中同一段代码**逐字相同**（只是抽成函数复用三次），
      以保证三个点的读数出自**同一个尺子**。
    """
    dev, per = D90.storage_diag(model, st, facts, OWNER["owner"], chunks)
    pooled = float(np.median([v for e in per.values() for v in e.values()])) if per else float("nan")
    per_layer = {}
    if per:
        for li in sorted(next(iter(per.values())).keys()):
            per_layer[str(li)] = float(np.median([e[li] for e in per.values()]))
    return float(dev), pooled, per_layer, per


def measure_c(tok, model, facts, chunks, write_facts, train_keys, gamma, seed):
    """跑 `W → R → W* → R`，在三个点各测一次 `S90`；**不读 `NLL`、不判决**。

    ★ 前三步与 `probe139_s90mid.py:measure_s90_mid` **逐字相同**（同一 rng 种子、
      同一 `train_keys`、同一组常量）⇒ `S90_mid1` 必须逐位复现 `A139-C1`。
    """
    import torch
    st = D90.make_stack(gamma=gamma, no_write=False, seed=seed)
    t0 = time.time()
    wc = D90.write_phase(model, st, chunks)                        # ① 写入
    l1, v1, d1 = D90.train_read_task(
        model, st, tok, write_facts, train_keys, random.Random(1000 + seed % 100))   # ② R1
    mid1, mid1_pool, mid1_pl, _ = _triple(model, st, write_facts, chunks)            # mid1（非门）
    t_mid1 = time.time()

    ph3 = R.rewrite_phase3(model, st, chunks)                      # ③ W*（逐层钳 η）
    post, post_pool, post_pl, _ = _triple(model, st, write_facts, chunks)            # post（恒等式）
    t_post = time.time()

    l2, v2, d2 = D90.train_read_task(
        model, st, tok, write_facts, train_keys, random.Random(1000 + seed % 100))   # ②′ R2
    mid2, mid2_pool, mid2_pl, _ = _triple(model, st, write_facts, chunks)            # ★ mid2 = 守卫

    fin = bool(all(torch.isfinite(D90.W_of(m)).all() for m in st.mems.values()))
    # `A139-C3`：阶段③ 真的改了 W 吗（逐层相对变化 + write_calls 增量）
    wrel = {}
    for li, m in st.mems.items():
        W, W0 = D90.W_of(m), m.W0.detach()
        wrel[li] = float((W - W0).norm() / max(float(W0.norm()), 1e-30))
    st.remove()
    return {"gamma": gamma, "seed": seed,
            # ---- 守卫（选点用）----
            "s90_mid2": mid2, "s90_mid2_pooled": mid2_pool, "s90_mid2_per_layer": mid2_pl,
            # ---- 诊断两点 ----
            "s90_mid1": mid1, "s90_mid1_pooled": mid1_pool, "s90_mid1_per_layer": mid1_pl,
            "s90_post": post, "s90_post_pooled": post_pool, "s90_post_per_layer": post_pl,
            # ---- 阶段③ 台账（`A139-C3` 归因守卫）----
            "phase3": {"k_sq": ph3["k_sq"], "eta_eff": ph3["eta_eff"],
                       "contraction": ph3["contraction"],
                       "write_calls_delta": ph3["write_calls_delta"],
                       "eta_restored": ph3["eta_restored"], "error": ph3["error"]},
            "w_rel": wrel,
            # ---- 非仪器故障的证据 ----
            "finite": fin, "diverged": bool(d1 or d2), "violations": [v1, v2],
            "nll_note": "本探针不读 NLL（卡 §8′；探针纪律同 rev 1.0 §4）",
            "final_loss": [float(np.mean(l1[-50:])) if l1 else None,
                           float(np.mean(l2[-50:])) if l2 else None],
            "write_calls": wc,
            "sec": round(time.time() - t0, 1),
            "sec_split": {"to_mid1": round(t_mid1 - t0, 1),
                          "mid1_to_post": round(t_post - t_mid1, 1),
                          "post_to_end": round(time.time() - t0 - (t_post - t0), 1)}}


def select(mid2_by_gamma, pooled_by_gamma=None):
    """卡 §3.1′ 机械选点 + 两处口径歧义的双读法对照（均为 `probe139_s90mid.py` 的逐字沿用）。"""
    def _ok_strict(g):        # 读法 A：3 seed 全部 ≤ gate
        v = mid2_by_gamma[g]
        return bool(v) and all(x is not None and x == x and x <= S90_GATE for x in v)

    def _ok_median(g):        # 读法 B：3 seed 中位数 ≤ gate
        v = [x for x in mid2_by_gamma[g] if x is not None and x == x]
        return bool(v) and float(np.median(v)) <= S90_GATE

    okA = [g for g in GAMMA_GRID if _ok_strict(g)]
    okB = [g for g in GAMMA_GRID if _ok_median(g)]
    pickA = max(okA) if okA else None
    pickB = max(okB) if okB else None

    pickP = None
    if pooled_by_gamma:
        okP = [g for g in GAMMA_GRID
               if pooled_by_gamma[g] and all(x == x and x <= S90_GATE
                                            for x in pooled_by_gamma[g])]
        pickP = max(okP) if okP else None

    # 卡 §1.5：第三态/歧义的机械界
    allv = [x for g in GAMMA_GRID for x in mid2_by_gamma[g] if x is not None and x == x]
    st = {"ok_strict": okA, "ok_median": okB,
          "pick_strict": pickA, "pick_median": pickB, "pick_pooled": pickP,
          "ambiguous": bool(pickA != pickB),
          "pooled_disagrees": bool(pickP is not None and pickP != pickA),
          "picked": pickA,
          'rule': 'max γ with all-seed S90_mid2_dev<=0.5 (dev口径,读法A严); 无则 INFEASIBLE-POWER'}
    if allv:
        st["min_all"], st["max_all"] = float(min(allv)), float(max(allv))
        st["obviously_fail"] = bool(min(allv) >= OBV_FAIL)
        st["obviously_pass"] = bool(max(allv) <= OBV_PASS)
        # `A139-C2`：选出的工作点上 3 seed 是否全部 ≤ 门
        st["gate_all_seeds_at_pick"] = (
            None if pickA is None else
            bool(all(x <= S90_GATE for x in mid2_by_gamma[pickA])))
        # 卡 §1.5：跨 seed 离散跨越门 ⇒ 算歧义
        st["straddles_gate"] = bool(any(
            (min(v) <= S90_GATE < max(v)) or (min(v) < S90_GATE <= max(v))
            for g in GAMMA_GRID for v in [mid2_by_gamma[g]] if v))
        st["needs_wfinite_round"] = bool(st["straddles_gate"]) or bool(
            st["ambiguous"] and (pickA is None) != (pickB is None))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="c_repass", choices=["c_repass"])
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
    # ★ 与 `dir137.main` / `probe139_s90mid.py` **逐字相同**的分区
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]

    print(f"事实 {len(facts)}；块 {len(chunks)}×{D90.CHUNK}；γ 网格 {GAMMA_GRID}；seeds {seeds}",
          flush=True)
    print("★★ `(c)` 轮：W → R → W* → R 后测 `S90_mid2`；**不读 NLL**、**不判决**", flush=True)
    print(f"★★ 守卫门 {S90_GATE}；明显不过界 min≥{OBV_FAIL}；明显过界 max≤{OBV_PASS}", flush=True)

    t_all = time.time()
    for gamma in GAMMA_GRID:
        for seed in seeds:
            key = f"{gamma}|{seed}"
            if key in RES["rows"]:
                print(f"  [skip] γ={gamma:.4f} seed={seed}（已有）", flush=True)
                continue
            print(f"  [c] γ={gamma:.4f} seed={seed} …", flush=True)
            row = measure_c(tok, model, facts, chunks, facts, train_keys, gamma, seed)
            RES["rows"][key] = row
            dump()          # ★ 每条即落盘（`DEF-397-08` 教训）
            print(f"      mid1={row['s90_mid1']:.6f} post={row['s90_post']:.6f} "
                  f"★mid2={row['s90_mid2']:.6f} finite={row['finite']} "
                  f"div={row['diverged']} η_restore={row['phase3']['eta_restored']} "
                  f"{row['sec']}s", flush=True)

    mid2_by_gamma, pooled_by_gamma = {}, {}
    for g in GAMMA_GRID:
        mid2_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_mid2"] for s in seeds
                            if f"{g}|{s}" in RES["rows"]]
        pooled_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_mid2_pooled"] for s in seeds
                              if f"{g}|{s}" in RES["rows"]]
    RES["selection"] = select(mid2_by_gamma, pooled_by_gamma)

    print("\n★ `S90` 三点网格汇总（只此一张表，不含 NLL）", flush=True)
    print(f"  {'γ':>6}  " + "  ".join(f"s{s}:mid1/post/mid2" for s in seeds), flush=True)
    for g in GAMMA_GRID:
        cells = []
        for s in seeds:
            r = RES["rows"].get(f"{g}|{s}")
            cells.append("  —  " if r is None else
                         f"{r['s90_mid1']:.3f}/{r['s90_post']:.3f}/{r['s90_mid2']:.3f}")
        print(f"  {g:>6.2f}  " + "  ".join(cells), flush=True)

    sel = RES["selection"]
    print(f"\n★ 选点（判据量 = `S90_mid2`）：读法A(严) ⇒ γ={sel['pick_strict']}"
          f"；读法B(中位) ⇒ γ={sel['pick_median']}；pooled ⇒ γ={sel['pick_pooled']}", flush=True)
    print(f"  歧义(seed聚合)={sel['ambiguous']} 歧义(聚合口径)={sel['pooled_disagrees']}"
          f" 跨门={sel.get('straddles_gate')}", flush=True)
    print(f"  全域 min={sel.get('min_all')} max={sel.get('max_all')}"
          f" 明显不过={sel.get('obviously_fail')} 明显过={sel.get('obviously_pass')}", flush=True)
    if sel["picked"] is None:
        print('★★ 机械选点：`INFEASIBLE-POWER`（网格内**无** γ 满足 `S90_mid2 ≤ 0.5`）',
              flush=True)
        RES["verdict_mechanical"] = "INFEASIBLE-POWER"
    else:
        print(f"★★ 机械选点：采纳工作点 γ={sel['picked']}（卡 §3.1′ 规则，先于读数冻结）",
              flush=True)
        RES["verdict_mechanical"] = "WORKPOINT-SELECTED"
    if sel.get("needs_wfinite_round"):
        print("★★ 落入第三态/歧义 ⇒ 卡 §1.5 允许在同一卡内补 `W→R→W_finite` 一轮作裁决",
              flush=True)
    RES["sec_total"] = round(time.time() - t_all, 1)
    dump()
    print(f"\n★ 完成：{RES['sec_total']}s ⇒ dir139/out/probe139_c.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
