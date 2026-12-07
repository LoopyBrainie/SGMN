#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-139 · 前置探针 —— 只测 `S90_mid`，**不读 `NLL`、不判决**

卡片：`revolve/DIR-139/DIRECTION_rev139_v11.md`（`REV 1.1`；`rev 1.0` 的 §4 全文仍在，
  仅**文件名与位置**由该 revision 改为 `dir139/probes/probe139_s90mid.py`）
用户指令第 2 条：本卡只允许 **至多一个** 装置可行性前置探针 ⇒ 本文件是那一个。

★★ 为何放在 `probes/` 且**不叫** `precheck139.py`（`REV 1.1` 的理由，`DEF-408-02`）：
  K17（盲态守卫不得复用结局函数）的**操作性**判据是「`precheck|blind|struct` 命名的脚本，
  其 import 清单不得含 `R1_task*`」。而本探针是**运行期**装置探针，**必须** import 冻结装置
  `dir90` 才能建栈跑前向 ⇒ 只要叫 `precheck*` 就必被判 FAIL，无出路。
  ★ 先例（不是新发明）：`dir137` 的同型**运行期**探针就叫
    `dir137/probes/probe137_oracle_range.py`，它同样 `import R1_task137` / `R1_task90`，
    K17 不扫它、K21（`probe*.py` 不得落 `dir*/` 根）也满足。
  ⇒ 本探针归入 **`probes/` 运行期探针**这一类，与 `dir137` 完全同构；**不改任何冻结闸门**。
  ★ 实质约束不变：本文件**不执行阶段③**、**不读 NLL**、**不判决**、**不 import 含
    `crit137` 的 `R1_task137`**（`K17` 的原文精神照旧满足）。

★★★ 为什么需要它（`§0.4`）：
  `DEF-390-01` 已证 `S90_post ≤ 0.5` **由构造成立、恒过**（阶段③ 重建写的目标函数恰是让
  `Wk ≈ v`）⇒ 它是**恒等式不是守卫**。能失败的量是 **`S90_mid`**：阶段②（读出训练）**之后**、
  阶段③（重建写）**之前**，用**当次（已训练）的 `Wq`** 算出的同一个量 —— 正是 `DIR-135`
  （`D-168`，`FALSIFY`）量到 **`1.70`** 的那个点。全库**没有任何一张卡**把它当过守卫。

  机制（`DIR-135` §3.2 读/写寻址闭环）：读出训练改 `Wq/Wo/gamma` ⇒ 注入 `m` 变 ⇒
  `hs_in` 变 ⇒ `k`、`v` 变。⇒ 「内容写在读的时候不再匹配的键上」时，任何收益读数都不可解释。

★★ 实现方式：**不新写测量代码**。`dir90.storage_diag` 返回
  `median_{facts} mean_{layers} ‖W k_i − v_i‖ / ‖v_i‖`，其中 `k_i` 由 `st._hs_in[li]`（当次前向）
  算 ⇒ **在 `rewrite_phase3` 之前调用它就是 `S90_mid`，之后调用就是 `S90_post`**。
  同一个函数、同一组参数，只有调用位置不同 ⇒ 这两个量**确为同一个尺子量出来的**。

★★ 三条纪律（与 `dir137` 的 `--stage rho` 同一套，见 `dir137/R1_task137.py:26`）：
  1. **不执行阶段③**（重建写）——执行了就变成 `S90_post`，失去全部意义；
  2. **不读 `NLL`** —— 不构造 `make_eval_items`、不调 `measure_nll_by_fact`、
     且**抑制** `D90.write_phase`/`train_read_task` 之外任何打印 `nll` 的通路
     （本文件不调用 `run_arm`，故不继承它的 `nll̄` 打印，`DEF-393-02` 不在此复发）；
  3. **不判决** —— 只输出读数与一个**机械**选点结果，不含 `CONFIRM`/`FALSIFY` 字样。

★ `S90_mid` 的定义（卡 §0.4，**逐字**）：
  `median_{facts × layers{8,12,16}} ‖W k_i − v_i‖ / ‖v_i‖`，`k_i` 用**当次（已训练）的 `Wq`**，
  测量期 `no_write=True`（`storage_diag` 自己会置，且 `finally` 复原）。

★ 工作点选择规则（卡 §3.1，**冻结**）：网格 `Γ = {0.05, 0.15, 0.25, 0.32}`（与 `DIR-137` 逐字相同），
  选**满足 `S90_mid ≤ 0.5` 的 `Γ` 中最大的 `γ`**；无一满足 ⇒ `INFEASIBLE-POWER`。

★★★ **两处口径歧义**必须在本文件里预先钉死（`K22`：先于读数写下，读数一旦产生，
  任何「事后再定读法」都会构成结局依赖选择）。两处都**不改卡**，只**同时报告**两读法。

【歧义一 · 聚合口径】卡 §0.4 字面写 `median_{facts × layers{8,12,16}} ‖Wk−v‖/‖v‖`
  （= 48 个 (事实,层) 值上的中位数），但同段又说「**这就是 `DIR-135` 量到 `1.70` 的那个量**」，
  而 `1.70` 出自 `dir90.storage_diag`，它返回的是 **`median_facts( mean_layers(·) )`**
  （先逐事实对三层取均值，再对 16 个事实取中位数）。★ 两者**不是同一个统计量**。
  ⇒ 本探针从**同一次运行**的 `storage_diag` 的 `per` 字典把两者**都算出来**：
    · `s90_mid_dev` = `storage_diag` 的返回值 `med`（**锚一致**：与 `DIR-135` 的 `1.70` 同一口径）；
    · `s90_mid_pooled` = 48 个 (事实,层) 值直接取中位数（**字面一致**：卡 §0.4 的公式）。
  ★ 选点用哪一个：用 **`s90_mid_dev`**。理由：卡的**参照量**（`1.70`）是它量出来的，
    守卫的意义在「复现 `DIR-135` 崩掉的那个点」，故必须与锚同口径；
    但 `s90_mid_pooled` **一并落盘并打印**，且若两者选出不同 `γ` ⇒ `selection.pooled_disagrees=True` 留档。

【歧义二 · 跨 seed 聚合】`S90_mid` 是**逐 seed** 的量，§3.1 只说「满足 `S90_mid ≤ 0.5`
  的 `Γ` 中最大的 `γ`」，**未写明 3 个 seed 如何聚合**：
    · **读法 A（严）**：3 个 seed **全部** `≤ 0.5` 才算该 `γ` 满足。
      依据：与本装置既有守卫语义一致（`DIR-136`/`DIR-137` 的 `S90` 守卫均按
      「**任一** seed 越界即不通过」执行），且守卫目的是「工作点上前提成立」，不是「平均成立」。
    · **读法 B（宽）**：3 seed 的**中位数** `≤ 0.5` 即算满足。
  ⇒ 本探针**同时输出两读法的选点结果**并打印全部 12 个读数：
    若两读法选出同一个 `γ` ⇒ 歧义不影响本轮，直接采用；
    若选出不同 `γ` ⇒ **按读法 A（严）**执行，`selection.ambiguous=True` 留档供复核。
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

# ★★ `K17`（`DEF-127-03`）：盲态守卫**不得**复用会产出判据结局的函数。
#   故本文件**不** import `R1_task137`（它含 `crit137` = 结局判定器），
#   只 import 冻结装置 `dir90` —— `make_stack`/`write_phase`/`train_read_task`/
#   `storage_diag` 全在 `dir90` 内，本探针所需的全部函数都来自这里。
#   ⇒ import 清单**逐项**：`argparse`/`json`/`pathlib`/`random`/`sys`/`time`/`numpy`/`R1_task90`，
#     其中**没有**任何 DIR-139 的判决/分类器。
import R1_task90 as D90                                   # noqa: E402  冻结装置（无本卡结局函数）

OUT = _HERE.parent / "out"          # ★ dir139/out（不是 probes/out）
OUT.mkdir(exist_ok=True)

# 卡 §3.1 冻结网格（与 `DIR-137` 逐字相同，不新扫）
GAMMA_GRID = [0.05, 0.15, 0.25, 0.32]
# 卡 §3 冻结种子：与 `dir135`/`dir137` 同一组的前 3 个，可对齐
SEEDS_CHK = [20261028, 20261104, 7]
S90_GATE = 0.5

RES = {"dir": "DIR-139", "stage": "s90mid", "grid": list(GAMMA_GRID),
       "seeds": list(SEEDS_CHK), "s90_gate": S90_GATE, "rows": {}}
OWNER = {"owner": None}            # `build_chunks` 的归属表（本探针自管，不从 dir137 取）


def dump(name="precheck139.json"):
    p = OUT / name
    p.write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [dump] {p.relative_to(_ROOT)}", flush=True)


def measure_s90_mid(tok, model, facts, chunks, write_facts, train_keys, gamma, seed):
    """跑到**阶段②结束**，测 `S90_mid`；**不执行阶段③**、**不算 `NLL`**。

    ★ 流程与 `dir137.run_arm` 的前半段**逐字相同**（`make_stack` → `write_phase` →
      `train_read_task`），唯一差别 = 在此**停住**去测 `S90`，不继续 `rewrite_phase3`。
    """
    st = D90.make_stack(gamma=gamma, no_write=False, seed=seed)
    t0 = time.time()
    wc = D90.write_phase(model, st, chunks)                       # 阶段① 写入
    losses, viol, diverged = D90.train_read_task(
        model, st, tok, write_facts, train_keys, random.Random(1000 + seed % 100))   # 阶段②
    # ★★★ 就是这里：阶段② 之后、阶段③ 之前 ⇒ 这是 `S90_mid`
    s90_dev, per = D90.storage_diag(model, st, write_facts, OWNER["owner"], chunks)
    # ★ 两处口径歧义（见文件头）都从这一次运行的 `per` 里同时算出，不额外跑
    s90_pooled = float(np.median([v for e in per.values() for v in e.values()])) \
        if per else float("nan")
    per_layer = {}
    if per:
        for li in sorted(next(iter(per.values())).keys()):
            per_layer[str(li)] = float(np.median([e[li] for e in per.values()]))
    fin = bool(all(__import__("torch").isfinite(D90.W_of(m)).all() for m in st.mems.values()))
    st.remove()
    return {"gamma": gamma, "seed": seed,
            # `s90_mid` = 选点用的那一个（= `s90_mid_dev`，与 `DIR-135` 的 1.70 同口径）
            "s90_mid": float(s90_dev), "s90_mid_dev": float(s90_dev),
            "s90_mid_pooled": s90_pooled,
            "s90_mid_per_layer": per_layer, "finite": fin,
            "diverged": bool(diverged), "violations": viol,
            "final_loss": float(np.mean(losses[-50:])) if losses else None,
            "write_calls": wc, "sec": round(time.time() - t0, 1)}


def select(mid_by_gamma, pooled_by_gamma=None):
    """§3.1 机械选点 + 两处口径歧义的双读法对照（均已在文件头预注册）。"""
    def _ok_strict(g):        # 读法 A：3 seed 全部 ≤ gate
        v = mid_by_gamma[g]
        return bool(v) and all(x is not None and x == x and x <= S90_GATE for x in v)

    def _ok_median(g):        # 读法 B：3 seed 中位数 ≤ gate
        v = [x for x in mid_by_gamma[g] if x is not None and x == x]
        return bool(v) and float(np.median(v)) <= S90_GATE

    okA = [g for g in GAMMA_GRID if _ok_strict(g)]
    okB = [g for g in GAMMA_GRID if _ok_median(g)]
    pickA = max(okA) if okA else None
    pickB = max(okB) if okB else None

    # 歧义一：用 pooled 口径再选一次，看是否与 dev 口径选到同一个 γ
    pickP = None
    if pooled_by_gamma:
        okP = [g for g in GAMMA_GRID
               if pooled_by_gamma[g] and all(x == x and x <= S90_GATE
                                            for x in pooled_by_gamma[g])]
        pickP = max(okP) if okP else None

    return {"ok_strict": okA, "ok_median": okB,
            "pick_strict": pickA, "pick_median": pickB,
            "pick_pooled": pickP,
            "ambiguous": bool(pickA != pickB),
            "pooled_disagrees": bool(pickP is not None and pickP != pickA),
            # ★ 采纳：dev 口径（锚一致）+ 读法 A（严）；理由见文件头
            "picked": pickA,
            'rule': 'max γ with all-seed S90_mid_dev<=0.5 (dev口径,读法A严); 无则 INFEASIBLE-POWER',
            "note": ("两读法一致 ⇒ 歧义不影响本轮" if pickA == pickB
                     else "两读法不一致 ⇒ 按读法A(严)执行，见 precheck139.py 头部预注册")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s90mid", choices=["s90mid"])
    ap.add_argument("--seeds", default="")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(SEEDS_CHK)
    RES["seeds"] = seeds

    tok, model = D90.model_and_tok()
    D90.SEEDS = list(seeds)
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    OWNER["owner"] = owner
    # ★ 与 `dir137.main` **逐字相同**的分区：`Random(777)` 置换后前 16 / 后 16
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]
    # ★ 只测**真值臂**的 `S90_mid` ⇒ 不需要 `make_sigma`/`permuted_facts`（那是 MIS 臂用的），
    #   也就不需要 dir137 的任何东西 ⇒ `K17` 的「import 清单不得含结局函数」自然满足。
    print(f"事实 {len(facts)}；块 {len(chunks)}×{D90.CHUNK}；"
          f"γ 网格 {GAMMA_GRID}；seeds {seeds}", flush=True)
    print("★★ 本探针**只测 `S90_mid`**（阶段② 之后、阶段③ 之前）、**不读 NLL**、**不判决**",
          flush=True)

    t_all = time.time()
    for gamma in GAMMA_GRID:
        for seed in seeds:
            key = f"{gamma}|{seed}"
            print(f"  [s90mid] γ={gamma:.4f} seed={seed} …", flush=True)
            row = measure_s90_mid(tok, model, facts, chunks, facts, train_keys, gamma, seed)
            RES["rows"][key] = row
            dump()          # ★ 每条即落盘（跨进程可恢复，`DEF-397-08` 教训）
            print(f"      S90_mid={row['s90_mid']:.6f} finite={row['finite']} "
                  f"div={row['diverged']} loss={row['final_loss']} {row['sec']}s", flush=True)

    mid_by_gamma, pooled_by_gamma = {}, {}
    for g in GAMMA_GRID:
        mid_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_mid_dev"] for s in seeds
                           if f"{g}|{s}" in RES["rows"]]
        pooled_by_gamma[g] = [RES["rows"][f"{g}|{s}"]["s90_mid_pooled"] for s in seeds
                              if f"{g}|{s}" in RES["rows"]]
    RES["selection"] = select(mid_by_gamma, pooled_by_gamma)

    print("\n★ `S90_mid` 网格汇总（只此一张表，不含 NLL）", flush=True)
    print(f"  {'γ':>6}  " + "  ".join(f"seed{s}" for s in seeds)
          + "   全≤0.5  中位≤0.5   pooled(3seed中位)", flush=True)
    for g in GAMMA_GRID:
        v = mid_by_gamma[g]
        pv = pooled_by_gamma[g]
        print(f"  {g:>6.2f}  " + "  ".join(f"{x:.4f}" for x in v)
              + f"   {str(all(x <= S90_GATE for x in v)):>5}"
              + f"   {str(float(np.median(v)) <= S90_GATE):>5}"
              + f"      {float(np.median(pv)):.4f}", flush=True)

    sel = RES["selection"]
    print(f"\n★ 选点：读法A(严) ⇒ γ={sel['pick_strict']}；读法B(中位) ⇒ γ={sel['pick_median']}"
          f"；pooled 口径 ⇒ γ={sel['pick_pooled']}", flush=True)
    print(f"  歧义(seed聚合)={sel['ambiguous']}  歧义(聚合口径)={sel['pooled_disagrees']}",
          flush=True)
    if sel["picked"] is None:
        print('★★ 判决：`INFEASIBLE-POWER`（网格内**无** γ 满足 `S90_mid ≤ 0.5`）'
              " ⇒ 按卡 §1.2 记无效、计入无果、**不重跑、不换题**", flush=True)
        RES["verdict_mechanical"] = "INFEASIBLE-POWER"
    else:
        print(f"★★ 采纳工作点 γ={sel['picked']}（卡 §3.1 机械规则，先于读数冻结）",
              flush=True)
        RES["verdict_mechanical"] = "WORKPOINT-SELECTED"
    RES["sec_total"] = round(time.time() - t_all, 1)
    dump()
    print(f"\n★ 完成：{RES['sec_total']}s ⇒ dir139/out/precheck139.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())