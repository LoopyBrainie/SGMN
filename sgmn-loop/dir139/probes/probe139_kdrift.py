#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`DIR-139` 派生诊断 · **注入反馈消融**（`DEF-409-02` 的实测出口）

## 这个文件为什么存在

`Cycle 409` 的 advisor 咨询（`revolve/DIR-139/ADVISOR-LOG.md`）驳回了我上一轮的
「机制已证实」说法，理由是**我没做消融**：`S90_mid` 对 `γ` 不敏感只证明「与既有读数相容」，
**不**证明成因是读/写寻址闭环。本文件就是那个消融。

## 消融逻辑（为什么它是真消融，不是再跑一遍）

冻结装置里可训练的参数只有 `read_params = {Wq, Wo, gamma}`（`dir90/R1_task90.py:108`）；
而 `W`/`Pk`/`Pv`/`W0`/`U`/`V` 全在 `write_params`（写侧），**不被读出训练改动**。
`storage_diag` 算 `k = (Pk·prev_hs).mean·pk_scale`、`v = (Pv·hs_in).mean`，
而 `prev_hs`/`hs_in` 都是**前向激活**，前向里唯一的注入项是 `m = Wo·W·Wq·c`（乘 `gamma`）。

⇒ 所以 `k`,`v` 漂移的**唯一通道**就是 `hs_in` ← 注入 ← `(Wq, Wo, gamma)`。
⇒ 把这三个张量**临时换回写入时刻的值**，`k`,`v` 就回到写入时的量。
   `S90` 若随之从 ≈1.7 掉回 ≈0.2（归档 `D-122` 的值），闭环机制就**被测量**；
   若 `S90` 仍 ≈1.7，则机制归因**错误**，必须改写。

## 三条件（同一 `W`、同一 facts、同一 seed，只换注入源）

* `trained`  —— 当前（读出训练后）的 `Wq/Wo/gamma` ⇒ 复现 `probe139_s90mid` 的读数
* `write0`   —— 写入时刻的 `Wq/Wo/gamma`（阶段① 结束、阶段② 之前）⇒ 消融条件
* `off`      —— `gamma=0`（关掉注入）⇒ 地板参照（`S90` 应很大：没有注入就没有内容）

## 纪律

* **不判决**、**不读 NLL**、不改任何冻结判据与阈值；本文件只产出诊断读数。
* 只 import 冻结装置 `dir90`；**不** import `R1_task137`（含结局判定器）。
* 名字**不含** `precheck|blind|struct`（避开 `K17`），且置于 `dir139/probes/`（满足 `K21`）。
"""
import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "dir90"))
_HERE = pathlib.Path(__file__).resolve().parent

import R1_task90 as D90                                   # noqa: E402  冻结装置（无本卡结局函数）

OUT = _HERE.parent / "out"
OUT.mkdir(exist_ok=True)

# ★ 只测两个端点 γ（卡 §3.1 网格的两端），单 seed —— 本文件是**机理诊断**不是网格扫描
GAMMA_ENDS = [0.05, 0.32]
SEED = 20261028
S90_GATE = 0.5

RES = {"dir": "DIR-139", "stage": "kdrift", "gammas": list(GAMMA_ENDS),
       "seed": SEED, "s90_gate": S90_GATE, "rows": {}}
OWNER = {"owner": None}


def dump():
    p = OUT / "diag139_kdrift.json"
    p.write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [dump] {p.relative_to(_ROOT)}", flush=True)


def _snap_read(st):
    """冻结 `read_params` 的当前值（返回 detached clone 字典）。"""
    return {li: {"Wq": m.Wq.detach().clone(),
                 "Wo": m.Wo.detach().clone(),
                 "gamma": m.gamma.detach().clone()}
            for li, m in st.mems.items()}


def _load_read(st, snap):
    """把 `read_params` 换成给定快照的值（in-place，保 `requires_grad`）。"""
    import torch
    with torch.no_grad():
        for li, m in st.mems.items():
            m.Wq.copy_(snap[li]["Wq"])
            m.Wo.copy_(snap[li]["Wo"])
            m.gamma.copy_(snap[li]["gamma"])


def measure(gamma, seed, tok, model, facts, chunks, train_keys, owner):
    """三条件测同一 `W` 上的 `S90`（只换注入源，`W`/`Pk`/`Pv`/facts 全不动）。"""
    import torch
    t0 = time.time()

    # ── 阶段① 写入 ──
    st = D90.make_stack(gamma=gamma, no_write=False, seed=seed)
    wc = D90.write_phase(model, st, chunks)
    snap_w0 = _snap_read(st)                     # ★ 写入时刻的 read_params

    # 条件 A：写入后、读出训练「之前」（`W` 已有内容、注入仍是写入时的）
    s90_pre, _ = D90.storage_diag(model, st, facts, owner, chunks)

    # ── 阶段② 读出训练（= 唯一改变 k,v 的通道） ──
    _l, _v, _d = D90.train_read_task(
        model, st, tok, facts, train_keys, random.Random(1000 + seed % 100))
    snap_tr = _snap_read(st)                     # 训练后的 read_params

    # 条件 B：trained（= probe139_s90mid 的读数，应复现）
    s90_trained, _ = D90.storage_diag(model, st, facts, owner, chunks)

    # 条件 C：write0 —— read_params 换回写入时刻；`W` 与 facts 不变
    _load_read(st, snap_w0)
    s90_write0, _ = D90.storage_diag(model, st, facts, owner, chunks)

    # 条件 D：off —— gamma=0（关注入），其余保持 trained
    _load_read(st, snap_tr)
    with torch.no_grad():
        for m in st.mems.values():
            m.gamma.zero_()
    s90_off, _ = D90.storage_diag(model, st, facts, owner, chunks)

    _load_read(st, snap_tr)                      # 复原（不留副作用）
    fin = bool(all(torch.isfinite(D90.W_of(m)).all() for m in st.mems.values()))
    st.remove()

    row = {"gamma": gamma, "seed": seed,
           "s90_write_before_readtrain": round(s90_pre, 6),
           "s90_trained": round(s90_trained, 6),
           "s90_write0": round(s90_write0, 6),
           "s90_off": round(s90_off, 6),
           "write_calls": wc, "read_diverged": bool(_d), "w_finite": fin,
           "sec": round(time.time() - t0, 1)}
    print(f"  [kdrift] γ={gamma:.4f} | 写后未训读={s90_pre:.4f} | "
          f"trained={s90_trained:.4f} | write0={s90_write0:.4f} | off={s90_off:.4f} "
          f"| {row['sec']}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="kdrift", choices=["kdrift"])
    ap.parse_args()

    print("★★ 本诊断 = **注入反馈消融**（`DEF-409-02`）；**不判决、不读 NLL**", flush=True)
    print(f"γ ∈ {GAMMA_ENDS} | seed {SEED} | 门 {S90_GATE}（只作参照，不判）", flush=True)

    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    # ★ 与 probe139_s90mid / dir137.main 逐字相同的分区
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]

    for g in GAMMA_ENDS:
        try:
            RES["rows"][str(g)] = measure(g, SEED, tok, model, facts, chunks,
                                          train_keys, owner)
        except Exception as e:                                # noqa: BLE001
            RES["rows"][str(g)] = {"gamma": g, "seed": SEED, "error": repr(e)[:400]}
            print(f"  [kdrift] γ={g} ✗ {e!r}"[:300], flush=True)
        dump()

    ok = [r for r in RES["rows"].values() if "error" not in r]
    if ok:
        RES["summary"] = {
            "trained_min": min(r["s90_trained"] for r in ok),
            "write0_min": min(r["s90_write0"] for r in ok),
            "pre_min": min(r["s90_write_before_readtrain"] for r in ok),
            "trained_all_over_gate": all(r["s90_trained"] > S90_GATE for r in ok),
            "write0_all_under_gate": all(r["s90_write0"] <= S90_GATE for r in ok),
            "pre_all_under_gate": all(r["s90_write_before_readtrain"] <= S90_GATE for r in ok),
        }
        print("\n★ 消融汇总（机械算式）:", flush=True)
        for k, v in RES["summary"].items():
            print(f"    {k} = {v}", flush=True)
    dump()
    print("★ 完成（本文件不判决）", flush=True)


if __name__ == "__main__":
    main()