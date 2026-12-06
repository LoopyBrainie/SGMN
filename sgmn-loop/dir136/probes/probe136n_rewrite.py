#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe136n_rewrite.py —— `P136-0N`：训练后重建写，能否救 `S90_post`（三臂）。

## 为什么要做这个（★ 由 `P136-0` §6 与 `P136-0A` §3 的缺口逼出来）

`P136-0-STRUCTURE-CORE.md` §6 路径 `A` 原文：「让 `Wq`/`Wo`（注入通路）在阶段②冻结，
**或把写入放到训练之后**」。**两个变体**。

`P136-0A` §3 的路径表只测/关了**三个**变体：
* `A`    = 阶段②冻结 `Wq`/`Wo`      ⇒ ✗ 阶段②空转（它们就是全部可训练集合）
* `A′`   = 把 `Wfull` 加进 `read_params` ⇒ ✗ 空操作（读里 `sg`，梯度恒 `None`）
* `A″`   = 阶段②开着写（`_write_rebind`）  ⇒ ✗ 发散（`5.75e+10`/`nan`）

★★ **「把写入放到训练之后」这一变体从未被测、也从未被关。**
   `P136-0A` 的结论「三条修复路径全封」因此**只覆盖了第一变体 + 两个自造变体**。
   `Cycle 389` 读源码确认：`write_phase(model, st, chunks)` 是**独立入口**，
   `train_read_task` 只是把 `no_write` 置 `True` 临时关掉它、结束时置回 `False`
   （`dir90/R1_task90.py:243` / `:252` / `:288`）⇒ **训练后再调一次 `write_phase` 是可行的**。

## 关键机制事实（决定这个变体为什么可能成立）

`P136-0A` §4 两臂读数：`phi` 臂 `‖ΔW‖/‖W‖ = **0.00e+00**`（`W` 一动不动）而
`S90_post = 1.7108`。⇒ **内容失效不是"写把 `W` 弄坏了"，而是"读出训练移动了 `Wq`/`Wo`，
使同一份内容在新基下不可寻址"**。于是「用**训练后**的 `Pk`/`Pv` 重新编码内容」在机制上
**有理由**把 `Wk ≈ v` 重新建立起来 —— 这是本探针要测的，不是假定它成立。

## 本探针的唯一自变量

**训练结束后是否重建写、以及如何重建**：
* `base`      —— 不重建（= 原 `phi` 臂，复现锚）
* `a2_repass` —— 训练后**追加**跑一遍 `write_phase`（`W` 从阶段①终值继续，增量收敛）
* `a2_reset`  —— 训练后把 `W` **重置为 `W0`**，再跑**完整** `write_phase`（更贴近 §6 字面）

★ 两臂都测，是因为「把写入放到训练之后」有两种合理读法；**不替用户选**，两读都报。

## 与 `probe136a_wtrack.py` 的关系（Round standard §2）

装置构造、`γ*` 求解、`S90` 测量、字段名**逐字沿用** `probe136a_wtrack.py`；
**只改测量层与自变量**：新增"训练后重建"动作，并新增 `write_calls` 增量、
`w_move`（重建引起的 `W` 位移）、`read_move`（训练引起的 `read_params` 位移）三个读数。

用法（在 trainer 上）：
  /opt/pytorch/bin/python dir136/probes/probe136n_rewrite.py
  /opt/pytorch/bin/python dir136/probes/probe136n_rewrite.py --stage-a
"""
import argparse
import json
import pathlib
import random
import sys
import time

import torch

_HERE = pathlib.Path(__file__).resolve().parent
_D136 = _HERE.parent
_ROOT = _D136.parent
sys.path.insert(0, str(_ROOT / "dir135"))
sys.path.insert(0, str(_ROOT / "dir90"))
sys.path.insert(0, str(_ROOT))

import R1_task135 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402
import sgmn_module                                            # noqa: E402

OUT = _D136 / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT
R.OUT = OUT

# ---------------------------------------------------------------- 装置补丁
# ★ 本探针**不需要** `_write_rebind`：重建写发生在 `train_read_task` **返回之后**，
#   此时 autograd 图已释放，原版 `write` 的 in-place `copy_` 不再与任何保存的别名冲突。
#   （`P136-0A` 的锁 4 只在"训练中同时写"的场景成立 —— 本探针刻意避开那个场景。）
# ★ 若原版 `write` 在重建时仍报 version 错，说明该冲突不只在训练中存在 ⇒ 记为 `A-N3` 失败。
#   （`rewrite_err` 字段会捕获它，不静默。）

# ---------------------------------------------------------------- 冻结常量（★ 与 DP136-0N 预注册一致）
RHO = 0.2966
SEED = 20261028
S90_GATE = 0.5           # ★ 与 `DEF-136-03`/原卡同值，一字不改
LOSS_RATIO = 0.5         # `N-3`：末/首 ≤ 0.5
BASE_ANCHOR_MIN = 1.5    # `N-1`：base 臂 S90_post 须 > 1.5（预期 ≈1.7108）
ARMS = ("base", "a2_repass", "a2_reset")


def build():
    """★ 逐字沿用 `probe136a_wtrack.py::build()`（`Random(777)` 定 `train_keys`）。

    ★ 为什么必须沿用：`TRAIN_KEYS` 在三个 seed 下**逐位相同**（`E.build()` 不收 seed、
      事实用 `Random(9091)`、置换用 `Random(777)`）—— 这是 `P136-0K5` 已证的坑。
      本探针要的是**同轮内配对比较**，构造必须与 `P136-0A` 完全一致，否则锚值不可比。
    """
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]
    print("事实 %d；块 %d×%d；train_keys=%d；READ_STEPS=%d"
          % (len(facts), len(chunks), D90.CHUNK, len(train_keys), D90.READ_STEPS),
          flush=True)
    return tok, model, facts, chunks, owner, train_keys


def s90_and_w(model, st, facts, owner, chunks):
    """一次取 `S90` 与 `W` 的指纹（`W_of` 只读，不改）。"""
    v, _ = D90.storage_diag(model, st, facts, owner, chunks)
    W = {li: D90.W_of(m).clone() for li, m in st.mems.items()}
    return v, None, W


def read_vec(model, st):
    """`read_params` 的向量化快照（用于 `N-3`：训练是否真的动了读侧）。"""
    with torch.no_grad():
        return torch.cat([p.detach().reshape(-1) for p in D90.read_params(st)])


def reset_W(st):
    """把 `W` 重置为 `W0`（`a2_reset` 臂：写入整体后移）。"""
    for m in st.mems.values():
        m.Wfull = m.W0.clone().detach().requires_grad_(True)


def run_arm(arm, model, tok, facts, chunks, owner, train_keys, gamma_cache):
    """跑一个臂，返回一行读数。★ 与 `probe136a_wtrack.py::run_arm` 同构。"""
    key = RHO
    if key in gamma_cache:
        g = gamma_cache[key]
    else:
        R.RHO = float(RHO)
        g, _ = R.solve_gamma_star(model, facts, chunks, SEED)
        gamma_cache[key] = g
    print("  [arm=%s] γ*=%.8f" % (arm, g), flush=True)

    t0 = time.time()
    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    try:
        D90.write_phase(model, st, chunks)                  # 写入阶段（三臂相同）
        wc_pre = {li: m.write_calls for li, m in st.mems.items()}
        pre, _, W_pre = s90_and_w(model, st, facts, owner, chunks)

        rv_pre = read_vec(model, st)

        # ★ 阶段②：与 `phi` 臂逐字相同（`train_read_task` 自己置 `no_write=True`）
        losses, viol, diverged = D90.train_read_task(
            model, st, tok, facts, train_keys,
            random.Random(1000 + SEED % 100))
        rv_post = read_vec(model, st)
        read_move = float((rv_post - rv_pre).norm()) / max(float(rv_pre.norm()), 1e-30)

        post_train, _, W_after_train = s90_and_w(model, st, facts, owner, chunks)

        # ★★★ 唯一自变量：训练后是否重建写
        wc_before = {li: m.write_calls for li, m in st.mems.items()}
        rewrite_err = None
        if arm == "a2_reset":
            reset_W(st)
            try:
                D90.write_phase(model, st, chunks)
            except Exception as e:                            # noqa: BLE001
                rewrite_err = "%s: %s" % (type(e).__name__, str(e)[:180])
        elif arm == "a2_repass":
            try:
                D90.write_phase(model, st, chunks)
            except Exception as e:                            # noqa: BLE001
                rewrite_err = "%s: %s" % (type(e).__name__, str(e)[:180])
        wc_after = {li: m.write_calls for li, m in st.mems.items()}
        wc_delta = {li: int(wc_after[li] - wc_before.get(li, 0)) for li in wc_after}

        if arm in ("a2_repass", "a2_reset"):
            post, _, W_post = s90_and_w(model, st, facts, owner, chunks)
        else:
            post, W_post = post_train, W_after_train

        # 重建引起的 W 位移（相对训练后）
        wmove = {}
        for li in W_after_train:
            d = float((W_post[li] - W_after_train[li]).norm())
            n0 = max(float(W_after_train[li].norm()), 1e-30)
            wmove[str(li)] = d / n0
        # 训练引起的 W 位移（应恒 0 —— `A-N2`）
        wmove_train = {}
        for li in W_pre:
            d = float((W_after_train[li] - W_pre[li]).norm())
            n0 = max(float(W_pre[li].norm()), 1e-30)
            wmove_train[str(li)] = d / n0

        finite = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
        floss = float(sum(losses[-50:]) / len(losses[-50:])) if losses else None
        wc_total = sum(wc_pre.values()) if wc_pre else 0
    finally:
        st.remove()

    f_loss = float(losses[0]) if losses else None
    post_train_v = float(post_train) if post_train is not None else None
    row = {"arm": arm, "rho": RHO, "seed": SEED, "gamma_star": float(g),
           "s90_pre": pre,
           "s90_post_train": post_train_v,     # 训练后、重建前
           "s90_post": post,                   # 最终（重建臂=重建后；base=训练后）
           "first_loss": f_loss, "final_loss": floss,
           "loss_ratio": (None if (f_loss in (None, 0.0) or floss is None)
                          else floss / f_loss),
           "read_move": read_move,
           "w_move_train_max": (max(wmove_train.values()) if wmove_train else None),
           "w_move_max": (max(wmove.values()) if wmove else None),
           "w_move": wmove, "w_move_train": wmove_train,
           "write_calls_total": wc_total, "write_calls_rewrite": wc_delta,
           "rewrite_err": rewrite_err,
           "violations": viol, "diverged": bool(diverged),
           "finite": finite, "n_steps": D90.READ_STEPS,
           "sec": round(time.time() - t0, 1)}
    print("  [arm=%s] S90_pre=%s S90_post_train=%s S90_post=%s loss %.4f→%s "
          "read_move=%.2e w_move(重建)=%s wc(重建)=%s err=%s div=%s %.1fs"
          % (arm, "-" if pre is None else "%.4f" % pre,
             "-" if post_train_v is None else "%.4f" % post_train_v,
             "-" if post is None else "%.4f" % post,
             -1.0 if f_loss is None else f_loss,
             "-" if floss is None else "%.4f" % floss,
             read_move,
             "-" if row["w_move_max"] is None else "%.2e" % row["w_move_max"],
             sum(wc_delta.values()) if wc_delta else 0,
             rewrite_err, row["diverged"], row["sec"]), flush=True)
    return row


def judge(rows):
    """按 `P136-0N-PREREG.md` §3 的冻结判决映射判读。"""
    by = {r["arm"]: r for r in rows}
    out = {}

    def ok(r):
        return (r["finite"] and not r["diverged"])

    b = by.get("base")
    # N-1 复现性锚
    n1 = bool(b and b["s90_post_train"] is not None and b["s90_post_train"] > BASE_ANCHOR_MIN)
    out["N-1"] = {"pass": n1, "value": (None if not b else b["s90_post_train"]),
                  "threshold": "> %.1f" % BASE_ANCHOR_MIN}
    # N-2 主判据
    rew = [r for r in rows if r["arm"] in ("a2_repass", "a2_reset")]
    hit = [r for r in rew if r["s90_post"] is not None and r["s90_post"] <= S90_GATE
           and r["finite"] and not r["diverged"] and not r["rewrite_err"]]
    out["N-2"] = {"pass": bool(hit), "threshold": "<= %.2f" % S90_GATE,
                  "values": {r["arm"]: r["s90_post"] for r in rew}}
    # N-3 训练真实发生（每个重建臂各自判）
    n3 = {}
    for r in rew:
        lr = r["loss_ratio"]
        n3[r["arm"]] = bool(lr is not None and lr <= LOSS_RATIO and r["read_move"] > 0)
    out["N-3"] = {"pass": bool(n3) and all(n3.values()), "detail": n3,
                  "threshold": "loss_ratio <= %.2f and read_move > 0" % LOSS_RATIO}
    # N-4 重建真执行
    n4 = {r["arm"]: bool(sum((r["write_calls_rewrite"] or {}).values()) > 0
                         and not r["rewrite_err"]) for r in rew}
    out["N-4"] = {"pass": bool(n4) and all(n4.values()), "detail": n4,
                  "threshold": "write_calls(重建) > 0"}
    # N-5 数值健康
    out["N-5"] = {"pass": all(ok(r) for r in rows),
                  "detail": {r["arm"]: {"finite": r["finite"], "diverged": r["diverged"]}
                             for r in rows}}

    if not (n1 and out["N-3"]["pass"] and out["N-4"]["pass"] and out["N-5"]["pass"]):
        verdict = "INVALID"
        why = "前置读数不成立（N-1/N-3/N-4/N-5 有失败）⇒ 不得据此判 §7.2-7"
    elif out["N-2"]["pass"]:
        verdict = "CONFIRMED"
        why = ("训练后重建写可把 S90_post 压到 ≤ %.2f，且训练真实发生 ⇒ "
               "路径 A 第二变体可行 ⇒ DIR-136 可按三项预注册照旧冻结" % S90_GATE)
    else:
        verdict = "FALSIFIED(F-N1-a)"
        why = ("两个重建臂 S90_post 均 > %.2f ⇒ 路径 A 第二变体不可行 ⇒ "
               "原装置上不存在「阶段②存在 ∧ S90_post≤0.5」的构造 ⇒ 须回报 inbox" % S90_GATE)
    out["verdict"] = {"verdict": verdict, "reason": why}
    return out


def stage_a(rows):
    """`P136-0N-PREREG.md` §4 的六条 Stage A 守卫。"""
    by = {r["arm"]: r for r in rows}
    b = by.get("base") or {}
    rew = [r for r in rows if r["arm"] in ("a2_repass", "a2_reset")]
    gs = {round(r["gamma_star"], 12) for r in rows}
    res = {
        "A-N1": {"pass": all(r["n_steps"] > 0 for r in rows),
                 "note": "READ_STEPS>0；训练期 no_write=True 由 train_read_task 首句保证"},
        "A-N2": {"pass": (b.get("w_move_train_max") == 0.0),
                 "value": b.get("w_move_train_max"),
                 "note": "base 臂训练期间 ‖ΔW‖/‖W‖ 须逐位为 0（复现 P136-0A §4）"},
        "A-N3": {"pass": all(sum((r["write_calls_rewrite"] or {}).values()) > 0
                             and not r["rewrite_err"] for r in rew),
                 "detail": {r["arm"]: {"wc": sum((r["write_calls_rewrite"] or {}).values()),
                                       "err": r["rewrite_err"]} for r in rew}},
        "A-N4": {"pass": all(r["finite"] for r in rew)},
        "A-N5": {"pass": True, "note": "u* 复核在本探针外（沿用以色列 K2 的守卫，本轮不改装置）"},
        "A-N6": {"pass": len(gs) == 1, "gamma_star": sorted(gs)},
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--stage-a", action="store_true",
                    help="只跑 Stage A 守卫判读（仍会跑三臂，因为守卫需要读数）")
    ap.add_argument("--out", default=str(OUT / "p1360n_rewrite.json"))
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    print("P136-0N 训练后重建写 · ρ=%.4f seed=%d READ_STEPS=%d arms=%s"
          % (RHO, SEED, D90.READ_STEPS, arms), flush=True)

    tok, model, facts, chunks, owner, train_keys = build()

    cache = {}
    rows = []
    for arm in arms:
        rows.append(run_arm(arm, model, tok, facts, chunks, owner, train_keys, cache))

    sa = stage_a(rows)
    v = judge(rows)
    print("\n===== Stage A =====")
    for k in sorted(sa):
        print("  %-5s %s  %s" % (k, "PASS" if sa[k]["pass"] else "FAIL",
                                 {kk: vv for kk, vv in sa[k].items() if kk != "pass"}))
    print("\n===== 判据 =====")
    for k in ("N-1", "N-2", "N-3", "N-4", "N-5"):
        print("  %-4s %s  %s" % (k, "PASS" if v[k]["pass"] else "FAIL",
                                 {kk: vv for kk, vv in v[k].items() if kk != "pass"}))
    print("\n===== 判决 =====")
    print("  %s" % v["verdict"]["verdict"])
    print("  %s" % v["verdict"]["reason"])

    payload = {"probe": "probe136n_rewrite", "prereg": "revolve/P136-0N-PREREG.md",
               "rho": RHO, "seed": SEED, "read_steps": D90.READ_STEPS,
               "gate": S90_GATE, "rows": rows, "stage_a": sa, "criteria": v}
    pathlib.Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n→ %s" % args.out)
    return 0 if v["verdict"]["verdict"] in ("CONFIRMED", "FALSIFIED(F-N1-a)") else 2


if __name__ == "__main__":
    sys.exit(main())