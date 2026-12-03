#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe136a_wtrack.py —— `P136-0A`：`S90` 的可行性到底卡在谁身上（两臂对照）。

## 为什么要做这个（★ 由 `P136-0` 的读数逼出来，不是预设）

`P136-0`（Cycle 358）实测：`S90_post` 与 `ρ` 无关（8 点跨 6 倍 `ρ` 恒 1.6115–1.7540），
崩落由「**读出训练是否发生**」决定（`READ_STEPS=0` ⇒ `post==pre` 逐位相同；`=1` ⇒ 1.5187）。
决定 349 据此选了「路径 `A`：阶段②**冻结 `Wq`/`Wo`**」。

★★ **本 cycle 读装置源码后，路径 `A` 被证伪**（见 `revolve/P136-0A-FEASIBILITY.md` §1）：

| 事实 | 位置 |
|---|---|
| `read_params(st) = [Wq, Wo, gamma]` —— **就是阶段②全部可训练集合** | `dir90/R1_task90.py:107-112` |
| `write_params(st) = [U, V, W0, Pk, Pv, Wfull]` | `dir90/R1_task90.py:115-118` |
| 读出路径 `y = sg(W) @ q` —— **`W` 在读里是 stop-gradient** | `sgmn_module.py:74-76` |
| `W_of(m)` 返回 `Wfull.detach()` —— 也是 detach | `dir90/R1_task90.py:103-105` |
| `train_read_task` 第一句：`m.no_write = True` —— **阶段②把写显式关掉** | `dir90/R1_task90.py` 函数首 |

⇒ 冻结 `Wq`/`Wo` = 冻结**全部**可训练参数 ⇒ 阶段②**空转**（不是「只冻寻址」）。
⇒ 把 `Wfull` 加进 `read_params` = **空操作**（它在读里是 `sg`，梯度恒 `None`）。
⇒ **阶段②里 `W` 被三重锁死**：写关闭（`no_write`）+ 读里 `sg` + 不在优化器里。
   而训练动的是 `Wq`/`Wo`/`gamma` ⇒ 注入变 ⇒ `hs` 变 ⇒ `k`、`v` 变，**`W` 一动不动**
   ⇒ `Wk ≈ v` 必然破裂。★ 这就是「一步即饱和」（`P136-0` §3）的机制解释：
   `W` 完全没有补偿能力，所以**任何**一步都足以让它失效，之后再加步数也无更多可坏。

## 本探针的唯一自变量

**阶段②期间写是否开着**（即 `W` 能不能跟着动）：

* 臂 `phi`（**现装置**，对照）：`no_write = True`（原样，`W` 冻死）。
* 臂 `phi_plus_write`（**变体**）：`no_write = False`（写规则继续跑 ⇒
  `W_{t+1} = W_t − ηG` 让 `W` 追着移动的 `k`/`v` 走）。

★ 其余一切**逐字不动**：同一 `gamma*`、同一 `write_phase`、同一 `train_read_task`
（仅改它开头那一个 `no_write` 赋值）、同一 `storage_diag`、同一批数据、同一 seed。
★ `phi_plus_write` **不是**「改判据」，是**改装置的一个开关**，且这个开关本来就是
`setup4` 早就存在的（`no_write` 是装置的正式参数，用于「分离写介导的效应」，见
`sgmn_module.py:47`）⇒ 不是自造机制，是把一个已有的开关拨到另一边。

## 判据（★ 运行前冻结，三件必须同时成立）

* **`W-1` 阶段②仍学到东西**（防止「靠让训练失效换来 `S90` 好看」）：
  `final_loss ≤ 0.5 × first_loss`，且 `final_loss` 有限。
* **`W-2` 进门守卫变可满足**：`S90_post ≤ 0.5`（= `DEF-136-03` 说恒不可满足的那个值，
  **阈值一字不改**）。
* **`W-3` 机制就是所说的那个**（防止「`S90` 降了但原因不是 `W` 跟着动」）：
  `‖W_post − W_pre‖_F / ‖W_pre‖_F ≥ 1e-3`（即写规则真的在训练期间改动了 `W`）。

★ 三件的含义：`W-1` 挡住「关掉学习」；`W-2` 是目标；`W-3` 挡住「碰巧降了」。
**只有 `W-1 ∧ W-2 ∧ W-3` 全过，路径 `A′`（阶段②开着写）才算可行，`DIR-136` 才允许开卡。**

## 明确不回答什么

* 不回答 `§7.2-7`（内容能否变成任务收益）—— 那是卡片的事，本探针只回答「装置允不允许问」。
* 不回答多 seed 稳定性：每臂 **1 个 seed**（`20261028`，锚点同 `P136-0`）。
  ⇒ 若 `W-2` 只是勉强擦边，**不得**据此宣称普适；须在卡片里扩 seed。
* 不回答「`W` 跟得上是否等价于内容有用」：`S90` 低只说明**映射关系还在**。

用法
----
  /opt/pytorch/bin/python dir136/probes/probe136a_wtrack.py            # 两臂都跑
  /opt/pytorch/bin/python dir136/probes/probe136a_wtrack.py --arms phi_plus_write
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

# ---------------------------------------------------------------- 装置补丁（★ 唯一改动点）
# 臂 `phi`：**完全不打补丁**（`train_read_task` 自己把 `no_write` 置 True ⇒ `write` 
#   是空转 ⇒ 与现装置逐字一致）。
# 臂 `phi_plus_write`：把 `write` 换成 `_write_rebind`，使写规则在阶段②继续跑。
_ORIG_WRITE = sgmn_module.LayerMem.write


def _write_rebind(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` **逐字相同**，只把最后一步的 in-place `copy_` 换成**重新绑定**。

    ★ 为什么必须换（本 cycle 实测，不是推测）：`read` 里 `y = sg(W) @ q` 的 `sg` 是
      `.detach()`，它与 `Wfull` **共享 version counter**；autograd 为那个 matmul 保存了
      这个别名，随后对 `Wfull` 做 in-place `copy_` 就令 backward 抛
        RuntimeError: ... modified by an inplace operation ... version 600; expected 599
      （`torch.no_grad()` 拦不住 —— 别名是同一次 forward 里更早时候被保存的。）
    ★ 重新绑定不动旧存储 ⇒ 旧别名保持有效 ⇒ 不报错；且语义正确 —— 该次 forward 的
      读出本来就用的是旧的 `W`。
    ★ 整个函数体包在 `no_grad()` 里：写规则是**状态更新**，本就不该进损失的计算图。
    """
    if self.prev_hs is None:
        return
    with torch.no_grad():
        self.write_calls += 1
        pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
        hf = hs_in.reshape(-1, hs_in.shape[-1])
        _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
                else (lambda z: z.mean(dim=0)))
        k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
        v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)
        self.last_k_sq = float((k ** 2).sum())
        W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
        G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
        if self.use_factorized:
            self.U.copy_(self.U - self.eta * (G @ self.V))
            self.V.copy_(self.V - self.eta * (G.T @ self.U))
        else:
            # ★★ 与原文唯一的差异：`copy_` → 重新绑定
            self.Wfull = (self.Wfull - self.eta * G).detach().requires_grad_(True)
        self.steps += 1


def _set_arm_writer(arm):
    """切换写实现；`phi` 用原版（它本来就不写）。"""
    if arm == "phi_plus_write":
        sgmn_module.LayerMem.write = _write_rebind
    else:
        sgmn_module.LayerMem.write = _ORIG_WRITE

# ---------------------------------------------------------------- 冻结常量
RHO = 0.2966
SEED = 20261028
S90_GATE = 0.5           # ★ 与 `P136-0`/`DEF-136-03` 同值，一字不改
LOSS_RATIO = 0.5         # `W-1`：末/首 ≤ 0.5
W_MOVE_TOL = 1e-3        # `W-3`：‖ΔW‖/‖W‖ ≥ 1e-3
ARMS = ("phi", "phi_plus_write")


def s90_and_w(model, st, facts, owner, chunks):
    """一次取 `S90` 与 `W` 的指纹（`W_of` 只读，不改）。"""
    v, _ = D90.storage_diag(model, st, facts, owner, chunks)
    nw = {li: (float(D90.W_of(m).norm()),
               float(D90.W_of(m).abs().max())) for li, m in st.mems.items()}
    snap = {li: D90.W_of(m).clone() for li, m in st.mems.items()}
    return (None if v is None else float(v)), nw, snap


def one_arm(model, tok, facts, chunks, owner, train_keys, arm, cache):
    """跑一个臂。★ 只拨 `no_write` 这一个开关，别的逐字继承。"""
    key = (RHO, SEED)
    if key in cache:
        g = cache[key]
    else:
        R.RHO = float(RHO)
        g, _ = R.solve_gamma_star(model, facts, chunks, SEED)
        cache[key] = g
    print("  [arm=%s] γ*=%.8f" % (arm, g), flush=True)

    t0 = time.time()
    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    try:
        D90.write_phase(model, st, chunks)                  # 写入阶段（两臂相同）
        pre, _, W_pre = s90_and_w(model, st, facts, owner, chunks)

        # ★★★ 唯一自变量：阶段②期间写是否开着（`phi` = 原版，`phi_plus_write` = 重绑版）
        _set_arm_writer(arm)
        try:
            losses, viol, diverged = D90.train_read_task(
                model, st, tok, facts, train_keys,
                random.Random(1000 + SEED % 100))
        finally:
            sgmn_module.LayerMem.write = _ORIG_WRITE

        post, w_norm, W_post = s90_and_w(model, st, facts, owner, chunks)
        wmove = {}
        for li in W_pre:
            d = float((W_post[li] - W_pre[li]).norm())
            n0 = max(float(W_pre[li].norm()), 1e-30)
            wmove[str(li)] = d / n0
        finite = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
        wc = st.write_calls if hasattr(st, "write_calls") else None
        floss = float(sum(losses[-50:]) / len(losses[-50:])) if losses else None
    finally:
        st.remove()
        sgmn_module.LayerMem.write = _ORIG_WRITE

    f_loss = float(losses[0]) if losses else None
    row = {"arm": arm, "rho": RHO, "seed": SEED, "gamma_star": float(g),
           "s90_pre": pre, "s90_post": post,
           "first_loss": f_loss, "final_loss": floss,
           "loss_ratio": (None if (f_loss in (None, 0.0) or floss is None)
                          else floss / f_loss),
           "w_move_max": (max(wmove.values()) if wmove else None),
           "w_move": wmove, "violations": viol, "diverged": bool(diverged),
           "finite": finite, "n_steps": D90.READ_STEPS,
           "sec": round(time.time() - t0, 1)}
    print("  [arm=%s] S90_pre=%s S90_post=%s loss %.4f→%s (比值 %s) "
          "‖ΔW‖/‖W‖max=%s div=%s %.1fs"
          % (arm, "-" if pre is None else "%.4f" % pre,
             "-" if post is None else "%.4f" % post,
             -1.0 if f_loss is None else f_loss,
             "-" if floss is None else "%.4f" % floss,
             "-" if row["loss_ratio"] is None else "%.3f" % row["loss_ratio"],
             "-" if row["w_move_max"] is None else "%.2e" % row["w_move_max"],
             row["diverged"], row["sec"]), flush=True)
    return row


def build():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(OUT / "p136a_wtrack.json"))
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        print("未知臂：%s（可选 %s）" % (bad, list(ARMS)))
        return 2

    tok, model, facts, chunks, owner, train_keys = build()
    cache, rows = {}, []
    for arm in arms:
        rows.append(one_arm(model, tok, facts, chunks, owner, train_keys,
                            arm, cache))
        _dump(a.out, {"rows": rows})

    print("\n=== 判据（`W-1 ∧ W-2 ∧ W-3` 须同时成立）===", flush=True)
    verdict = {}
    for r in rows:
        c1 = (r["loss_ratio"] is not None and r["final_loss"] is not None
              and r["loss_ratio"] <= LOSS_RATIO)
        c2 = (r["s90_post"] is not None and r["s90_post"] <= S90_GATE)
        c3 = (r["w_move_max"] is not None and r["w_move_max"] >= W_MOVE_TOL)
        verdict[r["arm"]] = {"W-1_learned": bool(c1), "W-2_gate": bool(c2),
                             "W-3_w_moved": bool(c3),
                             "all": bool(c1 and c2 and c3)}
        print("  [%s] W-1 学到=%s（比值 %s ≤ %.2f） W-2 守卫=%s（S90_post %s ≤ %.1f） "
              "W-3 W动了=%s（%.2e ≥ %.0e） ⇒ 全过=%s"
              % (r["arm"], c1,
                 "-" if r["loss_ratio"] is None else "%.3f" % r["loss_ratio"],
                 LOSS_RATIO, c2,
                 "-" if r["s90_post"] is None else "%.4f" % r["s90_post"],
                 S90_GATE, c3,
                 -1.0 if r["w_move_max"] is None else r["w_move_max"],
                 W_MOVE_TOL, verdict[r["arm"]]["all"]), flush=True)

    res = {"dir": "DIR-136", "probe": "P136-0A", "s90_gate": S90_GATE,
           "loss_ratio_tol": LOSS_RATIO, "w_move_tol": W_MOVE_TOL,
           "rho": RHO, "seed": SEED, "verdict": verdict, "rows": rows}
    _dump(a.out, res)
    print("\n读数 → %s" % a.out, flush=True)

    by = {r["arm"]: r for r in rows}
    if "phi_plus_write" in by and "phi" in by:
        a1, a2 = by["phi"]["s90_post"], by["phi_plus_write"]["s90_post"]
        print("★ 对照：phi S90_post=%s ⟶ phi_plus_write S90_post=%s（差 %s）"
              % ("-" if a1 is None else "%.4f" % a1,
                 "-" if a2 is None else "%.4f" % a2,
                 "-" if (a1 is None or a2 is None) else "%+.4f" % (a2 - a1)),
              flush=True)
    return 0 if all(v["all"] for v in verdict.values()) else 1


def _dump(path, obj):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())