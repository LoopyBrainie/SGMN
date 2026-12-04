#!/usr/bin/env python3
"""`P136-0M2` **前置侦察**（不是正式轮、不产证据行、不进 `agg()`）。

## 为什么先跑这个

`D-170` 把 `B` 的 4 步发散归因为「乘积分解的**尺度退化**（`U→cU, V→V/c` 不改变 `W`，
故无项约束 `‖U‖/‖V‖`）」。★★ 但那条归因是从**源码注释描述的那条更新规则**推出来的，
而不是从**实测的运行规则**推出来的。本侦察先验证这两者是否同一件事。

## 待验证的两条精确关系

`write()` 源码（`sgmn_module.py:104-105`）逐字是：

    self.U.copy_(self.U - self.eta * (G @ self.V))      # 注释写「同步：用旧 U、旧 V」
    self.V.copy_(self.V - self.eta * (G.T @ self.U))    # ← RHS 在 U 已被替换之后求值

记 `U' = U - ηGV`，则 `V` 的更新用的是 **U'** 而不是 **U**。若如此，令
`p = tr(UᵀGV)`、`q = η²‖GV‖²`，逐字展开得

    Δ‖U‖² = -2η p + q
    Δ‖V‖² = -2η p + 2q + η²‖GᵀU'‖²

⇒ **`Δ‖V‖² - Δ‖U‖² = η²( ‖GV‖² + ‖GᵀU'‖² )`**  —— 一个**精确的、可证伪的恒等式**。

★ 若它是**同步**的（注释为真），则 `tr(UᵀGV) = tr(VᵀGᵀU)` 逐字相等 ⇒
`Δ‖U‖²` 与 `Δ‖V‖²` 的**一阶部分必然相同**，恒等式右边应为 `O(η³)`≈0。
⇒ 两种世界给出**数量级不同**的右边，实测即可判定，无需争论。

## 量级为什么不能按 η² 丢掉

`η = 3e-5` ⇒ `η² = 9e-10` 看似可忽略。但 `k` **未归一化**（`‖k‖ ≈ 67`）且
`‖W‖_F ≈ 39` ⇒ `‖Wk - v‖` 是 **O(10³)**，于是 `‖GV‖ ≈ α‖Wk-v‖·|kᵀV| ≈ O(10^4~10^5)`，
**`η²‖GV‖² ≈ O(1~10)`** —— 与 `‖V‖² ≈ 72` 同量级，**逐字不可忽略**。
`D-170` 的 `--diag-div` 表给出 `Δ‖V‖² = +5.50`、`Δ‖U‖² = -3.71`，差 **9.21**
⇒ 反解得 `η²‖GV‖² ≈ 4.6`，正落在该量级。

★★ 因此本侦察的判据不是「发散不发散」，而是**恒等式是否成立**：
  - 成立 ⇒ 运行规则 = 异步规则，`D-170` 的归因**不完整**（gauge 自由是*可能性*，异步项是*驱动*）；
  - 不成立 ⇒ 运行规则既非同步也非上述异步形式，`D-170` 的机制叙述须整体重述。

用法：`/opt/pytorch/bin/python precheck136m2.py [--seed S] [--steps N]`
"""
import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136m_factorized as M                                   # noqa: E402

L, E = M.L, M.E
import sgmn_module as SM                                            # noqa: E402
D90 = M.D90
OUTP = pathlib.Path(L.OUT)


def _agg_of(m):
    return (lambda z: z.amax(dim=0)) if m.op == "maxpool" else (lambda z: z.mean(dim=0))


def _snap_pre(m):
    """按 `write()` 的**源码顺序**复算 `k, v, W, G`（数值等同；`sg` 是恒等）。"""
    pf = m.prev_hs.reshape(-1, m.prev_hs.shape[-1])
    hf = m.__dict__["_hs_in_probe"].reshape(-1, m.__dict__["_hs_in_probe"].shape[-1])
    agg = _agg_of(m)
    k = agg(pf @ m.Pk) * m.pk_scale
    v = agg(hf @ m.Pv)
    U = m.U.detach().clone()
    V = m.V.detach().clone()
    W = m.W0 + U @ V.T
    G = m.alpha * torch.outer(W @ k - v, k) + m.lam * (W - m.W0)
    return dict(k=k.detach(), v=v.detach(), U=U, V=V, W=W, G=G.detach())


def make_hook(log):
    """包住 `LayerMem.write`：**先复算、后调原函数**，只记录、不改行为。"""
    orig = SM.LayerMem.write

    def hooked(self, hs_in, drop_sg=False):
        if (self.prev_hs is None or self.no_write
                or not getattr(self, "use_factorized", False)):
            return orig(self, hs_in, drop_sg)
        self.__dict__["_hs_in_probe"] = hs_in
        pre = _snap_pre(self)
        orig(self, hs_in, drop_sg)                      # ← 原函数，行为一字不改
        dU = self.U.detach() - pre["U"]
        dV = self.V.detach() - pre["V"]
        eta = float(self.eta)
        GV = pre["G"] @ pre["V"]                         # (d_v, r)
        GtU = pre["G"].T @ pre["U"]                      # (d_k, r)
        GtUp = pre["G"].T @ (pre["U"] - eta * GV)        # 异步版（用 U'）
        dW = dU @ pre["V"].T + pre["U"] @ dV.T + dU @ dV.T
        refW = -eta * pre["G"]
        n2 = lambda t: float((t ** 2).sum())
        log.append(dict(
            layer=int(getattr(self, "_probe_li", -1)), eta=eta,
            nU0=n2(pre["U"]), nV0=n2(pre["V"]),
            dU=n2(dU), dV=n2(dV),
            # 三条候选规则的残差（相对）
            r_rule_U=float((dU + eta * pre["G"] @ pre["V"]).norm()
                           / max(1e-30, (eta * pre["G"] @ pre["V"]).norm())),
            r_sync_V=float((dV + eta * GtU).norm() / max(1e-30, (eta * GtU).norm())),
            r_async_V=float((dV + eta * GtUp).norm() / max(1e-30, (eta * GtUp).norm())),
            # ★ 恒等式两边
            lhs=n2(pre["V"] + dV) - n2(pre["V"]) - (n2(pre["U"] + dU) - n2(pre["U"])),
            rhs=eta * eta * (n2(GV) + n2(GtUp)),
            # 增益
            gain=float(dW.norm() / max(1e-30, refW.norm())),
            # 量级
            nk=float(pre["k"].norm()), na=float((pre["W"] @ pre["k"] - pre["v"]).norm()),
            ktV=float((pre["k"] * (pre["V"].sum(dim=1))).sum()),
            nGV=n2(GV), nGtU=n2(GtU),
            p=float((pre["U"] * (pre["G"] @ pre["V"])).sum()),
        ))
        return None

    return orig, hooked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()

    L.ensure(a.seed)                     # 先跑完阶段①，避免把 phase① 的写也记进来
    log = []
    orig, hooked = make_hook(log)
    for li, m in L.BASE[a.seed][6].mems.items():
        m.__dict__["_probe_li"] = li
    SM.LayerMem.write = hooked
    try:
        M.diag_div(seed=a.seed, n_steps=a.steps)
    finally:
        SM.LayerMem.write = orig

    print("\n  ==== 逐写记录（layer %s）====" % sorted(set(r["layer"] for r in log)))
    print("  %-4s %-12s %-12s %-12s %-12s %-10s %-10s"
          % ("n", "Δ‖U‖²", "Δ‖V‖²", "lhs(实测)", "rhs(预测)", "r_sync_V", "r_async_V"))
    import math
    for i, r in enumerate(log):
        dU2, dV2 = r["nU0"] - r["nU0"] + r["dU"], r["dV"]
        print("  %-4d %-12.6g %-12.6g %-12.6g %-12.6g %-10.3g %-10.3g"
              % (i, r["dU"] - 0.0, dV2, r["lhs"], r["rhs"], r["r_sync_V"], r["r_async_V"]))

    print("\n  ==== 规则辨识（相对残差，越小越像）====")
    okU = max(r["r_rule_U"] for r in log)
    rs = max(r["r_sync_V"] for r in log)
    ra = max(r["r_async_V"] for r in log)
    print("  ΔU == -η(GV)          : max rel resid = %.3e  %s" % (okU, "OK" if okU < 1e-6 else "✗"))
    print("  ΔV == -η(GᵀU)  [同步] : max rel resid = %.3e" % rs)
    print("  ΔV == -η(GᵀU') [异步] : max rel resid = %.3e" % ra)
    print("  ⇒ 运行规则判定：%s" % ("**异步**（V 用更新后的 U）"
                                   if ra < rs * 1e-3 else
                                   ("**同步**" if rs < ra * 1e-3 else "两者都不精确匹配")))

    print("\n  ==== 平衡律恒等式 ====")
    print("  %-4s %-14s %-14s %-12s %-10s" % ("n", "lhs", "rhs", "lhs/rhs", "gain"))
    for i, r in enumerate(log):
        rr = r["lhs"] / r["rhs"] if r["rhs"] else float("nan")
        print("  %-4d %-14.6g %-14.6g %-12.4g %-10.3g" % (i, r["lhs"], r["rhs"], rr, r["gain"]))
    print("\n  ==== 量级 ====  ‖k‖ ‖a‖=|kᵀV| η²‖GV‖² ‖GᵀU‖²")
    for i, r in enumerate(log):
        print("  %-4d ‖k‖=%-10.4g ‖a‖=%-10.4g |kᵀV|=%-10.4g η²‖GV‖²=%-10.4g ‖GᵀU‖²=%-12.4g"
              % (i, r["nk"], r["na"], r["ktV"], r["eta"] ** 2 * r["nGV"], r["nGtU"]))

    OUTP.mkdir(parents=True, exist_ok=True)
    (OUTP / "precheck136m2.json").write_text(
        json.dumps({"seed": a.seed, "steps": a.steps, "log": log}, indent=1), encoding="utf-8")
    print("\n  → %s" % (OUTP / "precheck136m2.json"))


if __name__ == "__main__":
    main()