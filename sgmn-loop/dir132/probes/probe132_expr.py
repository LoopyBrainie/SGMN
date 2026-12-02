#!/usr/bin/env python3
"""DIR-132 探针（**开卡前结构核**，不冻结任何判据）：`E2`（参数化）还是 `E4`（写入侧）？

为什么需要它：`DIR-131` 判 `C131-FALSIFY`，把 `§7.2-7`「前向任务收益」的机制候选从三砍到二 ——
`E5`（幅值，`D-148` 已排除）与 `E1`（训练目标，`D-162` 本卡排除）之后，只剩
**`E2` 参数化/优化** 与 **`E4` 写入侧** 并列未分。`DIR-131` **结构上不能**区分二者：
它的两条臂都在 `no_write=True` 且 `W` 为**冻结随机**下运行（`S131-1` 实测 6/6 格 `W` 逐位未变）。

★ 本探针**不训练**、**不判定**。它只量四个**结构量**，用来决定下一张卡该怎么写：

  ① `W` 的可逆性 —— 读路径 `m = Wo·sg(W)·Wq·c` 在 `W` 固定时就是 `B·W·A`。
     若 `W` 可逆，取 `A = W⁻¹M`、`B = I` 即得**任意**线性 `M`
     ⇒ `E2` 的「可表达性」根本不是约束，除非 `W` 退化。
  ② 闭式最优线性读出的**上界**（ridge `M = E_true Cᵀ(CCᵀ+λI)⁻¹`）：
     样本内（纯可表达性）与留一（可学习性）两个口径分开报。
  ③ `c` 里有没有**身份**、有没有**值**（`D-133@DIR-103` 在同族装置上量过 `c` 不含值、
     但身份线性可解；本探针要在**本装置的 `c`** 上复核，不得照搬）。
  ④ **决定性自证**：把 ② 的闭式 `M` 用 `A = W⁻¹M`、`B = I` **装进装置本体**，
     实测协议 `acc` —— 这一步把「闭式解是否在本装置参数化之内」从**论证**变成**测量**。

★ 判读规则（写在任务行里，不是判据）：②低 ⇒ `E2`；②高而训练达不到 ⇒ **优化**；
  ②高但须依赖 `c` 的身份而 `W` 无内容 ⇒ `E4`。
★ 纪律：探针落 `dir132/probes/`（`K12/K19/K24` 射程外，见 `P136-5`）；
  只读不改装置；`W`/`Wq`/`Wo` 装完后**必须**逐位或范数复核，证明装的是我以为的东西。
"""

import json
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_D132 = _HERE.parent
_ROOT = _D132.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114",
           _ROOT / "dir115", _ROOT / "dir117", _ROOT / "dir131", str(_D132)):
    sys.path.insert(0, str(_p))

import R1_task131 as P131        # noqa: E402
import R1_task117 as P117        # noqa: E402

D90 = P117.D90
D104 = P117.D104
P115 = P117.P115

OUT = _D132 / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT

RECS = []
RES = {"dir": "DIR-132", "probe": "expr", "stage": "pre-card-structure"}


def rec(name, detail, value=None):
    RECS.append({"name": name, "detail": str(detail), "value": value})
    print(f"  [{name}] {detail}", flush=True)


def _f(x):
    return float(x)


# ---------------------------------------------------------------- capture
def capture_c(st, model, items):
    """在**不改变任何行为**的前提下捉每层 `c = sg(hs_in)` 的末位。

    `read(hs_in)` 收到的是**层输入**（pre-hook），`gamma*m` 在 forward 里加。
    故这里只**记录**、不替换返回值 ⇒ 前向与原始装置逐位一致。"""
    cap = {}
    for li, mem in st.mems.items():
        if not hasattr(mem, "_orig_read2"):
            mem._orig_read2 = mem.read
        orig = mem._orig_read2

        def mk(orig=orig, li=li):
            def read(hs_in, drop_sg=False):
                cap.setdefault(li, []).append(hs_in.detach()[:, -1, :].clone())
                return orig(hs_in, drop_sg)
            return read
        mem.read = mk()          # ★ 不能写 mk(li)：那会把 li 传给 orig 默认参数
    try:
        for it in items:
            D90.nll_of_candidate(model, st, it["prompt_ids"],
                                 it["cand"][0][0])
    finally:
        for li, mem in st.mems.items():
            mem.read = mem._orig_read2
    return {li: torch.cat(v, 0) for li, v in cap.items()}


# ---------------------------------------------------------------- ridge
def ridge(X, Y, lam):
    """闭式 ridge 的**对偶形式**：样本 `X (N,d_in)`、目标 `Y (N,d_out)` ⇒ `W (d_out,d_in)`。

    ★ 必须走对偶：`N=48 ≪ d=896`。原始形式要解 `(XᵀX+λI)⁻¹` 是 **896×896**（rank≤48 ⇒
      除 `λI` 外奇异，数值上病态）；对偶形式解 **48×48** 的 `XXᵀ+λI`，快且稳。
      两者由 push-through 恒等式相等：`(XᵀX+λI)⁻¹Xᵀ = Xᵀ(XXᵀ+λI)⁻¹`。
    ★ 返回 `W` 使 `p_i = W x_i`（即 `P = X Wᵀ`）。
    """
    X64, Y64 = X.double(), Y.double()
    A = X64 @ X64.T
    A += lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)   # ★ 必须跟随设备
    alpha = torch.linalg.solve(A, Y64)          # (N, d_out)
    return alpha.T @ X64                        # (d_out, d_in)


def cos_argmax_acc(P, E):
    """`P (N,d)` 对 16 个值嵌入 `E (16,d)` 做 cos-argmax，返回逐项命中率。"""
    Pn = P / P.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    En = E / E.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    En = En.to(P.device)
    hit = (Pn @ En.to(Pn.device).T).argmax(dim=1)
    return hit


def main():
    tok, model = D90.model_and_tok()
    facts, _parts, _csf, IT = P117.ground(tok)
    items = IT["SPLIT"]["items_ev"]
    vals, ids, E, En = P131.value_emb(model, tok, facts)
    v2i = {v: i for i, v in enumerate(vals)}
    N_ITEM = len(items)
    RES["n_item"] = N_ITEM
    rec("P132-0", f"{N_ITEM} 个评测 item；16 个值嵌入；d_model={E.shape[1]}")

    # 每个 item 的**正确值**下标（值向量以 facts[key_idx] 为准，不靠 cand 顺序）
    tgt_val = torch.tensor([v2i[facts[it["key_idx"]]["val"]] for it in items])
    # ★ 线性代数一律 CPU float64：48×896 极小，且彻底消除 cuda/cpu 混用（本轮已踩两次）
    E64 = E.double().cpu()
    E_true = E64[tgt_val]                     # (N, d) 该 item 正确值的嵌入（CPU f64）
    ref_tgt = D104.targets_of(items)
    agree = int(sum(1 for i in range(N_ITEM) if int(ref_tgt[i]) == int(tgt_val[i])))
    rec("P132-0b", f"我的 tgt_val 与 D104.targets_of 一致 {agree}/{N_ITEM}"
                   "（★ 二者语义不同：前者是 16 值表下标，后者是 4 候选下标；仅核对都不为 None）")

    st = D90.make_stack(gamma=P117.GAMMA_TR, no_write=True, seed=P117.SEEDS[0])
    try:
        LAy = sorted(st.mems)
        # ---------------- ① W 的可逆性 ----------------
        for li in LAy:
            mem = st.mems[li]
            W = D90.W_of(mem).detach().double()
            sv = torch.linalg.svdvals(W)
            # ★ 秩直接用已算的奇异值定，不再调 matrix_rank（它会再跑一次 896² SVD）
            _tol = sv.max() * max(W.shape) * torch.finfo(W.dtype).eps
            rank_f64 = int((sv > _tol).sum().item())
            Wn = D90.W_of(mem).detach().double()
            W0d = mem.W0.detach().double()
            drift = _f((Wn - W0d).norm() / W0d.norm().clamp_min(1e-12))
            RES.setdefault("W", {})[str(li)] = {
                "shape": list(W.shape), "dtype": str(D90.W_of(mem).dtype),
                "sv_max": _f(sv.max()), "sv_min": _f(sv.min()),
                "cond": _f(sv.max() / sv.min().clamp_min(1e-30)),
                "rank_f64": rank_f64,
                "rel_drift_vs_W0": drift,
                "sv_log10_spread": _f(torch.log10(sv.max() / sv.min())),
            }
            r = RES["W"][str(li)]
            rec(f"P132-1@L{li}", f"W {r['shape']} · rank={r['rank_f64']} · "
                                f"cond={r['cond']:.4g} · min σ={r['sv_min']:.4g} · "
                                f"‖W−W⁰‖/‖W⁰‖={drift:.3e}")

        # ---------------- 捉 c（原样前向） ----------------
        C = capture_c(st, model, items)
        for li in LAy:
            rec(f"P132-2@L{li}", f"c 形状={list(C[li].shape)} · "
                                f"‖c‖均值={_f(C[li].norm(dim=-1).mean()):.4f}")

        # ---------------- ③ c 里有没有身份 / 有没有值 ----------------
        for li in LAy:
            X = C[li].double().cpu()
            Xc = X - X.mean(0, keepdim=True)
            sv = torch.linalg.svdvals(Xc)
            rank = int((sv > sv.max() * 1e-6).sum().item())
            # 同值对 vs 异值对 的 cos（值信息是否在 c 里）
            Xn = Xc / Xc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            Sim = Xn @ Xn.T
            iu = torch.triu_indices(N_ITEM, N_ITEM, offset=1)
            same = (tgt_val[iu[0]] == tgt_val[iu[1]])
            cos_same = _f(Sim[iu[0][same], iu[1][same]].mean()) if int(same.sum()) else None
            cos_diff = _f(Sim[iu[0][~same], iu[1][~same]].mean()) if int((~same).sum()) else None
            # 身份可否线性解出（中心化 ridge，留一）
            dev = Xc.device
            Eye = torch.eye(N_ITEM, dtype=torch.float64, device=dev)
            hit = 0
            for i in range(N_ITEM):
                m = torch.ones(N_ITEM, dtype=torch.bool, device=dev); m[i] = False
                M = ridge(Xc[m], Eye[m], 1.0)
                pred = (M @ Xc[i]).argmax().item()
                hit += int(pred == i)
            RES.setdefault("c", {})[str(li)] = {
                "rank_centered": rank, "cos_same": cos_same, "cos_diff": cos_diff,
                "identity_loo": hit, "n_item": N_ITEM,
            }
            rec(f"P132-3@L{li}", f"中心化 rank={rank} · cos(同值)={cos_same} · "
                                f"cos(异值)={cos_diff} · 身份留一={hit}/{N_ITEM}")

        # ---------------- ② 闭式最优线性读出的上界 ----------------
        for li in LAy:
            for lam in (1.0, 10.0, 100.0):
                X = C[li].double().cpu()
                M = ridge(X, E_true, lam)            # (d, d)
                # 样本内
                P = (M @ X.T).T
                ins = cos_argmax_acc(P, E64)
                acc_in = _f((ins == tgt_val).float().mean())
                # 留一
                hit = 0
                for i in range(N_ITEM):
                    mm = torch.ones(N_ITEM, dtype=torch.bool, device=X.device)
                    mm[i] = False
                    Mi = ridge(X[mm], E_true[mm], lam)
                    pi = Mi @ X[i]
                    hit += int(cos_argmax_acc(pi[None, :], E64)[0] == tgt_val[i])
                RES.setdefault("ridge", {})[f"L{li}|lam{lam:g}"] = {
                    "cos_acc_in": acc_in, "cos_acc_loo": hit, "n_item": N_ITEM,
                }
                rec(f"P132-4@L{li}|λ{lam:g}", f"闭式 ridge：样本内 cos-acc={acc_in:.4f} · "
                                             f"留一={hit}/{N_ITEM}")

        # ---------------- ④ 把闭式 M 装进装置本体 ----------------
        # m = Wo·sg(W)·Wq·c。取 Wq := W⁻¹M、Wo := I ⇒ 得 M（若 W 可逆）。
        li = LAy[-1]                       # 末层（DIR-131 的 m 也取多层；此处先证末层）
        mem = st.mems[li]
        lam = 1.0
        M = ridge(C[li].double().cpu(), E_true, lam)
        W = D90.W_of(mem).detach().double().cpu()
        try:
            Winv = torch.linalg.inv(W)
        except Exception as e:                                  # noqa: BLE001
            rec("P132-5", f"W 不可逆，④ 无法做：{e}")
            Winv = None
        if Winv is not None:
            with torch.no_grad():
                Wq_save = mem.Wq.detach().clone()
                Wo_save = mem.Wo.detach().clone()
                mem.Wq.copy_((Winv @ M).to(mem.Wq.dtype))
                mem.Wo.copy_(torch.eye(mem.Wo.shape[0], mem.Wo.shape[1],
                                       dtype=mem.Wo.dtype, device=mem.Wo.device))
            # 自证：装置当前真的表达 M
            Xs = C[li].double().cpu()
            y_dev = (D90.W_of(mem).detach().double().cpu() @ mem.Wq.detach().double().cpu() @ Xs.T).T
            y_des = (M @ Xs.T).T
            rel = _f((y_dev - y_des).norm() / y_des.norm().clamp_min(1e-12))
            rec("P132-5a", f"装置内复核：‖W·Wq·c − M·c‖/‖M·c‖ = {rel:.3e}")
            # ★ 必须控幅值：`M·c` 拟合的是**未归一化**的值嵌入（‖e‖~15），直接按 γ 注入
            #   并不在 `D-147` 的 0.2703‖h‖ 工作点上 ⇒ 裸 γ 扫描的 acc 无法归因。
            #   这里复刻 `DIR-131` 的 `normmatch`：逐 token 把 ‖m̂‖ 钉成 e*，再由 γ 给 mult。
            # ★ `P131.E_STAR` 在 import 时是 None（只在 stage_a() 里赋全局）⇒ 现算，
            #   并顺带核对归档常数（等价于 S131-4b 的自证，免费拿到）
            e_star = float(E.norm(dim=-1).mean())
            _arch = float(P131.E_STAR_ARCHIVED)
            RES["e_star"] = {"now": e_star, "archived": _arch,
                             "rel_diff": abs(e_star - _arch) / _arch}
            rec("P132-5a0", f"e* 现算={e_star:.17f} · 归档={_arch:.17f} · "
                            f"相对差={abs(e_star - _arch) / _arch:.3e}")
            base_read = mem.read

            def mk_nm(base=base_read):
                def read(hs_in, drop_sg=False):
                    m = base(hs_in, drop_sg)
                    n = m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    m2 = m * (e_star / n)
                    mem.injection = m2
                    return m2
                return read
            mem.read = mk_nm()
            # ★★ 归因必需：只改末层的 Wq/Wo，另两层仍是**随机**读出 ⇒ 若它们也按 γ 注入，
            #    那部分就是纯噪声，会把读数压低。故把非末层的 γ 钉成 0，只留被测层。
            tgt = D104.targets_of(items)
            with torch.no_grad():
                for other in LAy[:-1]:
                    st.mems[other].gamma.fill_(0.0)
            RES["install_iso"] = {"patched_layer": li, "zeroed": [x for x in LAy[:-1]]}
            for mult in (1, 10, 100, 300, 1000, 3000, 10000):
                with torch.no_grad():
                    mem.gamma.fill_(float(P117.GAMMA_TR) * mult)
                a, ok, fin = P117.acc_of(model, st, items, tgt)
                RES.setdefault("install_iso_normmatch", {})[str(mult)] = {
                    "acc": a, "n_ok": (int(sum(ok)) if ok else None), "finite": bool(fin),
                }
                rec(f"P132-5d|mult{mult}", f"装 M（normmatch，‖m̂‖=e*={e_star:.6f}）"
                                           f" acc={a} · n_ok={sum(ok) if ok else None}/{N_ITEM}"
                                           f" · finite={fin}")
            mem.read = base_read
            with torch.no_grad():
                mem.Wq.copy_(Wq_save); mem.Wo.copy_(Wo_save)
    finally:
        st.remove()

    RES["recs"] = RECS
    (OUT / "probe132_expr.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  已写 {OUT / 'probe132_expr.json'}", flush=True)


if __name__ == "__main__":
    main()