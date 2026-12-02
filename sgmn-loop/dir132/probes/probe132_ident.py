"""`P132-1` · 结构核**自纠**：`c` 的身份测试用错了**类数**（48 类 vs 16 类）。

## 为什么要跑这个

`revolve/P132-0-STRUCTURE-CORE.md` ③ 报「身份留一 = 3/48（48 类，机会 1/48）」，并据此追加了
`E6`（`决定三百三十三`）。但 `D104` 的评测项是**题主序**：`key_idx = i // D90.N_DRAWS`（`dir104:592`），
即 **48 项 = 16 题 × 3 次抽样**，且同一题的 3 次抽样 **prompt 完全相同**（只有 4 个候选不同）。

⇒ 同一题的末位 `c` 是**逐位相同**的向量。
⇒ 用 48 类单位阵当身份目标，等于要求**相同输入**映射到**不同** one-hot：任何线性映射都不可能。
⇒ `3/48` 是**类数用错**的必然产物，**不是**「`c` 不含身份」的证据。

本探针用**正确的类数（16 题）**重测，并直接验证「同题 `c` 是否逐位相同」这一结构事实。

## 判读（预写，不得事后改）
* `A1` 同题内 `c` 的最大逐元素绝对差 `== 0`（同一 prompt） ⇒ 48 类测试在**结构上**不可能成立；
  若 `> 0`，说明 prompt 其实不同，则 ③ 的原读数**不必然是伪影**，须另判。
* `A2` **16 类**身份留一（多种 `λ`）：若远高于 `3/48`（如 ≥ 32/48）⇒ `E6` 的**证据不成立**，须出更正。
* `A3` 同时报 48 类读数以便逐位复现旧值 `3`（自证本探针与旧探针同装置）。
"""

import sys, json, pathlib

import numpy as np
import torch

_D132 = pathlib.Path(__file__).resolve().parent.parent   # dir132（本文件在 probes/ 下）
_ROOT = _D132.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114",
           _ROOT / "dir115", _ROOT / "dir117", _ROOT / "dir131", str(_D132)):
    sys.path.insert(0, str(_p))

import R1_task131 as P131                      # noqa: E402
import R1_task117 as P117                      # noqa: E402

D90 = P117.D90
D104 = P117.D104
P115 = P117.P115
OUT = _D132 / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT
SEED = P117.SEEDS[0]
N_ITEM = 48
recs = []
RES = {"probe": "P132-1", "layer": None, "recs": recs, "dir": None}


def rec(tag, msg):
    line = f"  [{tag}] {msg}"
    print(line, flush=True)
    recs.append(line)


# ------------------------------------------------------------------ 线性代数（CPU f64）
def ridge(X, Y, lam):
    """对偶形式：样本 `X (N,d_in)`、目标 `Y (N,d_out)` ⇒ `W (d_out,d_in)`，使 `p_i = W x_i`。

    ★ `N=48 ≪ d=896` 必须走对偶（`XXᵀ+λI` 是 48×48）；原始形式要解 896×896 且 rank≤48 ⇒ 除 `λI` 外奇异。
    """
    X64, Y64 = X.double(), Y.double()
    A = X64 @ X64.T
    A += lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    alpha = torch.linalg.solve(A, Y64)
    return alpha.T @ X64


def loo_classes(X, cls, n_cls, lam):
    """留一：用其余样本拟 `X→onehot(cls)`，看留下那条的 argmax 是否等于自己的类。

    ★ 同一类有多个样本时，留一时该类**仍有样本**在训练集里 ⇒ 这是**正确的**类级留一。
    """
    N = X.shape[0]
    dev = X.device
    Y = torch.zeros(N, n_cls, dtype=torch.float64, device=dev)
    Y[torch.arange(N, device=dev), torch.as_tensor(cls, device=dev)] = 1.0
    hit = 0
    for i in range(N):
        m = torch.ones(N, dtype=torch.bool, device=dev)
        m[i] = False
        M = ridge(X[m], Y[m], lam)
        hit += int(int((M @ X[i]).argmax()) == int(cls[i]))
    return hit


def main():
    torch.manual_seed(SEED)
    tok, model = D90.model_and_tok()
    facts, _parts, _csf, IT = P117.ground(tok)
    items = IT["SPLIT"]["items_ev"]
    assert len(items) == N_ITEM, f"item 数变了：{len(items)}"
    key_of = [it["key_idx"] for it in items]
    n_key = len(set(key_of))
    RES["n_item"], RES["n_key"] = len(items), n_key
    rec("P132-1-0", f"{len(items)} 项 · 真实类数={n_key}（`key_idx = i // N_DRAWS`）"
                      f" · 旧探针误用 {len(items)} 类")

    st = D90.make_stack(gamma=P117.GAMMA_TR, no_write=True, seed=SEED)
    LAy = sorted(st.mems)
    li = LAy[-1]
    RES["layer"], RES["layers"] = li, LAy
    C = []
    with torch.no_grad():
        for it in items:
            ids = torch.tensor([it["prompt_ids"]], device="cuda")
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states[li][0, -1, :]
            C.append(hs.detach().float().cpu())
    C = torch.stack(C)                                   # (48, 896) CPU f32
    RES["c_shape"] = list(C.shape)

    # ---- A1：同题内 c 是否逐位相同 ----
    worst = 0.0
    for k in sorted(set(key_of)):
        idx = [i for i, kk in enumerate(key_of) if kk == k]
        sub = C[idx]
        d = (sub - sub[0]).abs().max().item()
        worst = max(worst, d)
    RES["A1_max_within_key_absdiff"] = worst
    same = (worst == 0.0)
    RES["A1_prompts_identical_within_key"] = bool(same)
    rec("P132-1-A1", f"同题内 `c` 最大逐元素绝对差 = {worst:.1e} ⇒ "
                      f"同题 prompt {'逐位相同' if same else '**不同**'}")

    X = C.double()
    Xc = X - X.mean(0, keepdim=True)

    # ---- A3：48 类（复现旧值） ----
    cls48 = list(range(N_ITEM))
    old = loo_classes(Xc, cls48, N_ITEM, 1.0)
    RES["A3_loo_48class"] = old
    rec("P132-1-A3", f"48 类留一 = {old}/{N_ITEM}（旧结构核报 3 ⇒ 逐位复现={old == 3}）")

    # ---- A2：16 类（正确的类数），扫 λ ----
    tgt = {}
    for k in sorted(set(key_of)):
        tgt[k] = len(tgt)
    cls16 = [tgt[k] for k in key_of]
    RES["A2_loo_16class"] = {}
    for lam in (0.1, 1.0, 10.0, 100.0):
        h = loo_classes(Xc, cls16, n_key, lam)
        RES["A2_loo_16class"][str(lam)] = h
        rec("P132-1-A2", f"16 类留一（λ={lam:g}）= {h}/{N_ITEM} · 类内命中率={h/N_ITEM:.4f}"
                          f"（机会={1.0/n_key:.4f}）")

    # ---- A4：值信息（**只在跨题对之间比**，否则同题的平凡对会污染） ----
    # ★ 同题 3 项的 `c` 逐位相同（A1）⇒ 同题对必然 cos=1；把它们算进「同值对」会虚高。
    #   正确口径：取**不同题**的对，再按「值是否相同」分组比较。
    Cn = Xc / Xc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    val_of = [facts[it["key_idx"]]["val"] for it in items]
    kof = key_of
    same_v, diff_v = [], []
    for i in range(N_ITEM):
        for j in range(i + 1, N_ITEM):
            if kof[i] == kof[j]:
                continue                       # 同题 ⇒ 平凡对，排除
            c = float(Cn[i] @ Cn[j])
            (same_v if val_of[i] == val_of[j] else diff_v).append(c)
    RES["A4_value_info"] = {
        "n_same_pairs": len(same_v), "n_diff_pairs": len(diff_v),
        "cos_same_mean": float(np.mean(same_v)) if same_v else None,
        "cos_diff_mean": float(np.mean(diff_v)) if diff_v else None,
        "gap": (float(np.mean(same_v) - np.mean(diff_v)) if same_v else None),
    }
    a4 = RES["A4_value_info"]
    rec("P132-1-A4", f"跨题对：同值 {a4['n_same_pairs']} 对 cos={a4['cos_same_mean']}"
                      f" · 异值 {a4['n_diff_pairs']} 对 cos={a4['cos_diff_mean']}"
                      f" · 差={a4['gap']}")
    # ★ 旧读数的复现：**含**同题平凡对（= 旧探针口径）
    sv2, dv2 = [], []
    for i in range(N_ITEM):
        for j in range(i + 1, N_ITEM):
            c = float(Cn[i] @ Cn[j])
            (sv2 if val_of[i] == val_of[j] else dv2).append(c)
    RES["A4b_old_convention"] = {
        "cos_same_mean": float(np.mean(sv2)), "cos_diff_mean": float(np.mean(dv2)),
        "gap": float(np.mean(sv2) - np.mean(dv2)),
    }
    rec("P132-1-A4b", f"旧口径（**含**同题平凡对）：同值 cos={np.mean(sv2):.6f}"
                       f" · 异值 cos={np.mean(dv2):.6f} · 差={np.mean(sv2)-np.mean(dv2):.6f}"
                       "（旧结构核报 +0.0546 ⇒ 核对）")

    out = pathlib.Path(__file__).resolve().parent.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    RES["dir"] = str(out)
    (out / "probe132_ident.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  已写 {out / 'probe132_ident.json'}", flush=True)


if __name__ == "__main__":
    main()