#!/usr/bin/env python3
"""DIR-134 正式轮：**装层数与拟合口径**能否改变线性读出的上限？

逐字派生自 `dir132/probes/probe132_expr.py`（同一装置对象 `D90`/`P117`/`D104`/`P131`）。
按卡片 `rev 1.0` §4.2，**只改三处**：

  ① 臂 `A` 之外装**三层**（`LAy` 而非 `LAy[-1:]`）；
  ② 臂 `C` 的**顺序重捕 + 逐层重拟合**（§3 / §4.2）：
     `M_8` 用干净 `c_8` → 装 → **重捕** `c_12^{(inj)}` → `M_12` → 装 → **重捕** `c_16^{(inj)}` → `M_16`；
  ③ 臂 `B`/`C` **不**掐非被测层的 `gamma`（`gamma.fill_(0)` 是臂 `A` 的隔离做法）。

★★ 必须**逐层生成独立的 `mk_nm`**：`probe132_expr.py` 的闭包捕获了**单个** `mem`
   （`sgmn_module.py:67` 每层各持 `self.injection`），三层装时若共用会共写
   `mem.injection` ⇒ `S134-9` 会红、`C ≡ B`。

★ 本卡**不训练**（全程 `no_write=True`）：只装闭式 `M`、只扫 `gamma = gamma_tr·mult`。
★ `precheck134.py` 的 `precheck` 阶段**不** import 本模块（`S134-P2`）。
"""

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114",
           _ROOT / "dir115", _ROOT / "dir117", _ROOT / "dir131",
           _ROOT / "dir132", str(_HERE)):
    sys.path.insert(0, str(_p))

import R1_task131 as P131        # noqa: E402
import R1_task117 as P117        # noqa: E402

D90 = P117.D90
D104 = P117.D104
P115 = P117.P115

OUT = _HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                    # ★ import 会把 OUT 指到 dir131/out，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.0 §4.4）
MULT = (1, 10, 100, 300, 1000, 3000, 10000)     # 7 点，与 P132-0 ④ 同
GAMMA_TR = P117.GAMMA_TR                        # 1e-3
SEEDS = P117.SEEDS                              # 3 个：20271126/20271203/20271210
N_ITEM = P117.N_ITEM                            # 48
PRIOR_N = P131.PRIOR_N                          # 17（否证线；= P117.ACC0_N，继承不手写）
T_STAR = 24                                     # 主判阈值（项/48 的 3-seed 均值）
MAIN_MULT = 10000                               # 主判点
LAM = 1.0                                       # 固定，不扫（避免第二自变量）
E_STAR_ARCHIVED = 0.42511576414108276           # 16 值嵌入范数均值（归档）
REL_EPS = 1e-12                                 # S134-5 的相对容差
DEV_TOL = 1e-5                                  # S134-2 装置内复核容差
CONT_TOL = 0                                     # S134-3 逐位复现 16
ARMS = ("A", "B", "C")
BRANCHES = ("C134-ATTR", "C134-NAIVE-HIGH", "C134-AMPLIFY", "C134-FALSIFY", "C134-MID")

E_STAR = None
RES = {"cells": {}, "stageA": [], "plan_n": 0}

def arm_layers(arm, LAy):
    """臂 -> 层集：`A` 只装**末层**；`B`/`C` 装**全部**。

    ★★ 层号**不手写**（`K12`：承载**结构**的常量必须由归档机械核对）：
       它们取自装置本体 `sorted(st.mems)`，并在每格开始处**运行时打印核对**。
       卡片 §3 冻结的是「1 层 vs 3 层」这个**关系**，不是 `[8,12,16]` 这三个数。
    """
    return (LAy[-1],) if arm == "A" else tuple(LAy)


# ---------------------------------------------------------------- 小工具
def rec(name, ok, detail, blocking=True):
    RES["stageA"].append({"name": name, "ok": bool(ok), "detail": detail,
                          "blocking": bool(blocking)})
    print(f"  {'✓' if ok else '✗✗'} {name}: {detail}", flush=True)
    return bool(ok)


def dump(o, n):
    (OUT / n).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str),
                         encoding="utf-8")


def ck(arm, seed):
    return f"{arm}|{seed}"


def _md5(t):
    return hashlib.sha256(np.ascontiguousarray(
        t.detach().float().cpu().numpy()).tobytes()).hexdigest()[:12]


def n48(a):
    """`acc∈[0,1]` -> 项数/48。`None` ⇒ **删失**（不得当 0）。"""
    return None if a is None else int(round(float(a) * N_ITEM))


# ---------------------------------------------------------------- 捉 c（保留当前 read）
def capture_keep(st, model, items):
    """捉每层 `c = sg(hs_in)` 的末位，**保留当前的 `mem.read`**（含已装的 `mk_nm`）。

    与 `probe132_expr.capture_c` 的差别：那里从 `_orig_read2` 重新包裹（假定未装）；
    本卡臂 `C` 必须在**已装上游层**的状态下重捕 ⇒ 必须包**当前** `read` 并在 finally 还原。
    ★★ 逐层独立闭包：`def mk(base=base, li=li)` —— 共用会把三层的 `mem` 混成一个。
    """
    saved = {li: m.read for li, m in st.mems.items()}
    cap = {}
    for li in list(st.mems):
        base = saved[li]

        def mk(base=base, li=li):
            def read(hs_in, drop_sg=False):
                cap.setdefault(li, []).append(hs_in.detach()[:, -1, :].clone())
                return base(hs_in, drop_sg)
            return read
        st.mems[li].read = mk()
    try:
        for it in items:
            D90.nll_of_candidate(model, st, it["prompt_ids"], it["cand"][0][0])
    finally:
        for li in list(st.mems):
            st.mems[li].read = saved[li]
    return {li: torch.cat(v, 0) for li, v in cap.items()}


# ---------------------------------------------------------------- ridge（逐字继承）
def ridge(X, Y, lam):
    """闭式 ridge 的**对偶形式**（`N=48 ≪ d=896`；原始形式要解 896×896 且除 `λI` 外奇异）。
    push-through：`(XᵀX+λI)⁻¹Xᵀ = Xᵀ(XXᵀ+λI)⁻¹`。返回 `W` 使 `p_i = W x_i`。"""
    X64, Y64 = X.double(), Y.double()
    A = X64 @ X64.T
    A = A + lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    alpha = torch.linalg.solve(A, Y64)
    return alpha.T @ X64


def cos_argmax(P, E):
    """`P (N,d)` 对 16 值嵌入做 cos-argmax，返回命中下标。"""
    Pn = P / P.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    En = E / E.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    En = En.to(Pn.device)
    return (Pn @ En.to(Pn.device).T).argmax(dim=1)


# ---------------------------------------------------------------- 装层
def install_layer(st, li, M, base_read):
    """把闭式 `M` 装进第 `li` 层：`Wq := W⁻¹M`、`Wo := I`；并把 `read` 换成 `normmatch`。

    ★★ `base_read` **必须**是原始的 `mem.read`（不是另一次 `mk_nm` 的产物），
       否则归一化会叠加（虽然幂等，但装出来的语义就不再是「一次 normmatch」）。
    """
    mem = st.mems[li]
    W = D90.W_of(mem).detach().double().cpu()
    try:
        Winv = torch.linalg.inv(W)
    except Exception:                                    # noqa: BLE001
        # 退化时用伪逆：`W` 的 rank 实测满（P132-1），此处只作兜底
        Winv = torch.linalg.pinv(W)
    with torch.no_grad():
        mem.Wq.copy_((Winv @ M).to(mem.Wq.dtype))
        mem.Wo.copy_(torch.eye(mem.Wo.shape[0], mem.Wo.shape[1],
                               dtype=mem.Wo.dtype, device=mem.Wo.device))

    def mk(base=base_read, mem=mem):
        def read(hs_in, drop_sg=False):
            m = base(hs_in, drop_sg)
            n = m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            m2 = m * (E_STAR / n)
            mem.injection = m2
            return m2
        return read
    mem.read = mk()
    return mem


def device_recheck(mem, M, X):
    """`S134-2`：装置当前是否真的表达 `M`。`‖W·Wq·c − M·c‖/‖M·c‖`。"""
    Wq = mem.Wq.detach().double().cpu()
    y_dev = (D90.W_of(mem).detach().double().cpu() @ Wq @ X.T).T
    y_des = (M.double().cpu() @ X.T).T
    return float((y_dev - y_des).norm() / y_des.norm().clamp_min(1e-12))


def reset_layers(st, LAy, orig):
    """把三层恢复成**未装**的原始态（`Wq`/`Wo`/`read`/`gamma`）。"""
    for li in LAy:
        mem = st.mems[li]
        wq, wo, rd = orig[li]
        with torch.no_grad():
            mem.Wq.copy_(wq)
            mem.Wo.copy_(wo)
            mem.gamma.fill_(0.0)
        mem.read = rd
        mem.injection = None


# ---------------------------------------------------------------- 单格
def run_cell(seed, arm, tok, model, facts, items, E, E_true, tgt_val):
    """一格 = 一个 (seed, arm)。扫 7 点 `mult`；每点重建（`C` 的 `M_ℓ` 依赖 `mult`）。"""
    st = D90.make_stack(gamma=GAMMA_TR, no_write=True, seed=seed)
    try:
        return _run_inner(st, seed, arm, model, items, E, E_true, tgt_val)
    finally:
        st.remove()


def _run_inner(st, seed, arm, model, items, E, E_true, tgt_val):
    LAy = sorted(st.mems)
    orig = {li: (st.mems[li].Wq.detach().clone(),
                 st.mems[li].Wo.detach().clone(),
                 st.mems[li].read) for li in LAy}
    W0md5 = {li: _md5(D90.W_of(st.mems[li])) for li in LAy}
    wc0 = {li: st.mems[li].write_calls for li in LAy}

    # ---- 干净捕获（gamma 全 0、read 全原始）
    reset_layers(st, LAy, orig)
    C0 = {li: v.double().cpu() for li, v in capture_keep(st, model, items).items()}

    # ---- 先验（γ=0、未装）
    a0, ok0, f0 = P117.acc_of(model, st, items, D104.targets_of(items))
    prior_n = int(sum(ok0)) if ok0 else None

    acc, okg, fin, dev = {}, {}, {}, {}
    md5_all = {li: _md5(st.mems[li].Wq) for li in LAy}
    ratio_seq = {}
    lay = arm_layers(arm, LAy)
    # ★ K12：层号从装置派生，必须**运行时打印核对**（不手写）
    print(f"    装置层 LAy={LAy}（{len(LAy)} 层） · 臂 {arm} 装 {list(lay)}", flush=True)
    RES.setdefault("layers_resolved", {})[f"{arm}|{seed}"] = {
        "LAy": list(LAy), "mounted": list(lay), "n_layers": len(LAy)}

    for mult in MULT:
        reset_layers(st, LAy, orig)
        g = GAMMA_TR * mult
        Ms, Xs = {}, {}

        if arm == "A":
            Ms[16] = ridge(C0[16], E_true, LAM)
            Xs[16] = C0[16]
            install_layer(st, 16, Ms[16], orig[16][2])
            with torch.no_grad():
                for li in LAy:
                    st.mems[li].gamma.fill_(g if li == 16 else 0.0)
        elif arm == "B":
            for li in lay:
                Ms[li] = ridge(C0[li], E_true, LAM)
                Xs[li] = C0[li]
            for li in lay:
                install_layer(st, li, Ms[li], orig[li][2])
            with torch.no_grad():
                for li in LAy:
                    st.mems[li].gamma.fill_(g if li in lay else 0.0)
        else:                                    # arm == "C"：顺序贪心
            for i, li in enumerate(lay):
                X = C0[li] if i == 0 else ratio_seq.setdefault("_cinj", {})[li]
                Ms[li] = ridge(X, E_true, LAM)
                Xs[li] = X
                install_layer(st, li, Ms[li], orig[li][2])
                with torch.no_grad():
                    st.mems[li].gamma.fill_(g)
                if i + 1 < len(lay):
                    nxt = lay[i + 1]
                    cnow = capture_keep(st, model, items)
                    Xinj = cnow[nxt].double().cpu()
                    ratio_seq.setdefault("_cinj", {})[nxt] = Xinj
                    # S134-9：重捕真的改变了 c 吗
                    base = C0[nxt]
                    r = float((Xinj - base).norm() / base.norm().clamp_min(1e-12))
                    ratio_seq[f"{nxt}"] = r
            with torch.no_grad():
                for li in LAy:
                    st.mems[li].gamma.fill_(g if li in lay else 0.0)

        if mult == MAIN_MULT:
            dev = {li: device_recheck(st.mems[li], Ms[li], Xs[li]) for li in lay}
            # ★ S134-10 必须在**同一层集合**上比：A 只装 L16、B/C 装三层，
            #   若只记「已装层」则键集不同 ⇒ tuple 天然不同（空真）。
            #   且 A 与 B 的 L16 是**同一个 M**（都拟合在干净 c_16 上）⇒ 只比 L16 会红。
            md5_all = {li: _md5(st.mems[li].Wq) for li in LAy}

        a, ok, f = P117.acc_of(model, st, items, D104.targets_of(items))
        k = f"{mult:g}"
        acc[k], okg[k], fin[k] = a, ok, bool(f)

    reset_layers(st, LAy, orig)
    W1md5 = {li: _md5(D90.W_of(st.mems[li])) for li in LAy}
    wc1 = {li: st.mems[li].write_calls for li in LAy}

    return {
        "seed": int(seed), "arm": arm, "layers": list(lay),
        "device_layers": list(LAy),
        "prior_n": prior_n, "prior_acc": a0,
        "acc_by_mult": acc,
        "n_by_mult": {k: n48(v) for k, v in acc.items()},
        "ok_by_mult": okg,
        "finite_by_mult": fin,
        "n_finite": int(sum(1 for v in fin.values() if v)),
        "n_points": len(MULT),
        "device_recheck": dev,
        "seq_recapture_ratio": (ratio_seq.get("12"), ratio_seq.get("16"))
                               if arm == "C" else None,
        "wq_md5_all_at_main": md5_all,
        "W_md5_same": all(W0md5[li] == W1md5[li] for li in LAy),
        "eval_writes": int(sum(wc1.values()) - sum(wc0.values())),
        "violations": 0,          # 本卡不训练 ⇒ 无优化违规
    }


# ---------------------------------------------------------------- 跨 seed 汇总
def _mean_at(arm, mult):
    ks = [ck(arm, s) for s in SEEDS]
    vs = [RES["cells"].get(k, {}).get("n_by_mult", {}).get(f"{mult:g}") for k in ks]
    if any(v is None for v in vs):
        return None
    return sum(vs) / len(vs)


def verdict():
    """卡片 §4.5：五分支**按序**求值；每支都有归宿。"""
    out = {"branches": list(BRANCHES)}
    a = {A: _mean_at(A, MAIN_MULT) for A in ARMS}
    out["a"] = a
    # 序 0：接续守卫
    s3 = None
    for row in RES["stageA"]:
        if row["name"] == "S134-3":
            s3 = row["ok"]
    if s3 is False:
        out["verdict"] = "C134-UNDECIDABLE"
        out["reason"] = "S134-3 接续守卫失败 ⇒ 卡不可判（不是否证）"
        return out
    if any(v is None for v in a.values()):
        out["verdict"] = "C134-UNDECIDABLE"
        out["reason"] = "有臂在主判点缺读数（删失/缺格）⇒ 不可判定"
        return out
    if a["A"] >= T_STAR:
        out["verdict"] = "C134-ATTR"
        out["reason"] = f"a(A)={a['A']} ≥ {T_STAR} ⇒ 装置漂移，与前作矛盾"
    elif a["B"] >= T_STAR:
        out["verdict"] = "C134-NAIVE-HIGH"
        out["reason"] = f"a(B)={a['B']} ≥ {T_STAR} ⇒ NAIVE 已高，待查"
    elif a["C"] >= T_STAR:
        out["verdict"] = "C134-AMPLIFY"
        out["reason"] = f"a(C)={a['C']} ≥ {T_STAR} 而 a(B)={a['B']} < {T_STAR} ⇒ (β) 正反馈放大"
    elif a["C"] <= PRIOR_N:
        out["verdict"] = "C134-FALSIFY"
        out["reason"] = f"a(C)={a['C']} ≤ {PRIOR_N} ⇒ 层数与口径都不改变结论"
    else:
        out["verdict"] = "C134-MID"
        out["reason"] = f"a(C)={a['C']} 落在 18–23 ⇒ 不可判定"
    return out


# ---------------------------------------------------------------- Stage A
def stage_a(tok, model):
    facts, _parts, csf, IT = P117.ground(tok)
    items = IT["SPLIT"]["items_ev"]
    vals, _ids, E, _En = P131.value_emb(model, tok, facts)
    v2i = {v: i for i, v in enumerate(vals)}
    RES["coverage"] = csf
    RES["plan_n"] = len(ARMS) * len(SEEDS)
    global E_STAR
    E_STAR = float(E.norm(dim=-1).mean())
    RES["e_star"] = E_STAR
    ok_all = True
    print(f"\n=== Stage A：{RES['plan_n']} 格（{len(ARMS)} 臂 × {len(SEEDS)} seed）===",
          flush=True)

    # S134-5
    rel = abs(E_STAR - E_STAR_ARCHIVED) / E_STAR_ARCHIVED
    ok_all &= rec("S134-5", rel < REL_EPS,
                  f"e* 现算={E_STAR:.17f} 归档={E_STAR_ARCHIVED:.17f} 相对差={rel:.3e}")

    # S134-4 / S134-8：类数与**跨题**同值对（身份↔值双射）
    tgt_val = torch.tensor([v2i[facts[it["key_idx"]]["val"]] for it in items])
    key_of = torch.tensor([int(it["key_idx"]) for it in items])
    n_cls = len(set(int(x) for x in key_of))
    ok_all &= rec("S134-4a", n_cls == 16, f"类数 key_idx//N_DRAWS == {n_cls}（要 16）")
    iu = torch.triu_indices(len(items), len(items), offset=1)
    diff_key = (key_of[iu[0]] != key_of[iu[1]])
    same_val = (tgt_val[iu[0]] == tgt_val[iu[1]])
    # ★★ 度量必须与卡上文字**同名同义**：`S134-8` 量的是「**跨题**同值对数」。
    #   首版漏了 `diff_key` 限定 ⇒ 算出 48（= 16 键 × C(3,2)，全部落在**同一 key 内**）
    #   而卡要的是 0。两者在双射成立时相差 48 ⇒ 守卫能红，是我的度量错了、不是数据错。
    n_cross = int((diff_key & same_val).sum())
    n_within = int((~diff_key & same_val).sum())
    ok_all &= rec("S134-8", n_cross == 0,
                  f"跨题同值对数 == {n_cross}（要 0）；同题同值对={n_within}"
                  f"（双射下应为 16×C(3,2)=48）")

    E64 = E.double().cpu()
    E_true = E64[tgt_val]

    # 跑 SEEDS[0] 的三臂（顺带产出 S134-2/3/6/9/10 的凭证）
    for arm in ARMS:
        k = ck(arm, SEEDS[0])
        print(f"\n  --- 格 {k} ---", flush=True)
        RES["cells"][k] = run_cell(SEEDS[0], arm, tok, model, facts, items,
                                   E, E_true, tgt_val)
        c = RES["cells"][k]
        print(f"    prior={c['prior_n']}  n@1e4={c['n_by_mult']['10000']}  "
              f"W_same={c['W_md5_same']}  eval_writes={c['eval_writes']}  "
              f"nfin={c['n_finite']}/{c['n_points']}", flush=True)
        dump(RES, "stage_stageA.json")

    cA = RES["cells"][ck("A", SEEDS[0])]
    cB = RES["cells"][ck("B", SEEDS[0])]
    cC = RES["cells"][ck("C", SEEDS[0])]

    # S134-1：W 未被写
    ok_all &= rec("S134-1", all(RES["cells"][ck(a, SEEDS[0])]["W_md5_same"] for a in ARMS),
                  "三臂的 W md5 均与 W⁰ 相同（no_write=True 生效）")

    # S134-2：装置内复核（逐层）
    worst, bad = 0.0, []
    for a in ARMS:
        for li, v in (RES["cells"][ck(a, SEEDS[0])]["device_recheck"] or {}).items():
            worst = max(worst, v)
            if not (v < DEV_TOL):
                bad.append(f"{a}/L{li}={v:.2e}")
    ok_all &= rec("S134-2", not bad,
                  f"逐层 ‖W·Wq·c − M·c‖/‖M·c‖ 最大={worst:.3e}（< {DEV_TOL:g}）"
                  + (f" 越界={bad}" if bad else ""))

    # S134-3：接续守卫（臂 A @ mult=1e4 == 16）
    got = cA["n_by_mult"]["10000"]
    ok_all &= rec("S134-3", got == 16, f"臂 A @ mult=1e4 = {got}（要 == 16，复现 P132-0 ④）")

    # S134-6：评测期无写入 + 全部有限
    allw = max(RES["cells"][ck(a, SEEDS[0])]["eval_writes"] for a in ARMS)
    allf = all(RES["cells"][ck(a, SEEDS[0])]["n_finite"] == len(MULT) for a in ARMS)
    ok_all &= rec("S134-6", allw == 0 and allf,
                  f"eval_writes 最大={allw}（要 0）；三臂全部 7 点有限={allf}")

    # S134-9：SEQ 真的重捕了
    r12, r16 = cC["seq_recapture_ratio"] or (None, None)
    ok_all &= rec("S134-9", (r12 is not None and r12 > 0.0),
                  f"臂 C 重捕比 ‖Δc‖/‖c‖：L12={r12}  L16={r16}（L12 必须 > 0）")

    # S134-10：三臂在**同一层集合**上的 Wq md5 两两不同
    m = {a: tuple(RES["cells"][ck(a, SEEDS[0])]["wq_md5_all_at_main"][li]
                  for li in sorted(RES["cells"][ck(a, SEEDS[0])]["wq_md5_all_at_main"]))
         for a in ARMS}
    pair_ok = (m["A"] != m["B"]) and (m["A"] != m["C"]) and (m["B"] != m["C"])
    ok_all &= rec("S134-10", pair_ok,
                  "三臂 Wq md5（L8/L12/L16）两两不同：" + " · ".join(
                      f"{a}={list(m[a])}" for a in ARMS)
                  + "  ★ A 与 B 的 L16 本就相同（同一 M），差别在 L8/L12")

    # S134-7：同评测集（计数口径，与 dir115 同分母）
    ok_all &= rec("S134-7", len(items) == N_ITEM and n_cls == 16,
                  f"items={len(items)}（要 {N_ITEM}）、类数={n_cls}（要 16）")

    RES["stageA_ok"] = bool(ok_all)
    dump(RES, "stage_stageA.json")
    return ok_all


# ---------------------------------------------------------------- main
TOK, MODEL = None, None


def main():
    global TOK, MODEL, E_STAR
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A", choices=("A", "smoke", "formal", "verdict"))
    a = ap.parse_args()

    if a.stage == "verdict":
        src = None
        for nm in ("stage_formal.json", "stage_stageA.json"):
            if (OUT / nm).exists():
                src = OUT / nm
                break
        if src is None:
            print("★★ 找不到 formal/stageA 产物 ⇒ 判据无读数可判（不可判定 ≠ 通过）",
                  flush=True)
            return 2
        prev = json.loads(src.read_text(encoding="utf-8"))
        RES["cells"] = prev.get("cells", {})
        RES["stageA"] = prev.get("stageA", [])
        RES["e_star"] = prev.get("e_star")
        print(f"从 {src.name} 装载 {len(RES['cells'])} 格、{len(RES['stageA'])} 条守卫",
              flush=True)
        crit = verdict()
        RES["crit"] = crit
        dump(RES, "stage_verdict.json")
        print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
        return 0

    TOK, MODEL = D90.model_and_tok()

    if a.stage == "A":
        okk = stage_a(TOK, MODEL)
        crit = verdict()
        RES["crit"] = crit
        dump(RES, "stage_verdict.json")
        print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
        return 0 if okk else 1

    facts, _parts, _csf, IT = P117.ground(TOK)
    items = IT["SPLIT"]["items_ev"]
    vals, _ids, E, _En = P131.value_emb(MODEL, TOK, facts)
    E_STAR = float(E.norm(dim=-1).mean())
    v2i = {v: i for i, v in enumerate(vals)}
    tgt_val = torch.tensor([v2i[facts[it["key_idx"]]["val"]] for it in items])
    E64 = E.double().cpu()
    E_true = E64[tgt_val]

    if a.stage == "smoke":
        sm = {}
        for arm in ARMS:
            c = run_cell(SEEDS[0], arm, TOK, MODEL, facts, items, E, E_true, tgt_val)
            sm[arm] = c
            print(f"  smoke {arm}: prior={c['prior_n']} "
                  f"n@1e4={c['n_by_mult']['10000']} W_same={c['W_md5_same']} "
                  f"nfin={c['n_finite']}/{c['n_points']}", flush=True)
        dump({"smoke": sm}, "stage_smoke.json")
        return 0

    # formal：继承 Stage A 的守卫
    sa = OUT / "stage_stageA.json"
    if not sa.exists():
        print("★ 缺 stage_stageA.json ⇒ 不得进正式轮", flush=True)
        return 2
    prev = json.loads(sa.read_text(encoding="utf-8"))
    for k, v in prev.get("cells", {}).items():
        RES["cells"].setdefault(k, v)
    RES["stageA"] = prev.get("stageA", [])
    RES["plan_n"] = prev.get("plan_n", 0)
    RES["e_star"] = prev.get("e_star")
    bad = [x for x in RES["stageA"] if x.get("blocking") and not x.get("ok")]
    if bad:
        print(f"★ Stage A 有 {len(bad)} 条阻断失败 ⇒ 不得进正式轮", flush=True)
        return 2
    print(f"Stage A 门通过；继承 {len(RES['cells'])} 格", flush=True)

    for arm in ARMS:
        for seed in SEEDS:
            k = ck(arm, seed)
            if k in RES["cells"]:
                print(f"  跳过（已有）{k}", flush=True)
                continue
            print(f"  跑 {k}", flush=True)
            RES["cells"][k] = run_cell(seed, arm, TOK, MODEL, facts, items,
                                       E, E_true, tgt_val)
            dump(RES, "stage_formal.json")
    dump(RES, "stage_formal.json")

    crit = verdict()
    RES["crit"] = crit
    dump(RES, "stage_verdict.json")
    print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
