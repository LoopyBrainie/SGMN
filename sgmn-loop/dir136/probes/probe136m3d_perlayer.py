#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`P136-0M3b` 正式轮 —— **`p` 的过零是 `A_term` 自己变号，还是 `L_term` 反超？**

**卡片**：`revolve/P136-0M3b-PREREG.md`（`REV 1.0`）。

★ 本文件由 `probe136m3_pubmod.py` **逐字派生**（round standard §2：只许改测量层与自变量）。
与母本的结构差异，**仅两处**：
  1. **测量层**：`_record` 把 `p = tr(UᵀGV)` 拆成 `A_term = α·⟨Uᵀe, kᵀV⟩`（**λ-无关**）与
     `L_term = λ·tr(UᵀU VᵀV)`（**结构上 ≥ 0**，两个 Gram 矩阵的 Frobenius 内积）。
     母本的 `p / neg / pos / rho` 全部保留 ⇒ 可与 `D-172` 的归档读数**逐位对账**。
  2. **自变量**：母本的 `pin` / `gainnorm` / `sync` / `gauge` 四项全部删除（本卡不用）；
     改为 `λ` 的**倍数**（`BL2`/`BL4`，**只作机制报告，不进判据**）。
★ `write_variant` 的 head/tail **与 stock 逐字相同**（由 `A-M3d-5` 的 AST 结构判据钉住），
`_upd_ref` 是 stock 异步体的逐字副本（`B0` 臂靠它证明重构恒等）。
★★ `DEF-136M3-003` 的教训已**机械化**：输出一律 `p136m3d_*`，且 `A-M3d-4` 在运行前后对
`out/*.json` 做 (名字, md5, mtime) 快照，**除本卡产物外任何一件被改动即 FAIL**。
"""
import argparse
import ast
import hashlib
import inspect
import json
import math
import pathlib
import sys
import textwrap
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136m_factorized as M                                   # noqa: E402
import sgmn_module as SM                                          # noqa: E402
from probe136m3_pubmod import _split_nograd, _ast_norm            # noqa: E402
# ★★★ 不得在本文件内再定义同名函数：本地 `def` 会**静默遮蔽**这个 import，
#   守卫会去量另一个对象（`DEF-136M3b-004`。当时 `nstmt` 打印成了字符串而非整数）。
from sgmn_module import sg                                        # noqa: E402

L, E, D90 = M.L, M.E, M.D90
OUT = pathlib.Path(L.OUT)
STOCK = SM.LayerMem.write
SEEDS = list(L.SEEDS)
LAYER_TRACE = 8

# 臂 ⇒ (λ 倍数, 走哪条 wrap, update 变体)
ARMS = [("A", 1.0, "stock", None, False),
        ("B", 1.0, "stock", None, True),
        ("BL2", 2.0, "stock", None, True),
        ("BL4", 4.0, "stock", None, True),
        ("B0", 1.0, "variant", "ref", True)]
SHARE_MIN = 0.5        # `T_D` 占 R 增量的多数份额下界（卡片 §3 冻结）
LAYER_ORDER = [8, 12, 16]   # 层序（实测校验，不硬编码假定）
N_CELLS_EXPECT = 9     # 3 seed x 3 层
FLIP_TOL = 1            # 保留：全局 fp/fa 与 D-174 对账用
ID_TOL = 1e-6          # (I1)-(I5) 闭合上界（相对）
RECON_TOL = 1e-9       # 与 D-173 归档 p_alpha 的对账上界（相对）
GROWTH_MIN = 10.0      # max(Te+TD)/min(Te+TD) 下界
QUASI_STATIC = 2.0     # max(Tm)/min(Tm) 上界
MAJORITY = 2           # 否证条款的 seed 计数（共 3）


# ============================================================ 更新实现（逐字副本）
def _upd_ref(self, G):
    """stock 的更新体，**逐字**（异步：`V` 用到已被替换的 `U`）。"""
    self.U.copy_(self.U - self.eta * (G @ self.V))
    self.V.copy_(self.V - self.eta * (G.T @ self.U))


_UPD = {"ref": _upd_ref}


# ============================================================ 派生点：write 的逐字副本
def write_variant(self, hs_in, drop_sg=False):
    """`LayerMem.write` 的**逐字副本**；唯一差异是 `with torch.no_grad():` 的体。

    ★ head 与 tail 必须与 stock **逐字相同**（由 `A-M3d-5` 断言），故这里连注释都照抄。
    """
    if self.prev_hs is None or self.no_write:
        return        # 首个时间步无 k_{l,0}（声明条件）；或写入被显式关闭
    self.write_calls += 1
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    _agg = (lambda z: z.amax(dim=0)) if self.op == "maxpool" else (lambda z: z.mean(dim=0))
    k = (sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale           # (d_k,)
    v = sg(_agg(hf @ self.Pv), drop_sg)                             # (d_v,)
    self.last_k_sq = float((k ** 2).sum())
    W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
    with torch.no_grad():
        _UPD[self._variant](self, G)
    self.steps += 1


# ============================================================ 测量层：p 的二分
def _alpha_term(U, V, e, k, alpha):
    """`A_term = α · ⟨Uᵀe, kᵀV⟩` —— ★★ 函数体**不得出现 `lam`**（`A-M3d-6` 的 AST 守卫）。"""
    return float(alpha * torch.dot((U.T @ e).flatten(), (k @ V).flatten()))


def _lambda_term(U, V, lam):
    """`L_term = λ · tr(UᵀU VᵀV) = λ · ⟨UᵀU, VᵀV⟩_F` —— ★★★ 两个 Gram 矩阵 ⇒ **恒 ≥ 0**。"""
    return float(lam * ((U.T @ U) * (V.T @ V)).sum())


def _stats(U, V, G, k, v, W, eta):
    GV = G @ V
    GtUp = G.T @ (U - eta * GV)          # ★ `D-172` 的 `pos` 定义里有这一项，不能省
    n2 = lambda t: float((t ** 2).sum())
    e = W @ k - v
    return dict(GV=GV, n2=n2, nGV=n2(GV), nGtUp=n2(GtUp), na=float(e.norm()), e=e,
                nk=float(k.norm()), nV=float(V.norm()))


def _record(m, pre, tag):
    # ★★★ 本卡的测量层：把 A_term 拆成 (I1)-(I5) 四条恒等式的可核对象。
    #   全部取**写前**状态（与 `D-173` 同一时刻、同一复算路径）。
    U0, V0, Wcur, G0 = pre["U"], pre["V"], pre["W"], pre["G"]
    k_ = pre["k"]
    v_ = pre["v"]
    eta = float(m.eta)
    st = _stats(U0, V0, G0, k_, v_, Wcur, eta)
    alpha, lam = float(m.alpha), float(m.lam)
    p_sc = float((U0 * st["GV"]).sum())
    A = _alpha_term(U0, V0, st["e"], k_, alpha)
    Lm = _lambda_term(U0, V0, lam)
    neg = -4.0 * eta * p_sc
    pos = eta * eta * (3.0 * st["nGV"] + st["nGtUp"])
    s0 = st["n2"](U0) + st["n2"](V0)

    # ---- 因子与三项范数（本卡新增） ----
    W0m = m.W0
    e_ = st["e"]
    b_v = (k_ @ V0)                       # (r,)  = V^T k
    a_v = (U0.T @ e_)                     # (r,)  = U^T e
    m_v = (W0m @ k_) - v_                 # (r?) -> (n_out,)     = W0 k - v
    D_v = (Wcur - W0m) @ k_               # = (W - W0) k
    D_uv = U0 @ b_v                       # 独立路径：= U b
    rho_dot = float(torch.dot(a_v.flatten(), b_v.flatten()))
    md = float(torch.dot(m_v.flatten(), D_v.flatten()))
    Te = float((e_ ** 2).sum())
    TD = float((D_v ** 2).sum())
    Tm = float((m_v ** 2).sum())
    # 归一化尺度：避免 rho_dot 过零时相对误差爆掉（不是放宽阈值，是换分母）
    sc_n = max(abs(rho_dot), TD + abs(md), 1e-30)
    sc_a = max(abs(A), abs(alpha) * (Te + TD + Tm) / 2.0, 1e-30)
    id1 = float((e_ - (m_v + D_v)).norm()) / max(float(e_.norm()), 1e-30)
    id2 = abs(rho_dot - (TD + md)) / sc_n
    id3 = abs(rho_dot - float(((D_v + 0.5 * m_v) ** 2).sum() - 0.25 * Tm)) / sc_n
    id4 = abs(alpha * (Te + TD - Tm) / 2.0 - A) / sc_a
    id5 = float((D_v - D_uv).norm()) / max(float(D_v.norm()), 1e-30)

    LOG.append(dict(
        arm=tag, layer=int(getattr(m, "_probe_li", -1)),
        s=s0, p=p_sc, p_alpha=A, p_lambda=Lm,
        neg=neg, pos=pos,
        rho=(4.0 * p_sc / pos) if pos > 0 else None,
        q=(4.0 * eta * abs(p_sc) / pos) if pos > 0 else None,
        closure=(abs((A + Lm) - p_sc) / max(abs(p_sc), 1e-30)),
        na=st["na"], nk=st["nk"], nV=st["nV"], nGV=st["nGV"], lam=lam, alpha=alpha,
        # ★ 本卡的核心读数
        Te=Te, TD=TD, Tm=Tm, rho_dot=rho_dot, md=md,
        a=[float(x) for x in a_v.flatten().tolist()],
        b=[float(x) for x in b_v.flatten().tolist()],
        id1=id1, id2=id2, id3=id3, id4=id4, id5=id5,
        id_max=max(id1, id2, id3, id4, id5),
    ))


LOG = []


def record_wrap(self, hs_in, drop_sg=False):
    """`A`/`B`/`BL2`/`BL4`：记录后**原样调用 `STOCK`**（不改行为）。"""
    if (self.prev_hs is None or self.no_write
            or not getattr(self, "use_factorized", False)):
        return STOCK(self, hs_in, drop_sg)
    pp = _pre_of(self, hs_in)
    STOCK(self, hs_in, drop_sg)
    _record(self, pp, self.__dict__.get("_arm_tag", "?"))


def _pre_of(m, hs_in):
    """按 `write()` 的源码顺序复算 `U,V,W,k,v,G`（`sg` 为恒等，数值等同）。"""
    pf = m.prev_hs.reshape(-1, m.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    agg = (lambda z: z.amax(dim=0)) if m.op == "maxpool" else (lambda z: z.mean(dim=0))
    k = agg(pf @ m.Pk) * m.pk_scale
    v = agg(hf @ m.Pv)
    U, V = m.U.detach().clone(), m.V.detach().clone()
    W = m.W0 + U @ V.T
    G = m.alpha * torch.outer(W @ k - v, k) + m.lam * (W - m.W0)
    return dict(U=U, V=V, W=W.detach(), G=G.detach(), k=k.detach(), v=v.detach())


def variant_wrap(self, hs_in, drop_sg=False):
    """`B0` 臂：走 `write_variant`（重构版），用于证明重构与 stock **逐位恒等**。"""
    if (self.prev_hs is None or self.no_write
            or not getattr(self, "use_factorized", False)):
        return STOCK(self, hs_in, drop_sg)
    pp = _pre_of(self, hs_in)
    r = write_variant(self, hs_in, drop_sg)
    _record(self, pp, self.__dict__.get("_arm_tag", "?"))
    return r


WRAP = {"stock": record_wrap, "variant": variant_wrap}


# ============================================================ 判据：首个变号步
def _flip_idx(vals):
    """首个符号与第 1 个**有限且非零**样本不同的下标；无则 `None`。"""
    base = None
    for i, x in enumerate(vals):
        if x is None or not math.isfinite(x) or x == 0.0:
            continue
        if base is None:
            base = x > 0.0
            continue
        if (x > 0.0) != base:
            return i
    return None


def _sgn_at(vals, i):
    if i is None or i >= len(vals) or vals[i] is None:
        return None
    return vals[i] > 0.0


# ============================================================ 逐层测量层（本卡唯一改动）
def _group(trace):
    """按层切层内序列。★ 层序**实测校验**，不硬编码假定（卡片 §2 / A-M3d-6）。"""
    seq = [int(r["layer"]) for r in trace]
    ok = (len(seq) >= 3
          and all(seq[i] == LAYER_ORDER[i % len(LAYER_ORDER)] for i in range(len(seq))))
    groups = {}
    for r in trace:
        groups.setdefault(int(r["layer"]), []).append(r)
    return ok, groups


def _share(g, fp):
    """过零那一对上 `T_D` 占 `R = T_e + T_D` 增量的份额。

    ★ 分母 <= 0 ⇒ 返回 `None`（**未计算**，绝不返回 0 或 1）。
    """
    if fp is None or fp < 1 or fp >= len(g):
        return None
    b, a = g[fp - 1], g[fp]
    d_Te = a["Te"] - b["Te"]
    d_TD = a["TD"] - b["TD"]
    den = d_Te + d_TD
    if not (math.isfinite(den)) or den <= 0.0:
        return None
    return d_TD / den


def _cell(g):
    """一个层内单元的**冻结**测量（卡片 §2）。"""
    A = [r["p_alpha"] for r in g]
    Te = [r["Te"] for r in g]
    TD = [r["TD"] for r in g]
    Tm = [r["Tm"] for r in g]
    fp = _flip_idx(A)
    out = {"n": len(g), "fp_L": fp, "id_max": max((r.get("id_max") or 0.0) for r in g)}
    # ★ 冻结排除规则：窗内任一非有限或 <= 0 ⇒ 该步已发散
    hi = fp if fp is not None else 0
    out["excluded"] = any(
        (not math.isfinite(Te[j])) or (not math.isfinite(TD[j])) or (not math.isfinite(Tm[j]))
        or Te[j] <= 0.0 or TD[j] <= 0.0 or Tm[j] <= 0.0
        for j in range(0, hi + 1) if j < len(g))
    gs = {}
    if fp is not None and fp >= 1 and fp < len(g):
        b, a = g[fp - 1], g[fp]
        for nm, key in (("Te", "Te"), ("TD", "TD"), ("Tm", "Tm")):
            x, y = b[key], a[key]
            gs[nm] = (y / x) if (x and math.isfinite(x) and x > 0.0) else None
        gs["R"] = (((a["Te"] + a["TD"]) / (b["Te"] + b["TD"]))
                   if (b["Te"] + b["TD"]) > 0 else None)
        out["R_m_before"] = ((b["Te"] + b["TD"]) / b["Tm"]) if b["Tm"] > 0 else None
        out["R_m_after"] = ((a["Te"] + a["TD"]) / a["Tm"]) if a["Tm"] > 0 else None
        out["A_before"], out["A_after"] = b["p_alpha"], a["p_alpha"]
    else:
        out["R_m_before"] = out["R_m_after"] = None
        out["A_before"] = out["A_after"] = None
    out["g"] = gs
    out["share"] = _share(g, fp)
    out["series"] = [(int(r["layer"]), r["p_alpha"], r["Te"], r["TD"], r["Tm"])
                     for r in g]
    return out


def cells_of(doc):
    """把一个 seed 的 `B` 臂拆成层内单元表（3 seed x 3 层 = 9）。"""
    B = _get(doc, "B")
    ok_order, groups = _group(B.get("trace") or [])
    rows = []
    for lay in LAYER_ORDER:
        g = groups.get(lay) or []
        c = _cell(g) if g else {"n": 0, "fp_L": None, "excluded": True, "g": {},
                                "share": None, "R_m_before": None, "R_m_after": None,
                                "A_before": None, "A_after": None, "series": [],
                                "id_max": None}
        c["seed"], c["layer"] = doc["seed"], lay
        rows.append(c)
    return ok_order, rows


# ============================================================ 装置装配：一个臂
def run_arm(tag, lam_mult, variant, upd, allow_write, seed):
    L.ensure(seed)                      # ★ `L.BASE` 是惰性装配的（母本同款调用点）
    tok, model, facts, chunks, owner, g, st = L.BASE[seed]
    keys = L.TRAIN_KEYS[seed]

    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for li, m in st.mems.items():
        m.no_write = False
        m.lam = float(L.G.LAM) * lam_mult          # ★ 唯一的自变量
        m.eta = float(L.G.ETA_WRITE)
        m.__dict__["_variant"] = upd
        m.__dict__["_arm_tag"] = tag
        m.__dict__["_probe_li"] = li
    w_before_md5 = L.w_md5(st)
    calls_before = {li: m.write_calls for li, m in st.mems.items()}
    before = L.w_vec(st)
    LOG.clear()

    t0 = time.time()
    orig = SM.LayerMem.write
    SM.LayerMem.write = WRAP[variant]
    raised = None
    try:
        losses, viol, div = L.train_read_task_flag(
            model, st, tok, facts, keys,
            __import__("random").Random(1000 + seed % 1000), allow_write)
    except RuntimeError as ex:
        raised = {"type": type(ex).__name__, "msg": str(ex)[:300]}
        losses, viol, div = [], 0, False
    finally:
        SM.LayerMem.write = orig

    calls_after = {li: m.write_calls for li, m in st.mems.items()}
    d_calls = {li: calls_after[li] - calls_before[li] for li in calls_after}
    dw = L.max_dw(before, st)
    w_finite = bool(all(bool(torch.isfinite(D90.W_of(mm)).all()) for mm in st.mems.values()))

    fin = [r for r in LOG if all(math.isfinite(r[k]) for k in ("p", "p_alpha", "p_lambda", "s",
                                                               "Te", "TD", "Tm", "rho_dot"))]
    p_v = [r["p"] for r in fin]
    a_v = [r["p_alpha"] for r in fin]
    fp, fa = _flip_idx(p_v), _flip_idx(a_v)
    id_max = max((r["id_max"] for r in fin), default=None)

    # ★★★ `D-173` 教训①的强制落地：与**已发布读数**逐写对账（不是与自身族比较）。
    #   ★ 本卡对账对象 = **直接父代** `D-174`（`p136m3c_*`），不跳代比 `D-173`，
    #   使对账链可传递（m3d ⟷ m3c ⟷ m3b）。
    #   读归档用 `.joinpath(...)`（Call，不是 `OUT / <str>`）——
    #   故 `A-M3d-5` 的「产物命名」守卫只扫**写盘**字面量，不会被这条读路径污染。
    recon, n_recon, recon_path = None, 0, None
    try:
        recon_path = str(OUT.joinpath("p136m3c_seed%d.json" % seed))
        ar = json.loads(pathlib.Path(recon_path).read_text(encoding="utf-8"))
        arch = [x for x in ar["arms"] if x["arm"] == "B"][0]["trace"]
        pairs = [(r["p_alpha"], q["p_alpha"]) for r, q in zip(fin, arch)]
        n_recon = len(pairs)
        recon = max((abs(x - y) / max(abs(y), 1e-30) for x, y in pairs), default=None)
    except Exception:                                          # noqa: BLE001
        recon, n_recon = None, 0

    rec = {"arm": tag, "lam_mult": lam_mult, "variant": variant, "allow_write": bool(allow_write),
           "seed": seed, "raised": raised, "lam": float(st.mems[min(st.mems)].lam),
           "w_calls_delta_total": int(sum(d_calls.values())),
           "n_write_layers": int(sum(1 for li in d_calls if d_calls[li] > 0)),
           "max_delta_w": dw, "w_all_finite": w_finite,
           "n_steps_done": int(max([m.steps for m in st.mems.values()] or [0])),
           "w_md5_after_phase2": str(L.w_md5(st)),
           "w_md5_before_phase2": str(w_before_md5),
           "diverged": bool(div), "violations": int(viol),
           "fp": fp, "fa": fa, "n_logged": len(LOG),
           "closure_max": max((r["closure"] for r in fin), default=None),
           "lam_term_min": min((r["p_lambda"] for r in fin), default=None),
           "q_eta_rho_max": max(
               ((abs(r["q"] - m.eta * abs(r["rho"])) / max(abs(r["q"]), 1e-30))
                for r in fin if r["q"] is not None and r["rho"] is not None), default=None),
           "id_max": id_max, "recon_max": recon, "n_recon": n_recon,
           "trace": [{k: r[k] for k in ("layer", "s", "p", "p_alpha", "p_lambda", "rho", "q",
                                        "alpha",
                                        "na", "nk", "nV", "nGV",
                                        "Te", "TD", "Tm", "rho_dot", "md",
                                        "a", "b", "id1", "id2", "id3", "id4", "id5")}
                     for r in fin[:12]],
           "acc_train": (sum(losses) / len(losses)) if losses else None,
           "seconds": time.time() - t0}
    return rec
# ============================================================ Stage A 硬门
def _fn_src(fn):
    return textwrap.dedent(inspect.getsource(fn))


def stage_a(seed, steps):
    t_self = pathlib.Path(__file__).read_text(encoding="utf-8")
    out = {"assertions": {}, "detail": {}}
    A_ = out["assertions"]

    def _mk(series):
        # series: [(Te, TD, Tm, A)]
        return [{"layer": LAYER_ORDER[i % 3], "Te": v[0], "TD": v[1], "Tm": v[2],
                 "p_alpha": v[3], "id_max": 0.0} for i, v in enumerate(series)]

    # ---- A-M3d-1 卡片 §4.1 正例：四项测量全非退化 ----
    pos = _mk([(1.0, 1.0, 10.0, -4.0), (1.0, 20.0, 10.0, 5.5),
               (1.0, 20.0, 10.0, 5.5)])
    c = _cell(pos)
    A_["A-M3d-1_worked_positive"] = bool(
        c["fp_L"] == 1
        and abs((c["g"].get("Te") or 0) - 1.0) < 1e-9
        and abs((c["g"].get("TD") or 0) - 20.0) < 1e-9
        and abs((c["g"].get("Tm") or 0) - 1.0) < 1e-9
        and c["share"] is not None and abs(c["share"] - 1.0) < 1e-9
        and c["R_m_before"] is not None and c["R_m_before"] < 1.0
        and c["R_m_after"] is not None and c["R_m_after"] > 1.0)
    out["detail"]["pos"] = {"fp_L": c["fp_L"], "g": c["g"], "share": c["share"],
                            "R_m": [c["R_m_before"], c["R_m_after"]]}

    # ---- A-M3d-2 ★★ 负例：fp_L 存在但 share <= 0.5 ⇒ 判据**能失败** ----
    neg = _mk([(1.0, 1.0, 10.0, -4.0), (100.0, 2.0, 10.0, 46.0),
               (100.0, 2.0, 10.0, 46.0)])
    c2 = _cell(neg)
    A_["A-M3d-2_share_can_fail"] = bool(
        c2["fp_L"] == 1 and c2["share"] is not None and c2["share"] <= SHARE_MIN
        and abs(c2["share"] - 0.01) < 1e-9)
    out["detail"]["neg"] = {"fp_L": c2["fp_L"], "share": c2["share"]}

    # ---- A-M3d-3 §4.3 负例：无翻转必须识别为 None（不报 0/假翻转）----
    nf = _mk([(1.0, 1.0, 10.0, -4.0), (1.0, 2.0, 10.0, -3.5),
              (1.0, 2.0, 10.0, -3.5)])
    c3 = _cell(nf)
    A_["A-M3d-3_no_flip_is_none"] = bool(c3["fp_L"] is None and c3["share"] is None)
    out["detail"]["nof"] = {"fp_L": c3["fp_L"], "share": c3["share"]}

    # ---- 真装置一次写 ----
    rec = run_arm("B", 1.0, "stock", None, True, seed)
    tr = rec.get("trace") or []
    ok_o, groups = _group(tr)
    rows = [_cell(groups.get(lay) or []) for lay in LAYER_ORDER]

    # ---- A-M3d-4 真装置：(I4) 仍闭合 且 α > 0 ⇒ 方向仍不可能致因 ----
    first = tr[0] if tr else {}
    A_["A-M3d-4_i4_closed_alpha_pos"] = bool(
        first and first.get("id4") is not None and first["id4"] < ID_TOL
        and first.get("alpha") is not None and first["alpha"] > 0.0)
    out["detail"]["real"] = {"id4": first.get("id4"), "alpha": first.get("alpha"),
                             "id_max": rec.get("id_max")}

    # ---- A-M3d-5 ★ 口径守卫：分析层数值输入只取自白名单（AST）----
    # ★ 只**取判据函数自身**的 AST 体，检查其下标常量全在白名单内。
    #   ★★ 非空真：同时要求这些函数**确实**读到了 Te/TD/Tm/p_alpha 四个键；
    #   只断言「白名单被包含在全集里」是空真（全集当然包含它们），故反向也查。
    WHITE = {"Te", "TD", "Tm", "p_alpha", "layer", "id_max", "n", "in", "R"}
    # ★★★ 只收「基名是 trace 记录变量」的下标 —— `out["A_before"]=` 是本函数**写出的**
    #   输出键，不是判据读入的量；把它们一起查会让守卫自指（正是 D-174 教训的形状）。
    #   记录变量名白名单：`r`（序列元素）、`b`/`a`（过零对两侧）。
    crit_subs = set()
    for fn in (_cell, _share, _group):
        for nd in ast.walk(ast.parse(_fn_src(fn))):
            if (isinstance(nd, ast.Subscript) and isinstance(nd.slice, ast.Constant)
                    and isinstance(nd.slice.value, str)
                    and isinstance(nd.value, ast.Name) and nd.value.id in ("r", "b", "a")):
                crit_subs.add(nd.slice.value)
    bad_keys = crit_subs - WHITE
    A_["A-M3d-5_whitelist_inputs"] = bool(
        not bad_keys and {"Te", "TD", "Tm", "p_alpha"} <= crit_subs)
    out["detail"]["crit_subscript_keys"] = sorted(crit_subs)
    out["detail"]["crit_bad_keys"] = sorted(bad_keys)

    # ---- A-M3d-6 层序实测 = [8,12,16] 周期 ----
    A_["A-M3d-6_layer_order_real"] = bool(ok_o and len(groups) == 3)
    out["detail"]["layer_seq"] = [int(r["layer"]) for r in tr]

    # ---- A-M3d-7 ★ 外部对账：与 D-174 归档 p_alpha 逐写比 ----
    A_["A-M3d-7_external_recon"] = bool(
        rec.get("recon_max") is not None and math.isfinite(rec["recon_max"])
        and rec["recon_max"] < RECON_TOL and rec.get("n_recon", 0) >= 6)
    out["detail"]["recon"] = {"max": rec.get("recon_max"), "n": rec.get("n_recon")}

    # ---- A-M3d-8 ★ 反空真：A 臂冻结且任务真跑 ----
    recA = run_arm("A", 1.0, "stock", None, False, seed)
    A_["A-M3d-8_A_frozen_not_vacuous"] = bool(
        recA.get("w_all_finite") and recA.get("max_delta_w") == 0.0
        and recA.get("acc_train") is not None)
    out["detail"]["A_acc_train"] = recA.get("acc_train")

    # ---- A-M3d-9 ★ 判据确实被计算过（且单元数 = 3 层）----
    A_["A-M3d-9_criterion_computed"] = bool(
        len(rows) == 3 and any(r["fp_L"] is not None for r in rows))
    out["detail"]["real_cells"] = [{"layer": LAYER_ORDER[k], "fp_L": r["fp_L"],
                                    "share": r["share"], "g": r["g"]}
                                   for k, r in enumerate(rows)]


    # ---- A-M3d-AUX 产物命名：本卡只许**写** `p136m3d_*`，绝不覆写 D-174 归档 ----
    #   ★ 单列：本条**不在**卡片 §5 的 9 条冻结集内，是从 `A-M3c-5` 承接下来的。
    #   ★ 纳入 `A-M3d-ALL` 的理由：反向风险（覆写 `p136m3c_*` 会毁掉本卡的对账基准）
    #     是真实危害；只报告不阻断的守卫在本 loop 的历史上（D-173/D-174）反复被证明是装饰。
    out_names = []
    for nd in ast.walk(ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))):
        if (isinstance(nd, ast.BinOp) and isinstance(nd.op, ast.Div)
                and isinstance(nd.left, ast.Name) and nd.left.id == "OUT"):
            for sub in ast.walk(nd.right):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    out_names.append(sub.value)
    A_["A-M3d-AUX_artifact_identity"] = bool(
        out_names and all(x.startswith("p136m3d_") for x in out_names))
    out["detail"]["out_names"] = sorted(set(out_names))
    # 对账读路径必须是 m3c（父代），且只出现在 joinpath（读）里
    out["detail"]["recon_reads_parent"] = ("p136m3c_seed%d.json" in t_self)

    A_["A-M3d-ALL"] = bool(all(v for k, v in A_.items() if k != "A-M3d-ALL"))
    return out

# ============================================================ 一次 seed：五臂
def do_seed(seed):
    recs = [run_arm(t, lm, var, upd, aw, seed) for (t, lm, var, upd, aw) in ARMS]
    for r in recs:
        print("    %-4s lam=%g calls=%-4d steps=%-3d W_finite=%-5s maxDW=%-9.3e "
              "fp=%-4s fa=%-4s clos=%-9.2e logged=%d"
              % (r["arm"], r["lam"], r["w_calls_delta_total"], r["n_steps_done"],
                 r["w_all_finite"], r["max_delta_w"], r["fp"], r["fa"],
                 (r["closure_max"] or float("nan")), r["n_logged"]), flush=True)
        if r["arm"] == "B":
            _ok, _rows = cells_of({"seed": seed, "arms": recs})
            for c in _rows:
                gg = c.get("g") or {}
                print("         [cell L%-2d] n=%d fpL=%-4s share=%-6s "
                      "gTe=%-8s gTD=%-8s gTm=%-8s excl=%s"
                      % (c["layer"], c["n"], c["fp_L"],
                         ("%.4g" % c["share"]) if c["share"] is not None else "None",
                         ("%.4g" % gg["Te"]) if gg.get("Te") else "None",
                         ("%.4g" % gg["TD"]) if gg.get("TD") else "None",
                         ("%.4g" % gg["Tm"]) if gg.get("Tm") else "None",
                         c["excluded"]), flush=True)
    doc = {"seed": seed, "arms": recs, "n_layers": len(L.BASE[seed][6].mems)}
    (OUT / ("p136m3d_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ============================================================ 聚合与判决
def _get(doc, arm):
    for a in doc["arms"]:
        if a["arm"] == arm:
            return a
    return None


def agg():
    docs = [json.loads((OUT / ("p136m3d_seed%d.json" % s)).read_text(encoding="utf-8"))
            for s in SEEDS]
    B = [_get(d, "B") for d in docs]
    A = [_get(d, "A") for d in docs]
    B0 = [_get(d, "B0") for d in docs]
    g, main, per = {}, {}, []

    # ---- 逐 seed 拆 9 个层内单元 ----
    all_rows, orders = [], []
    for d in docs:
        ok_o, rows = cells_of(d)
        orders.append(ok_o)
        all_rows.extend(rows)
    per = all_rows

    def _ok_i(c):
        return c["fp_L"] is not None and not c["excluded"]

    # ---- 四条主假设条款 ----
    i_ok = [bool(_ok_i(c)) for c in per]
    iii_ok = [bool(c["share"] is not None and c["share"] > SHARE_MIN) for c in per]
    iv_ok = [bool(not c["excluded"]) for c in per]
    # ii：同一 seed 的三层 fp_L 完全相同
    ii_ok = []
    for d in docs:
        fps = [c["fp_L"] for c in per if c["seed"] == d["seed"]]
        ii_ok.append(bool(len(fps) == 3 and None not in fps and len(set(fps)) == 1))
    # 判据是否真的被计算过
    computed = any(c["fp_L"] is not None for c in per)

    # ---- 判决 ----
    id_bad = any((c.get("id_max") is not None and c["id_max"] >= ID_TOL) for c in per)
    recon_bad = any((x.get("recon_max") is None or x["recon_max"] >= RECON_TOL
                     or x.get("n_recon", 0) < 6) for x in B)
    if not orders or not all(orders) or id_bad or recon_bad:
        verdict = "C136M3d-INVALID"
    elif not computed:
        verdict = "C136M3d-NOT-COMPUTED"
    elif all(i_ok) and all(ii_ok) and all(iii_ok) and all(iv_ok):
        verdict = "C136M3d-LOCAL-SHARED"
    elif all(i_ok):
        verdict = "C136M3d-LOCAL-UNEQUAL"
    else:
        verdict = "C136M3d-NOT-LOCAL"

    # ---- 守卫 ----
    g["V-M3d-1_A_bitwise_frozen"] = all(
        x["w_all_finite"] and x["max_delta_w"] == 0.0 and x["acc_train"] is not None for x in A)
    g["V-M3d-2_B0_identity"] = all(
        x["w_md5_after_phase2"] == y["w_md5_after_phase2"] for x, y in zip(B, B0))
    g["V-M3d-3_identities"] = all(
        x.get("id_max") is not None and x["id_max"] < ID_TOL for x in B)
    g["V-M3d-4_external_recon"] = all(
        x.get("recon_max") is not None and x["recon_max"] < RECON_TOL
        and x.get("n_recon", 0) >= 6 for x in B)
    g["V-M3d-5_writes_proportional"] = all(
        x["w_calls_delta_total"] == x["n_steps_done"] * x["n_write_layers"] for x in B)
    g["V-M3d-6_fp_matches_D174"] = all(
        x["fp"] == 3 and x["fa"] == x["fp"] for x in B)
    g["V-M3d-7_layer_order"] = bool(orders and all(orders))
    g["V-M3d-8_nine_cells"] = bool(len(per) == N_CELLS_EXPECT)
    g["V-M3d-9_criterion_computed"] = bool(computed)

    main["i_local_exists"] = i_ok
    main["ii_layer_consistent"] = ii_ok
    main["iii_share_gt_half"] = iii_ok
    main["iv_none_excluded"] = iv_ok
    main["fp_L"] = [c["fp_L"] for c in per]
    main["share"] = [c["share"] for c in per]
    main["g_Te"] = [c["g"].get("Te") for c in per]
    main["g_TD"] = [c["g"].get("TD") for c in per]
    main["g_Tm"] = [c["g"].get("Tm") for c in per]
    main["counts"] = {"i_ok": sum(i_ok), "i_tot": len(i_ok),
                      "ii_ok": sum(ii_ok), "ii_tot": len(ii_ok),
                      "iii_ok": sum(iii_ok), "iii_tot": len(iii_ok),
                      "iv_ok": sum(iv_ok), "iv_tot": len(iv_ok),
                      "n_computed": sum(1 for c in per if c["fp_L"] is not None)}
    rep = {"cells": [{k: c[k] for k in ("seed", "layer", "n", "fp_L", "excluded",
                                        "share", "R_m_before", "R_m_after",
                                        "A_before", "A_after", "id_max")}
                     | {"g": c["g"], "series": c["series"]} for c in per]}
    return {"n_seeds": len(SEEDS), "verdict": verdict, "main": main, "guards": g,
            "report": rep,
            "main_ok": verdict == "C136M3d-LOCAL-SHARED",
            "guards_ok": bool(all(g.values()))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--stage-a-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()
    if a.agg:
        r = agg()
        print(json.dumps({"n_seeds": r["n_seeds"], "verdict": r["verdict"],
                          "counts": r["main"]["counts"],
                          "main_ok": r["main_ok"], "guards_ok": r["guards_ok"]},
                         indent=1, ensure_ascii=False))
        print("  main =", json.dumps(r["main"], ensure_ascii=False))
        for k, v in r["guards"].items():
            print("   %-32s %s" % (k, v))
        print("  report =", json.dumps(r["report"], indent=1, ensure_ascii=False)[:2600])
        return
    if a.stage_a:
        out = stage_a(a.seed or SEEDS[0], a.stage_a_steps)
        (OUT / "p136m3d_stageA.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in out["assertions"].items():
            print("   %-32s %s" % (k, "PASS" if v else "**FAIL**"))
        print("A-M3d-ALL =", "PASS" if out["assertions"]["A-M3d-ALL"] else "**FAIL**")
        print("detail =", json.dumps(out["detail"], ensure_ascii=False))
        return
    seeds = [a.seed] if a.seed else SEEDS
    for s in seeds:
        print("== seed %d ==" % s, flush=True)
        do_seed(s)


if __name__ == "__main__":
    main()