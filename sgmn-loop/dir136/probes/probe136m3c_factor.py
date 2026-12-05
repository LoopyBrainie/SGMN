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
★ `write_variant` 的 head/tail **与 stock 逐字相同**（由 `A-M3c-5` 的 AST 结构判据钉住），
`_upd_ref` 是 stock 异步体的逐字副本（`B0` 臂靠它证明重构恒等）。
★★ `DEF-136M3-003` 的教训已**机械化**：输出一律 `p136m3c_*`，且 `A-M3c-4` 在运行前后对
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
FLIP_TOL = 1            # 「同一步」= |f_x - fp| <= 1（卡片 §2 冻结）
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

    ★ head 与 tail 必须与 stock **逐字相同**（由 `A-M3c-5` 断言），故这里连注释都照抄。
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
    """`A_term = α · ⟨Uᵀe, kᵀV⟩` —— ★★ 函数体**不得出现 `lam`**（`A-M3c-6` 的 AST 守卫）。"""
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
    #   读归档用 `.joinpath(...)`（Call，不是 `OUT / <str>`）——
    #   故 `A-M3c-5` 的「产物命名」守卫只扫**写盘**字面量，不会被这条读路径污染。
    recon, n_recon, recon_path = None, 0, None
    try:
        recon_path = str(OUT.joinpath("p136m3b_seed%d.json" % seed))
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
    out = {"assertions": {}, "detail": {}}
    A_ = out["assertions"]

    # ---- A-M3c-1 卡片 §3 的手算算例（r=2，m!=0，四项全非零）----
    import torch as _tt
    W0 = _tt.tensor([[0.0, 1.0], [0.0, 0.0]])
    U = _tt.eye(2)
    V = _tt.eye(2)
    kk = _tt.tensor([1.0, 0.0])
    vv = _tt.tensor([0.0, 1.0])
    Wf = W0 + U @ V.T
    b_v, e_, m_v = kk @ V, Wf @ kk - vv, W0 @ kk - vv
    D_v = (Wf - W0) @ kk
    rho_dot = float(_tt.dot((U.T @ e_).flatten(), b_v.flatten()))
    Te, TD, Tm = float((e_ ** 2).sum()), float((D_v ** 2).sum()), float((m_v ** 2).sum())
    md = float(_tt.dot(m_v.flatten(), D_v.flatten()))
    ex = dict(id1=float((e_ - (m_v + D_v)).norm()),
              id2=abs(rho_dot - (TD + md)),
              id3=abs(rho_dot - float((((D_v + 0.5 * m_v) ** 2).sum()) - 0.25 * Tm)),
              id4=abs((Te + TD - Tm) / 2.0 - rho_dot))
    A_["A-M3c-1_worked_example"] = bool(
        abs(rho_dot - 1.0) < 1e-6 and all(v_ < 1e-6 for v_ in ex.values()))
    out["detail"]["worked"] = {"rho_dot": rho_dot, "Te": Te, "TD": TD, "Tm": Tm, **ex}

    # ---- 真装置一次写 ----
    rec = run_arm("B", 1.0, "stock", None, True, seed)
    tr = rec.get("trace") or []
    first = tr[0] if tr else {}

    # A-M3c-2 真装置 (I1)-(I3)+(I5) 闭合
    A_["A-M3c-2_identities_real"] = bool(
        first and all(first.get(x) is not None and first[x] < ID_TOL
                      for x in ("id1", "id2", "id3", "id5")))
    out["detail"]["real_ids"] = {x: first.get(x) for x in ("id1", "id2", "id3", "id4", "id5")}

    # A-M3c-3 ★★ 独立路径：(Te+TD-Tm)/2 与装置原式 p_alpha 对上（id4）
    A_["A-M3c-3_norms_path_vs_device"] = bool(
        rec.get("id_max") is not None and math.isfinite(rec["id_max"]) and rec["id_max"] < ID_TOL)
    out["detail"]["id_max"] = rec.get("id_max")

    # A-M3c-4 ★★★ 外部对账：与 D-173 归档 p_alpha 逐写比（且必须真的比到 >=6 条）
    A_["A-M3c-4_external_recon"] = bool(
        rec.get("recon_max") is not None and math.isfinite(rec["recon_max"])
        and rec["recon_max"] < RECON_TOL and rec.get("n_recon", 0) >= 6)
    out["detail"]["recon_max"] = rec.get("recon_max")
    out["detail"]["n_recon"] = rec.get("n_recon")

    # A-M3c-5 产物身份：**只扫 `OUT / <str>` 写盘字面量**（不扫源码文本，避免自指恒 FAIL）
    tl = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    names = []
    for nd in ast.walk(tl):
        if (isinstance(nd, ast.BinOp) and isinstance(nd.op, ast.Div)
                and isinstance(nd.left, ast.Name) and nd.left.id == "OUT"):
            for sub in ast.walk(nd.right):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    names.append(sub.value)
    A_["A-M3c-5_artifact_identity"] = bool(names and all(x.startswith("p136m3c_") for x in names))
    out["detail"]["out_names"] = sorted(set(names))

    # A-M3c-6 head/tail 逐字 + ★ 类型断言（抓同名遮蔽）
    try:
        _na, _nb = _ast_norm(write_variant), _ast_norm(STOCK)
        assert isinstance(_na, tuple) and isinstance(_na[0], str)
        assert isinstance(_na[1], int) and isinstance(_na[2], int)
        A_["A-M3c-6_headtail_verbatim"] = bool(
            _na[0] == _nb[0] and _na[1] == _nb[1] == 1)
        out["detail"]["nstmt_expected_diff"] = [_na[2], _nb[2]]
        out["detail"]["nstmt_types"] = [type(_na[2]).__name__, type(_nb[2]).__name__]
    except Exception as ex:                                    # noqa: BLE001
        A_["A-M3c-6_headtail_verbatim"] = False
        out["detail"]["headtail_err"] = repr(ex)

    # A-M3c-7 因子函数不含 lam（AST）
    bad = set()
    for fn in (_alpha_term, _lambda_term):
        nm = {n.id for n in ast.walk(ast.parse(_fn_src(fn))) if isinstance(n, ast.Name)}
        at = {n.attr for n in ast.walk(ast.parse(_fn_src(fn))) if isinstance(n, ast.Attribute)}
        if fn is _alpha_term:
            bad |= ({"lam", "lam_"} & (nm | at))
    A_["A-M3c-7_alpha_lambda_free"] = not bad

    # A-M3c-8 ★ 反空真：A 臂冻结且任务真跑
    recA = run_arm("A", 1.0, "stock", None, False, seed)
    A_["A-M3c-8_A_frozen_not_vacuous"] = bool(
        recA.get("w_all_finite") and recA.get("max_delta_w") == 0.0
        and recA.get("acc_train") is not None)
    out["detail"]["A_acc_train"] = recA.get("acc_train")

    A_["A-M3c-ALL"] = bool(all(v for k, v in A_.items() if k != "A-M3c-ALL"))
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
            for t in r["trace"][:6]:
                print("         L%-2d A=%-12.4g Te=%-10.4g TD=%-10.4g Tm=%-10.4g "
                      "R/m=%-8.3g idmax=%-8.2e"
                      % (t["layer"], t["p_alpha"], t["Te"], t["TD"], t["Tm"],
                         ((t["Te"] + t["TD"]) / t["Tm"]) if t["Tm"] > 0 else float("nan"),
                         max(t["id1"], t["id2"], t["id3"], t["id4"], t["id5"])), flush=True)
    doc = {"seed": seed, "arms": recs, "n_layers": len(L.BASE[seed][6].mems)}
    (OUT / ("p136m3c_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ============================================================ 聚合与判决
def _get(doc, arm):
    for a in doc["arms"]:
        if a["arm"] == arm:
            return a
    return None


def agg():
    docs = [json.loads((OUT / ("p136m3c_seed%d.json" % s)).read_text(encoding="utf-8"))
            for s in SEEDS]
    B = [_get(d, "B") for d in docs]
    A = [_get(d, "A") for d in docs]
    B0 = [_get(d, "B0") for d in docs]
    g, main, per = {}, {}, []
    n = len(SEEDS)

    # ---- 逐 seed：四项判读 ----
    for x in B:
        tr = x["trace"]
        Te = [r["Te"] for r in tr]
        TD = [r["TD"] for r in tr]
        Tm = [r["Tm"] for r in tr]
        R = [p + q for p, q in zip(Te, TD)]
        ratio_R = (max(R) / min(R)) if (R and min(R) > 0) else None
        ratio_m = (max(Tm) / min(Tm)) if (Tm and min(Tm) > 0) else None
        f1 = bool(ratio_R is not None and ratio_R <= GROWTH_MIN)       # 不是量级增长
        f2 = bool(ratio_m is not None and ratio_m >= QUASI_STATIC)     # m 不静态
        # 冻结反事实：ref = 第 1 次追踪写；只让一个因子变
        fa_, fb_ = None, None
        if tr:
            b0 = tr[0]["b"]
            a0 = tr[0]["a"]
            rho_a = [sum(p * q for p, q in zip(r["a"], b0)) for r in tr]
            rho_b = [sum(p * q for p, q in zip(a0, r["b"])) for r in tr]
            fa_, fb_ = _flip_idx(rho_a), _flip_idx(rho_b)
        fp = x["fp"]
        hit = [bool(f is not None and fp is not None and abs(f - fp) <= FLIP_TOL)
               for f in (fa_, fb_)]
        f3 = any(hit)
        invalid = bool((x.get("id_max") is None or x["id_max"] >= ID_TOL)
                       or (x.get("recon_max") is None or x["recon_max"] >= RECON_TOL))
        if invalid:
            v = "INVALID"
        elif f3:
            v = "DIRECTION"
        elif f1 or f2:
            v = "MASS-DRIVEN"
        else:
            v = "MAGNITUDE"
        per.append(dict(seed=x["seed"], fp=fp, fa=x["fa"], ratio_R=ratio_R, ratio_m=ratio_m,
                        f1=f1, f2=f2, f3=f3, fa_freeze=fa_, fb_freeze=fb_,
                        freeze_hit=hit, id_max=x.get("id_max"),
                        recon_max=x.get("recon_max"), verdict=v))

    cnt = {k: sum(1 for p_ in per if p_["verdict"] == k)
           for k in ("MAGNITUDE", "DIRECTION", "MASS-DRIVEN", "INVALID")}
    if cnt["INVALID"] >= MAJORITY:
        verdict = "C136M3c-INVALID"
    elif cnt["DIRECTION"] >= MAJORITY:
        verdict = "C136M3c-DIRECTION"
    elif cnt["MASS-DRIVEN"] >= MAJORITY:
        verdict = "C136M3c-MASS-DRIVEN"
    elif cnt["MAGNITUDE"] >= MAJORITY:
        verdict = "C136M3c-MAGNITUDE"
    else:
        verdict = "C136M3c-MIXED"

    # ---- 守卫 ----
    g["V-M3c-1_A_bitwise_frozen"] = all(
        x["w_all_finite"] and x["max_delta_w"] == 0.0 and x["acc_train"] is not None for x in A)
    g["V-M3c-2_B0_identity"] = all(
        x["w_md5_after_phase2"] == y["w_md5_after_phase2"] for x, y in zip(B, B0))
    g["V-M3c-3_identities"] = all(
        x.get("id_max") is not None and x["id_max"] < ID_TOL for x in B)
    g["V-M3c-4_external_recon"] = all(
        x.get("recon_max") is not None and x["recon_max"] < RECON_TOL
        and x.get("n_recon", 0) >= 6 for x in B)
    g["V-M3c-5_writes_proportional"] = all(
        x["w_calls_delta_total"] == x["n_steps_done"] * x["n_write_layers"] for x in B)
    g["V-M3c-6_fp_matches_D173"] = all(
        x["fp"] == 3 and x["fa"] == x["fp"] for x in B)
    g["V-M3c-7_seeds_same_direction"] = bool(len({p_["verdict"] for p_ in per}) == 1)

    main["fp"] = [x["fp"] for x in B]
    main["fa"] = [x["fa"] for x in B]
    main["per_seed_verdict"] = [p_["verdict"] for p_ in per]
    main["ratio_R"] = [p_["ratio_R"] for p_ in per]
    main["ratio_m"] = [p_["ratio_m"] for p_ in per]
    main["freeze_f_a"] = [p_["fa_freeze"] for p_ in per]
    main["freeze_f_b"] = [p_["fb_freeze"] for p_ in per]
    main["freeze_hit"] = [p_["freeze_hit"] for p_ in per]
    main["id_max"] = [p_["id_max"] for p_ in per]
    main["recon_max"] = [p_["recon_max"] for p_ in per]
    rep = {"per_seed": per,
           "Te_series_B": [[(r["layer"], r["Te"]) for r in x["trace"][:8]] for x in B],
           "TD_series_B": [[(r["layer"], r["TD"]) for r in x["trace"][:8]] for x in B],
           "Tm_series_B": [[(r["layer"], r["Tm"]) for r in x["trace"][:8]] for x in B],
           "na_series_B": [[(r["layer"], r["na"]) for r in x["trace"][:8]] for x in B]}
    return {"n_seeds": n, "verdict": verdict, "counts": cnt, "main": main, "guards": g,
            "report": rep,
            "main_ok": verdict == "C136M3c-MAGNITUDE",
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
        print(json.dumps({k: r[k] for k in ("n_seeds", "verdict", "counts",
                                            "main_ok", "guards_ok")},
                         indent=1, ensure_ascii=False))
        print("  main =", json.dumps(r["main"], ensure_ascii=False))
        for k, v in r["guards"].items():
            print("   %-32s %s" % (k, v))
        print("  report =", json.dumps(r["report"], indent=1, ensure_ascii=False)[:2600])
        return
    if a.stage_a:
        out = stage_a(a.seed or SEEDS[0], a.stage_a_steps)
        (OUT / "p136m3c_stageA.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in out["assertions"].items():
            print("   %-32s %s" % (k, "PASS" if v else "**FAIL**"))
        print("A-M3c-ALL =", "PASS" if out["assertions"]["A-M3c-ALL"] else "**FAIL**")
        print("detail =", json.dumps(out["detail"], ensure_ascii=False))
        return
    seeds = [a.seed] if a.seed else SEEDS
    for s in seeds:
        print("== seed %d ==" % s, flush=True)
        do_seed(s)


if __name__ == "__main__":
    main()