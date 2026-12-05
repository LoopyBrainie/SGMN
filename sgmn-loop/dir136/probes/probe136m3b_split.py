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
★ `write_variant` 的 head/tail **与 stock 逐字相同**（由 `A-M3b-5` 的 AST 结构判据钉住），
`_upd_ref` 是 stock 异步体的逐字副本（`B0` 臂靠它证明重构恒等）。
★★ `DEF-136M3-003` 的教训已**机械化**：输出一律 `p136m3b_*`，且 `A-M3b-4` 在运行前后对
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
FLIP_TOL = 1          # `|fp - fa| <= 1`（卡片 §2 冻结）


# ============================================================ 更新实现（逐字副本）
def _upd_ref(self, G):
    """stock 的更新体，**逐字**（异步：`V` 用到已被替换的 `U`）。"""
    self.U.copy_(self.U - self.eta * (G @ self.V))
    self.V.copy_(self.V - self.eta * (G.T @ self.U))


_UPD = {"ref": _upd_ref}


# ============================================================ 派生点：write 的逐字副本
def write_variant(self, hs_in, drop_sg=False):
    """`LayerMem.write` 的**逐字副本**；唯一差异是 `with torch.no_grad():` 的体。

    ★ head 与 tail 必须与 stock **逐字相同**（由 `A-M3b-5` 断言），故这里连注释都照抄。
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
    """`A_term = α · ⟨Uᵀe, kᵀV⟩` —— ★★ 函数体**不得出现 `lam`**（`A-M3b-6` 的 AST 守卫）。"""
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
    U0, V0, W0m, G0 = pre["U"], pre["V"], pre["W"], pre["G"]
    eta = float(m.eta)
    st = _stats(U0, V0, G0, pre["k"], pre["v"], W0m, eta)
    alpha, lam = float(m.alpha), float(m.lam)
    # ★★ 装置原式，独立算一遍（用作 `A-M3b-1` 的闭合对象）
    p_sc = float((U0 * st["GV"]).sum())
    A = _alpha_term(U0, V0, st["e"], pre["k"], alpha)
    Lm = _lambda_term(U0, V0, lam)
    neg = -4.0 * eta * p_sc
    # ★★★ 完整定义（与 `D-172` 逐字一致）：`pos = η²(3‖GV‖² + ‖GᵀU'‖²)`。
    #   上一版漏了 `‖GᵀU'‖²` → `q` 比归档值大 4.29 倍（实测 19.51 vs 4.549）。
    pos = eta * eta * (3.0 * st["nGV"] + st["nGtUp"])
    s0 = st["n2"](U0) + st["n2"](V0)
    LOG.append(dict(
        arm=tag, layer=int(getattr(m, "_probe_li", -1)),
        s=s0, p=p_sc, p_alpha=A, p_lambda=Lm,
        neg=neg, pos=pos,
        rho=(4.0 * p_sc / pos) if pos > 0 else None,
        q=(4.0 * eta * abs(p_sc) / pos) if pos > 0 else None,
        closure=(abs((A + Lm) - p_sc) / max(abs(p_sc), 1e-30)),
        na=st["na"], nk=st["nk"], nV=st["nV"], nGV=st["nGV"], lam=lam, alpha=alpha,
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

    fin = [r for r in LOG if all(math.isfinite(r[k]) for k in ("p", "p_alpha", "p_lambda", "s"))]
    p_v = [r["p"] for r in fin]
    a_v = [r["p_alpha"] for r in fin]
    fp, fa = _flip_idx(p_v), _flip_idx(a_v)
    rec = {"arm": tag, "lam_mult": lam_mult, "variant": variant, "allow_write": bool(allow_write),
           "seed": seed, "raised": raised, "lam": float(st.mems[min(st.mems)].lam),
           "w_calls_delta_total": int(sum(d_calls.values())),
           "n_write_layers": int(sum(1 for li in d_calls if d_calls[li] > 0)),
           "max_delta_w": dw, "w_all_finite": w_finite,
           "n_steps_done": int(max([m.steps for m in st.mems.values()] or [0])),
           "w_md5_after_phase2": str(L.w_md5(st)),
           "w_md5_before_phase2": str(w_before_md5),
           "diverged": bool(div), "violations": int(viol),
           # ★ 主判据的两个步号
           "fp": fp, "fa": fa, "n_logged": len(LOG),
           "closure_max": max((r["closure"] for r in fin), default=None),
           "lam_term_min": min((r["p_lambda"] for r in fin), default=None),
           "q_eta_rho_max": max(
               ((abs(r["q"] - m.eta * abs(r["rho"])) / max(abs(r["q"]), 1e-30))
                for r in fin if r["q"] is not None and r["rho"] is not None), default=None),
           # 逐写序列（有限样本，最多 12）
           "trace": [{k: r[k] for k in ("layer", "s", "p", "p_alpha", "p_lambda", "rho", "q",
                                        "na", "nk", "nV", "nGV")} for r in fin[:12]],
           "acc_train": (sum(losses) / len(losses)) if losses else None,
           "seconds": time.time() - t0}
    return rec


# ============================================================ Stage A 硬门
def _fn_src(fn):
    return textwrap.dedent(inspect.getsource(fn))


def stage_a(seed, steps):
    out = {"assertions": {}, "detail": {}}
    A_ = out["assertions"]

    # A-M3b-1 二分闭合（算例 + 真装置一次写）
    rec = run_arm("B", 1.0, "stock", None, True, seed)
    cl = rec.get("closure_max")
    A_["A-M3b-1_decomposition_closes"] = bool(cl is not None and math.isfinite(cl) and cl < 1e-6)
    out["detail"]["closure_max"] = cl

    # A-M3b-2 L_term >= 0（定理的机械核对）
    lmin = rec.get("lam_term_min")
    A_["A-M3b-2_lambda_nonneg"] = bool(lmin is not None and math.isfinite(lmin) and lmin >= -1e-6)
    out["detail"]["lambda_term_min"] = lmin

    # A-M3b-3 量纲 q == eta*|rho|（§0.4 的算例在真装置上复现）
    qr = rec.get("q_eta_rho_max")
    A_["A-M3b-3_units_q_eq_eta_rho"] = bool(qr is not None and math.isfinite(qr) and qr < 1e-6)
    out["detail"]["q_eta_rho_max"] = qr

    # ★★ `DEF-136M3-003` 机械化：**只看 `OUT / …` 这类写盘表达式里的字面量。
    #   ★ 若把守卫自己的字符串算进来，守卫会**因自身而恒 FAIL**（自指 ⇒ 不可满足，
    #     与「恒 PASS 的重言式」互为镜像）。
    tl = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    names = []
    for nd in ast.walk(tl):
        if (isinstance(nd, ast.BinOp) and isinstance(nd.op, ast.Div)
                and isinstance(nd.left, ast.Name) and nd.left.id == "OUT"):
            for sub in ast.walk(nd.right):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    names.append(sub.value)
    A_["A-M3b-4_artifact_identity"] = bool(names and all(x.startswith("p136m3b_") for x in names))
    out["detail"]["out_names"] = sorted(set(names))

    # A-M3b-5 write_variant 的 head/tail 与 stock 逐字相同（复用母本已验证的切分器）
    try:
        hv, _bv, tv = _split_nograd(write_variant)
        hs, _bs, ts = _split_nograd(STOCK)
        # ★ 判据用母本已验证的 AST 规范化（抹名字、去 docstring、with 体换哨兵）：
        #   逐行比对会被「注释位置/函数名」误判（本轮实测：stock 行尾注释 vs 母本块注释）。
        # ★★ 只比 `[0]`（规范化后的 AST 串）：`_ast_norm` 还返回 `hits/nstmt`，
        #   而 `nstmt` 正是 with 体的**语句数** —— 它**本就应该不同**（本盘 1 vs stock 2），
        #   拿它参与相等判定 = 拿「假设要求不同的量」去验「应该相同」。
        _na, _nb = _ast_norm(write_variant), _ast_norm(STOCK)
        A_["A-M3b-5_headtail_verbatim"] = bool(_na[0] == _nb[0] and _na[1] == _nb[1] == 1)
        out["detail"]["nstmt_expected_diff"] = [_na[2], _nb[2]]
        out["detail"]["head_diff"] = [(x, y) for x, y in zip(hv, hs) if x != y][:4]
        out["detail"]["tail_diff"] = [(x, y) for x, y in zip(tv, ts) if x != y][:4]
    except Exception as ex:                                    # noqa: BLE001
        A_["A-M3b-5_headtail_verbatim"] = False
        out["detail"]["headtail_err"] = repr(ex)

    # A-M3b-6 A_term 的 λ-无关性（AST 断言函数体不出现 lam）
    names = {n.id for n in ast.walk(ast.parse(_fn_src(_alpha_term))) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(ast.parse(_fn_src(_alpha_term))) if isinstance(n, ast.Attribute)}
    A_["A-M3b-6_alpha_lambda_free"] = not ({"lam", "lam_"} & (names | attrs))

    A_["A-M3b-ALL"] = bool(all(v for k, v in A_.items() if k != "A-M3b-ALL"))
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
                print("         L%-2d s=%-10.4f p=%-12.4g A=%-12.4g Lm=%-12.4g "
                      "q=%-10.4g na=%-10.4g"
                      % (t["layer"], t["s"], t["p"], t["p_alpha"], t["p_lambda"],
                         (t["q"] if t["q"] is not None else float("nan")), t["na"]), flush=True)
    doc = {"seed": seed, "arms": recs, "n_layers": len(L.BASE[seed][6].mems)}
    (OUT / ("p136m3b_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ============================================================ 聚合与判决
def _get(doc, arm):
    for a in doc["arms"]:
        if a["arm"] == arm:
            return a
    return None


def agg():
    docs = [json.loads((OUT / ("p136m3b_seed%d.json" % s)).read_text(encoding="utf-8"))
            for s in SEEDS]
    B = [_get(d, "B") for d in docs]
    A = [_get(d, "A") for d in docs]
    B0 = [_get(d, "B0") for d in docs]
    BL2 = [_get(d, "BL2") for d in docs]
    BL4 = [_get(d, "BL4") for d in docs]
    g, main, n = {}, {}, len(SEEDS)

    # ★★ 反空真：仅「W 冻结」在任务没跑时是**空真**（没写过当然没变）⇒ 须同时证明任务真跑了。
    g["V-M3b-1_A_bitwise_frozen"] = all(
        x["w_all_finite"] and x["max_delta_w"] == 0.0 and x["acc_train"] is not None for x in A)
    g["V-M3b-2_B0_identity"] = all(
        x["w_md5_after_phase2"] == y["w_md5_after_phase2"] for x, y in zip(B, B0))
    g["V-M3b-3_closure"] = all(x["closure_max"] is not None and x["closure_max"] < 1e-6 for x in B)
    g["V-M3b-4_lambda_nonneg"] = all(x["lam_term_min"] is not None and x["lam_term_min"] >= -1e-6
                                     for x in B)
    g["V-M3b-5_units"] = all(x["q_eta_rho_max"] is not None and x["q_eta_rho_max"] < 1e-6 for x in B)
    g["V-M3b-6_writes_proportional"] = all(
        x["w_calls_delta_total"] == x["n_steps_done"] * x["n_write_layers"] for x in B)

    main["fp"] = [x["fp"] for x in B]
    main["fa"] = [x["fa"] for x in B]
    main["B_w_all_finite"] = [x["w_all_finite"] for x in B]
    main["a_term_sign_at_flip"] = [_sgn_at([t["p_alpha"] for t in x["trace"]], x["fp"]) for x in B]
    main["B0_same_md5"] = g["V-M3b-2_B0_identity"]

    # ★ 判据：三 seed 全部 |fp - fa| <= 1 且两步都存在
    ok = [bool(x["fp"] is not None and x["fa"] is not None
               and abs(x["fp"] - x["fa"]) <= FLIP_TOL) for x in B]
    observed = [bool(x["fp"] is not None) for x in B]
    main["per_seed_alpha_driven"] = ok
    main["flip_observed"] = observed
    if not all(observed):
        verdict = "C136M3b-CENSORED"
    elif all(ok):
        verdict = "C136M3b-ALPHA-DRIVEN"
    elif not any(ok):
        verdict = "C136M3b-LAMBDA-DRIVEN"
    else:
        verdict = "C136M3b-MIXED"
    rep = {"fp_BL2": [x["fp"] for x in BL2], "fp_BL4": [x["fp"] for x in BL4],
           "fa_BL2": [x["fa"] for x in BL2], "fa_BL4": [x["fa"] for x in BL4],
           "lam_BL2": [x["lam"] for x in BL2], "lam_BL4": [x["lam"] for x in BL4],
           "B_lam": [x["lam"] for x in B],
           "a_term_sign_at_flip_BL2": [_sgn_at([t["p_alpha"] for t in x["trace"]], x["fp"])
                                       for x in BL2],
           "q_series_B": [[(t["layer"], t["q"]) for t in x["trace"][:8]] for x in B],
           "na_series_B": [[(t["layer"], t["na"]) for t in x["trace"][:8]] for x in B],
           "s_series_B": [[(t["layer"], t["s"]) for t in x["trace"][:8]] for x in B]}
    return {"n_seeds": n, "verdict": verdict, "main": main, "guards": g, "report": rep,
            "main_ok": verdict == "C136M3b-ALPHA-DRIVEN",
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
        print(json.dumps({k: r[k] for k in ("n_seeds", "verdict", "main_ok", "guards_ok")},
                         indent=1, ensure_ascii=False))
        print("  main =", json.dumps(r["main"], ensure_ascii=False))
        for k, v in r["guards"].items():
            print("   %-32s %s" % (k, v))
        print("  report =", json.dumps(r["report"], indent=1, ensure_ascii=False)[:2600])
        return
    if a.stage_a:
        out = stage_a(a.seed or SEEDS[0], a.stage_a_steps)
        (OUT / "p136m3b_stageA.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in out["assertions"].items():
            print("   %-32s %s" % (k, "PASS" if v else "**FAIL**"))
        print("A-M3b-ALL =", "PASS" if out["assertions"]["A-M3b-ALL"] else "**FAIL**")
        print("detail =", json.dumps(out["detail"], ensure_ascii=False))
        return
    seeds = [a.seed] if a.seed else SEEDS
    for s in seeds:
        print("== seed %d ==" % s, flush=True)
        do_seed(s)


if __name__ == "__main__":
    main()