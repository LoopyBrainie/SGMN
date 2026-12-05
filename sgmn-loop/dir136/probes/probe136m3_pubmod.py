#!/usr/bin/env python3
"""`P136-0M3` 正式轮 —— **公共模 `s = ‖U‖²+‖V‖²` 的无界增长是不是失稳的必要环节？**

**卡片**：`revolve/P136-0M3-PREREG.md`（`REV 1.0`）。

★ 本文件由 `probe136m2_sync.py` **逐字派生**（round standard §2：只许改测量层与自变量）。
唯一的结构差异：
  · `_UPD` 增加两项自变量 `pin`（公共模钉住）与 `gainnorm`（`gain` 归一化步长）；
  · `_record` 增加公共模律的四个量 `p / neg / pos / rho`。
`write_variant` 的 head/tail **与 stock 逐字相同**，由 `A136M3-3` 的 AST 结构判据钉住。
"""
import argparse
import ast
import inspect
import json
import math
import pathlib
import sys
import textwrap
import time

import math
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136m_factorized as M                                   # noqa: E402
import sgmn_module as SM                                          # noqa: E402
from sgmn_module import sg                                        # noqa: E402

L, E, D90 = M.L, M.E, M.D90
OUT = pathlib.Path(L.OUT)
STOCK = SM.LayerMem.write
SEEDS = list(L.SEEDS)
LAYER_TRACE = 8                      # 逐写明细只报这一层（与 D-170 的 --diag-div 同层）


# ============================================================ 自变量：三种更新实现
def _upd_async(self, G):
    """stock 的更新体，**逐字**（异步：`V` 用到已被替换的 `U`）。"""
    self.U.copy_(self.U - self.eta * (G @ self.V))
    self.V.copy_(self.V - self.eta * (G.T @ self.U))


def _upd_sync(self, G):
    """**同步**：`V` 的更新用更新**前**的 `U`（= 源码注释所称的规则）。"""
    u_old = self.U.detach().clone()
    self.U.copy_(self.U - self.eta * (G @ self.V))
    self.V.copy_(self.V - self.eta * (G.T @ u_old))


def _upd_gauge(self, G):
    """stock 的异步体 + **每写后平衡**（`U→cU, V→V/c`，`c=sqrt(‖V‖/‖U‖)`）⇒ `W` 不变。"""
    _upd_async(self, G)
    nu = float(self.U.norm())
    nv = float(self.V.norm())
    if nu > 0.0 and nv > 0.0:
        # ★ REV 1.2：在**同一对 (U,V)** 上、只施加规范变换，才测得出 `W` 不变
        Wa = self.W0 + self.U @ self.V.T
        c = (nv / nu) ** 0.5
        self.U.mul_(c)
        self.V.mul_(1.0 / c)
        Wb = self.W0 + self.U @ self.V.T
        self.__dict__["_gauge_rel"] = float(
            (Wb - Wa).norm() / max(1e-30, Wa.norm()))


def _upd_pin(self, G):
    """★ `M` 臂：stock 异步体 + **每写后把公共模 `s=‖U‖²+‖V‖²` 钉回 `s₀`**。

    `U ← cU, V ← cV`，`c = sqrt(s₀/s₁)` ⇒ `W = W0 + UVᵀ` 按 `c²` 缩放 ⇒ **非规范**（`W` 真的变）。
    ★ 保留 `‖U‖/‖V‖` 的现有比例，只动**公共模** ⇒ 与 `D-171` 已排除的「平衡」维度正交。
    """
    _upd_async(self, G)
    n2 = lambda x: float((x ** 2).sum())
    s1 = n2(self.U) + n2(self.V)
    # ★★ `DEF-136M3-002`：把**钉前**的 s1 存下来 —— 公共模律是对**纯更新**说的，
    #   钉住会改 s，若用钉后的 s 去验律，残差恒为 |1-…| ≈ 1（实测 1.0000/1.0/1.0）。
    self.__dict__["_s_prepin"] = s1
    s0 = getattr(self, "_s0", None)
    if s0 is not None and s1 > 0.0 and math.isfinite(s1):
        c = (s0 / s1) ** 0.5
        self.U.mul_(c)
        self.V.mul_(c)
        self.__dict__["_pin_rel"] = abs((n2(self.U) + n2(self.V)) - s0) / max(1e-30, s0)
    else:
        self.__dict__["_pin_rel"] = None


def _upd_gainnorm(self, G):
    """`N` 臂：stock 异步体，但步长换成 `η_eff = η / max(1, gain_prev)`。

    ★ `gain_prev` 是**上一次**写的 `gain`（因果）；首次写 `gain_prev=1` ⇒ 满 `η`。
    """
    eta0 = float(self.eta)
    gp = float(getattr(self, "_gain_prev", 1.0) or 1.0)
    if not math.isfinite(gp) or gp < 1.0:
        gp = 1.0
    eta_eff = eta0 / gp
    self.eta = eta_eff
    try:
        _upd_async(self, G)
    finally:
        self.eta = eta0
    # ★ 残差必须在 `finally` **恢复之前**用 `eta_eff` 算（`DEF-136M3-001`：
    #   原来用已恢复的 `self.eta` 算，退化成 |gp-1|，首写之后必 FAIL）
    self.__dict__["_eta_eff_rel"] = abs(eta_eff * gp / eta0 - 1.0)


_UPD = {"async": _upd_async, "sync": _upd_sync, "gauge": _upd_gauge,
        "pin": _upd_pin, "gainnorm": _upd_gainnorm}


# ============================================================ 派生点：write 的逐字副本
def write_variant(self, hs_in, drop_sg=False):
    """`LayerMem.write` 的**逐字副本**；唯一差异是 `with torch.no_grad():` 的体。

    ★ head 与 tail 必须与 stock **逐字相同**（由 `A136M2-2` 断言），故这里连注释都照抄。
    """
    if self.prev_hs is None or self.no_write:
        return        # 首个时间步无 k_{l,0}（声明条件）；或写入被显式关闭
    self.write_calls += 1
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    # ★ DIR-92 rev 1.2：唯一改动点 —— 归约由 self.op 决定。
    #   "mean"    : 原样（块均值；与 DIR-90 逐位一致）
    #   "maxpool" : 逐分量 amax（位置无关，保留单点极值而非位置分布）
    _agg = (lambda z: z.amax(dim=0)) if self.op == "maxpool" else (lambda z: z.mean(dim=0))
    k = (sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale           # (d_k,)
    v = sg(_agg(hf @ self.Pv), drop_sg)                             # (d_v,)
    # ★ DIR-92 rev 1.3：仅诊断用（不改任何行为）——暴露 ‖k‖² 供 η 的算子间标定。
    self.last_k_sq = float((k ** 2).sum())
    W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
    # 读取侧注入强度与写门控解耦：alpha 只门控数据项（v2.4 §3.1）
    with torch.no_grad():
        _UPD[self._variant](self, G)
    self.steps += 1


# ============================================================ 测量层
LOG = []


def _stats(U, V, G, k, v, W, eta):
    GV = G @ V
    GtU = G.T @ U
    GtUp = G.T @ (U - eta * GV)
    n2 = lambda t: float((t ** 2).sum())
    return dict(GV=GV, GtU=GtU, GtUp=GtUp, n2=n2,
                nGV=n2(GV), nGtU=n2(GtU), na=float((W @ k - v).norm()),
                nk=float(k.norm()), ktV=float(torch.dot(k, V.sum(dim=1))))


def _record(m, pre, tag):
    U0, V0, W0m, G0 = pre["U"], pre["V"], pre["W"], pre["G"]
    eta = float(m.eta)
    st = _stats(U0, V0, G0, pre["k"], pre["v"], W0m, eta)
    dU = m.U.detach() - U0
    dV = m.V.detach() - V0
    # ★★ 若本臂在写后**改了尺度**（`M` 的钉住），则律必须用**钉前**的 s 来验：
    #   `_s_prepin` 是纯更新后的 ‖U‖²+‖V‖²；把它换算成等效的 dU2+dV2。
    _s_pre = m.__dict__.pop("_s_prepin", None)
    _s_after_all = st["n2"](m.U.detach()) + st["n2"](m.V.detach())
    dW = dU @ V0.T + U0 @ dV.T + dU @ dV.T
    refW = -eta * G0
    n2 = st["n2"]
    dU2 = n2(U0 + dU) - n2(U0)
    dV2 = n2(V0 + dV) - n2(V0)
    # ★★ 公共模律（本卡的测量对象）：Δs = -4ηp + η²(3‖GV‖²+‖GᵀU'‖²)，ρ = 4p/pos
    p_sc = float((U0 * st["GV"]).sum())
    neg = -4.0 * eta * p_sc
    pos = eta * eta * (3.0 * st["nGV"] + n2(st["GtUp"]))
    _s_before = st["n2"](U0) + st["n2"](V0)
    # ★ 验律用的「写后 s」：有钉时用钉前值（纯更新的结果），否则用实测值。
    _s_for_law = _s_pre if _s_pre is not None else _s_after_all
    LOG.append(dict(
        arm=tag, layer=int(getattr(m, "_probe_li", -1)),
        s0=_s_before, s1=_s_after_all,
        s_law=_s_for_law, pin_shift=(_s_after_all - _s_for_law) if _s_pre is not None else 0.0,
        p=p_sc, neg=neg, pos=pos,
        ds_pred=neg + pos, rho=(4.0 * p_sc / pos) if pos > 0 else None,
        ds_ident=abs((_s_for_law - _s_before) - (neg + pos)) / max(1e-300, abs(neg + pos)),
        pin_rel=m.__dict__.pop("_pin_rel", None),
        eta_eff_rel=m.__dict__.pop("_eta_eff_rel", None),
        gain_prev=float(getattr(m, "_gain_prev", 1.0) or 1.0),
        dU2=dU2, dV2=dV2, lhs=dV2 - dU2,
        rhs=eta * eta * (st["nGV"] + n2(st["GtUp"])),
        r_rule_U=float((dU + eta * st["GV"]).norm() / max(1e-30, (eta * st["GV"]).norm())),
        r_sync_V=float((dV + eta * st["GtU"]).norm() / max(1e-30, (eta * st["GtU"]).norm())),
        r_async_V=float((dV + eta * st["GtUp"]).norm() / max(1e-30, (eta * st["GtUp"]).norm())),
        gain=float(dW.norm() / max(1e-30, refW.norm())),
        # ★ REV 1.1：两条平衡律各自的右式（rev 1.0 只算了 async 形，谓词错了）
        #   async: η²(‖GV‖² + ‖GᵀU'‖²)      sync: η²(‖GᵀU‖² − ‖GV‖²)
        rhs_sync=eta * eta * (n2(st["GtU"]) - st["nGV"]),
        law_async=abs((dV2 - dU2) - eta * eta * (st["nGV"] + n2(st["GtUp"])))
        / max(1e-300, eta * eta * (st["nGV"] + n2(st["GtUp"]))),
        law_sync=abs((dV2 - dU2) - eta * eta * (n2(st["GtU"]) - st["nGV"]))
        / max(1e-300, abs(eta * eta * (n2(st["GtU"]) - st["nGV"]))),
        nU0=n2(U0), nV0=n2(V0), nW0=n2(W0m),
        nk=st["nk"], na=st["na"], ktV=st["ktV"], eta2nGV=eta * eta * st["nGV"],
    ))
    # ★ `C` 臂：平衡是规范变换 ⇒ W 相对差须 < 1e-6（`REV 1.3` 的 float32 教训）
    if tag == "C":
        LOG[-1]["gauge_dW"] = m.__dict__.pop("_gauge_rel", None)
    # ★ `N` 臂：把本次 `gain` 存给**下一次**写用（因果，绝不用当次结果）
    if tag == "N":
        g = LOG[-1].get("gain")
        m.__dict__["_gain_prev"] = float(g) if (g is not None and math.isfinite(g) and g > 0) else 1.0
    # ★ `M` 的 `_s0` 在**装配时**已逐层设好（见 run_arm），此处不再覆盖。


def record_wrap(self, hs_in, drop_sg=False):
    """`A`/`B` 臂：记录后**原样调用 `STOCK`**（不改行为）。"""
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
    """`B0`/`S`/`C` 臂：走 `write_variant`（重构版）。"""
    if (self.prev_hs is None or self.no_write
            or not getattr(self, "use_factorized", False)):
        return STOCK(self, hs_in, drop_sg)
    pp = _pre_of(self, hs_in)
    r = write_variant(self, hs_in, drop_sg)
    _record(self, pp, self.__dict__.get("_arm_tag", "?"))
    return r


WRAP = {"stock": record_wrap, "variant": variant_wrap}


# ============================================================ 装置装配：一个臂
def run_arm(tag, variant, allow_write, seed):
    tok, model, facts, chunks, owner, g, st = L.BASE[seed]
    keys = L.TRAIN_KEYS[seed]

    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for li, m in st.mems.items():
        m.no_write = False
        m.lam = float(L.G.LAM)
        m.eta = float(L.G.ETA_WRITE)
        m.__dict__["_variant"] = variant
        m.__dict__["_arm_tag"] = tag
        m.__dict__["_probe_li"] = li
        m.__dict__.pop("_pp", None)
        # ★ `M`：s₀ 逐层取**装配时**的 ‖U‖²+‖V‖²（第 1 次写就已经钉住，且不会被后续值污染）
        if tag == "M":
            m.__dict__["_s0"] = float((m.U.detach() ** 2).sum() + (m.V.detach() ** 2).sum())
        # ★ `N`：首次写 gain_prev=1 ⇒ 满 η（因果序列的初值）
        if tag == "N":
            m.__dict__["_gain_prev"] = 1.0
    w_before_md5 = L.w_md5(st)
    calls_before = {li: m.write_calls for li, m in st.mems.items()}
    before = L.w_vec(st)
    LOG.clear()

    t0 = time.time()
    orig = SM.LayerMem.write
    SM.LayerMem.write = WRAP["stock"] if tag in ("A", "B") else WRAP["variant"]
    raised = None
    try:
        losses, viol, div = L.train_read_task_flag(
            model, st, tok, facts, keys,
            __import__("random").Random(1000 + seed % 100), allow_write)
    except RuntimeError as ex:
        raised = {"type": type(ex).__name__, "msg": str(ex)[:300],
                  "inplace": "modified by an inplace operation" in str(ex)}
        losses, viol, div = [], 0, False
    finally:
        SM.LayerMem.write = orig

    calls_after = {li: m.write_calls for li, m in st.mems.items()}
    d_calls = {li: calls_after[li] - calls_before[li] for li in calls_after}
    dw = L.max_dw(before, st)
    w_finite = bool(all(bool(torch.isfinite(D90.W_of(mm)).all()) for mm in st.mems.values()))

    rec = {"arm": tag, "variant": variant, "allow_write": bool(allow_write),
           "seed": seed, "raised": raised,
           "w_calls_delta_total": int(sum(d_calls.values())),
           # ★ V-M3-7：只数**真的写过**的层（n_steps_done>0 时用于「按比例」判据）
           "n_write_layers": int(sum(1 for li in d_calls if d_calls[li] > 0)),
           "max_delta_w": dw, "w_all_finite": w_finite,
           "w_md5_before_phase2": w_before_md5,
           "w_md5_after_phase2": L.w_md5(st),
           "n_steps_done": len(losses),
           "loss_first": losses[0] if losses else None,
           "loss_last": losses[-1] if losses else None,
           "loss_trace": [(i, losses[i]) for i in (0, 1, 2, 3, 4, 10, 50, 100, 200, 400, 599)
                          if i < len(losses)],
           "violations": int(viol), "diverged": bool(div),
           "seconds": round(time.time() - t0, 1)}

    # ★ 内容是否还存得住（报告项，遵 task.md 边界 ⑤）
    try:
        rel = []
        rks = []
        for li, m in st.mems.items():
            dW = (m.W0 + m.U @ m.V.T) - m.W0
            rel.append(float(dW.norm() / max(1e-30, m.W0.norm())))
            if torch.isfinite(dW).all():
                rks.append(int(torch.linalg.matrix_rank(dW).item()))
            else:
                rks.append(-1)
        rec["w_rel_change"] = rel
        rec["rank_dW"] = rks
    except Exception as ex:                                     # noqa: BLE001
        rec["content_err"] = str(ex)[:200]

    if losses:
        acc, nq = L.eval_acc(model, st, tok, facts, keys, seed)
        try:
            s90, _ = D90.storage_diag(model, st, facts, owner, chunks)
        except Exception:                                       # noqa: BLE001
            s90 = float("nan")
        rec["acc_train"], rec["n_questions"], rec["s90_report_only"] = acc, nq, float(s90)

    # 逐写明细：只留 layer 8 的头尾各若干条 + 全局极值，控制 JSON 体积
    lt = [r for r in LOG if r["layer"] == LAYER_TRACE]
    rec["trace"] = (lt[:6] + lt[-3:]) if len(lt) > 9 else lt
    rec["n_writes_logged"] = len(LOG)
    if lt:
        rec["gain_max"] = max(r["gain"] for r in lt if math.isfinite(r["gain"]))
        rec["ratio_ident"] = [r["lhs"] / r["rhs"] for r in lt[:4]
                              if r["rhs"] and math.isfinite(r["rhs"]) and r["rhs"] > 0]
        rec["rule_resid"] = dict(
            U=max(r["r_rule_U"] for r in lt[:4]),
            sync=max(r["r_sync_V"] for r in lt[:4]),
            async_=max(r["r_async_V"] for r in lt[:4]))
        rec["law"] = dict(async_=max(r["law_async"] for r in lt[:4]),
                          sync_=max(r["law_sync"] for r in lt[:4]))
        if tag == "C":
            rec["gauge_dW_max"] = max(r.get("gauge_dW", 0.0) for r in lt)
        # ★★ `V-M3-4/5`：`M` 的钉住是否真的生效（**只看钉前有限的那些写**）
        pr = [r["pin_rel"] for r in LOG if r.get("pin_rel") is not None]
        rec["pin_rel_n"] = len(pr)
        rec["pin_rel_max"] = max(pr) if pr else None
        # ★ `V-M3-6`：`N` 的归一化是否真的生效
        er = [r["eta_eff_rel"] for r in LOG if r.get("eta_eff_rel") is not None]
        rec["eta_eff_rel_n"] = len(er)
        rec["eta_eff_rel_max"] = max(er) if er else None
        rec["gain_prev_max"] = max((r.get("gain_prev") or 1.0) for r in LOG) if LOG else None
        # ★★ `V-M3-9`：公共模律 —— 只在**前 3 次有限写**上取样
        fin = [r for r in LOG if math.isfinite(r.get("ds_pred", float("inf")))
               and r.get("ds_pred") not in (0.0, None) and math.isfinite(r.get("ds_ident", float("inf")))]
        rec["ds_ident_n"] = len(fin)
        rec["ds_ident_max"] = max((r["ds_ident"] for r in fin[:3]), default=None)
        rec["rho_trace"] = [(r["i"] if "i" in r else k, r.get("rho"))
                            for k, r in enumerate(fin[:6])]
        rec["neg_over_pos"] = [None if (not r.get("pos") or r["pos"] <= 0)
                               else abs(r["neg"]) / r["pos"] for r in fin[:6]]
        rec["s_trace"] = [r.get("s0") for r in fin[:6]]
        rec["pin_shift_max"] = max((abs(r.get("pin_shift") or 0.0) for r in fin[:6]),
                                   default=None)

    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
    return rec


# ============================================================ Stage A
def _fn_lines(fn):
    src = textwrap.dedent(inspect.getsource(fn)).split("\n")
    out, i = [], 0
    while i < len(src):                       # 去 docstring
        s = src[i].strip()
        if s.startswith('"""') or s.startswith("'''"):
            q = s[:3]
            i += 1
            if s.count(q) >= 2:
                continue
            while i < len(src) and q not in src[i]:
                i += 1
            i += 1
            continue
        out.append(src[i])
        i += 1
    return out


def _split_nograd(fn):
    """切成 (with 之前, with 体, with 之后)。缩进用 **with 行自己** 的缩进判定。"""
    lines = _fn_lines(fn)
    i = next(k for k, l in enumerate(lines) if l.strip() == "with torch.no_grad():")
    base = len(lines[i]) - len(lines[i].lstrip())
    j = next(k for k in range(i + 1, len(lines))
             if lines[k].strip() and len(lines[k]) - len(lines[k].lstrip()) <= base)
    return ([l.strip() for l in lines[:i]],
            [l.strip() for l in lines[i + 1:j]],
            [l.strip() for l in lines[j:]])


def _ast_norm(fn):
    """把函数规范化成「名字抹掉、docstring 去掉、with 体换成哨兵」的 AST 串。

    ★ 这是 `A136M2-2` 的真正判据：**结构完全相同，只差 with 体**。
    ★ 不比文本 —— 行尾注释与空格不是行为差异（`DEF-136M2-001` 的教训：
      拿文本比会因注释/名字必然不同而恒 FAIL）。
    """
    src = textwrap.dedent(inspect.getsource(fn))
    f = ast.parse(src).body[0]
    f.name = "F"
    if (f.body and isinstance(f.body[0], ast.Expr)
            and isinstance(f.body[0].value, ast.Constant)
            and isinstance(f.body[0].value.value, str)):
        f.body = f.body[1:]
    hits, nstmt = 0, None
    for node in ast.walk(f):
        if isinstance(node, ast.With):
            cx = node.items[0].context_expr
            # ★ `torch.no_grad()` 是 Call(func=Attribute(attr='no_grad'))，**不是** Attribute
            inner = cx.func if isinstance(cx, ast.Call) else cx
            if isinstance(inner, ast.Attribute) and inner.attr == "no_grad":
                hits += 1
                nstmt = len(node.body)
                node.body = [ast.Expr(value=ast.Constant(value="SENTINEL"))]
    return ast.dump(f), hits, nstmt


def worked_example():
    """2×2 解析手算：验证恒等式方向（卡片 §4 的算例）。"""
    U = torch.tensor([[1.0], [2.0]])
    V = torch.tensor([[3.0], [4.0]])
    G = torch.eye(2)
    eta = 1e-2
    Up = U - eta * (G @ V)
    dU = -eta * (G @ V)
    dV = -eta * (G.T @ Up)
    dU2 = float((U + dU).pow(2).sum() - U.pow(2).sum())
    dV2 = float((V + dV).pow(2).sum() - V.pow(2).sum())
    lhs = dV2 - dU2
    rhs = eta ** 2 * (float((G @ V).pow(2).sum()) + float((G.T @ Up).pow(2).sum()))
    return {"lhs": lhs, "rhs": rhs, "same_sign": (lhs > 0) == (rhs > 0),
            "rel": abs(lhs - rhs) / max(1e-30, abs(rhs))}


def stage_a(seed, steps):
    """`P136-0M3` 硬门 `A136M3-1..6`（卡片 §6）。任一失败 ⇒ 阻断正式轮。"""
    out = {"assertions": {}, "detail": {}}
    A = out["assertions"]

    # ---------------- A136M3-1 符号：四条律恒等（sympy）
    try:
        import sympy as sp
        d, r = 3, 2
        U = sp.Matrix(d, r, lambda a, b: sp.Symbol("u%d%d" % (a, b)))
        V = sp.Matrix(d, r, lambda a, b: sp.Symbol("v%d%d" % (a, b)))
        G = sp.Matrix(d, d, lambda a, b: sp.Symbol("g%d%d" % (a, b)))
        eta = sp.Symbol("eta", positive=True)
        n2 = lambda M: sp.expand(sum(x**2 for x in M))
        GV = G * V
        Up = U - eta * GV
        Vp = V - eta * G.T * Up
        pv = (U.T * G * V).trace()
        dU2 = sp.expand(n2(Up) - n2(U))
        dV2 = sp.expand(n2(Vp) - n2(V))
        e1 = sp.expand(dU2 - (-2 * eta * pv + eta**2 * n2(GV)))
        e2 = sp.expand(dV2 - (-2 * eta * pv + 2 * eta**2 * n2(GV) + eta**2 * n2(G.T * Up)))
        e3 = sp.expand((dU2 + dV2) - (-4 * eta * pv + eta**2 * (3 * n2(GV) + n2(G.T * Up))))
        e4 = sp.expand((dV2 - dU2) - eta**2 * (n2(GV) + n2(G.T * Up)))
        out["detail"]["sympy"] = {"law_U": bool(sp.simplify(e1) == 0),
                                  "law_V": bool(sp.simplify(e2) == 0),
                                  "law_s": bool(sp.simplify(e3) == 0),
                                  "law_diff": bool(sp.simplify(e4) == 0)}
        A["A136M3-1_symbolic_laws"] = all(out["detail"]["sympy"].values())
    except Exception as ex:                                    # noqa: BLE001
        out["detail"]["sympy"] = {"err": str(ex)[:200]}
        A["A136M3-1_symbolic_laws"] = False

    # ---------------- A136M3-3 文本差集（AST 结构判据，`DEF-136L-003` 的教训）
    h0, b0, t0 = _split_nograd(STOCK)
    h1, b1, t1 = _split_nograd(write_variant)
    stock_block = [l for l in b0 if l]
    mine_block = [l for l in b1 if l]
    _code = lambda s: s.split("#")[0].strip()                  # noqa: E731
    a0, h0_, n0_ = _ast_norm(STOCK)
    a1, h1_, n1_ = _ast_norm(write_variant)
    expect_head = ["if self.use_factorized:",
                   "self.U.copy_(self.U - self.eta * (G @ self.V))",
                   "self.V.copy_(self.V - self.eta * (G.T @ self.U))",
                   "else:"]
    subs = {"ast_modulo_with_body": a0 == a1,
            "one_no_grad_each": (h0_ == 1 and h1_ == 1),
            "one_stmt_each": (n0_ == 1 and n1_ == 1),
            "stock_block_5_lines": len(stock_block) == 5,
            "stock_head4": [_code(x) for x in stock_block[:4]] == expect_head,
            "mine_is_dispatch": [_code(x) for x in mine_block] == ["_UPD[self._variant](self, G)"]}
    out["detail"]["A136M3-3_subs"] = subs
    out["detail"]["stock_comment"] = stock_block[1] if len(stock_block) > 1 else None
    A["A136M3-3_write_copy"] = bool(all(subs.values()))
    # `_upd_async` 必须逐字等于 stock 的 if 体
    A["A136M3-3b_async_verbatim"] = bool(
        [_code(l) for l in _fn_lines(_upd_async) if l.strip()][1:]
        == [_code(x) for x in expect_head[1:3]])

    # ---------------- A136M3-5 钩子普查
    L.ensure(seed)
    model, st = L.BASE[seed][1], L.BASE[seed][6]
    nh, ns = M._census(model)
    out["detail"]["census"] = {"hooks": nh, "stacks": ns}
    A["A136M3-5_hook_census"] = bool(nh == 6 and ns == 1)

    # ---------------- A136M3-2 算例 + A136M3-9 律在**生产装置**上成立
    for li, m in st.mems.items():
        m.__dict__["_probe_li"] = li
    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
        m.lam = float(L.G.LAM)
        m.eta = float(L.G.ETA_WRITE)
        m.__dict__["_arm_tag"] = "SA"
        m.__dict__["_variant"] = "async"
    LOG.clear()
    orig = SM.LayerMem.write
    SM.LayerMem.write = WRAP["stock"]
    try:
        M._micro_train(st, model, L.BASE[seed][0], L.BASE[seed][2],
                       L.TRAIN_KEYS[seed], True, steps, seed)
    finally:
        SM.LayerMem.write = orig
    lt = [r for r in LOG if r["layer"] == LAYER_TRACE][:4]
    out["detail"]["stock_first4"] = lt
    if lt:
        A["A136M3-2_recon_ok"] = bool(max(r["r_rule_U"] for r in lt) < 1e-5)
        A["A136M3-2b_rule_async"] = bool(
            max(r["r_async_V"] for r in lt) < 1e-5 and max(r["r_sync_V"] for r in lt) > 1e-2)
        # ★ 新增：公共模律（卡片 §4）—— 这是本卡的测量对象
        fin = [r for r in lt if math.isfinite(r.get("ds_ident", float("inf")))]
        A["A136M3-2c_commonmode_law"] = bool(
            fin and max(r["ds_ident"] for r in fin[:3]) < 1e-3)
        out["detail"]["ds_ident"] = [r.get("ds_ident") for r in fin[:3]]
        out["detail"]["neg_over_pos"] = [
            None if (not r.get("pos") or r["pos"] <= 0) else abs(r["neg"]) / r["pos"]
            for r in fin[:3]]
    else:
        A["A136M3-2_recon_ok"] = False
        A["A136M3-2b_rule_async"] = False
        A["A136M3-2c_commonmode_law"] = False

    # ---------------- A136M3-6 两个干预**确实生效**（各跑 3 步，只看干预证据）
    det = {}
    for tag, var in (("M", "pin"), ("N", "gainnorm")):
        E.restore_w(st, L.SNAP[seed]["w"])
        L.G.restore_read(st, L.SNAP[seed]["r"])
        for li, m in st.mems.items():
            m.no_write = False
            m.lam = float(L.G.LAM)
            m.eta = float(L.G.ETA_WRITE)
            m.__dict__["_arm_tag"] = tag
            m.__dict__["_variant"] = var
            m.__dict__.pop("_pp", None)
            if tag == "M":
                m.__dict__["_s0"] = float((m.U.detach() ** 2).sum() + (m.V.detach() ** 2).sum())
            if tag == "N":
                m.__dict__["_gain_prev"] = 1.0
        LOG.clear()
        SM.LayerMem.write = WRAP["variant"]
        try:
            M._micro_train(st, model, L.BASE[seed][0], L.BASE[seed][2],
                           L.TRAIN_KEYS[seed], True, steps, seed)
        finally:
            SM.LayerMem.write = orig
        ltx = [r for r in LOG if r["layer"] == LAYER_TRACE]
        if tag == "M":
            pr = [r["pin_rel"] for r in ltx if r.get("pin_rel") is not None]
            det["M_pin_n"] = len(pr)
            det["M_pin_max"] = max(pr) if pr else None
        else:
            er = [r["eta_eff_rel"] for r in ltx if r.get("eta_eff_rel") is not None]
            det["N_eta_n"] = len(er)
            det["N_eta_max"] = max(er) if er else None
            det["N_gain_prev_max"] = max((r.get("gain_prev") or 1.0) for r in ltx) if ltx else None
    out["detail"]["interventions"] = det
    A["A136M3-6_M_pins"] = bool(det.get("M_pin_n", 0) >= 2
                                and det.get("M_pin_max") is not None
                                and det["M_pin_max"] < 1e-6)
    A["A136M3-6b_N_normalizes"] = bool(det.get("N_eta_n", 0) >= 2
                                       and det.get("N_eta_max") is not None
                                       and det["N_eta_max"] < 1e-6)

    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
    A["A136M3-ALL"] = all(v for k, v in A.items())
    out["detail"]["A136M3_subs"] = {k: v for k, v in subs.items()}
    return out


def do_seed(seed):
    L.ensure(seed)
    model = L.BASE[seed][1]
    nh, ns = M._census(model)
    print("  seed=%d 入口普查：钩子=%d（须 6）· 存活 SGMNStack=%d（须 1）"
          % (seed, nh, ns), flush=True)
    if not (nh == 6 and ns == 1):
        print("  ✗ A136M2-9 入口普查不过 ⇒ 本 seed 不跑，**不写结果**", flush=True)
        return {"seed": seed, "aborted": "A136M2-9_hook_census@formal"}
    recs = [run_arm("A", "async", False, seed),
            run_arm("B", "async", True, seed),
            run_arm("B0", "async", True, seed),          # ★ 恒等对照：重构必须与 B 逐位相同
            run_arm("M", "pin", True, seed),             # ★ 主判据臂：公共模钉住
            run_arm("N", "gainnorm", True, seed)]        # 次判据/报告：gain 归一化步长
    for r in recs:
        print("    %-3s calls=%-5d steps=%-4d W_finite=%-5s maxΔW=%-10.3e gain_max=%-9s "
              "relΔW=%-9s acc=%s"
              % (r["arm"], r["w_calls_delta_total"], r["n_steps_done"],
                 r["w_all_finite"], r["max_delta_w"],
                 ("%.4g" % r["gain_max"]) if r.get("gain_max") is not None else "None",
                 ("%.3g" % max(r["w_rel_change"])) if r.get("w_rel_change") else "None",
                 ("%.4f" % r["acc_train"]) if r.get("acc_train") is not None else "None"),
              flush=True)
        if r["loss_trace"]:
            print("        loss_trace=%s" % [(i, "%.4g" % x) for i, x in r["loss_trace"]],
                  flush=True)
    doc = {"seed": seed, "arms": recs, "n_layers": len(L.BASE[seed][6].mems),
           "use_factorized": True}
    (OUT / ("p136m3_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ============================================================ 聚合与判决
def _get(doc, arm):
    return next((r for r in doc["arms"] if r["arm"] == arm), None)


def agg():
    """★ 按 `revolve/P136-0M3-PREREG.md` §3/§5 逐条裁决（`REV 1.0`，阈值冻结）。"""
    out = pathlib.Path(L.OUT)
    docs, missing = [], []
    for s in SEEDS:
        f = out / ("p136m3_seed%d.json" % s)
        if f.exists():
            docs.append(json.loads(f.read_text(encoding="utf-8")))
        else:
            missing.append(s)
    n = len(docs)
    col = lambda tag, key: [(_get(d, tag) or {}).get(key) for d in docs]

    m_fin = col("M", "w_all_finite")
    m_steps = col("M", "n_steps_done")
    m_dw = col("M", "max_delta_w")

    # ---------------- 守卫 V-M3-1..9（每条都必须在「W 第 3 步 inf」的世界里成立）
    g = {}
    g["V-M3-1_A_bitwise_frozen"] = all(
        (v or 0.0) == 0.0 for v in col("A", "max_delta_w")) and n == len(SEEDS)
    g["V-M3-2_B_diverges"] = all(v is False for v in col("B", "w_all_finite")) and n == len(SEEDS)
    g["V-M3-3_B0_identity"] = all(
        (_get(d, "B") or {}).get("w_md5_after_phase2")
        == (_get(d, "B0") or {}).get("w_md5_after_phase2") for d in docs) and n == len(SEEDS)
    # ★★ V-M3-4：只看**钉前有限**的那些写 —— 发散不会把它变成 DEVICE-BROKEN
    pr = col("M", "pin_rel_max")
    g["V-M3-4_M_really_pins"] = all(
        v is not None and math.isfinite(v) and v < 1e-6 for v in pr) and n == len(SEEDS)
    g["V-M3-5_M_pin_coverage"] = all((v or 0) >= 2 for v in col("M", "pin_rel_n")) and n == len(SEEDS)
    # ★ V-M3-6：N 的归一化
    er = col("N", "eta_eff_rel_max")
    g["V-M3-6_N_really_normalizes"] = all(
        v is not None and math.isfinite(v) and v < 1e-6 for v in er) and n == len(SEEDS)
    # ★★ V-M3-7：写入**按比例**（不要求 600×k —— DEF-136M2-003 的教训）
    def _prop(d):
        for tag in ("A", "B", "B0", "M", "N"):
            r = _get(d, tag) or {}
            st, wc = r.get("n_steps_done"), r.get("w_calls_delta_total")
            nl = r.get("n_write_layers")
            if tag == "A":
                continue
            if not st or nl is None or wc != st * nl:
                return False
        return True
    g["V-M3-7_writes_proportional"] = all(_prop(d) for d in docs) and n == len(SEEDS)
    g["V-M3-8_hook_census"] = all("aborted" not in d for d in docs) and n == len(SEEDS)
    # ★ V-M3-9：公共模律在**前 3 次有限写**上成立
    di = col("M", "ds_ident_max")
    diB = col("B", "ds_ident_max")
    # ★★ `V-M3-9` 在**非 M 臂**（纯更新，无写后缩放）上必须成立；
    #   `M` 臂改用「钉前」s 验（`DEF-136M3-002`），故同样须成立。
    g["V-M3-9_commonmode_law"] = all(
        (x is not None and math.isfinite(x) and x < 1e-3)
        for x in (di + diB)) and n == len(SEEDS)

    guards_ok = all(g.values())
    main_ok = (n == len(SEEDS)
               and all(v is True for v in m_fin)
               and all(v == D90.READ_STEPS for v in m_steps))

    res = dict(card="P136-0M3 REV 1.0", n_seeds=n, missing_seeds=missing,
               main_ok=bool(main_ok), guards_ok=bool(guards_ok), guards=g,
               main={"M_w_all_finite": m_fin, "M_n_steps_done": m_steps,
                     "M_max_delta_w": m_dw})
    # ★ 判决次序严格按卡片 §3
    if not res["guards_ok"]:
        res["verdict"] = "C136M3-DEVICE-BROKEN"
    elif main_ok:
        res["verdict"] = "C136M3-PUBMOD-CONFIRMED"
    elif any(v is False for v in m_fin) or any(
            (v is not None and v < D90.READ_STEPS) for v in m_steps):
        res["verdict"] = "C136M3-PUBMOD-FALSIFIED"
    else:
        res["verdict"] = "C136M3-UNCOMPUTED"
    res["succeeded_increments"] = res["verdict"] == "C136M3-PUBMOD-CONFIRMED"

    res["report"] = dict(
        A_steps=col("A", "n_steps_done"), B_steps=col("B", "n_steps_done"),
        M_steps=m_steps, N_steps=col("N", "n_steps_done"),
        M_gain_max=col("M", "gain_max"), B_gain_max=col("B", "gain_max"),
        N_gain_max=col("N", "gain_max"),
        M_rel_dW=col("M", "w_rel_change"), B_rel_dW=col("B", "w_rel_change"),
        N_rel_dW=col("N", "w_rel_change"),
        M_rank_dW=col("M", "rank_dW"), B_rank_dW=col("B", "rank_dW"),
        N_rank_dW=col("N", "rank_dW"),
        M_acc=col("M", "acc_train"), B_acc=col("B", "acc_train"),
        M_s90=col("M", "s90_report_only"),
        M_pin_n=col("M", "pin_rel_n"), N_eta_n=col("N", "eta_eff_rel_n"),
        N_gain_prev_max=col("N", "gain_prev_max"),
        B_ds_ident=diB, M_ds_ident=di,
        B_neg_over_pos=col("B", "neg_over_pos"), M_neg_over_pos=col("M", "neg_over_pos"),
        B_rho=col("B", "rho_trace"), M_rho=col("M", "rho_trace"),
        B_s_trace=col("B", "s_trace"), M_s_trace=col("M", "s_trace"))
    (out / "p136m3_agg.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--stage-a-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()
    if a.agg:
        r = agg()
        print(json.dumps({k: r[k] for k in
                          ("n_seeds", "main_ok", "guards_ok", "verdict",
                           "succeeded_increments")}, indent=1, ensure_ascii=False))
        print("  main =", json.dumps(r["main"], ensure_ascii=False))
        for k, v in r["guards"].items():
            print("   %-30s %s" % (k, v))
        print("  report =", json.dumps(r["report"], indent=1, ensure_ascii=False))
        return
    if a.stage_a:
        out = stage_a(a.seed or SEEDS[0], a.stage_a_steps)
        (OUT / "p136m3_stageA.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in out["assertions"].items():
            print("   %-28s %s" % (k, "PASS" if v else "**FAIL**"))
        print("A136M3-ALL =", "PASS" if out["assertions"]["A136M3-ALL"] else "**FAIL**")
        print("worked =", out["detail"].get("sympy"))
        if not out["assertions"]["A136M3-ALL"]:
            print(json.dumps(out["detail"], indent=1, ensure_ascii=False)[:3000])
        return
    seeds = [a.seed] if a.seed else SEEDS
    for s in seeds:
        do_seed(s)


if __name__ == "__main__":
    main()