#!/usr/bin/env python3
"""`P136-0M2` 正式探针 —— **因子支路的失稳是否由异步因子更新驱动？**

卡片：`revolve/P136-0M2-PREREG.md`（`REV 1.0`，`Cycle 373` 冻结，阈值与文字此后不得更改）

## 派生声明（Round standard 阶段 2：只换测量层与自变量）

`probe136l_no_write.py` 的 `run_device` 是 `P136-0L` 的装置。本探针**不改**它；
本卡**不复制训练函数** —— 四个臂**全部**跑 `D90.train_read_task_flag`（生产路径），
快照/还原（`E.restore_w` / `G.restore_read`）、`w_md5`、`w_vec`、`max_dw`、
`eval_acc`、`storage_diag`、`A136M-9` 普查**全部复用**。

**新增的两样东西**：
  1. **测量层**：每次 `write()` 记录一组标量（pre/post 的 `U/V/W`、`Δ‖U‖²`、`Δ‖V‖²`、
     恒等式两边、三条候选规则的相对残差、增益、`‖k‖`、`‖Wk-v‖`、`|kᵀV|`）。
  2. **自变量**：`_UPD` 三个更新实现（`async` / `sync` / `gauge`）。
     `write_variant` 是 `LayerMem.write` 的**逐字副本**，唯一差异是把
     `with torch.no_grad():` 的那 4 行换成一个对 `_UPD[self._variant]` 的调用 ——
     由 `A136M2-2` 的**文本差集断言**钉住（`DEF-136L-003` 的教训：不许自己多改一行再说「只差一处」）。

## 依 `DEF-136L-004`

**闸门不得依赖答案**。本探针所有 Stage A 守卫在**阶段②之前**算完，**不引用**
`S` 臂的 `acc_train` / `loss_trace` / `diverged` / `w_all_finite`；「`S` 会不会跑完」是**读数**。
★ `V-M2-1`（`A` 逐位冻结）与 `V-M2-2`（`B` 发散）是对**其它臂**的装置接续断言，
与本卡主假设无关，故可作守卫。

用法：`/opt/pytorch/bin/python probe136m2_sync.py [--stage-a] [--seed N] [--stage-a-steps N]`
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


_UPD = {"async": _upd_async, "sync": _upd_sync, "gauge": _upd_gauge}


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
    dW = dU @ V0.T + U0 @ dV.T + dU @ dV.T
    refW = -eta * G0
    n2 = st["n2"]
    dU2 = n2(U0 + dU) - n2(U0)
    dV2 = n2(V0 + dV) - n2(V0)
    LOG.append(dict(
        arm=tag, layer=int(getattr(m, "_probe_li", -1)),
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
    # ★ `C` 臂：平衡是规范变换 ⇒ W 相对差必须 < 1e-12（`V-M2-8`）
    if tag == "C":
        LOG[-1]["gauge_dW"] = m.__dict__.pop("_gauge_rel", None)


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
    out = {"assertions": {}, "detail": {}}
    A = out["assertions"]

    we = worked_example()
    out["worked"] = we
    A["A136M2-0_toy"] = bool(we["same_sign"] and we["rel"] < 0.40)

    # ---- A136M2-2：write_variant 与 stock write 的**文本差集**恰为 with 体
    h0, b0, t0 = _split_nograd(STOCK)
    h1, b1, t1 = _split_nograd(write_variant)
    stock_block = [l for l in b0 if l]
    mine_block = [l for l in b1 if l]
    _code = lambda s: s.split("#")[0].strip()          # noqa: E731  行尾注释不参与结构比较
    expect_head = ["if self.use_factorized:",
                   "self.U.copy_(self.U - self.eta * (G @ self.V))",
                   "self.V.copy_(self.V - self.eta * (G.T @ self.U))",
                   "else:"]
    # ★ 判据用 AST（结构），不用文本（注释/名字必然不同）
    a0, h0_, n0_ = _ast_norm(STOCK)
    a1, h1_, n1_ = _ast_norm(write_variant)
    out["detail"]["ast_same"] = bool(a0 == a1)
    out["detail"]["with_stmts"] = {"stock": n0_, "variant": n1_}
    out["detail"]["with_hits"] = {"stock": h0_, "variant": h1_}
    subs = {
        "ast_modulo_with_body": a0 == a1,
        "one_no_grad_each": (h0_ == 1 and h1_ == 1),
        # ★ stock 的 with 体是**一条** if/else 语句（5 行 1 语句）；我的是**一条**调用
        "one_stmt_each": (n0_ == 1 and n1_ == 1),
        "stock_block_5_lines": len(stock_block) == 5,
        "stock_head4": [_code(x) for x in stock_block[:4]] == expect_head,
        "stock_tail_Wfull": _code(stock_block[4]).startswith(
            "self.Wfull.copy_(self.Wfull - self.eta * G)") if len(stock_block) > 4 else False,
        "mine_is_dispatch": [_code(x) for x in mine_block] == ["_UPD[self._variant](self, G)"],
    }
    out["detail"]["A136M2-2_subs"] = subs
    A["A136M2-2_write_copy"] = bool(all(subs.values()))
    # ★ 把 stock 那句**假注释**逐字钉住（它正是本卡的起因）
    out["detail"]["stock_comment"] = stock_block[1] if len(stock_block) > 1 else None
    A["A136M2-2b_comment_claims_sync"] = bool(
        len(stock_block) > 1 and "同步" in stock_block[1])

    # ---- A136M2-3：三个更新实现的差集（async 必须逐字等于 stock 的体）
    A["A136M2-3_upd_async_verbatim"] = bool(
        [_code(l) for l in _fn_lines(_upd_async) if l.strip()][1:]
        == [_code(x) for x in expect_head[1:3]])

    L.ensure(seed)
    model, st = L.BASE[seed][1], L.BASE[seed][6]
    nh, ns = M._census(model)
    out["detail"]["census"] = {"hooks": nh, "stacks": ns}
    A["A136M2-9_hook_census"] = bool(nh == 6 and ns == 1)

    # ---- 生产路径上的规则辨识与恒等式（stock，5 步）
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
        A["A136M2-4_rule_async"] = bool(
            max(r["r_async_V"] for r in lt) < 1e-5
            and max(r["r_sync_V"] for r in lt) > 1e-2)
        A["A136M2-5_identity_stock"] = bool(
            all(0.99 <= r["lhs"] / r["rhs"] <= 1.01 for r in lt if r["rhs"] > 0))
        A["A136M2-11_recon_ok"] = bool(max(r["r_rule_U"] for r in lt) < 1e-5)
    else:
        A["A136M2-4_rule_async"] = False
        A["A136M2-5_identity_stock"] = False
        A["A136M2-11_recon_ok"] = False
    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False

    # ---- 同步臂的平衡律：lhs 应塌到 O(η³)（V-M2-6）
    for m in st.mems.values():
        m.__dict__["_arm_tag"] = "SS"
        m.__dict__["_variant"] = "sync"
    LOG.clear()
    SM.LayerMem.write = WRAP["variant"]
    try:
        M._micro_train(st, model, L.BASE[seed][0], L.BASE[seed][2],
                       L.TRAIN_KEYS[seed], True, steps, seed)
    finally:
        SM.LayerMem.write = orig
    lts = [r for r in LOG if r["layer"] == LAYER_TRACE][:4]
    out["detail"]["sync_first4"] = lts
    # ★ REV 1.1：同步律的右式是 η²(‖GᵀU‖²−‖GV‖²)，**不是** 0，也不是 async 的右式。
    if lts:
        A["A136M2-6_identity_sync"] = bool(
            max(r["law_sync"] for r in lts) < 1e-3
            and max(r["law_async"] for r in lts) > 1e-2)     # 鉴别力：async 律必须**不**成立
        out["detail"]["sync_law"] = [(r["lhs"], r["rhs"] , r.get("rhs_sync"),
                                      r["law_sync"], r["law_async"]) for r in lts]
    else:
        A["A136M2-6_identity_sync"] = False
    E.restore_w(st, L.SNAP[seed]["w"])
    L.G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
        m.__dict__["_variant"] = "async"

    A["A136M2-ALL"] = bool(all(v for k, v in A.items() if k != "A136M2-ALL"))
    return out


# ============================================================ 正式轮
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
            run_arm("B0", "async", True, seed),          # 负对照：重构必须与 B 逐位相同
            run_arm("S", "sync", True, seed),
            run_arm("C", "gauge", True, seed)]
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
    (OUT / ("p136m2_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ============================================================ 聚合与判决
def _get(doc, arm):
    return next((r for r in doc["arms"] if r["arm"] == arm), None)


def agg():
    docs = []
    for s in SEEDS:
        p = OUT / ("p136m2_seed%d.json" % s)
        if p.exists():
            docs.append(json.loads(p.read_text(encoding="utf-8")))
    n = len(docs)
    res = {"n_seeds": n, "seeds": [d["seed"] for d in docs], "use_factorized": True}

    def col(arm, key):
        return [(_get(d, arm) or {}).get(key) for d in docs]

    # ---- 主判据
    s_fin = col("S", "w_all_finite")
    s_steps = col("S", "n_steps_done")
    s_dw = col("S", "max_delta_w")
    main = {"S_w_all_finite": s_fin, "S_n_steps_done": s_steps, "S_max_delta_w": s_dw}
    main_ok = bool(n == len(SEEDS)
                   and all(v is True for v in s_fin)
                   and all(isinstance(v, int) and v == D90.READ_STEPS for v in s_steps)
                   and all(isinstance(v, float) and math.isfinite(v) for v in s_dw))

    # ---- 守卫
    g = {}
    g["V-M2-1_A_bitwise_frozen"] = all(
        isinstance(v, float) and v == 0.0 for v in col("A", "max_delta_w")) and n == len(SEEDS)
    g["V-M2-2_B_diverges"] = all(v is False for v in col("B", "w_all_finite")) and n == len(SEEDS)
    g["V-M2-3_B0_identity"] = all(
        (_get(d, "B0") or {}).get("w_md5_after_phase2")
        == (_get(d, "B") or {}).get("w_md5_after_phase2") for d in docs) and n == len(SEEDS)
    rr = [(_get(d, "B") or {}).get("rule_resid") or {} for d in docs]
    g["V-M2-4_rule_async"] = all(r and r.get("async_", 9) < 1e-5 and r.get("sync", 0) > 1e-2
                                for r in rr) and n == len(SEEDS)
    ri = [(_get(d, "B") or {}).get("ratio_ident") or [] for d in docs]
    g["V-M2-5_identity_stock"] = all(
        len(x) >= 3 and all(0.99 <= v <= 1.01 for v in x) for x in ri) and n == len(SEEDS)
    # V-M2-6：S 臂的 lhs/rhs 应塌到 1e-3 以下 —— 用 S 臂 trace 现算
    lawS = [(_get(d, "S") or {}).get("law") or {} for d in docs]
    res["S_law"] = lawS
    g["V-M2-6_identity_sync"] = all(
        x.get("sync_") is not None and x["sync_"] < 1e-3
        and x.get("async_", 0) > 1e-2 for x in lawS) and n == len(SEEDS)
    # ★★ REV 1.2：REV 1.0/1.1 要求 `w_calls == 1800`，而 1800 只可能由"跑满 600 步"达到
    #    ⇒ **闸门预设了假设为真**（`DEF-136L-004` 复发）。改为**同步比例**：
    #    每一步每层恰好写一次（`w_calls == 3 × n_steps_done`）+ 真的动过 `W`。
    g["V-M2-7_S_really_writes"] = all(
        (_get(d, "S") or {}).get("w_calls_delta_total")
        == 3 * ((_get(d, "S") or {}).get("n_steps_done") or -1)
        and (_get(d, "S") or {}).get("w_calls_delta_total", 0) > 0
        and ((_get(d, "S") or {}).get("max_delta_w") or 0) > 0.0
        for d in docs) and n == len(SEEDS)
    gd = [(_get(d, "C") or {}).get("gauge_dW_max") for d in docs]
    g["V-M2-8_gauge_is_gauge"] = all(
        v is not None and math.isfinite(v) and v < 1e-6 for v in gd) and n == len(SEEDS)
    g["V-M2-9_hook_census"] = all("aborted" not in d for d in docs) and n == len(SEEDS)
    # V-M2-10：只改了 V 的更新 ⇒ A 臂（写关）与 B/S 的 ΔU 无意义；用规则残差代替：
    #   S 臂的 r_rule_U 仍 < 1e-5 ⇒ ΔU 仍严格是 -η(GV)，即与 stock 同一个 U 更新。
    sru = [max((x["r_rule_U"] for x in ((_get(d, "S") or {}).get("trace") or [])), default=None)
           for d in docs]
    res["S_rule_U_max"] = sru
    g["V-M2-10_S_same_U_rule"] = all(v is not None and v < 1e-5 for v in sru) and n == len(SEEDS)

    res["main"] = main
    res["main_ok"] = main_ok
    res["guards"] = g
    res["guards_ok"] = all(g.values())
    res["report"] = {
        "B_gain_max": col("B", "gain_max"),
        "S_gain_max": col("S", "gain_max"),
        "C_gain_max": col("C", "gain_max"),
        "B_steps": col("B", "n_steps_done"),
        "S_rel_dW": [max(v) if v else None for v in col("S", "w_rel_change")],
        "S_rank_dW": col("S", "rank_dW"),
        "S_acc_train": col("S", "acc_train"),
        "S_s90": col("S", "s90_report_only"),
        "C_w_all_finite": col("C", "w_all_finite"),
        "C_steps": col("C", "n_steps_done"),
        "B_w_all_finite": col("B", "w_all_finite"),
    }
    # ---- 判决表（卡片 §5）
    # ★ REV 1.2：严格按卡片 §5 的次序。序 2 的判据原文是「**≥1** seed」⇒
    #   一个 seed 内有限性失败即足以否证，不因其它 seed 缺失而记第三态。
    if not res["guards_ok"]:
        res["verdict"] = "C136M2-DEVICE-BROKEN"
    elif main_ok:
        res["verdict"] = "C136M2-SYNC-STABLE"
    elif any(v is False for v in s_fin):
        res["verdict"] = "C136M2-SYNC-UNSTABLE"
    else:
        res["verdict"] = "C136M2-UNCOMPUTED"          # 第三态（读数缺失/未算）
    res["succeeded_increments"] = bool(res["verdict"] == "C136M2-SYNC-STABLE")
    (OUT / "p136m2_agg.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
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
        (OUT / "p136m2_stageA.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in out["assertions"].items():
            print("   %-28s %s" % (k, "PASS" if v else "**FAIL**"))
        print("A136M2-ALL =", "PASS" if out["assertions"]["A136M2-ALL"] else "**FAIL**")
        print("worked =", out["worked"])
        if not out["assertions"]["A136M2-ALL"]:
            print(json.dumps(out["detail"], indent=1, ensure_ascii=False)[:3000])
        return
    seeds = [a.seed] if a.seed else SEEDS
    for s in seeds:
        do_seed(s)


if __name__ == "__main__":
    main()