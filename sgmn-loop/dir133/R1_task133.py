#!/usr/bin/env python3
"""DIR-133 · R1 —— 在**可写制度**下，前向任务收益的瓶颈是不是**写入侧（`E4`）**？

★ 逐字派生：**直接 import** `dir132/R1_task132.py`（它又 import `dir131`→`dir117`→`dir115`/`dir114`/`dir104`/`dir90`）。
  按模块名缓存 ⇒ 同一个 `D90`/`D104`/`P`/`P115`/`P117`/`P131`/`P132` 对象 ⇒ 装置位同（`S133-6` 的结构原因）。
  唯一陷阱：import 会把 `D90.OUT` 指到 `dir132/out`（再上一级是 `dir131/out`），故下方立刻重指回 `dir133/out`。

按卡片 `revolve/DIR-133/DIRECTION_rev133_v11.md`（**rev 1.1 生效**）§10 的允许改动，只有四处：
  ① 新增 `η` 两档（`1e-6` / `1e-5`）与 `MIS_LO` 臂（`rev 1.1`：错值对照落在 `η_LO`）；
  ② `train_ce_writable` 增加可选的**值错配**参数（默认 `None` ⇒ 与 `D-163` 逐字节同路径）；
  ③ 臂集合 `ARMS = ("OFF", "ON_LO", "MIS_LO", "ON_HI")`；
  ④ 新增 `S133-3/10/11/12/14` 的实现（另 `S133-1/2/4/5/6/7/8/9/13/15/16` 按卡片 §8 实现）。

★★ `MIS_LO` 的注入点（本卡唯一的新机制，**不复制 `write()` 的函数体**）：
  `LayerMem.write()` 的两个量来自**两个不同的张量** —— `k` 来自 `self.prev_hs`，`v` 来自形参 `hs_in`
  （`sgmn_module.py` 的 `write()`：`pf = self.prev_hs…`、`hf = hs_in…`）。
  而 `SGMNStack` 的 `fwd_hook` 是 `mem.write(hs_in)` **然后** `mem.cache(hs_in)`
  ⇒ **只替换传给 `write` 的 `hs_in`、不动 `cache` 的入参**，就**只改 `v`、不动 `k`**。
  于是 `MIS_LO` 用一个纯 wrapper：把**上一步**的 `hs_in` 喂给 `write()`
  ⇒ 每个写步写入的是**另一条事实**的值（`k` 仍是当前的）⇒ 与 `ON_HI` 的唯一差别是**内容对不对**。
  ★ 不复制 `write()` 体：复制会引入与 `sgmn_module.py` 的漂移风险（`P135` 族）。
  ★ `hs_in` 的形状随 prompt 长度变化，但 `write()` 内部 `reshape(-1, d)` + `_agg(mean(dim=0))`
    已把它消掉（`k` 走 `prev_hs`，同样处理）⇒ 长度不同无碍。
  ★ 首个写步就已可用：step 0 因 `prev_hs is None` **不写**，但 wrapper 在早退**之前**存下了 step 0 的
    `hs_in` ⇒ step 1 的第一次写用的就是 step 0 那条事实的值 ⇒ **599/599 次写全是错值**（无例外）。
  ★ `write_calls` 仍由原 `write()` 递增 ⇒ `wcΔ` 与真值臂逐位相同（`S133-4` 的前提）。

★★★ `rev 1.1` 的**臂改动**（smoke + `P133-1` 实测逼出来的）：`MIS` 臂从 `@η_HI=1e-5` 移到 **`@η_LO=1e-6`**。
  原因：写**错**值时 `W@k − v` 的误差项**永不收缩**且每步换方向 ⇒ 599 次互相冲突的秩-1 更新
  在 `η=1e-5` 下累积发散（实测 283 步、`loss→nan`、`nfin=0/18`）；`η=1e-6` 下 600/600 存活。
  ⇒ **`η_HI` 是「一致写入」的稳定上限，不是「冲突写入」的上限**。
  ⇒ 内容性归因**只能**在 `η_LO` 做（`MIS_LO` vs `ON_LO`，同 `η`、同 `wcΔ`）；
     `ON_HI` 达标但 `ON_LO` 不达标时记 `C133-NONCONTENT-UNVERIFIABLE`（**测量能力边界**，不是结论）。

★ 计算全在 **CPU float64**（线性代数只此一处）；cuda 只留给 LM 前向（用户硬规矩）。
"""

import argparse
import json
import math
import pathlib
import random
import re
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
# ★ 必须把 dir132 也放进 sys.path：`import R1_task132` 才能解析（它再把 dir131/dir90/104/114/115/117 加进来）。
for _p in (_ROOT, _ROOT / "dir132", _ROOT / "dir133"):
    sys.path.insert(0, str(_p))

import R1_task132 as P132           # noqa: E402  （它已把 dir131/dir90/104/114/115/117 放进 sys.path）

P131 = P132.P131
D90 = P131.D90
D104 = P131.D104
P = P131.P                          # = R1_task114（含 train_both / set_grad_gamma / params_nogamma）
P115 = P131.P115
P117 = P131.P117

OUT = _HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                       # ★ import 会把 OUT 指到 dir132/out，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.0 §4.4）
MULT = P131.MULT                                            # 9 点，与 D-147/D-148 逐点相同
GAMMA_TR = P131.GAMMA_TR                                    # 1e-3
SEEDS = P131.SEEDS                                          # 3 个，与 D-147/D-148 同一组
N_ITEM = P131.N_ITEM                                        # 48
PRIOR_N = P131.PRIOR_N                                      # 17（否证线）
DOSE = P131.DOSE                                            # 600
T_STAR = 24                                                 # 主判阈值（继承 D-163，一数未改）
TH_ATTR = 34                                                # 归因线（= 2×prior，继承 D-163）
JUDGE_MULT = 10000                                          # 主判点（与 D-163 同一个）
E_STAR_ARCHIVED = 0.42511576414108276                       # 16 值嵌入范数均值（归档）
ALPHA_PAIR = 0.001                                          # 配对符号检验水平（继承 D-163）
REL_TOL = P131.REL_TOL                                      # 1e-6
REF117 = _ROOT / "dir117" / "out" / "stage_formal.json"      # S133-1 的装置接续基准
REF132 = _ROOT / "dir132" / "out" / "stage_stageA.json"      # S133-2 的逐 seed 复现基准


def card_path():
    """本卡**最高 rev** 的卡片路径（自动，不硬编码 ⇒ 升 rev 时不必改代码）。

    ★ `rev 1.2`（缺陷①）：`S133-2` 原先只比 `dir132` 的 JSON、**从不看卡片字面**
      ⇒ 卡片把 `mult=1e5` 列（`[8,11,10]`）误标成 `1e4` 时守卫照样 PASS。
      新增 `S133-2b` 让它**同时**核卡片字面，而字面从卡片里的 `s133-2-literal`
      机器可读块取（体例同 `CARD-CHECKLIST.md` 的 `k27-judge` 块）。
    """
    ds = sorted((_ROOT / "revolve" / "DIR-133").glob("DIRECTION_rev133_v*.md"))
    def _rev(p):
        m = re.search(r"_v(\d+)\.md$", p.name)
        return int(m.group(1)) if m else -1
    ds = [p for p in ds if _rev(p) >= 0]
    return max(ds, key=_rev) if ds else None


def card_literal_s133_2():
    """从卡片 `s133-2-literal` 块取 3 个整数；缺失/格式不对 ⇒ `None`（⇒ 处兵必须红）。"""
    p = card_path()
    if p is None or not p.exists():
        return None, "卡片未找到"
    txt = p.read_text(encoding="utf-8")
    m = re.search(r"```s133-2-literal\s*\n(.+?)\n```", txt, re.S)
    if not m:
        return None, f"{p.name} 缺 `s133-2-literal` 机器可读块"
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
    if len(nums) != 3:
        return None, f"`s133-2-literal` 须恰 3 个整数，实得 {nums}"
    return tuple(nums), f"{p.name}"


# ★★ rev 1.2：**单一写入剂量**。`ON_HI` 已删 —— `P133-2` 标定证明不存在第二个
#    「既 3-seed 存活、又与 η_W 可区分」的剂量（见 revolve/P133-2-ETA-SEED.md §3）。
#    ★ 四臂 → 三臂、正式轮 12 格 → 9 格。
ARMS = ("OFF", "ON_LO", "MIS_LO")
MODES = ("raw", "normmatch")
# ★ 由臂集派生，不硬编码：任何「写臂」都是非 OFF 臂
WRITE_ARMS = tuple(a for a in ARMS if a != "OFF")

# 自变量（卡片 §4.2/§4.4a）：η 由 P133-2 的**预注册规则**给出（规则先写、后跑）
ETA_W = 3.3333333333333335e-07                              # = η*_MIS（P133-2 §0.3）
# ★ 下面这个字面量与 ETA_W **必须相等**，由 `S133-P2` 在 precheck 里断言（AST 口径：
#   precheck 不 import 本模块，故只能读字面量）⇒ 重复是**被守卫的**，不是漂移隐患。
ETA_OF = {"OFF": None, "ON_LO": 3.3333333333333335e-07, "MIS_LO": 3.3333333333333335e-07}
ETA_MIS = ETA_W                                              # 错值对照必须与真值臂同 η（S133-14b）
ETA_FORBIDDEN = 3e-5                                        # S133-14：P133-0 实测首个不稳档，禁入正式格
WREL_MIN_REL_GAP = 0.10                                     # S133-10：两档 wrel 相对差须 > 10%（★ 阈值未动）
JUDGE_ARM = "ON_LO"                                         # ★ rev 1.1：内容性归因只在有活错值对照的臂判定
# ★★ 真值臂 → 同剂量错值对照臂。**只有**出现在本表里的真值臂，其收益才**可判内容性**。
#    分支 3（NONCONTENT-UNVERIFIABLE）的不可达性因此是**代码性质**，不是注释断言：
#    `TRUE_ARMS_UNVERIFIABLE` 由本表机械派生，为空 ⇒ 该分支的 `any()` 恒假。
CONTENT_PAIRS = {"ON_LO": "MIS_LO"}
TRUE_ARMS = tuple(CONTENT_PAIRS)
CONTENT_VERDICTABLE = tuple(
    a for a in TRUE_ARMS
    if CONTENT_PAIRS[a] in ARMS and ETA_OF.get(CONTENT_PAIRS[a]) == ETA_OF.get(a))
TRUE_ARMS_UNVERIFIABLE = tuple(a for a in TRUE_ARMS if a not in CONTENT_VERDICTABLE)
# ★ 写剂量的**互异档数**（S133-10 只在 ≥2 档时有意义）
WRITE_ETAS = tuple(sorted({ETA_OF[a] for a in WRITE_ARMS if ETA_OF[a] is not None}))
WC_DELTA_EXPECT = 1797                                      # S133-4：600 步 × 3 层 − 3（首步无 k）
THETA_LOO_MIN = 40                                          # S133-13：16 类身份留一 ≥ 40/48

E_STAR = None          # 运行时由 16 值嵌入现算；S133-9 核它与归档常数一致
RES = {"cells": {}, "stageA": [], "plan_n": 0}


# ---------------------------------------------------------------- 小工具
# ★★ 纯函数才可别名。`rec`/`dump` **不可以**：它们是 dir132 模块里的闭包，
#    分别绑在 `P132.RES` 与 `P132.OUT` 上（`import` 按模块名缓存 ⇒ 同一对象）⇒
#    别名会让守卫写进 dir132 的 JSON、`stage_stageA.json` 落到 `dir132/out/`，
#    而本卡的 `RES["stageA"]` 永远为空 ⇒ 阻断检查变成「零条守卫」的假通过。
ck = P132.ck
_md5 = P132._md5
n48 = P132.n48
_fmt_acc = P132._fmt_acc
k_min = P132.k_min
_identity_loo = P132._identity_loo


def rec(name, ok, detail, blocking=True):
    """本卡自己的守卫记录（写进本模块的 `RES`）。"""
    RES["stageA"].append({"name": name, "ok": bool(ok),
                          "detail": detail, "blocking": bool(blocking)})
    print(f"  {'✓' if ok else '✗✗'} {name}: {detail}", flush=True)
    return bool(ok)


def dump(o, n):
    """写进 `dir133/out/`（不是 dir132）。"""
    (OUT / n).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str),
                         encoding="utf-8")


# ---------------------------------------------------------------- MIS_LO 的注入（只改 `v`）
_ORIG_WRITE = None


def install_vswap():
    """把 `LayerMem.write` 包一层：`_vswap` 为真时用**上一步的 `hs_in`** 算 `v`。

    ★ `k` 走 `self.prev_hs`、`v` 走形参 `hs_in` ⇒ 只替换形参就**只改 `v`**（见文件头）。
    ★ `_vswap` 为假时**直接委派原函数**，一个字节都不碰 ⇒ OFF/ON_LO/ON_HI 与 `dir132` 逐位相同。
    ★ 幂等：重复调用不会叠加包装。
    """
    global _ORIG_WRITE
    if _ORIG_WRITE is not None:
        return
    import sgmn_module as SM
    orig = SM.LayerMem.write

    def write_vswap(self, hs_in, drop_sg=False):
        if not getattr(self, "_vswap", False):
            return orig(self, hs_in, drop_sg)
        prev = getattr(self, "_hs_prev", None)
        # ★ 在早退（`prev_hs is None`）**之前**存下本步的 hs ⇒ step 0 的 hs 也能给 step 1 用
        self._hs_prev = hs_in.detach().clone()
        if prev is None:
            return orig(self, hs_in, drop_sg)            # 尚无「另一条事实」⇒ 用真值（仅此一次）
        return orig(self, prev, drop_sg)                 # ★ 只换 v 的来源，k 仍是当前的

    SM.LayerMem.write = write_vswap
    _ORIG_WRITE = orig


# ---------------------------------------------------------------- 臂 ON 的 CE 训练器（派生 + 值错配参数）
def train_ce_writable(model, st, tok, facts, train_keys, rng, dose, vswap=False):
    """`dir132.R1_task132.train_ce_writable` 的派生版：**唯一**差别 = 新增 `vswap`（卡片 §10 改动②）。

    `vswap=False`（默认）⇒ 与 `D-163` **逐字节同路径**：只把每个 mem 的 `_vswap` 置假。
    `vswap=True` ⇒ 置真，由 `install_vswap()` 的 wrapper 在每个写步用**上一步**的 `hs_in` 算 `v`。
    ★ 其余（两趟前向、CE、Adam(`READ_LR`)、`clip_grad_norm_(CLIP)`、`viol`、发散检查、
      末尾封回 `no_write=True`）与 `dir132` **逐行相同** —— 直接委派，不再复制。
    """
    for m in st.mems.values():
        m._vswap = bool(vswap)
        m._hs_prev = None
    try:
        return P132.train_ce_writable(model, st, tok, facts, train_keys, rng, dose)
    finally:
        for m in st.mems.values():
            m._vswap = False
            m._hs_prev = None


# ---------------------------------------------------------------- 单格
def run_cell(seed, arm, tok, model, facts, tr, ev, items_ev, En):
    t0 = time.time()
    install_vswap()
    # ★ 四臂的唯一差别：`no_write` 的初始值与 `η`
    nw0 = (arm == "OFF")
    st = D90.make_stack(gamma=GAMMA_TR, no_write=nw0, seed=seed)
    try:
        # ---- 自变量②：η（卡片 §4.2）。OFF 不生效（`no_write=True` 全程），保持继承值不动
        eta_set = ETA_OF[arm]
        if eta_set is not None:
            for m in st.mems.values():
                m.eta = float(eta_set)
        # S133-12 的基准：训练**前**的 η
        eta_ref = {li: float(m.eta) for li, m in st.mems.items()}

        gam_ref = [float(m.gamma.detach()) for m in st.mems.values()]
        li0 = sorted(st.mems)[0]
        wq0, wo0 = _md5(st.mems[li0].Wq), _md5(st.mems[li0].Wo)
        W0 = {li: D90.W_of(m).detach().clone() for li, m in st.mems.items()}
        wmd5_0 = {li: _md5(D90.W_of(m)) for li, m in st.mems.items()}
        wc0 = {li: m.write_calls for li, m in st.mems.items()}
        seed_rng = random.Random(1000 + seed % 100)

        if arm == "OFF":
            # ★ 逐字复用 DIR-131 的 CE 路径（含它内部的 no_write 强制）
            losses, viol, diverged, _gt = P.train_both(model, st, tok, facts, tr, seed_rng, DOSE)
        else:
            losses, viol, diverged, _gt = train_ce_writable(
                model, st, tok, facts, tr, seed_rng, DOSE, vswap=(arm == "MIS_LO"))

        gam_after = [float(m.gamma.detach()) for m in st.mems.values()]
        gamma_untouched = (gam_after == gam_ref)
        # S133-12：训练器**不得**改动 η
        eta_after = {li: float(m.eta) for li, m in st.mems.items()}

        # ★ `DEF-109-02`：四臂评测前都必须重封 `no_write=True`
        for m in st.mems.values():
            m.no_write = True
        assert all(m.no_write for m in st.mems.values()), "评测前必须重封 no_write"

        wc1 = {li: m.write_calls for li, m in st.mems.items()}
        wmd5_1 = {li: _md5(D90.W_of(m)) for li, m in st.mems.items()}
        wrel = {}
        for li, m in st.mems.items():
            Wn = D90.W_of(m)
            den = float(W0[li].norm())
            wrel[li] = float((Wn - W0[li]).norm()) / den if den > 0 else float("inf")

        wc_eval0 = sum(m.write_calls for m in st.mems.values())
        tgt = D104.targets_of(items_ev)

        res = {"seed": int(seed), "arm": arm, "acc": {}, "finite": {}, "ok": {}}

        P115.set_gamma(st, 0.0)
        g_prior = P115.read_gamma(st)
        a0, ok0, _f0 = P117.acc_of(model, st, items_ev, tgt)
        res["prior_n"] = int(sum(ok0)) if ok0 else None
        res["prior_acc"] = a0
        res["gamma_prior_all_zero"] = bool(all(abs(v) == 0.0 for v in g_prior.values()))

        for mode in MODES:
            stats = {"rel_max": 0.0, "raw_min": float("inf"), "raw_max": 0.0}
            P131._set_read(st, mode, None, E_STAR, stats)
            for mult in MULT:
                g = GAMMA_TR * mult
                P115.set_gamma(st, g)
                a, ok, fin = P117.acc_of(model, st, items_ev, tgt)
                k = f"{mode}|{mult:g}"
                res["acc"][k] = a
                res["ok"][k] = ok
                res["finite"][k] = bool(fin)
            res[f"{mode}_rel_max"] = stats["rel_max"] if mode == "normmatch" else None
            res[f"{mode}_raw_min"] = stats["raw_min"]
            res[f"{mode}_raw_max"] = stats["raw_max"]
        P131._set_read(st, "raw", None, E_STAR, None)

        wc_eval1 = sum(m.write_calls for m in st.mems.values())
        res.update({
            "no_write_init": bool(nw0),
            "eta_set": None if eta_set is None else float(eta_set),
            "eta_ref": eta_ref, "eta_after_train": eta_after,
            "eta_untouched": bool(eta_ref == eta_after),
            "gamma_untouched": bool(gamma_untouched),
            "gamma_after_train": gam_after, "gamma_ref": gam_ref,
            "n_finite": int(sum(1 for v in res["finite"].values() if v)),
            "n_points": len(res["finite"]),
            "violations": int(viol), "train_diverged": bool(diverged),
            "eval_writes": int(wc_eval1 - wc_eval0),
            "write_calls_before": int(sum(wc0.values())),
            "write_calls_after_train": int(sum(wc1.values())),
            "write_calls_train_delta": int(sum(wc1.values()) - sum(wc0.values())),
            "W_md5_before": wmd5_0, "W_md5_after": wmd5_1,
            "W_bitwise_same": bool(all(wmd5_0[li] == wmd5_1[li] for li in wmd5_0)),
            "W_rel_drift": {li: float(f"{v:.6e}") for li, v in wrel.items()},
            "W_rel_drift_max": float(max(wrel.values())),
            "wq_md5": _md5(st.mems[li0].Wq), "wo_md5": _md5(st.mems[li0].Wo),
            "wq_md5_init": wq0, "wo_md5_init": wo0,
            "loss_first50": float(np.mean(losses[:50])) if len(losses) >= 50 else None,
            "loss_last50": float(np.mean(losses[-50:])) if len(losses) >= 50 else None,
            "n_steps": len(losses),
            "sec": round(time.time() - t0, 1),
        })
        return res
    finally:
        st.remove()


# ---------------------------------------------------------------- Stage A
def stage_a(tok, model):
    global E_STAR
    facts, parts, csf, IT = P117.ground(tok)
    it = IT["SPLIT"]
    RES["coverage"] = csf

    vals, vids, E, En = P131.value_emb(model, tok, facts)
    e_star = float(E.norm(dim=-1).mean())
    E_STAR = e_star
    RES["e_star"] = e_star
    RES["n_val"] = len(vals)
    RES["val_ids"] = vids

    RES["plan_n"] = len(ARMS) * len(SEEDS)
    ok = True
    print(f"\n=== Stage A：{RES['plan_n']} 格（{len(ARMS)} 臂 × 3 seed）× {len(MODES)} 模式 "
          + f"× {len(MULT)} 点 ===", flush=True)
    print(f"  自变量 η = { {a: ETA_OF[a] for a in ARMS} }；禁用档 η={ETA_FORBIDDEN:g}", flush=True)

    # ---- 静态守卫
    # S133-9：e* 是 16 值均值、与答案无关的**标量**，现算 == 归档
    ok &= rec("S133-9",
              abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED < 1e-6 and len(vals) == 16,
              f"e* 现算={e_star!r}（归档={E_STAR_ARCHIVED!r}，相对差="
              + f"{abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED:.3e}）；16 值个数={len(vals)}")

    # S133-7：评测集与 D-163 逐字相同（同一评测集、同一分母）
    mine = it["items_ev"]
    ref = D90.make_eval_items(tok, facts, it["ev"], random.Random(555))
    same = (len(ref) == len(mine) and all(
        r["prompt_ids"] == m["prompt_ids"]
        and [c[0] for c in r["cand"]] == [c[0] for c in m["cand"]]
        for r, m in zip(ref, mine)))
    ok &= rec("S133-7", len(mine) == N_ITEM and same,
              f"留出 item 数={len(mine)}（须 {N_ITEM}），与 D90.make_eval_items 逐项一致={same}")

    # S133-8：跨题同值对数 == 0（本评测集身份↔值双射 ⇒ 不能分离「值 vs 身份」）
    key_of = [it_["key_idx"] for it_ in mine]
    val_of = [it_["cand"][int(tgt_i)][0][0] for it_, tgt_i in
              zip(mine, D104.targets_of(mine))]
    n_same_pairs = 0
    for i in range(len(mine)):
        for j in range(i + 1, len(mine)):
            if key_of[i] != key_of[j] and val_of[i] == val_of[j]:
                n_same_pairs += 1
    RES["n_same_value_pairs_crossq"] = n_same_pairs
    ok &= rec("S133-8", n_same_pairs == 0,
              f"跨题同值对数={n_same_pairs}（须 0 ⇒ 身份↔值双射，本卡不能分离「值 vs 身份」）")

    # S133-14：禁用档 η=3e-5 不得出现在任何**会写入**的臂上（静态部分先行）
    active_etas = [ETA_OF[a] for a in ARMS if a != "OFF"]
    ok14a = (len(WRITE_ETAS) >= 1
             and all(e is not None and abs(e - ETA_FORBIDDEN) > 1e-18 for e in active_etas))
    ok &= rec("S133-14", ok14a,
              f"会写入的臂的 η={active_etas}；互异写剂量档数={len(WRITE_ETAS)} {list(WRITE_ETAS)}"
              + f"（须 ≥ 1，★ rev 1.2 由「两档互异」改为「≥ 1 档」）；禁用档={ETA_FORBIDDEN:g}"
              + f"（P133-0 实测该档 n_steps=13、wrel=inf）")

    # S133-14b：错值对照的 η **必须等于某个真值臂的 η**（否则对照不可配对）
    ok14b = (ETA_OF["MIS_LO"] == ETA_OF[JUDGE_ARM])
    ok &= rec("S133-14b", ok14b,
              f"η_MIS={ETA_OF['MIS_LO']:g} 必须 == η({JUDGE_ARM})={ETA_OF[JUDGE_ARM]:g}"
              + f"（对照与处理同剂量，否则不可配对）")

    # S133-11(a)：错值构造的**静态**有效性 —— 相邻 batch 必须是不同事实（否则写成自己）
    n_bt = 0
    ok11a = True
    try:
        probe_rng = random.Random(1000 + SEEDS[0] % 100)
        bs = D104.make_batches(tok, facts, it["tr"], probe_rng)
        n_bt = len(bs)
        # `make_batches` 每步一条事实；相邻步须不同（指纹用**整条候选集 + 答案**，比单看答案更稳）
        fp = [(tuple(b[1]), b[2] if isinstance(b[2], (list, tuple)) else (b[2],)) for b in bs]
        adj_same = sum(1 for i in range(1, len(fp)) if fp[i] == fp[i - 1])
        ok11a = (len(fp) >= 2 and adj_same == 0)
        RES["vswap_static"] = {"n_batches": len(fp), "adjacent_same": adj_same}
    except Exception as e:                                    # noqa: BLE001
        ok11a = False
        RES["vswap_static"] = {"error": f"{type(e).__name__}: {e}"}
    ok &= rec("S133-11a", ok11a,
              f"错值构造下 `v` 来源 = **上一步**的 `hs_in`（另一条事实）；batch 数={n_bt}、"
              + f"相邻同事实数={RES.get('vswap_static', {}).get('adjacent_same')}（须 0 ⇒ 每次都写错值）")

    # ---- 动态守卫（逐格，12 格）
    for arm in ARMS:
        for seed in SEEDS:
            k = ck(arm, seed)
            print(f"  跑 {k} …", flush=True)
            RES["cells"][k] = run_cell(seed, arm, tok, model, it["facts"], it["tr"],
                                       it["ev"], it["items_ev"], En)
            c = RES["cells"][k]
            print(f"    η={c['eta_set']}  prior={c['prior_n']}  "
                  + f"raw={_fmt_acc(c, 'raw')}  nm={_fmt_acc(c, 'normmatch')}  "
                  + f"wcΔ={c['write_calls_train_delta']} Wrel={c['W_rel_drift_max']:.2e} "
                  + f"nfin={c['n_finite']}/{c['n_points']}  {c['sec']}s", flush=True)
            dump(RES, "stage_stageA.json")

    C = RES["cells"]
    off = [C[ck("OFF", s)] for s in SEEDS]
    wr = {a: [C[ck(a, s)] for s in SEEDS] for a in ARMS if a != "OFF"}

    # S133-1：装置接续 —— 臂 OFF 的 raw@mult=1 逐 seed 复现 dir117 的 (13,15,11)
    ref_ok, ref_detail = False, "dir117 归档缺失 ⇒ 装置接续未验证"
    if REF117.exists():
        rf = json.loads(REF117.read_text(encoding="utf-8")).get("cells", {})
        pairs, miss = [], []
        for seed in SEEDS:
            rv = rf.get(f"SPLIT|600|{seed}", {}).get("acc_by_mult", {}).get("1")
            mv = C[ck("OFF", seed)]["acc"]["raw|1"]
            if rv is None or mv is None:
                miss.append(seed)
            else:
                pairs.append((seed, n48(rv), n48(mv)))
        ref_ok = (not miss) and all(a == b for _, a, b in pairs)
        ref_detail = (f"臂 OFF raw@mult=1（dir117, 本卡）={pairs}"
                      + f"{'；缺 ' + str(miss) if miss else ''}（须 13/15/11）")
    ok &= rec("S133-1", ref_ok, ref_detail, blocking=REF117.exists())

    # S133-2：臂 OFF 的 normmatch@mult=1e4 逐 seed 复现 `dir132` 的**装置接续**读数。
    # ★ rev 1.2（缺陷①）：本条**只**判「本卡 == dir132」（装置接续），
    #   它**不是**卡片正确性检查 —— 上版把 detail 写成「须 8/11/10」而实际从未比过卡片字面，
    #   于是卡片把 `mult=1e5` 列（`[8,11,10]`）误标成 `1e4` 时本条照样 PASS。
    #   卡片自身的正确性由**独立的** `S133-2b` 判（两者角色不同，故意不合成一条合取）。
    ok2, d2 = False, "dir132/out/stage_stageA.json 缺失 ⇒ 装置接续未验证"
    tri = []
    if REF132.exists():
        rf = json.loads(REF132.read_text(encoding="utf-8")).get("cells", {})
        miss = []
        for seed in SEEDS:
            rv = rf.get(f"OFF|{seed}", {}).get("acc", {}).get(f"normmatch|{JUDGE_MULT:g}")
            mv = C[ck("OFF", seed)]["acc"][f"normmatch|{JUDGE_MULT:g}"]
            if rv is None or mv is None:
                miss.append(seed)
            else:
                tri.append((seed, n48(rv), n48(mv)))
        ok2 = (not miss) and all(a == b for _, a, b in tri)
        d2 = (f"臂 OFF normmatch@{JUDGE_MULT:g} 逐 seed（dir132, 本卡）={tri}"
              + f"{'；缺 ' + str(miss) if miss else ''}"
              + "（本条只判「本卡 == dir132」；卡片字面另由 S133-2b 判）")
    ok &= rec("S133-2", ok2, d2, blocking=REF132.exists())

    # S133-2b：★ rev 1.2 新增 —— **卡片字面**必须等于实测三元组（缺陷①的补丁）
    lit, where = card_literal_s133_2()
    meas = tuple(n48(C[ck("OFF", s)]["acc"][f"normmatch|{JUDGE_MULT:g}"]) for s in SEEDS)
    ok2b = (lit is not None) and (lit == meas)
    ok &= rec("S133-2b", ok2b,
              f"卡片 `s133-2-literal`={lit}（来源 {where}）vs 实测逐 seed={meas}"
              + f"（须相等；★ 字面从卡片的机器可读块取，不信散文）", blocking=True)

    # S133-3（★ rev 1.2：单一剂量口径）：**每个写剂量**在 600 步内全有限（防删失）
    s3 = {}
    for a in WRITE_ARMS:
        s3[a] = [(v["seed"], v["n_steps"], v["train_diverged"],
                  v["n_finite"], v["n_points"]) for v in wr[a]]
    ok3 = all((not dg) and nf == npt and ns == DOSE for v in s3.values()
              for (_s, ns, dg, nf, npt) in v)
    ok &= rec("S133-3", ok3,
              f"写剂量 η={list(WRITE_ETAS)}（{len(WRITE_ARMS)} 臂）的 "
              f"(seed, n_steps, diverged, n_finite/n_points)={s3}"
              + f"（须 n_steps=={DOSE}、未发散、全 finite）")

    # S133-3b：★ rev 1.1 新增 —— 错值对照 MIS_LO 也必须在 600 步内全有限
    mis_cells = wr["MIS_LO"]
    ok3b = all((not v["train_diverged"]) and v["n_finite"] == v["n_points"]
               and v["n_steps"] == DOSE for v in mis_cells)
    ok &= rec("S133-3b", ok3b,
              f"MIS_LO（η={ETA_OF['MIS_LO']:g}）逐 seed (n_steps, diverged, nfin/npts)="
              + f"{[(v['seed'], v['n_steps'], v['train_diverged'], v['n_finite'], v['n_points']) for v in mis_cells]}"
              + f"（须 n_steps=={DOSE}、未发散、全 finite —— 漏这一格会让错值对照**静默删失**）")

    # S133-4：三个写入臂的 wcΔ 均 = 1797（写入预算相同）
    wcd = {a: [v["write_calls_train_delta"] for v in wr[a]] for a in wr}
    ok &= rec("S133-4", all(x == WC_DELTA_EXPECT for xs in wcd.values() for x in xs),
              f"wcΔ 逐臂={wcd}（须全 = {WC_DELTA_EXPECT} = {DOSE}×3−3）")

    # S133-5：臂 ∉{OFF} 的 wcΔ > 0（写入真的发生）
    ok &= rec("S133-5", all(x > 0 for xs in wcd.values() for x in xs),
              f"三个写入臂 wcΔ 均 > 0={all(x > 0 for xs in wcd.values() for x in xs)}")

    # S133-6：评测期无写入、无违例、未发散；臂 OFF 全 finite
    ok &= rec("S133-6",
              all(v["eval_writes"] == 0 and v["violations"] == 0 for v in C.values())
              and all(not v["train_diverged"] for v in off),
              f"eval_writes=0、violations=0（四臂）="
              + f"{all(v['eval_writes'] == 0 and v['violations'] == 0 for v in C.values())}；"
              + f"臂 OFF 未发散且全 finite="
              + f"{all((not v['train_diverged']) and v['n_finite'] == v['n_points'] for v in off)}"
              + f"／**非阻断、仅报告**：写入臂删失数="
              + f"{ {a: [v['n_points'] - v['n_finite'] for v in wr[a]] for a in wr} }")

    # S133-10（★ rev 1.2：单一写入剂量 ⇒ `N/A`）：两档 wrel 须逐 seed 可区分（相对差 > 10%）
    #   ★★ 阈值 `WREL_MIN_REL_GAP` **一字未动**；只是当写剂量只有一档时，没有「两档」可比。
    #   实测（P133-2 §3）：η_W 与 1e-6 的 Wrel 逐 seed 相对差 18.9% / 2.8% / 19.3%
    #   ⇒ 「扩大剂量以拉开可区分度」这条路**不存在**（故删 ON_HI），不是把阈值调小凑出来的。
    if len(WRITE_ETAS) < 2:
        ok &= rec("S133-10", True,
                  f"`N/A` —— 本卡只有 **{len(WRITE_ETAS)}** 个写剂量 {list(WRITE_ETAS)}，"
                  + f"无「两档」可比（阈值 {WREL_MIN_REL_GAP:g} 未动；原判据仍见卡片 §8 的"
                  + "「S133-10（原判据，仅两档时适用）」行）", blocking=True)
    else:
        ar = [a for a in WRITE_ARMS]
        lo = [v["W_rel_drift_max"] for v in wr[ar[0]]]
        hi = [v["W_rel_drift_max"] for v in wr[ar[1]]]
        gaps = [abs(b - a) / max(abs(a), 1e-300) for a, b in zip(lo, hi)]
        ok &= rec("S133-10", all(g > WREL_MIN_REL_GAP for g in gaps),
                  f"{ar[0]} wrel={[f'{x:.4e}' for x in lo]} · {ar[1]} wrel={[f'{x:.4e}' for x in hi]}"
                  + f" ⇒ 相对差={[f'{g:.3f}' for g in gaps]}（须逐 seed > {WREL_MIN_REL_GAP:g}）",
                  blocking=True)

    # S133-11(b)：MIS_LO 命中率**不高于** ON_LO（同 η 对照；构造未意外造出「更好的错值」）
    mis = [n48(v["acc"].get(f"normmatch|{JUDGE_MULT:g}")) for v in wr["MIS_LO"]]
    on_lo = [n48(v["acc"].get(f"normmatch|{JUDGE_MULT:g}")) for v in wr["ON_LO"]]
    if any(x is None for x in mis + on_lo):
        ok &= rec("S133-11b", False,
                  f"MIS_LO 或 ON_LO 主判点删失 ⇒ 构造有效性**未计算**（不得记 PASS）："
                  + f"mis={mis} on_lo={on_lo}")
    else:
        ok &= rec("S133-11b", all(a <= b for a, b in zip(mis, on_lo)),
                  f"MIS_LO@{JUDGE_MULT:g}={mis} · ON_LO={on_lo}"
                  + f"（须逐 seed MIS_LO ≤ ON_LO ⇒ 错值没造出更强的东西；同为 η={ETA_OF['MIS_LO']:g}）")

    # S133-12：η 训练前后相同（训练器不得改动自变量）
    bad_eta = {ck(v["arm"], v["seed"]): (v["eta_ref"], v["eta_after_train"])
               for v in C.values() if not v["eta_untouched"]}
    ok &= rec("S133-12", not bad_eta,
              f"η 训练前后不同的格={bad_eta or '无'} ⇒ 训练器未改动 η")

    # S133-13：身份可解（16 类身份留一 ≥ 40/48）—— 专拦「类数用错」
    try:
        idr = _identity_loo(tok, model, it, En)
        ok &= rec("S133-13", idr["n_hit"] >= THETA_LOO_MIN,
                  f"16 类身份留一（λ=1，末层）={idr['n_hit']}/{len(mine)}"
                  + f"（须 ≥ {THETA_LOO_MIN}；机会=1/16）")
        RES["identity_loo"] = idr
    except Exception as e:                                    # noqa: BLE001
        ok &= rec("S133-13", False, f"身份留一**未计算**（{type(e).__name__}: {e}）⇒ 不得记 PASS")

    # S133-15：normmatch 真改行为（实测相对差 < 1e-6）
    nms = [(k, v.get("normmatch_rel_max"), v.get("normmatch_raw_max")) for k, v in C.items()]
    rel_worst = max(x[1] for x in nms) if nms else float("inf")
    raw_far = all(x[2] is not None and x[2] != e_star for x in nms) and nms
    ok &= rec("S133-15", bool(nms) and rel_worst < REL_TOL and bool(raw_far),
              f"||m_hat|| vs e* 的**实测**最大相对差={rel_worst:.3e}（须 < {REL_TOL:g}）；"
              + f"原始 ||m|| 上界={[x[2] for x in nms]}")

    dump(RES, "stage_stageA.json")
    bad = [x for x in RES["stageA"] if x["blocking"] and not x["ok"]]
    print(f"\n★ Stage A {'通过' if not bad else '失败'}；阻断失败 {len(bad)} 条", flush=True)
    for x in bad:
        print(f"   ✗✗ {x['name']}: {x['detail'][:160]}", flush=True)
    return not bad


# ---------------------------------------------------------------- 判据
def _mean_at(arm, mode, mult):
    xs = [RES["cells"].get(ck(arm, s), {}).get("acc", {}).get(f"{mode}|{mult:g}")
          for s in SEEDS]
    if any(x is None for x in xs):
        return None, None
    return float(np.mean([x * N_ITEM for x in xs])), [n48(x) for x in xs]


def _paired(arm_a, arm_b, mode, mult):
    """逐 (item, seed) 配对的符号检验：`arm_a` vs `arm_b`。"""
    kk, mm = 0, 0
    for s in SEEDS:
        oa = RES["cells"].get(ck(arm_a, s), {}).get("ok", {}).get(f"{mode}|{mult:g}")
        ob = RES["cells"].get(ck(arm_b, s), {}).get("ok", {}).get(f"{mode}|{mult:g}")
        if oa is None or ob is None:
            return None, None, None, None
        for x, y in zip(oa, ob):
            if bool(x) != bool(y):
                mm += 1
                kk += int(bool(x))
    if mm == 0:
        return 0, 0, None, 1.0
    km = k_min(mm)
    tail = sum(math.comb(mm, j) for j in range(kk, mm + 1)) / (2.0 ** mm)
    return mm, kk, km, tail


def verdict():
    C = RES["cells"]
    out = {"code": None, "success": False}
    need = [ck(a, s) for a in ARMS for s in SEEDS]
    short = [k for k in need if k not in C]
    out["n_cells"] = len(C)
    out["plan_n"] = RES.get("plan_n", 0)
    out["e_star"] = RES.get("e_star")
    out["thresholds"] = {"prior": PRIOR_N, "T_star": T_STAR, "attr": TH_ATTR,
                         "judge_mult": JUDGE_MULT, "n_item": N_ITEM,
                         "alpha_pair": ALPHA_PAIR,
                         "eta_w": ETA_W, "write_etas": list(WRITE_ETAS), "n_write_etas": len(WRITE_ETAS),
                         "wrel_min_rel_gap": WREL_MIN_REL_GAP}
    out["arms"] = list(ARMS)

    if short:
        out["code"] = "C133-INCOMPLETE"
        out["reason"] = f"缺格/读数不全：{short}"
        return out

    jm = JUDGE_MULT
    # ★★ rev 1.2：本卡只有**一个**写剂量，故 `ON_best` 唯一 = `JUDGE_ARM`；内容性对照天然配对。
    #    以下全部由臂集派生 —— 不再硬编码 on_lo/on_hi 两个变量。
    per = {a: _mean_at(a, "normmatch", jm) for a in ARMS}
    mean_of = {a: per[a][0] for a in ARMS}
    off_mean, off_per = per["OFF"]
    # 真值臂（只有一个）+ 其同剂量错值对照
    on_mean, on_per = mean_of[JUDGE_ARM], per[JUDGE_ARM][1]
    mis_mean, mis_per = mean_of[CONTENT_PAIRS[JUDGE_ARM]], per[CONTENT_PAIRS[JUDGE_ARM]][1]
    # 「最好真值臂」：由 TRUE_ARMS 机械取最大（本版塌缩为唯一）
    _cand = [(mean_of[a], a) for a in TRUE_ARMS if mean_of[a] is not None]
    best_mean, best_arm = max(_cand) if _cand else (None, None)
    out["judge_mult"] = jm
    out["judge_arm"] = JUDGE_ARM
    out["best_arm"] = best_arm
    out["content_verdictable"] = list(CONTENT_VERDICTABLE)
    out["true_arms_unverifiable"] = list(TRUE_ARMS_UNVERIFIABLE)
    out["mean_n48"] = {a: (None if per[a][0] is None else round(per[a][0], 3)) for a in ARMS}
    out["per_seed_n48"] = {a: per[a][1] for a in ARMS}
    for a in ARMS:
        out[f"shape_{a}_normmatch"] = {f"{mm:g}": _mean_at(a, "normmatch", mm)[0] for mm in MULT}
        out[f"shape_{a}_raw"] = {f"{mm:g}": _mean_at(a, "raw", mm)[0] for mm in MULT}

    # ---- 序 1：删失（判据**从未被计算**）
    cens = {ck(v["arm"], v["seed"]): {
        "n_finite": v["n_finite"], "n_points": v["n_points"],
        "n_censored": v["n_points"] - v["n_finite"],
        "train_diverged": v["train_diverged"], "n_steps": v["n_steps"],
        "W_rel_drift_max": v["W_rel_drift_max"]}
        for v in C.values() if v["n_finite"] != v["n_points"] or v["prior_n"] is None}
    out["censoring"] = cens
    if cens or on_mean is None or off_mean is None or mis_mean is None:
        out["code"] = "C133-CENSORED"
        out["reason"] = ("★★ **判据从未被计算**（删失，按纪律不得记 PASS/FAIL）："
                         + f"删失格={sorted(cens) or '主判点读数缺失'}。"
                         + "★ 每格都必须报出删失发生在多少步与 `Wrel` 读数。")
        return out

    # ★★ CORR-39c：配对读数**必须在任何早退之前**算完 —— `rev 1.2` §4.5a 第 5 条要求
    #    「完全存活的配对必须作为描述性读数给出，即便它对判据无贡献」。
    #    上一版把本块放在 `drift` 早退之后 ⇒ 9 格全活却一条配对读数都没报（本 cycle 自查）。
    # 配对检验：每个**真值臂** 对 OFF；错值对照也对 OFF（§4.5a 要求部分可观测必须报告）
    pair = {}
    for a in tuple(TRUE_ARMS) + tuple(CONTENT_PAIRS.values()):
        if a not in ARMS:
            continue
        m, k, km, tl = _paired(a, "OFF", "normmatch", jm)
        pair[a] = {"arm": a, "m_discordant": m, "k_wins": k, "k_min": km,
                   "one_sided_p": None if tl is None else float(f"{tl:.6e}"),
                   "significant": bool(km is not None and k >= km)}
    out["pairs_vs_off"] = pair
    sig = {a: pair[a]["significant"] for a in pair}
    # ★ 向后兼容字段（旧 VERDICT/受众脚本读它们）
    out["pair_on_lo_vs_off"] = pair.get(JUDGE_ARM)
    out["pair_mis_lo_vs_off"] = pair.get(CONTENT_PAIRS[JUDGE_ARM])
    out["pair_on_hi_vs_off"] = None            # ★ rev 1.2：臂已删，恒 None（不伪造空读数）
    sig_on = sig.get(JUDGE_ARM, False)
    sig_mis = sig.get(CONTENT_PAIRS[JUDGE_ARM], False)

    # ★★ rev 1.3 §4.5b：守卫按**作用域**分成两类（这是卡片级裁定，不是本文件的自由发挥）：
    #    · **装置/可算性**（其余 §8 守卫）—— 失败 ⇒ **任何**判决都不得给（全局阻断）
    #    · **构造有效性**（`S133-11a` / `S133-11b`）—— 失败 ⇒ **只**阻断 `C133-ATTR`
    #      理由（★ 可在看数据前算出）：`S133-11b` 是**逐 seed** 不等式（三 seed 全须 MIS ≤ ON），
    #      无效应（H0）下每 seed 的序约 50/50 ⇒ **P(失败|H0) ≈ 1−(1/2)³ = 87.5%**。
    #      作为全局阻断，它把**最可能的零结果**判成「不可判」而非「否证」—— 一台假阴性机器。
    #    ★★ 反洗白：`C133-ATTR` **仍**要求构造有效性全过（序 4 消费 `attr_blocked`）。
    #      本拆分**只**让 `FALSIFY`/`MID`/`NONCONTENT` 这些**不递增** `SUCCEEDED` 的分支可达。
    #    ★ 不新造分支：`attr_blocked` 时不另起 `return`，而是让序 4 落空、自然落到序 5/6。
    CONSTRUCTION_GUARDS = ("S133-11a", "S133-11b")
    drift_all = [x for x in RES.get("stageA", []) if x.get("blocking") and not x.get("ok")]
    drift_device = [x for x in drift_all if x["name"] not in CONSTRUCTION_GUARDS]
    drift_construction = [x for x in drift_all if x["name"] in CONSTRUCTION_GUARDS]
    out["drift_device"] = [x["name"] for x in drift_device]
    out["drift_construction"] = [x["name"] for x in drift_construction]
    out["attr_blocked"] = bool(drift_construction)
    if drift_device:
        names = [x["name"] for x in drift_device]
        out["code"] = "C133-UNDECIDABLE" \
            if ("S133-1" in names or "S133-2" in names or "S133-2b" in names) \
            else "C133-DEVICE-DRIFT"
        out["reason"] = ("阻断守卫失败（**装置/可算性**类）⇒ 不得给判决：" + "；".join(
            f"{x['name']}={x['detail'][:70]}" for x in drift_device))
        return out


    # ---- 序 2：非内容性（**结论**：任意漂移即可）—— 主判臂与其同剂量错值对照都达标
    if on_mean >= T_STAR and sig_on and mis_mean >= T_STAR and sig_mis:
        out["code"] = "C133-NONCONTENT"
        m_mi, k_mi, km_mi = (pair[CONTENT_PAIRS[JUDGE_ARM]]["m_discordant"],
                             pair[CONTENT_PAIRS[JUDGE_ARM]]["k_wins"],
                             pair[CONTENT_PAIRS[JUDGE_ARM]]["k_min"])
        out["reason"] = (f"`{JUDGE_ARM}`（η={ETA_OF[JUDGE_ARM]:g}）{on_mean:.1f}/48 ≥ T*={T_STAR} 且配对显著，"
                         + f"**但**值错配臂 `{CONTENT_PAIRS[JUDGE_ARM]}` {mis_mean:.1f}/48 也 ≥ {T_STAR} 且显著"
                         + f"（m={m_mi}, k={k_mi} ≥ k_min={km_mi}）⇒ 收益**不是内容性的**"
                         + "（任意漂移即可）⇒ `E4` **不得**记证实，`SUCCEEDED` 不递增")
        return out
    # ---- 序 3：★ rev 1.2 下**不可达** —— 收益只在「无活错值对照」的真值臂上出现 ⇒ 不可判内容性
    #    ★★ 不可达性是**代码性质**：`TRUE_ARMS_UNVERIFIABLE` 由 `CONTENT_PAIRS` 机械派生，
    #    本卡为**空元组** ⇒ 下面的 `any()` 恒假。（不是「因为注释说 ON_HI 删了」）
    _unv_hit = [a for a in TRUE_ARMS_UNVERIFIABLE
                if mean_of.get(a) is not None and mean_of[a] >= T_STAR and sig.get(a)]
    if not (on_mean >= T_STAR and sig_on) and _unv_hit:
        out["code"] = "C133-NONCONTENT-UNVERIFIABLE"
        out["reason"] = (f"真值臂 {_unv_hit} 达标且显著，但其剂量上**无活错值对照**"
                         + f" ⇒ **无法**判定内容性 ⇒ **不得**记 `C133-ATTR`，`SUCCEEDED` 不递增。"
                         + "★ 这是**测量能力的边界**，不是「收益不是内容性的」的证据")
        return out
    # ---- 序 4：归因（`H133` 证实）—— 主判臂达标且显著，而同剂量错值对照未同时达标
    #    ★★ `rev 1.3` §4.5b：本条**额外**要求构造有效性全过（`attr_blocked` 为假）。
    #    未过 ⇒ 本分支落空 ⇒ 自然落到序 5/6，**不是**新造一个 code。
    if on_mean >= T_STAR and sig_on and (mis_mean < T_STAR or not sig_mis) \
            and not out["attr_blocked"]:
        out["code"] = "C133-ATTR"
        out["success"] = True
        m_on, k_on, km_on = (pair[JUDGE_ARM]["m_discordant"], pair[JUDGE_ARM]["k_wins"],
                             pair[JUDGE_ARM]["k_min"])
        out["reason"] = (f"`{JUDGE_ARM}`（η={ETA_OF[JUDGE_ARM]:g}）{on_mean:.1f}/48 ≥ T*={T_STAR} 且配对显著"
                         + f"（m={m_on}, k={k_on} ≥ k_min={km_on}）；同 η 的值错配臂 `{CONTENT_PAIRS[JUDGE_ARM]}` "
                         + f"{mis_mean:.1f}/48（显著={sig_mis}）未同时达标 ⇒ 收益是**内容性的**"
                         + " ⇒ `E4` 是瓶颈")
        return out
    # ---- 序 5：否证（`E4` 排除）
    best_sig = sig.get(best_arm, False) if best_arm else False
    if best_mean is not None and best_mean <= PRIOR_N and not best_sig:
        m_b, k_b, km_b = (pair[best_arm]["m_discordant"], pair[best_arm]["k_wins"],
                          pair[best_arm]["k_min"])
        out["code"] = "C133-FALSIFY"
        out["reason"] = (f"真值臂 {best_arm}（写剂量 η={list(WRITE_ETAS)} 的较好者）{best_mean:.1f}/48 "
                         + f"≤ 先验 {PRIOR_N} 且配对不显著（m={m_b}, k={k_b}, k_min={km_b}）"
                         + "⇒ 写入救不回 ⇒ `E4` 排除、`E2′` 唯一"
                         + "★ 本版只有**一个**写剂量且它 ≤ 先验 ⇒ 本否证**不覆盖**更大的 η（那些档 3-seed 不安全）")
        return out
    # ---- 序 6：中间带（★ §4.5a 反洗白：本条为「其余」，依赖集要求**全部臂可算**）
    out["code"] = "C133-MID"
    out["reason"] = (f"真值臂 {best_arm}={best_mean:.1f}/48（显著={best_sig}）、OFF={off_mean:.1f}、"
                     + f"{CONTENT_PAIRS[JUDGE_ARM]}={mis_mean:.1f}（显著={sig_mis}）落在判定带外"
                     + f"（T*={T_STAR}, 先验={PRIOR_N}, 归因线={TH_ATTR}）"
                     + " ⇒ 不构成对 `H133` 的支持，也不构成否证")
    # ★★ rev 1.3：若归因线本可满足、却被**构造有效性**拦下，必须**显式说出** ——
    #    否则「落在判定带外」会把「对照没造好」读成「读数不够高」，两种失败含义不同。
    if out["attr_blocked"] and on_mean >= T_STAR and sig_on \
            and (mis_mean < T_STAR or not sig_mis):
        out["reason"] += (f"；★★ 但注意：`{JUDGE_ARM}` 的归因条件**本已满足**，"
                          + f"是**构造有效性**守卫 {out['drift_construction']} 拦下了 `C133-ATTR`"
                          + "（错值对照没按规格造出来 ⇒ 收益不得归因于内容），"
                          + "**不是**因为读数不够高 —— 这两种失败含义不同，不得混读")
    return out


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
            print("★★ 缺 stage_formal.json 与 stage_stageA.json：不可判定，不等于通过", flush=True)
            return 2
        prev = json.loads(src.read_text(encoding="utf-8"))
        for k, v in prev.get("cells", {}).items():
            RES["cells"][k] = v
        RES["stageA"] = prev.get("stageA", [])
        RES["plan_n"] = prev.get("plan_n", 0)
        RES["coverage"] = prev.get("coverage", {})
        RES["e_star"] = prev.get("e_star")
        print(f"从 {src.name} 装载 {len(RES['cells'])} 格、"
              + f"{len(RES['stageA'])} 条守卫", flush=True)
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

    facts, parts, csf, IT = P117.ground(TOK)
    it = IT["SPLIT"]
    _vals, _vids, _E, En = P131.value_emb(MODEL, TOK, it["facts"])
    E_STAR = float(_E.norm(dim=-1).mean())

    if a.stage == "smoke":
        sm = {}
        for arm in ARMS:
            c = run_cell(SEEDS[0], arm, TOK, MODEL, it["facts"], it["tr"], it["ev"],
                         it["items_ev"], En)
            sm[arm] = c
            print(f"  smoke {arm}: η={c['eta_set']} prior={c['prior_n']}  "
                  + f"wcΔ={c['write_calls_train_delta']}  Wrel={c['W_rel_drift_max']:.2e}  "
                  + f"nfin={c['n_finite']}/{c['n_points']}  "
                  + f"loss {(c['loss_first50'] or 0):.4f}→{(c['loss_last50'] or 0):.4f}", flush=True)
        dump({"smoke": sm}, "stage_smoke.json")
        tot = sum(v["sec"] for v in sm.values())
        print(f"\n★ smoke：{tot:.1f}s/{len(ARMS)} 格 ⇒ {len(ARMS) * len(SEEDS)} 格 ≈ "
              + f"{tot * len(SEEDS) / 60:.1f} min", flush=True)
        print("★ smoke 不产生判据判决（只证明协议可执行）", flush=True)
        return 0

    # formal：继承 Stage A 的读数与守卫
    sa = OUT / "stage_stageA.json"
    if not sa.exists():
        print("★ 缺 stage_stageA.json ⇒ 不得进正式轮", flush=True)
        return 2
    prev = json.loads(sa.read_text(encoding="utf-8"))
    for k, v in prev.get("cells", {}).items():
        RES["cells"].setdefault(k, v)
    RES["stageA"] = prev.get("stageA", [])
    RES["plan_n"] = prev.get("plan_n", 0)
    RES["coverage"] = prev.get("coverage", {})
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
            RES["cells"][k] = run_cell(seed, arm, TOK, MODEL, it["facts"], it["tr"],
                                       it["ev"], it["items_ev"], En)
            dump(RES, "stage_formal.json")
    dump(RES, "stage_formal.json")

    crit = verdict()
    RES["crit"] = crit
    dump(RES, "stage_verdict.json")
    print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())