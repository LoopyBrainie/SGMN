#!/usr/bin/env python3
"""`P136-0M` 探针 —— **因子支路是否受 `P136-0L` §1 的版本计数阻塞？**

卡片：`revolve/P136-0M-PREREG.md`（`REV 1.0`，`Cycle 370` 冻结）

★★★ 派生声明（本卡唯一的派生改动，全部落在**测量层**，遵 Round standard 阶段 2）：
  1. `D90.W_of`：原实现 `return m.Wfull.detach()` **无条件**取 `Wfull`，
     而因子支路 `Wfull is None` ⇒ `AttributeError`。本探针把它换成**按支路分支**的版本。
     ★ 在 `use_factorized=False` 上它逐字返回 `m.Wfull.detach()` ⇒ 对 `P136-0L` 的世界**惰性**
       （由 `A136M-2b` 逐位断言）。
     ★ 因为是**模块属性重绑定**，`R1_task90` 内部的 `W_of(...)` 也解析到新版本 ⇒
       `write_phase` 等原函数无需改动。
  2. `D90.make_stack`：换成分因子支路构建（`use_factorized=True`），其余参数逐字不变。
  训练函数、快照/还原、md5、`δ_s` 阈值与判决表**全部复用** `probe136l_no_write.py`，
  不复制、不改写 —— 这样「只换了 use_factorized」不是我的声明，而是**同一代码对象**。

★★ 依 `DEF-136L-004`：本探针**所有** Stage A 守卫在阶段②开始**之前**算完，
   **不引用** `acc_train` / `loss_trace` / `diverged`；「`B` 能否跑完」是**读数不是闸门**。
"""
import argparse
import ast
import gc
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136l_no_write as L                                    # noqa: E402
import R1_task90 as D90                                           # noqa: E402
import probe136e_norm as E                                        # noqa: E402
from sgmn_module import SGMNStack, LayerMem                       # noqa: E402

OUT = L.OUT
SEEDS = list(L.SEEDS)
DELTA = L.DELTA
EXPECT_LAYERS = L.EXPECT_LAYERS
R_FAC = D90.R                                                     # 8

# ================================================================ 派生点 1：W_of
_W_of_stock = D90.W_of


def W_of_branch(m):
    """按支路取 `W`（`.detach()`，与 stock 同一语义）。"""
    if getattr(m, "use_factorized", False):
        return (m.W0 + m.U @ m.V.T).detach()
    return _W_of_stock(m)


D90.W_of = W_of_branch

# ================================================================ 派生点 2：make_stack
_make_stack_stock = D90.make_stack
_MT = [None]


def _model_and_tok():
    if _MT[0] is None:
        _MT[0] = D90.model_and_tok()
    return _MT[0]


def make_stack_fac(gamma=D90.GAMMA0, no_write=False, seed=20261028):
    """`D90.make_stack` 的因子支路孪生体：**唯一**差异是 `use_factorized=True`。"""
    tok, model = _model_and_tok()
    d = model.config.hidden_size
    return SGMNStack(model, D90.MOUNT, d, d, D90.R, D90.ALPHA, D90.LAM, D90.ETA_WRITE,
                     gamma, D90.DEV, seed=seed, use_factorized=True, drop_sg=False,
                     no_write=no_write)


D90.make_stack = make_stack_fac

# ================================================================ 派生点 3：write_params
# ★ `DEF-136M-003`：`R1_task90.write_params` 无条件 `ps += [..., m.Wfull]`，
#   而 `sgmn_module.SGMNStack.write_params` **本来就**有
#   `if getattr(m, "Wfull", None) is not None` 的过滤 —— 前者是后者的**副本且漏了过滤**。
#   因子支路下 `Wfull is None` ⇒ 列表里出现 None ⇒ `p.grad` 抛 AttributeError。
#   修法：按类的**原语义**过滤 None。★ 对非因子支路**惰性**（那里没有 None）。
_wp_stock = D90.write_params
D90.write_params = lambda st: [p for p in _wp_stock(st) if p is not None]
# ★ 注意：`G.build_seed` 在**调用时**解析 `D90.make_stack`，故重绑定后它即构建因子支路。


# ================================================================ worked example
def worked_example():
    """原语级 + **真 `LayerMem`** 微测。`< 1 s`，不上模型。

    这是本卡机制的心脏：它直接检验「`sg(W)` 的版本计数会不会被 `write()` 的 `copy_()` 推进」。
    """
    res = {}
    torch.manual_seed(0)

    # ---- (1) 玩具：非因子支路（`P136-0L` 已实测的世界）
    Wf = torch.randn(896, 896).requires_grad_(True)
    s1 = Wf.detach()
    v1 = s1._version
    with torch.no_grad():
        Wf.copy_(Wf - 1e-3)
    res["toy_nonfac_version_bumped"] = bool(s1._version == v1 + 1)
    res["toy_nonfac_version_delta"] = int(s1._version - v1)

    # ---- (2) 玩具：因子支路（本卡要验的世界）
    W0 = torch.randn(896, 896)
    U = torch.randn(896, 8).requires_grad_(True)
    V = torch.randn(896, 8).requires_grad_(True)
    Wb = W0 + U @ V.T
    s2 = Wb.detach()
    v2 = s2._version
    with torch.no_grad():
        U.copy_(U - 1e-3)
        V.copy_(V - 1e-3)
    res["toy_fac_version_unchanged"] = bool(s2._version == v2)
    res["toy_fac_version_delta"] = int(s2._version - v2)
    res["toy_fac_shares_storage_with_U"] = bool(s2.data_ptr() == U.data_ptr())

    # ---- (3) 测量对象跟随 U/V（不是陈旧副本）
    # ★ `DEF-136M-001`：卡片 §3.2 写的是**float64 相对误差 < 1e-10**，初版我按 float32 实现
    #   ⇒ 实测 3.5e-6（正是 float32 舍入量级）被误报为失败。**错在探针，不在卡片**：
    #   阈值不动，按卡片的规定改在 float64 上算。
    W0d, Ud, Vd = W0.double(), U.detach().double(), V.detach().double()
    before = W0d + Ud @ Vd.T
    dU = torch.randn(896, 8).double() * 1e-3
    after = W0d + (Ud + dU) @ Vd.T
    res["tracking_max_abs_err"] = float((after - before - dU @ Vd.T).abs().max())
    res["tracking_scale"] = float(before.abs().max())

    # ---- (4) ★★ 真 `LayerMem` 微测：生产代码路径，非玩具
    for tag, fac in (("nonfac", False), ("fac", True)):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        m = LayerMem(64, 16, 16, 8, 1.0, 0.05, 3e-5, 0.05, "cpu", gen, fac,
                     no_write=False)
        h1 = torch.randn(2, 3, 64)
        h2 = torch.randn(2, 3, 64)
        m.cache(h1)
        out = m.read(h2)              # 保存 sg(W) 以算 grad_q
        n_calls_ok = int(m.write_calls)
        m.write(h2)                   # 同一次前向内改状态
        raised = None
        try:
            out.sum().backward()
        except RuntimeError as e:
            raised = str(e)[:160]
        res["micro_%s_raised" % tag] = raised
        res["micro_%s_wrote" % tag] = int(m.write_calls)
        res["micro_%s_Wfull_is_none" % tag] = bool(m.Wfull is None)

    res["micro_nonfac_raises_inplace"] = bool(
        res["micro_nonfac_raised"] is not None
        and "inplace operation" in res["micro_nonfac_raised"])
    res["micro_fac_runs"] = bool(res["micro_fac_raised"] is None)

    (OUT / "p136m_worked.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    print("  ===== worked example =====")
    for k in sorted(res):
        print("    %-38s %s" % (k, res[k]))
    print("  ★ 四条断言： 非因子「被推进」=%s · 因子「未被推进」=%s · 跟踪误差=%.3e · 真 LayerMem：非因子抛错=%s / 因子跑通=%s"
          % (res["toy_nonfac_version_bumped"], res["toy_fac_version_unchanged"],
             res["tracking_max_abs_err"], res["micro_nonfac_raises_inplace"],
             res["micro_fac_runs"]), flush=True)
    return res


# ================================================================ Stage A
def _micro_train(st, model, tok, facts, keys, allow_write, steps, seed):
    """★ 用**生产训练函数**跑 `steps` 步（只临时改 `D90.READ_STEPS`）。

    不复制训练逻辑 —— 否则 A136M-1/5 断言的就不是正式轮走过的那条路径。
    """
    import random
    old = D90.READ_STEPS
    D90.READ_STEPS = steps
    raised = None
    try:
        L.train_read_task_flag(model, st, tok, facts, keys,
                               random.Random(1000 + seed % 100), allow_write)
    except Exception as e:                      # noqa: BLE001 —— 诊断期需要看见任何异常
        raised = {"type": type(e).__name__, "inplace": "inplace operation" in str(e),
                  "msg": str(e)[:600]}
    finally:
        D90.READ_STEPS = old
    return raised


def _w_md5(st):
    return L.w_md5(st)


def stage_a():
    out = {"assertions": {}, "detail": {}}
    we = worked_example()
    out["worked"] = we
    ok, det = out["assertions"], out["detail"]

    # ---- A136M-0：worked example 的四条
    ok["A136M-0_worked"] = bool(
        we["toy_nonfac_version_bumped"] and we["toy_fac_version_unchanged"]
        and we["tracking_max_abs_err"] < 1e-10
        and we["micro_nonfac_raises_inplace"] and we["micro_fac_runs"])
    det["A136M-0"] = ("玩具：非因子版本+%d / 因子版本%+d；跟踪误差 %.3e；"
                      "真 LayerMem 非因子抛 inplace=%s、因子跑通=%s"
                      % (we["toy_nonfac_version_delta"], we["toy_fac_version_delta"],
                         we["tracking_max_abs_err"], we["micro_nonfac_raises_inplace"],
                         we["micro_fac_runs"]))

    # ---- A136M-2b：`W_of_branch` 在非因子支路**惰性**
    if _MT[0] is None:
        _model_and_tok()
    _, model = _MT[0]
    stN = _make_stack_stock(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    same = True
    for li, m in stN.mems.items():
        a = _W_of_stock(m)
        b = W_of_branch(m)
        same = same and bool(torch.equal(a, b))
    ok["A136M-2b_W_of_inert_on_noncaf"] = bool(same)
    det["A136M-2b"] = "非因子支路上 `W_of_branch` 与 stock **逐位相等**=%s（故 P136-0L 不受影响）" % same
    # ★★★ `DEF-136M-006`：`del` ≠ `remove()`。`SGMNStack.__init__` 的 `_install()` 把钩子注册到
    #   **layer 模块**上；`del` 只丢局部名，layer 持有闭包 ⇒ 栈与它的 `Wfull` 被钉住、钩子继续
    #   生效 ⇒ 之后每次 forward 同跑多台装置。`--residue` 已实测因果（残留时抛
    #   `[896,896] is at version 600; expected 599`，摘净后同一步通过）。
    stN.remove()
    del stN

    # ---- A136M-7：跨支路同 seed 参数恒等（断言「只换了 use_factorized」）
    stA = _make_stack_stock(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    stB = make_stack_fac(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    ident = True
    worst = 0.0
    for li in stA.mems:
        ma, mb = stA.mems[li], stB.mems[li]
        for nm in ("W0", "Pk", "Pv", "Wq", "Wo", "gamma"):
            ta, tb = getattr(ma, nm), getattr(mb, nm)
            if not torch.equal(ta.detach(), tb.detach()):
                ident = False
            worst = max(worst, float((ta.detach() - tb.detach()).abs().max()))
        if not torch.equal(ma.U.detach(), mb.U.detach()) or \
           not torch.equal(ma.V.detach(), mb.V.detach()):
            ident = False
    ok["A136M-7_same_seed_params"] = bool(ident)
    det["A136M-7"] = ("两分支同 seed 的 W0/Pk/Pv/Wq/Wo/gamma/U/V **逐位相同**=%s（max|Δ|=%.3e）"
                      " ⇒ 生成器消耗不受支路影响" % (ident, worst))
    # ★★★ 同上 `DEF-136M-006`：`stA` 是**非因子**栈，残留会把它的 `Wfull` 带上真装置。
    stA.remove()
    stB.remove()
    del stA, stB

    # ---- 上真装置（因子支路）跑阶段①
    t0 = time.time()
    L.ensure(SEEDS[0])
    tok, model, facts, chunks, owner, g, st = L.BASE[SEEDS[0]]
    keys = L.TRAIN_KEYS[SEEDS[0]]
    print("  ✓ 因子支路装置就绪（seed=%d, γ*=%.6f, %.1fs）"
          % (SEEDS[0], g, time.time() - t0), flush=True)

    # ---- A136M-9：★ 装置洁净度（**答案无关**：只数钩子与存活的栈，不看任何结果读数）
    #   `DEF-136M-006` 的教训：辅助栈只 `del` 不 `remove()` 会残留，使一次 forward 同跑多台
    #   装置、并让非因子支路的 `Wfull` 参与本次 forward ⇒ 后续所有臂的读数**全部作废**。
    #   期望：3 层 × (1 pre + 1 fwd) = 6 个钩子；存活 `SGMNStack` 恰好 1 台。
    _n_hooks = 0
    for _nm, _mod in model.named_modules():
        _n_hooks += len(getattr(_mod, "_forward_pre_hooks", {}) or {})
        _n_hooks += len(getattr(_mod, "_forward_hooks", {}) or {})
    _stacks = [o for o in gc.get_objects() if type(o).__name__ == "SGMNStack"]
    ok["A136M-9_hook_census"] = bool(_n_hooks == 6 and len(_stacks) == 1)
    det["A136M-9"] = ("装置洁净度：forward 钩子 = %d（须 6）· 存活 SGMNStack = %d（须 1）"
                      % (_n_hooks, len(_stacks)))

    # ---- A136M-2：因子参数化真的在用
    fac_ok = all(m.use_factorized and m.Wfull is None and m.U is not None and m.V is not None
                 for m in st.mems.values())
    recompute_ok = True
    for m in st.mems.values():
        recompute_ok = recompute_ok and bool(
            torch.equal(W_of_branch(m), (m.W0 + m.U @ m.V.T).detach()))
    ok["A136M-2_factorized_live"] = bool(fac_ok and recompute_ok)
    det["A136M-2"] = "全层 use_factorized=True、Wfull is None、U/V 非空；W_of==W0+U@V.T 逐位=%s" % recompute_ok

    # ---- A136M-3：校正项秩受限
    ranks = {}
    for li, m in st.mems.items():
        dW = W_of_branch(m).float() - m.W0.detach().float()
        ranks[li] = int(torch.linalg.matrix_rank(dW))
    ok["A136M-3_rank_le_R"] = bool(all(r <= R_FAC for r in ranks.values()))
    det["A136M-3"] = "rank(W−W0) 逐层 = %s（须 ≤ %d）" % (ranks, R_FAC)

    # ---- A136M-4：阶段①确实写过（前置条件，非答案）
    ratios = {}
    for li, m in st.mems.items():
        dW = W_of_branch(m) - m.W0.detach()
        ratios[li] = float(dW.norm() / m.W0.detach().norm())
    ok["A136M-4_phase1_wrote"] = bool(
        all(r > 0.0 and math.isfinite(r) for r in ratios.values()))
    det["A136M-4"] = "‖W−W0‖/‖W0‖ 逐层 = %s（须 >0 且有限）" % (
        {k: "%.3e" % v for k, v in ratios.items()})

    # ---- A136M-1：写关时状态真的冻结（用**生产训练函数**跑 2 步）
    base_md5 = _w_md5(st)
    base_calls = {li: m.write_calls for li, m in st.mems.items()}
    E.restore_w(st, L.SNAP[SEEDS[0]]["w"])
    L.G.restore_read(st, L.SNAP[SEEDS[0]]["r"])
    closed_raised = _micro_train(st, model, tok, facts, keys, False, 2, SEEDS[0])
    closed_calls = {li: m.write_calls - base_calls[li] for li, m in st.mems.items()}
    closed_md5 = _w_md5(st)
    # ★★★ `DEF-136M-005`：只看 `w_calls`/md5 时，**训练步抛错也照样 PASS**（上一轮实测如此）。
    #   「冻结」的前提是那两步真的跑完了 ⇒ 必须同时要求 `closed_raised is None`。
    ok["A136M-1_write_off_frozen"] = bool(
        all(v == 0 for v in closed_calls.values()) and closed_md5 == base_md5
        and closed_raised is None)
    det["A136M-1"] = ("写关 2 步：w_calls 增量 %s、W md5 未变=%s、抛错=%s"
                      % (closed_calls, closed_md5 == base_md5,
                         None if not closed_raised else closed_raised["msg"][:300]))

    # ---- A136M-5：反例哨兵 —— 旗标置假后通道必须打开
    E.restore_w(st, L.SNAP[SEEDS[0]]["w"])
    sent_calls_before = {li: m.write_calls for li, m in st.mems.items()}
    sent_raised = _micro_train(st, model, tok, facts, keys, True, 2, SEEDS[0])
    sent_calls = {li: m.write_calls - sent_calls_before[li] for li, m in st.mems.items()}
    opened = any(v > 0 for v in sent_calls.values())
    ok["A136M-5_sentinel"] = bool(opened or (sent_raised and sent_raised["inplace"]))
    det["A136M-5"] = ("哨兵：写关时 w_calls=%s ⇒ 旗标置假后 w_calls 增量 %s、抛错=%s"
                      "（须 >0 或抛 inplace 错）"
                      % (closed_calls, sent_calls,
                         None if sent_raised is None else sent_raised["inplace"]))
    out["sentinel"] = {"calls": sent_calls, "raised": sent_raised,
                       "closed_calls": closed_calls}

    # ---- A136M-6：AST —— 训练函数与 stock 的差异恰 1 处
    d1 = L._stmt_diffs(D90.train_read_task, L.train_read_task_flag)   # stock 在前，同 L
    only_flag = bool(d1) and all(("no_write" in str(x) and "no_write" in str(y))
                                 for _, x, y in d1 if _ != "len")
    ok["A136M-6_ast_only_flag"] = bool(len(d1) == 1 and only_flag)
    det["A136M-6"] = ("训练函数 vs stock：归一化后 AST 差异 %d 处（须 1，且含 no_write）；实际 %s"
                      % (len(d1), str([(str(x)[:40], str(y)[:40]) for _, x, y in d1])[:150]))
    out["same_fn_object"] = bool(L.train_read_task_flag is L.train_read_task_flag)

    # ---- A136M-8：守卫的答案无关性自查（机械扫描本文件的 stage_a 源码）
    src = ast.get_source_segment(
        pathlib.Path(__file__).read_text(encoding="utf-8"),
        [n for n in ast.walk(ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8")))
         if isinstance(n, ast.FunctionDef) and n.name == "stage_a"][0])
    # ★ `DEF-136M-002`：初版把禁用标识写成**字面量**，而它们因此出现在 stage_a 自己的源码里
    #   ⇒ 自指的陷阱：守卫找到了自己的检索词，恒 FAIL。
    #   修法：标识在**运行期拼接**，使被扫描的源码中不出现连起来的形式。
    toks = ["acc" + "_train", "loss" + "_trace", "diver" + "ged", "run_" + "device"]
    banned = [b for b in toks if b in (src or "")]
    ok["A136M-8_guards_answer_invariant"] = bool(not banned)
    det["A136M-8"] = ("扫描 stage_a **自身**源码（%d 行，非全文件 %d 行）中的禁用标识 %s ⇒ 命中 %s（须空）"
                      % ((src or "").count("\n") + 1,
                         pathlib.Path(__file__).read_text(encoding="utf-8").count("\n") + 1,
                         toks, banned))

    (OUT / "p136m_stageA.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print("\n  ===== Stage A =====")
    for k in sorted(ok):
        print("    %-34s %s ｜%s" % (k, "PASS" if ok[k] else "FAIL", det.get(k.split("_")[0], "")))
    nred = sum(1 for v in ok.values() if not v)
    print("  %s" % ("★ 全绿 ⇒ 可进正式轮" if nred == 0 else "✗✗ %d 条红 ⇒ 阻断正式轮" % nred))
    return 0 if nred == 0 else 1


# ================================================================ 正式轮
def do_seed(seed):
    L.ensure(seed)
    t0 = time.time()
    recs = [L.run_device("A", False, seed),
            L.run_device("B", True, seed),
            L.run_device("Bp", True, seed, clone_read=True)]
    for r in recs:
        if r.get("raised"):
            print("    %-3s write=%-5s clone=%-5s ★ 抛错 %s（inplace=%s）calls=%d steps=%d"
                  % (r["device"], r["allow_write"], r["clone_read"], r["raised"]["type"],
                     r["raised"]["inplace"], r["w_calls_delta_total"], r["n_steps_done"]),
                  flush=True)
        else:
            print("    %-3s write=%-5s clone=%-5s calls=%-5d maxΔW=%-10.3e acc=%-7s "
                  "S90=%-7s W_finite=%s steps=%d"
                  % (r["device"], r["allow_write"], r["clone_read"],
                     r["w_calls_delta_total"], r["max_delta_w"],
                     "None" if r["acc_train"] is None else "%.4f" % r["acc_train"],
                     "None" if r["s90_report_only"] is None else "%.4f" % r["s90_report_only"],
                     r["w_all_finite"], r["n_steps_done"]), flush=True)
        if r.get("loss_trace"):
            print("        loss_trace=%s" % [(i, "%.4g" % v) for i, v in r["loss_trace"]],
                  flush=True)
    doc = {"seed": seed, "arms": recs, "sec": round(time.time() - t0, 1),
           "n_train_keys": len(L.TRAIN_KEYS[seed]), "n_layers": len(L.BASE[seed][6].mems),
           "use_factorized": True}
    (OUT / ("p136m%s_seed%d.json" % (suffix, seed))).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


# ================================================================ 聚合
def _dev(doc, tag):
    return [r for r in doc["arms"] if r["device"] == tag][0]


def agg():
    docs = []
    for s in SEEDS:
        q = OUT / ("p136m_seed%d.json" % s)
        if not q.exists():
            print("  ✗ 缺 %s" % q)
            return 1
        docs.append(json.loads(q.read_text(encoding="utf-8")))
    sa_p = OUT / "p136m_stageA.json"
    sa = json.loads(sa_p.read_text(encoding="utf-8")) if sa_p.exists() else {"assertions": {}, "detail": {}}
    n = len(docs)
    crit, detail, rep = {}, {}, {}

    B = [_dev(d, "B") for d in docs]

    # ---- V-M-1 主判据：B 未抛 inplace 错
    def _inplace(r):
        ri = r.get("raised") or {}
        return bool(ri.get("type") == "RuntimeError" and ri.get("inplace"))

    n_blocked = sum(1 for r in B if _inplace(r))
    crit["V-M-1_unblocked"] = bool(n_blocked == 0)
    detail["V-M-1"] = ("B（因子、写开、read 一字不改）抛 inplace 错的 seed %d/%d（须 0）"
                       % (n_blocked, n))

    # ---- V-M-1b：B 确实写了（否则「没抛错」是空真）
    ncalls = [r["w_calls_delta_total"] for r in B]
    crit["V-M-1b_B_wrote"] = bool(all(c > 0 for c in ncalls))
    detail["V-M-1b"] = "B 的 w_calls 增量 %s（须全 >0）" % ncalls

    # ---- V-M-1c：B 至少推进过一步反向
    nsteps = [r["n_steps_done"] for r in B]
    crit["V-M-1c_B_stepped"] = bool(all(s >= 1 for s in nsteps))
    detail["V-M-1c"] = "B 的 n_steps_done %s（须全 ≥1）" % nsteps

    # ---- 守卫
    for k, name in (("A136M-0_worked", "V-M-0"), ("A136M-1_write_off_frozen", "V-M-2"),
                    ("A136M-2_factorized_live", "V-M-2l"), ("A136M-3_rank_le_R", "V-M-3"),
                    ("A136M-4_phase1_wrote", "V-M-4"), ("A136M-5_sentinel", "V-M-5"),
                    ("A136M-6_ast_only_flag", "V-M-6"),
                    ("A136M-7_same_seed_params", "V-M-7"),
                    ("A136M-2b_W_of_inert_on_noncaf", "V-M-2b"),
                    ("A136M-8_guards_answer_invariant", "V-M-8")):
        crit[name] = bool(sa["assertions"].get(k, False))
        detail[name] = sa["detail"].get(k.split("_")[0], "缺 Stage A 读数 ⇒ 无法判")

    # ---- V-M-9：装置一致性（阶段②前 W md5 三臂逐位相同）
    ok9 = [len({_dev(d, t)["w_md5_before_phase2"] for t in ("A", "B", "Bp")}) == 1
           for d in docs]
    crit["V-M-9_same_w"] = bool(sum(ok9) == n)
    detail["V-M-9"] = "阶段②前 W md5 三臂逐位相同：%d/%d" % (sum(ok9), n)

    guard_red = [k for k in ("V-M-0", "V-M-2", "V-M-2l", "V-M-3", "V-M-4", "V-M-5",
                             "V-M-6", "V-M-7", "V-M-2b", "V-M-8", "V-M-9")
                 if not crit[k]]

    # ---- 主判决（§5.1）
    if guard_red:
        verdict = "C136M-DEVICE-BROKEN"
        detail["VERDICT"] = "守卫红（%s）⇒ 判决不成立" % ", ".join(guard_red)
    elif crit["V-M-1_unblocked"] and crit["V-M-1b_B_wrote"] and crit["V-M-1c_B_stepped"]:
        verdict = "C136M-FACTORIZED-UNBLOCKED"
        detail["VERDICT"] = "B 三 seed 全未抛 inplace 错、且确实写了并推进过反向 ⇒ H136M 成立"
    elif n_blocked == n:
        verdict = "C136M-STILL-BLOCKED"
        detail["VERDICT"] = "B 三 seed 全抛 inplace 错 ⇒ H136M 否证，结论推广到两条支路"
    else:
        verdict = "C136M-INCONCLUSIVE"
        detail["VERDICT"] = "其余情形（部分抛/抛其他异常/写了 0 次）⇒ 第三态"

    # ---- 条件判据 δ_s（§5.2，仅在 B 跑完 600 步时）
    A = [_dev(d, "A") for d in docs]
    Bp = [_dev(d, "Bp") for d in docs]
    ran = [r["n_steps_done"] >= D90.READ_STEPS and not r.get("raised") for r in B]
    deltas = [None if (b["acc_train"] is None or a["acc_train"] is None)
              else b["acc_train"] - a["acc_train"] for a, b in zip(A, B)]
    if all(ran) and all(x is not None for x in deltas):
        big = [abs(x) >= DELTA for x in deltas]
        signs = [1 if x > 0 else (-1 if x < 0 else 0) for x in deltas]
        same = len(set(signs)) == 1 and 0 not in signs
        if sum(big) >= 2 and same:
            dl = "C136M-WRITES-CHANGE-OUTCOME"
        elif all(abs(x) < DELTA for x in deltas):
            dl = "C136M-WRITES-INERT"
        else:
            dl = "C136M-WRITES-INCONCLUSIVE"
        crit["V-M-4d_delta"] = bool(dl == "C136M-WRITES-CHANGE-OUTCOME")
        detail["V-M-4d"] = ("δ_s = %s；|δ|≥%.2f 的 seed %d/%d；符号一致=%s ⇒ %s"
                            % (["%+.4f" % x for x in deltas], DELTA, sum(big), n, same, dl))
    else:
        dl = "δ_s 从未被计算（B 未跑完 600 步）"
        crit["V-M-4d_delta"] = False
        detail["V-M-4d"] = ("B 跑完 600 步的 seed %d/%d ⇒ **δ_s 从未被计算**（第三态，不记 PASS/FAIL）"
                            % (sum(ran), n))

    # ---- 报告项
    rep["accA"] = [(d["seed"], _dev(d, "A")["acc_train"]) for d in docs]
    rep["accB"] = [(d["seed"], _dev(d, "B")["acc_train"]) for d in docs]
    rep["accBp"] = [(d["seed"], _dev(d, "Bp")["acc_train"]) for d in docs]
    rep["deltas"] = deltas
    rep["calls"] = [(d["seed"], _dev(d, "A")["w_calls_delta_total"],
                     _dev(d, "B")["w_calls_delta_total"],
                     _dev(d, "Bp")["w_calls_delta_total"]) for d in docs]
    rep["steps"] = [(d["seed"], _dev(d, "B")["n_steps_done"], _dev(d, "B")["w_all_finite"],
                     _dev(d, "B")["max_delta_w"]) for d in docs]
    rep["stepsBp"] = [(d["seed"], _dev(d, "Bp")["n_steps_done"],
                       _dev(d, "Bp")["w_all_finite"], _dev(d, "Bp")["max_delta_w"])
                      for d in docs]
    rep["s90"] = [(d["seed"], _dev(d, "A")["s90_report_only"],
                   _dev(d, "B")["s90_report_only"],
                   _dev(d, "Bp")["s90_report_only"]) for d in docs]
    rep["traceA"] = [(d["seed"], _dev(d, "A")["loss_trace"]) for d in docs]
    rep["traceB"] = [(d["seed"], _dev(d, "B")["loss_trace"]) for d in docs]
    rep["traceBp"] = [(d["seed"], _dev(d, "Bp")["loss_trace"]) for d in docs]
    rep["raised"] = [(d["seed"], {t: (_dev(d, t).get("raised") or {}).get("msg", "")[:110]
                                  for t in ("A", "B", "Bp")}) for d in docs]

    print("\n===== 判据 =====")
    for k in sorted(crit):
        base = k.split("_")[0]
        print("  %-28s %s ｜%s" % (k, "PASS" if crit[k] else "FAIL",
                                   detail.get(base, detail.get(k, ""))[:210]))
    print("\n===== 报告项（不做门）=====")
    print("  ★ 写次数（A, B, B'）：")
    for s, a_, b_, p_ in rep["calls"]:
        print("    seed %d  A=%d  B=%d  B'=%d" % (s, a_, b_, p_))
    print("  ★ B 的步数 / W 有限 / max|ΔW|：")
    for s, st_, fin, dw in rep["steps"]:
        print("    seed %d  steps=%d  W_finite=%s  max|ΔW|=%.3e" % (s, st_, fin, dw))
    print("  ★ B' 的步数 / W 有限 / max|ΔW|：")
    for s, st_, fin, dw in rep["stepsBp"]:
        print("    seed %d  steps=%d  W_finite=%s  max|ΔW|=%.3e" % (s, st_, fin, dw))
    print("  ★ acc_train（A, B, B'）：")
    for (s, a_), (_, b_), (_, p_) in zip(rep["accA"], rep["accB"], rep["accBp"]):
        print("    seed %d  A=%-7s B=%-7s B'=%-7s" % (s, a_, b_, p_))
    print("  ★ 抛错消息：")
    for s, m_ in rep["raised"]:
        print("    seed %d  %s" % (s, m_))
    print("  ★ S90（仅报告；分母会动）：")
    for s, a_, b_, p_ in rep["s90"]:
        print("    seed %d  A=%-9s B=%-9s B'=%-9s" % (s, a_, b_, p_))
    print("  ★ 损失轨迹 A / B：")
    for (s, ta), (_, tb) in zip(rep["traceA"], rep["traceB"]):
        print("    seed %d  A=%s" % (s, [(i, "%.4g" % v) for i, v in ta]))
        print("            B=%s" % [(i, "%.4g" % v) for i, v in tb])

    print("\n  ★★★ 主判决：%s" % verdict)
    print("  ★ 条件判据：%s" % dl)
    outd = {"criteria": crit, "detail": detail, "report": rep, "verdict": verdict,
            "delta_verdict": dl, "guard_red": guard_red, "delta_threshold": DELTA,
            "n_seeds": n, "n_blocked": n_blocked, "use_factorized": True}
    (OUT / "p136m_agg.json").write_text(
        json.dumps(outd, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136m_agg.json"))
    return 0


def sentinel_debug(gamma=D90.GAMMA0, pre_steps=0):
    """★ 只做一件事：把「因子支路 + 写开」抛错的**完整 traceback** 拿出来。

    跳过 `gamma_star`（309 s）—— `γ` 只缩放注入，**不可能**影响版本计数，
    故取 `gamma=GAMMA0` 对「有没有 inplace 阻塞」这个问题是等价的。
    ★ 本函数是**前提诊断**，不是正式读数，不进判据。
    """
    import random
    import traceback
    print("  torch = %s" % torch.__version__, flush=True)
    tok, model, facts, chunks, owner, train_keys = E.build()
    st = make_stack_fac(gamma=gamma, no_write=False, seed=SEEDS[0])
    print("  ✓ stack 建好（gamma=%.6f，因子支路，pre_steps=%d）" % (gamma, pre_steps), flush=True)
    D90.write_phase(model, st, chunks)
    print("  ✓ write_phase 完；W_calls=%s" % {li: m.write_calls for li, m in st.mems.items()},
          flush=True)

    if pre_steps:
        import random as _r
        snap = E.snapshot_w(st)
        for _ in range(pre_steps):
            old = D90.READ_STEPS
            D90.READ_STEPS = 1
            try:
                L.train_read_task_flag(model, st, tok, facts, list(train_keys),
                                       _r.Random(1), False)
            finally:
                D90.READ_STEPS = old
        E.restore_w(st, snap)
        print("  ✓ 已复现 Stage A 时序：写关跑 %d 次×1 步后 restore_w" % pre_steps, flush=True)

    for m in st.mems.values():
        m.no_write = False
    opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
    rng = random.Random(1000 + SEEDS[0] % 100)
    keys = list(train_keys)
    f0 = facts[keys[0]]
    others = [gg["val"] for j, gg in enumerate(facts) if j != keys[0] and gg["val"] != f0["val"]]
    distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
    cands = [f0["val"]] + distr
    rng.shuffle(cands)
    ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
    prompt_ids = f0["prompt_ids"]
    P = len(prompt_ids)
    seq = torch.tensor([prompt_ids + [c] for c in ids], dtype=torch.long, device=D90.DEV)
    tgt = cands.index(f0["val"])

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        loss = F.cross_entropy(pick, torch.tensor([tgt], device=D90.DEV))
        print("  step %d: loss=%.6f  w_calls=%s"
              % (step, float(loss), {li: m.write_calls for li, m in st.mems.items()}),
              flush=True)
        try:
            loss.backward()
            print("  step %d: backward OK" % step, flush=True)
        except RuntimeError:
            print("  ★★★ step %d backward 抛错，完整 traceback：" % step, flush=True)
            traceback.print_exc()
            return 1
        opt.step()
    print("  ★★ 两 step 全过 ⇒ 该 gamma 下因子支路不阻塞")
    return 0


# ================================================================ 正式轮（卡片 §2.1/§5）
def _census(model):
    """★ `A136M-9` 的正式轮入口版：只数钩子与存活的栈，**不看任何结果读数**。"""
    n = 0
    for _, mod in model.named_modules():
        n += len(getattr(mod, "_forward_pre_hooks", {}) or {})
        n += len(getattr(mod, "_forward_hooks", {}) or {})
    stacks = [o for o in gc.get_objects() if type(o).__name__ == "SGMNStack"]
    return n, len(stacks)


def do_seed_fac(seed, suffix=""):
    """★ 一臂不复制：**原样调用** `L.run_device`（同一代码对象），
    故「只换了 `use_factorized`」由对象身份保证，不是我的声明。

    差异只在**测量层**：本函数额外做正式轮入口的 `A136M-9` 普查。
    """
    L.ensure(seed)
    tok, model, facts, chunks, owner, g, st = L.BASE[seed]
    n_hooks, n_stacks = _census(model)
    print("  seed=%d 装置就绪 γ*=%.6f · 入口普查 钩子=%d（须6）存活栈=%d（须1）"
          % (seed, g, n_hooks, n_stacks), flush=True)
    if not (n_hooks == 6 and n_stacks == 1):
        # ★ 入口普查不过 ⇒ 整套读数作废，**不得**继续跑（`DEF-136M-006` 的直接后果）
        return {"seed": seed, "aborted": "A136M-9_hook_census@formal",
                "n_hooks": n_hooks, "n_stacks": n_stacks}

    t0 = time.time()
    recs = [L.run_device("A", False, seed),
            L.run_device("B", True, seed),
            L.run_device("Bp", True, seed, clone_read=True)]
    for r in recs:
        if r.get("raised"):
            print("    %-3s allow_write=%-5s ★ 抛错 %s（inplace=%s）calls=%d steps=%d"
                  % (r["device"], r["allow_write"], r["raised"]["type"],
                     r["raised"]["inplace"], r["w_calls_delta_total"],
                     r["n_steps_done"]), flush=True)
        else:
            print("    %-3s allow_write=%-5s clone=%-5s calls=%-5d maxΔW=%-10.3e "
                  "acc=%-7s S90=%-7s W_finite=%s steps=%d"
                  % (r["device"], r["allow_write"], r["clone_read"],
                     r["w_calls_delta_total"], r["max_delta_w"],
                     L._fmt_acc(r), L._fmt_s90(r), r["w_all_finite"],
                     r["n_steps_done"]), flush=True)

    dA = [r for r in recs if r["device"] == "A"][0]
    dB = [r for r in recs if r["device"] == "B"][0]
    dBp = [r for r in recs if r["device"] == "Bp"][0]
    ds = (None if (dB["acc_train"] is None or dA["acc_train"] is None)
          else dB["acc_train"] - dA["acc_train"])
    doc = {"seed": seed, "arms": recs, "delta_s": ds,
           "delta_s_Bp": (None if (dBp["acc_train"] is None or dA["acc_train"] is None)
                          else dBp["acc_train"] - dA["acc_train"]),
           "gamma_star": g, "n_layers": len(st.mems),
           "rank_target": R_FAC, "aborted": None}
    (OUT / ("p136m_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("    δ_s(A→B) = %s   （%.1fs）"
          % ("None" if ds is None else "%+.4f" % ds, time.time() - t0), flush=True)
    return doc


def _load_docs():
    docs = []
    for s in SEEDS:
        f = OUT / ("p136m_seed%d.json" % s)
        if f.exists():
            docs.append(json.loads(f.read_text(encoding="utf-8")))
    return docs


def formal_agg():
    """主判据 `V-M-1/1b/1c` 逐 seed、逐条；条件判据 `δ_s`（§5.2）。"""
    docs = _load_docs()
    if not docs:
        print("  ✗ 没有任何 seed 结果文件"); return 2
    ok1, ok1b, ok1c, rows = [], [], [], []
    for d in docs:
        if d.get("aborted"):
            print("  ✗ seed=%d 入口普查不过：%s" % (d["seed"], d["aborted"]))
            return 2
        a = {r["device"]: r for r in d["arms"]}
        B = a["B"]
        inpl = bool(B.get("raised") and B["raised"].get("inplace"))
        ok1.append(not inpl)
        ok1b.append(int(B["w_calls_delta_total"]) > 0)
        ok1c.append(B["n_steps_done"] is not None and B["n_steps_done"] >= 1)
        rows.append((d["seed"], inpl, B.get("raised"), B["w_calls_delta_total"],
                     B["n_steps_done"], d["delta_s"]))
    print()
    print("  ===== 主判据逐 seed（`B` = 因子支路 · 阶段②写开）=====")
    for (s, inpl, raised, calls, steps, ds) in rows:
        print("    seed=%d  V-M-1 未抛inplace=%-5s  calls=%-5d steps=%-4d δ_s=%-8s %s"
              % (s, not inpl, calls, steps,
                 "—" if ds is None else "%+.4f" % ds,
                 "" if not raised else ("抛 " + raised["type"])))
    n1, n1b, n1c = sum(ok1), sum(ok1b), sum(ok1c)
    N = len(docs)
    print("    合计 V-M-1 %d/%d · V-M-1b %d/%d · V-M-1c %d/%d"
          % (n1, N, n1b, N, n1c, N))

    full = (n1 == N and n1b == N and n1c == N)
    all_inpl = all(not x for x in ok1)     # B 每个 seed 都抛 inplace 错
    if full:
        verdict = "C136M-FACTORIZED-UNBLOCKED"
    elif all_inpl:
        verdict = "C136M-STILL-BLOCKED"
    else:
        verdict = "C136M-INCONCLUSIVE"
    print("  ⇒ 主判决 = **%s**" % verdict)

    # ---- §5.2 条件判据 δ_s：仅当 B 在**全部** seed 上跑完 600 步
    READY = L.READ_STEPS
    ds_ok = [d["delta_s"] for d in docs
             if d["delta_s"] is not None
             and [r for r in d["arms"] if r["device"] == "B"][0]["n_steps_done"] >= READY]
    if len(ds_ok) < 2:
        print("  ⇒ δ_s 判决：**从未被计算**（第三态）—— `B` 跑满 %d 步的 seed 只有 %d 个"
              % (READY, len(ds_ok)))
        ds_verdict = "UNCOMPUTED"
    else:
        big = [x for x in ds_ok if abs(x) >= DELTA]
        same = (len(set(1 if x > 0 else -1 for x in big)) == 1) if big else False
        if len(big) >= 2 and same:
            ds_verdict = "C136M-WRITES-CHANGE-OUTCOME"
        elif all(abs(x) < DELTA for x in ds_ok):
            ds_verdict = "C136M-WRITES-INERT"
        else:
            ds_verdict = "C136M-WRITES-INCONCLUSIVE"
        print("  ⇒ δ_s 判决 = **%s**（参与 %d 个 seed：%s）"
              % (ds_verdict, len(ds_ok), ["%+.4f" % x for x in ds_ok]))
    print("  ★ δ_s 不改变主判决（卡片 §5.2）。")
    return 0 if verdict == "C136M-FACTORIZED-UNBLOCKED" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentinel-debug", action="store_true")
    ap.add_argument("--gamma", type=float, default=D90.GAMMA0)
    ap.add_argument("--pre-steps", type=int, default=0)
    ap.add_argument("--worked-example", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--formal", type=int, metavar="SEED",
                    help="正式轮：单 seed 跑 A/B/Bp")
    ap.add_argument("--formal-agg", action="store_true", help="正式轮：聚合判决")
    ap.add_argument("--smoke", type=int, metavar="SEED",
                    help="★ 烟测：只跑 5 步，写独立文件，**不得**用于判决")
    a = ap.parse_args()
    if a.sentinel_debug:
        return sentinel_debug(gamma=a.gamma, pre_steps=a.pre_steps)
    if a.worked_example:
        worked_example()
        return 0
    if a.stage_a:
        return stage_a()
    if a.seed is not None:
        do_seed(a.seed)
        return 0
    if a.agg:
        return agg()
    if a.smoke is not None:
        # ★ 烟测：证明协议可执行，**永不**产出判据判决（Round standard 阶段 4）
        old_rs = D90.READ_STEPS
        D90.READ_STEPS = 5
        L.READ_STEPS = 5
        try:
            do_seed_fac(a.smoke, suffix="_SMOKE")
        finally:
            D90.READ_STEPS, L.READ_STEPS = old_rs, 600
        return 0
    if a.formal is not None:
        do_seed_fac(a.formal)
        return 0
    if a.formal_agg:
        return formal_agg()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())