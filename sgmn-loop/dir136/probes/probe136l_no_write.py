"""`P136-0L` —— 阶段②（读出训练）**开写**与**封写**是不是同一台装置？

派生自 `dir136/probes/probe136j_baseline.py`（`P136-0J`）与 `dir90/R1_task90.py`（D90）。
★ 只改两件（round standard）：
  ① **自变量**：阶段② 的 `no_write` 旗标（`A`=True，`B`=False），显式作为**装置定义**，
     **不用钩子**（`DEF-136J-001` 就是因为钩子替换了 `write()` 而绕过旗标）；
  ② **测量层**：主读数 = 读出任务**正确率**（`acc_by_question` 按题口径）；
     `S90`（= 归一化残差，分母会动）**降级为报告项**。

用法：
    --stage-a           七条守卫（`A136L-1..7`，不产出判据）
    --seed <int>        跑该 seed 的 `A`/`B` 两装置
    --agg               纯算术判据
"""
import argparse
import ast
import hashlib
import inspect
import json
import math
import pathlib
import random
import sys
import time
import textwrap

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136g_ushape as G                                    # noqa: E402
import probe136e_norm as E                                      # noqa: E402
import R1_task90 as D90                                         # noqa: E402
import sgmn_module                                              # noqa: E402

OUT = G.OUT
SEEDS = [20261028, 20261029, 20261030]
READ_STEPS = 600                      # = D90.READ_STEPS，冻结
N_CAND = D90.N_CAND                   # 4
N_DRAWS = D90.N_DRAWS                 # 3
DELTA = 0.05                          # `V-L-4` 效应阈值（卡片 §5.1，冻结）
EXPECT_LAYERS = len(D90.MOUNT)

BASE = {}
TRAIN_KEYS = {}
SNAP = {}
ANCHORS = {}


# ---------------------------------------------------------------- 装置 B 的阶段②
def train_read_task_flag(model, st, tok, facts, train_keys, rng, allow_write):
    """★★ `D90.train_read_task` 的复制体，**唯一**改动是阶段②的 `no_write` 旗标。

    `A136L-1` 用 AST 对比断言「除此之外逐节点相等」。
    """
    for m in st.mems.values():
        m.no_write = not allow_write
    opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
    losses, violations, diverged = [], 0, False
    batches = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        batches.append((f["prompt_ids"], ids, cands.index(f["val"])))
    for step in range(D90.READ_STEPS):
        prompt_ids, ids, tgt = batches[step % len(batches)]
        P = len(prompt_ids)
        seq = torch.tensor([prompt_ids + [c] for c in ids], dtype=torch.long, device=D90.DEV)
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick_logits = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        assert pick_logits.shape == (1, len(ids)), pick_logits.shape
        loss = F.cross_entropy(pick_logits, torch.tensor([tgt], device=D90.DEV))
        loss.backward()
        if step % 50 == 0:
            for p in D90.write_params(st):
                if p.grad is not None and float(p.grad.abs().max()) != 0.0:
                    violations += 1
        torch.nn.utils.clip_grad_norm_([p for p in D90.read_params(st) if p.grad is not None],
                                       D90.CLIP)
        opt.step()
        losses.append(float(loss))
        if not all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values()):
            diverged = True
            break
    for m in st.mems.values():
        m.no_write = False
    return losses, violations, diverged


# ---------------------------------------------------------------- 评测（两装置共用）
def eval_acc(model, st, tok, facts, keys, seed):
    """★★ 两装置**逐位相同**的评测：固定 seed 的独立 rng ⇒ 同一套 4 选 1 题目。

    评测前**必须**重封 `no_write=True`（沿用 `DIR-133` 的纪律）。
    """
    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    try:
        rng = random.Random(77000 + seed % 100)
        items = []
        for ki in keys:
            f = facts[ki]
            others = [g["val"] for j, g in enumerate(facts)
                      if j != ki and g["val"] != f["val"]]
            distr = rng.sample(sorted(set(others)), N_CAND - 1)
            cands = [f["val"]] + distr
            rng.shuffle(cands)
            items.append({"key_idx": int(ki), "prompt_ids": f["prompt_ids"],
                          "cands": cands, "tgt": cands.index(f["val"])})
        det = []
        for it in items:
            ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0]
                   for c in it["cands"]]
            P = len(it["prompt_ids"])
            ok_draw = 0
            for _ in range(N_DRAWS):
                seq = torch.tensor([it["prompt_ids"] + [c] for c in ids],
                                   dtype=torch.long, device=D90.DEV)
                with torch.no_grad():
                    lg = model(input_ids=seq).logits.float()
                idx = torch.arange(len(ids), device=D90.DEV)
                pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)]
                ok_draw += int(int(pick.argmax().item()) == it["tgt"])
            det.append({"ok": ok_draw == N_DRAWS})
        acc_q, nq = D90.acc_by_question(items, det)
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]
    return float(acc_q), int(nq)


# ---------------------------------------------------------------- 装置快照
def w_vec(st):
    out = {}
    for li, m in st.mems.items():
        out[li] = D90.W_of(m).detach().clone()
    return out


def w_md5(st):
    h = hashlib.sha256()
    for li in sorted(st.mems):
        t = D90.W_of(st.mems[li]).detach().to(torch.float64).cpu().contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def max_dw(before, st):
    m = 0.0
    for li, m_ in st.mems.items():
        d = float((D90.W_of(m_) - before[li]).abs().max())
        m = max(m, d)
    return m


# ---------------------------------------------------------------- 一臂
def run_device(tag, allow_write, seed):
    tok, model, facts, chunks, owner, g, st = BASE[seed]
    keys = TRAIN_KEYS[seed]

    # ---- 阶段② 之前：完全复位到「阶段①写后」的同一状态
    E.restore_w(st, SNAP[seed]["w"])
    G.restore_read(st, SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
        m.lam = float(G.LAM)
        m.eta = float(G.ETA_WRITE)
    w_before_md5 = w_md5(st)
    calls_before = {li: m.write_calls for li, m in st.mems.items()}
    before = w_vec(st)

    t0 = time.time()
    rng = random.Random(1000 + seed % 100)          # 与 D90 同源 ⇒ 两装置批数据逐位相同
    losses, viol, div = train_read_task_flag(
        model, st, tok, facts, keys, rng, allow_write)

    calls_after = {li: m.write_calls for li, m in st.mems.items()}
    d_calls = {li: calls_after[li] - calls_before[li] for li in calls_after}
    dw = max_dw(before, st)
    w_after_md5 = w_md5(st)

    acc, nq = eval_acc(model, st, tok, facts, keys, seed)
    s90, _ = D90.storage_diag(model, st, facts, owner, chunks)
    secs = time.time() - t0

    rec = {
        "device": tag, "allow_write": bool(allow_write), "seed": seed,
        "w_calls_delta": d_calls,
        "w_calls_delta_total": int(sum(d_calls.values())),
        "max_delta_w": dw,
        "w_md5_before_phase2": w_before_md5,
        "w_md5_after_phase2": w_after_md5,
        "w_changed": bool(w_before_md5 != w_after_md5),
        "acc_train": acc, "n_questions": nq,
        "s90_report_only": float(s90),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "violations": int(viol), "diverged": bool(div),
        "n_train_keys": len(keys), "read_steps": D90.READ_STEPS,
        "n_layers": len(st.mems), "seconds": round(secs, 1),
    }
    # 复位，供下一臂使用
    E.restore_w(st, SNAP[seed]["w"])
    G.restore_read(st, SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False
    return rec


# ---------------------------------------------------------------- 装置装配
def ensure(seed):
    if seed in BASE:
        return
    tok, model, facts, chunks, owner, train_keys, g, st = G.build_seed(seed)
    BASE[seed] = (tok, model, facts, chunks, owner, g, st)
    TRAIN_KEYS[seed] = list(train_keys)
    D90.write_phase(model, st, chunks)
    SNAP[seed] = {"w": E.snapshot_w(st), "r": G.snap_read(st)}
    ANCHORS[seed] = G.measure(model, st, facts, owner, chunks)
    E.restore_w(st, SNAP[seed]["w"])
    G.restore_read(st, SNAP[seed]["r"])


# ---------------------------------------------------------------- Stage A
def _norm_ast(fn):
    """把函数体规范化成可比的 AST 文本（去掉函数名与 docstring 差异）。"""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    fdef = tree.body[0]
    fdef.name = "_X"
    # 去掉 docstring
    if (fdef.body and isinstance(fdef.body[0], ast.Expr)
            and isinstance(fdef.body[0].value, ast.Constant)
            and isinstance(fdef.body[0].value.value, str)):
        fdef.body = fdef.body[1:]
    return fdef


def _flag_assign_diffs(a_fn, b_fn):
    """返回两函数体中**仅**与 `no_write` 赋值有关的差异描述列表。"""
    A, B = _norm_ast(a_fn), _norm_ast(b_fn)
    sa = [ast.unparse(n) for n in A.body]
    sb = [ast.unparse(n) for n in B.body]
    diffs = []
    for i, (x, y) in enumerate(zip(sa, sb)):
        if x != y:
            diffs.append((i, x, y))
    if len(sa) != len(sb):
        diffs.append(("len", len(sa), len(sb)))
    return diffs


def stage_a():
    seed = SEEDS[0]
    ensure(seed)
    ok = {}
    det = {}

    # ---- A136L-1：装置 B 与 stock 的 AST 差异只在两处 no_write 赋值
    diffs = _flag_assign_diffs(D90.train_read_task, train_read_task_flag)
    only_flag = bool(diffs) and all(
        ("no_write" in str(x) and "no_write" in str(y)) for _, x, y in diffs
        if _ != "len")
    ok["A136L-1_ast_only_flag"] = bool(len(diffs) == 2 and only_flag)
    det["1"] = ("AST 差异 %d 处：%s" % (len(diffs), [
        ("%s ⟶ %s" % (str(x)[:60], str(y)[:60])) for _, x, y in diffs]))

    # ---- A136L-2：工作例（写次数账）
    exp_total = READ_STEPS * EXPECT_LAYERS
    ok["A136L-2_worked"] = bool(exp_total == 1800)
    det["2"] = "手算 600 步 × %d 层 = %d（须 == 1800）" % (EXPECT_LAYERS, exp_total)

    # ---- 跑两台装置（短窗不适用：阶段②步数就是自变量之一，必须足额）
    recA = run_device("A", False, seed)
    recB = run_device("B", True, seed)
    for r in (recA, recB):
        print("    %-4s allow_write=%-5s calls=%-5d maxΔW=%.3e acc=%.4f S90=%.4f (%.0fs)"
              % (r["device"], r["allow_write"], r["w_calls_delta_total"],
                 r["max_delta_w"], r["acc_train"], r["s90_report_only"], r["seconds"]),
              flush=True)

    # ---- A136L-3：装置 A 的状态通道确实关着
    ok["A136L-3_A_closed"] = bool(
        recA["w_calls_delta_total"] == 0 and recA["max_delta_w"] == 0.0
        and not recA["w_changed"])
    det["3"] = ("A：w_calls 增量 %d（须 0）、max|ΔW|=%.1f（须 0.0）、md5 未变=%s"
                % (recA["w_calls_delta_total"], recA["max_delta_w"],
                   not recA["w_changed"]))

    # ---- A136L-4：装置 B 的写通道确实开着
    ok["A136L-4_B_open"] = bool(
        all(v == READ_STEPS for v in recB["w_calls_delta"].values())
        and recB["max_delta_w"] > 0.0 and recB["w_changed"])
    det["4"] = ("B：逐层 w_calls 增量 %s（须各 600）、max|ΔW|=%.3e（须 >0）、md5 已变=%s"
                % (sorted(set(recB["w_calls_delta"].values())),
                   recB["max_delta_w"], recB["w_changed"]))

    # ---- A136L-5：★★ 反例哨兵 —— A 的旗标显式置假后 w_calls 必须由 0 变正
    recS = run_device("A'", True, seed)          # 同一装置+同一状态，只把旗标打开
    ok["A136L-5_sentinel"] = bool(
        recA["w_calls_delta_total"] == 0 and recS["w_calls_delta_total"] > 0)
    det["5"] = ("哨兵：A=0 ⟶ A'(旗标打开)=%d（须 >0）⇒ V-L-1 有鉴别力"
                % recS["w_calls_delta_total"])

    # ---- A136L-6：装置一致性（两装置阶段②前 W 逐位相同）
    ok["A136L-6_same_w_pre"] = bool(
        recA["w_md5_before_phase2"] == recB["w_md5_before_phase2"])
    det["6"] = "阶段②前 W md5：A=%s… B=%s…" % (
        recA["w_md5_before_phase2"][:16], recB["w_md5_before_phase2"][:16])

    # ---- A136L-7：读侧确实被训练（否则 acc 不变是平凡结论）
    ok["A136L-7_read_trained"] = bool(
        all(r["loss_first"] is not None and r["loss_last"] is not None
            and math.isfinite(r["loss_first"]) and math.isfinite(r["loss_last"])
            for r in (recA, recB)))
    det["7"] = ("读侧损失：A %.4f→%.4f · B %.4f→%.4f（须有限）"
                % (recA["loss_first"], recA["loss_last"],
                   recB["loss_first"], recB["loss_last"]))

    print("\n===== Stage A =====")
    for k in sorted(ok):
        num = k.split("_")[0].replace("A136L-", "")
        print("  %s %-26s：%s" % ("✓" if ok[k] else "✗", k, det.get(num, "")))
    allok = all(ok.values())
    print("\n  %s" % ("★★ Stage A 全过 —— 可进正式轮" if allok
                      else "✗✗ Stage A 有红 —— 不得进正式轮"))

    d = {"seed": seed, "assertions": ok, "detail": det,
         "recA": recA, "recB": recB, "recS": recS,
         "n_layers": EXPECT_LAYERS, "read_steps": READ_STEPS}
    (OUT / "p136l_stageA.json").write_text(
        json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136l_stageA.json"))
    return 0 if allok else 1


# ---------------------------------------------------------------- 正式轮
def do_seed(seed):
    ensure(seed)
    recs = []
    for tag, aw in (("A", False), ("B", True)):
        r = run_device(tag, aw, seed)
        recs.append(r)
        print("    %-4s allow_write=%-5s calls=%-5d maxΔW=%.3e acc=%.4f S90=%.4f (%.0fs)"
              % (r["device"], r["allow_write"], r["w_calls_delta_total"],
                 r["max_delta_w"], r["acc_train"], r["s90_report_only"], r["seconds"]),
              flush=True)
    dA = [r for r in recs if r["device"] == "A"][0]
    dB = [r for r in recs if r["device"] == "B"][0]
    doc = {"seed": seed, "arms": recs,
           "delta": dB["acc_train"] - dA["acc_train"],
           "anchor_s90_pre": ANCHORS[seed],
           "n_train_keys": len(TRAIN_KEYS[seed]),
           "n_layers": len(BASE[seed][6].mems)}
    (OUT / ("p136l_seed%d.json" % seed)).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("    δ = %+.4f" % doc["delta"], flush=True)
    return doc


# ---------------------------------------------------------------- 判据聚合
def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    if not v:
        return None
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def agg():
    docs = []
    for s in SEEDS:
        p = OUT / ("p136l_seed%d.json" % s)
        if not p.exists():
            print("  ✗ 缺 %s" % p)
            return 1
        docs.append(json.loads(p.read_text(encoding="utf-8")))

    crit, detail, rep = {}, {}, {}

    # V-L-1 装置 A 状态通道关
    a_ok = []
    for d in docs:
        a = [r for r in d["arms"] if r["device"] == "A"][0]
        a_ok.append(a["w_calls_delta_total"] == 0 and a["max_delta_w"] == 0.0
                    and not a["w_changed"])
    crit["V-L-1_A_closed"] = bool(sum(a_ok) == len(docs))
    detail["V-L-1"] = "A 关着（calls==0 且 |ΔW|==0 且 md5 未变）：%d/%d" % (
        sum(a_ok), len(docs))

    # V-L-2 装置 B 写通道开
    b_ok = []
    for d in docs:
        b = [r for r in d["arms"] if r["device"] == "B"][0]
        b_ok.append(all(v == READ_STEPS for v in b["w_calls_delta"].values())
                    and b["max_delta_w"] > 0.0 and b["w_changed"])
    crit["V-L-2_B_open"] = bool(sum(b_ok) == len(docs))
    detail["V-L-2"] = "B 开着（逐层 600 且 |ΔW|>0 且 md5 已变）：%d/%d" % (
        sum(b_ok), len(docs))

    # V-L-3 反例哨兵（从 Stage A 读）
    sa_p = OUT / "p136l_stageA.json"
    if sa_p.exists():
        sa = json.loads(sa_p.read_text(encoding="utf-8"))
        crit["V-L-3_sentinel"] = bool(sa["assertions"].get("A136L-5_sentinel"))
        detail["V-L-3"] = "哨兵：A=0 ⟶ A'(旗标打开)=%d（须 >0）" % \
            sa["recS"]["w_calls_delta_total"]
    else:
        crit["V-L-3_sentinel"] = False
        detail["V-L-3"] = "缺 Stage A 读数 ⇒ 无法判"

    # V-L-4 主判据
    deltas = [d["delta"] for d in docs]
    big = [abs(x) >= DELTA for x in deltas]
    signs = [1 if x > 0 else (-1 if x < 0 else 0) for x in deltas]
    n_big = sum(big)
    same_sign = len(set(signs)) == 1 and 0 not in signs
    all_small = all(abs(x) < DELTA for x in deltas)
    if n_big >= 2 and same_sign:
        crit["V-L-4_main"] = True
        verdict = "C136L-WRITES-CHANGE-OUTCOME"
    elif all_small:
        crit["V-L-4_main"] = False
        verdict = "C136L-WRITES-INERT"
    else:
        crit["V-L-4_main"] = False
        verdict = "C136L-INCONCLUSIVE"
    detail["V-L-4"] = ("δ_s = %s；|δ|≥%.2f 的 seed %d/%d；符号一致=%s ⇒ %s"
                       % (["%+.4f" % x for x in deltas], DELTA, n_big, len(deltas),
                          same_sign, verdict))

    # V-L-5 数值有效
    v5 = all(r["acc_train"] is not None and math.isfinite(r["acc_train"])
             and 0.0 <= r["acc_train"] <= 1.0 and not r["diverged"]
             for d in docs for r in d["arms"])
    crit["V-L-5_valid"] = bool(v5)
    detail["V-L-5"] = "acc 有限且 ∈[0,1]；无发散"

    # V-L-6 结构自洽
    v6 = all(d["n_train_keys"] == 16 and r["read_steps"] == READ_STEPS
             and r["n_layers"] == EXPECT_LAYERS
             for d in docs for r in d["arms"])
    crit["V-L-6_structure"] = bool(v6)
    detail["V-L-6"] = "n_train_keys==16、read_steps==%d、n_layers==%d（两装置逐位相同）" % (
        READ_STEPS, EXPECT_LAYERS)

    # V-L-7 装置一致性（两装置阶段②前 W 逐位相同）
    v7 = all([r for r in d["arms"] if r["device"] == "A"][0]["w_md5_before_phase2"]
             == [r for r in d["arms"] if r["device"] == "B"][0]["w_md5_before_phase2"]
             for d in docs)
    crit["V-L-7_same_w"] = bool(v7)
    detail["V-L-7"] = "阶段②前 W md5 两装置逐位相同：%s" % v7

    # ---- 报告项
    rep["accA"] = [("%d" % d["seed"],
                    [r for r in d["arms"] if r["device"] == "A"][0]["acc_train"])
                   for d in docs]
    rep["accB"] = [("%d" % d["seed"],
                    [r for r in d["arms"] if r["device"] == "B"][0]["acc_train"])
                   for d in docs]
    rep["deltas"] = deltas
    rep["s90"] = [(d["seed"],
                   [r for r in d["arms"] if r["device"] == "A"][0]["s90_report_only"],
                   [r for r in d["arms"] if r["device"] == "B"][0]["s90_report_only"])
                  for d in docs]
    rep["calls"] = [(d["seed"],
                     [r for r in d["arms"] if r["device"] == "A"][0]["w_calls_delta_total"],
                     [r for r in d["arms"] if r["device"] == "B"][0]["w_calls_delta_total"])
                    for d in docs]
    rep["loss"] = [(d["seed"],
                    [r for r in d["arms"] if r["device"] == "A"][0]["loss_first"],
                    [r for r in d["arms"] if r["device"] == "A"][0]["loss_last"],
                    [r for r in d["arms"] if r["device"] == "B"][0]["loss_first"],
                    [r for r in d["arms"] if r["device"] == "B"][0]["loss_last"])
                   for d in docs]

    print("\n===== 判据 =====")
    for k in sorted(crit):
        base = k.split("_")[0]
        print("  %-22s %s ｜%s" % (k, "PASS" if crit[k] else "FAIL",
                                   detail.get(base, detail.get(k, ""))))

    print("\n===== 报告项（不做门）=====")
    print("  acc_train（seed, A, B）：")
    for (s, a), (_, b) in zip(rep["accA"], rep["accB"]):
        print("    seed %s  A=%.4f  B=%.4f  δ=%+.4f" % (s, a, b, b - a))
    print("  ★ S90（**仅报告**；分母会动，不得用于论证）：")
    for s, a, b in rep["s90"]:
        print("    seed %d  A=%.4f  B=%.4f" % (s, a, b))
    print("  ★ 阶段② 写次数（A, B）：")
    for s, a, b in rep["calls"]:
        print("    seed %d  A=%d  B=%d" % (s, a, b))
    print("  ★ 读侧损失（A first→last, B first→last）：")
    for s, a1, a2, b1, b2 in rep["loss"]:
        print("    seed %d  A %.4f→%.4f  B %.4f→%.4f" % (s, a1, a2, b1, b2))

    # 守卫红 ⇒ 装置坏，优先于判决
    guard_red = [k for k in ("V-L-1_A_closed", "V-L-2_B_open", "V-L-3_sentinel",
                             "V-L-7_same_w") if not crit[k]]
    if guard_red:
        verdict = "C136L-DEVICE-BROKEN"
        print("\n  ✗✗ 守卫红（%s）⇒ **C136L-DEVICE-BROKEN**，判决不成立"
              % ", ".join(guard_red))
    else:
        print("\n  ★★ 判决：%s" % verdict)

    out = {"criteria": crit, "detail": detail, "report": rep,
           "verdict": verdict, "guard_red": guard_red, "delta_threshold": DELTA}
    (OUT / "p136l_agg.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136l_agg.json"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()
    if a.stage_a:
        return stage_a()
    if a.seed is not None:
        do_seed(a.seed)
        return 0
    if a.agg:
        return agg()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())