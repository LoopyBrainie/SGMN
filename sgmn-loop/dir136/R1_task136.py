#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-136 · R1 —— `§7.2-7`「前向任务收益」用**两区独立配对 NLL** 重测（内容身份为自变量）

卡片：`revolve/DIR-136/DIRECTION_rev136_v10.md`（rev 1.0）

★ **逐字派生自 `dir135/R1_task135.py`**。**只改四处**（卡片 §10）：
  1. **阶段③**：`run_arm` 的写入后插入「训练后重建写」（`k_sq_probe` → 逐层钳 `η` →
     `write_phase` → 复原 `η`），`TARGET=0.5` 冻结；逐字取自 `dir136/probes/probe136n2_rewrite.py`。
  2. **`SEEDS` 扩到 6 个**（卡片 §4.4 `seeds_benefit = 6`）：原 3 个 + `20271203`/`20271210`/`20261105`。
  3. **新增 `--stage rho`**：`ρ` 扫描**只测 `S90_post`、不读 `NLL`**（卡片 §4.3 预注册 ③）。
  4. **判据换成两区独立随机化检验**（sign-flip，`B=20000`，`α_region=5.0e-4`）：
     区 A = `train_keys`、区 B = `eval_keys`，各 `16×6 = 96` 对；**两区各自判、不合并**。
其余（`make_stack`/`write_phase`/`train_read_task`/`measure_nll_by_fact`/`make_sigma`/
`solve_gamma_star`）**一字不改**（卡片 §10）。

★★ **`DEF-390-01`（必须记住）**：`S90 = ‖Wk−v‖/‖v‖` 而写规则的**目标函数**恰是让 `Wk ≈ v`
⇒ 阶段③ 的重建写**必然**把 `S90` 压小 ⇒ `S136-3`（`S90_post ≤ 0.5`）**由构造成立、恒过、
无筛选力**，它证明的是「装置按设计装好了」，**不是**「内容有价值」。
⇒ `§7.2-7` 的答案**只能**由判据（区 A / 区 B）给出；守卫 ① 只提供装置资格。

★★ `S136-4` 为何是 `600` 而不是 `599`（本卡实现时核过，勿再疑）：
`write()` 在 `prev_hs is None` 时**早退**。新建栈的阶段① 首块无 `prev_hs` ⇒ `len(chunks)−1 = 599`；
而**阶段③ 在阶段② 之后**，`prev_hs` 已被训练填满 ⇒ 600 块**全部**写入 ⇒ **600**。
两者不同源于**调用位置**，不是矛盾。归档 `P136-0N2-REPORT.md` §1 逐行写 `600×3`，与卡片一致。

判据（**一字不得改**，卡片 §4.5）：
`Δ_NLL(f,s) = NLL_MIS(f,s) − NLL_MEM(f,s)`；单侧配对随机化检验（统计量 = 均值，`B=20000`）；
`p ≤ 5.0e-4` 且 ≥`5/6` seed 均值同号为正 ⇒ 该区 `CONFIRMED`；
`p ≤ 5.0e-4` 但同号 `<5/6` ⇒ `MIXED-SIGN`；`p > 5.0e-4` ⇒ `FALSIFIED`。
任一守卫失败 ⇒ `CENSORED` / `DEVICE-FAILED`（判据从未被计算，**不得**记 FAIL）。
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent                 # dir136
_ROOT = _HERE.parent                                           # sgmn-loop
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "dir90"))

import R1_task90 as D90                                        # noqa: E402

OUT = _HERE / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT                    # ★ import 会把 OUT 指到 dir90/out，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.0）
RHO = 0.2966                     # §4.3 冻结目标注入比（判据侧不变）
E_STAR = 0.42511576414108276     # ★ 只作交叉核对（`DEF-135-01`），**不进** γ* 公式
RHO_REPRO = 0.049648338192185455  # §4.3 复现锚点（`γ=GAMMA0` 的**实测**比值）
FP_TOL = 1e-6                    # 不动点收敛：|Δγ/γ|
FP_MAX = 8                       # ★ 卡片 §8 `S136-2`：≤ 8 轮（dir135 原为 6）
S2_TOL = 0.01                    # 达成比值的相对容差

# ★ 判据常量：卡片 §4.4 机器可读块（逐项对应，不手写推导）
ALPHA_TOTAL = 0.001              # `alpha_total`
N_REGION = 2                     # 两区：A=训练键、B=留出键
ALPHA_REGION = ALPHA_TOTAL / N_REGION   # `alpha_region = 5.0e-4`（由上式现算，K20）
BOOT_B = 20000                   # `boot_B`：随机化检验重抽次数
SIGN_MIN_SEEDS = 5               # `sign_min_seeds`：≥5/6 seed 同号
SEEDS_BENEFIT = 6                # `seeds_benefit`
SEEDS_RHO = 3                    # `seeds_rho`
RHO_BENEFIT = 0.2966             # `rho_benefit`：收益**只**在此点测
S90_GATE = 0.5                   # `s90_gate`
S90_ANCHOR_GOOD = 0.1999         # `s90_anchor_good`（只作交叉核对）
TARGET = 0.5                     # `target_contraction`：阶段③ 稳定步长目标收缩量
RHO_GRID = (0.05, 0.15, 0.2966, 0.45, 0.60)   # §4.3 冻结网格

# ★ `K12`：原 3 个 seed **不手写**，直接继承 `dir90`；本卡只新增后 3 个（§4.4 `seeds_benefit=6`）。
SEEDS6 = list(D90.SEEDS) + [20271203, 20271210, 20261105]

ARMS = ("OFF", "INJ", "MEM", "MIS", "ORACLE")
ETAR = D90.ETA_WRITE             # 3e-5（逐字继承）
GAMMA0 = D90.GAMMA0              # 0.05（复现锚点用）

RES = {"dir": "DIR-136", "round": "R1", "card": "DIRECTION_rev136_v10.md",
       "rho": RHO, "e_star": E_STAR, "rho_repro": RHO_REPRO,
       "alpha_total": ALPHA_TOTAL, "alpha_region": ALPHA_REGION,
       "boot_B": BOOT_B, "sign_min_seeds": SIGN_MIN_SEEDS,
       "rho_grid": list(RHO_GRID), "s90_gate": S90_GATE, "target": TARGET,
       "n_facts": D90.N_FACTS, "n_train_keys": D90.N_TRAIN_KEYS,
       "mount": D90.MOUNT, "eta_write": ETAR, "model": D90.MODEL, "arms": ARMS,
       "stageA": [], "gamma": {}, "arms": {}, "nll": {}, "crit": {}}


def rec(name, passed, detail, value=None):
    RES["stageA"].append({"name": name, "ok": bool(passed), "detail": detail, "value": value})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(passed)


def dump(name):
    (OUT / name).write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- ρ 扫描（预注册 ③）
# ★ `solve_gamma_star` 把 `RHO` 写成模块常量（卡片要求该函数**一字不改**），
#   故另加一个带 `rho` 参数的薄封装：不动点方程完全相同，只换比例常数。
def _solve_gamma_star_at(model, chunks, seed, rho, tail=200):
    """解 `γ_{k+1} = ρ·‖h̄(γ_k)‖/‖m̄(γ_k)‖`，返回 `γ*`（不写 `RES`）。"""
    g = 0.0
    for k in range(FP_MAX):
        st = D90.make_stack(gamma=g, seed=seed)
        D90.write_phase(model, st, chunks)
        hbar, mbar, _ = measure_h_m(model, st, chunks, tail=tail)
        g_next = rho * hbar / mbar
        st.remove()
        if k > 0 and abs(g_next - g) / max(abs(g_next), 1e-30) < FP_TOL:
            return g_next
        g = g_next
    return g


# ---------------------------------------------------------------- 阶段③ 的两个助手
# ★ 逐字取自 `dir136/probes/probe136n2_rewrite.py`（`P136-0N2`，已判 `CONFIRMED`）。
def k_sq_probe(model, st, chunks):
    """训练后逐层 `max ‖k‖²`。★ `k` 只由 `prev_hs` 与 `Pk` 决定，**与 `W` 无关**。

    故逐块恢复 `W` 快照不影响 `k`，但能阻止探针本身把 `W` 推到发散。
    `last_k_sq` 由装置在 `write()` 内记录（`rev 1.3`「仅诊断用，不改任何行为」）。
    """
    snap = {li: D90.W_of(m).clone() for li, m in st.mems.items()}
    saved = {li: m.no_write for li, m in st.mems.items()}
    acc = {li: 0.0 for li in st.mems}
    for m in st.mems.values():
        m.no_write = False
    try:
        with torch.no_grad():
            for ids in chunks:
                model(input_ids=ids.to(D90.DEV))
                for li, m in st.mems.items():
                    acc[li] = max(acc[li], float(m.last_k_sq))
                for li, m in st.mems.items():
                    m.Wfull.copy_(snap[li])          # 阻断探针自身造成的 W 漂移
    finally:
        with torch.no_grad():                    # ★ 还原在 no_grad 外会触发 leaf-inplace 错误
            for li, m in st.mems.items():
                m.no_write = saved[li]
                m.Wfull.copy_(snap[li])          # 严格还原
    return acc


def rewrite_phase3(model, st, chunks, target=TARGET):
    """阶段③：逐层钳 `η` 后**重建写**，再复原 `η`。返回可审计台账。

    `eta_li = min(eta0_li, TARGET/(ALPHA·k_sq_li))`（卡片 §4.1，`TARGET=0.5` 冻结）。
    ★ `eta_li` **只依赖 `‖k‖²`、不看 `S90`** ⇒ 不构成结局依赖选择（`P136-0N` §5③）。
    ★ `write_calls` 增量 = `600 × 3 层`（`prev_hs` 已被阶段② 填满 ⇒ 600 块全写，见模块 docstring）。
    """
    ksq = k_sq_probe(model, st, chunks)
    eta0 = {li: float(m.eta) for li, m in st.mems.items()}
    eta_eff, contraction = {}, {}
    for li, m in st.mems.items():
        lim = target / max(float(D90.ALPHA) * max(ksq[li], 1e-30), 1e-30)
        eta_eff[li] = float(min(eta0[li], lim))
        contraction[li] = eta_eff[li] * float(D90.ALPHA) * ksq[li]
    wc_before = {li: int(m.write_calls) for li, m in st.mems.items()}
    err = None
    try:
        for li, m in st.mems.items():
            m.eta = eta_eff[li]
        try:
            D90.write_phase(model, st, chunks)
        finally:
            for li, m in st.mems.items():
                m.eta = eta0[li]
    except Exception as e:                                   # noqa: BLE001
        err = "%s: %s" % (type(e).__name__, str(e)[:180])
    wc_after = {li: int(m.write_calls) for li, m in st.mems.items()}
    delta = {li: int(wc_after[li] - wc_before.get(li, 0)) for li in wc_after}
    return {"k_sq": {str(k): v for k, v in ksq.items()},
            "eta0": {str(k): v for k, v in eta0.items()},
            "eta_eff": {str(k): v for k, v in eta_eff.items()},
            "contraction": {str(k): v for k, v in contraction.items()},
            "write_calls_before": {str(k): v for k, v in wc_before.items()},
            "write_calls_after": {str(k): v for k, v in wc_after.items()},
            "write_calls_delta": {str(k): v for k, v in delta.items()},
            "eta_restored": all(abs(float(m.eta) - eta0[li]) <= 1e-12
                                for li, m in st.mems.items()),
            "error": err}


# ---------------------------------------------------------------- 判据：单侧配对随机化检验
def rand_test_p(deltas, B=BOOT_B, stat="mean", seed=20261360):
    """单侧配对随机化检验（sign-flip）：H1 = 均值 > 0。返回 `(p, obs, null_sd)`。

    ★ 统计量 = 均值（幅度不被丢弃），而非符号计数（卡片 §4.5：符号检验在此装置功效仅 ≈ 0.32）。
    ★ 精确性：在符号可交换下，sign-flip 给出**精确** p，与分布形状无关（`K22`）。
    ★ `seed` 固定 ⇒ 可复现；`B` 由 `boot_B` 冻结。
    """
    xs = [float(v) for v in deltas]
    n = len(xs)
    if n == 0:
        return None, None, None
    obs = float(np.mean(xs)) if stat == "mean" else float(np.sum(xs))
    rng = np.random.default_rng(seed)
    cnt, null = 0, []
    a = np.asarray(xs, dtype=np.float64)
    for _ in range(B):
        s = rng.integers(0, 2, size=n) * 2 - 1
        v = float(np.mean(a * s)) if stat == "mean" else float(np.sum(a * s))
        null.append(v)
        if v >= obs - 1e-15:
            cnt += 1
    return (cnt + 1.0) / (B + 1.0), obs, float(np.std(null))


# ---------------------------------------------------------------- MIS 的置换 σ
def make_sigma(n, values, seed=1351, tries=100000):
    """无不动点**双射** σ，且**在值层面**也无不动点（`σ(i)≠i` 且 `values[σ(i)]≠values[i]`）。

    ★ `S135-6` 的三个约束：同一多重集（置换必满足）、双射、无不动点。
      ★ 值层面必须单独查：值池 27 个 < 事实 32 条 ⇒ **有多值重复**，`σ(i)≠i` **不保证**
        `values[σ(i)] ≠ values[i]`。卡片 §3 的原意是「没有任何一条事实的真值恰好被写入」，
        故以**值**为准（这条比 `σ(i)≠i` 更强，且是卡片语义的正确读法）。
    """
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(tries):
        s = idx[:]
        rng.shuffle(s)
        if any(s[i] == i for i in range(n)):
            continue
        if any(values[s[i]] == values[i] for i in range(n)):
            continue
        return s
    raise RuntimeError("找不到满足条件的置换")


def permuted_facts(facts, sigma, tok):
    """`MIS` 臂的写入语料：**键与提示不变**，只把值换成 `facts[σ(i)].val`。"""
    out = []
    for i, f in enumerate(facts):
        v = facts[sigma[i]]["val"]
        g = dict(f)
        g["val_true"] = f["val"]            # 保留真值，供测量层使用（写入用 g["val"]）
        g["val"] = v
        g["sent"] = f"The access code for item {f['key']} is {v}."
        g["val_ids"] = tok(" " + v, add_special_tokens=False)["input_ids"]
        out.append(g)
    return out


# ---------------------------------------------------------------- 测量层（★ 唯一的测量改动）
def measure_nll_by_fact(model, st, facts, tag=""):
    """逐条事实取**真值 token** 的 NLL。写必须已冻结（调用方置 `no_write=True`）。

    返回 `{fact_idx: nll}`，并对**全部**事实算（32 条全部被写入 `W`；留出只表示读出未训过）。
    ★ 这是判据量的唯一来源（成对、连续、不贴地板）。
    """
    saved = {li: m.no_write for li, m in st.mems.items()}
    for m in st.mems.values():
        m.no_write = True
    try:
        out = {}
        for i, f in enumerate(facts):
            true_val = f.get("val_true", f["val"])      # MIS 臂的 facts 里写入值是置换过的
            out[i] = D90.nll_of_candidate(model, st, f["prompt_ids"],
                                          tok_ids_of(tok_cache["tok"], true_val))
        return out
    finally:
        for li, m in st.mems.items():
            m.no_write = saved[li]


tok_cache = {"tok": None}


def tok_ids_of(tok, word):
    return tok(" " + word, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------- γ 的不动点（rev 1.1 §4.3）
def measure_h_m(model, st, chunks, tail=200):
    """（写入开启下）逐层测 `‖h̄‖`、`‖m̄‖`：token 均值 → 对层算术平均。"""
    hn, mn = {}, {}
    start = max(0, len(chunks) - tail)
    for i, ids in enumerate(chunks):
        model(input_ids=ids.to(D90.DEV))
        if i < start:
            continue
        for li, m in st.mems.items():
            hs = st._hs_in[li]
            hf = hs.reshape(-1, hs.shape[-1])
            hn.setdefault(li, []).append(float(hf.norm(dim=-1).mean()))
            if m.injection is not None:
                mf = m.injection.reshape(-1, m.injection.shape[-1])
                mn.setdefault(li, []).append(float(mf.norm(dim=-1).mean()))
    hbar = sum(sum(v) / len(v) for v in hn.values()) / len(hn)
    mbar = sum(sum(v) / len(v) for v in mn.values()) / len(mn)
    return hbar, mbar, ({li: sum(v) / len(v) for li, v in hn.items()},
                        {li: sum(v) / len(v) for li, v in mn.items()})


def solve_gamma_star(model, facts, chunks, seed, tail=200):
    """不动点 `γ_{k+1} = ρ·‖h̄(γ_k)‖/‖m̄(γ_k)‖`，收敛判据 `|Δγ/γ| < 1e-6`。"""
    hist, g = [], 0.0
    for k in range(FP_MAX):
        st = D90.make_stack(gamma=g, seed=seed)
        D90.write_phase(model, st, chunks)          # 写入开启 ⇒ W 到工作点
        hbar, mbar, (hb, mb) = measure_h_m(model, st, chunks, tail=tail)
        ratio = g * mbar / hbar
        g_next = RHO * hbar / mbar
        hist.append({"iter": k, "gamma_in": g, "h_bar": hbar, "m_bar": mbar,
                     "ratio": ratio, "gamma_next": g_next,
                     "h_by_layer": {str(li): v for li, v in sorted(hb.items())},
                     "m_by_layer": {str(li): v for li, v in sorted(mb.items())}})
        print(f"  [fp {k}] γ_in={g:.8f} ‖h̄‖={hbar:.6f} ‖m̄‖={mbar:.6f} "
              f"ratio={ratio:.8f} ⇒ γ_next={g_next:.8f}", flush=True)
        st.remove()
        if k > 0 and abs(g_next - g) / max(abs(g_next), 1e-30) < FP_TOL:
            hist.append({"converged_at": k, "gamma_star": g_next,
                         "ratio_final": g_next * mbar / hbar})
            return g_next, hist
        g = g_next
    hist.append({"converged_at": None, "gamma_star": g, "ratio_final": hist[-1]["ratio"]})
    return g, hist


# ---------------------------------------------------------------- 单臂
def run_arm(name, seed, tok, model, facts, chunks, train_keys, eval_keys, gamma,
            do_write, trainable, write_facts):
    """跑一臂。`write_facts` = 写入语料用的事实表（MEM 用真值、MIS 用置换值）。

    ★ 本卡在阶段② 之后插入**阶段③**（训练后重建写，逐层钳 `η`），再测 `S90_post`。
    """
    st = D90.make_stack(gamma=gamma, no_write=not do_write, seed=seed)
    t0 = time.time()
    wc = D90.write_phase(model, st, chunks) if do_write else {"n/a": 0}
    viol, diverged, losses = None, False, []
    if trainable:
        # ★ 每臂用**自己**的 (key→value) 映射训读出 ⇒ 记忆化容量同构，只有「值身份」不同
        losses, viol, diverged = D90.train_read_task(model, st, tok, write_facts,
                                                    train_keys, random.Random(1000 + seed % 100))
    # ---- ★ 阶段③（卡片 §4.1）：训练后重建写；**仅对写入臂**（OFF/INJ 无写，谈不上重建）
    ph3 = rewrite_phase3(model, st, chunks) if do_write else None
    s90 = None
    if do_write:
        s90, _ = D90.storage_diag(model, st, write_facts, D90_OWNER["owner"], chunks)
    for m in st.mems.values():
        m.no_write = True
    # ① 判据量：真值 NLL（32 条全部）
    nll_true = measure_nll_by_fact(model, st, facts)
    # ② 诊断：4 选 1 按项/按题准确率（不进判据）
    items = D90.make_eval_items(tok, facts, eval_keys, random.Random(555))
    scorer = lambda p, cs: [D90.nll_of_candidate(model, st, p, c) for c in cs]   # noqa: E731
    acc, _, det = D90.score_and_accuracy(items, scorer)
    acc_q, nq = D90.acc_by_question(items, det)
    fin = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wrel = {}
    for li, m in st.mems.items():
        W, W0 = D90.W_of(m), m.W0.detach()
        wrel[li] = float((W - W0).norm() / max(float(W0.norm()), 1e-30))
    out = {"arm": name, "seed": seed, "gamma": gamma, "acc_item": acc, "acc_q": acc_q,
           "n_q": nq, "n_item": len(items), "s90_med": s90, "violations": viol,
           "diverged": diverged, "phase3": ph3,
           "final_loss": float(np.mean(losses[-50:])) if losses else None,
           "w_absmax": {li: float(D90.W_of(m).abs().max()) for li, m in st.mems.items()},
           "w_rel": wrel, "finite": fin,
           "write_calls": wc, "nll_true": {str(k): v for k, v in sorted(nll_true.items())},
           "sec": round(time.time() - t0, 1)}
    print(f"  [{name} seed={seed}] γ={gamma:.6f} nll̄={np.mean(list(nll_true.values())):.4f} "
          f"acc(题)={acc_q:.3f} S90={s90 if s90 is None else round(s90, 4)} "
          f"viol={viol} div={diverged} {out['sec']}s", flush=True)
    st.remove()
    return out


D90_OWNER = {"owner": None}


# ---------------------------------------------------------------- ORACLE（正对照，S135-1）
def oracle_items(tok, facts, keys=None):
    """事实句在上下文内 + 4 选 1。**按项**计（卡片写「单次命中率」）。"""
    rng = random.Random(31337)
    keys = list(range(len(facts))) if keys is None else keys
    items = []
    for ki in keys:
        f = facts[ki]
        for _ in range(D90.N_DRAWS):
            others = [g["val"] for j, g in enumerate(facts) if g["val"] != f["val"]]
            distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
            cands = [f["val"]] + distr
            rng.shuffle(cands)
            ctx = tok(f"{f['sent']} Question: {f['prompt']}",
                      add_special_tokens=False)["input_ids"]
            items.append({"key_idx": ki, "prompt_ids": ctx,
                          "cand": [(tok_ids_of(tok, c), c == f["val"]) for c in cands]})
    return items


def run_oracle(tok, model, facts, gamma):
    st = D90.make_stack(gamma=gamma, no_write=True, seed=D90.SEEDS[0])
    items = oracle_items(tok, facts)
    scorer = lambda p, cs: [D90.nll_of_candidate(model, st, p, c) for c in cs]   # noqa: E731
    acc, _, det = D90.score_and_accuracy(items, scorer)
    st.remove()
    return acc, len(items), det


# ---------------------------------------------------------------- Stage A
def stage_a(tok, model, facts, chunks, train_keys, eval_keys, sigma):
    """Stage A 十条（卡片 §8）。**任一失败 ⇒ 不得进正式轮**。

    ★ 3 seed 的范围按卡片字面：`S136-2`/`S136-3` 写「3 seed」＝ ρ 扫描的那 3 个（`SEEDS_RHO`）。
    ★ `S136-9` 是**报告**项（非阻断），只跑 `seed[0]`（单调性是 `γ*` 映射的结构性质）。
    """
    print("\n=== Stage A ===", flush=True)
    ok = True
    seeds3 = SEEDS6[:SEEDS_RHO]

    # ---------------- S136-5：σ 四项（先查，后面依赖；纯结构、无 GPU）
    vals = [f["val"] for f in facts]
    same_ms = sorted(vals[s] for s in sigma) == sorted(vals)
    bij = sorted(sigma) == list(range(len(facts)))
    no_fix_idx = all(sigma[i] != i for i in range(len(facts)))
    no_fix_val = all(vals[sigma[i]] != vals[i] for i in range(len(facts)))
    ok &= rec("S136-5", same_ms and bij and no_fix_idx and no_fix_val,
              "sigma: multiset=%s bij=%s nofix_idx=%s nofix_val=%s"
              % (same_ms, bij, no_fix_idx, no_fix_val))

    # ---------------- S136-8：两区分区互斥且穷尽
    tr, ev = set(train_keys), set(eval_keys)
    ok &= rec("S136-8",
              len(tr) + len(ev) == len(facts) and not (tr & ev),
              "train=%d eval=%d union=%d (need %d) inter=%d"
              % (len(tr), len(ev), len(tr | ev), len(facts), len(tr & ev)),
              value={"train_n": len(tr), "eval_n": len(ev)})

    # ---------------- S136-1：ORACLE 正对照（尺子能力门，D-108 缺的那一项）
    acc_o, n_o, _ = run_oracle(tok, model, facts, 0.0)
    RES["oracle"] = {"acc_item": acc_o, "n_item": n_o}
    ok &= rec("S136-1", acc_o >= 0.90,
              "ORACLE acc_item=%.4f (need >=0.90) n_item=%d" % (acc_o, n_o),
              value=acc_o)

    # ---------------- S136-2：γ* 不动点（3 seed，<=8 轮，|Δγ/γ|<1e-6）
    for seed in seeds3:
        g_star, hist = solve_gamma_star(model, facts, chunks, seed)
        RES["gamma"][str(seed)] = {"gamma_star": g_star, "hist": hist}
        conv = hist[-1].get("converged_at") is not None
        ratio = hist[-1]["ratio_final"]
        dev = abs(ratio - RHO) / RHO
        mbar = [h for h in hist if "m_bar" in h][-1]["m_bar"]
        ok &= rec("S136-2|%d" % seed, conv and dev < S2_TOL,
                  "gamma_fp conv_at=%s gamma*=%.8f ratio=%.8f dev=%.3e m_bar=%.6f"
                  % (hist[-1].get("converged_at"), g_star, ratio, dev, mbar),
                  value={"gamma_star": g_star, "ratio": ratio, "dev": dev,
                         "iters": len([h for h in hist if "iter" in h])})

    # ---------------- S136-10：复现锚 —— OFF 臂 3 seed 的 NLL 均值两两差异 < 1e-12
    #   `OFF`：gamma=0、no_write ⇒ 残流不被改动 ⇒ 与 seed 无关（结构上应恒等）。
    off_means = {}
    for seed in seeds3:
        st = D90.make_stack(gamma=0.0, no_write=True, seed=seed)
        nll = measure_nll_by_fact(model, st, facts)
        off_means[str(seed)] = float(np.mean(list(nll.values())))
        st.remove()
    ov = list(off_means.values())
    spread = max(ov) - min(ov)
    ok &= rec("S136-10", spread < 1e-12,
              "OFF nll means=%s spread=%.3e (need <1e-12; D-168 anchor 14.963865786790842)"
              % ({k: round(v, 12) for k, v in off_means.items()}, spread),
              value=off_means)

    # ---------------- S136-4 + S136-3 + S136-6 + S136-7：跑 MEM 臂（3 seed）
    g1 = RES["gamma"][str(seeds3[0])]["gamma_star"]
    mem_rows, expect_delta = {}, len(chunks)
    for seed in seeds3:
        g = RES["gamma"][str(seed)]["gamma_star"]
        r = run_arm("MEM", seed, tok, model, facts, chunks, train_keys, eval_keys,
                    g, True, True, facts)
        RES["nll"][f"MEM_S136|{seed}"] = r.pop("nll_true")
        RES["arms"][f"MEM_S136|{seed}"] = r
        ph3 = r.get("phase3") or {}
        delta = ph3.get("write_calls_delta") or {}
        eta_eff = ph3.get("eta_eff") or {}
        mem_rows[str(seed)] = {"s90_post": r.get("s90_med"), "delta": delta,
                               "eta_eff": eta_eff, "finite": r.get("finite"),
                               "w_rel": r.get("w_rel"), "error": ph3.get("error")}
        dump("stageA.json")

    # S136-4：阶段③ write_calls 增量 = 600 × 3 层（= len(chunks) 逐层），且 eta_li > 0 全部层
    want = expect_delta
    d_ok = all(all(int(v) == want for v in (row["delta"] or {}).values())
               and len(row["delta"] or {}) == len(D90.MOUNT)
               for row in mem_rows.values())
    e_ok = all(all(float(v) > 0.0 for v in (row["eta_eff"] or {}).values())
               and len(row["eta_eff"] or {}) == len(D90.MOUNT)
               for row in mem_rows.values())
    ok &= rec("S136-4", d_ok and e_ok,
              "phase3 write_calls delta per seed=%s (need %d per layer x %d layers); eta_eff>0=%s"
              % ({s: r["delta"] for s, r in mem_rows.items()}, want, len(D90.MOUNT), e_ok),
              value={s: r["delta"] for s, r in mem_rows.items()})

    # S136-3：MEM 臂 S90_post <= 0.5（全部 3 seed）★ 必须打印 DEF-390-01 标注
    s90s = {s: r["s90_post"] for s, r in mem_rows.items()}
    s90_ok = all(v is not None and float(v) <= S90_GATE for v in s90s.values())
    ok &= rec("S136-3", s90_ok,
              "MEM S90_post=%s gates<=%.2f"
              % ({k: (None if v is None else round(float(v), 4)) for k, v in s90s.items()},
                 S90_GATE),
              value=s90s)
    print("  ★★ DEF-390-01: S136-3 通过**不是证据**。", flush=True)
    print("  S90 正是写规则的目标函数 ⇒ 重建写必然把它压小。", flush=True)
    print("  本条只证明「装置按设计装好」；§7.2-7 的答案", flush=True)
    print("  只能由判据（区 A / 区 B）给出。", flush=True)

    # S136-6：W 全层有限；||W-W0||/||W0|| 三 seed 同量级（不跨数量级）
    fin = all(bool(r["finite"]) for r in mem_rows.values())
    # ★ 「三 seed 同量级」= **逐层**看三个 seed 之间的比值，**不是**跨层比。
    #   归档 `P136-0N2-REPORT.md` §1 实测逐层为 9.50e-04 / 3.574e-02 / 3.880e-02 ⇒
    #   层间本就差 ~40 倍；若按跨层比会**必然假红**（`DEF-392-02`，首版即此错）。
    by_layer = {}
    for li in D90.MOUNT:
        vs = []
        for r in mem_rows.values():
            w = (r["w_rel"] or {}).get(li, (r["w_rel"] or {}).get(str(li)))
            if w is not None:
                vs.append(float(w))
        if vs:
            by_layer[str(li)] = vs
    mag_ok = True
    for li, vs in by_layer.items():
        pos = [v for v in vs if v > 0]
        if pos and (max(pos) / min(pos)) >= 10.0:
            mag_ok = False
    ok &= rec("S136-6", fin and mag_ok,
              "W finite=%s rel(W-W0)/W0 per seed=%s per_layer_across_seeds=%s same_order=%s"
              % (fin, {s: {k: round(float(v), 6) for k, v in (r["w_rel"] or {}).items()}
                       for s, r in mem_rows.items()},
                 {k: [round(v, 6) for v in vs] for k, vs in by_layer.items()}, mag_ok),
              value={s: r["w_rel"] for s, r in mem_rows.items()})

    # S136-7：评测期 write_calls 不增长（no_write 生效）
    st7 = D90.make_stack(gamma=g1, seed=seeds3[0])
    D90.write_phase(model, st7, chunks[:20])
    before = {li: m.write_calls for li, m in st7.mems.items()}
    _ = measure_nll_by_fact(model, st7, facts)
    after = {li: m.write_calls for li, m in st7.mems.items()}
    ok &= rec("S136-7", before == after,
              "eval write_calls %s -> %s" % (before, after), value=after)
    st7.remove()

    # ---------------- S136-9：γ*(ρ) 单调递增（**报告**项，不阻断）
    seed9 = seeds3[0]
    gs = {}
    for rho in RHO_GRID:
        g_prev = _solve_gamma_star_at(model, chunks, seed9, rho)
        gs[str(rho)] = g_prev
        print("  [S136-9] rho=%.4f => gamma*=%.8f" % (rho, g_prev), flush=True)
    gv = [gs[str(r)] for r in RHO_GRID]
    mono = all(gv[i + 1] > gv[i] for i in range(len(gv) - 1))
    RES["rho_monotone_probe"] = {"seed": seed9, "gamma_star": gs, "monotone": bool(mono)}
    # ★ 卡片 §8 把 `S136-9` 归为「报告（不阻断）」⇒ **不得**并入阻断合计 `ok`。
    #   （`DEF-392-01`：首版写成 `ok &= rec(...)`，与卡片矛盾；`S136-9` 的归宿只是「报告」。）
    rec("S136-9", mono, "gamma*(rho) monotone=%s over grid %s => %s"
        % (mono, list(RHO_GRID), {k: round(v, 6) for k, v in gs.items()}),
        value=gs)

    RES["stageA_ok"] = bool(ok)
    print("\n★ Stage A: %d/%d PASS"
          % (sum(1 for r in RES["stageA"] if r["ok"]), len(RES["stageA"])), flush=True)
    return bool(ok)

def formal(tok, model, facts, chunks, facts_mis, train_keys, eval_keys):
    """正式轮：5 臂 × 6 seed，然后**两区各自**做单侧配对随机化检验（卡片 §4.5）。"""
    seeds = SEEDS6
    print("\n=== 正式轮（5 臂 × %d seed）===" % len(seeds), flush=True)
    # ★ `γ*` 是**装置常量**（不动点），正式轮必须自己也能算 —— 不能只依赖 Stage A 的副产物。
    for seed in seeds:
        if str(seed) not in RES.get("gamma", {}):
            g0, hist = solve_gamma_star(model, facts, chunks, seed)
            RES["gamma"][str(seed)] = {"gamma_star": g0, "hist": hist,
                                       "recomputed_in_main": True}
            dump("main.json")
    for seed in seeds:
        g = RES["gamma"][str(seed)]["gamma_star"]
        cfg = (("OFF", 0.0, False, False, facts),
               ("INJ", g, False, True, facts),
               ("MEM", g, True, True, facts),
               ("MIS", g, True, True, facts_mis))
        for name, gam, dw, tr, wf in cfg:
            r = run_arm(name, seed, tok, model, facts, chunks, train_keys, eval_keys,
                        gam, dw, tr, wf)
            RES["nll"][f"{name}|{seed}"] = r.pop("nll_true")
            RES["arms"][f"{name}|{seed}"] = r
            dump("main.json")
        # ORACLE 只作守卫（S136-1 已在 Stage A 判过），此处不重复计判据

    # ---- 判据：两区**各自**的配对 Δ_NLL = NLL(MIS) − NLL(MEM)
    n_facts = len(facts)
    tr_set = set(train_keys)
    regions = {"A": {"keys": list(train_keys), "pairs": []},
               "B": {"keys": list(eval_keys), "pairs": []}}
    for i in range(n_facts):
        rk = "A" if i in tr_set else "B"
        for seed in seeds:
            mem = RES["nll"].get(f"MEM|{seed}")
            mis = RES["nll"].get(f"MIS|{seed}")
            if not mem or not mis:
                continue
            regions[rk]["pairs"].append({"seed": seed, "fact": i,
                                         "delta": float(mis[str(i)]) - float(mem[str(i)])})

    n_per = n_facts // 2 * len(seeds)            # 每区期望对数（16×6=96）
    out_regions = {}
    for rk, reg in regions.items():
        ds = [p["delta"] for p in reg["pairs"]]
        n = len(ds)
        p_val, obs, null_sd = rand_test_p(ds)
        # 逐 seed 均值与同号计数（`sign_min_seeds`）
        per_seed = {}
        for seed in seeds:
            sv = [p["delta"] for p in reg["pairs"] if p["seed"] == seed]
            if sv:
                per_seed[str(seed)] = {"n": len(sv), "mean": float(np.mean(sv)),
                                       "k_pos": int(sum(1 for v in sv if v > 0))}
        pos = sum(1 for v in per_seed.values() if v["mean"] > 0)
        neg = sum(1 for v in per_seed.values() if v["mean"] < 0)
        n_seed = len(per_seed)
        same_sign_pos = pos if pos >= neg else 0
        out_regions[rk] = {
            "n": n, "n_expected": n_per, "n_keys": len(reg["keys"]),
            "p": p_val, "obs_mean": obs, "null_sd": null_sd,
            "per_seed": per_seed, "seeds_pos": pos, "seeds_neg": neg,
            "seeds_n": n_seed, "same_sign_pos": same_sign_pos,
            "sign_need": SIGN_MIN_SEEDS,
            "complete": n == n_per,
            "delta_mean": float(np.mean(ds)) if ds else None,
            "delta_median": float(np.median(ds)) if ds else None,
        }

    # ---- 诊断（不进判据）：Δ_inject = NLL(OFF) − NLL(INJ)
    di = []
    for seed in seeds:
        off, inj = RES["nll"].get(f"OFF|{seed}"), RES["nll"].get(f"INJ|{seed}")
        if off and inj:
            di += [float(off[str(i)]) - float(inj[str(i)]) for i in range(n_facts)]

    # ---- 守卫与终态判定（卡片 §4.5 序 1..7；每分支有归宿）
    # ★ DEF-393-01（Cycle 393）：`guards_ok` **不得**只读进程内变量。
    #   病灶：`--stage main` 与 `--stage A` 是**两次独立进程**，前者从不会设置
    #   `RES["stageA_ok"]` ⇒ 旧写法读成 `False` ⇒ `state=CENSORED`、两区判决被
    #   强制改写为 `NOT-COMPUTED`，**把一次已完整算出的判据作废**。
    #   正确语义是「**必须有可核对的证据**」，不是「必须有进程内标志」：
    #     ① 本进程跑过 Stage A ⇒ 用它；
    #     ② 否则读**归档件** `dir136/out/stageA.json`（Stage A 的权威留档）；
    #     ③ 两者皆无 ⇒ 明确报错退出，**不静默**当成 True 或 False。
    #   ★ 两种默认值都是错的：默认 True 等于废掉守卫（`P135-84` 同族），
    #     默认 False 会让「换个启动方式」永久 CENSORED。
    if "stageA_ok" in RES:
        guards_ok = bool(RES["stageA_ok"])
        guards_src = "in-process"
    else:
        _sa = pathlib.Path(__file__).resolve().parent / "out" / "stageA.json"
        if not _sa.exists():
            raise SystemExit(
                "★★ 守卫无证据：本进程未跑 Stage A，且归档件缺失 %s ⇒ 拒绝出判决" % _sa)
        with open(_sa, encoding="utf-8") as _f:
            _d = json.load(_f)
        if "stageA_ok" not in _d:
            raise SystemExit("★★ 归档件缺 stageA_ok 字段：%s ⇒ 拒绝出判决" % _sa)
        guards_ok = bool(_d["stageA_ok"])
        guards_src = "archived:%s" % _sa
    print("  [guards] Stage A 来源 = %s；ok = %s" % (guards_src, guards_ok), flush=True)
    s90_gate_ok = True
    s90_bad = []
    for seed in seeds:
        a = RES["arms"].get(f"MEM|{seed}")
        if a is not None and a.get("s90_med") is not None:
            if float(a["s90_med"]) > S90_GATE:
                s90_gate_ok = False
                s90_bad.append({"seed": seed, "s90": float(a["s90_med"])})
    fin_ok = all(a.get("finite") and not a.get("diverged")
                 and (a.get("violations") in (0, None))
                 and not ((a.get("phase3") or {}).get("error"))
                 for a in RES.get("arms", {}).values())
    complete = all(v["complete"] for v in out_regions.values())

    if not (guards_ok and fin_ok):
        state = "CENSORED" if guards_ok is False else "DEVICE-FAILED"
    elif not s90_gate_ok:
        state = "CENSORED"
    elif not complete:
        state = "CENSORED"
    else:
        state = None

    def judge_region(v):
        """序 2/3/4：每区各自归宿（K11：每条分支都有归宿）。"""
        if v["p"] is None:
            return "NOT-COMPUTED"
        if v["p"] <= ALPHA_REGION:
            if v["same_sign_pos"] >= SIGN_MIN_SEEDS:
                return "CONFIRMED"
            return "MIXED-SIGN"
        return "FALSIFIED"

    if state is None:
        for rk, v in out_regions.items():
            v["verdict"] = judge_region(v)
        va, vb = out_regions["A"]["verdict"], out_regions["B"]["verdict"]
        if va != vb:
            state = "REGIONS-DIFFER"      # 序 7：如实分报，不合并
        elif va == "CONFIRMED":
            state = "CONFIRMED"
        elif va == "MIXED-SIGN":
            state = "MIXED-SIGN"
        else:
            state = "FALSIFIED"
    else:
        for rk, v in out_regions.items():
            v["verdict"] = "NOT-COMPUTED"

    RES["crit"] = {
        "state": state,
        "alpha_region": ALPHA_REGION, "boot_B": BOOT_B,
        "sign_min_seeds": SIGN_MIN_SEEDS, "n_seeds": len(seeds),
        "regions": out_regions,
        "delta_inject_mean_diag": float(np.mean(di)) if di else None,
        "delta_inject_n_diag": len(di),
        "guards_ok": guards_ok, "guards_src": guards_src,
        "s90_gate_ok": s90_gate_ok, "s90_violations": s90_bad,
        "finite_ok": fin_ok, "complete": complete,
        "nll_summary": {a: {"mean": float(np.mean([v for v in RES["nll"][f"{a}|{s}"].values()]))
                            for s in seeds if f"{a}|{s}" in RES["nll"]}
                        for a in ("OFF", "INJ", "MEM", "MIS")},
    }
    dump("main.json")
    print("\n=== 裁决材料 ===", flush=True)
    for rk, v in out_regions.items():
        print("  R%s: n=%d/%d p=%.6g mean=%+.4f pos=%d/%d v=%s"
              % (rk, v["n"], v["n_expected"], v["p"] if v["p"] is not None else float("nan"),
                 v["delta_mean"] if v["delta_mean"] is not None else float("nan"),
                 v["seeds_pos"], v["seeds_n"], v["verdict"]), flush=True)
    print("  state = %s" % state, flush=True)
    return state


def rho_scan(tok, model, facts, chunks, train_keys, eval_keys):
    """预注册 ③：`ρ` 网格 × `seeds_rho` 个 seed，**只测 `S90_post`、不读 `NLL`**（卡片 §4.3）。"""
    seeds3 = SEEDS6[:SEEDS_RHO]
    print("\n=== ρ 扫描（%d 点 × %d seed，只测 S90_post）===" % (len(RHO_GRID), len(seeds3)),
          flush=True)
    rows = {}
    for rho in RHO_GRID:
        key = str(rho)
        rows[key] = {}
        for seed in seeds3:
            g = _solve_gamma_star_at(model, chunks, seed, rho)
            r = run_arm("MEM", seed, tok, model, facts, chunks, train_keys, eval_keys,
                        g, True, True, facts)
            r.pop("nll_true", None)          # ★ 扫描**不读 NLL**
            rows[key][str(seed)] = {"gamma_star": g, "s90_post": r.get("s90_med"),
                                    "finite": r.get("finite")}
            dump("rho.json")
            print("  [rho=%.4f seed=%d] gamma*=%.8f S90_post=%s"
                  % (rho, seed, g, None if r.get("s90_med") is None
                     else round(float(r["s90_med"]), 4)), flush=True)
    # 可行域：该点**全部** seed 的 S90_post <= 0.5
    feas = {}
    for key, per in rows.items():
        vals = [v["s90_post"] for v in per.values()]
        feas[key] = bool(vals) and all(v is not None and float(v) <= S90_GATE for v in vals)
    ok_keys = [k for k in rows if feas[k]]
    rho_max = max((float(k) for k in ok_keys), default=None)
    top = max(RHO_GRID)
    note = None
    if rho_max is not None and rho_max >= top:
        note = "rho_max >= %.2f（网格上界外未测，不得外推、不得写无上界）" % top
    RES["rho_scan"] = {"grid": list(RHO_GRID), "seeds": seeds3, "rows": rows,
                       "feasible": feas, "rho_max": rho_max, "note": note,
                       "gate": S90_GATE}
    dump("rho.json")
    print("\n  可行点=%s  rho_max=%s  %s" % (ok_keys, rho_max, note or ""), flush=True)
    return rho_max, feas

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["A", "rho", "main", "all"])
    ap.add_argument("--seeds", default="")
    a = ap.parse_args()
    D90.SEEDS = list(SEEDS6)                 # ★ 卡片 §4.4：seeds_benefit = 6
    if a.seeds:
        D90.SEEDS = [int(s) for s in a.seeds.split(",")]
    RES["seeds"] = D90.SEEDS

    tok, model = D90.model_and_tok()
    tok_cache["tok"] = tok
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    D90_OWNER["owner"] = owner
    sigma = make_sigma(len(facts), [f["val"] for f in facts])
    facts_mis = permuted_facts(facts, sigma, tok)
    RES["sigma"] = sigma
    print(f"事实 {len(facts)}；块 {len(chunks)}×{D90.CHUNK}；σ={sigma}", flush=True)
    dump("facts.json")

    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys, eval_keys = order[:D90.N_TRAIN_KEYS], order[D90.N_TRAIN_KEYS:]

    # ★ 预注册 ③：`ρ` 扫描**独立成阶段**，只测 `S90_post`、不读 `NLL`（卡片 §4.3/§9）
    if a.stage == "rho":
        rho_scan(tok, model, facts, chunks, train_keys, eval_keys)
        return 0

    if a.stage in ("A", "all"):
        ok = stage_a(tok, model, facts, chunks, train_keys, eval_keys, sigma)
        dump("stageA.json")
        if not ok:
            print("★ Stage A 未通过 ⇒ 正式轮被阻断（Round standard 3）", flush=True)
            return 1
    if a.stage == "A":
        return 0

    v = formal(tok, model, facts, chunks, facts_mis, train_keys, eval_keys)
    print(f"\n★ 判决原文：{v}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())