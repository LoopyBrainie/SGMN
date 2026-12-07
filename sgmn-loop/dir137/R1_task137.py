#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-137 · R1 —— `§7.2-7b`「前向任务收益」**随 `ρ` 如何变化**（剂量—响应）

卡片：`revolve/DIR-137/DIRECTION_rev137_v10.md`（rev 1.0）
★★★ **实现版本声明（`Cycle 395`）**：本文件当前实现的是 `REV 1.0` 的 `Stage A`
   （`A137-1..12`）。`REV 1.1` 的下列改**尚未实现**，见任务 `DIR-137-r2`：
   · `A137-3` 须重写为「注入见证」四部分（现版是**恒假守卫**，`Stage A` 已判它红）；
   · `A137-7` 须改为「网格准入闸门」，网格改到 `γ` 轴 `{0.05,0.15,0.25,0.32}`；
   · `A137-11` 须改为**合成夹具**（现版依赖真实剂量数据 ⇒ `--stage A` 时取不到）；
   · 新增 `A137-13`（`MEM`/`MIS` 机制匹配）与 `A137-14`（`G(γ)` 不得进判据）；
   · `dose_scan`/`crit137` 的自变量由 `ρ` 改 `γ`，并新增报告量 `G(γ)`。
   ⇒ **以 `revolve/DIR-137/DIRECTION_rev137_v11.md` 为准。**
★★ 本文件**逐字复制** `dir136/R1_task136.py`（md5 `9b56465f9882bc2022b2857f68c19766`），
   只增卡 §4.2 的 `M1`/`M2`/`M3` 与卡 §8 的 `A137-1..12`。
   ★ `run_arm`/`rewrite_phase3`/`solve_gamma_star` 三函数**逐字未动**（卡 §10 禁改；
     `storage_diag` 属 `dir90` 冻结装置，本文件本就不含它）。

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

_HERE = pathlib.Path(__file__).resolve().parent                 # dir137（由 __file__ 现算）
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
RHO_GRID = (0.05, 0.15, 0.2966, 0.45, 0.60)   # §4.3 冻结网格（逐字沿用 DIR-136）
# ★★★ DIR-137 新增（卡 §4.4 机器可读块 s137-1-literal 逐项对应）
RHO_ENDPOINT_LO = 0.15           # `rho_endpoint_lo`：主对比下端（由网格几何定死）
RHO_ENDPOINT_HI = 0.60           # `rho_endpoint_hi`：主对比上端
ORACLE_CAP_MIN = 0.90            # `oracle_capability_min`（卡 §4.5 序 6）
N_FACT_PER_REGION = 16           # `n_fact_per_region`（= N_FACTS/2，仅作核对）
N_PAIR_PER_REGION = 48           # `n_pair_per_region` = 16 × SEEDS_RHO（3）
A137_TOL_GAMMA = 1e-12           # `A137-1` 容差（守卫，非判据；卡 §4.4 注）
A137_TOL_ANCHOR = 1e-6           # `A137-2` 容差（锚来自已发布读数）
ANCHOR_A = 7.3985                # `A137-2` 区 A 锚（`D-176` 已发布 obs_mean）
ANCHOR_B = -7.6899               # `A137-2` 区 B 锚（`D-176` 已发布 obs_mean）
PAIR_ADJ = ((0.05, 0.15), (0.15, 0.2966), (0.2966, 0.45), (0.45, 0.60))  # `N2` 内点判定用
PAIR_EP = (RHO_ENDPOINT_LO, RHO_ENDPOINT_HI)                            # `H137-λ` 主对比

# ★ `K12`：原 3 个 seed **不手写**，直接继承 `dir90`；本卡只新增后 3 个（§4.4 `seeds_benefit=6`）。
SEEDS6 = list(D90.SEEDS) + [20271203, 20271210, 20261105]

ARMS = ("OFF", "INJ", "MEM", "MIS", "ORACLE")
ETAR = D90.ETA_WRITE             # 3e-5（逐字继承）
GAMMA0 = D90.GAMMA0              # 0.05（复现锚点用）

RES = {"dir": "DIR-137", "round": "R1", "card": "DIRECTION_rev137_v10.md",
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
# ================================================================ DIR-137 新增（卡 §4.2 M1/M2/M3）
# ★★★ 本段以下全部是**新增**代码。上方 `run_arm`/`rewrite_phase3`/`solve_gamma_star`
#     及 `dir90` 的 `storage_diag` **一字未改**（卡 §10 禁令；`DEF-393-02` 的处置要求如此）。

def _delta_by_fact(arm_a, arm_b, rho, seed, n_facts):
    """`Δ_content(f) = NLL_b(f) − NLL_a(f)`（逐事实配对；卡 §4.5 判据量定义）。

    ★ 本函数**只**读 `RES["nll"]`（判据唯一来源），**不读** `acc_q`/`acc_item`（`A137-12`）。
    """
    na = RES["nll"].get(f"{arm_a}|{rho}|{seed}")
    nb = RES["nll"].get(f"{arm_b}|{rho}|{seed}")
    if not na or not nb:
        return None
    out = {}
    for i in range(n_facts):
        ka, kb = str(i), str(i)
        if ka in na and kb in nb:
            out[i] = float(nb[kb]) - float(na[ka])
    return out or None


def _paired_C137(rho1, rho2, seeds, keys, n_facts):
    """`C137(ρ₁→ρ₂) = mean_{(f,s)} [Δ(f,s;ρ₂) − Δ(f,s;ρ₁)]` + 双侧单侧 `p`。

    ★ 统计量 = 均值；检验 = **配对 sign-flip**（在每对 `(f,s)` 内翻转两 ρ 的标签）。
      在「ρ₁/ρ₂ 可交换」下 sign-flip 给出**精确** p，与分布形状无关（`K22`）。
    ★ 复用 `rand_test_p`（`DIR-136` 已发表的同一实现）⇒ 不新写尺子、口径一致。
    ★ 返回 `(C, p_pos, p_neg, null_sd, n, per_seed)`：
      `p_pos` 对应 `H1: C>0`；`p_neg` 对应 `H1: C<0`（把差值取负再同一检验，非另造判据）。
    """
    diffs, per_seed = [], {}
    for seed in seeds:
        d1 = _delta_by_fact("MIS", "MEM", rho1, seed, n_facts)
        d2 = _delta_by_fact("MIS", "MEM", rho2, seed, n_facts)
        if not d1 or not d2:
            continue
        sv = []
        for i in keys:
            if i in d1 and i in d2:
                v = d2[i] - d1[i]
                diffs.append(v)
                sv.append(v)
        if sv:
            per_seed[str(seed)] = {"n": len(sv), "mean": float(np.mean(sv)),
                                   "k_pos": int(sum(1 for v in sv if v > 0))}
    if not diffs:
        return None
    obs = float(np.mean(diffs))
    p_pos, _, sd = rand_test_p(diffs)
    p_neg, _, _ = rand_test_p([-v for v in diffs])
    return {"C": obs, "p_pos": p_pos, "p_neg": p_neg, "null_sd": sd,
            "n": len(diffs), "per_seed": per_seed,
            # `K23`：跨 seed 汇总前须验同号 —— 此处只**记录**，合并由 §4.5 的 p 决定
            "sign_mixed": (any(v["mean"] > 0 for v in per_seed.values())
                           and any(v["mean"] < 0 for v in per_seed.values()))
            if per_seed else False}


def dose_scan(tok, model, facts, chunks, facts_mis, train_keys, eval_keys):
    """`M1`+`M2`：冻结网格 5 点 × 3 seed × 四臂；**留存**逐事实 NLL（不再 `pop`）。

    ★ 与 `rho_scan` 的唯一差别：`rho_scan` 是 `r.pop("nll_true")`（不存），
      本函数存进 `RES["nll"]["{arm}|{rho}|{seed}"]` —— 这正是卡 §4.2 `M2`。
    ★★★ `OFF` 臂的 `γ` 取**该 ρ 的 `γ*`**（不是 `0.0`）：卡 §8 `A137-3` 要求
      「`OFF` 逐事实 NLL 在全部 5 个 ρ 上逐位相同」，其**理由**是「`OFF` 无写入 ⇒ `γ` 完全无关」。
      若把 `γ` 写死 `0.0`，ρ 根本没进入调用 ⇒ 该守卫退化为**确定性检查**；
      传入该 ρ 的 `γ*` 后，它才成为**γ 不泄漏进残流**的见证（`γ·m ≡ 0` 精确成立，
      即使 `γ` 高达 `0.593`）。★ 卡 §3 臂表只规定「写入 ✗ / 读出训练 ✗」，未规定 `OFF` 用哪个 `γ`
      ⇒ 取**更强**读法，不违冻结。此决定记于 `decisions/DECISIONS.md`（决定三百八十）。
    """
    seeds3 = SEEDS6[:SEEDS_RHO]
    print("\n=== 剂量扫描（%d 点 × %d seed × 4 臂；留存逐事实 NLL）==="
          % (len(RHO_GRID), len(seeds3)), flush=True)
    for rho in RHO_GRID:
        key_r = str(rho)
        RES.setdefault("gamma137", {})[key_r] = {}
        for seed in seeds3:
            # ★ 复用 Stage A 已解出的 γ*（同一进程、同一函数、同一 (ρ,seed) ⇒ 逐位相同）
            g = RES["gamma137"].get(key_r, {}).get(str(seed))
            if g is None:
                g = _solve_gamma_star_at(model, chunks, seed, rho)
                RES["gamma137"].setdefault(key_r, {})[str(seed)] = g
                dump("dose137.json")
            cfg = (("OFF", False, False, facts),
                   ("INJ", False, True, facts),
                   ("MEM", True, True, facts),
                   ("MIS", True, True, facts_mis))
            for name, dw, tr, wf in cfg:
                k = f"{name}|{key_r}|{seed}"
                if name == "OFF" and k in RES["nll"]:
                    # ★ 不覆盖 `A137-3` 已检验过的见证读数（覆盖会让事后复核变难）
                    print("  [rho=%.4f seed=%d] OFF 已由 Stage A 留存，跳过" % (rho, seed),
                          flush=True)
                    continue
                # ★★★ OFF 用该 ρ 的 γ*（见 docstring）；其余臂沿用 γ*
                r = run_arm(name, seed, tok, model, facts, chunks, train_keys, eval_keys,
                            g, dw, tr, wf)
                RES["nll"][k] = r.pop("nll_true")     # ★ `M2`：**留存**，不丢弃
                RES["arms"][k] = r
                dump("dose137.json")
            print("  [rho=%.4f seed=%d] gamma*=%.8f 四臂完成" % (rho, seed, g), flush=True)
    return True


def crit137(facts, train_keys, eval_keys):
    """`M3`：5 相邻对 + 端点对 算 `C137` + 随机化 `p`，按卡 §4.5 序 1..7 下判。

    ★ 每区**各自**判、**不合并**（卡 `F137-1`）。
    ★ `Δ_inject` **不**在本函数内出现（卡 `F137-2`：诊断与判据不混报）。
    """
    n_facts = len(facts)
    seeds3 = SEEDS6[:SEEDS_RHO]
    tr_set = set(train_keys)
    regions = {"A": [i for i in range(n_facts) if i in tr_set],
               "B": [i for i in range(n_facts) if i not in tr_set]}
    print("\n=== 判据（每区 %d 对 = %d 事实 × %d seed）==="
          % (N_PAIR_PER_REGION, N_FACT_PER_REGION, SEEDS_RHO), flush=True)

    pairs = list(PAIR_ADJ) + [PAIR_EP]
    out = {}
    for rk, keys in regions.items():
        # ---- `A137-11`：自比较必须恰为 0（配对索引错误的直接见证）
        self_c = {}
        for rho in RHO_GRID:
            r = _paired_C137(rho, rho, seeds3, keys, n_facts)
            self_c[str(rho)] = None if r is None else r["C"]
        all_pairs = {}
        for (r1, r2) in pairs:
            r = _paired_C137(r1, r2, seeds3, keys, n_facts)
            if r is not None:
                all_pairs["%s->%s" % (r1, r2)] = r
        ep = all_pairs.get("%s->%s" % PAIR_EP)
        adj = {k: v for k, v in all_pairs.items()
               if any(k == "%s->%s" % pr for pr in PAIR_ADJ)}
        out[rk] = {"keys_n": len(keys), "self_C": self_c, "pairs": all_pairs,
                   "adjacent": adj,
                   "endpoint": None if ep is None else {
                       "C": ep["C"], "p_pos": ep["p_pos"], "p_neg": ep["p_neg"],
                       "null_sd": ep["null_sd"], "n": ep["n"],
                       "per_seed": ep["per_seed"], "sign_mixed": ep["sign_mixed"]},
                   "n_expected": len(keys) * SEEDS_RHO,
                   "complete": all(v["n"] == len(keys) * SEEDS_RHO
                                   for v in all_pairs.values())}
        RES.setdefault("crit137", {})[rk] = out[rk]
        dump("dose137.json")
        for k, v in all_pairs.items():
            print("  [%s] %-13s C=%+.4f n=%d p=%.2e/%.2e mx=%s%s"
                  % (rk, k, v["C"], v["n"], v["p_pos"], v["p_neg"], v["sign_mixed"],
                     "  ★端点" if k == "%s->%s" % PAIR_EP else ""), flush=True)

    # ---------------- 守卫（卡 §4.5 序 1/5/6）+ `A137-9` 三级取源
    s90_bad, nonfin = [], []
    for k, a in RES.get("arms", {}).items():
        nm = k.split("|")[0]
        if nm == "MEM" and a.get("s90_med") is not None \
                and float(a["s90_med"]) > S90_GATE:
            s90_bad.append({"arm": k, "s90": float(a["s90_med"])})
        if not (a.get("finite") and not a.get("diverged")):
            nonfin.append(k)
    ora = RES.get("oracle137", {})
    ora_ok = bool(ora) and all(float(v.get("acc_item", 0.0)) >= ORACLE_CAP_MIN
                               for v in ora.values())

    if "stageA_ok" in RES:
        guards_ok, guards_src = bool(RES["stageA_ok"]), "in-process"
    else:
        _sa = pathlib.Path(__file__).resolve().parent / "out" / "stageA.json"
        if not _sa.exists():
            raise SystemExit(
                "★★ 守卫无证据：本进程未跑 Stage A，且归档件缺失 %s ⇒ 拒绝出判决" % _sa)
        with open(_sa, encoding="utf-8") as _f:
            _d = json.load(_f)
        if "stageA_ok" not in _d:
            raise SystemExit("★★ 归档件缺 stageA_ok 字段：%s ⇒ 拒绝出判决" % _sa)
        guards_ok, guards_src = bool(_d["stageA_ok"]), "archived:%s" % _sa
    print("  [guards] Stage A 来源 = %s；ok = %s" % (guards_src, guards_ok), flush=True)

    def judge_region(rk):
        """序 1..7：每区各自归宿（`K11` 每条分支有归宿）。"""
        reg = out[rk]
        # 序 1 / 5 / 6：先看守卫 —— 未计算 ≠ FAILED
        if s90_bad:
            return "CENSORED", "序1 守卫①：MEM S90_post>%.2f %s" % (S90_GATE, s90_bad)
        if nonfin:
            return "DEVICE-FAILED", "序5 非有限/发散臂 %s" % nonfin[:4]
        if not ora_ok:
            return "CENSORED", "序6 尺子无能力 ORACLE=%s<%.2f" % (ora, ORACLE_CAP_MIN)
        if not guards_ok:
            return "CENSORED", "序0 Stage A 未通过（来源 %s）" % guards_src
        if not reg["complete"]:
            return "CENSORED", "序1 配对数不完整（期望 %d）" % reg["n_expected"]
        ep = reg["endpoint"]
        if ep is None:
            return "CENSORED", "序1 端点对比缺失"
        # 序 2/3/4
        sig_pos = ep["p_pos"] <= ALPHA_REGION
        neg_sig = [k for k, v in reg["adjacent"].items()
                   if v["C"] < 0 and v["p_neg"] <= ALPHA_REGION]
        if ep["C"] > 0 and sig_pos and not neg_sig:
            return "DOSE-MONOTONE", ("序2 端点 C=%+.4f>0 p_pos=%.3e<=%.1e 且无相邻显著负"
                                     % (ep["C"], ep["p_pos"], ALPHA_REGION))
        if ep["C"] > 0 and sig_pos and neg_sig:
            return "INTERIOR-PEAK", ("序3 端点 C=%+.4f>0 p_pos=%.3e 但相邻显著负 %s"
                                     % (ep["C"], ep["p_pos"], neg_sig))
        return "NO-DOSE", ("序4 端点 C=%+.4f p_pos=%.3e>%.1e 或不正 ⇒ 该区无剂量依赖"
                           % (ep["C"], ep["p_pos"], ALPHA_REGION))

    RES["crit137"]["guards_src"] = guards_src
    RES["crit137"]["guards_ok"] = bool(guards_ok)
    RES["crit137"]["oracle"] = ora
    RES["crit137"]["s90_bad"] = s90_bad
    RES["crit137"]["nonfinite"] = nonfin
    RES["crit137"]["alpha_region"] = ALPHA_REGION
    verdict = {}
    for rk in ("A", "B"):
        st, why = judge_region(rk)
        verdict[rk] = {"state": st, "why": why}
        RES["crit137"].setdefault("verdict", {})[rk] = verdict[rk]
        print("\n  ★★ 区 %s 归宿 = %s\n     %s" % (rk, st, why), flush=True)
    if verdict["A"]["state"] != verdict["B"]["state"]:
        print("\n  ★ 两区结论不同 ⇒ 如实分报（卡 §4.5 序 7，**不合并**、不取平均）", flush=True)
    # ★ `F137-2`：`Δ_inject` 只作诊断、单独打印，**不**入判据
    di = []
    for rho in RHO_GRID:
        for seed in seeds3:
            o = RES["nll"].get(f"OFF|{rho}|{seed}")
            j = RES["nll"].get(f"INJ|{rho}|{seed}")
            if o and j:
                di += [float(o[str(i)]) - float(j[str(i)]) for i in range(n_facts)]
    RES["crit137"]["delta_inject_diag"] = float(np.mean(di)) if di else None
    print("\n  [诊断·不进判据] Δ_inject 均值 = %s（卡 F137-2：不得与 Δ_content 混报）"
          % (None if not di else round(float(np.mean(di)), 4)), flush=True)
    dump("dose137.json")
    return verdict


def stage_a137(tok, model, facts, chunks, facts_mis, train_keys, eval_keys, sigma):
    """卡 §8：`A137-1..12`（**阻断**；任一失败 ⇒ 不得进正式轮）。

    ★ `A137-9`：守卫取值三级取源；本函数**自己**跑完就写 `stageA.json`，
      故 `--stage dose` 单进程时可由归档件取源（`DEF-393-01` 的直系继承）。
    ★ `A137-10`：源码级守卫（`A137-12`）用 `ast`，**不**做文本行扫描（`K14`）。
    """
    print("\n=== Stage A（A137-1..12）===", flush=True)
    ok = True
    seeds3 = SEEDS6[:SEEDS_RHO]
    n_facts = len(facts)

    # ---------------- A137-8：区划分与 `D-176` 逐字相同
    order = list(range(n_facts))
    random.Random(777).shuffle(order)
    want_tr = order[:D90.N_TRAIN_KEYS]
    want_ev = order[D90.N_TRAIN_KEYS:]
    tr, ev = set(train_keys), set(eval_keys)
    part_ok = (list(train_keys) == list(want_tr) and list(eval_keys) == list(want_ev)
               and len(tr) + len(ev) == n_facts and not (tr & ev))
    ok &= rec("A137-8", part_ok,
              "分区=(777).shuffle 逐字复现：train=%d eval=%d 交集=%d 穷尽=%s"
              % (len(tr), len(ev), len(tr & ev), len(tr | ev) == n_facts),
              value={"train_n": len(tr), "eval_n": len(ev)})

    # ---------------- σ 结构（`MIS` 臂成立的前提；卡 §3 未列为独立守卫，作 A137-8b 增补）
    vals = [f["val"] for f in facts]
    sig_ok = (sorted(vals[s] for s in sigma) == sorted(vals)
              and sorted(sigma) == list(range(n_facts))
              and all(sigma[i] != i for i in range(n_facts))
              and all(vals[sigma[i]] != vals[i] for i in range(n_facts)))
    ok &= rec("A137-8b", sig_ok,
              "σ：同多重集+双射+无不动点(索引与值两层) 全成立=%s" % sig_ok)

    # ---------------- A137-1：γ* 复现归档（`rho.json`）到 1e-12
    arch = None
    for cand in ("../dir136/out/rho.json", "out/rho.json"):
        q = (pathlib.Path(__file__).resolve().parent / cand).resolve()
        if q.exists():
            arch = json.loads(q.read_text(encoding="utf-8"))
            arch_path = str(q)
            break
    g_ok, g_rows = True, {}
    if arch is None:
        ok &= rec("A137-1", False, "★ 归档 rho.json 缺失 ⇒ 不可判定（不得记 PASS）")
        g_ok = False
    else:
        rows = (arch.get("rho_scan") or {}).get("rows") or {}
        for rho in RHO_GRID:
            for seed in seeds3:
                g = _solve_gamma_star_at(model, chunks, seed, rho)
                a = (((rows.get(str(rho)) or {}).get(str(seed))) or {}).get("gamma_star")
                d = None if a is None else abs(g - float(a))
                g_rows["%s|%s" % (rho, seed)] = None if d is None else d
                if d is None or d >= A137_TOL_GAMMA:
                    g_ok = False
                RES.setdefault("gamma137", {}).setdefault(str(rho), {})[str(seed)] = g
        mx = max((v for v in g_rows.values() if v is not None), default=None)
        ok &= rec("A137-1", g_ok,
                  "γ* 对归档最大偏差=%s（需 <%.0e；源 %s）"
                  % ("None" if mx is None else "%.3e" % mx, A137_TOL_GAMMA,
                     arch_path.split("sgmn-loop/")[-1]),
                  value=g_rows)
    dump("stageA.json")

    # ---------------- A137-4 / A137-5：MEM 臂 S90_post 与全臂有限性
    #   ★ 用 `SEEDS6` 全 6 seed 跑 ρ=0.2966 的锚复现（`A137-2` 需要 96 对），
    #     同时给 `A137-4` 提供 6 个读数；其余 ρ 由 `--stage dose` 覆盖。
    mem_s90, nonfin = {}, []
    for seed in SEEDS6:
        g = RES["gamma137"].get("0.2966", {}).get(str(seed))
        if g is None:
            g = _solve_gamma_star_at(model, chunks, seed, 0.2966)
            RES["gamma137"].setdefault("0.2966", {})[str(seed)] = g
        for name, dw, tr_, wf in (("MEM", True, True, facts), ("MIS", True, True, facts_mis)):
            r = run_arm(name, seed, tok, model, facts, chunks, train_keys, eval_keys,
                        g, dw, tr_, wf)
            k = "%s|0.2966|%s" % (name, seed)
            RES["nll"][k] = r.pop("nll_true")
            RES["arms"][k] = r
            if name == "MEM":
                mem_s90[str(seed)] = r.get("s90_med")
            if not (r.get("finite") and not r.get("diverged")):
                nonfin.append(k)
            dump("stageA.json")
    s90_ok = all(v is not None and float(v) <= S90_GATE for v in mem_s90.values())
    ok &= rec("A137-4", s90_ok,
              "ρ=0.2966 全 6 seed MEM S90_post=%s 全 ≤%.2f"
              % ({k: (None if v is None else round(float(v), 4)) for k, v in mem_s90.items()},
                 S90_GATE), value=mem_s90)
    ok &= rec("A137-5", not nonfin, "非有限/发散臂=%s" % (nonfin or "无"), value=nonfin)

    # ---------------- A137-2：ρ=0.2966 复现 `D-176` 锚（区 A +7.3985 / 区 B −7.6899）
    tr_set = set(train_keys)
    an = {}
    for rk, keys in (("A", [i for i in range(n_facts) if i in tr_set]),
                     ("B", [i for i in range(n_facts) if i not in tr_set])):
        ds = []
        for seed in SEEDS6:
            d = _delta_by_fact("MIS", "MEM", "0.2966", seed, n_facts)
            if d:
                ds += [d[i] for i in keys if i in d]
        an[rk] = {"n": len(ds), "mean": float(np.mean(ds)) if ds else None,
                  "n_expected": len(keys) * len(SEEDS6)}
    a_ok = (an["A"]["mean"] is not None and abs(an["A"]["mean"] - ANCHOR_A) < A137_TOL_ANCHOR)
    b_ok = (an["B"]["mean"] is not None and abs(an["B"]["mean"] - ANCHOR_B) < A137_TOL_ANCHOR)
    ok &= rec("A137-2", a_ok and b_ok,
              "锚复现：区A=%.6f(需 %.4f±%.0e) 区B=%.6f(需 %.4f±%.0e) n= %d/%d"
              % (an["A"]["mean"], ANCHOR_A, A137_TOL_ANCHOR,
                 an["B"]["mean"], ANCHOR_B, A137_TOL_ANCHOR,
                 an["A"]["n"], an["B"]["n"]), value=an)

    # ---------------- A137-3：★★★ OFF 臂逐事实 NLL 在全部 5 个 ρ 上**逐位相同**
    #   ★ `OFF` 用**该 ρ 的 γ***（见 `dose_scan` docstring）⇒ 本守卫证明 `γ·m ≡ 0`
    #     精确成立、γ 不从别的路径（bias/残流缩放）泄漏。
    off_rows = {}
    for rho in RHO_GRID:
        for seed in seeds3:
            g = RES["gamma137"].get(str(rho), {}).get(str(seed))
            if g is None:
                g = _solve_gamma_star_at(model, chunks, seed, rho)
                RES["gamma137"].setdefault(str(rho), {})[str(seed)] = g
            r = run_arm("OFF", seed, tok, model, facts, chunks, train_keys, eval_keys,
                        g, False, False, facts)
            k = "OFF|%s|%s" % (rho, seed)
            RES["nll"][k] = r.pop("nll_true")
            RES["arms"][k] = r
            off_rows["%s|%s" % (rho, seed)] = RES["nll"][k]
            dump("stageA.json")
    # 逐 seed：把 5 个 ρ 的逐事实 NLL 两两比，取最大绝对差
    max_abs = 0.0
    per_seed_max = {}
    for seed in seeds3:
        series = [off_rows.get("%s|%s" % (rho, seed)) for rho in RHO_GRID]
        series = [s for s in series if s]
        m = 0.0
        for i in range(n_facts):
            vs = [float(s[str(i)]) for s in series if str(i) in s]
            if len(vs) > 1:
                m = max(m, max(vs) - min(vs))
        per_seed_max[str(seed)] = m
        max_abs = max(max_abs, m)
    ok &= rec("A137-3", max_abs == 0.0,
              "OFF 跨 5 个 rho 的最大绝对差=%.3e" % max_abs
              + " (need 恰为 0) per_seed=%s" % {k: "%.3e" % v
                                                for k, v in per_seed_max.items()},
              value={"max_abs": max_abs, "per_seed": per_seed_max})

    # ---------------- A137-6：评测期 write_calls 不增长
    g6 = RES["gamma137"]["0.2966"][str(seeds3[0])]
    st6 = D90.make_stack(gamma=g6, seed=seeds3[0])
    D90.write_phase(model, st6, chunks[:20])
    before = {li: m.write_calls for li, m in st6.mems.items()}
    _ = measure_nll_by_fact(model, st6, facts)
    after = {li: m.write_calls for li, m in st6.mems.items()}
    ok &= rec("A137-6", before == after,
              "评测期 write_calls %s -> %s（需不增长）" % (before, after), value=after)
    st6.remove()

    # ---------------- A137-7：ORACLE 在 ρ=0.15 与 ρ=0.60 **两端**都测，均 ≥ 0.90
    ora = {}
    for rho in (RHO_ENDPOINT_LO, RHO_ENDPOINT_HI):
        g = RES["gamma137"][str(rho)][str(seeds3[0])]
        acc_o, n_o, _ = run_oracle(tok, model, facts, g)   # ★ 传该端的 γ
        ora[str(rho)] = {"acc_item": float(acc_o), "n_item": int(n_o), "gamma": g}
        print("  [A137-7] rho=%.2f gamma=%.6f ORACLE acc_item=%.4f n=%d"
              % (rho, g, acc_o, n_o), flush=True)
    RES["oracle137"] = ora
    ora_ok = all(v["acc_item"] >= ORACLE_CAP_MIN for v in ora.values())
    ok &= rec("A137-7", ora_ok,
              "ORACLE 两端 acc_item=%s（需均 ≥%.2f）"
              % ({k: round(v["acc_item"], 4) for k, v in ora.items()}, ORACLE_CAP_MIN),
              value=ora)

    # ---------------- A137-11：`C137(ρ,ρ) == 0`（自比较恰为 0）
    self_c = {}
    for rk, keys in (("A", [i for i in range(n_facts) if i in tr_set]),
                     ("B", [i for i in range(n_facts) if i not in tr_set])):
        for rho in RHO_GRID:
            r = _paired_C137(rho, rho, seeds3, keys, n_facts)
            self_c["%s|%s" % (rk, rho)] = None if r is None else r["C"]
    bad11 = {k: v for k, v in self_c.items() if v is None or v != 0.0}
    ok &= rec("A137-11", not bad11,
              "C137(ρ,ρ)==0 逐点=%s（非 0 者 %s）"
              % ({k: v for k, v in self_c.items()}, bad11 or "无"), value=self_c)

    # ---------------- A137-12：判据实现**不得**读 `acc_q`/`acc_item`（用 `ast`，`K14`）
    import ast as _ast
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = _ast.parse(src)
    crit_names = {"crit137", "_delta_by_fact", "_paired_C137"}
    hits = []
    for fnode in [x for x in _ast.walk(tree)
                  if isinstance(x, _ast.FunctionDef) and x.name in crit_names]:
        for tgt in _ast.walk(fnode):
            nm = None
            if isinstance(tgt, _ast.Name):
                nm = tgt.id
            elif isinstance(tgt, _ast.Attribute):
                nm = tgt.attr
            if nm in ("acc_q", "acc_item"):
                hits.append("%s:%d" % (fnode.name, tgt.lineno))
    ok &= rec("A137-12", not hits,
              "判据三函数内 `acc_q`/`acc_item` 引用=%s（需为空；`ast` 判定，非文本扫描）"
              % (hits or "无"), value=hits)

    RES["stageA_ok"] = bool(ok)
    RES["stageA_guards_src"] = "in-process"
    print("\n★ Stage A: %d/%d PASS"
          % (sum(1 for r in RES["stageA"] if r["ok"]), len(RES["stageA"])), flush=True)
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    # ★ DIR-137 只暴露本轮的三个阶段：`A`（Stage A 硬门）/ `dose`（剂量扫描+判据）/ `all`。
    #   ★★ `DIR-136` 的 `--stage rho` 与 `--stage main` **已移除**：`RES["dir"]` 已是 `DIR-137`，
    #      若保留它们，`--stage main` 会用 `DIR-136` 的 `formal` 产出一份**标错方向**的判决
    #      ——那是比死代码更坏的陷阱。`rho` 的数据由归档件 `dir136/out/rho.json` 提供（`A137-1`）。
    ap.add_argument("--stage", default="A", choices=["A", "dose", "all"])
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

    # ★ DIR-137：`A`/`all` 走 `stage_a137`（卡 §8 的 A137-1..12），不走 DIR-136 的 `stage_a`
    if a.stage in ("A", "all"):
        ok = stage_a137(tok, model, facts, chunks, facts_mis,
                        train_keys, eval_keys, sigma)
        dump("stageA.json")
        if not ok:
            print("★ Stage A 未通过 ⇒ 正式轮被阻断（Round standard 3）", flush=True)
            return 1
    if a.stage == "A":
        return 0

    # ★★★ DIR-137 `M1`：剂量扫描（5 ρ × 3 seed × 四臂，留存逐事实 NLL）
    if a.stage in ("dose", "all"):
        dose_scan(tok, model, facts, chunks, facts_mis, train_keys, eval_keys)
        v137 = crit137(facts, train_keys, eval_keys)
        print("\n★ 判决（卡 §4.5）：区A=%s 区B=%s"
              % (v137["A"]["state"], v137["B"]["state"]), flush=True)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())