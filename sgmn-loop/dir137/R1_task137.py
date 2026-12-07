#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-137 · R1 —— `§7.2-7b`「前向任务收益」**随 `ρ` 如何变化**（剂量—响应）

卡片：`revolve/DIR-137/DIRECTION_rev137_v10.md`（rev 1.0）
★★★ **实现版本声明（`Cycle 396` 更新）**：本文件实现 **`REV 1.2`**
   （`revolve/DIR-137/DIRECTION_rev137_v12.md`；其 §2 替换 `A137-2`，其余延续 `REV 1.1`）。
   · `REV 1.1`（`Cycle 395`）：自变量 `ρ`→**`γ`**；`A137-3` 重写为**注入见证四部分**；
     `A137-7` 改**网格准入闸门**；`A137-11` 改**合成夹具**；新增 `A137-13`/`A137-14`；
     新增报告量 `G(γ)` 与 `GRID-INADMISSIBLE` 归宿。
   · `REV 1.2`（`Cycle 396`）：`A137-2` 改**两级锚复现** —— ① 与从 `dir136/out/main.json`
     **重算**的精确锚差 `< 1e-9`（主判）；② 与 `D-176` 的 4 位发布值差 `< 1e-4`（交叉核对，
     **不单独定红**）。动因：`1e-6` 对 4 位小数锚**不可满足**（末位半格 `5.0e-05`）。
   · `REV 1.0` 的 `A137-3` 是**恒假守卫**（前提「`OFF` 无写入 ⇒ `γ` 无关」实测错，`max|Δ|=7.235`）；
     `REV 1.1` 已重写，本文件**不再**包含该错误断言。
   ⇒ **以 `revolve/DIR-137/DIRECTION_rev137_v12.md` 为准。**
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
# ★★★ `REV 1.1` 核心修订：**自变量由 `ρ` 改为 `γ`**（卡 §2.1）。
#   依据：`ρ` 在装置里**只**用于解 `γ* = ρ·k`（`k=0.9866–0.9892`），而真正进前向的是 `γ`
#   （`sgmn_module.py:161`：`hs_out = hs_out + mem.gamma * m`）；测量函数**只接受 `γ`**。
#   ⇒ 若把结论写成「收益随 `ρ` 如何变化」，等于声称操纵了一个**装置里并不直接存在**的量。
#   ★ `RHO_GRID` 仅保留给**校准层**（`A137-1` 复现 `ρ→γ*`）与 `A137-2` 的锚，**不再作自变量**。
RHO_GRID = (0.05, 0.15, 0.2966, 0.45, 0.60)   # 校准层网格（`ρ`，只用于解 γ*）
GAMMA_GRID = (0.05, 0.15, 0.25, 0.32)         # ★ `gamma_grid`（卡 §4；γ 轴，自变量）
GAMMA_ZERO = 0.0                              # ★ `G(γ)` 基线与 `A137-3` 注入见证的零点
GAMMA_MAX_OK = 0.32                           # `gamma_max_ok_measured`（`P137-1` 实测）
GAMMA_MIN_BAD = 0.34                          # `gamma_min_bad_measured`（`P137-1` 实测）
# ★★★ DIR-137 新增（卡 §4.4 机器可读块 s137-1-literal 逐项对应）
RHO_ENDPOINT_LO = 0.15           # ★ 仅 `A137-7` 历史读数对照用；**不是**判据端点
RHO_ENDPOINT_HI = 0.60           # ★ 同上
GAMMA_EP_LO = 0.05               # `gamma_endpoint_lo`：主对比下端（卡 §4）
GAMMA_EP_HI = 0.32               # `gamma_endpoint_hi`：主对比上端
ORACLE_CAP_MIN = 0.90            # `oracle_capability_min`（卡 §4.5 序 6）
N_FACT_PER_REGION = 16           # `n_fact_per_region`（= N_FACTS/2，仅作核对）
N_PAIR_PER_REGION = 48           # `n_pair_per_region` = 16 × SEEDS_RHO（3）
A137_TOL_GAMMA = 1e-12           # `A137-1` 容差（守卫，非判据；卡 §4.4 注）
ANCHOR_A = 7.3985                # `A137-2` 区 A 锚（`D-176` **已发布 4 位**，仅作②交叉核对）
ANCHOR_B = -7.6899               # `A137-2` 区 B 锚（同上）
# ★★★ `REV 1.2`：`A137-2` 改**两级锚复现**。
#   动因（Cycle 396 实测）：`1e-6` 对 4 位小数锚**不可满足** —— 区 A 差 8.0e-06、区 B 差 4.9e-05，
#   而 4 位小数的末位半格就是 5.0e-05。修法**不是**放松判据，而是换更精确的锚源：
#   `dir136/out/main.json` 存有 `D-176` 的逐事实 NLL 全浮点精度 ⇒ 可**重算**精确锚。
ANCHOR_TOL_EXACT = 1e-9          # ① 主判：与**重算**锚差 < 1e-9（派生；远严于原 1e-6）
ANCHOR_TOL_PUB = 1e-4            # ② 交叉核对：与 4 位发布值差 < 1e-4（派生 = 2×末位半格）
# ★ `N2′` 内点判定用：γ 轴上的 3 个相邻对（卡 §4 网格几何定死）
PAIR_ADJ = ((0.05, 0.15), (0.15, 0.25), (0.25, 0.32))
PAIR_EP = (GAMMA_EP_LO, GAMMA_EP_HI)          # `H137-λ′` 主对比（端点）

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


def load(name):
    """把已落盘的 `RES` **读回**（`Cycle 397` 补，`DEF-397-08`）。

    ★★★ 为什么必须有它：`dump()` 只写不读 ⇒ `dose_scan` 里那句
      `if k in RES["nll"]: continue`（本意是"续跑跳过"）**只在同一进程内有效**，
      跨进程**完全不生效**。
    ★★ 实测事故（`Cycle 397` 06:02）：重跑 `--stage dose` 时 `RES["nll"]` 从**空**开始，
      `dump()` **整文件覆盖** ⇒ 把上一轮已跑完的 **51 臂** `dose137.json`
      **冲成 11 臂** ⇒ **真实数据丢失**（只能重跑约 50 min 恢复）。
    ★ 教训：**"看起来有幂等性"比"没有幂等性"更危险** —— 它会让人不做备份。
    ★ 本函数**只补缺失的顶层键**，绝不覆盖已有内容（`setdefault` 语义）。
    """
    p = OUT / name
    if not p.exists():
        return False
    try:
        _old = json.loads(p.read_text(encoding="utf-8"))
    except Exception as _e:                                  # noqa: BLE001
        print("  [load] ★ 读 %s 失败（忽略，按空起跑）：%r" % (name, _e), flush=True)
        return False
    for k, v in _old.items():
        if k == "nll" and isinstance(v, dict):
            RES.setdefault("nll", {})
            for kk, vv in v.items():
                RES["nll"].setdefault(kk, vv)      # ★ 逐臂合并，不整块覆盖
        elif k == "arms" and isinstance(v, dict):
            RES.setdefault("arms", {})
            for kk, vv in v.items():
                RES["arms"].setdefault(kk, vv)
        else:
            RES.setdefault(k, v)
    return True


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

def _delta_by_fact(arm_a, arm_b, g, seed, n_facts):
    """`Δ = NLL_b(f) − NLL_a(f)`（逐事实配对）。★ **卡的定义是 `Δ = NLL_MIS − NLL_MEM`**
    ⇒ 调用方**必须**传 `("MEM","MIS")`（`a=MEM, b=MIS` ⇒ 得 `NLL_MIS − NLL_MEM`）。

    ★★★ `Cycle 395` 实测教训（`A137-2`）：旧版调用方传的是 `("MIS","MEM")`，
      于是算出的是 `NLL_MEM − NLL_MIS`，**量值与锚精确吻合但符号相反**
      （区A `−7.398508` vs 需 `+7.3985`；区B `+7.689949` vs 需 `−7.6899`）。
      锚守卫**精确抓住**了它 —— 这就是 `A137-2` 存在的理由。
      ⇒ 本版把该方向**在文档里写死**，并在 `A137-2` 用**合成夹具**先验证符号，再上真装置。

    ★ 本函数**只**读 `RES["nll"]`（判据唯一来源），**不读** `acc_q`/`acc_item`（`A137-12`）。
    """
    na = RES["nll"].get(f"{arm_a}|{g}|{seed}")
    nb = RES["nll"].get(f"{arm_b}|{g}|{seed}")
    if not na or not nb:
        return None
    out = {}
    for i in range(n_facts):
        ka, kb = str(i), str(i)
        if ka in na and kb in nb:
            out[i] = float(nb[kb]) - float(na[ka])
    return out or None


def _paired_C137(g1, g2, seeds, keys, n_facts):
    """`C137(γ₁→γ₂) = mean_{(f,s)} [Δ(f,s;γ₂) − Δ(f,s;γ₁)]` + 单侧 `p`。

    ★ 自变量是 **`γ`**（`REV 1.1` §2.1），不是 `ρ`。
    ★ 统计量 = 均值；检验 = **配对 sign-flip**（在每对 `(f,s)` 内翻转两 `γ` 的标签）。
      在「`γ₁`/`γ₂` 可交换」下 sign-flip 给出**精确** p，与分布形状无关（`K22`）。
    ★ 复用 `rand_test_p`（`DIR-136` 已发表的同一实现）⇒ 不新写尺子、口径一致。
    ★ 返回 `(C, p_pos, p_neg, null_sd, n, per_seed)`：
      `p_pos` 对应 `H1: C>0`；`p_neg` 对应 `H1: C<0`（把差值取负再同一检验，非另造判据）。
    """
    diffs, per_seed = [], {}
    for seed in seeds:
        # ★★★ 方向：卡定义 `Δ = NLL_MIS − NLL_MEM` ⇒ 传 ("MEM","MIS")（见 `_delta_by_fact`）
        d1 = _delta_by_fact("MEM", "MIS", g1, seed, n_facts)
        d2 = _delta_by_fact("MEM", "MIS", g2, seed, n_facts)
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
    """`M1`+`M2`：**`γ` 网格** 4 点 × 3 seed × 四臂 + `γ=0` 基线；**留存**逐事实 NLL。

    ★★★ `REV 1.1` 与 `REV 1.0` 的**根本差别**：自变量是 **`γ`**。
      旧版循环 `ρ`、每个 `ρ` 先解 `γ*` 再跑；本版**直接把网格值当 `γ` 传进装置**
      （`make_stack(gamma=g)`）⇒ **校准层不出现**在剂量扫描里。
      ★ 这不是「实现细节」：旧版问「收益随 `ρ` 变」，新版问「收益随 `γ` 变」，
        而装置里 `ρ` 从不直接进前向（`sgmn_module.py:161` 乘的是 `γ`）。
    ★ `γ=0` 基线（`OFF`）单独跑：`G(γ) = NLL_OFF(γ) − NLL_OFF(0)` 需要它（卡 §3.2）。

    ★ 四臂（卡 §3 臂表）：`OFF`（无写/无训练）、`INJ`（无写/有训练）、
      `MEM`（写/训练，真实内容）、`MIS`（写/训练，内容作废）。**判据只用 MEM 与 MIS。**
    """
    seeds3 = SEEDS6[:SEEDS_RHO]
    print("\n=== 剂量扫描（γ 网格 %d 点 × %d seed × 4 臂；留存逐事实 NLL）==="
          % (len(GAMMA_GRID), len(seeds3)), flush=True)

    # ---- ① `γ=0` 基线：`G(γ)` 的零点（卡 §3.2）
    for seed in seeds3:
        k = "OFF|%s|%s" % (GAMMA_ZERO, seed)
        if k in RES["nll"]:
            continue
        r = run_arm("OFF", seed, tok, model, facts, chunks, train_keys, eval_keys,
                    GAMMA_ZERO, False, False, facts)
        RES["nll"][k] = r.pop("nll_true")
        RES["arms"][k] = r
        dump("dose137.json")
    print("  [γ=0] 基线 OFF 三 seed 完成", flush=True)

    # ---- ② `γ` 网格：四臂全跑
    cfg = (("OFF", False, False, facts),
           ("INJ", False, True, facts),
           ("MEM", True, True, facts),
           ("MIS", True, True, facts_mis))
    for g in GAMMA_GRID:
        key_g = str(g)
        for seed in seeds3:
            for name, dw, tr, wf in cfg:
                k = f"{name}|{key_g}|{seed}"
                if k in RES["nll"]:
                    print("  [γ=%.2f seed=%d] %s 已留存，跳过" % (g, seed, name), flush=True)
                    continue
                r = run_arm(name, seed, tok, model, facts, chunks, train_keys, eval_keys,
                            g, dw, tr, wf)
                RES["nll"][k] = r.pop("nll_true")     # ★ `M2`：**留存**，不丢弃
                RES["arms"][k] = r
                dump("dose137.json")
            print("  [γ=%.2f seed=%d] 四臂完成" % (g, seed), flush=True)
    return True


def report_G137(facts, train_keys, eval_keys):
    """`G(γ) = NLL_OFF(γ) − NLL_OFF(0)`（卡 §3.2）—— ★★ **只报告，不进判据**。

    ★★★ 三条明禁（卡 `S137-16`）：**不得**把 `G` 从 `C137` 减去、**不得**相除、**不得**用于校正。
      理由（advisor 逐字）：`MIS − MEM` 中任何**加性** `OFF` 项本就**代数抵消**；
      `OFF` 与 `MEM/MIS` 在**写入与读出训练上并不匹配**；
      基准注入可能经**下游非线性**改变内容对比 ⇒ 那是**效应修饰**，**不是**可简单减掉的**加性混淆**。
    ★ 同时报告 `MEM − OFF` 与 `MIS − OFF` 的分解（advisor #11）。
    ★ 本函数**不返回**任何被 `crit137` 消费的量；`A137-14` 用 `ast` 断言这一点。
    """
    n_facts = len(facts)
    seeds3 = SEEDS6[:SEEDS_RHO]
    out = {"G": {}, "MEM_minus_OFF": {}, "MIS_minus_OFF": {}}
    for g in GAMMA_GRID:
        key_g = str(g)
        per = {"G": [], "MEM_minus_OFF": [], "MIS_minus_OFF": []}
        for seed in seeds3:
            off0 = RES["nll"].get("OFF|%s|%s" % (GAMMA_ZERO, seed))
            offg = RES["nll"].get("OFF|%s|%s" % (key_g, seed))
            memg = RES["nll"].get("MEM|%s|%s" % (key_g, seed))
            misg = RES["nll"].get("MIS|%s|%s" % (key_g, seed))
            if not (off0 and offg):
                continue
            for i in range(n_facts):
                si = str(i)
                if si in off0 and si in offg:
                    per["G"].append(float(offg[si]) - float(off0[si]))
                if memg and si in memg:
                    per["MEM_minus_OFF"].append(float(memg[si]) - float(offg[si]))
                if misg and si in misg:
                    per["MIS_minus_OFF"].append(float(misg[si]) - float(offg[si]))
        out["G"][key_g] = (float(np.mean(per["G"])) if per["G"] else None,
                           len(per["G"]))
        out["MEM_minus_OFF"][key_g] = (float(np.mean(per["MEM_minus_OFF"]))
                                       if per["MEM_minus_OFF"] else None,
                                       len(per["MEM_minus_OFF"]))
        out["MIS_minus_OFF"][key_g] = (float(np.mean(per["MIS_minus_OFF"]))
                                       if per["MIS_minus_OFF"] else None,
                                       len(per["MIS_minus_OFF"]))
    RES["G137"] = out
    dump("dose137.json")
    print("\n=== 报告量 G(γ)（★ 只报告，**不进**判据；卡 S137-16）===", flush=True)
    for g in GAMMA_GRID:
        kg = str(g)
        gv, gn = out["G"][kg]
        mv, mn = out["MEM_minus_OFF"][kg]
        sv, sn = out["MIS_minus_OFF"][kg]
        print("  γ=%.2f  G=%s (n=%d)  MEM−OFF=%s (n=%d)  MIS−OFF=%s (n=%d)"
              % (g, "None" if gv is None else "%+.4f" % gv, gn,
                 "None" if mv is None else "%+.4f" % mv, mn,
                 "None" if sv is None else "%+.4f" % sv, sn), flush=True)
    print("  ★ 这三列**不得**与 `C137` 相减/相除/校正（`S137-16`）。", flush=True)
    return out


def crit137(facts, train_keys, eval_keys):
    """`M3`：3 相邻对 + 端点对 算 `C137` + 随机化 `p`，按卡 §4.5 序 1..8 下判。

    ★ 每区**各自**判、**不合并**（卡 `F137-1`）。
    ★★ 自变量是 **`γ`**（`REV 1.1` §2.1）。
    ★★★ 本函数**不读** `RES["G137"]`（`A137-14`）：`G(γ)` 只由 `report_G137` 打印。
    ★ `Δ_inject` **不**在本函数内出现（卡 `F137-2`：诊断与判据不混报）。
    """
    n_facts = len(facts)
    seeds3 = SEEDS6[:SEEDS_RHO]
    tr_set = set(train_keys)
    regions = {"A": [i for i in range(n_facts) if i in tr_set],
               "B": [i for i in range(n_facts) if i not in tr_set]}
    print("\n=== 判据（每区 %d 对 = %d 事实 × %d seed；γ 轴）==="
          % (N_PAIR_PER_REGION, N_FACT_PER_REGION, SEEDS_RHO), flush=True)

    pairs = list(PAIR_ADJ) + [PAIR_EP]
    out = {}
    for rk, keys in regions.items():
        # ---- `A137-11`：自比较必须恰为 0（配对索引错误的直接见证）
        self_c = {}
        for g in GAMMA_GRID:
            r = _paired_C137(g, g, seeds3, keys, n_facts)
            self_c[str(g)] = None if r is None else r["C"]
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
    # ★★★ `Cycle 397`（`DEF-397-07`）：`oracle137` **只在 `stage_a137` 里算**（`A137-7`）。
    #   `--stage dose` **单独**跑时它从没被算过 ⇒ `ora` 为空 ⇒ `ora_ok=False`
    #   ⇒ 落 `GRID-INADMISSIBLE`，而**违规集合是空 `{}`** ⇒ **空触发**。
    #   ★★ 这是"**未计算被当成结论**"的又一例，且发生在**专为防此事而设**的归宿上。
    #   ⇒ 空则从 `stageA.json` **读回**（与 `A137-1` 读回 `dir136/out/rho.json` 同型），
    #     并在读数里标明来源，避免"看起来是本次算的"。
    _ora_src = "本进程"
    if not ora:
        try:
            _sa = json.loads((OUT / "stageA.json").read_text(encoding="utf-8"))
            ora = _sa.get("oracle137") or {}
            _ora_src = "stageA.json 读回"
        except Exception as _e:                              # noqa: BLE001
            print("  [crit137] ★ 读回 stageA.json 的 oracle137 失败：%r" % (_e,), flush=True)
    if ora:
        RES["oracle137"] = ora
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
        # 序 1 / 2 / 3：先看守卫 —— 未计算 ≠ FAILED
        # ★★★ `REV 1.1` 序 1：网格准入**独立归宿** `GRID-INADMISSIBLE`（卡 `N5′`/`S137-15`）。
        #   旧版把它塞进 `CENSORED`，于是"尺子在该刻度已失准"被"测不到"淹没 ——
        #   而前者是**关于装置的发现**（`ρ=0.60` 的 `0.6042` 就是边界证据），必须能单独检索。
        if not ora_ok:
            return "GRID-INADMISSIBLE", (
                ("序1 网格某点 ORACLE<%.2f：%s ⇒ 判据**未计算**（`N5′`）"
                 % (ORACLE_CAP_MIN,
                    {k: round(float(v.get("acc_item", 0.0)), 4) for k, v in ora.items()}))
                + "；不得记 NO-DOSE、不得临时删点换点，须再开 revision")
        if s90_bad:
            return "CENSORED", "序2 守卫①：MEM S90_post>%.2f %s" % (S90_GATE, s90_bad)
        if nonfin:
            return "DEVICE-FAILED", "序3 非有限/发散臂 %s" % nonfin[:4]
        if not guards_ok:
            return "CENSORED", "序5 Stage A 未通过（来源 %s）" % guards_src
        if not reg["complete"]:
            return "CENSORED", "序2 配对数不完整（期望 %d）" % reg["n_expected"]
        ep = reg["endpoint"]
        if ep is None:
            return "CENSORED", "序2 端点对比缺失"
        # 序 6/7/8
        sig_pos = ep["p_pos"] <= ALPHA_REGION
        neg_sig = [k for k, v in reg["adjacent"].items()
                   if v["C"] < 0 and v["p_neg"] <= ALPHA_REGION]
        if ep["C"] > 0 and sig_pos and not neg_sig:
            return "DOSE-MONOTONE", ("序6 端点 C=%+.4f>0 p_pos=%.3e<=%.1e 且无相邻显著负"
                                     % (ep["C"], ep["p_pos"], ALPHA_REGION))
        if ep["C"] > 0 and sig_pos and neg_sig:
            return "INTERIOR-PEAK", ("序7 端点 C=%+.4f>0 p_pos=%.3e 但相邻显著负 %s"
                                     % (ep["C"], ep["p_pos"], neg_sig))
        return "NO-DOSE", ("序8 端点 C=%+.4f p_pos=%.3e>%.1e 或不正 ⇒ 该区无剂量依赖"
                           % (ep["C"], ep["p_pos"], ALPHA_REGION))

    RES["crit137"]["guards_src"] = guards_src
    RES["crit137"]["guards_ok"] = bool(guards_ok)
    RES["crit137"]["oracle"] = ora
    RES["crit137"]["oracle_src"] = _ora_src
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

    # ---------------- A137-2：★ 先用**合成夹具**验符号，再上真装置复现 `D-176` 锚
    #   ★★★ 为什么要有夹具（advisor #2）：`Cycle 395` 实测「量值精确吻合、符号相反」
    #      ⇒ 根因是 `_delta_by_fact` 的**调用方向**（卡定义 `Δ=NLL_MIS−NLL_MEM`）。
    #      仅凭「交换参数后碰巧对上锚」不算验证 —— 须先用**已知答案**的合成数据确认符号口径。
    syn = {"MEM|SYNTH|1": {"0": 10.0, "1": 20.0},
           "MIS|SYNTH|1": {"0": 7.0, "1": 25.0}}
    RES["nll"].update(syn)
    try:
        d_syn = _delta_by_fact("MEM", "MIS", "SYNTH", 1, 2)
        exp_syn = {0: -3.0, 1: 5.0}          # NLL_MIS − NLL_MEM
        syn_ok = (d_syn is not None and len(d_syn) == 2
                  and all(abs(d_syn[i] - exp_syn[i]) < 1e-12 for i in exp_syn))
        # 再验 `_paired_C137` 的**差值符号**：γ₂ 的 Δ 更大 ⇒ C>0（此处构造 C=−3）
        RES["nll"].update({"MEM|SYNTH2|1": {"0": 10.0}, "MIS|SYNTH2|1": {"0": 8.0},
                           "MEM|SYNTH3|1": {"0": 10.0}, "MIS|SYNTH3|1": {"0": 5.0}})
        c_syn = _paired_C137("SYNTH2", "SYNTH3", [1], [0], 1)
        syn_ok = syn_ok and c_syn is not None and abs(c_syn["C"] - (-3.0)) < 1e-12
    finally:
        for k in ("MEM|SYNTH|1", "MIS|SYNTH|1", "MEM|SYNTH2|1", "MIS|SYNTH2|1",
                  "MEM|SYNTH3|1", "MIS|SYNTH3|1"):
            RES["nll"].pop(k, None)
    print("  [A137-2 夹具] Δ=%s（需 {0:-3.0,1:+5.0}）C_syn=%s ⇒ %s"
          % (d_syn, None if c_syn is None else round(c_syn["C"], 6),
             "符号口径 OK" if syn_ok else "★符号口径错"), flush=True)

    # ---- ① 精确锚：从归档 `dir136/out/main.json` **重算**（全浮点精度）
    _exact, _exact_n = {}, {}
    try:
        #   ★ 用**模块级** `json`（第 50 行），**不得**用 `_json`：本函数第 952 行有
        #   `import json as _json` ⇒ `_json` 是**局部名**，在 889 行尚未绑定 ⇒ 会
        #   `UnboundLocalError`（`Cycle 397` 实测踩中，见 `DEF-397-01`）。
        _a136 = json.loads((_ROOT / "dir136" / "out" / "main.json").read_text(encoding="utf-8"))
        _n136 = _a136.get("nll") or {}
        _tr = set(train_keys)
        for _rk in ("A", "B"):
            _ks = [i for i in range(n_facts)
                   if (i in _tr) == (_rk == "A")]
            _vs = []
            for _s in SEEDS6:
                _me = _n136.get("MEM|%s" % _s)
                _mi = _n136.get("MIS|%s" % _s)
                if not _me or not _mi:
                    continue
                for _i in _ks:
                    if str(_i) in _me and str(_i) in _mi:
                        _vs.append(float(_mi[str(_i)]) - float(_me[str(_i)]))
            _exact[_rk] = float(np.mean(_vs)) if _vs else None
            _exact_n[_rk] = len(_vs)
    except Exception as _e:                                   # noqa: BLE001
        _exact, _exact_n = {"A": None, "B": None}, {"A": 0, "B": 0}
        print("  [A137-2] ★ 读 dir136/out/main.json 失败：%r" % (_e,), flush=True)

    # ---- ② 真装置：ρ=0.2966 全 6 seed（数据由上面 A137-4/5 块产生）
    tr_set = set(train_keys)
    an = {}
    for rk, keys in (("A", [i for i in range(n_facts) if i in tr_set]),
                     ("B", [i for i in range(n_facts) if i not in tr_set])):
        ds = []
        for seed in SEEDS6:
            d = _delta_by_fact("MEM", "MIS", "0.2966", seed, n_facts)   # ★ 方向已修
            if d:
                ds += [d[i] for i in keys if i in d]
        an[rk] = {"n": len(ds), "mean": float(np.mean(ds)) if ds else None,
                  "n_expected": len(keys) * len(SEEDS6)}
    # ---- ① 精确级（主判）与 ② 发布级（交叉核对）
    ex_ok = {}
    pub_dev = {}
    for rk in ("A", "B"):
        m = an[rk]["mean"]
        ex = _exact.get(rk)
        ex_ok[rk] = (m is not None and ex is not None
                     and abs(m - ex) < ANCHOR_TOL_EXACT)
        pub = ANCHOR_A if rk == "A" else ANCHOR_B
        pub_dev[rk] = None if m is None else abs(m - pub)
    pub_ok = all(v is not None and v < ANCHOR_TOL_PUB for v in pub_dev.values())
    an["synth_ok"] = bool(syn_ok)
    an["anchor_exact"] = _exact
    an["anchor_exact_n"] = _exact_n
    an["exact_ok"] = ex_ok
    an["pub_dev"] = pub_dev
    ok &= rec("A137-2", bool(syn_ok) and all(ex_ok.values()),
              "fixture=%s exactA=%+.9f exactB=%+.9f tol=%.0e pub=%s"
              % ("OK" if syn_ok else "FAIL",
                 an["A"]["mean"], an["B"]["mean"], ANCHOR_TOL_EXACT,
                 {k: ("None" if v is None else "%.1e" % v) for k, v in pub_dev.items()}),
              value=an)

    # ---------------- A137-3：★★★ **注入见证**（`REV 1.1` 重写；旧版是恒假守卫）
    #   ★★★ 旧版断言「`OFF` 无写入 ⇒ `γ` 完全无关 ⇒ 逐事实 NLL 跨 5 个 ρ 逐位相同」，
    #      实测最大差 **7.235** ⇒ **前提错**：`read()` 的 `m = Wo @ W @ Wq @ c` 由**输入**算出，
    #      而 `W = W0 + U Vᵀ`、`W0 = mk(d_v,d_k)` 是**随机非零**矩阵 ⇒ 无写入时 `m ≠ 0`，
    #      `γ·m`（`sgmn_module.py:161`）**仍然注入**。
    #   ★ 本版四部分（卡 §6）：① 校准层归档；② 测量 API 只收 γ；③ ast 仅防御补充；
    #      ④ **同一无写入状态直接验证**：γ=0 注入恰为 0、且注入只在 161 行那一处乘法里。
    import json as _json
    import ast as _ast3

    # ---- ① 校准层确实产生并归档 `ρ→γ*`
    try:
        _arch = _json.loads((_ROOT / "dir136" / "out" / "rho.json").read_text(encoding="utf-8"))
        _rr = ((_arch.get("rho_scan") or {}).get("rows") or {})
        p1_miss = [("rho=%s" % r, s) for r in RHO_GRID
                   for s in (str(x) for x in SEEDS6[:SEEDS_RHO])
                   if not (_rr.get(str(r)) or {}).get(s, {}).get("gamma_star")]
        p1_ok = (not p1_miss)
    except Exception as e:                                    # noqa: BLE001
        p1_miss, p1_ok = ["读归档失败: %r" % (e,)], False

    # ---- ② 测量 API **只接受 `γ`**：`run_arm` 有形参 `gamma`、无形参 `rho`
    _src = pathlib.Path(__file__).read_text(encoding="utf-8")
    _tree = _ast3.parse(_src)
    _ra = [n for n in _ast3.walk(_tree)
           if isinstance(n, _ast3.FunctionDef) and n.name == "run_arm"]
    _ra_args = [a.arg for a in _ra[0].args.args] if _ra else []
    p2_ok = bool(_ra) and ("gamma" in _ra_args and "rho" not in _ra_args)

    # ---- ③ ast 防御性补充：剂量/判据层**不得**再解 γ*（γ 是自变量，不是导出量）
    _forbid = {"solve_gamma_star", "_solve_gamma_star_at"}
    p3_hits = []
    for fn in [n for n in _ast3.walk(_tree) if isinstance(n, _ast3.FunctionDef)
               and n.name in ("dose_scan", "crit137", "_paired_C137", "report_G137")]:
        for sub in _ast3.walk(fn):
            nm = sub.id if isinstance(sub, _ast3.Name) else (
                sub.attr if isinstance(sub, _ast3.Attribute) else None)
            if nm in _forbid:
                p3_hits.append("%s:%d" % (fn.name, sub.lineno))
    p3_ok = not p3_hits

    # ---- ④ 直接见证（两式）
    #   (a) `γ=0` ⇒ 注入**恰为 0**：把 `read` 换成返回零向量，模型输出须**逐位相同**
    #       ★ 这条**能失败**：若 `γ` 还从别的路径（bias/残流缩放）进入前向，两者必不同。
    st3 = D90.make_stack(gamma=GAMMA_ZERO, seed=seeds3[0])
    _ids = chunks[0].to(D90.DEV)

    def _zero_read(hs_in, drop_sg=False):
        return torch.zeros_like(hs_in)

    p4a_ok, p4a_det = False, "未测"
    try:
        with torch.no_grad():
            _Lreal = model(input_ids=_ids).logits.detach().clone()
        for _li, _m in st3.mems.items():
            _m.read = _zero_read
        with torch.no_grad():
            _Lzero = model(input_ids=_ids).logits.detach().clone()
        p4a_ok = bool(torch.equal(_Lreal, _Lzero))
        p4a_det = "max|Δlogits|=%.3e（需 0）" % float((_Lreal - _Lzero).abs().max())
    finally:
        for _li, _m in st3.mems.items():
            if "read" in _m.__dict__:
                del _m.read
        st3.remove()

    #   (b) `read()` 的返回值与 `mem.gamma` **无关**（逐位相同）⇒ γ **只**通过 161 行的乘法进入
    #       ★ 这条**能失败**：若将来把 γ 烤进 `read()`，三次返回必不同。
    p4b_ok, p4b_det = False, "未测"
    st3b = D90.make_stack(gamma=GAMMA_ZERO, seed=seeds3[0])
    try:
        with torch.no_grad():
            model(input_ids=_ids)                  # 填 `_hs_in`
        _li0 = sorted(st3b.mems)[0]
        _hs0 = st3b._hs_in[_li0].detach().clone()
        _mm = st3b.mems[_li0]
        _outs = []
        with torch.no_grad():
            for _g in (GAMMA_ZERO, 0.05, 0.15):
                _mm.gamma.data = torch.tensor(float(_g), device=D90.DEV)
                _outs.append(_mm.read(_hs0, False).detach().clone())
        p4b_ok = all(torch.equal(_outs[0], o) for o in _outs[1:])
        p4b_det = ("m 在 γ∈{0,0.05,0.15} 下 max|Δ|=%.3e（需 0，层 %s）"
                   % (max(float((_outs[0] - o).abs().max()) for o in _outs[1:]), _li0))
    finally:
        st3b.remove()

    ok &= rec("A137-3", bool(p1_ok and p2_ok and p3_ok and p4a_ok and p4b_ok),
              "①归档%s ②API只收γ%s ③无解γ*%s ④a γ=0注入0:%s ④b read不依赖γ:%s"
              % ("OK" if p1_ok else "★缺 %s" % p1_miss[:2],
                 "OK" if p2_ok else "★FAIL(%s)" % _ra_args,
                 "OK" if p3_ok else "★%s" % p3_hits,
                 p4a_det, p4b_det),
              value={"p1": p1_ok, "p2": p2_ok, "p3": p3_hits,
                     "p4a": p4a_ok, "p4b": p4b_ok, "read_args": _ra_args})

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

    # ---------------- A137-7：★★ **网格准入闸门**（`REV 1.1` 重写）
    #   ★ 角色变了：`REV 1.0` 里它是「期望它失败的守卫」；`REV 1.1` 里它是
    #     **网格是否可用的前置判据** —— 覆盖**每一个**网格 `γ`，且在网格被使用**之前**判。
    #   ★ 依据（`P137-1` 实测）：`γ=0.30→0.9479`、`0.32→0.9062`、`0.34→0.8958`
    #     ⇒ 边界在 `(0.32,0.34)`；**缝隙未测、不得外推**；`0.25` 本闸门首测。
    #   ★★★ 三读法：`acc_item<0.90` 只能说「**按本卡门不可准入**」，
    #     **不得**泛化为「读路径崩溃」（卡 §8 边界③）。
    ora = {}
    for g in GAMMA_GRID:
        acc_o, n_o, _ = run_oracle(tok, model, facts, g)
        ora[str(g)] = {"acc_item": float(acc_o), "n_item": int(n_o), "gamma": g}
        print("  [A137-7] γ=%.2f ORACLE acc_item=%.4f n=%d %s"
              % (g, acc_o, n_o, "≥%.2f ✔" % ORACLE_CAP_MIN
                 if acc_o >= ORACLE_CAP_MIN else "★<%.2f 按本卡门不可准入" % ORACLE_CAP_MIN),
              flush=True)
    RES["oracle137"] = ora
    ora_ok = all(v["acc_item"] >= ORACLE_CAP_MIN for v in ora.values())
    ok &= rec("A137-7", ora_ok,
              "网格准入：全 %d 点 acc_item=%s（需均 ≥%.2f）"
              % (len(GAMMA_GRID),
                 {k: round(v["acc_item"], 4) for k, v in ora.items()}, ORACLE_CAP_MIN),
              value=ora)

    # ---------------- A137-11：★ **合成夹具**自比较（`REV 1.1` 重写）
    #   ★ 旧版缺陷（advisor #18）：它用**真实剂量数据**做 `C137(ρ,ρ)==0`，
    #     但那些数据只有 `--stage dose` 才产生 ⇒ `--stage A` 时全为 `None`
    #     ⇒ **数据缺失被当成 PASS**（`Cycle 395` 实测：仅 `ρ=0.2966` 非 None）。
    #   ★ 本版改用**合成** NLL，与真数据**解耦**，且仍然**能失败**：
    #     两个 seed 的绝对值相差两个数量级 ⇒ 若配对索引串了 seed，自比较必 ≠ 0。
    _syn11 = {"MEM|SYN11|7": {"0": 1.0}, "MIS|SYN11|7": {"0": 4.0},
              "MEM|SYN11|9": {"0": 100.0}, "MIS|SYN11|9": {"0": 40.0},
              "MEM|SYN11A|7": {"0": 1.0}, "MIS|SYN11A|7": {"0": 4.0},
              "MEM|SYN11B|7": {"0": 1.0}, "MIS|SYN11B|7": {"0": 9.0}}
    RES["nll"].update(_syn11)
    try:
        self_c = {}
        for g in GAMMA_GRID:
            r = _paired_C137("SYN11", "SYN11", [7, 9], [0], 1)
            self_c[str(g)] = None if r is None else r["C"]
        bad11 = {k: v for k, v in self_c.items() if v is None or v != 0.0}
        # ★ 灵敏度证明：改一个端点 ⇒ 同一个尺子必须给出 ≠0（否则「恰为 0」毫无信息量）
        r_cross = _paired_C137("SYN11A", "SYN11B", [7], [0], 1)
        can_fail = (r_cross is not None and abs(r_cross["C"] - 5.0) < 1e-12)
    finally:
        for k in _syn11:
            RES["nll"].pop(k, None)
    ok &= rec("A137-11", (not bad11) and can_fail,
              "合成自比较 C(γ,γ)=%s（须全 0）；灵敏度反证 C(A,B)=%s（须 +5.0）⇒ %s"
              % ({k: v for k, v in self_c.items()},
                 None if r_cross is None else round(r_cross["C"], 6),
                 "OK" if (not bad11) and can_fail else "★FAIL"),
              value={"self_c": self_c, "can_fail_C": None if r_cross is None
                     else r_cross["C"], "can_fail": can_fail})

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

    # ---------------- A137-9：守卫取值**三级取源**可落地（`dump` → 磁盘 → 回读）
    #   ★ 旧版只写在 `crit137` 里、**没有** `rec()` 行 ⇒ `Stage A` 汇总里看不见它。
    #   ★ 本条验的是**机制**：写盘的 `stageA.json` 必须能被独立回读并给出 `stageA_ok`。
    #   ✓ 修顺序（`REV 1.2` §3）：先置 True 并 dump，再回读 —— 本条**只验回读机制**，
    #     真实 `stageA_ok` 在函数末尾写入（旧版在末尾之前读 ⇒ 单次运行内恒假）。
    p9_ok, p9_det = False, "未测"
    try:
        RES["stageA_ok"] = True
        dump("stageA.json")
        _p9 = OUT / "stageA.json"
        _d9 = _json.loads(_p9.read_text(encoding="utf-8"))
        p9_ok = (_d9.get("stageA_ok") is True)
        p9_det = "回读 %s：stageA_ok=%s（机制）" % (_p9.name, _d9.get("stageA_ok"))
    except Exception as e:                                   # noqa: BLE001
        p9_ok, p9_det = False, "回读失败 %r" % (e,)
    finally:
        RES.pop("stageA_ok", None)          # 清掉临时值，末尾写真实值

    # ---------------- A137-10：源码级守卫用 `ast`，且**该检测器能失败**
    #   ★ 不是"我用了 ast"这种自述，而是**变异证明**：合成两段源码，
    #     含 `acc_item` 的必须被抓住、不含的必须不被抓。
    #     （本项目反复踩的坑：通过 ≠ 有效；`DEF-393-01` 恒假守卫同族。）
    _snip_bad = ("def f(x):\n"
                 "    return x.acc_item\n")
    _snip_good = ("def f(x):\n"
                  "    return x.other\n")

    def _detector_hits(src_str):
        _t = _ast3.parse(src_str)
        _h = []
        for _fn in [z for z in _ast3.walk(_t) if isinstance(z, _ast3.FunctionDef)]:
            for _tg in _ast3.walk(_fn):
                _nm = (_tg.id if isinstance(_tg, _ast3.Name)
                       else (_tg.attr if isinstance(_tg, _ast3.Attribute) else None))
                if _nm in ("acc_q", "acc_item"):
                    _h.append(_nm)
        return _h

    _hit_bad = _detector_hits(_snip_bad)
    _hit_good = _detector_hits(_snip_good)
    p10_ok = bool(_hit_bad) and not _hit_good
    ok &= rec("A137-9", p9_ok, "三级取源：%s" % p9_det, value={"ok": p9_ok})
    ok &= rec("A137-10", p10_ok,
              "`ast` 检测器变异证明：含 acc_item 者报中=%s、不含者报中=%s（须 真/假）"
              % (_hit_bad or "无", _hit_good or "无"),
              value={"hit_bad": _hit_bad, "hit_good": _hit_good})

    # ---------------- A137-13：★ 新增 —— `MEM`/`MIS` **机制匹配**（卡 §3.1）
    #   ★ 为何是守卫（advisor #10）：判据 `C137 = NLL_MIS − NLL_MEM` 的**全部解释力**
    #     都建立在「两臂只差事实**内容身份**」上。若 `MIS` 在别处（键/提示/训练开关/seed/
    #     初始化/γ）也不同，`Δ` 就**不再**是内容对照。
    k13_keys = ([f["key"] for f in facts] == [f["key"] for f in facts_mis])
    k13_valset = (sorted(f["val"] for f in facts)
                  == sorted(f["val"] for f in facts_mis))
    k13_vnotid = ([f["val"] for f in facts] != [f["val"] for f in facts_mis])
    k13_sigma = (len(set(sigma)) == len(sigma)
                 and sigma != list(range(len(sigma))))
    # 锚点处两臂的逐事实 id 集合必须一致（配对前提）
    k13_idsets = []
    for seed in SEEDS6:
        a_ = RES["nll"].get("MEM|0.2966|%s" % seed)
        b_ = RES["nll"].get("MIS|0.2966|%s" % seed)
        if not a_ or not b_ or set(a_) != set(b_):
            k13_idsets.append(str(seed))
    ok13 = bool(k13_keys and k13_valset and k13_vnotid and k13_sigma and not k13_idsets)
    ok &= rec("A137-13", ok13,
              "机制匹配：键序%s 值多重集%s 值非同一%s σ非恒等%s 锚点id集不一致=%s"
              % (k13_keys, k13_valset, k13_vnotid, k13_sigma, k13_idsets or "无"),
              value={"keys": k13_keys, "valset": k13_valset, "vnotid": k13_vnotid,
                     "sigma": k13_sigma, "idsets": k13_idsets})

    # ---------------- A137-14：★ 新增 —— `G(γ)` **不得**进判据（卡 `S137-16`）
    #   ★ 三条明禁的实现级守卫：判据三函数内**不得**引用 `G137`/`report_G137`。
    hits14 = []
    for fnode in [x for x in _ast.walk(tree)
                  if isinstance(x, _ast.FunctionDef) and x.name in crit_names]:
        for tgt in _ast.walk(fnode):
            nm = None
            if isinstance(tgt, _ast.Name):
                nm = tgt.id
            elif isinstance(tgt, _ast.Attribute):
                nm = tgt.attr
            if nm in ("G137", "report_G137"):
                hits14.append("%s:%d" % (fnode.name, tgt.lineno))
    ok &= rec("A137-14", not hits14,
              "判据三函数内 `G(γ)` 引用=%s（须为空：只报告、不进判据）"
              % (hits14 or "无"), value=hits14)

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

    # ★★★ `Cycle 397`（`DEF-397-08`）：**先读回已落盘结果**，否则 `dose_scan` 的
    #   `if k in RES["nll"]: continue` 跨进程不生效，且 `dump()` 会整文件覆盖 ⇒ 数据丢失。
    if a.stage in ("dose", "all"):
        if load("dose137.json"):
            print("  [load] dose137.json 已读回：nll=%d 臂（将跳过已完成项）"
                  % len(RES.get("nll") or {}), flush=True)

    # ★★★ `Cycle 397`（`DEF-397-05`）：`--stage dose` **单独**调用时会绕过 `Stage A` 硬门
    #   （只有 `--stage all` 在上一段挡住了）。卡 §8 说「`Stage A` 未全绿不得进正式轮」，
    #   但那是**散文** ⇒ 这里把它**机械 enforce**。
    #   ★ 复用**同一判据**（`stageA.json` 的 `stageA_ok`），不另造一套读数 —— 避免"两份射程"。
    if a.stage == "dose":
        _sa, _saok = OUT / "stageA.json", False
        if _sa.exists():
            try:
                _saok = (json.loads(_sa.read_text(encoding="utf-8")).get("stageA_ok") is True)
            except Exception as _e:                          # noqa: BLE001
                print("  [硬门] 读 %s 失败：%r" % (_sa.name, _e), flush=True)
        if not _saok:
            print("★★ Stage A 未全绿（stageA.json 的 stageA_ok 非 True）⇒ 硬门拦截，"
                  "拒绝进入剂量扫描（Round standard 3 / 卡 §8）。", flush=True)
            return 1

    # ★★★ DIR-137 `M1`：剂量扫描（5 ρ × 3 seed × 四臂，留存逐事实 NLL）
    if a.stage in ("dose", "all"):
        dose_scan(tok, model, facts, chunks, facts_mis, train_keys, eval_keys)
        report_G137(facts, train_keys, eval_keys)      # ★ 只报告，不进判据（`A137-14`）
        v137 = crit137(facts, train_keys, eval_keys)
        print("\n★ 判决（卡 §4.5）：区A=%s 区B=%s"
              % (v137["A"]["state"], v137["B"]["state"]), flush=True)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())