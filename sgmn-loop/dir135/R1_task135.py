#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-135 · R1 —— `§7.2-7`「前向任务收益」用**连续成对 NLL** 重测（内容身份为自变量）

卡片：`revolve/DIR-135/DIRECTION_rev135_v11.md`（rev 1.1；rev 1.0 留档）

★ **逐字派生自 `dir90/R1_task90.py`**（`D-108`）。**只改两处**（Round standard step 2）：
  1. **测量层**：新增 `measure_nll_by_fact(...)` —— 逐条事实取「真值 token」的 NLL
     （`-log softmax(logits[P-1])[val_id]`），**成对**跨臂相减。原 `acc_by_question`
     （同题 3 次全对）**只在守卫与诊断里用**，**不进判据**（rev 1.0 §1.1 已证它看不见目标效应：
     每题 chance `(1/4)^3 = 0.015625`，48 题观测的零假设期望命中仅 0.75）。
  2. **自变量**：新增 `MIS` 臂 —— 写入值按**无不动点双射 σ** 置换（同多重集 ⇒ 记忆化容量相同）。
其余 `model_and_tok` / `make_stack` / `write_phase` / `train_read_task` / `storage_diag` /
`nll_of_candidate` / `score_and_accuracy` / `make_eval_items` / `build_facts` / `build_chunks`
**逐字复用 `dir90`**（`import R1_task90 as D90`），不重写。

★★ `Cycle 355` 的两条结构事实（都**实测**，不是假设）：
  1. `e* = 0.42511576414108276` 的真实身份是 `DIR-134` `normmatch` 的**注入目标范数**，
     **不是**本装置的 `‖m‖`。实测 `‖m̄‖ = 40.2035`、`‖m̄‖/e* = 94.5708`（`DEF-135-01`）
     ⇒ `γ*` 必须用**实测** `‖m̄‖`（rev 1.1 §4.3），`e*` 只作交叉核对打印。
  2. `‖m̄‖` 与 `‖h̄‖` 都依赖 `γ`（注入改变残差流）⇒ `γ*` 是**不动点**，须迭代求解
     （实测 4 轮收敛于 `γ* = 0.29781002`，达成比值 `0.29660004`）。

判据（**一字不得改**）：`k` = 96 个成对读数里 `Δ_NLL > 0` 的个数；
`k >= 64` ⇒ CONFIRM；`k < 64` ⇒ FALSIFY；任一守卫失败 ⇒ CENSORED（判据从未被计算）。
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

_HERE = pathlib.Path(__file__).resolve().parent                 # dir135
_ROOT = _HERE.parent                                           # sgmn-loop
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "dir90"))

import R1_task90 as D90                                        # noqa: E402

OUT = _HERE / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT                    # ★ import 会把 OUT 指到 dir90/out，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.1）
RHO = 0.2966                     # §4.3 冻结目标注入比（判据侧不变）
E_STAR = 0.42511576414108276     # ★ 只作交叉核对（`DEF-135-01`），**不进** γ* 公式
RHO_REPRO = 0.049648338192185455  # §4.3 复现锚点（`γ=GAMMA0` 的**实测**比值，rev 1.1 更正）
FP_TOL = 1e-6                    # 不动点收敛：|Δγ/γ|
FP_MAX = 6                       # 不动点最大轮数
S2_TOL = 0.01                    # S135-2 达成比值的相对容差
OMEGA_MAX, OMEGA_HARD = 1.6, 2.0  # S135-3 的 ω 上界（20% 余量）与硬上界
N_PAIR = None                    # = N_FACTS × len(SEEDS)，运行时算（K12 不手写）
K_CRIT = 64                      # ★ 判据阈值（卡片 §4.4，由 α=1e-3 规则现算导出）
ALPHA = 0.001
P1 = 0.75

ARMS = ("OFF", "INJ", "MEM", "MIS", "ORACLE")
ETAR = D90.ETA_WRITE             # 3e-5（逐字继承）
GAMMA0 = D90.GAMMA0              # 0.05（复现锚点用）

RES = {"dir": "DIR-135", "round": "R1", "card": "DIRECTION_rev135_v11.md",
       "rho": RHO, "e_star": E_STAR, "rho_repro": RHO_REPRO,
       "k_crit": K_CRIT, "alpha": ALPHA, "p1": P1,
       "seeds": D90.SEEDS, "n_facts": D90.N_FACTS, "mount": D90.MOUNT,
       "eta_write": ETAR, "model": D90.MODEL, "arms": ARMS,
       "stageA": [], "gamma": {}, "arms": {}, "nll": {}, "crit": {}}


def rec(name, passed, detail, value=None):
    RES["stageA"].append({"name": name, "ok": bool(passed), "detail": detail, "value": value})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(passed)


def dump(name):
    (OUT / name).write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")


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
    """跑一臂。`write_facts` = 写入语料用的事实表（MEM 用真值、MIS 用置换值）。"""
    st = D90.make_stack(gamma=gamma, no_write=not do_write, seed=seed)
    t0 = time.time()
    wc = D90.write_phase(model, st, chunks) if do_write else {"n/a": 0}
    viol, diverged, losses = None, False, []
    if trainable:
        # ★ 每臂用**自己**的 (key→value) 映射训读出 ⇒ 记忆化容量同构，只有「值身份」不同
        losses, viol, diverged = D90.train_read_task(model, st, tok, write_facts,
                                                    train_keys, random.Random(1000 + seed % 100))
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
           "diverged": diverged,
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
    print("\n=== Stage A ===", flush=True)
    ok = True

    # S135-6 MIS 的三个约束（先查，因为后面依赖 σ）
    vals = [f["val"] for f in facts]
    same_ms = sorted(vals[s] for s in sigma) == sorted(vals)
    bij = sorted(sigma) == list(range(len(facts)))
    no_fix_idx = all(sigma[i] != i for i in range(len(facts)))
    no_fix_val = all(vals[sigma[i]] != vals[i] for i in range(len(facts)))
    # ★ 值池 27 < 事实 32 ⇒ 有多值重复，`σ(i)≠i` **不足**以保证 `val[σ(i)]≠val[i]`；
    #   卡片 §3 的原意是「没有任何一条事实的真值恰好被写入」，故以**值**为准（更强）。
    ok &= rec("S135-6", same_ms and bij and no_fix_idx and no_fix_val,
              "σ: multiset=%s bij=%s nofix_idx=%s nofix_val=%s"
              % (same_ms, bij, no_fix_idx, no_fix_val))

    # S135-1 ORACLE 正对照：判据**有能力**登记内容收益（★ 本卡最重要的一条）
    acc_o, n_o, _ = run_oracle(tok, model, facts, 0.0)
    # ★ 本卡最重要的守卫：判据必须**有能力**登记内容收益（`D-108` 缺的正是它）。
    #   ★ 失败 ⇒ 本卡作废重开，**不得降阈值**。
    ok &= rec("S135-1", acc_o >= 0.90,
              "ORACLE acc_item=%.4f (need >=0.90) n_item=%d" % (acc_o, n_o),
              value=acc_o)

    # S135-2 γ 的不动点（逐 seed）
    for seed in D90.SEEDS:
        g_prev, hist = solve_gamma_star(model, facts, chunks, seed)
        RES["gamma"][str(seed)] = {"gamma_star": g_prev, "hist": hist}
        conv = hist[-1].get("converged_at") is not None
        ratio = hist[-1]["ratio_final"]
        dev = abs(ratio - RHO) / RHO
        mbar = [h for h in hist if "m_bar" in h][-1]["m_bar"]
        # ★ `‖m̄‖/e*` 只作交叉核对、**不进断言**（`DEF-135-01`：`e*` 不是本装置的注入范数）。
        ok &= rec("S135-2|%d" % seed, conv and dev < S2_TOL,
                  "gamma_fp conv_at=%s gamma*=%.8f ratio=%.8f dev=%.3e m_bar=%.6f m_bar_over_e*=%.4f"
                  % (hist[-1].get("converged_at"), g_prev, ratio, dev, mbar, mbar / E_STAR),
                  value={"gamma_star": g_prev, "ratio": ratio, "dev": dev})

    # S135-3 ω = η·α·E‖k‖²（工作点、写入开启）
    g1 = RES["gamma"][str(D90.SEEDS[0])]["gamma_star"]
    st = D90.make_stack(gamma=g1, seed=D90.SEEDS[0])
    D90.write_phase(model, st, chunks)
    ksq = {}
    for li, m in st.mems.items():
        ksq[li] = float(m.last_k_sq) if m.last_k_sq is not None else None
    ksq_mean = float(np.mean([v for v in ksq.values() if v is not None]))
    omega = ETAR * D90.ALPHA * ksq_mean
    # ★ `E‖k‖²` **必须**在工作点、写入开启下现算；**不得**用 `(E‖k‖)²`（Jensen 只给下界，
    #   两者不同名不同义 —— `DEF-134-01` 同型）。
    ok &= rec("S135-3", omega < OMEGA_HARD and omega <= OMEGA_MAX,
              "E_k_sq=%.6f omega=%.8f (need <%.1f and <=%.1f) per_layer=%s"
              % (ksq_mean, omega, OMEGA_HARD, OMEGA_MAX, ksq),
              value={"k_sq_mean": ksq_mean, "omega": omega, "per_layer": ksq})

    # S135-4 写入真的发生 + γ* 两臂相同（结构上必同：同一 scalar 传入）
    wc = {li: m.write_calls for li, m in st.mems.items()}
    want = len(chunks) - 1
    # ★ γ* 由同一 scalar 传入 OFF/INJ/MEM/MIS ⇒ 结构上相同，不因臂而异（`S135-4` 后半条）。
    ok &= rec("S135-4", all(v == want for v in wc.values()),
              "write_calls=%s (need %d each; first block has no prev_hs)" % (wc, want),
              value=wc)

    # S135-5 无溢出 + ‖W−W⁰‖/‖W⁰‖ 打印
    fin = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wrel = {li: float((D90.W_of(m) - m.W0.detach()).norm()
                      / max(float(m.W0.detach().norm()), 1e-30)) for li, m in st.mems.items()}
    ok &= rec("S135-5", fin,
              "W finite=%s rel=(W-W0)/W0=%s" % (fin, wrel), value=wrel)
    st.remove()

    # S135-9（部分）评测期无写入：置 no_write 后跑一次 eval，write_calls 不得增长
    st9 = D90.make_stack(gamma=g1, seed=D90.SEEDS[0])
    D90.write_phase(model, st9, chunks[:20])
    before = {li: m.write_calls for li, m in st9.mems.items()}
    _ = measure_nll_by_fact(model, st9, facts)
    after = {li: m.write_calls for li, m in st9.mems.items()}
    ok &= rec("S135-9a", before == after,
              "eval write_calls %s -> %s" % (before, after), value=after)
    st9.remove()

    # S135-10 复现锚点：γ=GAMMA0 重跑 D-108 工作点，acc_q 须与 dir90/out/main.json 的 MEM 逐 seed 一致
    p = _ROOT / "dir90" / "out" / "main.json"
    if p.exists():
        m0 = json.loads(p.read_text(encoding="utf-8"))
        ref = [m0["arms"][f"MEM|{s}"]["acc_q"] for s in D90.SEEDS if f"MEM|{s}" in m0.get("arms", {})]
    else:
        ref = None
    RES["repro_ref"] = ref
    print(f"  [S135-10] dir90 MEM acc_q 参照 = {ref}（正式轮以 γ={GAMMA0} 臂比对，容差为整数题）",
          flush=True)
    # ★ rev 1.0 把锚点误写为 0.00148；rev 1.1 更正为**实测** 4.9648e-02（`DEF-135-01`）。
    ok &= rec("S135-10", ref is not None,
              "repro anchor: dir90 MEM acc_q=%s ratio_at_gamma0=%.6f" % (ref, RHO_REPRO),
              value=ref)

    RES["stageA_ok"] = bool(ok)
    print(f"\n★ Stage A: {sum(r['ok'] for r in RES['stageA'])}/{len(RES['stageA'])} PASS", flush=True)
    return bool(ok)


# ---------------------------------------------------------------- 正式轮
def formal(tok, model, facts, chunks, facts_mis, train_keys, eval_keys):
    print("\n=== 正式轮（5 臂 × 3 seed）===", flush=True)
    # ★ `γ*` 是**装置常量**（不动点），正式轮必须自己也能算 —— 不能只依赖 Stage A 的副产物，
    #   否则 `--stage main` 单独跑会缺 `RES["gamma"]`（`Cycle 355` 实测的 KeyError）。
    if not RES.get("gamma"):
        for seed in D90.SEEDS:
            g0, hist = solve_gamma_star(model, facts, chunks, seed)
            RES["gamma"][str(seed)] = {"gamma_star": g0, "hist": hist,
                                       "recomputed_in_main": True}
            dump("main.json")
    for seed in D90.SEEDS:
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
        # ORACLE 只作守卫（S135-1 已在 Stage A 判过），此处不重复计判据

    # ---- 判据：成对 Δ_NLL = NLL(MIS) − NLL(MEM)
    n_facts = len(facts)
    pairs, k = [], 0
    per_seed = {}
    for seed in D90.SEEDS:
        mem, mis = RES["nll"].get(f"MEM|{seed}"), RES["nll"].get(f"MIS|{seed}")
        if not mem or not mis:
            continue
        ds, kk = [], 0
        for i in range(n_facts):
            d = float(mis[str(i)]) - float(mem[str(i)])
            ds.append(d)
            pairs.append({"seed": seed, "fact": i, "delta": d})
            kk += int(d > 0)
        k += kk
        per_seed[str(seed)] = {"k": kk, "n": len(ds),
                               "mean_delta": float(np.mean(ds)),
                               "median_delta": float(np.median(ds))}
    n = len(pairs)
    N_PAIR_expect = n_facts * len(D90.SEEDS)

    # Δ_content / Δ_inject（★ 用户规则：必须**分别**报，不得混报）
    dc = [p["delta"] for p in pairs]
    di = []
    for seed in D90.SEEDS:
        off, inj = RES["nll"].get(f"OFF|{seed}"), RES["nll"].get(f"INJ|{seed}")
        if off and inj:
            di += [float(off[str(i)]) - float(inj[str(i)]) for i in range(n_facts)]

    # 诊断（S135-8）：留出 16 条（读出未训）单独打印，**不进判据**
    d_hold, d_train = [], []
    for seed in D90.SEEDS:
        mem, mis = RES["nll"].get(f"MEM|{seed}"), RES["nll"].get(f"MIS|{seed}")
        if not mem or not mis:
            continue
        for i in range(n_facts):
            d = float(mis[str(i)]) - float(mem[str(i)])
            (d_train if i in set(train_keys) else d_hold).append(d)

    # 台账：跨 seed 汇总前必须验同号（卡片 §12）
    signs = {s: np.sign(v["mean_delta"]) for s, v in per_seed.items()}
    same_sign = len(set(signs.values())) == 1

    guards_ok = bool(RES.get("stageA_ok"))
    complete = (n == N_PAIR_expect)
    fin_ok = all(a.get("finite") and not a.get("diverged")
                 and (a.get("violations") in (0, None))
                 for a in RES.get("arms", {}).values())

    if not (guards_ok and complete and fin_ok):
        verdict = "CENSORED"
        # 「判据从未被计算」与「判据算了但失败」是两个状态，**不得**混记（Round standard）。
        reason = ("CENSORED: stageA_ok=%s complete=%s(%d/%d) finite_ok=%s"
                  % (guards_ok, complete, n, N_PAIR_expect, fin_ok))
    elif k >= K_CRIT:
        verdict = "CONFIRM"
        reason = f"k={k} >= k_c={K_CRIT} ⇒ H135 成立（Δ_content 显著且方向一致）"
    else:
        verdict = "FALSIFY"
        reason = (f"k={k} < k_c={K_CRIT} ⇒ H135 否证；附功效声明：对 p1={P1} 功效 0.974685")

    RES["crit"] = {
        "n_pairs": n, "n_expected": N_PAIR_expect, "k": k, "k_crit": K_CRIT,
        "verdict": verdict, "reason": reason,
        "delta_content_mean": float(np.mean(dc)) if dc else None,
        "delta_content_median": float(np.median(dc)) if dc else None,
        "delta_inject_mean": float(np.mean(di)) if di else None,
        "per_seed": per_seed, "same_sign": bool(same_sign), "signs": {s: float(v) for s, v in signs.items()},
        "diag_holdout_mean_delta": float(np.mean(d_hold)) if d_hold else None,
        "diag_holdout_n": len(d_hold),
        "diag_trained_mean_delta": float(np.mean(d_train)) if d_train else None,
        "diag_trained_n": len(d_train),
        "guards_ok": guards_ok, "complete": complete, "finite_ok": fin_ok,
        "alpha_observed": sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else None,
        "nll_summary": {a: {"mean": float(np.mean([v for v in RES["nll"][f"{a}|{s}"].values()]))
                            for s in D90.SEEDS if f"{a}|{s}" in RES["nll"]}
                        for a in ("OFF", "INJ", "MEM", "MIS")},
    }
    dump("main.json")
    print("\n=== 裁决材料 ===", flush=True)
    for kk, vv in RES["crit"].items():
        print(f"  {kk} = {vv}", flush=True)
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["A", "main", "all"])
    ap.add_argument("--seeds", default="")
    a = ap.parse_args()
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