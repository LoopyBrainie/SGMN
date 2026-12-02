#!/usr/bin/env python3
"""DIR-132 · R1 —— 前向任务收益的瓶颈是**优化（`E2′`）**还是**写入侧（`E4`）**？

★ 逐字派生：**直接 import** `dir131/R1_task131.py`（它又 import `dir117`→`dir115`/`dir114`/`dir104`/`dir90`）。
  按模块名缓存 ⇒ 同一个 `D90`/`D104`/`P`/`P115`/`P117` 对象 ⇒ 装置位同（`S132-8` 的结构原因）。
  唯一陷阱：import 会把 `D90.OUT` 指到 `dir131/out`（再上一级是 `dir117/out`），故下方立刻重指回 `dir132/out`。

按卡片 `revolve/DIR-132/DIRECTION_rev132_v11.md`（**rev 1.1 生效**）§4.2 的允许改动，只有两处：
  ① 新增 `no_write` 两臂：臂 OFF = `DIR-131` 原样（`no_write=True` 全程）；
     臂 ON = `no_write=False` **仅训练期间**，**评测前必须重封 `True`**。
  ② 训练损失对**两臂都是 CE**（`dir114.train_both` 的损失，即 `CE-through-frozen-LM`）——
     **不**用 `DIR-131` 的方向目标（本卡不测目标，`E1` 已由 `D-162` 排除）。
测量层沿用 `dir131` 的 `normmatch`（主判）与 `raw`（接续守卫 `S132-3`）。

★★★ `rev 1.1` 的**可实施性硬条款**（实现时才可能发现，必须留在代码里）：
  `dir104.train_read_frozen` 的**第一件事**就是 `for m in st.mems.values(): m.no_write = True`
  （`dir104/R1_task104.py:113-114`），末尾再设 `False`（`:141-142`）；而
  `dir114.train_both` 只是它的薄封装。⇒ **若臂 ON 照 §10 字面调用 `train_both`，
  写入会被训练函数自己关掉，臂 ON 与臂 OFF 逐位相同，自变量被抹平，整轮空转。**
  ⇒ 臂 ON 改用 `train_ce_writable()`：`train_read_frozen` 的**逐行复制**，
  **唯一**差别 = **不强制 `no_write=True`**（保留入参给出的闸门状态），
  末尾**封回 `True`**（评测前必须已重封，见 `DEF-109-02`）。
  其余（`set_grad_gamma(False)`、Adam(`READ_LR`)、`make_batches`、`clip_grad_norm_(CLIP)`、
  `viol` 计数、发散检查）**一字不改**。
  ★ 这是**可实施性**修正，**不是**判据修正：`T*=24`、四分支、阈值表、`S132-1..10` 一律未动。

★ 计算全在 **CPU float64**（线性代数只此一处）；cuda 只留给 LM 前向（用户硬规矩）。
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

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
# ★ 必须把 dir131 也放进 sys.path：`import R1_task131` 才能解析（它再把 dir90/104/114/115/117 加进来）。
#   写成 `_HERE`/`_ROOT` 而不加 dir131 会 `ModuleNotFoundError: No module named 'R1_task131'`。
for _p in (_ROOT, _ROOT / "dir131", _ROOT / "dir132"):
    sys.path.insert(0, str(_p))

import R1_task131 as P131          # noqa: E402  （它已把 dir90/104/114/115/117 放进 sys.path）

D90 = P131.D90
D104 = P131.D104
P = P131.P                        # = R1_task114（含 train_both / set_grad_gamma / params_nogamma）
P115 = P131.P115
P117 = P131.P117

OUT = _HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                      # ★ import 会把 OUT 指到 dir131/out，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.1 §4.4）
MULT = P131.MULT                                            # 9 点，与 D-147/D-148 逐点相同
GAMMA_TR = P131.GAMMA_TR                                    # 1e-3
SEEDS = P131.SEEDS                                          # 3 个，与 D-147/D-148 同一组
N_ITEM = P131.N_ITEM                                        # 48
PRIOR_N = P131.PRIOR_N                                      # 17（否证线）
DOSE = P131.DOSE                                            # 600
T_STAR = 24                                                 # 主判阈值（控假阳性规则；power132.py）
TH_ATTR = 34                                                # 归因错误线（oracle 有效区下沿）
JUDGE_MULT = 10000                                          # 主判点（oracle 首次 48/48 处）
E_STAR_ARCHIVED = 0.42511576414108276                       # 16 值嵌入范数均值（归档）
ALPHA_PAIR = 0.001                                          # 配对符号检验单侧水平（§4.5 冻结）
REL_TOL = P131.REL_TOL                                      # 1e-6：S132-5 的相对容差
REF117 = _ROOT / "dir117" / "out" / "stage_formal.json"      # S132-3 的装置接续基准
POWER132 = _HERE / "out" / "power132.json"                   # S132-12：k_min 规则与归档一致
ARMS = ("OFF", "ON")
MODES = ("raw", "normmatch")

E_STAR = None          # 运行时由 16 值嵌入现算；S132-5 核它与归档常数一致
RES = {"cells": {}, "stageA": [], "plan_n": 0}


# ---------------------------------------------------------------- 小工具
def rec(name, ok, detail, blocking=True):
    RES["stageA"].append({"name": name, "ok": bool(ok),
                          "detail": detail, "blocking": bool(blocking)})
    print(f"  {'✓' if ok else '✗✗'} {name}: {detail}", flush=True)
    return bool(ok)


def dump(o, n):
    (OUT / n).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str),
                         encoding="utf-8")


def ck(arm, seed):
    return f"{arm}|{seed}"


def _md5(t):
    return hashlib.sha256(np.ascontiguousarray(
        t.detach().float().cpu().numpy()).tobytes()).hexdigest()[:12]


def n48(a):
    """把 `acc∈[0,1]` 换成「项数/48」。★ `None` ⇒ **删失**（`acc_of` 返 `(None,None,False)`，
    即打分矩阵出现非有限值）。删失**必须被记录**，不得让程序倒下、也不得当成 0。"""
    return None if a is None else int(round(float(a) * N_ITEM))


def _fmt_acc(c, mode):
    """打印用：`raw`/`normmatch` 在 `MULT` 全网格上的项数，删失记 `X`。"""
    return "[" + ", ".join("X" if (x := n48(c["acc"].get(f"{mode}|{m:g}"))) is None
                             else str(x) for m in MULT) + "]"


def k_min(m):
    """最小的 k 使单侧精确符号检验 `P(Bin(m,0.5) >= k) <= ALPHA_PAIR`。
    ★ 必须**从 0 往上**找最小者；从上往下会永远返回 `k=m`（`power132.py` 踩过，`P132-P3`）。
    ★ 规则与 `power132.py` 逐字相同，并由 `S132-12` 对归档 `pair_kmin` 交叉核验。"""
    for k in range(0, m + 1):
        tail = sum(math.comb(m, j) for j in range(k, m + 1)) / (2.0 ** m)
        if tail <= ALPHA_PAIR:
            return k
    return None


# ---------------------------------------------------------------- 臂 ON 的 CE 训练器
def train_ce_writable(model, st, tok, facts, train_keys, rng, dose):
    """`dir104.train_read_frozen` 的派生版：**CE 损失不变**，但**开启写入**（`rev 1.2` / `决定三百三十五`）。

    ★ 为什么不能只「不强制 `no_write=True`」（`rev 1.1` 的写法）：实跑臂 ON 第一格即抛
      `RuntimeError: ... modified by an inplace operation: [896, 896] is at version 1`。
      机制：`fwd_hook` 先 `read()`（用 `Wfull` 建图）**再** `write()`，而 `write()` 里的
      `Wfull.copy_()` 把版本号 0→1 ⇒ `read` 的反向必失败。
      ★ 版本号是 `copy_` 推的、**不是** `G` 建图推的 ⇒ 把 `G` 包进 `no_grad` **治不好**。

    ★ 两趟前向（`rev 1.2` 路径 A）：
      ① **写趟**（`torch.no_grad()`）：`no_write=False`，前向一遍 ⇒ Hebbian 更新累积进 `W`。
         无图 ⇒ 无版本冲突。
      ② **读趟**（带图）：`no_write=True` 封住，前向一遍 ⇒ 读参数在**写后**的 `W` 上优化。
         写已被封住 ⇒ `W` 在该趟内不变 ⇒ 反向安全。

    ★ 明确拒绝 `.data` 赋值（不推版本号 ⇒ 错误消失，但反向静默用**写后**的 `W` = 错误梯度）。
    ★ 其余（`set_grad_gamma(False)`、Adam(`READ_LR`)、`make_batches`、`clip_grad_norm_(CLIP)`、
      `viol` 计数、发散检查）与 `train_read_frozen` 逐行相同；损失仍是同一支 CE。
    """
    import torch.nn.functional as F
    set_grad_gamma = D104.set_grad_gamma
    params_nogamma = D104.params_nogamma
    make_batches = D104.make_batches
    gammas = D104.gammas
    set_grad_gamma(st, False)
    opt = torch.optim.Adam(params_nogamma(st), lr=D90.READ_LR)
    batches = make_batches(tok, facts, train_keys, rng)
    losses, viol, diverged, gtrace = [], 0, False, []
    for step in range(int(dose)):
        prompt_ids, ids, tgt = batches[step % len(batches)]
        P_ = len(prompt_ids)
        seq = torch.tensor([prompt_ids + [c] for c in ids], dtype=torch.long, device=D90.DEV)

        # ---- ① 写趟（无图）：让 Hebbian 更新真的发生 ----
        for m in st.mems.values():
            m.no_write = False
        with torch.no_grad():
            model(input_ids=seq)

        # ---- ② 读趟（带图）：封住写入，在写后的 W 上算 CE 并更新读参数 ----
        for m in st.mems.values():
            m.no_write = True
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick = lg[idx, P_ - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        loss = F.cross_entropy(pick, torch.tensor([tgt], device=D90.DEV))
        loss.backward()
        if step % 50 == 0:
            for p in D90.write_params(st):
                if p.grad is not None and float(p.grad.abs().max()) != 0.0:
                    viol += 1
            gtrace.append(gammas(st))
        torch.nn.utils.clip_grad_norm_(
            [p for p in params_nogamma(st) if p.grad is not None], D90.CLIP)
        opt.step()
        losses.append(float(loss.detach()))
        if not all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values()):
            diverged = True
            break
    # ★ 封回 True：评测期不得写入（`rev 1.1` 硬条款）
    for m in st.mems.values():
        m.no_write = True
    set_grad_gamma(st, True)
    return losses, viol, diverged, gtrace


# ---------------------------------------------------------------- 单格
def run_cell(seed, arm, tok, model, facts, tr, ev, items_ev, En):
    t0 = time.time()
    # ★ 两臂的唯一差别在这里：`no_write` 的初始值（臂 OFF=True 全程 / 臂 ON=False 仅训练期）
    nw0 = (arm == "OFF")
    st = D90.make_stack(gamma=GAMMA_TR, no_write=nw0, seed=seed)
    try:
        gam_ref = [float(m.gamma.detach()) for m in st.mems.values()]
        li0 = sorted(st.mems)[0]
        wq0, wo0 = _md5(st.mems[li0].Wq), _md5(st.mems[li0].Wo)
        W0 = {li: D90.W_of(m).detach().clone() for li, m in st.mems.items()}
        wmd5_0 = {li: _md5(D90.W_of(m)) for li, m in st.mems.items()}
        wc0 = {li: m.write_calls for li, m in st.mems.items()}
        cap = {"pos": None, "m": []}
        seed_rng = random.Random(1000 + seed % 100)

        if arm == "OFF":
            # ★ 逐字复用 DIR-131 的 CE 路径（含它内部的 no_write 强制）
            losses, viol, diverged, _gt = P.train_both(model, st, tok, facts, tr, seed_rng, DOSE)
        else:
            losses, viol, diverged, _gt = train_ce_writable(
                model, st, tok, facts, tr, seed_rng, DOSE)

        gam_after = [float(m.gamma.detach()) for m in st.mems.values()]
        gamma_untouched = (gam_after == gam_ref)

        # ★ `DEF-109-02`：两臂评测前都必须重封 `no_write=True`（臂 ON 已在其训练器内封回）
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
            "gamma_untouched": bool(gamma_untouched),
            "gamma_after_train": gam_after, "gamma_ref": gam_ref,
            "n_finite": int(sum(1 for v in res["finite"].values() if v)),
            "n_points": len(res["finite"]),
            "violations": int(viol), "train_diverged": bool(diverged),
            "eval_writes": int(wc_eval1 - wc_eval0),
            # 写入侧读数（S132-1/2/11 的证据）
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
    print(f"\n=== Stage A：{RES['plan_n']} 格（2 臂 × 3 seed）× {len(MODES)} 模式 "
          + f"× {len(MULT)} 点 ===", flush=True)

    # ---- 静态守卫（不需要跑格子）
    # S132-5a：e* 是 16 值均值、与答案无关的**标量**，现算 == 归档
    ok &= rec("S132-5",
              abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED < 1e-6 and len(vals) == 16,
              f"e* 现算={e_star!r}（归档={E_STAR_ARCHIVED!r}，相对差="
              + f"{abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED:.3e}）；16 值个数={len(vals)}")

    # S132-8：评测集与 dir115/dir117 逐字相同（同一评测集、同一分母）
    mine = it["items_ev"]
    ref = D90.make_eval_items(tok, facts, it["ev"], random.Random(555))
    same = (len(ref) == len(mine) and all(
        r["prompt_ids"] == m["prompt_ids"]
        and [c[0] for c in r["cand"]] == [c[0] for c in m["cand"]]
        for r, m in zip(ref, mine)))
    ok &= rec("S132-8", len(mine) == N_ITEM and same,
              f"留出 item 数={len(mine)}（须 {N_ITEM}），与 D90.make_eval_items 逐项一致={same}")

    # S132-9：混杂留痕 —— 跨题同值对数 == 0（本评测集身份↔值双射）
    key_of = [it_["key_idx"] for it_ in mine]
    val_of = [it_["cand"][int(tgt_i)][0][0] for it_, tgt_i in
              zip(mine, D104.targets_of(mine))]
    n_same_pairs = 0
    for i in range(len(mine)):
        for j in range(i + 1, len(mine)):
            if key_of[i] != key_of[j] and val_of[i] == val_of[j]:
                n_same_pairs += 1
    RES["n_same_value_pairs_crossq"] = n_same_pairs
    ok &= rec("S132-9", n_same_pairs == 0,
              f"跨题同值对数={n_same_pairs}（须 0 ⇒ 身份↔值双射，本卡不能分离「值 vs 身份」）")

    # S132-12：k_min 规则与归档 power132.json 一致（阈值不依赖实现）
    ok12, d12 = False, "power132.json 缺失 ⇒ 无法交叉核验"
    if POWER132.exists():
        arc = json.loads(POWER132.read_text(encoding="utf-8")).get("pair_kmin", {})
        now = {str(m): k_min(m) for m in (10, 20, 30, 48, 60, 96, 144)}
        ok12 = all(arc.get(k) == v for k, v in now.items())
        d12 = f"k_min 现算={now}；归档={arc}；一致={ok12}"
    ok &= rec("S132-12", ok12, d12, blocking=POWER132.exists())

    # ---- 动态守卫（逐格）
    for arm in ARMS:
        for seed in SEEDS:
            k = ck(arm, seed)
            print(f"  跑 {k} …", flush=True)
            RES["cells"][k] = run_cell(seed, arm, tok, model, it["facts"], it["tr"],
                                       it["ev"], it["items_ev"], En)
            c = RES["cells"][k]
            print(f"    prior={c['prior_n']}  "
                  + f"raw={_fmt_acc(c, 'raw')}  nm={_fmt_acc(c, 'normmatch')}  "
                  + f"wcΔ={c['write_calls_train_delta']} Wrel={c['W_rel_drift_max']:.2e} "
                  + f"nfin={c['n_finite']}/{c['n_points']}  {c['sec']}s", flush=True)
            dump(RES, "stage_stageA.json")

    C = RES["cells"]

    # S132-1：臂 OFF 的 W 训练前后 md5 相同（no_write=True 生效）
    off = [C[ck("OFF", s)] for s in SEEDS]
    on = [C[ck("ON", s)] for s in SEEDS]
    ok &= rec("S132-1", all(v["W_bitwise_same"] for v in off),
              f"臂 OFF 逐 seed W 逐位不变={ {v['seed']: v['W_bitwise_same'] for v in off} }")

    # S132-11（rev 1.1 追加）：臂 ON 训练期写入真的发生 —— 是 S132-2 的前提
    ok &= rec("S132-11", all(v["write_calls_train_delta"] > 0 for v in on),
              f"臂 ON 训练期 write_calls 增量={[v['write_calls_train_delta'] for v in on]}"
              + f"（须逐 seed > 0）")

    # S132-2：臂 ON 的 W 训练前后不同，且相对漂移 > 0
    _wrel = [float(v["W_rel_drift_max"]) for v in on]
    ok &= rec("S132-2",
              all((not v["W_bitwise_same"]) and v["W_rel_drift_max"] > 0 for v in on),
              f"臂 ON Wrel_max={[f'{x:.3e}' for x in _wrel]}（须 > 0）· "
              + f"W 逐位不变={[v['W_bitwise_same'] for v in on]}（须全 False）")

    # S132-3：装置接续 —— 臂 OFF 的 raw@mult=1 逐 seed 复现 dir117 的 (13,15,11)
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
                      + f"{'；缺 ' + str(miss) if miss else ''}")
    ok &= rec("S132-3", ref_ok, ref_detail, blocking=REF117.exists())

    # S132-4：身份可解（16 类身份留一 ≥ 40/48）—— 专拦「类数用错」
    try:
        idr = _identity_loo(tok, model, it, En)
        ok &= rec("S132-4", idr["n_hit"] >= 40,
                  f"16 类身份留一（λ=1，末层）={idr['n_hit']}/{len(mine)}"
                  + f"（须 ≥ 40；结构核实测 48/48；机会=1/16）")
        RES["identity_loo"] = idr
    except Exception as e:                                    # noqa: BLE001
        ok &= rec("S132-4", False, f"身份留一**未计算**（{type(e).__name__}: {e}）⇒ 不得记 PASS")

    # S132-5b：normmatch 真改行为（实测相对差）
    nms = [(k, v.get("normmatch_rel_max"), v.get("normmatch_raw_min"),
            v.get("normmatch_raw_max")) for k, v in C.items()]
    rel_worst = max(x[1] for x in nms) if nms else float("inf")
    raw_far = all(x[3] is not None and x[3] != e_star for x in nms) and nms
    ok &= rec("S132-5b", bool(nms) and rel_worst < REL_TOL and bool(raw_far),
              f"||m_hat|| vs e* 的**实测**最大相对差={rel_worst:.3e}（须 < {REL_TOL:g}）；"
              + f"原始 ||m|| 上界={[x[3] for x in nms]}")

    # S132-6：臂 ON 训练损失下降（优化确实在优化该目标）
    dl = [(v["seed"], v["loss_first50"], v["loss_last50"]) for v in on]
    ok6 = bool(dl) and all(a is not None and b is not None and b < a for _, a, b in dl)
    _dl = [(s, None if a is None else round(a, 4), None if b is None else round(b, 4))
           for s, a, b in dl]
    ok &= rec("S132-6", ok6, f"臂 ON 损失：首50→末50 = {_dl}")

    # S132-7：评测期无写入、无违例、未发散、先验 == 归档
    # ★★ 口径修正（实跑发现）：**删失是测量结局，不是装置漂移**。
    #   首版要求「**所有**格 n_finite==n_points」，而臂 ON 在继承剂量下真的把读数变成删失
    #   （acc_of 返 (None,None,False) ⇔ 打分矩阵出现非有限值）⇒ 首版会把「写入导致发散」
    #   误判成「装置漂移不得给判决」，把发现变成阻塞。两者必须分开：
    #   · **阻断项**：两臂的 `eval_writes==0`、`violations==0`、先验 `== PRIOR_N`；
    #     以及**臂 OFF** 不得发散、且全 finite（OFF 是装置接续的那一侧）。
    #   · **非阻断、必须报告**：臂 ON 的有限性 —— 若不 finite，记 `censored_*` 并由判据记
    #     `C132-CENSORED`，**不得**记 PASS/FAIL。
    cens = {}
    for v in C.values():
        cens[ck(v["arm"], v["seed"])] = {
            "n_finite": v["n_finite"], "n_points": v["n_points"],
            "n_censored": v["n_points"] - v["n_finite"]}
    RES["censoring"] = cens
    ok &= rec("S132-7",
              all(v["eval_writes"] == 0 and v["violations"] == 0
                  and v["prior_n"] == PRIOR_N for v in C.values())
              and all(v["n_finite"] == v["n_points"] and not v["train_diverged"] for v in off),
              f"阻断项：eval_writes=0、violations=0、先验=={PRIOR_N}（两臂）；"
              + f"臂 OFF 全 finite 且未发散="
              + f"{all(v['n_finite'] == v['n_points'] and not v['train_diverged'] for v in off)}"
              + f"／**非阻断、仅报告**：臂 ON 删失数={[v['n_points'] - v['n_finite'] for v in on]}")
    if any(v["n_finite"] != v["n_points"] for v in on):
        print("  ★★ 臂 ON 出现**删失** ⇒ 这是测量结局（写入使打分矩阵非有限），"
              + "不是装置漂移；判据将记 C132-CENSORED，不得记 PASS/FAIL", flush=True)

    # S132-10：两臂 Wq/Wo 都被训练动了，且两臂互不相同
    s10 = True
    for seed in SEEDS:
        a, b = C[ck("OFF", seed)], C[ck("ON", seed)]
        for v in (a, b):
            if v["wq_md5"] == v["wq_md5_init"] or v["wo_md5"] == v["wo_md5_init"]:
                s10 = False
        if a["wq_md5"] == b["wq_md5"] or a["wo_md5"] == b["wo_md5"]:
            s10 = False
    ok &= rec("S132-10", s10,
              f"两臂 Wq/Wo md5 都与初始不同、且两臂互不相同 ⇒ 读参数被训练动、自变量真造成差异")

    dump(RES, "stage_stageA.json")
    bad = [x for x in RES["stageA"] if x["blocking"] and not x["ok"]]
    print(f"\n★ Stage A {'通过' if not bad else '失败'}；阻断失败 {len(bad)} 条", flush=True)
    return not bad


def _identity_loo(tok, model, it, En):
    """16 类身份留一（`λ=1`，末层）：`c` → `key_idx` 的闭式 ridge，全部 CPU float64。

    ★ 这是 `S132-4`，专拦「类数用错」这类缺陷（`P132-1` 的教训：48 类会必然掉到 3/48）。
    ★ 协议与 `dir132/probes/probe132_ident.py` 的 A2 **逐项相同**（否则守卫复现不了它的 48/48）：
      ① `c` = **基座模型** `hidden_states[li][0, -1, :]`（`li = sorted(st.mems)[-1]`），`no_grad()`；
      ② `.float().cpu()` 取回后 **`.double()`**；
      ③ **中心化** `Xc = X - X.mean(0)`（不中心化会掉很多，A2 的中心化与否是两回事）；
      ④ 对偶形式 ridge（`n=47 ≪ d=896`）。
    ★ 线性代数一律 CPU float64（用户硬规矩）；cuda 只出现在 LM 前向。"""
    items = it["items_ev"]
    st = D90.make_stack(gamma=GAMMA_TR, no_write=True, seed=int(SEEDS[0]))
    try:
        li = sorted(st.mems)[-1]
        C = []
        with torch.no_grad():
            for it_ in items:
                ids = torch.tensor([it_["prompt_ids"]], device=D90.DEV)
                hs = model(input_ids=ids, output_hidden_states=True).hidden_states[li][0, -1, :]
                C.append(hs.detach().float().cpu())
        X = torch.stack(C).double()                                # (n, d) CPU f64
        keys = sorted({it_["key_idx"] for it_ in items})
        kof = {k: i for i, k in enumerate(keys)}
        y = np.asarray([kof[it_["key_idx"]] for it_ in items], dtype=np.int64)
        Xc = (X - X.mean(0, keepdim=True)).numpy()                 # ★ 中心化
        n, d = Xc.shape
        Y = np.zeros((n, len(keys)), dtype=np.float64)
        Y[np.arange(n), y] = 1.0
        lam = 1.0
        hit = 0
        for i in range(n):
            m = np.ones(n, dtype=bool)
            m[i] = False
            Xt, Yt = Xc[m], Y[m]
            # 对偶形式（n−1 ≪ d）：G = Yᵀ(XXᵀ+λI)⁻¹X
            G = Yt.T @ np.linalg.solve(Xt @ Xt.T + lam * np.eye(n - 1), Xt)
            hit += int(int(np.argmax(G @ Xc[i])) == y[i])
        return {"n_hit": hit, "n": n, "n_class": len(keys), "lam": lam,
                "layer": li, "centered": True, "chance": 1.0 / len(keys)}
    finally:
        st.remove()


# ---------------------------------------------------------------- 判据
def _mean_at(arm, mode, mult):
    xs = [RES["cells"].get(ck(arm, s), {}).get("acc", {}).get(f"{mode}|{mult:g}")
          for s in SEEDS]
    if any(x is None for x in xs):
        return None, None
    return float(np.mean([x * N_ITEM for x in xs])), [n48(x) for x in xs]


def _paired(arm_a, arm_b, mode, mult):
    """逐 (item, seed) 配对的符号检验：`arm_a` vs `arm_b`。
    返回 (m, k, kmin, tail) —— m=discordant 数、k=`arm_a` 胜出的项数。"""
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
    # ★ 只判「格是否存在」。**不得**把 `prior_n is None` 也算缺格 ——
    #   `prior_n=None` 是**删失**的症状（`gamma=0` 的读数已非有限），
    #   那是测量结局，须由下面的 `C132-CENSORED` 分支处置，不是「格没跑」。
    short = [k for k in need if k not in C]
    out["n_cells"] = len(C)
    out["plan_n"] = RES.get("plan_n", 0)
    out["e_star"] = RES.get("e_star")
    out["thresholds"] = {"prior": PRIOR_N, "T_star": T_STAR, "attr": TH_ATTR,
                         "judge_mult": JUDGE_MULT, "n_item": N_ITEM,
                         "alpha_pair": ALPHA_PAIR}

    if short:
        out["code"] = "C132-INCOMPLETE"
        out["reason"] = f"缺格/读数不全：{short}"
        return out

    # ★★★ 判据**顺序**必须让「删失」先于「装置漂移」（实跑发现，`rev 1.2`）：
    #   `S132-6`（损失下降）与 `S132-7`（有限性）在臂 ON **发散**时必然红 —— 那正是
    #   **测量结局**，不是装置漂移。若先判漂移，就会把「写入导致发散」这个**发现**
    #   记成「装置坏了不得判」，把发现变成阻塞（首版就是这样误分类的）。
    #   正确的顺序：① 缺格 → ② **删失** → ③ 接续失败（不可判）→ ④ 其余阻断 → ⑤ 四分支。
    drift = [x for x in RES.get("stageA", []) if x.get("blocking") and not x.get("ok")]
    censored_on = []
    for v in C.values():
        if v["arm"] == "ON" and (v["n_finite"] != v["n_points"] or v["prior_n"] is None):
            censored_on.append(v["seed"])
    if censored_on:
        out["code"] = "C132-CENSORED"
        out["censored_on_seeds"] = sorted(censored_on)
        out["censoring"] = RES.get("censoring")
        out["write_diag"] = {
            ck(v["arm"], v["seed"]): {
                "write_calls_train_delta": v["write_calls_train_delta"],
                "W_rel_drift_max": v["W_rel_drift_max"],
                "train_diverged": v["train_diverged"],
                "n_finite": v["n_finite"], "n_points": v["n_points"],
                "loss_first50": v["loss_first50"], "loss_last50": v["loss_last50"],
                "n_steps": v["n_steps"]}
            for v in C.values() if v["arm"] == "ON"}
        out["reason"] = (
            "★★ **判据从未被计算**（删失，按纪律不得记 PASS/FAIL）：臂 ON 在继承的 "
            "`eta`/`dose=600` 下 `W` 溢出（Wrel_max="
            + str([c["W_rel_drift_max"] for c in C.values() if c["arm"] == "ON"])
            + "）⇒ 18/18 读数非有限（连 `gamma=0` 的先验读数也删失，因 `W` 已非有限）"
            + " ⇒ 无法在**继承剂量**下分离 `E2′` 与 `E4`。"
            + "★ 这不是「写入没作用」：`S132-11` 实测 write_calls 增量 > 0（写入真的发生了）；"
            + "而是**`eta` 从未为累积写入校准过**（历史轮次全程 `no_write=True`，`W` 永不变化）。"
            + "要测本问，`eta` 必须成为第二个自变量 ⇒ 那是另一张卡。")
        return out
    if drift:
        names = [x["name"] for x in drift]
        out["code"] = "C132-UNDECIDABLE" if "S132-3" in names else "C132-DEVICE-DRIFT"
        out["reason"] = "阻断守卫失败 ⇒ 不得给判决：" + "；".join(
            f"{x['name']}={x['detail'][:70]}" for x in drift)
        return out

    on_mean, on_per = _mean_at("ON", "normmatch", JUDGE_MULT)
    off_mean, off_per = _mean_at("OFF", "normmatch", JUDGE_MULT)
    out["judge_mult"] = JUDGE_MULT
    out["on_arm_mean_n48"] = None if on_mean is None else round(on_mean, 3)
    out["on_arm_per_seed"] = on_per
    out["off_arm_mean_n48"] = None if off_mean is None else round(off_mean, 3)
    out["off_arm_per_seed"] = off_per
    if on_mean is None or off_mean is None:
        out["code"] = "C132-CENSORED"
        out["reason"] = "主判点删失 ⇒ 判据不得计算"
        return out

    m, k, km, tail = _paired("ON", "OFF", "normmatch", JUDGE_MULT)
    out["pair"] = {"m_discordant": m, "k_on_wins": k, "k_min": km,
                   "one_sided_p": None if tail is None else float(f"{tail:.6e}"),
                   "significant": bool(km is not None and k >= km)}
    for arm_key in ARMS:
        out[f"shape_{arm_key}_normmatch"] = {
            f"{mm:g}": _mean_at(arm_key, "normmatch", mm)[0] for mm in MULT}
        out[f"shape_{arm_key}_raw"] = {
            f"{mm:g}": _mean_at(arm_key, "raw", mm)[0] for mm in MULT}

    sig = out["pair"]["significant"]

    # ---- 序 1：归因错误（最严重）
    if off_mean >= TH_ATTR:
        out["code"] = "C132-ATTR"
        out["reason"] = (f"关写入对照臂在**等幅值**下也达 {off_mean:.1f}/48 ≥ {TH_ATTR} ⇒ "
                         + f"写入不是必要条件，H132 不成立 ⇒ 派生 DEF")
        return out
    # ---- 序 2：否证
    if on_mean <= PRIOR_N and not sig:
        out["code"] = "C132-FALSIFY"
        out["reason"] = (f"开写入臂均值 {on_mean:.1f}/48 ≤ 先验 {PRIOR_N} 且配对检验不显著"
                         + f"（m={m}, k={k}, k_min={km}）⇒ 写入救不回 ⇒ E4 排除、E2′ 唯一")
        return out
    # ---- 序 3：证实
    if on_mean >= T_STAR and sig and off_mean <= PRIOR_N:
        out["code"] = "C132-CONFIRM"
        out["success"] = True
        out["reason"] = (f"开写入臂 {on_mean:.1f}/48 ≥ T*={T_STAR} 且配对显著"
                         + f"（m={m}, k={k} ≥ k_min={km}），关写入臂 {off_mean:.1f}/48 ≤ "
                         + f"先验 {PRIOR_N} ⇒ 瓶颈是**写入侧**（H132 证实）")
        return out
    # ---- 序 4：中间带
    out["code"] = "C132-MID"
    out["reason"] = (f"开写入臂 {on_mean:.1f}/48、关写入臂 {off_mean:.1f}/48、配对"
                     + f"（m={m}, k={k}, k_min={km}, 显著={sig}）落在判定带外 "
                     + f"(T*={T_STAR}, 先验={PRIOR_N}, 归因线={TH_ATTR}) ⇒ 不可判定")
    return out


# ---------------------------------------------------------------- main
TOK, MODEL = None, None


def main():
    global TOK, MODEL, E_STAR
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A", choices=("A", "smoke", "formal", "verdict"))
    a = ap.parse_args()

    if a.stage == "verdict":
        # ★★ 必须先从盘上**装载**读数，否则 `RES["cells"]` 是空的 ⇒ 判据会记
        #    `C132-INCOMPLETE`（"缺格"），把「已算出的读数」说成「从未计算」。
        #    这与 `formal` 分支的装载逻辑必须一致（同一份 artifacts，不重跑）。
        src = None
        for nm in ("stage_stageA.json", "stage_formal.json"):
            if (OUT / nm).exists():
                src = OUT / nm
                break
        if src is None:
            print("★★ 找不到 stage_stageA.json / stage_formal.json ⇒ 判据无读数可判"
                  "（不可判定 ≠ 通过）", flush=True)
            return 2
        prev = json.loads(src.read_text(encoding="utf-8"))
        for k, v in prev.get("cells", {}).items():
            RES["cells"][k] = v
        RES["stageA"] = prev.get("stageA", [])
        RES["plan_n"] = prev.get("plan_n", 0)
        RES["coverage"] = prev.get("coverage", {})
        RES["e_star"] = prev.get("e_star")
        RES["censoring"] = prev.get("censoring", {})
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
            print(f"  smoke {arm}: prior={c['prior_n']}  "
                  + f"wcΔ={c['write_calls_train_delta']}  Wrel={c['W_rel_drift_max']:.2e}  "
                  + f"nfin={c['n_finite']}/{c['n_points']}  "
                  + f"loss {c['loss_first50']:.4f}→{c['loss_last50']:.4f}", flush=True)
        dump({"smoke": sm}, "stage_smoke.json")
        tot = sum(v["sec"] for v in sm.values())
        print(f"\n★ smoke：{tot:.1f}s/2 格 ⇒ 6 格 ≈ {tot * 3 / 60:.1f} min", flush=True)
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