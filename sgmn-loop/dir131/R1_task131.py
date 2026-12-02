#!/usr/bin/env python3
"""DIR-131 · R1 —— 「学不到正确的方向」是训练目标的性质，还是参数化/通道的性质？

★ 逐字派生：**直接 import** `dir117/R1_task117.py`（它又 import `dir115`/`dir114`/`dir104`/`dir90`）。
  按模块名缓存 ⇒ 同一个 `D90`/`D104` 对象 ⇒ 装置位同。抄写会漂移，引用不会。
  唯一陷阱：import 会把 `D90.OUT` 指到 `dir117/out`，故下方立刻重指回 `dir131/out`。

按卡片 `revolve/DIR-131/DIRECTION_rev131_v11.md`（**rev 1.1 生效**）§4 的允许改动，只有两处：
  ① 臂 B 的训练损失：`CE(cos(m_t, e_v1..e_v16); 该事实的值索引)`，`m`/`e` 先 L2 归一
  ② 新增测量模式 `normmatch`：注入改成 `gamma*mult*m_hat`，`m_hat = m*(e*/||m||)`
其余装置一字未改（`set_gamma`/`read_gamma`/`acc_of`/`score_matrix`/重封 `no_write`/`W` 不变量）。

★ 臂 B 的损失处在实现时留了两个**卡片未冻结的自由度**，在此显式声明（并写入 decisions）：
  ① `m_t` 取**全部 3 个挂载层**（8/12/16）的读取输出，逐层算 16 路交叉熵后**取均值**
     —— 与臂 A「一个 CE 同时训练所有层」的容量对齐。
  ② 余弦**不加温度**（严格照卡片文字 `CE(cos(...))`）。若 `S131-7` 因此变红，
     那是「损失太平台以致优化不动」的真发现，须开 rev 1.2 加温度，**不得**在实现里偷偷加。

★ `rev 1.1` 的唯一实质修正：`S131-4` 的容差 `1e-12` → `1e-6`（相对）。
  理由：`m` 是 float32，机器 ε = 1.19e-7 ⇒ `1e-12` 对 float32 的量**数学上不可满足**。
  本脚本把**实测相对差**打印出来，使「1e-6 够不够紧」可事后复核。
"""

import argparse
import hashlib
import json
import pathlib
import random
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114",
           _ROOT / "dir115", _ROOT / "dir117"):
    sys.path.insert(0, str(_p))

import R1_task117 as P117          # noqa: E402

D90 = P117.D90
D104 = P117.D104
P = P117.P                         # = R1_task114
P115 = P117.P115

OUT = _HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                      # ★ import 会改指，立刻抢回

# ---------------------------------------------------------------- 冻结常量（卡片 rev 1.1 §4）
MULT = P117.MULT                                            # 9 点，与 D-147/D-148 逐点相同
GAMMA_TR = P117.GAMMA_TR                                    # 1e-3
SEEDS = P117.SEEDS                                          # 3 个，与 D-147/D-148 同一组
N_ITEM = P117.N_ITEM                                        # 48
PRIOR_N = P117.ACC0_N                                       # 17（否证线）
DOSE = 600
T_STAR = 24                                                 # 主判阈值（由 argmin 规则导出）
TH_ATTR = 34                                                # 归因错误线（oracle 有效区下沿）
JUDGE_MULT = 10000                                          # 主判点（oracle 首次 48/48 处）
E_STAR_ARCHIVED = 0.42511576414108276                       # 16 值嵌入范数均值（归档）
REL_TOL = 1e-6                                              # rev 1.1：S131-4 的相对容差
REF117 = _ROOT / "dir117" / "out" / "stage_formal.json"      # S131-3 的装置接续基准
ARMS = ("CE", "DIR")
MODES = ("raw", "normmatch")

E_STAR = None          # 运行时由 16 值嵌入现算；S131-4b 核它与归档常数一致
RES = {"cells": {}, "stageA": [], "plan_n": 0}


# ---------------------------------------------------------------- 小工具
def rec(name, ok, detail, blocking=True):
    RES.setdefault("stageA", []).append(
        {"name": name, "ok": bool(ok), "detail": str(detail), "blocking": bool(blocking)})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(ok)


def dump(o, n):
    (OUT / n).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")


def ck(arm, seed):
    return f"{arm}|{int(seed)}"


def _md5(t):
    return hashlib.md5(t.detach().cpu().numpy().tobytes()).hexdigest()


def n48(a):
    return None if a is None else int(round(a * N_ITEM))


# ---------------------------------------------------------------- 16 值嵌入（冻结）
def value_emb(model, tok, facts):
    """返回 (vals, ids, E, En)：16 个值串、其单 token id、嵌入行、L2 归一后的嵌入行。

    ★ `tie_word_embeddings=True` ⇒ 与 `lm_head` 行同一张量（归档 `premise116.tie` 三项全 True）。
    ★ `e*` 取**全部 16 行**的范数均值 ⇒ 与「某 item 的正确答案」无关（卡片 `S131-4b`）。"""
    vals = sorted({f["val"] for f in facts})
    ids = [tok(" " + v, add_special_tokens=False)["input_ids"][0] for v in vals]
    W = model.get_input_embeddings().weight
    E = W[torch.tensor(ids, device=W.device)].detach().float()
    En = E / E.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return vals, ids, E, En


# ---------------------------------------------------------------- 批构造（臂 B 用）
def make_batches_b(tok, facts, train_keys, rng):
    """**逐字复刻** `D104.make_batches`，只多带一个 `val_idx`（该事实的值在 16 值表里的下标）。

    ★ 必须逐字复刻：`rng.sample` 与 `rng.shuffle` 的**调用顺序与次数**必须一致，
      否则两臂看到的批不同 ⇒ 「只改了损失」这句话不成立。
    ★ `val_idx` 是**抽样之后**由 `f["val"]` 查表得到，不消耗 rng。"""
    idx_of = {v: i for i, v in enumerate(sorted({f["val"] for f in facts}))}
    out = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        out.append((f["prompt_ids"], ids, idx_of[f["val"]]))
    return out


# ---------------------------------------------------------------- read 层的两种模式
def _set_read(st, mode, cap, e_star, stats):
    """把 `mem.read` 换成包装版。`mode="raw"` 且无 `cap` ⇒ 还原成原始读取（**空转即还原**）。

    `normmatch`：`m_hat = m * (e*/||m||)`，逐 token（`dim=-1`）。
    ★ 逐 token 而非整张量：`e*` 是**单个 d_model 向量的范数**，与 `m_l(t)` 同形（卡片 §1.3 的配对口径）。
    ★ 同时统计 `||m_hat||` 与 `e*` 的**实测相对差**与原始范数区间 ⇒ `S131-4` 的证据。"""
    for _li, mem in st.mems.items():
        if not hasattr(mem, "_orig_read"):
            mem._orig_read = mem.read
        orig = mem._orig_read
        if mode == "raw" and cap is None and stats is None:
            mem.read = orig
            continue

        def mk(orig=orig, mem=mem):
            def read(hs_in, drop_sg=False):
                m = orig(hs_in, drop_sg)
                if stats is not None:
                    # ★ 两种模式都记原始范数：CE 臂的 ||m|| 决定卡片 §1.3 的 k_l 是否成立，
                    #   必须实测（DIR 臂因余弦损失对尺度无约束而暴涨是可预期的）
                    n0 = m.norm(dim=-1, keepdim=True)
                    stats["raw_min"] = min(stats["raw_min"], float(n0.min()))
                    stats["raw_max"] = max(stats["raw_max"], float(n0.max()))
                if mode == "normmatch":
                    n = m.norm(dim=-1, keepdim=True)
                    m = m * (float(e_star) / n.clamp_min(1e-12))
                    mem.injection = m
                    if stats is not None:
                        rel = (m.norm(dim=-1) - float(e_star)).abs() / float(e_star)
                        stats["rel_max"] = max(stats["rel_max"], float(rel.max()))
                if cap is not None and cap.get("pos") is not None:
                    cap["m"].append(m[:, cap["pos"], :])
                return m
            return read
        mem.read = mk()


# ---------------------------------------------------------------- 臂 B 的训练
def train_dir(model, st, tok, facts, tr, rng, En, cap):
    """臂 B：身份判别。**逐行镜像** `D104.train_read_frozen`，只把损失换掉。

    与原版逐项相同的东西：`no_write` 强制、`set_grad_gamma(False)`、Adam(lr=READ_LR)、
    批构造、`clip_grad_norm_(CLIP)`、写参数梯度违例计数、发散检查、结尾恢复 `no_write`/gamma 梯度。"""
    import torch.nn.functional as F
    prev = D90.READ_STEPS
    D90.READ_STEPS = int(DOSE)
    try:
        for m in st.mems.values():
            m.no_write = True
        D104.set_grad_gamma(st, False)
        opt = torch.optim.Adam(D104.params_nogamma(st), lr=D90.READ_LR)
        batches = make_batches_b(tok, facts, tr, rng)
        losses, viol, diverged = [], 0, False
        nB = len(batches)
        for step in range(D90.READ_STEPS):
            prompt_ids, ids, vidx = batches[step % nB]
            Pl = len(prompt_ids)
            seq = torch.tensor([prompt_ids + [c] for c in ids],
                               dtype=torch.long, device=D90.DEV)
            opt.zero_grad(set_to_none=True)
            cap["pos"] = Pl - 1
            cap["m"] = []
            model(input_ids=seq)
            if len(cap["m"]) != len(st.mems):
                raise RuntimeError(f"capture 层数不符: {len(cap['m'])} != {len(st.mems)}")
            tgtv = torch.full((len(ids),), int(vidx), dtype=torch.long, device=D90.DEV)
            tot = None
            for mm in cap["m"]:
                cos = F.normalize(mm.float(), dim=-1) @ En.T
                one = F.cross_entropy(cos, tgtv)
                tot = one if tot is None else tot + one
            loss = tot / len(cap["m"])
            loss.backward()
            if step % 50 == 0:
                for p in D90.write_params(st):
                    if p.grad is not None and float(p.grad.abs().max()) != 0.0:
                        viol += 1
            torch.nn.utils.clip_grad_norm_(
                [p for p in D104.params_nogamma(st) if p.grad is not None], D90.CLIP)
            opt.step()
            losses.append(float(loss.detach()))
            if not all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values()):
                diverged = True
                break
        for m in st.mems.values():
            m.no_write = False
        D104.set_grad_gamma(st, True)
        return losses, viol, diverged
    finally:
        D90.READ_STEPS = prev


# ---------------------------------------------------------------- 单格
def _run_cell_inner(seed, arm, tok, model, facts, tr, ev, items_ev, En):
    t0 = time.time()
    st = D90.make_stack(gamma=GAMMA_TR, no_write=True, seed=seed)
    try:
        # S131-2 的参考值：make_stack 之后立刻取，之后按**存储 dtype**逐位比较
        gam_ref = [float(m.gamma.detach()) for m in st.mems.values()]
        li0 = sorted(st.mems)[0]
        wq0, wo0 = _md5(st.mems[li0].Wq), _md5(st.mems[li0].Wo)
        W0 = {li: D90.W_of(m).detach().clone() for li, m in st.mems.items()}
        cap = {"pos": None, "m": []}
        losses, viol, diverged = [], 0, False
        seed_rng = random.Random(1000 + seed % 100)
        if arm == "CE":
            losses, viol, diverged, _gt = P.train_both(model, st, tok, facts, tr, seed_rng, DOSE)
        else:
            _set_read(st, "raw", cap, E_STAR, None)
            losses, viol, diverged = train_dir(model, st, tok, facts, tr, seed_rng, En, cap)
            _set_read(st, "raw", None, E_STAR, None)

        # S131-2：训练不动 gamma（此处 gamma 仍是 make_stack 设的 GAMMA_TR，逐位）
        gam_after = [float(m.gamma.detach()) for m in st.mems.values()]
        # ★ 必须与**开局值**逐位比，不能与 Python 的 1e-3 比：gamma 存在 float32 里，
        #   float(np.float32(1e-3)) = 0.0010000000474974513 != 1e-3 ⇒ 用 `== 0.0` 永远 False
        #   （这正是 rev 1.1 那类「float64 容差写给 float32 的量」的同一物种）
        gamma_untouched = (gam_after == gam_ref)

        # ★ DEF-109-02：训练末尾会把 no_write 还原 ⇒ 评测前必须重封
        for m in st.mems.values():
            m.no_write = True
        assert all(m.no_write for m in st.mems.values()), "评测前必须重封 no_write"
        wc0 = {li: m.write_calls for li, m in st.mems.items()}
        tgt = D104.targets_of(items_ev)

        res = {"seed": int(seed), "arm": arm, "acc": {}, "finite": {}, "ok": {}}

        # 先验（gamma = 0）
        P115.set_gamma(st, 0.0)
        g_prior = P115.read_gamma(st)
        a0, ok0, _f0 = P117.acc_of(model, st, items_ev, tgt)
        res["prior_n"] = int(sum(ok0)) if ok0 else None
        res["prior_acc"] = a0
        res["gamma_prior_all_zero"] = bool(all(abs(v) == 0.0 for v in g_prior.values()))

        # 两模式 × 9 点
        for mode in MODES:
            # ★ 两种模式都建 stats（raw 模式也要记 ||m|| 区间）
            stats = {"rel_max": 0.0, "raw_min": float("inf"), "raw_max": 0.0}
            _set_read(st, mode, None, E_STAR, stats)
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
        _set_read(st, "raw", None, E_STAR, None)

        W_same = all(torch.equal(W0[li], D90.W_of(m)) for li, m in st.mems.items())
        wc_after = {li: m.write_calls for li, m in st.mems.items()}
        res.update({
            "gamma_untouched": bool(gamma_untouched),
            "gamma_after_train": gam_after, "gamma_ref": gam_ref,
            "n_finite": int(sum(1 for v in res["finite"].values() if v)),
            "n_points": len(res["finite"]),
            "violations": int(viol), "train_diverged": bool(diverged),
            "eval_writes": int(sum(wc_after.values()) - sum(wc0.values())),
            "W_bitwise_same": bool(W_same),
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


def run_cell(seed, arm, tok, model, facts, tr, ev, items_ev, En):
    return _run_cell_inner(seed, arm, tok, model, facts, tr, ev, items_ev, En)


# ---------------------------------------------------------------- Stage A
def stage_a(tok, model):
    global E_STAR
    facts, parts, csf, IT = P117.ground(tok)
    it = IT["SPLIT"]
    RES["coverage"] = csf

    vals, vids, E, En = value_emb(model, tok, facts)
    e_star = float(E.norm(dim=-1).mean())
    E_STAR = e_star
    RES["e_star"] = e_star
    RES["n_val"] = len(vals)
    RES["val_ids"] = vids

    RES["plan_n"] = len(ARMS) * len(SEEDS)
    ok = True
    print(f"\n=== Stage A：{RES['plan_n']} 格（2 臂 × 3 seed）× {len(MODES)} 模式 × {len(MULT)} 点 ===",
          flush=True)

    # S131-4b：e* 是 16 值均值、与答案无关的**标量**
    ok &= rec("S131-4b",
              abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED < 1e-6 and len(vals) == 16,
              f"e* 现算={e_star!r}（归档={E_STAR_ARCHIVED!r}，相对差="
              + f"{abs(e_star - E_STAR_ARCHIVED) / E_STAR_ARCHIVED:.3e}）；16 值个数={len(vals)}")

    # S131-8：评测集与 dir115/dir117 逐字相同
    mine = it["items_ev"]
    ref = D90.make_eval_items(tok, facts, it["ev"], random.Random(555))
    same = (len(ref) == len(mine) and all(
        r["prompt_ids"] == m["prompt_ids"]
        and [c[0] for c in r["cand"]] == [c[0] for c in m["cand"]]
        for r, m in zip(ref, mine)))
    ok &= rec("S131-8", len(mine) == N_ITEM and same,
              f"留出 item 数={len(mine)}（须 {N_ITEM}），与 D90.make_eval_items 逐项一致={same}")

    for arm in ARMS:
        for seed in SEEDS:
            k = ck(arm, seed)
            print(f"  跑 {k} …", flush=True)
            RES["cells"][k] = run_cell(seed, arm, tok, model, it["facts"], it["tr"],
                                       it["ev"], it["items_ev"], En)
            c = RES["cells"][k]
            print(f"    prior={c['prior_n']}  raw={[n48(c['acc'][f'raw|{m:g}']) for m in MULT]}"
                  + f"  nm={[n48(c['acc'][f'normmatch|{m:g}']) for m in MULT]}"
                  + f"  {c['sec']}s", flush=True)
            dump(RES, "stage_stageA.json")

    C = RES["cells"]

    ok &= rec("S131-1", all(v["W_bitwise_same"] for v in C.values()),
              f"6 格训练前后 W 逐位相同={ {k: v['W_bitwise_same'] for k, v in C.items()} }")

    ok &= rec("S131-2", all(v["gamma_untouched"] for v in C.values()),
              f"训练后 gamma 仍逐位 == GAMMA_TR={GAMMA_TR} ⇒ 优化器未动它")

    # S131-3：装置接续（CE 臂 raw@mult=1 逐 seed 复现 dir117）
    ref_ok, ref_detail = False, "dir117 归档缺失 ⇒ 装置接续未验证"
    if REF117.exists():
        rf = json.loads(REF117.read_text(encoding="utf-8")).get("cells", {})
        pairs, miss = [], []
        for seed in SEEDS:
            rv = rf.get(f"SPLIT|600|{seed}", {}).get("acc_by_mult", {}).get("1")
            mv = C[ck("CE", seed)]["acc"]["raw|1"]
            if rv is None or mv is None:
                miss.append(seed)
            else:
                pairs.append((seed, n48(rv), n48(mv)))
        ref_ok = (not miss) and all(a == b for _, a, b in pairs)
        ref_detail = (f"CE 臂 raw@mult=1（dir117, 本卡）={pairs}"
                      + f"{'；缺 ' + str(miss) if miss else ''}")
    ok &= rec("S131-3", ref_ok, ref_detail, blocking=REF117.exists())

    # S131-4：normmatch 真改行为（实测相对差 + 原始范数与 e* 不同）
    nms = [(k, v.get("normmatch_rel_max"), v.get("normmatch_raw_min"),
            v.get("normmatch_raw_max"))
           for k, v in C.items() if v.get("normmatch_rel_max") is not None]
    rel_worst = max(x[1] for x in nms) if nms else float("inf")
    raw_far = all(x[3] is not None and x[3] != e_star for x in nms) and nms
    ok &= rec("S131-4", bool(nms) and rel_worst < REL_TOL and bool(raw_far),
              f"||m_hat|| vs e* 的**实测**最大相对差={rel_worst:.3e}（须 < {REL_TOL:g}）；"
              + f"原始 ||m|| 区间={[x[2] for x in nms][:3]}…{raw_far}")

    ok &= rec("S131-5",
              all(v["n_finite"] == v["n_points"] and v["eval_writes"] == 0
                  and v["violations"] == 0 and not v["train_diverged"] and v["prior_n"] == PRIOR_N
                  for v in C.values()),
              f"6 格：n_finite==n_points、eval_writes=0、violations=0、未发散、"
              + f"先验=={PRIOR_N}={all(v['prior_n'] == PRIOR_N for v in C.values())}")

    # S131-6：两臂都真的被训练动了，且两臂互不相同
    s6 = True
    for seed in SEEDS:
        a, b = C[ck("CE", seed)], C[ck("DIR", seed)]
        for v in (a, b):
            if v["wq_md5"] == v["wq_md5_init"] or v["wo_md5"] == v["wo_md5_init"]:
                s6 = False
        if a["wq_md5"] == b["wq_md5"] or a["wo_md5"] == b["wo_md5"]:
            s6 = False
    ok &= rec("S131-6", s6,
              f"两臂 Wq/Wo 的 md5 都与初始不同，且两臂互不相同 ⇒ 自变量真的造成了差异")

    # S131-7：臂 B 的损失确实在下降
    dl = [(k, v["loss_first50"], v["loss_last50"]) for k, v in C.items() if v["arm"] == "DIR"]
    ok7 = bool(dl) and all(a is not None and b is not None and b < a for _, a, b in dl)
    _dl = [(k, None if a is None else round(a, 4), None if b is None else round(b, 4))
           for k, a, b in dl]
    ok &= rec("S131-7", ok7, f"臂 B 损失：首50→末50 = {_dl}")

    dump(RES, "stage_stageA.json")
    bad = [x for x in RES["stageA"] if x["blocking"] and not x["ok"]]
    print(f"\n★ Stage A {'通过' if not bad else '失败'}；阻断失败 {len(bad)} 条", flush=True)
    return not bad


# ---------------------------------------------------------------- 判据
def _mean_at(arm, mode, mult):
    xs = [RES["cells"].get(ck(arm, s), {}).get("acc", {}).get(f"{mode}|{mult:g}") for s in SEEDS]
    if any(x is None for x in xs):
        return None, None
    return float(np.mean([x * N_ITEM for x in xs])), [n48(x) for x in xs]


def verdict():
    C = RES["cells"]
    out = {"code": None, "success": False}
    need = [ck(a, s) for a in ARMS for s in SEEDS]
    short = [k for k in need if k not in C or C[k].get("prior_n") is None]
    out["n_cells"] = len(C)
    out["plan_n"] = RES.get("plan_n", 0)
    out["e_star"] = RES.get("e_star")
    out["thresholds"] = {"prior": PRIOR_N, "T_star": T_STAR, "attr": TH_ATTR,
                         "judge_mult": JUDGE_MULT, "n_item": N_ITEM}

    if short:
        out["code"] = "C131-INCOMPLETE"
        out["reason"] = f"缺格/读数不全：{short}"
        return out

    drift = [x for x in RES.get("stageA", []) if x.get("blocking") and not x.get("ok")]
    if drift:
        names = [x["name"] for x in drift]
        out["code"] = "C131-UNDECIDABLE" if "S131-3" in names else "C131-DEVICE-DRIFT"
        out["reason"] = "阻断守卫失败 ⇒ 不得给判决：" + "；".join(
            f"{x['name']}={x['detail'][:70]}" for x in drift)
        return out

    b_mean, b_per = _mean_at("DIR", "normmatch", JUDGE_MULT)
    ce_mean, ce_per = _mean_at("CE", "normmatch", JUDGE_MULT)
    out["judge_mult"] = JUDGE_MULT
    out["dir_arm_mean_n48"] = None if b_mean is None else round(b_mean, 3)
    out["dir_arm_per_seed"] = b_per
    out["ce_arm_mean_n48"] = None if ce_mean is None else round(ce_mean, 3)
    out["ce_arm_per_seed"] = ce_per
    if b_mean is None or ce_mean is None:
        out["code"] = "C131-CENSORED"
        out["reason"] = "主判点删失 ⇒ 判据不得计算"
        return out

    for arm_name, arm_key in (("DIR", "DIR"), ("CE", "CE")):
        out[f"shape_{arm_name}_normmatch"] = {
            f"{m:g}": _mean_at(arm_key, "normmatch", m)[0] for m in MULT}
        out[f"shape_{arm_name}_raw"] = {
            f"{m:g}": _mean_at(arm_key, "raw", m)[0] for m in MULT}

    # ---- 序 1：归因错误（最严重）
    if ce_mean >= TH_ATTR:
        out["code"] = "C131-ATTR"
        out["success"] = False
        out["reason"] = (f"CE 臂在**等幅值**下也达 {ce_mean:.1f}/48 ≥ {TH_ATTR} ⇒ "
                         + f"D-148 的「方向不对」其实是**幅值伪影**；H131 不计，派生 DEF")
        return out
    # ---- 序 2：否证
    if b_mean <= PRIOR_N:
        out["code"] = "C131-FALSIFY"
        out["success"] = False
        out["reason"] = (f"方向目标臂均值 {b_mean:.1f}/48 ≤ 先验 {PRIOR_N} ⇒ 换了目标也学不出方向 "
                         + f"⇒ 瓶颈在参数化/优化，不在目标（H131 被否证）")
        return out
    # ---- 序 3：证实
    if b_mean >= T_STAR and ce_mean <= PRIOR_N:
        out["code"] = "C131-CONFIRM"
        out["success"] = True
        out["reason"] = (f"方向目标臂 {b_mean:.1f}/48 ≥ T*={T_STAR} 且 CE 臂 {ce_mean:.1f}/48 ≤ "
                         + f"先验 {PRIOR_N} ⇒ 瓶颈是**训练目标**（H131 证实）")
        return out
    # ---- 序 4：中间带
    out["code"] = "C131-MID"
    out["success"] = False
    out["reason"] = (f"方向目标臂 {b_mean:.1f}/48、CE 臂 {ce_mean:.1f}/48 落在判定带外 "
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
        crit = verdict()
        RES["crit"] = crit
        dump(RES, "stage_verdict.json")
        print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
        return 0

    TOK, MODEL = D90.model_and_tok()

    if a.stage == "A":
        ok = stage_a(TOK, MODEL)
        crit = verdict()
        RES["crit"] = crit
        dump(RES, "stage_verdict.json")
        print("\n=== 判据 ===\n" + json.dumps(crit, ensure_ascii=False, indent=1), flush=True)
        return 0 if ok else 1

    facts, parts, csf, IT = P117.ground(TOK)
    it = IT["SPLIT"]
    _vals, _vids, _E, En = value_emb(MODEL, TOK, it["facts"])
    E_STAR = float(_E.norm(dim=-1).mean())

    if a.stage == "smoke":
        sm = {}
        for arm in ARMS:
            c = run_cell(SEEDS[0], arm, TOK, MODEL, it["facts"], it["tr"], it["ev"],
                         it["items_ev"], En)
            sm[arm] = c
            print(f"  smoke {arm}: ||m|| 区间 raw=[{c['raw_raw_min']:.4f}, {c['raw_raw_max']:.4f}]"
                  + f"  nm=[{c['normmatch_raw_min']:.4f}, {c['normmatch_raw_max']:.4f}]", flush=True)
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