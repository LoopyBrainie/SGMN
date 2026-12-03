#!/opt/pytorch/bin/python
"""`P136-0E` —— 把 `η‖k‖₂² < 2` 用**规范化**买到：稳定性可换，**精度**可换吗？

派生自 `dir136/probes/probe136d_linear.py`（同装置、同 `D90`/`R`、同 `build_batches`），
**只改**规范化的自变量层与「训练后损失」这一测量层。逻辑见
`revolve/P136-0E-PREREG.md`（**已冻结**，`git ffd8df6`，早于本文件任何一次运行）。

五臂（`λ=0.05`、`α=1.0`、**均不夹 `k`**）：
    FROZEN   不写（对照；只用于 A136E-1 的度量对象对账，**不是判据臂**）
    BASE     无规范化（接续 `P136-0D`，应当复现其失效）
    NRM_ETA  ① `η' = min(η, c/‖k‖²)`，`c = 1.5`（冻结常数）
    NRM_RMS  ② `k ← k·sqrt(5)/rms(k)`（回到 `pk_scale` 的设计意图）
    NRM_STD  ③ `k ← (k − mean(k))/std(k)`（写前批内标准化）

用法：
    /opt/pytorch/bin/python dir136/probes/probe136e_norm.py --stage-a
    /opt/pytorch/bin/python dir136/probes/probe136e_norm.py
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "dir90"))
sys.path.insert(0, str(ROOT / "dir135"))
sys.path.insert(0, str(ROOT))

import R1_task135 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402
import sgmn_module                                            # noqa: E402

OUT = ROOT / "dir136" / "out"
SEED = 20261028
RHO = 0.2966

# ---------------------------------------------------------------- 冻结常数（§2.1）
C_ETA = 1.5              # ① 的冻结常数
RMS_TARGET = math.sqrt(5.0)   # ② 的目标：rms(k) = sqrt(5)（= sgmn_module.py:134 的意图）
Y2_ANCHOR, Y2_SLACK = 0.4404, 0.02      # Y-2 阈值 = 0.4604
Y2_THRESH = Y2_ANCHOR + Y2_SLACK
STEPS_REQ = 600          # Y-1
A1_BEFORE, A1_TOL_BEFORE = 3.0873, 1e-3
A1_AFTER, A1_TOL_AFTER = 0.4404, 1e-2
ARM_ISO_TOL = 1e-12      # A136E-4
EFF_TOL = 1e-6           # A136E-3

_ORIG_WRITE = sgmn_module.LayerMem.write
LOG = []
ARM = {"name": None, "norm": None, "lam": 0.05, "eta": 3e-5}


# ---------------------------------------------------------------- 写探针
def _write_probe(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` 同序；三处改动：

    ① 在 `k` 算出处按 `ARM["norm"]` 做**规范化**（不夹 `k`）；
    ② 更新用**重绑**而非 `copy_`（`copy_` 触发 autograd version 错，见 `P136-0A` §2 锁 4）；
    ③ 记录 `k_sq_pre`（规范化**前**，供 A136E-4 臂间同一性）与 `rms_in/rms_out/eta_eff`。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
            else (lambda z: z.mean(dim=0)))
    k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)

    # ---- 规范化前的见证量（A136E-4 用 k_sq_pre）
    k_sq_pre = float((k ** 2).sum())
    rms_in = math.sqrt(k_sq_pre / max(k.numel(), 1))

    # ---- ① 规范化
    norm = ARM["norm"]
    eta_eff = float(self.eta)
    if norm == "eta":
        # 逐写归一学习率：η'‖k‖² ≤ c
        if k_sq_pre > 0 and math.isfinite(k_sq_pre):
            eta_eff = min(float(self.eta), C_ETA / k_sq_pre)
    elif norm == "rms":
        if rms_in > 0 and math.isfinite(rms_in):
            k = k * (RMS_TARGET / rms_in)
    elif norm == "std":
        mu = k.mean()
        sd = k.std(unbiased=False)
        if float(sd) > 0 and math.isfinite(float(sd)):
            k = (k - mu) / sd
    elif norm is not None:
        raise ValueError("unknown norm %r" % (norm,))

    k_sq = float((k ** 2).sum())
    rms_out = math.sqrt(k_sq / max(k.numel(), 1))

    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    # ★ S90（补充读数，非判据）：‖Wk − v‖/‖v‖，用**更新前**的 W
    try:
        Wk = W.detach() @ k.detach()
        nv = float(v.detach().norm())
        s90 = float((Wk - v.detach()).norm()) / nv if nv > 0 else None
    except Exception:                       # noqa: BLE001
        s90 = None

    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)

    self.write_calls += 1
    self.last_k_sq = k_sq
    Wd = W.detach()
    w_fro = float(Wd.norm())
    LOG.append({"arm": ARM["name"], "norm": norm, "step": self.steps,
                "layer": getattr(self, "_li", -1),
                "lam": float(self.lam), "alpha": float(self.alpha),
                "eta": float(self.eta), "eta_eff": eta_eff,
                "k_sq_pre": k_sq_pre, "k_sq": k_sq,
                "rms_in": rms_in, "rms_out": rms_out,
                "s90": s90, "W_fro": w_fro,
                "G_max": float(G.abs().max()),
                "finite": bool(torch.isfinite(k).all() and torch.isfinite(v).all()
                               and torch.isfinite(G).all() and torch.isfinite(Wd).all())})

    with torch.no_grad():
        if self.use_factorized:
            self.U.copy_(self.U - eta_eff * (G @ self.V))
            self.V.copy_(self.V - eta_eff * (G.T @ self.U))
        else:
            # ★ 用 eta_eff（① 的自变量就落在这里）
            self.Wfull = (self.Wfull - eta_eff * G).detach().requires_grad_(True)
    self.steps += 1


# ---------------------------------------------------------------- 装置
def build():
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    return tok, model, facts, chunks, owner, order[:D90.N_TRAIN_KEYS]


def gamma_star(model, facts, chunks, cache):
    key = (RHO, SEED)
    if key not in cache:
        R.RHO = float(RHO)
        cache[key], _ = R.solve_gamma_star(model, facts, chunks, SEED)
    return cache[key]


def build_batches(tok, facts, train_keys, rng):
    batches = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + x, add_special_tokens=False)["input_ids"][0] for x in cands]
        batches.append((f["prompt_ids"], ids, cands.index(f["val"])))
    return batches


def eval_losses(model, batches, tgt_shift=0):
    """16 批的逐题 NLL。`tgt_shift=0` 用真值下标；`=1` 用**错值**下标（成对差用）。

    ★ `tgt_shift` 只换 CE 的目标下标，**候选集合与 prompt 完全不变** ⇒ 成对差可比。
    """
    out = []
    with torch.no_grad():
        for prompt_ids, ids, tgt in batches:
            P = len(prompt_ids)
            seq = torch.tensor([prompt_ids + [c] for c in ids],
                               dtype=torch.long, device=D90.DEV)
            lg = model(input_ids=seq).logits.float()
            idx = torch.arange(len(ids), device=D90.DEV)
            pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
            t = (tgt + tgt_shift) % len(ids)
            out.append(float(F.cross_entropy(pick, torch.tensor([t], device=D90.DEV))))
    return out


def snapshot_w(st):
    """全状态快照（承 `P136-0D`：只还原 `Wfull` 会让 NaN 梯度污染 `Wq/Wo/gamma`）。"""
    snap = {}
    for li, m in st.mems.items():
        snap[li] = {
            "Wfull": (m.Wfull.detach().clone() if m.Wfull is not None else None),
            "U": (m.U.detach().clone() if m.U is not None else None),
            "V": (m.V.detach().clone() if m.V is not None else None),
            "Wq": m.Wq.detach().clone(), "Wo": m.Wo.detach().clone(),
            "gamma": m.gamma.detach().clone(),
            "prev_hs": (m.prev_hs.detach().clone() if m.prev_hs is not None else None),
        }
    return snap


def restore_w(st, snap):
    for li, m in st.mems.items():
        s = snap[li]
        with torch.no_grad():
            if s["Wfull"] is not None:
                m.Wfull = s["Wfull"].clone().detach().requires_grad_(True)
            if s["U"] is not None:
                m.U = s["U"].clone().detach().requires_grad_(True)
            if s["V"] is not None:
                m.V = s["V"].clone().detach().requires_grad_(True)
            m.Wq = s["Wq"].clone().detach().requires_grad_(True)
            m.Wo = s["Wo"].clone().detach().requires_grad_(True)
            m.gamma = s["gamma"].clone().detach().requires_grad_(True)
        m.prev_hs = (s["prev_hs"].clone() if s["prev_hs"] is not None else None)
        m.steps = 0
        m.write_calls = 0
        m.read_calls = 0
        m.last_k_sq = None
        m.injection = None


def w_move(st, snap):
    mx = 0.0
    for li, m in st.mems.items():
        W = D90.W_of(m)
        base = snap[li]["Wfull"]
        d = float((W - base).norm())
        n = max(float(base.norm()), 1e-30)
        if not math.isfinite(d):
            return float("inf")
        mx = max(mx, d / n)
    return mx


def md5_params(st):
    import hashlib
    out = {}
    for li, m in st.mems.items():
        h = hashlib.md5()
        for t in (m.Wq, m.Wo, m.gamma):
            h.update(t.detach().cpu().numpy().tobytes())
        out[li] = h.hexdigest()
    return out


def md5_w(st):
    import hashlib
    h = hashlib.md5()
    for li in sorted(st.mems):
        h.update(D90.W_of(st.mems[li]).detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- 单臂
def run_arm(name, model, st, snap, batches, norm=None, lam=0.05, eta=D90.ETA_WRITE,
            do_loss=False, no_probe=False, s90_fn=None):
    """跑一臂。★ `no_probe=True` ⇒ `FROZEN`（不写）。"""
    t0 = time.time()
    n_before = len(LOG)
    ARM.update({"name": name, "norm": norm, "lam": float(lam), "eta": float(eta)})
    D90.ETA_WRITE = float(eta)
    for m in st.mems.values():
        m.lam = float(lam)
        m.eta = float(eta)
        m.no_write = False
    restore_w(st, snap)

    md5_p_before, md5_w_before = md5_params(st), md5_w(st)

    mean_before = None
    if do_loss:
        for m in st.mems.values():
            m.no_write = True
        mean_before = sum(eval_losses(model, batches)) / len(batches)
        for m in st.mems.values():
            m.no_write = False
        restore_w(st, snap)      # ★ 撤销测损失期间 prev_hs 的漂移（承 A136E-4 的教训）

    if not no_probe:
        sgmn_module.LayerMem.write = _write_probe
    try:
        losses, viol, diverged = _train(model, st, batches)
    except Exception as e:                     # noqa: BLE001 —— 只记录，不吞依据
        losses, viol, diverged = [], -1, True
        print("    ! 异常 %s: %s" % (name, e), flush=True)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE

    moved = w_move(st, snap)
    md5_p_after, md5_w_after = md5_params(st), md5_w(st)

    # ---- 训练后读数（★ probe 已卸下 ⇒ no_write=True 真的不写）
    mean_after = None
    delta_content = None
    try:
        for m in st.mems.values():
            m.no_write = True
        l_true = eval_losses(model, batches, tgt_shift=0)
        l_wrong = eval_losses(model, batches, tgt_shift=1)
        mean_after = sum(l_true) / len(l_true)
        delta_content = (sum(l_wrong) - sum(l_true)) / len(l_true)
    finally:
        for m in st.mems.values():
            m.no_write = False

    # ★ S90（补充读数，归档口径 storage_diag）：训练后的可寻址性
    s90_post = s90_fn() if s90_fn is not None else None

    recs = LOG[n_before:]
    eta_effs = sorted(r["eta_eff"] for r in recs) if recs else []
    rmss = sorted(r["rms_out"] for r in recs) if recs else []
    s90s = sorted(r["s90"] for r in recs if r["s90"] is not None) if recs else []
    return {
        "arm": name, "norm": norm, "eta": float(eta), "lam": float(lam),
        # ★ w_move_raw 供守卫按冻结文字（w_move > 0）求值；w_move 仅供 JSON 合法性
        "w_move_raw": moved,
        "no_probe": bool(no_probe),
        "n_records": len(recs),
        "steps": len(recs) // max(len(st.mems), 1),
        "all_finite": all(r["finite"] for r in recs) if recs else None,
        "diverged": bool(diverged), "violations": viol,
        "w_move": moved if math.isfinite(moved) else None,
        "mean_before": mean_before, "mean_after": mean_after,
        "mean_last10": (sum(losses[-10:]) / len(losses[-10:])) if losses else None,
        "delta_content": delta_content,
        "eta_eff_med": eta_effs[len(eta_effs) // 2] if eta_effs else None,
        "eta_eff_min": eta_effs[0] if eta_effs else None,
        "rms_out_med": rmss[len(rmss) // 2] if rmss else None,
        "rms_in_med": (sorted(r["rms_in"] for r in recs)[len(recs) // 2] if recs else None),
        "k_sq_pre_med": (sorted(r["k_sq_pre"] for r in recs)[len(recs) // 2]
                         if recs else None),
        "k_sq_pre_first": recs[0]["k_sq_pre"] if recs else None,
        "s90_first10": (sum(s90s[:10]) / len(s90s[:10])) if len(s90s) >= 10 else None,
        "s90_last10": (sum(s90s[-10:]) / len(s90s[-10:])) if len(s90s) >= 10 else None,
        "s90_post_storage": s90_post,     # ★ 归档口径（P136-0C 的 0.1999 就是这个量）
        "md5_params_changed": md5_p_before != md5_p_after,
        "md5_w_changed": md5_w_before != md5_w_after,
        "n_clamped": 0,          # ★ 本卡不夹（A136E-5 断言的就是这个）
        "sec": round(time.time() - t0, 1),
    }


def _train(model, st, batches):
    """`D90.train_read_task` 的等价体，但吃**预先固定**的批次（使各臂数据逐位一致）。

    ★ 与 `D90.train_read_task` 的差别**仅**为批次来源；优化器/步数/损失与之一致
    （`read_params`、`READ_LR`、`READ_STEPS`、逐行取本行候选 logit）。
    """
    for m in st.mems.values():
        m.no_write = True
    opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
    losses, violations, diverged = [], 0, False
    for step in range(D90.READ_STEPS):
        prompt_ids, ids, tgt = batches[step % len(batches)]
        P = len(prompt_ids)
        seq = torch.tensor([prompt_ids + [c] for c in ids],
                           dtype=torch.long, device=D90.DEV)
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick_logits = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        assert pick_logits.shape == (1, len(ids)), pick_logits.shape
        loss = F.cross_entropy(pick_logits, torch.tensor([tgt], device=D90.DEV))
        loss.backward()
        if step % 50 == 0:
            # ★ 原文**不 break**（每个非零梯度写参数各计一次）；我先前多写了个 break，
            #   会把 violations 从「每检查点最多 3×层数」压成「最多 1」⇒ 语义被改
            for p in D90.write_params(st):
                if p.grad is not None and float(p.grad.abs().max()) != 0.0:
                    violations += 1
        # ★ 必须与 D90.train_read_task 逐字一致：CLIP 后 step
        torch.nn.utils.clip_grad_norm_([p for p in D90.read_params(st) if p.grad is not None],
                                       D90.CLIP)
        opt.step()
        losses.append(float(loss))
        # ★ 发散判定与原文一致：看 **W** 是否非有限（不是看 loss）
        if not all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values()):
            diverged = True
            break
    for m in st.mems.values():
        m.no_write = False
    return losses, violations, diverged


# ---------------------------------------------------------------- 判据
def y1(r):
    return bool(r["all_finite"] is True and r["steps"] == STEPS_REQ)


def y2(r):
    return bool(r["mean_after"] is not None and r["mean_after"] <= Y2_THRESH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--out", default=str(OUT / "p136e_norm.json"))
    a = ap.parse_args()

    tok, model, facts, chunks, owner, train_keys = build()
    d_k = model.config.hidden_size
    g = gamma_star(model, facts, chunks, {})
    print("d_k=%d  γ*=%.8f  SEED=%d  ALPHA=%g  C_ETA=%g" %
          (d_k, g, SEED, D90.ALPHA, C_ETA), flush=True)
    print("  Y-2 阈值 = %.4f + %.2f = %.4f\n" % (Y2_ANCHOR, Y2_SLACK, Y2_THRESH), flush=True)

    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    for _li, _m in st.mems.items():
        _m._li = _li

    out = {"d_k": d_k, "gamma_star": float(g), "rho": RHO, "seed": SEED,
           "alpha": D90.ALPHA, "c_eta": C_ETA, "rms_target": RMS_TARGET,
           "y2_thresh": Y2_THRESH, "steps_req": STEPS_REQ, "arms": {}, "crit": {}}

    t0 = time.time()
    D90.write_phase(model, st, chunks)
    snap = snapshot_w(st)
    print("  ✓ write_phase 完成（%.0fs）\n" % (time.time() - t0), flush=True)

    batches = build_batches(tok, facts, train_keys, random.Random(1000 + SEED % 100))
    # ★ S90 用装置自带的归档口径（storage_diag），不用探针内的逐写代理
    def s90_now():
        try:
            med, _ = D90.storage_diag(model, st, facts, owner, chunks)
            return float(med)
        except Exception as e:                 # noqa: BLE001 —— 补充读数失败不得影响判据
            print("    ! storage_diag 失败：%s" % e, flush=True)
            return None

    def go(name, **kw):
        r = run_arm(name, model, st, snap, batches, s90_fn=s90_now, **kw)
        out["arms"][name] = r
        print("  %-10s norm=%-5s 步=%-4s 有限=%-5s eta_eff=%-10s rms_in=%-9s "
              "rms_out=%-9s before=%-9s after=%-9s Δcont=%-9s %.0fs"
              % (name, kw.get("norm"), r["steps"], r["all_finite"],
                 ("%.4g" % r["eta_eff_med"]) if r["eta_eff_med"] else "-",
                 ("%.4g" % r["rms_in_med"]) if r["rms_in_med"] else "-",
                 ("%.4g" % r["rms_out_med"]) if r["rms_out_med"] else "-",
                 ("%.4f" % r["mean_before"]) if r["mean_before"] is not None else "-",
                 ("%.4f" % r["mean_after"]) if r["mean_after"] is not None else "-",
                 ("%+.4f" % r["delta_content"]) if r["delta_content"] is not None else "-",
                 r["sec"]), flush=True)
        return r

    # ★ FROZEN 必须**第一个**跑：它建立「度量对象对账」，后面所有臂的 after 都靠它
    frozen = go("FROZEN", do_loss=True, no_probe=True)
    base = go("BASE", do_loss=False)
    nrm = {}
    for nm, mode in (("NRM_ETA", "eta"), ("NRM_RMS", "rms"), ("NRM_STD", "std")):
        nrm[nm] = go(nm, norm=mode)

    # ---------------- Stage A
    print("\n===== Stage A =====", flush=True)
    A = {}
    A["A136E-1_frozen_anchor"] = (
        frozen["mean_before"] is not None and frozen["mean_after"] is not None
        and abs(frozen["mean_before"] - A1_BEFORE) <= A1_TOL_BEFORE
        and abs(frozen["mean_after"] - A1_AFTER) <= A1_TOL_AFTER)
    A["A136E-2_base_dies"] = bool(base["steps"] < STEPS_REQ or base["all_finite"] is False)
    # A136E-3：三臂的规范化**真的改了**输入
    def eff_ok(nm, r):
        if nm == "NRM_ETA":
            return (r["eta_eff_med"] is not None
                    and abs(r["eta_eff_med"] - base["eta_eff_med"] or 1.0) > 0
                    and r["eta_eff_med"] < base["eta"] * (1 - EFF_TOL))
        return (r["rms_out_med"] is not None and r["rms_in_med"]
                and r["rms_out_med"] < r["rms_in_med"] * (1 - EFF_TOL))
    A["A136E-3_norm_effective"] = all(eff_ok(nm, nrm[nm]) for nm in nrm)
    # A136E-4：每臂首条 `k_sq_pre` 与 BASE 逐位相同
    b0 = base["k_sq_pre_first"]
    iso = {nm: (nrm[nm]["k_sq_pre_first"] is not None and b0 is not None
                and abs(nrm[nm]["k_sq_pre_first"] - b0) <= ARM_ISO_TOL * max(abs(b0), 1e-30))
           for nm in nrm}
    A["A136E-4_arm_isolation"] = all(iso.values())
    A["A136E-5_no_clamp"] = all(r["n_clamped"] == 0
                                for r in [base] + [nrm[n] for n in nrm])
    A["A136E-6_read_trained"] = all(r["md5_params_changed"] for r in [base] + list(nrm.values()))
    # ★ 按冻结文字：「W 的 md5 必须改变（w_move > 0）」。用 **raw** 值求值 ——
    #   BASE 本来就该发散（w_move = inf），inf > 0 为真；把 inf 洗成 None 再比是**实现错**，
    #   不是卡片错（冻结文字写的就是 w_move > 0）。
    A["A136E-7_write_happened"] = all(
        r["md5_w_changed"] and (r.get("w_move_raw") or 0) > 0
        for r in [base] + list(nrm.values()))

    print("  %s A136E-1 FROZEN 度量对象对账：before=%.4f(锚 %.4f±%.0e) after=%.4f(锚 %.4f±%.0e)"
          % ("✓" if A["A136E-1_frozen_anchor"] else "✗",
             frozen["mean_before"] or float("nan"), A1_BEFORE, A1_TOL_BEFORE,
             frozen["mean_after"] or float("nan"), A1_AFTER, A1_TOL_AFTER), flush=True)
    print("  %s A136E-2 BASE 复现失效：步=%s（须 < %d）有限=%s"
          % ("✓" if A["A136E-2_base_dies"] else "✗", base["steps"], STEPS_REQ,
             base["all_finite"]), flush=True)
    print("  %s A136E-3 规范化确实生效：%s"
          % ("✓" if A["A136E-3_norm_effective"] else "✗",
             {nm: ("eta_eff=%.4g<eta" % nrm[nm]["eta_eff_med"]) if nm == "NRM_ETA"
              else ("rms %.4g→%.4g" % (nrm[nm]["rms_in_med"] or 0,
                                        nrm[nm]["rms_out_med"] or 0))
              for nm in nrm}), flush=True)
    print("  %s A136E-4 臂间同一性：首条 k_sq_pre == BASE 的 %.6g ⇒ %s"
          % ("✓" if A["A136E-4_arm_isolation"] else "✗", b0 or float("nan"),
             "全臂一致" if A["A136E-4_arm_isolation"]
             else "不一致：%s" % [k for k, v in iso.items() if not v]), flush=True)
    print("  %s A136E-5 全程不夹 k（n_clamped 全 0）" % ("✓" if A["A136E-5_no_clamp"] else "✗"),
          flush=True)
    print("  %s A136E-6 阶段②真的训练了读侧（Wq/Wo/gamma md5 全变）"
          % ("✓" if A["A136E-6_read_trained"] else "✗"), flush=True)
    print("  %s A136E-7 写真的发生了（W md5 变且 w_move>0）"
          % ("✓" if A["A136E-7_write_happened"] else "✗"), flush=True)

    out["stageA"] = A
    out["stageA_ok"] = all(A.values())

    # ---------------- 判据
    print("\n===== 判据 =====", flush=True)
    V = {}
    for nm in nrm:
        V["Y-1|" + nm] = y1(nrm[nm])
        V["Y-2|" + nm] = y2(nrm[nm])
    any_y1 = any(V["Y-1|" + nm] for nm in nrm)
    both = [nm for nm in nrm if V["Y-1|" + nm] and V["Y-2|" + nm]]
    V["Y-3"] = bool(both)

    for nm in nrm:
        r = nrm[nm]
        print("  %-8s Y-1 %s（步=%s 有限=%s）｜Y-2 %s（after=%s ≤ %.4f）"
              % (nm, "PASS" if V["Y-1|" + nm] else "FAIL", r["steps"], r["all_finite"],
                 "PASS" if V["Y-2|" + nm] else "FAIL",
                 ("%.4f" % r["mean_after"]) if r["mean_after"] is not None else "N/A",
                 Y2_THRESH), flush=True)
    print("  Y-3 至少一种同时满足：%s ⇒ %s"
          % ("PASS" if V["Y-3"] else "FAIL", both or "无"), flush=True)

    # ---- 判决分支（§2.2，按序）
    if not out["stageA_ok"]:
        code, why = "C136E-CENSORED", "Stage A 未全过 ⇒ 卡不可判（序 0）"
    elif not any_y1:
        code, why = "C136E-NOSTAB", "三臂无一满足 Y-1 ⇒ 规范化买不到稳定性（序 1）"
    elif both:
        code, why = "C136E-FIX-USABLE", "存在臂同时满足 Y-1∧Y-2 ⇒ 修法可用（序 2）"
    elif any_y1:
        code, why = "C136E-STAB-ONLY", "有臂满足 Y-1 但无臂 Y-1∧Y-2 ⇒ 稳定性可换、精度不可换（序 3）"
    else:
        code, why = "C136E-MID", "其余（序 4）"
    out["verdict"] = {"code": code, "why": why, "criteria": V,
                      "arms_both": both, "any_y1": any_y1}

    print("\n  ★★ 判决：%s —— %s" % (code, why), flush=True)

    # ---- §2.4 补充读数（非判据，判决不因它而改）
    print("\n  ★ 补充读数（非判据，不改判决）：", flush=True)
    for nm in ["FROZEN", "BASE"] + list(nrm):
        r = out["arms"][nm]
        print("    %-8s after=%-9s Δcontent=%-9s S90post(storage)=%-8s w_move=%-9s"
              % (nm,
                 ("%.4f" % r["mean_after"]) if r["mean_after"] is not None else "-",
                 ("%+.4f" % r["delta_content"]) if r["delta_content"] is not None else "-",
                 ("%.4f" % r["s90_post_storage"]) if r["s90_post_storage"] is not None else "-",
                 ("%.3g" % r["w_move"]) if r["w_move"] is not None else "-"), flush=True)
    print("    ★ 提醒（§2.3）：FROZEN 不写也到 %.4f ⇒ Y-2 只检「伤害」，不检「内容可用」。"
          % (frozen["mean_after"] or float("nan")), flush=True)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("\n  ✓ 读数 → %s" % a.out, flush=True)
    return 0 if out["stageA_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())