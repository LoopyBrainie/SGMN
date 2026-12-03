"""`P136-0D` 探针 —— `W` 更新算子的闭式稳定性条件 `η‖k‖₂² < 2`。

## 代数（`P136-0D-PREREG.md` §1）

    G = α·outer(Wk − v, k) + λ(W − W0) = α·W(kkᵀ) − α·v kᵀ + λ(W − W0)
    W ← W − ηG = W(I − η(α kkᵀ + λ I)) + η(α v kᵀ + λ W0)

`kkᵀ` 只有一个非零特征值 `‖k‖₂²` ⇒ 沿 `k` 方向放大 `1 − η(α‖k‖² + λ)`，正交补 `1 − ηλ`。
⇒ 假说：**发散 ⟺ `η·α·‖k‖₂² > 2`**。

## 装置效率（★ 关键）

`write_phase`（1797 次写）每臂重跑一次要多花 ~23s，8 臂就是 ~3 分钟纯开销。
故：**只跑一次 `write_phase`**，把各层 `Wfull` 快照下来，每臂开工前**还原**快照。
`prev_hs` 会在每次前向被覆盖，`pk_scale` 在构造期定死 ⇒ 还原 `Wfull` 即等价于回到同一初态。

用法：
    ... --stage-a        # 只跑 Stage A（BASE 一臂）
    ...                  # 全表（X-1..X-4）
    ... --eta 1e-6       # 单档 η 的全表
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

RHO = 0.2966
SEED = 20261028
ETA_LIST = (3e-5, 1e-6, 1e-7)
# k-夹梯（η=3e-5 下判 c* 位置）；None = 不夹
K_LADDER = (4.0, 9.0, 20.0, 39.0, None)
LAM_LADDER = (0.0, 0.05, 5.0)
MAX_STEPS = D90.READ_STEPS

# 判据阈值（冻结）
X1_MED_TOL = 0.30        # median|log10(g_obs/g_pred)| <= 0.30
X1_MIN_PAIRS = 20
X1_GMIN = 0.5            # 只取 |g_pred - 1| >= 0.5 的对
X2_STABLE_STEPS = 600
X2_DIE_STEPS = 40
X3_RATIO = 2.0
X4_WIN = 5               # 0 <= t_death - t_cross <= 5

# Stage A
A2_WIN = (8, 12)
A3_ANCHOR, A3_TOL = 3.0873, 1e-3

_ORIG_WRITE = sgmn_module.LayerMem.write
LOG = []
ARM = {"name": None, "c": None, "lam": None, "eta": None, "vfreeze": False, "v0": {}}


# ---------------------------------------------------------------- 记录器
def _write_probe(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` 同序，三处改动：

    ① 记录在 `prev_hs is None` 检查之后、`no_write` 判断**之前**（本卡不用 `no_write`，写一律开）；
    ② 在 `k` 算出处按 `ARM["c"]` **逐分量夹**（干预 / 对照）；
    ③ 更新用**重绑**而非 `copy_`（`copy_` 会触发 autograd version 错，见 `P136-0A` §2 锁 4）。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
            else (lambda z: z.mean(dim=0)))
    k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)

    k_max_raw = float(k.abs().max())
    # ② 干预：逐分量夹 k
    c = ARM["c"]
    n_clamped = 0
    if c is not None:
        n_clamped = int((k.abs() > c).sum())
        k = torch.clamp(k, -c, c)

    # v 冻结（对照）：每层第一次见到的 v 记住后用
    if ARM["vfreeze"]:
        key = id(self)
        if key not in ARM["v0"]:
            ARM["v0"][key] = v.detach().clone()
        v = ARM["v0"][key]

    W = self.W0 + (self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)

    self.write_calls += 1
    self.last_k_sq = float((k ** 2).sum())
    Wd = W.detach()
    # ★ 精确单步恒等式（无需跨步配对）：
    #   W_{t+1} k = W k (1 - eta(alpha||k||^2 + lam)) + eta*lam*W0 k
    #   ⇒ gain_pred 用**同一个 k** 比，避开「||W||_F 之比」这个错的操作化。
    g_extra = {}
    if not self.use_factorized:
        try:
            Wk_old = Wd @ k.detach()
            n_old = float(Wk_old.norm())
            # ★ 精确恒等式（四个项一项都不能少）：
            #   G k = alpha(Wk - v)||k||^2 + lam(W - W0)k
            #   => W_{t+1}k = Wk(1 - eta(alpha||k||^2 + lam))
            #               + eta*alpha*||k||^2 * v            <-- 曾漏掉这一项
            #               + eta*lam*W0 k
            ks = float((k.detach() ** 2).sum())
            pred = (Wk_old * (1.0 - self.eta * (self.alpha * ks + self.lam))
                    + self.eta * self.alpha * ks * v.detach()
                    + self.eta * self.lam * (self.W0 @ k.detach()))
            W_new = Wd - self.eta * G.detach()
            n_new = float((W_new @ k.detach()).norm())
            n_pred = float(pred.norm())
            if n_old > 0 and math.isfinite(n_old) and math.isfinite(n_new) \
                    and math.isfinite(n_pred):
                g_extra = {"gain_obs": n_new / n_old, "gain_pred": n_pred / n_old,
                           "gain_simple": abs(1.0 - self.eta * (self.alpha
                                             * float((k.detach() ** 2).sum()) + self.lam))}
        except Exception:      # noqa: BLE001 —— 补充读数失败不得影响判据
            g_extra = {}
    LOG.append({"arm": ARM["name"], "eta": ARM["eta"], "lam": self.lam,
                "c": ARM["c"], "step": self.steps,
                "layer": getattr(self, "_li", -1),
                "k_sq": float((k ** 2).sum()), "k_max": float(k.abs().max()),
                "k_max_raw": k_max_raw,
                "G_max": float(G.abs().max()), "W_fro": float(Wd.norm()),
                "n_clamped": n_clamped, "alpha": self.alpha,
                "finite": bool(torch.isfinite(k).all() and torch.isfinite(v).all()
                               and torch.isfinite(G).all() and torch.isfinite(Wd).all()),
                **g_extra})

    with torch.no_grad():
        if self.use_factorized:
            self.U.copy_(self.U - self.eta * (G @ self.V))
            self.V.copy_(self.V - self.eta * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - self.eta * G).detach().requires_grad_(True)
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


def all_batch_losses(model, batches):
    out = []
    with torch.no_grad():
        for prompt_ids, ids, tgt in batches:
            P = len(prompt_ids)
            seq = torch.tensor([prompt_ids + [c] for c in ids],
                               dtype=torch.long, device=D90.DEV)
            lg = model(input_ids=seq).logits.float()
            idx = torch.arange(len(ids), device=D90.DEV)
            pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
            out.append(float(F.cross_entropy(pick, torch.tensor([tgt], device=D90.DEV))))
    return out


def snapshot_w(st):
    """★ 全状态快照 —— 不只 `Wfull`。

    先前的缺陷：只还原 `Wfull`，而 `train_read_task` 用 Adam 训练 `Wq/Wo/gamma`；
    `BASE` 发散后 `loss.backward()` 给出 NaN 梯度，Adam 把 NaN 写进这三个参数，
    **它们从未被还原** ⇒ 之后每一臂一开局 `prev_hs` 就是 NaN ⇒ `k_sq = nan` ⇒ 1 步即死。
    （`Stage A` 看不见：`BASE` 是第一臂，它自己是正确的。）
    """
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
        mx = max(mx, float((W - base).norm()) / max(float(base.norm()), 1e-30))
    return mx


# ---------------------------------------------------------------- 单臂
def run_arm(name, tok, model, facts, st, snap, batches, train_keys, c=None, lam=0.05,
            eta=D90.ETA_WRITE, vfreeze=False, do_loss=False):
    """跑一臂。★ 写**一律开**（本卡测的就是更新算子）。"""
    t0 = time.time()
    n_before = len(LOG)
    ARM.update({"name": name, "c": c, "lam": lam, "eta": eta,
                "vfreeze": vfreeze, "v0": {}})
    D90.ETA_WRITE = float(eta)
    for m in st.mems.values():
        m.lam = float(lam)
        m.eta = float(eta)
        m.no_write = False
    restore_w(st, snap)
    mean_before = None
    if do_loss:
        for m in st.mems.values():
            m.no_write = True
        mean_before = sum(all_batch_losses(model, batches)) / len(batches)
        for m in st.mems.values():
            m.no_write = False
        restore_w(st, snap)      # ★ 撤销测损失期间 prev_hs 的漂移，使各臂起点逐位一致
    sgmn_module.LayerMem.write = _write_probe
    try:
        losses, viol, diverged = D90.train_read_task(
            model, st, tok, facts, train_keys, random.Random(1000 + SEED % 100))
    except Exception as e:                     # noqa: BLE001 —— 只用于记录，不吞依据
        losses, viol, diverged = [], -1, True
        print("    ! 异常 %s: %s" % (name, e), flush=True)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE
    moved = w_move(st, snap)
    if not math.isfinite(moved):          # 发散臂：W 含 inf/nan，记 None 以免写出非法 JSON
        moved = None
    recs = LOG[n_before:]
    return {"arm": name, "c": c, "lam": float(lam), "eta": float(eta),
            "vfreeze": bool(vfreeze), "n_records": len(recs),
            "steps": len(recs) // max(len(st.mems), 1),
            "w_move": moved, "diverged": bool(diverged), "violations": viol,
            "mean_before": mean_before,
            "mean_last10": (sum(losses[-10:]) / len(losses[-10:])) if losses else None,
            "all_finite": all(r["finite"] for r in recs) if recs else None,
            "k_sq_med": (sorted(r["k_sq"] for r in recs)[len(recs) // 2] if recs else None),
            "k_max_max": max((r["k_max"] for r in recs), default=None),
            "n_clamped": sum(r["n_clamped"] for r in recs),
            "sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- 分析
def pairs_g_pred(arm_name):
    """相邻步对（同层、step 连续）的 `g_obs` 与 `g_pred`。"""
    recs = [r for r in LOG if arm_name is None or r["arm"] == arm_name]
    by_layer = {}
    for r in recs:
        by_layer.setdefault((r["arm"], r["layer"]), []).append(r)
    out = []
    for lay, rs in by_layer.items():
        rs.sort(key=lambda r: r["step"])
        for a, b in zip(rs, rs[1:]):
            if b["step"] != a["step"] + 1:
                continue
            if not (a["finite"] and b["finite"]):
                continue
            if a["W_fro"] <= 0:
                continue
            g_obs = b["W_fro"] / a["W_fro"]
            g_pred = abs(1.0 - a["eta"] * (a["alpha"] * a["k_sq"] + a["lam"]))
            out.append({"arm": a["arm"], "layer": lay, "step": a["step"], "g_obs": g_obs,
                        "g_pred": g_pred, "eta_k_sq": a["eta"] * a["alpha"] * a["k_sq"]})
    return out


def x1_stat(arm_name=None):
    """`arm_name=None` ⇒ **跨臂汇集**（卡面 §2.1 的字面口径：「所有相邻步对」）。"""
    ps = pairs_g_pred(arm_name)
    sel = [p for p in ps if abs(p["g_pred"] - 1.0) >= X1_GMIN
           and p["g_obs"] > 0 and math.isfinite(p["g_obs"])]
    if len(sel) < X1_MIN_PAIRS:
        return {"n_pairs": len(sel), "value": None}
    dev = sorted(d for d in (abs(math.log10(p["g_obs"] / p["g_pred"])) for p in sel)
                 if math.isfinite(d))
    if len(dev) < X1_MIN_PAIRS:
        return {"n_pairs": len(dev), "value": None}
    return {"n_pairs": len(sel), "value": dev[len(dev) // 2],
            "max": dev[-1],
            "g_obs_med": sorted(p["g_obs"] for p in sel)[len(sel) // 2],
            "g_pred_med": sorted(p["g_pred"] for p in sel)[len(sel) // 2]}


def crossing(arm_name, thresh=2.0):
    """首次 `η·α·‖k‖² > thresh` 的 **step**（取各层最小）。"""
    recs = [r for r in LOG if r["arm"] == arm_name and r["finite"]]
    hits = [r["step"] for r in recs if r["eta"] * r["alpha"] * r["k_sq"] > thresh]
    return min(hits) if hits else None


def death_step(arm_name):
    recs = [r for r in LOG if r["arm"] == arm_name]
    if not recs:
        return None
    if all(r["finite"] for r in recs):
        return None            # 未死
    return max(r["step"] for r in recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--out", default=str(OUT / "p136d_linear.json"))
    a = ap.parse_args()

    tok, model, facts, chunks, owner, train_keys = build()
    d_k = model.config.hidden_size
    cache = {}
    g = gamma_star(model, facts, chunks, cache)
    print("d_k=%d  γ*=%.8f  SEED=%d  ALPHA=%g" % (d_k, g, SEED, D90.ALPHA), flush=True)
    for e in ETA_LIST:
        print("  c*(η=%g) = sqrt(2/(η·α·d_k)) = %.2f"
              % (e, math.sqrt(2.0 / (e * D90.ALPHA * d_k))), flush=True)

    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
    for _li, _m in st.mems.items():
        _m._li = _li
    out = {"d_k": d_k, "gamma_star": float(g), "rho": RHO, "seed": SEED,
           "alpha": D90.ALPHA, "cstar": {str(e): math.sqrt(2.0 / (e * D90.ALPHA * d_k))
                                         for e in ETA_LIST}, "arms": {}}
    try:
        t0 = time.time()
        D90.write_phase(model, st, chunks)
        snap = snapshot_w(st)
        print("  ✓ write_phase 完成（%.0fs），已快照 W 供各臂还原\n"
              % (time.time() - t0), flush=True)

        rng = random.Random(1000 + SEED % 100)
        batches = build_batches(tok, facts, train_keys, rng)

        def go(name, **kw):
            r = run_arm(name, tok, model, facts, st, snap, batches, train_keys, **kw)
            out["arms"][name] = r
            print("  %-10s c=%-5s λ=%-5g η=%-7g 记录=%-4d 步=%-3s 有限=%-5s "
                  "k_sq中位=%-10s k_max=%-9s 夹=%-6d %.0fs"
                  % (name, kw.get("c"), kw.get("lam", 0.05), kw.get("eta", D90.ETA_WRITE),
                     r["n_records"], r["steps"], r["all_finite"],
                     ("%.3g" % r["k_sq_med"]) if r["k_sq_med"] else "-",
                     ("%.4g" % r["k_max_max"]) if r["k_max_max"] else "-",
                     r["n_clamped"], r["sec"]), flush=True)
            return r

        base = go("BASE", do_loss=True)

        # ---------------- Stage A
        print("\n===== Stage A =====", flush=True)
        A = {}
        A["A136D-1_gamma"] = 0.0 < g < 1.0
        A["A136D-2_anchor_steps"] = A2_WIN[0] <= base["steps"] <= A2_WIN[1]
        A["A136D-3_anchor_loss"] = (base["mean_before"] is not None
                                    and abs(base["mean_before"] - A3_ANCHOR) <= A3_TOL)
        A["A136D-5_w_moves"] = base["w_move"] is not None and base["w_move"] > 0
        A["A136D-6_k_sq"] = base["n_records"] >= 1
        print("  %s A136D-1 γ*∈(0,1)：%.6f" % ("✓" if A["A136D-1_gamma"] else "✗", g), flush=True)
        print("  %s A136D-2 保真锚 存活步=%d ∈ [%d,%d]（P136-0C 臂D ≈9）"
              % ("✓" if A["A136D-2_anchor_steps"] else "✗", base["steps"], *A2_WIN), flush=True)
        print("  %s A136D-3 保真锚 mean_before=%s vs %.4f±%.0e"
              % ("✓" if A["A136D-3_anchor_loss"] else "✗",
                 ("%.4f" % base["mean_before"]) if base["mean_before"] else "-",
                 A3_ANCHOR, A3_TOL), flush=True)
        print("  %s A136D-5 W 真在动：‖ΔW‖/‖W‖=%.2e"
              % ("✓" if A["A136D-5_w_moves"] else "✗", base["w_move"] or -1), flush=True)
        out["stage_a"] = A

        if a.stage_a:
            p = pathlib.Path(a.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print("\n  ✓ Stage A 读数 → %s" % p, flush=True)
            return

        # ---------------- k 夹梯
        print("\n===== k 夹梯（η=3e-5, λ=0.05）=====", flush=True)
        for c in (4.0, 9.0, 20.0, 39.0):
            go("KCLAMP_%g" % c, c=c)
        # A136D-4 干预确实生效
        r4 = [v for k, v in out["arms"].items() if k.startswith("KCLAMP_4")]
        A["A136D-4_clamp_bites"] = bool(r4 and r4[0]["k_max_max"] is not None
                                        and r4[0]["k_max_max"] <= 4.0 * (1 + 1e-9)
                                        and r4[0]["n_clamped"] > 0)
        print("  %s A136D-4 夹确实生效：c=4 的 k_max=%.4g ≤ 4，夹住 %d 个元素"
              % ("✓" if A["A136D-4_clamp_bites"] else "✗",
                 r4[0]["k_max_max"] if r4 else float("nan"),
                 r4[0]["n_clamped"] if r4 else -1), flush=True)

        # ---------------- λ 梯
        print("\n===== λ 梯（η=3e-5, 不夹）=====", flush=True)
        go("LAM_0", lam=0.0)
        go("LAM_5", lam=5.0)

        # ---------------- η 梯（X-4）
        print("\n===== η 梯（不夹, λ=0.05）=====", flush=True)
        for e in (1e-6, 1e-7):
            go("ETA_%g" % e, eta=e)

        # ---------------- 判据
        print("\n===== 判据 =====", flush=True)
        V = {}
        s1 = x1_stat(None)                 # 跨臂汇集（字面口径）
        s1_base = x1_stat("BASE")          # 单臂诊断（报告项）
        out["X-1"] = s1
        out["X-1_base_only"] = s1_base
        print("  （诊断：BASE 单臂 %d 对，median=%.4f）"
              % (s1_base["n_pairs"],
                 s1_base["value"] if s1_base["value"] is not None else float("nan")),
              flush=True)
        V["X-1"] = (s1["value"] is not None and s1["value"] <= X1_MED_TOL)
        print("  X-1 放大律：样本 %d 对，median|log10(g_obs/g_pred)| = %s（阈值 ≤%.2f）⇒ %s"
              % (s1["n_pairs"], ("%.4f" % s1["value"]) if s1["value"] is not None else "N/A",
                 X1_MED_TOL, V["X-1"] if s1["value"] is not None else "无法计算"), flush=True)
        if s1["value"] is not None:
            print("       （g_obs 中位 %.3f vs g_pred 中位 %.3f）"
                  % (s1["g_obs_med"], s1["g_pred_med"]), flush=True)

        def survived(nm):
            r = out["arms"].get(nm)
            return (r["steps"] >= X2_STABLE_STEPS and r["all_finite"]) if r else None

        s4, s9 = survived("KCLAMP_4"), survived("KCLAMP_9")
        d20 = out["arms"].get("KCLAMP_20", {}).get("steps")
        d39 = out["arms"].get("KCLAMP_39", {}).get("steps")
        if None in (s4, s9, d20, d39):
            V["X-2"] = None
            print("  X-2 临界位置：数据缺失 ⇒ 无法计算", flush=True)
        else:
            V["X-2"] = bool(s4 and s9 and d20 < X2_DIE_STEPS and d39 < X2_DIE_STEPS)
            print("  X-2 临界位置：c=4 存活=%-5s c=9 存活=%-5s c=20 步=%-3d c=39 步=%-3d "
                  "⇒ %s（预测 c*≈9.32 落在 9 与 20 之间）"
                  % (s4, s9, d20, d39, V["X-2"]), flush=True)

        lam_steps = [out["arms"].get(n, {}).get("steps") for n in ("LAM_0", "BASE", "LAM_5")]
        if any(x is None for x in lam_steps):
            V["X-3"] = None
            print("  X-3 λ 无影响：数据缺失 ⇒ 无法计算", flush=True)
        else:
            lo, hi = min(lam_steps), max(lam_steps)
            ratio = hi / max(lo, 1)
            V["X-3"] = bool(ratio <= X3_RATIO)
            print("  X-3 λ 无影响：λ=0/0.05/5.0 步数 %s ⇒ 最大比 %.2f（阈值 ≤%.1f）⇒ %s"
                  % (lam_steps, ratio, X3_RATIO, V["X-3"]), flush=True)

        x4rows = []
        for nm in ("BASE", "ETA_1e-06", "ETA_1e-07"):
            tc, td = crossing(nm), death_step(nm)
            ok = (tc is not None and td is not None and 0 <= td - tc <= X4_WIN)
            x4rows.append({"arm": nm, "t_cross": tc, "t_death": td,
                           "gap": (td - tc) if (tc is not None and td is not None) else None,
                           "ok": ok})
            print("  X-4 %-10s t_cross=%-5s t_death=%-5s 差=%-5s ⇒ %s"
                  % (nm, tc, td, (td - tc) if (tc is not None and td is not None) else "-",
                     ok), flush=True)
        out["X-4"] = x4rows
        V["X-4"] = all(r["ok"] for r in x4rows) if x4rows else None

        # ---------------- A136D-7（★ 严格收紧型修订）：臂间同一性
        def first_raw(nm):
            recs = [r for r in LOG if r["arm"] == nm]
            return recs[0]["k_max_raw"] if recs else None

        b0 = first_raw("BASE")
        iso = {}
        for nm in out["arms"]:
            f0 = first_raw(nm)
            iso[nm] = (f0 is not None and b0 is not None
                       and abs(f0 - b0) <= 1e-12 * max(abs(b0), 1e-30))
        A["A136D-7_arm_isolation"] = all(iso.values())
        out["arm_isolation"] = {"base_first_k_max_raw": b0, "per_arm": iso}
        print("\n  %s A136D-7 臂间同一性：首条夹前 k_max 逐位等于 BASE 的 %.6g ⇒ %s"
              % ("✓" if A["A136D-7_arm_isolation"] else "✗", b0 or float("nan"),
                 "全臂一致" if A["A136D-7_arm_isolation"]
                 else "不一致：%s" % [k for k, v in iso.items() if not v]), flush=True)

        # ---------------- 补充读数（★ 非判据，冻结后才想到的正确操作化）
        recs = [r for r in LOG if "gain_obs" in r and "gain_pred" in r]
        sel = [r for r in recs if abs(r["gain_pred"] - 1.0) >= X1_GMIN
               and r["gain_obs"] > 0]
        sup = {"n": len(sel)}
        if sel:
            dev = sorted(abs(math.log10(r["gain_obs"] / r["gain_pred"])) for r in sel)
            dev = [d for d in dev if math.isfinite(d)]
            sup["median_dev"] = dev[len(dev) // 2] if dev else None
            sup["max_dev"] = dev[-1] if dev else None
            sup["gain_obs_med"] = sorted(r["gain_obs"] for r in sel)[len(sel) // 2]
            sup["gain_pred_med"] = sorted(r["gain_pred"] for r in sel)[len(sel) // 2]
        out["SUPP_single_step"] = sup
        print("\n  ★ 补充读数（非判据 · 单步精确恒等式）：样本 %d 条，"
              "median|log10(gain_obs/gain_pred)| = %s"
              % (sup["n"], ("%.4f" % sup["median_dev"]) if sup.get("median_dev") is not None
                 else "N/A"), flush=True)
        if sup.get("median_dev") is not None:
            print("       （gain_obs 中位 %.4f vs gain_pred 中位 %.4f）"
                  % (sup["gain_obs_med"], sup["gain_pred_med"]), flush=True)

        out["verdicts"] = V
        good = [k for k, v in V.items() if v is True]
        if V["X-1"] and V["X-2"] and V["X-3"] and V["X-4"]:
            out["final"] = "H 确认（增益来源 = W 更新算子的线性项 α(Wk)kᵀ；稳定条件 η‖k‖₂² < 2）"
        elif V["X-1"] and V["X-2"] is False:
            out["final"] = "部分确认（放大律对、临界位置错 ⇒ c* 公式作废，须重推）"
        elif V["X-2"] and V["X-1"] is False:
            out["final"] = "部分确认（临界对、放大律错 ⇒ 增益来源仍不明）"
        elif (V["X-1"] and V["X-2"] and V["X-3"]) and V["X-4"] is False:
            # ★ 卡面 §2.1 的判决口径未覆盖这一格（卡片缺陷，已在报告里留档）：
            #   L1/L2/L3 全中，只有 X-4（两段式时序）不中。
            out["final"] = ("部分确认（L1 放大律 / L2 临界位置 / L3 λ 无关 三条均成立；"
                            "★★ 但 X-4 的两段式时序读数被否 ⇒ 不得记 H 确认）")
        elif V["X-1"] is None or V["X-2"] is None:
            out["final"] = "含无法计算的判据 ⇒ 本轮不作判决"
        else:
            out["final"] = "H 作废（X-1 与 X-2 均不成立）"
        print("\n  成立：%s" % (good if good else "无"), flush=True)
        print("\n  ★★ 总结论：%s" % out["final"], flush=True)
    finally:
        st.remove()
        sgmn_module.LayerMem.write = _ORIG_WRITE

    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  ✓ 读数 → %s" % p, flush=True)


if __name__ == "__main__":
    main()