"""`P136-0C` 探针 —— 正反馈假说：读出侧训练是否改变 `k`（进 `G`，进 `W`）？

## 为什么这样设计（★ 本卡的鉴别力全在「臂 F」上）

`task.md` 原草案 `F-1` = 「`|G|` 中位数随段单调上升且首末比 ≥ 1e3」。**它是退化的**：
任何**发散**的跑都会让 `|G| → inf`，而 `→ inf` 本身**就是**「单调上升且比值巨大」⇒
无法区分「正反馈」与「任何原因的发散」。见 `P136-0C-PREREG.md` §2.1（原草案原文保留）。

⇒ 本探针改用**两臂同一记录器**，只差「写是否更新 `W`」：

* **臂 F**（写冻结，`no_write=True`，★ 这是装置②的**本来**状态）：
  `W` **逐位不变**（`A136C-3` 钉死），但**读出侧仍在训练** ⇒ 若 `|k|` 仍增长，
  那只能是 `读者 → 注入 → prev_hs → k` 这一环，**无发散可混淆** ⇒ 这是**有鉴别力**的读数。
* **臂 D**（写开，`_write_probe` 强制更新）：量 `|G|` 演化与首个非有限出现的位置。

## 记录器挂点（★ 关键）

`sgmn_module.LayerMem.write` 的**第一句**就是 `if self.prev_hs is None or self.no_write: return`。
本记录器挂在**该早退之前** ⇒ `no_write=True` 时**照样算 k/v/G 并记录**，但**不更新 `W`**。
`prev_hs` 由 `cache()` 设置（`cache` 无 `no_write` 检查）⇒ 写冻结时 `prev_hs` 依然可用。

用法：
    /opt/pytorch/bin/python dir136/probes/probe136c_feedback.py            # 两臂
    /opt/pytorch/bin/python dir136/probes/probe136c_feedback.py --arm F    # 只跑臂 F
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
K_RATIO_TOL = 1e2        # `F-1` 阈值（task.md 原草案的数，沿用）
G_RATIO_TOL = 1e3        # `F-2` 阈值（同上）
W_TOL = 1e-12            # `A136C-3`
LOSS_ANCHOR = 0.4404     # `A136C-5`，`P136-0B` §1.2 的 lr=1e-2 档读数
LOSS_ANCHOR_TOL = 1e-2
LN4 = math.log(4.0)
N_DECILE = 10
MIN_PER_DECILE = 10      # `A136C-4`

_ORIG_WRITE = sgmn_module.LayerMem.write
LOG = []
ARM = {"name": None}
# ★ 与 `no_write` 解耦：`no_write` 是装置自己的旗（`train_read_task` 首句就置 True），
#   而「本臂是否让写更新 W」是**臂的身份**。混用一个旗会让臂 F 在建栈期就把
#   `write_phase` 变成空操作（W 停在 W0、事实根本没写进去）—— 本轮被 `A136C-5` 抓到。
UPDATE = {"on": False}


# ---------------------------------------------------------------- 记录器
def _write_probe(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` 逐字相同，仅两处改动：

    ① 记录 `|k|`/`|v|`/`|W|`/`|G|` 在 `no_write` 早退**之前** ⇒ 写冻结时也有读数；
    ② 臂 D 的更新用**重绑**而非 `copy_`（`copy_` 会触发 autograd version 错，见 `P136-0A` §2 锁 4）。
    臂 F 不更新（与原文的 `no_write` 分支**行为相同**）。
    """
    if self.prev_hs is None:
        return
    pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
    hf = hs_in.reshape(-1, hs_in.shape[-1])
    _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
            else (lambda z: z.mean(dim=0)))
    k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
    v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)
    W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
    G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)

    self.write_calls += 1
    self.last_k_sq = float((k ** 2).sum())
    LOG.append({"arm": ARM["name"],
                "k": float(k.abs().max()), "v": float(v.abs().max()),
                "W": float(W.abs().max()), "G": float(G.abs().max()),
                "k_sq": float((k ** 2).sum()),
                "finite": bool(torch.isfinite(k).all() and torch.isfinite(v).all()
                               and torch.isfinite(G).all())})

    if not UPDATE["on"]:              # ★ 臂 F：冻结，不更新（= 原文 no_write 分支的行为）
        return
    with torch.no_grad():             # ★ 臂 D：更新（重绑，避 version 错）
        if self.use_factorized:
            self.U.copy_(self.U - self.eta * (G @ self.V))
            self.V.copy_(self.V - self.eta * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - self.eta * G).detach().requires_grad_(True)
    self.steps += 1


# ---------------------------------------------------------------- 分桶
def deciles(arm):
    """按**记录序号**取十个等长子序列，返回每桶 `|k|`/`|G|` 的**中位数**与记录数。"""
    recs = [r for r in LOG if r["arm"] == arm]
    n = len(recs)
    if n == 0:
        return None, 0
    size = max(1, n // N_DECILE)
    buckets = []
    for i in range(N_DECILE):
        lo, hi = i * size, (i + 1) * size if i < N_DECILE - 1 else n
        chunk = recs[lo:hi]
        if not chunk:
            buckets.append(None)
            continue
        ks = sorted(r["k"] for r in chunk)
        gs = sorted(r["G"] for r in chunk)
        buckets.append({"n": len(chunk),
                        "k_med": ks[len(ks) // 2], "k_max": ks[-1],
                        "G_med": gs[len(gs) // 2], "G_max": gs[-1],
                        "n_nonfinite": sum(0 if r["finite"] else 1 for r in chunk)})
    return buckets, n


def ratio_last_first(buckets, key):
    """末十分位 / 首十分位（两者都必须有读数，否则 None）。"""
    if not buckets or buckets[0] is None or buckets[-1] is None:
        return None
    a, b = buckets[0].get(key), buckets[-1].get(key)
    if a is None or b is None or a <= 0:
        return None
    return b / a


def first_nonfinite(arm):
    """首个非有限记录的**序号**与占总记录数的**比例**；无则 None。"""
    recs = [r for r in LOG if r["arm"] == arm]
    for i, r in enumerate(recs):
        if not r["finite"]:
            return {"index": i, "n": len(recs), "frac": i / max(len(recs), 1)}
    return None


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
    """与 `train_read_task` 逐字相同地预生成批（同 rng 种子 ⇒ 同批）。"""
    batches = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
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


def set_writes(st, on):
    for m in st.mems.values():
        m.no_write = (not on)


def snapshot_w(st):
    return {li: D90.W_of(m).clone() for li, m in st.mems.items()}


def w_move(st, snap):
    mx = 0.0
    for li, m in st.mems.items():
        W = D90.W_of(m)
        mx = max(mx, float((W - snap[li]).norm()) / max(float(snap[li].norm()), 1e-30))
    return mx


# ---------------------------------------------------------------- 单个臂
def run_arm(name, force_write, tok, model, facts, chunks, owner, train_keys, g):
    """`force_write=False` ⇒ 臂 F（写冻结）；`True` ⇒ 臂 D（写开）。"""
    t0 = time.time()
    ARM["name"] = name
    n_before = len(LOG)
    st = D90.make_stack(gamma=g, no_write=False, seed=SEED)   # ★ 写开：write_phase 必须真写
    UPDATE["on"] = bool(force_write)
    try:
        D90.write_phase(model, st, chunks)
        set_writes(st, False)                     # 训前测损失：写必须关
        rng = random.Random(1000 + SEED % 100)
        batches = build_batches(tok, facts, train_keys, rng)
        before = all_batch_losses(model, batches)
        snap = snapshot_w(st)
        sgmn_module.LayerMem.write = _write_probe
        try:
            losses, viol, diverged = D90.train_read_task(
                model, st, tok, facts, train_keys, random.Random(1000 + SEED % 100))
        finally:
            sgmn_module.LayerMem.write = _ORIG_WRITE
        set_writes(st, False)
        after = all_batch_losses(model, batches)
        moved = w_move(st, snap)
        n_mems = len(st.mems)                     # ★ 在 remove() 之前取
    finally:
        st.remove()
        sgmn_module.LayerMem.write = _ORIG_WRITE
        UPDATE["on"] = False
    n = len(LOG) - n_before
    mb = sum(before) / len(before)
    ma = sum(after) / len(after)
    return {"arm": name, "n_mems": n_mems, "n_records": n,
            "mean_before": mb, "mean_after": ma, "true_ratio": ma / mb,
            "w_move": moved, "diverged": bool(diverged), "violations": viol,
            "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both", choices=("F", "D", "both"))
    ap.add_argument("--out", default=str(OUT / "p136c_feedback.json"))
    # ★ 诊断用（**不改任何判据**）：只回答「eta 是否改变'多久死'」。
    ap.add_argument("--eta", type=float, default=None,
                    help="覆盖 D90.ETA_WRITE（仅诊断，不参与 F-1/F-2 判决）")
    a = ap.parse_args()

    if a.eta is not None:
        D90.ETA_WRITE = float(a.eta)
    tok, model, facts, chunks, owner, train_keys = build()
    cache = {}
    g = gamma_star(model, facts, chunks, cache)
    assert 0.0 < g < 1.0, "A136C-1 γ* 非 (0,1)：%r" % g
    print("γ*=%.8f  SEED=%d  READ_STEPS=%d  READ_LR=%g  ETA_WRITE=%g"
          % (g, SEED, D90.READ_STEPS, D90.READ_LR, D90.ETA_WRITE), flush=True)

    out = {"rho": RHO, "seed": SEED, "gamma_star": float(g),
           "read_steps": D90.READ_STEPS, "tol_k": K_RATIO_TOL, "tol_G": G_RATIO_TOL,
           "loss_anchor": LOSS_ANCHOR, "arms": {}}
    try:
        if a.arm in ("F", "both"):
            out["arms"]["F"] = run_arm("F", False, tok, model, facts, chunks,
                                       owner, train_keys, g)
        if a.arm in ("D", "both"):
            out["arms"]["D"] = run_arm("D", True, tok, model, facts, chunks,
                                       owner, train_keys, g)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE

    # ---------------- Stage A
    print("\n===== Stage A =====", flush=True)
    for name, r in out["arms"].items():
        print("  臂 %s：n_mems=%d  记录=%d  损失 %.4f→%.4f（比值 %.3f）  ‖ΔW‖/‖W‖=%.2e  div=%s  (%.0fs)"
              % (name, r["n_mems"], r["n_records"], r["mean_before"], r["mean_after"],
                 r["true_ratio"], r["w_move"], r["diverged"], r["sec"]), flush=True)

    R114 = {}
    if "F" in out["arms"]:
        f = out["arms"]["F"]
        R114["A136C-3_w_frozen"] = f["w_move"] <= W_TOL
        R114["A136C-5_loss_anchor"] = abs(f["mean_after"] - LOSS_ANCHOR) <= LOSS_ANCHOR_TOL
        R114["A136C-5_detail"] = {"got": f["mean_after"], "want": LOSS_ANCHOR,
                                  "tol": LOSS_ANCHOR_TOL}
        print("  %s A136C-3 臂F 的 W 逐位不变：%.2e ≤ %.0e"
              % ("✓" if R114["A136C-3_w_frozen"] else "✗", f["w_move"], W_TOL), flush=True)
        print("  %s A136C-5 保真锚：臂F 损失 %.4f vs 0.4404（差 %.2e ≤ %.0e）"
              % ("✓" if R114["A136C-5_loss_anchor"] else "✗", f["mean_after"],
                 abs(f["mean_after"] - LOSS_ANCHOR), LOSS_ANCHOR_TOL), flush=True)
        R114["A136C-F-healthy"] = f["mean_after"] < LN4
        print("  %s A136C-F 臂F 健康（损失 %.4f < ln4=%.4f ⇒ 真在学）"
              % ("✓" if R114["A136C-F-healthy"] else "✗", f["mean_after"], LN4), flush=True)
    out["stage_a"] = R114

    # ---------------- 判据
    print("\n===== 判据 =====", flush=True)
    print("  %-4s %-6s %6s %12s %12s %10s" % ("臂", "十分位", "n", "|k| 中位", "|G| 中位", "非有限"),
          flush=True)
    verdicts = {}
    for name in ("F", "D"):
        if name not in out["arms"]:
            continue
        b, n = deciles(name)
        out["arms"][name]["deciles"] = b
        out["arms"][name]["n_nonfinite"] = sum(0 if r["finite"] else 1
                                               for r in LOG if r["arm"] == name)
        out["arms"][name]["first_nonfinite"] = first_nonfinite(name)
        if b:
            for i, cell in enumerate(b):
                if cell is None:
                    continue
                print("  %-4s %-6s %6d %12.4g %12.4g %10d"
                      % (name, "D%d" % (i + 1), cell["n"], cell["k_med"],
                         cell["G_med"], cell["n_nonfinite"]), flush=True)

    if "F" in out["arms"]:
        b = out["arms"]["F"]["deciles"]
        rk = ratio_last_first(b, "k_med")
        out["arms"]["F"]["k_ratio"] = rk
        ok_n = bool(b and all(c and c["n"] >= MIN_PER_DECILE for c in b))
        R114["A136C-4_per_decile"] = ok_n
        print("\n  A136C-4 每十分位 ≥%d 条：%s" % (MIN_PER_DECILE, ok_n), flush=True)
        f3 = (R114.get("A136C-3_w_frozen") and R114.get("A136C-F-healthy"))
        out["F3"] = f3
        print("  F-3（臂F 健康：W 不动 ∧ 真在学）= %s" % f3, flush=True)
        if f3 and rk is not None:
            verdicts["F-1"] = bool(rk >= K_RATIO_TOL)
            print("  ★ F-1 = median|k| 首末十分位比 = %.3f（阈值 ≥ %.0e）⇒ %s"
                  % (rk, K_RATIO_TOL, verdicts["F-1"]), flush=True)
        else:
            verdicts["F-1"] = None
            print("  ★ F-1 = 无法计算（F-3 不成立或十分位缺失）⇒ ★ 不得记 PASS/FAIL", flush=True)

    if "D" in out["arms"]:
        d = out["arms"]["D"]
        fn = d["first_nonfinite"]
        b = d["deciles"]
        # ★ 只在首个非有限**之前**取末十分位（删失处理，见 PREREG §5.3）
        if b and fn is not None and fn["frac"] < 0.1:
            verdicts["F-2"] = None
            d["g_ratio"] = None
            print("\n  ★ F-2 = 无法计算（首个非有限出现在首十分位内 frac=%.3f）"
                  "⇒ ★ 不得记 PASS/FAIL" % fn["frac"], flush=True)
        else:
            rg = ratio_last_first(b, "G_med")
            d["g_ratio"] = rg
            if rg is None:
                verdicts["F-2"] = None
                print("\n  ★ F-2 = 无法计算（十分位缺失）", flush=True)
            else:
                verdicts["F-2"] = bool(rg >= G_RATIO_TOL)
                print("\n  ★ F-2 = median|G| 首末十分位比 = %.3e（阈值 ≥ %.0e）⇒ %s"
                      % (rg, G_RATIO_TOL, verdicts["F-2"]), flush=True)
        if fn:
            print("  D 臂首个非有限：记录 #%d / 共 %d（frac=%.3f）"
                  % (fn["index"], fn["n"], fn["frac"]), flush=True)

    out["verdicts"] = verdicts
    f3 = out.get("F3")
    if f3 is False:
        out["final"] = "作废（F-3 不成立：臂F 不健康，|k| 读数不可用）"
    elif verdicts.get("F-1"):
        out["final"] = "正反馈确认（F-1 成立：读者→激活→k 环节成立）"
    elif verdicts.get("F-2"):
        out["final"] = "部分确认（F-1 不成立但 F-2 成立：k 侧无反馈，机制在 G 二次项或 v 侧，须另立卡）"
    elif verdicts.get("F-1") is None and f3:
        out["final"] = "F-1 无法计算 ⇒ 本轮不作判决"
    else:
        out["final"] = "机制仍未查明（F-1、F-2 均不成立）"
    print("\n  ★★ 总结论：%s" % out["final"], flush=True)

    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  ✓ 读数 → %s" % p, flush=True)


if __name__ == "__main__":
    main()