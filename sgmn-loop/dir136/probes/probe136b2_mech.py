"""`P136-0B` 机制探针 —— 为什么 `η` 小到 `1e-7` 仍发散？

## 动机（本轮实测）

`probe136b_loss.py --part eta` 五档全发散，**包括最小档 `1e-7`**：

| `η` | `S90_pre` | `S90_post` | `‖ΔW‖/‖W‖` | div | 秒 |
|---|---|---|---|---|---|
| `3e-5` | 0.1986 | nan | 5.75e+10 | True | 23 |
| `1e-7` | 1.9185 | nan | **inf** | True | 24 |

★ `η` 缩小 **300 倍**并没有推迟发散（都是 23-24 秒）⇒ **发散不是 `η` 驱动的**。
写规则是 `W ← W - η·G`，`η` 再小也挡不住 `G` 本身是 `inf`/`huge`。
而 `G = alpha·outer(Wk - v, k) + lam·(W - W0)` ⇒ 嫌疑在 **`k`/`v` 的幅值**。

## 本探针要回答

写规则在**两种输入分布**下看到的 `k`、`v`、`G` 幅值差多少？

* **阶段 A**：`write_phase` 喂的是**事实块**（写规则被标定的那种分布）。
* **阶段 B**：阶段②训练时喂的是**任务 prompt**（写规则**从未**被标定的分布）。

若 B 的 `|k|`/`|v|`/`|G|` 比 A 大几个数量级，则机制成立：**写规则在域外前向上被触发** ⇒
`η` 无关。这也同时解释了 `P136-0A` 的 `A″` 为什么必然发散。

用法：
    /opt/pytorch/bin/python dir136/probes/probe136b2_mech.py
"""
import json
import pathlib
import random
import sys

import torch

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
ETA = 3e-5

_ORIG_WRITE = sgmn_module.LayerMem.write
LOG = []
PHASE = {"name": None}


def _write_rec(self, hs_in, drop_sg=False):
    """与 `_write_rebind` 逐字相同，额外把幅值记进 `LOG`（不改任何数值）。"""
    if self.prev_hs is None:
        return
    with torch.no_grad():
        pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
        hf = hs_in.reshape(-1, hs_in.shape[-1])
        _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
                else (lambda z: z.mean(dim=0)))
        k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
        v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)
        W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
        G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
        LOG.append({"phase": PHASE["name"], "layer": str(self.layer_id)
                    if hasattr(self, "layer_id") else "?",
                    "k_max": float(k.abs().max()), "v_max": float(v.abs().max()),
                    "W_max": float(W.abs().max()), "G_max": float(G.abs().max()),
                    "k_finite": bool(torch.isfinite(k).all()),
                    "v_finite": bool(torch.isfinite(v).all()),
                    "G_finite": bool(torch.isfinite(G).all()),
                    "W_finite": bool(torch.isfinite(W).all())})
        self.write_calls += 1
        self.last_k_sq = float((k ** 2).sum())
        if self.use_factorized:
            self.U.copy_(self.U - self.eta * (G @ self.V))
            self.V.copy_(self.V - self.eta * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - self.eta * G).detach().requires_grad_(True)
        self.steps += 1


def _stats(key, phase):
    xs = [r[key] for r in LOG if r["phase"] == phase]
    if not xs:
        return None
    xs_sorted = sorted(xs)
    return {"n": len(xs), "min": xs_sorted[0],
            "median": xs_sorted[len(xs_sorted) // 2],
            "max": xs_sorted[-1],
            "n_nonfinite": sum(1 for r in LOG
                               if r["phase"] == phase and not r[key.replace("_max", "_finite")])}


def build():
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    return tok, model, facts, chunks, owner, order[:D90.N_TRAIN_KEYS]


def main():
    tok, model, facts, chunks, owner, train_keys = build()
    R.RHO = float(RHO)
    g, _ = R.solve_gamma_star(model, facts, chunks, SEED)
    print("γ*=%.8f  ETA=%g  train_keys=%d" % (g, ETA, len(train_keys)), flush=True)

    sgmn_module.LayerMem.write = _write_rec
    try:
        st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
        try:
            # ---- 阶段 A：事实块（写规则的标定分布）
            PHASE["name"] = "A_事实块"
            D90.write_phase(model, st, chunks)
            nA = len(LOG)
            print("\n  阶段 A（write_phase，事实块）：%d 次写" % nA, flush=True)

            # ---- 阶段 B：任务 prompt（★ 写规则从未见过的分布），只做 forward，不训练
            PHASE["name"] = "B_任务prompt"
            for m in st.mems.values():
                m.no_write = False
            rng = random.Random(1000 + SEED % 100)
            for ki in train_keys[:4]:
                f = facts[ki]
                others = [x["val"] for j, x in enumerate(facts)
                          if j != ki and x["val"] != f["val"]]
                distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
                cands = [f["val"]] + distr
                rng.shuffle(cands)
                ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
                seq = torch.tensor([f["prompt_ids"] + [c] for c in ids],
                                   dtype=torch.long, device=D90.DEV)
                with torch.no_grad():
                    model(input_ids=seq)
            nB = len(LOG) - nA
            print("  阶段 B（4 条任务 prompt 的前向）：%d 次写" % nB, flush=True)
        finally:
            st.remove()
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE

    out = {"rho": RHO, "seed": SEED, "eta": ETA, "gamma_star": float(g),
           "n_A": nA, "n_B": nB, "stats": {}}
    print("\n  %-12s %-8s %6s %12s %12s %12s %8s"
          % ("阶段", "量", "n", "min", "median", "max", "非有限"), flush=True)
    for phase in ("A_事实块", "B_任务prompt"):
        for key in ("k_max", "v_max", "W_max", "G_max"):
            s = _stats(key, phase)
            if s is None:
                continue
            out["stats"]["%s|%s" % (phase, key)] = s
            print("  %-12s %-8s %6d %12.3e %12.3e %12.3e %8d"
                  % (phase, key, s["n"], s["min"], s["median"], s["max"],
                     s["n_nonfinite"]), flush=True)

    # ---- 判据（★ 跑前在本文 §判据 里写定，见下）
    def med(phase, key):
        s = out["stats"].get("%s|%s" % (phase, key))
        return None if s is None else s["median"]

    ratio_k = (med("B_任务prompt", "k_max") or 0) / max(med("A_事实块", "k_max") or 1e-30, 1e-30)
    ratio_G = (med("B_任务prompt", "G_max") or 0) / max(med("A_事实块", "G_max") or 1e-30, 1e-30)
    out["ratio_k_median"] = float(ratio_k)
    out["ratio_G_median"] = float(ratio_G)
    nB_nonfin = sum(v["n_nonfinite"] for k, v in out["stats"].items()
                    if k.startswith("B_任务prompt"))
    out["n_B_nonfinite"] = int(nB_nonfin)
    print("\n  ★ 中位数比：|k| B/A = %.2f×   |G| B/A = %.2e×" % (ratio_k, ratio_G), flush=True)
    print("  ★ 阶段 B 非有限计数合计 = %d" % nB_nonfin, flush=True)
    print("  ★ M-1（|G| 中位数 B/A ≥ 1e3）= %s" % (ratio_G >= 1e3), flush=True)
    print("  ★ M-2（阶段 B 出现非有限 k/v/G） = %s" % (nB_nonfin > 0), flush=True)
    print("  ★ M-3（|k| 中位数 B/A ≥ 1e2）= %s" % (ratio_k >= 1e2), flush=True)

    p = OUT / "p136b2_mech.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  ✓ 读数 → %s" % p, flush=True)


if __name__ == "__main__":
    main()