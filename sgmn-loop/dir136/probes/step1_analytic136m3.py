"""`P136-0M3` 第①步（解析）：公共模变化律 —— 符号验证 + 装置逐写测量。

不跑 600 步、不产证据行。只做两件事：
  A. sympy 逐字展开，验证 Δ‖U‖²、Δ‖V‖²、Δs、Δ(‖V‖²−‖U‖²) 四式；
  B. 在真装置上逐写测 `p = <U,GV>`、`‖GV‖²`、`‖GᵀU'‖²`、`s = ‖U‖²+‖V‖²`，
     算出 `rho = 4p / (eta*(3‖GV‖²+‖GᵀU'‖²))`（公共模的**闭环增益**：`rho<1` ⇒ s 增长），
     并与实测 `gain` 逐点比。
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import sympy as sp
import torch

# ============================================================ A. 符号验证
def symbolic():
    d, r = 3, 2
    U = sp.Matrix(d, r, lambda i, j: sp.Symbol("u%d%d" % (i, j)))
    V = sp.Matrix(d, r, lambda i, j: sp.Symbol("v%d%d" % (i, j)))
    G = sp.Matrix(d, d, lambda i, j: sp.Symbol("g%d%d" % (i, j)))
    eta = sp.Symbol("eta", positive=True)
    n2 = lambda M: sp.expand(sum(x**2 for x in M))
    GV = G * V
    Up = U - eta * GV
    Vp = V - eta * G.T * Up
    p = (U.T * G * V).trace()
    dU2 = sp.expand(n2(Up) - n2(U))
    dV2 = sp.expand(n2(Vp) - n2(V))
    law_U = sp.expand(dU2 - (-2 * eta * p + eta**2 * n2(GV)))
    law_V = sp.expand(dV2 - (-2 * eta * p + 2 * eta**2 * n2(GV) + eta**2 * n2(G.T * Up)))
    ds = sp.expand(dU2 + dV2)
    law_s = sp.expand(ds - (-4 * eta * p + eta**2 * (3 * n2(GV) + n2(G.T * Up))))
    diff = sp.expand((dV2 - dU2) - eta**2 * (n2(GV) + n2(G.T * Up)))
    return dict(p_is_trace=sympy_ok(law_U), law_V=sympy_ok(law_V),
                law_s=sympy_ok(law_s), law_diff=sympy_ok(diff),
                ds_expr=str(sp.factor(ds))[:90])


def sympy_ok(e):
    return bool(sp.simplify(e) == 0)


# ============================================================ B. 装置逐写测量
STOCK = None


def device(seed, nwrite, layer, n_steps=0):
    """在真装置上逐写测 `p`、`‖GV‖²`、`‖GᵀU'‖²`、`s`，算 `rho` 与 `gain`。

    ★ 只**观测**：钩子调用 stock `LayerMem.write` 原样，不改任何行为。
    """
    global STOCK
    import sgmn_module as SM
    import probe136m_factorized as M
    D90 = M.D90
    STOCK = SM.LayerMem.write
    recs = []
    seen = {"n": 0}

    def hook(self, hs_in, drop_sg=False):
        if (self.prev_hs is None or self.no_write
                or not getattr(self, "use_factorized", False)):
            return STOCK(self, hs_in, drop_sg)
        li = int(getattr(self, "_probe_li", -1))
        pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
        hf = hs_in.reshape(-1, hs_in.shape[-1])
        agg = (lambda z: z.amax(dim=0)) if self.op == "maxpool" else (lambda z: z.mean(dim=0))
        k = agg(pf @ self.Pk) * self.pk_scale
        v = agg(hf @ self.Pv)
        U, V = self.U.detach().clone(), self.V.detach().clone()
        W = self.W0 + U @ V.T
        G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
        eta = float(self.eta)
        n2 = lambda t: float((t ** 2).sum())
        GV = G @ V
        Up = U - eta * GV
        GtUp = G.T @ Up
        p_sc = float((U * GV).sum())
        s0 = n2(U) + n2(V)
        nU0, nV0 = float(U.norm()), float(V.norm())
        STOCK(self, hs_in, drop_sg)                       # ← 原样
        if li == layer and seen["n"] < nwrite:
            seen["n"] += 1
            U1, V1 = self.U.detach(), self.V.detach()
            dU, dV = U1 - U, V1 - V
            dW = dU @ V.T + U @ dV.T + dU @ dV.T
            s1 = n2(U1) + n2(V1)
            neg = -4 * eta * p_sc
            pos = eta * eta * (3 * n2(GV) + n2(GtUp))
            recs.append(dict(
                i=seen["n"], layer=li, s0=s0, s1=s1, ds=s1 - s0,
                ds_pred=neg + pos, neg_term=neg, pos_term=pos,
                ratio_neg_over_pos=(abs(neg) / pos) if pos > 0 else None,
                rho=(4 * p_sc / pos) if pos > 0 else None,
                p=p_sc, nGV=n2(GV), nGtUp=n2(GtUp), nGtU=n2(G.T @ U),
                ident=abs((s1 - s0) - (neg + pos)) / max(1e-300, abs(neg + pos)),
                gain=float(dW.norm() / max(1e-30, (eta * G).norm())),
                s_over_sqrtd=s1 / (float(self.U.shape[0]) ** 0.5),
                nU=nU0, nV=nV0, nU1=float(U1.norm()), nV1=float(V1.norm()),
                lam=float(self.lam), alpha=float(self.alpha), eta=eta))
    SM.LayerMem.write = hook
    try:
        L, E = M.L, M.E
        L.ensure(seed)
        tok, model, facts, chunks, owner, g, st = L.BASE[seed]
        keys = L.TRAIN_KEYS[seed]
        E.restore_w(st, L.SNAP[seed]["w"])
        L.G.restore_read(st, L.SNAP[seed]["r"])
        for li, m in st.mems.items():
            m.no_write = False
            m.lam = float(L.G.LAM)
            m.eta = float(L.G.ETA_WRITE)
            m.__dict__["_probe_li"] = li
        import random as _r
        L.train_read_task_flag(model, st, tok, facts, keys,
                               _r.Random(1000 + seed % 100), True)
    finally:
        SM.LayerMem.write = STOCK
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--nwrite", type=int, default=12)
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--n_steps", type=int, default=8)
    a = ap.parse_args()
    out = {}
    if a.mode in ("both", "sym"):
        out["symbolic"] = symbolic()
        print("[A] sympy 逐式核验:", json.dumps(out["symbolic"], ensure_ascii=False))
    if a.mode in ("both", "dev"):
        out["device"] = device(a.seed, a.nwrite, a.layer, a.n_steps)
        print("[B] 装置逐写（layer %d, seed %d）：" % (a.layer, a.seed))
        for r in out["device"]:
            print("  %2d s=%-10.4g ds=%+.5g (pred %+.5g) ident=%.1e rho=%s gain=%-8.3f"
                  " |neg|/pos=%s  s/sqrtd=%.3f"
                  % (r["i"], r["s0"], r["ds"], r["ds_pred"], r["ident"],
                     "None" if r["rho"] is None else "%+.4f" % r["rho"],
                     r["gain"],
                     "None" if r["ratio_neg_over_pos"] is None else "%.3f" % r["ratio_neg_over_pos"],
                     r["s_over_sqrtd"]))
    p = pathlib.Path(__file__).resolve().parents[1] / "out" / "step1_136m3.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ->", p)
