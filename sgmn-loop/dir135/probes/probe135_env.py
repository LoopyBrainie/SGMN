#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""DIR-135 · 装置级结构探针（**不是判据**，不打印任何 `acc`）

用途：在正式写 `R1_task135.py` 之前，先在**工作点**（写入开启、块数 B=600）实测三个
      卡片 §4.3 / `S135-2` / `S135-3` 依赖的量：`‖h̄‖`、`‖m‖`、`E‖k‖²`。

★ 为什么必须先测（`Cycle 355` 发现的卡片缺陷）：
  卡片 `rev 1.0` §4.3 写 `γ* = ρ·‖h̄‖/e*`，并把 `e* = 0.42511576414108276` 称为「`‖m̂‖`」。
  实测 `dir134/R1_task134.py:57` 的注释是「**16 值嵌入范数均值（归档）**」，且它在
  `normmatch` 里被当作**注入的目标范数**：`m2 = m * (E_STAR / ‖m‖)` ⇒ 在 `DIR-134` 里
  `‖m‖ ≡ e*` **是构造出来的**，不是测量出来的。
  ⇒ 本卡**不做 normmatch**（那是测量层人工干预，`DIR-134` §5④ 已认），故
  「`‖m‖ = e*`」**不成立**，`γ* = ρ‖h̄‖/e*` 是否达成 `ρ` 必须**实测**才知道。

★ 本探针只打印结构与量级，**不打印 acc、不打印任何判据读数**（`K15` 精神）。

产物：`dir135/out/probe_env.json`
"""
import argparse
import json
import pathlib
import sys

import torch

_HERE = pathlib.Path(__file__).resolve().parent          # dir135/probes
_DIR135 = _HERE.parent                                    # dir135
sys.path.insert(0, str(_DIR135.parent / "dir131"))
sys.path.insert(0, str(_DIR135.parent))

import R1_task131 as P131        # noqa: E402
import R1_task117 as P117        # noqa: E402

D90 = P117.D90
OUT = _DIR135 / "out"
OUT.mkdir(exist_ok=True)
D90.OUT = OUT                    # ★ import 会把 OUT 指到 dir131/out，立刻抢回

# ---------------------------------------------------------------- 卡片 §4.3 冻结量
RHO = 0.2966                     # 冻结目标注入比（DIR-134 §3 实测 29.66%）
E_STAR = 0.42511576414108276     # ★ 其真实身份 = normmatch 的**注入目标范数**（非测量值）
RHO_REPRO = 0.00148              # 复现锚点（dir90 GAMMA0=0.05 对应的实测比值）
GAMMA0 = 0.05                    # dir90 原装置
ETA = 3e-5                       # dir90 ETA_WRITE
ALPHA = 1.0


def stats(model, st, chunks, measure_from=0):
    """在工作点跑完 `chunks`，逐层收集：‖h̄‖（注入前残差范数）、‖m‖（注入范数）、‖k‖²。

    `m` 由 `read` 产生且**与 γ 无关**（`read` 只用 `Wq`/`W`/`Wo`），故 γ=0 下测得的 `‖m‖`
    就是任意 γ 下的 `‖m‖` —— 这一点由 `S135-2` 的断言顺带核验。
    """
    hn, mn, ksq, cnt = {}, {}, {}, 0
    for i, ids in enumerate(chunks):
        model(input_ids=ids.to(D90.DEV))
        if i < measure_from:
            continue
        cnt += 1
        for li, m in st.mems.items():
            hs = st._hs_in[li]
            hf = hs.reshape(-1, hs.shape[-1])
            # 逐 token 范数，再对 token 取均值 —— 与卡片的「残差范数均值」同义
            v = hf.norm(dim=-1)
            hn.setdefault(li, []).append(float(v.mean()))
            if m.injection is not None:
                mf = m.injection.reshape(-1, m.injection.shape[-1])
                mn.setdefault(li, []).append(float(mf.norm(dim=-1).mean()))
            if m.last_k_sq is not None:
                ksq.setdefault(li, []).append(float(m.last_k_sq))
    out = {}
    for li in st.mems:
        h = hn.get(li, [])
        mm = mn.get(li, [])
        kk = ksq.get(li, [])
        out[li] = {
            "h_norm_mean": sum(h) / len(h) if h else None,
            "m_norm_mean": sum(mm) / len(mm) if mm else None,
            "k_sq_mean": sum(kk) / len(kk) if kk else None,
            "n_h": len(h), "n_m": len(mm), "n_k": len(kk),
        }
    return out, cnt


def fixed_point(tok, model, facts, chunks, iters=4):
    """`γ` 的**不动点**：`γ_{k+1} = ρ·‖h̄(γ_k)‖/‖m̄(γ_k)‖`，逐轮实测并打印。

    ★ 为什么必须迭代（`Cycle 355` 实测）：`γ` 改变注入 ⇒ 改变残差流 ⇒ `‖h̄‖` 与
      `‖k‖`/`W` 随之变 ⇒ `‖m̄‖` 也变。`rev 1.0` 的字面公式只给了**一次**代换，
      没有说 `‖h̄‖` 在哪个 `γ` 下测 —— 本函数把这件事变成可复现的**收敛过程**。
    """
    hist = []
    g = 0.0
    for k in range(iters):
        st = D90.make_stack(gamma=g, seed=hist[0]["seed"] if False else 20261028)
        D90.write_phase(model, st, chunks)
        lay, cnt = stats(model, st, chunks, measure_from=max(0, len(chunks) - 200))
        hbar = sum(d["h_norm_mean"] for d in lay.values()) / len(lay)
        mbar = sum(d["m_norm_mean"] for d in lay.values()) / len(lay)
        ratio = g * mbar / hbar
        g_next = RHO * hbar / mbar
        hist.append({"iter": k, "gamma_in": g, "h_bar": hbar, "m_bar": mbar,
                     "ratio_achieved": ratio, "gamma_next": g_next,
                     "h_by_layer": {str(li): lay[li]["h_norm_mean"] for li in sorted(lay)},
                     "m_by_layer": {str(li): lay[li]["m_norm_mean"] for li in sorted(lay)}})
        print(f"  [fp {k}] γ_in={g:.8f} ‖h̄‖={hbar:.6f} ‖m̄‖={mbar:.6f} "
              f"ratio={ratio:.8f} ⇒ γ_next={g_next:.8f}", flush=True)
        st.remove()
        if abs(g_next - g) / max(abs(g_next), 1e-30) < 1e-6 and k > 0:
            print(f"  [fp] 收敛于 iter {k}", flush=True)
            break
        g = g_next
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261028)
    a = ap.parse_args()

    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    chunks = chunks[: a.blocks]
    print(f"事实 {len(facts)}；块 {len(chunks)}×{D90.CHUNK}；seed={a.seed}", flush=True)

    RES = {"rho": RHO, "e_star": E_STAR, "gamma0": GAMMA0, "eta": ETA,
           "blocks": a.blocks, "seed": a.seed, "layers": {}, "derived": {}}

    # ① 工作点（写入开启、γ=0）：测 ‖h̄‖ / ‖m‖ / ‖k‖²
    st = D90.make_stack(gamma=0.0, seed=a.seed)
    wc = D90.write_phase(model, st, chunks)
    print(f"  write_calls = {wc}", flush=True)
    # ★ 跳过后半段（W 已收敛区），只用最后 200 块统计，与正式轮的读出点一致
    st2 = D90.make_stack(gamma=0.0, seed=a.seed)
    D90.write_phase(model, st2, chunks)
    lay, cnt = stats(model, st2, chunks, measure_from=max(0, len(chunks) - 200))
    RES["layers"] = {str(k): v for k, v in lay.items()}
    RES["measured_blocks"] = (max(0, len(chunks) - 200), len(chunks))
    print(f"  统计窗口 = 最后 {cnt} 块", flush=True)
    for li, d in sorted(lay.items()):
        print(f"  L{li}: ‖h̄‖={d['h_norm_mean']:.6f} ‖m‖={d['m_norm_mean']:.6f} "
              f"E‖k‖²={d['k_sq_mean']:.6f}  n=({d['n_h']},{d['n_m']},{d['n_k']})", flush=True)

    # ② 派生量
    hbar = sum(d["h_norm_mean"] for d in lay.values() if d["h_norm_mean"]) / len(lay)
    mbar = sum(d["m_norm_mean"] for d in lay.values() if d["m_norm_mean"]) / len(lay)
    ks2 = sum(d["k_sq_mean"] for d in lay.values() if d["k_sq_mean"]) / len(lay)
    g_frozen = RHO * hbar / E_STAR              # 卡片 rev 1.0 的字面公式
    g_measured = RHO * hbar / mbar              # 用实测 ‖m‖ 的公式
    RES["derived"] = {
        "h_bar_mean": hbar, "m_bar_mean": mbar, "k_sq_mean": ks2,
        "gamma_frozen_formula": g_frozen,
        "gamma_from_measured_m": g_measured,
        "m_over_estar": mbar / E_STAR,
        "ratio_frozen": g_frozen * mbar / hbar,     # = ρ·‖m‖/e*
        "ratio_measured": g_measured * mbar / hbar,  # = ρ（恒等）
        "ratio_gamma0": GAMMA0 * mbar / hbar,        # 复现锚点，应 ≈ RHO_REPRO
        "omega_at_eta": ETA * ALPHA * ks2,           # S135-3 的 ω
    }
    d = RES["derived"]
    print("\n★ 派生量（全部现算）：", flush=True)
    for k, v in d.items():
        print(f"  {k} = {v!r}", flush=True)
    print(f"\n  ★ 冻结公式是否达成 ρ：ratio_frozen = {d['ratio_frozen']:.6f} vs ρ = {RHO} "
          f"⇒ 相对偏差 {abs(d['ratio_frozen'] - RHO) / RHO:.4f}", flush=True)
    print(f"  ★ ‖m‖/e* = {d['m_over_estar']:.6f}（DIR-134 里恒 1.0，因其 normmatch 强制）", flush=True)
    print(f"  ★ γ=γ0 的比值 = {d['ratio_gamma0']:.3e}（锚点 {RHO_REPRO}）", flush=True)
    print(f"  ★ ω = η·α·E‖k‖² = {d['omega_at_eta']:.6f}（S135-3 要求 <2 且 ≤1.6）", flush=True)

    for s in (st, st2):
        s.remove()

    # ③ γ 的不动点（rev 1.1 的 §4.3 依据）
    print("\n★ γ 不动点迭代：", flush=True)
    fp = fixed_point(tok, model, facts, chunks)
    RES["fixed_point"] = fp
    if fp:
        last = fp[-1]
        RES["derived"]["gamma_star_converged"] = last["gamma_next"]
        RES["derived"]["ratio_at_converged"] = last["gamma_next"] * last["m_bar"] / last["h_bar"]
    (OUT / "probe_env.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  → {OUT / 'probe_env.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())