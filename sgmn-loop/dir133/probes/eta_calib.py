#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`DIR-133` 开卡前结构核的**阻塞性**前置：`eta` 标定探针（不是正式轮）。

## 为什么必须做这一步（不得跳过直接写卡）

`D-163`（`DIR-132`）实测：在**继承的** `eta=3e-5`（`D90.ETA_WRITE`）下，臂 ON 的 `W`
在 **13–15 步**内溢出（`Wrel_max=[inf, 2713.33, inf]`、`train_diverged=True`）。

但归档里对同一装置的**线性估计**说的是「稳」：
`D-107` §④ 给出 `eta*_lin ≈ 2/(alpha*||k||^2) ≈ 4.5e-4`，而 `D120` 实测 `E||k||^2=3602.4`
⇒ 在 `eta=3e-5` 时 `eta*alpha*||k||^2 ≈ 0.108`，**远低于 2**。
更直接：`D-107` 的 `FULL` 对照臂（`use_factorized=False`，**就是本装置这一支**）
在 `eta=1e-4` 与 `3e-4` **全 600 块有限** —— 而 `3e-4` 是 `ETA_WRITE` 的 **10 倍**。

⇒ **归档内部不自洽**（不是一个能靠「读文档」解决的矛盾）。因此 `DIR-133` 的 `eta`
**不得**从 `D-107` 继承、也**不得**手写（`K20`）——必须在**本装置、本数据、本训练路径**下实测。
本探针只做这件事：扫 `eta` 找 `W` 不发散的区间，并把「边界是否随 `eta*||k||^2` 不变」一并读出来
（若不变 ⇒ `D-107` 的不变量在本装置也成立；若变 ⇒ `D-107` 的结论不跨装置）。

## 制度逐字一致（不重写训练循环）

直接 `import R1_task132` 并调用它的 `train_ce_writable` —— 与 `D-163` 的臂 ON **同一函数**，
故「两趟前向」「Adam 只持读参数」「CE 损失」「clip」「发散检查」全部与归档逐字相同，
本探针**只把 `eta` 换掉**（`m.eta` 是实例属性，可在建栈后逐个设定）。

## 守卫（`DEF-92R-04`：新因子的每个水平都要送进每一条承重守卫）

- `C1` `eta=0` ⇒ `W` 逐位不变 + 全有限 —— **负向对照**：区分「稳」与「根本没动」
  （`A92-20''` 的教训；`D-132` 的假「稳定」正是因为 `no_write=True` 让 `W` 永不变）。
- `C2` 最高档必须发散 —— 证明扫描**真的够到了**失稳边界，否则「全稳」可能只是没扫够。
- `C3` 每个 `eta>0` 档 `wcΔ>0` —— 写入真的发生（`S132-11` 的教训）。
- `C4` `n_steps` 对 `eta` 单调**不减**（`eta` 越大越早死）—— 否则读数不可信。
- `C5` `||k||^2` 用 **`eta=0` 建栈**标定（`k` 只依赖 `h` 与 `P_k`、与 `W` 无关 ⇒ 不发散而 `k` 精确；
  `A92-19''` 的首版用 40 块写入测，40 块内已发散 ⇒ `||k||^2=nan`）。

用法（trainer 上）：`/opt/pytorch/bin/python dir133/probes/eta_calib.py`
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time

_HERE = pathlib.Path(__file__).resolve().parent          # dir133/probes
_D133 = _HERE.parent                                     # dir133
_ROOT = _D133.parent                                     # sgmn-loop
for _p in (_ROOT, _ROOT / "dir131", _ROOT / "dir132", _ROOT / "dir133"):
    sys.path.insert(0, str(_p))

import torch                                             # noqa: E402

import R1_task132 as T132                                # noqa: E402

D90 = T132.D90
P117 = T132.P117

OUT = _D133 / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                                            # ★ 抢回 OUT（import 把它指到 dir132/out）

# ---------------------------------------------------------------- 探针刻度
# ★ 必须横跨 `ETA_WRITE=3e-5` 且**两侧都留 ≥3 档**（否则「边界在 3e-5 附近」不可判）。
ETA_GRID = (0.0, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
PROBE_DOSE = 60          # ★ 见 docstring：60 步足以**定位边界**，但**不足以证明某档在 600 步内稳**
# ★★ 用法：
#   `eta_calib.py`                      ⇒ 全网格 × 60 步（定位边界）
#   `eta_calib.py 600 1e-6,1e-5`        ⇒ 只跑指定档 × 600 步（**正式轮剂量下的确认**）
#   理由：发散是**突变**（`D-107`③：`N*=17/6/5` 块、饱和后一步突跳）⇒ 60 步全有限
#   **不等于** 600 步全有限。正式轮用哪档，就必须先在该档的 600 步上确认。
if len(sys.argv) > 1:
    PROBE_DOSE = int(float(sys.argv[1]))
if len(sys.argv) > 2:
    ETA_GRID = tuple(float(x) for x in sys.argv[2].split(","))
PROBE_SEED = 20271126    # 与 D-163 的第一个 seed 相同 ⇒ 可直接与归档对读
EPS = 1e-12


def _md5(t: "torch.Tensor") -> str:
    import hashlib
    return hashlib.md5(
        t.detach().float().cpu().numpy().tobytes()).hexdigest()[:12]


def wrel_max(st, W0):
    """逐层 ||W-W0||/||W0|| 的最大值；任一层非有限 ⇒ inf（与 D-132 同口径）。"""
    worst = 0.0
    per = {}
    for li, m in st.mems.items():
        Wn = D90.W_of(m)
        den = float(W0[li].norm())
        if not bool(torch.isfinite(Wn).all()):
            per[li] = float("inf")
            worst = float("inf")
            continue
        v = float((Wn - W0[li]).norm()) / den if den > 0 else float("inf")
        per[li] = v
        worst = max(worst, v)
    return worst, per


def calib_ksq(model, tok, facts, tr):
    """`C5`：用 `eta=0` 建栈标定 `E||k||^2`（`k` 与 `W` 无关 ⇒ 不发散）。"""
    st = D90.make_stack(gamma=T132.GAMMA_TR, no_write=False, seed=PROBE_SEED)
    for m in st.mems.values():
        m.eta = 0.0                      # ★ 只标定 k，不让 W 动
    ki = tr[0]                                   # ★ `tr` 是 list（make_batches 直接迭代它）
    prompt_ids = facts[ki]["prompt_ids"]
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=D90.DEV)
    with torch.no_grad():
        # ★ 必须**多次**前向：`write()` 在 `prev_hs is None` 时（首个时间步）直接 return，
        #   而 `prev_hs` 由 hook 在 write **之后** 的 `cache()` 写入 ⇒ 首次前向不产生 `last_k_sq`。
        #   跑 4 次取最后一次（`k` 只依赖 `h`/`P_k`，与 `W` 无关 ⇒ `eta=0` 也不影响）。
        for _ in range(4):
            model(input_ids=seq)
    _raw = {li: getattr(m, "last_k_sq", None) for li, m in st.mems.items()}
    per = {li: (float(v) if v is not None else float("nan")) for li, v in _raw.items()}
    st.remove()                       # ★★ 必须摘 hook：否则本栈的 write() 会在后续每一档
                                      #    前向里继续跑，与在役栈同时 copy_ 同一个 Wfull ⇒
                                      #    版本号双跳 ⇒ `version 5; expected 4`（本轮实锤）
    ksq = [v for v in per.values() if math.isfinite(v)]
    return (sum(ksq) / len(ksq) if ksq else float("nan")), per


def one_level(model, tok, facts, tr, eta):
    """一个 `eta` 档：与 `D-163` 臂 ON 完全同一训练器，只换 `eta`。"""
    t0 = time.time()
    st = D90.make_stack(gamma=T132.GAMMA_TR, no_write=False, seed=PROBE_SEED)
    for m in st.mems.values():
        m.eta = float(eta)
    W0 = {li: D90.W_of(m).detach().clone() for li, m in st.mems.items()}
    wmd5_0 = {li: _md5(D90.W_of(m)) for li, m in st.mems.items()}
    wc0 = sum(m.write_calls for m in st.mems.values())
    rng = random.Random(1000 + PROBE_SEED % 100)
    losses, viol, diverged, _gt = T132.train_ce_writable(
        model, st, tok, facts, tr, rng, PROBE_DOSE)
    wc1 = sum(m.write_calls for m in st.mems.values())
    wrel, per = wrel_max(st, W0)
    st.remove()                       # ★★ 同上：逐档必须摘 hook，否则下一档双写（版本号双跳）
    wmd5_1 = {li: _md5(D90.W_of(m)) for li, m in st.mems.items()}
    return {
        "eta": float(eta),
        "n_steps": len(losses),
        "diverged": bool(diverged),
        "wrel_max": wrel,
        "wrel_per_layer": per,
        "wc_delta": int(wc1 - wc0),
        "bitwise_unchanged": bool(all(wmd5_0[li] == wmd5_1[li] for li in wmd5_0)),
        "viol": int(viol),
        "sec": round(time.time() - t0, 1),
    }


def main() -> int:
    print("=== DIR-133 eta 标定探针（开卡前结构核；非正式轮）===", flush=True)
    print(f"ETA_GRID={list(ETA_GRID)}  PROBE_DOSE={PROBE_DOSE}  seed={PROBE_SEED}", flush=True)
    tok, model = D90.model_and_tok()
    facts, parts, csf, IT = P117.ground(tok)
    it = IT["SPLIT"]
    tr = it["tr"]
    print(f"训练键 {len(tr)} 条 · 归档 ETA_WRITE={D90.ETA_WRITE} · "
          f"alpha={D90.ALPHA} · lam={D90.LAM}", flush=True)

    ksq_mean, ksq_per = calib_ksq(model, tok, facts, tr)
    print(f"\n[C5] eta=0 建栈标定 ||k||^2：均值={ksq_mean:.1f}  逐层={ksq_per}", flush=True)

    rows = []
    for eta in ETA_GRID:
        r = one_level(model, tok, facts, tr, eta)
        r["omega"] = (r["eta"] * ksq_mean) if math.isfinite(ksq_mean) else float("nan")
        rows.append(r)
        print(f"  eta={eta:<9g} n_steps={r['n_steps']:>3} div={str(r['diverged']):>5} "
              f"wrel={r['wrel_max']:<12.4g} wcΔ={r['wc_delta']:>4} "
              f"bitwise_unch={r['bitwise_unchanged']} {r['sec']}s", flush=True)

    # ------------------------------------------------------------ 守卫
    g = []
    zero = next(x for x in rows if x["eta"] == 0.0)
    pos = [x for x in rows if x["eta"] > 0]
    top = rows[-1]

    g.append(("C1", bool(zero["bitwise_unchanged"] and math.isfinite(zero["wrel_max"])
                         and zero["wrel_max"] == 0.0 and not zero["diverged"]),
              f"eta=0: bitwise={zero['bitwise_unchanged']} wrel={zero['wrel_max']} "
              f"div={zero['diverged']}（负向对照：区分「稳」与「根本没动」）"))
    g.append(("C2", bool(top["diverged"] or not math.isfinite(top["wrel_max"])),
              f"最高档 eta={top['eta']:g}: div={top['diverged']} wrel={top['wrel_max']}"))
    bad_wc = [x["eta"] for x in pos if x["wc_delta"] <= 0]
    g.append(("C3", not bad_wc, f"eta>0 全部 wcΔ>0 ? {'是' if not bad_wc else f'否，见 {bad_wc}'}"))
    mono = all(pos[i]["n_steps"] >= pos[i + 1]["n_steps"] for i in range(len(pos) - 1))
    g.append(("C4", mono, "n_steps 对 eta 单调不减 ? "
              + ("是" if mono else "否：" + str([(x["eta"], x["n_steps"]) for x in pos]))))
    g.append(("C5", bool(math.isfinite(ksq_mean) and ksq_mean > 0),
              f"||k||^2={ksq_mean:.1f}（eta=0 建栈；A92-19'' 的教训）"))

    print("\n=== 守卫 ===", flush=True)
    allok = True
    for name, ok, detail in g:
        print(f"  {'✓' if ok else '✗✗'} {name}: {detail}", flush=True)
        allok &= bool(ok)

    # 稳定区 = 从 0 起连续「全有限且未发散」的最高档
    stable_max = 0.0
    for x in rows:
        if math.isfinite(x["wrel_max"]) and not x["diverged"]:
            stable_max = x["eta"]
        else:
            break
    first_bad = next((x for x in rows if x["diverged"] or not math.isfinite(x["wrel_max"])), None)
    # 边界是否随 omega=eta*||k||^2 不变（D-107 的不变量）
    inv = {
        "omega_at_last_stable": (stable_max * ksq_mean) if math.isfinite(ksq_mean) else None,
        "omega_at_first_bad": (first_bad["omega"] if first_bad else None),
        "eta_star_lin_D107": (2.0 / (D90.ALPHA * ksq_mean)) if math.isfinite(ksq_mean) else None,
    }

    res = {
        "probe": "eta_calib", "dir": "DIR-133", "kind": "prefreeze-calibration",
        "not_a_formal_round": True,
        "device": {"factorized": False, "alpha": D90.ALPHA, "lam": D90.LAM,
                   "mount": list(D90.MOUNT), "eta_write_archived": D90.ETA_WRITE,
                   "gamma_tr": T132.GAMMA_TR, "dose_probe": PROBE_DOSE,
                   "trainer_fn": "R1_task132.train_ce_writable（与 D-163 臂 ON 同一函数）"},
        "seed": PROBE_SEED,
        "n_train_keys": len(tr),
        "ksq_mean": ksq_mean, "ksq_per_layer": ksq_per,
        "rows": rows, "guards": [{"name": n, "ok": bool(o), "detail": d} for n, o, d in g],
        "guards_all_ok": bool(allok),
        "stable_max_eta": stable_max,
        "first_unstable": first_bad,
        "invariant_check": inv,
    }
    (OUT / "eta_calib.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n★ 稳定区上限 eta = {stable_max:g}（首个不稳档 = "
          f"{first_bad['eta'] if first_bad else '无'}）", flush=True)
    print(f"★ omega=eta*||k||^2：稳定上限处 {inv['omega_at_last_stable']} · "
          f"首个不稳处 {inv['omega_at_first_bad']} · "
          f"D-107 线性界 {inv['eta_star_lin_D107']}", flush=True)
    print(f"产物 {OUT / 'eta_calib.json'}", flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())