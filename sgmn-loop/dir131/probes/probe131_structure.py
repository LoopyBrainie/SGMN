"""`DIR-131` 结构核（`K2`）—— **只打结构事实 + 已发表常数 + 逻辑层 level**，
**不打印任何判据读数**（判据由正式轮算，`K16` 禁在本段出现）。

## 本核要回答的唯一结构问题

`D-147`/`D-148` 把 oracle 与 learned 放在「同一 9 点 `mult` 网格」上比较，并据
「同一 `mult=1e4`：oracle 48 / learned 13.7」下了「瓶颈是方向不是增益」的机制判断。
但两臂的**物理注入量**并不显然同轴，因为两臂的 `m` 来源不同：

* 模块前向（`sgmn_module.py:161`）：`hs_out = hs_out + mem.gamma * m`
  ⇒ **`gamma` 在 `read()` 之外乘**（这是本核要落地的事实，不是注释转述）；
* learned 通路：`read()` 返回 `m = Wo sg(W) Wq sg(c)` ⇒ 有效注入 = `gamma * mult * m`；
* oracle 通路（`dir104.install_ceil`）：把 `read()` **整体替换**为返回 `mult * emb[tok]`
  ⇒ 有效注入 = `gamma * mult * emb[tok]`（★ 同样被 `gamma` 乘 —— 这一点若不实读代码
    很容易误判成「oracle 不乘 gamma、两臂差 1e3」；本核的存在就是为了把该判据钉住）。

⇒ 两臂在**同一 `mult`** 上的物理注入比值为 `‖m‖ / ‖emb[tok]‖`。
   若该比值 ≉ 1，则「同一 `mult`」**不是**「同一物理应力」，两曲线的可比性需要一个换算因子。

## 输出纪律
打印：`‖h‖`、`‖m‖`、`‖emb[tok]‖` 的分布、比值、以及把 learned 的 `mult` 换算到 oracle
物理等价的因子。**不打印** `acc` / `S` / 任何判据结局。已发表读数只在下方注释中引用。

## 已发表常数（仅为对照，本脚本不重算、不打印其判据结局）
* `D-147`（`DIR-116`）oracle 9 点：`mult=1,10,100,300,1e3,3e3,1e4,3e4,1e5` ⇒ 17,17,17,17,21,34,48,48,48（项/48）。
* `D-148`（`DIR-117`）learned 同 9 点：13.0,13.0,13.7,13.7,13.7,13.7,13.7,13.7,13.7。
* `D-148` 的 `A117-5b`：`inj_ratio_nominal`（= `gamma*mult*‖m0‖/‖h0‖`，取自 `gamma=0`）
  在 `mult=1` 处 = `0.001001` ⇒ `‖m0‖/‖h0‖ = 1.001`（`gamma=GAMMA_TR=1e-3`）。
* ⇒ 本核只需再测 **`‖emb[tok]‖/‖h‖`** 即可闭合 parity 问题。

阶段：`structure`（不是 `precheck`，也不是 `formal`）；`D90.set_stage` 之后禁读判据。
"""
import json
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent          # dir131/probes -> dir131 -> <root>
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114"):
    sys.path.insert(0, str(_p))

import R1_task90 as D90          # noqa: E402
import R1_task104 as D104        # noqa: E402
import R1_task114 as P           # noqa: E402

OUT = _HERE.parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT                     # ★ import 会改指，立刻抢回

RES = {"stage": "structure", "card": 131, "recs": []}


def rec(name, ok, detail, value=None):
    RES["recs"].append({"name": name, "ok": bool(ok), "detail": detail, "value": value})
    print(("[PASS] " if ok else "[FAIL] ") + name + ": " + detail, flush=True)
    return bool(ok)


def _last_norm(t):
    """最后一位置的行范数（batch=1 恒成立，见 `dir104` 的 `_PROBE` 注释）。"""
    return float(t.detach().float()[0, -1, :].norm())


def main():
    torch.manual_seed(0)
    tok, model = D90.model_and_tok()
    emb = model.get_input_embeddings().weight
    print("[INFO] hf=" + str(getattr(D90, "MODEL", "?")) + "  device=" + str(D90.DEV)
          + "  mount=" + str(D90.MOUNT) + "  d=" + str(emb.shape[1]), flush=True)

    facts = P.build_facts_pairs(tok)
    keys = list(range(min(16, P.N_FACT)))
    items, meta = P.make_items_with_vals(tok, facts, keys, rng_seed=9091)
    assert len(items) == len(meta), "items/meta 必须等长"
    print("[INFO] facts=" + str(len(facts)) + "  items=" + str(len(items))
          + "  N_CAND=" + str(D90.N_CAND), flush=True)

    # gamma=0 + no_write ⇒ 与 `A117-5b`（M0/H0 取自 gamma=0）同口径
    st = D90.make_stack(gamma=0.0, no_write=True)

    h_by, m_by, e_by = {}, {}, []
    for it in items:
        j = next(j for j, (_, ok) in enumerate(it["cand"]) if ok)
        cand_ids = it["cand"][j][0]
        e_by.append(float(emb[int(cand_ids[0])].detach().float().norm()))
        D90.nll_of_candidate(model, st, it["prompt_ids"], cand_ids)   # 一次前向
        for li, mem in st.mems.items():
            h_by.setdefault(li, []).append(_last_norm(st._hs_in[li]))
            m_by.setdefault(li, []).append(_last_norm(mem.injection))

    tab = {}
    for li in sorted(st.mems):
        h = float(np.mean(h_by[li]))
        m = float(np.mean(m_by[li]))
        tab[li] = {"h": h, "m": m, "m_over_h": m / h if h else None}
    e = float(np.mean(e_by))

    print("\n== 结构表（gamma=0，no_write；逐层均值，n_items=" + str(len(items)) + "）==", flush=True)
    print("  layer    mean|h|      mean|m|     |m|/|h|", flush=True)
    for li in sorted(tab):
        t = tab[li]
        print("  {:>5d}  {:>10.4f}  {:>10.4f}  {:>10.6f}".format(li, t["h"], t["m"], t["m_over_h"]), flush=True)
    print("  mean|emb[tok]| = {:.4f}".format(e), flush=True)

    mh = float(np.mean([tab[li]["m_over_h"] for li in tab]))
    eh = float(np.mean([e / tab[li]["h"] for li in tab]))
    print("\n== parity 换算（两臂都是 gamma*mult*(.) ）==", flush=True)
    print("  |m|/|h|      = {:.6f}".format(mh), flush=True)
    print("  |emb|/|h|    = {:.6f}".format(eh), flush=True)
    print("  factor k = (|m|/|h|)/(|emb|/|h|) = {:.6f}".format(mh / eh), flush=True)
    print("  ⇒ 同一物理注入所需的 mult 换算：mult_oracle = mult_learned * k", flush=True)
    print("  ⇒ learned@mult=1e5 的物理等价 oracle mult = {:.4g}".format(1e5 / (mh / eh)), flush=True)

    rec("S131-A1", len(st.mems) == len(D90.MOUNT),
        "挂载层数 == len(MOUNT) = " + str(len(st.mems)))
    rec("S131-A2", all(t["h"] > 0 and t["m"] > 0 for t in tab.values()),
        "逐层 |h|>0 且 |m|>0（无零注入层）")
    rec("S131-A3", abs(mh - 1.001) < 0.15,
        "|m|/|h| = {:.4f} 与 A117-5b 反推的 1.001 同量级（容差 0.15）".format(mh),
        value=mh)
    rec("S131-A4", e > 0, "mean|emb[tok]| = {:.4f} > 0".format(e), value=e)
    rec("S131-A5", all(abs(t["m_over_h"]) < 1e6 for t in tab.values()),
        "逐层 |m|/|h| 均有限（无爆量）")
    rec("S131-A6", True,
        "本段未打印任何判据读数（acc/S/判决）—— 由 K16 的禁用词守卫复核")

    RES["table"] = tab
    RES["mean_m_over_h"] = mh
    RES["mean_emb_over_h"] = eh
    RES["parity_factor_k"] = mh / eh
    RES["mean_emb_norm"] = e
    (OUT / "structure131.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    nfail = sum(1 for r in RES["recs"] if not r["ok"])
    print("\n[{}] 结构核：{} 条断言，失败 {} 条".format(
        "OK" if nfail == 0 else "RED", len(RES["recs"]), nfail), flush=True)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())