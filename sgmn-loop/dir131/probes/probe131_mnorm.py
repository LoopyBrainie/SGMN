#!/usr/bin/env python3
"""DIR-131 探针：`||m_l(t)||` 到底是 15 还是 2e3？

为什么需要它：卡片 `rev 1.1` §1.3 的 parity 算术（`k_l = ||m||/||emb|| ≈ 33.6/36.7/45.3`）
全部建立在归档 `dir116/out/premise116.json` 的 `m_norm_untrained[*].m_norm_mean`
= (14.291015625 / 15.590863704681396 / 19.275343894958496) 之上。
而 `R1_task131.py` 在评测时实测 `||m||` 的区间是 **[2.2e3, 3.8e5]** —— 差 **≥140 倍**。
两者不可能同时是「`m` 在 d_model 上的范数」。本探针把这个量**单独**测一遍：
**未训练栈**、三种口径（全位置 min/max、末位均值、逐层），并列出同层的 `||h||`。

★ 只打印**结构量**（范数），不打印任何 `acc`/判据读数 ⇒ 与卡片的阶段纪律相容。
★ 若末位均值 ≈ 15.6 ⇒ 归档对，我的区间在比别的位置/对象 ⇒ §1.3 无需更正。
★ 若末位均值 ≈ 2e3  ⇒ 归档错，`k_l` 不成立 ⇒ 须开 `rev 1.2` 撤回 §1.3 的算术
  （★ 但**判据不受影响**：`normmatch` 把 `||m_hat||` 直接钉成 `e*`，与 `||m||` 的量级无关）。
"""

import json
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_D131 = _HERE.parent
_ROOT = _D131.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir114",
           _ROOT / "dir115", _ROOT / "dir117", str(_D131)):
    sys.path.insert(0, str(_p))

import R1_task117 as P117          # noqa: E402

D90 = P117.D90

OUT = _D131 / "out"
OUT.mkdir(parents=True, exist_ok=True)
D90.OUT = OUT

ARCH = _ROOT / "dir116" / "out" / "premise116.json"
RECS = []


def rec(name, detail):
    RECS.append({"name": name, "detail": str(detail)})
    print(f"  [{name}] {detail}", flush=True)


def main():
    tok, model = D90.model_and_tok()
    facts, parts, csf, IT = P117.ground(tok)
    it = IT["SPLIT"]
    items = it["items_ev"][:8]

    st = D90.make_stack(gamma=P117.GAMMA_TR, no_write=True, seed=P117.SEEDS[0])
    try:
        for _li, mem in st.mems.items():
            if not hasattr(mem, "_orig_read"):
                mem._orig_read = mem.read
            mem.read = mem._orig_read

        # 逐层累积：末位范数、全位置范数、末位 h 范数
        acc = {li: {"last": [], "all_min": [], "all_max": [], "h_last": []}
               for li in st.mems}
        for itm in items:
            ids = itm["cand"][0][0]
            P_len = len(itm["prompt_ids"])
            seq = torch.tensor([list(itm["prompt_ids"]) + list(ids)],
                               dtype=torch.long, device=D90.DEV)
            grabbed = {}

            def mk(li, mem):
                def read(hs_in, drop_sg=False):
                    m = mem._orig_read(hs_in, drop_sg)
                    n = m.norm(dim=-1)
                    grabbed[li] = (n, hs_in.norm(dim=-1))
                    return m
                return read

            for li, mem in st.mems.items():
                mem.read = mk(li, mem)
            try:
                model(input_ids=seq)
            finally:
                for li, mem in st.mems.items():
                    mem.read = mem._orig_read
            for li, (n, hn) in grabbed.items():
                acc[li]["last"].append(float(n[0, P_len - 1]))
                acc[li]["all_min"].append(float(n.min()))
                acc[li]["all_max"].append(float(n.max()))
                acc[li]["h_last"].append(float(hn[0, P_len - 1]))
    finally:
        st.remove()

    arch = {}
    if ARCH.exists():
        arch = json.loads(ARCH.read_text(encoding="utf-8")).get("m_norm_untrained", {})

    res = {"device": {}, "archived": arch, "recs": RECS}
    for li in sorted(acc):
        a = acc[li]
        key = f"L{li}"
        row = {
            "last_mean": float(np.mean(a["last"])),
            "last_min": float(np.min(a["last"])),
            "last_max": float(np.max(a["last"])),
            "all_min": float(np.min(a["all_min"])),
            "all_max": float(np.max(a["all_max"])),
            "h_last_mean": float(np.mean(a["h_last"])),
            "archived_m_norm_mean": arch.get(key, {}).get("m_norm_mean"),
            "archived_h_norm_mean": arch.get(key, {}).get("h_norm_mean"),
        }
        ratio = (row["last_mean"] / row["archived_m_norm_mean"]
                 if row["archived_m_norm_mean"] else None)
        row["ratio_measured_over_archived"] = ratio
        res["device"][key] = row
        rec(f"L{li}", f"末位 mean={row['last_mean']:.4f}（归档 "
                      f"{row['archived_m_norm_mean']}）⇒ 比值="
                      f"{'n/a' if ratio is None else f'{ratio:.3f}'}；"
                      f"末位 h mean={row['h_last_mean']:.4f}"
                      f"（归档 h {row['archived_h_norm_mean']}）；"
                      f"全位置 [{row['all_min']:.4f}, {row['all_max']:.4f}]")

    # 判读（只报关系，不下判据）
    ratios = [v["ratio_measured_over_archived"] for v in res["device"].values()
              if v["ratio_measured_over_archived"] is not None]
    if ratios:
        agree = all(0.5 < r < 2.0 for r in ratios)
        rec("VERDICT-STRUCT",
            f"{'归档与实测同量级 ⇒ §1.3 无需更正' if agree else '归档与实测差 ≥2 倍 ⇒ 归档常数不成立'}"
            f"；比值={[round(r, 2) for r in ratios]}")

    (OUT / "probe131_mnorm.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n★ 产物：{OUT / 'probe131_mnorm.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())