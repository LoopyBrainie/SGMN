#!/usr/bin/env python3
"""DIR-134 探针：三个 seed 是否真的让 `W` / `Wq` 不同？

★★ 为什么必须查：正式轮 9 格的读数显示**同一臂的三个 seed 逐位相同**
   （`A` 全 16、`B` 全 19、`C` 全 24，7 个 `mult` 点亦全同）。这有两种解释：
   ① 稳健性（不同 `W` 但闭式 `M` 的读数一致）；
   ② `seed` 没进到 `W` ⇒ 三个 seed 实际是**同一格复制三次**，
      那样 `§7` 功效表里 `K=3` 的**独立性**假设就不成立、3-seed 均值也不是独立重复。
   ⇒ 只有实测能分开这两种解释。本探针**只读**装置，不改任何状态、不判定。
"""

import hashlib
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "dir90", _ROOT / "dir104", _ROOT / "dir115", _ROOT / "dir117"):
    sys.path.insert(0, str(_p))

import R1_task90 as D90        # noqa: E402
import R1_task117 as P117      # noqa: E402


def md5(t):
    return hashlib.sha256(np.ascontiguousarray(
        t.detach().float().cpu().numpy()).tobytes()).hexdigest()[:12]


def main():
    print("=== DIR-134 探针：seed 是否进入 W ===", flush=True)
    rows = {}
    for s in P117.SEEDS:
        st = D90.make_stack(gamma=P117.GAMMA_TR, no_write=True, seed=s)
        try:
            LAy = sorted(st.mems)
            per = {}
            for li in LAy:
                m = st.mems[li]
                per[li] = {"W": md5(D90.W_of(m)), "Wq": md5(m.Wq),
                           "Wo": md5(m.Wo), "W0": md5(m.W0)}
            rows[s] = {"LAy": LAy, "per": per}
            print(f"  seed {s} · LAy={LAy}", flush=True)
            for li in LAy:
                d = per[li]
                print(f"     L{li}: W={d['W']} Wq={d['Wq']} Wo={d['Wo']} W0={d['W0']}",
                      flush=True)
        finally:
            st.remove()

    print("\n=== 两两对比（同层）===", flush=True)
    seeds = list(rows)
    LAy = rows[seeds[0]]["LAy"]
    any_diff = False
    for li in LAy:
        for a in range(len(seeds)):
            for b in range(a + 1, len(seeds)):
                sa, sb = seeds[a], seeds[b]
                da, db = rows[sa]["per"][li], rows[sb]["per"][li]
                sameW = da["W"] == db["W"]
                sameWq = da["Wq"] == db["Wq"]
                sameW0 = da["W0"] == db["W0"]
                any_diff |= (not sameW) or (not sameWq)
                print(f"  L{li} {sa} vs {sb}: W同={sameW} Wq同={sameWq} W0同={sameW0}",
                      flush=True)
    print(f"\n★ 结论：{'种子确实改变了 W/Wq（独立重复成立）' if any_diff else '★★★ 种子未改变 W/Wq ⇒ 三 seed 实为同一格复制'}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
