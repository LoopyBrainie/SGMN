#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`P136-0M3c` 读数整理 —— **只读**三个 seed 的 JSON，打印三个窗口下的范数赛跑。

★ 存在理由：`DEF-136M3c-001`（判据窗口未在卡片中冻结）与 `DEF-136M3c-002`
（`F3` 的 `|f-fp| <= 1` 在 `fp=3` 的小整数上几乎必然命中）。
本文件把三个窗口**并列**打印，**不改变任何判决** —— 判决仍取
`probe136m3c_factor.py --agg` 的预注册输出（`C136M3c-DIRECTION`，主假设未确认）。
"""
import json
import pathlib
import sys

OUT = pathlib.Path("/home/ec2-user/sgmn-loop/dir136/out")
SEEDS = [20261028, 20261029, 20261030]


def _wins(vals, lo, hi):
    w = [v for v in vals[lo:hi + 1] if v is not None and v > 0]
    if not w:
        return None, None
    return min(w), max(w)


def main():
    for s in SEEDS:
        doc = json.loads((OUT / ("p136m3c_seed%d.json" % s)).read_text(encoding="utf-8"))
        B = [a for a in doc["arms"] if a["arm"] == "B"][0]
        tr = B["trace"]
        fp = B["fp"]
        print("== seed %d ==  fp=%s fa=%s  n_trace=%d" % (s, fp, B["fa"], len(tr)))
        print("   i  L    A             Te         TD         Tm         R=Te+TD    R/m     TD/Tm")
        for i, r in enumerate(tr):
            R = r["Te"] + r["TD"]
            print("  %2d %2d %-12.4g %-10.4g %-10.4g %-10.4g %-10.4g %-7.3g %-7.3g"
                  % (i, r["layer"], r["p_alpha"], r["Te"], r["TD"], r["Tm"], R,
                     (R / r["Tm"]) if r["Tm"] > 0 else float("nan"),
                     (r["TD"] / r["Tm"]) if r["Tm"] > 0 else float("nan")))
        # 三个窗口（只报告，不改判决）
        Te = [r["Te"] for r in tr]
        TD = [r["TD"] for r in tr]
        Tm = [r["Tm"] for r in tr]
        R = [p + q for p, q in zip(Te, TD)]
        print("   窗口对比（min,max 与 max/min）:")
        for nm, hi in (("全 12 写（预注册代码所取）", len(tr) - 1),
                       ("前 6 写（= D-173 已发布窗）", 5),
                       ("过零局部 0..fp", fp)):
            rn, rx = _wins(R, 0, hi)
            mn, mx = _wins(Tm, 0, hi)
            print("     %-30s R:%s..%s (x%s)   Tm:%s..%s (x%s)"
                  % (nm,
                     ("%.3g" % rn) if rn else "-", ("%.3g" % rx) if rx else "-",
                     ("%.3g" % (rx / rn)) if (rn and rx) else "-",
                     ("%.3g" % mn) if mn else "-", ("%.3g" % mx) if mx else "-",
                     ("%.3g" % (mx / mn)) if (mn and mx) else "-"))
        # 过零那一步：谁涨得最快（逐写，不混层时也报）
        if fp is not None and fp >= 1 and fp < len(tr):
            b, a = tr[fp - 1], tr[fp]
            print("   过零步 %d->%d 的逐项倍数: Te x%.3g  TD x%.3g  Tm x%.3g   (层 %d->%d)"
                  % (fp - 1, fp,
                     (a["Te"] / b["Te"]) if b["Te"] else float("nan"),
                     (a["TD"] / b["TD"]) if b["TD"] else float("nan"),
                     (a["Tm"] / b["Tm"]) if b["Tm"] else float("nan"),
                     b["layer"], a["layer"]))
        print()


if __name__ == "__main__":
    sys.exit(main())