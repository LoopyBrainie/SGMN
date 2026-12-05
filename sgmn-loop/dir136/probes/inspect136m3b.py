# -*- coding: utf-8 -*-
"""`P136-0M3b` 步①：**只读**检视 `D-172` 已归档的逐写读数，为新卡取材。
不写任何文件、不改任何行为、不落 `out/`。"""
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
SEEDS = (20261028, 20261029, 20261030)


def main():
    doc = json.loads((OUT / ("p136m3_seed%d.json" % SEEDS[0])).read_text(encoding="utf-8"))
    print("== 顶层 keys ==", sorted(doc.keys()))
    arms = {a["arm"]: a for a in doc["arms"]}
    print("== 臂 ==", sorted(arms.keys()))
    b = arms["B"]
    print("\n== B 臂 rec keys ==")
    for k in sorted(b.keys()):
        v = b[k]
        print("   %-18s %s" % (k, (type(v).__name__ + "[%d]" % len(v)) if isinstance(v, list) else type(v).__name__))
    print("\n== 逐写序列（前 8）==")
    for key in ("neg_over_pos", "rho_trace", "s_trace", "p_trace", "pos_trace", "neg_trace",
                "nU0_trace", "nV0_trace", "gain_trace", "ktV_trace", "na_trace"):
        if key in b and isinstance(b[key], list):
            print("   %-14s %s" % (key, b[key][:8]))
    print("\n== 三 seed 的 neg_over_pos 前 8（判过零步是否同位置）==")
    for s in SEEDS:
        d2 = json.loads((OUT / ("p136m3_seed%d.json" % s)).read_text(encoding="utf-8"))
        r = {a["arm"]: a for a in d2["arms"]}["B"]
        print("   S%d %s" % (s, [None if x is None else round(x, 4) for x in (r.get("neg_over_pos") or [])[:8]]))
        print("        rho %s" % [(i, ("%.4g" % v) if v else None) for i, v in (r.get("rho_trace") or [])[:8]])


if __name__ == "__main__":
    main()