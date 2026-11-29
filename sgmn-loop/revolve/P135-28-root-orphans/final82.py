import json, glob, numpy as np
O = "/home/ec2-user/sgmn-loop/dir82/out/"
cells = {}
for f in glob.glob(O + "cell_*.json"):
    d = json.load(open(f))
    if not d.get("stage"):
        # gt30b.py 的补充格：无 label/stage，按 by_etawarm 归一到统一形状
        rows = d.get("by_etawarm") or {}
        if rows:
            k0 = sorted(rows)[0]
            d = dict(d, label="G_%s_g%g" % (d["mode"], d["gamma"]), stage="done",
                     rho_raw_2e3=rows[k0]["rho_raw"], rho_qr_2e3=rows[k0]["rho_qr"],
                     rule="fp_supp", supp=True)
    if d.get("stage") == "done":
        cells[d["label"]] = d
GAM = [3.0, 10.0, 20.0, 30.0]


def gm(mode, g):
    return cells["G_%s_g%g" % (mode, g)]


def im(mode, i):
    return cells["I_%s_i%g" % (mode, i)]


def spread(v):
    v = np.array(v, float)
    return float((v.max() - v.min()) / v.mean())


def pexp(g, v):
    """指数 p = -slope(ln v vs ln g)（卡 §3 的 p，恒取正）。"""
    return float(-np.polyfit(np.log(np.array(g, float)), np.log(np.array(v, float)), 1)[0])


out = {}
for mode in ("keys", "target"):
    raw = [gm(mode, g)["rho_raw_2e3"] for g in GAM]
    qr = [gm(mode, g)["rho_qr_2e3"] for g in GAM]
    eta = [gm(mode, g)["eta_th"] for g in GAM]
    out[mode] = dict(rho_raw=raw, rho_qr=qr, eta=eta,
                     ratio_raw=[a / b for a, b in zip(raw, eta)],
                     ratio_qr=[a / b for a, b in zip(qr, eta)],
                     gfix_factor=[b / a for a, b in zip(raw, qr)],
                     spread_ratio_raw=spread([a / b for a, b in zip(raw, eta)]),
                     spread_ratio_qr=spread([a / b for a, b in zip(qr, eta)]),
                     p_raw=pexp(GAM, raw), p_qr=pexp(GAM, qr), p_eta=pexp(GAM, eta),
                     spread_factor=spread([b / a for a, b in zip(raw, qr)]))

tn = max(cells[k]["two_norm_rel"] for k in cells if "two_norm_rel" in cells[k])
lf = max(cells[k]["lmax_fn_rel"] for k in cells if "lmax_fn_rel" in cells[k])
init_res = {}
for mode in ("keys", "target"):
    r = [im(mode, i)["rho_raw_2e3"] for i in (0.01, 0.03, 0.1, 0.3)]
    q = [im(mode, i)["rho_qr_2e3"] for i in (0.01, 0.03, 0.1, 0.3)]
    init_res[mode] = dict(raw=r, qr=q, spread_raw=spread(r), spread_qr=spread(q), maxd=max(q) - min(q))

V = {}
V["c1"] = dict(ok=(tn <= 1e-10), val=tn, thr=1e-10)
V["c1b"] = dict(ok=(init_res["keys"]["spread_qr"] <= 1e-6), val=init_res["keys"]["spread_qr"],
                raw=init_res["keys"]["spread_raw"], thr=1e-6)
V["c1c"] = dict(ok=(init_res["target"]["spread_qr"] <= 1e-6), val=init_res["target"]["spread_qr"],
                raw=init_res["target"]["spread_raw"], thr=1e-6)
V["c2"] = dict(ok=(out["keys"]["spread_ratio_qr"] <= 0.10), val=out["keys"]["spread_ratio_qr"],
               raw=out["keys"]["spread_ratio_raw"], thr=0.10)
V["c3"] = dict(ok=(out["target"]["spread_ratio_qr"] <= 0.10), val=out["target"]["spread_ratio_qr"],
               raw=out["target"]["spread_ratio_raw"], thr=0.10)
V["c4"] = dict(ok=(out["keys"]["p_qr"] >= 1.60), val=out["keys"]["p_qr"], raw=out["keys"]["p_raw"], thr=1.60)
V["c5"] = dict(ok=(out["target"]["p_qr"] >= 1.90), val=out["target"]["p_qr"], raw=out["target"]["p_raw"], thr=1.90)

print("=== 判据总表（修正符号约定：p = -slope）===")
lbl = {"c1": "① 两归一化 相对差 <=1e-10", "c1b": "①b keys init 坍缩 <=1e-6",
       "c1c": "①c target init 坍缩 <=1e-6", "c2": "★② keys ratio 极差 <=10%",
       "c3": "③ target ratio 极差 <=10%", "c4": "④ keys 指数 >=1.60", "c5": "⑤ target 指数 >=1.90"}
for k in ("c1", "c1b", "c1c", "c2", "c3", "c4", "c5"):
    v = V[k]
    extra = ""
    if "raw" in v:
        extra = "  (raw: %s)" % ("%.3e" % v["raw"] if abs(v["raw"]) < 2 else "%.2f%%" % (100 * v["raw"])
                                if k in ("c1b", "c1c") else "%.2f%%" % (100 * v["raw"]) if k in ("c2", "c3") else "%.4f" % v["raw"])
    print("  %-32s %-14s %-5s%s" % (lbl[k], ("%.4e" % v["val"]) if abs(v["val"]) < 2 else "%.2f%%" % (100 * v["val"]) if v["val"] < 2 else "%.4f" % v["val"],
          "PASS" if v["ok"] else "FAIL", extra))
print("\n  函数级 lmax 交叉核对(非冻结判据) = %.3e" % lf)
print("\n=== 机制量：gfix 缩放因子 ===")
for mode in ("keys", "target"):
    f = out[mode]["gfix_factor"]
    print("  %-6s factor=%s  极差=%.2f%%" % (mode, "  ".join("%.4f" % x for x in f), 100 * out[mode]["spread_factor"]))
print("\n=== ρ/η_th ===")
for mode in ("keys", "target"):
    print("  %-6s raw =%s" % (mode, "  ".join("%.4f" % x for x in out[mode]["ratio_raw"])))
    print("  %-6s gfix=%s" % (mode, "  ".join("%.4f" % x for x in out[mode]["ratio_qr"])))
print("\n=== 指数 ===")
for mode in ("keys", "target"):
    print("  %-6s p_raw=%.4f  p_gfix=%.4f   p_eta_th=%.4f" % (mode, out[mode]["p_raw"], out[mode]["p_qr"], out[mode]["p_eta"]))
json.dump(dict(verdict=V, out=out, init=init_res, lmax_fn_rel=lf,
               cells={k: {x: v[x] for x in v if x in ("mode","gamma","init","eta_th","rho_raw_2e3","rho_qr_2e3",
                       "rho_raw_1e8","rho_qr_1e8","two_norm_rel","lmax_fn_rel","o2_spread","warm_steps","gfix")}
                      for k, v in cells.items()}),
          open(O + "DIR82_summary.json", "w"), ensure_ascii=False, indent=1)
print("\n=== 主假设 H82（判据 ②）: %s ===" % ("CONFIRMED" if V["c2"]["ok"] else "FALSIFIED"))
