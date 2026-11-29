import json, glob, math, numpy as np
os_ = "/home/ec2-user/sgmn-loop/dir82/out/"
cells = {}
for f in glob.glob(os_ + "cell_*.json"):
    d = json.load(open(f))
    if d.get("stage") != "done" and not d.get("by_etawarm"):
        continue
    cells[d.get("label") or "G_target_g30"] = d

# target g30 补充格
t30 = cells.get("G_target_g30")
eta30 = t30["eta_th"]; rq30 = t30["by_etawarm"]["0.5"]["rho_qr"]
raw30 = t30["by_etawarm"]["0.5"]["rho_raw"]

def gmv(mode, g):
    return cells["G_%s_g%g" % (mode, g)]
def imv(mode, i):
    return cells["I_%s_i%g" % (mode, i)]

GAM = [3.0, 10.0, 20.0, 30.0]
out = {}
for mode in ("keys", "target"):
    raw, qr, eta = [], [], []
    for g in GAM:
        if mode == "target" and g == 30.0:
            raw.append(raw30); qr.append(rq30); eta.append(eta30)
        else:
            d = gmv(mode, g)
            raw.append(d["rho_raw_2e3"]); qr.append(d["rho_qr_2e3"]); eta.append(d["eta_th"])
    rat_raw = [r / e for r, e in zip(raw, eta)]
    rat_qr = [r / e for r, e in zip(qr, eta)]
    def spread(v):
        v = np.array(v); return float((v.max() - v.min()) / v.mean())
    def lsexp(g, v):
        x = np.log(np.array(g)); y = np.log(np.array(v))
        return float(np.polyfit(x, y, 1)[0])
    out[mode] = dict(rho_raw=raw, rho_qr=qr, eta=eta,
                     ratio_raw=rat_raw, ratio_qr=rat_qr,
                     spread_raw=spread(rat_raw), spread_qr=spread(rat_qr),
                     p_raw=lsexp(GAM, raw), p_qr=lsexp(GAM, qr),
                     p_eta=lsexp(GAM, eta),
                     gfix_factor=[q / r for q, r in zip(qr, raw)])
    print("=== %s ===" % mode)
    print("  gamma      : %s" % "  ".join("%9g" % g for g in GAM))
    print("  eta_th     : %s" % "  ".join("%9.4g" % e for e in eta))
    print("  rho raw    : %s" % "  ".join("%9.5g" % r for r in raw))
    print("  rho gfix   : %s" % "  ".join("%9.5g" % r for r in qr))
    print("  ratio raw  : %s" % "  ".join("%9.5f" % r for r in rat_raw))
    print("  ratio gfix : %s" % "  ".join("%9.5f" % r for r in rat_qr))
    print("  spread: raw=%.2f%%  gfix=%.2f%%   (判据阈值 10%%)" % (100 * out[mode]["spread_raw"], 100 * out[mode]["spread_qr"]))
    print("  LS 指数: rho_raw=%.4f  rho_gfix=%.4f  eta_th=%.4f" % (out[mode]["p_raw"], out[mode]["p_qr"], out[mode]["p_eta"]))
    print("  gfix 缩放因子: %s   (极差 %.1f%%)" % ("  ".join("%.4f" % f for f in out[mode]["gfix_factor"]),
          100 * (max(out[mode]["gfix_factor"]) - min(out[mode]["gfix_factor"])) / np.mean(out[mode]["gfix_factor"])))
    print()

print("=== 判据 ①b/①c：init 坍缩 ===")
for mode, g in (("keys", 10.0), ("target", 10.0)):
    raw = [imv(mode, i)["rho_raw_2e3"] for i in (0.01, 0.03, 0.1, 0.3)]
    qr = [imv(mode, i)["rho_qr_2e3"] for i in (0.01, 0.03, 0.1, 0.3)]
    def sp(v):
        v = np.array(v); return float((v.max() - v.min()) / v.mean())
    print("  %-6s raw: %s  极差 %.2f%%" % (mode, "  ".join("%.9g" % r for r in raw), 100 * sp(raw)))
    print("  %-6s gfix:%s  极差 %.3e  (max|Δ|=%.3e)" % (mode, "  ".join("%.9g" % r for r in qr), sp(qr), max(qr) - min(qr)))
    ok = sp(qr) <= 1e-6
    print("  %-6s 判据①%s: %s\n" % (mode, "b" if mode == "keys" else "c", "PASS" if ok else "FAIL"))

print("=== 判据 ①：两归一化 ===")
tn = [(k, v["two_norm_rel"], v["lmax_fn_rel"]) for k, v in sorted(cells.items()) if "two_norm_rel" in v]
print("  二分版 two_norm_rel 最大 = %.3e" % max(t[1] for t in tn))
print("  lmax 函数级 最大 = %.3e" % max(t[2] for t in tn))

print("\n=== 判据总表 ===")
k, t = out["keys"], out["target"]
print("  ①  两归一化 <=1e-10 : max(%.1e, %.1e) -> %s" % (max(x[1] for x in tn), max(x[2] for x in tn),
      "PASS" if max(max(x[1] for x in tn), max(x[2] for x in tn)) <= 1e-10 else "FAIL"))
print("  ②  keys ratio 极差 <=10%% : %.2f%% -> %s" % (100 * k["spread_qr"], "PASS" if k["spread_qr"] <= 0.10 else "FAIL"))
print("  ③  target ratio 极差 <=10%% : %.2f%% -> %s" % (100 * t["spread_qr"], "PASS" if t["spread_qr"] <= 0.10 else "FAIL"))
print("  ④  keys 指数 >=1.60 : %.4f -> %s" % (k["p_qr"], "PASS" if k["p_qr"] >= 1.60 else "FAIL"))
print("  ⑤  target 指数 >=1.90 : %.4f -> %s" % (t["p_qr"], "PASS" if t["p_qr"] >= 1.90 else "FAIL"))
json.dump(dict(out=out, cells={kk: {x: vv for x, vv in v.items() if x in
      ("mode","gamma","init","rho_raw_2e3","rho_qr_2e3","rho_raw_1e8","rho_qr_1e8","eta_th",
       "ratio_raw","ratio_qr","two_norm_rel","lmax_fn_rel","o2_spread","warm_steps","gfix")}
      for kk, v in cells.items()}),
      open(os_ + "DIR82_summary.json", "w"), ensure_ascii=False, indent=1)
print("\n已写 dir82/out/DIR82_summary.json")
