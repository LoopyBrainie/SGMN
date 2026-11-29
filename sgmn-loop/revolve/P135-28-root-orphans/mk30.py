"""从 gt30.py 的日志机械解析出 G_target_g30.json（不手抄数值 ⇒ 防 DEF-81-2 同类错）。"""
import json, re
LOG = "/home/ec2-user/sgmn-loop/dir82/logs/G_target_g30_supp.log"
txt = open(LOG, encoding="utf-8", errors="replace").read()
pat = re.compile(r"frac=([\d.]+) eta_w=([\d.eE+-]+) steps=(\d+) kd=(\d+)\s+rho_raw=([\d.eE+-]+) rho_qr=([\d.eE+-]+) ratio_qr=([\d.eE+-]+)")
rows = {}
for m in pat.finditer(txt):
    frac, ew, st, kd, rr, rq, rat = m.groups()
    rows[frac] = dict(eta_w=float(ew), steps=int(st), kd=int(kd),
                      rho_raw=float(rr), rho_qr=float(rq), ratio_qr=float(rat))
m0 = re.search(r"eta_th=([\d.eE+-]+) rec raw rho=([\d.eE+-]+) rec ratio=([\d.eE+-]+)", txt)
eta_th, rec_rho, rec_ratio = float(m0.group(1)), float(m0.group(2)), float(m0.group(3))
v = [d["rho_qr"] for d in rows.values()]
spread = (max(v) - min(v)) / (sum(v) / len(v))
out = dict(label="G_target_g30", mode="target", gamma=30.0, init=0.1, rule="fp_supp",
           stage="done", eta_th=eta_th, rec_rho=rec_rho, rec_ratio=rec_ratio,
           by_etawarm=rows, etawarm_spread=spread,
           rho_raw_2e3=rows[sorted(rows)[0]]["rho_raw"], rho_qr_2e3=rows[sorted(rows)[0]]["rho_qr"],
           ratio_raw=rows[sorted(rows)[0]]["rho_raw"] / eta_th,
           ratio_qr=rows[sorted(rows)[0]]["rho_qr"] / eta_th,
           note=("eta_warm=0.1*eta_th 上 warm_fp 36 min 未收敛（eta_w 太小）；改用 frac>=0.3 的 eta_warm "
                 "加速。依据两条已证事实：(1) 不动点集 {H(u)=0} 与 eta_warm 无关；(2) gfix 后 rho 只由 W 决定"
                 "（Stage A 的 A6b 已实测两种 warm 规则逐位同值）。frac=0.5 与 0.3 给出逐位相同的 rho_qr ⇒ 已验不变性。"))
json.dump(out, open("/home/ec2-user/sgmn-loop/dir82/out/cell_G_target_g30.json", "w"), ensure_ascii=False, indent=1)
print("frac 组:", {k: "%.12g" % d["rho_qr"] for k, d in rows.items()})
print("eta_warm 相对极差 = %.3e" % spread)
print("rho_raw=%.12g (rec %.12g, 相对差 %.1e)" % (out["rho_raw_2e3"], rec_rho, abs(out["rho_raw_2e3"] - rec_rho) / rec_rho))
print("rho_qr=%.12g  ratio_qr=%.5f" % (out["rho_qr_2e3"], out["ratio_qr"]))
