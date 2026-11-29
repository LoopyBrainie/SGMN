import sys
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81","dir82"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac82, warm78
REC = {"keys": (10.0, 0.08304462406675883, 0.027032409992084817),
       "target": (10.0, 0.008653565824665371, 0.0073034051030731765)}
print("%-7s %-9s %-20s %-12s" % ("mode","rel","rho","repro_vs_D79/D80"))
for mode,(g,rho_rec,eta_th) in REC.items():
    eta_w = 0.1*eta_th
    x,_ = warm78.warm_fp(mode, g, eta_w)
    for rel in (2e-3, 1e-4, 1e-6, 1e-8, 1e-10):
        r,dg = jac82.rho_scan(x, mode, g, lo=1e-6, hi=1.0, rel=rel)
        print("%-7s %-9.0e %-20.14g %-12.3e  nev=%d cap=%s" % (mode, rel, r, abs(r-rho_rec)/rho_rec, dg["nev"], dg["cap_hit"]))
