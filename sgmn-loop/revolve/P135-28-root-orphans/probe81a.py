import sys
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, ref70
C=6.0; G=10.0; N=200000; SD=20261118
print("%-6s %-6s %-9s %-9s %s"%("mode","init","eta","div","td / max|W| 末态"))
for mode in ("target","keys"):
    for init in (0.1,0.3):
        for eta in (0.02,0.05,0.001):
            r=ref70.run_stack(C,G,eta,N,seed=SD,init=init,mode=mode)
            nw=float(np.linalg.norm(r["W1"])) if np.isfinite(r["W1"]).all() else float("nan")
            print("%-6s %-6g %-9g %-9s td=%-8s |W1|=%.4g u1=%.4g"%(
                mode,init,eta,r["div"],r["td"],nw,r["u1"]))
