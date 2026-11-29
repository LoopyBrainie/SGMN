"""G_target_g30 的补充格：γ=30 的 warm 在 eta_w=0.1*eta_th 上收敛极慢。
利用两条已证事实：
 (1) 不动点集 {H(u)=0} 与 eta_warm **无关**；
 (2) gfix 后的 rho 只由 W 决定（A6b：两种 warm 规则逐位同值）。
⇒ 换更大的 eta_warm（更快收敛）仍落在同一不动点流形上，gfix 后给出同一个 rho。
并顺带验证 gfixed rho 对 eta_warm 的不变性。
"""
import sys
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81","dir82"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import json, time, numpy as np, jac82, warm78
T0=time.time()
G=30.0; MODE="target"
eta_th=0.000578046652658
rec_rho=0.0010888393
print("eta_th=%.12g rec raw rho=%.10g rec ratio=%.5f"%(eta_th,rec_rho,rec_rho/eta_th))
res={}
for frac in (0.5, 0.3, 0.2):
    eta_w=frac*eta_th
    t=time.time(); x,info=warm78.warm_fp(MODE,G,eta_w)
    kd,gap=jac82.ker_dim(x,eta_w,MODE,G)
    rq,dq=jac82.rho_scan(jac82.gfix_qr(x),MODE,G,lo=1e-6,hi=1.0,rel=2e-3)
    r8,_=jac82.rho_scan(jac82.gfix_qr(x),MODE,G,lo=1e-6,hi=1.0,rel=1e-8)
    rraw,_=jac82.rho_scan(x,MODE,G,lo=1e-6,hi=1.0,rel=2e-3)
    res["%g"%frac]=dict(eta_w=eta_w,steps=info["steps"],kd=kd,gap=gap,rho_qr=rq,rho_qr8=r8,rho_raw=rraw,
                        ratio_qr=rq/eta_th,ratio_raw=rraw/eta_th,secs=time.time()-t)
    print("frac=%.1f eta_w=%.4g steps=%d kd=%d  rho_raw=%.10g rho_qr=%.10g ratio_qr=%.5f (%.0fs)"
          %(frac,eta_w,info["steps"],kd,rraw,rq,rq/eta_th,time.time()-t), flush=True)
v=[d["rho_qr"] for d in res.values()]
print("\neta_warm 不变性: 极差=%.3e  (%.4g / %.4g / %.4g)"%((max(v)-min(v))/np.mean(v),*v))
json.dump(dict(gamma=G,mode=MODE,eta_th=eta_th,rec_ratio=rec_rho/eta_th,by_etawarm=res,
               etawarm_spread=float((max(v)-min(v))/np.mean(v))),
          open("/home/ec2-user/sgmn-loop/dir82/out/cell_G_target_g30.json","w"),ensure_ascii=False,indent=1)
print("已写入 dir82/out/cell_G_target_g30.json")
