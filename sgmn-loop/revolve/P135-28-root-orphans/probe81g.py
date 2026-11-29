import sys, json
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac81
R=2
ETAW={"keys":0.1*0.027032409992084817,"target":0.1*0.007303405}
out={}
for mode in ("keys","target"):
    z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_%s_010.npz"%mode)
    U1,V1,U2,V2=(np.array(z[k],float) for k in ("U1","V1","U2","V2"))
    W1,W2=U1@V1.T,U2@V2.T
    rng=np.random.default_rng(11)
    Gs=[np.eye(R)]+[rng.normal(size=(R,R)) for _ in range(5)]+[np.diag([0.2,5.0]),np.diag([5.0,0.2])]
    rows=[]
    for Gi in Gs:
        if abs(np.linalg.det(Gi))<1e-8: continue
        Dm=np.linalg.inv(Gi).T
        u1,v1,u2,v2=U1@Gi,V1@Dm,U2@Gi,V2@Dm
        dW=max(float(np.max(np.abs(u1@v1.T-W1))),float(np.max(np.abs(u2@v2.T-W2))))/float(np.linalg.norm(W1))
        x=(u1,v1,u2,v2)
        rho,dg=jac81.rho_scan(x,mode,10.0,lo=1e-6,hi=1.0)
        rows.append(dict(det=float(np.linalg.det(Gi)),dW=dW,rho=rho,nev=dg.get("nev"),ok=dg.get("ok")))
    rr=[r["rho"] for r in rows if r["rho"]==r["rho"]]
    out[mode]=dict(rows=rows,spread=(max(rr)-min(rr))/(sum(rr)/len(rr)) if rr else None,
                   ratio=(max(rr)/min(rr)) if rr else None, eta_w=ETAW[mode])
    print("\n-- %s  基准 init=0.1 的 fp，显式 gauge 变换 U->UG, V->VG^-T"%mode)
    print("%-10s %-10s %-12s %-6s"%("det G","max|dW|","rho_lambda","ok"))
    for r in rows: print("%-10.4g %-10.2e %-12.6g %-6s"%(r["det"],r["dW"],r["rho"],r["ok"]))
    print("   rho 极差=%.2f%%  倍率=%.2fx"%(100*out[mode]["spread"],out[mode]["ratio"]))
json.dump(out,open("/home/ec2-user/sgmn-loop/dir81/out/probe81_gauge.json","w"),ensure_ascii=False,indent=1)
