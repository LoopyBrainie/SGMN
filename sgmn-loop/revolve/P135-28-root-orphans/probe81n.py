import sys, json
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac81
D,R=6,2
def gauge_tangents(U1,V1,U2,V2):
    """GL(2) 的 4 个参数 × 2 层 = 8 个 gauge 切向：δU=U E, δV=−V Eᵀ。"""
    Vs=[]
    for layer,(U,V) in enumerate(((U1,V1),(U2,V2))):
        for i in range(R):
            for j in range(R):
                E=np.zeros((R,R)); E[i,j]=1.0
                dU=U@E; dV=-V@E.T
                if layer==0: f=np.concatenate([dU.ravel(),dV.ravel(),np.zeros(D*R),np.zeros(D*R)])
                else:        f=np.concatenate([np.zeros(D*R),np.zeros(D*R),dU.ravel(),dV.ravel()])
                Vs.append(f)
    return np.array(Vs)
out={}
for mode in ("keys","target"):
    z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_%s_010.npz"%mode)
    U1,V1,U2,V2=(np.array(z[k],float) for k in ("U1","V1","U2","U2"))
    V2=np.array(z["V2"],float)
    etaw=0.1*(0.027032409992084817 if mode=="keys" else 0.007303405)
    x=(U1,V1,U2,V2); v=jac81.flat(x)
    J=jac81.jac(x,etaw,mode,10.0,c=6.0)
    Vg=gauge_tangents(U1,V1,U2,V2)
    # 归一化后测 J v = v ?
    res=[]
    for k in range(8):
        d=Vg[k]/np.linalg.norm(Vg[k])
        Jd=J@d
        # 投影到 d 方向 + 残差
        res.append(float(np.linalg.norm(Jd-d)))
    sv=np.linalg.svd(Vg,compute_uv=False)
    # 是否在 J 的 1-特征空间里
    w,V=np.linalg.eig(J); neu=np.abs(w-1.0)<=1e-8
    En=np.real(V[:,neu])
    # gauge 空间到中性空间的包含度
    P=np.linalg.pinv(En)@Vg.T
    resid_in=float(np.linalg.norm(Vg.T-En@P)/np.linalg.norm(Vg.T))
    out[mode]=dict(eta_w=etaw,n_neutral=int(neu.sum()),gauge_rank=float(sv[0]/sv[-1]),
                   gauge_sv=[float(s) for s in sv],max_Jv_minus_v=max(res),
                   ang_residual=resid_in)
    print("\n-- %s (eta_w=%.6g)"%(mode,etaw))
    print("   gauge 切向：8 个，奇异值 =", ["%.3e"%s for s in sv])
    print("   max‖J·v − v‖（v 归一化）= %.3e"%max(res))
    print("   中性模数=%d ；gauge 空间落在中性空间内的相对残差 = %.3e"%(neu.sum(),resid_in))
json.dump(out,open("/home/ec2-user/sgmn-loop/dir81/out/probe81_neutral.json","w"),ensure_ascii=False,indent=1)
