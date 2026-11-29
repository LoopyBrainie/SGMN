import sys, json
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac81
D,R=6,2
def gauge_tangents(U1,V1,U2,V2):
    Vs=[]
    for layer,(U,V) in enumerate(((U1,V1),(U2,V2))):
        for i in range(R):
            for j in range(R):
                E=np.zeros((R,R)); E[i,j]=1.0
                dU=U@E; dV=-V@E.T
                z=np.zeros((D,R))
                f=np.concatenate([(dU if layer==0 else z).ravel(),(dV if layer==0 else z).ravel(),
                                  (dU if layer==1 else z).ravel(),(dV if layer==1 else z).ravel()])
                Vs.append(f)
    return np.array(Vs).T          # (48,8)
out={}
for mode in ("keys","target"):
    z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_%s_010.npz"%mode)
    U1,V1,U2,V2=(np.array(z[k],float) for k in ("U1","V1","U2","V2"))
    etaw=0.1*(0.027032409992084817 if mode=="keys" else 0.007303405)
    J=jac81.jac((U1,V1,U2,V2),etaw,mode,10.0,c=6.0)
    M=J-np.eye(48)
    sv=np.linalg.svd(M,compute_uv=False)
    null=int(np.sum(sv<1e-8))
    # ker 的基（右奇异向量）
    U_,S_,Vt=np.linalg.svd(M)
    K=Vt[sv<1e-8].T                      # (48,null)
    G=gauge_tangents(U1,V1,U2,V2)
    # gauge 空间 ⊂ ker ?
    P=np.linalg.pinv(K)@G
    r_in=float(np.linalg.norm(G-K@P)/np.linalg.norm(G))
    # ker ⊂ gauge 空间 ?
    P2=np.linalg.pinv(G)@K
    r_out=float(np.linalg.norm(K-G@P2)/np.linalg.norm(K))
    rho_ref,_=jac81.rho_scan((U1,V1,U2,V2),mode,10.0,lo=1e-6,hi=1.0)
    out[mode]=dict(eta_w=etaw,nullity=null,sv_tail=[float(x) for x in sv[max(0,null-2):null+2]],
                   gauge_in_ker=r_in, ker_in_gauge=r_out, rho_ref=rho_ref)
    print("\n-- %s (eta_w=%.6g)"%(mode,etaw))
    print("   ker(J−I) 维数（σ<1e-8）= %d   边界奇异值 = %s"%(null,["%.2e"%x for x in out[mode]["sv_tail"]]))
    print("   gauge空间⊂ker 相对残差 = %.3e ; ker⊂gauge空间 相对残差 = %.3e"%(r_in,r_out))
    print("   ⇒ %s"%("两者是同一 8 维子空间" if max(r_in,r_out)<1e-6 else "**不相等**"))
json.dump(out,open("/home/ec2-user/sgmn-loop/dir81/out/probe81_neutral.json","w"),ensure_ascii=False,indent=1)
