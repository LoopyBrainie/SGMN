import sys, json, math
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac81
D,R=6,2
def applyT(v,G,inv=False):
    U1,V1,U2,V2=jac81.unflat(v)
    M=G if not inv else np.linalg.inv(G)
    Mm=M if not inv else M
    if not inv: return jac81.flat((U1@M,V1@np.linalg.inv(M).T,U2@M,V2@np.linalg.inv(M).T))
    return jac81.flat((U1@M,V1@np.linalg.inv(M).T,U2@M,V2@np.linalg.inv(M).T))
def jac_cs(x,eta,mode,g,h=1e-20,c=6.0):
    x0=jac81.flat(x).astype(complex); n=x0.size; J=np.zeros((n,n))
    for j in range(n):
        e=np.zeros(n,dtype=complex); e[j]=1j*h
        J[:,j]=(jac81.step48(x0+e,eta,mode,g,c)).imag/h
    return J
def rho_cs(x,mode,g,lo=1e-6,hi=1.0,rel=2e-3,tol=1e-6,c=6.0):
    def over(e): return float(np.max(np.abs(np.linalg.eigvals(jac_cs(x,e,mode,g,c=c)))))>1.0+tol
    a,b=math.log(lo),math.log(hi)
    fa,fb=over(math.exp(a)),over(math.exp(b))
    if fa or not fb: return float("nan"),dict(ok=False,fa=fa,fb=fb)
    nev=0
    while (b-a)>rel and nev<60:
        m=.5*(a+b); nev+=1
        if over(math.exp(m)): b=m
        else: a=m
    return float(math.exp(.5*(a+b))),dict(ok=True,nev=nev)

z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_keys_010.npz")
x0t=(np.array(z[k],float) for k in ("U1","V1","U2","V2")); x0=tuple(x0t)
etaw=0.1*0.027032409992084817
rng=np.random.default_rng(11)
Gs=[np.eye(R)]+[rng.normal(size=(R,R)) for _ in range(5)]+[np.diag([0.2,5.0]),np.diag([5.0,0.2])]
print("%-9s %-10s %-10s %-11s %-11s %-11s %-11s"%("detG","||F(gx)-gx||","eig err","||Jfd-TJT^-1||","||Jcs-TJT^-1||","rho_fd","rho_cs"))
J0fd=jac81.jac(x0,etaw,"keys",10.0,c=6.0); J0cs=jac_cs(x0,etaw,"keys",10.0)
e0=np.sort(np.abs(np.linalg.eigvals(J0cs)))
r0fd,_=jac81.rho_scan(x0,"keys",10.0,lo=1e-6,hi=1.0)
r0cs,_=rho_cs(x0,"keys",10.0)
rows=[]
for G in Gs:
    dG=float(np.linalg.det(G))
    if abs(dG)<1e-8: continue
    xg=(jac81.unflat(applyT(jac81.flat(x0),G)))
    # A) g·x* 仍是不动点？
    fxg=jac81.step48(jac81.flat(xg),etaw,"keys",10.0,6.0)
    eA=float(np.linalg.norm(fxg-jac81.flat(xg)))/float(np.linalg.norm(jac81.flat(xg)))
    # C/D) CS 雅可比是否严格等变
    Jgcs=jac_cs(xg,etaw,"keys",10.0); Jgfd=jac81.jac(xg,etaw,"keys",10.0,c=6.0)
    def conj(J,Gm):
        T=lambda v: applyT(v,Gm,False); Ti=lambda v: applyT(v,Gm,True)
        return np.column_stack([T(J@Ti(np.eye(48)[:,k])) for k in range(48)])
    eC=float(np.linalg.norm(Jgcs-conj(J0cs,G))/np.linalg.norm(J0cs))
    eF=float(np.linalg.norm(Jgfd-conj(J0fd,G))/np.linalg.norm(J0fd))
    eg=np.sort(np.abs(np.linalg.eigvals(Jgcs)))
    eE=float(np.max(np.abs(eg-e0))/np.max(e0))
    rgfd,_=jac81.rho_scan(xg,"keys",10.0,lo=1e-6,hi=1.0)
    rgcs,_=rho_cs(xg,"keys",10.0)
    rows.append(dict(det=dG,eA=eA,eE=eE,eF=eF,eC=eC,rfd=rgfd,rcs=rgcs))
    print("%-9.4g %-10.2e %-10.2e %-11.2e %-11.2e %-11.6g %-11.6g"%(dG,eA,eE,eF,eC,rgfd,rgcs))
print("\n基准(未变换): rho_fd=%.10g  rho_cs=%.10g"% (r0fd,r0cs))
rr=[r["rcs"] for r in rows if r["rcs"]==r["rcs"]]
print("复步 rho_cs 极差 = %.4f%%  倍率 = %.3fx"%((max(rr)-min(rr))/(sum(rr)/len(rr))*100, max(rr)/min(rr)))
rr=[r["rfd"] for r in rows if r["rfd"]==r["rfd"]]
print("差分 rho_fd 极差 = %.4f%%  倍率 = %.3fx"%((max(rr)-min(rr))/(sum(rr)/len(rr))*100, max(rr)/min(rr)))
print("\n--- 差分步长收敛性（在 det=0.2633 的 G 上）---")
G=Gs[4]; xg=jac81.unflat(applyT(jac81.flat(x0),G))
for h in (1e-3,1e-4,1e-5,1e-6,1e-7):
    Jg=jac81.jac(xg,etaw,"keys",10.0,h=h,c=6.0)
    def over(e): return float(np.max(np.abs(np.linalg.eigvals(jac81.jac(xg,e,"keys",10.0,h=h,c=6.0)))))>1+1e-6
    a,b=math.log(1e-6),math.log(1.0); nev=0
    if over(math.exp(a)) or not over(math.exp(b)): print("  h=%.0e  括号失败" % h); continue
    while (b-a)>2e-3 and nev<60:
        m=.5*(a+b); nev+=1
        if over(math.exp(m)): b=m
        else: a=m
    print("  h=%.0e  rho_fd=%.8g"%(h,math.exp(.5*(a+b))))
