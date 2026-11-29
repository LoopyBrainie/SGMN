import sys, json, math
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np, jac81
R=2
def applyT(v,G):
    U1,V1,U2,V2=jac81.unflat(v); Gi=np.linalg.inv(G).T
    return jac81.flat((U1@G,V1@Gi,U2@G,V2@Gi))
def applyTi(v,G):
    U1,V1,U2,V2=jac81.unflat(v); Gi=np.linalg.inv(G)
    return jac81.flat((U1@Gi,V1@Gi.T,U2@Gi,V2@Gi.T))
z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_keys_010.npz")
x0=tuple(np.array(z[k],float) for k in ("U1","V1","U2","V2"))
etaw=0.1*0.027032409992084817
J0=jac81.jac(x0,etaw,"keys",10.0,c=6.0)
def th(t): return np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])
O=[("I",np.eye(2)),("rot30",th(math.pi/6)),("rot71",th(1.24)),("refl",np.diag([1.0,-1.0]))]
NO=[("diag(.2,5)",np.diag([.2,5.])),("det.2633",np.array([[0.5,0.3],[-0.2,0.7]])),("det2.822",np.array([[1.2,-0.4],[0.3,1.1]]))]
print("%-12s %-10s %-12s %-14s %-12s"%("G","|det|","eig 相对差","||J-TJT^-1||/||J||","rho_lambda"))
def eigrel(Jg):
    a=np.sort(np.abs(np.linalg.eigvals(J0))); b=np.sort(np.abs(np.linalg.eigvals(Jg)))
    return float(np.max(np.abs(a-b))/np.max(a))
def conj(J,G):
    return np.column_stack([applyT(J@applyTi(np.eye(48)[:,k],G),G) for k in range(48)])
res={}
for tag,G in O+NO:
    xg=jac81.unflat(applyT(jac81.flat(x0),G))
    Jg=jac81.jac(xg,etaw,"keys",10.0,c=6.0)
    r,_=jac81.rho_scan(xg,"keys",10.0,lo=1e-6,hi=1.0)
    e=eigrel(Jg); c=float(np.linalg.norm(Jg-conj(J0,G))/np.linalg.norm(J0))
    res[tag]=dict(orth=bool(abs(abs(np.linalg.det(G))-1)<1e-12),rho=r,eig=e,conj=c)
    print("%-12s %-10.6f %-12.3e %-14.3e %-12.8g"%(tag,abs(np.linalg.det(G)),e,c,r))
print("\n--- 正交 G：eig 相对差应 ~0（等变）---")
print("  最大 eig 相对差（O(2)）= %.3e"%max(res[t]["eig"] for t,_ in O))
print("  最大 ||J-TJT^-1||（O(2)）= %.3e"%max(res[t]["conj"] for t,_ in O))
print("  最大 eig 相对差（GL(2)\\O(2)）= %.3e"%max(res[t]["eig"] for t,_ in NO))
print("  最大 ||J-TJT^-1||（GL(2)\\O(2)）= %.3e"%max(res[t]["conj"] for t,_ in NO))
rr=[res[t]["rho"] for t,_ in O]; print("  正交族 rho 极差 = %.6f%%"%((max(rr)-min(rr))/(sum(rr)/len(rr))*100))
print("\n--- sup_t||J^t|| (T=5000) 在同一批 G 上 ---")
sup={}
for tag,G in O+NO:
    xg=jac81.unflat(applyT(jac81.flat(x0),G))
    Jg=jac81.jac(xg,etaw,"keys",10.0,c=6.0)
    s=jac81.supjt(Jg,T=5000); sup[tag]=s["sup"]
    print("  %-12s sup=%.6f  peak_t=%d"%(tag,s["sup"],s["peak_t"]))
v=list(sup.values()); print("  sup 极差 = %.4f%%  倍率 = %.3fx（rho 是 %.1fx）"%((max(v)-min(v))/(sum(v)/len(v))*100,max(v)/min(v),max(res[t]['rho'] for t in res)/min(res[t]['rho'] for t in res)))
json.dump(dict(rows=res,sup=sup),open("/home/ec2-user/sgmn-loop/dir81/out/probe81_orth.json","w"),ensure_ascii=False,indent=1)
