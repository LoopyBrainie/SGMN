import sys, json, itertools
for q in ("dir69","dir70","dir72","dir73","dir78","dir79","dir80","dir81"):
    sys.path.insert(0,"/home/ec2-user/sgmn-loop/"+q)
import numpy as np
IN=[0.01,0.03,0.1,0.3]
print("=== 不动点比较（gauge 不变量 W=UV^T vs 因子）===")
for mode in ("keys","target"):
    F={}
    for i in IN:
        z=np.load("/home/ec2-user/sgmn-loop/dir81/out/fp_%s_%03d.npz"%(mode,int(round(i*100))))
        U1,V1,U2,V2=(np.array(z[k],float) for k in ("U1","V1","U2","V2"))
        F[i]=dict(W1=U1@V1.T,W2=U2@V2.T,U1=U1,V1=V1)
    base=F[0.1]
    print("\n-- %s（基准 init=0.1）"%mode)
    print("%-7s %-12s %-12s %-12s %-10s"%("init","max|dW1|/|W1|","max|dW2|/|W2|","|W1|","u1=W1[0,0]"))
    for i in IN:
        d1=float(np.max(np.abs(F[i]["W1"]-base["W1"])))/float(np.linalg.norm(base["W1"]))
        d2=float(np.max(np.abs(F[i]["W2"]-base["W2"])))/float(np.linalg.norm(base["W2"]))
        print("%-7g %-12.3e %-12.3e %-12.6f %-10.6f"%(i,d1,d2,float(np.linalg.norm(F[i]["W1"])),float(F[i]["W1"][0,0])))
    # 两两最小差：是否 4 个互不相同
    print("  两两 max|dW1|/|W1|:")
    for a,b in itertools.combinations(IN,2):
        d=float(np.max(np.abs(F[a]["W1"]-F[b]["W1"])))/float(np.linalg.norm(base["W1"]))
        print("    %g vs %g : %.3e"%(a,b,d))
