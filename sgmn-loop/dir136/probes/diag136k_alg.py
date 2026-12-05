"""`P136-0K` 诊断 —— `A136K-5` 为什么红：是**代数错**还是**夹具精度/收敛**问题。

只做三件事（不建模型、不产判据）：
  ① 同一算例改用 `float64`：闭式 vs 稠密解，看是否降到 ~1e-15；
  ② 长迭代改为**先证收敛**：比较第 `k` 与第 `2k` 次循环后的 `W`，并算**定点方程残差**；
  ③ 报 `float32` 下的条件数与有效位数，判定 1e-9 是否本来就不可达。
"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136k_floor as K                                        # noqa: E402


def build(dtype, seed=20261205):
    torch.manual_seed(seed)
    d, n = 6, 3
    W0 = (torch.randn(d, d) / math.sqrt(d)).to(dtype)
    ks = [torch.randn(d).to(dtype) for _ in range(n)]
    vs = [torch.randn(d).to(dtype) for _ in range(n)]
    return d, n, W0, ks, vs


def dense(d, W0, ks, vs, alpha, lam, dtype):
    Kk = torch.stack(ks, 1); V = torch.stack(vs, 1)
    A = alpha * (Kk @ Kk.T) + lam * torch.eye(d, dtype=dtype)
    B = alpha * (V @ Kk.T) + lam * W0
    return torch.linalg.solve(A.T, B.T).T


def grad_resid(W, W0, ks, vs, alpha, lam):
    g = torch.zeros_like(W)
    for t in range(len(ks)):
        g = g + alpha * torch.outer(W @ ks[t] - vs[t], ks[t]) + lam * (W - W0)
    den = alpha * sum(float((k ** 2).sum()) for k in ks) + lam
    return float(g.norm()) / max(den * float(W.norm()) + 1e-30, 1e-30)


def main():
    alpha, lam, eta = 1.0, 0.37, 0.05
    for dtype in (torch.float32, torch.float64):
        d, n, W0, ks, vs = build(dtype)
        r_closed, _ = K.closed_resid(ks, vs, W0, alpha, lam)
        Wd = dense(d, W0, ks, vs, alpha, lam, dtype)
        r_dense = [float((Wd @ ks[j] - vs[j]).norm() / vs[j].norm()) for j in range(n)]
        e = max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(r_closed, r_dense))
        print("[%s] 闭式 vs 稠密解  rel = %.3e" % (str(dtype).split(".")[-1], e))
        print("        定点方程残差(W_dense) = %.3e" % grad_resid(Wd, W0, ks, vs, alpha, lam))
        print("        定点方程残差(W_closed 分支用稠密代表) 同上")

        # 长迭代：先证收敛（W 在第 k 与 2k 次循环后是否相同）
        W = W0.clone()
        for step in range(1, 200001):
            t = (step - 1) % n
            W = W - eta * (alpha * torch.outer(W @ ks[t] - vs[t], ks[t]) + lam * (W - W0))
            if step in (50000, 100000, 200000):
                gres = grad_resid(W, W0, ks, vs, alpha, lam)
                r_it = [float((W @ ks[j] - vs[j]).norm() / vs[j].norm()) for j in range(n)]
                e2 = max(abs(a - b) / max(abs(b), 1e-30) for a, b in zip(r_closed, r_it))
                print("        循环 %-7d 定点残差=%.3e  r_iter vs r_closed rel=%.3e"
                      % (step, gres, e2))
        print()

    print("★ 判读：")
    print("  若 float64 下闭式↔稠密 ~1e-15 ⇒ 代数正确，float32 的 3e-6 是精度地板。")
    print("  若定点残差随循环数单调下降到 ~1e-12 ⇒ 迭代能收敛，先前的 0.53 是「没收敛就比读数」。")
    print("  若 float32 的相对误差地板 ≫ 1e-9 ⇒ `A136K-5` 的 1e-9 **在 float32 下不可达**，")


if __name__ == "__main__":
    main()