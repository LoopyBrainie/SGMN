"""`P136-0K` 诊断二 —— 循环收缩算子 `ρ_pred` 的**乘序**是否搞错，以及迭代为何不收敛。

疑点：`E ← E·F_1·F_2·…·F_n` 是**右乘**（`F_t = (1−ηλ)I − ηα k_t k_tᵀ`）。
若改用「误差的像」`a_j := E k_j` 作坐标，更新是 `a_j ← (1−ηλ)a_j − ηα M_{tj} a_t`（`M = KᵀK`），
这是对**行**的**左乘** `L_t = (1−ηλ)I − ηα M_{:,t} e_tᵀ`，循环算子为 `L_n···L_1`。
两者互为转置**且乘序相反**，`spec(ΠL)` 与 `spec(ΠG)` 一般不相等 ⇒ 必须实测谁对。

本诊断做三件事（不建模型、不产判据）：
  ① 用 `d×d` 显式乘出真正的循环算子，取其谱半径作为**真值**；
  ② 与我实现的 `n×n` 两种乘序比；
  ③ 用暴力迭代测「每循环收缩比」，看它与哪一个一致。
"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136k_floor as K                                        # noqa: E402


def spectral(M):
    return float(torch.linalg.eigvals(M).abs().max())


def rho_full(d, ks, eta, alpha, lam):
    """真值：`d×d` 显式右乘乘积 `F_1 F_2 … F_n`（按 t=1..n 的作用顺序）。"""
    P = torch.eye(d)
    for t in range(len(ks)):
        Ft = (1.0 - eta * lam) * torch.eye(d) - eta * alpha * torch.outer(ks[t], ks[t])
        P = P @ Ft
    return spectral(P)


def rho_span(ks, eta, alpha, lam, order):
    """`n×n` 降维版。`order="L"` = 正确左乘链 `L_n···L_1`；`order="G"` = 我原先写的 `G_n···G_1`。"""
    n = len(ks)
    M = torch.stack(ks, 1).T @ torch.stack(ks, 1)
    I = torch.eye(n)
    P = torch.eye(n)
    for t in range(n):
        if order == "L":                       # 左乘：C ← L_t C
            Lt = (1.0 - eta * lam) * I - eta * alpha * torch.outer(M[:, t], I[t])
            P = Lt @ P
        else:                                  # 原先：P = G_t @ P，G_t = L_tᵀ
            Gt = (1.0 - eta * lam) * I - eta * alpha * torch.outer(I[t], M[t, :])
            P = Gt @ P
    return spectral(P)


def main():
    torch.manual_seed(20261205)
    d, n = 6, 3
    alpha, lam, eta = 1.0, 0.37, 0.05
    W0 = torch.randn(d, d) / math.sqrt(d)
    ks = [torch.randn(d) for _ in range(n)]
    vs = [torch.randn(d) for _ in range(n)]

    full = rho_full(d, ks, eta, alpha, lam)
    L = rho_span(ks, eta, alpha, lam, "L")
    G = rho_span(ks, eta, alpha, lam, "G")
    print("谱半径：d×d 真值 = %.8f ｜ n×n(L 正确对) = %.8f ｜ n×n(G 我原写) = %.8f"
          % (full, L, G))
    print("  |L−full| = %.3e   |G−full| = %.3e" % (abs(L - full), abs(G - full)))

    # ③ 暴力：测真实每循环收缩比（用误差范数，多次随机方向取最大）
    K_ = torch.stack(ks, 1); V_ = torch.stack(vs, 1)
    A = alpha * (K_ @ K_.T) + lam * torch.eye(d)
    B = alpha * (V_ @ K_.T) + lam * W0
    Wstar = torch.linalg.solve(A.T, B.T).T
    ratios = []
    for s in range(30):
        torch.manual_seed(9000 + s)
        E = torch.randn(d, d)
        E0 = E.norm()
        for t in range(n):
            E = E - eta * (alpha * torch.outer(E @ ks[t], ks[t]) + lam * E)
        ratios.append(float(E.norm() / E0))
    print("暴力每循环收缩比：min=%.6f max=%.6f" % (min(ratios), max(ratios)))
    print("  ⇒ 与 d×d 真值 %.6f 的差 = %.3e" % (full, abs(max(ratios) - full)))
    print()
    print("迭代是否收敛（用 W−W* 的范数）：")
    W = W0.clone()
    prev = None
    for step in range(1, 60001):
        t = (step - 1) % n
        W = W - eta * (alpha * torch.outer(W @ ks[t] - vs[t], ks[t]) + lam * (W - W0))
        if step % 20000 == 0:
            dn = float((W - Wstar).norm())
            print("   循环 %-6d ‖W−W*‖=%.6e  上窗比=%s"
                  % (step, dn, ("%.6f" % (dn / prev)) if prev else "—"))
            prev = dn
    print()
    print("★ 若 full > 1 ⇒ 循环算子的确有模 >1 的特征值 ⇒ 迭代进极限环、不收敛 ⇒")
    print("  「驻点」在这组参数下**不可达**，地板是动力学量，闭式驻点不能当预测。")


if __name__ == "__main__":
    main()