"""`DIR-132` 功效与阈值计算器（`K3`/`K4`/`K20`：阈值**由规则算出**，不手写）。

判据含**合取**（§4.4 的两条同时成立才算证实）⇒ 必须报功效；功效**不参与**判决。

## 阈值怎么来（规则，不是挑数）

**`T*` 的定义（本卡冻结的规则）**：使**单侧精确二项检验** `S ≥ 3T` 对 `H0` 的
`p` 值 `≤ ALPHA` 的**最小整数** `T`。即「先控假阳性，再问功效」。

* `S ~ Bin(144, p)`：3 seed × 48 项；`T` 是**每 seed 的项数**（`/48`）。
* `H0`（写入无用）：`p0 = 17/48`（归档 `prior_n=17`，即先验）。
* `H1`（写入有用）：`p1 = 34/48`（oracle 有效区下沿，归档 `THRESH_BAND`）。

★★ **为什么不用 `DIR-131` 的 `argmin` 规则**：`argmin_T [P(S<T|H0)+P(S≥T|H1)]`
在 `p0`/`p1` **相距很远**时，和的最小值被推到扫描区间的**端点**（实测得 `T=18`，
而 `18/48=0.375` 只比 `p0=0.354` 高 0.5 个标准差 ⇒ `P(证实|H0)=0.329`，
**三分之一假阳性**）。该规则在本卡的情景对下**不具判别力**，故换为能直接控 α 的规则。
★ `DIR-131` 的 `24` 仍作为**对照**列出（若本规则也得 24，则两卡阈值可直接比）。
★★ 换了规则必须写明 —— 这是**新 revision 的理由**，不是偷偷调数。

## 配对口径（本卡新增，`DIR-131` 只做单臂）
两臂共享**同一** 48 项 × 3 seed ⇒ 逐 seed 做**精确符号检验**（一个 seed 内 discordant 项数 `m`，
write-on 胜 `k` 项，`H0: k ~ Bin(m, 0.5)`）。规则：`α ≤ 0.001` 单侧。
★ 这是**增补**判据，不替代 `T*`；两者须**同时**成立（合取）。
"""
import json
import math
import pathlib

N_ITEM = 48
N_SEED = 3
N = N_ITEM * N_SEED           # 144
PRIOR_N = 17                  # 归档 prior_n
BAND_N = 34                   # 归档 THRESH_BAND（oracle 有效区下沿）
ALPHA = 0.001                 # 配对符号检验的单侧水平（规则，冻结）
OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
RECS = []
RES = {"probe": "power132", "n": N, "prior_n": PRIOR_N, "band_n": BAND_N, "alpha": ALPHA}


def rec(tag, msg):
    line = f"  [{tag}] {msg}"
    print(line, flush=True)
    RECS.append(line)


def bincdf(k, n, p):
    """P(S <= k)。"""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def main():
    p0, p1 = PRIOR_N / N_ITEM, BAND_N / N_ITEM
    rec("P132-P0", f"p0={p0:.10f}（{PRIOR_N}/48）· p1={p1:.10f}（{BAND_N}/48）· n={N}")

    # ---- 断言（Stage A 静态项，`K7`：只冻整数）----
    assert (N_ITEM, N_SEED, N) == (48, 3, 144), "口径变了"
    assert PRIOR_N == 17 and BAND_N == 34, "归档常数变了"
    assert 0 < p0 < p1 < 1

    # ---- T*：控假阳性的规则（α=ALPHA 的最小 T）----
    table = {}
    for T in range(PRIOR_N + 1, BAND_N):
        S_thr = T * N_SEED
        a = 1.0 - bincdf(S_thr - 1, N, p0)         # H0 下误判为证实 = 假阳性率
        pw1 = 1.0 - bincdf(S_thr - 1, N, p1)       # H1 下的功效
        table[T] = {"alpha_actual": a, "power_h1": pw1}
    cands = [T for T, v in table.items() if v["alpha_actual"] <= ALPHA]
    assert cands, "扫描区间内没有满足 alpha 的 T —— 情景对或 n 需要重新审"
    Tstar = min(cands)
    RES["Tstar"] = Tstar
    RES["Tstar_rule"] = "min T s.t. one-sided exact binomial p(S>=3T | p0) <= ALPHA"
    RES["Tstar_scan"] = table
    RES["Tstar_alpha_at"] = table[Tstar]["alpha_actual"]
    RES["Tstar_power_h1"] = table[Tstar]["power_h1"]
    RES["dir131_Tstar"] = 24
    rec("P132-P1", f"控假阳性规则解得 T* = {Tstar}（实际 α={table[Tstar]['alpha_actual']:.3e}"
                    f" · H1 功效={table[Tstar]['power_h1']:.6f}）"
                    f" · 与 DIR-131 的 24 {'一致' if Tstar == 24 else '**不同**'}")
    assert PRIOR_N < Tstar < BAND_N, f"T*={Tstar} 不在 (先验, 下沿) 内"
    # ★ 合取第二项（配对）也必须可达，否则合取恒假
    assert Tstar * N_SEED <= N, "T* 的 S_thr 超过总项数"
    S_thr = Tstar * N_SEED

    # ---- 四分支功效（两臂近似独立；`DIR-131` 同口径，如实申报为近似）----
    pw = {}

    def quad(name, pB, pCE):
        """按 §4.5 的**顺序**判（先判最严重的），故四个分支**互斥**、和为 1。

        序 0 装置接续失败 ⇒ 不判（不在本表）。
        序 1 CE 臂 ≥ T*          ⇒ 归因错误
        序 2 write-on ≤ 先验     ⇒ 否证
        序 3 write-on ≥ T*       ⇒ 证实
        序 4 其余                ⇒ 中间
        """
        S_T = S_thr
        p_at = 1.0 - bincdf(S_T - 1, N, pCE)      # CE >= T*
        p_no = bincdf(PRIOR_N * N_SEED, N, pB)    # B <= 先验
        p_ok = 1.0 - bincdf(S_T - 1, N, pB)       # B >= T*
        # 互斥化：按序扣掉已被更严重分支吸收的概率（两臂近似独立 ⇒ 可乘）
        c_at = p_at
        c_no = (1.0 - p_at) * p_no
        c_ok = (1.0 - p_at) * (1.0 - p_no) * p_ok
        mid = max(0.0, 1.0 - c_at - c_no - c_ok)
        pw[name] = {"attrib_err": c_at, "falsify": c_no, "confirm": c_ok, "mid": mid}
        tot = c_at + c_no + c_ok + mid
        assert abs(tot - 1.0) < 1e-9, f"{name} 四分支和={tot}"
        rec(f"P132-P2|{name}", f"P(归因错)={c_at:.6f} · P(否证)={c_no:.6f} · "
                                f"P(证实)={c_ok:.6f} · P(中间)={mid:.6f} · 和={tot:.9f}")

    quad("H0 写入无用（B=CE=prior）", p0, p0)
    quad("H1 写入有用（B=band, CE=prior）", p1, p0)
    quad("H1 强（B=1.0, CE=prior）", 1.0, p0)
    quad("H2 归因错误（B=CE=band）", p1, p1)
    RES["power"] = pw

    # ---- 配对符号检验的最小可判 k（α=0.001）----
    # 给定 discordant 项数 m，最小的 k 使 P(Bin(m,0.5) >= k) <= ALPHA
    def k_min(m):
        """最小的 k 使单侧精确符号检验 `P(Bin(m,0.5) >= k) <= ALPHA`。
        ★ 必须**从 0 往上**找最小者；从上往下会永远返回 k=m。"""
        for k in range(0, m + 1):
            if 1.0 - bincdf(k - 1, m, 0.5) <= ALPHA:
                return k
        return None
    RES["pair_kmin"] = {str(m): k_min(m) for m in (10, 20, 30, 48, 60, 96, 144)}
    rec("P132-P3", "配对符号检验 α=0.001 的最小胜出项数 k_min："
                    + " · ".join(f"m={m}⇒k={k}" for m, k in RES["pair_kmin"].items()))

    (OUT / "power132.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"  已写 {OUT / 'power132.json'}", flush=True)


if __name__ == "__main__":
    main()
