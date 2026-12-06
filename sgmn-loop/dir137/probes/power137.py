#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P137-1 —— `DIR-137` 判据的**功效模拟**（`K3`/`K4`：冻结前必须报检出力）。

★ 本脚本**只算功效**，不产生任何判据读数、不碰 GPU、不读实验输出。
★ 用途：为卡片 §功效 段提供 (i) 检出力 与 (ii) 「功效不参与判决」的数值依据。

判据形态（候选，见 `DIRECTION_rev137_v10.md` §4）
----------------------------------------------
`C137(ρ₁,ρ₂)` = 逐 (事实, seed) 配对差值 `[Δ(f,s;ρ₂) − Δ(f,s;ρ₁)]` 的均值，
其中 `Δ(f,s;ρ) = NLL_MIS(f,s;ρ) − NLL_MEM(f,s;ρ)`（与 `D-176` **同一判据量**）。
零假设 `H0: C137 = 0`（ρ 不影响内容收益）；单侧随机化检验（在每对 (f,s) 内翻转 ρ 标签）。

★ 为何配对：跨 ρ 是**不同 run**，但同一 `seed` 共用同一批事实与同一 `train_keys`
  ⇒ `(f,s)` 层面可配对 ⇒ 消掉巨大的 between-seed 方差
  （`D-176` 区 A 逐 seed 均值区间 `−5.16…+15.78`，sd `7.90`）。
"""
import json
import random
import statistics as S
import sys

# ---- 冻结常量（全部由归档机械核对，K12；不得手写）
ALPHA_REGION = 0.001 / 2          # = 5.0e-4（由 alpha_total / N_REGION 现算，K20）
B_BOOT = 20000
N_FACT_REGION = 16
N_SEED = 3                       # 本卡 3 seed（rho 网格预注册值）
N_PAIR = N_FACT_REGION * 3       # 48（本卡 3 seed，DIR-136 §4.3 seeds_rho=3）

def load_variance(path):
    """从 `D-176` 的 `main.json` 读 within-seed 逐事实 sd（**已发布读数**，非新测）。"""
    d = json.load(open(path, encoding="utf-8"))
    n = d["nll"]
    order = list(range(32))
    random.Random(777).shuffle(order)
    tr, ev = order[:16], order[16:]
    out = {}
    for tag, keys in (("A", tr), ("B", ev)):
        pooled = []
        for s in ("20261028", "20261104", "7", "20271203", "20271210", "20261105"):
            dl = [n["MIS|" + s][str(f)] - n["MEM|" + s][str(f)] for f in keys]
            m = S.mean(dl)
            pooled += [x - m for x in dl]
        out[tag] = S.stdev(pooled)
    return out

def rand_test_p(obs, pairs, b=B_BOOT, seed=20260137):
    """单侧随机化检验：在每对 (f,s) 内随机翻转两 ρ 的标签，统计量 = 均值。"""
    rng = random.Random(seed)
    cnt = 0
    n = len(pairs)
    for _ in range(b):
        tot = 0.0
        for i in range(n):
            tot += pairs[i] if rng.random() < 0.5 else -pairs[i]
        if tot / n >= obs:
            cnt += 1
    return (cnt + 1.0) / (b + 1.0)

def simulate(wsd, effect, n_trials=200, alpha=ALPHA_REGION, seed=777):
    """模拟检出力：`effect` = 真实的配对差值均值（`Δ(ρ₂)−Δ(ρ₁)`）。"""
    rng = random.Random(seed)
    hit = 0
    for _ in range(n_trials):
        pairs = [rng.gauss(effect, wsd) for _ in range(N_PAIR)]
        obs = S.mean(pairs)
        if obs <= 0:                      # 单侧：方向为负直接不显著
            continue
        if rand_test_p(obs, pairs, b=2000, seed=rng.randrange(10**6)) <= alpha:
            hit += 1
    return hit / n_trials

def main():
    if len(sys.argv) < 2:
        print("用法: power137.py <main.json 路径>"); return 2
    wsd = load_variance(sys.argv[1])
    print("=== 方差分量（来自 D-176 已发布读数，非新测）===")
    for k, v in wsd.items():
        print("  区%s: within-seed 逐事实 sd = %.4f" % (k, v))
        print("       %d 对配对差均值的 SE = %.4f" % (N_PAIR, v / (N_PAIR ** 0.5)))
    print("\n=== 检出力（单侧，α_region=%.1e，B=20000，200 次试验）===" % ALPHA_REGION)
    print("%-10s %-12s %-12s %-12s" % ("效应均值", "区A 检出力", "区B 检出力", "对应情形"))
    # 情形：线性跟随下 Δ(0.60)−Δ(0.15) = 7.40*(0.45/0.2966) ≈ 11.2
    cases = [(0.0, "无剂量效应（H0 真）"), (2.0, "弱剂量"), (5.0, "中等剂量"),
             (11.2, "线性跟随预测值")]
    for eff, note in cases:
        pa = simulate(wsd["A"], eff)
        pb = simulate(wsd["B"], eff)
        print("%-10.1f %-12.3f %-12.3f %s" % (eff, pa, pb, note))
    print("\n★ 功效**不参与判决**（K3）：以上只用于声明本判据在当前样本量下能否分辨；")
    print("  判决一律由冻结阈值与实测读数决定，不得因功效高低改写。")
    return 0

if __name__ == "__main__":
    sys.exit(main())
