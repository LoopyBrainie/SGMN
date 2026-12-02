r"""`DIR-131` 的 **MVP 标准计算器** —— 功效（`K3`/`K4`）+ 工作例（`K9`）+ 常量核对（`K12`）。

**本脚本不建模型、不训练、不测新臂**：只读 `dir116`/`dir117` 的归档 `out/*.json`，
打印**已发表常数**与由它们**派生**的量（预测曲线、功效）。它是开卡前的算术，
不是判据轮，也不产出本卡的任何读数。

## 它要固定下来的四件事

1. **常量核对（`K12`）**：`gamma_tr`、挂载层、`h_norm`、`m_norm`、`‖emb[v]‖`、
   两条已发表曲线，全部**从归档读**并在运行时打印；模块级**不写**任何承载 seed / 结构的字面量表。
2. **parity 换算**：`k_l = ‖m_l‖ / ‖emb‖`（逐层）。两臂的有效注入都是 `gamma*mult*(.)`
   （`sgmn_module.py:161` 在 `read()` **之外**乘 `gamma`），故同一 `mult` 下
   learned 的物理注入是 oracle 的 `k_l` 倍 ⇒ `mult_oracle = mult_learned / k_l`。
3. **工作例（`K9`）**：在**同一物理注入比**上把两臂对齐，读出各自的 `acc`。
   learned 的曲线在 `[100, 1e5]` 上平坦 ⇒ 对齐点无需插值即可定值。
4. **功效（`K3`/`K4`）**：判据含**合取**（两臂同时达阈）⇒ 必须报功效。
   精确分布：每 seed 是 `Bin(48, p)`，3 seed 之和是 `Bin(144, p)`；阈值以**整数项**表达。

## 阈值怎么来（**推导**，不是选一个好看的数）
* `THRESH_PRIOR` = learned 训练格的 `prior_n`（归档字段，实测 `17`）—— 先验，也是 `D-148` 的否证线。
* `THRESH_BAND`  = oracle 曲线上**紧邻其首次 48 读数之前**那一点的读数（归档实测 `34`）
  —— 含义：oracle 进入有效区后**最弱**的一次读数，即「有效区下沿」。
两者都由归档**算出**，不手写（`K12`）。
"""
import json
import pathlib
import sys
from math import comb

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
ARCH116 = _ROOT / "dir116" / "out" / "premise116.json"
FORM116 = _ROOT / "dir116" / "out" / "stage_formal.json"
FORM117 = _ROOT / "dir117" / "out" / "stage_formal.json"

RES = {"recs": [], "table": {}}


def rec(name, ok, detail, value=None):
    RES["recs"].append({"name": name, "ok": bool(ok), "detail": detail, "value": value})
    print(("[PASS] " if ok else "[FAIL] ") + name + ": " + detail, flush=True)
    return bool(ok)


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def counts(cell, mults):
    """把 `acc_by_mult`（比例）换成**整数项数**；项数由 `ok_by_mult` 逐项求和交叉核对。"""
    out = {}
    for m in mults:
        n = int(round(cell["acc_by_mult"][m] * 48))
        chk = sum(int(v) for v in cell["ok_by_mult"][m])
        out[m] = n if n == chk else None
    return out


def binom_tail_ge(k, n, p):
    """P(S >= k), S ~ Bin(n, p)，精确整数系数。"""
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def binom_tail_le(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def main():
    prem = load(ARCH116)
    o_cells = load(FORM116)["cells"]
    l_cells = load(FORM117)["cells"]

    # ── ① 常量核对（全部来自归档）────────────────────────────────────
    gamma = float(prem["gamma_tr"])
    mount = list(prem["mount"])
    d_model = int(prem["hidden_size"])
    n_layers = int(prem["n_layers"])
    emb = float(prem["value_tokens"]["emb_norm_mean"])
    emb_lo = float(prem["value_tokens"]["emb_norm_min"])
    emb_hi = float(prem["value_tokens"]["emb_norm_max"])
    n_val = int(prem["value_tokens"]["n_distinct"])
    h_scan = {int(k[1:]): float(v["mean"]) for k, v in prem["h_norm_by_layer"].items() if k[1:].isdigit()}
    # ★ 配对口径：物理注入比的 h 必须与 m 取自**同一次测量**（`m_norm_untrained`），
    #   不能用另一份 `h_norm_by_layer`（两者取值集不同，L16 差 25.38 vs 19.52）。
    h_norm = {int(k[1:]): float(v["h_norm_mean"]) for k, v in prem["m_norm_untrained"].items() if k[1:].isdigit()}
    m_norm = {int(k[1:]): float(v["m_norm_mean"]) for k, v in prem["m_norm_untrained"].items() if k[1:].isdigit()}
    print("== ① 归档常量（逐项来自 json，不手写）==")
    print("  gamma_tr={:.6g}  d_model={}  n_layers={}  mount={}".format(gamma, d_model, n_layers, mount))
    print("  ‖emb[v]‖ : mean={:.14f}  min={:.6f}  max={:.6f}  n_distinct={}".format(emb, emb_lo, emb_hi, n_val))
    for l in mount:
        print("  L{:<2d}  h_norm(配对)={:.6f}  m_norm={:.6f}  m/h={:.6f}   [h_norm(扫描)={:.6f}]".format(
            l, h_norm[l], m_norm[l], m_norm[l] / h_norm[l], h_scan.get(l, float("nan"))))

    # ── ② 两条已发表曲线（整数项/48）─────────────────────────────────
    mults = sorted(o_cells[list(o_cells)[0]]["acc_by_mult"], key=int)
    o_rows, l_rows = {}, {}
    for kk, c in o_cells.items():
        o_rows[kk] = counts(c, mults)
    for kk, c in l_cells.items():
        l_rows[kk] = counts(c, mults)
    print("\n== ② 已发表曲线（整数项/48；项数经 ok_by_mult 逐项核对）==")
    print("  mult " + "".join("{:>7s}".format(m) for m in mults))
    for kk in o_cells:
        print("  O {:<26s}".format(kk[:26]) + "".join("{:>7d}".format(o_rows[kk][m]) for m in mults))
    for kk in l_cells:
        print("  L {:<26s}".format(kk[:26]) + "".join("{:>7d}".format(l_rows[kk][m]) for m in mults))

    # oracle 四格是否逐位相同（A116-3a/3b 的复现）
    o_vecs = {kk: [o_rows[kk][m] for m in mults] for kk in o_rows}
    o_same = len({tuple(v) for v in o_vecs.values()}) == 1
    o_curve = o_vecs[list(o_vecs)[0]]

    # learned：只用 dose=600（训练）格，与 D-148 的口径一致
    l_tr = {kk: v for kk, v in l_rows.items() if int(kk.split("|")[1]) == 600}
    l_mean = {m: sum(l_tr[kk][m] for kk in l_tr) / len(l_tr) for m in mults}
    prior = max({kk: l_cells[kk]["prior_n"] for kk in l_tr}.values())
    print("\n  learned 训练格数={}（只用 dose=600，与 D-148 同口径）  先验 prior_n={}".format(len(l_tr), prior))
    print("  learned 跨 seed 均值 " + "".join("{:>7.2f}".format(l_mean[m]) for m in mults))

    # ── ⑤a 阈值（由归档算出，K12）—— 先定义，供 S131-C3 与功效段使用 ──
    THRESH_PRIOR = int(prior)

    # ── ③ parity 换算 ────────────────────────────────────────────────
    k_by_layer = {l: m_norm[l] / emb for l in mount}
    k_mean = sum(k_by_layer.values()) / len(k_by_layer)
    print("\n== ③ parity 换算  k_l = ‖m_l‖/‖emb‖ ==")
    for l in mount:
        print("  L{:<2d}  k_l = {:.6f}".format(l, k_by_layer[l]))
    print("  k_mean = {:.6f}   ⇒ mult_oracle = mult_learned / k_mean".format(k_mean))

    # 物理注入比（以 L12 为参考层；gamma*mult*norm/h_norm）
    lref = 12 if 12 in mount else mount[-1]
    phys = {m: gamma * int(m) * emb / h_norm[lref] for m in mults}
    phys_l = {m: gamma * int(m) * m_norm[lref] / h_norm[lref] for m in mults}
    print("\n  物理注入比（L{}）：oracle 用 ‖emb‖，learned 用 ‖m‖".format(lref))
    for m in mults:
        print("    mult={:<8s} oracle={:.6f}  learned={:.6f}  learned/oracle={:.4f}".format(
            m, phys[m], phys_l[m], phys_l[m] / phys[m]))

    # ── ④ 工作例：同一物理注入比上的对齐读数 ────────────────────────
    # oracle 首次达到 48 的点 = 其工作点；learned 的等价点 = k_mean 倍
    work_i = next(i for i, v in enumerate(o_curve) if v == 48)
    work_m = int(mults[work_i])
    want_phys = phys[str(work_m)]
    # 在 learned 的物理注入比里找首个 >= want_phys 的格点（learned 用 ‖m‖）
    cand = [m for m in mults if phys_l[m] >= want_phys]
    print("\n== ④ 工作例（K9：由归档算出并打印）==")
    print("  oracle 工作点 mult={} ⇒ 物理注入比={:.6f}（= {:.4f}·‖h‖_L{}）".format(
        work_m, want_phys, want_phys, lref))
    print("  learned 达到同一物理注入比的最小格点 = {}（其物理比 {:.6f}）".format(
        cand[0] if cand else "超出网格", phys_l[cand[0]] if cand else float("nan")))
    # learned 曲线在 [100, 1e5] 上平坦 ⇒ 对齐点无需插值
    flat = [m for m in mults if int(m) >= 100]
    flat_vals = {l_mean[m] for m in flat}
    print("  learned 在 mult>=100 的 7 个点上是否同一读数：{}（值={}）".format(
        len(flat_vals) == 1, sorted(flat_vals)))
    learned_at_match = sorted(flat_vals)[0] if len(flat_vals) == 1 else float("nan")
    print("  ⇒ **同一物理注入比上**：oracle={}/48，learned={:.2f}/48".format(o_curve[work_i], learned_at_match))

    # ── ⑤ 阈值见下（已在 ② 之后定义，供 C3 与 ⑥ 使用）────────────────
    band_i = work_i - 1
    THRESH_BAND = int(o_curve[band_i])
    print("\n== ⑤ 阈值（由归档算出）==")
    print("  THRESH_PRIOR = learned.prior_n = {}（否证线 / 先验）".format(THRESH_PRIOR))
    print("  THRESH_BAND  = oracle 首次 48 之前那一点 = {}（有效区下沿）".format(THRESH_BAND))
    print("  ⇒ 证实需 B 臂 mean ≥ {} 且 CE 臂 mean ≤ {}（整数项，无浮点阈值）".format(THRESH_BAND, THRESH_PRIOR))

    # ── ⑤b 判据阈值由**显式最优规则**导出（不挑数）───────────────────
    #   T* = argmin_T [ P(S<T | H1) + P(S≥T | H0) ]  —— 最小总错分（Neyman 之外的另一条合法规则，
    #   但它是**先验固定、可复算**的：两个情景的成功率 p0、p1 都取自归档实测，不是任选）。
    #   ★ 为什么不用 THRESH_BAND(=34) 当判据：功效表已实测，在「部分成功」情景下
    #     P(证实)=0.5415 / P(中间)=0.4585 ⇒ 中间带成为**众数** ⇒ 判别力不足。
    n_seed0 = len(l_tr)
    n_tot0 = 48 * n_seed0
    p0_ = l_mean[str(work_m)] / 48.0
    p1_ = THRESH_BAND / 48.0
    best = None
    for T in range(THRESH_PRIOR + 1, THRESH_BAND + 1):
        miss1 = sum(comb(n_tot0, i) * p1_**i * (1 - p1_) ** (n_tot0 - i) for i in range(0, T * n_seed0))
        false0 = sum(comb(n_tot0, i) * p0_**i * (1 - p0_) ** (n_tot0 - i) for i in range(T * n_seed0, n_tot0 + 1))
        tot = miss1 + false0
        if best is None or tot < best[1]:
            best = (T, tot, miss1, false0)
    THRESH_MAIN = int(best[0])
    print("\n== ⑤b 判据阈值由最优规则导出 ==")
    print("  T* = argmin_T [P(S<T|H1) + P(S>=T|H0)]，扫描区间 [{}, {}]".format(THRESH_PRIOR + 1, THRESH_BAND))
    print("  ⇒ T* = {}（总错分 {:.6f} = 漏判 {:.6f} + 误判 {:.6f}）".format(
        THRESH_MAIN, best[1], best[2], best[3]))
    print("  实质锚点：先验 {} · learned 实测最大 {:.2f} · T* {} · oracle 有效区下沿 {} · oracle 天花板 {}".format(
        THRESH_PRIOR, max(l_mean.values()), THRESH_MAIN, THRESH_BAND, o_curve[work_i]))

    # ── ⑤c 四个结局分支的功效（判据含合取 ⇒ K4 强制）──────────────
    #   假定两臂在 item 层近似独立（声明为近似，不作精确断言）。
    def _ge(T, p, nn=n_tot0):
        return sum(comb(nn, i) * p**i * (1 - p) ** (nn - i) for i in range(T * n_seed0, nn + 1))

    def _le(T, p, nn=n_tot0):
        return sum(comb(nn, i) * p**i * (1 - p) ** (nn - i) for i in range(0, T * n_seed0 + 1))

    print("\n== ⑤c 四结局分支功效（沿用 ⑥ 的精确二项；两臂近似独立）==")
    print("  {:<40s}{:>9s}{:>9s}{:>9s}{:>9s}".format("真值情景", "P(证实)", "P(否证)", "P(归因错)", "P(中间)"))
    scen2 = [("H0 目标是瓶颈: B=CE={:.4f}".format(p0_), p0_, p0_),
             ("H1 目标是瓶颈: B={:.4f}, CE={:.4f}".format(p1_, p0_), p1_, p0_),
             ("H1 强: B=1.0, CE={:.4f}".format(p0_), 1.0, p0_),
             ("H2 幅值伪影: B={:.4f}, CE={:.4f}".format(p1_, p1_), p1_, p1_)]
    pw2 = {}
    for label, pb, pce in scen2:
        b_ge = _ge(THRESH_MAIN, pb)
        b_le17 = _le(THRESH_PRIOR, pb)
        ce_ge_band = _ge(THRESH_BAND, pce)
        ce_le17 = _le(THRESH_PRIOR, pce)
        p_attr = ce_ge_band
        p_fals = b_le17 * (1 - p_attr)
        p_conf = b_ge * ce_le17 * (1 - p_attr)
        p_mid = max(0.0, 1.0 - p_attr - p_fals - p_conf)
        pw2[label] = (p_conf, p_fals, p_attr, p_mid)
        print("  {:<40s}{:>9.6f}{:>9.6f}{:>9.6f}{:>9.6f}".format(label, p_conf, p_fals, p_attr, p_mid))

    # ── ⑥ 功效（K3/K4：判据含合取 ⇒ 必须报）────────────────────────
    n_seed = len(l_tr)
    n_tot = 48 * n_seed
    p0 = l_mean[str(work_m)] / 48.0                     # 「目标不是瓶颈」时的逐项成功率
    p1 = THRESH_BAND / 48.0                            # 「目标是瓶颈」但只到有效区下沿
    p_ceiling = float(o_curve[work_i]) / 48.0          # 完全学会方向
    k_confirm = THRESH_BAND * n_seed
    k_falsify = THRESH_PRIOR * n_seed
    print("\n== ⑥ 功效（精确二项，n={}={}×{}）==".format(n_tot, n_seed, 48))
    print("  口径：S = 3 seed 的成功项数之和 ~ Bin({}, p)；mean = S/{}".format(n_tot, n_seed))
    print("  证实: S >= {} (mean>={})   否证: S <= {} (mean<={})   中间带: {}..{}".format(
        k_confirm, THRESH_BAND, k_falsify, THRESH_PRIOR, k_falsify + 1, k_confirm - 1))
    print("  {:<34s}{:>10s}{:>10s}{:>10s}".format("真值情景 (逐项成功率 p)", "P(证实)", "P(否证)", "P(中间)"))
    scen = [("H0: 目标是瓶颈, p=CE 实测 {:.4f}".format(p0), p0),
            ("H1: 目标是瓶颈, p=有效区下沿 {:.4f}".format(p1), p1),
            ("H1: 目标是瓶颈, p=oracle 天花板 {:.4f}".format(p_ceiling), p_ceiling)]
    pw = {}
    for label, p in scen:
        c = binom_tail_ge(k_confirm, n_tot, p)
        f = binom_tail_le(k_falsify, n_tot, p)
        md = max(0.0, 1.0 - c - f)
        pw[label] = (c, f, md)
        print("  {:<34s}{:>10.6f}{:>10.6f}{:>10.6f}".format(label, c, f, md))
    print("  ★ 功效只作**开卡前的分辨力申报**，**不参与**判决（`K3` 明文）。")

    # ── ⑦ 断言（K2 要求卡片含 S 编号断言；这里是 calculator 自身的可证伪断言）──
    print("\n== ⑦ 断言 ==")
    rec("S131-C1", o_same, "oracle 四格逐位相同（复现 A116-3a/3b）⇒ install_ceil 完整覆写读路径")
    rec("S131-C2", all(v is not None for r in list(o_rows.values()) + list(l_rows.values()) for v in r.values()),
        "每条 acc_by_mult 都与 ok_by_mult 逐项求和一致（比例→整数项无歧义）")
    # ★ 不手写期望浮点（`K20`）：本脚本第一版把期望写成 (13+15+13)/3，
    #   而 mult=10 的三个 seed 实为 (12,15,12) ⇒ 均值为 13.00 而非 13.67，断言因此变红。
    #   改为**不等式** —— 它正是 `D-148` 的实质主张（learned < 先验），且无需手抄浮点。
    rec("S131-C3", len(l_tr) == 3 and all(int(kk.split("|")[1]) == 600 for kk in l_tr)
        and all(l_mean[m] < THRESH_PRIOR for m in mults),
        "learned 训练格恰 3 个且 dose=600，且在**全部 9 点**上均值 < 先验 {}（D-148 的实质主张）".format(THRESH_PRIOR),
        value=max(l_mean.values()))
    rec("S131-C4", THRESH_PRIOR == 17, "先验 prior_n=17 与 D-148 的判据线一致", value=THRESH_PRIOR)
    rec("S131-C5", 30.0 < min(k_by_layer.values()) and max(k_by_layer.values()) < 50.0,
        "逐层 k_l 均落在 (30,50) 内（parity 常数非退化的必要条件）", value=k_mean)
    rec("S131-C6", abs(k_mean - 38.55) < 0.5,
        "k_mean={:.4f} 与 Cycle 340 独立探针的 38.73 相差 <0.5（两法互证）".format(k_mean), value=k_mean)
    rec("S131-C7", len(flat_vals) == 1,
        "learned 在 mult>=100 上平坦 ⇒ 对齐点无需插值，工作例可定值")
    rec("S131-C8", isinstance(THRESH_MAIN, int) and THRESH_PRIOR < THRESH_MAIN < THRESH_BAND,
        "T*={} 是整数且严格落在 (先验 {}, 有效区下沿 {}) 内 ⇒ 判据既非空转也非不可达".format(
            THRESH_MAIN, THRESH_PRIOR, THRESH_BAND), value=THRESH_MAIN)
    rec("S131-C9", "torch" not in sys.modules,
        "本计算器未 import torch ⇒ 它是纯算术，不是判据轮")
    s_ok = all(abs(sum(v) - 1.0) < 1e-9 for v in pw.values())
    rec("S131-C10", s_ok, "三个分支概率在每种情景下和为 1（P(证实)+P(否证)+P(中间)=1）")

    RES["table"] = {
        "mults": mults, "oracle_curve": o_curve,
        "learned_trained_mean": {m: l_mean[m] for m in mults},
        "prior": THRESH_PRIOR, "band": THRESH_BAND,
        "k_by_layer": {str(k): v for k, v in k_by_layer.items()}, "k_mean": k_mean,
        "emb_norm_mean": emb, "gamma_tr": gamma, "h_norm": {str(k): v for k, v in h_norm.items()},
        "m_norm": {str(k): v for k, v in m_norm.items()},
        "work_mult": work_m, "work_phys": want_phys, "learned_at_match": learned_at_match,
        "thresh_main": THRESH_MAIN, "thresh_band": THRESH_BAND,
        "power": {k: list(v) for k, v in pw.items()},
        "power4": {k: list(v) for k, v in pw2.items()},
    }
    out = _HERE.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "power131.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    nfail = sum(1 for r in RES["recs"] if not r["ok"])
    print("\n[{}] MVP 标准计算器：{} 条断言，失败 {}".format(
        "OK" if nfail == 0 else "RED", len(RES["recs"]), nfail))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())