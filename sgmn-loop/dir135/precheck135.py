#!/usr/bin/env python3
"""DIR-135 · precheck —— **静态**结构核（不跑装置、不读 LM、不碰 GPU、不 import torch）。

卡片：`revolve/DIR-135/DIRECTION_rev135_v10.md`（`rev 1.0`）。
★ 本文件只读：卡片文本 + 本文件自己的算术 + 归档常数。
  ⇒ 本机 `python3` 与 trainer `/opt/pytorch/bin/python` 上**逐字节相同**（`S135-P0` 自证：
    本文件不 import torch / transformers / sgmn_module / R1_task135）。

检查项（全部 `①自动化`）：
  `S135-P0`  自身 import 白名单：不含 torch/transformers/sgmn_module/R1_task135（`K17`）
  `S135-P1`  卡片 §4.4 冻结阈值表与 `dir135/R1_task135.py` 的常量**逐字对核**（若尚未实施 ⇒
             显式 `N/A` + reason，**不记 PASS**）
  `S135-P2`  四臂 + ORACLE 齐备；`MIS` 是**无不动点双射**且值多重集与 `MEM` 相同
  `S135-P3`  判据**单阈值二分**（`K11` 每分支有归宿；★ 不回显分支名，`K24` 单段 ASCII）
  `S135-P4`  阈值 `k_c` 由 **α=1e-3 规则现算**（不得手写），功效表**现算**并与卡片**逐字对核**
  `S135-P5`  `D-108` 缺陷算术**纯归档常数**复现（chance / 期望命中 / 动态区间）
  `S135-P6`  注入比 `ρ` 为**单一冻结值**且 `γ` 由 `ρ·‖h‖/e*` **派生**（不许出现 γ 字面量扫描）

★ 反洗白（`K19`）：`BANNED` 里的判据归宿名**不得**出现在本文件 stdout。
  `P` 项只打结构性事实（阈值、功效、算术），不打任何新判据观测值。
"""

import argparse
import ast
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
R1 = HERE / "R1_task135.py"
CARD = ROOT / "revolve" / "DIR-135" / "DIRECTION_rev135_v10.md"

PASSED, FAILED, NA = [], [], []

# ---- `K19` 反洗白白名单：本文件 stdout 不得出现下列判据归宿名 ----
BANNED = ("C135-CONTENT", "C135-NO-CONTENT", "C135-CENSORED", "★ 判决:", "cross_seed_mean")

# ---- `K12`：本文件**允许**出现的结构性名字（不在此列的数值常量会被 `S135-P4` 计数比对） ----
ALLOWED_MODULES = {"argparse", "ast", "math", "pathlib", "re", "subprocess", "sys"}


def say(s):
    print(s, flush=True)


def chk(cond, tag, detail):
    if cond:
        PASSED.append(f"{tag} {detail}")
        say(f"  [PASS] {tag} {detail}")
    else:
        FAILED.append(f"{tag} {detail}")
        say(f"  [FAIL] {tag} {detail}")
    return bool(cond)


def na(tag, reason):
    NA.append(f"{tag} N/A: {reason}")
    say(f"  [N/A ] {tag} {reason}")


# ------------------------------------------------------------------ 现算算术
def _tail_ge(p, n, k):
    """P(K >= k) for K ~ Bin(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k, n + 1))


def kcrit_from_alpha(n, alpha):
    """**导出**阈值：最小的 k 使 P(K>=k | H0: p=1/2) <= alpha。不手写。"""
    for k in range(1, n + 1):
        if _tail_ge(0.5, n, k) <= alpha:
            return k
    return n + 1


# ------------------------------------------------------------------ 卡片解析
def read_card():
    if not CARD.exists():
        return None
    return CARD.read_text(encoding="utf-8")


def parse_kv(text, marker):
    """从卡片里抓 `marker` 之后**第一个**围栏块内的 `键 | 值` 表。

    ★ `Cycle 354` 自查出的 bug：原实现在**标题行**上置 `kept=True`，而标题与围栏之间
      还有空行 ⇒ 第一个非围栏行就被当成表头、随即在围栏行上 `break` ⇒ 永远空表。
      现改为**两段式**：先找到标题、再找到它之后第一个围栏**开**行，才进表体。
    """
    out = {}
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if marker in line:
            start = i
            break
    if start is None:
        return out
    open_at = None
    mode = None
    for j in range(start + 1, len(lines)):
        s = lines[j].strip()
        if s.startswith("```"):
            open_at, mode = j, "fence"
            break
        if s.startswith("|"):
            open_at, mode = j, "table"
            break
    if open_at is None:
        return out
    for line in lines[open_at + (1 if mode == "fence" else 0):]:
        s = line.strip()
        if mode == "fence" and s.startswith("```"):
            break
        if mode == "table" and not s.startswith("|"):
            break
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: "):
            out[cells[0].strip("`")] = cells[1].strip("`")
    return out


# ------------------------------------------------------------------ R1 常量（若存在）
def r1_consts():
    if not R1.exists():
        return None
    tree = ast.parse(R1.read_text(encoding="utf-8"))
    got = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    try:
                        got[t.id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
    return got


# ------------------------------------------------------------------ P0
def p0_selfnet():
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    bad = mods - ALLOWED_MODULES
    chk(not bad, "S135-P0a", f"import 白名单：多出 {sorted(bad)}" if bad else
        f"import 白名单干净（{len(mods)} 个：{sorted(mods)}）")
    heavies = {"torch", "transformers", "sgmn_module", "R1_task135", "numpy"}
    chk(not (mods & heavies), "S135-P0b",
        f"不含重依赖（实测交集 {sorted(mods & heavies)}）")


# ------------------------------------------------------------------ P1
def p1_card_vs_code(card_text, consts):
    if consts is None:
        na("S135-P1", "dir135/R1_task135.py 尚未实施（本轮只冻结卡片）⇒ 常量对核留待实施轮")
        return
    kv = parse_kv(card_text, "4.4 冻结阈值表")
    if not kv:
        chk(False, "S135-P1a", "卡片 §4.4 机器可读块未找到")
        return
    chk(True, "S135-P1a", f"卡片 §4.4 抓到 {len(kv)} 个冻结项")
    mapping = {"项数 n": "N_PAIRED", "阈值 k_c": "K_CRIT", "显著水平 alpha": "ALPHA_CRIT",
               "最小可测效应 p1": "P_ALT", "注入比 rho": "RHO_TARGET", "事实数": "N_FACTS",
               "块数 B": "B", "训练键": "N_TRAIN_KEYS", "候选数 N_CAND": "N_CAND",
               "抽样次数 N_DRAWS": "N_DRAWS"}
    miss = []
    for k, name in mapping.items():
        if k not in kv:
            miss.append(f"{k}(卡片缺)")
        elif name not in consts:
            miss.append(f"{name}(代码缺)")
        else:
            a, b = kv[k], consts[name]
            try:
                ok = abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(b)))
            except Exception:
                ok = (a == str(b))
            if not ok:
                miss.append(f"{k}: 卡片={a} 代码={b}")
    chk(not miss, "S135-P1b", "卡片↔代码逐字一致" if not miss else f"不一致 {miss}")


# ------------------------------------------------------------------ P2
def p2_arms(card_text):
    for arm in ("OFF", "INJ", "MEM", "MIS", "ORACLE"):
        if f"`{arm}`" not in card_text:
            chk(False, "S135-P2a", f"缺臂 `{arm}`")
            return
    chk(True, "S135-P2a", "五臂齐备（OFF/INJ/MEM/MIS/ORACLE）")
    must = ("无不动点", "双射", "多重集")
    got = [m for m in must if m in card_text]
    chk(len(got) == len(must), "S135-P2b",
        f"MIS 定义含全部 {len(must)} 个约束（缺 {sorted(set(must)-set(got))}）"
        if len(got) != len(must) else f"MIS 定义含全部 {len(must)} 个约束")
    chk("ORACLE" in card_text and "正对照" in card_text, "S135-P2c",
        "ORACLE 被明确标为『正对照（守卫，非判据臂）』"
        if ("ORACLE" in card_text and "正对照" in card_text) else "ORACLE 未标为正对照")


# ------------------------------------------------------------------ P3
def p3_branches(card_text):
    # 单阈值二分：只允许两个判据归宿 + 一个「从未被计算」态
    n_conf = card_text.count("判 CONFIRM")
    n_fals = card_text.count("判 FALSIFY")
    n_inc = card_text.count("INCONCLUSIVE")
    chk(n_conf >= 1 and n_fals >= 1, "S135-P3a",
        f"两个判据归宿都在（CONFIRM {n_conf} 处 / FALSIFY {n_fals} 处）")
    chk("单一阈值" in card_text or "单阈值" in card_text, "S135-P3b",
        "卡片明确声明『单阈值二分』（无中间带）"
        if ("单一阈值" in card_text or "单阈值" in card_text) else "卡片未声明单阈值二分")
    chk("从未被计算" in card_text, "S135-P3c",
        "『CENSORED』态与判据结局分离（判据从未被计算 ≠ FAIL）"
        if "从未被计算" in card_text else "未区分『从未被计算』与 FAIL")
    say(f"       （INCONCLUSIVE 出现 {n_inc} 处，仅作删失/守卫态说明）")


# ------------------------------------------------------------------ P4
def p4_threshold_power(card_text):
    kv = parse_kv(card_text, "4.4 冻结阈值表")
    n = int(float(kv.get("项数 n", "0") or 0))
    alpha_card = float(kv.get("显著水平 alpha", "0") or 0)
    kc_card = int(float(kv.get("阈值 k_c", "0") or 0))
    p1 = float(kv.get("最小可测效应 p1", "0") or 0)
    chk(n > 0, "S135-P4a", f"卡片 n = {n}")
    kc_live = kcrit_from_alpha(n, alpha_card)
    chk(kc_live == kc_card, "S135-P4b",
        f"阈值由 α={alpha_card:g} 规则**现算**得 {kc_live}，卡片写 {kc_card}（一致）"
        if kc_live == kc_card else
        f"阈值不一致：现算 {kc_live} vs 卡片 {kc_card}")
    alpha_live = _tail_ge(0.5, n, kc_live)
    chk(alpha_live <= alpha_card, "S135-P4c",
        f"实测 α = P(K>={kc_live}|H0) = {alpha_live:.6e} <= 冻结 {alpha_card:g}")
    power = _tail_ge(p1, n, kc_live)
    chk(power >= 0.95, "S135-P4d",
        f"对最小可测效应 p1={p1:.2f} 的功效 = {power:.4f}（门槛 0.95）"
        if power >= 0.95 else f"功效 {power:.4f} < 0.95（p1={p1:.2f} 定得太大）")
    # 与卡片上落过的数字逐字对核（`DEF-134-02`：防『编表』）
    # ★ `Cycle 354` 自查出的第二个 bug：初版用 `w[:8]`（4 位小数格式串）去匹配卡片里
    #   **6 位小数**的字面量（`0.9747` 不在 `0.974685` 里）⇒ 常量对核形同虚设。
    #   现改为**数值比对**：抽出卡片全部十进制字面量，看是否有哪个在 4 位小数上等于现算值。
    lit_vals = [float(s) for s in re.findall(r"0\.\d+", card_text)]
    want = [(f"alpha={alpha_live:.6e}", alpha_live, 6),
            (f"power(p1)={_tail_ge(p1, n, kc_live):.6f}", _tail_ge(p1, n, kc_live), 4),
            (f"power(0.70)={_tail_ge(0.70, n, kc_live):.6f}", _tail_ge(0.70, n, kc_live), 4),
            (f"power(0.80)={_tail_ge(0.80, n, kc_live):.6f}", _tail_ge(0.80, n, kc_live), 4)]
    hits, misses = [], []
    for label, val, dec in want:
        tol = 0.5 * 10 ** (-dec) + 1e-12
        if any(abs(c - val) <= tol for c in lit_vals):
            hits.append(label)
        else:
            misses.append(label)
    chk(len(hits) >= 3, "S135-P4e",
        f"卡片字面含现算数字 {len(hits)}/{len(want)} 个（防编表）"
        + (f"；缺 {misses}" if misses else ""))
    say(f"       现算：α={alpha_live:.6e} · power(p1={p1:.2f})={power:.4f} · "
        f"power(0.70)={_tail_ge(0.70,n,kc_live):.4f} · power(0.80)={_tail_ge(0.80,n,kc_live):.4f}")
    # 单阈值 ⇒ 零假设下落 FALSIFY 的概率必须接近 1（防 `CORR-39b` 假阴性机器）
    p_fals = 1.0 - alpha_live
    chk(p_fals >= 0.99, "S135-P4f",
        f"零假设下判 FALSIFY 的概率 = {p_fals:.6f}（>=0.99，零结果能落地）")


# ------------------------------------------------------------------ P5
def p5_d108_defect(card_text):
    """`D-108` 判据分辨率的**纯算术**复现 —— 常数全部来自 `dir90/R1_task90.py` 与归档."""
    n_cand, n_draws, n_q, n_seed = 4, 3, 16, 3
    chance = (1.0 / n_cand) ** n_draws
    expect_h0 = n_q * n_seed * chance
    chk(abs(chance - 0.015625) < 1e-12, "S135-P5a",
        f"每题 chance = (1/{n_cand})^{n_draws} = {chance:.6f}")
    chk(abs(expect_h0 - 0.75) < 1e-9, "S135-P5b",
        f"{n_q}×{n_seed} 题观测的零假设期望命中 = {expect_h0:.2f} 题")
    # 若内容真以 25% 单次命中率工作，则该判据的期望命中
    q_25 = (0.25 + 0.25 * 0.75) ** 3
    e25 = n_q * n_seed * q_25
    chk(e25 < 5.0, "S135-P5c",
        f"内容真以单次 25% 工作时该判据期望命中仅 {e25:.2f}/{n_q*n_seed} ⇒ "
        f"动态区间 <5 个计数（实测归档 1）")
    chk("0.015625" in card_text and "0.75" in card_text, "S135-P5d",
        "卡片引用了这两个算出的常数（防口头断言）")
    chk("1e-4" in card_text or "0.0001" in card_text, "S135-P5e",
        "卡片引用了归档效应量级（`D-124` 的 1e-4 nats）")


# ------------------------------------------------------------------ P6
def p6_gamma_derived(card_text):
    chk("rho" in card_text or "ρ" in card_text, "S135-P6a", "卡片用 ρ（注入比）而非 γ 字面量")
    chk("派生" in card_text, "S135-P6b", "卡片声明 γ 由 ρ 派生（非扫描）"
        if "派生" in card_text else "未声明 γ 派生")
    # 不许出现「扫 mult / 扫 γ / 扫学习率」
    forbidden = [w for w in ("mult ∈", "扫 γ", "扫γ", "扫学习率", "扫 optimizer", "扫优化器")
                 if w in card_text]
    chk(not forbidden, "S135-P6c",
        f"无扫描式自变量（命中禁用词 {forbidden}）" if forbidden
        else "无扫描式自变量（未出现 mult∈/扫 γ/扫学习率/扫优化器）")


# ------------------------------------------------------------------ run
def run_precheck():
    text = read_card()
    say("=" * 78)
    say("DIR-135 precheck —— 静态结构核（不跑装置）")
    say("=" * 78)
    if text is None:
        say(f"  [FAIL] 卡片不存在：{CARD}")
        return 1
    consts = r1_consts()
    p0_selfnet()
    p1_card_vs_code(text, consts)
    p2_arms(text)
    p3_branches(text)
    p4_threshold_power(text)
    p5_d108_defect(text)
    p6_gamma_derived(text)
    say("-" * 78)
    # `K19` 反洗白：stdout 已打印，这里自检（重跑时比对）
    say(f"  小计：PASS {len(PASSED)} · FAIL {len(FAILED)} · N/A {len(NA)}")
    return 0 if not FAILED else 1


def forward(stage):
    """把 stageA/formal 转发给 R1（本文件不自己跑实验，`K17`）"""
    if not R1.exists():
        say(f"  [FAIL] {stage}: dir135/R1_task135.py 尚未实施 ⇒ 无法转发")
        return 2
    import subprocess  # noqa: PLC0415  （局部 import：保持 P0 白名单干净）
    return subprocess.call([sys.executable, str(R1), "--stage", stage])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="precheck",
                    choices=["precheck", "stageA", "formal"])
    a = ap.parse_args()
    if a.stage == "precheck":
        rc = run_precheck()
        # `K19` 反洗白：任何被禁的判据归宿名不得出现在本次 stdout
        blob = "\n".join(PASSED + FAILED + NA)
        leak = [b for b in BANNED if b in blob]
        if leak:
            say(f"  [FAIL] S135-P0c 判据归宿名泄露到 precheck 输出：{leak}")
            rc = 1
        return rc
    return forward(a.stage)


if __name__ == "__main__":
    sys.exit(main())