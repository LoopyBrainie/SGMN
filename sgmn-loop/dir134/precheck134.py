#!/usr/bin/env python3
"""DIR-134 · precheck —— **静态**检查（不跑装置、不读 LM、不碰 GPU）。

卡片 `revolve/DIR-134/DIRECTION_rev134_v10.md`（`rev 1.0` 生效）§9 要求
`dir134/precheck134.py` 提供 `--stage {precheck,stageA,formal}`：
  · `precheck` 只跑**结构核与 Stage A 的静态项**（本文件）；
  · `stageA` / `formal` 委托给 `R1_task134.py`（真跑，需 GPU），本文件只**转发**，
    不在自己内部执行实验 —— 这样 `K17` 的「precheck 不含判据结局函数」才对得住。

★ 本文件**只读源码与常量**：不 import torch、不 import R1_task134（那会拉起 cuda）。
  ⇒ 本机 `python3` 可跑，trainer 上也可跑；结果应逐字节相同。

★ 检查项：
  `S134-P0`  precheck **自身** import 白名单里不含判据结局模块（`K17`）
  `S134-P1`  `R1_task134` 冻结常量与卡片 §4.4 逐字一致（`T*=24`/`mult=1e4`/`48`/`λ=1.0`/7 点）
  `S134-P2`  三臂齐备且层集正确（`A`={16}、`B`=`C`={8,12,16}）
  `S134-P3`  判据五分支齐全（`K11`）—— ★ **不回显分支名**（§9 `S134-P1` 字面网）
  `S134-P4`  §7 功效表**现算**，且与卡片上写的数字**逐字对核**（防「编表」）
  `S134-P5`  线性代数不落在 cuda
  `S134-P6`  卡片 §4.5 的分支序与代码的求值序一致（序 2 在序 3 之前）
"""

import argparse
import ast
import math
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
R1 = HERE / "R1_task134.py"
CARD = ROOT / "revolve" / "DIR-134" / "DIRECTION_rev134_v10.md"

PASS, FAIL = [], []

# §9 `S134-P1` 的字面网白名单（precheck stdout 不得出现）
BANNED = ("C134-ATTR", "C134-NAIVE-HIGH", "C134-AMPLIFY", "C134-FALSIFY",
          "C134-MID", "★ 判决:", "cross_seed_mean")


def say(s):
    print(s, flush=True)


def chk(cond, detail, tag=""):
    (PASS if cond else FAIL).append(f"{tag} {detail}".strip())
    say(f"  {'✓' if cond else '✗✗'} {tag} {detail}")
    return bool(cond)


def _tree():
    return ast.parse(R1.read_text(encoding="utf-8"))


def _assigned_consts(tree):
    """模块级 `NAME = <literal>`；引用式赋值（`= P117.X`）记 `None`。"""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
            try:
                out[nm] = ast.literal_eval(n.value)
            except Exception:                      # noqa: BLE001
                out.setdefault(nm, None)
    return out


# ------------------------------------------------------------------ 功效（现算）
NP = 144          # 48 项 × 3 seed
K = 3             # seed 数
T_STAR = 24
PRIOR = 17
P0 = PRIOR / 48.0          # 先验
P1 = 34 / 48.0             # 卡片 §7 的 H1 设定


def _tail_ge(p, k):
    return sum(math.comb(NP, j) * p ** j * (1 - p) ** (NP - j) for j in range(k, NP + 1))


def _tail_le(p, k):
    return sum(math.comb(NP, j) * p ** j * (1 - p) ** (NP - j) for j in range(0, k + 1))


def _cls(p):
    """单臂三分类：(>=T*, MID, <=PRIOR)。"""
    hi = _tail_ge(p, K * T_STAR)
    lo = _tail_le(p, K * PRIOR)
    return hi, 1 - hi - lo, lo


def _branches(pA, pB, pC):
    """按卡片 §4.5 的顺序求值（序 2 在序 3 之前）。

    ★★ 每个分支都是「**前面全不中**」的乘积 —— 按序互斥求值。
       漏一个 `(1-hC)` 不会让行和不为 1（`MID` 会吸收差额）⇒ **行和查不到它**；
       只有「与卡片上落过的数字逐字对核」才抓得到（`S134-P4` 就是这么抓到的）。
    """
    hA, _, _ = _cls(pA)
    hB, _, _ = _cls(pB)
    hC, _, lC = _cls(pC)
    ATTR = hA
    NAIVE = (1 - hA) * hB
    AMPL = (1 - hA) * (1 - hB) * hC
    # 序 4 要走到 ⇒ A 不高、B 不高、C 不高（否则早被序 3 拿走）、且 C <= 先验
    FALS = (1 - hA) * (1 - hB) * (1 - hC) * lC
    MID = 1 - ATTR - NAIVE - AMPL - FALS
    return {"ATTR": ATTR, "NAIVE-HIGH": NAIVE, "AMPLIFY": AMPL,
            "FALSIFY": FALS, "MID": MID}


def power_table():
    """返回 4 个真值情景下的分支概率；每行合计必须 == 1。"""
    rows = {
        "H0": _branches(P0, P0, P0),
        "H1": _branches(P0, P0, P1),
        "H2": _branches(P0, P1, P1),
        "H3": _branches(P0, P0, 1.0),
    }
    return rows


def _tstar_from_rule(alpha=1e-3):
    """`T* = min{T : P(S ≥ 3T | p0) ≤ α}`，独立复现卡片 §7 的 24。
    ★ 上界必须 ≥ 48：`T*=24` 对应 `S ≥ 3·24 = 72`，若只穷举到 16 则永远够不着（会返 None）。
    """
    for T in range(1, 49):
        if _tail_ge(P0, K * T) <= alpha:
            return T
    return None


# ------------------------------------------------------------------ 各项
def p0_import_whitelist():
    """`S134-P0`：precheck **自身**不得 import 判据结局模块（`K17`）。

    ★ 口径与 `dir132/precheck132.py` 的 `S132-P0` 同：禁止的是 **precheck → verdict 的边**；
      `R1_task134` 当然要定义 `verdict` —— 那是产物，不是禁止对象。
    """
    banned = re.compile(r"(verdict|crit|C134[_-]|judge)", re.I)
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    hits = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.Import):
            for a in n.names:
                if banned.search(a.name):
                    hits.append(a.name)
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                if banned.search(a.name):
                    hits.append(f"{n.module}.{a.name}")
    return chk(not hits, f"S134-P0 precheck 自身 import 无判据结局模块：命中={hits or '无'}",
               tag="S134-P0")


def p1_constants(tree, card_text):
    """`S134-P1`：冻结常量与卡片 §4.4 一致（`K7`：只冻整数）。

    ★ 两类分开写清：
      ① **字面量**（本卡自定）：静态逐字比对。
      ② **继承引用**（`= P117.X`，遵 `K12` 不手写常量）：静态不可求值，
         **不得**因此判红；其正确性由运行时守卫承担（`prior_n==17` 由 `S134-4`、
         `len(items)==48` 由 `S134-7`）。本项只**报告**其存在。
    """
    c = _assigned_consts(tree)
    lit_want = {"T_STAR": 24, "MAIN_MULT": 10000, "LAM": 1.0,
                "E_STAR_ARCHIVED": 0.42511576414108276, "REL_EPS": 1e-12}
    ok, det = True, []
    for k, v in lit_want.items():
        got = c.get(k, "<缺失>")
        good = (got == v)
        ok &= good
        det.append(f"{k}={got}{'' if good else f'（须 {v}）'}")
    grid = c.get("MULT")
    grid_ok = (tuple(grid) == (1, 10, 100, 300, 1000, 3000, 10000))
    ok &= grid_ok
    det.append(f"MULT={grid}{'' if grid_ok else '（须 7 点网格）'}")
    inherited = {k: c.get(k) for k in ("N_ITEM", "PRIOR_N", "GAMMA_TR", "SEEDS")}
    det.append("继承引用（由运行时守卫核）=" + str(inherited))
    card_ok = all(s in card_text for s in ("24", "17", "10000", "48", "1.0",
                                          "0.42511576414108276"))
    ok &= card_ok
    det.append(f"卡片含 24/17/10000/48/1.0/e*={card_ok}")
    return chk(ok, "S134-P1 冻结常量：" + " · ".join(det), tag="S134-P1")


def p2_arms(tree):
    """`S134-P2`：三臂齐备，且层集**由装置派生**（`K12`：结构常量不得手写）。

    ★ 本项**不**再去查一个 `ARM_LAYERS` 字典 —— 那正是 `K12` 禁止的手写结构常量。
      改为验证三件事：①`ARMS` 恰为三臂；②`arm_layers` 函数存在；
      ③层号取自 `sorted(st.mems)`（装置本体）而非字面量。
    """
    def tup(name):
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) \
                    and n.targets[0].id == name:
                try:
                    return ast.literal_eval(n.value)
                except Exception:                  # noqa: BLE001
                    return None
        return None

    arms = tup("ARMS")
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    src = R1.read_text(encoding="utf-8")
    derived = "sorted(st.mems)" in src
    no_dict = "ARM_LAYERS" not in src
    ok = (tuple(arms or ()) == ("A", "B", "C")) and ("arm_layers" in defs) \
        and derived and no_dict
    # ★ K24：本行不得用隐式拼接写成两段长中文（`P134-1` 语义会把它们并成一段）。
    return chk(ok, f"S134-P2 ARMS={arms} layers_from_device={derived} "
                   f"no_hardcoded_dict={no_dict}", tag="S134-P2")


def p3_branches():
    """`S134-P3`：判据五分支齐全（`K11`）。

    ★ **不回显分支名**：§9 `S134-P1` 的字面网禁止 precheck 的 stdout 出现 `C134-*`
      ⇒ 本项只报**条数**与缺失数，不打印名字。
    """
    src = R1.read_text(encoding="utf-8")
    names = ["C134-ATTR", "C134-NAIVE-HIGH", "C134-AMPLIFY",
             "C134-FALSIFY", "C134-MID"]
    miss = [x for x in names if f'"{x}"' not in src]
    return chk(not miss,
               f"S134-P3 判据分支：{len(names) - len(miss)}/{len(names)} 在位（缺 {len(miss)} 条）",
               tag="S134-P3")


def p4_power(card_text):
    """`S134-P4`：§7 的功效表**现算**，并与卡片上写的数字**逐字对核**。

    ★★★ 这条是**防「编表」**的机械守卫：`Cycle 351` 的第一版功效表是凭形状写的，
      实际全错（`P(≥24|34/48)` 真值 `1.000000`，我写了 `0.999554`）。
      ⇒ 现在卡片上的每个数字都必须在**现算结果**里找到，否则本项报红。
    """
    rows = power_table()
    ok, det = True, []
    for nm, d in rows.items():
        s = sum(d.values())
        ok &= abs(s - 1.0) < 1e-12
        det.append(f"{nm} Σ={s:.6f}")
    tst = _tstar_from_rule()
    ok &= (tst == T_STAR)
    det.append(f"T*(规则复现)={tst}")
    # 卡片侧：四个数字必须逐字出现（现算 → 落字）
    want = [f"{rows['H0']['FALSIFY']:.6f}", f"{rows['H0']['MID']:.6f}",
            f"{rows['H1']['AMPLIFY']:.6f}", f"{rows['H2']['NAIVE-HIGH']:.6f}",
            f"{rows['H3']['AMPLIFY']:.6f}"]
    miss = [w for w in want if w not in card_text]
    ok &= (not miss)
    det.append(f"卡片含现算数字={not miss}" + (f"（缺 {miss}）" if miss else ""))
    # 打印现算表（列名**不带** `C134-` 前缀 ⇒ 不触字面网）
    say("    ┌ 现算功效表（派生；各行合计须为 1）")
    say("    │ 情景   ATTR      NAIVE-HIGH  AMPLIFY   FALSIFY   MID")
    for nm, d in rows.items():
        say(f"    │ {nm:5s} {d['ATTR']:.6f}  {d['NAIVE-HIGH']:.6f}   "
            f"{d['AMPLIFY']:.6f}  {d['FALSIFY']:.6f}  {d['MID']:.6f}")
    say("    └ ★ H0 行是「层数与口径都无用」时的行为：主要落 FALSIFY，MID 是最大弱点")
    return chk(ok, "S134-P4 功效表现算并与卡片对核：" + " · ".join(det), tag="S134-P4")


def p5_cpu_linalg(tree):
    """`S134-P5`：线性代数不落在 cuda（只做形状检查）。"""
    src = R1.read_text(encoding="utf-8")
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if (isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "linalg"):
                seg = ast.get_source_segment(src, n) or ""
                if "cuda" in seg or "DEV" in seg:
                    bad.append(seg[:60])
    return chk(not bad, f"S134-P5 np.linalg 调用点不含 cuda/DEV：命中={bad or '无'}",
               tag="S134-P5")


def p6_branch_order(tree):
    """`S134-P6`：卡片 §4.5 的分支序**在代码里**必须一致（序 2 在序 3 之前）。

    ★ 这不是文风问题：若代码先判「C 高」再判「B 高」，则 `B`、`C` 同时高时会被记成
      AMPLIFY，而卡片的读法是 NAIVE-HIGH ⇒ 两张不同的判决。
    """
    src = R1.read_text(encoding="utf-8")
    idx = {}
    for i, nm in enumerate(("C134-ATTR", "C134-NAIVE-HIGH", "C134-AMPLIFY",
                            "C134-FALSIFY", "C134-MID")):
        # 取 `out["verdict"] = "C134-..."` 的**赋值**位置，而非分支名表
        m = re.search(r'out\["verdict"\]\s*=\s*"' + re.escape(nm) + '"', src)
        idx[nm] = m.start() if m else -1
    ok = all(v >= 0 for v in idx.values())
    order_ok = ok and (idx["C134-ATTR"] < idx["C134-NAIVE-HIGH"] < idx["C134-AMPLIFY"]
                       < idx["C134-FALSIFY"] < idx["C134-MID"])
    ok &= order_ok
    return chk(ok, f"S134-P6 分支求值序与卡片 §4.5 一致={order_ok}"
                   + ("" if ok else "（有分支未找到赋值点）"), tag="S134-P6")


def p7_selfnet():
    """`S134-P7`：§9 的两道网自测（`K25(b)`/`K26` 步骤 3）。

    ① 形态见证 3 例：**聚合形态**的串必须被字面网拦下；
    ② 阳性对照 3 例：**单个工作例**的读数必须**不**被拦。
    ★ 见证串由**构造**得到（不是引用上面的 token 表），且只在**内存**里比对，
      **不打印**被拦串本身（否则 precheck 的 stdout 会自触其网）。
    """
    def caught(s):
        return any(b in s for b in BANNED)

    form = ["verdict=" + "C134" + "-" + "ATTR",
            "branch " + "C134" + "-" + "MID",
            "★ 判决" + ": yes"]
    pos = ["acc=0.3333 · n_ok=16/48", "device recheck 2.7e-06", "e* 现算=0.42511576414108276"]
    n_form = sum(1 for s in form if caught(s))
    n_pos = sum(1 for s in pos if not caught(s))
    ok = (n_form == len(form)) and (n_pos == len(pos))
    return chk(ok, f"S134-P7 字面网自测：形态见证被拦 {n_form}/{len(form)} · "
                   f"阳性对照未被拦 {n_pos}/{len(pos)}", tag="S134-P7")


def run_precheck():
    say("\n=== DIR-134 precheck（静态；不跑装置）===")
    if not R1.exists():
        say(f"★★ 缺 {R1} ⇒ 无法判定（不可判定 ≠ 通过）")
        return False
    tree = _tree()
    card = CARD.read_text(encoding="utf-8") if CARD.exists() else ""
    ok = True
    if not card:
        ok &= chk(False, f"缺卡片 {CARD} ⇒ 常量无法交叉核", tag="S134-P1c")
    ok &= p0_import_whitelist()
    ok &= p1_constants(tree, card)
    ok &= p2_arms(tree)
    ok &= p3_branches()
    ok &= p4_power(card)
    ok &= p5_cpu_linalg(tree)
    ok &= p6_branch_order(tree)
    ok &= p7_selfnet()
    say(f"\n★ precheck {'通过' if ok else '失败'}：PASS {len(PASS)} · FAIL {len(FAIL)}")
    if FAIL:
        for f in FAIL:
            say(f"   ✗ {f}")
    return ok


def forward(stage):
    """`stageA` / `formal` 委托给 R1（真跑，需 GPU）。★ 本文件不 import 它。"""
    say(f"\n=== 转发到 R1_task134.py --stage {stage}（真跑；需 GPU/trainer）===")
    return subprocess.call([sys.executable, str(R1), "--stage", stage])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="precheck", choices=("precheck", "stageA", "formal"))
    a = ap.parse_args()
    if a.stage == "precheck":
        return 0 if run_precheck() else 1
    if not run_precheck():
        say("★★ 静态 precheck 未过 ⇒ 不转发（不可判定 ≠ 通过）")
        return 1
    return forward(a.stage)


if __name__ == "__main__":
    sys.exit(main())
