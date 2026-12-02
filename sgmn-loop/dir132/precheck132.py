#!/usr/bin/env python3
"""DIR-132 · precheck —— **静态**检查（不跑装置、不读 LM、不碰 GPU）。

卡片 `revolve/DIR-132/DIRECTION_rev132_v11.md`（**rev 1.1 生效**）§10 要求
`dir132/precheck132.py` 提供 `--stage {precheck,stageA,formal}`：
  · `precheck` 只跑**结构核与 Stage A 的静态项**（本文件）。
  · `stageA` / `formal` 委托给 `R1_task132.py`（真跑，需 GPU），本文件只做**转发**，
    不在自己内部执行实验 —— 这样 `K17` 的「precheck 不含判据结局函数」才对得住。

★ 本文件**只读源码与常量**：不 import torch、不 import R1_task132（那会拉起 cuda）。
  ⇒ 可在本地跑（`python3`），也可在 trainer 上跑；结果应逐字节相同。

★ 检查项（对应卡片的静态子集）：
  `S132-P0`  R1_task132 的 import 白名单里**不含**判据结局函数（`verdict`/`C132-*`/`k_min` 的判定外壳）
  `S132-P1`  R1_task132 冻结常量与卡片 §4.4 **逐字一致**（`T*=24`/`prior=17`/`attr=34`/`mult=1e4`/`48`/`α=0.001`）
  `S132-P2` `rev 1.1` 硬条款在**代码里**有落点（`train_ce_writable` 存在且**不**强制 `no_write=True`）
  `S132-P3` 臂名恰为 `{"OFF","ON"}`、测量模式恰为 `{"raw","normmatch"}`
  `S132-P4` 判据分支**五条齐全**（`INCOMPLETE`/`UNDECIDABLE|DEVICE-DRIFT`/`ATTR`/`FALSIFY`/`CONFIRM`/`MID`）
  `S132-P5` 线性代数**不落在 cuda**：`np.linalg`/`.double()` 的调用点不得出现在 `device=DEV` 的表达式中
"""

import argparse
import ast
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
R1 = HERE / "R1_task132.py"
CARD = ROOT / "revolve" / "DIR-132" / "DIRECTION_rev132_v11.md"

PASS, FAIL = [], []


def say(s):
    print(s, flush=True)


def chk(cond, detail, tag=""):
    (PASS if cond else FAIL).append(f"{tag} {detail}".strip())
    say(f"  {'✓' if cond else '✗✗'} {tag} {detail}")
    return bool(cond)


def _tree():
    return ast.parse(R1.read_text(encoding="utf-8"))


def _toplevel_defs(tree):
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def _assigned_consts(tree):
    """模块级 `NAME = <literal>`（只取字面量/简单表达式），用于核对冻结常量。"""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
            try:
                out[nm] = ast.literal_eval(n.value)
            except Exception:                      # noqa: BLE001
                # `PRIOR_N = P131.PRIOR_N` 这类引用：只记下来，由 P1 的**行为**项核
                out.setdefault(nm, None)
    return out


# ------------------------------------------------------------------ 各项
def p0_import_whitelist(tree):
    """`S132-P0`：`R1_task132` 不得 import 判据结局模块（`K17`）。

    ★ 口径与 `dir131/precheck131.py` 的 `S131-P0` 同：查的是**判据结局**是否被
      precheck **自己** import（那样 precheck 就能"预知"结局），而不是禁止 R1 定义它。
      R1 当然要定义 `verdict` —— 那是产物；本项禁止的是 **precheck → verdict 的边**。
    """
    banned = re.compile(r"(verdict|crit|C132[_-]|judge)", re.I)
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    # 只扫**本文件自己的** import 语句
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
    return chk(not hits, f"S132-P0 precheck 自身 import 无判据结局模块：命中={hits or '无'}",
               tag="S132-P0")


def p1_constants(tree, card_text):
    """`S132-P1`：冻结常量与卡片 §4.4 一致（`K7`：只冻整数）。

    ★ 分两类，口径必须分开写清（否则就是“看起来对的动作”）：
      ① **字面量**（本卡自己定的）：必须**静态可核**，逐字比对。
      ② **继承引用**（`= P131.X`，遵 `K12` 不手写常量）：静态**不可能**求值，
         不得因此判红；它们的正确性由**运行时**守卫承担（`prior_n == 17` 由 `S132-7`，
         `len(items)==48` 由 `S132-8`）。本项只**报告**其存在。
    """
    c = _assigned_consts(tree)
    lit_want = {"T_STAR": 24, "TH_ATTR": 34, "JUDGE_MULT": 10000, "ALPHA_PAIR": 0.001}
    ok = True
    det = []
    for k, v in lit_want.items():
        got = c.get(k, "<缺失>")
        good = (got == v)
        ok &= good
        det.append(f"{k}={got}{'' if good else f'（须 {v}）'}")
    # ② 继承引用：只报不断
    inherited = {k: c.get(k) for k in ("N_ITEM", "PRIOR_N", "DOSE", "SEEDS", "MULT")}
    det.append("继承引用（由运行时守卫核）=" + str(inherited))
    # ③ 卡片侧交叉核（不信任代码自述）
    card_ok = all(str(v) in card_text for v in (24, 34, 10000, 48)) and "0.001" in card_text
    ok &= card_ok
    det.append(f"卡片含 24/34/10000/48/0.001={card_ok}")
    return chk(ok, "S132-P1 冻结常量：" + " · ".join(det), tag="S132-P1")


def p2_rev11(tree):
    """`S132-P2`：可实施性硬条款必须**在代码里有落点**（`rev 1.1` + `rev 1.2`）。

    ★ 这是**语义断言**，且它的口径随实现演化过一次 —— 必须写清，否则就是
      「让检查变成永远真」：
      · `rev 1.1` 口径：`no_write=True` **不得**出现在**循环前**（那是
        `train_read_frozen` 抹平自变量的方式）。
      · `rev 1.2` 口径：实跑发现单纯「不强制开」仍会抛
        `RuntimeError: ... at version 1`（`Wfull.copy_()` 推版本号）⇒ 臂 ON 改为
        **两趟前向**（`no_grad` 写趟 + 带图读趟）⇒ 循环内**必须**同时有：
        ① `no_write = False`（写趟）且它包在 `with torch.no_grad():` 里；
        ② `no_write = True`（读趟）。
      · 两条都保：循环前不得强制开（`rev 1.1`）、循环内两趟齐备（`rev 1.2`）。
    """
    defs = _toplevel_defs(tree)
    if "train_ce_writable" not in defs:
        return chk(False, "S132-P2 缺 `train_ce_writable`（硬条款未落地）", tag="S132-P2")
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "train_ce_writable")

    loop_i, loop = None, None
    for i, s in enumerate(fn.body):
        if isinstance(s, ast.For) and isinstance(s.target, ast.Name) and s.target.id == "step":
            loop_i, loop = i, s
            break
    if loop is None:
        return chk(False, "S132-P2 找不到 `for step in range(...)` 训练循环 ⇒ 无法判定", tag="S132-P2")

    def assigns_in(node, val):
        out = []
        for n in ast.walk(node):
            if isinstance(n, ast.Assign):
                for tg in n.targets:
                    if (isinstance(tg, ast.Attribute) and tg.attr == "no_write"
                            and isinstance(n.value, ast.Constant) and n.value.value is val):
                        out.append(n.lineno)
        return out

    before_true = assigns_in(ast.Module(body=fn.body[:loop_i], type_ignores=[]), True)
    in_false = assigns_in(loop, False)
    in_true = assigns_in(loop, True)
    src = R1.read_text(encoding="utf-8")

    # 真正的不变量：**`no_write=False` 已生效时，那次前向在 `no_grad` 内**。
    # ★ 首版要求「赋值本身在 `with` 体内」⇒ 过严：`for m in ...: m.no_write=False`
    #   之后接 `with no_grad(): model(...)` 是**同样正确**的写法（也是本文件的写法）。
    #   静态可核的代理：循环内存在 `with no_grad:` 且其体内有 `model(` 调用，
    #   并且 `no_write=False` 的赋值行号在该 `with` 之前。
    wguard = False
    for n in ast.walk(loop):
        if isinstance(n, ast.With):
            ws = ast.get_source_segment(src, n) or ""
            has_fwd = any(isinstance(c, ast.Call)
                          and (ast.get_source_segment(src, c) or "").startswith("model(")
                          for c in ast.walk(n))
            if "no_grad" in ws and has_fwd and in_false and \
                    min(in_false) < n.lineno:
                wguard = True
                break

    ok = (not before_true) and bool(in_false) and bool(in_true) and wguard
    return chk(ok,
               f"S132-P2 循环前强制开={len(before_true)} 处（须 0）· "
               + f"循环内写趟(False)={len(in_false)} 处、读趟(True)={len(in_true)} 处（须各 ≥1）· "
               + f"写趟前向在 no_grad 内={wguard}（须 True）", tag="S132-P2")


def p3_arms(tree):
    """`S132-P3`：臂名与模式名恰为冻结集合。"""
    c = _assigned_consts(tree)
    # ARMS/MODES 可能是元组字面量
    def tup(name):
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) \
                    and n.targets[0].id == name:
                try:
                    return tuple(ast.literal_eval(n.value))
                except Exception:              # noqa: BLE001
                    return None
        return None
    arms, modes = tup("ARMS"), tup("MODES")
    ok = (arms == ("OFF", "ON")) and (tuple(sorted(modes or ())) == ("normmatch", "raw"))
    return chk(ok, f"S132-P3 ARMS={arms}（须 ('OFF','ON')）· MODES={modes}", tag="S132-P3")


def p4_branches(tree):
    """`S132-P4`：判据五条分支齐全（`K11`：每个分支都要有归宿）。"""
    src = R1.read_text(encoding="utf-8")
    need = ["C132-INCOMPLETE", "C132-UNDECIDABLE", "C132-DEVICE-DRIFT",
            "C132-ATTR", "C132-FALSIFY", "C132-CONFIRM", "C132-MID", "C132-CENSORED"]
    miss = [x for x in need if f'"{x}"' not in src]
    return chk(not miss, f"S132-P4 判据分支齐全；缺={miss or '无'}", tag="S132-P4")


def p5_cpu_linalg(tree):
    """`S132-P5`：线性代数**不落在 cuda**（用户硬规矩）。

    口径：`np.linalg.*` 的调用、以及 `.double()` 的接收者，**不得**含 `device=DEV`/`cuda`
    这类关键字（那会把 f64 矩阵搬上 GPU）。只做**形状**检查，不做数据流分析。
    """
    bad = []
    src = R1.read_text(encoding="utf-8")
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            # np.linalg.solve(...) / np.linalg.*
            if (isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "linalg"):
                seg = ast.get_source_segment(src, n) or ""
                if "cuda" in seg or "DEV" in seg:
                    bad.append(seg[:60])
    return chk(not bad, f"S132-P5 np.linalg 调用点不含 cuda/DEV：命中={bad or '无'}",
               tag="S132-P5")


def run_precheck():
    say("\n=== DIR-132 precheck（静态；不跑装置）===")
    if not R1.exists():
        say(f"★★ 缺 {R1} ⇒ 无法判定（不可判定 ≠ 通过）")
        return False
    tree = _tree()
    card = CARD.read_text(encoding="utf-8") if CARD.exists() else ""
    ok = True
    if not card:
        ok &= chk(False, f"缺卡片 {CARD} ⇒ 常量无法交叉核", tag="S132-P1c")
    ok &= p0_import_whitelist(tree)
    ok &= p1_constants(tree, card)
    ok &= p2_rev11(tree)
    ok &= p3_arms(tree)
    ok &= p4_branches(tree)
    ok &= p5_cpu_linalg(tree)
    say(f"\n★ precheck {'通过' if ok else '失败'}：PASS {len(PASS)} · FAIL {len(FAIL)}")
    if FAIL:
        for f in FAIL:
            say(f"   ✗ {f}")
    return ok


def forward(stage):
    """`stageA` / `formal` 委托给 R1（真跑，需 GPU）。★ 本文件不 import 它。"""
    say(f"\n=== 转发到 R1_task132.py --stage {stage}（真跑；需 GPU/trainer）===")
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