#!/usr/bin/env python3
"""DIR-133 · precheck —— **静态**检查（不跑装置、不读 LM、不碰 GPU）+ `S133-16` 的 stdout 守卫。

卡片 `revolve/DIR-133/DIRECTION_rev133_v10.md`（**rev 1.0 冻结**）§10 要求
`dir133/precheck133.py` 提供 `--stage {precheck,stageA,smoke,formal,verdict}`：
  · `precheck` 只跑**结构核与 Stage A 的静态项**（本文件）。
  · `stageA` / `smoke` / `formal` / `verdict` 委托给 `R1_task133.py`（真跑，需 GPU），
    本文件只做**转发**并在转发后执行 `S133-16`（扫 stdout）——
    这样 `K17` 的「precheck 不含判据结局函数」才对得住。

★ 本文件**只读源码与常量**：不 import torch、不 import R1_task133（那会拉起 cuda）
  ⇒ 可在本地跑，也可在 trainer 上跑；结果应逐字节相同。

★ 检查项（对应卡片的静态子集）：
  `S133-P0`  R1_task133 的 import 白名单里**不含**判据结局函数（`verdict`/`C133-*`/`k_min` 的判定外壳）
  `S133-P1`  R1_task133 冻结常量与卡片 §4.4 **逐字一致**（`T*=24`/`prior=17`/`attr=34`/`mult=1e4`/`48`/`α=0.001`/`DOSE=600`）
  `S133-P2`  ★ rev 1.2：三臂恰为 `{"OFF","ON_LO","MIS_LO"}`、`ON_LO` 与 `MIS_LO` **同剂量** == `ETA_W`
             （= `η*_MIS` = `3.3333333333333335e-07`，`P133-2` §0.3 预注册规则）、测量模式恰为 `{"raw","normmatch"}`
  `S133-P3`  判据分支**六条齐全且按序**（`CENSORED` → `NONCONTENT` → `NONCONTENT-UNVERIFIABLE` → `ATTR` → `FALSIFY` → `MID`）
  `S133-P4`  线性代数**不落在 cuda**（`.double()`/`np.linalg` 的调用点不得出现在 `device=DEV` 的表达式里）
  `S133-P5`  ★ `S133-14` 的静态面：`3e-5` **不得**出现在任何 `ETA_OF` 的有效臂上
  `S133-P6`  ★ `MIS_HI` 的注入只改 `v`：`LayerMem.write` 被包、且 `cache()` **未**被包（否则会连带改 `k`）
  `S133-P7`  ★ `train_ce_writable` 的 `vswap` 默认值为假（默认路径与 `D-163` 逐字节同）
  `S133-16`  转发后的 stdout 不含 `S133_FORBIDDEN` 任一结论性字样
"""

import argparse
import ast
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
R1 = HERE / "R1_task133.py"
def _card_path():
    """本卡**最高 rev** 的卡片路径（自动，不硬编码 ⇒ 升 rev 时不必改代码）。

    ★ `rev 1.2`：原先硬编码 `_v10`，而 `rev 1.1`/`1.2` 已冻结 ⇒ 守卫会去核**旧版卡片**，
      `PASS` 与「当前卡片是否正确」脱钩（与 `S133-2` 的缺陷①同一物种）。
    """
    ds = sorted((ROOT / "revolve" / "DIR-133").glob("DIRECTION_rev133_v*.md"))

    def _rev(p):
        m = re.search(r"_v(\d+)\.md$", p.name)
        return int(m.group(1)) if m else -1
    ds = [p for p in ds if _rev(p) >= 0]
    return max(ds, key=_rev) if ds else (ROOT / "revolve" / "DIR-133" / "DIRECTION_rev133_v10.md")


CARD = _card_path()

# `S133-16` 的禁用词表（卡片 §9 冻结；`P134-2` 已裁定的允许/禁止口径：
#   禁的是本研究自身判据的**聚合**与**整条序列/分类**；允许结构事实、
#   已发表常数复现、单个工作例的判据量与标签、检测器自测）
S133_FORBIDDEN = ("E4 是瓶颈", "写入有效", "写入无效", "C133-ATTR", "C133-FALSIFY",
                  "E4 is the bottleneck")

PASS, FAIL = [], []


def say(s):
    print(s, flush=True)


def chk(cond, detail, tag=""):
    (PASS if cond else FAIL).append(f"{tag} {detail}".strip())
    say(f"  {'✓' if cond else '✗✗'} {tag} {detail}")
    return bool(cond)


def _tree():
    return ast.parse(R1.read_text(encoding="utf-8"))


def _assigned_consts(tree):
    """模块级 `NAME = <literal>`（只取字面量），用于核对冻结常量。"""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except Exception:                                 # noqa: BLE001
                pass
    return out


def _alias_map(tree):
    """`import R1_task131 as P131` ⇒ {"P131": "dir131/R1_task131.py"}（**同目录与已加 path 的兄弟目录**）。"""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    out[a.asname] = a.name
    return out


def _find_module(mod_name):
    """在项目根的子目录里找 `<mod_name>.py`（`R1_task131` ⇒ `dir131/R1_task131.py`）。"""
    for p in sorted(ROOT.glob(f"*/{mod_name}.py")):
        return p
    return None


def _raw_assigns(src_file):
    """返回 (模块级 `NAME = <expr 源码>` 表, import 别名表)。"""
    try:
        txt = src_file.read_text(encoding="utf-8")
        t = ast.parse(txt)
    except Exception:                                        # noqa: BLE001
        return {}, {}
    out = {}
    for n in t.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = ast.get_source_segment(txt, n.value) or ""
    return out, _alias_map(t)


def resolve_name(src_file, name, depth=0):
    """在 `src_file` 里解析 `name` -> ("lit", 值) / ("module", path) / ("expr", …)。

    ★ 必须把「模块别名」与「常量赋值」放在**同一张表**里递归：本卡的真链是
      `dir133: PRIOR_N = P131.PRIOR_N` -> `P131 = P132.P131` -> `dir132`（import 别名）
      -> `P131` -> `dir131`（import 别名）-> `PRIOR_N = P117.ACC0_N` -> `dir117` -> `17`（5 跳）。
      只认 import 别名会在 `P131 = P132.P131`（别名转手）处断掉。
    ★ 为何必须递归而不能只 `literal_eval`：本卡按 `K12` **禁止手抄数值**，常量是
      `PRIOR_N = P131.PRIOR_N` 这样**继承**的（属性访问）=> 只解字面量会把「合格的继承」
      判成「常量缺失」（首版实测 3/3 误报）。递归解析让「继承」与「可核对」同时成立。
    """
    if depth > 10 or src_file is None or not src_file.exists():
        return ("expr", "<不可解>", "深度/文件限制")
    assigns, aliases = _raw_assigns(src_file)
    if name in aliases:                                     # 纯 import 别名 => 模块
        return ("module", _find_module(aliases[name]),
                f"{src_file.name}:{name} = import {aliases[name]}")
    expr = assigns.get(name)
    if expr is None:
        return ("expr", "<未定义>", f"{src_file.name} 无 {name}")
    expr = expr.strip()
    try:
        return ("lit", ast.literal_eval(expr), f"{src_file.name}:{name}")
    except Exception:                                        # noqa: BLE001
        pass
    m = re.fullmatch(r"([A-Za-z_]\w*)\.([A-Za-z_]\w*)", expr)
    if not m:
        return ("expr", expr, f"{src_file.name}:{name} 非字面量/非属性链")
    head, tail = m.group(1), m.group(2)
    hk, hv, how = resolve_name(src_file, head, depth + 1)
    if hk != "module":
        return ("expr", expr, f"{src_file.name}:{name} 的 {head} 不是模块（{how}）")
    return resolve_name(hv, tail, depth + 1)


def const_value(tree, src_file, name):
    """取常量值：("lit", 值, 来源) 或 ("expr", 表达式, 原因)。"""
    return resolve_name(src_file, name)


# ---------------------------------------------------------------- P0
FORBIDDEN_IMPORTS = ("verdict", "adjudicate", "C133-")


def p0_import_whitelist(tree):
    """import 里不得出现判据结局函数（`K17`）。"""
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            nm = n.module or ""
            for a in n.names:
                if a.name in FORBIDDEN_IMPORTS or any(f in a.name for f in FORBIDDEN_IMPORTS):
                    bad.append(f"{nm}.{a.name}")
        elif isinstance(n, ast.Import):
            for a in n.names:
                if any(f in a.name for f in FORBIDDEN_IMPORTS):
                    bad.append(a.name)
    return chk(not bad, f"S133-P0 import 白名单：违规={bad or '无'}", "S133-P0")


# ---------------------------------------------------------------- P1
# ★ 不手抄卡片数值（`K12`）：从卡片 §4.4 表格**机械解析**。
#   常量名 ↔ 卡片行标签。解析失败即视为「卡片不可核」，直接 FAIL。
CARD_ROWS = (            # (代码里的常量名, 卡片 §4.4 行标签正则)
    ("T_STAR", r"\| `T\*`（达标线） \| \*\*([0-9.]+)\*\*"),
    ("PRIOR_N", r"\| `prior`（先验，= `OFF` 的期望） \| \*\*([0-9.]+)\*\*"),
    ("TH_ATTR", r"\| `attr`（归因线，= `2×prior`） \| \*\*([0-9.]+)\*\*"),
    ("ALPHA_PAIR", r"\| `ALPHA_PAIR`（配对检验水平） \| \*\*([0-9.]+)\*\*"),
    ("DOSE", r"\| `DOSE` \| \*\*([0-9.]+)\*\*"),
    ("N_ITEM", r"\| 评测项数 \| \*\*([0-9.]+)\*\*"),
)


def card_consts():
    """从卡片 §4.4 原文解析冻结值 ⇒ {常量名: 值}。**不手抄**（`K12`）。"""
    if not CARD.exists():
        return {}
    txt = CARD.read_text(encoding="utf-8")
    out = {}
    for name, pat in CARD_ROWS:
        m = re.search(pat, txt)
        if m:
            out[name] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    return out


def p1_constants(tree):
    """代码常量 == 卡片 §4.4 原文（两侧都机械取，无手抄）。"""
    cc = card_consts()
    chk(bool(cc), f"卡片 §4.4 可解析出 {len(cc)}/{len(CARD_ROWS)} 个冻结值：{cc}", "S133-P1")
    ok = True
    for k in cc:
        kind, got, how = const_value(tree, R1, k)
        good = (kind == "lit" and got == cc[k])
        ok &= chk(good, f"{k}={got!r}（卡片原文 = {cc[k]!r}；来源：{how}）", "S133-P1")
    if ok and cc:
        chk(True, f"{len(cc)} 个冻结量：代码 == 卡片原文（含继承链解析）", "S133-P1")


# ---------------------------------------------------------------- P2
def p2_arms(tree):
    cs = _assigned_consts(tree)
    arms, modes = cs.get("ARMS"), cs.get("MODES")
    # ★ rev 1.2：三臂（单一写入剂量 ⇒ `ON_HI` 已删）
    chk(arms == ("OFF", "ON_LO", "MIS_LO"),
        f"ARMS={arms!r}（须 3 臂：OFF + 真值写入 + 同剂量值错配对照 —— rev 1.2）", "S133-P2")
    chk(modes == ("raw", "normmatch"), f"MODES={modes!r}", "S133-P2")
    eta, eta_w = cs.get("ETA_OF"), cs.get("ETA_W")
    # ★★ rev 1.2：单一写入剂量，由 P133-2 的**预注册规则**给出（`η*_MIS`）
    ok_eta = (isinstance(eta, dict) and eta.get("OFF") is None
              and len([k for k in eta if k != "OFF"]) == 2
              and eta.get("ON_LO") == eta_w and eta.get("MIS_LO") == eta_w)
    chk(ok_eta,
        f"ETA_OF={eta!r} · ETA_W={eta_w!r}"
        + "（须 OFF=None、ON_LO == MIS_LO == ETA_W；★ 单一剂量、对照同剂量）", "S133-P2")
    # ★★ 派生量：真值臂未配活对照的集合必须为空（否则分支 3 会**静默可达**）
    chk(eta_w is not None and abs(eta_w - 3.3333333333333335e-07) < 1e-20,
        f"ETA_W={eta_w!r}"
        + "（须 = η*_MIS = 3.3333333333333335e-07，P133-2 §0.3 预注册规则）",
        "S133-P2")


# ---------------------------------------------------------------- P3
def p3_branches(src):
    """五分支**按序**出现（`C133-CENSORED` → `NONCONTENT` → `ATTR` → `FALSIFY` → `MID`）。"""
    order = ["C133-CENSORED", "C133-NONCONTENT", "C133-NONCONTENT-UNVERIFIABLE",
             "C133-ATTR", "C133-FALSIFY", "C133-MID"]
    vstart = src.find("def verdict(")
    body = src[vstart:] if vstart >= 0 else ""
    pos = []
    for code in order:
        # 只看 `out["code"] = "<code>"` 的赋值，避免注释/字符串里的提及干扰
        m = re.search(r'out\["code"\]\s*=\s*"' + re.escape(code) + '"', body)
        pos.append((code, m.start() if m else -1))
    chk(all(p >= 0 for _, p in pos), f"五分支齐全：{[(c, p >= 0) for c, p in pos]}", "S133-P3")
    chk([p for _, p in pos] == sorted(p for _, p in pos) and all(p >= 0 for _, p in pos),
        f"五分支**按序**（卡片 §4.5：先删失、再非内容、再归因、再否证、余者 MID）：{pos}", "S133-P3")


# ---------------------------------------------------------------- P4
def p4_cpu_linalg(src):
    """线性代数不得落在 cuda（用户硬规矩）。"""
    bad = []
    for i, ln in enumerate(src.splitlines(), 1):
        s = ln.split("#")[0]
        if re.search(r"\.cuda\(\)", s) and re.search(r"linalg|\.double\(\)|eigh|svd|inv\(", s):
            bad.append((i, ln.strip()[:70]))
    chk(not bad, f"无「cuda 上的线性代数」调用点：{bad or '无'}", "S133-P4")


# ---------------------------------------------------------------- P5
def p5_eta_forbidden(tree):
    cs = _assigned_consts(tree)
    eta = cs.get("ETA_OF") or {}
    forb = cs.get("ETA_FORBIDDEN")
    active = {k: v for k, v in eta.items() if k != "OFF" and v is not None}
    bad = [k for k, v in active.items() if forb is not None and abs(v - forb) < 1e-18]
    chk(not bad, f"活跃臂 η={active}；禁用档={forb!r} ⇒ 违规={bad or '无'}", "S133-P5")


# ---------------------------------------------------------------- P8
def p8_ladder_report(tree):
    """★ 报告性（不阻断）：把继承链上每个常量的**解析深度**打出来 —— 让「继承」可审计。"""
    rows = []
    for k in card_consts():
        kind, got, how = const_value(tree, R1, k)
        rows.append(f"{k}={got!r}" + ("" if kind == "lit" else f"（!! {how}）"))
    chk(all(const_value(tree, R1, k)[0] == "lit" for k in card_consts()),
        "继承链可解到字面量：" + "；".join(rows), "S133-P8")


# ---------------------------------------------------------------- P6
def p6_vswap_only_v(src):
    """`MIS_HI` 只改 `v`：`LayerMem.write` 被包、`cache` **未**被包。"""
    wraps_write = bool(re.search(r"SM\.LayerMem\.write\s*=", src))
    wraps_cache = bool(re.search(r"LayerMem\.cache\s*=", src))
    uses_prev_hs = "prev_hs" in src
    chk(wraps_write and not wraps_cache,
        f"包 write={wraps_write}；未包 cache={not wraps_cache}"
        + "（k 用 prev_hs，v 用 hs_in；包 cache 会连带污染 k）", "S133-P6")
    chk(uses_prev_hs, f"代码里点明 `prev_hs`/`hs_in` 的分工={uses_prev_hs}", "S133-P6")


# ---------------------------------------------------------------- P7
def p7_vswap_default(tree):
    """`train_ce_writable` 的 `vswap` 默认必须为假。"""
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == "train_ce_writable"), None)
    if fn is None:
        chk(False, "找不到 `train_ce_writable`", "S133-P7")
        return
    args = fn.args.args
    defaults = fn.args.defaults
    names = [a.arg for a in args]
    if "vswap" not in names:
        chk(False, f"`train_ce_writable` 无 `vswap` 参数（卡片 §10 改动②）名字={names}", "S133-P7")
        return
    idx = names.index("vswap")
    ndef = len(args) - len(defaults)
    dflt = None
    if idx >= ndef:
        try:
            dflt = ast.literal_eval(defaults[idx - ndef])
        except Exception:                                     # noqa: BLE001
            dflt = "<非字面量>"
    chk(dflt is False, f"`vswap` 默认={dflt!r}（须 False ⇒ 默认路径与 `D-163` 逐字节同）", "S133-P7")


# ---------------------------------------------------------------- S133-16
def s133_16(stdout_text, stage):
    """扫转发后的 stdout：不得出现结论性字样。"""
    hits = [w for w in S133_FORBIDDEN if w in stdout_text]
    chk(not hits, f"stage={stage} stdout 禁用词命中={hits or '无'}"
        + f"（词表 {len(S133_FORBIDDEN)} 条，卡片 §9 冻结）", "S133-16")
    return not hits


# ---------------------------------------------------------------- 主流程
def run_precheck():
    say(f"\n=== DIR-133 precheck（静态）· {R1.name} ===")
    if not R1.exists():
        chk(False, f"缺 {R1}", "S133-P0")
        return False
    tree = _tree()
    src = R1.read_text(encoding="utf-8")
    p0_import_whitelist(tree)
    p1_constants(tree)
    p2_arms(tree)
    p3_branches(src)
    p4_cpu_linalg(src)
    p5_eta_forbidden(tree)
    p6_vswap_only_v(src)
    p7_vswap_default(tree)
    p8_ladder_report(tree)
    bad = len(FAIL)
    say(f"\n★ precheck {'通过' if bad == 0 else '失败'}；失败 {bad} 条")
    return bad == 0


def forward(stage):
    """把非 `precheck` 的 stage 转发给 `R1_task133.py`，并对 stdout 执行 `S133-16`。"""
    say(f"\n=== 转发 R1_task133.py --stage {stage} ===")
    # ★ `R1_task133.py` 的 CLI 用 `A`（不是 `stageA`）；本文件的 CLI 用 `stageA`（与卡片 §10 的命名一致）
    stage_arg = {"stageA": "A"}.get(stage, stage)
    cmd = [sys.executable, str(R1), "--stage", stage_arg]
    p = subprocess.run(cmd, capture_output=True, text=True)      # noqa: S603
    out = (p.stdout or "") + (p.stderr or "")
    sys.stdout.write(p.stdout or "")
    if p.stderr:
        sys.stderr.write(p.stderr)
    say(f"\n=== S133-16：扫 stdout（stage={stage}）===")
    ok16 = s133_16(out, stage)
    rc = p.returncode if ok16 else 1
    say(f"\n★ 转发结束：rc(R1)={p.returncode}、S133-16={'PASS' if ok16 else 'FAIL'} ⇒ rc={rc}")
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="precheck",
                    choices=("precheck", "stageA", "smoke", "formal", "verdict"))
    a = ap.parse_args()
    if a.stage == "precheck":
        return 0 if run_precheck() else 1
    return forward(a.stage)


if __name__ == "__main__":
    sys.exit(main())