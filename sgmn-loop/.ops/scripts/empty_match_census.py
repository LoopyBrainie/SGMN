#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""empty_match_census.py —— 「空值当匹配」缺陷普查枚举器（P135-60）

**为什么有这个脚本**：Cycle 315 的 Stage A 检查器打印过 `✓ A3 钉住件 md5 == 基线`，
而那是**假的** —— 当时根级包不存在（上一轮 red 的 EXIT trap 把包改名撤进
`.ops/archive/*.stale-rc15-*`），`md5sum` 两路都返回**空**，于是 `[ "" = "" ]` **成立** ⇒ 判绿。
缺陷类是：**一次测量没有发生，而检查把这个「没有」当成了「相等/达标」。**

**对象**（按任务书原话）：比较两个**由命令产生、可能为空**的值。因此本脚本不枚举
「纯内存算术」（如 `len(x) == 0` 里 x 是本函数内建好的 list），那不是「由命令产生」。
它枚举的是**数据来自 I/O 的比较点**：文件读取、子进程、目录枚举、正则、dict 取值、
环境变量、命令替换。这类值的缺失**不代表零**，只代表**没测到**。

**输出**：canonical 行（`site<TAB>file:line<TAB>lang<TAB>op<TAB>left<TAB>right<TAB>taint<TAB>direction`），
逐行排序、不含时间戳 ⇒ 两次运行逐字节可比。

**taint 语义**
  io        该侧直接来自 I/O 调用（读取/子进程/枚举/正则/环境）
  io-var    该侧是一个变量，其赋值右侧含 I/O 调用（传递深度 ≤ Taint.DEPTH）
  empty-const 该侧是空字面量（`""` / `None` / `0`），即「拿空当期望值」
  local     纯内存表达式（**不计入缺陷类**，仅列出以证明「我们看过它」）

**direction 语义**（比较成立时的含义，决定空值会造成假绿还是假红）
  pass        成立 ⇒ 通过（`X || die` / `if X: ok`）——**空值成立 = 假绿（危险）**
  act         成立 ⇒ 执行动作（`X && do_something` / `if X: warn`）
  unknown     无法机械判定（须人工判，表里必须给出结论）

用法:
  empty_match_census.py [--root DIR] [--selftest] [--json]
  --selftest   用**已知判例**验证本枚举器有视力（Cycle 315 的 `[ "" = "" ]` 等）
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys

# ── 空字面量：TRUE 缺席。★ 刻意**不含** `0` / `"0"` / `"none"` —— 那是**值**不是缺席。
#    把零当缺席会制造假阳性（`[ "${X:-1}" = "0" ]` 会被误报），
#    而真正的危险在**另一侧**（`$X` 为空时 `!= "0"` 成立 ⇒ 假绿），由 taint 捕获。
EMPTY_CONSTS = {"", None}

# ── 判定「这个调用是 I/O」的allowlist（宁可宽，宽了只会多列几行让人判，漏了才是缺陷）
IO_CALLS = {
    # 文件/路径
    "open", "read_text", "read_bytes", "readlines", "read", "exists", "isfile",
    "isdir", "islink", "getsize", "stat", "lstat", "realpath", "listdir", "walk",
    "glob", "iglob", "rglob", "iterdir", "scandir", "load", "loads", "readlink",
    # 子进程
    "run", "check_output", "check_call", "call", "Popen", "getoutput",
    # 正则（失配返回 None ⇒ 「没测到」而非「没违规」）
    "search", "match", "fullmatch", "findall", "finditer", "split", "sub",
    "group", "groups", "groupdict",
    # 取字典/环境（键不存在时「没测到」）
    "get", "getenv", "setdefault",
    # 其余常见的字符串/流来源
    "strip", "rstrip", "lstrip", "decode", "encode", "join", "format",
}
IO_MODULES = {"subprocess", "os", "os.path", "glob", "re", "json", "pathlib",
              "shutil", "hashlib", "zipfile", "tarfile", "io", "sys"}

CMP_OPS = {"=", "==", "!=", "-eq", "-ne", "-lt", "-gt", "-le", "-ge"}


# ══════════════════════════════════════════════════════════════════════
#  Shell 侧
# ══════════════════════════════════════════════════════════════════════
SH_CMP_RE = re.compile(
    r"(?:\[\[?|\]\])"          # 粗匹配：本行出现了 test 构造
)


def _sh_token_kind(tok: str, assigns: dict) -> str:
    """判定一个 shell 操作数属于哪一类。"""
    tok = tok.strip().strip('"').strip("'")
    if tok == "":
        return "empty-const"
    if "$((" in tok:
        return "local"          # 算术展开：纯计算，没有测量会「没发生」
    if "$(" in tok or "`" in tok:
        return "io"
    m = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)(:?[-=+?][^}]*)?\}?", tok)
    if m:
        name, dflt = m.group(1), m.group(2)
        if dflt and dflt[0] in "-=+?":
            # ${X:-fallback} ⇒ 空值被兜底，不会以空参与比较
            return "local-defaulted"
        src = assigns.get(name, "")
        if src == "io":
            return "io-var"
        if src == "empty":
            return "empty-var"
        return "var"
    if re.fullmatch(r"-?\d+", tok) or tok in ("0", "1", "true", "false"):
        return "const"          # 数值字面量永远是**值**，不可能是缺席
    return "literal"


SH_ASSIGN_IO = re.compile(
    r"^\s*(?:local\s+|export\s+|declare\s+-?\w*\s+)?([A-Za-z_][A-Za-z0-9_]*)="
)


def _lookahead(lines: list[str], lineno: int, span: int = 6) -> list[str]:
    """取比较点之后 span 行有效内容（跳过空行与纯注释），用于判定 then 分支性质。"""
    out = []
    for ln in lines[lineno:lineno + span]:
        t = ln.strip()
        if not t or t.startswith("#"):
            continue
        out.append(t)
    return out


def _sh_direction(line: str, lookahead: list[str] | None = None) -> str:
    """比较成立 ⇒ pass 还是 act？

    `X || die` / `X || { ...exit... }`  ⇒ X 是**必须成立**的条件 ⇒ pass
    `X && cmd`                          ⇒ X 成立只触发动作       ⇒ act
    `if [ X ]; then`                    ⇒ 须看 then 分支做什么    ⇒ unknown
    """
    rest = line
    if "||" in rest:
        tail = rest.split("||", 1)[1]
        if re.search(r"\b(die|exit|return\s+[1-9]|fail|abort)\b", tail):
            return "pass"        # 比较必须成立，否则报错 ⇒ 成立=通过 ⇒ 空值成立=假绿
        return "act"
    if "&&" in rest:
        return "act"
    # `if [ cmp ]; then ...` —— 必须看向 then 分支在做什么，否则无法判方向：
    #   then 分支报错/退出 ⇒ 比较成立 = 失败 ⇒ 空值成立 = **假红（安全方向）**
    #   then 分支只是动作/打印 ⇒ 比较成立 = 通过 ⇒ 空值成立 = **假绿**
    if re.search(r"^\s*if\b", rest):
        la = lookahead or []
        body = "\n".join(la)
        if re.search(r"\b(exit\s+[1-9]|die|abort|sys\.exit|return\s+[1-9]|raise|FAILED|✗|★★)", body):
            return "fail-branch"
        if body.strip():
            return "act"
    return "unknown"


def census_shell(path: str) -> list[dict]:
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    # 第一遍：建立变量 → 来源（是否含命令替换 / 是否显式置空）
    assigns: dict[str, str] = {}
    for ln in lines:
        m = SH_ASSIGN_IO.match(ln)
        if not m:
            continue
        name = m.group(1)
        rhs = ln[m.end():]
        if "$(" in rhs or "`" in rhs or re.match(r"\s*(read|md5sum|awk|sed|grep|ls|find|cat)\b", rhs):
            assigns[name] = "io"
        elif rhs.strip() in ('""', "''", ""):
            assigns[name] = "empty"
        elif name not in assigns:
            assigns[name] = "plain"

    rows = []
    for i, ln in enumerate(lines, 1):
        code = ln.split("#", 1)[0] if not ln.lstrip().startswith("#") else ""
        if not code.strip():
            continue
        if not re.search(r"\[\[?[\s!]", code) and not re.search(r"\[\[!", code):
            continue
        # 找出本行所有比较
        # 注意：`[ ... ]` 与 `[[ ... ]]` 两种写法；未引号操作数不得吞掉右方括号
        _opre = "|".join(re.escape(o) for o in sorted(CMP_OPS, key=len, reverse=True))
        _operand = r'(?:"[^"]*"|\'[^\']*\'|[^\]\s]+)'
        for m in re.finditer(
            r"\[\[?\s*!?\s*(" + _operand + r")\s+(" + _opre + r")\s+(" + _operand + r")\s*\]\]?",
            code,
        ):
            left, op, right = m.group(1), m.group(2), m.group(3)
            lk = _sh_token_kind(left, assigns)
            rk = _sh_token_kind(right, assigns)
            taint = f"{lk}/{rk}"
            relevant = any(t.startswith(("io", "empty")) for t in (lk, rk))
            if not relevant:
                continue
            rows.append({
                "site": f"{os.path.relpath(path)}:{i}",
                "lang": "sh", "op": op,
                "left": left, "right": right,
                "taint": taint,
                "direction": _sh_direction(code, _lookahead(lines, i)),
                "text": code.strip()[:160],
            })
        # ── 第二类检测器（§REV2）：`-z` / `-n` 的「缺席即通过」测试 ──
        # ★ 为什么第一版漏了它：第一版只匹配 `=`/`!=`/`-eq`… 这些**比较**，
        #   而「空 = 通过」在 shell 里最常写成 `[ -z "$X" ] || die`。
        #   本轮的真实缺陷 D2 正是这个形态，**第一版枚举器看不见它**
        #   （表与枚举器完全一致、而两者一起瞎在同一处）。
        for m in re.finditer(r'\[\[?\s*(!?)\s*-(z|n)\s+"?\$\{?([A-Za-z_][A-Za-z0-9_]*)', code):
            neg, kind, var = m.group(1), m.group(2), m.group(3)
            src = assigns.get(var, "")
            if src not in ("io", "empty"):
                continue
            # -z 成立（空）⇒ ？ ; -n 成立（非空）⇒ ？
            #   `[ -z X ] || die`  ⇒ 空=通过 ⇒ pass  （★ 危险：没测到也算通过）
            #   `[ -n X ] || die`  ⇒ 非空=通过 ⇒ 空则 die ⇒ fail-branch（安全）
            d = _sh_direction(code, _lookahead(lines, i))
            if kind == "z":
                d = "pass" if d == "pass" else ("pass" if "||" in code else d)
            rows.append({
                "site": f"{os.path.relpath(path)}:{i}",
                "lang": "sh", "op": f"-{kind}" + ("!" if neg else ""),
                "left": f"${var}", "right": "(空/非空)",
                "taint": f"{src}-var/test",
                "direction": d,
                "text": code.strip()[:160],
            })
        rows.sort(key=lambda r: r["site"])

    return rows


# ══════════════════════════════════════════════════════════════════════
#  Python 侧（含数据流：变量 ← I/O 调用）
# ══════════════════════════════════════════════════════════════════════
MAX_DEPTH = 3


def _callee_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Attribute):
            return f.attr
        if isinstance(f, ast.Name):
            return f.id
        return ""
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def is_io_expr(node: ast.AST) -> bool:
    """这个表达式是否可能因「测量没发生」而为空？"""
    if isinstance(node, ast.Call):
        return _callee_name(node) in IO_CALLS
    if isinstance(node, ast.Subscript):
        # d["k"] / d.get("k") / os.environ["X"] —— 键缺失或值本身可为空
        return True
    if isinstance(node, ast.Attribute):
        return node.attr in IO_CALLS or node.attr in ("stdout", "stderr", "returncode")
    return False


def build_assign_map(tree: ast.AST) -> dict[str, bool]:
    """变量名 → 是否 I/O 派生（传递，深度 ≤ MAX_DEPTH）。"""
    io_vars: dict[str, bool] = {}
    for _ in range(MAX_DEPTH):
        changed = False
        for n in ast.walk(tree):
            targets = []
            value = None
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                targets, value = [n.target], n.value
            elif isinstance(n, (ast.For, ast.comprehension)) and value is None:
                it = getattr(n, "iter", None)
                if it is not None:
                    targets, value = [n.target], it
            if value is None:
                continue
            fresh = is_io_expr(value)
            if not fresh and isinstance(value, ast.Name):
                fresh = io_vars.get(value.id, False)
            if not fresh and isinstance(value, (ast.BinOp, ast.JoinedStr, ast.ListComp, ast.DictComp)):
                fresh = any(is_io_expr(x) or (isinstance(x, ast.Name) and io_vars.get(x.id))
                            for x in ast.walk(value))
            if not fresh:
                continue
            for t in targets:
                for nn in ast.walk(t):
                    if isinstance(nn, ast.Name) and not io_vars.get(nn.id):
                        io_vars[nn.id] = True
                        changed = True
        if not changed:
            break
    return io_vars


def _py_kind(node: ast.AST, io_vars: dict[str, bool]) -> str:
    if isinstance(node, ast.Constant):
        return "empty-const" if node.value in EMPTY_CONSTS else "const"
    if isinstance(node, ast.Name):
        return "io-var" if io_vars.get(node.id) else "var"
    if is_io_expr(node):
        return "io"
    if isinstance(node, ast.UnaryOp):
        return _py_kind(node.operand, io_vars)
    return "expr"


#: 「成立只触发动作」的调用名（`P135-78` §4.2：只看**语句**形态，不看分支体）
_PY_ACT_CALLS = ("print", "warn", "log", "warning", "error")


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    """`id(子) → 父` 映射（`ast` 没有上行指针，判方向必须知道语句形态）。"""
    pm: dict[int, ast.AST] = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            pm[id(ch)] = n
    return pm


def _nearest_stmt(node: ast.AST, parent_map: dict[int, ast.AST]) -> ast.stmt | None:
    """上溯到最近的 `ast.stmt` —— 必须**穿过** `GeneratorExp`/`JoinedStr`/`Call` 等非语句节点。

    ★ 为什么要穿：`print(f"…{sum(1 for r in rows if r['sec'] == sec)}…")` 里的比较，
      最近语句是那条 `print`，中间隔了 `GeneratorExp`/`Call`/`JoinedStr` 三层。
    """
    cur: ast.AST | None = node
    while True:
        cur = parent_map.get(id(cur))
        if cur is None:
            return None
        if isinstance(cur, ast.stmt):
            return cur


def _stmt_contains(outer: ast.AST, target: ast.AST) -> bool:
    return any(n is target for n in ast.walk(outer))


def _py_direction(node: ast.Compare, parent_map: dict[int, ast.AST]) -> str:
    """按比较所在**语句的形态**判方向（`P135-78`；★ 不再读取任何行文本）。

    方向词表以 `P135-60` §2 冻结的定义为准（比较**成立**时的含义）：
      `pass`        成立即通过          ⇒ 空值成立 = **假绿，危险**
      `fail-branch` 成立即报错          ⇒ 空值成立 = 假红，安全但噪声
      `act`         成立只触发动作
      `unknown`     须人工判

    ★★★ 为什么不能读行文本（`P135-78` §1）：旧实现用 `re.search(r"\blog\b", ln)` 判 `act`，
    于是 `name == ".ops_pack.log"` 这个**字符串字面量**就被判成 `act`（`scope_boundary.py:202`）——
    direction 的全部依据是字面量的拼写，而不是控制流。★★ 而「给 `_py_direction` 加剔注释」
    **修不了它**：`#` 剔不掉字符串里的 `log`，也剔不掉三引号字符串里的 `raise`。

    ★★ 本函数**刻意不**读 `If` 的分支体（除了任务书 prescribed 的「体内含 `Return` ⇒ `unknown`」
    这一支）：读体就能把 `if cmp: raise` 判成 `fail-branch`（多 5 处信息量），但那属于冻结词表
    的语义扩展，须新 revision。**尤其不得**判成 `pass` —— `pass` 与 `fail-branch` 是**相反**的安全含义。
    """
    stmt = _nearest_stmt(node, parent_map)
    if stmt is None:
        return "unknown"
    # 语句自身形态即可定方向的两类：断言 / 抛出
    if isinstance(stmt, (ast.Assert, ast.Raise)):
        return "pass"
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        if _callee_name(stmt.value) in _PY_ACT_CALLS:
            return "act"
    # `if cmp: return …` —— 须看分支决定，机械层不判
    if isinstance(stmt, ast.If) and _stmt_contains(stmt.test, node):
        if any(isinstance(s, ast.Return) for s in stmt.body):
            return "unknown"
    return "unknown"


def census_python(path: str) -> list[dict]:
    src = open(path, encoding="utf-8", errors="replace").read()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    io_vars = build_assign_map(tree)
    parent_map = _parents(tree)
    lines = src.splitlines()
    rows = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Compare):
            continue
        for op, right in zip(n.ops, n.comparators):
            if not isinstance(op, (ast.Eq, ast.NotEq)):
                continue
            lk, rk = _py_kind(n.left, io_vars), _py_kind(right, io_vars)
            if not any(t.startswith(("io", "empty")) for t in (lk, rk)):
                continue
            rows.append({
                "site": f"{os.path.relpath(path)}:{n.lineno}",
                "lang": "py", "op": "==" if isinstance(op, ast.Eq) else "!=",
                "left": ast.unparse(n.left)[:60], "right": ast.unparse(right)[:60],
                "taint": f"{lk}/{rk}",
                "direction": _py_direction(n, parent_map),
                "text": (lines[n.lineno - 1].strip() if 0 < n.lineno <= len(lines) else "")[:160],
            })
    return rows


# ══════════════════════════════════════════════════════════════════════
def census(root: str) -> list[dict]:
    sh_dir = os.path.join(root, ".ops", "scripts")
    rows: list[dict] = []
    for dp, _dn, fn in os.walk(sh_dir):
        for f in fn:
            p = os.path.join(dp, f)
            if f.endswith(".sh"):
                rows += census_shell(p)
            elif f.endswith(".py") and os.path.basename(p) != "empty_match_census.py":
                rows += census_python(p)
    rows.sort(key=lambda r: (r["site"].rsplit(":", 1)[0], int(r["site"].rsplit(":", 1)[1])))
    return rows


def fmt(rows: list[dict]) -> str:
    out = []
    for r in rows:
        out.append("\t".join([r["site"], r["lang"], r["op"], r["taint"],
                              r["direction"], r["left"], r["right"]]))
    return "\n".join(out)


# ══════════════════════════════════════════════════════════════════════
#  自检：用已知判例验证「本枚举器有视力」
# ══════════════════════════════════════════════════════════════════════
SELFTEST_SH = """#!/bin/bash
# 判例 1（Cycle 315 · A3 假绿）：两路 md5sum 都为空 ⇒ [ "" = "" ] 成立 ⇒ 判绿
_pin_md5=$(md5sum "$PIN" 2>/dev/null | cut -d' ' -f1)
_base_md5=$(md5sum "$BASE" 2>/dev/null | cut -d' ' -f1)
[ "$_pin_md5" = "$_base_md5" ] || die "不同"
# 判例 2：变量无默认值、来自命令 ⇒ 空值可参与比较
_n=$(grep -c foo bar.txt)
[ "$_n" -eq 0 ] && echo ok
# 判例 3：有兜底默认值 ⇒ 空值不会参与比较（不应计入缺陷类）
[ "${SGMN_REPRO_STRICT:-1}" = "0" ] && echo skip
# 判例 4：纯内存算术（不应计入）
[ "$((1+1))" -eq 2 ] || die "no"
"""

SELFTEST_PY = '''
import subprocess
def check(p):
    got = open(p, encoding="utf-8").read().strip()
    want = "OK"
    if got == want:          # 判例 5：got 来自 I/O，失配/空 ⇒ 可假绿
        return True
    d = {}
    if d.get("k") == None:   # 判例 6：与空字面量比较
        return False
    return len([1,2]) == 2   # 判例 7：纯内存（不应计入）
'''


def selftest() -> int:
    """用**已知判例**验证有视力，且**每个否定对照都先证明夹具里确有该项**。

    ★ 为什么否定对照要先证明存在：Cycle 315 的 A3 假绿是「空值当匹配」；
      本轮写自检时踩到它的同胞 —— 「缺行当证据」：我按行号断言「未检出」，
      行号却差了一行，于是「什么都没查到」被当成了「正确排除」⇒ 报 ✓。
      **一个报 ✓ 的空洞对照比没有对照更坏**，因为它是假证据。
    """
    import tempfile
    d = tempfile.mkdtemp(prefix="p160_selftest_")
    os.makedirs(os.path.join(d, ".ops", "scripts"), exist_ok=True)
    sp = os.path.join(d, ".ops", "scripts", "_t.sh")
    pp = os.path.join(d, ".ops", "scripts", "_t.py")
    sh_txt = SELFTEST_SH
    py_txt = SELFTEST_PY
    open(sp, "w", encoding="utf-8").write(sh_txt)
    open(pp, "w", encoding="utf-8").write(py_txt)
    rows = census(d)
    checks = []

    def has(cond, label):
        checks.append((bool(cond), label))

    def find(marker, lang=None):
        """找出 text 里含该标记的行（不依赖行号 —— 行号会随注释漂移）"""
        return [r for r in rows
                if marker in r["text"] and (lang is None or r["lang"] == lang)]

    def fixture_has(marker, txt):
        """证明夹具里确实有这一项（否定对照非空洞的前提）"""
        return any(marker in ln for ln in txt.splitlines())

    # ── 判例 1（Cycle 315 真实假绿）：两路空值相等被当作「相等 ⇒ 通过」
    r1 = find("_pin_md5", lang="sh")
    has(fixture_has("_pin_md5", sh_txt), "夹具确实含有 `_pin_md5` 比较（否定对照非空洞）")
    has(r1, "判例1 检出 `[ \"$_pin_md5\" = \"$_base_md5\" ]`")
    has(r1 and r1[0]["direction"] == "pass", "判例1 判为 pass（成立即通过 ⇒ 空值成立=假绿）")
    has(r1 and r1[0]["taint"] == "io-var/io-var", "判例1 taint = io-var/io-var")

    # ── 判例 2：命令结果参与数值比较
    r2 = find("_n", lang="sh")
    has(fixture_has('[ "$_n" -eq 0 ]', sh_txt), "夹具确实含有 `[ \"$_n\" -eq 0 ]`")
    has(any(r["op"] == "-eq" for r in r2), "判例2 检出 `grep -c` 结果的 -eq 比较")

    # ── 判例 3（否定对照）：`:-` 兜底 ⇒ 空值不会参与比较
    has(fixture_has('[ "${SGMN_REPRO_STRICT:-1}" = "0" ]', sh_txt),
        "夹具确实含有 `:-` 兜底比较（否定对照非空洞）")
    has(not find("SGMN_REPRO_STRICT", lang="sh"), "判例3 带 `:-` 兜底的比较**未**计入")

    # ── 判例 4（否定对照）：纯算术
    has(fixture_has('$((1+1))', sh_txt), "夹具确实含有纯算术比较（否定对照非空洞）")
    has(not find("1+1", lang="sh"), "判例4 纯算术比较**未**计入")

    # ── 判例 5/6/7
    has(fixture_has("got == want", py_txt), "夹具确实含有 `got == want`")
    has(find("got == want", lang="py"), "判例5 检出 I/O 派生变量 == 字面量")
    has(fixture_has('d.get("k") == None', py_txt), "夹具确实含有 `d.get(\"k\") == None`")
    has(find('d.get("k") == None', lang="py"), "判例6 检出与空字面量比较")
    has(fixture_has("len([1,2]) == 2", py_txt), "夹具确实含有纯内存 len 比较（否定对照非空洞）")
    has(not find("len([1,2]) == 2", lang="py"), "判例7 纯内存 len 比较**未**计入")

    ok = sum(1 for c, _ in checks if c)
    for c, lab in checks:
        print(("  ✓ " if c else "  ✗ ") + lab)
    print(f"\n  自检：{ok} 通过 / {len(checks) - ok} 不符")
    return 0 if ok == len(checks) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rows = census(a.root)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        print(fmt(rows))
        print(f"\n# 站点总数 = {len(rows)}", file=sys.stderr)
        import collections
        c = collections.Counter(r["direction"] for r in rows)
        t = collections.Counter(r["taint"] for r in rows)
        print(f"# direction: {dict(c)}", file=sys.stderr)
        print(f"# taint: {dict(t.most_common(8))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())