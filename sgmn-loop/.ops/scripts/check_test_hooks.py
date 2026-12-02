#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_test_hooks.py —— 「生产脚本里的环境变量入口」登记表检查器（P135-77 / 决定三百二十一）

职责（**只问一致性，不改任何文件**）：
  ① 从 `.ops/scripts/*.sh` **现扫**读取环境变量的位置（文件:行 + 变量名）；
  ② 读 `.ops/TEST-HOOKS.md` 的登记表（人维护的四列：变量 · 类别 · 后果 · 会说话）；
  ③ 双向核对：代码里有的必须登记；登记了的必须在代码里真的被读；
  ④ **强制不变量**：`类别 ∈ {测试, 调试}` ⇒ `会说话 == 是`（见 §不变量）。

★★ 为什么读取点/行号**不**登记进 md：那是**可再生的事实**，手抄必随代码移动而静默过期
   （`P135-61` 同一条纪律）。md 里只留**人才能判断**的字段。

★★★ 为什么自己写词法剥离而不 `grep '#'`：行尾注释里的 `SGMN_X` 会让「读点」表多出假条目，
   而字符串里的 ` #` 又会被粗暴切分吃掉真条目。`P135-66`/`P135-81` 都是这类
   **扫描器失步**缺陷（失步后一律「报 0 处」，看起来像通过）⇒ 这里走引号状态机，
   并且 `--selftest` 里**专门**用 `echo "a # b SGMN_X"` 一行验证它没被切错。

退出码：
  0 = 一致
  1 = 漂移（双向覆盖破坏 / 不变量违反 / 类别取值非法 / 登记条目在代码里找不到）
  2 = 不可判定（代码目录或登记表缺失 —— ★「不可判定 ≠ 通过」）
  3 = 用法错误
"""

from __future__ import annotations

import argparse
import os
import re
import sys

# ── 冻结常量（改动须走新 revision）────────────────────────────────────────────
RC_OK, RC_DRIFT, RC_UNDECIDABLE, RC_USAGE = 0, 1, 2, 3

CATEGORIES = ("配置", "路径", "调试", "测试")
# ★★ 不变量：这两类都**减少**正常工作（少产出 / 少检查）⇒ 必须声明
MUST_SPEAK = ("测试", "调试")
SPEAK_VALUES = ("是", "否")

REGISTRY_NAME = "TEST-HOOKS.md"
SCRIPTS_SUBDIR = os.path.join(".ops", "scripts")

# 读取：`${SGMN_X` 或 `$SGMN_X`
RE_READ = re.compile(r"\$(?:\{)?(SGMN_[A-Z0-9_]+)")
# 写：`export SGMN_X=` 或语句位置的 `SGMN_X=`
RE_WRITE = re.compile(r"(?:^|[;\s]|&|\|)(?:export\s+)?(SGMN_[A-Z0-9_]+)=")
# 登记表小节起点（★ 只认这个小节里的表 —— 文档别处也有表格）
RE_SECTION = re.compile(r"^##\s*登记表\s*$")


def split_row(line: str) -> list[str] | None:
    """把一行 markdown 表格切成单元格，**转义感知**。

    ★★ 为什么不能 `line.split("|")` 或 `[^|]+`：本项目表格里**大量**用 `\\|` 表示字面竖线
       （如 `rebuild_full.sh 各处 \\|\\| { …; exit 7; }`）。naive 切分会把一行 2 列表
       数成 4 列以上 ⇒ 一行普通说明文字被误认成登记条目（本轮实测踩到：
       `SGMN_PKG`/`SGMN_PY` 被报「重复登记」）。
    """
    if not line.lstrip().startswith("|"):
        return None
    cells, cur, i, n = [], [], 0, len(line)
    s = line.strip()
    i = 1 if s.startswith("|") else 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            cur.append(s[i + 1])       # 吃掉转义，保留字面字符
            i += 2
            continue
        if ch == "|":
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    if cur:
        cells.append("".join(cur).strip())
    if cells and cells[-1] == "":
        cells.pop()
    return cells


def strip_comment(line: str) -> str:
    """去掉行尾注释，**引号感知**。

    状态机：单引号内一切原样；双引号内 `\\` 转义一位；两种引号内 `#` 都不是注释起点。
    ★ 已知边界：不做多行引号/heredoc 跨越处理（本项目 .sh 无此用法，`--selftest` 有例）。
    """
    out = []
    i, n = 0, len(line)
    quote = None
    while i < n:
        ch = line[i]
        if quote == "'":
            out.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == '"':
                quote = None
            i += 1
            continue
        # 未在引号中
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "#":
            break  # 注释开始，其余丢弃
        out.append(ch)
        i += 1
    return "".join(out)


def scan_reads(scripts_dir: str) -> tuple[dict[str, list[tuple[str, int]]], int, list[str]]:
    """返回 ({变量: [(文件名, 行号), ...]}, 扫描文件数, 错误列表)。"""
    reads: dict[str, list[tuple[str, int]]] = {}
    errors: list[str] = []
    if not os.path.isdir(scripts_dir):
        return {}, 0, [f"缺目录：{scripts_dir}"]
    files = sorted(f for f in os.listdir(scripts_dir) if f.endswith(".sh"))
    for fn in files:
        path = os.path.join(scripts_dir, fn)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError as e:
            errors.append(f"读失败 {fn}: {e}")
            continue
        for ln, raw in enumerate(lines, 1):
            stripped = raw.lstrip()
            if stripped.startswith("#"):
                continue  # 整行注释
            code = strip_comment(raw)
            if "SGMN_" not in code:
                continue
            writes = {m.group(1) for m in RE_WRITE.finditer(code)}
            for m in RE_READ.finditer(code):
                var = m.group(1)
                if var in writes and not re.search(r"\$\{?" + re.escape(var), code):
                    continue
                reads.setdefault(var, []).append((fn, ln))
    return reads, len(files), errors


def parse_registry(path: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    """返回 ({变量: {类别, 后果, 会说话}}, 错误列表)。"""
    entries: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as e:
        return {}, [f"读失败 {path}: {e}"]
    in_section = False
    for ln, line in enumerate(lines, 1):
        if RE_SECTION.match(line.strip()):
            in_section = True
            continue
        if not in_section:
            continue
        if line.lstrip().startswith("## ") and not RE_SECTION.match(line.strip()):
            in_section = False      # 出了这个小节
            continue
        cells = split_row(line)
        if not cells or len(cells) != 4:
            continue                # 表头/分隔行/小节里的说明文字都不算条目
        m = re.match(r"^`(SGMN_[A-Z0-9_]+)`$", cells[0])
        if not m:
            continue
        var, cat, cons, speaks = m.group(1), cells[1], cells[2], cells[3]
        if var in entries:
            errors.append(f"登记表第 {ln} 行：`{var}` 重复登记")
            continue
        entries[var] = {"类别": cat, "后果": cons, "会说话": speaks, "行号": str(ln)}
    return entries, errors


def check(registry_path: str, scripts_dir: str, verbose: bool = False) -> int:
    reads, nfiles, errs = scan_reads(scripts_dir)
    if not os.path.isdir(scripts_dir):
        print(f"★★ 不可判定：脚本目录不在（{scripts_dir}）")
        print("   不可判定 ≠ 通过")
        return RC_UNDECIDABLE
    if not os.path.isfile(registry_path):
        print(f"★★ 不可判定：登记表不在（{registry_path}）")
        print("   不可判定 ≠ 通过")
        return RC_UNDECIDABLE

    entries, perr = parse_registry(registry_path)
    drift = list(errs) + list(perr)

    code_vars = set(reads)
    reg_vars = set(entries)

    print(f"代码：{nfiles} 个 .sh · 读取变量 {len(code_vars)} 个 · 读取点 "
          f"{sum(len(v) for v in reads.values())} 处")
    print(f"登记表：{len(reg_vars)} 条")

    # ① 代码有而登记表无
    for var in sorted(code_vars - reg_vars):
        sites = ", ".join(f"{f}:{l}" for f, l in reads[var])
        drift.append(f"未登记：`{var}` 在代码里被读取（{sites}），但登记表里没有")

    # ② 登记表有而代码无（僵尸条目）
    for var in sorted(reg_vars - code_vars):
        drift.append(f"僵尸条目：登记表第 {entries[var]['行号']} 行的 `{var}` "
                     f"在 .ops/scripts/*.sh 里没有任何读取点")

    # ③ 取值合法性 + 不变量
    for var in sorted(reg_vars & code_vars):
        e = entries[var]
        ln = e["行号"]
        cat, speaks = e["类别"], e["会说话"]
        if cat not in CATEGORIES:
            drift.append(f"类别非法：第 {ln} 行 `{var}` 的类别 '{cat}' 不在 "
                         f"{'/'.join(CATEGORIES)} 之内")
        if speaks not in SPEAK_VALUES:
            drift.append(f"取值非法：第 {ln} 行 `{var}` 的「会说话」='{speaks}'，"
                         f"只能是 {'/'.join(SPEAK_VALUES)}")
        if cat in MUST_SPEAK and speaks == "否":
            drift.append(f"★ 不变量违反：第 {ln} 行 `{var}` 类别='{cat}' 却「会说话=否」"
                         f" —— {cat}类都会**减少**正常工作（少产出/少检查），"
                         f"不声明就会让「没跑」与「通过」同形")

    if verbose:
        for var in sorted(code_vars):
            sites = ", ".join(f"{f}:{l}" for f, l in reads[var])
            cat = entries.get(var, {}).get("类别", "?")
            sp = entries.get(var, {}).get("会说话", "?")
            print(f"  {var:<22} [{cat}] 会说话={sp}  {sites}")

    print()
    if drift:
        print(f"★★ 判决：红 —— 漂移 {len(drift)} 项")
        for d in drift:
            print(f"    · {d}")
        return RC_DRIFT

    print(f"✓ 判决：绿 —— {len(code_vars)} 个变量双向一致 · 不变量（测试/调试 ⇒ 会说话）全部满足")
    return RC_OK


# ── selftest ────────────────────────────────────────────────────────────────
SELFTEST_SCRIPT = """\
#!/bin/bash
# 整行注释：SGMN_IN_COMMENT 不应被算作读取
ROOT=${SGMN_ROOT:-/tmp}
A="$SGMN_VIA_BRACE"
export SGMN_WRITTEN=1
echo "a # b $SGMN_INSIDE_STRING"     # 引号内的 # 不切行 ⇒ 后面那个 $ 变量仍是读取
echo 'x # y'                          # 单引号同理，但此处无变量
B=$SGMN_PLAIN
echo "文字 $SGMN_SNAP_KEEP=5 只是消息"  # $ 是读取；引号内的 = 不应把它判成写
"""


def _mk(tmp: str, script_text: str, registry_text: str) -> tuple[str, str]:
    sd = os.path.join(tmp, ".ops", "scripts")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "t.sh"), "w", encoding="utf-8") as fh:
        fh.write(script_text)
    rp = os.path.join(tmp, ".ops", REGISTRY_NAME)
    with open(rp, "w", encoding="utf-8") as fh:
        # ★★ 必须带小节标题：解析器「只认 ## 登记表 小节」。
        #    夹具漏了标题 ⇒ 一条也解析不到 ⇒ 所有读取都「未登记」⇒
        #    **期望红的用例会因为「更早的红」而空转通过**（本轮实测踩到）。
        fh.write("## 登记表\n\n" + registry_text + "\n## 边界\n")
    return rp, sd


def _row(var: str, cat: str, speaks: str) -> str:
    return f"| `{var}` | {cat} | 后果 | {speaks} |\n"


def check_capture(registry_path: str, scripts_dir: str) -> tuple[int, str]:
    """跑一次 check()，返回 (rc, 全部输出)。供 selftest 断言**原因**而不只是 rc。"""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = check(registry_path, scripts_dir)
    return rc, buf.getvalue()


def selftest() -> int:
    import tempfile

    passed = failed = 0
    msgs: list[str] = []

    def ok(name: str, cond: bool, extra: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
        else:
            failed += 1
            msgs.append(f"  ✗ {name}" + (f" —— {extra}" if extra else ""))

    # 1 词法：引号内的 # 不切；整行注释不算读
    got = strip_comment('echo "a # b SGMN_X"')
    ok("引号内 # 不当注释", got.strip() == 'echo "a # b SGMN_X"', repr(got))
    got = strip_comment("A=1  # SGMN_LATER")
    ok("行尾注释被切掉", "SGMN_LATER" not in got, repr(got))
    got = strip_comment("A='x # y'")
    ok("单引号内 # 不当注释", got == "A='x # y'", repr(got))

    # 2 扫描：读出正确的变量集合
    with tempfile.TemporaryDirectory() as tmp:
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, "")
        reads, n, _ = scan_reads(sd)
        ok("扫到 1 个文件", n == 1, str(n))
        ok("整行注释里的变量不算", "SGMN_IN_COMMENT" not in reads, str(sorted(reads)))
        ok("双引号内的 # 之后的变量算读取", "SGMN_INSIDE_STRING" in reads, str(sorted(reads)))
        ok("${VAR} 花括号形式识别", "SGMN_ROOT" in reads and "SGMN_VIA_BRACE" in reads,
           str(sorted(reads)))
        ok("$VAR 裸形式识别", "SGMN_PLAIN" in reads, str(sorted(reads)))
        ok("只写未读的不算读取", "SGMN_WRITTEN" not in reads, str(sorted(reads)))
        ok("引号内的 = 不算写（SGMN_SNAP_KEEP 仍是读取）",
           "SGMN_SNAP_KEEP" in reads, str(sorted(reads)))

    # 3 双向覆盖：**真的漏一个**（漏 SGMN_SNAP_KEEP）⇒ 红且指名它
    #   ★ 本用例原稿登记了全部 5 个却在断言「漏登记 ⇒ 红」——因为没有小节标题，
    #     一条也解析不到，所以「空转通过」。修好标题后才暴露出来。
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN"))
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("漏登记 ⇒ rc=1", rc == RC_DRIFT, out.strip()[-300:])
        ok("漏登记 ⇒ 指名漏掉的那个 SGMN_SNAP_KEEP",
           "未登记" in out and "SGMN_SNAP_KEEP" in out, out.strip()[-200:])

    # 4 僵尸条目 ⇒ 红
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN",
                       "SGMN_SNAP_KEEP", "SGMN_NOT_IN_CODE"))
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("僵尸条目 ⇒ rc=1", rc == RC_DRIFT)
        ok("僵尸条目 ⇒ 指名 SGMN_NOT_IN_CODE", "SGMN_NOT_IN_CODE" in out, out.strip()[-200:])

    # 5 全登记 ⇒ 绿
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN",
                       "SGMN_SNAP_KEEP"))
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("全登记 ⇒ rc=0", rc == RC_OK, out.strip()[-300:])

    # 6 ★★ 不变量正反例
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN")) \
              + _row("SGMN_SNAP_KEEP", "测试", "是")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("测试类 + 会说话=是 ⇒ 绿（正例）", rc == RC_OK, out.strip()[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN")) \
              + _row("SGMN_SNAP_KEEP", "测试", "否")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("★ 测试类 + 会说话=否 ⇒ 红（反例）", rc == RC_DRIFT)
        ok("★ 反例 ⇒ 点名「不变量违反」", "不变量违反" in out and "SGMN_SNAP_KEEP" in out,
           out.strip()[-200:])
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN")) \
              + _row("SGMN_SNAP_KEEP", "调试", "否")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("★ 调试类 + 会说话=否 ⇒ 红（反例）", rc == RC_DRIFT)
        ok("★ 反例 ⇒ 点名「不变量违反」", "不变量违反" in out, out.strip()[-200:])

    # 7 类别/取值非法
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN")) \
              + _row("SGMN_SNAP_KEEP", "乱写", "是")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("类别非法 ⇒ 红", rc == RC_DRIFT)
        ok("类别非法 ⇒ 点名「类别非法」", "类别非法" in out, out.strip()[-200:])
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN")) \
              + _row("SGMN_SNAP_KEEP", "配置", "也许")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("会说话取值非法 ⇒ 红", rc == RC_DRIFT)
        ok("取值非法 ⇒ 点名「取值非法」", "取值非法" in out, out.strip()[-200:])

    # 8 不可判定
    with tempfile.TemporaryDirectory() as tmp:
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, "".join(_row(v, "配置", "是") for v in
                                                   ("SGMN_ROOT", "SGMN_VIA_BRACE",
                                                    "SGMN_INSIDE_STRING", "SGMN_PLAIN",
                                                    "SGMN_SNAP_KEEP")))
        ok("登记表缺失 ⇒ rc=2", check(os.path.join(tmp, "nope.md"), sd) == RC_UNDECIDABLE)
        ok("脚本目录缺失 ⇒ rc=2", check(rp, os.path.join(tmp, "nope")) == RC_UNDECIDABLE)

    # 9 重复登记
    with tempfile.TemporaryDirectory() as tmp:
        reg = "".join(_row(v, "配置", "是") for v in
                      ("SGMN_ROOT", "SGMN_VIA_BRACE", "SGMN_INSIDE_STRING", "SGMN_PLAIN",
                       "SGMN_SNAP_KEEP")) + _row("SGMN_ROOT", "配置", "是")
        rp, sd = _mk(tmp, SELFTEST_SCRIPT, reg)
        rc, out = check_capture(rp, sd)
        ok("重复登记 ⇒ 红", rc == RC_DRIFT)
        ok("重复登记 ⇒ 点名「重复登记」", "重复登记" in out, out.strip()[-200:])

    print(f"自检：{passed} 通过 / {failed} 不符")
    for m in msgs:
        print(m)
    return RC_OK if failed == 0 else RC_DRIFT


def main(argv: list[str]) -> int:
    root = os.environ.get("SGMN_ROOT") or os.getcwd()
    ap = argparse.ArgumentParser(description="检查 .ops/TEST-HOOKS.md 与代码的一致性")
    ap.add_argument("--check", action="store_true", help="判定一致性（默认）")
    ap.add_argument("--list", action="store_true", help="逐条列出（只打 stdout，不写文件）")
    ap.add_argument("--selftest", action="store_true", help="自检")
    ap.add_argument("--root", default=root, help=f"项目根（默认 {root}）")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    registry = os.path.join(args.root, ".ops", REGISTRY_NAME)
    scripts = os.path.join(args.root, SCRIPTS_SUBDIR)
    # ★ --list 与 --check 是同一个判定，只是 --list 多打逐条
    return check(registry, scripts, verbose=args.list)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))