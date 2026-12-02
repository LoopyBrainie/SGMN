#!/usr/bin/env python3
r"""反引号位置守卫 —— 在被**求值**的位置出现反引号时报警。

## 为什么存在（`P135-66` · Cycle 330 · 决定三百一十九）

同一类事故**复发 4 次**，每次输出都「看起来合理」：

    say "顶层 .md 实测 2 件，全部已在 `.ops/` _must"
                                          ^^^^^^ 被当成命令替换执行掉
    bash: line 1: .ops/: Is a directory
    say 渲染成: 顶层 .md 实测 2 件，全部已在  _must      ← 句子照样通顺

⇒ ★ **它不是「反引号有罪」**，而是「**在会被求值的位置**出现反引号时，
没有人明确表示这是故意的」。所以本守卫**不禁止**反引号（命令替换是合法 shell 特性），
只要求：被求值位置的反引号必须**有一条白名单条目 + 理由**，否则判红。

## 与「按命令名查」的区别（重要的实现选择）

任务书提醒「不得只查 `say` 而漏掉 `echo`/`printf`/数组赋值」。
本实现**按位置查**而非按命令名查 ⇒ 任何内建、任何自定义函数、
任何将来才出现的写法，只要反引号落在被求值的位置就报 —— 覆盖面是**超集**。

## 位置分类（由 shell 词法状态决定，不是文本搜索）

| 状态 | 会被求值？ | 行为 |
|---|---|---|
| `code`（未加引号） | ✅ 是（还会做词分割） | 报 |
| `dq`（双引号内） | ✅ 是 | 报 |
| `heredoc-expand`（`<<EOF` 未加引号的定界符） | ✅ 是 | 报 |
| `sq`（单引号内） | ❌ 否，逐字 | 不报 |
| `ansic`（`$'...'`） | ❌ 否，逐字 | 不报 |
| `heredoc-lit`（`<<'EOF'`） | ❌ 否，逐字 | 不报 |
| `comment`（`#` 起） | ❌ 否 | 不报 |
| 反斜杠转义 `` \` `` | ❌ 否 | 不报 |

★ 最后四行是本守卫的**阳性/阴性对照面**：`rebuild_full.sh:698,724` 的
`say '…`.ops/`…'"$_x"'…'` 是**正确**写法（反引号在单引号内），必须**不报**。
若守卫把它报了，守卫就退化成「一律禁止反引号」，那样会在第一次使用后被关掉。

## 白名单为什么以**行内容**为键，而不是 `文件:行号`

`文件:行号` 会**静默漂移**：任何人在上面插一行，条目就指向了**另一行**，
而守卫照样绿 ⇒ **一条会漂移的白名单比没有白名单更坏**（同 `P135-39`「写死必过期」）。
⇒ 键 = `(文件, 该行 strip 后的 md5 前 12 位)`。行**移位**仍匹配（好）；
行**内容改动**则 md5 不再匹配 ⇒ 变回未豁免 ⇒ 必须有人重新决定（好）。

## 双向检查

- **实物有、白名单无** ⇒ 判红（缺陷）。这就是主判据。
- **白名单有、实物无**（该 md5 在该文件里已找不到被求值位置的反引号）⇒ 判红 `STALE`。
  ★ 只做单向会让白名单**只增不减**，于是它慢慢覆盖一些已经不存在的行，
  而「为什么当初豁免」这条唯一信息就烂在里面。

## 退出码

    0  干净           1  有缺陷或 STALE           2  环境不可用（没扫到 .sh / 白名单不可读）

★★ rc=2 而不是「跳过」：`loop.md` 的「判据从未被计算不得记作 PASS/FAIL」。
一个「因为没扫到文件所以通过」的绿色，正是本系列反复付账的那种假绿。

## 用法

    .ops/scripts/check_backticks.py                # 全仓 .sh，默认
    .ops/scripts/check_backticks.py --selftest     # 自检（阳性/阴性/双向对照）
    .ops/scripts/check_backticks.py --demo         # 实跑演示「反引号被吞掉」的后果
    .ops/scripts/check_backticks.py --list-whitelist
    .ops/scripts/check_backticks.py --root DIR --whitelist FILE
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WL_DEFAULT = Path(__file__).resolve().parent.parent / "BACKTICK-WHITELIST.tsv"

# ── 会被求值的状态（其余一律不报）────────────────────────────────────────
EVALUATED = frozenset({"code", "dq", "heredoc-expand"})


def _md5_12(s: str) -> str:
    return hashlib.md5(s.strip().encode("utf-8")).hexdigest()[:12]


def scan_text(text: str, include_literal: bool = False, _eof_state: list[str] | None = None) -> list[tuple[int, int, str, str]]:
    """按 shell 词法状态扫出反引号。

    返回 [(行号, 列号, 状态, 反引号内的文本)]。行列均 1-based 行 / 0-based 列。
    ★ 状态跨行保持（字符串与 heredoc 都可以跨行）。

    include_literal=False（守卫用）：只报**被求值**位置的（见 EVALUATED）。
    include_literal=True（普查用）：把「字面」状态的也报出来，好让每一处都能被
      **逐处判定**「故意 / 缺陷」。★ 两者必须分开：守卫若报字面位置就会误报，
      而普查若只报求值位置，判据「逐处有判定」就变得**不可证伪**
      （只看了该看的那部分，却说"全部看过"）。
    """
    out: list[tuple[int, int, str, str]] = []
    state = "code"
    pending_hd: tuple[str, bool] | None = None
    active_hd: tuple[str, bool] | None = None

    for lineno, line in enumerate(text.splitlines(), 1):
        if active_hd:
            delim, expand = active_hd
            if line.strip() == delim:
                active_hd = None
            elif expand:
                for m in re.finditer(r"`([^`]*)`", line):
                    out.append((lineno, m.start(), "heredoc-expand", m.group(1)))
            elif include_literal:
                for m in re.finditer(r"`([^`]*)`", line):
                    out.append((lineno, m.start(), "heredoc-lit", m.group(1)))
            continue

        i, n = 0, len(line)
        while i < n:
            c = line[i]

            if state == "sq":
                if c == "`" and include_literal:
                    j = line.find("`", i + 1)
                    out.append((lineno, i, "sq", line[i + 1 : j] if j > 0 else "<unclosed>"))
                    i = (j + 1) if j > 0 else n
                    continue
                if c == "'":
                    state = "code"
                i += 1
                continue

            if state == "ansic":
                if c == "\\":
                    i += 2
                    continue
                if c == "`" and include_literal:
                    j = line.find("`", i + 1)
                    out.append((lineno, i, "ansic", line[i + 1 : j] if j > 0 else "<unclosed>"))
                    i = (j + 1) if j > 0 else n
                    continue
                if c == "'":
                    state = "code"
                i += 1
                continue

            if state == "dq":
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    state = "code"
                    i += 1
                    continue
                if c == "`":
                    j = line.find("`", i + 1)
                    out.append((lineno, i, "dq", line[i + 1 : j] if j > 0 else "<unclosed>"))
                    i = (j + 1) if j > 0 else n
                    continue
                i += 1
                continue

            # ── state == "code" ──
            if c == "\\":
                if include_literal and i + 1 < n and line[i + 1] == "`":
                    out.append((lineno, i, "escaped", "`"))
                i += 2
                continue
            if c == "#" and (i == 0 or line[i - 1] in " \t;|&()"):
                if include_literal:
                    for m in re.finditer(r"`([^`]*)`", line[i:]):
                        out.append((lineno, i + m.start(), "comment", m.group(1)))
                break  # 注释到行尾
            if c == "'":
                state = "sq"
                i += 1
                continue
            if c == '"':
                state = "dq"
                i += 1
                continue
            if c == "$" and i + 1 < n and line[i + 1] == "'":
                state = "ansic"
                i += 2
                continue
            if c == "<" and line.startswith("<<", i):
                m = re.match(r'<<(-?)\s*(["\']?)([A-Za-z_][A-Za-z0-9_]*)\2', line[i:])
                if m:
                    # ★ 定界符带引号 ⇒ heredoc 体不求值；不带引号 ⇒ 求值
                    pending_hd = (m.group(3), m.group(2) == "")
                    i += m.end()
                    continue
            if c == "`":
                j = line.find("`", i + 1)
                out.append((lineno, i, "code", line[i + 1 : j] if j > 0 else "<unclosed>"))
                i = (j + 1) if j > 0 else n
                continue
            i += 1

        if pending_hd:
            active_hd, pending_hd = pending_hd, None

    if _eof_state is not None:
        _eof_state.append(f"heredoc:{active_hd[0]}" if active_hd else state)
    return out


def load_whitelist(path: Path) -> tuple[dict[tuple[str, str], str], list[str]]:
    """返回 ({(file, md5_12): reason}, 解析错误列表)。"""
    wl: dict[tuple[str, str], str] = {}
    errs: list[str] = []
    if not path.exists():
        return wl, errs
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 3:
            errs.append(f"{path.name}:{lineno} 需要 3 个 TAB 分隔字段（file / md5_12 / reason），实得 {len(parts)}")
            continue
        f, h, reason = (p.strip() for p in parts)
        if not re.fullmatch(r"[0-9a-f]{12}", h):
            errs.append(f"{path.name}:{lineno} md5_12 格式非法：{h!r}")
            continue
        if not reason:
            errs.append(f"{path.name}:{lineno} reason 为空（豁免必须写理由）")
            continue
        wl[(f, h)] = reason
    return wl, errs


def collect_sh(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.sh") if "__pycache__" not in p.parts and p.is_file())


def run(root: Path, wl_path: Path, verbose: bool) -> int:
    files = collect_sh(root)
    if len(files) < 5:  # ★ 环境守卫：扫不到东西时不许报绿
        print(f"★★ 只找到 {len(files)} 个 .sh ⇒ 拒绝出具「无缺陷」这种假绿（rc=2）", file=sys.stderr)
        return 2

    wl, wl_errs = load_whitelist(wl_path)
    if wl_errs:
        for e in wl_errs:
            print(f"  ✗ 白名单解析失败 {e}", file=sys.stderr)
        return 2

    findings: list[tuple[str, int, int, str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    desync: list[str] = []

    for f in files:
        rel = str(f.relative_to(root))
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"  ✗ 读不了 {rel}: {e}", file=sys.stderr)
            return 2
        lines = text.splitlines()
        eof: list[str] = []
        hits = scan_text(text, _eof_state=eof)
        # ★★ 仪器同步断言：本树的 .sh 全部通过 bash -n（语法合法）⇒ 正确的词法扫描
        #    在文件末尾必须回到 code 状态。若停在引号/heredoc 里，说明**扫描器失步**，
        #    而失步的扫描器会把余下全文当成字面量 ⇒ 报「0 处」与真的没有缺陷同形。
        #    ⇒ 一律 rc=2，绝不出具「无缺陷」。
        if eof and eof[0] != "code":
            desync.append(f"{rel} 结束时仍在 {eof[0]!r} 状态")
        for lineno, col, st, inner in hits:
            if st not in EVALUATED:
                continue
            key = (rel, _md5_12(lines[lineno - 1]))
            seen_keys.add(key)
            if key in wl:
                if verbose:
                    print(f"  ○ 已豁免 {rel}:{lineno}（{wl[key]}）")
                continue
            findings.append((rel, lineno, col, st, inner))

    if desync:
        print(f"  ── 仪器失步 {len(desync)} 个文件（扫描器状态未回到 code ⇒ 结论不可信）──", file=sys.stderr)
        for d in desync:
            print(f"    ✗ {d}", file=sys.stderr)
        return 2

    stale = [k for k in wl if k not in seen_keys]

    n_wl = len(wl)
    print(f"  扫描 {len(files)} 个 .sh · 白名单 {n_wl} 条")
    if findings:
        print(f"  ── 缺陷 {len(findings)} 处（被求值位置的反引号，且未豁免）──")
        for rel, lineno, col, st, inner in findings:
            print(f"    ✗ {rel}:{lineno}:{col}  [{st}]  会执行: {inner[:70]!r}")
        print("     修法：改成 $( ) 并加注释说明是命令替换；或把消息里的反引号放进单引号内：")
        print("           say '… literal `x` …'\"$_var\"'…'")
    if stale:
        print(f"  ── STALE {len(stale)} 条（白名单有、实物已无 ⇒ 该收缩）──")
        for f, h in stale:
            print(f"    ✗ {f}  md5_12={h}  理由={wl[(f, h)]!r}")

    if findings or stale:
        return 1
    print(f"  ✓ 结论：{len(files)} 个 .sh 里，被求值位置的反引号 0 处未豁免，白名单 0 条过期")
    return 0


# ── 自检 ────────────────────────────────────────────────────────────────
_FIX_MUST_FLAG = {
    "dq": 'say "dq: `cmd1` here"\n',
    "code": "echo unquoted: `cmd2`\n",
    "assign": "x=`cmd3`\n",
    "heredoc-expand": "cat <<EOF2\nheredoc: `cmd5`\nEOF2\n",
}
_FIX_MUST_PASS = {
    "single-quote": "say 'sq: `literal` safe'\n",
    "escaped": 'echo "esc: \\`not-evaluated\\`"\n',
    "comment": "# comment: `cmd4` not evaluated\n",
    "ansic": "say $'ansic: `literal`'\n",
    "heredoc-lit": "cat <<'EOF3'\nheredoc-lit: `literal`\nEOF3\n",
    "adjacent-single-double": 'say \'★ `.ops/` 顶层'"$_x"'件\'\n',
    "command-subst": 'say "$(date -u)"\n',
}


def selftest() -> int:
    ok = fail = 0

    def chk(cond: bool, label: str) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"    ✗ {label}")

    for name, src in _FIX_MUST_FLAG.items():
        hits = [h for h in scan_text(src) if h[2] in EVALUATED]
        chk(len(hits) == 1, f"阳性 {name}: 期望 1 处，实得 {len(hits)}")
    for name, src in _FIX_MUST_PASS.items():
        hits = [h for h in scan_text(src) if h[2] in EVALUATED]
        chk(len(hits) == 0, f"阴性 {name}: 期望 0 处，实得 {len(hits)} ⇒ 误报")

    # 白名单双向：STALE 必须能被触发
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.sh").write_text("#!/bin/bash\n" + _FIX_MUST_PASS["single-quote"], encoding="utf-8")
        for i in range(5):
            (root / f"pad{i}.sh").write_text("#!/bin/bash\necho ok\n", encoding="utf-8")
        wl = root / "wl.tsv"
        wl.write_text("", encoding="utf-8")
        chk(run(root, wl, False) == 0, "干净树：期望 rc=0")

        (root / "a.sh").write_text('#!/bin/bash\nsay "bad: `x`"\n', encoding="utf-8")
        chk(run(root, wl, False) == 1, "注入缺陷：期望 rc=1")

        line = 'say "bad: `x`"'
        wl.write_text(f"a.sh\t{_md5_12(line)}\t自检用理由\n", encoding="utf-8")
        chk(run(root, wl, False) == 0, "缺陷已豁免：期望 rc=0")

        (root / "a.sh").write_text('#!/bin/bash\nsay "changed: `x`"\n', encoding="utf-8")
        chk(run(root, wl, False) == 1, "行内容改动⇒豁免失效：期望 rc=1")

        (root / "a.sh").write_text("#!/bin/bash\necho ok\n", encoding="utf-8")
        chk(run(root, wl, False) == 1, "STALE（实物已无）：期望 rc=1")

        wl.write_text("a.sh\tzzzzzzzzzzzz\tx\n", encoding="utf-8")
        chk(run(root, wl, False) == 2, "白名单格式非法：期望 rc=2")

        # ★ 仪器失步：未闭合的单引号 ⇒ 扫描器停在 sq 状态 ⇒ 必须 rc=2，
        #   绝不能因为它「看起来扫完了」而出具「无缺陷」。
        (root / "a.sh").write_text("#!/bin/bash\nsay 'unterminated\n", encoding="utf-8")
        chk(run(root, Path(td) / "none.tsv", False) == 2, "仪器失步（未闭合单引号）：期望 rc=2")
        (root / "a.sh").write_text("#!/bin/bash\necho ok\n", encoding="utf-8")

    print(f"  自检：{ok} 通过 / {fail} 不符")
    return 0 if fail == 0 else 1


def inventory(root: Path, noncomment_only: bool) -> int:
    """普查：把**每一处**反引号连状态一起列出，逐处给定「求值⇒缺陷 / 字面⇒合法」。"""
    files = collect_sh(root)
    if len(files) < 5:
        print(f"★★ 只找到 {len(files)} 个 .sh ⇒ 拒绝出具普查结论（rc=2）", file=sys.stderr)
        return 2
    n_tot = n_eval = 0
    for f in files:
        rel = str(f.relative_to(root))
        text = f.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        per: dict[int, list[tuple[str, str]]] = {}
        for lineno, col, st, inner in scan_text(text, include_literal=True):
            per.setdefault(lineno, []).append((st, inner))
        for lineno in sorted(per):
            hits = per[lineno]
            is_eval = any(h[0] in EVALUATED for h in hits)
            if noncomment_only and all(h[0] == "comment" for h in hits):
                continue
            n_tot += len(hits)
            n_eval += sum(1 for h in hits if h[0] in EVALUATED)
            verdict = "缺陷" if is_eval else "合法"
            print(f"    {verdict}  {rel}:{lineno}  {[f'{s}`{i}`' for s, i in hits]}")
            print(f"           {lines[lineno - 1].strip()[:110]}")
    scope = "非注释位置" if noncomment_only else "全部位置（含注释）"
    print(f"  ── 普查：{len(files)} 个 .sh · {scope} · 反引号 {n_tot} 处，其中被求值 {n_eval} 处")
    return 1 if n_eval else 0


def demo() -> int:
    """实跑一次，让「反引号被吞掉」的后果可见。"""
    src = 'say "顶层 .md 实测 2 件，全部已在 `.ops/` _must"'
    script = 'say(){ printf "  渲染成: %s\\n" "$*"; }; ' + src
    print(f"  源码: {src}")
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    for ln in (r.stdout + r.stderr).splitlines():
        print(f"  {ln}")
    print("  ★ 注意：句子仍然通顺 —— 这就是它复发 4 次都没被看出来的原因。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="被求值位置的反引号守卫")
    ap.add_argument("--root", default=None, help="扫描根（默认本脚本上两级）")
    ap.add_argument("--whitelist", default=None, help="白名单 TSV")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--list-whitelist", action="store_true")
    ap.add_argument("--inventory", action="store_true", help="普查每处反引号的状态（判据① 用）")
    ap.add_argument("--noncomment-only", action="store_true", help="普查时只看非注释位置")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if a.demo:
        return demo()
    if a.inventory:
        root_i = Path(a.root).resolve() if a.root else Path(__file__).resolve().parent.parent.parent
        return inventory(root_i, a.noncomment_only)

    root = Path(a.root).resolve() if a.root else Path(__file__).resolve().parent.parent.parent
    wl = Path(a.whitelist).resolve() if a.whitelist else WL_DEFAULT

    if a.list_whitelist:
        entries, errs = load_whitelist(wl)
        print(f"  白名单 {wl.name}：{len(entries)} 条")
        for (f, h), reason in sorted(entries.items()):
            print(f"    {f}  {h}  {reason}")
        for e in errs:
            print(f"    ✗ {e}")
        return 1 if errs else 0

    return run(root, wl, a.verbose)


if __name__ == "__main__":
    sys.exit(main())