#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_md5_pins.py —— **源码段 md5 钉子**的真计算校验（`P138-1` · `DEF-400-01` · 决定三百八十九）。

## 为什么需要这个脚本

`Cycle 400` 发现：`rand_test_p` 被**五处**正式台账钉在 `md5 01bda5a8b047`，
而该值对**任何序列化、任何 git 修订都不命中**（`DEF-400-01`）。
⇒ 钉子是**从未被真正计算过**的，机制形同虚设。
本脚本是它的修法：**只钉能被重新算出来的东西，并且每次真算一遍**。

## 设计要点（改动前请先读本节）

1. **`--selftest` 必须也让"假钉子"成为计算结果，而不是注释。**
   若脚本只是`# 01bda5a8b047 是假的`，那它就是又一个「看起来核过」的断言 ——
   正是本缺陷的病根。故 `selftest` 会**重现 6 种序列化**并断言
   `01bda5a8b047` 对**全部**都不命中；"它是假钉子"这句话因此是算出来的。

2. **三种缺失分开，三个退出码**（沿用 `check_pins.py` 的契约）。
       0 = 全部相符          1 = 有不符（真缺陷）
       2 = 不可判定（文件不在 / 找不到该函数）   3 = 用法或自检失败
   ★ loop 规矩：判据**从未被计算**不得记作 PASS/FAIL ⇒ 2 绝不并入 0。

3. **不做模糊路径解析。** 清单里写**完整相对路径**。
   `Cycle 401` 的普查实测：全仓 189 组 `(文件, md5)` 里有 54 组「不符」，
   但其中大量是**同名文件在多目录**造成的错配（`sgmn_module_hebb_v7.py` 等），
   以及 `SGMN_LOOP_full.zip` 这种**每次重打包都会变**的合法变动。
   ⇒ 朴素 resolver 产出的"缺陷"经不起逐条复核，**故本脚本不做猜测**。

4. **`length` 也要钉。** 只钉 md5 时，若两个不同的序列化恰好等长，报错信息会看不出差别；
   同时 `len=842` 是 `Cycle 401` 独立复算过的锚点，写进清单等于再加一道交叉核对。

5. **空串 md5 `d41d8cd98f00b204e9800998ecf8427e` 是一类真实事故**
   （普查里 `table.md` 就钉着这个值 —— 当时文件是空的）。
   `selftest` 断言清单里**没有任何**非空段被钉成空串 md5。
"""

import ast
import hashlib
import sys
import textwrap
from pathlib import Path

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_UNDECIDABLE = 2
EXIT_USAGE = 3

EMPTY_MD5 = "d41d8cd98f00b204e9800998ecf8427e"

#: ★ 历史上被广泛使用、但**从未被任何序列化算出**过的假钉子（`DEF-400-01`）。
#: `selftest` 会重新验证这一点；若哪天它真的命中了，说明源函数被改成了那个样子 —— 同样要报警。
BOGUS_PINS = ["01bda5a8b047"]

#: 清单：**源码段**（source segment）钉子。每条都必须是可重算的。
#: `kind="func"` ⇒ 用 `ast` 取该 `FunctionDef` 的源码段（`ast.get_source_segment`）。
MANIFEST = [
    {
        "name": "rand_test_p",
        "file": "dir136/R1_task136.py",
        "kind": "func",
        "md5": "8c63090f54e3bb2d14a3f891783751dc",
        "length": 842,
        "note": "D-137 复用的 sign-flip 置换检验；dir136/dir137 逐字相同",
    },
    {
        "name": "rand_test_p",
        "file": "dir137/R1_task137.py",
        "kind": "func",
        "md5": "8c63090f54e3bb2d14a3f891783751dc",
        "length": 842,
        "note": "同上；两文件同 md5 即「逐字派生」的**可计算**证明",
    },
]

ROOT = Path(__file__).resolve().parent.parent.parent


def _segment(path: Path, name: str):
    """返回 (源码段, 段长)；找不到该函数返回 (None, None)。"""
    src = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            seg = ast.get_source_segment(src, node)
            return seg, len(seg)
    return None, None


def _variants(path: Path, name: str):
    """6 种可能的"当时算的是什么"序列化。用于证明假钉子对**全部**不命中。"""
    src = path.read_text(encoding="utf-8")
    seg, _ = _segment(path, name)
    out = {}
    if seg is None:
        return out
    out["raw_segment"] = seg
    out["dedent"] = textwrap.dedent(seg)
    out["strip"] = seg.strip()
    out["dedent_strip"] = textwrap.dedent(seg).strip()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            out["ast_unparse"] = ast.unparse(node)
            body = node.body
            if body:
                out["body_only"] = ast.get_source_segment(
                    src, body[0]
                ) and "\n".join(
                    filter(None, (ast.get_source_segment(src, b) for b in body))
                )
            break
    return {k: v for k, v in out.items() if v is not None}


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def verify(verbose=True):
    """返回 (最差状态, 行列表)。状态取 max：MISMATCH > UNDECIDABLE > OK。"""
    worst = EXIT_OK
    lines = []

    def emit(s):
        lines.append(s)
        if verbose:
            print(s)

    ok = bad = und = 0
    for e in MANIFEST:
        p = ROOT / e["file"]
        label = f"{e['name']} @ {e['file']}"
        if not p.is_file():
            emit(f"  ?  {label}：文件不存在 ⇒ 不可判定")
            und += 1
            worst = max(worst, EXIT_UNDECIDABLE)
            continue
        if e["kind"] == "func":
            seg, length = _segment(p, e["name"])
        else:
            seg, length = p.read_text(encoding="utf-8"), None
        if seg is None:
            emit(f"  ?  {label}：找不到该函数 ⇒ 不可判定")
            und += 1
            worst = max(worst, EXIT_UNDECIDABLE)
            continue
        got = _md5(seg)
        if got == e["md5"] and (length is None or length == e["length"]):
            emit(f"  ✓  {label}  md5={got[:12]}…  len={length}")
            ok += 1
        else:
            emit(
                f"  ✗  {label}  钉 {e['md5'][:12]}… / 实 {got[:12]}…"
                f"  len 钉 {e['length']} / 实 {length}"
            )
            bad += 1
            worst = max(worst, EXIT_MISMATCH)
    emit(f"  ── 相符 {ok} · 不符 {bad} · 不可判定 {und} ──")
    return worst, lines


def selftest():
    """让三个"看起来核过"的说法变成计算结果。任一失败 ⇒ 退出 3。"""
    fails = []

    def must(cond, what):
        print(("  ✓  " if cond else "  ✗  ") + what)
        if not cond:
            fails.append(what)

    print("[1/5] 清单条目逐个真算")
    st, _ = verify(verbose=False)
    must(st == EXIT_OK, f"清单全部相符（实得状态 {st}）")

    print("[2/5] 负控：把钉值翻一个 hex 位，必须被检出")
    if MANIFEST:
        import copy

        saved = copy.deepcopy(MANIFEST)
        try:
            e = MANIFEST[0]
            flip = "0" if e["md5"][0] != "0" else "1"
            e["md5"] = flip + e["md5"][1:]
            st2, _ = verify(verbose=False)
            must(st2 == EXIT_MISMATCH, f"改一位后必须报不符（实得 {st2}）")
        finally:
            MANIFEST[:] = saved
        st3, _ = verify(verbose=False)
        must(st3 == EXIT_OK, f"还原后必须恢复相符（实得 {st3}）")

    print("[3/5] 负控：长度钉错也必须被检出（不只比 md5）")
    if MANIFEST:
        saved = MANIFEST[0]["length"]
        try:
            MANIFEST[0]["length"] = saved + 1
            st4, _ = verify(verbose=False)
            must(st4 == EXIT_MISMATCH, f"长度改 +1 后必须报不符（实得 {st4}）")
        finally:
            MANIFEST[0]["length"] = saved

    print("[4/5] ★ 假钉子必须对**全部**序列化都不命中（这才是算出来的结论）")
    p = ROOT / MANIFEST[0]["file"]
    vs = _variants(p, MANIFEST[0]["name"])
    must(len(vs) >= 5, f"至少重现 5 种序列化（实得 {len(vs)}：{sorted(vs)}）")
    for bogus in BOGUS_PINS:
        hits = [k for k, v in vs.items() if _md5(v).startswith(bogus)]
        must(not hits, f"假钉子 {bogus} 命中 0 种序列化（命中：{hits or '无'}）")

    print("[5/5] 空串 md5 不得被当成本段的钉值")
    must(EMPTY_MD5 not in {e["md5"] for e in MANIFEST}, "清单里无空串 md5")
    seg, _ = _segment(p, MANIFEST[0]["name"])
    must(seg is not None and _md5(seg) != EMPTY_MD5, "本段内容非空（md5 ≠ 空串）")

    print(f"\n自检{'通过' if not fails else f'失败 {len(fails)} 项'}")
    return fails


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    if "--help" in flags or "-h" in flags:
        print(__doc__)
        return EXIT_OK
    if args:
        print(f"用法错误：不接受位置参数 {args}", file=sys.stderr)
        return EXIT_USAGE
    unknown = flags - {"--selftest", "--quiet"}
    if unknown:
        print(f"用法错误：未知选项 {sorted(unknown)}", file=sys.stderr)
        return EXIT_USAGE

    if "--selftest" in flags:
        return EXIT_OK if not selftest() else EXIT_USAGE

    print("=== 源码段 md5 钉子（真计算）===")
    worst, _ = verify(verbose="--quiet" not in flags)
    if worst == EXIT_OK:
        print("判决：全部相符")
    elif worst == EXIT_MISMATCH:
        print("判决：★ 有不符 —— 源段被改过，或钉子写错了")
    else:
        print("判决：不可判定 —— 有文件/函数找不到（不得记作 PASS）")
    return worst


if __name__ == "__main__":
    sys.exit(main(sys.argv))