#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_pins.py —— 钉住件索引（`.ops/archive/PINS.md`）与实物的双向一致检查。

P135-61（Cycle 331）· 决定三百二十。

设计要点（改动前请先读卡 `revolve/P135-61-PINS-INDEX.md`）：

1. **只读。** 本脚本不创建、不删除、不改名任何 `_pinned_*.zip`，也不重写 `PINS.md`。
   索引里唯一不可再生的字段是「可弃性 + 理由」；若本脚本**生成**索引，
   `md5 不符` 这条判据就永远不会触发（刚算出来的当然相符）⇒ 检查退化成恒绿。
   故 `--list` 只打印到 **stdout**，**永不**重定向成文件。

2. **三态，三个不同退出码。**
       0 = 一致      （索引 ⊨ 归档现状）
       1 = 不一致    （内容性缺陷 —— 照着索引做决定会被骗）
       2 = 不可判定  （环境性缺测 —— 这里根本没有归档可比）
       3 = 用法/内部错误
   合并 1 与 2 会让上游把「没测」当成「失败」，进而训练人忽略这道闸门。
   （loop 规矩：判据从未被计算不得记作 PASS/FAIL。）

3. **重复 md5 是合法的，不报警。**
   钉住 = 复制当前根包 ⇒ 两次钉住之间没重新打包，字节当然相同
   （`_pinned_C315base` 与 `_pinned_C315base2` 实测逐字节相同）。
   把重复当缺陷会在一段完全合法的状态上报红。

4. **两种"缺失"结局相反**（最易做错的一处）：
   · `archive/` 整个不在            ⇒ 不可判定(2) —— git 检出/包内本就没有归档
   · `archive/` 在、实物在、索引不在 ⇒ 不一致(1)   —— 有人删了索引，这是真缺陷
   都归到 2 会让「索引被删」静默通过。
"""

import os
import re
import subprocess
import sys

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_UNDECIDABLE = 2
EXIT_USAGE = 3

PIN_RE = re.compile(r"^_pinned_(?P<tag>.+)\.zip$")
MD5_RE = re.compile(r"^[0-9a-f]{32}$")
# ★★ 索引**不得**放在 archive/ 里（初稿放错过，是本卡实测发现的）：
#   三态判据靠「archive 目录是否存在」区分「不可判定」与「不一致」；
#   把索引放进 archive/ 会让**任何一次 git 检出**都拥有那个目录（里面只有索引、没有 zip）
#   ⇒ 每次都在 git 侧报「索引有 6 条而实物 0 份」⇒ 恒红 ⇒ 正是「会误报的守卫第一次用完就被关掉」。
#   ⇒ 索引放在 `.ops/` 根级：随 `cp -f "$ROOT"/.ops/*` 通配入包、且被 rebuild_full 的
#     `.ops/*.md ⊆ _MUST` 断言保护；archive 侧缺席时如实报「不可判定」。
INDEX_NAME = "PINS.md"

USABLE = ("不可弃", "可弃")


# ---------------------------------------------------------------- 物理侧

def _md5(path):
    """返回 32 位小写十六进制；失败返回 ''（**不得**当成"相符"，见 docstring 2）。"""
    try:
        with open(path, "rb") as fh:
            h = __import__("hashlib").md5()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def scan_archive(archive_dir):
    """-> (dict tag -> {md5, size, path}, list of md5-failure tags)

    ★ 只读目录，不写任何东西。
    """
    pins, bad = {}, []
    if not os.path.isdir(archive_dir):
        return None, []          # None 表示目录不存在（与"空目录"不同）
    for name in sorted(os.listdir(archive_dir)):
        m = PIN_RE.match(name)
        if not m:
            continue
        tag = m.group("tag")
        path = os.path.join(archive_dir, name)
        if not os.path.isfile(path):
            continue
        digest = _md5(path)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        if not MD5_RE.match(digest):
            bad.append(tag)
        pins[tag] = {"md5": digest, "size": size, "path": path}
    return pins, bad


# ---------------------------------------------------------------- 索引侧

def parse_index(index_path):
    """解析 PINS.md 表格 -> (dict tag -> row, list of problems)

    只认以 `| ` 开头、第二列形如 `_pinned_...` 的行；表头与分隔行自动跳过。
    行的字段数不足 7 ⇒ 记为问题（**不**静默丢弃）。
    """
    rows, problems = {}, []
    try:
        with open(index_path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        return None, ["无法读取索引：%s" % exc]

    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        head = cells[0].strip("`")
        if not head.startswith("_pinned_"):
            continue                      # 表头 / 分隔 / 其它表格
        tag = head[len("_pinned_"):]
        if len(cells) < 7:
            problems.append("第 %d 行（%s）字段数 %d < 7" % (lineno, head, len(cells)))
            continue
        # ★ 剔除 Markdown 强调：本表是**人维护**的，人手写时自然会加 `**粗体**`。
        #   若因此判红，人会去跟检查器争格式而不是去写判断 —— 那正是「误报的守卫被关掉」。
        #   ★ 但**枚举仍严格**：`**也许**` 归一化成 `也许` 之后照样不在 不可弃/可弃 内 ⇒ 仍红。
        def _plain(x):
            return x.strip().strip("`").strip("*").strip("_").strip()
        md5, size, date, usage, usable, reason = (_plain(c) for c in cells[1:7])
        rows[tag] = {
            "md5": md5,
            "size": size,
            "date": date,
            "usage": usage,
            "usable": usable,
            "reason": reason,
            "lineno": lineno,
        }
        if usable not in USABLE:
            problems.append("第 %d 行（%s）可弃性='%s' 不在 %s 内" % (lineno, head, usable, "/".join(USABLE)))
        if not reason:
            problems.append("第 %d 行（%s）理由为空 —— 空理由等于没做决策" % (lineno, head))
        if not MD5_RE.match(md5):
            problems.append("第 %d 行（%s）md5 非 32 位十六进制：'%s'" % (lineno, head, md5))
    return rows, problems


# ---------------------------------------------------------------- 检查

def check(archive_dir, index_path, out=print):
    """跑 T1–T3 / T7。返回其中一个 EXIT_* 常量。"""
    pins, bad_md5 = scan_archive(archive_dir)

    # ---- T7 第一半：archive/ 整个不在 ⇒ 不可判定
    if pins is None:
        out("  ★ 钉住件索引**不可判定**：archive 目录不存在（%s）" % archive_dir)
        out("     ⇒ 不可判定 ≠ 通过（此处本就没有归档可比；git 检出与包内都是这种情形）")
        return EXIT_UNDECIDABLE

    if bad_md5:
        out("  ★ 钉住件索引**不可判定**：%d 份钉住件算不出 md5（%s）" %
            (len(bad_md5), ", ".join("_pinned_%s" % t for t in bad_md5)))
        out("     ⇒ 空/非法 md5 不得当作「相符」（P135-60：空值与空值相等曾静默认证坏基线）")
        return EXIT_UNDECIDABLE

    index_exists = os.path.isfile(index_path)
    if not index_exists and not pins:
        # 空归档 + 无索引 ⇒ 无事可判，但**明确**说明，不冒充"通过一切"
        out("  ✓ 钉住件索引一致：0 份钉住件，且无索引（无事可判）")
        return EXIT_OK

    if not index_exists:
        # ---- T7 第二半：实物在而索引不在 ⇒ 不一致（真缺陷）
        out("  ✗ 钉住件索引**未通过**：实物 %d 份钉住件，但索引不存在（%s）" %
            (len(pins), index_path))
        out("     ⇒ 有人删了索引 ⇒ 现在无从判断哪份基线可弃")
        out("     逐件点名：%s" % ", ".join("_pinned_%s" % t for t in sorted(pins)))
        out("     ★ 这是「不一致」而**不是**「不可判定」：归档在、实物在，索引本应也在。")
        return EXIT_MISMATCH

    rows, problems = parse_index(index_path)
    if rows is None:
        out("  ★ 钉住件索引**不可判定**：%s" % "; ".join(problems))
        return EXIT_UNDECIDABLE

    fails = []

    # T1 / T3 方向一：实物有而索引无
    only_phys = sorted(set(pins) - set(rows))
    for tag in only_phys:
        fails.append("实物有而索引无：_pinned_%s（%s / %d B）—— 新钉未登记？"
                     % (tag, pins[tag]["md5"][:12], pins[tag]["size"]))

    # T3 方向二：索引有而实物无
    only_idx = sorted(set(rows) - set(pins))
    for tag in only_idx:
        fails.append("索引有而实物无：_pinned_%s（索引第 %d 行）—— 已删未销账？"
                     % (tag, rows[tag]["lineno"]))

    # T2 共有条目的校验字段
    for tag in sorted(set(pins) & set(rows)):
        p, r = pins[tag], rows[tag]
        if p["md5"] != r["md5"]:
            fails.append("md5 不符：_pinned_%s 期望 %s / 实得 %s"
                         % (tag, r["md5"], p["md5"]))
        if str(p["size"]) != r["size"]:
            fails.append("体积不符：_pinned_%s 期望 %s / 实得 %d"
                         % (tag, r["size"], p["size"]))

    for prob in problems:
        fails.append("索引格式：%s" % prob)

    if fails:
        out("  ✗ 钉住件索引**未通过**：%d 处（实物 %d 份 / 索引 %d 条）"
            % (len(fails), len(pins), len(rows)))
        for f in fails:
            out("     · %s" % f)
        return EXIT_MISMATCH

    # 一致：顺带报一次可弃性汇总（这是索引的**用处**，不是判据）
    n_keep = sum(1 for r in rows.values() if r["usable"] == "不可弃")
    n_drop = sum(1 for r in rows.values() if r["usable"] == "可弃")
    out("  ✓ 钉住件索引一致：实物 %d 份 = 索引 %d 条（md5/体积逐条相符，双向差分为 0）"
        % (len(pins), len(rows)))
    out("     ※ 由索引可判断：不可弃 %d 份 · 可弃 %d 份（★ 只是建议，本脚本不删任何东西）"
        % (n_keep, n_drop))
    return EXIT_OK


# ---------------------------------------------------------------- 子命令

def cmd_list(archive_dir):
    """把实物侧的机械字段打到 **stdout**，供人粘贴成索引行。永不写文件。"""
    pins, bad = scan_archive(archive_dir)
    if pins is None:
        print("  ★ 不可判定：archive 目录不存在（%s）" % archive_dir)
        return EXIT_UNDECIDABLE
    if not pins:
        print("  （0 份钉住件）")
        return EXIT_OK
    print("  ★ 以下为实物侧机械字段（可弃性/用途/理由必须由人填，本脚本不猜）：")
    print()
    print("  | tag | md5(32) | 体积 B | 日期 | 用途 | 可弃性 | 理由 |")
    print("  |---|---|---|---|---|---|---|")
    for tag in sorted(pins):
        p = pins[tag]
        day = ""
        try:
            # ★ 用 timezone-aware 的 fromtimestamp：utcfromtimestamp 在 3.12+ 已 DeprecationWarning，
            #   而闸门输出里出现 warning 会训练人忽略闸门（同「误报的守卫会被关掉」）。
            import datetime
            day = datetime.datetime.fromtimestamp(
                os.path.getmtime(p["path"]), datetime.timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            day = "????-??-??"
        flag = "  ★md5 计算失败" if tag in bad else ""
        print("  | `_pinned_%s` | `%s` | %d | %s | ？ | ？ | ？ |%s"
              % (tag, p["md5"], p["size"], day, flag))
    return EXIT_UNDECIDABLE if bad else EXIT_OK


def cmd_selftest():
    """内置夹具自检（不碰真 archive）。"""
    import tempfile
    import shutil

    passed = failed = 0

    def expect(name, got, want):
        nonlocal passed, failed
        if got == want:
            passed += 1
            print("    ✓ %s" % name)
        else:
            failed += 1
            print("    ✗ %s（期望 %s，实得 %s）" % (name, want, got))

    tmp = tempfile.mkdtemp(prefix="pinselftest.")
    try:
        arc = os.path.join(tmp, "archive")
        idx = os.path.join(tmp, INDEX_NAME)          # ★ 索引在 archive/ **之外**

        # 1 archive/ 不在 ⇒ 2
        expect("archive 缺失 ⇒ 不可判定(2)",
               check(arc, idx, out=lambda *a: None), EXIT_UNDECIDABLE)

        os.makedirs(arc)
        # 2 空目录 + 无索引 ⇒ 0
        expect("空归档无索引 ⇒ 一致(0)",
               check(arc, idx, out=lambda *a: None), EXIT_OK)

        # 造两份钉住件：故意让它们**内容相同**（重复 md5 必须被允许）
        for tag in ("AAA", "BBB"):
            with open(os.path.join(arc, "_pinned_%s.zip" % tag), "wb") as fh:
                fh.write(b"identical-bytes")
        d = _md5(os.path.join(arc, "_pinned_AAA.zip"))
        n = os.path.getsize(os.path.join(arc, "_pinned_AAA.zip"))

        # 3 实物在而索引不在 ⇒ 1（不是 2！）
        expect("实物在·索引不在 ⇒ 不一致(1)",
               check(arc, idx, out=lambda *a: None), EXIT_MISMATCH)

        def write_index(rows):
            with open(idx, "w", encoding="utf-8") as fh:
                fh.write("| tag | md5(32) | 体积 B | 日期 | 用途 | 可弃性 | 理由 |\n")
                fh.write("|---|---|---|---|---|---|---|\n")
                for t, md, sz, us, rs in rows:
                    fh.write("| `_pinned_%s` | `%s` | %d | 2026-12-01 | 夹具 | %s | %s |\n"
                             % (t, md, sz, us, rs))

        # 4 两条齐全且 md5 相同 ⇒ 0（重复 md5 不得报警）
        write_index([("AAA", d, n, "不可弃", "自检"), ("BBB", d, n, "可弃", "自检")])
        expect("重复 md5 合法 ⇒ 一致(0)",
               check(arc, idx, out=lambda *a: None), EXIT_OK)

        # 5 注入 A：实物多一份 ⇒ 1 且指名
        with open(os.path.join(arc, "_pinned_ZZTESTA.zip"), "wb") as fh:
            fh.write(b"extra")
        buf = []

        def cap(*a):
            buf.append(" ".join(str(x) for x in a))
        rc = check(arc, idx, out=cap)
        blob = "\n".join(buf)
        expect("注入A 实物多 ⇒ 不一致(1)", rc, EXIT_MISMATCH)
        expect("注入A 指名 ZZTESTA", "ZZTESTA" in blob, True)
        os.remove(os.path.join(arc, "_pinned_ZZTESTA.zip"))

        # 6 注入 B：索引多一条 ⇒ 1 且指名
        write_index([("AAA", d, n, "不可弃", "自检"), ("BBB", d, n, "可弃", "自检"),
                     ("ZZTESTB", d, n, "可弃", "注入")])
        buf = []
        rc = check(arc, idx, out=cap)
        blob = "\n".join(buf)
        expect("注入B 索引多 ⇒ 不一致(1)", rc, EXIT_MISMATCH)
        expect("注入B 指名 ZZTESTB", "ZZTESTB" in blob, True)

        # 7 注入 C：内容被换 ⇒ 1 且指名 + 双值
        with open(os.path.join(arc, "_pinned_AAA.zip"), "wb") as fh:
            fh.write(b"TAMPERED")
        buf = []
        rc = check(arc, idx, out=cap)
        blob = "\n".join(buf)
        expect("注入C 内容变 ⇒ 不一致(1)", rc, EXIT_MISMATCH)
        expect("注入C 指名 AAA", "AAA" in blob, True)
        expect("注入C 给期望值", d in blob, True)
        expect("注入C 给实得值", _md5(os.path.join(arc, "_pinned_AAA.zip")) in blob, True)

        # 8 体积不符也单独能红（改了内容体积也变了，这里显式构造"同 md5 不同体积"不可能，
        #    故退而验证体积字段确实参与比较：把索引体积写错一位）
        write_index([("AAA", d, n, "不可弃", "自检"), ("BBB", d, n + 1, "可弃", "自检")])
        with open(os.path.join(arc, "_pinned_AAA.zip"), "wb") as fh:
            fh.write(b"identical-bytes")
        buf = []
        rc = check(arc, idx, out=cap)
        expect("体积不符 ⇒ 不一致(1)", rc, EXIT_MISMATCH)
        expect("体积不符 指名 BBB", "BBB" in "\n".join(buf), True)

        # 9a Markdown 强调可容忍（人写时自然会加粗）
        write_index([("AAA", d, n, "**不可弃**", "自检"), ("BBB", d, n, "`可弃`", "自检")])
        expect("可弃性带强调 ⇒ 仍一致(0)",
               check(arc, idx, out=lambda *a: None), EXIT_OK)

        # 9 可弃性非法值 ⇒ 1
        write_index([("AAA", d, n, "也许", "自检"), ("BBB", d, n, "可弃", "自检")])
        expect("可弃性非法 ⇒ 不一致(1)",
               check(arc, idx, out=lambda *a: None), EXIT_MISMATCH)

        # 10 理由为空 ⇒ 1
        write_index([("AAA", d, n, "不可弃", ""), ("BBB", d, n, "可弃", "自检")])
        expect("理由为空 ⇒ 不一致(1)",
               check(arc, idx, out=lambda *a: None), EXIT_MISMATCH)

        # 11 索引 md5 非法 ⇒ 1
        write_index([("AAA", "deadbeef", n, "不可弃", "自检"), ("BBB", d, n, "可弃", "自检")])
        expect("索引 md5 非 32 hex ⇒ 不一致(1)",
               check(arc, idx, out=lambda *a: None), EXIT_MISMATCH)

        # 12 空归档 + 有条目的索引 ⇒ 1（索引有而实物无）
        for tag in ("AAA", "BBB"):
            os.remove(os.path.join(arc, "_pinned_%s.zip" % tag))
        expect("空归档但有索引 ⇒ 不一致(1)",
               check(arc, idx, out=lambda *a: None), EXIT_MISMATCH)

        # 13 只读性：全程不得留下任何非预期文件
        os.remove(idx)
        expect("自检未创建多余文件", sorted(os.listdir(arc)), [])
        # 14 ★ 索引**不得**被写进 archive/（否则 git 检出侧会恒红）
        expect("索引不在 archive/ 内", os.path.exists(os.path.join(arc, INDEX_NAME)), False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("  自检：%d 通过 / %d 不符" % (passed, failed))
    return EXIT_OK if failed == 0 else EXIT_MISMATCH


# ---------------------------------------------------------------- main

def main(argv):
    root = None
    mode = "check"
    for a in argv:
        if a in ("--check",):
            mode = "check"
        elif a in ("--list",):
            mode = "list"
        elif a in ("--selftest",):
            mode = "selftest"
        elif a.startswith("--root="):
            root = a.split("=", 1)[1]
        elif a in ("-h", "--help"):
            print(__doc__)
            return EXIT_OK
        else:
            print("★★ 未知参数：%s" % a)
            return EXIT_USAGE

    if mode == "selftest":
        return cmd_selftest()

    if root is None:
        # 默认：脚本位于 <root>/.ops/scripts/ ⇒ 上溯两级
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    archive_dir = os.path.join(root, ".ops", "archive")
    # ★ 索引在 `.ops/` 根级，不在 archive/ 里（见文件头 INDEX_NAME 处的注释）
    index_path = os.path.join(root, ".ops", INDEX_NAME)

    if mode == "list":
        return cmd_list(archive_dir)

    print("[check_pins] root=%s" % root)
    return check(archive_dir, index_path)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))