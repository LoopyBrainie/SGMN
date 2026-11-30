#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tree_census.py —— trainer 树 ⟷ git 归档 的双向差普查（`P135-30` 的手动普查，`P135-32` 固化成工具）

由来
----
`P135-30`/决定二百八十 用一次性脚本查了「git 归档」与「trainer 实际树」这两个**独立副本**，
一次就查出 **5 件真缺口** —— 而它们对当时的**四条断言同时是绿的**
（`MANIFEST` 只验已在包内者、门A 只问声明==实际、门B 只问缺席集合里有没有卡片、
`00_SCOPE` 只覆盖源树根级）。本工具把那次的逻辑固化成可重复执行的命令，
以便接进 `repack.sh` 成为**常设闸门**。

三个方向（缺一不可，只看任何一个都会误判）
------------------------------------------
  方向1  ref 有 / cur 无     = **归档缺口**（★ 危险方向：打包器只读 cur ⇒ 包里就缺它）
  方向2  cur 有 / ref 无     = 未提交内容（★ **不得一律判红**，见下）
  方向3  同名异内容          = **静默分叉**（路径对得上、计数相等、断言全绿，内容却不同）

★ 方向2 为什么不得一律判红：`P135-30` 实测 5 件「trainer 有 git 无」全部是
  `revolve/DIR-21/` 里多放的 `dir21/` 副本，与 git 的同名文件**逐字节相同** ⇒ **零信息增量**。
  一律判红会逼人「为了消红」去把这些副本塞进归档 —— 那是**污染归档**。
  故本工具**按 md5 判、不按路径判**：能对上号的报「冗余副本（内容等同 X）」，对不上的才报「疑似新内容」。

子命令
------
  gen    --root DIR [--out F]                     从**文件系统**生成清单（被检侧，跑在 trainer）
  gitgen --repo GITDIR --subdir S [--out F]       从**git HEAD** 生成清单（参照侧，跑在本地）
  cmp    --ref F --cur F [--stamp TAG]            比对两份清单，三方向逐件点名

清单格式
--------
  `#` 开头 = 注释（含来源与时间戳，便于事后判新旧）；其余行为 `<md5>  <相对路径>`
  （与 `md5sum` 输出同构，可被任何标准工具再消费）。
  路径一律**相对射程根**，用 `/` 分隔，按 **UTF-8 字节序**（= LC_ALL=C）排序
  ★ 排序必须在**本进程内**完成：`P135-32` 实测跨主机 `ls|sort|comm` 会因两侧 collation
    不同而报出 26 条**纯属排序差异的假分歧** ⇒ 绝不可把归一化交给 shell。

退出码
------
  0 绿（方向1 为空） · 20 红（方向1 非空） · 2 用法/输入错误 · 3 IO 错误

★★ 「从未被计算不得记作 PASS」：清单为空 / 缺失 / 无法解析 ⇒ 一律 **非 0**，
   绝不返回「绿」。空清单会让方向1 平凡为空（vacuous green），这是本工具最需要防的坑。
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys

# ---------------------------------------------------------------- 射程定义（单一来源）
# ★ 不可在别处重复书写这份射程，也不可把**文件数**写死（纪律：不硬编码计数）。
#   射程 = 递归 revolve/ + 递归 framework/ + **递归 dir[0-9]*/** + 根级 dir[0-9]*_* 散件。
#   ★ `P135-42`（Cycle 304）新增「递归 dir[0-9]*/」：此前 dir*/ 的 2816 件在射程外，
#     而它们**本来就在 git 里**（2046 件）⇒ 参照一直在，只是闸门不去看。
RECURSIVE_SCOPE = ("revolve", "framework")
ROOT_LEVEL_GLOB = re.compile(r"^dir[0-9].*_.*$")   # shell 的 dir[0-9]*_*
# ★★★ `P135-42`（Cycle 304）：把 **`dir*/` 目录递归**纳入射程。
#   此前 `dir*/` 的 2816 件**完全在射程外** —— 而实测它们**本来就在 git 里**
#   （`git ls-tree -r HEAD:sgmn-loop`：`dir*/` **2046 件** + 根级 `dir*` 13 件），
#   也就是说**参照一直存在，只是闸门不去看它**。
#   ⇒ 病根不是「缺参照」，是「射程少写了一段」。所以修法是把射程补上，
#     而不是另造一份包内清单（那种清单每次打包都会重生成，除非提交进 git，
#     一旦提交进 git 就又变成「git 就是参照」⇒ 绕回本修法）。
# ★ 为什么用 `[^/]*$` 而不是 `.*`：必须只匹配**一级**成分。若写成 `dir.*`，
#   `dir21/out/x.json` 的 `first` 是 `dir21` 仍能匹配，但 `re.compile` 若写成
#   `^dir[0-9]` 无 `$` 锚定就会把 `dirXYZgarbage` 之类也收进来。
#   ★ 实测（Cycle 304）：`git ls-tree` 的一级项里以 `dir` 开头者**只有** `dir[0-9]…`
#     （147 项 = 134 目录 + 13 根级文件），没有 `dir` 前缀的其他拼法 ⇒ 该 glob 精确。
DIR_SCOPE_GLOB = re.compile(r"^dir[0-9][^/]*$")
# ★ 与 repack.sh 的枚举保持一致的排除项：
#   `-not -path "*__pycache__*"` 与 `-not -path "*.ops/*"`。
#   实测（P135-32）revolve/ 与 framework/ 下**没有** `.ops` 目录 ⇒ 当前两条定义等价；
#   但排除项仍写上，以免日后有人把 `.ops` 放进 revolve/ 时口径悄悄分叉。
EXCLUDE_SUBSTR = ("__pycache__", ".ops/")

# 未覆盖区域（必须在每次 cmp 的结尾**打印出来**，避免「绿 = 全都对」的误读）
UNCOVERED = (
    "evidence/",
    "decisions/",
    ".ops/",
    "根级除 dir[0-9]*_* 之外的散件",
)


def out_path(rel: str) -> bool:
    """射程内的相对路径？（两个调用方共用，保证 gen 与 gitgen 口径一致）"""
    if not rel:
        return False
    if any(s in rel for s in EXCLUDE_SUBSTR):
        return False
    first = rel.split("/", 1)[0]
    if first in RECURSIVE_SCOPE:
        return True
    if DIR_SCOPE_GLOB.match(first):
        return True
    # 根级散件：必须**没有**子目录成分，且命中 dir[0-9]*_*
    return "/" not in rel and bool(ROOT_LEVEL_GLOB.match(rel))


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def norm_key(rel: str):
    """排序键 = 路径的 UTF-8 字节序（等价 LC_ALL=C）。"""
    return rel.encode("utf-8", "surrogateescape")


def emit(rows, out, header):
    """rows: dict rel -> md5。写清单（注释头 + 按字节序排序的记录行）。"""
    lines = ["# " + h for h in header]
    for rel in sorted(rows, key=norm_key):
        lines.append("%s  %s" % (rows[rel], rel))
    text = "\n".join(lines) + "\n"
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return len(rows)
    sys.stdout.write(text)
    return len(rows)


def parse_manifest(path: str):
    """读清单 → dict rel -> md5；同时返回其中的注释行（用于打印来源时间戳）。"""
    rows, comments = {}, []
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                comments.append(line.lstrip("# ").rstrip())
                continue
            # ★ 严格解析：`<32 位 hex>  <路径>`。解析失败**不静默跳过**（那会把缺口藏起来）。
            if len(line) < 35 or line[32:34] != "  ":
                raise ValueError("清单行格式非法（应为 `<md5>  <path>`）: %r" % line[:80])
            digest, rel = line[:32], line[34:]
            if not re.fullmatch(r"[0-9a-f]{32}", digest):
                raise ValueError("md5 非法: %r" % line[:80])
            rows[rel] = digest
    return rows, comments


# ---------------------------------------------------------------- 子命令
def git_blob_sha1(data: bytes) -> str:
    """算 git 的 blob sha1（= sha1(b"blob <len>\\0" + content)）。

    ★ 为什么用 blob sha1 而不是 md5 做「冗余副本」索引：
      方向2 的「是不是副本」必须查**整个归档**，而射程只定义了「什么必须一致」。
      `P135-32` 实测：只用射程内的 md5 反查 ⇒ `revolve/DIR-21/` 那 5 个副本
      （真身就在**射程外**的 `dir21/`）**全部被误报成「疑似新内容」**。
      而 blob sha1 可由**任意主机**从文件字节直接算出（不需要 git 在本地），
      参照侧只需预先导出「sha1 → 路径」的小索引 ⇒ 跨主机分类既精确又便宜。
    """
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def cmd_gitindex(args) -> int:
    """导出「git blob sha1 → 路径」索引（**全子树递归，不受射程限制**）。"""
    repo = os.path.abspath(args.repo)
    spec = "HEAD:%s" % args.subdir.rstrip("/")
    proc = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", spec],
                          capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write("gitindex: git ls-tree 失败: %s\n"
                         % proc.stderr.decode("utf-8", "replace")[:300])
        return 3
    lines = ["# tree_census gitindex（全子树 blob 索引，供方向2 分类）",
             "# subdir: %s" % args.subdir,
             "# 用途: 仅用于判断「多出来的文件是不是归档里已有的副本」，不参与判绿/判红"]
    n = 0
    for rec in proc.stdout.decode("utf-8", "surrogateescape").split("\0"):
        if not rec:
            continue
        # 格式: <mode> SP <type> SP <sha> TAB <path>
        meta, _, path = rec.partition("\t")
        parts = meta.split()
        if len(parts) != 3 or parts[1] != "blob":
            continue
        lines.append("%s  %s" % (parts[2], path))
        n += 1
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    sys.stderr.write("gitindex: %d 条 → %s\n" % (n, args.out))
    return 0


def cmd_gen(args) -> int:
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        sys.stderr.write("gen: 根目录不存在: %s\n" % root)
        return 3
    rows = {}
    for rel_dir, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and d != ".ops"]
        for name in filenames:
            full = os.path.join(rel_dir, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if not out_path(rel):
                continue
            if not os.path.isfile(full):
                continue
            try:
                with open(full, "rb") as fh:
                    rows[rel] = md5_bytes(fh.read())
            except OSError as exc:
                sys.stderr.write("gen: 读失败 %s: %s\n" % (rel, exc))
                return 3
    # 根级 dir[0-9]*_* 由 os.walk 的第一层 filenames 自然覆盖（rel 无 '/'）⇒ out_path 已判。
    n = emit(rows, args.out, [
        "tree_census gen（文件系统清单，被检侧）",
        "root: %s" % root,
        "entries: %d" % len(rows),
        "射程: 递归 revolve/ + 递归 framework/ + 递归 dir[0-9]*/ + 根级 dir[0-9]*_*（排除 __pycache__ / .ops）",
        "排序: UTF-8 字节序",
    ])
    if args.out:
        sys.stderr.write("gen: %d 条 → %s\n" % (n, args.out))
    return 0


def git_paths(repo: str, subdir: str):
    """git HEAD 中的射程内路径（相对 subdir）。★ 必须 `-z`：否则非 ASCII 路径被八进制转义。

    ★★★ `P135-42`（Cycle 304）改写：**射程只由 `out_path()` 决定**。
    旧版在这里**另写一份** `specs = [subdir/<RECURSIVE_SCOPE 的每一项>]`，再用
    `ROOT_LEVEL_GLOB` 单独补根级 —— 即「射程写了两遍」。`P135-32` 已因此吃过一次：
    两处不同步 ⇒ 13 个根级 `dirNN_*` **静默全漏**（588 条而不是 601 条），**且不报错**。
    那时是 `git ls-tree HEAD -- <subdir>` 的形态问题；这次若为了加 `dir*/` 再往 `specs`
    里塞一条 `subdir/dir*`，就又是「两处同时改」的老路 —— 下一次加射程还会漂。
    ⇒ 改法：**一次枚举全子树**，再交给 `out_path()` 过滤。射程=1 个函数，漂移无从发生。

    为什么仍然 `git ls-tree -r HEAD:<subdir>` 而不是 `HEAD -- <subdir>`：
      `HEAD -- <subdir>` + `--name-only` 只回一行 `<subdir>`（目录条目本身），拿不到子项。
      `HEAD:<subdir>` 是 tree-ish 展开，`--name-only` 输出**相对该目录**、不带前缀。
    ★ 代价：枚举量从「射程内约 710 条」升到「全子树 2837 条」，实测无感（<0.1s）。
    """
    prefix = subdir.rstrip("/") + "/"
    proc = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "-z", "--name-only",
         "HEAD:%s" % subdir.rstrip("/")],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("git ls-tree 失败: %s" % proc.stderr.decode("utf-8", "replace")[:300])
    allrel = [p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\0") if p]
    rels = [r for r in allrel if out_path(r)]
    return prefix, sorted(set(rels), key=norm_key)


def cmd_gitgen(args) -> int:
    repo = os.path.abspath(args.repo)
    # ★ 判定「是不是仓库」必须**问 git**，不能看文件系统形状：
    #   本工作区是 **linked worktree**，`.git` 是一个**普通文件**（内容 `gitdir: …`）
    #   ⇒ 用 `os.path.isdir(.git)` 判会把合法仓库判成非仓库（`P135-32` 实测踩到，rc=3）。
    probe = subprocess.run(["git", "-C", repo, "rev-parse", "--git-dir"], capture_output=True)
    if probe.returncode != 0:
        sys.stderr.write("gitgen: 不是 git 仓库: %s\n" % repo)
        return 3
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                              capture_output=True, check=True).stdout.decode().strip()
        prefix, rels = git_paths(repo, args.subdir)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        sys.stderr.write("gitgen: %s\n" % exc)
        return 3
    # ★ md5 取 **HEAD 的 blob 内容**，不取工作树 —— 参照物是「已归档的内容」，
    #   这样工作树脏不脏都不影响参照侧（P135-30 用工作树是可行的，但那是靠 `git status` 为空）。
    rows = {}
    if rels:
        payload = "".join("HEAD:%s%s\n" % (prefix, r) for r in rels).encode("utf-8", "surrogateescape")
        proc = subprocess.run(["git", "-C", repo, "cat-file", "--batch"],
                              input=payload, capture_output=True)
        if proc.returncode != 0:
            sys.stderr.write("gitgen: git cat-file 失败: %s\n"
                             % proc.stderr.decode("utf-8", "replace")[:300])
            return 3
        buf = proc.stdout
        pos = 0
        for rel in rels:
            nl = buf.index(b"\n", pos)
            header = buf[pos:nl].decode("utf-8", "surrogateescape")
            parts = header.split()
            if len(parts) != 3 or parts[1] != "blob":
                raise SystemExit("gitgen: 非 blob 或缺失: %s (%s)" % (rel, header))
            size = int(parts[2])
            body = buf[nl + 1: nl + 1 + size]
            rows[rel] = md5_bytes(body)
            pos = nl + 1 + size + 1
    n = emit(rows, args.out, [
        "tree_census gitgen（git HEAD 清单，参照侧）",
        "repo: %s  subdir: %s" % (repo, args.subdir),
        "HEAD: %s" % head,
        "entries: %d" % len(rows),
        "射程: 递归 revolve/ + 递归 framework/ + 递归 dir[0-9]*/ + 根级 dir[0-9]*_*（排除 __pycache__ / .ops）",
        "md5 来源: git HEAD 的 blob 内容（不读工作树）",
        "排序: UTF-8 字节序",
    ])
    if args.out:
        sys.stderr.write("gitgen: %d 条 @ HEAD %s → %s\n" % (n, head[:8], args.out))
    return 0


def cmd_cmp(args) -> int:
    try:
        ref, ref_c = parse_manifest(args.ref)
        cur, cur_c = parse_manifest(args.cur)
    except (OSError, ValueError) as exc:
        sys.stderr.write("cmp: 读清单失败: %s\n" % exc)
        return 3

    tag = ("  [%s]" % args.stamp) if args.stamp else ""
    print("=" * 78)
    print("tree_census cmp%s" % tag)
    print("  参照(ref) = %s  ⇒ %d 条" % (args.ref, len(ref)))
    print("  被检(cur) = %s  ⇒ %d 条" % (args.cur, len(cur)))
    for c in ref_c:
        if c.startswith(("HEAD:", "root:", "repo:")):
            print("     ref %s" % c)
    for c in cur_c:
        if c.startswith(("root:",)):
            print("     cur %s" % c)

    # ★★ vacuous 防护：空清单会让方向1 平凡为空 ⇒ 必须显式判失败，绝不给绿。
    if not ref:
        print("  ✗ 参照清单为空 ⇒ **拒绝判定**（空清单会让方向1 平凡为空 = 假绿）")
        print("=" * 78)
        return 2
    if not cur:
        print("  ✗ 被检清单为空 ⇒ **拒绝判定**（同上；且实际意味着被检树是空的/路径错）")
        print("=" * 78)
        return 2

    ref_paths, cur_paths = set(ref), set(cur)
    d1 = sorted(ref_paths - cur_paths, key=norm_key)      # 归档缺口（危险）
    d2 = sorted(cur_paths - ref_paths, key=norm_key)      # 未提交 / 冗余副本
    d3 = sorted((p for p in (ref_paths & cur_paths) if ref[p] != cur[p]), key=norm_key)

    # ---- 方向2 分类：按**内容**判，不按路径
    # 优先用 git blob sha1 索引（跨主机可算、且能查到**整个归档**，包括射程外的 dir21/）；
    # 无索引时退回射程内 md5 反查（能力较弱，必须如实打印用的是哪一种，不得静默降级）。
    md5_index = {}
    for p, m in ref.items():
        md5_index.setdefault(m, []).append(p)
    blob_index = None
    if args.index:
        try:
            blob_index = {}
            with open(args.index, "r", encoding="utf-8", errors="surrogateescape") as fh:
                for raw in fh:
                    line = raw.rstrip("\n")
                    if not line.strip() or line.startswith("#"):
                        continue
                    if len(line) < 43 or line[40:42] != "  ":
                        raise ValueError("索引行格式非法: %r" % line[:80])
                    blob_index.setdefault(line[:40], []).append(line[42:])
        except (OSError, ValueError) as exc:
            sys.stderr.write("cmp: 读索引失败: %s\n" % exc)
            return 3
    dupes, news = [], []
    for p in d2:
        same = []
        if blob_index is not None and args.cur_root:
            full = os.path.join(args.cur_root, p.replace("/", os.sep))
            try:
                with open(full, "rb") as fh:
                    sha = git_blob_sha1(fh.read())
                same = blob_index.get(sha, [])
                method = "blob-sha1"
            except OSError:
                same, method = [], "blob-sha1(读失败)"
        else:
            same = [q for q in md5_index.get(cur[p], []) if q != p]
            method = "md5(仅射程内)"
        (dupes if same else news).append((p, same, method))

    print("  --- 方向1 · ref 有 / cur 无（归档缺口，★ 危险方向）: %d 件 ---" % len(d1))
    for p in d1:
        print("    ✗ MISSING  %s  (ref md5=%s)" % (p, ref[p]))
    print("  --- 方向2 · cur 有 / ref 无（未提交；按**内容**分类，不按路径）: %d 件 ---" % len(d2))
    _method = "blob-sha1（整个归档）" if (blob_index is not None and args.cur_root) else "md5（仅射程内）"
    print("      分类依据: %s" % _method)
    for p, same, _m in dupes:
        print("    = 冗余副本 %s  (md5=%s，内容等同归档已有的 %s ⇒ 零信息增量)"
              % (p, cur[p][:8], ", ".join(same)))
    for p, _s, _m in news:
        print("    ? 疑似新内容 %s  (md5=%s，归档内**找不到**同内容文件) ⇒ 需人判定是否应入归档"
              % (p, cur[p][:8]))
    print("  --- 方向3 · 同名异内容（静默分叉）: %d 件 ---" % len(d3))
    for p in d3:
        print("    ≠ 分叉 %s  ref=%s cur=%s" % (p, ref[p][:8], cur[p][:8]))

    print("  未覆盖（★ 可能仍有同类分叉，**不得**据此宣布「两边已全面一致」）：%s"
          % "、".join(UNCOVERED))
    print("=" * 78)

    if d1:
        print("判决：**红** —— 方向1 有 %d 件归档缺口（打包器只读 cur ⇒ 包里会整版缺这些）" % len(d1))
        return 20
    # 方向2/3 只报告不阻断：方向2 可能是已知冗余副本，方向3 涉及「谁是权威」的判定，
    # 二者都**不应**由打包流程擅自处置（见 P135-33）。
    print("判决：**绿** —— 方向1 = 0（cur ⊇ ref）。方向2=%d（其中冗余副本 %d、疑似新内容 %d）、"
          "方向3=%d 仅报告、不阻断。" % (len(d2), len(dupes), len(news), len(d3)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="trainer 树 ⟷ git 归档 双向差普查")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="从文件系统生成清单（被检侧）")
    g.add_argument("--root", required=True)
    g.add_argument("--out")
    g.set_defaults(func=cmd_gen)

    gg = sub.add_parser("gitgen", help="从 git HEAD 生成清单（参照侧）")
    gg.add_argument("--repo", required=True)
    gg.add_argument("--subdir", required=True)
    gg.add_argument("--out")
    gg.set_defaults(func=cmd_gitgen)

    c = sub.add_parser("cmp", help="比对两份清单")
    c.add_argument("--ref", required=True)
    c.add_argument("--cur", required=True)
    c.add_argument("--stamp", default="")
    c.add_argument("--index", default="",
                   help="gitindex 产出的 blob sha1 索引（用于方向2 分类，须配 --cur-root）")
    c.add_argument("--cur-root", default="",
                   help="被检树的根目录（用于对方向2 的文件算 blob sha1）")
    c.set_defaults(func=cmd_cmp)

    gi = sub.add_parser("gitindex", help="导出 git blob sha1 索引（全子树）")
    gi.add_argument("--repo", required=True)
    gi.add_argument("--subdir", required=True)
    gi.add_argument("--out", required=True)
    gi.set_defaults(func=cmd_gitindex)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())