#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""git_divergence.py — git 离岸分支 vs trainer 树的镜像分歧普查（P135-57 · Cycle 329）

## 为什么需要这个脚本

用户 2026-11-22 指令：「每个实验单独在 git 的 `experiment/xxxx` 分支下跟踪」。
git 分支是**卷丢失后唯一的离岸存档**。于是「trainer 上有、git 里没有」这件事
等于「那件东西没有离岸副本」—— 但此前**没有任何一处检查它**：

  · `git status` 永远干净 —— 因为本地镜像里根本没有那些文件（不是被忽略，是没镜像下来）；
  · `tree_gate.sh` 比的是「源树 ↔ 交付包」，**两边都在 trainer 上** ⇒ 对它不可见；
  · `audit_consistency.py` 查的是台账内部一致性，不涉及 git。

⇒ 这类缺口对**所有既有闸门都不可见**。本脚本就是给它的岗。

## 口径（两侧必须用同一组排除）

按**性质**排除，不按「顺手」排除：

  · `.ops/archive/` —— 73 件 / 3.7 G 的历史包快照，任务边界明令不入 git；
  · `.ops/state/{git-blob-index,git-tree-manifest,tree-manifest}.txt` —— 派生参照快照，
    由 `tree_gate.sh --ship-only` / `tree_census.py` 重建；
  · `__pycache__/`、`*.pyc` —— 字节码缓存。

★★ **两侧必须同一组**：只在一侧排除会自己造出假分歧。首轮实测就踩了 ——
trainer 侧排除了 `*.zip`、git 侧没排 ⇒ 凭空多出 6 件「只在 git」（那 6 件其实是
被 git 跟踪的 `DIR-1x_artifacts.zip` / `SGMN_LOOP_full.zip`，两侧都存在）。

★★ **`.ops/state/build-log.tsv` 故意在口径内**：它是**追加式打包台账**（时刻 / 包 md5 /
体积 / 记录数 / MANIFEST md5 / SOURCE_DATE_EPOCH），**不可重建**。把整个
`.ops/state/` 一刀切排除会正好把这类"唯一且小"的缺口藏起来 —— 而藏起来
正是本任务要消灭的东西。

## 分类（对 trainer 独有件）

  DUP       内容与某个**已跟踪**文件逐字节相同 ⇒ 内容已有离岸副本（每次重算，不靠人工记账）
  SUBSET    内容已被某个已跟踪文件**完全包含**（不新增任何一行）⇒ 零新信息
  PRIVACY   含 `.pi/` 私人内容，不得进公开仓库
  RESIDUAL  既非 DUP 也未登记 ⇒ **真缺口**
  DRIFT     台账声称 DUP，但内容已与登记的权威件不同 ⇒ 台账过期或内容漂移
  STALE     台账登记了，但该路径已不再是 trainer 独有 ⇒ 台账该收缩了

## 为什么用「逐条台账」而不是 `.gitignore`

`.gitignore` 是**模式**匹配：一条 `out/` 会把**将来**任何落进 `out/` 的新文件
静默吸收，而没有人对它做过决定。台账是**路径精确**的：每多一件，就必须多一行、
就必须有人写下理由。缺口的可见性正是本任务的目的，所以选台账。

## 退出码

  0 = 无 RESIDUAL / DRIFT / STALE，且「只在 git」为空
  1 = 有（明细见输出）
  2 = 环境或参数错

## 用法

  .ops/scripts/git_divergence.py                 # 普查（本地跑，需 git + ssh trainer）
  .ops/scripts/git_divergence.py --json          # 机器可读
  .ops/scripts/git_divergence.py --update-ledger  # 重算台账（保留非 DUP 的手写理由）
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

# ── 口径：两侧同一组（改动这里 = 改动判据，必须在卡片里说明）────────────────
EXCLUDE_DIR_PREFIXES = (
    ".ops/archive/",  # 3.7 G / 73 件历史包快照，任务边界明令不入 git
)
EXCLUDE_EXACT = (
    # 派生参照快照：tree_gate.sh --ship-only / tree_census.py 可重建
    ".ops/state/git-blob-index.txt",
    ".ops/state/git-tree-manifest.txt",
    ".ops/state/tree-manifest.txt",
)

LEDGER_HEADER = """\
# .ops/GIT-MIRROR-EXEMPT.tsv —— git 离岸镜像的逐条豁免台账（P135-57）
#
# 列：路径 <TAB> 类别 <TAB> 依据
#   类别 DUP      内容与「依据」列那个已跟踪文件逐字节相同 ⇒ 内容已有离岸副本
#        SUBSET   内容已被「依据」列那个已跟踪文件完全包含（不新增任何一行）
#        PRIVACY  依据列写不得入公开仓库的理由
#
# 本文件由 .ops/scripts/git_divergence.py 逐条校验：
#   · 台账里的 DUP 每条都会**重算 md5** 与登记的权威件比对（不一致 ⇒ DRIFT）；
#   · 台账里登记过、但已不再是 trainer 独有的路径 ⇒ STALE（台账该收缩）；
#   · trainer 独有、却既不是 DUP 也没登记 ⇒ RESIDUAL（真缺口，退出码 1）。
#
# ★ DUP 行由 `--update-ledger` 机械维护（会保留本文件里 SUBSET / PRIVACY 的手写理由）。
# ★★ 新增一件 trainer 独有文件时，必须**同时**改这里 —— 否则普查报 RESIDUAL。
#    这是刻意的：缺口必须有人做决定，不能靠模式匹配静默吸收。
"""


# ── 基础工具 ────────────────────────────────────────────────────────────────
def in_scope(rel: str) -> bool:
    """该相对路径是否属于普查口径（两侧共用这一个判定）。"""
    if "/__pycache__/" in "/" + rel or rel.endswith(".pyc"):
        return False
    if any(rel.startswith(p) for p in EXCLUDE_DIR_PREFIXES):
        return False
    if rel in EXCLUDE_EXACT:
        return False
    return True


def md5_path(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, *, input_bytes=None, check=True):
    return subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


# ── 两侧清单 ────────────────────────────────────────────────────────────────
def git_tracked(repo: Path, mirror: str) -> list[str]:
    """git 已跟踪的、位于镜像目录内的文件（相对镜像根的路径）。

    ★ 必须用 `-z`：`git ls-files` 默认会把非 ASCII 路径转义成带引号的八进制串，
      于是 `framework/SGMN_v2.4_架构设计.md` 两侧永远不相等 ⇒ 全部中文名文件
      会被算成「双向分歧」。首轮实测正是这样多算了 3 件。
    """
    out = run(["git", "-C", str(repo), "ls-files", "-z"]).stdout
    paths = [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]
    pre = mirror + "/"
    return [p[len(pre) :] for p in paths if p.startswith(pre) and in_scope(p[len(pre) :])]


TRAINER_LIST = r"""
set -u
cd {root}
find . -type f \
  -not -path './__pycache__/*' -not -path '*/__pycache__/*' \
  -not -name '*.pyc' \
  -not -path './.ops/archive/*' \
  -not -path './.ops/state/git-blob-index.txt' \
  -not -path './.ops/state/git-tree-manifest.txt' \
  -not -path './.ops/state/tree-manifest.txt' \
  -printf '%s\t%p\n' \
  | LC_ALL=C sort -t"$(printf '\t')" -k2
"""


def trainer_files(helper: Path, root: str) -> dict[str, int]:
    """trainer 侧清单 → {相对路径: 字节数}。"""
    res = run(["bash", str(helper), "bash -s"], input_bytes=TRAINER_LIST.format(root=root).encode())
    out: dict[str, int] = {}
    for line in res.stdout.decode("utf-8", "surrogateescape").splitlines():
        if "\t" not in line:
            continue
        size, p = line.split("\t", 1)
        if p.startswith("./"):
            p = p[2:]
        if in_scope(p):
            out[p] = int(size)
    return out


def trainer_md5(helper: Path, root: str, paths: list[str]) -> dict[str, str]:
    """只对需要的那几件算 md5。

    ★ 路径必须 **base64 内联进脚本**，不能走 stdin：`bash -s` 是用 stdin 读脚本的，
      再从 stdin 读数据会两件事抢同一个 fd（实测：数据被当成脚本尾行，直接语法错）。
      这与 ENV-NOTES 里「heredoc 传脚本时不能再从 stdin 读数据」是同一条。
    """
    if not paths:
        return {}
    payload = b"\0".join(p.encode("utf-8", "surrogateescape") for p in paths) + b"\0"
    b64 = base64.b64encode(payload).decode("ascii")
    script = (
        "set -u\ncd %s\nprintf '%%s' '%s' | base64 -d | xargs -0 md5sum\n" % (root, b64)
    )
    res = run(["bash", str(helper), "bash -s"], input_bytes=script.encode())
    out: dict[str, str] = {}
    for line in res.stdout.decode("utf-8", "surrogateescape").splitlines():
        if "  " not in line:
            continue
        h, p = line.split("  ", 1)
        if p.startswith("./"):
            p = p[2:]
        out[p] = h
    return out


def read_ledger(path: Path) -> dict[str, tuple[str, str]]:
    rows: dict[str, tuple[str, str]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        rows[parts[0]] = (parts[1], "\t".join(parts[2:]))
    return rows


def write_ledger(path: Path, rows: dict[str, tuple[str, str]]) -> None:
    body = "".join(
        "%s\t%s\t%s\n" % (p, rows[p][0], rows[p][1]) for p in sorted(rows, key=lambda s: s.encode("utf-8", "surrogateescape"))
    )
    path.write_text(LEDGER_HEADER + body, encoding="utf-8")


# ── 主流程 ──────────────────────────────────────────────────────────────────
def main() -> int:
    here = Path(__file__).resolve()
    mirror_dir = here.parent.parent.parent
    ap = argparse.ArgumentParser(description="git 离岸镜像分歧普查（P135-57）")
    ap.add_argument("--repo", default=str(mirror_dir.parent), help="git 仓库根（默认镜像的上一级）")
    ap.add_argument("--mirror", default=mirror_dir.name, help="镜像目录名（仓库内）")
    ap.add_argument("--trainer-root", default="/home/ec2-user/sgmn-loop")
    ap.add_argument("--helper", default=str(mirror_dir / ".ops/scripts/run_on_trainer_stdin.sh"))
    ap.add_argument("--ledger", default=str(mirror_dir / ".ops/GIT-MIRROR-EXEMPT.tsv"))
    ap.add_argument("--update-ledger", action="store_true", help="重算台账（保留非 DUP 的手写理由）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    ledger_path = Path(args.ledger)
    helper = Path(args.helper)
    for need, what in ((repo / ".git", "git 仓库"), (helper, "trainer 助手脚本")):
        if not need.exists():
            print("★★ 环境不符：找不到 %s（%s）" % (what, need), file=sys.stderr)
            return 2

    git_list = git_tracked(repo, args.mirror)
    if not git_list:
        print("★★ git 侧清单为空 ⇒ 口径或 --mirror 写错了（拒绝出具 0 分歧这种假绿）", file=sys.stderr)
        return 2
    tr = trainer_files(helper, args.trainer_root)
    if len(tr) < 100:
        print("★★ trainer 侧只有 %d 件 ⇒ 连接失败或口径写错（拒绝出具假绿）" % len(tr), file=sys.stderr)
        return 2

    gset, tset = set(git_list), set(tr)
    only_git = sorted(gset - tset)
    only_tr = sorted(tset - gset)

    # 已跟踪文件的「大小 → 路径」索引（先按体积筛，再算 md5，省掉全树哈希）
    by_size: dict[int, list[str]] = {}
    for p in sorted(gset):
        size = tr.get(p)
        if size is None:
            f = mirror_dir / p
            size = f.stat().st_size if f.is_file() else None
        if size is not None:
            by_size.setdefault(size, []).append(p)

    local_md5_cache: dict[str, str] = {}

    def local_md5(rel: str) -> str | None:
        if rel not in local_md5_cache:
            f = mirror_dir / rel
            local_md5_cache[rel] = md5_path(f) if f.is_file() else ""
        return local_md5_cache[rel] or None

    # trainer 侧只对「trainer 独有」的件算 md5
    tr_md5 = trainer_md5(helper, args.trainer_root, only_tr)

    def find_canonical(rel: str) -> str | None:
        """在已跟踪文件里找内容逐字节相同者（按体积预筛）。"""
        size = tr[rel]
        for cand in by_size.get(size, []):
            if local_md5(cand) == tr_md5.get(rel):
                return cand
        return None

    ledger = read_ledger(ledger_path)

    cls: dict[str, list[tuple[str, str]]] = {k: [] for k in ("DUP", "SUBSET", "PRIVACY", "RESIDUAL", "DRIFT")}
    for rel in only_tr:
        canon = find_canonical(rel)
        row = ledger.get(rel)
        if canon is not None:
            cls["DUP"].append((rel, canon))
            continue
        if row is None:
            cls["RESIDUAL"].append((rel, "(未登记且非重复)"))
            continue
        kind, detail = row
        if kind == "DUP":
            # 台账声称与 detail 相同，但上面没找到同内容件 ⇒ 漂移
            want = local_md5(detail) if detail else None
            cls["DRIFT"].append((rel, "台账说与 %s 相同，实算 %s ≠ %s" % (detail or "?", tr_md5.get(rel, "?")[:12], (want or "缺")[:12])))
        elif kind == "SUBSET":
            # detail 格式：<权威件路径> <本件冻结 md5> <说明…>
            # ★ md5 取「前 32 个十六进制字符」而不是 split() 的第 2 个词 ——
            #   实测踩过：写成 `<md5>（说明` 时（无空格）两者粘连成一个词，
            #   比较恒不相等 ⇒ 3 条全部假红。判据不能依赖书写时有没有敲空格。
            parts = detail.split()
            canon = parts[0] if parts else ""
            frozen = ""
            for tok in parts[1:]:
                head = tok[:32]
                if len(head) == 32 and all(c in "0123456789abcdef" for c in head):
                    frozen = head
                    break
            cur = tr_md5.get(rel, "")
            if frozen and cur != frozen:
                cls["DRIFT"].append(
                    (
                        rel,
                        "冻结值 %s ≠ 实测 %s（要么该件内容变了、要么台账那一行被改过；"
                        "两种情形下那条包含性证明都不再成立）" % (frozen[:12], cur[:12]),
                    )
                )
            elif not frozen:
                cls["DRIFT"].append((rel, "台账 detail 里找不到能解析的 32 位 md5"))
            elif not (mirror_dir / canon).is_file():
                cls["DRIFT"].append((rel, "权威件 %s 不存在" % canon))
            else:
                cls[kind].append((rel, detail))
        elif kind == "PRIVACY":
            cls[kind].append((rel, detail))
        else:
            cls["RESIDUAL"].append((rel, "台账类别未知：%s" % kind))

    stale = sorted(set(ledger) - tset)

    if args.update_ledger:
        # ★★★ 重建时必须**保住已有非 DUP 行的手写理由**，即使它此刻被判 DRIFT。
        #   实测踩过：首版只保住 cls["SUBSET"]/cls["PRIVACY"] ⇒ 3 条 SUBSET 因
        #   md5 解析 bug 判成 DRIFT ⇒ **被静默删除**。维护工具在瞬时分类不稳时
        #   **抹掉人工理由**，比不做这个工具更坏。
        new_rows: dict[str, tuple[str, str]] = {}
        for rel, canon in cls["DUP"]:
            old = ledger.get(rel)
            new_rows[rel] = old if old and old[0] != "DUP" else ("DUP", canon)
        for rel, (kind, detail) in ledger.items():
            if kind == "DUP" or rel in new_rows:
                continue
            if rel in tset:  # 仍是 trainer 独有的路径 ⇒ 一律保留（含 DRIFT）
                new_rows[rel] = (kind, detail)
        write_ledger(ledger_path, new_rows)
        if not args.quiet:
            print("  ✓ 台账已重写：%s（%d 行）" % (ledger_path, len(new_rows)))
        ledger = new_rows
        stale = sorted(set(ledger) - tset)

    ok = not (cls["RESIDUAL"] or cls["DRIFT"] or stale or only_git)

    if args.json:
        print(
            json.dumps(
                {
                    "git_side": len(gset),
                    "trainer_side": len(tset),
                    "only_git": only_git,
                    "only_trainer": len(only_tr),
                    "dup": len(cls["DUP"]),
                    "subset": len(cls["SUBSET"]),
                    "privacy": len(cls["PRIVACY"]),
                    "residual": [p for p, _ in cls["RESIDUAL"]],
                    "drift": [p for p, _ in cls["DRIFT"]],
                    "stale": stale,
                    "ok": ok,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if ok else 1

    if not args.quiet:
        print("═══ git 离岸镜像分歧普查（P135-57）═══")
        print("  口径：排除 .ops/archive/（3.7 G，任务边界）· .ops/state 三份派生参照快照 · __pycache__/*.pyc")
        print("  git 侧 = %d 件    trainer 侧 = %d 件" % (len(gset), len(tset)))
        print("  ── 只在 git（trainer 缺失）── %d 件" % len(only_git))
        for p in only_git[:20]:
            print("      %s" % p)
        if len(only_git) > 20:
            print("      … 共 %d 件" % len(only_git))
        print("  ── 只在 trainer ── %d 件，分类：" % len(only_tr))
        for k, desc in (
            ("DUP", "内容与某已跟踪文件逐字节相同（已有离岸副本）"),
            ("SUBSET", "内容已被某已跟踪文件完全包含"),
            ("PRIVACY", "含 .pi 私人内容，不得入公开仓库"),
        ):
            print("      %-8s %3d  %s" % (k, len(cls[k]), desc))
        for k, desc in (
            ("RESIDUAL", "既非重复也未登记 ⇒ 真缺口"),
            ("DRIFT", "台账与内容不一致 ⇒ 台账过期"),
        ):
            mark = "★" if cls[k] else " "
            print("      %s%-7s %3d  %s" % (mark, k, len(cls[k]), desc))
            for p, why in cls[k][:25]:
                print("          %s  ［%s］" % (p, why))
            if len(cls[k]) > 25:
                print("          … 共 %d 件" % len(cls[k]))
        print("       STALE    %3d  台账登记但已不再独有（台账该收缩）" % len(stale))
        for p in stale[:10]:
            print("          %s" % p)

    if ok:
        print("  ✓ 结论：git 分支对 trainer 树**内容完备** —— 每件 trainer 独有文件的内容都有离岸副本或书面豁免")
        return 0
    print("  ★★ 结论：**不通过** —— 存在没有离岸副本的内容（见上面 RESIDUAL / DRIFT / STALE / 只在 git）")
    return 1


if __name__ == "__main__":
    sys.exit(main())