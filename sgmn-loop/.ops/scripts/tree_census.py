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
  4 **射程判定表未覆盖**（`.ops/` 出现 `OPS_SUBDOMAIN_SCOPE` 未列的子域，或 `evidence/` /
    `decisions/` 出现 `LEDGER_SCOPE` 未列的件）⇒ 拒绝生成清单
    （★ 新增于 `P135-74`：不得默默当作「不比」—— 那正是「未提及 = 隐形」的病根）
  21 **台账严格相等失败**（仅 `cmp --ledger-strict`；见 `LEDGER_SCOPE`）
    ★ 新增于 `P135-75`。**与 20 是两条独立闸门**：20 查「ref 有 cur 无」，21 查
    「同名是否逐字节相等」。之所以必须分开：方向3（同名异内容）按 `P135-33` 是
    **只报告不阻断**，而台账的权威**不含糊**（本机编辑后 push，trainer 是镜像）⇒
    台账分叉若不做成阻断，就只是又一个「打印项」。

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

# ★★★ `P135-74`（Cycle 323）：**`.ops/` 不再整目录排除**，改为**逐子域白名单**。
#
#   旧口径：`EXCLUDE_SUBSTR = ("__pycache__", ".ops/")` —— 任何含 `.ops/` 的路径一律出射程。
#   病根（一句话）：**`.ops/scripts/` 里装的正是全部守卫脚本本身**。若 trainer 上那份
#   `audit_consistency.py` 与 git 里的不同，则：
#       · `tree_gate` 仍报「方向1 = 0 · 绿」      （它不去看 `.ops/`）
#       · 审计照旧按 **trainer 那份** 跑、照旧打印「★ 全部通过」
#   ⇒ 两者都"看起来正常"，而**所有「审计全过」的结论都带着一个未言明的前提**：
#     「trainer 上的守卫脚本 == git 里的守卫脚本」。本 loop 过去几十轮的结论都建立在它上面。
#
#   ★ 病根不是「缺参照」：`.ops/` 在 git 里**有 64 件**（52 脚本 + 12 根级）⇒ 参照一直在，
#     只是闸门不去看它。**与 `P135-42`（`dir*/` 2816 件在射程外）同一个病**：射程少写一段。
#
#   判据（不是我的心意，是这条）：**代码与文档必须两边一致；在 trainer 上产生的数据
#   允许两边不同。** 下面每一项都是它的实例，且各自写明理由。
#
#   ★ 为什么不「默认纳入」而要白名单：`.ops/archive/` 有 73 个 zip 共 3.7 GB。默认纳入会
#     让**每次**闸门都对 3.7 GB 做全量 md5；而它是二进制、按「一切皆留档」只增不减、两边
#     本就不该相同 ⇒ 闸门会从"慢"变成"被关掉"。同 `⑬a` 排除 `cp` 的理由（`P135-73`）。
EXCLUDE_SUBSTR = ("__pycache__",)
# 非根级出现的 `.ops/` 仍排除（`P135-32` 的顾虑：revolve/ 或 framework/ 下若有人放一个
# `.ops/`，那是局部私有物，不是本闸门的对象）。★ 用 `/.ops/` 而不是 `.ops/`，
# 正是为了把**根级** `.ops/` 与**嵌套** `.ops/` 区分开 —— 这是本次修法的关键一步。
NESTED_OPS_EXCLUDE = "/.ops/"

# `.ops/` 逐子域判定：(子域, 是否纳入比较, 理由)。★ 顺序即打印顺序。
# ★★ 未列出的子域**不纳入**，但 `cmd_gen` 会**硬失败点名**（走树时实测到的子域必须全在表内）
#    —— 否则「新建了一个子域」就会像旧口径那样**静默地不可见**，而那正是本卡的病根。
OPS_SUBDOMAIN_SCOPE = (
    ("scripts", True,
     "★ 守卫脚本本身（audit/check/gate/manifest/blind_copy/...）：它们都按 trainer 那份跑 "
     "⇒ 与 git 分歧即「审计全过」失去意义。本卡的主对象。"),
    ("state", False,
     "每轮重算的产物（build-log.tsv / tree-manifest.txt / git-tree-manifest.txt）；"
     "清单文件若纳入会**自我引用**，且每轮必变 ⇒ 纳入即噪音源。"),
    ("archive", False,
     "73 个 zip 共 3.7 GB、二进制、按「一切皆留档」只增不减 ⇒ 全量 md5 不可接受，"
     "两边本就不该相同。"),
    ("scratch", False,
     "临时草稿区，不进归档；纳入只会产生方向 2 噪音。"),
)
# 根级 `.ops/*`：按**扩展名**分判（同一条判据的另两个实例）。
OPS_ROOT_SCOPE = (
    (".md", True,
     "文档（ENV-NOTES.md / COMPLIANCE-BASELINE.md）：本地编辑、push 到 trainer，"
     "两边必须逐字节相同。"),
    (".json", False,
     "formal_incremental*.json = **正式轮次的运行参数**，由 trainer 上的正式轮写产生；"
     "已入 git 的只是其中一部分 ⇒ 两边天然可不同（与 `.ops/state/` 同类）。"),
)

# ★★★ `P135-75`（Cycle 324）：**台账域纳入射程，且逐件严格相等**。
#
#   病根：`evidence/table.md` 是**全部证据行**的唯一正本、`decisions/DECISIONS.md` 是
#   **全部决定**的唯一正本 —— 它们正是本 loop 的**唯一可带走产物**（用户规则：一次性
#   沙箱实验，只产出证据）。而此前二者都在 `UNCOVERED` 里：**闸门看不见它们**，
#   所有「台账已更新」的结论都带一个未言明的前提。
#
#   ★ 与 `P135-74` 的 `.ops/` **同一条判据**（代码与文档必须两边一致；在 trainer 上
#     产生的数据允许两边不同）：台账是**在本机编辑、再 push 到 trainer** 的 append-only
#     文档，不是 trainer 产生的数据 ⇒ 两边必须逐字节相同。
#     已核实**没有任何脚本在 trainer 上写这两个目录**（唯一会改 `evidence/table.md` 的
#     `_p135_44_test.sh` 是已排除出包的一次性破坏性脚手架）。
#
#   ★★ 为什么按**精确路径逐件**列，而不像 `.ops/` 那样按子域：`evidence/` 与 `decisions/`
#     是**平的台账目录**，不是会生长的容器；粒度就该是件。
#     ★ 但**不共用** `OPS_SUBDOMAIN_SCOPE` 那张表 —— `P135-59` 记过「顺手扩展射程」的教训，
#     且二者粒度不同（一个是子域名，一个是完整相对路径）。
#
#   ★★★ 为什么另立**独立**闸门（`cmp --ledger-strict`，rc=21）而不把方向3 改成阻断：
#     `P135-33` 定「方向2/3 只报告不阻断」的理由是它们是**「谁是权威」的判断**（一方可能
#     是合法未提交新内容、另一方是正式轮写出的新数据）⇒ 打包流程不应擅自处置。
#     **但对台账这个理由不成立**：台账的权威不含糊（本机/git 是权威，trainer 是镜像）
#     ⇒ 两边不同**一定是缺陷**。故：方向2/3 语义**一字不动**，另加一条只作用于台账域的
#     相等检查。★ 否则「改动台账」永远落进方向3、永远只打印 ⇒ 又一个「打印项」。
LEDGER_SCOPE = (
    "evidence/table.md",
    "evidence/ledger.md",
    "decisions/DECISIONS.md",
)
# 台账域（用于**反向覆盖断言**：实测到的件必须全在 `LEDGER_SCOPE` 内）。
LEDGER_DIRS = ("evidence", "decisions")
# `--ledger-strict` 的退出码：任一「比」的件不符即此值。
RC_LEDGER_STRICT = 21

# ★★★ `P135-76`（Cycle 325）：**根级文档域纳入射程，逐件判定**。
#
#   病根：`P135-75` 让 `evidence/`·`decisions/` 进了闸门，但 `tree_gate` 结尾仍打印
#   「未覆盖：… 根级账簿/文档散件」。而根级那 10 件里：
#     · `CARD-CHECKLIST.md` / `DIRECTION-REGISTER.md` / `LOOP-MECHANISM.md` /
#       `LOOP_REPORT_DIR04-DIR17.md` / `LOOP-STATE.md` / `SUMMARY.md` ——
#       **`audit_consistency.py` 在 trainer 上直接读它们** ⇒ 若 trainer 那份不同，
#       「audit 全绿」判在**另一份文本**上。这是本卡最硬的理由（具体行号见卡片 §1.6）。
#     · `COVERAGE-v24.md` —— `loop.md` 的 `## When to stop` 的**操作化载体**：
#       「§7.1 五条全 已验证 且 §7.2 七行全 已足够」**就判在这份文件里** ⇒
#       它若分叉，「终止条件是否成立」这个结论本身带一个未言明的前提。
#     · `revisions.md` / `REPORT.md` —— 权威在归档侧的登记/报告。
#
#   ★★ 与 `P135-75` 的台账域**分表**，不合并：台账是「平的台账目录 + 唯一可带走产物」，
#     其 `EXTRA`/`UNLISTED` 靠 `LEDGER_DIRS` 这个**容器**来算；根级没有这样的容器
#     （容器就是根，根里几百个非文档件）⇒ 混进同一张表会让那两类判定无处安放。
#     且理由也不同（一个是「唯一产物」，一个是「别的检查读它 / 它是结论的载体」）。
#     `P135-59` 记过「顺手扩展射程」的教训。
#
#   ★★★ `MANIFEST.md` **显式列出并判 False** —— 比「不提及」强：每次打包都重生成
#     （`repack.sh:310` / `rebuild_full.sh:343`）⇒ 两边必不同，纳入即**噪音**；
#     「两次生成应逐字节一致」是 `P135-69` 的独立议题，不在本闸门。
ROOT_DOC_SCOPE = (
    ("CARD-CHECKLIST.md", True,
     "`audit_consistency.py:426` 直接读（⑧ 开卡清单格式）⇒ 不同则⑧的绿判在另一份文本上"),
    ("COVERAGE-v24.md", True,
     "`loop.md` 终止判据的操作化载体（§7.1 五条 + §7.2 七行就判在这份文件里）"),
    ("DIRECTION-REGISTER.md", True,
     "`audit_consistency.py:248/:274/:402` 读（④c/④d 的 SUCCEEDED/DENOM 登记处）"),
    ("LOOP-MECHANISM.md", True,
     "`audit_consistency.py:103` LIVE / `:143` 逐字比对活文档"),
    ("LOOP_REPORT_DIR04-DIR17.md", True,
     "`audit_consistency.py:104` FROZEN / `:143` 冻结报告"),
    ("LOOP-STATE.md", True,
     "`audit_consistency.py:248` 读"),
    ("REPORT.md", True,
     "权威在归档侧的报告（结论载体）"),
    ("revisions.md", True,
     "权威在归档侧的修订登记（每版都留档）"),
    ("SUMMARY.md", True,
     "`audit_consistency.py:205/:224/:227` 从它读 SUCCEEDED ⇒ 不同则那个数不是归档的数"),
    ("TERMINATION-SETTLEMENT.md", True,
     "★ `Cycle 418`：终止结算（`loop.md` `## When to stop` 的第 ② 项交付物）—— "
     "**结论载体**：哪些结论可带走 / 哪些不可外推 / 哪些开放项故意留开放。"
     "它不在 `audit_consistency.py` 的直读清单里，但它是**终止判据的人类可读版本** ⇒ 必须逐字节一致"),
    ("MANIFEST.md", False,
     "每次打包重生成（repack.sh:310 / rebuild_full.sh:343）⇒ 两边必不同，纳入即噪音；"
     "两次生成一致性由 `P135-69` 单独立卡"),
)
ROOT_DOC_INDEX = {n: inc for n, inc, _w in ROOT_DOC_SCOPE}

# 严格相等域（`--ledger-strict`）= 台账域 ∪ 根级文档域。★ 仍是**同一道**闸门、同一个 rc。
def strict_paths():
    return LEDGER_SCOPE + tuple(n for n, inc, _w in ROOT_DOC_SCOPE if inc)


def root_doc_scope_desc() -> str:
    """根级文档域的**可读描述**，从 `ROOT_DOC_SCOPE` 生成 ⇒ 描述与判定不可能漂。"""
    inc = [n for n, i, _w in ROOT_DOC_SCOPE if i]
    exc = [n for n, i, _w in ROOT_DOC_SCOPE if not i]
    return "根级文档域: %s（不比: %s）" % (" · ".join(inc), " · ".join(exc) or "无")

# 未覆盖区域（必须在每次 cmp 的结尾**打印出来**，避免「绿 = 全都对」的误读）
# ★ `P135-75`：`evidence/` 与 `decisions/` 已移出本清单（现由 `LEDGER_SCOPE` 逐件比较）。
#   ★ 但**根级**台账（`DIRECTION-REGISTER.md` / `revisions.md` / `COVERAGE-v24.md` /
#   `CARD-CHECKLIST.md` / `MANIFEST.md` …）仍在射程外 ⇒ 必须继续如实打印。
# ★ `P135-76`：根级 **`*.md`** 文档已移出本清单（现由 `ROOT_DOC_SCOPE` 逐件比较）。
#   ★ 但**非文档**的根级散件（`*.log` · `*.json` · `*.py` · `*.zip` 等）仍在射程外 ⇒ 必须继续如实打印。
UNCOVERED = (
    ".ops/ 内的 state/ · archive/ · scratch/ · 根级 *.json（逐项理由见 OPS_SUBDOMAIN_SCOPE / "
    "OPS_ROOT_SCOPE）",
    "根级**非文档**散件（*.log · *.json · *.py · *.zip 等；根级除 dir[0-9]*_* 与 "
    "`ROOT_DOC_SCOPE` 列出的 *.md 之外的散件）",
)


def ledger_scope_desc() -> str:
    """台账闸门的**可读描述**，从 `LEDGER_SCOPE` 生成 ⇒ 描述与判定不可能漂。"""
    return "台账严格相等域: %s" % " · ".join(LEDGER_SCOPE)


def ops_scope(rel: str):
    """`.ops/…` 的纳入判定 → (是否纳入, 规则键)。★ `.ops/` 的判定**只在这里**。

    规则键用于两件事：① 打印判定表；② `cmd_gen` 的**反向覆盖断言**（实测到的子域
     / 扩展名必须在表内）—— 没有这个反向断言，白名单会退化成「新东西默认隐身」，
     〞即本卡要修的那个病。
    """
    parts = rel.split("/")
    if len(parts) == 2:                      # .ops/<file>
        for ext, inc, _why in OPS_ROOT_SCOPE:
            if parts[1].endswith(ext):
                return inc, "root" + ext
        return False, "root:<未列出扩展名>"
    sub = parts[1]
    for name, inc, _why in OPS_SUBDOMAIN_SCOPE:
        if name == sub:
            return inc, "sub/" + sub
    return False, "sub/<未列出的子域>:" + sub


def ops_scope_desc() -> str:
    """射程的**可读描述**，从判定表生成 ⇒ 描述与判定不可能漂（旧版是两处手写文本）。"""
    inc = [n + "/" for n, i, _w in OPS_SUBDOMAIN_SCOPE if i]
    exc = [n + "/" for n, i, _w in OPS_SUBDOMAIN_SCOPE if not i]
    r_inc = [e for e, i, _w in OPS_ROOT_SCOPE if i]
    r_exc = [e for e, i, _w in OPS_ROOT_SCOPE if not i]
    return ("递归 revolve/ + 递归 framework/ + 递归 dir[0-9]*/ + 根级 dir[0-9]*_*"
            " + .ops/{%s} + .ops/*{%s}" % (",".join(inc), ",".join(r_inc))
            + "（排除 __pycache__ · .ops/{%s} · .ops/*{%s} · 嵌套 .ops/）"
            % (",".join(exc), ",".join(r_exc))
            + " + 台账域 {%s}" % ",".join(LEDGER_SCOPE)
            + " + 根级文档域 {%s}" % ",".join(n for n, i, _w in ROOT_DOC_SCOPE if i))


def dir_prunable(dirrel: str, name: str) -> bool:
    """走树时是否**不必下钻**该子目录（它下面不可能有射程内文件）。

    ★ 与 `out_path` **同源**：只为省 IO（`archive/` 3.7 GB），**不是**第二份射程定义。
      否则就是 `P135-32`/`P135-42` 吃过的那个亏（射程写两遍、一处漏改、静默全漏）。
    """
    if name == "__pycache__":
        return True
    if name == ".ops" and dirrel:
        return True                          # 嵌套 .ops/ ⇒ 恒排除，不必下钻
    child = (dirrel + "/" + name) if dirrel else name
    if child.startswith(".ops/") and child.count("/") == 1:
        return not ops_scope(child + "/x")[0]
    return False


def out_path(rel: str) -> bool:
    """射程内的相对路径？（`gen` 与 `gitgen` 共用，保证两侧口径一致）"""
    if not rel:
        return False
    if any(s in rel for s in EXCLUDE_SUBSTR):
        return False
    if NESTED_OPS_EXCLUDE in rel:
        return False
    first = rel.split("/", 1)[0]
    if first == ".ops":
        return ops_scope(rel)[0]             # ★ `.ops/` 逐子域白名单（`P135-74`）
    if rel in LEDGER_SCOPE:                  # ★ 台账域逐件（`P135-75`）
        return True
    if rel in ROOT_DOC_INDEX:                # ★ 根级文档域逐件（`P135-76`）
        #   ★ `MANIFEST.md` 在此**显式**返回 False（不是「没提到」）——
        #   二者对手后读代码的人意义完全不同：一个是判定，一个是遗漏。
        return ROOT_DOC_INDEX[rel]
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
    seen_ops_subs = None      # 走树时**实测**到的 `.ops/` 子域（用于反向覆盖断言）
    seen_ledgers = []         # 走树时**实测**到的台账域文件（用于反向覆盖断言，`P135-75`）
    seen_root_md = []         # 走树时**实测**到的根级 `*.md`（`P135-76`，**只计数不阻断**）
    for rel_dir, dirnames, filenames in os.walk(root):
        rel_dir_rel = os.path.relpath(rel_dir, root).replace(os.sep, "/")
        if rel_dir_rel == ".":
            rel_dir_rel = ""
        if rel_dir_rel == "":
            # ★ `P135-76`：根级 `*.md` 全量取样（**在 `out_path` 过滤之前**）。
            #   ★★ 这里**不阻断**，只计数：trainer 根级是长期工作区，累积了 17 件目录重组前的
            #     历史交付物（卡片 §1.3），它们**没有 ref 对应物** ⇒ 在那侧阻断就是**假红**。
            #   ★ 硬失败的反向断言在**创作侧**（`cmd_gitgen`）—— 那里 git 才是权威。
            seen_root_md = sorted(n for n in filenames if n.endswith(".md"))
        if rel_dir_rel == ".ops":
            # ★ 必须在 `dirnames` 被裁剪**之前**取，否则被排除的子域也会跟着消失
            #   ⇒ 反向断言就永远看不到它们，白名单就退化成「新东西默认隐身」。
            seen_ops_subs = sorted(dirnames)
        if rel_dir_rel in LEDGER_DIRS:
            # ★ 同上：台账域里的**每一个**文件都必须被判定表覆盖，不得靠「未提及 ⇒ 不比」隐身。
            seen_ledgers.extend(
                rel_dir_rel + "/" + n for n in filenames if n != "__pycache__")
        dirnames[:] = [d for d in dirnames if not dir_prunable(rel_dir_rel, d)]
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

    # ★★★ `P135-74` 反向覆盖断言：实测到的 `.ops/` 子域必须**全部**在判定表内。
    #   没有这一条，白名单会退化成「新增子域默认隐身」—— 即本卡要修的那个病（只是换了个形状）。
    #   同 `rebuild_full.sh` 的 `_SCRIPT_EXCLUDE` 反向核对（排除表每项必须真实存在）。
    if seen_ops_subs is not None:
        known = {n for n, _i, _w in OPS_SUBDOMAIN_SCOPE}
        unknown = [s for s in seen_ops_subs if s not in known]
        if unknown:
            sys.stderr.write(
                "gen: ✗ `.ops/` 出现判定表未列的子域 ⇒ 无法判定是否该比 ⇒ 拒绝生成清单（非 0）：\n"
                "       %s\n"
                "     修法：在 tree_census.py 的 OPS_SUBDOMAIN_SCOPE 里给每个子域写明「比 / 不比」与理由。\n"
                "     ★ 不得默默当作「不比」—— 那正是 `P135-74` 的病根（未提及 = 隐形）。\n"
                % ", ".join(unknown))
            return 4

    # ★★★ `P135-75` 反向覆盖断言（台账域）：实测到的 `evidence/`·`decisions/` 文件必须**全部**
    #   在 `LEDGER_SCOPE` 内。与上面 `.ops/` 那条**同一个纪律**（`P135-74` §四）：
    #   白名单的退化形态是「未提及 ⇒ 不比 ⇒ 新东西自动隐身」，那正是本卡的病根。
    #   ⇒ 未分类 **硬失败**（不是静默按默认）。
    if seen_ledgers:
        unknown_led = sorted(set(seen_ledgers) - set(LEDGER_SCOPE))
        if unknown_led:
            sys.stderr.write(
                "gen: ✗ 台账域出现判定表未列的件 ⇒ 无法判定是否该比 ⇒ 拒绝生成清单（非 0）：\n"
                "       %s\n"
                "     修法：在 tree_census.py 的 LEDGER_SCOPE 里显式提上（或写明为何不比）。\n"
                "     ★ 不得默默当作「不比」—— 那正是 `P135-74`/`P135-75` 的病根（未提及 = 隐形）。\n"
                % ", ".join(unknown_led))
            return 4

    # 根级 dir[0-9]*_* 由 os.walk 的第一层 filenames 自然覆盖（rel 无 '/'）⇒ out_path 已判。
    # ★ `P135-76`：根级 `*.md` 的**域外件数**必须打印出来 —— 让「没看见」变成
    #   「看见了但知道为什么不管」（`P135-74`/`P135-75` 的同一纪律）。
    _md_cmp = [x for x in seen_root_md if ROOT_DOC_INDEX.get(x) is True]
    _md_skip = [x for x in seen_root_md if x in ROOT_DOC_INDEX and not ROOT_DOC_INDEX[x]]
    _md_out = [x for x in seen_root_md if x not in ROOT_DOC_INDEX]
    n = emit(rows, args.out, [
        "tree_census gen（文件系统清单，被检侧）",
        "root: %s" % root,
        "entries: %d" % len(rows),
        "射程: %s" % ops_scope_desc(),
        ".ops/ 实测子域: %s" % (",".join(seen_ops_subs) if seen_ops_subs else "（无 .ops/）"),
        "%s" % ledger_scope_desc(),
        "台账域实测件: %s" % (",".join(sorted(seen_ledgers)) if seen_ledgers else "（无）"),
        "%s" % root_doc_scope_desc(),
        "根级 *.md 实测 %d 件（比 %d / 判定表内不比 %s / 域外 %d%s）"
        % (len(seen_root_md), len(_md_cmp), ",".join(_md_skip) or "无", len(_md_out),
           "：" + ",".join(_md_out) if _md_out else ""),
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
    # ★ `P135-76`：把**未过滤**的根级 `*.md` 一并交回 —— 反向断言必须看**全部**
    #   根级文档（包括射程外的），否则「未提及 ⇒ 不比 ⇒ 新件自动隐身」。
    root_md = sorted(r for r in allrel if "/" not in r and r.endswith(".md"))
    return prefix, sorted(set(rels), key=norm_key), root_md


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
        prefix, rels, root_md = git_paths(repo, args.subdir)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        sys.stderr.write("gitgen: %s\n" % exc)
        return 3
    # ★★★ `P135-76` 反向覆盖断言（**创作侧**）。
    #   `git` 是「根级应该有哪些文档」的权威：根级每新增一份 `*.md` 并提交，
    #   就必须在 `ROOT_DOC_SCOPE` 里写明「比 / 不比」与理由。
    #   ★ 为何**不**放在 `gen`（镜像侧）：trainer 根级是长期工作区，累积了 17 件目录
    #     重组前的历史交付物（卡片 §1.3），它们**没有 ref 对应物** ⇒ 在那侧必然假红。
    unknown_doc = [p for p in root_md if p not in ROOT_DOC_INDEX]
    if unknown_doc:
        sys.stderr.write(
            "gitgen: ✗ 根级出现判定表未列的 .md ⇒ 无法判定是否该比 ⇒ 拒绝生成参照（非 0）：\n"
            "       %s\n"
            "     修法：在 tree_census.py 的 ROOT_DOC_SCOPE 里逐件写明「比 / 不比」与理由。\n"
            "     ★ 不得默默当作「不比」—— 那正是 `P135-74`/`P135-75` 的病根（未提及 = 隐形）。\n"
            % ", ".join(unknown_doc))
        return 4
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
        "射程: %s" % ops_scope_desc(),
        "%s" % ledger_scope_desc(),
        "%s" % root_doc_scope_desc(),
        "根级 *.md 实测 %d 件（均在判定表内）" % len(root_md),
        "md5 来源: git HEAD 的 blob 内容（不读工作树）",
        "排序: UTF-8 字节序",
    ])
    if args.out:
        sys.stderr.write("gitgen: %d 条 @ HEAD %s → %s\n" % (n, head[:8], args.out))
    return 0


def _cmp_ledger_strict(ref, cur, args) -> int:
    """严格相等判定（`cmp --ledger-strict`）—— 台账域 ∪ 根级文档域。

    为什么这是**独立闸门**而不是把方向3 做成阻断（`P135-33` 的边界）：
      方向2/3 是「谁是权威」的判定，打包流程不应擅自处置；而**这两个域的权威不含糊**
      （本机/git 编辑后 push，trainer 是镜像）⇒ 两边不同**一定是缺陷**。
      故此处**不动**方向2/3 的任何输出与 rc，只另问一句「这两份一样吗」。

    ★ 三种不符分别点名，不得合并成一句「不相等」：
        MISSING = ref 有 / cur 无（push 忘了）
        EXTRA   = cur 有 / ref 无（trainer 上新写的台账未被归档）
        DIFF    = 都有但 md5 不同（静默分叉）
    这三种的**修法完全不同**，合并会让读者无从下手。

    ★★ `P135-76`：域扩到根级文档，但 `EXTRA`/`UNLISTED` **仍只在 `LEDGER_DIRS` 上算** ——
       根级没有「台账目录」那样的**容器**（容器就是根，根里几百个非文档件）。
       把根级也纳入 `EXTRA` 的话，trainer 那 17 件目录重组前的历史交付物
       会天天报假红（见卡片 §1.3）。
    """
    print("=" * 78)
    print("tree_census cmp --ledger-strict（严格相等域：台账 + 根级文档）")
    print("  %s" % ledger_scope_desc())
    print("  %s" % root_doc_scope_desc())
    bad = []
    for p in strict_paths():
        if p in ref and p in cur:
            if ref[p] == cur[p]:
                print("  ✓ %-24s ref=cur=%s" % (p, ref[p][:8]))
            else:
                print("  ≠ DIFF    %-24s ref=%s  cur=%s" % (p, ref[p][:8], cur[p][:8]))
                bad.append(("DIFF", p))
        elif p in ref:
            print("  ✗ MISSING %-24s ref=%s（cur 无此件）" % (p, ref[p][:8]))
            bad.append(("MISSING", p))
        elif p in cur:
            print("  ? EXTRA   %-24s cur=%s（ref 无此件）" % (p, cur[p][:8]))
            bad.append(("EXTRA", p))
        else:
            # ★ 「两边都没有」**不得**记作相等 —— 不可判定 ≠ 通过。
            print("  ✗ ABSENT  %-24s 两边都无此件 ⇒ **不可判定**（需人确认该件是否已不存在）" % p)
            bad.append(("ABSENT", p))
    unlisted = sorted((set(p for p in cur if p.split("/", 1)[0] in LEDGER_DIRS)
                       | set(p for p in ref if p.split("/", 1)[0] in LEDGER_DIRS))
                      - set(LEDGER_SCOPE))
    if unlisted:
        print("  ✗ 台账域里有判定表未列的件: %s" % ", ".join(unlisted))
        bad.append(("UNLISTED", ", ".join(unlisted)))
    print("=" * 78)
    if bad:
        print("判决：**红** —— 严格相等域失败 %d 项（%s）"
              % (len(bad), ", ".join("%s:%s" % (k, v) for k, v in bad)))
        print("   · 台账是本 loop 的**唯一可带走产物**；· 根级文档里，被 audit 直接读的**若干件**（件清单见『根级文档域』）**、")
        print("     `COVERAGE-v24.md` 是**终止判据的载体** ⇒ 两边不同即缺陷，不得带病打包。")
        print("   修法：MISSING ⇒ 先 push；DIFF/EXTRA ⇒ 先定权威再 push，**不要把正本回退成副本**。")
        return RC_LEDGER_STRICT
    print("判决：**绿** —— 严格相等域 %d 件逐字节相等（方向2/3 语义未变，本闸门不问方向）"
          % len(strict_paths()))
    return 0


def cmd_cmp(args) -> int:
    try:
        ref, ref_c = parse_manifest(args.ref)
        cur, cur_c = parse_manifest(args.cur)
    except (OSError, ValueError) as exc:
        sys.stderr.write("cmp: 读清单失败: %s\n" % exc)
        return 3

    # ★★★ `P135-75`：台账严格相等模式（与方向1/2/3 **完全无关**，也**不改变**它们的语义）。
    #   仅当 `--ledger-strict` 给定才走这支分支；走的是一套**只问相等、不问方向**的判定。
    #   退出码：0 全相等 · 21 有任一不符（见 RC_LEDGER_STRICT）。
    if args.ledger_strict:
        return _cmp_ledger_strict(ref, cur, args)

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
    c.add_argument("--ledger-strict", action="store_true",
                   help="只做台账域严格相等检查（`LEDGER_SCOPE`），rc=21 表示不符；"
                        "**不改变**方向1/2/3 的任何语义")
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