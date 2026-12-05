#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P135-29（Cycle 291 · 决定二百七十九）· 包**边界自述**的生成与校验。

## 这脚本解决的病灶

`00_MANIFEST.md` 只对**已在包内**的文件断言 md5 ⇒ **没行 = 永远绿**。
若有人只拿到 `SGMN_LOOP_full.zip`，他复原出的树**少了源树根级的若干文件**，
而**包内没有任何线索**告诉他这件事，更无法知道少的是哪几件。
本脚本把「源里有、包里没有」这一侧**逐件点名**写进包内的 `00_SCOPE.md`，
并用两道闸门保证它不腐化。

## 两个模式（★ 必须分开实现，不许互相调用对方的计算）

    gen    <PKGDIR> <ROOT>   计算并输出 markdown 到 stdout（供打包器重定向进 00_SCOPE.md）
    verify <ZIP>    <ROOT>   ① 从**已建成的 zip** 里读出 00_SCOPE.md 的声明
                             ② **独立**重算实际缺席集合
                             ③ 比对；不一致则非零退出

★ 为什么「独立」：`P135-27` 纪律⑦ —— 普查/校验的左侧不得与生成侧同源。
  这里的数据源确实不同：
    gen    的左侧 = **打包暂存目录** `$PKG` 的 md5 集
    verify 的左侧 = **成品 zip** 的 md5 集（读者真正拿到的东西）
  若 gen 有 bug 而 verify 复用它，则永远绿 —— 所以 verify 只从 zip 取数。

## 分类（判据全部可在 trainer 侧计算 —— trainer 上**没有 git**）

    artifact     构建产物本身（`*.zip` / `.ops_pack.log`）。收进包会**自引用**（包内嵌一份自己）。
    superseded   ∃ 包内同名文件 g，且 content(g).startswith(content(f)) 且 len(g)>len(f)
                 ⇒ f 是 g 的**严格前缀**，独有字节 = 0，故 f 本身不必入包。**这是证明，不是猜测。**
    loop-memory  loop 工作内存（非实验证据），按 basename 声明集合判定。
    external     其余。★ 本脚本**无法**在 trainer 侧判定它是否另有副本（trainer 无 git），
                 故只记录**身份**（类/字节/md5），由读者拿自己的源树或 git 归档比对。

## 两道闸门（verify 模式）

    门A  声明集合 == 重算集合（按名字与 md5 双向比对）
         ⇒ 防「自述与实际漂移」：改排除口径而忘了改文档，或文档被手改，都会红。
    门B  ★ 缺席集合里**不得**出现任何 `DIRECTION_*.md` / `VERDICT*.md`
         ⇒ 冻结卡片与裁决书是本 loop 的**一等归档物**（`一切皆留档`）。
         它们出现在「源里有、包里没有」里，就是归档漏洞。

         ★★★ 门B 的**真实命题**（`P135-37` 考据；★ 以代码为准，不是以意图为准）：

             ∀ 源树「**根级**」现存普通文件，若其「**内容不在包内任何位置**」，
             则其 basename 不得命中 `CARD_PAT`。

         即：**一张卡片在源里还在、但它的内容整个没进包**。三层缺一不可：
           ① 只枚举**根级**（`root_regular_files`）；`revolve/`、`dir*/` 下的文件
              **根本不进** `actual` ⇒ 那里的整版缺失门B **看不见**。
           ② 判据是**内容在包内任一位置**（`if d in md5set`，`md5set` 与路径无关）
              ⇒ 内容若在包内**别处**，门B 是**绿**的。
           ③ 只看 `CARD_PAT` basename；非卡片形态的缺席归 `external` 分类，门B 不问。

         ★★ 历史叙事更正（`P135-37`；旧版这段自相矛盾，已改写）：
         Cycle 291 实测发现 `DIRECTION_rev26s_v12.md`（冻结卡 rev 1.2）
         **只存在于 trainer 根级**，`revolve/DIR-26S/` 里缺它
         ⇒ 包内 DIR-26S 只有 v10/v11/v13/v14，**v12 整版缺席**。
         ★ 「v12 整版缺席」= 内容**不在包内任何位置** ⇒ 与门B 的内容匹配判据**恰好一致**，
           所以门B 报红 —— 它是被**内容缺席**抓到的，**不是**被「位置错了」抓到的。
         ★ 门A 为何抓不到（真实理由）：门A 比对的是「`00_SCOPE.md` 的声明集合」
           vs「**同一次** `compute()` 的重算集合」，两侧都来自同一次枚举
           ⇒ v12 在两侧都算「缺席」⇒ **两侧一致 ⇒ 门A 绿**。
           ⇒ 门A 是**自述一致性**断言，**无权过问「缺席这件事本身对不对」**。
           （★ 旧版把这写成「因为内容确实在 git 里」，那是**错因**：
             即使 git 里没有，门A 也一样绿。）

         ★★★ 门B **不管**的三件事（`P135-37` 明列；不写清就会有人依赖它抓它抓不到的洞）：

         | 它不管 | 责任者 |
         |---|---|
         | **枚举以外的「源里缺失」** —— ①`revolve/`、`dir*/` 下的整版缺失；②已从源里**删掉**的文件（不进枚举） | **树差闸门**方向1（`ref ∖ cur`；射程 = 递归 `revolve/` + 递归 `framework/` + 根级 `dir[0-9]*_*`；trainer 无 git ⇒ 读 shipped ref） |
         | **路径正确性** —— 内容在包内**哪个路径**上，门B 完全不问 | ★ **没有任何断言，且无法机械定义**（实测：`DIR-19` 自述用 `rev15` 卡片、`DIR-20` 是 compaction 归档收 `rev11–16` ⇒ 共 **7 件**合法地违反「rev 号 == DIR 号」⇒ 试图会**假红**）。★ 唯一的路径级断言是**同一路径两侧是否一致**（树差闸门 方向1/3），那是**路径平价**，**不是**「该放哪个目录」 |
         | **「该有什么」** —— 完成度/应有清单 | **树差闸门**（参照 = git ref）。门B **没有**这个输入 |

         ★ 只报告，不因此增补门B：要求它发现「源里缺失」等于要它回答一个**它没有输入的问题**，
           且会与树差闸门**同源于同一份 ref**（`P135-34` §4）。
"""

import hashlib
import os
import re
import sys
import zipfile

DECL_BEGIN = "<!-- SCOPE-DECL-BEGIN"
DECL_END = "SCOPE-DECL-END -->"

# loop 工作内存（非实验证据）：不入包，其独有行须逐字抄进 census 记录
LOOP_MEMORY = {".pi_task_mirror.md"}

# 门B：这些名字形态是本 loop 的一等归档物，**绝不许**出现在缺席集合里
CARD_PAT = re.compile(r"^(DIRECTION_.*\.md|VERDICT.*\.md)$")


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_set_of_pkgdir(pkgdir):
    """返回 {md5: 包内相对路径(首个)}（供 gen 用）。"""
    out = {}
    for dirpath, dirnames, filenames in os.walk(pkgdir):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, pkgdir)
            out.setdefault(md5_file(full), rel)
    return out


def md5_set_of_zip(zip_path):
    """返回 {md5: zip 内相对路径(首个)}（供 verify 用 —— 数据源是成品 zip，不是暂存目录）。"""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            rel = name.split("/", 1)[1] if "/" in name else name
            out.setdefault(hashlib.md5(z.read(name)).hexdigest(), rel)
    return out


def root_regular_files(root):
    """源树**根级**普通文件（maxdepth 1）。★ 边界只谈根级：
    内容根（`framework/` `revolve/` `dir*/` + 根级 `dir[0-9]*_*`）之内的文件按定义就该在包里，
    真正的缺口一直在根级散件上（`P135-27`/`P135-28` 两轮的实测结论）。"""
    return sorted(
        f for f in os.listdir(root)
        if os.path.isfile(os.path.join(root, f))
    )


PREFIX_N = 64


def scan_pkg(pkgdir=None, zip_path=None):
    """**只读一遍包**，同时拿到三样东西（供缺席判定与前缀判定用）：

        md5set   {完整 md5: rel}
        sizes    [(size, rel)]  按 size 降序
        buckets  {md5(前 64 B): [(size, rel)]}  —— 前缀候选的**窄化索引**

    ★ 为何要 buckets（Cycle 291 实测）：起初对每个缺席文件遍历「所有更大的包内文件」
      逐个 `read_prefix` ⇒ 85 × ~3400 次 zip 成员打开 ≈ 289k 次 ⇒ **verify 跑不完（超时）**。
      改为预先算好每个包内文件的前 64 B 的 md5：若 `f` 是 `g` 的前缀，则 `f[:64] == g[:64]`
      ⇒ 一个 bucket 就能把候选缩到极少数 ⇒ 单趟扫包即可。
    """
    md5set, sizes, buckets = {}, [], {}
    if pkgdir is not None:
        for dirpath, dirnames, filenames in os.walk(pkgdir):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, fn)
                with open(full, "rb") as fh:
                    data = fh.read()
                rel = os.path.relpath(full, pkgdir)
                _put(md5set, sizes, buckets, data, rel)
    else:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                if name.endswith("/"):
                    continue
                data = z.read(name)
                rel = name.split("/", 1)[1] if "/" in name else name
                _put(md5set, sizes, buckets, data, rel)
    sizes.sort(key=lambda t: -t[0])
    return md5set, sizes, buckets


def _put(md5set, sizes, buckets, data, rel):
    md5set.setdefault(hashlib.md5(data).hexdigest(), rel)
    sizes.append((len(data), rel))
    buckets.setdefault(hashlib.md5(data[:PREFIX_N]).hexdigest(), []).append((len(data), rel))


def read_pkg_member(zip_path, rel):
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            r = name.split("/", 1)[1] if "/" in name else name
            if r == rel:
                return z.read(name)
    return None


def classify(root, name, fbytes, size, buckets):
    """把一个「内容不在包内」的根级文件归到四类之一。返回 (cls, note)。"""
    # —— artifact：构建产物自身。收进包即自引用（包内嵌一份自己 ⇒ 永不收敛）——
    # ★★★ `P136K-PKG`（Cycle 380 · 决定三百七十）：根级 `MANIFEST.md` **也按名字**归 artifact。
    #   病灶（实测，Cycle 379 `repack` rc=15）：根级 `MANIFEST.md` 是**旧 `repack.sh` 的产物**
    #   （`P135-63` 已把生成器改成**直接写进包**，不再写源树 ⇒ 根级那份是**残留**）。
    #   而 `rebuild_full.sh` 的 `_SRC_DIGEST` **刻意排除** `MANIFEST.md`（`! -name "MANIFEST.md"`，
    #   正确：否则「生成 MANIFEST」会反过来改指纹、构成自指）。两边一撞 ⇒
    #   **对指纹不可见、却在输出里可见**：它此前走 `classify()` 的**内容**分支，
    #   随「包内 `03_LEDGERS/MANIFEST.md` 是否已长大到把它变成严格前缀」而在
    #   `external`（85 项）↔ `superseded`（84 项）之间**翻转** ⇒ `00_SCOPE.md` 变
    #   ⇒ `00_MANIFEST.md`（它记 `00_SCOPE.md` 的 md5）连带变 ⇒ **整包变**，而**指纹不变**
    #   ⇒ 复现闸门 rc=15。实测两个存档的差异**只有** `00_SCOPE.md` + `00_MANIFEST.md` 两件。
    #   ⇒ 按**名字**归类（与 `.zip`/`.ops_pack.log` 同口径）：`artifact` 行**不记 size/md5**
    #     ⇒ 行文本与「它在不在、多大、内容如何」**全部无关** ⇒ 结构性清空该类。
    #   ★ 为什么不是「把源树里那份删掉」：`一切皆留档`；且删掉只是让今天不触发，
    #     下一次任何写根级 `MANIFEST.md` 的旧路径复活就又回来 —— 按名字归类才是清类。
    if name.lower().endswith(".zip") or name in (".ops_pack.log", "MANIFEST.md"):
        return "artifact", "构建产物本身；入包会自引用（包内嵌一份自己）"

    # —— loop-memory：loop 工作内存，非实验证据 ——
    if name in LOOP_MEMORY:
        return "loop-memory", "loop 工作内存（非实验证据）；独有行须逐字抄进 census 记录"

    # —— superseded：f 是包内某文件的**严格前缀** ⇒ 独有字节 = 0 ——
    #    ★ 按**内容**判、与名字无关（台账进包时会改名：table.md → evidence_table.md）
    #    ★ 候选窄化：若 f 是 g 的前缀，则 f[:64] == g[:64] ⇒ 只查同 bucket
    cands = buckets.get(hashlib.md5(fbytes[:PREFIX_N]).hexdigest(), [])
    # ★★ P135-51（Cycle 311）：`cands` 是 `_put` 按 **`os.walk` 序** append 出来的列表
    #   ⇒ 若某个根级文件同时是**两个及以上**包内文件的严格前缀，「首个命中」就由
    #   readdir 序决定，而返回的 `rel` 会经 note 文本流进 `00_SCOPE.md`（**包成员**）。
    #   实测（隔离副本，只换创建顺序）：note 分别写 `g1.txt` / `g2.txt`，两版
    #   `00_SCOPE.md` **字节不同**。真树今天不触发（`DECISIONS.md`/`table.md` 各有 1 个
    #   合格候选）⇒ 属**潜在**缺陷、非现存错误。
    #   `sorted(cands)` 是**全序**：`rel` 在桶内唯一 ⇒ 无并列。
    for gsize, rel in sorted(cands):
        if gsize <= size:
            continue
        # 同一 bucket 已证明前 64 B 相同；但 f 可能比 64 B 长，仍需比完整 fbytes。
        # 候选内容已在 scan_pkg 读过一遍，这里用其前缀比对：重新读太贵，
        # 故 gen/verify 在 compute 前把候选的**前 size 字节**缓存进 _PFX。
        head = _PFX.get(rel)
        if head is not None and head[:size] == fbytes:
            return "superseded", "是包内 `%s` 的**严格前缀** ⇒ 独有字节 0（%d B ⊂ %d B）" % (rel, size, gsize)

    return "external", "不在内容根内 ⇒ 本包不承载（去哪找见 §2.1 `external` 那一行）"


_PFX = {}


def load_prefixes(pkgdir, zip_path, rels, maxn):
    """把**指定**包内文件的至多 maxn 字节读进缓存 _PFX。

    ★ 只读**真需要**的那几个（由 bucket 窄化得到），不读全包 ——
      否则 3400 个文件 × 至多 883 KB ≈ 3 GB I/O，verify 跑不完（Cycle 291 实测）。
    """
    _PFX.clear()
    if pkgdir is not None:
        for r in rels:
            with open(os.path.join(pkgdir, r), "rb") as fh:
                _PFX[r] = fh.read(maxn)
    else:
        with zipfile.ZipFile(zip_path) as z:
            idx = {}
            for info in z.infolist():
                if info.filename.endswith("/"):
                    continue
                rel = info.filename.split("/", 1)[1] if "/" in info.filename else info.filename
                idx[rel] = info.filename
            for r in rels:
                with z.open(idx[r]) as fh:
                    _PFX[r] = fh.read(maxn)


# ★★★ P135-49（Cycle 309 修 · DEF-149-AB）：本次运行**会产出的**构建产物，按名单无条件收录。
#   —— 缺陷本体（实测，非推理）：`gen` 在 :352 跑（打包**前**）、`verify` 在 :676 跑（打包**后**），
#   两侧都调 `compute($ROOT)`，而 `compute` 只枚举**当时磁盘上存在**的根级文件。
#   于是：上一轮的 `SGMN_LOOP_full.zip` 还在 ⇒ 声明里有它 ⇒ 与重算一致 ⇒ 绿；
#   **它不在** ⇒ 声明缺 2 件、重算（打包后）有 2 件 ⇒ 门A 恒红 `rc=14`。
#   ★★ 为什么这不是「偶发」：`P135-45` 决定二百九十六 让**失败**的运行把产物改名存档
#   （原名不保留）⇒ 构建失败一次之后，树里就没有全包了 ⇒ **此后每一次构建都 rc=14** ——
#   两个各自正确的改动**咬死**成一个不可恢复的状态（实测：03:12:53 `rc=15` 之后，
#   03:13:50 / 03:17:18 / 03:19:05 三次全部倒在同一处，直到人工造占位才恢复）。
#   ★ 修法为什么是「常量名单」而不是「gen 时补造占位」：
#     ① 产物的**名字**是确定的（本脚本 :614/:619/:626 写死的），不需要从磁盘发现；
#     ② 造占位会写根级文件 ⇒ 污染 `SRC_DIGEST`（它只排除 `*.zip`，若占位不带 .zip 就会混进指纹 ⇒ 新假红）；
#     ③ 若占位是 0 字节，会被 `compute` 的「内容已在包内」去重掉（空文件 md5 恒定）⇒ **占位无效**（实测踩过）。
#   ★ 这不削弱门A：产物**缺没缺**由三条硬断言各管一段（`-f` 存在性、字节数 > 0、`全包 md5 复核`），
#     门A 管的是「声明集合 == 重算集合」这件事本身，无权、也无须过问产物是否生成成功。
# ★★★ `P136K-PKG`（Cycle 380）：`MANIFEST.md` 进本名单 —— 与两个 zip 同理，
#   目的是让它的 `artifact` 行**无条件存在**（磁盘上有没有都写同一行、同一句文案）。
#   只改 `classify()` 不够：文件**缺席**时 `compute()` 的 `todo` 里没有它 ⇒ 行消失 ⇒
#   仍然随「在不在」变。两条一起才封死。
ALWAYS_ARTIFACTS = ("SGMN_LOOP_full.zip", "LOOP_REPORT_full.zip", "MANIFEST.md")
# ★★ 这两个产物的 `note` 必须**唯一**：无论 gen 时磁盘上有没有它们，写进 `00_SCOPE.md` 的那句话
#   必须逐字相同。否则会出现一个极隐蔽的「假可复现性破坏」：
#     zip 存在 ⇒ 走 `classify()` 的默认 artifact 文案；zip 不在（上一次构建失败后被 trap 撤走）
#     ⇒ 走下面的常量行 ⇒ **两句话不同 ⇒ `00_SCOPE.md` 不同 ⇒ `00_MANIFEST.md` 连带不同 ⇒ 整包不同**。
#   ★ 这个缺陷是**我修本缺陷时自己引入的**，靠「连续两个包逐件 diff」拓出来的（实测：032443 与 032549
#     两个 rc=15 存档的 4 个产物包**完全相同**，却只有 `00_SCOPE.md`/`00_MANIFEST.md` 两件不同）。
#   ⇒ 统一文案的唯一出处就是这里，两条路径都引用它。
ALWAYS_ARTIFACT_NOTE = ("构建产物（本次运行产出）；按 ALWAYS_ARTIFACTS 名单无条件收录，"
                        "★ 是否真的生成成功不归门A 管（见该常量的注释）")


def compute(root, md5set, sizes, buckets, pkgdir=None, zip_path=None):
    """计算「源树根级中、内容不在包内」的完整集合 + 分类。"""
    # 第一遗：先算出哪些根级文件缺席（只读那个文件本身）
    todo = []
    for name in root_regular_files(root):
        full = os.path.join(root, name)
        with open(full, "rb") as fh:
            data = fh.read()
        d = hashlib.md5(data).hexdigest()
        if d in md5set:
            continue
        todo.append((name, data, len(data), d))
    # 第二遗：只把**可能被当成前缀候选**的那几个包内文件读进缓存
    if todo:
        need = set()
        for _, data, _, _ in todo:
            for gsize, rel in buckets.get(hashlib.md5(data[:PREFIX_N]).hexdigest(), []):
                need.add(rel)
        load_prefixes(pkgdir, zip_path, sorted(need), max(len(t[1]) for t in todo))
    absent = []
    for name, data, size, d in todo:
        cls, note = classify(root, name, data, size, buckets)
        absent.append({"name": name, "cls": cls, "size": size, "md5": d, "note": note})
    # ★ P135-49：把「本次运行会产出的产物」按名单收录，且**文案统一**（见 ALWAYS_ARTIFACT_NOTE）。
    #   已在 `absent` 里的不重复加，但**必须把 note 改写为常量文案** ——
    #   否则「zip 事先在不在」会通过 note 文本泄漏进 `00_SCOPE.md`（自造的非确定性）。
    _idx = {r["name"]: r for r in absent}
    for _n in ALWAYS_ARTIFACTS:
        _row = _idx.get(_n)
        if _row is not None:
            _row["note"] = ALWAYS_ARTIFACT_NOTE
            continue
        _full = os.path.join(root, _n)
        _exists = os.path.isfile(_full)
        absent.append({"name": _n, "cls": ARTIFACT_CLASS,
                       "size": os.path.getsize(_full) if _exists else 0,
                       "md5": md5_of(_full) if _exists else "",
                       "note": ALWAYS_ARTIFACT_NOTE})
    absent.sort(key=lambda r: (r["cls"], r["name"]))
    return absent


CLASS_ORDER = ["artifact", "superseded", "loop-memory", "external"]
# ★★★ 为何 `artifact` 类**不记 md5**（Cycle 291 实测，由门A 自己闯出来的）：
#   `gen` 在**打包中途**跑（zip 还没重生、`.ops_pack.log` 还在被 `say` 追加），
#   `verify` 在**打包完成后**跑 ⇒ 这 3 件的 md5/size **必然不同**：
#     `.ops_pack.log` 逐行增长；`SGMN_LOOP_full.zip`/`LOOP_REPORT_full.zip` 被**重建**。
#   这是**预期内的变化**（构建产物本来就是每次不同），不是漂移。
#   若把 md5 记进去，门A 会永远红，逼人去“改一下就好” ⇒ 闸门失去意义。
#   ⇒ 对 `artifact` 只断言**名字与类**（它存在、且被归为产物），**不**断言其身份。
ARTIFACT_CLASS = "artifact"
CLASS_DESC = {
    "artifact": "构建产物本身（入包会自引用）",
    "superseded": "包内同名文件的**严格前缀** ⇒ 独有字节 0",
    "loop-memory": "loop 工作内存，非实验证据",
    "external": "不在内容根内；本包**不**承载",
}
CLASS_WHERE = {
    "artifact": "无需副本 —— 用 `06_CONTINUITY/.ops/scripts/rebuild_full.sh` 重新生成即可。",
    "superseded": "**已在包内**（见上表 note 里指名的路径）；本文件是它的旧前缀，无独有内容。",
    "loop-memory": "loop 自身的 `.pi/loop/`（按设计**排除**在 git 与包之外）；"
                   "其独有行已逐字抄进 `revolve/P135-28-ROOT-CENSUS.md` §3.1。",
    "external": "源树根级原件；★ 另有 **git 归档**：分支 `experiment/1107`，"
                "**同名路径** `sgmn-loop/<文件名>`（`P135-28` 普查实测：81/85 已核逐字节相同）。"
                "本脚本在 trainer 侧**无法**核 git（trainer 无 `.git`）⇒ 只记录 md5 供你比对。",
}


def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _rel_paths(d, root):
    """`d` 下被枚举到的普通文件相对路径（★ 排除表与 `count_and_cover` **逐字相同**）。
    ★ 单独抽出来只为让 §1 的构成披露与覆盖列**数的是同一批文件** —— 两处若各写一份
      walk，迟早会漂移成两个分母（`P135-22` 手写名单必漏的老病）。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(d):
        dirnames[:] = [x for x in dirnames if x != "__pycache__"]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            out.append(os.path.relpath(os.path.join(dirpath, fn), root))
    return out


def count_and_cover(d, md5set):
    """目录下的普通文件数 + **其中内容在本包内的件数** + 缺席件清单。

    ★★★ `P135-41`（Cycle 303 · 决定二百九十一）为什么需要它：
    旧版 §1 那张表只报**数量**（`framework/` 3 · `revolve/` 600 · `dir*` 2816），
    却**从不断言这些内容真的在包里** ⇒ 若 `rebuild_full.sh` 的 `SRC_LIST`
    漏登记某个内容根，§1 的数字仍会照抄（它数的是**源树**），§2 又只看**根级**
    ⇒ **没有任何自述会说少了什么**。这正是 `00_MANIFEST.md` 那个病
    （「在包内的都对」不等于「该在包内的都在」）在**内容根**这一层上的复现。
    ⇒ 把「数量」升级成「数量 + 内容覆盖」，覆盖数由**同一次枚举**实算，不手写。

    ★ 判据按**内容**（md5 在包内任一位置），与 §2 及门B **同一口径** ——
    因为内容进包后会按后缀分流换路径（`revolve/DIR-x/VERDICT.md` →
    `04_EVIDENCE/revolve/DIR-x/VERDICT.md`），按路径判会把**全部 2816 件**误报成缺席
    （Cycle 303 实测：`dir*/` 路径缺席 2816/2816，内容缺席 **0/2816**）。

    返回 (n, covered, missing)，`missing` 为相对路径列表（最多保留 40 条供打印）。
    """
    n = covered = 0
    missing = []
    for dirpath, dirnames, filenames in os.walk(d):
        dirnames[:] = [x for x in dirnames if x != "__pycache__"]
        for fn in sorted(filenames):
            if fn.endswith(".pyc"):
                continue
            n += 1
            ap = os.path.join(dirpath, fn)
            try:
                ok = md5_of(ap) in md5set
            except OSError:
                ok = False
            if ok:
                covered += 1
            elif len(missing) < 40:
                missing.append(os.path.relpath(ap, os.path.dirname(d.rstrip("/"))))
    return n, covered, missing


def composition_of(paths):
    """把一串相对路径按「入包形态」归类计数（★ 只统计，不改判据）。

    ★★★ `P135-41` 为什么需要：§1 那张表加覆盖列后，`3419/3419` 会显得毫无疑问地清白。
    但实测这 3419 件的构成是：`out/` 1615（`push52.sh` 明令「只出不进」的**实验输出**）、
    `*.log` 444、`常规` 1353、`*.ops/` 4、`_stale_restore_copies/` 3。
    ⇒ 若不披露构成，读者会把「3419 件全在包内」读成「3419 件**都该**在包内」，
       而其中 `_stale_restore_copies/`（3 件）与 `dir19/.ops/`（4 件）本来就有人会质疑。
    ★ **披露而不缩小分母**（刻意）：门C 的分母必须与打包器 `SRC_LIST` 的**排除表逐字相同**
      （都是 `! -path "*__pycache__*" ! -name "*.pyc"`，见 `rebuild_full.sh:104`）。
      ★ 若门C 比 `SRC_LIST` 多排除一样东西，那一类文件就能被**静默丢掉**而门C 仍绿 ——
      那就把本闸门要治的病重新装回去了。所以分母不动，只加一行构成说明。
    """
    c = {}
    for r in paths:
        segs = r.split("/")
        if ".ops" in segs:
            k = "`.ops/`（工具脚本）"
        elif "out" in segs:
            k = "`out/`（★ 实验输出，`push52.sh` 只出不进）"
        elif "_stale_restore_copies" in segs:
            k = "`_stale_restore_copies/`（恢复残渣）"
        elif r.endswith(".log"):
            k = "`*.log`（运行日志）"
        else:
            k = "常规（源码 / 卡片 / JSON 等）"
        c[k] = c.get(k, 0) + 1
    # ★★ P135-51（Cycle 311）：只按计数降序 ⇒ **计数并列时 Python 的稳定排序保留插入序**，
    #   而插入序 = `paths` 的顺序 = `_rel_paths` 的 `os.walk` 序 = **readdir 序**。
    #   实测（隔离副本，同目录 `a.log` + `b.py`，两类各 1 件 ⇒ 并列）：表行序**互换**，
    #   两版 `00_SCOPE.md` **字节不同**。真树今天无并列（1615/1370/444/4/3）⇒ **潜在**缺陷。
    #   ★ 这类比「忘了排序」更隐蔽：代码里明明有 `sorted()`，读的人会以为已经确定。
    return sorted(c.items(), key=lambda x: (-x[1], x[0]))


def gen(pkgdir, root):
    md5set, sizes, buckets = scan_pkg(pkgdir=pkgdir)
    absent = compute(root, md5set, sizes, buckets, pkgdir=pkgdir)
    counts = {c: sum(1 for r in absent if r["cls"] == c) for c in CLASS_ORDER}

    # 内容根：运行时**实际枚举**，不手写。
    # ★★ `P135-41`：每行带上「内容在本包内的件数」——只报数量是**自述不完整**
    #    （理由见 `count_and_cover` docstring）。
    roots = []
    enum_paths = []          # ★ 供 §1 的构成披露用（`P135-41`）
    for d in ["framework", "revolve"]:
        p = os.path.join(root, d)
        if os.path.isdir(p):
            n, cov, miss = count_and_cover(p, md5set)
            roots.append((d + "/", "目录", n, cov, miss))
            enum_paths.extend(_rel_paths(p, root))
    # `dir*` 通配：聚合成一行（实测 134 个目录，逐个列会把文档撑成清单墙）
    dirs = sorted(d for d in os.listdir(root)
                  if d.startswith("dir") and os.path.isdir(os.path.join(root, d)))
    if dirs:
        n_tot = cov_tot = 0
        miss_tot = []
        for d in dirs:
            n, cov, miss = count_and_cover(os.path.join(root, d), md5set)
            n_tot += n
            cov_tot += cov
            miss_tot.extend(miss[:40])
            enum_paths.extend(_rel_paths(os.path.join(root, d), root))
        roots.append(("dir* 通配（共 %d 个目录）" % len(dirs),
                      "目录", n_tot, cov_tot, miss_tot[:40]))

    n_rootpat = 0
    for f in sorted(os.listdir(root)):
        if re.match(r"^dir[0-9].*_", f) and os.path.isfile(os.path.join(root, f)):
            n_rootpat += 1

    out = []
    A = out.append
    A("# 00_SCOPE.md · 本包的**边界自述**")
    A("")
    A("> ★ **本文件由 `06_CONTINUITY/.ops/scripts/rebuild_full.sh` 在打包时自动生成，请勿手改**")
    A("> （手改会在下次打包时被覆盖；其正确性由 `.ops/scripts/scope_boundary.py verify` 两道闸门把关）。")
    A("")
    A("## 0 · 这份文件为什么存在")
    A("")
    A("`00_MANIFEST.md` 只对**已在包内**的文件逐条断言 md5 ⇒ **没行 = 永远绿**：")
    A("它是「**在包内的都对**」的证明，**不是**「**该在包内的都在**」的证明。")
    A("⇒ 若你只拿到这一个 zip，你**看不出**它少了什么。")
    A("本节把另一侧**逐件点名**：源树根级里、内容**不在本包任何路径下**的文件。")
    A("")
    A("## 1 · 内容根 —— 「进包」的定义（运行时实际枚举）")
    A("")
    A("| 内容根 | 类型 | 普通文件数 | **内容在本包内** |")
    A("|---|---|---|---|")
    for name, kind, n, cov, _miss in roots:
        # ★ 名字本身**已含反引号**（或故意不带），此处统一由 `%s` 输出，不再外包一层 code span，
        #   否则会出现 `` ` ``dir*` …` `` 这种嵌套反引号的坏 markdown（Cycle 291 实测）。
        # ★ 覆盖格：`N/N` + 判定。★ 不用「✓」单独表示 —— 带数字才能被发现「数字变了」。
        mark = "**%d/%d**" % (cov, n) if n else "**0/0**"
        if n and cov != n:
            mark += " ★★ **缺 %d**" % (n - cov)
        if name.endswith("/"):
            A("| `%s` | %s | %d | %s |" % (name, kind, n, mark))
        else:
            A("| %s | %s | %d | %s |" % (name, kind, n, mark))
    A("| `dir[0-9]*_*`（根级普通文件） | 根级散件（`P135-27` 起覆盖） | %d | %s |"
      % (n_rootpat, "见 §2.2"))
    A("")
    # ★★ 构成披露（`P135-41`）：让「N/N」这个数字**不自欺** —— 见 `composition_of` docstring。
    _comp = composition_of(enum_paths)
    if _comp:
        A("**★ 上面这些件是什么（构成实算，非手写）**：")
        A("")
        A("| 形态 | 件数 |")
        A("|---|---|")
        for _k, _n in _comp:
            A("| %s | %d |" % (_k, _n))
        A("| **合计** | **%d** |" % sum(n for _, n in _comp))
        A("")
        A("★ **披露而不缩小分母**：门C 的分母与打包器 `SRC_LIST` 的排除表**逐字相同**")
        A("（都是 `! -path \"*__pycache__*\" ! -name \"*.pyc\"`）。若门C 比它多排除一类，")
        A("那一类就能被**静默丢掉**而门C 仍绿 —— 那正是本闸门要治的病，不能自己再开一次。")
        A("★ 因此 `_stale_restore_copies/` 与 `dir19/.ops/` 这类**可疑但未裁决**的件**仍计入分母**，")
        A("在此公开件数供你判断，而不是由脚本替你把它们「解释掉」。")
        A("")
    A("★ 除内容根外，另有**显式补入**的归档必需品（台账、脚本、决策台账等），")
    A("它们不在内容根内，由打包器逐个 `cp` 进 `03_LEDGERS/` · `05_LOGS/` · `06_CONTINUITY/`，")
    A("并受「归档必需品」断言保护（缺一即中止打包）。")
    A("")
    A("## 2 · ★ 边界：源里有、本包里**没有**的文件（全量点名）")
    A("")
    A("**判据（可复核）**：对源树根级（`maxdepth 1`）的每个普通文件 `f` 算 `md5(f)`；")
    A("若该 md5 **不等于本包内任何文件**的 md5 ⇒ 记入下表。")
    A("★ 按**内容**判、**不**按路径判 —— 因为有些文件进包后换了名/换了目录")
    A("（例如根级 `REPORT.md` → `03_LEDGERS/REPORT.md`），按路径判会把它误报成「缺席」。")
    A("")
    A("### 2.1 分类汇总")
    A("")
    A("| 类 | 含义 | 件数 |")
    A("|---|---|---|")
    for c in CLASS_ORDER:
        A("| `%s` | %s | %d |" % (c, CLASS_DESC[c], counts[c]))
    A("| **合计** |  | **%d** |" % len(absent))
    A("")
    for c in CLASS_ORDER:
        A("- **`%s`** 还存在哪里：%s" % (c, CLASS_WHERE[c]))
    A("")
    A("### 2.2 全表")
    A("")
    if absent:
        A("| 文件 | 类 | 字节 | md5 | 依据 |")
        A("|---|---|---|---|---|")
        for r in absent:
            if r["cls"] == ARTIFACT_CLASS:
                # ★ 构建产物的身份每次打包都变 ⇒ 不记 md5（见 ARTIFACT_CLASS 注释）
                A("| `%s` | `%s` | — | — | %s |" % (r["name"], r["cls"], r["note"]))
                continue
            A("| `%s` | `%s` | %d | `%s` | %s |" % (r["name"], r["cls"], r["size"], r["md5"], r["note"]))
    else:
        A("（无 —— 源树根级的每个普通文件，其内容都已在本包内。）")
    A("")
    A("## 3 · 你怎么自己验收（**不需要**访问源机器）")
    A("")
    A("```bash")
    A("# ① 包内一致性（正面）：只证明「在包内的都对」")
    A("cd SGMN_LOOP_PACKAGE && md5sum -c 00_MANIFEST.md")
    A("")
    A("# ② 边界（反面）：把本文件的 2.2 表与你自己那份源树根级目录比对")
    A("#    凡在 2.2 表里、你源树里也有的 ⇒ 身份(md5)应一致；不一致说明你那棵树与本包不同源")
    A("```")
    A("")
    A("★ 一句话：**`00_MANIFEST.md` 管「包内对不对」，`00_SCOPE.md` 管「包外缺什么」。**")
    A("两者都读，才知道这个包是不是你要的包。")
    A("")
    A("## 4 · ★ 明确**不**做的事")
    A("")
    A("**不得**为了「让包自足」而把上表这些文件塞进包：")
    A("")
    A("- `artifact` 类会**自引用** —— 包内嵌一份自己，zip 永不收敛；")
    A("- 其余三类会让包**退化成盘镜像**，而包的职责是**实验树的可移植快照**（`P135-28` 边界）。")
    A("")
    A("⇒ 成立的口径是：**「git 归档 + 包」两通道合并覆盖**，不是「包单独覆盖一切」。")
    A("本文件的作用是让这句话**在包内可读、可核**，而不是靠包外的口头约定。")
    A("")
    A(DECL_BEGIN)
    for r in absent:
        if r["cls"] == ARTIFACT_CLASS:
            A("%s\t-\t-\t%s" % (r["cls"], r["name"]))
        else:
            A("%s\t%d\t%s\t%s" % (r["cls"], r["size"], r["md5"], r["name"]))
    A(DECL_END)
    return "\n".join(out) + "\n"


def parse_decl(text):
    """从 00_SCOPE.md 文本里解析机读块 → [(cls, size, md5, name)]"""
    m = re.search(re.escape(DECL_BEGIN) + r"(.*?)" + re.escape(DECL_END), text, re.S)
    if not m:
        return None
    rows = []
    for ln in m.group(1).strip().splitlines():
        ln = ln.rstrip()
        if not ln:
            continue
        parts = ln.split("\t")
        if len(parts) != 4:
            return None
        cls, size, md5, name = parts
        rows.append((cls, -1 if size == "-" else int(size), md5, name))
    return rows


def _pkg_basename_index(zip_path):
    """`{basename: [rel, ...]}`（rel 已去掉包顶层目录，与 `scan_pkg` 同口径）。

    ★ 只用于 `P135-37` 的门B **红色处置指引**的只读诊断，不参与任何集合计算。
    """
    idx = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            rel = name.split("/", 1)[1] if "/" in name else name
            idx.setdefault(os.path.basename(rel), []).append(rel)
    return idx


def _read_pkg_rels(zip_path, rels):
    """读**指定**包内成员的字节；一次开 zip，只解压命中项。"""
    want, out = set(rels), {}
    if not want:
        return out
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            rel = name.split("/", 1)[1] if "/" in name else name
            if rel in want:
                out[rel] = z.read(name)
    return out


def diag_card_shape(zip_path, root, r, idx, size_of, max_cands=6):
    """★ 只读诊断（`P135-37`）：判这件 bad 根级卡片是哪一种**形态**。

    ★★ 为何需要：旧红色指引一律说「把它放回内容根内的正确位置（如 revolve/DIR-xx/）」。
       在「根级副本与正本分叉」这一情形下这是**误导** —— 正本**本来就在正确位置且未动**，
       再放一份进 `revolve/` 会造出**第二份同名正本**。
    ★ 本函数**不改** `actual`/`decl` 集合、**不改**退出码，只决定打哪一句处置。

    返回 (shape, 一行说明)：
      superseded  本件 = 包内某更长文件的**严格前缀** ⇒ 独有字节 0（`classify` 已算出，不需重读）
      drift       包内有**同名**件，且该件内容是本件的**严格前缀** ⇒ 本件 = 正本 + 尾部追加
      absent      包内**无任何同名件** ⇒ 内容确实整版不在包里
      unclear     有同名件，但既非前缀关系也非 superseded ⇒ **如实说不明，不假装精确**
    """
    if r["cls"] == "superseded":
        return "superseded", "③**冗余原件**（本件是包内更长文件的严格前缀，独有字节 0）：%s" % r["note"]

    cands = [c for c in idx.get(r["name"], []) if c != r["name"]]
    if not cands:
        return "absent", "①**内容整版缺席**：包内无任何同名件，本件内容在包内**任何位置**都找不到"

    try:
        with open(os.path.join(root, r["name"]), "rb") as fh:
            mine = fh.read()
    except OSError:
        return "unclear", "？**形态不明**：读不到源文件"

    # 正本若存在，必比本件**短**（本件 = 正本 + 尾部追加）⇒ 只看更短的，按长度降序取前几个
    picked = sorted((c for c in cands if size_of.get(c, 0) < len(mine)),
                    key=lambda c: -size_of.get(c, 0))[:max_cands]
    got = _read_pkg_rels(zip_path, picked)
    for c in picked:
        blob = got.get(c)
        if blob is not None and mine.startswith(blob):
            return "drift", (
                "②**重复副本漂移**：正本已在包内 `%s`（%d B，**未动**），本件比它多 **%d B**"
                % (c, len(blob), len(mine) - len(blob)))
    return "unclear", (
        "？**形态不明**：包内有 %d 件同名件，但本件既不是它们的「尾部追加」形态，也不属于冗余前缀"
        % len(cands))


def verify(zip_path, root):
    print("== scope_boundary verify ==")
    decl_text = read_pkg_member(zip_path, "00_SCOPE.md")
    if decl_text is None:
        print("★★ 包内没有 00_SCOPE.md ⇒ 边界不可自述 ⇒ 失败")
        return 2
    decl = parse_decl(decl_text.decode("utf-8"))
    if decl is None:
        print("★★ 00_SCOPE.md 的机读块缺失或格式损坏 ⇒ 失败")
        return 3

    md5set, sizes, buckets = scan_pkg(zip_path=zip_path)
    actual = compute(root, md5set, sizes, buckets, zip_path=zip_path)

    # ★ 比对键：`artifact` 只比 (名字, 类) —— 其 md5 每次打包都变，断言它只会逼人改数字。
    def key(name, cls, md5):
        return (name, cls) if cls == ARTIFACT_CLASS else (name, md5)

    decl_set = {key(r[3], r[0], r[2]) for r in decl}
    act_set = {key(r["name"], r["cls"], r["md5"]) for r in actual}

    print("  声明 %d 件 · 重算 %d 件" % (len(decl_set), len(act_set)))

    # —— 门A：声明集合 == 重算集合 ——
    only_decl = sorted(decl_set - act_set)
    only_act = sorted(act_set - decl_set)
    if only_decl or only_act:
        print("★★ 门A 失败：自述与实际漂移（声明集合 != 重算集合）")
        for n in sorted(only_decl)[:10]:
            print("     仅声明有：%s %s" % (n[0], n[1][:8]))
        for n in sorted(only_act)[:10]:
            print("     仅实际有：%s %s" % (n[0], n[1][:8]))
        return 4
    print("  ✓ 门A 通过：声明集合 == 重算集合（名字与 md5 双向一致）")

    # —— 门B：冻结卡片 / 裁决书不得缺席 ——
    bad = [r for r in actual if CARD_PAT.match(r["name"])]
    if bad:
        print("★★ 门B 失败：冻结卡片/裁决书出现在「源里有、包里没有」里 ⇒ 归档漏洞")
        print("   ★ 门B 判的是「**内容**是否在包内任一位置」（**与路径无关**），见模块 docstring。")
        idx = _pkg_basename_index(zip_path)
        size_of = {}
        for _s, _rel in sizes:
            size_of.setdefault(_rel, _s)
        shapes = {}
        for r in bad:
            print("     %s  (%d B, md5=%s)" % (r["name"], r["size"], r["md5"][:8]))
            shape, detail = diag_card_shape(zip_path, root, r, idx, size_of)
            shapes.setdefault(shape, []).append(r["name"])
            print("     → %s" % detail)
        print("   ★ 处置（按形态；★ 共四种，不要一律当成「放回位置」）：")
        if "absent" in shapes:
            print("     ① **内容整版缺席** ⇒ 把它放进内容根内**它该在的位置**（如 revolve/DIR-xx/），再重新打包。")
        if "drift" in shapes:
            print("     ② **重复副本漂移** ⇒ 与正本**同步**，或**删除**这个重复件。")
            print("        ★★ 不要把它再放一份进 `revolve/` —— 正本已在那里且未动，再放会造出**第二份同名正本**。")
        if "superseded" in shapes:
            print("     ③ **冗余原件**（独有字节 0，内容已全含于包内更长文件）⇒ 直接**删除**本件即可。")
        if "unclear" in shapes:
            print("     ？ **形态不明** ⇒ 人工比对。★ 若正本已在包内，优先**同步/删除**本件，不要新增第二份正本。")
        print("     ★ 无论哪种形态，都**不要**靠「把它塞进根级白名单」来消红。")
        return 5
    print("  ✓ 门B 通过：缺席集合里没有 DIRECTION_*.md / VERDICT*.md（卡片与裁决书都在包内）")

    # —— 门C ★★★ 内容根**内容**覆盖：`P135-41`（Cycle 303） ——
    # ★★ 为什么门A/门B 都抓不到这一类，因此必须单开一道：
    #   · 门A 只比「声明集合 vs 同一次重算」，两侧同源 ⇒ 内容根整体漏登记时**两侧一致 ⇒ 绿**；
    #   · 门B 只看 `CARD_PAT` **且只枚举根级**（`root_regular_files`）⇒ `revolve/`、`dir*/`
    #     里的整版缺失**根本不进** `actual` ⇒ 看不见；
    #   · 而 §2 的判据同样只扫**根级**。
    #   ⇒ 若 `rebuild_full.sh` 的 `SRC_LIST` 漏登记一个内容根，**没有任何断言会响**
    #     （`md5sum -c` 由同一份清单生成 ⇒ 也绿）。本条闸门补的就是这一侧。
    # ★ 判据按**内容**（md5 在包内任一位置），与 §2/门B 同口径；按路径判会在 `dir*/`
    #   上把全部 2816 件误报（Cycle 303 实测：路径 2816/2816 缺席、内容 0/2816 缺席）。
    md5set_v, _sz, _bk = scan_pkg(zip_path=zip_path)
    root_specs = []
    for d in ["framework", "revolve"]:
        pd_ = os.path.join(root, d)
        if os.path.isdir(pd_):
            root_specs.append((d + "/", pd_))
    for d in sorted(x for x in os.listdir(root)
                    if x.startswith("dir") and os.path.isdir(os.path.join(root, x))):
        root_specs.append(("dir*/%s" % d, os.path.join(root, d)))
    c_bad = []
    c_tot = c_cov = 0
    for label, pd_ in root_specs:
        n_, cov_, miss_ = count_and_cover(pd_, md5set_v)
        c_tot += n_
        c_cov += cov_
        if cov_ != n_:
            c_bad.append((label, n_, cov_, miss_))
    if c_bad:
        print("★★ 门C 失败：内容根有件**内容不在包内任何位置** ⇒ 打包器 SRC_LIST 漏件（或源树新增未登记）")
        print("   ★ 判据按**内容**（md5 在包内任一位置），与门B 同口径，见模块 docstring。")
        for label, n_, cov_, miss_ in c_bad:
            print("     %s  %d/%d（缺 %d）" % (label, cov_, n_, n_ - cov_))
            for mrel in miss_[:10]:
                print("       缺: %s" % mrel)
        print("   ★ 处置：把这些件**加进 `rebuild_full.sh` 的 `SRC_LIST`**（或确认它们本就该排除，")
        print("     并把该排除理由写进 `SRC_LIST` 附近的注释），再重新打包。")
        print("     ★★ **不要**把「源树里删掉它」当作首选 —— `一切皆留档`。")
        return 6
    print("  ✓ 门C 通过：内容根 %d 件**内容**全在包内（%d/%d）" % (c_tot, c_cov, c_tot))

    by = {c: sum(1 for r in actual if r["cls"] == c) for c in CLASS_ORDER}
    print("  分类：artifact=%d  superseded=%d  loop-memory=%d  external=%d  合计=%d"
          % (by["artifact"], by["superseded"], by["loop-memory"], by["external"], len(actual)))
    print("== verify OK ==")
    return 0


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 1
    mode, a, b = argv[1], argv[2], argv[3]
    if mode == "gen":
        sys.stdout.write(gen(a, b))
        return 0
    if mode == "verify":
        return verify(a, b)
    print("★★ 未知模式：%s" % mode)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))