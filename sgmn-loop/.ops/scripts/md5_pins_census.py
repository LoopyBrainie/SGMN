#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""md5_pins_census.py —— **路径显式 md5 钉子**的严格普查（`P138-3` · `DEF-400-01` 任务③ 余下部分）。

## 为什么需要这个脚本（改动前必读）

`Cycle 401` 的普查是**指示性**的：全仓 `*.md` 抽出 `(路径, md5)` **189 组**，重算相符 115 /
不符 **54** / 找不到文件 20。那 54 个**经不起复核**，两条独立理由（`P138-3` 任务行原文）：

  ① 宽松正则 `路径[^\\n]{0,80}?md5` 在**长表格行**上可能把路径与**同一行稍后出现的另一个**
     md5 配成对 ⇒「真漂移」与「我配错」当前无法区分；
  ② 部分路径**本就合法可变**（`SGMN_LOOP_full.zip` 每次重打包都变；`sgmn_module_hebb_v7.py`
     这类**同名文件散在多目录**，裸文件名解析必然错配）。

本脚本的修法是**把歧义从设计上消灭**，而不是把正则调紧：

  ★★★ **只判「同一行恰有 1 个候选路径 且 恰有 1 个 md5」的行。**
  多路径 / 多 md5 / 无路径 / 裸文件名 ⇒ 一律**记为排除并写明理由**，不猜、不计入结论。
  这样「配错」这一类错误**在构造上不可能发生** —— 无需事后复核。

## 三态 + 排除（沿用 `check_pins.py` / `check_md5_pins.py` 的退出码契约）

  0 = 全部相符                            1 = **有需人工裁定的不符**（不是"已证实漂移"）
  2 = 不可判定（**未**完成判定；不是通过）  3 = 用法或自检失败

★★★ `rc=1` 的语义**必须是**「待裁定」，不能是「已证实漂移」——本脚本**看不见对象类型**：
散文里的 md5 可能钉的是**源码段/判据段**（本项目 `check_md5_pins.py` 就是段钉的一等实现），
而本脚本只能拿**整文件**去比。实测代价（`Cycle 416`）：5 个待裁定里 **1 个整条是假阳性**
（`dir137/R1_task137.py` 的 `8c63090f…` 实为 `rand_test_p` 函数段，`check_md5_pins.py` 算过 `rc=0`），
另 1 个是段钉（`DIR-130` 的 `§3`）。⇒ 把 `1` 说成"真漂移"就是**把工具的无知冒充结论**。

★★ loop 规矩：判据**从未被计算**不得记作 PASS/FAIL ⇒ `2` 绝不并入 `0`。

## ★★★ 度量场地（本轮最重要的发现，动它会毁掉结论）

`MANIFEST.md` 是 **trainer 上 `repack.sh` 就地生成**的（`gen_manifest.sh`）。本地镜像
`/home/brra1n0/.sandbox/experiment/1107/sgmn-loop` **不是**它断言的那棵树：

  · 本地 `MANIFEST.md` 停在 `cycle 339`（`03a27f7`），而 trainer 每次 repack 都重生成；
  · 本地镜像**删掉**了旧的根级文件（`./DECISIONS.md`、`./DIR-106/*`、`./DIRECTION_rev26s_v10.md` …），
    它们在 trainer 上**仍然存在**。

⇒ 在本地跑 `md5sum -c MANIFEST.md` 会得到 **57 个假阳性**（11 「不符」+ 46 「缺失」），
而同样 11 个文件在 trainer 上**全部 OK**。**故本脚本必须在 trainer 上跑**，本地跑出来的
"缺陷"没有意义。这是 `Cycle 401` 那 54 个不符的主要来源。

## 分类（判定的三个合法状态 + 排除）

  A `MANIFEST.md` 的 `md5  ./path` 行  —— `md5sum -c` 直接裁决（机器格式，无歧义）
  B 散文/表格里的**显式路径**钉子        —— 本脚本逐条重算
  C 排除：多路径 / 多 md5 / 裸文件名 / 路径不存在 / 变量占位
       —— **不计入结论**，但每一条都进台账并写明理由（覆盖率因此可核）
"""

import hashlib
import pathlib
import re
import subprocess
import sys
from collections import Counter

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
HEX = re.compile(r"\b[0-9a-f]{32}\b")
# 候选路径：必须含 `/`（完整相对路径），且不得含空格/反引号/中文
PATH = re.compile(r"(?:\./)?(?:[\w.@+-]+/)+[\w.@+-]+")
# 排除用的"裸文件名"
BARE = re.compile(r"[\w.@+-]+\.(?:py|json|log|md|txt|zip|jsonl|orig|POISONED)")


def md5_of(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(tok: str):
    """把行内路径 token 解析成仓库内文件；返回 (relpath, Path) 或 (None, 原因)。"""
    t = tok
    if t.startswith("./"):
        t = t[2:]
    p = ROOT / t
    if p.is_file():
        return t, p
    # 容忍「行内路径省略了 revolve/ 前缀」这类？**不容忍** —— 任务要求唯一解析，歧义即排除。
    return None, "路径在树内不存在"


def build_md5_index(root: pathlib.Path, skip_names=("MANIFEST.md",)):
    """★ 全树 md5 → [相对路径] 索引。

    为什么必须有它：散文里的 md5 与路径可能**语义上不是一对**（实测 `DECISIONS.md:1678`
    写「卡 rev 1.0 冻结，md5 `9a9a…`（回填进 `dir43/R1_task43.py` 的 `CARD_MD5_EXPECTED`）」，
    那个值是**卡**的 md5，路径却是脚本）。此时逐行"1 路径 + 1 md5"仍会配错。
    ⇒ 判据改成：钉值在树里**存在**则为配对错（假阳性）；**不存在**才是钉子本身错。
    """
    idx = {}
    for f in root.rglob("*"):
        if not f.is_file() or "__pycache__" in str(f) or ".git" in f.parts:
            continue
        if f.name in skip_names:
            continue
        try:
            rel = str(f.relative_to(root))
        except ValueError:
            continue
        idx.setdefault(md5_of(f), []).append(rel)
    return idx


def main() -> int:
    md_files = sorted(
        p for p in ROOT.rglob("*.md")
        if "__pycache__" not in str(p) and ".git" not in p.parts
    )
    # ---- A 类：MANIFEST.md 的 md5sum -c 行 ----
    a_rows, a_ok, a_fail, a_missing = 0, 0, [], []
    man = ROOT / "MANIFEST.md"
    if man.is_file():
        chk = []
        for ln in man.read_text(encoding="utf-8", errors="replace").split("\n"):
            m = re.match(r"^([0-9a-f]{32})\s+\./(.*?)\s*$", ln)
            if m:
                chk.append((m.group(2), m.group(1)))
        a_rows = len(chk)
        for rel, pin in chk:
            fp = ROOT / rel
            if not fp.is_file():
                a_missing.append((rel, pin))
            elif md5_of(fp) == pin:
                a_ok += 1
            else:
                a_fail.append((rel, pin, md5_of(fp)))

    md5_index = build_md5_index(ROOT)
    # ---- B/C 类：散文钉子 ----
    judged, excluded, mispaired = [], [], []
    exc = Counter()
    for p in md_files:
        if p == man:
            continue
        rel_dir = p.parent.relative_to(ROOT)
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
            hexes = HEX.findall(line)
            if not hexes:
                continue
            # 去掉 md5 自身再找路径 token（32-hex 会被 PATH 匹配成一段，故先剔除）
            stripped = HEX.sub("\x00", line)
            # 反引号/括号里的东西优先（钉子的惯用写法）
            cand = []
            for tok in PATH.findall(stripped):
                tok = tok.strip("`*_|()[]<>,;:\"'")
                if not tok or tok.startswith("\x00"):
                    continue
                cand.append(tok)
            # 去重但保序
            seen, uniq = set(), []
            for t in cand:
                if t not in seen:
                    seen.add(t); uniq.append(t)
            where = f"{(rel_dir / p.name) if str(rel_dir) != '.' else p.name}:{i}"
            if len(hexes) > 1:
                exc["同行 >1 个 md5（配对歧义）"] += 1
                excluded.append((where, f"md5×{len(hexes)}", line.strip()[:110]))
                continue
            if not uniq:
                bare = BARE.findall(stripped)
                exc["无完整相对路径（裸文件名或仅散文）" if bare else "无路径 token"] += 1
                excluded.append((where, "裸名:" + ",".join(bare[:2]) if bare else "无路径", line.strip()[:110]))
                continue
            if len(uniq) > 1:
                exc["同行 >1 个候选路径（配对歧义）"] += 1
                excluded.append((where, f"路径×{len(uniq)}", line.strip()[:110]))
                continue
            rel, fp = resolve(uniq[0])
            if rel is None:
                exc[fp] += 1
                excluded.append((where, f"未解析:{uniq[0]}", line.strip()[:110]))
                continue
            now = md5_of(fp)
            if now == hexes[0]:
                judged.append((where, rel, hexes[0], now, True, line.strip()[:110]))
            else:
                others = [x for x in md5_index.get(hexes[0], []) if x != rel]
                if others:
                    # ★ 钉值在树内别处存在 ⇒ 是本普查的**配对错**，不是钉子错。
                    mispaired.append((where, rel, hexes[0], others[:3], line.strip()[:110]))
                else:
                    judged.append((where, rel, hexes[0], now, False, line.strip()[:110]))

    drift = [j for j in judged if not j[4]]
    print(f"# md5 钉子普查 · ROOT={ROOT}")
    print()
    print(f"扫描 .md 文件 = {len(md_files)}")
    print()
    print("## A 类 · MANIFEST.md（`md5sum -c` 机器格式）")
    print(f"  行数={a_rows}  OK={a_ok}  不符={len(a_fail)}  缺失={len(a_missing)}")
    for rel, pin, now in a_fail[:20]:
        print(f"    ✗ {rel}  pin={pin[:12]} now={now[:12]}")
    for rel, pin in a_missing[:20]:
        print(f"    ? {rel}  文件不存在")
    print()
    print("## B 类 · 散文里**可唯一判定**的显式路径钉子")
    print(f"  判定={len(judged)}  相符={len(judged) - len(drift)}  不符={len(drift)}")
    for w, rel, pin, now, ok, orig in drift:
        print(f"    ✗ {w}  {rel}")
        print(f"        pin={pin} now={now}")
        print(f"        原文: {orig}")
    print()
    print("## B′ 类 · 钉值在树内**别处**存在 ⇒ 本普查配对错（不计为缺陷）")
    print(f"  条数={len(mispaired)}")
    for w, rel, pin, others, orig in mispaired[:30]:
        print(f"    ~ {w}  文中路径={rel}")
        print(f"        钉值 {pin[:12]} 实际属于: {', '.join(others)}")
    print()
    print("## C 类 · 排除（不计入结论，逐条留档）")
    for k, v in exc.most_common():
        print(f"  {v:5d}  {k}")
    print()
    print(f"覆盖率说明：B 类判定 {len(judged)} 条 / 排除 {len(excluded)} 条 "
          f"⇒ 判定占含 md5 且含路径候选的行 {len(judged)}/({len(judged) + len(excluded)})")
    print(f"另：配对错（钉值在树内别处存在）{len(mispaired)} 条，已单列，不计为缺陷。")
    rc = 0
    if a_fail or drift:
        rc = 1   # ★ 「待裁定」而非「已证实漂移」：本脚本看不见对象类型（文件 vs 源码段）
    elif len(judged) == 0 and a_rows == 0 and len(mispaired) == 0:
        # ★ 只有「什么都没找到」才算未判定。B′ 命中说明**已裁定为非缺陷**（钉值在树内存在），
        #   那是结论、不是"未判" ⇒ 不得退化成 2（`P406-1` 三态纪律：2 既不等于通过也不等于违规）。
        rc = 2
    print(f"\nrc={rc}  （1 = 有待人工裁定的不符；**不是**『已证实漂移』，"
          f"因本脚本无法区分『整文件钉』与『源码段/判据段钉』）")
    return rc


if __name__ == "__main__":
    sys.exit(main())