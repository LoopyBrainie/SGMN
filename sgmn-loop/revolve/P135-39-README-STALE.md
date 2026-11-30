# `P135-39` · 包内自述的**过期事实**与「死指针」—— 改为活文档实读 + **自述一致性闸门**

> **Cycle** 301 · **决定** 二百八十九 · **面** ④ 收尾之十七
> **病灶发现于** `P135-31`（查 4 处内嵌时间戳时读到 `rebuild_full.sh:216` 的硬编码）

---

## §1 病灶（**动手前逐条量出来的**，不是照抄任务书）

任务书只点了 **1 处**（范围行）。实测是 **3 类共 6 处**，而且其中一处是**死指针**：

| # | 位置（改前） | 写的内容 | 真值 | 缺陷类 |
|---|---|---|---|---|
| 1 | `rebuild_full.sh:216` | `DIR-01…DIR-19 已闭合；DIR-20 进行中；SUCCEEDED = 14/14` | 编号 **19…130**、`SUCCEEDED = 57 / 57` | 过期事实 |
| 2 | `rebuild_full.sh:240` | 阅读项 5 → `04_EVIDENCE/DIR-20/VERDICT.md` **最近一方向** | **该路径不存在**；真路径 `04_EVIDENCE/revolve/DIR-130/VERDICT.md` | ★★ **死指针** |
| 3 | `rebuild_full.sh:240` | 「跨会话状态语义：折损 = 0，收益 69% 通用注入」 | 是 `DIR-20` 的事，不是「最近一方向」 | 错把旧事当现状 |
| 4 | `rebuild_full.sh:226` | `loop 机制 + 46 条机制级纪律` | **27 条**（`CARD-CHECKLIST.md` 自称「纪律的唯一归档地」） | 过期事实 |
| 5 | `rebuild_full.sh:271` | MANIFEST 标题 `（DIR-01…DIR-20）` | 编号 **19…130** | 过期事实 |
| 6 | `rebuild_full.sh:258` | 「一句话结论」（**全 loop** 语气） | 内容其实是 **`DIR-20`** 的结论 | 语境错位 |

### 1-1 ★★★ 为什么这条比「文本过期」更重

同一个包里有 3484 个非目录文件，读者**最先进去的就是 `00_README.md`**。
它把读者导向 `04_EVIDENCE/DIR-20/VERDICT.md` —— 实测：

```
✗不存在  04_EVIDENCE/DIR-20/VERDICT.md          ← README 原文
✓存在    04_EVIDENCE/revolve/DIR-20/VERDICT.md  ← 少一层 revolve/
✓存在    04_EVIDENCE/revolve/DIR-130/VERDICT.md ← 真正「最近一方向」
```

⇒ **按图索骥什么也找不到**。这一条**错了两处**：既少一层目录，`DIR` 号又停在 20（真值 130）。

### 1-2 ★★ 为什么此前**没有任何闸门**能发现

| 闸门 | 它读什么 | 读包内 README 正文吗 |
|---|---|---|
| `audit_consistency.py`（①–⑪/④b/⑨…） | 源树活文档 + `evidence/table.md` | **不读** |
| `check_cards.py` | 105 张卡的判据段 | **不读** |
| `tree_gate.sh` | `revolve/`+`framework/`+`dir*.py` 的树差 | **不读** |
| `00_MANIFEST.md` 的 `md5sum -c` | 「**已在包内**的对不对」 | 不判内容真伪 |
| `00_SCOPE.md` 门A/门B | 边界缺席集合 | **不读** |
| ⑫ 可复现性闸门（`P135-31`） | 同一内容 → 同一字节 | 不判内容真伪 |

⇒ 与 `DEF-188-01`（MANIFEST 把「最早快照」烧进包）**完全同型**：
**事实一旦被写死，就没有任何自动机制会告诉你它已经不对了。**

---

## §2 判据（任务书冻结，未改一字）

| # | 判据 |
|---|---|
| ① | 包内 README 的 `SUCCEEDED`/`DIR` 范围与 `SUMMARY.md`+`revolve/DIR-*` **实读一致** |
| ② | 新闸门**能红**（注入一位错误 ⇒ 红且指名）→ 改回 ⇒ 绿 |
| ③ | `audit_consistency`/`check_cards`/`tree_gate` 基线不动 |
| ④ | 包内容比对：除 README 正文与随之变化的清单/自述行外**逐件 md5 一致** |
| ⑤ | `P135-31` 的可复现性闸门仍绿（连打两次同 md5） |

---

## §3 实施与判据读数

### 3-1 改了什么（**一个文件**，无新增脚本）

只有 `rebuild_full.sh`：**新增 1 段实读块 + 1 段闸门 + 改 6 处输出**。

★ **为什么没有新增脚本文件**：`06_CONTINUITY/.ops/scripts/` 是「显式白名单 + `_MUST` 数组 +
入包差集断言」三处联动，新增文件会牵动审计基线，与判据③冲突（`P135-31` 已踩过同一坑）。

### 3-2 实读块（`ⓗ′`，紧挨 README 之前）

```bash
# ★ 与 ③（MANIFEST）**同一套读法**：优先读规范标记，无标记才退回裸匹配。
#   ★ 为什么不能裸 head -1：SUMMARY.md 是**追加式**日志，首匹配必是历史最早快照
#   （实测首匹配 39 / 39，真值 57 / 57）—— DEF-188-01 就是这么来的。
#   ★ 为什么用 tail -1：规范标记本身也可能被历史行携带，末条才是当前值。
_SUCC_CANON=$(grep -o '当前计数：SUCCEEDED = [0-9]* / [0-9]*' "$ROOT/SUMMARY.md" | tail -1)
[ -n "$_SUCC_CANON" ] || _SUCC_CANON=$(grep -o 'SUCCEEDED = [0-9]* / [0-9]*' "$ROOT/SUMMARY.md" | tail -1)
_SUCC_CANON=${_SUCC_CANON#当前计数：}
[ -n "$_SUCC_CANON" ] || { say "★★ 读不到 ⇒ 中止（本行禁止写死）"; exit 16; }

_NKA=$(grep -oE '当前条目数：[0-9]+' "$ROOT/CARD-CHECKLIST.md" | tail -1 | grep -oE '[0-9]+')
[ -n "$_NKA" ] || { say "★★ 读不到「当前条目数：N」⇒ 中止"; exit 16; }

_DIR_NUMS=$(ls -1d "$ROOT"/revolve/DIR-* | sed 's|.*/DIR-||' | grep -E '^[0-9]+$' | sort -n)
_DIR_MIN=$(... head -1) ; _DIR_MAX=$(... tail -1)
_LATEST="DIR-$_DIR_MAX"
_LATEST_TITLE=$(grep -m1 '^# ' "$ROOT/revolve/$_LATEST/VERDICT.md" | sed 's/^# *//')
_LATEST_VP="04_EVIDENCE/revolve/$_LATEST/VERDICT.md"   # ★ 包内实际路径（多一层 revolve/）
```

★ **每一处读不到就 `exit 16` 中止**，不退回「猜一个默认值」—— 否则又会退化成写死。

### 3-3 实测读数（终端原话）

```
自述实读：SUCCEEDED = 57 / 57 · 纪律 27 条 ·
          revolve/DIR-* 126 个（编号 19…130，字母后缀 21）· 最新 DIR-130
```

与我在源树用 python 独立量到的真值**逐项吻合**：

| 项 | 实读 | 独立测量（`os.listdir` + 正则） |
|---|---|---|
| 总 `revolve/DIR-*` | 126 | 126 |
| 纯数字 | 105 | 105 |
| 编号 min…max | 19…130 | 19…130（缺 27/44/45/54/56/60/85） |
| 字母后缀 | 21 | 21（`26B`–`26S`、`87b`、`87c`） |
| `SUCCEEDED` | 57 / 57 | 57 / 57（`当前计数：` 标记） |
| 纪律条数 | 27 | 27（`### K*` 去重 26 + `K1` 非标题式 = 27；文件自述「当前条目数：27」） |

### 3-4 包内 README 改后原文（`00_README.md`，2550 B）

```
> 范围：**`revolve/DIR-*` 目录 126 个**（纯数字 105 个、编号 **19…130**；另 21 个字母后缀如
  `DIR-26B`/`DIR-87c`）；**`SUCCEEDED = 57 / 57`**
> ★ 本行由脚本从活文档**实读**（`SUCCEEDED` 取 `SUMMARY.md` 规范标记、DIR 从 `revolve/DIR-*` 枚举），
  **不写死** —— 写死的版本曾把「DIR-01…DIR-19 / 14-14」烧进每个包（`P135-39`）
...
5. `04_EVIDENCE/revolve/DIR-130/VERDICT.md` —— **最近一方向**的裁决书
   （`DIR-130`：`frac` 是一台**只有一档可靠**的仪器）
```

**README 里 `已闭合` / `进行中` / `COMPLETE / SUCCESS` 命中数 = 0**（过期断言已清零）。

### 3-5 判据① · 实读一致

| 项 | README 写的 | 台账真值 | 一致 |
|---|---|---|---|
| `SUCCEEDED` | `57 / 57` | `SUMMARY.md` 规范标记 `57 / 57` | ✓ |
| DIR 总数 | 126 | `ls -d revolve/DIR-*` = 126 | ✓ |
| 纯数字 | 105 | python 枚举 = 105 | ✓ |
| 编号范围 | 19…130 | python min/max = 19/130 | ✓ |
| 字母后缀 | 21 | python 枚举 = 21 | ✓ |
| 最新方向 | `DIR-130` | `ls -d` 数值最大 = 130 | ✓ |
| 纪律条数 | 27 | `当前条目数：27` | ✓ |

★ **README 的 7 个路径指针全部在包内真实存在**（逐条 `unzip -Z1 | grep -cx` 精确匹配）：

```
✓ 03_LEDGERS/CARD-CHECKLIST.md      ✓ 03_LEDGERS/SUMMARY.md
✓ 03_LEDGERS/COVERAGE-v24.md        ✓ 03_LEDGERS/evidence_table.md
✓ 03_LEDGERS/LOOP-MECHANISM.md      ✓ 04_EVIDENCE/revolve/DIR-130/VERDICT.md
✓ 03_LEDGERS/REPORT.md
```

### 3-6 判据② · 闸门**能红**（**两侧各测一次**）

**(a) G1（自述数字 vs 台账）**

注入方式：把 README 范围行的实读改回**写死 `SUCCEEDED = 14 / 14`** —— **精确复现原缺陷**。

```
[00:50:16] 自述实读：SUCCEEDED = 57 / 57 · 纪律 27 条 · ...
[00:50:22] ★★ G1 自述与台账不符：00_README.md 里写着「SUCCEEDED = 14 / 14」，
                                  台账规范值是「SUCCEEDED = 57 / 57」
[00:50:22] ★★ 自述一致性闸门失败（G1/G2 见上）⇒ 中止
[00:50:22] ★★ 完整包构建失败（非零退出）⇒ 打包失败，**不打印「打包结束」**
repack rc=1
   ★ 且 zip **未被更新**（时间仍是上一轮的 00:47:57）⇒ 红闸门不会发布坏包
```

**(b) G2（死指针）**

注入方式：把阅读项 1 改成 `03_LEDGERS/NOSUCHFILE.md`。

```
[00:51:24] ★★ G2 死指针：README 指向 `03_LEDGERS/NOSUCHFILE.md`，但包内不存在
[00:51:24] ★★ 自述一致性闸门失败（G1/G2 见上）⇒ 中止
repack rc=1
```

**(c) 改回 ⇒ 绿**

```
[00:52:16] ✓ 自述一致性闸门通过：自述 SUCCEEDED = 台账 SUCCEEDED = 57 / 57；
                                  README 阅读清单指针全部在包内
```

★ 红测完成后核对：**远端脚本 md5 = 本地脚本 md5**（`5c412976d06ed53825ed61a3ef5d5e4b`）
⇒ **注入无残渣**，绿测跑的是真版本。

### 3-7 ★★ 一处**设计判断**（必须写明，否则「能红」是假的）

任务书 ② 的字面写法是「把 `SUMMARY.md` 的计数改一位 → 包内 README 必须红」。
**在本设计下这条路不成立**：README 是从 `SUMMARY.md` **实读**的，改了台账 README 会**跟着变**
⇒ 两边仍一致 ⇒ 闸门**不会红**。

所以红测必须**注入到「写死」这一侧**（即真实缺陷所在处），如 §3-6 所做。
「台账自身过期」是 **`audit_consistency.py` ④b** 的活 —— 其源码明写：

```
④b 三个头部的 SUCCEEDED 计数**彼此一致**且**等于证据表推导值**（★ 防「头部过期」）
```

⇒ 链条是：**`evidence/table.md`（权威）→ `SUMMARY.md`（④b 管）→ `00_README.md`（本轮新闸门管）**。
**本闸门不越界去判台账**，只判「README 有没有跟上台账」。

### 3-8 判据③ · 基线不动

```
audit_consistency.py                   rc=0  ★ 全部通过
audit_consistency.py --selftest         159 通过 / 0 不符
audit_consistency.py --all              ★ 全部通过
check_cards.py --all                    合计：PASS 384 · FAIL 271 · N/A 684（105 卡 × 13 条）
check_cards.py --selftest               自测：159 通过 / 0 不符
证据行（首格 D-n）                       60 行 / 最大 D-161（未增删改）
MANIFEST                                数据行 3580 / 唯一 3462 / 总行 3862
包内非目录                              3484（= MANIFEST 3483 + 自身 00_MANIFEST.md）
```

★ 与 Cycle 300 终态**逐项相同**。

### 3-9 判据④ · 包内容**逐件**比对

以**本轮改动前**的快照 `g20261130T000943Z`（Cycle 300 终态）为对照，逐件 md5：

```
旧件数=3483  新件数=3483        ← 文件集合**完全相同**，无增无删
md5 不同 = 2 件：
  ./00_README.md                          f1a7902f… → 13b68514…   ← 修改目标本身
  ./06_CONTINUITY/.ops/scripts/rebuild_full.sh
                                          59847fa7… → 5c412976…   ← 被改的脚本本身
```

★ **3483 件里只有 2 件变**，且两件都是**预期**的。
★★ 特别地：`03_LEDGERS/MANIFEST.md` **未变** —— 因为它由 `repack.sh` §③ 生成、
其 `SUCCEEDED` 本来就实读，**本轮没动它**（说明改动确实只落在病灶上，没有连带扰动）。

### 3-10 判据⑤ · `P135-31` 可复现性仍绿

```
run1 rc=0  zip md5 = 5d3ecd1933fc4e37ffec89b9c10312c4  bytes=54662744
run2 rc=0  zip md5 = 5d3ecd1933fc4e37ffec89b9c10312c4  bytes=54662744
✓ 可复现性断言通过：源树指纹 c7edf82bcef87c0c03667556e67bd72b + epoch 946684800 的两次打包 zip md5 相同
```

### 3-11 (c) 包内其它自述文档的普查结论

| 文档 | 是否含过期硬编码 | 说明 |
|---|---|---|
| `00_SCOPE.md` | **否** | 由 `scope_boundary.py` 从实际内容根生成（`P135-29`） |
| `00_MANIFEST.md` | **否**（`SUCCEEDED` 命中 0） | 标题已改实读；生成行在 `P135-31` 已改锚点 |
| `03_LEDGERS/MANIFEST.md` | **否** | `repack.sh` §③ 早就是实读（`DEF-188-01` 修过） |
| `01_FRAMEWORK/00_PROVENANCE.md` | **否** | 生成行锚点已在 `P135-31` 处置 |
| `00_README.md` | **已修** | 本轮的病灶 |

★ **包内剩余的 9 处 `DIR-01…DIR-xx` 全部在历史交付物里**（旧卡片 `04_EVIDENCE/dir15..19/DIRECTION*.md`、
`03_LEDGERS/{SUMMARY,evidence_table,DIRECTION-REGISTER,LOOP-MECHANISM,LOOP_REPORT_DIR04-DIR17}.md`、
`decisions/DECISIONS.md`）—— 它们是**当时的记录**，按用户规矩「一切皆留档、不删改不追认」
**不得修改**。★ 其中 `00_README.md` 里那 1 处是我**新加的说明文字**（「写死的版本曾把
「DIR-01…DIR-19 / 14-14」烧进每个包」），是**引述缺陷**，不是断言现状。

---

## §4 边界（不可外推）

1. ★★ **本闸门只判「README 有没有跟上台账」，不判「台账对不对」**。台账过期是
   `audit_consistency.py` **④b** 的射程（它比对 `evidence/table.md` 推导值）。
   ★ 因此「把 `SUMMARY.md` 改一位」**不会**让本闸门红 —— 那会让两侧**同时**变。
   这不是漏洞，是**分工**；但它意味着**本闸门不能当作「包内数字一定正确」的证明**。
2. ★ **G2 的射程只有 README 阅读清单**（正则 `` `NN_XXXX/...` ``）。README 里**其它**形式的
   路径引用、以及 `03_LEDGERS/*.md` 等其它文档里的指针，**都不在 G2 射程内**。
3. ★ **纪律条数 27 依赖 `CARD-CHECKLIST.md` 的「当前条目数：N」标记**。该标记若被删，
   脚本会 `exit 16`（**故意不猜**）—— 即：宁可中止，也不退回写死。
4. ★ **`DIR 编号 19…130` 是当前快照**。`DIR-01…DIR-18` 已不在 `revolve/` 里（早期压缩），
   所以「编号从 19 开始」不等于「只做过 105 个方向」（`SUCCEEDED = 57`，另 21 个字母后缀方向）。
   ★ **不得把「126 个目录」读成「126 个方向」** —— 连 `repack.sh` 自己的注释都强调过这一点。
5. ★ 本轮 **zip md5 / 字节数不作对外声明**（本产物入包后 `SRC_DIGEST` 再变，读数必然再变）。
   能带走的稳定读数是**件数**（3484 / 3483 / MANIFEST 3580·3462·3862）与**「同输入同字节」这条性质**。
6. ★ **非实验轮次**：证据行仍 60 行 / 最大 `D-161`，下一行 `D-162`；未改动任何冻结判据、
   阈值、卡片文字。

---

## §5 处置清单（可复核）

| # | 动作 | 落点 |
|---|---|---|
| 1 | 新增实读块（`_SUCC_CANON` / `_NKA` / DIR 枚举 / `_LATEST*`） | `rebuild_full.sh` `ⓗ′` |
| 2 | 范围行改实读 + 声明「不写死」 | 同上（1 处） |
| 3 | 阅读项 3 纪律条数改实读 | 同上（1 处） |
| 4 | 阅读项 5 **死指针**改实读路径 + 实读标题 | 同上（1 处） |
| 5 | 「一句话结论」加 `DIR-20` 专属标注 | 同上（1 处） |
| 6 | MANIFEST 标题改实读 | 同上（1 处） |
| 7 | **自述一致性闸门 G1+G2**（`exit 17`） | `rebuild_full.sh` `⑧′` |
| 8 | 判据 ①–⑤ 全验（含两侧红测 + 无残渣核对） | 本文件 §3 |