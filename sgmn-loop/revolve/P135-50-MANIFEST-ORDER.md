# P135-50 · `MANIFEST.md` 的行序没锁 `LC_ALL=C` —— 以及**排序发生在四个层次**

**起点**：`P135-48`（Cycle 309）修 `repack.sh:142` 的成员顺序时，发现 `repack.sh` 里另有
三处 `sort` 决定 `MANIFEST.md` 的行序、同样没锁 `LC_ALL=C`。本文件记录实测结果。

- 决定：**二百九十九**
- 对象：`.ops/scripts/repack.sh`（7 处）· `.ops/scripts/rebuild_full.sh`（**19 插入 / 7 删除**）
- ★★ 结论**超出**原任务假设：行序问题不止在脚本层，**一共四个层次**，其中两层是原任务没预见的。

---

## §0 一句话

原以为"加 `LC_ALL=C` 到三处 `sort` 即可"。实测发现：

```
第 1 层  脚本层 `sort`        —— 原任务假设的（已修）
第 2 层  bash glob 展开顺序   —— 吃 LC_COLLATE（原任务没提）
第 3 层  cp 的创建顺序 → 目录 readdir 顺序  —— ★ 原任务完全没预见
第 4 层  归档器 zip 的成员顺序 —— ★ 不吃 locale，但**照 readdir 走**
```

⇒ 只锁第 1 层**不足以**让包可复现。**真正的修法是让成员顺序由构造保证**（`find | LC_ALL=C sort | zip -@`），
而不是继续追着锁每一处 glob。

---

## §1 判据①：三处 `sort` 的行序实测（原任务要求的表）

★★ **前置必须先验，否则是假绿**：`en_US.UTF-8` 若未安装，`LC_ALL=en_US.UTF-8` 会静默回退到 C。

```
locale -a 里 en_US.utf8 存在 ✓（总 869 个 locale，含 UTF-8 的 315 个）
collation 探针（证明 LC_ALL 真的生效）:
  C          : -d B _c a e      ← 字节序：`-`=0x2D < `B`=0x42 < `_`=0x5F < a < e
  en_US.UTF-8: a B _c -d e      ← 字典序：标点被忽略
  ★ 两行不同 ⇒ 本实验有效
```

| 位置 | 内容 | 行数 | C vs en_US |
|---|---|---|---|
| `:197` | §③ 核心台账（`maxdepth 2 *.md`） | 170 | **★ 顺序不同** |
| `:211` | §③ `revolve/` 递归 | 607 | **★ 顺序不同** |
| `:219` | §③ 每个 `dir*` | **130/130 个目录全不同**（合计 2821 行） | **★ 顺序不同** |
| `:271`/`:272` | `sort -u`（覆盖断言的真值/记录侧） | 3480 | **★ 顺序不同** |

**典型分岔（可复现的规则，不是随机）**：

```
C        : -d B _c a e          ⇒ `R`(0x52) < `o`(0x6F) ⇒ `R1_task95.py` 排最前
en_US    : a B _c -d e          ⇒ 折叠大小写后 `o` < `r` ⇒ `out/` 反在前
⇒ 凡「R1_*.py + out/ + run_*.sh」三件套的目录（本项目的标准实验目录形态）必然分岔
```

---

## §2 ★★★ 一个意外收获：`comm` 与 `sort` 的 locale **必须一致**

`:273` 的 `comm -23 "$_mf_truth" "$_mf_rec"` 是 `P135-22` 的覆盖断言。用真实 3480 条路径做对照：

```
sort -u  各自      : C 3480 条 / en_US 3480 条   ← ★ 无去重塌缩（我担心的那条**不成立**）
comm 混 locale     : 754 条**假缺口**（3480 的 22%）  并且 comm 自己报
                     `comm: file 2 is not in sorted order`
comm 同为 C        : 0 条
comm 同为 en_US    : 0 条
```

★★ **这改变了修法范围**：若只把 `sort` 锁成 C 而 `comm` 仍按环境 locale 比较，
就**正好制造**那 754 条假红。⇒ `comm` 必须一起锁。**链上每一环的 collation 必须同一个。**

★ 顺带纠正一个我原本的猜想：**`sort -u` 不会**把不同路径当重复（`a-b.md`/`a_b.md`、`Abc.md`/`abc.md`
在两种 locale 下都保留 2 行）⇒ 闸门不会静默塌缩，只会「混 locale 时大面积假红」。这比塌缩安全，
但同样是「结果取决于一个没人设的环境变量」。

---

## §3 第一次修完**仍然失败**：症状是「指纹未变而 zip 变了」

改完 `repack.sh` 的 7 处后：

| run | 环境 | MANIFEST.md | 整包 | rc |
|---|---|---|---|---|
| A | `LANG=C.UTF-8`（默认） | `f46ad7cf…` | `2d28b103…` / 54,944,444 B | 0 |
| B | 强制 `LC_ALL=en_US.UTF-8` | **`f46ad7cf…`（相同 ✓）** | **`3375a966…` / 54,944,463 B** | **1** |

★ `MANIFEST.md` 已锁住 ⇒ 第 1 层修对了。但包仍变，且 B 报的正是
**「源树指纹未变（61121abd…）而 zip md5 变了」** —— 与 `P135-48` 的 atime 假红**同一个签名**。
★ 而 `SRC_DIGEST` 只摘要**内容**，看不见**成员顺序** ⇒ 这类缺陷天生隐形。

**定位过程（逐步收敛）**：

```
① 两次成员集合相同（4226/4226），逐成员**内容 0 处不同**
② 只有 **1 个**成员换位：06_CONTINUITY/formal_incremental.json（4217 → 4204）
③ 树里 3 个非 ASCII 名字在两边**位置完全相同** ⇒ 不是编码问题（我的第一猜想被排除）
④ 邻居揭示比较规则：formal_incremental.json  vs  formal_incremental_DIR19_full.json
                          ↑ 这一点：`.`(0x2E) vs `_`(0x5F)
   C 序   : `.` < `_` ⇒ .json 排最前
   字典序 : 两者都是标点、一级被忽略 ⇒ 比 "…json" vs "…DIR19…" ⇒ d < j ⇒ .json 落到 _full 之后
```

---

## §4 ★★ 四个层次：两个被证伪的假设，和一个定量吻合的链条

### 4.1 被证伪：「zip 的排序吃 locale」

```
隔离副本（6 个复刻名字，两种 locale 各打一次包）:
  zip -X -qr  C 版成员序: ENV-NOTES.md COMPLIANCE-BASELINE.md formal_incremental_smoke.json …
  zip -X -qr  U 版成员序: 完全相同
  md5: 两个包 same
⇒ ★★ zip **不吃 locale**。假设证伪。
```

★ 而且它的成员序**既不是 C 序、也不是 en_US 序** ⇒ 是 **readdir 序**。

### 4.2 被证伪：「这一段的顺序由 `sort` 决定」

`### 根级 dirNN_* 散件` 那一段实测 `== glob(C) == sort -C` **两者皆 ✓**。
我先前的探针报「既不吻合 C 也不吻合 en_US」是**我自己的分段 bug**：
那段下一节是 `## 证据表与台账`（没有 `###` 头），我的解析器把它的 2 行吞进了本段。

### 4.3 确证的链条（定量吻合，不是推理）

```
cp -f "$ROOT"/.ops/* "$PKG/06_CONTINUITY/"   ← 这是 bash **glob**，吃 LC_COLLATE
      ↓ 展开顺序
   cp 的**创建顺序**
      ↓
   暂存区目录的 **readdir 顺序**
      ↓
   zip -r 的**成员顺序**（zip 照 readdir 走）
```

**实测吻合**（位置号精确对上）：

```
glob C : .json(4)  _DIR19_full(5)  …  _full.json(17)
glob en: _DIR19_full(4)  …  _full.json(16)  .json(17)

包 C   : .json 在 _DIR19 之前   ✓ 与 glob C 一致
包 en  : .json 在 _full 之后    ✓ 与 glob en 一致
```

★ 为什么只动**一个**成员：`.ops/*` 里 `archive` 在 en_US 下跑到最前，但它是**目录**、
`cp` 无 `-r` 会**静默失败**（`2>/dev/null`）⇒ 不创建任何东西；其余名字的相对次序在两种 collation
下恰好不变 ⇒ 只有 `formal_incremental.json` 这一个换位。

---

## §5 修法：不再追 glob，改为**让顺序由构造保证**

### 5.1 为什么锁 glob 是脆弱修法

`rebuild_full.sh` 里有 **9 处** glob 会往暂存区写文件（`cp "$ROOT"/.ops/*`、`"$ROOT"/revolve/DIR-18/.ops/*.sh`、
`DIR-*_artifacts.zip` 的拷贝等）。锁其中几处**不能阻止将来新增的 glob** 重新引入同一个病
—— 与决定二百九十六 的教训同型：**不变量不能写成枚举**。

### 5.2 采用的修法（1 处，替换 zip 调用）

```diff
-if ! zip -X -qr "$ROOT/SGMN_LOOP_full.zip" SGMN_LOOP_PACKAGE -x "*__pycache__*" "*.pyc"; then
+if ! { find SGMN_LOOP_PACKAGE -not -path "*__pycache__*" -not -name "*.pyc" | LC_ALL=C sort \
+        | zip -X -q -@ "$ROOT/SGMN_LOOP_full.zip"; }; then
```

**隔离副本实测等价**（先验，不改大流程）：

```
成员**集合相同**（含目录条目）✓     **内容相同** ✓     **大小相同**（600 B / 600 B）✓
两种 locale 下 md5 一致 ✓
```

★ 与 `-r` 的唯一差别是**成员顺序**（`-r` 走 readdir，`-@` 走我们给的排序）。
★ `find` 不带 `-type f` ⇒ **目录条目照旧保留**（724 个），包结构不变。

### 5.3 其余 12 处（`repack.sh` 7 + `rebuild_full.sh` 6，减去被 5.2 取代的 1 处）

`repack.sh`：`:197` `:211` `:219` 三处 `sort` · `:230` 的 glob（`( export LC_ALL=C; cd … && for … ）`，
**保住原有「`cd` 失败即短路」语义**）· `:271` `:272` 两处 `sort -u` · `:273` 的 `comm`。

`rebuild_full.sh`：`:174` **`sort -o "$SRC_LIST"`（顶点包成员来源，但被 5.2 取代后不再是顺序决定者）** ·
`:297` · `:359`（`00_MANIFEST.md` 行序）· `:650` `:651` `:656`（含 `comm`）。

★ **未锁 `:266` 的 glob**（覆盖断言真值侧）：它紧接着被 `LC_ALL=C sort -u` 规整，**顺序不影响**，
只有集合重要而集合与 locale 无关 ⇒ 属最小改动的正确取舍。

---

## §6 ★★★ 判据① 改后：决定性对照

**同一棵树、同一份内容，只换环境 locale**：

| run | 环境 | MANIFEST.md | 整包 md5 | 体积 | rc |
|---|---|---|---|---|---|
| U | `LC_ALL=en_US.UTF-8` | `f46ad7cf…` | **`dc928f344396e3040d275725d30e695e`** | 54,945,008 B | **0** |
| C | `LC_ALL=C.UTF-8` | `f46ad7cf…` | **`dc928f344396e3040d275725d30e695e`** | 54,945,008 B | **0** |

★★★ **逐字节相同**。而且**两次都 rc=0** ⇒ 可复现性断言在第二次**通过了**
（同一次改动之前，它在两种 locale 间**必红**）。

★ 另有一个**跨路径**的旁证：`MANIFEST.md` 的 md5 在**改动前**（`f46ad7cf…`）与**改动后**完全一致
⇒ 说明本轮 12 处锁对当前环境是**字节中性**的（因为默认 `LANG=C.UTF-8` 的 collation 就是字节序）。
**当前"恰好正确"不等于"结构正确"** —— 这正是本类缺陷的特征。

---

## §7 判据 ③④⑤⑥

### ③ 五项基线（全绿）

```
audit_consistency.py        rc=0  ★ 全部通过
test_audit_counts.py        rc=0  ★ 全部 PASS
test_audit_boundary9.py     rc=0  自测：6 通过 / 0 不符
test_audit_k27judge.py      rc=0  自测：6 通过 / 0 不符
check_cards --selftest      rc=0  自测：159 通过 / 0 不符
check_cards --all           rc=1  PASS 384 · FAIL 271 · N/A 684   ← 与 Cycle 307/308/309 **逐数相同**（既知积压）
```

### ④ 包内容逐件比对（对照 Cycle 309 交付包 `g20261201T041523Z.zip`，md5 `527ffbf8`、54,944,432 B）

| 项 | 值 |
|---|---|
| 件数 | **3502 → 3502** |
| **仅旧有（丢失）** | **0 件** ✅ |
| 仅新有 | **0 件** |
| **md5 不同** | **3 件**（逐件归因，见下） |

| 文件 | 字节 | 归因 |
|---|---|---|
| `06_CONTINUITY/.ops/scripts/rebuild_full.sh` | 55998→**57293** | **+1,295**：本轮 6 处锁 + 11 行机制注释 + zip 调用替换 |
| `06_CONTINUITY/.ops/scripts/repack.sh` | 29740→**29811** | **+71**：7 处 `LC_ALL=C`，每处约 +10 字符 |
| `00_MANIFEST.md` | 270793→270793 | **同大小**、仅哈希值变 ⇒ 自描述清单连带（上面两件的 md5 进了它） |

★★ **`00_SCOPE.md` 未变**（`24334 B`，与上一轮同）⇒ 本轮没有碰边界自述文案。
★★ **4 个产物包 `07_BUNDLES/DIR-{18,19,20,21}_artifacts.zip` 全部未变** ⇒ `P135-48` 的 `-X` 修复**仍然有效**，
本轮没有把它改回去。

### ⑤ 体积

| 项 | 旧（Cycle 309） | 新 | Δ |
|---|---|---|---|
| 整包 | 54,944,432 B | **54,945,008 B** | **+576 B（+0.001%）** |
| 包内文件 | 3502 | **3502** | 0 |
| 包内目录条目 | 724 | **724** | 0 |
| 成员总数 | 4226 | **4226** | 0 |
| 压缩方式 | 3492 Defl + 734 Stored | **3492 Defl + 734 Stored** | 0 |

★ `+576 B` 全部来自两个脚本的源码增长（+1,295 + 71 未压缩，deflate 后 +576），
**不是**结构变化 ⇒ **不得**读成"压缩率变了"。

### ⑥ `unzip -t`

```
unzip -t SGMN_LOOP_full.zip   rc=0   No errors detected in compressed data of SGMN_LOOP_full.zip
```

★ 另：`MANIFEST 校验 OK=3613 FAILED=0`、门A/B/C ✓、`源树审计通过：★ 全部通过`、
`全包 md5 复核：OK=3501 FAILED=0` 均在两次运行中各自打印。

---

## §8 边界（不可外推）

1. ★★★ **不得**读成「包已绝对可复现」。本轮只消除了**顺序**这一族（脚本层 `sort`、glob、
   readdir、归档器走 readdir）。**仍未枚举**：`zip` 版本差异、`find` 的遍历差异、
   `md5sum` 实现、语言包的 collate 表、以及**任何尚未被想到的"内容之外的量"**。
   ★ 本轮的**方法**（逐成员内容 diff → 邻居归纳比较规则 → 隔离副本验机制 → 管线全链验终态）可复用。
2. ★★ **不得**读成「已经找到全部 locale 敏感点」。本轮**只**在 `repack.sh` 与 `rebuild_full.sh`
   两个脚本里普查；`audit_consistency.py`、`check_cards.py`、`scope_boundary.py`、`tree_gate.sh`、
   `blind_copy.sh`、`restore_out.sh`、`sync_check.sh` **没有**做同样的普查。
3. ★★ **`find | sort | zip -@` 的等价性只对"成员集合/内容/大小/目录条目"验证过**；
   它**未**验证：符号链接、空目录、文件名含换行、权限位在 `-@` 模式下的一致性。
   ★ 若将来树里出现这四类，须重新验证。
4. **不得**把 `comm` 的 754 条假缺口读成"曾有真缺口" —— 那是**混 locale 的假红**，
   对照实验证明同 locale 下为 0。
5. **不得**因为 `MANIFEST.md` 改动前后 md5 相同，就说"这轮改动没作用" ——
   它证明的是**当前环境恰好是字节序**，**不是**结构无关。反证见 §6：改前在 `en_US` 下 rc=1。
6. **`00_SCOPE.md` 的 note 文案仍是交付物的一部分**（承 `P135-48` §8-6）：改它就会改包 md5。
7. ★ **本轮未处理、已识别的同族风险**：`cp -f "$ROOT"/.ops/*` 等 9 处 glob 的**展开顺序**
   仍会决定暂存区的**创建顺序**。本轮的 `-@` 修法让它**不再影响包字节**，
   但若将来有地方把「glob 顺序」写进**文本内容**（如 `for f in dir*; do echo >> out.txt`），
   那是**另一个病灶**，本轮未覆盖 ⇒ 另立任务普查。

---

## §9 本轮改动清单

`.ops/scripts/repack.sh`（7 行，全为单点加 `LC_ALL=C`）
- `:197` `:211` `:219` 三处 `| sort` → `| LC_ALL=C sort`
- `:230` `( cd "$ROOT" && for _f in dir[0-9]*_*` → `( export LC_ALL=C; cd "$ROOT" && for _f in dir[0-9]*_*`
- `:271` `:272` 两处 `| sort -u` → `| LC_ALL=C sort -u`
- `:273` `comm -23` → `LC_ALL=C comm -23`

`.ops/scripts/rebuild_full.sh`（**19 插入 / 7 删除**）
- `:174` `sort -o` → `LC_ALL=C sort -o`
- `:297` `:359` `:650` `:651` 四处 `| sort` → `| LC_ALL=C sort`
- `:656` `| sort | comm -23` → `| LC_ALL=C sort | LC_ALL=C comm -23`（另含行内第二处 `sort`）
- **`:619` 的 zip 调用整体替换**为 `find … | LC_ALL=C sort | zip -X -q -@`（+11 行机制注释）