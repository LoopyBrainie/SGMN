# P135-51 · 其余脚本的 locale 普查 + 「顺序流进文本」普查 —— **顺序有两条轴，而上一轮只测了一条**

**起点**：`P135-50`（Cycle 310）证明「顺序」在四个层次上（脚本 `sort` → bash glob → cp 创建序 →
readdir → 归档器），但只普查了 `repack.sh` 与 `rebuild_full.sh` 两个脚本。

- 决定：**三百**
- 对象：`.ops/scripts/scope_boundary.py`（2 处）· `.ops/scripts/rebuild_full.sh`（1 处）
- ★★ 结论：**三处潜在缺陷已修**；**五个脚本清白**；**三个我自己的假设被证伪**。

---

## §0 一句话

**「顺序」有两条独立轴，而 `P135-50` 的判决只覆盖了其中一条。**

| 轴 | 来源 | 随什么变 | `P135-50` 能否测到 |
|---|---|---|---|
| **A · locale** | bash `sort`/`ls`/glob/`comm`/`grep [a-z]` | `LC_COLLATE` | ✅ 能（换环境变量即可） |
| **B · readdir** | Python `listdir`/`glob`/`iterdir`/`walk`、未排序 `find`、bash glob | 文件的**创建顺序** | ❌ **不能** |

★★★ **为什么 A 测得到、B 测不到**：`P135-50` 的决定性证据是「同一棵树、只换 `LC_ALL`，
两次打包**逐字节相同**」。但那两次跑在**同一台机、同一个文件系统**上 ⇒ **readdir 序两次天然相同**。
⇒ 那场测试对轴 A 是决定性的，对轴 B **完全无感**。这不是那轮的疏漏，是**测试设计的天花板**。

---

## §1 判据①：7 个脚本 + 闸门实现体的普查表

★ **一个方法学教训先写在前面**：`grep` 计数会**系统性高估**。本 cycle 有**三次**候选缺陷在
读到消费端之后消失（见 §4）。⇒ 表里的每一格都是**读到消费者**之后的判定，不是 grep 计数。

| 脚本 | 轴 A（locale）实况 | 轴 B（readdir）实况 | 判定 |
|---|---|---|---|
| `audit_consistency.py` | **0 处** | 1 处 `_rev.iterdir()`，**已 `sorted()`** | ✓ **清白** |
| `check_cards.py` | **0 处**（20 个 grep 命中 = 注释 + 「glob 后紧跟 sort」） | 0 处**有效**未排序 | ✓ **清白，且注释明写确定性** |
| `scope_boundary.py` | 2 处 `sort`，均为 **Python `sort`（码点序，不吃 locale）** | **5 处**：2 处安全、**2 处已修**、1 处只进失败文案 | ★★ **已修 2 处** |
| `tree_gate.sh` | **0 处**（`git ls-files` 不匹配 `ls `） | 0 处 | ✓ **清白** |
| `tree_census.py`（闸门实现体） | **0 处** | 2 处 `os.walk`，但三处关键排序**全部** `sorted(key=norm_key)` | ✓ **清白（`P135-32` 早已修）** |
| `blind_copy.sh` | **0 处** | 2 处 `find`：`| wc -l` 只计数；`find -type l` 只**计数**逃逸链 | ✓ **清白** |
| `restore_out.sh` | **8 处裸 `sort -u`**（`:113/:141/:143/:146/:148/:172/:178/:292`），2 处已有 `LC_ALL=C`（`:260/:267`） | 0 处 | ⚠ **今天安全，但靠不变量**（见 §5） |
| `sync_check.sh` | **8 处裸 `sort`**，含 `comm -23/-13` 与 `sort -k2`+`join -j 2` | 0 处 | ⚠ **判决安全，但靠不变量**（见 §5） |

★★ **`tree_census.py` 是全项目唯一把这条教训写进代码注释的地方**（`:35`）：
「★ 排序必须在**本进程内**完成：`P135-32` 实测跨主机 `ls|sort|comm` 会因两侧 collation 不同」。
它因此是**唯一**审计「跨主机」这件事的脚本，也因此**唯一**是构造上安全的。

---

## §2 ★★★ 三处确证的潜在缺陷（构造性反证 + 真树不触发）

三处全部**流进包成员的字节**。全部**今天不触发**，全部可被隔离副本**必现**。

### B1 · `scope_boundary.py` `classify()`：候选桶的 walk 序

```python
cands = buckets.get(md5(fbytes[:64]), [])     # ← _put 按 os.walk 序 append
for gsize, rel in cands:                     # ← 首个命中即 return
    if gsize <= size: continue
    if head[:size] == fbytes:
        return "superseded", "是包内 `%s` 的严格前缀…" % rel
```

**隔离副本实测**（`f.txt` = 200×`A`，`g1.txt`/`g2.txt` = 200×`A`+`X`/`Y`）：

```
b1a  pkg listdir = ['g2.txt','g1.txt']  →  note 写「是包内 `g2.txt` 的严格前缀」
b1b  pkg listdir = ['g1.txt','g2.txt']  →  note 写「是包内 `g1.txt` 的严格前缀」
⇒ 两版 00_SCOPE.md ★★★ 不同
```

**真树实测（不触发）**：两个 `superseded` 行的合格候选数 **都是 1**
（`DECISIONS.md`=1、`table.md`=1）⇒ **最大 1 < 2** ⇒ 今天无分岔。

### B2 · `scope_boundary.py` `composition_of()`：**偏序键**

```python
return sorted(c.items(), key=lambda x: -x[1])       # 只按计数降序
```

★ **Python 的 `sort` 是稳定的** ⇒ 计数并列时**保留排序前的顺序**，而那个顺序 =
`paths` = `_rel_paths` = **`os.walk` 序** = readdir 序。

**隔离副本实测**（同目录 `a.log` + `b.py`，`*.log` 与「常规」两类各 1 件 ⇒ 并列）：

```
b2a  framework listdir = ['b.py','a.log']  →  表行「常规」在前、「`*.log`」在后
b2b  framework listdir = ['a.log','b.py']  →  两行互换
⇒ 两版 00_SCOPE.md ★★★ 不同（计数完全相同：1 与 1）
```

**真树实测（不触发）**：`1615 / 1370 / 444 / 4 / 3` ⇒ **无并列**。

★★ **这处比 B1 更值得记**：代码里**明明有 `sorted()`**，读的人会以为已经确定。
「忘了排序」容易查，「排了但键不构成全序」很难查 —— 与 `P135-50` 的「锁了 `sort` 没锁 `comm`」同型。

### A1 · `rebuild_full.sh` `:114`：`01_FRAMEWORK/*` glob → `00_PROVENANCE.md`

```bash
{  …
   for f in "$PKG/01_FRAMEWORK"/*; do            # ← glob，吃 LC_COLLATE
     printf "| `%s` | `%s` | %s |\n" …           # ← 每文件一行 markdown
   done
   …
} > "$PKG/01_FRAMEWORK/00_PROVENANCE.md"        # ← **包成员**
```

**实测（今天不泄漏）**：名集由 `:104-106` 的 3 个 `cp -f` **固定**，且这 4 个名字在
`C` 与 `en_US.UTF-8` 下展开序**完全相同**。

★★ **我的假设在这里被证伪**：我原以为「汉字按拼音排 ⇒ `记`(jì) < `神`(shén) 与字节序相反」。
**实测两者相同** ⇒ glibc 的 `en_US.UTF-8` 对这两个汉字给出与字节序一致的结果；
**拼音序是 `zh_CN` / ICU `zh` 的行为，不是 `en_US` 的**。
⇒ 安全靠的是**名集巧合**：若将来加一个 locale 分岔的名字（`B.md` 与 `a.md`：C 序 `B`(0x42)<`a`(0x61)，
字典序 `a`<`B`），包字节会**静默改变**。

---

## §3 修法（3 处，全部最小改动）

| # | 文件 | 改动 | 性质 |
|---|---|---|---|
| B1 | `scope_boundary.py:220` | `for gsize, rel in cands:` → `for gsize, rel in sorted(cands):` | **补全序**（`rel` 桶内唯一 ⇒ 真全序） |
| B2 | `scope_boundary.py:447` | `key=lambda x: -x[1]` → `key=lambda x: (-x[1], x[0])` | **补平局**（加类别名作次级键） |
| A1 | `rebuild_full.sh:123` | 循环外套 `( export LC_ALL=C … done )` | 照 `P135-50` 在 `repack.sh:230` 的**同一锁法**（子 shell 局部，**不**全局 export） |

★★ **B1 与 B2 的性质不同，必须分开记**：B1 原来**根本没有排序**（遍历 dict-of-list）；
B2 原来**排了但不彻底**（偏序键）。后者更危险。

★ **A1 为什么用子 shell 而不是 `find | LC_ALL=C sort`**：循环体的 `printf` 要写进外层
`{ } > file` 的同一个 stdout，子 shell 能保住这一点；换成 `while read < <(find|sort)` 会改变
`[ -f "$f" ] || continue` 的语义，改动面更大。**最小改动优先。**

---

## §4 ★ 三个我自己的假设被证伪（必须记，否则会误导后续轮次）

| # | 我的假设 | 实测 | 教训 |
|---|---|---|---|
| 1 | 「`en_US.UTF-8` 按拼音排汉字 ⇒ `记`<`神` 与字节序相反」 | **两者相同** | 拼音序是 `zh_CN`/ICU 的行为，不是 `en_US` |
| 2 | 「`check_cards.py` 有 20 处 locale 点、7 处未排序 glob ⇒ 可疑」 | 20 处**全在注释**；未排序 glob **每一个后面都紧跟 `sorted(key=(version,name))`** | **grep 计数 ≠ 缺陷数** |
| 3 | 「`tree_gate.sh` 是闸门、里面有 `find`，最可疑」 | 它**没有** `sort`/`ls`/`comm`；真正的实现体是 `tree_census.py`，**`P135-32` 早已修成 `sorted(key=norm_key)`** | **要查的是实现体，不是门面** |

★★ **第 2、3 条合起来是本轮最该带走的方法学结论**：
`P135-50` 与 `P135-51` 两轮一共出现 **5 次**「候选缺陷在读到消费端后消失」。
⇒ **普查的正确单位不是「敏感调用」，而是「敏感调用到输出字节的那条路径」。**
只看调用点必然高估，只看到输出必然漏掉中间的中和（如 `:174` 的 `LC_ALL=C sort -o`）。

---

## §5 两个「今天安全但不靠构造」的脚本（**未改，记录理由**）

### `sync_check.sh`

```
SNAP 在两台机上各跑一次（各自的 | sort 吃各自 locale）⇒ local.txt / remote.txt 行序不同
但随后两侧都在**本地**重新 sort：awk '{print $2}' | sort ⇒ n_local / n_remote 同 locale ✓
                                  sort -k2           ⇒ l.s / r.s          同 locale ✓
⇒ comm -23/-13 与 join -j 2 都只比**本地重排后**的流 ⇒ 判决安全 ✓
```

**不改的理由**：安全是**真的**，且它靠两条**隐式不变量**——① 每条记录**自带 md5**（排序只动行序，
不动配对）；② **比之前一律本地重排**。两条都没写进注释。
★ **风险形态**：若将来有人为了省事改成「远端已排好，直接 `comm`」，跨主机 collation 立刻变成假缺口
—— 那正是 `tree_census.py:35` 记下的教训，而 `sync_check.sh` **没有记**。

### `restore_out.sh`

`:141` 的 `$TRUTH` 与 `:143` 的右侧**都**用裸 `sort -u` ⇒ **同为环境 locale ⇒ 一致** ✓；
`:260`/`:267` 两侧**都**用 `LC_ALL=C` ⇒ 一致 ✓。
⇒ **没有任何一处 `comm` 跨了 C/环境 边界**。

**不改的理由**：判决安全；8 处裸 `sort` 影响的只是**控制台文案的行序**（`:148` 的
`sort | uniq -c` 输出序、`:172` 的 streams 列表序），不进交付物。
★ **风险形态**：与 `sync_check.sh` 同型 —— 文件内**已经**混用「锁了的」与「没锁的」，
只差有人把某一侧的锁单独加上，就制造出 `P135-50` 那 754 条假缺口的配方。

---

## §6 ★★★ 判据① 决定性：一个**事先声明**的预测，命中了

修完之后，真树今天无并列、无 ≥2 候选 ⇒ **这三处修复对 `00_SCOPE.md` 应当是字节中性的**。
我把这句话当预测写下来，再跑打包验证：

| 项 | 结果 |
|---|---|
| 双跑 rc | **0 / 0**（run2 `✓ 可复现性断言通过`） |
| 整包 md5 | **`2de5e91592265da8e839f936e70e13e3`**（两次相同） |
| 体积 | **54,957,417 B**（+1,031 B） |
| **md5 不同的件** | **3 件**，逐件归因见下 |
| **`00_SCOPE.md`** | **★★★ 相同** —— 预测命中 |

| 文件 | 字节 | 归因 |
|---|---|---|
| `06_CONTINUITY/.ops/scripts/scope_boundary.py` | 43053→**44312** | **+1,259**：B1+B2 两处修复 + 两段理由注释 |
| `06_CONTINUITY/.ops/scripts/rebuild_full.sh` | 57293→**58237** | **+944**：A1 的子 shell 包裹 + 理由注释 |
| `00_MANIFEST.md` | 270875→270875 | **同大小、仅哈希值变** ⇒ 自描述连带（上面两件的 md5 进了它） |

★★★ **这个「预测—命中」比修复本身更有价值**：它同时证明
① 修复对今天**字节中性**（没有偷偷改变行为）；
② 「今天不触发」的判断**是真的**（否则 `00_SCOPE.md` 必变）；
③ 变化**只**来自我改的两个脚本，**无一意外件**。

---

## §7 判据 ③④⑤⑥

### ③ 五项基线（全绿，且与 Cycle 307/308/309/310 **逐数相同**）

```
audit_consistency.py       rc=0  ★ 全部通过
test_audit_counts.py       rc=0  ★ 全部 PASS
test_audit_boundary9.py    rc=0  自测：6 通过 / 0 不符
test_audit_k27judge.py     rc=0  自测：6 通过 / 0 不符
check_cards --selftest     rc=0  自测：159 通过 / 0 不符
check_cards --all          rc=1  PASS 384 · FAIL 271 · N/A 684   ← 既知积压，逐数未变
```

### ③′ 门A/B/C 实跑（用修后的 `scope_boundary.py`）

```
声明 84 件 · 重算 84 件
✓ 门A 通过：声明集合 == 重算集合（名字与 md5 双向一致）
✓ 门B 通过：缺席集合里没有 DIRECTION_*.md / VERDICT*.md
✓ 门C 通过：内容根 3436 件**内容**全在包内（3436/3436）
分类：artifact=3  superseded=2  loop-memory=1  external=78  合计=84      rc=0
```

### ④ 包内容逐件比对（vs Cycle 310 交付包 `g20261201T043901Z.zip` = `3a73ec1d`，54,956,386 B）

| 项 | 值 |
|---|---|
| 件数 | **3503 → 3503** |
| **仅旧有（丢失）** | **0 件** ✅ |
| 仅新有 | **0 件** |
| md5 不同 | **3 件**（上表，全部归因） |

### ⑤ 体积与结构

| 项 | 旧 | 新 | Δ |
|---|---|---|---|
| 整包 | 54,956,386 B | **54,957,417 B** | **+1,031 B（+0.0019%）** |
| 成员总数 | 4227 | **4227** | 0 |
| 非目录 | 3503 | **3503** | 0 |
| 目录条目 | 724 | **724** | 0 |
| 压缩方式 | 3493 Defl + 734 Stored | **3493 Defl + 734 Stored** | 0 |

### ⑥ `unzip -t`

```
rc=0   No errors detected in compressed data of SGMN_LOOP_full.zip.
```

另：`MANIFEST 校验：OK=3615  FAILED=0` · `门C = 3436` · `打包结束（全部校验通过）`。

---

## §8 边界（不可外推）

1. ★★★ **不得**读成「顺序问题已普查完」。本轮的射程是**脚本**；**未查**：`check_cards.py` 的输出
   是否随 readdir 变（它内部排序确定，但 `:4240` 那类未排序列表进的是**诊断探针的控制台**，
   不排除别处还有）；`audit_consistency.py` 的 `sorted()` 全部是**码点序**（不吃 locale），
   但它若与 bash 侧 `sort` 的结果**直接比较**，就会重演 `comm` 的混 collation 病 —— 本轮**未**逐处追这种跨语言比较。
2. ★★ **不得**读成「轴 B 已解决」。本轮只修了 `scope_boundary.py` 的**两处**；
   `os.walk`/`glob` 在 `tree_census.py`（2 处）、`check_cards.py`（多处）里仍然存在，
   它们的**下游**排序使它们安全 —— 这是**逐个读过的结论**，不是「全项目都安全」。
3. ★★ **`sync_check.sh` 与 `restore_out.sh` 判为「安全」依赖两条隐式不变量**
   （记录自带 md5 / 比之前本地重排；`comm` 两侧同 collation）。**任何一处被单边加锁，安全即失效。**
   ⇒ 这两个脚本是**活的脆弱点**，不是「已审计通过」。
4. ★ **A1 的「今天不泄漏」只对当前 4 个文件名成立**。换名/加名即失效，**不得**据此说
   「`00_PROVENANCE.md` 与 locale 无关」。
5. **不得**把 `check_cards --all` 的 `384·271·684` 读成「本轮验证了它」 —— 它四轮逐数相同，
   但那是**同一台机**上的稳定，与轴 B 无关。
6. ★ **本轮没有做的对照**：**没有**把整棵树按打乱的创建顺序重建一遍再打包（3503 件，
   成本高）。⇒ 「真树在轴 B 扰动下包字节不变」**未被证明**；被证明的只有
   「三个已知泄漏点在隔离副本里必现、修后消失、且在真树的**触发条件**上不成立」。
   ★ 这是本轮**最重要的边界**：**我用「条件不成立」代替了「扰动实测」**，两者不等价。
7. **不得**因为 `00_SCOPE.md` 未变就说「本轮改动没作用」 —— 它证明的是**今天不发生**，
   构造性反证见 §2 的隔离副本。

---

## §9 本轮改动清单

`.ops/scripts/scope_boundary.py`（**2 处代码 + 11 行理由注释**）
- `:220`（原 `:213`）`for gsize, rel in cands:` → `for gsize, rel in sorted(cands):`
- `:447`（原 `:435`）`key=lambda x: -x[1]` → `key=lambda x: (-x[1], x[0])`

`.ops/scripts/rebuild_full.sh`（**2 行结构 + 9 行理由注释**）
- `:114` 那个 `for f in "$PKG/01_FRAMEWORK"/*` 循环外包 `( export LC_ALL=C … done )`