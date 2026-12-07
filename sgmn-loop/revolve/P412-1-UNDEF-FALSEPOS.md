# `P412-1` · `undef_scan.py` 对**真实生产代码**的四类假阳性 —— 含 `Cycle 412` 埋的第三类判定

**判决**：已修**四类**根因（任务行只写了两类，④ 是本轮普查新发现），误报 **27 → 8 个文件**。
`--selftest` **204 → 209 / 0 不符**，5 条新夹具**逐个造红**（5×5 对角，见 §4）。
★★ **验收硬指标达成**：`undef_scan.py` 与 `audit_consistency.py` 两个**自身**文件 `rc=1 → rc=0`。

★★★ **但最重要的产出不是这四类修复，而是 §5：剩下 8 个 `rc=1` 里 6 个是**真缺陷** ——
其中 `R3_clean_memory.py:669` 与 `dir91/R2_task91.py:699` 位于**无 `except` 的路径**上，
以当前形态必然抛 `NameError` ⇒ **这两个文件不可能以当前形态跑成功**。这直接关系到已发布
证据行的有效性，已立为高优先新任务（不在本轮修，一轮一任务）。

---

## 一、四类根因（实证）

| # | 根因 | 为什么旧版必报 | 实证 |
|---|---|---|---|
| ① | 模块级 `except E as name` 的绑定未建模 | 名字是 `ExceptHandler.name` **字符串属性、不是 `Name` 节点**，而收集器只收 `ast.Name` | `undef_scan.py:20`（**自己**）、`audit_consistency.py:702`、`dir31/sweep31.py:14`、`dir92_time.py:4`、`dir83/stageA83.py:99/129/137/145/158` |
| ② | 模块级复合语句内嵌的 `def`/`class` 名未进 `MOD_GLOBAL` | `FunctionDef.name`/`ClassDef.name` 同样是**属性**；且旧版对 `If/Try/For/While/With` 用 `ast.walk` 只收 `ast.Name` 的 `Store/Del` | `parse_formal.py:57 f`（`def f` 在模块级 `for nm in arms:` 内、行 49）、`parse_cpu_results.py:27/34 g`、`make_d25_snippet.py:57/58 g` |
| ③ | **不是假阳性** —— `sgmn_module_keys.py:219` 是**真缺陷** | 见 §5 | 见 §5 |
| ④ | 函数内 `global X` 创立的模块名未收 | `MOD_GLOBAL` 只看 `tree.body`；`global X` + 赋值在**函数体内** | `dir91/probe91_valuetok.py` 的 `R_CLS`/`R_NCLS`（`global` 在 299、赋值 302/303，却在 112/113/268 被读） |

★ 顺带发现的**同族潜伏缺口**（本树零使用，已核）：`ast.AsyncFor`/`ast.AsyncWith` 旧版**不在**那个类型元组里
⇒ 模块级 `async with ... as x:` 的 `x` 收不到。已补进元组（一行，零风险，同根因）。
★ **未补**且**明确记为缺口**：模块级 `match` 的 `case` 绑定走 `MatchAs/MatchStar/MatchMapping.name`
（又是字符串属性）。**本树零 `match` 语句** ⇒ 不写测不到的代码。
★ 另一处**顺手收紧**：旧 `ast.walk` 会钻进嵌套函数体，把那里的局部赋值当成模块级绑定 ⇒ **漏报**。
现在 `stmt_binds` **不下潜** def/lambda/class（只收它们自己的名字）。

## 二、修法：为什么 ① 和 ② 的修法**形态完全不同**

| | 是不是真·模块级绑定 | 修法 |
|---|---|---|
| ② `def`/`class` 名 | **是** —— 模块 `for` 里定义的 `def f` 在整个模块可见 | 直接加进 `MOD_GLOBAL` ✔ |
| ① `except as` 名 | **不是** —— py3 里**出 handler 即删名** | **绝不能**加进 `MOD_GLOBAL`，须**按 handler 体**给可见性 |

★★ **为什么 ① 不能图省事加进 `MOD_GLOBAL`**：它同时是函数的 `BASE` ⇒ 加成全局会让函数里
**真正的越界读被漏报**；而且语义上也不对（块外它确实不存在）。故模块层改写为
**递归下潜 + 携带 `extra`**：

```python
def _mod_walk(node, extra, out):
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, (FunctionDef, AsyncFunctionDef, Lambda, ClassDef)): continue
        if isinstance(ch, _COMP): ...            # 独立作用域（DEF-400-03）
        if isinstance(ch, ast.ExceptHandler):
            _mod_walk(ch, extra | ({ch.name} if ch.name else set()), out)   # ★ 只在体内可见
            continue
        if isinstance(ch, ast.Name) and Load and ch.id not in BASE and ch.id not in extra:
            out.append(...)
        _mod_walk(ch, extra, out)
```

★ ④ 取**过近似**（任何位置的 `global X` ⇒ `X` 算模块名）—— 符合本脚本既定的「宁漏不误」
（门槛的噪声会淹没真信号）。★ `nonlocal` **不**算（那绑定的是外层函数局部名，不是模块名）。

## 三、实测读数（按 `rc`，不数打印行）

| 量 | 修前（`Cycle 412`） | 修后（本轮） |
|---|---|---|
| 全树 `.py` | 808 | 808 |
| `rc=0` 干净 | 772 | **791** |
| `rc=1` 违规 | 27 | **8** |
| `rc=2` 不可判定 | 9 | 9 |
| 消除的假阳性 | — | **19**（①② 共 18 + ④ 1） |

★ **`rc=2` 9 个逐位未变** ⇒ 缩进片段的「不可判定」三态（`P406-1`）**未被本轮触碰**。

## 四、夹具 5 条，**逐个造红**（5×5 对角）

| 夹具 | 断言 | 造红变异 ⇒ 谁红 |
|---|---|---|
| `-UF-12` | 模块级 `except ... as _e` 在 handler **体内**读 ⇒ `rc=0` | A：`extra` 不传 ⇒ **仅** `-UF-12`（208/1） |
| `-UF-13` | `except ... as _e` 在 handler **块外**读 ⇒ 仍须 `rc=1` | B：`except as` 名进 `MOD_GLOBAL`（错修成全局）⇒ **仅** `-UF-13`（208/1） |
| `-UF-14` | 模块级 `for` 内定义的 `def`/`class` 名在模块级使用 ⇒ `rc=0` | C：不收 `.name` ⇒ **仅** `-UF-14`（208/1） |
| `-UF-15` | 模块级 `for` 内的**真**未定义名 ⇒ `rc=1` | D：对五种复合语句整段 `continue` ⇒ **仅** `-UF-15`（208/1） |
| `-UF-16` | 模块名由函数内 `global X` 创立、模块级读 ⇒ `rc=0` | E：删掉 `Global` 收集 ⇒ **仅** `-UF-16`（208/1） |

★★ **为什么每类必须成对**：①的错修有两种 —— 不修（块内误报，`-UF-12` 红）或修成全局
（块外漏报，`-UF-13` 红）。②的错修是「整段复合语句跳过」—— 名字不再误报，但**真未定义名也漏了**
（`-UF-15` 红）。**只有一条夹具时会放过其中一个骗法**（与 `P410-1` 的 `-TH-2/3`、`P406-2` 的
`-UF-9/10` 同一形态：**否定式断言必须与正向事实绑定**）。

★ 另跑 **8 条手工守卫**（临时文件，双向）：`g1` handler 内读 ⇒ 0；`g2` 块外读 ⇒ 1；
`g3` `for` 内 `def` ⇒ 0；`g4` 模块级推导式 ⇒ 0；`g5` 真未定义 ⇒ 1；
`g6` 推导式内真未定义 ⇒ 1（`DEF-400-03` 检出**未退**）；`g7` `if` 内 `class` ⇒ 0；
`g8` handler **之前**读 `_e` ⇒ 1。**8/8 一致**。

## 五、★★★ 剩下 8 个 `rc=1` 的逐条归属

| 文件 | 检出 | 判定 | 依据 |
|---|---|---|---|
| `sgmn_module_keys.py` | `_write_avg_legacy:219 ★绑定前读取 v`（首次绑定 220） | **真缺陷（潜伏死代码）** | 219 在 `else:` 块内（12 空格），220 在 if/else **之后**（8 空格）⇒ `v` 是函数局部名，`key_mode != "ortho"` 分支**必抛 `UnboundLocalError`**。★ 全库 `_write_avg_legacy` **只有定义、无任何调用** ⇒ 潜伏 |
| `R3_clean_memory.py` | `main:669 未定义名 h2ppp` | **真缺陷** | 全文件只有 `h2ppp_ok`（644/646/650/664），**`h2ppp` 从未赋值**；`h3ppp` 有（652）⇒ 疑为 `h2ppp_ok`/`h2ppp` 混用。669 行**无 try/except 包裹** ⇒ 必抛 `NameError` |
| `dir44/probe44.py` | `main:434/435 未定义名 keys` | **真缺陷** | `keys` 全文件仅出现于 docstring(29) 与 434/435，**无任何绑定**（且无 `import *`、无 `globals()`）⇒ `NameError` |
| `dir104/R1_task104.py` | `stage_a:442 未定义名 seeds` | **真缺陷但不可达** | 442 = `s0 = seeds[0] if False else SEEDS[0]`；`seeds` 首次绑定在 **566**（晚于 442）。三元真分支**永不求值**（`if False`）⇒ 今天不炸，翻成 `True` 即炸 |
| `dir91/R2_task91.py` | `stage_a:699 未定义名 l` | **真缺陷** | 699 是 f-string `f"期望={_expect}（= 块数-1；首块无 k_{l,0}）"` —— **`{l,0}` 是元组表达式、`l` 会被求值**；`l` 在 `stage_a`（429 起）内**唯一出现处**。★ 该行在 `try: ... finally:` 中、**无 `except`** ⇒ `NameError` **穿透** |
| `dir128/probes/an128.py` | `<module>:43/47 未定义名 N2` | **真缺陷** | 43 = `N1,P1=nc*n1,nc*n2; p1,p2=e1/N1,e2/N2` —— 解包成 `N1,P1` 却用 `N2`（疑为 `P1` 笔误；第 50 行反而正确用 `P1`）；47 = `rho=N2/N1` 同样 |
| `dir20/_blk_readonly.py` | 17 处（`DEV`/`torch`/`F`…） | **合理**（非缺陷） | 缩进**片段**，靠外部注入 globals；`revolve/DIR-20/` 下那份是同一文件的副本 |
| `revolve/DIR-20/_blk_readonly.py` | 同上（同内容副本） | **合理**（非缺陷） | 同上 |

★★★ **本轮最重要的发现（已立新任务，未在本轮修）**：`R3_clean_memory.py:669` 与
`dir91/R2_task91.py:699` 都在**无 `except` 的路径**上 ⇒ **以当前形态不可能跑成功**。
这必须核查是否影响已发布证据行 —— **不得**用「大概没跑到那里」搪塞。已核到的两条旁证（**不是结论**）：
① `R2_task91.py` 在 `revolve/` 里只被当**常量来源**引用（`DIR-109/DIRECTION_rev109_v10.md:82`
取 `READ_LR = 1e-3`），未见「由该脚本跑出的读数」；
② `R3_clean_memory.py` 在 `revolve/` 里只出现在 `P135-28-ROOT-CENSUS.md:81` 的**根目录普查表**中。

## 六、边界（不得据此宣称什么）

1. ★★★ **本轮只修「误报」，没有能力发现此前被漏报的真缺陷。** 唯一方向性变化是 §1 末尾写的
   「`stmt_binds` 不再下潜嵌套函数」（**减少**漏报）；除此之外检出能力**未增强**。
   ⇒ **不得**把「27 → 8」读成「代码质量提升」或「误报率 = 19/27」这样的统计断言。
2. ★★ **「8 个 `rc=1`」不等于「6 处真缺陷」的完整清单** —— 它只是**这 8 个文件**里的检出。
   剩余 791 个 `rc=0` 文件里仍可能有本工具**看不见**的缺陷（例如本工具不建模的
   属性/`__getattr__`/动态 `exec`/`from x import *`）。
3. ★★ **6 个真缺陷的「真」只到「就 AST 与 Python 名字规则而言成立」**，未逐个实跑复现
   （唯一实跑证据是 §5 里对 `R3`/`R2` 的**可达性**结构分析）。**不得**据此说「这些脚本确定崩过」。
4. ★ **本工具仍不是、也不应成为全树硬闸门**（`repack.sh` 里 `grep -c undef` = 0）。
   `rc=1` 的合法来源包括**片段**（`dir20/_blk_readonly.py` 就是）⇒ 接成全树门会误伤。
5. ★★ **取读数必须用 `rc`**，不要数打印行（`P406-2` 的教训）。
6. ★ **未改任何实验判据、未跑实验、未动 `evidence/table.md`。**
7. ★ **已知未覆盖**：模块级 `match` 的 `case` 绑定（本树零使用）；`from x import *` 的导入名。

## 七、产物

* `.ops/scripts/undef_scan.py` —— `stmt_binds()` 新增（② + 不再下潜嵌套函数）、`Global` 收集（④）、
  `_mod_walk()` 作用域化模块层（①）、`AsyncFor`/`AsyncWith` 补进元组
* `.ops/scripts/check_cards.py` —— `-UF-12..16` 五条夹具（双向，各能造红）+ 标签加 `P412-1`
* 本文 `revolve/P412-1-UNDEF-FALSEPOS.md`
* `decisions/DECISIONS.md` —— 同名决定