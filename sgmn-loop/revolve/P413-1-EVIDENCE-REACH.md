# `P413-1` · 两个「以当前形态不可能跑成功」的脚本，是否伤及**已发布证据行**

**判决**：**不伤及。** 两个缺陷都**真实存在**（非误报），但**都不在任何已发布证据行的生成路径上**。
逐条判定：文件① = **(C)** 证据来自**另一个脚本**；文件② = **(B)**/**（C）**/**（A）** 三路并存，均有机械证据。
**证据行全部成立，无需标「工具缺陷，不可用」，无需上报用户。**

| # | 文件:行 | 缺陷 | 可达性 | 判定 | 证据是否成立 |
|---|---|---|---|---|---|
| ① | `R3_clean_memory.py:669` | `h2ppp` 未定义（全文件无 Store 绑定/无形参）| ★ **必达**：祖先链 `Call→Expr→FunctionDef(main)→Module`，**无任何 `Try`** | **(C)** | **成立** —— 全部读数在 `R4_results.json` |
| ② | `dir91/R2_task91.py:699` | f-string 里 `{l,0}` 是**元组表达式**，`l` 未定义 | ★ **必达**（`--stage A/all`）：`Try@692 handlers=0`（纯 `finally`）⇒ 穿透 | **(B)** + **(C)** | **成立** —— 见 §2 |

★ **两个缺陷都是"死路"而非"污染"**：它们使脚本**跑不到写产物那一步**，因此**没有能力产出错误读数** ——
这是本次判定能给出「证据成立」的**结构性理由**，不是靠"大概没跑到"。

---

## §1 文件① `R3_clean_memory.py:669` ⇒ **（C）证据来自另一个脚本**

### 1.1 缺陷与可达性（机械）

* `669: res["comparisons"].update({"H2ppp": h2ppp, ...})` —— 全文件 `h2ppp` 的绑定：**无**
  （AST 核：无 `Store`、无形参、无 `except-as`、无 `global` 声明）；只有 `h2ppp_ok`（644/646/650/664）。
* 祖先链：`Name@669 → keyword → Call@697 → Expr@697 → FunctionDef@429|298(main) → Module`
  ⇒ **无 `Try` 祖先** ⇒ `NameError` 直接穿透 `main()`。
* **写产物在更后面**：`673–674` 才 `write_text(... "R3_results.json" ...)`
  ⇒ **该版本永远写不出自己的结果文件**。（★ 这正是它不具污染能力的原因。）

### 1.2 它声称的产物**已失**

* `R3_clean_memory.py:675` 打印 `"DIR-11 R3"` ⇒ 它属 **DIR-11**。
* `evidence/ledger.md:896–899` 的 DIR-11 条目把产物写成
  `revolve/DIR-11/rounds/R3_clean_memory.py` + **`R3_smoke_results.json`**（smoke 版）。
* **机械核**：`revolve/DIR-11/` **整个目录不存在**；`R3_smoke_results.json` **全树零命中**
  ⇒ 与已知归档缺失 `DEF-118-23`（`DIR-01…18` 卡片/产物缺失）**同源**，不是新缺陷。
* ⇒ DIR-11 的 R3 产物**从来没有进入过已发布证据链**（不可核 = 未被引用为读数来源）。

### 1.3 磁盘上的 `R3_results.json` **不是它写的** —— 是 DIR-12 的

| 检验 | `R3_results.json`（磁盘，`Nov 4 20:28`） | `R3_clean_memory.py` 会写什么 |
|---|---|---|
| 顶层键 | `['dir','round','type','n_docs','r','eta','branches']` | `res` 含 `checks` / `comparisons` / `summary_pass` |
| `dir` 字段 | **`"DIR-12"`** | `"DIR-11"` |
| `branches` 键 | 有（结构诊断：`state_pr`/`key_rank`/`sv_top`/`write_fidelity_cos`）| **`branches` 在文件里出现 0 次** |

**产出者锁定**：`R3_structure.py:45–46` 初始化
`res = {"dir": "DIR-12", "round": "R3", "type": "探索性·结构诊断（不进入判据）", "n_docs":…, "r":…, "eta":…, "branches": {}}`，
并在 **`:156` 写 `(HERE / "R3_results.json")`** ⇒ **逐键同构**。
★ mtime 亦一致：`R3_structure.py` = `20:27`，`R3_results.json` = `20:28`（晚 1 分钟）。
★ `REPORT.md:1034–1035` 亦把 `R3_structure.py` + `R3_results.json` 归到 **DIR-12**。

⇒ **根目录存在同名产物冲突**：`R3_clean_memory.py` 与 `R3_structure.py` 都写 `HERE/"R3_results.json"`。
这是**真隐患**（谁后跑谁覆盖），已并入 `P413-2` 的备注。

### 1.4 D-17 的**每一个**数字都在幸存的 `R4_results.json` 里（逐位）

`R4_results.json` 自述 `dir="DIR-11"`、`round="R4"`；`R4_perpos_write.py` **是 `R3_clean_memory.py` 的超集**
（同一批 `K10_pure_full` 干净记忆臂 + 全部的 `H2ppp/H3ppp/H6ppp/K11_vs_base` 键都被它算并落盘）。

| D-17 声称 | `R4_results.json` 实测 | 吻合 |
|---|---|---|
| 因子化+全对齐 **0.0000** | `K3_ideal=0.000000`、`K4_ideal_nowrite=0.000000` | ✓ |
| 全矩阵（容量不受限）**0.0019** | `K6_ideal_full=0.001852` | ✓（四舍五入）|
| $W^0{=}0$ 干净记忆 **0.0056** | `K10_pure_full=0.005556` | ✓ |
| 逐位置写 **0.0093** | `P4_pos_ideal_full=0.009259` | ✓ |
| oracle **+1.5478 nats**（sd 0.9439, **t=+22.00**, p=1.25e-12, **180/180**）| `checks` 内 **原串**：`"配对差 +1.5478（sd 0.9439, t=+22.00, 符号检验 p=1.25e-12, 正向 180/180）"` | ✓ **字符级** |
| 对齐 **+0.0259**, p=**0.0072**, **跨种子不一致** | `H1.mean=0.02592593`、`H1.p_sign=0.00719738`、`H1.consistent=false` | ✓ |

⇒ **判 (C)**：D-17 的证据来自 `R4_perpos_write.py` 的产物，**该文件与产物都在**、可核。
有缺陷的 `R3_clean_memory.py` 只是**同批实验中的一个中间版本**，它的产物从未入库、从未被引用。

---

## §2 文件② `dir91/R2_task91.py:699` ⇒ **（B）+（C）**

### 2.1 缺陷与可达性（机械）

* `699: f"期望={_expect}（= 块数-1；首块无 k_{l,0}）"` —— `{l,0}` 在 f-string 里是**元组表达式 `(l, 0)`**
  ⇒ `l` **会被求值**（不是字面量）。AST 核：全文件名为 `l` 的绑定 **无**（无 `Store`/形参/`except-as`/`global`），
  `l` 的 `Load` 行**只有 699**。
* 祖先链：`Name@699 → keyword → Call@697 → Expr@697 → Try@692 → FunctionDef@429(stage_a) → Module`
* **`Try@692` 是 `handlers=0, orelse=0, finalbody=1`** —— 纯 `try/finally`，**没有 `except`**
  ⇒ `NameError` **不被吞**，穿透 `stage_a` → `main` → `SystemExit(main())` 非零退出。
* 写产物在更后面：`786 ok = stage_a(...)` 之后才 `787 dump(res,"stageA.json")` / `835/896 dump(res,"main.json")`
  ⇒ **该版本在 `--stage A`/`all` 下写不出任何产物**。

### 2.2 但它**根本不承担已发布读数** —— 三条独立理由

**（A）`--stage main` 完全绕过它。** `main()` 的分支是
`785 if a.stage in ("A","all"): stage_a(...)` ⇒ `--stage main`/`scan` **不调用 `stage_a`**，
699 不可达。实证：`dir91/out/main.json` 的 `stageA` **为空（0 条）**，
同时有 `summary`/`verdict_raw`/`arms`（`BASE|/INJ|/MEM|` × 3 seed）
⇒ 正是 `--stage main` 的产物形态。★ 且该次的 `verdict_raw` 自判 **`arm_valid: false`**
（`delta_content_vals=[0.0, 0.0, 0.125]`，`same_sign=false`）⇒ 那次读数**本就被判无效**。

**（B）已发布的 Stage A 结果来自**还没有该段的旧版本**。**
`dir91/out/stageA.json`：`dir="DIR-91"`、`round="R2"`，`stageA` 列表 **19 条** =
`A91-1…8, A91-12, A91-9, A91-10, A91-13, A91-14, A91-11a, A91-11b-guard, A91-11b, A91-16, A91-17, A91-18`。
当前文件同序列是
`…A91-16, A91-17,` **`A91-19, A91-20, A91-21,`** `A91-18`（22 条）。
⇒ **JSON 在 `A91-17` 之后直接是 `A91-18`，缺口恰是 671–710 行新增的三段**（`A91-19`@671、`A91-20`@690、`A91-21`@703）。
★ 数量亦自洽：19 条 − 1 条子守卫（`A91-11b-guard`）= **18**，与 `VERDICT.md` 的「**16/18 PASS**」逐字对上。

**（C）`A91-19/20/21` 那三条读数来自**另一个独立探针**。**
`dir91/CONVENTION-AUDIT.md:129` 写
`[A91-20] pre_nonnull=[]  writes=[599, 599, 599]  expect=599  => PASS`；
`dir91/probe91_guards.py:28–29` 的打印是
`f"[A91-20] pre_nonnull={pre} writes={nw} expect={len(chunks)-1} => {'PASS' if … else 'FAIL'}"`
⇒ **格式逐位同构**（该文件 docstring 自述「只跑新增的三条 Stage A 守卫（A91-19/20/21）」）。
★ `A91-19` 的 `8.5701e-01/8.3878e-01/8.6116e-01`（`CONVENTION-AUDIT.md:126–128`）亦即
`revisions.md:991` 的「相差 84~86%」，同一来源。
★ **该探针无此缺陷**：`undef_scan.py dir91/probe91_guards.py` = `rc=0`；
它只 `import stage_a` 而**从不调用**（`grep -n 'stage_a'` 仅第 7 行的 import）。

### 2.3 全库隔离性（机械普查）

* 导入 `R2_task91` 的文件 **71 个**；其中导入 `stage_a` 的**只有 `dir91/probe91_guards.py` 一个**，
  且**不调用** ⇒ 该 `stage_a` 的调用点**只有 `R2_task91.py:786` 自己**。
* `dir91/probe91_*.py` 里看似"调用 `stage_a(...)`"的 8 个探针（`kpool`/`woform`/`womap`/`lowrank`/`wsinfo`/
  `valread`/`tgtstruct`/`valuetok`）**各自 `def stage_a`**（`grep -c '^def stage_a'` 各 = 1），
  签名为 6 参（`R2_task91.stage_a` 是 5 参）⇒ 是**同名不同物**，与 699 无关。
* 所有以 `R2_task91.py` 为装置的后续证据行都写「**零改动**」/「全部原样调用」，
  且测量层是各自的自定义 `stage_a` 探针（如 `D-103` 的 `dir91/probe91_wstar.py`，
  `undef_scan` = `rc=0`，`A91-26` 由该探针自己定义）。

⇒ **699 的影响范围 = `R2_task91.py --stage A/all` 这一个入口，且它写不出产物。已发布读数全在别处。**

---

## §3 为什么这两个缺陷**不会**污染证据（结构性理由，不是概率）

| 缺陷形态 | 后果 | 为何无害 |
|---|---|---|
| 崩在**写产物之前** | 进程非零退出，`json`/`log` **不落盘** | **没有产物 ⇒ 没有错误读数**。能污染证据的缺陷是"跑完了但算错"，这两个是"跑不完" |
| 已发布产物**另有产出者** | ① `R4_results.json`（`R4_perpos_write.py`）<br>② `stageA.json`（旧版本）+ `probe91_guards.py` | 产出者**都在**，且其输出与已发布读数**逐位/字符级**吻合 |

★ 反过来说：如果这两个脚本**修好之后**重跑，会**覆盖**现在这些产物
（尤其 `R3_clean_memory.py` 会覆盖 DIR-12 的 `R3_results.json`）——**这是 `P413-2` 必须先处理的风险**，
已在 `decisions/DECISIONS.md` 与本轮任务行记明。

---

## §4 边界（不得据此宣称什么）

1. ★★★ **本结论只覆盖"这两个脚本是否是已发布证据的来源"**。它**不是**对全库 8 个 `rc=1` 的
   整体担保，也不覆盖 `P412-1` §5 里其余 4 个真缺陷（`sgmn_module_keys.py`/`dir44/probe44.py`/
   `dir104/R1_task104.py`/`dir128/probes/an128.py`）—— 那 4 个**未在本轮核查可达性**。
2. ★★ **"证据成立"的强度分层**：文件① 达**字符级**（`+1.5478…` 原串命中）；文件② 的 (B) 达
   **序列级**（守卫名顺序逐项对齐）；文件② 的 (A) 达**结构级**（`stageA` 为空 + 分支代码）。
   **不得**把三者混报为同一强度。
3. ★★ **未重跑任何实验**，因此**没有**用"重跑复现"来验证上述任一产物 —— 全部结论基于
   **静态代码结构 + 磁盘产物内容比对**。若日后重跑，判定不得被追认成"当时也跑对了"。
4. ★ **(B) 的"旧版本"是推断而非存档**：`dir91/R2_task91.py` 在 git 里**只有一次归档提交**
   （`e41b508`，2026-11-22），**没有历史版本可比**。故 (B) 的证据是 **JSON 内容里守卫清单的缺口**
   （硬事实），不是 `git diff`（不可得）。★ 任务行原本要求 (B) 给 `git log`/`git show` ——
   **此处客观不可得**，已用更强的内容证据替代并在 §2.2(B) 说明。
5. ★ 未改任何脚本（留给 `P413-2`）、未动 `COVERAGE-v24.md` 状态格、未改 `evidence/table.md` 任何旧行。
6. ★ `dir91/out/stageA.json` 的 mtime（`Nov 23 11:23`）与同一批 `probe91_*.json` 完全一致
   ⇒ 那是**批量恢复/打包的时间戳**，不能当作"运行时刻"证据（故本轮不用 mtime 立论于文件②）。

---

## §5 产物

* 本文 `revolve/P413-1-EVIDENCE-REACH.md`
* `revolve/DIR-91/VERDICT.md` —— **文末追加**一条更正说明（append-only，旧行未改）
* `evidence/ledger.md` —— DIR-11 条目**追加** `- note:` 一行（append-only，旧行未改）
* `decisions/DECISIONS.md` —— 同名决定
* `task.md` —— `P413-1` ✅；`P413-2` 补入"同名产物冲突"与"修好后重跑会覆盖既有产物"两条风险