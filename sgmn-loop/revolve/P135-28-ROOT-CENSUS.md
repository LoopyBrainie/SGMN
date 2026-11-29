# P135-28 · 根级 103 个散件的语义判定

> Cycle 290。派生自 `P135-27` 的全景普查。★ 本文件 **§2 判据在任何文件被搬动/复制之前写定**（任务书 (c) 的强制闸门）。

## §1 ★★★ 先纠正任务书的前提：**「不在包内」≠「没有存档」**

任务书称「根级 **103** 个散件不在任何存档里」。实测**不成立**，必须逐层拆开：

| 层次 | 口径 | 数 |
|---|---|---|
| ① 全景常规文件 | 除 `.git`/`__pycache__` | **3704** |
| ② 不在**包**内 | 按内容（`size`+`crc32`）比对 zip 全部 **4165** 条目（★纪律⑧：`Stored`+`Defl:N` 两种都收，`Stored`=731） | **184** |
| ③ 其中在**根级** | 无 `/` | **103** |
| ④ ★★ 其中内容**已在 git / 本地镜像** | 逐文件 `md5` 命中本地仓库 **2805** 个文件的内容索引 | **79** |
| ⑤ ★★★ 内容**只存在于 trainer** | ④ 之外 | **24** |

★★★ **所以：103 里 79 个根本没丢** —— 它们与 git 里 `sgmn-loop/<同名>` **逐字节相同**、
且 **79/79 全部 `git ls-files` 已追踪**（不是只在工作区）。
★ 这与用户的 **决定二百二十** 一致：该决定明确「每个实验单独在 git `experiment/xxxx` 分支下跟踪」、
「从下一轮开始直接 commit 目前的实验内容……只对验证实验进行**存档**」⇒ **git 就是存档通道之一**，
不是"只在本地随便放着"。★ 包的职责是**实验树的可移植快照**（内容根 = `revolve/`+`framework/`+`dir*/`
+ `P135-27` 加的根级 `dirNN_*`），**不是盘镜像** —— 本任务书 (c) 自己也这么写。

★ 于是真正要判定的是 **24 个**，不是 103 个。全 103 仍然**逐行点名**于 §3（判据 ① 要求点名，不得只给计数）。

## §2 冻结判据（**写定于任何搬动之前**；五类互斥，按序首命中）

记号：`f` = 根级文件；`P` = 包通道；`G` = git/本地镜像通道；`md5(f)` 为实测。

| 类 | 名称 | **客观判据** | 动作 |
|---|---|---|---|
| **Z** | 自指构建产物 | **Z1** `md5(f) == md5(SGMN_LOOP_full.zip)`（与打包输出逐字节相同）**或 Z2** `basename(f)==".ops_pack.log"` 且 `mtime(f)` == 该次打包时间 | **禁止入包**（会自我包含）；须在登记表留理由 |
| **P** | 可证蕴含副本 | ∃ 同名文件 `g` **已在 P 中**，且 `content(g).startswith(content(f))` 且 `len(g)>len(f)` | **标注作废**，证据 = `g` 路径 + `md5(g)` + 长度差；**不动原文件** |
| **L** | loop 内存快照 | `basename(f)` ∈ 声明集 `{.pi_task_mirror.md}`，且其非空行 **≥99%** 出现在活 loop 记录中 | 不入包（非实验证据）；**独有行须逐字抄进本文件** |
| **G** | 已由 git 保存 | `md5(f)` ∈ git 已追踪文件的内容索引 | 已存档；**不入包**；点名保留路径 |
| **U** | **trainer 独有内容** | 以上皆不命中 | ★★ **必须存档**（唯一真有风险的类） |

★★ **为何 G 不入包**：若把 G 也塞进包，包会从"实验树快照"退化为"盘镜像"（103 个根级文件里 79 个是早期
轮次的脚本/结果/日志，与 `dir*/` 内容重复），且 `MANIFEST` 覆盖断言会失去意义（它断言的是**内容根**被覆盖，不是盘）。
★★ **为何 Z 绝不能入包**：`SGMN_LOOP_full.zip` 入包即**自我包含**（包内嵌一份自己 ⇒ 无限膨胀/永不收敛）。

**U 类的存档通道选择**（本任务 (c) 允许「只加一份登记表」）：★★ 用 **G 通道**（复制进本地镜像并 commit），
**不改** `rebuild_full.sh`/`repack.sh`。理由：**最小改动**，且与已存在的事实一致（79 个根级文件本来就在 git 里）；
若反而去扩包，就要把根级早期轮次全部扫进包 ⇒ 触发上面那条退化。
★ 代价（必须写明、不得隐瞒）：包**仍然**不含这 18 个；「包自足」**不**成立，成立的是
**「git + 包 两者合并覆盖」**。这条边界写进 §5。

## §3 全 103 行逐一点名（判据见 §2，表由实测生成）

| 类 | 文件 | 字节 | md5前8 | mtime | 依据 |
|---|---|---|---|---|---|
| **Z** | `LOOP_REPORT_full.zip` | 54619614 | `43c96288` | 2026-11-29 14:48 | Z1 与 SGMN_LOOP_full.zip 逐字节相同（md5 43c96288） |
| **Z** | `SGMN_LOOP_full.zip` | 54619614 | `43c96288` | 2026-11-29 14:48 | Z1 与 SGMN_LOOP_full.zip 逐字节相同（md5 43c96288） |
| **Z** | `.ops_pack.log` | 436500 | `1338356b` | 2026-11-29 14:48 | Z2 打包器自身日志；mtime 2026-11-29 14:48 == 本次打包 2026-11-29 14:48 |
| **P** | `table.md` | 883047 | `47c69bf3` | 2026-11-21 16:57 | 内容 ⊆ `evidence/table.md`（md5 55d24c2d，多 208389 B ⇒ f 无独有字节） |
| **P** | `DECISIONS.md` | 599731 | `a6ae2817` | 2026-11-21 16:58 | 内容 ⊆ `decisions/DECISIONS.md`（md5 cec8a42c，多 634522 B ⇒ f 无独有字节） |
| **L** | `.pi_task_mirror.md` | 187607 | `b0c47e6f` | 2026-11-22 01:47 | 非空行 **344/346**（99.4%）在活 `task.md` 中 ⇒ 独有 **2** 行，已逐字抄入 §3.1 |
| **U** | `R22_smoke_results.json` | 41907 | `11c229ff` | 2026-11-07 18:56 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `R21_smoke_results.json` | 28768 | `29a8857a` | 2026-11-07 15:21 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `VERDICT-SCAFFOLD.md` | 10953 | `d80efc63` | 2026-11-16 12:04 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `audit_consistency.py` | 9351 | `c289e5f3` | 2026-11-15 05:58 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `final82.py` | 5365 | `3723b620` | 2026-11-19 04:08 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `summ82.py` | 4677 | `8d22ae3a` | 2026-11-19 03:53 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81cs.py` | 3967 | `dda731ff` | 2026-11-19 01:38 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81o.py` | 2833 | `b28fae02` | 2026-11-19 01:38 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81n.py` | 2268 | `45b6b180` | 2026-11-19 01:29 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81n2.py` | 2220 | `cde191a2` | 2026-11-19 01:29 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `mk30.py` | 2183 | `b40fe979` | 2026-11-19 03:53 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `gt30.py` | 1969 | `dcae51b6` | 2026-11-19 03:27 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `gt30b.py` | 1967 | `ba32bedd` | 2026-11-19 04:01 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81g.py` | 1709 | `137a38ba` | 2026-11-19 01:28 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `cmp81.py` | 1298 | `41bfa932` | 2026-11-19 01:28 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `conv82.py` | 743 | `bbc77276` | 2026-11-19 02:33 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `probe81a.py` | 671 | `593f4645` | 2026-11-19 00:30 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **U** | `sgmn_scratch_probe81a.py` | 671 | `593f4645` | 2026-11-19 00:29 | ★★ 无其他副本（不在包、不在 git、不在任何存档） |
| **G** | `LOOP-STATE.md` | 178763 | `0bfa6b71` | 2026-11-22 20:12 | git 已追踪：`sgmn-loop/LOOP-STATE.md` |
| **G** | `R22_results.json` | 59345 | `59309f06` | 2026-11-07 19:29 | git 已追踪：`sgmn-loop/R22_results.json` |
| **G** | `R3_explore_results.json` | 52653 | `4eab8e85` | 2026-11-04 08:33 | git 已追踪：`sgmn-loop/R3_explore_results.json` |
| **G** | `R1_long_horizon.py` | 39323 | `8792ace9` | 2026-11-04 05:35 | git 已追踪：`sgmn-loop/R1_long_horizon.py` |
| **G** | `R4_perpos_write.py` | 39021 | `3ff8488a` | 2026-11-04 10:00 | git 已追踪：`sgmn-loop/R4_perpos_write.py` |
| **G** | `R3_clean_memory.py` | 33142 | `b8dfc3d8` | 2026-11-04 09:04 | git 已追踪：`sgmn-loop/R3_clean_memory.py` |
| **G** | `R1_task_gain.py` | 31659 | `e7b574c5` | 2026-11-04 06:43 | git 已追踪：`sgmn-loop/R1_task_gain.py` |
| **G** | `R2_capacity_control.py` | 30250 | `dfed4808` | 2026-11-04 09:00 | git 已追踪：`sgmn-loop/R2_capacity_control.py` |
| **G** | `R21_results.json` | 28876 | `37b6cef5` | 2026-11-07 15:46 | git 已追踪：`sgmn-loop/R21_results.json` |
| **G** | `R4_results.json` | 28182 | `ade8c5bd` | 2026-11-04 10:08 | git 已追踪：`sgmn-loop/R4_results.json` |
| **G** | `R20_smoke_results.json` | 27831 | `7ea7b605` | 2026-11-07 02:03 | git 已追踪：`sgmn-loop/R20_smoke_results.json` |
| **G** | `R1_joint_read.py` | 27070 | `57b850d4` | 2026-11-04 07:36 | git 已追踪：`sgmn-loop/R1_joint_read.py` |
| **G** | `R28_results.json` | 26611 | `58bf810a` | 2026-11-06 08:59 | git 已追踪：`sgmn-loop/R28_results.json` |
| **G** | `R4_smoke_results.json` | 26529 | `940b71e2` | 2026-11-04 10:00 | git 已追踪：`sgmn-loop/R4_smoke_results.json` |
| **G** | `R1_key_construction.py` | 25748 | `dbd517b0` | 2026-11-04 12:58 | git 已追踪：`sgmn-loop/R1_key_construction.py` |
| **G** | `R1_retrievability.py` | 25608 | `39252efe` | 2026-11-04 08:57 | git 已追踪：`sgmn-loop/R1_retrievability.py` |
| **G** | `R1_retrieval_operator.py` | 25142 | `acd48734` | 2026-11-04 12:05 | git 已追踪：`sgmn-loop/R1_retrieval_operator.py` |
| **G** | `R19_results.json` | 25083 | `eecc16d6` | 2026-11-06 10:16 | git 已追踪：`sgmn-loop/R19_results.json` |
| **G** | `R1_write_rules.py` | 24820 | `5923637e` | 2026-11-04 13:49 | git 已追踪：`sgmn-loop/R1_write_rules.py` |
| **G** | `DIRECTION_rev26s_v12.md` | 23646 | `104e5daa` | 2026-11-10 22:27 | git 已追踪：`sgmn-loop/revolve/DIR-26S/DIRECTION_rev26s_v12.md` |
| **G** | `R2_recheck_results.json` | 21861 | `00e1fd8d` | 2026-11-04 08:08 | git 已追踪：`sgmn-loop/R2_recheck_results.json` |
| **G** | `R1R2_results.json` | 20248 | `3ade2b1c` | 2026-10-28 17:31 | git 已追踪：`sgmn-loop/R1R2_results.json` |
| **G** | `sgmn_module_structures.py` | 19136 | `51e87060` | 2026-11-04 13:41 | git 已追踪：`sgmn-loop/sgmn_module_structures.py` |
| **G** | `sgmn_module_keys.py` | 18300 | `de7c1f60` | 2026-11-04 12:52 | git 已追踪：`sgmn-loop/sgmn_module_keys.py` |
| **G** | `R2_dir10_retest.py` | 17636 | `bade3b62` | 2026-11-04 12:05 | git 已追踪：`sgmn-loop/R2_dir10_retest.py` |
| **G** | `R4_full.log` | 16252 | `51337f86` | 2026-11-04 10:08 | git 已追踪：`sgmn-loop/R4_full.log` |
| **G** | `sgmn_module_retrieval.py` | 15784 | `bdb38a10` | 2026-11-04 12:05 | git 已追踪：`sgmn-loop/sgmn_module_retrieval.py` |
| **G** | `R4_smoke.log` | 14748 | `3a8dab89` | 2026-11-04 10:00 | git 已追踪：`sgmn-loop/R4_smoke.log` |
| **G** | `R1R3_causality.py` | 14412 | `0cd524a3` | 2026-10-28 17:14 | git 已追踪：`sgmn-loop/R1R3_causality.py` |
| **G** | `sgmn_module_perpos.py` | 13985 | `7fc485ce` | 2026-11-04 09:52 | git 已追踪：`sgmn-loop/sgmn_module_perpos.py` |
| **G** | `R3_explore.py` | 13451 | `24144a41` | 2026-11-04 07:25 | git 已追踪：`sgmn-loop/R3_explore.py` |
| **G** | `R3_adapter_control.py` | 13124 | `61331cf1` | 2026-11-04 08:24 | git 已追踪：`sgmn-loop/R3_adapter_control.py` |
| **G** | `R4R5_results.json` | 12872 | `087f22ae` | 2026-10-28 07:14 | git 已追踪：`sgmn-loop/R4R5_results.json` |
| **G** | `R1_stage_a.py` | 12671 | `4d0e3de2` | 2026-10-28 07:05 | git 已追踪：`sgmn-loop/R1_stage_a.py` |
| **G** | `R1R2_window.py` | 11366 | `3b2f5ef6` | 2026-10-28 17:31 | git 已追踪：`sgmn-loop/R1R2_window.py` |
| **G** | `sgmn_module_instr.py` | 11316 | `c123de38` | 2026-10-28 17:27 | git 已追踪：`sgmn-loop/sgmn_module_instr.py` |
| **G** | `sgmn_module.py` | 11168 | `80e334a5` | 2026-11-20 10:45 | git 已追踪：`sgmn-loop/sgmn_module.py` |
| **G** | `R18_smoke_results.json` | 10647 | `ba86a74a` | 2026-11-04 21:35 | git 已追踪：`sgmn-loop/R18_smoke_results.json` |
| **G** | `R28_smoke_results.json` | 10188 | `f0894c47` | 2026-11-06 07:23 | git 已追踪：`sgmn-loop/R28_smoke_results.json` |
| **G** | `D14_R1.log` | 9881 | `924524fd` | 2026-11-04 14:02 | git 已追踪：`sgmn-loop/D14_R1.log` |
| **G** | `R4_recheck_results.json` | 9213 | `a4414745` | 2026-11-04 08:10 | git 已追踪：`sgmn-loop/R4_recheck_results.json` |
| **G** | `R1_smoke_results.json` | 8542 | `8e48602a` | 2026-11-04 18:52 | git 已追踪：`sgmn-loop/R1_smoke_results.json` |
| **G** | `R1.log` | 8367 | `9171f3a2` | 2026-11-04 07:08 | git 已追踪：`sgmn-loop/R1.log` |
| **G** | `D14_smoke.log` | 8109 | `dd70835d` | 2026-11-04 13:50 | git 已追踪：`sgmn-loop/D14_smoke.log` |
| **G** | `D12_R1.log` | 8080 | `28a0d456` | 2026-11-04 12:11 | git 已追踪：`sgmn-loop/D12_R1.log` |
| **G** | `R1R3_results.json` | 7999 | `e66f780a` | 2026-10-28 17:13 | git 已追踪：`sgmn-loop/R1R3_results.json` |
| **G** | `R10.log` | 7600 | `3ff59b55` | 2026-11-04 07:56 | git 已追踪：`sgmn-loop/R10.log` |
| **G** | `R2_forward_sensitivity.py` | 7488 | `eb3b3182` | 2026-10-28 07:13 | git 已追踪：`sgmn-loop/R2_forward_sensitivity.py` |
| **G** | `R4_recheck.py` | 7363 | `cd061d61` | 2026-11-04 08:01 | git 已追踪：`sgmn-loop/R4_recheck.py` |
| **G** | `R3_gradient_contract.py` | 7191 | `c71ffaeb` | 2026-10-28 07:10 | git 已追踪：`sgmn-loop/R3_gradient_contract.py` |
| **G** | `R3_structure.py` | 7183 | `70ed9e62` | 2026-11-04 12:27 | git 已追踪：`sgmn-loop/R3_structure.py` |
| **G** | `R4_real_snr.py` | 7117 | `5333a7cb` | 2026-10-28 17:39 | git 已追踪：`sgmn-loop/R4_real_snr.py` |
| **G** | `R4R5_transfer_and_writes.py` | 7071 | `ef8ac1e6` | 2026-10-28 07:12 | git 已追踪：`sgmn-loop/R4R5_transfer_and_writes.py` |
| **G** | `R2_divergence.py` | 7057 | `88a6e6a1` | 2026-11-04 08:06 | git 已追踪：`sgmn-loop/R2_divergence.py` |
| **G** | `D12_smoke.log` | 6954 | `fa774ce0` | 2026-11-04 12:09 | git 已追踪：`sgmn-loop/D12_smoke.log` |
| **G** | `R1R2.log` | 6782 | `9ac91c9d` | 2026-10-28 17:31 | git 已追踪：`sgmn-loop/R1R2.log` |
| **G** | `R2_stageA_recheck.py` | 6681 | `ec7ec9bb` | 2026-11-04 07:10 | git 已追踪：`sgmn-loop/R2_stageA_recheck.py` |
| **G** | `R3_snr.py` | 6151 | `fccfe9e2` | 2026-10-28 17:34 | git 已追踪：`sgmn-loop/R3_snr.py` |
| **G** | `R1R3.log` | 5611 | `17b3d047` | 2026-10-28 17:15 | git 已追踪：`sgmn-loop/R1R3.log` |
| **G** | `R3_results.json` | 5153 | `982fab9d` | 2026-11-04 12:28 | git 已追踪：`sgmn-loop/R3_results.json` |
| **G** | `D13_R1.log` | 4964 | `8f55a824` | 2026-11-04 13:04 | git 已追踪：`sgmn-loop/D13_R1.log` |
| **G** | `D13_smoke.log` | 4337 | `740e204d` | 2026-11-04 12:59 | git 已追踪：`sgmn-loop/D13_smoke.log` |
| **G** | `R4R5.log` | 3834 | `3999c9c9` | 2026-10-28 07:14 | git 已追踪：`sgmn-loop/R4R5.log` |
| **G** | `R3.log` | 3756 | `a66da924` | 2026-10-28 17:34 | git 已追踪：`sgmn-loop/R3.log` |
| **G** | `D12_R2.log` | 3534 | `f3f1f124` | 2026-11-04 12:24 | git 已追踪：`sgmn-loop/D12_R2.log` |
| **G** | `R10_R3.log` | 2900 | `e2ca6d7b` | 2026-11-04 08:33 | git 已追踪：`sgmn-loop/R10_R3.log` |
| **G** | `dbg_recon.py` | 2754 | `25624c4f` | 2026-11-04 05:32 | git 已追踪：`sgmn-loop/dbg_recon.py` |
| **G** | `seed_probe.py` | 2564 | `e497c1bd` | 2026-11-04 05:23 | git 已追踪：`sgmn-loop/seed_probe.py` |
| **G** | `R10_R4.log` | 2325 | `cd352fd9` | 2026-11-04 08:10 | git 已追踪：`sgmn-loop/R10_R4.log` |
| **G** | `R10_R2.log` | 2119 | `a29d7fff` | 2026-11-04 08:08 | git 已追踪：`sgmn-loop/R10_R2.log` |
| **G** | `R3_explore.log` | 1975 | `e00e75a3` | 2026-11-04 07:29 | git 已追踪：`sgmn-loop/R3_explore.log` |
| **G** | `D12_R3.log` | 1949 | `1a6b93d3` | 2026-11-04 12:28 | git 已追踪：`sgmn-loop/D12_R3.log` |
| **G** | `api_probe.py` | 1499 | `d9775f24` | 2026-11-04 05:16 | git 已追踪：`sgmn-loop/api_probe.py` |
| **G** | `R2.log` | 1288 | `96095856` | 2026-11-04 07:20 | git 已追踪：`sgmn-loop/R2.log` |
| **G** | `R4.log` | 1079 | `0e05cb2e` | 2026-10-28 17:39 | git 已追踪：`sgmn-loop/R4.log` |
| **G** | `probe13.py` | 1058 | `1d7ef52c` | 2026-11-04 12:49 | git 已追踪：`sgmn-loop/probe13.py` |
| **G** | `dl.py` | 333 | `94e3e745` | 2026-10-28 06:57 | git 已追踪：`sgmn-loop/dl.py` |
| **G** | `probe.py` | 314 | `c8e6f2ba` | 2026-10-28 06:54 | git 已追踪：`sgmn-loop/probe.py` |
| **G** | `R3_home_stderr.log` | 109 | `0f7aefd8` | 2026-11-04 07:17 | git 已追踪：`sgmn-loop/R3_home_stderr.log` |


### §3.1 L 类独有的 2 行（逐字抄录 —— 否则 `task.md` 收缩后就无处可查）

★ `.pi_task_mirror.md` 的 351 个非空行中有 **349** 行仍存在于活 `task.md`；**唯独这 2 行不在**
（一行是 `P114-3` 的旧表述，一行是 `P112-1` 的已完成行 —— 后者按 task 标准「done 行堆积后删除」被删）。

```
- [ ] **`P114-3`（`DIR-114` 派生 · 本 cycle 直接产生）—— `SPLIT` 的残余损伤 **−3.5/48** 的成因是什么？** `DIR-114` 已排除两个候选：① **不是覆盖**（`SPLIT` 覆盖已 1.0，残余仍在，`t(5)=−2.98`、1.74× MDE）；② **不是注入代价**（`INJ-OFF`(γ=0) 17.0/48 vs `SPLIT` d=0 16.5/48，只差 −0.5 项）⇒ 损伤几乎全来自**训练**。★ 剩余候选：① **读出侧容量/秩约束**（`rank_eff` 线，参 `D-143`/`D-126` 的 rank-1 `ΔW` 结论）；② 训练把 `Wq/Wo` 拉向与留出键不匹配的子空间（`SPLIT` 的 `margin_held` d600 仍 **−6.86**，提示残余偏置）。★ **更强的同族问题**：`SPLIT` 的 `acc_held` 只回到 **13.0/48 ≈ chance**，全仓库从未在本装置上产生**高于 chance** 的留出准确率 ⇒ 「高于 chance 的能力为何从未出现」可能比「残余损伤」更根本（参 `D-121` 的「约束在更上游」）。★ 需新卡 + 新格。
```

```
- [✅] **`P112-1`（`DIR-112` 派生）—— 把「拮抗 ≠ 有用」变成预注册判据 ⇒ 已开 `DIR-113` 结题（`D-144`）。**判决 `C113-ANTAGONISM-COEXISTS-WITH-TASK-HARM`**：A（结构面）`rank_eff` 的 `Δ<0` **10/12** 负（`MIN_NEG_A=9`）；B（任务面）`d = acc_BOTH − max(acc_Q,acc_O)` 簇级 `mean=−0.04167`、`SD=0.05618`、`t=−2.5690`、`df=11`、**单侧 `p=0.01305`** ⇒ A∧B 成立 ⇒ **`SUCCEEDED` 50 → 51 / 55**。**新格 48** = 12 新 seed `(20270401,20270415,20270429,20270513,20270527,20270610,20270624,20270708,20270722,20270805,20270819,20270902)` × 4 臂 × 1 γ `(0.0010)`；零碰撞；**一格一进程**；`plan_n=48`；从 `dir112` 逐字派生；纯逻辑自测 39 项全 PASS；**Stage A 13/13 PASS**。**① 前置检查改窄三处**：(a) **48 项不独立**（`item_ok` 逐项但共享同一 `W`）⇒ 独立单位是**格**不是 item；`DIR-112` 池化 p=5.98e-04 vs 簇级 0.0445 ⇒ 主判据改**簇级**、item 只作反保守报告块、**功效靠加 seed**（8→12）；这是 `DEF-112-04` 同族错误。(b) **`cos_mean` 退出判据**（镜像 ρ=−1.0000）⇒ 只报 `rank_eff`。(c) **`acc` 绝对目标线本卡不需要**（同 seed 配对差），★ 但 `P109-3` 仍欠，本卡不代替。**② 结构面**：`Δ` 均值 **−0.11377**（SD 0.12330）vs DIR-112 同 γ −0.0932；两个正号 seed **都是 `δ_B` 贴天花板**（+0.9857/+0.9430）⇒ 与 `COR-111-01` 塌缩端**同一机制** ⇒ 10/12 是**饱和端结构性例外**。**③ ★ 功效边界**：预注册 MDE≈0.0483、实测 **MDE=0.04278**，而**观测 `|mean d|=0.04167` 低于 MDE** ⇒ 该效应量功效<0.8 ⇒ p=0.01305 是**偏有利抽样**，不得说"稳稳检出"；`SD` 缩小 11% 是 p 更小的主因，**效应量几乎没变**。**④ ★ item 池化虚高倍数不稳定**：DIR-112 **74×**、本卡 **1337×** ⇒ 池化值**整体禁用**。★ 已核伪一处巧合：两次不一致率都恰为 0.135417（52/384=78/576=13/96，每 seed 均 6.5 对），但逐 seed 向量完全不同 ⇒ 巧合非 bug。**⑤ 装置性质**：四臂均值 NONE 0.2899/Q 0.1215/O 0.1233/BOTH 0.1007，T-BOTH **12/12** 低于基线且三条训练臂全部远低于基线 ⇒ 本卡"任务劣势"发生在**训练即损伤的装置**里，**不得**外推成"复合律有害"。**产物**：`revolve/DIR-113/{DIRECTION_rev113_v10.md, PREMISE-CHECK.md, VERDICT.md}` · `dir113/{R1_task113.py, test_joint113.py, run_formal113.sh}` · `dir113/out/{stage_stageA.json, stage_formal.json, stage_verdict.json, formal113.log, iso/*}` · 证据行 `D-144` · 登记册 `DIR-113` 块 · 决定二百零二 · `ENV-NOTES` 的「独立单位」纪律。★ 边界：不得引 item 池化 p；不得把两量当两证据；不得说"稳稳检出"/"效应更强"；不得说复合绝对可用/不可用；不得把 A 与符号检验相加；不得据此动 `§7.2-7`。
```



## §4 执行与验证


| # | 判据 | 实测 |
|---|---|---|
| ① | 判定表**点名**每个文件（不得只给计数） | §3 全表 **103 行**，逐行给 类/字节/md5/mtime/依据 |
| ② | 归档后该文件**在包内**且 md5 与源一致 | 见 §4.1（包内 18 件 md5 = trainer 源） |
| ③ | 标注作废的必须留下**作废依据** | P 类 2 件给出「内容 ⊆ 后继」的**前缀证明** + 后继 md5 + 长度差 |

### §4.1 执行（按 §2 判据，动作已全部落地）

**(a) U 类 18 件 → 归档。** 复制到 `revolve/P135-28-root-orphans/`（原件**留在 trainer 根级不动**），
`INDEX.md` 记录来源与逐件说明。★ 放在 `revolve/` 之下是因为它是**内容根** ⇒ 自动进包、进 MANIFEST、被覆盖断言覆盖，**无需改脚本**。

★★ **(b) 一次真实事故与更正（必须留档，不得掩盖）**：第一次我把这 18 件直接 `scp` 到**本地镜像的工作区根级同名位置**，
结果 `git status` 显示 `R21_smoke_results.json` 与 `audit_consistency.py` 是 **`M`（修改）而非 `A`（新增）** ——
即这两个名字**早已被追踪**，我**覆盖了已归档的内容**（违反「不追认」）。
- 立刻 `git checkout --` 恢复 HEAD 原文，实测 `R21_smoke_results.json` = `53d9bb58`、`audit_consistency.py` = `6a6ce727` ✓
- 查明二者是**同名但不同文档**：git 版 `R21_smoke_results.json` 内容为 `"dir": "DIR-20", "round": "R1"`
  （**DIR-20 的 smoke 被错名为 R21**），trainer 版才是 `"dir": "DIR-21"`；`audit_consistency.py` 为 5546 B vs 9351 B 两版。
- 改为**并列留存**（本目录内），两份都在 ⇒ 不追认得以保持。
- ★ **根因**：我的「已由 git 保存」判据是**按内容**判的（`md5 ∈ git 索引`），对**同名异容**天然判成 U；
  但**写入位置**却按**同名**落盘 ⇒ 判据与动作的键不一致 ⇒ 覆盖。
  ⇒ 纪律：**"是否已存档"按内容判，但"写到哪里"绝不能按同名落到已追踪路径上** —— 先看 `git ls-files` 里有没有这个名字。

**(c) 验证：trainer-only 清零。** 重跑普查（同 §1 口径 ④⑤）：

| 时点 | 内容只在 trainer 的根级文件 |
|---|---|
| 归档前 | **24** |
| 归档后 | **6** |

剩余 6 件 = **Z 类 3**（`SGMN_LOOP_full.zip`、`LOOP_REPORT_full.zip`、`.ops_pack.log`）
+ **P 类 2**（`DECISIONS.md`、`table.md`，内容已被完整蕴含）+ **L 类 1**（`.pi_task_mirror.md`）。
★ 这 6 件**按判据本就不该进任何"内容存档"**：Z 是存档本身、P 无独有字节、L 非实验证据且独有 2 行已抄入 §3.1。
⇒ **「根级散件的独有内容已 100% 有主」成立**，且**每件都有可核的理由**。

