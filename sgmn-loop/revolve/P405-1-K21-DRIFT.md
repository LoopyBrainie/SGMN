# `P405-1` · `DEF-404-01` 结案：`-REC-31` 的环境依赖已消除

**结论**：`trainer` 的 `dir135/` 根上残留一份**已被取代的旧版** `probe135_env.py`，使 `K21`
在 `trainer` 上**正确地**对 `DIR-135` 判 `FAIL`、而在本地（`git` 检出）判 `PASS`。
**判据没错、本地没错，错的是 `trainer` 的残留。** 归档该残留后两树逐位一致，
`-REC-31` 由**过渡双值**收回**单值**，两树 `--selftest` 均 `189 通过 / 0 不符`。

---

## 一、上一轮的两处结论是错的（先自纠）

`Cycle 404` 的 handoff 写的是「`k11` 读的是卡片正文 ⇒ 同一张卡文件在两树内容不同（镜像漂移）」。
**两处都错**：

1. **纪律编号错**：`-REC-31` 的 per-k 元组是**位置型**的，
   `ks = sorted(REGISTRY)` = `[4, 5, 7, 8, 12, 14, 15, 17, 18, 19, 21, 22, 24]`（13 条），
   元组**下标 10 ⇒ `K21`**，不是 `K11`。★ 位置型元组的槽位**不许当纪律编号读**。
2. **成因错**：`K21` 读的是 `Ctx.py = sorted(self.ddir.glob("*.py"))`（`dir<N>/` 根级 py 文件），
   **不是卡片正文**。它完全不看 `revolve/DIR-N/` 里的任何东西。

⇒ 上一轮据此写下的「镜像漂移（卡片内容不同）」是**误判**；真正的依赖是**文件系统状态**。

## 二、根因（实测）

`--all` 两树签名差 `(PASS −1 / FAIL +1)`、`总槽位`同为 `1430` ⇒ 卡集相同、恰一张卡翻转。
用只读探针 `revolve/DEF-404-01/probe_k21_drift.py` 逐卡印 `k21` 判决、两树 `diff`：

```
108c108
< 135	PASS	DIRECTION_rev135_v11.md      ← 本地
---
> 135	FAIL	DIRECTION_rev135_v11.md      ← trainer
```

`K21` 判据（`.ops/scripts/check_cards.py`）：

```python
bad = [p.name for p in ctx.py if p.name.startswith("probe")]
```

`dir135/` 根级 py 文件，两树对比：

| 树 | `dir135/*.py`（根） |
|---|---|
| 本地（`git` 检出） | `precheck135.py` · `R1_task135.py` · `recompute135.py` |
| `trainer` | 同上 **＋ `probe135_env.py`** ← 残留 |

**两份 `probe135_env.py` 内容不同，因此不是"重复文件"，而是"旧版被留在原地"**：

| 位置 | 大小 | md5 |
|---|---|---|
| `trainer:dir135/probe135_env.py`（根，残留） | `9163 B` | `f49b449ccbcf10ade7e31144eba29170` |
| `trainer:dir135/probes/probe135_env.py` | `9261 B` | `ac5e8ef3001da95e2bcb8a3a948a2eee` |
| 本地 `git:dir135/probes/probe135_env.py` | `9261 B` | `ac5e8ef3001da95e2bcb8a3a948a2eee` ✅ |

`git log --follow` 证实：该脚本在 **`Cycle 355`（commit `15ffcb1`）**被**改写并移入 `probes/`**；
`git ls-files dir135/` 里**只有** `dir135/probes/probe135_env.py`，**没有**根级那份。
⇒ 根级那份是 `Cycle 355` 之前的祖先，移位时**未在 `trainer` 上删除**。

## 三、处置（归档，不删除）

动手前先证**无引用**：`grep -rn "probe135_env" --include=*.py dir135/ .ops/` ⇒ **`0` 个 `.py`**；
仅 `revolve/DIR-135/DIRECTION_rev135_v11.md:170,360` 两处**散文**提及文件名（无路径）。

```
mv -n dir135/probe135_env.py \
      dir135/_stale_restore_copies/probe135_env.py.superseded_c355
```

- 遵守「一切皆留档」：`f49b449c…` 那份**在全仓 `git` 里不存在**，删了就永久丢失；归档保住它。
- `_stale_restore_copies/` **本就在 `repack.sh` 的排除名单里**（"名字即其义"），不影响打包内容。
- `K21` 只 `glob("*.py")` 根级 ⇒ 子目录里的归档件不触发。

## 四、复核（两树都要跑）

| 检查 | 结果 |
|---|---|
| `trainer` 上 `K21`/`DIR-135` | `PASS`（原 `FAIL`） |
| `trainer` `--all` 签名 | 与本地**逐位一致** ⇒ `(440, 274, 716)` · per-k `k21=42` |
| `--selftest` 本地 | **`189 通过 / 0 不符`**，`-REC-31` **单值** |
| `--selftest` `trainer` | **`189 通过 / 0 不符`**，`-REC-31` **单值** |
| `--priority` | `rc=0` |
| `repack` | **`rc=0`** · `⓪b` 通过 · 门C **`3872/3872`** · 打印「打包结束」 |
| `tree_gate` | 绿（严格相等域 12 件逐字节相等） |

★ **「红」是野外观察到的，不是补造的**：`Cycle 404` 那次 `trainer` `188/1` 就是这条漂移造成的
（当时误判为"卡片正文漂移"，只好把 `-REC-31` 暂时放宽成双值）。残留归档后 `189/0`。

## 五、边界（不可外推）

- 本结论只说明 **`DIR-135` 这一处**的残留已清；`trainer` 上 `dir*/` 根级仍有 **`177`** 个
  `probe*.py`，其中 **`42` 张卡**在**两树都**判 `K21` `FAIL`。★ 那 42 条是**既存状态**，
  与本缺陷无关，本轮**未**清理、也**不应**据本报告认为 `K21` 已普遍达标。
- 归档件 `probe135_env.py.superseded_c355` 的内容**未被理解**（只核了 md5 与大小）：
  它是 `Cycle 355` 之前的版本，**不得**据此推断 `Cycle 355` 改了什么、为什么改。
- `K21` 是**形式判据**：它只问"文件名是不是 `probe*` 且在根"，**不判断**该脚本是否真是一次性探查脚本。

## 六、教训（已入 handoff）

1. **本地 `--selftest` 绿 ≠ `trainer` 绿。** 凡钉子扫**树**（而非卡片文本），**两边都要跑**；
   否则闸门会在真实执行环境（`repack` 跑在 `trainer`）里恒红，或在本地假绿。
2. **位置型元组的槽位不许当纪律编号读。** 要编号就 `sorted(REGISTRY)[i]` 显式取。
3. **两树不一致时，先问"哪一侧是残留"**，再问"判据是否错"——本轮判据是对的。