# `P136-0L` · 预注册 **REV 1.1** —— 追加装置 `B1`/`B2`；`V-L-4` 的阈值与判决表**逐字不动**

**版本**：`REV 1.1`（冻结于 Cycle 369，**早于正式轮**；`Stage A` 在 REV 1.0 下跑过一次，见 §1）
**上一版**：`P136-0L-PREREG.md`（`REV 1.0`，`git d8f73e2`）—— **原文不改，全部留档**
**改动性质**：**只增加装置与一条结构守卫**。`§5` 的 `V-L-4` 阈值 `0.05` 与四格判决表、
`V-L-1`/`V-L-2`/`V-L-5`/`V-L-6`/`V-L-7` 的阈值**一字未改**。

---

## 1. 为什么出 REV 1.1（`Stage A` 抓到的，不是我事后找补）

`REV 1.0` 的 `Stage A` 跑到装置 `B` 时报：

```
RuntimeError: one of the variables needed for gradient computation has been
modified by an inplace operation: [torch.cuda.FloatTensor [896, 896]] is at
version 1; expected version 0 instead.
```

### 1.1 根因（`DEF-136L-001`，结构性）

`s sgmn_module.py:32-34`：

```
def sg(x, drop=False):
    return x if drop else x.detach()
```

`.detach()` **共享存储与版本计数器**（它返回的是同一 storage 的视图）。
`read()`（`sgmn_module.py:71-78`）里：

```
W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
y = (sg(W, drop_sg) @ q.T).T
```

`q` 需要梯度 ⇒ 该 matmul **保存** `sg(W)`（即与 `Wfull` 共享 storage 的视图）以便算 `grad_q`。
而 `write()`（`:96-105`）在**同一次前向**内做 `self.Wfull.copy_(self.Wfull - self.eta * G)`
⇒ `Wfull` 的版本计数 `0 → 1` ⇒ 反向时发现被保存的张量已过期 ⇒ 抛错。

★ 装置 `A` 能跑，**正因为** `write()` 在 `no_write=True` 时提前 `return`，全程不发生 `copy_()`。

### 1.2 由此得到的一条架构事实（本卡副产物，比主判据更硬）

> **在原实现里，阶段②的「写」与「反向传播」是互斥的。**
> Freeze C 的只读阶段②不只是**理想化约束**，它是这份实现**可微的前提**。

★★ 并解释了两件事：
1. `write()` 里 `W = self.Wfull` **没有** `detach`，故 `G` 建立了指向 `Wfull` 的图节点，
   随后的 inplace `copy_()` 把它作废 —— 即使把 `read` 的保存张量问题绕开，`G` 这条也会炸。
2. `P136-0I`/`P136-0J` 之所以「阶段②开写」还跑得动，是因为**它们根本不做反向** ——
   那两台装置只做写、不训读侧。★ 这一点此前**从未写明**，现补记。

### 1.3 披露（不得隐去）

`V-L-2b` 的**预期**（`B1` 必须抛出版本计数错误）是我**在看到该错误之后**写下的 ——
这是不可避免的：被编码的正是那次观察本身。
★ 但因此**不得**把它当作「预测被验证」。它的正当用途只有一个：**回归守卫**
（若某天 `B1` 不再抛错，说明 `sg` 或 `write` 被改过 ⇒ 本卡的全部读数需重测）。
★★ 而 `V-L-4` 的阈值 `0.05`、四格判决表、以及 `V-L-1`/`V-L-2`/`V-L-5`/`V-L-6`/`V-L-7`
**全部保持 `REV 1.0` 原样**，未因这次观察改动任何一处。

---

## 2. 装置改为三台

| 装置 | 阶段② `no_write` | `read()` 的 `sg(W)` | 角色 |
|---|---|---|---|
| **`A`** | `True` | 原样（alias） | stock / v2.4-conformant（**主判据的对照**） |
| **`B1`** | **`False`** | 原样（alias） | **预期抛错** ⇒ `V-L-2b`，证明 §1.1 的结构性阻塞 |
| **`B2`** | **`False`** | **`.clone()`**（唯一改动） | **可跑的开写装置** ⇒ 主判据 `V-L-4` 用它 |

### 2.1 `B2` 的正当性（为什么这仍不是「又一次绕过」）

`DEF-136J-001` 的错在于**测量层替换了被测量的代码路径，却仍自称是原装置**。
本卡把 `B2` **显式登记为一台不同的装置**，并把差异**机械化**：

★★ **`A136L-8`（结构守卫）**：对 `read()` 的复制体与 `sgmn_module.LayerMem.read`
做 **AST 对比**，断言**唯一**差异是 `sg(W, drop_sg)` 后多一个 `.clone()`；
`q`/`c`/`m`/`injection` 的表达式**逐节点相等**。差异不止一处 ⇒ **红**。

★ 且 `B2` 的 `.clone()` **不改变任何数值**（只是复制存储），故 `A` 与 `B2` 的
阶段②前状态仍**逐位相同**（`V-L-7` 继续成立）。

### 2.2 `B1` 的读数形态（预注册）

`B1` 必须**捕获**异常并记录 `(exception_type, 是否含 "modified by an inplace operation")`，
**不得**当成「装置坏了」而中断整卡 —— 它是 `V-L-2b` 的正读数。

---

## 3. 追加判据（`V-L-1`…`V-L-7` **全部不动**）

| 编号 | 判据 | 阈值 |
|---|---|---|
| **`V-L-2b`** | ★ **结构性阻塞可复现** | `B1` 在 `backward()` 处抛 `RuntimeError` 且消息含 `modified by an inplace operation`，3/3 seed |
| **`V-L-8`** | ★ `B2` 的读路径差异**只有** `.clone()` | AST 差异恰 1 处且该处含 `clone`；3/3 结构核对（逐 seed 复算同一断言） |

★ 主判据 `V-L-4` 的比较对改为 **`A` vs `B2`**：`δ_s := acc^{B2}_s − acc^{A}_s`，
阈值 `0.05`、四格判决表**与 `REV 1.0` §5.1 逐字相同**。

### 3.1 装置级护栏（`REV 1.0` §6 的规则不变，补一条）

守卫红（`V-L-1`/`V-L-2`/`V-L-3`/`V-L-7`/`V-L-8`）⇒ **`C136L-DEVICE-BROKEN`**，优先于判决。
★ `V-L-2b` **红不算装置坏** —— 它红意味着 §1.1 的结构事实不再成立，须**新开 revision** 复核。

---

## 4. 判决后的处置（`REV 1.0` §6 逐字沿用，只把 `B` 换成 `B2`）

* `C136L-WRITES-CHANGE-OUTCOME` ⇒ `H136L` 成立，`SUCCEEDED` **+1**。
* `C136L-WRITES-INERT` ⇒ `H136L` 否证，`SUCCEEDED` **不增**；只能说「开写**在 `B2` 这台装置上**
  于结果层面不负重」，**不得**外推到 stock（stock 压根跑不了开写，见 §1.2）。
* `C136L-INCONCLUSIVE` ⇒ 第三态，不记 PASS/FAIL。
* ★★★ **`REV 1.1` 新增的硬边界**：`B2` **本身**就是一台打了补丁的装置
  ⇒ 任何 `B2` 的读数**都不得**读作「stock SGMN 若允许写会怎样」，
  只能说「若把 `sg(W)` 改为 `sg(W).clone()` 并允许写，会怎样」。
  这一点必须写进证据行的边界节。

---

## 5. 其余边界（`REV 1.0` §7 逐字沿用）

`S90` 仅报告 · 不回填 `P136-0I`/`P136-0J` · 不宣称 SGMN 真实训练行为 ·
只测 `use_factorized=False` · 单装置/自然 `η`/三 seed · `acc_train` 不涉泛化 ·
不推修复方案 · `DIR-136` 仍不得开卡。

---

## 6. 复现（同 `REV 1.0`，脚本同一支）

```
/opt/pytorch/bin/python dir136/probes/probe136l_no_write.py --stage-a
/opt/pytorch/bin/python dir136/probes/probe136l_no_write.py --seed 20261028
/opt/pytorch/bin/python dir136/probes/probe136l_no_write.py --seed 20261029
/opt/pytorch/bin/python dir136/probes/probe136l_no_write.py --seed 20261030
/opt/pytorch/bin/python dir136/probes/probe136l_no_write.py --agg
```