# P135-35 · `push52.sh` 这个「唯一允许入口」打不通 —— 修传输、不碰守卫

- **派生自**：`P135-32`（Cycle 293）实施时实测暴露。
- **轮次类型**：★ **运维缺陷修复（非实验轮次）** ⇒ 不新增证据行、不动任何判据/阈值/卡片文字。
- **决定**：**决定二百八十六**。
- **改动**：`.ops/scripts/push52.sh`（仅传输层 + 失败提示）、`.ops/ENV-NOTES.md`（运维条目补一条路由要求）。

---

## §1 病灶（实测，不是推断）

`push52.sh` 的最后一行是：

```bash
rsync -a --relative --exclude 'out/' "$@" "${DEST_HOST}:${DEST_ROOT}/"     # DEST_HOST 默认 "trainer"
```

`trainer` 是 `~/.ssh/config` 里的**别名**，其 `ProxyJump bastion` 那条路径**没有源地址绑定**
⇒ 外层一跳正好落进 `DEF-189-01` 的 FlClash 死链路（TUN 策略路由 table 2022 把外网目的地改走已死上游）。

实测症状（Cycle 293）：

```
Connection closed by <bastion> port 22
Connection closed by UNKNOWN port 65535
rsync error: unexplained error (code 255)
```

★★ **这个缺陷的形态比「脚本坏了」严重**：
`push52.sh` 被多份决定 / `ENV-NOTES` 称为「**本地→trainer 的唯一允许入口**」，
而它**打不通**。后果不是「守卫失效」，而是**守卫被迫绕过**：
照文档做事的人撞墙 ⇒ 改用裸 `rsync` ⇒ 而裸 `rsync` **正是** `DEF-52-5` 的成因
（把本地镜像里陈旧的 `dir52/out/*.jsonl` 覆盖到 trainer 的权威输出上，毒化了 4 个正式轮写手持有的 inode）。
⇒ **守卫还在，正门堵了，后门必被走。**

## §2 修复的边界：换门轴，不换门锁

★ 刻意**只改传输层**：

| 改动 | 是否动 |
|---|---|
| `DEST_HOST` 默认值 `trainer` → `trainer.loopybrainie.aws`（**域名**） | ✅ 改 |
| 传输加 `-e "ssh -o ProxyCommand='<SCRIPT_DIR>/tr.sh <域名>' -i ~/.ssh/Training.pem ..."` | ✅ 加 |
| 目的地加 `ec2-user@` | ✅ 加（旧版靠 `Host trainer` 的 `User` 提供，现在绕过了别名） |
| 传输失败时打印 `DEF-189-01` 鉴别指引、`exit 4` | ✅ 加 |
| `out/` 拒收（`case */out/*|*/out`） | ❌ **一字未动** |
| 目录拒收、存在性校验、`exit 3` | ❌ **一字未动** |
| `--relative --exclude 'out/'` | ❌ **保留** |

★ 路由实现**照抄** `tree_gate.sh`（`P135-32` 已按可用路由实现）与 `run_on_trainer.sh`，不另创写法
⇒ 全仓只有**一条**已知可用的传输路由，而不是三条各自演化的近似。

★★ 必须传**域名**：`tr.sh` 内部是 `ssh -b $SRC ... -W "$1:22"`，`$1` 要求**可从 bastion 解析**
⇒ 传裸别名 `trainer` **不行**（bastion 上没有那个别名）。

## §3 判据（任务书给定 ①–⑤）与实测读数

### 判据 ① 具体文件推送成功且远端 md5 一致 —— **通过**

```
$ .ops/scripts/push52.sh .ops/scripts/push52.sh
✔ 已推 1 个文件 → trainer.loopybrainie.aws:/home/ec2-user/sgmn-loop/
  rc=0
  本地 md5 = 086cf132f7da4b680743e335b163a271
  远端 md5 = 086cf132f7da4b680743e335b163a271     ← 逐位一致
```

★ 这是**最终版**（第一条注释改过 IP 写法之后）的复验，不是首次推送的读数。

### 判据 ② `out/` 拒收仍然生效（两条拒收路径各测一次）—— **通过**

★★ 刻意做了**强测**：第一次我用 `dir52/out/DIR52r12_shard0.jsonl`，它被拒了，
但输出**同时**含「不是本地存在的常规文件」⇒ **无法区分**是 `out/` 守卫还是「不存在」生效。
⇒ 改用一个**真实存在**的 `out/` 文件（这才是 `DEF-52-5` 的真实场景）：

```
# ②-a（强）真实存在的 out/ 文件
$ ls -l dir100/out/id_arm.log           → 1914 B（确实存在）
$ .ops/scripts/push52.sh dir100/out/id_arm.log
拒绝: 'dir100/out/id_arm.log' 位于 out/ 之下（out/ 只出不进）
  rc=3          ← ★ 只有 out/ 这一条消息，没有「不存在」⇒ 守卫独立于存在性

# ②-b 目录
$ .ops/scripts/push52.sh dir52
拒绝: 'dir52' 是目录（请列具体文件，避免整目录覆盖）
  rc=3

# ②-c 不存在的文件（守卫的第二道，顺带核）
$ .ops/scripts/push52.sh no_such_file_xyz.txt
拒绝: 'no_such_file_xyz.txt' 不是本地存在的常规文件
  rc=3
```

### 判据 ③ 传输失败时的提示含「先测无关外部 HTTPS」—— **通过**

用不可达域名强制走失败分支（`DEST_HOST=trainer.nonexistent-xyz.invalid`）：

```
channel 0: open failed: connect failed: Name or service not known
Connection closed by UNKNOWN port 65535
rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]
✘ 传输失败。
  ★ 若报 `Connection closed ... port 22` 或 `rsync error: unexplained error (code 255)`：
    很可能是 **DEF-189-01** 复发（…ICMP 不受影响 ⇒ ping 正常，极易误判成 trainer 宕机）。
    ⇒ **先测无关外部 HTTPS**，分清是本机链路还是远端：
        curl -sS -m 8 -o /dev/null -w '%{http_code}\n' https://example.com
      · 它同时也失败 ⇒ 本机代理链路问题，**不是** trainer 宕机；
      · 它成功而本脚本仍失败 ⇒ 再看 bastion 侧，以及 `tr.sh` 的 `SGMN_LAN_SRC`
  rc=4
```

★ 该失败分支打印的**错误签名**与 `DEF-189-01` 的真实形状一致（`Connection closed by UNKNOWN port 65535`
+ `unexplained error (code 255)`），所以这次测的是一个**结构相同**的失败，不只是「随便一个错误」。

### 判据 ④ 不得引入新的全局 git/ssh 配置改动、不得硬编码 IP —— **通过**

```
$ grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}' .ops/scripts/push52.sh
（无输出：零 IP）
$ git status --porcelain | grep -E '\.ssh|gitconfig|/etc/'
（无输出：未触碰任何全局配置）
```

★★ **这里我改过一次自己的稿**：初版注释里把实测报错原文照抄成 `Connection closed by 13.238.13.194 port 22`,
那是一处**硬编码 IP**。虽然它在注释里、不影响行为，但「实例重建会变」这件事对注释同样成立
（一处过期事实比没有更糟）。
⇒ 改为 `Connection closed by <bastion> port 22`，并注明「真实 IP 只在 `tr.sh` 的 `SGMN_BASTION_IP` 默认值里（可被环境变量覆盖）—— 那是**单一出处**」。

### 判据 ⑤ 冻结基线不动 —— **通过**

见 §5（`audit rc=0 ★全部通过`；`--selftest 159/0`；`--all 384/271/684`；边界 **84** 未动；证据行仍 **55**）。

---

## §4 「唯一允许入口」这句话现在还是真的吗（如实回答）

**是真的，而且比以前更真。** 但它成立依赖两个条件，必须写明：

1. ★ **它必须真的能用。** 在此之前它是「文档上唯一、实际上唯一**不能用**的」——
   那种状态比没有入口更危险（见 §1）。本次修复恢复了这一点。
2. ★★ **它是「入口」，不是「闸门」。** `push52.sh` 只保证「**你推的东西**里不会有 `out/`」；
   它**不**保证「trainer 上的 `out/` 没被别的东西动过」。绕过它用裸 `rsync` 仍然可以毒化
   —— 脚本无法从技术上阻止。⇒ 所以 `ENV-NOTES` 那句「不要改回裸别名 / 裸 `rsync`」是**纪律**，
   **不是**被强制执行的判据。

## §5 冻结基线（本轮前后一致）

- `audit_consistency.py` → `rc=0 ★ 全部通过`
- `--selftest` → **159/0**；`--all` → `384/271/684`
- 边界自述 → 合计 **84**（artifact=3 / superseded=2 / loop-memory=1 / external=78，**未动**）
- ★ **证据行：本轮未增、未删、未改任何一行**（本任务为非实验轮次）。
  实测口径（本机直接数）：首格为 `D-n` 的数据行 **60** 行（**57** 粗体 + **3** 早期非粗体格式），
  去重号 **56** 个（`D-25`、`D-32` **各出现两次**）；最大号 **D-161** ⇒ 下一行 **D-162**。
  ★★ **不引用 handoff 里记的 `evidence_rows` = 55** —— 我**定位不到**它的计算方式
  （`grep -n evidence_rows .ops/scripts/audit_consistency.py` 无命中），**无法复现**的数字不得当作读数。
  本判据所依赖的事实只有一条：**这 60 行本轮一个字节都没动**。
- `MANIFEST` 数据行 **3574** / 唯一 **3459** / 总行 **3856**；包内非目录 **3481**
- 根级普通文件 **183**；根级 `CARD_PAT` **12**；下一空 `DIR` 号 **131**

## §6 边界（不可外推）

- ★★ **本轮没有断言守着「路由仍然可用」。** 若某天 `tr.sh` 的 `SGMN_LAN_SRC`（源地址）因 WiFi 重连而变，
  `push52.sh` 会再次**打不通**，而**没有任何闸门会因此报红** —— 只有人真的去推东西时才会发现。
  本次修复的净收益是：**失败时会自报病因**（判据③），而不是**不会失败**。
- ★ **测出的「可用」是特定时刻的事实**，不是路由的性质。`ProxyCommand=tr.sh <域名>` 能通，
  依赖 ① bastion 能解析该域名 ② 本机源地址 `10.29.221.115` 仍然有效 ③ bastion 与 trainer 之间的 VPC 路径正常。
- ★ **不得**由本条外推「所有 `trainer:` 写法都该改成域名」。`run_on_trainer.sh`/`tree_gate.sh` 本来就对；
  剩余仍用裸别名的脚本**各有各的用途**，要逐个实测后再改，不得批量替换。
- ★ 判据② 的强测只证明了「**存在且位于 `out/` 下**」这一种情形被拦。**已实测的相关变体**：

  | 输入 | `out/` 守卫是否触发 | 原因 |
  |---|---|---|
  | `dir100/out/id_arm.log` | ✅ 拦 | `*/out/*` 匹配 |
  | `./dir100/out/id_arm.log` | ✅ 拦 | `*` 匹配 `.` |
  | `dir100/out/../out/id_arm.log` | ✅ 拦 | 字面含 `/out/` |
  | **`dir100/OUT/id_arm.log`** | ✗ **不拦**（只因「不存在」被拒） | `case` 是**字面大小写敏感**匹配 |
  | **`dir100/Out/id_arm.log`** | ✗ **不拦**（同上） | 同上 |

  ⇒ ★★ **实测结论**：`case */out/*` 对**大小写变体**无效。
  但**在当前仓库里这不是可利用的路径** —— 真实输出目录就是小写 `out/`，而 `OUT/`、`Out/` 在 repo 里**不存在**；
  且若将来真出现大写变体，它**仍然会被「不是本地存在的常规文件」拒掉**（只是错因说错）。
  ★ 这是**既有**性质，**非本次引入**，**也未修复**（修它就是改守卫，超出本任务「只改传输」的边界）。
- ★ **符号链接未测**（`push52.sh` 只接受 repo-relative 路径，软链在 repo 内才有的谈；本次未构造该夹具）⇒ **不得外推**为「已排除」。
- ★ **观察到但未处理**：`evidence/table.md` 里 `D-25` 与 `D-32` **各有两行**（去重后 56 个号对应 60 行）。
  这可能是「补充行 / 更正行」的合法写法，也可能是重复号缺陷 —— **本轮没有证据判定是哪一种**，故**不记为缺陷、不新开任务**，仅留在此处供后续轮遇到时优先核。