#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# gen_manifest.sh · **MANIFEST.md 的唯一生成实现**
#
# ★★★ P135-63（Cycle 318 · 面④）：为什么需要这个文件
#
#   症状（实测，`P135-62` §8.10）：同一源树指纹 + 同一 epoch 打出**两个不同 zip** ⇒
#   复现闸门 rc=15；逐成员比对唯一差异 = `03_LEDGERS/MANIFEST.md`。
#
#   成因：`MANIFEST.md` 原本由 `repack.sh` **生成到源树**（`> "$ROOT/MANIFEST.md"`），
#   再由 `rebuild_full.sh` **拷进包**（`cp -f "$ROOT/MANIFEST.md" "$PKG/03_LEDGERS/"`）。
#   ⇒ 只调 `rebuild_full.sh`（不走 `repack.sh`）时，拷进去的是**上一次 repack 的产物**。
#
#   ★ 为什么指纹抓不到它：`rebuild_full.sh` 的 `_SRC_DIGEST` **刻意排除** `MANIFEST.md`
#   （`! -name "MANIFEST.md"`）—— 这排除是**正确的**，否则「生成 MANIFEST」会反过来
#   改变指纹、构成自指。但它与「构建把 MANIFEST 当输入读」撞在一起，形成
#   **对指纹不可见、却在输出里可见**的盲区 ⇒ 同指纹不同字节。
#
#   ★★ 修法：把生成器提成**唯一实现**，让**两条入口都生成**（而不是一条生成、另一条读）。
#   于是「构建读入一件被指纹排除的源树文件」这件事**结构上不再存在**，
#   而不是「被检测出来」—— 后者每加一件就要多一条断言，前者一次清空整类。
#
#   用法： gen_manifest.sh <输出路径>
#   退出码： 0 成功 · 2 参数缺失 · 1 无法进入 ROOT
# ══════════════════════════════════════════════════════════════════════════════
set -u
ROOT=${SGMN_ROOT:-/home/ec2-user/sgmn-loop}
[ "$#" -ge 1 ] || { echo "★★ 用法：gen_manifest.sh <输出路径>" >&2; exit 2; }
DEST=$1

# ★ 内容锚点：必须与 rebuild_full.sh / repack.sh 的同名计算**完全一致**（同式三处）。
#   ★ 必须用 `md5sum < file`（读 stdin）而不是 `md5sum file`：后者把**文件名**写进输出，
#   而文件名是绝对路径 ⇒ 两块盘上用不同 SGMN_ROOT 跑会得到不同锚点。
_SGMN_ANCHOR=$( { md5sum < "$ROOT/evidence/table.md"; md5sum < "$ROOT/decisions/DECISIONS.md"; } 2>/dev/null \
                 | md5sum | cut -c1-12 )
[ -n "$_SGMN_ANCHOR" ] || _SGMN_ANCHOR=表未就绪
export TZ=UTC

cd "$ROOT" || { echo "★★ 无法进入 ROOT=$ROOT ⇒ 不生成" >&2; exit 1; }

{
  # ★ 2026-11-09（DIR-26-N 收口）：原实现把标题与目录**写死**在 DIR-21（"SUCCEEDED = 15/15"）
  #   ⇒ 每多一轮就与台账**不一致**（实测 MANIFEST.md 自 2026-11-07 起停在 DIR-21/15-15）。
  #   改为**从活文档现读**：SUCCEEDED 取 `SUMMARY.md` 的头部，方向目录**按 `revolve/DIR-*` + `dir*` 自动枚举**。
  # ★ DEF-188-01（2026-11-20，Cycle 188 修）：上一版修法用了 `grep -o ... | head -1` ——
  #   那是 `re.search` 首匹配的 shell 写法，而 `SUMMARY.md` 是**追加式**日志 ⇒ `head -1`
  #   **必然是历史上最早的那个快照**（实测读到 `SUCCEEDED = 39 / 39`，真值 `49 / 49`）⇒
  #   过期数字**被烧进交付包里的 MANIFEST.md**（比只在终端打印的 §④ 更严重：没有 ④b 那样的交叉核）。
  #   修法：与 `audit_consistency.py` 的 §④/§④b 一致，**优先读规范标记**，无标记时才退回裸匹配。
  _SUCC=$(grep -o "当前计数：SUCCEEDED = [0-9]* / [0-9]*" "$ROOT/SUMMARY.md" | head -1)
  if [ -z "$_SUCC" ]; then
    _SUCC=$(grep -o "SUCCEEDED = [0-9]* / [0-9]*" "$ROOT/SUMMARY.md" | head -1)   # 兜底（无标记时）
  fi
  _SUCC=${_SUCC#当前计数：}      # 打印时去掉标记前缀，保持 MANIFEST 原格式
  _NDIR=$(ls -d "$ROOT"/revolve/DIR-* 2>/dev/null | wc -l)
  echo "# MANIFEST · SGMN Loop（\`revolve/DIR-*\` 目录 ${_NDIR} 个〔非方向总数〕；${_SUCC:-SUCCEEDED 未读到}）"
  echo
  echo "> 生成：内容锚点 $_SGMN_ANCHOR（= md5(evidence/table.md + decisions/DECISIONS.md) 前 12 位；★ 非打包时刻，打包时刻见源树 .ops/state/build-log.tsv）"
  echo "> 校验：逐文件 md5（\`md5sum -c\`）"
  echo
  echo "## 核心台账"
  find . -maxdepth 2 -name "*.md" -not -path "./.ops*" -not -name "MANIFEST.md" | LC_ALL=C sort | while read -r f; do
    md5sum "$f"
  done
  echo
  echo "## 各方向产物（自动枚举）"
  # ★★★ P135-22（Cycle 286）：原实现是 `for _d in "$ROOT"/revolve/DIR-*` ⇒ **只认以 `DIR-` 开头的子目录**。
  #   实测（`P135-21` §3 + 本轮权威工作区复算）漏 **36** 项，根因两条、都是**结构性**而非陈旧：
  #     G1 `revolve/P*/` 子目录（深度 3，M5 的 `-maxdepth 2` 够不到，旧 M6 的 glob 也不匹配）—— **27** 项
  #     G2 松散的 `revolve/*.txt`（不是 `.md` 故 M5 不收；不在任何被枚举目录里）—— **9** 项（全是 `probe-*.txt`）
  #   ★ 其中 10 份 `probe-{u4,k26}-*.txt` 被多份决定称作「冻结基准/黄金件」，却**一行 md5 都没有**
  #     ⇒ 历轮「逐字节一致」全靠终端手敲 `md5sum`，**没有任何自动机制**事后发现它们被改。
  #   ⇒ 改为**递归整个 `revolve/`**，不再假设子目录名（`DIR-`/`P*`/将来任何名都覆盖），一次关掉 G1+G2。
  echo
  echo "### revolve（递归，不假设子目录名）"
  ( cd "$ROOT" && find ./revolve -type f -not -path "*__pycache__*" -not -path "*.ops/*" | LC_ALL=C sort ) | while read -r f; do
    md5sum "$f"
  done
  for _d in "$ROOT"/dir*; do
    [ -d "$_d" ] || continue
    case "$(basename "$_d")" in __pycache__|.ops) continue ;; esac
    echo
    echo "### $(basename "$_d")"
    ( cd "$ROOT" && find "./${_d#"$ROOT"/}" -type f -not -path "*__pycache__*" -not -path "*.ops/*" | LC_ALL=C sort ) | while read -r f; do
      md5sum "$f"
    done
  done
  # ★★★ P135-27（Cycle 289，决定二百七十七）：**根级 `dirNN_*` 散件**。
  #   上面那个 `for _d in "$ROOT"/dir*` 靠 `[ -d "$_d" ]` 只收目录 ⇒ 这 13 个**根级普通文件**
  #   全部被 `continue` 跳过 ⇒ 它们**从不进 MANIFEST** ⇒ §④ 的 `md5sum -c` 永远覆盖不到
  #   （被人改了也不会红）。★ 路径统一用 `./` 前缀，与 `### revolve`、`### dirNN` 两节
  #   和 §③b 左侧的写法保持一致（那边 `comm` 做的是**路径精确比较**）。
  echo
  echo "### 根级 dirNN_* 散件（不在 revolve/、也不在 dirNN/ 内）"
  ( export LC_ALL=C; cd "$ROOT" && for _f in dir[0-9]*_*; do
      [ -f "$_f" ] || continue
      case "$_f" in *__pycache__*|*.pyc) continue ;; esac
      md5sum "./$_f"
    done )
  echo
  echo "## 证据表与台账"
  md5sum ./evidence/table.md ./evidence/ledger.md
} > "$DEST" || { echo "★★ 写入失败：$DEST" >&2; exit 1; }
[ -s "$DEST" ] || { echo "★★ 生成了空文件：$DEST" >&2; exit 1; }
exit 0
