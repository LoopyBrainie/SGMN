#!/bin/bash
# DIR-18 · 重建完整交付包（SGMN_LOOP_full.zip / LOOP_REPORT_full.zip / MANIFEST）
#
# ★ 缺陷 D61（2026-11-06）：原脚本的**打包暂存区在 `/tmp/fzp/SGMN_LOOP_PACKAGE`**。
#   `/tmp` 是**容器临时盘** ⇒ 沙箱重建后被清空 ⇒ 脚本只在「暂存区还在」时才有意义：
#   一次沙箱回收后，暂存区只剩本次拷贝的 39 个文件 ⇒ **完整包从 368 个文件缩到 39 个**
#   （且 `01_FRAMEWORK` 等目录**整段丢失**，无任何报错）。
#   ⇒ 修法：① 暂存区改到**持久卷** `/workspace/.pkg/SGMN_LOOP_PACKAGE`；
#           ② 每次**从零重建**暂存区（`rm -rf` 后按固定目录清单重新拷贝）⇒ 脚本**自足、可重复**；
#           ③ 打包后**逐文件 md5 复核**（已有）**并断言文件数下限**（防静默缩水）。
set -u
# ★ 路径可移植（2026-11-07）：原实现硬编码 `/workspace/sgmn-loop` 与 `/workspace/attachments`
#   （旧沙箱布局）⇒ 实验卷上跑不通 ⇒ ⇒ 改为**环境变量优先 + 默认当前工作区/框架目录**。
ROOT=${SGMN_ROOT:-/home/ec2-user/sgmn-loop}
# ★ 2026-11-09（DEF-26P-10）：原默认暂存区硬编码 `/dev/sdf/...`（旧挂载点）。
#   持久卷已改为 `/mnt/sgmn` ⇒ `mkdir -p` 失败（permission denied）⇒ **zip 静默为空**
#   （`SGMN_LOOP_full.zip = B md5=`、复核 `FAILED=1`），而 log 仍打印「结束」。
#   ⇒ 默认改为**由 ROOT 派生**（`<ROOT 的父目录>/.pkg/...`），并对 PKGDIR 显式 `mkdir -p` + 失败即中止。
PKG=${SGMN_PKG:-$(dirname "$ROOT")/.pkg/SGMN_LOOP_PACKAGE}
LOG=$ROOT/.ops_pack.log
ATT=${SGMN_ATT:-$ROOT/framework}
PKGDIR=$(dirname "$PKG")
MIN_FILES_ABS=${MIN_FILES_ABS:-0}   # ★ 相对判据为主（入包 ≥ 源文件数）；绝对下限可选
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# ★★★ P135-45（Cycle 308 · 决定二百九十六）：**中止时不留「看起来正常的」交付包**
#
#   病灶（改前实测，trainer）：
#     · `rm -f` 旧包在 :566、`zip` 生成在 :571 ⇒ **:566 之前有 25 个 `exit` 站点**
#       （全文共 35 个站点、15 个退出码），每一条都把**上一轮**的包留在原名上。
#       实测：注入使 :201 以 rc=7 中止（16:48:40），而 zip 的 md5 与 mtime
#       （06:46:10）**一字未变**、**无任何标记** ⇒ 一份「看起来正常、实际已过期」的交付包。
#     · `:571` 之后还有 9 个失败站点，留下的是**本次新生成、mtime 新鲜、但该次运行未通过**的包。
#       实测：注入使 :674 以 rc=15 中止，zip 的 mtime 是 **16:49:42**（新鲜），
#       而 md5 与上一轮**完全相同**（打包可复现 ⇒ 源树未变即同串字节）。
#       ★★ 于是「md5 对得上」这个最常用的自检手段在此**完全失效** —— 它不能区分
#          「这次跑成功了」与「这次跑失败了但树没变」。唯一可靠量是 mtime，而它恰是新鲜的。
#
#   ⇒ 处置：**EXIT trap 一处覆盖全部站点**。
#     ★ 为什么不是「在 34 个 `exit` 前各加一句 `rm`」：那是 34 次重复，且**以后新增站点必漏**
#       （同族于 `P135-22`「没行 = 永远绿」）。trap **不在**站点清单里 ⇒ **不可能漏掉一个站点**，
#       连脚本没枚举到的路径（`set -u` 触发、被 INT/TERM 打断、bash 自己报错退出）也覆盖。
#     ★ 为什么是「改名存档」而不是「删除」：`repack.sh` §⓪ 会先把旧包快照进 `.ops/archive/`，
#       但**直接**跑本脚本时没有那层保护 ⇒ 删除会丢掉唯一一份完好包，违反用户规则「一切皆留档」。
#       改名两头都满足：**原名不在了**（拿不到、不可能被误用）、**字节还在**（存档带 rc 与时刻）。
#     ★★ 存档名必须以 `.zip` 结尾：`SRC_DIGEST` 的 `find` 用 `! -name "*.zip"` 排除打包产物
#       ⇒ 若叫 `….zip.STALE` 就会**混进源树指纹**，下次打包凭空多一项 ⇒ 假红。
#     ★★ 成功路径必须**完全不受影响**（`P135-31` 判据 (b)）：只有走到最后一行的 `_BUILD_OK=1`
#       才跳过；否则「两次打包同 md5」会被自己打乱。
_BUILD_OK=0
_STALE_DIR=$ROOT/.ops/archive
# ★★★ P135-53（Cycle 313）：**精确例外口** —— 本次中止**证明性地没碰任何产物**时，
#   不得搬走上一轮仍完好的交付包。★ 事由（实测到的、我自己引入的缺陷）：
#   `:108` 的 `SGMN_BUILD_LOG` 自指拦截是 **fail-fast**，在 `rm -rf "$PKG"` 之前就 `exit 16` ⇒
#   此时根级 `SGMN_LOOP_full.zip` 仍是**上一轮的有效包**；而本 trap 的假设（`P135-45`）是
#   「非零退出 ⇒ 本次可能污染了产物」—— 该假设在 fail-fast 路径上**不成立**。
#   实测后果：`SGMN_BUILD_LOG` 写错就把上一轮的包搬进 `.ops/archive/*.stale-rc16-*`
#   ⇒ **配置错误销毁交付包**。
# ★ 纪律：只有**在任何写操作之前**中止的站点才得设此标志，并由它自己承担举证责任。
_ABORT_KEEP_ARTIFACTS=0
_p135_45_abort() {
  _rc=$?
  [ "${_BUILD_OK:-0}" = "1" ] && return 0
  [ "${_ABORT_KEEP_ARTIFACTS:-0}" = "1" ] && { echo "[abort] rc=$_rc 但本次未碰任何产物 ⇒ **保留**既有交付包"; return 0; }
  for _z in "$ROOT/SGMN_LOOP_full.zip" "$ROOT/LOOP_REPORT_full.zip"; do
    [ -f "$_z" ] || continue
    mkdir -p "$_STALE_DIR" 2>/dev/null || true
    _dst="$_STALE_DIR/${_z##*/}"; _dst="${_dst%.zip}.stale-rc${_rc}-$(date -u +%Y%m%dT%H%M%SZ).zip"
    if mv -f "$_z" "$_dst" 2>/dev/null; then
      say "★★ 构建未通过（rc=$_rc）⇒ 包已改名存档，原名不保留：${_dst#$ROOT/}"
    else
      rm -f "$_z" 2>/dev/null || true
      say "★★ 构建未通过（rc=$_rc）⇒ 无法改名存档，已删除原名：${_z#$ROOT/}"
    fi
  done
  return 0
}
trap _p135_45_abort EXIT
# ★ 把 INT/TERM 也接进来：默认行为是「进程直接死」，**EXIT trap 不会跑** ⇒ 会被 Ctrl-C 绕过。
#   改为先 `exit 130/143` ⇒ 触发 EXIT trap ⇒ 同样不留包。退出码保持惯例值（130=SIGINT、143=SIGTERM）。
trap 'exit 130' INT
trap 'exit 143' TERM

# ★★★ P135-31（Cycle 300 · 决定二百八十八）：**确定性生成锚点**
#   病灶：本脚本把 `$(date -u "+%Y-%m-%d %H:%M:%S")` 内嵌进包内文档 ⇒ 每打一次包，
#   包内就有文档内容不同（实测 4 件：01_FRAMEWORK/00_PROVENANCE.md、03_LEDGERS/MANIFEST.md、
#   00_README.md、00_MANIFEST.md）⇒ zip 的 md5 每次不同，**拿不到固定的包指纹**。
#   ⇒ 改为**内容派生**锚点：`md5( evidence/table.md + decisions/DECISIONS.md )` 的前 12 位。
#   ★ 为什么是这两个文件：证据表与决定台账都是 **append-only** ⇒ 同内容必同值，
#     且它们恰是「这个包是哪一版归档」的真实标识，比一个假时间戳有信息量。
#   ★ 为什么不用字面常量：两个脚本各算同一式即可，**没有「两处常量要手工同步」的腐坏面**。
#   ★★ 「这个包是什么时候打的」**没有丢**：它记在**包外**台账 `.ops/state/build-log.tsv`
#     （该目录既不在包内、也不进 MANIFEST ⇒ 写它不会反过来改变包的字节，不自指）。
# ★★ 必须用 `md5sum < file`（**读 stdin**）而不是 `md5sum file`：后者把**文件名**也写进输出，
#   而文件名是 `$ROOT/...` 的**绝对路径** ⇒ 两块盘上用不同 `SGMN_ROOT` 跑，同一内容会得到
#   **不同锚点**（实测：绝对路径得 846bf0e3fa6e，相对路径得 daf76ad5d0ab）⇒ 恰好摧毁
#   「判定两块盘是否同源」这个目的。读 stdin 则只摘要**内容**，与路径无关。
_SGMN_ANCHOR=$( { md5sum < "$ROOT/evidence/table.md"; md5sum < "$ROOT/decisions/DECISIONS.md"; } 2>/dev/null \
                 | md5sum | cut -c1-12 )
[ -n "$_SGMN_ANCHOR" ] || _SGMN_ANCHOR=表未就绪
# ★ TZ 必须固定：`zip -X` 去掉 UT 扩展字段后只剩 **DOS 本地时间** ⇒
#   若不钉住 TZ，同一份内容在不同时区/不同 TZ 下产出不同字节（一个极易漏的第三根因）。
export TZ=UTC

# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P135-53（Cycle 313 · 决定三百〇二）· **fail-fast 段**：解析并校验 `SGMN_BUILD_LOG`
#
# ★ 为何放在这里（`:93` 之后、`rm -rf "$PKG"`（`:98`）之前）：
#   若把校验留在台账那一段（`:758` 附近），一次**配置错误**会先把暂存区清空、花 ~64 s
#   重打包，**然后**才报一个与打包毫无关系的错。参数校验必须在**任何破坏性操作之前**。
# ★★ 自指防护（`§5-5`）：共享台账若落在**源树内**且不在 `.ops/state`/`.ops/archive` 下，
#   它就会被 `find . -type f` 扫进下一次 `_SRC_DIGEST` ⇒
#   **闸门的状态改变了闸门要测的内容**（自指）。必须**硬拦**，不能只写在文档里。
#   ★ 只放行 `.ops/state/` 与 `.ops/archive/` —— 这两个已被指纹计算**显式排除**。
# ★★★ P135-55（Cycle 314）· **默认开启**：`SGMN_BUILD_LOG` 未设时不再「整块跳过」，
#   而是落到一个**计算出的默认路径** `${SGMN_SHARED_ROOT:-$HOME/.sgmn-shared}/build-log.tsv`。
#   ★ 为什么必须默认开启：`P135-53` 造好闸门却把它挂在一个默认不设的变量上 ⇒
#     **日常打包永远不会做跨树比对**（枪造好了没装上）。
#   ★★ 诚实边界：这个默认值**不是跨机的**（本实验只有 trainer 真的打包）。它覆盖的是
#     「源树被删掉重建」与「同机多副本」——前者是最可能真实发生的场景。跨机需**搬台账**，
#     命令记在 `.ops/ENV-NOTES.md`，**不自动执行**（自动 rsync 会引入网络依赖、
#     在对端不可达时制造噪声，与本轮判据③「零假阳性」直接冲突）。
#   ★★★ 默认路径 = **源树解析后路径的父目录** + `/.sgmn-shared/build-log.tsv`，
#     **不是** `$HOME/.sgmn-shared`。这一条是**实测后改的**（Cycle 314 §7.1）：
#     trainer 上源树是 symlink `/home/ec2-user/sgmn-loop → /mnt/sgmn/home/ec2-user/sgmn-loop`
#     ⇒ `/dev/nvme1n1`，而 `$HOME=/home/ec2-user` 在 `/`（`/dev/nvme0n1p1`）——**两个不同设备**。
#     台账放 `$HOME` 的后果：实例重建（`/` 换新）时台账连同历史一起消失，
#     而那时恰恰是「新树用旧内容打包」最需要它的时刻 ⇒ 必须与树**同卷**。
#     ★ 若源树解析不出来（极少）⇒ 退回 `$HOME`，并把来源标成 `default-home` 供审计。
#   ★ 逃生口两个，语义**不同**，都必须留痕：
#     `SGMN_BUILD_LOG=off`（或 `none`）⇒ **完全关闭**跨树比对（回到 P135-53 之前的单树语义）；
#     `SGMN_REPRO_STRICT=0`          ⇒ **不关闭**，检测继续，冲突降级为豁免并打 `[WAIVED vs …]`。
#     合成一个是错的：审计上「关掉检测」与「检测到了但放行」是两件不同的事。
# ★★★ P135-55 §3.3 · **两种失败分开处理**（本轮最重要的设计判断）：
#     用户**显式**把台账指到源树内 ⇒ 配置错误 ⇒ `exit 16` 打死（P135-53 原行为，保留）；
#     **计算出的默认值**落在源树内、或 `$HOME` 未设 ⇒ **环境的意外**，不是用户的错 ⇒
#     **停用 + 一行显式降级**，**不得** `exit 16`（否则一台非常规机器就永远打不了包）。
#     一个由我算出来的默认值，不该有权把别人的构建打死。
# ══════════════════════════════════════════════════════════════════════════════
_SHARED_BL=${SGMN_BUILD_LOG:-}
_shared_w=0
_shared_off=0
_shared_src=explicit
_tag_out=
case "$_SHARED_BL" in
  off|OFF|none|NONE) _SHARED_BL=; _shared_off=1 ;;   # ★ 保留字（不认数字：避免与相对路径歧义）
esac
if [ -z "$_SHARED_BL" ] && [ "$_shared_off" = "0" ]; then
  # ★★ 优先：与源树**同卷**（`dirname(解析后的 ROOT)`）——理由见上方注释与 §3.1。
  _root_dflt=$(readlink -f "$ROOT" 2>/dev/null)
  if [ -n "${_root_dflt:-}" ]; then
    _SHARED_BL="${SGMN_SHARED_ROOT:-$(dirname "$_root_dflt")/.sgmn-shared}/build-log.tsv"
    _shared_src=default-samevol
  elif [ -n "${HOME:-}" ]; then
    _SHARED_BL="${SGMN_SHARED_ROOT:-$HOME/.sgmn-shared}/build-log.tsv"
    _shared_src=default-home
  else
    _shared_src=nohome
  fi
fi
if [ -n "$_SHARED_BL" ]; then
  _ROOT_TAG=${ROOT%/}
  _bl_abs=$(readlink -f "$_SHARED_BL" 2>/dev/null || printf '%s' "$_SHARED_BL")
  _root_abs=$(readlink -f "$ROOT" 2>/dev/null || printf '%s' "$ROOT")
  case "$_bl_abs" in
    "$_root_abs"/.ops/state/*|"$_root_abs"/.ops/archive/*) : ;;   # 放行（指纹已排除）
    "$_root_abs"/*)
      if [ "$_shared_src" = "explicit" ]; then
        say "★★★ 共享台账位于源树内且不在 .ops/state|.ops/archive 下：$_SHARED_BL"
        say "    ⇒ 它会被算进下一次 _SRC_DIGEST（自指：闸门的状态改变闸门要测的内容）"
        say "    ⇒ 拒写。请把 SGMN_BUILD_LOG 指到源树之外，或指到 .ops/state/ 下。"
        say "    ★ 本次未做任何破坏性操作（fail-fast 在 rm -rf 暂存区之前）"
        say "    ★ 故**保留**既有交付包：置 _ABORT_KEEP_ARTIFACTS=1，EXIT trap 不搬走它"
        _ABORT_KEEP_ARTIFACTS=1
        exit 16
      else
        say "★★ 默认共享台账落在源树内：$_SHARED_BL ⇒ **停用**跨树比对（降级，非静默）"
        say "    ★ 不 exit：这是**算出来的默认值**不可用，不是配置错误；不该因此打死构建"
        say "    ★ 若确要启用，显式设 SGMN_SHARED_ROOT 到源树之外"
        _SHARED_BL=
        _shared_src=default-inside-tree
      fi ;;
  esac
fi
if [ -n "$_SHARED_BL" ]; then
  _tag_out=${_ROOT_TAG:-?}
  say "跨树比对已启用：SGMN_BUILD_LOG=$_SHARED_BL（来源=$_shared_src，严格模式=${SGMN_REPRO_STRICT:-1}，0=豁免）"
fi
# ★ 逃生口与降级**都必须留痕**（判据 C3）：静默关闭等于把闸门悄悄拆掉。
if [ "$_shared_off" = "1" ]; then
  say "★★ 跨树比对已关闭（SGMN_BUILD_LOG=off，显式）⇒ 本树语义（P135-53 之前的行为）"
fi
if [ "$_shared_src" = "nohome" ]; then
  say "★★ 跨树比对停用：HOME 未设 ⇒ 无法确定默认台账路径（降级，非静默）"
fi

say "===== 完整包重建（自足版 · 暂存区 $PKG）====="

# —— ⓿ 从零重建暂存区（目录名沿用**原交付包**的布局）——
rm -rf "$PKG"
mkdir -p "$PKGDIR" || { say "★ 致命：暂存区父目录不可建（$PKGDIR）⇒ 中止，不产出空包"; exit 1; }
mkdir -p "$PKG"/{01_FRAMEWORK,02_ROUNDS,03_LEDGERS,04_EVIDENCE,05_LOGS,06_CONTINUITY,07_BUNDLES} || { say "★ 致命：暂存区不可建（$PKG）⇒ 中止，不产出空包"; exit 1; }

# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P135-63（Cycle 318 · 决定三百〇七）：**源树指纹排除集**的唯一定义点
#
#   危险集合 = 「被指纹排除（因为它是生成物）」∩「构建把它当输入读」
#   处在这个交集里的文件：**对指纹不可见、却在输出字节里可见** ⇒ 同指纹不同 md5，
#   而所有基于指纹的诊断（复现闸门）只能报症状、永远报不出成因。
#
#   ★ 为什么必须**只定义一次**：这个数组同时喂给
#     （a）下方的「拷入件不得被排除」守卫，与（b）`_SRC_DIGEST` 的枚举。
#     若两处各写一份 find 谓词，则修改其中一处就会让守卫与被守对象**脱钩** ——
#     那正是本卡处理的缺陷的同一种形态（两份定义静默漂移）。
# ══════════════════════════════════════════════════════════════════════════════
_DIGEST_EXCL=(
  ! -name "MANIFEST.md"
  # ★★★ Cycle 357（决定三百四十八）：**不能写 `! -name "*.zip"`** —— 那个通配把两类
  #   语义相反的东西合成了一类。`$ROOT` 里只存在两种 zip：
  #     · **输入**：`DIR-*_artifacts.zip`（由 `repack.sh:337` 生成，`:439` 拷进包的 `07_BUNDLES/`）
  #     · **输出**：`SGMN_LOOP_full.zip` / `LOOP_REPORT_full.zip`（本就是本脚本的产物）
  #   把**输入**也排掉 = 「生成物」∩「构建输入」非空 ⇒ 它们陈旧时**指纹不变、包字节变**。
  #   ★ 这就是 `P135-63` 病灶在**另一个成员**上的复发；那处只修了 `MANIFEST.md` 一件。
  #   ⇒ 按**名单**排除输出（而不是按扩展名排除所有 zip）⇒ 产物包重新进指纹 ⇒ 交叉集清空。
  ! -name "SGMN_LOOP_full.zip" ! -name "LOOP_REPORT_full.zip"
  ! -path "./.ops_pack.log"
  ! -path "./.ops/state/*" ! -path "./.ops/archive/*"
  ! -path "*__pycache__*" ! -name "*.pyc"
)

# —— ① 01_FRAMEWORK：框架原文与上游附件（含 md5 与来源）——
#   ★ 旧实现指向旧沙箱的 `/workspace/attachments/<hash>/` 子目录 ⇒ 现指向 `$ATT`（= `$ROOT/framework`）的**平铺**文件。
cp -f "$ATT/SGMN_v2.4_架构设计.md" "$PKG/01_FRAMEWORK/" 2>/dev/null
cp -f "$ATT/记忆型LLM双系统.docx"          "$PKG/01_FRAMEWORK/" 2>/dev/null
cp -f "$ATT/神经网络多尺度方程的完整推导：从微观到宏观.txt" "$PKG/01_FRAMEWORK/" 2>/dev/null
{
  echo "# 01_FRAMEWORK · 本 loop 的**唯一框架来源**"
  echo
  echo "> 生成：内容锚点 $_SGMN_ANCHOR（= md5(evidence/table.md + decisions/DECISIONS.md) 前 12 位；★ 非打包时刻，打包时刻见源树 .ops/state/build-log.tsv）"
  echo
  echo "| 文件 | md5 | 说明 |"
  echo "|---|---|---|"
  # ★★ P135-51（Cycle 311）：`01_FRAMEWORK/*` 是 **glob**，展开序吃 `LC_COLLATE`，
  #   这里每个文件输出一行 markdown ⇒ **顺序直接进包成员的字节**（`00_PROVENANCE.md`）。
  #   ★ 实测（Cycle 311）：**今天不泄漏** —— 名集由 `:104-106` 的 3 个 `cp -f` 固定，
  #   且这 4 个名字在 `C` 与 `en_US.UTF-8` 下展开序**相同**（我原本猜「汉字按拼音、
  #   `记`<`神`」是**错的**：glibc 的 `en_US.UTF-8` 对这两个汉字给出与字节序相同的结果，
  #   拼音序是 `zh_CN`/ICU zh 的行为）。
  #   ⇒ 安全靠的是**名集巧合**，不是构造：若将来加一个 locale 分岔的名字（如 `B.md` 与
  #   `a.md`：C 序 `B`(0x42)<`a`(0x61)，字典序 `a`<`B`），包字节会**静默改变**。
  #   故照 `P135-50` 在 `repack.sh:230` 的同一锁法：子 shell 内局部锁，**不**全局 export。
  ( export LC_ALL=C
  for f in "$PKG/01_FRAMEWORK"/*; do
    [ -f "$f" ] || continue
    _bn=$(basename "$f")
    [ "$_bn" = "00_PROVENANCE.md" ] && continue
    _md=$(md5sum "$f" | cut -d' ' -f1)
    if [ "${_bn#SGMN}" != "$_bn" ]; then
      _desc='★ **v2.4 架构设计原文** —— 本 loop 的唯一框架来源（§7.2 派生每个方向的 source）'
    else
      _desc='上游附件（背景材料，非判据来源）'
    fi
    printf "| \`%s\` | \`%s\` | %s |\n" "$_bn" "$_md" "$_desc"
  done )
  echo
  echo "## 语料（不入包，按 md5 复原）"
  echo
  echo "| 文件 | md5 | 来源 |"
  echo "|---|---|---|"
  echo "| \`corpus/train.txt\` | \`$(md5sum "$ROOT/corpus/train.txt" 2>/dev/null | cut -d' ' -f1)\` | \`https://cdn.jsdelivr.net/gh/pytorch/examples@main/word_language_model/data/wikitext-2/\` |"
  echo "| \`corpus/valid.txt\` | \`$(md5sum "$ROOT/corpus/valid.txt" 2>/dev/null | cut -d' ' -f1)\` | 同上 |"
  echo
  echo "> 模型权重同样不入包：\`Qwen/Qwen2.5-0.5B-Instruct\`（float32，md5 见卡片）。"
} > "$PKG/01_FRAMEWORK/00_PROVENANCE.md"

# —— ② 单遍归档：**工作区的每个文件都进包一次**（按类别分流）——
#    ★ 2026-11-07：原实现只扫 `revolve/`（旧沙箱布局）⇒ 恢复后的工作区里
#      DIR-15…DIR-18 在**顶层**（`dir15/`…`dir18/`）⇒ 会被**漏掉** ⇒
#      ⇒ 改为扫**全部内容根**（`revolve` + `dir15…dir20` + `framework`）。
#    ★ 保证「不漏文件」：最后会断言「入包文件数 == 源文件数」。
SRC_LIST=$(mktemp)
: > "$SRC_LIST"
# ★ 2026-11-09（DIR-26-N 收口）：内容根补上 dir21…dir26n —— 原列表停在 dir20 ⇒
#   DIR-21…DIR-26-N 的**脚本与结果 JSON 全部漏包**（卡片与裁决在 revolve/ 下，故被扫到）。
# ★ 2026-11-09（DIR-26-P 收口，DEF-26P-9）：原实现是**手写目录白名单**，停在 dir26n
#   ⇒ DIR-26-O（dir26o/）与 DIR-26-P（dir26p/）的**脚本与结果 JSON 全部漏包**
#   （卡片与裁决在 revolve/ 下，故被扫到 ⇒ 「入包数 == 源数」的断言**照不出来**）。
#   ⇒ 改为**通配内容根**：`dir*` 自动覆盖现在与将来的所有方向目录，杜绝手写白名单漂移。
for _d in revolve framework $(cd "$ROOT" && ls -d dir* 2>/dev/null); do
  [ -d "$ROOT/$_d" ] || continue
  find "$ROOT/$_d" -type f ! -path "*__pycache__*" ! -name "*.pyc" >> "$SRC_LIST"
done
# ★★★ P135-27（Cycle 289，决定二百七十七）：**根级 `dirNN_*` 散件**（13 个）。
#   上面的循环靠 `[ -d "$ROOT/$_d" ]` 判定 ⇒ **只收目录**。而这 13 个是**根级普通文件**
#   （`dir21_probe21b.json`、`dir92_{feas,…,time3}.py`），既不属 `revolve/`、也不在 `dirNN/` 内
#   ⇒ 内容根（`revolve framework dir*`）**一个都不覆盖** ⇒ 从不入包、也从不进 MANIFEST
#   ⇒ `md5sum -c` 永远覆盖不到它们（改坏了也不会红）。实测其中 4 个在 Cycle 288 之前
#   **任何存档里都没有**（git ✗ / 包内 ✗ / MANIFEST ✗）⇒ 只在 trainer 持久卷一份。
#   ★★★ 为什么**不** `mv` 进对应 `dirNN/`（归位不可行的实测依据）：
#     `dir92_time{,2,3}.py` 以 `dir90/out/*.json` 形式**根相对**取数 ⇒ 移进 `dir92/` 即断；
#     而要让它不断就得**改写已归档的脚本** ⇒ 与「不追认」直接冲突 ⇒ 只能让内容根覆盖根级。
#     （另 5 个 `dir92_premeasure*` 用的是**绝对**路径，移动不破；其余 6 个无路径引用。
#      13 个在 `dirNN/` 内**都没有**同名副本 ⇒ 它们是原件、不是副本。）
#   ★ 为什么只收 `dir[0-9]*_*` 而不收「根级全部文件」：根级 183 个普通文件里有 120 个不在包内，
#     但绝大多数**不该**进包 —— 构建产物（`SGMN_LOOP_full.zip` 等，收进去会**自引用**）、
#     已被 `dirNN/`/`revolve/` 取代的陈旧副本、一次性日志 ⇒ 内容根只扩到这个**窄模式**。
#   ★ 判据与上面循环同口径：`-f`（普通文件）+ 排除 pycache。
for _f in "$ROOT"/dir[0-9]*_*; do
  [ -f "$_f" ] || continue
  case "$_f" in *__pycache__*|*.pyc) continue ;; esac
  printf '%s\n' "$_f" >> "$SRC_LIST"
done
LC_ALL=C sort -o "$SRC_LIST" "$SRC_LIST"
N_SRC=$(wc -l < "$SRC_LIST")
say "源文件数（全部内容根）= $N_SRC"
while IFS= read -r f; do
  rel=${f#"$ROOT/"}
  nm=$(basename "$f")
  case "$nm" in
    *.log|*.out|*.txt)                     cat=05_LOGS ;;
    *.py)                                  cat=02_ROUNDS ;;
    *.md)                                  cat=04_EVIDENCE ;;
    *.json)                                cat=04_EVIDENCE ;;
    *)                                     cat=04_EVIDENCE ;;
  esac
  # 深度 > 2 的文件统一归到 02_ROUNDS（脚本与结果的子目录）
  d=$(dirname "$rel")
  if [ "$(echo "$d" | tr -cd '/' | wc -c)" -gt 2 ]; then cat=02_ROUNDS; fi
  mkdir -p "$PKG/$cat/$(dirname "$rel")"
  cp -f "$f" "$PKG/$cat/$rel" || { say "★★ 入包复制失败：$rel ⇒ 中止"; exit 7; }
done < "$SRC_LIST"

# —— ③ 03_LEDGERS：台账与报告 ——
cp -f "$ROOT/evidence/table.md"  "$PKG/03_LEDGERS/evidence_table.md"
cp -f "$ROOT/evidence/ledger.md" "$PKG/03_LEDGERS/evidence_ledger.md"
cp -f "$ROOT/DIRECTION-REGISTER.md" "$PKG/03_LEDGERS/DIRECTION-REGISTER.md"
cp -f "$ROOT/LOOP-MECHANISM.md"     "$PKG/03_LEDGERS/LOOP-MECHANISM.md"
cp -f "$ROOT/revisions.md"          "$PKG/03_LEDGERS/revisions.md"
# ★ DEF-91-34（Cycle 156）：COVERAGE-v24.md 是**终止条件的操作化载体**，
#   自 Cycle 140 引入起 rebuild_full.sh 从未收录 ⇒ 覆盖矩阵一直**不在包内**。补齐。
cp -f "$ROOT/COVERAGE-v24.md"        "$PKG/03_LEDGERS/COVERAGE-v24.md" \
  || { say "★★ COVERAGE-v24.md 入包失败 ⇒ 中止（终止判据依赖它）"; exit 7; }
# ★ DEF-26P-10（补）：台账是交付物，复制失败不得静默吞掉
# ★★★ P135-63（Cycle 318 · 决定三百〇七）：这里**不再 cp**，改为**就地生成**。
#   病灶（实测）：`MANIFEST.md` 由 `repack.sh` 生成到**源树**，本脚本只把它拷进包 ⇒
#   不走 `repack.sh` 而直接调本脚本时，拷进去的是**上一次 repack 的产物**。
#   而 `_SRC_DIGEST`（:833）**刻意排除** `MANIFEST.md` 以避自指 ⇒ 这份陈旧
#   **对指纹不可见、却在输出字节里可见** ⇒ 同指纹打出不同 zip（复现闸门 rc=15）。
#   ★ 为什么是「生成」而不是「加一条新鲜度断言」：断言只能覆盖到它被写下的那几件，
#     每加一件就多一条维护；生成则把「读入被指纹排除的源树文件」这条路**整类消掉**。
bash "$ROOT/.ops/scripts/gen_manifest.sh" "$PKG/03_LEDGERS/MANIFEST.md" \
  || { say "★★ MANIFEST.md 生成入包失败 ⇒ 中止"; exit 7; }
cp -f "$ROOT/SUMMARY.md"            "$PKG/03_LEDGERS/SUMMARY.md"  || { say "★★ SUMMARY.md 入包失败 ⇒ 中止"; exit 7; }
# ★ P130-1（Cycle 243）：`CARD-CHECKLIST.md`（开卡清单）是**治理文件** —— 它是纪律的唯一归档地
#   （`handoff.md` 每轮被覆盖，规则只写在那里会随之丢失）。它不在 ② 的内容根
#   （只有 revolve/framework/dir*）⇒ 与 COVERAGE-v24.md 同类，必须显式拷入，否则静默缺席归档。
cp -f "$ROOT/CARD-CHECKLIST.md"      "$PKG/03_LEDGERS/CARD-CHECKLIST.md" \
  || { say "★★ CARD-CHECKLIST.md 入包失败 ⇒ 中止（开卡纪律依赖它）"; exit 7; }
# ★ `Cycle 418`：终止结算是 `loop.md` `## When to stop` 的第 ② 项交付物（「哪些结论可带走 /
#   哪些不可外推 / 哪些开放项故意留开放」）。它与 `COVERAGE-v24.md` 同类 —— **根级 `*.md` 不在
#   ② 的内容根**（内容根只有 `revolve/` + `framework/` + `dir[0-9]*/`）⇒ 必须显式拷入，
#   否则**唯一的终止交付物不进包** ⇒ 用户带不走（与 `DEF-91-34` 同一个病灶）。
cp -f "$ROOT/TERMINATION-SETTLEMENT.md" "$PKG/03_LEDGERS/TERMINATION-SETTLEMENT.md" \
  || { say "★★ TERMINATION-SETTLEMENT.md 入包失败 ⇒ 中止（终止结算依赖它）"; exit 7; }
# ★ DEF-26P-12：`decisions/` 从未进 ② 的内容根（`revolve framework dir*`），也不在 ③ 的手写清单里
#   ⇒ **决策台账在终包里整段缺失**。此处按**保留路径**拷入（卡片里写的是 `decisions/DECISIONS.md`，路径必须可解析）。
mkdir -p "$PKG/03_LEDGERS/decisions"
cp -rf "$ROOT"/decisions/* "$PKG/03_LEDGERS/decisions/" || { say "★★ decisions/ 入包失败 ⇒ 中止"; exit 7; }
cp -f "$ROOT/REPORT.md" "$ROOT/SUMMARY.md" "$ROOT/LOOP_REPORT_DIR04-DIR17.md" "$PKG/03_LEDGERS/" || { say "★★ 报告类台账入包失败 ⇒ 中止"; exit 7; }
# ★ 续跑交接包：DIR-17 → DIR-20 的 compaction（当前状态 + 执行清单 + 缺陷留档）
cp -f "$ROOT/COMPACTION_DIR17-DIR20.md" "$PKG/06_CONTINUITY/" 2>/dev/null
cp -f "$ROOT/COMPACTION_DIR17-DIR20.md" "$PKG/03_LEDGERS/" 2>/dev/null

# —— ④ 05_LOGS 补：CPU 降级轮的完整日志与增量落盘 ——
cp -f "$ROOT"/revolve/DIR-18/.ops/cpu/*.log "$ROOT"/revolve/DIR-18/.ops/cpu/*.json \
      "$ROOT"/revolve/DIR-18/.ops/cpu/*.txt "$PKG/05_LOGS/" 2>/dev/null
cp -f "$ROOT/revolve/DIR-18/R28_smoke_results.json" "$PKG/05_LOGS/" 2>/dev/null

# —— ⑤ 06_CONTINUITY：运维 / 审计 / 打包脚本（可复现性资产）——
mkdir -p "$PKG/06_CONTINUITY"
# ★ DEF-26P-12：`cp -f "$ROOT"/.ops/*` 只碰 `.ops/` 顶层文件，对 `scripts/` 目录**无 `-r` ⇒ 静默失败**
#   ⇒ 归档里**没有任何打包/审计脚本**，包不可自重建、不可自审计。此处按路径显式拷入。
mkdir -p "$PKG/06_CONTINUITY/.ops/scripts"
# ★★ P118-3（Cycle 225）修：原白名单只有 3 个脚本，而 `audit_consistency.py` 现在
#   `import audit_counts` ⇒ 只带 audit_consistency.py 入包会让"可复现性资产"**导入即崩**。
#   ⇒ 把被依赖的纯函数层与其自测一并入包（★ 新增审计脚本时必须同步加到这里与下方 `_must`）。
# ★ P134-4（Cycle 250）：新增 blind_copy.sh / restore_out.sh —— 它们是「删档事故」的
#   机械守卫（决定二百三十九/二百四十）。★ 归档里若缺它们，事故的修法就不可复现。
# ★ P134-14b（Cycle 262）：新增 `test_audit_boundary9.py` —— 审计项 ⑨ 的**注入自测**
#   （证明 ⑨a–⑨e 每一项都真能红）。★ 与 `test_audit_counts.py` 同理：守卫的守卫也要入包，
#   否则"⑨ 不会红"这件事在归档里不可复核。
# ★ P134-14d（Cycle 264）：新增 `test_audit_k27judge.py` —— 审计项 ⑩（`K27` 判定式 ↔ 源码
#   字符串同一性）的**双向注入自测**。★ 这一条尤其需要入包：⑩ 的干净副本**天生就是绿的**，
#   若不带自测，「它会不会红」在归档里就只能靠相信。
# ★★ P138-3（Cycle 416）：新增 `md5_pins_census.py` —— md5 钉子普查的唯一实现。
#   ★ 必须入包：台账 `.ops/MD5-PINS-CENSUS.md` 里**唯一不可再生**的是每条判定的「依据」
#   （行号 + 原文 + 三态归属），而那 237 条「哪条可判、哪条排除、为什么」只有这个脚本能重放。
#   ★★ 这两处是**同一条不变量**的两半：新脚本必须同时进本循环与下方 `_MUST`。
#   实测（`Cycle 416`）：只加 `_MUST` 不加本循环 ⇒ `rc=9`「归档必需品缺失或为空：…md5_pins_census.py」；
#   只加本循环不加 `_MUST` ⇒ 包里有件但无人断言它非空。**两处都要**。
# ★★ P135-32（Cycle 293）：新增 `tree_census.py` —— trainer 树 ⟷ git 归档的双向差普查，
#   现已是 `repack.sh` 的**硬闸门**。★★ 必须入包：它是「包会不会缺内容」的唯一守卫，
#   若它自己不在包里，则归档中「闸门存在」与「闸门可执行」不可复核（同 P134-14d 的道理）。
for _s in rebuild_full.sh repack.sh gen_manifest.sh tree_census.py tree_gate.sh audit_consistency.py audit_counts.py test_audit_counts.py \
          test_audit_boundary9.py test_audit_k27judge.py check_cards.py blind_copy.sh restore_out.sh \
          sync_check.sh scope_boundary.py empty_match_census.py \
          check_backticks.py check_pins.py check_test_hooks.py undef_scan.py check_md5_pins.py \
          md5_pins_census.py; do
  cp -f "$ROOT/.ops/scripts/$_s" "$PKG/06_CONTINUITY/.ops/scripts/$_s" \
    || { say "★★ 打包脚本入包失败：$_s ⇒ 中止"; exit 7; }
done
cp -f "$ROOT"/.ops/* "$PKG/06_CONTINUITY/" 2>/dev/null
cp -f "$ROOT"/revolve/DIR-18/.ops/*.sh "$ROOT"/revolve/DIR-18/.ops/*.py "$PKG/06_CONTINUITY/" 2>/dev/null
# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P135-63 守卫：**从 $ROOT 拷入 $PKG 的文件，不得同时被源树指纹排除**
#
#   为什么需要（实测，不是设想）：`MANIFEST.md` 曾同时属于两个集合 ——
#     · 被 `_DIGEST_EXCL` 排除（正确：否则生成它会让指纹自指）
#     · 被本脚本 `cp -f "$ROOT/MANIFEST.md" "$PKG/…"` 当**输入**读
#   ⇒ 它陈旧时**指纹不变、包字节变** ⇒ 复现闸门只能报「同指纹不同 md5」，报不出是谁。
#   本卡已把这一件改为**就地生成**（危险集合清空）。本守卫的作用是：**守住「空」**。
#
#   ★ 作用域**由 `_DIGEST_EXCL` 推导**、不手写清单 ⇒ 将来新增一件被排除的生成物时，
#     只要有任何入口把它 cp 进包，这里就会红，无需记得来加一条断言。
#   ★ 只查**目的地是 `$PKG/`** 的 cp：`:759` 那句 `cp "$ROOT/SGMN_LOOP_full.zip"
#     "$ROOT/LOOP_REPORT_full.zip"` 的目的地在源树、是**产物**不是输入，须放行
#     （`*.zip` 同样在排除集里，不加此限制会误报）。
# ══════════════════════════════════════════════════════════════════════════════
# ★★ 必须**先剔掉注释**（本轮实测踩到，不是设想）：守卫读的是本脚本全文，而本段的
#   注释里为了说明反模式，写了 `cp -f "$ROOT/MANIFEST.md" "$PKG/…"` 这句示例 ⇒
#   守卫**被自己的注释引爆**、报 rc=21 假红（实测日志：
#   `★★ 构建把**被源树指纹排除**的文件当输入拷进包 ⇒ MANIFEST.md`）。
#   ⇒ 判据是：**注释里提到反模式不算实例**。剔法两道 —— 整行注释 + 行尾 `#` 之后。
#   ★ 已知局限（写进卡 §8）：路径里若含空格加 `#`，会被误剔；实测本脚本无此情形。
_viol=""
_n_checked=0
_n_skipped=0          # ★ 含 `$` 而无法静态求值的拷贝源数（必须打印，不得静默）
while IFS= read -r _line; do
  case "$_line" in [[:space:]]*'#'*|'#'*) continue ;; esac      # 整行注释 ⇒ 跳过
  _line=${_line%%[[:space:]]#*}                               # 行尾注释 ⇒ 截掉
  case "$_line" in *'"$PKG/'*) ;; *) continue ;; esac          # 目的地在包外 ⇒ 不是输入
  for _rel in $(printf '%s\n' "$_line" | grep -oE '"\$ROOT/[^"]*"' | tr -d '"' | sed 's|^\$ROOT/||'); do
    # ★★★ 缺陷修正（Cycle 356 · 决定三百四十七）：原判据是「含 `*` 或 `$` ⇒ 跳过」，
    #   理由是「无法精确判定」。**但这个逃逸口恰好盖住了真缺陷**：
    #   `:439` 用 `"$ROOT"/DIR-*_artifacts.zip` 拷入产物包，恰含 `*` ⇒ 被跳过 ⇒
    #   守卫报「拷贝源 12 件、被排除者零」而实际有 4 件被排除者进了包。
    #   ★ 判据「跳过」与「通过」在读数上**不可区分** ⇒ 与 `P135-22`（没行 = 永远绿）同型。
    #   ⇒ 改法：**通配一律展开、逐个判定**；只有含 `$` 的（无法静态求值）才跳过，
    #     且**必须计数并打印**，让「跳过」在读数里可见（不静默）。
    case "$_rel" in *'$'*) _n_skipped=$((_n_skipped+1)); continue ;; esac
    # 展开：无 `*` 时 glob 原样返回（`nullglob` 未开、`[ -e ]` 兜底），有 `*` 时展开为多个。
    for _one in $ROOT/$_rel; do
      [ -e "$_one" ] || continue                               # 未展开/不存在 ⇒ 与本守卫无关
      _r2=${_one#"$ROOT"/}
      _n_checked=$((_n_checked+1))
      # 用**同一个** `_DIGEST_EXCL` 判定：若被排除，`find` 不会打印它
      if [ -z "$( cd "$ROOT" && find "./$_r2" -maxdepth 0 -type f "${_DIGEST_EXCL[@]}" 2>/dev/null )" ]; then
        _viol="$_viol $_r2"
      fi
    done
  done
done < "$ROOT/.ops/scripts/rebuild_full.sh"
if [ -n "$_viol" ]; then
  # ★ 反引号若落在双引号里会被**命令替换**掉（本 loop 已复发 4 次）⇒ 此处用单引号拼接。
  say '★★ 构建把**被源树指纹排除**的文件当输入拷进包 ⇒'"$_viol"'（排除集的成员一变，它们的陈旧对指纹就不可见 ⇒ 同指纹不同 zip）'
  say '★★ 修法：让本脚本**就地生成**该件（参照 MANIFEST.md 与 gen_manifest.sh），而不是 cp 源树里的副本 ⇒ 中止'
  exit 21   # ★ 21 在两脚本里均未被占用（rebuild_full 用 0/1/4-11/13-17/130/143；repack 用 0/1/2/7/10-14/18/19）
fi
say "指纹排除集 ⟷ 拷入件 不相交（实测核对 ${_n_checked} 个拷入源（★ 已展开通配）；被排除者零；⭐ 含变量无法求值而跳过 ${_n_skipped} 件）"

# —— ⑥ 07_BUNDLES：各方向的独立包 ——
for z in "$ROOT"/DIR-*_artifacts.zip; do
  [ -f "$z" ] && cp -f "$z" "$PKG/07_BUNDLES/"
done

# —— ⓗ′ ★★★ 活文档实读（`P135-39` · Cycle 301）——
# ★★ 病灶：`ⓗ` 的范围行把「DIR-01…DIR-19 已闭合；DIR-20 进行中；`SUCCEEDED = 14/14`」**写死**。
#   同 `DEF-188-01`（MANIFEST 把最早快照烧进包）**同型**：过期事实**被烧进每个交付包**，
#   而 `audit_consistency` / `check_cards` / `tree_gate` **都不读包内 README 正文**
#   ⇒ **没有任何闸门看得见**。实测：真值 SUCCEEDED = 57/57、最新 DIR-130、下界连 `DIR-01` 都不存在（实测最小 19）。
# ★ 与 ③（MANIFEST）**同一套读法**：优先读规范标记，无标记才退回裸匹配。
#   ★ 为什么不能裸 `head -1`：`SUMMARY.md` 是**追加式**日志，首匹配必是历史最早快照
#   （实测首匹配 `39 / 39`，真值 `57 / 57`）—— `DEF-188-01` 就是这么来的。
# ★ 为什么用 `tail -1` 取规范标记：规范标记本身也可能被历史行携带，末条才是当前值。
_SUCC_CANON=$(grep -o '当前计数：SUCCEEDED = [0-9]* / [0-9]*' "$ROOT/SUMMARY.md" 2>/dev/null | tail -1)
[ -n "$_SUCC_CANON" ] || _SUCC_CANON=$(grep -o 'SUCCEEDED = [0-9]* / [0-9]*' "$ROOT/SUMMARY.md" 2>/dev/null | tail -1)
_SUCC_CANON=${_SUCC_CANON#当前计数：}
[ -n "$_SUCC_CANON" ] || { say "★★ 读不到 SUMMARY.md 的规范 SUCCEEDED ⇒ 中止（本行禁止写死）"; exit 16; }

# ★ 纪律条数：`CARD-CHECKLIST.md:30` 有规范标记 `当前条目数：N`（该文件自称「纪律的唯一归档地」）。
_NKA=$(grep -oE '当前条目数：[0-9]+' "$ROOT/CARD-CHECKLIST.md" 2>/dev/null | tail -1 | grep -oE '[0-9]+')
[ -n "$_NKA" ] || { say "★★ 读不到 CARD-CHECKLIST.md 的「当前条目数：N」⇒ 中止（本行禁止写死）"; exit 16; }

# ★ DIR 范围**从目录自动枚举**，不写死（`P135-22` 教训：手写名单必然漏）。
_DIR_NUMS=$(ls -1d "$ROOT"/revolve/DIR-* 2>/dev/null | sed 's|.*/DIR-||' | grep -E '^[0-9]+$' | sort -n)
_NDIR_NUM=$(printf '%s\n' "$_DIR_NUMS" | grep -c .)
_NDIR_TOTAL=$(ls -1d "$ROOT"/revolve/DIR-* 2>/dev/null | wc -l)
_NDIR_SUFFIX=$((_NDIR_TOTAL - _NDIR_NUM))
_DIR_MIN=$(printf '%s\n' "$_DIR_NUMS" | head -1)
_DIR_MAX=$(printf '%s\n' "$_DIR_NUMS" | tail -1)
[ -n "$_DIR_MAX" ] || { say "★★ 枚举不到 revolve/DIR-* ⇒ 中止"; exit 16; }
_LATEST="DIR-$_DIR_MAX"
# ★★★ `G2` 修正（Cycle 344，`DEF-132-01`）：**「最新 DIR」与「最新有裁决书的 DIR」是两件事**。
#   原实现用 `DIR-<max>` 直接拼 `.../VERDICT.md` ⇒ 只要最新方向**卡片已冻结、正式轮还没跑**，
#   README 就指向一个不存在的文件（本轮实测：新开 `DIR-132` 的 `rev 1.0` 刚冻结，
#   `VERDICT.md` 尚不存在 ⇒ `G2 死指针` 红、`exit 17`）。
#   ★ 绝不能靠「造一个空 `VERDICT.md`」过闸 —— 那会把「判据从未计算」伪装成「已判定」，
#     正是本 loop 明令禁止的状态混淆。
#   ⇒ 指针改取「**有 `VERDICT.md` 的**最大 DIR」；`_LATEST` 仍用于编号范围展示。
_LATEST_VD=$(for _d in $_DIR_NUMS; do [ -f "$ROOT/revolve/DIR-$_d/VERDICT.md" ] && echo "$_d"; done | sort -n | tail -1)
[ -n "$_LATEST_VD" ] || { say "★★ 枚举不到任何带 VERDICT.md 的 DIR ⇒ 中止（README 第 5 条无指针可指）"; exit 16; }
_LATEST_VD="DIR-$_LATEST_VD"
# ★ 「最近一方向」的标题也从活文档读，不写死（否则又是 `DEF-188-01` 同型）。
_LATEST_TITLE=$(grep -m1 '^# ' "$ROOT/revolve/$_LATEST_VD/VERDICT.md" 2>/dev/null | sed 's/^# *//' \
  | sed 's/^`'"$_LATEST_VD"'` *判决书 *—— *//')   # ★ 去掉标题自带的 `DIR-NNN` 判决书 —— 前缀，避免与本行重复
[ -n "$_LATEST_TITLE" ] || _LATEST_TITLE='（该方向无 VERDICT.md 标题）'
# ★ 包内实际路径（`P135-39` 实测：包内是 `04_EVIDENCE/revolve/DIR-NNN/`，**多一层 revolve/**；
#   旧 README 写 `04_EVIDENCE/DIR-20/VERDICT.md` ⇒ 死指针，读者按图索骥什么也找不到）。
_LATEST_VP="04_EVIDENCE/revolve/$_LATEST_VD/VERDICT.md"
# ★ 若最新方向**尚无**裁决书，必须在自述里说清（否则读者会以为它已结题）。
if [ "$_LATEST_VD" != "$_LATEST" ]; then
  _LATEST_NOTE="（★ \`${_LATEST}\` 已有冻结卡片但**尚无** \`VERDICT.md\` ⇒ 该方向**未结题**，第 5 条指向的是最后一个已结题方向 \`${_LATEST_VD}\`）"
else
  _LATEST_NOTE=""
fi
# ★★★ `P135-40`（Cycle 302 · 决定二百九十）：产物包的**实读**计数 —— 供自述与 G3/G4 用。
# ★ 为什么必须实读：原 README 写死「各方向的独立产物包」，实测**只有 4 个**（覆盖 4/126）
#   ⇒ 自述读者会以为每个方向都有（与 `P135-39` 同型：**自述与实际不符**）。
_NBUND_SRC=$(ls -1 "$ROOT"/DIR-*_artifacts.zip 2>/dev/null | wc -l)
_NBUND_TAGS=$(ls -1 "$ROOT"/DIR-*_artifacts.zip 2>/dev/null | sed 's|.*/||; s|_artifacts.zip$||' | LC_ALL=C sort | tr '\n' '/' )
_NBUND_TAGS=${_NBUND_TAGS%/}
say "自述实读：${_SUCC_CANON} · 纪律 ${_NKA} 条 · revolve/DIR-* ${_NDIR_TOTAL} 个（编号 ${_DIR_MIN}…${_DIR_MAX}，字母后缀 ${_NDIR_SUFFIX}）· 最新 ${_LATEST}"

# —— ⓗ 00_README：包导航 ——
{
  echo "# SGMN v2.4 架构验证 Loop · 完整交付包"
  echo
  echo "> 生成：内容锚点 $_SGMN_ANCHOR（= md5(evidence/table.md + decisions/DECISIONS.md) 前 12 位；★ 非打包时刻，打包时刻见源树 .ops/state/build-log.tsv）"
  echo "> 范围：**\`revolve/DIR-*\` 目录 ${_NDIR_TOTAL} 个**（纯数字 ${_NDIR_NUM} 个、编号 **${_DIR_MIN}…${_DIR_MAX}**；另 ${_NDIR_SUFFIX} 个字母后缀如 \`DIR-26B\`/\`DIR-87c\`）；**\`${_SUCC_CANON}\`**"
  echo "> ★ 本行由脚本从活文档**实读**（\`SUCCEEDED\` 取 \`SUMMARY.md\` 规范标记、DIR 从 \`revolve/DIR-*\` 枚举），**不写死** —— 写死的版本曾把「DIR-01…DIR-19 / 14-14」烧进每个包（\`P135-39\`）"
  echo
  echo "| 目录 | 内容 |"
  echo "|---|---|"
  echo "| \`01_FRAMEWORK/\` | **v2.4 架构设计原文**（本 loop 的唯一框架来源）+ 上游附件 + \`00_PROVENANCE.md\`（md5 与来源） |"
  echo "| \`02_ROUNDS/\` | 各方向的**装置 / 脚本 / 探针**（自包含单文件，附 md5 记录） |"
  echo "| \`03_LEDGERS/\` | 证据表 / 证据台账 / 方向登记表 / loop 机制 / 修订记录 / MANIFEST / 报告 |"
  echo "| \`04_EVIDENCE/\` | 各方向的**卡片（全部 revision）与裁决书**、结果 JSON |"
  echo "| \`05_LOGS/\` | 全部实验日志（含 **CPU 降级轮**的完整日志与增量落盘） |"
  echo "| \`06_CONTINUITY/\` | 运维 / 审计 / 打包脚本（**可复现性资产**） |"
  echo "| \`07_BUNDLES/\` | **历史 ${_NBUND_SRC} 个**方向的产物包（\`${_NBUND_TAGS}\`）—— ★ **不是全部方向**（实读自源树 \`DIR-*_artifacts.zip\`）；且这 ${_NBUND_SRC} 个包的**每一件**在包内别处都有同 md5 副本，保留是因它们记录了**当年的取舍**，**不是**唯一证据来源 |"
  echo
  echo "## 校验"
  echo
  echo "\`\`\`bash"
  echo "cd SGMN_LOOP_PACKAGE && md5sum -c 00_MANIFEST.md"
  echo "\`\`\`"
  echo
  echo "## ★ 阅读顺序建议"
  echo
  echo "1. \`03_LEDGERS/evidence_table.md\` —— **证据表**（只增行、不改行；含每条的「支持范围」与「不能外推为」）"
  echo "2. \`03_LEDGERS/SUMMARY.md\` —— 全 loop 摘要"
  echo "3. \`03_LEDGERS/LOOP-MECHANISM.md\` —— **loop 机制**；纪律清单见 \`03_LEDGERS/CARD-CHECKLIST.md\`（**${_NKA} 条**，实读自其「当前条目数」标记）"
  echo "4. \`03_LEDGERS/REPORT.md\` —— 完整报告"
  echo "5. \`${_LATEST_VP}\` —— **最近一方向**的裁决书（\`${_LATEST_VD}\`：${_LATEST_TITLE}）${_LATEST_NOTE}"
  echo
  echo "## ★ 一句话结论"
  echo
  echo "> ★ 下面这条是 **\`DIR-20\` 的结论**（不是全 loop 的总结），原样保留以免追认；全 loop 的落点见 \`03_LEDGERS/SUMMARY.md\` 与 \`03_LEDGERS/COVERAGE-v24.md\`。"
  echo "**v2.4 的实际写规则（Hebbian，键逐写归一化）在冻结基座上可用**，且**状态可跨会话搬运**（折损 = 0）；"
  echo "但**「记忆内容」只解释任务收益的一部分**（跨会话：内容特异 +1.72 / 通用注入 +3.79）"
  echo "⇒ **「注入记忆结构 ≠ 召回记忆内容」**，任何只报告总收益的记忆结论都是不充分的。"
} > "$PKG/00_README.md"

# —— ⓨ 00_SCOPE：包**边界自述**（`P135-29` · Cycle 291 · 决定二百七十九）——
# ★★ 病灶：`00_MANIFEST.md` 只对**已在包内**的文件逐条断言 md5 ⇒ **没行 = 永远绿**。
#   它是「在包内的都对」的证明，**不是**「该在包内的都在」的证明。
#   ⇒ 单凭这个 zip 复原的人**看不出**它少了什么。本段把「源里有、包里没有」那一侧
#     **逐件点名**写进包内的 `00_SCOPE.md`（含类/字节/md5/依据）。
# ★ 必须**由脚本生成**、不得手写 —— 手写清单必然漏（`P135-22` 教训）。
# ★ 生成器只从**实际内容根与实际包内内容**推导（不读任何手写名单）。
PY=${SGMN_PY:-/opt/pytorch/bin/python3}
[ -x "$PY" ] || PY=$(command -v python3)
SCOPE_TOOL="$ROOT/.ops/scripts/scope_boundary.py"
[ -f "$SCOPE_TOOL" ] || { say "★★ 缺 scope_boundary.py ⇒ 无法生成边界自述 ⇒ 中止"; exit 13; }
if ! "$PY" "$SCOPE_TOOL" gen "$PKG" "$ROOT" > "$PKG/00_SCOPE.md"; then
  say "★★ 边界自述生成失败 ⇒ 中止"; exit 13
fi
say "00_SCOPE.md = $(stat -c%s "$PKG/00_SCOPE.md") B（边界自述：源树根级中内容不在包内的件已逐件点名）"

# —— ⑧ 重算全包 MANIFEST ——
cd "$PKG"
find . -type f ! -name "00_MANIFEST.md" ! -path "*__pycache__*" ! -name "*.pyc" | LC_ALL=C sort | while read -r f; do
  md5sum "$f"
done > /tmp/_full_mf.txt
{
  echo "# 完整包 MANIFEST · SGMN v2.4 架构验证 Loop（\`revolve/DIR-*\` 目录 ${_NDIR_TOTAL} 个，编号 ${_DIR_MIN}…${_DIR_MAX}）"
  echo
  echo "> 生成：内容锚点 $_SGMN_ANCHOR（= md5(evidence/table.md + decisions/DECISIONS.md) 前 12 位；★ 非打包时刻，打包时刻见源树 .ops/state/build-log.tsv）"
  echo "> 校验：\`cd SGMN_LOOP_PACKAGE && md5sum -c 00_MANIFEST.md\`"
  echo
  cat /tmp/_full_mf.txt
} > "$PKG/00_MANIFEST.md"

# —— ⑧′ ★★★ 自述一致性闸门（`P135-39` · Cycle 301）——
# ★★ 为什么需要它：`P135-39` 的病灶是「包内自述写着过期事实」，而
#   `audit_consistency` / `check_cards` / `tree_gate` **都不读包内 README 的正文**
#   ⇒ 这类缺陷此前**没有任何闸门能发现**（同 `DEF-188-01`）。本段把它变成可判定的。
# ★ 抓两类，任一类不符即红（`exit 17`）：
#   G1 包内自述里出现的每个 `SUCCEEDED = X / Y` 必须**等于**台账规范值 ——
#      否则「过期数字被烧进包」会再长出来。
#   G2 README 阅读清单点名的每个路径必须在包内**真实存在** ——
#      否则是**死指针**（实测旧版 `04_EVIDENCE/DIR-20/VERDICT.md` 少一层 `revolve/`
#      且 DIR 号停在 20，读者按图索骥什么也找不到）。
# ★ 本闸门**不得**为了让数字对而放宽：若不一致，先查台账（`SUMMARY.md`）对不对。
_SELF_RED=0
for _f in 00_README.md 00_MANIFEST.md; do
  _p="$PKG/$_f"
  [ -f "$_p" ] || continue
  while read -r _tok; do
    [ -n "$_tok" ] || continue
    if [ "$_tok" != "$_SUCC_CANON" ]; then
      say "★★ G1 自述与台账不符：$_f 里写着「$_tok」，台账规范值是「$_SUCC_CANON」"
      _SELF_RED=1
    fi
  done < <(grep -oE 'SUCCEEDED = [0-9]+ / [0-9]+' "$_p" | sort -u)
done
# ★ G2：只查 README 阅读清单里以 `NN_目录/` 开头的反引号路径（那是「读者会去点」的指针）。
while read -r _rel; do
  [ -n "$_rel" ] || continue
  [ -e "$PKG/$_rel" ] || { say "★★ G2 死指针：README 指向 \`$_rel\`，但包内不存在"; _SELF_RED=1; }
done < <(grep -oE '`[0-9]{2}_[A-Z]+/[^`]+`' "$PKG/00_README.md" 2>/dev/null | tr -d '`' | sort -u)
# ★★★ `P135-40` 的一处**否定性结论**，必须留在代码里，否则将来会有人再写一遍：
#   我原打算加三条产物包闸门（G3a 逐件 md5 同一 / G3b 非空 / G3c 无来源包），
#   **实测三条全部与既有闸门重复，且既有闸门更强（会点名文件）**：
#     · G3a 篡改包内副本 ⇒ 先被「MANIFEST 复核」抓：`复核未通过（OK=3483 / 期望 3484，FAILED=1）`
#     · G3a' 删除包内副本 ⇒ 先被同一条抓：`复核未通过（OK=3483 / 期望 3484，FAILED=0）`
#     · G3c 包内多出无来源 zip ⇒ 先被「zip 条目数 != N+1」抓，且**逐件点名**：
#         `★★ zip 非目录条目 3486 != N+1（3485）⇒ 有清单外文件或多出/缺失 ⇒ 中止`
#         `   包内但清单缺：./00_MANIFEST.md ./07_BUNDLES/DIR-999_artifacts.zip`
#   ⇒ 产物包**已被记进 `00_MANIFEST.md`**，所以缺/多/改都被那两道覆盖。
#   ★ 按 `P135-18`（Tautology-Sweep）的判据：**冗余闸门 = 死重量**，删掉，不留「看起来有保护」。
#   ★ 唯一**不重复**的是**上游**那一段：`repack.sh` 的 `exit 18`（源目录不存在 / 枚举 0 件 /
#     zip 构建失败）—— 它防的是「假包被**造出来**」，下游任何闸门都做不到这一点。
# ★ 实读包内件数（供 G4 与结尾「闸门通过」用）。
# ★★ **必须显式赋值** —— `set -u` 下漏赋值会**静默打印空值**（本轮真踩过：删 G3 时把赋值一起删了，
#   结果 `line 388: _NBUND_PKG: unbound variable` 才暴露；若无 `set -u` 就会被当成「通过」）。
_NBUND_PKG=$(ls -1 "$PKG"/07_BUNDLES/*_artifacts.zip 2>/dev/null | wc -l)
if [ "$_NBUND_PKG" != "$_NBUND_SRC" ]; then
  say "★★ G4 产物包件数不符：包内 07_BUNDLES/ = ${_NBUND_PKG} 个，源树 DIR-*_artifacts.zip = ${_NBUND_SRC} 个"
  _SELF_RED=1
fi
# —— G4 ★★ 自述自称的包数必须 == 实读枚举数 ——
# ★ 抓的是「自述再次过期」：README 里 `07_BUNDLES/` 那行写的「历史 N 个」若与 `_NBUND_SRC` 不同，即红。
# ★ 只在 README 里找这一处**规范表述**，不猜别的写法；读不到就中止，**不假装通过**。
_NBUND_SELF=$(grep -oE '\*\*历史 [0-9]+ 个\*\*' "$PKG/00_README.md" 2>/dev/null | grep -oE '[0-9]+' | head -1)
if [ -z "$_NBUND_SELF" ]; then
  say "★★ G4 读不到 README 的「历史 N 个」标记 ⇒ 中止（本行禁止写死）"; exit 17
fi
if [ "$_NBUND_SELF" != "$_NBUND_SRC" ]; then
  say "★★ G4 自述与实读不符：README 写着「历史 ${_NBUND_SELF} 个」，实读源树 = ${_NBUND_SRC} 个"
  _SELF_RED=1
fi
# —— G5 ★★★ 「孤儿产物包」：源树里任何 `*_artifacts.zip` 都必须是被重建的那 4 个之一 ——
# ★★ 为什么需要：`_NBUND_SRC`/`_NBUND_PKG` 都按 `DIR-*_artifacts.zip` 计数 ⇒
#   一个**名字不匹配却仍是产物包**的文件（实测真发生过：我一度把 tag 写成 `D18`，
#   产出 `D18_artifacts.zip`，而旧名 `DIR-18_artifacts.zip` 留在源树里**再也不会被重建**）
#   ⇒ **两条计数都看不见它**，「4/4 一致」照样通过，而包里多一个**永久陈旧的包**。
#   ★ 这正是本 task 要治的「自述与实际不符」，只是换了个形态 ⇒ 必须机器可判。
for _z in "$ROOT"/*_artifacts.zip; do
  [ -f "$_z" ] || continue
  _bn=$(basename "$_z")
  case "$_bn" in
    DIR-18_artifacts.zip|DIR-19_artifacts.zip|DIR-20_artifacts.zip|DIR-21_artifacts.zip) : ;;
    *) say "★★ G5 孤儿产物包：源树有 \`$_bn\`，但它**不在被重建的 4 个之内** ⇒ 会永久陈旧（改名或删除后重跑）"; _SELF_RED=1 ;;
  esac
done
[ "$_SELF_RED" = "0" ] || { say "★★ 自述一致性闸门失败（G1/G2/G4/G5 见上）⇒ 中止"; exit 17; }
say "✓ 自述一致性闸门通过：自述 SUCCEEDED = 台账 ${_SUCC_CANON}；README 阅读清单指针全部在包内；产物包 ${_NBUND_PKG}/${_NBUND_SRC} 个且自述一致、无孤儿"
# ★ DEF-26P-12 硬断言：以下**归档必需品**必须在包内（缺一即中止，不许靠「源==包」断言糊过去，
#   因为 decisions/ 与 .ops/scripts/ 从来不进 ② 的内容根，两边同时漏 ⇒ 计数断言照不出来）。
# ★ P135-19 改动：改成**数组**（不再内联列举）—— 下方新增的「`.ops/*.md` 必在 `_must` 里」需要在
#   循环外引用完整清单；内联 `for` 的清单在循环后不可再访问。
declare -a _MUST=(
             "00_SCOPE.md"
             "03_LEDGERS/COVERAGE-v24.md"
             "03_LEDGERS/CARD-CHECKLIST.md"
             # ★★ P135-43（Cycle 305）：**证据总表的唯一权威**。此前它**不在** _MUST 里，
             #   唯一守着它的是 G2（README 死指针）—— 而 G2 的守备范围等于 `:279` 那行
             #   硬编码阅读清单。**注入实测**：删 `evidence/table.md` 且把 `:279` 那行去掉
             #   ⇒ rc=0、门A/门B/门C/自述四道全绿，产出一个 54,444,717 B 的包而**证据表不在里面**。
             #   `audit_consistency.py` 能抓（⑪a 点名 ['③','⑨']、⑪c 30/预算41、⑪d 24/35），
             #   但**打包流水线从不调用它**（rebuild_full / repack 只把它当资产打包）⇒ 未接线。
             #   ⇒ 归入 _MUST：**结构性**保护，与任何文档措辞无关。
             "03_LEDGERS/evidence_table.md"
             "06_CONTINUITY/COMPLIANCE-BASELINE.md"
             "06_CONTINUITY/ENV-NOTES.md"
             # ★★ P135-61（Cycle 331）：钉住件索引 —— 里面**唯一不可再生**的是
             #   「可弃性 + 理由」（md5/体积/日期都能从实物重算）。丢了它，
             #   `P135-58` §9.4 说的「人工挑保留哪几份」就**无从做**。
             #   ⇒ 归入 _MUST；同时 `.ops/*.md ⊆ _MUST` 那条断言也会要求它在。
             "06_CONTINUITY/PINS.md"
             # ★★ P135-77（Cycle 332）：环境变量入口登记表 —— 里面**唯一不可再生**的是
             #   「类别 + 误开启后果 + 会不会说话」（读取点与行号由 check_test_hooks.py 现扫）。
             #   丢了它，`SGMN_MF_CHECK_ONLY` 这类**测试开关**就又变回「没人知道你该防它」。
             "06_CONTINUITY/TEST-HOOKS.md"
             "03_LEDGERS/decisions/DECISIONS.md"
             "06_CONTINUITY/.ops/scripts/rebuild_full.sh"
             "06_CONTINUITY/.ops/scripts/repack.sh"
             "06_CONTINUITY/.ops/scripts/audit_consistency.py"
             "06_CONTINUITY/.ops/scripts/audit_counts.py"
             "06_CONTINUITY/.ops/scripts/test_audit_counts.py"
             "06_CONTINUITY/.ops/scripts/test_audit_boundary9.py"
             "06_CONTINUITY/.ops/scripts/test_audit_k27judge.py"
             "06_CONTINUITY/.ops/scripts/check_cards.py"
             "06_CONTINUITY/.ops/scripts/blind_copy.sh"
             "06_CONTINUITY/.ops/scripts/restore_out.sh"
             "06_CONTINUITY/.ops/scripts/sync_check.sh"
             "06_CONTINUITY/.ops/scripts/scope_boundary.py"
             "06_CONTINUITY/.ops/scripts/tree_census.py"
             # ★★ P135-63（Cycle 318）：MANIFEST 的**唯一生成实现**。它必须入包且非空 ——
             #   归档里若没有它，「这个包的 MANIFEST 是怎么来的」就不可复现（同 P135-32 的道理）。
             "06_CONTINUITY/.ops/scripts/gen_manifest.sh"
             # ★★ P138-3（Cycle 416）：md5 钉子普查的**唯一实现** + 其台账。
             #   · 台账里**唯一不可再生**的是每条判定的「依据」（行号 + 原文片段 + 三态归属）——
             #     md5/行数都能从实物重算，但那 237 条「哪条可判、哪条排除、为什么」重算不出来。
             #   · 脚本必须入包（同 `gen_manifest.sh` 的理由）：归档里若没有它，
             #     「这份台账是怎么来的」就不可复现。
             #   · 且 `.ops/*.md ⊆ _MUST` 那条断言也会要求台账在（实测：漏列时 `rc=10` 中止，
             #     `Cycle 416` 首次 repack 就是这样被拦下的 —— 守卫按设计工作）。
             "06_CONTINUITY/MD5-PINS-CENSUS.md"
             "06_CONTINUITY/.ops/scripts/md5_pins_census.py"
             "06_CONTINUITY/.ops/scripts/tree_gate.sh"
             "06_CONTINUITY/.ops/scripts/empty_match_census.py"
             # ★★ Cycle 396：作用域感知的未定义名扫描器。`ast.parse` 只证**语法**、
             #   不证**名字存在**；`Cycle 395` 已因此吃过运行时 `NameError`。
             #   它本身经**变异测试**（模块级拼错 / 函数内拼错 / 真文件 三种判决正确），
             #   故不是空真守卫 ⇒ 归入必需品。
             "06_CONTINUITY/.ops/scripts/undef_scan.py"
             # ★★ P138-1（Cycle 401）：**源码段 md5 钉子**的真计算闸门（`DEF-400-01` 的修法）。
             #   入包理由同 `undef_scan.py`：归档里若没有它，「钉子到底有没有被真算过」
             #   就**不可复核**；而它自己带 `--selftest`（翻转一位必报 / 长度钉错必报 /
             #   假钉子对 6 种序列化命中 0）⇒ 不是空真守卫，故归入必需品。
             #   ★ 它也是 `audit_consistency.py` ⑭ 的被调件；缺它会让 ⑭ 直接报未通过。
             "06_CONTINUITY/.ops/scripts/check_md5_pins.py"
)
# ★★ P135-43（Cycle 305）：`-f` → `-s`。**注入实测**：把 `evidence/table.md` 置成 0 字节
#   （文件仍在）⇒ `-f` 判据**照样绿**，而包内证据表是空的。当时会被门A 连带抓到（rc=14），
#   但那是因为空文件改变了 `_SGMN_ANCHOR`、连带改了 `00_SCOPE.md` 的声明 —— **偶然连带，
#   不是为空表写的守卫**。`-s` 才是语义正确的断言：**归档必需品必须有内容**。
#   前提已验：21 项在一个绿的包里**全部非空**（最小 6,081 B，最大 1,369,839 B）⇒ 零误伤。
for _must in "${_MUST[@]}"; do
  [ -s "$PKG/$_must" ] || { say "★★ 归档必需品缺失或为空：$_must ⇒ 中止"; exit 9; }
done

# ★★ P135-19（Cycle 282）：`_must` 自身的**完整性**断言 —— 消灭「`.ops/*.md` 静默消失」。
#   动机（实测，不是假想）：`.ops/` 顶层文件是**通配**拷入的（`cp -f "$ROOT"/.ops/*`，带 `2>/dev/null`）
#   ⇒ 某文件**从 `.ops/` 消失**时，通配照常成功、包内也没有它，**源==包**两边同时缺 ⇒
#   上方 `_must` 是它**唯一**的见证。实测：删 `.ops/COMPLIANCE-BASELINE.md` 而保留 `_must` 条目 ⇒
#   rc=9 报「归档必需品缺失」✓；但**同时**删掉 `_must` 条目 ⇒ 一路走到 zip 才断，**静默缺件** ✗。
#   ⇒ 本条把 `_must` 的覆盖面**从文件系统推导**（不再手写）：`.ops/` 顶层的每个 `.md`
#     必须在 `_must` 里出现。★ 这不是「数量守卫」（`P135-18` 已占位），是**集合包含**断言。
#   ★ 只覆盖 `.md`：`.ops/*.json` 是本 loop 的**逐轮 formal 产物**（bulk artifact），
#     把它们逐条写进 `_must` 会把清单变成维护负担、收益远低于成本 ⇒ 故意不覆盖，见
#     `revolve/P135-19-WHITELIST-COVERAGE.md` 的「故意不补」一节。
_unmust_md=""
_n_unmust=0
for _m in "$ROOT"/.ops/*.md; do
  [ -f "$_m" ] || continue
  _n_unmust=$((_n_unmust+1))
  _mb=${_m##*/}
  _hit=0
  for _must in "${_MUST[@]}"; do [ "$_must" = "06_CONTINUITY/$_mb" ] && { _hit=1; break; }; done
  [ "$_hit" = 1 ] || _unmust_md="$_unmust_md $_mb"
done
[ -z "$_unmust_md" ] || {
  # ★ 反引号在双引号内会触发**命令替换**（实测把 `.ops/` 吞成空串）⇒ 这里用单引号拼接。
  say '★★ `.ops/` 顶层 .md 未列入归档必需品 ⇒'"$_unmust_md"'（新增 .md 须同时加进上方 _must）⇒ 中止'
  exit 10
}
say "归档必需品齐备：DECISIONS.md + CARD-CHECKLIST.md + COMPLIANCE-BASELINE.md + ENV-NOTES.md + MD5-PINS-CENSUS.md + 九脚本（rebuild_full / repack / gen_manifest / md5_pins_census / audit_consistency / check_cards / blind_copy / restore_out / sync_check）（.ops/ 顶层 .md 实测 ${_n_unmust} 件，全部已在 _must）"

# ★★ P135-20（Cycle 283）：`_must` 的**入包侧**完整性断言 —— 消灭「`.ops/` 顶层普通文件
#   拷贝失败而无人报红」。★ 与上一条（`.md ⊆ _MUST`）方向**相反**、**互补**：
#     上一条管「**清单**漏列」；本条管「**文件**没进包」。
#   动机（Cycle 283 **实测**，不是假想）：`.ops/` 顶层是通配拷入且带 `2>/dev/null`
#     `cp -f "$ROOT"/.ops/* "$PKG/06_CONTINUITY/" 2>/dev/null`
#   ⇒ 实测把 `.ops/ZZPROBE.txt` 置为**不可读**（`chmod 000`）后：拷贝**静默失败**，
#     而 `归档必需品齐备` / `入包差集核对通过` **全绿**，唯一非零是 zip 自己的报错
#     （且**不指名**那个文件）⇒ 一个**普通文件没进包而无人报红**。
#   ★ 覆盖面**从文件系统推导**（不手写名单，故不重蹈 `MD5` 的维护负担 ——
#     `.ops/*.json` 是逐轮 formal 产物，数量会漂；本断言**不需要**知道有几份）。
#   ★ 只比「**普通文件**」：`.ops/archive`、`.ops/scripts`、`.ops/scratch` 是目录，
#     `cp -f` 无 `-r` 本就不拷（`DEF-26P-12` 已记），故不得计入。
_topmiss=""
_n_top=0
for _p in "$ROOT"/.ops/*; do
  [ -f "$_p" ] || continue
  _n_top=$((_n_top+1))
  _pb=${_p##*/}
  [ -f "$PKG/06_CONTINUITY/$_pb" ] || _topmiss="$_topmiss $_pb"
done
[ -z "$_topmiss" ] || {
  say '★★ `.ops/` 顶层普通文件未入包 ⇒'"$_topmiss"'（通配拷贝静默失败：查权限/磁盘/文件名）⇒ 中止'
  exit 11
}
say ".ops/ 顶层普通文件核对通过：实测 ${_n_top} 件，全部在包内"
# ★ P135-62（Cycle 317）：本条与上一条的判据都是**全称量化**（「对 S 中每个 x，P(x)」），
#   空集时**空真**是正确逻辑、不是被掩盖的失败 ⇒ 故意**不加**「必须非空」断言（那会误报）。
#   但空真必须**可见**：把实测件数印进通过消息，`0 件` 与「全部在包内」同屏 ⇒ 人一眼看得出。
#   真正的兜底是下方 599 行的 `_must`（`[ -s "$PKG/$_must" ]`）
# ★★ P134-14e（Cycle 265）：入包**差集**核对 —— 消灭「新增 `.ops/scripts/*` 静默漏包」。
#   动机（Cycle 264 **实测**，不是假想）：新增 `test_audit_k27judge.py` 后，上方入包白名单
#   （`for _s in …`）未同步，而本文件的注释自己早就写着「新增审计脚本时必须同步加到这里与下方
#   `_must`」——但**没有任何断言**核对 ⇒ `repack.sh` 照报 `OK=3397 FAILED=0`、`audit_consistency`
#   全绿（它只核对「包里文件的 md5」，从不核对「该进包的都进了」）⇒ 归档「看起来完整、实则缺件」。
#   口径：源码 `.ops/scripts/*` 减去包内同目录文件，必须**恰好等于**下面的显式排除表；
#   反向：排除表里每一项都必须在源码里**真实存在**（否则排除表会腐化成「万能后门」）。
#   ★ 不得改成「自动全量入包」：会把隧道代理、推送辅助、一次性脚本与带环境依赖的实验脚手架
#     一并卷进公开归档。★ 不得与上方 `_must` 合并：`_must` 判「清单里的在不在」，本条判「差集空不空」。
declare -a _SCRIPT_EXCLUDE=(
  tr.sh reconnect.sh reconnect2.sh wait_ssh.sh keepalive.sh patient.sh   # 隧道 / 连接 / 存活：含主机名与私钥路径 \
    run_on_trainer_stdin.sh                                                # 同族（`run_on_trainer.sh` 的 stdin 版，`P135-42` Cycle 304 新增）
                                                                          # ★ 归「连接类」而非「打包进包」：与本行其余项一样是**环境适配器**，
                                                                          #   内置 ProxyCommand 与私钥路径 ⇒ 交付包不需要一份会过期的副本。
  push18.sh push52.sh _push114.sh pull_formal.sh pull_live.sh            # 推送 / 拉取：只在 trainer↔本机之间有意义
  cpu_bench.py cpu_round.sh cpu_round_run.sh parse_cpu_results.py         # CPU / 存储基准的脚手架（结果已入 05_LOGS）
  package18.sh finalize18.sh autofinal.sh controller.sh lowfreq.sh        # 历史一次性打包 / 收尾 / 常驻调度
  pipeline2.sh resume.sh reconcile_workspace.sh run_on_trainer.sh         # 历史一次性流程编排
  finalize_d25.py make_d25_snippet.py parse_formal.py fill_verdict.py     # 单轮（D-25 / formal）专用，判据已入 VERDICT
  assert_round.sh test_d56_resume.py test_perm_derangement.py            # 轮次内部自测（已被 ⑧/⑩ 与 check_cards --selftest 取代）
  test_signature_consistency.py test_static_lint.py                      # 同上
  _p135_44_test.sh                                                       # 单轮（P135-44 ⑦正对照）专用：
                                                                         #   运行期会改写 evidence/table.md 与
                                                                         #   DIRECTION-REGISTER.md，且备份路径
                                                                         #   绑定 /mnt/sgmn/p135_44_backup ⇒ 带环境
                                                                         #   依赖的破坏性脚手架，不入包；文件本身
                                                                         #   在 git 里留档（提交 2a0a986）。
                                                                         #   ★ 判据②的常设版已由 ⑦/⑩ 与
                                                                         #   `check_cards --selftest` 承担
  git_divergence.py                                                      # 环境适配器（`P135-57` Cycle 329）：
                                                                         #   只在**本机**有意义 —— 要 git 仓库（trainer 无 git）
                                                                         #   且要 ssh 到 trainer ⇒ 在包内跑不了；与
                                                                         #   `run_on_trainer_stdin.sh` 同族（内置 hostname）。
                                                                         #   文件本身在 git 里留档（提交 eb51063）。
                                                                         #   ★ 它守的是「git 离岸分支是否装得下 trainer 树」，
                                                                         #   那是**存档**性质，不是交付包的一部分
  COMPACTION_DIR17-DIR20.md                                              # 文档：已归 02/03 台账，不属脚本层
)
_missing_scripts=""
for _f in "$ROOT"/.ops/scripts/*; do
  [ -f "$_f" ] || continue
  _b=${_f##*/}
  case "$_b" in __pycache__*|*.pyc) continue ;; esac
  _skip=0
  for _e in "${_SCRIPT_EXCLUDE[@]}"; do [ "$_e" = "$_b" ] && { _skip=1; break; }; done
  [ "$_skip" = 1 ] && continue
  [ -f "$PKG/06_CONTINUITY/.ops/scripts/$_b" ] || _missing_scripts="$_missing_scripts $_b"
done
[ -z "$_missing_scripts" ] || {
  say "★★ 入包差集核对失败：源码有、包内无，且不在排除表 ⇒$_missing_scripts（新脚本须同时加进上方 for _s 白名单与下方 _must）⇒ 中止"
  exit 8
}
for _e in "${_SCRIPT_EXCLUDE[@]}"; do
  [ -f "$ROOT/.ops/scripts/$_e" ] || {
    say "★★ 入包排除表过期：源码里已无「$_e」⇒ 排除表会腐化成万能后门 ⇒ 中止"
    exit 9
  }
done
say "入包差集核对通过：源码 $(ls "$ROOT"/.ops/scripts/ | grep -vc __pycache__) 项 −包内 = 排除表 ${#_SCRIPT_EXCLUDE[@]} 项（每项在源码中真实存在）"
N=$(wc -l < /tmp/_full_mf.txt)
say "全包文件数 = $N（源文件数 = $N_SRC）"
# ★ 2026-11-07：原实现用**硬编码下限 250**（旧沙箱布局的规模）⇒ 恢复后的工作区只有 186 个源文件
#   ⇒ 会被**误判为打包不完整** ⇒ ⇒ 改为**相对判据**：入包文件数必须 **≥ 源文件数**
#   （这才是 D61 「防静默缩水」的本意）。
if [ "$N" -lt "$N_SRC" ]; then
  say "★★ 完整包文件数 $N < 源文件数 $N_SRC ⇒ **有文件没进包**（D61 同型：静默缩水）⇒ 中止"
  exit 4
fi
if [ "$N" -lt "${MIN_FILES_ABS:-0}" ]; then
  say "★★ 完整包文件数 $N < 绝对下限 ${MIN_FILES_ABS} ⇒ 中止"
  exit 4
fi

# —— ⑧ⅹ ★★★ mtime 归一（`P135-31` 判据 (b)）——
# ★ 病灶：暂存目录每次 `rm -rf` 后从零重建，`cp -f` 把 mtime 设成**拷贝时刻**
#   ⇒ **全部成员**的 mtime 每次打包都不同（实测 4207 个成员，`zipinfo -T` 的
#   `日期.时间` 字段整包从 20261129.233520 跳到 20261129.233644）。
#   zip 会把每个成员的 mtime 写进中央目录 ⇒ 即便**内容一字未改**，字节也不同。
# ★ 统一到一个**固定**时刻：`SOURCE_DATE_EPOCH` 若已设则用它（行业惯例），
#   否则用 946684800 = 2000-01-01T00:00:00Z（一个显然"归一过"的值，不会被误读成真实打包时刻）。
# ★ **不丢归档信息**：被统一的这些 mtime 全都是**拷贝时刻**，本来就不是证据；
#   真实日期在文档正文、证据行、以及包外台账 `.ops/state/build-log.tsv` 里。
# ★ 必须在**所有**包内文件写完（含 08 的 00_SCOPE.md 与 ⑧ 的 00_MANIFEST.md）之后才归一。
FIXED_EPOCH=${SOURCE_DATE_EPOCH:-946684800}
case "$FIXED_EPOCH" in ''|*[!0-9]*) say "★★ SOURCE_DATE_EPOCH='$FIXED_EPOCH' 非非负整数 ⇒ 退回 946684800"; FIXED_EPOCH=946684800 ;; esac
# ★★★ P135-67（Cycle 319）：`find` 默认（`-P`）**不跟随**命令行给出的**起点本身**。
#   若 `$PKG` 是符号链接（换卷、或有人用 `SGMN_PKG` 传一条链接），下面这条 `find`
#   会静默返回 **0 件、rc=0、无 stderr** ⇒ `touch -h` **一个文件都不会碰**,
#   而 `rc=0` ⇒ mtime 归一"成功" ⇒ **可复现性断言变成靠运气**（同一指纹可能打出不同 zip）。
#   ★ 为何静态判据不夠：`$PKG` 由 `:19` 的 `$(dirname "$ROOT")/.pkg/…` 构造，静态看不出
#   它是否链接 ⇒ `audit_consistency.py ⑫` 对 `find "$PKG"` 只能靠**白名单 + 本条运行期背书**。
#   ★ `-L` 对**不存在**路径也为真 ⇒ 本条在"首次构建、暂存区尚未建"时不会误红。
[ ! -L "$PKG" ] || { say "★★ \$PKG 是**符号链接**（→ $(readlink "$PKG")）⇒ find 会静默 0 件、touch 一个不碰却 rc=0 ⇒ 中止"; exit 20; }

# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P136-4（Cycle 357 · 决定三百四十八）：**行为核对**的「排除集 ⟷ 包内件」守卫
#
#   **为什么不用文本扫描（前一条守卫的致命盲区，实测不是设想）**：
#     `:394` 的守卫靠正则取 `"$ROOT/…"` 字面路径，而**真正的拷贝行**是
#       `for z in "$ROOT"/DIR-*_artifacts.zip; do cp -f "$z" "$PKG/07_BUNDLES/"; done`
#     —— 源是**循环变量 `$z`**，正则**取不到**。该守卫因此报「实测核对 12 个拷入源；
#     被排除者零」而**实际有 4 件被排除者进了包**，并把 build 放行到 `rc=0`。
#   ★ 教训：**文本扫描挡不住间接引用**。只要还靠“读懂脚本”，就永远可能被下一种写法绕过。
#   ⇒ 本守卫**不看脚本**，只看**结果**：构建完的 `$PKG` 里，若有**任何一件**
#     与某个「被 `_DIGEST_EXCL` 排除的源树文件」**内容相同且同名**，就报红。
#     ★ 这正是「它被拷进来了」的**行为定义**，与拷贝写在哪一行、用什么变量无关。
#
#   ★★ 为何还要比对**同名**：单看 md5 会把大量巧合（空文件、重复文档）误报成违规。
#     实测本树存在成百上千组同 md5 文件（`DIR-*` 归档语料互为副本），单比 md5 必假红。
#   ★ 豁免 `MANIFEST.md`：它在两处都是**就地生成**（`gen_manifest.sh`），
#     属于「指纹的纯函数」；它哪怕与源树那份字节相同，也**不是**「拷进来的陈旧件」。
#     该件由 `:394` 的**静态**守卫负责（它的目的地是字面 `"$PKG/…"`，静态看得见）。
#     ★ 豁免**逐字打印**（不静默）—— 「豁免了几件」必须与「核对了几件」同框可见。
# ══════════════════════════════════════════════════════════════════════════════
_BEH_EXEMPT='MANIFEST.md'
# ★★★ 「被排除件」的集合必须**机械取补**，不得手写第二份谓词。
#   `_DIGEST_EXCL` 是**否定式**数组（`! -name …`），所以 `find . -type f "${_DIGEST_EXCL[@]}"`
#   得到的是**进指纹的那一侧**（`_SRC_DIGEST` 正是这么用的）。
#   ★ Cycle 357 实测踩到：第一版直接把那个结果当成「被排除集」⇒ 拿包的 3625 件
#     去和**整棵树 3879 件**比，报出**上千条假红**（包里本来就有源树的拷贝）。
#   ⇒ 正确做法：`被排除 = 全集 − 进指纹集`。谓词仍只有**一个**定义点（同 `_DIGEST_EXCL`）。
_t_all=$(mktemp) && _t_fp=$(mktemp) && _t_ex=$(mktemp) && _t_pe=$(mktemp) && _t_pk=$(mktemp) \
  || { rm -f "${_t_all:-}" "${_t_fp:-}" "${_t_ex:-}" "${_t_pe:-}" "${_t_pk:-}"; say '★★ mktemp 失败 ⇒ 行为守卫无法执行 ⇒ 中止'; exit 21; }
( cd "$ROOT" && find . -type f 2>/dev/null | LC_ALL=C sort ) > "$_t_all" \
  || { rm -f "$_t_all" "$_t_fp" "$_t_ex" "$_t_pe" "$_t_pk"; say '★★ 枚举全树失败 ⇒ 中止'; exit 21; }
( cd "$ROOT" && find . -type f "${_DIGEST_EXCL[@]}" 2>/dev/null | LC_ALL=C sort ) > "$_t_fp" \
  || { rm -f "$_t_all" "$_t_fp" "$_t_ex" "$_t_pe" "$_t_pk"; say '★★ 枚举指纹集失败 ⇒ 中止'; exit 21; }
LC_ALL=C comm -23 "$_t_all" "$_t_fp" > "$_t_ex"
# 两边都归一成「md5 ⟷ 文件名」两列：路径不可比（源树 vs 包内分桶不同），**同名同内容**才可比。
( cd "$ROOT" && tr '\n' '\0' < "$_t_ex" | xargs -0 -r md5sum 2>/dev/null ) \
  | awk '{h=$1; b=$2; sub(/.*\//,"",b); if (b!="") print h"\t"b}' | LC_ALL=C sort -u > "$_t_pe"
( cd "$PKG" && find . -type f -print0 2>/dev/null | xargs -0 -r md5sum 2>/dev/null ) \
  | awk '{h=$1; b=$2; sub(/.*\//,"",b); if (b!="") print h"\t"b}' | LC_ALL=C sort -u > "$_t_pk"
_n_all=$(wc -l < "$_t_all"); _n_fp=$(wc -l < "$_t_fp"); _n_ex=$(wc -l < "$_t_ex"); _n_pkg=$(wc -l < "$_t_pk")
_n_exempt=0; _n_hit=0; _hits=""
while IFS=$'\t' read -r _h _b; do
  [ -n "$_b" ] || continue
  case " $_BEH_EXEMPT " in *" $_b "*) _n_exempt=$((_n_exempt+1)); continue ;; esac
  _n_hit=$((_n_hit+1))
  [ "$_n_hit" -le 20 ] && _hits="$_hits $_b($_h)"
done < <(LC_ALL=C comm -12 "$_t_pe" "$_t_pk")
rm -f "$_t_all" "$_t_fp" "$_t_ex" "$_t_pe" "$_t_pk"
if [ "$_n_hit" -gt 0 ]; then
  [ "$_n_hit" -le 20 ] || _hits="$_hits …（共 ${_n_hit} 件，此处只列前 20）"
  # ★ 反引号不得落进双引号（本 loop 已复发 4 次）⇒ 单引号拼接。
  say '★★ 包内存在**与「被指纹排除」的源树文件同名同内容**的件 ⇒'"$_hits"
  say '★★ 含义：这些件对指纹不可见、却在包字节里可见 ⇒ 同指纹可能打出不同 zip，且成因永不可诊断'
  say '★★ 修法两条（任选）：①把它按**名单**移出 `_DIGEST_EXCL`、让它进指纹；②让本脚本**就地生成**它（参照 `gen_manifest.sh`）⇒ 中止'
  exit 21
fi
say "行为核对通过：包内 ${_n_pkg} 件 ⟷ 源树被排除 ${_n_ex} 件（全树 ${_n_all} − 进指纹 ${_n_fp}）；同名同内容者零；豁免 ${_n_exempt} 件（${_BEH_EXEMPT}）"
if ! find "$PKG" -exec touch -h -d "@$FIXED_EPOCH" {} + ; then
  say "★★ mtime 归一失败 ⇒ 包不可能可复现 ⇒ 中止"; exit 16
fi
say "mtime 已归一：整包成员统一为 @$FIXED_EPOCH（$(date -u -d "@$FIXED_EPOCH" "+%Y-%m-%dT%H:%M:%SZ")）；TZ=$TZ"

# —— ⑨ 打包 ——
cd "$PKGDIR"
rm -f "$ROOT/SGMN_LOOP_full.zip" "$ROOT/LOOP_REPORT_full.zip"
# ★ DEF-26P-10（补）：`zip` 的 stderr 被丢弃 + 未校验产物 ⇒ 曾出现 **zip 为空而日志仍打印「结束」**。
#   ⇒ 不吞 stderr；产物必须存在且非空，否则**中止并且不打印成功横幅**。
# ★ `-X`（P135-31）：去掉成员的多余扩展字段（尤其 info-zip 默认写入的 `UT` 通用时间字段），
#   只留 DOS 时间位；配合上面的 mtime 归一与 `TZ=UTC`，让同一份内容产出同一串字节。
# ★★★ P135-50（Cycle 310，决定二百九十九）：**成员顺序改由构造保证**，不再交给 readdir。
#   实测链条（本轮定量吻合）：`cp -f "$ROOT"/.ops/* ...` 的 **glob 展开顺序吃 locale**
#     → cp 的**创建顺序** → 暂存区目录的 **readdir 顺序** → `zip -r` 的**成员顺序**。
#   ★ 实测 `zip -X -qr <dir>` 本身**不吃 locale**（两种 locale 成员序与 md5 全同）——
#     它照 readdir 走，所以真正变量在上游的 glob。
#   ★ 症状形态：**内容 0 处不同、成员集合相同、仅 1 个成员换了位置**（
#     `formal_incremental.json` 与 `formal_incremental_DIR19_full.json` 相邻，
#     `.`(0x2E) vs `_`(0x5F) 在 C 序分得开、在字典序里都是标点被忽略 ⇒ 分岔）。
#   ⇒ 不再锁 glob（脆弱：将来任何新 glob 都会重新引入），改为**显式排序后经 -@ 喂给 zip**：
#     成员顺序 = `LC_ALL=C sort` 的输出 ⇒ 与 locale、readdir、创建序**全部无关**。
#   ★ 隔离副本实测等价：成员**集合相同（含目录条目）**、**内容相同**、**大小相同**（600 B/600 B）。
if ! { find SGMN_LOOP_PACKAGE -not -path "*__pycache__*" -not -name "*.pyc" | LC_ALL=C sort \
        | zip -X -q -@ "$ROOT/SGMN_LOOP_full.zip"; }; then
  say "★★ zip 返回非零 ⇒ 中止"; exit 6
fi
_SZ=$(stat -c%s "$ROOT/SGMN_LOOP_full.zip" 2>/dev/null || echo 0)
if [ "${_SZ:-0}" -le 0 ]; then
  say "★★ 完整包为空（${_SZ:-0} B）⇒ 中止，不产出/不报告成功"; exit 6
fi
if ! cp -f "$ROOT/SGMN_LOOP_full.zip" "$ROOT/LOOP_REPORT_full.zip"; then
  say "★★ LOOP_REPORT_full.zip 复制失败 ⇒ 中止"; exit 6
fi
say "SGMN_LOOP_full.zip = $(stat -c%s "$ROOT/SGMN_LOOP_full.zip") B  md5=$(md5sum "$ROOT/SGMN_LOOP_full.zip" | cut -d' ' -f1)"

# —— ⑩ 解压自检 + 逐文件 md5 复核 ——
rm -rf "$PKGDIR/_vfy" && mkdir -p "$PKGDIR/_vfy" && cd "$PKGDIR/_vfy"
unzip -q "$ROOT/SGMN_LOOP_full.zip"
cd SGMN_LOOP_PACKAGE
md5sum -c /tmp/_full_mf.txt > /tmp/_full_check.txt 2>&1
OK=$(grep -c ": OK$" /tmp/_full_check.txt)
BAD=$(grep -c ": FAILED$" /tmp/_full_check.txt)   # ★ 只匹配行尾的 FAILED（文件名里含 "FAILED" 不算失败）
say "全包 md5 复核：OK=$OK  FAILED=$BAD"
if [ "$BAD" != "0" ] || [ "$OK" != "$N" ]; then
  grep FAILED /tmp/_full_check.txt | head -10
  say "★★ 复核未通过（OK=$OK / 期望 $N，FAILED=$BAD）⇒ 中止，**不打印成功横幅**"
  exit 5
fi
# ★ DEF-26P-11：`md5sum -c` 只证明**清单内** N 个文件匹配；**清单外的条目不会被发现**。
#   实测 zip 非目录条目 = N + 1（唯一例外：包内自描述清单 `./00_MANIFEST.md`，其自身无法自列）。
#   ⇒ 显式数**非目录条目**并与 N+1 对齐；差集必须恰为 `./00_MANIFEST.md`，否则**中止**（不许靠改计数文字圆场）。
_NDIR=$(unzip -Z1 "$ROOT/SGMN_LOOP_full.zip" | grep -vc "/$")
if [ "$_NDIR" != "$((N+1))" ]; then
  say "★★ zip 非目录条目 $_NDIR != N+1（$((N+1))）⇒ 有清单外文件或多出/缺失 ⇒ 中止"
  unzip -Z1 "$ROOT/SGMN_LOOP_full.zip" | grep -v "/$" | sed 's|^SGMN_LOOP_PACKAGE/||;s|^|./|' | LC_ALL=C sort > /tmp/_z2.txt
  awk '{print $2}' /tmp/_full_mf.txt | LC_ALL=C sort > /tmp/_m2.txt
  say "  包内但清单缺：$(comm -23 /tmp/_z2.txt /tmp/_m2.txt | tr '\n' ' ')"
  say "  清单有但包内缺：$(comm -13 /tmp/_z2.txt /tmp/_m2.txt | tr '\n' ' ')"
  exit 8
fi
_EXTRA=$(unzip -Z1 "$ROOT/SGMN_LOOP_full.zip" | grep -v "/$" | sed 's|^SGMN_LOOP_PACKAGE/||;s|^|./|' | LC_ALL=C sort | LC_ALL=C comm -23 - <(awk '{print $2}' /tmp/_full_mf.txt | LC_ALL=C sort))
if [ "$_EXTRA" != "./00_MANIFEST.md" ]; then
  say "★★ 清单外条目不是唯一的 ./00_MANIFEST.md（实测：$_EXTRA）⇒ 中止"; exit 8
fi
say "zip 非目录条目 = $_NDIR = N(=$N) + 1（唯一例外 ./00_MANIFEST.md，自描述清单）"

# —— ⓫ 边界自述的两道闸门（`P135-29`）——
# ★★ 为何必须在这里验、而不仅仅在生成时自检：
#   ① **门A**（声明集合 == 重算集合）——两侧数据源**不同**：生成侧读**暂存目录**，
#      本处读**成品 zip**（读者真正拿到的东西）⇒ 站位不同才能发现「暂存对、打出来不对」。
#   ② **门B**（`DIRECTION_*.md`/`VERDICT*.md` 不得出现在缺席集合）——
#      ★ 这是本条存在的根本理由：Cycle 291 实测 `DIRECTION_rev26s_v12.md`（冻结卡 rev 1.2）
#      只存在于源树**根级**，`revolve/DIR-26S/` 里缺它 ⇒ 包内 DIR-26S 只有 v10/v11/v13/v14，
#      **v12 整版缺席**。门A 抓不到：它比的是「`00_SCOPE.md` 的声明」vs「同一次 `compute()` 的重算」，
#      两侧都来自同一次枚举 ⇒ v12 在两侧都算「缺席」⇒ 两侧一致 ⇒ 绿；
#      ★ 门A 是**自述一致性**断言，**无权过问「缺席这件事本身对不对」**。
#      门B 抓得到 —— ★ 但要说准它靠什么抓到：门B 问的是「**内容在不在包内任一位置**」
#      （`if d in md5set`，与**路径无关**）；v12 是**整版不在包内任何位置** ⇒ 被**内容缺席**抓到。
#      ★★ `P135-37`：旧版此处写「它问的是卡片在不在包里，**不是**内容存不存在」——与代码相反，已纠正；
#      门B 的真实射程与**它不管的三件事**见 `scope_boundary.py` 模块 docstring。
if ! "$PY" "$SCOPE_TOOL" verify "$ROOT/SGMN_LOOP_full.zip" "$ROOT"; then
  say "★★ 边界自述校验失败（门A 声明≠实际 / 门B 卡片缺席）⇒ 中止，**不打印成功横幅**"; exit 14
fi
# —— ⓬ ★★★ 可复现性闸门（`P135-31` · Cycle 300）——
# ★★ 为什么需要它：本脚本每次 `rm -rf` 后从零重建暂存目录，`cp -f` 把 mtime 设成**拷贝时刻**
#   ⇒ **全部 4207 个成员**的 mtime 每次打包都不同（实测 diff 行 8414 = 4207×2）；
#   叠加 4 处 `date -u` 内嵌（本脚本 41/194/252 + repack.sh 159）
#   ⇒ zip 的 md5 每次不同，实测 `f1671f68` → `95b85273` → `9a280b9e`。
#   后果（`P135-31` §动机）：**拿不到固定的包指纹** ⇒ 无法对外声明「这就是那个包」，
#   两块盘上的同一版本无法判定是否同源；与「一切皆留档」的可核性直接冲突。
# ★ 本闸门是「可复现」的**操作化定义**：同一份源内容两次打包，zip md5 必须相同。
# ★★ 为什么 `SRC_DIGEST` 要**排除** `MANIFEST.md`、`*.zip`、`.ops_pack.log`、`.ops/state/`、`.ops/archive/`：
#   它们全是**本脚本/repack 的产物**，不是输入。不排除的话，旧代码下 `SRC_DIGEST` 会跟着
#   内嵌时间戳 / 日志一起变 ⇒ 断言**永远不会红** ⇒ 违反「它必须能红」（判据①）。
#   这不是放水，是把「输入」定义准。★ 实测（Cycle 300）：排除上述各项后，两次 repack 间
#   源树里有且仅有 `./.ops_pack.log` 在变（diff 2 行 = 该件新旧各一行，其余 3711 件全同）。
#   ★★ 刻意**不**用宽泛的 `! -name "*.log"` —— 树里 `dir*/`、`revolve/` 下的实验日志是
#   **包的输入**，若被这条排除扫掉，指纹就看不见它们被改。
# ★ 记录落在 `.ops/state/`：**既不在包内**（zip 只打 `SGMN_LOOP_PACKAGE`），
#   也**不进 `MANIFEST.md`**（其对 `.ops*` 显式排除）⇒ 写它不会反过来改变包的字节（不自指）。
_BL=$ROOT/.ops/state/build-log.tsv
mkdir -p "$ROOT/.ops/state" || { say "★★ 无法创建 .ops/state ⇒ 可复现性闸门无从留档"; exit 15; }
_SRC_DIGEST=$(
  # ★★★ P135-63：谓词改为引用上方**唯一定义点** `_DIGEST_EXCL`（原先在此就地内联一份 ⇒
  #   与守卫各写一份，任一处改动都会让「被守的对象」与「守卫」脱钩）。
  cd "$ROOT" && find . -type f "${_DIGEST_EXCL[@]}" \
    | LC_ALL=C sort | while IFS= read -r _f; do md5sum "$_f"; done
) 
_SRC_DIGEST=$(printf '%s\n' "$_SRC_DIGEST" | md5sum | cut -d' ' -f1)
# ══════════════════════════════════════════════════════════════════════════════
# ★★★ 指纹打印契约（`P135-58` · Cycle 315 · 决定三百〇四）：
#   **任何**结论路径打印指纹时，一律写成 **`源树指纹=<32 hex>`**（无空格、紧接 `=`），
#   不得再出现 `源树指纹 X` 或 `指纹 = X` 这类变体。
#
# ★★ 为何这不是风格问题（实测，不是设想）：改造前同一个 `_SRC_DIGEST` 被印成两种形式 ——
#   · 通过路径：`源树指纹 0b38af46…`（空格，无等号）
#   · 报红路径：`指纹 = 0b38af46…`（有等号，无「源树」）
#   ⇒ 用**只认一种**的正则去审计时，两路各自返回空串，而空串看起来像「指纹不同」。
#   实测（`/tmp/p158_old_pass.log` / `/tmp/p158_old_red.log`）：
#     `指纹 = [0-9a-f]{32}`      → pass=**空** / red=命中
#     `源树指纹 [0-9a-f]{32}`     → pass=命中 / red=**空**
#   ⇒ 一个看起来正确的检查器，在**两种结论上各错一次**，且错得一模一样（都报「对不上」）。
#
# ★ 过渡兼容：唯一正则 `指纹[[:space:]]*=?[[:space:]]*([0-9a-f]{32})` 同时匹配
#   旧 `源树指纹 X` / 旧 `指纹 = X` / 新 `源树指纹=X` 三式（已在旧两式上实测通过）⇒
#   **历史日志不失效**，不需要任何改写（旧日志一并留档）。该正则已写进 `.ops/ENV-NOTES.md`。
#
# ★ 本契约**只约束打印形态**：`_SRC_DIGEST` 的算法、`(指纹, epoch)` 的键、闸门判定逻辑
#   **一个字都不改**（任务书边界）。下面的 `_dsay` 就是这个唯一出口。
_dsay() { say "      源树指纹=$_SRC_DIGEST  epoch=$FIXED_EPOCH  $*"; }
_ZIP_MD5=$(md5sum "$ROOT/SGMN_LOOP_full.zip" | cut -d' ' -f1)
_ZIP_BYTES=$(stat -c%s "$ROOT/SGMN_LOOP_full.zip")
_UTC_NOW=$(date -u "+%Y-%m-%d %H:%M:%S")

# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P135-53（Cycle 313 · 决定三百〇二）跨树比对 —— 让 Cycle 300 那道闸门**真正生效**
#
# ★★ 为什么需要它（不是加功能，是补一个从未被用上的能力）：`P135-52` 做阳性对照时实测到
#   `_SRC_DIGEST` **相同**（c3f8b6a4…）而 zip md5 **不同**（5eece328… vs af78671d…）——
#   **这正是「不可复现」的症状**，正是本闸门本来要抓的东西。它没抓到，是因为它只在
#   `$ROOT/.ops/state/build-log.tsv` 这**一棵树自己的私有台账**里查上一次 ⇒
#   跨机 / 跨副本 / 「文件被删后重建」这三类场景**一次都抓不到**（那天只打了「首次记录」）。
# ★ 支点（必须原样保留）：闸门的**键** = 源树指纹（`:720-728` 用 `LC_ALL=C sort` ⇒ 对创建序**免疫**，
#   构造性而非巧合）；**值** = zip md5（对创建序**敏感**）。这个不对称正是检测力所在。
#
# ★★★ 为什么不改变单树语义（硬要求，判据①）`SGMN_BUILD_LOG` **未设**时，下面整块**一条命令都不执行**
#   （首行 `[ -n "$_SHARED_BL" ] || … ` 直接跳过）⇒ 与 `Cycle 300` 的实现**逐字一致**。
# ★★★ 为什么放在**本树比对之前**（`§3.2`）：本树核对只报「同树两次」，跨树核对是**更强**的判据。
#   若放在后面，输出会出现「✓ 可复现性断言通过」紧跟「★★★ 跨树不可复现」——**自相矛盾**。
#
# ★ 诚实边界（写进代码，不只是写进文档）：
#   ① 只解决「跨树可比」，**不**解决「发现休眠点」—— 若某处 readdir 依赖在本文件集下不活跃，
#      它仍不产生差异 ⇒ 本闸门**仍然看不见**（与 `P135-52` §8-1 同一个洞）。
#   ② **跨 epoch 一律不比**：同内容 + 不同 epoch 打出的包本来就不同（`FIXED_EPOCH` 直接进 zip 字节），
#      与「顺序依赖」**不可区分** ⇒ 主动放弃该区间。**不得**把「跨 epoch 没报红」读成「没问题」。
#   ③ 共享台账是**信任输入**：若被伪造/手工编辑，红绿都没有意义。本机制**不做**台账签名。
#   ④ `_SRC_DIGEST` 算法**一个字都不改** —— 它对序免疫正是支点。
# ══════════════════════════════════════════════════════════════════════════════
# ★ `_SHARED_BL` / `_shared_w` / `_tag_out` / `_ROOT_TAG` 已在 `:108` 附近的 **fail-fast 段**
#   解析并校验完毕（自指拦截在那里就 `exit 16` 了）⇒ 此处**只做比对与写入**，不重复解析。
if [ -n "$_SHARED_BL" ]; then
  # ★ 可写性：文件存在 ⇒ 判文件本身；不存在 ⇒ 判父目录（只 `mkdir -p` 父级，不预先建文件）。
  if [ -e "$_SHARED_BL" ]; then
    [ -w "$_SHARED_BL" ] && _shared_w=1
  else
    mkdir -p "$(dirname "$_SHARED_BL")" 2>/dev/null
    [ -w "$(dirname "$_SHARED_BL")" ] && _shared_w=1
  fi
  # ★★ 合并读两份台账：本树 `_BL` + 共享 `_SHARED_BL`。
  #   为何本树也要读：若同一棵树换过 `SGMN_ROOT` 路径重打，它的旧行只在本树台账里。
  # ★ 用 awk 双文件**流式**读，不落任何临时文件（避免在磁盘上留中间态）。
  _xtree=$(awk -F'\t' -v d="$_SRC_DIGEST" -v e="$FIXED_EPOCH" -v z="$_ZIP_MD5" \
             '$5==d && $6==e && $2!=z' "$_BL" "$_SHARED_BL" 2>/dev/null)
  _tag_out=${_ROOT_TAG:-?}
  if [ -n "$_xtree" ]; then    _xt_n=$(printf '%s\n' "$_xtree" | grep -c .)
    # ★ 第一条冲突的 md5 单独取出：下面的 `while` 在管道里跑（**子 shell**），
    #   循环内变量传不出来 ⇒ 豁免标记必须在此处先取到。
    _xt_first_m=$(printf '%s\n' "$_xtree" | head -1 | cut -f2)
    say "★★★ 跨树不可复现：**源树指纹与 epoch 都相同**，但 zip md5 不同"
    say "      本次 = $_ZIP_MD5（$_ZIP_BYTES B / 非目录 $_NDIR）树 = ${_ROOT_TAG:-?}"
    _dsay "冲突记录=$_xt_n 条"
    printf '%s\n' "$_xtree" | head -5 | while IFS=$'\t' read -r _t _m _b _n _d _e _tag; do
      say "      对方 = ${_m}（${_b} B / 非目录 ${_n}）@ ${_t} 树 = ${_tag:-(未标注)}"
    done
    [ "$_xt_n" -gt 5 ] && say "      …另有 $((_xt_n - 5)) 条未列出（只列前 5 条，总数见上）"
    say "    ⇒ 同一份内容在不同树上打出不同的包 ⇒ **顺序/环境依赖**（P135-31 判据①的跨树版）"
    if [ "${SGMN_REPRO_STRICT:-1}" = "0" ]; then
      # ★★ 豁免：**必须留可见痕迹**（`§3.4`）—— 控制台显眼 + 台账第 7 列打标，不得静默。
      say "★★★★ 已豁免（SGMN_REPRO_STRICT=0）：继续打包，但**该冲突已记入共享台账**"
      say "         豁免不是放过：第 7 列会写成 [WAIVED vs <对方前8位>]，可 grep 审计"
      _tag_out="${_ROOT_TAG:-?} [WAIVED vs ${_xt_first_m:0:8}]"
    else
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" "$_SRC_DIGEST" "$FIXED_EPOCH" "${_ROOT_TAG:-?}" >> "$_BL" 2>/dev/null
      [ "$_shared_w" = "1" ] && printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" "$_SRC_DIGEST" "$FIXED_EPOCH" "${_ROOT_TAG:-?}" >> "$_SHARED_BL" 2>/dev/null
      say "★★ 中止，**不打印成功横幅**（EXIT trap 会撤走本次产物）"; exit 15
    fi
  else
    say "✓ 跨树比对通过：源树指纹=$_SRC_DIGEST epoch=$FIXED_EPOCH 下，历史台账中无 zip md5 冲突"
    [ "$_shared_w" = "1" ] || say "★★ 共享台账不可写（$_SHARED_BL）⇒ 本次**未做跨树写入**（降级，非静默跳过）"
    _tag_out=${_ROOT_TAG:-?}
  fi
  # ★ 写入延后到本树判据之后（与本树行一起落），避免本树红时留下「跨树已过」的孤立行。
fi

# ★★ 指纹的**键**是 (源树指纹, mtime 归一值)：`SOURCE_DATE_EPOCH` 变了会**合法地**
#   改变 zip 字节，此时不该判"不可复现"。实测（Cycle 300）：只按源树指纹比对时，
#   把 epoch 从 946684800 改成 1234567890 立刻触发**假红**。
#   ⇒ 记录行加第 6 列 epoch，比较时要求 epoch 也相同。
_prev_zip=$(awk -F'\t' -v d="$_SRC_DIGEST" -v e="$FIXED_EPOCH" '$5==d && $6==e{last=$2} END{if(last!="")print last}' "$_BL" 2>/dev/null)
if [ -n "$_prev_zip" ] && [ "$_prev_zip" != "$_ZIP_MD5" ]; then
  say "★★★ 可复现性断言失败：源树指纹=$_SRC_DIGEST 未变，而 **zip md5 变了**"
  say "      上次 = $_prev_zip"
  say "      本次 = $_ZIP_MD5（$_ZIP_BYTES B / 非目录 $_NDIR）"
  say "    ⇒ 同一份内容打出不同的包 ⇒ **不可复现**（P135-31 判据①）"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" "$_SRC_DIGEST" "$FIXED_EPOCH" >> "$_BL"
  # ★ P135-53：本树红的分支也写共享台账 —— 否则共享台账会**漏掉失败记录**（只留成功行）。
  if [ -n "$_SHARED_BL" ] && [ "${_shared_w:-0}" = "1" ]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" \
      "$_SRC_DIGEST" "$FIXED_EPOCH" "${_tag_out:-(${_ROOT_TAG:-?})}" >> "$_SHARED_BL" 2>/dev/null
  fi
  say "    ★ 本次实测已记入包外台账 .ops/state/build-log.tsv（不入包、不进 MANIFEST，故不自指）"
  say "★★ 中止，**不打印成功横幅**"; exit 15
elif [ -n "$_prev_zip" ]; then
  say "✓ 可复现性断言通过：源树指纹=$_SRC_DIGEST epoch=$FIXED_EPOCH 的两次打包 zip md5 相同（$_ZIP_MD5）"
else
  say "可复现性：源树指纹=$_SRC_DIGEST epoch=$FIXED_EPOCH 首次记录（无历史可比）⇒ 本次仅记录"
fi
# ★ 保留「这个包是什么时候打的」：写进**包外**台账（判据 (a) 的硬要求）
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" "$_SRC_DIGEST" "$FIXED_EPOCH" >> "$_BL"
# ★★ P135-53：共享台账在这里**一起落**（第 7 列 = 树标签；豁免时带 `[WAIVED vs …]` 标记）。
#   ★ 为何延到这里：本树与跨树的结论都已定 ⇒ 一行同时携带两者，不会出现
#     「跨树已过、本树却红」的孤立行（本树红的分支 `exit 15` 已在上面，走不到这里）。
if [ -n "$_SHARED_BL" ] && [ "${_shared_w:-0}" = "1" ]; then
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$_UTC_NOW" "$_ZIP_MD5" "$_ZIP_BYTES" "$_NDIR" \
    "$_SRC_DIGEST" "$FIXED_EPOCH" "${_tag_out:-${_ROOT_TAG:-?}}" >> "$_SHARED_BL" 2>/dev/null \
    && say "跨树台账已追加：$_SHARED_BL（树 = ${_tag_out:-${_ROOT_TAG:-?}}）"
fi
say "打包时刻已记入包外台账：.ops/state/build-log.tsv（$_UTC_NOW UTC）"

say "===== 完整包重建结束（校验通过）====="
# ★ P135-45：走到这里才算**通过** ⇒ 置成功标志，EXIT trap 才放过这两个包。
#   ★ 必须在**最后一行 say 之后**：若那句 say 自己失败（rc≠0），仍应撤走产物。
_BUILD_OK=1
exit 0