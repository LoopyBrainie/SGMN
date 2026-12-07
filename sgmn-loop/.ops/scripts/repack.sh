#!/bin/bash
# DIR-18 · 打包：更新 DIR-18_artifacts.zip / 两个 full zip / MANIFEST，并逐文件 md5 复核
set -u
# ★ 路径可移植（2026-11-07）：原实现硬编码 `/workspace/sgmn-loop`（旧沙箱布局）⇒
#   实验卷上运行时报错 ⇒ ⇒ 改为**环境变量优先 + 默认当前工作区**（不改变任何逻辑）。
ROOT=${SGMN_ROOT:-/home/ec2-user/sgmn-loop}
LOG=$ROOT/.ops_pack.log
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# ★★★ `Cycle 397`（`DEF-397-06`）：**实验在跑时禁止打包**。
#   实测（`Cycle 397` 05:00）：剂量扫描 04:57 启动，05:00 跑 `repack` ⇒ 门C 报
#   `dir137/out/dose137.json` 与 `dir137/out/dose137.log` **内容不在包内**。
#   ★ 根因**不是** `SRC_LIST` 漏件（它是 `dir*` 通配、已覆盖 `out/`），而是**并发竞态**：
#     日志正被写入 ⇒ 枚举时刻的 md5 ≠ 打包时刻的内容 ⇒ 归档里是**半截**文件。
#   ★★ 危险之处：MANIFEST 在**同一时刻**生成 ⇒ 两边自洽 ⇒ `md5sum -c` **事后永远抓不到**
#      这份损坏。只有门C 的"内容在场"判据能抓。⇒ 必须在源头拦。
#   ★ 判据 = GPU 上有计算进程。**不用 `pgrep -f`**（会自匹配，见 `DEF-392-04`）。
if [ "${SGMN_ALLOW_LIVE_PACK:-0}" = "1" ]; then
  # ★★★ `P410-1`（`Cycle 411`）：**开了就必须说**。
  #   ★ 为什么不能只在「真拦下了东西」时打：本变量的语义是「把一道硬门**整条关掉**」，
  #     而不是「把某次拦截放行」。只要 `=1`，硬门就**不在**了 —— 不管此刻有没有 GPU 进程、
  #     也不管本机有没有 `nvidia-smi`（两个条件任一不满足，旧代码就连判都不判）。
  #     ⇒ 沉默点选在这里，不选在 `_live>0` 分支里。
  #   ★★ 为什么必须说话（`TEST-HOOKS.md` 不变量）：`调试` 类入口都**减少**正常工作，
  #     「减少而不声明」会让「**没跑**」与「**通过**」在退出码上同形 —— 这正是 `P135-66`/
  #     `P135-61` 与 `DEF-397-06` 的同一失败类。
  #   ★ 为什么这句话不会污染包指纹（`P135-31`）：`say` 写的是 `$ROOT/.ops_pack.log`，
  #     实测 `MANIFEST.md` 里该文件计数 = **0** ⇒ 在包外，不参与 md5。
  say "⚠ SGMN_ALLOW_LIVE_PACK=1 ⇒ 已关闭『实验在跑时禁止打包』硬门（后果自负：半截日志 + \`md5sum -c\` 抓不到）"
fi
if [ "${SGMN_ALLOW_LIVE_PACK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  _live=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  if [ "${_live:-0}" -gt 0 ]; then
    say "★★ 检测到 ${_live} 个 GPU 计算进程 ⇒ **实验正在写 dir*/out/**，此时打包会产出"半截"日志且事后无法检出 ⇒ 中止。"
    say "   ★ 等实验结束再打包；确实要打包请显式设 SGMN_ALLOW_LIVE_PACK=1（后果自负）。"
    exit 13
  fi
fi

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

say "===== DIR-18 打包开始 ====="

# ---------- ⓪-0 ★★★ SNAP_PIN：把「保留」与「验证」解耦（`P135-58` · Cycle 315 · 决定三百〇四）----------
# ★★★ 动机（`P135-55` 实测踩到，不是设想）：该轮为判据 C1 连打 **41 次**包，而 §⓪ 的修剪
#   只留 `SGMN_SNAP_KEEP`（默认 **5**）代 `SGMN_LOOP_full_g*.zip` ⇒ **上一轮交付包被剪掉**，
#   做逐成员归因时**没有基线**，只好把树还原成上一轮状态重打一次才取回。
#   ⇒ 根因**不是**「KEEP 太小」，而是：**任何「连跑 N 次」的判据都会消耗保留窗口**，
#     而 **N 与 KEEP 之间没有任何关联机制** —— N>KEEP 时基线**必死**且**毫无提示**。
#
# ★★ 为什么解是「显式钉住」而**不是**「把 KEEP 调大」（任务书要求交代这条）：
#   调大只是把临界点推远，`N` 仍是**无上界**的（"连跑 20 次"vs"连跑 200 次"没有原则区别）；
#   而每份包 ≈ 55 MB、`/mnt/sgmn` 实测 **20 G**（`P135-55` 终态已用 22%）⇒ 不修剪约 160 次就打满卷。
#   ⇒ 调大 = 把「必然发生」换成「晚点发生」，并让卷的余量**随验证强度**漂移。
#   显式钉住则相反：**增长速率 = 人的决策速率**，而不是验证循环的转速。
#
# ★★ 为什么钉住件叫 `_pinned_*` 而不叫 `SGMN_LOOP_full_g*`：§⓪ 的修剪 glob 是
#   `SGMN_LOOP_full_g*.zip` ⇒ `_pinned_` 前缀**天然在家族之外**。但这个「天然」必须被**显式守住**：
#   若将来有人改了修剪前缀或钉住前缀，机制会把自己刚钉的基线**交给修剪器剪掉**，
#   而它的输出长得**完全正常**（同 `P135-55` 的 A1/A3 教训：装置没在工作，输出与工作正常同形）。
#   ⇒ 下面 `_do_pin` 里有一条**命名自检**：钉住件名一旦落进修剪家族就**拒绝**（rc=17）。
#
# ★★ 另两条语义（都不是审美）：
#   · **同 tag 同内容 ⇒ 幂等 no-op**（不复制、不新建第二份）：连跑时反复钉同一份基线不该增殖。
#   · **同 tag 不同内容 ⇒ 拒绝覆盖（rc=19）**：静默替换基线，与静默删除基线是**同一个失败模式**，
#     只是更难发现 —— 事后 md5 变了，而**没有任何日志说它变了**。
#
# ★★ 为什么这一段放在**树差闸门之前**：钉住是**保存现状**的动作，它不该因为「git 参照清单过期」
#   而被拒绝。把「留证据」挂在「检查」的后面，等于**在最需要留证据的时刻拒绝留证据**
#   （同族：`P135-55` §7.7-④ 那次「fail-fast 把交付包撤走了」）。
#   ⇒ `--pin-only` 因此能在**任何**树状态下工作。
_pin_only=0
_pin_arg=""
_pin_tag_next=0
for _a in "$@"; do
  if [ "$_pin_tag_next" = "1" ]; then _pin_tag_next=0; _pin_arg=$_a; continue; fi
  case "$_a" in
    --pin-only)    _pin_only=1; _pin_tag_next=1 ;;   # ★ 空格式：`--pin-only <tag>`
    --pin-only=*)  _pin_only=1; _pin_arg=${_a#--pin-only=} ;;
    *) say "★★ 未知参数：$_a（本脚本只接受「--pin-only [<tag>]」或「--pin-only=<tag>」）"; exit 2 ;;
  esac
done

do_pin() {   # $1 = tag
  _p_tag=$1
  case "$_p_tag" in
    '') say "★★ 钉住需要 tag（「--pin-only=<tag>」或「SGMN_SNAP_PIN=<tag>」）⇒ 中止"; return 17 ;;
        *[!A-Za-z0-9._-]*) say "★★ 非法 tag：'$_p_tag'（只允许 [A-Za-z0-9._-]）⇒ 中止"; return 17 ;;
  esac
  _p_dir=$ROOT/.ops/archive
  _p_root=$ROOT/SGMN_LOOP_full.zip
  _p_dst=$_p_dir/_pinned_$_p_tag.zip
  # ★★ 命名自检（见本节注释）：钉住件绝不能落进 KEEP 的修剪家族
  case "$(basename "$_p_dst")" in
    SGMN_LOOP_full_g*) say "★★ 钉住件名会落进 KEEP 修剪家族 ⇒ **拒绝**（机制不得自毁）"; return 17 ;;
  esac
  [ -f "$_p_root" ] || { say "★★ 无根级全量包可钉（$_p_root 不存在）⇒ **钉住失败**（不得把「没钉」记作「已钉」）"; return 17; }
  mkdir -p "$_p_dir" || { say "★★ 无法创建 $_p_dir ⇒ 钉住失败"; return 17; }
  # ★★★ P135-60（Cycle 316）：**任何比较之前先判非空**。
  #   病灶（本轮实测确认，端到端）：若两路 `md5sum` 都取不到值（盘错/半写/权限灾），
  #   则 `_p_cur` 与 `_p_old` **都是空串** ⇒ `[ "" = "" ]` **成立**
  #   ⇒ 打印「已存在且内容相同」并 `return 0` ⇒ **静默certify 一个坏基线**。
  #   ★ 这与本机制要防的事**恰好同型**（「没有任何日志说它变了」），只是在更前面一层：
  #     不是「静默替换」，而是「**静默宣布没变**」。
  #   ⇒ 空值**不可判定**，一律判红（`loop.md`：判据从未被计算不得记作 PASS/FAIL）。
  _p_cur=$(md5sum "$_p_root" 2>/dev/null | cut -d' ' -f1)
  case "$_p_cur" in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) : ;;
    *) say "★★ 无法计算根包 md5（'$_p_cur' 不是 32 位十六进制）⇒ **钉住失败**（不得把「没测到」记作「已钉」）"; return 17 ;;
  esac
  if [ -e "$_p_dst" ]; then
    _p_old=$(md5sum "$_p_dst" 2>/dev/null | cut -d' ' -f1)
    case "$_p_old" in
      [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) : ;;
      *) say "★★ 无法计算既有钉住件 md5（'$_p_old'）⇒ **钉住失败**（既有基线是否相同**无法判定**，既不能幂等也不能覆盖）"; return 17 ;;
    esac
    if [ "$_p_old" = "$_p_cur" ]; then
      say "钉住（幂等）：$(basename "$_p_dst") 已存在且内容相同（$_p_cur）⇒ 不重复复制"
      return 0
    fi
    say "★★ 钉住 tag 冲突：$(basename "$_p_dst") 已存在但**内容不同**"
    say "     既有 = $_p_old"
    say "     当前 = $_p_cur"
    say "   ⇒ **拒绝覆盖**（基线被静默替换正是本机制要防的事）⇒ 换一个 tag，或先人工确认旧钉是否可弃"
    return 19
  fi
  if cp -f "$_p_root" "$_p_dst"; then
    say "✓ 钉住：$(basename "$_p_dst")（$_p_cur / $(stat -c%s "$_p_dst") B）★ 不受 SGMN_SNAP_KEEP=${SGMN_SNAP_KEEP:-5} 修剪"
    say "   _pinned_ 家族现 $(ls -1 "$_p_dir"/_pinned_*.zip 2>/dev/null | wc -l) 份；archive 总计 $(du -sh "$_p_dir" 2>/dev/null | cut -f1)"
    return 0
  fi
  say "★★ 钉住复制失败 ⇒ 钉住失败"; return 17
}

if [ "$_pin_only" = "1" ]; then
  do_pin "${SGMN_SNAP_PIN:-$_pin_arg}"; exit $?
fi

# ---------- ⓪-钉住件索引闸门（P135-61 · Cycle 331 · 决定三百二十）----------
# ★★★ 位置是**判据的一部分**，不得下移进 143+ 的闸门链：
#   下方 `SGMN_SNAP_PIN` 分支会**当场新增**一份 `_pinned_*.zip`；闸门若在那之后再跑，
#   就会在**一次完全合法的钉住**上报「实物多一份」⇒ 误报 ⇒
#   「会误报的守卫第一次用完就被关掉」（P135-66 §1.3 的 678 vs 0 同一课）。
#   ⇒ 闸门校验的是**取用时的既有归档**，位置必须在 do_pin 之前。
#   ★ `--pin-only` 在上方已 exit，天然不进本闸门（它就是要造新钉住件）。
# ★★ 三态处理**故意不对称**（理由见 revolve/P135-61-PINS-INDEX.md §4.3）：
#   rc=1（不一致）⇒ **阻断**：索引与实物不符是**内容性缺陷**，照着它做决定会被骗。
#   rc=2（不可判定）⇒ **不阻断但要横幅**：archive/ 本就不在 git 检出与包内，
#     阻断它等于要求那两个场景必须有归档 ⇒ 不可能，且会逼人「为过闸门而伪造索引」。
say "— 钉住件索引闸门（archive/_pinned_* ⟷ .ops/PINS.md）—"
if [ -f "$ROOT/.ops/scripts/check_pins.py" ]; then
  # ★ 解释器**就地**取，不依赖 :183 的 `_py` —— 那行在本闸门**之后**才定义，
  #   直接引用会展开成空串 ⇒ `"" script.py` ⇒ rc=127 ⇒ 落进 *) 分支。
  #   那样"闸门坏了"与"闸门判红"在退出码上只差一个数，很难一眼分清。
  _pin_py="${SGMN_PY:-/opt/pytorch/bin/python3}"
  [ -x "$_pin_py" ] || _pin_py=$(command -v python3)
  _pinrc=0
  "$_pin_py" "$ROOT/.ops/scripts/check_pins.py" --check > /tmp/_pins.txt 2>&1 || _pinrc=$?
  sed 's/^/   /' /tmp/_pins.txt
  case "$_pinrc" in
    0) say "钉住件索引闸门通过" ;;
    1) say "★★ 钉住件索引**未通过**（上方已逐条点名）⇒ 打包中止。"
       say "   ★ 修法：按名补/删 .ops/PINS.md 的对应行，或跑 --list 取机械字段后人工补齐。"
       exit 21 ;;
    2) say "★ 钉住件索引**不可判定**（此处无归档可比）⇒ 不阻断，仅告示。"
       say "   ★ 不可判定 ≠ 通过：本次打包**没有**验证索引与归档的一致性。" ;;
    *) say "★★ 钉住件索引闸门**异常退出**（rc=$_pinrc）⇒ 打包中止（不得把「工具坏了」记作通过）"
       exit 21 ;;
  esac
else
  say "★ 钉住件索引闸门**跳过**：缺 .ops/scripts/check_pins.py ⇒ 不可判定（≠ 通过）"
fi

# ★ 非 --pin-only 时，`SGMN_SNAP_PIN=<tag>` 也先钉一次（钉的是**本次打包之前**那一份 ⇒ 正是「基线」语义）
if [ -n "${SGMN_SNAP_PIN:-}" ]; then
  do_pin "$SGMN_SNAP_PIN" || { say "★★ SGMN_SNAP_PIN 指定但钉住失败 ⇒ 中止（不得带着「以为钉了」继续打包）"; exit 19; }
fi

# ---------- ⓪-树差 ★★★ trainer⟷git 树差闸门（Cycle 293 · `P135-32` · 决定二百八十一）----------
# 动机（`P135-30`/决定二百八十）：该轮一次就查出 **5 件真缺口**，而它们对当时的
#   **四条断言同时是绿的**：
#     · `MANIFEST.md` 只对**已在包内**者断言 md5（`P135-29`：没行 = 永远绿）
#     · 门A 只问「声明 == 实际」（缺席被如实声明 ⇒ 绿）
#     · 门B 只问「**缺席集合**里有没有卡片」（这类文件根本没进缺席集合的生成范围）
#     · `00_SCOPE.md` 的边界只覆盖**源树根级**
#   ⇒ 打包器**只读本机树**，本机缺一个文件就只能“如实缺”⇒ 本闸门是「源里都在包里吗」
#     **唯一**的自动判断。（前九轮问的全是反向命题「包内都在源里吗」。）
# ★★ 参照侧 = **git**，而 trainer 上**没有 git** ⇒ 参照清单只能从本机 ship 过来，
#   它的**新鲜度是“运输步骤”的属性，不是本闸门的属性**。因此：
#     · 清单缺失 / 不可判定 ⇒ **一律失败**（`loop.md`：「判据从未被计算不得记作 PASS」）；
#     · 想拿到真正新鲜的参照，用**本地** `.ops/scripts/tree_gate.sh`（它从 live git 重建并 ship）。
# ★ 限制（必须写明，不得含糊）：本闸门只能保证「**打这一刻** trainer ⊇ git 参照」；
#   它**不能**保证「本机新写的、还没 commit 的文档也在」——那些连参照侧都还不在。
_census="$ROOT/.ops/scripts/tree_census.py"
_state="$ROOT/.ops/state"
_ref="$_state/git-tree-manifest.txt"
_idx="$_state/git-blob-index.txt"
_cur="$_state/tree-manifest.txt"
_py="${SGMN_PY:-/opt/pytorch/bin/python3}"
mkdir -p "$_state" 2>/dev/null || { say "★★ 无法创建 $_state ⇒ 中止"; exit 13; }
[ -f "$_census" ] || { say "★★ 缺 $_census ⇒ 无法判定（不可判定 ≠ 通过）⇒ 中止"; exit 13; }
[ -x "$_py" ] || _py=python3
if [ ! -f "$_ref" ]; then
  say "★★ 树差闸门**无法判定**：参照清单缺失（$_ref）"
  say "   ⇒ 按「从未被计算不得记作 PASS」拒绝打包（**不**以“文件不在”当绿）"
  say "   修复：在**本地**仓库跑  .ops/scripts/tree_gate.sh"
  exit 13
fi
if ! "$_py" "$_census" gen --root "$ROOT" --out "$_cur" >/dev/null; then
  say "★★ 生成被检清单失败 ⇒ 中止"; exit 13
fi
if [ -f "$_idx" ]; then
  "$_py" "$_census" cmp --ref "$_ref" --cur "$_cur" \
      --index "$_idx" --cur-root "$ROOT" 2>&1 | tee -a "$LOG"
else
  say "（无 blob 索引 ⇒ 方向2 只能按射程内 md5 分类，能力较弱；不静默降级，已如实标注）"
  "$_py" "$_census" cmp --ref "$_ref" --cur "$_cur" 2>&1 | tee -a "$LOG"
fi
_rc=${PIPESTATUS[0]}
case "$_rc" in
  0)  say "树差闸门通过：方向1 = 0（本机树 ⊇ git 参照；方向2/3 仅报告）" ;;
  20) say "★★ 树差闸门**未通过**：存在归档缺口（方向1，已逐件点名）⇒ 打包中止"; exit 13 ;;
  *)  say "★★ 树差闸门**无法判定**（cmp rc=$_rc）⇒ 打包中止（不可判定 ≠ 通过）"; exit 13 ;;
esac

# ---------- ★★★ 严格相等闸门（台账域 + 根级文档域；`P135-75` / `P135-76`）----------
# ★ 为什么是**独立**一道：`P135-33` 定「方向2/3 只报告不阻断」（它们是「谁是权威」的判断，
#   打包流程不应擅自处置）；而**这两个域的权威不含糊** —— `evidence/table.md` 与
#   `decisions/DECISIONS.md` 是**在本机编辑、再 push 到 trainer** 的 append-only 正本，
#   trainer 只是镜像 ⇒ 两边不同**一定是缺陷**（push 忘了，或 trainer 那份被人改过）。
#   根级文档同理：其中六件**被 `audit_consistency.py` 直接读**、`COVERAGE-v24.md`
#   是**终止判据的载体** ⇒ 分叉即「审计全绿」与「终止条件成立」都带未言明前提。
#   ⇒ 方向2/3 一字未动，另问一句「这两份一样吗」。
# ★★ 为什么不把它当成方向3 的一个特例：那会**改**方向3 的语义（边界），且会让
#   「台账分叉」与「正式轮写出新数据」共用一个 rc，读者区分不了。
# ★ 与 `tree_gate.sh` 的那道**不重复**：那边参照最新且主动 ship（能发现新分歧），
#   这边每次打包必跑、不可绕过（守住底线）。两者缺一不可。
# ★★★ `P135-76`：本段**不再手写件数/件名**（旧版写死「3 件」）—— 件清单与件数由
#   `tree_census.py` 从判定表生成并打印；这里再写一遍就又是一份射程。
say "— 严格相等闸门（台账域 + 根级文档域）—"
"$_py" "$_census" cmp --ref "$_ref" --cur "$_cur" --ledger-strict 2>&1 | tee -a "$LOG"
_rc_led=${PIPESTATUS[0]}
case "$_rc_led" in
  0)  say "严格相等闸门通过：逐字节相等（件数见上方『判决：绿 —— 严格相等域 N 件』；方向2/3 语义未变）" ;;
  21) say "★★ 严格相等闸门**未通过**：台账/根级文档在 git 与 trainer 之间已分叉（已逐件点名）⇒ 打包中止"
      say "   台账是唯一可带走产物、根级六件被 audit 直接读、COVERAGE-v24.md 是终止判据载体 ⇒ 不得带病打包"
      say "   MISSING 先 push，DIFF/EXTRA 先定权威再 push（**不得把正本回退成副本**）"
      exit 13 ;;
  *)  say "★★ 严格相等闸门**无法判定**（ledger-strict rc=$_rc_led）⇒ 打包中止（不可判定 ≠ 通过）"; exit 13 ;;
esac

# ---------- ⓪ 快照保留 N 代（Cycle 250 · `P134-4` · 决定二百四十）----------
# ★★★ 事故根因（`决定二百三十九` §六b）：本脚本末尾的 `rebuild_full.sh` 会**覆盖**
#   `SGMN_LOOP_full.zip`，而工作区只留这**一份**。2026-11-23 03:45 那次覆盖把 02:46
#   唯一完好的全量快照抹掉 ⇒ 290 个深层 `out/` 文件**永久丢失**。
#   ⇒ 每次 repack **先**把**现有**全量包存成一代快照（带 UTC 时间戳），只留最近 KEEP 代。
#   这样「上一次覆盖前的状态」总是还在，事故当晚不会被第二次 repack 抹掉。
# ★ 只修剪**本机制自己的家族**（前缀 `SGMN_LOOP_full_g`）：`_pinned_*.zip`（`P135-58` 钉住的基线）、
#   `_final_c163…c168.zip` 等
#   历史快照是**别的**机制留下的、也是某些深层文件的唯一来源 ⇒ **绝不能**被这里删掉。
SNAP_DIR=$ROOT/.ops/archive
KEEP=${SGMN_SNAP_KEEP:-5}
case "$KEEP" in ''|*[!0-9]*) say "★★ SGMN_SNAP_KEEP='$KEEP' 非正整数 ⇒ 退回 5"; KEEP=5 ;; esac
[ "$KEEP" -ge 1 ] || { say "★★ SGMN_SNAP_KEEP=$KEEP <1 ⇒ 退回 5"; KEEP=5; }
if [ -f "$ROOT/SGMN_LOOP_full.zip" ]; then
  mkdir -p "$SNAP_DIR" || say "★★ 无法创建 $SNAP_DIR ⇒ 无快照保护"
  _tag=$(date -u +%Y%m%dT%H%M%SZ)
  _snap=$SNAP_DIR/SGMN_LOOP_full_g$_tag.zip
  _i=1; while [ -e "$_snap" ]; do _snap=$SNAP_DIR/SGMN_LOOP_full_g${_tag}_$_i.zip; _i=$((_i+1)); done
  if cp -f "$ROOT/SGMN_LOOP_full.zip" "$_snap"; then
    say "快照保留：$(basename "$_snap")（$(stat -c%s "$_snap") B）"
  else
    say "★★ 快照复制失败 ⇒ 本次覆盖**无退路**，请先手动另存"
  fi
  # 修剪：按 mtime 新→旧，删第 KEEP+1 代及以后（**只碰 g 家族**）
  _n_before=$(ls -1 "$SNAP_DIR"/SGMN_LOOP_full_g*.zip 2>/dev/null | wc -l)
  ls -1t "$SNAP_DIR"/SGMN_LOOP_full_g*.zip 2>/dev/null \
    | tail -n +$((KEEP + 1)) \
    | while IFS= read -r _old; do rm -f "$_old" && say "修剪旧快照：$(basename "$_old")"; done
  _n_after=$(ls -1 "$SNAP_DIR"/SGMN_LOOP_full_g*.zip 2>/dev/null | wc -l)
  say "快照代数：$_n_before → $_n_after（上限 $KEEP；★ 不改动 _final_* 历史快照与 /tmp 手动另存）"
  # ★★★ P135-58：把 `N` 与 `KEEP` 的关系**变成可见的**（这才是原缺陷的病灶）。
  #   原实现里两族完全互不提及 ⇒ 连打 N 次的人**看不到**自己正在把基线推出窗口。
  #   ★ 只在「窗口已满」时提示（eviction 即将发生），不是每次刷屏 —— 恒定噪声会被无视。
  _np=$(ls -1 "$SNAP_DIR"/_pinned_*.zip 2>/dev/null | wc -l)
  say "钉住家族：${_np} 份 _pinned_*.zip（★ 不在修剪家族内）"
  if [ "$_n_after" -ge "$KEEP" ] && [ -z "${SGMN_SNAP_PIN:-}" ]; then
    say "★ 提示：g 家族已满（$_n_after/$KEEP）⇒ **下一次**打包将剪掉最旧一代。"
    say "   若要拿某个包当基线做「连跑 N 次」验证，先钉住：bash .ops/scripts/repack.sh --pin-only <tag>"
  fi
else
  say "无现有全量包（首次打包）⇒ 跳过快照"
fi

# ---------- ⓪b 自检层硬门（`P136-9` · 用户 `2026-12-07` 指令 3 第二步）----------
# ★★★ 为什么必须是**硬门**而不是"记得跑一下"：
#   在成为闸门之前，`--selftest` 的红/绿**只有人去看它时才知道** —— `P136-9` 的 17 条钉子
#   就是这样悄悄红了很久（本轮才逐条归因修好）。**不被执行的校验等于不存在。**
# ★★ 位置选择有理由：放在 ⓪ 快照**之后**、① 打包**之前**。
#   · 在快照之前 ⇒ 闸门红时**没有退路**（与 ⓪ 存在的理由相悖）；
#   · 在打包之后 ⇒ 白烧一次完整打包才发现自检层坏了。
#   ⇒ 放在这里：既有退路，又 fail-fast。
# ★★ 判「不可判定 ≠ 通过」（沿用本脚本既有口径：rc=13 阻断、工具坏不得记作通过）：
#   · `--selftest` **必须** `rc=0` 且末行是「0 不符」（只判 rc 不够：它历史上恒为 1）；
#   · `--priority` `rc=0` 通过 / `rc=1` 违规；`rc>1` ⇒ **异常**，不得当作通过。
_ccpy=/opt/pytorch/bin/python
[ -x "$_ccpy" ] || _ccpy=python3
if [ ! -f "$ROOT/.ops/scripts/check_cards.py" ]; then
  say "★★ 缺 .ops/scripts/check_cards.py ⇒ 自检层**不可判定** ⇒ 打包中止"; exit 13
fi
_st=$(mktemp) || { say "★★ 无法建临时文件 ⇒ 自检层不可判定 ⇒ 打包中止"; exit 13; }
"$_ccpy" "$ROOT/.ops/scripts/check_cards.py" --selftest > "$_st" 2>&1; _rc_st=$?
# ★★★ 三态必须**分开**（`P136-9` 自查出的第一版缺陷，`P135-72` 同类）：
#   `0` = 绿 · `1` = **真的不符** · `>1` = **工具坏了/不可判定**。
#   第一版把 `1` 也写成「工具坏了」⇒ 阻断行为对、**诊断错**，会把人送去查 harness 而不是查钉子。
case "$_rc_st" in
  0)
    # ★ rc=0 也要再核一次「末行确实是 0 不符」：`--selftest` 历史上出现过 rc 与文本不一致，
    #   只信其中一个都可能是假绿。
    if grep -q '0 不符' "$_st"; then
      _cc_line=$(sed -n '$p' "$_st")
    else
      sed -n '$p' "$_st" | sed 's/^/    /'
      say "★★ --selftest rc=0 但末行**不是**「0 不符」⇒ 不可判定 ⇒ 打包中止"; exit 13
    fi ;;
  1)
    grep -E '✗' "$_st" | head -20 | sed 's/^/    /'
    say "★★ 自检层**有未决不符**（见上，最多列 20 条）⇒ 打包中止（收口：$(sed -n '$p' "$_st" | cut -c1-60)）"
    exit 13 ;;
  *)
    sed -n '$p' "$_st" | sed 's/^/    /'
    say "★★ 自检层闸门**异常退出**（--selftest rc=$_rc_st ⇒ 工具坏了，不可判定 ≠ 通过）⇒ 打包中止"
    exit 13 ;;
esac
"$_ccpy" "$ROOT/.ops/scripts/check_cards.py" --priority > /tmp/_prio.txt 2>&1; _rc_pr=$?
case "$_rc_pr" in
  0) say "✓ ⓪b 自检层通过：$_cc_line" ;;
  1) grep -E 'FAIL' /tmp/_prio.txt | head -10 | sed 's/^/    /'
     say "★★ K28/K29 队列优先序**违规**（--priority rc=1）⇒ 打包中止"; exit 13 ;;
  *) say "★★ --priority 闸门**异常退出**（rc=$_rc_pr）⇒ 打包中止（不可判定 ≠ 通过）"; exit 13 ;;
esac

# ---------- ① 产物包（`P135-40` · Cycle 302：4 段手写清单 → 1 个自动枚举循环）----------
# ★★★ 为什么必须自动枚举（实证，不是风格）：
#   · **会过期**：原 `DIR-19` 手写清单点了 **10 个**文件名，源树 `<dir>` 里**只有 2 个**
#     ⇒ `zip ... 2>/dev/null` **把「文件不存在」吞掉** ⇒ 静默产出「2 件」的包、零报错。
#   · **会漏**：`dir18/` 里 `DIRECTION.md` + `DIRECTION_rev12/13/14.md` **四份卡片历史 revision
#     根本没进 DIR-18 的包**（包里只有 `rev15`）—— 原手写清单当年就漏了它们。
#   ⇒ 与 `P135-22`（手写名单必漏）、`P135-39`（写死必过期）是**同一条教训的第三例**。
#
# ★★ 覆盖面**故意**只有历史 4 个（决定二百九十，实测依据）：
#   这 4 个包的**每一件**在包内别处都有同 md5 副本（实测 27+2+26+15 = 70 件，缺 0、异 0）。
#   补全到 126 个 = 把 `revolve/` 的 8,127,205 B 再抄一遍，**信息增益 0**。
#   ⇒ 保留它们是因为记录了**当年的取舍**，**不是**唯一证据来源。`00_README.md` 的自述已同步改实读。
#
# ★ 排除：`__pycache__` / `*.pyc` / `.ops/`（loop 管道，已在 06_CONTINUITY/）/
#   `_stale_restore_copies/`（名字即其义）。
# ★ **不排除** `*.log`：`DIR-20/21` 的现包本来就含日志，排除会**超出缺陷范围**去改它们。
# ★★ tag **必须等于原有文件名** `DIR-18`，不能写 `D18` —— 本轮真踩过：
#   写成 `D18` 会产出 `D18_artifacts.zip`，而**旧名 `DIR-18_artifacts.zip` 留在源树里再不会被重建**
#   ⇒ 包里多出一个**永久陈旧的孤儿包**；更糟的是 `_NBUND_SRC`/`_NBUND_PKG` 都只数 `DIR-*`
#   ⇒ 那个孤儿**对两条计数都不可见**，「4/4 一致」照样通过（自欺）。
_BUNDLE_DIRS="dir18:DIR-18 revolve/DIR-19:DIR-19 revolve/DIR-20:DIR-20 revolve/DIR-21:DIR-21"
for _pair in $_BUNDLE_DIRS; do
  _src=${_pair%%:*}; _tag=${_pair##*:}
  if [ ! -d "$ROOT/$_src" ]; then
    say "★★ 产物包源目录不存在：$_src ⇒ 中止（原实现会静默产出空包/跳过）"; exit 18
  fi
  # ★ 先算出要打的文件清单；**空清单 ⇒ 中止**（正面堵住「静默空包」）
  _lst=$(find "$ROOT/$_src" -type f \
           ! -path "*__pycache__*" ! -name "*.pyc" \
           ! -path "*/.ops/*" ! -path "*/_stale_restore_copies/*" 2>/dev/null | LC_ALL=C sort)
  _n=$(printf '%s\n' "$_lst" | grep -c . || true)
  if [ "${_n:-0}" -eq 0 ]; then
    say "★★ 产物包枚举到 0 件：$_src ⇒ 中止（不得产出空包）"; exit 18
  fi
  rm -f "$ROOT/${_tag}_artifacts.zip"
  # ★ 用 zip 的 **-@**（从 stdin 读清单）而不是命令行展开：文件数无上限、无 glob 漏配。
  #   ★ 保留 2>/dev/null 只为吞 zip 对 __pycache__ 的告警，**不**再吞「文件不存在」
  #   （清单由 find 现取，不可能点到不存在的名字 —— 这正是原缺陷的根因）。
  # ★★★ 两个参数各堵一个「包字节随环境变、而 SRC_DIGEST 看不见」的源（P135-48 · 决定二百九十七）：
#   `-X`      —— 剥 `UT`(0x5455)/`ux`(0x7875) 扩展字段。`UT` 里带 **atime** ⇒ 不加 -X 时，
#                包的字节取决于成员文件「上次被读/被改的时刻」。实测：`cmp -l` 差异 153 B
#                = 51 成员 × 3 B，打开看就是 `UT` 里那 4 字节 atime 的低 3 字节在变（mtime 那半完全相同）。
#                ★ 顶点包 `rebuild_full.sh:619` 本来就有 `-X`，所以只有这 4 个包带病；而顶点包**包含**它们 ⇒ 继承。
#                ★ 字段级已核实：`-X` 只改 `extra`，成员名字/顺序/CRC/大小/DOS 时间/**权限位**
#                （在 `external_attr`，不在 extra 里）全部不变；剥掉的 `ux` 是 uid/gid=1000/1000，
#                全管线**无任何一环**读 uid/gid ⇒ 不丢证据。
#   `LC_ALL=C` —— 让成员**顺序**不吃 locale。不锁时 `sort` 的 collation 随环境变
#                （实测：C 与 en_US.UTF-8 对同一批名字给出不同顺序）⇒ 包字节变。
#                ★ 而 `SRC_DIGEST`（rebuild_full.sh:704）用的是 `LC_ALL=C sort` ⇒ 指纹侧镇了、包侧没镇。
#   ★ 为什么不需要担心 TZ：**已经锁了** —— 本脚本 `:29` 与 `rebuild_full.sh:93` 都有 `export TZ=UTC`。
#     实测确认 TZ 确实会改 zip 字节（UTC/Tokyo/New_York 三种 DOS 时间），但那是**裸命令**的行为；
#     管线早已免疫 ⇒ 此处**不再重复**设 TZ（多写一行只会制造「两个地方要同步改」的债）。
#   ★ 双重免疫已实测：`-X` + `LC_ALL=C` 下，4 种 (TZ, locale) 组合 md5 全同。
( cd "$ROOT/$_src" && printf '%s\n' "$_lst" | sed "s|^$ROOT/$_src/||" | zip -q -X -@ "$ROOT/${_tag}_artifacts.zip" ) \
    || { say "★★ 产物包构建失败：${_tag}_artifacts.zip ⇒ 中止"; exit 18; }
  say "${_tag}_artifacts.zip = $(stat -c%s "$ROOT/${_tag}_artifacts.zip") B（$_n 件，自动枚举）"
done
# ---------- ② full 包（交给自足版 rebuild_full.sh：持久卷暂存 + 从零重建 + 完整性断言）----------
# ★ 缺陷 D61：原实现在此处建 `/tmp/SGMN_LOOP_PACKAGE` 并只做增量拷贝 ⇒ 沙箱回收后
#   **完整包静默缩水 368 → 39 文件**且零报错。现统一由 rebuild_full.sh 自足重建。

# ---------- ③ MANIFEST ----------
# ★★★ P135-63（Cycle 318 · 决定三百〇七）：生成器已提为**唯一实现** `.ops/scripts/gen_manifest.sh`。
#   原实现是这里的 60 余行内联 heredoc，且**只**写源树；`rebuild_full.sh` 再把它**拷进包** ⇒
#   不走本脚本、只调 `rebuild_full.sh` 时，进包的是**上一次本脚本的产物**（陈旧）。
#   现在两条入口都**生成**，读入被指纹排除的源树文件这件事结构上不再存在。
#   ★ 本脚本仍生成源树那份：它既是交付给人看的文档，也是下方 §③b 覆盖断言的被检对象。
bash "$ROOT/.ops/scripts/gen_manifest.sh" "$ROOT/MANIFEST.md" \
  || { say "★★ MANIFEST.md 生成失败 ⇒ 中止"; exit 7; }
say "MANIFEST.md = $(wc -l < "$ROOT/MANIFEST.md") 行"

# ---------- ③b ★★★ MANIFEST 覆盖断言（集合包含，从文件系统推导）----------
# ★ 动机（`P135-21` §3-3）：`audit_consistency.py` 提 `MANIFEST` **0 次**、`check_cards.py` **0 次**
#   ⇒ 唯一读它的是本脚本 §④ 的 `md5sum -c`，而它**只能对存在的行报红** ⇒ **没行 = 永远绿**。
#   即「记录环节」本身从来没有被守过。（同型：`P135-19` W8、`P135-20` 的 `.ops/` 拷贝失败。）
# ★ 两侧来源**不同**，故不是同义反复（`P135-18` §十-1 的坑）：
#     左侧 = **文件系统**（这里独立再跑一次 find，范围 = `revolve/` 整树 + `dir*/` 整树）
#     右侧 = **`MANIFEST.md` 的文本**（读回记录行）
#   ⇒ 能抓到：`md5sum` 单文件失败致该行消失 · `while read` 丢行 · `-not -path` 过宽筛掉文件 ·
#     日后有人收窄枚举。
# ★ 判法用 `comm -23`（真值 − 记录）而不是逐行 `grep`：一次 O(n log n)，且**路径精确比较**
#   （`grep -F "  $f"` 会被 `foo.md.bak` 之类的近似名误命中）。
_mf_truth=$(mktemp) || { say "★★ mktemp 失败 ⇒ 中止"; exit 7; }
_mf_rec=$(mktemp)   || { say "★★ mktemp 失败 ⇒ 中止"; exit 7; }
(
  cd "$ROOT" || exit 1
  find ./revolve -type f -not -path "*__pycache__*" -not -path "*.ops/*"
  for _d in dir*; do
    [ -d "$_d" ] || continue
    case "$_d" in __pycache__|.ops) continue ;; esac
    find "./$_d" -type f -not -path "*__pycache__*" -not -path "*.ops/*"
  done
  # ★★★ P135-27（Cycle 289）：左侧**独立再枚举一次**根级 `dirNN_*`（**不读** §③ 的中间结果）
  #   ⇒ 与右侧（MANIFEST 文本）**来源不同**，不是同义反复（纪律 ⑦ / `P135-18` §十-1）。
  #   ★ 若只改 §③ 不改这里 ⇒ 新记录的 13 个**无人校验**（多记录不会让 comm 报红）；
  #     若只改这里不改 §③ ⇒ 13 个全部报「漏记」⇒ **假红**。两者必须同改。
  for _f in dir[0-9]*_*; do
    [ -f "$_f" ] || continue
    case "$_f" in *__pycache__*|*.pyc) continue ;; esac
    echo "./$_f"
  done
) | LC_ALL=C sort -u > "$_mf_truth"
grep -E "^[0-9a-f]{32}  " "$ROOT/MANIFEST.md" | sed 's/^[0-9a-f]\{32\}  //' | LC_ALL=C sort -u > "$_mf_rec"
# ★★★ P135-60（Cycle 316）：**先证明「枚举到了东西」，再接受「缺口 0」**。
#   病灶（机制已实测）：`comm -23 <<空真值>> <<有记录>>` 输出**空** ⇒ `[ -z "$_miss_mf" ]` 成立
#   ⇒ 打印「覆盖核对通过（缺口 0）」。即 **「没枚举到任何文件」与「枚举到的都记全了」
#   在这一行上不可区分** —— 一次测量没有发生，而检查把它读成了「干净」。
#   ★ 为什么必须有这条：这是交付路径上的**覆盖率**断言。它假绿 = 后面所有
#     「MANIFEST 逐文件 md5 复核」都在为一个**没被覆盖**的集合背书。
#   ⇒ 三重前置：真值非空、记录非空、缺口为空，三者**各自成立**才允许打印「通过」。
_mf_truth_n=$(wc -l < "$_mf_truth" 2>/dev/null || echo 0)
_mf_rec_n=$(wc -l < "$_mf_rec" 2>/dev/null || echo 0)
_miss_mf=$(LC_ALL=C comm -23 "$_mf_truth" "$_mf_rec" | tr '\n' ' ')
rm -f "$_mf_truth" "$_mf_rec"
if [ "${_mf_truth_n:-0}" -le 0 ]; then
  say "★★ MANIFEST 覆盖核对**不可判定**：独立枚举产出 0 个文件（预期应 ≥ 1）⇒ 中止"
  say "   ★ 「枚举到 0 个」不等于「没有漏记」—— 前者是**测量没发生**，后者才是结论。"
  exit 12
fi
if [ "${_mf_rec_n:-0}" -le 0 ]; then
  say "★★ MANIFEST 覆盖核对**不可判定**：MANIFEST 里解析出 0 条 md5 记录 ⇒ 中止（格式变了或文件缺失）"
  exit 12
fi
[ -z "$_miss_mf" ] || {
  # ★ P135-27（Cycle 289）：本条自 Cycle 289 起覆盖**三个**范围（`revolve/` 整树 + `dir*/` 整树
  #   + **根级 `dirNN_*` 散件**）。原文只写前两个 ⇒ 根级文件报红时**指错地方**（会把人引去
  #   翻 `revolve/` 与 `dir*/`，那里根本没有那个文件）。报红必须**指得准**。
  say "★★ MANIFEST 漏记 ⇒$_miss_mf（"'`revolve/`、`dir*/` 或**根级 `dirNN_*`**'" 的常规文件没有逐文件 md5 记录）⇒ 中止"
  exit 12
}
say "MANIFEST 覆盖核对通过：独立枚举 ${_mf_truth_n} 件 / MANIFEST 记录 ${_mf_rec_n} 条 / 缺口 0（revolve/ + dir*/ + 根级 dirNN_* 的常规文件全部有 md5 记录）"

# ---------- ③c ★★★ P 类陈旧副本不变量（陈旧副本仍是正本的**前缀**）----------
# ★ 动机（`P135-38`，由 `P135-36` §6 的根级普查派生）：`P135-28` 判根级 `DECISIONS.md` /
#   `table.md` 为「P 类 = 内容 ⊆ 正本、无独有字节」。★★ 但那是**一次性判定** ——
#   判完就没有任何东西再复核它。若有人往根级陈旧副本**追加内容**，它会静默获得独有字节、
#   变成**真分叉**，而**四道既有断言全都看不见**：
#     · `MANIFEST` 每次从活树重生成 ⇒ 自洽恒绿（`P135-36` §5.3）
#     · 门A 只管包内“声明 vs 实际” · 门B 只认 `CARD_PAT`
#     · 树差闸门射程 = `revolve/`+`framework/`+根级 `dir[0-9]*_*` ⇒ 根级 `.md` **在射程外**
# ★★ 为什么成员表**冻结**而不能每次重算：判据是「内容 ⊆ 正本」。若每次重算成员，则
#   **追加独有字节后它就不再是子集** ⇒ 自动退出 P 类 ⇒ 断言跳过 ⇒ **恒绿**。
#   这正是 `P135-32` 说的「清单非空但**该子集**为空 ⇒ 绕过空清单保护」同型。
#   ⇒ **冻结的是成员（这是决定），每次复核的是性质。**
# ★★ 为什么断言用**前缀**而不是 ⊆：两个正本都是 **append-only** ⇒ 陈旧副本的唯一合法形态
#   就是「正本的前 k 字节」。`⊆` 会放过一种坏态：追加的字节**恰好也出现在正本别处** ⇒
#   内容不算独有，但副本已**不再是前缀**，读起来会像「正本在那个位置说了这句话」。
#   ★ 前缀 ⇒ ⊆，故这是对 `P135-28` 判据的**加强**，不是改写（原文一字未动）。
# ★ 为什么**存在性不是不变量**：删掉根级副本是**允许**的（`P135-36` §7.1 定“不删”是选择
#   而非要求）。故文件不存在 ⇒ **跳过、不报红**。若写成“必须存在”，等于把一条与归档完整性
#   无关的策略硬编进闸门，且与「消失无害」自相矛盾。
# ★ 独立性（不与任何既有断言同源）：两侧都是**文件系统原始字节**（根级文件 vs 正本文件），
#   不读 `MANIFEST` 文本、不读包、不读 git。
# ★ 成员表完整性依据：Cycle 296 全扫描根级 → 82 件有同名对偶，其中**相等 80**（G 类）、
#   **严格子集恰好 2**（= `P135-28` 判的 P 类，无遗漏）。复扫命令见
#   `revolve/P135-38-PCLASS-RECHECK.md` §4。★ 边界：本闸门只守**已冻结**成员。
_pc_decl='DECISIONS.md decisions/DECISIONS.md
 table.md evidence/table.md'
_pc_out=$(cd "$ROOT" 2>/dev/null && printf '%s\n' "$_pc_decl" | "$_py" -c '
import sys, pathlib
root = pathlib.Path(".")
bad = 0; rep = []; nok = 0; nskip = 0
for line in sys.stdin.read().splitlines():
    if not line.strip():
        continue
    a, b = line.split()
    rf, cf = root / a, root / b
    if not rf.exists():                      # ★ 存在性不是不变量 ⇒ 跳过
        nskip += 1
        rep.append("  - %-14s 根级副本不存在 ⇒ 跳过（删除是允许的）" % a)
        continue
    if not cf.exists():
        rep.append("  ★★ %-14s 正本 %s 不存在 ⇒ **无法判定**（不可判定 ≠ 通过）" % (a, b))
        bad += 1
        continue
    x, y = rf.read_bytes(), cf.read_bytes()
    if y.startswith(x):
        nok += 1
        rep.append("  ✓ %-14s %7d B 是正本 %s（%7d B）的前缀" % (a, len(x), b, len(y)))
    else:
        bad += 1
        rep.append("  ★★ %-14s %7d B **不再是**正本 %s（%7d B）的前缀（⊆=%s）⇒ 已变成真分叉"
                   % (a, len(x), b, len(y), x in y))
# ★ 不硬写件数：态③（删掉一件）时实核 1 件、跳过 1 件，硬写 2 件就是**虚报**
rep.append("  → 已核 %d 件，跳过 %d 件（存在性不作要求），异常 %d 件" % (nok, nskip, bad))
print("\n".join(rep))
sys.exit(1 if bad else 0)
')
_pc_rc=$?
printf '%s\n' "$_pc_out" | tee -a "$LOG"
if [ "$_pc_rc" != "0" ]; then
  say "★★ P 类陈旧副本不变量**失效** ⇒ 根级陈旧副本已获得独有内容（真分叉），**不打印「打包结束」**"
  say "   处置：把独有内容并入正本，或把根级副本恢复成正本的前缀（★ 不要把正本回退成副本）"
  exit 14
fi
say "P 类陈旧副本不变量通过：根级陈旧副本仍是正本的前缀（★ 存在性不作要求；实际件数见上行）"

# ---------- ④ 校验 ----------
cd "$ROOT"
grep -E "^[0-9a-f]{32}  " MANIFEST.md > /tmp/_mf.txt
md5sum -c /tmp/_mf.txt > /tmp/_mf_check.txt 2>&1
OK=$(grep -c ": OK$" /tmp/_mf_check.txt)
BAD=$(grep -c ": FAILED$" /tmp/_mf_check.txt)   # ★ 只匹配行尾的 FAILED（文件名里含 "FAILED" 不算失败）
say "MANIFEST 校验：OK=$OK  FAILED=$BAD"
# ★★★ P135-71（Cycle 326 · 决定三百一十五）：把 `OK=` 的**口径**写在它旁边。
#
#   为什么必须多打这一行（④ 的核心理由）：
#   本脚本同一屏上还有一行 `MANIFEST.md = 3927 行`（③，**总行数**），
#   而 `rebuild_full.sh` 又会打 `zip 非目录条目 = N+1`（**包内文件数**）。
#   三个数都在、都正确、**口径全不同**：
#     · 3927 = MANIFEST.md 的**全部行**（含标题/空行/散文）
#     · 3645 → 3496 = **记录行**（`^[0-9a-f]{32}  `），这才是 `OK=` 的分子
#     · 3496 = **唯一路径**（同一文件被两个扫描域各收一次时，记录行会比它大）
#     · 3519/3520 = **包内**文件数（★ 与上面**不可互校**：MANIFEST 记**源树路径**
#       `./dir100/R1.py`，包内是**重新分桶**的 `02_ROUNDS/dir100/R1.py`
#       ⇒ 实测两集合的差集各为 3520 / 3496，即近乎全不相交。见 `P135-71` §1.4）
#   ⇒ 下一个人若拿 `OK=` 与「非目录」互相当交叉验证，会得到一个**假信号**（差 125）。
#     消不掉的是命名空间差异，能消的是行数/重复口径 —— 所以至少要让口径**看得见**。
#
#   ★ 原行 `MANIFEST 校验：OK=…  FAILED=…` **一字不改**：`.ops/ENV-NOTES.md` 里
#     记着 `grep -oE 'MANIFEST 校验：OK=[0-9]+ +FAILED=[0-9]+'` 这个取数法，改格式就是改契约。
_MF_TOT=$(wc -l < "$ROOT/MANIFEST.md")
_MF_REC=$(grep -cE "^[0-9a-f]{32}  " "$ROOT/MANIFEST.md")
read -r _MF_UNIQ _MF_DUP _MF_DIV <<EOF
$(grep -E "^[0-9a-f]{32}  " "$ROOT/MANIFEST.md" | LC_ALL=C sort -k2,2 | awk '
  { h=$1; p=substr($0,35); n[p]++;
    if (p in _first) { if (_first[p] != h) _div[p]=1 } else _first[p]=h }
  END { dup=0; ndiv=0
        for (p in n) { if (p in _div) ndiv++; else dup += n[p]-1 }
        printf "%d %d %d\n", length(n), dup, ndiv }')
EOF
say "MANIFEST 口径：总行=${_MF_TOT} 记录行=${_MF_REC}（★ 行数口径，非文件数） 唯一路径=${_MF_UNIQ} 重复行=${_MF_DUP} 同路径不同md5=${_MF_DIV}（真分叉）"
say "  ★ 上列各数与「包内非目录 / zip 非目录条目」**不可互校**：前者记源树路径，后者是包内重新分桶的路径（差集近乎全不相交）"
if [ "${_MF_DUP:-1}" != "0" ] || [ "${_MF_DIV:-1}" != "0" ]; then
  say "★★ MANIFEST 重复行=${_MF_DUP} / 真分叉=${_MF_DIV} ⇒ **不为这份 MANIFEST 背书**（★ 生成侧 gen_manifest.sh 本应先拦住，此处为第二道）"
fi
# ★★★ P135-17（Cycle 280）：原实现**只报告不阻断** —— `FAILED>0` 时仅打印，随后照旧
#   走到末尾打印「打包结束（全部校验通过）」并 exit 0 ⇒ **包已损坏却宣告全部通过**。
#   这正是本脚本 line 146 自己记载的 `DEF-26P-10`「假成功」同型缺陷，当时只修了
#   `rebuild_full.sh` 的退出码，**没修自己的 md5 校验**。注入实测（篡改一个受管文件）：
#   `OK=1 FAILED=1` → 「全部校验通过」→ rc=0。⇒ 现改为硬闸门。
if [ "$BAD" != "0" ]; then
  grep "FAILED" /tmp/_mf_check.txt | head -20 | tee -a "$LOG"
  say "★★ MANIFEST 校验 FAILED=$BAD ⇒ 归档已损坏或被改写，**不打印「打包结束」**"
  exit 10
fi
# ---------- ⑤ 源树审计闸门（P135-44）----------
# ★★★ P135-44（Cycle 306）：`audit_consistency.py` **能干净地抓住**证据表缺失/内容残缺
#   —— 实测（P135-43 注入⑤）：⑪a 点名「未执行 ['③','⑨']」、⑪b {'③':(0,1),'④':(2,7),'⑨':(0,5)}、
#   ⑪c 30/预算 41、⑪d 24/冻结 35、⑦ 列出证据表里缺的 60 个 DIR。
#   但**打包流水线从不调用它**：`rebuild_full.sh` 提到它 6 处、本脚本 2 处，**全是注释与打包资产**
#   （外部调用计数 rebuild_full 9 / repack 1，那 1 处是 repack→rebuild_full）。
#   ⇒ `P135-43` 注入④ 因此得以「四门全绿产出一个**没有证据表**的包」：守卫写好了、测过了、**没接线**。
#   ★ 这比「没有守卫」更危险 —— 它**看起来**有人守（脚本在包里、_MUST 里有它、注释里到处提它）。
#
# ★★ 为什么放在**重建之前**而不是之后（两处硬理由，都不是风格偏好）：
#   ① **fail-fast**：不生产一个已知不一致的包。放后面则 `rebuild_full` 已写出 zip 才被否掉，
#      而中止路径留下「看起来新鲜的旧包」正是 `P135-45` 记下的麻烦。
#   ② **归因干净**（关键）：改 `evidence/table.md` 会改变 `_SGMN_ANCHOR`，**连带把门A 走红**
#      （`P135-43` 注入② 实测 rc=14）。若本闸门在重建**之后**，截断证据表时 `rebuild_full` 会先跑，
#      红可能来自锚点/计数漂移而非本闸门 ⇒ **分不清谁抓的**，判据② 就无法判定。
#      放在**之前**，本闸门一红即 exit，`rebuild_full` 根本没跑 ⇒ 红色**只能**来自 audit。
#
# ★ 分工（互补，不重叠）：本闸门查**源树**（ROOT：evidence/table.md、revolve/、CARD-CHECKLIST.md…）；
#   包侧「必需品在不在且非空」由 `rebuild_full.sh` 的 `_MUST`（21 项）与门A/B/C 查。
#   实测本脚本对 cwd **不敏感**、无 `SGMN_ROOT` 也 rc=0（脚本内默认值即本树）、耗时 **0.04 s**。
#
# ★★ 已知边界（**不要**把它当成「证据表完整性已受保护」）：
#   ⑪c 的预算是**冻结的 41**，其自身文案写明「多于预算 ⇒ **不是**跳过，是循环多转了一圈（语料变大）」。
#   当前恰好 41/41 —— 一旦语料增长，本闸门会因「多转」而红并**卡住全部打包**。
#   这是**有意的**：闸门红表示「冻结预算已不符现实，该做决定重新冻结」，**不得**用绕过闸门来消音。
if ! "$_py" "$ROOT/.ops/scripts/audit_consistency.py" >/tmp/_audit.txt 2>&1; then
  tail -40 /tmp/_audit.txt | tee -a "$LOG"
  say "★★ 源树审计未通过（audit_consistency.py 非零退出）⇒ 打包失败，**不打印「打包结束」**"
  say "   ★ 本闸门查**源树**；包侧「必需品在不在且非空」由 rebuild_full 的 _MUST 查 —— 两者互补"
  exit 11
fi
say "源树审计通过（audit_consistency.py）：$(tail -1 /tmp/_audit.txt)"
# ---------- ⑥ full 包重建（自足版）----------
# ★ DEF-26P-10（补）：原实现**不检查退出码** ⇒ 完整包构建失败时仍打印「打包结束」（假成功）
if ! bash "$ROOT/.ops/scripts/rebuild_full.sh"; then
  say "★★ 完整包构建失败（非零退出）⇒ 打包失败，**不打印「打包结束」**"; exit 1
fi

# ---------- ⑥b ★★★ 两入口一致性（`P135-69` · Cycle 328 · 面④ 收尾之四十二）----------
# ★★★ 病灶：`MANIFEST.md` 有**两处**生成点 —— 本脚本 ③ 写 `$ROOT/MANIFEST.md`，
#   `rebuild_full.sh:343` 写 `$PKG/03_LEDGERS/MANIFEST.md`（在 ⑥ 里被调用）。
#   两处都调同一实现 `.ops/scripts/gen_manifest.sh`（`P135-63` 的修法），于是「两份应当逐字节相同」
#   **只由「同一生成器 + 同一棵树」保证，没有任何一行代码把它们放在一起看过**（改前实测 0 处）。
#   ★ 实测现状确实相同（同 md5 / 不同 inode），但那是**手工核的**，下一轮就会忘。
# ★★ 为什么放在 ⑥ 之后：只有那时包内那份才存在。为什么放在「打包结束」之前：
#   与 `DEF-26P-10` 同一条纪律 —— **失败时不得打印成功语**。
# ★★ 为什么不放在 `rebuild_full.sh` 里反向查 `$ROOT` 那份：它会**单独**被调用，
#   那时源树那份可能是上一轮的 ⇒ 反向断言会让「只调 rebuild_full」的合法路径**假红**。
#   方向只有一个：**后发生的那次回头看先发生的那次**。
# ★★★ 为什么写成函数而不是独立脚本（`P135-71` 的教训：一份实现，两种输入）：
#   独立脚本会多一个包内件 ⇒ 要动 rebuild_full.sh 的脚本清单 / _must / 「八脚本」文案 /
#   _SCRIPT_EXCLUDE 差集核对，每一处都是一次「两处要同步改」的机会。
#   ⇒ 写成带标记的函数，测试用 sed 按标记**抽取同一份字节**来跑 ⇒ 「测的」与「跑的」不可能分叉。
# >>> P135-69 twoway-begin
# ★ 用法：_manifest_twoway <源树那份> <包内那份>；返回 0 = 一致 · 20 = 未通过（不一致 **或** 不可判定）
# ★★ 三态必须分开：一致 / 不一致 / **不可判定**。后者（缺文件 · 同 inode · 记录数 0）不得记作「不一致」
#    —— 按 loop 规矩，「判据从未被计算」不得记作 FAIL。故本条只打印 `不可判定`，**不**打印 `不一致`。
_manifest_twoway() {
  local _a=$1 _b=$2
  local _f
  for _f in "$_a" "$_b"; do
    [ -f "$_f" ] || { say "★★ 两入口一致性**不可判定**：缺文件 $_f ⇒ 中止"; return 20; }
  done
  # ★ 平凡满足守卫：两条路径若指同一 inode，「相等」什么都没证明（§1.5 盲区 B）。
  local _ia _ib
  _ia=$(stat -c '%d:%i' "$_a"); _ib=$(stat -c '%d:%i' "$_b")
  [ "$_ia" != "$_ib" ] || {
    say "★★ 两入口一致性**不可判定**：两条路径指向同一 inode（$_ia）⇒ 中止（平凡满足）"; return 20; }
  # ★ 「两份都空 ⇒ 相等」守卫：先证明记录存在，再谈相等（`P135-60` 的同一课）。
  local _ra _rb
  _ra=$(grep -cE '^[0-9a-f]{32}  ' "$_a"); _rb=$(grep -cE '^[0-9a-f]{32}  ' "$_b")
  if [ "${_ra:-0}" -le 0 ] || [ "${_rb:-0}" -le 0 ]; then
    say "★★ 两入口一致性**不可判定**：md5 记录数 ROOT=${_ra:-0} / PKG=${_rb:-0}（要求两者都 > 0）⇒ 中止"
    say "   ★ 「两份都空所以相等」不是一致性，是**测量没发生**。"
    return 20
  fi
  # ★★ 必须用 `md5sum < file`（读 stdin）而不是 `md5sum file`：后者把**绝对路径**写进输出
  #    ⇒ 两份永远不相等。与 `_SGMN_ANCHOR` 的同一条纪律（本脚本 :24）。
  local _ma _mb
  _ma=$(md5sum < "$_a"); _ma=${_ma%% *}
  _mb=$(md5sum < "$_b"); _mb=${_mb%% *}
  if [ "$_ma" != "$_mb" ]; then
    # ★ 报红必须**指名**（`P135-22` / `P135-44`）：两份 md5、两份规模、首个差异行。
    local _first
    say "★★ 两入口 MANIFEST **不一致**（${_ma:0:12} ≠ ${_mb:0:12}）⇒ 中止"
    say "   ROOT = $_a（${_ra} 条 / $(wc -l < "$_a") 行）"
    say "   PKG  = $_b（${_rb} 条 / $(wc -l < "$_b") 行）"
    _first=$(diff "$_a" "$_b" 2>/dev/null | head -1)
    say "   首个差异：${_first:-（diff 无输出但 md5 不同 ⇒ 疑行尾 / 编码）}"
    say "   ★ 常见根因：③→⑥ 之间有人往 MANIFEST 射程里写了文件 · 两次调用参数或环境漂移 ·"
    say "     生成器变环境敏感（locale/TZ 回归）· 某入口被改回 cp 陈旧副本（P135-63 复发）"
    return 20
  fi
  # ★ 行数与记录数**只打印、不断言**：md5 已蕴含，多一个数就多一处要同步维护（本卡 §3.4）。
  say "两入口一致性通过：md5 ${_ma:0:12} 相同（ROOT ${_ra} 条 / PKG ${_rb} 条 / $(wc -l < "$_a") 行）"
  return 0
}
# <<< P135-69 twoway-end
# ★★★ `$PKG` 的推导必须与 `rebuild_full.sh:19` **逐字相同**：
#   `PKG=${SGMN_PKG:-$(dirname "$ROOT")/.pkg/SGMN_LOOP_PACKAGE}`。
#   ★ 若此处写死 `/home/ec2-user/.pkg/...`，则设了 `SGMN_PKG` 的**合法构建会假红**。
#   断言的两个操作数必须来自与生产侧**同一处推导**。
# ★ 退出码取 20（本脚本已用 0/1/2/7/10/11/12/13/14/18/19）——
#   不复用 7（「生成失败」）：本卡的病是「生成了两份不一样的」，不是「没生成」，两种病不该共用一个码。
_manifest_twoway "$ROOT/MANIFEST.md" \
                 "${SGMN_PKG:-$(dirname "$ROOT")/.pkg/SGMN_LOOP_PACKAGE}/03_LEDGERS/MANIFEST.md" \
  || exit 20

say "===== 打包结束（全部校验通过）====="
