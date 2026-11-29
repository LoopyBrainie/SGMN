#!/bin/bash
# ============================================================================
# restore_out.sh —— 从**任一**全量 zip 还原 `dir*/out/`（只增不改，绝不删除）
#   Cycle 250 · `P134-4` · 决定二百四十
#
# ★★★ 为什么需要它（实测事故，`决定二百三十九` §六）：
#   还原被删的 `dir*/out` 时我用了 `unzip 'SGMN_LOOP_PACKAGE/04_EVIDENCE/dir*/out/*'`
#   —— 但 `rebuild_full.sh` 把**深度 > 2** 的文件分流到 `02_ROUNDS/`、`<= 2` 到
#   `04_EVIDENCE/` ⇒ 那条命令**只还原了浅层文件**，`out/cells/*`、`out/FDSNAP/*`
#   等深层文件**一个都没还原**。而 `cp -n`（只增不改）**不会报错**，
#   「恢复了 1336 个」看起来完全像一个成功 ⇒ **半还原静默通过**。
#   ⇒ 本脚本**从两个分流一起取**，并在结束时打印**逐分流**候选数与
#     **结构性总数**（`find dir*/out -type f | wc -l`），让"只还原了一半"无所遁形。
#
# 用法:
#   restore_out.sh <zip> [--root DIR] [--dry-run] [--expect N]
#                  [--allow-unknown-streams] [--allow-copy-failures]
#     <zip>        全量包（SGMN_LOOP_full*.zip 等，须含 SGMN_LOOP_PACKAGE/ 前缀）
#     --root DIR   还原到 DIR（默认 $SGMN_ROOT）
#     --dry-run    只报告将要还原什么，不落盘
#     --expect N   结束时断言 `find dir*/out -type f | wc -l` == N（不符即 exit 非零）
#     --allow-unknown-streams
#                  包内有本脚本**认不出的分流**时仍继续（会**丢**那些条目）
#                  ★ 默认**硬失败**（exit 6）—— 见下方 `P135-23` 未识别分流闸门
#     --allow-copy-failures
#                  落盘阶段有条目**没拷进去**时仍继续（还原**不完整**）
#                  ★ 默认**硬失败**（exit 7）—— 见下方 `P135-24` 拷贝缺口闸门
#
# 退出码: 0 成功 / 2 用法错 / 3 zip 无 out 内容 / 4 结构性断言不符 / 5 还原失败
#         6 包内有**未识别的分流**（继续会静默漏条目 ⇒ 默认拒绝）
#         7 落盘时**有条目没拷进去**（只还原了一部分 ⇒ 默认拒绝）
#   ★ P135-27 实测补记（**只补优先级，不改 6/7 的语义**；原文 6/7 两条本来就在，
#     我第一次只 grep 了 `退出码:` 那一行、误判成「契约缺 6/7」，已撤回该误判）：
#     **优先级 = 缺口 `7` > 断言 `4` > mkdir `5`**（三者同时在场时返回 7）；
#     `6` 在**读包阶段**触发，先于以上全部。
# ============================================================================
set -u

SELF=$(basename "$0")
# ★ P135-27 补正：原文用 `$*` ⇒ 把**退出码**也打进消息里（实测打印成
#   「root 不是目录：/tmp/m12x 2」——末尾那个 `2` 是退出码，不是路径的一部分）。
#   `die <msg> <code>` 的第二个参数是**控制流**，不是消息 ⇒ 只打印 `$1`。
die()  { echo "[$SELF] ★★ $1" >&2; exit "${2:-4}"; }
info() { echo "[$SELF] $*"; }

usage() { echo "用法：$SELF <zip> [--root DIR] [--dry-run] [--expect N] [--allow-unknown-streams] [--allow-copy-failures]" >&2; exit 2; }

ZIP=""; ROOT=${SGMN_ROOT:-/home/ec2-user/sgmn-loop}; DRY=0; EXPECT=""; ALLOW_UNK=0; ALLOW_CPFAIL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --root)     ROOT=${2:-}; shift 2 ;;
    --dry-run)  DRY=1; shift ;;
    --expect)   EXPECT=${2:-}; shift 2 ;;
    --allow-unknown-streams) ALLOW_UNK=1; shift ;;
    --allow-copy-failures)   ALLOW_CPFAIL=1; shift ;;
    -h|--help)  usage ;;
    -*)         die "未知选项：$1" 2 ;;
    *)          ZIP=$1; shift ;;
  esac
done
[ -n "$ZIP" ] || usage
[ -f "$ZIP" ] || die "zip 不存在：$ZIP" 2
[ -d "$ROOT" ] || die "root 不是目录：$ROOT" 2
command -v unzip >/dev/null || die "缺少 unzip" 2

ROOT_REAL=$(readlink -f "$ROOT") || die "无法解析 root" 2
# 粗检：像不像工作区（防把归档解到 / 或 home）
ls -d "$ROOT_REAL"/dir* >/dev/null 2>&1 || ls -d "$ROOT_REAL"/revolve >/dev/null 2>&1 \
  || die "'$ROOT_REAL' 里既无 dir*/ 也无 revolve/ ⇒ 不像工作区，拒绝写入" 2

n_out() { find "$ROOT_REAL"/dir*/out -type f 2>/dev/null | wc -l; }

# ---------------------------------------------------------------- ① 枚举候选
# ★ 同时扫**两个分流**，并把每个候选的**来源分流**记下来（这就是"覆盖两处"的证据）。
#   `rebuild_full.sh` 的分流规则：深度 > 2 → 02_ROUNDS/，深度 <= 2 → 04_EVIDENCE/。
#   ★ 也兼容**扁平**布局（老包里没有分流前缀）：此时来源记为 (flat)。
TMPL=$(mktemp /tmp/_restore_list.XXXXXX) || die "mktemp 失败" 5
ENTRIES=$(mktemp /tmp/_restore_all.XXXXXX) || die "mktemp 失败" 5
# ★★ 统一清理（`P135-24` 复核）：**所有**退出路径都清临时件。
#   原实现是「`exit 3` / `--dry-run` / `exit 6` / 正常结束」**各写一次** `rm -f`，
#   ⇒ 新增的 `exit 7` 一漏就会在排查权限问题时**反复堆 /tmp**（正是 `P135-23` §5-1 修掉的泄漏；
#     而且 `die`(4/5) 从一开始就漏）。⇒ 改为**一个** EXIT trap，逐处 `rm -f` 全部删掉。
#   `${VAR:-}` 是必须的：`set -u` 下 trap 展开时 `$TD` 可能尚未赋值。
TD=""; TRUTH=""
trap 'rm -rf "${TD:-}"; rm -f "${TMPL:-}" "${ENTRIES:-}" "${TRUTH:-}"' EXIT
unzip -Z1 "$ZIP" > "$ENTRIES" 2>/dev/null || die "无法读 zip 目录：$ZIP" 3

: > "$TMPL"
# ★★ 关键：必须同时保留**两个**路径，不能混用（本脚本第一版就混了，导致
#   `unzip` 静默匹配 0 个成员却报「还原成功」—— 正是本脚本要防的那种静默半还原）：
#     $2 = zip **内**的完整成员名  → 只能用来寻址归档
#     $3 = **去掉分流前缀**后的目标相对路径 → 只能用来决定落盘位置
awk '
  {
    full = $0
    e = full
    sub(/^SGMN_LOOP_PACKAGE\//, "", e)          # 去包前缀（可有可无）
    if (e ~ /\/$/) next                          # 跳过目录项
    # ★★ 分流**不止两个**（Cycle 250 实测真包才发现）：`rebuild_full.sh` 先按**扩展名**分流
    #   （`*.log/*.out/*.txt → 05_LOGS`），再按**深度**分（`>2 → 02_ROUNDS`，`<=2 → 04_EVIDENCE`）。
    #   ⇒ `dirX/out/*.log` 落在 `05_LOGS/`，若只识别前两个分流就会**静默漏掉全部日志**
    #     （实测真包：只认两分流得 1388 个候选，磁盘上 `dir*/out` 有 1610 个 ⇒ 差 222 个正是日志）。
    #   故改为**泛化**：剥掉任意 `0X_LABEL/` 前缀，再把剩下的按 `dir*/out/...` 匹配。
    #   落盘目标恒为「剥掉分流前缀后的路径」，与分流无关 ⇒ 将来新增分流也不必改这里。
    stream = "(flat)"
    if (match(e, /^0[1-7]_[A-Z_]+\//)) {
      stream = substr(e, 1, RLENGTH - 1)
      e = substr(e, RLENGTH + 1)
    }
    # 只取 dir*/out/... 形态（其它分流与其它内容一概不碰）
    if (e ~ /^dir[^\/]+\/out\/.+/) print stream "\t" full "\t" e
  }
' "$ENTRIES" | sort -u > "$TMPL"

# ---------------------------------------------------------------- ①b 未识别分流闸门
# ★★ 病灶（`P135-22` §六 实测，Cycle 286）：上面那个 awk 只认 `^0[1-7]_[A-Z_]+/` 前缀。
#   于是 `08_NEWSTREAM/` 这类分流的条目**被静默丢掉** —— 实测 m10.zip 包内 4 条 out 条目、
#   只认出 2 条，而脚本**仍打印「本包可**完整**还原 out/ 部分」**，且退出码 0。
#   ★ 那正是本脚本自己要防的事故形态（见文件头 `决定二百三十九` §六：**半还原静默通过**）。
# ★ 判法**从数据推导**（`DEF-128-03`：不把分流名硬编码）：
#     左 = 用**泛化**前缀 `^[0-9][0-9]_[A-Za-z0-9_]+/` **重扫整包**（故意比严格规则更宽）
#     右 = 上面的**严格**枚举结果（`$TMPL` 的 分流/目标路径 二元组）
#     `comm -23 左 右` 非空 ⇒ 严格规则**漏掉了包内真实存在的 out 条目**，并逐分流点名。
# ★ 两侧**规则不同**（宽 vs 严）⇒ **不是同义反复**；★ 用 `comm` 而非逐行 grep ⇒ 路径精确比较。
TRUTH=$(mktemp /tmp/_restore_truth.XXXXXX) || die "mktemp 失败" 5
awk '
  {
    e = $0
    sub(/^SGMN_LOOP_PACKAGE\//, "", e)
    if (e ~ /\/$/) next
    # 泛化：任意「两位数字 + _ + 标签 + /」，不限于 01..07
    if (match(e, /^[0-9][0-9]_[A-Za-z0-9_]+\//)) {
      pfx = substr(e, 1, RLENGTH - 1)
      rest = substr(e, RLENGTH + 1)
      if (rest ~ /^dir[^\/]+\/out\/.+/) print pfx "\t" rest
      next
    }
    # 扁平布局（无分流前缀）
    if (e ~ /^dir[^\/]+\/out\/.+/) print "(flat)\t" e
  }
' "$ENTRIES" | sort -u > "$TRUTH"

_miss=$(comm -23 "$TRUTH" <(awk -F'\t' '{print $1 "\t" $3}' "$TMPL" | sort -u))
if [ -n "$_miss" ]; then
  _n_unrec_entries=$(printf '%s\n' "$_miss" | wc -l)
  _n_unrec_streams=$(printf '%s\n' "$_miss" | cut -f1 | sort -u | wc -l)
  info "★★ 本包有本脚本**认不出**的分流（它们会被静默跳过）："
  printf '%s\n' "$_miss" | cut -f1 | sort | uniq -c \
    | awk -v s="$SELF" '{printf "[%s]   ✗ 分流 %-14s 内含 %5d 条 dir*/out 条目\n", s, $2, $1}'
  info "   严格规则 = ^0[1-7]_[A-Z_]+/    泛化真值 = ^[0-9][0-9]_[A-Za-z0-9_]+/"
  info "   合计：未识别分流 $_n_unrec_streams 个、条目 $_n_unrec_entries 条"
  if [ "$ALLOW_UNK" -eq 0 ]; then
    # ★ 用多条 echo 而非 die：`die` 走 `echo` 不带 -e，`\n` 会字面输出
    echo "[$SELF] ★★ 有 $_n_unrec_entries 条 out 条目落在**认不出的分流**里" >&2
    echo "[$SELF]    继续会**静默漏掉**它们 —— 正是本脚本要防的事故形态" >&2
    echo "[$SELF]    处理其一：① 加 --allow-unknown-streams 明确接受「只能还原其余部分」；" >&2
    echo "[$SELF]             ② 若那是合法的新分流，先改本脚本的分流规则（须新决定，不得就地改）" >&2
    exit 6
  fi
  info "⚠ 已按 --allow-unknown-streams 继续 ⇒ 上述 $_n_unrec_entries 条**不会**被还原"
else
  _n_unrec_entries=0; _n_unrec_streams=0
fi

n_cand=$(wc -l < "$TMPL")
[ "$n_cand" -gt 0 ] || die "zip 里**没有任何** dir*/out/... 条目 ⇒ 这个包不含 out 内容（换个包）" 3

info "zip = $ZIP（$(stat -c%s "$ZIP") B）"
info "root = $ROOT_REAL"
info "候选条目 = $n_cand（**逐分流**统计，两处都必须看）"
# ★ 分流清单**从数据现读**、不硬编码（`DEF-128-03`：不把条目数/分布写死进脚本）
_streams=$(awk -F'\t' '{print $1}' "$TMPL" | sort -u)
for s in $_streams; do
  c=$(awk -F'\t' -v s="$s" '$1==s' "$TMPL" | wc -l)
  printf "[%s]   分流 %-14s 候选 %5d 个\n" "$SELF" "$s" "$c"
done
info "分流数 = $(echo "$_streams" | wc -w)（★ 真包通常 ≥3：02_ROUNDS/04_EVIDENCE/**05_LOGS**）"
info "候选涉及目录 = $(awk -F'\t' '{split($3,a,"/"); print a[1]}' "$TMPL" | sort -u | wc -l) 个"
_n_disk=$(n_out)
info "源树当前 out 文件数 = $_n_disk（**还原前**）"
# ★ 灾备问答（Cycle 250 · 真包实测 1610 候选 == 1610 磁盘文件，完全吻合）：
#   「这个包还能救回多少」是事故后第一个问题。候选 < 磁盘 ⇒ 包**解释不了**磁盘上现存的全部
#   out 文件（包更旧，或该文件从未入包）⇒ 只提示、**不判失败**（磁盘比包新是合法状态）。
# ★★ (B) 「完整」必须**有条件**（`P135-23`）：旧版拿「候选 ≥ 磁盘数」当完整性证据，
#   但那回答的是「**包够不够救磁盘**」，**不是**「**脚本读不读得懂这个包**」——
#   `P135-22` §六 的 `08_*` 包就是「有 2 条没被认领」而脚本仍在另一分支说「完整」。
if [ "$n_cand" -lt "$_n_disk" ]; then
  info "ℹ 包可解释磁盘上 $n_cand/$_n_disk 个 out 文件（差 $((_n_disk - n_cand)) 个：包更旧，或从未入包）"
else
  info "ℹ 包可解释磁盘上 $n_cand/$_n_disk 个 out 文件（包不缺条目）"
fi
if [ "$_n_unrec_streams" -eq 0 ]; then
  info "★ 本包 out 条目**全部被识别** ⇒ 若磁盘被毁，本包可**完整**还原 out/ 部分（$n_cand 条）"
else
  info "ℹ 本包 out 条目**未全部被识别**：未识别分流 $_n_unrec_streams 个、涉及 $_n_unrec_entries 条"
  info "  ⇒ ★★ **不得**称「完整还原」：实际只能还原 $n_cand 条，另 $_n_unrec_entries 条认不出"
fi

if [ "$DRY" -eq 1 ]; then
  info "--dry-run：只报告，不落盘。前 5 条候选："
  head -5 "$TMPL" | awk -F'\t' '{printf "  [%s] %s\n", $1, $3}'
  exit 0
fi

# ---------------------------------------------------------------- ② 解出到临时目录
TD=$(mktemp -d /tmp/_restore_tmp.XXXXXX) || die "mktemp -d 失败" 5
# ★ `$TD` 由上面那个统一 EXIT trap 清（不要再设 trap，否则会**覆盖**它 ⇒ 临时文件泄漏）。

mapfile -t _want < <(awk -F'\t' '{print $2}' "$TMPL")
# ★ 扁平布局没有 SGMN_LOOP_PACKAGE/ 前缀 ⇒ 逐个试，存在即用
_n_want=${#_want[@]}
info "解压 $_n_want 个条目到临时目录…"
# 先按带前缀解；失败条目由第二遍（无前缀）补
unzip -q -o "$ZIP" "${_want[@]}" -d "$TD" 2>/dev/null
# 校验：所有候选都解出来了？（`unzip` 对不存在的成员只警告）
_missing=0
while IFS=$'\t' read -r _s _ziprel _rel; do
  [ -f "$TD/$_ziprel" ] || _missing=$((_missing+1))
done < "$TMPL"
if [ "$_missing" -gt 0 ]; then
  info "⚠ 有 $_missing 个条目没解出（可能前缀不同）⇒ 用无前缀模式补解"
  unzip -q -o "$ZIP" "$(awk -F'\t' '{print $2}' "$TMPL" | head -100000)" -d "$TD" 2>/dev/null || true
  # ★ 补解后**必须**复查：仍缺就如实失败，绝不带着缺口继续（那正是事故的形态）
  _still=0
  while IFS=$'\t' read -r _s _ziprel _rel; do
    [ -f "$TD/$_ziprel" ] || _still=$((_still+1))
  done < "$TMPL"
  [ "$_still" -eq 0 ] || die "解压后仍缺 $_still 个条目 ⇒ 归档与候选清单不一致，中止（不落盘）" 5
  info "补解后复查通过（0 缺失）"
fi

# ---------------------------------------------------------------- ③ 只增不改地落盘
added_total=0; kept_total=0; fail_total=0; cfail_total=0
declare -a _perdir=(); declare -a _faildir=()
# ★★ 落盘必须**逐 (分流, 目录)** 进行：同一个 `dirX/out` 完全可能**同时**有
#   深层（在 `02_ROUNDS/`）与浅层（在 `04_EVIDENCE/`）两个来源 ⇒ 只按目录名合并会漏掉一半。
#   （本脚本第二版就漏了：候选找到了、解压也成功了，但复制时丢掉了分流前缀
#     ⇒ 全部目录报「缺 …/out」而计数器仍是 0 新增 —— 靠**结构性总数**才看出来。）
while IFS=$'\t' read -r _s d; do
  case "$_s" in
    "(flat)") src="$TD/SGMN_LOOP_PACKAGE/$d/out"; [ -d "$src" ] || src="$TD/$d/out" ;;
    *)        src="$TD/SGMN_LOOP_PACKAGE/$_s/$d/out" ;;
  esac
  [ -d "$src" ] || { info "⚠ 缺 [$_s] $d/out（跳过）"; continue; }
  dst="$ROOT_REAL/$d/out"
  b=$(find "$dst" -type f 2>/dev/null | wc -l)
  mkdir -p "$dst" || { info "★★ mkdir 失败：$dst"; fail_total=$((fail_total+1)); _faildir+=("[$_s] $d mkdir 失败"); continue; }
  # ★★★ `P135-24`：`cp` 的退出码**不能**当判据 —— 实测 `cp -rn` 在目标已有同名文件时
  #   返回 **0**（`-n` 静默跳过，不算错）⇒ 「cp 返回 0」≠「都拷进去了」。
  # ★★ 也不看 `a-b`：`a-b==0` 在两种**完全不同**的情形下都成立 ——
  #   ① 本来就在（幂等重跑，无事可做）  ② **一条都没写进去**（盘满/只读/权限）
  #   旧版把 ② 一律读成 ①，于是「已存在（未触碰）」，`fail_total` 仍是 0 ⇒ **退出码 0**。
  #   这正是本脚本要防的事故形态（半还原静默通过）⇒ 必须用**期望增量**把两者分开。
  # 期望增量 = src 里在 dst 中**无同名相对路径**的条目数（落盘前算，与 cp 无关）
  # ★★ 扫描完整性交叉核对（`P135-24` 复核）：`_exp` 只在**左侧扫全**时才可信。
  #   若 `$src` 里有不可读子目录，`find` 会**静默少列** ⇒ `_exp` 低估 ⇒ 与 `_got` 相等
  #   ⇒ 走进 `elif _cp_rc != 0` 的「增量已足」分支 ⇒ **rc=0 假绿**！
  #   ★ 那与本节要修的缺陷**同形**，故不能靠 `2>/dev/null` 把问题藏起来。
  #   ⇒ 左侧条数与 `$TMPL`（`P135-23` 已验证的**包内枚举**，独立来源）逐组核对，不符即记失败。
  _srclist=$(cd "$src" && find . -type f -printf '%P\n' | LC_ALL=C sort)
  _n_src=$(printf '%s\n' "$_srclist" | sed '/^$/d' | wc -l)
  _n_pkg=$(awk -F'\t' -v s="$_s" -v d="$d" '$1==s && $3 ~ ("^" d "/out/")' "$TMPL" | wc -l)
  _scan_bad=0
  if [ "$_n_src" -ne "$_n_pkg" ]; then _scan_bad=1; fi
  _exp=$(comm -23 \
    <(printf '%s\n' "$_srclist") \
    <(cd "$dst" && find . -type f -printf '%P\n' | LC_ALL=C sort) | wc -l)
  cp -rn "$src/." "$dst/" 2>/dev/null; _cp_rc=$?
  a=$(find "$dst" -type f 2>/dev/null | wc -l)
  _got=$((a - b))
  _this_failed=0
  # 缺口 = 应有增量 − 实际增量。非零即**真丢**（cp 整体/部分失败、权限、只读挂载都落这里）
  if [ "$_scan_bad" -eq 1 ]; then
    # 扫描与包内枚举不符 ⇒ 度量本身不可信 ⇒ 无论拷没拷到都记失败（**不猜**）
    cfail_total=$((cfail_total+1)); _this_failed=1
    _faildir+=("[$_s] $d 源侧扫描不符：解出 $_n_src 条 / 包内 $_n_pkg 条（不可读或未解全；+$_got 条已落盘）")
  elif [ "$_got" -lt "$_exp" ]; then
    _lost=$((_exp - _got)); cfail_total=$((cfail_total+1)); _this_failed=1
    _faildir+=("[$_s] $d 丢失 $_lost 条（应有 +$_exp、实得 +$_got；cp rc=$_cp_rc）")
  elif [ "$_cp_rc" -ne 0 ]; then
    # 增量已足但 cp 仍报错 ⇒ 记下来（不判失败，但必须说）
    info "⚠ cp 返回 $_cp_rc 但增量已足：[$_s] $d（+$_got/+$_exp）"
  fi
  if [ "$_got" -gt 0 ]; then
    added_total=$((added_total + _got)); _perdir+=("$d +$_got")
  fi
  # ★★ 只有「本来就在、且本轮确实没失败」的组才计入「已存在」；
  #   失败组的 a 计数**不是**「本来就在」（可能一条都没进去）⇒ 不得混入（`P135-24` (C) 射程）
  if [ "$_this_failed" -eq 0 ] && [ "$_got" -eq 0 ]; then
    kept_total=$((kept_total + a))
  fi
done < <(awk -F'\t' '{split($3,a,"/"); print $1 "\t" a[1]}' "$TMPL" | sort -u)

# ★ `set -u` 下空数组的 `${arr[*]}` 在 bash < 4.4 会报 unbound ⇒ 先判长度再用
if [ "${#_perdir[@]}" -eq 0 ]; then
  info "逐目录新增：（无新增）"
else
  _pd=$(printf '%s | ' "${_perdir[@]:0:15}"); info "逐目录新增（最多 15 个）：${_pd% | }"
fi
# ---------------------------------------------------------------- ④ 结构性验收
final=$(n_out)
info "──────────────────────────────────────────────"
info "新增还原 = $added_total 个"
info "已存在（未触碰）涉及 = $kept_total 个"
if [ "$cfail_total" -gt 0 ]; then
  info "  ★ 上述「已存在」**只统计成功的组**；下面失败组的计数不是「本来就在」（P135-24）"
fi
info "★ 结构性总数：find dir*/out -type f | wc -l = **$final**"
info "──────────────────────────────────────────────"
if [ "${#_faildir[@]}" -gt 0 ]; then
  info "★★ 落盘不完整明细（拷贝不足 $cfail_total 组 / mkdir 失败 $fail_total 组）："
  for _f in "${_faildir[@]}"; do info "    ✗ $_f"; done
fi
# ★★★ `P135-24` 拷贝缺口闸门 —— 放在结构性断言**之前**：它是**病因**，EXPECT 不符只是**症状**。
#   ★ 与 mkdir 失败的 `fail_total`（exit 5）**分账**：合并会改变既有退出码含义。
if [ "$cfail_total" -gt 0 ]; then
  if [ "$ALLOW_CPFAIL" -eq 0 ]; then
    echo "[$SELF] ★★ 有 $cfail_total 组条目**没能拷进目标目录** ⇒ 本次还原**不完整**" >&2
    echo "[$SELF]    继续会**静默少还原**它们 —— 正是本脚本要防的事故形态" >&2
    echo "[$SELF]    处理其一：① 加 --allow-copy-failures 明确接受「只能还原其余部分」；" >&2
    echo "[$SELF]             ② 查权限/只读挂载/磁盘空间后重跑（本脚本只增不改，可安全反复跑）" >&2
    exit 7
  fi
  # ★ 复核：这两句是「诚实话」，必须**同时**进 stdout（`info`）—— 否则
  #   `restore_out.sh … > log` 恰好把让它诚实的那句丢掉，只留错误码。
  info "⚠ 已按 --allow-copy-failures 继续 ⇒ 上述 $cfail_total 组**未**被还原"
  info "  ⇒ ★★ **不得**称「完整还原」：本次实际只还原了 $added_total 条"
fi
if [ -n "$EXPECT" ]; then
  [ "$final" = "$EXPECT" ] || die "结构性断言不符：期望 $EXPECT，实测 $final（差 $((EXPECT - final))）" 4
  info "结构性断言通过：$final == $EXPECT"
fi
[ "$fail_total" -eq 0 ] || die "有 $fail_total 个目录还原失败" 5
if [ "$cfail_total" -eq 0 ]; then
  info "✅ 完成（只增不改；**未删除任何文件**）"
else
  info "⚠ 完成但**不完整**（只增不改；未删除任何文件）：$cfail_total 组条目未落盘"
fi
exit 0