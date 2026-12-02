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

# ★★★ P135-77（Cycle 332）：**判据只认 `1` 为开、`0` 为关**（原实现用 `[ -n ]` ⇒ `=0`
#   也会开启，即「为了关闭而写 0」的人得到**相反**结果）。
#   ★ `0` 必须当关而不是当错：本项目同级变量的约定就是如此（`SGMN_REPRO_STRICT:-1` 里 `=0`
#     是关、`SGMN_MAIN_ONLY:-0` 里 `=1` 是开）⇒ 让 `=0` 报错会与其他入口**矛盾**。
#   其余非空值（`yes`/`true`/`1 `等）**明确拒绝**：`=yes` 静默当关看似无害，但 `=1` 手误成
#   `=l` 会静默变成**正常生成**而使用者以为在跑仅校验 ⇒ 两个方向的笔误都必须**当场可见**。
_mf_co=0
if [ -n "${SGMN_MF_CHECK_ONLY:-}" ]; then
  case "${SGMN_MF_CHECK_ONLY}" in
    1) _mf_co=1 ;;
    0) _mf_co=0 ;;
    *) echo "★★ SGMN_MF_CHECK_ONLY='${SGMN_MF_CHECK_ONLY}' 非法（只接受 1 或 0）⇒ 拒绝执行" >&2
       echo "   1 = 仅校验（测试用，rc=42）；0 = 关闭（正常生成）；不设 = 关闭" >&2
       echo "   不接受 yes/true 等写法：那会让 `=1` 的笔误静默变成正常生成" >&2
       exit 2 ;;
  esac
fi

if [ "$_mf_co" = 1 ]; then
  # ★★★ P135-71（Cycle 326）：**仅校验模式** —— 跳过生成，只对已存在的 `$DEST` 跑下面那段断言。
  #   为什么需要它：收窄扫描域之后，重复在**结构上不可能再现**（各域路径前缀互斥），
  #   所以「断言能红」**无法端到端注入**。若为此另写一份 awk 去测，就又多出**第二份实现**
  #   —— 那正是 `P135-63` 花一整轮消掉的东西。⇒ 让**同一份**断言能被单独喂输入，
  #   是既证明它「有视力」、又不制造第二实现的唯一办法。判据见卡片 `T6`/`T7`。
  #
  # ★★★ P135-77（Cycle 332）：横幅打在**断言之前** —— 断言失败时也看得见，不会只在成功的
  #   分支里出现。且走 **stderr**：`repack.sh` 的调用把本脚本 stdout 留在日志里，stderr 更显眼。
  echo "★★★★ SGMN_MF_CHECK_ONLY=1：**跳过生成**，只对已存在的 $DEST 跑断言" >&2
  echo "      ★ 这是**测试入口**，不是生产路径 —— 本次运行**不会更新** $DEST" >&2
  echo "      ★ 本脚本将以 rc=42 结束（不是 0）⇒ 期望 rc=0 的调用方会**中止**" >&2
else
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
  # ★★★ P135-71（Cycle 326 · 决定三百一十五）：收窄到**本节名所说的那个域**。
  #
  #   症状（实测）：`MANIFEST 校验：OK=3645` 而唯一路径只有 **3496** ⇒ 差 **149 行**，
  #   且每加一张卡 `OK=` **+2**、唯一 **+1**（`P135-74`/`P135-75`/`P135-76` 三次独立复现）。
  #
  #   根因：下面这条 `find` 是 `-maxdepth 2`，从 `.` 起算 ⇒ 收的是
  #   「根级 `*.md`」∪「**任何**二级目录下的 `*.md`」，于是把
  #   `./revolve/*.md`(67) 、`./dirNN/*.md`(80) 、`./evidence/*.md`(2) 一并收进来 ——
  #   可这三处**已经各有自己的节**（`### revolve`、`### dirNN`、`## 证据表与台账`）。
  #   ⇒ **节名叫「核心台账」，实现却是「深度≤2 的所有 `.md`」**。名实不符是根因，重复是症状。
  #
  #   ★★★ 排除范围**只许这三个**，一个都不能多：
  #     · `./tmp-nothing/*.md`(5 件) 与 `./DIR-106/*.md`(3 件) 同样是深度 2 的 `*.md`，
  #       但它们**不在** revolve/、**不在** dir*/（`DIR-106` 大写，`dir*` 大小写敏感 ⇒ 匹配不到）、
  #       **不在** evidence/ ⇒ **只能**由本节覆盖。任何「把深度 2 一律排除」的粗放修法
  #       都会静默丢掉这 8 件覆盖（`P135-71` §1.3 与 `F4` 就是钉这个的）。
  #     · `./decisions/DECISIONS.md`、`./framework/*.md`、27 件根级 `*.md` 同理，必须留。
  #   ★ 并集严格不变的推导见卡片 §4.2；实现前提是排除项与 M3/M4/M6 的收集范围**逐件对齐**，
  #     由 `find ./revolve -type f`（递归）与 `find ./dirNN -type f`（整目录）逐件保证。
  find . -maxdepth 2 -name "*.md" -not -path "./.ops*" -not -name "MANIFEST.md" \
       -not -path "./revolve/*" -not -path "./dir*/*" -not -path "./evidence/*" \
    | LC_ALL=C sort | while read -r f; do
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
  # ★★★ P135-71（Cycle 326）：由「写死两个文件名」改为**真 find** —— 让它是一个**域**，
  #   而不是一个「点名两件」的展示位。
  #   ★ 为什么必须泛化而不是保留写死：上面 `## 核心台账` 已不再收 `./evidence/*`，
  #     若本节仍只认写死的两件，则将来 `evidence/` 里多一个 `.md` 就**两边都不收** ⇒ 静默丢覆盖。
  #   ★ 实测 `evidence/` 现有 `*.md` 恰为 **2** 件（`ledger.md` / `table.md`）⇒ 泛化后与改前
  #     **逐件等价**（不是「近似等价」），故这一改**不改变**并集。
  #   ★ 排序用 LC_ALL=C 与本脚本其余各节一致；`md5sum -c` 与 §③b 的集合包含断言都不依赖行序。
  #   ★ P135-71 修：原稿此处用 `find ./evidence`，会**新增一个 find 站点** ⇒ `audit_consistency.py`
  #     的 `⑫e`（`find` 站点冻结普查 5+3+15=23）立刻报红。改用与下面「根级 `dirNN_*` 散件」
  #     同款的 **glob + `[ -f ]` 守卫**惯用法：既**不新增** find 站点（冻结值一字不动），
  #     也没有「find 打在符号链接路径上静默返回 0」那一类隐患。`export LC_ALL=C` 保证
  #     glob 展开顺序确定（glob 的排序受 LC_COLLATE 影响，不显式钉住就不是逐字节可复现的）。
  ( export LC_ALL=C; for _f in ./evidence/*.md; do
      [ -f "$_f" ] || continue
      md5sum "$_f"
    done )
} > "$DEST" || { echo "★★ 写入失败：$DEST" >&2; exit 1; }
[ -s "$DEST" ] || { echo "★★ 生成了空文件：$DEST" >&2; exit 1; }
fi

# ══════════════════════════════════════════════════════════════════════════════
# ★★★ P135-71（Cycle 326 · 决定三百一十五）：**生成时重复断言**
#
#   为什么设在这里，而不是只设在下游（`repack.sh` ④）：
#   本脚本是 `MANIFEST.md` 的**唯一生成实现**（`P135-63`），两条入口
#   （`repack.sh` ③、`rebuild_full.sh`）**都调它** ⇒ 在这里一红，两条入口**同时**拦住。
#   这与 `P135-63` 同一个思路：**在共同上游设卡，不在下游各设一道**（守卫会增殖，不变量不会）。
#
#   ★ 三数必须分开报，**不能只报一个"重复"**：
#     · `重复行`    = 同路径、同 md5、出现 >1 行（纯冗余 ⇒ 扫描域没划清）
#     · `分叉路径`  = 同路径、**不同** md5（真分叉 ⇒ 内容分叉，比重复严重得多）
#   把两者混成一个数，就会让「同路径不同 md5」被当成"重复"悄悄去重掉 ——
#   那正是 `P135-71` `F1` 与卡片 §3.4 `T7` 负对照要钉住的事。
#
#   ★ 用 awk 一遍扫描同时得出：唯一路径数 / 重复行数 / 分叉路径数。
#     判据：重复行 > 0 **或** 分叉路径 > 0 ⇒ exit 6（两者都要红，但文案不同）。
# ══════════════════════════════════════════════════════════════════════════════
read -r _MF_UNIQ _MF_DUP _MF_DIV <<EOF
$(grep -E "^[0-9a-f]{32}  " "$DEST" | LC_ALL=C sort -k2,2 | awk '
  { h=$1; p=substr($0,35); n[p]++;
    if (p in _first) { if (_first[p] != h) _div[p]=1 } else _first[p]=h }
  END { dup=0; ndiv=0
        for (p in n) { if (p in _div) ndiv++; else dup += n[p]-1 }
        printf "%d %d %d\n", length(n), dup, ndiv }')
EOF
_MF_REC=$(grep -cE "^[0-9a-f]{32}  " "$DEST")
echo "MANIFEST 口径：记录行=${_MF_REC}（行数口径，非文件数） 唯一路径=${_MF_UNIQ} 重复行=${_MF_DUP} 同路径不同md5=${_MF_DIV}（真分叉）"
if [ "${_MF_DIV:-1}" != "0" ]; then
  echo "★★ MANIFEST 出现 ${_MF_DIV} 个「同路径不同 md5」的**真分叉** ⇒ 内容已分叉，不只是扫描域重叠 ⇒ 不交付" >&2
  exit 6
fi
if [ "${_MF_DUP:-1}" != "0" ]; then
  echo "★★ MANIFEST 出现 ${_MF_DUP} 行**重复路径**（同一文件被两个扫描域各收一次）⇒ 记录行 ${_MF_REC} != 唯一 ${_MF_UNIQ} ⇒ 不交付" >&2
  echo "   处置：把重叠的那一节收窄，或把重复的那一节改成「按该域枚举」（★ 不得删域，见 P135-22）" >&2
  exit 6
fi
# ★★★ P135-77：成功出口按模式分流。**不能**沿用 `0` —— 若仅校验也用 `0`，则
#   「断言绿但产出未更新」与「生成成功」同码 ⇒ 调用方无从区分（这正是本卡要消掉的那类同形）。
#   用 `42` 而不是 `1`/`6`：那两个已表示「断言红」，复用会造出新的同形。
#   `42` 的语义是**第三态**：*断言通过，但产出未更新*。
[ "$_mf_co" = 1 ] && exit 42
exit 0
