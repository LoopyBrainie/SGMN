#!/usr/bin/env bash
# tree_gate.sh —— **本地**权威闸门：从 live git 重建参照清单，ship 到 trainer，再跑双向差比对。
#
# 为什么必须是“本地 + 立即 ship”这一层
# -------------------------------------
# trainer 上**没有 git**（实测：`ls -d .git` 不存在）⇒ 参照清单只能从本机搬过去。
# 因此参照的**新鲜度是“运输步骤”的属性**，不是 `repack.sh` 内那道闸门的属性：
#   · 若参照是旧的（上次 ship 之后 git 又变了）⇒ trainer 侧闸门看不见新缺口；
#   · 若参照是新的 ⇒ 闸门立刻能看见「git 有、trainer 无」。
# 本脚本的顺序**刻意固定**为「先重建参照 → 立即 ship → 再比对」，把这些步骤绑成一件事，
# 使新鲜度**由构造保证**，而不是靠人记得。
#
# 与 `repack.sh` 内闸门的分工
# ---------------------------
#   tree_gate.sh（本地）  = 参照**最新**，且**主动** ship ⇒ 能发现新缺口（权威）
#   repack.sh 内闸门（trainer）= 参照可能较旧，但**每次打包都会跑**，且缺参照即失败（守住底线）
#   ⇒ 两者不是重复，是「新鲜度」与「不可绕过」两个不同属性。
#
# ★ 已知限制（如实打印，不隐含）
#   · 参照 = **git HEAD**。工作树里**未提交**的新文件**不在参照里** ⇒ 本闸门对它们
#     **天然不可见**。脚本会主动列出射程内未提交/已改动文件并高声警告。
#   · 射程 = 递归 `revolve/` + 递归 `framework/` + **递归 `dir[0-9]*/`** + 根级 `dir[0-9]*_*`
#     + **`.ops/scripts/`** + **`.ops/*.md`**（详见 `tree_census.py` 的 `OPS_SUBDOMAIN_SCOPE`）。
#     ★★ `P135-42`（Cycle 304）：此前 `dir*/` 的 2816 件**完全在射程外**，而它们**本来就在
#        git 里**（`git ls-tree -r HEAD:sgmn-loop` 实测 `dir*/` **2046 件** + 根级 `dir*` 13 件）
#        ⇒ **参照一直存在，只是闸门不去看它**。补上射程后，方向1/方向3 立刻能看见 `dir*/` 的缺口与分叉。
#     ★★★ `P135-74`（Cycle 323）：此前**整个 `.ops/` 在射程外**，而 `.ops/scripts/` 装的正是
#        **全部守卫脚本本身**（也是"参照一直在，闸门不看它"）。后果比 `dir*/` 那次更重：
#        若 trainer 上那份 `audit_consistency.py` 与 git 不同，本闸门仍报绿、审计照旧按 trainer
#        那份跑并打印「★ 全部通过」⇒ **两者都"看起来正常"**，而所有「审计全过」的结论都带着
#        一个未言明的前提。现改为**逐子域白名单**：`scripts/` 与根级 `*.md` **必比**；
#        `state/`·`archive/`·`scratch/`·根级 `*.json` **不比**（逐项理由见 `OPS_SUBDOMAIN_SCOPE`）。
#     ★★★ `P135-75`（Cycle 324）：此前 `evidence/` 与 `decisions/` 也在射程外 —— 而
#        `evidence/table.md` 是**全部证据行**的唯一正本、`decisions/DECISIONS.md` 是**全部决定**
#        的唯一正本，它们正是本 loop 的**唯一可带走产物**。现逐件纳入（见 `tree_census.py`
#        的 `LEDGER_SCOPE`），并**另立一道严格相等闸门**（`cmp --ledger-strict`，rc=21）：
#        方向2/3 仍只报告（`P135-33` 不变），但台账域**内容不等即阻断** —— 因为台账的权威
#        不含糊（本机编辑后 push，trainer 是镜像），两边不同**一定是缺陷**。
#     ★★★ `P135-76`（Cycle 325）：**根级 `*.md` 文档**（`DIRECTION-REGISTER.md` · `COVERAGE-v24.md` ·
#        `CARD-CHECKLIST.md` · `SUMMARY.md` · `REPORT.md` · `revisions.md` · `LOOP-MECHANISM.md` ·
#        `LOOP_REPORT_DIR04-DIR17.md` · `LOOP-STATE.md`）已逐件纳入（`ROOT_DOC_SCOPE`），
#        同样受 ④ 严格闸门约束。`MANIFEST.md` **显式不比**（每次打包重生成）。
#     ⇒ 仍未覆盖的只剩**根级非文档散件**（`*.log` · `*.json` · `*.py` · `*.zip` 等）。
#
# 用法
#   .ops/scripts/tree_gate.sh              # 重建参照 + ship + 比对（默认）
#   .ops/scripts/tree_gate.sh --ship-only  # 只重建 + ship（随后由 repack.sh 自带闸门比对）
#   .ops/scripts/tree_gate.sh --check-only # 不 ship，只比对 trainer 上现有的参照（会报告参照 HEAD）
# 退出码：0 绿 · 20 有归档缺口 · 21 严格相等失败 · 2 无法判定/用法错 · 3 IO/环境错
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SGML_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"          # …/sgmn-loop
LOCAL_PY="${LOCAL_PY:-python3}"
REMOTE_PY="${REMOTE_PY:-/opt/pytorch/bin/python3}"
DEST_HOST="${DEST_HOST:-trainer.loopybrainie.aws}"
# ★ 为什么不用裸别名 `trainer`（Cycle 293 实测）：`~/.ssh/config` 的 `Host trainer` 用 `ProxyJump bastion`，
#   而那条路径**没有源地址绑定** ⇒ 外层一跳正好落进 `DEF-189-01` 的 FlClash 死链路 ⇒
#   bastion 直接 `Connection closed by 13.238.13.194 port 22`。
#   ⇒ 必须走 `ProxyCommand=tr.sh <可从 bastion 解析的域名>`（tr.sh 内部给外层一跳加 `-b $SRC`）。
#   ★ 同一原因使 `push52.sh` 的裸 `rsync ${DEST_HOST}:` 在当前环境**不可用**（已记缺陷）。
DEST_ROOT="${DEST_ROOT:-/home/ec2-user/sgmn-loop}"
STATE=.ops/state
MODE="${1:-}"

say() { echo "[tree_gate] $*"; }
die() { echo "[tree_gate] ✗ $*" >&2; exit 3; }

cd "$SGML_ROOT" || die "无法进入 $SGML_ROOT"
[ -f .ops/scripts/tree_census.py ] || die "缺 .ops/scripts/tree_census.py"

# git 仓库判定必须**问 git**（本工作区是 linked worktree，`.git` 是普通文件）
REPO="$(git -C "$SGML_ROOT" rev-parse --show-toplevel 2>/dev/null)" || die "不是 git 仓库：$SGML_ROOT"
SUBDIR="$(basename "$SGML_ROOT")"
REL_IN_REPO="$(git -C "$REPO" ls-files --error-unmatch -- "$SUBDIR/.ops/scripts/tree_census.py" 2>/dev/null | head -1)"
say "repo   = $REPO"
say "subdir = $SUBDIR"
[ -n "$REL_IN_REPO" ] || say "（提示：tree_census.py 尚未被 git 跟踪 ⇒ 参照侧不会含它，属预期）"

HEAD_SHA="$(git -C "$REPO" rev-parse HEAD)" || die "读不到 HEAD"
say "HEAD   = ${HEAD_SHA:0:8}"

# ---- ① 主动暴露「参照看不见的东西」：射程内的未提交/已改动文件
# ★ `P135-74`：`.ops/scripts` 与 `.ops/*.md` 现在**在射程内** ⇒ 它们的未提交改动也必须
#   高声警告，否则「新写的守卫脚本还没 commit」就会像旧口径那样静默地不被比。
_dirty="$(git -C "$REPO" status --porcelain -- "$SUBDIR/revolve" "$SUBDIR/framework" \
               "$SUBDIR/.ops/scripts" "$SUBDIR/.ops" 2>/dev/null)"
_untracked_root="$(git -C "$REPO" status --porcelain --untracked-files=all -- "$SUBDIR" 2>/dev/null \
                   | grep -E '^\?\? .*/dir[0-9][^/]*_[^/]*$' || true)"
if [ -n "$_dirty$_untracked_root" ]; then
  echo "[tree_gate] ⚠️  射程内存在**未提交/已改动**文件 —— 它们**不在参照（git HEAD）里**，"
  echo "[tree_gate]    因此本闸门**看不见**它们是否已在 trainer 上："
  printf '%s\n%s\n' "$_dirty" "$_untracked_root" | sed '/^$/d' | sed 's/^/[tree_gate]      /'
  echo "[tree_gate]    ⇒ 要它们也受保护，请先 commit 再跑本脚本。"
fi

# ---- ② 参照侧：从 live git 生成清单 + 全子树 blob 索引
TMPD="$(mktemp -d)" || die "mktemp 失败"
trap 'rm -rf "$TMPD"' EXIT
"$LOCAL_PY" .ops/scripts/tree_census.py gitgen \
    --repo "$REPO" --subdir "$SUBDIR" --out "$TMPD/git-tree-manifest.txt" \
    || die "gitgen 失败"
"$LOCAL_PY" .ops/scripts/tree_census.py gitindex \
    --repo "$REPO" --subdir "$SUBDIR" --out "$TMPD/git-blob-index.txt" \
    || die "gitindex 失败"
say "参照已生成：$(grep -vc '^#' "$TMPD/git-tree-manifest.txt") 条清单 / $(grep -vc '^#' "$TMPD/git-blob-index.txt") 条索引"

SHIP=1
[ "$MODE" = "--check-only" ] && SHIP=0

if [ "$SHIP" = 1 ]; then
  # ★ 采用与 `run_on_trainer.sh` 同一条已验证可用的路由（tr.sh 给外层一跳绑源地址，绕开 FlClash）。
  RSYNC_E="ssh -o ProxyCommand='$SCRIPT_DIR/tr.sh $DEST_HOST' -i $HOME/.ssh/Training.pem \
-o StrictHostKeyChecking=accept-new -o ConnectTimeout=30"
  # shellcheck disable=SC2086
  rsync -a -e "$RSYNC_E" \
      "$TMPD/git-tree-manifest.txt" "$TMPD/git-blob-index.txt" \
      "ec2-user@$DEST_HOST:$DEST_ROOT/$STATE/" || die "ship 参照失败"
  say "参照已 ship → $DEST_HOST:$DEST_ROOT/$STATE/"
fi

if [ "$MODE" = "--ship-only" ]; then
  say "✓ --ship-only：仅重建并 ship，比对交由 repack.sh 自带闸门"
  exit 0
fi

# ---- ③ 被检侧 + 比对（在 trainer 上跑）
REMOTE_CMD="cd $DEST_ROOT && $REMOTE_PY .ops/scripts/tree_census.py gen --root \"\$PWD\" --out $STATE/tree-manifest.txt >/dev/null && \
  $REMOTE_PY .ops/scripts/tree_census.py cmp --ref $STATE/git-tree-manifest.txt --cur $STATE/tree-manifest.txt \
    --index $STATE/git-blob-index.txt --cur-root \"\$PWD\""
bash "$SCRIPT_DIR/run_on_trainer.sh" "$REMOTE_CMD"
rc=$?
echo "[tree_gate] cmp rc=$rc"
case "$rc" in
  0)  say "✓ 绿：方向1 = 0（trainer ⊇ git 参照）" ;;
  20) say "✗ 红：存在**归档缺口**（方向1 已逐件点名）⇒ 包里会整版缺这些文件" ;;
  2)  say "✗ 无法判定（空清单/路径错）—— 不可判定 ≠ 通过" ;;
  *)  say "✗ 异常退出 rc=$rc" ;;
esac

# ---- ④ ★★★ 严格相等闸门（台账域 + 根级文档域；`P135-75` / `P135-76`）
# ★ 为什么**独立于** ③：`P135-33` 定「方向2/3 只报告不阻断」（它们是「谁是权威」的判断），
#   而**这两个域的权威不含糊**（本机编辑后 push，trainer 是镜像）⇒ 两边不同**一定是缺陷**。
#   ⇒ 方向2/3 一字未动，另问一句「这两份一样吗」。
# ★★ 为什么**不早退**：若 ③ 红了就 exit，④ 永远不会跑 ⇒ 两处同时坏时只能看见一处。
#   故先让两道闸门都报完，最后再一次性退出（优先报 ③ 的 20）。
# ★★★ 本段**不再手写件名/件数**（`P135-76`）：件清单由 `tree_census.py` 从判定表生成并打印，
#   这里再写一遍就又是一份射程（`P135-32`/`P135-42` 吃过的亏）。
LEDGER_CMD="cd $DEST_ROOT && $REMOTE_PY .ops/scripts/tree_census.py cmp \
  --ref $STATE/git-tree-manifest.txt --cur $STATE/tree-manifest.txt --ledger-strict"
bash "$SCRIPT_DIR/run_on_trainer.sh" "$LEDGER_CMD"
rc_led=$?
echo "[tree_gate] strict rc=$rc_led"
case "$rc_led" in
  0)  say "✓ 严格相等绿：台账 + 根级文档逐字节相等（件清单见上行『台账严格相等域』与『根级文档域』）" ;;
  21) say "✗ 红：**严格相等失败**（已逐件点名 MISSING/DIFF/EXTRA/ABSENT）⇒ 台账是唯一可带走产物、根级文档域被 audit 直接读、COVERAGE-v24.md 是终止判据载体 ⇒ 不得带病打包" ;;
  *)  say "✗ 严格相等闸门无法判定（rc=$rc_led）—— 不可判定 ≠ 通过" ;;
esac

if [ "$rc" = 0 ] && [ "$rc_led" = 0 ]; then
  exit 0
fi
# 优先报 ③ 的归档缺口（它更严重：包里会整版缺点名文件）
[ "$rc" = 0 ] || exit "$rc"
exit "$rc_led"