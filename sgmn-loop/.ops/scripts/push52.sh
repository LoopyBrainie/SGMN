#!/usr/bin/env bash
# push52.sh —— **唯一允许**把本地文件推到 trainer 的入口（Cycle 85 起）。
#
# 事故背景（DEF-52-5）：Cycle 84 的一条
#     rsync -a dir52/ revolve/DIR-52/ trainer:/home/ec2-user/sgmn-loop/ --relative
# 把**本地镜像里陈旧的** `dir52/out/DIR52r12_shard*.jsonl`（各 21 行）
# 覆盖到 trainer 的**权威输出**上 ⇒ 远程 shard 路径被换成 21 行新 inode，
# 而 4 个正式轮写手仍持有旧 inode 的 fd（`(deleted)`），其后续追加全部写进未链接 inode。
# 数据未丢（fd 可读回），但**路径被毒化**。
#
# 规则：`out/` 是**只出不进** —— 它可以被 rsync **下来**，永远不许被推上去。
#
# 用法：  .ops/scripts/push52.sh dir52/R1_task52.py revolve/DIR-52/VERDICT.md
#         （只接受**具体文件**；拒绝目录、拒绝任何位于 `out/` 下的路径）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ★★ `P135-35`（Cycle 298）：默认主机从**裸别名** `trainer` 改为**可从 bastion 解析的域名**。
#   旧值 `trainer` 走 `~/.ssh/config` 的 `Host trainer`（`ProxyJump bastion`），而那条路径**没有源地址绑定**
#   ⇒ 外层一跳正好落进 `DEF-189-01` 的 FlClash 死链路 ⇒ bastion 直接
#   `Connection closed by <bastion> port 22` / `rsync error: unexplained error (code 255)`。
#   ★ 此处**故意不写 bastion 的字面 IP**（实例重建会变）—— 真实 IP 只在 `tr.sh` 的
#     `SGMN_BASTION_IP` 默认值里（可被环境变量覆盖），那是**单一出处**。
#   ⇒ 本脚本曾被多份决定/`ENV-NOTES` 称为「本地→trainer 的**唯一允许入口**」，却**打不通** ⇒
#   守卫还在、正门堵了 ⇒ 后门必被走（`DEF-52-5` 正是裸 `rsync` 造出来的）。
#   ★ 现改为与 `run_on_trainer.sh`/`tree_gate.sh` **同一条**已验证可用的路由：
#     `ProxyCommand=tr.sh <域名>` —— `tr.sh` 内部给**外层一跳**加 `-b $SRC` 绕开 FlClash 策略表。
#   ★ 故必须传**域名**（`tr.sh` 的 `-W "$1:22"` 要求 `$1` 可从 bastion 解析），**不能**传裸别名 `trainer`。
DEST_HOST="${DEST_HOST:-trainer.loopybrainie.aws}"
DEST_ROOT="${DEST_ROOT:-/home/ec2-user/sgmn-loop}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [ "$#" -eq 0 ]; then
  echo "用法: push52.sh <repo-relative-file> [more files...]" >&2
  echo "  ★ 只推具体文件；out/ 只出不进。" >&2
  exit 2
fi

bad=0
for f in "$@"; do
  case "$f" in
    */out/*|*/out)   echo "拒绝: '$f' 位于 out/ 之下（out/ 只出不进）" >&2; bad=1 ;;
  esac
  if [ -d "$REPO_ROOT/$f" ]; then
    echo "拒绝: '$f' 是目录（请列具体文件，避免整目录覆盖）" >&2; bad=1
  elif [ ! -f "$REPO_ROOT/$f" ]; then
    echo "拒绝: '$f' 不是本地存在的常规文件" >&2; bad=1
  fi
done
[ "$bad" -eq 0 ] || exit 3

cd "$REPO_ROOT"
# ★ 采用与 `run_on_trainer.sh` / `tree_gate.sh` 同一条已验证可用的路由（见上方 `P135-35` 注释）。
#   ★ 目的地必须写 `ec2-user@` —— 旧版靠 `Host trainer` 里的 `User` 提供它，现在绕过了那个别名。
RSYNC_E="ssh -o ProxyCommand='$SCRIPT_DIR/tr.sh $DEST_HOST' -i $HOME/.ssh/Training.pem \
-o StrictHostKeyChecking=accept-new -o ConnectTimeout=30"

# ★★ 传输失败的指引（`P135-35` 判据③）：把「先测无关外部 HTTPS」这条**已写在 ENV-NOTES 的纪律**
#   搬进脚本本身 —— 否则每次失败都要人重新推一遍，而误判成「trainer 宕机」正是 Cycle 186-188 的旧错。
if ! rsync -a -e "$RSYNC_E" --relative --exclude 'out/' "$@" "ec2-user@${DEST_HOST}:${DEST_ROOT}/"; then
  cat >&2 <<'HINT'
✘ 传输失败。
  ★ 若报 `Connection closed ... port 22` 或 `rsync error: unexplained error (code 255)`：
    很可能是 **DEF-189-01** 复发（本机 FlClash 的 TUN 策略路由 table 2022 把外网目的地
    改走已死上游；ICMP 不受影响 ⇒ ping 正常，极易误判成 trainer 宕机）。
    ⇒ **先测无关外部 HTTPS**，分清是本机链路还是远端：
        curl -sS -m 8 -o /dev/null -w '%{http_code}\n' https://example.com
      · 它同时也失败 ⇒ 本机代理链路问题，**不是** trainer 宕机；
      · 它成功而本脚本仍失败 ⇒ 再看 bastion 侧，以及 `tr.sh` 的 `SGMN_LAN_SRC`
        （源地址随 WiFi 重连会变：用 `ip route show default` 取新的 src）。
HINT
  exit 4
fi
echo "✔ 已推 ${#} 个文件 → ${DEST_HOST}:${DEST_ROOT}/"