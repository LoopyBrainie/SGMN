#!/bin/bash
# 用法: run_on_trainer_stdin.sh '<远端命令>'  < 本地文件
# 与 run_on_trainer.sh 的唯一区别：**不带 `-n`** ⇒ 允许把 stdin 管进远端。
# ★ 为什么需要（Cycle 304 实测）：run_on_trainer.sh 带 `-n`（stdin=/dev/null），
#   所以 `run_on_trainer.sh 'cat > /tmp/x'` 会立刻得到空文件；把清单/脚本喂给远端
#   必须走本脚本。除 `-n` 外参数逐字相同，路由规则见 ENV-NOTES §DEF-189-01。
exec ssh -o ConnectTimeout=30 -o StrictHostKeyChecking=accept-new \
  -o ProxyCommand="$HOME/.sandbox/experiment/1107/sgmn-loop/.ops/scripts/tr.sh %h" \
  -i "$HOME/.ssh/Training.pem" \
  ec2-user@trainer.loopybrainie.aws "${1:?需要远端命令}"
