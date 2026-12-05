#!/usr/bin/env bash
# `P136-0K` 正式轮驱动 —— `DEF-136K-005`：一格一 seed 一进程，绝不连跑。
# 用法：bash dir136/probes/run_formal136k.sh [seed ...]
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=/opt/pytorch/bin/python
SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then SEEDS=(20261028 20261029 20261030); fi
# `SEED_ONLY=a,b` ⇒ 只跑这些 seed（给并行 worker 用；不同 seed 写不同文件，互不覆盖）
if [ -n "${SEED_ONLY:-}" ]; then IFS=',' read -r -a SEEDS <<< "$SEED_ONLY"; fi
CELLS=(C1 C4 C16 L01 L00 U4 U16 A16)
for sd in "${SEEDS[@]}"; do
  for c in "${CELLS[@]}"; do
    out="dir136/out/p136k_${c}_${sd}.json"
    if [ -s "$out" ]; then echo "[skip] $c seed=$sd 已有"; continue; fi
    echo "[run ] $c seed=$sd"
    timeout 900 "$PY" -W ignore dir136/probes/probe136k_floor.py --one --cell "$c" --seed "$sd" 2>&1 | grep -E "^  [A-Z0-9]+ |✓|Traceback|Error" | head -3
  done
done
echo "===== 正式轮结束 ====="
ls -1 dir136/out/p136k_*_[0-9]*.json 2>/dev/null | wc -l
