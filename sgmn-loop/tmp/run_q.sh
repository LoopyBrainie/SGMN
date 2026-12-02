#!/bin/sh
cd /home/ec2-user/sgmn-loop || exit 1
PY=/opt/pytorch/bin/python
echo "===== Stage A (rev 1.1) ====="
$PY -u dir26q/R1_az.py --stage stageA11
echo "STAGEA11_EXIT=$?"
echo "===== 正式轮 analyze（30 种子 × 3 档，穷举 24 置换）====="
$PY -u dir26q/R1_az.py --stage analyze --seeds $(/opt/pytorch/bin/python -c "import sys;sys.path.insert(0,'dir26o');import R1_ar1 as R;print(' '.join(str(s) for s in R.SEEDS))")
echo "ANALYZE_EXIT=$?"
