#!/bin/bash
cd /home/ec2-user/sgmn-loop
if pgrep -f "^\/opt\/pytorch\/bin\/python dir99\/R1_task99" > /dev/null; then echo BUSY; exit 0; fi
exec /opt/pytorch/bin/python dir99/R1_task99.py --stage smoke > dir99/out/smoke.log 2>&1
