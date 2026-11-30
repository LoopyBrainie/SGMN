#!/bin/bash
cd /home/ec2-user/sgmn-loop
if pgrep -f "^/opt/pytorch/bin/python dir100/R1_task100" > /dev/null; then echo BUSY; exit 0; fi
exec /opt/pytorch/bin/python dir100/R1_task100.py --stage formal > dir100/out/formal.log 2>&1
