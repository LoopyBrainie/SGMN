#!/bin/bash
# P135-44 判据② 正对照：把 DIR-999 做成**完全一致**的（登记册 + 证据行 + VERDICT），
# 用来证明「红是⑦给的」而不是「任何新 DIR 都会红」。
# ★ 同时回答一个政策问题：接线 audit 后，新增一个正常方向会不会误杀？
set -u
cd /home/ec2-user/sgmn-loop
export PYTHONDONTWRITEBYTECODE=1 SGMN_ROOT=$PWD SGMN_SNAP_KEEP=30
T=evidence/table.md; R=DIRECTION-REGISTER.md; BK=/mnt/sgmn/p135_44_backup; PROBE=revolve/DIR-999
SUCC='===== 打包结束'

echo "  === 前置备份（登记册 + 证据表）==="
cp -f $T $BK/table.md.full; cp -f $R $BK/register.md.full
orig_t=$(md5sum $T|awk '{print $1}'); orig_r=$(md5sum $R|awk '{print $1}')
echo "    table=${orig_t:0:12} register=${orig_r:0:12}"

echo
echo "  === 正对照：DIR-999 三处齐全（VERDICT + 登记册 + 证据行含 DIR-999）==="
mkdir -p $PROBE
printf '# DIR-999 · P135-44 判据②正对照夹具（**不是**真实方向）\n\n> 存在目的：证明 audit 的 ⑦ 红是「跨文件不一致」给的，不是「有新 DIR」给的。测完即删。\n' > $PROBE/VERDICT.md
printf '| D-999（测试夹具） | DIR-999 仅用于证明 audit ⑦ 判据；无实验内容 | 不可外推为任何架构结论 |\n' >> $T
printf '\n| DIR-999 | P135-44 判据②正对照夹具 | 无（测完即删） |\n' >> $R
echo "    table $(wc -l < $T) 行 / register $(wc -l < $R) 行"
echo "    证据行含 'DIR-999'? $(grep -c 'DIR-999' $T) 次 ; 登记册含? $(grep -c 'DIR-999' $R) 次"
echo "    --- 先单独跑 audit 看它怎么判 ---"
/opt/pytorch/bin/python3 .ops/scripts/audit_consistency.py >/tmp/z_a.log 2>&1; echo "      audit rc=$?  末行=$(tail -1 /tmp/z_a.log)"
grep -E '^   - |✗ ' /tmp/z_a.log | head -6 | cut -c1-150 | sed 's/^/      /'
echo "    --- 再跑 repack ---"
bash .ops/scripts/repack.sh >/tmp/z_b.log 2>&1; rcb=$?
echo "      ★★ rc=$rcb   （若 0 ⇒ 证明一致性齐全时不误杀；若 11 ⇒ 仍判不一致；若 14 ⇒ 撞别的闸门）"
grep -E "源树审计|★★ |门A|门B|门C" /tmp/z_b.log | head -6 | cut -c1-140 | sed 's/^/      /'
echo "      成功收尾行数=$(grep -c "$SUCC" /tmp/z_b.log)"

echo
echo "  === 清理并复原 ==="
rm -rf $PROBE; cp -f $BK/table.md.full $T; cp -f $BK/register.md.full $R
echo "    table=$(md5sum $T|cut -c1-12) 复原=$([ "$(md5sum $T|awk '{print $1}')" = "$orig_t" ] && echo YES || echo 'NO ★★')"
echo "    register=$(md5sum $R|cut -c1-12) 复原=$([ "$(md5sum $R|awk '{print $1}')" = "$orig_r" ] && echo YES || echo 'NO ★★')"
echo "    $PROBE 存在? $([ -d $PROBE ] && echo 'YES ★★' || echo NO)"
echo
echo "  === 复原后 repack 复验（单次）==="
bash .ops/scripts/repack.sh >/tmp/z_c.log 2>&1; echo "    rc=$? md5=$(md5sum SGMN_LOOP_full.zip|awk '{print $1}') 成功收尾=$(grep -c "$SUCC" /tmp/z_c.log)"
rm -f /tmp/z_*.log