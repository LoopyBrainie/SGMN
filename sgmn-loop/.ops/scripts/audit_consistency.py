#!/usr/bin/env python3
"""SGMN Loop · 一致性审计（纪律 ㉜ / #32 的落地脚本）

检查项：
 ① 纪律编号连续无缺号（圆圈编号 ①–㉝ 与平铺编号两种写法）
 ② 同一条纪律在「活文档」与「冻结阶段报告」里都能搜到
 ③ 证据表编号无重复（只增行、不改行）——★ 同时数**两种**行式（`### **D-n** ·` 与 `| **D-n（…）** |`）
 ④ 各文件的 SUCCEEDED 计数与方向数一致
 ④b 三个头部的 SUCCEEDED 计数**彼此一致**且**等于证据表推导值**（★ 防「头部过期」）
 ⑤ 关键 md5 记录一致（装置 / 脚本）
 ⑧ 开卡清单 CARD-CHECKLIST.md 的格式完整性（条目数/字段/执行方式，声明 vs 机械点数）
 ⑧e–⑧h `判读` 字段与 `check_cards.py` 的 `INTERP` **逐字同一** + 标签合法（`P133-1`/`P134-1`）
 ⑨ 证据行「边界」栏的**形态**（非空 / ≠「无」/ 有否定命题 / 标签不漂移 / 新行必须有）——`P134-14b`
 ⑩ `K27` 四条判定式 ↔ `check_cards.py` 源码的**字符串同一性**（`P134-14d`）

用法：python3 audit_consistency.py        # 跑全部 45 项
      python3 audit_consistency.py -h     # 显示选项

★★ P135-47（Cycle 307）：本脚本**只有**上面两个入口。历史上 `P135-31/39/40/41/42/43`
  六份产物里写的 `--selftest` / `--all` 三行基线，实际是被**静默忽略**的 —— 本脚本
  当时连 `sys.argv` 都不存在，四个参数（含 `--bogus-flag-xyz`）输出**逐字节相同**。
  ⇒ 现在未知参数一律 **rc=2 并点名**。真实的多重确认是三个**独立自测文件**，见 `-h`。
"""
import re, pathlib, hashlib, sys, os, ast, subprocess
import audit_counts as AC   # ★ P118-3：SUCCEEDED 计数的纯函数层（可单测）
from collections import Counter

# ★★★ P135-47（Cycle 307）：**参数闸门**。
#   本脚本原先**完全没有参数解析**（`grep -c sys.argv` = 0，末尾只有
#   `sys.exit(0 if not fails else 1)`）⇒ 任何参数都被**静默吞掉**、照跑 45 项、rc=0。
#   实测：`[]` / `[--selftest]` / `[--all]` / `[--bogus-flag-xyz]` 四份输出 md5 全同
#   （`6a0dc80013cb`、83 行）。
#   ★ 后果不是「少个功能」，而是**静默**：让「我跑了那个检查」成为一句**不可证伪的
#     自我叙述** —— 六份产物里那三行基线就是这么写出来的（同一份输出报三次）。
#   ⇒ 所以这里加的是**拒绝**，不是功能。
#
#   ★ 为什么**不**在此实现真的 `--selftest`（把三个自测聚合进来）：那正是原错误的
#     **形状** —— 一行命令看起来覆盖了三重确认。三个自测本就独立存在、已入包
#     （`rebuild_full.sh:197-198`）、也已各自可跑（实测 55ms / 2197ms / 2165ms，
#     末行三种不同的话）。再造聚合器会制造一个**新**断言（「这一行证明了审计是好的」），
#     而它自己又需要被守卫 ⇒ **把错误抬高一层**。详见 `revolve/P135-47-AUDIT-ARGV.md` §3。
_EXIT_USAGE = 2          # ★ 本脚本原有码只有 {0,1} ⇒ 2 未占用（与 restore_out.sh 的「2=用法错」同义）

# 已知「属于别的脚本」的参数 ⇒ 报错时**指名正确去处**，而不是只说「不认识」。
# ★ 这三条的文案本身就是本轮的证据：它们把「被静默吞掉的东西」写成可读的指引。
_HINTS = {
    "--selftest": (
        "本脚本没有 `--selftest`。审计的三个**独立**自测是三个文件，必须分别跑：\n"
        "             python3 .ops/scripts/test_audit_counts.py      → ★ 全部 PASS\n"
        "             python3 .ops/scripts/test_audit_boundary9.py   → 自测：6 通过 / 0 不符\n"
        "             python3 .ops/scripts/test_audit_k27judge.py    → 自测：6 通过 / 0 不符\n"
        "           ★ 三个都跑才算多重确认：它们末行**各不相同**，而本脚本重复跑同一份 83 行。"
    ),
    "--all": (
        "本脚本没有 `--all` —— 那 45 项检查**不带参数就全跑**，所以没有「全部」这个开关。\n"
        "           `--all` 属于**另一个**脚本：python3 .ops/scripts/check_cards.py --all\n"
        "           （合计 PASS 384 · FAIL 271 · N/A 684，105 卡 × 13 条）"
    ),
    "--strict": (
        "本脚本没有 `--strict`：45 项检查**一律**是硬断言（有 ✗ 就 rc=1），"
        "不存在「只警告」的模式。"
    ),
}

_USAGE = """用法：python3 audit_consistency.py [选项]

  无参数        跑全部 45 项一致性检查（rc=0 全过 · rc=1 有 ✗）
  -h, --help    显示本说明（rc=0）

★ 本脚本**只有**上面这两个入口，不接受 `--all` / `--selftest` / `--strict`。
  历史上 `P135-31/39/40/41/42/43` 六份产物把那三个 flag 写成「五项基线」的三行，
  实际是被**静默忽略**的（`P135-47`）—— 同一份 83 行输出报了三次。
  真实的多重确认是三个独立自测文件（见 `--selftest` 的提示）。"""


def _argv_gate(argv):
    """只放行「0 个参数」与 `-h`/`--help`；其余一律**拒绝并点名**（rc=2）。

    ★ 放在任何 ``check()`` 之前 ⇒ 拒绝路径上 ``ran`` / ``_sites`` 保持空，
      **不会污染 ⑪ 的自盘存**（那样会让「参数错」看起来像「审计跑漏了」）。
    """
    if not argv:
        return                      # ★ 无参数 ⇒ 照旧跑 45 项，输出**逐字节不变**
    if len(argv) == 1 and argv[0] in ("-h", "--help"):
        print(_USAGE)
        sys.exit(0)
    print("=" * 88)
    print("★★ 参数错误：本脚本不接受 " + " ".join(argv))
    for _a in argv:
        _h = _HINTS.get(_a)
        if _h:
            print("   · " + _a + " ⇒ " + _h)
    print()
    print(_USAGE)
    sys.exit(_EXIT_USAGE)


_argv_gate(sys.argv[1:])

# ★ 路径可移植（2026-11-07）：原实现硬编码 `/workspace/sgmn-loop`（旧沙箱布局）⇒
#   实验卷上运行时报错 ⇒ ⇒ 改为**环境变量优先 + 默认当前工作区**（不改变任何检查逻辑）。
ROOT = pathlib.Path(os.environ.get("SGMN_ROOT", "/home/ec2-user/sgmn-loop"))
LIVE = ROOT / "LOOP-MECHANISM.md"
FROZEN = ROOT / "LOOP_REPORT_DIR04-DIR17.md"
CIRC = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖㉗㉘㉙㉚㉛㉜㉝"
fails = []

# ★★★ P135-17（Cycle 280）：**自盘存**。改造前 `check()` 只往 `fails` 追加，**没有任何东西**
#   记录「到底执行了几个检查、十项是不是都跑了」。实测缺陷（本 cycle 注入）：
#   把 `evidence/table.md` 改名 ⇒ ③/④b/⑨ 三段**静默跳过**，执行数 41→29（**12 个检查消失**），
#   而审计**不报「有检查没跑」**（只有 ⑦ 因另扫目录而误打误撞报红，且报的是
#   「证据表缺 VERDICT 行」= **诊断错误**）。
#   ⇒ 本项即 `P135-16` 的 `-REC-31` 同型：**没有独立见证，就没有覆盖**。
#   ★ 只盘存**已执行**的检查，不制造「必然通过」的断言（那是假守卫，同 `k17`）。
import sys as _sys
_sites = set()                     # 已执行 check 的**调用者行号**集合（站点数，不随循环漂移）
_cur_item = ["?"]
ran = {}                      # item -> 已执行的 check 数

def section(tag, title):
    _cur_item[0] = tag
    print(f"\n{tag} {title}")

def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    ran[_cur_item[0]] = ran.get(_cur_item[0], 0) + 1
    # ★★★ P135-18（Cycle 281）：**区分「调用次数」与「站点数」**。`ran` 数的是**调用**
    #   ⇒ 循环里的 check 会把计数抬高（实测：L66 在 2 个文档上转 2 次、L273 在 6 条
    #   `MD5` 条目上转 6 次 ⇒ 38 个站点产生 41 次调用）。后果：**预算随语料漂移**
    #   （加第 7 条 md5 ⇒ 42，而消息写的是「少于此数说明有检查被跳过」= **方向说反**）。
    #   ⇒ 另记一份**站点**（调用者行号）集：它不随循环次数变化，是同一事实的**第二个
    #   独立来源**；`ran` 的 41 保留为冻结实测值（不得静默改数）。
    _sites.add(_sys._getframe(1).f_lineno)
    if not cond:
        fails.append(msg)

print("=" * 88)
print("SGMN Loop · 一致性审计")
print("=" * 88)

# ① 纪律编号连续
section("①", '纪律编号连续性')
for name, f in (("活文档 LOOP-MECHANISM.md", LIVE), ("冻结报告 LOOP_REPORT_DIR04-DIR17.md", FROZEN)):
    if not f.exists():
        check(False, f"{name} 缺失")
        continue
    t = f.read_text(encoding="utf-8")
    found = {i for i, ch in enumerate(CIRC, 1) if ch in t}
    plain = {int(x) for x in re.findall(r"^(\d{1,2})\. \*\*", t, re.M)}
    alln = found | plain
    top = max(alln) if alln else 0
    gaps = [n for n in range(1, top + 1) if n not in alln]
    check(not gaps, f"{name}：编号 {min(alln)}–{top} 连续" + (f"，缺号 {gaps}" if gaps else ""))

# ② 双文件对照
section("②", '活文档 ↔ 冻结报告 的纪律对照')
if LIVE.exists() and FROZEN.exists():
    lt = LIVE.read_text(encoding="utf-8")
    ft = FROZEN.read_text(encoding="utf-8")
    lf = {i for i, ch in enumerate(CIRC, 1) if ch in lt} | {int(x) for x in re.findall(r"^(\d{1,2})\. \*\*", lt, re.M)}
    ff = {i for i, ch in enumerate(CIRC, 1) if ch in ft} | {int(x) for x in re.findall(r"^(\d{1,2})\. \*\*", ft, re.M)}
    # ★ 冻结报告是 **DIR-04…DIR-17 阶段**的报告 ⇒ 只应承载当时已存在的纪律（≤26）；
    #   DIR-18 新增的 27–32 不要求回填（回填会篡改一份已冻结的报告）。
    only_live = sorted(n for n in (lf - ff) if n <= 26)
    check(not only_live, f"活文档有而冻结报告无的纪律（≤26 范围）：{only_live if only_live else '无'}")
    newer = sorted((lf - ff))
    print(f"      （说明：冻结报告之后的纪律 {newer} 按设计**不回填**到已冻结报告）")

# ③ 证据表编号
section("③", '证据表编号唯一性')
tb = ROOT / "evidence" / "table.md"
if tb.exists():
    t = tb.read_text(encoding="utf-8")
    # ★ DEF-26S-18（DIR-41/DIR-42 已披露）：原正则**只认表行** `| **D-n（…）** |` ⇒ 新式
    #   标题行 `### **D-n** · …` **全部漏数** ⇒ 「证据表条目 26 条」是**欠计**（真值 ≈ 4x）⇒
    #   ⇒ 审计**看不出**编号重复、也看不出缺行 ⇒ ⇒ 现在**两种行式都数**（去重后判重）。
    # ★★ DEF-173-01（Cycle 174 修）：本项此前**恒真**，两处叠加：
    #   (i) 先把两类 id 并成 `set()`，再在**已去重**的列表上 `ids.count(i)` ⇒ 恒为 1 ⇒ `dup` 恒空；
    #   (ii) 标题行正则 `^### \*\*(D-\d+)\*\*` 要求编号后**紧跟 `**`**，而多数真实行写作
    #        `### **D-103 · DIR-82：…`（编号后是 ` · `）⇒ **漏数**，于是同一编号的"两行"只被数到一行。
    #   ⇒ 实际后果：`D-103/104/105/106/108/109` 各有**两条无后缀行**（前一条属 DIR-82/83/84/86/90/91早期，
    #     后一条属 DIR-91 rev 1.9/2.2/2.4/2.5/2.7/2.8）—— 引用这些编号**有歧义**，而审计报了"无重复"。
    #   修法：① 标题行正则容忍 `**` 有无、编号后**任意字符**，后缀允许字母+数字（`-CORR2` 不得退化成 `-CORR`）；
    #         ② 重复计数在**原始标题行列表**上做（去重前）；③ 只对**标题行**判重
    #            （文件顶部的汇总表是**指针索引**，不是证据行，与标题天然同名，不得计入）；
    #         ④ 「已声明的历史冲突」写在 evidence/table.md 的 `DUP-OK:` 标记里（append-only，不改旧行）
    #            ⇒ 守卫对**未来任何新冲突**仍可失败。
    SUF = r"(?:-[A-Za-z]+\d*)?"
    ids_hdr = re.findall(rf"^#{{2,4}}\s+\*{{0,2}}(D-\d+{SUF})", t, re.M)      # 标题行 = 真正的证据行
    ids_tbl = re.findall(rf"^\|\s*\*\*(D-\d+{SUF})", t, re.M)               # 汇总表行 = 指针索引
    _cnt = Counter(ids_hdr)
    dup_all = sorted([k for k, v in _cnt.items() if v > 1],
                     key=lambda x: (int(re.findall(r"\d+", x)[0]), x))
    m_ok = re.search(r"DUP-OK:\s*([-\w,\s]+)", t)
    declared = {x.strip() for x in m_ok.group(1).split(",") if x.strip()} if m_ok else set()
    dup_undeclared = [d for d in dup_all if d not in declared]
    print(f"      （标题行 {len(ids_hdr)} 条 / 唯一 {len(_cnt)} 个编号；汇总表指针 {len(ids_tbl)} 行）")
    print(f"      （编号重复 {len(dup_all)} 个：已声明 {sorted(set(dup_all) & declared) or '无'}）")
    check(not dup_undeclared,
          f"证据表**未声明**的重复编号：{dup_undeclared if dup_undeclared else '无'}"
          f"（每个编号只应有一行；冲突见 evidence/table.md 的 `DUP-OK` 声明与消歧表）")

# ④ SUCCEEDED 计数
section("④", 'SUCCEEDED 计数')
sm = ROOT / "SUMMARY.md"
if sm.exists():
    t = sm.read_text(encoding="utf-8")
    # ★ DEF-96-11（2026-11-20，Cycle 188 修）：原实现用**裸首匹配**读 `SUCCEEDED = N / M`：
    #     m = re.search(r"SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)", t)          # ← 旧版，留档备用
    #   问题是 `SUMMARY.md` 是**追加式**日志，首个匹配命中的是**最早的历史快照** `39 / 39`
    #   （实测 @32；而规范标记 `当前计数：SUCCEEDED = 49 / 49` 在 @462）⇒ 打印值误导。
    #   且旧断言只有 `n == d` —— **每个历史快照都满足** ⇒ 缺陷被掩盖（弱检查看不出读到过期值）。
    #   修法：与 §④b 一致，**优先读规范标记**，仅在无标记时退回裸匹配（并如实说明走的是哪条路）。
    m = re.search(r"当前计数：\s*SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)", t)
    how = "规范标记"
    if not m:
        m = re.search(r"SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)", t)   # 兜底（无标记时）
        how = "裸匹配·兜底（该文件无规范标记）"
    # ★★ `DEF-112-07`（Cycle 209 修，同 §④b 的同一处假设）：原断言 `m.group(1) == m.group(2)`
    #   把「分子==分母」当合法性条件 —— **当分母是方向总数（如 50 / 55）时必然失败**。
    #   真实语义：分子 = 已证实方向数，分母 = 方向总数 ⇒ 只要求 `1 <= 分子 <= 分母`。
    #   ★ 交叉校验（头部是否过期）由 §④b 对**证据表推导值**完成，不在本项重复。
    _ok = bool(m) and 1 <= int(m.group(1)) <= int(m.group(2))
    check(_ok, f"SUMMARY.md 头部 SUCCEEDED = {m.group(0) if m else '未找到'}（读自：{how}；"
               f"须 1 <= 分子 <= 分母）")
    ndir = len(set(re.findall(r"DIR-\d{2}", t)))
    check(ndir >= 18, f"SUMMARY.md 覆盖方向数 = {ndir}")

# ④b ★ 头部计数的一致性（DEF-26S-19：三个头部分别是 23/23、10/10、15/15 ⇒ 与证据表的 32/32 矛盾，
#   而原 ④ 只查「分子 == 分母」⇒ **看不出过期** ⇒ 本项把三者互校、并与证据表推导值对表）
# ★★★ `P118-3`（Cycle 225，`DEF-118-11` 修）：④b 原先**结构上无法表达「撤回」**。
#   旧实现（上面 `DEF-112-07` 那段语义）取「所有提及的最大 N」，理由是 `SUCCEEDED` 单调不减；
#   但 `DIR-118` 判决后被 `CORR-31` **自我撤回**后真实计数是 54，而 `D-149` 行里的 `55` 仍在表中
#   ⇒ 推导值只能读到 55 ⇒ **四头部被迫写 55 才能过检** ⇒ 计数与事实不符。
#   ⇒ 修法：把「文本 → 计数」剥成独立模块 `audit_counts.py`（直落式脚本无法被单测，而本卡要求自测能红）；
#     **`max()` 语义一个字不改**，撤回表达成**必须逐条对上账的 −1 步**：
#         WITHDRAWN: D-149 55 -> 54
#     标记是**待校验的断言**，不是答案：脚本自己算 `max(提及)` 与逐条 −1，
#     `from`/`to` 对不上就抛 `CountError` ⇒ 本项报红（不会静默复述标记）。
#   ★ 自测：`test_audit_counts.py`（8 条 + `--inject` 注入，已实测 5 个位置都能**断言红**）。
if tb.exists():
    try:
        _derived = AC.derive_count(tb.read_text(encoding="utf-8"))
    except AC.CountError as _e:
        _derived = None
        check(False, f"撤回标记与推导值合不上账：{_e}")
    heads = {}
    for rel in ("SUMMARY.md", "LOOP-MECHANISM.md", "DIRECTION-REGISTER.md", "LOOP-STATE.md"):
        p = ROOT / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        # ★ 优先读**规范标记**（`当前计数：SUCCEEDED = N / M`）⇒ 这三个文件是**追加式**日志，
        #   裸 `SUCCEEDED = N / N` 是**历史快照**（10/10、11/11、…）⇒ 用首个匹配会读到过期值。
        m = re.search(r"当前计数：\s*SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)", txt)
        if not m:
            m = re.search(r"SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)", txt)   # 兜底（无标记时）
        if m:
            heads[rel] = int(m.group(1))
    print(f"      证据表推导的 SUCCEEDED 计数 = {_derived}；各头部 = {heads}")
    check(len(set(heads.values())) <= 1, f"四个头部彼此一致：{heads}")
    if _derived is not None and heads:
        check(all(v == _derived for v in heads.values()),
              f"各头部 == 证据表推导值 {_derived}")

    # ④c ★★ `P118-6`：分母（方向总数）也必须能**从归档机械数出**。
    #   ④b 只校对了**分子**；分母 `M` 在此之前**从未被任何检查读过** —— `1 <= N <= M`
    #   这条约束对任何足够大的 M 都成立 ⇒ `54 / 56` 里有一半是**手工断言**。
    #   ★★ 本项**不猜口径**：把五个说得通的口径**一次全算出来**并打印，分歧必须现形。
    #   极性：`DENOM: source=<口径> <数值>` 是**待校验的断言**，脚本按具名口径自己重算再比。
    #   未声明时只**报告**不判红 —— 因为「选哪个口径」是**定义性决策**，不是本脚本能定的
    #   （`P118-6` 卡明确：两口径给出不同的数 ⇒ 如实记录分歧，**不得擅自选定**）。
    try:
        _reg = (ROOT / "DIRECTION-REGISTER.md")
        _reg_txt = _reg.read_text(encoding="utf-8") if _reg.exists() else ""
        _entries = []
        _rev = ROOT / "revolve"
        if _rev.exists():
            for _d in sorted(_rev.iterdir()):
                if _d.is_dir() and re.fullmatch(r"DIR-[\w-]+", _d.name):
                    _entries.append({
                        "name": _d.name,
                        "has_direction": any(_d.glob("DIRECTION_*.md")),
                        "has_verdict": (_d / "VERDICT.md").exists(),
                    })
        _cands = AC.candidate_denominators(_reg_txt, _entries)
        print(f"      分母候选口径（全部机械数出）= {_cands}")
        _decl = AC.parse_denom_declaration(tb.read_text(encoding="utf-8"))
        if _decl is None:
            _uniq = set(_cands.values())
            _m_used = re.search(r"当前计数：\s*SUCCEEDED\s*=\s*\d+\s*/\s*(\d+)",
                                (ROOT / "SUMMARY.md").read_text(encoding="utf-8")) \
                     if (ROOT / "SUMMARY.md").exists() else None
            _m_val = int(_m_used.group(1)) if _m_used else None
            print(f"      ⚠ 分母**未声明来源**（无 `DENOM: source=… ` 标记）；"
                  f"四头部写的分母 = {_m_val}")
            print(f"      ⚠ 候选值无一等于 {_m_val} ⇒ 该分母**无归档依据**"
                  if _m_val is not None and _m_val not in _uniq else
                  f"      ✓ 四头部写的分母 {_m_val} 与某个候选口径相等")
            print(f"      ⚠ 候选口径自身也不一致（{len(_uniq)} 个不同取值）⇒ "
                  f"选口径是**定义性决策**，未擅自选定（见 `P118-6`）")
        else:
            _src, _val = _decl
            _got = AC.derive_denominator(_reg_txt, _entries, _src)
            check(_got == _val,
                  f"分母声明与口径重算一致：source={_src} 声明 {_val} / 重算 {_got}")
    except AC.CountError as _e:
        check(False, f"分母校验失败：{_e}")

    # ④d ★★ `P118-7`（用户裁定第 3 条）：**分子必须与分母共域**。
    #   ④c 只保证「分母能被机械重算」，但一个分数 N/M 还要求 N ⊆ M。
    #   用户原话：「若它贡献了成功数，却被排除在分母外，那么这个分数仍然不成立。」
    #   ★ 本项只判**能机械判的那一半**（带标准 `SUCCEEDED` 字段的 +1 行必须有卡片）；
    #     另一半（早期自由文本行）**显式打印判不出的行数**，绝不静默当 0。
    #   ★★ 并强制：共域未定时，档案里**不得**出现比例式，只能并列表述。
    try:
        _tb_txt = tb.read_text(encoding="utf-8")
        _inc, _und = AC.counted_directions(_tb_txt)
        _viol = AC.codomain_violations(
            _tb_txt,
            lambda n: any((ROOT / f"revolve/DIR-{n}").is_dir()
                          and list((ROOT / f"revolve/DIR-{n}").glob("DIRECTION_*.md"))
                          for _ in [0]))
        print(f"      共域可判部分：判 +1 的行 = {len(_inc)}，**判不出**的行 = {len(_und)}"
              f"（早期行无标准 `SUCCEEDED` 字段）")
        check(not _viol,
              f"共域（可判部分）：{len(_inc)} 个声明 +1 的方向**全部有冻结卡片**"
              if not _viol else
              f"共域（可判部分）违规：声明 +1 但**无冻结卡片** = {_viol}")
        # 比例式禁写：共域未定时不得出现 `SUCCEEDED = N / <denom>` 这种**新**比例
        _ratio = re.findall(r"SUCCEEDED\s*=\s*(\d+)\s*/\s*(\d+)\s*$", _tb_txt, re.M)
        _has_parallel = all(k in _tb_txt for k in AC.PARALLEL_REPORT_KEYS)
        print(f"      共域整体状态：**未通过**（`DIR-01…DIR-10` 贡献成功数但卡片文件已失）"
              f"⇒ 只允许并列表述；并列键齐全 = {_has_parallel}")
        check(_has_parallel,
              "共域未定时，档案里有**并列表述**（"
              + " / ".join(AC.PARALLEL_REPORT_KEYS) + "）"
              if _has_parallel else
              "共域未定时**缺并列表述**（" + " / ".join(AC.PARALLEL_REPORT_KEYS) + "）")
    except AC.CountError as _e:
        check(False, f"共域校验失败：{_e}")

# ⑤ 关键 md5
section("⑤", '关键 md5 记录')
MD5 = {
    # ★ 2026-11-07：路径从旧沙箱的 `revolve/DIR-18/...` 改为**恢复后工作区的真实布局** `dir18/...`
    #   （工作区是**部分**恢复：只带 DIR-15…DIR-20 + 台账；完整历史在交付包内）。
    #   md5 取**证据台账记录的**值 ⇒ 本项校验的是「工作区里的文件 == 台账记录的那一份」。
    "dir18/sgmn_module_hebb.py": "d62f833b91a1e317609e051d69e3caf8",
    "dir18/rounds/R2_write.py": "12dc22f6a5e7819e077fe779b0bddcd1",
    "dir18/rounds/R3_cpu.py": "dd631cf8801887c3bd8c7e6da92243b2",
    "revolve/DIR-20/R1_xsession.py": "d816507a7446d28c4204e65c1bd39e0a",
    "revolve/DIR-20/sgmn_module_hebb_v6.py": "341ab75583773dd85b65d1aaf04377a5",
    "revolve/DIR-20/VERDICT.md": "a0a71f57db12b17f41958f2d985f9e8c",
}
for rel, want in MD5.items():
    p = ROOT / rel
    if p.exists():
        got = hashlib.md5(p.read_bytes()).hexdigest()
        check(got == want, f"{rel} md5={got}" + ("" if got == want else f"（期望 {want}）"))
    else:
        check(False, f"{rel} 缺失")

# ⑥ 纪律计数跨文件一致（新增于纪律 ㉜/#32 之后）
section("⑥", '纪律计数跨文件一致')
import re as _re
_cnt = {}
for _f, _pat in (("LOOP-MECHANISM.md", r"合计\s*\*\*(\d+)\s*条"),
                 ("SUMMARY.md", r"纪律\s*(\d+)\s*条")):
    _t = ROOT / _f
    if _t.exists():
        _m = _re.search(_pat, _t.read_text(encoding="utf-8"))
        if _m:
            _cnt[_f] = int(_m.group(1))
_ok = len(set(_cnt.values())) == 1 and bool(_cnt)
check(_ok, f"纪律计数跨文件一致：{_cnt if _cnt else '（未读到）'}")

# ⑥b ★ DEF-26S-26：`合计 N 条` 的口径是「**最大在用纪律编号**」（不是该列表条目数）⇒
#   本项做**可证伪**的检查：① LOOP-MECHANISM.md 的声明值 == 全文件最大在用编号；
#   ② SUMMARY.md 的声明值 == 同一个数。★ 原 ⑥ 只比两个**都过期**的文件互相一致 ⇒ 恒真。
import re as _re2
_lm = ROOT / "LOOP-MECHANISM.md"
if _lm.exists():
    _t2 = _lm.read_text(encoding="utf-8")
    _m2 = _re2.search(r"## 机制级纪律（续编；全 loop 合计 \*\*(\d+)\s*条\*\*）", _t2)
    _decl = int(_m2.group(1)) if _m2 else None
    _maxn = max((int(x) for x in _re2.findall(r"### 纪律\s*\*{0,2}(\d{1,3})", _t2)), default=0)
    _sm = ROOT / "SUMMARY.md"
    _dsm = None
    if _sm.exists():
        _m3 = _re2.search(r"纪律到第\s*(\d+)\s*号", _sm.read_text(encoding="utf-8"))
        _dsm = int(_m3.group(1)) if _m3 else None
    check(_decl == _maxn,
          f"⑥b LOOP-MECHANISM 声明 {_decl} vs 全文件最大在用纪律编号 {_maxn}（须相等）")
    check(_dsm == _maxn,
          f"⑥b SUMMARY 声明 {_dsm} vs 全文件最大在用纪律编号 {_maxn}（须相等）")

# ⑦ ★ 归档完整性（2026-11-17，DEF-71-7）：审计原先只核**计数一致性**，
#    抓不到「某个 DIR 的 VERDICT 没进证据表 / 没进 register」这类**静默丢失**（本轮实际发生：D-92 未推上 trainer）。
section("⑦", '归档完整性（DIR ≥ 69：register 与证据表都必须覆盖）')
_revdirs = sorted([_p.name for _p in (ROOT / "revolve").glob("DIR-*") if _p.is_dir()])
_reg_t = (ROOT / "DIRECTION-REGISTER.md").read_text(encoding="utf-8") if (ROOT / "DIRECTION-REGISTER.md").exists() else ""
_tb_t = (ROOT / "evidence/table.md").read_text(encoding="utf-8") if (ROOT / "evidence/table.md").exists() else ""
_mreg, _mev = [], []
for _d in _revdirs:
    try:
        _n = int(_d.split("-")[1])
    except Exception:
        continue
    if _n < 69:
        continue
    if _d not in _reg_t:
        _mreg.append(_d)
    if (ROOT / "revolve" / _d / "VERDICT.md").exists() and _d not in _tb_t:
        _mev.append(_d)
check(not _mreg, f"⑦ DIR（≥69）都在 DIRECTION-REGISTER：缺 {_mreg or '无'}")
check(not _mev, f"⑦ 有 VERDICT 的 DIR（≥69）都在证据表出现：缺 {_mev or '无'}")

# ⑧ ★ P131-1（Cycle 244）：开卡清单（CARD-CHECKLIST.md）的**格式完整性**。
#   动机：`P131-1` 把 23 条纪律从 `handoff.md` 迁进该文件，但**没有任何守卫** ⇒
#   它会以与 `handoff.md` 完全相同的方式腐烂（本轮实测两次：漏写 `**依据**` 字段、
#   以及 `### K1 的回扫结果` 被当成条目 ⇒ 朴素切分器数出 25 条）。
#   本项不检查纪律**内容**（那属 `P132-1` 的核对器），只检查**形式**是否可被机械解析。
#   ★ 口径同 ⑥b：**不硬编码条目数**，而是断言「声明值 == 机械点数」（DEF-128-03）。
section("⑧", '开卡清单格式（CARD-CHECKLIST.md；P131-1）')
_cc = ROOT / "CARD-CHECKLIST.md"
if not _cc.exists():
    check(False, "⑧ CARD-CHECKLIST.md 缺失（开卡纪律的唯一归档地）")
else:
    _t8 = _cc.read_text(encoding="utf-8")
    # 条目切分：K1 用 `## K1 · `（表格式），K2+ 用 `### K<n> · `（项目式）
    _hits = [(int(m.group(1)), m.start()) for m in re.finditer(r"^#{2,3} K(\d+) · ", _t8, re.M)]
    _nums = [n for n, _ in _hits]
    check(_nums == list(range(1, len(_nums) + 1)),
          f"⑧ 条目编号须连续 1..{len(_nums)}（实际 {_nums}）")
    # 声明值 vs 机械点数（DEF-128-03：结构计数必须由代码数，不得手写）
    _m8 = re.search(r"当前条目数：\*{0,2}(\d+)", _t8)
    _decl8 = int(_m8.group(1)) if _m8 else None
    check(_decl8 == len(_nums),
          f"⑧ 声明条目数 {_decl8} vs 机械点数 {len(_nums)}（须相等）")
    # 每条：K1 只要 触发/依据/检查；K2+ 还要 原文
    _bad8 = []
    for _i, (_n, _pos) in enumerate(_hits):
        _end = _hits[_i + 1][1] if _i + 1 < len(_hits) else len(_t8)
        _b = _t8[_pos:_end]
        _need = ("触发", "依据", "检查") if _n == 1 else ("原文", "触发", "依据", "检查")
        for _f in _need:
            if f"**{_f}**" not in _b:
                _bad8.append(f"K{_n}缺{_f}")
        _mchk = re.search(r"\*\*检查\*\*\s*[：|]\s*([^\n]*)", _b)
        if not (_mchk and re.search(r"[①②③]", _mchk.group(1))):
            _bad8.append(f"K{_n}无执行方式")
    check(not _bad8, f"⑧ 每条须有 原文/触发/依据/检查 + 执行方式：缺 {_bad8 or '无'}")
    # 「原文」不得为空（迁入条目必须逐字保留措辞）
    _empty8 = [int(m.group(1)) for m in
               re.finditer(r"^### K(\d+) · [^\n]*\n- \*\*原文\*\*：\s*$", _t8, re.M)]
    check(not _empty8, f"⑧ 「原文」不得为空：空 {_empty8 or '无'}")
    # 声明分布 vs 机械分布（本项目已实际踩过：声明 15/9 而实测 14/10）
    _mk = []
    for _k in range(len(_hits)):
        _q = _hits[_k][1]
        _e = _hits[_k + 1][1] if _k + 1 < len(_hits) else len(_t8)
        _mm = re.search(r"\*\*检查\*\*\s*[：|]\s*([^\n]*)", _t8[_q:_e])
        _hit = re.search(r"[①②③]", _mm.group(1)) if _mm else None
        _mk.append(_hit.group(0) if _hit else "?")
    _real = Counter(_mk)
    _dbad = []
    for _sym, _lbl in (("①", "自动化"), ("②", "留痕"), ("③", "人工")):
        _m8b = re.search(rf"`{_sym}{_lbl}`\s*(\d+)\s*条", _t8)
        if _m8b and int(_m8b.group(1)) != _real.get(_sym, 0):
            _dbad.append(f"{_sym}{_lbl} 声明 {_m8b.group(1)} vs 实测 {_real.get(_sym, 0)}")
    check(not _dbad, f"⑧ 执行方式分布：{_dbad or '一致'}")
    # ⑧e–⑧g ★★ P133-1（Cycle 246）：`判读` 字段与 `check_cards.py` 的 `INTERP` **逐字同一**。
    #   动机：`check_cards.py` 为让谓词可执行，对 5 条纪律各自做了**窄化**，但窄化原本只写在
    #   各函数体的**局部变量**里 ⇒ 归档（本文件）无从核对，脚本一改，归档就是**谎**且无人发现。
    #   ★ 这正是 `P131-1` 已吃过的亏（纪律只活在每轮被覆盖的 `handoff.md` 里）**换了个载体**。
    #   口径：**字符串同一性**，不做语义判断（`P131-1` 的手写计数漂移 19/23 就是这么来的）。
    # ★★ `P134-1`：**不再 `import check_cards`**，改为从**源码**用 `ast.literal_eval` 取 `INTERP`。
    #   动机（本轮实测踩到）：`import` 走 `__pycache__`，而 pyc 的失效判据是 `(mtime, 源码字节数)`。
    #   于是「同尺寸、同一秒内改回」的脚本**会读到陈旧字节码** —— 实测把 `[降级]` 改成等长的
    #   `[随便]` 再改回，`import` 仍报 `[随便]` ⇒ ⑧e/⑧f/⑧h 会拿**旧文本**做「逐字同一」比对，
    #   而这条断言的全部价值就是「代码与归档不许漂移」。读源码同时去掉了 import 副作用
    #   （不让一个只读审计去执行被审模块）。
    _ccf = pathlib.Path(__file__).resolve().parent / "check_cards.py"
    _INTERP, _imp_err = None, None
    try:
        _cc_tree = ast.parse(_ccf.read_text(encoding="utf-8"))
        for _nd in _cc_tree.body:
            if (isinstance(_nd, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "INTERP" for t in _nd.targets)):
                _INTERP = ast.literal_eval(_nd.value)
                break
        if _INTERP is None:
            _imp_err = "源码里找不到模块级 `INTERP = {...}` 赋值"
    except Exception as _e:
        _imp_err = f"{type(_e).__name__}: {_e}"
    check(_INTERP is not None,
          f"⑧e 须能从 check_cards.py **源码**读出 INTERP（{_imp_err or 'OK'}）")
    if _INTERP is not None:
        # 逐块取 `判读` 行（**块内**搜索，避免命中「变更记录」里的说明文字）
        _blocks8 = {}
        for _i, (_n, _pos) in enumerate(_hits):
            _end = _hits[_i + 1][1] if _i + 1 < len(_hits) else len(_t8)
            _blocks8[_n] = _t8[_pos:_end]
        _got8 = {}
        for _n, _blk in _blocks8.items():
            _m8 = re.search(r"^- \*\*判读\*\*：(.*)$", _blk, re.M)
            if _m8:
                _got8[_n] = (_m8.group(1), _m8)
        # ⑧e 正向：INTERP 里**每一条**都必须在清单里有**逐字相同**的 `判读` 行。
        #   ★ P134-1：原实现只查以 `[窄化]` 开头的条目 ⇒ `K16` 降级为 `②留痕` 后
        #   若仍带 `判读`，⑧e 会**看不见**它，而 ⑧f 又会把它当孤儿 ⇒ 两头痛。
        #   现改为「凡进 INTERP 就必须镜像」，标签合法性交给 ⑧h。
        _e_miss, _e_diff = [], []
        for _k, _v in sorted(_INTERP.items()):
            if _k not in _got8:
                _e_miss.append(f"K{_k}")
            elif _got8[_k][0] != _v:
                _e_diff.append(f"K{_k}(清单{len(_got8[_k][0])}字 vs INTERP{len(_v)}字)")
        check(not _e_miss,
              f"⑧e INTERP 条目须在清单有 `判读` 行：缺 {_e_miss or '无'}")
        check(not _e_diff,
              f"⑧e `判读` 须与 INTERP **逐字相同**：不一致 {_e_diff or '无'}")
        # ⑧f 反向：不得有孤儿 `判读`（清单写了 判读、而 INTERP 里已无该键）
        _e_orphan = sorted(set(_got8) - set(_INTERP))
        check(not _e_orphan,
              f"⑧f 不得有孤儿 `判读`（INTERP 无此键）：多余 {_e_orphan or '无'}")
        # ⑧g 结构：`判读` 必须**紧接** `检查` 行（下一条非空行即 `判读`），便于机械解析
        _e_adj = []
        for _k, (_v, _m) in _got8.items():
            _head8 = _blocks8[_k][:_m.start()]
            _ln8 = [l for l in _head8.splitlines() if l.strip()]
            if not _ln8 or not _ln8[-1].startswith("- **检查**："):
                _e_adj.append(f"K{_k}")
        check(not _e_adj,
              f"⑧g `判读` 须紧接 `检查` 行（中间不得插其他字段）：不合 {_e_adj or '无'}")
        # ⑧h 标签合法：`判读` 必须以 `[窄化]` 或 `[降级]` 开头。
        #   ★ 为什么要这条：⑧e 现在「凡 INTERP 必镜像」，若允许任意前缀，
        #   `INTERP` 就成了自由文本框，`[窄化]`/`[降级]` 的区别（谁还在判、谁已不判）
        #   会静默消失 —— 读者无从知道某条纪律是不是还在被核对器执行。
        _e_tag = [f"K{_k}" for _k, _v in sorted(_INTERP.items())
                  if not (_v.startswith("[窄化]") or _v.startswith("[降级]"))]
        check(not _e_tag,
              f"⑧h `判读` 标签须为 `[窄化]` 或 `[降级]`：不合 {_e_tag or '无'}")


# ⑨ ★★ P134-14b（Cycle 262）：证据行「边界」栏的**形态**守卫。
#   动机：`evidence/table.md` 的**新增行规则 3** 早已写着「『不能外推为』必须显式写出相邻但
#   未验证的命题 —— **这一栏不得写「无」**」。这条规则**本身就是正向可判的**（非空 ∧ ≠「无」∧
#   ≥1 边界命题），但审计对它**零**处检查（`grep -c 边界 audit_consistency.py` = 0）⇒
#   「体例有法、无器」：现有栏全靠作者自觉，下一行写「无」不会有任何报错。
#
#   ★★ 三条设计边界（与 `P134-14b` 卡同义，改动本项前必须读）：
#   (a) **只检查、只报红，不改任何已发布证据行**（`evidence/table.md` append-only）。
#   (b) **新纪律不追溯**：老块没有这一行**不算缺陷**（历史格式不同，且部分是 `-CORR` 追加块，
#       按设计不重述边界）⇒ 只有编号 **≥ `BOUNDARY_FROM`** 的**主块**（`D-<n>`，无后缀）
#       才**必须**有该行。⇒ 「缺行数」只**打印**，不做断言。
#   (c) 本项**只判形态**，**不判**「那栏写的相邻命题对不对」（那是人读）⇒
#       **不得**把 ⑨a–⑨c 通过读成「边界已声明正确」。
section("⑨", '证据行「边界」栏的形态（P134-14b）')
BOUNDARY_LABELS = ("边界", "边界（不得外推）")   # ★ 现存只有这两种标签；第三种出现即报红（防漂移）
BOUNDARY_FROM = 162                              # ★ 生效起点：本项落地时的**下一行**编号
_NONE_WORDS = {"无", "**无**", "—", "-", "－", "none", "n/a", "na", "空"}
# ★ ⑨c 的**限定/否定**词面。★★ 首版只用「不得/不能/未测/仅/只测」⇒ 实测**假红 3 条**
#   （`D-77` 写「未对 `H55` 作任何裁决 · 未重测」、`D-95` 写「只能谈/只排除/不是二分」、
#   `D-98` 写「只说明/不说」——全是**合格的边界陈述**，只是没命中那 6 个词）。
#   ⇒ 词面按**实测语料**扩到「限定 + 否定」两族；★ 仍**不**收裸「无」「只」（它们在几乎任何句子
#   里都出现 ⇒ 会让 ⑨c 恒真），只收带宾语的形态（`只能/只测/只说明/只排除/只说/只给/只约束`）。
#   ★★ 这是**形态判据**，不是语义判据：它只能否掉「空 / 见卡片 / 同 D-x」这类**没有限定**的格子。
_U4NEG9 = re.compile(
    r"不得|不能|不可|不应|不该|不覆盖|不代表|不保证|不等同|不适用|不成立|不算|不足|"
    r"未(测|扫|验证|证明|覆盖|做|核|对|重测|能|曾|知|作)|仅|只能|只测|只覆盖|只说明|只排除|只说|"
    r"只给|只约束|无法|无从|并非|不是|边界"
)
if tb.exists():
    _t9 = tb.read_text(encoding="utf-8")
    _hdr9 = [(m.start(), m.group(1)) for m in
             re.finditer(r"^#{2,4}\s+\*{0,2}(D-\d+(?:-[A-Za-z]+\d*)?)", _t9, re.M)]
    _blk9 = []
    for _i, (_pos, _d) in enumerate(_hdr9):
        _end = _hdr9[_i + 1][0] if _i + 1 < len(_hdr9) else len(_t9)
        _blk9.append((_d, _t9[_pos:_end]))
    # ★ 「边界类标签」= 标签里含「边界」二字的行（不论是否在 BOUNDARY_LABELS 里）
    _alllab9 = []
    for _d, _b in _blk9:
        for _m in re.finditer(r"^\|\s*\*\*([^*]{1,24})\*\*\s*\|(.*)$", _b, re.M):
            if "边界" in _m.group(1):
                _alllab9.append((_d, _m.group(1).strip(), _m.group(2)))
    # ★★ 关键：表行的「单元格文本」= 标签 `|` 之后到**行末 `|` 之前**。首版没剥尾部 `|` ⇒
    #   注入「无」后实测 `c.strip()` = `无 |` ⇒ ⑨b **假通过**（注入实验暴露，见决定二百五十一）。
    #   ⇒ 统一剥掉行末竖线再判定（只影响判定口径，不改任何行）。
    _norm9 = lambda c: re.sub(r"\|\s*$", "", c).strip()
    _rows9 = [(d, _norm9(c)) for d, lab, c in _alllab9 if lab in BOUNDARY_LABELS]
    _blocks_with9 = {d for d, _ in _rows9}
    _main9 = [(d, c) for d, c in _rows9 if re.fullmatch(r"D-\d+", d)]
    _deriv9 = [(d, c) for d, c in _rows9 if not re.fullmatch(r"D-\d+", d)]
    _empty9 = [d for d, c in _rows9 if not c.strip()]
    _none9 = [d for d, c in _rows9
              if c.strip("*").strip().strip("「」\"'「」 ").lower() in _NONE_WORDS]
    _noneg9 = [d for d, c in _rows9 if not _U4NEG9.search(c)]
    # ★ ⑨d 只查**主块**的标签：派生块（`-CORR`/`-ERRATA`）的「更正一（边界收窄）」这类行是
    #   **更正条目的标题**，不是「边界栏」本身（它有自己的层级语义）⇒ 收进白名单会混淆两层结构。
    _badlab9 = sorted({lab for d, lab, _ in _alllab9
                       if re.fullmatch(r"D-\d+", d) and lab not in BOUNDARY_LABELS})
    # (b) 缺行：只打印，不断言
    _main_ids9 = [d for d, _ in _blk9 if re.fullmatch(r"D-\d+", d)]
    _deriv_ids9 = [d for d, _ in _blk9 if not re.fullmatch(r"D-\d+", d)]
    # ★ 去重：证据表存在**同号两条标题行**（`D-103` 等，已在 `DUP-OK` 声明，见 ③）⇒
    #   `_main_ids9` 是**标题行**列表、不是唯一编号集合；「缺行」以**唯一编号**计。
    _miss_main9 = sorted({d for d in _main_ids9 if d not in _blocks_with9},
                         key=lambda x: int(re.findall(r"\d+", x)[0]))
    _miss_deriv9 = sorted({d for d in _deriv_ids9 if d not in _blocks_with9})
    _maxmain9 = max((int(re.findall(r"\d+", d)[0]) for d in _main_ids9), default=0)

    print(f"      （证据块标题行 {len(_blk9)} 条：主块 {len(_main_ids9)} 条（唯一 "
          f"{len(set(_main_ids9))} 个编号）· 派生块 {len(_deriv_ids9)} 条"
          f"；有边界行 **{len(_blocks_with9)}** 个块 / {len(_rows9)} 行"
          f"——主块 {len(_main9)} 行 · 派生块 {len(_deriv9)} 行）")
    print(f"      （★ 只报不判：主块**缺**边界行 {len(_miss_main9)} 个"
          f"（最大 D-{max((int(re.findall(chr(92) + 'd+', d)[0]) for d in _miss_main9), default=0)}），"
          f"派生块缺 {len(_miss_deriv9)} 个 ⇒ **不追溯**，见本项 (b)）")
    print(f"      （★ 生效起点 D-{BOUNDARY_FROM}（现存主块最大 D-{_maxmain9}）⇒ "
          f"新行必须带该栏；老行只做形态检查）")
    check(not _empty9, f"⑨a 边界栏不得为空：空 {_empty9 or '无'}")
    check(not _none9, f"⑨b 边界栏不得写「无」（新增行规则 3）：违规 {_none9 or '无'}")
    check(not _noneg9,
          f"⑨c 边界栏须含 ≥1 否定/边界命题（`不得/不能/未测/仅/边界…`）：缺 {_noneg9 or '无'}")
    check(not _badlab9,
          f"⑨d **主块**边界栏标签须 ∈ {list(BOUNDARY_LABELS)}（防标签漂移）：越界 {_badlab9 or '无'}")
    _need9 = [d for d in _main_ids9
              if int(re.findall(r"\d+", d)[0]) >= BOUNDARY_FROM and d not in _blocks_with9]
    check(not _need9,
          f"⑨e 主块编号 ≥ D-{BOUNDARY_FROM} 必须带边界栏：缺 {_need9 or '无'}")

# ⑩ ★★ P134-14d（Cycle 264）：`K27` 四条判定式的**字符串同一性**（`P133-1` 同型缺陷**换了载体**）。
#   动机：`K27`（`P134-14a`）把 `R-A`/`R-B`/`R-C`/`R-D` 的判定式写进归档，唯一实现来源是
#   `.ops/scripts/check_cards.py` 的 `_u4_sections`（默认 `kws` + 标题层级正则 + `DIRECTION`
#   排除）与 `_U4_POS`/`_U4_AX`/`_U4_Q`（模块级 `re.compile`）。而 ⑧e–⑧h 的同一性断言**只管**
#   `判读` 字段 ⇒ 探针正则一改，`K27` 的文本就是**谎**且无人发现。
#   ★★ **这不是假想缺陷**：`P134-14a` 手抄当轮就漂了 —— 源码 `只(?:测|…` 被抄成 `只(测|…`
#     （丢 `?:`，捕获组语义随之改变），另有 `_U4_AX`/`_U4_Q` 被抄成「人话摘要」而非模式串。
#   口径：**字符串同一性**，不判正则等价、不做语义判断；两侧都从**源码/归档**机械取，
#   任一侧改动即红。★ 本项**不改** `--probe-u4` 的判定行为、不进 `INTERP`、不改任何卡。
section("⑩", '`K27` 判定式 ↔ check_cards.py 源码（字符串同一性；P134-14d）')
_K27_SRC = ROOT / ".ops" / "scripts" / "check_cards.py"


def _k27_from_source():
    """从 check_cards.py **源码**取四件判定式（AST，不 import：不让只读审计执行被审模块）。"""
    src = _K27_SRC.read_text(encoding="utf-8")
    tree = ast.parse(src)
    got = {}
    pats = {}
    for nd in tree.body:
        if not isinstance(nd, ast.Assign):
            continue
        for tg in nd.targets:
            if isinstance(tg, ast.Name) and tg.id in ("_U4_POS", "_U4_AX", "_U4_Q"):
                v = nd.value
                if (isinstance(v, ast.Call) and getattr(v.func, "attr", "") == "compile"
                        and v.args and isinstance(v.args[0], ast.Constant)
                        and isinstance(v.args[0].value, str)):
                    pats[tg.id] = v.args[0].value
    for nd in tree.body:
        if isinstance(nd, ast.FunctionDef) and nd.name == "_u4_sections":
            seg = ast.get_source_segment(src, nd) or ""
            kws = ast.literal_eval(nd.args.defaults[-1]) if nd.args.defaults else ("边界",)
            mlv = re.search(r"#\{(\d),(\d)\}", seg)
            lv = f"#{{{mlv.group(1)},{mlv.group(2)}}}" if mlv else None
            mex = re.search(r"\.startswith\(['\"]([^'\"]+)['\"]\)", seg)
            got["R-A"] = f"kws={kws!r} levels={lv} exclude={mex.group(1) if mex else None}"
    for _k, _n in (("R-B", "_U4_Q"), ("R-C", "_U4_AX"), ("R-D", "_U4_POS")):
        if _n in pats:
            got[_k] = pats[_n]
    return got


def _k27_from_archive():
    """从 `CARD-CHECKLIST.md` 的 ```k27-judge 代码块取四行（`R-x: <payload>`）。"""
    p = ROOT / "CARD-CHECKLIST.md"
    if not p.exists():
        return {}
    t = p.read_text(encoding="utf-8")
    m = re.search(r"```k27-judge\n(.*?)\n\s*```", t, re.S)
    if not m:
        return {}
    out = {}
    for ln in m.group(1).splitlines():
        mm = re.match(r"^\s*(R-[ABCD])\s*[：:]\s*(.+?)\s*$", ln)
        if mm:
            out[mm.group(1)] = mm.group(2)
    return out


if not _K27_SRC.exists():
    check(False, f"⑩ 找不到判决式源码 {_K27_SRC}（`K27` 的判定式无实现来源）")
else:
    try:
        _s10 = _k27_from_source()
        _src_err10 = None
    except Exception as _e10:
        _s10, _src_err10 = {}, f"{type(_e10).__name__}: {_e10}"
    _a10 = _k27_from_archive()
    check(not _src_err10 and set(_s10) == {"R-A", "R-B", "R-C", "R-D"},
          f"⑩ 须能从 check_cards.py 源码取全四件判定式（{_src_err10 or sorted(_s10)}）")
    check(set(_a10) == {"R-A", "R-B", "R-C", "R-D"},
          f"⑩ 须能在 `CARD-CHECKLIST.md` 找到 ```k27-judge 块并取全四行（实际 {sorted(_a10) or '无'}）")
    if not _src_err10 and _a10:
        _diff10 = []
        for _k in ("R-A", "R-B", "R-C", "R-D"):
            if _k not in _s10 or _k not in _a10:
                continue
            if _s10[_k] != _a10[_k]:
                _s, _a = _s10[_k], _a10[_k]
                _at = next((i for i, (x, y) in enumerate(zip(_s, _a)) if x != y),
                           min(len(_s), len(_a)))
                _diff10.append(f"{_k}(源码{len(_s)}字 vs 归档{len(_a)}字，首异@{_at}："
                               f"源码…{_s[max(0,_at-6):_at+10]}… ≠ 归档…{_a[max(0,_at-6):_at+10]}…)")
        check(not _diff10,
              f"⑩ `K27` 判定式须与源码**逐字相同**：不一致 {_diff10 or '无'}")

# ============================================================================
# ⑪ ★★★ P135-17（Cycle 280）：**自盘存** —— 审计自己有没有跑全
# ----------------------------------------------------------------------------
# ★ 为什么必须有这一项（本 cycle 注入实测，不是假想）：
#   把 `evidence/table.md` 改名 ⇒ ③/④b/⑨ 三段**静默跳过**，执行数 41→29
#   （**12 个检查消失**），而审计**不报「有检查没跑」**。当时唯一的红来自 ⑦
#   （它另扫 `dir*/`），报的却是「证据表缺 VERDICT 行」= **诊断错误**。
#   ⇒ 覆盖丢失本身必须是**断言**，不能靠别的项**偶然**撞上。
# ★ 判据形态（沿用 `P135-16` §六 的接线原则）：
#   只断言「**已执行**的检查数」与「十项是否都跑过」——**不**为任何「恒失败分支」
#   造必然通过的断言（那是假守卫，同 `k17` 的结构性空）。
# ★ 本项**钉的是当前库的实测值**（与 `-REC-29/30/31` 同性质）：新增/删除一个
#   `check()` 或让某项的守卫条件变化 ⇒ **会红**，那是**预期**，改数须走新 revision。
# ============================================================================
# ⑫ `find` 起点为裸变量时须可证已解析（`P135-67`，Cycle 319，决定三百〇八）
# ----------------------------------------------------------------------------
# 缺陷：`find` 默认（`-P`）**不跟随命令行给出的起点本身**。若起点是符号链接，它返回
#   **0 件、rc=0、无 stderr** ⇒ 计数为 0 而看起来成功。实测（本 cycle）：
#   `find /home/ec2-user/sgmn-loop -type f` = 0；`find /home/ec2-user/sgmn-loop/` = 4004。
#   ★ 而 `md5sum .../MANIFEST.md` **能**穿过同一链接 ⇒ 「逐件 md5 都对得上」**不能**证明
#   「枚举到了东西」（两条代码路径不同）⇒ 这个错**不会被任何 md5 交叉核对发现**。
# ★ 为何只有这条规则：安全性由**机制**决定，不是由写法决定。
#   ① `find "$ROOT/$x"` —— 符号链接是**中间分量**，VFS 解析，`-P` 管不到 ⇒ 安全。
#   ② `cd X && find .` / `find ./rel` —— 起点是相对路径，不涉及符号链接 ⇒ 安全。
#   ③ `find "$VAR"`     —— 起点**就是**那条路径 ⇒ `VAR` 是链接时返回 0 ⇒ **本项只判这一种**。
#   ⇒ `①`/`②` 两类**不入守卫**：对它们做静态 cwd 推导必然大量误报，而**误报的守卫会被
#     加白名单加到失效**，比没有守卫更糟（`P135-67` §1.5-2）。
# ★ Python 侧**另判**、不并入：实测 `os.walk`/`Path.rglob`/`os.scandir`/`glob.glob`
#   **都跟随**起点符号链接（各返回 4004 件）⇒ `ROOT` 未解析在 Python 里**不是**缺陷。
#   同一个「未解析的裸根」在两种枚举器里结论相反 ⇒ 不能统一「修」。
# ★ 剔注释：本守卫扫**本仓脚本源码**，而本卡正文必然要提到反模式写法（`find "$ROOT"`）。
#   不剔注释就会**自我引爆** —— `P135-63` 的守卫已实测踩过（rc=21 假红，报的是我自己注释里的示例）。
#   已知局限：路径含「空格 + `#`」会被误剔（实测脚本树无此情形）；`${x#pat}` 不受影响（`#` 前无空白）。
section("⑫", '`find` 起点为裸变量时须可证已解析（P135-67）')
_D67_DIR = pathlib.Path(__file__).resolve().parent          # .ops/scripts（与 cwd 无关）


def _d67_strip_comment(line):
    """剔整行注释与行尾注释。只在 `#` **前有空白或在行首**时剔 —— 这样 `${x#"$ROOT"/}` 不被剔。"""
    return re.sub(r"(^|\s)#.*$", r"\1", line)


def _d67_scan():
    """**唯一**的 `find` 站点分类器。返回 [(文件, 行号, 变量|None, 类别)]，类别 ∈ bare/suffix/other。

    ★★★ 为什么必须是**唯一**一处：`⑫a`（判违规）与 `⑫e`（判普查覆盖）都要知道
      「哪个站点是裸变量起点」。第一版让它们各自写了一遍分类逻辑，用语不同
      （`find "$ROOT/$x"` 的斜杠在引号**内**、`find "$ROOT"/x` 的斜杠在引号**后**），
      于是同一棵树被数出两个结果（bare 5 vs 0、suffix 1 vs 2）—— 而两者都"看起来正常"。
      ⇒ 现在两者都从**同一次扫描**派生：「两处数字一致」不再是一条要验证的性质，
        而是构造上不可能不一致（`P135-63` §8 已立此纪律：同一事实不得有两个定义点）。
    """
    out = []
    for f in sorted(_D67_DIR.glob("*.sh")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for i, raw in enumerate(lines, 1):
            s = _d67_strip_comment(raw)
            if not re.search(r"\bfind\s", s):
                continue
            m = re.search(r'\bfind\s+(?:-[HLP]\s+)?("[^"]*"|\S+)', s)
            tok = m.group(1) if m else ""
            nxt = s[m.end():m.end() + 1] if m else ""
            # 形态 ① `"$VAR"`（引号后紧跟空格/行尾/续行符）
            q_bare = re.fullmatch(r'"\$([A-Za-z_][A-Za-z_0-9]*)"', tok)
            # 形态 ② `"$VAR/x…"`（斜杠在**引号内**）
            q_suf = re.match(r'"\$([A-Za-z_][A-Za-z_0-9]*)/', tok)
            if q_suf or (q_bare and nxt == "/"):
                out.append((f.name, i, None, "suffix"))       # 符号链接是**中间分量** ⇒ 安全
            elif q_bare and nxt in ("", " ", "\\", ";"):
                out.append((f.name, i, q_bare.group(1), "bare"))
            else:
                out.append((f.name, i, None, "other"))         # `.` / `./x` / 字面名 / `$(…)` / 散文
    return out


def _d67_unquote(rhs):
    """剥掉**一层**成对的外层双引号。`dst="$(readlink -f x)"` 也要能被认出。"""
    if len(rhs) >= 2 and rhs[0] == rhs[-1] == '"':
        return rhs[1:-1].strip()
    return rhs


# ★ 前导分量：rhs 必须**以变量引用开头**（`"$UP/…"` / `"${UP}/…"` / `"$UP"`）。
#   ★★★ 为何必须是**前导**、不能是「rhs 里出现过」：`MSG="see $ROOT below"` 里 `$ROOT`
#     已解析，但 `MSG` 是一句话、不是路径 ⇒ 用「出现过」会把它判成已解析，
#     将来 `find "$MSG"` 就被**静默放行**。那是**假绿**，比假红危险得多
#     （`P135-67` §9.3 已立纪律：判据宁可假红不可假绿）。
#   ★ 实测核对（本卡 `T2`）：真实树 5 个裸站点上，本规则与旧规则（`findall` 任意位置）
#     **逐站点判定完全相同** ⇒ 这是**证明能力**的变化，不是 `⑫a` 语义的变化。
_D67_LEAD = re.compile(r"^\$\{?([A-Za-z_][A-Za-z_0-9]*)")
# ★ 直接解析的**命令形态**（`P135-72`）：见 `_d67_direct()` —— 不能只做子串测试。
_D67_CMD = re.compile(r"^\$\(\s*(readlink|realpath)\b([^)]*)")
_D67_NOSYM = re.compile(r"(?:--no-symlinks|--strip)\b")
_D67_RSHORT = re.compile(r"(?:^|\s)-[A-Za-z]*s")


def _d67_direct(rhs):
    r"""rhs 是否是**真的解开符号链接**的直接解析（`readlink -f` / `realpath`）。

    ★★★ 为何不能只写 `re.match(r"\$\(\s*(?:readlink\s+-f|realpath)\b")`：
      `realpath\b` 这个子串测试对**任何** realpath 开关都成立，包括
      `realpath -s` / `--strip` / `--no-symlinks` —— 而它们的意思是
      **“don't expand symlinks”**，正是本守卫要保证的那个性质的**否定**。
      ⇒ 那条正则会把「明确不解析符号链接」的命令当成**种子（硬结论）** = **假绿**。
    ★ 这是**从诊断功能反推出来**的缺陷（`P135-72`）：写「为什么证不出来」必须先枚举
      「什么算证出来了」；一枚举就发现接受面比声称的**宽**。
    ★ 另：本判定对 `realpath -m`/`-e`/`-L`/`--relative-to` 一律**接受** —— `-m` 只影响
      「不存在的分量」，存在分量仍被解开，不存在的分量**不可能是链接** ⇒ 安全。
    ★ 但 `readlink` 必须带 `f`：`readlink -e` 不认 ⇒ 假红（已知边界，方向是安全的）。
    """
    m = _D67_CMD.match(rhs)
    if not m:
        return False
    cmd, args = m.group(1), m.group(2)
    if _D67_NOSYM.search(args) or _D67_RSHORT.search(args):
        return False                          # -s / --strip / --no-symlinks：不展开
    if cmd == "readlink":
        return bool(re.search(r"(?:^|\s)-[A-Za-z]*f", args))
    return True                               # realpath（默认 -P，展开符号链接）


def _d67_graph(text, upto):
    """从**脚本文本**解析赋值图。返回 `(seeds, edges)`；与文件系统无关 ⇒ 可自测（⑫g/⑫h）。

    `seeds`: {变量: (行号, rhs)}  —— `VAR=$(readlink -f …)` / `$(realpath …)`
    `edges`: {变量: [(行号, rhs, 前导上游变量)]} —— `VAR="$UP/…"`
    ★ 只收**行号 < upto** 的赋值：证明只能用**站点之前**的行（同旧实现）。
    """
    seeds, edges = {}, {}
    for i, raw in enumerate(text.splitlines(), 1):
        if i >= upto:
            break
        s = _d67_strip_comment(raw)
        mm = _D67_ASSIGN.search(s)
        if not mm:
            continue
        name, rhs = mm.group(1), _d67_unquote(mm.group(2).strip())
        if _d67_direct(rhs):
            seeds.setdefault(name, (i, rhs))
            continue
        lm = _D67_LEAD.match(rhs)
        if lm and lm.group(1) != name:            # `A="$A/x"` 不是证明
            edges.setdefault(name, []).append((i, rhs, lm.group(1)))
    return seeds, edges


def _d67_chain(proved, var):
    """沿 `parent` 走到底，返回 [(变量, 行号, rhs)] —— 列表**末尾是种子**。"""
    out, cur, guard = [], var, 0
    while cur is not None:
        rec = proved.get(cur)
        if rec is None:
            return None
        out.append((cur, rec[0], rec[1]))
        cur = rec[2]
        guard += 1
        assert guard <= len(proved) + 2, "证明链出现环 ⇒ `parent` 不是严格后退的（实现错误）"
    return out


def _d67_solve(graph, var):
    """**最小不动点**：从 `seeds` 出发反复传播 `edges`，直到无新增。

    返回 `(是否可证, 证明链 | None, 迭代轮数)`。

    ★★★ 为何是**不动点**而不是「传递一层」：可证性是 `edges` 上的**传递闭包**，
      一层近似是**按构造就错**的 —— 它在今天的树上碰巧够用，只是因为最深链恰好是 1。
      实测（本卡 `T1`）：两层链 `ROOT←readlink; BASE="$ROOT/x"; dst="$BASE/y"` 旧实现返回
      **False** ⇒ 假红，且**当前树上无此站点** ⇒ 「现在不响、将来必然响」。
    ★★★ 为何**必须**从 `seeds` 单调生长、不预设任何「可证」：环 `A="$B/x"; B="$A/y"`
      **没有**最小不动点意义上的解（互相要求对方先成立）⇒ 从空集出发得到的答案就是
      「不可证」，而且**按构造终止**：`proved` 只增不减、名字有限 ⇒ 每轮至少 +1，
      最多 `len(名字)+1` 轮就无变化。
    ★★★ 为何**不用**「跑 N 轮就停」：N 是魔数，遇到比 N 更深的链会**静默漏判**
      （同「第三类算残差」那族假守卫）。下面的 `assert` 是**上界的证明**而非兜底截断：
      触发它说明实现有 bug（`proved` 不减了），不是「树太深」。
    """
    seeds, edges = graph
    proved = {k: (ln, rhs, None) for k, (ln, rhs) in seeds.items()}
    names = set(seeds) | set(edges)
    iters = 0
    while True:
        iters += 1
        changed = False
        for name, lst in edges.items():
            if name in proved:
                continue
            for (ln, rhs, up) in lst:
                if up in proved:
                    proved[name] = (ln, rhs, up)
                    changed = True
                    break
        if not changed:
            break
        assert iters <= len(names) + 1, (
            f"不动点迭代超过上界 {len(names) + 1} 轮 —— 上界是证明过的"
            f"（proved 只增、名字有限），触发即实现错误，不是「树太深」")
    return (var in proved), _d67_chain(proved, var), iters


def _d67_prove(fname, var, upto):
    """文件版封装：读 `fname`，只用到第 `upto` 行。返回 `(是否可证, 链, 轮数)`。"""
    try:
        text = (_D67_DIR / fname).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, None, 0
    return _d67_solve(_d67_graph(text, upto), var)


def _d67_proved(fname, var, upto):
    """兼容旧签名：只回答「是否可证」。"""
    return _d67_prove(fname, var, upto)[0]


# ★★★ `P135-72`（Cycle 321，决定三百一十）：**为什么证不出来**。
#   ★ 这一节的唯一职责是**解释**，不参与判决：`⑫a` 的通过/不通过完全由 `_d67_solve` 决定，
#     本节的输出只出现在**报红的消息**里。⇒ 加诊断不会让任何站点由红转绿（`⑫k` 守着）。
#   ★★★ 为何必须复刻 `_d67_solve` 的**候选顺序**：`_d67_graph` 对同名变量的**每一次**赋值
#     都记一条边，`_d67_solve` 逐个尝试、取**第一个**上游已成立的。
#     ⇒ 若诊断图省事只看「最后一次赋值」，它会对 `V=$A/x`(行5) + `V=$B/y`(行9)
#       这种情形**自信地报错原因**，而实际上站点早已可证。
#     诊断与判决一旦各说各话，守卫就会在「红着但理由错」的状态里腐烂。
#   ★ 赋值正则**提到模块级**：诊断与解析器必须用同一个正则（同一事实不得有两个定义点，
#     同 `_d67_scan` 的纪律）。
_D67_ASSIGN = re.compile(r"(?:^|[;\s])\s*(?:local\s+|declare\s+)?([A-Za-z_][A-Za-z_0-9]*)=(.*)$")
_D67_ANYVAR = re.compile(r"\$\{?([A-Za-z_][A-Za-z_0-9]*)")
_D67_CMDSUB = re.compile(r"\$\(([^)]*)\)")


def _d67_assigns(text, var):
    """某变量的**全部**赋值行 `[(行号, rhs)]` —— 与 `_d67_graph` 共用 `_D67_ASSIGN`。"""
    out = []
    for i, raw in enumerate(text.splitlines(), 1):
        mm = _D67_ASSIGN.search(_d67_strip_comment(raw))
        if mm and mm.group(1) == var:
            out.append((i, _d67_unquote(mm.group(2).strip())))
    return out


def _d67_why_text(text, var, upto, path=()):
    """返回「证不出来的理由」；**可证则返回 `""`**（与 `_d67_solve` 同判据、同候选序）。

    四类理由，对应 `P135-70` §8 的三条边界：
      ① 变量在**中段**（只认前导分量）· ② 命令**不在**直接解析白名单
      ③ 赋值在**站点之后** / 本文件**无赋值**（跨文件）· ④ **环**（无解）
    """
    trail = " ⇐ ".join(f"${p}" for p in path + (var,))
    if var in path:
        return f"{trail} ⇒ **环**（互相引用；从空集出发无解，故不可证 —— 这是语义选择）"
    asg = _d67_assigns(text, var)
    before = [(i, r) for i, r in asg if i < upto]
    after = [(i, r) for i, r in asg if i >= upto]
    if not before:
        if after:
            return (f"{trail} ⇒ 赋值在**站点之后**（赋值 @"
                    f"{','.join(str(i) for i, _ in after)}，站点 @{upto}；"
                    f"静态只认站点**之前**的行）")
        return (f"{trail} ⇒ 本文件里**无赋值**（跨文件解析、或来自环境/父脚本；"
                f"静态只认**本文件**）")
    reasons = []
    for ln, rhs in before:                        # ★ 与 `_d67_solve` 同序：先命中先成立
        if _d67_direct(rhs):
            return ""                            # 种子 ⇒ 本就该可证（不该走到这里）
        lm = _D67_LEAD.match(rhs)
        if lm and lm.group(1) != var:              # 前导分量 ⇒ 递归到上游
            if _d67_why_text(text, lm.group(1), upto, path + (var,)) == "":
                return ""
            reasons.append(_d67_why_text(text, lm.group(1), upto, path + (var,)))
            continue
        mc = _D67_CMDSUB.search(rhs)
        if mc:
            cmd = (mc.group(1).split() or ["?"])[0]
            if cmd == "realpath" and not _d67_direct(rhs):
                reasons.append(f"{trail}@{ln} ⇒ `$({mc.group(1).strip()[:40]})` 带了"
                               f"**不展开符号链接**的开关（`-s`/`--strip`/`--no-symlinks`）"
                               f"⇒ 不是直接解析")
                continue
            reasons.append(f"{trail}@{ln} ⇒ 用 `$({mc.group(1).strip()[:32]})` 解析，"
                           f"而命令 `{cmd}` **不在**直接解析白名单"
                           f"（只认 `readlink -f` / `realpath`）")
            continue
        mv = _D67_ANYVAR.search(rhs)
        if mv and not lm:
            reasons.append(f"{trail}@{ln} ⇒ `{rhs[:36]}` 里 `${mv.group(1)}` 出现在**中段"
                           f"**（只认**前导分量**：只有路径前缀才传递已解析性）")
            continue
        if lm:                                     # 前导分量指向自己
            reasons.append(f"{trail}@{ln} ⇒ **自引用** `{rhs[:36]}`")
            continue
        reasons.append(f"{trail}@{ln} ⇒ rhs 是**字面量/非路径** `{rhs[:36]}`")
    return reasons[0] if reasons else f"{trail} ⇒ 未找到可用的赋值"


def _d67_why(fname, var, upto):
    """文件版：读 `fname` 并给出理由（可证则 `""`）。"""
    try:
        text = (_D67_DIR / fname).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return f"${var} ⇒ 文件 {fname} 读不到"
    return _d67_why_text(text, var, upto)


# 白名单：**只允许**「静态判据看不见、但有运行期背书」的情形。每条必须给
#   (理由, 背书所在文件, 背书原文片段) —— 三者缺一即红，且背书片段必须在文件里**真的存在**。
#   ★ 为何要「背书原文必须存在」：否则白名单会腐烂成一张过期的豁免表
#     （同 `P135-38`/`P135-39`：索引不自动重生成，才不会丢掉「为什么豁免」这条唯一信息）。
#   ★ 为何要 ≤ 2 条：白名单是**例外账本**，条数一多就说明规则选窄了或改法选错了。
_D67_WHITELIST = {
    ("rebuild_full.sh", "PKG"): (
        "`:19` 由 `$(dirname \"$ROOT\")/.pkg/SGMN_LOOP_PACKAGE` 构造、由 `mkdir -p` 建出，"
        "是**真实目录**而非符号链接；静态判据看不到这一点，故以运行期断言背书。",
        "rebuild_full.sh",
        '[ ! -L "$PKG" ]',
    ),
}

_d67_rows = _d67_scan()
_d67_bare = [(f, ln, v) for f, ln, v, k in _d67_rows if k == "bare"]
_d67_n_all = len(_d67_rows)
# ★ `_d67_detail` 是 ⑫a 与 ⑫i 的**唯一**数据来源（同 `_d67_scan` 的理由：
#   同一事实不得有两个定义点）。每项 = (文件, 行号, 变量, 是否可证, 证明链|None)
_d67_detail, _d67_bad, _d67_ok, _d67_wl_used = [], [], [], set()
# ★ `P135-72`：每个裸站点的「为何证不出来」——**只用于解释**，不参与 `_okp` 的求值
_d67_why_all = {}
for _f, _ln, _v in _d67_bare:
    _okp, _ch, _it = _d67_prove(_f, _v, _ln)
    _d67_why_all[f"{_f}:{_ln}(${_v})"] = _d67_why(_f, _v, _ln)
    if _okp:
        _d67_detail.append((_f, _ln, _v, True, _ch))
        _d67_ok.append(f"{_f}:{_ln}(${_v})")
    elif (_f, _v) in _D67_WHITELIST:
        _d67_detail.append((_f, _ln, _v, "W", None))
        _d67_wl_used.add((_f, _v))
        _d67_ok.append(f"{_f}:{_ln}(${_v}:白名单)")
    else:
        _d67_detail.append((_f, _ln, _v, False, None))
        _d67_bad.append(f"{_f}:{_ln}(${_v})")
# ★★★ 报红时必须**说明理由**：三种假红各自的诊断行必须可见且互不混淆（`P135-72` 判据①）。
#   ★ 为何这不是「把错误信息写详细一点」而已：白名单上限已收紧到 **1**（REV2），
#     所以「证不出来」时已经没有「再加一条豁免」这条路。若不给理由，
#     下一个人只有两个选择：**改松判据** 或 **让审计一直红着** —— 两者都坏。
_d67_why_bad = [f"\n         · {k} ⇒ {_d67_why_all[k]}" for k in _d67_bad]
check(not _d67_bad,
      f"⑫a 起点为裸变量的 `find` 必须可证已解析（同文件 `readlink -f`/`realpath`，或白名单）："
      f"违规 {_d67_bad or '无'}"
      f" · ★ 实测核对 **{len(_d67_bare)}** 个裸变量站点"
      f"（已证 {len([x for x in _d67_ok if '白名单' not in x])} / 白名单 {len(_d67_wl_used)}）"
      f"· `find` 站点总数 {_d67_n_all}"
      + ("\n       ★ 证不出来的**具体理由**（逐站点）：" + "".join(_d67_why_bad)
         if _d67_why_bad else ""))

# ★★★ REV2（`P135-70`，Cycle 320）：上限 **2 → 1**。
#   `P135-67` §5 冻结的是 2；本轮把证明能力从「一层传递」提到**不动点**（`_d67_solve`）
#   ⇒ 假红的唯一已知来源消失了 ⇒ 上限可以、也应该收紧。
#   ★ 为何不是 0：`rebuild_full.sh:810 ($PKG)` 的 `PKG=${SGMN_PKG:-$(dirname "$ROOT")/.pkg/…}`
#     前导变量是 `SGMN_PKG`（用户可传任意路径，含链接）而 `ROOT` 在 `rebuild_full.sh` 里本身
#     未解析 ⇒ **静态永远证不出来**，这不是「规则选窄了」，是这条事实本身不可静态判定。
#   ★ 收紧的意义：若将来出现第 2 条豁免请求，**必须**先改证明引擎或改代码，不能再加白名单
#     —— 否则就会走上「假红 ⇒ 加白名单 ⇒ 上限涨到 3 ⇒ 判据失效」的滑坡（本卡派生理由原文）。
check(len(_D67_WHITELIST) <= 1,
      f"⑫b 白名单条目数 = {len(_D67_WHITELIST)}（上限 **1**，REV2 由 2 收紧）"
      f"——★ 条数一多就说明证明引擎或改法有问题；白名单是**例外账本**，不是常态")

_d67_wl_bad = [f"{k}" for k, v in _D67_WHITELIST.items() if not v[0].strip()]
check(not _d67_wl_bad, f"⑫c 白名单理由不得为空：{_d67_wl_bad or '全部非空'}")

# 陈旧 + 背书：白名单条目必须 ① 对应的裸站点仍存在 ② 背书片段在文件里真的存在
_d67_wl_stale = []
for (_wf, _wv), (_wreason, _bfile, _bsnip) in _D67_WHITELIST.items():
    if (_wf, _wv) not in {(f, v) for f, _, v in _d67_bare}:
        _d67_wl_stale.append(f"{_wf}:${_wv} 已不存在（陈旧）")
        continue
    try:
        _btxt = (_D67_DIR / _bfile).read_text(encoding="utf-8", errors="replace")
    except OSError:
        _d67_wl_stale.append(f"{_wf}:${_wv} 的背书文件 {_bfile} 读不到")
        continue
    if _bsnip not in _btxt:
        _d67_wl_stale.append(f"{_wf}:${_wv} 的背书片段在 {_bfile} 里**不存在**"
                             f"（豁免已失去运行期依据）")
check(not _d67_wl_stale, f"⑫d 白名单不得陈旧、且背书必须真实存在：{_d67_wl_stale or '全部有效'}")

# 覆盖断言（本卡 `T1`/`T2` 的常设版）。
# ★★★ 为何不能用「三类之和 == 总数」配一个**残差**类：那样第三类 = 总数 − 前两类，
#   `sum == total` 恒真、**断言在数学上不可能失败** —— 那是本 loop 反复处理的「假守卫」形态
#   （本卡自查时第一版正是这么写的，已改）。⇒ 改为：三类各自**独立**计数后与
#   **本轮实测冻结值**逐数比对 —— 树变了就红，那是**预期**，改数须走新的 revision
#   （与 `_CHECK_BUDGET` 同性质，`P135-17` 已立此纪律）。
# ★ 计数**复用** `_d67_rows`（唯一分类器），不再扫第二遍 ⇒ ⑫a 与 ⑫e 不可能互相矛盾。
# ★★★ Cycle 357（决定三百四十八）重新普查：`other` 15→18、`total` 23→26。
#   **成因（实测，不是猜）**：新增的「行为核对」守卫（`rebuild_full.sh` 的 `P136-4` 段）
#   写了 **3 个** `find .` 站点（全集枚举 / 进指纹集枚举 / 包内件枚举）⇒ 全部归 `other` 类。
#   ★ 旧值 `{"bare": 5, "suffix": 3, "other": 15, "total": 23}` **不删**，留在此行上方供复核。
_D67_CENSUS = {"bare": 5, "suffix": 3, "other": 18, "total": 26}
_c67 = {k: sum(1 for r in _d67_rows if r[3] == k) for k in ("bare", "suffix", "other")}
_c67["total"] = len(_d67_rows)
check(_c67 == _D67_CENSUS,
      f"⑫e 三类普查须与**冻结实测值**逐数相同：实得 {_c67} / 冻结 {_D67_CENSUS}"
      f"——★ bare=`find \"$VAR\"` 起点（本项 ⑫a 判它）· suffix=`\"$VAR/x\"` 或 `\"$VAR\"/x`"
      f"（符号链接是中间分量 ⇒ 安全）· other=`.`/`./x`/字面名/`$(…)`/字符串里的散文。"
      f"树新增或删除 `find` 站点 ⇒ 本项**会红**，那是**预期**，须按实况重新普查并升 revision"
      f"（`P135-67` §4：5+3+15=23）")

# ⑫f Python 侧**另判**：显式断言「枚举真的看到了东西」。
#   ★ 这一条不是形式主义：`ROOT` 里装的是**未解析**的符号链接，Python 跟随故安全 ——
#     但「跟随」这件事本身必须被**每次实测**，不能靠本卡一句结论。
#     `> 0` 是这里唯一有意义的阈值：0 意味着「什么都没看」（卷没挂、路径改名、权限）。
_d67_py_n = sum(1 for _p in pathlib.Path(ROOT).rglob("*") if _p.is_file())
check(_d67_py_n > 0,
      f"⑫f Python 枚举必须真的看到文件（`ROOT` 未解析但 Python **跟随**起点符号链接）："
      f"`Path(ROOT).rglob('*')` 得 **{_d67_py_n}** 件"
      f"——★ 0 意味着「什么都没看」而不是「没有文件」")
# ★★★ ⑫g/⑫h（`P135-70`）：**引擎自测**。这两条测的是 `_d67_solve` 的**性质**，
#   用的是**字面量脚本片段**（不读文件系统）⇒ 与真实树无关、不会随语料漂移，
#   但**能因实现退化而变红** —— 这是它们与「打印一条链」的根本区别。
#   ★ 为何必须自测：`P135-67` 的 ⑫a 在**旧实现**下对两层链返回 False（假红）。
#     假红不会让任何人发现，直到有人真的写出两层链 ⇒ 于是「证明能力」必须被**当场验证**，
#     而不是等它出错时再看。判据条目：把 `_d67_solve` 换回「传递一层」，本条立刻红。
_D67_SELFTEST = {
    "一层": ('A=$(readlink -f "$RAW")\nB="$A/x"\n', "B", True),
    "两层": ('A=$(readlink -f "$RAW")\nB="$A/x"\nC="$B/y"\n', "C", True),
    "三层": ('A=$(readlink -f "$RAW")\nB="$A/x"\nC="$B/y"\nD="$C/z"\n', "D", True),
    "realpath": ('A=$(realpath "$RAW")\nB="$A/q"\n', "B", True),
}
_d67_st_bad = []
for _nm, (_body, _var, _want) in _D67_SELFTEST.items():
    _got, _ch, _ = _d67_solve(_d67_graph(_body, 999), _var)
    if _got != _want:
        _d67_st_bad.append(f"{_nm}(得{_got}/应{_want})")
check(not _d67_st_bad,
      f"⑫g 传递闭包自测：一层/两层/三层/`realpath` 都必须**可证** —— {_d67_st_bad or '全部可证'}"
      f"——★ 旧实现（传递一层）在「两层/三层」上是 **False = 假红**（`P135-70` `T1` 实测）；"
      f"本项把「证明能力」变成**当场可验**的，而不是等有人写出深链才发现")

# ★ ⑫h：环必须**不可证**且**必须终止**。
#   ★ 为何「不可证」是对的：`A="$B/x"; B="$A/y"` 互相要求对方先成立，
#     在「从已解析变量单调生长」的语义下**没有解** ⇒ 判不可证 = 诚实（假绿才是灾难）。
#   ★ 为何还要断言终止：不动点迭代遇到环最容易写成死循环。上界 `len(名字)+1` 是**证明过的**
#     （proved 只增、名字有限），`_d67_solve` 里以 `assert` 形式守着。
_D67_CYCLE = {
    "纯环": ('A="$B/x"\nB="$A/y"\n', "A", False),
    "自引用": ('A="$A/x"\n', "A", False),
    "环接种子": ('R=$(readlink -f "$RAW")\nA="$B/x"\nB="$R/y"\n', "A", True),
}
_d67_cy_bad, _d67_cy_iters = [], []
for _nm, (_body, _var, _want) in _D67_CYCLE.items():
    try:
        _got, _ch, _it = _d67_solve(_d67_graph(_body, 999), _var)
    except AssertionError as _e:                       # 上界被撞破 = 实现错误
        _d67_cy_bad.append(f"{_nm}(撞上界:{_e})")
        continue
    _d67_cy_iters.append(_it)
    if _got != _want:
        _d67_cy_bad.append(f"{_nm}(得{_got}/应{_want})")
check(not _d67_cy_bad,
      f"⑫h 环与自引用必须**不可证**、且迭代必须**在证明过的上界内**终止 —— "
      f"{_d67_cy_bad or '全部符合'}（实测轮数 {_d67_cy_iters}，"
      f"上界 = `len(变量名)+1`，不是魔数）"
      f"——★ 「环接种子」`A⇐B⇐R` **必须可证**：否则收紧过头，把合法深链也判死")

# ★★★ ⑫i：**证明链逐站点可见** + 证明类别冻结。
#   类别：`R` = 由 `readlink -f`/`realpath` 直接解析（**终段必非链接**，结论是硬的）；
#         `D` = 由前导分量传递而来（**启发式**：父目录已解析，但终段是否链接**未被证明**）；
#         `W` = 白名单（静态不可判，靠运行期背书）。
#   ★ 为何要冻结计数：`D` 类越多，这条判据就越依赖启发式。让这个数字**可见且冻结**，
#     将来它变了就会红 —— 而不是悄悄地从「2 个 D」长成「8 个 D」而没人察觉。
#   ★ 为何冻结值不是「恒真断言」：它随**真实树**变（改脚本、加站点）⇒ 能取到另一个值。
_D67_KIND = {"R": 2, "D": 2, "W": 1}
_d67_kind_got, _d67_chain_bad = {}, []
for _f, _ln, _v, _ok, _ch in _d67_detail:
    if _ok == "W":
        _k = "W"
    elif _ok:
        _k = "R" if len(_ch) == 1 else "D"
    else:
        _k = "-"
    _d67_kind_got[_k] = _d67_kind_got.get(_k, 0) + 1
    # 链的**方向**必须能从站点走到种子：首项是站点变量、末项必须有行号
    if _k in ("R", "D") and (_ch[0][0] != _v or any(c[0] == "" for c in _ch)):
        _d67_chain_bad.append(f"{_f}:{_ln}(${_v})")
_d67_chains_txt = "; ".join(
    f"{_f}:{_ln}({_v}) " + "⇐".join(f"${c}@{l}" for c, l, _r in _ch)
    for _f, _ln, _v, _ok, _ch in _d67_detail if _ch)
check(_d67_kind_got == _D67_KIND and not _d67_chain_bad,
      f"⑫i 证明链逐站点可见、且证明类别冻结：实得 {_d67_kind_got} / 冻结 {_D67_KIND}"
      f"（链异常 {_d67_chain_bad or '无'}）"
      f"\n       链：{_d67_chains_txt or '（无）'}"
      f"\n       ——★ `R`=直接解析（硬结论）· `D`=前导分量传递（**启发式**：终段是否链接未被证明）"
      f"· `W`=白名单。`D` 计数上涨即「判据更依赖启发式」⇒ 本项会红，那是**预期**")

# ★★★ ⑫j（`P135-72`）：**诊断自测** —— 三种假红各自的理由必须**可见、正确、且互不混淆**。
#   ★ 为何要自测：诊断是一条**新造的**输出路径，它自身可以是假的 ——
#     写成「一律返回『不可证』」也能让 `⑫a` 报红时看起来很有道理。
#     ⇒ 必须有**字面量片段**进、**理由关键词**出的断言，而且**阳性对照**（可证）必须返回空串。
#   ★ 用的是**同一棵树无关**的合成片段 ⇒ 不随语料漂移，但**会因实现退化而红**。
#   ★★★ 为何四种而不是三种：`P135-70` §8 的第三条边界（跨文件/赋值在站点之后）
#     有两种在诊断上**完全不同的**成因（有赋值但晚了 vs 根本没赋值），
#     合并成一条会让下一个人查错方向。
#   ★★★ 为何还必须有 `kw == ""` 的**阳性**用例：单侧测试（只测「必须报错」）
#     挡不住一个「一律报不可证」的假诊断；同理，只测「必须接受」也挡不住阈值放宽。
#     ⇒ 两侧都测：该报的必须报且带对的关键词，该静的必须**一个字也不说**。
_D67_DIAG = {
    "①中段分量": ('UP=$(readlink -f "$RAW")\nV=x$UP/y\n', "V", 999, "中段"),
    "★阳性realpath-m-单": ('V=$(realpath -m "$RAW")\n', "V", 999, ""),
    "②readlink-e": ('V=$(readlink -e "$RAW")\n', "V", 999, "不在"),
    "②cd-pwd": ('V=$(cd "$ROOT" && pwd -P)\n', "V", 999, "不在"),
    "★②realpath-s不展开": ('V=$(realpath -s "$RAW")\n', "V", 999, "不展开"),
    "★②--no-symlinks": ('V=$(realpath --no-symlinks "$RAW")\n', "V", 999, "不展开"),
    "③赋值在站点之后": ('find "$V"\nV=$(readlink -f "$RAW")\n', "V", 1, "站点之后"),
    "③跨文件无赋值": ('', "W", 999, "无赋值"),
    "④纯环": ('A="$B/x"\nB="$A/y"\n', "A", 999, "环"),
    "④自引用": ('A="$A/x"\n', "A", 999, "自引用"),
    # ── 阳性对照：**必须闭嘴**（`kw == ""`）──
    "★阳性一层": ('A=$(readlink -f "$RAW")\nB="$A/x"\n', "B", 999, ""),
    "★阳性realpath-m": ('A=$(realpath -m "$RAW")\nB="$A/x"\n', "B", 999, ""),
    "★阳性多赋值": ('A="foo"\nB=$(readlink -f "$RAW")\nV="$A/x"\nV="$B/y"\n', "V", 999, ""),
}
_d67_dg_bad, _d67_dg_seen, _d67_dg_pos = [], [], 0
for _nm, (_body, _var, _upto, _kw) in _D67_DIAG.items():
    _r = _d67_why_text(_body, _var, _upto)
    if _kw == "":                              # 阳性：必须**没有**抱怨
        _d67_dg_pos += 1
        if _r:
            _d67_dg_bad.append(f"{_nm}(应闭嘴却抱怨:{_r[:60]})")
        continue
    _d67_dg_seen.append(_r)
    if not _r:
        _d67_dg_bad.append(f"{_nm}(得空串/应含「{_kw}」)")
    elif _kw not in _r:
        _d67_dg_bad.append(f"{_nm}(理由里无「{_kw}」：{_r[:60]})")
# ★ 互不混淆：每条理由必须两两不同（合并成因会让下一个人查错方向）
if len(set(_d67_dg_seen)) != len(_d67_dg_seen):
    _d67_dg_bad.append("多种成因的理由有重复（诊断不可区分）")
check(not _d67_dg_bad,
      f"⑫j 诊断必须可见、正确、互不混淆：{_d67_dg_bad or f'{len(_d67_dg_seen)} 类成因全部可区分'}"
      f" · 阳性对照 **{_d67_dg_pos}** 例可证 ⇒ 全部闭嘴"
      f"——★ 两侧都测：只测「必须报错」挡不住「一律报不可证」的假诊断；"
      f"只测「必须接受」挡不住阈值放宽。本项含 `realpath -s`/`--no-symlinks`"
      f"（它们的意思是 **不展开符号链接**，必须被拒——否则是**假绿**）")

# ★★★ ⑫k（`P135-72`）：**诊断与判决必须一致** —— 两条**独立**路径互相对账。
#   `_d67_solve` 走「文本 → 赋值图 → 不动点」；`_d67_why_text` 走「直接递归文本」。
#   两者在同一站点上必须得出**同一个可证性**：可证 ⇔ 没有抱怨。
#   ★ 为何这一条不是空话：若诊断写成「只看最后一次赋值」，
#     它对 `V=$A/x`(行5)+`V=$B/y`(行9) 这类**多赋值**站点会报错原因而站点其实可证 ——
#     本项就是那个错误的探测器（诊断**不许**成为第二份意见）。
#   ★ 边界（诚实）：两条路径共享同一份**赋值正则**与**种子规则**，所以本项证明的是
#     「**遍历/组合**一致」，**不是**「判据本身正确」。判据正确性由 `⑫a` + `⑫g`/`⑫h` 承担。
_d67_kk_bad = []
for _f, _ln, _v, _ok, _ch in _d67_detail:
    _prov = bool(_ok is True)                     # W 与失败都算「判不出来」
    _why = _d67_why_all[f"{_f}:{_ln}(${_v})"]
    if _prov and _why:
        _d67_kk_bad.append(f"{_f}:{_ln}(${_v}) 已证却给了理由「{_why[:48]}」")
    elif not _prov and not _why:
        _d67_kk_bad.append(f"{_f}:{_ln}(${_v}) 判不出来却**没有理由**（诊断空白）")
check(not _d67_kk_bad,
      f"⑫k 诊断与判决必须逐站点一致（可证 ⇔ 无理由）：{_d67_kk_bad or '全部一致'}"
      f" · 已核对 **{len(_d67_detail)}** 个裸站点"
      f"——★ 两条路径独立（不动点 vs 直接递归文本）：诊断**不许**成为第二份意见")

# ══════════════════════════════════════════════════════════════════════════════
# ⑬ 破坏性操作的目标路径（`P135-73`）
# ══════════════════════════════════════════════════════════════════════════════
# ★★★ 为何要**另开一节**而不是扩充 `⑫`：`⑫a` 的射程被「`find` 起点」这个**形状**
#   界定 —— 它回答「**遍历**的起点是否已解析」。而删除/移动共享**同一个前提**
#   （先用路径，先保证它是你以为的那个对象），却没有任何检查。
# ★★★ 但**前提共享不等于危险共享** —— 这是写本卡前逐条核过、并**推翻了自己第一版设计**
#   的一件事（第一版做了「污点传递闭包」，会把真实形态 `dst="$R/out"` 判红，**那是假的**）：
#     · `find "$V"`：`find` **不跟随**起点符号链接 ⇒ 未展开的起点**静默 0 件** ⇒ 假红/假绿都危险。
#     · `rm -rf "$V"`：最终分量是链接时，删掉的是**链接本身**（少删，不误删）；
#       中间分量的链接**内核会跟随** ⇒ `rm -rf "$R/out"` 与 `rm -rf "<真路径>/out"` **同一结果**。
#   ⇒ 结论：未展开的解析对删除**只在一种位置**上危险 —— **整个操作数就是那个变量**
#     （最终分量）。派生形态（`$R/out`）**不是**本守卫的事，**故意不报**（见 ⑬d 阳性对照）。
#     把「共享前提」误读成「共享危险」会造出一条**天天假红**的守卫 —— 那种守卫活不过两周。
_D13_SEQ = ("rm", "mv")                        # 源不再存在 ⇒ 失败即**数据丢失**
_D13_QB = ("rm", "mv", "cp", "rsync")          # 引号面更宽：被打散会**写到**意外路径
# ★ 为何 `cp` 不进 ⑬a 的射程：全树 53 个破坏性站点里有 **30+** 是 `cp -f "$ROOT/…" "$PKG/…"`
#   （打包本身）。把它们纳入「解析检查」= 每次加一条拷贝就红一次 ⇒ 守卫会被**关掉**而不是维护。
#   `cp` 不使源消失，`-f` 覆盖的是**已知的**目标文件 ⇒ 它属于「引号」这一面，不属于「删除」这一面。
_D13_SPLIT = re.compile(r";|&&|\|\|")
_D13_KW = re.compile(r"(?:^|[;&|(']|\btrap\s)\s*(rm|mv|cp|rsync)\b(.*)$")


def _d13_lines(raw):
    """剔注释；若本行是 `trap '…'`，**只**返回引号内的动作体（那才是被执行的代码）。

    ★ 为何要单独处理 `trap`：`trap 'rm -rf "${TD:-}"' EXIT` 里的 `rm` 会被执行，
      但它前面是 `trap '` ⇒ 按普通命令位找会**漏掉这个站点**（普查盲区）。
    ★ 为何只取动作体、不连整行一起扫：整行里 `'` 让引号状态错位，
      `"${TD:-}"` 会被误判成「未加引号」⇒ **假红**。取动作体后引号状态是干净的。
    """
    s = _d67_strip_comment(raw)
    if re.search(r"\btrap\b", s):
        q = re.findall(r"'([^']*)'", s)
        if q:
            return q
    return [s]


def _d13_destr(raw):
    """本行**命令位**上的破坏性命令 [(命令名, 参数串)]。

    ★ 为何要「命令位」而不是「出现过 `rm`」：`say "…在 rm -rf 暂存区之前"` 是一句**散文**
      （`rebuild_full.sh:172` 真实存在），把它当站点会让普查虚高。
      `P135-67` 的「21 vs 23」正是这类错的旧案。
    """
    out = []
    for s in _d13_lines(raw):
        for seg in _D13_SPLIT.split(s):
            m = _D13_KW.search(seg)
            if m:
                out.append((m.group(1), m.group(2)))
    return out


def _d13_unquoted(text):
    """在**双引号外**出现的变量名（`$V` 未被 `"…"` 包住 ⇒ 会多词展开）。

    ★★ 为何这对破坏性命令比对普通命令严重一个量级：`rm -rf $V` 里若 `V` 含空格，
      得到的是**多个操作数** ⇒ **多删**。方向与安全相反：不是「少做」而是「多做」。
    """
    out, i, in_d, in_s = [], 0, False, False
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "'" and not in_d:
            in_s = not in_s
            i += 1
            continue
        if c == '"' and not in_s:
            in_d = not in_d
            i += 1
            continue
        if c == "$" and not in_d:
            m = _D67_ANYVAR.match(text, i)
            if m:
                out.append(m.group(1))
        i += 1
    return out


def _d13_resolvers(text):
    """{变量: [(行号, 形态, 是否**真的**展开符号链接)]} —— 本文件的解析赋值。"""
    out = {}
    for i, raw in enumerate(text.splitlines(), 1):
        s = _d67_strip_comment(raw)
        m = _D67_ASSIGN.search(s)
        if not m:
            continue
        var = m.group(1)
        rhs = _d67_unquote(m.group(2).strip())
        mm = re.match(r"^\$\(\s*(readlink|realpath|pwd)\b([^)]*)", rhs)
        if not mm:
            continue
        cmd, args = mm.group(1), mm.group(2)
        if cmd in ("readlink", "realpath"):
            ok = _d67_direct(rhs)                 # 复用 ⑫ 的**命令形态**判定，不另写正则
        else:
            ok = bool(re.search(r"(?:^|\s)-[A-Za-z]*P", args))    # 只有 `pwd -P` 解析物理路径
        out.setdefault(var, []).append((i, (cmd + args).strip(), ok))
    return out


# ★ 操作数**整段**就是一个变量引用（含 `"$V"` / `"${V}"` / `"${V:-…}"`）。
#   ★★ 为何必须「整段」，不能「出现过」：`"$R/out"` 里 `$R` 未展开**无害**（内核跟随中间
#     分量）—— 把它算进来就是**假红**，而假红守卫会被关掉（见本节的「前提共享≠危险共享」）。
_D13_WHOLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z_0-9]*)(?::-[^}]*)?\}?")


def _d13_whole_operands(args):
    """参数串里**整段等于一个变量引用**的操作数变量名。"""
    out = []
    for tok in args.split():
        if tok.startswith("-"):
            continue
        t = tok.strip("\"'")
        m = _D13_WHOLE.fullmatch(t)
        if m:
            out.append(m.group(1))
    return out


def _d13_scan_text(text):
    """**唯一**的破坏性站点判定器。真实树与自测共用 ⇒ 自测测的就是真跑的那段代码。

    返回 `(sites, viol_a, viol_b)`：
      sites  = [(行, 命令, 参数串)]   —— 普查口径 = 行 × 命令名 去重
      viol_a = 操作数**整段**是一个由**不展开**的解析赋值的变量（`rm -rf "$V"`）
      viol_b = 参数串里出现**未加引号**的变量
    """
    resolvers = _d13_resolvers(text)
    bad_res = {v for v, lst in resolvers.items() if any(not ok for (_l, _f, ok) in lst)}
    sites, viol_a, viol_b, seen = [], [], [], set()
    for i, raw in enumerate(text.splitlines(), 1):
        for cm, args in _d13_destr(raw):
            if (i, cm) not in seen:
                seen.add((i, cm))
                sites.append((i, cm, args))
            seq = cm in _D13_SEQ or (cm == "rsync" and re.search(r"--delete\b", args))
            if seq:
                hit = [v for v in _d13_whole_operands(args) if v in bad_res]
                if hit:
                    viol_a.append((i, cm, hit, [resolvers[v] for v in hit]))
            uq = _d13_unquoted(args)
            if uq:
                viol_b.append((i, cm, uq))
    return sites, viol_a, viol_b


# ★ 未加引号处的**书面豁免**（每项必须给理由；陈旧 ⇒ ⑬b 红，同 `⑫d` 的纪律）。
#   ★★ 为何按 (文件, 行) 而不是按变量名：行号会漂 ⇒ 漂了就红 ⇒ 逼人重看那一处。
#     按变量名豁免的话，「同一个变量在**别的**地方也漏了引号」会被静默放过。
_D13_UQ_WL = {
    ("_p135_44_test.sh", 12): "测试夹具：`cp -f $T $BK/…` 的引用全取自同文件 :8 的**字面量**"
                              "（`T=evidence/table.md` / `BK=/mnt/sgmn/p135_44_backup`）⇒ "
                              "构造上不含空格；夹具刻意保持单行以与 `P135-44` 卡片原文逐字对照"
                              "（加引号会让该对照失效）",
    ("_p135_44_test.sh", 35): "同上（`:8` 同一组字面量）。★ 其中 `rm -rf $PROBE` 是**删除**，"
                              "`PROBE=revolve/DIR-999` 无空格 ⇒ 今日无害；但若将来把 `PROBE` "
                              "参数化，**必须**同时加引号 —— 届时行号会漂 ⇒ ⑬b 红会把人叫回来",
}

# ★ ★ 冻结实测值。`resolve_assign` 与 `callsite` **必须分开报**（差 3）：
#   `find "$(readlink -f "$1")"` / 一个 `die` 消息 / 一个 `say` 消息里的 `readlink`
#   **不落在赋值里**（内联）⇒ 只报一个数会让人以为「13 个变量被解析」。
_D13_CENSUS = {"resolve_assign": 10, "callsite": 13, "res_nonexpand": 0,
               # ★ Cycle 357（决定三百四十八）重新普查：旧值 `destr_seq: 24, destr_all: 53`（留档）。
               #   成因：新增的「行为核对」守卫末端的 `rm -f` 清场（算 **1** 个站点，不是逐文件计数）
               #   ⇒ 两项各 +1。★ 这是「树变了就红」的**预期**行为，不是闸门失效。
               # ★★ Cycle 418（`DEF-418-02`）再次重新普查：旧值 `destr_all: 54`（留档，未删改）。
               #   成因：**只**新增了 `rebuild_full.sh` 里的一行
               #   `cp -f "$ROOT/TERMINATION-SETTLEMENT.md" "$PKG/03_LEDGERS/…"`
               #   （把终止结算显式拷进包 —— 根级 `*.md` 不在 ② 的内容根，不显式拷 = 唯一的终止
               #   交付物不进包 = 用户带不走，与 `DEF-91-34` 同一病灶）。
               #   ⇒ `destr_all`（口径=**含 `cp`** 的全部站点数）**54 → 55**；
               #   ★ `destr_seq`（`rm`/`mv`/`rsync --delete`）**25 一位未动**，`cp` **不**破坏源文件
               #   ⇒ ⑬a/⑬b 的射程（只管 `rm`/`mv`/`rsync --delete`）**完全不受影响**；
               #   ★ `by_file` 四项**逐位未动**（`rebuild_full.sh` 仍是 **3** —— 该计数是破坏性站点数，
               #   不是 `cp` 数）⇒ 本次位移**只**体现在那个**含 `cp` 的总量**上，**可精确归因**。
               #   ★ 未放宽任何判据：数字是**实况重普查**的结果，不是「让闸门变绿」的追认。
               "destr_seq": 25, "destr_all": 55,
               "by_file": {"blind_copy.sh": 5, "rebuild_full.sh": 3,
                           "reconcile_workspace.sh": 1, "restore_out.sh": 1}}

_d13_callsite = 0
for _f0 in sorted(_D67_DIR.glob("*.sh")):
    try:
        _t0 = _f0.read_text(encoding="utf-8", errors="replace")
    except OSError:
        continue
    for _raw0 in _t0.splitlines():
        _s0 = _d67_strip_comment(_raw0)
        _d13_callsite += len(re.findall(r"\b(?:readlink|realpath)\b", _s0))
        _d13_callsite += len(re.findall(r"\bpwd\s+-[A-Za-z]*P", _s0))

_d13_sites_all, _d13_va_all, _d13_vb_all = [], [], []
_d13_res_all, _d13_nonexp = {}, 0
for _f in sorted(_D67_DIR.glob("*.sh")):
    try:
        _t = _f.read_text(encoding="utf-8", errors="replace")
    except OSError:
        continue
    _rr = _d13_resolvers(_t)
    if _rr:
        _d13_res_all[_f.name] = sum(len(v) for v in _rr.values())
    _d13_nonexp += sum(1 for v in _rr.values() for x in v if not x[2])
    _s, _va, _vb = _d13_scan_text(_t)
    _d13_sites_all += [(_f.name,) + x for x in _s]
    _d13_va_all += [(_f.name,) + x for x in _va]
    _d13_vb_all += [(_f.name,) + x for x in _vb]

section("⑬", "破坏性操作的目标路径（P135-73）")

# ⑬a 删除/移动的操作数若**整段**是一个「不展开」解析出来的变量 ⇒ 危险
check(not _d13_va_all,
      f"⑬a 删除/移动的操作数**整段**是一个由**不展开**的解析赋值的变量："
      f"{_d13_va_all or '违规 无'}"
      f"——★ 射程 = {_D13_SEQ} + `rsync --delete` 的目标（**不含** `cp`：它不使源消失，"
      f"且 53 个站点里 30+ 是打包时的常规拷贝，纳入会让守卫被关掉而不是维护）"
      f"· 「不展开」由**命令形态**判定（`realpath -s`/`--strip`/`--no-symlinks`/`readlink` 无 "
      f"`-f`/`pwd` 无 `-P`），复用 `⑫` 的 `_d67_direct` 而**不**另写正则"
      f"· ★★ 派生形态（`rm -rf \"$R/out\"`）**故意不报**：中间分量的链接内核会跟随，"
      f"与展开后**同一结果** —— 见 `P135-73` §4「前提共享 ≠ 危险共享」")

# ⑬b 未加引号处必须逐处有理由（白名单非陈旧、非缺失）
_d13_vb_keys = {(f, ln) for f, ln, _c, _u in _d13_vb_all}
_d13_wl_missing = sorted(_d13_vb_keys - set(_D13_UQ_WL))
_d13_wl_stale = sorted(set(_D13_UQ_WL) - _d13_vb_keys)
check(not _d13_wl_missing and not _d13_wl_stale,
      f"⑬b 破坏性命令里**未加引号**的变量须逐处有书面理由：无理由 {_d13_wl_missing or '无'}"
      f" · 陈旧豁免 {_d13_wl_stale or '无'}"
      f" · 实得未加引号站点 **{len(_d13_vb_keys)}** 处 / 豁免 **{len(_D13_UQ_WL)}** 处"
      f"——★ 为何 `rm -rf $V` 比普通命令严重一个量级：含空格时得到**多个操作数** ⇒ **多删**，"
      f"方向与安全相反；陈旧即红 ⇒ 行号漂了就必须重看那一处")

# ⑬c 普查冻结（树变了就红 —— 那是**预期**，须重新普查并升 revision）
_d13_census = {"resolve_assign": sum(_d13_res_all.values()),
               "callsite": _d13_callsite,
               "res_nonexpand": _d13_nonexp,
               "destr_seq": sum(1 for _f, _l, _c, _a in _d13_sites_all
                                if _c in _D13_SEQ or (_c == "rsync" and re.search(r"--delete\b", _a))),
               "destr_all": len(_d13_sites_all),
               "by_file": _d13_res_all}
check(_d13_census == _D13_CENSUS,
      f"⑬c 解析调用点与破坏性站点须与**冻结实测值**逐数相同：实得 {_d13_census}"
      f" / 冻结 {_D13_CENSUS}"
      f"——★ `resolve_assign`=落在**赋值**里的解析点（逐文件见 `by_file`）· `callsite`=**全部**"
      f"出现点（含内联 3 处，故比前者大 3 —— 两个数分开报才不会让人以为"
      f"「13 个变量被解析」）· `res_nonexpand`=其中**不**展开链接者（⑬a 的种子数）· "
      f"`destr_seq`=`rm`/`mv`/`rsync --delete` 站点数 · `destr_all`=含 `cp` 的全部站点数"
      f"（口径=行 × 命令名）。树一变本项**会红**，须按实况重新普查并升 revision")

# ★★★ ⑬d：**两侧**自测 —— 用**字面量片段**，不读文件系统 ⇒ 不随语料漂移，
#   但**会因实现退化而红**（与 `⑫g`/`⑫h`/`⑫j` 同一族）。
#   ★ 为何必须两侧：只测「该红的红」挡不住 `realpath -s` 被重新放行（**假绿**）；
#     只测「该绿的绿」挡不住守卫把一切 `rm` 都判红（**假红** = 守卫会被关掉）。
#   ★★ 为何必须有「派生形态不报」这个**阳性**用例：它正是本卡**推翻自己第一版设计**的地方
#     —— 第一版做污点传递闭包，会把 `rm -rf "$R/out"` 判红，而那是**无害**的
#     （中间分量的链接内核会跟随）。这条用例是那次的**墓志铭**：谁把闭包加回来，它立刻红。
_D13_SELFTEST = {
    "非展开+整操作数":     ('V=$(realpath -s "$RAW")\nrm -rf "$V"\n', "a", 1),
    "★阳性展开+整操作数":  ('V=$(readlink -f "$RAW")\nrm -rf "$V"\n', "a", 0),
    "★阳性派生复合操作数": ('R=$(realpath -s "$RAW")\nrm -rf "$R/out"\n', "a", 0),
    "★阳性派生间接":       ('R=$(realpath -s "$RAW")\nD="$R/out"\nrm -rf "$D"\n', "a", 0),
    "★阳性find归⑫不归⑬": ('V=$(realpath -s "$RAW")\nfind "$V" -type f\n', "a", 0),
    "mv 也在射程内":       ('V=$(realpath --strip "$RAW")\nmv "$V" /tmp/\n', "a", 1),
    "未加引号+删除":       ('V=/x\nrm -rf $V\n', "b", 1),
    "★阳性已加引号":       ('V=/x\nrm -rf "$V"\n', "b", 0),
    "trap 体内站点":       ("trap 'rm -rf $TD' EXIT\n", "b", 1),
    "★阳性trap已加引号":   ('trap \'rm -rf "$TD"\' EXIT\n', "b", 0),
    "★阳性散文里的rm":     ('say "fail-fast 在 rm -rf 暂存区之前"\n', "b", 0),
    "cp 在引号面但不在删除面": ('cp -f $A $B\n', "b", 1),
}
_d13_st_bad, _d13_st_pos = [], 0
for _nm, (_body, _kind, _want) in _D13_SELFTEST.items():
    _s, _va, _vb = _d13_scan_text(_body)
    _got = len(_va) if _kind == "a" else len(_vb)
    if _want == 0:
        _d13_st_pos += 1
    if _got != _want:
        _d13_st_bad.append(f"{_nm}(得{_got}/应{_want})")
check(not _d13_st_bad,
      f"⑬d 破坏性目标守卫自测（两侧）：{_d13_st_bad or '全部符合'}"
      f" · 阳性对照 **{_d13_st_pos}** 例必须**不**报"
      f"——★ 含 `realpath -s`+`rm`（必须红，否则是**假绿**）· `trap` 体内站点（普查盲区）"
      f"· 散文里的 `rm`（必须不报，否则普查虚高）· ★ 派生形态 `rm -rf \"$R/out\"`（复合操作数）与 `D=\"$R/out\"; rm -rf \"$D\"`（间接）必须**都****不**报"
      f"（内核跟随中间分量的链接）——把污点闭包加回来，本例立刻红")

section("⑭", "源码段 md5 钉子真计算（P138-1 · DEF-400-01）")
# ★ 为什么要有这一项：`Cycle 400` 查出 `rand_test_p` 被五处台账钉在 `md5 01bda5a8b047`，
#   而该值对**任何序列化、任何 git 修订都不命中** ⇒ 钉子**从未被真正算过**（`DEF-400-01`）。
#   与 `DEF-390-01`（守卫由构造成立）/`DEF-393-01`（恒假守卫）**同族**：
#   **「看起来验过了」≠「验过了」**。
# ⇒ 本项**每次真算一遍**；并把夹具自身的 `--selftest` 也纳入闸门 ——
#   否则夹具退化（比如把比较写成恒真）时，本项会**静默变绿**，等于又造一个假钉子。
# ★ 三态：rc=0 相符 / 1 不符 / 2 不可判定（文件或函数找不到）。
#   这里把 1 与 2 **都判为未通过**：清单里的文件都在 git 内，"找不到"本身即异常。
_pin_script = str(ROOT / ".ops" / "scripts" / "check_md5_pins.py")


def _run_pin(flag=None):
    cmd = [sys.executable, _pin_script] + ([flag] if flag else [])
    try:
        _r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return _r.returncode, ((_r.stdout or "") + (_r.stderr or "")).strip()
    except Exception as _e:  # 夹具缺失/不可执行也算未通过，不得静默跳过
        return -1, f"{type(_e).__name__}: {_e}"


_pin_rc, _pin_out = _run_pin()
check(_pin_rc == 0,
      "⑭a 源码段 md5 钉子逐个**真算**相符"
      + ("" if _pin_rc == 0 else
         f"：rc={_pin_rc} · {(_pin_out.splitlines() or ['(无输出)'])[-1][:150]}"))
_pin_self_rc, _pin_self_out = _run_pin("--selftest")
check(_pin_self_rc == 0,
      "⑭b 夹具自检通过（★ 含负控：翻转一位必报 · 长度钉错必报 · 假钉子命中 **0** 种序列化）"
      + ("" if _pin_self_rc == 0 else
         f"：rc={_pin_self_rc} · {(_pin_self_out.splitlines() or ['(无输出)'])[-1][:150]}"))

_CHECK_BUDGET = {"①": 2, "②": 1, "③": 1, "④": 7, "⑤": 6,
                 "⑥": 3, "⑦": 2, "⑧": 11, "⑨": 5, "⑩": 3, "⑫": 11, "⑬": 4,
                 "⑭": 2}
# ★★ 先**快照**：⑪ 自己的断言也会经 check() 计数 ⇒ 若不快照，⑪ 会把自己算进 ⑩ 的桶
#   并把总数抬高（实测：总数从 41 变 43、⑩ 从 3 变 4）。快照后 ⑪ 只断言**它之前**的实况。
_ran_snapshot = dict(ran)
_total_snapshot = sum(_ran_snapshot.values())
# ★★ 站点数也**必须快照**（同 ⑪c 的理由）：`_sites` 是全局集，⑪ 自己的 a/b/c 会先加进去
#   ⇒ 不快照就得到 35+3=38，把 ⑪ 自己的三条混进 ①–⑩ 的账里（实测踩中）。
_n_site_snapshot = len(_sites)

section("⑪", "自盘存（审计有没有跑全；P135-17）")
_miss_item = [k for k in _CHECK_BUDGET if k not in _ran_snapshot]
check(not _miss_item, f"⑪a 十三项必须**全部**执行到：未执行 {_miss_item or '无'}（实际跑了 {sorted(_ran_snapshot)}）")
_diff_budget = {k: (_ran_snapshot.get(k, 0), _CHECK_BUDGET[k]) for k in _CHECK_BUDGET
                if _ran_snapshot.get(k, 0) != _CHECK_BUDGET[k]}
check(not _diff_budget,
      f"⑪b 每项执行的检查数须与冻结预算一致（实跑, 预算）：{_diff_budget or '一致'}"
      f" · 合计 {_total_snapshot} / 预算 {sum(_CHECK_BUDGET.values())}")
_total = _total_snapshot
_budget_sum = sum(_CHECK_BUDGET.values())
check(_total == _budget_sum,
      f"⑪c 已执行检查**调用**总数 = {_total}（冻结预算 {_budget_sum}）"
      + ("" if _total == _budget_sum else
         ("——★ 少于预算 ⇒ 有检查**被跳过**（文件缺失/守卫条件变化/重构删漏）"
          if _total < _budget_sum else
          "——★ 多于预算 ⇒ **不是**跳过；这是**循环多转了一圈**（语料变大）"
          "，本项因而是**调用计数**、会随语料漂移")))
# ★★★ ⑪d（P135-18 新增）：**站点数**——同一事实的第二个独立来源。
#   ⑪c 数调用 ⇒ 随语料漂移；⑪d 数**调用者行号** ⇒ 与循环次数无关。
#   两者**必须分开报**：⑪c 变动未必是覆盖丢失，⑪d 变动必然是「某个 check 不再执行」。
_SITE_BUDGET = 52
_n_site = _n_site_snapshot
check(_n_site == _SITE_BUDGET,
      f"⑪d 已执行 check 的**站点**数 = {_n_site}（冻结 {_SITE_BUDGET}）"
      f"——★ 这一项与循环次数无关：少一个就是**某个 check 真的不再执行**"
      f"（⑪c 因语料变大而升高时，本项**不动** ⇒ 两项合起来才能区分「跳过」与「多转」）")

print("\n" + "=" * 88)
print(("★ 全部通过" if not fails else f"★ {len(fails)} 项未通过"))
for m in fails:
    print("   - " + m)
sys.exit(0 if not fails else 1)
