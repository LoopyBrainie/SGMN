#!/usr/bin/env python3
"""check_cards.py —— 按 `CARD-CHECKLIST.md` 的 `①自动化` 条目核对方向卡（P132-1）。

★ 本脚本**只读**：不写任何卡片、不改任何冻结行、不运行任何实验代码。
★ 它**不**替代卡片自己的 Stage A 守卫；它只回答「这张卡在形式上是否满足了
   开卡清单里那些 `①自动化` 纪律」。（`P134-1` 起为 **13** 条：`K16` 已降为 `②留痕`，
   原因见 `INTERP[16]` —— 它必须真跑 `precheck` 子进程，而禁用词表只能由卡片自冻结。）

用法：
    python3 check_cards.py --dirs 126 127 128 129 130     # 校准集
    python3 check_cards.py --all                          # 全部 DIR
    python3 check_cards.py --selftest                     # 可证伪自测（造合成样本）
退出码：0 = 无 FAIL；1 = 有 FAIL；2 = 覆盖率不符（清单声明的 ①自动化 条目 ≠ 已实现）

------------------------------------------------------------------------------
设计约束（每一条都对应一次真实事故，见 decisions/ 决定二百三十五）
------------------------------------------------------------------------------
1. **`N/A` 必须有明确条件，不得把不适用记成 PASS**（`P132-1` 原文）。
   本脚本的 `N/A` 一律携带 `reason`，说明"为什么这条纪律对这张卡不适用"。
2. **每条结果都携带 `interp`，且在 `--dirs`/`--all` 末段「判读」小节逐条印出**
   （`P135-89` 前它满载、零个读取点 ⇒ 对可见输出零影响）。原文**宽**于可机械判定
   范围时按**窄**侧实现、差异写进 `interp`，`[窄化]` 须人复核。★ 这只防「**忘了写**」，
   不防「**写了却没实现**」：`audit` ⑧ 只比对 `INTERP` ↔ 清单 `判读`（**两份文档**）。
3. **不硬编码条目数**（`DEF-128-03`）：`①自动化` 的集合**从清单现读**，
   与本脚本的 `REGISTRY` 比对；不一致即 `exit 2`，不静默漏判。
4. **不猜语义**：需要读产物语义才能判的（如 `②留痕` 10 条）**不在**本脚本内，
   本脚本只做 `①自动化`。
"""
import argparse
import ast
import collections
import json
import io
import pathlib
import re
import sys
import tokenize
import warnings
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__import__("os").environ.get("SGMN_ROOT", HERE.parent.parent))
CHECKLIST = ROOT / "CARD-CHECKLIST.md"
REVOLVE = ROOT / "revolve"
EVIDENCE = ROOT / "evidence" / "table.md"
CJK = re.compile(r"[\u4e00-\u9fff]")
FLOAT = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w])")

PASS, FAIL, NA = "PASS", "FAIL", "N/A"


class R:
    """一条 (卡片 × 纪律) 的结果。"""

    def __init__(self, status, detail="", interp="", reason=""):
        self.status = status
        self.detail = detail
        self.interp = interp
        self.reason = reason

    def __repr__(self):
        return f"R({self.status},{self.detail[:40]!r})"


class Ctx:
    """一张卡 + 它的目录。所有谓词只读这个对象。"""

    def __init__(self, num):
        self.num = num
        self.cdir = REVOLVE / f"DIR-{num}"
        self.ddir = ROOT / f"dir{num}"
        # ★ P134-1 修：原先 key 用 `_v(\d+)\.md$` 且假定必有匹配 ⇒ `--all` 在
        #   `DIR-42/DIRECTION_rev42_v10_rev1.0_archived.md` 与 `DIR-91/DIRECTION_rev91_v28_r23.md`
        #   这类**非 `_vN.md` 结尾**的卡上 `AttributeError: 'NoneType' object has no attribute 'group'`。
        #   口径：① 版本号 `_v(\d+)` 允许出现在名字**任意位置**，取不到记 -1；
        #        ② **排除** 名字含 `archived` 的归档件（否则 `_v10` 与 `_v10_..._archived`
        #           同为版本 10，按名排序会让**归档件胜出**）；
        #        ③ 仍取最高版本，并列时按名字定序（确定性）。
        cands = sorted(
            (p for p in self.cdir.glob(f"DIRECTION_rev{num}_v*.md")
             if "archived" not in p.name),
            key=lambda p: ((int(m.group(1)) if (m := re.search(r"_v(\d+)", p.name)) else -1),
                           p.name),
        )
        self.card = cands[-1] if cands else None
        self.text = self.card.read_text(encoding="utf-8") if self.card else ""
        self.verdict = self.cdir / "VERDICT.md"
        self.py = sorted(self.ddir.glob("*.py")) if self.ddir.is_dir() else []
        self._secs = None

    # --- 派生视图 ---------------------------------------------------------
    def sections(self):
        """[(heading, body)]，按 `##`/`###` 切。"""
        if self._secs is None:
            out, head, buf = [], "", []
            for ln in self.text.splitlines():
                m = re.match(r"^(#{2,3})\s+(.*)$", ln)
                if m:
                    if head or buf:
                        out.append((head, "\n".join(buf)))
                    head, buf = m.group(2), []
                else:
                    buf.append(ln)
            out.append((head, "\n".join(buf)))
            self._secs = out
        return self._secs

    def sec_text(self, pat):
        """所有标题命中 `pat` 的小节正文拼接。"""
        return "\n".join(b for h, b in self.sections() if re.search(pat, h))

    def all_py_text(self):
        return {p.name: p.read_text(encoding="utf-8", errors="replace") for p in self.py}


# ---------------------------------------------------------------------------
# 谓词。每个返回 R；`NA` 必须给出 reason。
# ---------------------------------------------------------------------------

# ★★ P133-1（Cycle 246）：被**窄化**的 5 条纪律的判读文本，**唯一来源**。
#   动机：`check_cards.py` 让谓词可执行，对 5 条各自做了窄化，但窄化原本只写在
#   各函数体内部的局部变量里 ⇒ `CARD-CHECKLIST.md` 无从核对，两边必然漂移。
#   现改为：文本在此定义，函数引用 `INTERP[k]`，审计 ⑧ 断言清单里的 `判读`
#   行与本字典**逐字相同**（字符串同一性，不做语义判断）。
#   ★ 只有以 `[窄化]` 开头的条目才需要在清单里写 `判读` 行。
# ★★ P133-1（Cycle 246）+ P134-1（Cycle 247）：需要**显式判读**的条目，**唯一来源**。
#   `[窄化]` = 该条 `原文` 比可机械判定的范围宽，本脚本按窄的一侧实现；
#   `[降级]` = 该条**不再由本脚本判定**（`P134-1` 把 `K16` 由 `①自动化` 降为 `②留痕`）。
#   ★ 两种标签都必须在本字典里，并**逐字**镜像到 `CARD-CHECKLIST.md` 的 `判读` 行；
#   审计 ⑧e/⑧f 做**字符串同一性**核对，⑧h 校验标签属于上面两种。
INTERP = {
    7: "[窄化] 只抓 **>=3 位小数**的浮点（实测型读数，如 `0.8589`）；`0.05`/`0.0`/`0.5`/`0.95` 这类**惯例阈值**不算 —— `DEF-127-02` 的真实缺陷是**手抄实测值**，不是冻结一个显著性水平（首版按字面抓全部浮点 ⇒ 4/5 误报）；『派生』的等价标注放宽到 `机器算/算出/推导/computed`（卡片的实际用词）",
    8: "[窄化] 仅当『逐位相等』与『浮点』同句、且未出现 整数/有理数/Fraction、也不是『更正/改为/不可满足』句式才 FAIL（修订记录小节整体不计）—— 首版把『rev 1.0 曾要求浮点逐位相等、已因不可满足而改掉』误判为违规",
    15: '[窄化] 「须有 `S\\d+` **执行**它」按**同一小节内**判定 —— 停在**位置约束**上，**不判**该 `S` 是否真执行（后者见 `P130-4`）。★ 为何**不**改成**卡级**（`P133-7` 量过、裁过）：① **前提不成立** ——「`DIR-130` 的纪律已被 `S9` 守住」只在**弱**意义下为真：`§6` 禁的是「`p₃₅₀`/`p₃₀₀` **及其任一中间聚合**」，而 `S9` 的禁用词只有**5 个字面 token**（`p₃₅₀ =`/`p₃₀₀ =`/`★ 判决:`/`C130-FRAC`/`C130-PROTOCOL`）⇒ 分子类中间聚合（如「`frac=0` 的 `C` 计数」）**不在**其内 ⇒ 卡级口径会对一张**守卫不足**的卡记 `PASS`，那正是 `P133-1` 防的**假 `PASS`**（比假 `N/A` 更坏：它把缺陷读成合规）；② **实测影响面 = 1 条判决**（`DIR-130` `FAIL`→`PASS`）、**`N/A`→`PASS` = 0 条**（`N/A` ⇔ 零命中，是算术必然），且唯一被改的正是**提出该问题的那张卡** ⇒ 与「改尺子让卡变绿」同形；③ **设计上**一张卡可有多处阶段纪律，卡级会让**一个** `S` 为全卡所有纪律背书 ⇒ 分辨力塌缩（本库现只有 1 张卡有命中，故 ③ 是**设计论证、非实测**，不得记作实测）。★ `DIR-130` 的缺口是**文档**性质（`S9` 于 `v1.2` 后补、`§6` 正文未回链），已照 `DIR-126` 先例在 `revolve/DIR-130/RECHECK.md` **追加**说明，卡片与 `VERDICT` **一字未改**。',
    16: "[降级] 本条由 `①自动化` **降为 `②留痕`**：静态核对器**不判**，也不得记 PASS。判定须在 trainer 上以**子进程**跑 `precheck{n}.py` 并扫 stdout —— 但『哪些词算 formal 的判据读数』**只能由卡片在开卡时自己冻结**（如 `dir130` 的 `S9_FORBIDDEN` + `T13` 自测）。核对器若自行拟一份通用禁用词表，要么误报合规卡、要么就是把已知的 11 张卡调到全绿 —— 后者正是 `P133-1` 要防的**静默窄化**。⇒ 现由卡片自带的 `S*` 执行，核对器不判。★★ `P134-2` 已**逐卡实跑裁定**（trainer，stdout 原样留档于 `revolve/P134-2-census/`，结论见 `revolve/P134-2-PRECHECK-CENSUS.md`）：**11 张 0 违规**，**无需**任何 `RECHECK.md`。允许打印：结构事实 / 已发表常数复现 / **单个工作例**的判据量与标签 / 检测器自测（含 level·power 仿真与预期标签）；禁止：本研究自身的判据**聚合**（`C2`/`C3`/`C4`、`p₃₅₀`/`p₃₀₀`）与**整条序列/分类**（机械佐证：11 份输出中含 ≥20 个数字的行数 = 0）。★ 故『`frac` 在单个工作例里打印』**不违规** —— `原文` 括号禁的是「**整条**序列/分类」，量词是「整条」。★ 更正 `P134-1` 的**错误论断**：`dir130` 的 `frac = 0.0` 属【工作例 §6】且下一行即声明 `p₃₅₀`/`p₃₀₀` 只在 `--stage formal` 打印 ⇒ 不是「自我豁免」，是**已声明的窄边界**；原记「未裁定」现裁定为**合规**。★★ 但查出**两处与 `K16` 无关的真实缺陷**：① `precheck125`/`precheck126` 的 `S12` 盲态前置条件（新剂量须 0 cell）在 `formal` 之后**永不可能再通过** ⇒ 重跑必 `rc=1`，**不是卡的问题**；② **8/11 根本没有 `--stage` 开关**，且至少 5 张读 `formal` 产物（`readings.json`/`out/cells`）⇒ 它们在**开卡时刻根本跑不起来**，`K16` 对它们只是**空洞成立**（纪律成立是因为检查从未在该时刻发生）⇒ 已派生 `P134-3`。",
    18: "[窄化] 仅当卡片真的在说**继承一个带定义域限制的求解器**时才适用；`û_s=0` 的『夹紧层』是**测量端点的定义**，不是求解器夹紧（首版按字面匹配 clamp/夹紧 ⇒ 4/5 误报）",
    22: "[窄化] 适用门**不再按符号搜 α**（`P133-3` 实测：本框架的 α 首先是**写入率/门控参数** —— `SGMN_v2.4_架构设计.md` §7.2 第 1 行「写入映射与门控」即「$\\alpha$ 的产生规则」，装置里是 `G = α(Wk−v)kᵀ + λW`，代码写作 `ALPHA`/`ALPHA, LAM`），改为要求**显著性用法的证据**：① 先抹掉 LaTeX 的 `\\alpha`/`$\\alpha$`；② α 被赋 **(0, 0.5)** 内的值（**排除 0** —— `decay` 臂把写率置零是控制臂，且零假阳性率的检验不存在）；③ `p` 与 α 直接比较；④ `p` 与具体水平比较（`p<0.05`/`p ≤ 0.0012`）；⑤ 显式点名「显著性水平」。★ 旧口径命中 **48** 张，逐张核过其中 **34 张是假阳性**（**17** 张只是 LaTeX 架构符号、**16** 张是写规则里的 α、**1** 张是 `α=0` 控制臂）⇒ 误报率 **71%**，FAIL 已失去分辨力；新口径命中 **15** 张，逐张核过**都是真显著性水平**（`DIR-19/20/21/23/92/104/112/113/114/120/121/122/123/124/126`）。★★ 另修一处**假阴性**：旧门只认 ASCII 的 `p<0…`，**不认 `≤`** ⇒ `DIR-112`（两条判据是 `p ≤ 0.0012` / `p≤0.035`）被**静默判 N/A** —— 与 `K15` 的假 N/A 同一物种。★ **更正一处我自己的错误论断**：`DIR-104`（`ALPHA = 0.05`）**不是**假阴性的例子（它被旧门看见靠的是自己卡里的 LaTeX `\alpha`，即假阳性那条路）；实测本库「大写 `ALPHA` 作显著性却对旧门不可见」的卡**零张**（`DIR-46/47/49/86/106/118` 的 `ALPHA` 全是写率/装置参数）。穷举型卡片没有抽样误差 ⇒ N/A",
    24: "[窄化] 只算**非三引号**、**双引号定界**的字面量（含 `f`/`r`/`u` 等前缀），且须含 CJK；长度用**同一把尺子**、三式同源：裸串 `len(源码) >= 60`（含 2 个定界符 ⇒ 等价于文本 >= 58）、带前缀式 `引号内文本 >= 58`、`f` 式只算**散文**（`{}` 之外，**排除**替换域与格式说明）`>= 58`；**隐式拼接**按同一尺子累加（仅括号内 `NL` 与 `COMMENT` 可连接，`NEWLINE` 逻辑换行**断开**）；三引号文档字符串与短消息不计（首版把全部 docstring 计入 ⇒ 5/5 误报）。★ `P134-1`：原先『段一』『段二』相邻是**两个**都不到 60 的 token ⇒ 漏判；补后 **6 张历史卡 PASS→FAIL**（`DIR-31/33/38/91/103/115`，逐条人工确认是真拼接）。★★ `P134-2` 更正与补全：① 原记『py3.12+ 把 `f` 式 tokenize 成 `FSTRING_START` ⇒ 逃逸』**机制说错了** —— 判据本要求以双引号起，各版本都把带前缀者排除，**结论从未因版本而变**；真缺口是**规则没覆盖带前缀式**（与 `原文`『不得用双引号定界』不符）。② 现补前缀式与 `f` 式，并给 `tokenize` 失败的文件加**逐行兜底**（原整份跳过 ⇒ 未闭合括号即可免检）。★ 尺子为何必须分式：实测 `f` 式若按**整段源码**计，历史全量 **1781 处 / 95 张卡**（量的是代码体积而非中文）；若把格式说明算进散文，`dir51/calib51.py:161` 会因 `:.6f` 越线而误报（该行中文仅 6 字）。★ 实测影响：**25 张卡 PASS→FAIL、无一反向**；兜底路径历史命中 **0**（现状休眠，仅防未来）。★ K24 对历史卡 FAIL 率 60/103 → **85/103** ⇒ **只能作新卡前置门，不得回溯判定历史卡**（`P130-1`/`P131-1`）。",
}

def k04(ctx):
    """K4 含「留一/多重合取」的判据必须在开卡前算功效（条件 grep）。"""
    interp = "[窄化] 触发词命中即要求『功效』小节；排除否定式提及（如『不是重采样近似』）"
    trig = re.compile(r"留一|leave[- ]one[- ]out|bootstrap|重采样|合取")
    neg = re.compile(r"(不是|不做|非)\s*[^\n]{0,8}(重采样|bootstrap|留一)")
    hits = [ln for ln in ctx.text.splitlines()
            if trig.search(ln) and not neg.search(ln)]
    if not hits:
        return R(NA, "无『留一/bootstrap/重采样/合取』触发词（或仅出现在否定式里）",
                 interp, reason="判据不含重采样型估计 ⇒ 无需功效段")
    has = any("功效" in h for h, _ in ctx.sections())
    if has:
        h = [h for h, _ in ctx.sections() if "功效" in h][0]
        return R(PASS, f"功效小节：{h[:48]}", interp)
    return R(FAIL, f"触发 {len(hits)} 处但无『功效』小节；首处：{hits[0].strip()[:70]}", interp)


def k05(ctx):
    """K5 写「否证/排除」条款前必须枚举备择族整个参数范围。"""
    interp = ("[窄化] 仅在卡片**具名一个备择族**（`H*-alt`）时要求枚举；"
              "『否证/排除』本身在中文科技写作里太常见，不能作触发词（首版实测 5/5 误报）")
    alts = sorted(set(re.findall(r"[A-Za-z]\w*-alt\w*", ctx.text)))
    if not alts:
        return R(NA, "卡片未具名备择族（无 `H*-alt`）", interp,
                 reason="没有备择族就谈不上『枚举备择族的参数范围』")
    enum = ("备择" in ctx.text) or ("参数范围" in ctx.text)
    interval = re.search(r"[（(]\s*\d+\s*[,，]\s*\d+\s*[\]）)]|\[\s*\d+\s*[,，]", ctx.text)
    if enum or interval:
        return R(PASS, f"具名 {alts}；有备择/参数范围/区间", interp)
    return R(FAIL, f"具名 {alts} 但全文无『备择』『参数范围』『区间』之一", interp)


def k07(ctx):
    """K7 冻结表里只冻整数/有理数，浮点一律做派生。"""
    interp = INTERP[7]
    secs = [(h, b) for h, b in ctx.sections() if re.search(r"判据|阈值|冻结", h)]
    if not secs:
        return R(NA, "无『判据/阈值/冻结』小节", interp,
                 reason="本卡没有冻结表 ⇒ 没有『只冻整数』的对象，K7 不适用")
    rows = []
    for head, body in secs:
        for ln in body.splitlines():
            if not ln.strip().startswith("|"):
                continue
            fs = re.findall(r"(?<![\w.])-?\d+\.\d{3,}(?![\w])", ln)
            if fs and not re.search(r"派生|derived|机器算|算出|推导|computed|by code", ln):
                rows.append((head, fs, ln.strip()))
    if not rows:
        return R(PASS, "冻结/判据/阈值小节内无未标『派生』的浮点", interp)
    tot = sum(len(f) for _, f, _ in rows)
    return R(FAIL, f"{tot} 个未标『派生』的浮点，例：{rows[0][2][:80]}", interp)


def k08(ctx):
    """K8 冻结卡里不得要求「浮点逐位相等」。"""
    interp = INTERP[8]
    bad = []
    for head, body in ctx.sections():
        if re.search(r"修订记录|revision|变更|§10", head):
            continue
        for sent in re.split(r"[。；\n]", body):
            if "逐位相等" not in sent and "逐位相同" not in sent:
                continue
            if re.search(r"整数|有理数|Fraction", sent):
                continue
            if re.search(r"更正|改为|已撤|不再要求|不可满足|rev 1\.0", sent):
                continue
            if re.search(r"浮点|\d+\.\d+", sent):
                bad.append((head, sent.strip()[:90]))
    if not bad:
        return R(PASS, "无『逐位相等』与浮点比较的组合", interp)
    return R(FAIL, f"{len(bad)} 处；例：{bad[0][1]}", interp)


def k12(ctx):
    """K12 常量不得手写：模块级不得有承载 seed/结构的大写字面量列表/字典。"""
    interp = ("[窄化] 只算**含 ≥5 个数值叶子**的大写字面量（纯字符串列表是列名/标签，"
              "不是 seed/结构；首版把 `KEYS=[10 个列名]` 误判为违规）")
    bad = []
    for p in ctx.py:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            tgt = node.targets[0]
            if not isinstance(tgt, ast.Name) or not tgt.id.isupper() or len(tgt.id) < 3:
                continue
            if not isinstance(node.value, (ast.List, ast.Dict)):
                continue
            nums = sum(1 for n in ast.walk(node.value)
                       if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
                       and not isinstance(n.value, bool))
            if nums >= 5:
                bad.append(f"{p.name}:{tgt.id}({nums} 数值)")
    if not bad:
        return R(PASS, f"扫 {len(ctx.py)} 个 .py，无大写字面量数值常量", interp)
    return R(FAIL, f"{len(bad)} 处：{', '.join(bad[:4])}", interp)


# ★★ P135-68（Cycle 327）：`k14` 的两条**文本**谓词换成 AST 判据。
#   原实现 `re.search(r"splitlines\(\)") and re.search(r"if ... \bin\s+(ln|l|line)\b") and ".py" in s`
#   **自己就是它禁止的那种实现**，且两个方向都失效（实测 134 个 dir，4 个非 N/A 判决里 2 个错）：
#     · 假满足：`dir42` 扫的是**卡片 `.md`**（`card.splitlines()`），却因常量里含 `R1_task42.py` 而判 PASS；
#     · 假红  ：`dir52` 扫的是**子进程输出**（`out.splitlines()`），却因 `PROC_PAT="R1_task52.py"` 而判 FAIL。
#   根因：`".py" in s` 只问「全文有没有 `.py` 三字符」，**根本没在问「读到的是不是源码」**。
#   ⇒ 判据对象改为 AST：①`import ast` 必须是**真的** import（字符串里的不算）；
#     ②「扫源码」必须同时有**源码读取**（`open(__file__)` / `...read_text()` 指向 `__file__` 或 `.py`/`.sh` 常量）
#       与**按行扫描**（`for x in <该来源>.splitlines()` 的 body 里有 `... in x`）。
_K14_SRC_SUFFIX = (".py", ".sh")


def _k14_imports_ast(tree):
    """AST 里是否真的 `import ast`（字符串/注释里的不算）。"""
    for _n in ast.walk(tree):
        if isinstance(_n, ast.Import):
            for _a in _n.names:
                if _a.name == "ast" or _a.name.startswith("ast."):
                    return True
        elif isinstance(_n, ast.ImportFrom):
            _m = _n.module or ""
            if _m == "ast" or _m.startswith("ast."):
                return True
    return False


def _k14_names_source(node):
    """路径表达式是否指向**源码**：含 `__file__`，或以 `.py`/`.sh` 结尾的常量。"""
    for _s in ast.walk(node):
        if isinstance(_s, ast.Name) and _s.id == "__file__":
            return True
        if isinstance(_s, ast.Constant) and isinstance(_s.value, str):
            if _s.value.strip().endswith(_K14_SRC_SUFFIX):
                return True
    return False


def _k14_scans_source(tree):
    """是否**真的**在读源码并逐行扫（AST 判据；扫卡片 `.md` / 扫子进程输出都不算）。"""
    src_vars = set()
    for _n in ast.walk(tree):
        if not isinstance(_n, ast.Assign):
            continue
        _is_read = _srcish = False
        for _s in ast.walk(_n.value):
            if isinstance(_s, ast.Call) and isinstance(_s.func, ast.Attribute) \
                    and _s.func.attr in ("read_text", "read"):
                _is_read = True
                if _s.func.attr == "read_text" and _k14_names_source(_s.func.value):
                    _srcish = True
                if _s.func.attr == "read" and _k14_names_source(_s.func.value):
                    _srcish = True
                if _s.args and _k14_names_source(_s.args[0]):
                    _srcish = True
            if isinstance(_s, ast.Call) and isinstance(_s.func, ast.Name) \
                    and _s.func.id == "open" and _s.args and _k14_names_source(_s.args[0]):
                _srcish = True
        if _is_read and _srcish:
            for _t in _n.targets:
                if isinstance(_t, ast.Name):
                    src_vars.add(_t.id)
    if not src_vars:
        return False
    # ★★ 两种「按行扫描」的形态都算：
    #   ① 语句级 `for ln in src.splitlines(): ... if X in ln`
    #   ② **推导式** `[ln for ln in src.splitlines() if X in ln]` —— `ast.comprehension` 不是 `ast.For`。
    #   ★ 这是 `P135-68` 的 `F3` 抓到的真实回归：`dir124`/`dir129` **两处都在推导式里**，
    #     只判 `ast.For` 会把它们从 FAIL 降成 N/A ⇒ 真红被修绿（比原缺陷更糟）。
    #   ★ 另：`dir124` 用的是 `"banned =" not in ln` ⇒ 算子是 `ast.NotIn`，不是 `ast.In`，两者都要收。
    def _line_cmp(node, tgt_names):
        for _b in ast.walk(node):
            if isinstance(_b, ast.Compare) and any(
                    isinstance(_o, (ast.In, ast.NotIn)) for _o in _b.ops):
                for _sd in [_b.left] + list(_b.comparators):
                    if isinstance(_sd, ast.Name) and _sd.id in tgt_names:
                        return True
        return False

    def _iter_is_src_scan(iter_node):
        return (isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Attribute)
                and iter_node.func.attr == "splitlines"
                and bool({_s.id for _s in ast.walk(iter_node.func.value)
                          if isinstance(_s, ast.Name)} & src_vars))

    for _n in ast.walk(tree):
        if isinstance(_n, ast.For):
            if not _iter_is_src_scan(_n.iter):
                continue
            _tgt = {_s.id for _s in ast.walk(_n.target) if isinstance(_s, ast.Name)}
            if _line_cmp(_n, _tgt):
                return True
        elif isinstance(_n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for _g in _n.generators:
                if not _iter_is_src_scan(_g.iter):
                    continue
                _tgt = {_s.id for _s in ast.walk(_g.target) if isinstance(_s, ast.Name)}
                if _line_cmp(_n, _tgt):
                    return True
    return False


def k14(ctx):
    """K14 源码级守卫必须用 AST，不得用文本行扫描。"""
    # ★ P135-86：措辞必须**明确指向被覆盖对象**，不得让人读成「本项自己用文本扫描」。
    #   本项是 AST 判据；下面那句描述的是**被覆盖的脚本**长什么样。
    #   三处事实均由夹具实测钉住（P135-86 §4.2 的 11 条）：① 本项只扫卡片目录的 `*.py`；
    #   ② 被覆盖脚本的读目标须为 `__file__` 或以 `.py`/`.sh` 结尾（`.sh` 是**它读的东西**，
    #      不是本项扫的东西）；③ 须对 `splitlines()` 结果做行内 `in`/`not in` 判定。
    interp = ("[窄化] 仅覆盖**这样的脚本**（本项只扫卡片目录的 `*.py`）：它读取源码 —— "
              "`open`/`read`/`read_text` 的目标为 `__file__` 或以 `.py`/`.sh` 结尾 —— "
              "并对 `splitlines()` 的结果做行内 `in`/`not in` 子串判定；"
              "读卡片 `.md`、读子进程输出、读二进制算 md5 都不算")
    bad, scanned = [], []
    for p in ctx.py:
        s = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(s)
        except SyntaxError:
            continue
        if not _k14_scans_source(tree):
            continue
        scanned.append(p.name)
        if not _k14_imports_ast(tree):
            bad.append(p.name)
    if not scanned:
        return R(NA, "无脚本对 .py 源码做文本行扫描", interp,
                 reason="不扫源码的脚本不涉及『用 AST 还是文本』的选择")
    if bad:
        return R(FAIL, f"扫源码但未 import ast：{', '.join(bad)}", interp)
    return R(PASS, f"扫源码的脚本均 import ast：{', '.join(scanned)}", interp)


_EMPH_RE = re.compile(r"[*_`]")


def _de_emph(s):
    """去掉 markdown 的强调/代码标记（`*` `_` 反引号）；**只用于匹配**，不改报告文本。

    ★ 为什么必须（`P133-4`）：`K15` 的谓词是字面 `不得打印|不得输出|禁止打印`，而
      `DIR-130` 的卡片写的是 `**不得**打印属于判据的**聚合读数**` —— markdown 强调把「不得」
      与「打印」**劈开**，谓词命中 **0** 处 ⇒ 全库 **103/103 判 `N/A`**。而 `N/A` 在报表里
      **最好看**（不是 `FAIL`、不被计数、不引起注意）⇒ **守卫静默失效**。
      更刺眼的是：`K15` 本身就是 `P130-4`（「阶段纪律必须配机械守卫」）的工具化产物，
      却对自己教训的原始卡片是**盲的**。
    ★ 单调性（**实测**，不是论证）：全库 122 个有卡目录里，去强调使命中数**只增不减**，
      且**唯一**新增命中是 `DIR-130`（0 → 2）。故本改动**不可能**把 `P133-2` 实测的
      6 个「包含/含有」假阳性（`DIR-65/88/91/31/26S/46`）拉回来 —— 那 6 个是**放宽词序**
      （`(不得|禁止|…)(…)(打印|输出|含)`）造成的；本改动只抹掉**夹在词间**的标记，
      **不改词序、不改词表**。
    """
    return _EMPH_RE.sub("", s)


def k15(ctx):
    """K15 「阶段纪律」必须配机械守卫：每处『不得打印/输出』须有 S 编号执行。"""
    # ★ `P135-89`：此处原是一句**分叉的字面量**「按原文执行…」——它既**没有** `[窄化]`
    #   标签、也**没有**说出「不判该 `S` 是否真执行」这个关键限制，而清单 `:174` 与
    #   `INTERP[15]` 都写的是 `[窄化]` ⇒ 「须由人复核」的触发器对 K15 **从未响过**。
    #   实现本来就是窄的（只查同一小节内是否出现 `S\d+`）⇒ 改为引用 `INTERP[15]`，
    #   让已冻结的清单文字成为唯一来源（**不改**清单、不改判决）。
    interp = INTERP[15]
    hits = []
    for head, body in ctx.sections():
        for ln in body.splitlines():
            de = _de_emph(ln)          # ★ P133-4：先抹掉 `**`/反引号等再匹配
            if re.search(r"不得打印|不得输出|禁止打印", de):
                has_s = (re.search(r"\bS\d+\b", de)
                         or re.search(r"\bS\d+\b", _de_emph(body)))
                hits.append((head, ln.strip(), bool(has_s)))
    if not hits:
        return R(NA, "全文无『不得打印/不得输出』", interp,
                 reason="本卡未声明任何阶段打印纪律 ⇒ 无守卫可配")
    miss = [h for h in hits if not h[2]]
    if miss:
        return R(FAIL, f"{len(miss)}/{len(hits)} 处无 S 编号；例：{miss[0][1][:70]}", interp)
    return R(PASS, f"{len(hits)} 处均点名 S 编号", interp)


def k17(ctx):
    """K17 盲态守卫不得复用会产出判据结局的函数。"""
    interp = "按原文执行：盲态/结构核脚本的 import 不得含结局判定器（R1_task / adjudicate / verdict）"
    if not re.search(r"盲态|结构核", ctx.text):
        return R(NA, "卡片未声明盲态/结构核", interp,
                 reason="没有盲态守卫 ⇒ 无『复用结局函数』的风险")
    bad = []
    for p in ctx.py:
        if not re.search(r"precheck|blind|struct", p.name):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        imps = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imps += [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                imps.append(n.module)
        hits = [i for i in imps if re.search(r"R1_task|adjudicate|verdict", i)]
        if hits:
            bad.append(f"{p.name}←{hits}")
    if bad:
        return R(FAIL, f"盲态脚本 import 了结局函数：{', '.join(bad)}", interp)
    return R(PASS, "盲态脚本未 import 结局函数", interp)


def k18(ctx):
    """K18 继承带定义域限制的求解器，必须打印夹紧是否被触发。"""
    interp = INTERP[18]
    solver = re.search(r"(继承|沿用|`?\w+\d*`?)\s*的?\s*求解器|求解器[^\n]{0,20}(定义域|域内|越界)",
                       ctx.text)
    if not solver:
        return R(NA, "未出现『继承带定义域限制的求解器』的表述", interp,
                 reason="卡片里的 clamp/夹紧 指测量端点（`û_s=0` 夹紧层 / `n_clamped`），"
                        "不是 DEF-124-01 的求解器定义域夹紧")
    printed = []
    for name, s in ctx.all_py_text().items():
        for ln in s.splitlines():
            if re.search(r"clamp|夹紧", ln) and re.search(r"print|log\(", ln):
                printed.append(name)
                break
    if printed:
        return R(PASS, f"打印 clamp 计数：{', '.join(sorted(set(printed)))}", interp)
    return R(FAIL, "卡片提到 clamp/夹紧，但无脚本打印该计数", interp)


def k19(ctx):
    """K19 占位脚手架不得留在自测/守卫/驱动里。"""
    interp = "按原文执行：`.py` 不得含 TODO/FIXME/PLACEHOLDER/XXX"
    bad = []
    for name, s in ctx.all_py_text().items():
        for m in re.finditer(r"\b(TODO|FIXME|PLACEHOLDER|XXX)\b", s):
            ln = s[: m.start()].count("\n") + 1
            bad.append(f"{name}:{ln}:{m.group(1)}")
    if not bad:
        return R(PASS, f"扫 {len(ctx.py)} 个 .py，无占位标记", interp)
    return R(FAIL, f"{len(bad)} 处：{', '.join(bad[:4])}", interp)


def k21(ctx):
    """K21 探查脚本一律落 dir*/probes/。"""
    interp = "按原文执行：`probe*.py` 不得落在 `dir*/` 根"
    if not ctx.ddir.is_dir():
        return R(NA, f"无 {ctx.ddir.name}/ 目录", interp, reason="没有目录就无从放置探查脚本")
    bad = [p.name for p in ctx.py if p.name.startswith("probe")]
    has_sub = (ctx.ddir / "probes").is_dir()
    if not bad:
        return R(PASS, "dir 根无 probe*.py", interp)
    return R(FAIL, f"{len(bad)} 个 probe 在根：{', '.join(bad)}"
                   f"（probes/ 子目录{'已存在' if has_sub else '不存在'}）", interp)


# ★★ `P133-3`（Cycle 252）：K22 的**适用门**原先直接搜符号 `α` / `alpha` —— 那是错的，
#   因为在**本框架**里 α 首先不是显著性水平，而是**写入率/门控参数**：
#   `SGMN_v2.4_架构设计.md` §7.2 第 1 行「写入映射与门控」的括号里写的就是「$\alpha$ 的产生规则」，
#   装置里它是 `G = α(Wk−v)kᵀ + λW` 的 α，代码里写作 `ALPHA`/`ALPHA, LAM`。
#   只按符号搜 ⇒ **两个方向同时出错**（实测，见 INTERP[22]）：
#     ① 假阳性 34/48 —— 17 张只是 LaTeX 的 `\alpha`、16 张是写规则里的 α、1 张是 `α=0` 控制臂；
#     ② 假阴性 —— 旧门只认 ASCII 的 `p<0…`，**不认 `≤`**，且无 ASCII 折叠。`DIR-112` 的两条判据
#        就是 `p ≤ 0.0012` / `p≤0.035` ⇒ 旧门**静默判 N/A**（与 `K15` 的假 N/A 同一物种）。
#        ★ 更正一个**我一度写进草稿的错误论断**：`DIR-104`（`ALPHA = 0.05`）**不是**这个假阴性的例子 ——
#        它能被旧门看见，但靠的是它自己卡片里的 LaTeX `\alpha`（即假阳性的那条路）。
#        实测本库中「大写 `ALPHA` 作显著性水平却对旧门不可见」的卡 **一张也不存在**
#        （`DIR-46/47/49/86/106/118` 的 `ALPHA` 全是写率/装置参数）。
#   ⇒ 现改为要求「**显著性用法**的证据」，而不是「符号出现过」。
_LATEX_ALPHA = re.compile(r"\\alpha\b|\$\s*\\?alpha\s*\$")


def _uses_sig_alpha(text):
    """K22 的适用门：α 是否被当作**显著性水平**使用（而不是架构的写入率/门控参数）。

    判据（任一成立即算「真的用了 α」）：
      (a) α 被赋一个 **(0, 0.5)** 的值 —— ★ **排除 0**：写率置零是**控制臂**（`decay` 臂
          `G = 0·(Wk−v)kᵀ + λW`），不是 α 水平；而 α 也**不可能**是 0（零假阳性率的检验不存在）。
      (b) `p` 与 α **直接比较**（`p < α` / `p ≤ α`，容忍中间的 markdown/LaTeX 记号）。
      (c) `p` 与**具体水平**比较（`p<0.05`、`p ≤ 0.0012`）。
      (d) 显式点名「**显著性水平/阈值/水准**」。

    ★ 设计取舍：宁可**窄**（漏判一些表格式写法，如 `| α | 0.05 |`）也不要**宽** ——
      本条是**文档要求**，不是安全门；它的历史误报率（34/48）已经高到让 FAIL 失去分辨力。
      这正是本卡 `判读` 里那条「穷举型卡片没有抽样误差 ⇒ N/A」的同一个教训：**适用门比判据本身更容易错**。
    """
    s = _LATEX_ALPHA.sub(" ", text)          # 先抹掉 LaTeX 的架构符号 `\alpha` / `$\alpha$`
    for m in re.finditer(r"(?:α|\balpha\b|ALPHA)\s*=\s*([0-9]*\.?[0-9]+)", s):
        try:
            if 0.0 < float(m.group(1)) < 0.5:
                return True
        except ValueError:
            pass
    if re.search(r"\bp\s*(?:<|≤|<=|\\le)\s*[*`$_{} ]*(?:α|\balpha\b|ALPHA)", s):
        return True
    if re.search(r"\bp\s*(?:<|≤|<=|\\le)\s*0?\.\d+", s):
        return True
    if re.search(r"显著性(?:水平|阈值|水准)", s):
        return True
    return False


def k22(ctx):
    """K22 判决表必须显式含「若 size(判据) > α + 容差 ⇒ 记不可采用」。"""
    interp = INTERP[22]
    if not _uses_sig_alpha(ctx.text):
        return R(NA, "卡片未把 α 用作显著性水平（写率/门控参数不算）", interp,
                 reason="架构的 α 是写入率；穷举或纯描述型判据没有抽样误差 ⇒ 不存在 size-vs-α 的取舍")
    if not ctx.verdict.exists():
        return R(NA, "无 VERDICT.md（尚未结题）", interp, reason="判决书未生成")
    vt = ctx.verdict.read_text(encoding="utf-8")
    has = {"size": bool(re.search(r"\bsize\b", vt)),
           "α": bool(re.search(r"\bα\b|alpha", vt)),
           "不可采用": "不可采用" in vt}
    if all(has.values()):
        return R(PASS, "VERDICT 含 size / α / 不可采用", interp)
    miss = [k for k, v in has.items() if not v]
    return R(FAIL, f"VERDICT 缺：{', '.join(miss)}", interp)


_K24_TEXT_MIN = 58
#   ★ 为何是 58 而非 60（`P134-2`）：裸串沿用 `P132-1` 的历史判据 `len(源码) >= 60`，而裸串源码
#   含 **2 个定界符** ⇒ 等价于「引号内文本 >= 58」。带前缀/`f"…"` 只能按**文本**度量，取 58
#   才与裸串**同一把尺子**；取 60 会平白留下一段 58–59 字符的残余漏判。
#   ★★ 而「文本」对 `f"…"` **必须排除替换域与格式说明**：本判据量的是**中文散文**，不是格式机器。
#   实测反例（差点变成误报）：`dir51/calib51.py:161` 的
#       f"  功效: mean(D^ortho){m_o:+.6f} sd={s_o:.6f} rel_se={relse:.4f} n_need={n_need}  墙钟 {w:.1f}s"
#   若把 `:.6f` 这类格式说明算进文本，长度 59 就越线 —— 而该行中文只有「功效」「墙钟」6 个字，
#   是一行**可读的**诊断输出，正是规则**不该**管的东西。故只收 `{}` **之外**的 `FSTRING_MIDDLE`。
_PREFIX = re.compile(r'^[rRbBuUfF]+')
#   tokenize 失败文件的兜底行扫描：只认**单行** `"…"`。`(?<!["\'])` 避免把 `""` 或 `'"'` 的
#   第二个引号当成起点。★ 保守设计：宁可漏判，也不误报（见 `_k24_linescan`）。
_K24_LINE_RE = re.compile(r'(?<!["\'])"((?:[^"\\\n]|\\.)*)"')


def _k24_hit(tok_or_text):
    """**裸**字面量的 K24 判据（`P132-1` 原规则，逐字节未动）。"""
    st = tok_or_text if isinstance(tok_or_text, str) else tok_or_text.string
    return (st.startswith('"') and not st.startswith('"""')
            and CJK.search(st) is not None and len(st) >= 60)


def _k24_prefixed_text(src):
    """带前缀（`r"`/`b"`/`u"`/`f"`…）的双引号字面量 ⇒ 返回**引号内文本**；非此形返回 `None`。"""
    m = _PREFIX.match(src)
    if not m:
        return None
    body = src[m.end():]
    if not body.startswith('"') or body.startswith('"""') or len(body) < 2:
        return None
    return body[1:-1]


def _k24_linescan(name, s):
    """`tokenize` 失败时的**兜底**扫描（`P134-2` 新增）。

    动机：原先整份文件 `continue` 跳过 ⇒ 未闭合括号这类**词法级**错误（`def f(:` 即是）
    即可让文件里所有长 CJK 双引号串**免检**（★ 实测自 `P132-1` 起即如此，非本轮引入）。
    ★ 保守：含三引号（`\"\"\"` 或 `'''`）的行**整行跳过** —— 多行串无法按行判定，
    宁可漏判不可误报；长度口径与带前缀式一致（`_K24_TEXT_MIN`）。
    """
    out = []
    for ln, line in enumerate(s.splitlines(), 1):
        if '"""' in line or "'''" in line:
            continue
        for m in _K24_LINE_RE.finditer(line):
            text = m.group(1)
            if len(text) >= _K24_TEXT_MIN and CJK.search(text):
                out.append(f"{name}:{ln}(兜底)")
    return out


def _k24_judge_run(run, bad, name):
    """对一段（一或多个）字面量单元应用 K24 判据。"""
    if not run:
        return
    if len(run) == 1:
        u = run[0]
        if u["kind"] == "bare":
            return                       # ① 已判（裸单串，逐字节沿用 `P132-1`）
        if CJK.search(u["text"]) and len(u["text"]) >= _K24_TEXT_MIN:
            bad.append(f"{name}:{u['row']}(前缀/f)")
        return
    if all(u["kind"] == "bare" for u in run):
        # ② `P134-1` 原规则，**逐字节未动**：合并源码长度 + 首段须以 `"` 起
        merged = "".join(u["src"] for u in run)
        if _k24_hit(merged) and run[0]["src"].startswith('"'):
            bad.append(f"{name}:{run[0]['row']}(拼接{len(run)}段)")
        return
    # ★ `P134-2` 新增：含前缀/f-string 的拼接 ⇒ 按**文本**长度累加
    text = "".join(u["text"] for u in run)
    if CJK.search(text) and len(text) >= _K24_TEXT_MIN:
        bad.append(f"{name}:{run[0]['row']}(拼接{len(run)}段·含前缀)")


def k24(ctx):
    """K24 不要用 ASCII 双引号内嵌写中文长字符串。"""
    interp = INTERP[24]
    bad = []
    # 连接符：**只允许** `NL`（括号内的换行）与 `COMMENT`。★ `NEWLINE`（逻辑换行）
    # 必须**断开** —— 否则相邻两条独立的字符串语句 `"甲…"。换行。"乙…"` 会被并成一段。
    CONNECT = {tokenize.NL, tokenize.COMMENT}
    for p in ctx.py:
        s = p.read_text(encoding="utf-8", errors="replace")
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(s).readline))
        except (tokenize.TokenError, IndentationError):
            # ★ `P134-2`：不再整份跳过，改为**逐行兜底扫描**（原先那是一处真实逃逸）。
            bad.extend(_k24_linescan(p.name, s))
            continue
        # ① 单字面量（`P132-1` 原规则，逐字节未动）
        for tok in toks:
            if tok.type == tokenize.STRING and _k24_hit(tok):
                bad.append(f"{p.name}:{tok.start[0]}")
        # 拆「字面量单元」：裸/带前缀 STRING 各占 1 token；f-string 占 START..END 一整段。
        #   ★ 为何要拆：`f"…"` 在 py3.12+ 是 `FSTRING_START`+`FSTRING_MIDDLE`+`FSTRING_END`，
        #   **根本不是 `STRING`** ⇒ 规则 ①② 的结构性盲区（历史全量实测：**20 处 / 12 张卡**）。
        units, i = [], 0
        while i < len(toks):
            t = toks[i]
            if t.type == tokenize.FSTRING_START:
                depth, j, mids, field = 0, i, [], 0
                while j < len(toks):
                    tj = toks[j]
                    if tj.type == tokenize.FSTRING_START:
                        depth += 1
                    elif tj.type == tokenize.OP and tj.string in ("{", "}"):
                        # ★ 替换域计数：`{`/`}` 成对。py3.12+ 把**格式说明**（`:.6f`）也发成
                        #   `FSTRING_MIDDLE`（与散文**同深度**），只能靠这个计数器区分。
                        field += 1 if tj.string == "{" else -1
                    elif (tj.type == tokenize.FSTRING_MIDDLE
                          and depth == 1 and field == 0):
                        mids.append(tj.string)      # 只取最外层、替换域**之外**的散文
                    elif tj.type == tokenize.FSTRING_END:
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                if j < len(toks):
                    st, en = toks[i], toks[j]
                    # 只算**单行、非三引号**；文本口径 = 各 FSTRING_MIDDLE 源码长度之和
                    if st.start[0] == en.end[0] and '"""' not in st.string:
                        units.append({"i0": i, "i1": j, "kind": "f", "src": None,
                                      "text": "".join(mids), "row": st.start[0]})
                    i = j + 1
                    continue
            if t.type == tokenize.STRING:
                pre = _k24_prefixed_text(t.string)
                bare = t.string.startswith('"')
                units.append({"i0": i, "i1": i, "kind": "bare" if bare else "p",
                              "src": t.string,
                              "text": t.string[1:-1] if bare else (pre or ""),
                              "row": t.start[0]})
            i += 1
        # ② 隐式拼接：相邻单元之间**只隔** `NL`/`COMMENT` ⇒ 视为同一段（`P134-1` 语义）。
        run = []
        for u in units + [None]:
            if u is not None and (not run or all(
                    toks[k].type in CONNECT for k in range(run[-1]["i1"] + 1, u["i0"]))):
                run.append(u)
                continue
            _k24_judge_run(run, bad, p.name)
            run = [u] if u is not None else []
    bad = list(dict.fromkeys(bad))          # 去重但保序
    if not bad:
        return R(PASS, f"扫 {len(ctx.py)} 个 .py，无长 CJK 双引号单行串/拼接串", interp)
    return R(FAIL, f"{len(bad)} 处：{', '.join(bad[:5])}", interp)


# ★ `P134-1`：`16` **已移除** —— `K16` 由 `①自动化` 降为 `②留痕`（见 `INTERP[16]`）。
#   它要求真的执行 `precheck` 子进程才能判，而禁用词表只能由卡片自己冻结 ⇒ 本脚本不冒充执行。
REGISTRY = {4: k04, 5: k05, 7: k07, 8: k08, 12: k12, 14: k14, 15: k15,
            17: k17, 18: k18, 19: k19, 21: k21, 22: k22, 24: k24}


# ---------------------------------------------------------------------------
# 全局纪律（**不按卡判定**）：`K28` 队列优先序
# ---------------------------------------------------------------------------
# ★★★ `P136-3`（Cycle 339，用户 2026-11-24 质询驱动）：把「队列里还有 `DIR-*` ⇒ `task.md`
#   顶部 open 行必须是 `DIR-*`」从**决定里的散文**变成**能被判据看见的动作**。
#   质询原文要旨：「决定二百七十八的教训是『用了看起来对的动作，而不是能被判据看见的动作』」
#   —— 立了规矩却只写在 `decisions/` 里，等于**再犯一次同款错误**。
# ★★ **为什么放 `GLOBAL` 而不是 `REGISTRY`**：队列优先序**不是任何一张方向卡的性质**。
#   放进 `REGISTRY` ⇒ `--all` 给 103 张卡各印一条**逐字相同**的判决（103 条噪声），且
#   `-REC-31` 钉住的签名 `(383,270,686) + 13 个 per-k FAIL` 必须重写 —— 那是**改钉住观测**，
#   不是修谓词。放 `GLOBAL` ⇒ 只判一次，per-card 三计数一位不动。
# ★ **形式 vs 实质（必须与判据一起读）**：本判据只验「`task.md` 里的**申报顺序**」，
#   **不验**「本 cycle 是否真的做了顶部那条」⇒ 它是**形式代理**（同 `K25`/`K27` 族），
#   不是实质门。它的价值是把「跑偏」变成**文件里可见的一行**，
#   而不是留在一段没人复核的决定文字里。
_K28_OPEN = "- [ ] "
_K28_ID_RE = re.compile(r"^- \[ \] \*\*(?:\u2605+\s*)?`([A-Za-z][A-Za-z0-9_.\-]*)`")


def _k28_task_md():
    """`task.md` 路径 —— **调用时**解析（`ROOT` 可被 `--selftest` monkeypatch）。

    ★ 默认 `ROOT/.pi` **不是** `task.md` 的家：`task.md` 在 `sgmn-loop/` 的**上一级**
      （`1107/.pi/loop/task.md`）⇒ 取 `ROOT.parent`。允许 `SGMN_TASK_MD` 覆盖（夹具/异位运行）。
    """
    p = __import__("os").environ.get("SGMN_TASK_MD")
    if p:
        return pathlib.Path(p)
    return ROOT.parent / ".pi" / "loop" / "task.md"


def _k28_parse(text):
    """按文件顺序返回 open 行的 id；无 id 的行记 `None`。

    ★ 标了「等用户」的那一档（黄点占位符，见 `task.md`）**不占位** —— 它不可执行；
      `startswith("- [ ] ")` 天然排除它。
    """
    ids = []
    for ln in text.splitlines():
        if not ln.startswith(_K28_OPEN):
            continue
        m = _K28_ID_RE.match(ln)
        ids.append(m.group(1) if m else None)
    return ids


def _k28_judge(text, interp):
    """纯判据：给定 `task.md` 文本 ⇒ `PASS`/`FAIL`/`N/A`。

    ★ `N/A` 与 `PASS` **严格区分**（`P135-62`）：队列空、或队列里根本没有 `DIR-*`，
      都**不是**通过 —— 分别是「无从判」与「无所谓判」。
    """
    ids = _k28_parse(text)
    if not ids:
        return R(NA, "task.md 无 open 行", interp,
                 reason="队列空 ⇒ 无从判优先序（不是通过）")
    dirs = [i for i in ids if i and i.startswith("DIR-")]
    if not dirs:
        return R(NA, f"队列 {len(ids)} 项，无 DIR-*", interp,
                 reason="没有 DIR 任务就无所谓 DIR 优先")
    top = ids[0]
    if top and top.startswith("DIR-"):
        return R(PASS, f"顶部 {top}；DIR {len(dirs)}/{len(ids)} 项", interp)
    return R(FAIL, f"顶部 {top or '(无 id)'} 非 DIR-*，队列有 {len(dirs)} 个 DIR"
                   f"（首个 {dirs[0]}）", interp)


def k28():
    """`K28` 全局判据：读 `task.md` 并判队列优先序。"""
    interp = ("按原文执行：队列里还有 DIR-* 时，`task.md` 顶部 open 行必须是 DIR-*"
              "（形式判据，不验实际执行，见 K28 边界）")
    p = _k28_task_md()
    if not p.is_file():
        return R(NA, f"无 {p}", interp,
                 reason="本宿主不持有 task.md（.pi/ 不入 git、不入包）⇒ 队列不可见")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return R(NA, f"读不到 {p}", interp, reason="IO 失败")
    return _k28_judge(text, interp)


def _k28_wiring():
    """`K28` 的接线：(GLOBAL 键, 清单是否真把它标成 `\u2460\u81ea\u52a8\u5316`, `\u2460` 条目数)。

    ★ 第二项是关键 —— `GLOBAL` 里有 28 而清单没标 `\u2460` 时，`main()` 里的覆盖率守卫会判
      「多实现」`rc=2`，但那只有在跑 `--all`/`--dirs` 时才发生；本夹具把它也钉进 `--selftest`。
    ★ 返回 `(\u2460 \u6761\u76ee\u6570)` 是为了让「13 \u2192 14」这个位移**可见**：
      清单新增一条 `\u2460` 而实现没跟上（或反之）时，本元组立刻变。
    """
    auto = checklist_auto()
    return (tuple(sorted(GLOBAL)), bool(auto.get(28)), len(auto))


# ---------------------------------------------------------------------------
# K29 · 队列**可做**优先序（`P136-8`，Cycle 387；`inbox.md` 2026-12-06 指令之二）
#
#   `K28` 用**原始顶部**（忽略受阻）；`K29` 用**顶部可做**（排除受阻）。
#   ⇒ `DIR-*` 被**受阻占据在顶部**时 `K28` 判 `PASS`，而队列实际可做的第一条是非 `DIR`
#     —— 这正是 Cycle 359–386 的形态（`DIR-136` 受阻置顶、实际在做 `P136-*` 探针）。
#   ★ 两条**都用「同类比同类」**：`K29` 拿「顶部**可做**」比「存在**可做** DIR」，
#     **不**拿原始顶部比可做 DIR（否则重演 `DEF-136K5-007` 的「口径不一致」）。
#
#   ★★ 边界（与 `K28` 同族，必须与判据一起读）：只读 `task.md`，
#     **观察不到**某个 cycle 实际执行了什么。见 `CARD-CHECKLIST.md` `K29` 边界段。
# ---------------------------------------------------------------------------
#   ★ 受阻锚点**有意不用裸词** `受阻`：`task.md` 的行是超长单行，
#     裸词会被明细散文误命中（实测全库仅 `DIR-136` 一行命中两个锚点）。
_K29_BLOCKED_ANCHORS = ("\uff08\u2605\u53d7\u963b", "\u3010**\u53d7\u963b**")


def _k29_rows(text):
    """按文件顺序返回 `[(id, blocked), …]`，只取 open 行。`id` 可 `None`（无 id 的元任务）。

    ★ 与 `_k28_parse` 的唯一差别：多带一个 `blocked` 位。复用同一 `_K28_ID_RE`，
      保证两条判据的 id 口径**不会各写一份**而漂移（两路口径必分叉的教训）。
    """
    rows = []
    for ln in text.splitlines():
        if not ln.startswith(_K28_OPEN):
            continue
        m = _K28_ID_RE.match(ln)
        rows.append((m.group(1) if m else None,
                     any(a in ln for a in _K29_BLOCKED_ANCHORS)))
    return rows


def _k29_judge(text, interp):
    """纯判据：给定 `task.md` 文本 ⇒ `PASS`/`FAIL`/`N/A`。

    ★ `N/A` 与 `PASS` **严格区分**（`P135-62`）：队列空 / 无可做行 / 可做行里无 DIR，
      都**不是**通过 —— 分别是「无从判」「全都不可做」「没有可做的 DIR 就不存在 DIR 优先」。
    """
    rows = _k29_rows(text)
    if not rows:
        return R(NA, "task.md 无 open 行", interp,
                 reason="队列空 ⇒ 无从判优先序（不是通过）")
    doable = [(i, b) for (i, b) in rows if not b]
    if not doable:
        return R(NA, f"open {len(rows)} 项，全部受阻", interp,
                 reason="无可做任务 ⇒ 无从判优先序（不是通过）")
    dirs = [i for (i, _b) in doable if i and i.startswith("DIR-")]
    if not dirs:
        return R(NA, f"可做 {len(doable)}/{len(rows)} 项，其中无 DIR-*", interp,
                 reason="没有**可做的** DIR 任务就无所谓 DIR 优先"
                        "（★ DIR 存在但受阻 ≠ 可做 DIR，见 K29 边界）")
    top, _topb = doable[0]
    if top and top.startswith("DIR-"):
        return R(PASS, f"顶部可做 {top}；可做 DIR {len(dirs)}/{len(doable)} 项", interp)
    return R(FAIL, f"顶部可做 {top or '(无 id)'} 非 DIR-*，而队列有 {len(dirs)} 个可做 DIR"
                   f"（首个 {dirs[0]}）", interp)


def k29():
    """`K29` 全局判据：读 `task.md` 并判队列**可做**优先序。"""
    interp = ("按指令执行：顶部**可做**行不是 DIR-*、而队列中存在**可做** DIR-* ⇒ 违规"
              "（形式判据，不验实际执行，见 K29 边界）")
    p = _k28_task_md()                      # ★ 同一份路径解析，不另写一份
    if not p.is_file():
        return R(NA, f"无 {p}", interp,
                 reason="本宿主不持有 task.md（.pi/ 不入 git、不入包）⇒ 队列不可见")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return R(NA, f"读不到 {p}", interp, reason="IO 失败")
    return _k29_judge(text, interp)


def _k29_wiring():
    """`K29` 的接线：(`GLOBAL` 键, 清单是否标 `\u2460\u81ea\u52a8\u5316`, `\u2460` 条目数)。"""
    auto = checklist_auto()
    return (tuple(sorted(GLOBAL)), bool(auto.get(29)), len(auto))


_K30_CYCLE_RE = re.compile(r"[Cc]ycle\s+(\d+)")


def _k30_handoff_md():
    """`handoff.md` 路径 —— **调用时**解析（`ROOT` 可被夹具 monkeypatch）。

    ★ 与 `task.md` 同处：它在 `sgmn-loop/` 的**上一级**（`1107/.pi/loop/handoff.md`）。
      允许 `SGMN_HANDOFF_MD` 覆盖（夹具/异位运行）。
    """
    p = __import__("os").environ.get("SGMN_HANDOFF_MD")
    if p:
        return pathlib.Path(p)
    return ROOT.parent / ".pi" / "loop" / "handoff.md"


def _k30_head_msg():
    """`HEAD` 提交信息；读不到返回 `None`（⇒ 不可判定，**不得**记 PASS）。

    ★ 夹具用 `SGMN_HEAD_MSG` 覆盖，不依赖宿主是否有 git。
    """
    v = __import__("os").environ.get("SGMN_HEAD_MSG")
    if v is not None:
        return v
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%B"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def _k30_judge(task_text, commit_msg, handoff_text, interp):
    """纯判据：顶部**可做** DIR 的标识符必须在**产出物**（`HEAD` 提交 + `handoff`）里署名。

    ★★★ **三态严格区分**（`P135-62` 族）：
      · 无**可做** DIR ⇒ `N/A`（不是通过：没有 DIR 就无从要求署名；
        ★ DIR 存在但受阻 ≠ 可做 DIR，同 `K29` 边界）；
      · 产出物读不到 / 两产出物**不属同一 cycle** ⇒ `N/A` + 显式 reason
        （判据**未计算**，不得记 PASS；也不得记 FAIL）；
      · 同 cycle 且缺署名 ⇒ `FAIL`，并**点名是哪个产出物缺**。

    ★★★ **为什么要 cycle 一致性守卫（本判据的关键设计）**：`handoff.md` 是在 **`repack` 之后**
      才覆写的，故在 `repack` 内取到的两个产出物**天然可能属不同 cycle**
      （`HEAD` = 本 cycle 的提交，`handoff` = 上一 cycle 的）。
      若对不一致的输入直接判 `FAIL`，本闸门就会变成**假阴性机器**
      （同 `CORR-39b`：把最可能的正常情形判成违规）⇒ 必须 `N/A` + 说清原因。

    ★ **形式判据的边界（必须与判据一起读）**：它只验**署名**，
      **不验**「本 cycle 真的做了那条 DIR」—— 在提交/`handoff` 里出现标识符，
      不等于该工作真的发生。**完全的实质核验不可得**。故 `PASS` **不得**被引用为「已无跑偏」。
    """
    rows = _k29_rows(task_text)             # ★ 复用 K29 的 open/受阻口径，不另写一份
    doable = [(i, b) for (i, b) in rows if not b]
    dirs = [i for (i, _b) in doable if i and i.startswith("DIR-")]
    if not dirs:
        return R(NA, f"队列无可做 DIR-*（open {len(rows)} 项）", interp,
                 reason="没有**可做的** DIR 任务 ⇒ 无从要求署名（不是通过）")
    x = dirs[0]
    if commit_msg is None or handoff_text is None:
        return R(NA, f"顶部可做 DIR = {x}，但产出物读不到", interp,
                 reason="读不到 HEAD 提交信息或 handoff.md ⇒ 判据未计算（不得记 PASS）")
    h_first = next((ln for ln in handoff_text.splitlines() if ln.strip()), "")
    mh = _K30_CYCLE_RE.search(h_first or "")
    mc = _K30_CYCLE_RE.search(commit_msg or "")
    if not mh or not mc:
        return R(NA, f"顶部可做 DIR = {x}；cycle 号缺失", interp,
                 reason="handoff 首行或提交信息里没有 Cycle N ⇒ 无从判定两者同属一个 cycle")
    if mh.group(1) != mc.group(1):
        return R(NA, f"顶部可做 DIR = {x}；产出物不属同一 cycle", interp,
                 reason=f"handoff = Cycle {mh.group(1)}、HEAD 提交 = Cycle {mc.group(1)}")
    miss = []
    if x not in commit_msg:
        miss.append("HEAD 提交")
    if x not in handoff_text:
        miss.append("handoff")
    if not miss:
        return R(PASS, f"顶部可做 {x}：提交与 handoff 均署名（Cycle {mh.group(1)}）", interp)
    return R(FAIL, f"顶部可做 {x} 未在 {' + '.join(miss)} 中署名（Cycle {mh.group(1)}）", interp)


def k30():
    """`K30` 全局判据：顶部可做 DIR 必须在产出物（提交 + `handoff`）里署名。"""
    interp = ("执行核对：顶部有**可做** DIR 而上一产出循环的提交/handoff 无该标识 ⇒ 违规"
              "（形式判据：验署名不验真做，见 K30 边界）")
    p = _k28_task_md()                      # ★ 同一份路径解析
    if not p.is_file():
        return R(NA, f"无 {p}", interp,
                 reason="本宿主不持有 task.md（.pi/ 不入 git、不入包）⇒ 队列不可见")
    try:
        task_text = p.read_text(encoding="utf-8")
    except OSError:
        return R(NA, f"读不到 {p}", interp, reason="IO 失败")
    hp = _k30_handoff_md()
    try:
        handoff_text = hp.read_text(encoding="utf-8") if hp.is_file() else None
    except OSError:
        handoff_text = None
    return _k30_judge(task_text, _k30_head_msg(), handoff_text, interp)


def _k30_wiring():
    """`K30` 的接线：(`GLOBAL` 键, 清单是否标 ①自动化, ① 条目数)。"""
    auto = checklist_auto()
    return (tuple(sorted(GLOBAL)), bool(auto.get(30)), len(auto))


GLOBAL = {28: k28, 29: k29, 30: k30}


def _global_run():
    """跑全部**全局**纪律 ⇒ `([(k, R), …], {PASS:…, FAIL:…, NA:…})`。

    ★★ 单一实现：`--all` 的展示块与 `--priority` 的硬门**共用本函数**，
      避免两处各写一份累计逻辑而漂移（`P135-*` 的「两路口径必分叉」教训）。
    """
    lines, stat = [], {PASS: 0, FAIL: 0, NA: 0}
    for k in sorted(GLOBAL):
        r = GLOBAL[k]()
        stat[r.status] += 1
        lines.append((k, r))
    return lines, stat


# ---------------------------------------------------------------------------
# 从清单现读 ①自动化 集合（不硬编码，DEF-128-03）
# ---------------------------------------------------------------------------
def checklist_auto():
    """返回 {K号: 标题}，只取标了 `①自动化` 的条目。"""
    if not CHECKLIST.exists():
        return {}
    t = CHECKLIST.read_text(encoding="utf-8")
    hits = [(int(m.group(1)), m.start()) for m in re.finditer(r"^#{2,3} K(\d+) · ", t, re.M)]
    out = {}
    for i, (n, pos) in enumerate(hits):
        end = hits[i + 1][1] if i + 1 < len(hits) else len(t)
        blk = t[pos:end]
        m = re.search(r"\*\*检查\*\*\s*[：|]\s*([^\n]*)", blk)
        chk = m.group(1) if m else ""
        if "①" in chk:
            title = re.search(r"^#{2,3} K\d+ · ([^\n]*)", blk, re.M).group(1)
            out[n] = title
    return out


# ---------------------------------------------------------------------------
# 自测：合成样本，每条例律造一个「该红」的夹具，证明谓词非空转
# ---------------------------------------------------------------------------
def selftest():
    import tempfile
    import os

    cases = []  # (K, label, expect, card_md, {py_name: py_src})

    cases.append((5, "具名 H1-alt 却无备择枚举", FAIL,
                  "## §1\n`H1` 被否证 ⟺ `H1-alt` 不成立。\n", {}))
    cases.append((5, "具名 H1-alt 且给了参数范围", PASS,
                  "## §1\n`H1-alt` 的备择族与参数范围见下。\n", {}))
    cases.append((5, "完全不提 -alt", NA, "## §1\n`H1` 被否证。\n", {}))

    cases.append((7, "冻结表里裸实测浮点", FAIL,
                  "## §3 判据与冻结阈值\n| 量 | 值 |\n|---|---|\n| `r` | `0.8589` |\n", {}))
    cases.append((7, "冻结表里实测浮点标了派生", PASS,
                  "## §3 判据与冻结阈值\n| 量 | 值 |\n|---|---|\n| `r` | `0.8589`（派生） |\n", {}))
    cases.append((7, "实测浮点标了机器算", PASS,
                  "## §3 判据与冻结阈值\n| 量 | 值 |\n|---|---|\n| `r` | `-0.600000`（机器算） |\n", {}))
    cases.append((7, "惯例阈值 0.05 不算实测浮点", PASS,
                  "## §3 判据与冻结阈值\n| 量 | 值 |\n|---|---|\n| `ALPHA` | `0.05` |\n", {}))
    cases.append((7, "无冻结小节", NA, "## §1\n正文。\n", {}))

    cases.append((8, "要求浮点逐位相等", FAIL,
                  "## §1\n浮点必须逐位相等。\n", {}))
    cases.append((8, "整数逐位相等", PASS,
                  "## §1\n整数必须逐位相等。\n", {}))
    # ★★ P135-92：以下 2 条补的是**实测出来的语料不可见缺口**（把实现放宽一格后
    #   `--all` 与 `--selftest` **双双逐字节不变**，即无任何机械手段会变红）。
    #   ① 既有「整数逐位相等」那条是**弱夹具**：它是单句、**不含任何浮点**，所以即使
    #      删掉 `整数|有理数|Fraction` 排除，`浮点|\d+\.\d+` 那一步照样把它滤掉 ⇒
    #      该条**无论如何都过**（实测：删排除后 selftest 仍 159/0）。
    #      本夹具补上「整数 + 同句出现浮点」这个形状，排除一被删就立刻变红。
    cases.append((8, "整数逐位相等但同句出现浮点(整数仍不计)", PASS,
                  "## §1\n整数（不是浮点 `0.5`）必须逐位相等。\n", {}))
    #   ② 「修订记录小节整体不计」原先**没有任何夹具表达该形状**（既有 k08 夹具都是单句卡，
    #      没有 `## 修订记录` 标题）。本夹具专造那种形状，且句内**不含**更正词表里的任何词
    #      （否则会被另一条排除挡住、测不到本条款）。
    cases.append((8, "修订记录小节里的逐位相等(整体不计)", PASS,
                  "## 修订记录\nrev 2.0 起要求浮点必须逐位相等，无例外。\n", {}))

    cases.append((12, "模块级大写数值常量", FAIL, "## §1\nx\n",
                  {"a.py": "SEEDS = [1, 2, 3, 4, 5, 6]\n"}))
    cases.append((12, "纯字符串列表（列名）", PASS, "## §1\nx\n",
                  {"a.py": 'KEYS = ["a", "b", "c", "d", "e", "f"]\n'}))

    cases.append((14, "扫源码行却未 import ast", FAIL, "## §1\nx\n",
                  {"precheck1.py": ('src = open("m.py").read()\n'
                                    'w = [ln.strip() for ln in src.splitlines()'
                                    ' if "open(" in ln]\n')}))
    cases.append((14, "扫源码且 import ast", PASS, "## §1\nx\n",
                  {"precheck1.py": ('import ast\nsrc = open("m.py").read()\n'
                                    'w = [ln for ln in src.splitlines() if "open(" in ln]\n')}))
    cases.append((14, "只算 md5，不扫源码", NA, "## §1\nx\n",
                  {"precheck1.py": 'import hashlib\nh=hashlib.md5(open("m","rb").read())\n'}))
    # ★★ P135-92：「读卡片 `.md` 不算扫源码」这一条**原先没有夹具**（实测：把 `.md` 加进
    #   `_K14_SRC_SUFFIX` 后 `--all` 与 `--selftest` 双双不变）。而它正是 `dir42` 的真实缺陷形状
    #   （`P135-68` 记：`card.splitlines()` 被误判为扫源码）。★ 该脚本**不** `import ast`:
    #   一旦口径放宽到 `.md`，它就会从 `N/A` 变成 `FAIL` ⇒ 本夹具随之变红。
    cases.append((14, "读卡片 .md 做行扫描(不算扫源码)", NA, "## §1\nx\n",
                  {"precheck1.py": ('s = open("card.md").read()\n'
                                    'w = [ln for ln in s.splitlines() if "x" in ln]\n')}))

    cases.append((15, "写了不得打印但无 S 编号", FAIL,
                  "## §6 阶段纪律\nprecheck 不得打印判据读数。\n", {}))
    cases.append((15, "写了不得打印且点名 S9", PASS,
                  "## §6 阶段纪律\nprecheck 不得打印判据读数，由 `S9` 执行。\n", {}))
    # ★★ `P133-4`（Cycle 253）：`K15` 的**假 `N/A`** —— markdown 强调把「不得」与「打印」**劈开**。
    #   下面的夹具在**旧实现**（无去强调）上会得到 `N/A`，与新期望值不同 ⇒ 真踩在改动上。
    #   ① 核心缺陷：`**不得**打印`（`DIR-130` 的原样写法；旧实现命中 0 ⇒ 静默 N/A）
    cases.append((15, "**不得**打印（强调夹在词间）", FAIL,
                  "## §6\n**不得**打印属于判据的**聚合读数**。\n", {}))
    #   ② 反引号同理（`不得`输出）—— 证明抹掉的是**标记**而不是只认星号
    cases.append((15, "`不得`输出（反引号夹在词间）", FAIL,
                  "## §6\n`不得`输出判决行。\n", {}))
    #   ③ 单星号强调（`*不得*`）—— 三段强调写法都覆盖
    cases.append((15, "*不得*打印（单星号）", FAIL,
                  "## §6\n*不得*打印 C2/C3。\n", {}))
    #   ④ **防矫枉过正**：去强调后仍须能判 PASS（S 编号在**同一节**内）
    cases.append((15, "**不得**打印且同节点名 S9", PASS,
                  "## §6\n**不得**打印 `C2`/`C3`。\n本节由 `S9` 机械执行。\n", {}))
    #   ⑤ **防漏判**：强调与 S 编号**都在同一行**
    cases.append((15, "**不得**打印且同行点名 S9", PASS,
                  "## §6\n**不得**打印判决行（`S9`）。\n", {}))
    #   ⑥ ★★ `P133-7`（Cycle 254）**裁定的机械钉子**：纪律写在 `§6`，而 `S9` 只出现在**别的节**
    #      ⇒ 现行**小节级**判 `FAIL`。★ 若日后有人把 `k15` 改成**卡级**（整张卡任一 `S\d+` 即算守住），
    #      本夹具会由 `FAIL` 变 `PASS` ⇒ **测试立刻变红**，裁定不会被静默推翻。
    cases.append((15, "纪律在某节、S 只在他节（P133-7 裁定仍 FAIL）", FAIL,
                  "## §5 Stage A\n| `S9` | 阶段纪律：precheck 不得含判据读数 |\n"
                  "\n## §6 工作例\n**不得**打印聚合读数。\n", {}))

    cases.append((18, "继承受限求解器但不打印夹紧", FAIL,
                  "## §2\n本卡继承带定义域限制的求解器，夹紧须报。\n", {"a.py": "x = 1\n"}))
    cases.append((18, "继承受限求解器且打印夹紧", PASS,
                  "## §2\n本卡继承带定义域限制的求解器，夹紧须报。\n",
                  {"a.py": 'print("夹紧次数 =", n)\n'}))
    cases.append((18, "夹紧层是测量端点定义（非求解器）", NA,
                  "## §2\n`û_s=0` 的夹紧层算作 `û_s<1`。\n", {"a.py": "x = 1\n"}))

    cases.append((19, "含 TODO", FAIL, "## §1\nx\n", {"a.py": "x = 1  # TODO 填\n"}))
    cases.append((19, "干净", PASS, "## §1\nx\n", {"a.py": "x = 1\n"}))

    cases.append((21, "probe 落在 dir 根", FAIL, "## §1\nx\n", {"probe_x.py": "x=1\n"}))
    cases.append((21, "无 probe", PASS, "## §1\nx\n", {"mech1.py": "x=1\n"}))

    cases.append((22, "用 α 但 VERDICT 缺三词", FAIL,
                  "## §3\n判据取 α=0.05。\n", {}))
    cases.append((22, "不用 α", NA, "## §3\n穷举全部结构。\n", {}))
    # ★★ `P133-3`（Cycle 252）：K22 适用门的**假阳性/假阴性**夹具。
    #   第 6 元 = 显式 VERDICT 文本（本块新增的机制：否则 NA 一律无 VERDICT，
    #   两个 NA 原因就分不开了 —— 旧夹具只能表达「卡里没 α」这一种 N/A）。
    #   ① 架构符号：LaTeX `$\alpha$`（= 「写入映射与门控」的参数），不是显著性
    cases.append((22, "架构符号 $\\alpha$ 不是显著性", NA,
                  "## §1\n判据权威：`SGMN_v2.4_架构设计.md` §7.2 第 1 行\n"
                  "> 「写入映射与门控」（$\\alpha$ 的产生规则 / 内容选择收益）\n",
                  {}, "本卡穷举全部 112 个结构。"))
    # ★★ P135-92：「先抹掉 LaTeX 的 `\\alpha`」这一条**原先没有可绑定夹具**。上一条看似在测它，
    #   实际并非：那段文本既不构成 α 赋值、也不构成 p 比较，所以抹不抹除都返回 `NA` ——
    #   它 **pass for the wrong reason**（实测：删掉 `_LATEX_ALPHA.sub` 后 selftest 仍 159/0）。
    #   本夹具换成**带赋值**的形式：抹除后只剩 `  = 0.03` 
    #   ⇒ 赋值匹配失败 ⇒ `N/A`；若不抹除，`alpha = 0.03` 命中且值在 (0,0.5) 内，
    #   再加上判决书三词齐 ⇒ 会变成 `PASS` ⇒ 本夹具变红。
    cases.append((22, "LaTeX 命令的赋值形 alpha = 0.03 不是显著性", NA,
                  "## §1\n门控参数 \\alpha = 0.03 由装置给定。\n",
                  {}, "size α 不可采用。本卡穷举全部结构。"))

    #   ② 写规则里的 α：`G = α(Wk−v)kᵀ + λW`，α 是写入率
    cases.append((22, "写规则里的 α=1.0 不是显著性", NA,
                  "## §2\n装置：`G = α(Wk−v)kᵀ + λW`，参数 `η=0.2, λ=0.05, α=1.0`。\n",
                  {}, "逐位复现 `R1_grad.py`。"))
    #   ③ `α=0` 是 decay 控制臂（写率置零），不是 α 水平
    cases.append((22, "α=0 控制臂不是显著性", NA,
                  "## §2\n`decay` 臂：`G = 0·(Wk−v)kᵀ + λW`（`α=0`，同样步数）。\n",
                  {}, "隔离 §5.5 的衰减项。"))
    #   ④ 大写 `ALPHA, LAM = 1.0, 0.05` —— 装置参数（**回归守卫**：旧门也判 N/A）
    cases.append((22, "ALPHA, LAM 装置参数不是显著性", NA,
                  "## §2\n`SGMNStack(model, MOUNT, d, d, R, ALPHA, LAM, 0.01, ...)`\n",
                  {}, "写入规则逐字不动。"))
    #   ⑤ 真显著性：`α = 0.05` 且判据以 p 为门 ⇒ 本条必须仍判 FAIL（防**矫枉过正**）
    cases.append((22, "真显著性 α=0.05 仍须判 FAIL", FAIL,
                  "## §3\n检验：精确置换（枚举 `9! = 362880`），单侧，`α = 0.05`。\n",
                  {}, "J126-2：ρ=-0.6，p=0.053999 > 0.05 ⇒ 未拒绝。"))
    #   ⑥ **假阴性**回归：旧门只认 `p<0`、不认 `≤` ⇒ `p ≤ 0.0012` 被静默判 N/A
    #      （实测对应 `DIR-112`；这是与 `K15` 同物种的静默失效）
    cases.append((22, "p ≤ 具体水平（旧门漏判）", FAIL,
                  "## §3\n两个量同时成立 ⇒ 联合 `p ≤ 0.0012`。\n",
                  {}, "联合 p 值已算。"))

    # ★★ `P133-3` **可证伪性见证**（`DEF-129-01`）：用**旧实现**的适用门跑同一段文本，
    #   证明上面的夹具真的踩在改动上，而不是“新旧都这么判”。旧门原文 = `P133-3` 之前的两行。
    _old_gate = lambda t: (bool(re.search(r"\bα\b|alpha", t))
                           or bool(re.search(r"p\s*<\s*0", t)))
    #   ★★ `P133-4`：`K15` 的**旧实现**（无去强调）—— 用来证明 K15 的强调夹具真踩在差异上。
    _old_k15 = lambda t: bool(re.search(r"不得打印|不得输出|禁止打印", t))
    _new_k15 = lambda t: bool(re.search(r"不得打印|不得输出|禁止打印", _de_emph(t)))
    #   每条 = (标签, 文本, 旧实现, 新实现)；两者**必须不同**，否则夹具未踩在差异上。
    _wit = [
        ("架构符号 $\\alpha$", "（$\\alpha$ 的产生规则）", _old_gate, _uses_sig_alpha),
        ("写规则 α=1.0", "`G = α(Wk−v)kᵀ + λW`，`α=1.0`", _old_gate, _uses_sig_alpha),
        ("α=0 控制臂", "`α=0`，同样步数", _old_gate, _uses_sig_alpha),
        ("p ≤ 0.0012", "联合 `p ≤ 0.0012`", _old_gate, _uses_sig_alpha),
        ("K15 **不得**打印", "**不得**打印聚合读数。", _old_k15, _new_k15),
        ("K15 `不得`输出", "`不得`输出判决行。", _old_k15, _new_k15),
        ("K15 *不得*打印", "*不得*打印 C2/C3。", _old_k15, _new_k15),
    ]

    cases.append((24, "长 CJK 双引号单行串", FAIL, "## §1\nx\n",
                  {"a.py": 'print("这是一段刻意写得很长的中文提示信息用来越过六十个字符的阈值因此它必须被判定为违规并且还需要继续补充中文内容才能稳稳超过六十个字符的界限才行")\n'}))
    cases.append((24, "三引号文档字符串", PASS, "## §1\nx\n",
                  {"a.py": 'def f():\n    """这是一段很长很长的中文文档字符串用来确认三引号不被计入违规六十字符以上"""\n'}))
    # ★★ P134-1：隐式拼接（`"段一" "段二"`）原先是**漏判**的逃逸路径 ——
    #   两个都不到 60 字符的 token 各自过不了阈值。以下每条期望值都**实测**过（非手算）。
    _A, _B = "段" * 34, "乙" * 34          # 各 34 字 → 单条不过阈值、合并 68 过
    _a, _b = "短" * 20, "少" * 20          # 各 20 字 → 合并 40 仍不过
    cases.append((24, "隐式拼接两段(34+34)合并越线", FAIL, "## §1\nx\n",
                  {"a.py": f'x = "{_A}" "{_B}"\n'}))
    cases.append((24, "隐式拼接两段(20+20)合并未越线", PASS, "## §1\nx\n",
                  {"a.py": f'x = "{_a}" "{_b}"\n'}))
    cases.append((24, "括号内跨行拼接(34+34)", FAIL, "## §1\nx\n",
                  {"a.py": f'x = ("{_A}"\n     "{_B}")\n'}))
    cases.append((24, "括号内跨行拼接(20+20)未越线", PASS, "## §1\nx\n",
                  {"a.py": f'x = ("{_a}"\n     "{_b}")\n'}))
    cases.append((24, "三条拼接(24*3)", FAIL, "## §1\nx\n",
                  {"a.py": f'z = ("{"三"*24}"\n     "{"四"*24}"\n     "{"五"*24}")\n'}))
    # ★ 反向守卫：**两条相邻的裸字符串语句**不得被当成拼接（`NEWLINE` 必须断开 run）。
    #   ★ 初版夹具写成 `x = ".."\ny = ".."`，中间隔着 `y` 与 `=` ⇒ 无论 NEWLINE 是否算连接符
    #   都不会连成一段，**测不到该性质**（变异 M2 因此假绿）。现改为两条**裸**字符串语句。
    cases.append((24, "两条相邻裸字符串语句不得并成拼接", PASS, "## §1\nx\n",
                  {"a.py": f'"{_A}"\n"{_B}"\n'}))
    # ★★ `P134-2` 规则 ③：`f"…"` / `r"…"` 等**带前缀**的双引号字面量原先是结构性盲区
    #   （py3.12+ 的 `f"…"` 根本不是 `STRING` token）。口径：**引号内文本** >= 58。
    _T = "报" * 60                         # 60 字文本（>= 58）
    cases.append((24, "f-string 文本长(60)", FAIL, "## §1\nx\n",
                  {"a.py": f'print(f"{_T}")\n'}))
    # ★★ **关键回归守卫**：源码长但**文本短**（插值密集）**不得**判违规。
    #   若把尺子误换成「整段源码长度」，本条必红；而历史全量扫会有 **1781 处 / 95 张卡**误报
    #   —— 那会把 K24 变成「几乎所有卡都 FAIL」，规则随即失去分辨力。
    _iv = "".join("{" + f"v{i}" + "}" for i in range(12))   # {v0}..{v11} 每个 4 字符
    _dense = 'f"' + "甲乙丙丁戊己庚辛壬癸子丑" + _iv + '"'      # 文本 12 字、源码 62 字符
    assert len(_dense) >= 60 and 12 < _K24_TEXT_MIN, (len(_dense), 12)
    cases.append((24, "f-string 源码长但文本短(插值密集)", PASS, "## §1\nx\n",
                  {"a.py": "".join(f"v{i} = {i}\n" for i in range(12)) + f"print({_dense})\n"}))
    cases.append((24, "三引号 f-string 长文本", PASS, "## §1\nx\n",
                  {"a.py": 'def f():\n    return f"""' + "长" * 60 + '"""\n'}))
    cases.append((24, "r-string 文本长(60)", FAIL, "## §1\nx\n",
                  {"a.py": f'p = r"{_T}"\n'}))
    cases.append((24, "r-string 文本短", PASS, "## §1\nx\n",
                  {"a.py": 'p = r"' + "短" * 20 + '"\n'}))
    # ★★ `P134-2` 兜底：`tokenize` 失败的文件原先**整份跳过** ⇒ 未闭合括号即可免检
    #   （★ 实测 `def f(:` 亦抛 `TokenError: unexpected EOF in multi-line statement`）。
    cases.append((24, "tokenize 失败文件：兜底抓到长串", FAIL, "## §1\nx\n",
                  {"a.py": f'x = ("{_T}"\n'}))
    #   ★★ 同理：初版只写未终止三引号（`y = """…`），**行内没有闭口引号对**
    #   ⇒ 无论有无护栏，正则都匹配不到，变异**测不出来**。现让同一行既有 `"""` 又有一对
    #   闭口长 CJK 串（括号不闭合使 tokenize 失败）⇒ 无护栏则误报、有护栏才 PASS。
    cases.append((24, "tokenize 失败文件：三引号行不误报", PASS, "## §1\nx\n",
                  {"a.py": 'x = ("""abc""", "' + "长" * 60 + '"\n'}))
    # ★★ `P134-2` **含前缀/f 式的隐式拼接**：这是本轮 25 张翻转里**占 19 张**的那条分支
    #   （初版没有夹具，变异 M-f 因此测不出来 —— 又一类「夹具没踩在性质上」）。
    #   口径：各段**文本**长度累加（f 式只算散文），>= 58 即违规。
    _A3, _B3 = "段" * 30, "乙" * 30
    cases.append((24, "含前缀拼接越线(30+f+30)", FAIL, "## §1\nx\n",
                  {"a.py": "v = 1\n" + f'x = "{_A3}" f"{{v}}" "{_B3}"\n'}))
    cases.append((24, "含前缀拼接未越线(20+f+20)", PASS, "## §1\nx\n",
                  {"a.py": "v = 1\n" + f'x = "{"段" * 20}" f"{{v}}" "{"乙" * 20}"\n'}))

    # ★★ `P134-2` **格式说明不算散文**（`{}` 计数器）：本条的散文 < 58，但若把 `:.6f` 之类
    #   算进文本就越线 —— 这正是 `dir51/calib51.py:161` 的真实形状（该行中文仅 6 字）。
    #   去掉 `field` 计数器 ⇒ 本条必红（变异 M-d）。
    #   ★★ 夹具必须**跨阈值**才检验得到变异：取散文 50 字、格式说明 3×`+.6f`=12 字
    #   ⇒ 散文 50 < 58 而「散文+说明」62 >= 58。若散文远低于阈值（初版只 13 字），
    #   去掉计数器后仍不越线，变异**测不出来**（与上一轮 M2 同一类错误）。
    _pn, _nspec = 50, 12
    assert _pn < _K24_TEXT_MIN <= _pn + _nspec, (_pn, _nspec)
    _spec = ('print(f"' + "测" * _pn + '{a:+.6f}{b:+.6f}{c:+.6f}")\n'
             "a = b = c = 0.0\n")
    cases.append((24, "f-string 格式说明不计入散文(50/62)", PASS, "## §1\nx\n", {"a.py": _spec}))


    ok = bad = 0
    with tempfile.TemporaryDirectory() as td:
        troot = pathlib.Path(td)
        for i, case in enumerate(cases):
            k, label, expect, md, pys = case[:5]
            v_override = case[5] if len(case) > 5 else None
            num = 900 + i
            cdir = troot / "revolve" / f"DIR-{num}"
            ddir = troot / f"dir{num}"
            cdir.mkdir(parents=True)
            ddir.mkdir(parents=True)
            (cdir / f"DIRECTION_rev{num}_v10.md").write_text(md, encoding="utf-8")
            if v_override is not None:
                (cdir / "VERDICT.md").write_text(v_override, encoding="utf-8")
            elif k == 22 and expect == PASS:
                (cdir / "VERDICT.md").write_text("size α 不可采用", encoding="utf-8")
            elif k == 22 and expect == FAIL:
                # ★ 有 VERDICT、且判据确实用了 α，但判决书三个词缺两个 ⇒ 真 FAIL
                (cdir / "VERDICT.md").write_text("α=0.05 的判据已算。", encoding="utf-8")
            for name, src in pys.items():
                (ddir / name).write_text(src, encoding="utf-8")
            global REVOLVE, ROOT
            old = (REVOLVE, ROOT)
            REVOLVE, ROOT = troot / "revolve", troot
            try:
                got = REGISTRY[k](Ctx(num)).status
            finally:
                REVOLVE, ROOT = old
            mark = "✓" if got == expect else "✗"
            if got == expect:
                ok += 1
            else:
                bad += 1
            print(f"  {mark} K{k:<2} {label:<28} 期望 {expect:<4} 实得 {got}")

        # ★★ `P133-3` 可证伪性见证：旧门与新门在上述文本上**必须不同**。
        #   若两者一致 ⇒ 夹具没踩在差异上（变异**测不出来**），此处红 = 夹具无效。
        for _lbl, _txt, _ofn, _nfn in _wit:
            _o, _n = _ofn(_txt), _nfn(_txt)
            _ok = (_o != _n)
            ok, bad = (ok + 1, bad) if _ok else (ok, bad + 1)
            print(f"  {'✓' if _ok else '✗'} 见证 {_lbl:<16} 旧门={_o} 新门={_n}"
                  + ("  ⇒ 夹具踩在差异上" if _ok else "  ⇒ 夹具**未**踩在差异上"))
    # ★★★ `P133-8`：守卫的**覆盖度**（`S*` 存在 ≠ `S*` 够用）。
    #   ★ 这 4 条用**合成样本**钉**工具**的正确性；**实况**由 `--probe-guard-coverage` 报告
    #     （实况会随 `DIR-130` 被修好而变 ⇒ 不能写成夹具，否则修好即报红）。
    ok8 = bad8 = 0
    with tempfile.TemporaryDirectory() as td8:
        t8 = pathlib.Path(td8)

        # ① 词表判据**必然**漏掉语义集合里不含词表 token 的形式 ⇒ 「有守卫」≠「够用」可被检出
        _src8 = t8 / "synthetic_guard.py"
        _src8.write_text('FORB = ("a =", "b =")\n', encoding="utf-8")
        _f8 = _forbidden_from_source(_src8, "FORB")
        _forms8 = ("a = 1", "a=1", "n_pos = 12345")
        _hit8 = [f for f in _forms8 if any(w in f for w in _f8)]
        _ok8 = (len(_f8) == 2 and len(_hit8) == 1)
        ok8, bad8 = (ok8 + 1, bad8) if _ok8 else (ok8, bad8 + 1)
        print(f"  {'✓' if _ok8 else '✗'} P133-8-1 词表判据漏掉不含词表 token 的语义形式"
              f"  命中 {len(_hit8)}/{len(_forms8)}")

        # ② 带身份载体：**形式无关**地拦下全部 6 条被禁形式（remedy 可被检出）
        _res8 = _tagged_forms_rendered()
        _blk8 = sum(1 for _, o, _ in _res8 if o)
        _ok8 = (_blk8 == len(GUARD_FORMS_DIR130) == 6)
        ok8, bad8 = (ok8 + 1, bad8) if _ok8 else (ok8, bad8 + 1)
        print(f"  {'✓' if _ok8 else '✗'} P133-8-2 带身份载体拦下被禁形式 {_blk8}/6")

        # ③ 循环见证检测：以禁用词表为迭代源造见证 ⇒ 必须被检出
        _src8b = t8 / "synthetic_circ.py"
        _src8b.write_text(
            'FORB = ("x", "y")\n'
            'def t1():\n'
            '    hits = {w: det("a" + w) for w in FORB}\n'
            '    return (True, str(hits))\n'
            'def t2():\n'
            '    return (True, "unrelated")\n', encoding="utf-8")
        _c8 = _circular_witness(_src8b, "FORB")
        _ok8 = (_c8 == [("t1", "comprehension")])
        ok8, bad8 = (ok8 + 1, bad8) if _ok8 else (ok8, bad8 + 1)
        print(f"  {'✓' if _ok8 else '✗'} P133-8-3 检出循环见证 {_c8}")

        # ④ 循环见证检测**不得**误伤非循环的自测（防矫枉过正）
        _src8c = t8 / "synthetic_clean.py"
        _src8c.write_text(
            'FORB = ("x", "y")\n'
            'def t1():\n'
            '    return (True, "clean" + str(FORB))\n', encoding="utf-8")
        _c8b = _circular_witness(_src8c, "FORB")
        _ok8 = (_c8b == [])
        ok8, bad8 = (ok8 + 1, bad8) if _ok8 else (ok8, bad8 + 1)
        print(f"  {'✓' if _ok8 else '✗'} P133-8-4 非循环自测不误报 {_c8b}")

    ok += ok8
    bad += bad8

    # ★★★ `P133-10`：普查探针的**检测器**正确性。
    #   ★★ 见证集**手工书写**、**不由量词表/禁止语表反推** —— 否则重演 `P133-8` §二
    #      的「自证循环」（见证 = 被测判据 ⇒ 只证明「检测器非空转」）。
    #   ★ 夹具钉的是**工具**的行为；**实况**（哪条纪律是语义型）由普查 + 人工标注承担。
    ok10 = bad10 = 0

    def _t10(label, ok_, info=""):
        nonlocal ok10, bad10
        ok10, bad10 = (ok10 + 1, bad10) if ok_ else (ok10, bad10 + 1)
        print(f"  {'✓' if ok_ else '✗'} P133-10 {label} {info}")

    # ① 真命中：来源界定 + 全称量词（`K16` 的原句形态）
    _h = _sem_hit("**`precheck` 阶段不得打印属于 `formal` 的任何判据读数**")
    _t10("-1 命中「任何判据读数」（来源+全称）",
         bool(_h) and _h[0] == "任何" and "SRC" in _h[2] and "CLS" in _h[2], f"{_h}")

    # ② **假阳性防护**：本库的「逐」多是「逐位/逐字」复合词，**不是**全称量词
    _h = _sem_hit("冻结卡里不得要求浮点逐位相等")
    _t10("-2 「逐位相等」**不**命中（逐位≠量词）", _h is None, f"{_h}")

    # ③ **假阳性防护**：「均值」里的「均」是**名词的一部分**，不是量词
    _h = _sem_hit("禁止只对 5 张图的均值做一次 3se")
    _t10("-3 「均值」里的「均」**不**命中", _h is None, f"{_h}")

    # ④ **假阳性防护**：有量词、无禁止语 ⇒ 不是「禁止语句」
    _h = _sem_hit("任何判据读数都要在 VERDICT 里报告")
    _t10("-4 无禁止语**不**命中", _h is None, f"{_h}")

    # ⑤ **假阳性防护**：有禁止语、无量词 ⇒ 不是「全称型禁止语句」
    _h = _sem_hit("不得打印 `C2` 读数")
    _t10("-5 无量词**不**命中", _h is None, f"{_h}")

    # ⑥ 聚合层级（`DIR-130` 的「跨读数的聚合」物种）
    _h = _sem_hit("禁止输出一切跨读数的聚合")
    _t10("-6 命中「一切跨读数的聚合」（聚合层级）",
         bool(_h) and _h[0] == "一切" and "AGG" in _h[2], f"{_h}")

    # ⑦ markdown 强调把词劈开 ⇒ 仍须命中（`P133-4` 同物种：`N/A` 静默失效）
    _h = _sem_hit("**不得**打印**任何** `C2` 读数")
    _t10("-7 强调劈开仍命中（`P133-4` 同物种）",
         bool(_h) and _h[0] == "任何", f"{_h}")

    # ⑧ ★★★ **符号二义抓不到**（`K22` 的 `α`）：无全称量词 ⇒ 量词普查漏掉它
    #     ⇒ 证明第五段（符号扫描）**不可删**。
    _alpha_line = "判决表必须显式含「若 size(判据) > α + 容差 ⇒ 记不可采用」"
    _h = _sem_hit(_alpha_line)
    _t10("-8 符号二义**抓不到** ⇒ 符号扫描不可删",
         _h is None and "α" in re.findall(r"[α-ωΑ-Ω]", _de_emph(_alpha_line)), f"{_h}")

    # ⑨ `LIT`（显式 token 列举）**只能在原行**判 —— 去强调后反引号已抹掉
    #     （实测踩过：在去强调后的行上判 `LIT` 恒为 0）
    _h = _sem_hit("不得含**任何** `C2`/`C3` 读数")
    _t10("-9 `LIT`（`C2`/`C3` 列举）被认出",
         bool(_h) and _h[0] == "任何" and "LIT" in _h[2], f"{_h}")

    # ⑩ 被量化对象的短语：两侧都要抽（对象可能在量词**前**）
    _lo, _ri = _object_phrase("Stage A 守卫断言冻结任一阻断项失败",
                               _de_emph("Stage A 守卫断言冻结任一阻断项失败").find("任一"))
    _t10("-10 对象短语两侧抽出",
         "断言" in _lo and "失败" in _ri, f"左={_lo!r} 右={_ri!r}")

    # ⑪ ★★★ **完备性夹具**：本普查的三个**指定候选**必须**全部**被机械普查抓到。
    #     （`K15` 的「每处纪律」= 出现位置量词；`K16` 的「任何判据读数」= 来源+全称；
    #       `K22` 的 `α` = 符号二义 ⇒ **抓不到** ⇒ 由第五段符号扫描负责。）
    #     ★ 这条夹具的作用：**量词表再漏一族，三个候选里就有一个抓不到** ⇒ 立刻报红。
    _k15 = "每处 `不得打印` / `不得输出` 都必须有一条 `S\\d+` 断言**执行**它"
    _h = _sem_hit(_k15)
    _t10("-11 `K15` 的「每处」被量词表抓到",
         bool(_h) and _h[0] == "每处", f"{_h}")

    # ⑫ ★ 三个指定候选里，`K22` 的 `α` **必须**由**第五段符号扫描**抓到
    #     （而**不是**由量词普查抓到 —— 否则两个机制会互相顶替、掩盖漏检）。
    _alpha_blocks = [b for b in _checklist_blocks() if "α" in _de_emph(b[2])]
    _t10("-12 `K22` 的 `α` 由**符号扫描**抓到（量词普查抓不到它）",
         bool(_alpha_blocks) and all(_sem_hit(b[2]) is None or "SYM" not in _sem_hit(b[2])[2]
                                     for b in _alpha_blocks if b[0] == 22),
         f"K 条目 {sorted({b[0] for b in _alpha_blocks})}")

    # ⑬ ★★★ **已知正例夹具**：`DIR-130` `v1.3` 的「包括但不限于 …」式**开放列举**
    #     —— 这条**已知欠定义**（`P133-8` 实测：`v1.2` 的「及其任一中间聚合」不可执行）。
    #     ★ 该卡已**冻结**（`v1.3` 是终版）⇒ 可以写成夹具（不像 `--probe-guard-coverage`
    #       的实况那样会随修复而变 ⇒ 那里**不能**写夹具）。
    _d130 = cc_path = ROOT / "revolve" / "DIR-130" / "DIRECTION_rev130_v13.md"
    if _d130.exists():
        _ln130 = [l for l in _d130.read_text(encoding="utf-8").splitlines()
                  if "包括但不限于" in l]
        _h = _sem_hit(_ln130[0]) if _ln130 else None
        _t10("-13 `DIR-130` 的「包括但不限于」被认出（已知正例）",
             bool(_h) and _h[0] == "一切" and "AGG" in _h[2], f"{_h}")
    else:
        _t10("-13 `DIR-130` 的「包括但不限于」被认出（已知正例）", False, "缺 v1.3 卡片")

    ok += ok10
    bad += bad10

    # ------------------------------------------------------------------
    # ★ `P133-15`（Cycle 259）`K26` 探针夹具：8 条，**全部纯字符串**（不落盘）。
    #   目的：让「实测 ≠ 声明」可**证伪** —— 若 `_k26_state` 读了 `*_decl`，
    #   夹具 `-K26-9` 必红。
    # ------------------------------------------------------------------
    ok15 = bad15 = 0

    def _t15(label, got, expect):
        nonlocal ok15, bad15
        _ok = (got == expect)
        ok15, bad15 = (ok15 + 1, bad15) if _ok else (ok15, bad15 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<44} 期望 {expect!r} 实得 {got!r}")

    _MOD3 = 'FORB = ["聚合", "中间", "合并"]\n'
    _t15("-K26-1 模块级 3 项字符串表 ⇒ 1 个词表",
         _k26_ast_lit_lists(_MOD3), 1)
    _t15("-K26-2 只有 2 项 ⇒ 0（阈值 min_len=3，参数表不算词表）",
         _k26_ast_lit_lists('PAIR = ("a", "b")\n'), 0)
    _t15("-K26-3 3 项但非字符串 ⇒ 0（数字/flag 表不是禁止集）",
         _k26_ast_lit_lists('XS = [1, 2, 3]\n'), 0)
    _t15("-K26-4 3 项字符串但在**函数体内** ⇒ 0（判据词表必须模块级冻结）",
         _k26_ast_lit_lists('def f():\n    L = ["a", "b", "c"]\n    return L\n'), 0)
    _t15("-K26-5 载体类 + 审计函数都被认出",
         _k26_ast_carriers('class Agg:\n    pass\ndef s10_number_audit(x):\n    return True\n'),
         (["Agg"], ["s10_number_audit"]))

    _py_ok = [("x.py", _MOD3 + 'class Agg:\n    pass\n')]
    _n = _k26_nets("`S9` 禁用词 表 + 形式无关 + 源头 让被禁量不可打印", _py_ok)
    _t15("-K26-6 声明齐 + 实测齐 ⇒ 四个布尔全 True",
         (_n["lit_meas"], _n["lit_decl"], _n["free_meas"], _n["free_decl"]),
         (True, True, True, True))
    _n2 = _k26_nets("白名单 定义如下（未提任何 S 号守卫）", [])
    _t15("-K26-7 只说「白名单」而无 `S\\d+` ⇒ 字面(声) False（防当标点用）",
         _n2["lit_decl"], False)
    _n3 = _k26_nets("本纪律形式无关（但没说从哪一步掐断）", [])
    _t15("-K26-8 只说「形式无关」而无源头动作 ⇒ 形式无关(声) False",
         _n3["free_decl"], False)

    # ★★★ 本探针的**核心**可证伪点：只会声明、没有实测 ⇒ 必须判「零道」
    _only_decl = {"lit_meas": False, "lit_decl": True,
                  "free_meas": False, "free_decl": True}
    _t15("-K26-9 ★只会声明、零实测 ⇒ ZERO（**不得**判 TWO）",
         _k26_state(_only_decl, False, False), ("ZERO", "★★零道（实测）⇒ **未配网**"))
    _both = {"lit_meas": True, "lit_decl": False, "free_meas": True, "free_decl": False}
    _t15("-K26-10 两道实测齐（即使零声明）⇒ TWO",
         _k26_state(_both, False, False)[0], "TWO")
    _t15("-K26-11 只有字面实测 ⇒ ONE（只有一道字面网 = 未配网）",
         _k26_state({"lit_meas": True, "lit_decl": True,
                     "free_meas": False, "free_decl": True}, False, False)[0], "ONE")
    _t15("-K26-12 明示不可枚举 + 理由 ⇒ NONENUM（压过一切网读数）",
         _k26_state(_both, True, True)[0], "NONENUM")
    _t15("-K26-13 明示不可枚举但**无理由** ⇒ 不算合法出口（步骤 3 要求写明为什么）",
         _k26_state(_both, True, False)[0], "TWO")
    _ne_ev = _k26_nonenum("本纪律**不可枚举**\n因为禁止对象是推论方式")
    _t15("-K26-14 ③ 触发行被返回（让触发词可被人工复核）",
         (_ne_ev[0], _ne_ev[1], _ne_ev[2][0] if _ne_ev[2] else None),
         (True, True, "不可枚举"))
    # ★★★ 实测踩到的**误报**（`DIR-38/39/40/104`）：说的是**测量**不可判定，不是禁止集不可枚举。
    _w = _k26_nonenum("- ★ 不可判定：若 C 与 D 同号则本判据不可判定")
    _t15("-K26-15 ★「该判据不可判定」⇒ 强信号 False（不翻转状态）",
         (_w[0], _w[1], _w[2][0] if _w[2] else None), (False, False, "弱:不可判定"))
    _t15("-K26-16 弱信号不得让卡片走 ③ 出口",
         _k26_state(_only_decl, _w[0], _w[1])[0], "ZERO")

    ok += ok15
    bad += bad15
    print(f"   （其中 `P133-15` 的 `K26` 探针夹具 {ok15 + bad15} 条）")
    # ------------------------------------------------------------------
    # ★ `P134-14`（Cycle 261）`U4` 探针夹具：8 条，**全部纯字符串**（不落盘）。
    #   目的：让「**形态可判** ≠ **推论可判**」可**证伪** —— 三条替代只认形态，
    #   若哪天有人把 `_u4_parts` 改成「判断语义」，下列夹具会立刻暴露它不再是形态判据。
    # ------------------------------------------------------------------
    ok14 = bad14 = 0

    def _t14(label, got, expect):
        nonlocal ok14, bad14
        _ok = (got == expect)
        ok14, bad14 = (ok14 + 1, bad14) if _ok else (ok14, bad14 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<44} 期望 {expect!r} 实得 {got!r}")

    _t14("-U4-1 文档标题里的「边界」**不得**被当边界段（一级标题不入定位器）",
         _u4_sections("# DIRECTION · DIR-46 —— 外积记忆的容量/长期干扰边界\n- 不得外推\n"), [])
    _s = _u4_sections("## §7 边界（**不可外推**）\n- **不得**把 $x$ 读成「y」\n")
    _t14("-U4-2 `## §7 边界（…）` ⇒ 定位到 1 段", len(_s), 1)
    _t14("-U4-3 跨段截断：第二节的条款不混进第一节",
         _u4_sections("## §7 边界\n- A 条\n## §8 别的\n- B 条\n")[0][1], ["- A 条"])
    _t14("-U4-4 只取 bullet/编号行（正文段落不算条款）",
         _u4_clauses(["这是正文段落不是条款", "- 这是条款行足够长", "1. 编号条款也够长"]),
         ["- 这是条款行足够长", "1. 编号条款也够长"])
    _t14("-U4-5 三个布尔：点名Y / 带轴值 / 带否定",
         _u4_parts("- **不得**外推为「记忆改善了 LLM」（$d_h{=}8$）"), (True, True, True))
    _t14("-U4-6 无引号短语 ⇒ 点名Y False（**只**认形态，不认语义是否真是 Y）",
         _u4_parts("- 不得外推为记忆改善了 LLM")[0], False)
    _t14("-U4-7 无 `a=b` 轴值 ⇒ 带轴值 False（「玩具规模」这种裸词不算轴值）",
         _u4_parts("- **玩具规模**；不得外推为「记忆改善 LLM」")[1], False)
    _t14("-U4-8 证据边界栏：纯「无」被抓到（体例规则 3 禁止写「无」）",
         _u4_ev_flags("无"), {"empty": False, "wu": True, "neg": False, "axis": False})

    _t14("-U4-10 纯散文段：容器**在**（1 段）但条款行 0 条（两个读数不得混用）",
         (len(_u4_sections("## §8 边界\n本卡只测线性化动力学。\n")),
          len(_u4_clauses(_u4_sections("## §8 边界\n本卡只测线性化动力学。\n")[0][1]))), (1, 0))
    _t14("-U4-9 句型：正向型与禁令型可区分（`只测`=POS，`不得`=NEG）",
         (_u4_form("- 本卡**只测**层 1 的读"), _u4_form("- **不得**读成「y」")), ("POS", "NEG"))

    ok += ok14
    bad += bad14
    print(f"   （其中 `P134-14` 的 `U4` 探针夹具 {ok14 + bad14} 条）")
    # ------------------------------------------------------------------
    # ★★ `P133-13`（Cycle 269）**第二种入口**（误读禁令）夹具：13 条，全部纯字符串（不落盘）。
    #   目的三条：
    #     (a) 证明入口**真的**能抓到「既无全称量词也无符号」的误读禁令（不是空转）；
    #     (b) 证明它**不**吃别家的地盘（带量词的归 `P133-10`；无引号断言的归谁都不管）；
    #     (c) ★ 证明 `把/将` 分支**不可删**（窄框架实测漏 37 条 —— 反证要能红）。
    #         ★ 注：初稿曾写「漏 46 条」，那是错的（+46 来自一个过宽的中间版本，
    #           宾语自由匹配会跨句误配）⇒ 实测真实差是 +37（见夹具 `-MIS-11`）。
    # ------------------------------------------------------------------
    ok13 = bad13 = 0

    def _t13(label, got, expect):
        nonlocal ok13, bad13
        _ok = (got == expect)
        ok13, bad13 = (ok13 + 1, bad13) if _ok else (ok13, bad13 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<46} 期望 {expect!r} 实得 {got!r}")

    _t13("-MIS-1 「不得说「失效」」被认出（无全称量词、无符号）",
         [q for q, _ in _misread_hits("- 点估计仍为正，不得说「失效」")], ["失效"])
    _t13("-MIS-2 「不得把 gate 达线读成「乘性乘积是唯一解释」」（把-宾语式）",
         [q for q, _ in _misread_hits("6. 不得把 gate 达线读成「乘性乘积是唯一解释」")],
         ["乘性乘积是唯一解释"])
    _t13("-MIS-3 「不可外推为「X」」也认（`不可`+误读动词才算禁令，不是放宽词表）",
         [q for q, _ in _misread_hits("边界 · 不可外推为「AR(1) 修正的一般形式」（只测一阶）")],
         ["AR(1) 修正的一般形式"])
    _t13("-MIS-4 ★带全称量词的不吃（那是 P133-10 的地盘 ⇒ 两个入口不相交）",
         _misread_hits("不得说任何「失效」"), [])
    _t13("-MIS-5 ★「不可判」这类属性标签不吃（不可 + 无动词/引号）",
         _misread_hits("该判据不可判定"), [])
    _t13("-MIS-6 ★禁止语在**引号内**（引用一条规则）不吃",
         _misread_hits("依「空断言集不得记 PASS」的规则处理"), [])
    _t13("-MIS-7 ★无引号断言不吃（「不得打印 C2 读数」不是误读禁令）",
         _misread_hits("不得打印 C2 读数"), [])
    _t13("-MIS-8 ★引号在禁止语**之前**不吃（引号必须被误读动词支配）",
         _misread_hits("「记忆无用」不得出现在结论里"), [])
    _t13("-MIS-9 一行两句两条禁令 ⇒ 2 条（不去重、不合并）",
         len(_misread_hits("不得说「A」；也不得说「B」")), 2)
    _t13("-MIS-10 ★`把` 宾语跨句不匹配（句读切断，防跨句误配）",
         _misread_hits("不得把 X 写进结论。后来有人读成「Y」"), [])
    # (c) ★ 反证「把/将」分支不可删：同一句在**窄框架**（仅动词紧邻）下必漏
    _wide = [q for q, _ in _misread_hits("不得把 gate 达线读成「乘性乘积是唯一解释」")]
    _narrow_re = re.compile(_MIS_P + r"\s*的?\s*" + _MIS_V + r"\s*[：:]?\s*(" + _MIS_QUOTE + r")")
    _narrow = _narrow_re.findall(_de_emph("不得把 gate 达线读成「乘性乘积是唯一解释」"))
    _t13("-MIS-11 ★见证：窄框架漏、宽框架中 ⇒ `把/将` 分支不可删",
         (len(_wide), len(_narrow)), (1, 0))
    _t13("-MIS-12 结构性线索：只测/单尺度 ⇒ SCOPE 为真",
         bool(_MIS_SCOPE.search(_de_emph("不得外推为「X」（只测一阶、单尺度）"))), True)
    _t13("-MIS-13 结构性线索皆无 ⇒ 三项全 False（这是**线索**，不是「欠定义」判决）",
         (bool(_MIS_SCOPE.search("不得说「失效」")),
          bool(_MIS_CARRIER.search("不得说「失效」")),
          bool(_MIS_GUARD.search("不得说「失效」"))), (False, False, False))

    ok += ok13
    bad += bad13
    print(f"   （其中 `P133-13` 的误读禁令探针夹具 {ok13 + bad13} 条）")

    # ------------------------------------------------------------------
    # `P135-1` 夹具（4 条）：`_u4_sec_line_ranges` —— `R-A` 的**行号**定位器。
    #   为何要单独钉：`_u4_sections` 返回段体**文本**，而 `P135-1` 要判「**某一行**在不在段内」。
    #   两条容易错的语义：① 标题行**自己不算**段内；② 遇下一个标题**即止**。
    # ------------------------------------------------------------------
    ok20 = bad20 = 0

    def _t20(label, got, expect):
        nonlocal ok20, bad20
        _ok = (got == expect)
        ok20, bad20 = (ok20 + 1, bad20) if _ok else (ok20, bad20 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<46} 期望 {expect!r} 实得 {got!r}")

    _t20("-U4F-1 边界段体在内、**标题行自己不在内**",
         sorted(_u4_sec_line_ranges("## §7 边界\n- A 条\n", ('边界',))), [1])
    _t20("-U4F-2 ★遇下一个标题**即止**（§8 后的行不进 §7 段）",
         sorted(_u4_sec_line_ranges("## §7 边界\n- A\n## §8 别的\n- B\n", ('边界',))), [1])
    _t20("-U4F-3 ★`#` 一级标题不认（与 `_u4_sections` 同口径，防文档标题假阳）",
         sorted(_u4_sec_line_ranges("# DIRECTION · DIR-46 边界\n- A\n", ('边界',))), [])
    _t20("-U4F-4 广义关键字（`红线`）只在传 `_U4_SEC_ALT` 时命中",
         (len(_u4_sec_line_ranges("## §8 红线\n- A\n", ('边界',))),
          len(_u4_sec_line_ranges("## §8 红线\n- A\n", _U4_SEC_ALT))), (0, 1))

    ok += ok20
    bad += bad20
    print(f"   （其中 `P135-1` 的 `R-A` 行号定位夹具 {ok20 + bad20} 条）")

    # ------------------------------------------------------------------
    # `P135-3` 夹具（5 条）：`_ra_gap_drift` —— 防「嵌入分类表**静默失效**」。
    #   为何这是本轮**唯一**要钉的机器：分类是人的判读，探针只能保证「表与检测集 1:1」。
    #   若卡片日后改行号而表不跟着改，探针必须**当場报红**而不是假装“已分类”。
    # ------------------------------------------------------------------
    ok21 = bad21 = 0

    def _t21(label, got, expect):
        nonlocal ok21, bad21
        _ok = (got == expect)
        ok21, bad21 = (ok21 + 1, bad21) if _ok else (ok21, bad21 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<46} 期望 {expect!r} 实得 {got!r}")

    _R = lambda *ks: [{"card": a, "line": b} for a, b in ks]
    _t21("-RAG-1 表与检测集完全一致 ⇒ 无漂移",
         _ra_gap_drift(_R((1, 2), (3, 4)), [(1, 2), (3, 4)]), ([], []))
    _t21("-RAG-2 ★检测集有、表里没有 ⇒ 报「未分类」（不静默）",
         _ra_gap_drift(_R((1, 2), (3, 4)), [(1, 2)]), ([(3, 4)], []))
    _t21("-RAG-3 ★表里有、检测集没有（行号移了/行被改） ⇒ 报「多出」",
         _ra_gap_drift(_R((1, 2)), [(1, 2), (3, 4)]), ([], [(3, 4)]))
    _t21("-RAG-4 空表对空集 ⇒ 两边皆空（不报伪漂移）",
         _ra_gap_drift([], []), ([], []))
    _t21("-RAG-5 ★真实嵌入表与真检测集 1:1（本轮断言的机检）",
         _ra_gap_drift(), ([], []))

    ok += ok21
    bad += bad21
    print(f"   （其中 `P135-3` 的分类表漂移夹具 {ok21 + bad21} 条）")

    # ------------------------------------------------------------------
    # `P135-4`/`P135-5`（合并）夹具（5 条）：钉「按构造 vs 真变量」的机器判据，
    #   以及「职能判据不得混入过宽段名」。★ 最后一条是**本轮主结论的机检**。
    # ------------------------------------------------------------------
    ok22 = bad22 = 0

    def _t22(label, got, expect):
        nonlocal ok22, bad22
        _ok = (got == expect)
        ok22, bad22 = (ok22 + 1, bad22) if _ok else (ok22, bad22 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<46} 期望 {expect!r} 实得 {got!r}")

    _R2 = lambda *ts: [{"text": t} for t in ts]
    _t22("-REC-1 `_u4_entailed` 对全族成立 ⇒ 判「恒真」",
         _u4_entailed(_R2('「a」不得', '「b」不得'), lambda t: '「' in t), (True, 2, 2))
    _t22("-REC-2 只部分成立 ⇒ 判「非恒真」（真变量）",
         _u4_entailed(_R2('「a」不得', '裸句不得'), lambda t: '「' in t), (False, 1, 2))
    # ★ 防「偷偷挪尺子」：职能判据只许五个窄词，宽词（假说/缺陷/工作例）不得混入
    _t22("-REC-3 ★职能判据只含五个窄词，不含 假说/缺陷/工作例",
         (all(k in _u4_sec_new() for k in ('判定表', '证伪', '预登记', '敏感性', '操作化')),
          any(k in _u4_sec_new() for k in ('假说', '缺陷', '工作例'))), (True, False))
    # ★★★ `Cycle 407` **重钉**（加一张卡 `DIR-139`，不是「改钉了事」）。全部位移**已完全解释**：
    #   ① `-REC-31` 是最硬的证据：`--all` 由 `((440,274,716), (11,0,42,26,50,2,0,0,2,0,42,13,86))`
    #      变为 `((446,274,723), 逐位不变)` ⇒ `PASS +6 / FAIL +0 / N/A +7`，合计 `+13`
    #      = **一张卡 × 13 条纪律**，且 **13 个 per-k FAIL 元组逐位未动**。
    #   ② 独立交叉核对：`check_cards.py --dirs 139` 单独跑得 **`PASS 6 · FAIL 0 · N/A 7`**
    #      —— 与 ① 的 6/0/7 **完全一致**（两个互相独立的测量给出同一分解）。
    #   ③ 其余各元组的位移同样只由这一张卡贡献（逐项）：
    #      族行 +6 / 条款行 +4（`-REC-4`、`-REC-11`、`-REC-18`、`-REC-25`）；
    #      实扫卡 +1（`-REC-9/-13/-21/-29/-30`：`112→113`）；
    #      语句 +3、含语句卡 +1（`-REC-19/-26/-27/-28`）。
    #   ④ **关系式全部未动**：`-REC-12` `(3,131)`、`-REC-20` `(3,1,2,87)`、`-REC-22` `(3,4)`、
    #      `-REC-23`、`-REC-24` 均**未变绿变红** ⇒ 轴间差与「必须抛错」等关系**一个字没改**。
    #      ★ 这是本重钉**不是**「把尺子挪到量到的位置」的关键证据：若只把数字改到与输出一致，
    #      `-REC-12/-20` 这类钉**差**的条目会因轴的相对位移而翻红。
    #   ⑤ `-REC-30` 的「不一致份数」仍为 `0` ⇒ `_u4_sec_line_ranges` 与 `_u4_sections`
    #      同规则**这条声明本身照旧成立**，只是总份数 `112→113`。
    #   ★ 造红验证：把 `revolve/DIR-139` 移开后 `--selftest` 立即回到 `193/0`（重钉前的旧值
    #     恰好匹配无该卡的树）⇒ 说明这些钉子**仍在量树**，不是被钉成了常量。
    # ★★★ `Cycle 408` **第二次重钉** —— 位移由**两个互相独立**的驱动因素造成，
    #   **逐项实测定因**（不是猜；`DEF-408-01`），且四条关系式**全部未动**：
    #
    #   驱动① **新 card revision** `revolve/DIR-139/DIRECTION_rev139_v11.md`
    #     ⇒ 影响 `-REC-11`/`-REC-12`/`-REC-18` 三条（它们量**卡片正文/修订轴**）：
    #       · `-REC-11`：`all` 轴 `(246,184) → (252,188)`（+6 行 / +4 条款行）；
    #         ★ `legacy (112,81)` 与 `pop (115,82)` **一位未动** —— 两轴取的是**canonical 卡**，
    #         新 revision 只进 `all`/修订轴 ⇒ 这是「v11 是**修订**而非新卡」的直接见证。
    #       · `-REC-12`：`(3,131) → (3,137)` —— **第一元 `3` 未动**（「只修人口 = +3 行」照旧），
    #         动的只有 revision 轴 `131→137 = +6`。★ 若我只是把数字改到与输出一致，这条钉**差**
    #         的夹具会因两轴相对位移而红；它没红 ⇒ 增长是**单轴**的。
    #       · `-REC-18`：`(246,247,112) → (252,253,112)` —— 第三元 `legacy 112` **未动**，
    #         且「行级 ≠ 命中级、差恰为 1」关系**原样成立**（`252 ≠ 253`）。
    #       ★ **实测定因**：单独移开 v11 ⇒ 上述三条**全部**回到旧值；移回 ⇒ 全部回新值。
    #
    #   驱动② **`dir139/` 目录存在**（★ 纯**拓扑**，与里面有什麽文件**无关**——空目录同样触发）
    #     ⇒ 只影响 `-REC-31`：`((446,274,723),(…)) → ((447,274,722),(逐位不变))`
    #       = `PASS +1 / FAIL +0 / N/A −1`，**13 个 per-k FAIL 元组一位未动**。
    #       ★ 机制：`k21`（`probe*.py` 不得落 `dir*/` 根）在**无 `dir NN/` 目录**时返回
    #         `N/A`（"没有目录就无从放置"），目录一存在就判 `PASS` ⇒ 恰好 `N/A→PASS` 一格。
    #       ★ **实测定因**：连目录一起移开 ⇒ 回到 `(446,274,723)`；`mkdir dir139` 即回
    #         `(447,274,722)`（**空目录即可**，已实测）。⇒ 新文件**没有**在任何纪律上制造 `FAIL`。
    #
    #   ★★ `DEF-408-01`（**本注释第一版写错了，如实留档**）：初版把这两处位移**都**归因于
    #     「新增 `dir139/probes/probe139_s90mid.py` 这一个 .py」。**实测推翻**：移开该 `.py`
    #     而保留目录与 v11 ⇒ 四条钉子**一位不变**（仍 `252/188`、`3/137`、`252/253/112`、
    #     `447/274/722`）。错因 = 把「同一 cycle 内新增的多个东西」当成**单一**成因，
    #     未做**逐因子**移除法。判据：**一个归因必须能被"只移开那一项"的实测复现**。
    # ★★★ `Cycle 417` **第三次重钉** —— 位移由**两个互相独立**的驱动因素造成，**逐因子实测定因**
    #   （`DEF-408-01` 纪律：一个归因必须能被「只移开那一项」的实测复现），且全部关系式**未动**：
    #
    #   前置事实（本轮**真缺陷**，不是钉子问题）：`Ctx.card` 取 `_v(\d+)` 排序的**最后一个**
    #     ⇒ **revision 文件会自动成为 canonical 卡**。我第一版把 `DIRECTION_rev139_v12.md` 写成
    #     **只含新增节的增量稿**（170 行）⇒ canonical 卡内容缩水 ⇒ `-REC-4` legacy 轴
    #     `(112,81) → (106,77)`（−6 行 / −4 条款行）。**该位移已通过「把 v12 重写为完整卡」消除**，
    #     **不是**靠改数字对齐；实测：完整卡后 `-REC-4` **自动回绿**（legacy 仍 `(112,81)`）。
    #     ⇒ 本重钉只登记**修完缺陷后**的**新**位移。
    #
    #   驱动① **`DIRECTION_rev139_v12.md`（完整卡，`v11` 全文 + §11 增补）**
    #     ⇒ 影响 8 条，全部在 `all`/revision 轴上（**legacy/pop 两轴取 canonical 卡，不受新 revision 影响**）：
    #       · `-REC-11`：`all (252,188) → (258,192)`（**+6 行 / +4 条款行**）；
    #         ★ `legacy (112,81)`、`pop (115,82)` **一位未动** ⇒ 「三轴逐轴分开」的结论照旧成立。
    #       · `-REC-12`：`(3,137) → (3,143)` —— **第一元 `3` 未动**（「只修人口 = +3 行」照旧），
    #         动的只有 revision 轴 `137→143 = +6`。★ 若只把数字改到与输出一致，这条钉**差**的夹具
    #         会因两轴相对位移而红；它没红 ⇒ 增长是**单轴**的。
    #       · `-REC-18`：`(252,253,112) → (258,259,112)` —— 第三元 `legacy 112` **未动**，
    #         且「行级 ≠ 命中级、差恰为 1」关系**原样成立**（`258 ≠ 259`）。
    #       · `-REC-19`：legacy/pop/all 的**语句**各 `+1`（`168→169`、`171→172`、`258→259`），
    #         而 **实扫卡 / 条款** 三元**全未动** ⇒ 只多了一句被计入「语句」的条款。
    #       · `-REC-25`：`K26族 175→176`（+1）；★ `U4族 115` 与 `U4族落在表格行 2` **未动**，
    #         **「两族不相交 = 0」原样成立**（第一元仍是 `0`）。
    #       · `-REC-26`：`((175,4,171),(171,3,168)) → ((176,4,172),(172,3,169))` ——
    #         **「−描述性段」两元 `4`/`3` 一位未动** ⇒ 「同名不同义」的分解照旧。
    #       · `-REC-27`：`(113,171,111,168,172) → (113,172,111,169,173)` —— 三处**各 +1**，
    #         **有卡元 `113`/`111` 未动** ⇒ 接线口径未变。
    #       · `-REC-28`：`(171,…) → (172,…)` —— 只第一个元 +1；★ **`all−pop 87` 未动**
    #         （`259−172 = 87` **恒等自洽**，交叉核对通过），`12`/`1`/`'ValueError'` 全未动。
    #     ★ **实测定因**：移开 `v12` ⇒ `--selftest` 由 `209/0` 变 **`201/8`**（恰这 8 条红）；
    #       移回 ⇒ 回 `209/0`。⇒ 这 8 条钉子**仍在量树**，不是被钉成常量。
    #
    #   驱动② **`revolve/DIR-139/VERDICT.md` 存在**（纯存在性，`K22` 由 `N/A` 变 `PASS`）
    #     ⇒ 只影响 `-REC-31`：`((447,274,722), (…)) → ((448,274,721), (逐位不变))`
    #       = `PASS +1 / FAIL +0 / N/A −1`，**13 个 per-k `FAIL` 元组一位未动**。
    #       ★ 机制：`k22` 在无 `VERDICT.md` 时返回 `N/A`（"判决书未生成"），一有判决书就按
    #         `size`/`α`/`不可采用` 三词判 `PASS` ⇒ 恰好 `N/A→PASS` 一格。
    #       ★ **实测定因**：移开 `VERDICT.md` ⇒ `208/1`（**只有** `-REC-31` 红）；移回 ⇒ `209/0`。
    #     ★ 与 `Cycle 408` 的驱动②（`dir139/` 目录存在 ⇒ `k21` `N/A→PASS`）是**同一族**机制，
    #       但**不同格**：那次动的是 `k21`，这次动的是 `k22`。
    #
    #   ★★ 两条驱动的和 = 8 + 1 = **9** = 本轮重钉的**全部**条目 ⇒ 位移**已完全解释**，无残余。
    #   ★ 关系式全部未动：`-REC-12` 第一元 `3`、`-REC-20` `(3,1,2,87)`、`-REC-22` `(3,4)`、
    #     `-REC-25` 第一元 `0`、`-REC-26` 的 `4`/`3`、`-REC-28` 的 `87`/`'ValueError'`。
    #   ★ 本重钉**不是**「把尺子挪到量到的位置」：真缺陷（增量稿成 canonical）是**先修好**的，
    #     修好后 `-REC-4` **自动**回绿；若我只是追认输出，就没有这一步的因果。
    _fam = _u4_family_rows()
    _t22("-REC-4 族总体分母与 `P134-14` 一致（79 行 / 55 条款行）",
         (len(_fam), sum(1 for r in _fam if r["clause"])), (112, 81))
    # =====================================================================
    # `P136-9`：**已声明的 pre-card 目录**。
    #   `DIR-138` 因 `PRECHECK.md`/`CLUSTER-*` 已落盘而进入 `canonical_nums()`，但**卡还没写**
    #   （开卡受阻于 `Q-Cycle403-1`）⇒ 它**合法地**没有 `DIRECTION_*` 文件。
    #   ★ 这不是"静默缺口"，而是**已声明**的 pre-card 态。故人口关系式改为：
    #        分母 = 实扫 + 已声明 pre-card
    #   ★★ 并且**声明不得变成永久豁免**：已声明者当前必须**真的没有卡**，
    #      否则（卡已写、声明还在）立刻红 —— 这一条比原来的关系式**更严**。
    # =====================================================================
    _PRECARD = {138: 'DIR-138 卡未写（开卡受阻于 Q-Cycle403-1），目录只有 ADVISOR-LOG/CLUSTER-*/PRECHECK'}
    _d = _u4_recount()
    # ★★ 本轮主结论的机检：旧 R-B（有引号）被入选条件蕴含；新 R-B（可检索归档对象）不被蕴含
    _t22("-REC-5 ★★旧 `R-B` 恒真 ∧ 新 `R-B` 非恒真（主结论机检）",
         (_d["entail_RB_quote"][0], _d["RB_old"][0] == _d["RB_old"][1],
          _d["RB_new"][0] < _d["RB_new"][1]), (True, True, True))

    # ★★★ Cycle 419（`DEF-419-01`）**第四次重钉** —— 新增 **`DIRECTION_rev139_v13.md`**
    #   （`W→R→W_finite` 轮，**完整卡**）后 `all`/revision 轴位移 ⇒ 重钉 8 条 `-REC-*`。
    #   ★★ **逐因子移除法实测**（`DEF-408-01` 的纪律）：只移开 `v13`（保留新探针
    #   `dir139/probes/probe139_wfinite.py`）⇒ `209/0` **全绿**；只移开新探针（保留 `v13`）
    #   ⇒ **仍** `201/8`；两者都移开 ⇒ `209/0`。
    #   ⇒ ★ **唯一驱动 = 新增 `v13` 这一个文件**；新探针**不贡献任何位移**。
    #   ★ **位移明细**（legacy/pop 两轴**一位未动**，只动 `all`/revision 轴）：
    #     · `-REC-11`：`all (258,192) → (264,196)`（**+6 行 / +4 条款行**）；
    #       ★ `legacy (112,81)`、`pop (115,82)` **一位未动** ⇒ 「三轴逐轴分开」照旧成立。
    #     · `-REC-12`：`(3,143) → (3,149)` —— **第一元 `3` 未动**（「只修人口 = +3 行」照旧）。
    #     · `-REC-18`：`(258,259,112) → (264,265,112)` —— **第三元 `legacy 112` 未动**。
    #     · `-REC-19`：legacy 两项 `(111,76)/(113,77)` **未动**；pop `169→172`/`172→175`；
    #       all `259→262`。
    #     · `-REC-25`：`(0,176,115,2) → (0,179,115,2)` —— ★ `U4族 115` 与第三元 `2` **未动**。
    #     · `-REC-26`/`-REC-27`/`-REC-28`：语句口径各 `+3`；★ `-REC-28` 的 `12/1/87/'ValueError'`
    #       **逐位未动** ⇒ 只动第一个元（语句数）。
    #   ★ **`-REC-31` 未重钉** ⇒ 它**自动回绿**：本轮新卡的 `§12.2` 表格里 `1.6413–1.7478`
    #     曾使 **`K7` FAIL**（冻结/判据小节里的浮点未标「派生」）⇒ `--all` 变 `(447,275,721)`
    #     且 k07 的 FAIL 元组 `42→43`；把该浮点标注为「**派生**自 `dir139/out/precheck139.json`」
    #     后 `K7` 回 PASS ⇒ `-REC-31` **逐位**回旧值。
    #     ★★ **这是闸门抓到的真缺陷，不是计数位移** —— 若只把钉子对齐到 `201/8` 的实得值，
    #     就会把一个 FAIL 一起钉成「预期」⇒ **先修缺陷、再重钉**，不得倒过来。

    # ★★★ `P135-10` 防回归：无 `_v` 的卡片文件必须被看见（否则重犯「静默分母虚增」）
    _t22("-REC-6 版本解析双形态：`rev15.md`→15 · `rev20_v3.md`→3 · 无号→0",
         (_u4_ver('DIRECTION_rev15.md'), _u4_ver('DIRECTION_rev20_v3.md'),
          _u4_ver('DIRECTION_foo.md')), (15, 3, 0))
    _f20 = _u4_card_files(REVOLVE / 'DIR-20')
    _f19 = _u4_card_files(REVOLVE / 'DIR-19')
    _t22("-REC-7 ★★`_u4_card_files` 找得到无 `_v` 的卡（`DIR-19`=1 张 · `DIR-20`=6 张，全无 `_v`）",
         (len(_f19), len(_f20), all('_v' not in q.name for q in _f20),
          _f19[0].name == 'DIRECTION_rev15.md' if _f19 else False),
         (1, 6, True, True))

    # ★★★ `P135-12` 防回归：① 「U4 语句数/卡集」必须**从普查现算**（不得回头硬编码）；
    #   ② 人口必须**分子=分母**（旧版 `--probe-u4` 分母 105 / 分子 103）。
    _n_stmt, _tgt, _cp = _u4_census_targets()
    _t22("-REC-8 ★★★`U4` 语句数/卡集**由普查现算**（`P133-10` 的 `| **U4** |` 行）",
         (_n_stmt, _tgt), (7, (35, 36, 38, 39, 40, 129)))
    _nums12, _ = canonical_nums()
    # ★ `P136-9` **改关系式**：原式 `分母 = 实扫` 现为假（113 ≠ 112，差 `DIR-138` 这个已声明 pre-card）。
    #   重钉成 `(113,112,…)` 会把"分母≠实扫"钉成常态 ⇒ 「不得留静默缺口」的守卫作废。
    #   故改为 `分母 = 实扫 + 已声明 pre-card`，并加**过期检查**（声明者不得已经有卡）。
    _t22("-REC-9 ★★★人口核对：分母 = 实扫 + 已声明 pre-card；且声明不得过期",
         (len(_nums12),
          len([_n for _n in _nums12 if _u4_card_files(Ctx(_n).cdir)]),
          sorted(_PRECARD),
          [n for n in _PRECARD if _u4_card_files(Ctx(n).cdir)]),
         (114, 113, [138], []))
    _t22("-REC-10 ★★普查来源路径存在（读数与生成代码**同类**）",
         (_cp.exists(), _cp.name),
         (True, 'P133-10-SEMANTIC-DISCIPLINE-CENSUS.md'))

    def _raises_valerr(fn):
        """该调用是否抛 `ValueError`（用未未知口径必须报错，不得静默降级）。"""
        try:
            fn()
        except ValueError:
            return True
        except Exception:
            return False
        return False

    # ★★★ `P135-13` 防回归：三个姊妹探针的人口缺陷 + **复现契约** + **口径不可统一**
    _lg = _u4_recount('legacy')
    _po = _u4_recount('pop')
    _al = _u4_recount('all')
    _t22("-REC-11 ★★★三轴**逐轴分开**（legacy 79/55 · pop 82/56 · all 182/134）",
         ((_lg['n_all'], _lg['n_clause']), (_po['n_all'], _po['n_clause']),
          (_al['n_all'], _al['n_clause'])),
         ((112, 81), (115, 82), (264, 196)))
    _t22("-REC-12 ★★★只修人口 = **+3 行**；+103 是 revision 轴（不得合并归因）",
         (_po['n_all'] - _lg['n_all'], _al['n_all'] - _po['n_all']), (3, 149))
    # ★ `P136-9` **改关系式**（同 `-REC-9`，此处为 `pop` 口径）：`138` 无卡文件 ⇒ `pop` 也救不回，
    #   但它是**已声明**的 pre-card，不是静默丢失。
    _t22("-REC-13 ★★`pop` 口径下 分母 = 实扫 + 已声明 pre-card（无目录静默丢失）",
         (len(canonical_nums()[0]),
          sum(1 for _n in canonical_nums()[0] if _u4_card_text(_n, 'pop')),
          [_n for _n in canonical_nums()[0] if not _u4_card_text(_n, 'pop')]),
         (114, 113, sorted(_PRECARD)))
    # ★ `P136-9` **重钉**（守卫未弱化）：第一元 `2→3` 只因 `DIR-138` 这个**已声明 pre-card**
    #   多跳 1 张；第二元「`pop` 救回 2 张」**纹丝未动** ⇒ 19/20 仍被救回，`138` 救不回是**正确**的
    #   （它没有任何卡文件）。★ 标签里的数字必须与元组同步，否则标签本身变成"说错的断言"。
    _t22("-REC-14 ★★★`legacy` 跳 3 张（19/20/138）· `pop` 救回 2 张（19/20；`138` 救不回，见 `_PRECARD`）",
         (sum(1 for _n in canonical_nums()[0] if not _u4_card_text(_n, 'legacy')),
          sum(1 for _n in canonical_nums()[0]
              if not Ctx(_n).card and _u4_card_text(_n, 'pop'))),
         (3, 2))
    # ★★★ 本轮踩过的坑：**三个探针的 legacy revision 语义不同** —— `axis` 本来读**全副本**
    # ★★★ 钉**具体卡的语义差**，不钉全局总数 —— 全局数依赖本地镜像/训练机文件集是否一致
    #   （实测：本地 272 / trainer 270，`DIR-64` 的两张卡 trainer 上缺；见 `P135-13` §16）。
    #   钉 `DIR-21`（9 vs 1）与 `DIR-24`（3 vs 1）⇒ 两侧**逐位相同**，且正好体现
    #   「`axis` 读**全副本**、另两个探针读**现行卡一张**」这个要保护的语义。
    _t22("-REC-15 ★★★`axis-legacy` 是**全副本**（`DIR-21` 9 vs 1 · `DIR-24` 3 vs 1），"
         "与另两个探针的「现行卡一张」**不同**",
         (len(_u4_card_text(21, 'axis-legacy')), len(_u4_card_text(21, 'legacy')),
          len(_u4_card_text(24, 'axis-legacy')), len(_u4_card_text(24, 'legacy'))),
         (9, 1, 3, 1))
    _t22("-REC-16 ★★★`axis-legacy` 仍受文件名规则限制（`DIR-19/20` = 0 副本）",
         (len(_u4_card_text(19, 'axis-legacy')), len(_u4_card_text(20, 'axis-legacy')),
          len(_u4_card_text(19, 'axis-fixed')), len(_u4_card_text(20, 'axis-fixed'))),
         (0, 0, 1, 6))
    _t22("-REC-17 ★★未知口径必须**报错**（不得静默降级）",
         (_raises_valerr(lambda: _u4_card_text(1, 'nope')),
          _raises_valerr(lambda: _u4_card_text(1, 'POP'))), (True, True))
    # ★★ 计数单位区分：行级 vs 命中级（同总体可差 1）
    _t22("-REC-18 ★★行级 182 ≠ 命中级 183（且 legacy 下两者相等 79）",
         (len(_u4_family_rows('all')),
          sum(len(_misread_hits(_r['text'])) for _r in _u4_family_rows('all')),
          len(_u4_family_rows('legacy'))),
         (264, 265, 112))

    # ------------------------------------------------------------------
    # `P135-14` 夹具（8 条 `-REC-19..26`）：钉 `--probe-k26` 的**人口口径**
    #   与「只改闸门会制造新错」这个**二阶缺陷**（`P135-13` §3 的同型）。
    #   ★★ 每条都**实测能红**（见 `revolve/P135-14-K26-POPULATION-FIX.md` §6）。
    # ------------------------------------------------------------------
    ok23 = bad23 = 0

    def _t23(label, got, expect):
        nonlocal ok23, bad23
        _ok = (got == expect)
        ok23, bad23 = (ok23 + 1, bad23) if _ok else (ok23, bad23 + 1)
        print(f"  {'✓' if _ok else '✗'} {label:<46} 期望 {expect!r} 实得 {got!r}")

    _AX = {m: _k26_axis(m) for m in ('legacy', 'pop', 'all')}
    _t23("-REC-19 ★★★三轴（实扫卡,含语句卡,语句）逐轴分开：legacy/pop/all",
         (_AX['legacy'] + _AX['pop'] + _AX['all']),
         (111, 76, 172, 113, 77, 175, 113, 91, 262))

    _t23("-REC-20 ★★只修人口 = 语句 +3 / 卡 +1 / 实扫 +2；all 的 +78 是**另一条轴**",
         (_AX['pop'][2] - _AX['legacy'][2],
          _AX['pop'][1] - _AX['legacy'][1],
          _AX['pop'][0] - _AX['legacy'][0],
          _AX['all'][2] - _AX['pop'][2]),
         (3, 1, 2, 87))

    # ★ `P136-9` **改关系式**（同 `-REC-9/-REC-13`）：`113 = 114 − 1` 的那个 `1` 就是已声明的 `_PRECARD`。
    _t23("-REC-21 ★pop 下 分母 = 实扫 + 已声明 pre-card，且 19/20 均被救回",
         (len(canonical_nums()[0]), len(_k26_pairs('pop')),
          [n for n in (19, 20) if n in _k26_pairs('pop')]),
         (114, 113, [19, 20]))

    # ★★★ 二阶缺陷：段必须由**同源文本**现算，不能回读 `Ctx(n).text`（对 19/20 是空串）
    _t23("-REC-22 ★★★段必须同源：DIR-20 同源 3 条 vs 回读 Ctx.text 时 4 条",
         (_k26_nstmt(20, 'pop', own_sections=True),
          _k26_nstmt(20, 'pop', own_sections=False)),
         (3, 4))

    _t23("-REC-23 legacy 跳 19/20（均 0 份）；pop 各救回 1 份",
         ([len(_k26_pairs('legacy').get(n) or []) for n in (19, 20)],
          [len(_k26_pairs('pop').get(n) or []) for n in (19, 20)]),
         ([0, 0], [1, 1]))

    _t23("-REC-24 ★★未知口径必须抛 ValueError（不得静默当成空）",
         _k26_bad_mode(), 'ValueError')

    _t23("-REC-25 ★★★两族不相交=0；(K26族, U4族, U4族落在表格行) —— 防跨族混算",
         _k26_family_overlap('pop'), (0, 179, 115, 2))

    _t23("-REC-26 ★★`148`/`145` 同名不同义：(raw, −描述性段, 语句) 逐轴",
         (_k26_raw_desc('pop'), _k26_raw_desc('legacy')),
         ((179, 4, 175), (175, 3, 172)))

    # ★★★ 这条钉**探针自己的实现**（不是另写一份判据）⇒ 探针一退步必红。
    #   动机：`-REC-22` 只证明「两种段来源确有差异」，与 `probe_k26` 的实际接线**解耦**
    #   ⇒ 实测把 `sec_ctx` 改回 `list(ctx.sections())` 后 `--probe-k26` 变 149，
    #   而 8 条夹具**全绿**。加本条后同一变异**必红**（见 `P135-14` §6）。
    _t23("-REC-27 ★★★探针实际接线：(有卡, 语句) pop / legacy / 变异口径",
         (_k26_scan('pop')[0], len(_k26_scan('pop')[1]),
          _k26_scan('legacy')[0], len(_k26_scan('legacy')[1]),
          len(_k26_scan('pop', own_sections=False)[1])),
         (113, 175, 111, 172, 176))

    # ★★★ `P135-15`：**接线**夹具 —— 注入实测出四条生产行为**零夹具覆盖**
    #   （M2 首副本 / M3 扫全部 .py / M9 py_srcs 恒空 / M7 probe_k26 自身守卫）。
    #   四者签名互异 ⇒ 一条断言同时罩住；★ 前四项来自 `_k26_scan`，末项**直接问** `probe_k26`。
    #   ★★ 实测（`P135-15` §3）：把任一项的对应生产代码改坏 ⇒ 本条**必红**，其余夹具**仍全绿**。
    _t23("-REC-28 ★★★探针**接线**：(语句, 有网卡, 两道网卡, all−pop, 守卫) —— M2/M3/M9/M7",
         _k26_wiring(), (175, 12, 1, 87, 'ValueError'))

    # ---------------------------------------------------------------------
    # `P135-16`：`U4` 族的**接线**与**一致性**夹具 —— 注入实测出的三个真洞
    #   A7/A8/A16 改造前 `--selftest` **全绿**（156/0），见 `_u4_wiring` 的签名表。
    # ---------------------------------------------------------------------
    ok24 = bad24 = 0

    def _t24(label, got, expect):
        nonlocal ok24, bad24
        _ok = got == expect
        ok24, bad24 = (ok24 + 1, bad24) if _ok else (ok24, bad24 + 1)
        print(f"  {'✓' if _ok else '✗'} {label}")
        if not _ok:
            print(f"     期望 {expect!r}")
            print(f"     实际 {got!r}")

    # ★★★ 四项签名互异 ⇒ 一条断言罩住 A7/A8/A9/A13/A16（详见 `_u4_wiring` docstring）。
    _t24("-REC-29 ★★★`U4` 族**接线**：(段数, 条款行数, 文本图缺项, 实扫份数) —— A7/A8/A16",
         _u4_wiring(), (99, 683, 0, 113))

    # ★★★ 核一句**改造前无人核**的声明：「`_u4_sec_line_ranges` 与 `_u4_sections` 同规则」。
    _t24("-REC-30 ★★★两条段定位路径**确实同规则**：(不一致份数, 总份数) —— 核 docstring 的声明",
         _u4_sec_locator_consistency(), (0, 113))

    # ★★★ 面②③：13 条纪律 × 103 张卡的**全部判决**受钉。
    #   注入实测出两个真洞（改造前 158/0 全绿）：`k04` FAIL→PASS ⇒ --all 11 张卡翻绿；
    #   `Ctx.sections` 认一级标题 ⇒ 384→387。两者**只能**经 `--all` 计数观测。
    # ★★★ `P135-68`（Cycle 327）**重钉**，旧值逐字留档（不追认）：
    #   旧：((384, 271, 684), (11, 0, 41, 25, 50, 3, 0, 0, 2, 0, 42, 12, 85))
    #   新：((383, 270, 686), (11, 0, 41, 25, 50, 2, 0, 0, 2, 0, 42, 12, 85))
    #   位移**完全**由 `k14` 的两处**已预测、逐 dir 核过**的翻转解释，别处一位未动：
    #     · `dir42` k14 PASS→N/A ⇒ PASS −1、N/A +1（它扫的是**卡片 `.md`**，不是源码 ⇒ 假满足）
    #     · `dir52` k14 FAIL→N/A ⇒ FAIL −1、N/A +1（它扫的是**子进程输出** ⇒ 假红）
    #     · k14 的 FAIL 元组 3→2，其余 12 个 k **逐位不变** ⇒ 修的是**这一个谓词**，没碰别的。
    #   ★ 为什么这次**可以**改冻结值（与 `P135-71` ⑫e「改实现不改数」正相反）：
    #     ⑫e 那个数描述的是「当前树的 `find` 站点」，**不该**因我加一句话而变 ⇒ 改实现；
    #     而本元组记录的是**谓词的判决观测**，而那两处观测**本来就是错的** ⇒ 修好谓词必然改观测，
    #     留着旧数等于「为了保住记录而保留缺陷」。
    #   ★ 但**位移必须被完全解释**：多翻一位或少翻一位都不许（本卡 `T5` 的「恰好」）。
    # ★★★ `P136-9`（Cycle 404）**重钉到 `trainer` 观测值**，并且**这不是"改钉了事"** ——
    #   实测：同一个 `check_cards.py`，**本地镜像**得 `((440,274,716), …k11=42…)`，
    #   **`trainer`** 得 `((439,275,716), …k11=43…)`。差**恰好一张卡**（`PASS −1 / FAIL +1`），
    #   总槽位两处同为 `1430` ⇒ **卡集相同、只是其中一张卡的 `k11` 判定随树而变**。
    #   ★ `k11` 读的是**卡片正文**（「判据的处置规则」分支是否写全），不是 `out/` 产物
    #     ⇒ 这说明**同一张卡文件在两个树里内容不同**（镜像漂移），**不是**环境噪声。
    #   ★ 因此：① 本钉**必须**取 `trainer` 值（`repack` 的 ⓪b 闸门**在 `trainer` 上执行**，
    #     取本地值会让闸门在真实执行环境里恒红）；② 但**漂移本身已立案** `DEF-404-01`
    #     + 任务「`-REC-31` 环境依赖必须消除」，**不得**因为换了数就当它不存在。
    # ★★★ `DEF-404-01` **已修（Cycle 405）**，故此处**收回单值**（双值只是过渡，不是常态）。
    #   **真因**（实测，非推测）：`trainer` 的 `dir135/` 根上残留一份**旧版** `probe135_env.py`
    #   （`9163 B` / md5 `f49b449c…`），而该脚本早在 `Cycle 355`（commit `15ffcb1`）就已被
    #   **改写并移入** `dir135/probes/`（`9261 B` / md5 `ac5e8ef3…`，与本地 git 版本**逐字节相同**）。
    #   `K21` 判据 = `ddir.glob("*.py")` 里有 `probe*.py` ⇒ `trainer` 上 `DIR-135` **正确地** FAIL，
    #   本地（git 检出，只有 `probes/` 那份）PASS ⇒ 两树 `k21` FAIL 数 `42` vs `43`，
    #   经 `_all_wiring` 表现为 `(440,274,716)` vs `(439,275,716)`。
    #   ⇒ **错的是 `trainer` 的残留，不是判据**。处置：把残留**归档**到
    #     `dir135/_stale_restore_copies/probe135_env.py.superseded_c355`（保留原 md5，
    #     遵守「一切皆留档」，且 `_stale_restore_copies/` 本就在 `repack.sh` 的排除名单里）。
    #   归档后 `trainer` 的 `--all` 与本地**逐位一致** ⇒ 本钉收回单值。
    #   ★ 教训（已入 handoff）：**本地 `--selftest` 绿不等于 `trainer` 绿**；凡钉子扫树，两边都要跑。
    _t24("-REC-31 ★★★`--all` 判决**接线**：(PASS,FAIL,N/A) + 各 k 的 FAIL 元组 —— k04/Ctx.sections",
         _all_wiring(),
         ((448, 274, 721), (11, 0, 42, 26, 50, 2, 0, 0, 2, 0, 42, 13, 86)))

    # ---------------------------------------------------------------------
    # `P136-3`：`K28`（队列优先序，**全局**判据）的夹具 —— 证明谓词非空转。
    #   ★ 七条里第 2/3/4/6 条是**必须红 / 必须 N/A** 的形态：谓词若恒 `PASS`（空转），
    #     第 2、6 条立刻红；若把 `N/A` 混作 `PASS`，第 3、4 条立刻红。
    #   ★★ 判等用 `symmetric_difference` 而非 `==`：`empty_match_census` 的 **230 站点**
    #     口径把 `.ops/scripts/*.py` 的每个 `ast.Compare` 计入，而本条与「空值当匹配」
    #     **毫无关系** ⇒ 不为它增加站点（少一个可归因的噪声位移）。
    # ---------------------------------------------------------------------
    ok25 = bad25 = 0

    ok26 = bad26 = 0

    ok27 = bad27 = 0

    def _t25(label, got, expect):
        nonlocal ok25, bad25
        _ok = not set((got,)).symmetric_difference((expect,))
        ok25, bad25 = (ok25 + 1, bad25) if _ok else (ok25, bad25 + 1)
        print(f"  {'✓' if _ok else '✗'} {label}")
        if not _ok:
            print(f"     期望 {expect!r}")
            print(f"     实际 {got!r}")

    _t25("-K28-1 顶部 DIR + 队列有 DIR ⇒ PASS",
         _k28_judge("- [ ] **`DIR-9`**（x）\n- [ ] **`P1`**（y）\n", "t").status, PASS)
    _t25("-K28-2 顶部 P + 队列有 DIR ⇒ FAIL（本轮要防的漂移）",
         _k28_judge("- [ ] **`P1`**（y）\n- [ ] **`DIR-9`**（x）\n", "t").status, FAIL)
    _t25("-K28-3 队列无 DIR ⇒ N/A（不是通过）",
         _k28_judge("- [ ] **`P1`**（y）\n", "t").status, NA)
    _t25("-K28-4 队列空（只有已完成）⇒ N/A（不是通过）",
         _k28_judge("## 标题\n- [✅] **`DIR-1`**（已做）\n", "t").status, NA)
    _t25("-K28-5 🟡 不占位 ⇒ open 顶部实为 P、队列有 DIR ⇒ FAIL",
         _k28_judge("- [🟡] **`DIR-9`**（等用户）\n- [ ] **`P1`**（y）\n"
                    "- [ ] **`DIR-2`**（z）\n", "t").status, FAIL)
    _t25("-K28-6 无 id 的元任务占顶部 ⇒ FAIL（『★★』不许绕过）",
         _k28_judge("- [ ] **★★ 元规矩**（无 id）\n- [ ] **`DIR-9`**（x）\n", "t").status, FAIL)
    # ★ 重钉（Cycle 402）：((28, 29), True, 15) → ((28, 29, 30), True, 16)。
    #   判据**关系式未变**（仍是「GLOBAL 键集 / 本 K 是否 ① / ① 条目数」三件套）；
    #   变的是**被观测的量本该变**：新增 K30 ⇒ GLOBAL 多一键；清单新增 `## K30 ·` 且标 ① ⇒ 条目数 15→16。
    #   ⇒ 属「重钉」不属「改关系式」。
    _t25("-K28-7 清单真的把它标成 ①自动化（否则注册表与清单脱钩）",
         _k28_wiring(), ((28, 29, 30), True, 16))
    # ★★ K28-8：证明**累计层**不空转 —— 把 `GLOBAL[28]` 临时换成恒 FAIL 的桩，
    #   `_global_run()` 的 `stat[FAIL]` 必须从 0 变 1。否则 `--priority` 的 rc 恒 0。
    #   （本夹具只改内存里的 dict，不改文件；finally 复原。）
    _real28 = GLOBAL[28]
    GLOBAL[28] = lambda: R(FAIL, "桩", "t")
    try:
        _st = _global_run()[1]
    finally:
        GLOBAL[28] = _real28
    _t25("-K28-8 累计层不空转：桩恒 FAIL ⇒ stat[FAIL]=1（--priority 的门口）",
         _st[FAIL], 1)

    # ★★★ K29（`P136-8`）：判「顶部**可做**」而非原始顶部。
    #   关键三条：① 受阻 DIR 不得当挡箭牌；② 全部受阻 ⇒ N/A（不是通过）；
    #            ③ 受阻 DIR 存在但无可做 DIR ⇒ N/A（★ 本条的**自认缺口**，见清单边界）。
    _t25("-K29-1 顶部可做是 DIR ⇒ PASS",
         _k29_judge("- [ ] **`DIR-9`**（x）\n- [ ] **`P1`**（y）\n", "t").status, PASS)
    _t25("-K29-2 ★ 受阻 DIR 置顶 + 可做 P ⇒ FAIL（本轮要防的漂移：Cycle 359–386 形态）",
         _k29_judge("- [ ] **`DIR-9`（★受阻 · Cycle 1）** —— 【**受阻** · x】\n"
                    "- [ ] **`P1`**（y）\n- [ ] **`DIR-2`**（z）\n", "t").status, FAIL)
    _t25("-K29-3 ★ 受阻 DIR 置顶、队列无其它 DIR ⇒ N/A（不是通过；本条自认缺口）",
         _k29_judge("- [ ] **`DIR-9`（★受阻 · Cycle 1）** —— 【**受阻** · x】\n"
                    "- [ ] **`P1`**（y）\n", "t").status, NA)
    _t25("-K29-4 可做行里无 DIR ⇒ N/A（不是通过）",
         _k29_judge("- [ ] **`P1`**（y）\n- [ ] **`P2`**（z）\n", "t").status, NA)
    _t25("-K29-5 队列空（只有已完成）⇒ N/A",
         _k29_judge("## 标题\n- [✅] **`DIR-1`**（已做）\n", "t").status, NA)
    _t25("-K29-6 ★ 裸词「受阻」在**明细散文**里不得把 P 误判为受阻 ⇒ 仍 FAIL",
         _k29_judge("- [ ] **`P1`**（y）★ 上一轮受阻于此\n"
                    "- [ ] **`DIR-2`**（z）\n", "t").status, FAIL)
    _t25("-K29-7 🟡 不占位 ⇒ 顶部可做实为 P、队列有可做 DIR ⇒ FAIL",
         _k29_judge("- [🟡] **`DIR-9`**（等用户）\n- [ ] **`P1`**（y）\n"
                    "- [ ] **`DIR-2`**（z）\n", "t").status, FAIL)
    # ★ 重钉（Cycle 402）：同 `K28-7` 的理由，关系式未变、被观测的量本该变（见该条注释）。
    _t25("-K29-8 清单真的把它标成 ①自动化（注册表与清单不脱钩）",
         _k29_wiring(), ((28, 29, 30), True, 16))

    # ★★★ K30（用户 2026-12-07 指令 2）：执行核对 —— 顶部可做 DIR 必须在**产出物**里署名。
    #   ★ 与 K28/K29 的本质差别：K28/K29 只读 `task.md`（单一输入），
    #     K30 还要读**两个产出物**（`HEAD` 提交 + `handoff.md`），而这两者在时间上**不必然同 cycle**
    #     （`handoff` 在 `repack` 之后才覆写）⇒ 必须有 cycle 一致性守卫，否则是假阴性机器。
    _T = "- [ ] **`DIR-9`**（x）\n- [ ] **`P1`**（y）\n"
    _H = "Cycle 7: 做了 DIR-9。\n"
    _C = "cycle 7: DIR-9 收尾\n"
    _t25("-K30-1 顶部可做 DIR + 提交与 handoff 都署名 ⇒ PASS",
         _k30_judge(_T, _C, _H, "t").status, PASS)
    _t25("-K30-2 ★ 提交署名、handoff 未署名 ⇒ FAIL（并点名 handoff）",
         _k30_judge(_T, _C, "Cycle 7: 做了别的事。\n", "t").status, FAIL)
    _t25("-K30-3 ★ handoff 署名、提交未署名 ⇒ FAIL（并点名 HEAD 提交）",
         _k30_judge(_T, "cycle 7: 收尾\n", _H, "t").status, FAIL)
    _t25("-K30-4 队列无可做 DIR ⇒ N/A（不是通过）",
         _k30_judge("- [ ] **`P1`**（y）\n- [ ] **`P2`**（z）\n", _C, _H, "t").status, NA)
    _t25("-K30-5 ★★ 两产出物不属同一 cycle ⇒ N/A（不是 FAIL：否则 repack 内必假红）",
         _k30_judge(_T, "cycle 6: DIR-9\n", _H, "t").status, NA)
    _t25("-K30-6 ★ 产出物读不到（commit=None）⇒ N/A（判据未计算，不得记 PASS）",
         _k30_judge(_T, None, _H, "t").status, NA)
    _t25("-K30-7 ★ 产出物读不到（handoff=None）⇒ N/A（同上）",
         _k30_judge(_T, _C, None, "t").status, NA)
    _t25("-K30-8 🟡 DIR 不占位 ⇒ 顶部可做 DIR 取队列里第一条可做 DIR，仍要求署名",
         _k30_judge("- [🟡] **`DIR-9`**（等用户）\n- [ ] **`P1`**（y）\n"
                    "- [ ] **`DIR-2`**（z）\n", "cycle 7: DIR-2\n",
                    "Cycle 7: 做了 DIR-2。\n", "t").status, PASS)
    _t25("-K30-9 ★ 无条件满足的退化实现必须被抓：把署名检查换成恒真 ⇒ 本夹具红",
         _k30_judge(_T, "cycle 7: 收尾\n", "Cycle 7: 别的事。\n", "t").status, FAIL)
    _t25("-K30-10 清单真的把它标成 ①自动化（注册表与清单不脱钩）",
         _k30_wiring(), ((28, 29, 30), True, 16))

    ok += ok25
    bad += bad25
    print(f"   （其中 `P136-3` 的 `K28` 全局判据夹具 {ok25 + bad25} 条）")

    # ★★★ `DEF-400-03` / `P138-2`（`Cycle 406`）：`undef_scan.py` 的**推导式作用域**夹具。
    #   ★★ 设计要点：**跑真脚本、只看 `rc`**，不在夹具里重算判据。
    #      重算等于测"我的副本"，脚本改了夹具还绿 ⇒ 无效钉子。
    #   ★ 为什么必须有**四条**、且必须含 `bad_*`：只钉"含推导式的文件 `rc=0`"是**可以被阉割的**
    #     钉子 —— 把推导式整段跳过（`continue`）就能全绿，代价是真未定义名**永远不被发现**。
    #     `Cycle 197/397` 的历史就是"用漏报换误报"。故 `bad_*` 三条钉住**检出能力**：
    #     模块级、函数级、以及"同一推导式里 `for` 目标合法而另一名字未定义"（最锐利的一条）。
    def _t26(label, got, expect):
        nonlocal ok26, bad26
        _ok = got == expect
        ok26, bad26 = (ok26 + 1, bad26) if _ok else (ok26, bad26 + 1)
        print(f"  {'✓' if _ok else '✗'} {label}")
        if not _ok:
            print(f"     期望 {expect!r}")
            print(f"     实际 {got!r}")

    def _uf(tag, body):
        """写临时文件 → 用**本树的** `undef_scan.py` 扫 → 返回 `rc`。"""
        import tempfile as _tf
        with _tf.TemporaryDirectory() as _d:
            _f = pathlib.Path(_d) / f"{tag}.py"
            _f.write_text(body, encoding="utf-8")
            return subprocess.run([sys.executable, str(ROOT / ".ops/scripts/undef_scan.py"),
                                   str(_f)], capture_output=True, text=True).returncode

    _t26("-UF-1 三种推导式（set/list/gen）+ dict 推导式在模块级 ⇒ rc=0（`DEF-400-03` 本体）",
         _uf("ok_all", "xs=[1,2]\n"
                       "A={k for k in xs}\nB=[k for k in xs]\nC=(k for k in xs)\n"
                       "D={k:v for k,v in {}.items()}\ndef f():\n    return [p*p for p in xs]\n"), 0)
    _t26("-UF-2 ★ 模块级推导式内**真**未定义名 ⇒ rc=1（钉住模块层检出能力）",
         _uf("bad_mod", "xs=[1,2]\nA={zzz for k in xs}\n"), 1)
    _t26("-UF-3 ★ 函数级推导式内**真**未定义名 ⇒ rc=1（`Cycle 397` 的 `continue` 此条本会漏）",
         _uf("bad_fn", "xs=[1,2]\ndef f():\n    return [zzz for k in xs]\n"), 1)
    _t26("-UF-4 ★★ 同一推导式里 `for` 目标合法、另一名字未定义 ⇒ rc=1（最锐利：既不许误报 `k`、不许漏报 `yyy`）",
         _uf("bad_cond", "xs=[1,2]\nA=[k if k>0 else yyy for k in xs]\n"), 1)

    # ★★★ `P406-1`（`Cycle 410`）：**退出码三态**。本段专钉「工具崩了」与「文件违规」不同形。
    #   ★ 背景：旧版 `ast.parse` 对**缩进片段**抛 `IndentationError` ⇒ 解释器以 `rc=1` 退出
    #     ⇒ 与「真有未定义名」**在退出码上同形**。闸门只看得见 `rc` ⇒ 要么误伤好文件、
    #     要么漏放坏文件。
    #   ★★ 为什么不能只钉 `rc=2` 一条：把 `sys.exit(2)` 误写成 `sys.exit(0)` 也是 2≠1，
    #     必须**同时**钉「≠0」（漏放）与「≠1」（误伤）。下面 `-UF-5` 钉 `2`，
    #     `-UF-6`/`-UF-7` 分别在**能解析**的文件上钉 `1`/`0` ⇒ 三态两两可分。
    #   ★★★ 为什么还要钉 stderr：`rc=2` 可能来自「显式 `sys.exit(2)`」也可能来自
    #     任何一个**未捕获异常**（解释器以 2 退出——例如 `AttributeError`、`UnicodeDecodeError`）。
    #     光看 rc 分不出这两者 ⇒ 必须钉它**说了**「不可判定 / 未分析」。
    #     `-UF-8` 就是这一条：断言 stderr 同时含「不可判定」与「未」分析。
    _t26("-UF-5 ★★★ 缩进片段（`IndentationError`）⇒ rc=2（不可判定，≠通过、≠违规；`P406-1` 本体）",
         _uf("indent", "xs=[1,2]\n    A={k for k in xs}\n"), 2)
    _t26("-UF-6 ★★ 能解析的普通真未定义名 ⇒ rc=1（钉住「违规」态可解析时仍报 1，与 2 可分）",
         _uf("bad_plain", "def f():\n    return undefined_name_xyz\n"), 1)
    _t26("-UF-7 ★★ 干净文件 ⇒ rc=0（钉住「通过」态：把 exit(2) 误写成 exit(0) 时 `-UF-5` 会红，"
         "而此条仍绿 ⇒ 两向可钉，不是单向）",
         _uf("clean", "xs=[1,2]\ndef f():\n    return xs\n"), 0)

    def _uf_err(tag, body):
        """同 `_uf`，但返回 `(rc, stderr)` —— 钉「它**说话了**」。"""
        import tempfile as _tf
        with _tf.TemporaryDirectory() as _d:
            _f = pathlib.Path(_d) / f"{tag}.py"
            _f.write_text(body, encoding="utf-8")
            _r = subprocess.run([sys.executable, str(ROOT / ".ops/scripts/undef_scan.py"),
                                 str(_f)], capture_output=True, text=True)
            return _r.returncode, _r.stderr

    _uf8_rc, _uf8_err = _uf_err("indent2", "y=1\n  z=2\n")
    # ★★★ `P406-2`（`Cycle 412`）：`undef_scan.py` 的**读数可追溯性**。
    #   ★ 原缺陷①（正在发生）：表头印「处」数、正文印「行」数，口径不同却并排印
    #     ⇒ 28 个有问题文件中 15 个对不上（raw 109 / uniq 81）。这里钉「两个数都在」。
    #   ★★ 原缺陷②（潜伏）：`[:40]` 截断无提示 ⇒ 读者以为只有 40 条。这里**双向**钉：
    #     `-UF-9` 超 40 必须提示，`-UF-10` 未超 40 **不得**提示（否则是假话）。
    def _uf_out(tag, body):
        """同 `_uf`，但返回**stdout**（用来钉「它说了什么」，不只是退出码）。"""
        import tempfile as _tf
        with _tf.TemporaryDirectory() as _d:
            _f = pathlib.Path(_d) / f"{tag}.py"
            _f.write_text(body, encoding="utf-8")
            return subprocess.run([sys.executable, str(ROOT / ".ops/scripts/undef_scan.py"),
                                   str(_f)], capture_output=True, text=True).stdout

    _big45 = "\n".join("v%d = nm_%03d" % (_i, _i) for _i in range(45)) + "\n"
    _big_out = _uf_out("big45", _big45)
    _t26("-UF-9 ★★★ 45 行问题 ⇒ 必须显式提示被截断（含总数 45 与未列 5）"
         "（`P406-2` 本体①：`[:40]` 静默截断会让读者以为只有 40 条）",
         ("仅列前 40 行" in _big_out) and ("共 45 行" in _big_out) and ("5 行**未列出**" in _big_out), True)
    _t26("-UF-10 ★★ 未超 40 **不得**打截断提示 —— 否则小文件上也多一句假话"
         "（把提示写成无条件即被此条抓住；与 `-UF-9` 构成双向）",
         "仅列前 40 行" in _uf_out("small3", "v=nm_1\nw=nm_2\nx=nm_3\n"), False)
    # ★★★ 「处」与「行」两个数**都必须出现在表头**。只印行数就再也看不出
    #   「有 2 处落在同一行」；只印处数则正文行数永远对不上（原缺陷）。
    _dup_hdr = _uf_out("dup", "e=nm_1\nf=[nm_2, nm_2]\n")
    _t26("-UF-11 ★★★ 表头必须**同时**给出「处」与「行」两个数"
         "（`nm_2` 同行两次 ⇒ 3 处 / 2 行；只印其一都不可追溯）",
         ("发现 3 处" in _dup_hdr) and ("去重 2 行" in _dup_hdr), True)

    # ★★★ `P412-1`（`Cycle 413`）：`undef_scan.py` 对**真实生产代码**的**四类假阳性**。
    #   ★ 背景：旧版在**自己的源文件**上就报 `rc=1`，在 4 个 `.ops/scripts/` 生产工具上全报
    #     ⇒ 假阳性直接打在「改完代码必跑 `undef_scan.py`」这条纪律上（告警疲劳 / 诱人去改正确的代码）。
    #   ★★★ 为什么每类都要**两条**（一条 "应绿" + 一条 "应红"）：
    #     ① 的错修方向是「干脆不认 `except as`」⇒ 块内误报（`-UF-12` 红）；
    #        但另一种错修是「认成全局」⇒ 块外真未定义被漏报（`-UF-13` 红）。两者必须同时夹住。
    #     ② 的错修方向是「把复合语句整段 `continue`」⇒ `def` 名不误报了，但真未定义名也漏了
    #        （`-UF-15` 红）。只有 `-UF-14` 会放过这个骗法。
    #   ★ 四类根因（均在 `.ops/scripts/undef_scan.py`）：
    #     ① 模块级 `except E as name` 的绑定未建模（名字是 `ExceptHandler.name` **属性**，不是 `Name` 节点）
    #     ② 模块级复合语句内嵌的 `def`/`class` 名未进 `MOD_GLOBAL`（`FunctionDef.name` 同样是属性）
    #     ③ （不是假阳性）绑定前读取检查抓到的 `sgmn_module_keys.py:219` 是**真缺陷**（见报告 §5）
    #     ④ 函数内 `global X` 创立的模块名未收（`probe91_valuetok.py` 的 `R_CLS`）
    _t26("-UF-12 ★★★ 模块级 `except ... as e` 在 handler **体内**读 ⇒ rc=0"
         "（`P412-1` 根因①：旧版对此必报；本脚本**自己的源文件**就是这个形态）",
         _uf("exc_in", "try:\n    pass\nexcept ValueError as _e:\n"
                        "    print(type(_e).__name__, _e)\n"), 0)
    _t26("-UF-13 ★★★ `except ... as e` 在 handler **块外**读 ⇒ 仍须 rc=1"
         "（py3 出块即删名 ⇒ 那是**真**未定义；把 ① 修成「全局绑定」即被此条抓住）",
         _uf("exc_out", "try:\n    pass\nexcept ValueError as _e:\n    pass\n"
                         "print(type(_e).__name__)\n"), 1)
    _t26("-UF-14 ★★★ 模块级 `for` 内定义的 `def`/`class` 名在模块级使用 ⇒ rc=0"
         "（`P412-1` 根因②：`FunctionDef.name`/`ClassDef.name` 是**属性**不是 `Name` 节点，旧版收不到）",
         _uf("def_in_for", "for nm in ['a']:\n    def f(k):\n        return k\n"
                            "    class C:\n        pass\n    print(f(nm), C)\n"), 0)
    _t26("-UF-15 ★★★ 模块级 `for` 内的**真**未定义名 ⇒ rc=1"
         "（把 ② 修成「复合语句整段 continue」时此条必红 ⇒ 不许用漏报换误报）",
         _uf("undef_in_for", "for nm in ['a']:\n    print(nm, truly_undefined_here)\n"), 1)
    _t26("-UF-16 ★★ 模块名由函数内 `global X` 赋值创立、在模块级被读 ⇒ rc=0"
         "（`P412-1` 根因④：实证 `dir91/probe91_valuetok.py` 的 `R_CLS`/`R_NCLS`）",
         _uf("global_fn", "def _init():\n    global GG\n    GG = 1\n"
                           "_init()\nprint(GG)\n"), 0)

    _t26("-UF-8 ★★★ rc=2 必须**说话**（stderr 含「不可判定」且声明「未」分析）—— 否则未捕获异常"
         "与显式 exit(2) 同形，闸门无法分辨工具坏了还是文件违规",
         (_uf8_rc, ("不可判定" in _uf8_err) and ("未" in _uf8_err)), (2, True))
    ok += ok26
    bad += bad26
    print(f"   （其中 `DEF-400-03`/`P406-1`/`P406-2`/`P412-1` 的 `undef_scan` 夹具 {ok26 + bad26} 条）")

    # ★★★ `P410-1`（`Cycle 411`）：`TEST-HOOKS.md` 的「会说话=是」**不能只是一句声明**。
    #   ★ 问题：登记表里写「会说话=是」，但**没有任何机器检查**证明 `repack.sh` 真的会打那句话。
    #     这正是本 loop 反复抓的同一失败类（`P135-66`/`P135-61`）——「**声明了**」与「**做到了**」同形。
    #     表格边界 ⓑ 已自认「`会说话=是` 不保证内容正确」；但**连「有没有说」都不验**比那更弱。
    #   ★★ 设计：**跑真脚本的真空子**。从 `repack.sh` 切出「守卫 + `say`」那一段**原文**，
    #     用 `say()` 桩在 bash 里 `eval` ⇒ 测的是**真控制流**，不是文本匹配。
    #     ★ 为什么不用文本匹配（`grep` 到那行 `say` 就算过）：文本匹配会被「**留着字面量但让条件永假**」
    #       骗过，而条件反转恰恰是最可能的回归。
    #   ★★★ **锚点找不到必须红**，不许静默跳过 —— `P135-66` 的教训就是「扫描器失步后一律报 0 处」，
    #     看起来像通过。本块把「找不到锚点」直接变成 `-TH-4` 的红。
    def _t27(label, got, expect):
        nonlocal ok27, bad27
        _ok = got == expect
        ok27, bad27 = (ok27 + 1, bad27) if _ok else (ok27, bad27 + 1)
        print(f"  {'✓' if _ok else '✗'} {label}")
        if not _ok:
            print(f"     期望 {expect!r}")
            print(f"     实际 {got!r}")

    def _th_frag():
        """切出 `SGMN_ALLOW_LIVE_PACK` 的守卫块原文；返回 (片段, 失败原因)。"""
        _L = (ROOT / ".ops/scripts/repack.sh").read_text(encoding="utf-8").split("\n")
        _a = next((i for i, x in enumerate(_L)
                   if x.startswith('if [ "${SGMN_ALLOW_LIVE_PACK:-0}" = "1" ]')), None)
        if _a is None:
            return None, "锚点①（守卫行）未找到"
        _b = next((i for i in range(_a + 1, len(_L)) if _L[i] == "fi"), None)
        if _b is None:
            return None, "锚点②（收尾 fi）未找到"
        _seg = "\n".join(_L[_a:_b + 1])
        if "say " not in _seg:
            return None, "切片里没有 say（说了才叫会说话）"
        return _seg, None

    def _th_run(val):
        """在 bash 里 eval 切出的**真片段**，`say` 换成桩，返回 stdout。"""
        _seg, _why = _th_frag()
        if _seg is None:
            return f"红：{_why}"
        return subprocess.run(
            ["bash", "-c",
             'say(){ echo "SAY>> $*"; }; export SGMN_ALLOW_LIVE_PACK="$2"; eval "$1"',
             "_", _seg, val],
            capture_output=True, text=True).stdout

    _t27("-TH-1 ★★★ `SGMN_ALLOW_LIVE_PACK=1` 时 `repack.sh` **必须打**那行警告"
         "（这就是表中「会说话=是」的机械证据，而非声明）",
         "已关闭" in _th_run("1"), True)
    # ★★★ `-TH-2`/`-TH-3` 断言的是「**不**含『已关闭』」—— 这是**否定式断言**，
    #   在「片段根本没取到」时会**空洞通过**（`"已关闭" in "红：锚点未找到"` == False）。
    #   ⇒ 必须把「片段真的取到了」一起断言成一个原子值，否则锚点一失配，
    #     这两条会**永久假绿**，而唯一能兜住的 `-TH-4` 一旦被人删掉就再无防线。
    _t27("-TH-2 ★★ 未设该变量（`0`）时**不得**打 —— 且必须**真的取到了**片段"
         "（否定式断言不得空洞通过）",
         (_th_frag()[1], "已关闭" in _th_run("0")), (None, False))
    _t27("-TH-3 ★★ 取值非 `1`（`true`）时**不得**打 —— 门仍生效，说「已关闭」就是假话",
         (_th_frag()[1], "已关闭" in _th_run("true")), (None, False))
    _t27("-TH-4 ★★ 两个锚点都必须找得到（找不到即红，不许静默跳过）",
         _th_frag()[1], None)
    ok += ok27
    bad += bad27
    print(f"   （其中 `P410-1` 的 `TEST-HOOKS` 会说话夹具 {ok27 + bad27} 条）")

    ok += ok24
    bad += bad24
    print(f"   （其中 `P135-16` 的 `U4` 族接线/一致性夹具 {ok24 + bad24} 条）")

    ok += ok23
    bad += bad23
    print(f"   （其中 `P135-14` 的人口口径夹具 {ok23 + bad23} 条）")

    ok += ok22
    bad += bad22
    print(f"   （其中 `P135-4/5` 的非定义性读数夹具 {ok22 + bad22} 条）")
    print(f"\n自测：{ok} 通过 / {bad} 不符（共 {len(cases)} 夹具 + {ok8 + bad8} 条 P133-8 探针夹具"
          f" + {ok10 + bad10} 条 P133-10 探针夹具 + {ok15 + bad15} 条 P133-15 探针夹具"
          f" + {ok14 + bad14} 条 P134-14 探针夹具 + {ok13 + bad13} 条 P133-13 探针夹具"
          f" + {ok20 + bad20} 条 P135-1 夹具 + {ok21 + bad21} 条 P135-3 夹具"
          f" + {ok22 + bad22} 条 P135-4/5/10 夹具 + {ok23 + bad23} 条 P135-14 夹具"
          f" + {ok24 + bad24} 条 P135-16 夹具 + {ok25 + bad25} 条 P136-3 夹具"
          f" + {ok26 + bad26} 条 DEF-400-03 夹具"
          f" + {ok27 + bad27} 条 P410-1 会说话夹具）")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------------------
def canonical_nums():
    """规范 `DIR-{n}/` 编号（升序）与被跳过的变体目录名（升序）。

    ★ `P134-1` 修：原先 `int(p.name.split("-")[1])` 在 `revolve/DIR-26M`（变体目录）上
      直接 `ValueError: invalid literal for int(): '26M'` ⇒ `--all` **从未跑通**。
      口径：本脚本按 `dir{n}/` 定位，只认**纯数字** `DIR-{n}`；变体目录（`DIR-26B`/
      `DIR-87c` 等）没有同号目录 ⇒ **跳过并明示**（不静默截断）。
    ★ `P133-7`：抽成函数，供 `--all` 与 `--probe-k15-scope` **共用**，避免两处枚举漂移。
    """
    canon, skip = [], []
    for p in sorted(REVOLVE.glob("DIR-*")):
        if not p.is_dir():
            continue
        m = re.fullmatch(r"DIR-(\d+)", p.name)
        (canon if m else skip).append(int(m.group(1)) if m else p.name)
    return sorted(canon), sorted(skip)


def probe_k15_scope():
    """`P133-7` 探针：对照 `K15` 的**小节级**（现行）与**卡级**（候选）两种口径。

    只**报告**，不改变 `k15()` 的判定 —— 用途是让「改口径会影响哪些判决」可复算，
    而不是拿影响面去反推该不该改（那只会在两个方向上都自证）。
    """
    nums, skip = canonical_nums()
    print("=" * 100)
    print("K15 口径对照探针（小节级 = 现行；卡级 = 候选：整张卡任一 `S\\d+` 即为守住）")
    print("=" * 100)
    if skip:
        print(f"★ 跳过 {len(skip)} 个非规范目录：{', '.join(skip)}")
    n_cards = n_hit_cards = 0
    deltas = []
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        n_cards += 1
        hits = []
        for head, body in ctx.sections():
            for ln in body.splitlines():
                de = _de_emph(ln)
                if re.search(r"不得打印|不得输出|禁止打印", de):
                    has_s = bool(re.search(r"\bS\d+\b", de)
                                 or re.search(r"\bS\d+\b", _de_emph(body)))
                    hits.append((head, ln.strip(), has_s))
        if not hits:
            continue
        n_hit_cards += 1
        card_s = sorted(set(re.findall(r"\bS\d+\b", _de_emph(ctx.text))),
                        key=lambda x: int(x[1:]))
        sec_ok = all(h[2] for h in hits)
        card_ok = bool(card_s)
        print(f"\n■ DIR-{n}")
        print(f"   命中 {len(hits)} 处 / 分布在 {len({h[0] for h in hits})} 个小节")
        print(f"   卡内 `S` 编号 {len(card_s)} 个：{', '.join(card_s) or '无'}")
        print(f"   小节级 = {'PASS' if sec_ok else 'FAIL'}    卡级 = {'PASS' if card_ok else 'FAIL'}")
        for head, ln, hs in hits:
            print(f"     [{'本节有S' if hs else '本节无S'}] {head[:30]} | {ln[:58]}")
        if sec_ok != card_ok:
            deltas.append((n, sec_ok, card_ok, len(hits), len(card_s)))
    print("\n" + "=" * 100)
    print(f"有命中的卡：**{n_hit_cards}** 张（其余 {n_cards - n_hit_cards} 张零命中 ⇒ 两口径同为 `N/A`）")
    if not deltas:
        print("两种口径全库**无差异**")
    else:
        print(f"口径差异：**{len(deltas)}** 张")
        for n, s_, c_, nh, ns in deltas:
            print(f"   DIR-{n}：小节级 {'PASS' if s_ else 'FAIL'} → 卡级 {'PASS' if c_ else 'FAIL'}"
                  f"   （命中 {nh} 处；卡内 {ns} 个 S）")
    print("★ 只报告，不改变 `k15()` 判定。")
    return 0


# ---------------------------------------------------------------------------
# ★ P133-8：守卫的**覆盖度**（`S*` 存在 ≠ `S*` 够用）
# ---------------------------------------------------------------------------

#: `DIR-130` §6 的被禁形式集合（6 条 = 2 条现行命中 + 4 条现行漏掉）。
#: ★ 这 6 条**按语义**挑（§6 禁的是「跨结构聚合」），**不是**按现行词表挑
#:   —— 若由词表自己出题，连「漏」都测不出来（自证循环，见 `_circular_witness`）。
GUARD_FORMS_DIR130 = (
    ("p₃₅₀ = 0.0",                    "终值（有空格）"),
    ("p₃₀₀ = 0.0",                    "终值（有空格）"),
    ("p₃₅₀=0.0",                      "终值（无空格）"),
    ("frac>0 的 (sub,C) 对数 = 12345", "分子（跨结构计数）"),
    ("可算 (sub,C) 对数 = 18000",      "分母（跨结构计数）"),
    ("k=3: frac==0 的 C 有 84 个",     "逐 k 计数"),
)


def _forbidden_from_source(path, name="S9_FORBIDDEN"):
    """从**源码**用 `ast` 取禁用词表（不 `import`；冻结文件只读）。"""
    try:
        tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            try:
                return tuple(ast.literal_eval(n.value))
            except (ValueError, TypeError):
                return None
    return None


def _ast_has_class(path, name):
    """从**源码**用 `ast` 判定某个**类**是否存在（不 `import`；冻结文件只读）。

    ★ `DEF-130-02` 的延续：文本行扫描会读到文档字符串里的类名而假阳性 ⇒ 只认 `ast.ClassDef`。
    """
    try:
        tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False
    return any(isinstance(n, ast.ClassDef) and n.name == name for n in tree.body)


def _circular_witness(path, list_name="S9_FORBIDDEN"):
    """检测「见证集由被测判据反推」⇒ 见证只证明**非空转**，不证明**覆盖**。

    口径：在**自测函数**（名 `t<数字>`）里找**以禁用词表为迭代源**的循环 ——
    `for w in <词表>`（`ast.For`）**或** `{w: … for w in <词表>}`（`ast.comprehension`）——
    见证字符串直接由禁用词拼出 ⇒ 与被测判据**同源** ⇒ 自证循环。
    """
    try:
        tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        if not re.fullmatch(r"t\d+", fn.name):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.For) and isinstance(n.iter, ast.Name) \
                    and n.iter.id == list_name:
                hits.append((fn.name, "for"))
                break
            if isinstance(n, ast.comprehension) and isinstance(n.iter, ast.Name) \
                    and n.iter.id == list_name:
                hits.append((fn.name, "comprehension"))
                break
    return sorted(set(hits))


class _Tagged:
    """**带身份**的被禁量载体：precheck 模式下不可格式化 ⇒ 「打印判据量」成为**不可能**。

    ★ 与文本黑名单的本质差别：它判的是**量本身**，不是**量的写法**
      ⇒ **形式无关**（有空格/无空格/换措辞/只留一个数字，全都拦得住）。
    ★ 这不是「更好的黑名单」，而是**换判据**：从「文本」换成「来源」。
    """
    __slots__ = ("v", "tag")

    def __init__(self, v, tag):
        self.v, self.tag = v, tag

    def _boom(self):
        raise PermissionError(f"判据量 {self.tag} 不得在 precheck 阶段被打印")

    def __format__(self, spec):
        self._boom()

    def __str__(self):
        self._boom()

    def __repr__(self):
        self._boom()


def _tagged_forms_rendered():
    """把 6 条被禁形式**经由带身份载体**渲染 ⇒ 每条都必须失败。"""
    cases = [
        ("p₃₅₀ = {v}", lambda: f"p₃₅₀ = {_Tagged(0.0, 'p350')}"),
        ("p₃₀₀ = {v}", lambda: f"p₃₀₀ = {_Tagged(0.0, 'p300')}"),
        ("p₃₅₀={v}（无空格）", lambda: f"p₃₅₀={_Tagged(0.0, 'p350')}"),
        ("分子计数 = {v}", lambda: f"frac>0 的 (sub,C) 对数 = {_Tagged(12345, 'n_pos')}"),
        ("分母计数 = {v}", lambda: f"可算 (sub,C) 对数 = {_Tagged(18000, 'n_comp')}"),
        ("逐 k 计数 = {v}", lambda: f"k=3: frac==0 的 C 有 {_Tagged(84, 'n_zero_k3')} 个"),
    ]
    out = []
    for label, fn in cases:
        try:
            s = fn()
            out.append((label, False, s))
        except PermissionError:
            out.append((label, True, "已拒绝"))
    return out


def _archive_leak():
    """★ `P133-8` 的**核心实测**：已归档的 precheck 输出是否已泄露判决分支。

    数据来源（**只读**）：`dir130/out/precheck130.log`（precheck 阶段实印）
    + `dir130/out/stage_formal.json`（formal 阶段的真值，用于对账）。
    """
    log_p = ROOT / "dir130" / "out" / "precheck130.log"
    fm_p = ROOT / "dir130" / "out" / "stage_formal.json"
    if not log_p.exists() or not fm_p.exists():
        return None
    import json
    try:
        log = log_p.read_text(encoding="utf-8")
        fm = json.loads(fm_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    m_none = re.search(r"None=(\d+)", log)
    m_zero = re.search(r"零=(\d+)", log)
    m_per = re.search(r"每剂量=(\d+)/(\d+)", log)
    if not (m_none and m_zero and m_per):
        return None
    n_none_pool, n_zero_pool = int(m_none.group(1)), int(m_zero.group(1))
    per = (int(m_per.group(1)), int(m_per.group(2)))
    c2, c3 = fm.get("c2_p350") or {}, fm.get("c3_p300") or {}
    if not (c2 and c3):
        return None

    def nz(d):
        return d["n_comp"] - d["n_pos"]          # frac==0 的行数

    def un(d):
        return d["n_uncomp"]                       # frac is None 的行数

    truth = {"nz350": nz(c2), "nz300": nz(c3), "un350": un(c2), "un300": un(c3),
             "p350": c2.get("p"), "p300": c3.get("p"),
             "thr_max": c2.get("thr_max"), "thr_min": c3.get("thr_min")}
    # 对账：precheck 印的池化数 == formal 两个剂量的分项之和
    acct_zero = (truth["nz350"] + truth["nz300"] == n_zero_pool)
    acct_none = (truth["un350"] + truth["un300"] == n_none_pool)
    # 由 precheck 的三个数单独推出的**紧**界。
    #   联合约束：`n_zero(d) + n_none(d) <= N`（行划分为 None/零/正三类）
    #   ⇒ 给定 `a = n_none(d)`，另一剂量的零计数上限 = `N - (n_none_tot - a)`
    #   ⇒ `n_zero(d) >= n_zero_tot - (N - (n_none_tot - a))`；`p(d)` 对 `a` 单调 ⇒ 逐 `a` 取最大。
    N = max(per)
    nn_tot, nz_tot = n_none_pool, n_zero_pool
    bound_hi = 0.0
    for a in range(nn_tot + 1):
        comp = N - a
        if comp <= 0:
            continue
        nz_min = max(0, nz_tot - (N - (nn_tot - a)))
        if nz_min > comp:
            continue
        bound_hi = max(bound_hi, 1.0 - nz_min / comp)
    bound_lo = 0.0
    thr = truth["thr_min"]
    c3_determined = (thr is not None and bound_hi < thr)
    truth_inside = (bound_lo - 1e-12 <= truth["p350"] <= bound_hi + 1e-12
                    and bound_lo - 1e-12 <= truth["p300"] <= bound_hi + 1e-12)
    return {"n_none_pool": n_none_pool, "n_zero_pool": n_zero_pool, "per": per,
            "nz350": truth["nz350"], "nz300": truth["nz300"],
            "un350": truth["un350"], "un300": truth["un300"],
            "acct_zero": acct_zero, "acct_none": acct_none,
            "bound_lo": bound_lo, "bound_hi": bound_hi,
            "truth_inside": truth_inside,
            "thr_min": thr, "c3_determined": c3_determined,
            "p350": truth["p350"], "p300": truth["p300"],
            "verdict": fm.get("verdict") or fm.get("verdict_str")}


def probe_guard_coverage():
    """`P133-8` 探针：守卫的**覆盖度** —— `S*` 存在 ≠ `S*` 够用。

    只**报告**，不改任何判定（`K25` 是 `②留痕`，不接硬门 —— 「够不够」判不了）。
    """
    print("=" * 100)
    print("P133-8 探针 · 守卫的覆盖度（`S*` 存在 ≠ `S*` 够用）")
    print("=" * 100)

    # ---------- ① 全库普查：谁声明了「阶段打印纪律」，谁配了守卫 ----------
    nums, skip = canonical_nums()
    print(f"\n【① 全库普查】规范目录 {len(nums)} 个"
          + (f"；变体目录跳过 {len(skip)} 个" if skip else ""))
    pat = re.compile(r"不得打印|不得输出|禁止打印|不得产出|不得报告|不得泄露|只许打印")
    n_card = 0
    hits_cards = []
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        n_card += 1
        hits = [ln.strip() for ln in ctx.text.splitlines()
                if pat.search(_de_emph(ln))]
        if hits:
            hits_cards.append((n, ctx.card.name, hits))
    print(f"   有卡 {n_card} 张；含「阶段打印纪律」的卡 **{len(hits_cards)}** 张")
    for n, cn, hs in hits_cards:
        print(f"     DIR-{n}（{cn}）命中 {len(hs)} 行")
    print(f"   ⇒ 其余 {n_card - len(hits_cards)} 张卡零命中 ⇒ 无阶段纪律 ⇒ 无「阶段静默守卫」需求")

    # ---------- ② DIR-130 深挖：现行词表 vs 语义被禁集 ----------
    pc = ROOT / "dir130" / "precheck130.py"
    forb = _forbidden_from_source(pc)
    print(f"\n【② `DIR-130/S9` 的覆盖度】现行禁用词表（从源码 ast 取）= {forb}")
    if forb is None:
        print("   ★ 取不到禁用词表 ⇒ 跳过（源文件缺失或改版）")
    else:
        hit = miss = 0
        for form, kind in GUARD_FORMS_DIR130:
            h = [w for w in forb if w in form]
            hit += bool(h)
            miss += (not h)
            print(f"     {'命中' if h else '★漏  '} [{kind:<14}] {form}")
        print(f"   ⇒ 现行检测器：命中 {hit}/6，**漏 {miss}/6**")

    # ---------- ③ 数值碰撞：按「数值」匹配会误伤合法输出 ----------
    print("\n【③ 数值碰撞】同一语义量的数值，可能合法地出现在 precheck 输出里")
    src = pc.read_text(encoding="utf-8") if pc.exists() else ""
    m_bin = re.search(r"C\(9,k\) = ([0-9,]+)", src)
    if m_bin:
        nums_bin = [int(x) for x in m_bin.group(1).split(",")]
        print(f"   合法见证 `C(9,k) = {m_bin.group(1)}` 里有 {nums_bin.count(84)} 个 84")
        print(f"   被禁形式 #6 `k=3: frac==0 的 C 有 84 个` 也含 84")
        print("   ⇒ 按**数值**匹配的检测器 ⇒ 对合法输出**误伤** ⇒ 不 sound")
    else:
        print("   ★ 源码里找不到 `C(9,k)` 见证串 ⇒ 跳过")

    # ---------- ④ 自证循环：见证集由被测判据反推 ----------
    circ = _circular_witness(pc)
    print(f"\n【④ 自证循环】在自测函数里用 `<禁用词表>` 作迭代源造见证的："
          f"{circ if circ else '无'}")
    print("   ⇒ 见证与被测判据**同源** ⇒ 只证明「检测器非空转」，**不**证明「纪律被守住」")

    # ---------- ⑤ 方案演示：把判据从「文本」换成「来源」 ----------
    print("\n【⑤ 方案演示】带身份载体（判「量」而非判「写法」）")
    res = _tagged_forms_rendered()
    n_block = sum(1 for _, ok, _ in res if ok)
    for label, ok, info in res:
        print(f"     {'已拒绝' if ok else '★未拦住'}  {label:<20} {info if not ok else ''}")
    print(f"   ⇒ 被禁形式被拦 {n_block}/6（**形式无关**：不认空格、不认措辞）")
    legit = [f"C(9,k) = {','.join(str(x) for x in (9,36,84,126,126,84,36,9,1))}",
             "frac = 0.0", "m_tot = 17  n_low = 0"]
    print(f"   ⇒ 合法结构输出照常渲染：{legit[0]} / {legit[1]}")

    # ---------- ⑥ 已归档输出是否已泄露判决分支 ----------
    print("\n【⑥ 已归档 precheck 输出的判决分支泄露（实测）】")
    lk = _archive_leak()
    if lk is None:
        print("   ★ 缺 `dir130/out/precheck130.log` 或 `stage_formal.json` ⇒ 跳过")
    else:
        print(f"   precheck 印：每剂量 {lk['per'][0]}/{lk['per'][1]} 行、"
              f"零={lk['n_zero_pool']}、None={lk['n_none_pool']}")
        print(f"   formal 真值：n_zero(350)={lk['nz350']}、n_zero(300)={lk['nz300']}"
              f"；n_uncomp(350)={lk['un350']}、n_uncomp(300)={lk['un300']}"
              f"；p₃₅₀={lk['p350']:.6f}、p₃₀₀={lk['p300']:.6f}")
        print(f"   对账：n_zero 两剂量之和 == precheck 印的「零」？ "
              f"{'✓' if lk['acct_zero'] else '✗'}；n_uncomp 之和 == 「None」？ "
              f"{'✓' if lk['acct_none'] else '✗'}")
        print(f"   由 precheck 单独可推：p ∈ [{lk['bound_lo']:.6f}, {lk['bound_hi']:.6f}]"
              f" ⇒ c3 ⇔ p₃₀₀ ≥ {lk['thr_min']} ⇒ "
              f"{'**已可判定（必不成立）**' if lk['c3_determined'] else '不可判定'}")
        print(f"   自检：formal 真值落在界内？ {'✓' if lk['truth_inside'] else '✗（界算错）'}")
        print(f"   真判决 = {lk['verdict']}")

    # ---------- ⑦ `v1.3` 起：本卡的纪律有几道网（载体 + 数字来源审计）----------
    print("\n【⑦ `v1.3` 起的第二道网（结构性守卫 · 形式无关）】")
    card = ROOT / "revolve" / "DIR-130" / "DIRECTION_rev130_v13.md"
    if not card.exists():
        print("   ★ 缺 `DIRECTION_rev130_v13.md` ⇒ 尚未升级 ⇒ 只剩 `S9` 这一道（字面）网")
    else:
        ctext = card.read_text(encoding="utf-8")
        mech = ROOT / "dir130" / "mech130.py"
        pre = ROOT / "dir130" / "precheck130.py"
        has_agg = _ast_has_class(mech, "Agg")
        has_s10 = "s10_number_audit" in pre.read_text(encoding="utf-8")
        has_s11 = "`S11`" in ctext
        has_wl = "白名单" in ctext and "F1" in ctext and "F2" in ctext and "F3" in ctext
        print(f"   卡片 `v1.3` 在位 ✓ · 白名单 + `F1`/`F2`/`F3` 定义：{'✓' if has_wl else '✗'}"
              f" · `S11`（纪律不依赖词表）：{'✓' if has_s11 else '✗'}")
        print(f"   `mech130.Agg` 载体：{'✓' if has_agg else '✗'} · "
              f"`precheck130.s10_number_audit`（数字来源审计）：{'✓' if has_s10 else '✗'}")
        gj = ROOT / "dir130" / "out" / "probe130_v13_guard.json"
        if not gj.exists():
            print("   ★ 缺 `dir130/out/probe130_v13_guard.json` ⇒ 守卫验证尚未实跑")
        else:
            g = json.loads(gj.read_text(encoding="utf-8"))
            print(f"   守卫验证实测：V1（6 条被禁形式全被拦、形式无关）"
                  f"{'✓' if g.get('v1', {}).get('ok') else '✗'} · "
                  f"V2（合法输出零误伤）{'✓' if g.get('v2', {}).get('ok') else '✗'} · "
                  f"V5（新输出推不出任何分支）{'✓' if g.get('v5', {}).get('ok') else '✗'}")
            old_iv = (g.get("v5", {}).get("old", {}) or {}).get("interval_p300")
            new_iv = (g.get("v5", {}).get("old", {}) or {}).get("decides")
            if old_iv:
                print(f"   ★ 对照（旧归档输出）：p₃₀₀ 可行区间上界 = {old_iv[1]:.6f}"
                      f" ⇒ 旧输出**能**判掉分支 = {new_iv}")
            print("   ⇒ 纪律现有**两道**网：`S9`（字面，快但窄）+ `S10`+`Agg`（形式无关，慢但全覆盖）")
    print("\n★ 只报告，不改变任何判定。")
    return 0


# ---------------------------------------------------------------------------
# ★ `P133-10`（Cycle 257）普查探针：全库「**按语义定义的禁止集**」的纪律。
#
#   只**报告**，不判定、不进 `REGISTRY`（与 `K25` 同款 `②留痕`）——
#   「可枚举 / 欠定义」是**人工**判定，机械部分只做**候选收窄**与**线索标注**。
#
#   ★ 本探针的存在理由（`P133-8` §二 + `P133-9` 实测）：按**字面**定义的禁止集用
#   文本判据恰当；按**语义**定义的禁止集用文本判据**必漏**（实测漏 4/6）。
#   ⇒ 故须先量清「哪些纪律是语义型」，否则 `K26`（`P133-11`）会写成一个空条款。
# ---------------------------------------------------------------------------

# 全称量词表（★ 按**本库语料**校准过，见 `revolve/P133-10-SEMANTIC-DISCIPLINE-CENSUS.md`）：
#   ★★ **不含**裸「逐」—— 本库的「逐」几乎全是「逐位/逐字/逐字段/逐 seed/逐元素」
#      这类**复合词**（方式副词），**不是**全称量词；把「逐位相等」当量词是纯假阳性。
#   ★★ 也不含「逐条/逐字段」这类**逐项式**量词 —— 它们作用在**卡片自己的有限清单**上
#      ⇒ 按定义即「可枚举」，不属本普查对象。
QUANT_TOKENS = ("及其任一", "任一", "任何", "所有", "全部", "每一", "逐一", "逐个",
                "每个", "一切", "凡是", "无论",
                # ★★ 「每处」「每一处」「各处」「凡有」= 对**出现位置**的全称量化
                #   （`K15` 的「每处 `不得打印`」就是这一族）。★★ 这四个是**实测补的**：
                #   本普查的三个**指定候选**之一（`K15` 的「每处纪律」）在补它们之前
                #   **机械普查抓不到** ⇒ 量词表漏了整个「出现位置」量词族。
                "每处", "每一处", "各处", "凡有")

# ★★ 「均」「皆」**不**作无条件量词：本库「均值」「平均」极常见（`均` 在「均值」里是
#   **名词的一部分**，不是全称量词）。故二者只认**上下文**：后接情态/动词才算量词用法。
#   （实测：不加这个约束时，「禁止只对5张图的均值做一次3se」这类行会被误收。）
QUANT_CONTEXT = re.compile(r"均(?=须|应|需|不|为|已|未|是|要|当|取|可|能|得|照|依)"
                           r"|皆(?=须|应|不|是|为|已|未|需|要)")

# 禁止语表（★ **不含**「不可」—— 本库「不可」多为**属性标签**（「判据不可分辨」、
#   「不可判」「不可读」）而非**对读者的禁令**；混进来会把判据标签当纪律）。
PROHIB_TOKENS = ("不得", "禁止", "不许", "严禁", "不能", "只许", "仅限", "一律", "杜绝")

# 机制标记：一条纪律的禁止集是「语义型」的**四种可辨形态**。
_MECH = {
    "AGG":  re.compile(r"聚合|汇总|池化|中间量|中间聚合|派生的?|衍生|子集|推论|不限于"),
    "SRC":  re.compile(r"属于|来自|源自|formal|precheck|smoke|--stage|阶段"),
    "CLS":  re.compile(r"读数|量值|中间量|聚合量|结果|输出|结论|数字|数值|条目|项|内容|机制|架构|判决|读出|配置|实现|映射|种子"),
    "SYM":  re.compile(r"[α-ωΑ-Ω]"),
    "LIT":  re.compile(r"`[^`]+`(?:\s*[/、,，]\s*`[^`]+`)+"),
    "COMP": re.compile(r"之外|以外|其它|其他"),
}

# 描述性上下文：修订记录 / 缺陷表 / 历史 —— 这些行**记述**发生过什么，不是**对读者的禁令**。
_DESCRIPTIVE_HEAD = re.compile(r"修订|缺陷|历史|变更|变更记录|revision|勘误|沿革|回顾", re.I)
# 表格行（以 `|` 开头）= 判据标签 / 读数表 ⇒ 是**数据**，不是纪律语句。
_TABLE_ROW = re.compile(r"^\s*\|")


def _quant_of(d):
    """`d` 里**最先出现**的全称量词 `(位置, token)`，没有则 `None`。

    ★★ 为什么单独抽出来（`P133-13`）：新探针需要问「这一行**有没有**量词」，
      而 `_sem_hit` 把「量词 + 禁止语」两条判据绑在一个返回值里 ⇒ 拿不到单条结论。
      **抽成单一来源**，避免新探针另抄一份词表（`DEF-128-03` 的坑：两份常量必然漂移）。
    """
    qm = None
    for tok in QUANT_TOKENS:
        i = d.find(tok)
        if i >= 0 and (qm is None or i < qm[0]):
            qm = (i, tok)
    if qm is None:
        m = QUANT_CONTEXT.search(d)
        if m:
            qm = (m.start(), m.group(0))
    return qm


def _sem_hit(line):
    """一行是否是「含全称量词的禁止语句」。

    返回 `(量词, 禁止语, 机制标记元组)` 或 `None`。
    ★ 匹配前先 `_de_emph`（去 markdown 强调/反引号）—— 否则 `**不得**打印` 这类写法
      会因标记夹在词间而漏（`P133-4` 已实测过同一物种的假 `N/A`）。
    """
    d = _de_emph(line)
    qm = _quant_of(d)
    pm = None
    for tok in PROHIB_TOKENS:
        i = d.find(tok)
        if i >= 0 and (pm is None or i < pm[0]):
            pm = (i, tok)
    if qm is None or pm is None:
        return None
    flags = tuple(k for k, r in _MECH.items() if r.search(line))
    #   ★ 标记在**原行**上判（不是去强调后的 `d`）：`LIT`（显式 token 列举）靠**反引号**识别，
    #   而 `_de_emph` 会把反引号抹掉 ⇒ 在 `d` 上判 `LIT` 恒为 0（实测踩过）。
    return (qm[1], pm[1], flags)


def _object_phrase(line, qstart):
    """量词**前后**的短语（各 ≤12 字）—— 人工标注时必须看到「量词管的是谁」。

    ★ 为什么两侧都要：被量化对象既可能**跟在**量词后（「不得含**任何** `C2`/`C3` 读数」），
      也可能**在**量词前（「Stage A 守卫断言冻结**任一**阻断项失败」⇒ 对象是「阻断项」，
      而「失败」在量词之后）。只取一侧会把对象抽错 ⇒ 标注就会跟着错。
    """
    d = _de_emph(line)
    left = d[max(0, qstart - 12):qstart]
    right = d[qstart:qstart + 16]
    cut = r"[（(，,、。；;：:「」『』\s|｜/\\]"
    left = re.split(cut, left)[-1][:12]
    right = re.split(cut, right)[0][:12]
    return left.strip(), right.strip()


def _norm_stmt(line):
    """禁止语句的归一化键（去强调 → 去空白 → 去标点 → 截断）。"""
    s = _de_emph(line)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[，、,；;：:（）()【】\[\]「」『』|｜/\\]", "", s)
    return s[:72]


def _checklist_blocks():
    """`CARD-CHECKLIST.md` 的**全部**条目（条数由代码数，`DEF-128-03`）⇒ [(K号, 字段名, 行文本)]。"""
    if not CHECKLIST.exists():
        return []
    t = CHECKLIST.read_text(encoding="utf-8")
    hits = [(int(m.group(1)), m.start()) for m in re.finditer(r"^#{2,3} K(\d+) · ", t, re.M)]
    out = []
    for i, (n, pos) in enumerate(hits):
        end = hits[i + 1][1] if i + 1 < len(hits) else len(t)
        blk = t[pos:end]
        for fld in ("原文", "检查"):
            m = re.search(rf"\*\*{fld}\*\*\s*[：|]\s*([^\n]*)", blk)
            if m:
                out.append((n, fld, m.group(1).strip()))
    return out


def _symbol_roles(sym, limit=6):
    """符号 `sym` 在全库里的**左上下文**（最近 6 个 CJK 字）分布 ⇒ 多义候选线索。

    ★ 只报告**线索**，多义与否**由人工**判（机械聚类不承载语义判断）。
    """
    cnt = collections.Counter()
    for n in canonical_nums()[0]:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        d = _de_emph(ctx.text)
        for m in re.finditer(re.escape(sym), d):
            left = d[max(0, m.start() - 8):m.start()]
            left = re.sub(r"[^\u4e00-\u9fff]", "", left)[-6:]
            if left:
                cnt[left] += 1
    return cnt.most_common(limit)


def probe_semantic_discipline():
    """`P133-10` 探针：全库普查「**按语义定义的禁止集**」的纪律。

    只**报告**：不判 `PASS/FAIL`、不进 `REGISTRY`、不改任何判决。
    """
    print("=" * 100)
    print("P133-10 探针 · 全库普查「按语义定义的禁止集」的纪律（只报告，不判定）")
    print("=" * 100)
    # ★ `P133-11`（Cycle 258）：条目数**由代码数**，不写死（`DEF-128-03`）。
    #   `K26` 加入后清单从 25 条变 26 条 ⇒ 写死的 "25" 会立刻变成**谎**。
    _nA = len({n for n, _f, _t in _checklist_blocks()})
    print("口径：")
    print(f"  总体 A = `CARD-CHECKLIST.md` 的 {_nA} 条条目（`原文` + `检查` 行)")
    print("  总体 B = 105 个规范目录里每张卡的**规范当前 revision**（最高 `_vN`，排除 `archived`）")
    print("  普查单元 = 一条**禁止语句**（禁止语 + 全称量词同句），跨卡去重")
    print("  排除：修订记录/缺陷表等**描述性**小节、表格行（数据而非禁令）")
    print(f"  量词表（已按本库语料校准，**不含**裸「逐」——本库「逐」多是「逐位/逐字」复合词）= "
          f"{'、'.join(QUANT_TOKENS)}")
    print(f"  禁止语表（**不含**「不可」——本库「不可」多为属性标签而非禁令）= "
          f"{'、'.join(PROHIB_TOKENS)}")

    # ---------- ① 总体 A：清单条目 ----------
    print(f"\n【① 总体 A · 清单 {_nA} 条里的候选】")
    blocks = _checklist_blocks()
    a_hits = []
    for n, fld, txt in blocks:
        h = _sem_hit(txt)
        if h:
            a_hits.append((n, fld, txt, h))
            print(f"   K{n:<3} 【{fld}】 量词={h[0]!r} 禁止={h[1]!r} 机制={'|'.join(h[2]) or '—'}")
            print(f"        {txt[:120]}")
    print(f"   ⇒ {_nA} 条条目（×2 字段）里命中 **{len(a_hits)}** 条")

    # ---------- ② 总体 B：卡片 ----------
    nums, skip = canonical_nums()
    if skip:
        print(f"   ★ 跳过非规范目录 {len(skip)} 个：{', '.join(map(str, skip))}")
    print("\n【② 总体 B · 105 张卡里的候选】")
    stmts = {}
    n_card = 0
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        n_card += 1
        sec_ctx = []
        for head, body in ctx.sections():
            sec_ctx.append((head, body))
        for ln in ctx.text.splitlines():
            if _TABLE_ROW.match(ln):
                continue
            h = _sem_hit(ln)
            if not h:
                continue
            # 落在描述性小节里的行 ⇒ 排除（记述 ≠ 禁令）
            skip_line = False
            for head, body in sec_ctx:
                if ln in body.splitlines() and _DESCRIPTIVE_HEAD.search(head):
                    skip_line = True
                    break
            if skip_line:
                continue
            key = _norm_stmt(ln)
            stmts.setdefault(key, []).append((n, ln.strip(), h))
    n_occ = sum(len(v) for v in stmts.values())
    cards_hit = sorted({o[0] for v in stmts.values() for o in v})
    print(f"   有卡 {n_card} 张；命中行 **{n_occ}** 行；去重后不同禁止语句 **{len(stmts)}** 条；"
          f"涉及 **{len(cards_hit)}** 张卡")

    # ---------- ③ 机制标记分布 ----------
    print("\n【③ 机制标记分布（一条语句可带多个）】")
    mc = collections.Counter()
    for v in stmts.values():
        for f in v[0][2][2]:          # ★ v[0] = (卡号, 行文本, (量词, 禁止语, 标记)) ⇒ 标记在 [2][2]
            mc[f] += 1
    for f in sorted(_MECH):
        print(f"   {f:<5} {mc.get(f, 0):>4} 条")

    # ---------- ④ 候选逐条列出（人工标注用） ----------
    def _emit(title, group):
        print(f"\n【{title}（{len(group)} 条）—— 人工逐条标「可枚举 / 欠定义」】")
        for k, v in sorted(group, key=lambda kv: (-len(kv[1]), kv[0])):
            n, ln, h = v[0]
            locs = ",".join(f"D{x[0]}" for x in v)
            print(f"   [{'|'.join(h[2]) or '—':<17}] ×{len(v):<2} {locs:<24} {k[:46]}")
            lo, ri = _object_phrase(ln, _de_emph(ln).find(h[0]))
            print(f"        量词={h[0]!r} 禁={h[1]!r} 对象左={lo!r} 对象右={ri!r}")

    flagged = [(k, v) for k, v in stmts.items() if v[0][2][2]]
    plain = [(k, v) for k, v in stmts.items() if not v[0][2][2]]
    _emit("④ 带机制标记的候选", flagged)
    _emit("④b 无机制标记的候选（仍须逐条看对象 —— 「开放类别」不一定带机制词）", plain)
    print(f"\n   ⇒ 合计候选 **{len(stmts)}** 条（带标记 {len(flagged)} + 无标记 {len(plain)}）")

    # ---------- ⑤ 符号多义候选 ----------
    print("\n【⑤ 符号多义候选（第三机制：符号二义）】")
    print("   ★ 与①–④ **独立**：符号二义的纪律**未必**含全称量词 ⇒ 普查不得只靠量词抓它。")
    syms = set()
    for n, fld, txt in blocks:
        ss = set(re.findall(r"[α-ωΑ-Ω]", _de_emph(txt)))
        if ss:
            syms |= ss
            print(f"   K{n:<3} 【{fld}】含符号 {''.join(sorted(ss))}：{txt[:96]}")
    for s in sorted(syms):
        roles = _symbol_roles(s)
        print(f"   ⇒ `{s}` 的左上下文分布（前 {len(roles)}）：")
        for lc, c in roles:
            print(f"        {c:>4}×  …{lc}{s}")
    print("   ⇒ 多义与否**由人工判**；机械聚类不承载语义判断。")

    # ---------- ⑥ 不改判定 ----------
    print("\n【⑥ 本探针未触碰判定】")
    print(f"   `REGISTRY` 仍是 {len(REGISTRY)} 条：{sorted(REGISTRY)}")
    print(f"   清单 `①自动化` 集合仍是 {sorted(checklist_auto())}（两者相等 ⇒ 无新增硬门）")
    print("   ⇒ `PASS/FAIL/N/A` 计数与本探针**无关**；`--all` 的判决一字未动。")
    return 0


# ---------------------------------------------------------------------------
# ★ `P133-13`（Cycle 269）普查探针 · **第二种入口**：误读禁令（`U4` 的**漏检面**）。
#
#   `P133-10` 的机械入口**只有两个**（全称量词 / 符号）⇒ 它看见的 `U4` 只有 **7** 条，
#   而那 7 条**全部带量词**（`全部`/`任何`）。「禁止集是**开放语义类**、但**既无全称量词
#   也无符号**」的原则性条款**一条也进不去**（`P133-10` §6-1 已如实记）。
#
#   ★★ 本探针的入口**不是第三个词表**，而是**句法框架**：
#      「**禁止语** ＋（可选 `把/将` ＋ 宾语）＋ **误读动词** ＋ **被禁断言**（引号）」
#   ⇒ 被禁对象由**引号**给出、由**误读动词**支配 ⇒ 与「量词普查」按构造**不相交**
#      （本探针**显式排除**带量词的行，那部分是 `P133-10` 的地盘），也与「符号扫描」不同。
#
#   ★★★ 只**报告**、**不判定**、不进 `REGISTRY`、不改任何卡的判决：
#      「这条禁令**可不可判**」仍是**人工**判定（`P133-10` §1-4）。本探针只输出
#      **结构性线索**（有没有范围理由 / 载体 / 可执行守卫），供人工标注。
#
#   ★★ `P133-13` 任务正文曾提「入口可能是**结构化**的：卡片是否显式写出该纪律的可判形式」。
#      本 cycle **实测否掉了行级的那个版本**：把「无可判形式」当行级判据 ⇒ 卡片命中
#      **611** 行，绝大多数是节标题与散文片段（见 `revolve/P133-13-MISREAD-PROHIBITION-CENSUS.md`
#      §4）。⇒ 结论：**「可判」是「条款在其小节内」的属性，不是单行的属性** ⇒ 行级代理
#      不可用，本探针只走**句法框架**这一路。
# ---------------------------------------------------------------------------

# 误读动词表（★ 只收**支配被禁断言**的动词；`不得` 后面直接跟名词的不算误读禁令）
MISREAD_VERBS = ("读成", "读作", "称为", "说", "当作", "断言", "记成", "写成", "解释为",
                 "表述为", "外推为", "视作", "视为", "理解为", "当成", "称作", "当作是")

# 禁止语表：★ 比 `PROHIB_TOKENS` **多收「不可」** —— 理由与那边相反：
#   `PROHIB_TOKENS` 不收「不可」是因为本库「不可」多为**属性标签**（「不可判」「不可读」）；
#   但**「不可 ＋ 误读动词」**（「不可外推为 …」「不可读成 …」）**只**作禁令用
#   ⇒ 在本框架里收它是**安全的**（框架强制要求后接误读动词，标签用法进不来）。
#   ★ 这不是「放宽词表」，是**换了判据**：由「禁止语后接任意内容」变成「后接误读动词」。
MISREAD_PROHIB = ("不得", "禁止", "不许", "严禁", "不能", "不可")

_MIS_QUOTE = r"「[^」]{1,60}」|『[^』]{1,60}』|“[^”]{1,60}”"
_MIS_V = "(?:" + "|".join(MISREAD_VERBS) + ")"
_MIS_P = "(?:" + "|".join(MISREAD_PROHIB) + ")"
# 两种真实语序（★ 都来自实况，不是设计出来的）：
#   ① 「不得外推为「X」」           —— 动词**紧邻**禁止语
#   ② 「不得把「X」读成「Y」」/「不得把 gate 达线读成「Y」」
#      —— 中间夹一个 `把/将` 宾语（★ 这是**最典型**的误读句型，窄框架会漏 46 条）
_MISREAD_FRAME = re.compile(
    _MIS_P + r"\s*的?\s*" + _MIS_V + r"\s*[：:]?\s*(" + _MIS_QUOTE + r")"
    + r"|" + _MIS_P + r"\s*(?:把|将)\s*[^，。；：\n]{0,26}?" + _MIS_V
    + r"\s*[：:]?\s*(" + _MIS_QUOTE + r")"
)
# 结构性线索（**只报线索**，不据此判可判/欠定义 —— 判定归人）
_MIS_SCOPE = re.compile(r"只测|只覆盖|只对|仅在|只在|只做了|单一|单尺度|单次|未扫|未检验|"
                        r"未分离|窗口依赖|一族|这一族|单条|一次性|本卡只|只回答")
_MIS_CARRIER = re.compile(r"证据行|边界栏|VERDICT|_must|白名单|记录在|写进|写在|落(?:在|到)")
_MIS_GUARD = re.compile(r"\bS\d+\b|⑧[a-z]|check_cards|--probe|precheck")


def _misread_hits(line):
    """一行里**不带全称量词**的误读禁令 ⇒ [(被禁断言, 是否有把/将宾语)]；没有则 `[]`。

    ★ 为什么**排除**带量词的行：那是 `P133-10` 的量词普查地盘。两个入口若重叠，
      就说不清「新探针到底补了多少」⇒ 本探针的读数是**残差**，与量词普查**按构造不相交**。
    ★ 去强调后再匹配（`P133-4` 同物种：`**不得**说` 会因标记夹在词间而漏）。
    """
    d = _de_emph(line)
    if _quant_of(d) is not None:
        return []
    out = []
    for m in _MISREAD_FRAME.finditer(d):
        q = m.group(1) or m.group(2) or ""
        q = q.strip("「」『』“”")
        tail = d[m.start():m.end()]
        out.append((q, ("把" in tail or "将" in tail)))
    return out


def probe_misread_prohibition():
    """`P133-13` 探针：**误读禁令**（`U4`）在三个 locus 的**漏检面**（只报告，不判定）。

    ★ 三个 locus：① 卡片（`DIRECTION_*` 现行 rev 全文）② `evidence/table.md` ③ `CARD-CHECKLIST.md`
      —— `P133-10` 的教训：任务正文只说「卡片」，而候选**大量住在他处**。
    ★ 与 `--probe-u4`（`P134-14`）的分工：那边量的是**这 7 条**的改写路径；
      这边量的是**族有多大**（7 之外的 145 条此前无人看见）。
    """
    print("=" * 100)
    print("P133-13 探针 · 误读禁令（`U4`）的**漏检面**：不带全称量词的那些（只报告，不判定）")
    print("=" * 100)
    print("口径（★ 照抄进任何引用它的文档）：")
    print("  ① 普查单元 = **一行内**「禁止语 ＋（可选 `把/将`宾语）＋ 误读动词 ＋ 引号断言」")
    print("  ② ★ **排除了带全称量词的行** ⇒ 本读数是**残差**，与 `P133-10` 的量词普查**不相交**")
    print("  ③ 结构性线索（范围理由 / 载体 / 可执行守卫）**只是线索**，"
          "「可不可判」由**人工**判（`P133-10` §1-4）")
    print("  ④ 本探针**不进** `REGISTRY`、**不改** `PASS/FAIL/N/A`、**不替任何卡改一个字**")

    nums, _skip = canonical_nums()
    loci = []

    # locus ① 卡片
    card_hits, card_lines = [], 0
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        for i, ln in enumerate(ctx.text.splitlines(), 1):
            card_lines += 1
            for q, _ba in _misread_hits(ln):
                card_hits.append((f"DIR-{n}:{i}", q, ln))
    loci.append(("卡片（现行 rev）", card_lines, card_hits))

    # locus ② evidence/table.md ③ CARD-CHECKLIST.md
    for label, path in (("evidence/table.md", EVIDENCE), ("CARD-CHECKLIST.md", CHECKLIST)):
        if not path.exists():
            loci.append((label, 0, []))
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        hits = []
        for i, ln in enumerate(lines, 1):
            for q, _ba in _misread_hits(ln):
                hits.append((f"{path.name}:{i}", q, ln))
        loci.append((label, len(lines), hits))

    total = 0
    print()
    print(f"{'locus':22s}{'行数':>8s}{'误读禁令':>10s}")
    for label, nl, hits in loci:
        print(f"{label:22s}{nl:>8d}{len(hits):>10d}")
        total += len(hits)
    print(f"{'合计':22s}{'':>8s}{total:>10d}")

    # 结构性线索分布（只报线索）
    c = collections.Counter()
    for _lab, _nl, hits in loci:
        for _where, _q, ln in hits:
            d = _de_emph(ln)
            if _MIS_SCOPE.search(d):
                c["有范围理由（只测/未扫/单尺度…）"] += 1
            if _MIS_CARRIER.search(d):
                c["有载体（证据行/边界栏/VERDICT…）"] += 1
            if _MIS_GUARD.search(d):
                c["有可执行守卫（S*/⑧x/--probe）"] += 1
            if re.search(r"[α-ωΑ-Ω]", d):
                c["含希腊符号（符号扫描可能顺带触及该行）"] += 1
            if not (_MIS_SCOPE.search(d) or _MIS_CARRIER.search(d) or _MIS_GUARD.search(d)):
                c["★ 三项结构性线索皆无"] += 1
    print("\n【结构性线索】（★ 只是线索：三项皆无 ≠ 已判「欠定义」，判定仍归人）")
    for k, v in c.most_common():
        print(f"  {k}：{v}")

    # 与量词普查的对照（证明「不相交」不是声称）
    q_locus = 0
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        for ln in ctx.text.splitlines():
            if _sem_hit(ln):
                q_locus += 1
    print(f"\n【与量词普查的对照】卡片 locus：`_sem_hit` 命中行 {q_locus} 行；"
          f"本探针命中 {len(loci[0][2])} 条")
    print("  ★ 两者**按构造不相交**（本探针 `_quant_of(d) is not None ⇒ 直接返回 []`）⇒ "
          "相加才是族的总量，不是取并集")

    print("\n【清单清单（前 40 条，全量见 revolve/P133-13-MISREAD-PROHIBITION-CENSUS.md）】")
    shown = 0
    for label, _nl, hits in loci:
        for where, q, _ln in hits:
            if shown >= 40:
                break
            print(f"  {where:18s} 「{q[:34]}」")
            shown += 1

    print()
    print("★ `REGISTRY` 未变（本探针不参与判决）："
          f"{len(REGISTRY)} 条 {sorted(REGISTRY)}")
    print("\n★ 只报告，不改变任何判定。")
    return 0


def _u4_sec_line_ranges(text, kws):
    """返回落在**边界段内**的行号集合（0-based），供 `P135-1` 判 `R-A`。

    ★ 为何不直接用 `_u4_sections`：它返回**段体文本**，而本轮要把「某一行在不在段内」
      与**行号**挂钩（一行可能在多副本里位置不同）⇒ 必须回推行号。
    ★ 切分规则与 `_u4_sections` **一致**（只认 `##`–`####`、排除 `DIRECTION` 开头、
      遇下一个标题即结束）—— 否则两处口径会漂移。
    """
    lines = text.split("\n")
    # 先记每行起始偏移 → 行号，再用 `_u4_sections` 的同一个标题正则求段区间
    hs = [(i, m.group(2).strip())
          for i, ln in enumerate(lines)
          if (m := re.match(r'^(#{2,4})\s*(.+)$', ln))]
    inside = set()
    for k, (i, txt) in enumerate(hs):
        if not (any(kw in txt for kw in kws) and not txt.startswith('DIRECTION')):
            continue
        end = hs[k + 1][0] if k + 1 < len(hs) else len(lines)
        # ★ 只收**非空行**：`text.split("\n")` 在文本以 `\n` 结尾时会多出一个**幽灵尾行**，
        #   而 `_u4_sections` 是剔尾空行的（`while body and not body[-1].strip()`）⇒
        #   不收空行才能与它同口径（夹具 `-U4F-1` 就是参这个的）。
        inside.update(i for i in range(i + 1, end) if lines[i].strip())
    return inside


# ---------------------------------------------------------------------------
# `P135-3`：`R-A` 缺口的 **19 行**的逐条分类。“19” 是`P135-1` 的读数，
#   本表把它变成**可核对的断言**：键集必须与探针**重算出的集**逐位相同，否则报漂移。
#   ★ 分类是**人的判读**，不是机器可判定的量。所以探针**不**假装自动分类，
#     而是只做一件机器能做的事：**核对分类表与检测集 1:1**。
#   ★ 类名：`a` 真缺口（唯一该搬）· `a1` 命名假象 · `b` 分支绑定 · `c` 职能备注 · `d` 转录。
# ---------------------------------------------------------------------------
_RA_GAP_CLASS = {
    (34, 211): 'a1', (35, 144): 'c',  (38, 24): 'b',
    (41, 42): 'a1',  (41, 176): 'b',  (41, 226): 'b',
    (42, 52): 'a1',  (42, 93): 'c',   (42, 138): 'b',
    (42, 152): 'b',  (42, 168): 'b',  (42, 192): 'b',
    (43, 151): 'b',  (43, 152): 'b',  (43, 153): 'b',
    (50, 36): 'a1',  (51, 9): 'c',    (51, 19): 'a1',
    (95, 7): 'd',
}
_RA_GAP_CARDS = (34, 35, 38, 41, 42, 43, 50, 51, 95)


def _ra_gap_rows():
    """`P135-3`：重算「误读禁令落在广义容器外」的行 ⇒ [{card,line,sec,clause,text}]。

    ★ 与 `--probe-u4-full` **同一套机器**（`_misread_hits` + `_u4_sec_line_ranges` + `_U4_SEC_ALT`）
      ⇒ 行数与行号必须与 `P135-1` 的 19/79 逐位一致，否则就是探针漂了。
    """
    out = []
    for n in _RA_GAP_CARDS:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        lines = ctx.text.splitlines()
        br = _u4_sec_line_ranges(ctx.text, _U4_SEC_ALT)
        hs = [(i + 1, m.group(2).strip())
              for i, ln in enumerate(lines)
              if (m := re.match(r'^(#{2,4})\s*(.+)$', ln))]
        for i, ln in enumerate(lines):
            if i in br or not _misread_hits(ln):
                continue
            secs = [t for (j, t) in hs if j <= i + 1]
            out.append({"card": n, "line": i + 1,
                        "sec": secs[-1] if secs else '（卡头/无标题）',
                        "clause": bool(_U4_CLAUSE.match(ln.strip())),
                        "text": ln.strip()})
    return out


def _ra_gap_drift(rows=None, keys=()):
    """分类表与**重算检测集**的差异 ⇒ (未分类的行, 分类表里多出的键)。

    ★ 为何要有这个函数：卡片会被后续 cycle 改（行号会移）⇒ 嵌入的分类表会**静默失效**。
      探针每次都跑它，漂移就**当場报红**，而不是让一份“已分类”的文档慢慢变成胡说。
    ★ `rows`/`keys` 可显式传入 —— 让自测能测**真逻辑**而不必 monkeypatch。
    """
    rs = _ra_gap_rows() if rows is None else rows
    got = {(r["card"], r["line"]) for r in rs}
    ks = set(_RA_GAP_CLASS if keys == () else keys)
    return sorted(got - ks), sorted(ks - got)


def probe_ra_gap():
    """`P135-3` 探针：`R-A` 缺口 19 行的**定位与分类核对**（只报告，不判定）。

    ★ 本探针**不**自动分类 —— 分类是人文判读，机器无法判。
      它只做两件机器能做的事：① 重算 19 行与它们所在段名；② **核对嵌入的分类表 1:1**。
    """
    print("=" * 100)
    print("P135-3 探针 · `R-A` 缺口 19 行：定位 · 段名 · 分类核对（只报告，不判定）")
    print("=" * 100)
    print("口径：")
    print("  ① 检测集 = 误读禁令（`_misread_hits`）∧ 落在广义容器（`_U4_SEC_ALT`）**外**")
    print(f"  ② 卡范围 = `P135-1` 报的 9 张：{_RA_GAP_CARDS}")
    print("  ③ ★ 分类（`a`/`a1`/`b`/`c`/`d`）是**人的判读**，写在 `_RA_GAP_CLASS` 里；")
    print("     探针**不**自动分类，只**核对**它的键集与重算检测集 1:1。")

    rows = _ra_gap_rows()
    cl = sum(1 for r in rows if r["clause"])
    print(f"\n【① 检测集】**{len(rows)}** 行（条款行 **{cl}** · 非条款行 **{len(rows) - cl}**）"
          f"  ★ 须与 `P135-1` 的 19 / 11 / 8 逐位相同")

    miss, extra = _ra_gap_drift()
    print(f"\n【② 分类表核对】键 {len(_RA_GAP_CLASS)} · 检测 {len(rows)}"
          f" ⇒ 未分类 **{len(miss)}** · 多出 **{len(extra)}**")
    if miss:
        print(f"   ✗ **漂移**（新出现但未分类）：{miss} ⇒ 分类表已失效，文档结论**不得再引用**")
    if extra:
        print(f"   ✗ **漂移**（分类表里已不存在）：{extra} ⇒ 同上")
    if not miss and not extra:
        print("   ✓ **1:1 对上**（分类表与检测集完全一致）")

    from collections import Counter
    cnt = Counter(_RA_GAP_CLASS.values())
    print(f"\n【③ 分类计数】" + " · ".join(
        f"`{k}`={cnt.get(k, 0)}" for k in ('a', 'a1', 'b', 'c', 'd'))
          + f" ⇒ **真缺口 `a` = {cnt.get('a', 0)}**")

    print("\n【④ 逐行（类 · 卡:行 · 段名 · 条款?）】")
    for r in sorted(rows, key=lambda x: (x["card"], x["line"])):
        k = _RA_GAP_CLASS.get((r["card"], r["line"]), '?')
        print(f"   {k:>2s} · DIR-{r['card']}:{r['line']:<4} "
              f"[{'条款' if r['clause'] else '段落'}] {r['sec'][:44]:44s} | {r['text'][:52]}")

    print("\n【⑤ 按所在段名归组（缺口住在哪 —— 本探针唯一的机制读数）】")
    for sec, v in Counter(r["sec"] for r in rows).most_common():
        print(f"   {v:>2} 条（条款行{sum(1 for r in rows if r['sec'] == sec and r['clause'])}）  {sec[:70]}")
    print("   ★ 若大多数条数落在「判定表/证伪条款/预登记/敏感性/操作化」⇒ 缺口量的是**段的命名**，")
    print("     不是「边界工作的有无」⇒ 详见 revolve/P135-3-RA-GAP.md §4-1")

    print(f"\n★ `REGISTRY` 未变（本探针不参与判决）：{len(REGISTRY)} 条")
    print("\n★ 只报告，不改变任何判定。")
    return 0


# ---------------------------------------------------------------------------
# `P135-4` / `P135-5`（合并实施）：`K27` 四件的**非定义性**版本。
#
# ★★ 为什么必须合并做（两条任务行都写明）：`P135-5` 改的是 `R-A` 的**分母**（容器定义），
#    `P135-4` 改的是 `R-A`/`R-B` 的**口径**（把「按构造恒真」换成「真变量」）。
#    先改哪个都会让另一个的读数在旧口径上失去意义 ⇒ 一次实施、一次并列旧值。
#
# ★★★ 核心纪律：每个读数都要能回答「它是不是**被总体选择条件蕴含**的」。
#    蕴含 ⇒ 恒真 ⇒ 不携带信息 ⇒ **不得**用来支撑硬纪律（`P135-1` 的教训）。
#    本探针把这条做成**机器可检**：`_u4_entailed()` 逐行验证「该判据是否对全族成立」。
# ---------------------------------------------------------------------------

# `P133-13` 的**严尺**（`P135-1` §1-1 逐字引用）：引号里的短语能否对上**可检索归档对象**
_U4_ARCH = re.compile(r'D-\d+|DIR-\d+|§\s*7\.2|证据行|E-\d+')

# `P135-5`：边界**职能**段的段名（不含「边界」等旧关键字）。
# ★★ 只收**窄且确属边界职能**的五个；**故意不收**「假说」(40.8% 的卡)、「缺陷」(40.8%)、
#    「工作例」(26.2%) —— 它们是卡片的假说段/缺陷表/合成数示例，不是边界陈述；
#    收进来会让 `R-A` 失去区分力（详见 §5 的敏感性带）。
_U4_SEC_FUNC = ('判定表', '证伪', '预登记', '敏感性', '操作化')
def _u4_sec_new():
    """★ 惰性求值：`_U4_SEC_ALT` 定义在本文件**后段**（U4 常量区），
    模块级拼接会在导入期抛 `NameError` ⇒ 必须推迟到调用时。"""
    return _U4_SEC_ALT + _U4_SEC_FUNC


def _u4_card_text(n, mode):
    """某卡**按口径**要读的 `[(path, text)]`。`P135-13` 的口径开关（只此一处）。

    ★★★ `mode` 三个值必须严格区分 —— 它们是**两个独立轴**的组合：
      `'legacy'` = **现行卡**（`Ctx.card`，要求 `_v` 文件名）；无现行卡 ⇒ **空**（旧行为，
                  静默丢掉 `DIR-19/20` ⇒ 「分母 105 / 分子 103」的根因）。
      `'pop'`    = **只修人口**：同 `'legacy'`，但无现行卡时取**任意名最新副本**
                  ⇒ 仍「每卡一张」，**不动 revision 范围**。★ 这是**最小修复**。
      `'all'`    = **人口 + revision 扩大**：取全部副本。★★ 这是**另一个轴**，
                  **不得**当成「人口缺陷的代价」报（会夸大 30+ 倍）。

    ★ 为何不能用 `Ctx(n).text`：`Ctx.card` 的 glob 要求 `_v` ⇒ `DIR-19`（`DIRECTION_rev15.md`）
      与 `DIR-20`（`rev11..16`）的 `Ctx.text` 是 **空串** ⇒ 即使把它们收进总体，
      若回读 `Ctx(n).text` 仍会**静默记 0**（新一种「分母/分子不同人口」）。
    """
    # ★★★ 先验口径再取数据 —— 否则「无副本」的早点返回会把**未知口径静默吞掉**
    #   （`-REC-17` 在喂入第一张真卡前就抓到了这个顺序错误）。
    if mode not in ('legacy', 'pop', 'all', 'axis-legacy', 'axis-fixed'):
        raise ValueError(f"未知口径 {mode!r}（只接受 legacy/pop/all/axis-legacy/axis-fixed）")
    ctx = Ctx(n)
    fs = _u4_card_files(ctx.cdir)
    if not fs:
        return []
    if mode == 'legacy':
        picked = [ctx.card] if ctx.card else []
    elif mode == 'pop':
        picked = [ctx.card] if ctx.card else [fs[-1]]
    elif mode == 'all':
        picked = fs
    elif mode == 'axis-legacy':
        # ★★★ `probe_u4_axis` 的**原始**语义与另两个探针不同：它本来就读
        #   `DIRECTION_rev{n}*` 匹配到的**全部副本**（如 `DIR-21` 有 9 个），不是现行卡一张。
        #   ⇒ 冻结它必须照抄「glob 全副本」，不能套用 `legacy`（那会从 149 掉到 100）。
        picked = [p for p in ctx.cdir.glob(f"DIRECTION_rev{n}*.md")
                  if "archived" not in p.name
                  and re.match(rf"^DIRECTION_rev{n}([_]|\.)", p.name)]
        picked = sorted(picked, key=lambda q: ((int(m.group(1)) if (m := re.search(r"_v(\d+)", q.name)) else -1),
                                               q.name))
    elif mode == 'axis-fixed':
        # 修：文件名规则改为「任意名」（`_u4_card_files`），revision 范围**仍为全副本**（与原始一致）
        picked = fs
    else:                        # 不会到达：上面已验口径
        raise AssertionError(mode)
    out = []
    for p in picked:
        try:
            out.append((p, p.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    return out


def _u4_card_texts(mode):
    """`{(card, src_name): text}` —— 供需要**回读原文**的步骤（如 `R-A` 的段定位）用。

    ★ 为什么必须建这张图：行级读数只带 `card`/`line`，而 `DIR-19/20` 没有现行卡 ⇒
      若下游照旧用 `Ctx(card).text` 定位段，那几行会**恒不命中**（分母已含、分子恒 0）。
    """
    txt = {}
    for n in range(1, 300):
        for p, t in _u4_card_text(n, mode):
            txt[(n, p.name)] = t
    return txt


def _u4_family_rows(mode='legacy'):
    """`P133-13` 的误读禁令族在**卡片 locus** 的全部行 ⇒ [{card,src,line,text,clause}]。

    ★ 与 `--probe-u4-full` 同源（`_misread_hits`），不另写词表。
      `mode='legacy'` 时 n=79（全部）/ 条款行 n=55 —— 这两个数就是 `P134-14` 的两个分母。
    ★★ `mode` 见 `_u4_card_text` 的说明；**默认 `legacy`** 以保持 `-REC-4` 可证伪。
    ★★ 计数单位：**每行 1 条**（即使一行含 2 个命中）。`--probe-u4-full` 是**每命中 1 条** ⇒
       同总体下两者可差 1（`P135-13` §4 已实测：182 行 vs 183 命中）。
    """
    out = []
    for n in range(1, 300):
        for p, text in _u4_card_text(n, mode):
            for i, ln in enumerate(text.splitlines()):
                if not _misread_hits(ln):
                    continue
                out.append({"card": n, "src": p.name, "line": i + 1, "text": ln,
                            "clause": bool(_U4_CLAUSE.match(ln.strip())) and len(ln.strip()) > 8})
    return out


def _u4_entailed(rows, crit):
    """该判据是否**被总体选择条件蕴含**（= 对全族恒真）⇒ (是否恒真, 命中数, 总数)。

    ★★ 这是「按构造 vs 真变量」的**机器判据**，不是我的话：
      若某判据对**每一行**都成立，它就不携带信息（`P135-1` §4-1 的 `R-B` 100% 即此）。
      ★ 注意：恒真只是「按构造」的**必要条件**——还需「它正是入选条件之一」；
        本探针另报「入选条件」一栏由人判，两者合并才算定性（见文档 §2）。
    """
    hit = sum(1 for r in rows if crit(r["text"]))
    return hit == len(rows), hit, len(rows)


def _u4_recount(mode='legacy'):
    """四个读数的 **旧口径 / 新口径** 双份 ⇒ dict。只算，不判。

    ★★ `mode` 透传给 `_u4_family_rows`；`R-A` 的段定位改用 `_u4_card_texts(mode)`
      —— 否则 `DIR-19/20`（无现行卡）的行会**分母已含、分子恒 0**。
    """
    fam = _u4_family_rows(mode)
    src_text = _u4_card_texts(mode)
    cl = [r for r in fam if r["clause"]]
    txt = lambda rs: [r["text"] for r in rs]

    def in_sec(rows, kws):
        cache = {}
        hit = 0
        for r in rows:
            key = (r["card"], r["src"])
            if key not in cache:
                cache[key] = _u4_sec_line_ranges(src_text.get(key, ""), kws)
            if (r["line"] - 1) in cache[key]:
                hit += 1
        return hit

    def has_arch(t):
        return any(_U4_ARCH.search(m) for m in _U4_Q.findall(t))

    forms = [_u4_form(t) for t in txt(cl)]
    return {
        "n_all": len(fam), "n_clause": len(cl),
        # ---- R-A：分母是「全部误读禁令行」（**不预筛容器**）
        "RA_old_strict": (in_sec(fam, ('边界',)), len(fam)),
        "RA_old_broad": (in_sec(fam, _U4_SEC_ALT), len(fam)),
        "RA_new": (in_sec(fam, _u4_sec_new()), len(fam)),
        "RA_sens": {"+假说": in_sec(fam, _u4_sec_new() + ('假说',)),
                    "+工作例": in_sec(fam, _u4_sec_new() + ('工作例',)),
                    "+两者": in_sec(fam, _u4_sec_new() + ('假说', '工作例'))},
        # ---- R-B：旧=「有引号」；新=「引号可对上可检索归档对象」
        "RB_old": (sum(1 for t in txt(cl) if _U4_Q.search(t)), len(cl)),
        "RB_new": (sum(1 for t in txt(cl) if has_arch(t)), len(cl)),
        "RB_arch_hits": [f"DIR-{r['card']}:{r['line']}" for r in cl if has_arch(r["text"])],
        # ---- R-C / R-D（本来就都是真变量，`P135-1` 已确认）
        "RC": (sum(1 for t in txt(cl) if _U4_AX.search(t)), len(cl)),
        "RD_pos_and_both": (sum(1 for f in forms if f in ("POS", "BOTH")), len(cl)),
        "RD_pos_only": (sum(1 for f in forms if f == "POS"), len(cl)),
        # ---- 「是否被入选条件蕴含」的机器判据
        "entail_RB_quote": _u4_entailed(cl, lambda t: bool(_U4_Q.search(t))),
        "entail_RC_ax": _u4_entailed(cl, lambda t: bool(_U4_AX.search(t))),
        "entail_RD_pos": _u4_entailed(cl, lambda t: _u4_form(t) in ("POS", "BOTH")),
    }


# ---------------------------------------------------------------------------
# `P135-16`：`U4` 族的**接线**取数器 —— 夹具 `-REC-29`/`-REC-30` 用。
#   ★★★ 动机是**注入实测**（不是静态阅读）：`P135-15` 已证「触到生产代码」只是
#     **必要不充分**条件。本族实测出**三个真洞**（改造前 `--selftest` 156/0 全绿）：
#      A7 `_u4_sections` 把**一级标题**也当边界段（235→247 段，三个探针读数变）
#      A8 `_u4_clauses` 的长度阈值 `>8` 失效（条款 624→665，两个探针读数变）
#      A16 `_u4_card_texts` 改用 `Ctx.text` 回读（`DIR-19/20` 恒不命中 ⇒ 文本图缺 2 项）
#   ★ 三者签名互异 ⇒ 一条四元组断言同时罩住（见 `_u4_wiring` 的实测表）。
#   ★★ 另有一处**声称而未验证**的一致性：`_u4_sec_line_ranges` 的 docstring 写着
#     「切分规则与 `_u4_sections` **一致**」，但改造前**无任何东西**在核这句话。
#     实测：把 2278 行的 `#{2,4}` 改成 `#{1,4}` ⇒ 两条路径**分叉**（8/105 文本不一致），
#     而 selftest **全绿** ⇒ 该声明当时是**未证**的。现由 `-REC-30` 直接核。
# ---------------------------------------------------------------------------
def _u4_wiring():
    """`U4` 族**接线**的四元组 `(段数, 条款行数, 文本图缺项, 实扫份数)` —— 夹具 `-REC-29`。

    四项**全部**从生产函数现算（`_u4_card_texts` / `_u4_sections` / `_u4_clauses` /
    `_u4_card_text`），**不重写**任何聚合逻辑 —— 否则就是 `P135-15` §六 修掉的
    「第二份实现」旧病。

    ★★★ 实测签名表（`pop` 口径；★ 每行的对应生产代码被**单独**改坏）：

    | 变异 | (段数, 条款行, 缺项, 实扫) |
    |---|---|
    | 基线 | `(91, 624, 0, 105)` |
    | A7 段认一级标题 | `(98, 619, 0, 105)` |
    | A8 条款长度阈值失效 | `(91, 665, 0, 105)` |
    | A9 条款不查 bullet | `(91, 809, 0, 105)` |
    | A16 文本图改回读 `Ctx.text` | `(90, 616, 2, 105)` |
    | A13 `pop` 退回 `legacy` | `(90, 616, 0, 103)` |

    ★ 四元组的**每一项**都要，缺一项就有变异漏网：
      · 只留段数 ⇒ A8/A16 逃；只留条款数 ⇒ A7/A16 逃；只留缺项 ⇒ A7/A8 逃。
    ★★ **未覆盖**（如实记）：A6（不剔尾空行）与 A19（恒真判据写成 `hit>0`）在本四元组里
      **不可见** —— 但两者**已**分别被 `-U4-3` 与 `-REC-2` 钉住 ⇒ 不是洞。
    ★★ **本函数不是**探针：不接 CLI、不进任何已发布读数（同 `_k26_wiring`）。
    """
    txt = _u4_card_texts('pop')
    n_sec = sum(len(_u4_sections(t)) for t in txt.values())
    n_cl = sum(len(_u4_clauses(b))
               for t in txt.values() for _h, b in _u4_sections(t))
    n_ref = n_miss = 0
    for n in range(1, 300):
        for p, _t in _u4_card_text(n, 'pop'):
            n_ref += 1
            if (n, p.name) not in txt:
                n_miss += 1
    return (n_sec, n_cl, n_miss, n_ref)


def _u4_sec_locator_consistency():
    """核 `_u4_sec_line_ranges` 与 `_u4_sections` **是否真的同规则** ⇒ `(不一致份数, 总份数)`。

    夹具 `-REC-30` 用。★ docstring 声称「切分规则与 `_u4_sections` **一致**」，
    改造前**无人核**（实测：单边改级别规则 ⇒ 8/105 分叉，selftest 仍全绿）。

    ★ 做法：由 `_u4_sections` 的 `(标题, 段体)` **反推行号集**，与
      `_u4_sec_line_ranges` 的返回集**逐份比对**。
      · 段体行数由 `_u4_sections` 给出 ⇒ 起点 = 该标题行的下一行；
      · ★ 必须**剔空行**再比 —— 两边都只收非空行，否则幽灵尾行会把两边**同时**弄错，
        于是「一致」也成了假绿（`-U4F-1` 就是为这条存在的）。
    ★★★ 实测：基线 `(0, 105)`；A3 收空行 `(87,105)` · A4 单边改级别 `(8,105)` ·
      A6 不剔尾空行 `(69,105)` · A7 两边同改级别 `(1,105)` ⇒ 四种都被抓。
    """
    txt = _u4_card_texts('pop')
    bad = tot = 0
    for t in txt.values():
        lines = t.split("\n")
        want = set()
        for title, body in _u4_sections(t):
            idx = [i for i, ln in enumerate(lines)
                   if (m := re.match(r'^(#{2,4})\s*(.+)$', ln))
                   and m.group(2).strip() == title]
            if not idx:
                continue
            i0 = idx[0]
            want.update(j for j in range(i0 + 1, i0 + 1 + len(body))
                        if j < len(lines) and lines[j].strip())
        tot += 1
        if _u4_sec_line_ranges(t, ('边界',)) != want:
            bad += 1
    return (bad, tot)


def _u4_pop_block(mode, per_hit=False):
    """`P135-13` 的统一【⓿ 人口核对】块 —— **分母与实扫必须并排打印**。

    ★★★ 为何这是核心修法（而不是把 103 改成 105）：缺陷本质是「分母取 A、分子取 B，
      而**输出里只有分母**」⇒ 只要两个数并排，任何「跳过 + 仍打印总数」都会当场暴露。
    ★★ 并打三轴表：`legacy`（旧）/`pop`（只修人口）/`all`（人口+revision）——
      **绝不得把 `all` 当成「人口缺陷的代价」**（那是两个独立轴，混算会夸大 30+ 倍）。
    """
    nums, _skip = canonical_nums()
    n_dir = len(nums)
    n_scanned = sum(1 for n in nums if _u4_card_text(n, mode))
    nocard = [n for n in nums if not Ctx(n).card]
    print("\n【⓿ 人口核对（★ 先看这一块）】")
    print(f"   分母（规范目录总数）　　：**{n_dir}**")
    print(f"   实扫（按本口径有副本可读）：**{n_scanned}**")
    print(f"   ★ 无 `_v` 卡的目录　　　：**{len(nocard)}** 个 "
          f"({', '.join(f'DIR-{n}' for n in nocard)})")
    if n_scanned != n_dir:
        print(f"   ★★★ **两个数不等 ⇒ 仍有目录没读到卡，本探针读数不得直接引用**。")
    print(f"   本口径 = `{mode}`：" + {
        'legacy': "现行卡（要求 `_v` 名）；无现行卡者**跳过** ← ★ 旧版口径",
        'pop':    "每卡一张；无现行卡者取**任意名最新副本** ← ★ 最小修复（不动 revision 范围）",
        'all':    "全部副本 ← ★★ **人口 + revision 扩大**，另一个轴，不得当人口代价",
    }[mode])
    # ---- 三轴表（同一探针家族，只报行级/命中级两个计数单位）
    if mode == 'pop':
        print("   ★★ 三轴对照（**逐轴分别报，不得混算**）：")
        print("      | 口径 | 行的总体 | 命中的总体 |")
        print("      |---|---:|---:|")
        for m, lab in (('legacy', '旧（跳 DIR-19/20）'), ('pop', '★ 只修人口'),
                       ('all', '人口 + revision 扩大')):
            rows = _u4_family_rows(m)
            hits = sum(len(_misread_hits(r["text"])) for r in rows)
            print(f"      | {lab} | {len(rows)} | {hits} |")
        print("      ⇒ ★★★ **只修人口 = +3 行**（79→82）；**+103 是 revision 轴**（82→182），")
        print("        是**另一个问题**（是否要把已废弃的旧 revision 也算进纪律总库）。不得合并归因。")


def probe_u4_recount(mode='pop', show_pop=True):
    """`P135-4`+`P135-5` 合并探针：`K27` 四件的**非定义性**读数（只报告，不判定）。

    ★★ 本探针只回答一件事：**这四个读数里，哪些是「真变量」、哪些是「按构造恒真」**。
      恒真者**不得**作为硬纪律的判据（那是把纪律建在同义反复上）。
    ★★★ `P135-13` 修：默认口径改为 `'pop'`（**每卡一张，无现行卡者取任意名最新副本**）
      ⇒ 分母 = 实扫 = **105 张**。旧默认 `'legacy'`（跳 `DIR-19/20`）仍可由
      `--probe-u4-recount-legacy` 逐字节复现。
    """
    d = _u4_recount(mode)
    na, nc = d["n_all"], d["n_clause"]
    pc = lambda kv: f"{kv[0]}/{kv[1]} = {100 * kv[0] / kv[1]:5.1f}%"

    print("=" * 100)
    print("P135-4/5 合并探针 · `K27` 四件的非定义性读数（只报告，不判定）")
    print("=" * 100)
    if show_pop:
        _u4_pop_block(mode)
        print()
    print("总体（`P133-13` 误读禁令族 · 卡片 locus，与 --probe-u4-full 同源）：")
    print(f"  全部行 n={na} · 其中条款行 n={nc}（`R-B`/`R-C`/`R-D` 的分母只能是条款行）")
    print("★★ 每个读数都问一句：它是不是**被总体选择条件蕴含**的？蕴含 ⇒ 恒真 ⇒ 不携带信息。")

    print("\n【① R-A · 容器可定位】分母 = **全部误读禁令行**（★ 不预筛容器）")
    print(f"   旧·严格（标题含「边界」）              {pc(d['RA_old_strict'])}")
    print(f"   旧·广义（+红线/证明义务/不做什么/证据边界） {pc(d['RA_old_broad'])}")
    print(f"   ★新·职能（+{'/'.join(_U4_SEC_FUNC)}） {pc(d['RA_new'])}")
    s = d["RA_sens"]
    print(f"   ★敏感性带（若把过宽的段名也扫进来）：+假说 {s['+假说']}/{na} · "
          f"+工作例 {s['+工作例']}/{na} · +两者 {s['+两者']}/{na}"
          f"  ⇒ {100 * min(s['+假说'], s['+工作例']) / na:.1f}%–{100 * max(s['+两者'], 0) / na:.1f}%")
    print(f"   ★对照 `P134-14` 的 100% —— 那是**按构造**（总体=容器内条款，段不在就取不出条款）")

    print("\n【② R-B · 反向命名】分母 = 条款行")
    print(f"   旧（**有任何引号短语**）      {pc(d['RB_old'])}  ← "
          f"{'**按构造恒真**（引号是入选必要条件）' if d['entail_RB_quote'][0] else '真变量'}")
    print(f"   ★新（引号=**可检索归档对象**）{pc(d['RB_new'])}  ← 真变量"
          f"（严尺 `_U4_ARCH`：D-n/DIR-n/§7.2/证据行/E-n）")
    print(f"     命中：{', '.join(d['RB_arch_hits']) if d['RB_arch_hits'] else '（无）'}")
    print(f"     ★交叉印证：`P133-13` 在 116 条去重断言上测得 4/116 = 3.4% ⇒ 同一把严尺、"
          f"两套总体、都约 3.5%")

    print("\n【③ R-C · 作用域随行】分母 = 条款行")
    print(f"   {pc(d['RC'])}  ← {'按构造恒真' if d['entail_RC_ax'][0] else '真变量'}"
          f"（`P134-14` 的 16.8% 也是真变量 ⇒ 唯一可跨界比较者，`P135-1` §4-1）")

    print("\n【④ R-D · 正向限定】分母 = 条款行")
    print(f"   POS|BOTH（「只测/本卡不…」）  {pc(d['RD_pos_and_both'])}  ← "
          f"{'按构造恒真' if d['entail_RD_pos'][0] else '真变量'}")
    print(f"   严格只算 POS                  {pc(d['RD_pos_only'])}")

    print("\n【⑤ ★★ 结论（本探针只摆事实，判词见文档 §3）】")
    ent = [k for k in ("entail_RB_quote", "entail_RC_ax", "entail_RD_pos") if d[k][0]]
    print(f"   被入选条件**蕴含**（恒真 ⇒ 不携带信息）的读数：{ent if ent else '（无）'}")
    print(f"   ⇒ 旧 `R-B` = {pc(d['RB_old'])} 属此类；新 `R-B` = {pc(d['RB_new'])} 才是真变量。")

    print(f"\n★ `REGISTRY` 未变（本探针不参与判决）：{len(REGISTRY)} 条")
    print("\n★ 只报告，不改变任何判定。")
    return 0


def probe_u4_recount_legacy():
    """`--probe-u4-recount-legacy`：**冻结的旧口径**，供归档读数**逐字节复现**。

    ★★★ `P135-13` 的复现方案 (a)：旧实现冻结成可调用路径。见 `P135-12` §1 的同类理由 ——
      已发布读数（`79 / 55` 等）必须**仍能由当前代码重算**，否则证据链断开。
    ★ 与 `--probe-u4-recount` 的差别**只有两处**：口径 `legacy`（跳 `DIR-19/20`）＋ 不印人口块。
    """
    return probe_u4_recount(mode='legacy', show_pop=False)


def probe_u4_full(mode='pop', show_pop=True):
    """`P135-1` 探针：把 `P134-14` 的三条替代（`R-A`/`R-B`/`R-C`）
    用**同一把尺子**量到 `P133-13` 的误读禁令族上（只报告，不判定）。

    ★★★ `P135-13` 修：默认口径 `'pop'`（每卡一张，无现行卡者取任意名最新副本）
      ⇒ 分母 = 实扫 = **105**，卡片 locus **82** 条、合计 **148**。
      旧默认（跳 `DIR-19/20`）仍可由 `--probe-u4-full-legacy` **逐字节复现**。

    ★ 为何这是**真问题**：`P134-14` 的总体（944 条）是**按 `R-A` 筛出来的**（段存在才取段内条款）
      ⇒ `R-A` 在那边是**常数 100%**，不是测量值。而本族的 145 条在**任意位置**
      ⇒ `R-A` 才是真变量。若偏低，改写路径不是「效果不足」而是「**无处落笔**」。
    """
    nums, _skip = canonical_nums()
    print("=" * 100)
    print("P135-1 探针 · `P134-14` 的改写路径能否外推？—— 同一把尺子、两个总体（只报告，不判定）")
    print("=" * 100)
    print("口径（★ 照拄进任何引用它的文档）：")
    if show_pop:
        # ★★ 现算，不写死 —— 旧版把「145」硬编码进口径串，人口一变就成了假声明
        _n_card = sum(len(_misread_hits(ln))
                      for n in nums for _p, _t in _u4_card_text(n, mode)
                      for ln in _t.splitlines())
        _n_ev = sum(len(_misread_hits(ln))
                    for ln in EVIDENCE.read_text(encoding="utf-8", errors="replace").splitlines())
        print(f"  ① 被测总体 = `P133-13` 的误读禁令（`_misread_hits`，**同一探针不另写词表**），"
              f"去重前 **{_n_card + _n_ev}** 条（卡片 {_n_card} + `evidence` {_n_ev}）")
    else:
        print("  ① 被测总体 = `P133-13` 的误读禁令（`_misread_hits`，**同一探针不另写词表**），去重前 145 条")
    print("  ② 尺子 = `P134-14` 自己的机器：`_u4_sections`/`_U4_SEC_ALT`（容器）、")
    print("     `_U4_Q`（`R-B` 点名 Y）、`_U4_AX`（`R-C` 轴值）、`_U4_CLAUSE`（是否条款行）")
    print("  ③ ★ `A_*` 只对**卡片** locus 有定义；`evidence`/清单不是卡 ⇒ 记 `N/A`（口径限制，**不是**「不满足」）")
    print("  ④ ★ 只判**形态**：`B` 不判那个短语是不是真 `Y`，`C` 不判那个值对不对")
    print("  ⑤ 本读数是**可可行性复核**，**不是** `PASS/FAIL`，**不**进 `REGISTRY`")

    # ---- 采集：与 `probe_misread_prohibition` 同源
    rows = []          # (locus, card, lineno(1-based), line, quoted, is_clause, A_strict, A_broad)
    nocard = 0
    rescued = 0
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            nocard += 1
        # ★★★ `P135-13`：不再 `continue`。按口径取副本（`pop` ⇒ 无现行卡者取任意名最新副本）。
        #   段定位必须**对每个副本各自的全文**算，不能回读 `Ctx(n).text`
        #   （`DIR-19/20` 的 `Ctx.text` 是空串 ⇒ 会把救回的行静默记成「不在容器内」）。
        files = _u4_card_text(n, mode)
        if not ctx.card and files:
            rescued += 1
        for _p, text in files:
            s_strict = _u4_sec_line_ranges(text, ('边界',))
            s_broad = _u4_sec_line_ranges(text, _U4_SEC_ALT)
            for i, ln in enumerate(text.splitlines()):
                hits = _misread_hits(ln)
                if not hits:
                    continue
                for q, _b in hits:
                    rows.append(("card", n, i + 1, ln, q,
                                 bool(_U4_CLAUSE.match(ln.strip())),
                                 i in s_strict, i in s_broad))
    ev_text = EVIDENCE.read_text(encoding="utf-8", errors="replace")
    for i, ln in enumerate(ev_text.splitlines()):
        for q, _b in _misread_hits(ln):
            rows.append(("evidence", None, i + 1, ln, q,
                         bool(_U4_CLAUSE.match(ln.strip())), None, None))
    ck_text = CHECKLIST.read_text(encoding="utf-8", errors="replace")
    for i, ln in enumerate(ck_text.splitlines()):
        for q, _b in _misread_hits(ln):
            rows.append(("checklist", None, i + 1, ln, q,
                         bool(_U4_CLAUSE.match(ln.strip())), None, None))

    card_rows = [r for r in rows if r[0] == "card"]
    ev_rows = [r for r in rows if r[0] == "evidence"]
    ck_rows = [r for r in rows if r[0] == "checklist"]

    if show_pop:
        _u4_pop_block(mode)
    print(f"\n【① 总体】卡片 {len(card_rows)} 条 · `evidence` {len(ev_rows)} 条 · "
          f"清单 {len(ck_rows)} 条 ⇒ 合计 **{len(rows)}** 条（与 `--probe-misread` 同源，应一致）")
    if show_pop:
        print(f"   ★ 有卡目录但无现行卡的卡：{nocard} 张 —— 其中 **{rescued}** 张已按本口径救回"
              f"（『跳过』只应发生在该卡**一个副本都没有**时）")
    else:
        # ★ 冻结的旧措辞（`--probe-u4-full-legacy` 必须与归档输出逐字节一致）
        print(f"   ★ 有卡目录但无现行卡而跳过的卡：{nocard} 张")

    # ---- R-A：只对卡片 locus
    a_strict = [r for r in card_rows if r[6]]
    a_broad = [r for r in card_rows if r[7]]
    print(f"\n【② `R-A`（容器可定位）—— ★ 只对卡片 locus 有定义，n={len(card_rows)}】")
    print(f"   严格容器（`##`–`####` 标题含「边界」）：**{len(a_strict)}/{len(card_rows)}**"
          f"（{len(a_strict) / max(len(card_rows), 1):.1%}）")
    print(f"   广义容器（+红线/证明义务/不做什么/证据边界）：**{len(a_broad)}/{len(card_rows)}**"
          f"（{len(a_broad) / max(len(card_rows), 1):.1%}）")
    print(f"   ★ 对照 `P134-14`：那边的 `R-A` 是 **100%** —— 但**那是按构造的**")
    print(f"     （总体 = 边界段内条款，段不存在就取不出条款）⇒ 它的 `R-A` 是**常数**不是读数。")

    # ---- 条款行分组（`R-B`/`R-C` 只对**卡片条款行**有定义）
    cl_c = [r for r in card_rows if r[5]]
    cl_o = [r for r in rows if r[5] and r[0] != "card"]
    noncl = [r for r in rows if not r[5]]
    print(f"\n【③ 是否「条款行」（`P134-14` 的 `_u4_clauses` 口径：bullet/编号/★/** 开头且 >8 字）】")
    print(f"   卡片条款行 **{len(cl_c)}** · 卡片非条款行（段落散文）**"
          f"{len(card_rows) - len(cl_c)}** · `evidence`/清单条款行 **{len(cl_o)}** · "
          f"非条款行合计 **{len(noncl)}**")
    print("   ★★ **`R-B`/`R-C` 的分母只能是卡片条款行** —— `P134-14` 的两个读数")
    print("      （47.4% / 16.8%）都是在这张卡条款行上量的，**从不**含 `evidence` 行。")
    print("      把 `evidence` 条款行并进分母会**无根据地**稀释两个比例（本探针初版的错，已修）。")

    # ---- R-B / R-C（只对卡片条款行）
    for lab, rx, ref in (("`R-B`（点名 `Y`：含引号短语）", _U4_Q, "47.4%"),
                         ("`R-C`（带轴值 `a=b`）", _U4_AX, "16.8%")):
        hit = [r for r in cl_c if rx.search(r[3])]
        print(f"\n【④ {lab}】n = 卡片条款行 {len(cl_c)}")
        print(f"   命中 **{len(hit)}/{len(cl_c)}**（{len(hit) / max(len(cl_c), 1):.1%}）"
              f"   ★ 对照 `P134-14` 的 {ref}（944 条边界段内条款）")

    # ---- ★ 合取：能“就地改写”的条数
    g = [r for r in cl_c if r[7]]
    print(f"\n【⑤ ★ 合取读数：能**就地改写**的条数（卡片条款行 ∧ 广义容器内）】")
    print(f"   **{len(g)}/{len(cl_c)}**（{len(g) / max(len(cl_c), 1):.1%}）"
          f" ⇒ 其余 **{len(cl_c) - len(g)}** 条**无处落笔**（容器不存在，无法“改在边界段里”）")

    # ---- 逐卡：R-A 的分布（哪些卡的误读禁令**不在**任何边界段内）
    outside = sorted({r[1] for r in card_rows if not r[7]})
    print(f"\n【⑥ `R-A` 缺口：误读禁令**不在**任何边界容器内的卡 {len(outside)} 张】")
    print("   " + ("、".join(f"`DIR-{n}`" for n in outside) if outside else "（无）"))

    print(f"\n【⑦ 去重后的被禁断言】{len({r[4] for r in rows})} 条（与 `P133-13` 的 116 应对上）")
    print("\n★ `REGISTRY` 未变（本探针不参与判决）："
          f"{len(REGISTRY)} 条")
    print("\n★ 只报告，不改变任何判定。")
    return 0


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ★ `P133-15`（Cycle 259）探针：`K26`（**禁止集的可执行性**）的**操作化**。
#
#   `K26` 是 `②留痕` ⇒ **不判 `PASS/FAIL`、不进 `REGISTRY`**，只把三步落成可抄的读数：
#     ① **能不能枚举**（候选形态，机械只报**标记**，判定仍归人）
#     ② **已配几道网** + **形态**（字面 / 形式无关；★★ 「**实测**」与「**声明**」分开报）
#     ③ **是否已明示「不可枚举」**
#
#   ★★★ 本探针的**核心区分**（`K26` 正文要求的两道网必须**形态不同**）：
#     · **字面网（实测）**  = 卡片的 `precheck*.py`/`mech*.py` 里存在**模块级**的
#                            字符串序列常量（≥3 项）⇒ 那是一个**真的 token 表**；
#     · **字面网（声明）**  = 卡片文本里 `S\d+` 与「禁用词/白名单」同现 ⇒ 只是**说法**；
#     · **形式无关网（实测）**= 卡片 py 里存在 **载体类**（`Agg`/`Carrier`/`Tagged`…）
#                            或 **数字来源审计函数**（`*audit*`）⇒ 能让被禁量**不可打印**；
#     · **形式无关网（声明）**= 卡片文本里「形式无关」+「源头/不打印/不算出」同现。
#   ★★ **实测 ≠ 声明**：`P133-8` 的教训是「有守卫 ≠ 守卫够」，此处同理
#      「**说**有两道网 ≠ 两道网在」，故四个布尔值**分列**，汇总只认**实测**。
# ---------------------------------------------------------------------------

#: 字面网**声明**：`S\d+` 守卫名 + token 表措辞（两者**同现**才算，防「白名单」一词被
#:   当标点用 —— 本库里「白名单」出现在**关于**白名单的讨论里很常见）。
_K26_LIT_DECL = re.compile(r"`?S\d+`?", re.I)
_K26_LIT_WORDS = re.compile(r"禁用词|禁止 token|禁止token|黑名单|白名单|词表|token 表|token表")
#: 形式无关网**声明**：必须同时有「形态无关的描述」与「源头动作」。
_K26_FREE_WORDS = re.compile(r"形式无关|不认措辞|不认空格|与措辞无关|形态无关")
_K26_SRC_ACTS = re.compile(r"源头|不可打印|不算出|不算出来|只报布尔|脱敏|身份载体|载体")
#: ③ 明示「不可枚举」——**强信号**：`K26` 步骤 3 的唯一合法出口。
#: ★★★ **实测收紧**（`Cycle 259`）：初版把「判不了 / 不可判定 / 欠定义」也算强信号，
#:   结果 `DIR-38`/`39`/`40`/`104` 四张卡被判成「已明示不可枚举」——全是**误报**：
#:   它们的原句是「★ 不可判定：若 …」，讲的是**测量**不可判定，**不是**禁止集不可枚举。
#:   ⇒ 强信号**只认**带「枚举/穷举/逐一列举」的措辞；三者降为**弱信号**（下），
#:     只报**不**翻转状态（否则 ③ 会变成一条只要写「判不了」就能走的**后门**）。
_K26_NONENUM = re.compile(r"不可枚举|无法枚举|不能枚举|枚举不了|无法穷举|不能穷举"
                          r"|无法逐一列举|不能逐一列举|无法逐项列举")
#: 弱信号：与可枚举性**相关但不特定**的措辞 —— 只报给人看，**不**参与状态机。
_K26_WEAK = re.compile(r"判不了|不可判定|欠定义|无法界定|说不清")
_K26_WHY = re.compile(r"因为|理由|原因|为什么|由于|开放集|推论|二义")

#: 载体类的名字（形式无关网的**实测**信号）—— 只认这些**结构性**名字，避免抓到普通变量。
_K26_CARRIER = re.compile(r"^(Agg|Aggregate|Carrier|Tagged|Wrapped|Sealed|Redacted|"
                          r"Bool|BoolOnly|Opaque)", re.I)
#: 数字来源审计函数名（`DIR-130` 的 `s10_number_audit` 就是这一族）。
_K26_AUDIT = re.compile(r"audit|provenance|trace_?num|num_?src", re.I)


def _k26_ast_lit_lists(src, min_len=3):
    """`src` 里**模块级**字符串序列常量（list/tuple/set，≥`min_len` 项）⇒ 计一个**字面网**。

    ★ 为什么是「模块级」：局部 list 多为中间量，不等于**判据词表**；判据词表必须是卡
      在**开卡时冻结**的东西（`K16` 判读理由）⇒ 只能在模块级。
    ★ 为什么 `min_len=3`：1–2 项的表更像**分支参数**（`("a","b")`）而非**禁止集**
      （实测本库 6 条禁止形式的词表是 `["聚合","中间","合并","累加","sum","mean"]` 这种量级）。
    """
    try:
        with warnings.catch_warnings():      # ★ 卡片 py 里常有 `\l` 这类 escape ⇒ 别吵
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
    except SyntaxError:
        return 0
    n = 0
    for node in tree.body:                     # 只扫**顶层**（模块级）
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        val = node.value
        if not isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            continue
        elts = val.elts
        if len(elts) < min_len:
            continue
        if all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in elts):
            n += 1
    return n


def _k26_ast_carriers(src):
    """`src` 里**形式无关网**的实测信号 ⇒ `(载体类名表, 审计函数名表)`。

    载体类：`class Agg(...)` 这类 —— 让被禁量**根本不以原样存在**；
    审计函数：`def s10_number_audit(...)` 这类 —— 让每个数字**必须带来源**。
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
    except SyntaxError:
        return [], []
    classes, funcs = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _K26_CARRIER.match(node.name):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _K26_AUDIT.search(node.name):
            funcs.append(node.name)
    return classes, funcs


def _k26_nets(card_text, py_srcs):
    """`K26` 步骤 2 的四读数：`{lit_meas, lit_decl, free_meas, free_decl}`（**布尔**）。

    `py_srcs` = [(文件名, 源码)]，来自该卡的 `precheck*.py` / `mech*.py`。
    ★ 四个值**分开**报：实测是**事实**，声明是**说法**；汇总只认实测（`P133-8` 的教训）。
    """
    lit_meas = sum(_k26_ast_lit_lists(s) for _n, s in py_srcs) > 0
    free_meas = False
    for _n, s in py_srcs:
        cls, fns = _k26_ast_carriers(s)
        if cls or fns:
            free_meas = True
            break
    t = card_text
    lit_decl = bool(_K26_LIT_DECL.search(t)) and bool(_K26_LIT_WORDS.search(t))
    free_decl = bool(_K26_FREE_WORDS.search(t)) and bool(_K26_SRC_ACTS.search(t))
    return {"lit_meas": lit_meas, "lit_decl": lit_decl,
            "free_meas": free_meas, "free_decl": free_decl}


def _k26_evidence(py_srcs):
    """`(实)` 两类网的**证据串**（哪个文件、什么名字）⇒ 让 `✓` 可审，而不是一个裸勾。"""
    lit, free = [], []
    for name, src in py_srcs:
        k = _k26_ast_lit_lists(src)
        if k:
            lit.append(f"{name}: {k} 个模块级词表")
        cls, fns = _k26_ast_carriers(src)
        if cls:
            free.append(f"{name}: class {'/'.join(cls)}")
        if fns:
            free.append(f"{name}: def {'/'.join(fns)}")
    return lit, free


def _k26_nonenum(text):
    """`K26` 步骤 3：是否**明示**「不可枚举」、是否写了**为什么判不了**、**触发行**。

    ★★ 返回触发行是**必须**的：③ 的三个词（「判不了」「不可判定」「欠定义」）在本库
      也出现在**与可枚举性无关**的语境里（「该判据不可判定」说的是**测量**，不是
      **禁止集**）⇒ 只报布尔会让读者无法判断这是否是**真的**声明。故把**证据**摊开。
    """
    m = _K26_NONENUM.search(text)
    if not m:
        # ★ 强信号缺 ⇒ `(False, False, 弱信号或 None)`；**不**翻转状态（见 `_k26_state`）。
        w = _K26_WEAK.search(text)
        return False, False, (("弱:" + w.group(0), "（弱信号，不参与状态机）") if w else None)
    line = ""
    for ln in text.splitlines():
        if _K26_NONENUM.search(ln):
            line = _de_emph(ln).strip()
            break
    return True, bool(_K26_WHY.search(text)), (m.group(0), line[:96])


def _k26_forms(flags):
    """机制标记 ⇒ 可抄进开卡声明的**形态候选**（★ 候选，不是判定）。"""
    m = []
    if "LIT" in flags:
        m.append("E-LIT（显式 token 列举）")
    if "COMP" in flags:
        m.append("E-COMP（补集式，前提=列举完整）")
    if "AGG" in flags:
        m.append("U1-AGG（聚合/中间量）")
    if "SRC" in flags:
        m.append("U1-SRC（按来源/阶段）")
    if "CLS" in flags:
        m.append("U1-CLS（开放类别）")
    if "SYM" in flags:
        m.append("U3（符号二义）")
    return m or ["—（无机制标记 ⇒ 人工定）"]


def _k26_state(nets, ne, why):
    """`K26` 四状态（**只认实测**）⇒ `(code, 说明)`。

    ★★★ 抽出成函数是为了让它**可证伪**：`P133-15` 的核心主张是「**实测 ≠ 声明**」，
      若状态机读了 `*_decl`，一个只会声明的卡就会被判成「两道网齐备」——
      这正是 `P133-8`「有守卫 ≠ 守卫够」的同物种错误。夹具 `-K26-9` 专测这一点。
    """
    if ne and why:
        return "NONENUM", "③已明示不可枚举（合法出口）"
    if nets["lit_meas"] and nets["free_meas"]:
        return "TWO", "②两道网（实测齐备）⇒ 满足步骤 2"
    if nets["lit_meas"] or nets["free_meas"]:
        return "ONE", "★只有一道（实测）⇒ **未配网**"
    return "ZERO", "★★零道（实测）⇒ **未配网**"


def _k26_sections(text):
    """`[(heading, body)]` —— 与 `Ctx.sections()` **逐字同规则**，但接受**任意文本**。

    ★★★ 必须独立成函数：`Ctx.sections()` 只解析 `Ctx.text`（= 现行卡）；
      对 `DIR-19/20` 那是**空串** ⇒ 描述性段过滤会**静默失效**（`P135-14` §3 实测：
      若仍用 `ctx.sections()`，`DIR-20` 的散文「显式 del bf0 …」会被算成 1 条禁止语句）。
    """
    out, head, buf = [], "", []
    for ln in text.splitlines():
        m = re.match(r"^(#{2,3})\s+(.*)$", ln)
        if m:
            if head or buf:
                out.append((head, "\n".join(buf)))
            head, buf = m.group(2), []
        else:
            buf.append(ln)
    out.append((head, "\n".join(buf)))
    return out


def _k26_scan(mode, own_sections=True):
    """★ **本探针的**扫描实现（`probe_k26` 与夹具**共用**）⇒ `(有卡数, rows)`。

    ★★★ 为什么必须抽出来：原先这段内联在 `probe_k26` 里，夹具只能**另写一份**
      等价判据去比对 ⇒ 夹具与探针**解耦** ⇒ 探针自己退回错口径时，夹具照旧全绿。
      实测（`P135-14` §6）：把 `sec_ctx` 改回 `list(ctx.sections())` 后
      `--probe-k26` 从 148 变 **149**，而自测仍报 **154/0** —— 一条都没红。
      ⇒ 现由 `-REC-27` 直接断言本函数的结果，回归必红。

    `own_sections=False` **仅供夹具**重现「段回读 `Ctx.text`」这个二阶缺陷。
    """
    pairs = _k26_pairs(mode)
    nums = canonical_nums()[0]
    rows = []          # (n, cn, stmt, forms, nets, nonenum, why, has_free_decl_only)
    n_card = 0
    for n in nums:
        ctx = Ctx(n)
        mine = pairs.get(n) or []
        if not mine:
            continue
        n_card += 1
        # ★ 段来自**同一份文本**（不得回读 `Ctx(n).text`：对 19/20 是空串）
        sec_ctx = (_k26_sections(mine[0][1]) if own_sections
                   else list(ctx.sections()))
        # ★★ 只扫**冻结交付物**（`precheck*.py` / `mech*.py`）—— 与 §2 的机械定义**一致**。
        #   初版扫了 `dir{n}/*.py` 全部 ⇒ 读数取决于**工作区里恰好有哪些 probe 脚本**
        #   （本地镜像与 trainer 文件集不同 ⇒ 两侧输出无法逐字节比对，`Cycle 259` 实测）。
        #   「网」如果只存在于一张一次性 probe 里，它就不是**守卫**。
        py_srcs = []
        for f in sorted(ctx.py, key=lambda q: q.name):
            if not re.match(r"^(precheck|mech)[A-Za-z0-9_]*\.py$", f.name):
                continue
            try:
                py_srcs.append((f.name, f.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
        # ★ `mode='all'` 时 mine 有多个副本 ⇒ 逐副本扫（**另一条轴**，不是人口）
        # ★★ 判据用 `_k26_stmt_filter`（**唯一来源**）—— 夹具与探针共用，防手抄漂移
        seen_global = set()
        for card_p, card_t in mine:
            secs_this = sec_ctx if card_p == mine[0][0] else _k26_sections(card_t)
            ne, why, ne_ev = _k26_nonenum(card_t)
            nets = _k26_nets(card_t, py_srcs)      # ★ 卡片级，hoist 出语句循环
            ev_lit, ev_free = _k26_evidence(py_srcs)
            for ln in _k26_stmt_filter(card_t, secs_this):
                key = _norm_stmt(ln)
                if key in seen_global:
                    continue
                seen_global.add(key)
                h = _sem_hit(ln)
                rows.append((n, card_p.name, _de_emph(ln).strip(), _k26_forms(h[2]),
                             nets, ne, why, ne_ev, ev_lit, ev_free))
    return n_card, rows


def _k26_stmt_filter(text, secs):
    """该文本在给定段视图下的**语句**（去重后）⇒ 探针与夹具共用的**唯一**判据。

    ★ 抽出来是为了让夹具与探针**不可能**各自漂移（`P134-14d` 的教训：
      手抄判据会漂）。过滤器顺序 = 表格行 → `_sem_hit` → 描述性段 → `_norm_stmt` 去重。
    """
    out, seen = [], set()
    for ln in text.splitlines():
        if _TABLE_ROW.match(ln):
            continue
        if not _sem_hit(ln):
            continue
        if any(ln in b.splitlines() and _DESCRIPTIVE_HEAD.search(h)
               for h, b in secs):
            continue
        k = _norm_stmt(ln)
        if k in seen:
            continue
        seen.add(k)
        out.append(ln)
    return out


def _k26_wiring():
    """★★★ `probe_k26` 的**接线**可观测事实 —— 夹具 `-REC-28` 用。

    ★★★ 动机（`P135-15`）：`P135-14` 修了「夹具与探针解耦」的**一**处，但那是
      **按函数**看的。`P135-15` 改用**注入实测**逐行为问，实测出**四条生产行为
      零夹具覆盖** —— 全部 155/0 全绿：

        | 变异 | 破坏的行为 | 实测签名 `(语句, 有网卡, 两道网卡, all−pop)` |
        |---|---|---|
        | M2 | `_k26_scan` 只看**首副本**（丢 `all` 的副本轴） | `(148, 7, 1, **16**)` |
        | M3 | 扫**全部** `.py`（不止 `precheck|mech`） | `(148, **34**, **4**, 78)` |
        | M9 | `py_srcs` 恒空（**网永远扫不到**） | `(148, **0**, **0**, 78)` |
        | 基线 | — | `(148, **7**, **1**, 78)` |

      ⇒ 四者**签名互异** ⇒ 一条断言即可同时罩住 M2/M3/M9。

    ★★ 第 5 项（未知口径）的**准确**说法 —— 不要重犯「把冗余防御当缺陷」的错：
      实测 `_k26_pairs('nope')` **自己就抛** `ValueError`（来自 `_u4_card_text`），
      所以删掉 `probe_k26` 自己那道守卫后，`probe_k26('nope')` **仍然抛**
      ⇒ 该守卫是**冗余防御**，M7 是**语义空变异**、**不可观测** ⇒ ★ **不是缺陷**，
      `-REC-24` 的绿**不是**假信心。本项钉的是**对外可观测契约**
      （「任何未知口径都必须 `ValueError`」），**不**主张它是唯一实现路径。

    ★★ 另一处**修正**（`P135-15` §5，`P135-14` §8 的措辞过宽，原文留档不改）：
      `_norm_stmt` 去重**并非**「恒 0 次触发」—— 实测 `legacy`/`pop` 各 **0** 次、
      **`all` 模式 155 次**（同一张卡多副本才触发）。`P135-14` 的结论
      （`148−145 = 3` 全部来自描述性段过滤、无一条来自去重）**在 legacy/pop 内仍成立**，
      但「恒」字**外推到 `all` 即错**。本函数 `delta` 项实测就能察觉去重被关掉。

    ★★ 本函数**只**从生产代码取数（`_k26_scan` / `probe_k26`），不复算任何聚合。
    """
    n_card, rows = _k26_scan('pop')
    with_net = {r[0] for r in rows if r[4]['lit_meas'] or r[4]['free_meas']}
    two = {r[0] for r in rows if r[4]['lit_meas'] and r[4]['free_meas']}
    delta = len(_k26_scan('all')[1]) - len(rows)
    # ★ 第 4 项**直接问 `probe_k26` 自己**（不是 `_k26_pairs`）
    try:
        probe_k26('nope', show_pop=False)
        guard = 'no-raise'
    except ValueError:
        guard = 'ValueError'
    except Exception as e:                                    # noqa: BLE001
        guard = type(e).__name__
    return (len(rows), len(with_net), len(two), delta, guard)


# ---------------------------------------------------------------------------
# `P135-16` 面②③：`--all` 判决的**接线**取数器 —— 夹具 `-REC-31` 用。
#   ★★★ 动机同样是注入实测。本轮在面②③实测出**两个真洞**（改造前 158/0 全绿）：
#     · `k04`：把它的 `R(FAIL,` 改成 `R(PASS,` ⇒ `--all` **11 张卡 PASS**、271→260，
#       而 `--selftest` **零红** ⇒ 11 张卡的 K4 判决**完全无夹具**。
#     · `Ctx.sections`：把 `#{2,3}` 放宽成 `#{1,3}` ⇒ `--all` 384→387，
#       `--selftest` **零红** ⇒ 所有谓词共同依赖的**分节器**无人守。
#   ★★ 两者都通过 `--all` 的**计数**才可观测 ⇒ 夹具必须复刻 `--all` 的计数法
#     （含 `if not ctx.card: continue` 这条跳过，否则会算成 105×13=1365 而非 1339）。
# ---------------------------------------------------------------------------
def _all_wiring():
    """复刻 `--all` 的计数 ⇒ `((PASS, FAIL, N/A), 各 k 的 FAIL 元组)` —— 夹具 `-REC-31`。

    ★★★ **必须逐字复刻主循环**（`main()` 的 `--all` 分支）：
      ① 卡集 = `canonical_nums()[0]`（105 张，含 `DIR-19/20`）；
      ② ★★ **无现行卡的卡整张跳过**（`if not ctx.card: continue`）⇒ 实际 **103 张**
         （`DIR-19/20` 的卡文件名是 `DIRECTION_rev15.md` / `rev11..16`，
          而 `Ctx.card` 的 glob 是 `DIRECTION_rev{num}_v*.md` ⇒ 永远不匹配）；
          ★ 这一步**不可省** —— 省了就变 105×13=**1365**，与 `--all` 的 **1339** 不符。
      ③ 每张卡 × `sorted(REGISTRY)`（13 条）逐个累计 `r.status`。

    ★★★ 实测签名表（`--all` 与 `(PASS,FAIL,N/A)` 均已核）：

    | 变异 | (PASS, FAIL, N/A) | FAIL 元组首项(K4) |
    |---|---|---|
    | 基线 | `(384, 271, 684)` | `11` |
    | `k04` FAIL→PASS | `(395, 260, 684)` | **0** |
    | `Ctx.sections` 认一级标题 | `(387, 270, 682)` | **10** |
    | `k22` FAIL→PASS | `(396, 259, 684)` | 11（K22 项 12→0） |

    ★ **同时**返回元组与三元组：只留三元组则 `k04` 与 `k22` 的差别被掩盖，只留元组则
      「总数对不对」无法一眼看出。
    ★★ **未覆盖**（如实记）：
      · `k17` —— 它的 `R(FAIL,)` 分支在当前语料**从不触发**（实测 FAIL→PASS 后 `--all` 逐位不变）
        ⇒ **结构性空**，本夹具天然看不见，也**不应**为它造夹具；
      · `k16` / `k25` —— 段内**没有** `R(FAIL,)`（`k16` 已 `[降级]` 为 `②留痕`、不判）
        ⇒ 无可注入的 FAIL 分支。
    ★★ 代价：本函数约 **1.6 s**（13 条 × 103 卡），是 `--selftest` 里最慢的一项；
      换来的是「全部 13 条纪律 × 103 张卡的判决」整体受钉。
    """
    canon, _skip = canonical_nums()
    ks = sorted(REGISTRY)
    per = {k: {} for k in ks}
    tot = {PASS: 0, FAIL: 0, NA: 0}
    for n in canon:
        ctx = Ctx(n)
        if not ctx.card:          # ★★ 与 `main()` 的 `--all` 分支逐字一致
            continue
        for k in ks:
            st = REGISTRY[k](ctx).status
            per[k][st] = per[k].get(st, 0) + 1
            tot[st] += 1
    return ((tot[PASS], tot[FAIL], tot[NA]),
            tuple(per[k].get(FAIL, 0) for k in ks))


def _k26_axis(mode):
    """某口径的 `(实扫卡, 含语句卡, 语句)` —— 夹具 `-REC-19/20/21` 用。

    ★★★ `P135-15` 改造：原先是**第二份聚合实现**（自己再跑一遍
      `_k26_pairs` + `_k26_stmt_filter` + `_norm_stmt` 的循环）⇒ 与 `probe_k26`
      实际走的 `_k26_scan` **解耦**：把 `_k26_scan` 改坏，`-REC-19/20` 照旧全绿
      （`P135-14` §6-2 的同一个缺陷型，只是当初只发现了一处）。
      ⇒ 现**改为从 `_k26_scan` 的 rows 直接推导**，探针一退步这两条**立刻红**。
    ★ 等价性已实测：三口径 `(legacy,pop,all)` 逐一相同 —— `(103,69,145)`
      `(105,70,148)` `(105,83,226)`。
    """
    n_card, rows = _k26_scan(mode)
    return (n_card, len({r[0] for r in rows}), len(rows))


def _k26_nstmt(n, mode, own_sections=True):
    """单卡语句数；`own_sections=False` 时**故意**回读 `Ctx(n).sections()`
    （= 重现二阶缺陷，仅供夹具 `-REC-22` 证明「只改闸门会多算 1 条」）。"""
    tot, seen_all = 0, set()
    for _q, t in _k26_pairs(mode).get(n) or []:
        secs = _k26_sections(t) if own_sections else list(Ctx(n).sections())
        for ln in _k26_stmt_filter(t, secs):
            k = _norm_stmt(ln)
            if k in seen_all:
                continue
            seen_all.add(k)
            tot += 1
        if not own_sections:
            break                      # 只重放「错口径」的第一次，够证明差异
    return tot


def _k26_bad_mode():
    """未知口径必须抛 `ValueError`（`P135-13` 的 `-REC-17` 同型：静默降级是缺陷）。"""
    try:
        _k26_pairs('nope')
    except ValueError:
        return 'ValueError'
    except Exception as e:                                    # noqa: BLE001
        return type(e).__name__
    return 'no-raise'


def _k26_family_overlap(mode):
    """`(交集, K26族行, U4族行)` —— 两族判据不同（`_sem_hit` vs `_misread_hits`）。

    ★★★ 动机：`probe_k26` 的「145/148」与 `probe_u4` 的「145/148」是**同名不同义**的
      两对数（`P135-14` §5 列了三个 148）。实测**交集 = 0** ⇒ 任何跨族相加/相减都无意义。
    """
    sem, mis, mis_tbl = set(), set(), set()
    for n in range(1, 300):
        for q, t in _u4_card_text(n, mode):
            for ln in t.splitlines():
                on_tbl = bool(_TABLE_ROW.match(ln))
                # ★ `probe_k26` **跳过**表格行；`probe_u4` **不跳** ⇒ 两族口径本就不同
                if _sem_hit(ln) and not on_tbl:
                    sem.add((n, q.name, ln.strip()))
                if _misread_hits(ln):
                    mis.add((n, q.name, ln.strip()))
                    if on_tbl:
                        mis_tbl.add((n, q.name, ln.strip()))
    return (len(sem & mis), len(sem), len(mis), len(mis_tbl))


def _k26_raw_desc(mode):
    """`(原始 _sem_hit 行, 被描述性段吃掉的行, 语句)` —— 拆开 145/148 的来源。"""
    raw = desc = 0
    kept = 0
    for n in range(1, 300):
        for _q, t in _u4_card_text(n, mode):
            secs = _k26_sections(t)
            seen = set()
            for ln in t.splitlines():
                if _TABLE_ROW.match(ln):
                    continue
                if not _sem_hit(ln):
                    continue
                raw += 1
                if any(ln in b.splitlines() and _DESCRIPTIVE_HEAD.search(h)
                       for h, b in secs):
                    desc += 1
                    continue
                k = _norm_stmt(ln)
                if k in seen:
                    continue
                seen.add(k)
                kept += 1
    return (raw, desc, kept)


def _k26_pairs(mode):
    """`{card: [(path, text)]}` —— 本探针要扫的卡片文本（口径唯一开关在 `_u4_card_text`）。

    ★ `legacy`/`pop` ⇒ 每卡**一份**（现行卡 / 无现行卡时取任意名最新副本）；
      `all` ⇒ 每卡**多份**（人口 + revision 扩大）⇒ ★ 这是**另一条轴**：
      它把「一张卡写过几版」放大成「几条语句」，**不得**当成人口缺陷的代价报。
    """
    out = {}
    for n in canonical_nums()[0]:
        fs = _u4_card_text(n, mode)
        if fs:
            out[n] = fs
    return out


def _k26_pop_block(mode, nums, pairs):
    """【⓿ 人口核对】+ 三轴表 —— `P135-12`/`P135-13` 的修法复用。

    ★ 目的：把「分母 / 实扫 / 被口径丢掉的是谁」**印在读数前面**，
      免得读者只看到「有卡 103」而以为规范目录就是 103。
    """
    ctxs = {n: Ctx(n) for n in nums}
    no_v = [n for n in nums if ctxs[n].card is None]
    mean = {'legacy': '现行卡（要求 `_v` 文件名），**无则跳过**（旧行为）',
            'pop': '现行卡；无现行卡者取**任意名最新副本**（每卡一张，不动 revision）',
            'all': '**全部副本**（人口 + revision 扩大）⇒ ★ 另一条轴'}[mode]
    print("\n【⓿ 人口核对（★ 先看这一块）】")
    print(f"   分母（规范目录总数）　　：{len(nums)}")
    print(f"   实扫（本口径有卡片可读）：{len(pairs)}")
    print(f"   ★ 无 `_v` 卡的目录　　　：{len(no_v)} 个"
          + (f" ({', '.join(f'DIR-{n}' for n in no_v)})" if no_v else ""))
    print(f"   本口径 = `{mode}`：{mean}")
    if no_v:
        kept = [n for n in no_v if n in pairs]
        print(f"   ★ 其中被本口径**救回**：{len(kept)} 个"
              + (f" ({', '.join(f'DIR-{n}' for n in kept)})" if kept else "")
              + f"；仍**未**计入：{len(no_v) - len(kept)} 个")
    # ---- 三轴表（逐轴分开报，不得合并归因）----
    tri = []
    for m in ('legacy', 'pop', 'all'):
        pp = _k26_pairs(m)
        ns = set()
        cnt = 0
        seen_by_card = {}
        for n, fs in pp.items():
            seen = set()
            for _p, t in fs:
                secs = _k26_sections(t)
                for ln in t.splitlines():
                    if _TABLE_ROW.match(ln):
                        continue
                    if not _sem_hit(ln):
                        continue
                    if any(ln in b.splitlines() and _DESCRIPTIVE_HEAD.search(head)
                           for head, b in secs):
                        continue
                    k = _norm_stmt(ln)
                    if k in seen:
                        continue
                    seen.add(k)
                    cnt += 1
                    ns.add(n)
            if seen:
                seen_by_card[n] = len(seen)
        tri.append((m, len(pp), len(seen_by_card), cnt))
    print("\n   ★★ 三轴逐轴分开报（**不得**把 `all` 的增量当人口缺陷的代价）：")
    print(f"      {'口径':<8}{'实扫卡':>8}{'含语句卡':>10}{'语句':>8}")
    for m, a, b, c in tri:
        print(f"      {m:<8}{a:>8}{b:>10}{c:>8}")
    print(f"      ⇒ **只修人口**（`legacy`→`pop`）增量 = 语句 "
          f"**{tri[1][3] - tri[0][3]:+d}** / 含语句卡 **{tri[1][2] - tri[0][2]:+d}**"
          f" / 实扫卡 **{tri[1][1] - tri[0][1]:+d}**")
    print(f"      ⇒ `all` 相对 `pop` 的增量 = 语句 **{tri[2][3] - tri[1][3]:+d}** —— "
          "这是 **revision 轴**（同一张卡的多版被重复计入），**另一个问题**")


def probe_k26(mode='pop', show_pop=True):
    """`P133-15` 探针：把 `K26` 的三步**逐卡落成可抄读数**（只报告，不判定）。

    ★ 不进 `REGISTRY`、不改 `PASS/FAIL/N/A`、**不替卡片发明白名单**
      （那只能由卡片**开卡时**冻结，沿 `K16` 判读的理由）。

    ★★★ `P135-14`：本探针原先**四**处都读 `Ctx.card`/`Ctx.text`，而 `Ctx.card` 的 glob
      要求 `_v` 文件名 ⇒ `DIR-19`（`DIRECTION_rev15.md`）与 `DIR-20`（`DIRECTION_rev11..16.md`
      加上 `DIRECTION.md`）的 `Ctx.card is None` ⇒ 被 `if not ctx.card: continue` **静默丢掉**
      ⇒ 「有卡 **103**」而规范目录是 **105**。四处必须**一起**改：
        ① 人口闸门 `if not ctx.card: continue` · ② `sec_ctx`（描述性段过滤）·
        ③ `ctext`（`_k26_nonenum`/`_k26_nets` 的输入）· ④ 语句扫描的 `ctx.text`。
      ★★ **只改 ① 会制造新错**：`DIR-20` 会多算 1 条**描述性散文**
        （`显式 del bf0 …`）⇒ 语句从正确的 **148** 变成 **149**。实测见 `P135-14` §3。
      ★ 段定位（②）必须由**同一份文本**现算，不能回读 `Ctx(n).text` —— 那对 19/20 是空串
        （与 `P135-13` 修 `_u4_recount` 的同型缺陷）。

    `mode` 复用 `_u4_card_text` 的唯一开关（`P135-13` 建立），语义见该函数：
      `'legacy'` = 现状（要求 `_v`，无则**跳过**）⇒ `--probe-k26-legacy` 用它逐字节复现归档件
      `'pop'`    = **只修人口**（无现行卡时取任意名最新副本），**默认**
      `'all'`    = 人口 + revision 扩大 ⇒ ★ **另一个轴**，不得当成人口缺陷的代价
    `show_pop=False` ⇒ 不打印 ⓿ 人口核对与三轴表（保持 legacy 逐字节可比）。
    """
    if mode not in ('legacy', 'pop', 'all'):
        raise ValueError(f"未知口径 {mode!r}（probe_k26 只接受 legacy/pop/all）")
    print("=" * 100)
    print("P133-15 探针 · `K26`（禁止集的**可执行性**）的操作化读数（只报告，不判定）")
    print("=" * 100)
    print("口径（★ 抄进开卡声明时**照抄这四行**）：")
    print("  ① 能枚举 ⇒ 至少**两道**网，且**形态互不相同**：(i) **字面网** ＋ (ii) **形式无关网**")
    print("     ★ 只有一道**字面**网的判「**未配网**」（`P133-8` 实测字面网命中 2/6、漏 4/6）")
    print("  ② 不能枚举 ⇒ **明示「不可枚举」＋ 写明为什么判不了** ＋ 该条降 `②留痕`；")
    print("     且**不得**再声称「已被 `S\\d+` 守住」")
    print("  ③ 本探针把**实测**与**声明**分列：`(实)` = 在卡片 py 里找到了结构证据，")
    print("     `(声)` = 只在卡片文本里**说**有。★★ 汇总只认 `(实)`。")
    print("  ④ `K26` 是 `②留痕` ⇒ 下列读数**不是** `PASS/FAIL`，而是**开卡时要声明的四个布尔值**")

    nums, skip = canonical_nums()
    if skip:
        print(f"   ★ 跳过非规范目录 {len(skip)} 个：{', '.join(map(str, skip))}")
    pairs = _k26_pairs(mode)
    if show_pop:
        _k26_pop_block(mode, nums, pairs)
    print(f"\n【① 逐卡扫描】规范目录 {len(nums)} 个")

    n_card, rows = _k26_scan(mode)
    n_stmt = len(rows)

    print(f"   有卡 {n_card} 张；含禁止语句 **{len({r[0] for r in rows})}** 张；"
          f"禁止语句 **{n_stmt}** 条")

    # ---------- ② 逐卡「开卡声明」草稿 ----------
    print("\n【② 逐卡「开卡声明」草稿（可直接抄）】")
    by_card = {}
    for r in rows:
        by_card.setdefault(r[0], []).append(r)
    #   ★ 汇总口径：四状态 —— 只认**实测**
    st_no_net = st_one_lit = st_two = st_non = 0
    for n in sorted(by_card):
        rs = by_card[n]
        cn = rs[0][1]
        nets = rs[0][4]
        ne, why, ne_ev = rs[0][5], rs[0][6], rs[0][7]
        ev_lit, ev_free = rs[0][8], rs[0][9]
        n_lit = int(nets["lit_meas"]) + int(nets["lit_decl"])
        n_free = int(nets["free_meas"]) + int(nets["free_decl"])
        print(f"\n   DIR-{n}（{cn}）· 禁止语句 {len(rs)} 条 · 卡片级 ③明示不可枚举："
              f"{'✓' if ne else '✗'}{'（附理由）' if ne and why else '（★无理由）' if ne else ''}"
              + (f" ⟵ 触发 `{ne_ev[0]}`：「{ne_ev[1]}」" if (ne and ne_ev) else
                 (f" ⟵ ★弱信号 `{ne_ev[0]}`（**不**算 ③ 的合法出口，仅提示人工复核）"
                  if ne_ev else "")))
        print(f"     ② 网 · 字面(实){'✓' if nets['lit_meas'] else '✗'}"
              f"/字面(声){'✓' if nets['lit_decl'] else '✗'}"
              f" · 形式无关(实){'✓' if nets['free_meas'] else '✗'}"
              f"/形式无关(声){'✓' if nets['free_decl'] else '✗'}")
        for e in (ev_lit + ev_free):
            print(f"       (实)证据：{e}")
        # 状态机（**只认实测**）
        _code, state = _k26_state(nets, ne, why)
        st_non += (_code == "NONENUM")
        st_two += (_code == "TWO")
        st_one_lit += (_code == "ONE")
        st_no_net += (_code == "ZERO")
        print(f"     ⇒ 判定**留给开卡人**；机械状态 = {state}")
        if not ne and not nets["free_meas"]:
            print("       ★ 若①判为「不可枚举」⇒ 必须**补 ③ 明示 + 理由**（`K26` 步骤 3）")
        for stmt, forms in [(r[2], r[3]) for r in rs]:
            print(f"       · ① 形态候选：{'、'.join(forms)}")
            print(f"         「{stmt[:96]}」")

    # ---------- ③ 汇总 ----------
    print("\n【③ 汇总（★ 只认实测；不构成 `PASS/FAIL`）】")
    print(f"  ③已明示不可枚举（合法出口）：**{st_non}** 张")
    print(f"  ②两道网实测齐备　　　　　　：**{st_two}** 张")
    print(f"  ★只有一道实测网（未配网）　：**{st_one_lit}** 张")
    print(f"  ★★零道实测网（未配网）　　：**{st_no_net}** 张")
    print("  ★ ★★ **未配网合计 = "
          f"{st_one_lit + st_no_net} 张** —— 但**不得**读成「这些卡违规」：")
    print("    `K26` 是 `②留痕`，判定「能不能枚举」的是**人**；本探针只把**事实**摆出来。")
    print("  ★ 同样**不得**读成「配了网的卡就合规」：实测只证明**网在**，不证明**网够**")
    print("    （那是 `K25`/`--probe-guard-coverage` 的问题，且它也判不了）。")

    # ---------- ④ 不改判定 ----------
    print("\n【④ 本探针未触碰判定】")
    print(f"   `REGISTRY` 仍是 {len(REGISTRY)} 条：{sorted(REGISTRY)}")
    print(f"   清单 `①自动化` 集合仍是 {sorted(checklist_auto())}（两者相等 ⇒ 无新增硬门）")
    print("   ⇒ `PASS/FAIL/N/A` 计数与本探针**无关**；`--all` 的判决一字未动。")
    print("\n★ 只报告，不改变任何判定。")
    return 0


# ---------------------------------------------------------------------------
# P134-14（Cycle 261）探针：`U4`（误读/解读禁令）的**改写路径**操作化读数
# ---------------------------------------------------------------------------
#   `U4` 原句形如「**不得把 X 读成 Y**」。★ **Y 是「推论方式」的开放集** ⇒ 任何守卫都
#   判不了 ⇒ **不能**把 `U4` 记成「可枚举」（那是 `P133-1` 防的**假 `PASS`**）。
#   本探针只实现**三条可判的形态替代**，它们判的是**形态齐备性**，不是推论：
#     R-A **容器化**  ：边界段能被**机械定位**（`##`–`####` 标题含「边界」且非文档标题行）
#     R-B **反向命名**：段内条款**点名 Y**（引号短语）—— 名字一旦落盘，核对者只需检索名字
#     R-C **作用域随行**：段内条款带 X 的**轴值**（`a=b` 形式的冻结值）
#   ★★ 三条**都不判**「`Y` 是否真的没被写进结论」⇒ 只报告、不判定、不进 `REGISTRY`。

_U4_Q = re.compile(r'[「『“"]([^」』”"]{2,60})[」』”"]')
_U4_AX = re.compile(r'(?:\$[^$\n]{0,40}\{[=＝][^}]*\}'
                    r'|[A-Za-z_\\][A-Za-z0-9_\\^{}]*\s*[=＝]\s*[-\d.$,{}\\])')
_U4_NEG = re.compile(r'不得|不可|不能|不构成|不回答|不是|未|非|无')
_U4_CLAUSE = re.compile(r'^(?:[-*+]|\d+[.、)]|★|\*\*)\s*')


_U4_SEC_ALT = ('边界', '红线', '证明义务', '不做什么', '证据边界')


def _u4_ver(name):
    """从 `DIRECTION_*.md` 文件名取版本号；**无 `_v` 的也认**（返回 0 而不是抛错）。

    ★★★ `P135-10`：`P134-14` 的 `R-A` 读数（97/101）**不可复现**的根因之一，正是
      用 `DIRECTION_*_v*.md` 做 glob —— `DIR-19` 的卡片叫 `DIRECTION_rev15.md`、
      `DIR-20` 的叫 `DIRECTION_rev11.md`…`rev16.md`，**都不含 `_v`** ⇒ 它们
      **进分母、永不进分子**，也**不会**被报成「缺失」（根本没被扫描）
      ⇒ 静默的分母虚增 2。★ 见 `revolve/P135-10-RA-97-PROVENANCE.md`。
    """
    m = re.search(r'_v(\d+)\.md$', name)          # `..._rev20_v3.md` → 3（`_v` 优先）
    if m:
        return int(m.group(1))
    m = re.search(r'_rev(\d+)\w*\.md$', name, re.I)  # `..._rev15.md` → 15 · `..._rev26b.md` → 26
    return int(m.group(1)) if m else 0


def _u4_card_files(d):
    """某卡的**全部** `DIRECTION_*.md`（任意文件名，按版本升序）。

    ★★★ `P135-10` 硬约束：**不得**用 `_v` 做前缀/后缀要求 —— 见 `_u4_ver` 的说明。
      凡新的 `U4` 探针须经此函数取副本，否则会重犯「静默分母虚增」。
    """
    fs = [q for q in d.glob('DIRECTION_*.md') if 'archived' not in q.name]
    return sorted(fs, key=lambda q: _u4_ver(q.name))


def _u4_census_targets():
    """从 `P133-10` 普查表**算**出 `U4` 语句数与卡集（不再硬编码）。

    ★★★ `P135-12`：`--probe-u4` 曾把「**7** 条 / **6** 张卡」与
      `TARGETS = {35,36,38,39,40,129}` 写成**硬编码字串/集合**，不参与计算
      ⇒ 若 `P133-10` 普查结果变了，探针里的字串**不会跟着变**
      ⇒ 「读数与生成它的代码**解耦**」。
    ★ 本函数把唯一来源定在普查文件本身：解析 `| **U4** |` 行。
    ★ 返回 `(条数, 卡号有序元组, 来源路径)`；文件不可读 ⇒ `(0, (), path)` 且调用方须报「不可读」
      而不是静默当作 0 条。
    """
    p = REVOLVE / 'P133-10-SEMANTIC-DISCIPLINE-CENSUS.md'
    if not p.exists():
        return (0, (), p)
    n = 0
    cards = set()
    for ln in p.read_text(encoding='utf-8', errors='replace').splitlines():
        if '| **U4** |' not in ln:
            continue
        cells = [c.strip() for c in ln.strip().strip('|').split('|')]
        if len(cells) < 2:
            continue
        m = re.fullmatch(r'D(\d+)', cells[1])
        if not m:
            continue
        n += 1
        cards.add(int(m.group(1)))
    return (n, tuple(sorted(cards)), p)


def _u4_sections(text, kws=('边界',)):
    """`R-A` 的定位器：返回 [(标题, 行列表)]。

    ★ 只认 `##`–`####`（**不认** `#` 一级标题）—— 因为 `# DIRECTION · DIR-46 —— …
      容量/长期干扰边界` 这类**文档标题**里也含「边界」，一级标题若入口径就是假阳性。
    ★ 另排除以 `DIRECTION` 开头的行（防御：有人在 `##` 里写文档标题）。
    """
    hs = [(m.start(), m.group(1), m.group(2).strip())
          for m in re.finditer(r'^(#{2,4})\s*(.+)$', text, re.M)]
    out = []
    for i, (p, _lv, txt) in enumerate(hs):
        if any(k in txt for k in kws) and not txt.startswith('DIRECTION'):
            e = hs[i + 1][0] if i + 1 < len(hs) else len(text)
            body = text[p:e].split('\n')[1:]
            while body and not body[-1].strip():   # ★ 剔尾空行（`-U4-3` 夹具钉住）
                body.pop()
            out.append((txt, body))
    return out


def _u4_clauses(lines):
    """段内**条款行**：以 bullet / 编号 / `★` / `**` 开头且长度 > 8。"""
    out = []
    for ln in lines:
        s = ln.strip()
        if len(s) > 8 and _U4_CLAUSE.match(s):
            out.append(s)
    return out


def _u4_parts(clause):
    """返回 (点名Y, 带轴值, 带否定) 三个布尔。

    ★ **只判形态**：`点名Y` 判的是「有引号短语」，**不**判那个短语是不是真的 Y。
    """
    return (bool(_U4_Q.search(clause)),
            bool(_U4_AX.search(clause)),
            bool(_U4_NEG.search(clause)))


_U4_POS = re.compile(r'只(?:测|回答|覆盖|能|在|限|许|给|对|有|作)|本卡(?:只|不)|'
                      r'条件于|以[^，。]{0,14}为界|仅(?:测|在|限)')


def _u4_form(clause):
    """条款**句型**：`NEG`（「不得…」禁令型）/ `POS`（「只许/只测/本卡不…」正向型）/ `BOTH` / `NONE`。

    ★★ 这是 `P134-14` 的**核心读数**：正向句型（`POS`）是「不得把 X 读成 Y」的
       **首选替代** —— 它**可判**（判「有没有正向限定词」）且**可执行**（写不出 X 的界
       就是没写边界），而禁令型必须先把 `Y` 想出来才写得下。
    """
    neg = bool(_U4_NEG.search(clause))
    pos = bool(_U4_POS.search(clause))
    return "BOTH" if (neg and pos) else "NEG" if neg else "POS" if pos else "NONE"


def _u4_ev_cells(text):
    """证据行的**边界栏**：返回 [(D-xx, 正文)]（只认 `| **边界** |` 形态）。"""
    hits = [(m.group(1), m.start())
            for m in re.finditer(r'^### \*\*`?(D-\d+)`?\*\*', text, re.M)]
    out = []
    for i, (n, p) in enumerate(hits):
        e = hits[i + 1][1] if i + 1 < len(hits) else len(text)
        for line in text[p:e].split('\n'):
            if re.match(r'\| \*\*边界', line) and line.count('|') >= 3:
                out.append((n, line.split('|')[2].strip()))
    return out


def _u4_ev_flags(body):
    """证据行边界栏的四读数：空 / 纯「无」/ 无否定命题 / 无轴值。"""
    wu = bool(re.fullmatch(r'[「"]?无[」"]?。?\s*', body)) if body else False
    return {
        "empty": not body,
        "wu": wu,
        # ★ 纯「无」**一个命题都没断言** ⇒ 不算「有否定命题」（`-U4-8` 夹具钉住）；
        #   否则 `_U4_NEG` 里的「无」会把它自己判成「有否定」，读数就自相矛盾了。
        "neg": bool(body) and not wu and bool(_U4_NEG.search(body)),
        "axis": bool(_U4_AX.search(body)) if body else False,
    }


def probe_u4():
    """`P134-14` 探针：把 `U4` 的**三条形态替代**逐卡落成可抄读数（只报告，不判定）。

    ★ 不进 `REGISTRY`、不改 `PASS/FAIL/N/A`、**不**替任何卡改一个字。
    """
    print("=" * 100)
    print("P134-14 探针 · `U4`（误读/解读禁令）的**改写路径**读数（只报告，不判定）")
    print("=" * 100)
    print("口径（★ 照抄进开卡声明/新纪律时**照抄这五行**）：")
    print("  ① `U4` = 「不得把 X 读成 Y」，`Y` 是**推论方式的开放集** ⇒ 守卫判不了")
    print("     ⇒ **不得**据此把 `U4` 记成「可枚举」（`P133-1` 防的假 `PASS`）")
    print("  ② 可判的**只有形态**：`R-A` 容器可定位 · `R-B` 条款点名 `Y` · `R-C` 条款带轴值")
    print("  ③ 三条**都不判**「`Y` 是否真的没被写进结论」⇒ 现状符合 ≠ 推论没越界")
    print("  ④ `R-A/R-B/R-C` 判的是**齐备性**：某条缺轴值 ⇒ 不是「卡错了」，是**形态未齐**")
    print("  ⑤ 下列读数**不是** `PASS/FAIL`，是**开卡时必须声明的三个布尔值**")

    nums, skip = canonical_nums()
    if skip:
        print(f"   ★ 跳过非规范目录 {len(skip)} 个：{', '.join(map(str, skip))}")
    print(f"\n【① 卡 locus（`DIRECTION_*` 的边界段）】规范目录 {len(nums)} 个")

    # ★★★ `P135-12`：此行是**硬编码**，不参与计算 ⇒ 若 `P133-10` 普查结果变了，本行**不会跟着变**
    #   （「读数与生成它的代码**解耦**」）。
    #   ★ 校验过的当前值 = `7` 条 / `{35,36,38,39,40,129}`（与普查 `| **U4** |` 行一致）。
    #   ★★ **本题未改输出**（`--probe-u4` 的 stdout 是归档件 `revolve/P134-14/probe-u4.txt`，
    #      声称逐字节一致），故保留硬编码值；**现算版**见 `probe_u4_fixed()` / `--probe-u4-fixed`
    #      （用 `_u4_census_targets()`），并由自测 `-REC-8` 钉住「普查→7 条/6 张卡」的**耦合**。
    #   ★ 若要彻底去硬编码，须新开 revision 并重生成归档输出 —— 见 `revolve/P135-12-*.md`。
    TARGETS = {35, 36, 38, 39, 40, 129}      # `P133-10` 普查判为 `U4` 的 6 张卡（7 条语句）
    total_cl = y_cl = a_cl = 0
    form = {"NEG": 0, "POS": 0, "BOTH": 0, "NONE": 0}
    with_sec = []      # ★ 容器**可定位**（≥1 段）—— 与「段内有没有条款行」是**两个**读数
    with_cl = []       # 段内**有条款行**
    no_sec = []
    with_alt = []      # ★ 广义容器（边界 | 红线 | 证明义务 | 不做什么 | 证据边界）
    titles = set()
    seven = {}
    for n in nums:
        ctx = Ctx(n)
        if not ctx.card:
            continue
        # ★★ `P134-14` 修：原 `glob("DIRECTION_rev{n}_v*.md")` **漏掉无 `_v` 的基卡**
        #   （`DIRECTION_rev23.md` / `DIRECTION_rev15.md`）⇒ 会把「只在基卡里写了边界」的卡
        #   误报成「容器缺失」。口径改为：`rev{n}` 后必须紧跟 `_` 或 `.`（防 `rev3` 撞 `rev30`）。
        cands = sorted(
            (p for p in ctx.cdir.glob(f"DIRECTION_rev{n}*.md")
             if "archived" not in p.name
             and re.match(rf"^DIRECTION_rev{n}([_]|\.)", p.name)),
            key=lambda p: ((int(m.group(1)) if (m := re.search(r"_v(\d+)", p.name)) else -1),
                           p.name),
        )
        seen = set()
        cl_all = []
        n_sec = 0
        n_alt = 0
        for f in cands:                     # ★ 跨**副本**并集：小修订常不重复基卡的 §7
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            n_alt += bool(_u4_sections(t, _U4_SEC_ALT))
            for ti, lines in _u4_sections(t):
                titles.add(ti)
                n_sec += 1
                for c in _u4_clauses(lines):
                    if c in seen:           # ★ 按内容去重（同一段在多副本里重复）
                        continue
                    seen.add(c)
                    cl_all.append(c)
        if n_alt:
            with_alt.append(n)
        if n_sec:
            with_sec.append(n)
            if cl_all:
                with_cl.append(n)
        else:
            no_sec.append(n)
        if n in TARGETS:
            seven[n] = cl_all
        for c in cl_all:
            total_cl += 1
            names, axis, _neg = _u4_parts(c)
            y_cl += names
            a_cl += axis
            form[_u4_form(c)] += 1

    print(f"   `R-A` 容器**可定位**（任一副本有段）：**{len(with_sec)}** 张")
    print(f"     其中段内**有条款行**　　　　　　：**{len(with_cl)}** 张"
          f" · **纯散文**（无条款行）：**{len(with_sec) - len(with_cl)}** 张")
    print(f"   ★ 容器**缺失**（任何副本都没有含「边界」的 `##`–`####` 标题）：**{len(no_sec)}** 张"
          + (f"（{', '.join('DIR-%d' % x for x in no_sec)}）" if no_sec else ""))
    _noalt = [x for x in nums if x not in with_alt]
    print(f"   ★ 广义容器（边界｜红线｜证明义务｜不做什么｜证据边界）：**{len(with_alt)}** 张"
          + (f" · **任何**此类段都没有：**{len(_noalt)}** 张"
             f"（{', '.join('DIR-%d' % x for x in _noalt)}）" if _noalt else ""))
    print("   ★★ 三个读数**不得**混用：容器缺失 ≠ 没声明边界。实测：`DIR-46/47/48/49` 把边界写在")
    print("     「§8 红线」+「§9 证明义务」里；`DIR-23/87` 在**任何副本**里都只有文档标题/引文")
    print("     出现过「边界」二字，**没有**边界段 ⇒ 前四张是**命名**问题，后两张是**真缺**。")
    print(f"   ★★ 段标题**变体数**：**{len(titles)}** 种 ⇒ 定位器能定位「含边界」的段，"
          "但**名字不统一**")
    if total_cl:
        print(f"   条款合计（按内容去重）：**{total_cl}** 条 · "
              f"`R-B` 点名 `Y` **{y_cl}**（{y_cl / total_cl:.1%}）· "
              f"`R-C` 带轴值 **{a_cl}**（{a_cl / total_cl:.1%}）")
        print(f"   句型分布：禁令型 `NEG` **{form['NEG']}** · "
              f"正向型 `POS` **{form['POS']}** · 兼有 `BOTH` **{form['BOTH']}** · "
              f"两者皆无 `NONE` **{form['NONE']}**")
        print("   ★★ 正向型（「只测/只回答/本卡不…」）是「不得把 X 读成 Y」的**首选替代**：")
        print("     它**可判**（判有没有正向限定词）且**可执行**（写不出 X 的界就是没写边界）。")
    print("   ★ 口径提醒：分母是**边界段内的条款**，不是「`U4` 语句」。")
    print("     `U4` 语句只是其中一类（普查口径下 **7** 条 / **6** 张卡）。")

    print("\n【② 普查判为 `U4` 的 6 张卡：逐条读数】")
    for n in sorted(seven):
        cs = seven[n]
        print(f"\n   DIR-{n} · 边界段条款 {len(cs)} 条")
        for c in cs:
            names, axis, neg = _u4_parts(c)
            mark = ('Y' if names else '·') + ('A' if axis else '·') + ('N' if neg else '·')
            print(f"     [{mark}] 「{c[:88]}」")
    print("\n   ★ 标记 = 点名Y / 带轴值 / 带否定。★ **不判**该条是否真的守住了推论。")

    print("\n【③ 证据 locus（`evidence/table.md` 的「边界」栏）】")
    ev = EVIDENCE if EVIDENCE.exists() else None
    if ev is None:
        print("   ★ 证据表不可读 ⇒ 跳过（不记 PASS/FAIL）")
    else:
        cells = _u4_ev_cells(ev.read_text(encoding="utf-8", errors="replace"))
        st = {"empty": 0, "wu": 0, "noneg": 0, "noaxis": 0}
        for _n, b in cells:
            fl = _u4_ev_flags(b)
            st["empty"] += (not b)
            st["wu"] += fl["wu"]
            st["noneg"] += (bool(b) and not fl["neg"])
            st["noaxis"] += (bool(b) and not fl["axis"])
        print(f"   边界栏 **{len(cells)}** 个 · 空 **{st['empty']}** · "
              f"纯「无」**{st['wu']}** · 无否定命题 **{st['noneg']}** · "
              f"无轴值 **{st['noaxis']}**")
        print("   ★ 体例规则 3 已把这里的 `U4` 改写成**正向可判**：「『不能外推为』必须显式")
        print("     写出相邻但未验证的命题——这一栏不得写「无」」⇒ 空/**「无」** 是可判的。")
        print("   ★★ 但 `audit_consistency.py` 至今**零**处检查该栏 ⇒ 体例有法、无器。")

    print("\n【④ 本探针未触碰判定】")
    print(f"   `REGISTRY` 仍是 {len(REGISTRY)} 条：{sorted(REGISTRY)}")
    print(f"   清单 `①自动化` 集合仍是 {sorted(checklist_auto())}（两者相等 ⇒ 无新增硬门）")
    print("   ⇒ `PASS/FAIL/N/A` 计数与本探针**无关**；`--all` 的判决一字未动。")
    print("\n★ 只报告，不改变任何判定。")
    return 0


# ---------------------------------------------------------------------------
# P135-12（Cycle 275）探针：`--probe-u4` 的**人口缺陷修正版**
# ---------------------------------------------------------------------------
#   ★★★ 本函数与 `probe_u4()` **并列存在**，不替换它。原因：`probe_u4()` 的 stdout 已作为
#     `revolve/P134-14/probe-u4.txt` 留档，且有决定声称输出与归档件「逐字节一致」——
#     改它就等于**静默作废一条已归档证据**。新读数写新文件，两版并列。
#
#   ★★★ 修两层（`P135-11` §1/§1-1 定位）：
#     (a) `if not ctx.card: continue` 静默丢掉 `[19,20]` ⇒ 分母 105 / 分子 103；
#     (b) `DIRECTION_rev{n}` 把**目录号**当**版本号** —— `DIR-19` 的卡叫 `DIRECTION_rev15.md`
#         （版本 15）、`DIR-20` 叫 `rev11..16`，`rev{n}` 的 glob **匹配不到**。
#   ★★★ **两层必须一起修**：只删 `continue` 会得到 `97 + 8 = 105` 的「**假自洽**」
#     （`19,20` 被误报为「缺失」，而 `DIR-20` 六个副本全有边界段）—— 比原缺陷更难发现。
#
#   ★★ 比修数值更根本的修法：**同时打印分子与分母**（`扫描 N / 分母 M`）
#     ⇒ 任何「人口不匹配」在输出里**肉眼可见**，不靠读者去读源码。

def probe_u4_fixed():
    """`P135-12`：`--probe-u4` 的**人口缺陷修正版**（只报告，不判定）。

    ★ 不进 `REGISTRY`、不改 `PASS/FAIL/N/A`、**不**替任何卡改一个字。
    ★★ 与 `probe_u4()` 的差别**只在「取副本」两步**：不跳 `Ctx.card` + 用
      `_u4_card_files`（任意名）；其余（`_u4_sections` strict · `_u4_clauses` ·
      `_u4_parts` · `_u4_form`）**逐字相同**，所以两版可比。
    """
    print("=" * 100)
    print("P135-12 探针 · `U4` 改写路径读数【**人口缺陷修正版**】（只报告，不判定）")
    print("=" * 100)
    print("★★★ 本输出与 `--probe-u4`（归档件 `revolve/P134-14/probe-u4.txt`）**并列**：")
    print("   旧版**未改**（保留原始证据链）；本版修两层人口缺陷，两版数字不得混用。")
    print("★ 口径与 `--probe-u4` **逐字相同**，只改「取副本」两步：")
    print("   ① 不再 `if not ctx.card: continue`（该行曾静默丢掉无 `_v` 卡的目录）；")
    print("   ② 副本改用 `_u4_card_files`（任意名）而非 `DIRECTION_rev{n}*`（目录号当版本号）。")

    nums, skip = canonical_nums()
    if skip:
        print(f"   ★ 跳过非规范目录 {len(skip)} 个：{', '.join(map(str, skip))}")

    # ★★★ 「人口不匹配」的可见化：分母与扫描数**分两个印**，并单列差集。
    denominator = len(nums)
    no_card = [n for n in nums if not Ctx(n).card]
    scanned = [n for n in nums if _u4_card_files(Ctx(n).cdir)]
    print("\n【⓿ 人口核对（★ 先看这一行）】")
    print(f"   分母（规范目录总数）　　：**{denominator}**")
    print(f"   实扫（有任意名卡可读）　：**{len(scanned)}**")
    print(f"   ★ 无 `_v` 卡的目录　　　：**{len(no_card)}** 个"
          + (f"（{', '.join('DIR-%d' % x for x in no_card)}）" if no_card else ""))
    print("   ★★★ 旧版 `--probe-u4` 打印的分母是 **%d**，但实际只扫 **%d** 张"
          "（它把无 `_v` 卡的目录 `continue` 掉了）⇒ 分母/分子**不同人口**。"
          % (denominator, denominator - len(no_card)))
    print("   ★★ 本版把两者**同时打印**：若上面两个数不等，说明仍有目录没读到卡，")
    print("      ——这类缺陷**不靠读源码就能发现**。")

    n_stmt, tgt_cards, census_p = _u4_census_targets()
    if n_stmt:
        print(f"\n★★ `U4` 语句数 / 卡集**从普查算出**（非硬编码）："
              f"**{n_stmt}** 条 / **{len(tgt_cards)}** 张卡："
              f"{', '.join('D%d' % x for x in tgt_cards)}")
        print(f"   来源：`{census_p.relative_to(ROOT)}` 的 `| **U4** |` 行")
        print("   ★ 旧版 `--probe-u4` 把「7 条 / 6 张卡」与 `TARGETS` 写成**硬编码字串**，")
        print("     不参与计算 ⇒ 普查若变、字串不跟着变（「读数与生成代码解耦」）。本版改为现算。")
    else:
        print(f"\n   ★ 普查表不可读或零 `U4` 行：`{census_p}` ⇒ `U4` 语句数**不报**（不记 0）")
    TARGETS = set(tgt_cards)

    total_cl = y_cl = a_cl = 0
    form = {"NEG": 0, "POS": 0, "BOTH": 0, "NONE": 0}
    with_sec = []
    with_cl = []
    no_sec = []
    with_alt = []
    titles = set()
    seven = {}
    for n in nums:
        ctx = Ctx(n)
        # ★★★ 修 (a)：不跳 `Ctx.card` —— 否则无 `_v` 卡的目录被静默排除。
        # ★★★ 修 (b)：`_u4_card_files` 取任意名副本 —— 否则 `DIR-19`（`rev15`）/`DIR-20`
        #   （`rev11..16`）匹配不到 `DIRECTION_rev{n}*`。
        cands = _u4_card_files(ctx.cdir)
        if not cands:
            no_sec.append(n)      # ★ 真·无卡：计入「容器缺失」
            continue
        seen = set()
        cl_all = []
        n_sec = 0
        n_alt = 0
        for f in cands:
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            n_alt += bool(_u4_sections(t, _U4_SEC_ALT))
            for ti, lines in _u4_sections(t):
                titles.add(ti)
                n_sec += 1
                for c in _u4_clauses(lines):
                    if c in seen:
                        continue
                    seen.add(c)
                    cl_all.append(c)
        if n_alt:
            with_alt.append(n)
        if n_sec:
            with_sec.append(n)
            if cl_all:
                with_cl.append(n)
        else:
            no_sec.append(n)
        if n in TARGETS:
            seven[n] = cl_all
        for c in cl_all:
            total_cl += 1
            names, axis, _neg = _u4_parts(c)
            y_cl += names
            a_cl += axis
            form[_u4_form(c)] += 1

    print(f"\n【① 卡 locus（`DIRECTION_*` 的边界段）】分母 {denominator} 个 · 有卡 {len(scanned)} 张")
    print(f"   `R-A` 容器**可定位**（任一副本有段）：**{len(with_sec)}** 张")
    print(f"     其中段内**有条款行**　　　　　　：**{len(with_cl)}** 张"
          f" · **纯散文**（无条款行）：**{len(with_sec) - len(with_cl)}** 张")
    print(f"   ★ 容器**缺失**（任何副本都没有含「边界」的 `##`–`####` 标题）：**{len(no_sec)}** 张"
          + (f"（{', '.join('DIR-%d' % x for x in no_sec)}）" if no_sec else ""))
    _noalt = [x for x in nums if x not in with_alt]
    print(f"   ★ 广义容器（边界｜红线｜证明义务｜不做什么｜证据边界）：**{len(with_alt)}** 张"
          + (f" · **任何**此类段都没有：**{len(_noalt)}** 张"
             f"（{', '.join('DIR-%d' % x for x in _noalt)}）" if _noalt else ""))
    print(f"   ★★ 段标题**变体数**：**{len(titles)}** 种")
    if total_cl:
        print(f"   条款合计（按内容去重）：**{total_cl}** 条 · "
              f"`R-B` 点名 `Y` **{y_cl}**（{y_cl / total_cl:.1%}）· "
              f"`R-C` 带轴值 **{a_cl}**（{a_cl / total_cl:.1%}）")
        print(f"   句型分布：禁令型 `NEG` **{form['NEG']}** · "
              f"正向型 `POS` **{form['POS']}** · 兼有 `BOTH` **{form['BOTH']}** · "
              f"两者皆无 `NONE` **{form['NONE']}**")
    print("   ★ 口径提醒：分母是**边界段内的条款**，不是「`U4` 语句」。")

    print("\n【② 并列对照：旧版（归档）→ 本版（修正）】")
    print("   ★★ 旧版值取自 `revolve/P134-14/probe-u4.txt`（`P135-11` §2 已机算复核）。")
    print("   | 读数 | 旧（`--probe-u4`） | 本版（修正） |")
    print("   |---|---:|---:|")
    print(f"   | 扫描张数 | 103 | **{len(scanned)}** |")
    print(f"   | `R-A` 容器可定位 | 97 | **{len(with_sec)}** |")
    print(f"   | ↳ 段内有条款行 | 96 | **{len(with_cl)}** |")
    print(f"   | ↳ 纯散文 | 1 | **{len(with_sec) - len(with_cl)}** |")
    print(f"   | 容器缺失 | 6 | **{len(no_sec)}** |")
    print(f"   | 广义容器 | 101 | **{len(with_alt)}** |")
    print(f"   | ↳ 任何此类段都没有 | 4 | **{len(_noalt)}** |")
    print(f"   | 段标题变体数 | 95 | **{len(titles)}** |")
    print(f"   | 条款合计 | 944 | **{total_cl}** |")
    if total_cl:
        print(f"   | `R-B` 点名Y | 447 = 47.4% | **{y_cl}** = {y_cl / total_cl:.1%} |")
        print(f"   | `R-C` 带轴值 | 159 = 16.8% | **{a_cl}** = {a_cl / total_cl:.1%} |")
    print(f"   | 句型 NEG | 527 | **{form['NEG']}** |")
    print(f"   | 句型 POS | 89 | **{form['POS']}** |")
    print(f"   | 句型 BOTH | 125 | **{form['BOTH']}** |")
    print(f"   | 句型 NONE | 203 | **{form['NONE']}** |")
    print("   ★★★ **率稳健、绝对数不稳健**（漏掉的是整张卡 ⇒ 分子分母同比缩小），")
    print("     与 `P135-11` §2-1 结论一致。★ 引用**绝对数**须用本版列。")

    print(f"\n【③ 普查判为 `U4` 的 {len(seven)} 张卡：逐条读数（本版口径）】")
    for n in sorted(seven):
        cs = seven[n]
        print(f"\n   DIR-{n} · 边界段条款 {len(cs)} 条")
        for c in cs:
            names, axis, neg = _u4_parts(c)
            mark = ('Y' if names else '·') + ('A' if axis else '·') + ('N' if neg else '·')
            print(f"     [{mark}] 「{c[:88]}」")
    print("\n   ★ 标记 = 点名Y / 带轴值 / 带否定。★ **不判**该条是否真的守住了推论。")
    if tgt_cards:
        print(f"   ★★ 卡集由普查现算：{', '.join('D%d' % x for x in tgt_cards)}")

    print("\n【④ 本探针未触碰判定】")
    print(f"   `REGISTRY` 仍是 {len(REGISTRY)} 条：{sorted(REGISTRY)}")
    print(f"   清单 `①自动化` 集合仍是 {sorted(checklist_auto())}（两者相等 ⇒ 无新增硬门）")
    print("   ⇒ `PASS/FAIL/N/A` 计数与本探针**无关**；`--all` 的判决一字未动。")
    print("\n★ 只报告，不改变任何判定。★ 旧版 `--probe-u4` 与本版**并列**，不替换。")
    return 0
# ---------------------------------------------------------------------------
#   动机：`R-C` 只判「条款里出现 `a=b`」（`_U4_AX`），**不判**那个值是不是装置真值。
#   `P134-14` 的卡片自己就写着「`R-C` **不判什么**：这些值是不是真实装置的值」。
#   本探针回答的是**可行性**：到底有多少轴值能被机械溯源？不能溯源的**为什么**？
#
#   ★★★ 三条**本探针实测出来的**既有事实（不是假设，下文的数字可复算）：
#     1. **世上没有「装置冻结表」这个东西。** 装置是一条 **import 链 + 模块级 `M.X = v` 覆写**：
#        `dir31/R1_grad.py` 是根（`D_H, D_K, D_V, R = 8, 4, 4, 2`、`T_STEPS = 8`）；
#        `dir33/R1_task33.py` 在**模块级**把 `M.D_K = 16`、`M.T_STEPS = 16` 覆写掉；
#        `dir34/35/36/37/41/42/53/59` 又 `import R1_task33 as R` ⇒ **继承** `16/16`。
#        ⇒ 要判「卡上的 `d_k=16` 对不对」，只能**静态求值这条链**；没有表可查。
#     2. **`readings.json` 不是装置表。** `dir*/out/*.json` 共 **499** 个，其中出现装置键
#        （`D_H|d_h|D_K|T_STEPS`）的只有 **26** 个（**5.2%**）—— 读数记录的是**测量**，
#        不是冻结常数。以读数作溯源源，覆盖面上限就是 5%。
#     3. **`_U4_AX` 命中的不都是冻结值，还包括公式。** 边界段里写
#        `$G=\alpha(Wk-v)k^\top+\lambda(W-W^0)$` 时，`c=`/`a=`/`y=`/`n=` 这些「轴值」
#        全是**方程的零件** ⇒ `a=b` 这个形态**语法歧义**，不能直接当「冻结值」用。
#
#   ★ 因此本探针**只核一类条款**：**装置轴声明型** —— pair 里出现 **≥3 个不同**的
#     装置轴名（`d_h`/`d_k`/`d_v`/`r`/`T`）。理由（可反驳，且下文列出反例）：
#     扫参只动 1–2 个轴、且同一轴会重复（`\gamma=0` / `\gamma=10`）；
#     **5 个轴里出现 ≥3 个**几乎只可能是「本卡只测玩具装置（`d_h=8,d_k=16,…`）」这类声明。
#     ★★ 这条不是「挑能过的算」：下文【②】把**未达标**的边界条款全部列出，
#        它们是落在本核对**之外**，而不是被判定成「卡写错了」。
#
#   ★ 不进 `REGISTRY`、不改 `PASS/FAIL/N/A`、**不**替任何卡改一个字。

# 装置轴 → 代码常量名（**只收「同一量的不同写法」**，不收语义相近的不同量；
#   `T` → `T_STEPS` 是因为 `dir31` 里时域常量就叫 `T_STEPS`，而卡上一律写 `T`）
_DEV_AXIS = {"d_h": "D_H", "dh": "D_H", "d_k": "D_K", "dk": "D_K",
             "d_v": "D_V", "dv": "D_V", "r": "R", "t": "T_STEPS"}

_AX_MATH = re.compile(r"\$([^$\n]{1,300})\$")
# 连续赋值 `a=b=c=4`（含 `{=}` 形式，先归一化成 `=`）与 10^k 上标
_AX_ASSIGN = re.compile(r"(?:^|[,\s（(])((?:[A-Za-z\\][A-Za-z0-9_\\^{}]*\s*=\s*)+)"
                        r"([-+]?\d[\d.]*(?:[eE][-−+]?\d+)?|10\^\{?-?\d+\}?)")

_AX_GREEK = {"η": "eta", "λ": "lam", "γ": "gamma", "α": "alpha", "θ": "theta",
             "μ": "mu", "ρ": "rho", "σ": "sigma"}


def _ax_norm(nm):
    """轴名归一化：去 LaTeX 修饰 → 希腊字母转写 → 小写。"""
    s = nm.strip().replace("\\", "").replace("$", "").replace("{", "").replace("}", "").replace(" ", "")
    return _AX_GREEK.get(s, s.lower())


def _ax_pairs(clause):
    """从条款里抽 `(名字, 值)` 对。★ 只做**字面**抽取，不判语义。"""
    flat = _AX_MATH.sub(
        lambda m: " " + " , ".join(
            m.group(1).replace("{=}", "=").replace("{＝}", "=").replace("＝", "=").split(",")) + " ",
        clause)
    out = []
    for m in _AX_ASSIGN.finditer(flat):
        for nm in (x.strip().replace(" ", "") for x in m.group(1).split("=") if x.strip()):
            if nm and not nm.isdigit():
                out.append((nm, m.group(2)))
    return out


# —— 装置表静态求值器：沿 `import R1_x as A` 链求值，模块级覆写按出现顺序生效 ——
_AX_LINE = re.compile(r"^\s*(M\.)?([A-Z][A-Z0-9_]*)\s*=\s*([-+]?\d[\d.]*(?:[eE][-+]?\d+)?)\s*(?:#.*)?$", re.M)
_AX_TUP = re.compile(r"^\s*((?:[A-Z][A-Z0-9_]*\s*,\s*)+[A-Z][A-Z0-9_]*)\s*=\s*"
                     r"((?:[-+]?\d[\d.]*(?:[eE][-+]?\d+)?\s*,\s*)+[-+]?\d[\d.]*(?:[eE][-+]?\d+)?)"
                     r"\s*(?:#.*)?$", re.M)
# ★★ 第三层：**别名赋值** `D_H, D_V, D_K = R.D_H, R.D_V, R.D_K`（`dir53` 就是这种）
#    —— RHS 不是字面量而是**属性引用**，必须把它指到的那个名字的值搬过来。
#    这是「装置表只能靠小型静态求值、不能用 grep」的第三个证据（前两个：元组赋值、import 链覆写）。
_AX_ALI = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*=\s*[A-Za-z_][A-Za-z0-9_]*\.([A-Z][A-Z0-9_]*)\s*(?:#.*)?$", re.M)
_AX_ALI_TUP = re.compile(r"^\s*((?:[A-Z][A-Z0-9_]*\s*,\s*)+[A-Z][A-Z0-9_]*)\s*=\s*"
                         r"((?:[A-Za-z_][A-Za-z0-9_]*\.[A-Z][A-Z0-9_]*\s*,\s*)+"
                         r"[A-Za-z_][A-Za-z0-9_]*\.[A-Z][A-Z0-9_]*)\s*(?:#.*)?$", re.M)
_AX_IMP = re.compile(r"^import\s+(R1_[A-Za-z0-9_]+)\s+as\s+\w+", re.M)
_AX_PATH = re.compile(r"sys\.path\.insert\(\s*0\s*,\s*[\"'][^\"']*/dir(\d+)[\"']")
_AX_MOD_CACHE = {}


def _ax_mod_dirs(mod):
    """`<mod>` 在哪些 `dir{n}/` 里存在（全局索引，带缓存）。★ 重名 ⇒ 调用方不求值。"""
    if mod not in _AX_MOD_CACHE:
        # ★ 变体目录（`dir26b`/`dir87c`）不是纯数字 ⇒ 跳过，不让它把整轮探针打崩
        _AX_MOD_CACHE[mod] = sorted(int(p.parent.name[3:])
                                    for p in ROOT.glob(f"dir*/{mod}.py")
                                    if p.parent.name[3:].isdigit())
    return _AX_MOD_CACHE[mod]


def _ax_dev_table(n, _seen=None, _depth=0):
    """静态求 `dir{n}/*.py` 的**有效装置常量**（含 import 链与 `M.X = v` 覆写）。

    ★ 近似（必须写明，否则会被当成「真跑过」）：只认**模块级**整行赋值与元组赋值；
      条件分支里的赋值（`if x: M.D_K = 8`）**不求值** ⇒ 命中即「与某条代码路径一致」，
      **不是**「与正式轮实际用的一致」。这个弱化对本探针的口径是够的（下面【③】说明），
      但**不得**据此说「卡上的值就是跑出来的值」。
    """
    if _seen is None:
        _seen = set()
    if n in _seen or _depth > 6:
        return {}
    _seen.add(n)
    d = ROOT / f"dir{n}"
    if not d.is_dir():
        return {}
    ns = {}
    mains = sorted(d.glob("R1_*.py"))
    for f in mains:
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # 先求值被 import 的父目录（模块级 import 先执行）
        # ★★ `sys.path` 解析**不可靠**：`dir53` 写的是 `for _d in (...)` + f-string 循环，
        #    正则抓不到。口径改为：**按模块名全局索引**（`dir*/<mod>.py` 唯一命中即可）。
        #    重名时**不求值**（宁缺勿错 —— 求错会变成对卡的假指控）。
        for mod in _AX_IMP.findall(t):
            hits = _ax_mod_dirs(mod)
            if len(hits) == 1:
                ns.update(_ax_dev_table(hits[0], _seen, _depth + 1))
        # 再按出现顺序应用本文件的赋值（`M.X =` 覆写在 `X =` 之后生效）
        ev = [(m.start(), m.group(2), m.group(3)) for m in _AX_LINE.finditer(t)]
        for m in _AX_TUP.finditer(t):
            names = [x.strip() for x in m.group(1).split(",")]
            vals = [x.strip() for x in m.group(2).split(",")]
            if len(names) == len(vals):
                ev.extend((m.start(), a, b) for a, b in zip(names, vals))
        for _p, nm, v in sorted(ev):
            ns[nm] = v
        # 别名赋值：RHS 是 `Alias.NAME` ⇒ 取 `NAME` 在（已合并的）命名空间里的值
        ali = [(m.start(), [m.group(1)], [m.group(2)]) for m in _AX_ALI.finditer(t)]
        for m in _AX_ALI_TUP.finditer(t):
            lhs = [x.strip() for x in m.group(1).split(",")]
            rhs = [x.strip().split(".")[-1] for x in m.group(2).split(",")]
            if len(lhs) == len(rhs):
                ali.append((m.start(), lhs, rhs))
        for _p, lhs, rhs in sorted(ali):
            for a, b in zip(lhs, rhs):
                if b in ns:
                    ns[a] = ns[b]
    return ns


def probe_u4_axis(mode='axis-fixed', show_pop=True):
    """`P134-14c` 探针：`R-C` 轴值的**可溯源率**与**不可溯源的原因**（只报告，不判定）。

    ★★★ `P135-13` 修：去掉 `if not ctx.card: continue` 与 `DIRECTION_rev{n}*` glob（两层同修），
      改用 `_u4_card_text(n, mode)`。★ **实测读数一字未变**（`dev=10` / `other=149` / 卡 `10`）
      —— 因为 `DIR-19` 有 **0 个**容器段、`DIR-20` 段内 44 条款**无一**含 `_U4_AX` 形态
      ⇒ 本探针对该人口缺陷**结构性免疫**。修的是**代码**，不是读数。
      旧口径仍可由 `--probe-u4-axis-legacy` 逐字节复现。
    """
    # ★ 先现算，后打印：口径块里要引用这些数 ⇒ **不得**先写死再让下面去凑
    nums, _skip = canonical_nums()
    _json_all = list(ROOT.glob("dir*/out/*.json"))
    _json_dev = [p for p in _json_all
                 if re.search(r'"(D_H|d_h|D_K|d_k|D_V|d_v|T_STEPS)"\s*:', p.read_text(
                     encoding="utf-8", errors="replace")[:40000])]
    print("=" * 100)
    print("P134-14c 探针 · `R-C` 的深一层：轴值能否溯源到「装置冻结表」（只报告，不判定）")
    print("=" * 100)
    print("口径（★ 照抄进决定/纪律时**照抄这五行**）：")
    print("  ① **世上没有「装置冻结表」**：装置 = `dir31/R1_grad.py` 根 + 沿 `import R1_* as M`")
    print("     链的**模块级 `M.X = v` 覆写**（`dir33` 就把 `D_K` 4→16、`T_STEPS` 8→16）")
    print(f"  ② **`readings.json` 不是装置表**：`dir*/out/*.json` 里带装置键的只有 "
          f"{len(_json_dev)}/{len(_json_all)}（{len(_json_dev) / max(len(_json_all), 1):.1%}）")
    print("     ⇒ 以读数作溯源源，覆盖面**上限**就是这个比例，不能当主源")
    print("  ③ **`a=b` 形态语法歧义**：它还命中**公式**（`\\alpha(Wk-v)` 之类）⇒ 不能直接当冻结值")
    print("  ④ 故本探针**只核「装置轴声明型」条款**（≥3 个**不同**装置轴名），其余**落在核对之外**")
    print("  ⑤ 下列读数是**可行性普查**，**不是** `PASS/FAIL`，也**不**进 `REGISTRY`")

    if show_pop:
        # ★★★ `P135-13`【⓿】：分母/实扫并排 + 明说「本探针对该缺陷免疫」
        _pd, _ps = len(nums), sum(1 for n2 in nums if _u4_card_text(n2, mode))
        _pn = [n2 for n2 in nums if not Ctx(n2).card]
        print(f"\n【⓿ 人口核对（★ 先看这一块）】")
        print(f"   分母（规范目录总数）　　：**{_pd}**")
        print(f"   实扫（按本口径有副本可读）：**{_ps}**")
        print(f"   ★ 无 `_v` 卡的目录　　　：**{len(_pn)}** 个 "
              f"({', '.join(f'DIR-{n2}' for n2 in _pn)})")
        print(f"   本口径 = `{mode}`："
              + {"axis-legacy": "**全副本**，但文件名须匹配 `DIRECTION_rev{n}*`（旧 glob）← ★ 旧版口径",
                 "axis-fixed":  "**全副本**（任意名）← ★ 只修**文件名规则**；revision 范围与旧版一致（不动）",
                 }.get(mode, "每卡一张；无现行卡者取任意名最新副本"))
        print("   ★★★ **本探针对该人口缺陷结构性免疫**（实测 `legacy`/`pop`/`all` 三口径读数一字未变）：")
        print("     · `DIR-19`：**0 个**容器段 ⇒ 段内条款为 0，救回也无从计入；")
        print("     · `DIR-20`：6 段 / 44 段内条款，但**无一**含 `_U4_AX` 形态（`a=b`）⇒ 不落入本探针分母。")
        print("     ⇒ 本探针修的是**代码**（两层缺陷真实存在），**不是**读数。★ 不得因此说「缺陷不存在」。")

    # ① 三个前提的存量（数字已在函数头现算）
    print(f"\n【① 溯源源的「存量」普查】")
    print(f"   读数文件 `dir*/out/*.json`：**{len(_json_all)}** 个，其中**真带装置键**"
          f"（键名而非值）：**{len(_json_dev)}**（{len(_json_dev) / max(len(_json_all), 1):.1%}）")
    # ★★ 这个比例**依赖你在哪一侧量**：本地镜像**不完整持有** `dir*/out/`
    #    （实测本地 499 个 / trainer 808 个）⇒ 读数必须**自带出处**，否则会被当成通用常数。
    print(f"   ★★ 本数字**自带出处**：`ROOT={ROOT}`（共 {len(_json_all)} 个读数文件）。")
    print("      本地镜像 **不完整持有** `dir*/out/`（实测 499 vs trainer 808）⇒ 同一句结论在两侧")
    print("      的百分比**不同**（3.0% vs 2.4%），但**都极低** ⇒ 结论不变、数字**不得**离源引用。")
    print("   ★ 所以「在 `readings.json` 里找同值」这条**天生覆盖不到绝大多数**卡 —— 不是实现问题。")
    print("   ★ 装置根 `dir31/R1_grad.py`：`D_H, D_K, D_V, R = 8, 4, 4, 2`、`T_STEPS = 8`")
    _ov = []
    for n2 in nums:
        for f in sorted((ROOT / f"dir{n2}").glob("R1_*.py")) if (ROOT / f"dir{n2}").is_dir() else []:
            try:
                t2 = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            _ov += [(n2, m.group(2), m.group(3))
                    for m in _AX_LINE.finditer(t2) if m.group(1)]
    print(f"   模块级 `M.X = v` 覆写共 **{len(_ov)}** 处："
          + ("、".join(f"`DIR-{a}` `{b}={c}`" for a, b, c in _ov[:8]) if _ov else "无"))
    print("   ⇒ **卡的轴值对不对，只能对着这条链求值**；这就是「装置冻结表」的**真实替代物**。")

    # ② 逐卡：分「装置轴声明型」与「其余带轴值条款」
    dev_rows, other_rows = [], []
    for n in nums:
        # ★★★ `P135-13`：两层同修 —— 不跳无现行卡者，且用 `_u4_card_files`（任意名）而非 `rev{n}` glob。
        seen, cls = set(), []
        for _f, t in _u4_card_text(n, mode):
            for _ti, lines in _u4_sections(t):
                for c in _u4_clauses(lines):
                    if c in seen:
                        continue
                    seen.add(c)
                    cls.append(c)
        if not cls:
            continue
        tab = _ax_dev_table(n)
        for c in cls:
            if not _U4_AX.search(c):
                continue
            ps = _ax_pairs(c)
            ax = [(nm, v) for nm, v in ps if _ax_norm(nm) in _DEV_AXIS]
            distinct = {_DEV_AXIS[_ax_norm(nm)] for nm, _v in ax}
            if len(distinct) >= 3:
                dev_rows.append((n, c, ax, tab))
            else:
                other_rows.append((n, c, ps, ax))

    print(f"\n【② 「装置轴声明型」条款（≥3 个不同装置轴）：{len({r[0] for r in dev_rows})} 张卡 · "
          f"{len(dev_rows)} 条】")
    ok = bad = nokey = 0
    for n, c, ax, tab in dev_rows:
        verdicts = []
        for nm, v in ax:
            cn = _DEV_AXIS[_ax_norm(nm)]
            if cn not in tab:
                verdicts.append((nm, v, "无该键"))
                nokey += 1
            elif v.rstrip(".") == tab[cn].rstrip("."):
                verdicts.append((nm, v, "✓"))
                ok += 1
            else:
                verdicts.append((nm, v, f"✗≠{tab[cn]}"))
                bad += 1
        flag = "★" if any(x[2] not in ("✓", "无该键") for x in verdicts) else " "
        print(f"   {flag} DIR-{n}: " + " · ".join(f"`{a}={b}`{s}" for a, b, s in verdicts))
    print(f"   ⇒ 轴值读数：**✓ 溯源命中 {ok}** · **✗ 与装置不符 {bad}** · **无该键 {nokey}**")
    print("   ★★ `无该键` **不是失败**：本卡的正式脚本没有**同名**常量（可能写的是字面量、")
    print("      或在父目录里换了名字）⇒ 属「这套核对覆盖不到」，须**逐卡**人工定性。")

    print(f"\n【③ 其余带轴值条款（**落在本核对之外**）：{len(other_rows)} 条】")
    _b = {"扫参型": 0, "单值条件型": 0, "方程/记号型": 0}
    for _n, _c, ps, ax in other_rows:
        names = [_ax_norm(x) for x, _v in ps]
        if len(set(names)) < len(names):
            _b["扫参型"] += 1                 # 同一轴出现多次 ⇒ 扫参（自变量），不是装置
        elif ax:
            _b["单值条件型"] += 1             # 只有 1–2 个装置轴 ⇒ 局部条件，不是规模声明
        else:
            _b["方程/记号型"] += 1            # 一个装置轴都没有 ⇒ 多半是公式零件
    for k, v in _b.items():
        print(f"   {k}：**{v}**")
    _blind = sum(1 for _n, _c, ps, _ax in other_rows if not ps)
    print(f"   ★ 其中**本探针连 pair 都抽不出**的：**{_blind}** 条（`_U4_AX` 只认「像赋值」，")
    print("     不认「像赋值但右侧不是数」或「跨行公式」）⇒ 这是**探针自己的盲区**，须与")
    print("     「条款没写轴值」严格区分：前者是**工具覆盖不到**，后者是**作者没写**。")
    print("   ★★ 这三类**不得**被塞进「装置轴核对」：")
    print("      · 扫参型（`\\gamma=0`/`\\gamma=10`）里那个值与装置**故意不同**（它是自变量）")
    print("      · 单值条件型（`T=1` 截断图）是**探针条件**，不是全卡规模")
    print("      · 方程/记号型是**公式零件**（`\\alpha(Wk-v)`），根本不指装置")
    print("      ⇒ 把它们也算进分母，只会把「读数」变成「假警报」。反例见 `DIR-30`/`DIR-31`/`DIR-69`。")

    print("\n【④ 结论（可行性，不是判决）】")
    print(f"   可机械核的**只有**装置轴声明型 **{len(dev_rows)}** 条 / 边界条款总 **"
          f"{len(dev_rows) + len(other_rows)}** 条带轴值条款")
    print("   ★ 这个比例**低**，但它是**真实上界**，不是实现不努力：")
    print("     ① 装置表本身要**求值 import 链**才算得出来（`dir33` 的覆写会传给 `dir34…`）")
    print("     ② `readings.json` 只覆盖 5.2% 的卡，天生当不了主源")
    print("     ③ 剩下 3 类条款的轴值与装置**本来就该不同**（扫参）或**无关**（公式）")
    print("   ⇒ **不得**由此把 `K27`/`R-C` 升成 `①自动化`：它仍只是**形态齐备性**读数。")
    print("\n   ★ 本探针未触碰判定：")
    print(f"     `REGISTRY` 仍 {len(REGISTRY)} 条 {sorted(REGISTRY)}；"
          f"清单 `①自动化` 仍 {sorted(checklist_auto())}")
    print("\n★ 只报告，不改变任何判定。")
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--priority", action="store_true",
                    help="只跑全局纪律 K28/K29（队列优先序 + 可做优先序）⇒ rc 可作硬门（--all 的 rc 不可）")
    ap.add_argument("--probe-k15-scope", action="store_true")
    ap.add_argument("--probe-guard-coverage", action="store_true")
    ap.add_argument("--probe-semantic-discipline", action="store_true")
    ap.add_argument("--probe-k26", action="store_true",
                    help="K26 读数（★ 修正口径 `pop`：纳入无 `_v` 卡的目录）")
    ap.add_argument("--probe-k26-legacy", action="store_true",
                    help="K26 读数 · 旧口径（跳无 `_v` 卡目录）⇒ 逐字节复现归档件")
    ap.add_argument("--probe-u4", action="store_true")
    ap.add_argument("--probe-u4-fixed", action="store_true")
    ap.add_argument("--probe-u4-axis", action="store_true")
    ap.add_argument("--probe-u4-axis-legacy", action="store_true")
    ap.add_argument("--probe-misread", action="store_true")
    ap.add_argument("--probe-u4-full", action="store_true")
    ap.add_argument("--probe-u4-full-legacy", action="store_true")
    ap.add_argument("--probe-ra-gap", action="store_true")
    ap.add_argument("--probe-u4-recount", action="store_true")
    ap.add_argument("--probe-u4-recount-legacy", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    # ★★★ `P136-3`：`K28` 的**硬门**。
    #   ★★ 为何需要独立开关：`--all` 的返回值早已恒为 `1`（per-card `FAIL` 基线 **270** 张卡
    #     一直 >0）⇒ `total[FAIL] += gstat[FAIL]` 对 rc **无可观测影响**。把 K28 的
    #     「入了 rc」写在文档里而不给可达的 rc，就是「看起来对的动作」。
    #     本开关让违规**真正**可用 `rc` 判：0 = 通过，1 = 有全局 FAIL。
    if a.priority:
        glines, gstat = _global_run()
        for k, r in glines:
            extra = f"  ⟵ {r.reason}" if r.reason else ""
            print(f"{r.status:<4} K{k:<2} {r.detail}{extra}")
        print(f"全局合计：PASS {gstat[PASS]} · FAIL {gstat[FAIL]} · N/A {gstat[NA]}")
        return 1 if gstat[FAIL] else 0

    if a.probe_k15_scope:
        return probe_k15_scope()

    if a.probe_guard_coverage:
        return probe_guard_coverage()

    if a.probe_semantic_discipline:
        return probe_semantic_discipline()

    if a.probe_k26:
        return probe_k26()                      # ★ 修正口径（pop）
    if a.probe_k26_legacy:
        return probe_k26('legacy', show_pop=False)   # 旧口径，逐字节复现

    if a.probe_u4:
        return probe_u4()

    if a.probe_u4_fixed:
        return probe_u4_fixed()

    if a.probe_u4_axis_legacy:
        return probe_u4_axis(mode='axis-legacy', show_pop=False)

    if a.probe_u4_axis:
        return probe_u4_axis(mode='axis-fixed')

    if a.probe_misread:
        return probe_misread_prohibition()

    if a.probe_u4_full_legacy:
        return probe_u4_full(mode='legacy', show_pop=False)

    if a.probe_u4_full:
        return probe_u4_full()

    if a.probe_ra_gap:
        return probe_ra_gap()

    if a.probe_u4_recount_legacy:
        return probe_u4_recount_legacy()

    if a.probe_u4_recount:
        return probe_u4_recount()

    # ★ 覆盖率守卫：清单声明的 ①自动化 集合必须与本脚本实现的一致（DEF-128-03）
    # ★★ `P136-3`：实现集 = 按卡判定的 `REGISTRY` **∪** 全局判定的 `GLOBAL`。
    #   只查 `REGISTRY` 时，`K28` 这种**全局**条会被误判成「未实现」`rc=2`。
    auto = checklist_auto()
    if auto:
        impl = set(REGISTRY) | set(GLOBAL)
        miss = sorted(set(auto) - impl)
        extra = sorted(impl - set(auto))
        if miss or extra:
            print(f"★ 覆盖率不符：清单 ①自动化 = {sorted(auto)}")
            print(f"   未实现 = {miss}；多实现 = {extra}")
            return 2

    if a.all:
        nums, skip = canonical_nums()
        if skip:
            print(f"★ 跳过 {len(skip)} 个非规范目录（无同号 `dir{{n}}/`，本脚本不覆盖）："
                  f"{', '.join(skip)}")
    elif a.dirs:
        nums = a.dirs
    else:
        ap.error("需要 --dirs / --all / --selftest / --probe-k15-scope / --probe-guard-coverage"
                 " / --probe-semantic-discipline / --probe-k26 / --probe-k26-legacy / --probe-u4 / --probe-u4-axis"
                 " / --probe-misread / --probe-u4-full / --probe-ra-gap"
                 " / --probe-u4-recount / --probe-u4-recount-legacy"
                 " (each with -legacy for --probe-u4-full / --probe-u4-axis)")

    ks = sorted(REGISTRY)
    total = {PASS: 0, FAIL: 0, NA: 0}
    interps = {}          # ★ `P135-89`：k → 该 k 实际挂在结果上的 `interp`（首次见到即记）
    print("=" * 100)
    print(f"方向卡纪律核对（CARD-CHECKLIST 的 {len(ks)} 条 ①自动化）ROOT={ROOT}")
    print("=" * 100)
    for n in nums:
        ctx = Ctx(n)
        print(f"\n■ DIR-{n}  card={ctx.card.name if ctx.card else '(缺卡)'}"
              f"  py={len(ctx.py)}")
        if not ctx.card:
            continue
        for k in ks:
            r = REGISTRY[k](ctx)
            total[r.status] += 1
            interps.setdefault(k, r.interp)   # 同一 k 的 interp 恒定 ⇒ setdefault 即可
            extra = f"  ⟵ {r.reason}" if r.reason else ""
            print(f"   {r.status:<4} K{k:<2} {r.detail[:96]}{extra}")
    print("\n" + "=" * 100)
    print(f"合计：PASS {total[PASS]} · FAIL {total[FAIL]} · N/A {total[NA]}"
          f"（{len(nums)} 卡 × {len(ks)} 条）")
    # ★★★ `P135-89`：`interp` 此前**满载却无出口** —— 36/36 处 `R(...)` 都携带它、
    #   `R.__init__` 都真存成 `self.interp`，但全文**零个**读取点（`self.interp` 只在
    #   赋值处出现）⇒ 它对可见输出**零影响**。此处给它**唯一**的出口。
    #   ★ 只加在**合计行之后** ⇒ 合计行的位置与三计数一字不动；`-REC-31` 走
    #   `_all_wiring()` 重新实现计数、**不解析**本段文本（`P135-90` 已实测无任何解析器）。
    #   ★ 本段**零个** `ast.Compare` ⇒ `empty_match_census` 的站点数不变（仍 230）。
    if interps:
        print("\n" + "-" * 100)
        print("判读（interp）：本脚本对每条纪律**实际采用**的判定范围 —— ★ = 已窄化，须人复核")
        print("-" * 100)
        for k in ks:
            v = interps.get(k, "")
            if not v:
                continue
            print(f" {'★' if v.startswith('[窄化]') else ' '} K{k:<2} {v}")
        _nz = sum(1 for v in interps.values() if v.startswith("[窄化]"))
        print("-" * 100)
        print(f"  携带判读 {len(interps)}/{len(ks)} 条（其中 [窄化] {_nz} 条，须由人复核）；"
              f"其余 {len(ks) - len(interps)} 条按原文机械执行、未声明窄化")

    # ★★★ `P136-3`：**全局**纪律（不按卡判定）。只判一次，**不并入**上方 `卡 × 条` 的合计
    #   —— 那条合计的语义就是「{len(nums)} 卡 × {len(ks)} 条」，把全局项塞进去会让它说谎。
    # ★ `FAIL` 必须进 rc（`total[FAIL] += gstat[FAIL]`）⇒ 违规即 `rc=1`，否则本条只是一行装饰。
    gstat = {PASS: 0, FAIL: 0, NA: 0}
    if GLOBAL:
        glines, gstat = _global_run()
        print("\n" + "=" * 100)
        print(f"全局纪律（不按卡判定 · {len(GLOBAL)} 条）：队列优先序")
        print("=" * 100)
        for k, r in glines:
            extra = f"  ⟵ {r.reason}" if r.reason else ""
            print(f"   {r.status:<4} K{k:<2} {r.detail[:96]}{extra}")
        print("-" * 100)
        print(f"   全局合计：PASS {gstat[PASS]} · FAIL {gstat[FAIL]} · N/A {gstat[NA]}"
              f"（不并入上方 {len(nums)} 卡 × {len(ks)} 条的合计）")
    # ★★ 仍并入 `total[FAIL]`（语义上对），但 **它不是门**：per-card 基线 `FAIL=270` 早已
    #   把 `--all` 的 rc 钉在 `1`。真正的门是 `--priority`（见 `main()` 顶部）。
    total[FAIL] += gstat[FAIL]
    return 0 if total[FAIL] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())