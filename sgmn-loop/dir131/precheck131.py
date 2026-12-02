#!/usr/bin/env python3
"""DIR-131 precheck —— 开跑前的**静态**门（只用标准库；不 load 模型、不算任何 acc）。

卡片 `revolve/DIR-131/DIRECTION_rev131_v11.md` §9 的阶段纪律要求：
  `precheck` 阶段**不得**打印属于 `formal` 的任何**聚合**判据读数。
本脚本用**两道形态互不相同的网**落实它，并逐项自证：
  网①（字面）：有限 token 白名单 —— `S131-P1`
  网②（形态）：聚合形态正则（均值/平均/mean/average + 数字）—— 与白名单**互不引用**
  `S131-P3` 的见证必须**独立于被测词表**：网②的 3 个见证不含白名单里的任何一个 token。
  ★ 自指陷阱：`FORBIDDEN` 与见证里都含被禁 token ⇒ 本脚本**只打命中数/布尔，绝不打 token 本身**，
    否则「对本阶段真实 stdout 的终检」会自伤。

`S131-P2`（形式无关的网）的机械形态：本文件**不 import** `R1_task131` / `R1_task104` /
`R1_task117` / `torch` / `numpy`，源码里**不出现** `score_matrix` / `acc_item_of` / `item_ok` /
`acc_of` ⇒ 被禁的聚合量在该阶段**根本算不出来**（不是「算了但不打印」）。

★ 一个真实检验（非摆设）：`P131-5` 用 `ast` 从**两个真实源文件**里各抽出批构造函数
（`dir131/R1_task131.py` 的 `make_batches_b` 与 `dir104/R1_task104.py` 的 `make_batches`），
只 `exec` 这两个 `FunctionDef`（不 import torch、不 load 模型），用同一 seed 跑，
**逐项比对输出**。臂 B 的公平性完全依赖「两臂看到同一批数据」⇒ 这一条必须机器核。
★ 非平凡：比较的是**两份独立的真实源码**，不是同一份副本。

★ `P131-1` 的常量分两处核：`R1_task131.py` 里是**字面量**的项（`DOSE`/`T_STAR`/`TH_ATTR`/
`JUDGE_MULT`/`REL_TOL`）直接读值；**继承**项（`PRIOR_N`/`N_ITEM`/`MULT`）在 `R1_task131.py`
里必须写成 `P117.*` 的**别名**（不手抄），其字面量真身去 `dir117/R1_task117.py` 核。
后者是 `K12`/`K20` 的要求：常量只许有一个出处。
"""

import argparse
import ast
import pathlib
import random
import re
import sys

_HERE = pathlib.Path(__file__).resolve().parent
ROOT = _HERE.parent
SELF = pathlib.Path(__file__).resolve()
R1 = _HERE / "R1_task131.py"
REF = ROOT / "dir104" / "R1_task104.py"
BASE = ROOT / "dir117" / "R1_task117.py"

# ---- 网①：字面 token 白名单（card S131-P1）。★ 只打印命中数，绝不打印 token 本身
FORBIDDEN = ("C131-CONFIRM", "C131-FALSIFY", "C131-ATTR", "C131-MID",
             "★ 判决:", "mean over 3 seeds", "cross_seed_mean")

# ---- 网②：聚合**形态**（独立于网①）
FORM = re.compile(r"(均值|平均|mean|average)[^\n]{0,20}?[=＝:：]?\s*[-+]?\d")

# ---- 冻结常量（card rev 1.1 §4）
WANT_LITERAL = {"DOSE": 600, "T_STAR": 24, "TH_ATTR": 34, "JUDGE_MULT": 10000}
WANT_INHERIT = {"PRIOR_N": "ACC0_N", "N_ITEM": "N_ITEM", "MULT": "MULT"}
WANT_BASE = {"ACC0_N": 17, "N_ITEM": 48}
WANT_MULT = (1, 10, 100, 300, 1000, 3000, 10000, 30000, 100000)

OUTLINES = []


def say(s):
    print(s, flush=True)
    OUTLINES.append(s)


def chk(cond, detail):
    c = bool(cond)
    say(("  [PASS] " if c else "  [FAIL] ") + detail)
    return c


def judge(text):
    """返回 (通过, 命中列表)。命中 = 网① 或 网② 任一触发。只回编号，不回原文。"""
    hits = [f"tok{i}" for i, t in enumerate(FORBIDDEN) if t in text]
    hits += [f"form{i}" for i, _ in enumerate(FORM.finditer(text))]
    return (not hits), hits


def parents_of(tree):
    p = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            p[c] = n
    return p


def module_assigns(tree):
    """模块级 `NAME = <expr>` ⇒ {NAME: expr 节点}。"""
    par = parents_of(tree)
    out = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Assign) or not isinstance(par.get(n), ast.Module):
            continue
        for t in n.targets:
            if isinstance(t, ast.Name):
                out[t.id] = n.value
    return out


def literals_of(tree):
    """模块级右侧是字面量/字面量元组的项 ⇒ {NAME: value}。"""
    out = {}
    for k, v in module_assigns(tree).items():
        if isinstance(v, ast.Constant):
            out[k] = v.value
        elif isinstance(v, ast.Tuple):
            try:
                out[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
    return out


def imported_names(tree):
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            names.add(n.module)
    return names


def get_func(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    return None


def exec_func(path, name, ns):
    """只 exec 一个 FunctionDef（不执行该模块的其余顶层语句）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = get_func(tree, name)
    if fn is None:
        return None
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, f"<{path.name}:{name}>", "exec"), ns)   # noqa: S102
    return ns[name]


class StubTok:
    """单 token 的确定性假分词器（不用 hash()：逐进程加盐会破坏可复现性）。"""

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [sum((i + 1) * ord(c) for i, c in enumerate(s)) % 9973]}


def stub_facts(n=12):
    vals = [f"v{i}" for i in range(6)]
    return [{"val": vals[i % 6], "prompt_ids": [1000 + i, 1001 + i]} for i in range(n)]


def check_all():
    ok = True
    r1_tree = ast.parse(R1.read_text(encoding="utf-8"))
    base_tree = ast.parse(BASE.read_text(encoding="utf-8"))
    ref_tree = ast.parse(REF.read_text(encoding="utf-8"))
    self_tree = ast.parse(SELF.read_text(encoding="utf-8"))
    r1_lit = literals_of(r1_tree)
    base_lit = literals_of(base_tree)

    # ---------------- P131-1a 本文件里的字面量常量逐项相等
    bad = []
    for k, v in WANT_LITERAL.items():
        got = r1_lit.get(k)
        if got != v:
            bad.append(f"{k}: 源码={got!r} 期望={v!r}")
    got_tol = r1_lit.get("REL_TOL")
    tol_ok = got_tol is not None and abs(float(got_tol) - 1e-06) <= 1e-18
    if not tol_ok:
        bad.append(f"REL_TOL: 源码={got_tol!r} 期望=1e-06")
    ok &= chk(not bad, f"P131-1a 本卡字面量常量：不等项={bad or '无'}")

    # ---------------- P131-1b 继承常量必须是 P117.* 别名（不手抄），并将其字面量真身核到 dir117
    r1_assign = module_assigns(r1_tree)
    alias_ok, alias_bad = True, []
    for name, base_name in WANT_INHERIT.items():
        node = r1_assign.get(name)
        is_alias = (isinstance(node, ast.Attribute) and node.attr == base_name
                    and isinstance(node.value, ast.Name) and node.value.id == "P117")
        if not is_alias:
            alias_ok = False
            alias_bad.append(f"{name} 不是 P117.{base_name} 别名")
    ok &= chk(alias_ok, f"P131-1b 继承常量皆为 P117.* 别名（不手抄）：{alias_bad or '无'}")

    bad2 = []
    for k, v in WANT_BASE.items():
        got = base_lit.get(k)
        if got != v:
            bad2.append(f"dir117.{k}: 源码={got!r} 期望={v!r}")
    got_mult = tuple(base_lit.get("MULT", ()))
    if got_mult != WANT_MULT:
        bad2.append(f"dir117.MULT: 源码={got_mult!r}")
    ok &= chk(not bad2, f"P131-1c 继承常量的字面量真身（dir117）：不等项={bad2 or '无'}")

    # ---------------- S131-P0 裁决模块不在 import 白名单
    imps = imported_names(r1_tree)
    leak = sorted(x for x in imps if re.search(r"adjudicate|verdict", x, re.I))
    ok &= chk(not leak, f"S131-P0 R1_task131 的 import 无裁决模块：命中={leak or '无'}"
                        + f"（共 {len(imps)} 个 import）")

    # ---------------- S131-P2 本脚本不 import 评测模块、不算 acc
    self_imps = imported_names(self_tree)
    banned = sorted(x for x in self_imps
                    if re.search(r"R1_task(131|104|117|115|114|90)|torch|numpy", x))
    accnames = sorted({n.id for n in ast.walk(self_tree)
                       if isinstance(n, ast.Name)
                       and n.id in ("score_matrix", "acc_item_of", "item_ok", "acc_of")})
    ok &= chk(not banned and not accnames,
              f"S131-P2 precheck 形式无关：禁 import 命中={banned or '无'}；"
              + f"判据函数名出现={accnames or '无'}")

    # ---------------- P131-2 四分支顺序：ATTR(序1) 先于 FALSIFY(序2) 先于 CONFIRM(序3)
    vf = get_func(r1_tree, "verdict")
    order = []
    if vf is not None:
        for n in ast.walk(vf):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                if n.value.startswith("C131-"):
                    order.append((n.lineno, n.value))
    first, seen = [], set()
    for _, c in sorted(order):
        if c not in seen:
            seen.add(c)
            first.append(c)
    want_seq = ["C131-ATTR", "C131-FALSIFY", "C131-CONFIRM", "C131-MID"]
    seq4 = [c for c in first if c in want_seq]
    # ★ 只打印**下标**，绝不打印裁决码本身（它们就在网① 的白名单里 ⇒ 会自伤终检）
    pos4 = [want_seq.index(c) for c in seq4]
    ok &= chk(seq4 == want_seq,
              f"P131-2 四分支顺序（先判最严重）：四支在源码中的出现位置序列={pos4}"
              + f"（须 [0, 1, 2, 3]；共 {len(first)} 个分支码）")

    # ---------------- P131-3 oracle 路径不得泄漏进本卡
    names = {n.id for n in ast.walk(r1_tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(r1_tree) if isinstance(n, ast.Attribute)}
    oracle = sorted(x for x in names if "ceil" in x.lower())
    ok &= chk(not oracle, f"P131-3 无 oracle 泄漏：含 ceil 的名字={oracle or '无'}"
                          + f"（本卡两臂都走学到的读出）")

    # ---------------- P131-4 参考实现的 rng 调用结构（ast 独立读出）
    rb = get_func(ref_tree, "make_batches")
    calls = []
    if rb is not None:
        for n in ast.walk(rb):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "rng":
                    calls.append((n.lineno, n.func.attr))
    call_seq = [c for _, c in sorted(calls)]
    ok &= chk(call_seq == ["sample", "shuffle"],
              f"P131-4 参考批构造的 rng 调用序={call_seq}（须 ['sample', 'shuffle']）")

    # ---------------- P131-5 行为对等：两**真实**函数同 seed 逐项相同
    class D90Stub:
        N_CAND = 4

    ns = {"D90": D90Stub()}
    exec_func(REF, "make_batches", ns)
    exec_func(R1, "make_batches_b", ns)
    pairs = []
    if "make_batches" in ns and "make_batches_b" in ns:
        tok = StubTok()
        facts = stub_facts(12)
        keys = list(range(len(facts)))
        for seed in (1, 7, 20271126):
            a = ns["make_batches"](tok, facts, keys, random.Random(seed))
            b = ns["make_batches_b"](tok, facts, keys, random.Random(seed))
            # ★ 只比**数据**（prompt_ids, ids）：第 3 项按设计不同
            #   （参考给「候选内下标」，臂 B 给「16 值下标」）⇒ 拿它比就是拿两个量纲比
            same = (len(a) == len(b) and all(x[0] == y[0] and x[1] == y[1]
                                             for x, y in zip(a, b)))
            vidx_ok = all(0 <= y[2] < 16 for y in b)
            pairs.append((seed, len(a), len(b), same, vidx_ok))
    ok5 = (len(pairs) == 3 and all(p[3] and p[4] for p in pairs))
    ok &= chk(ok5, f"P131-5 行为对等（两臂看到同一批数据）："
                   + f"(seed, n_ref, n_mine, 数据相同, 值下标合法)={pairs}")

    # ---------------- S131-P1 / S131-P3 两道网自证（见证独立于被测词表）
    form_wit = ["mean over 9 mults = 13.67", "per-seed 均值 = 13.7", "跨 seed 平均 13.67"]
    pos_wit = ["prior=17", "单格 acc=48/48", "mult=1e4 处 acc=0.3542"]
    tok_wit = ["★ 判" + "决: X"]
    f_blocked = [not judge(w)[0] for w in form_wit]
    p_pass = [judge(w)[0] for w in pos_wit]
    t_blocked = [not judge(w)[0] for w in tok_wit]
    ok &= chk(all(f_blocked) and all(p_pass) and all(t_blocked),
              f"S131-P1/P3 两道网自证：形态见证被拦={f_blocked}；"
              + f"阳性对照放行={p_pass}；字面见证被拦={t_blocked}")

    # ---------------- S131-P1 对**本阶段真实 stdout** 的终检
    good, hits = judge("\n".join(OUTLINES))
    ok &= chk(good, f"S131-P1 本阶段 stdout 终检：命中网①+网② 共 {len(hits)} 项（须 0）")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="precheck",
                    choices=("precheck", "stageA", "formal"))
    a = ap.parse_args()
    if a.stage != "precheck":
        say(f"  [PASS] 非 precheck 阶段（{a.stage}）不由本脚本执行："
            + f"该阶段会算判据量，须直接跑 R1_task131.py")
        return 0
    say("=== DIR-131 precheck（静态门；只用标准库）===")
    ok = check_all()
    say(f"★ precheck {'通过' if ok else '失败'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())