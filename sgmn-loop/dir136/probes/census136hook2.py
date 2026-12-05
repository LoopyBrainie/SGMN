#!/usr/bin/env python3
"""`P136-0M-hook2` 审计 · 逐轮 census（静态 AST 扫描）。

判据见 `revolve/P136-0M-hook2-AUDIT.md` §2（C1–C5，`Cycle 377` 冻结）。
★ 本脚本**不导入 torch**、不加载模型 ⇒ 纯文本/AST 分析，本地可跑。

用法：
    python3 census136hook2.py [--root .] [--json out.json]
    python3 census136hook2.py --selftest          # ★ 反空真自检（含正例与负例）

分类口径（**语法角色**先行，见 `DEF-136M3d-001` 教训）：
  · **工厂函数** = 它**产出**一个栈：函数体**直接**含 `SGMNStack(`，或它的
    `return` 值里含一次对已知工厂的调用（迭代到不动点）。
    ⇒ 「仅仅调用工厂」的函数**不是**工厂（否则 `main` 会被误判为工厂，
    导致它内部所有调用都被当成工厂内部而被跳过 —— 本脚本第一版正是这么错的）。
  · **构造点（C1）** = 位于**非工厂**函数体（或模块顶层）内的工厂调用。
    工厂自身函数体里的构造**不计**，因为对象由**调用点**产生，计了就是重复计数。
  · **配对摘钩（C2）** = `X.remove()`，且 `X` 是本文件内被 C1 构造点绑定的 `Name`。
"""
import argparse
import ast
import json
import pathlib
import re
import sys
import tempfile

# ---------------------------------------------------------------- C1 排除域
EXCLUDE_PREFIX = ("torch", "np", "numpy", "F", "torch.nn.functional",
                  "torch.nn", "nn", "jnp", "scipy")
# ★ 只比对**相对 root 的**路径分量，且**不得**包含 root 自身的祖先名
#   （第一版含 `.sandbox`，而 root 就在 `.sandbox/...` 下 ⇒ 全仓被跳过 ⇒ 0 结果，
#    读数会是「全仓无残留」这种最像「干净」的假阴性。自检抓不出，靠计数自明。）
SKIP_DIR_PARTS = {".git", ".ops", "__pycache__", "site-packages", "node_modules",
                  ".venv", "venv"}
INFER_NAME = re.compile(r"^(st|stB|stA|stN|stack|stack_[A-Za-z0-9_]*|s[A-Za-z]?)$")
# ★ REV 1.1 的 C1′(b)：**栈族名形状**。只有栈语义命名才进入候选；
#   `mk`/`build`/`rollout`/`main`/`content` 这类通用名一律排除
#   （它们不产生 SGMNStack 对象，不可能注册注入钩子）。
STACK_NAME = re.compile(r"^(SGMNStack|.*make_stack[A-Za-z0-9_]*|.*build_stack[A-Za-z0-9_]*)$")


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def leaf_of(call):
    nm = dotted(call.func)
    return (nm, nm.split(".")[-1]) if nm else (None, None)


def defs_of(tree):
    return {nd.name: nd for nd in ast.walk(tree)
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _has_direct_sgmnstack(fn):
    for nd in ast.walk(fn):
        if isinstance(nd, ast.Call):
            nm = dotted(nd.func)
            if nm and nm.split(".")[-1] == "SGMNStack" and not nm.startswith(EXCLUDE_PREFIX):
                return True
    return False


def _returned_callee_leaves(fn):
    """`return` 值里出现的被调名叶子集合（只看 return，不看普通语句）。"""
    out = set()
    for nd in ast.walk(fn):
        if isinstance(nd, ast.Return) and nd.value is not None:
            for sub in ast.walk(nd.value):
                if isinstance(sub, ast.Call):
                    nm = dotted(sub.func)
                    if nm:
                        out.add(nm.split(".")[-1])
    return out


def factory_names(trees):
    """全仓工厂名（不动点迭代）。返回 (factories, direct, ambiguous)。"""
    per_file = [(defs_of(tr), tr) for _p, tr in trees]
    direct = set()
    for defs, _tr in per_file:
        for nm, fn in defs.items():
            if _has_direct_sgmnstack(fn):
                direct.add(nm)
    fac = set(direct)
    changed = True
    while changed:
        changed = False
        for defs, _tr in per_file:
            for nm, fn in defs.items():
                if nm in fac:
                    continue
                if _returned_callee_leaves(fn) & fac:
                    fac.add(nm)
                    changed = True
    # 同名既有工厂定义又有非工厂定义
    ambiguous = set()
    for defs, _tr in per_file:
        for nm, fn in defs.items():
            if nm in fac and not _has_direct_sgmnstack(fn) \
                    and not (_returned_callee_leaves(fn) & fac):
                ambiguous.add(nm)
    return fac, direct, ambiguous


def scan_file(path, root, factories, ambiguous):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return None

    defs = defs_of(tree)
    # 本文件内的非工厂覆盖：本文件 `def X` 且 X 不是工厂 ⇒ 本文件调用 X 不算站点
    local_fac = {nm for nm, fn in defs.items()
                 if _has_direct_sgmnstack(fn) or (_returned_callee_leaves(fn) & factories)}
    # ★ 别名跟随：`X = D90.make_stack` / `_make_stack_stock = D90.make_stack`
    #   这类**非 def 的工厂别名**必须也算工厂名（第一版漏掉，probe136m 少计 2 点）。
    alias = {}
    for nd in ast.walk(tree):
        if (isinstance(nd, ast.Assign) and len(nd.targets) == 1
                and isinstance(nd.targets[0], ast.Name)):
            nm2 = dotted(nd.value)
            if nm2:
                lf2 = nm2.split(".")[-1]
                if STACK_NAME.match(lf2) and lf2 in (factories | {"SGMNStack"}):
                    alias[nd.targets[0].id] = lf2
    local_fac |= set(alias)
    local_nonfac = set(defs) - local_fac
    # ★ C1′(c)+(b)：全局只信「非歧义且形状合规」的工厂；本文件定义的工厂另计。
    glob_ok = {nm for nm in factories if STACK_NAME.match(nm) and nm not in ambiguous}
    usable = (glob_ok | local_fac) - local_nonfac

    # 每个 Call 的所在函数
    owner = {}

    def walk(node, fname):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(ch, ch.name)
            else:
                if isinstance(ch, ast.Call):
                    owner[id(ch)] = fname
                walk(ch, fname)

    walk(tree, None)

    # `X = <call>` 单目标绑定
    bind = {}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Assign) and isinstance(nd.value, ast.Call):
            acc = []
            for tg in nd.targets:
                if isinstance(tg, ast.Name):
                    acc.append(tg.id)
                elif isinstance(tg, (ast.Tuple, ast.List)):
                    # ★ 元组/列表解包（`_, md, st, _, _ = make_stack(...)`）：
                    #   **哪个元素是栈不可静态判定** ⇒ 全部登记为候选。
                    #   第一版只取第一个非 `_` 名（拿到 `md` 而不是 `st`），
                    #   使 `R1R3_causality.py` 的 7 处配对全失效。
                    acc += [el.id for el in tg.elts
                            if isinstance(el, ast.Name) and el.id != "_"]
            if acc:
                bind[id(nd.value)] = acc

    constructs, removes, dels, unresolved = [], [], [], []
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Call):
            # ★ 先判摘钩：否则下面的「任意 Call」分支会把 `X.remove()` 一并吞掉，
            #   使 `removes` 恒为空（第一版正是此错，自检抓出）。
            if (isinstance(nd.func, ast.Attribute) and nd.func.attr == "remove"
                    and not nd.args):
                recv = dotted(nd.func.value)
                if recv:
                    removes.append({"line": nd.lineno, "recv": recv})
                continue
            nm, leaf = leaf_of(nd)
            if not nm or nm.startswith(EXCLUDE_PREFIX):
                continue
            if not (leaf and STACK_NAME.match(leaf)):
                continue                      # ★ C1′(b) 栈族名形状门
            is_a = leaf == "SGMNStack"
            is_b = leaf in usable and leaf not in ("SGMNStack",)
            if not (is_a or is_b):
                # ★ 盲区量化：名字**形状合规**（像栈工厂）却解析不到「含 SGMNStack 的定义体」
                #   —— 多因跨模块**别名**工厂（如 `_make_stack_stock = D90.make_stack`）。
                #   这些站点**不计**构造点，但必须计入「未审」，否则会低报残留（D3）。
                unresolved.append({"line": nd.lineno, "callee": nm})
                continue
            if owner.get(id(nd)) in local_fac:
                continue                       # ★ 工厂自身函数体：不是站点
            recvs = bind.get(id(nd)) or []
            constructs.append({"line": nd.lineno, "callee": nm,
                               "recv": recvs[0] if len(recvs) == 1 else
                                       (recvs[0] if recvs else None),
                               "recvs": recvs,
                               "tier": "A" if is_a else "B"})
        elif isinstance(nd, ast.Delete):
            for t in nd.targets:
                if isinstance(t, ast.Name):
                    dels.append({"line": nd.lineno, "name": t.id})

    recv_bound = set()
    for c in constructs:
        recv_bound |= set(c.get("recvs") or ([c["recv"]] if c["recv"] else []))
    # ★ 解包出的名字集合（让 `st.remove()` 能被认成配对）
    unpack_names = set()
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Assign) and isinstance(nd.value, ast.Call):
            # ★ `dotted()` 只解析 Name/Attribute；这里 `nd.value` 是 **Call**，
            #   必须传 `nd.value.func`（否则恒 None ⇒ 解包配对全部失效）。
            nm2 = dotted(nd.value.func)
            if not (nm2 and STACK_NAME.match(nm2.split(".")[-1])):
                continue
            for tg in nd.targets:
                if isinstance(tg, (ast.Tuple, ast.List)):
                    unpack_names |= {el.id for el in tg.elts
                                     if isinstance(el, ast.Name) and el.id != "_"}
    recv_bound |= unpack_names
    paired = [r for r in removes if r["recv"] in recv_bound]
    paired_names = {r["recv"] for r in paired}
    inferred = [r for r in removes if r["recv"] not in recv_bound
                and INFER_NAME.match(r["recv"].split(".")[-1] or "")]
    unbound = [r for r in removes if r["recv"] not in recv_bound
               and not INFER_NAME.match(r["recv"].split(".")[-1] or "")]

    resid = [c for c in constructs
             if not (set(c.get("recvs") or ([c["recv"]] if c["recv"] else []))
                     & paired_names)]
    del_names = {d["name"] for d in dels}
    del_only = [c for c in resid if c["recv"] in del_names]
    unjudged = [c for c in constructs if c["recv"] is None]

    delta = len(constructs) - len(paired)
    return {
        "path": str(path.relative_to(root)),
        "n_construct": len(constructs), "n_paired": len(paired), "delta": delta,
        "constructs": constructs, "residue": resid, "del_only": del_only,
        "inferred": inferred, "unbound_removes": unbound, "unjudged": unjudged,
        "unresolved": unresolved,
        # ★★ Δ<0 ⇒ 摘钩数 > 构造数 ⇒ 「一对一配对」模型在本文件**失效**
        #    （循环摘钩/别名/跨模块导入）。此时**不得**判 `none`（那是假阴性），
        #    必须标 `unjudged` —— 遵 D3「未审必须写未审」。
        "c4": ("unjudged" if delta < 0 else
               "double" if delta >= 2 else
               "single" if delta == 1 else "none"),
    }


# ------------------------------------------------------------------ 扫描入口
def run(root):
    root = pathlib.Path(root).resolve()
    trees, skipped, bad = [], 0, []
    for p in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIR_PARTS for part in p.relative_to(root).parts[:-1]):
            skipped += 1
            continue
        try:
            trees.append((p, ast.parse(p.read_text(encoding="utf-8"))))
        except (SyntaxError, UnicodeDecodeError, OSError):
            bad.append(str(p.relative_to(root)))
    factories, direct, ambiguous = factory_names(trees)
    # ★★ 自明性断言：仓库里明明有 `SGMNStack` 字样却一个工厂都没解析出来 ⇒ 谓词失效，
    #    必须显式报错，**不得**静默输出「全仓干净」。禁止字符串扫描自身源码（用测量值）。
    if not factories:
        hits = sum(1 for _p, src in ((p, p.read_text(encoding="utf-8", errors="ignore"))
                                     for p, _t in trees) if "SGMNStack" in src)
        if hits:
            raise SystemExit("  ★★ 谓词失效：%d 个文件含 `SGMNStack` 但解析出 0 个工厂"
                             " ⇒ 拒绝输出「全仓干净」。" % hits)
    files = [r for r in (scan_file(p, root, factories, ambiguous) for p, _ in trees)
             if r and r["n_construct"]]
    files.sort(key=lambda f: (-f["delta"], f["path"]))
    # ★ 不写绝对路径：产物必须在本地镜像与 trainer 上**逐字节相同**
    #   （写 `str(root)` 会让 md5 恒不同 ⇒ tree_gate 方向3 永久假分叉）。
    return {"root": ".", "n_files": len(files), "skipped": skipped,
            "bad_parse": bad, "factories": sorted(factories),
            "direct": sorted(direct), "ambiguous": sorted(ambiguous),
            "files": files}


# ------------------------------------------------------------------ 自检
FIX = {
 "a_single_del.py": '''
class SGMNStack:
    def __init__(self, m): pass
    def remove(self): pass

def make_stack(x):
    return SGMNStack(x)

def main():
    st = make_stack(1)
    stB = make_stack(2)
    del st
    stB.remove()
    torch.stack([1, 2])
''',
 "b_clean.py": '''
class SGMNStack:
    def remove(self): pass

def make_stack(x):
    return SGMNStack(x)

def main():
    st = make_stack(1)
    st.remove()
''',
 "c_indirect.py": '''
class SGMNStack:
    def remove(self): pass

def make_stack(x):
    return SGMNStack(x)

def make_stack_wrapped():
    return make_stack(1)

def main():
    st = make_stack_wrapped()
    st.remove()
''',
 "d_falsepos.py": '''
import torch

def main():
    a = torch.stack([1, 2])
    b = np.vstack([1, 2])
    c = column_stack([1, 2])
''',
 "f_genericname.py": '''
class SGMNStack:
    def remove(self): pass

def make_stack(x):
    return SGMNStack(x)

def build():
    return make_stack(1)

def main():
    a = build()
    b = build()
    c = build()
''',
 "e_double.py": '''
class SGMNStack:
    def remove(self): pass

def make_stack(x):
    return SGMNStack(x)

def main():
    st = make_stack(1)
    stB = make_stack(2)
    stC = make_stack(3)
    stC.remove()
''',
}


def selftest():
    d = pathlib.Path(tempfile.mkdtemp(prefix="c136st_"))
    for nm, src in FIX.items():
        (d / nm).write_text(src, encoding="utf-8")
    r = run(d)
    by = {f["path"]: f for f in r["files"]}
    checks = []

    def ck(name, cond, got=""):
        checks.append((name, bool(cond), got))

    def one(fn):
        return by.get(fn, {"n_construct": 0, "n_paired": 0, "delta": 0,
                           "c4": "none", "del_only": [], "residue": []})

    a = one("a_single_del.py")
    ck("负例·工厂体不计重复：a_paired 文件 C=2（不是 3）", a["n_construct"] == 2, a["n_construct"])
    ck("★ del 型残留被识别（st 有 del 无 remove）", len(a["del_only"]) == 1, len(a["del_only"]))
    ck("C4 判 single（Δ=1）", a["c4"] == "single", a["c4"])

    b = one("b_clean.py")
    ck("负例·干净文件 C=1 R=1 Δ=0 ⇒ none", (b["n_construct"], b["n_paired"], b["c4"])
       == (1, 1, "none"), (b["n_construct"], b["n_paired"], b["c4"]))

    c = one("c_indirect.py")
    ck("传递工厂 make_stack_wrapped() 被认作工厂 ⇒ C=1 R=1 ⇒ none", (c["n_construct"], c["c4"])
       == (1, "none"), (c["n_construct"], c["c4"]))

    ck("排除域：torch.stack/np.vstack/column_stack 一个都不算",
       one("d_falsepos.py")["n_construct"] == 0, one("d_falsepos.py")["n_construct"])

    e = one("e_double.py")
    ck("★★ 正例·C4 能判 double（3 构造 1 摘钩）", e["c4"] == "double", e["c4"])
    ck("★★ 正例·残留计数 = 2", len(e["residue"]) == 2, len(e["residue"]))
    f = one("f_genericname.py")
    ck("★ C1′(b): 通用名 build 被形状门排除 ⇒ C=0（不虚增）",
       f["n_construct"] == 0, f["n_construct"])
    ck("工厂名表含 make_stack 与 SGMNStack 两个来源",
       "make_stack" in r["factories"], r["factories"])

    print("=" * 78)
    print("  census136hook2 --selftest（反空真：正例必须能判 double / 负例必须能判 none）")
    print("=" * 78)
    ok = 0
    for nm, good, got in checks:
        print("   %-58s %s%s" % (nm, "PASS" if good else "**FAIL**",
                                 "" if good else "  实测=%r" % (got,)))
        ok += good
    print("-" * 78)
    print("   合计 %d/%d %s" % (ok, len(checks), "PASS" if ok == len(checks) else "**FAIL**"))
    return 0 if ok == len(checks) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    r = run(a.root)
    files = r["files"]
    n_con = sum(f["n_construct"] for f in files)
    n_pair = sum(f["n_paired"] for f in files)
    dbl = [f for f in files if f["c4"] == "double"]
    sgl = [f for f in files if f["c4"] == "single"]
    unj = [f for f in files if f["unjudged"]]

    print("=" * 78)
    print("  P136-0M-hook2 · 逐轮 census（判据 C1–C4，Cycle 377 冻结）")
    print("=" * 78)
    print("  含构造点的 .py = %d ｜ 跳过目录内文件 = %d" % (len(files), r["skipped"]))
    print("  C1 构造点合计 = %d ｜ C2 配对摘钩合计 = %d ｜ 净差 = %d"
          % (n_con, n_pair, n_con - n_pair))
    cmd = [f for f in files if f["c4"] == "unjudged"]
    print("  C4 `double` = %d ｜ `single` = %d ｜ `none` = %d ｜ `unjudged` = %d"
          % (len(dbl), len(sgl), len(files) - len(dbl) - len(sgl) - len(cmd), len(cmd)))
    if cmd:
        print("  ★ 计数模型失效（Δ<0，摘钩>构造 ⇒ 不得判 none）：")
        for f in cmd:
            print("    %-44s C=%-3d R=%-3d Δ=%d" % (f["path"], f["n_construct"],
                                                    f["n_paired"], f["delta"]))
    print("  全仓工厂名 %d 个（直接含 SGMNStack 的 %d 个；同名非工厂定义兼存 %d 个：%s）"
          % (len(r["factories"]), len(r["direct"]), len(r["ambiguous"]),
             ", ".join(r["ambiguous"][:8]) or "无"))
    if r["bad_parse"]:
        print("  ★ 无法解析（未审）= %d：%s" % (len(r["bad_parse"]), r["bad_parse"][:5]))
    print("-" * 78)
    print("  ★ C4=`double`（注入量可能 ≥2 台）—— %d 个文件：" % len(dbl))
    for f in dbl:
        print("    %-44s C=%-2d R=%-2d Δ=%d resid=%-2d delonly=%d"
              % (f["path"], f["n_construct"], f["n_paired"], f["delta"],
                 len(f["residue"]), len(f["del_only"])))
    print("-" * 78)
    print("  ★ `del` 型残留（`DEF-136M-006` 的形状）—— 逐站点：")
    n = 0
    for f in files:
        for d in f["del_only"]:
            n += 1
            print("    %-44s L%-4d %s" % (f["path"], d["line"], d["callee"]))
    if not n:
        print("    （无）")
    print("  ⇒ 合计 `del` 型残留站点 = %d" % n)
    print("-" * 78)
    print("  ★ 未审（构造点接收者不可静态判定）—— %d 个文件：" % len(unj))
    for f in unj[:20]:
        print("    %-44s %d 个不可判构造点" % (f["path"], len(f["unjudged"])))
    if not unj:
        print("    （无）")
    print("-" * 78)
    print("  ★ 二档推断配对（**不计入** C2）—— %d 处"
          % sum(len(f["inferred"]) for f in files))
    unres = [(f["path"], u) for f in files for u in f.get("unresolved", [])]
    print("-" * 78)
    print("  ★★ 已知盲区：名字形状像栈工厂但**解析不到定义体**（跨模块别名等）"
          "—— %d 处，**未计**构造点 ⇒ 本清单对它们**未审**：" % len(unres))
    for pth, u in unres[:20]:
        print("    %-44s L%-5d %s" % (pth, u["line"], u["callee"]))
    if len(unres) > 20:
        print("    …（另 %d 处）" % (len(unres) - 20))

    if a.json:
        pathlib.Path(a.json).write_text(
            json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print("\n  已写 %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())