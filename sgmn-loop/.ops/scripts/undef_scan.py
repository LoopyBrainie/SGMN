import ast, builtins, pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
tree = ast.parse(src)

def own_binds(fn):
    """函数自身作用域绑定的名字（不含更深嵌套函数的内部绑定）。"""
    out = set()
    for a in list(fn.args.args)+list(fn.args.kwonlyargs)+list(fn.args.posonlyargs):
        out.add(a.arg)
    if fn.args.vararg: out.add(fn.args.vararg.arg)
    if fn.args.kwarg: out.add(fn.args.kwarg.arg)
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)          # 名字本身绑定在此作用域
            continue                 # 但**不进**其内部
        if isinstance(n, (ast.Lambda,)):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names: out.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
        stack.extend(ast.iter_child_nodes(n))
    return out

FUNCS = {}
def walk(node, ancestors):
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
            FUNCS[ch] = (ancestors, own_binds(ch))
            walk(ch, ancestors + [ch])
        else:
            walk(ch, ancestors)

MOD_GLOBAL = set()
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        MOD_GLOBAL.add(n.name)
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for al in n.names: MOD_GLOBAL.add((al.asname or al.name).split(".")[0])
    elif isinstance(n, ast.Assign):
        for tg in n.targets:
            for x in ast.walk(tg):
                if isinstance(x, ast.Name): MOD_GLOBAL.add(x.id)
    elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
        MOD_GLOBAL.add(n.target.id)
    elif isinstance(n, (ast.If, ast.Try, ast.For, ast.While, ast.With)):
        for x in ast.walk(n):
            if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del)):
                MOD_GLOBAL.add(x.id)
            if isinstance(x, (ast.Import, ast.ImportFrom)):
                for al in x.names: MOD_GLOBAL.add((al.asname or al.name).split(".")[0])

walk(tree, [])
BASE = MOD_GLOBAL | set(dir(builtins)) | {"__file__", "__name__", "__doc__"}

problems = []
for fn, (anc, loc) in FUNCS.items():
    visible = set(BASE) | set(loc)
    for a in anc:                      # 闭包：逐层祖先的绑定
        visible |= FUNCS.get(a, ([], set()))[1]
        if isinstance(a, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for x in list(a.args.args)+list(a.args.kwonlyargs)+list(a.args.posonlyargs):
                visible.add(x.arg)
            if a.args.vararg: visible.add(a.args.vararg.arg)
            if a.args.kwarg: visible.add(a.args.kwarg.arg)
    # ★ 只查 fn **自身**函数体：不下潜嵌套函数/lambda（它们各自是独立作用域、单独查）
    shallow, stack2 = [], list(fn.body)
    while stack2:
        n = stack2.pop()
        shallow.append(n)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack2.extend(ast.iter_child_nodes(n))
    for n in shallow:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in visible:
            problems.append("%s:%d  未定义名 %s" % (fn.name, n.lineno, n.id))

# ★ 模块层：只查**直接位于模块体**的语句（不下潜函数/lambda），补上函数检查的盲区
_mod_shallow, _st = [], list(tree.body)
while _st:
    _n = _st.pop()
    _mod_shallow.append(_n)
    if isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
        continue
    _st.extend(ast.iter_child_nodes(_n))
for _n in _mod_shallow:
    if isinstance(_n, ast.Name) and isinstance(_n.ctx, ast.Load) and _n.id not in BASE:
        problems.append("<module>:%d  未定义名 %s" % (_n.lineno, _n.id))

if problems:
    print("★ 发现 %d 处未定义名：" % len(problems))
    for p in sorted(set(problems))[:40]: print("   ", p)
    sys.exit(1)
print("✔ 未定义名扫描通过（%d 个函数，模块全局 %d 个名字）" % (len(FUNCS), len(MOD_GLOBAL)))
