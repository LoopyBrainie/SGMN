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
    #   ★★ `Cycle 397`：**不下潜推导式** —— py3 里它们是独立作用域，其 `for` 目标不是本函数局部名。
    #      必须在这里拦（`shallow` 是**扁平化**结果，事后再按类型过滤已来不及：子节点早就在列表里）。
    _COMP = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    shallow, stack2 = [], list(fn.body)
    while stack2:
        n = stack2.pop()
        shallow.append(n)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(n, _COMP):
            continue
        stack2.extend(ast.iter_child_nodes(n))
    for n in shallow:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in visible:
            problems.append("%s:%d  未定义名 %s" % (fn.name, n.lineno, n.id))

    # ★★ `Cycle 397`（`DEF-397-01`）：补「**绑定时刻**」检查 —— 上面只证名字**存在**，
    #   不证读取时**已绑定**。Python 规则：函数体内**任一**处赋值/import/for/with/except-as
    #   都把该名判为**局部** ⇒ 在**首次绑定之前**读取必然 `UnboundLocalError`。
    #   ★ 实测踩中形态：函数后段 `import json as _json`（第 952 行）使 `_json` 成为局部名，
    #     于是前段（889 行）读模块级 `_json` 直接炸；而**旧版本脚本报 PASS**（`_json` 确实存在）。
    #   ★ 判据 = 行序：`load.lineno < first_bind_line` ⇒ 报。★ 假阳性极低：合法代码不会"先用后赋"。
    #   ★★★ `Cycle 397` 踩坑：`shallow` 由 `stack2.pop()` 构建 ⇒ **LIFO 顺序与行号无关**，
    #      用 `setdefault` 记"首次绑定"得到的是**遍历中先遇到的**、不是**最小行号** ⇒
    #      `solve_gamma_star` 的 `g` 明明在 350 行 `hist, g = [], 0.0` 绑定，却被报成 368 行
    #      ⇒ 误报 87 处。**必须用 `min()`**。原判据没错，喂给它的数据暗含了错误假设。
    #   ★ 边界：本检查是**行序**近似，不建模分支可达性 ⇒ 若某绑定在**同函数更早行**即成立，
    #     后续任何读取都不报（不误伤 `if/else` 各支分别赋值的常见写法）。
    #   ★★ 推导式（`ListComp`/`SetComp`/`DictComp`/`GeneratorExp`）在 py3 里是**独立作用域**，
    #      其 `for` 目标**不是**本函数的局部名。`Cycle 397` 首版没排除它们 ⇒ 在真文件上
    #      误报 **218 处**（`crit137` 的 k/v/rk、`k_sq_probe` 的 li/m 全是推导式变量）。
    #      ⇒ 收集绑定时**不进**推导式。
    #   ★★ 形参视为**第 0 行**已绑定（`Cycle 397` 实测：不补则 `for g in ...` 的重新绑定
    #      会被误判成"首次绑定 ⇒ 假阳性"，真文件上误报 87 处，如 `solve_gamma_star` 的 `g`）。
    _binds_line = {}
    for _a in (list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)):
        _binds_line[_a.arg] = 0
    for _a in (fn.args.vararg, fn.args.kwarg):
        if _a is not None:
            _binds_line[_a.arg] = 0
    for n in shallow:
        _id = None
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            _id = n.id
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                _nm = (al.asname or al.name).split(".")[0]
                _binds_line[_nm] = min(_binds_line.get(_nm, 10**9), n.lineno)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            _id = n.name
        if _id is not None:
            _binds_line[_id] = min(_binds_line.get(_id, 10**9), n.lineno)
    _gl = set()
    for n in shallow:
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            _gl.update(n.names)
    for n in shallow:
        if not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)):
            continue
        _bl = _binds_line.get(n.id)
        if _bl is None or n.id in _gl:
            continue
        if n.lineno < _bl:
            problems.append("%s:%d  ★绑定前读取 %s（首次局部绑定在第 %d 行 ⇒ UnboundLocalError）"
                            % (fn.name, n.lineno, n.id, _bl))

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
