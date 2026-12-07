# ★★★ 退出码三态（`P406-1`，`Cycle 410`）：`0` 干净 / `1` 真有未定义名 / `2` **不可判定**。
#   ★ 为什么必须分开：本脚本是**强制门槛**，而闸门只看得见 `rc`。旧版 `ast.parse` 抛异常
#     ⇒ 解释器以 `rc=1` 退出 ⇒ **「工具崩了」与「文件违规」在退出码上同形**。
#     两种误判都致命：把崩溃当违规 ⇒ 误伤（好文件被拒）；把违规当崩溃 ⇒ 漏放（坏文件过关）。
#   ★★ 与 `--selftest` 的 `⓪b` 三态纪律（`0` 绿 / `1` 真不符 / `>1` 不可判定）同源；
#     `check_test_hooks.py` 的 `2=不可判定 / 3=用法` 是同一族先例。
#   ★ 触发形态（`Cycle 406` 普查 9 个）：`dir20/_blk_{crit,main,stageA}.py`、`dir21/_blk_*21.py`、
#     `revolve/DIR-20/_blk_*.py` 是**缩进片段**（不是完整模块）⇒ `IndentationError`。
#     `IndentationError` 是 `SyntaxError` 的子类 ⇒ 捕后者即够。
#   ★★★ 关键：`rc=2` **既不等于通过、也不等于违规**。调用方必须单独处置，
#     **不得**把 `2` 折算成 `0`（漏放）或 `1`（误伤）。
import ast, builtins, pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
try:
    tree = ast.parse(src)
except SyntaxError as _e:
    # ★ 说清楚「**未**分析」，否则 stderr 沉默会被读成「没问题」。
    print("⚠ 不可判定：`%s` 无法解析（%s: %s，第 %s 行），故**未**分析；"
          "本结果**不是**通过，也**不是**违规。"
          % (sys.argv[1], type(_e).__name__, _e.msg, _e.lineno), file=sys.stderr)
    sys.exit(2)

# ★★★ 推导式/生成器在 py3 里是**独立作用域**：其 `for` 目标**不是**外层局部名。
#   ⇒ 本常量是**唯一来源**，函数层与模块层**共用**。
#   `DEF-400-03` 的根因正是两处**各写一遍**、只补了函数层那一处。
_COMP = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

_NO_DESCEND = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

def comp_bound(comp):
    """推导式**自身作用域**绑定的名字：各 `generator.target` + 海象 `:=` 目标。

    ★ 这是**过近似**：把子树里**所有**生成器的 target 并起来给**整个**子树用，
      而 py3 严格语义只让**前面的**生成器对本生成器的 `if` 可见。
      ⇒ 后果只可能是**漏报**（某个真未定义名恰好等于同子树别的生成器的 target），
         **不会**造成误报。取"宁漏不误"：本脚本是门槛，噪声会淹没真信号。
    """
    out = set()
    for n in ast.walk(comp):
        if isinstance(n, ast.comprehension):
            for x in ast.walk(n.target):
                if isinstance(x, ast.Name):
                    out.add(x.id)
    for n in ast.walk(comp):
        if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
    return out

def comp_loads(comp):
    """推导式子树内、**属于该推导式作用域**的 `Name(Load)` 节点（下潜嵌套推导式，
    但不进函数/lambda/class —— 那些是更内层作用域，各自单独查）。"""
    out, st = [], [comp]
    while st:
        n = st.pop()
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            out.append(n)
        if n is not comp and isinstance(n, _NO_DESCEND):
            continue
        st.extend(ast.iter_child_nodes(n))
    return out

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
    shallow, stack2 = [], list(fn.body)
    while stack2:
        n = stack2.pop()
        shallow.append(n)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        # ★★★ `Cycle 406`（`DEF-400-03` 二次修）：这里原先 `continue`（=**拒绝下潜**），
        #   那等于把推导式内部**整段放弃检查** —— 用**漏报**换掉了误报。
        #   现改为：**下潜**，但把该推导式自身绑定的名字并入 `visible` 再查其内部。
        #   ⇒ 既不再误报 `for k in ...` 的 `k`，也**保留**对 `[zzz for k in xs]` 这类
        #     真未定义名的检出。★ 这一并修好了 `Cycle 397` 在**函数层**留下的同一盲区。
        if isinstance(n, _COMP):
            _vb = visible | comp_bound(n)
            for _ln in comp_loads(n):
                if _ln.id not in _vb:
                    problems.append("%s:%d  未定义名 %s" % (fn.name, _ln.lineno, _ln.id))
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
    # ★★★ `DEF-400-03`（`Cycle 406`）：**此处此前漏了 `_COMP`**。函数层在 `Cycle 397`
    #   （`DEF-397-01`）已补推导式作用域，模块层这段**同形**代码却没有 ⇒ 模块级推导式
    #   `{k for k in nll}` 被当作"外层读了未定义名 `k`"上报。
    #   实测：三种推导式（set/list/gen）**全误报**、`exit=1`；同一段搬进函数内则 `exit=0`
    #   （**不对称本身即证据**）。现在两处共用上面那个 `_COMP`，不会再分叉。
    #   ★ 症状特征：这类误报**一律**带 `<module>:` 前缀 —— 模块块与函数块的输出前缀不同，
    #     故"是哪个 walker 报的"无需插桩即可判定。
    if isinstance(_n, _COMP):
        _vb = BASE | comp_bound(_n)
        for _ln in comp_loads(_n):
            if _ln.id not in _vb:
                problems.append("<module>:%d  未定义名 %s" % (_ln.lineno, _ln.id))
        continue
    _st.extend(ast.iter_child_nodes(_n))
for _n in _mod_shallow:
    if isinstance(_n, ast.Name) and isinstance(_n.ctx, ast.Load) and _n.id not in BASE:
        problems.append("<module>:%d  未定义名 %s" % (_n.lineno, _n.id))

# ★★★ `P406-2`（`Cycle 412`）：**三处数字必须互相可追溯**，一个都不许静默。
#   ★ 原缺陷①（**正在发生**）：表头印 `len(problems)` = 「**处**」数，正文却印
#     `sorted(set(problems))` = 「**行**」数 —— 两者**并排印但口径不同**。
#     实测（`Cycle 412` 全树 809 个 `.py`）：28 个有问题文件中 **15 个** `raw != uniq`，
#     合计 **raw 109 / uniq 81** ⇒ 表头共多报 **28**。例：`dir20/_blk_readonly.py` 表头
#     「发现 17 处」而正文只有 16 行。★ 根因**不是**工具重复追加，而是**同行多次读取同名**：
#     `dir31/sweep31.py:14` 的 `type(e).__name__}: {e}` 里 `e` 出现两次；
#     `dir20/_blk_readonly.py:12` 的 `torch.tensor(... dtype=torch.long ...)` 里 `torch` 两次。
#     ⇒ 两个数**都真**，但口径不同；并排印就必然错位。故表头**同时**给出两个数。
#   ★★ 原缺陷②（**潜伏**）：`[:40]` 截断**无任何提示**，读者会以为只有 40 条。
#     `Cycle 412` 实测当前树 `uniq > 40` 的文件数 = **0** ⇒ 现在不触发，但任何一次大白文件就会触发。
#   ★★★ 纪律（`Cycle 412` 实测两次被骗的教训）：**取读数用 `rc`，不要数打印行**。
#     本段把「已列行数」与「总行数」都印出来，就是为了让「数打印行」不再有必要。
if problems:
    _u = sorted(set(problems))
    print("★ 发现 %d 处未定义名（去重 %d 行）：" % (len(problems), len(_u)))
    for _p in _u[:40]: print("   ", _p)
    if len(_u) > 40:
        print("   （★ 仅列前 40 行，共 %d 行 —— 其余 %d 行**未列出**；计数以本行为准）"
              % (len(_u), len(_u) - 40))
    sys.exit(1)
print("✔ 未定义名扫描通过（%d 个函数，模块全局 %d 个名字）" % (len(FUNCS), len(MOD_GLOBAL)))
