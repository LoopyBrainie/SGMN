"""DEF-404-01 第一步：定位**哪一张卡**的 `k21` 判定随树而变。

只读、不跑实验。用法：`python3 probe_k21_drift.py` ⇒ 每行 `num<TAB>status<TAB>card名`。
两边（本地镜像 / trainer）各跑一次，`diff` 两份输出即得翻转的那张卡。
"""
import importlib.util, pathlib, sys

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("cc", ROOT / ".ops/scripts/check_cards.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

canon, _ = cc.canonical_nums()
for n in canon:
    ctx = cc.Ctx(n)
    if not ctx.card:          # 与 --all / _all_wiring 逐字一致
        continue
    st = cc.REGISTRY[21](ctx).status
    print(f"{n}\t{st}\t{ctx.card.name if hasattr(ctx.card,'name') else ctx.card}")
