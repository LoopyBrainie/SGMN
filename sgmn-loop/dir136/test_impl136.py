#!/opt/pytorch/bin/python
# -*- coding: utf-8 -*-
"""test_impl136.py —— `R1_task136.py` 的**静态 + 纯算术**自测（不需 GPU、不跑装置）。

为什么存在：`DEF-392-01`（`S136-9` 被写成阻断）与 `DEF-392-02`（`S136-6` 跨层比）
都是**我自己写的实现与卡片矛盾**，而它们在 GPU 上跑一次要几十分钟才会显形。
⇒ 把能静态判的纪律钉在这里，`S136` 的实现错误当场红，而不是烧一次 GPU 才红。

用法（trainer）：
  /opt/pytorch/bin/python dir136/test_impl136.py
退出码：0 全过 / 1 有失败。
"""
import ast
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
SRC = (_HERE / "R1_task136.py").read_text(encoding="utf-8")

FAIL = []


def chk(name, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name,
                           ("  " + detail) if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)
    return bool(cond)


def main():
    tree = ast.parse(SRC)

    # ---- T1：`S136-9` 不得阻断（卡片 §8 归为「报告（不阻断）」）——`DEF-392-01`
    lines = SRC.split("\n")
    gate = []
    for i, ln in enumerate(lines):
        if 'rec("S136-9"' in ln:
            for j in range(max(0, i - 3), min(len(lines), i + 8)):
                if "ok &=" in lines[j] and "S136-9" in "".join(lines[i:j + 1]):
                    gate.append(j + 1)
    chk("T1 S136-9 不并入阻断合计", not gate, "违规行 %s" % gate if gate else "无 ok&= 引用")

    # ---- T2：`S136-6` 必须逐层跨 seed 比，不得跨层比 ——`DEF-392-02`
    #   ★ 首版只查「by_layer 这个名字在不在」⇒ 注入测试证明它是**空转**
    #   （缺陷版我也保留了该名，故 rc 仍 0）。改为查**缺陷形态本身**：
    #   ① 不得出现跨层摊平的 `flat = [v for row in rels for v in row]`；
    #   ② 必须出现「按层取三个 seed 的值」的循环 `for li in D90.MOUNT`。
    flat_bad = "flat = [v for row in rels for v in row]" in SRC
    per_layer_good = "for li in D90.MOUNT" in SRC
    chk("T2 S136-6 逐层跨 seed 同量级", (not flat_bad) and per_layer_good,
        "跨层摊平=%s 逐层循环=%s" % (flat_bad, per_layer_good))

    # ---- T3：十条守卫齐备（S136-1..S136-10 每个都在 stage_a 里被 rec 出来）
    need = ["S136-%d" % k for k in range(1, 11)]
    missing = [n for n in need if ('rec("%s"' % n) not in SRC and ('"%s|' % n) not in SRC]
    chk("T3 十条守卫齐备", not missing, "缺 %s" % missing if missing else "10/10")

    # ---- T4：判据常量与卡片 §4.4 一致
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            try:
                ns[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:                                # noqa: BLE001
                pass
    want = {"ALPHA_TOTAL": 0.001, "BOOT_B": 20000, "SIGN_MIN_SEEDS": 5,
            "SEEDS_BENEFIT": 6, "SEEDS_RHO": 3, "RHO_BENEFIT": 0.2966,
            "S90_GATE": 0.5, "TARGET": 0.5, "FP_MAX": 8}
    bad = {k: (ns.get(k), v) for k, v in want.items() if ns.get(k) != v}
    chk("T4 冻结常量逐项一致", not bad, "全部一致" if not bad else str(bad))

    # ---- T5：alpha_region 必须由 alpha_total/N_REGION 现算（K20，不得手写 5e-4）
    chk("T5 alpha_region 现算而非手写", "ALPHA_REGION = ALPHA_TOTAL / N_REGION" in SRC)

    # ---- T6：`rho` 网格与 6 seed 逐项一致
    grid = ns.get("RHO_GRID")
    chk("T6 rho 网格一致", grid == (0.05, 0.15, 0.2966, 0.45, 0.60), str(grid))
    # ★ `K12` 后 `SEEDS6` 不再是字面量（= 继承 dir90 的 3 个 + 本卡新增 3 个），
    #   故此处查**结构**：必须写成 `list(D90.SEEDS) + [新增三个]`，且新增值逐项正确。
    lit = ns.get("SEEDS6")
    new3 = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and getattr(node.targets[0], "id", None) == "SEEDS6":
            v = node.value
            if isinstance(v, ast.BinOp) and isinstance(v.right, ast.List):
                new3 = [e.value for e in v.right.elts]
                inherited = isinstance(v.left, ast.Call) and \
                    getattr(getattr(v.left, "func", None), "id", None) == "list"
            else:
                inherited = False
    chk("T6b 6 seed = 继承3 + 新增3", inherited and new3 == [20271203, 20271210, 20261105],
        "继承=%s 新增=%s 字面量=%s" % (inherited if new3 is not None else None, new3, lit))

    # ---- T7：`--stage rho` 存在且**不读 NLL**
    chk("T7 --stage rho 存在", '"rho"' in SRC and "def rho_scan" in SRC)
    rho_body = next((n for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef) and n.name == "rho_scan"), None)
    no_nll = rho_body is not None and "nll_true" in ast.get_source_segment(SRC, rho_body) \
        and "r.pop(\"nll_true\", None)" in ast.get_source_segment(SRC, rho_body)
    chk("T7b rho 扫描剔除 NLL", no_nll, "已 r.pop(nll_true)")

    # ---- T8：阶段③ 三要素齐备（k_sq_probe / 逐层钳 η / 复原 η）
    rw = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "rewrite_phase3"), None)
    seg = ast.get_source_segment(SRC, rw) if rw else ""
    chk("T8 阶段③：探针+钳制+复原",
        all(t in seg for t in ("k_sq_probe", "min(eta0[li], lim)", "m.eta = eta0[li]")),
        "eta_restored 亦记录=%s" % ("eta_restored" in seg))

    # ---- T9：判据两区独立、不合并（卡片 §4.5 序 7）
    chk("T9 两区分判不合并", "REGIONS-DIFFER" in SRC and out_two("regions"))

    # ---- T10：`DEF-390-01` 标注必须打印（S136-3 通过时）
    chk("T10 DEF-390-01 标注打印", "DEF-390-01" in SRC and "不是证据" in SRC)

    # ---- T11：`DEF-393-01` — guards_ok **不得**只读进程内变量
    #   病灶：`--stage main` 与 `--stage A` 是两次独立进程 ⇒ `RES["stageA_ok"]`
    #   从未被设置 ⇒ 旧写法读成 False ⇒ state=CENSORED、两区判决被作废。
    #   ★ 判法查**缺陷形态**（只读 RES.get），不查"有没有兜底"这种模糊条件。
    _g = [l for l in SRC.splitlines() if "guards_ok =" in l]
    chk("T11 guards_ok 不直接吃进程内变量",
        not any("bool(RES.get(\"stageA_ok\"))" in l for l in _g),
        "实测行: %s" % _g)
    # ---- T12：兜底必须读**归档件**，且缺失时**报错**（不得静默 True/False）
    chk("T12 兜底读归档 stageA.json", 'stageA.json' in SRC)
    chk("T13 归档缺失则拒出判决", "SystemExit" in SRC and "拒绝出判决" in SRC)
    # ---- T14：不得把缺失默认成 True（那等于废掉守卫，P135-84 同族）
    chk("T14 不把缺失默认成 True",
        'RES.get("stageA_ok", True)' not in SRC and "get(\"stageA_ok\", True)" not in SRC)

    print("\n%s" % ("★ 全部通过" if not FAIL else "★ 失败 %d 项：%s" % (len(FAIL), FAIL)))
    return 0 if not FAIL else 1


def out_two(_):
    return "for rk, v in out_regions.items()" in SRC


if __name__ == "__main__":
    sys.exit(main())