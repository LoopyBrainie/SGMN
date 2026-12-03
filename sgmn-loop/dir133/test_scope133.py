"""`rev 1.3` §4.5b 守卫**作用域**的行为测试（**纯逻辑**，不需要 GPU / 不跑装置）。

为什么要有这个文件
------------------
`rev 1.3` 把 §8 守卫分成两类：**装置/可算性**（全局阻断）与 **构造有效性**
（`S133-11a`/`S133-11b`，只阻断 `C133-ATTR`）。拆分理由见卡片 §4.5b：
`S133-11b` 是**逐 seed** 不等式，无效应下 `P(失败|H0) ≈ 87.5%` ⇒ 作全局阻断会把
最可能的零结果判成「不可判」而非「否证」。

★★ 但「作用域」若只用注释或只用 `grep` 声明，**下一次重构就会静默失效**。
所以这里用**行为**守住它：构造合成的 `RES`，跑真的 `verdict()`，断言六件事。

★★★ A3 是**差分测试**（关键）：先证「守卫全过时这组假读数**确实**产出 `C133-ATTR`」，
再证「同一组读数、只让 `S133-11b` 红，就**不再**是 `ATTR`」。
没有前半句，后半句会**空转** —— 即使把守卫删掉、结果落到 `MID`，`!= "C133-ATTR"`
也照样通过，等于什么都没测。

跑法
----
    /opt/pytorch/bin/python dir133/test_scope133.py        # 在 `trainer` 上跑

★ 为什么在 `trainer` 上跑：本文件 `import R1_task133`，而该模块顶层 `import numpy`
  —— ★ **本机没有 numpy**（loop 规则也规定实验 Python 只在 `trainer` 上跑）。
  但本测试**不碰装置、不碰 GPU、不跑任何 cell**：它只替换模块全局 `RES` 再调 `verdict()`，
  是**纯逻辑**测试（秒级）。让它随 `trainer` 跑，是为了不必在本机另装一套依赖。

★ 本文件**不**触碰 `dir133/out/` 下任何真实结果，也不写任何文件。
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import R1_task133 as R  # noqa: E402

JMOD = R.JUDGE_MULT
MODES = ("normmatch", "raw")


def _ok(n, start=0):
    """长度 `N_ITEM` 的 0/1 位向量：`start` 起 `n` 个 1。"""
    return [1 if start <= i < start + n else 0 for i in range(R.N_ITEM)]


def _cell(arm, seed, okv):
    """合成一格：`ok` 是逐 item 位向量（`_paired` 用），`acc` 是它的均值（`_mean_at` 用）。"""
    v = list(okv)
    m = sum(v) / R.N_ITEM
    acc = {f"{mode}|{mm:g}": m for mode in MODES for mm in R.MULT}
    return {"arm": arm, "seed": seed, "acc": acc,
            "ok": {f"{mode}|{mm:g}": v for mode in MODES for mm in R.MULT},
            "n_finite": 18, "n_points": 18, "train_diverged": False,
            "n_steps": 600, "prior_n": 17,
            "W_rel_drift_max": 3.78e-02, "write_calls_train_delta": 1797}


def _res(stageA, pat):
    R.RES = {"cells": {R.ck(a, s): _cell(a, s, pat[a]) for a in R.ARMS for s in R.SEEDS},
             "stageA": [dict(name=n, ok=ok, blocking=True, detail=f"合成:{n}")
                        for n, ok in stageA],
             "plan_n": len(R.ARMS) * len(R.SEEDS)}
    return R.RES


def real_pattern():
    """`D-165` 的**真实**读数（`normmatch@mult=1e4`，n/48）转成 0/1 位向量。

    ★ 用真数字（而非编造），让 `A1`/`A2` 同时守住「序 5 在该读数上确实可达」。
    排布：`ON_LO` 从 0 起 9 个 1、`MIS_LO` 从 2 起 9 个 1 ⇒ 与 `OFF`(11 个) 比对时
    **赢少输多** ⇒ 不显著（与真读数 `m=13, k=5` 同向）。
    """
    return {"OFF": _ok(11), "ON_LO": _ok(9), "MIS_LO": _ok(9, start=2)}

def attr_pattern(off_n=20, on_n=34, mis_n=22, mis_tail=2):
    """`A3`/`A4` 差分测试用的三臂位向量 —— 每个参数都带**为什么**。

    目标是造出一组读数，使**序 4（`C133-ATTR`）的条件真正被点亮**：
      · `off_n=20` 基线；`on_n=34` 取 `OFF` 的**超集**（`{0..19} ⊆ {0..33}`）
        ⇒ 全部不一致对都是 `ON_LO` 赢 ⇒ **必然显著**（`k = m`）。
      · `mis_n=22` ★ **必须 < `T*`(24)**：否则先命中**序 2 `C133-NONCONTENT`**，
        压根走不到序 4。★★ 这不是理论顾虑 —— 首版取 30 就撞了这个坑，
        由 `A3`-前置 断言抓出（`A3` 若只写「不是 `C133-ATTR`」会**空转**通过）。
      · `mis_tail=2` 让 `MIS_LO` 既不含全 `OFF` 也不被 `OFF` 含，避免退化成包含关系。

    ★ 这些是**测试夹具**（造读数用），不是装置常量：改它们只影响本测试能否点亮某条分支。
    """
    lo = 40                                     # 尾部那截 1 的起点（远离 OFF 的区间）
    mis = [1 if (i < off_n or lo <= i < lo + mis_tail) else 0 for i in range(48)]
    assert sum(mis) == off_n + mis_tail == mis_n, f"夹具自相矛盾：{sum(mis)} ≠ {mis_n}"
    return {"OFF": _ok(off_n), "ON_LO": _ok(on_n), "MIS_LO": mis}

ALL_PASS = [("S133-1", True), ("S133-2", True), ("S133-2b", True),
            ("S133-11a", True), ("S133-11b", True)]
FAIL_11B = [("S133-1", True), ("S133-2", True), ("S133-2b", True),
            ("S133-11a", True), ("S133-11b", False)]
FAIL_11A = [("S133-1", True), ("S133-2", True), ("S133-2b", True),
            ("S133-11a", False), ("S133-11b", True)]
FAIL_S2B = [("S133-1", True), ("S133-2", True), ("S133-2b", False),
            ("S133-11a", True), ("S133-11b", True)]


def main():
    ok_n, bad = 0, []

    def chk(cond, label, detail=""):
        nonlocal ok_n
        if cond:
            ok_n += 1
            print(f"  ✓ {label}")
        else:
            bad.append(label)
            print(f"  ✗ {label} {detail}")

    print("【A1】真实读数 + 守卫全过 ⇒ 序 5 `C133-FALSIFY`")
    v = R.verdict() if _res(ALL_PASS, real_pattern()) else None
    chk(v["code"] == "C133-FALSIFY", "A1 得 `C133-FALSIFY`", f"实得 {v['code']}")
    chk(v["mean_n48"]["ON_LO"] == 9.0 and v["mean_n48"]["OFF"] == 11.0,
        "A1b 均值为真实读数（ON_LO=9.0 < OFF=11.0）", f"实得 {v['mean_n48']}")
    chk(v["attr_blocked"] is False and v["drift_construction"] == [],
        "A1c `attr_blocked=False`、`drift_construction=[]`",
        f"实得 {v['attr_blocked']}/{v['drift_construction']}")
    chk(v["success"] is False, "A1d `SUCCEEDED` **不**递增", f"实得 {v['success']}")

    print("\n【A2】★★ 核心：`S133-11b` 失败**不再**阻断判决")
    v = R.verdict() if _res(FAIL_11B, real_pattern()) else None
    chk(v["code"] == "C133-FALSIFY",
        "A2 仍得 `C133-FALSIFY`（`rev 1.2` 下会是 `C133-DEVICE-DRIFT`）", f"实得 {v['code']}")
    chk(v["attr_blocked"] is True and v["drift_construction"] == ["S133-11b"],
        "A2b `attr_blocked=True`、`drift_construction=['S133-11b']`",
        f"实得 {v['attr_blocked']}/{v['drift_construction']}")
    chk(v["drift_device"] == [], "A2c `drift_device` 为空（不混记成装置漂移）",
        f"实得 {v['drift_device']}")
    chk(v["success"] is False, "A2d `SUCCEEDED` 不递增", f"实得 {v['success']}")

    print("\n【A3】★★★ 差分（反洗白）：归因条件**本已满足**时，`S133-11b` 失败必须拦住 `ATTR`")
    v_base = R.verdict() if _res(ALL_PASS, attr_pattern()) else None
    chk(v_base["code"] == "C133-ATTR" and v_base["success"] is True,
        "A3-前置 守卫全过时**确实**产出 `C133-ATTR` —— 没有这句，A3 会**空转**",
        f"实得 {v_base['code']}/{v_base['success']}")
    v = R.verdict() if _res(FAIL_11B, attr_pattern()) else None
    chk(v["code"] != "C133-ATTR",
        "A3 ★★ 同一组读数、只让 `S133-11b` 红 ⇒ **不得**记 `C133-ATTR`", f"实得 {v['code']}")
    chk(v["success"] is False, "A3b `SUCCEEDED` 不递增", f"实得 {v['success']}")
    chk("构造有效性" in v["reason"] and "不是**因为读数不够高" in v["reason"],
        "A3c reason **显式**说明是被构造守卫拦下（不混读成「读数不够高」）",
        f"实得 …{v['reason'][-80:]}")

    print("\n【A4】`S133-11a` 与 `S133-11b` 同属构造有效性 ⇒ 同样只阻断 `ATTR`")
    v = R.verdict() if _res(FAIL_11A, attr_pattern()) else None
    chk(v["code"] != "C133-ATTR" and v["attr_blocked"] is True,
        "A4 `S133-11a` 红 ⇒ 亦拦 `ATTR`", f"实得 {v['code']}/{v['attr_blocked']}")

    print("\n【A5】★★ 装置类守卫失败 ⇒ **仍**全局阻断（拆分不得削弱装置侧）")
    v = R.verdict() if _res(FAIL_S2B, real_pattern()) else None
    chk(v["code"] == "C133-UNDECIDABLE",
        "A5 得 `C133-UNDECIDABLE`（全局阻断未削弱）", f"实得 {v['code']}")
    chk(v["attr_blocked"] is False and v["drift_device"] == ["S133-2b"],
        "A5b `drift_device=['S133-2b']`、`attr_blocked=False`",
        f"实得 {v['drift_device']}/{v['attr_blocked']}")

    print("\n【A6】两类同时失败 ⇒ 装置侧优先，且两类**分别**记录（不互相吞掉）")
    v = R.verdict() if _res([("S133-2b", False), ("S133-11b", False)], real_pattern()) else None
    chk(v["code"] == "C133-UNDECIDABLE", "A6 装置侧优先", f"实得 {v['code']}")
    chk(v["drift_device"] == ["S133-2b"] and v["drift_construction"] == ["S133-11b"],
        "A6b 两类都被分别记录", f"实得 {v['drift_device']}/{v['drift_construction']}")

    print(f"\n★ 作用域测试：{ok_n} 通过 / {len(bad)} 失败")
    if bad:
        print("  失败项：" + "；".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())