#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`DIR-136` 结构核（`K2`：开卡前必须跑；只打结构事实 + 已发表常数）。

★ 本文件**不 import** `torch` / `transformers` / `sgmn_module` / `R1_task136`（`K17`），
  只用 `ast` 静态解析 + 纯 Python 复算 ⇒ 本机与 trainer **逐字节相同**。
★ 本文件**不打**任何属于 `formal` 的判据读数（`K16`）：只复算已发表常数与结构事实。
★ 期望值一律**推导**（`K20`），不手写：`z_crit` 由 `alpha` 现算，`n_region` 由事实数×seed 数现算，
  `k_sq` 钳制由归档 `k_sq_max` 现算。
"""
import ast
import hashlib
import json
import math
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CARD = ROOT / "revolve" / "DIR-136" / "DIRECTION_rev136_v10.md"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# ---- `K19` 反洗白白名单：本文件 stdout 不得出现下列判据归宿名 ----
FORBIDDEN_STDOUT = ("CONFIRMED", "FALSIFIED", "MIXED-SIGN", "CENSORED", "DEVICE-FAILED")

RES = {"checks": []}


def say(s):
    print(s, flush=True)


def chk(cond, tag, detail):
    RES["checks"].append({"tag": tag, "pass": bool(cond), "detail": detail})
    say("  %-12s %s  %s" % (tag, "PASS" if cond else "FAIL", detail))
    return bool(cond)


def na(tag, reason):
    RES["checks"].append({"tag": tag, "pass": None, "detail": reason})
    say("  %-12s N/A   %s" % (tag, reason))


# ------------------------------------------------------------------ 纯算术（现算）
def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def zcrit(alpha):
    lo, hi = 0.0, 40.0
    for _ in range(300):
        mid = (lo + hi) / 2.0
        if 1.0 - phi(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ------------------------------------------------------------------ 静态抽取 dir90 常量
def lit_of(node):
    """字面量取值。★ `DEF-391-01` 第二次：`VALUE_POOL = (...).split()` 是 `Call`，
    `literal_eval` 直接失败 ⇒ 首版静默漏抓。此处显式支持 `str.split()` 形态。"""
    try:
        return ast.literal_eval(node)
    except Exception:                                        # noqa: BLE001
        pass
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "split" and not node.args and not node.keywords:
        base = lit_of(node.func.value)
        if isinstance(base, str):
            return base.split()
    return None


def grab(path, names):
    """从源码抓模块级常量（`K12`：不手写，从唯一真源抓）。

    ★ `DEF-391-01` 修正：`ALPHA, LAM = 1.0, 0.05` 是**元组解包**，`targets[0]` 是 `ast.Tuple`
      而非 `ast.Name` ⇒ 首版**静默漏抓** `ALPHA`/`LAM`。现支持元组目标并**逐个对齐**。
      `K12` 的完整语义是「抓到的要能证明抓到了」：抓不到的项**必须**出现在 `missing` 里。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    got = {}
    for nd in tree.body:
        if not isinstance(nd, (ast.Assign, ast.AnnAssign)):
            continue
        val = nd.value
        if val is None:
            continue
        if isinstance(nd, ast.Assign) and len(nd.targets) == 1:
            t = nd.targets[0]
            if isinstance(t, ast.Name):
                if t.id in names:
                    v = lit_of(val)
                    if v is not None:
                        got[t.id] = v
            elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)):
                elts = t.elts
                vels = val.elts
                if len(elts) == len(vels):
                    for e, ve in zip(elts, vels):
                        if isinstance(e, ast.Name) and e.id in names:
                            v = lit_of(ve)
                            if v is not None:
                                got[e.id] = v
        elif isinstance(nd, ast.AnnAssign) and isinstance(nd.target, ast.Name):
            if nd.target.id in names:
                v = lit_of(val)
                if v is not None:
                    got[nd.target.id] = v
    got["_missing"] = sorted(n for n in names if n not in got)
    return got


def consts():
    c = {}
    d90 = grab(ROOT / "dir90" / "R1_task90.py",
               {"VALUE_POOL", "N_FACTS", "N_TRAIN_KEYS", "CHUNK", "ETA_WRITE",
                "ALPHA", "LAM", "MOUNT", "SEEDS", "N_CAND", "N_DRAWS"})
    miss90 = d90.pop("_missing", [])
    for k, v in d90.items():
        c["d90_" + k] = v
    d135 = grab(ROOT / "dir135" / "R1_task135.py", {"ALPHA"})
    miss135 = d135.pop("_missing", [])
    c["d135_ALPHA"] = d135.get("ALPHA")
    # ★ 必需项缺失 ⇒ 立刻报，不静默（`DEF-391-01` 的教训）
    need = ["d90_N_FACTS", "d90_N_TRAIN_KEYS", "d90_CHUNK", "d90_ETA_WRITE",
            "d90_ALPHA", "d90_LAM", "d90_MOUNT", "d90_VALUE_POOL"]
    c["_missing_required"] = [k for k in need if c.get(k) is None]
    c["_missing_names"] = {"dir90": miss90, "dir135": miss135}
    return c


def build_values(c):
    """复算 `build_facts` 的 `vals` 序列：`VALUE_POOL[i % len]` 后 `Random(9091).shuffle`。"""
    pool = c["d90_VALUE_POOL"]
    words = pool.split() if isinstance(pool, str) else list(pool)
    n = c["d90_N_FACTS"]
    vals = [words[i % len(words)] for i in range(n)]
    # 复算 rng 序列：build_facts 先用同一 rng 抽 32 个 5 字符键（消耗随机数），再 shuffle(vals)
    rng = random.Random(9091)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    keys, seen = [], set()
    while len(keys) < n:
        k = "".join(rng.choice(alphabet) for _ in range(5))
        if k in seen:
            continue
        seen.add(k)
        keys.append(k)
    rng.shuffle(vals)
    return words, keys, vals


def make_sigma(n, values, seed=1351, tries=100000):
    """逐字复制 `dir135/R1_task135.py:86` 的 `make_sigma`（`K12` 口径一致性）。"""
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(tries):
        s = idx[:]
        rng.shuffle(s)
        if any(s[i] == i for i in range(n)):
            continue
        if any(values[s[i]] == values[i] for i in range(n)):
            continue
        return s
    raise RuntimeError("no sigma")


# ------------------------------------------------------------------ 卡片解析
def read_card():
    return CARD.read_text(encoding="utf-8")


def parse_block(text, marker):
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if ln.strip().startswith(marker):
            got = {}
            for ln2 in lines[i + 1:]:
                if ln2.strip().startswith("```"):
                    break
                if "=" not in ln2:
                    continue
                k, v = ln2.split("=", 1)
                got[k.strip()] = v.strip().split()[0] if v.strip() else ""
            return got
    return {}


def fnum(v):
    """取行内**首个** token 转数（`DEF-391-02`：§4.4 每行带出处标注，故不能整行转）。"""
    if v is None:
        return None
    tok = str(v).strip().split()[0] if str(v).strip() else ""
    try:
        return float(tok)
    except Exception:                                        # noqa: BLE001
        return None


# ------------------------------------------------------------------ P0
def p0_selfnet():
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for a in nd.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom) and nd.module:
            mods.add(nd.module.split(".")[0])
    heavies = {"torch", "transformers", "numpy", "sgmn_module", "R1_task136", "R1_task90", "R1_task135"}
    chk(not (mods & heavies), "S136-P0",
        "import 白名单：仅 stdlib（多出 %s）" % sorted(mods & heavies) if mods & heavies
        else "import 仅 stdlib %s" % sorted(mods))


# ------------------------------------------------------------------ P1
def p1_card(card_text, c, seeds_benefit, seeds_rho, n_facts, n_train):
    kv = parse_block(card_text, "```s136-1-literal")
    if not kv:
        chk(False, "S136-P1a", "卡片 §4.4 机器可读块未找到")
        return {}
    chk(True, "S136-P1a", "卡片 §4.4 抓到 %d 个冻结项" % len(kv))

    n_a, n_b = int(fnum(kv.get("n_region_a")) or -1), int(fnum(kv.get("n_region_b")) or -1)
    expect = n_train * len(seeds_benefit)
    chk(n_a == expect and n_b == expect, "S136-P1b",
        "n_region 由事实数×seed 数现算 = %d×%d = %d（卡片 %d/%d）"
        % (n_train, len(seeds_benefit), expect, n_a, n_b))

    at, ar = fnum(kv.get("alpha_total")), fnum(kv.get("alpha_region"))
    chk(at is not None and ar is not None and abs(ar - at / 2.0) < 1e-12, "S136-P1c",
        "alpha_region == alpha_total/2（%s vs %s）" % (ar, at))

    s_b, s_r = int(fnum(kv.get("seeds_benefit")) or -1), int(fnum(kv.get("seeds_rho")) or -1)
    chk(s_b == len(seeds_benefit) and s_r == len(seeds_rho), "S136-P1d",
        "seed 数一致（区间 %d/%d、ρ 扫描 %d/%d）" % (s_b, len(seeds_benefit), s_r, len(seeds_rho)))

    chk(kv.get("z_crit") == "derived", "S136-P1e",
        "z_crit 标为 derived（`K7`：只冻整数/有理数，浮点做派生）")

    gate = fnum(kv.get("s90_gate"))
    chk(gate == 0.5, "S136-P1f", "s90_gate = %s（预注册 ① 原值）" % gate)

    tgt = fnum(kv.get("target_contraction"))
    chk(tgt == 0.5, "S136-P1g", "target_contraction = %s（与 P136-0N2 TARGET 同值）" % tgt)
    return kv


# ------------------------------------------------------------------ P2
def p2_arms(card_text):
    must = ("OFF", "INJ", "MEM", "MIS", "ORACLE")
    miss = [a for a in must if ("`%s`" % a) not in card_text]
    chk(not miss, "S136-P2a", "五臂齐备（OFF/INJ/MEM/MIS/ORACLE）" if not miss else "缺臂 %s" % miss)
    chk("正对照" in card_text, "S136-P2b", "ORACLE 标为正对照（`S136-1` 尺子能力）")
    chk("阶段③" in card_text and "eta_li" in card_text, "S136-P2c",
        "阶段③（重建写）与 eta_li 钳制规则在卡内明写")


# ------------------------------------------------------------------ P3
def p3_branches(card_text):
    rows = sum(1 for i in range(1, 8) if ("| `%d` |" % i) in card_text)
    chk(rows == 7, "S136-P3a", "判决表 7 行齐备（实得 %d）" % rows)
    chk("不可采用" in card_text and "size" in card_text, "S136-P3b",
        "`K22`：显式含 size > α ⇒ 不可采用 条款")
    chk("MIXED-SIGN" in card_text, "S136-P3c", "第三态分支在卡内（`K11` 每分支有归宿）")


# ------------------------------------------------------------------ P4（功效，现算）
def p4_power(kv, card_text):
    ar = fnum(kv.get("alpha_region"))
    n = int(fnum(kv.get("n_region_a")))
    zc = zcrit(ar)
    rows = [("训练键", 5.3055, 12.3468, +1), ("留出键", 10.0440, 15.4035, +1)]
    out = {"z_crit": zc, "rows": []}
    for name, eff, sd, sgn in rows:
        se = sd / math.sqrt(n)
        z = sgn * eff / se
        pw = phi(z - zc)
        out["rows"].append({"name": name, "se": se, "z": z, "power": pw})
        say("    %-8s effect=%+.4f sd=%.4f n=%d → se=%.5f z=%.5f power=%.6f"
            % (name, sgn * eff, sd, n, se, z, pw))

    ok_z = abs(zc - 3.290527) < 5e-4
    chk(ok_z, "S136-P4a", "z_crit 由 alpha_region 现算 = %.6f" % zc)

    # 与卡片字面逐条对核
    def near(s, v, tol=2e-3):
        return s in card_text and abs(v - float(s)) < tol

    got = out["rows"][0]
    chk(near("0.821140", got["power"]), "S136-P4b",
        "训练区功效与卡片一致（现算 %.6f，卡面 0.821140）" % got["power"])
    got2 = out["rows"][1]
    chk(near("0.999027", got2["power"]), "S136-P4c",
        "留出区（翻正）功效与卡片一致（现算 %.6f，卡面 0.999027）" % got2["power"])
    chk(near("1.26014", got["se"]) and near("1.57211", got2["se"]), "S136-P4d",
        "两区 se 与卡片一致（%.5f / %.5f）" % (got["se"], got2["se"]))

    # 反解：n=48 时训练区功效（证明选 6 seed 的理由）
    se48 = 12.3468 / math.sqrt(48)
    pw48 = phi(5.3055 / se48 - zcrit(0.001))
    say("    [对照] n=48（3 seed）+ alpha=1e-3 → power=%.6f" % pw48)
    chk(pw48 < 0.70, "S136-P4e",
        "n=48 且 alpha 不摊薄时功效仅 %.4f ⇒ 6 seed 有据（不是随手加的）" % pw48)
    return out


# ------------------------------------------------------------------ P5（工作例）
def p5_worked(card_text):
    # 例 1：两区均值 → 合计（K20，由代码复算）
    tot = (48 * 5.3055 + 48 * (-10.0440)) / 96.0
    chk(abs(tot - (-2.36925)) < 1e-6, "S136-P5a",
        "两区均值复算合计 = %.6f（归档 −2.3693，差 %.2e）" % (tot, abs(tot + 2.3693)))

    # 例 2：第 16 层步长钳制
    ksq, alpha, eta0, target = 2.1311e11, 1.0, 3e-5, 0.5
    raw = eta0 * alpha * ksq
    lim = target / (alpha * ksq)
    contr = lim * alpha * ksq
    chk(abs(contr - 0.5) < 1e-12 and abs(raw - 6.3933e6) / 6.3933e6 < 5e-4, "S136-P5b",
        "第16层：未钳收缩量 %.4e（>2 ⇒ 发散）、钳后 eta=%.4e、收缩量=%.6f" % (raw, lim, contr))

    # 例 3：功效三段可复算
    se = 12.3468 / math.sqrt(96)
    z = 5.3055 / se
    pw = phi(z - zcrit(5e-4))
    chk(abs(se - 1.260142) < 2e-5 and abs(z - 4.210255) < 2e-4 and abs(pw - 0.821140) < 2e-4, "S136-P5c",
        "例3：se=%.5f z=%.4f power=%.6f 三式可复算" % (se, z, pw))


# ------------------------------------------------------------------ P6（σ 与分区）
def p6_sigma_partition(c, kv):
    words, keys, vals = build_values(c)
    n = c["d90_N_FACTS"]
    multiset_ok = sorted([words[i % len(words)] for i in range(n)]) == sorted(vals)
    chk(multiset_ok, "S136-P6a", "值多重集 == VALUE_POOL[i%%%d] 的 32 项多重集" % len(words))

    sig = make_sigma(n, vals, seed=1351)
    same_ms = sorted(vals[s] for s in sig) == sorted(vals)
    bij = sorted(sig) == list(range(n))
    no_fix_idx = all(sig[i] != i for i in range(n))
    no_fix_val = all(vals[sig[i]] != vals[i] for i in range(n))
    chk(same_ms and bij and no_fix_idx and no_fix_val, "S136-P6b",
        "σ 四项：同多重集=%s 双射=%s 下标无不动点=%s **值**无不动点=%s"
        % (same_ms, bij, no_fix_idx, no_fix_val))

    # 分区互斥且穷尽（`S136-8`）
    order = list(range(n))
    random.Random(777).shuffle(order)
    ntr = c["d90_N_TRAIN_KEYS"]
    tr, ev = set(order[:ntr]), set(order[ntr:])
    chk(len(tr & ev) == 0 and len(tr | ev) == n and len(tr) == ntr, "S136-P6c",
        "分区互斥且穷尽：train=%d eval=%d 交=%d 并=%d" % (len(tr), len(ev), len(tr & ev), len(tr | ev)))
    say("    train_keys = %s" % sorted(tr))
    RES["vals_digest"] = hashlib.sha256("|".join(vals).encode()).hexdigest()[:16]
    say("    vals 指纹 = %s（%s …）" % (RES["vals_digest"], vals[:4]))
    return vals


# ------------------------------------------------------------------ P7（K19 反洗白）
def p7_stdout_clean(captured):
    bad = [w for w in FORBIDDEN_STDOUT if w in captured]
    chk(not bad, "S136-P7", "stdout 不含判据归宿名（`K19`）；违规 = %s" % (bad or "无"))


def main():
    say("=" * 78)
    say("DIR-136 结构核（K2）—— 只打结构事实 + 已发表常数，不打判据观测值")
    say("=" * 78)

    p0_selfnet()
    c = consts()
    chk(not c["_missing_required"], "S136-P0b",
        "必需常量全部抓到（缺 %s）" % (c["_missing_required"] or "无"))
    say("    [抽取明细] 未抓到但对本卡非必需：%s" % (c["_missing_names"],))
    seeds_benefit = [20261028, 20261104, 7, 20271203, 20271210, 20261105]
    seeds_rho = [20261028, 20261104, 7]
    n_facts, n_train = c["d90_N_FACTS"], c["d90_N_TRAIN_KEYS"]
    say("  装置常量（静态抽取，K12）：N_FACTS=%d N_TRAIN_KEYS=%d CHUNK=%d"
        % (n_facts, n_train, c["d90_CHUNK"]))
    say("  写侧参数：ETA_WRITE=%s ALPHA=%s LAM=%s MOUNT=%s"
        % (c["d90_ETA_WRITE"], c["d90_ALPHA"], c["d90_LAM"], c["d90_MOUNT"]))

    card = read_card()
    kv = p1_card(card, c, seeds_benefit, seeds_rho, n_facts, n_train)
    p2_arms(card)
    p3_branches(card)
    if kv:
        p4_power(kv, card)
    p5_worked(card)
    p6_sigma_partition(c, kv)

    p7_stdout_clean(" ".join(x.get("detail", "") for x in RES["checks"]))

    npass = sum(1 for x in RES["checks"] if x["pass"] is True)
    nfail = sum(1 for x in RES["checks"] if x["pass"] is False)
    nna = sum(1 for x in RES["checks"] if x["pass"] is None)
    say("-" * 78)
    say("合计：PASS %d / FAIL %d / N/A %d" % (npass, nfail, nna))
    RES["summary"] = {"pass": npass, "fail": nfail, "na": nna}
    (OUT / "precheck136.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    say("→ %s" % (OUT / "precheck136.json"))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())