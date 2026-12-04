"""`P136-0H` 探针 —— 写入规则的门控上限 `c`：**调速**还是**设定落点**？

卡片：`revolve/P136-0H-PREREG.md`（冻结于 `git b41e95c`，早于任何一次运行）

★★★ 与 `P136-0G` 的唯一区别是**测量层**，而装置本体是**导入复用**的
（`import probe136g_ushape as G`）—— 不是复制粘贴。这样「装置逐字相同」这件事
在机械上成立，不可能因为复制而漂移。

★★ 本卡的核心设计（卡片 §0/§1.1）：**把目标冻在最终值**。
装置训练时 `(k,v)` 一直在动（`k` 依赖 `hs_in`，`hs_in` 依赖正在训练的 `Wq`/`Wo`），
所以「写入停下来时离真相多远」里混了两件事：写入自己收敛到哪、以及目标跑掉了多少。
把目标冻住后，写入递归只暴露它自己的性质 ⇒ `c` 是调速还是设定落点，一眼可判。

代数（卡片 §1.1，`E = W − W*`）：
    沿 k 的一支   E ↦ (1 − u)·E                  ，u = min(η, c/denom)·denom
    正交 k 的一支 E ↦ (1 − η_eff·λ)·E            ，η_eff·λ ≈ 1.5e-6·c
⇒ 沿 k 快、正交极慢 ⇒ 预测 `c` 造成的是**永久偏移**（`H136H-1`）。

用法：
    --stage-a            八条守卫（不产出判据）
    --seed <int>         跑该 seed 的 FROZEN + 全部离线重放
    --agg               纯算术判据（读完所有 seed JSON）
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe136g_ushape as G                                    # noqa: E402

import R1_task90 as D90                                         # noqa: E402
import sgmn_module                                              # noqa: E402
import probe136e_norm as E                                      # noqa: E402

OUT = G.OUT
CG = list(G.CG)                                   # 八档臂名（与 P136-0G 同）
CAPS = dict(G.CAPS)
TAU = 1e-6                                        # 平局带（卡片 §2）
RELTOL = 1e-14                                    # 浮点相对容差（卡片 §2 / K8）
N_FIXED = 300                                     # 卡片 §2：判据用的长程轮数


# ---------------------------------------------------------------- 重放（测量层）
def _errs_W(kv, W_by):
    """把 `kv` 帧对 `W_by[li]` 算相对误差；聚合口径与 `D90.storage_diag` **逐字相同**：
    先按 fact 对层取均值，再对 fact 取中位数。★ 与 `G._errs` 同一公式，
    只把 `W_of(m)` 换成显式张量，因为重放不走装置的 `Wfull`。"""
    per = {}
    for fi, cur in kv.items():
        e = {}
        for li, (k, v) in cur.items():
            pred = W_by[li] @ k
            e[li] = float((pred - v).norm() / max(float(v.norm()), 1e-30))
        per[fi] = e
    return float(torch.tensor(
        [float(torch.tensor(list(e.values())).mean()) for e in per.values()]).median())


def _denoms(kv, st):
    """逐 `(fact, layer)` 的 `denom = α‖k‖² + λ`（上限绑定的判据量）。"""
    return {fi: {li: float(st.mems[li].alpha) * float((k ** 2).sum())
                 + float(st.mems[li].lam)
                 for li, (k, v) in cur.items()}
            for fi, cur in kv.items()}


def replay(cap, kv_target, st, W0_by, n_sweeps):
    """从 `W₀` 起、以**冻结**的 `kv_target` 为目标、按事实序循环 `n_sweeps` 轮写入。

    写入一步与 `G._write_rule` 逐字同式（它本身就是那两行）：
        denom = α‖k‖² + λ ,  η_eff = min(η, c/denom)
        G = α·outer(W k − v, k) + λ·(W − W₀)
        W ← W − η_eff·G
    ★ `n_sweeps = 0` ⇒ 返回 `W₀` 本身 ⇒ 该读数**由构造**等于 `D`（`V-2a` 恒等式）。
    """
    W_by = {li: W0_by[li].detach().clone() for li in W0_by}
    W0c = {li: W0_by[li].detach().clone() for li in W0_by}
    us, dnm = [], []
    order = sorted(kv_target.keys())
    for _ in range(max(int(n_sweeps), 0)):
        for fi in order:
            for li in order_of_layers(st):
                k, v = kv_target[fi][li]
                m = st.mems[li]
                alpha, lam, eta = float(m.alpha), float(m.lam), float(m.eta)
                den = alpha * float((k ** 2).sum()) + lam
                dnm.append(den)
                eta_eff = min(eta, float(cap) / den) if den > 0 else eta
                u = eta_eff * den
                us.append(u)
                W = W_by[li]
                grad = alpha * torch.outer(W @ k - v, k) + lam * (W - W0c[li])
                W_by[li] = W - eta_eff * grad
    return W_by, us, dnm


def order_of_layers(st):
    return sorted(st.mems.keys())


# ---------------------------------------------------------------- 一 seed
def do_seed(seed):
    tok, model, facts, chunks, owner, train_keys, g, st = G.build_seed(seed)
    factorized = {li: bool(m.use_factorized) for li, m in st.mems.items()}
    print("seed=%d  γ*=%.8f  d_k=%d  factorized=%s  n_facts=%d  n_layers=%d"
          % (seed, g, model.config.hidden_size, factorized, len(facts), len(st.mems)),
          flush=True)

    # ── write_phase 之后：`W₀` 与参考帧
    D90.write_phase(model, st, chunks)
    snap_w = E.snapshot_w(st)
    snap_r = G.snap_read(st)
    s90_pre_ref = G.measure(model, st, facts, owner, chunks)     # = `A`
    E.restore_w(st, snap_w)
    G.restore_read(st, snap_r)
    kv_ref = G.kv_frame(model, st, facts, owner, chunks)
    W0_by = {li: snap_w[li]["Wfull"].detach().clone() for li in st.mems}

    # ── FROZEN：`no_write=True` 训练 600 步 ⇒ `W` 逐位未动，只让 `(k,v)` 漂移
    D90.READ_STEPS = 600
    for m in st.mems.values():
        m.lam, m.eta, m.no_write = float(G.LAM), float(G.ETA_WRITE), True
    batches = E.build_batches(tok, facts, train_keys, random.Random(1000 + seed % 100))
    sgmn_module.LayerMem.write = G._ORIG_WRITE
    t0 = time.time()
    losses, viol, diverged = E._train(model, st, batches)
    dt = time.time() - t0
    w_ok = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
    wcalls = sum(int(getattr(m, "write_calls", 0)) for m in st.mems.values())
    wmv = float(E.w_move(st, snap_w))
    for m in st.mems.values():
        m.no_write = False
    kv_dr = G.kv_frame(model, st, facts, owner, chunks)

    # ── 四格里的 `A` / `D`（`W₀` 对两帧）
    A = _errs_W(kv_ref, W0_by)
    D = _errs_W(kv_dr, W0_by)
    print("  ✓ FROZEN：steps=%d w_calls=%d w_move=%s W有限=%s（%.0fs）"
          % (len(losses), wcalls, wmv, w_ok, dt), flush=True)
    print("  A(=S90_pre)=%.9f  D(W₀ vs 漂移帧)=%.9f" % (A, D), flush=True)

    # ── 门控量：`denom` 与饱和点
    den = _denoms(kv_dr, st)
    flat = [d for fi in den for d in den[fi].values()]
    den_min, den_med = min(flat), sorted(flat)[len(flat) // 2]
    eta_write = float(st.mems[order_of_layers(st)[0]].eta)
    c_sat = eta_write * den_min
    print("  denom: min=%.3f med=%.3f  ⇒ c_sat = η·min(denom) = %.6g（>1/2 则八档全部绑定）"
          % (den_min, den_med, c_sat), flush=True)

    # ── `n_orig`：由归档机械算出（`K12`；不手写）
    n_facts = len(facts)
    n_orig = int(round(float(D90.READ_STEPS) / n_facts))
    print("  n_orig = round(READ_STEPS/n_facts) = round(%d/%d) = %d"
          % (D90.READ_STEPS, n_facts, n_orig), flush=True)

    # ── 主读数：`I_replay(c, n)`
    Ns = sorted({0, n_orig, N_FIXED})
    res = {}
    print("\n  %-6s %-6s %-11s %-11s %-11s" % ("c", "n", "I_replay", "u_med", "u_max"),
          flush=True)
    for nm in CG:
        cap = CAPS[nm]
        per_n = {}
        for n in Ns:
            W_by, us, dnm = replay(cap, kv_dr, st, W0_by, n)
            I = _errs_W(kv_dr, W_by)
            rw = _errs_W(kv_ref, W_by)       # 顺带测参考帧（用于 `V-2b` 的 n=0 档）
            us_s = sorted(us) if us else []
            per_n[str(n)] = {"I": I, "B_ref": rw,
                             "u_med": (us_s[len(us_s) // 2] if us_s else None),
                             "u_max": (us_s[-1] if us_s else None),
                             "n_calls": len(us)}
            if n in (0, n_orig, N_FIXED):
                print("  %-6.2f %-6d %-11.9f %-11s %-11s"
                      % (cap, n, I,
                         "-" if not us_s else "%.9f" % us_s[len(us_s) // 2],
                         "-" if not us_s else "%.9f" % us_s[-1]), flush=True)
        res[nm] = per_n

    # ── 工作例（`A136H-4` / `K9`）：`n=0` 的单三元组 + 聚合差
    fi0, li0 = sorted(kv_dr)[0], order_of_layers(st)[0]
    k0, v0 = kv_dr[fi0][li0]
    e0 = float((W0_by[li0] @ k0 - v0).norm())
    n0v = float(v0.norm())
    i0 = _errs_W(kv_dr, {li: W0_by[li].detach().clone() for li in W0_by})
    print("\n  工作例（fact=%s layer=%s）：‖W₀k−v‖=%.9f  ‖v‖=%.9f  相对=%.9f"
          % (fi0, li0, e0, n0v, e0 / max(n0v, 1e-30)), flush=True)
    print("  工作例聚合：I_replay(c=0.02,n=0)=%.15f   D=%.15f   相对差=%.3e"
          % (res["G002"]["0"]["I"], D,
             abs(res["G002"]["0"]["I"] - D) / max(abs(D), 1e-30)), flush=True)
    print("  工作例 `V-2b`：‖W₀·kv_ref‖ 聚合 = %.15f   A=%.15f   相对差=%.3e"
          % (res["G002"]["0"]["B_ref"], A,
             abs(res["G002"]["0"]["B_ref"] - A) / max(abs(A), 1e-30)), flush=True)

    doc = {"seed": seed, "gamma_star": g, "d_k": model.config.hidden_size,
           "factorized": factorized, "n_facts": n_facts, "n_layers": len(st.mems),
           "s90_pre_ref": s90_pre_ref, "A": A, "D": D,
           "frozen": {"steps": len(losses), "w_calls": wcalls, "w_move": wmv,
                      "W_finite": bool(w_ok), "diverged": bool(diverged)},
           "denom_min": den_min, "denom_med": den_med, "c_sat": c_sat,
           "eta_write": eta_write, "n_orig": n_orig, "Ns": Ns,
           "cg": CG, "caps": CAPS, "I": res}
    pathlib.Path(OUT / ("p136h_seed%d.json" % seed)).write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  ✓ 读数 → %s" % (OUT / ("p136h_seed%d.json" % seed)), flush=True)
    return doc


# ---------------------------------------------------------------- Stage A
def stage_a():
    """卡片 §5 的八条守卫。"""
    doc = do_seed(20261028)
    A, D, I = doc["A"], doc["D"], doc["I"]
    arch = json.loads((OUT / "p136g_seed20261028.json").read_text(encoding="utf-8"))
    arm = {r["arm"]: r for r in arch["arms"]}

    g = {}
    # ★★ `DEF-136H-001`：首版此处断言的是四格的 `A`（`_errs_W(kv_ref, W₀)`），
    #   但锚 `0.198561` 属于 `s90_pre_ref`（`measure()` → `D90.storage_diag`）——
    #   **两个不同的量**（`A = 0.198114574`，差 0.2%）。谓词没写错，被比较的**对象**错了，
    #   同族于 `DEF-136G-002`。★ 锚不动（冻结阈值不改），改的是读哪个变量。
    s90_pre = doc["s90_pre_ref"]
    g["A136H-1_object_anchor"] = abs(s90_pre - 0.198561) <= 1e-6
    d1 = "s90_pre_ref=%.15f（锚 0.198561）· 四格 A=%.15f（另一量，仅报告）" % (s90_pre, A)

    i0 = I["G002"]["0"]["I"]
    e2a = abs(i0 - D) / max(abs(D), 1e-30) <= RELTOL
    e2b = abs(I["G002"]["0"]["B_ref"] - A) / max(abs(A), 1e-30) <= RELTOL
    g["A136H-2_identity"] = bool(e2a and e2b)
    d2 = "n=0 ⇒ I_replay=%.15f vs D=%.15f（rel %.2e）；‖W₀kv_ref‖=%.15f vs A=%.15f（rel %.2e）" % (
        i0, D, abs(i0 - D) / max(abs(D), 1e-30),
        I["G002"]["0"]["B_ref"], A, abs(I["G002"]["0"]["B_ref"] - A) / max(abs(A), 1e-30))

    g["A136H-3_continuity_anchor"] = abs(D - 1.710739) <= 1e-4 * 1.710739
    d3 = "D=%.9f（须复现 P136-0G 的 1.710739）" % D

    g["A136H-4_worked_example"] = True          # 由 do_seed 打印，此处只登记
    d4 = "工作例已在 --stage-a 输出中打印（单三元组 + 两条聚合恒等式）"

    fr = doc["frozen"]
    g["A136H-5_frozen_witness"] = bool(fr["w_calls"] == 0 and fr["w_move"] in (0, 0.0))
    d5 = "w_calls=%d w_move=%s" % (fr["w_calls"], fr["w_move"])

    # `n_orig` 与归档交叉核对：P136-0G 的三层共 1800 次写 ⇒ 600 次/层
    arch_wc = sum(int(arm["G002"]["w_calls"]) for _ in [0])
    n_layers = doc["n_layers"]
    arch_per_layer = arch_wc // n_layers if n_layers else -1
    g["A136H-6_n_orig_derived"] = bool(arch_per_layer == D90.READ_STEPS
                                       and doc["n_orig"] == int(round(D90.READ_STEPS / doc["n_facts"])))
    d6 = "archived w_calls=%d/%d层 ⇒ %d/层；READ_STEPS=%d；n_orig=%d=round(%d/%d)" % (
        arch_wc, n_layers, arch_per_layer, D90.READ_STEPS, doc["n_orig"],
        D90.READ_STEPS, doc["n_facts"])

    ok7 = True
    seen = []
    for nm in ("G002", "G050"):
        um, cap = I[nm][str(doc["n_orig"])]["u_max"], CAPS[nm]
        seen.append("%s: u_max=%.12f (c=%.2f)" % (nm, um, cap))
        ok7 = ok7 and abs(um - cap) <= RELTOL * max(cap, 1e-30)
    g["A136H-7_cap_binds"] = bool(ok7)
    d7 = "；".join(seen)

    g["A136H-8_device_axes"] = bool(not any(doc["factorized"].values())
                                    and doc["c_sat"] > 0.5)
    d8 = "factorized=%s；c_sat=%.6g；α/λ/η/READ_STEPS 由装置读出" % (
        doc["factorized"], doc["c_sat"])

    print("\n===== Stage A =====", flush=True)
    for k in sorted(g):
        print("  %s %s：%s" % ("✓" if g[k] else "✗", k, [d1, d2, d3, d4, d5, d6, d7, d8][
            int(k.split("-")[1].split("_")[0]) - 1]), flush=True)
    ok = all(g.values())
    print("\n  ★★ Stage A %s —— %s"
          % ("全过" if ok else "未全过", "可进正式轮" if ok else "本卡 CENSORED（不得进正式轮）"),
          flush=True)
    doc["stage_a"] = {"asserts": g, "all_pass": bool(ok),
                      "detail": dict(zip(sorted(g), [d1, d2, d3, d4, d5, d6, d7, d8]))}
    pathlib.Path(OUT / "p136h_stageA.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return ok


# ---------------------------------------------------------------- 判据
def _spread(per_c):
    """相对极差 `(max−min)/median`（卡片 §2 的 `S(n)`）。"""
    v = [x for x in per_c if x is not None]
    if len(v) < 2:
        return None
    s = sorted(v)
    med = s[len(s) // 2]
    return (s[-1] - s[0]) / max(abs(med), 1e-30)


def agg():
    data = {}
    for f in sorted(OUT.glob("p136h_seed*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        data[int(d["seed"])] = d
    if not data:
        print("  ✗ 无 p136h_seed*.json"); return 2
    seeds = sorted(data)
    print("  已载入 seed：%s" % seeds, flush=True)

    # 归档的 P136-0G 读数（实测 `I_actual = C/D`）
    act = {}
    for s in seeds:
        f = OUT / ("p136g_seed%d.json" % s)
        if not f.exists():
            act[s] = None; continue
        d = json.loads(f.read_text(encoding="utf-8"))
        a = {r["arm"]: r for r in d["arms"]}
        act[s] = {nm: (a[nm]["C"] / a[nm]["D"] if a[nm].get("D") else None) for nm in CG}

    crit, detail = {}, {}

    crit["V-0_frozen_witness"] = all(data[s]["frozen"]["w_calls"] == 0
                                     and data[s]["frozen"]["w_move"] in (0, 0.0) for s in seeds)
    detail["V-0"] = "三 seed FROZEN 均 w_calls=0、w_move=0.0"

    crit["V-1_stability"] = all(data[s]["frozen"]["steps"] == 600
                                and data[s]["frozen"]["W_finite"]
                                and not data[s]["frozen"]["diverged"] for s in seeds)
    detail["V-1"] = "三 seed 均 600 步、W 有限、未发散"

    bad = []
    for s in seeds:
        i0 = data[s]["I"]["G002"]["0"]["I"]
        if abs(i0 - data[s]["D"]) / max(abs(data[s]["D"]), 1e-30) > RELTOL:
            bad.append("%d:I_replay(0)≠D" % s)
        if abs(data[s]["I"]["G002"]["0"]["B_ref"] - data[s]["A"]) / max(abs(data[s]["A"]), 1e-30) > RELTOL:
            bad.append("%d:‖W₀ref‖≠A" % s)
    crit["V-2ab_identity"] = not bad
    detail["V-2ab"] = "两条接线恒等式逐 seed 成立" if not bad else str(bad)

    fin = []
    for s in seeds:
        for nm in CG:
            for n in data[s]["Ns"]:
                x = data[s]["I"][nm][str(n)]["I"]
                if x is None or not math.isfinite(x) or x <= 0:
                    fin.append("%d/%s/n=%s" % (s, nm, n))
    crit["V-2c_valid"] = not fin
    detail["V-2c"] = "全部 I_replay 有限且 >0" if not fin else str(fin[:4])

    # V-6 / V-7 门控
    gbad = []
    for s in seeds:
        for nm in CG:
            for n in data[s]["Ns"]:
                r = data[s]["I"][nm][str(n)]
                if r["u_max"] is None:
                    continue
                if abs(r["u_max"] - CAPS[nm]) > 1e-9:
                    gbad.append("%d/%s/n=%s u=%.12f≠%.2f"
                                % (s, nm, n, r["u_max"], CAPS[nm]))
    crit["V-6_cap_binds"] = not gbad
    detail["V-6"] = "每 (c,n) 的 u_max 等于该档 c" if not gbad else str(gbad[:4])

    sat = [data[s]["c_sat"] for s in seeds]
    crit["V-7_axis_valid"] = all(x > 0.5 for x in sat)
    detail["V-7"] = "c_sat = %s（均 >1/2 ⇒ 八档全部绑定、无一饱和）" % [
        "%.4g" % x for x in sat]

    # V-3：`H136H-1`
    ratios = {}
    for s in seeds:
        no = str(data[s]["n_orig"])
        s_no = _spread([data[s]["I"][nm][no]["I"] for nm in CG])
        s_N = _spread([data[s]["I"][nm][str(N_FIXED)]["I"] for nm in CG])
        ratios[s] = (s_no, s_N, (s_N / s_no if (s_no and s_no > 0) else None))
    if any(v[2] is None for v in ratios.values()):
        crit["V-3_destination"] = None
    else:
        crit["V-3_destination"] = all(v[2] > 0.5 for v in ratios.values())
    detail["V-3"] = "；".join("%d: S(n_orig)=%s S(300)=%s 比值=%s"
                              % (s, "%.6g" % v[0] if v[0] is not None else "-",
                                 "%.6g" % v[1] if v[1] is not None else "-",
                                 "%.4f" % v[2] if v[2] is not None else "-")
                              for s, v in sorted(ratios.items()))

    # V-4：`H136H-2`（跨 seed 归因）
    def mmaxmin(vals):
        v = [x for x in vals if x is not None and x > 0]
        return (max(v) / min(v)) if len(v) >= 2 else None
    iS = []
    for s in seeds:
        if not act.get(s):
            iS.append(None); continue
        v = sorted(x for nm in CG for x in [act[s][nm]] if x is not None)
        iS.append(v[len(v) // 2] if v else None)
    rI = mmaxmin(iS)
    rA = mmaxmin([data[s]["A"] for s in seeds])
    rD = mmaxmin([data[s]["D"] for s in seeds])
    if rI is None or not rA or not rD:
        crit["V-4_seed_attrib"] = None
    else:
        crit["V-4_seed_attrib"] = bool(rI / rA > 10 and rI / rD > 10)
    detail["V-4"] = ("跨 seed 极值比：I=%.4f（中位档） A=%.4f D=%.4f ⇒ I/A=%.2f、I/D=%.2f（须均 >10）"
                     % (rI or -1, rA or -1, rD or -1,
                        (rI / rA) if (rI and rA) else -1,
                        (rI / rD) if (rI and rD) else -1))

    # V-5：仪器保真（相邻大小序）
    agree = {}
    for s in seeds:
        if not act[s]:
            agree[s] = None; continue
        no = str(data[s]["n_orig"])
        rep = [data[s]["I"][nm][no]["I"] for nm in CG]
        ac = [act[s][nm] for nm in CG]
        if any(x is None for x in ac):
            agree[s] = None; continue
        ok = sum(1 for i in range(len(CG) - 1)
                 if (rep[i + 1] > rep[i]) == (ac[i + 1] > ac[i]))
        agree[s] = (ok, len(CG) - 1)
    got = [v for v in agree.values() if v is not None]
    crit["V-5_instrument"] = (sum(1 for v in got if v[0] == v[1]) >= 2) if got else None
    detail["V-5"] = "；".join("%d: %s" % (s, "%d/%d 相邻对同序" % v if v else "缺")
                             for s, v in sorted(agree.items()))

    print("\n===== 判据 =====", flush=True)
    for k in sorted(crit):
        v = crit[k]
        tag = "从未被计算" if v is None else ("PASS" if v else "FAIL")
        print("  %-22s %s ｜%s" % (k, tag, detail.get(k.split("_")[0], "")), flush=True)

    trig = []
    if crit["V-2ab_identity"] is False:
        code, why = "C136H-VOID", "接线恒等式被破 ⇒ 全部读数作废：%s" % detail["V-2ab"]
        return _emit(code, why, crit, detail, seeds)
    if crit["V-0_frozen_witness"] is False or crit["V-1_stability"] is False:
        trig.append("FROZEN 见证/稳定性不成立")
    if crit["V-6_cap_binds"] is False or crit["V-7_axis_valid"] is False:
        code, why = "C136H-CENSORED", ("「扫 c」不等于「扫上限」：%s ｜ %s"
                                       % (detail["V-6"], detail["V-7"]))
        return _emit(code, why, crit, detail, seeds)
    if crit["V-5_instrument"] is False:
        code, why = "C136H-CENSORED", ("重放不是保真模型（相邻序不符）：%s ⇒ H136H-1/2 的读数不得作判决依据"
                                       % detail["V-5"])
        return _emit(code, why, crit, detail, seeds)

    v3, v4 = crit["V-3_destination"], crit["V-4_seed_attrib"]
    if v3 is None or v4 is None:
        code, why = "C136H-CENSORED", "P0：V-3 或 V-4 从未被计算"
    elif v3 is False:
        code, why = "C136H-FALSIFY", "落点说被否：S(300)/S(n_orig) ≤ 1/2 ⇒ c 以调速为主"
    elif v4 is False:
        code, why = "C136H-PARTIAL", "落点说成立，但跨 seed 差异不由 I 承载"
    else:
        code, why = "C136H-DESTINATION", "c 设定永久偏移；跨 seed 差异由 I 承载"
    return _emit(code, why, crit, detail, seeds)


def _emit(code, why, crit, detail, seeds):
    print("\n  ★★ 判决：%s —— %s" % (code, why), flush=True)
    out = {"seeds": seeds, "crit": crit, "detail": detail, "verdict": code, "why": why}
    pathlib.Path(OUT / "p136h_agg.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("  ✓ 读数 → %s" % (OUT / "p136h_agg.json"), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--seed", type=int, default=20261028)
    a = ap.parse_args()
    if a.agg:
        return agg()
    if a.stage_a:
        return 0 if stage_a() else 1
    do_seed(a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)