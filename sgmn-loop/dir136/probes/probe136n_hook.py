"""`P136-0M-hook` —— 定位 `ensure()` 装置里那个 `[896,896]`、版本 `7832` 的长寿命张量。

★ 问题（`revolve/P136-0M-STAGE-A-ANOMALY.md` §2）：正式装置上 `_micro_train` 抛
  `RuntimeError: ... [torch.cuda.FloatTensor [896, 896]] is at version 7832; expected 7831`
  而 **(a)** 因子支路自己的栈 `Wfull is None`、**(b)** 写关（`w_calls` 增量 0）也抛同一个错。
  ⇒ 该张量与写通道无关，也不属于我们的栈。

★ 本探针**只做普查 + 异常定位**，不改任何生产代码、不产证据行、不看任何判据读数
  （同 `A136M-8` 的答案无关纪律）。

★ 关键事实：`SGMNStack(model, MOUNT, d, d, R, ...)` 里 `d_k = d_v = d = 896`
  ⇒ **`W0` 本身就是 `[896,896]`**；而 Qwen 0.5B 的 `q/k/v/o_proj` 权重**也是** `[896,896]`
  ⇒ 单看 shape 无法定身份，必须逐 `id` 归属。

用法：
    python probe136n_hook.py --census        # 普查（含 ensure，需 gamma_star，~5-6 min）
    python probe136n_hook.py --anomaly       # 同上，且用 set_detect_anomaly 抓抛错算子
"""
import argparse
import gc
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch                                                    # noqa: E402

import probe136m_factorized as M                                # noqa: E402  ← 导入即施加三个派生点

E, D90, L = M.E, M.D90, M.L
G = L.G                                                          # `G` 在 probe136l 里
SEEDS = M.SEEDS


# --------------------------------------------------------------------- 归属表
def _stack_tensor_ids(st):
    """把我们**自己**这个栈里所有张量登记成 {id: 名字}。"""
    own = {}
    for li, m in st.mems.items():
        for attr in ("Pk", "Pv", "W0", "U", "V", "Wfull", "Wq", "Wo", "gamma"):
            t = getattr(m, attr, None)
            if isinstance(t, torch.Tensor):
                own[id(t)] = "mems[%d].%s" % (li, attr)
        if isinstance(getattr(m, "prev_hs", None), torch.Tensor):
            own[id(m.prev_hs)] = "mems[%d].prev_hs" % li
    return own


def _model_param_ids(model):
    own = {}
    for nm, p in model.named_parameters():
        own[id(p)] = "model." + nm
    return own


# --------------------------------------------------------------------- 普查
def census(model, st, tag):
    print("=" * 78, flush=True)
    print("  CENSUS · %s" % tag, flush=True)
    print("=" * 78, flush=True)

    # ---- ① 模型上挂着的钩子（期望 3 层 × 2 = 6）
    per, tot_pre, tot_fwd = [], 0, 0
    for nm, mod in model.named_modules():
        np_ = len(getattr(mod, "_forward_pre_hooks", {}) or {})
        nf = len(getattr(mod, "_forward_hooks", {}) or {})
        if np_ or nf:
            per.append((nm, np_, nf))
            tot_pre += np_
            tot_fwd += nf
    print("  ① 钩子：有钩子的模块 %d 个 · pre=%d · fwd=%d · **合计=%d**（期望 6）"
          % (len(per), tot_pre, tot_fwd, tot_pre + tot_fwd), flush=True)
    for nm, a, b in per[:14]:
        print("        %-64s pre=%d fwd=%d" % (nm, a, b), flush=True)

    # ---- ② 存活的 SGMNStack 实例（期望 1）
    stacks = [o for o in gc.get_objects() if type(o).__name__ == "SGMNStack"]
    print("  ② ★ 存活 `SGMNStack` 实例 = **%d**（期望 1）" % len(stacks), flush=True)
    for s in stacks:
        try:
            print("        id=%s layers=%s handles=%d use_fac=%s Wfull=%s"
                  % (id(s), sorted(s.mems.keys()), len(getattr(s, "_handles", [])),
                     {li: m.use_factorized for li, m in s.mems.items()},
                     {li: (None if m.Wfull is None else tuple(m.Wfull.shape))
                      for li, m in s.mems.items()}), flush=True)
        except Exception as e:                                   # noqa: BLE001
            print("        (该实例不可读：%s)" % e, flush=True)

    own = _stack_tensor_ids(st)
    own.update(_model_param_ids(model))

    # ---- ③ 全堆里 shape==(896,896) 的张量，带 _version 与归属
    rows = []
    for o in gc.get_objects():
        if not isinstance(o, torch.Tensor):
            continue
        if tuple(o.shape) != (896, 896):
            continue
        try:
            v = int(o._version)
        except Exception:                                        # noqa: BLE001
            v = -1
        rows.append((v, id(o), own.get(id(o), "**非本方**"), o.is_leaf,
                     bool(o.requires_grad)))
    rows.sort(reverse=True)
    print("  ③ shape==(896,896) 的存活张量 = **%d** 个" % len(rows), flush=True)
    for v, oid, who, leaf, rg in rows[:16]:
        print("        _version=%-6d id=%-14d leaf=%-5s rg=%-5s  %s"
              % (v, oid, leaf, rg, who), flush=True)

    # ---- ④ 我们自己栈里每个张量的版本号
    print("  ④ 本方栈内张量版本：", flush=True)
    for li, m in st.mems.items():
        bits = []
        for attr in ("W0", "U", "V", "Wfull", "Wq", "Wo", "Pk", "Pv"):
            t = getattr(m, attr, None)
            if isinstance(t, torch.Tensor):
                bits.append("%s=%d" % (attr, int(t._version)))
        print("        layer %-3d %s" % (li, " ".join(bits)), flush=True)

    # ---- ⑤ 基座参数里有没有被改过的（版本 > 0）
    dirty = [(nm, int(p._version)) for nm, p in model.named_parameters()
             if tuple(p.shape) == (896, 896) and int(p._version) > 0]
    print("  ⑤ 基座 [896,896] 参数中 `_version>0` 的 = **%d** 个%s"
          % (len(dirty), "" if not dirty else "  " + str(dirty[:6])), flush=True)
    return {"n_hooks": tot_pre + tot_fwd, "n_stacks": len(stacks),
            "n_896": len(rows), "dirty_base": len(dirty),
            "big_versions": [(v, who) for v, _, who, _, _ in rows[:6]]}


# --------------------------------------------------------------------- 异常定位
def run_anomaly(seed):
    tok, model, facts, chunks, owner, g, st = L.BASE[seed]
    keys = list(L.TRAIN_KEYS[seed])
    print("  γ* = %.8f" % g, flush=True)
    E.restore_w(st, L.SNAP[seed]["w"])
    G.restore_read(st, L.SNAP[seed]["r"])
    for m in st.mems.values():
        m.no_write = False

    import random
    rng = random.Random(1000 + seed % 100)
    f0 = facts[keys[0]]
    others = [gg["val"] for j, gg in enumerate(facts) if j != keys[0] and gg["val"] != f0["val"]]
    distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
    cands = [f0["val"]] + distr
    rng.shuffle(cands)
    ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
    P = len(f0["prompt_ids"])
    seq = torch.tensor([f0["prompt_ids"] + [c] for c in ids], dtype=torch.long, device=D90.DEV)
    tgt = cands.index(f0["val"])

    opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
    print("  ★ 开 set_detect_anomaly(True)，跑 1 步，抓抛错算子全栈", flush=True)
    torch.autograd.set_detect_anomaly(True)
    try:
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        loss = torch.nn.functional.cross_entropy(
            pick, torch.tensor([tgt], device=D90.DEV))
        loss.backward()
        print("  ★★ backward 通过 —— 该 seed 下未复现", flush=True)
        return 0
    except Exception:                                            # noqa: BLE001
        print("  ★★★ 抛错，完整 traceback：", flush=True)
        traceback.print_exc()
        return 1
    finally:
        torch.autograd.set_detect_anomaly(False)


# --------------------------------------------------- ★ 毒化假说（纯 torch，1 秒）
def synthetic_poison():
    """★★★ 假说：**一次抛错的 `backward()` 会把 autograd 引擎留在脏状态**，
    使**之后完全无关的干净 `backward()`** 也抛「inplace 版本」错。

    若成立 ⇒ Stage A 的因果链是：`A136M-0` **故意**让非因子支路的 `backward` 抛错（那是
    它的正读），**之后**的 `A136M-1`/`A136M-5` 所报的 `[896,896] is at version 7832` 是
    **毒化的伪读**，不是真阻塞 —— 与本 cycle 普查「根本不存在 version 7832 的张量」吻合。
    """
    dev = D90.DEV
    print("  [arm0] 先制造一次**注定失败**的 backward", flush=True)
    a = torch.randn(4, 4, device=dev, requires_grad=True)
    # ★★ 两次踩同一个坑：`a @ x` 与 `a * x`（x 不需 grad）都**只保存 x** 就能算出 grad_a，
    #    故 copy_(a) 不触发版本检查。必须让 backward **真的需要 a**：`a * a` ⇒ grad = 2a。
    y = (a * a).sum()
    with torch.no_grad():
        a.copy_(a + 1.0)                       # a 被原地改 ⇒ backward 必抛版本错
    try:
        y.backward()
        print("       ✗ 未抛错 —— 夹具没造出来", flush=True)
    except RuntimeError as e:
        print("       ✓ 如期抛错：%s" % str(e)[:90], flush=True)

    print("  [arm0] 再做一次**完全无关、绝对干净**的 backward", flush=True)
    p = torch.randn(8, 8, device=dev, requires_grad=True)
    try:
        (p * p).sum().backward()
        print("       ★ 干净 backward **通过** ⇒ 毒化假说不成立", flush=True)
        return False
    except RuntimeError as e:
        print("       ★★★ 干净 backward **也抛错** ⇒ **毒化确认**：%s"
              % str(e)[:150], flush=True)
        return True


# --------------------------------------------------- ★ 毒化假说（真装置）
def poison_real():
    """同一假说，在**真装置**上：先跑 `worked_example()`（它故意让非因子支路 backward 抛错），
    再让因子支路的写开训练走一步。"""
    tok, model, facts, chunks, owner, train_keys = E.build()
    st = M.make_stack_fac(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    D90.write_phase(model, st, chunks)

    def one_step(tag):
        import random as _r
        rng = _r.Random(1000 + SEEDS[0] % 100)
        keys = list(train_keys)
        f0 = facts[keys[0]]
        others = [gg["val"] for j, gg in enumerate(facts)
                  if j != keys[0] and gg["val"] != f0["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f0["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        P = len(f0["prompt_ids"])
        seq = torch.tensor([f0["prompt_ids"] + [c] for c in ids],
                           dtype=torch.long, device=D90.DEV)
        tgt = cands.index(f0["val"])
        opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        loss = torch.nn.functional.cross_entropy(
            pick, torch.tensor([tgt], device=D90.DEV))
        wc = {li: m.write_calls for li, m in st.mems.items()}
        try:
            loss.backward()
            print("       %s backward **通过**  w_calls=%s" % (tag, wc), flush=True)
            return False
        except RuntimeError as e:
            print("       %s backward **抛错**  w_calls=%s  msg=%s"
                  % (tag, wc, str(e)[:150]), flush=True)
            return True

    print("  ① 毒化前（因子支路，写开）", flush=True)
    r1 = one_step("毒化前")
    print("  ② 跑 worked_example()（它**故意**让非因子支路的 backward 抛错）", flush=True)
    M.worked_example()
    print("  ★②b `worked_example()` **之后**再普查一次（前一次普查在它之前 ⇒ 看不见它留下的东西）",
          flush=True)
    census(model, st, "worked_example 之后")
    print("  ③ 毒化后再跑同一步（注意：现在 W 已被 worked_example 之外的步骤推进过）",
          flush=True)
    r2 = one_step("毒化后")
    print("  ⇒ 毒化前抛错=%s · 毒化后抛错=%s" % (r1, r2), flush=True)
    return r2 and not r1


# --------------------------------------------- ★★★ 残留辅助栈（因果证明）
def _hook_total(model):
    n = 0
    for _, mod in model.named_modules():
        n += len(getattr(mod, "_forward_pre_hooks", {}) or {})
        n += len(getattr(mod, "_forward_hooks", {}) or {})
    return n


def _live_stacks():
    return [o for o in gc.get_objects() if type(o).__name__ == "SGMNStack"]


def residue():
    """★★★ `stage_a` 里 `A136M-2b`/`A136M-7` 建了**辅助栈**（含非因子 `stN`、`stA`）却只 `del`，
    **没有 `remove()`** —— `del` 只丢局部名，钩子由 layer 模块持有，闭包反过来把栈和它的
    `Wfull`（`[896,896]`）**钉住**。⇒ 之后每一次 forward 都同时跑**4 台装置**，
    其中非因子那台的 `read()` 先存 `sg(W)=Wfull.detach()`，同一 forward 里 `write()` 再
    `Wfull.copy_()` ⇒ **真 inplace 错**，且**与本栈写不写无关**。

    本函数把它做成**可判**的四步。
    """
    tok, model, facts, chunks, owner, train_keys = E.build()
    print("  起始钩子 = %d" % _hook_total(model), flush=True)

    st = M.make_stack_fac(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    D90.write_phase(model, st, chunks)
    h_main = _hook_total(model)
    print("  ① 建主栈（因子）后：钩子 = %d（期望 6）· 存活栈 = %d"
          % (h_main, len(_live_stacks())), flush=True)

    stN = M._make_stack_stock(gamma=D90.GAMMA0, no_write=False, seed=SEEDS[0])
    D90.write_phase(model, stN, chunks)                 # 让它也到工作点（复现版本计数）
    h_two = _hook_total(model)
    print("  ② 再建一台**非因子**辅助栈（= `A136M-2b` 的 `stN`）后：钩子 = %d（期望 12）· 存活栈 = %d"
          % (h_two, len(_live_stacks())), flush=True)

    del stN
    gc.collect()
    h_after_del = _hook_total(model)
    n_alive = len(_live_stacks())
    print("  ③ ★ `del stN` 之后：钩子 = %d（**仍 12 即证明 `del` ≠ `remove()`**）· 存活栈 = %d"
          % (h_after_del, n_alive), flush=True)

    def one_step(tag):
        import random as _r
        rng = _r.Random(1000 + SEEDS[0] % 100)
        keys = list(train_keys)
        f0 = facts[keys[0]]
        others = [gg["val"] for j, gg in enumerate(facts)
                  if j != keys[0] and gg["val"] != f0["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f0["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        P = len(f0["prompt_ids"])
        seq = torch.tensor([f0["prompt_ids"] + [c] for c in ids],
                           dtype=torch.long, device=D90.DEV)
        tgt = cands.index(f0["val"])
        opt = torch.optim.Adam(D90.read_params(st), lr=D90.READ_LR)
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=seq).logits.float()
        idx = torch.arange(len(ids), device=D90.DEV)
        pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
        loss = torch.nn.functional.cross_entropy(
            pick, torch.tensor([tgt], device=D90.DEV))
        wc = {li: m.write_calls for li, m in st.mems.items()}
        try:
            loss.backward()
            print("       %s backward **通过** 本栈 w_calls=%s" % (tag, wc), flush=True)
            return False
        except RuntimeError as e:
            print("       %s backward **抛错** 本栈 w_calls=%s  msg=%s"
                  % (tag, wc, str(e)[:170]), flush=True)
            return True

    print("  ④ 残留状态下跑一步：", flush=True)
    r_before = one_step("残留时")

    # ---- ⑤ 把残留栈真正摘掉：从 layer 的钩子表里找出不属于主栈的
    # ★ 首版把 `keep` 写成了 `RemovableHandle` 对象集合，而 layer 钩子表的**键是 `.id`**
    #   ⇒ 比对恒假 ⇒ 把主栈的 6 个也一起摘了（读数「钩子=0」+ 后续报 `does not require grad`
    #   就是铁证）。这里改按 `.id` 取键。
    keep = {getattr(h, "id", None) for h in getattr(st, "_handles", [])}
    removed = 0
    for _, mod in model.named_modules():
        for tbl in ("_forward_pre_hooks", "_forward_hooks"):
            d = getattr(mod, tbl, None)
            if not d:
                continue
            for hid in list(d.keys()):
                if hid not in keep:
                    d.pop(hid)
                    removed += 1
    h_clean = _hook_total(model)
    print("  ⑤ 摘掉 %d 个残余钩子后：钩子 = %d（期望 6）· 存活栈 = %d"
          % (removed, h_clean, len(_live_stacks())), flush=True)
    print("  ⑥ 干净状态下再跑一步：", flush=True)
    r_after = one_step("摘净后")

    print("  ⇒ ★★★ 残留时抛错=%s · 摘净后抛错=%s ⇒ **因果成立=%s**"
          % (r_before, r_after, bool(r_before and not r_after)), flush=True)
    return r_before and not r_after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", action="store_true")
    ap.add_argument("--anomaly", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true", help="纯 torch 毒化假说（1 秒，无需模型）")
    ap.add_argument("--poison", action="store_true", help="真装置毒化假说")
    ap.add_argument("--residue", action="store_true", help="★★★ 残留辅助栈因果证明")
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else SEEDS[0]

    print("  torch = %s" % torch.__version__, flush=True)
    if a.synthetic:
        return 0 if synthetic_poison() else 0
    if a.poison:
        poison_real()
        return 0
    if a.residue:
        return 0 if residue() else 1
    print("  ★ ensure(seed=%d) 开始（含 gamma_star，~5-6 min）…" % seed, flush=True)
    L.ensure(seed)
    print("  ✓ ensure 完", flush=True)
    _, model, _, _, _, g, st = L.BASE[seed]        # (tok, model, facts, chunks, owner, g, st)

    rec = census(model, st, "ensure 之后")
    print("  ⇒ %s" % {k: v for k, v in rec.items() if k != "big_versions"}, flush=True)

    if a.anomaly:
        return run_anomaly(seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())