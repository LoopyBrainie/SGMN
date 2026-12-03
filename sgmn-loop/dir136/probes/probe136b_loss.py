"""`P136-0B` 探针 —— ①「阶段②训练损失不降反升」是否**测量对象错配**；②`ETA_WRITE` 稳定窗扫描。

★★ 本探针要查的**不是**装置，而是**上一轮我自己的读数**：
`probe136a_wtrack.py` 报 `loss 首→末 = 0.7176 → 0.8297`（比值 1.156），我据此把它登记为
「计划外异常」。**读源码后发现问题出在测量对象**：
`dir90/R1_task90.py::train_read_task` 的 `batches` 是**预生成且固定**的 16 条（`N_TRAIN_KEYS=16`），
循环取 `batches[step % len(batches)]` ⇒

* `losses[0]`            = **仅 batch 0**，step 0（尚未 `opt.step()`）
* `mean(losses[-50:])`   = step 550..599 ⇒ `%16` 覆盖 **全部 16 条各约 3 次**

⇒ 把「单条 batch 0」和「全 16 条的平均」相除，**不是学习曲线**。本探针用**同一个对象**
（全部 16 条）在训练前后各测一次，才是可比的学习曲线。

本探针同时保留旧口径（`losses[0]` vs `mean(losses[-50:])`）并列出，使错配**可见**。

用法：
    /opt/pytorch/bin/python dir136/probes/probe136b_loss.py            # 两件全跑
    /opt/pytorch/bin/python dir136/probes/probe136b_loss.py --part lr  # 只跑 ①
    /opt/pytorch/bin/python dir136/probes/probe136b_loss.py --part eta # 只跑 ②
"""
import argparse
import json
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "dir90"))
sys.path.insert(0, str(ROOT / "dir135"))
sys.path.insert(0, str(ROOT))

import R1_task135 as R                                        # noqa: E402
import R1_task90 as D90                                       # noqa: E402
import sgmn_module                                            # noqa: E402

OUT = ROOT / "dir136" / "out"

# ---------------------------------------------------------------- 冻结参数（与 P136-0 同值）
RHO = 0.2966
SEED = 20261028
S90_GATE = 0.5           # ★ 与 P136-0 / DEF-136-03 同值，一字不改
W_MOVE_TOL = 1e-3

# ① 学习率扫描档（默认档 `1e-2` 是装置原值，必须含在集合内）
LRS = (1e-3, 1e-2, 3e-2, 1e-1)
# ② `ETA_WRITE` 扫描档（`3e-5` = `D-107` 的「稳定域内最高有限档」，必须含）
ETAS = (3e-5, 1e-5, 3e-6, 1e-6, 1e-7)


# ---------------------------------------------------------------- 装置补丁（★ 与 probe136a 逐字相同）
_ORIG_WRITE = sgmn_module.LayerMem.write


def _write_rebind(self, hs_in, drop_sg=False):
    """与 `LayerMem.write` 逐字相同，只把最后一步 in-place `copy_` 换成**重新绑定**。

    ★ 理由见 `revolve/P136-0A-FEASIBILITY.md` §2 锁 4：`sg(W)` 的 `.detach()` 与 `Wfull`
      共享 version counter，autograd 为 `y = sg(W) @ q` 保存了该别名 ⇒ 随后的 `copy_`
      令 backward 抛 version 错；重新绑定不动旧存储 ⇒ 别名保持有效。
    """
    if self.prev_hs is None:
        return
    with torch.no_grad():
        self.write_calls += 1
        pf = self.prev_hs.reshape(-1, self.prev_hs.shape[-1])
        hf = hs_in.reshape(-1, hs_in.shape[-1])
        _agg = ((lambda z: z.amax(dim=0)) if self.op == "maxpool"
                else (lambda z: z.mean(dim=0)))
        k = (sgmn_module.sg(_agg(pf @ self.Pk), drop_sg)) * self.pk_scale
        v = sgmn_module.sg(_agg(hf @ self.Pv), drop_sg)
        self.last_k_sq = float((k ** 2).sum())
        W = (self.W0 + self.U @ self.V.T) if self.use_factorized else self.Wfull
        G = self.alpha * torch.outer(W @ k - v, k) + self.lam * (W - self.W0)
        if self.use_factorized:
            self.U.copy_(self.U - self.eta * (G @ self.V))
            self.V.copy_(self.V - self.eta * (G.T @ self.U))
        else:
            self.Wfull = (self.Wfull - self.eta * G).detach().requires_grad_(True)
        self.steps += 1


# ---------------------------------------------------------------- 测量：全部 16 条 batch 的损失
def build_batches(tok, facts, train_keys, rng):
    """★ 与 `train_read_task` 内部**逐字相同**地预生成批（同 rng 种子 ⇒ 同批）。"""
    batches = []
    for ki in train_keys:
        f = facts[ki]
        others = [g["val"] for j, g in enumerate(facts) if j != ki and g["val"] != f["val"]]
        distr = rng.sample(sorted(set(others)), D90.N_CAND - 1)
        cands = [f["val"]] + distr
        rng.shuffle(cands)
        ids = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cands]
        batches.append((f["prompt_ids"], ids, cands.index(f["val"])))
    return batches


def stage_a(batches, g, mb, before):
    """Stage A 硬门（`P136-0B-PREREG.md` §4）。★ 任一不同 ⇒ 整轮作废。"""
    assert 0.0 < g < 1.0, ("A136B-1 γ* 非 (0,1)：%r" % g)
    assert len(batches) == D90.N_TRAIN_KEYS, \
        ("A136B-2 批数 %d != %d" % (len(batches), D90.N_TRAIN_KEYS))
    assert all(len(ids) == D90.N_CAND for _, ids, _ in batches), \
        "A136B-3 某批候选数 != %d" % D90.N_CAND
    assert len(before) == D90.N_TRAIN_KEYS and mb > 0.0, \
        ("A136B-4 before 长度 %d / mb %r" % (len(before), mb))
    print("  ✓ Stage A：A136B-1..4 通过（γ*=%.8f、%d 批×%d 候选、mb=%.4f）"
          % (g, len(batches), D90.N_CAND, mb), flush=True)


def all_batch_losses(model, batches):
    """把**全部** batch 各算一次 4 选 1 CE，返回 list（★ 不 backward、不 step）。"""
    out = []
    with torch.no_grad():
        for prompt_ids, ids, tgt in batches:
            P = len(prompt_ids)
            seq = torch.tensor([prompt_ids + [c] for c in ids], dtype=torch.long, device=D90.DEV)
            lg = model(input_ids=seq).logits.float()
            idx = torch.arange(len(ids), device=D90.DEV)
            pick = lg[idx, P - 1, torch.tensor(ids, device=D90.DEV)].unsqueeze(0)
            out.append(float(F.cross_entropy(pick, torch.tensor([tgt], device=D90.DEV))))
    return out


def _mean(xs):
    return float(sum(xs) / len(xs)) if xs else None


def s90(model, st, facts, owner, chunks):
    v, _ = D90.storage_diag(model, st, facts, owner, chunks)
    return None if v is None else float(v)


def w_move(model, st, snap):
    mx = 0.0
    for li, m in st.mems.items():
        W = D90.W_of(m)
        d = float((W - snap[li]).norm())
        mx = max(mx, d / max(float(snap[li].norm()), 1e-30))
    return mx


def snapshot_w(st):
    return {li: D90.W_of(m).clone() for li, m in st.mems.items()}


def set_writes(st, on):
    """★ 关键：测损失时**必须把写关掉**，与 `train_read_task` 内部状态一致。

    踩过的坑（本 cycle 实测）：`train_read_task` 首句才把 `no_write` 置 True；我若在**调它
    之前**就去算 `all_batch_losses`，那时 `no_write` 仍是 False ⇒ 我那 16 次 forward 会
    **在任务 prompt 上跑写规则**（正是 `A″` 发散的那个条件） ⇒ 把 `W` 推到 NaN，
    于是 `losses[0]=nan`、自校验失败。★ 是**我的探针**扰动了态，不是装置坏了。
    """
    for m in st.mems.values():
        m.no_write = (not on)


def gamma_star(model, facts, chunks, cache):
    key = (RHO, SEED)
    if key not in cache:
        R.RHO = float(RHO)
        cache[key], _ = R.solve_gamma_star(model, facts, chunks, SEED)
    return cache[key]


def build():
    tok, model = D90.model_and_tok()
    facts = D90.build_facts(tok)
    chunks, owner = D90.build_chunks(tok, facts)
    order = list(range(len(facts)))
    random.Random(777).shuffle(order)
    train_keys = order[:D90.N_TRAIN_KEYS]
    return tok, model, facts, chunks, owner, train_keys


# ---------------------------------------------------------------- ① 学习率扫描
def part_lr(tok, model, facts, chunks, owner, train_keys, cache):
    print("\n===== ① `READ_LR` 扫描（`READ_STEPS`=%d，写冻结）=====" % D90.READ_STEPS, flush=True)
    print("  %-8s %10s %10s %9s | %10s %10s %9s | %s"
          % ("lr", "靠前16条", "靠后16条", "真比值", "losses[0]", "末50均值", "旧比值", "S90_post"),
          flush=True)
    g = gamma_star(model, facts, chunks, cache)
    rows = []
    for lr in LRS:
        t0 = time.time()
        D90.READ_LR = float(lr)
        st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
        try:
            D90.write_phase(model, st, chunks)
            set_writes(st, False)                              # ★ 测损失期间写必须关
            rng = random.Random(1000 + SEED % 100)
            batches = build_batches(tok, facts, train_keys, rng)
            before = all_batch_losses(model, batches)          # ★ 训练前，全 16 条
            stage_a(batches, g, _mean(before), before)
            losses, viol, diverged = D90.train_read_task(
                model, st, tok, facts, train_keys, random.Random(1000 + SEED % 100))
            set_writes(st, False)                              # ★ train_read_task 结尾会复原
            after = all_batch_losses(model, batches)           # ★ 训练后，同 16 条
            spost = s90(model, st, facts, owner, chunks)
        finally:
            st.remove()
        mb, ma = _mean(before), _mean(after)
        naive_first = float(losses[0]) if losses else None
        naive_last = _mean(losses[-50:])
        # ★ A136B-5 保真锚：lr=1e-2（装置原值）的 S90_post 必须复现 1.7108（差 ≤ 1e-4）
        if abs(lr - 1e-2) < 1e-12:
            assert spost is not None and abs(spost - 1.7108) <= 1e-4, \
                ("A136B-5 保真锚失败：S90_post=%r，应 ≈1.7108" % spost)
            print("  ✓ A136B-5 保真锚：lr=1e-2 档 S90_post=%.4f ≈ 1.7108" % spost, flush=True)
        # ★ §3 自校验：naive_first 必须 == before[0]（同一 batch 0、同一参数、同一 forward）
        assert naive_first is not None and abs(naive_first - before[0]) <= 1e-6, \
            ("自校验失败：losses[0]=%r != before[0]=%r ⇒ 批构造偏了，整轮作废"
             % (naive_first, before[0]))
        row = {"lr": lr, "mean_all_before": mb, "mean_all_after": ma,
               "true_ratio": (ma / mb) if (mb and ma) else None,
               "naive_first": naive_first, "naive_last": naive_last,
               "naive_ratio": (naive_last / naive_first)
                              if (naive_first and naive_last) else None,
               "s90_post": spost, "diverged": bool(diverged), "violations": viol,
               "n_loss": len(losses), "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print("  %-8.0e %10.4f %10.4f %9.3f | %10.4f %10.4f %9.3f | %s  (%.0fs)"
              % (lr, mb, ma, row["true_ratio"] or float("nan"),
                 naive_first or float("nan"), naive_last or float("nan"),
                 row["naive_ratio"] or float("nan"),
                 "-" if spost is None else "%.4f" % spost, row["sec"]), flush=True)
    print("\n  ★ 判读：若「真比值」<1 而「旧比值」>1 ⇒ 上一轮的「不降反升」是**测量对象错配**，"
          "不是装置缺陷。", flush=True)
    return rows


# ---------------------------------------------------------------- ② ETA_WRITE 稳定窗
def part_eta(tok, model, facts, chunks, owner, train_keys, cache):
    print("\n===== ② `ETA_WRITE` 扫描（阶段②**开写**，`READ_LR`=%g，`READ_STEPS`=%d）====="
          % (D90.READ_LR, D90.READ_STEPS), flush=True)
    print("  %-9s %10s %10s %12s %8s %6s | %s"
          % ("eta", "S90_pre", "S90_post", "‖ΔW‖/‖W‖", "finite", "div", "稳定窗"), flush=True)
    g = gamma_star(model, facts, chunks, cache)
    rows = []
    for eta in ETAS:
        t0 = time.time()
        D90.ETA_WRITE = float(eta)
        st = D90.make_stack(gamma=g, no_write=False, seed=SEED)
        try:
            D90.write_phase(model, st, chunks)
            set_writes(st, False)
            pre = s90(model, st, facts, owner, chunks)
            snap = snapshot_w(st)
            sgmn_module.LayerMem.write = _write_rebind      # ★ 阶段②开写
            try:
                losses, viol, diverged = D90.train_read_task(
                    model, st, tok, facts, train_keys, random.Random(1000 + SEED % 100))
            finally:
                sgmn_module.LayerMem.write = _ORIG_WRITE
            post = s90(model, st, facts, owner, chunks)
            wm = w_move(model, st, snap)
            finite = all(bool(torch.isfinite(D90.W_of(m)).all()) for m in st.mems.values())
        finally:
            st.remove()
            sgmn_module.LayerMem.write = _ORIG_WRITE
        # ★ 预注册的稳定窗判据（任务行原文，一字不改）
        stable = bool(finite and not diverged and wm <= 1e0
                      and post is not None and post <= S90_GATE)
        row = {"eta": eta, "s90_pre": pre, "s90_post": post, "w_move_max": wm,
               "finite": finite, "diverged": bool(diverged),
               "violations": viol, "stable": stable,
               "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print("  %-9.0e %10s %10s %12.2e %8s %6s | %s  (%.0fs)"
              % (eta, "-" if pre is None else "%.4f" % pre,
                 "-" if post is None else "%.4f" % post, wm,
                 finite, row["diverged"], "★是" if stable else "否", row["sec"]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="both", choices=("lr", "eta", "both"))
    ap.add_argument("--out", default=str(OUT / "p136b_loss.json"))
    ap.add_argument("--steps", type=int, default=None, help="覆盖 READ_STEPS（仅调试用）")
    a = ap.parse_args()
    if a.steps:
        D90.READ_STEPS = int(a.steps)

    tok, model, facts, chunks, owner, train_keys = build()
    print("事实 %d；块 %d×%d；train_keys=%d；READ_STEPS=%d；READ_LR=%g；ETA_WRITE=%g"
          % (len(facts), len(chunks), D90.CHUNK, len(train_keys),
             D90.READ_STEPS, D90.READ_LR, D90.ETA_WRITE), flush=True)

    cache, out = {}, {"rho": RHO, "seed": SEED, "s90_gate": S90_GATE,
                      "read_steps": D90.READ_STEPS}
    try:
        if a.part in ("lr", "both"):
            out["part_lr"] = part_lr(tok, model, facts, chunks, owner, train_keys, cache)
        if a.part in ("eta", "both"):
            out["part_eta"] = part_eta(tok, model, facts, chunks, owner, train_keys, cache)
    finally:
        sgmn_module.LayerMem.write = _ORIG_WRITE
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n  ✓ 读数 → %s" % p, flush=True)


if __name__ == "__main__":
    main()