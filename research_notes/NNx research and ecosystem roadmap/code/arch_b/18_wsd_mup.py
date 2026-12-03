"""Core 18 -- warmup-stable-decay schedule + muP-style per-group learning rates: research code vs NNx today.

Run: PYTHONPATH=<nnx-develop>/src python 18_wsd_mup.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 18), #@raw = raw loop, #@nnx = NNx-today glue.
"""
# ---------------------------------------------------------------- harness (same in every arch_b script)
import contextlib, copy, io, math, os, statistics, time, warnings
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
warnings.filterwarnings("ignore")

def quiet(fn, *a, **k):                      # hide NNx's "Run Details" tables (stdout)
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

def loc(tag):                                # non-blank, non-comment lines inside #@tag-begin/#@tag-end
    n, on = 0, False
    for line in open(__file__).read().splitlines():
        s = line.strip()
        if s in (f"#@{tag}-begin", f"#@{tag}-end"):
            on = s.endswith("begin"); continue
        n += on and bool(s) and not s.startswith("#")
    return n

def lm_data(n=96, T=16, V=32, seed=0):       # learnable toy LM: x_{t+1} = x_t + step (mod V)
    g = torch.Generator().manual_seed(seed)
    start, step = torch.randint(0, V, (n, 1), generator=g), torch.randint(1, 4, (n, 1), generator=g)
    return (start + step * torch.arange(T + 1)) % V          # (n, T+1) token ids

V, T, D, BATCH, EPOCHS, LR = 32, 16, 32, 16, 6, 3e-3
SEQ = lm_data(V=V, T=T)
VAL = lm_data(n=32, V=V, T=T, seed=1)


BASE_W, WIDTH, TOTAL = 32, 64, EPOCHS * 6         # 6 updates per epoch
WSD = dict(warmup=4, total=TOTAL, decay_frac=0.25, final=0.0, shape="1-sqrt")

#@core-begin
def wsd_lambda(warmup, total, decay_frac=0.2, final=0.0, shape="1-sqrt"):
    """LR multiplier: linear warmup, flat plateau, then a short cooldown to `final`.
    The plateau checkpoint can be branched and cooled down at any time."""
    decay_start = int(total * (1 - decay_frac))
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        if step < decay_start:
            return 1.0
        s = min(1.0, (step - decay_start) / max(1, total - decay_start))
        d = {"linear": 1 - s, "1-sqrt": 1 - math.sqrt(s), "cosine": 0.5 * (1 + math.cos(math.pi * s))}[shape]
        return final + (1 - final) * d
    return f

def mup_adam_groups(model, base_width, width, lr, hidden_filter=lambda n, p: p.dim() == 2 and "embed" not in n and "head" not in n):
    """muP for Adam(W): hidden matrices get lr * base_width/width; embeddings, the
    output head and vectors keep lr (output logits should also be multiplied by
    base_width/width in forward). Tune lr at base_width, reuse it at width."""
    hidden, other = [], []
    for n, p in model.named_parameters():
        (hidden if hidden_filter(n, p) else other).append(p)
    return [dict(params=hidden, lr=lr * base_width / width), dict(params=other, lr=lr)]
#@core-end

#@raw-begin
def raw_train(model, seqs, epochs, lr, width, batch=BATCH, stamps=None):
    model.lm_head.register_forward_hook(lambda m, i, o: o * (BASE_W / width))           # muP output multiplier
    opt = torch.optim.AdamW(mup_adam_groups(model, BASE_W, width, lr), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, wsd_lambda(**WSD))                     # stepped per update
    losses, lrs = [], []
    for _ in range(epochs):
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); lrs.append(opt.param_groups[1]["lr"]); opt.step(); sched.step()
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    return losses, lrs
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
import dataclasses
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams, Nets, Losses,
                 Trainer, NNTrainerParams, NNParamGroupSpec, NNOptimFactoryParams, OptimizerFactorySpec,
                 register_optimizer_factory, set_seed)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.callbacks import Callback
from nnx.lm_tasks import CausalLMTask

# (1) WSD baked into the optimizer (works on every NNx path, persists through resume): NNx's schedulers are a closed
#     enum of 5 kinds with no registry (src/nnx/nn/enum/schedulers.py:21-26), so the schedule rides on the factory.
def adamw_wsd(groups, cfg):                  # not in NNx yet: P-SCHED (Schedulers.WARMUP_STABLE_DECAY + scheduler registry)
    f = wsd_lambda(**cfg["wsd"])
    opt = torch.optim.AdamW([dict(g, base_lr=g["lr"], wsd_step=0) for g in groups], betas=tuple(cfg["betas"]))
    def set_lr(o, args, kwargs):             # group keys survive optimizer.state_dict() -> NNx checkpoints
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * f(g["wsd_step"]); g["wsd_step"] += 1
    opt.register_step_pre_hook(set_lr)
    return opt

register_optimizer_factory("arch_b.adamw_wsd", 1, adamw_wsd, replace=True)
register_optimizer_factory("arch_b.adamw", 1, lambda groups, cfg: torch.optim.AdamW(groups, betas=tuple(cfg["betas"])), replace=True)

# (2) WSD through FEAT-033 update listeners (NNModel.train only; Trainer refuses them, trainer.py:282-297)
class WSDListener(Callback):
    distributed = "all"
    def __init__(self, **wsd): self.f = wsd_lambda(**wsd)
    def on_train_begin(self, ctx):
        base = [g["lr"] for g in ctx.optimizer.param_groups]
        def apply(c):
            for g, b in zip(c.optimizer.param_groups, base): g["lr"] = b * self.f(c.committed_updates)
        apply(ctx); ctx.update_listeners.append(apply)

def mup_specs(width):                        # muP hidden-matrix rule as NNParamGroupSpec lr multipliers (param_groups.py:30-70)
    return [NNParamGroupSpec(name_pattern="blocks.*.attn.w_*", lr_multiplier=BASE_W / width),
            NNParamGroupSpec(name_pattern="blocks.*.ffn.*", lr_multiplier=BASE_W / width)]

CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def new_lm(width):
    set_seed(0)
    net = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=width, n_heads=4, max_seq_len=T,
                              hidden_dims=None, dropout_prob=0.0, tie_embeddings=False)     # muP: untied embedding / head
    model = NNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
    model.net.lm_head.register_forward_hook(lambda m, i, o: o * (BASE_W / width))  # not in NNx yet: muP output multiplier
    return model                                                                    # (runtime hook, not rebuilt from checkpoints)

def loader():
    return DataLoader(TensorDataset(SEQ), batch_size=BATCH)

def optim(width, lr, wsd=WSD, factory="arch_b.adamw_wsd", mup=True):
    return NNOptimFactoryParams(factory=OptimizerFactorySpec(factory, 1, {"wsd": wsd, "betas": [0.9, 0.999]}), max_lr=lr,
                                weight_decay=0.0, param_groups=mup_specs(width) if mup else None)

def nnx_train(model, opt, epochs=EPOCHS, callbacks=(), **kw):
    params = NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, scheduler=CONST_LR, train_loader=loader(), optim=opt, **kw)
    return quiet(model.train, params=params, objective=task.objective(), callbacks=list(callbacks))
#@nnx-end
class StepClock(Callback):                   # timing probe: process_time at every committed update
    distributed = "all"
    def __init__(self): self.stamps = []
    def on_optimizer_update(self, ctx, event):
        if event.optimizer in ("default", "main"): self.stamps.append(time.process_time())  # once per update
    def on_epoch_end(self, ctx): self.stamps.append(None)

def steady(stamps):                          # median within-epoch interval between updates
    d = [b - a for a, b in zip(stamps, stamps[1:]) if a is not None and b is not None]
    return statistics.median(d)


if __name__ == "__main__":
    print(f"== (a) research reference: AdamW + muP groups (base width {BASE_W}, width {WIDTH}) + LambdaLR(WSD), raw loop")
    m0 = new_lm(WIDTH); twin0 = copy.deepcopy(m0.net); twin0.lm_head._forward_hooks.clear()   # raw_train adds its own
    rl, rlrs = raw_train(copy.deepcopy(twin0), SEQ, EPOCHS, LR, WIDTH)
    print(f"raw loss {rl[0]:.4f} -> {rl[-1]:.4f} | hidden-group lr per update: {[round(x, 6) for x in rlrs[::5]]}")

    print("== (b1) NNx today: WSD baked into a registered optimizer factory + muP NNParamGroupSpecs, NNModel.train")
    m = new_lm(WIDTH); run = nnx_train(m, optim(WIDTH, LR))
    losses = [i.train_edp.loss for i in run.idps]
    print(f"nnx loss {losses[0]:.4f} -> {losses[-1]:.4f} | recorded lr (group 0 = hidden, x{BASE_W / WIDTH}) every 5 updates: "
          f"{[round(i.lr, 6) for i in run.idps[::5]]}")
    from nnx.optimizers import build_optimizer
    print("resolved groups (lr, n params):", [(g["lr"], sum(p.numel() for p in g["params"])) for g in build_optimizer(new_lm(WIDTH).net, optim(WIDTH, LR)).param_groups])
    print(f"parity vs raw loop: max |delta loss| {max(abs(a - b) for a, b in zip(losses, rl)):.2e}")

    print("== (b2) NNx today: WSD via a callback's update listener (ctx.update_listeners), built-in-equivalent AdamW factory")
    m = new_lm(WIDTH); run = nnx_train(m, optim(WIDTH, LR, factory="arch_b.adamw"), callbacks=[WSDListener(**WSD)])
    l2 = [i.train_edp.loss for i in run.idps]
    print(f"listener loss {l2[0]:.4f} -> {l2[-1]:.4f} | parity vs raw loop: max |delta loss| {max(abs(a - b) for a, b in zip(l2, rl)):.2e}")

    print("== (c) Trainer: WSD factory on blocks.* + WSD factory (no muP) on embed/head/norm_out")
    tm = new_lm(WIDTH)
    optims = {"hidden": dataclasses.replace(optim(WIDTH, LR * BASE_W / WIDTH, mup=False), param_groups=[NNParamGroupSpec(name_pattern="blocks.*")]),
              "rest": dataclasses.replace(optim(WIDTH, LR, mup=False), param_groups=[NNParamGroupSpec(name_pattern="tok_embed.*"),
                                                                                     NNParamGroupSpec(name_pattern="lm_head.*"),
                                                                                     NNParamGroupSpec(name_pattern="norm_out.*")])}
    r = quiet(Trainer(tm).train, params=NNTrainerParams(n_epochs=EPOCHS, seed=0, overwrite_existing=True, optims=optims, train_loader=loader(),
                                                       schedulers={"hidden": CONST_LR, "rest": CONST_LR}), objective=task.objective())
    print(f"trainer loss {r.idps[0].train_edp.loss:.4f} -> {r.idps[-1].train_edp.loss:.4f}")

    print("== (d) resume and WSD branching")
    W4 = dict(WSD, total=24)
    full = new_lm(WIDTH); nnx_train(full, optim(WIDTH, LR, W4), epochs=4)
    half = new_lm(WIDTH); r2 = nnx_train(half, optim(WIDTH, LR, W4), epochs=2)
    res = new_lm(WIDTH); nnx_train(res, optim(WIDTH, LR, W4), epochs=2, resume_from_run_id=r2.id, resume_mode="stateful")
    print(f"4 epochs straight vs 2 + stateful resume 2 (schedule step restored from optimizer state): max |param diff| "
          f"{max((a - b).abs().max().item() for a, b in zip(full.net.state_dict().values(), res.net.state_dict().values())):.2e}")
    try:
        nnx_train(new_lm(WIDTH), optim(WIDTH, LR, dict(W4, decay_frac=0.5)), epochs=2, resume_from_run_id=r2.id, resume_mode="stateful")
        print("branch with a new cooldown: accepted")
    except ValueError as e:
        print("branch a new cooldown from the stable-phase checkpoint (stateful):", str(e).split("\n")[0][:150])

    print("== (e) muP vs SP learning-rate transfer, WSD, 6 epochs (final train loss)")
    for width in (32, 128):
        row = []
        for lr in (1e-3, 3e-3, 1e-2, 3e-2):
            for mup in (False, True):
                mm = new_lm(width)
                if not mup: mm.net.lm_head._forward_hooks.clear()
                rr = nnx_train(mm, optim(width, lr, mup=mup))
                row.append(f"{'muP' if mup else 'SP '} lr {lr:g}: {rr.idps[-1].train_edp.loss:.3f}")
        print(f"  width {width:3d} | " + " | ".join(row))

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
    for _ in range(5):
        st = []; mm = copy.deepcopy(twin0)
        t = time.process_time(); raw_train(mm, SEQ, EPOCHS, LR, WIDTH, stamps=st); raw_tot.append(time.process_time() - t)
        raw_ss.append(steady(st))
        mm = new_lm(WIDTH); clk = StepClock()
        t = time.process_time(); nnx_train(mm, optim(WIDTH, LR), callbacks=[clk]); nnx_tot.append(time.process_time() - t)
        nnx_ss.append(steady(clk.stamps))
    n = len(losses)
    print(f"per step amortized: raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
          f"steady-state: raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research loop {loc('raw')} | NNx glue {loc('nnx')}")
