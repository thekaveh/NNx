"""Core 16 -- Schedule-Free AdamW: research code vs NNx today (develop 5235014f).

Run: PYTHONPATH=<nnx-develop>/src python 16_schedule_free.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 16), #@raw = raw loop, #@nnx = NNx-today glue.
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


#@core-begin
class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Defazio et al. 2024 (reference form). Gradients are taken at y; z takes the
    base step; x is a weighted running average of z (evaluate at x):
      y = (1-b1) z + b1 x;   z <- z - lr * g/sqrt(v);   x <- (1-c) x + c z,  c = w_t / sum w.
    Call opt.eval() before validation/checkpointing and opt.train() after."""
    def __init__(self, params, lr=2.5e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 warmup_steps=0, r=0.0, weight_lr_power=2.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, warmup_steps=warmup_steps,
                                      r=r, weight_lr_power=weight_lr_power, k=0, weight_sum=0.0, lr_max=-1.0))

    @torch.no_grad()
    def _swap(self, key):
        for g in self.param_groups:
            for p in g["params"]:
                if key in self.state[p]:
                    p.copy_(self.state[p][key])
    def eval(self):  self._swap("x")
    def train(self): self._swap("y")

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            k, (b1, b2) = g["k"], g["betas"]
            lr = g["lr"] * min(1.0, (k + 1) / g["warmup_steps"]) if g["warmup_steps"] else g["lr"]
            g["lr_max"] = max(lr, g["lr_max"])
            w = (k + 1) ** g["r"] * g["lr_max"] ** g["weight_lr_power"]
            g["weight_sum"] += w
            c = w / g["weight_sum"] if g["weight_sum"] > 0 else 0.0
            for p in (p for p in g["params"] if p.grad is not None):
                st = self.state[p]
                if not st:
                    st.update(z=p.clone(), x=p.clone(), y=p.clone(), v=torch.zeros_like(p))
                z, x, y, v = st["z"], st["x"], st["y"], st["v"]
                if g["weight_decay"]:
                    z.sub_(y, alpha=lr * g["weight_decay"])
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                z.addcdiv_(p.grad, (v / (1 - b2 ** (k + 1))).sqrt_().add_(g["eps"]), value=-lr)
                x.mul_(1 - c).add_(z, alpha=c)
                y.copy_(x.mul(b1).add_(z, alpha=1 - b1))
                p.copy_(y)
            g["k"] = k + 1
#@core-end

#@raw-begin
def raw_train(model, make_opt, seqs, epochs, batch=BATCH, stamps=None, loss_fn=None):
    opt = make_opt(model)
    losses = []
    for _ in range(epochs):
        opt.train()                                              # Schedule-Free: params <- y before training
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1])
            loss = (loss_fn or F.cross_entropy)(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    opt.eval()                                                   # params <- x for evaluation / saving
    return losses, opt

SF_LR = 5e-3
RAW_OPT = lambda m: ScheduleFreeAdamW(m.parameters(), lr=SF_LR, warmup_steps=6, weight_decay=0.0)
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
from nnx.nn.nn_model import EvalStepContext

register_optimizer_factory("arch_b.sf_adamw", 1, lambda groups, cfg: ScheduleFreeAdamW(groups, warmup_steps=cfg["warmup_steps"]), replace=True)
OPTIM = NNOptimFactoryParams(factory=OptimizerFactorySpec("arch_b.sf_adamw", 1, {"warmup_steps": 6}), max_lr=SF_LR, weight_decay=0.0)

class OptimizerModes(Callback):
    """not in NNx yet: P-OPT-MODE -- no NNx code path calls optimizer.train()/eval() (grep; only model.net.train()/eval(),
    e.g. src/nnx/nn/nn_model.py:2481, 3226, 5886, 6364). Epoch order is: batches -> validation -> on_epoch_end ->
    checkpoint commit (nn_model.py:5870-6010), so eval() at on_epoch_end puts x in the epoch's checkpoint."""
    distributed = "all"
    def __init__(self, switch=True): self.switch, self.opts = switch, []
    def _each(self, method):
        for o in self.opts:
            if self.switch and hasattr(o, method): getattr(o, method)()
    def on_train_begin(self, ctx):
        self.opts = list(ctx.optimizers.values()) if ctx.optimizers else [ctx.optimizer]
    def on_epoch_begin(self, ctx): self._each("train")
    def on_epoch_end(self, ctx): self._each("eval")
    def on_train_end(self, ctx): self._each("eval")

MODES = OptimizerModes()

def EVAL_WRAP(eval_step):                    # validation runs before on_epoch_end, so swap around it too
    def step(ctx):
        MODES._each("eval")
        try:
            return eval_step(ctx)
        finally:
            MODES._each("train")
    return step

CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")
NET = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=D, n_heads=4, max_seq_len=T,
                          hidden_dims=None, dropout_prob=0.0)

def new_lm():
    set_seed(0)
    return NNModel(net_params=NET, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))

def loader():
    return DataLoader(TensorDataset(SEQ), batch_size=BATCH)

def nnx_train(model, epochs=EPOCHS, callbacks=(), val=False, **resume):
    params = NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, scheduler=CONST_LR, train_loader=loader(),
                           val_loader=DataLoader(TensorDataset(VAL), batch_size=32) if val else None, optim=OPTIM, **resume)
    return quiet(model.train, params=params, objective=task.objective(), eval_step_fn=EVAL_WRAP(task.eval_step()) if val else None,
                 callbacks=list(callbacks))

def trainer_train(model, epochs=EPOCHS, callbacks=()):    # same optimizer on the blocks, built-in AdamW on embeddings/final norm
    optims = {"main": dataclasses.replace(OPTIM, param_groups=[NNParamGroupSpec(name_pattern="blocks.*")]),
              "embed": NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0)
                       .param_groups([NNParamGroupSpec(name_pattern="tok_embed.*"), NNParamGroupSpec(name_pattern="norm_out.*")]).build()}
    params = NNTrainerParams(n_epochs=epochs, seed=0, overwrite_existing=True, optims=optims, train_loader=loader(),
                             schedulers={"main": CONST_LR, "embed": CONST_LR})
    return quiet(Trainer(model).train, params=params, objective=task.objective(), callbacks=list(callbacks) + list(EXTRA_CALLBACKS))
#@nnx-end
NAME = "Schedule-Free AdamW"
EXTRA_CALLBACKS = (MODES,)

def POST_CHECKS(m, twin, run, raw_opt):
    print("final weights: NNx (callback) vs raw loop after opt.eval() -> max |diff| "
          f"{max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), m.net.state_dict().values())):.2e}")
    from nnx import NNCheckpoint, Checkpoints
    ck = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)).net
    print("LAST checkpoint holds the averaged iterate x:", all(torch.equal(a, b) for a, b in zip(ck.state_dict().values(), m.net.state_dict().values())))
    without = OptimizerModes(switch=False)    # capture the optimizer only: what NNx does today without the callback
    m2 = new_lm()
    params = NNTrainParams(n_epochs=EPOCHS, seed=0, overwrite_existing=True, scheduler=CONST_LR, train_loader=loader(), optim=OPTIM,
                           val_loader=DataLoader(TensorDataset(VAL), batch_size=32))
    r2 = quiet(m2.train, params=params, objective=task.objective(), eval_step_fn=task.eval_step(), callbacks=[without])
    at_y = r2.idps[-1].val_edp.loss
    opt = without.opts[0]; opt.eval()
    at_x = task.eval_step()(EvalStepContext(model=m2, val_loader=DataLoader(TensorDataset(VAL), batch_size=32), extra_metrics=None, epoch_idx=0)).loss
    print(f"without the mode callback NNx validates/saves/predicts at y: val nll recorded {at_y:.4f}; same run evaluated at x {at_x:.4f}")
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
    print(f"== (a) research reference: {NAME} on NNx's TransformerNN LM, raw PyTorch loop")
    twin0 = copy.deepcopy(new_lm().net)
    rl, _ = raw_train(copy.deepcopy(twin0), RAW_OPT, SEQ, EPOCHS)
    al, _ = raw_train(copy.deepcopy(twin0), lambda m: type("A", (torch.optim.AdamW,), {"train": lambda s: None, "eval": lambda s: None})(m.parameters(), lr=LR, weight_decay=0.0), SEQ, EPOCHS)
    print(f"raw {NAME} loss {rl[0]:.4f} -> {rl[-1]:.4f} | raw AdamW(lr {LR}) loss {al[0]:.4f} -> {al[-1]:.4f} ({len(rl)} steps)")

    print(f"== (b) NNx today: registered optimizer factory + NNModel.train (CausalLMTask objective + eval step)")
    m = new_lm(); twin = copy.deepcopy(m.net)
    run = nnx_train(m, callbacks=EXTRA_CALLBACKS, val=True)
    losses = [i.train_edp.loss for i in run.idps]
    v = run.idps[-1].val_edp
    print(f"nnx loss {losses[0]:.4f} -> {losses[-1]:.4f} | val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f} | "
          f"run.yaml optim: {run.train.optim.factory}")
    tl, raw_opt = raw_train(twin, RAW_OPT, SEQ, EPOCHS)
    print(f"parity vs raw loop (same init/data/optimizer): max |delta loss| {max(abs(a - b) for a, b in zip(losses, tl)):.2e}, "
          f"max |param diff| {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), m.net.state_dict().values())):.2e}")
    twin2 = copy.deepcopy(twin0)
    kl, _ = raw_train(twin2, RAW_OPT, SEQ, EPOCHS, loss_fn=lambda x, y: task.token_sums(x, y, torch.ones_like(y, dtype=torch.bool))[0] / y.numel())
    print(f"parity vs raw loop using NNx's token-NLL kernel (lm_tasks.py token_sums) instead of F.cross_entropy: "
          f"max |delta loss| {max(abs(a - b) for a, b in zip(losses, kl)):.2e}, "
          f"max |param diff| {max((a - b).abs().max().item() for a, b in zip(twin2.state_dict().values(), m.net.state_dict().values())):.2e}")
    POST_CHECKS(m, twin, run, raw_opt)

    print("== (c) NNx today: Trainer, factory optimizer on blocks.* + built-in AdamW on tok_embed/norm_out")
    run = trainer_train(new_lm())
    print(f"trainer loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}")

    print("== (d) warm resume: 4 epochs straight vs 2 epochs + stateful resume for 2 more")
    full = new_lm(); nnx_train(full, epochs=4, callbacks=EXTRA_CALLBACKS)
    half = new_lm(); r2 = nnx_train(half, epochs=2, callbacks=EXTRA_CALLBACKS)
    resumed = new_lm(); nnx_train(resumed, epochs=2, resume_from_run_id=r2.id, resume_mode="stateful", callbacks=EXTRA_CALLBACKS)
    print(f"max |param diff| straight vs resumed: "
          f"{max((a - b).abs().max().item() for a, b in zip(full.net.state_dict().values(), resumed.net.state_dict().values())):.2e}")

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
    for _ in range(5):
        st = []; mm = copy.deepcopy(twin0)
        t = time.process_time(); raw_train(mm, RAW_OPT, SEQ, EPOCHS, stamps=st); raw_tot.append(time.process_time() - t)
        raw_ss.append(steady(st))
        mm = new_lm(); clk = StepClock()
        t = time.process_time(); nnx_train(mm, callbacks=[clk] + list(EXTRA_CALLBACKS)); nnx_tot.append(time.process_time() - t)
        nnx_ss.append(steady(clk.stamps))
    n = len(losses)
    print(f"per step amortized: raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
          f"steady-state: raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research loop {loc('raw')} | NNx glue {loc('nnx')}")
