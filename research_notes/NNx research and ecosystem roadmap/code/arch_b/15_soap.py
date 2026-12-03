"""Core 15 -- SOAP (Adam in Shampoo's eigenbasis): research code vs NNx today (develop 5235014f).

Run: PYTHONPATH=<nnx-develop>/src python 15_soap.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 15), #@raw = raw loop, #@nnx = NNx-today glue.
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
class SOAP(torch.optim.Optimizer):
    """2-D-only SOAP: keep Shampoo factors L=E[GG^T], R=E[G^TG]; run Adam on the
    gradient rotated into their eigenbases; refresh the bases every `freq` steps
    with one power-iteration + QR (as in the official code). 1-D params: plain Adam."""
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8, weight_decay=0.01, freq=10):
        super().__init__(params, dict(lr=lr, betas=betas, sb=shampoo_beta, eps=eps, wd=weight_decay, freq=freq))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in (p for p in g["params"] if p.grad is not None):
                G, st = p.grad.float(), self.state[p]
                two_d = p.dim() == 2
                if not st:
                    st.update(t=0, m=torch.zeros_like(G), v=torch.zeros_like(G))
                    if two_d:
                        st["L"], st["R"] = G @ G.T, G.T @ G      # first step only builds the bases
                        st["QL"] = torch.linalg.eigh(st["L"] + 1e-30 * torch.eye(G.shape[0]))[1]
                        st["QR"] = torch.linalg.eigh(st["R"] + 1e-30 * torch.eye(G.shape[1]))[1]
                        continue
                st["t"] += 1
                rot = (lambda X: st["QL"].T @ X @ st["QR"]) if two_d else (lambda X: X)
                st["m"].lerp_(G, 1 - b1)                         # momentum kept in original space
                Gr = rot(G)
                st["v"].mul_(b2).addcmul_(Gr, Gr, value=1 - b2)
                upd = rot(st["m"]) / (st["v"].sqrt() + g["eps"])
                if two_d:
                    upd = st["QL"] @ upd @ st["QR"].T
                step = g["lr"] * (1 - b2 ** st["t"]) ** 0.5 / (1 - b1 ** st["t"])
                p.add_(upd.to(p.dtype), alpha=-step)
                p.mul_(1 - g["lr"] * g["wd"])
                if two_d:
                    st["L"].lerp_(G @ G.T, 1 - g["sb"]); st["R"].lerp_(G.T @ G, 1 - g["sb"])
                    if st["t"] % g["freq"] == 0:
                        for side, ax in (("L", 0), ("R", 1)):
                            Q = st["Q" + side]
                            order = torch.argsort(torch.diag(Q.T @ st[side] @ Q), descending=True)
                            Q = Q[:, order]
                            st["v"] = st["v"].index_select(ax, order)   # keep v aligned to basis
                            st["Q" + side] = torch.linalg.qr(st[side] @ Q)[0]
#@core-end

#@raw-begin
def raw_train(model, make_opt, seqs, epochs, batch=BATCH, stamps=None, loss_fn=None):
    opt = make_opt(model)
    losses = []
    for _ in range(epochs):
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1])
            loss = (loss_fn or F.cross_entropy)(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    return losses, opt

RAW_OPT = lambda m: SOAP(m.parameters(), lr=LR, betas=(0.95, 0.95), weight_decay=0.0, freq=10)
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

def soap_factory(groups, cfg):
    # NNx hands groups with "lr"/"weight_decay" keys (src/nnx/optimizers.py:327-335); this SOAP reads "wd",
    # so without the rename the run's weight_decay would be silently ignored (SOAP's own default 0.01 applies).
    return SOAP([dict({k: v for k, v in g.items() if k != "weight_decay"}, wd=g["weight_decay"]) for g in groups],
                betas=tuple(cfg["betas"]), freq=cfg["freq"])

register_optimizer_factory("arch_b.soap", 1, soap_factory, replace=True)
OPTIM = NNOptimFactoryParams(factory=OptimizerFactorySpec("arch_b.soap", 1, {"betas": [0.95, 0.95], "freq": 10}),
                             max_lr=LR, weight_decay=0.0)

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
NAME = "SOAP"
EXTRA_CALLBACKS = ()
EVAL_WRAP = lambda f: f

def POST_CHECKS(m, twin, run, raw_opt):
    import glob
    st = [s for s in raw_opt.state.values() if "QL" in s]
    print(f"SOAP state: {len(st)} preconditioned matrices, basis refreshed every 10 steps (t={st[0]['t']}); "
          f"QL orthogonal: {torch.allclose(st[0]['QL'].T @ st[0]['QL'], torch.eye(st[0]['QL'].shape[0]), atol=1e-4)}")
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
    al, _ = raw_train(copy.deepcopy(twin0), lambda m: torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0), SEQ, EPOCHS)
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
