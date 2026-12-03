"""Core 14 -- Muon (+ RMS matching, + MuonClip QK-clip) vs torch.optim.Muon (torch 2.15): research code vs NNx today.

Run: PYTHONPATH=<nnx-develop>/src python 14_muon.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 14), #@raw = research routing + raw loop,
#@nnx = NNx-today glue that replaces #@raw (three routing variants A/B/C + QK-clip callback).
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
MUON_LR, ADAM_LR = 0.02, 3e-3
SEQ = lm_data(V=V, T=T)
VAL = lm_data(n=32, V=V, T=T, seed=1)


#@core-begin
def newton_schulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz iteration ~ U V^T of G = U S V^T (Jordan et al. 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)

class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Groups with use_muon=True: momentum -> orthogonalise -> scaled step (2-D hidden
    weights only). Other groups (embeddings, head, norms, biases): AdamW.
    rms_match=True uses Moonshot's 0.2*sqrt(max(A,B)) scale so AdamW lr/wd transfer."""
    def __init__(self, groups, lr=0.02, momentum=0.95, wd=0.01, betas=(0.9, 0.95), eps=1e-8, rms_match=False):
        super().__init__(groups, dict(lr=lr, momentum=momentum, weight_decay=wd, betas=betas,
                                      eps=eps, use_muon=False, rms_match=rms_match))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in (p for p in g["params"] if p.grad is not None):
                st = self.state[p]
                p.mul_(1 - g["lr"] * g["weight_decay"])          # decoupled weight decay
                if g["use_muon"]:
                    buf = st.setdefault("buf", torch.zeros_like(p))
                    buf.lerp_(p.grad, 1 - g["momentum"])
                    u = newton_schulz5(p.grad.lerp(buf, g["momentum"]))  # Nesterov
                    A, B = p.shape
                    scale = 0.2 * math.sqrt(max(A, B)) if g["rms_match"] else max(1, A / B) ** 0.5
                    p.add_(u, alpha=-g["lr"] * scale)
                else:
                    st["t"] = st.get("t", 0) + 1
                    m = st.setdefault("m", torch.zeros_like(p)); v = st.setdefault("v", torch.zeros_like(p))
                    b1, b2 = g["betas"]
                    m.lerp_(p.grad, 1 - b1); v.lerp_(p.grad.square(), 1 - b2)
                    mh, vh = m / (1 - b1 ** st["t"]), v / (1 - b2 ** st["t"])
                    p.addcdiv_(mh, vh.sqrt() + g["eps"], value=-g["lr"])

@torch.no_grad()
def qk_clip(w_q, w_k, max_logit_per_head, n_heads, tau=100.0):
    """MuonClip (Kimi K2): after the step, for heads whose max pre-softmax logit
    exceeded tau, rescale W_q and W_k rows of that head by sqrt(tau / max_logit)."""
    gamma = (tau / max_logit_per_head.clamp(min=tau)).sqrt()    # 1 for heads under tau
    for w in (w_q, w_k):                                         # (H*dh, D) rows grouped by head
        w.view(n_heads, -1, w.shape[-1]).mul_(gamma.view(-1, 1, 1))
#@core-end

#@raw-begin
def research_split(net):                     # Keller / Moonshot routing: Muon = hidden 2-D, AdamW = embed/head/norms
    hidden = lambda n, p: p.ndim == 2 and "embed" not in n and "head" not in n
    return ([p for n, p in net.named_parameters() if hidden(n, p)], [p for n, p in net.named_parameters() if not hidden(n, p)])

def raw_train(model, make_opts, seqs, epochs, batch=BATCH, stamps=None, after_step=None):
    opts = make_opts(model)
    losses = []
    for _ in range(epochs):
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1))
            for o in opts: o.zero_grad()
            loss.backward()
            for o in opts: o.step()
            if after_step: after_step(model)
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    return losses

core_hybrid = lambda m: [MuonWithAuxAdamW([dict(params=research_split(m)[0], use_muon=True, lr=MUON_LR, weight_decay=0.0),
                                           dict(params=research_split(m)[1], lr=ADAM_LR, weight_decay=0.0)])]
torch_pair = lambda m: [torch.optim.Muon(research_split(m)[0], lr=MUON_LR, weight_decay=0.0),
                        torch.optim.AdamW(research_split(m)[1], lr=ADAM_LR, betas=(0.9, 0.95), weight_decay=0.0)]
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams, Nets,
                 Losses, Trainer, NNTrainerParams, NNParamGroupSpec, NNOptimFactoryParams, OptimizerFactorySpec,
                 register_optimizer_factory, set_seed)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.net.transformer_layers import apply_rotary
from nnx.nn.callbacks import Callback
from nnx.nn.nn_model import EvalStepContext
from nnx.lm_tasks import CausalLMTask

# (A) one optimizer, NNModel.train: the factory sees tensors only (src/nnx/optimizers.py:316-335), so it can split by rank
def muon_by_ndim(groups, cfg):               # not in NNx yet: P-NAMED-PARAMS -- tok_embed (2-D) is sent to Muon here
    out = []
    for g in groups:
        out.append(dict(params=[p for p in g["params"] if p.ndim == 2], lr=g["lr"], weight_decay=g["weight_decay"], use_muon=True))
        out.append(dict(params=[p for p in g["params"] if p.ndim != 2], lr=cfg["adam_lr"], weight_decay=0.0))
    return MuonWithAuxAdamW([g for g in out if g["params"]])

# (B) one optimizer, NNModel.train: route by NNParamGroupSpec order -- build_param_groups emits spec buckets in order and
# the unmatched default bucket LAST (src/nnx/finetune/param_groups.py:209-241); empty buckets are dropped (209-211).
def muon_by_spec_order(groups, cfg):         # not in NNx yet: P-NAMED-PARAMS -- positional convention, refuses if it breaks
    *adam, muon = groups
    if len(adam) != cfg["n_adam_specs"] or any(p.ndim != 2 for p in muon["params"]):
        raise ValueError("routing convention broken: a spec matched nothing or a non-2-D param reached Muon")
    return MuonWithAuxAdamW([dict(muon, use_muon=True)] + [dict(g, weight_decay=0.0) for g in adam])

# (C) Trainer: two optimizers scoped by globs (strict ownership, src/nnx/optimizers.py:372-418), torch.optim.Muon as a factory
def torch_muon(groups, cfg):
    return torch.optim.Muon(groups, adjust_lr_fn=cfg.get("adjust_lr_fn"))

for fid, fn in (("arch_b.muon_ndim", muon_by_ndim), ("arch_b.muon_spec_order", muon_by_spec_order), ("torch.muon", torch_muon)):
    register_optimizer_factory(fid, 1, fn, replace=True)

class QKClip(Callback):
    """MuonClip on NNx's MultiHeadCausalAttention: a forward hook recomputes the per-head max pre-softmax logit
    (NNx's SDPA path never materialises scores, transformer_layers.py:198-208); after each committed Muon update
    the fused w_qkv's q- and k-row blocks are rescaled."""
    distributed = "all"
    def __init__(self, tau): self.tau, self.hooks, self.clipped = tau, [], 0
    def on_train_begin(self, ctx):
        for blk in ctx.model.net.blocks:     # not in NNx yet: attention does not report max logits
            self.hooks.append(blk.attn.register_forward_hook(self._record))
    @staticmethod
    @torch.no_grad()
    def _record(mod, args, out):
        x = args[0]; b, t, d = x.shape
        q, k, _ = mod.w_qkv(x).chunk(3, -1)
        cos, sin = mod.rope(seq_len=t)
        q, k = (apply_rotary(z.view(b, t, mod.n_heads, mod.head_dim).transpose(1, 2), cos, sin) for z in (q, k))
        s = (q @ k.transpose(-1, -2) / mod.head_dim ** 0.5).masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))
        mod.max_logit = s.amax(dim=(0, 2, 3))
    def on_optimizer_update(self, ctx, event):
        if event.optimizer not in ("muon", "default"):
            return
        for blk in ctx.model.net.blocks:
            a = blk.attn; w = a.w_qkv.weight.data
            self.clipped += int((a.max_logit > self.tau).sum())
            qk_clip(w[:a.d_model], w[a.d_model:2 * a.d_model], a.max_logit, a.n_heads, tau=self.tau)
    def on_train_end(self, ctx):
        for h in self.hooks: h.remove()

CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")
NET = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=D, n_heads=4, max_seq_len=T,
                          hidden_dims=None, dropout_prob=0.0)
MUON_GLOBS = [NNParamGroupSpec(name_pattern="blocks.*.attn.w_*"), NNParamGroupSpec(name_pattern="blocks.*.ffn.*")]
ADAM_GLOBS = [NNParamGroupSpec(name_pattern="tok_embed.*"), NNParamGroupSpec(name_pattern="*norm*")]
ADAM_SPECS = [NNParamGroupSpec(name_pattern="tok_embed.*", lr=ADAM_LR, weight_decay=0.0),   # (B): AdamW lr via the spec
              NNParamGroupSpec(name_pattern="*norm*", lr=ADAM_LR, weight_decay=0.0)]

def new_lm():
    set_seed(0)
    return NNModel(net_params=NET, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))

def loader():
    return DataLoader(TensorDataset(SEQ), batch_size=BATCH)

def train_single(model, factory_id, param_groups=None, cfg=None, callbacks=(), epochs=EPOCHS):
    optim = NNOptimFactoryParams(factory=OptimizerFactorySpec(factory_id, 1, cfg or {"adam_lr": ADAM_LR}), max_lr=MUON_LR,
                                 weight_decay=0.0, param_groups=param_groups)
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, scheduler=CONST_LR,
                                                   train_loader=loader(), optim=optim),
                 objective=task.objective(), callbacks=list(callbacks))

def train_trainer(model, adjust=None, muon_lr=MUON_LR, adam_lr=ADAM_LR, callbacks=(), epochs=EPOCHS):
    optims = {"muon": NNOptimFactoryParams(factory=OptimizerFactorySpec("torch.muon", 1, {"adjust_lr_fn": adjust}),
                                           max_lr=muon_lr, weight_decay=0.0, param_groups=MUON_GLOBS),
              "adamw": NNOptimParams.builder().adamw(max_lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.0).param_groups(ADAM_GLOBS).build()}
    params = NNTrainerParams(n_epochs=epochs, seed=0, overwrite_existing=True, optims=optims, train_loader=loader(),
                             schedulers={"muon": CONST_LR, "adamw": CONST_LR})
    return quiet(Trainer(model).train, params=params, objective=task.objective(), callbacks=list(callbacks))

def val_nll(model):                          # not in NNx yet: Trainer.train has no eval_step_fn (trainer.py:317-327; it validates with _default_validation, 871-873)
    return task.eval_step()(EvalStepContext(model=model, val_loader=DataLoader(TensorDataset(VAL), batch_size=32),
                                            extra_metrics=None, epoch_idx=0))
#@nnx-end

def routing(opt, net):
    names = {id(p): n for n, p in net.named_parameters()}
    return {k: sorted(names[id(p)] for g in opt.param_groups if g.get("use_muon", isinstance(opt, torch.optim.Muon)) == (k == "muon")
                      for p in g["params"]) for k in ("muon", "adamw")}

class StepClock(Callback):                   # timing probe: process_time at every committed update
    distributed = "all"
    def __init__(self): self.stamps = []
    def on_optimizer_update(self, ctx, event):
        if event.optimizer in ("default", "muon"): self.stamps.append(time.process_time())  # once per update
    def on_epoch_end(self, ctx): self.stamps.append(None)

def steady(stamps):                          # median within-epoch interval between updates
    d = [b - a for a, b in zip(stamps, stamps[1:]) if a is not None and b is not None]
    return statistics.median(d)


if __name__ == "__main__":
    print("== (a) research reference: raw loop, name-routed groups; core Muon+AdamW vs torch.optim.Muon + torch AdamW")
    twin0 = copy.deepcopy(new_lm().net)
    rl_core = raw_train(copy.deepcopy(twin0), core_hybrid, SEQ, EPOCHS)
    rl_torch = raw_train(copy.deepcopy(twin0), torch_pair, SEQ, EPOCHS)
    print(f"core hybrid  loss {rl_core[0]:.4f} -> {rl_core[-1]:.4f} | torch pair loss {rl_torch[0]:.4f} -> {rl_torch[-1]:.4f} | "
          f"max |delta loss| core vs torch over {len(rl_core)} steps {max(abs(a - b) for a, b in zip(rl_core, rl_torch)):.2e}")
    torch.manual_seed(2)
    p1 = nn.Parameter(torch.randn(96, 32)); p2 = nn.Parameter(p1.detach().clone()); g = torch.randn(96, 32)
    p1.grad, p2.grad = g.clone(), g.clone()
    MuonWithAuxAdamW([dict(params=[p1], use_muon=True)], lr=0.02, wd=0.0).step(); torch.optim.Muon([p2], lr=0.02, weight_decay=0.0).step()
    print(f"one step, 96x32: core vs torch.optim.Muon max |dW| {(p1 - p2).abs().max():.2e} (step size {(p2.detach() - p1.detach()).abs().max() / 0.02:.2e} x lr)")
    try:
        torch.optim.Muon(new_lm().net.parameters())
    except ValueError as e:
        print("torch.optim.Muon over every parameter:", e)

    print("== (b-A) NNx today, NNModel.train + factory splitting by tensor rank (no names available)")
    from nnx.optimizers import build_optimizer
    m = new_lm(); run = train_single(m, "arch_b.muon_ndim")
    opt = build_optimizer(m.net, NNOptimFactoryParams(factory=OptimizerFactorySpec("arch_b.muon_ndim", 1, {"adam_lr": ADAM_LR}), max_lr=MUON_LR))
    print("  routed to Muon:", routing(opt, m.net)["muon"])
    print(f"  -> tok_embed.weight (tied LM head) is orthogonalised by Muon | loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}")

    print("== (b-B) NNx today, NNModel.train + factory routing by NNParamGroupSpec order (default bucket last)")
    m = new_lm(); run = train_single(m, "arch_b.muon_spec_order", ADAM_SPECS, {"n_adam_specs": 2})
    opt = build_optimizer(m.net, NNOptimFactoryParams(factory=OptimizerFactorySpec("arch_b.muon_spec_order", 1, {"n_adam_specs": 2}),
                                                     max_lr=MUON_LR, param_groups=ADAM_SPECS))
    print("  routing: adamw =", routing(opt, m.net)["adamw"], f"| loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}")
    lb = [i.train_edp.loss for i in run.idps]
    print(f"  parity vs raw core hybrid (same init, same routing): max |delta loss| {max(abs(a - b) for a, b in zip(lb, rl_core)):.2e}")
    try:
        train_single(new_lm(), "arch_b.muon_spec_order", [NNParamGroupSpec(name_pattern="no_such.*")] + ADAM_SPECS, {"n_adam_specs": 3})
    except ValueError as e:
        print("  a spec that matches nothing breaks the convention ->", str(e)[:90])

    print("== (b-C) NNx today, Trainer: Muon (torch.optim.Muon factory) on hidden matrices + built-in AdamW on embed/norms")
    m = new_lm(); twin = copy.deepcopy(m.net)
    run = train_trainer(m)
    lc = [i.train_edp.loss for i in run.idps]
    v = val_nll(m)
    print(f"  loss {lc[0]:.4f} -> {lc[-1]:.4f} | val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    tl = raw_train(twin, torch_pair, SEQ, EPOCHS)
    print(f"  parity vs raw torch.optim.Muon + AdamW loop (bf16 Newton-Schulz): max |delta loss| {max(abs(a - b) for a, b in zip(lc, tl)):.2e}, "
          f"max |param diff| {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), m.net.state_dict().values())):.2e}")
    import torch.optim._muon as _tm                # same check with an fp32 Newton-Schulz: bf16 rounding amplifies ~1e-7 loss-kernel differences
    bf16_ns = _tm._zeropower_via_newtonschulz
    def fp32_ns(grad, ns_coefficients, ns_steps, eps):
        a, b, c = ns_coefficients; X = grad.float().clone(); tall = grad.size(0) > grad.size(1)
        X = X.T if tall else X; X = X / X.norm().clamp(min=eps)
        for _ in range(ns_steps):
            A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
        return X.T if tall else X
    _tm._zeropower_via_newtonschulz = fp32_ns
    m = new_lm(); twin = copy.deepcopy(m.net); lc32 = [i.train_edp.loss for i in train_trainer(m).idps]; tl32 = raw_train(twin, torch_pair, SEQ, EPOCHS)
    _tm._zeropower_via_newtonschulz = bf16_ns
    print(f"  parity with fp32 Newton-Schulz: max |delta loss| {max(abs(a - b) for a, b in zip(lc32, tl32)):.2e}, "
          f"max |param diff| {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), m.net.state_dict().values())):.2e}")
    m = new_lm(); run = train_trainer(m, adjust="match_rms_adamw", muon_lr=ADAM_LR)
    print(f"  RMS-matched Muon (adjust_lr_fn='match_rms_adamw', AdamW lr {ADAM_LR} for both): loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}")
    adam_only = new_lm()
    r = quiet(adam_only.train, params=NNTrainParams(n_epochs=EPOCHS, seed=0, overwrite_existing=True, scheduler=CONST_LR, train_loader=loader(),
                                                     optim=NNOptimParams.builder().adamw(max_lr=ADAM_LR, weight_decay=0.0).build()),
              objective=task.objective())
    print(f"  baseline AdamW only (NNModel.train): loss {r.idps[0].train_edp.loss:.4f} -> {r.idps[-1].train_edp.loss:.4f}")

    print("== MuonClip: QK-clip callback after each committed Muon update (Trainer objective run), tau=1.0 to force clipping")
    m = new_lm(); clip = QKClip(tau=1.0)
    run = train_trainer(m, callbacks=[clip])
    with torch.no_grad():
        m.net(VAL[:8, :-1])
    print(f"  head-updates clipped: {clip.clipped} | max logit per head after training: "
          f"{[round(x, 3) for b in m.net.blocks for x in b.attn.max_logit.tolist()]} | loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}")

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    res = {}
    for name, nnx_fn, raw_opts in (("NNModel.train (B)", lambda mm, c: train_single(mm, "arch_b.muon_spec_order", ADAM_SPECS, {"n_adam_specs": 2}, callbacks=[c]), core_hybrid),
                                   ("Trainer (C)", lambda mm, c: train_trainer(mm, callbacks=[c]), torch_pair)):
        raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
        for _ in range(5):
            st = []; mm = copy.deepcopy(twin0)
            t = time.process_time(); raw_train(mm, raw_opts, SEQ, EPOCHS, stamps=st); raw_tot.append(time.process_time() - t)
            raw_ss.append(steady(st))
            mm = new_lm(); clk = StepClock()
            t = time.process_time(); nnx_fn(mm, clk); nnx_tot.append(time.process_time() - t)
            nnx_ss.append(steady(clk.stamps))
        n = len(lc)
        print(f"  {name:18s} amortized/step raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
              f"steady-state raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research routing+loop {loc('raw')} | NNx glue {loc('nnx')}")
