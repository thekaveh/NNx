"""Core 10 -- Dynamic Tanh / Dynamic erf (normalization-free transformers): research code vs NNx today.

Run: PYTHONPATH=<nnx-develop>/src python 10_dyt.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 10), #@raw = research glue + raw loop,
#@nnx = NNx-today glue that replaces #@raw.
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
class DyT(nn.Module):
    """Drop-in replacement for LayerNorm/RMSNorm: weight * tanh(alpha * x) + bias,
    alpha a learnable scalar (Zhu et al., CVPR 2025)."""
    def __init__(self, dim, alpha_init=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), alpha_init))
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias

class Derf(nn.Module):
    """weight * erf(alpha * x + s) + bias with learnable scalars alpha, s
    (Chen et al., 'Stronger Normalization-Free Transformers', CVPR 2026)."""
    def __init__(self, dim, alpha_init=0.5):
        super().__init__()
        self.alpha, self.s = nn.Parameter(torch.full((1,), alpha_init)), nn.Parameter(torch.zeros(1))
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        return torch.erf(self.alpha * x + self.s) * self.weight + self.bias

def replace_norms(module, make=lambda d: DyT(d)):
    """Swap every LayerNorm/RMSNorm in a model for DyT (or Derf)."""
    for name, child in module.named_children():
        if isinstance(child, (nn.LayerNorm, nn.RMSNorm)):
            setattr(module, name, make(child.normalized_shape[-1]))
        else:
            replace_norms(child, make)
    return module
#@core-end

#@raw-begin
class ResearchLM(nn.Module):                 # research repos apply replace_norms to their own pre-norm decoder
    def __init__(self, vocab, d, n_layers=2, heads=4):
        super().__init__()
        self.emb, self.head = nn.Embedding(vocab, d), nn.Linear(d, vocab, bias=False)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
                                    for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
    def forward(self, tok):
        h, T = self.emb(tok), tok.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        for b in self.blocks:
            h = b(h, src_mask=mask)
        return self.head(self.norm(h))

def raw_train(model, seqs, epochs, lr, batch=BATCH, stamps=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(epochs):
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    return losses
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams,
                 Losses, ModelSpec, register_model_factory, NNCheckpoint, Checkpoints, set_seed)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.net.vit_nn import ViTNN
from nnx.nn.net.transformer_layers import RMSNorm as NNxRMSNorm
from nnx.nn.callbacks import Callback
from nnx.lm_tasks import CausalLMTask

NORMS = {"rmsnorm": None, "dyt": DyT, "derf": Derf}

def swap_nnx_norms(module, kind, alpha=0.5):
    """NNx's decoder and ViT use their own RMSNorm class (src/nnx/nn/net/transformer_layers.py:39-68),
    which is neither nn.RMSNorm nor has .normalized_shape, so the research replace_norms misses it."""
    for name, child in module.named_children():
        if isinstance(child, NNxRMSNorm) and NORMS[kind] is not None:  # not in NNx yet: P-TFM-OPTS norm="dyt"/"derf"
            setattr(module, name, NORMS[kind](child.weight.shape[0], alpha_init=alpha))
        else:
            swap_nnx_norms(child, kind, alpha)
    return module

def lm_factory(cfg):
    p = NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"], n_layers=2,
                            d_model=cfg["d"], n_heads=4, max_seq_len=cfg["T"], hidden_dims=None, dropout_prob=0.0)
    return swap_nnx_norms(TransformerNN(p), cfg["norm"], cfg.get("alpha", 0.5))

class ViTClassifier(nn.Module):              # not in NNx yet: Nets.VIT builds an encoder only (src/nnx/nn/enum/nets.py:87-101),
    def __init__(self, norm):                # it returns (B, 1+patches, d) tokens and has no classification head
        super().__init__()
        self.vit = swap_nnx_norms(ViTNN(image_size=8, patch_size=4, in_channels=1, d_model=16, n_layers=2, n_heads=2), norm)
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        return self.head(self.vit(x)[:, 0])

def vit_factory(cfg):
    return ViTClassifier(cfg["norm"])

register_model_factory("arch_b.lm_norm", 1, lm_factory, replace=True)
register_model_factory("arch_b.vit_norm", 1, vit_factory, replace=True)
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def nnx_train(norm, epochs, val=True, callbacks=(), alpha=0.5):
    cfg = {"vocab": V, "d": D, "T": T, "norm": norm, "alpha": alpha}
    model = NNModel(params=NNModelParams(net=ModelSpec("arch_b.lm_norm", 1, cfg, seed=0), loss=Losses.CROSS_ENTROPY))
    params = NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, scheduler=CONST_LR,
                           train_loader=DataLoader(TensorDataset(SEQ), batch_size=BATCH),
                           val_loader=DataLoader(TensorDataset(VAL), batch_size=32) if val else None,
                           optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build())
    run = quiet(model.train, params=params, objective=task.objective(),
                eval_step_fn=task.eval_step() if val else None, callbacks=list(callbacks))
    return model, run
#@nnx-end

class StepClock(Callback):                   # timing probe: process_time at every committed update
    distributed = "all"
    def __init__(self): self.stamps = []
    def on_optimizer_update(self, ctx, event): self.stamps.append(time.process_time())
    def on_epoch_end(self, ctx): self.stamps.append(None)

def steady(stamps):                          # median within-epoch interval between updates
    d = [b - a for a, b in zip(stamps, stamps[1:]) if a is not None and b is not None]
    return statistics.median(d)

if __name__ == "__main__":
    print("== (a) research reference: replace_norms(ResearchLM) + raw AdamW loop")
    for kind in ("layernorm", "dyt", "derf"):
        torch.manual_seed(0)
        ref = ResearchLM(V, D)
        if kind != "layernorm":
            replace_norms(ref, NORMS[kind])
        rl = raw_train(ref, SEQ, EPOCHS, LR)
        print(f"  {kind:9s} raw loss {rl[0]:.4f} -> {rl[-1]:.4f}")

    print("== the research helper on NNx's own TransformerNN:")
    tn = lm_factory({"vocab": V, "d": D, "T": T, "norm": "rmsnorm"})
    replace_norms(tn)
    print("  norms replaced by replace_norms():", sum(isinstance(m, DyT) for m in tn.modules()),
          "| NNx RMSNorm modules left:", sum(isinstance(m, NNxRMSNorm) for m in tn.modules()))

    print("== (b) NNx today: DyT/Derf inside TransformerNN via a registered factory + CausalLMTask")
    runs = {}
    for kind, alpha in (("rmsnorm", 0.5), ("dyt", 0.5), ("derf", 0.5), ("dyt", 2.0), ("derf", 2.0)):
        model, run = nnx_train(kind, EPOCHS, alpha=alpha)
        runs.setdefault(kind, (model, run))
        v = run.idps[-1].val_edp
        print(f"  {kind:5s} a0={alpha}: train loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f} | "
              f"val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f} | "
              f"norm modules: {sorted({type(m).__name__ for m in model.net.modules() if type(m).__name__ in ('RMSNorm', 'DyT', 'Derf')})}")
    model, run = runs["dyt"]
    alphas = [round(m.alpha.item(), 4) for m in model.net.modules() if isinstance(m, DyT)]
    print("  learned DyT alphas (init 0.5):", alphas)

    print("== DyT in NNx's ViT (factory over ViTNN), default supervised step, 8x8 toy images")
    set_seed(0)
    y = torch.randint(0, 2, (512,)); X = torch.randn(512, 1, 8, 8); X[y == 1, :, :, :4] += 1.0   # bright left half = class 1
    for kind in ("rmsnorm", "dyt", "derf"):
        vm = NNModel(params=NNModelParams(net=ModelSpec("arch_b.vit_norm", 1, {"norm": kind}, seed=0), loss=Losses.CROSS_ENTROPY))
        set_seed(0)
        quiet(vm.train, params=NNTrainParams(n_epochs=8, seed=0, overwrite_existing=True, scheduler=CONST_LR,
                                             train_loader=DataLoader(TensorDataset(X[:384], y[:384]), batch_size=64),
                                             optim=NNOptimParams.builder().adamw(max_lr=3e-3, weight_decay=0.0).build()))
        e = vm.evaluate(DataLoader(TensorDataset(X[384:], y[384:]), batch_size=128))
        print(f"  ViT {kind:8s} held-out acc {e.accuracy:.3f} loss {e.loss:.4f}")

    print("== parity (DyT LM): same factory + seed, raw PyTorch loop vs NNx loop")
    model, run = runs["dyt"]
    losses = [i.train_edp.loss for i in run.idps]
    torch.manual_seed(0)
    twin = lm_factory({"vocab": V, "d": D, "T": T, "norm": "dyt"})
    tl = raw_train(twin, SEQ, EPOCHS, LR)
    print(f"  max |loss_nnx - loss_raw| over {len(tl)} steps = {max(abs(a - b) for a, b in zip(losses, tl)):.2e}; "
          f"max |param diff| = {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), model.net.state_dict().values())):.2e}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    with torch.no_grad():
        print("  rebuilt from LAST:", type(re.net).__name__, "same logits:", torch.allclose(re.net(VAL[:4, :-1]), model.net(VAL[:4, :-1])))

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    for kind in ("rmsnorm", "dyt"):
        raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
        for _ in range(5):
            torch.manual_seed(0); m = lm_factory({"vocab": V, "d": D, "T": T, "norm": kind}); st = []
            t = time.process_time(); raw_train(m, SEQ, EPOCHS, LR, stamps=st); raw_tot.append(time.process_time() - t)
            raw_ss.append(steady(st))
            clk = StepClock()
            t = time.process_time(); nnx_train(kind, EPOCHS, val=False, callbacks=[clk]); nnx_tot.append(time.process_time() - t)
            nnx_ss.append(steady(clk.stamps))
        n = len(losses)
        print(f"  {kind:8s} amortized/step raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
              f"steady-state raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    x = torch.randn(64, 16, 256)
    for name, mod in (("nn.RMSNorm", nn.RMSNorm(256)), ("NNx RMSNorm", NNxRMSNorm(256)), ("DyT", DyT(256)), ("Derf", Derf(256))):
        ts = []
        for _ in range(5):
            t = time.process_time()
            for _ in range(50):
                mod(x).sum().backward()
            ts.append((time.process_time() - t) / 50)
        print(f"  norm fwd+bwd (64x16x256): {name:11s} {1e3 * min(ts):.3f} ms")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research model+loop {loc('raw')} | NNx glue {loc('nnx')}")
