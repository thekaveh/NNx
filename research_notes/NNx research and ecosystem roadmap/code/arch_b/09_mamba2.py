"""Core 9 -- Mamba-2 (SSD) mixer: research code vs NNx today (develop 5235014f).

Run (from any scratch dir; NNx writes ./runs):
  PYTHONPATH=<nnx-develop>/src python 09_mamba2.py
Sections: #@core = research core (verbatim from cores.py, Core 9), #@raw = research model
assembly + raw PyTorch loop, #@nnx = NNx-today glue that replaces #@raw.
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
def ssd_scan(x, dt, A, Bm, Cm):
    """h_t = exp(dt_t*A) h_{t-1} + dt_t x_t B_t^T ;  y_t = h_t C_t.
    x: (b,T,H,P); dt: (b,T,H); A: (H,) negative; Bm, Cm: (b,T,N) (one group)."""
    b, T, H, P = x.shape
    h = x.new_zeros(b, H, P, Bm.shape[-1])
    ys = []
    for t in range(T):
        h = h * torch.exp(dt[:, t] * A)[..., None, None] \
            + (dt[:, t, :, None] * x[:, t])[..., None] * Bm[:, t, None, None, :]
        ys.append((h * Cm[:, t, None, None, :]).sum(-1))
    return torch.stack(ys, 1)                                    # (b, T, H, P)

class Mamba2Mixer(nn.Module):
    def __init__(self, d_model, n_heads=4, head_dim=16, d_state=16, conv=4):
        super().__init__()
        self.h, self.p, self.n = n_heads, head_dim, d_state
        d_in = n_heads * head_dim
        self.in_proj = nn.Linear(d_model, 2 * d_in + 2 * d_state + n_heads, bias=False)  # z,x,B,C,dt
        c = d_in + 2 * d_state
        self.conv = nn.Conv1d(c, c, conv, groups=c, padding=conv - 1)
        self.A_log = nn.Parameter(torch.empty(n_heads).uniform_(1, 16).log())
        self.dt_bias = nn.Parameter(torch.zeros(n_heads))
        self.D = nn.Parameter(torch.ones(n_heads))
        self.norm, self.out_proj = nn.RMSNorm(d_in), nn.Linear(d_in, d_model, bias=False)

    def forward(self, u):                                        # (B, T, D)
        Bsz, T, _ = u.shape
        z, xBC, dt = self.in_proj(u).split([self.h * self.p, self.h * self.p + 2 * self.n, self.h], -1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
        x, Bm, Cm = xBC.split([self.h * self.p, self.n, self.n], -1)
        x = x.view(Bsz, T, self.h, self.p)
        y = ssd_scan(x, F.softplus(dt + self.dt_bias), -self.A_log.exp(), Bm, Cm)
        y = (y + self.D[:, None] * x).reshape(Bsz, T, -1)
        return self.out_proj(self.norm(y) * F.silu(z))           # gated RMSNorm
#@core-end

#@raw-begin
class ResearchLM(nn.Module):                 # what a research repo ships around the mixer
    def __init__(self, vocab, d, pattern, heads=4):
        super().__init__()
        self.emb, self.head, self.norm = nn.Embedding(vocab, d), nn.Linear(d, vocab, bias=False), nn.RMSNorm(d)
        self.n1 = nn.ModuleList(nn.RMSNorm(d) for _ in pattern)
        self.n2 = nn.ModuleList(nn.RMSNorm(d) for _ in pattern)
        self.mix = nn.ModuleList(Mamba2Mixer(d, n_heads=2, head_dim=16, d_state=8) if k == "mamba2"
                                 else nn.MultiheadAttention(d, heads, batch_first=True) for k in pattern)
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)) for _ in pattern)
    def forward(self, tok):
        h, T = self.emb(tok), tok.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        for n1, mix, n2, mlp in zip(self.n1, self.mix, self.n2, self.mlp):
            a = n1(h)
            h = h + (mix(a) if isinstance(mix, Mamba2Mixer) else mix(a, a, a, attn_mask=mask, need_weights=False)[0])
            h = h + mlp(n2(h))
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
        if stamps is not None: stamps.append(None)              # epoch boundary
    return losses
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams,
                 Losses, ModelSpec, register_model_factory, NNCheckpoint, Checkpoints, GenerativeNNModel)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.callbacks import Callback
from nnx.lm_tasks import CausalLMTask

class MixerAsAttention(nn.Module):
    """TransformerBlock calls block.attn(x, past_kv=, use_cache=) -> (out, new_kv)
    (src/nnx/nn/net/transformer_layers.py:352-361); this adapter makes any (B,T,D)->(B,T,D)
    sequence mixer fit that seam."""
    def __init__(self, mixer):
        super().__init__(); self.mixer = mixer
    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:  # not in NNx yet: P-STATE-CACHE -- the cache is a (k, v) pair per layer, an SSM needs (conv, ssm) state
            raise NotImplementedError("no recurrent-state cache for Mamba-2 layers in NNx")
        return self.mixer(x), None

def hybrid_lm(cfg):                          # registered factory -> portable (rebuilds from checkpoints)
    p = NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"],
                            n_layers=len(cfg["pattern"]), d_model=cfg["d"], n_heads=cfg["heads"],
                            max_seq_len=cfg["T"], hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    for blk, kind in zip(net.blocks, cfg["pattern"]):      # not in NNx yet: P-TFM-OPTS per-layer mixer pattern
        if kind == "mamba2":
            blk.attn = MixerAsAttention(Mamba2Mixer(cfg["d"], n_heads=2, head_dim=16, d_state=8))
    return net

register_model_factory("arch_b.hybrid_mamba2_lm", 1, hybrid_lm, replace=True)
CFG = {"vocab": V, "d": D, "heads": 4, "T": T, "pattern": ["mamba2", "attention"]}
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def nnx_train(epochs, val=True, callbacks=()):
    model = NNModel(params=NNModelParams(net=ModelSpec("arch_b.hybrid_mamba2_lm", 1, CFG, seed=0), loss=Losses.CROSS_ENTROPY))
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
    print("== (a) research reference: ResearchLM(Mamba2Mixer + MHA) + raw AdamW loop")
    torch.manual_seed(0)
    ref = ResearchLM(V, D, ["mamba2", "attention"])
    rl = raw_train(ref, SEQ, EPOCHS, LR)
    print(f"raw loss first {rl[0]:.4f} -> last {rl[-1]:.4f} ({len(rl)} steps)")

    print("== (b) NNx today: Mamba-2 mixer inside TransformerNN blocks via a registered factory + CausalLMTask")
    model, run = nnx_train(EPOCHS)
    losses = [i.train_edp.loss for i in run.idps]
    v = run.idps[-1].val_edp
    print(f"nnx loss first {losses[0]:.4f} -> last {losses[-1]:.4f} ({len(losses)} steps); "
          f"val nll {v.loss:.4f} ppl {v.metrics['perplexity']:.3f} tok_acc {v.metrics['token_accuracy']:.3f}")
    print("block types:", [type(b.attn).__name__ for b in model.net.blocks],
          "| params:", sum(p.numel() for p in model.net.parameters()))

    print("== parity: same factory + seed, raw PyTorch loop vs NNx loop")
    torch.manual_seed(0)
    twin = hybrid_lm(CFG)
    nnx0 = NNModel(params=NNModelParams(net=ModelSpec("arch_b.hybrid_mamba2_lm", 1, CFG, seed=0), loss=Losses.CROSS_ENTROPY)).net
    same_init = all(torch.equal(a, b) for a, b in zip(twin.state_dict().values(), nnx0.state_dict().values()))
    tl = raw_train(twin, SEQ, EPOCHS, LR)
    print(f"identical init: {same_init}; max |loss_nnx - loss_raw| over {len(tl)} steps = "
          f"{max(abs(a - b) for a, b in zip(losses, tl)):.2e}; max |param diff| after training = "
          f"{max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), model.net.state_dict().values())):.2e}")

    print("== portability: rebuild from LAST checkpoint (registered factory, no pickled code)")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = VAL[:4, :-1]
    with torch.no_grad():
        print("rebuilt:", type(re.net).__name__, "same logits:", torch.allclose(re.net(x), model.net(x)))
    try:
        GenerativeNNModel(net_params=None, params=NNModelParams(net=ModelSpec("arch_b.hybrid_mamba2_lm", 1, CFG), loss=Losses.CROSS_ENTROPY))
    except TypeError as e:
        print("GenerativeNNModel refuses it:", e)
    try:
        model.net.forward_with_cache(x)
    except NotImplementedError as e:
        print("forward_with_cache:", e)

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
    for _ in range(5):
        torch.manual_seed(0); m = hybrid_lm(CFG); st = []
        t = time.process_time(); raw_train(m, SEQ, EPOCHS, LR, stamps=st); raw_tot.append(time.process_time() - t)
        raw_ss.append(steady(st))
        clk = StepClock()
        t = time.process_time(); nnx_train(EPOCHS, val=False, callbacks=[clk]); nnx_tot.append(time.process_time() - t)
        nnx_ss.append(steady(clk.stamps))
    n = len(losses)
    print(f"per step amortized (whole loop / {n} steps): raw {1e3 * min(raw_tot) / n:.2f} ms | NNx train() {1e3 * min(nnx_tot) / n:.2f} ms "
          f"({min(nnx_tot) / min(raw_tot):.2f}x)")
    print(f"per step steady-state (median within-epoch update interval): raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms "
          f"({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research model+loop {loc('raw')} | NNx glue {loc('nnx')}")
