"""Core 11 -- Differential attention (DIFF Transformer): research code vs NNx today (develop 5235014f).

Run: PYTHONPATH=<nnx-develop>/src python 11_diff_attention.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 11), #@raw = research model + raw loop,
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
class DiffAttention(nn.Module):
    """softmax(Q1K1^T) - lambda * softmax(Q2K2^T), per head pair; lambda is
    re-parameterised as exp(lq1.lk1) - exp(lq2.lk2) + lambda_init(layer)."""
    def __init__(self, d_model, n_heads, layer_idx):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads // 2       # n_heads differential heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        self.lq1, self.lk1, self.lq2, self.lk2 = (nn.Parameter(torch.randn(self.dh) * 0.1) for _ in range(4))
        self.subln = nn.RMSNorm(2 * self.dh, elementwise_affine=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, 2 * self.h, self.dh).transpose(1, 2)    # 2 sub-heads per head
        k = k.view(B, T, 2 * self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, 2 * self.dh).transpose(1, 2).repeat_interleave(2, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)       # (B, 2H, T, 2dh)
        a = a.view(B, self.h, 2, T, 2 * self.dh)
        lam = (torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum())
               + self.lambda_init)
        o = self.subln(a[:, :, 0] - lam * a[:, :, 1]) * (1 - self.lambda_init)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, D))
#@core-end

#@raw-begin
class ResearchLM(nn.Module):                 # the research repo's decoder around the attention module
    def __init__(self, vocab, d, n_layers=2, heads=2):
        super().__init__()
        self.emb, self.head, self.norm = nn.Embedding(vocab, d), nn.Linear(d, vocab, bias=False), nn.RMSNorm(d)
        self.n1 = nn.ModuleList(nn.RMSNorm(d) for _ in range(n_layers))
        self.n2 = nn.ModuleList(nn.RMSNorm(d) for _ in range(n_layers))
        self.attn = nn.ModuleList(DiffAttention(d, heads, i) for i in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)) for _ in range(n_layers))
    def forward(self, tok):
        h = self.emb(tok)
        for n1, attn, n2, mlp in zip(self.n1, self.attn, self.n2, self.mlp):
            h = h + attn(n1(h))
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
        if stamps is not None: stamps.append(None)
    return losses
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams,
                 Losses, ModelSpec, register_model_factory, NNCheckpoint, Checkpoints)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.callbacks import Callback
from nnx.lm_tasks import CausalLMTask

class AsBlockAttention(nn.Module):
    """Fits a (B,T,D)->(B,T,D) attention into TransformerBlock.attn(x, past_kv=, use_cache=) -> (out, kv)
    (src/nnx/nn/net/transformer_layers.py:352-361)."""
    def __init__(self, attn):
        super().__init__(); self.inner = attn
    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:  # not in NNx yet: the cache-validation in forward_with_cache assumes MHA (k, v) shapes (transformer_nn.py:151-180)
            raise NotImplementedError("DiffAttention has no KV-cache path in NNx")
        return self.inner(x), None

def diff_lm(cfg):
    p = NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"], n_layers=cfg["layers"],
                            d_model=cfg["d"], n_heads=4, max_seq_len=cfg["T"], hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    if cfg["attn"] == "diff":                # not in NNx yet: P-TFM-OPTS attention="diff" (needs layer_idx for lambda_init)
        for i, blk in enumerate(net.blocks):
            blk.attn = AsBlockAttention(DiffAttention(cfg["d"], cfg["diff_heads"], layer_idx=i))
    return net

register_model_factory("arch_b.diff_lm", 1, diff_lm, replace=True)
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def cfg_for(attn):
    return {"vocab": V, "d": D, "T": T, "layers": 2, "attn": attn, "diff_heads": 2}

def nnx_train(attn, epochs, val=True, callbacks=()):
    model = NNModel(params=NNModelParams(net=ModelSpec("arch_b.diff_lm", 1, cfg_for(attn), seed=0), loss=Losses.CROSS_ENTROPY))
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
    print("== (a) research reference: ResearchLM(DiffAttention) + raw AdamW loop")
    torch.manual_seed(0)
    rl = raw_train(ResearchLM(V, D), SEQ, EPOCHS, LR)
    print(f"raw loss first {rl[0]:.4f} -> last {rl[-1]:.4f} ({len(rl)} steps)")

    print("== (b) NNx today: DiffAttention in TransformerNN blocks via a registered factory + CausalLMTask")
    out = {}
    for attn in ("mha", "diff"):
        model, run = nnx_train(attn, EPOCHS)
        out[attn] = (model, run)
        v = run.idps[-1].val_edp
        print(f"  {attn:4s} train loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f} | val nll {v.loss:.4f} "
              f"tok_acc {v.metrics['token_accuracy']:.3f} | params {sum(p.numel() for p in model.net.parameters())}")
    model, run = out["diff"]
    lams = [round((torch.exp((b.attn.inner.lq1 * b.attn.inner.lk1).sum()) - torch.exp((b.attn.inner.lq2 * b.attn.inner.lk2).sum())
                   + b.attn.inner.lambda_init).item(), 4) for b in model.net.blocks]
    print("  learned lambda per layer:", lams, "| lambda_init:", [round(b.attn.inner.lambda_init, 4) for b in model.net.blocks])

    print("== parity: same factory + seed, raw PyTorch loop vs NNx loop")
    losses = [i.train_edp.loss for i in run.idps]
    torch.manual_seed(0)
    twin = diff_lm(cfg_for("diff"))
    tl = raw_train(twin, SEQ, EPOCHS, LR)
    print(f"  max |loss_nnx - loss_raw| over {len(tl)} steps = {max(abs(a - b) for a, b in zip(losses, tl)):.2e}; "
          f"max |param diff| = {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), model.net.state_dict().values())):.2e}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    with torch.no_grad():
        print("  rebuilt from LAST:", type(re.net).__name__, "same logits:", torch.allclose(re.net(VAL[:4, :-1]), model.net(VAL[:4, :-1])))
    try:
        model.net.forward_with_cache(VAL[:2, :4])
    except NotImplementedError as e:
        print("  forward_with_cache:", e)

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    for attn in ("mha", "diff"):
        raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
        for _ in range(5):
            torch.manual_seed(0); m = diff_lm(cfg_for(attn)); st = []
            t = time.process_time(); raw_train(m, SEQ, EPOCHS, LR, stamps=st); raw_tot.append(time.process_time() - t)
            raw_ss.append(steady(st))
            clk = StepClock()
            t = time.process_time(); nnx_train(attn, EPOCHS, val=False, callbacks=[clk]); nnx_tot.append(time.process_time() - t)
            nnx_ss.append(steady(clk.stamps))
        n = len(losses)
        print(f"  {attn:4s} amortized/step raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
              f"steady-state raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research model+loop {loc('raw')} | NNx glue {loc('nnx')}")
