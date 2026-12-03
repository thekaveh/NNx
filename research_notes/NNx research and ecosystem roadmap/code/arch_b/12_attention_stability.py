"""Core 12 -- attention stability bundle (QK-norm, logit soft-cap, attention sinks, value residual, z-loss):
research code vs NNx today (develop 5235014f).

Run: PYTHONPATH=<nnx-develop>/src python 12_attention_stability.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 12), #@raw = research model + raw loop,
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


Z_W, ATT_CAP, OUT_CAP = 1e-4, 50.0, 30.0

#@core-begin
class StableAttention(nn.Module):
    """QK-RMSNorm (OLMo 2 / Qwen3), tanh logit soft-capping (Gemma 2: cap 50 attn,
    30 final logits), learned per-head attention-sink logit (gpt-oss) and value
    residual learning (ResFormer: v <- lam*v + (1-lam)*v_first)."""
    def __init__(self, d_model, n_heads, softcap=50.0, sinks=True, value_residual=True):
        super().__init__()
        self.h, self.dh, self.cap = n_heads, d_model // n_heads, softcap
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.dh), nn.RMSNorm(self.dh)
        self.sinks = nn.Parameter(torch.zeros(n_heads)) if sinks else None
        self.lam = nn.Parameter(torch.tensor(0.5)) if value_residual else None

    def forward(self, x, v_first=None):                         # returns (out, v for layer 0)
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        q, k = self.q_norm(q), self.k_norm(k)
        if self.lam is not None and v_first is not None:
            v = self.lam * v + (1 - self.lam) * v_first
        s = q @ k.transpose(-1, -2) * self.dh ** -0.5
        if self.cap:
            s = self.cap * torch.tanh(s / self.cap)
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=x.device).tril(), float("-inf"))
        if self.sinks is not None:                               # extra logit column, then dropped
            s = torch.cat([s, self.sinks.view(1, -1, 1, 1).expand(B, -1, T, 1)], -1)
        p = s.softmax(-1)[..., :T]
        out = self.o_proj((p @ v).transpose(1, 2).reshape(B, T, D))
        return out, (v if v_first is None else v_first)

def softcap_logits(logits, cap=30.0):                           # final-layer logit soft-cap
    return cap * torch.tanh(logits / cap)
#@core-end

#@raw-begin
class ResearchLM(nn.Module):                 # decoder threading v_first through the layers
    def __init__(self, vocab, d, n_layers=2, heads=4):
        super().__init__()
        self.emb, self.head, self.norm = nn.Embedding(vocab, d), nn.Linear(d, vocab, bias=False), nn.RMSNorm(d)
        self.n1 = nn.ModuleList(nn.RMSNorm(d) for _ in range(n_layers))
        self.n2 = nn.ModuleList(nn.RMSNorm(d) for _ in range(n_layers))
        self.attn = nn.ModuleList(StableAttention(d, heads, softcap=ATT_CAP) for _ in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)) for _ in range(n_layers))
    def forward(self, tok):
        h, v_first = self.emb(tok), None
        for n1, attn, n2, mlp in zip(self.n1, self.attn, self.n2, self.mlp):
            a, v_first = attn(n1(h), v_first)
            h = h + a
            h = h + mlp(n2(h))
        return softcap_logits(self.head(self.norm(h)), OUT_CAP)

def raw_train(model, seqs, epochs, lr, batch=BATCH, stamps=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(epochs):
        for i in range(0, len(seqs), batch):
            s = seqs[i:i + batch]
            logits = model(s[:, :-1]).reshape(-1, V)
            loss = F.cross_entropy(logits, s[:, 1:].reshape(-1)) + Z_W * torch.logsumexp(logits, -1).pow(2).mean()  # z-loss
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if stamps is not None: stamps.append(time.process_time())
        if stamps is not None: stamps.append(None)
    return losses
#@raw-end

#@nnx-begin
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNTransformerParams,
                 Losses, ModelSpec, register_model_factory, NNCheckpoint, Checkpoints, Objective, ObjectiveResult, LossTerm)
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.callbacks import Callback
from nnx.lm_tasks import CausalLMTask

class StableLM(TransformerNN):
    """TransformerNN.forward loops `x, _ = block(x)` (transformer_nn.py:96-101): no slot to thread
    v_first between layers and no final-logit cap, so the forward is re-written here."""
    def forward(self, tokens):               # not in NNx yet: P-TFM-OPTS qk_norm / attn_softcap / attn_sinks / value_residual / final_softcap
        x, v_first = self.tok_embed(tokens), None
        for blk in self.blocks:
            a, v_first = blk.attn(blk.norm1(x), v_first)
            x = x + a
            x = x + blk.ffn(blk.norm2(x))
        return softcap_logits(self.lm_head(self.norm_out(x)), self.params_cap)
    def forward_with_cache(self, tokens, past_kvs=None):    # not in NNx yet: P-STATE-CACHE (sinks/v_first need a cache protocol)
        raise NotImplementedError("StableLM has no KV-cache path in NNx")

def stable_lm(cfg):
    p = NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"], n_layers=2,
                            d_model=cfg["d"], n_heads=4, max_seq_len=cfg["T"], hidden_dims=None, dropout_prob=0.0)
    net = StableLM(p)
    net.params_cap = cfg["final_cap"]
    for blk in net.blocks:
        blk.attn = StableAttention(cfg["d"], 4, softcap=cfg["attn_cap"])
    return net

class CausalLMWithZLoss(Objective):
    """CausalLMTask's token CE + PaLM z-loss as a second LossTerm (src/nnx/objectives.py:82-110)."""
    def __init__(self, task, z_weight):
        super().__init__(); self.task, self.z_weight = task, z_weight
    def __call__(self, ctx):
        ctx.model.net.train()
        inputs, targets, mask = self.task.split(ctx.batch)
        valid = self.task.valid(targets, mask)
        logits = self.task.logits(ctx.model, inputs, targets)
        ce, nll, correct, n = self.task.token_sums(logits, targets, valid)
        z = torch.logsumexp(logits[valid].float(), -1).pow(2).sum()
        return ObjectiveResult([LossTerm("token_ce", ce, n), LossTerm("z_loss", z, n, weight=self.z_weight)])

register_model_factory("arch_b.stable_lm", 1, stable_lm, replace=True)
CFG = {"vocab": V, "d": D, "T": T, "attn_cap": ATT_CAP, "final_cap": OUT_CAP}
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def nnx_train(epochs, val=True, callbacks=()):
    model = NNModel(params=NNModelParams(net=ModelSpec("arch_b.stable_lm", 1, CFG, seed=0), loss=Losses.CROSS_ENTROPY))
    params = NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, scheduler=CONST_LR,
                           train_loader=DataLoader(TensorDataset(SEQ), batch_size=BATCH),
                           val_loader=DataLoader(TensorDataset(VAL), batch_size=32) if val else None,
                           optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build())
    run = quiet(model.train, params=params, objective=CausalLMWithZLoss(task, Z_W),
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
    print("== (a) research reference: ResearchLM(StableAttention, value residual, final soft-cap) + CE + z-loss, raw AdamW loop")
    torch.manual_seed(0)
    rl = raw_train(ResearchLM(V, D), SEQ, EPOCHS, LR)
    print(f"raw loss first {rl[0]:.4f} -> last {rl[-1]:.4f} ({len(rl)} steps)")

    print("== (b) NNx today: StableLM(TransformerNN subclass) via registered factory, z-loss as an extra LossTerm")
    model, run = nnx_train(EPOCHS)
    losses = [i.train_edp.loss for i in run.idps]
    v = run.idps[-1].val_edp
    print(f"nnx loss first {losses[0]:.4f} -> last {losses[-1]:.4f} ({len(losses)} steps); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    blk = model.net.blocks[1].attn
    print(f"learned: sinks L1 {[round(s, 3) for s in blk.sinks.tolist()]} | value-residual lambda L1 {blk.lam.item():.4f}")

    print("== parity: same factory + seed, raw PyTorch loop (CE + z-loss) vs NNx objective (two LossTerms)")
    torch.manual_seed(0)
    twin = stable_lm(CFG)
    tl = raw_train(twin, SEQ, EPOCHS, LR)
    print(f"max |loss_nnx - loss_raw| over {len(tl)} steps = {max(abs(a - b) for a, b in zip(losses, tl)):.2e}; "
          f"max |param diff| = {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), model.net.state_dict().values())):.2e}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    with torch.no_grad():
        print("rebuilt from LAST:", type(re.net).__name__, "same logits:", torch.allclose(re.net(VAL[:4, :-1]), model.net(VAL[:4, :-1])))

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
    for _ in range(5):
        torch.manual_seed(0); m = stable_lm(CFG); st = []
        t = time.process_time(); raw_train(m, SEQ, EPOCHS, LR, stamps=st); raw_tot.append(time.process_time() - t)
        raw_ss.append(steady(st))
        clk = StepClock()
        t = time.process_time(); nnx_train(EPOCHS, val=False, callbacks=[clk]); nnx_tot.append(time.process_time() - t)
        nnx_ss.append(steady(clk.stamps))
    n = len(losses)
    print(f"per step amortized: raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
          f"steady-state: raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    # attention kernel evidence: NNx passes a float additive mask to SDPA (transformer_layers.py:159-169, 208);
    # the core above materialises the (T x T) scores (needed for soft-cap + sinks); is_causal=True lets SDPA pick flash kernels.
    q, k, v = (torch.randn(4, 4, 256, 32, requires_grad=True) for _ in range(3))
    mask = torch.zeros(256, 256).masked_fill(torch.ones(256, 256, dtype=torch.bool).triu(1), float("-inf"))
    def manual():
        s = (q @ k.transpose(-1, -2) * 32 ** -0.5); s = 50 * torch.tanh(s / 50)
        return s.masked_fill(mask.isinf(), float("-inf")).softmax(-1) @ v
    for name, fn in (("SDPA float mask (NNx today)", lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask)),
                     ("SDPA is_causal=True", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)),
                     ("manual softcap+mask (core)", manual)):
        ts = []
        for _ in range(5):
            t = time.process_time()
            for _ in range(10):
                fn().sum().backward()
            ts.append((time.process_time() - t) / 10)
        print(f"attention fwd+bwd B4 H4 T256 d32: {name:28s} {1e3 * min(ts):.2f} ms")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research model+loop {loc('raw')} | NNx glue {loc('nnx')}")
