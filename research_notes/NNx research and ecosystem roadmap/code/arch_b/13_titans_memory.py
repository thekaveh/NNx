"""Core 13 -- Titans-style neural memory (test-time learning inside forward): research code vs NNx today.

Run: PYTHONPATH=<nnx-develop>/src python 13_titans_memory.py   (NNx writes ./runs)
Sections: #@core = research core (verbatim, cores.py Core 13), #@raw = research model + raw loop,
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
class NeuralMemory(nn.Module):
    """Linear associative memory M updated *during the forward pass* by gradient
    descent on l(M) = ||M k_t - v_t||^2 with momentum ('surprise') and forgetting:
      S_t = eta_t S_{t-1} - theta_t grad_t ;  M_t = (1 - alpha_t) M_{t-1} + S_t ;  y_t = M_t q_t.
    eta/theta/alpha are data-dependent gates. Outer training backprops through the loop.
    (Titans uses an MLP memory and chunked parallel updates; this is the linear case.)"""
    def __init__(self, d_model, d_mem=32):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d_model, d_mem, bias=False) for _ in range(3))
        self.gates = nn.Linear(d_model, 3)                       # -> eta, theta, alpha
        self.out = nn.Linear(d_mem, d_model, bias=False)

    def forward(self, x):                                        # (B, T, D)
        B, T, _ = x.shape
        q, k, v = F.normalize(self.q(x), dim=-1), F.normalize(self.k(x), dim=-1), self.v(x)
        eta, theta, alpha = torch.sigmoid(self.gates(x)).unbind(-1)
        M = x.new_zeros(B, v.shape[-1], k.shape[-1])
        S = torch.zeros_like(M)
        ys = []
        for t in range(T):
            err = torch.einsum("bvk,bk->bv", M, k[:, t]) - v[:, t]
            grad = 2 * err[:, :, None] * k[:, t, None, :]       # d/dM ||Mk - v||^2
            S = eta[:, t, None, None] * S - theta[:, t, None, None] * grad
            M = (1 - alpha[:, t, None, None]) * M + S
            ys.append(torch.einsum("bvk,bk->bv", M, q[:, t]))
        return self.out(torch.stack(ys, 1))
#@core-end

class NeuralMemoryAutograd(NeuralMemory):    # same update, inner gradient by autograd (how an MLP memory is usually written)
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = F.normalize(self.q(x), dim=-1), F.normalize(self.k(x), dim=-1), self.v(x)
        eta, theta, alpha = torch.sigmoid(self.gates(x)).unbind(-1)
        M = x.new_zeros(B, v.shape[-1], k.shape[-1], requires_grad=True); S = torch.zeros_like(M)
        ys = []
        for t in range(T):
            inner = (torch.einsum("bvk,bk->bv", M, k[:, t]) - v[:, t]).pow(2).sum()
            grad, = torch.autograd.grad(inner, M, create_graph=self.training)
            S = eta[:, t, None, None] * S - theta[:, t, None, None] * grad
            M = (1 - alpha[:, t, None, None]) * M + S
            ys.append(torch.einsum("bvk,bk->bv", M, q[:, t]))
        return self.out(torch.stack(ys, 1))

#@raw-begin
class ResearchLM(nn.Module):                 # memory-as-a-layer (MAL): memory layer, then an attention layer
    def __init__(self, vocab, d, heads=4):
        super().__init__()
        self.emb, self.head, self.norm = nn.Embedding(vocab, d), nn.Linear(d, vocab, bias=False), nn.RMSNorm(d)
        self.n1 = nn.ModuleList(nn.RMSNorm(d) for _ in range(2))
        self.n2 = nn.ModuleList(nn.RMSNorm(d) for _ in range(2))
        self.mix = nn.ModuleList([NeuralMemory(d), nn.MultiheadAttention(d, heads, batch_first=True)])
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)) for _ in range(2))
    def forward(self, tok):
        h, T = self.emb(tok), tok.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        for n1, mix, n2, mlp in zip(self.n1, self.mix, self.n2, self.mlp):
            a = n1(h)
            h = h + (mix(a) if isinstance(mix, NeuralMemory) else mix(a, a, a, attn_mask=mask, need_weights=False)[0])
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

class MixerAsAttention(nn.Module):           # TransformerBlock.attn seam (transformer_layers.py:352-361)
    def __init__(self, mixer):
        super().__init__(); self.mixer = mixer
    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:  # not in NNx yet: P-STATE-CACHE -- memory (M, S) would have to persist across decode steps / calls
            raise NotImplementedError("no memory-state cache in NNx")
        return self.mixer(x), None

MEMORIES = {"closed_form": NeuralMemory, "autograd": NeuralMemoryAutograd}

def titans_lm(cfg):
    p = NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"], n_layers=2,
                            d_model=cfg["d"], n_heads=4, max_seq_len=cfg["T"], hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    net.blocks[0].attn = MixerAsAttention(MEMORIES[cfg["memory"]](cfg["d"]))   # not in NNx yet: P-TFM-OPTS mixer pattern
    return net

register_model_factory("arch_b.titans_lm", 1, titans_lm, replace=True)
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")

def nnx_train(memory, epochs, val=True, callbacks=()):
    cfg = {"vocab": V, "d": D, "T": T, "memory": memory}
    model = NNModel(params=NNModelParams(net=ModelSpec("arch_b.titans_lm", 1, cfg, seed=0), loss=Losses.CROSS_ENTROPY))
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
    print("== (a) research reference: ResearchLM(NeuralMemory layer + MHA layer) + raw AdamW loop")
    torch.manual_seed(0)
    rl = raw_train(ResearchLM(V, D), SEQ, EPOCHS, LR)
    print(f"raw loss first {rl[0]:.4f} -> last {rl[-1]:.4f} ({len(rl)} steps)")

    print("== (b) NNx today: NeuralMemory as block 0's mixer in TransformerNN (registered factory) + CausalLMTask")
    model, run = nnx_train("closed_form", EPOCHS)
    losses = [i.train_edp.loss for i in run.idps]
    v = run.idps[-1].val_edp
    print(f"nnx loss first {losses[0]:.4f} -> last {losses[-1]:.4f} ({len(losses)} steps); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    mem = model.net.blocks[0].attn.mixer
    torch.manual_seed(0); init = titans_lm({"vocab": V, "d": D, "T": T, "memory": "closed_form"}).blocks[0].attn.mixer
    print("outer loop trained the memory's projections/gates (|delta W_gates| =",
          f"{(mem.gates.weight - init.gates.weight).norm():.4f}) | gate bias eta/theta/alpha:", [round(b, 3) for b in mem.gates.bias.tolist()])

    print("== parity: same factory + seed, raw PyTorch loop vs NNx loop")
    torch.manual_seed(0)
    twin = titans_lm({"vocab": V, "d": D, "T": T, "memory": "closed_form"})
    tl = raw_train(twin, SEQ, EPOCHS, LR)
    print(f"max |loss_nnx - loss_raw| over {len(tl)} steps = {max(abs(a - b) for a, b in zip(losses, tl)):.2e}; "
          f"max |param diff| = {max((a - b).abs().max().item() for a, b in zip(twin.state_dict().values(), model.net.state_dict().values())):.2e}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = VAL[:4, :-1]
    with torch.no_grad():
        print("rebuilt from LAST:", type(re.net).__name__, "same logits:", torch.allclose(re.net(x), model.net(x)))

    print("== test-time learning under NNx inference (predict/evaluate run under torch.no_grad, nn_model.py:6401,6437)")
    p1, p2 = model.predict(x).logits, model.predict(x).logits
    print("closed-form memory: predict() works; two calls identical (memory resets every forward):", bool((p1 == p2).all()))
    am, arun = nnx_train("autograd", 2, val=False)
    print(f"autograd-inner-loop memory trains under NNx (loss {arun.idps[0].train_edp.loss:.4f} -> {arun.idps[-1].train_edp.loss:.4f})")
    try:
        am.predict(x)
    except RuntimeError as e:
        print("autograd-inner-loop memory under predict():", type(e).__name__, str(e).split("\n")[0][:90])
    _orig = NeuralMemoryAutograd.forward
    def _with_grad(self, x):
        with torch.enable_grad():
            return _orig(self, x)
    NeuralMemoryAutograd.forward = _with_grad
    print("  fix: wrap the inner loop in torch.enable_grad() -> predict() works:", tuple(am.predict(x).logits.shape))

    print("== efficiency (CPU time, 1 thread, min of 5 repeats)")
    raw_tot, raw_ss, nnx_tot, nnx_ss = [], [], [], []
    for _ in range(5):
        torch.manual_seed(0); m = titans_lm({"vocab": V, "d": D, "T": T, "memory": "closed_form"}); st = []
        t = time.process_time(); raw_train(m, SEQ, EPOCHS, LR, stamps=st); raw_tot.append(time.process_time() - t)
        raw_ss.append(steady(st))
        clk = StepClock()
        t = time.process_time(); nnx_train("closed_form", EPOCHS, val=False, callbacks=[clk]); nnx_tot.append(time.process_time() - t)
        nnx_ss.append(steady(clk.stamps))
    n = len(losses)
    print(f"per step amortized: raw {1e3 * min(raw_tot) / n:.2f} ms | NNx {1e3 * min(nnx_tot) / n:.2f} ms ({min(nnx_tot) / min(raw_tot):.2f}x); "
          f"steady-state: raw {1e3 * min(raw_ss):.2f} ms | NNx {1e3 * min(nnx_ss):.2f} ms ({min(nnx_ss) / min(raw_ss):.2f}x)")
    print(f"LOC (non-blank, non-comment): core {loc('core')} | research model+loop {loc('raw')} | NNx glue {loc('nnx')}")
