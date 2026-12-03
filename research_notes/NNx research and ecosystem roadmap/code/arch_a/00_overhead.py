"""00 where NNx's per-step overhead comes from (shared by scripts 01-08): raw loop vs NNx engine, research loss vs CausalLMTask loss,
at the tiny shape used in 01-08 and at a larger CPU shape.   Run: PYTHONPATH=<nnx-develop>/src python 00_overhead.py
"""
import contextlib, io, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from nnx import NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory, Callback
from nnx.lm_tasks import CausalLMTask
from nnx.objectives import LossTerm, ObjectiveResult

torch.set_num_threads(1)
EPOCHS, STEPS, LR, REPEATS = 6, 8, 1e-2, 3

class Block(nn.Module):  # research-style pre-norm block: fused qkv, SDPA(is_causal=True), SwiGLU
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.w13, self.w2 = nn.Linear(d, 2 * (8 * d // 3), bias=False), nn.Linear(8 * d // 3, d, bias=False)
    def forward(self, x):
        Bn, Tn, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(Bn, Tn, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(Bn, Tn, D))
        a, b = self.w13(self.n2(x)).chunk(2, -1)
        return x + self.w2(F.silu(a) * b)

class LM(nn.Module):
    def __init__(self, vocab, d, layers, heads):
        super().__init__()
        self.embed, self.blocks = nn.Embedding(vocab, d), nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))
register_model_factory("arch.overhead_lm", 1, lambda c: LM(c["vocab"], c["d"], c["layers"], c["heads"]), replace=True)

def make_tokens(n, seed, V, T):
    g = torch.Generator().manual_seed(seed)
    x0, k = torch.randint(0, V, (n, 1), generator=g), torch.randint(1, 4, (n, 1), generator=g)
    return (x0 + k * torch.arange(T + 1)) % V

class StepClock(Callback):
    def on_train_begin(self, ctx):
        self.per_epoch, self.cur, self.t = [], [], None; ctx.update_listeners.append(self._tick)
    def on_epoch_begin(self, ctx):
        self.cur, self.t = [], None
    def _tick(self, ctx):
        now = time.process_time()
        if self.t is not None: self.cur.append(now - self.t)
        self.t = now
    def on_epoch_end(self, ctx):
        self.per_epoch.append(sum(self.cur) / len(self.cur))

def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)

def run_shape(name, V, T, B, d, layers, heads):
    cfg = {"vocab": V, "d": d, "layers": layers, "heads": heads}
    tr, va = make_tokens(STEPS * B, 0, V, T), make_tokens(2 * B, 1, V, T)
    task = CausalLMTask(vocab_size=V)
    def ce_loss(net, ids): return F.cross_entropy(net(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    def task_loss(net, ids):  # CausalLMTask's own pieces: split / valid / token_sums (custom NLL kernel + host syncs)
        inputs, targets, mask = task.split((ids,))
        ce, _, _, n = task.token_sums(net(inputs), targets, task.valid(targets, mask))
        return ce / n
    def raw(loss_fn):
        torch.manual_seed(0); net = LM(V, d, layers, heads)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
        per_epoch = []
        for _ in range(EPOCHS):
            deltas, t_prev = [], time.process_time()
            for (ids,) in DataLoader(TensorDataset(tr), batch_size=B):
                loss = loss_fn(net, ids); opt.zero_grad(); loss.backward(); opt.step(); loss.item()
                now = time.process_time(); deltas.append(now - t_prev); t_prev = now
            per_epoch.append(sum(deltas[1:]) / len(deltas[1:]))
        return min(per_epoch)
    def nnx(objective, salt):
        clock = StepClock()
        model = NNModel(params=NNModelParams(net=ModelSpec("arch.overhead_lm", 1, cfg, seed=0), loss=Losses.CROSS_ENTROPY))
        t0 = time.process_time()
        quiet(model.train, params=NNTrainParams(n_epochs=EPOCHS, seed=0, train_loader=DataLoader(TensorDataset(tr), batch_size=B),
                                                val_loader=DataLoader(TensorDataset(va), batch_size=B),
                                                optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build(),
                                                save_phase_checkpoints=False, overwrite_existing=True),
              objective=objective, eval_step_fn=task.eval_step(), callbacks=[clock], salt=salt)
        return min(clock.per_epoch), (time.process_time() - t0) / (EPOCHS * STEPS)
    exact = lambda ctx: ObjectiveResult([LossTerm("loss", ce_loss(ctx.model.net, ctx.batch[0]), reduction="sum")])
    r1 = r2 = n1 = n2 = whole = float("inf")
    for _ in range(REPEATS):  # interleaved repeats; keep the minimum of each (shared box: minimum = least-disturbed)
        r1, r2 = min(r1, raw(ce_loss)), min(r2, raw(task_loss))
        (a, _), (b, w) = nnx(exact, f"{name}-exact"), nnx(task.objective(), f"{name}-task")
        n1, n2, whole = min(n1, a), min(n2, b), min(whole, w)
    ms = lambda s: f"{s * 1e3:.2f}"
    print(f"[{name}] V={V} T={T} B={B} d={d} layers={layers}: per-step CPU ms (min over {REPEATS} runs x {EPOCHS} epochs of the in-epoch mean)")
    print(f"   raw loop + F.cross_entropy {ms(r1)} | raw loop + CausalLMTask loss {ms(r2)} | NNx engine + F.cross_entropy objective {ms(n1)} "
          f"| NNx engine + CausalLMTask objective {ms(n2)} (x{n2 / r1:.2f}); NNx whole train() {ms(whole)} ms/step")
    print(f"   decomposition: engine {ms(n1 - r1)} ms ({(n1 - r1) / r1:+.0%}), CausalLMTask loss {ms(r2 - r1)} ms ({(r2 - r1) / r1:+.0%})")

if __name__ == "__main__":
    print(f"torch {torch.__version__}; 1 thread; {REPEATS} interleaved runs x {EPOCHS} epochs x {STEPS} steps per variant")
    run_shape("tiny", 16, 24, 32, 32, 2, 4)
    run_shape("medium", 256, 128, 16, 128, 2, 4)
