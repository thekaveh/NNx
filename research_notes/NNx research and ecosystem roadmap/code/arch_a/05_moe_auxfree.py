"""05 fine-grained MoE + shared expert + auxiliary-loss-free balancing (DeepSeek-V3) -- research vs NNx today vs PROPOSED.

Bias rate u = 1e-2 (paper: 1e-3) so the selection bias visibly moves in 48 tiny steps.
Run (cwd = a scratch dir; NNx writes ./runs/):  PYTHONPATH=<nnx-develop>/src python 05_moe_auxfree.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, EPOCHS, LR = 16, 24, 32, 256, 32, 4, 2, 6, 1e-2
MOE = dict(n_routed=8, n_shared=1, top_k=2, d_expert=16, bias_rate=1e-2)

def make_tokens(n, seed):  # task: x_{i+1} = (x_i + k) mod V, k in {1,2,3} per sequence
    g = torch.Generator().manual_seed(seed)
    x0, k = torch.randint(0, V, (n, 1), generator=g), torch.randint(1, 4, (n, 1), generator=g)
    return (x0 + k * torch.arange(T + 1)) % V
train_ids, val_ids = make_tokens(N, 0), make_tokens(64, 1)
def loader(ids, bs): return DataLoader(TensorDataset(ids), batch_size=bs, shuffle=False)
def rule_acc(seqs, n_prompt):
    ok = tot = 0
    for s in seqs:
        k = (s[1] - s[0]) % V
        for i in range(n_prompt, len(s)):
            ok += int((s[i] - s[i - 1]) % V == k); tot += 1
    return ok / tot
def logits_of(out): return getattr(out, "logits", out)
def lm_loss(net, ids): return F.cross_entropy(logits_of(net(ids[:, :-1])).flatten(0, 1), ids[:, 1:].flatten())

# === [CORE] research core, verbatim from cores.py CORE 5 ===
class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.w13, self.w2 = nn.Linear(d, 2 * f, bias=False), nn.Linear(f, d, bias=False)
    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)

class DeepSeekMoE(nn.Module):
    def __init__(self, d, n_routed=16, n_shared=1, top_k=4, d_expert=32, bias_rate=1e-3):
        super().__init__()
        self.k, self.u = top_k, bias_rate
        self.experts = nn.ModuleList(SwiGLU(d, d_expert) for _ in range(n_routed))
        self.shared = SwiGLU(d, d_expert * n_shared)
        self.router = nn.Linear(d, n_routed, bias=False)
        self.register_buffer("bias", torch.zeros(n_routed))
        self.register_buffer("load", torch.zeros(n_routed))
    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        s = torch.sigmoid(self.router(flat).float())
        idx = (s + self.bias).topk(self.k, dim=-1).indices
        w = s.gather(1, idx)
        w = (w / w.sum(-1, keepdim=True)).to(flat.dtype)
        out = self.shared(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out = out.index_add(0, rows, expert(flat[rows]) * w[rows, slot, None])
        if self.training:
            self.load += torch.bincount(idx.flatten(), minlength=len(self.experts)).float()
        return out.view_as(x)
    @torch.no_grad()
    def update_bias(self):
        self.bias += self.u * torch.sign(self.load.mean() - self.load)
        self.load.zero_()

# === [MODEL] research LM wrapper: causal attention + DeepSeekMoE FFN, pre-norm ===
def rope(x, base=10000.0):
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.o = h, nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
    def forward(self, x):
        Bn, Tn, _ = x.shape
        q, k, v = self.qkv(x).view(Bn, Tn, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True).transpose(1, 2).reshape(Bn, Tn, -1))

class Block(nn.Module):
    def __init__(self, d, mixer, ffn):
        super().__init__()
        self.n1, self.n2, self.mixer, self.ffn = nn.RMSNorm(d), nn.RMSNorm(d), mixer, ffn
    def forward(self, x):
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))

class MoELM(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, moe):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, Attn(d, heads), DeepSeekMoE(d, **moe)) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def make_research_lm(cfg):
    return MoELM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["moe"])
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "moe": MOE}
def update_all_biases(net):
    for m in net.modules():
        if isinstance(m, DeepSeekMoE): m.update_bias()

# === [RLOOP] research training + greedy generation loop (raw PyTorch) ===
def raw_train(net, epochs=EPOCHS, lr=LR, after_step=update_all_biases, loss_fn=None):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    losses, per_epoch = [], []
    for _ in range(epochs):
        deltas, t_prev = [], time.process_time()
        for (ids,) in loader(train_ids, B):
            loss = (loss_fn or lm_loss)(net, ids)
            opt.zero_grad(); loss.backward(); opt.step()
            if after_step: after_step(net)
            losses.append(loss.item()); now = time.process_time(); deltas.append(now - t_prev); t_prev = now
        per_epoch.append(sum(deltas[1:]) / len(deltas[1:]))
    return losses, min(per_epoch)

@torch.no_grad()
def raw_generate(net, prompt, n):
    net.eval(); ids = prompt.clone()
    for _ in range(n):
        ids = torch.cat([ids, logits_of(net(ids))[:, -1].argmax(-1, keepdim=True)], 1)
    net.train(); return ids

# === [NNX] NNx today: factory + CausalLMTask objective + bias update on Callback.on_optimizer_update ===
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory,
                 NNCheckpoint, Checkpoints, Callback, apply_chain, sample_next_token)
from nnx.generation import TemperatureScaling
from nnx.lm_tasks import CausalLMTask

register_model_factory("arch.moe_lm", 1, make_research_lm, replace=True)  # not in NNx yet: DeepSeek-style MoE FFN (P-TFM-OPTS ffn="moe")
task = CausalLMTask(vocab_size=V)

class MoEBiasBalancing(Callback):  # not in NNx yet: shipped balancing callback (fires for objective runs only today)
    def __init__(self):
        self.calls = 0
    def on_optimizer_update(self, ctx, event):
        self.calls += 1; update_all_biases(ctx.model.net)

def nnx_fit(spec, epochs=EPOCHS, lr=LR, objective=None, callbacks=(), salt=None, accumulate=1, **model_kw):
    model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY, **model_kw))
    run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                           optim=NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.0).accumulate_grad(accumulate).build(),
                                           save_phase_checkpoints=False, overwrite_existing=True),
                      objective=objective or task.objective(), eval_step_fn=task.eval_step(), callbacks=list(callbacks), salt=salt)
    return model, run

@torch.no_grad()
def nnx_generate(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    # not in NNx yet: generate() for registered nets (P-GEN): full recompute per token
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = logits_of(net(torch.tensor([out])))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [NATIVE] NNx-native variant: DeepSeekMoE as the FFN of NNx's TransformerNN blocks (keeps RoPE + KV cache) ===
from nnx import TransformerNN, NNTransformerParams

def moe_transformer(cfg):
    p = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=cfg["layers"], d_model=cfg["d"],
                            n_heads=cfg["heads"], max_seq_len=32, hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    for blk in net.blocks:  # not in NNx yet: TransformerBlock has no ffn= option (P-TFM-OPTS)
        blk.ffn = DeepSeekMoE(p.d_model, **cfg["moe"])
    return net
register_model_factory("arch.moe_transformer", 1, moe_transformer, replace=True)

@torch.no_grad()
def nnx_generate_cached(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    net.eval(); out = list(prompt_ids)
    logits, kv = net.forward_with_cache(torch.tensor([out]), past_kvs=None)
    for _ in range(n):
        out.append(sample_next_token(apply_chain(logits[:, -1], token_history=out, processors=list(processors))))
        logits, kv = net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)
    net.train(); return out

# === [PROPOSED] (not executed; counted separately) ===
PROPOSED = r'''
# PROPOSED (P-TFM-OPTS ffn="moe" + shipped MoEBiasBalancing on P-STEP-HOOKS + P-GEN)
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .moe(n_routed=8, n_shared=1, top_k=2, d_expert=16, router="sigmoid", balance="aux_free", bias_rate=1e-2,
            seq_aux_weight=0.0, layers="all")                                           # PROPOSED (P-TFM-OPTS)
       .build())
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
         objective=task.objective(), eval_step_fn=task.eval_step(),
         callbacks=[MoEBiasBalancing()])   # PROPOSED nnx.callbacks.MoEBiasBalancing: per committed update on every training path; logs load stats
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)
'''

# === [MEASURE] parity, learning, timing, generation, hook coverage, load balance, LOC ===
class StepClock(Callback):  # measurement only: CPU time between consecutive committed updates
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

def quiet(fn, *a, **k):  # NNx prints its config table + tqdm bar; keep the .out readable, surface warnings
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    for m in {f"{x.category.__name__}: {str(x.message).splitlines()[0][:160]}" for x in w}:
        if "float_precision" not in m: print("   [warning]", m)
    return out

def loc(tag):
    n, on = 0, False
    for line in open(__file__).read().splitlines():
        if line.startswith("# === ["): on = line.startswith(f"# === [{tag}]"); continue
        if on and line.strip() and not line.strip().startswith("#"): n += 1
    return n

def proposed_loc():
    return sum(1 for l in PROPOSED.splitlines() if l.strip() and not l.strip().startswith("#"))

from nnx.objectives import LossTerm, ObjectiveResult
def exact_objective(loss_fn=lm_loss):  # measurement device: the research loss formula as one summed term
    def objective(ctx):
        return ObjectiveResult([LossTerm("loss", loss_fn(ctx.model.net, ctx.batch[0]), reduction="sum")])
    return objective

def train_losses(run): return [i.train_edp.loss for i in run.idps if i.train_edp is not None]

@torch.no_grad()
def load_imbalance(net, ids):  # max/mean expert load of the routed top-k selection on `ids`, per MoE layer
    out, hooks, xs = [], [], []
    for m in net.modules():
        if isinstance(m, DeepSeekMoE): hooks.append(m.register_forward_pre_hook(lambda mod, a: xs.append((mod, a[0]))))
    net.eval(); net(ids); net.train()
    for h in hooks: h.remove()
    for mod, x in xs:
        s = torch.sigmoid(mod.router(x.reshape(-1, x.shape[-1])))
        load = torch.bincount((s + mod.bias).topk(mod.k, -1).indices.flatten(), minlength=len(mod.experts)).float()
        out.append(round((load.max() / load.mean()).item(), 2))
    return out

class FlatMoELM(MoELM):  # lets NNx's DEFAULT supervised step train an LM: flat (B*T, V) logits vs flat targets
    def unpack_batch(self, batch):
        (ids,) = batch
        return (ids[:, :-1],), ids[:, 1:].reshape(-1)
    def forward(self, ids):
        return super().forward(ids).flatten(0, 1)
register_model_factory("arch.moe_lm_flat", 1, lambda cfg: FlatMoELM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["moe"]), replace=True)

class ListenerBalancing(Callback):  # works on the default step today: ctx.update_listeners (docs/concepts.md:705-713)
    def __init__(self):
        self.calls = 0
    def on_train_begin(self, ctx):
        ctx.update_listeners.append(self._on_update)
    def _on_update(self, ctx):
        self.calls += 1; update_all_biases(ctx.model.net)

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; MoE {MOE}; {EPOCHS} epochs x {N // B} steps")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.moe_lm", 1, CFG, seed=0)
    same = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).net.state_dict().values()))
    ref_losses, raw_step = raw_train(ref)
    bal, clock = MoEBiasBalancing(), StepClock(); t0 = time.process_time()
    model, run = quiet(nnx_fit, spec, callbacks=[bal, clock])
    nnx_total = time.process_time() - t0
    exact, erun = quiet(nnx_fit, spec, objective=exact_objective(), callbacks=[MoEBiasBalancing()], salt="exact")
    nl, el = train_losses(run), train_losses(erun)
    bias_eq = all(torch.equal(a.bias, b.bias) for a, b in zip([m for m in ref.modules() if isinstance(m, DeepSeekMoE)], [m for m in exact.net.modules() if isinstance(m, DeepSeekMoE)]))
    print(f"[parity] identical init {same}; {len(nl)} steps; max |loss_raw - loss_nnx|: CausalLMTask objective {max(abs(a - b) for a, b in zip(ref_losses, nl)):.2e}; "
          f"engine with the research loss formula {max(abs(a - b) for a, b in zip(ref_losses, el)):.2e}; selection biases identical (engine-exact): {bias_eq}")
    v = run.idps[-1].val_edp
    print(f"[learns] train {nl[0]:.3f} -> {nl[-1]:.3f} (ln V = {math.log(V):.3f}); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    print(f"[hook] objective run: on_optimizer_update fired {bal.calls} times for {len(nl)} committed updates; layer-0 bias now {[round(b, 3) for b in model.net.blocks[0].ffn.bias.tolist()]}")
    print(f"[time] per-step CPU (min over {EPOCHS} epochs): raw {raw_step*1e3:.2f} ms | NNx {min(clock.per_epoch)*1e3:.2f} ms (x{min(clock.per_epoch)/raw_step:.2f}); "
          f"NNx whole train() {nnx_total/len(nl)*1e3:.2f} ms/step")
    torch.manual_seed(0); nobal = make_research_lm(dict(CFG, moe=dict(MOE, bias_rate=0.0))); raw_train(nobal)
    print(f"[balance] val max/mean expert load per layer: research u=0 (no balancing) {load_imbalance(nobal, val_ids[:, :-1])} | "
          f"research u={MOE['bias_rate']} {load_imbalance(ref, val_ids[:, :-1])} | NNx u={MOE['bias_rate']} {load_imbalance(model.net, val_ids[:, :-1])}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x), model.net(x), atol=1e-6),
          "| bias buffer restored:", torch.equal(re.net.blocks[0].ffn.bias, model.net.blocks[0].ffn.bias))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} NNx {rule_acc(g_nnx, 4):.3f}")
    # Which training paths deliver the per-update hook?
    on_upd, lis = MoEBiasBalancing(), ListenerBalancing()
    fspec = ModelSpec("arch.moe_lm_flat", 1, CFG, seed=0)
    m1 = NNModel(params=NNModelParams(net=fspec, loss=Losses.CROSS_ENTROPY))
    b0 = m1.net.blocks[0].ffn.bias.clone()
    quiet(m1.train, params=NNTrainParams(n_epochs=1, seed=0, train_loader=loader(train_ids, B), optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build(),
                                         save_phase_checkpoints=False, overwrite_existing=True), callbacks=[on_upd])
    print(f"[hook] DEFAULT step (no objective): on_optimizer_update fired {on_upd.calls} times over 8 updates; bias moved: {not torch.equal(b0, m1.net.blocks[0].ffn.bias)}")
    m2 = NNModel(params=NNModelParams(net=fspec, loss=Losses.CROSS_ENTROPY))
    quiet(m2.train, params=NNTrainParams(n_epochs=1, seed=0, train_loader=loader(train_ids, B), optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build(),
                                         save_phase_checkpoints=False, overwrite_existing=True), callbacks=[lis], salt="listener")
    print(f"[hook] DEFAULT step with ctx.update_listeners: fired {lis.calls} times; bias moved: {not torch.equal(b0, m2.net.blocks[0].ffn.bias)}")
    acc_cb = MoEBiasBalancing()
    _, arun = quiet(nnx_fit, spec, epochs=1, accumulate=2, callbacks=[acc_cb], salt="acc2")
    print(f"[hook] objective + accumulate_grad(2): on_optimizer_update fired {acc_cb.calls} times for 8 microbatches (load accumulates over the window)")
    nclock, nbal = StepClock(), MoEBiasBalancing()
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.moe_transformer", 1, CFG, seed=0), callbacks=[nclock, nbal])
    nl2 = train_losses(nrun); nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12) for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    print(f"[native] TransformerNN+DeepSeekMoE FFN: train {nl2[0]:.3f} -> {nl2[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; bias updates {nbal.calls}; load {load_imbalance(nat.net, val_ids[:, :-1])}; KV-cached == uncached: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native block (CORE+NATIVE+NNX) {loc('CORE') + loc('NATIVE') + loc('NNX')} | PROPOSED {proposed_loc()}")
