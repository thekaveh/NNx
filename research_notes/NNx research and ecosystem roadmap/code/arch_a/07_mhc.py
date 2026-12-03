"""07 manifold-constrained hyper-connections (mHC, DeepSeek-V4; 4 residual streams, Sinkhorn-projected mixing)
-- research code vs NNx today vs PROPOSED.   Run: PYTHONPATH=<nnx-develop>/src python 07_mhc.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, EPOCHS, LR, STREAMS = 16, 24, 32, 256, 32, 4, 2, 6, 1e-2, 4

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

# === [CORE] research core, verbatim from cores.py CORE 7 ===
class MHCMix(nn.Module):
    def __init__(self, d_model, n=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__()
        self.n, self.iters, self.eps = n, sinkhorn_iters, eps
        self.fn = nn.Parameter(torch.randn((2 + n) * n, n * d_model) * 0.02)
        self.base = nn.Parameter(torch.zeros((2 + n) * n))
        self.scale = nn.Parameter(torch.ones(3))
    def forward(self, streams):
        B, T, n, D = streams.shape
        flat = F.rms_norm(streams.reshape(B, T, n * D).float(), (n * D,))
        pre, post, comb = F.linear(flat, self.fn).split([n, n, n * n], -1)
        pre_b, post_b, comb_b = self.base.split([n, n, n * n])
        pre = torch.sigmoid(pre * self.scale[0] + pre_b) + self.eps
        post = 2 * torch.sigmoid(post * self.scale[1] + post_b)
        comb = torch.softmax(comb.view(B, T, n, n) * self.scale[2] + comb_b.view(n, n), -1) + self.eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        collapsed = (pre.unsqueeze(-1) * streams).sum(2).to(streams.dtype)
        return post.to(streams.dtype), comb.to(streams.dtype), collapsed

class MHCSublayer(nn.Module):
    def __init__(self, d_model, f, n=4):
        super().__init__()
        self.mix, self.norm, self.f = MHCMix(d_model, n), nn.RMSNorm(d_model), f
    def forward(self, streams):
        post, comb, x = self.mix(streams)
        y = self.f(self.norm(x))
        return post.unsqueeze(-1) * y.unsqueeze(-2) + comb.transpose(-1, -2) @ streams

# === [MODEL] research LM: n residual streams, every attention / FFN sublayer wrapped in an mHC sublayer ===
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

class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.w13, self.w2 = nn.Linear(d, 2 * f, bias=False), nn.Linear(f, d, bias=False)
    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)

class MHCLM(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, n):
        super().__init__()
        self.n, self.embed = n, nn.Embedding(vocab, d)
        self.subs = nn.ModuleList(MHCSublayer(d, f, n) for _ in range(n_layers) for f in (Attn(d, heads), SwiGLU(d, 64)))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        s = self.embed(ids).unsqueeze(2).expand(-1, -1, self.n, -1)
        for sub in self.subs:
            s = sub(s)
        return self.head(self.norm(s.mean(2)))

def make_research_lm(cfg):
    return MHCLM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["streams"])
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "streams": STREAMS}

# === [RLOOP] research training + greedy generation loop (raw PyTorch) ===
def raw_train(net, epochs=EPOCHS, lr=LR, after_step=None, loss_fn=None):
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

# === [NNX] NNx today: registered factory + CausalLMTask objective/eval + train + reload + generation primitives ===
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory,
                 NNCheckpoint, Checkpoints, Callback, apply_chain, sample_next_token)
from nnx.generation import TemperatureScaling
from nnx.lm_tasks import CausalLMTask

register_model_factory("arch.mhc_lm", 1, make_research_lm, replace=True)  # not in NNx yet: residual="mhc" option (P-TFM-OPTS)
task = CausalLMTask(vocab_size=V)

def nnx_fit(spec, epochs=EPOCHS, lr=LR, objective=None, callbacks=(), salt=None, optim=None, **model_kw):
    model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY, **model_kw))
    run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                           optim=optim or NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.0).build(),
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

# === [NATIVE] NNx-native variant: mHC around NNx's MultiHeadCausalAttention / SwiGLU, with TransformerNN's cache protocol ===
from nnx.nn.net.transformer_layers import MultiHeadCausalAttention, RMSNorm, SwiGLU as NNxSwiGLU

class MHCTransformer(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, n, max_seq_len=32):
        super().__init__()
        self.n, self.tok_embed = n, nn.Embedding(vocab, d)
        self.attn_subs = nn.ModuleList(MHCSublayer(d, MultiHeadCausalAttention(d, heads, max_seq_len), n) for _ in range(n_layers))
        self.ffn_subs = nn.ModuleList(MHCSublayer(d, NNxSwiGLU(d), n) for _ in range(n_layers))
        self.norm_out, self.lm_head = RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_embed.weight
        nn.init.normal_(self.tok_embed.weight, std=0.02)
    def _run(self, ids, past_kvs=None, use_cache=False):
        s, new = self.tok_embed(ids).unsqueeze(2).expand(-1, -1, self.n, -1), []
        for i, (sa, sf) in enumerate(zip(self.attn_subs, self.ffn_subs)):
            post, comb, x = sa.mix(s)  # MHCSublayer.forward inlined: NNx attention returns (out, kv)
            y, kv = sa.f(sa.norm(x), past_kv=None if past_kvs is None else past_kvs[i], use_cache=use_cache)
            s = sf(post.unsqueeze(-1) * y.unsqueeze(-2) + comb.transpose(-1, -2) @ s)
            new.append(kv)
        return self.lm_head(self.norm_out(s.mean(2))), new
    def forward(self, ids):
        return self._run(ids)[0]
    def forward_with_cache(self, tokens, past_kvs=None):  # same protocol as TransformerNN.forward_with_cache
        return self._run(tokens, past_kvs, use_cache=True)

register_model_factory("arch.mhc_transformer", 1, lambda c: MHCTransformer(c["vocab"], c["d"], c["layers"], c["heads"], c["streams"]), replace=True)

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
# PROPOSED (P-TFM-OPTS residual="mhc" + P-NAMED-PARAMS routing + P-GEN)
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .residual(kind="mhc", streams=4, sinkhorn_iters=20).build())                        # PROPOSED (P-TFM-OPTS)
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
optim = NNOptimFactoryParams(factory=OptimizerFactorySpec("nnx.muon", 1, {"adamw_for": ["*.mix.*", "*embed*", "*head*", "*norm*"]}),
                             max_lr=2e-2, weight_decay=0.0)   # PROPOSED (P-NAMED-PARAMS): factory receives (name, param) pairs
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=optim), objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)   # plain KV cache suffices: streams are per-token
'''

# === [MEASURE] parity, learning, timing, generation, optimizer-routing evidence, LOC ===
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
def doubly_stochastic_error(net, ids):  # max |row/col sum - 1| of the Sinkhorn-projected comb matrices on real activations
    errs, hooks = [], []
    for m in net.modules():
        if isinstance(m, MHCMix):
            hooks.append(m.register_forward_hook(lambda mod, a, out: errs.append(max((out[1].sum(-1) - 1).abs().max().item(), (out[1].sum(-2) - 1).abs().max().item()))))
    net.eval(); net(ids); net.train()
    for h in hooks: h.remove()
    return max(errs)

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; mHC streams={STREAMS}; {EPOCHS} epochs x {N // B} steps")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.mhc_lm", 1, CFG, seed=0)
    same = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).net.state_dict().values()))
    ref_losses, raw_step = raw_train(ref)
    clock = StepClock(); t0 = time.process_time()
    model, run = quiet(nnx_fit, spec, callbacks=[clock])
    nnx_total = time.process_time() - t0
    exact, erun = quiet(nnx_fit, spec, objective=exact_objective(), salt="exact")
    nl, el = train_losses(run), train_losses(erun)
    print(f"[parity] identical init {same}; {len(nl)} steps; max |loss_raw - loss_nnx|: CausalLMTask objective {max(abs(a - b) for a, b in zip(ref_losses, nl)):.2e} "
          f"(step 0: {abs(ref_losses[0] - nl[0]):.1e}); engine with the research loss formula {max(abs(a - b) for a, b in zip(ref_losses, el)):.2e}")
    v = run.idps[-1].val_edp
    print(f"[learns] train {nl[0]:.3f} -> {nl[-1]:.3f} (ln V = {math.log(V):.3f}); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}; "
          f"max |row/col sum - 1| of comb on val {doubly_stochastic_error(model.net, val_ids[:, :-1]):.1e}")
    print(f"[time] per-step CPU (min over {EPOCHS} epochs): raw {raw_step*1e3:.2f} ms | NNx {min(clock.per_epoch)*1e3:.2f} ms (x{min(clock.per_epoch)/raw_step:.2f}); "
          f"NNx whole train() {nnx_total/len(nl)*1e3:.2f} ms/step")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x), model.net(x), atol=1e-6))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} NNx {rule_acc(g_nnx, 4):.3f}")
    nclock = StepClock()
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.mhc_transformer", 1, CFG, seed=0), callbacks=[nclock])
    nl2 = train_losses(nrun); nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12) for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    print(f"[native] mHC over NNx MultiHeadCausalAttention/SwiGLU: train {nl2[0]:.3f} -> {nl2[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; KV-cached == uncached: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    # Optimizer routing: DeepSeek-V4 keeps mHC gates/biases on AdamW. Per-name lr/wd groups work today; per-name OPTIMIZER choice does not.
    from nnx import NNParamGroupSpec, register_optimizer_factory, NNOptimFactoryParams, OptimizerFactorySpec
    seen = []
    def probe_factory(groups, cfg):
        seen.append((len(groups), sorted(groups[0].keys()), [len(g["params"]) for g in groups]))
        return torch.optim.AdamW(groups)
    register_optimizer_factory("arch.probe", 1, probe_factory, replace=True)
    for tag, pat in (("probe", "*.mix.*"), ("probe_typo", "*.mixx.*")):
        quiet(nnx_fit, spec, epochs=1, salt=tag, optim=NNOptimFactoryParams(factory=OptimizerFactorySpec(id="arch.probe", version=1, config={}),
              max_lr=LR, weight_decay=0.0, param_groups=[NNParamGroupSpec(name_pattern=pat, weight_decay=0.0)]))
    print(f"[routing] registered optimizer factory + param_groups=[NNParamGroupSpec('*.mix.*')]: {seen[0][0]} groups, keys {seen[0][1]}, sizes {seen[0][2]}; "
          f"with a typo '*.mixx.*': {seen[1][0]} group(s), sizes {seen[1][2]}, no error -> groups carry no names/spec tag, so "
          f"'mHC params -> AdamW, matrices -> Muon' is routable only by group position (P-NAMED-PARAMS)")
    gm, grun = quiet(nnx_fit, spec, epochs=1, salt="groups", optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.1)
                     .param_groups([NNParamGroupSpec(name_pattern="*.mix.*", weight_decay=0.0, lr_multiplier=0.5)]).build())
    print(f"[routing] NNParamGroupSpec(name_pattern='*.mix.*', weight_decay=0.0, lr_multiplier=0.5) works today for AdamW-only training: "
          f"loss {train_losses(grun)[-1]:.3f} after 1 epoch")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native blocks (CORE+NATIVE+NNX) {loc('CORE') + loc('NATIVE') + loc('NNX')} | PROPOSED {proposed_loc()}")
