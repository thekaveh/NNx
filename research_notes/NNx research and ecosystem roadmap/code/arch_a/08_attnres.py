"""08 Block Attention Residuals (Kimi, 2026; softmax-over-depth mixing of block summaries replaces x + f(x))
-- research code vs NNx today vs PROPOSED.   Run: PYTHONPATH=<nnx-develop>/src python 08_attnres.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, LPB, EPOCHS, LR = 16, 24, 32, 256, 32, 4, 4, 2, 6, 1e-2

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

# === [CORE] research core, verbatim from cores.py CORE 8 ===
def block_attn_res(blocks, partial, w, norm):
    V = torch.stack(blocks + ([partial] if partial is not None else []))  # (N, B, T, D)
    logits = torch.einsum("d,nbtd->nbt", w, norm(V))
    return torch.einsum("nbt,nbtd->btd", logits.softmax(0), V)

class AttnResLayer(nn.Module):
    def __init__(self, d, attn, mlp, layer_idx, layers_per_block=2):
        super().__init__()
        self.attn, self.mlp, self.i, self.lpb = attn, mlp, layer_idx, layers_per_block
        self.w_attn, self.w_mlp = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.rn_attn, self.rn_mlp = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn_norm, self.mlp_norm = nn.RMSNorm(d), nn.RMSNorm(d)
    def forward(self, blocks, partial):
        h = block_attn_res(blocks, partial, self.w_attn, self.rn_attn)
        if self.i > 0 and self.i % self.lpb == 0:
            blocks, partial = blocks + [partial], None
        a = self.attn(self.attn_norm(h))
        partial = a if partial is None else partial + a
        h = block_attn_res(blocks, partial, self.w_mlp, self.rn_mlp)
        partial = partial + self.mlp(self.mlp_norm(h))
        return blocks, partial

# === [MODEL] research LM: blocks=[embeddings]; every layer reads a softmax-over-depth mix; final mix -> norm -> head ===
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

class AttnResLM(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, lpb):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(AttnResLayer(d, Attn(d, heads), SwiGLU(d, 64), i, lpb) for i in range(n_layers))
        self.w_out, self.rn_out = nn.Parameter(torch.zeros(d)), nn.RMSNorm(d)
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        blocks, partial = [self.embed(ids)], None
        for layer in self.layers:
            blocks, partial = layer(blocks, partial)
        return self.head(self.norm(block_attn_res(blocks, partial, self.w_out, self.rn_out)))

def make_research_lm(cfg):
    return AttnResLM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["layers_per_block"])
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "layers_per_block": LPB}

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

register_model_factory("arch.attnres_lm", 1, make_research_lm, replace=True)  # not in NNx yet: residual="attnres_block" (P-TFM-OPTS)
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

# === [NATIVE] NNx-native variant: Block AttnRes around NNx's MultiHeadCausalAttention / SwiGLU, TransformerNN cache protocol ===
from nnx.nn.net.transformer_layers import MultiHeadCausalAttention, RMSNorm, SwiGLU as NNxSwiGLU

class AttnResTransformer(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, lpb, max_seq_len=32):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(AttnResLayer(d, MultiHeadCausalAttention(d, heads, max_seq_len), NNxSwiGLU(d), i, lpb) for i in range(n_layers))
        self.w_out, self.rn_out = nn.Parameter(torch.zeros(d)), RMSNorm(d)
        self.norm_out, self.lm_head = RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_embed.weight
        nn.init.normal_(self.tok_embed.weight, std=0.02)
    def _run(self, ids, past_kvs=None, use_cache=False):
        blocks, partial, new = [self.tok_embed(ids)], None, []
        for i, ly in enumerate(self.layers):  # AttnResLayer.forward inlined: NNx attention returns (out, kv)
            h = block_attn_res(blocks, partial, ly.w_attn, ly.rn_attn)
            if ly.i > 0 and ly.i % ly.lpb == 0:
                blocks, partial = blocks + [partial], None
            a, kv = ly.attn(ly.attn_norm(h), past_kv=None if past_kvs is None else past_kvs[i], use_cache=use_cache)
            partial = a if partial is None else partial + a
            partial = partial + ly.mlp(ly.mlp_norm(block_attn_res(blocks, partial, ly.w_mlp, ly.rn_mlp)))
            new.append(kv)
        return self.lm_head(self.norm_out(block_attn_res(blocks, partial, self.w_out, self.rn_out))), new
    def forward(self, ids):
        return self._run(ids)[0]
    def forward_with_cache(self, tokens, past_kvs=None):  # same protocol as TransformerNN.forward_with_cache
        return self._run(tokens, past_kvs, use_cache=True)

register_model_factory("arch.attnres_transformer", 1,
                       lambda c: AttnResTransformer(c["vocab"], c["d"], c["layers"], c["heads"], c["layers_per_block"]), replace=True)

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
# PROPOSED (P-TFM-OPTS residual="attnres_block" + P-GEN)
net = (NNTransformerParams.builder().vocab(V).layers(n=4, heads=4, d_model=32).context(max_seq_len=32)
       .residual(kind="attnres_block", block_size=2).build())                              # PROPOSED (P-TFM-OPTS)
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
optim = NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.1).param_groups(
    [NNParamGroupSpec(name_pattern="*.attnres.*", weight_decay=0.0)]).build()   # glob works today; PROPOSED module name "attnres"
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=optim), objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)   # plain KV cache suffices: depth mixing is per-token
'''

# === [MEASURE] parity, learning, timing, generation, depth-mixing weights, LOC ===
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
def final_mix_weights(net, ids):  # mean softmax-over-depth weights of the final read-out: [embeddings, block 1, ..., partial]
    blocks, partial = [net.embed(ids)], None
    for layer in net.layers:
        blocks, partial = layer(blocks, partial)
    Vs = torch.stack(blocks + [partial])
    return torch.einsum("d,nbtd->nbt", net.w_out, net.rn_out(Vs)).softmax(0).mean((1, 2))

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; layers per block {LPB}; {EPOCHS} epochs x {N // B} steps")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.attnres_lm", 1, CFG, seed=0)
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
    w = final_mix_weights(model.net, val_ids[:, :-1])
    print(f"[learns] train {nl[0]:.3f} -> {nl[-1]:.3f} (ln V = {math.log(V):.3f}); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}; "
          f"final read-out depth weights [emb, block1, partial] {[round(x, 3) for x in w.tolist()]} (uniform at init)")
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
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.attnres_transformer", 1, CFG, seed=0), callbacks=[nclock])
    nl2 = train_losses(nrun); nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12) for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    print(f"[native] Block AttnRes over NNx MultiHeadCausalAttention/SwiGLU: train {nl2[0]:.3f} -> {nl2[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; KV-cached == uncached: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    from nnx import NNParamGroupSpec
    nd, ndrun = quiet(nnx_fit, spec, salt="wd", optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.1)
                      .param_groups([NNParamGroupSpec(name_pattern="*w_*", weight_decay=0.0)]).build())
    print(f"[groups] AdamW wd=0.1 with NNParamGroupSpec(name_pattern='*w_*', weight_decay=0.0) (pseudo-queries undecayed): "
          f"train {train_losses(ndrun)[0]:.3f} -> {train_losses(ndrun)[-1]:.3f}; matched params "
          f"{sum(1 for n, _ in nd.net.named_parameters() if __import__('fnmatch').fnmatchcase(n, '*w_*'))}; the same glob on the native net (NNx names "
          f"attention weights w_qkv/w_o) also matches {sum(1 for n, _ in nat.net.named_parameters() if __import__('fnmatch').fnmatchcase(n, '*w_*') and n.endswith('.weight'))} attention matrices")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native blocks (CORE+NATIVE+NNX) {loc('CORE') + loc('NATIVE') + loc('NNX')} | PROPOSED {proposed_loc()}")
