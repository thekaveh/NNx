"""03 multi-head latent attention (MLA, DeepSeek-V2/V3) -- research code vs NNx today vs PROPOSED.

Run (cwd = a scratch dir; NNx writes ./runs/):  PYTHONPATH=<nnx-develop>/src python 03_mla.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, EPOCHS, LR = 16, 24, 32, 256, 32, 4, 2, 6, 1e-2
MLA_DIMS = dict(q_rank=24, kv_rank=16, d_nope=4, d_rope=4, d_v=8)   # d_nope + d_rope == d_v == d_model / heads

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

# === [CORE] research core, verbatim from cores.py CORE 3 (rope gains an `offset` for the latent-cache decode) ===
def rope(x, base=10000.0, offset=0):
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(offset, offset + T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

class MLA(nn.Module):
    def __init__(self, d_model, n_heads, q_rank=64, kv_rank=32, d_nope=16, d_rope=8, d_v=16):
        super().__init__()
        self.h, self.dn, self.dr, self.dv, self.r = n_heads, d_nope, d_rope, d_v, kv_rank
        self.q_a, self.q_norm = nn.Linear(d_model, q_rank, bias=False), nn.RMSNorm(q_rank)
        self.q_b = nn.Linear(q_rank, n_heads * (d_nope + d_rope), bias=False)
        self.kv_a = nn.Linear(d_model, kv_rank + d_rope, bias=False)
        self.kv_norm = nn.RMSNorm(kv_rank)
        self.kv_b = nn.Linear(kv_rank, n_heads * (d_nope + d_v), bias=False)
        self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_b(self.q_norm(self.q_a(x))).view(B, T, self.h, -1).transpose(1, 2)
        q_nope, q_rot = q.split([self.dn, self.dr], -1)
        c_kv, k_rot = self.kv_a(x).split([self.r, self.dr], -1)
        kv = self.kv_b(self.kv_norm(c_kv)).view(B, T, self.h, -1).transpose(1, 2)
        k_nope, v = kv.split([self.dn, self.dv], -1)
        k_rot = rope(k_rot.view(B, 1, T, self.dr)).expand(B, self.h, T, self.dr)
        q = torch.cat([q_nope, rope(q_rot)], -1)
        k = torch.cat([k_nope, k_rot], -1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=(self.dn + self.dr) ** -0.5)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, self.h * self.dv))

# === [MODEL] research LM wrapper (pre-norm decoder around the core); NNx today keeps it as a raw module ===
class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.w13, self.w2 = nn.Linear(d, 2 * f, bias=False), nn.Linear(f, d, bias=False)
    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)

class Block(nn.Module):
    def __init__(self, d, mixer, f=64):
        super().__init__()
        self.n1, self.n2, self.mixer, self.ffn = nn.RMSNorm(d), nn.RMSNorm(d), mixer, SwiGLU(d, f)
    def forward(self, x):
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))

class TinyLM(nn.Module):
    def __init__(self, vocab, d, n_layers, make_mixer):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, make_mixer()) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def make_research_lm(cfg):
    return TinyLM(cfg["vocab"], cfg["d"], cfg["layers"], lambda: MLA(cfg["d"], cfg["heads"], **cfg["mla"]))
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "mla": MLA_DIMS}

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

register_model_factory("arch.mla_lm", 1, make_research_lm, replace=True)  # not in NNx yet: MLA attention (P-TFM-OPTS attention="mla")
task = CausalLMTask(vocab_size=V)

def nnx_fit(spec, epochs=EPOCHS, lr=LR, objective=None, callbacks=(), salt=None, **model_kw):
    model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY, **model_kw))
    run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                           optim=NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.0).build(),
                                           save_phase_checkpoints=False, overwrite_existing=True),
                      objective=objective or task.objective(), eval_step_fn=task.eval_step(), callbacks=list(callbacks), salt=salt)
    return model, run

@torch.no_grad()
def nnx_generate(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    # not in NNx yet: generate() for registered nets (P-GEN); this research module has no cache -> full recompute per token
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = logits_of(net(torch.tensor([out])))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [NATIVE] NNx-native variant: MLA as the attention of NNx's TransformerNN, decoding through NNx's KV cache ===
from nnx import TransformerNN, NNTransformerParams
from nnx.nn.net.transformer_layers import RoPE, apply_rotary, build_causal_mask, RMSNorm

class MLAForTransformerNN(nn.Module):  # NNx cache seam: forward(x, past_kv, use_cache) -> (out, (k, v))
    def __init__(self, d_model, n_heads, max_seq_len, q_rank, kv_rank, d_nope, d_rope, d_v):
        super().__init__()
        self.h, self.dn, self.dr, self.dv, self.r = n_heads, d_nope, d_rope, d_v, kv_rank
        self.q_a, self.q_norm = nn.Linear(d_model, q_rank, bias=False), RMSNorm(q_rank)
        self.q_b = nn.Linear(q_rank, n_heads * (d_nope + d_rope), bias=False)
        self.kv_a, self.kv_norm = nn.Linear(d_model, kv_rank + d_rope, bias=False), RMSNorm(kv_rank)
        self.kv_b = nn.Linear(kv_rank, n_heads * (d_nope + d_v), bias=False)
        self.o_proj, self.rope = nn.Linear(n_heads * d_v, d_model, bias=False), RoPE(d_rope, max_seq_len)
    def forward(self, x, past_kv=None, use_cache=False):
        b, t, _ = x.shape
        offset = past_kv[0].size(-2) if use_cache and past_kv is not None else 0
        cos, sin = self.rope(t, offset)
        q_nope, q_rot = self.q_b(self.q_norm(self.q_a(x))).view(b, t, self.h, -1).transpose(1, 2).split([self.dn, self.dr], -1)
        c_kv, k_rot = self.kv_a(x).split([self.r, self.dr], -1)
        k_nope, v = self.kv_b(self.kv_norm(c_kv)).view(b, t, self.h, -1).transpose(1, 2).split([self.dn, self.dv], -1)
        k = torch.cat([k_nope, apply_rotary(k_rot.unsqueeze(1), cos, sin).expand(b, self.h, t, self.dr)], -1)
        q = torch.cat([q_nope, apply_rotary(q_rot, cos, sin)], -1)
        if use_cache and past_kv is not None:  # not in NNx yet: the cache must hold expanded per-head K/V, not the
            k, v = torch.cat([past_kv[0], k], 2), torch.cat([past_kv[1], v], 2)  # latent c_kv + k_rope (P-STATE-CACHE)
        mask = build_causal_mask(k.size(2), x.device)[-t:]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(o.transpose(1, 2).reshape(b, t, self.h * self.dv)), ((k, v) if use_cache else None)

def mla_transformer(cfg):
    p = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=cfg["layers"], d_model=cfg["d"],
                            n_heads=cfg["heads"], max_seq_len=32, hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    for blk in net.blocks:
        blk.attn = MLAForTransformerNN(p.d_model, p.n_heads, p.max_seq_len, **cfg["mla"])
    return net
register_model_factory("arch.mla_transformer", 1, mla_transformer, replace=True)

@torch.no_grad()
def nnx_generate_cached(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    net.eval(); out = list(prompt_ids)
    logits, kv = net.forward_with_cache(torch.tensor([out]), past_kvs=None)
    for _ in range(n):
        out.append(sample_next_token(apply_chain(logits[:, -1], token_history=out, processors=list(processors))))
        logits, kv = net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)
    net.train(); return out, kv

# === [STATE] user-written latent-cache decode for the research MLA: what a P-STATE-CACHE latent entry must hold ===
@torch.no_grad()
def mla_step(m, x, st, pos):  # st = {"c_kv": (B, t, kv_rank), "k_rot": (B, 1, t, d_rope)}: the compressed cache
    b = x.shape[0]
    q_nope, q_rot = m.q_b(m.q_norm(m.q_a(x))).view(b, 1, m.h, -1).transpose(1, 2).split([m.dn, m.dr], -1)
    c_kv, k_rot = m.kv_a(x).split([m.r, m.dr], -1)
    st["c_kv"] = torch.cat([st["c_kv"], c_kv], 1)
    st["k_rot"] = torch.cat([st["k_rot"], rope(k_rot.view(b, 1, 1, m.dr), offset=pos)], 2)
    t = st["c_kv"].shape[1]
    k_nope, v = m.kv_b(m.kv_norm(st["c_kv"])).view(b, t, m.h, -1).transpose(1, 2).split([m.dn, m.dv], -1)
    k = torch.cat([k_nope, st["k_rot"].expand(b, m.h, t, m.dr)], -1)
    q = torch.cat([q_nope, rope(q_rot, offset=pos)], -1)
    o = F.scaled_dot_product_attention(q, k, v, scale=(m.dn + m.dr) ** -0.5)
    return m.o_proj(o.transpose(1, 2).reshape(b, 1, m.h * m.dv))

@torch.no_grad()
def decode_with_latent_cache(net, prompt_ids, n):
    net.eval(); out = list(prompt_ids)
    caches = [{"c_kv": torch.zeros(1, 0, blk.mixer.r), "k_rot": torch.zeros(1, 1, 0, blk.mixer.dr)} for blk in net.blocks]
    for pos in range(len(prompt_ids) + n - 1):
        x = net.embed(torch.tensor([[out[pos]]]))
        for blk, st in zip(net.blocks, caches):
            x = x + mla_step(blk.mixer, blk.n1(x), st, pos)
            x = x + blk.ffn(blk.n2(x))
        if pos >= len(prompt_ids) - 1:
            out.append(int(net.head(net.norm(x))[0, -1].argmax()))
    net.train(); return out, caches

# === [PROPOSED] (not executed; counted separately) ===
PROPOSED = r'''
# PROPOSED (P-TFM-OPTS attention="mla" + P-STATE-CACHE latent entries + P-GEN)
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .attention(kind="mla", mla=NNMLAParams(q_rank=24, kv_rank=16, d_nope=4, d_rope=4, d_v=8))   # PROPOSED
       .build())
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
         objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)   # PROPOSED: cache holds c_kv + k_rope per token (LatentKVCache)
'''

# === [MEASURE] parity, learning, timing, generation, LOC ===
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

def compare(name, cfg, spec_id, epochs):
    torch.manual_seed(0); ref = make_research_lm(cfg)
    spec = ModelSpec(spec_id, 1, cfg, seed=0)
    same_init = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).net.state_dict().values()))
    ref_losses, raw_step = raw_train(ref, epochs=epochs)
    clock = StepClock(); t0 = time.process_time()
    model, run = quiet(nnx_fit, spec, epochs=epochs, callbacks=[clock])
    nnx_total = time.process_time() - t0
    exact_model, exact_run = quiet(nnx_fit, spec, epochs=epochs, objective=exact_objective(), salt="exact")  # objective is not in the run id
    nl, el = train_losses(run), train_losses(exact_run)
    v = run.idps[-1].val_edp
    print(f"[{name}] identical init {same_init}; {len(nl)} steps; max |loss_raw - loss_nnx|: CausalLMTask objective {max(abs(a - b) for a, b in zip(ref_losses, nl)):.2e} "
          f"(step 0: {abs(ref_losses[0] - nl[0]):.1e}); engine with the research loss formula {max(abs(a - b) for a, b in zip(ref_losses, el)):.2e}")
    print(f"[{name}] learns: train {nl[0]:.3f} -> {nl[-1]:.3f} (ln V = {math.log(V):.3f}); val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    print(f"[{name}] per-step CPU (min over {epochs} epochs): raw {raw_step*1e3:.2f} ms | NNx {min(clock.per_epoch)*1e3:.2f} ms (x{min(clock.per_epoch)/raw_step:.2f}); "
          f"NNx whole train() {nnx_total/len(nl)*1e3:.2f} ms/step")
    return ref, model, run, exact_model

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; MLA {MLA_DIMS}; {EPOCHS} epochs x {N // B} steps")
    ref, model, run, exact = compare("MLA", CFG, "arch.mla_lm", EPOCHS)
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x), model.net(x), atol=1e-6))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} "
          f"NNx(CausalLMTask) {rule_acc(g_nnx, 4):.3f}; sample {g_nnx[0]}")
    g_lat = [decode_with_latent_cache(model.net, p.tolist(), 12)[0] for p in prompts]
    _, lat = decode_with_latent_cache(model.net, prompts[0].tolist(), 12)
    print(f"[latent-cache] user-written latent decode == full recompute: {g_lat == g_nnx}; cache per layer {[{k: tuple(v.shape) for k, v in c.items()} for c in lat][0]}")
    nclock = StepClock()
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.mla_transformer", 1, CFG, seed=0), callbacks=[nclock])
    nl = train_losses(nrun); nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12)[0] for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    _, kv = nnx_generate_cached(nat.net, prompts[0].tolist(), 12)
    print(f"[native] TransformerNN+MLA: train {nl[0]:.3f} -> {nl[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; KV-cached == uncached greedy: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    r, dr, h, dh = MLA_DIMS["kv_rank"], MLA_DIMS["d_rope"], H, D // H
    print(f"[cache] NNx past_kvs entry per layer: k {tuple(kv[0][0].shape)} v {tuple(kv[0][1].shape)} -> {2 * h * dh} floats/token/layer; "
          f"MLA latent: {r + dr} floats/token/layer ({2 * h * dh / (r + dr):.1f}x smaller here; DeepSeek-V3 dims 128 heads x (192+128) vs 512+64: "
          f"{128 * (192 + 128) / (512 + 64):.0f}x)")
    nre = NNModel.from_checkpoint(NNCheckpoint.load(run=nrun.id, type=Checkpoints.LAST))
    print("[native] reload rebuilt", type(nre.net).__name__, "with", type(nre.net.blocks[0].attn).__name__, "| same logits:", torch.allclose(nre.net(x), nat.net(x), atol=1e-6))
    try:
        latent = [(torch.zeros(1, 3, r + dr), torch.zeros(1, 3, r + dr)) for _ in nat.net.blocks]
        nat.net.forward_with_cache(torch.tensor([[1]]), past_kvs=latent)
    except Exception as e:
        print(f"[cache] NNx refuses a latent cache entry: {type(e).__name__}: {e}")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native block (NATIVE+NNX) {loc('NATIVE') + loc('NNX')} | latent decode (STATE) {loc('STATE')} | PROPOSED {proposed_loc()}")
