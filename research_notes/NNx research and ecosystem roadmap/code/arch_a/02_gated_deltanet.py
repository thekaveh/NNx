"""02 Gated DeltaNet / Kimi Delta Attention in a hybrid stack (GDN, GDN, gated attention) -- research vs NNx today vs PROPOSED.

Written from the paper equations / MIT flash-linear-attention reference (cores.py CORE 2), NOT from the
NVIDIA non-commercial NVlabs/GatedDeltaNet repository.
Run (cwd = a scratch dir; NNx writes ./runs/):  PYTHONPATH=<nnx-develop>/src python 02_gated_deltanet.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, EPOCHS, LR = 16, 24, 32, 256, 32, 4, 6, 1e-2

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

# === [CORE] research cores, verbatim from cores.py CORE 2 (GDN/KDA) and CORE 1 (gated attention) + rope ===
def gated_delta_rule(q, k, v, g, beta):
    B, T, H, K = k.shape
    q = q * K ** -0.5
    S = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        a = g[:, t].exp()
        S = S * (a[..., None, None] if a.dim() == 2 else a[..., None])
        kv_mem = (S * k[:, t, ..., None]).sum(-2)
        delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
        S = S + k[:, t, ..., None] * delta[..., None, :]
        out.append((S * q[:, t, ..., None]).sum(-2))
    return torch.stack(out, 1)

class GatedDeltaNet(nn.Module):
    def __init__(self, d_model, n_heads, head_k=64, head_v=64, conv=4, channelwise=False):
        super().__init__()
        self.h, self.dk, self.dv, self.cw = n_heads, head_k, head_v, channelwise
        dq, dvv = n_heads * head_k, n_heads * head_v
        self.in_proj = nn.Linear(d_model, 2 * dq + 2 * dvv, bias=False)
        self.ab_proj = nn.Linear(d_model, (dq if channelwise else n_heads) + n_heads, bias=False)
        self.conv = nn.Conv1d(2 * dq + dvv, 2 * dq + dvv, conv, groups=2 * dq + dvv, padding=conv - 1)
        n_a = dq if channelwise else n_heads
        self.A_log = nn.Parameter(torch.empty(n_a).uniform_(1, 16).log())
        self.dt_bias = nn.Parameter(torch.ones(n_a))
        self.norm = nn.RMSNorm(head_v)
        self.out_proj = nn.Linear(dvv, d_model, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        qkv, z = self.in_proj(x).split([2 * self.h * self.dk + self.h * self.dv, self.h * self.dv], -1)
        qkv = F.silu(self.conv(qkv.transpose(1, 2))[..., :T].transpose(1, 2))
        q, k, v = qkv.split([self.h * self.dk, self.h * self.dk, self.h * self.dv], -1)
        q = F.normalize(q.view(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(k.view(B, T, self.h, self.dk), dim=-1)
        v = v.view(B, T, self.h, self.dv)
        a, b = self.ab_proj(x).split([self.A_log.numel(), self.h], -1)
        g = -self.A_log.exp() * F.softplus(a + self.dt_bias)
        g = g.view(B, T, self.h, self.dk) if self.cw else g
        o = gated_delta_rule(q, k, v, g, b.sigmoid())
        o = self.norm(o) * F.silu(z.view(B, T, self.h, self.dv))
        return self.out_proj(o.reshape(B, T, -1))

class GatedAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads=None, headwise=False, qk_norm=True):
        super().__init__()
        self.h, self.hkv, self.dh = n_heads, n_kv_heads or n_heads, d_model // n_heads
        self.g = 1 if headwise else self.dh
        self.q_proj = nn.Linear(d_model, n_heads * (self.dh + self.g), bias=False)
        self.k_proj = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.v_proj = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.o_proj = nn.Linear(n_heads * self.dh, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.dh) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.dh) if qk_norm else nn.Identity()
    def forward(self, x, rope=None):
        B, T, _ = x.shape
        q, gate = self.q_proj(x).view(B, T, self.h, self.dh + self.g).split([self.dh, self.g], -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.hkv, self.dh)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.hkv, self.dh).transpose(1, 2)
        if rope is not None:
            q, k = rope(q), rope(k)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.hkv != self.h)
        o = o.transpose(1, 2) * torch.sigmoid(gate)
        return self.o_proj(o.reshape(B, T, self.h * self.dh))

def rope(x, base=10000.0, offset=0):  # CORE 3 rope; `offset` added for the cached decode below
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(offset, offset + T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

# === [MODEL] research hybrid LM wrapper: layers (GDN, GDN, gated attention), pre-norm, SwiGLU FFN ===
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

class GatedAttnRoPE(GatedAttention):
    def forward(self, x):
        return super().forward(x, rope=rope)

class HybridLM(nn.Module):
    def __init__(self, vocab, d, pattern, heads, channelwise):
        super().__init__()
        mk = {"gdn": lambda: GatedDeltaNet(d, 2, head_k=16, head_v=16, channelwise=channelwise),
              "attn": lambda: GatedAttnRoPE(d, heads, n_kv_heads=2)}
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, mk[kind]()) for kind in pattern)
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def make_research_lm(cfg):
    return HybridLM(cfg["vocab"], cfg["d"], cfg["pattern"], cfg["heads"], cfg["channelwise"])
CFG = {"vocab": V, "d": D, "pattern": ["gdn", "gdn", "attn"], "heads": H, "channelwise": False}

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

register_model_factory("arch.gdn_hybrid_lm", 1, make_research_lm, replace=True)  # not in NNx yet: GDN/KDA mixer + hybrid layer pattern (P-TFM-OPTS)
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
    # not in NNx yet: no recurrent-state cache (P-STATE-CACHE) and no generate() for registered nets (P-GEN): full recompute per token
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = logits_of(net(torch.tensor([out])))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [STATE] user-written O(1)-per-token decode: exactly what a P-STATE-CACHE layer cache must carry ===
@torch.no_grad()
def gdn_step(m, x, st):  # x (B,1,D); st = {"conv": (B, C, conv-1), "S": (B, H, K, V)}
    Bn = x.shape[0]
    qkv, z = m.in_proj(x).split([2 * m.h * m.dk + m.h * m.dv, m.h * m.dv], -1)
    buf = torch.cat([st["conv"], qkv.transpose(1, 2)], -1); st["conv"] = buf[..., 1:]
    qkv = F.silu((buf * m.conv.weight.squeeze(1)).sum(-1) + m.conv.bias)
    q, k, v = qkv.split([m.h * m.dk, m.h * m.dk, m.h * m.dv], -1)
    q = F.normalize(q.view(Bn, m.h, m.dk), dim=-1) * m.dk ** -0.5
    k, v = F.normalize(k.view(Bn, m.h, m.dk), dim=-1), v.view(Bn, m.h, m.dv)
    a, b = m.ab_proj(x[:, 0]).split([m.A_log.numel(), m.h], -1)
    g = (-m.A_log.exp() * F.softplus(a + m.dt_bias)).exp()
    S = st["S"] * (g.view(Bn, m.h, m.dk, 1) if m.cw else g[..., None, None])
    S = S + k[..., None] * ((v - (S * k[..., None]).sum(-2)) * b.sigmoid()[..., None])[..., None, :]
    st["S"] = S
    o = m.norm((S * q[..., None]).sum(-2)) * F.silu(z.view(Bn, m.h, m.dv))
    return m.out_proj(o.reshape(Bn, 1, -1))

@torch.no_grad()
def attn_step(m, x, st, pos):  # st = {"k": (B,Hkv,t,dh), "v": ...}: an ordinary growing KV cache
    Bn = x.shape[0]
    q, gate = m.q_proj(x).view(Bn, 1, m.h, m.dh + m.g).split([m.dh, m.g], -1)
    q = rope(m.q_norm(q).transpose(1, 2), offset=pos)
    k = rope(m.k_norm(m.k_proj(x).view(Bn, 1, m.hkv, m.dh)).transpose(1, 2), offset=pos)
    st["k"] = torch.cat([st["k"], k], 2); st["v"] = torch.cat([st["v"], m.v_proj(x).view(Bn, 1, m.hkv, m.dh).transpose(1, 2)], 2)
    o = F.scaled_dot_product_attention(q, st["k"], st["v"], enable_gqa=m.hkv != m.h)
    return m.o_proj((o.transpose(1, 2) * torch.sigmoid(gate)).reshape(Bn, 1, m.h * m.dh))

@torch.no_grad()
def decode_with_state(net, prompt_ids, n):
    net.eval(); out, caches = list(prompt_ids), []
    for blk in net.blocks:
        m = blk.mixer
        caches.append({"conv": torch.zeros(1, m.conv.in_channels, m.conv.kernel_size[0] - 1), "S": torch.zeros(1, m.h, m.dk, m.dv)}
                      if isinstance(m, GatedDeltaNet) else {"k": torch.zeros(1, m.hkv, 0, m.dh), "v": torch.zeros(1, m.hkv, 0, m.dh)})
    for pos in range(len(prompt_ids) + n - 1):
        x = net.embed(torch.tensor([[out[pos]]]))
        for blk, st in zip(net.blocks, caches):
            h = blk.n1(x)
            x = x + (gdn_step(blk.mixer, h, st) if isinstance(blk.mixer, GatedDeltaNet) else attn_step(blk.mixer, h, st, pos))
            x = x + blk.ffn(blk.n2(x))
        if pos >= len(prompt_ids) - 1:
            out.append(int(net.head(net.norm(x))[0, -1].argmax()))
    net.train(); return out, caches

# === [PROPOSED] (not executed; counted separately) ===
PROPOSED = r'''
# PROPOSED (P-TFM-OPTS mixer pattern + P-STATE-CACHE + P-GEN): the hybrid is a TransformerNN config.
net = (NNTransformerParams.builder().vocab(V).layers(n=3, heads=4, d_model=32).context(max_seq_len=32)
       .attention(kv_heads=2, qk_norm=True, gate="elementwise")                      # PROPOSED (P-TFM-OPTS)
       .mixers(pattern=("gated_deltanet", "gated_deltanet", "attention"),            # PROPOSED (P-TFM-OPTS)
               gated_deltanet=NNGatedDeltaNetParams(heads=2, head_k=16, head_v=16, conv=4, decay="headwise"))  # "channelwise" = KDA
       .build())
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
         objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)   # PROPOSED: KV cache for attention layers + recurrent state for GDN layers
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
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D}; pattern {CFG['pattern']}; {EPOCHS} epochs x {N // B} steps")
    ref, model, run, exact = compare("GDN hybrid", CFG, "arch.gdn_hybrid_lm", EPOCHS)
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x), model.net(x), atol=1e-6))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    t0 = time.process_time(); g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]; t_full = time.process_time() - t0
    t0 = time.process_time(); g_st = [decode_with_state(model.net, p.tolist(), 12)[0] for p in prompts]; t_state = time.process_time() - t0
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} "
          f"NNx(CausalLMTask) {rule_acc(g_nnx, 4):.3f}; sample {g_nnx[0]}")
    print(f"[state-decode] recurrent-state decode == full recompute: {g_st == g_nnx}; CPU per sequence (16 tokens): full recompute "
          f"{t_full/8*1e3:.1f} ms vs state {t_state/8*1e3:.1f} ms")
    _, caches = decode_with_state(model.net, prompts[0].tolist(), 12)
    print("[state-decode] per-layer cache contents:", [{k: tuple(v.shape) for k, v in c.items()} for c in caches])
    kcfg = dict(CFG, channelwise=True)
    register_model_factory("arch.kda_hybrid_lm", 1, make_research_lm, replace=True)
    kref, kmodel, _, _ = compare("KDA hybrid (channelwise decay)", kcfg, "arch.kda_hybrid_lm", 3)
    gk = [nnx_generate(kmodel.net, p.tolist(), 12) for p in prompts]
    print(f"[KDA] state decode == full recompute: {[decode_with_state(kmodel.net, p.tolist(), 12)[0] for p in prompts] == gk}; rule acc {rule_acc(gk, 4):.3f}")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | user-written state decode (STATE) {loc('STATE')} | PROPOSED {proposed_loc()}")
