"""01 gated attention (SDPA output gate; Qiu et al., NeurIPS 2025) -- research code vs NNx today vs PROPOSED.

Run (cwd = a scratch dir; NNx writes ./runs/):
  PYTHONPATH=<nnx-develop>/src python 01_gated_attention.py
Sections tagged [CORE]/[MODEL]/[RLOOP]/[NNX]/[NATIVE] are counted for the LOC table at the end.
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, EPOCHS, LR = 16, 24, 32, 256, 32, 4, 2, 6, 1e-2

def make_tokens(n, seed):  # task: x_{i+1} = (x_i + k) mod V, k in {1,2,3} per sequence (needs attention to infer k)
    g = torch.Generator().manual_seed(seed)
    x0, k = torch.randint(0, V, (n, 1), generator=g), torch.randint(1, 4, (n, 1), generator=g)
    return (x0 + k * torch.arange(T + 1)) % V
train_ids, val_ids = make_tokens(N, 0), make_tokens(64, 1)
def loader(ids, bs): return DataLoader(TensorDataset(ids), batch_size=bs, shuffle=False)
def rule_acc(seqs, n_prompt):  # fraction of generated tokens that follow the sequence's own step k
    ok = tot = 0
    for s in seqs:
        k = (s[1] - s[0]) % V
        for i in range(n_prompt, len(s)):
            ok += int((s[i] - s[i - 1]) % V == k); tot += 1
    return ok / tot
def logits_of(out): return getattr(out, "logits", out)
def lm_loss(net, ids): return F.cross_entropy(logits_of(net(ids[:, :-1])).flatten(0, 1), ids[:, 1:].flatten())

# === [CORE] research core, verbatim from cores.py CORE 1 (+ the rotate-half rope from CORE 3) ===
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

def rope(x, base=10000.0):
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

# === [MODEL] research LM wrapper (pre-norm decoder around the core); NNx today keeps it as a raw module ===
class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.w13, self.w2 = nn.Linear(d, 2 * f, bias=False), nn.Linear(f, d, bias=False)
    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)

class Block(nn.Module):
    def __init__(self, d, mixer, f):
        super().__init__()
        self.n1, self.n2, self.mixer, self.ffn = nn.RMSNorm(d), nn.RMSNorm(d), mixer, SwiGLU(d, f)
    def forward(self, x):
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))

class GatedAttnRoPE(GatedAttention):
    def forward(self, x):
        return super().forward(x, rope=rope)

class TinyLM(nn.Module):
    def __init__(self, vocab, d, n_layers, make_mixer, f=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, make_mixer(), f) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def make_research_lm(cfg):
    return TinyLM(cfg["vocab"], cfg["d"], cfg["layers"], lambda: GatedAttnRoPE(cfg["d"], cfg["heads"], n_kv_heads=cfg["kv_heads"]))
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "kv_heads": 2}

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
        ids = torch.cat([ids, net(ids)[:, -1].argmax(-1, keepdim=True)], 1)
    net.train(); return ids

# === [NNX] NNx today: registered factory + CausalLMTask objective/eval + train + reload + generation primitives ===
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory,
                 NNCheckpoint, Checkpoints, Callback, apply_chain, sample_next_token)
from nnx.generation import TemperatureScaling
from nnx.lm_tasks import CausalLMTask

register_model_factory("arch.gated_attn_lm", 1, make_research_lm, replace=True)
task = CausalLMTask(vocab_size=V)  # alignment="shift_inputs": a batch is (ids,), the task shifts once

def nnx_fit(spec, epochs=EPOCHS, lr=LR, objective=None, callbacks=(), salt=None, **model_kw):
    model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY, **model_kw))
    run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                           optim=NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.0).build(),
                                           save_phase_checkpoints=False, overwrite_existing=True),
                      objective=objective or task.objective(), eval_step_fn=task.eval_step(), callbacks=list(callbacks), salt=salt)
    return model, run

@torch.no_grad()
def nnx_generate(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    # not in NNx yet: GenerativeNNModel.generate refuses registered/runtime nets, takes one str prompt, no token ids (P-GEN)
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = net(torch.tensor([out]))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [NATIVE] NNx-native variant: the gate as a block inside NNx's own TransformerNN (keeps RoPE + KV cache) ===
from nnx import TransformerNN, NNTransformerParams
from nnx.nn.net.transformer_layers import MultiHeadCausalAttention

class _GateThenProject(nn.Module):  # not in NNx yet: no seam between SDPA output and w_o (P-TFM-OPTS attn_gate)
    def __init__(self, proj):
        super().__init__(); self.proj, self.gate = proj, None
    def forward(self, a):
        return self.proj(a * self.gate)

class GatedMHCA(MultiHeadCausalAttention):  # NNx MHA (fused QKV, RoPE, KV cache) + elementwise output gate
    def __init__(self, d_model, n_heads, max_seq_len, **kw):
        super().__init__(d_model, n_heads, max_seq_len, **kw)
        self.w_gate = nn.Linear(d_model, d_model, bias=False)
        self.w_o = _GateThenProject(self.w_o)
    def forward(self, x, past_kv=None, use_cache=False):
        self.w_o.gate = torch.sigmoid(self.w_gate(x))
        return super().forward(x, past_kv=past_kv, use_cache=use_cache)

def gated_transformer(cfg):  # not in NNx yet: no GQA (n_kv_heads), no qk_norm in TransformerNN (P-TFM-OPTS)
    p = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=cfg["layers"], d_model=cfg["d"],
                            n_heads=cfg["heads"], max_seq_len=32, hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    for blk in net.blocks:
        blk.attn = GatedMHCA(p.d_model, p.n_heads, p.max_seq_len, rope_base=p.rope_base)
    return net
register_model_factory("arch.gated_transformer", 1, gated_transformer, replace=True)

@torch.no_grad()
def nnx_generate_cached(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    net.eval(); out = list(prompt_ids)
    logits, kv = net.forward_with_cache(torch.tensor([out]), past_kvs=None)  # NNx's concatenating KV cache
    for _ in range(n):
        out.append(sample_next_token(apply_chain(logits[:, -1], token_history=out, processors=list(processors))))
        logits, kv = net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)
    net.train(); return out

# === [PROPOSED] (not executed; counted separately) ===
PROPOSED = r'''
# PROPOSED (P-TFM-OPTS + P-GEN): gated attention is a TransformerNN option; nothing raw remains.
from nnx import GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams, Nets, Losses
from nnx.lm_tasks import CausalLMTask
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .attention(kv_heads=2, qk_norm=True, gate="elementwise")   # PROPOSED builder method (P-TFM-OPTS)
       .build())
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V)
run = lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va,
               optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
               objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0, return_logprobs=True)   # PROPOSED (P-GEN)
'''

# === [MEASURE] parity, learning, timing, generation, LOC, efficiency evidence ===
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

from nnx.objectives import LossTerm, ObjectiveResult
def exact_objective(loss_fn=lm_loss):  # measurement device: the research loss formula as one summed term
    def objective(ctx):
        return ObjectiveResult([LossTerm("loss", loss_fn(ctx.model.net, ctx.batch[0]), reduction="sum")])
    return objective

def proposed_loc():
    return sum(1 for l in PROPOSED.splitlines() if l.strip() and not l.strip().startswith("#"))

if __name__ == "__main__":
    print(f"torch {torch.__version__}; shapes V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; {EPOCHS} epochs x {N // B} steps")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.gated_attn_lm", 1, CFG, seed=0)
    nnx_model0 = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY))
    same_init = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), nnx_model0.net.state_dict().values()))
    print("[parity] identical init (ModelSpec seed=0 vs torch.manual_seed(0)):", same_init)
    ref_losses, raw_step = raw_train(ref)
    clock = StepClock(); t0 = time.process_time()
    model, run = quiet(nnx_fit, spec, callbacks=[clock])
    nnx_total = time.process_time() - t0
    nnx_losses = [i.train_edp.loss for i in run.idps if i.train_edp is not None]
    diff = max(abs(a - b) for a, b in zip(ref_losses, nnx_losses))
    _, exact_run = quiet(nnx_fit, spec, objective=exact_objective(), salt="exact")  # objective is not part of the run id
    ediff = max(abs(a - i.train_edp.loss) for a, i in zip(ref_losses, [i for i in exact_run.idps if i.train_edp is not None]))
    print(f"[parity] {len(ref_losses)} steps; max |loss_raw - loss_nnx|: CausalLMTask objective {diff:.2e}; engine with the research loss formula {ediff:.2e}; "
          f"first {ref_losses[0]:.4f}/{nnx_losses[0]:.4f} last {ref_losses[-1]:.4f}/{nnx_losses[-1]:.4f}")
    v = run.idps[-1].val_edp
    print(f"[learns] train loss {nnx_losses[0]:.3f} -> {nnx_losses[-1]:.3f} (ln V = {math.log(V):.3f}); val nll {v.loss:.4f} ppl {v.metrics['perplexity']:.3f} tok_acc {v.metrics['token_accuracy']:.3f}")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x), model.net(x), atol=1e-6))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy: {g_raw == g_nnx}; rule accuracy research {rule_acc(g_raw, 4):.3f} NNx {rule_acc(g_nnx, 4):.3f}; sample {g_nnx[0]}")
    print(f"[time] per-step CPU s (min over {EPOCHS} epochs of mean in-epoch step): raw {raw_step*1e3:.2f} ms | NNx {min(clock.per_epoch)*1e3:.2f} ms "
          f"(x{min(clock.per_epoch)/raw_step:.2f}); NNx whole train() incl. setup/val/checkpoints {nnx_total/len(nnx_losses)*1e3:.2f} ms/step")

    # NNx-native variant: gate inside TransformerNN blocks, trained the same way, decoded with NNx's KV cache
    nclock = StepClock()
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.gated_transformer", 1, CFG, seed=0), callbacks=[nclock])
    nl = [i.train_edp.loss for i in nrun.idps if i.train_edp is not None]; nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12) for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    print(f"[native] TransformerNN+GatedMHCA: train {nl[0]:.3f} -> {nl[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; KV-cached == uncached greedy: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    nre = NNModel.from_checkpoint(NNCheckpoint.load(run=nrun.id, type=Checkpoints.LAST))
    print("[native] reload rebuilt", type(nre.net).__name__, "with", type(nre.net.blocks[0].attn).__name__, "| same logits:", torch.allclose(nre.net(x), nat.net(x), atol=1e-6))

    # refusals / support that decide GPU efficiency of this route
    from nnx import GenerativeNNModel, CompileSpec, PrecisionPolicy
    def attempt(label, fn):
        try: r = quiet(fn); print(f"[support] ok      {label}" + (f": {r}" if r is not None else ""))
        except Exception as e: print(f"[support] refused {label}: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    attempt("GenerativeNNModel over a registered ModelSpec", lambda: GenerativeNNModel(net_params=None, params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)))
    attempt("compile= with a ModelSpec net + objective", lambda: NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).train(
            params=NNTrainParams(n_epochs=1, train_loader=loader(train_ids, B), optim=NNOptimParams.builder().adamw(max_lr=LR).build(),
            overwrite_existing=True), objective=task.objective(), compile=CompileSpec()))
    attempt("bf16 autocast (PrecisionPolicy) with a ModelSpec net + CausalLMTask objective on CPU",
            lambda: nnx_fit(spec, epochs=1, precision=PrecisionPolicy("bf16"))[1].precision.record()["effective"])
    attempt("accumulate_grad(2) + grad_clip(1.0) with the objective", lambda: NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).train(
            params=NNTrainParams(n_epochs=1, train_loader=loader(train_ids, B), overwrite_existing=True, seed=3,
            optim=NNOptimParams.builder().adamw(max_lr=LR).accumulate_grad(2).grad_clip(1.0).build()), objective=task.objective()).idps[-1].update_count)
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native block (NATIVE+NNX) {loc('NATIVE') + loc('NNX')} | PROPOSED {proposed_loc()}")

