"""06 multi-token prediction (DeepSeek-V3 sequential MTP modules, depth 2, lambda 0.3) -- research vs NNx today vs PROPOSED.

Run (cwd = a scratch dir; NNx writes ./runs/):  PYTHONPATH=<nnx-develop>/src python 06_mtp.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, EPOCHS, LR, DEPTH, LAM = 16, 24, 32, 256, 32, 4, 2, 6, 1e-2, 2, 0.3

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

# === [CORE] research core, verbatim from cores.py CORE 6 ===
class MTPModule(nn.Module):
    def __init__(self, d_model, block):
        super().__init__()
        self.norm_h, self.norm_e = nn.RMSNorm(d_model), nn.RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = block
    def forward(self, h_prev, emb_next):
        return self.block(self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(emb_next)], -1)))

def mtp_loss(h_main, tokens, embed, head, modules, lam=0.3):
    T, h, losses = tokens.shape[1], h_main, []
    for k, m in enumerate(modules, start=1):
        if T - k - 1 <= 0:
            break
        h = m(h[:, : T - k], embed(tokens[:, k:]))
        logits = head(h[:, :-1])
        losses.append(F.cross_entropy(logits.flatten(0, 1), tokens[:, k + 1 :].flatten()))
    return lam * torch.stack(losses).mean()

# === [MODEL] research LM: main decoder returning (logits, hidden) + DEPTH MTP modules sharing embed/head ===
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

class Block(nn.Module):
    def __init__(self, d, h, f=64):
        super().__init__()
        self.n1, self.n2, self.mixer, self.ffn = nn.RMSNorm(d), nn.RMSNorm(d), Attn(d, h), SwiGLU(d, f)
    def forward(self, x):
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))

class LMOut:  # `.logits` is the attribute NNx's CausalLMTask reads (lm_tasks.py:434)
    def __init__(self, logits, hidden):
        self.logits, self.hidden = logits, hidden

class MTPLM(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, depth):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        self.mtp = nn.ModuleList(MTPModule(d, Block(d, heads)) for _ in range(depth))
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return LMOut(self.head(self.norm(x)), x)

def make_research_lm(cfg):
    return MTPLM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["depth"])
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "depth": DEPTH}
def mtp_lm_loss(net, ids):  # research loss: main next-token CE + lam * mean_k CE_k
    out = net(ids[:, :-1])
    ce = F.cross_entropy(out.logits.flatten(0, 1), ids[:, 1:].flatten())
    return ce + mtp_loss(out.hidden, ids, net.embed, net.head, net.mtp, lam=LAM)

# === [RLOOP] research training + greedy generation loop (raw PyTorch) ===
def raw_train(net, epochs=EPOCHS, lr=LR, after_step=None, loss_fn=mtp_lm_loss):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    losses, per_epoch = [], []
    for _ in range(epochs):
        deltas, t_prev = [], time.process_time()
        for (ids,) in loader(train_ids, B):
            loss = loss_fn(net, ids)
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

# === [NNX] NNx today: factory + an Objective with one LossTerm per prediction depth (built from CausalLMTask parts) ===
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory,
                 NNCheckpoint, Checkpoints, Callback, NNEvaluationDataPoint, apply_chain, sample_next_token)
from nnx.generation import TemperatureScaling
from nnx.lm_tasks import CausalLMTask
from nnx.objectives import LossTerm, Objective, ObjectiveResult

register_model_factory("arch.mtp_lm", 1, make_research_lm, replace=True)  # not in NNx yet: MTP heads on TransformerNN (P-TFM-OPTS mtp_depth)
task = CausalLMTask(vocab_size=V)

class MTPObjective(Objective):  # not in NNx yet: CausalLMTask.objective(mtp_depth=, mtp_weight=)
    def __init__(self, lam=LAM):
        super().__init__(); self.lam = lam
    def __call__(self, ctx):
        net = ctx.model.net
        inputs, targets, mask = task.split(ctx.batch)
        ids = torch.cat([inputs, targets[:, -1:]], 1)                   # full sequence for the deeper targets
        out = net(inputs)
        ce, nll, correct, n = task.token_sums(out.logits, targets, task.valid(targets, mask))
        terms, h = [LossTerm("token_ce", ce, n)], out.hidden
        for k, m in enumerate(net.mtp, start=1):                        # depth k predicts token i + k + 1
            h = m(h[:, : ids.shape[1] - k], net.embed(ids[:, k:]))
            tgt = ids[:, k + 1:]                                         # (loss masks would need the same shift)
            ck, _, _, nk = task.token_sums(net.head(h[:, :-1]), tgt, task.valid(tgt, None))
            terms.append(LossTerm(f"mtp_{k}", ck, nk, weight=self.lam / len(net.mtp)))
        rec = NNEvaluationDataPoint(kind="causal_lm", count=n, status="ok",
                                    metrics={"nll": nll / n, "token_accuracy": correct / n, **{t.name: t.value for t in terms[1:]}})
        return ObjectiveResult(terms, rec)

def nnx_fit(spec, epochs=EPOCHS, lr=LR, objective=None, callbacks=(), salt=None, accumulate=1, **model_kw):
    model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY, **model_kw))
    run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                           optim=NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.0).accumulate_grad(accumulate).build(),
                                           save_phase_checkpoints=False, overwrite_existing=True),
                      objective=objective or MTPObjective(), eval_step_fn=task.eval_step(), callbacks=list(callbacks), salt=salt)
    return model, run

@torch.no_grad()
def nnx_generate(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    # not in NNx yet: generate() for registered nets (P-GEN); MTP heads unused (no speculative decoding)
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = logits_of(net(torch.tensor([out])))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [NATIVE] NNx-native variant: MTP modules on top of NNx's TransformerNN trunk (main path keeps the KV cache) ===
from nnx import TransformerNN, NNTransformerParams
from nnx.nn.net.transformer_layers import TransformerBlock

class _NoCache(nn.Module):
    def __init__(self, blk):
        super().__init__(); self.blk = blk
    def forward(self, x):
        return self.blk(x)[0]

class MTPTransformer(nn.Module):
    def __init__(self, p, depth):
        super().__init__()
        self.trunk = TransformerNN(p)
        self.mtp = nn.ModuleList(MTPModule(p.d_model, _NoCache(TransformerBlock(p.d_model, p.n_heads, p.ffn_mult, p.max_seq_len))) for _ in range(depth))
    embed = property(lambda self: self.trunk.tok_embed)
    head = property(lambda self: self.trunk.lm_head)
    def forward(self, ids):  # not in NNx yet: TransformerNN.forward cannot return the final hidden state
        x = self.trunk.tok_embed(ids)
        for blk in self.trunk.blocks:
            x, _ = blk(x)
        return LMOut(self.trunk.lm_head(self.trunk.norm_out(x)), x)
    def forward_with_cache(self, tokens, past_kvs=None):
        return self.trunk.forward_with_cache(tokens, past_kvs)

def mtp_transformer(cfg):
    return MTPTransformer(NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=cfg["layers"], d_model=cfg["d"],
                                              n_heads=cfg["heads"], max_seq_len=32, hidden_dims=None, dropout_prob=0.0), cfg["depth"])
register_model_factory("arch.mtp_transformer", 1, mtp_transformer, replace=True)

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
# PROPOSED (P-TFM-OPTS mtp_depth + CausalLMTask MTP terms + P-GEN speculative decoding with the MTP heads)
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .mtp(depth=2).build())                                                            # PROPOSED (P-TFM-OPTS)
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V)
lm.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
         objective=task.objective(mtp_weight=0.3),          # PROPOSED: token_ce + mtp_1..mtp_D LossTerms (masks shifted per depth)
         eval_step_fn=task.eval_step())                     # PROPOSED: also reports mtp_k accuracy
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0, speculative="mtp")   # PROPOSED (P-GEN): draft with MTP heads, verify, roll back cache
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

def exact_objective(loss_fn=mtp_lm_loss):  # measurement device: the research loss formula as one summed term
    def objective(ctx):
        return ObjectiveResult([LossTerm("loss", loss_fn(ctx.model.net, ctx.batch[0]), reduction="sum")])
    return objective

def train_losses(run): return [i.train_edp.loss for i in run.idps if i.train_edp is not None]

@torch.no_grad()
def mtp1_stats(net, ids):  # depth-1 head on val: accuracy for token i+2 and agreement with the main model's teacher-forced prediction
    net.eval(); out = net(ids[:, :-1])
    h = net.mtp[0](out.hidden[:, : ids.shape[1] - 1], net.embed(ids[:, 1:]))
    draft = net.head(h[:, :-1]).argmax(-1)                     # predicts ids[:, 2:]
    main_next = out.logits[:, 1:].argmax(-1)                   # main model's teacher-forced prediction for ids[:, 2:]
    net.train()
    return (draft == ids[:, 2:]).float().mean().item(), (draft == main_next).float().mean().item()

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L}; MTP depth {DEPTH} lambda {LAM}; {EPOCHS} epochs x {N // B} steps")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.mtp_lm", 1, CFG, seed=0)
    same = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).net.state_dict().values()))
    ref_losses, raw_step = raw_train(ref)
    clock = StepClock(); t0 = time.process_time()
    model, run = quiet(nnx_fit, spec, callbacks=[clock])
    nnx_total = time.process_time() - t0
    exact, erun = quiet(nnx_fit, spec, objective=exact_objective(), salt="exact")
    nl, el = train_losses(run), train_losses(erun)
    print(f"[parity] identical init {same}; {len(nl)} steps; max |loss_raw - loss_nnx| (total CE + MTP): MTPObjective {max(abs(a - b) for a, b in zip(ref_losses, nl)):.2e}; "
          f"engine with the research loss formula {max(abs(a - b) for a, b in zip(ref_losses, el)):.2e}")
    first, last = run.idps[0].train_edp, run.idps[-1].train_edp
    print(f"[learns] total {nl[0]:.3f} -> {nl[-1]:.3f}; per-term record first {dict((k, round(v, 3)) for k, v in first.metrics.items())} "
          f"last {dict((k, round(v, 3)) for k, v in last.metrics.items())}")
    v = run.idps[-1].val_edp
    print(f"[learns] val (CausalLMTask.eval_step reads .logits of the richer output): nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}")
    acc, agree = mtp1_stats(model.net, val_ids)
    print(f"[mtp] depth-1 head on val: accuracy for token i+2 {acc:.3f}; agreement with main model's next prediction (speculative acceptance proxy) {agree:.3f}")
    print(f"[time] per-step CPU (min over {EPOCHS} epochs): raw {raw_step*1e3:.2f} ms | NNx {min(clock.per_epoch)*1e3:.2f} ms (x{min(clock.per_epoch)/raw_step:.2f}); "
          f"NNx whole train() {nnx_total/len(nl)*1e3:.2f} ms/step")
    _, arun = quiet(nnx_fit, spec, epochs=1, accumulate=2, salt="acc2")
    print(f"[accumulate] MTPObjective + accumulate_grad(2): {arun.idps[-1].update_count} committed updates for 8 microbatches; terms normalized per window by token count")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x).logits, model.net(x).logits, atol=1e-6),
          "| MTP heads restored:", torch.equal(re.net.mtp[0].proj.weight, model.net.mtp[0].proj.weight))
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} NNx {rule_acc(g_nnx, 4):.3f}")
    nclock = StepClock()
    nat, nrun = quiet(nnx_fit, ModelSpec("arch.mtp_transformer", 1, CFG, seed=0), callbacks=[nclock])
    nl2 = train_losses(nrun); nv = nrun.idps[-1].val_edp
    g_c = [nnx_generate_cached(nat.net, p.tolist(), 12) for p in prompts]
    g_u = [nnx_generate(nat.net, p.tolist(), 12) for p in prompts]
    print(f"[native] TransformerNN trunk + MTP modules: total {nl2[0]:.3f} -> {nl2[-1]:.3f}; val nll {nv.loss:.4f} tok_acc {nv.metrics['token_accuracy']:.3f}; "
          f"step {min(nclock.per_epoch)*1e3:.2f} ms; KV-cached == uncached: {g_c == g_u}; rule acc {rule_acc(g_c, 4):.3f}")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today, research module (CORE+MODEL+NNX) "
          f"{loc('CORE') + loc('MODEL') + loc('NNX')} | NNx today, native trunk (CORE+NATIVE+NNX) {loc('CORE') + loc('NATIVE') + loc('NNX')} | PROPOSED {proposed_loc()}")
