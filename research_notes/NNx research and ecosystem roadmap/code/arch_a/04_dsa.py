"""04 DeepSeek Sparse Attention (lightning indexer + top-k; DeepSeek-V3.2) -- research code vs NNx today vs PROPOSED.

Recipe (V3.2 report, scaled down): phase 0 dense LM training; phase 1 indexer warm-up (main weights frozen,
KL(main attention || indexer)); phase 2 sparse training (top-k attention, LM CE + indexer KL, indexer input detached).
Deviation (stated): the KL target is the dense head-summed attention in both phases (V3.2 restricts it to the
selected set in phase 2).  Run: PYTHONPATH=<nnx-develop>/src python 04_dsa.py
"""
import contextlib, io, math, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
V, T, B, N, D, H, L, LR, TOPK = 16, 24, 32, 256, 32, 4, 2, 1e-2, 6
PHASES = (("dense", 3), ("warmup", 2), ("sparse", 3))   # (phase, epochs)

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

# === [CORE] research core, verbatim from cores.py CORE 4 (+ CORE 3 rope) ===
class LightningIndexer(nn.Module):
    def __init__(self, d_model, n_heads=4, d_idx=32):
        super().__init__()
        self.h, self.d = n_heads, d_idx
        self.wq, self.wk = nn.Linear(d_model, n_heads * d_idx, bias=False), nn.Linear(d_model, d_idx, bias=False)
        self.ww = nn.Linear(d_model, n_heads, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q, k = self.wq(x).view(B, T, self.h, self.d), self.wk(x)
        s = F.relu(torch.einsum("bthd,bsd->bths", q, k) * self.d ** -0.5)
        scores = torch.einsum("bths,bth->bts", s, self.ww(x))
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        return scores.masked_fill(~causal, float("-inf"))

def dsa_attention(q, k, v, index_scores, topk):
    T = q.shape[-2]
    sel = index_scores.topk(min(topk, T), dim=-1).indices
    keep = torch.zeros_like(index_scores, dtype=torch.bool).scatter_(-1, sel, True)
    keep &= torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None])

def indexer_kl_loss(attn_probs, index_scores):
    p = attn_probs.detach().sum(1)
    p = p / p.sum(-1, keepdim=True)
    log_q = F.log_softmax(index_scores, -1).masked_fill(index_scores.isinf(), 0.0)
    return (torch.xlogy(p, p) - p * log_q).sum(-1).mean()

def rope(x, base=10000.0):
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

# === [MODEL] research LM: attention with an indexer, dense or top-k sparse; returns logits + summed indexer KL ===
class DSAAttention(nn.Module):
    def __init__(self, d, h, topk, idx_heads=2, d_idx=16):
        super().__init__()
        self.h, self.dh, self.topk, self.sparse = h, d // h, topk, False
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.indexer = LightningIndexer(d, n_heads=idx_heads, d_idx=d_idx)
    def forward(self, x):
        Bn, Tn, _ = x.shape
        q, k, v = self.qkv(x).view(Bn, Tn, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        scores = self.indexer(x.detach())                       # indexer learns only from its KL term
        with torch.no_grad():                                   # main attention probabilities = KL target
            causal = torch.ones(Tn, Tn, dtype=torch.bool).tril()
            probs = (q @ k.transpose(-1, -2) * self.dh ** -0.5).masked_fill(~causal, float("-inf")).softmax(-1)
        self.kl = indexer_kl_loss(probs, scores)
        o = dsa_attention(q, k, v, scores, self.topk) if self.sparse else F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(Bn, Tn, -1))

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

class LMOut:  # `.logits` is the attribute NNx's CausalLMTask reads (lm_tasks.py:434)
    def __init__(self, logits, kl):
        self.logits, self.kl = logits, kl

class DSALM(nn.Module):
    def __init__(self, vocab, d, n_layers, heads, topk):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, DSAAttention(d, heads, topk)) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def set_sparse(self, flag):
        for b in self.blocks: b.mixer.sparse = flag
    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return LMOut(self.head(self.norm(x)), sum(b.mixer.kl for b in self.blocks))

def make_research_lm(cfg):
    return DSALM(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["topk"])
CFG = {"vocab": V, "d": D, "layers": L, "heads": H, "topk": TOPK}

def phase_loss(phase):  # the research loss of each phase
    def loss(net, ids):
        out = net(ids[:, :-1])
        ce = F.cross_entropy(out.logits.flatten(0, 1), ids[:, 1:].flatten())
        return {"dense": ce, "warmup": out.kl, "sparse": ce + out.kl}[phase]
    return loss
def set_phase(net, phase):  # freeze everything but the indexers during warm-up; sparse attention in phase 2
    for n, p in net.named_parameters(): p.requires_grad = phase != "warmup" or ".indexer." in n
    net.set_sparse(phase == "sparse")

# === [RLOOP] research training (three phases) + greedy generation loop (raw PyTorch) ===
def raw_train(net, epochs, loss_fn, lr=LR, after_step=None):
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

def raw_recipe(net):
    losses, steps = [], []
    for phase, epochs in PHASES:
        set_phase(net, phase)
        l, s = raw_train(net, epochs, phase_loss(phase)); losses += l; steps.append(s)
    return losses, steps

@torch.no_grad()
def raw_generate(net, prompt, n):
    net.eval(); ids = prompt.clone()
    for _ in range(n):
        ids = torch.cat([ids, logits_of(net(ids))[:, -1].argmax(-1, keepdim=True)], 1)
    net.train(); return ids

# === [NNX] NNx today: one NNModel, three train() calls with lineage; objectives built from CausalLMTask parts ===
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory,
                 NNCheckpoint, Checkpoints, Callback, apply_chain, sample_next_token)
from nnx.finetune import freeze, unfreeze
from nnx.generation import TemperatureScaling
from nnx.lm_tasks import CausalLMTask
from nnx.objectives import LossTerm, Objective, ObjectiveResult

register_model_factory("arch.dsa_lm", 1, make_research_lm, replace=True)  # not in NNx yet: DSA attention + indexer (P-TFM-OPTS)
task = CausalLMTask(vocab_size=V)

class DSAObjective(Objective):  # LM CE (phases dense/sparse) and/or the indexer KL (phases warmup/sparse) as LossTerms
    def __init__(self, phase):
        super().__init__(); self.phase = phase
    def __call__(self, ctx):
        inputs, targets, mask = task.split(ctx.batch)
        out = ctx.model.net(inputs)
        terms, rows = [], targets.numel()
        if self.phase != "warmup":
            ce, _, _, n = task.token_sums(out.logits, targets, task.valid(targets, mask))
            terms.append(LossTerm("token_ce", ce, n))
        if self.phase != "dense":
            terms.append(LossTerm("indexer_kl", out.kl * rows, rows))
        return ObjectiveResult(terms)

def nnx_phase(model, phase, epochs, parent=None, objective=None, callbacks=(), salt=None):
    freeze(model.net, "*"); unfreeze(model.net, *(["*.indexer.*"] if phase == "warmup" else ["*"]))   # nnx.finetune
    model.net.set_sparse(phase == "sparse")
    return model.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader(train_ids, B), val_loader=loader(val_ids, 64),
                                            optim=NNOptimParams.builder().adamw(max_lr=LR, weight_decay=0.0).build(),
                                            save_phase_checkpoints=False, overwrite_existing=True, parent_run_id=parent),
                       objective=objective or DSAObjective(phase), eval_step_fn=task.eval_step(), callbacks=list(callbacks),
                       salt=f"dsa-{phase}" + (salt or ""))  # not in NNx yet: a multi-phase recipe is N train() calls (no phase plan object)

def nnx_recipe(spec, callbacks_for=lambda phase: (), objective_for=lambda phase: None, salt=None):
    model, runs, parent = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)), [], None
    for phase, epochs in PHASES:
        run = nnx_phase(model, phase, epochs, parent, objective_for(phase), callbacks_for(phase), salt); runs.append(run); parent = run.id
    return model, runs

@torch.no_grad()
def nnx_generate(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    # not in NNx yet: generate() for registered nets (P-GEN); no K/V + indexer-key cache (P-STATE-CACHE): full recompute
    net.eval(); out = list(prompt_ids)
    for _ in range(n):
        logits = logits_of(net(torch.tensor([out])))[:, -1]
        out.append(sample_next_token(apply_chain(logits, token_history=out, processors=list(processors))))
    net.train(); return out

# === [PROPOSED] (not executed; counted separately) ===
PROPOSED = r'''
# PROPOSED (P-TFM-OPTS attention="dsa" + a phase plan + P-STATE-CACHE indexer-key entries)
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .attention(kind="dsa", dsa=NNSparseAttentionParams(topk=6, indexer_heads=2, indexer_dim=16)).build())   # PROPOSED
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
plan = [dsa_phase("dense", epochs=3), dsa_phase("indexer_warmup", epochs=2), dsa_phase("sparse", epochs=3)]  # PROPOSED nnx.lm_tasks.dsa_phase
for phase in plan:   # each phase = (trainable patterns, attention mode, objective): one run, parent_run_id chained
    lm.train(params=phase.train_params(train_loader=tr, val_loader=va, optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
             objective=phase.objective(CausalLMTask(vocab_size=V)), eval_step_fn=CausalLMTask(vocab_size=V).eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0)   # PROPOSED: cache = K/V + indexer keys per layer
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

def exact_objective(loss_fn):  # measurement device: the research loss formula as one summed term
    def objective(ctx):
        return ObjectiveResult([LossTerm("loss", loss_fn(ctx.model.net, ctx.batch[0]), reduction="sum")])
    return objective

def train_losses(run): return [i.train_edp.loss for i in run.idps if i.train_edp is not None]

if __name__ == "__main__":
    print(f"torch {torch.__version__}; V={V} T={T} B={B} N={N} d={D} heads={H} layers={L} top-k={TOPK}; phases {PHASES}")
    torch.manual_seed(0); ref = make_research_lm(CFG)
    spec = ModelSpec("arch.dsa_lm", 1, CFG, seed=0)
    same = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)).net.state_dict().values()))
    ref_losses, raw_steps = raw_recipe(ref)
    clocks = {}
    t0 = time.process_time()
    model, runs = quiet(nnx_recipe, spec, callbacks_for=lambda ph: [clocks.setdefault(ph, StepClock())])
    nnx_total = time.process_time() - t0
    exact, eruns = quiet(nnx_recipe, spec, objective_for=lambda ph: exact_objective(phase_loss(ph)), salt="-exact")
    nl = sum((train_losses(r) for r in runs), []); el = sum((train_losses(r) for r in eruns), [])
    print(f"[parity] identical init {same}; {len(nl)} steps over 3 runs; max |loss_raw - loss_nnx|: DSAObjective {max(abs(a - b) for a, b in zip(ref_losses, nl)):.2e}; "
          f"engine with the research loss formula {max(abs(a - b) for a, b in zip(ref_losses, el)):.2e}")
    s = [0, PHASES[0][1] * 8, (PHASES[0][1] + PHASES[1][1]) * 8, len(nl)]
    for (phase, _), a, b, r in zip(PHASES, s, s[1:], runs):
        v = r.idps[-1].val_edp
        parent = next((l.split(":")[1].strip()[:8] for l in open(f"runs/{r.id}/run.yaml") if "parent_run_id" in l), "-")  # lineage in run.yaml
        print(f"[learns] {phase:6s}: run {r.id[:8]} parent {parent}; train loss {nl[a]:.3f} -> {nl[b - 1]:.3f}; "
              f"val nll {v.loss:.4f} tok_acc {v.metrics['token_accuracy']:.3f}; trainable params {sum(p.numel() for p in model.net.parameters()) if phase != 'warmup' else 'indexer only'}")
    print("[freeze] nnx.finetune.freeze/unfreeze left frozen after warm-up phase:", len([n for n, p in model.net.named_parameters() if not p.requires_grad]), "params (sparse phase unfreezes all)")
    for (phase, _), rs in zip(PHASES, raw_steps):
        print(f"[time] {phase:6s} per-step CPU (min over epochs): raw {rs*1e3:.2f} ms | NNx {min(clocks[phase].per_epoch)*1e3:.2f} ms (x{min(clocks[phase].per_epoch)/rs:.2f})")
    print(f"[time] NNx whole recipe (3 train() calls incl. setup/val/checkpoints) {nnx_total/len(nl)*1e3:.2f} ms/step")
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=runs[-1].id, type=Checkpoints.LAST)); re.net.set_sparse(True)
    x = val_ids[:4, :-1]
    print("[reload] from_checkpoint(LAST of sparse run) rebuilt", type(re.net).__name__, "| same logits:", torch.allclose(re.net(x).logits, model.net(x).logits, atol=1e-6),
          "| note: the sparse flag is plain module state, not in the checkpoint config")
    prompts = val_ids[:8, :4]
    g_raw = raw_generate(ref, prompts, 12).tolist()
    g_ex = [nnx_generate(exact.net, p.tolist(), 12) for p in prompts]
    g_nnx = [nnx_generate(model.net, p.tolist(), 12) for p in prompts]
    print(f"[generate] sparse top-{TOPK} decode; research greedy == NNx greedy (engine-exact model): {g_raw == g_ex}; rule acc research {rule_acc(g_raw, 4):.3f} "
          f"NNx {rule_acc(g_nnx, 4):.3f}; sample {g_nnx[0]}")
    print(f"[loc] research (CORE+MODEL+RLOOP) {loc('CORE') + loc('MODEL') + loc('RLOOP')} | NNx today (CORE+MODEL+NNX) {loc('CORE') + loc('MODEL') + loc('NNX')} | PROPOSED {proposed_loc()}")
