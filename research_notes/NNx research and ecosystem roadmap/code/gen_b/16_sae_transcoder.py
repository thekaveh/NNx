"""Method 16 -- TopK sparse autoencoder with AuxK, and a transcoder, trained in NNx @ 5235014f on activations captured
from an NNx-trained tiny language model.

Replaces research core research/genrep/cores/sae.py (TopKSAE, topk_sae_loss, normalize_decoder, raw loop on synthetic
superposition data) with: (1) an NNx TransformerNN LM trained with CausalLMTask on a synthetic Markov language,
(2) activation capture from named modules (raw forward hooks: not in NNx yet), (3) SAE on the residual stream after
blocks.0 and a transcoder for blocks.1's MLP (norm2 output -> ffn output), trained through NNx objectives,
(4) evaluation: FVU, L0, dead latents and LM cross-entropy with the SAE / transcoder spliced back into the model.
"""
import contextlib, io, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams, NNEvaluationDataPoint, Nets, Losses,
                 Objective, ObjectiveResult, LossTerm, set_seed)
from nnx.lm_tasks import CausalLMTask

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

# ============================ 1) an NNx-trained tiny LM on a synthetic Markov language ============================
V, T = 32, 32
g = torch.Generator().manual_seed(0)
succ = torch.stack([torch.randperm(V, generator=g)[:3] for _ in range(V)]); probs = torch.tensor([0.6, 0.3, 0.1])
def sequences(n, seed):
    gg = torch.Generator().manual_seed(seed); s = torch.empty(n, T, dtype=torch.long); s[:, 0] = torch.randint(0, V, (n,), generator=gg)
    for t in range(1, T): s[:, t] = succ[s[:, t - 1], torch.multinomial(probs, n, replacement=True, generator=gg)]
    return s
seq_tr, seq_va = sequences(2000, 1), sequences(200, 2)
set_seed(0)
lm = NNModel(net_params=NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=48, n_heads=4, max_seq_len=T,
                                            hidden_dims=None, dropout_prob=0.0),
             params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")
run = quiet(lm.train, params=NNTrainParams(n_epochs=4, seed=0, overwrite_existing=True, train_loader=DataLoader(TensorDataset(seq_tr), batch_size=32, shuffle=True),
                                           val_loader=DataLoader(TensorDataset(seq_va), batch_size=100), optim=NNOptimParams.builder().adamw(max_lr=3e-3).build()),
            objective=task.objective(), eval_step_fn=task.eval_step())
ent = float(-(probs * probs.log()).sum())
print(f"[LM/NNx] val NLL={run.idps[-1].val_edp.loss:.3f} (Markov entropy floor {ent:.3f}) ppl={run.idps[-1].val_edp.metrics['perplexity']:.2f}")

# ============================ 2) activation capture from named modules ============================
@torch.no_grad()
def capture(model, names, seqs, batch_size=200):
    """# not in NNx yet (P-CALIB-CAPTURE): forward hooks on named submodules of model.net, outputs flattened to
    (tokens, d). viz.activation_map hooks one layer but only to draw a Plotly figure (viz/activation.py:118-135)."""
    net, store = model.net, {n: [] for n in names}
    def flat(out):                                                  # TransformerNN blocks return (hidden, kv)
        t = out[0] if isinstance(out, tuple) else out
        return t.reshape(-1, t.shape[-1]).clone()
    mods = dict(net.named_modules()); hooks = []
    for n in names:
        hooks.append(mods[n].register_forward_hook(lambda _m, _i, out, n=n: store[n].append(flat(out))))
    was = net.training; net.eval()
    try:
        for i in range(0, len(seqs), batch_size): net(seqs[i:i + batch_size])
    finally:
        for h in hooks: h.remove()
        net.train(was)
    return {n: torch.cat(v) for n, v in store.items()}

SITES = ["blocks.0", "blocks.1.norm2", "blocks.1.ffn"]
t0 = time.process_time(); acts = capture(lm, SITES, seq_tr); t_cap = time.process_time() - t0
acts_va = capture(lm, SITES, seq_va)
print(f"[capture] {', '.join(f'{k}: {tuple(v.shape)}' for k, v in acts.items())} in {t_cap:.2f}s CPU")

# ============================ 3) TopK SAE / transcoder (core code) trained through NNx ============================
class TopKSAE(nn.Module):
    """# not in NNx yet (P-SAE): no SAE/transcoder module. Verbatim logic of the core."""
    def __init__(self, d_in, d_sae, k, d_out=None):
        super().__init__()
        self.k, self.transcoder = k, d_out is not None
        self.W_enc = nn.Parameter(torch.randn(d_in, d_sae) / d_in ** 0.5)
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        W_dec = torch.randn(d_sae, d_out) / d_sae ** 0.5 if self.transcoder else self.W_enc.detach().t().clone()
        self.W_dec = nn.Parameter(W_dec)
        self.b_dec = nn.Parameter(torch.zeros(d_out if self.transcoder else d_in))
        self.register_buffer("steps_since_fired", torch.zeros(d_sae))
    def encode(self, x):
        pre = (x if self.transcoder else x - self.b_dec) @ self.W_enc + self.b_enc
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, vals.relu()), pre
    def forward(self, x):
        acts, pre = self.encode(x)
        return acts @ self.W_dec + self.b_dec, acts, pre

def topk_sae_terms(sae, x_in, x_target, dead_after):
    """The core's topk_sae_loss, returned as (summed squared error, summed AuxK error) for LossTerms."""
    recon, acts, pre = sae(x_in)
    sse = (recon - x_target).pow(2).sum()
    with torch.no_grad():
        sae.steps_since_fired.add_(1).masked_fill_((acts > 0).any(0), 0)
    dead = sae.steps_since_fired >= dead_after
    aux = recon.new_zeros(())
    if dead.any():
        k_aux = min(x_target.shape[-1] // 2, int(dead.sum())); scale = min(int(dead.sum()) / (x_target.shape[-1] // 2), 1.0)
        v, i = torch.where(dead[None], pre, -torch.inf).topk(k_aux, dim=-1)
        aux = scale * ((torch.zeros_like(pre).scatter(-1, i, v) @ sae.W_dec) - (x_target - recon).detach()).pow(2).sum()
    return sse, aux

class TopKSAEObjective(Objective):
    """# not in NNx yet (P-SAE): MSE + AuxK terms; dead-latent counters live in a module buffer (checkpointed with the
    weights); decoder rows are renormalised once per committed update in after_update (objectives.py:234-240)."""
    def __init__(self, sae, aux_coef=1 / 32, dead_after=200):
        super().__init__(); self.sae, self.aux_coef, self.dead_after = sae, aux_coef, dead_after
    def __call__(self, ctx):
        batch = ctx.batch; x_in, x_t = (batch[0], batch[1]) if len(batch) == 2 else (batch[0], batch[0])
        sse, aux = topk_sae_terms(ctx.model.net, x_in, x_t, self.dead_after)
        n = x_in.shape[0]
        return ObjectiveResult(terms=[LossTerm("mse", sse, denominator=n), LossTerm("auxk", aux, denominator=n, weight=self.aux_coef)])
    @torch.no_grad()
    def after_update(self, events):
        self.sae.W_dec.div_(self.sae.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

def fvu(pred, x): return float((pred - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())

def fvu_eval(site_in, site_out):
    def step(ctx):
        sae = ctx.model.net; recon = sae(acts_va[site_in])[0]; v = fvu(recon, acts_va[site_out])
        return NNEvaluationDataPoint(loss=v, metrics={"fvu": v, "dead": float((sae.steps_since_fired >= 200).sum())})
    return step

def train_dictionary(d_out, site_in, site_out, epochs=8):
    torch.manual_seed(0)
    sae = TopKSAE(48, 384, k=8, d_out=d_out)
    model = NNModel(module=sae, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    data = TensorDataset(acts[site_in]) if d_out is None else TensorDataset(acts[site_in], acts[site_out])
    r = quiet(model.train, params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, train_loader=DataLoader(data, batch_size=512, shuffle=True),
                                                val_loader=[None], optim=NNOptimParams.builder().adam(max_lr=1e-3).build()),
              objective=TopKSAEObjective(sae), eval_step_fn=fvu_eval(site_in, site_out))
    return model, r

sae_m, r_sae = train_dictionary(None, "blocks.0", "blocks.0")
tc_m, r_tc = train_dictionary(48, "blocks.1.norm2", "blocks.1.ffn")

# ============================ 4) evaluation: FVU, L0, dead latents, spliced LM loss ============================
@torch.no_grad()
def lm_ce(replace=None):
    """CE of the NNx LM on validation sequences, optionally replacing a module's output via a forward hook
    (# not in NNx yet: no splice/intervention utility)."""
    hooks = []
    if replace is not None:
        name, fn = replace; mod = dict(lm.net.named_modules())[name]
        hooks.append(mod.register_forward_hook(lambda _m, inp, out: fn(inp, out)))
    try:
        lm.net.eval(); logits = lm.net(seq_va)
        return float(F.cross_entropy(logits[:, :-1].reshape(-1, V), seq_va[:, 1:].reshape(-1)))
    finally:
        for h in hooks: h.remove()
sae, tc = sae_m.net, tc_m.net
splice_sae = lambda inp, out: (sae(out[0].reshape(-1, 48))[0].reshape(out[0].shape), out[1])
mean_abl = lambda inp, out: (acts["blocks.0"].mean(0).expand_as(out[0]).clone(), out[1])
splice_tc = lambda inp, out: tc(inp[0].reshape(-1, 48))[0].reshape(out.shape)
zero_mlp = lambda inp, out: torch.zeros_like(out)
clean = lm_ce()
for name, model_, r, site_in, site_out, splice, ablate in (("SAE  @blocks.0", sae_m, r_sae, "blocks.0", "blocks.0", ("blocks.0", splice_sae), ("blocks.0", mean_abl)),
                                                          ("TC   @blocks.1.mlp", tc_m, r_tc, "blocks.1.norm2", "blocks.1.ffn", ("blocks.1.ffn", splice_tc), ("blocks.1.ffn", zero_mlp))):
    net = model_.net
    with torch.no_grad():
        recon, a, _ = net(acts_va[site_in])
    ce_s, ce_a = lm_ce(splice), lm_ce(ablate)
    fv = [i.val_edp.metrics["fvu"] for i in r.idps if i.val_edp is not None]
    print(f"[{name}/NNx] val FVU epoch1={fv[0]:.3f} last={fv[-1]:.3f}; L0={float((a > 0).sum(1).float().mean()):.2f}; "
          f"dead latents={int((net.steps_since_fired >= 200).sum())}/384; LM CE clean={clean:.3f} spliced={ce_s:.3f} ablated={ce_a:.3f} "
          f"-> CE recovered={(ce_a - ce_s) / (ce_a - clean):.3f}")

# Do SAE latents mean something? Purity = share of a latent's activation mass on its most frequent current token.
with torch.no_grad():
    a = sae(acts_va["blocks.0"])[1]; tok = seq_va.reshape(-1)
    mass = torch.zeros(384, V).index_add_(1, tok, a.t()); alive = mass.sum(1) > 0
    purity = (mass.max(1).values / mass.sum(1).clamp_min(1e-12))[alive]
print(f"[SAE interpretability] {int(alive.sum())} alive latents; mean token purity={float(purity.mean()):.3f}; "
      f"latents with purity > 0.9: {int((purity > 0.9).sum())}; distinct top tokens covered={len(set(mass[alive].argmax(1).tolist()))}/{V}")

# ============================ raw reference loop (core topk_sae_loss + normalize_decoder, same data / steps) ============================
torch.manual_seed(0); ref = TopKSAE(48, 384, k=8); o = torch.optim.Adam(ref.parameters(), 1e-3)
torch.manual_seed(0)
for ep in range(8):
    for (x,) in DataLoader(TensorDataset(acts["blocks.0"]), batch_size=512, shuffle=True):
        sse, aux = topk_sae_terms(ref, x, x, 200); loss = sse / x.shape[0] + aux / x.shape[0] / 32
        o.zero_grad(); loss.backward(); o.step()
        with torch.no_grad(): ref.W_dec.div_(ref.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))
with torch.no_grad():
    print(f"[SAE/raw ref] val FVU={fvu(ref(acts_va['blocks.0'])[0], acts_va['blocks.0']):.3f}; dead={int((ref.steps_since_fired >= 200).sum())}")

# ============================ efficiency (min of 5; marginal per step within one epoch) ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best
def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m
batches = [(x,) for (x,) in DataLoader(TensorDataset(acts["blocks.0"]), batch_size=512)][:60]
def nnx_make(k):
    def go():
        s = TopKSAE(48, 384, k=8); m = NNModel(module=s, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k],
                                            optim=NNOptimParams.builder().adam(max_lr=1e-3).build()), objective=TopKSAEObjective(s))
    return go
def raw_make(k):
    def go():
        s = TopKSAE(48, 384, k=8); o = torch.optim.Adam(s.parameters(), 1e-3)
        for (x,) in batches[:k]:
            sse, aux = topk_sae_terms(s, x, x, 200); loss = sse / x.shape[0] + aux / x.shape[0] / 32
            o.zero_grad(); loss.backward(); o.step()
            with torch.no_grad(): s.W_dec.div_(s.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))
    return go
(m, fx), (rm, rf) = per_step(nnx_make, 10, 60), per_step(raw_make, 10, 60)
print(f"[bench SAE 48->384 k8 b512] NNx objective: {1e3 * m:.2f} ms/step marginal, {1e3 * fx:.0f} ms fixed per train() | raw loop: {1e3 * rm:.2f} ms/step "
      f"| ratio {m / rm:.2f}x | amortized over 60 steps: NNx {1e3 * (m + fx / 60):.2f} vs raw {1e3 * (rm + rf / 60):.2f} ms/step")
t_c = cpu_min(lambda: capture(lm, SITES, seq_tr), 5)
print(f"[bench capture] 3 hooked sites over {seq_tr.numel()} tokens: {t_c:.3f}s CPU ({1e6 * t_c / seq_tr.numel():.1f} us/token)")
