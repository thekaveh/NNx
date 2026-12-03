"""Method 12 -- patch + instance-norm + quantile-loss forecaster (Chronos-Bolt / Chronos-2 core), end to end in NNx @ 5235014f,
plus how a pretrained time-series foundation model would sit next to it as a baseline.

Replaces research core research/genrep/cores/tsfm.py (Patch, InstanceNorm, quantile_loss, TinyQuantileForecaster, raw loop).
Toy task: synthetic seasonal series (random level, amplitude, phase; period ~25), context 64 -> horizon 16, quantiles 0.1/0.5/0.9.
Chronos-2 itself is NOT run: huggingface.co is unreachable from this sandbox and the chronos package is not installed;
a seasonal-naive forecaster stands in for the zero-shot baseline behind the same callable contract.
"""
import contextlib, io, math, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNEvaluationDataPoint, Losses,
                 Objective, ObjectiveResult, LossTerm, set_seed)
from nnx.comparison import Bootstrap, Metric, Observation, compare

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

CTX, H, QS = 64, 16, (0.1, 0.5, 0.9)
def series(n, g):                                                   # the core's generator, with an explicit generator
    t = torch.arange(CTX + H).float(); ph = torch.rand(n, 1, generator=g) * 6.28; amp = 1 + 5 * torch.rand(n, 1, generator=g)
    y = 10 * torch.rand(n, 1, generator=g) + amp * torch.sin(t / 4 + ph) + 0.3 * torch.randn(n, CTX + H, generator=g)
    return y[:, :CTX], y[:, CTX:]

class FreshBatches:
    """An NNx train_loader is any iterable of batches (nn_train_params.py:261): fresh synthetic batches every step,
    as the reference does, reproducible per (seed, epoch)."""
    def __init__(self, n_batches, batch_size, seed): self.n, self.bs, self.seed, self.epoch = n_batches, batch_size, seed, 0
    def __len__(self): return self.n
    def set_epoch(self, epoch): self.epoch = epoch   # NNx announces each epoch (nn_model.py:2677-2685): a resumed run redraws the same stream
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch); self.epoch += 1
        for _ in range(self.n): yield series(self.bs, g)

# ============================ model (core code; not in NNx yet) ============================
class Patch(nn.Module):
    def __init__(self, size, stride): super().__init__(); self.size, self.stride = size, stride
    def forward(self, x):
        if x.shape[-1] % self.size:
            pad = torch.full((*x.shape[:-1], self.size - x.shape[-1] % self.size), torch.nan, dtype=x.dtype)
            x = torch.cat([pad, x], -1)
        return x.unfold(-1, self.size, self.stride)

class InstanceNorm(nn.Module):
    def __init__(self, eps=1e-5, use_arcsinh=False): super().__init__(); self.eps, self.asinh = eps, use_arcsinh
    def forward(self, x, loc_scale=None):
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(x, -1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num((x - loc).square().nanmean(-1, keepdim=True).sqrt(), nan=1.0)
            scale = torch.where(scale == 0, self.eps, scale)
        else:
            loc, scale = loc_scale
        y = (x - loc) / scale
        return (torch.arcsinh(y) if self.asinh else y), (loc, scale)
    def inverse(self, y, loc_scale):
        loc, scale = loc_scale
        return (torch.sinh(y) if self.asinh else y) * scale + loc

def quantile_loss_per_series(q_pred, target, quantiles):          # core loss, kept per series: (B,)
    target = target[:, None]; mask = (~torch.isnan(target)).float(); target = torch.nan_to_num(target)
    loss = 2 * torch.abs((target - q_pred) * ((target <= q_pred).float() - quantiles.view(1, -1, 1))) * mask
    return loss.mean(-1).sum(-1)

class Forecaster(nn.Module):
    """# not in NNx yet: no patching / instance-norm forecaster and no (B, Q, H) quantile head in Nets.
    forward() returns de-normalized quantiles (what predict() serves); normalized() is what the loss reads."""
    def __init__(self, context=CTX, horizon=H, patch=8, d=64, quantiles=QS):
        super().__init__()
        self.register_buffer("q", torch.tensor(quantiles)); self.h = horizon
        self.patch, self.norm = Patch(patch, patch), InstanceNorm()
        self.embed = nn.Linear(2 * patch, d)
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(d * (context // patch), 256), nn.GELU(), nn.Linear(256, len(quantiles) * horizon))
    def normalized(self, context):
        z, ls = self.norm(context); p = self.patch(z); m = (~torch.isnan(p)).float()
        return self.body(self.embed(torch.cat([torch.nan_to_num(p), m], -1))).view(-1, len(self.q), self.h), ls
    def forward(self, context):
        q, (loc, scale) = self.normalized(context)
        return self.norm.inverse(q, (loc[:, None], scale[:, None]))

# ============================ NNx today ============================
class QuantileObjective(Objective):
    """# not in NNx yet (P-QUANTILE): Losses has no pinball loss (losses.py:8-12) and TaskSpec.regression requires
    target shape == output shape (tasks.py:829-834), so (B,Q,H) quantiles vs (B,H) targets need an objective."""
    def __call__(self, ctx):
        c, f = ctx.batch; net = ctx.model.net
        qn, ls = net.normalized(c)
        per_series = quantile_loss_per_series(ctx.full_precision(qn), net.norm(f, ls)[0], net.q)
        return ObjectiveResult(terms=[LossTerm("quantile", per_series.sum(), denominator=c.shape[0])])

def wql_cov(q, y, quantiles=QS):                                   # weighted quantile loss (Chronos eval) + 80% coverage
    qt = torch.tensor(quantiles).view(1, -1, 1)
    wql = (2 * torch.abs((y[:, None] - q) * ((y[:, None] <= q).float() - qt))).sum((0, 2)) / y.abs().sum()
    return float(wql.mean()), float(((y >= q[:, 0]) & (y <= q[:, -1])).float().mean()), float((q[:, len(quantiles) // 2] - y).abs().mean())

def forecast_eval(ctx):                                            # eval_step_fn: one record for the whole val loader
    qs, ys = zip(*[(ctx.model.net(c), f) for c, f in ctx.val_loader])
    wql, cov, mae = wql_cov(torch.cat(qs), torch.cat(ys))
    return NNEvaluationDataPoint(loss=wql, metrics={"wql": wql, "coverage80": cov, "median_mae": mae})

set_seed(0)
val = [series(512, torch.Generator().manual_seed(7))]
c_te, f_te = series(2048, torch.Generator().manual_seed(8))
fc = NNModel(module=Forecaster(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run = quiet(fc.train, params=NNTrainParams(n_epochs=8, seed=0, overwrite_existing=True, train_loader=FreshBatches(50, 128, seed=1), val_loader=val,
                                           optim=NNOptimParams.builder().adam(max_lr=1e-3).build()),
            objective=QuantileObjective(), eval_step_fn=forecast_eval)
v = [i.val_edp.metrics for i in run.idps if i.val_edp is not None]
with torch.no_grad():
    fc.net.eval(); q_te = fc.net(c_te)
wql, cov, mae = wql_cov(q_te, f_te)
print(f"[Forecaster/NNx] 400 steps; val WQL epoch1={v[0]['wql']:.4f} last={v[-1]['wql']:.4f}; "
      f"test WQL={wql:.4f} coverage[q10,q90]={cov:.3f} (nominal 0.80) median MAE={mae:.3f}; last train loss={run.idps[-1].train_edp.loss:.3f}")
pr = fc.predict(c_te[:3])
print(f"[Forecaster/NNx predict()] logits shape={np.asarray(pr.logits).shape}; 'classes'={np.asarray(pr.classes).shape} "
      f"(argmax over the quantile axis: meaningless for a quantile head)")

# ---- zero-shot baseline behind a callable contract; P-FM-ADAPTERS would make Chronos-2 / TimesFM satisfy it ----
def seasonal_naive(context, horizon, quantiles, period=25):
    """Stand-in for a pretrained TSFM: (B, ctx) -> (B, Q, H), from in-context seasonal residuals. # not in NNx yet (P-FM-ADAPTERS): no forecast-baseline adapter."""
    reps = np.concatenate([context[:, -period:]] * math.ceil(horizon / period), 1)[:, :horizon]
    resid = context[:, period:] - context[:, :-period]
    spread = np.quantile(resid, quantiles, axis=1).T[:, :, None]          # (B, Q, 1)
    return reps[:, None, :] + spread
qb = torch.as_tensor(seasonal_naive(c_te.numpy(), H, QS), dtype=torch.float32)
bw, bc, bm = wql_cov(qb, f_te)
print(f"[seasonal-naive baseline] test WQL={bw:.4f} coverage={bc:.3f} median MAE={bm:.3f}")

# NNx's comparison module can already pair the two systems over test shards (replicates), with a bootstrap interval.
M = Metric("wql", "minimize")
shards = np.array_split(np.arange(len(c_te)), 8)
obs = lambda name, q: [Observation(run_id=name, attempt_id=f"{name}/shard{i}", metric=M, value=wql_cov(q[s], f_te[s])[0], split="test",
                                   selection="last", data="synthetic-seasonal-v1", split_id="seed8", replicate=f"shard={i}")
                       for i, s in enumerate(shards)]
cmp = compare(obs("baseline:seasonal_naive", qb), obs(f"nnx:{run.id[:8]}", q_te), pairing="same test shard, same series",
              bootstrap=Bootstrap(seed=0, resamples=2000))
print(f"[nnx.comparison] WQL delta (NNx - baseline) mean={cmp.mean:.4f} over n={cmp.n} shards, 95% bootstrap interval="
      f"({cmp.interval[0]:.4f}, {cmp.interval[1]:.4f})")

# Split-conformal (CQR) fix of the 80% band, per horizon step, on a separate calibration set of series
# (# not in NNx yet: P-CONFORMAL's CQR; plain NumPy here).
c_ca, f_ca = series(2048, torch.Generator().manual_seed(9))
with torch.no_grad(): q_ca = fc.net(c_ca)
sc = torch.maximum(q_ca[:, 0] - f_ca, f_ca - q_ca[:, -1]).numpy()                      # (N, H) CQR scores
n = sc.shape[0]; qhat = np.quantile(sc, min(1.0, math.ceil((n + 1) * 0.8) / n), axis=0, method="higher")  # (H,)
lo, hi = q_te[:, 0] - torch.as_tensor(qhat), q_te[:, -1] + torch.as_tensor(qhat)
print(f"[CQR on NNx quantiles] test coverage {cov:.3f} -> {float(((f_te >= lo) & (f_te <= hi)).float().mean()):.3f} (target 0.80)")

# ============================ raw reference loop (core, same steps / batches) ============================
torch.manual_seed(0); ref = Forecaster(); o = torch.optim.Adam(ref.parameters(), 1e-3)
fb = FreshBatches(50, 128, seed=1)                                # same stream as the NNx run
for ep in range(8):
    for c, f in fb:
        qn, ls = ref.normalized(c); loss = quantile_loss_per_series(qn, ref.norm(f, ls)[0], ref.q).mean()
        o.zero_grad(); loss.backward(); o.step()
with torch.no_grad():
    w, c_, m_ = wql_cov(ref(c_te), f_te)
print(f"[Forecaster/raw ref] test WQL={w:.4f} coverage={c_:.3f} median MAE={m_:.3f}")

# ============================ efficiency (min of 5; marginal per step within one epoch) ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best

def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m

batches = [series(128, torch.Generator().manual_seed(100 + i)) for i in range(60)]
def nnx_make(k):
    def go():
        m = NNModel(module=Forecaster(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k],
                                            optim=NNOptimParams.builder().adam(max_lr=1e-3).build()), objective=QuantileObjective())
    return go
def raw_make(k):
    def go():
        net = Forecaster(); o = torch.optim.Adam(net.parameters(), 1e-3)
        for c, f in batches[:k]:
            qn, ls = net.normalized(c); loss = quantile_loss_per_series(qn, net.norm(f, ls)[0], net.q).mean()
            o.zero_grad(); loss.backward(); o.step()
    return go
(m, fx), (rm, rf) = per_step(nnx_make, 10, 60), per_step(raw_make, 10, 60)
print(f"[bench forecaster b128] NNx objective: {1e3 * m:.2f} ms/step marginal, {1e3 * fx:.0f} ms fixed per train() | raw loop: {1e3 * rm:.2f} ms/step "
      f"| ratio {m / rm:.2f}x | amortized over 60 steps: NNx {1e3 * (m + fx / 60):.2f} vs raw {1e3 * (rm + rf / 60):.2f} ms/step")
