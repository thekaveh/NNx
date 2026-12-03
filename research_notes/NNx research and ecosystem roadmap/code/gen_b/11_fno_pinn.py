"""Method 11 -- Fourier neural operator (FNO) and physics-informed (PINN) loss, end to end in NNx @ 5235014f.

Replaces research core research/genrep/cores/fno_pinn.py (SpectralConv2d/FNO2d + pinn_loss + raw loops).
Toy tasks:
  (a) FNO: 2-D periodic Poisson  -lap(u) = f  on [0,1)^2. f is a random band-limited field; u is exact (FFT solve),
      so the operator f -> u is known at ANY resolution. Train at 32x32 with relative-L2 loss, test at 32x32 and 64x64.
  (b) PINN: u'' = f on [0,1], u(0)=u(1)=0, f = -pi^2 sin(pi x)  (exact u = sin(pi x)), residual via input autograd.
"""
import contextlib, io, math, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams, NNEvaluationDataPoint, Losses,
                 TaskSpec, Objective, ObjectiveResult, LossTerm, PrecisionPolicy, ComponentSpec, NNCheckpoint, Checkpoints, set_seed)

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

# ============================ data: exact Poisson pairs at any resolution ============================
KMAX = 4
def poisson_pairs(n, res, seed):
    g = torch.Generator().manual_seed(seed)
    k = torch.arange(-KMAX, KMAX + 1)
    kx, ky = torch.meshgrid(k, k, indexing="ij"); k2 = (kx ** 2 + ky ** 2).float()
    amp = torch.where(k2 > 0, (1 + k2) ** -1.0, torch.zeros_like(k2))              # smooth, mean-zero
    c = torch.complex(torch.randn(n, *k2.shape, generator=g), torch.randn(n, *k2.shape, generator=g)) * amp
    fhat = torch.zeros(n, res, res, dtype=torch.cfloat); uhat = torch.zeros_like(fhat)
    fhat[:, kx % res, ky % res] = c
    uhat[:, kx % res, ky % res] = torch.where(k2 > 0, c / (4 * math.pi ** 2 * k2.clamp_min(1)), 0)
    f = torch.fft.ifft2(fhat).real * res * res; u = torch.fft.ifft2(uhat).real * res * res   # real parts: symmetric pairs
    return f[:, None].float(), u[:, None].float()

# ============================ model (custom module: not in NNx yet) ============================
class SpectralConv2d(nn.Module):       # verbatim logic of the core (classic neuraloperator SpectralConv2d)
    def __init__(self, cin, cout, modes1, modes2):
        super().__init__()
        self.cout, self.m1, self.m2 = cout, modes1, modes2
        scale = 1 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.rand(cin, cout, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(cin, cout, modes1, modes2, dtype=torch.cfloat))
    def forward(self, x):
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out = torch.zeros(B, self.cout, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, : self.m1, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, : self.m1, : self.m2], self.w1)
        out[:, :, -self.m1:, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.m1:, : self.m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))

class FNO2d(nn.Module):
    """# not in NNx yet: no spectral/neural-operator net in Nets (nets.py:15-32), so a runtime module."""
    def __init__(self, cin=1, cout=1, width=16, modes=6, layers=3):
        super().__init__()
        self.lift = nn.Conv2d(cin + 2, width, 1)
        self.spec = nn.ModuleList(SpectralConv2d(width, width, modes, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, cout, 1))
    def forward(self, a):
        B, _, H, W = a.shape
        gy, gx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
        h = self.lift(torch.cat([a, gx.expand(B, 1, H, W), gy.expand(B, 1, H, W)], 1))
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            h = s(h) + w(h)
            h = F.gelu(h) if i < len(self.spec) - 1 else h
        return self.proj(h)

def rel_l2_per_sample(pred, target):
    return (pred - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)

# ============================ NNx today: FNO ============================
class RelL2Objective(Objective):
    """# not in NNx yet: no relative-L2 (LpLoss) loss in Losses (losses.py:8-12) -> an objective term."""
    def __call__(self, ctx):
        a, u = ctx.batch
        pred = ctx.full_precision(ctx.model.net(a))
        return ObjectiveResult(terms=[LossTerm("rel_l2", rel_l2_per_sample(pred, u).sum(), denominator=a.shape[0])])

def rel_l2_eval(ctx):                                           # eval_step_fn: whole val loader, no_grad, eval mode
    tot, n = 0.0, 0
    for a, u in ctx.val_loader:
        tot += float(rel_l2_per_sample(ctx.model.net(a), u).sum()); n += a.shape[0]
    return NNEvaluationDataPoint(loss=tot / n, metrics={"rel_l2": tot / n})

set_seed(0)
f_tr, u_tr = poisson_pairs(512, 32, 1); f_va, u_va = poisson_pairs(64, 32, 2)
f_te, u_te = poisson_pairs(128, 32, 3); f_te64, u_te64 = poisson_pairs(128, 64, 3)        # SAME fields, finer grid
fno = NNModel(module=FNO2d(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
EPOCHS = 10; STEPS = 512 // 16
sched = NNSchedulerParams.builder().cosine_annealing(T_max=EPOCHS, min_lr=1e-5, factor=0.5, patience=1, cooldown=0, threshold=1e-4).build()
run = quiet(fno.train, params=NNTrainParams(n_epochs=EPOCHS, seed=0, overwrite_existing=True, scheduler=sched,
                                            optim=NNOptimParams.builder().adam(max_lr=3e-3).build(),
                                            train_loader=DataLoader(TensorDataset(f_tr, u_tr), batch_size=16, shuffle=True),
                                            val_loader=DataLoader(TensorDataset(f_va, u_va), batch_size=64)),
            objective=RelL2Objective(), eval_step_fn=rel_l2_eval)
vals = [i.val_edp.metrics["rel_l2"] for i in run.idps if i.val_edp is not None]
with torch.no_grad():
    fno.net.eval()
    e32 = float(rel_l2_per_sample(fno.net(f_te), u_te).mean()); e64 = float(rel_l2_per_sample(fno.net(f_te64), u_te64).mean())
print(f"[FNO/NNx] val rel-L2 epoch1={vals[0]:.4f} last={vals[-1]:.4f}; test rel-L2 @32x32={e32:.4f} @64x64 (zero-shot)={e64:.4f}; "
      f"trivial u=0 baseline=1.0")

# The built-in default step also trains a grid regression (MSE + TaskSpec.regression, (B,1,H,W) outputs), no objective needed:
reg = NNModel(module=FNO2d(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression()))
r2 = quiet(reg.train, params=NNTrainParams(n_epochs=2, seed=0, overwrite_existing=True, optim=NNOptimParams.builder().adam(max_lr=3e-3).build(),
                                           train_loader=DataLoader(TensorDataset(f_tr, u_tr), batch_size=16),
                                           val_loader=DataLoader(TensorDataset(f_va, u_va), batch_size=64)))
print(f"[FNO/NNx default step + TaskSpec.regression] 2 epochs val mse={r2.idps[-1].val_edp.metrics['mse']:.2e} mae={r2.idps[-1].val_edp.metrics['mae']:.2e}")

# Precision: the engine autocasts the objective's forward; bf16 reaches torch.fft through the 1x1 convs.
try:
    bf = NNModel(module=FNO2d(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=PrecisionPolicy("bf16")))
    quiet(bf.train, params=NNTrainParams(n_epochs=1, overwrite_existing=True, train_loader=[(f_tr[:4], u_tr[:4])],
                                         optim=NNOptimParams.builder().adam(max_lr=1e-3).build()), objective=RelL2Objective())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = bf.net.lift(torch.randn(1, 3, 8, 8)); spec = torch.fft.rfft2(h)
    print(f"[FNO/NNx bf16] trained one step under bf16 autocast; 1x1-conv output {h.dtype} -> rfft2 output {spec.dtype} (autocast runs FFT in fp32)")
except Exception as e:
    print(f"[FNO/NNx bf16] refused/failed: {type(e).__name__}: {str(e).splitlines()[0][:160]}")

# ============================ NNx today: PINN ============================
F_RHS = lambda x: -(math.pi ** 2) * torch.sin(math.pi * x)

class PINNObjective(Objective):
    """Residual + boundary terms. Collocation points come from the objective's own generator (as DiffusionObjective
    draws its noise), so the loader is just a step counter. NNx discovers the objective as a checkpointable component
    (nn_model.py:5512-5514, components.py:130-143), so the three methods below save the collocation RNG with each
    checkpoint generation and restore it on resume.
    # not in NNx yet: a physics-loss helper (input-gradient residual terms); the residual is hand-written below."""
    def __init__(self, n_col=128, bc_weight=10.0, seed=0):
        super().__init__(); self.n_col, self.bc_weight = n_col, bc_weight
        self.gen = torch.Generator().manual_seed(seed)
    def component_spec(self): return ComponentSpec("gen_b.pinn_collocation_rng", version=1)
    def component_state(self): return {"rng": self.gen.get_state()}
    def load_component_state(self, state, *, version): self.gen.set_state(state["rng"])
    def __call__(self, ctx):
        net = ctx.model.net
        x = torch.rand(self.n_col, 1, generator=self.gen).requires_grad_(True)
        u = net(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
        res = (d2u - F_RHS(x)).pow(2)
        bc = net(torch.tensor([[0.0], [1.0]])).pow(2)
        return ObjectiveResult(terms=[LossTerm("residual", res.sum(), denominator=self.n_col),
                                      LossTerm("boundary", bc.sum(), denominator=2, weight=self.bc_weight)])

def pinn_eval(ctx):
    xs = torch.linspace(0, 1, 101)[:, None]
    err = float((ctx.model.net(xs) - torch.sin(math.pi * xs)).abs().max())
    with torch.enable_grad():                                     # eval runs under no_grad: re-enable for the residual
        x = xs.clone().requires_grad_(True); u = ctx.model.net(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]; d2u = torch.autograd.grad(du.sum(), x)[0]
    return NNEvaluationDataPoint(loss=err, metrics={"max_err": err, "residual_rms": float((d2u - F_RHS(xs)).pow(2).mean().sqrt())})

mlp = lambda: nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
torch.manual_seed(0)
pinn = NNModel(module=mlp(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run_p = quiet(pinn.train, params=NNTrainParams(n_epochs=15, seed=0, overwrite_existing=True, train_loader=range(100), val_loader=[None],
                                               optim=NNOptimParams.builder().adam(max_lr=1e-2).build()),
              objective=PINNObjective(), eval_step_fn=pinn_eval)
pe = [i.val_edp.metrics for i in run_p.idps if i.val_edp is not None]
print(f"[PINN/NNx] 1500 steps; max|u - sin(pi x)| epoch1={pe[0]['max_err']:.3f} last={pe[-1]['max_err']:.4f}; residual rms last={pe[-1]['residual_rms']:.3f}")
saved = (NNCheckpoint.load_training_state(run=run_p.id, type=Checkpoints.LAST) or {}).get("components") or {}
print(f"[PINN/NNx components] LAST checkpoint holds component state for: {sorted(saved)}")

# ============================ raw reference loops (core code + plain PyTorch) ============================
def pinn_loss(u_net, f, n_col=128, bc_weight=10.0):
    x = torch.rand(n_col, 1, requires_grad=True)
    u = u_net(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    residual = d2u - f(x)
    xb = torch.tensor([[0.0], [1.0]])
    return residual.pow(2).mean() + bc_weight * u_net(xb).pow(2).mean()

torch.manual_seed(0); net = mlp(); o = torch.optim.Adam(net.parameters(), 1e-2)
for s in range(1500):
    loss = pinn_loss(net, F_RHS); o.zero_grad(); loss.backward(); o.step()
xs = torch.linspace(0, 1, 101)[:, None]
with torch.no_grad(): print(f"[PINN/raw ref] max error vs sin(pi x) = {float((net(xs) - torch.sin(math.pi * xs)).abs().max()):.4f}")

torch.manual_seed(0); ref = FNO2d(); o = torch.optim.Adam(ref.parameters(), 3e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=EPOCHS, eta_min=1e-5)
for ep in range(EPOCHS):
    for a, u in DataLoader(TensorDataset(f_tr, u_tr), batch_size=16, shuffle=True):
        loss = rel_l2_per_sample(ref(a), u).mean(); o.zero_grad(); loss.backward(); o.step()
    sch.step()
with torch.no_grad():
    print(f"[FNO/raw ref] test rel-L2 @32={float(rel_l2_per_sample(ref(f_te), u_te).mean()):.4f} @64={float(rel_l2_per_sample(ref(f_te64), u_te64).mean()):.4f}")

# ============================ efficiency (min of 5; marginal per step within one epoch) ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best

def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m

def report(name, nnx_make, raw_make, k1, k2):
    (m, f), (rm, rf) = per_step(nnx_make, k1, k2), per_step(raw_make, k1, k2)
    print(f"[bench {name}] NNx objective: {1e3 * m:.2f} ms/step marginal, {1e3 * f:.0f} ms fixed per train() | raw loop: {1e3 * rm:.2f} ms/step "
          f"| ratio {m / rm:.2f}x | amortized over {k2} steps: NNx {1e3 * (m + f / k2):.2f} vs raw {1e3 * (rm + rf / k2):.2f} ms/step")

fno_batches = list(DataLoader(TensorDataset(f_tr, u_tr), batch_size=16))
def fno_nnx(k):
    def go():
        m = NNModel(module=FNO2d(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=fno_batches[:k],
                                            optim=NNOptimParams.builder().adam(max_lr=1e-3).build()), objective=RelL2Objective())
    return go
def fno_raw(k):
    def go():
        net = FNO2d(); o = torch.optim.Adam(net.parameters(), 1e-3)
        for a, u in fno_batches[:k]:
            loss = rel_l2_per_sample(net(a), u).mean(); o.zero_grad(); loss.backward(); o.step()
    return go
report("FNO 32x32 b16", fno_nnx, fno_raw, 4, 20)

def pinn_nnx(k):
    def go():
        m = NNModel(module=mlp(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=range(k),
                                            optim=NNOptimParams.builder().adam(max_lr=1e-2).build()), objective=PINNObjective())
    return go
def pinn_raw(k):
    def go():
        net = mlp(); o = torch.optim.Adam(net.parameters(), 1e-2)
        for _ in range(k):
            loss = pinn_loss(net, F_RHS); o.zero_grad(); loss.backward(); o.step()
    return go
report("PINN n_col=128", pinn_nnx, pinn_raw, 20, 200)
