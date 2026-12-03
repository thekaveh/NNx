"""02 - MeanFlow one-step generation in NNx, written from the paper (clean-room).

Research code replaced: research_generative_representation_science.md, Q2 block 2 (tested core: genrep/cores/meanflow.py,
derived from py-meanflow, CC BY-NC-SA 4.0). That core is NOT copied here. This file is written from the equations of
Geng et al., "Mean Flows for One-step Generative Modeling" (arXiv 2505.13447):
  path        z_t = (1 - t) x + t e,  v_t = e - x                      (t=0 data, t=1 noise)
  average vel u(z_t, r, t) = 1/(t - r) * integral_r^t v(z_s, s) ds
  identity    u(z_t, r, t) = v_t - (t - r) * d/dt u(z_t, r, t),  d/dt u = v_t . dz u + dt u   (r held fixed)
  loss        || u_theta - sg(u_tgt) ||^2 with adaptive weight 1 / sg(||delta||^2 + c)^p
  sampling    z_r = z_t - (t - r) u(z_t, r, t);  one step: x = z_1 - u(z_1, 0, 1)
Hyper-parameters (logit-normal t/r with mean -0.4, std 1.0; r = t for 75% of the batch; p = 1, c = 0.01) and the
(t, h = t - r) net conditioning follow the official JAX repo Gsunshine/meanflow (MIT).
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, PrecisionPolicy, set_seed)

REF_DIR = "/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores"


def load_ref(name):  # round-1 core, loaded (not copied) only for the numeric check and the raw-loop timing
    path = os.path.join(REF_DIR, name + ".py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("ref_" + name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.process_time(); fn(); best = min(best, time.process_time() - t0)
    return best


# --- method: begin -----------------------------------------------------------------------------------------
class AvgVelocityMLP(nn.Module):  # u_theta(z, t, h): any net with this forward works
    def __init__(self, d=2, width=256, depth=3):
        super().__init__()
        layers, w_in = [], d + 2
        for _ in range(depth):
            layers += [nn.Linear(w_in, width), nn.SiLU()]; w_in = width
        self.body = nn.Sequential(*layers, nn.Linear(width, d))

    def forward(self, z, t, h):
        return self.body(torch.cat([z, t.unsqueeze(1), h.unsqueeze(1)], dim=1))


class MeanFlowObjective(Objective):
    """MeanFlow as an NNx objective. One "meanflow" LossTerm: the per-sample adaptively weighted squared error,
    summed, over the sample count (accumulation-exact: the weight is per sample). (e, t, r) come from the
    objective's own checkpointed generator. The JVP calls model.net directly: NNx's batch-adapter path
    (model._net_forward) is private and not a torch.func-friendly function of (z, t, r)."""

    def __init__(self, *, ln_mean=-0.4, ln_std=1.0, equal_fraction=0.75, power=1.0, eps=0.01,
                 jvp_fp32=True, seed=None, draw_fn=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        if not 0.0 <= equal_fraction <= 1.0:
            raise ValueError("equal_fraction must be in [0, 1]")
        self.ln_mean, self.ln_std, self.equal_fraction = float(ln_mean), float(ln_std), float(equal_fraction)
        self.power, self.eps, self.jvp_fp32 = float(power), float(eps), jvp_fp32
        self.seed, self.draw_fn, self._gen = seed, draw_fn, None

    def check_run(self, model, *, optimizers, callbacks):
        self._gen = None

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def draw(self, x):
        """(noise, t, r) with t >= r; r = t on the first equal_fraction of rows (plain flow matching there)."""
        if self.draw_fn is not None:
            e, a, b = self.draw_fn(x, self.generator)
        else:
            g, n = self.generator, x.shape[0]
            e = torch.randn(x.shape, generator=g, dtype=x.dtype)
            a = torch.randn(n, generator=g)
            b = torch.randn(n, generator=g)
        a = torch.sigmoid(self.ln_mean + self.ln_std * a)
        b = torch.sigmoid(self.ln_mean + self.ln_std * b)
        t, r = torch.maximum(a, b), torch.minimum(a, b)
        same = torch.arange(x.shape[0]) < int(x.shape[0] * self.equal_fraction)
        return e, t, torch.where(same, t, r)

    def __call__(self, ctx):
        model = ctx.model; net = model.net; net.train()
        x = ctx.batch[0].to(model.device)
        e, t, r = (v.to(model.device) for v in self.draw(x))
        col = (-1,) + (1,) * (x.dim() - 1)
        z = (1 - t.view(col)) * x + t.view(col) * e
        v = e - x
        fn = lambda z_, t_, r_: net(z_, t_, t_ - r_)
        # forward-mode JVP along (dz/dt, dt/dt, dr/dt) = (v, 1, 0) -> u and du/dt in one pass
        reduced = ctx.precision is not None and ctx.precision.reduced
        guard = torch.autocast(ctx.precision.device_type, enabled=False) if (reduced and self.jvp_fp32) else contextlib.nullcontext()
        with guard:
            u, du_dt = torch.func.jvp(fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
        u, du_dt = ctx.full_precision(u), ctx.full_precision(du_dt)
        u_tgt = (v - (t - r).view(col) * du_dt).detach()
        per_sample = (u - u_tgt).pow(2).flatten(1).sum(1)
        weighted = per_sample / (per_sample.detach() + self.eps).pow(self.power)
        term = LossTerm("meanflow", weighted.sum(), x.shape[0])
        return ObjectiveResult((term,), NNEvaluationDataPoint(
            loss=term.value, metrics={"unweighted_mse": float(per_sample.detach().mean())}))

    def _spec(self):
        return {"objective": "meanflow", "ln": [self.ln_mean, self.ln_std], "equal_fraction": self.equal_fraction,
                "power": self.power, "eps": self.eps}

    def component_spec(self):
        return ComponentSpec("meanflow.objective", version=1)

    def component_state(self):
        return {"spec": self._spec(), "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("spec") == self._spec() else ["meanflow spec mismatch"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])


@torch.no_grad()
def meanflow_sample(model, shape, steps=1, generator=None):
    """not in NNx yet: no few-step / average-velocity sampler in nnx.diffusion (DDPM ancestral only)."""
    net = model.net; was = net.training; net.eval()
    try:
        z = torch.randn(shape, generator=generator)
        grid = torch.linspace(1.0, 0.0, steps + 1)
        for i in range(steps):
            t = grid[i].expand(shape[0]); r = grid[i + 1].expand(shape[0])
            z = z - (t - r).view(-1, *([1] * (len(shape) - 1))) * net(z, t, t - r)
        return z
    finally:
        net.train(was)
# --- method: end -------------------------------------------------------------------------------------------

CENTERS = torch.tensor([[2., 0], [-2, 0], [0, 2], [0, -2]])


def mixture(n, g):
    return CENTERS[torch.randint(0, 4, (n,), generator=g)] + 0.1 * torch.randn(n, 2, generator=g)


def mmd2(a, b, s=0.5):
    k = lambda u, v: torch.exp(-torch.cdist(u, v).pow(2) / (2 * s * s)).mean()
    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def report(name, xs, ref):
    d = torch.cdist(xs, CENTERS).min(1).values.median()
    counts = torch.bincount(torch.cdist(xs, CENTERS).argmin(1), minlength=4).tolist()
    return f"{name:<26} median-dist={d:.3f} MMD2={mmd2(xs, ref):.4f} std/axis={xs.std(0).mean():.3f} mode counts={counts}"


# --- driver: begin -----------------------------------------------------------------------------------------
def mf_model(prec=None):
    return NNModel(module=AvgVelocityMLP(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=prec))


def train(model, objective, loader, epochs, accum=1):
    optim = NNOptimParams.builder().adam(max_lr=1e-3)
    optim = optim.accumulate_grad(accum) if accum > 1 else optim
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, optim=optim.build(), seed=0,
                                                   overwrite_existing=True, save_phase_checkpoints=False), objective=objective)


if __name__ == "__main__":
    set_seed(0)
    X = mixture(256 * 150, torch.Generator().manual_seed(0))
    loader = DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=256, shuffle=True)
    truth = mixture(2000, torch.Generator().manual_seed(1))
    print("== (b) NNx today: 1,500 steps (batch 256); 1- and 2-NFE sampling")
    print(report("true samples (noise floor)", mixture(2000, torch.Generator().manual_seed(2)), truth))
    m = mf_model()
    run = train(m, MeanFlowObjective(seed=0), loader, 10)
    L = [i.train_edp.loss for i in run.idps]
    U = [i.train_edp.metrics["unweighted_mse"] for i in run.idps]
    print(f"weighted loss {sum(L[:20]) / 20:.3f}->{sum(L[-20:]) / 20:.3f}; unweighted mse {sum(U[:20]) / 20:.3f}->{sum(U[-20:]) / 20:.3f}")
    for k in (1, 2, 4):
        print(report(f"MeanFlow {k}-NFE", meanflow_sample(m, (2000, 2), k, torch.Generator().manual_seed(3)), truth))
# --- driver: end -------------------------------------------------------------------------------------------

    print("== precision: torch.func.jvp inside NNx's bf16 autocast (objective runs under the engine's autocast)")
    small = DataLoader(TensorDataset(X[:256 * 10], torch.zeros(2560)), batch_size=128)
    for jvp_fp32 in (False, True):
        try:
            run = train(mf_model(PrecisionPolicy("bf16")), MeanFlowObjective(seed=0, jvp_fp32=jvp_fp32), small, 1, accum=2)
            print(f"bf16 policy, accumulate_grad(2), JVP {'in fp32 (autocast disabled)' if jvp_fp32 else 'under bf16 autocast'}: ran, last loss {run.idps[-1].train_edp.loss:.3f}")
        except Exception as e:  # noqa: BLE001
            print(f"bf16 policy, JVP {'fp32' if jvp_fp32 else 'bf16'}: FAILED {type(e).__name__}: {str(e)[:160]}")

    print("== numeric match vs the round-1 reference core (same net, same global-RNG draws)")
    ref = load_ref("meanflow")
    if ref is None:
        print("reference core not found; skipped")
    else:
        net_a = AvgVelocityMLP(); m_a = NNModel(module=net_a, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        xb = X[:256]
        torch.manual_seed(11); lr_ = ref.meanflow_loss(net_a, xb); lr_.backward()
        g_ref = [p.grad.clone() for p in net_a.parameters()]; net_a.zero_grad()
        draw = lambda x, g: (torch.randn_like(x), torch.randn(x.shape[0]), torch.randn(x.shape[0]))  # reference order
        obj = MeanFlowObjective(seed=0, draw_fn=draw)
        torch.manual_seed(11); res = obj(ObjectiveContext(model=m_a, batch=(xb, None), epoch_idx=0, batch_idx=0))
        (res.terms[0].numerator / res.terms[0].denominator).backward()
        gdiff = max((p.grad - q).abs().max().item() for p, q in zip(net_a.parameters(), g_ref))
        print(f"loss: reference {lr_.item():.6f}  NNx objective {res.terms[0].value:.6f}  |diff|={abs(lr_.item() - res.terms[0].value):.1e}; max |grad diff|={gdiff:.1e}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        data = [b for _, b in zip(range(40), DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=256))]

        def nnx_k(k):
            torch.manual_seed(0); train(mf_model(), MeanFlowObjective(seed=0), data[:k], 1)

        def raw_k(k):
            torch.manual_seed(0); net = AvgVelocityMLP(); opt = torch.optim.Adam(net.parameters(), 1e-3)
            for xb, _ in data[:k]:
                loss = ref.meanflow_loss(net, xb); opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(40)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(40))
        ps_n, ps_r = (n2 - n1) / 35, (r2 - r1) / 35
        print(f"train step (batch 256): NNx objective {1e3 * ps_n:.2f} ms/step (+{n1 - 5 * ps_n:.2f} s fixed per train()) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
        s1 = cpu_min(lambda: meanflow_sample(m, (2000, 2), 1)); s1r = cpu_min(lambda: ref.meanflow_sample(m.net, (2000, 2), 1))
        print(f"1-NFE sampling of 2,000 points: NNx-today {1e3 * s1:.2f} ms | reference {1e3 * s1r:.2f} ms")
