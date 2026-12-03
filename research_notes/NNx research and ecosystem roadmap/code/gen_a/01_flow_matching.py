"""01 - Flow matching / rectified flow (CFM, OT-CFM, JiT x-prediction) + Euler/Heun ODE sampling + CFG, in NNx.

Research code replaced: research_generative_representation_science.md, Q2 block 1 (tested core: genrep/cores/fm.py),
path/target from torchcfm (MIT): x_t = t*x1 + (1-t)*x0, u_t = x1 - x0 (t=0 noise, t=1 data); x-prediction and
logit-normal t from JiT (MIT). Everything below the "method" marker is NNx-today code written for this study.

Run (cwd = .../scratchpad/research/map/gen_a):
  PYTHONPATH=<nnx-develop>/src <venv>/bin/python 01_flow_matching.py
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, PrecisionPolicy, CompileSpec, set_seed)
from nnx.diffusion import DiffusionMLP, NoiseSchedulers, diffusion_objective, diffusion_train_step_factory, sample, \
    sinusoidal_time_embed

REF_DIR = "/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores"


def load_ref(name):  # the round-1 tested core: used only for the numeric check and the raw-loop timing
    path = os.path.join(REF_DIR, name + ".py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("ref_" + name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def quiet(fn, *a, **k):  # NNx prints its run-config table to stdout on every train()
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.process_time(); fn(); best = min(best, time.process_time() - t0)
    return best


# --- method: begin -----------------------------------------------------------------------------------------
class FlowMLP(DiffusionMLP):
    """nnx.diffusion.DiffusionMLP reused as a velocity net. Its sinusoidal embedding assumes step-scale t
    (0..T-1), so continuous t in [0, 1] is scaled by 1000 first."""
    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)


class CondFlowMLP(nn.Module):  # not in NNx yet: DiffusionMLP has no class/label conditioning input
    def __init__(self, d=2, n_classes=4, h=128, emb=32):
        super().__init__()
        self.emb, self.label = emb, nn.Embedding(n_classes + 1, emb)  # last id = "null" label for CFG
        self.f = nn.Sequential(nn.Linear(d + 2 * emb, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t, y):
        return self.f(torch.cat([x, sinusoidal_time_embed(1000.0 * t, self.emb), self.label(y)], 1))


def ot_pair(x0, x1):  # not in NNx yet: exact minibatch OT coupling (SciPy Hungarian; torchcfm uses POT emd)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2).detach().cpu().numpy())
    return x0[torch.as_tensor(r)], x1[torch.as_tensor(c)]


class FlowMatchingObjective(Objective):
    """Conditional flow matching as an NNx objective (mirrors nnx.diffusion.DiffusionObjective): (x0, t) come
    from the objective's own checkpointed CPU generator; one "velocity_mse" LossTerm (sum / element count), so
    gradient accumulation over uneven microbatches is exact (except with ot=True: the coupling is per microbatch)."""

    def __init__(self, *, prediction="v", time_dist="uniform", ln_mean=0.0, ln_std=1.0, ot=False, t_eps=0.05,
                 cond_dropout=0.0, null_label=None, seed=None, draw_fn=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        if prediction not in ("v", "x") or time_dist not in ("uniform", "logit_normal"):
            raise ValueError("prediction must be 'v'|'x' and time_dist 'uniform'|'logit_normal'")
        if cond_dropout and null_label is None:
            raise ValueError("cond_dropout needs the null_label id")
        self.prediction, self.time_dist, self.ln = prediction, time_dist, (float(ln_mean), float(ln_std))
        self.ot, self.t_eps, self.cond_dropout, self.null_label = ot, t_eps, cond_dropout, null_label
        self.seed, self.draw_fn, self._gen = seed, draw_fn, None

    def check_run(self, model, *, optimizers, callbacks):
        self._gen = None  # a new run restarts the stream; a stateful resume restores it

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def draw(self, x1):
        if self.draw_fn is not None:
            return self.draw_fn(x1, self.generator)
        g, n = self.generator, x1.shape[0]
        x0 = torch.randn(x1.shape, generator=g, dtype=x1.dtype)
        t = torch.rand(n, generator=g) if self.time_dist == "uniform" else \
            torch.sigmoid(self.ln[0] + self.ln[1] * torch.randn(n, generator=g))
        return x0, t

    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        x1, y = ctx.batch[0].to(model.device), ctx.batch[1].to(model.device)
        x0, t = (v.to(model.device) for v in self.draw(x1))
        if self.ot:
            x0, x1 = ot_pair(x0, x1)
        tt = t.view(-1, *([1] * (x1.dim() - 1)))
        xt = tt * x1 + (1 - tt) * x0
        target = x1 - x0
        if self.null_label is None:
            out = model.net(xt, t)
        else:
            y = y.long()
            if self.cond_dropout:
                drop = torch.rand(y.shape[0], generator=self.generator).to(y.device) < self.cond_dropout
                y = torch.where(drop, torch.full_like(y, self.null_label), y)
            out = model.net(xt, t, y)
        out = ctx.full_precision(out)
        if self.prediction == "x":  # JiT: the net predicts clean x; the loss is taken on v
            out = (out - xt) / (1 - tt).clamp_min(self.t_eps)
            target = (x1 - xt) / (1 - tt).clamp_min(self.t_eps)
        err = out - target
        term = LossTerm("velocity_mse", err.pow(2).sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={"velocity_mse": term.value}))

    # checkpointable component: spec + generator state (same protocol as DiffusionObjective)
    def _spec(self):
        return {"objective": "flow_matching", "prediction": self.prediction, "time_dist": self.time_dist,
                "ln": list(self.ln), "ot": self.ot, "cond_dropout": self.cond_dropout}

    def component_spec(self):
        return ComponentSpec("flow_matching.objective", version=1)

    def component_state(self):
        return {"spec": self._spec(), "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("spec") == self._spec() else [f"flow-matching spec {state.get('spec')} != {self._spec()}"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])


@torch.no_grad()
def ode_sample(model, shape, *, steps=20, solver="heun", prediction="v", t_eps=0.05, cond=None, guidance=1.0,
               null_label=None, generator=None):
    """not in NNx yet: nnx.diffusion.sample is DDPM ancestral only (no ODE solver, no step count, no CFG)."""
    net = model.net; was = net.training; net.eval()
    try:
        x = torch.randn(shape, generator=generator)
        ts = torch.linspace(0.0, 1.0, steps + 1)

        def vel(x, t):
            tb = t.expand(x.shape[0])
            if cond is None:
                out = net(x, tb)
            elif guidance == 1.0:
                out = net(x, tb, cond)
            else:  # classifier-free guidance: v_u + w (v_c - v_u)
                u = net(x, tb, torch.full_like(cond, null_label)); c = net(x, tb, cond)
                out = u + guidance * (c - u)
            return out if prediction == "v" else (out - x) / (1 - t).clamp_min(t_eps)

        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            d = vel(x, t)
            if solver == "heun" and i < steps - 1:
                d = 0.5 * (d + vel(x + (tn - t) * d, tn))
            x = x + (tn - t) * d
        return x
    finally:
        net.train(was)
# --- method: end -------------------------------------------------------------------------------------------

CENTERS = torch.tensor([[2., 0], [-2, 0], [0, 2], [0, -2]])


def mixture(n, g):
    k = torch.randint(0, 4, (n,), generator=g)
    return CENTERS[k] + 0.1 * torch.randn(n, 2, generator=g), k


def mmd2(a, b, s=0.5):  # RBF-kernel MMD^2 (biased), a simple distribution-match metric
    k = lambda u, v: torch.exp(-torch.cdist(u, v).pow(2) / (2 * s * s)).mean()
    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def report(name, xs, ref):
    d = torch.cdist(xs, CENTERS).min(1).values.median()
    cov_err = (torch.cov(xs.T) - torch.cov(ref.T)).abs().max()
    return f"{name:<28} median-dist={d:.3f} MMD2={mmd2(xs, ref):.4f} |mean err|={(xs.mean(0) - ref.mean(0)).norm():.3f} max|cov err|={cov_err:.3f}"


# --- driver: begin -----------------------------------------------------------------------------------------
def fm_model(cond=False):
    net = CondFlowMLP() if cond else FlowMLP(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32)
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def train(model, objective, loader, epochs, lr=2e-3, **opt):
    optim = NNOptimParams.builder().adam(max_lr=lr)
    if opt.get("accum"):
        optim = optim.accumulate_grad(opt["accum"])
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, optim=optim.build(), seed=0,
                                                   overwrite_existing=True, save_phase_checkpoints=False),
                 objective=objective)


if __name__ == "__main__":
    set_seed(0)
    g = torch.Generator().manual_seed(0)
    X, K = mixture(256 * 150, g)
    loader = DataLoader(TensorDataset(X, K), batch_size=256, shuffle=True)  # 150 steps/epoch
    truth = mixture(2000, torch.Generator().manual_seed(1))[0]
    print("== (b) NNx today: train 1,500 steps each (batch 256), sample with 20 Heun steps (39 NFE)")
    print(report("true samples (noise floor)", mixture(2000, torch.Generator().manual_seed(2))[0], truth))
    models = {}
    for tag, kw in [("CFM v-pred", {}), ("OT-CFM v-pred", {"ot": True}),
                    ("x-pred logit-normal", {"prediction": "x", "time_dist": "logit_normal"})]:
        m = fm_model(); run = train(m, FlowMatchingObjective(seed=0, **kw), loader, 10)
        losses = [i.train_edp.loss for i in run.idps]
        xs = ode_sample(m, (2000, 2), prediction=kw.get("prediction", "v"), generator=torch.Generator().manual_seed(3))
        print(report(tag, xs, truth) + f"  loss {sum(losses[:20]) / 20:.3f}->{sum(losses[-20:]) / 20:.3f}")
        models[tag] = m
    ref0 = load_ref("fm")
    if ref0 is not None:  # same objective, the reference's SiLU VNet wrapped with module=, to separate net from framework
        m = NNModel(module=ref0.VNet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        train(m, FlowMatchingObjective(seed=0), loader, 10)
        print(report("CFM v-pred, reference VNet", ode_sample(m, (2000, 2), generator=torch.Generator().manual_seed(3)), truth))
    # baseline that NNx ships today: DDPM eps-prediction, cosine T=50, ancestral sampler (50 NFE), same net/steps
    sched = NoiseSchedulers.COSINE(T=50)
    ddpm = NNModel(module=DiffusionMLP(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32),
                   params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    train(ddpm, diffusion_objective(sched, seed=0), loader, 10)
    print(report("NNx DDPM (shipped) 50 NFE", sample(ddpm, sched, (2000, 2), generator=torch.Generator().manual_seed(3)), truth))

    print("== class-conditional FM + classifier-free guidance (label dropout 0.1, 1,050 steps)")
    cm = fm_model(cond=True)
    train(cm, FlowMatchingObjective(seed=0, cond_dropout=0.1, null_label=4), loader, 7)
    want = torch.arange(4).repeat_interleave(500)
    for w in (0.0, 1.0, 3.0):
        xs = ode_sample(cm, (2000, 2), cond=want, guidance=w, null_label=4, generator=torch.Generator().manual_seed(4))
        hit = (torch.cdist(xs, CENTERS).argmin(1) == want).float().mean()
        print(f"guidance w={w:.0f}: fraction of samples in the requested mode = {hit:.3f}")
# --- driver: end -------------------------------------------------------------------------------------------

    print("== numeric match vs the reference core (same net, same draws from the global RNG)")
    ref = load_ref("fm")
    if ref is None:
        print("reference core not found; skipped")
    else:
        m = fm_model(); x1 = X[:256]
        for pred, tmode, ot in [("v", "uniform", False), ("x", "logit_normal", False), ("v", "uniform", True)]:
            def draw(x, g, tmode=tmode):  # the reference's order: x0 = randn_like(x1), then t
                x0 = torch.randn_like(x)
                return x0, (torch.rand(x.shape[0]) if tmode == "uniform" else torch.sigmoid(torch.randn(x.shape[0])))
            torch.manual_seed(7); r = ref.fm_loss(m.net, x1, pred=pred, t_mode=tmode, ot=ot).item()
            # seed=0: with seed=None the objective's generator would take one draw from the global RNG first
            obj = FlowMatchingObjective(prediction=pred, time_dist=tmode, ot=ot, draw_fn=draw, seed=0)
            torch.manual_seed(7); v = obj(ObjectiveContext(model=m, batch=(x1, K[:256]), epoch_idx=0, batch_idx=0)).terms[0].value
            print(f"pred={pred} t={tmode:<12} ot={ot!s:<5}: reference {r:.6f}  NNx objective {v:.6f}  |diff|={abs(r - v):.1e}")

    print("== GPU-efficiency evidence: objective form vs NNx's imperative diffusion step")
    bf16 = NNModel(module=FlowMLP(input_dim=2), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=PrecisionPolicy("bf16")))
    small = DataLoader(TensorDataset(X[:256 * 8], K[:256 * 8]), batch_size=128)
    run = train(bf16, FlowMatchingObjective(seed=0), small, 1, accum=2)
    print(f"FlowMatchingObjective + bf16 autocast + accumulate_grad(2): ran, {len(run.idps)} microbatches, last loss {run.idps[-1].train_edp.loss:.3f}")
    rec = run.precision.record()
    print(f"  precision record: effective={rec['effective']} autocast_dtype={rec['autocast_dtype']} not_covered={rec['not_covered']}")
    try:
        quiet(fm_model().train, params=NNTrainParams(n_epochs=1, train_loader=small, overwrite_existing=True,
                                                     optim=NNOptimParams.builder().adam(max_lr=1e-3).build()),
              objective=FlowMatchingObjective(seed=0), compile=CompileSpec())
        print("FlowMatchingObjective + compile=CompileSpec(): ran")
    except Exception as e:  # noqa: BLE001
        print(f"FlowMatchingObjective + compile=CompileSpec(): REFUSED {type(e).__name__}: {str(e)[:150]}")
    for label, prec, acc in [("diffusion_train_step_factory + bf16", PrecisionPolicy("bf16"), None),
                             ("diffusion_train_step_factory + accumulate_grad(2)", None, 2)]:
        m = NNModel(module=DiffusionMLP(input_dim=2), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=prec))
        optim = NNOptimParams.builder().adam(max_lr=1e-3)
        optim = optim.accumulate_grad(acc) if acc else optim
        try:
            quiet(m.train, params=NNTrainParams(n_epochs=1, train_loader=small, optim=optim.build(), overwrite_existing=True),
                  train_step_fn=diffusion_train_step_factory(sched))
            print(f"{label}: ran")
        except Exception as e:  # noqa: BLE001
            print(f"{label}: REFUSED {type(e).__name__}: {str(e)[:150]}")

    print("== efficiency (CPU process time, 1 thread, min of 5)")
    data = DataLoader(TensorDataset(X[:256 * 40], K[:256 * 40]), batch_size=256)

    def nnx_k(k):
        torch.manual_seed(0); m = fm_model()
        train(m, FlowMatchingObjective(seed=0), [b for _, b in zip(range(k), data)], 1)

    def raw_k(k):
        torch.manual_seed(0); net = FlowMLP(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32)
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        for _, (xb, _y) in zip(range(k), data):
            loss = ref.fm_loss(net, xb); opt.zero_grad(); loss.backward(); opt.step()

    if ref is not None:
        n1, n2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(40))
        r1, r2 = cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(40))
        ps_n, ps_r = (n2 - n1) / 35, (r2 - r1) / 35
        print(f"train step (batch 256, same net): NNx objective {1e3 * ps_n:.2f} ms/step (+{n1 - 5 * ps_n:.2f} s fixed per train() call)"
              f" | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
        m = models["CFM v-pred"]
        s_n = cpu_min(lambda: ode_sample(m, (2000, 2), steps=20, solver="heun"))
        s_r = cpu_min(lambda: ref.fm_sample(m.net, (2000, 2), steps=20, method="heun"))
        s_d = cpu_min(lambda: sample(ddpm, sched, (2000, 2)))
        print(f"sampling 2,000 points: NNx-today ode_sample 20 Heun {1e3 * s_n:.1f} ms | reference fm_sample {1e3 * s_r:.1f} ms"
              f" | shipped DDPM sample() T=50 {1e3 * s_d:.1f} ms")
