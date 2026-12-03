"""03 - Drifting Models (one-step generator trained along a kernel drift field) in NNx.

Research code replaced: research_generative_representation_science.md, Q2 block 3 (tested core: genrep/cores/drifting.py).
`drift_field` below keeps the logic of compute_drift from the official toy notebook
(lambertae/lambertae.github.io .../drifting_model_demo.ipynb; repo licence MIT; Deng, Li, Li, Du, He, arXiv 2602.04770).
loss = MSE(gen, stopgrad(gen + V(gen, data))), V attracts generated points to data and repels them from each other.
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, set_seed)

REF_DIR = "/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores"


def load_ref(name):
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
@torch.no_grad()
def drift_field(gen, pos, temp=0.05):  # not in NNx yet: no drift-field / one-step generator objective
    """V(gen): doubly-normalised Laplace kernel; attraction to positives (data) minus repulsion from the other
    generated samples (logic of the official notebook's compute_drift, MIT)."""
    n_gen = gen.shape[0]
    targets = torch.cat([gen, pos], 0)
    dist = torch.cdist(gen, targets)
    dist[:, :n_gen].fill_diagonal_(1e6)                       # no self-interaction
    k = (-dist / temp).exp()
    k = k / (k.sum(-1, keepdim=True) * k.sum(-2, keepdim=True)).clamp_min(1e-12).sqrt()
    k_neg, k_pos = k[:, :n_gen], k[:, n_gen:]
    attract = (k_pos * k_neg.sum(-1, keepdim=True)) @ pos
    repel = (k_neg * k_pos.sum(-1, keepdim=True)) @ gen
    return attract - repel


class DriftingObjective(Objective):
    """One-step generator training as an NNx objective. model.net maps noise (B, noise_dim) -> samples; the
    loader's batch supplies the positives. Noise comes from the objective's own checkpointed generator.
    The drift field couples every row of the microbatch, so gradient accumulation would build the field from
    smaller sets: check_accumulation refuses it (NNx's refusal hook) unless allow_accumulation=True."""

    def __init__(self, *, noise_dim=32, temp=0.05, gen_per_pos=1.0, seed=None, noise_fn=None,
                 allow_accumulation=False, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        self.noise_dim, self.temp, self.gen_per_pos = noise_dim, float(temp), float(gen_per_pos)
        self.seed, self.noise_fn, self.allow_accumulation, self._gen = seed, noise_fn, allow_accumulation, None

    def check_run(self, model, *, optimizers, callbacks):
        self._gen = None

    def check_accumulation(self, accumulate_grad_batches):
        if accumulate_grad_batches != 1 and not self.allow_accumulation:
            raise ValueError("the drift field couples all rows of a batch; accumulating microbatches changes the "
                             "method (smaller kernel sets). Use a larger batch, or allow_accumulation=True")

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        pos = ctx.batch[0].to(model.device)
        n = max(2, int(round(pos.shape[0] * self.gen_per_pos)))
        noise = self.noise_fn(n, self.generator) if self.noise_fn else torch.randn(n, self.noise_dim, generator=self.generator)
        gen = ctx.full_precision(model.net(noise.to(model.device)))
        target = (gen.detach() + drift_field(gen.detach().float(), pos.float(), self.temp)).to(gen.dtype)
        err = gen - target
        term = LossTerm("drift_mse", err.pow(2).sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={"drift_mse": term.value}))

    def component_spec(self):
        return ComponentSpec("drifting.objective", version=1)

    def component_state(self):
        return {"spec": [self.noise_dim, self.temp, self.gen_per_pos], "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("spec") == [self.noise_dim, self.temp, self.gen_per_pos] else ["drifting spec mismatch"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])


@torch.no_grad()
def drifting_sample(model, n, noise_dim=32, generator=None):  # one forward pass (1 NFE)
    net = model.net; was = net.training; net.eval()
    try:
        return net(torch.randn(n, noise_dim, generator=generator))
    finally:
        net.train(was)
# --- method: end -------------------------------------------------------------------------------------------

CENTERS = torch.tensor([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])


def mixture(n, g):
    return CENTERS[torch.randint(0, 4, (n,), generator=g)] + 0.05 * torch.randn(n, 2, generator=g)


def mmd2(a, b, s=0.1):
    k = lambda u, v: torch.exp(-torch.cdist(u, v).pow(2) / (2 * s * s)).mean()
    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def generator_net():  # the notebook's MLP: 32 -> 256 x3 (SiLU) -> 2
    return nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))


def report(name, xs, truth):
    d = torch.cdist(xs, CENTERS).min(1).values.median()
    counts = torch.bincount(torch.cdist(xs, CENTERS).argmin(1), minlength=4).tolist()
    return f"{name:<24} median-dist={d:.3f} MMD2={mmd2(xs, truth):.4f} mode counts={counts}"


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, objective, loader, epochs, accum=1):
    optim = NNOptimParams.builder().adam(max_lr=1e-3)
    optim = optim.accumulate_grad(accum) if accum > 1 else optim
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, optim=optim.build(), seed=0,
                                                   overwrite_existing=True, save_phase_checkpoints=False), objective=objective)


if __name__ == "__main__":
    set_seed(42)
    B = 1024
    X = mixture(B * 100, torch.Generator().manual_seed(0))
    loader = DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=B, shuffle=True)   # 100 steps/epoch
    truth = mixture(2000, torch.Generator().manual_seed(1))
    print("== (b) NNx today: 1,000 steps, batch 1,024 positives + 1,024 generated; 1-NFE sampling")
    print(report("true samples (floor)", mixture(2000, torch.Generator().manual_seed(2)), truth))
    m = NNModel(module=generator_net(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    print(report("untrained generator", drifting_sample(m, 2000, generator=torch.Generator().manual_seed(3)), truth))
    run = train(m, DriftingObjective(seed=0), loader, 10)
    L = [i.train_edp.loss for i in run.idps]
    print(f"drift-MSE {sum(L[:10]) / 10:.2e} -> {sum(L[-10:]) / 10:.2e} (it is |V|^2: falls as the field vanishes)")
    print(report("Drifting 1-NFE", drifting_sample(m, 2000, generator=torch.Generator().manual_seed(3)), truth))
# --- driver: end -------------------------------------------------------------------------------------------

    try:
        train(NNModel(module=generator_net(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)), DriftingObjective(seed=0),
              loader, 1, accum=2)
        print("accumulate_grad(2): ran")
    except ValueError as e:
        print(f"accumulate_grad(2): REFUSED before the run by Objective.check_accumulation: {str(e)[:110]}")

    print("== numeric match vs the reference core (same net, same noise, same positives)")
    ref = load_ref("drifting")
    if ref is None:
        print("reference core not found; skipped")
    else:
        net = generator_net(); mm = NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        pos = X[:B]
        torch.manual_seed(5); r = ref.drifting_loss(net(torch.randn(B, 32)), pos).item()
        obj = DriftingObjective(seed=0, noise_fn=lambda n, g: torch.randn(n, 32))
        torch.manual_seed(5); v = obj(ObjectiveContext(model=mm, batch=(pos, None), epoch_idx=0, batch_idx=0)).terms[0].value
        print(f"reference {r:.8e}  NNx objective {v:.8e}  rel diff {abs(r - v) / r:.1e}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        data = [b for _, b in zip(range(25), DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=B))]

        def nnx_k(k):
            torch.manual_seed(0); train(NNModel(module=generator_net(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)),
                                        DriftingObjective(seed=0), data[:k], 1)

        def raw_k(k):
            torch.manual_seed(0); net = generator_net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
            for xb, _ in data[:k]:
                loss = ref.drifting_loss(net(torch.randn(B, 32)), xb); opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(25)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(25))
        ps_n, ps_r = (n2 - n1) / 20, (r2 - r1) / 20
        print(f"train step (B=1024): NNx objective {1e3 * ps_n:.2f} ms/step (+{n1 - 5 * ps_n:.2f} s fixed per train()) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
        s = cpu_min(lambda: drifting_sample(m, 2000))
        print(f"1-NFE sampling of 2,000 points: {1e3 * s:.2f} ms (identical code path in the reference: one net forward)")
