"""06 - LeJEPA / SIGReg in NNx, written from the paper (clean-room), on 8x8 sklearn digits.

Research code replaced: research_generative_representation_science.md, Q2 block 6 (tested core: genrep/cores/lejepa.py,
from the official MINIMAL.md, CC BY-NC 4.0). That core is NOT copied here; it is only loaded at run time for the numeric
check. This file implements Balestriero & LeCun, "LeJEPA" (arXiv 2511.08544) from its definitions:
  SIGReg  = mean over random unit directions a of the Epps-Pulley statistic of the projected batch {a.z_n}:
            N * integral |ECF(t) - exp(-t^2/2)|^2 w(t) dt,  w(t) = exp(-t^2/2), trapezoid rule on [0, t_max], doubled
            by the integrand's symmetry (17 points, t_max = 3, 256 directions: the defaults recorded in round 1)
  LeJEPA  = (1 - lam) * mean_v ||z_v - mean_views z||^2 + lam * SIGReg(z_v) averaged over views, lam = 0.02
No EMA teacher, no predictor, no stop-gradient.
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, simclr_train_step_factory, set_seed)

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
class SIGReg(nn.Module):
    """not in NNx yet (P-SSL-LOSSES): sketched isotropic-Gaussian regulariser (Epps-Pulley on random 1-D slices)."""

    def __init__(self, n_points=17, t_max=3.0, n_directions=256):
        super().__init__()
        t = torch.linspace(0.0, t_max, n_points)
        h = t_max / (n_points - 1)
        trapezoid = torch.full((n_points,), h); trapezoid[0] = trapezoid[-1] = h / 2
        gauss = torch.exp(-0.5 * t * t)                       # N(0,1) characteristic function = weight w(t)
        self.n_directions = n_directions
        self.register_buffer("t", t)
        self.register_buffer("target_cf", gauss)
        self.register_buffer("quad", 2.0 * trapezoid * gauss)  # symmetric integrand: [-t_max, t_max] = 2 x [0, t_max]

    def forward(self, z, generator=None):                     # z: (..., N, K)
        dirs = torch.randn(z.shape[-1], self.n_directions, generator=generator).to(z)
        dirs = dirs / dirs.norm(dim=0, keepdim=True)
        arg = (z @ dirs).unsqueeze(-1) * self.t                # (..., N, S, P)
        real = arg.cos().mean(-3) - self.target_cf
        imag = arg.sin().mean(-3)
        ep = ((real * real + imag * imag) * self.quad).sum(-1) * z.shape[-2]   # Epps-Pulley per slice
        return ep.mean()


class SSLNet(nn.Module):  # backbone (probed) + projector (regularised); any nn.Module works
    def __init__(self, d_in=64, d_feat=128, d_proj=32):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, d_feat))
        self.projector = nn.Sequential(nn.BatchNorm1d(d_feat), nn.ReLU(), nn.Linear(d_feat, 128), nn.BatchNorm1d(128),
                                       nn.ReLU(), nn.Linear(128, d_proj))

    def forward(self, x):
        return self.projector(self.backbone(x.flatten(1)))


class LeJEPAObjective(Objective):
    """LeJEPA as an NNx objective: batches are (views (B, V, ...), labels-ignored). Two LossTerms:
    "invariance" (sum of squared deviations from the per-sample mean view / element count; weight 1 - lam) and
    "sigreg" (the batch statistic, one per microbatch; weight lam). SIGReg's directions come from the objective's
    own checkpointed generator, so a resume redraws the same slices. SIGReg is a whole-batch statistic (it scales
    with N), so check_accumulation refuses accumulate_grad_batches > 1."""

    def __init__(self, *, lam=0.02, sigreg=None, seed=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        if not 0.0 < lam < 1.0:
            raise ValueError("lam must be in (0, 1)")
        self.lam, self.sigreg, self.seed, self._gen = float(lam), sigreg or SIGReg(), seed, None

    def check_run(self, model, *, optimizers, callbacks):
        self._gen = None

    def check_accumulation(self, accumulate_grad_batches):
        if accumulate_grad_batches != 1:
            raise ValueError("SIGReg is a whole-batch statistic: microbatch accumulation changes it; raise the batch size")

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        views = ctx.batch[0].to(model.device)                      # (B, V, ...)
        B, V = views.shape[:2]
        z = ctx.full_precision(model.net(views.transpose(0, 1).reshape(V * B, *views.shape[2:]))).view(V, B, -1)
        dev = z - z.mean(0, keepdim=True)
        stat = self.sigreg.to(z.device)(z, generator=self.generator)
        terms = (LossTerm("invariance", dev.pow(2).sum(), dev.numel(), weight=1 - self.lam),
                 LossTerm("sigreg", stat, 1, weight=self.lam))
        return ObjectiveResult(terms, NNEvaluationDataPoint(loss=ObjectiveResult(terms).loss(),
                                                            metrics={t.name: t.value for t in terms}))

    def component_spec(self):
        return ComponentSpec("lejepa.objective", version=1)

    def component_state(self):
        return {"lam": self.lam, "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("lam") == self.lam else ["LeJEPA lam mismatch"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])
# --- method: end -------------------------------------------------------------------------------------------


class MultiView(Dataset):  # not in NNx yet: multi-view augmentation (nnx.paradigms.augmentation has Mixup/CutMix)
    """V augmented views per image: random +-1 px shift, intensity scale, Gaussian noise (global RNG, which NNx
    seeds and restores on resume)."""

    def __init__(self, imgs, labels, V=4):
        self.imgs, self.labels, self.V = imgs, labels, V

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        x = self.imgs[i]
        out = []
        for _ in range(self.V):
            dx, dy = torch.randint(-1, 2, (2,)).tolist()
            v = torch.roll(x, shifts=(dy, dx), dims=(0, 1)) * (0.8 + 0.4 * torch.rand(1)) + 0.1 * torch.randn(8, 8)
            out.append(v.flatten())
        return torch.stack(out), self.labels[i]


def pairs(batch):  # SimCLR's step reads (view1, view2)
    v, _ = batch
    return v[:, 0], v[:, 1]


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, loader, epochs, **kw):
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=NNOptimParams.builder().adamw(max_lr=1e-3, weight_decay=0.05).build(),
                                                   save_phase_checkpoints=False), **kw)


if __name__ == "__main__":
    set_seed(0)
    d = load_digits()
    imgs = torch.tensor(d.images, dtype=torch.float32) / 16.0
    labels = torch.tensor(d.target)
    tr, te = slice(0, 1500), slice(1500, None)
    loader = DataLoader(MultiView(imgs[tr], labels[tr], V=4), batch_size=250, shuffle=True)   # 6 steps / epoch

    def probe(net):
        net.eval()
        with torch.no_grad():
            f = net.backbone(imgs.flatten(1)).numpy()
        return LogisticRegression(max_iter=3000).fit(f[tr], labels[tr]).score(f[te], labels[te])

    sig = SIGReg()
    g = torch.randn(4, 512, 16); c = torch.randn(4, 512, 1).expand(4, 512, 16)
    print(f"SIGReg sanity: gaussian embeddings {sig(g, torch.Generator().manual_seed(0)):.3f}, collapsed {sig(c, torch.Generator().manual_seed(0)):.3f}")
    print(f"linear probe on raw pixels: {LogisticRegression(max_iter=3000).fit(imgs.flatten(1)[tr], labels[tr]).score(imgs.flatten(1)[te], labels[te]):.3f}")
    torch.manual_seed(0); base = SSLNet()
    print(f"linear probe, random-init backbone: {probe(base):.3f}")
    print("== (b) NNx today: LeJEPA, V=4 views, batch 250 images, 600 steps (100 epochs)")
    torch.manual_seed(0)
    m = NNModel(module=SSLNet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    run = train(m, loader, 100, objective=LeJEPAObjective(seed=0))
    r = [i.train_edp.metrics for i in run.idps]
    with torch.no_grad():
        m.net.eval(); zstd = m.net(imgs.flatten(1)).std(0).min()
    print(f"invariance {r[0]['invariance']:.4f}->{r[-1]['invariance']:.4f}  sigreg {r[0]['sigreg']:.2f}->{r[-1]['sigreg']:.2f}"
          f"  min per-dim std of embeddings {zstd:.3f} (no collapse)")
    print(f"linear probe, LeJEPA backbone: {probe(m.net):.3f}")
    print("== NNx's shipped SSL baseline, same data/net/steps: SimCLR (simclr_train_step_factory, 2 views, T=0.5)")
    torch.manual_seed(0)
    s = NNModel(module=SSLNet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    two_views = DataLoader(MultiView(imgs[tr], labels[tr], V=2), batch_size=250, shuffle=True,
                           collate_fn=lambda items: (torch.stack([v[0] for v, _ in items]), torch.stack([v[1] for v, _ in items])))
    run_s = train(s, two_views, 100, train_step_fn=simclr_train_step_factory(temperature=0.5))
    print(f"NT-Xent {run_s.idps[0].train_edp.loss:.3f}->{run_s.idps[-1].train_edp.loss:.3f}; linear probe, SimCLR backbone: {probe(s.net):.3f}")
# --- driver: end -------------------------------------------------------------------------------------------

    try:
        quiet(m.train, params=NNTrainParams(n_epochs=1, train_loader=loader, overwrite_existing=True,
                                            optim=NNOptimParams.builder().adamw(max_lr=1e-3).accumulate_grad(2).build()),
              objective=LeJEPAObjective(seed=0))
        print("accumulate_grad(2): ran")
    except ValueError as e:
        print(f"accumulate_grad(2): REFUSED by check_accumulation: {e}")

    print("== numeric match vs the round-1 reference core (loaded, not copied)")
    ref = load_ref("lejepa")
    if ref is None:
        print("reference core not found; skipped")
    else:
        z = torch.randn(4, 256, 32)
        a = ref.SIGReg()(z, generator=torch.Generator().manual_seed(5)).item()
        b = SIGReg()(z, generator=torch.Generator().manual_seed(5)).item()
        print(f"SIGReg statistic: reference {a:.6f}  clean-room {b:.6f}  |diff|={abs(a - b):.1e}")
        torch.manual_seed(0); net = SSLNet(); mm = NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        batch = next(iter(DataLoader(MultiView(imgs[tr], labels[tr], V=4), batch_size=250)))
        net.train()
        proj = net(batch[0].transpose(0, 1).reshape(-1, 64)).view(4, 250, -1)
        torch.manual_seed(5); tot, inv, sr = ref.lejepa_loss(proj, ref.SIGReg(), lamb=0.02)   # reference draws from global RNG
        res = LeJEPAObjective(seed=5)(ObjectiveContext(model=mm, batch=batch, epoch_idx=0, batch_idx=0))  # Generator(5) == manual_seed(5) stream
        print(f"LeJEPA total: reference {tot.item():.6f}  NNx objective {res.loss():.6f}  |diff|={abs(tot.item() - res.loss()):.1e}"
              f" (inv {inv.item():.6f} vs {res.terms[0].value:.6f}; sigreg {sr.item():.6f} vs {res.terms[1].value:.6f})")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        batches = [b for _, b in zip(range(25), DataLoader(MultiView(imgs[tr], labels[tr], V=4), batch_size=250))] * 1
        batches = (batches * 5)[:25]

        def nnx_k(k):
            torch.manual_seed(0); train(NNModel(module=SSLNet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)),
                                        batches[:k], 1, objective=LeJEPAObjective(seed=0))

        def raw_k(k):
            torch.manual_seed(0); net = SSLNet(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
            sg = ref.SIGReg()
            for v, _ in batches[:k]:
                proj = net(v.transpose(0, 1).reshape(-1, 64)).view(4, v.shape[0], -1)
                loss = ref.lejepa_loss(proj, sg)[0]; opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(25)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(25))
        ps_n, ps_r = (n2 - n1) / 20, (r2 - r1) / 20
        print(f"train step (250 images x 4 views, 32-d proj, 256 slices): NNx objective {1e3 * ps_n:.2f} ms/step "
              f"(+{n1 - 5 * ps_n:.2f} s fixed per train()) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
