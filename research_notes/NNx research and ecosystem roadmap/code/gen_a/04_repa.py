"""04 - REPA (representation alignment for diffusion transformers) in NNx, on 8x8 sklearn digits.

Research code replaced: research_generative_representation_science.md, Q2 block 4 (tested core: genrep/cores/repa.py,
condensed from the official SILoss, sihyun-yu/REPA loss.py, MIT): linear interpolant x_t = (1-t) x + t eps
(t=0 data, t=1 noise), v-prediction target eps - x, plus lam * mean(-cos(z_enc, proj(h_l))) between a frozen
encoder's patch tokens and an MLP projection of an intermediate transformer layer.
Stand-in for DINOv2: an NNx ViTNN pre-trained here with NNx's own I-JEPA objective (jepa_objective).
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
import nnx
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNViTParams, Nets, Losses, Objective,
                 ObjectiveContext, ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, ViTBlock,
                 JEPAPredictor, build_target_encoder, jepa_objective, random_block_mask, set_seed)
from nnx.diffusion import sinusoidal_time_embed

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
class TinySiT(nn.Module):
    """not in NNx yet: a time-conditioned patch transformer (DiT/SiT). Built from NNx parts (nnx.ViTBlock,
    nnx.diffusion.sinusoidal_time_embed); additive time conditioning because ViTBlock has no adaLN modulation,
    and ViTNN has no timestep input or unpatchify head. forward(x_t, t) -> (v_pred, [projected tokens])."""

    def __init__(self, C=1, H=8, p=2, d=64, depth=4, heads=4, align_depth=2, enc_dim=32):
        super().__init__()
        self.C, self.H, self.p, self.align_depth = C, H, p, align_depth
        n = (H // p) ** 2
        self.inp = nn.Linear(C * p * p, d)
        self.pos = nn.Parameter(torch.zeros(1, n, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(ViTBlock(d_model=d, n_heads=heads) for _ in range(depth))
        self.proj = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, enc_dim))  # REPA projector h_phi
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, C * p * p)

    def forward(self, x, t):
        B, C, H, W = x.shape; p = self.p
        tok = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * p * p)  # patchify
        h = self.inp(tok) + self.pos + self.t_mlp(sinusoidal_time_embed(1000.0 * t, 64))[:, None]
        z_tilde = None
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i + 1 == self.align_depth:
                z_tilde = self.proj(h)
        out = self.out(self.norm(h)).reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)
        return out, [z_tilde]


class REPAObjective(Objective):  # NNx Objective API; the frozen-encoder placement check is hand-written
    """REPA as an NNx objective: two LossTerms, "denoise_mse" (sum of squared v errors / element count) and
    "repa_proj" (sum over tokens of -cos / token count, weight lam), both accumulation-exact. The frozen encoder
    is kept outside model.net (refused otherwise, like KDObjective's teacher) and is never optimizer-owned.
    feature_fn(encoder, x) -> list of (B, N, D) target token tensors."""

    def __init__(self, encoder, feature_fn, *, lam=0.5, seed=None, draw_fn=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        self.encoder, self.feature_fn, self.lam = encoder, feature_fn, float(lam)
        self.seed, self.draw_fn, self._gen = seed, draw_fn, None

    def check_run(self, model, *, optimizers, callbacks):
        net_params = {id(p) for p in model.net.parameters()}
        if any(id(p) in net_params for p in self.encoder.parameters()):
            raise ValueError("the REPA encoder must not be part of / share parameters with model.net")
        owned = {id(p) for o in optimizers.values() for g in o.param_groups for p in g["params"]}
        if any(id(p) in owned for p in self.encoder.parameters()):
            raise ValueError("an optimizer owns REPA encoder parameters; the encoder is frozen")
        nnx.freeze(self.encoder, "*"); self.encoder.eval()
        self._gen = None

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def __call__(self, ctx):
        model = ctx.model; model.net.train(); self.encoder.eval()
        x = ctx.batch[0].to(model.device)
        if self.draw_fn is not None:
            t, noise = self.draw_fn(x, self.generator)
        else:
            t = torch.rand(x.shape[0], generator=self.generator)
            noise = torch.randn(x.shape, generator=self.generator, dtype=x.dtype)
        t, noise = t.to(x.device), noise.to(x.device)
        tt = t.view(-1, 1, 1, 1)
        x_t, target = (1 - tt) * x + tt * noise, noise - x
        v_pred, zs_tilde = model.net(x_t, t)
        with torch.no_grad():
            zs = self.feature_fn(self.encoder, x)
        err = ctx.full_precision(v_pred) - target
        neg_cos = sum((-(F.normalize(z.float(), dim=-1) * F.normalize(ctx.full_precision(zt), dim=-1)).sum(-1)).sum()
                      for z, zt in zip(zs, zs_tilde))
        n_tok = sum(z.shape[0] * z.shape[1] for z in zs)
        terms = (LossTerm("denoise_mse", err.pow(2).sum(), err.numel()),
                 LossTerm("repa_proj", neg_cos, n_tok, weight=self.lam))
        res = ObjectiveResult(terms)
        return ObjectiveResult(terms, NNEvaluationDataPoint(loss=res.loss(), metrics={t_.name: t_.value for t_ in terms}))

    def component_spec(self):
        return ComponentSpec("repa.objective", version=1)

    def component_state(self):
        return {"lam": self.lam, "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("lam") == self.lam else ["REPA lam mismatch"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])


@torch.no_grad()
def euler_sample(model, shape, steps=50, generator=None):
    """not in NNx yet: ODE sampler for the t=0-data / t=1-noise convention (nnx.diffusion.sample is DDPM only)."""
    net = model.net; was = net.training; net.eval()
    try:
        x = torch.randn(shape, generator=generator)
        ts = torch.linspace(1.0, 0.0, steps + 1)
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * net(x, ts[i].expand(shape[0]))[0]
        return x
    finally:
        net.train(was)
# --- method: end -------------------------------------------------------------------------------------------


def patch_tokens(encoder, x):  # NNx ViTNN returns (B, 1 + n_patches, d); drop CLS
    return [encoder(x)[:, 1:, :]]


def frechet(a, b):  # Frechet distance between Gaussian fits (pixel space), a toy FID
    from scipy.linalg import sqrtm
    a, b = a.reshape(len(a), -1).double().numpy(), b.reshape(len(b), -1).double().numpy()
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    cs = sqrtm(ca @ cb).real
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb - 2 * cs))


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, objective, loader, epochs, lr=1e-3):
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=NNOptimParams.builder().adamw(max_lr=lr).build(),
                                                   save_phase_checkpoints=False), objective=objective)


if __name__ == "__main__":
    set_seed(0)
    d = load_digits()
    imgs = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1) / 8.0 - 1.0   # (1797, 1, 8, 8) in [-1, 1]
    labels = torch.tensor(d.target)
    tr, te = slice(0, 1500), slice(1500, None)
    loader = DataLoader(TensorDataset(imgs[tr], labels[tr]), batch_size=64, shuffle=True)

    print("== step 0: frozen encoder = NNx ViTNN pre-trained with NNx's I-JEPA objective (stand-in for DINOv2)")
    vit = NNModel(net_params=NNViTParams(input_dim=64, output_dim=32, dropout_prob=0.0, image_size=8, patch_size=2,
                                         in_channels=1, d_model=32, n_layers=2, n_heads=2),
                  params=NNModelParams(net=Nets.VIT, loss=Losses.CROSS_ENTROPY))
    feats = lambda enc: enc(imgs).mean(1).detach().numpy()
    probe = lambda f: LogisticRegression(max_iter=2000).fit(f[tr], labels[tr]).score(f[te], labels[te])
    acc0 = probe(feats(vit.net))
    target = build_target_encoder(vit.net)
    pred = JEPAPredictor(embed_dim=32, n_patches=vit.net.n_patches, predictor_dim=16, n_layers=1, n_heads=2)
    vit.net.add_module("_jepa_predictor", pred)
    run = train(vit, jepa_objective(target, pred, lambda n, dev: random_block_mask(n_patches=n, grid_size=4, device=dev),
                                    ema_momentum=0.99), loader, 30, lr=5e-4)
    print(f"I-JEPA latent MSE {run.idps[0].train_edp.loss:.4f}->{run.idps[-1].train_edp.loss:.4f}; linear probe on mean "
          f"tokens: random init {acc0:.3f} -> EMA target {probe(feats(target)):.3f}")
    encoder = target  # frozen REPA target

    print("== (b) NNx today: TinySiT (4 ViTBlocks, d=64), 1,500 steps batch 64, with and without REPA (lam=0.5)")
    eval_x = imgs[te]
    results = {}
    for lam in (0.0, 0.5):
        torch.manual_seed(0)
        m = NNModel(module=TinySiT(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        run = train(m, REPAObjective(encoder, patch_tokens, lam=lam, seed=0), loader, 64)
        rec = [i.train_edp.metrics for i in run.idps]
        avg = lambda k, s: sum(r[k] for r in s) / len(s)
        xs = euler_sample(m, (297, 1, 8, 8), generator=torch.Generator().manual_seed(1)).clamp(-1, 1)
        results[lam] = m
        print(f"lam={lam}: denoise {avg('denoise_mse', rec[:50]):.3f}->{avg('denoise_mse', rec[-50:]):.3f}  "
              f"proj(-cos) {avg('repa_proj', rec[:50]):.3f}->{avg('repa_proj', rec[-50:]):.3f}  "
              f"pixel-FD(297 samples vs 297 test) {frechet(xs, eval_x):.2f}")
    print(f"pixel-FD of the 1,500 train images vs the 297 test images (floor): {frechet(imgs[tr][:297], eval_x):.2f}")
# --- driver: end -------------------------------------------------------------------------------------------

    print("== numeric match vs the reference core (same TinySiT, same frozen features, same global-RNG draws)")
    ref = load_ref("repa")
    if ref is None:
        print("reference core not found; skipped")
    else:
        m = results[0.5]; xb = imgs[:64]
        zs = patch_tokens(encoder, xb)
        torch.manual_seed(3); tot, dn, pj = ref.repa_losses(m.net, xb, [z.detach() for z in zs], lam=0.5)
        obj = REPAObjective(encoder, patch_tokens, lam=0.5, seed=0,
                            draw_fn=lambda x, g: (torch.rand(x.shape[0], 1, 1, 1).flatten(), torch.randn_like(x)))
        torch.manual_seed(3); res = obj(ObjectiveContext(model=m, batch=(xb, None), epoch_idx=0, batch_idx=0))
        print(f"total: reference {tot.item():.6f} NNx {res.loss():.6f} | denoise {dn.item():.6f} vs {res.terms[0].value:.6f}"
              f" | proj {pj.item():.6f} vs {res.terms[1].value:.6f} | max |diff| "
              f"{max(abs(tot.item() - res.loss()), abs(dn.item() - res.terms[0].value), abs(pj.item() - res.terms[1].value)):.1e}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        data = [b for _, b in zip(range(25), DataLoader(TensorDataset(imgs[tr], labels[tr]), batch_size=64))]

        def nnx_k(k):
            torch.manual_seed(0)
            train(NNModel(module=TinySiT(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)),
                  REPAObjective(encoder, patch_tokens, lam=0.5, seed=0), data[:k], 1)

        def raw_k(k):
            torch.manual_seed(0); net = TinySiT(); opt = torch.optim.AdamW(net.parameters(), 1e-3)
            for xb, _ in data[:k]:
                with torch.no_grad():
                    zs = patch_tokens(encoder, xb)
                loss = ref.repa_losses(net, xb, zs)[0]; opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(25)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(25))
        ps_n, ps_r = (n2 - n1) / 20, (r2 - r1) / 20
        print(f"train step (B=64, 16 tokens, d=64, depth 4 + frozen encoder): NNx objective {1e3 * ps_n:.2f} ms/step "
              f"(+{n1 - 5 * ps_n:.2f} s fixed per train()) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
        s = cpu_min(lambda: euler_sample(results[0.5], (297, 1, 8, 8)))
        print(f"sampling 297 images, 50 Euler steps: {1e3 * s:.1f} ms")
