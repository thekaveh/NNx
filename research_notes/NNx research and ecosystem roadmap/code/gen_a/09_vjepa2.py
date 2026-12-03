"""09 - V-JEPA 2 (brief): what NNx's I-JEPA objective already covers, and what video needs on top.

No round-1 core (Q2 block 9 has none). Facts from the official code (facebookresearch/vjepa2, MIT):
app/vjepa/train.py loss_fn = mean(|z - h| ** loss_exp) / loss_exp with loss_exp = 1.0 (L1) in
configs/train/vitl16/pretrain-256px-16f.yaml; tubelets via PatchEmbed3D (Conv3d, tubelet_size 2); masks = 8 short-range
blocks (spatial scale 0.15) + 2 long-range blocks (0.7), temporal_scale 1.0 (tubes through all frames); EMA 0.99925.
Toy data: 4-frame 8x8 videos of an sklearn digit translating one pixel per frame in one of 4 directions.
"""
import contextlib, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ObjectiveResult, LossTerm,
                 NNEvaluationDataPoint, ViTBlock, JEPAObjective, JEPAPredictor, build_target_encoder, jepa_objective,
                 random_block_mask, update_ema, set_seed)
from nnx.nn.net.transformer_layers import RMSNorm


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.process_time(); fn(); best = min(best, time.process_time() - t0)
    return best


# --- method: begin -----------------------------------------------------------------------------------------
class VideoViT(nn.Module):
    """not in NNx yet: a video ViT. It satisfies the contract JEPAObjective checks (n_patches, patch_positions(),
    forward(x, mask=None) -> (B, 1 + kept, d) with CLS at 0), so NNx's I-JEPA machinery trains it unchanged.
    Tubelets: Conv3d with kernel = stride = (tubelet, p, p); learned 1-D positions (V-JEPA 2 uses 3-D RoPE)."""

    def __init__(self, frames=4, size=8, tubelet=2, patch=2, d=32, layers=2, heads=2):
        super().__init__()
        self.grid = (frames // tubelet, size // patch, size // patch)
        self.n_patches = self.grid[0] * self.grid[1] * self.grid[2]
        self.d_model = d
        self.embed = nn.Conv3d(1, d, kernel_size=(tubelet, patch, patch), stride=(tubelet, patch, patch))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches + 1, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(ViTBlock(d_model=d, n_heads=heads) for _ in range(layers))
        self.norm = RMSNorm(d)

    def patch_positions(self):
        return torch.arange(1, self.n_patches + 1, device=self.pos.device)

    def forward(self, x, mask=None):                      # x: (B, 1, T, H, W); mask: (B, n_patches) True = keep
        tok = self.embed(x).flatten(2).transpose(1, 2) + self.pos[:, 1:]
        if mask is not None:
            tok = tok[mask].view(x.shape[0], -1, self.d_model)
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1) + self.pos[:, :1], tok], 1)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def tube_mask_fn(grid):
    """not in NNx yet: spatio-temporal tube masks. One I-JEPA spatial block (nnx.random_block_mask on the H'xW'
    grid) repeated through every temporal slot (V-JEPA's temporal_scale = 1.0)."""
    t_slots, gh, gw = grid

    def mask_fn(n_patches, device):
        _, target_2d = random_block_mask(n_patches=gh * gw, grid_size=gh, block_scale=(0.15, 0.3), device=device)
        target = target_2d.repeat(t_slots)
        return ~target, target
    return mask_fn


class L1JEPAObjective(JEPAObjective):  # not in NNx yet: JEPAObjective has no loss option (L2 only)
    """V-JEPA's L1 latent loss. JEPAObjective hard-codes the L2 "latent_mse" term, so __call__ is re-written here;
    check_run (contract + placement + ownership refusals), after_update (EMA) and component state are inherited."""

    def __call__(self, ctx):
        model = ctx.model; net = model.net
        context, target = self.mask_fn(net.n_patches, model.device)
        x = ctx.batch[0].to(model.device)
        self._online = net; net.train(); self.target_encoder.eval()
        ctx_embeds = net(x, mask=context.expand(x.shape[0], -1))
        pos = net.patch_positions()
        ctx_pos = torch.cat([torch.zeros(1, dtype=torch.long, device=pos.device), pos[context]])
        with torch.no_grad():
            tgt = self.target_encoder(x)[:, pos[target], :]
        err = ctx.full_precision(self.predictor(ctx_embeds, ctx_pos, pos[target])) - tgt.float()
        term = LossTerm("latent_l1", err.abs().sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value))

    def _spec(self):
        return {"objective": "vjepa_l1", "loss": "latent_l1", "ema_momentum": self.ema_momentum}
# --- method: end -------------------------------------------------------------------------------------------


def moving_digits(n, g):
    d = load_digits()
    imgs = torch.tensor(d.images, dtype=torch.float32) / 16.0
    idx = torch.randint(0, len(imgs), (n,), generator=g)
    direction = torch.randint(0, 4, (n,), generator=g)
    steps = torch.tensor([[0, 1], [0, -1], [1, 0], [-1, 0]])            # (dy, dx): right, left, down, up
    vids = torch.stack([torch.stack([torch.roll(imgs[i], shifts=tuple((f * steps[k]).tolist()), dims=(0, 1))
                                     for f in range(4)]) for i, k in zip(idx.tolist(), direction.tolist())])
    return (vids + 0.05 * torch.randn(vids.shape, generator=g)).unsqueeze(1), direction, torch.tensor(d.target)[idx]


# --- driver: begin -----------------------------------------------------------------------------------------
def build():
    m = NNModel(module=VideoViT(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    target = build_target_encoder(m.net)
    pred = JEPAPredictor(embed_dim=32, n_patches=m.net.n_patches, predictor_dim=16, n_layers=1, n_heads=2)
    m.net.add_module("_jepa_predictor", pred)
    return m, target, pred


def train(model, objective, loader, epochs):
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=NNOptimParams.builder().adamw(max_lr=1e-3).build(),
                                                   save_phase_checkpoints=False), objective=objective)


if __name__ == "__main__":
    set_seed(0)
    X, direction, digit = moving_digits(1800, torch.Generator().manual_seed(0))
    tr, te = slice(0, 1500), slice(1500, None)
    loader = DataLoader(TensorDataset(X[tr], direction[tr]), batch_size=64, shuffle=True)

    def probe(enc):
        enc.eval()
        with torch.no_grad():
            f = enc(X).mean(1).numpy()
        fit = lambda y: LogisticRegression(max_iter=3000).fit(f[tr], y[tr]).score(f[te], y[te])
        return fit(direction), fit(digit)

    m0 = build()[0]
    print("linear probe (mean tokens) direction/digit, random-init VideoViT: %.3f / %.3f" % probe(m0.net))
    print("== (b) NNx today: VideoViT + tube masks through NNx's jepa_objective (L2) and an L1 subclass, 600 updates")
    for name, cls in (("jepa_objective (L2, as shipped)", None), ("L1JEPAObjective (V-JEPA loss)", L1JEPAObjective)):
        torch.manual_seed(0); m, target, pred = build()
        obj = jepa_objective(target, pred, tube_mask_fn(m.net.grid), ema_momentum=0.99) if cls is None else \
            cls(target, pred, tube_mask_fn(m.net.grid), ema_momentum=0.99)
        run = train(m, obj, loader, 25)
        L = [i.train_edp.loss for i in run.idps]
        print(f"{name:<32} loss {sum(L[:10]) / 10:.4f}->{sum(L[-10:]) / 10:.4f}; EMA updates {obj.ema_updates}; "
              "probe direction/digit (EMA target): %.3f / %.3f" % probe(target))
# --- driver: end -------------------------------------------------------------------------------------------

    print("== efficiency (CPU process time, 1 thread, min of 5): NNx jepa_objective vs an equivalent raw loop")
    batches = [b for b in DataLoader(TensorDataset(X[tr], direction[tr]), batch_size=64)][:23]

    def nnx_k(k):
        torch.manual_seed(0); m, target, pred = build()
        train(m, jepa_objective(target, pred, tube_mask_fn(m.net.grid), ema_momentum=0.99), batches[:k], 1)

    def raw_k(k):
        torch.manual_seed(0); m, target, pred = build(); net = m.net
        opt = torch.optim.AdamW(net.parameters(), 1e-3); mf = tube_mask_fn(net.grid)
        for x, _ in batches[:k]:
            c, t = mf(net.n_patches, "cpu"); pos = net.patch_positions()
            e = net(x, mask=c.expand(x.shape[0], -1))
            with torch.no_grad():
                h = target(x)[:, pos[t]]
            loss = (pred(e, torch.cat([torch.zeros(1, dtype=torch.long), pos[c]]), pos[t]) - h).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); update_ema(net, target, 0.99)

    n1, n2, r1, r2 = cpu_min(lambda: nnx_k(3)), cpu_min(lambda: nnx_k(23)), cpu_min(lambda: raw_k(3)), cpu_min(lambda: raw_k(23))
    ps_n, ps_r = (n2 - n1) / 20, (r2 - r1) / 20
    print(f"train step (B=64, 32 tubelets, d=32): NNx jepa_objective {1e3 * ps_n:.2f} ms/step (+{n1 - 3 * ps_n:.2f} s fixed per "
          f"train()) | raw loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
