"""08 - SigLIP / SigLIP 2 pairwise sigmoid loss for a two-tower model in NNx.

Research code replaced: research_generative_representation_science.md, Q2 block 8 (tested core: genrep/cores/siglip.py,
condensed from open_clip's SigLipLoss, MIT): logits = exp(t') * <img, txt> + b over all B x B pairs, labels +1 on the
diagonal and -1 elsewhere, loss = -sum log sigmoid(label * logit) / B; init t' = log 10, b = -10 (Zhai et al. 2023).
"""
import contextlib, importlib.util, io, math, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import DataLoader, Dataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, PrecisionPolicy, nt_xent_loss,
                 simclr_train_step_factory, set_seed)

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
def sigmoid_pair_loss_sum(img, txt, logit_scale, logit_bias):
    """not in NNx yet (P-SSL-LOSSES): the SigLIP loss SUMMED over all B x B pairs (divide by B for open_clip's value)."""
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    logits = logit_scale.exp() * img @ txt.T + logit_bias
    labels = 2 * torch.eye(img.shape[0], device=img.device, dtype=logits.dtype) - 1
    return -F.logsigmoid(labels * logits).sum()


class TwoTower(nn.Module):
    """model.net owns both towers AND the learnable scale/bias, so the run's optimizer trains them."""

    def __init__(self, d_in=8, d=32, init_scale=math.log(10.0), init_bias=-10.0):
        super().__init__()
        self.image, self.text = nn.Linear(d_in, d), nn.Linear(d_in, d)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale))
        self.logit_bias = nn.Parameter(torch.tensor(init_bias))

    def forward(self, img, txt):
        return self.image(img), self.text(txt)


class SigLIPObjective(Objective):
    """SigLIP as an NNx objective: one "sigmoid_pair" LossTerm = summed pair loss over B (open_clip's
    normalisation). Every row is a negative for every other row, so a microbatch sees only its own negatives:
    check_accumulation refuses accumulate_grad_batches > 1 (exact accumulation would need cross-microbatch
    embeddings, GradCache-style). check_run refuses a net without optimizer-owned logit_scale / logit_bias."""

    def check_run(self, model, *, optimizers, callbacks):
        owned = {id(p) for o in optimizers.values() for g in o.param_groups for p in g["params"]}
        for name in ("logit_scale", "logit_bias"):
            p = getattr(model.net, name, None)
            if not isinstance(p, nn.Parameter) or id(p) not in owned:
                raise ValueError(f"model.net.{name} must be an optimizer-owned nn.Parameter")

    def check_accumulation(self, accumulate_grad_batches):
        if accumulate_grad_batches != 1:
            raise ValueError("SigLIP's negatives span the batch: accumulation would drop cross-microbatch pairs")

    def __call__(self, ctx):
        model = ctx.model; net = model.net; net.train()
        img, txt = (v.to(model.device) for v in ctx.batch[:2])
        zi, zt = net(img, txt)
        total = sigmoid_pair_loss_sum(ctx.full_precision(zi), ctx.full_precision(zt), net.logit_scale, net.logit_bias)
        term = LossTerm("sigmoid_pair", total, img.shape[0])
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={
            "t": float(net.logit_scale.detach().exp()), "b": float(net.logit_bias.detach())}))


class InfoNCEObjective(Objective):
    """NNx-today comparator: the same two towers through NNx's nt_xent_loss (learnable temperature tensor)."""

    def __call__(self, ctx):
        net = ctx.model.net; net.train()
        zi, zt = net(*ctx.batch[:2])
        loss = nt_xent_loss(zi, zt, temperature=net.logit_scale.exp().reciprocal())
        term = LossTerm("nt_xent", loss * zi.shape[0], zi.shape[0])
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value))
# --- method: end -------------------------------------------------------------------------------------------


class Pairs(Dataset):  # (image-view, text-view) of the same latent, re-noised every epoch
    def __init__(self, lat):
        self.lat = lat

    def __len__(self):
        return len(self.lat)

    def __getitem__(self, i):
        return self.lat[i] + 0.1 * torch.randn(8), self.lat[i] + 0.1 * torch.randn(8)


def retrieval_at_1(net, lat):
    with torch.no_grad():
        zi, zt = net(lat, lat)
        return float((F.normalize(zi, dim=-1) @ F.normalize(zt, dim=-1).T).argmax(1).eq(torch.arange(len(lat))).float().mean())


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, loader, epochs, lr=1e-2, accum=1, **kw):
    optim = NNOptimParams.builder().adam(max_lr=lr)
    optim = optim.accumulate_grad(accum) if accum > 1 else optim
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=optim.build(), save_phase_checkpoints=False), **kw)


if __name__ == "__main__":
    set_seed(0)
    lat = torch.randn(512, 8)
    loader = DataLoader(Pairs(lat), batch_size=128, shuffle=True)        # 4 steps / epoch
    print("== (b) NNx today: 300 steps, batch 128, retrieval@1 over the 512 pairs")
    for name, obj in (("SigLIP sigmoid", SigLIPObjective()), ("InfoNCE via nnx.nt_xent_loss", InfoNCEObjective())):
        torch.manual_seed(0)
        m = NNModel(module=TwoTower(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
        r0 = retrieval_at_1(m.net, lat)
        run = train(m, loader, 75, objective=obj)
        print(f"{name:<30} loss {run.idps[0].train_edp.loss:.3f}->{run.idps[-1].train_edp.loss:.3f}  retrieval@1 {r0:.3f}->"
              f"{retrieval_at_1(m.net, lat):.3f}  t={m.net.logit_scale.exp().item():.1f} b={m.net.logit_bias.item():.2f}")
        if name.startswith("SigLIP"):
            siglip = m
# --- driver: end -------------------------------------------------------------------------------------------

    print("== batch coupling: full-batch gradient vs two accumulated half-batches (what engine accumulation would compute)")
    net = siglip.net; img, txt = next(iter(DataLoader(Pairs(lat), batch_size=128)))
    net.zero_grad(); (sigmoid_pair_loss_sum(*net(img, txt), net.logit_scale, net.logit_bias) / 128).backward()
    g_full = torch.cat([p.grad.flatten() for p in net.parameters()]); net.zero_grad()
    for sl in (slice(0, 64), slice(64, 128)):
        (sigmoid_pair_loss_sum(*net(img[sl], txt[sl]), net.logit_scale, net.logit_bias) / 128).backward()
    g_acc = torch.cat([p.grad.flatten() for p in net.parameters()]); net.zero_grad()
    print(f"relative gradient difference |g_acc - g_full| / |g_full| = {((g_acc - g_full).norm() / g_full.norm()).item():.3f} "
          f"(0 for per-sample-decomposable losses such as the flow-matching or masked-diffusion terms)")
    try:
        train(NNModel(module=TwoTower(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)), loader, 1, accum=2, objective=SigLIPObjective())
    except ValueError as e:
        print(f"SigLIPObjective + accumulate_grad(2): REFUSED by check_accumulation: {e}")

    print("== GPU-efficiency evidence: objective form vs NNx's imperative contrastive step")
    run = train(NNModel(module=TwoTower(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=PrecisionPolicy("bf16"))),
                loader, 2, objective=SigLIPObjective())
    print(f"SigLIPObjective + bf16 autocast: ran, last loss {run.idps[-1].train_edp.loss:.3f}")
    enc = lambda prec=None: NNModel(module=nn.Linear(8, 32), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, precision=prec))
    for label, prec, acc in (("simclr_train_step_factory + bf16", PrecisionPolicy("bf16"), 1),
                             ("simclr_train_step_factory + accumulate_grad(2)", None, 2)):
        try:
            train(enc(prec), loader, 1, accum=acc, train_step_fn=simclr_train_step_factory(temperature=0.5))
            print(f"{label}: ran")
        except Exception as e:  # noqa: BLE001
            print(f"{label}: REFUSED {type(e).__name__}: {str(e)[:140]}")

    print("== numeric match vs the reference core (same embeddings, same scale/bias)")
    ref = load_ref("siglip")
    if ref is None:
        print("reference core not found; skipped")
    else:
        torch.manual_seed(2); a, b = torch.randn(64, 32), torch.randn(64, 32)
        crit = ref.SigmoidPairLoss()
        r = crit(a, b).item(); v = (sigmoid_pair_loss_sum(a, b, crit.logit_scale, crit.logit_bias) / 64).item()
        print(f"reference {r:.6f}  NNx {v:.6f}  |diff|={abs(r - v):.1e}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        batches = [b for b in DataLoader(Pairs(lat), batch_size=128)] * 15

        def nnx_k(k):
            torch.manual_seed(0); train(NNModel(module=TwoTower(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR)),
                                        batches[:k], 1, objective=SigLIPObjective())

        def raw_k(k):
            torch.manual_seed(0); fi, ft, crit = nn.Linear(8, 32), nn.Linear(8, 32), ref.SigmoidPairLoss()
            opt = torch.optim.Adam([*fi.parameters(), *ft.parameters(), *crit.parameters()], 1e-2)
            for i_, t_ in batches[:k]:
                loss = crit(fi(i_), ft(t_)); opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(10)), cpu_min(lambda: nnx_k(60)), cpu_min(lambda: raw_k(10)), cpu_min(lambda: raw_k(60))
        ps_n, ps_r = (n2 - n1) / 50, (r2 - r1) / 50
        print(f"train step (B=128, d=32): NNx objective {1e3 * ps_n:.3f} ms/step (+{n1 - 10 * ps_n:.2f} s fixed per train()) | "
              f"raw reference loop {1e3 * ps_r:.3f} ms/step | ratio {ps_n / ps_r:.2f}x")
