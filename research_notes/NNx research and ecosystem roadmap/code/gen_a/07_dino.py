"""07 - DINOv2/DINOv3 losses in NNx: DINO self-distillation (centering + sharpening, EMA teacher), KoLeo, Gram anchoring.

Research code replaced: research_generative_representation_science.md, Q2 block 7 (tested core: genrep/cores/dino.py):
DINOLoss and KoLeo condensed from facebookresearch/dinov2 (Apache-2.0); GramLoss from dinov3 (custom DINOv3 licence).
Written here from the papers' definitions (Caron et al. 2021; Oquab et al. 2023; Simeoni et al. 2025):
  teacher probs   P_t = softmax((g_t(x) - c) / tau_t), center c <- m c + (1 - m) mean_batch g_t(x)
  DINO loss       sum over view pairs v != v' of mean_rows CE(P_t(x_v'), softmax(g_s(x_v) / tau_s))
  KoLeo           -mean_i log min_{j != i} ||f_i - f_j||  on L2-normalised features
  Gram anchoring  || relu(S S^T) - relu(G G^T) ||^2 / numel, S/G = L2-normalised student / Gram-teacher patch tokens
Backbone: NNx ViTNN (8x8 digits, 2x2 patches); teacher = nnx.build_target_encoder + nnx.update_ema.
"""
import contextlib, importlib.util, io, itertools, math, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveContext,
                 ObjectiveResult, LossTerm, NNEvaluationDataPoint, ComponentSpec, ViTNN, build_target_encoder,
                 update_ema, set_seed)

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
def dino_ce(student_logits, teacher_probs, student_temp):  # not in NNx yet (P-SSL-LOSSES): DINO/KoLeo/Gram losses
    return -(teacher_probs * F.log_softmax(student_logits / student_temp, dim=-1)).sum(-1)


def koleo(features, eps=1e-8):                                   # Kozachenko-Leonenko entropy surrogate, per row
    f = F.normalize(features.float(), dim=-1, eps=eps)
    sim = f @ f.T
    sim.fill_diagonal_(-2.0)                                     # never your own neighbour
    nn_dist = F.pairwise_distance(f, f[sim.argmax(1)], eps=eps)
    return -torch.log(nn_dist + eps)


def gram_sq_error(student_patches, gram_patches):               # (B, N, D) each; summed squared error and count
    s = F.normalize(student_patches.float(), dim=-1); g = F.normalize(gram_patches.float(), dim=-1)
    diff = (s @ s.transpose(1, 2)).clamp_min(0) - (g @ g.transpose(1, 2)).clamp_min(0)
    return diff.pow(2).sum(), diff.numel()


class DINOHead(nn.Module):  # not in NNx yet: DINO projection head (MLP -> L2 bottleneck -> unit-norm prototypes)
    def __init__(self, d_in=32, hidden=64, bottleneck=32, k=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        self.prototypes = nn.Parameter(torch.randn(k, bottleneck) * 0.02)

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=-1) @ F.normalize(self.prototypes, dim=-1).T


class DINONet(nn.Module):
    """model.net = NNx ViTNN backbone + DINO head. forward -> (prototype logits, CLS feature, patch tokens)."""

    def __init__(self, k=64):
        super().__init__()
        self.backbone = ViTNN(image_size=8, patch_size=2, in_channels=1, d_model=32, n_layers=2, n_heads=2)
        self.head = DINOHead(k=k)

    def forward(self, x):
        tok = self.backbone(x)
        return self.head(tok[:, 0]), tok[:, 0], tok[:, 1:]


class DINOObjective(Objective):
    """DINO(v2/v3) self-distillation as an NNx objective. Batches are (views (B, 2, C, H, W), labels-ignored).
    LossTerms: "dino" (sum over rows and the two cross-view pairs / rows), "koleo" (weight koleo_weight; a
    nearest-neighbour statistic of the microbatch) and, after gram_start updates, "gram" (DINOv3 anchoring to a
    frozen snapshot of the EMA teacher). after_update: EMA teacher with a cosine momentum schedule (nnx.update_ema)
    and the center from the whole window's teacher logits. Component state: teacher, Gram teacher, center, counter."""

    def __init__(self, teacher, *, total_updates, k=64, student_temp=0.1, teacher_temp=0.04, center_momentum=0.9,
                 ema=(0.996, 1.0), koleo_weight=0.1, gram_weight=1.0, gram_start=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        self.teacher, self.total = teacher, int(total_updates)
        self.st, self.tt, self.cm, self.ema = student_temp, teacher_temp, center_momentum, ema
        self.kw, self.gw, self.gram_start = koleo_weight, gram_weight, gram_start
        self.center = torch.zeros(1, k)
        self.updates, self.gram_teacher, self._online = 0, None, None
        self._sum, self._rows = torch.zeros(1, k), 0

    def check_run(self, model, *, optimizers, callbacks):
        ids = {id(p) for p in model.net.parameters()}
        owned = {id(p) for o in optimizers.values() for g in o.param_groups for p in g["params"]}
        if any(id(p) in ids or id(p) in owned for p in self.teacher.parameters()):
            raise ValueError("the DINO teacher must live outside model.net and not be optimizer-owned")
        self.teacher.requires_grad_(False)

    def momentum(self):  # not in NNx yet (P-EMA): update_ema / JEPAObjective take a fixed momentum, no schedule
        return self.ema[1] - (self.ema[1] - self.ema[0]) * (math.cos(math.pi * self.updates / self.total) + 1) / 2

    def __call__(self, ctx):
        model = ctx.model; model.net.train(); self.teacher.eval(); self._online = model.net
        views = ctx.batch[0].to(model.device)                       # (B, 2, C, H, W)
        B = views.shape[0]
        x = views.transpose(0, 1).reshape(2 * B, *views.shape[2:])
        s_logits, s_cls, s_patch = model.net(x)
        s_logits = ctx.full_precision(s_logits)
        with torch.no_grad():
            t_logits, _, t_patch = self.teacher(x)
            t_logits = t_logits.float()
            t_probs = F.softmax((t_logits - self.center) / self.tt, dim=-1)
            self._sum += t_logits.sum(0, keepdim=True); self._rows += t_logits.shape[0]
        s1, s2 = s_logits.chunk(2); p1, p2 = t_probs.chunk(2)
        dino_sum = dino_ce(s1, p2, self.st).sum() + dino_ce(s2, p1, self.st).sum()   # cross-view pairs only
        terms = [LossTerm("dino", dino_sum, B), LossTerm("koleo", koleo(s_cls[:B]).sum(), B, weight=self.kw)]
        if self.gram_teacher is not None:
            with torch.no_grad():
                g_patch = self.gram_teacher(x)[2]
            num, cnt = gram_sq_error(s_patch, g_patch)
            terms.append(LossTerm("gram", num, cnt, weight=self.gw))
        res = ObjectiveResult(tuple(terms))
        return ObjectiveResult(res.terms, NNEvaluationDataPoint(loss=res.loss(), metrics={t.name: t.value for t in terms}))

    def after_update(self, events):
        update_ema(self._online, self.teacher, self.momentum())                     # P-EMA candidate
        batch_mean = self._sum / max(self._rows, 1)
        self.center.mul_(self.cm).add_(batch_mean, alpha=1 - self.cm)
        self._sum.zero_(); self._rows = 0
        self.updates += 1
        if self.gram_start is not None and self.updates == self.gram_start:        # DINOv3: snapshot a Gram teacher
            self.gram_teacher = build_target_encoder(self.teacher).eval()

    def component_spec(self):
        return ComponentSpec("dino.objective", version=1)

    def component_state(self):
        return {"teacher": dict(self.teacher.state_dict()), "center": self.center.clone(), "updates": self.updates,
                "gram_teacher": None if self.gram_teacher is None else dict(self.gram_teacher.state_dict())}

    def check_component_state(self, state, *, version):
        return [] if set(state.get("teacher", {})) == set(self.teacher.state_dict()) else ["DINO teacher mismatch"]

    def load_component_state(self, state, *, version):
        self.teacher.load_state_dict(state["teacher"]); self.center = state["center"].clone(); self.updates = state["updates"]
        if state["gram_teacher"] is not None:
            self.gram_teacher = build_target_encoder(self.teacher); self.gram_teacher.load_state_dict(state["gram_teacher"])
# --- method: end -------------------------------------------------------------------------------------------


class TwoViews(Dataset):  # 2 global views: random +-1 px shift, intensity scale, Gaussian noise
    def __init__(self, imgs):
        self.imgs = imgs

    def __len__(self):
        return len(self.imgs)

    def view(self, x):
        dx, dy = torch.randint(-1, 2, (2,)).tolist()
        return (torch.roll(x, shifts=(dy, dx), dims=(1, 2)) * (0.8 + 0.4 * torch.rand(1)) + 0.1 * torch.randn_like(x))

    def __getitem__(self, i):
        return torch.stack([self.view(self.imgs[i]), self.view(self.imgs[i])]), 0


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, objective, loader, epochs, lr=3e-3):
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=NNOptimParams.builder().adamw(max_lr=lr, weight_decay=0.04).build(),
                                                   save_phase_checkpoints=False), objective=objective)


if __name__ == "__main__":
    set_seed(0)
    d = load_digits()
    imgs = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1) / 16.0
    labels = torch.tensor(d.target)
    tr, te = slice(0, 1500), slice(1500, None)
    loader = DataLoader(TwoViews(imgs[tr]), batch_size=125, shuffle=True)      # 12 updates / epoch

    def probe(net):
        net.eval()
        with torch.no_grad():
            f = net(imgs)[1].numpy()                                            # CLS feature
        return LogisticRegression(max_iter=3000).fit(f[tr], labels[tr]).score(f[te], labels[te])

    torch.manual_seed(0)
    m = NNModel(module=DINONet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    print(f"linear probe on CLS, random-init ViTNN: {probe(m.net):.3f}")
    epochs = 60; total = epochs * len(loader)
    teacher = build_target_encoder(m.net)
    # EMA (0.95 -> 0.995): DINO's 0.996 -> 1 is tuned for ~1e5 updates; its time constant would be a third of this run
    obj = DINOObjective(teacher, total_updates=total, gram_start=total // 2, ema=(0.95, 0.995))
    print(f"== (b) NNx today: DINO + KoLeo, Gram anchoring from update {total // 2}; {total} updates, batch 125 x 2 views")
    run = train(m, obj, loader, epochs)
    r = [i.train_edp.metrics for i in run.idps]
    ent = lambda p: float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean())
    with torch.no_grad():
        tp = F.softmax((teacher(imgs[te])[0] - obj.center) / 0.04, -1)
    dmin = min(range(len(r)), key=lambda i: r[i]['dino'])
    print(f"dino {r[0]['dino']:.3f}->min {r[dmin]['dino']:.3f} (update {dmin})->{r[-1]['dino']:.3f}  koleo {r[0]['koleo']:.3f}->{r[-1]['koleo']:.3f}  "
          f"gram (after start) {r[total // 2]['gram']:.4f}->{r[-1]['gram']:.4f}; final EMA momentum {obj.momentum():.4f}")
    print(f"teacher output: mean row entropy {ent(tp):.2f} nats (log K = {math.log(64):.2f}); prototypes used by argmax "
          f"{int(tp.argmax(1).unique().numel())}/64 (near-uniform teacher at the end: DINO's uniform-collapse mode at toy scale)")
    print(f"linear probe on CLS: student {probe(m.net):.3f}, EMA teacher {probe(teacher):.3f}")
# --- driver: end -------------------------------------------------------------------------------------------

    print("== numeric match vs the reference core (same inputs)")
    ref = load_ref("dino")
    if ref is None:
        print("reference core not found; skipped")
    else:
        torch.manual_seed(1)
        s_list = [torch.randn(32, 64), torch.randn(32, 64)]; t_logits = torch.randn(64, 64)
        rl = ref.DINOLoss(64); rl.center.copy_(0.1 * torch.randn(1, 64))
        t_probs = list(rl.softmax_center_teacher(t_logits, 0.04).chunk(2))
        mine_p = list(F.softmax((t_logits - rl.center) / 0.04, -1).chunk(2))
        a = rl(s_list, t_probs).item()
        b = sum(dino_ce(s, p, 0.1).mean() for s, p in itertools.product(s_list, mine_p)).item()
        f = torch.randn(32, 16); pa, pb = torch.randn(2, 9, 8), torch.randn(2, 9, 8)
        num, cnt = gram_sq_error(pa, pb)
        print(f"DINO CE (ref's all-pairs layout): ref {a:.6f} NNx {b:.6f} |diff|={abs(a - b):.1e}; "
              f"KoLeo ref {ref.koleo_loss(f).item():.6f} NNx {koleo(f).mean().item():.6f}; "
              f"Gram ref {ref.gram_loss(pa, pb).item():.6f} NNx {(num / cnt).item():.6f}")
        c_ref = rl.center.clone(); rl.update_center(t_logits)
        c_mine = c_ref * 0.9 + 0.1 * t_logits.mean(0, keepdim=True)
        print(f"center EMA update: max |diff| {(rl.center - c_mine).abs().max().item():.1e}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        batches = [b for b in DataLoader(TwoViews(imgs[tr]), batch_size=125)][:12]
        batches = (batches * 3)[:30]

        def nnx_k(k):
            torch.manual_seed(0); mm = NNModel(module=DINONet(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
            train(mm, DINOObjective(build_target_encoder(mm.net), total_updates=k), batches[:k], 1)

        def raw_k(k):
            torch.manual_seed(0); net = DINONet(); tea = build_target_encoder(net); lf = ref.DINOLoss(64)
            opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.04)
            for i, (v, _) in enumerate(batches[:k]):
                B = v.shape[0]; x = v.transpose(0, 1).reshape(2 * B, 1, 8, 8)
                sl, sc, _ = net(x)
                with torch.no_grad():
                    tl_ = tea(x)[0]
                tp_ = lf.softmax_center_teacher(tl_, 0.04).chunk(2)
                s1, s2 = sl.chunk(2)
                loss = lf([s1], [tp_[1]]) + lf([s2], [tp_[0]]) + 0.1 * ref.koleo_loss(sc[:B])
                opt.zero_grad(); loss.backward(); opt.step(); lf.update_center(tl_)
                mom = 1.0 - 0.004 * (math.cos(math.pi * i / k) + 1) / 2
                with torch.no_grad():
                    for pt, ps in zip(tea.parameters(), net.parameters()):
                        pt.mul_(mom).add_(ps, alpha=1 - mom)

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(30)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(30))
        ps_n, ps_r = (n2 - n1) / 25, (r2 - r1) / 25
        print(f"train step (125 x 2 views, ViTNN d=32, DINO+KoLeo+EMA, no Gram): NNx objective {1e3 * ps_n:.2f} ms/step "
              f"(+{n1 - 5 * ps_n:.2f} s fixed per train()) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
