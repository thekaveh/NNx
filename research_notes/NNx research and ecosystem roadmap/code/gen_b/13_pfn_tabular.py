"""Method 13 -- prior-data fitted network (the TabPFN training objective), end to end in NNx @ 5235014f,
plus how a pretrained tabular in-context model (TabPFN / TabICL) would sit next to it as a baseline.

Replaces research core research/genrep/cores/pfn.py (sample_prior_dataset, PFN, pfn_step, raw loop).
Toy task: datasets drawn from a random-MLP structural prior; train a transformer to predict query labels from a
labelled context in ONE forward pass; evaluate in-context on fresh prior datasets and on out-of-prior
sklearn make_classification tasks against a logistic-regression baseline wrapped as an NNx PredictionResult.
TabPFN / TabICL are not run: neither package is installed and huggingface.co is unreachable (weights);
sklearn's LogisticRegression stands in behind the same fit/predict_proba contract.
"""
import contextlib, io, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNEvaluationDataPoint, Losses,
                 Objective, ObjectiveResult, LossTerm, ProbabilitySpec, prediction_from_logits, set_seed)
from nnx.calibration import negative_log_likelihood, reliability_bins, expected_calibration_error

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

N_ROWS, D, C = 128, 5, 2
def sample_prior_dataset(n, d, n_classes, g):                     # the core's prior, with an explicit generator
    W1, W2 = torch.randn(d, 16, generator=g) / d ** 0.5, torch.randn(16, 1, generator=g) / 4
    x = torch.randn(n, d, generator=g)
    logit = torch.tanh(x @ W1) @ W2 + 0.1 * torch.randn(n, 1, generator=g)
    edges = torch.quantile(logit, torch.linspace(0, 1, n_classes + 1)[1:-1])
    return x, torch.bucketize(logit.squeeze(1), edges)

class PriorBatches:
    """Fresh prior datasets every step (an NNx train_loader is any iterable); each batch also carries its random
    context size, so the objective stays a pure function of the batch."""
    def __init__(self, n_batches, batch_size, seed): self.n, self.bs, self.seed, self.epoch = n_batches, batch_size, seed, 0
    def __len__(self): return self.n
    def set_epoch(self, epoch): self.epoch = epoch   # NNx announces each epoch (nn_model.py:2677-2685): a resumed run redraws the same stream
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch); self.epoch += 1
        for _ in range(self.n):
            data = [sample_prior_dataset(N_ROWS, D, C, g) for _ in range(self.bs)]
            nc = int(torch.randint(16, N_ROWS - 16, (1,), generator=g))
            yield torch.stack([a for a, _ in data]), torch.stack([b for _, b in data]), nc

# ============================ model (core code; not in NNx yet) ============================
class PFN(nn.Module):
    """# not in NNx yet: no in-context (context/query) tabular transformer in Nets; TransformerNN is a causal
    token LM (transformer_layers.py) and cannot take a context-only attention mask."""
    def __init__(self, d_in=D, n_classes=C, d=64, layers=3):
        super().__init__()
        self.x_enc, self.y_enc = nn.Linear(d_in, d), nn.Embedding(n_classes, d)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True), layers)
        self.head = nn.Linear(d, n_classes)
    def forward(self, x_ctx, y_ctx, x_qry):
        tokens = torch.cat([self.x_enc(x_ctx) + self.y_enc(y_ctx), self.x_enc(x_qry)], 1)
        Nc, N = x_ctx.shape[1], tokens.shape[1]
        mask = torch.ones(N, N, dtype=torch.bool); mask[:, :Nc] = False
        return self.head(self.tf(tokens, mask=mask)[:, Nc:])

# ============================ NNx today ============================
class PFNObjective(Objective):
    """# not in NNx yet: a prior-sampling / in-context objective. Denominator = query rows, so an accumulated
    window of batches with different context sizes weighs every query row equally."""
    def __call__(self, ctx):
        x, y, nc = ctx.batch
        logits = ctx.full_precision(ctx.model.net(x[:, :nc], y[:, :nc], x[:, nc:]))
        ce = F.cross_entropy(logits.reshape(-1, C), y[:, nc:].reshape(-1), reduction="sum")
        return ObjectiveResult(terms=[LossTerm("query_ce", ce, denominator=y[:, nc:].numel())])

g_val = torch.Generator().manual_seed(99)
VAL = [sample_prior_dataset(256, D, C, g_val) for _ in range(32)]
def icl_eval(ctx):                                                 # in-context accuracy on fresh prior datasets
    x = torch.stack([a for a, _ in VAL]); y = torch.stack([b for _, b in VAL])
    logits = ctx.model.net(x[:, :200], y[:, :200], x[:, 200:])
    ce = float(F.cross_entropy(logits.reshape(-1, C), y[:, 200:].reshape(-1)))
    return NNEvaluationDataPoint(loss=ce, metrics={"icl_acc": float((logits.argmax(-1) == y[:, 200:]).float().mean())})

set_seed(0)
pfn = NNModel(module=PFN(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
run = quiet(pfn.train, params=NNTrainParams(n_epochs=12, seed=0, overwrite_existing=True, train_loader=PriorBatches(50, 16, seed=1),
                                            val_loader=[None], optim=NNOptimParams.builder().adamw(max_lr=3e-4).accumulate_grad(1).build()),
            objective=PFNObjective(), eval_step_fn=icl_eval)
acc = [i.val_edp.metrics["icl_acc"] for i in run.idps if i.val_edp is not None]
print(f"[PFN/NNx] 600 steps; in-context acc on 32 fresh prior datasets (200 ctx rows) epoch1={acc[0]:.3f} last={acc[-1]:.3f}; "
      f"last train loss={run.idps[-1].train_edp.loss:.3f}")

# Out-of-prior tasks: PFN in-context vs a fitted baseline; both served as NNx PredictionResults with stable row ids,
# so NNx's calibration metrics score them identically. (P-FM-ADAPTERS would make TabICL/TabPFN produce these.)
LABELS = ("neg", "pos"); spec = ProbabilitySpec("categorical", labels=LABELS)
def baseline_prediction(estimator, X_ctx, y_ctx, X_qry, row_ids):
    """# not in NNx yet: sklearn-API foundation-model adapter. Any fit/predict_proba estimator -> PredictionResult."""
    p = estimator.fit(X_ctx, y_ctx).predict_proba(X_qry)
    return prediction_from_logits(np.log(np.clip(p, 1e-12, 1.0)), spec, sample_ids=row_ids)
res = {"pfn": [], "logreg": []}; P = {"pfn": [], "logreg": []}; T = []
pfn.net.eval()
for t in range(20):
    X, y = make_classification(n_samples=256, n_features=D, n_informative=3, n_redundant=0, flip_y=0.05, class_sep=1.0, random_state=t)
    X = (X - X[:200].mean(0)) / X[:200].std(0); ids = np.arange(200, 256) + 1000 * t
    with torch.no_grad():
        logits = pfn.net(torch.tensor(X[None, :200], dtype=torch.float32), torch.tensor(y[None, :200]), torch.tensor(X[None, 200:], dtype=torch.float32))[0]
    preds = {"pfn": prediction_from_logits(logits.numpy(), spec, sample_ids=ids),
             "logreg": baseline_prediction(LogisticRegression(max_iter=1000), X[:200], y[:200], X[200:], ids)}
    for k, pr in preds.items():
        res[k].append(float((pr.decoded == y[200:]).mean())); P[k].append(pr.probabilities)
    T.append(y[200:])
T = np.concatenate(T)
for k in res:
    p = np.concatenate(P[k]).astype(np.float64); p /= p.sum(1, keepdims=True)
    print(f"[out-of-prior, 20 make_classification tasks] {k:6s}: acc={np.mean(res[k]):.3f}  NLL={negative_log_likelihood(p, T):.3f}  "
          f"ECE={expected_calibration_error(reliability_bins(p, T, n_bins=10)):.3f}")

# ============================ raw reference loop (core pfn_step, same prior stream) ============================
torch.manual_seed(0); ref = PFN(); o = torch.optim.AdamW(ref.parameters(), 3e-4)
pb = PriorBatches(50, 16, seed=1)
for ep in range(12):
    for x, y, nc in pb:
        logits = ref(x[:, :nc], y[:, :nc], x[:, nc:])
        loss = F.cross_entropy(logits.reshape(-1, C), y[:, nc:].reshape(-1)); o.zero_grad(); loss.backward(); o.step()
ref.eval()
with torch.no_grad():
    x = torch.stack([a for a, _ in VAL]); y = torch.stack([b for _, b in VAL])
    print(f"[PFN/raw ref] in-context acc on the same 32 prior datasets={float((ref(x[:, :200], y[:, :200], x[:, 200:]).argmax(-1) == y[:, 200:]).float().mean()):.3f}")

# ============================ efficiency (min of 5; marginal per step within one epoch) ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best

def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m

g = torch.Generator().manual_seed(5); batches = []
for _ in range(24):
    data = [sample_prior_dataset(N_ROWS, D, C, g) for _ in range(16)]
    batches.append((torch.stack([a for a, _ in data]), torch.stack([b for _, b in data]), 64))
def nnx_make(k):
    def go():
        m = NNModel(module=PFN(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
        quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k],
                                            optim=NNOptimParams.builder().adamw(max_lr=3e-4).build()), objective=PFNObjective())
    return go
def raw_make(k):
    def go():
        net = PFN(); o = torch.optim.AdamW(net.parameters(), 3e-4)
        for x, y, nc in batches[:k]:
            loss = F.cross_entropy(net(x[:, :nc], y[:, :nc], x[:, nc:]).reshape(-1, C), y[:, nc:].reshape(-1)); o.zero_grad(); loss.backward(); o.step()
    return go
(m, fx), (rm, rf) = per_step(nnx_make, 4, 24), per_step(raw_make, 4, 24)
print(f"[bench PFN b16 x 128 rows] NNx objective: {1e3 * m:.2f} ms/step marginal, {1e3 * fx:.0f} ms fixed per train() | raw loop: {1e3 * rm:.2f} ms/step "
      f"| ratio {m / rm:.2f}x | amortized over 24 steps: NNx {1e3 * (m + fx / 24):.2f} vs raw {1e3 * (rm + rf / 24):.2f} ms/step")
