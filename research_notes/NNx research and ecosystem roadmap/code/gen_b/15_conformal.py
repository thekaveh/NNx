"""Method 15 -- conformal prediction and risk control on an NNx-trained classifier, wired into NNx's calibration,
abstention and decisions modules (NNx @ 5235014f).

Replaces research core research/genrep/cores/conformal.py (conformal_quantile, LAC/APS scores, split conformal,
CQR, get_lhat) and its synthetic-logit demo with real NNx models:
  * a 6-class NNx classifier -> temperature scaling (nnx.calibration) -> split conformal LAC / APS / RAPS / Mondrian sets
  * conformal risk control (CRC) -> a guaranteed nnx.abstention.AbstentionPolicy threshold
  * conformal sets and the same threshold on nnx.decisions ChoiceResults (FixedHeadProvider)
  * an NNx quantile-regression model -> CQR intervals
The conformal math itself is not in NNx yet (P-CONFORMAL); it is plain NumPy below, marked as such.
"""
import contextlib, io, json, math, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_classification
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, TaskSpec,
                 Objective, ObjectiveResult, LossTerm, set_seed)
from nnx.data_splits import plan_split
from nnx.calibration import fit_temperature
from nnx.abstention import AbstentionPolicy, select_threshold, decide
from nnx.decisions import Choice, FixedHeadProvider

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

ALPHA = 0.1
LABELS = tuple(f"c{i}" for i in range(6))
# ============================ data, split manifest, NNx classifier ============================
X, y = make_classification(n_samples=8000, n_features=10, n_informative=6, n_redundant=0, n_classes=6, n_clusters_per_class=1,
                           flip_y=0.08, class_sep=0.9, weights=[0.3, 0.25, 0.2, 0.12, 0.08, 0.05], random_state=0)
X = X.astype(np.float32); ids = np.arange(len(y))
outer = plan_split(ids.tolist(), strategy="stratified", labels=y.tolist(), proportions=(0.5, 0.25, 0.25), seed=0)
inner = plan_split(list(outer.validation), strategy="stratified", labels=y[list(outer.validation)].tolist(), proportions=(0.4, 0.6, 0.0), seed=1)
# not in NNx yet: plan_split has three roles (train/validation/test: data_splits.py:76, SplitIndices data_splits.py:154-161); conformal needs a 4th
# (temperature-calibration vs conformal-calibration), so the validation role is split again.
S = {"train": np.array(outer.train), "temp_calib": np.array(inner.train), "conformal": np.array(inner.validation), "test": np.array(outer.test)}
SPLIT_IDS = {k: f"{k}@{(outer if k in ('train', 'test') else inner).digest()[7:19]}" for k in S}
print("[splits]", {k: len(v) for k, v in S.items()}, "ids:", SPLIT_IDS)

set_seed(0)
m = NNModel(net_params=NNParams(input_dim=10, output_dim=6, hidden_dims=[64, 64], dropout_prob=0.0, activation=Activations.RELU),
            params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(6, labels=LABELS)))
tr = DataLoader(TensorDataset(torch.tensor(X[S["train"]]), torch.tensor(y[S["train"]])), batch_size=64, shuffle=True)
run = quiet(m.train, params=NNTrainParams(n_epochs=15, seed=0, overwrite_existing=True, train_loader=tr,
                                          optim=NNOptimParams.builder().adamw(max_lr=3e-3, weight_decay=1e-4).build()))
MODEL_ID = f"{run.id}:LAST"
logits = {k: m.predict(torch.tensor(X[v])).logits for k, v in S.items()}
print(f"[NNx classifier] test acc={float((logits['test'].argmax(1) == y[S['test']]).mean()):.3f}")

# ============================ temperature scaling (NNx today) ============================
fit = fit_temperature(logits["temp_calib"], y[S["temp_calib"]], labels=LABELS, model_id=MODEL_ID, split_id=SPLIT_IDS["temp_calib"],
                      train_split_id=SPLIT_IDS["train"], test_split_id=SPLIT_IDS["test"])
cal = fit.require()
cp = {k: cal.transform(logits[k], labels=LABELS, model_id=MODEL_ID, sample_ids=S[k]) for k in ("conformal", "test")}
P = {k: cp[k].calibrated_probabilities for k in cp}; Y = {k: y[S[k]] for k in cp}
print(f"[nnx.calibration] T={cal.temperature:.3f} calibrator {cal.id[:19]}... fitted on {cal.split_id}")

# ============================ split conformal sets (not in NNx yet: P-CONFORMAL; NumPy) ============================
def conformal_quantile(scores, alpha):                     # ceil((n+1)(1-alpha))/n "higher" quantile (core)
    n = len(scores); level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else np.quantile(scores, level, method="higher")

def lac_scores(p): return 1.0 - p                          # (N, C) score of every candidate label
def aps_scores(p, u, lam=0.0, k_reg=0):                    # randomized APS; lam > 0 gives RAPS (Angelopoulos et al. 2021)
    order = np.argsort(-p, axis=1); sp = np.take_along_axis(p, order, 1)
    s_sorted = np.cumsum(sp, 1) - u[:, None] * sp + lam * np.maximum(np.arange(1, p.shape[1] + 1) - k_reg, 0)[None]
    s = np.empty_like(p); np.put_along_axis(s, order, s_sorted, 1); return s

rng = np.random.default_rng(0); U = {k: rng.random(len(Y[k])) for k in Y}
SCORES = {"LAC": lambda k: lac_scores(P[k]), "APS": lambda k: aps_scores(P[k], U[k]), "RAPS": lambda k: aps_scores(P[k], U[k], 0.02, 2)}
rows = lambda k: np.arange(len(Y[k]))
results = {}
for name, sc in SCORES.items():
    s_cal, s_te = sc("conformal"), sc("test")
    q = conformal_quantile(s_cal[rows("conformal"), Y["conformal"]], ALPHA)
    sets = s_te <= q
    cov_c = [sets[Y["test"] == c, c].mean() for c in range(6)]
    results[name] = (q, sets)
    print(f"[{name:4s}] qhat={q:.4f} test coverage={sets[rows('test'), Y['test']].mean():.3f} (target {1 - ALPHA}) "
          f"avg size={sets.sum(1).mean():.2f} empty={int((sets.sum(1) == 0).sum())} worst-class coverage={min(cov_c):.3f}")
# Mondrian (class-conditional) LAC: one quantile per label
s_cal = lac_scores(P["conformal"]); qc = np.array([conformal_quantile(s_cal[Y["conformal"] == c, c], ALPHA) for c in range(6)])
msets = lac_scores(P["test"]) <= qc[None]
print(f"[Mondrian LAC] per-class qhat={np.round(qc, 3).tolist()} test coverage={msets[rows('test'), Y['test']].mean():.3f} "
      f"avg size={msets.sum(1).mean():.2f} worst-class coverage={min(msets[Y['test'] == c, c].mean() for c in range(6)):.3f}")

# Validity over 300 random re-partitions of (conformal U test): mean coverage must sit in [1-a, 1-a+1/(n+1)]
pool_p = np.concatenate([P["conformal"], P["test"]]); pool_y = np.concatenate([Y["conformal"], Y["test"]]); n_cal = len(Y["conformal"])
covs = []
for r in range(300):
    perm = np.random.default_rng(r).permutation(len(pool_y)); a, b = perm[:n_cal], perm[n_cal:]
    q = conformal_quantile(1 - pool_p[a, pool_y[a]], ALPHA); covs.append(float((1 - pool_p[b, pool_y[b]] <= q).mean()))
print(f"[LAC validity, 300 re-splits] mean coverage={np.mean(covs):.4f} sd={np.std(covs):.4f}; theory [{1 - ALPHA:.4f}, {1 - ALPHA + 1 / (n_cal + 1):.4f}]")

# The proposed artifact, hand-rolled today (calibration's conventions: model id, calibrator id, split ids, format tag)
artifact = {"format": "nnx.conformal/1 (PROPOSED)", "kind": "classification_sets", "score": "lac", "alpha": ALPHA,
            "qhat": float(results["LAC"][0]), "n_calibration": n_cal, "labels": list(LABELS), "model_id": MODEL_ID,
            "input_field": "calibrated_probabilities", "calibrator_id": cal.id, "split": {"conformal": SPLIT_IDS["conformal"],
            "train": SPLIT_IDS["train"], "test": SPLIT_IDS["test"], "temperature": SPLIT_IDS["temp_calib"], "disjointness": "unverified"}}
print(f"[artifact today] {len(json.dumps(artifact))} bytes of hand-rolled JSON; keys={sorted(artifact)}")

# ===== abstention: (a) LAC singleton policy, (b) CRC-guaranteed threshold (# not in NNx yet: POLICY_KINDS has no set-size kind, abstention.py:119; ThresholdSelection basis is 'empirical' only, abstention.py:1198, 1219-1220) =====
q_lac = results["LAC"][0]
pol = AbstentionPolicy(kind="max_probability", threshold=float(1 - q_lac), labels=LABELS, model_id=MODEL_ID,
                       tuning_split_id=SPLIT_IDS["conformal"], input_field="calibrated_probabilities", calibrator_id=cal.id)
res = pol.apply(cp["test"]); rep = res.report(Y["test"])
sizes = results["LAC"][1].sum(1); single = sizes == 1
print(f"[abstention (a)] LAC qhat={q_lac:.3f}: max_probability >= 1-qhat accepts exactly the NON-EMPTY sets "
      f"(identical on all test rows: {np.array_equal(res.accepted, sizes >= 1)}), coverage={rep.coverage:.3f}. Abstaining unless the set is a "
      f"singleton would need p1 >= 1-qhat > p2, which no POLICY_KINDS member expresses once qhat >= 0.5 "
      f"({int((res.accepted != single).sum())} rows differ); computed by hand it gives coverage={single.mean():.3f} "
      f"selective risk={float((results['LAC'][1].argmax(1) != Y['test'])[single].mean()):.3f}")

def crc_lambda(losses, lambdas, alpha, B=1.0):
    """Conformal risk control for a loss NON-INCREASING in lambda (lambdas ascending): smallest lambda whose
    inflated risk (n/(n+1)) R_hat + B/(n+1) is <= alpha (Angelopoulos et al. 2022, Thm 1)."""
    n = losses.shape[0]; ok = (n / (n + 1)) * losses.mean(0) + B / (n + 1) <= alpha
    return lambdas[np.argmax(ok)] if ok.any() else np.inf

def get_lhat(calib_loss_table, lambdas, alpha, B=1):         # official conformal-risk get_lhat (core), loss ascending
    n = calib_loss_table.shape[0]; rhat = calib_loss_table.mean(axis=0)
    return lambdas[max(np.argmax(((n / (n + 1)) * rhat + B / (n + 1)) >= alpha) - 1, 0)]

A_CRC = 0.05; lam = np.linspace(0, 1, 1001)
pmax_c, wrong_c = P["conformal"].max(1), P["conformal"].argmax(1) != Y["conformal"]
L = ((pmax_c[:, None] >= lam[None]) & wrong_c[:, None]).astype(float)       # 1{accepted and wrong}: non-increasing in lambda
lh = crc_lambda(L, lam, A_CRC)
print(f"[CRC] lambda_hat={lh:.3f} (official get_lhat on the reversed grid: {get_lhat(L[:, ::-1], lam[::-1], A_CRC):.3f})")
pol_crc = AbstentionPolicy(kind="max_probability", threshold=float(lh), labels=LABELS, model_id=MODEL_ID,
                           tuning_split_id=SPLIT_IDS["conformal"], input_field="calibrated_probabilities", calibrator_id=cal.id)
rc = pol_crc.apply(cp["test"]).report(Y["test"])
joint = rc.incorrect / rc.total
emp = select_threshold(cp["conformal"], Y["conformal"], kind="max_probability", risk_ceiling=0.1, split_id=SPLIT_IDS["conformal"],
                       test_split_id=SPLIT_IDS["test"], input_field="calibrated_probabilities").require()
re_ = emp.apply(cp["test"]).report(Y["test"])
print(f"[abstention (b)] CRC policy: test P(accepted & wrong)={joint:.3f} (guarantee <= {A_CRC}) coverage={rc.coverage:.3f} selective risk={rc.risk:.3f}\n"
      f"                 select_threshold(empirical, selective-risk ceiling 0.1): threshold={emp.threshold:.3f} coverage={re_.coverage:.3f} "
      f"selective risk={re_.risk:.3f} P(accepted & wrong)={re_.incorrect / re_.total:.3f}")
jr = []
pool_pm, pool_w = pool_p.max(1), pool_p.argmax(1) != pool_y
for r in range(300):
    perm = np.random.default_rng(1000 + r).permutation(len(pool_y)); a, b = perm[:n_cal], perm[n_cal:]
    l_ = crc_lambda(((pool_pm[a, None] >= lam[None]) & pool_w[a, None]).astype(float), lam, A_CRC)
    jr.append(float(((pool_pm[b] >= l_) & pool_w[b]).mean()))
print(f"[CRC validity, 300 re-splits] mean test P(accepted & wrong)={np.mean(jr):.4f} (<= {A_CRC}); sd={np.std(jr):.4f}")
# Reference CRC from the core: false-negative rate of the set {k : p_k >= 1 - lambda}
Lf = np.stack([1.0 - (P["conformal"][rows("conformal"), Y["conformal"]] >= 1 - l) for l in lam], 1)
lhf = get_lhat(Lf[:, ::-1], lam[::-1], ALPHA)                                  # FNR falls as lambda grows: reverse, as the core does
print(f"[CRC FNR (core recipe)] lambda_hat={lhf:.3f} (crc_lambda: {crc_lambda(Lf, lam, ALPHA):.3f}; LAC qhat {q_lac:.3f}) "
      f"test FNR={1 - (P['test'][rows('test'), Y['test']] >= 1 - lhf).mean():.3f} (target <= {ALPHA})")

# ============================ decisions: conformal sets on ChoiceResults ============================
OPTS = tuple((f"opt-{l}", f"class {l}") for l in LABELS)
prov = FixedHeadProvider(m, option_map={f"opt-{l}": l for l in LABELS})
q = Choice("Which class is this row?", OPTS)
def raw_p(lg): z = lg - lg.max(1, keepdims=True); e = np.exp(z.astype(np.float64)); return e / e.sum(1, keepdims=True)
q_raw = conformal_quantile(1 - raw_p(logits["conformal"])[rows("conformal"), Y["conformal"]], ALPHA)   # decide() reads RAW probabilities
pol_raw = AbstentionPolicy(kind="max_probability", threshold=float(1 - q_raw), labels=tuple(o for o, _ in OPTS), model_id=MODEL_ID,
                           tuning_split_id=SPLIT_IDS["conformal"])
answers = prov.decide(q, torch.tensor(X[S["test"]]))
dsets = [[o for o, pr in a.distribution if pr >= 1 - q_raw] for a in answers]
verdicts = [decide(a, pol_raw, model_id=MODEL_ID) for a in answers]
dcov = np.mean([f"opt-{LABELS[t]}" in s for s, t in zip(dsets, Y["test"])])
print(f"[decisions] raw qhat={q_raw:.3f}; conformal option sets for 3 test rows: {dsets[:3]}; decide() accepted: "
      f"{[v.accepted for v in verdicts[:3]]}; set coverage over {len(answers)} ChoiceResults={dcov:.3f}; "
      f"accepted == non-empty set on all rows: {all(v.accepted == (len(s) >= 1) for v, s in zip(verdicts, dsets))}; "
      f"set sizes histogram={np.bincount([len(s) for s in dsets], minlength=4)[:4].tolist()}")

# ============================ CQR on an NNx quantile-regression model ============================
class PinballObjective(Objective):
    """# not in NNx yet (P-QUANTILE): pinball loss for a 2-quantile head."""
    def __init__(self, taus): super().__init__(); self.taus = torch.tensor(taus)
    def __call__(self, ctx):
        x, t = ctx.batch; q = ctx.model.net(x); d = t[:, None] - q
        return ObjectiveResult(terms=[LossTerm("pinball", torch.maximum(self.taus * d, (self.taus - 1) * d).sum(), denominator=x.shape[0])])
g = np.random.default_rng(1); xr = g.uniform(0, 5, 6000).astype(np.float32); yr = (np.sin(xr) + g.normal(0, 0.1 + 0.2 * xr)).astype(np.float32)
tr_, ca_, te_ = slice(0, 3000), slice(3000, 4500), slice(4500, 6000)
torch.manual_seed(0)
qr = NNModel(module=nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)),
             params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
quiet(qr.train, params=NNTrainParams(n_epochs=30, seed=0, overwrite_existing=True, optim=NNOptimParams.builder().adam(max_lr=3e-3).build(),
                                     train_loader=DataLoader(TensorDataset(torch.tensor(xr[tr_, None]), torch.tensor(yr[tr_])), batch_size=128, shuffle=True)),
      objective=PinballObjective((0.05, 0.95)))
lo_hi = {k: qr.predict(torch.tensor(xr[s, None])).logits for k, s in (("cal", ca_), ("test", te_))}
qc_ = conformal_quantile(np.maximum(lo_hi["cal"][:, 0] - yr[ca_], yr[ca_] - lo_hi["cal"][:, 1]), ALPHA)
lo, hi = lo_hi["test"][:, 0] - qc_, lo_hi["test"][:, 1] + qc_
raw_cov = np.mean((yr[te_] >= lo_hi["test"][:, 0]) & (yr[te_] <= lo_hi["test"][:, 1]))
print(f"[CQR] NNx QR (0.05, 0.95) raw test coverage={raw_cov:.3f} -> conformalized={np.mean((yr[te_] >= lo) & (yr[te_] <= hi)):.3f} "
      f"(target {1 - ALPHA}); qhat={qc_:+.3f}; mean width {np.mean(hi - lo):.3f}; width x<1: {np.mean((hi - lo)[xr[te_] < 1]):.3f} vs x>4: {np.mean((hi - lo)[xr[te_] > 4]):.3f}")

# ============================ efficiency ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best
def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); mm = (t2 - t1) / (k2 - k1)
    return mm, t1 - k1 * mm
batches = list(DataLoader(TensorDataset(torch.tensor(X[S["train"]]), torch.tensor(y[S["train"]])), batch_size=64))
mk = lambda: NNModel(net_params=NNParams(input_dim=10, output_dim=6, hidden_dims=[64, 64], dropout_prob=0.0, activation=Activations.RELU),
                     params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(6, labels=LABELS)))
def nnx_make(k):
    def go(): quiet(mk().train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k], optim=NNOptimParams.builder().adamw(max_lr=3e-3).build()))
    return go
def raw_make(k):
    def go():
        net = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6)); o = torch.optim.AdamW(net.parameters(), 3e-3)
        for xb, yb in batches[:k]:
            loss = nn.functional.cross_entropy(net(xb), yb); o.zero_grad(); loss.backward(); o.step()
    return go
(mm, fx), (rm, rf) = per_step(nnx_make, 10, 60), per_step(raw_make, 10, 60)
print(f"[bench classifier b64] NNx default step: {1e3 * mm:.2f} ms/step marginal, {1e3 * fx:.0f} ms fixed | raw loop: {1e3 * rm:.2f} ms/step | ratio {mm / rm:.1f}x")
t_fit = cpu_min(lambda: [conformal_quantile(SCORES[nm]("conformal")[rows("conformal"), Y["conformal"]], ALPHA) for nm in SCORES], 7)
t_pred = cpu_min(lambda: [SCORES[nm]("test") <= 0.5 for nm in SCORES], 7)
t_temp = cpu_min(lambda: fit_temperature(logits["temp_calib"], y[S["temp_calib"]], labels=LABELS, model_id=MODEL_ID, split_id=SPLIT_IDS["temp_calib"],
                                         test_split_id=SPLIT_IDS["test"]), 7)
t_abst = cpu_min(lambda: pol.apply(cp["test"]), 7)
print(f"[bench post-hoc, n={n_cal} cal / {len(Y['test'])} test rows] conformal fit LAC+APS+RAPS {1e3 * t_fit:.2f} ms, set prediction {1e3 * t_pred:.2f} ms; "
      f"nnx fit_temperature {1e3 * t_temp:.2f} ms; AbstentionPolicy.apply {1e3 * t_abst:.2f} ms")
