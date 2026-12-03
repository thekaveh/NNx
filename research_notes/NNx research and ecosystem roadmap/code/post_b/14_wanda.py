"""14 Wanda + SparseGPT + N:M on NNx models (NNx today). NNx-trained tiny LM and MLP -> calibration statistics captured
with forward hooks (||x_j||^2 for Wanda, H = 2X^T X for SparseGPT), block-sequential pruning at 50% unstructured and
2:4 -> perplexity / KL / accuracy vs NNx's magnitude_prune -> torchao WandaSparsifier for comparison -> NNx
semi_structured_24 on CPU -> NNx save/reload -> what happens when an NNx fine-tune follows."""
# ==== shared setup (identical in every post_b script): a tiny NNx causal LM trained through NNx ====
# Run: cd <scratch>/research/map/post_b && PYTHONPATH=<nnx-develop>/src python <this file>
import contextlib, copy, io, json, math, os, random, tempfile, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
torch.set_num_threads(1)
import nnx
from nnx import (GenerativeNNModel, NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNCheckpoint, Checkpoints, Nets, Losses, Activations, set_seed, train_bpe,
                 EvalStepContext)
from nnx.lm_tasks import CausalLMTask


def quiet(fn, *a, **k):          # NNx prints a config table per train() (no verbosity switch); train_bpe prints
    import sys                   # blank progress lines from Rust, so silence fd 1 as well
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a, **k)
    finally:
        sys.stdout.flush(); os.dup2(saved, 1); os.close(saved); os.close(null)


def cpu_min(fn, repeats=5):      # min CPU seconds (time.process_time) over repeats; returns (seconds, last result)
    best, out = float("inf"), None
    for _ in range(repeats):
        t = time.process_time(); out = fn(); best = min(best, time.process_time() - t)
    return best, out


set_seed(0)
_rng = random.Random(0)
ADJ, NOUN = "big small red old young quick lazy happy".split(), "cat dog bird fox mouse horse cow frog".split()
VERB, PLACE = "sees chases likes finds hears follows".split(), "park house garden field river barn".split()


def sentence(r=_rng):
    return f"the {r.choice(ADJ)} {r.choice(NOUN)} {r.choice(VERB)} the {r.choice(NOUN)} in the {r.choice(PLACE)} . "


def make_tokenizer(texts, vocab_size=96):
    return NNTokenizerParams.of(tokenizer=quiet(train_bpe, texts=texts, vocab_size=vocab_size),
                                path=os.path.join(tempfile.mkdtemp(), "tok.json"))


def make_loaders(tok, texts, T=32, bs=32, seed=0):
    ids = torch.tensor(sum((tok.encode(s) for s in texts), []))
    n = (len(ids) - 1) // T
    seqs = ids[: n * T].view(n, T)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    tr, va = seqs[perm[: int(0.9 * n)]], seqs[perm[int(0.9 * n):]]
    return (DataLoader(TensorDataset(tr), batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            DataLoader(TensorDataset(va), batch_size=64), tr, va)


def make_lm(tok, n_layers=2, d_model=64, n_heads=4, ffn_mult=3, max_seq_len=64, tie=False):
    V = tok.vocab_size
    p = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=n_layers, d_model=d_model, n_heads=n_heads,
                            ffn_mult=ffn_mult, max_seq_len=max_seq_len, hidden_dims=None, dropout_prob=0.0,
                            tie_embeddings=tie)
    return GenerativeNNModel(net_params=p, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY),
                             tokenizer=tok)


def train_lm(lm, tr, va, epochs=6, lr=3e-3, seed=0, data_id=None, **kw):
    task = CausalLMTask(vocab_size=lm.net_params.vocab_size, alignment="shift_inputs")
    params = NNTrainParams(n_epochs=epochs, train_loader=tr, val_loader=va, seed=seed, data_id=data_id,
                           optim=NNOptimParams.builder().adamw(max_lr=lr).grad_clip(1.0).build(),
                           overwrite_existing=True, **kw)
    return quiet(lm.train, params=params, objective=task.objective(), eval_step_fn=task.eval_step())


def ppl(model, loader):          # NNx's own CausalLMEval, run standalone on any (transformed) model
    task = CausalLMTask(vocab_size=model.net_params.vocab_size, alignment="shift_inputs")
    ctx = EvalStepContext(model=model, val_loader=loader, extra_metrics=None, epoch_idx=0)
    return task.eval_step()(ctx).metrics["perplexity"]


@torch.no_grad()
def kl_to(ref, model, seqs):     # mean per-token KL(ref || model) in nats; far more sensitive than ppl for tiny edits
    p, q = ref.net(seqs).log_softmax(-1), model.net(seqs).log_softmax(-1)   # not in NNx yet: no model-vs-model eval
    return float((p.exp() * (p - q)).sum(-1).mean())


def reload_last(run, tok=None):  # a fresh copy of a trained model, the NNx way (checkpoint -> rebuild -> load)
    m = GenerativeNNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    m.tokenizer = tok
    return m


def linears(net, *patterns, skip=("lm_head",)):   # dotted-name glob selection, as nnx.prune / apply_lora_to take it
    import fnmatch
    pats = patterns or ("*",)
    return [(n, m) for n, m in net.named_modules()
            if isinstance(m, nn.Linear) and n not in skip and any(fnmatch.fnmatchcase(n, p) for p in pats)]
# ==== end shared setup ====

# ---- research core: cores/c11_wanda.py (verbatim)
class InputNormStat:
    """Forward hook accumulating the mean squared L2 norm of each input feature."""
    def __init__(self, linear: nn.Linear):
        self.sq, self.n = torch.zeros(linear.in_features), 0
        self.h = linear.register_forward_hook(self)

    def __call__(self, mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        b = inp[0].shape[0]
        self.sq = self.sq * self.n / (self.n + b) + x.pow(2).sum(0) / (self.n + b)
        self.n += b


@torch.no_grad()
def wanda_prune_(linear: nn.Linear, scaler_row, sparsity=0.5, n_m=None):
    W = linear.weight
    score = W.abs() * scaler_row.sqrt().unsqueeze(0)
    mask = torch.zeros_like(W, dtype=torch.bool)                 # True = prune
    if n_m is not None:
        n, m = n_m
        for c in range(0, W.shape[1], m):
            idx = torch.topk(score[:, c:c + m], n, dim=1, largest=False).indices
            mask.scatter_(1, c + idx, True)
    else:
        k = int(W.shape[1] * sparsity)
        idx = torch.sort(score, dim=-1, stable=True).indices[:, :k]
        mask.scatter_(1, idx, True)
    W[mask] = 0
    return mask
# ---- end research core


# ---- SparseGPT (Frantar & Alistarh, ICML 2023). Written for this study after the structure of IST-DASLab/sparsegpt
# SparseGPT.fasterprune (adaptive mask per 128-column block, OBS weight update through the Cholesky factor of H^-1,
# N:M masks chosen every m columns); not copied from the repo source, which was not reachable here.
@torch.no_grad()
def sparsegpt_prune(W, H, sparsity=0.5, n_m=None, blocksize=128, percdamp=0.01):
    W, H = W.clone().float(), H.clone()
    ncol = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.diag(H).mean() * torch.eye(ncol)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, ncol, blocksize):
        i2 = min(i1 + blocksize, ncol)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        if n_m is None:
            tmp = W1 ** 2 / torch.diag(Hinv1).reshape(1, -1) ** 2
            mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        else:
            mask1 = torch.zeros_like(W1, dtype=torch.bool)
        for i in range(i2 - i1):
            w, d = W1[:, i], Hinv1[i, i]
            if n_m is not None and i % n_m[1] == 0:
                tmp = W1[:, i:i + n_m[1]] ** 2 / torch.diag(Hinv1)[i:i + n_m[1]].reshape(1, -1) ** 2
                mask1.scatter_(1, i + torch.topk(tmp, n_m[0], dim=1, largest=False).indices, True)
            q = w.clone(); q[mask1[:, i]] = 0
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W


# ---- reproduce the reference test (cores/test_cores.py)
torch.manual_seed(0)
lin = nn.Linear(64, 32); st = InputNormStat(lin)
Xc = torch.randn(512, 64); Xc[:, :3] *= 20
lin(Xc[:256]); lin(Xc[256:]); st.h.remove()
W0 = lin.weight.data.clone(); y_ref = Xc @ W0.T
wanda_prune_(lin, st.sq, 0.5); e_w = float((Xc @ lin.weight.data.T - y_ref).pow(2).mean())
mag = W0.clone(); thr = mag.abs().sort(1).values[:, 31:32]; mag[mag.abs() <= thr] = 0
e_m = float((Xc @ mag.T - y_ref).pow(2).mean())
e_s = float((Xc @ sparsegpt_prune(W0, 2 * Xc.T @ Xc / 512, 0.5).T - y_ref).pow(2).mean())
print(f"[reference test, 3 outlier channels, 50%] out-MSE Wanda {e_w:.3f} vs per-row magnitude {e_m:.3f} "
      f"(SparseGPT {e_s:.3f})")

# ---- 1. NNx LM
corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)
lm = make_lm(tok)
run = train_lm(lm, tr, va, epochs=6)
calib = tr_seqs[:64]
print(f"[LM] fp32 val ppl {ppl(lm, va):.4f}")


def prune_lm(model, method, sparsity=0.5, n_m=None):
    """Block-sequential (Wanda/SparseGPT official order). not in NNx yet: no calibration capture (P-CALIB-CAPTURE),
    no wanda/sparsegpt/N:M pruner (P-PRUNE-REGISTRY); nnx.prune has magnitude_prune and semi_structured_24 only."""
    net = model.net
    for b in range(len(net.blocks)):
        targets = linears(net, f"blocks.{b}.*")
        if method == "wanda":
            stats = {n: InputNormStat(m) for n, m in targets}
            with torch.no_grad():
                net(calib)
            for n, m in targets:
                stats[n].h.remove(); wanda_prune_(m, stats[n].sq, sparsity, n_m)
        elif method == "sparsegpt":
            Hs = {n: [torch.zeros(m.in_features, m.in_features), 0] for n, m in targets}
            def acc(mod, i, o, n):
                x = i[0].detach().reshape(-1, i[0].shape[-1])
                Hs[n][0] += 2 * x.T @ x; Hs[n][1] += x.shape[0]
            hooks = [m.register_forward_hook(lambda mod, i, o, n=n: acc(mod, i, o, n)) for n, m in targets]
            with torch.no_grad():
                net(calib)
            for h in hooks:
                h.remove()
            with torch.no_grad():
                for n, m in targets:
                    m.weight.copy_(sparsegpt_prune(m.weight, Hs[n][0] / Hs[n][1], sparsity, n_m))
        elif method == "magnitude_row":                       # reference baseline: per-output-row magnitude
            for n, m in targets:
                wanda_prune_(m, torch.ones(m.in_features), sparsity, n_m)
    if method == "nnx_magnitude":                            # NNx today: per-layer L1 (torch.nn.utils.prune)
        nnx.prune.magnitude_prune(net, sparsity, "blocks.*")
    return model


def sparsity_report(model):
    W = [m.weight for _, m in linears(model.net, "blocks.*")]
    zeros = sum(int((w == 0).sum()) for w in W) / sum(w.numel() for w in W)
    is24 = all(bool(((w.reshape(w.shape[0], -1, 4) != 0).sum(-1) <= 2).all()) for w in W)
    return zeros, is24


for label, method, n_m in (("NNx magnitude_prune (per layer)", "nnx_magnitude", None),
                           ("magnitude per row", "magnitude_row", None), ("Wanda", "wanda", None),
                           ("SparseGPT", "sparsegpt", None), ("magnitude 2:4", "magnitude_row", (2, 4)),
                           ("Wanda 2:4", "wanda", (2, 4)), ("SparseGPT 2:4", "sparsegpt", (2, 4))):
    m = prune_lm(reload_last(run, tok), method, 0.5, n_m)
    z, is24 = sparsity_report(m)
    print(f"[LM 50% {label:31s}] ppl {ppl(m, va):.4f} KL {kl_to(lm, m, va_seqs):.2e}  zeros {z:.3f}  2:4-valid {is24}")

# torchao's Wanda for comparison (raw torch.ao sparsifier API; compares |W|*||X|| across the whole layer, not per row)
from torchao.sparsity import WandaSparsifier
ma = reload_last(run, tok)
try:
    sp = WandaSparsifier(sparsity_level=0.5)
    sp.prepare(ma.net, config=[{"tensor_fqn": f"{n}.weight"} for n, _ in linears(ma.net, "blocks.*")])
    with torch.no_grad():
        ma.net(calib)
    sp.step(); sp.squash_mask()
    print(f"[LM 50% torchao WandaSparsifier (one pass, per-layer compare)] ppl {ppl(ma, va):.4f} KL {kl_to(lm, ma, va_seqs):.2e}  "
          f"zeros {sparsity_report(ma)[0]:.3f}")
except Exception as e:
    print(f"[torchao WandaSparsifier] {type(e).__name__}: {str(e)[:150]}")

# ---- 2. hardware 2:4 path and persistence
w24 = prune_lm(reload_last(run, tok), "wanda", 0.5, (2, 4))
try:
    nnx.prune.semi_structured_24(w24.net, "blocks.*")
except RuntimeError as e:
    print(f"[NNx semi_structured_24 on CPU] RuntimeError: {str(e).splitlines()[0][:110]}")
w24 = prune_lm(reload_last(run, tok), "wanda", 0.5, (2, 4))
dd = tempfile.mkdtemp()
w24.save_pretrained(dd)
back = GenerativeNNModel.from_pretrained(dd)
print(f"[NNx save_pretrained -> from_pretrained, Wanda 2:4] ppl {ppl(back, va):.4f}; zeros/2:4 kept {sparsity_report(back)}")

# ---- 3. prune -> fine-tune in NNx: the zeros are not enforced; a mask reparameterization is refused by train()
ft = prune_lm(reload_last(run, tok), "wanda", 0.5)
train_lm(ft, tr, va, epochs=1, lr=1e-3, seed=3, data_id="ft_after_prune")
print(f"[NNx fine-tune 1 epoch after Wanda] ppl {ppl(ft, va):.4f}; zeros {sparsity_report(ft)[0]:.3f} (masks not kept)")
fm = prune_lm(reload_last(run, tok), "wanda", 0.5)
import torch.nn.utils.prune as torch_prune
for n, m in linears(fm.net, "blocks.*"):
    torch_prune.custom_from_mask(m, "weight", (m.weight != 0).float())
try:
    train_lm(fm, tr, va, epochs=1, lr=1e-3, seed=3, data_id="masked_ft")
except ValueError as e:
    print(f"[NNx train() with the Wanda masks kept as a reparameterization] refused: {str(e)[:130]}...")

# ---- 4. NNx MLP (default step, classification)
g = torch.Generator().manual_seed(1)
A = torch.randn(32, 32, generator=g) * 0.3 + torch.eye(32); A[:, :4] *= 6
Xm = torch.randn(1536, 32, generator=g) @ A; ym = (Xm @ torch.randn(32, 4, generator=g)).argmax(1)
mtr = DataLoader(TensorDataset(Xm[:1024], ym[:1024]), batch_size=64, shuffle=True)
mva = DataLoader(TensorDataset(Xm[1024:], ym[1024:]), batch_size=256)
mlp = NNModel(net_params=NNParams(input_dim=32, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0,
                                  activation=Activations.RELU), params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
mrun = quiet(mlp.train, params=NNTrainParams(n_epochs=15, train_loader=mtr, val_loader=mva, seed=0, overwrite_existing=True,
                                             optim=NNOptimParams.builder().adam(max_lr=3e-3).build()))
line = f"[MLP 32-128-128-4] fp32 acc {mlp.evaluate(mva).accuracy:.3f}"
for sp_ in (0.5, 0.7):
    for label, method in (("NNx-magnitude", "mag"), ("Wanda", "wanda")):
        mm = NNModel.from_checkpoint(NNCheckpoint.load(run=mrun.id, type=Checkpoints.LAST))
        if method == "mag":
            nnx.prune.magnitude_prune(mm.net, sp_, "layers.*")
        else:
            for n, m in linears(mm.net, "layers.*"):           # sequential, layer by layer
                s = InputNormStat(m)
                with torch.no_grad():
                    mm.net(Xm[:1024])
                s.h.remove(); wanda_prune_(m, s.sq, sp_)
        line += f"  {label}-{int(sp_ * 100)}% {mm.evaluate(mva).accuracy:.3f}"
print(line)

# ---- 5. CPU cost, LM 10 Linears, 2048 calibration tokens (interleaved min of 9 for the A/B pair, min of 5 otherwise)
def paired_min(fa, fb, repeats=9):  # interleaved A/B timing (the box is shared): min CPU seconds of each
    ta, tb = [], []
    fa(); fb()                                                    # warm-up
    for _ in range(repeats):
        ta.append(cpu_min(fa, 1)[0]); tb.append(cpu_min(fb, 1)[0])
    return min(ta), min(tb)


t_w, t_raw = paired_min(lambda: prune_lm(reload_last(run, tok), "wanda"),
                        lambda: prune_lm(type("M", (), {"net": copy.deepcopy(lm.net)})(), "wanda"))
t_s, _ = cpu_min(lambda: prune_lm(reload_last(run, tok), "sparsegpt"))
t_m, _ = cpu_min(lambda: prune_lm(reload_last(run, tok), "nnx_magnitude"))
t_load, _ = cpu_min(lambda: reload_last(run, tok))
print(f"[CPU] NNx-today Wanda {t_w:.3f}s (raw reference on a deepcopy {t_raw:.3f}s; NNx from_checkpoint alone {t_load:.3f}s) | "
      f"SparseGPT {t_s:.3f}s | NNx magnitude_prune {t_m:.3f}s")
