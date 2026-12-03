"""15 Model merging on NNx checkpoints (NNx today): an NNx base LM, three NNx fine-tunes (one per domain) started from
the base checkpoint, then task arithmetic / TIES / DARE on the checkpoints' state dicts, per-domain perplexity of every
merge, an NNx model built from the merged weights, NNx save/reload, and what NNx records about where it came from."""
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

# ---- research core: cores/c12_merge.py (verbatim)
def _trim_topk(t, density):
    k = int(density * t.numel())
    mask = torch.zeros(t.numel(), dtype=t.dtype)
    mask[t.abs().reshape(-1).topk(k).indices] = 1
    return t * mask.reshape(t.shape)


def _dare(t, density, generator=None):
    keep = torch.bernoulli(torch.full_like(t, density), generator=generator)
    return t * keep / density


def merge_tensor(base, finetuned, weights, method="ties", density=0.5, generator=None):
    taus = [ft - base for ft in finetuned]
    if method in ("ties", "magnitude"):
        taus = [_trim_topk(t, density) for t in taus]
    elif method in ("dare_linear", "dare_ties"):
        taus = [_dare(t, density, generator) for t in taus]
    T = torch.stack(taus) * torch.tensor(weights, dtype=base.dtype).view(-1, *[1] * base.dim())
    if method in ("ties", "dare_ties"):
        sign = torch.where(T.sum(0) >= 0, 1.0, -1.0)
        agree = (T.sign() == sign).to(T.dtype)
        merged = (T * agree).sum(0) / agree.sum(0).clamp(min=1.0)
    else:
        merged = T.sum(0)
    return base + merged


def merge_state_dicts(base_sd, finetuned_sds, weights, **kw):
    return {k: merge_tensor(v, [sd[k] for sd in finetuned_sds], weights, **kw)
            if v.is_floating_point() else v for k, v in base_sd.items()}
# ---- end research core

base_ = torch.randn(10, 10); ft_ = [base_ + torch.randn(10, 10) * 0.1 for _ in range(3)]
for w_ in (1 / 3, 1.0):          # the cores test uses w=1/3; PEFT applies weights before TIES' disjoint mean
    print(f"[reference test] TIES of 3 identical fine-tunes, density 1, w={w_:.3f} returns the fine-tune: "
          f"{torch.allclose(merge_tensor(base_, [ft_[0]] * 3, [w_] * 3, method='ties', density=1.0), ft_[0], atol=1e-6)}")

# ---- 1. three domains, one tokenizer, an NNx base LM trained on a mix
r = random.Random(1)
DOMAINS = {
    "animals": lambda: sentence(r),
    "sums": lambda: (lambda a, b: f"{a} plus {b} is {a + b} . ")(r.randrange(10), r.randrange(10)),
    "things": lambda: f"my {r.choice('red blue green pink'.split())} {r.choice('cup hat box pen'.split())} is "
                      f"{r.choice('soft hard warm cold'.split())} and {r.choice('new old clean dirty'.split())} . ",
}
texts = {d: [f() for _ in range(900)] for d, f in DOMAINS.items()}
tok = make_tokenizer(sum(texts.values(), []), vocab_size=128)
loaders = {d: make_loaders(tok, t, T=32, seed=i) for i, (d, t) in enumerate(texts.items())}
mix = sum((t[:150] for t in texts.values()), [])
r.shuffle(mix)
mtr, mva, _, _ = make_loaders(tok, mix, T=32, seed=9)
base = make_lm(tok)
base_run = train_lm(base, mtr, mva, epochs=3, data_id="mix")

# ---- 2. NNx fine-tunes from the base checkpoint (one run per domain, lineage via parent_run_id)
experts, expert_runs = {}, {}
for d, (tr, va, _, _) in loaders.items():
    m = reload_last(base_run, tok)
    expert_runs[d] = train_lm(m, tr, va, epochs=3, lr=2e-3, seed=1, data_id=f"ft_{d}", parent_run_id=base_run.id)
    experts[d] = m


def report(label, model):
    p = {d: ppl(model, va) for d, (_, va, _, _) in loaders.items()}
    print(f"[{label:28s}] " + "  ".join(f"{d} {v:7.3f}" for d, v in p.items()) + f"  | mean {sum(p.values()) / 3:7.3f}")


report("base (mix, 3 epochs)", base)
for d, m in experts.items():
    report(f"expert {d}", m)

# ---- 3. merge the checkpoints' tensors. not in NNx yet: no merge utility (P-MERGE); raw state-dict arithmetic
sd = lambda run_: NNCheckpoint.load(run=run_.id, type=Checkpoints.LAST).net_state
base_sd, ft_sds = sd(base_run), [sd(expert_runs[d]) for d in DOMAINS]
assert all(list(s) == list(base_sd) and all(s[k].shape == base_sd[k].shape for k in s) for s in ft_sds)
g = torch.Generator().manual_seed(0)
MERGES = {
    "uniform average (soup)": dict(method="task_arithmetic", weights=[1 / 3] * 3),
    "task arithmetic w=0.7": dict(method="task_arithmetic", weights=[0.7] * 3),
    "TIES d=0.5 w=1": dict(method="ties", weights=[1.0] * 3, density=0.5),
    "TIES d=0.2 w=1": dict(method="ties", weights=[1.0] * 3, density=0.2),
    "DARE-linear d=0.5 w=1/3": dict(method="dare_linear", weights=[1 / 3] * 3, density=0.5, generator=g),
    "DARE-TIES d=0.5 w=1": dict(method="dare_ties", weights=[1.0] * 3, density=0.5, generator=g),
}
merged_models = {}
for label, kw in MERGES.items():
    m = reload_last(base_run, tok)                    # an NNx model of the same descriptor...
    m.net.load_state_dict(merge_state_dicts(base_sd, ft_sds, **kw))   # ...holding the merged weights
    merged_models[label] = m
    report(label, m)

# ---- 4. persistence and lineage
best = merged_models["TIES d=0.5 w=1"]
dd = tempfile.mkdtemp()
best.save_pretrained(dd)
back = GenerativeNNModel.from_pretrained(dd)
print(f"[NNx save_pretrained -> from_pretrained, TIES] max|state diff| "
      f"{max(float((a - b).abs().max()) for a, b in zip(best.net.state_dict().values(), back.net.state_dict().values())):.1e}")
print(f"[lineage NNx records] experts: NNTrainParams(parent_run_id=base) on their runs; merged model: no run, no "
      f"parents, no merge recipe; Hub config.json keys {sorted(json.load(open(os.path.join(dd, 'config.json'))).keys())}, "
      f"transforms {json.load(open(os.path.join(dd, 'config.json')))['transforms']}")

# ---- 5. CPU cost (min of 5): merging 3 checkpoints of the 2-block LM (state dicts already in memory)
for label, kw in (("task arithmetic", dict(method="task_arithmetic", weights=[1 / 3] * 3)),
                  ("TIES", dict(method="ties", weights=[1.0] * 3, density=0.5)),
                  ("DARE-TIES", dict(method="dare_ties", weights=[1.0] * 3, density=0.5))):
    t, _ = cpu_min(lambda: merge_state_dicts(base_sd, ft_sds, **kw))
    print(f"[CPU merge {label:15s}] {t * 1e3:.1f} ms", end="  ")
t_load, _ = cpu_min(lambda: [sd(run_) for run_ in (base_run, *expert_runs.values())])
print(f"| NNx NNCheckpoint.load x4 {t_load * 1e3:.1f} ms")
