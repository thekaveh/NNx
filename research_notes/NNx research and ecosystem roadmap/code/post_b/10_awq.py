"""10 AWQ on NNx models (NNx today). NNx-trained tiny LM -> capture the inputs of each Linear group -> grid-search
per-channel scales s = mean|x|^alpha -> fold 1/s into the preceding RMSNorm weight / Linear rows (function preserved)
-> RTN weight-only quantization -> perplexity vs plain RTN -> NNx save/reload. Same on an NNx MLP (fold through ReLU)."""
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

# ---- research core: cores/c07_awq.py (verbatim)
def fake_quant_groups(W, bits=4, group_size=128):    # asymmetric per-group RTN
    out_f, in_f = W.shape
    g = W.reshape(out_f, in_f // group_size, group_size)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    maxq = 2 ** bits - 1
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    zero = torch.round(-lo / scale)
    q = (torch.clamp(torch.round(g / scale) + zero, 0, maxq) - zero) * scale
    return q.reshape(out_f, in_f)


@torch.no_grad()
def awq_search_scales(W, X, bits=4, group_size=128, n_grid=20):
    x_mean = X.abs().mean(0)                          # get_act_scale
    y_ref = X @ W.T
    best, best_s = float("inf"), torch.ones_like(x_mean)
    for k in range(n_grid):
        s = x_mean.pow(k / n_grid).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        w_q = fake_quant_groups(W * s, bits, group_size)
        err = ((X / s) @ w_q.T - y_ref).pow(2).mean().item()
        if err < best:
            best, best_s = err, s
    return best_s
# ---- end research core

# ---- reproduce the reference test (cores/test_cores.py)
torch.manual_seed(0)
Xs = torch.randn(1024, 256); Xs[:, :4] *= 30
Ws = torch.randn(64, 256) * 0.05
t_ref, s_ = cpu_min(lambda: awq_search_scales(Ws, Xs, bits=3))
e_awq = float(((Xs / s_) @ fake_quant_groups(Ws * s_, 3).T - Xs @ Ws.T).pow(2).mean())
e_rtn = float((Xs @ fake_quant_groups(Ws, 3).T - Xs @ Ws.T).pow(2).mean())
print(f"[reference test, 4 outlier channels, 3-bit] AWQ out-MSE {e_awq:.4f} vs RTN {e_rtn:.4f}; search CPU {t_ref:.3f}s")

# ---- 1. NNx LM
corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)
lm = make_lm(tok)
run = train_lm(lm, tr, va, epochs=6)
calib = tr_seqs[:64]
print(f"[LM] fp32 val ppl {ppl(lm, va):.4f}")


# ---- 2. capture Linear inputs. not in NNx yet: no activation-capture utility (P-CALIB-CAPTURE); raw forward hooks
def capture_inputs(net, forward, names, max_rows=2048):
    mods, X, hooks = dict(net.named_modules()), {}, []
    for n in names:
        hooks.append(mods[n].register_forward_hook(
            lambda m, i, o, n=n: X.setdefault(n, []).append(i[0].detach().reshape(-1, i[0].shape[-1]))))
    try:
        with torch.no_grad():
            forward()
    finally:
        for h in hooks:
            h.remove()
    return {n: torch.cat(v)[:max_rows] for n, v in X.items()}


def awq_lm(model, bits, group=32):
    """llm-awq's four scaling groups per LLaMA block, adapted to NNx's fused w_qkv. Each group's scale is searched on
    the group's captured input and its inverse folded into the op that produces that input.
    not in NNx yet: no per-architecture 'previous op' map or scale-folding surgery for TransformerNN (P-QUANT-REGISTRY)."""
    net, d = model.net, model.net_params.d_model
    for b, blk in enumerate(net.blocks):
        pre = f"blocks.{b}."
        X = capture_inputs(net, lambda: net(calib), [pre + "attn.w_qkv", pre + "attn.w_o", pre + "ffn.w1", pre + "ffn.w2"])
        with torch.no_grad():
            s = awq_search_scales(blk.attn.w_qkv.weight, X[pre + "attn.w_qkv"], bits, group)   # norm1 -> w_qkv
            blk.attn.w_qkv.weight.mul_(s); blk.norm1.weight.div_(s)
            s = awq_search_scales(blk.attn.w_o.weight, X[pre + "attn.w_o"], bits, group)       # v rows -> w_o
            blk.attn.w_o.weight.mul_(s); blk.attn.w_qkv.weight[2 * d:].div_(s.unsqueeze(1))
            W13 = torch.cat([blk.ffn.w1.weight, blk.ffn.w3.weight])                            # norm2 -> w1, w3
            s = awq_search_scales(W13, X[pre + "ffn.w1"], bits, group)
            blk.ffn.w1.weight.mul_(s); blk.ffn.w3.weight.mul_(s); blk.norm2.weight.div_(s)
            s = awq_search_scales(blk.ffn.w2.weight, X[pre + "ffn.w2"], bits, group)           # w3 rows -> w2
            blk.ffn.w2.weight.mul_(s); blk.ffn.w3.weight.div_(s.unsqueeze(1))
    return model


def rtn_lm(model, bits, group=32):
    with torch.no_grad():
        for _, mod in linears(model.net, "blocks.*"):
            mod.weight.copy_(fake_quant_groups(mod.weight, bits, group))
    return model


# salient-channel statistics of the captured inputs (AWQ needs a few large-|x| channels to help)
X0 = capture_inputs(lm.net, lambda: lm.net(calib), [n for n, _ in linears(lm.net, "blocks.0.*")])
print("[input channel spread, block 0: max/median of mean|x_j|] " +
      "  ".join(f"{n.split('.')[-1]} {float(x.abs().mean(0).max() / x.abs().mean(0).median()):.1f}" for n, x in X0.items()))

base_logits = lm.net(va_seqs[:8])
m_fold = awq_lm(reload_last(run, tok), bits=3)
print(f"[AWQ scaling only, no quantization] max|logits - fp32| = {float((m_fold.net(va_seqs[:8]) - base_logits).abs().max()):.2e}")
for bits, group in ((4, 32), (3, 32), (2, 32), (2, 64)):
    m_rtn = rtn_lm(reload_last(run, tok), bits, group)
    m_awq = rtn_lm(awq_lm(reload_last(run, tok), bits, group), bits, group)
    print(f"[LM {bits}-bit g{group}] ppl RTN {ppl(m_rtn, va):.4f} AWQ+RTN {ppl(m_awq, va):.4f} | "
          f"KL(fp||q) RTN {kl_to(lm, m_rtn, va_seqs):.2e} AWQ+RTN {kl_to(lm, m_awq, va_seqs):.2e}")

# ---- 3. NNx persistence of the AWQ model (scales are folded into plain weights: same state_dict schema)
aq = rtn_lm(awq_lm(reload_last(run, tok), 2, 32), 2, 32)
dd = tempfile.mkdtemp()
aq.save_pretrained(dd)
print(f"[NNx save_pretrained -> from_pretrained] ppl {ppl(GenerativeNNModel.from_pretrained(dd), va):.4f} == {ppl(aq, va):.4f}")

# ---- 4. NNx MLP: scales for layers.1 / layers.2 fold into the previous Linear's rows and bias (ReLU(z/s) = ReLU(z)/s)
g = torch.Generator().manual_seed(1)
Xm = torch.randn(1536, 32, generator=g); ym = (Xm @ torch.randn(32, 4, generator=g)).argmax(1)
mtr = DataLoader(TensorDataset(Xm[:1024], ym[:1024]), batch_size=64, shuffle=True)
mva = DataLoader(TensorDataset(Xm[1024:], ym[1024:]), batch_size=256)
mlp = NNModel(net_params=NNParams(input_dim=32, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0,
                                  activation=Activations.RELU), params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
mrun = quiet(mlp.train, params=NNTrainParams(n_epochs=15, train_loader=mtr, val_loader=mva, seed=0, overwrite_existing=True,
                                             optim=NNOptimParams.builder().adam(max_lr=3e-3).build()))


def mlp_variant(awq, bits):
    m = NNModel.from_checkpoint(NNCheckpoint.load(run=mrun.id, type=Checkpoints.LAST))
    L = m.net.layers
    with torch.no_grad():
        if awq:
            for i in (1, 2):                 # layers.0 reads raw data: nothing to fold into, left as RTN
                x = capture_inputs(m.net, lambda: m.net(Xm[:1024]), [f"layers.{i}"])[f"layers.{i}"]
                s = awq_search_scales(L[i].weight, x, bits, 32)
                L[i].weight.mul_(s); L[i - 1].weight.div_(s.unsqueeze(1)); L[i - 1].bias.div_(s)
        for _, mod in linears(m.net, "layers.*"):
            mod.weight.copy_(fake_quant_groups(mod.weight, bits, 32))
    return m.evaluate(mva).accuracy


print(f"[MLP] fp32 acc {mlp.evaluate(mva).accuracy:.3f}  " +
      "  ".join(f"RTN-{b}b {mlp_variant(False, b):.3f}  AWQ-{b}b {mlp_variant(True, b):.3f}" for b in (3, 2)))

# ---- 5. CPU cost (min of 5): raw reference pipeline on a deep-copied nn.Module vs the NNx-today pipeline
t_nnx, _ = cpu_min(lambda: awq_lm(reload_last(run, tok), 3))
t_raw, _ = cpu_min(lambda: awq_lm(type("M", (), {"net": copy.deepcopy(lm.net), "net_params": lm.net_params})(), 3))
print(f"[CPU AWQ search+fold, LM 2 blocks, 2048 calib rows] raw reference {t_raw:.3f}s | NNx-today {t_nnx:.3f}s")
