"""11 QuaRot-style rotation on an NNx TransformerNN (NNx today). Fold every RMSNorm scale into the Linears that read
it, rotate the residual stream by a random Hadamard Q (embedding, readers W<-WQ, writers W<-Q^T W): the function is
unchanged, activation outliers are spread out. Then W4 / A4 / W4A4 fake quantization, perplexity with and without
the rotation, an online Hadamard before ffn.w2, and NNx save/reload (what survives, what does not)."""
# ==== shared setup (identical in every post_b script): a tiny NNx causal LM trained through NNx ====
# Run: cd <scratch>/research/map/post_b && PYTHONPATH=<nnx-develop>/src python <this file>
import contextlib, copy, io, math, os, random, tempfile, time, warnings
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

# ---- research core: cores/c08_rotate.py (verbatim)
def random_hadamard(n, seed=0):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    return H * signs / n ** 0.5


@torch.no_grad()
def fold_rmsnorm_(norm_weight, readers):
    for lin in readers:
        lin.weight.mul_(norm_weight.unsqueeze(0))
    norm_weight.fill_(1.0)


@torch.no_grad()
def rotate_residual_(Q, readers=(), writers=(), embeddings=()):
    for lin in readers:
        lin.weight.copy_(lin.weight @ Q)
    for lin in writers:
        lin.weight.copy_(Q.T @ lin.weight)
        if lin.bias is not None:
            lin.bias.copy_(Q.T @ lin.bias)
    for emb in embeddings:
        emb.weight.copy_(emb.weight @ Q)
# ---- end research core

# ---- reproduce the reference test (cores/test_cores.py, synthetic residual block with 2 outlier channels)
torch.manual_seed(0)
d0 = 64
norm = nn.RMSNorm(d0); norm.weight.data = torch.rand(d0) + 0.5
up, down, head = nn.Linear(d0, 128), nn.Linear(128, d0), nn.Linear(d0, 10, bias=False)
emb = nn.Embedding(50, d0); emb.weight.data[:, :2] *= 25
def toy(ids):
    h = emb(ids); h = h + down(F.silu(up(norm(h)))); return head(h)
ids0 = torch.randint(0, 50, (4, 7)); y0 = toy(ids0)
fold_rmsnorm_(norm.weight.data, [up]); Q0 = random_hadamard(d0)
before = emb.weight.data.clone()
rotate_residual_(Q0, readers=[up, head], writers=[down], embeddings=[emb])
def q4_err(a):
    sc = a.abs().amax(-1, keepdim=True) / 7
    return float(((a / sc).round().clamp(-8, 7) * sc - a).norm() / a.norm())
print(f"[reference test] invariant {torch.allclose(y0, toy(ids0), atol=1e-3)}; per-token int4 error of residual "
      f"{q4_err(before):.3f} -> {q4_err(emb.weight.data):.3f}")

# ---- 1. NNx LM (untied lm_head: the final RMSNorm scale must fold into lm_head, which a tied embedding cannot take)
corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)
lm = make_lm(tok, tie=False)
run = train_lm(lm, tr, va, epochs=6)
print(f"[LM] fp32 val ppl {ppl(lm, va):.4f}")


def rotate_lm(model, seed=0):
    """not in NNx yet: no rotation / norm-folding transform for TransformerNN (P-QUANT-REGISTRY 'rotate' op)."""
    net = model.net
    for blk in net.blocks:
        fold_rmsnorm_(blk.norm1.weight, [blk.attn.w_qkv])
        fold_rmsnorm_(blk.norm2.weight, [blk.ffn.w1, blk.ffn.w3])
    fold_rmsnorm_(net.norm_out.weight, [net.lm_head])
    Q = random_hadamard(model.net_params.d_model, seed)
    readers = [m for blk in net.blocks for m in (blk.attn.w_qkv, blk.ffn.w1, blk.ffn.w3)] + [net.lm_head]
    writers = [m for blk in net.blocks for m in (blk.attn.w_o, blk.ffn.w2)]
    rotate_residual_(Q, readers, writers, [net.tok_embed])
    return model


def online_hadamard_w2(model):   # QuaRot's online Hadamard before down_proj: W2 <- W2 H, input x <- x H at run time
    hooks = []                   # not in NNx yet: a forward pre-hook is not recorded, so it is lost on save/reload
    for blk in model.net.blocks:
        H = random_hadamard(blk.ffn.w2.in_features, seed=1)
        with torch.no_grad():
            blk.ffn.w2.weight.copy_(blk.ffn.w2.weight @ H)
        hooks.append(blk.ffn.w2.register_forward_pre_hook(lambda m, a, H=H: (a[0] @ H,)))
    return hooks


def rtn_rows(model, bits):       # weight RTN, asymmetric, one group per output row (QuaRot's W4 setting)
    with torch.no_grad():
        for _, mod in linears(model.net, "blocks.*"):
            W = mod.weight; maxq = 2 ** bits - 1
            lo, hi = W.amin(1, keepdim=True).clamp(max=0), W.amax(1, keepdim=True).clamp(min=0)
            s = ((hi - lo) / maxq).clamp(min=1e-8); z = torch.round(-lo / s)
            W.copy_((torch.clamp(torch.round(W / s) + z, 0, maxq) - z) * s)
    return model


def act_quant(model, bits, names=("attn.w_qkv", "ffn.w1", "ffn.w3", "ffn.w2")):
    """Per-token symmetric fake quantization of Linear inputs (pre-hooks run after the online-Hadamard hook).
    not in NNx yet: nnx.precision has fp32/fp16/bf16 only; no activation fake-quant option (P-QUANT-REGISTRY)."""
    qmax = 2 ** (bits - 1) - 1
    def hook(m, a):
        x = a[0]; sc = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
        return ((x / sc).round().clamp(-qmax - 1, qmax) * sc,)
    return [mod.register_forward_pre_hook(hook) for n, mod in linears(model.net, "blocks.*") if n.endswith(names)]


ref_logits = lm.net(va_seqs[:8])
rot = rotate_lm(reload_last(run, tok))
print(f"[rotation, no quantization] max|logits - fp32| = {float((rot.net(va_seqs[:8]) - ref_logits).abs().max()):.2e}")
X_plain = {}; X_rot = {}
for model, store in ((lm, X_plain), (rot, X_rot)):
    hs = [mod.register_forward_hook(lambda m, i, o, n=n, st=store: st.__setitem__(n, i[0].detach().reshape(-1, i[0].shape[-1])))
          for n, mod in linears(model.net, "blocks.1.*")]
    with torch.no_grad():
        model.net(tr_seqs[:64])
    for h in hs:
        h.remove()
kurt = lambda x: float(((x - x.mean()) ** 4).mean() / ((x - x.mean()) ** 2).mean() ** 2)
print("[block 1 Linear inputs: kurtosis plain -> rotated] " +
      "  ".join(f"{n.split('.')[-1]} {kurt(X_plain[n]):.1f}->{kurt(X_rot[n]):.1f}" for n in X_plain if not n.endswith("w2")))
H2 = random_hadamard(X_plain["blocks.1.ffn.w2"].shape[-1], seed=1)
print("[per-token int4 error] w_qkv input plain %.3f -> rotated %.3f | w2 input plain %.3f -> online Hadamard %.3f "
      "(w2 input kurtosis %.1f -> %.1f)" % (q4_err(X_plain["blocks.1.attn.w_qkv"]), q4_err(X_rot["blocks.1.attn.w_qkv"]),
      q4_err(X_plain["blocks.1.ffn.w2"]), q4_err(X_plain["blocks.1.ffn.w2"] @ H2), kurt(X_plain["blocks.1.ffn.w2"]),
      kurt(X_plain["blocks.1.ffn.w2"] @ H2)))


def variant(rotate, wbits=None, abits=None, hadamard=False):
    m = reload_last(run, tok)
    if rotate:
        rotate_lm(m)
    if hadamard:
        online_hadamard_w2(m)
    if wbits:
        rtn_rows(m, wbits)
    if abits:
        act_quant(m, abits)
    return f"ppl {ppl(m, va):.4f} KL {kl_to(lm, m, va_seqs):.2e}"


for label, kw in (("W4", dict(wbits=4)), ("W3", dict(wbits=3)), ("A4", dict(abits=4)), ("A3", dict(abits=3)),
                  ("W4A4", dict(wbits=4, abits=4)), ("W4A4 + online Hadamard(w2)", dict(wbits=4, abits=4, hadamard=True))):
    print(f"[LM {label:26s}] plain {variant(False, **kw)} | rotated {variant(True, **kw)}")

# ---- 2. persistence: the residual rotation is baked into plain weights; the online Hadamard hook is not recorded
dd = tempfile.mkdtemp()
rot.save_pretrained(dd)
print(f"[NNx save_pretrained -> from_pretrained, rotated] ppl {ppl(GenerativeNNModel.from_pretrained(dd), va):.4f} "
      f"(fp32 {ppl(lm, va):.4f}); norm weights all 1: "
      f"{all(bool((b.norm1.weight == 1).all()) for b in GenerativeNNModel.from_pretrained(dd).net.blocks)}")
had = rotate_lm(reload_last(run, tok)); online_hadamard_w2(had)
had.save_pretrained(dd)
print(f"[same, with online Hadamard before w2] live ppl {ppl(had, va):.4f} -> reloaded ppl "
      f"{ppl(GenerativeNNModel.from_pretrained(dd), va):.2f}  (pre-hook silently dropped)")

# ---- 3. CPU cost (min of 5)
t_nnx, _ = cpu_min(lambda: rotate_lm(reload_last(run, tok)))
t_raw, _ = cpu_min(lambda: rotate_lm(type("M", (), {"net": copy.deepcopy(lm.net), "net_params": lm.net_params})()))
print(f"[CPU fold+rotate, LM d=64 2 blocks] raw reference {t_raw:.4f}s | NNx-today {t_nnx:.4f}s")
