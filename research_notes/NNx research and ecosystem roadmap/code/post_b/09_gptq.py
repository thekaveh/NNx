"""09 GPTQ on NNx models (NNx today). Replaces the research pipeline end to end: NNx-trained tiny causal LM and MLP
classifier -> calibration capture -> sequential GPTQ -> perplexity / accuracy vs RTN -> NNx save/reload -> packed
Q4_0 bytes that dequantize exactly to the GPTQ weights (GGUF block layout) -> NNx write_gguf."""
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

import numpy as np
import gguf
from gguf import GGMLQuantizationType as GQ


# ---- research core: cores/c06_gptq.py (verbatim except: quantizer pluggable via qparams=; per-group params returned)
def _qparams(w, maxq):                               # asymmetric min-max per output row
    lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    return scale, torch.round(-lo / scale)


def _q(w, scale, zero, maxq):
    return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale


@torch.no_grad()
def gptq_quantize(W, X=None, bits=4, group_size=128, blocksize=128, percdamp=0.01, H=None, qparams=_qparams):
    """W: (out, in); X: (n_tokens, in) calibration inputs, or H = 2 X^T X / n precomputed. Returns (Q, params)."""
    W = W.clone().float()
    n = W.shape[1]
    maxq = 2 ** bits - 1
    H = (2 * X.T.float() @ X.float() / X.shape[0]) if H is None else H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.diag(H).mean() * torch.eye(n)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q, params = torch.zeros_like(W), []
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % group_size == 0:
                scale, zero = qparams(W[:, col:col + group_size], maxq)
                params.append((scale, zero))
            w = W1[:, i]
            q = _q(w, scale, zero, maxq)
            Q[:, col] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, params


def rtn_quantize(W, bits=4, group_size=128, qparams=_qparams):          # round-to-nearest baseline
    maxq, out = 2 ** bits - 1, torch.empty_like(W)
    for c in range(0, W.shape[1], group_size):
        s, z = qparams(W[:, c:c + group_size], maxq)
        out[:, c:c + group_size] = _q(W[:, c:c + group_size], s.unsqueeze(1), z.unsqueeze(1), maxq)
    return out
# ---- end research core


def q40_params(w, maxq):         # llama.cpp Q4_0 grid: d = (signed absmax) / -8 stored as fp16, code = round(x/d) + 8
    idx = w.abs().argmax(1, keepdim=True)
    d = (w.gather(1, idx).squeeze(1) / -8.0).half().float()
    d = torch.where(d == 0, torch.full_like(d, 1e-8), d)
    return d, torch.full_like(d, 8.0)


# ---- reproduce the reference test (cores/test_cores.py, same seed and shapes)
torch.manual_seed(0)
Xs = torch.randn(2048, 256) @ (torch.randn(256, 256) * 0.2 + torch.eye(256))
Ws = torch.randn(128, 256)
t_ref, (Qs, _) = cpu_min(lambda: gptq_quantize(Ws, Xs, bits=3))
e_g = float((Xs @ (Qs - Ws).T).pow(2).mean()); e_r = float((Xs @ (rtn_quantize(Ws, bits=3) - Ws).T).pow(2).mean())
print(f"[reference test 256x128, 3-bit g128] GPTQ out-MSE {e_g:.2f} vs RTN {e_r:.2f}; GPTQ CPU {t_ref:.3f}s (min of 5)")

# ---- 1. train the tiny LM through NNx
corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)
lm = make_lm(tok)
run = train_lm(lm, tr, va, epochs=6)
print(f"[LM] {sum(p.numel() for p in lm.net.parameters())} params, fp32 val ppl {ppl(lm, va):.4f}")
calib = tr_seqs[:64]                                   # 64 x 32 = 2048 calibration tokens


# ---- 2. calibration capture: H = 2 X^T X / n for every selected Linear
# not in NNx yet: no activation-capture utility over named modules (P-CALIB-CAPTURE); raw forward hooks
def capture_hessians(net, forward, targets):
    stats, hooks = {}, []
    for name, mod in targets:
        stats[name] = [torch.zeros(mod.in_features, mod.in_features), 0]
        def hook(m, inp, out, name=name):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            s = stats[name]; s[0] += 2 * x.T @ x; s[1] += x.shape[0]
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            forward()
    finally:
        for h in hooks:
            h.remove()
    return {n: s[0] / s[1] for n, s in stats.items()}


def quantize_lm(model, method, bits, group=32, qparams=_qparams):
    """Sequential over blocks (official GPTQ order): block b's inputs come from the already-quantized blocks < b."""
    n_blocks = len(model.net.blocks)
    for b in range(n_blocks):
        targets = linears(model.net, f"blocks.{b}.*")
        H = capture_hessians(model.net, lambda: model.net(calib), targets) if method == "gptq" else {}
        with torch.no_grad():
            for name, mod in targets:
                if method == "gptq":
                    Q, prm = gptq_quantize(mod.weight, H=H[name], bits=bits, group_size=group, qparams=qparams)
                    mod.q_scales = torch.stack([sc for sc, _ in prm], 1)     # kept for packing (plain attribute)
                else:
                    Q = rtn_quantize(mod.weight, bits=bits, group_size=group, qparams=qparams)
                mod.weight.copy_(Q)
    return model


for bits, group in ((4, 32), (3, 32), (3, 64), (2, 32), (2, 64)):
    r = {mt: quantize_lm(reload_last(run, tok), mt, bits, group) for mt in ("rtn", "gptq")}  # fresh NNx copies
    print(f"[LM asym {bits}-bit g{group}, blocks.* quantized, lm_head fp32] ppl RTN {ppl(r['rtn'], va):.4f} "
          f"GPTQ {ppl(r['gptq'], va):.4f} | KL(fp||q) RTN {kl_to(lm, r['rtn'], va_seqs):.2e} GPTQ {kl_to(lm, r['gptq'], va_seqs):.2e}")

# layer-level check on the real NNx layers: GPTQ output error < RTN output error for every layer (4-bit)
m0 = reload_last(run, tok)
H0 = capture_hessians(m0.net, lambda: m0.net(calib), linears(m0.net, "blocks.0.*"))
for name, mod in linears(m0.net, "blocks.0.*"):
    Wl, Hl = mod.weight.detach(), H0[name]
    err = lambda Qw: float(torch.einsum("oi,ij,oj->", Qw - Wl, Hl, Qw - Wl))   # = 2/n * ||X (Q-W)^T||^2
    print(f"  {name:22s} GPTQ/RTN output-error ratio {err(gptq_quantize(Wl, H=Hl, bits=4, group_size=32)[0]) / err(rtn_quantize(Wl, 4, 32)):.3f}")

# ---- 3. existing NNx / torchao paths for comparison
t_i8, q8 = cpu_min(lambda: nnx.quantize_int8(lm))
print(f"[NNx quantize_int8] ppl {ppl(q8, va):.4f} KL {kl_to(lm, q8, va_seqs):.2e}  CPU {t_i8:.3f}s  (torchao Int8Tensor)")
from torchao.quantization import quantize_, IntxWeightOnlyConfig
from torchao.quantization.granularity import PerGroup
mi4 = reload_last(run, tok)
quantize_(mi4.net, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
          filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn != "lm_head")  # not in NNx yet: no int4 PTQ
print(f"[torchao IntxWeightOnly int4 g32 (RTN, sym) via raw quantize_] ppl {ppl(mi4, va):.4f} KL {kl_to(lm, mi4, va_seqs):.2e}")

# ---- 4. GPTQ on the Q4_0 grid -> pack llama.cpp Q4_0 blocks -> gguf.quants.dequantize must give back GPTQ weights
gq = quantize_lm(reload_last(run, tok), "gptq", 4, qparams=q40_params)
rq = quantize_lm(reload_last(run, tok), "rtn", 4, qparams=q40_params)


def pack_q4_0(Wq, d):            # not in NNx yet: NNx has no packed-int container / GGUF quantized writer
    out, in_ = Wq.shape            # d: (out, in/32) the fp16-exact scales GPTQ used
    blk = Wq.detach().reshape(out, in_ // 32, 32)
    dd = torch.where(d == 0, torch.ones_like(d), d).unsqueeze(-1)
    codes = torch.clamp(torch.round(blk / dd) + 8, 0, 15).to(torch.uint8)
    qs = (codes[..., :16] | (codes[..., 16:] << 4)).numpy()
    raw = np.concatenate([d.half().numpy().view(np.uint8).reshape(out, in_ // 32, 2), qs], axis=-1)
    return raw.reshape(out, -1)


worst, nbytes, nfp = 0.0, 0, 0
for name, mod in linears(gq.net, "blocks.*"):
    raw = pack_q4_0(mod.weight, mod.q_scales)
    back = gguf.quants.dequantize(raw, GQ.Q4_0)
    worst = max(worst, float(np.abs(back - mod.weight.detach().numpy()).max()))
    nbytes += raw.nbytes; nfp += mod.weight.numel() * 4
print(f"[GPTQ on Q4_0 grid] ppl {ppl(gq, va):.4f} KL {kl_to(lm, gq, va_seqs):.2e} vs Q4_0-RTN ppl {ppl(rq, va):.4f} "
      f"KL {kl_to(lm, rq, va_seqs):.2e}; packed Q4_0 {nbytes} B vs fp32 {nfp} B "
      f"({nfp / nbytes:.2f}x); max|gguf.dequantize(packed) - GPTQ weight| = {worst:.2e}")
rq2 = reload_last(run, tok)                           # the usual export path: re-quantize fp weights with gguf.quants
with torch.no_grad():
    for name, mod in linears(gq.net, "blocks.*"):
        w = mod.weight.detach().numpy()
        dict(linears(rq2.net, "blocks.*"))[name].weight.copy_(torch.from_numpy(
            gguf.quants.dequantize(gguf.quants.quantize(w, GQ.Q4_0), GQ.Q4_0)))
print(f"[re-quantizing the GPTQ fp weights with gguf.quants Q4_0 instead] ppl {ppl(rq2, va):.4f} KL {kl_to(lm, rq2, va_seqs):.2e}")

# ---- 5. persistence and export through NNx
d = tempfile.mkdtemp()
gq.save_pretrained(d)
back = GenerativeNNModel.from_pretrained(d)
print(f"[NNx save_pretrained -> from_pretrained] ppl {ppl(back, va):.4f} (fp32 container: "
      f"{sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))} B on disk; no recipe needed, codes not kept)")
for qn in ("F16", "Q4_0"):
    try:
        p = nnx.interop.write_gguf(gq.net, tok, os.path.join(d, f"m_{qn}.gguf"), quantization=qn)
        print(f"[NNx write_gguf {qn}] {os.path.getsize(p)} B")
    except Exception as e:
        print(f"[NNx write_gguf {qn}] refused: {type(e).__name__}: {str(e).splitlines()[0][:110]}")
try:
    q8.save_pretrained(tempfile.mkdtemp())
except ValueError as e:
    print(f"[NNx save_pretrained of quantize_int8 model] refused: {str(e)[:120]}...")

# ---- 6. MLP classifier through NNx: GPTQ vs RTN at 3 and 2 bits
g = torch.Generator().manual_seed(1)
A = torch.randn(32, 32, generator=g) * 0.3 + torch.eye(32); A[:, :4] *= 6        # correlated inputs, 4 large features
Xm = torch.randn(1536, 32, generator=g) @ A
ym = (Xm @ torch.randn(32, 4, generator=g)).argmax(1)
mtr = DataLoader(TensorDataset(Xm[:1024], ym[:1024]), batch_size=64, shuffle=True)
mva = DataLoader(TensorDataset(Xm[1024:], ym[1024:]), batch_size=256)
mlp = NNModel(net_params=NNParams(input_dim=32, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0,
                                  activation=Activations.RELU), params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
mrun = quiet(mlp.train, params=NNTrainParams(n_epochs=15, train_loader=mtr, val_loader=mva, seed=0, overwrite_existing=True,
                                             optim=NNOptimParams.builder().adam(max_lr=3e-3).build()))
acc = lambda m: m.evaluate(mva).accuracy
line = f"[MLP 32-128-128-4] fp32 acc {acc(mlp):.3f}"
for bits in (3, 2):
    for method in ("rtn", "gptq"):
        mm = NNModel.from_checkpoint(NNCheckpoint.load(run=mrun.id, type=Checkpoints.LAST))
        for name, mod in linears(mm.net, "layers.*"):        # sequential: each layer sees quantized predecessors
            with torch.no_grad():
                if method == "gptq":
                    Hm = capture_hessians(mm.net, lambda: mm.net(Xm[:1024]), [(name, mod)])[name]
                    mod.weight.copy_(gptq_quantize(mod.weight, H=Hm, bits=bits, group_size=32)[0])
                else:
                    mod.weight.copy_(rtn_quantize(mod.weight, bits, 32))
        line += f"  {method.upper()}-{bits}b {acc(mm):.3f}"
print(line)

# ---- 7. CPU cost of the transform (min of 5): NNx-today pipeline vs the raw reference pipeline at the same shapes
def raw_reference():             # what the research script does: hooks + GPTQ on a deep-copied nn.Module
    net = copy.deepcopy(lm.net)
    for b in range(len(net.blocks)):
        tg = linears(net, f"blocks.{b}.*")
        Hs = capture_hessians(net, lambda: net(calib), tg)
        with torch.no_grad():
            for name, mod in tg:
                mod.weight.copy_(gptq_quantize(mod.weight, H=Hs[name], bits=4, group_size=32)[0])
    return net
t_raw, _ = cpu_min(raw_reference)
t_nnx, _ = cpu_min(lambda: quantize_lm(reload_last(run, tok), "gptq", 4))
t_copy, _ = cpu_min(lambda: reload_last(run, tok))
print(f"[CPU, LM 10 Linears, 2048 calib tokens] raw reference {t_raw:.3f}s | NNx-today {t_nnx:.3f}s "
      f"(of which NNx from_checkpoint copy {t_copy:.3f}s)")
