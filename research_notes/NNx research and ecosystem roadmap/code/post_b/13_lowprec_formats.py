"""13 FP8 / MXFP4 / NVFP4 on an NNx LM, simulated on CPU (NNx today). Weight-only and weight+activation fake
quantization of every block Linear of an NNx-trained LM with the reference cores, cross-checked against two independent
implementations (gguf-py MXFP4 and torchao NVFP4 / Float8 tensors), perplexity / KL vs fp32, NNx persistence, and
which torchao paths refuse on this CPU (the real kernels need Hopper / Blackwell GPUs)."""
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


# ---- research core: cores/c10_fp4.py (verbatim)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def round_e2m1(x, stochastic=False):
    mag = x.abs().clamp(max=6.0)
    hi_idx = torch.searchsorted(E2M1, mag.contiguous()).clamp(max=7)
    lo_idx = (hi_idx - 1).clamp(min=0)
    lo, hi = E2M1[lo_idx], E2M1[hi_idx]
    frac = (mag - lo) / (hi - lo).clamp(min=1e-12)
    up = torch.rand_like(mag) < frac if stochastic else frac > 0.5
    return torch.where(up, hi, lo) * x.sign()


def mxfp4_fake_quant(x, block=32):
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    scale = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2)
    return (round_e2m1(xb / scale) * scale).reshape(x.shape)


def nvfp4_fake_quant(x, block=16, stochastic=False):
    xb = x.reshape(-1, block).float()
    g = 448.0 * 6.0 / x.abs().max().clamp(min=1e-12)
    s_blk = (xb.abs().amax(-1, keepdim=True) / 6.0 * g)
    s_blk = s_blk.to(torch.float8_e4m3fn).float()
    scale = (s_blk / g).clamp(min=1e-12)
    return (round_e2m1(xb / scale, stochastic) * scale).reshape(x.shape).to(x.dtype)
# ---- end research core


def fp8_fake_quant(x):           # FP8 E4M3, one scale per row (amax -> 448), cast through torch.float8_e4m3fn
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
    return (x / s).to(torch.float8_e4m3fn).float() * s


FORMATS = {"FP8-E4M3/row": fp8_fake_quant, "MXFP4/32": mxfp4_fake_quant, "NVFP4/16": nvfp4_fake_quant}

x = torch.randn(64, 128, generator=torch.Generator().manual_seed(0))
print("[reference test, Gaussian 64x128] rel. error " +
      "  ".join(f"{k} {float((f(x) - x).norm() / x.norm()):.4f}" for k, f in FORMATS.items()))
gx = gguf.quants.dequantize(gguf.quants.quantize(x.numpy(), GQ.MXFP4), GQ.MXFP4)
print(f"[cross-check] gguf-py MXFP4 vs reference MXFP4 core: max|diff| {np.abs(gx - mxfp4_fake_quant(x).numpy()).max():.2e}, "
      f"identical elements {float((gx == mxfp4_fake_quant(x).numpy()).mean()):.4f}")

# ---- 1. NNx LM
corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)
lm = make_lm(tok)
run = train_lm(lm, tr, va, epochs=6)
print(f"[LM] fp32 val ppl {ppl(lm, va):.4f}")
try:
    nnx.PrecisionPolicy("fp8")
except ValueError as e:
    print(f"[NNx PrecisionPolicy('fp8')] refused: {e}")


def weight_fq(model, fq):        # not in NNx yet: no low-precision-format option (P-QUANT-REGISTRY 'fp8'/'mxfp4'/'nvfp4')
    with torch.no_grad():
        for _, mod in linears(model.net, "blocks.*"):
            mod.weight.copy_(fq(mod.weight))
    return model


def act_fq(model, fq):           # per-block fake quantization of every block Linear input (forward pre-hooks)
    for _, mod in linears(model.net, "blocks.*"):
        mod.register_forward_pre_hook(lambda m, a: (fq(a[0]),))
    return model


for name, fq in FORMATS.items():
    w = weight_fq(reload_last(run, tok), fq)
    wa = act_fq(weight_fq(reload_last(run, tok), fq), fq)
    print(f"[LM {name:12s}] W-only ppl {ppl(w, va):.4f} KL {kl_to(lm, w, va_seqs):.2e} | "
          f"W+A ppl {ppl(wa, va):.4f} KL {kl_to(lm, wa, va_seqs):.2e}")
sto = act_fq(weight_fq(reload_last(run, tok), nvfp4_fake_quant), lambda a: nvfp4_fake_quant(a, stochastic=True))
print(f"[LM NVFP4 W + stochastic-rounded A] ppl {ppl(sto, va):.4f} KL {kl_to(lm, sto, va_seqs):.2e} "
      f"(NVIDIA uses stochastic rounding for gradients only)")

# ---- 2. the same formats through torchao on this CPU (raw quantize_: NNx exposes only Int8WeightOnlyConfig)
from torchao.quantization import quantize_, Float8WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig
from torchao.quantization.granularity import PerRow
from torchao.prototype.mx_formats import (NVFP4WeightOnlyConfig, NVFP4DynamicActivationNVFP4WeightConfig,
                                          MXDynamicActivationMXWeightConfig)
only_blocks = lambda mod, fqn: isinstance(mod, nn.Linear) and fqn.startswith("blocks.")
for label, cfg, dtype in (("Float8WeightOnly", Float8WeightOnlyConfig(), torch.float32),
                          ("NVFP4WeightOnly", NVFP4WeightOnlyConfig(), torch.float32),
                          ("Float8DynamicActivationFloat8Weight", Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()), torch.float32),
                          ("NVFP4DynamicActivationNVFP4Weight", NVFP4DynamicActivationNVFP4WeightConfig(), torch.float32),
                          ("MXDynamicActivationMXWeight(fp4)", MXDynamicActivationMXWeightConfig(
                              activation_dtype=torch.float4_e2m1fn_x2, weight_dtype=torch.float4_e2m1fn_x2), torch.bfloat16)):
    m = reload_last(run, tok)
    try:
        m.net.to(dtype)
        quantize_(m.net, cfg, filter_fn=only_blocks)
        m.net.float() if dtype != torch.float32 else None
        print(f"[torchao {label} on CPU] ppl {ppl(m, va):.4f} KL {kl_to(lm, m, va_seqs):.2e} "
              f"weight type {type(m.net.blocks[0].ffn.w1.weight).__name__}")
        if label == "NVFP4WeightOnly":
            w_ao = m.net.blocks[0].ffn.w1.weight.dequantize().float()
            w_ref = nvfp4_fake_quant(lm.net.blocks[0].ffn.w1.weight.detach())
            print(f"  cross-check torchao NVFP4 vs reference core on blocks.0.ffn.w1: identical elements "
                  f"{float((w_ao == w_ref).float().mean()):.4f}, max|diff| {float((w_ao - w_ref).abs().max()):.2e}")
        if label == "Float8WeightOnly":
            try:
                m.save_pretrained(tempfile.mkdtemp())
            except ValueError as e:
                print(f"  NNx save_pretrained of the torchao model refused: {str(e)[:100]}...")
    except Exception as e:
        print(f"[torchao {label} on CPU] {type(e).__name__}: {str(e).splitlines()[0][:110]}")

# ---- 3. NNx persistence of the simulated model (fake-quant values in plain fp32 tensors) and export
nv = weight_fq(reload_last(run, tok), nvfp4_fake_quant)
dd = tempfile.mkdtemp()
nv.save_pretrained(dd)
print(f"[NNx save_pretrained -> from_pretrained, NVFP4-simulated] ppl {ppl(GenerativeNNModel.from_pretrained(dd), va):.4f} == "
      f"{ppl(nv, va):.4f} (fp32 container; the 4-bit codes are not stored)")
mx_bytes = sum(gguf.quants.quantize(m.weight.detach().numpy(), GQ.MXFP4).nbytes for _, m in linears(lm.net, "blocks.*"))
fp_bytes = sum(m.weight.numel() * 4 for _, m in linears(lm.net, "blocks.*"))
print(f"[bytes, block weights] fp32 {fp_bytes} | GGUF MXFP4 (gguf-py, pure Python) {mx_bytes} ({fp_bytes / mx_bytes:.2f}x); "
      f"NNx write_gguf supports {nnx.interop.gguf.SUPPORTED_QUANTIZATIONS} only")

# ---- 4. CPU cost (min of 5): reference fake-quant of all block weights vs torchao quantize_
for name, fq in FORMATS.items():
    t_ref, _ = cpu_min(lambda: weight_fq(type("M", (), {"net": copy.deepcopy(lm.net)})(), fq))
    print(f"[CPU {name:12s}] reference fake-quant (incl. deepcopy) {t_ref * 1e3:.1f} ms", end="")
    if name == "NVFP4/16":
        t_ao, _ = cpu_min(lambda: quantize_(copy.deepcopy(lm.net), NVFP4WeightOnlyConfig(), filter_fn=only_blocks))
        print(f" | torchao NVFP4WeightOnly quantize_ (incl. deepcopy) {t_ao * 1e3:.1f} ms", end="")
    if name == "FP8-E4M3/row":
        t_ao, _ = cpu_min(lambda: quantize_(copy.deepcopy(lm.net), Float8WeightOnlyConfig(), filter_fn=only_blocks))
        print(f" | torchao Float8WeightOnly quantize_ (incl. deepcopy) {t_ao * 1e3:.1f} ms", end="")
    print()
def paired_min(fa, fb, repeats=9):  # interleaved A/B timing (the box is shared): min CPU seconds of each
    ta, tb = [], []
    fa(); fb()                                                    # warm-up
    for _ in range(repeats):
        ta.append(cpu_min(fa, 1)[0]); tb.append(cpu_min(fb, 1)[0])
    return min(ta), min(tb)


xb = va_seqs[:64]
t32, tnv = paired_min(lambda: lm.net(xb), lambda: nv.net(xb))
print(f"[CPU forward, 64x32 tokens, interleaved min of 9] fp32: {t32 * 1e3:.1f} ms | NVFP4 fake-quant W (fp32 storage, "
      f"identical arithmetic): {tnv * 1e3:.1f} ms")
m_ao = reload_last(run, tok); quantize_(m_ao.net, NVFP4WeightOnlyConfig(), filter_fn=only_blocks)
t32, tao = paired_min(lambda: lm.net(xb), lambda: m_ao.net(xb))
print(f"[CPU forward, 64x32 tokens, interleaved min of 9] fp32: {t32 * 1e3:.1f} ms | torchao NVFP4WeightOnly "
      f"(dequantize per call): {tao * 1e3:.1f} ms")
