"""12 BitNet b1.58 on an NNx TransformerNN (NNx today): train a ternary-weight / int8-activation LM from scratch through
NNx's own loop (BitLinear swapped into every block Linear), compare with an fp32 LM trained identically, check what
NNx checkpoints rebuild, pack the ternary codes (2-bit and GGUF TQ2_0 / TQ1_0 bytes), and compare with NNx's own QAT."""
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


# ---- research core: cores/c09_bitnet.py (verbatim)
def activation_quant(x):                             # per-token absmax -> int8 grid
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    return (x * scale).round().clamp(-128, 127) / scale


def weight_quant(w):                                 # per-tensor absmean -> {-1, 0, +1}
    scale = 1.0 / w.abs().mean().clamp(min=1e-5)
    return (w * scale).round().clamp(-1, 1) / scale


class BitLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False, eps=1e-6):
        super().__init__(in_features, out_features, bias=bias)
        self.norm = nn.RMSNorm(in_features, eps=eps)

    def forward(self, x):
        x = self.norm(x)
        x_q = x + (activation_quant(x) - x).detach()
        w_q = self.weight + (weight_quant(self.weight) - self.weight).detach()
        return F.linear(x_q, w_q, self.bias)


def swap_to_bitlinear_(module: nn.Module, skip=("lm_head",), cls=BitLinear):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name not in skip:
            bl = cls(child.in_features, child.out_features, bias=child.bias is not None)
            bl.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                bl.bias.data.copy_(child.bias.data)
            setattr(module, name, bl)
        else:
            swap_to_bitlinear_(child, skip, cls)
# ---- end research core


class BitLinearNoNorm(BitLinear):    # same quantized forward without the inner RMSNorm: no extra state_dict key
    def __init__(self, in_features, out_features, bias=False):
        nn.Linear.__init__(self, in_features, out_features, bias=bias)

    def forward(self, x):
        x_q = x + (activation_quant(x) - x).detach()
        w_q = self.weight + (weight_quant(self.weight) - self.weight).detach()
        return F.linear(x_q, w_q, self.bias)


# ---- reference test (cores/test_cores.py section 9: one BitLinear(16, 4) fits a linear map, 200 Adam steps)
torch.manual_seed(0)
bl = BitLinear(16, 4)
levels = sorted(set((weight_quant(bl.weight) * (1 / bl.weight.abs().mean())).round().flatten().tolist()))
Xb, Wt = torch.randn(256, 16), torch.randn(16, 4); Yb = Xb @ Wt
opt = torch.optim.Adam(bl.parameters(), lr=1e-2); l0 = None
for i in range(200):
    loss = F.mse_loss(bl(Xb), Yb); l0 = l0 or float(loss); opt.zero_grad(); loss.backward(); opt.step()
seq = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)); swap_to_bitlinear_(seq)
print(f"[reference test] ternary levels {levels}; toy regression MSE {l0:.3f} -> {float(loss):.3f}; swapped "
      f"{[type(m).__name__ for m in seq]}")

corpus = [sentence() for _ in range(1200)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=32)

# ---- 1. fp32 baseline, trained from scratch through NNx
set_seed(0)
fp = make_lm(tok)
run_fp = train_lm(fp, tr, va, epochs=8, lr=3e-3, data_id="fp32")
print(f"[fp32 LM from scratch, 8 epochs] val ppl {ppl(fp, va):.4f}")

# ---- 2. BitNet LM: swap before training. not in NNx yet: no BitLinear / ternary QAT recipe (P-QUANT-REGISTRY)
set_seed(0)
bn = make_lm(tok)
swap_to_bitlinear_(bn.net.blocks)                    # faithful core: BitLinear with its own RMSNorm (SubLN-style)
run_bn = train_lm(bn, tr, va, epochs=8, lr=3e-3, data_id="bitnet")
print(f"[NNx train() with the faithful BitLinear (adds *.norm.weight keys)] accepted; val ppl {ppl(bn, va):.4f}")
try:
    reload_last(run_bn, tok)
except RuntimeError as e:
    print(f"[NNx from_checkpoint of that run] {type(e).__name__}: {str(e).splitlines()[1].strip()[:120]}...")
fixed = make_lm(tok); swap_to_bitlinear_(fixed.net.blocks)   # workaround: rebuild + swap + load the raw state
fixed.net.load_state_dict(NNCheckpoint.load(run=run_bn.id, type=Checkpoints.LAST).net_state)
print(f"[workaround: fresh model + swap + load_state_dict(checkpoint.net_state)] ppl {ppl(fixed, va):.4f}")

set_seed(0)
bn0 = make_lm(tok)
swap_to_bitlinear_(bn0.net.blocks, cls=BitLinearNoNorm)     # same keys as nn.Linear: what NNx cannot tell apart
run_bn0 = train_lm(bn0, tr, va, epochs=8, lr=3e-3, data_id="bitnet_nonorm")
set_seed(0)
bn2 = make_lm(tok); swap_to_bitlinear_(bn2.net.blocks, cls=BitLinearNoNorm)
train_lm(bn2, tr, va, epochs=8, lr=6e-3, data_id="bitnet_lr6e-3")
print(f"[BitNet LM, 8 epochs, val ppl] with inner norm {ppl(bn, va):.4f} | parameter-free lr 3e-3 {ppl(bn0, va):.4f} "
      f"| parameter-free lr 6e-3 {ppl(bn2, va):.4f}  (fp32 {ppl(fp, va):.4f})")
w = bn0.net.blocks[0].ffn.w1.weight
lv = sorted(set((weight_quant(w) / w.abs().mean()).round(decimals=3).flatten().tolist()))
print(f"[BitNet] ternary levels of blocks.0.ffn.w1 (x absmean): {lv}")

# ---- 3. NNx checkpoint round trip of the parameter-free variant: the swap is not recorded, so reload silently
# rebuilds float nn.Linear
re = reload_last(run_bn0, tok)
print(f"[NNx from_checkpoint, parameter-free BitLinear run] Linear types "
      f"{sorted({type(m).__name__ for _, m in re.net.named_modules() if isinstance(m, nn.Linear)})}; "
      f"ppl {ppl(re, va):.4f} vs live {ppl(bn0, va):.4f}  <- silently a different model")
swap_to_bitlinear_(re.net.blocks, cls=BitLinearNoNorm)   # workaround: re-swap by hand after every load
print(f"[manual re-swap after reload] ppl {ppl(re, va):.4f}")
bn = bn0

# ---- 4. deployment bytes: ternary codes, 2-bit packed (plain uint8 tensors NNx could save) and GGUF TQ2_0 / TQ1_0
tern_bytes = fp_bytes = 0
worst = 0.0
for name, mod in linears(bn.net, "blocks.*"):
    W = mod.weight.detach()
    s = W.abs().mean().clamp(min=1e-5)
    codes = (W / s).round().clamp(-1, 1).to(torch.int8) + 1                     # {0,1,2}
    flat = codes.flatten().to(torch.uint8)
    packed = flat[0::4] | (flat[1::4] << 2) | (flat[2::4] << 4) | (flat[3::4] << 6)  # 4 weights / byte
    tern_bytes += packed.numel() + 4
    fp_bytes += W.numel() * 4
    tq = gguf.quants.quantize((codes.float() - 1).mul(s).reshape(-1, 256).numpy(), GQ.TQ2_0)  # rows must be k*256
    back = gguf.quants.dequantize(tq, GQ.TQ2_0).reshape(W.shape)
    worst = max(worst, float(np.abs(back - ((codes.float() - 1) * s).numpy()).max() / float(s)))
tq1 = sum(gguf.quants.quantize(weight_quant(m.weight.detach()).reshape(-1, 256).numpy(), GQ.TQ1_0).nbytes
          for _, m in linears(bn.net, "blocks.*"))
tq2 = sum(gguf.quants.quantize(weight_quant(m.weight.detach()).reshape(-1, 256).numpy(), GQ.TQ2_0).nbytes
          for _, m in linears(bn.net, "blocks.*"))
print(f"[ternary block weights] fp32 {fp_bytes} B | 2-bit packed {tern_bytes} B ({fp_bytes / tern_bytes:.1f}x) | "
      f"GGUF TQ2_0 {tq2} B | TQ1_0 {tq1} B; TQ2_0 round-trip max error {worst:.1e} x scale "
      f"(rows reshaped to 256: llama.cpp TQ types need row length % 256 == 0, NNx d_model=64 rows do not)")
try:
    nnx.interop.write_gguf(bn.net, tok, os.path.join(tempfile.mkdtemp(), "b.gguf"), quantization="TQ2_0")
except Exception as e:
    print(f"[NNx write_gguf TQ2_0] refused: {type(e).__name__}: {str(e).splitlines()[0][:90]}")

# ---- 5. NNx's own low-bit QAT today (torchao 8da4w) on the fp32 LM: recorded, so reload replays it
from nnx import QATLifecycleCallback
qa = reload_last(run_fp, tok)
task = CausalLMTask(vocab_size=tok.vocab_size, alignment="shift_inputs")
try:
    rq = quiet(qa.train, params=NNTrainParams(n_epochs=2, train_loader=tr, val_loader=va, seed=0, data_id="qat",
                                              optim=NNOptimParams.builder().adamw(max_lr=1e-3).build(), overwrite_existing=True),
               objective=task.objective(), eval_step_fn=task.eval_step(), callbacks=[QATLifecycleCallback(groupsize=32)])
    back = reload_last(rq, tok)
    print(f"[NNx QAT 8da4w fine-tune 2 epochs] ppl live {ppl(qa, va):.4f} | from_checkpoint (torchao_qat replayed) "
          f"{ppl(back, va):.4f}; transforms {[t.name for t in NNCheckpoint.load(run=rq.id, type=Checkpoints.LAST).transforms]}")
except Exception as e:
    print(f"[NNx QAT 8da4w on TransformerNN] -> {type(e).__name__}: {str(e)[:200]}")

# ---- 6. CPU cost: one BitNet training step vs one fp32 step (min of 5), same batch, raw forward/backward
xb = tr_seqs[:32]
def step(model):
    def f():
        model.net.zero_grad()
        logits = model.net(xb[:, :-1])
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)).backward()
    return f
t_fp, _ = cpu_min(step(fp)); t_bn, _ = cpu_min(step(bn))
t_train_fp, _ = cpu_min(lambda: train_lm(make_lm(tok), tr, va, epochs=1, data_id="t_fp"), repeats=5)
def bn_epoch():
    m = make_lm(tok); swap_to_bitlinear_(m.net.blocks, cls=BitLinearNoNorm)
    return train_lm(m, tr, va, epochs=1, data_id="t_bn")
t_train_bn, _ = cpu_min(bn_epoch, repeats=5)
print(f"[CPU] fwd+bwd step fp32 {t_fp * 1e3:.1f} ms vs BitNet (fake-quant STE) {t_bn * 1e3:.1f} ms | "
      f"one NNx training epoch fp32 {t_train_fp:.2f}s vs BitNet {t_train_bn:.2f}s (min of 5)")
