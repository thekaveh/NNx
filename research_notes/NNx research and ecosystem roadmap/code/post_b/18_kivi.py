"""18 KIVI 2-bit KV-cache quantization on an NNx LM (NNx today): an NNx-trained causal LM decodes one token at a time
through NNx's TransformerNN.forward_with_cache while its KV history lives in the reference KIVICache (keys per-channel,
values per-token, a full-precision residual); teacher-forced perplexity / KL vs the fp32 cache, greedy agreement,
cache bytes and CPU tokens/s, plus an ablation that quantizes keys per-token, and where NNx's cache API refuses."""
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

# ---- research core: cores/c15_kivi.py (verbatim)
def _quant(x, bits, dim):                            # asymmetric min-max along `dim`
    mn, mx = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp(min=1e-8)
    return ((x - mn) / scale).round().clamp(0, 2 ** bits - 1).to(torch.uint8), scale, mn


def _dequant(q, scale, mn):
    return q.float() * scale + mn


class KIVICache:
    """Per-layer cache for k, v of shape (B, H, T, D)."""
    def __init__(self, bits=2, group=32):
        self.bits, self.group = bits, group
        self.kq, self.vq = [], []                    # quantised chunks
        self.k_res = self.v_res = None               # full-precision residual

    def append(self, k, v):
        cat = lambda a, b: b if a is None else torch.cat([a, b], dim=-2)
        self.k_res, self.v_res = cat(self.k_res, k), cat(self.v_res, v)
        while self.k_res.shape[-2] >= self.group:    # flush a full group of tokens
            kc, self.k_res = self.k_res[..., : self.group, :], self.k_res[..., self.group:, :]
            vc, self.v_res = self.v_res[..., : self.group, :], self.v_res[..., self.group:, :]
            self.kq.append(_quant(kc, self.bits, dim=-2))   # per-channel over tokens
            self.vq.append(_quant(vc, self.bits, dim=-1))   # per-token over channels

    def get(self):
        ks = [_dequant(*c) for c in self.kq] + [self.k_res]
        vs = [_dequant(*c) for c in self.vq] + [self.v_res]
        return torch.cat(ks, dim=-2), torch.cat(vs, dim=-2)
# ---- end research core


class PerTokenKeyCache(KIVICache):   # ablation (the KIVI paper's point): keys quantized per-token, like values
    def append(self, k, v):
        cat = lambda a, b: b if a is None else torch.cat([a, b], dim=-2)
        self.k_res, self.v_res = cat(self.k_res, k), cat(self.v_res, v)
        while self.k_res.shape[-2] >= self.group:
            kc, self.k_res = self.k_res[..., : self.group, :], self.k_res[..., self.group:, :]
            vc, self.v_res = self.v_res[..., : self.group, :], self.v_res[..., self.group:, :]
            self.kq.append(_quant(kc, self.bits, dim=-1))       # <- per token (the only change)
            self.vq.append(_quant(vc, self.bits, dim=-1))

# ---- reference test (cores/test_cores.py section 15: a key outlier channel x10)
torch.manual_seed(0)
ks, vs = torch.randn(1, 2, 20, 16), torch.randn(1, 2, 20, 16); ks[..., 0] *= 10
rel = lambda a, b: round(float((a - b).norm() / b.norm()), 3)
for label, c in (("KIVI-2", KIVICache(bits=2, group=8)), ("KIVI-4", KIVICache(bits=4, group=8)),
                 ("per-token keys 2-bit", PerTokenKeyCache(bits=2, group=8))):
    for t in range(20):
        c.append(ks[..., t:t + 1, :], vs[..., t:t + 1, :])
    k_hat, v_hat = c.get()
    print(f"[reference test {label:20s}] shapes {tuple(k_hat.shape)}, {len(c.kq)} quantized groups, residual "
          f"{c.k_res.shape[-2]} | rel. error k {rel(k_hat, ks)} v {rel(v_hat, vs)}")

# ---- 1. NNx LM (context 128) and an fp32 reference
corpus = [sentence() for _ in range(1600)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=64)
lm = make_lm(tok, n_layers=2, d_model=64, n_heads=4, max_seq_len=128)
train_lm(lm, tr, va, epochs=5)
net = lm.net.eval()
EV = va_seqs[:32]
with torch.no_grad():
    full = F.cross_entropy(net(EV)[:, :-1].reshape(-1, net.lm_head.out_features), EV[:, 1:].reshape(-1))
print(f"[LM] {sum(p.numel() for p in net.parameters())} params; NNx CausalLMEval val ppl {ppl(lm, va):.4f}; "
      f"eval slice ({EV.shape[0]} x {EV.shape[1]} tokens) full-forward ppl {math.exp(float(full)):.4f}")


# ---- 2. decode through NNx forward_with_cache with the KV history held in a cache object
@torch.no_grad()
def cached_decode(net, seqs, make_cache=None):
    """Teacher-forced decode, one token per forward_with_cache call. make_cache=None keeps NNx's own (k, v) tuples;
    otherwise each layer's history lives in make_cache() and is dequantized on read before every step.
    not in NNx yet: forward_with_cache takes only full-precision (k, v) tensors of the model dtype
    (transformer_nn.py:141-182) and returns the concatenated fp cache, so the quantized store is kept outside NNx and
    re-materialized every step (P-KV-QUANT: a KVCache object owned by the attention layer)."""
    caches = [make_cache() for _ in net.blocks] if make_cache else None
    kv, logps = None, []
    for t in range(seqs.shape[1] - 1):
        past = None if t == 0 else ([c.get() for c in caches] if caches else kv)
        logits, new = net.forward_with_cache(seqs[:, t:t + 1], past)
        if caches:
            for c, (k, v) in zip(caches, new):
                c.append(k[..., -1:, :], v[..., -1:, :])         # only the new token's k, v
        else:
            kv = new
        logps.append(logits[:, -1].log_softmax(-1))
    return torch.stack(logps, 1), caches                          # (B, T-1, V)


def nll(logps, seqs):
    return float(-logps.gather(-1, seqs[:, 1:, None]).mean())


lp_fp, _ = cached_decode(net, EV)
print(f"[fp32 cache via forward_with_cache] ppl {math.exp(nll(lp_fp, EV)):.4f} (matches full forward: "
      f"{abs(nll(lp_fp, EV) - float(full)) < 1e-5})")
with torch.no_grad():
    _, kv_all = net.forward_with_cache(EV, None)
for li, (k, v) in enumerate(kv_all):
    amax_k, amax_v = k.abs().amax((0, 2)), v.abs().amax((0, 2))   # per (head, channel)
    print(f"[layer {li} cache stats] key channel amax max/median {float(amax_k.max() / amax_k.median()):.2f} | "
          f"value channel amax max/median {float(amax_v.max() / amax_v.median()):.2f}")

CONFIGS = {
    "KIVI-4 g16": lambda: KIVICache(bits=4, group=16),
    "KIVI-2 g32": lambda: KIVICache(bits=2, group=32),
    "KIVI-2 g16": lambda: KIVICache(bits=2, group=16),
    "KIVI-2 g8": lambda: KIVICache(bits=2, group=8),
    "per-token keys 2-bit g16": lambda: PerTokenKeyCache(bits=2, group=16),
    "per-token keys 4-bit g16": lambda: PerTokenKeyCache(bits=4, group=16),
}


def cache_bytes(caches, code_bits=None, side_bytes=2):
    """Bytes held: packed codes + fp16 scale/min per group-channel (keys) or per token (values) + fp16 residual."""
    tot = 0
    for c in caches:
        for (qk, sk, mk), (qv, sv, mv) in zip(c.kq, c.vq):
            tot += (qk.numel() + qv.numel()) * (code_bits or c.bits) / 8
            tot += (sk.numel() + mk.numel() + sv.numel() + mv.numel()) * side_bytes
        tot += (c.k_res.numel() + c.v_res.numel()) * side_bytes
    return tot


fp16_bytes = sum((k[:, :, :-1].numel() + v[:, :, :-1].numel()) * 2 for k, v in kv_all)   # same T-1 tokens, fp16
kl = lambda lq: float((lp_fp.exp() * (lp_fp - lq)).sum(-1).mean())
for label, mk in CONFIGS.items():
    lq, caches = cached_decode(net, EV, mk)
    agree = float((lq.argmax(-1) == lp_fp.argmax(-1)).float().mean())
    print(f"[{label:24s}] ppl {math.exp(nll(lq, EV)):.4f}  KL {kl(lq):.2e}  top-1 agreement {agree:.4f} | cache at "
          f"T={EV.shape[1] - 1}: {cache_bytes(caches) / 1024:.1f} KiB vs fp16 {fp16_bytes / 1024:.1f} KiB "
          f"({fp16_bytes / cache_bytes(caches):.2f}x)")


# ---- 3. greedy generation with a KIVI cache vs NNx generate(temperature=0)
@torch.no_grad()
def greedy(net, prompt_ids, n_new, make_cache=None):
    ids = torch.tensor([prompt_ids])
    caches = [make_cache() for _ in net.blocks] if make_cache else None
    logits, kv = net.forward_with_cache(ids, None)
    if caches:
        for c, (k, v) in zip(caches, kv):
            c.append(k, v)
    out = list(prompt_ids)
    for _ in range(n_new):
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        past = [c.get() for c in caches] if caches else kv
        logits, kv = net.forward_with_cache(torch.tensor([[nxt]]), past)
        if caches:
            for c, (k, v) in zip(caches, kv):
                c.append(k[..., -1:, :], v[..., -1:, :])
    return out


PROMPTS = ["the big", "the old fox", "the cat sees", "the lazy cow likes", "the happy bird"]
ref = [lm.generate(p, max_new_tokens=96, temperature=0.0) for p in PROMPTS]
print(f"[greedy, fp32 cache loop == NNx generate(temperature=0), 5 prompts x 96 tokens] "
      f"{[tok.decode(greedy(net, tok.encode(p), 96)) == r for p, r in zip(PROMPTS, ref)]}")
for label in ("KIVI-2 g16", "KIVI-2 g8", "per-token keys 2-bit g16"):
    outs = [greedy(net, tok.encode(p), 96, CONFIGS[label]) for p in PROMPTS]
    refs = [greedy(net, tok.encode(p), 96) for p in PROMPTS]
    first_div = [next((i for i, (a, b) in enumerate(zip(o, r_)) if a != b), len(o)) - len(tok.encode(p))
                 for o, r_, p in zip(outs, refs, PROMPTS)]
    print(f"[greedy {label:24s}] identical {[o == r_ for o, r_ in zip(outs, refs)]}, new tokens before first "
          f"divergence {first_div}")

# ---- 4. what NNx's cache API accepts
c = KIVICache(bits=2, group=16)
_, kv1 = net.forward_with_cache(EV[:1, :20], None)
for k, v in kv1[:1]:
    c.append(k, v)
for label, past in (("a KIVICache object per layer", [c, c]),
                    ("uint8 codes as (k, v)", [(c.kq[0][0], c.vq[0][0])] * 2),
                    ("float16 (k, v)", [(kk.half(), vv.half()) for kk, vv in kv1])):
    try:
        net.forward_with_cache(EV[:1, 20:21], past)
        print(f"[forward_with_cache({label})] accepted")
    except Exception as e:
        print(f"[forward_with_cache({label})] {type(e).__name__}: {e}")


# ---- 5. CPU tokens/s (interleaved min of 9): greedy decode of 96 new tokens, batch 1 and batch 16
@torch.no_grad()
def decode_batch(net, B, n_new, make_cache=None):
    ids = EV[:B, :8]
    caches = [make_cache() for _ in net.blocks] if make_cache else None
    logits, kv = net.forward_with_cache(ids, None)
    if caches:
        for c, (k, v) in zip(caches, kv):
            c.append(k, v)
    for _ in range(n_new):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        past = [c.get() for c in caches] if caches else kv
        logits, kv = net.forward_with_cache(nxt, past)
        if caches:
            for c, (k, v) in zip(caches, kv):
                c.append(k[..., -1:, :], v[..., -1:, :])


def paired_min(fa, fb, repeats=9):  # interleaved A/B timing (the box is shared): min CPU seconds of each
    ta, tb = [], []
    fa(); fb()                                                    # warm-up
    for _ in range(repeats):
        ta.append(cpu_min(fa, 1)[0]); tb.append(cpu_min(fb, 1)[0])
    return min(ta), min(tb)


NEW = 96
for B in (1, 16):
    t_fp, t_k2 = paired_min(lambda: decode_batch(net, B, NEW), lambda: decode_batch(net, B, NEW, CONFIGS["KIVI-2 g16"]))
    print(f"[CPU tok/s, batch {B:2d}, {NEW} new tokens, min of 9 interleaved] fp32 NNx cache {B * NEW / t_fp:8.0f} | "
          f"KIVI-2 g16 (dequantize-on-read every step) {B * NEW / t_k2:8.0f} ({t_k2 / t_fp:.2f}x the time)")
t_nnx, _ = cpu_min(lambda: lm.generate("the big", max_new_tokens=NEW, temperature=0.0), 9)
print(f"[CPU tok/s, batch 1] NNx generate(temperature=0) {NEW / t_nnx:8.0f}")
