"""16 Speculative decoding with two NNx LMs (NNx today): an NNx target LM and a smaller NNx draft LM trained on the
same data; draft-verify decoding over NNx's TransformerNN.forward_with_cache with KV-cache rollback on rejection;
exactness checks (greedy output == NNx generate; sampled token marginals == exact target marginals) and CPU
tokens/s against NNx GenerativeNNModel.generate."""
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

# ---- research core: cores/c13_specdec.py (verbatim; full-recompute reference, used for the toy check only)
@torch.no_grad()
def speculative_step(target, draft, ids, k=4, temperature=1.0, generator=None):
    n, cur, qs = ids.shape[1], ids, []
    for _ in range(k):
        q = (draft(cur)[:, -1] / temperature).softmax(-1)
        tok = torch.multinomial(q, 1, generator=generator)
        qs.append(q[0])
        cur = torch.cat([cur, tok], 1)
    p = (target(cur)[0, n - 1:] / temperature).softmax(-1)
    for i in range(k):
        tok = cur[0, n + i]
        u = torch.rand((), generator=generator)
        if u < (p[i, tok] / qs[i][tok]).clamp(max=1.0):
            continue
        resid = (p[i] - qs[i]).clamp(min=0)
        new = torch.multinomial(resid / resid.sum(), 1, generator=generator)
        return torch.cat([cur[:, : n + i], new.view(1, 1)], 1)
    bonus = torch.multinomial(p[k], 1, generator=generator)
    return torch.cat([cur, bonus.view(1, 1)], 1)
# ---- end research core


# ---- KV-cached draft-verify over NNx nets. not in NNx yet: generate() has no draft model, no cache rollback, returns a
# string only (P-SPEC on top of P-GEN); this loop reuses only TransformerNN.forward_with_cache.
def dist(logits, temperature):
    if temperature == 0:                                   # greedy == sampling from a one-hot distribution
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return (logits / temperature).softmax(-1)


@torch.no_grad()
def spec_generate(tnet, dnet, prompt_ids, max_new, k=4, temperature=1.0, gen=None, stats=None):
    ids = list(prompt_ids)
    _, t_kv = tnet.forward_with_cache(torch.tensor([ids[:-1]]), None)    # caches cover ids[:-1]; ids[-1] is pending
    _, d_kv = dnet.forward_with_cache(torch.tensor([ids[:-1]]), None)
    d_len, n_prompt = len(ids) - 1, len(ids)
    while len(ids) - n_prompt < max_new:
        base = len(ids) - 1                                 # tokens both caches must keep
        feed = ids[d_len:]                                  # tokens the draft cache has not seen yet (1 or 2)
        drafts, qs = [], []
        for i in range(k):                                  # 1) draft k tokens
            dl, d_kv = dnet.forward_with_cache(torch.tensor([feed]), d_kv)
            q = dist(dl[0, -1], temperature)
            tok = int(torch.multinomial(q, 1, generator=gen)) if temperature else int(q.argmax())
            drafts.append(tok); qs.append(q); feed = [tok]
        d_len = base + k                                    # draft cache now covers ids + drafts[:-1]
        tl, t_kv = tnet.forward_with_cache(torch.tensor([[ids[-1]] + drafts]), t_kv)   # 2) ONE target forward
        ps = dist(tl[0], temperature)                       # ps[i] = target dist for drafts[i]; ps[k] = bonus
        n_acc = 0
        for i in range(k):                                  # 3) accept / reject
            tok = drafts[i]
            if float(torch.rand((), generator=gen)) < min(1.0, float(ps[i, tok] / qs[i][tok])):
                n_acc += 1
                continue
            resid = (ps[i] - qs[i]).clamp(min=0)
            new = int(torch.multinomial(resid / resid.sum(), 1, generator=gen))
            break
        else:
            new = int(torch.multinomial(ps[k], 1, generator=gen)) if temperature else int(ps[k].argmax())
        ids += drafts[:n_acc] + [new]
        keep = base + 1 + n_acc                             # 4) roll both caches back to the accepted prefix
        t_kv = [(kk[..., :keep, :], vv[..., :keep, :]) for kk, vv in t_kv]
        d_len = min(d_len, keep)
        d_kv = [(kk[..., :d_len, :], vv[..., :d_len, :]) for kk, vv in d_kv]
        if stats is not None:
            stats["proposed"] += k; stats["accepted"] += n_acc; stats["target_calls"] += 1
    return ids[: n_prompt + max_new]


@torch.no_grad()
def target_only(tnet, prompt_ids, max_new, temperature=1.0, gen=None):   # same loop without a draft (raw baseline)
    ids = list(prompt_ids)
    logits, kv = tnet.forward_with_cache(torch.tensor([ids]), None)
    for _ in range(max_new):
        p = dist(logits[0, -1], temperature)
        tok = int(torch.multinomial(p, 1, generator=gen)) if temperature else int(p.argmax())
        ids.append(tok)
        logits, kv = tnet.forward_with_cache(torch.tensor([[tok]]), kv)
    return ids


# ---- reference toy check (cores/test_cores.py: bigram target / draft, first-token TV)
torch.manual_seed(0); Vv = 6
tgt_tab, drf_tab = torch.randn(Vv, Vv) * 1.5, torch.randn(Vv, Vv) * 1.5
gen0 = torch.Generator().manual_seed(1); counts = torch.zeros(Vv); N0 = 6000
for _ in range(N0):
    counts[speculative_step(lambda i: tgt_tab[i], lambda i: drf_tab[i], torch.tensor([[2]]), k=3, generator=gen0)[0, 1]] += 1
print(f"[reference test] bigram toy, first-token TV vs target {0.5 * float((counts / N0 - tgt_tab[2].softmax(-1)).abs().sum()):.4f}")

# ---- 1. target and draft LMs, both trained through NNx on the same data
corpus = [sentence() for _ in range(1600)]
tok = make_tokenizer(corpus)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=64)
target = make_lm(tok, n_layers=4, d_model=128, n_heads=4, ffn_mult=3, max_seq_len=128)
train_lm(target, tr, va, epochs=4, lr=2e-3, data_id="target")
draft = make_lm(tok, n_layers=1, d_model=32, n_heads=2, ffn_mult=3, max_seq_len=128)
train_lm(draft, tr, va, epochs=6, lr=3e-3, data_id="draft")
nparam = lambda m: sum(p.numel() for p in m.net.parameters())
print(f"[target] {nparam(target)} params, ppl {ppl(target, va):.3f} | [draft] {nparam(draft)} params, ppl {ppl(draft, va):.3f}")
tnet, dnet = target.net.eval(), draft.net.eval()

# ---- 2. exactness. (a) greedy: speculative output must equal NNx generate(temperature=0)
same = []
for prompt in ("the big", "the old fox", "the cat sees"):
    ref = target.generate(prompt, max_new_tokens=40, temperature=0.0)
    out = tok.decode(spec_generate(tnet, dnet, tok.encode(prompt), 40, k=4, temperature=0.0))
    same.append(out == ref)
print(f"[greedy] speculative == NNx generate(temperature=0) for 3 prompts x 40 tokens: {same}")

# (b) sampling: empirical marginals of generated tokens 1 and 2 vs the exact target marginals
prompt = tok.encode("the small")
with torch.no_grad():
    p1 = tnet(torch.tensor([prompt]))[0, -1].softmax(-1)
    V = p1.numel()
    batch = torch.cat([torch.tensor([prompt]).repeat(V, 1), torch.arange(V).view(V, 1)], 1)
    p2 = (p1.view(V, 1) * tnet(batch)[:, -1].softmax(-1)).sum(0)                # exact marginal of token 2
N = 2000
c_spec, c_plain = torch.zeros(2, V), torch.zeros(2, V)
g_spec, g_plain = torch.Generator().manual_seed(11), torch.Generator().manual_seed(12)
for _ in range(N):
    s_ = spec_generate(tnet, dnet, prompt, 2, k=4, gen=g_spec)[len(prompt):]
    t_ = target_only(tnet, prompt, 2, gen=g_plain)[len(prompt):]
    for j in range(2):
        c_spec[j, s_[j]] += 1; c_plain[j, t_[j]] += 1
tv = lambda c, p: 0.5 * float((c / N - p).abs().sum())
print(f"[sampling, N={N}] TV to exact target marginal: token1 spec {tv(c_spec[0], p1):.4f} / plain {tv(c_plain[0], p1):.4f}"
      f" | token2 spec {tv(c_spec[1], p2):.4f} / plain {tv(c_plain[1], p2):.4f}  (plain = sampling noise floor)")

# ---- 3. CPU tokens/s, 64 new tokens, temperature 1 (min of 5)
prompt, NEW = tok.encode("the red"), 64
t_nnx, _ = cpu_min(lambda: target.generate("the red", max_new_tokens=NEW, temperature=1.0, seed=0))
t_raw, _ = cpu_min(lambda: target_only(tnet, prompt, NEW, gen=torch.Generator().manual_seed(0)))
t_dft, _ = cpu_min(lambda: target_only(dnet, prompt, NEW, gen=torch.Generator().manual_seed(0)))
print(f"[CPU tok/s] NNx target.generate {NEW / t_nnx:7.1f} | raw target-only cached loop {NEW / t_raw:7.1f} | "
      f"draft alone {NEW / t_dft:7.1f}")
for k in (2, 4, 6):
    st = {"proposed": 0, "accepted": 0, "target_calls": 0}
    t_sp, _ = cpu_min(lambda: spec_generate(tnet, dnet, prompt, NEW, k=k, gen=torch.Generator().manual_seed(0)))
    spec_generate(tnet, dnet, prompt, NEW, k=k, gen=torch.Generator().manual_seed(0), stats=st)
    print(f"[CPU tok/s] speculative k={k}: {NEW / t_sp:7.1f} ({t_nnx / t_sp:.2f}x NNx generate, {t_raw / t_sp:.2f}x raw loop) | "
          f"acceptance {st['accepted'] / st['proposed']:.2f}, tokens per target forward {NEW / st['target_calls']:.2f}")
f1, _ = cpu_min(lambda: tnet.forward_with_cache(torch.tensor([prompt]), None))
_, kv0 = tnet.forward_with_cache(torch.tensor([prompt * 8]), None)
f_1, _ = cpu_min(lambda: tnet.forward_with_cache(torch.tensor([[5]]), kv0))
f_5, _ = cpu_min(lambda: tnet.forward_with_cache(torch.tensor([[5] * 5]), kv0))
print(f"[CPU target forward with a 16-token cache] 1 new token {f_1 * 1e3:.2f} ms | 5 new tokens {f_5 * 1e3:.2f} ms "
      f"(verification is nearly free per token on CPU at this size)")
