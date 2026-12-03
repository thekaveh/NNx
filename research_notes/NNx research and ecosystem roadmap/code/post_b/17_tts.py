"""17 Test-time scaling with an NNx LM (NNx today): self-consistency, best-of-N (LM-likelihood verifier and oracle)
and s1 budget forcing, all driven by NNx GenerativeNNModel.generate on a small arithmetic task the LM was trained on
through NNx; accuracy vs single samples / greedy, and the CPU cost of N sequential generate() calls vs a batched
sampler written over NNx's forward_with_cache (what P-GEN would provide)."""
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

from collections import Counter


# ---- research core: cores/c14_tts.py (verbatim)
def self_consistency(generate, prompt, extract_answer, n=8, **kw):
    answers = [extract_answer(generate(prompt, seed=s, **kw)[len(prompt):]) for s in range(n)]
    answers = [a for a in answers if a is not None]
    return Counter(answers).most_common(1)[0][0] if answers else None


def best_of_n(generate, prompt, score, n=8, **kw):
    outs = [generate(prompt, seed=s, **kw)[len(prompt):] for s in range(n)]
    return max(outs, key=lambda o: score(prompt, o))


def budget_forcing(generate, prompt, count_tokens, *, max_think=1024, min_extend=1,
                   end_think="</think>", wait="Wait", answer_cue="\nFinal Answer:",
                   answer_tokens=64, **kw):
    text, used = prompt, 0
    for attempt in range(min_extend + 1):
        budget = max_think - used
        if budget <= 0:
            break
        out = generate(text, max_new_tokens=budget, stop=[end_think], **kw)[len(text):]
        out = out.split(end_think)[0]
        used += count_tokens(out)
        text += out
        if attempt < min_extend and used < max_think:
            text += wait
    text += end_think + answer_cue
    return generate(text, max_new_tokens=answer_tokens, **kw)
# ---- end research core

# ---- reference test (cores/test_cores.py section 14: mock generators)
def mock_generate(prompt, seed=0, max_new_tokens=64, stop=None, **kw):
    if prompt.endswith("Final Answer:"): return prompt + " 42"
    cont = f" step{seed}" + (" </think>" if stop else "")
    return prompt + cont


print(f"[reference test] self_consistency {self_consistency(lambda p, seed: p + (' 7' if seed % 3 else ' 9'), 'Q:', lambda s: s.strip(), n=6)!r} | "
      f"best_of_n {best_of_n(lambda p, seed: p + 'x' * seed, 'Q:', lambda p, o: -abs(len(o) - 3), n=6)!r} | budget_forcing "
      f"{budget_forcing(mock_generate, 'Q: think.', lambda s: len(s.split()), max_think=10, min_extend=2)!r}")

# ---- 1. arithmetic with a short "think" trace, trained through NNx (deliberately under-trained: samples disagree)
r = random.Random(0)
PAIRS = [(a, b) for a in range(15) for b in range(15)]
fmt = lambda a, b: f"Q {a} + {b} think {a} plus {b} is {a + b} end A {a + b} . "
corpus = [fmt(*r.choice(PAIRS)) for _ in range(3000)]
tok = make_tokenizer(corpus, vocab_size=64)
tr, va, tr_seqs, va_seqs = make_loaders(tok, corpus, T=48)
lm = make_lm(tok, n_layers=2, d_model=64, max_seq_len=96)
train_lm(lm, tr, va, epochs=3, lr=3e-3)
print(f"[LM] {sum(p.numel() for p in lm.net.parameters())} params, val ppl {ppl(lm, va):.3f}")
EVAL = r.sample(PAIRS, 60)


def answer_of(text):             # the integer after " A " in a continuation, else None
    try:
        return int(text.split(" A ")[1].split()[0]) if " A " in text else None
    except ValueError:
        return None


def is_right(ab, text):
    return answer_of(text) == sum(ab)


gen_kw = dict(max_new_tokens=16, temperature=1.0, stop=[" ."])
prompt_of = lambda a, b: f"Q {a} + {b} think"
acc = lambda xs: sum(xs) / len(xs)
greedy = acc([is_right(ab, lm.generate(prompt_of(*ab), max_new_tokens=16, temperature=0.0, stop=[" ."])[len(prompt_of(*ab)):])
              for ab in EVAL])
single = acc([is_right(ab, lm.generate(prompt_of(*ab), seed=s, **gen_kw)[len(prompt_of(*ab)):]) for ab in EVAL for s in range(8)])
print(f"[accuracy on 60 problems] greedy {greedy:.3f} | one sample (T=1, mean of 8 seeds) {single:.3f}")

# ---- 2. self-consistency and best-of-N on NNx generate: the reference core runs unchanged (generate(prompt, seed=, **kw))
for n in (4, 8, 16):
    sc = acc([self_consistency(lm.generate, prompt_of(*ab), answer_of, n=n, **gen_kw) == sum(ab) for ab in EVAL])
    print(f"[self-consistency N={n:2d}] accuracy {sc:.3f}")


@torch.no_grad()
def lm_score(prompt, out):       # mean token log-prob of the continuation. not in NNx yet: generate() returns no
    ids_p, ids = tok.encode(prompt), tok.encode(prompt + out)          # log-probs (P-GEN); one extra forward per sample
    lp = lm.net(torch.tensor([ids[:-1]]))[0].log_softmax(-1)
    tgt = torch.tensor(ids[1:])
    return float(lp[torch.arange(len(tgt)), tgt][len(ids_p) - 1:].mean())


bon = acc([is_right(ab, best_of_n(lm.generate, prompt_of(*ab), lm_score, n=8, **gen_kw)) for ab in EVAL])
oracle = acc([any(is_right(ab, lm.generate(prompt_of(*ab), seed=s, **gen_kw)[len(prompt_of(*ab)):]) for s in range(8))
              for ab in EVAL])
print(f"[best-of-8] LM-likelihood verifier {bon:.3f} | oracle verifier (pass@8) {oracle:.3f}")

# ---- 3. s1 budget forcing: cap the think phase at B tokens (and extend once with " think") before forcing " A"
count = lambda s: len(tok.encode(s)) if s.strip() else 0
for B, ext in ((1, 0), (3, 0), (6, 0), (12, 0), (12, 1)):
    outs = [budget_forcing(lm.generate, prompt_of(*ab), count, max_think=B, min_extend=ext, end_think=" end",
                           wait=" think", answer_cue=" A", answer_tokens=3, temperature=0.0) for ab in EVAL]
    think_len = sum(count(o.split(" think", 1)[1].split(" end")[0]) for o in outs) / len(outs)
    print(f"[budget forcing max_think={B:2d} extend={ext}] accuracy {acc([is_right(ab, o) for ab, o in zip(EVAL, outs)]):.3f}, "
          f"mean think tokens {think_len:.1f}")


# ---- 4. CPU cost of self-consistency N=8 for one problem: 8 sequential NNx generate() calls vs one batched sampler
@torch.no_grad()
def batched_sample(net, prompt, n, max_new, temperature=1.0, gen=None):
    """Raw batch-n decode over NNx's forward_with_cache (it accepts batch > 1): one forward per step for all n samples,
    sampling on device, per-token log-probs returned. not in NNx yet: P-GEN (generate_ids / batched generate)."""
    ids = torch.tensor([tok.encode(prompt)] * n)
    logits, kv = net.forward_with_cache(ids, None)
    toks, lps = [], []
    for _ in range(max_new):
        probs = (logits[:, -1] / temperature).softmax(-1)          # the same arithmetic as NNx sample_next_token
        nxt = torch.multinomial(probs, 1, generator=gen)
        toks.append(nxt); lps.append(probs.gather(1, nxt).log())
        logits, kv = net.forward_with_cache(nxt, kv)
    return torch.cat(toks, 1), torch.cat(lps, 1)


def sc_batched(ab, n=8, seed=0):
    seqs, _ = batched_sample(lm.net.eval(), prompt_of(*ab), n, 16, gen=torch.Generator().manual_seed(seed))
    answers = [answer_of(tok.decode(s.tolist()).split(" .")[0] + " .") for s in seqs]
    answers = [a for a in answers if a is not None]
    return Counter(answers).most_common(1)[0][0] if answers else None


same = [tok.decode(tok.encode(prompt_of(*ab)) + batched_sample(lm.net.eval(), prompt_of(*ab), 1, 16,
                                                            gen=torch.Generator().manual_seed(s))[0][0].tolist())
        == lm.generate(prompt_of(*ab), seed=s, max_new_tokens=16, temperature=1.0) for ab in EVAL[:10] for s in range(3)]
print(f"[batched sampler, n=1] identical to NNx generate(seed=s) for {sum(same)}/{len(same)} (problem, seed) pairs")
sc_b = [acc([sc_batched(ab, seed=s) == sum(ab) for ab in EVAL]) for s in range(5)]
sc_s = [acc([self_consistency(lambda p, seed, **k: lm.generate(p, seed=seed + 100 * s, **k), prompt_of(*ab), answer_of, n=8,
                              **gen_kw) == sum(ab) for ab in EVAL]) for s in range(5)]
print(f"[self-consistency N=8, 5 seed sets] sequential NNx generate {min(sc_s):.3f}-{max(sc_s):.3f} (mean {sum(sc_s) / 5:.3f}) | "
      f"batched sampler {min(sc_b):.3f}-{max(sc_b):.3f} (mean {sum(sc_b) / 5:.3f}) (same estimator, different random streams)")
ab0 = EVAL[0]
t_seq, _ = cpu_min(lambda: self_consistency(lm.generate, prompt_of(*ab0), answer_of, n=8, **gen_kw))
t_seq_nostop, _ = cpu_min(lambda: [lm.generate(prompt_of(*ab0), seed=s, max_new_tokens=16, temperature=1.0) for s in range(8)])
t_bat, _ = cpu_min(lambda: batched_sample(lm.net, prompt_of(*ab0), 8, 16, gen=torch.Generator().manual_seed(0)))
print(f"[CPU, one problem, 8 samples x 16 tokens] NNx generate x8 with stop {t_seq * 1e3:.1f} ms | without stop "
      f"{t_seq_nostop * 1e3:.1f} ms ({8 * 16 / t_seq_nostop:.0f} tok/s) | batched sampler {t_bat * 1e3:.1f} ms "
      f"({8 * 16 / t_bat:.0f} tok/s, {t_seq_nostop / t_bat:.1f}x)")
t_b32, _ = cpu_min(lambda: batched_sample(lm.net, prompt_of(*ab0), 32, 16, gen=torch.Generator().manual_seed(0)))
print(f"[CPU batched sampler, 32 samples x 16 tokens] {t_b32 * 1e3:.1f} ms ({32 * 16 / t_b32:.0f} tok/s)")
