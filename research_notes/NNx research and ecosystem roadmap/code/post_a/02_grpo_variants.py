"""02 GRPO fixes (DAPO, Dr. GRPO, GSPO, CISPO) as variant switches of ONE NNx objective (develop 5235014f).

Same toy task, SFT start and GRPOObjective as 01_grpo.py (copied so the script runs standalone).
mu=2 (each rollout batch is reused for 2 updates, TRL num_iterations / verl ppo_epochs) so the
importance ratio departs from 1 on the second pass and the clipping rules actually differ.

Toy verifiable task (same in every post_a script): the prompt is "a b c =" (three digits),
the verifiable answer is the first digit `a`, followed by ".". Reward = 1 if the first
sampled token is `a` and the completion ends with "." within max_new tokens, else 0.
The policy starts from an SFT checkpoint trained by NNx's CausalLMTask on NOISY labels
(30% correct), so pass@G > 0 and RL has room (DeepSeek-R1-style SFT -> RLVR).

Sections:
  [RESEARCH]  raw PyTorch GRPO loop: batched sampler + c01_rl core (TRL/verl formulas)
  [NNX TODAY] the same method end to end through NNx: GenerativeNNModel + CausalLMTask SFT,
              frozen reference NNModel checkpointed as a component, rollouts with
              GenerativeNNModel.generate, an Objective (engine owns backward/clip/step,
              accumulation and bf16), eval_step_fn for the verifiable metric.
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 02_grpo_variants.py
"""
import contextlib, copy, glob, io, os, time
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, Nets, Losses, Objective, ObjectiveResult,
                 LossTerm, train_bpe, set_seed)
from nnx.components import ComponentSpec
from nnx.lm_tasks import CausalLMTask

# ---------------- toy verifiable task (shared by every post_a script) ----------------
_tk = train_bpe(texts=["0 1 2 3 4 5 6 7 8 9 = ."] * 50, vocab_size=16, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
TOK = NNTokenizerParams.of(tokenizer=_tk, path=os.path.abspath("digits_tok.json"))
V, PAD, EQ, DOT = TOK.vocab_size, _tk.token_to_id("<pad>"), _tk.token_to_id("="), _tk.token_to_id(".")
DIGIT = torch.tensor([_tk.token_to_id(str(d)) for d in range(10)])


def quiet():
    """NNx.train() always prints a run-config table and 'Run saved to' (nn_model.py:5632, nn_run.py:170)."""
    return contextlib.redirect_stdout(io.StringIO())


def make_prompts(n, seed):
    d = torch.randint(0, 10, (n, 3), generator=torch.Generator().manual_seed(seed))
    return torch.cat([DIGIT[d], torch.full((n, 1), EQ)], 1), DIGIT[d[:, 0]]      # (n,4) ids, (n,) answer id


def new_lm(d_model=32, n_layers=2, seed=0):
    set_seed(seed)
    tp = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=n_layers, d_model=d_model,
                             n_heads=4, max_seq_len=16, hidden_dims=None, dropout_prob=0.0)
    return GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY), tokenizer=TOK)


def sft(model, correct_frac, n=512, epochs=20, seed=0, salt="sft"):
    """NNx SFT warm start: CausalLMTask objective, loss mask on the completion only."""
    P, A = make_prompts(n, seed)
    g = torch.Generator().manual_seed(seed + 1)
    ans = torch.where(torch.rand(n, generator=g) < correct_frac, A, DIGIT[torch.randint(0, 10, (n,), generator=g)])
    ids = torch.cat([P, ans[:, None], torch.full((n, 1), DOT)], 1)
    mask = torch.zeros_like(ids, dtype=torch.bool); mask[:, 4:] = True
    with quiet():
        model.train(params=NNTrainParams(n_epochs=epochs, seed=seed, overwrite_existing=True,
                                         train_loader=DataLoader(TensorDataset(ids, mask), batch_size=64, shuffle=True),
                                         optim=NNOptimParams.builder().adamw(max_lr=3e-3).build()),
                    objective=CausalLMTask(vocab_size=V).objective(), salt=salt)
    return model


@torch.no_grad()
def p_correct(net, P, A):
    """Verifiable metric: mean probability of the correct answer token after "=" (exact, no sampling noise)."""
    was = net.training; net.eval()
    out = float(net(P)[:, -1].softmax(-1).gather(1, A[:, None]).mean()); net.train(was)
    return out


def reward_fn(C, M, ans):
    """Verifiable reward on token ids: first token is the answer AND a '.' was emitted."""
    return ((C[:, 0] == ans) & (C == DOT).any(1)).float()


def token_logps(net, P, C, M):
    """Per-token log p(C_t | P, C_<t), masked; prompts are fixed-length (no prompt padding)."""
    logits = net(torch.cat([P, C], 1))[:, P.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(-1, C.unsqueeze(-1)).squeeze(-1) * M


# ---------------- reference core (verbatim from cores/c01_rl.py; TRL 1.19 / verl 0.9) ----------------
def group_advantages(rewards, group_size, scale="group", estimator="grpo", eps=1e-4):
    r = rewards.view(-1, group_size)
    if estimator == "rloo":
        adv = r - (r.sum(1, keepdim=True) - r) / (group_size - 1)
    else:
        adv = r - r.mean(1, keepdim=True)
        if scale == "group":
            adv = adv / (r.std(1, keepdim=True) + eps)
        elif scale == "batch":
            adv = adv / (r.std() + eps)
    return adv.reshape(-1)


def policy_loss(logp, old_logp, adv, mask, *, variant="dapo", eps_low=0.2, eps_high=0.28,
                cispo_max=5.0, ref_logp=None, kl_beta=0.0, max_len=None):
    A = adv.unsqueeze(1)
    log_ratio = logp - old_logp
    if variant == "gspo":
        seq = (log_ratio * mask).sum(1) / mask.sum(1).clamp(min=1)
        log_ratio = (logp - logp.detach() + seq.detach().unsqueeze(1)).clamp(max=10.0)
    ratio = torch.exp(log_ratio)
    if variant == "cispo":
        per_tok = -ratio.clamp(max=cispo_max).detach() * A * logp
    else:
        per_tok = -torch.min(ratio * A, ratio.clamp(1 - eps_low, 1 + eps_high) * A)
    if kl_beta > 0:
        d = ref_logp - logp
        per_tok = per_tok + kl_beta * (torch.exp(d) - d - 1)
    m = mask.float()
    if variant in ("grpo", "gspo"):
        return ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    if variant == "dr_grpo":
        return (per_tok * m).sum() / (m.size(0) * max_len)
    return (per_tok * m).sum() / m.sum().clamp(min=1)


# =============================== [RESEARCH] raw PyTorch GRPO loop ===============================
# [ref-begin]
@torch.no_grad()
def batched_rollout(net, P, G, max_new, gen):
    """All B*G rows decoded together (what TRL/verl get from HF generate or vLLM)."""
    was = net.training; net.eval()
    x = P.repeat_interleave(G, 0); done = torch.zeros(len(x), dtype=torch.bool); out = []
    for _ in range(max_new):
        nxt = torch.multinomial(net(x)[:, -1].softmax(-1), 1, generator=gen).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt); done |= nxt == DOT; x = torch.cat([x, nxt[:, None]], 1)
        if bool(done.all()):
            break
    C = torch.stack(out, 1); C = F.pad(C, (0, max_new - C.shape[1]), value=PAD)
    M = (C != PAD).float(); net.train(was)
    return P.repeat_interleave(G, 0), C, M


def raw_grpo(net, ref_net, prompts, answers, *, steps, B=4, G=8, max_new=4, lr=3e-3, beta=0.04, mu=1,
             variant="grpo", scale="group", eps_low=0.2, eps_high=0.2, seed=0, ticks=None):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(seed); rewards = []
    for s in range(steps):
        P, A = prompts[s * B % len(prompts):][:B], answers[s * B % len(prompts):][:B]
        Pg, C, M = batched_rollout(net, P, G, max_new, gen)
        R = reward_fn(C, M, A.repeat_interleave(G)); rewards.append(float(R.mean()))
        with torch.no_grad():
            old = token_logps(net, Pg, C, M)
            ref = token_logps(ref_net, Pg, C, M) if beta else None
        adv = group_advantages(R, G, scale)
        for _ in range(mu):
            if ticks is not None:
                ticks.append(time.process_time())
            loss = policy_loss(token_logps(net, Pg, C, M), old, adv, M, variant=variant, eps_low=eps_low,
                               eps_high=eps_high, ref_logp=ref, kl_beta=beta, max_len=max_new)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return rewards
# [ref-end]


# =============================== [NNX TODAY] ===============================
# [nnx-begin]
class FrozenModelState:
    """Reference/teacher saved WITH the run: NNx checkpoints any StatefulComponent passed via components=."""
    def __init__(self, name, model):
        self.name, self.model = name, model

    def component_spec(self):
        return ComponentSpec(self.name, version=1)

    def component_state(self):
        return {"state_dict": self.model.net.state_dict()}

    def load_component_state(self, state, *, version):
        self.model.net.load_state_dict(state["state_dict"])


class GRPOObjective(Objective):
    """GRPO family as an NNx Objective. The update engine owns backward, clipping, accumulation,
    bf16 autocast and optimizer.step (src/nnx/objectives.py:16-30); this class owns rollout,
    reward, advantages and the loss. mu>1 reuses one rollout for mu consecutive loader batches."""

    def __init__(self, ref, reward, *, G=8, max_new=4, mu=1, variant="grpo", scale="group", beta=0.04,
                 eps_low=0.2, eps_high=0.2, cispo_max=5.0, dynamic_sampling=False, overlong=None, seed=0):
        super().__init__()
        self.ref, self.reward, self.G, self.max_new, self.mu = ref, reward, G, max_new, mu
        self.variant, self.scale, self.beta, self.eps = variant, scale, beta, (eps_low, eps_high)
        self.cispo_max, self.dyn, self.overlong, self.seed = cispo_max, dynamic_sampling, overlong, seed
        self.cache, self.uses, self.rollouts, self.ticks, self.parity = None, 0, 0, [], []

    def check_run(self, model, *, optimizers, callbacks):
        if self.ref is not None:                       # not in NNx yet: a public freeze_apart for references
            self.ref.net.requires_grad_(False)

    def rollout(self, model, P, A):
        # not in NNx yet: generate() takes ONE string prompt and returns a string (generative_nn_model.py:89-104);
        # token ids only via on_token, no log-probs, no batching -> B*G sequential batch-1 decodes (P-GEN).
        rows = []
        for i in range(len(P)):
            text = model.tokenizer.decode(P[i].tolist())
            for g in range(self.G):
                ids = []
                model.generate(text, max_new_tokens=self.max_new, temperature=1.0, stop=["."], on_token=ids.append,
                               seed=(self.seed * 1_000_003 + self.rollouts * 7919 + i * 131 + g) % 2**63)
                rows.append(ids)
        self.rollouts += 1
        C = torch.full((len(rows), self.max_new), PAD)
        for j, r in enumerate(rows):
            C[j, :len(r)] = torch.tensor(r)
        M = (torch.arange(self.max_new) < torch.tensor([len(r) for r in rows])[:, None]).float()
        return P.repeat_interleave(self.G, 0), C, M

    def __call__(self, ctx):
        self.ticks.append(time.process_time())
        m, (P, A) = ctx.model, ctx.batch
        if self.cache is None or self.uses >= self.mu or not torch.equal(P, self.cache[0]):
            Pg, C, M = self.rollout(m, P, A)
            R = self.reward(C, M, A.repeat_interleave(self.G))
            score = R if self.overlong is None else R + overlong_penalty(M.sum(1), self.max_new, self.overlong)
            with torch.no_grad():                      # not in NNx yet: behaviour log-probs from the sampler
                old = token_logps(m.net, Pg, C, M)
                ref = token_logps(self.ref.net, Pg, C, M) if self.beta else None
            adv = group_advantages(score, self.G, self.scale)
            keep = (score.view(-1, self.G).std(1) > 0).repeat_interleave(self.G).float() if self.dyn else torch.ones(len(C))
            self.cache, self.uses = (P, Pg, C, M * keep[:, None], R, old, ref, adv), 0
        _, Pg, C, M, R, old, ref, adv = self.cache
        self.uses += 1
        m.net.train()
        logp = token_logps(m.net, Pg, C, M)
        A_ = adv[:, None]
        log_ratio = logp - old
        if self.variant == "gspo":
            seq = (log_ratio * M).sum(1) / M.sum(1).clamp(min=1)
            log_ratio = (logp - logp.detach() + seq.detach()[:, None]).clamp(max=10.0)
        ratio = log_ratio.exp()
        if self.variant == "cispo":
            per_tok = -ratio.clamp(max=self.cispo_max).detach() * A_ * logp
        else:
            per_tok = -torch.min(ratio * A_, ratio.clamp(1 - self.eps[0], 1 + self.eps[1]) * A_)
        kl = torch.zeros(())
        if self.beta:
            d = ref - logp
            k3 = d.exp() - d - 1
            per_tok, kl = per_tok + self.beta * k3, (k3 * M).sum() / M.sum().clamp(min=1)
        n_seq = int((M.sum(1) > 0).sum())
        if self.variant in ("grpo", "gspo"):           # mean over tokens per sequence, then over sequences
            term = LossTerm("pg", ((per_tok * M).sum(1) / M.sum(1).clamp(min=1)).sum(), n_seq)
        elif self.variant == "dr_grpo":                # constant normaliser B * max_len
            term = LossTerm("pg", (per_tok * M).sum(), n_seq * self.max_new)
        else:                                          # dapo / cispo: token-level mean over the WINDOW
            term = LossTerm("pg", (per_tok * M).sum(), float(M.sum()))
        if len(self.parity) < 3:                       # numeric parity with the research core, same tensors
            core = policy_loss(logp.detach(), old, adv, M, variant=self.variant, eps_low=self.eps[0],
                               eps_high=self.eps[1], cispo_max=self.cispo_max, ref_logp=ref, kl_beta=self.beta,
                               max_len=self.max_new)
            self.parity.append(abs(float(core) - term.value) if term.value is not None else 0.0)
        rec = NNEvaluationDataPoint(extra={"reward": float(R.mean().detach()), "kl": float(kl.detach())})
        return ObjectiveResult([term], rec)


def overlong_penalty(lengths, max_len, cache_len):
    soft = (max_len - cache_len - lengths).float() / cache_len
    return torch.where(lengths <= max_len - cache_len, torch.zeros_like(soft),
                       torch.where(lengths <= max_len, soft, torch.full_like(soft, -1.0)))


def make_eval_step(P_val, A_val):
    def eval_step(ctx):                                # runs under no_grad, net in eval mode
        pc = p_correct(ctx.model.net, P_val, A_val)
        return NNEvaluationDataPoint(loss=1.0 - pc, metrics={"p_correct": pc})
    return eval_step


def nnx_grpo(policy, ref, P_tr, A_tr, P_val, A_val, *, epochs, B=4, lr=3e-3, salt="grpo", accumulate=1,
             precision=None, **kw):
    obj = GRPOObjective(ref, reward_fn, **kw)
    mu = kw.get("mu", 1)
    batches = [(P_tr[i:i + B], A_tr[i:i + B]) for i in range(0, len(P_tr), B)]
    loader = [b for b in batches for _ in range(mu)]   # TRL-style RepeatSampler: each rollout batch mu times
    with quiet():
        run = policy.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, train_loader=loader,
                                                val_loader=[(P_val, A_val)],
                                                optim=NNOptimParams.builder().adamw(max_lr=lr).grad_clip(1.0)
                                                .accumulate_grad(accumulate).build()),
                           objective=obj, eval_step_fn=make_eval_step(P_val, A_val), salt=salt,
                           components=[FrozenModelState("grpo.reference", ref)] if ref is not None else None)
    return run, obj
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


if __name__ == "__main__":
    t0 = time.process_time()
    P_tr, A_tr = make_prompts(64, seed=11); P_val, A_val = make_prompts(256, seed=12)
    base = sft(new_lm(), correct_frac=0.3)
    print(f"SFT start p_correct(val) = {p_correct(base.net, P_val, A_val):.3f}")
    VARIANTS = {   # name -> (objective/raw kwargs); paper defaults where they matter at this scale
        "grpo":    dict(variant="grpo", scale="group", beta=0.04, eps_low=0.2, eps_high=0.2),
        "dapo":    dict(variant="dapo", scale="group", beta=0.0, eps_low=0.2, eps_high=0.28),
        "dr_grpo": dict(variant="dr_grpo", scale="none", beta=0.0, eps_low=0.2, eps_high=0.2),
        "gspo":    dict(variant="gspo", scale="group", beta=0.0, eps_low=3e-4, eps_high=4e-4),
        "cispo":   dict(variant="cispo", scale="group", beta=0.0, eps_low=0.2, eps_high=0.2),
    }
    EXTRA = {"dapo": dict(dynamic_sampling=True, overlong=2)}   # DAPO dynamic sampling (mask-only) + soft overlong penalty
    print(f"{'variant':8s} | NNx: reward first5 -> last5, val p_correct | |obj-core| max (3 steps, incl. mu-reuse) | raw: val p_correct | NNx/raw ms per update")
    for name, kw in VARIANTS.items():
        pol = copy.deepcopy(base)
        run, obj = nnx_grpo(pol, copy.deepcopy(base), P_tr, A_tr, P_val, A_val, epochs=2, salt=f"v-{name}", mu=2, G=8,
                            **kw, **EXTRA.get(name, {}))
        rw = [i.train_edp.extra["reward"] for i in run.idps if i.train_edp is not None]
        pc = run.idps[-1].val_edp.metrics["p_correct"]
        net_raw, ref_raw = copy.deepcopy(base.net), copy.deepcopy(base.net)
        ref_raw.requires_grad_(False)
        tk = []
        raw_grpo(net_raw, ref_raw, P_tr, A_tr, steps=32, mu=2, ticks=tk, **kw)
        nn_ms = 1e3 * (obj.ticks[-1] - obj.ticks[0]) / (len(obj.ticks) - 1)
        raw_ms = 1e3 * (tk[-1] - tk[0]) / (len(tk) - 1)
        print(f"{name:8s} | {sum(rw[:5])/5:.3f} -> {sum(rw[-5:])/5:.3f}, {pc:.3f} | {max(obj.parity):.1e} | "
              f"{p_correct(net_raw, P_val, A_val):.3f} | {nn_ms:.1f} / {raw_ms:.1f}")

    # DAPO pieces in isolation, on one synthetic reward vector (G=4): zero-std groups masked, overlong shaping
    R = torch.tensor([1., 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    print("dynamic-sampling keep mask:", (R.view(-1, 4).std(1) > 0).repeat_interleave(4).int().tolist())
    print("overlong penalty (max_len=4, cache=2) for lengths 1..4:", overlong_penalty(torch.arange(1, 5), 4, 2).tolist())
    print("advantages of group 2 under scale group/none/batch:", [[round(float(a), 3) for a in group_advantages(R, 4, s)[4:8]] for s in ("group", "none", "batch")])
    print(f"LOC (non-blank, non-comment): research loop {count_loc('ref')} + core 33 | NNx today {count_loc('nnx')} "
          f"(all five variants are one class; the switch is 5 keyword arguments)")
    print(f"total CPU s {time.process_time() - t0:.1f}")
