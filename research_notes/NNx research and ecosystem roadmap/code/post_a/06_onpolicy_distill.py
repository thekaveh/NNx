"""06 On-policy distillation (Thinking Machines / Qwen3 sampled reverse KL; GKD generalized JSD;
MiniLLM-style reward-to-go) — research loop vs NNx today.

Same toy task as 01. Teacher: a larger TransformerNN (d_model 64) SFT'd by NNx on CLEAN labels.
Student: the usual small model SFT'd on NOISY labels (30% correct). The student samples its own
completions; the teacher scores them; the student is pulled toward the teacher on its own
trajectories.
  [RESEARCH]  raw PyTorch loop: batched student sampler + c03_opd core.
  [NNX TODAY] Objective; teacher is an NNModel frozen in check_run and checkpointed as a component;
              rollouts via GenerativeNNModel.generate. NNx's own distillation (kd_objective /
              kd_train_step_factory) refuses (B, T, V) sequence logits.
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 06_onpolicy_distill.py
"""
import contextlib, copy, io, os, time
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, Nets, Losses, Objective, ObjectiveResult, LossTerm,
                 PrecisionPolicy, kd_objective, train_bpe, set_seed)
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


# ---------------- reference core (verbatim from cores/c03_opd.py; TML blog recipe, TRL GKD) ----------------
def opd_sampled_reverse_kl_loss(student_logits, teacher_logits, tokens, mask, old_logp=None):
    s_logp = student_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        t_logp = teacher_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        adv = -(s_logp - t_logp)
    old = s_logp.detach() if old_logp is None else old_logp
    ratio = torch.exp(s_logp - old)
    m = mask.float()
    return -(ratio * adv * m).sum() / m.sum().clamp(min=1)


def generalized_jsd_loss(student_logits, teacher_logits, mask, beta=0.5, temperature=1.0):
    s = F.log_softmax(student_logits / temperature, -1)
    t = F.log_softmax(teacher_logits / temperature, -1)
    if beta == 0:
        jsd = F.kl_div(s, t, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(t, s, reduction="none", log_target=True)
    else:
        b = torch.tensor(beta, dtype=s.dtype)
        mix = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), 0)
        jsd = b * F.kl_div(mix, t, reduction="none", log_target=True) + \
            (1 - b) * F.kl_div(mix, s, reduction="none", log_target=True)
    return jsd.sum(-1)[mask.bool()].mean()


def completion_logits(net, P, C):
    return net(torch.cat([P, C], 1))[:, P.shape[1] - 1:-1]


@torch.no_grad()
def answer_rkl(student, teacher, P):
    """KL(student || teacher) of the next-token distribution right after '=' (the answer slot)."""
    s, t = student(P)[:, -1].log_softmax(-1), teacher(P)[:, -1].log_softmax(-1)
    return float((s.exp() * (s - t)).sum(-1).mean())


# =============================== [RESEARCH] raw PyTorch on-policy distillation ===============================
# [ref-begin]
@torch.no_grad()
def batched_rollout(net, P, G, max_new, gen):
    was = net.training; net.eval()
    x = P.repeat_interleave(G, 0); done = torch.zeros(len(x), dtype=torch.bool); out = []
    for _ in range(max_new):
        nxt = torch.multinomial(net(x)[:, -1].softmax(-1), 1, generator=gen).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt); done |= nxt == DOT; x = torch.cat([x, nxt[:, None]], 1)
        if bool(done.all()):
            break
    C = F.pad(torch.stack(out, 1), (0, max_new - len(out)), value=PAD); net.train(was)
    return P.repeat_interleave(G, 0), C, (C != PAD).float()


def raw_opd(student, teacher, prompts, *, steps, B=8, G=4, max_new=4, lr=3e-3, mode="rkl", seed=0, ticks=None):
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2); gen = torch.Generator().manual_seed(seed)
    for s in range(steps):
        if ticks is not None:
            ticks.append(time.process_time())
        Pg, C, M = batched_rollout(student, prompts[s * B % len(prompts):][:B], G, max_new, gen)
        sl = completion_logits(student, Pg, C)
        with torch.no_grad():
            tl = completion_logits(teacher, Pg, C)
        loss = opd_sampled_reverse_kl_loss(sl, tl, C, M) if mode == "rkl" else generalized_jsd_loss(sl, tl, M, beta=0.5)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
# [ref-end]


# =============================== [NNX TODAY] ===============================
# [nnx-begin]
class FrozenModelState:
    """Teacher saved WITH the run: NNx checkpoints any StatefulComponent passed via components=."""
    def __init__(self, name, model):
        self.name, self.model = name, model

    def component_spec(self):
        return ComponentSpec(self.name, version=1)

    def component_state(self):
        return {"state_dict": self.model.net.state_dict()}

    def load_component_state(self, state, *, version):
        self.model.net.load_state_dict(state["state_dict"])


class OnPolicyDistillObjective(Objective):
    """mode='rkl': TML/Qwen3 sampled reverse KL as a per-token advantage (discount 0);
    mode='rkl_togo': same with reward-to-go (discount 1, the MiniLLM-style sequence-level signal);
    mode='gkd': GKD generalized JSD (beta) over the full vocabulary on student samples."""

    def __init__(self, teacher, *, mode="rkl", G=4, max_new=4, beta=0.5, seed=0):
        super().__init__()
        self.teacher, self.mode, self.G, self.max_new, self.beta, self.seed = teacher, mode, G, max_new, beta, seed
        self.calls, self.ticks, self.parity = 0, [], []

    def check_run(self, model, *, optimizers, callbacks):
        self.teacher.net.requires_grad_(False); self.teacher.net.eval()   # not in NNx yet: public freeze_apart

    def rollout(self, model, P):
        # not in NNx yet: batched generate with ids/log-probs (P-GEN): B*G sequential batch-1 decodes
        rows = []
        for i in range(len(P)):
            text = model.tokenizer.decode(P[i].tolist())
            for g in range(self.G):
                ids = []
                model.generate(text, max_new_tokens=self.max_new, temperature=1.0, stop=["."], on_token=ids.append,
                               seed=(self.seed * 1_000_003 + self.calls * 7919 + i * 131 + g) % 2**63)
                rows.append(ids)
        self.calls += 1
        C = torch.full((len(rows), self.max_new), PAD)
        for j, r in enumerate(rows):
            C[j, :len(r)] = torch.tensor(r)
        return P.repeat_interleave(self.G, 0), C, (C != PAD).float()

    def __call__(self, ctx):
        self.ticks.append(time.process_time())
        m, (P, _) = ctx.model, ctx.batch
        Pg, C, M = self.rollout(m, P)
        m.net.train()
        sl = completion_logits(m.net, Pg, C)
        with torch.no_grad():                          # not in NNx yet: teacher per-token log-probs helper
            tl = completion_logits(self.teacher.net, Pg, C)
        if self.mode in ("rkl", "rkl_togo"):
            s_logp = sl.log_softmax(-1).gather(-1, C[..., None]).squeeze(-1)
            t_logp = tl.log_softmax(-1).gather(-1, C[..., None]).squeeze(-1)
            adv = (-(s_logp - t_logp) * M).detach()
            if self.mode == "rkl_togo":
                adv = adv.flip(1).cumsum(1).flip(1) * M
            num = -(torch.exp(s_logp - s_logp.detach()) * adv * M).sum()
            rkl = float(((s_logp - t_logp).detach() * M).sum() / M.sum())
        else:
            s, t = sl.log_softmax(-1), tl.log_softmax(-1)
            b = torch.tensor(self.beta)
            mix = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), 0)
            jsd = (b * F.kl_div(mix, t, reduction="none", log_target=True)
                   + (1 - b) * F.kl_div(mix, s, reduction="none", log_target=True)).sum(-1)
            num, rkl = (jsd * M).sum(), float("nan")
        term = LossTerm("distill", num, float(M.sum()))
        if len(self.parity) < 2 and self.mode != "rkl_togo":
            core = (opd_sampled_reverse_kl_loss(sl.detach(), tl, C, M) if self.mode == "rkl"
                    else generalized_jsd_loss(sl.detach(), tl, M, beta=self.beta))
            self.parity.append(abs(float(core) - term.value))
        return ObjectiveResult([term], NNEvaluationDataPoint(extra={"sampled_rkl": rkl}))


def make_eval_step(teacher, P_val, A_val):
    def eval_step(ctx):
        pc = p_correct(ctx.model.net, P_val, A_val)
        return NNEvaluationDataPoint(loss=answer_rkl(ctx.model.net, teacher.net, P_val), metrics={"p_correct": pc})
    return eval_step


def nnx_opd(student, teacher, P_tr, P_val, A_val, *, epochs, B=8, lr=3e-3, salt="opd", **kw):
    obj = OnPolicyDistillObjective(teacher, **kw)
    with quiet():
        run = student.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True,
                                                 train_loader=DataLoader(TensorDataset(P_tr, torch.zeros(len(P_tr))), batch_size=B),
                                                 val_loader=[(P_val, A_val)],
                                                 optim=NNOptimParams.builder().adamw(max_lr=lr).grad_clip(1.0).build()),
                            objective=obj, eval_step_fn=make_eval_step(teacher, P_val, A_val), salt=salt,
                            components=[FrozenModelState("opd.teacher", teacher)])
    return run, obj
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


if __name__ == "__main__":
    t0 = time.process_time()
    P_tr, _ = make_prompts(96, seed=11); P_val, A_val = make_prompts(256, seed=12)
    teacher = sft(new_lm(d_model=64, seed=1), correct_frac=1.0, salt="teacher")
    student0 = sft(new_lm(), correct_frac=0.3)
    print(f"teacher (d=64, clean SFT) p_correct {p_correct(teacher.net, P_val, A_val):.3f} | student (d=32, noisy SFT) "
          f"p_correct {p_correct(student0.net, P_val, A_val):.3f}, answer-slot KL(s||t) {answer_rkl(student0.net, teacher.net, P_val):.3f}")

    try:                                               # NNx's Hinton KD is row-classification only
        ids = torch.cat([P_tr, DIGIT[:1].expand(len(P_tr), 1), torch.full((len(P_tr), 1), DOT)], 1)
        with quiet():
            copy.deepcopy(student0).train(params=NNTrainParams(n_epochs=1, overwrite_existing=True,
                                          train_loader=DataLoader(TensorDataset(ids[:, :-1], ids[:, 1:]), batch_size=16)),
                                          objective=kd_objective(teacher, alpha=1.0), salt="kd-try")
        print("[ok] kd_objective on sequences (unexpected)")
    except Exception as e:
        print(f"[refused] kd_objective(teacher) on (B, T) token batches: {type(e).__name__}: {str(e)[:150]}")

    for mode in ("rkl", "rkl_togo", "gkd"):
        st = copy.deepcopy(student0)
        run, obj = nnx_opd(st, teacher, P_tr, P_val, A_val, epochs=3, mode=mode, salt=f"opd-{mode}")
        v = [(round(i.val_edp.metrics["p_correct"], 3), round(i.val_edp.loss, 3)) for i in run.idps if i.val_edp is not None]
        par = f"{max(obj.parity):.1e}" if obj.parity else "n/a (no core)"
        print(f"NNx OPD mode={mode:8s}: {len(run.idps)} steps; per epoch (p_correct, answer KL(s||t)) {v}; |obj-core| {par}")
        net_raw = copy.deepcopy(student0.net)
        raw_opd(net_raw, teacher.net, P_tr, steps=len(run.idps), mode="rkl" if mode != "gkd" else "gkd")
        if mode != "rkl_togo":
            print(f"   raw loop mode={mode}: p_correct {p_correct(net_raw, P_val, A_val):.3f}, answer KL {answer_rkl(net_raw, teacher.net, P_val):.3f}")

    nn_t, raw_t = [], []
    for rep in range(5):
        _, ob = nnx_opd(copy.deepcopy(student0), teacher, P_tr[:64], P_val, A_val, epochs=1, mode="rkl", salt=f"t{rep}")
        nn_t.append((ob.ticks[-1] - ob.ticks[0]) / (len(ob.ticks) - 1))
        tk = []; raw_opd(copy.deepcopy(student0.net), teacher.net, P_tr, steps=8, ticks=tk)
        raw_t.append((tk[-1] - tk[0]) / (len(tk) - 1))
    print(f"per-step CPU ms (min of 5; 8 prompts x 4 samples): NNx objective {1e3 * min(nn_t):.1f} | raw loop {1e3 * min(raw_t):.1f}")
    print(f"LOC (non-blank, non-comment): research loop {count_loc('ref')} + core 25 | NNx today {count_loc('nnx')}")
    print(f"total CPU s {time.process_time() - t0:.1f}")
