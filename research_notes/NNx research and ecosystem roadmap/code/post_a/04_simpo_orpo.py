"""04 SimPO and ORPO (reference-free preference optimisation) — research loop vs NNx today.

Same toy task as 01. Preference pairs: chosen = "<answer> ." , rejected = a wrong digit (sometimes
"<wrong> <wrong> ." so lengths differ and length-normalised losses matter), built with NNx's
NNPreferenceDataset (right-padded with <pad>). Reference = frozen copy of the noisy SFT model.
  [RESEARCH]  raw PyTorch loop, TRL-style concatenated chosen+rejected forward, c02_pref core.
  [NNX TODAY] dpo_train_step_factory cannot express these (it requires a reference NNModel and
              implements only the sigmoid loss); the PreferenceObjective of 03 with ref=None does:
              no reference forward at all, accumulation + bf16 from the update engine.
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 04_simpo_orpo.py
"""
import contextlib, copy, io, os, time
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, NNPreferenceDataset, Nets, Losses, Objective,
                 ObjectiveResult, LossTerm, PrecisionPolicy, dpo_train_step_factory, train_bpe, set_seed)
from nnx.components import ComponentSpec
from nnx.lm_tasks import CausalLMTask
from nnx.paradigms.dpo import _response_logprobs   # private (dpo.py:334): summed response log-probs, packed layout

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


# ---------------- reference core (verbatim from cores/c02_pref.py; TRL 1.19 DPO/CPO/ORPO) ----------------
def log1mexp(x):
    return torch.log(-torch.expm1(x.clamp(max=-1e-7)))


def preference_loss(pc, pr, rc=None, rr=None, *, loss_type="dpo", beta=0.1, eps=0.0,
                    len_c=None, len_r=None, gamma=0.5, nll_c=None, alpha=0.0):
    if loss_type in ("dpo", "cdpo", "robust", "ipo", "hinge", "dpo_norm"):
        cl, rl = pc - rc, pr - rr
        if loss_type in ("ipo", "dpo_norm"):
            cl, rl = cl / len_c, rl / len_r
        h = beta * (cl - rl)
        if loss_type in ("dpo", "dpo_norm"):
            loss = -F.logsigmoid(h)
        elif loss_type == "cdpo":
            loss = -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h)
        elif loss_type == "robust":
            loss = (-(1 - eps) * F.logsigmoid(h) + eps * F.logsigmoid(-h)) / (1 - 2 * eps)
        elif loss_type == "ipo":
            loss = ((cl - rl) - 1 / (2 * beta)) ** 2
        else:
            loss = torch.relu(1 - h)
    elif loss_type == "simpo":
        loss = -F.logsigmoid(beta * (pc / len_c - pr / len_r) - gamma)
    elif loss_type == "orpo":
        ac, ar = pc / len_c, pr / len_r
        log_odds = (ac - ar) - (log1mexp(ac) - log1mexp(ar))
        return nll_c.mean() - beta * F.logsigmoid(log_odds).mean()
    else:
        raise ValueError(loss_type)
    if alpha and nll_c is not None:
        loss = loss + alpha * nll_c
    return loss.mean()


def preference_data(n, seed, long_frac=0.5):
    """(prompt text, chosen text, rejected text) for the toy task."""
    P, A = make_prompts(n, seed)
    g = torch.Generator().manual_seed(seed + 7)
    digits = [int(_tk.id_to_token(int(a))) for a in A]
    off = torch.randint(1, 10, (n,), generator=g)
    longr = torch.rand(n, generator=g) < long_frac
    prompts = [TOK.decode(p.tolist()) for p in P]
    chosen = [f"{d} ." for d in digits]
    rejected = [(f"{(d + o) % 10} {(d + o) % 10} ." if l else f"{(d + o) % 10} .") for d, o, l in zip(digits, off.tolist(), longr.tolist())]
    return prompts, chosen, rejected


# =============================== [RESEARCH] raw PyTorch DPO-family loop ===============================
# [ref-begin]
def seq_logps(net, P, Y):
    """Summed response log-probs for (prompt, response) rows; responses right-padded with PAD."""
    logits = net(torch.cat([P, Y], 1))[:, P.shape[1] - 1:-1]
    lp = logits.log_softmax(-1).gather(-1, Y.unsqueeze(-1)).squeeze(-1)
    return (lp * (Y != PAD)).sum(1)


def raw_pref(net, ref_net, loader, *, epochs, lr=1e-3, concat=True, ticks=None, **lk):
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    losses = []
    for _ in range(epochs):
        for P, C, R in loader:
            if ticks is not None:
                ticks.append(time.process_time())
            B = len(P)
            if concat:                                 # TRL: one forward over [chosen; rejected]
                both = seq_logps(net, torch.cat([P, P]), torch.cat([C, R])); pc, pr = both[:B], both[B:]
                with torch.no_grad():
                    rb = seq_logps(ref_net, torch.cat([P, P]), torch.cat([C, R])); rc, rr = rb[:B], rb[B:]
            else:                                      # NNx dpo.py layout: four separate forwards
                pc, pr = seq_logps(net, P, C), seq_logps(net, P, R)
                with torch.no_grad():
                    rc, rr = seq_logps(ref_net, P, C), seq_logps(ref_net, P, R)
            lc, lr_ = (C != PAD).sum(1).float(), (R != PAD).sum(1).float()
            loss = preference_loss(pc, pr, rc, rr, len_c=lc, len_r=lr_, nll_c=-pc / lc, **lk)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
    return losses
# [ref-end]


# =============================== [NNX TODAY] ===============================
# [nnx-begin]
class FrozenModelState:
    """Reference saved WITH the run: NNx checkpoints any StatefulComponent passed via components=."""
    def __init__(self, name, model):
        self.name, self.model = name, model

    def component_spec(self):
        return ComponentSpec(self.name, version=1)

    def component_state(self):
        return {"state_dict": self.model.net.state_dict()}

    def load_component_state(self, state, *, version):
        self.model.net.load_state_dict(state["state_dict"])


def row_losses(pc, pr, rc, rr, lc, lr, *, loss_type, beta, eps=0.0, alpha=0.0, gamma=0.5, w=None):
    """Per-row preference losses (B,) — c02 formulas without the final mean, so the engine can
    normalise over the whole accumulation window."""
    nll_c = -pc / lc
    if loss_type in ("dpo", "cdpo", "robust", "ipo", "hinge", "dpo_norm"):
        cl, rl = pc - rc, pr - rr
        if loss_type in ("ipo", "dpo_norm"):
            cl, rl = cl / lc, rl / lr
        h = beta * (cl - rl)
        loss = {"dpo": lambda: -F.logsigmoid(h), "dpo_norm": lambda: -F.logsigmoid(h),
                "cdpo": lambda: -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h),
                "robust": lambda: (-(1 - eps) * F.logsigmoid(h) + eps * F.logsigmoid(-h)) / (1 - 2 * eps),
                "ipo": lambda: ((cl - rl) - 1 / (2 * beta)) ** 2,
                "hinge": lambda: torch.relu(1 - h)}[loss_type]()
    elif loss_type == "simpo":
        loss = -F.logsigmoid(beta * (pc / lc - pr / lr) - gamma)
    elif loss_type == "orpo":
        ac, ar = pc / lc, pr / lr
        log_odds = (ac - ar) - (torch.log(-torch.expm1(ac.clamp(max=-1e-7))) - torch.log(-torch.expm1(ar.clamp(max=-1e-7))))
        return nll_c - beta * F.logsigmoid(log_odds)
    else:
        raise ValueError(loss_type)
    return loss + alpha * nll_c if alpha else loss


class PreferenceObjective(Objective):
    """DPO family (+ SimPO/ORPO when ref is None) as an NNx Objective: one 'pref' LossTerm whose
    numerator is the per-pair loss SUM and denominator the pair count -> exact under accumulation."""

    def __init__(self, ref, *, loss_type="dpo", beta=0.1, eps=0.0, alpha=0.0, gamma=0.5, pad=PAD):
        super().__init__()
        self.ref, self.kw, self.pad, self.ticks = ref, dict(loss_type=loss_type, beta=beta, eps=eps, alpha=alpha, gamma=gamma), pad, []

    def check_run(self, model, *, optimizers, callbacks):
        if self.ref is not None:                       # not in NNx yet: public freeze_apart (dpo.py:156 uses the private one)
            self.ref.net.requires_grad_(False); self.ref.net.eval()

    def __call__(self, ctx):
        self.ticks.append(time.process_time())
        m, (P, C, R) = ctx.model, ctx.batch
        m.net.train()
        lp = lambda net, Y: _response_logprobs(net, P, Y, pad_token_id=self.pad, prompt_packing=True)
        pc, pr = lp(m.net, C), lp(m.net, R)            # not in NNx yet: one concatenated forward (2 forwards today: 4 with ref)
        rc = rr = None
        if self.ref is not None:
            with torch.no_grad():
                rc, rr = lp(self.ref.net, C), lp(self.ref.net, R)
        lc, lr = (C != self.pad).sum(1).float(), (R != self.pad).sum(1).float()
        loss = row_losses(pc, pr, rc, rr, lc, lr, **self.kw)
        b = self.kw["beta"]
        if self.ref is not None:                       # implicit DPO rewards
            rw_c, rw_r = b * (pc.detach() - rc), b * (pr.detach() - rr)
        else:                                          # SimPO/ORPO rewards are length-normalised
            rw_c, rw_r = b * pc.detach() / lc, b * pr.detach() / lr
        rec = NNEvaluationDataPoint(extra={"reward_accuracy": float((rw_c > rw_r).float().mean()),
                                           "margin": float((rw_c - rw_r).mean())})
        return ObjectiveResult([LossTerm("pref", loss.sum(), len(P))], rec)


def make_eval_step(P_val, A_val):
    def eval_step(ctx):
        pc = p_correct(ctx.model.net, P_val, A_val)
        return NNEvaluationDataPoint(loss=1.0 - pc, metrics={"p_correct": pc})
    return eval_step


def nnx_pref(policy, train_loader, P_val, A_val, *, epochs, objective=None, step=None, lr=1e-3, salt="pref",
             accumulate=1, ref=None):
    with quiet():
        return policy.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, train_loader=train_loader,
                                                 val_loader=[(P_val, A_val)],
                                                 optim=NNOptimParams.builder().adam(max_lr=lr).accumulate_grad(accumulate).build()),
                            objective=objective, train_step_fn=step, eval_step_fn=make_eval_step(P_val, A_val), salt=salt,
                            components=[FrozenModelState("pref.reference", ref)] if ref is not None else None)
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def last(run, key):
    return [i.train_edp.extra[key] for i in run.idps if i.train_edp is not None and key in (i.train_edp.extra or {})][-1]


if __name__ == "__main__":
    t0 = time.process_time()
    P_val, A_val = make_prompts(256, seed=12)
    base = sft(new_lm(), correct_frac=0.3)
    print(f"SFT start p_correct(val) = {p_correct(base.net, P_val, A_val):.3f}")
    pr_, ch_, rj_ = preference_data(320, seed=21)
    ds = NNPreferenceDataset(prompts=pr_, chosen=ch_, rejected=rj_, tokenizer=TOK, max_prompt_len=4, max_response_len=3,
                             pad_token_id=PAD, batch_sizes=(16, None, None), val_proportion=0.1, test_proportion=0.0, seed=0)
    P0, C0, R0 = next(iter(ds.train_loader))

    try:                                               # the built-in DPO step has no reference-free path
        dpo_train_step_factory(None, beta=2.0, pad_token_id=PAD)
    except Exception as e:
        print(f"[refused] dpo_train_step_factory(ref_model=None): {type(e).__name__}: {str(e)[:100]}")

    METHODS = {"simpo": dict(loss_type="simpo", beta=2.0, gamma=0.5),   # SimPO paper scale: beta 2-2.5
               "orpo": dict(loss_type="orpo", beta=0.1)}               # TRL ORPOConfig beta (= lambda) 0.1
    lp = lambda net, Y: _response_logprobs(net, P0, Y, pad_token_id=PAD, prompt_packing=True)
    with torch.no_grad():
        pc, pr = lp(base.net, C0), lp(base.net, R0)
    lc, lr_ = (C0 != PAD).sum(1).float(), (R0 != PAD).sum(1).float()
    for name, kw in METHODS.items():
        mine = row_losses(pc, pr, None, None, lc, lr_, **kw).mean()
        core = preference_loss(pc, pr, len_c=lc, len_r=lr_, nll_c=-pc / lc, **kw)
        print(f"{name}: objective vs c02 core |diff| = {abs(float(mine) - float(core)):.1e}")

    print(f"{'method':6s} | NNx val p_correct (start {p_correct(base.net, P_val, A_val):.3f}), reward_acc, margin | raw val p_correct")
    for name, kw in METHODS.items():
        pol = copy.deepcopy(base)
        run = nnx_pref(pol, ds.train_loader, P_val, A_val, epochs=3, objective=PreferenceObjective(None, **kw), salt=f"rf-{name}")
        net_raw = copy.deepcopy(base.net); torch.manual_seed(0)
        opt = torch.optim.Adam(net_raw.parameters(), lr=1e-3)
        for _ in range(3):                             # research loop: no reference model at all
            for P, C, R in ds.train_loader:
                both = seq_logps(net_raw, torch.cat([P, P]), torch.cat([C, R])); B = len(P)
                lc_, lr2 = (C != PAD).sum(1).float(), (R != PAD).sum(1).float()
                loss = preference_loss(both[:B], both[B:], len_c=lc_, len_r=lr2, nll_c=-both[:B] / lc_, **kw)
                opt.zero_grad(); loss.backward(); opt.step()
        print(f"{name:6s} | {run.idps[-1].val_edp.metrics['p_correct']:.3f}, {last(run, 'reward_accuracy'):.2f}, "
              f"{last(run, 'margin'):+.3f} | {p_correct(net_raw, P_val, A_val):.3f}")

    pol = GenerativeNNModel(net_params=base.net_params, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY,
                            precision=PrecisionPolicy("bf16")), tokenizer=TOK)
    pol.net.load_state_dict(base.net.state_dict())
    run = nnx_pref(pol, ds.train_loader, P_val, A_val, epochs=1, accumulate=2, objective=PreferenceObjective(None, loss_type="simpo", beta=2.0), salt="simpo-bf16")
    print(f"[ok] SimPO Objective + accumulate_grad(2) + bf16: {len(run.idps)} microbatches, val p_correct {run.idps[-1].val_edp.metrics['p_correct']:.3f}")

    def t_obj(ref, kw):
        best = []
        for rep in range(5):
            ob = PreferenceObjective(ref, **kw)
            nnx_pref(copy.deepcopy(base), ds.train_loader, P_val, A_val, epochs=1, objective=ob, salt=f"t{rep}{kw['loss_type']}")
            best.append((ob.ticks[-1] - ob.ticks[0]) / (len(ob.ticks) - 1))
        return 1e3 * min(best)
    td, ts, to = t_obj(copy.deepcopy(base), dict(loss_type="dpo")), t_obj(None, METHODS["simpo"]), t_obj(None, METHODS["orpo"])
    best = []
    for rep in range(5):
        tk = []; net_raw = copy.deepcopy(base.net); opt = torch.optim.Adam(net_raw.parameters(), lr=1e-3)
        for P, C, R in ds.train_loader:
            tk.append(time.process_time())
            both = seq_logps(net_raw, torch.cat([P, P]), torch.cat([C, R])); B = len(P)
            loss = preference_loss(both[:B], both[B:], len_c=(C != PAD).sum(1).float(), len_r=(R != PAD).sum(1).float(), **METHODS["simpo"])
            opt.zero_grad(); loss.backward(); opt.step()
        best.append((tk[-1] - tk[0]) / (len(tk) - 1))
    print(f"per-step CPU ms (min of 5, B=16): NNx DPO objective (with ref) {td:.2f} | NNx SimPO {ts:.2f} | NNx ORPO {to:.2f} | "
          f"raw SimPO concatenated {1e3 * min(best):.2f}")
    print(f"LOC (non-blank, non-comment): research SimPO/ORPO loop 9 + seq_logps 4 + core 32 | NNx today: the 03 objective "
          f"({count_loc('nnx')} lines incl. reference handling) with ref=None")
    print(f"total CPU s {time.process_time() - t0:.1f}")
