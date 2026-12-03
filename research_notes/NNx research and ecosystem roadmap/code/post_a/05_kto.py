"""05 KTO (Kahneman-Tversky Optimisation, unpaired binary feedback) — research loop vs NNx today.

Same toy task as 01. Unpaired data: each row is (prompt, completion, desirable?) with completion
"<digit> ." and desirable = (digit is the answer); deliberately IMBALANCED (30% desirable), the
regime KTO targets. The batch reference point z0 uses mismatched pairs: completions rolled by one
inside the batch (TRL KTO: KL_completion_ids = [c[-1]] + c[:-1]).
  [RESEARCH]  raw PyTorch loop + c02 kto_loss core (TRL 1.19 KTOTrainer formulas).
  [NNX TODAY] an Objective (the DPO paradigm has no unpaired path: dpo.py:225-244 requires
              (prompt, chosen, rejected) triples; NNPreferenceDataset is paired).
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 05_kto.py
"""
import contextlib, copy, io, os, time
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, Nets, Losses, Objective, ObjectiveResult, LossTerm,
                 PrecisionPolicy, dpo_train_step_factory, train_bpe, set_seed)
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


# ---------------- reference core (verbatim from cores/c02_pref.py: kto_loss; TRL 1.19 KTOTrainer) ----------------
def kto_loss(logp, ref_logp, desirable, kl_logp, kl_ref_logp, beta=0.1, w_d=1.0, w_u=1.0):
    z0 = (kl_logp - kl_ref_logp).mean().detach().clamp(min=0)
    lr = logp - ref_logp
    loss = torch.where(desirable, w_d * (1 - torch.sigmoid(beta * (lr - z0))),
                       w_u * (1 - torch.sigmoid(beta * (z0 - lr))))
    return loss.mean()


def unpaired_data(n, seed, desirable_frac=0.3):
    P, A = make_prompts(n, seed)
    g = torch.Generator().manual_seed(seed + 5)
    good = torch.rand(n, generator=g) < desirable_frac
    wrong = DIGIT[(torch.tensor([int(_tk.id_to_token(int(a))) for a in A]) + torch.randint(1, 10, (n,), generator=g)) % 10]
    Y = torch.stack([torch.where(good, A, wrong), torch.full((n,), DOT)], 1)
    return P, Y, good


# =============================== [RESEARCH] raw PyTorch KTO loop ===============================
# [ref-begin]
def seq_logps(net, P, Y):
    logits = net(torch.cat([P, Y], 1))[:, P.shape[1] - 1:-1]
    return (logits.log_softmax(-1).gather(-1, Y.unsqueeze(-1)).squeeze(-1) * (Y != PAD)).sum(1)


def raw_kto(net, ref_net, loader, *, epochs, lr=1e-3, ticks=None, **kw):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        for P, Y, lab in loader:
            if ticks is not None:
                ticks.append(time.process_time())
            Ykl = Y.roll(1, 0)                         # mismatched pairs (TRL collator)
            lp = seq_logps(net, P, Y)
            with torch.no_grad():
                kl_p = seq_logps(net, P, Ykl); rl = seq_logps(ref_net, P, Y); kl_r = seq_logps(ref_net, P, Ykl)
            loss = kto_loss(lp, rl, lab, kl_p, kl_r, **kw)
            opt.zero_grad(); loss.backward(); opt.step()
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


class KTOObjective(Objective):
    """KTO as an NNx Objective. One 'kto' LossTerm (per-row sum / row count). z0 is estimated per
    microbatch from mismatched pairs, as TRL does per device batch (kto_trainer.py:1532-1533)."""

    def __init__(self, ref, *, beta=0.1, w_d=1.0, w_u=1.0, pad=PAD):
        super().__init__()
        self.ref, self.beta, self.w_d, self.w_u, self.pad, self.ticks = ref, beta, w_d, w_u, pad, []

    def check_run(self, model, *, optimizers, callbacks):
        self.ref.net.requires_grad_(False); self.ref.net.eval()   # not in NNx yet: public freeze_apart

    def __call__(self, ctx):
        self.ticks.append(time.process_time())
        m, (P, Y, lab) = ctx.model, ctx.batch
        m.net.train()
        lp = lambda net, Yb: _response_logprobs(net, P, Yb, pad_token_id=self.pad, prompt_packing=True)
        Ykl = Y.roll(1, 0)                             # not in NNx yet: an unpaired KTO dataset/collator
        pl = lp(m.net, Y)
        with torch.no_grad():
            kl_p, rl, kl_r = lp(m.net, Ykl), lp(self.ref.net, Y), lp(self.ref.net, Ykl)
        z0 = (kl_p - kl_r).mean().clamp(min=0)
        r = pl - rl
        rows = torch.where(lab, self.w_d * (1 - torch.sigmoid(self.beta * (r - z0))),
                           self.w_u * (1 - torch.sigmoid(self.beta * (z0 - r))))
        rec = NNEvaluationDataPoint(extra={"z0": float(z0), "reward_desirable": float(r.detach()[lab].mean()) if lab.any() else 0.0,
                                           "reward_undesirable": float(r.detach()[~lab].mean()) if (~lab).any() else 0.0})
        return ObjectiveResult([LossTerm("kto", rows.sum(), len(P))], rec)


def make_eval_step(P_val, A_val):
    def eval_step(ctx):
        pc = p_correct(ctx.model.net, P_val, A_val)
        return NNEvaluationDataPoint(loss=1.0 - pc, metrics={"p_correct": pc})
    return eval_step


def nnx_kto(policy, ref, loader, P_val, A_val, *, epochs, lr=1e-3, salt="kto", accumulate=1, **kw):
    obj = KTOObjective(ref, **kw)
    with quiet():
        run = policy.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True, train_loader=loader,
                                                val_loader=[(P_val, A_val)],
                                                optim=NNOptimParams.builder().adam(max_lr=lr).accumulate_grad(accumulate).build()),
                           objective=obj, eval_step_fn=make_eval_step(P_val, A_val), salt=salt,
                           components=[FrozenModelState("kto.reference", ref)])
    return run, obj
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


if __name__ == "__main__":
    t0 = time.process_time()
    P_val, A_val = make_prompts(256, seed=12)
    base = sft(new_lm(), correct_frac=0.3)
    print(f"SFT start p_correct(val) = {p_correct(base.net, P_val, A_val):.3f}")
    P, Y, lab = unpaired_data(320, seed=31)
    n_d, n_u = int(lab.sum()), int((~lab).sum())
    W = dict(beta=0.1, w_d=1.0, w_u=0.4)              # TRL guidance: w_d*n_d / (w_u*n_u) in [1, 4/3]
    print(f"unpaired rows: {n_d} desirable / {n_u} undesirable; w_d*n_d/(w_u*n_u) = {W['w_d'] * n_d / (W['w_u'] * n_u):.2f}")
    loader = DataLoader(TensorDataset(P, Y, lab), batch_size=16, shuffle=True)

    try:                                               # the paired DPO step cannot read unpaired rows
        pol = copy.deepcopy(base)
        with quiet():
            pol.train(params=NNTrainParams(n_epochs=1, train_loader=loader, overwrite_existing=True),
                      train_step_fn=dpo_train_step_factory(copy.deepcopy(base), pad_token_id=PAD), salt="kto-dpo")
        print("[ok] dpo factory on unpaired rows (unexpected)")
    except Exception as e:
        print(f"[refused] dpo_train_step_factory on (prompt, completion, label) rows: {type(e).__name__}: {str(e)[:120]}")

    # parity with the core on one fixed batch
    Pb, Yb, lb = next(iter(DataLoader(TensorDataset(P, Y, lab), batch_size=16)))
    lp = lambda net, YY: _response_logprobs(net, Pb, YY, pad_token_id=PAD, prompt_packing=True)
    with torch.no_grad():
        a, b, c, d = lp(base.net, Yb), lp(base.net, Yb) - 0.3, lp(base.net, Yb.roll(1, 0)), lp(base.net, Yb.roll(1, 0)) - 0.5
    z0 = (c - d).mean().clamp(min=0); r = a - b
    mine = torch.where(lb, W["w_d"] * (1 - torch.sigmoid(W["beta"] * (r - z0))), W["w_u"] * (1 - torch.sigmoid(W["beta"] * (z0 - r)))).mean()
    print(f"objective formula vs c02 kto_loss |diff| = {abs(float(mine) - float(kto_loss(a, b, lb, c, d, **W))):.1e}")

    pol, ref = copy.deepcopy(base), copy.deepcopy(base)
    run, obj = nnx_kto(pol, ref, loader, P_val, A_val, epochs=3, **W)
    ex = [i.train_edp.extra for i in run.idps if i.train_edp is not None]
    print(f"NNx KTO: {len(ex)} steps; val p_correct per epoch {[round(i.val_edp.metrics['p_correct'], 3) for i in run.idps if i.val_edp is not None]}; "
          f"last step z0 {ex[-1]['z0']:.3f}, reward desirable {ex[-1]['reward_desirable']:+.2f} / undesirable {ex[-1]['reward_undesirable']:+.2f}")
    net_raw = copy.deepcopy(base.net); torch.manual_seed(0)
    raw_kto(net_raw, base.net, loader, epochs=3, **W)
    print(f"raw KTO: val p_correct {p_correct(net_raw, P_val, A_val):.3f}")

    polb = GenerativeNNModel(net_params=base.net_params, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY,
                             precision=PrecisionPolicy("bf16")), tokenizer=TOK)
    polb.net.load_state_dict(base.net.state_dict())
    run, _ = nnx_kto(polb, copy.deepcopy(base), loader, P_val, A_val, epochs=1, accumulate=2, salt="kto-bf16", **W)
    print(f"[ok] KTO Objective + accumulate_grad(2) + bf16: {len(run.idps)} microbatches (z0 is per microbatch, as TRL per device batch)")

    nn_t, raw_t = [], []
    for rep in range(5):
        _, ob = nnx_kto(copy.deepcopy(base), copy.deepcopy(base), loader, P_val, A_val, epochs=1, salt=f"t{rep}", **W)
        nn_t.append((ob.ticks[-1] - ob.ticks[0]) / (len(ob.ticks) - 1))
        tk = []; raw_kto(copy.deepcopy(base.net), base.net, loader, epochs=1, ticks=tk, **W)
        raw_t.append((tk[-1] - tk[0]) / (len(tk) - 1))
    print(f"per-step CPU ms (min of 5, B=16, 4 forwards each): NNx KTOObjective {1e3 * min(nn_t):.2f} | raw loop {1e3 * min(raw_t):.2f}")
    print(f"LOC (non-blank, non-comment): research loop {count_loc('ref')} + core 7 | NNx today {count_loc('nnx')}")
    print(f"total CPU s {time.process_time() - t0:.1f}")
