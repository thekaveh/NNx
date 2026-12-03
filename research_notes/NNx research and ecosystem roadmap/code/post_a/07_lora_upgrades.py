"""07 LoRA recipe upgrades (rsLoRA, PiSSA init, LoRA+, adapter merge / unmerge / disable, DoRA,
LoRA-DPO with the adapter-disabled policy as reference) — research code vs NNx today.

Same toy task as 01. Base = noisy-SFT model (30% correct). Task = LoRA fine-tune on CLEAN labels
(NNx CausalLMTask objective), adapters on every Linear in the blocks ("blocks.*"; lm_head is tied to
the embedding, so it stays frozen and unwrapped).
  [RESEARCH]  c04_lora core (PEFT 0.22 formulas) wrapped onto the same net + a raw training loop.
  [NNX TODAY] nnx.peft.apply_lora_to / apply_dora_to + NNParamGroupSpec + CausalLMTask; rsLoRA via
              alpha*sqrt(r); PiSSA, merge/unmerge/disable as raw torch on LoRALinear's public fields.
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 07_lora_upgrades.py
"""
import contextlib, copy, io, math, os, tempfile, time
import torch
import torch.nn.functional as F
from torch import nn
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, NNParamGroupSpec, Nets, Losses, Objective,
                 ObjectiveResult, LossTerm, apply_lora_to, apply_dora_to, save_lora_weights, load_lora_weights,
                 train_bpe, set_seed)
from nnx.peft import LoRALinear
from nnx.finetune import freeze
from nnx.lm_tasks import CausalLMTask
from nnx.paradigms.dpo import _response_logprobs   # private (dpo.py:334)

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


# ---------------- reference core (verbatim from cores/c04_lora.py; PEFT 0.22) ----------------
class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16.0, rslora=False, init="default"):
        super().__init__()
        self.base, self.r = base, r
        for p in base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / math.sqrt(r) if rslora else alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if init == "pissa":
            self.pissa_init_()

    @torch.no_grad()
    def pissa_init_(self):
        W = self.base.weight.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        Sr = S[: self.r] / self.scaling
        self.lora_A.copy_(torch.diag(Sr.sqrt()) @ Vh[: self.r])
        self.lora_B.copy_(U[:, : self.r] @ torch.diag(Sr.sqrt()))
        resid = W - self.scaling * self.lora_B @ self.lora_A
        self.base.weight.copy_(resid.to(self.base.weight.dtype))

    def forward(self, x):
        return self.base(x) + self.scaling * (x @ self.lora_A.T) @ self.lora_B.T


def loraplus_param_groups(model: nn.Module, lr: float, ratio: float = 16.0, wd: float = 0.0):
    a = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" not in n]
    b = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    return [{"params": a, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr * ratio, "weight_decay": wd}]


def clean_sft_batches(n=512, seed=3):
    P, A = make_prompts(n, seed)
    ids = torch.cat([P, A[:, None], torch.full((n, 1), DOT)], 1)
    mask = torch.zeros_like(ids, dtype=torch.bool); mask[:, 4:] = True
    return ids, mask


# =============================== [RESEARCH] raw PyTorch LoRA fine-tune ===============================
# [ref-begin]
def wrap_raw(net, **kw):
    for name, mod in list(net.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and full.startswith("blocks."):
                setattr(mod, cname, LoRA(child, **kw))
    for n, p in net.named_parameters():
        p.requires_grad_("lora_" in n)
    return net


def raw_lora_train(net, ids, mask, *, epochs, lr=3e-3, plus=None, ticks=None):
    groups = loraplus_param_groups(net, lr, plus, 1e-2) if plus else [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-2); g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for idx in torch.randperm(len(ids), generator=g).split(64):
            if ticks is not None:
                ticks.append(time.process_time())
            x, m = ids[idx], mask[idx][:, 1:]
            logits = net(x[:, :-1])
            loss = F.cross_entropy(logits[m], x[:, 1:][m])
            opt.zero_grad(); loss.backward(); opt.step()
# [ref-end]


# =============================== [NNX TODAY] ===============================
# [nnx-begin]
def lora_modules(net):
    return [m for m in net.modules() if isinstance(m, LoRALinear)]


@torch.no_grad()
def pissa_init_(net):
    """not in NNx yet (LoRALinear has no init= option, lora.py:105-153): PiSSA on NNx LoRALinear fields."""
    for m in lora_modules(net):
        W = m.base.weight.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        Sr = S[: m.r] / m.scaling
        m.lora_A.copy_(torch.diag(Sr.sqrt()) @ Vh[: m.r]); m.lora_B.copy_(U[:, : m.r] @ torch.diag(Sr.sqrt()))
        m.base.weight.copy_((W - m.scaling * m.lora_B @ m.lora_A).to(m.base.weight.dtype))


@torch.no_grad()
def merge_(net):
    """not in NNx yet (no merge/unmerge in nnx.peft): W <- W + scaling * B @ A, adapter path muted."""
    for m in lora_modules(net):
        m.base.weight.add_(m.scaling * m.lora_B @ m.lora_A); m.merged_scaling, m.scaling = m.scaling, 0.0


@torch.no_grad()
def unmerge_(net):
    for m in lora_modules(net):
        m.scaling = m.merged_scaling; m.base.weight.sub_(m.scaling * m.lora_B @ m.lora_A)


@contextlib.contextmanager
def adapters_disabled(net):
    """not in NNx yet (no disable_adapter): base-only forward by zeroing the scaling temporarily."""
    saved = [(m, m.scaling) for m in lora_modules(net)]
    for m, _ in saved:
        m.scaling = 0.0
    try:
        yield
    finally:
        for m, s in saved:
            m.scaling = s


def nnx_lora_finetune(model, ids, mask, P_val, A_val, *, epochs, lr=3e-3, groups=None, salt="lora"):
    task = CausalLMTask(vocab_size=V)
    optim = NNOptimParams.builder().adamw(max_lr=lr)
    if groups:
        optim = optim.param_groups(groups)
    with quiet():
        run = model.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True,
                                               train_loader=DataLoader(TensorDataset(ids, mask), batch_size=64, shuffle=True),
                                               val_loader=DataLoader(TensorDataset(ids[:256], mask[:256]), batch_size=256),
                                               optim=optim.build()),
                          objective=task.objective(), eval_step_fn=task.eval_step(), salt=salt)
    return run, p_correct(model.net, P_val, A_val)


class LoRADPOObjective(Objective):
    """DPO whose reference is the SAME policy net with adapters disabled (no reference copy)."""
    def __init__(self, beta=0.1):
        super().__init__(); self.beta = beta

    def __call__(self, ctx):
        m, (P, C, R) = ctx.model, ctx.batch
        m.net.train()
        lp = lambda Y: _response_logprobs(m.net, P, Y, pad_token_id=PAD, prompt_packing=True)
        pc, pr = lp(C), lp(R)
        with torch.no_grad(), adapters_disabled(m.net):
            rc, rr = lp(C), lp(R)
        loss = -F.logsigmoid(self.beta * ((pc - rc) - (pr - rr)))
        return ObjectiveResult([LossTerm("dpo", loss.sum(), len(P))])
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def n_trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


if __name__ == "__main__":
    t0 = time.process_time()
    P_val, A_val = make_prompts(256, seed=12)
    base = sft(new_lm(), correct_frac=0.3)
    ids, mask = clean_sft_batches()
    print(f"base (noisy SFT) p_correct {p_correct(base.net, P_val, A_val):.3f}; total params {sum(p.numel() for p in base.net.parameters())}")
    r, alpha, EPOCHS = 4, 8.0, 2

    results = {}
    def variant(name, alpha_eff=alpha, init=None, groups=None, dora=False):
        m = copy.deepcopy(base); set_seed(5)
        freeze(m.net, "*")                             # PEFT parity: apply_lora_to freezes ONLY the wrapped Linears
        n = (apply_dora_to if dora else apply_lora_to)(m.net, "blocks.*", r=r, alpha=alpha_eff)
        x = P_val[:8]
        with torch.no_grad():
            before = m.net(x)
        if init == "pissa":
            pissa_init_(m.net)
        with torch.no_grad():
            drift = float((m.net(x) - before).abs().max())
        run, pc = nnx_lora_finetune(m, ids, mask, P_val, A_val, epochs=EPOCHS, groups=groups, salt=f"lora-{name}")
        results[name] = m
        sc = lora_modules(m.net)[0].scaling
        print(f"{name:22s} wrapped {n:2d}, trainable {n_trainable(m.net):5d}, scaling {sc:.2f}, init output drift {drift:.1e} | "
              f"val NLL {run.idps[-1].val_edp.loss:.3f}, p_correct {pc:.3f}")
        return m

    probe = copy.deepcopy(base); apply_lora_to(probe.net, "blocks.*", r=r, alpha=alpha)
    left = sorted({n.split(".")[-2] if "." in n else n for n, p in probe.net.named_parameters() if p.requires_grad and "lora_" not in n})
    print(f"apply_lora_to alone leaves {n_trainable(probe.net) - 4344} non-adapter params trainable ({left}: tied embedding + RMSNorm gains); "
          "below, freeze(net, '*') runs first for PEFT parity")
    print(f"LoRA fine-tune on clean labels, r={r}, alpha={alpha}, {EPOCHS} epochs x 8 steps, AdamW lr 3e-3:")
    variant("lora (alpha/r)")
    variant("rsLoRA (alpha/sqrt r)", alpha_eff=alpha * math.sqrt(r))      # NNx today: pass alpha*sqrt(r)
    pis = variant("PiSSA init", init="pissa")
    plus = variant("LoRA+ (lr_B = 16 lr)", groups=[NNParamGroupSpec(name_pattern="*lora_B", lr_multiplier=16.0)])
    variant("DoRA (apply_dora_to)", dora=True)

    # LoRA+ grouping: the groups NNx's optimizer factory builds (finetune/param_groups.py:151) vs the PEFT-style core
    from nnx.finetune.param_groups import build_param_groups
    ng = build_param_groups(plus.net, [NNParamGroupSpec(name_pattern="*lora_B", lr_multiplier=16.0)], default_lr=3e-3, default_weight_decay=1e-2)
    cg = loraplus_param_groups(plus.net, 3e-3)
    print("LoRA+ groups NNx (n_tensors, lr):", [(len(d["params"]), round(d.get("lr", 3e-3), 4)) for d in ng],
          "| core:", [(len(d["params"]), round(d["lr"], 4)) for d in cg])

    # Adapter ops on the trained LoRA+ model: merge, unmerge, disable
    m = results["lora (alpha/r)"]; x = P_val[:32]
    with torch.no_grad():
        y_ad = m.net(x)
        merge_(m.net); y_merged = m.net(x)
        unmerge_(m.net); y_unmerged = m.net(x)
        with adapters_disabled(m.net):
            y_off = m.net(x)
        y_base = base.net(x)
    print(f"merge: |merged - adapter| {float((y_merged - y_ad).abs().max()):.1e}; unmerge: |unmerged - adapter| "
          f"{float((y_unmerged - y_ad).abs().max()):.1e}; disable: |disabled - base| {float((y_off - y_base).abs().max()):.1e}")

    # PiSSA + adapter-only save: the base residual is NOT in the adapter file
    path = save_lora_weights(pis.net, os.path.join(tempfile.mkdtemp(), "pissa_lora.pt"))
    fresh = copy.deepcopy(base); apply_lora_to(fresh.net, "blocks.*", r=r, alpha=alpha)
    with torch.no_grad():
        gap = float((fresh.net(x) - pis.net(x)).abs().max())
    print(f"PiSSA adapter-only round trip: loaded {load_lora_weights(fresh.net, path)} tensors; |reloaded - trained| = "
          f"{gap:.2f} (the mutated base residual is not in the adapter file)")
    rs = results["rsLoRA (alpha/sqrt r)"]
    path2 = save_lora_weights(rs.net, os.path.join(tempfile.mkdtemp(), "rs_lora.pt"))
    fresh2 = copy.deepcopy(base); apply_lora_to(fresh2.net, "blocks.*", r=r, alpha=alpha * math.sqrt(r)); load_lora_weights(fresh2.net, path2)
    with torch.no_grad():
        gap2 = float((fresh2.net(x) - rs.net(x)).abs().max())
    print(f"plain (rs)LoRA adapter-only round trip: |reloaded - trained| = {gap2:.1e} (only if the caller re-passes alpha*sqrt(r); "
          f"the adapter file stores no r/alpha/scaling)")

    # LoRA-DPO with the adapter-disabled policy as its own reference (no reference copy in memory)
    prompts = [TOK.decode(p.tolist()) for p in make_prompts(160, 21)[0]]
    ans = [int(_tk.id_to_token(int(a))) for a in make_prompts(160, 21)[1]]
    C = torch.stack([torch.tensor([DIGIT[a], DOT]) for a in ans]); Rj = torch.stack([torch.tensor([DIGIT[(a + 3) % 10], DOT]) for a in ans])
    Pp = make_prompts(160, 21)[0]
    pol = copy.deepcopy(base); freeze(pol.net, "*"); apply_lora_to(pol.net, "blocks.*", r=r, alpha=alpha)
    with quiet():
        run = pol.train(params=NNTrainParams(n_epochs=3, seed=0, overwrite_existing=True,
                                             train_loader=DataLoader(TensorDataset(Pp, C, Rj), batch_size=16, shuffle=True),
                                             optim=NNOptimParams.builder().adam(max_lr=3e-3).build()),
                        objective=LoRADPOObjective(beta=0.1), salt="lora-dpo")
    ref_bytes = sum(p.numel() * p.element_size() for p in base.net.parameters())
    print(f"LoRA-DPO (reference = adapters disabled): loss {run.idps[0].train_edp.loss:.4f} -> {run.idps[-1].train_edp.loss:.4f}, "
          f"p_correct {p_correct(pol.net, P_val, A_val):.3f}; reference copy avoided: {ref_bytes} bytes "
          f"(dpo_train_step_factory refuses a reference sharing parameters with the policy, dpo.py:156)")

    # Efficiency: LoRA fine-tune step, NNx (CausalLMTask objective) vs raw loop with the c04 module
    nn_t, raw_t = [], []
    for rep in range(5):
        tk = []
        m = copy.deepcopy(base); freeze(m.net, "*"); apply_lora_to(m.net, "blocks.*", r=r, alpha=alpha)
        obj = CausalLMTask(vocab_size=V).objective()
        class Timed(type(obj)):
            def __call__(self, ctx):
                tk.append(time.process_time()); return super().__call__(ctx)
        obj.__class__ = Timed
        with quiet():
            m.train(params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True,
                                         train_loader=DataLoader(TensorDataset(ids, mask), batch_size=64, shuffle=True),
                                         optim=NNOptimParams.builder().adamw(max_lr=3e-3).build()), objective=obj, salt=f"t{rep}")
        nn_t.append((tk[-1] - tk[0]) / (len(tk) - 1))
        tk2 = []; raw_lora_train(wrap_raw(copy.deepcopy(base.net), r=r, alpha=alpha), ids, mask, epochs=1, ticks=tk2)
        raw_t.append((tk2[-1] - tk2[0]) / (len(tk2) - 1))
    net_raw = wrap_raw(copy.deepcopy(base.net), r=r, alpha=alpha)
    raw_lora_train(net_raw, ids, mask, epochs=EPOCHS)
    print(f"raw c04 LoRA loop ({EPOCHS} epochs): p_correct {p_correct(net_raw, P_val, A_val):.3f}")
    print(f"per-step CPU ms (min of 5, batch 64): NNx LoRA + CausalLMTask objective {1e3 * min(nn_t):.2f} | raw loop {1e3 * min(raw_t):.2f}")
    print(f"LOC (non-blank, non-comment): research loop {count_loc('ref')} + core 33 | NNx today helpers {count_loc('nnx')} "
          f"(rsLoRA and LoRA+ need 0 extra lines; the rest is PiSSA, merge/unmerge, disable and LoRA-DPO)")
    print(f"total CPU s {time.process_time() - t0:.1f}")
