"""05 - Masked diffusion language model (LLaDA loss = MDLM linear-schedule NELBO; LLaDA low-confidence sampler) in NNx.

Research code replaced: research_generative_representation_science.md, Q2 block 5 (tested core: genrep/cores/mdlm.py):
loss from LLaDA's GUIDELINES.md (ML-GSAI/LLaDA, MIT models/code) = MDLM continuous-time SUBS NELBO for alpha_t = 1 - t
(kuleshov-group/mdlm, Apache-2.0): per sequence t ~ U(0,1), p = (1-eps) t + eps, mask each token w.p. p,
loss = sum over masked tokens of CE / p, divided by B * L. Sampler: LLaDA generate.py low-confidence remasking.
TransformerNN is causal-only, so the bidirectional net is built from nnx.ViTBlock (workaround A, recommended);
workaround B (patching TransformerNN's causal mask) is shown and measured but not recommended.
"""
import contextlib, importlib.util, io, os, time
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
import nnx
import nnx.nn.net.transformer_layers as tl
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams, NNCheckpoint, Checkpoints,
                 Nets, Losses, Objective, ObjectiveContext, ObjectiveResult, LossTerm, NNEvaluationDataPoint,
                 ComponentSpec, ModelSpec, ViTBlock, register_model_factory, set_seed)
from nnx.nn.net.transformer_layers import RMSNorm

REF_DIR = "/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores"


def load_ref(name):
    path = os.path.join(REF_DIR, name + ".py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("ref_" + name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.process_time(); fn(); best = min(best, time.process_time() - t0)
    return best


# --- method: begin -----------------------------------------------------------------------------------------
class BidirectionalTokenNet(nn.Module):
    """not in NNx yet (P-TFM-OPTS causal=False): a bidirectional token model from NNx parts (nnx.ViTBlock has
    no causal mask; RMSNorm from nnx.nn.net.transformer_layers). Learned positions: ViTBlock has no RoPE."""

    def __init__(self, vocab=11, d=64, layers=2, heads=4, max_len=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d); nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(ViTBlock(d_model=d, n_heads=heads) for _ in range(layers))
        self.norm, self.head = RMSNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        h = self.emb(ids) + self.pos[:, : ids.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


register_model_factory("study.bidirectional_token_net", 1, lambda cfg: BidirectionalTokenNet(**cfg))  # portable


class MaskedDiffusionObjective(Objective):
    """LLaDA / MDLM masked-diffusion NELBO as an NNx objective. One "masked_nelbo" LossTerm: sum over masked
    tokens of CE/p_mask, over the window's B*L tokens (exactly LLaDA's normalisation; accumulation-exact).
    t and the mask come from the objective's own checkpointed generator. The model must be bidirectional."""

    def __init__(self, mask_id, *, eps=1e-3, seed=None, draw_fn=None, nonfinite="fail"):
        super().__init__(nonfinite=nonfinite)
        self.mask_id, self.eps, self.seed, self.draw_fn, self._gen = int(mask_id), float(eps), seed, draw_fn, None

    def check_run(self, model, *, optimizers, callbacks):
        if isinstance(model.net, nnx.TransformerNN) and tl.build_causal_mask is _CAUSAL:
            raise ValueError("TransformerNN is causal-only: a masked diffusion LM needs a bidirectional net")
        self._gen = None

    @property
    def generator(self):
        if self._gen is None:
            seed = self.seed if self.seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            self._gen = torch.Generator().manual_seed(seed)
        return self._gen

    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        ids = ctx.batch[0].to(model.device)
        b, l = ids.shape
        t, u = self.draw_fn(ids, self.generator) if self.draw_fn else \
            (torch.rand(b, generator=self.generator), torch.rand(b, l, generator=self.generator))
        p_mask = ((1 - self.eps) * t.to(ids.device) + self.eps)[:, None].expand(b, l)
        masked = u.to(ids.device) < p_mask
        logits = ctx.full_precision(model.net(torch.where(masked, self.mask_id, ids)))
        nll = F.cross_entropy(logits[masked], ids[masked], reduction="none") / p_mask[masked]
        term = LossTerm("masked_nelbo", nll.sum(), b * l)
        acc = float((logits[masked].argmax(-1) == ids[masked]).float().mean()) if masked.any() else float("nan")
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={"masked_token_acc": acc}))

    def component_spec(self):
        return ComponentSpec("masked_diffusion.objective", version=1)

    def component_state(self):
        return {"spec": [self.mask_id, self.eps], "generator": None if self._gen is None else self._gen.get_state()}

    def check_component_state(self, state, *, version):
        return [] if state.get("spec") == [self.mask_id, self.eps] else ["masked-diffusion spec mismatch"]

    def load_component_state(self, state, *, version):
        self._gen = None
        if state["generator"] is not None:
            self._gen = torch.Generator(); self._gen.set_state(state["generator"])


@torch.no_grad()
def unmask_region(net, x, mask_id, lo, hi, steps):
    """not in NNx yet: nnx.generation is autoregressive (KV cache, one str prompt). LLaDA-style iterative
    unmasking with low-confidence remasking: each step commits the most confident masked tokens in [lo, hi)."""
    n_masked = (x[:, lo:hi] == mask_id).sum(1)
    quota = (n_masked[:, None] // steps).repeat(1, steps)
    quota[torch.arange(steps)[None] < (n_masked % steps)[:, None]] += 1   # spread the remainder
    for i in range(steps):
        is_mask = x == mask_id
        conf, x0 = F.softmax(net(x).double(), -1).max(-1)
        x0 = torch.where(is_mask, x0, x)
        conf[:, :lo] = -float("inf"); conf[:, hi:] = -float("inf")
        conf = torch.where(is_mask, conf, torch.tensor(-float("inf"), dtype=conf.dtype))
        for j in range(x.shape[0]):
            idx = conf[j].topk(int(quota[j, i])).indices
            x[j, idx] = x0[j, idx]
    return x


@torch.no_grad()
def low_confidence_generate(model, prompt, mask_id, gen_length=12, steps=12, block_length=12):
    """Prompt continuation over semi-autoregressive blocks (LLaDA generate, greedy)."""
    net = model.net; was = net.training; net.eval()
    try:
        B, P = prompt.shape
        x = torch.full((B, P + gen_length), mask_id, dtype=torch.long); x[:, :P] = prompt
        n_blocks = gen_length // block_length
        for blk in range(n_blocks):
            unmask_region(net, x, mask_id, P + blk * block_length, P + (blk + 1) * block_length, steps // n_blocks)
        return x
    finally:
        net.train(was)


@torch.no_grad()
def infill(model, template, mask_id, steps):
    """Fill every MASK of a template (any positions), one block."""
    net = model.net; was = net.training; net.eval()
    try:
        return unmask_region(net, template.clone(), mask_id, 0, template.shape[1], steps)
    finally:
        net.train(was)
# --- method: end -------------------------------------------------------------------------------------------

_CAUSAL = tl.build_causal_mask
V, MASK, L = 11, 10, 16                       # tokens 0..9, MASK = 10; data: a, a+1, ... (mod 10)


def successor_data(n, g):
    return (torch.randint(0, 10, (n, 1), generator=g) + torch.arange(L)) % 10


def successor_rate(x):
    return float(((x[:, 1:] - x[:, :-1]) % 10 == 1).float().mean())


def infill_acc(model, seqs):  # mask the first 12 tokens, keep the last 4: only a bidirectional net can use them
    tmpl = seqs.clone(); tmpl[:, :12] = MASK
    return float((infill(model, tmpl, MASK, 12) == seqs).float().mean())


@contextlib.contextmanager
def bidirectional_transformer_nn():  # workaround B: process-global patch of TransformerNN's mask (NOT recommended)
    tl.build_causal_mask = lambda seq_len, device=None: torch.zeros(seq_len, seq_len, device=device)
    try:
        yield
    finally:
        tl.build_causal_mask = _CAUSAL


# --- driver: begin -----------------------------------------------------------------------------------------
def train(model, objective, loader, epochs):
    return quiet(model.train, params=NNTrainParams(n_epochs=epochs, train_loader=loader, seed=0, overwrite_existing=True,
                                                   optim=NNOptimParams.builder().adamw(max_lr=1e-3).build()), objective=objective)


if __name__ == "__main__":
    set_seed(0)
    data = successor_data(64 * 200, torch.Generator().manual_seed(0))
    loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)          # 200 steps/epoch
    test = successor_data(64, torch.Generator().manual_seed(1))
    prompts = test[:, :4]
    print("== (b) NNx today, workaround A: bidirectional net from nnx.ViTBlock via a registered ModelSpec")
    spec = ModelSpec("study.bidirectional_token_net", 1, {"vocab": V, "d": 64, "layers": 2, "heads": 4})
    m = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY))
    for steps, epochs in ((300, None), (2000, 10)):
        if epochs is None:
            mm = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY))
            train(mm, MaskedDiffusionObjective(MASK, seed=0), [b for _, b in zip(range(300), loader)], 1)
        else:
            run = train(m, MaskedDiffusionObjective(MASK, seed=0), loader, epochs); mm = m
        out = low_confidence_generate(mm, prompts, MASK)
        print(f"{steps:>4} steps: correct successor pairs in 64 samples (4-token prompt + 12 generated) = {successor_rate(out):.3f};"
              f" suffix-conditioned infilling token accuracy = {infill_acc(mm, test):.3f}")
    rec = run.idps
    print(f"masked NELBO {sum(i.train_edp.loss for i in rec[:50]) / 50:.3f}->{sum(i.train_edp.loss for i in rec[-50:]) / 50:.3f}; "
          f"masked-token acc (last 50) {sum(i.train_edp.metrics['masked_token_acc'] for i in rec[-50:]) / 50:.3f}")
    print("sample:", low_confidence_generate(m, prompts[:1], MASK)[0].tolist())
    re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    same = torch.equal(low_confidence_generate(re, prompts, MASK), low_confidence_generate(m, prompts, MASK))
    print(f"rebuilt from the LAST checkpoint through the registered factory: {type(re.net).__name__}, identical samples={same}")
# --- driver: end -------------------------------------------------------------------------------------------

    print("== TransformerNN (Nets.TRANSFORMER) as the denoiser")
    tp = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=64, n_heads=4, max_seq_len=32,
                             hidden_dims=None, dropout_prob=0.0)
    try:
        train(NNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY)),
              MaskedDiffusionObjective(MASK, seed=0), loader, 1)
    except ValueError as e:
        print(f"as shipped: refused by the objective's check_run: {e}")
    with bidirectional_transformer_nn():
        tm = NNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
        train(tm, MaskedDiffusionObjective(MASK, seed=0), loader, 10)
        rate_b, fill_b = successor_rate(low_confidence_generate(tm, prompts, MASK)), infill_acc(tm, test)
    print(f"workaround B (mask patched, RoPE kept), 2,000 steps: successor pairs {rate_b:.3f}, infilling acc {fill_b:.3f}; "
          f"after the patch is lifted (e.g. a reloaded checkpoint) the same weights give successor pairs "
          f"{successor_rate(low_confidence_generate(tm, prompts, MASK)):.3f}, infilling acc {infill_acc(tm, test):.3f} (silently causal)")

    print("== numeric match vs the reference core (same net, same global-RNG draws)")
    ref = load_ref("mdlm")
    if ref is None:
        print("reference core not found; skipped")
    else:
        xb = data[:64]
        torch.manual_seed(9); r = ref.masked_diffusion_loss(m.net, xb, MASK).item()
        obj = MaskedDiffusionObjective(MASK, seed=0, draw_fn=lambda ids, g: (torch.rand(ids.shape[0]), torch.rand(ids.shape)))
        m.net.train()
        torch.manual_seed(9); v = obj(ObjectiveContext(model=m, batch=(xb,), epoch_idx=0, batch_idx=0)).terms[0].value
        print(f"reference {r:.6f}  NNx objective {v:.6f}  |diff|={abs(r - v):.1e}")
        ref_out = ref.generate(m.net, prompts, MASK, gen_length=12, steps=12, block_length=12)
        print(f"sampler: NNx-today vs reference generate() identical tokens = {torch.equal(ref_out, low_confidence_generate(m, prompts, MASK))}")

        print("== efficiency (CPU process time, 1 thread, min of 5)")
        batches = [b for _, b in zip(range(45), DataLoader(TensorDataset(data), batch_size=64))]

        def nnx_k(k):
            torch.manual_seed(0); train(NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY)),
                                        MaskedDiffusionObjective(MASK, seed=0), batches[:k], 1)

        def raw_k(k):
            torch.manual_seed(0); net = BidirectionalTokenNet(V); opt = torch.optim.AdamW(net.parameters(), 1e-3)
            for (xb,) in batches[:k]:
                loss = ref.masked_diffusion_loss(net, xb, MASK); opt.zero_grad(); loss.backward(); opt.step()

        n1, n2, r1, r2 = cpu_min(lambda: nnx_k(5)), cpu_min(lambda: nnx_k(45)), cpu_min(lambda: raw_k(5)), cpu_min(lambda: raw_k(45))
        ps_n, ps_r = (n2 - n1) / 40, (r2 - r1) / 40
        print(f"train step (B=64, L=16, d=64, 2 layers): NNx objective {1e3 * ps_n:.2f} ms/step (+{n1 - 5 * ps_n:.2f} s fixed per train(), "
              f"phase checkpoints on) | raw reference loop {1e3 * ps_r:.2f} ms/step | ratio {ps_n / ps_r:.2f}x")
        s_n = cpu_min(lambda: low_confidence_generate(m, prompts, MASK))
        s_r = cpu_min(lambda: ref.generate(m.net, prompts, MASK, gen_length=12, steps=12, block_length=12))
        print(f"sampling 64 x 12 tokens (12 denoising steps): NNx-today {1e3 * s_n:.1f} ms | reference {1e3 * s_r:.1f} ms")
