"""08 QLoRA: NF4 frozen base + LoRA — research code vs NNx today.

Same toy task as 01, but a wider model (d_model 128, ffn_mult 3 -> FFN hidden 256): torchao NF4 with
the QLoRA defaults (block 64, scaler block 256) needs every quantised weight's numel divisible by
64*256 = 16384, and NNx.train() deep-copies the state_dict at start (nn_model.py:6005), which makes
torchao re-quantise each NF4Tensor with those DEFAULT sizes (nf4_tensor.py:201-203) — the d_model-32
model of the other scripts fails there (shown below). Base = noisy-SFT model; its blocks' Linear
weights are stored as torchao NF4Tensor and a LoRA is trained on clean labels.
  [RESEARCH]  c05_nf4 core (block-absmax + 16-level NormalFloat codebook) + raw training loop.
  [NNX TODAY] torchao.quantization.to_nf4 swapped into the nn.Linear weights by hand, then
              nnx.finetune.freeze + nnx.peft.apply_lora_to + CausalLMTask (bitsandbytes is not
              installed here and NNx has no bitsandbytes/NF4 path).
Run:  cd <scratch>/research/map/post_a && PYTHONPATH=<nnx-develop>/src python 08_qlora_nf4.py
"""
import contextlib, copy, io, os, time, warnings
import torch
import torch.nn.functional as F
from torch import nn
torch.set_num_threads(1)
os.environ["NNX_TQDM_DISABLE"] = "1"         # NNx progress bar off (nn_model.py:2722-2726)
warnings.filterwarnings("ignore", module="torchao")
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, NNEvaluationDataPoint, NNCheckpoint, NNModel, Checkpoints, Nets, Losses,
                 apply_lora_to, train_bpe, set_seed)
from nnx.finetune import freeze
from nnx.lm_tasks import CausalLMTask
from torchao.quantization import to_nf4             # torchao 0.18 (BSD-3), already an NNx optional dependency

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


# ---------------- reference core (verbatim from cores/c05_nf4.py; torchao 0.18 codebook, no double quant) ----------------
NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])


def nf4_quantize(w, block=64):
    flat = w.reshape(-1, block).float()
    absmax = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
    codes = ((flat / absmax).unsqueeze(-1) - NF4).abs().argmin(-1).to(torch.uint8)
    return codes, absmax


def nf4_dequantize(codes, absmax, shape, dtype=torch.bfloat16):
    return (NF4[codes.long()] * absmax).reshape(shape).to(dtype)


class NF4LoRALinear(torch.nn.Module):
    def __init__(self, linear, r=8, alpha=16.0):
        super().__init__()
        self.shape = linear.weight.shape
        codes, absmax = nf4_quantize(linear.weight.detach())
        self.register_buffer("codes", codes)
        self.register_buffer("absmax", absmax)
        self.bias = linear.bias
        self.scaling = alpha / r
        self.lora_A = torch.nn.Parameter(torch.randn(r, self.shape[1]) / self.shape[1] ** 0.5)
        self.lora_B = torch.nn.Parameter(torch.zeros(self.shape[0], r))

    def forward(self, x):
        w = nf4_dequantize(self.codes, self.absmax, self.shape, x.dtype)
        y = torch.nn.functional.linear(x, w, self.bias)
        return y + self.scaling * (x @ self.lora_A.T) @ self.lora_B.T


def new_lm_q(d_model=128, seed=0):
    set_seed(seed)
    tp = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=d_model, n_heads=4, max_seq_len=16,
                             hidden_dims=None, dropout_prob=0.0, ffn_mult=3)
    return GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY), tokenizer=TOK)


def clean_sft_batches(n=512, seed=3):
    P, A = make_prompts(n, seed)
    ids = torch.cat([P, A[:, None], torch.full((n, 1), DOT)], 1)
    mask = torch.zeros_like(ids, dtype=torch.bool); mask[:, 4:] = True
    return ids, mask


def block_linears(net):
    return [(n, m) for n, m in net.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")]


# =============================== [RESEARCH] raw PyTorch QLoRA ===============================
# [ref-begin]
def wrap_raw_qlora(net, r, alpha):
    for name, lin in block_linears(net):
        parent, child = name.rsplit(".", 1)
        setattr(net.get_submodule(parent), child, NF4LoRALinear(lin, r=r, alpha=alpha))
    for n, p in net.named_parameters():
        p.requires_grad_("lora_" in n)
    return net


def raw_train(net, ids, mask, *, epochs, lr=3e-3, ticks=None):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for idx in torch.randperm(len(ids), generator=g).split(64):
            if ticks is not None:
                ticks.append(time.process_time())
            x, m = ids[idx], mask[idx][:, 1:]
            loss = F.cross_entropy(net(x[:, :-1])[m], x[:, 1:][m])
            opt.zero_grad(); loss.backward(); opt.step()
# [ref-end]


# =============================== [NNX TODAY] ===============================
# [nnx-begin]
def nf4_base_(net, block=64, scaler_block=256):
    """not in NNx yet (no NF4/bitsandbytes base in nnx.peft or nnx.quantize): store each frozen
    Linear weight as a torchao NF4Tensor; F.linear dispatches to torchao's linear_nf4."""
    for name, lin in block_linears(net):
        lin.weight = nn.Parameter(to_nf4(lin.weight.detach().contiguous(), block, scaler_block), requires_grad=False)


def qlora(model, r=4, alpha=8.0, **nf4):
    nf4_base_(model.net, **nf4)
    freeze(model.net, "*")
    return apply_lora_to(model.net, "blocks.*", r=r, alpha=alpha)    # LoRALinear accepts the NF4 weight (lora.py:141-146)


def finetune(model, ids, mask, *, epochs, salt, ticks=None):
    obj = CausalLMTask(vocab_size=V).objective()
    if ticks is not None:
        class Timed(type(obj)):
            def __call__(self, ctx):
                ticks.append(time.process_time()); return super().__call__(ctx)
        obj.__class__ = Timed
    with quiet():
        return model.train(params=NNTrainParams(n_epochs=epochs, seed=0, overwrite_existing=True,
                                                train_loader=DataLoader(TensorDataset(ids, mask), batch_size=64, shuffle=True),
                                                optim=NNOptimParams.builder().adamw(max_lr=3e-3).build()),
                           objective=obj, salt=salt)
# [nnx-end]


def count_loc(tag):
    src = open(os.path.abspath(__file__)).read().split(f"# [{tag}-begin]")[1].split(f"# [{tag}-end]")[0]
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def nf4_bytes(t):
    return sum(getattr(t, k).numel() * getattr(t, k).element_size() for k in
               ("quantized_data", "quantized_scalers", "quantization_factor", "scaler_mean", "nf4"))


if __name__ == "__main__":
    t0 = time.process_time()
    P_val, A_val = make_prompts(256, seed=12)
    ids, mask = clean_sft_batches()
    try:
        to_nf4(new_lm().net.blocks[0].ffn.w1.weight.detach(), 64, 256)
    except AssertionError as e:
        print(f"[refused] to_nf4 on the default FFN width (85 x 32): AssertionError: {e}")
    try:                                               # small shapes need a small scaler block; NNx's snapshot re-quantises
        tiny = new_lm_q(d_model=32); qlora(tiny, scaler_block=16)
        finetune(tiny, ids[:64], mask[:64], epochs=1, salt="tiny-q")
        print("[ok] tiny NF4 model trains (unexpected)")
    except AssertionError as e:
        print(f"[refused] NNx.train() on a d_model-32 NF4 base (scaler block 16): AssertionError in the state_dict "
              f"snapshot's NF4Tensor.clone: {e}")
    base = sft(new_lm_q(), correct_frac=0.3, salt="sft-q128")
    print(f"base (d_model 128, ffn hidden 256, noisy SFT) p_correct {p_correct(base.net, P_val, A_val):.3f}")

    # NF4 storage: torchao vs the research core on the same weights
    errs, b32, b4 = [], 0, 0
    for name, lin in block_linears(base.net):
        w = lin.weight.detach()
        q = to_nf4(w.contiguous(), 64, 256)
        codes, absmax = nf4_quantize(w)
        core = nf4_dequantize(codes, absmax, w.shape, torch.float32)
        errs.append((float((q.to(torch.float32) - w).norm() / w.norm()), float((core - w).norm() / w.norm()),
                     float((q.to(torch.float32) - core).abs().max() / w.abs().max())))
        b32 += w.numel() * 4; b4 += nf4_bytes(q)
    e = torch.tensor(errs).mean(0)
    print(f"NF4 relative weight error: torchao (double-quant scalers) {e[0]:.4f} | core (fp32 absmax) {e[1]:.4f}; "
          f"max |torchao - core| / max|w| {e[2]:.4f}")
    print(f"frozen block weights: fp32 {b32} bytes -> NF4 {b4} bytes ({b32 / b4:.1f}x smaller)")

    qm = copy.deepcopy(base); set_seed(5)
    n = qlora(qm)
    with torch.no_grad():
        drift = float((qm.net(P_val[:64]) - base.net(P_val[:64])).abs().max())
    print(f"NNx QLoRA: wrapped {n} NF4 Linears, trainable {sum(p.numel() for p in qm.net.parameters() if p.requires_grad)}, "
          f"weight type {type(qm.net.blocks[0].attn.w_qkv.base.weight).__name__}; output drift from fp32 base {drift:.3f}; "
          f"p_correct before fine-tune {p_correct(qm.net, P_val, A_val):.3f}")
    run = finetune(qm, ids, mask, epochs=2, salt="qlora")
    print(f"NNx QLoRA fine-tune (2 epochs): train token CE {run.idps[0].train_edp.loss:.3f} -> {run.idps[-1].train_edp.loss:.3f}; "
          f"p_correct {p_correct(qm.net, P_val, A_val):.3f}")
    fm = copy.deepcopy(base); set_seed(5); freeze(fm.net, "*"); apply_lora_to(fm.net, "blocks.*", r=4, alpha=8.0)
    finetune(fm, ids, mask, epochs=2, salt="lora-fp32")
    print(f"NNx fp32-base LoRA, same recipe: p_correct {p_correct(fm.net, P_val, A_val):.3f}")
    raw = wrap_raw_qlora(copy.deepcopy(base.net), 4, 8.0)
    raw_train(raw, ids, mask, epochs=2)
    print(f"raw c05 NF4LoRALinear loop: p_correct {p_correct(raw, P_val, A_val):.3f}")

    # Does the run reload? (NNx checkpoints the net's state_dict; topology came from runtime edits)
    try:
        ck = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
        re = NNModel.from_checkpoint(ck)
        print(f"[ok] from_checkpoint of the QLoRA run: {type(re.net).__name__}")
    except Exception as ex:
        print(f"[refused] from_checkpoint of the QLoRA run: {type(ex).__name__}: {str(ex).splitlines()[0][:140]}")

    nn_q, nn_f, raw_t = [], [], []
    for rep in range(5):
        tk = []; m = copy.deepcopy(base); qlora(m); finetune(m, ids, mask, epochs=1, salt=f"tq{rep}", ticks=tk)
        nn_q.append((tk[-1] - tk[0]) / (len(tk) - 1))
        tk = []; m = copy.deepcopy(base); freeze(m.net, "*"); apply_lora_to(m.net, "blocks.*", r=4, alpha=8.0)
        finetune(m, ids, mask, epochs=1, salt=f"tf{rep}", ticks=tk); nn_f.append((tk[-1] - tk[0]) / (len(tk) - 1))
        tk = []; raw_train(wrap_raw_qlora(copy.deepcopy(base.net), 4, 8.0), ids, mask, epochs=1, ticks=tk)
        raw_t.append((tk[-1] - tk[0]) / (len(tk) - 1))
    print(f"per-step CPU ms (min of 5, batch 64): NNx QLoRA (torchao NF4) {1e3 * min(nn_q):.2f} | NNx fp32 LoRA {1e3 * min(nn_f):.2f} | "
          f"raw core NF4 LoRA {1e3 * min(raw_t):.2f}")
    print(f"LOC (non-blank, non-comment): research loop {count_loc('ref')} + core 30 | NNx today {count_loc('nnx')}")
    print(f"total CPU s {time.process_time() - t0:.1f}")
