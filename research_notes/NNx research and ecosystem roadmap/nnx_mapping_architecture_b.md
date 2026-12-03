# NNx mapping, architecture and optimizer methods (Cores 9–18): NNx code that replaces each method's research code, measured on NNx develop @ 5235014f

Scope: ten methods from `research_architecture_optimization.md` (Cores 9–18). For each one: (a) the research reference, (b) a complete runnable "NNx today" script, (c) a PROPOSED NNx version with a change list, (d) efficiency, (e) an NNx-fit grade.

Citation conventions:
- `src/nnx/...:line` is a line in the read-only NNx worktree at commit `5235014f` ("refactor: share the JSONL record reader, writer and key checks (#1150)").
- `torch/...:line` is a line in the bundled torch 2.15.0+cu132 wheel (`.../scratchpad/venv/lib/python3.13/site-packages/torch`).
- `code/arch_b/...` is a script, or its `.out` file, saved next to these notes.

Every script runs standalone with `PYTHONPATH=<nnx-develop>/src`. Every number below was copied from a `.out` file produced in this session. Anything labelled **PROPOSED** does not exist in NNx yet.

## 1. What harness do the eleven scripts share, and how should the numbers be read?

### Takeaway
Every script trains the same tiny causal LM task three ways from one shared method core: a raw PyTorch loop, an "NNx today" path, and a parity twin with the same init and data on both sides. Timing is single-thread CPU time (min of 5 repeats). Every script exits 0.

Read the parity numbers (1e-7 level) as "NNx runs exactly the research math". Read the loss levels as toy-scale only. The research-model loops in Cores 9–13 use a different model (`ResearchLM`) and init than the NNx runs, so their absolute losses are not comparable.

### Cited Findings
**Files**
- Scripts and outputs: `code/arch_b/00_optimizer_step_bench.py`, `09_mamba2.py`, `10_dyt.py`, `11_diff_attention.py`, `12_attention_stability.py`, `13_titans_memory.py`, `14_muon.py`, `15_soap.py`, `16_schedule_free.py`, `17_ademamix.py`, `18_wsd_mup.py`. Each has a matching `.out` file, and every `.out` ends in `exit=0` — `code/arch_b/*.out`.

**Shared harness**
- Data: `x_{t+1} = x_t + step mod V`.
- Sizes: V=32, T=16, d_model=32, batch 16, 6 epochs. That gives 36 optimizer updates. LR is 3e-3 unless stated.
- Determinism and timing: `torch.set_num_threads(1)`; timing uses `time.process_time`, min of 5.
- Run hygiene: NNx's run tables are silenced, and `NNX_TQDM_DISABLE=1` is set.
- Each script marks three regions:
  - `#@core`: the method core, verbatim from `scratchpad/research/arch/cores.py`.
  - `#@raw`: the research model plus the raw loop.
  - `#@nnx`: the NNx glue.
- LOC is non-blank, non-comment lines between those markers — `code/arch_b/09_mamba2.py:154-162` (StepClock, steady), and the same in every script.

**Two timings**
- "Amortized" = the whole raw loop vs the whole `NNModel.train()` call, divided by 36 updates. Validation is off. The NNx side includes run reservation, `run.yaml`, records and per-epoch checkpoint writes.
- "Steady-state" = the median interval between consecutive committed updates inside an epoch. NNx side: `Callback.on_optimizer_update` stamps. Raw side: stamps after `opt.step()` — `code/arch_b/09_mamba2.py:154-162, 203-216`.

**Parity method**
- Same factory, same `seed`, same batches and optimizer. The script reports max |loss_nnx − loss_raw| over 36 updates and max |param diff| after training.
- NNx's token-NLL kernel (`CausalLMTask.token_sums`, `src/nnx/lm_tasks.py:470-503`) differs from `F.cross_entropy` by about 1e-7. Muon's bf16 Newton–Schulz and SOAP's `eigh` amplify that difference. Those scripts therefore also report a kernel-matched or fp32 parity — `code/arch_b/15_soap.out`, `code/arch_b/14_muon.out`.

**Environment**
- No GPU on the box (4 CPUs, no `/dev/nvidia*`). All GPU statements below are code-based inferences.
- NNx's dependency floor is `torch>=2.4` — `pyproject.toml:80-88`.

### Inferences
- **Grade rubric** used throughout:
  - **A**: expressible end to end today with NNx's public API, and only the method's own module or optimizer is raw PyTorch.
  - **B**: works today, but needs a workaround (a convention, a callback or a wrapper) that a small NNx change removes.
  - **C**: a needed part (for example cached generation) cannot be done without a significant NNx feature.
  - **D**: cannot be done.
- Most methods get split grades: training vs generation/inference.

### Gaps
- No GPU measurements. Toy scale only (≈25k parameters, 36 updates).
- No DDP or multi-rank runs were attempted for these methods.

## 2. Core 9: Mamba-2 SSD (and what Mamba-3 changes). How does NNx express it end to end?

### Takeaway
**Grade: A for training, C for generation.** A Mamba-2 mixer drops into `TransformerNN`'s `block.attn` seam inside a registered model factory. It trains with `CausalLMTask`, matches the raw loop to 7.15e-07, and rebuilds from the LAST checkpoint without pickled code.

It cannot generate: `GenerativeNNModel` refuses non-built-in nets, and the per-layer cache is a (k, v) pair, not an SSM state.

### Cited Findings
**(a) Research reference**
- Core 9 (36 lines): the Mamba-2 SSD recurrence. It has a scalar per-head decay `exp(dt·A)`, input-dependent B/C, a D skip, a gated RMSNorm, and a short conv over x/B/C. It uses one B/C group and a sequential scan. The official chunked `ssd_minimal.py` was not read — `research_architecture_optimization.md:470-472`.
- Mamba-3 (ICLR 2026 oral, arXiv 2603.15569) changes four things: exponential-trapezoidal discretization, a complex-valued state via data-dependent RoPE, MIMO, and dropping the short conv in favour of B/C norms plus bias. It reports +0.6 points over Gated DeltaNet at 1.5B (+1.8 with MIMO). MIMO with state 64 matches Mamba-2 with state 128 — [ICLR 2026 oral](https://iclr.cc/virtual/2026/oral/10010353); [arXiv 2603.15569](https://arxiv.org/abs/2603.15569). The fla `layers/mamba3.py` docstring is summarised at `research_architecture_optimization.md:472`.
- state-spaces/mamba is Apache-2.0. Its examples are CUDA/bf16 only — [state-spaces/mamba](https://github.com/state-spaces/mamba).

**(b) NNx today** — `code/arch_b/09_mamba2.py`

The script:
- Registers `arch_b.hybrid_mamba2_lm@1`, a factory that builds `TransformerNN` and swaps `blocks[i].attn` per a `pattern`.
- Trains it with `NNModel(params=NNModelParams(net=ModelSpec(...)))`, `task.objective()` and `task.eval_step()`.
- Checks parity against a raw loop over the same factory.
- Rebuilds from LAST.
- Shows the generation refusals.

```python
class MixerAsAttention(nn.Module):  # TransformerBlock.attn seam: attn(x, past_kv=, use_cache=) -> (out, new_kv)
    def __init__(self, mixer): super().__init__(); self.mixer = mixer
    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:  # not in NNx yet: P-STATE-CACHE
            raise NotImplementedError("no recurrent-state cache for Mamba-2 layers in NNx")
        return self.mixer(x), None

def hybrid_lm(cfg):                 # registered factory -> portable (rebuilds from checkpoints)
    net = TransformerNN(NNTransformerParams(input_dim=cfg["vocab"], output_dim=cfg["vocab"], vocab_size=cfg["vocab"],
            n_layers=len(cfg["pattern"]), d_model=cfg["d"], n_heads=cfg["heads"], max_seq_len=cfg["T"],
            hidden_dims=None, dropout_prob=0.0))
    for blk, kind in zip(net.blocks, cfg["pattern"]):   # not in NNx yet: P-TFM-OPTS per-layer mixer pattern
        if kind == "mamba2":
            blk.attn = MixerAsAttention(Mamba2Mixer(cfg["d"], n_heads=2, head_dim=16, d_state=8))
    return net
register_model_factory("arch_b.hybrid_mamba2_lm", 1, hybrid_lm, replace=True)
```

Output (`code/arch_b/09_mamba2.out`):
```
nnx loss first 3.4769 -> last 1.3382 (36 steps); val nll 1.3305 ppl 3.783 tok_acc 0.936
block types: ['MixerAsAttention', 'MultiHeadCausalAttention'] | params: 25526
identical init: True; max |loss_nnx - loss_raw| over 36 steps = 7.15e-07; max |param diff| after training = 3.58e-07
rebuilt: TransformerNN same logits: True
GenerativeNNModel refuses it: GenerativeNNModel builds a built-in Nets.TRANSFORMER, got arch_b.hybrid_mamba2_lm@v1
per step amortized (whole loop / 36 steps): raw 8.39 ms | NNx train() 17.52 ms (2.09x)
per step steady-state (median within-epoch update interval): raw 8.53 ms | NNx 10.03 ms (1.18x)
LOC (non-blank, non-comment): core 32 | research model+loop 30 | NNx glue 39
```
The research `ResearchLM` loop reached 3.6758 → 0.9366. It is a different model and init, so it is not comparable to the NNx run — `code/arch_b/09_mamba2.out`.

**NNx facts behind it**
- `TransformerBlock.forward` calls `self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)` and expects `(out, new_kv)` — `src/nnx/nn/net/transformer_layers.py:352-361`.
- `TransformerNN.forward` loops `x, _ = block(x, use_cache=False)` — `src/nnx/nn/net/transformer_nn.py:96-101`.
- `forward_with_cache` requires each layer's past to be a rank-4 key/value pair — `src/nnx/nn/net/transformer_nn.py:151-180`.
- `GenerativeNNModel` raises `TypeError` for any non-built-in net — `src/nnx/nn/generative_nn_model.py:53-57`.
- A registered `ModelSpec` round-trips through `run.yaml` and checkpoints — `src/nnx/models.py:113-125`, `src/nnx/models.py:689`.
- By contrast, `NNModel(module=)` records a `RuntimeModule` with `reconstructible=False`. Its weights load only into a module the caller supplies again — `src/nnx/models.py:183-200`; `src/nnx/nn/nn_model.py:3666-3670`.

### Inferences
**(c) PROPOSED**

Proposals involved: P-TFM-OPTS `layer_types`, P-SSM-LAYER, P-STATE-CACHE.
```python
# PROPOSED -- not in NNx at 5235014f
net = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=32, n_heads=4, max_seq_len=T,
                          layer_types=("mamba2", "attention"),                      # P-TFM-OPTS
                          ssm=NNSSMParams(n_heads=2, head_dim=16, d_state=8))      # P-SSM-LAYER
model = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
model.train(params, objective=CausalLMTask(V).objective(), eval_step_fn=CausalLMTask(V).eval_step())
model.generate(prompt, max_new_tokens=32)    # P-STATE-CACHE: Mamba-2 layers carry (conv_state, ssm_state)
```
- The NNx glue would shrink from 39 lines to about 10, because the adapter and factory disappear (estimate).
- Method-specific items:
  - `src/nnx/nn/net/ssm_layers.py::Mamba2Mixer` (P-SSM-LAYER, **L**).
  - `NNTransformerParams.layer_types` (P-TFM-OPTS, **M**).
  - Recurrent state in `forward_with_cache` and in `GenerativeNNModel` (P-STATE-CACHE, **L**).
  - GGUF export must refuse `layer_types` containing "mamba2" (llama.cpp mapping not checked).
- **Mamba-3** reuses the same seams but changes the state contract. There is no conv state. Trapezoidal discretization mixes the current and previous step's input, so the decode state must also keep the previous input term. The RoPE-style state needs the position offset. MIMO changes state shapes.
- Design P-STATE-CACHE as an opaque per-layer state, not a fixed `(conv, ssm)` pair.

**(d) Efficiency**
- NNx adds about 1.5 ms/update in steady state (1.18x). The amortized 2.09x is run setup plus 6 checkpoint writes over only 36 updates.
- On GPU, the core's Python loop over T (one kernel chain per time step) dominates. NNx neither helps nor blocks: a factory can import `mamba_ssm` kernels.
- NNx's `compile=` cannot help, because it covers built-in nets with the default step only — `src/nnx/compilation.py:14-21`.

**(e)** A (train) / C (generate).

### Gaps
- The chunked SSD (the GPU-relevant form) was not implemented or timed.
- `mamba_ssm` kernels were not tried (no CUDA).
- Mamba-3's exact state contract was inferred from the papers' summaries, not from code.

## 3. Core 10: DyT / Derf. How does NNx express it, including in NNx's ViT?

### Takeaway
**Grade: A** (B once a config-level `norm=` exists). A factory swaps NNx's own `RMSNorm` modules for DyT/Derf in `TransformerNN` and in `ViTNN`. Parity is 7.15e-07 and checkpoint rebuild works.

The research `replace_norms` helper silently replaces **0** modules on NNx nets, because NNx uses its own `RMSNorm` class. Nets.VIT has no classification head, so a ViT classifier needs a small wrapper.

### Cited Findings
**(a) Research reference**
- Core 10 (30 lines). DyT(x) = γ·tanh(αx)+β replaces LayerNorm (CVPR 2025, MIT) — [jiachenzhu/DyT](https://github.com/jiachenzhu/DyT). Derf = erf(αx+s) with a per-channel affine (CVPR 2026) — [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Stronger_Normalization-Free_Transformers_CVPR_2026_paper.html).
- Reported ImageNet-1K ViT-B accuracy: LN 82.3, DyT 82.5, Derf 82.8 — `research_architecture_optimization.md` (DyT/Derf entry).

**(b) NNx today** — `code/arch_b/10_dyt.py`

The script:
- Uses `swap_nnx_norms(module, kind, alpha)` to target `nnx.nn.net.transformer_layers.RMSNorm`.
- Registers the factories `arch_b.lm_norm@1` and `arch_b.vit_norm@1`.
- Wraps ViT in `ViTClassifier` (a CLS-token head).
- Trains the LM with `CausalLMTask` and the ViT with the default supervised step.

```python
def swap_nnx_norms(module, kind, alpha=0.5):
    for name, child in module.named_children():
        if isinstance(child, NNxRMSNorm) and NORMS[kind] is not None:  # not in NNx yet: P-TFM-OPTS norm="dyt"/"derf"
            setattr(module, name, NORMS[kind](child.weight.shape[0], alpha_init=alpha))
        else:
            swap_nnx_norms(child, kind, alpha)
    return module
```

Output (`code/arch_b/10_dyt.out`):
```
norms replaced by replace_norms(): 0 | NNx RMSNorm modules left: 5
rmsnorm a0=0.5: train loss 3.4782 -> 1.6062 | val nll 1.6300 tok_acc 0.785 | norm modules: ['RMSNorm']
dyt   a0=0.5: train loss 3.4659 -> 2.8025 | val nll 2.7603 tok_acc 0.098 | norm modules: ['DyT']
derf  a0=0.5: train loss 3.4659 -> 2.6319 | val nll 2.5880 tok_acc 0.129 | norm modules: ['Derf']
dyt   a0=2.0: train loss 3.4664 -> 1.9885 | val nll 1.9818 tok_acc 0.283 | norm modules: ['DyT']
derf  a0=2.0: train loss 3.4666 -> 1.9122 | val nll 1.9165 tok_acc 0.299 | norm modules: ['Derf']
ViT rmsnorm  held-out acc 0.992 loss 0.0431 | ViT dyt 0.992 / 0.0538 | ViT derf 0.992 / 0.0536
max |loss_nnx - loss_raw| over 36 steps = 7.15e-07; max |param diff| = 5.29e-07 ; rebuilt from LAST: same logits: True
rmsnorm  amortized/step raw 4.48 ms | NNx 11.55 ms (2.58x); steady-state raw 4.47 ms | NNx 5.52 ms (1.24x)
dyt      amortized/step raw 4.88 ms | NNx 12.19 ms (2.50x); steady-state raw 4.38 ms | NNx 5.77 ms (1.32x)
norm fwd+bwd (64x16x256): nn.RMSNorm 0.416 ms | NNx RMSNorm 0.420 ms | DyT 0.998 ms | Derf 3.794 ms
LOC (non-blank, non-comment): core 26 | research model+loop 26 | NNx glue 46
```
(The ViT line is condensed from three lines of the `.out`.)

**NNx facts**
- NNx's `RMSNorm` is its own `nn.Module` class (not `nn.RMSNorm`) — `src/nnx/nn/net/transformer_layers.py:39-68`.
- `Nets.VIT` builds `ViTNN(...)` with no head — `src/nnx/nn/enum/nets.py:87-101`.
- `ViTNN.forward` returns `(B, n_patches+1, d_model)` tokens — `src/nnx/nn/net/vit_nn.py:122-130`.

### Inferences
**Learning**
- With α0=0.5, the paper's LLM-scale default is unknown here (see Gaps). At this toy scale and 36 updates, DyT/Derf learned clearly slower than RMSNorm (val NLL 2.76/2.59 vs 1.63). α0=2.0 closes much of the gap (1.98/1.92).
- On the 8x8 ViT toy all three reach 0.992 accuracy.
- This is a property of the method at toy scale, not of NNx: parity is 7e-07.

**(c) PROPOSED** (P-TFM-OPTS `norm`, plus the same field on `NNViTParams`, and P-VIT-HEAD)
```python
# PROPOSED
NNTransformerParams(..., norm="dyt", norm_alpha_init=2.0)          # "rmsnorm" (default) | "dyt" | "derf"
NNViTParams(..., norm="derf", num_classes=2, pool="cls")           # P-VIT-HEAD
```
- Add `DyT` and `Derf` classes next to `RMSNorm` in `src/nnx/nn/net/transformer_layers.py`, and thread `norm` through `TransformerBlock`, `TransformerNN.norm_out` and `ViTNN`.
- Validation: `norm_alpha_init` must be finite and > 0.
- GGUF export must refuse `norm != "rmsnorm"`. The `tanh`/`erf` mapping in llama.cpp was not checked.
- Tests: `tests/test_transformer_layers.py`, `tests/test_nn_transformer_params_builder.py`, `tests/test_vit_params.py`.
- Docs: `docs/capabilities.md`, `docs/lm.md`.
- Size **S–M**.
- Also: if NNx keeps a `replace_norms`-style helper anywhere, it must match NNx's `RMSNorm` class.

**(d) Efficiency**
- NNx's steady-state overhead is 1.24–1.32x, about 1.1–1.4 ms per update. NNx's `RMSNorm` costs the same as `nn.RMSNorm` (0.420 vs 0.416 ms).
- Eager DyT is 2.4x and eager Derf 9.1x the cost of RMSNorm (fwd+bwd, CPU). On GPU these elementwise ops want fusion, but NNx's `compile=` excludes custom modules and objective runs — `src/nnx/compilation.py:14-21`. The user would have to `torch.compile` inside the factory (untested).

**(e)** A (LM and ViT training); B for a config-only path.

### Gaps
- The α0 defaults used for LLMs in the DyT/Derf papers were not re-checked in this session.
- `torch.compile` of DyT/Derf inside a factory was not tested.
- Whether any other NNx path (probes, JEPA) expects ViT encoder outputs was not checked before proposing P-VIT-HEAD.

## 4. Core 11: differential attention. How does NNx express it?

### Takeaway
**Grade: A for training, C for cached generation.** `DiffAttention` replaces `blocks[i].attn` through a registered factory, with the layer index passed for λ_init. It learns, matches the raw loop (4.77e-07), and rebuilds from LAST. It has no KV-cache path.

### Cited Findings
**(a) Research reference**
- Core 11 (26 lines). Attention is the difference of two softmax maps with a learnable λ, where λ_init = 0.8 − 0.6·exp(−0.3·layer). ICLR 2025 oral — [arXiv 2410.05258](https://arxiv.org/abs/2410.05258).
- An HF port, `DiffLlama`, exists — `research_architecture_optimization.md` (differential attention entry).

**(b) NNx today** — `code/arch_b/11_diff_attention.py`

The script uses the `AsBlockAttention` adapter (same seam as Core 9) and the factory `arch_b.diff_lm@1`.

Output (`code/arch_b/11_diff_attention.out`):
```
mha  train loss 3.4782 -> 1.6062 | val nll 1.6300 tok_acc 0.785 | params 25696
diff train loss 3.4789 -> 1.6439 | val nll 1.6688 tok_acc 0.729 | params 25760
learned lambda per layer: [0.4061, 0.4187] | lambda_init: [0.2, 0.3555]
max |loss_nnx - loss_raw| over 36 steps = 4.77e-07; max |param diff| = 1.57e-06 ; rebuilt from LAST: same logits: True
forward_with_cache: DiffAttention has no KV-cache path in NNx
mha  amortized/step raw 4.38 ms | NNx 11.86 ms (2.71x); steady-state raw 4.30 ms | NNx 5.57 ms (1.30x)
diff amortized/step raw 4.68 ms | NNx 12.54 ms (2.68x); steady-state raw 4.61 ms | NNx 5.98 ms (1.30x)
LOC (non-blank, non-comment): core 23 | research model+loop 27 | NNx glue 38
```
- Seam and cache facts as in Core 9 — `src/nnx/nn/net/transformer_layers.py:352-361`; `src/nnx/nn/net/transformer_nn.py:151-180`.

### Inferences
- **Learning:** λ moved from its init (0.2 and 0.36) to 0.41–0.42. Final quality is close to MHA at this scale (val 1.67 vs 1.63).

**(c) PROPOSED** — `NNTransformerParams(attention="diff")` (P-TFM-OPTS)
- `DiffAttention` goes in `src/nnx/nn/net/transformer_layers.py`, with RoPE on both query halves and a KV-cache path. Its cache can reuse the (k, v) pair layout, because K and V are just split heads.
- That makes generation and `GenerativeNNModel` cheap to support once P-TFM-OPTS lands, without P-STATE-CACHE.
- Validation: requires an even `head_dim`.
- GGUF must refuse.
- Tests: `tests/test_transformer_layers.py` (cache == full forward), `tests/test_generative_nn_model.py`.
- Size **M**.

**(d) Efficiency**
- 1.30x steady-state, the same ratio as MHA, so NNx adds no method-specific overhead.
- On GPU the core uses two SDPA calls per layer; the HF and official code do the same (not re-measured).

**(e)** A (train) / C (generate) today; becomes A for both once P-TFM-OPTS `attention="diff"` ships.

### Gaps
- Long-context and retrieval claims cannot be checked at T=16.

## 5. Core 12: attention stability bundle (QK-norm, soft-cap, sinks, value residual, z-loss). Can z-loss go through objective=?

### Takeaway
**Grade: A for training (B for config-level).** It needs a `TransformerNN` subclass whose `forward` threads `v_first` and applies the final soft-cap, because the stock forward loop has no slot for either. Z-loss works today as a second `LossTerm` through `objective=`. Parity (CE + z-loss) is 5.78e-07.

Soft-capping forces materialized attention scores: 3.9x slower than SDPA on CPU.

### Cited Findings
**(a) Research reference**
- Core 12 (33 lines) plus PaLM z-loss. Sources:
  - QK-norm: Qwen3-Next `q_norm`/`k_norm`.
  - Soft-cap `cap·tanh(s/cap)`: Gemma 2.
  - Learned sink logit: gpt-oss.
  - Value residual: ResFormer, ACL 2025.
  — `research_architecture_optimization.md` (stability entries); [ResFormer, ACL 2025](https://aclanthology.org/2025.acl-long.1375).

**(b) NNx today** — `code/arch_b/12_attention_stability.py`

```python
class StableLM(TransformerNN):
    def forward(self, tokens):    # not in NNx yet: P-TFM-OPTS qk_norm / attn_softcap / attn_sinks / value_residual / final_softcap
        x, v_first = self.tok_embed(tokens), None
        for blk in self.blocks:
            a, v_first = blk.attn(blk.norm1(x), v_first)
            x = x + a
            x = x + blk.ffn(blk.norm2(x))
        return softcap_logits(self.lm_head(self.norm_out(x)), self.params_cap)

class CausalLMWithZLoss(Objective):
    def __init__(self, task, z_weight): super().__init__(); self.task, self.z_weight = task, z_weight
    def __call__(self, ctx):
        ctx.model.net.train()
        inputs, targets, mask = self.task.split(ctx.batch)
        valid = self.task.valid(targets, mask)
        logits = self.task.logits(ctx.model, inputs, targets)
        ce, nll, correct, n = self.task.token_sums(logits, targets, valid)
        z = torch.logsumexp(logits[valid].float(), -1).pow(2).sum()
        return ObjectiveResult([LossTerm("token_ce", ce, n), LossTerm("z_loss", z, n, weight=self.z_weight)])
```

Output (`code/arch_b/12_attention_stability.out`):
```
nnx loss first 3.4767 -> last 1.5718 (36 steps); val nll 1.6286 tok_acc 0.857
learned: sinks L1 [0.039, 0.086, 0.082, 0.056] | value-residual lambda L1 0.4356
max |loss_nnx - loss_raw| over 36 steps = 5.78e-07; max |param diff| = 2.38e-07
rebuilt from LAST: StableLM same logits: True
per step amortized: raw 5.20 ms | NNx 12.17 ms (2.34x); steady-state: raw 5.26 ms | NNx 6.43 ms (1.22x)
attention fwd+bwd B4 H4 T256 d32: SDPA float mask (NNx today)  5.13 ms
attention fwd+bwd B4 H4 T256 d32: SDPA is_causal=True          4.78 ms
attention fwd+bwd B4 H4 T256 d32: manual softcap+mask (core)   19.92 ms
LOC (non-blank, non-comment): core 29 | research model+loop 28 | NNx glue 52
```

**NNx facts**
- `LossTerm(name, numerator, denominator, weight=)` — `src/nnx/objectives.py:82-110`; `ObjectiveResult` — `src/nnx/objectives.py:179`; `Objective` — `src/nnx/objectives.py:202`.
- `CausalLMTask` exposes `split`/`valid`/`logits`/`token_sums` — `src/nnx/lm_tasks.py:160`, `src/nnx/lm_tasks.py:470-503`.
- NNx attention passes an additive float mask to SDPA — `src/nnx/nn/net/transformer_layers.py:159-169`, `src/nnx/nn/net/transformer_layers.py:198-208`.

### Inferences
- **Z-loss:** yes, `objective=` carries it cleanly. The engine weights and normalizes each term, so the loss decomposes per term in the records.

**(c) PROPOSED** (P-TFM-OPTS flags plus P-Z-LOSS)
```python
# PROPOSED
net = NNTransformerParams(..., qk_norm=True, attn_softcap=50.0, final_softcap=30.0, attn_sinks=True, value_residual=True)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs", z_loss=1e-4)             # P-Z-LOSS
model.train(params, objective=task.objective(), eval_step_fn=task.eval_step())
```
- `src/nnx/nn/net/transformer_layers.py::MultiHeadCausalAttention`:
  - `q_norm`/`k_norm` (per-head `RMSNorm`).
  - `softcap`: the manual path, or FlexAttention `score_mod` when available.
  - `sink` logits (H,).
  - `v_first` mixing (`lambda` parameter).
- `src/nnx/nn/net/transformer_nn.py::TransformerNN.forward` threads `v_first` and applies `final_softcap`. `forward_with_cache` must do the same: sinks do not change the cache, and `v_first` must be cached for layer 0 only.
- Validation: softcaps finite and > 0.
- GGUF must refuse sinks and value residual. Soft-caps exist in the Gemma 2 arch, but the NNx GGUF writer mapping was not checked (`src/nnx/interop/gguf/`).
- Tests: `tests/test_transformer_layers.py`, `tests/test_transformer_nn.py`, `tests/test_generative_nn_model.py` (cache parity per flag), `tests/test_causal_lm_task.py` (z_loss term value and weight).
- Docs: `docs/lm.md`.
- Size: **M** (flags) + **S** (z-loss).

**(d) Efficiency**
- 1.22x steady-state.
- GPU: the SDPA float mask (`transformer_layers.py:198-208`) most likely keeps CUDA SDPA off the FlashAttention backend. This is an inference from PyTorch backend constraints, not measured here.
  - On CPU, `is_causal=True` is 7% faster (4.78 vs 5.13 ms).
  - Soft-cap needs either materialized scores (3.9x slower on CPU) or FlexAttention.
- Each extra `LossTerm` adds one device-to-host read per microbatch (`float(self.numerator.detach())` — `src/nnx/objectives.py:140-143`), so z-loss adds one GPU sync per microbatch.

**(e)** A (train) / C (generate, the custom forward has no cache path).

### Gaps
- No FlexAttention test.
- GPU SDPA backend selection under a float mask was not measured.

## 6. Core 13: Titans neural memory. How does NNx express test-time learning?

### Takeaway
**Grade: A for training; B for NNx inference; C/D for memory that persists across calls.** The memory module is block 0's mixer in a factory-built `TransformerNN`. Its projections and gates train, and parity is 4.77e-07.

An inner loop that uses autograd breaks under `NNModel.predict`/`evaluate`, which run under `torch.no_grad`. Wrapping the inner loop in `torch.enable_grad()` fixes it. Memory resets every forward, and nothing in NNx can keep it across calls.

### Cited Findings
**(a) Research reference**
- Core 13 (28 lines): a closed-form-gradient MLP memory with momentum ("surprise") and forgetting. NeurIPS 2025 — [arXiv 2501.00663](https://arxiv.org/abs/2501.00663).
- An independent reimplementation reports that missing public code hinders reproduction — [arXiv 2510.09551](https://www.arxiv.org/abs/2510.09551).

**(b) NNx today** — `code/arch_b/13_titans_memory.py`

The script registers `arch_b.titans_lm@1` with the `MixerAsAttention` adapter, and adds a `NeuralMemoryAutograd` variant to show the pitfall.

Output (`code/arch_b/13_titans_memory.out`):
```
nnx loss first 3.4613 -> last 1.5505 (36 steps); val nll 1.5485 tok_acc 0.924
outer loop trained the memory's projections/gates (|delta W_gates| = 0.2146) | gate bias eta/theta/alpha: [0.059, -0.127, 0.028]
max |loss_nnx - loss_raw| over 36 steps = 4.77e-07; max |param diff| = 7.58e-06 ; rebuilt from LAST: same logits: True
closed-form memory: predict() works; two calls identical (memory resets every forward): True
autograd-inner-loop memory trains under NNx (loss 3.4613 -> 2.8969)
autograd-inner-loop memory under predict(): RuntimeError element 0 of tensors does not require grad and does not have a grad_fn
  fix: wrap the inner loop in torch.enable_grad() -> predict() works: (4, 16, 32)
per step amortized: raw 12.83 ms | NNx 21.28 ms (1.66x); steady-state: raw 12.82 ms | NNx 13.76 ms (1.07x)
LOC (non-blank, non-comment): core 25 | research model+loop 29 | NNx glue 34
```
- `predict` and `evaluate` run the forward under `torch.no_grad()` — `src/nnx/nn/nn_model.py:6401`, `src/nnx/nn/nn_model.py:6437`.

### Inferences
**(c) PROPOSED**
- (i) Document the `torch.enable_grad()` rule for test-time-learning modules (`docs/concepts.md`), and add a test in `tests/test_nn_model*` that a module using `torch.autograd.grad` inside `forward` works under `predict()` when it opts in (**S**).
- (ii) Persistent memory needs P-STATE-CACHE: an opaque per-layer state `(M, S)` returned by the mixer, carried across `generate()` steps and, opt-in, across `predict()` calls via a `state=` argument (**L**).
- A shipped `nnx.nn.net.memory_layers.NeuralMemory` is low priority, because there is no reference code and the method is ambiguous.

**(d) Efficiency**
- 1.07x steady-state, the lowest NNx overhead of the set. The heavier per-step compute hides NNx's roughly 0.9 ms per update.
- GPU: the inner loop is sequential over chunks. A chunked or parallel form is the method's own problem.

**(e)** A (train) / B (inference) / C–D (memory that persists across calls).

### Gaps
- Chunked or parallel Titans updates were not implemented.
- There is no official Titans code to diff against.

## 7. Core 14: Muon (+ RMS matching, + MuonClip QK-clip), compared with torch.optim.Muon. Does the factory see parameter names?

### Takeaway
**Grade: A via Trainer, B via NNModel.train.** Optimizer factories receive groups of tensors with no names. A single-optimizer Muon factory therefore has to route by tensor rank, which wrongly sends the tied `tok_embed` to Muon, or by `NNParamGroupSpec` order, a fragile convention.

The multi-optimizer Trainer with glob-scoped `{"muon": torch.optim.Muon factory, "adamw": built-in AdamW}` routes correctly. It matches a raw torch loop to 4.77e-07 when Newton–Schulz runs in fp32.

QK-clip works as a callback on `on_optimizer_update` plus a forward hook, because SDPA never materializes the logits.

### Cited Findings
**(a) Research reference**
- Core 14 (52 lines): `MuonWithAuxAdamW` with quintic Newton–Schulz, Moonshot RMS matching and `qk_clip`.
- Muon is "an optimizer for hidden layers"; embeddings, classifier heads and gains/biases go to AdamW — [KellerJordan/Muon](https://github.com/KellerJordan/Muon).
- Moonshot "Muon is Scalable" — [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight).
- QK-Clip in Kimi K2 — [arXiv 2507.20534](https://arxiv.org/abs/2507.20534).

**torch.optim.Muon in torch 2.15**
- Rejects non-2-D params: "Muon only supports 2D parameters…" — `torch/optim/_muon.py:136`.
- Orthogonalizes in bf16 (`grad.to(dtype=torch.bfloat16)`) — `torch/optim/_muon.py:56`.
- `adjust_lr_fn` options: `original` = √max(1, A/B); `match_rms_adamw` = 0.2·√max(A,B); `spectral_unclamped` — `torch/optim/_muon.py:74-87`.
- No foreach: `RuntimeError("Foreach is not supported for Muon yet")` — `torch/optim/_muon.py:372-373`.

**torch param_names support**
- Groups accept `(name, tensor)` tuples and store `param_names` — `torch/optim/optimizer.py:1169-1185`.
- Mixed named and unnamed groups are refused — `torch/optim/optimizer.py:1215-1226`.
- `load_state_dict` carries names — `torch/optim/optimizer.py:1053-1054`.

**NNx: factories see no names**
- `_resolved_groups` builds `{**group, "params": list, "lr", "weight_decay"}` dicts with no names — `src/nnx/optimizers.py:316-335`.
- `build_optimizer` calls `factory(groups, config)` once — `src/nnx/optimizers.py:372-418`.
- Names are computed only inside the post-check for error messages — `src/nnx/optimizers.py:338-343`.
- Spec buckets come out in spec order, empty buckets are dropped, and the unmatched default bucket comes last (only when not strict) — `src/nnx/finetune/param_groups.py:195-241`.
- Trainer uses `strict_param_groups=True`, so each optimizer owns only what its specs select — `src/nnx/optimizers.py:379-384`.

**(b) NNx today** — `code/arch_b/14_muon.py`
```python
def muon_by_ndim(groups, cfg):          # (A) NNModel.train: tensors only -> tok_embed (2-D) is sent to Muon
    out = []
    for g in groups:
        out.append(dict(params=[p for p in g["params"] if p.ndim == 2], lr=g["lr"], weight_decay=g["weight_decay"], use_muon=True))
        out.append(dict(params=[p for p in g["params"] if p.ndim != 2], lr=cfg["adam_lr"], weight_decay=0.0))
    return MuonWithAuxAdamW([g for g in out if g["params"]])

def muon_by_spec_order(groups, cfg):    # (B) NNModel.train: AdamW specs first, default bucket (Muon) last
    *adam, muon = groups
    if len(adam) != cfg["n_adam_specs"] or any(p.ndim != 2 for p in muon["params"]):
        raise ValueError("routing convention broken: a spec matched nothing or a non-2-D param reached Muon")
    return MuonWithAuxAdamW([dict(muon, use_muon=True)] + [dict(g, weight_decay=0.0) for g in adam])

def torch_muon(groups, cfg):            # (C) Trainer: torch.optim.Muon as a registered factory
    return torch.optim.Muon(groups, adjust_lr_fn=cfg.get("adjust_lr_fn"))

optims = {"muon": NNOptimFactoryParams(factory=OptimizerFactorySpec("torch.muon", 1, {"adjust_lr_fn": None}), max_lr=0.02,
                                       weight_decay=0.0, param_groups=[NNParamGroupSpec(name_pattern="blocks.*.attn.w_*"),
                                                                       NNParamGroupSpec(name_pattern="blocks.*.ffn.*")]),
          "adamw": NNOptimParams.builder().adamw(max_lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
                   .param_groups([NNParamGroupSpec(name_pattern="tok_embed.*"), NNParamGroupSpec(name_pattern="*norm*")]).build()}
Trainer(model).train(params=NNTrainerParams(..., optims=optims, schedulers={"muon": CONST_LR, "adamw": CONST_LR}),
                     objective=task.objective(), callbacks=[QKClip(tau)])
```
`QKClip(Callback)` does two things:
- In `on_train_begin` it registers a forward hook on each `blk.attn` that recomputes RoPE'd q·kᵀ/√d under `no_grad` and stores the per-head max.
- In `on_optimizer_update(ctx, event)`, for `event.optimizer in ("muon", "default")`, it rescales the q and k row blocks of the fused `w_qkv` — `code/arch_b/14_muon.py` (QKClip).

Output (`code/arch_b/14_muon.out`):
```
core hybrid  loss 3.4782 -> 1.4446 | torch pair loss 3.4782 -> 1.4441 | max |delta loss| core vs torch over 36 steps 9.07e-04
one step, 96x32: core vs torch.optim.Muon max |dW| 6.09e-04 (step size 3.04e-02 x lr)
torch.optim.Muon over every parameter: Muon only supports 2D parameters whereas we found a parameter with size: torch.Size([32])
(b-A) routed to Muon: [... 'blocks.1.ffn.w3.weight', 'tok_embed.weight'] -> tok_embed.weight (tied LM head) is orthogonalised by Muon | loss 3.4782 -> 0.7895
(b-B) routing: adamw = ['blocks.0.norm1.weight', ..., 'norm_out.weight', 'tok_embed.weight'] | loss 3.4782 -> 1.4448
      parity vs raw core hybrid (same init, same routing): max |delta loss| 4.27e-04
      a spec that matches nothing breaks the convention -> routing convention broken: a spec matched nothing or a non-2-D param reached Muon
(b-C) Trainer loss 3.4782 -> 1.4441 | val nll 1.4514 tok_acc 0.902
      parity vs raw torch.optim.Muon + AdamW loop (bf16 Newton-Schulz): max |delta loss| 2.26e-04, max |param diff| 2.77e-03
      parity with fp32 Newton-Schulz: max |delta loss| 4.77e-07, max |param diff| 5.81e-07
      RMS-matched Muon (adjust_lr_fn='match_rms_adamw', AdamW lr 0.003 for both): loss 3.4782 -> 2.0838
      baseline AdamW only (NNModel.train): loss 3.4782 -> 1.6062
MuonClip (tau=1.0 to force clipping): head-updates clipped: 166 | max logit per head after training: [1.079, ..., 0.914, 0.916] | loss 3.4782 -> 1.5013
NNModel.train (B)  amortized/step raw 9.01 ms | NNx 15.44 ms (1.71x); steady-state raw 8.75 ms | NNx 9.73 ms (1.11x)
Trainer (C)        amortized/step raw 8.32 ms | NNx 15.03 ms (1.81x); steady-state raw 8.12 ms | NNx 9.60 ms (1.18x)
LOC (non-blank, non-comment): core 47 | research routing+loop 23 | NNx glue 80
```
(Lines condensed; the full lists are in the `.out`.)

**Trainer facts**
- `Trainer.train` has no `eval_step_fn` — `src/nnx/trainer/trainer.py:317-327`. It validates with `_default_validation` — `src/nnx/trainer/trainer.py:871-873`. So the script computes val NLL through a hand-built `EvalStepContext`.
- `link_tasks` documents the same limitation — `src/nnx/link_tasks.py:1390-1392`.

**Learning**
- Muon (core or torch) beats AdamW-only at this scale: 1.444 vs 1.606.
- Misrouting `tok_embed` (b-A) produced a *lower* train loss (0.79). That is not evidence for misrouting: it changes the effective LR on the tied head, and it is exactly what the Muon authors advise against.
- RMS matching with a shared LR of 3e-3 trained slower (2.08). It needs its own LR sweep.

### Inferences
**(c) PROPOSED** (P-NAMED-PARAMS + P-MUON + P-ATTN-STATS + P-TRAINER-EVAL)
```python
# PROPOSED: one optimizer, NNModel.train, routing by name; QK-clip without a hand-written hook
optim = NNOptimFactoryParams(factory=OptimizerFactorySpec("nnx.muon", 1, {"adjust_lr_fn": "match_rms_adamw",
                             "adam_lr": 3e-3, "adam_betas": [0.9, 0.95]}), max_lr=0.02, weight_decay=0.01,
                             param_groups=[NNParamGroupSpec("tok_embed.*", options={"muon": False}),
                                           NNParamGroupSpec("*norm*", options={"muon": False})])
net = NNTransformerParams(..., record_max_logit=True)                              # P-ATTN-STATS
model.train(params, objective=task.objective(), eval_step_fn=task.eval_step(), callbacks=[QKClip(tau=100.0)])

def my_factory(groups, cfg):      # P-NAMED-PARAMS: every group now carries names and its spec
    for g in groups: print(g["param_names"], g["nnx_spec"], g.get("muon"))
```
- Glue would drop from 80 lines to about 15 (estimate).
- Change items:
  - P-NAMED-PARAMS (**S–M**).
  - `nnx.muon` registered built-in (**M**). One `torch.optim.Optimizer` subclass that does Muon for groups with `muon` true (default: 2-D params not matched by the default exclude globs) and AdamW for the rest. Options: fp32 or bf16 NS and `adjust_lr_fn`. It refuses a non-2-D param in a Muon group, naming it.
  - `nnx.nn.callbacks.QKClip(tau, optimizer=None)` (**S**), which needs P-ATTN-STATS (**M**).
  - P-TRAINER-EVAL (**S**).
- Wrapping `torch.optim.Muon` directly is less attractive:
  - It is absent on older torch (NNx's floor is `torch>=2.4`, `pyproject.toml:88`).
  - It has no AdamW side.
  - It only orthogonalizes in bf16 (`torch/optim/_muon.py:56`), which drifts by 2.26e-04 in loss over 36 steps vs an fp32 core here.

**(d) Efficiency**
- Optimizer step at 263,168 params: torch Muon + AdamW 4.96 ms (7.6x AdamW); core Muon 8.16 ms (12.5x AdamW) — `code/arch_b/00_optimizer_step_bench.out`. Muon's cost is the NS matmuls; NNx adds nothing to the step.
- Training overhead is 1.11x (NNModel.train) and 1.18x (Trainer) in steady state.
- On GPU, NS matmuls are efficient. torch's Muon has no foreach (`_muon.py:372-373`), so it launches per parameter.
- The QK-clip hook costs one extra QKᵀ per layer per forward, the price of SDPA never exposing the scores.

**(e)** A (Trainer) / B (NNModel.train routing; QK-clip hook).

### Gaps
- The torch release that introduced `torch.optim.Muon` was not verified in this session. Only its presence in 2.15 and its absence from NNx's floor declaration are known.
- torch's named-groups feature (`param_names`) also has an unverified first release; the P-NAMED-PARAMS design avoids depending on it (see section 14).
- No Muon LR sweep. No Moonshot weight-decay schedule.

## 8. Core 15: SOAP. Does a factory optimizer with list-valued state train, resume and run under Trainer?

### Takeaway
**Grade: A.** The SOAP factory needs a two-line key rename (`weight_decay` → `wd`). It trains under `NNModel.train` and Trainer, and resume is bit-exact (0.00e+00).

Naive parity is only 4.6e-3, because `eigh` amplifies the 1e-7 loss-kernel difference. With NNx's own token-NLL kernel in the raw loop, parity is exactly 0.

### Cited Findings
**(a) Research reference**
- Core 15 (43 lines): Adam in Shampoo's eigenbasis, refreshed every `freq` steps. MIT, "preliminary" implementation — [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP); [arXiv 2409.11321](https://arxiv.org/abs/2409.11321).

**(b) NNx today** — `code/arch_b/15_soap.py`

The factory renames `weight_decay` to `wd`, because NNx groups carry `weight_decay` — `src/nnx/optimizers.py:327-335`.
```python
def soap_factory(groups, cfg):
    return SOAP([dict({k: v for k, v in g.items() if k != "weight_decay"}, wd=g["weight_decay"]) for g in groups], ...)
register_optimizer_factory("arch_b.soap", 1, soap_factory, replace=True)
```

Output (`code/arch_b/15_soap.out`):
```
raw SOAP loss 3.4782 -> 2.0598 | raw AdamW(lr 0.003) loss 3.4782 -> 1.6062 (36 steps)
nnx loss 3.4782 -> 2.0577 | val nll 2.1087 tok_acc 0.709 | run.yaml optim: arch_b.soap@v1
parity vs raw loop (same init/data/optimizer): max |delta loss| 4.59e-03, max |param diff| 3.97e-02
parity vs raw loop using NNx's token-NLL kernel (lm_tasks.py token_sums) instead of F.cross_entropy: max |delta loss| 0.00e+00, max |param diff| 0.00e+00
SOAP state: 11 preconditioned matrices, basis refreshed every 10 steps (t=35); QL orthogonal: True
trainer loss 3.4782 -> 1.7356
4 epochs straight vs 2 epochs + stateful resume for 2 more: max |param diff| 0.00e+00
per step amortized: raw 5.47 ms | NNx 13.44 ms (2.46x); steady-state: raw 4.96 ms | NNx 6.27 ms (1.26x)
LOC (non-blank, non-comment): core 40 | research loop 14 | NNx glue 35
```

### Inferences
- **Learning:** at this LR (3e-3) and 36 steps SOAP trails AdamW (2.06 vs 1.61). Under Trainer, SOAP on blocks plus AdamW on embeddings reaches 1.74. Not tuned.

**(c) PROPOSED**
- Nothing is required.
- Optional: document in `docs/api.md` that factories receive `weight_decay` (the torch key), so third-party optimizers using other keys need a rename.
- Optional, low value: ship `nnx.soap` as a registered factory once its upstream API settles (**S**).

**(d) Efficiency**
- Optimizer step 10.63 ms at 263k params: 16.3x AdamW, with 5.98 floats/param of state. That is SOAP's cost, not NNx's.
- Steady-state overhead 1.26x.
- GPU: `eigh`/QR per matrix every 10 steps is latency-bound and Python-looped per parameter.

**(e)** A.

### Gaps
- No LR or `precondition_frequency` sweep.
- The SOAP core here is the session's re-implementation, not the upstream file.

## 9. Core 16: Schedule-Free AdamW. Is optimizer.train()/eval() ever called by NNx?

### Takeaway
**Grade: B.** NNx never calls `optimizer.train()` or `optimizer.eval()`. Without help, NNx validates, checkpoints and predicts at the training iterate y instead of the averaged x.

A small callback (train() at epoch begin, eval() at epoch end and train end), plus an `eval_step_fn` wrapper (validation runs before `on_epoch_end`), fixes it. Then LAST holds x, final weights match the raw loop (3.58e-07), and resume is exact.

### Cited Findings
**(a) Research reference**
- Core 16 (43 lines). The upstream README says to call `optimizer.train()`/`optimizer.eval()` alongside `model.train()`/`model.eval()` and before checkpointing; no LR scheduler is needed — [facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free).

**NNx facts**
- No `optimizer.train()`/`.eval()` call exists anywhere in `src/nnx`. A grep for `.train()`/`.eval()` outside `net`/`model`/`module` receivers finds only docstrings and unrelated modules.
- NNx switches only the network's mode, e.g. `src/nnx/nn/nn_model.py:2481, 3226, 5886, 6364`.
- Epoch order: batches → validation → `on_epoch_end` → checkpoint commit — `src/nnx/nn/nn_model.py:5868-5963` (`_dispatch_epoch_end` at 5933, `_commit_epoch` call at 5963).
- `NNTrainParams` always has a scheduler, defaulting to ReduceLROnPlateau — `src/nnx/nn/params/nn_train_params.py:239`.

**(b) NNx today** — `code/arch_b/16_schedule_free.py`
```python
class OptimizerModes(Callback):     # not in NNx yet: P-OPT-MODE
    distributed = "all"
    def __init__(self, switch=True): self.switch, self.opts = switch, []
    def _each(self, method):
        for o in self.opts:
            if self.switch and hasattr(o, method): getattr(o, method)()
    def on_train_begin(self, ctx): self.opts = list(ctx.optimizers.values()) if ctx.optimizers else [ctx.optimizer]
    def on_epoch_begin(self, ctx): self._each("train")
    def on_epoch_end(self, ctx):   self._each("eval")
    def on_train_end(self, ctx):   self._each("eval")
MODES = OptimizerModes()
def EVAL_WRAP(eval_step):           # validation runs before on_epoch_end, so swap around it too
    def step(ctx):
        MODES._each("eval")
        try: return eval_step(ctx)
        finally: MODES._each("train")
    return step
CONST_LR = NNSchedulerParams(kind=Schedulers.STEP, step_size=1, factor=1.0, min_lr=0.0, patience=0, cooldown=0, threshold=0.0)
```

Output (`code/arch_b/16_schedule_free.out`):
```
raw Schedule-Free AdamW loss 3.4782 -> 1.5198 | raw AdamW(lr 0.003) loss 3.4782 -> 1.6062 (36 steps)
nnx loss 3.4782 -> 1.5198 | val nll 1.6614 tok_acc 0.812 | run.yaml optim: arch_b.sf_adamw@v1
parity vs raw loop (same init/data/optimizer): max |delta loss| 4.77e-07, max |param diff| 3.58e-07
parity vs raw loop using NNx's token-NLL kernel ...: max |delta loss| 0.00e+00, max |param diff| 0.00e+00
final weights: NNx (callback) vs raw loop after opt.eval() -> max |diff| 3.58e-07
LAST checkpoint holds the averaged iterate x: True
without the mode callback NNx validates/saves/predicts at y: val nll recorded 1.5341; same run evaluated at x 1.6614
trainer loss 3.4782 -> 1.5330
4 epochs straight vs 2 epochs + stateful resume for 2 more: max |param diff| 0.00e+00
per step amortized: raw 4.49 ms | NNx 11.81 ms (2.63x); steady-state: raw 4.42 ms | NNx 5.59 ms (1.26x)
LOC (non-blank, non-comment): core 39 | research loop 17 | NNx glue 55
```

### Inferences
- **Without the callback, NNx reports and saves a different weight vector from the one Schedule-Free means to deploy.** In this short run y happened to validate better (1.5341 vs 1.6614 at x). The defect is the inconsistency, not a fixed sign.
- The constant `STEP` scheduler is a workaround for "no scheduler".

**(c) PROPOSED** (P-OPT-MODE, plus P-SCHED's `Schedulers.CONSTANT`)
```python
# PROPOSED: no callback, no wrapper
OPTIM = NNOptimFactoryParams(factory=OptimizerFactorySpec("arch_b.sf_adamw", 1, {"warmup_steps": 6}), max_lr=3e-3)
model.train(NNTrainParams(..., optim=OPTIM, scheduler=NNSchedulerParams(kind=Schedulers.CONSTANT)),
            objective=task.objective(), eval_step_fn=task.eval_step())
```
- New `src/nnx/optimizers.py::set_optimizer_mode(optimizers, mode: Literal["train","eval"]) -> None`. It calls `opt.train()`/`opt.eval()` only when `type(opt)` defines both.
- Call sites in `src/nnx/nn/nn_model.py` and `src/nnx/trainer/trainer.py`:
  - "train" before each epoch's first batch.
  - "eval" before validation (`eval_step_fn` or `_default_validation`) and "train" after it.
  - "eval" before each checkpoint commit (`_commit_epoch`, `src/nnx/nn/nn_model.py:6673`).
  - "eval" before `on_train_end`.
- Resume calls "train" after `load_state_dict`.
- Refusal: none. Document that a callback calling `model.evaluate` mid-epoch sees y.
- Tests: `tests/test_optimizer_factories.py` (a stub optimizer records the mode-call order on both paths) and `tests/test_exact_resume.py` (Schedule-Free resume exact).
- Docs: `docs/concepts.md` (epoch order), `docs/api.md`.
- Size **S**.

**(d) Efficiency**
- Optimizer step 0.82 ms (1.25x AdamW), 4 floats/param.
- Steady-state overhead 1.26x.

**(e)** B today; A after P-OPT-MODE.

### Gaps
- BatchNorm statistics re-estimation (recommended upstream) is irrelevant to this LM and was not exercised.

## 10. Core 17: AdEMAMix. Does a factory optimizer with an internal α/β3 warm-up need anything from NNx?

### Takeaway
**Grade: A.** It is a plain factory (with the same `weight_decay` → `wd` rename as SOAP). It trains on both paths, matches the raw loop (4.77e-07, or exactly 0 with matched kernels) and resumes bit-exactly. The α/β3 warm-ups live inside the optimizer, so no NNx scheduler is involved.

### Cited Findings
**(a) Research reference**
- Core 17 (35 lines): Adam plus a slow EMA (β3 ≈ 0.9999) weighted by α, with α/β3 warm-ups — [apple/ml-ademamix](https://github.com/apple/ml-ademamix); [arXiv 2409.03137](https://arxiv.org/abs/2409.03137).
- The core was checked against a WebFetch summary of the apple repo's source (not a line-by-line diff): half-life-based β3 schedule, slow EMA without bias correction, decoupled weight decay — [apple/ml-ademamix](https://github.com/apple/ml-ademamix).

**(b) NNx today** — `code/arch_b/17_ademamix.py`

Output (`code/arch_b/17_ademamix.out`):
```
raw AdEMAMix loss 3.4782 -> 1.5637 | raw AdamW(lr 0.003) loss 3.4782 -> 1.6062 (36 steps)
nnx loss 3.4782 -> 1.5637 | val nll 1.5876 tok_acc 0.787 | run.yaml optim: arch_b.ademamix@v1
parity vs raw loop (same init/data/optimizer): max |delta loss| 4.77e-07, max |param diff| 6.71e-07
parity vs raw loop using NNx's token-NLL kernel ...: max |delta loss| 0.00e+00, max |param diff| 0.00e+00
alpha/beta3 warm-up inside the optimizer: t=18 -> alpha 4.00, beta3 0.99980; t=36 -> alpha 8.00, beta3 0.99990
trainer loss 3.4782 -> 1.6042
4 epochs straight vs 2 epochs + stateful resume for 2 more: max |param diff| 0.00e+00
per step amortized: raw 4.45 ms | NNx 10.68 ms (2.40x); steady-state: raw 4.44 ms | NNx 5.46 ms (1.23x)
LOC (non-blank, non-comment): core 31 | research loop 14 | NNx glue 35
```

### Inferences
**(c) PROPOSED**
- Nothing is required.
- The warm-up horizon `T_alpha_beta3` is in updates, so a user must compute it from the epoch count. A helper exposing NNx's planned update count to factories would remove this. That could be an optional `cfg["_nnx_n_updates"]` injected by `build_optimizer`, but it would break the factory's pure config, so a factory-visible read-only run context is better.
- Mark this as an optional extension of P-NAMED-PARAMS (**S**).

**(d) Efficiency**
- Step 1.06 ms (1.62x AdamW), 3 floats/param.
- Steady-state overhead 1.23x.

**(e)** A.

### Gaps
- Long-horizon behaviour (the method's selling point) cannot be shown in 36 steps.

## 11. Core 18: WSD + muP per-group LRs. Can custom schedules be plugged in?

### Takeaway
**Grade: B.** NNx's schedulers are a closed 5-kind enum with no registry and no WSD. Two workarounds reproduce a WSD LambdaLR exactly (4.77e-07):
- Bake the schedule into the optimizer factory as a `step_pre_hook`. This works on every path, and resume is exact because the step counter lives in the optimizer `state_dict`.
- Use an `update_listener` callback. This only works under `NNModel.train`; Trainer refuses it.

WSD's key feature, branching a new cooldown from a stable-phase checkpoint, is refused: a changed factory config counts as a different optimizer.

muP hidden-matrix LR multipliers are native via `NNParamGroupSpec(lr_multiplier=)`. The muP output multiplier needs a runtime forward hook, which does not survive checkpoint rebuild.

### Cited Findings
**(a) Research reference**
- Core 18 (25 lines): a WSD `LambdaLR` plus muP-style per-group LRs.
- River-valley view of WSD — [arXiv 2410.05192](https://arxiv.org/abs/2410.05192).
- CompleteP — [arXiv 2505.01618](https://arxiv.org/abs/2505.01618).

**NNx facts**
- The schedulers are five enum kinds: REDUCE_LR_ON_PLATEAU, STEP, COSINE_ANNEALING, ONE_CYCLE, LINEAR_WARMUP_DECAY — `src/nnx/nn/enum/schedulers.py:21-26`. They are dispatched by a `match` with no registry — `src/nnx/nn/enum/schedulers.py:60-124`.
- LINEAR_WARMUP_DECAY is warmup then linear decay to 0, with no stable phase — `src/nnx/nn/enum/schedulers.py:110-124`.
- A per-update clock exists (`clock="optimizer_update"`) — `src/nnx/nn/params/nn_scheduler_params.py:37-55`.
- Update listeners fire after every committed update on `NNModel.train` paths (FEAT-033) — `src/nnx/nn/nn_model.py:6920-6927`. Trainer refuses them — `src/nnx/trainer/trainer.py:282-297`.
- On stateful resume, a factory is identified by id, version **and config**; any difference raises "resume optimizer factory mismatch" — `src/nnx/nn/nn_model.py:977-986`. Scheduler hyperparameter changes are refused by the #502 check — `src/nnx/nn/nn_model.py:2945-2965`.
- `NNParamGroupSpec.lr_multiplier` multiplies `max_lr` per glob — `src/nnx/finetune/param_groups.py:31-60`, `src/nnx/finetune/param_groups.py:213-225`.

**(b) NNx today** — `code/arch_b/18_wsd_mup.py`
```python
def adamw_wsd(groups, cfg):               # not in NNx yet: P-SCHED -- the schedule rides on the optimizer
    f = wsd_lambda(**cfg["wsd"])
    opt = torch.optim.AdamW([dict(g, base_lr=g["lr"], wsd_step=0) for g in groups], betas=tuple(cfg["betas"]))
    def set_lr(o, args, kwargs):          # group keys survive optimizer.state_dict() -> NNx checkpoints
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * f(g["wsd_step"]); g["wsd_step"] += 1
    opt.register_step_pre_hook(set_lr)
    return opt

class WSDListener(Callback):              # FEAT-033 listener; NNModel.train only
    distributed = "all"
    def __init__(self, **wsd): self.f = wsd_lambda(**wsd)
    def on_train_begin(self, ctx):
        base = [g["lr"] for g in ctx.optimizer.param_groups]
        def apply(c):
            for g, b in zip(c.optimizer.param_groups, base): g["lr"] = b * self.f(c.committed_updates)
        apply(ctx); ctx.update_listeners.append(apply)

def mup_specs(width):                     # muP hidden-matrix rule as NNParamGroupSpec lr multipliers
    return [NNParamGroupSpec(name_pattern="blocks.*.attn.w_*", lr_multiplier=BASE_W / width),
            NNParamGroupSpec(name_pattern="blocks.*.ffn.*", lr_multiplier=BASE_W / width)]
# muP output multiplier: model.net.lm_head.register_forward_hook(lambda m, i, o: o * (BASE_W / width))  # runtime only
```

Output (`code/arch_b/18_wsd_mup.out`):
```
raw loss 3.5257 -> 0.8400 | hidden-group lr per update: [0.00075, 0.003, 0.003, 0.003, 0.003, 0.003, 0.001268, 0.000172]
(b1) nnx loss 3.5257 -> 0.8400 | recorded lr (group 0 = hidden, x0.5) every 5 updates: [0.000375, 0.0015, 0.0015, 0.0015, 0.0015, 0.0015, 0.000634, 8.6e-05]
     resolved groups (lr, n params): [(0.0015, 32768), (0.0015, 65280), (0.003, 4416)] | parity vs raw loop: max |delta loss| 4.77e-07
(b2) listener loss 3.5257 -> 0.8400 | parity vs raw loop: max |delta loss| 4.77e-07
(c)  trainer loss 3.5257 -> 0.8467
(d)  4 epochs straight vs 2 + stateful resume 2 (schedule step restored from optimizer state): max |param diff| 0.00e+00
     branch a new cooldown from the stable-phase checkpoint (stateful): resume optimizer factory mismatch: checkpoint has {'id': 'arch_b.adamw_wsd', 'version': 1, 'config': {...
(e)  width  32 | SP  lr 0.001: 1.969 | muP lr 0.001: 1.969 | SP lr 0.003: 0.860 | muP 0.860 | SP lr 0.01: 0.147 | muP 0.147 | SP lr 0.03: 0.109 | muP 0.109
     width 128 | SP  lr 0.001: 0.161 | muP lr 0.001: 2.305 | SP lr 0.003: 0.081 | muP 0.960 | SP lr 0.01: 0.109 | muP 0.135 | SP lr 0.03: 0.625 | muP 0.162
per step amortized: raw 5.88 ms | NNx 13.77 ms (2.34x); steady-state: raw 5.86 ms | NNx 7.38 ms (1.26x)
LOC (non-blank, non-comment): core 21 | research loop 15 | NNx glue 46
```
(The (e) rows are condensed from the `.out`.)

### Inferences
**Custom schedules**
- Not through the scheduler API.
- The factory pre-hook is the robust workaround: it runs on all paths and resumes exactly. It costs 3% step time (0.673 vs 0.654 ms).
- It forces the dummy constant `STEP` scheduler on top, which reads back the hook's LR, so the two do not fight.

**muP (weak evidence at toy scale)**
- At width 32 muP equals SP, as it should (multiplier 1).
- At width 128, SP's best LR moved from 0.03 to 0.003, and SP at 0.03 degraded to 0.625. muP's best LR moved only to 0.01, and muP at 0.03 stayed at 0.162.
- So muP flattened the high-LR side, but did not fully transfer the optimum in 36 steps.

**(c) PROPOSED** (P-SCHED + P-MUP)
```python
# PROPOSED
sched = NNSchedulerParams(kind=Schedulers.WARMUP_STABLE_DECAY, clock="optimizer_update", warmup_steps=4,
                          decay_frac=0.2, final_lr_frac=0.0, decay_shape="linear")
net = NNTransformerParams(..., d_model=128, tie_embeddings=False, logit_multiplier=32 / 128)      # P-MUP
optim = NNOptimParams.builder().adamw(max_lr=1e-2).param_groups(mup_param_groups(base_width=32, width=128)).build()
model.train(NNTrainParams(..., optim=optim, scheduler=sched), objective=task.objective())
# branch: a new cooldown from a stable-phase checkpoint
model.train(NNTrainParams(..., scheduler=dataclasses.replace(sched, decay_frac=0.4),
            resume_from_run_id=run_id, resume_mode="stateful", resume_overrides=("scheduler",)))   # P-SCHED
```
- Change items: P-SCHED (WSD kind **S**, registry **M**, branching **M**) and P-MUP (**M**). See section 14.

**(d) Efficiency**
- WSD pre-hook 1.03x AdamW step.
- Steady-state NNx overhead 1.26x.

**(e)** B (schedule and output-multiplier workarounds); A for muP LR multipliers.

### Gaps
- The muP sweep is 36 updates on a toy. It is not evidence about real-scale transfer.
- CompleteP depth scaling was not implemented.

## 12. Block in TransformerNN vs registered factory vs RuntimeModule: which seam should each architecture use?

### Takeaway
**Use a registered model factory that builds `TransformerNN` and swaps `blocks[i].attn` or the norms.** Subclass `TransformerNN` only when the forward loop itself changes, as in Core 12.

This keeps NNx's `CausalLMTask`, checkpoints and the portable rebuild (all five architecture scripts print "rebuilt from LAST … same logits: True"). `NNModel(module=)` trains the same, but records a non-reconstructible `RuntimeModule`.

No custom architecture can use `GenerativeNNModel` or cached generation today.

### Cited Findings
- Block seam: `attn(x, past_kv=None, use_cache=False) -> (out, new_kv)` — `src/nnx/nn/net/transformer_layers.py:352-361`. Forward loop — `src/nnx/nn/net/transformer_nn.py:96-101`.
- `ModelSpec` is serializable and rebuilds from `run.yaml` and checkpoints — `src/nnx/models.py:113-125`. `register_model_factory` — `src/nnx/models.py:689`.
- `RuntimeModule.reconstructible` is always False — `src/nnx/models.py:183-200`.
- Loading a run whose net is a `RuntimeModule` without `module=` raises `MissingModelFactoryError` — `src/nnx/nn/nn_model.py:3666-3670`.
- `GenerativeNNModel` refusal — `src/nnx/nn/generative_nn_model.py:53-57`.
- Portable rebuild verified for 09, 10, 11, 12 and 13 — `code/arch_b/09_mamba2.out`, `10_dyt.out`, `11_diff_attention.out`, `12_attention_stability.out`, `13_titans_memory.out`.

### Inferences
- The seam is good enough for training any token mixer. Generation is the wall: P-STATE-CACHE plus relaxing `GenerativeNNModel` to accept a registered net that implements the cache protocol.
- Config-level flags (P-TFM-OPTS) matter for discoverability, GGUF and ONNX export decisions, and `run.yaml` readability. They are not needed for capability.

### Gaps
- ONNX export of each factory-built variant was not tried.

## 13. Do optimizer factories work with NNModel.train and the multi-optimizer Trainer, and which parts stay raw PyTorch?

### Takeaway
**Yes.** All five optimizers ran as registered factories under `NNModel.train`. Muon, SOAP, Schedule-Free, AdEMAMix and WSD-AdamW also ran under Trainer with glob-scoped ownership. Stateful resume was bit-exact for SOAP, Schedule-Free, AdEMAMix and WSD (0.00e+00).

What stays raw PyTorch is each method's own module or optimizer class, plus the workarounds listed below. Each is marked `# not in NNx yet: <why>` in the scripts.

### Cited Findings
**Factory contract**
- `factory(param_groups, config)` must return a `torch.optim.Optimizer` that holds exactly the resolved params — `src/nnx/optimizers.py:165-175`, `src/nnx/optimizers.py:338-343`.
- `NNOptimFactoryParams` carries `max_lr`, `weight_decay`, `param_groups`, `grad_clip_norm` and `accumulate_grad_batches` — `src/nnx/optimizers.py:227-260`.
- `OptimizerFactorySpec` serializes id, version and config into `run.yaml` — `src/nnx/optimizers.py:104-130`. The scripts print "run.yaml optim: arch_b.soap@v1" and similar — `code/arch_b/15_soap.out`.

**Update hooks**
- `on_optimizer_update` fires once per committed update in objective runs, with an `UpdateEvent(optimizer, update_idx, epoch_idx, batch_idx, microbatches, losses, loss)` — `src/nnx/nn/callbacks.py:60-66`; `src/nnx/_update_engine.py:93-110`; dispatch at `src/nnx/nn/nn_model.py:6885-6891`.

**Raw-PyTorch parts per script (from the `# not in NNx yet` markers)**
- 09 and 13: the mixer module, the `MixerAsAttention` adapter, and `use_cache` raising (P-STATE-CACHE, P-TFM-OPTS).
- 10: `DyT`, `Derf`, `swap_nnx_norms`, `ViTClassifier` (P-TFM-OPTS, P-VIT-HEAD).
- 11: `DiffAttention` plus its adapter.
- 12: `StableAttention` and the `StableLM.forward` override. The z-loss `Objective` uses only public task parts.
- 13 also: the `torch.enable_grad()` wrapper for the autograd inner loop.
- 14: the Muon optimizer and the `QKClip` forward hook (P-ATTN-STATS). Also the hand-built `EvalStepContext` for Trainer validation (P-TRAINER-EVAL).
- 15 and 17: the optimizer class and the key rename.
- 16: `OptimizerModes` and `EVAL_WRAP` (P-OPT-MODE).
- 18: the WSD `step_pre_hook` (P-SCHED) and the `lm_head` multiplier hook (P-MUP).

### Inferences
- The factory contract is already right for optimizers whose behaviour is internal (SOAP, AdEMAMix).
- It falls short in three places, which are the core of the proposal list:
  - Name-aware routing (Muon): P-NAMED-PARAMS.
  - Lifecycle hooks (Schedule-Free): P-OPT-MODE.
  - Schedules (WSD): P-SCHED.

### Gaps
- DDP with factory optimizers was not run here.

## 14. What exact NNx changes are needed, how big is each, and how does each method grade?

### Takeaway
Six shared proposals, refined from measured failures, plus seven new ones, cover every workaround in the scripts. The smallest high-value set is:
- **P-NAMED-PARAMS (S–M)**
- **P-OPT-MODE (S)**
- **P-SCHED (WSD kind S, registry M)**
- **P-Z-LOSS (S)**
- **P-TRAINER-EVAL (S)**

These turn Muon, Schedule-Free and WSD from B to A. Generation for custom mixers needs **P-STATE-CACHE (L)**.

### Cited Findings
**Fit grades (this session's runs)**

| Core | Method | Train | Inference / generation | Parity vs raw (loss) | Steady-state NNx/raw | Evidence |
|---|---|---|---|---|---|---|
| 9 | Mamba-2 SSD | A | C | 7.15e-07 | 1.18x | `code/arch_b/09_mamba2.out` |
| 10 | DyT / Derf (LM + ViT) | A | A (no cache impact) | 7.15e-07 | 1.24–1.32x | `code/arch_b/10_dyt.out` |
| 11 | Differential attention | A | C | 4.77e-07 | 1.30x | `code/arch_b/11_diff_attention.out` |
| 12 | Stability bundle + z-loss | A | C | 5.78e-07 | 1.22x | `code/arch_b/12_attention_stability.out` |
| 13 | Titans memory | A | B (enable_grad) / C–D (persistent) | 4.77e-07 | 1.07x | `code/arch_b/13_titans_memory.out` |
| 14 | Muon (+RMS match, +QK-clip) | A (Trainer) / B (NNModel.train) | n/a | 4.77e-07 (fp32 NS) | 1.11–1.18x | `code/arch_b/14_muon.out` |
| 15 | SOAP | A | n/a | 0 (matched kernel) | 1.26x | `code/arch_b/15_soap.out` |
| 16 | Schedule-Free AdamW | B | B (x vs y) | 4.77e-07; 0 matched | 1.26x | `code/arch_b/16_schedule_free.out` |
| 17 | AdEMAMix | A | n/a | 4.77e-07; 0 matched | 1.23x | `code/arch_b/17_ademamix.out` |
| 18 | WSD + muP | B | n/a | 4.77e-07 | 1.26x | `code/arch_b/18_wsd_mup.out` |

**Evidence for each change**
- Factories see no names — `src/nnx/optimizers.py:316-335`.
- torch supports named groups natively — `torch/optim/optimizer.py:1169-1185`, `torch/optim/optimizer.py:1215-1226`.
- No optimizer-mode calls (grep of `src/nnx`).
- Closed scheduler enum — `src/nnx/nn/enum/schedulers.py:21-26`.
- Resume refusals — `src/nnx/nn/nn_model.py:977-986`, `src/nnx/nn/nn_model.py:2945-2965`.
- `on_optimizer_update` is objective-only — `src/nnx/nn/callbacks.py:60-66`. Update listeners are refused by Trainer — `src/nnx/trainer/trainer.py:282-297`.
- Trainer has no `eval_step_fn` — `src/nnx/trainer/trainer.py:317-327`, `871-873`.
- `GenerativeNNModel` refuses custom nets — `src/nnx/nn/generative_nn_model.py:53-57`.

### Inferences
Proposal catalogue. Every item is PROPOSED; none exists at 5235014f. Test files named are the existing flat `tests/test_*.py` files.

**Shared names (refined)**

**P-NAMED-PARAMS (S–M).** Refined: use torch's own `param_names` key, plus a declarative per-spec `options` dict, instead of an NNx-only name map.
- `src/nnx/optimizers.py::_resolved_groups`: each group gains:
  - `"param_names": list[str]`, aligned with `"params"`.
  - `"nnx_spec": str | None`, the matching `NNParamGroupSpec.name_pattern`, or None for the default bucket.
- `src/nnx/finetune/param_groups.py::build_param_groups` returns names alongside params internally.
- `NNParamGroupSpec` gains `options: Mapping[str, JSONLike] | None = None`, frozen like factory config, and copied into the group dict.
- Validation:
  - Option keys must not shadow `params`, `param_names`, `lr`, `weight_decay`, `nnx_spec` or `initial_lr`.
  - Options are refused on built-in `NNOptimParams`, where they would be silently ignored.
  - Options enter the run id and `run.yaml`, and the factory-identity resume check.
- `build_optimizer` (`src/nnx/optimizers.py:372-418`) re-raises torch's "all optimizer param groups should be with/without names" `ValueError` with the hint: "NNx passes 'param_names' on every group; keep the key on every group you build (dict(g, ...)) or drop it on all".
- On older torch the key is just an extra group key, so the change is version-safe.
- Optional: a read-only `run` view for factories, carrying the planned update count (for AdEMAMix and WSD horizons).
- Tests:
  - `tests/test_optimizer_factories.py`: names and spec delivered; Muon routes the embedding to AdamW by name; mixed-names hint; options round-trip; resume refuses changed options.
  - `tests/test_finetune_param_groups.py`: options validation.
- Docs: `docs/api.md` (factory contract), `docs/capabilities.md`.

**P-OPT-MODE (S).**
- New `src/nnx/optimizers.py::set_optimizer_mode(optimizers, mode)`, duck-typed: it calls the methods only when `type(opt)` defines both `train` and `eval`.
- Called by `NNModel.train` and `Trainer.train`:
  - "train" at epoch start.
  - "eval" around validation, then back to "train".
  - "eval" before every checkpoint commit (`src/nnx/nn/nn_model.py:6673`).
  - "eval" before `on_train_end`.
  - "train" after stateful-resume `load_state_dict`.
- Refined from the plain idea: the script showed validation runs *before* `on_epoch_end`, so a callback alone cannot cover validation.
- Tests: `tests/test_optimizer_factories.py`, `tests/test_trainer.py`, `tests/test_exact_resume.py`.
- Docs: `docs/concepts.md`.

**P-SCHED (S + M + M).**
- (1) `Schedulers.WARMUP_STABLE_DECAY` in `src/nnx/nn/enum/schedulers.py`, with fields in `src/nnx/nn/params/nn_scheduler_params.py`:
  - `decay_frac`, `final_lr_frac`, `decay_shape` ∈ {linear, cosine, 1-sqrt}.
  - Validation: 0 < decay_frac ≤ 1 and 0 ≤ final_lr_frac ≤ 1.
  - Works on both clocks.
  - Builder `.wsd(...)` in `nn_scheduler_params_builder.py`.
- (2) `Schedulers.CONSTANT` (or accept `scheduler=None`), because the default is plateau (`src/nnx/nn/params/nn_train_params.py:239`).
- (3) Scheduler registry: `register_scheduler_factory(id, version, fn(optimizer, config, *, horizon))`, `SchedulerFactorySpec`, `NNSchedulerFactoryParams(factory, clock)`. Serialized like optimizer factories.
- (4) Branching: `resume_overrides=("scheduler",)` on a stateful resume.
  - It skips the scheduler component of `_check_resume_hyperparameters` (`src/nnx/nn/nn_model.py:2945-2965`).
  - It rebuilds the scheduler at the restored update count.
  - It records `branched_from` in `run.yaml`.
  - Optimizer-factory config changes stay refused (`src/nnx/nn/nn_model.py:977-986`). That is why WSD must live in the scheduler, not in a factory, to be branchable.
- Tests: `tests/test_schedulers.py`, `tests/test_scheduler_clocks.py`, `tests/test_nn_scheduler_params_builder.py`, `tests/test_resume_parity.py`.
- Docs: `docs/lm.md`, `docs/quickstart-recipes.md`.

**P-TFM-OPTS (L overall; each flag S–M).**
- `src/nnx/nn/params/nn_transformer_params.py` (+ builder) fields:
  - `qk_norm`, `attn_softcap`, `final_softcap`, `attn_sinks`, `value_residual`.
  - `norm` ∈ {rmsnorm, dyt, derf} and `norm_alpha_init`.
  - `attention` ∈ {mha, diff}.
  - `layer_types: tuple[str, ...] | None`.
  - `record_max_logit` (P-ATTN-STATS).
- `nn_vit_params.py` gets `norm`.
- Implementation:
  - `src/nnx/nn/net/transformer_layers.py`: `MultiHeadCausalAttention`, new `DyT`/`Derf`/`DiffAttention`. Use SDPA `is_causal=True` when the mask is the plain causal mask (`transformer_layers.py:198-208`), keeping the FP64 path.
  - `src/nnx/nn/net/transformer_nn.py::forward` and `forward_with_cache`: thread `v_first` and apply `final_softcap`.
- Validation: positive finite caps; even `head_dim` for diff.
- GGUF writer (`src/nnx/interop/gguf/`) refuses non-default flags.
- Tests: `tests/test_transformer_layers.py`, `tests/test_transformer_nn.py`, `tests/test_nn_transformer_params_builder.py`, `tests/test_vit_params.py`, `tests/test_generative_nn_model.py` (cache == full forward per flag).
- Docs: `docs/lm.md`, `docs/gguf.md`, `docs/capabilities.md`.

**P-STATE-CACHE (L).**
- Generalize the per-layer `past_kv` to an opaque per-layer state: `mixer(x, state=None, use_cache=False) -> (y, new_state)`, with a `validate_state` hook.
  - It replaces the rank-4 KV checks in `src/nnx/nn/net/transformer_nn.py:151-180`.
  - KV for attention; `(conv, ssm[, prev_input])` for Mamba-2/3; `(M, S)` for Titans.
- Relax `src/nnx/nn/generative_nn_model.py:53-57` to accept a registered `ModelSpec` whose net implements `forward_with_cache` and `max_seq_len`.
- Tests: `tests/test_generative_nn_model.py`.
- Docs: `docs/lm.md`, `docs/external-contracts.md`.

**P-STEP-HOOKS (M).**
- Refined: make `Callback.on_optimizer_update` fire on **every** update path: the default step, `train_step_fn` and `trainer_step_fn`, not only objective runs (`src/nnx/nn/callbacks.py:60-66`).
  - How: NNx installs a `register_step_post_hook` on each run optimizer and emits `UpdateEvent(loss=None)` when no objective computed one.
- Deliver `ctx.update_listeners` under Trainer instead of refusing them (`src/nnx/trainer/trainer.py:282-297`).
- QK-clip, MoE bias updates and listener-style schedules would then work everywhere.
- Tests: `tests/test_callbacks.py`, `tests/test_trainer.py`.

**New names**

**P-SSM-LAYER (L).**
- `src/nnx/nn/net/ssm_layers.py::Mamba2Mixer(d_model, n_heads, head_dim, d_state, d_conv=4, chunk=64)`: a chunked SSD reference in PyTorch with the P-STATE-CACHE state API.
- Optional `mamba_ssm` kernel dispatch on CUDA, behind an extra. Mamba-3 follows later.
- Tests: `tests/test_ssm_layers.py` (new): chunked == sequential; cached step == full forward.

**P-ATTN-STATS (M).**
- `MultiHeadCausalAttention(record_max_logit=False)`: when on, compute the per-head max pre-softmax logit under `no_grad` (one extra QKᵀ) and expose `attn.max_logit`.
- Refused with `use_cache`.
- Tests: `tests/test_transformer_layers.py`.

**P-MUON (M).**
- A registered built-in factory `nnx.muon@1`: one `Optimizer` subclass with Muon groups (option `muon`, default 2-D minus exclude globs `tok_embed.*`, `lm_head.*`, `*norm*`, `*.bias`) and AdamW groups.
- Config: `adjust_lr_fn` ∈ {original, match_rms_adamw, spectral_unclamped}, `ns_dtype` ∈ {bf16, fp32}, `ns_steps`, `adam_lr`, `adam_betas`. A non-2-D param in a Muon group is refused by name.
- Plus `nnx.nn.callbacks.QKClip(tau, optimizer=None)` on `on_optimizer_update` (needs P-ATTN-STATS; P-STEP-HOOKS for non-objective runs).
- Tests: `tests/test_optimizer_factories.py`, `tests/test_callbacks.py`.
- Docs: `docs/lm.md`.

**P-TRAINER-EVAL (S).**
- `Trainer.train(..., eval_step_fn=None)`, used in place of `_default_validation` (`src/nnx/trainer/trainer.py:871-873`) with NNModel's refusal set.
- Tests: `tests/test_trainer.py`.

**P-Z-LOSS (S).**
- `src/nnx/lm_tasks.py::CausalLMTask(..., z_loss: float = 0.0)`: `objective()` appends `LossTerm("z_loss", logsumexp(logits[valid]).pow(2).sum(), n, weight=z_loss)`, and `eval_step` reports it.
- Validation: finite and ≥ 0.
- Tests: `tests/test_causal_lm_task.py`, `tests/test_objective_engine.py`.

**P-MUP (M).**
- `src/nnx/finetune/param_groups.py::mup_param_groups(base_width, width, hidden=("blocks.*.attn.w_*", "blocks.*.ffn.*")) -> list[NNParamGroupSpec]`.
- `NNTransformerParams.logit_multiplier: float = 1.0`, applied in `TransformerNN.forward` and persisted, so a checkpoint rebuild is exact (unlike the runtime hook). GGUF folds it into `lm_head` or refuses.
- Optional `attn_scale`.
- Tests: `tests/test_finetune_param_groups.py`, `tests/test_transformer_nn.py`.

**P-VIT-HEAD (S, side finding).**
- `NNViTParams(num_classes=None, pool="cls")` builds a head in `src/nnx/nn/enum/nets.py:87-101`.
- Tests: `tests/test_vit_params.py`.

**Suggested order**
1. P-NAMED-PARAMS, P-OPT-MODE, P-Z-LOSS, P-TRAINER-EVAL (all S): unblock Muon, Schedule-Free and z-loss cleanly.
2. P-SCHED WSD and CONSTANT, then the registry and branching.
3. P-MUON and P-ATTN-STATS.
4. P-TFM-OPTS flags.
5. P-STATE-CACHE and P-SSM-LAYER (the large items, needed only for generation with custom mixers).

### Gaps
- The sizes are judgement calls from the code read, not from prototypes of the proposals. None of the PROPOSED code was implemented in the NNx checkout (by instruction).
- The GGUF and llama.cpp support for the new flags (soft-cap, sinks, DyT) was not checked.

## 15. How efficient is NNx for these methods (CPU step time, optimizer step time, LOC), and what GPU efficiency is gained or lost?

### Takeaway
**NNx adds a roughly constant 0.9–1.5 ms per update** in steady state, which is 1.07–1.32x on these ~25k-parameter toys and shrinks relatively as models grow. Amortized over a 36-update run it is 1.66–2.71x, because run reservation, records and six checkpoint writes dominate a tiny run.

Optimizer step costs are the methods' own; NNx adds nothing to `step()`.

On GPU, the code shows four likely losses:
- A float SDPA mask.
- Per-microbatch host syncs.
- `compile=` not covering objectives or custom modules.
- Python per-parameter optimizer loops.

It also shows one gain: the precision policy applies to objective runs.

### Cited Findings
**Per-update CPU time, 1 thread, min of 5, NNx vs raw**

| Script | Amortized raw / NNx (x) | Steady-state raw / NNx (x) | LOC core / research / NNx glue |
|---|---|---|---|
| 09 Mamba-2 | 8.39 / 17.52 ms (2.09x) | 8.53 / 10.03 ms (1.18x) | 32 / 30 / 39 |
| 10 RMSNorm baseline | 4.48 / 11.55 (2.58x) | 4.47 / 5.52 (1.24x) | 26 / 26 / 46 |
| 10 DyT | 4.88 / 12.19 (2.50x) | 4.38 / 5.77 (1.32x) | (same) |
| 11 MHA baseline | 4.38 / 11.86 (2.71x) | 4.30 / 5.57 (1.30x) | 23 / 27 / 38 |
| 11 Diff | 4.68 / 12.54 (2.68x) | 4.61 / 5.98 (1.30x) | (same) |
| 12 Stability | 5.20 / 12.17 (2.34x) | 5.26 / 6.43 (1.22x) | 29 / 28 / 52 |
| 13 Titans | 12.83 / 21.28 (1.66x) | 12.82 / 13.76 (1.07x) | 25 / 29 / 34 |
| 14 Muon, NNModel.train (B) | 9.01 / 15.44 (1.71x) | 8.75 / 9.73 (1.11x) | 47 / 23 / 80 |
| 14 Muon, Trainer (C) | 8.32 / 15.03 (1.81x) | 8.12 / 9.60 (1.18x) | (same) |
| 15 SOAP | 5.47 / 13.44 (2.46x) | 4.96 / 6.27 (1.26x) | 40 / 14 / 35 |
| 16 Schedule-Free | 4.49 / 11.81 (2.63x) | 4.42 / 5.59 (1.26x) | 39 / 17 / 55 |
| 17 AdEMAMix | 4.45 / 10.68 (2.40x) | 4.44 / 5.46 (1.23x) | 31 / 14 / 35 |
| 18 WSD + muP | 5.88 / 13.77 (2.34x) | 5.86 / 7.38 (1.26x) | 21 / 15 / 46 |

Source: each script's `.out` in `code/arch_b/`.

**Optimizer step time at a fixed 263,168 parameters** (10-step blocks, min of 5) — `code/arch_b/00_optimizer_step_bench.out`:

| Optimizer | ms/step | vs AdamW | state floats/param |
|---|---|---|---|
| AdamW (torch, foreach=False) | 0.654 | 1.00x | 2.00 |
| AdamW (torch, foreach=True) | 0.750 | 1.15x | 2.00 |
| AdamW + WSD step pre-hook (18) | 0.673 | 1.03x | 2.00 |
| torch.optim.Muon + AdamW (14 C) | 4.960 | 7.58x | 1.00 |
| core MuonWithAuxAdamW (14 A/B) | 8.157 | 12.47x | 1.00 |
| core SOAP (15) | 10.631 | 16.25x | 5.98 |
| core Schedule-Free AdamW (16) | 0.819 | 1.25x | 4.00 |
| core AdEMAMix (17) | 1.062 | 1.62x | 3.00 |

**GPU-relevant code facts**
- Float additive causal mask passed to SDPA — `src/nnx/nn/net/transformer_layers.py:159-169`, `src/nnx/nn/net/transformer_layers.py:198-208`. CPU cost vs `is_causal=True`: 5.13 vs 4.78 ms — `code/arch_b/12_attention_stability.out`.
- Host reads per microbatch:
  - `float(self.numerator.detach())` per `LossTerm` — `src/nnx/objectives.py:140-143`.
  - `int(valid.sum())` — `src/nnx/lm_tasks.py:476`.
  - `.cpu()` NLL sum and the `int` accuracy count — `src/nnx/lm_tasks.py:502-503`.
- `compile=` scope: built-in nets, FP32, default train step only (no `train_step_fn` or `objective`) — `src/nnx/compilation.py:14-21`.
- torch Muon has no foreach — `torch/optim/_muon.py:372-373`.
- The objective engine owns mixed precision (and accumulation and clipping) for objective runs — `src/nnx/nn/nn_model.py:5194-5200`.

### Inferences
**LOC**
- NNx glue is longer than the research loop in every script (for example 39 vs 30, or 80 vs 23 for Muon). It buys validation, checkpoints, `run.yaml` provenance, resume and portable rebuild, which the raw loops do not have.
- With the proposals, the largest glue blocks (Muon 80, Schedule-Free 55, stability 52, WSD 46) would shrink to roughly 10–20 lines (estimate, not measured).

**GPU losses**
- The likely biggest avoidable loss is the float mask: CUDA FlashAttention needs `attn_mask=None` and `is_causal`. This is inferred from PyTorch backend constraints, not measured.
- Next is per-microbatch syncs, which stall the CUDA queue and grow with each extra `LossTerm`.
- None of the ten methods can use NNx `compile=`, because all use `objective=` or custom modules.
- Per-parameter Python optimizer loops and sequential scans are the methods' own costs. NNx does not make them worse.

**GPU gains**
- The objective engine's precision policy (bf16 autocast) is available on every script's NNx path, because all of them are objective runs. The scripts ran FP32, so this was not exercised; a raw loop would have to add autocast and grad scaling by hand.

### Gaps
- No GPU timing. The GPU statements are code-based inferences.
- Per-microbatch sync costs were not measured.
- The amortized numbers depend on checkpoint I/O on this box's disk.
