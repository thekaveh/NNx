# Fix NNx's Generation and Speed Gaps First

NNx's Objective engine already hosts current research well: **all 52 recent methods examined here train end to end on NNx's public API at develop `5235014f`**, from gated attention and Muon to GRPO, GPTQ, MeanFlow and conformal prediction, and when the research loss is passed through as a single `LossTerm` the engine reproduces the raw PyTorch loop **bit for bit (max |Δloss| = 0.00e+00)** at typically **0.87–1.39x of the raw CPU step** ([architecture A](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>); [generative A](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>); [generative B](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>)). What holds most methods at grade B or C is the surface around the engine: generation is batch-1, string-only and refuses registered nets, which makes **GRPO and on-policy distillation 5.3x slower** than a raw loop; the model, cache, scheduler, optimizer-factory and transform surfaces are closed, and a denylist topology check lets swapped modules and dropped hooks **reload silently as a different model**; the default supervised step spends **87–89% of its time in per-batch scikit-learn metrics (8–15x a raw loop on small models)**; and attention passes a float causal mask that rules out Flash kernels. Against the main training frameworks and specialised libraries, NNx leads only on provenance, calibration, abstention and typed decisions, trails on per-step callbacks, loggers, distributed training, standard export and community (3 GitHub stars), and shares its name with Google's Flax NNX. **Other languages should consume NNx's saved artifacts rather than reimplement NNx**, because a working Rust prototype gained at most 1.38x end to end, less than a one-line `gc.disable` (1.43x); the right moves are `.pt2`/ONNX parity, versioned JSON Schemas with golden vectors and, on demand, small TypeScript and Rust readers, never full ports. The largest unexplored speedups are measured Python-level fixes, namely metrics off the hot path (**4.3x per step**), fused optimizers (**2.5x per Adam step**), `is_causal` attention (**1.52x at T=1024 on CPU**) and batched sampling (**6.4–17x**). For parallelism, NNx should make its single-node DDP cheaper and hand sharding to Accelerate, Fabric or torchtitan through a provenance-preserving bridge. The recommended order is about a dozen small P0 correctness and speed fixes, then batched generation, standard HF-Llama export and a library of first-class objectives, with Rust internals, FP8 and in-house sharding deferred or declined.

## All 52 methods already train in NNx; generation, closed extension surfaces and persistence set the grade

### How the methods were tested and graded

**Selection.** The research notes picked recent methods that ship public code, in six groups:

| Group | Methods |
|---|---|
| Attention and mixture-of-experts architectures | 8 |
| Other architecture and optimizer methods | 10 |
| Post-training | 8 |
| Model-efficiency methods | 10 |
| Generative and self-supervised methods | 9 |
| Scientific, structured-data and reliability methods | 7 |

**Protocol.** For each method, the tested research core was copied verbatim into a standalone script that ran on CPU (torch 2.15, one thread) along three paths: the core inside a raw PyTorch loop, an "NNx today" path using only NNx's public API, and a PROPOSED NNx API that does not exist yet. Each raw-PyTorch line that NNx could not replace carries a `# not in NNx yet: <why>` marker.

**Grades** use one scale across all notes:

| Grade | Meaning |
|---|---|
| A | Works today |
| B | Needs a small NNx addition |
| C | Needs a major change |
| D | Out of scope |

Training and generation or serving are graded separately, because they fail for different reasons ([generative A](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>); [post-training B](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>)).

**Parity.** Every script exits 0 and every method learns on its toy task. The one exact comparison is the "engine-exact" run, which passes the research loss as one `LossTerm`. It reproduces the raw loop's loss trajectory with **max |Δ| = 0.00e+00 in all nine architecture configurations** ([01_gated_attention.out … 08_attnres.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/>)). Runs through `CausalLMTask` differ by 1e-8 to 1e-5, because NNx deliberately computes the NLL with its own fp32 kernel rather than `F.cross_entropy` ([lm_tasks.py:485-489](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/lm_tasks.py#L485-L489)). In the recurrent Gated DeltaNet hybrid, a 7.9e-08 difference at step 0 grows chaotically to 0.259 by step 48 ([02_gated_deltanet.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/02_gated_deltanet.out>)). **That is a precision choice, not an engine defect.**

**Uncertainty.** All runs used toy shapes on a shared 4-CPU machine with no GPU. Ratio differences under about 20% are noise, and every GPU statement below is reasoned from code or from external figures, not measured.

### Architectures and optimizers: swap a block today, make it a config flag tomorrow

| # | Method | Train today | Generate today | First-class after | Blocking NNx change |
|---|---|---|---|---|---|
| 1 | Gated attention ([NeurIPS 2025 best paper](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/), [code](https://github.com/qiuzh20/gated_attention)) | A | A− (hand loop) | A | P-TFM-OPTS gate, P-GEN |
| 2 | Gated DeltaNet / KDA ([Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear), [fla](https://github.com/fla-org/flash-linear-attention)) | A | C | B | P-STATE-CACHE, mixer protocol, optional fla kernels (L) |
| 3 | MLA ([DeepSeek-V3](https://arxiv.org/abs/2412.19437)) | A | A− expanded K/V; C latent cache | B | P-STATE-CACHE latent cache |
| 4 | DSA ([DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)) | A (3 chained phase runs) | C | B | Indexer-key cache, phase helper (L) |
| 5 | DeepSeekMoE with aux-loss-free balancing ([arXiv 2408.15664](https://arxiv.org/html/2408.15664v1)) | A (objective runs) | A− | A | P-STEP-HOOKS, shipped callback, `ffn=` option |
| 6 | Multi-token prediction ([DeepSeek-V3](https://arxiv.org/abs/2412.19437)) | A (multi-term objective) | A− main head | A | P-TFM-OPTS `mtp` |
| 7 | mHC ([arXiv 2512.24880](https://arxiv.org/html/2512.24880v2)) | A | A− | A | Residual protocol, P-NAMED-PARAMS |
| 8 | Block Attention Residuals ([code](https://github.com/MoonshotAI/Attention-Residuals)) | A | A− | A | Residual protocol |
| 9 | Mamba-2 SSD / Mamba-3 ([code](https://github.com/state-spaces/mamba), [ICLR 2026](https://iclr.cc/virtual/2026/oral/10010353)) | A | C | B | P-SSM-LAYER, P-STATE-CACHE |
| 10 | DyT / Derf ([code](https://github.com/jiachenzhu/DyT)) | A | A | A | P-TFM-OPTS `norm` |
| 11 | Differential attention ([arXiv 2410.05258](https://arxiv.org/abs/2410.05258)) | A | C | B | P-TFM-OPTS mixer |
| 12 | Stability bundle: QK-norm, soft-cap, sinks, value residual ([ResFormer](https://aclanthology.org/2025.acl-long.1375)), z-loss | A | C | A | P-Z-LOSS, P-TFM-OPTS |
| 13 | Titans memory ([arXiv 2501.00663](https://arxiv.org/abs/2501.00663)) | A | B; C–D for persistent memory | B | Out of scope beyond `enable_grad` decoding |
| 14 | Muon with QK-clip ([code](https://github.com/KellerJordan/Muon), [Kimi K2](https://arxiv.org/abs/2507.20534)) | A via Trainer; B via `NNModel.train` | n/a | A | P-NAMED-PARAMS, P-MUON, P-ATTN-STATS |
| 15 | SOAP ([code](https://github.com/nikhilvyas/SOAP)) | A | n/a | A | None |
| 16 | Schedule-Free AdamW ([code](https://github.com/facebookresearch/schedule_free)) | B | B (x vs y weights) | A | P-OPT-MODE |
| 17 | AdEMAMix ([code](https://github.com/apple/ml-ademamix)) | A | n/a | A | Optional read-only run view |
| 18 | WSD + muP / CompleteP ([WSD](https://arxiv.org/abs/2410.05192), [CompleteP](https://arxiv.org/abs/2505.01618)) | B | n/a | A | P-SCHED, P-MUP |

Sources: grade tables in [architecture A §8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) and [architecture B §14](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>).

**How the architectures fit today.** There are two routes:

| Route | Works for | Limit |
|---|---|---|
| `register_model_factory` + `ModelSpec` | All 8 attention and mixture-of-experts methods. The factory is built under the spec's seed, so weights equal `torch.manual_seed(0); factory(cfg)` ([models.py:755-766](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/models.py#L755-L766)) | Generation needs a hand-written loop (below) |
| Replace a block's `attn` or `ffn` inside NNx's `TransformerNN` | Methods whose cache is a plain per-head K/V pair: gated attention, mixture of experts, MLA with an expanded cache | `forward_with_cache` accepts only rank-4 floating-point `(k, v)` tuples ([transformer_nn.py:151-182](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/net/transformer_nn.py#L151-L182)), so recurrent, latent and indexer caches cannot be stored |

Generation needs a hand-written loop in both routes, because `GenerativeNNModel` refuses every non-built-in net with "generate() relies on the built-in transformer's cache" ([generative_nn_model.py:53-57](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/generative_nn_model.py#L53-L57)).

The code below replaces the gated-attention research loop entirely, including cached generation. It reuses NNx's fused-QKV/RoPE/KV-cache attention and adds only the gate.

```python
# NNx today — code/arch_a/01_gated_attention.py (NNX/NATIVE section)
class _GateThenProject(nn.Module):  # not in NNx yet: no seam between the SDPA output and w_o (P-TFM-OPTS attn_gate)
    def __init__(self, proj):
        super().__init__(); self.proj, self.gate = proj, None
    def forward(self, a):
        return self.proj(a * self.gate)

class GatedMHCA(MultiHeadCausalAttention):  # NNx MHA (fused QKV, RoPE, KV cache) + elementwise output gate
    def __init__(self, d_model, n_heads, max_seq_len, **kw):
        super().__init__(d_model, n_heads, max_seq_len, **kw)
        self.w_gate = nn.Linear(d_model, d_model, bias=False)
        self.w_o = _GateThenProject(self.w_o)
    def forward(self, x, past_kv=None, use_cache=False):
        self.w_o.gate = torch.sigmoid(self.w_gate(x))
        return super().forward(x, past_kv=past_kv, use_cache=use_cache)

def gated_transformer(cfg):  # not in NNx yet: no GQA (n_kv_heads), no qk_norm in TransformerNN (P-TFM-OPTS)
    p = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=cfg["layers"], d_model=cfg["d"],
                            n_heads=cfg["heads"], max_seq_len=32, hidden_dims=None, dropout_prob=0.0)
    net = TransformerNN(p)
    for blk in net.blocks:
        blk.attn = GatedMHCA(p.d_model, p.n_heads, p.max_seq_len, rope_base=p.rope_base)
    return net

register_model_factory("arch.gated_transformer", 1, gated_transformer, replace=True)
task = CausalLMTask(vocab_size=V)
model = NNModel(params=NNModelParams(net=ModelSpec("arch.gated_transformer", 1, cfg), loss=Losses.CROSS_ENTROPY))
run = model.train(params=NNTrainParams(n_epochs=6, seed=0, train_loader=train_dl, val_loader=val_dl,
                  optim=NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=0.0).build()),
                  objective=task.objective(), eval_step_fn=task.eval_step())

@torch.no_grad()  # not in NNx yet: GenerativeNNModel.generate refuses registered nets (P-GEN)
def nnx_generate_cached(net, prompt_ids, n, processors=(TemperatureScaling(temperature=0.0),)):
    net.eval(); out = list(prompt_ids)
    logits, kv = net.forward_with_cache(torch.tensor([out]), past_kvs=None)
    for _ in range(n):
        out.append(sample_next_token(apply_chain(logits[:, -1], token_history=out, processors=list(processors))))
        logits, kv = net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)
    net.train(); return out
```

The same method becomes a builder option once P-TFM-OPTS and P-GEN exist. The mixture-of-experts variant becomes a single `.moe(...)` call.

```python
# PROPOSED (P-TFM-OPTS, P-GEN) — none of these builder methods exist at 5235014f
net = (NNTransformerParams.builder().vocab(V).layers(n=2, heads=4, d_model=32).context(max_seq_len=32)
       .attention(kv_heads=2, qk_norm=True, gate="elementwise").build())
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
run = lm.train(params=NNTrainParams(...), objective=task.objective(), eval_step_fn=task.eval_step())
res = lm.generate_ids(prompts, max_new_tokens=12, temperature=0.0, return_logprobs=True)
# DeepSeekMoE: .moe(n_routed=8, n_shared=1, top_k=2, d_expert=16, router="sigmoid", balance="aux_free", bias_rate=1e-2)
```

**How the optimizers fit today.** Optimizer factories receive parameter groups without parameter names ([optimizers.py:316-335](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/optimizers.py#L316-L335)). Muon must not touch embeddings, norms or biases, so today it is routed through the multi-optimizer `Trainer` with name-scoped groups.

Other gaps:

| Gap | Effect | Workaround today |
|---|---|---|
| NNx never calls `optimizer.train()` or `optimizer.eval()` | Schedule-Free evaluates the wrong weights | A small callback |
| The scheduler enum is closed ([schedulers.py:21-26](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/enum/schedulers.py#L21-L26)) | WSD cannot be selected | A step pre-hook |
| `Callback.on_optimizer_update` fires only for objective runs ([callbacks.py:60-66](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/callbacks.py#L60-L66)), and `Trainer` refuses update listeners | Mixture-of-experts bias balancing and QK-clip depend on the run path | Use objective runs |

The code below runs Muon, Schedule-Free and z-loss with exact parity to the research cores (4.77e-07 for Muon in fp32 Newton–Schulz; 0 with a matched kernel for Schedule-Free) ([14_muon.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/14_muon.out>), [16_schedule_free.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/16_schedule_free.out>)).

```python
# NNx today — Muon via the multi-optimizer Trainer (code/arch_b/14_muon.py); "torch.muon" is registered
# once with register_optimizer_factory (14_muon.py:151); QKClip is the script's 20-line callback
optims = {"muon": NNOptimFactoryParams(factory=OptimizerFactorySpec("torch.muon", 1, {"adjust_lr_fn": None}), max_lr=0.02,
                                       weight_decay=0.0, param_groups=[NNParamGroupSpec(name_pattern="blocks.*.attn.w_*"),
                                                                       NNParamGroupSpec(name_pattern="blocks.*.ffn.*")]),
          "adamw": NNOptimParams.builder().adamw(max_lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
                   .param_groups([NNParamGroupSpec(name_pattern="tok_embed.*"), NNParamGroupSpec(name_pattern="*norm*")]).build()}
Trainer(model).train(params=NNTrainerParams(..., optims=optims, schedulers={"muon": CONST_LR, "adamw": CONST_LR}),
                     objective=task.objective(), callbacks=[QKClip(tau)])

# NNx today — Schedule-Free needs optimizer.train()/eval() calls that NNx never makes (code/arch_b/16_schedule_free.py)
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

# NNx today — z-loss as a second LossTerm, reusing CausalLMTask's four public methods (code/arch_b/12_attention_stability.py)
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

**Proposed changes for this group.** All are PROPOSED; sizes are estimates from the code each touches, not from patches.

| Proposal | Size | What it adds |
|---|---|---|
| P-NAMED-PARAMS | S–M | Torch's own `param_names` key, plus an `options` dict per `NNParamGroupSpec`, passed to every optimizer factory |
| P-OPT-MODE | S | Calls `optimizer.train()` at epoch start and `optimizer.eval()` before evaluation, saving and checkpoints |
| P-SCHED | S, then M | A WSD kind and a CONSTANT kind first; then a scheduler registry with branching |
| P-Z-LOSS | S | `CausalLMTask(z_loss=...)` |
| P-TRAINER-EVAL | S | `eval_step_fn=` on `Trainer` |
| P-MUON | M | A built-in `nnx.muon@1` factory |
| P-ATTN-STATS | M | Records each attention head's maximum logit, for QK-clip |
| P-MUP | M | `mup_param_groups` plus a persisted `logit_multiplier` |
| P-TFM-OPTS | S + M | `causal`, `n_kv_heads`, `qk_norm`, `attn_gate`, `norm`, per-layer types, `mtp`, and a residual and mixer protocol |
| P-STATE-CACHE | L | A cache protocol beyond K/V: recurrent state, latent cache and indexer keys |
| P-SSM-LAYER | L | Chunked Mamba-2 with an optional `mamba_ssm` kernel |

The note's order is the five S items first, which move Muon, Schedule-Free and WSD from B to A, then the schedule registry, then Muon and attention statistics, then the transformer flags, and the cache work last ([architecture B §14](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>)).

**Efficiency.** NNx adds a roughly constant **0.9–1.5 ms per update** in steady state. On these ~25k-parameter toys that is 1.07–1.32x for the second group of 10 and 1.00–1.23x for the first group of 8, and the relative cost falls as models grow.

| Measure | Result |
|---|---|
| Amortised over a 36-update run (run reservation, `run.yaml`, records, six checkpoint writes) | 1.66–2.71x |
| NNx's cost inside `optimizer.step()` | None |
| `torch.optim.Muon` step vs AdamW at 263k parameters (method's own cost) | 7.58x |
| SOAP step vs AdamW, same size | 16.25x, with 5.98 state floats per parameter |

Sources: [00_optimizer_step_bench.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/00_optimizer_step_bench.out>) and [architecture B §15](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>).

**GPU efficiency (inferred from code, not measured).**

| Gained or lost | Cause |
|---|---|
| Gained | Every objective run gets bf16 autocast, exact accumulation and clipping, which a raw loop would have to add by hand |
| Lost | The float causal mask |
| Lost | Host reads after each microbatch |
| Lost | `compile=` does not cover objectives or custom modules ([compilation.py:14-21](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/compilation.py#L14-L21)) |

### Post-training: preference-loss methods fit, but the RL methods need batched sampling

| # | Method | Today | After | NNx / raw ms per step | Evidence |
|---|---|---|---|---|---|
| 1 | GRPO ([DeepSeek-R1, Nature](https://www.nature.com/nature-index/article/10.1038/s41586-025-09422-z); [TRL 1.19](https://pypi.org/project/trl/1.19.0/)) | C | B with P-GEN; A with P-RL | 61.7 / 11.7 (**5.3x**) | [01_grpo.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/01_grpo.out>) |
| 2 | DAPO, Dr. GRPO, GSPO, CISPO ([2503.14476](https://arxiv.org/abs/2503.14476), [2503.20783](https://arxiv.org/abs/2503.20783), [2507.18071](https://arxiv.org/abs/2507.18071), [2506.13585](https://arxiv.org/abs/2506.13585)) | B | A with P-RL | 34.0–39.1 / 7.6–8.4 (4.1–4.7x) | [02_grpo_variants.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/02_grpo_variants.out>) |
| 3 | DPO family: IPO, cDPO, rDPO, RPO, length-normalised ([TRL 1.19](https://pypi.org/project/trl/1.19.0/)) | B | A with P-PREF-LOSS | 9.85–10.54 / 9.71 (1.01–1.09x) | [03_dpo_family.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/03_dpo_family.out>) |
| 4 | SimPO ([2405.14734](https://arxiv.org/abs/2405.14734)) and ORPO | B | A | 7.93 / 7.54 vs 6.12 (1.23–1.30x) | [04_simpo_orpo.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/04_simpo_orpo.out>) |
| 5 | KTO ([2402.01306](https://arxiv.org/abs/2402.01306)) | B | A | 8.01 / 6.82 (1.17x) | [05_kto.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/05_kto.out>) |
| 6 | On-policy distillation ([TML blog](https://www.thinkingmachines.ai/blog/on-policy-distillation/), [Qwen3](https://arxiv.org/pdf/2505.09388)) | C | B with P-GEN; A with P-RL | 58.3 / 11.0 (**5.3x**) | [06_onpolicy_distill.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/06_onpolicy_distill.out>) |
| 7 | rsLoRA, LoRA+, DoRA; PiSSA, merge, disable ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)) | A; B | A with P-LORA-OPS | 7.59 / 6.61 (1.15x) | [07_lora_upgrades.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/07_lora_upgrades.out>) |
| 8 | QLoRA with an NF4 base ([torchao 0.18](https://pypi.org/project/torchao/0.18.0/)) | B | A with P-LORA-OPS L4–L6 | 21.48 / 13.66 (1.57x) | [08_qlora_nf4.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/08_qlora_nf4.out>) |

**The pure-loss methods** (DPO family, SimPO, ORPO, KTO, LoRA variants) cost 1–30% more per step than an equivalent raw loop. Their code is 20–200x smaller than the TRL and PEFT implementations ([post-training A Q13](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>)).

**They are held at B by NNx's DPO paradigm.** It is sigmoid-only, runs at full precision ([dpo.py:192-194](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/paradigms/dpo.py#L192-L194)), and keeps its log-prob helper private ([dpo.py:334](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/paradigms/dpo.py#L334)). It also does four forwards where TRL concatenates chosen and rejected responses into one, about 36% more forward work on CPU here.

**The RL methods are held back by generation.** GRPO fits in a 108-line objective. Its loss matches the research core exactly (|diff| 0.0) and it lifts p_correct from 0.315 to 0.892, against 0.891 for the raw loop. But rollouts go through **32 batch-1 `generate()` calls costing 51.0 ms, against 3.8 ms for a batched sampler** ([01_grpo.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/01_grpo.out>)). The excerpt below is the working NNx code, condensed to the default GRPO variant.

```python
# NNx today — code/post_a/01_grpo.py:165-291, condensed (GSPO/CISPO/DAPO branches and the parity check omitted)
class FrozenModelState:                                  # the reference is checkpointed WITH the run
    def __init__(self, name, model): self.name, self.model = name, model
    def component_spec(self): return ComponentSpec(self.name, version=1)
    def component_state(self): return {"state_dict": self.model.net.state_dict()}
    def load_component_state(self, state, *, version): self.model.net.load_state_dict(state["state_dict"])

class GRPOObjective(Objective):   # the engine owns backward, clipping, accumulation, bf16 and optimizer.step
    def __init__(self, ref, reward, *, G=8, max_new=4, scale="group", beta=0.04, eps=(0.2, 0.2), seed=0):
        super().__init__()
        self.ref, self.reward, self.G, self.max_new = ref, reward, G, max_new
        self.scale, self.beta, self.eps, self.seed, self.rollouts = scale, beta, eps, seed, 0

    def check_run(self, model, *, optimizers, callbacks):
        self.ref.net.requires_grad_(False)               # not in NNx yet: a public freeze for references

    def rollout(self, model, P):
        # not in NNx yet: generate() takes ONE str prompt and returns str -> B*G sequential batch-1 decodes (P-GEN)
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
        m, (P, A) = ctx.model, ctx.batch
        Pg, C, M = self.rollout(m, P)
        R = self.reward(C, M, A.repeat_interleave(self.G))
        with torch.no_grad():                            # not in NNx yet: behaviour log-probs from the sampler
            old, ref = token_logps(m.net, Pg, C, M), token_logps(self.ref.net, Pg, C, M)
        adv = group_advantages(R, self.G, self.scale)[:, None]
        m.net.train()
        logp = token_logps(m.net, Pg, C, M)
        ratio = (logp - old).exp()
        per_tok = -torch.min(ratio * adv, ratio.clamp(1 - self.eps[0], 1 + self.eps[1]) * adv)
        d = ref - logp
        per_tok = per_tok + self.beta * (d.exp() - d - 1)                    # k3 KL
        n_seq = int((M.sum(1) > 0).sum())
        return ObjectiveResult([LossTerm("pg", ((per_tok * M).sum(1) / M.sum(1).clamp(min=1)).sum(), n_seq)])

run = policy.train(params=NNTrainParams(n_epochs=epochs, seed=0, train_loader=loader, val_loader=[(P_val, A_val)],
                   optim=NNOptimParams.builder().adamw(max_lr=3e-3).grad_clip(1.0).build()),
                   objective=GRPOObjective(ref, reward_fn), eval_step_fn=make_eval_step(P_val, A_val),
                   salt="grpo", components=[FrozenModelState("grpo.reference", ref)])
```

**How the variants are expressed.** In the full script, DAPO, Dr. GRPO, GSPO and CISPO differ only in the `LossTerm` denominator or the ratio form. The engine's exact window normalisation therefore reproduces each one's token-level or sequence-level averaging without special cases.

**How the reference is saved.** It is checkpointed as a stateful component and stored in 8 sidecar files. A proposed `FrozenModel(save="once")` would avoid storing a full copy in every checkpoint.

**Proposed post-training APIs.** With the APIs below, user code drops to 5–15 lines per method. The proposals are:

| Proposal | What it adds |
|---|---|
| P-GEN | A batched, seeded, on-device `sample()` returning a `SampleBatch` with completion ids, masks, behaviour log-probs and group indices, over a padded batched KV cache |
| P-RL | `grpo_objective`, using TRL's parameter names, and `onpolicy_distill_objective` |
| P-PREF-LOSS | A public `response_logprobs`, `dpo_objective` with one concatenated forward and all TRL loss types, and `kto_objective` |
| P-LORA-OPS | rsLoRA and PiSSA init, merge, unmerge and disable, replayable `lora` and `nf4` recipe operations, and a fix to the NF4 snapshot deep copy, which breaks non-default block sizes |

```python
# PROPOSED (P-GEN, P-RL, P-PREF-LOSS, P-LORA-OPS)
obj = grpo_objective(reward_fn=lambda batch, answers: exact_match(batch.completion_ids, answers),
                     ref_model=ref, num_generations=8, max_new_tokens=4, loss_type="grpo",     # or "dapo"|"dr_grpo"|"cispo"
                     scale_rewards="group", beta=0.04, epsilon=0.2,
                     sampling=SamplingParams(temperature=1.0, stop_token_ids=[DOT]))
obj = onpolicy_distill_objective(teacher, mode="reverse_kl", num_generations=4, max_new_tokens=4)
obj = dpo_objective(ref, loss_type="ipo", beta=0.1)          # one concatenated forward; bf16 + accumulation allowed
obj = dpo_objective(None, loss_type="simpo", beta=2.0, simpo_gamma=0.5)
n = apply_lora_to(net, "blocks.*", r=4, alpha=8, use_rslora=True, init="pissa", freeze_others=True)
recipe = TransformRecipe([nf4("blocks.*"), lora("blocks.*", r=4, alpha=8)])   # replayable: from_checkpoint works
```

**Expected effect (inferred from measured components, not measured end to end):**

| Method | Today | Expected after the proposals |
|---|---|---|
| GRPO and on-policy distillation | 5.3x raw | about 1.2–1.4x raw |
| DPO with a concatenated forward | 10.54 ms per step | about 6.5–7 ms per step |

### Model-efficiency methods: the maths runs, but saving and reloading gives wrong results without an error

| # | Method | NNx today vs raw | Today | After | Must stay raw today |
|---|---|---|---|---|---|
| 9 | GPTQ ([gptqmodel](https://pypi.org/project/gptqmodel/7.14.0/)) | 0.056 vs 0.061 s | B | A | Capture hooks, int4 packing |
| 10 | AWQ ([2306.00978](https://arxiv.org/abs/2306.00978)) | 0.148 vs 0.144 s | B− | A− | Fold maps |
| 11 | QuaRot / SpinQuant ([2405.16406](https://arxiv.org/abs/2405.16406)) | 0.0045 vs 0.0029 s | C+ | B+ | Online Hadamard hook, which is **dropped on reload** |
| 12 | BitNet b1.58 ([2504.12285](https://arxiv.org/abs/2504.12285)) | Train step 20.0 vs 13.7 ms | C | A− | BitLinear swap, reload workaround |
| 13 | FP8 / MXFP4 / NVFP4 ([2509.25149](https://arxiv.org/abs/2509.25149)) | Fake-quant 3.0 / 6.4 / 8.9 ms | B | B+ | Format fake-quant; speed is GPU-only |
| 14 | Wanda + SparseGPT + N:M ([2306.11695](https://arxiv.org/abs/2306.11695)) | 0.026 vs 0.024 s | B | A− | Mask-kept fine-tuning |
| 15 | Merging: task arithmetic, TIES, DARE ([mergekit](https://pypi.org/project/mergekit/0.1.5/)) | TIES 15.8 ms | A− | A | State-dict merge |
| 16 | Speculative decoding, EAGLE-3 ([2503.01840](https://arxiv.org/abs/2503.01840)) | **1,050 vs 769 tok/s (1.37x)** | B (EAGLE-3: C) | A− | Draft-and-verify loop |
| 17 | Test-time scaling ([s1](https://arxiv.org/abs/2501.19393)) | **Batched 12.7 ms vs 81.3 ms for 8 `generate` calls (6.4x)** | A− | A | Log-prob scoring, batched sampling |
| 18 | KIVI KV-cache quantisation ([2402.02750](https://arxiv.org/abs/2402.02750)) | Cache 2.33x smaller | C+ | B+ | Quantised KV store |

Source: [post-training B Q15](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>).

**Where NNx can host the method, its overhead is negligible.** The cost is the glue the user writes (12–49 lines per method) and the persistence risks below.

**Transforms that only change values survive save and reload exactly.** These are GPTQ, AWQ and round-to-nearest fake-quant, rotation, baked pruning, merges and NVFP4 simulation. The low-bit codes and masks are lost.

**Transforms that change module types or add hooks do not survive:**

| Transform | What happens |
|---|---|
| torchao-quantized weights | `save_pretrained` refuses them ([nn_model.py:4781-4792](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/nn_model.py#L4781-L4792)) |
| Faithful BitNet BitLinear (with inner RMSNorm) | `from_checkpoint` fails |
| Parameter-free BitLinear | **Silently reloads as plain `nn.Linear`**; perplexity goes from 2.4014 live to 2.4696 |
| QuaRot online-Hadamard pre-hook | **Silently dropped; perplexity goes from 2.395 to 7.02** |
| QAT 8da4w | Replays correctly (the only non-value transform that does) |

Source: [post-training B Q2](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>).

**Root cause.** The topology check is a **denylist** of known reparameterisations ([nn_model.py:4269-4334](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/nn_model.py#L4269-L4334)). A module-type swap that keeps the state-dict keys passes it, and nothing on the save path inspects hooks. The recipe system (`TransformRecipe` / `TransformOp`) accepts only `lora` and `low_rank`, plus torchao QAT replay.

**Fix order.**

| Order | Proposal | What it does |
|---|---|---|
| 1 | QR-3 | An allowlist check comparing module types against a freshly built net, plus refusing to save live hooks. It closes every silent failure and adds no feature |
| 2 | P-CALIB-CAPTURE | `nnx.capture`: activation statistics over named Linear layers. Shared with GPTQ, AWQ, Wanda and sparse autoencoders |
| 3 | QR-1 + QR-2 | A plain-tensor `QuantizedLinear` container, and an open `TransformOp` registry so `quant_linear`, `online_hadamard`, `bitlinear` and mask operations replay on load |
| 4 | QR-4 + QR-8 | `quantize(method="gptq"\|"awq"\|"rtn")`, and a GGUF Q4_0 / Q8_0 writer. The 09 script showed GPTQ codes on the Q4_0 grid pack into GGUF Q4_0 bytes that dequantise back with max \|diff\| 0.00e+00 |
| 5 | P-PRUNE-REGISTRY, P-MERGE, P-SPEC | Pruning registry, merging, speculative decoding (P-SPEC after P-GEN) |
| 6 | QR-5, QR-6, QR-7, QR-9; then P-KV-QUANT | Rotation, BitNet, QAT migration to torchao `QATConfig`, low-precision formats; then KV-cache quantisation |

```python
# PROPOSED (P-CALIB-CAPTURE, QR-1..QR-8, P-PRUNE-REGISTRY, P-MERGE, P-SPEC)
q = nnx.quantize.quantize(lm, method="gptq", data=calib, targets=("blocks.*",), bits=4, group_size=32,
                          scheme="q4_0", percdamp=0.01, sequential=True)
nnx.lm_tasks.compare_lm(lm, q, va)
q.save_pretrained(d); nnx.GenerativeNNModel.from_pretrained(d)                 # codes + recipe survive reload
nnx.interop.gguf.write_gguf(q.net, q.tokenizer, "m.gguf", quantization="Q4_0")
p = nnx.prune.prune(lm, 0.5, "blocks.*", method="wanda", data=calib, n_m=(2, 4), keep_mask=True)
m = nnx.merge.merge(base_run.id, [...], method="ties", weights=[1, 1, 1], density=0.5, seed=0, weight_semantics="peft")
out = target.generate("the red", max_new_tokens=64, temperature=1.0, seed=0, draft_model=draft, num_draft_tokens=2)
```

**Memory and speed.** Q4_0 is 7.1x smaller in memory, MXFP4 7.5x and ternary weights 16x. Turning these memory gains into speed needs GPU kernels. torchao's FP8, NVFP4 and MX paths refuse CPU, and its GPTQ prototype is CUDA-only. **NNx should use those kernels, not write its own.**

### Generative, self-supervised, scientific and reliability methods: the Objective API is enough, but there is no library of ready-made objectives

| # | Method | Today | After | NNx / raw step | Learning result |
|---|---|---|---|---|---|
| 1 | Flow matching with OT coupling, x-prediction and CFG ([torchcfm](https://pypi.org/project/torchcfm/)) | B | A with P-FLOW | 2.43 / 2.23 ms (1.09x) | MMD² < 0.01 |
| 2 | MeanFlow ([2505.13447](https://arxiv.org/abs/2505.13447)) | B | A | 7.08 / 6.36 (1.11x) | Gradients match the core |
| 3 | Drifting Models ([NeurIPS 2026 oral](https://neurips.cc/virtual/2026/oral/154241)) | B | A | 37.30 / 43.00 (0.87x) | Near-floor mode distance |
| 4 | REPA ([REPA-E](https://arxiv.org/abs/2504.10483v2)) | C | B with P-DIFF-COND | 27.29 / 25.66 (1.06x) | Gain within single-seed noise |
| 5 | Masked diffusion LM ([LLaDA](https://github.com/ML-GSAI/LLaDA)) | B− | A with P-TFM-OPTS T1–T3 | 14.30 / 14.58 (0.98x) | Perfect infilling |
| 6 | LeJEPA / SIGReg ([2511.08544](https://arxiv.org/abs/2511.08544)) | B | A with P-SSL-LOSSES | 81.43 / 81.16 (1.00x) | Probe 0.923 vs 0.912 raw pixels, 0.909 SimCLR |
| 7 | DINOv2 / DINOv3 losses ([2508.10104](https://arxiv.org/abs/2508.10104)) | B losses; C full recipe | B+ with P-EMA | 31.94 / 30.30 (1.05x) | Teacher drifts to near-uniform at toy scale |
| 8 | SigLIP ([SigLIP 2](https://arxiv.org/abs/2502.14786)) | B | A | 1.134 / 0.791 (1.43x) | — |
| 9 | V-JEPA 2 ([2506.09985](https://arxiv.org/abs/2506.09985)) | B objective; C video architecture | B | 18.82 / 19.73 (0.95x) | — |
| 10 | GraphGPS + EGNN ([GraphGPS](https://github.com/rampasek/GraphGPS)) | A train; C registry | A with P-GRAPH-ENC | 1.08x objective; 2.31x default step | Accuracy 0.938 vs 0.922 |
| 11 | FNO + PINN ([neuraloperator](https://pypi.org/project/neuraloperator/)) | A; C FNO reload | A with P-OPERATOR | 1.05x | PINN max error 0.0044 vs 0.0101 |
| 12 | Patch quantile forecaster ([Chronos-2](https://arxiv.org/abs/2510.15821)) | A train; B predict | A with P-QUANTILE | 1.05–1.39x | Identical WQL 0.0313 |
| 13 | Prior-data fitted network ([TabPFN](https://pubmed.ncbi.nlm.nih.gov/39780007/)) | A | A | 0.98x | 0.916 vs 0.919 |
| 14 | Deep contrastive RL ([2503.14858](https://arxiv.org/abs/2503.14858)) | A via Trainer; B eval | A with P-TRAINER-EVAL | 1.06x | Identical |
| 15 | Conformal: LAC, APS, RAPS, Mondrian, CRC, CQR ([MAPIE](https://pypi.org/project/mapie/)) | B | A with P-CONFORMAL | Post-hoc, under 1 ms | Coverage 0.901 |
| 16 | TopK sparse autoencoder + transcoder ([2406.04093](https://arxiv.org/abs/2406.04093)) | A train; B capture | A with P-CALIB-CAPTURE + P-SAE | 0.99x | FVU 0.006 = 0.006 |

Sources: [generative A Q1/Q6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>); [generative B §10](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>).

**What fits today.** All sixteen run as `Objective` subclasses, as custom modules using NNx's batch contract, or through `Trainer` with name-scoped optimizers. Every checkable loss matches the reference core on identical draws (|diff| ≤ 6e-8).

The two examples below fully replace research code. MeanFlow needs a forward-mode JVP through the net; the PINN needs second derivatives and its own collocation RNG, which is checkpointed so a resumed run continues the same stream.

```python
# NNx today — MeanFlow (code/gen_a/02_meanflow.py:59-130, condensed; draw() is the objective's checkpointed generator)
class MeanFlowObjective(Objective):
    def __call__(self, ctx):
        model = ctx.model; net = model.net; net.train()
        x = ctx.batch[0].to(model.device)
        e, t, r = (v.to(model.device) for v in self.draw(x))      # logit-normal (t >= r); r = t on 75% of rows
        col = (-1,) + (1,) * (x.dim() - 1)
        z = (1 - t.view(col)) * x + t.view(col) * e
        v = e - x
        fn = lambda z_, t_, r_: net(z_, t_, t_ - r_)
        with guard:                                               # autocast disabled when jvp_fp32=True
            u, du_dt = torch.func.jvp(fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
        u_tgt = (v - (t - r).view(col) * du_dt).detach()
        per_sample = (u - u_tgt).pow(2).flatten(1).sum(1)
        weighted = per_sample / (per_sample.detach() + self.eps).pow(self.power)
        return ObjectiveResult([LossTerm("meanflow", weighted.sum(), x.shape[0])])   # per-sample: accumulation-exact

# NNx today — PINN for u'' = f on [0, 1] with u(0) = u(1) = 0 (code/gen_b/11_fno_pinn.py)
class PINNObjective(Objective):
    def __init__(self, n_col=128, bc_weight=10.0, seed=0):
        super().__init__(); self.n_col, self.bc_weight = n_col, bc_weight
        self.gen = torch.Generator().manual_seed(seed)
    def component_spec(self): return ComponentSpec("gen_b.pinn_collocation_rng", version=1)
    def component_state(self): return {"rng": self.gen.get_state()}
    def load_component_state(self, state, *, version): self.gen.set_state(state["rng"])
    def __call__(self, ctx):
        net = ctx.model.net
        x = torch.rand(self.n_col, 1, generator=self.gen).requires_grad_(True)
        u = net(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
        res = (d2u - F_RHS(x)).pow(2); bc = net(torch.tensor([[0.0], [1.0]])).pow(2)
        return ObjectiveResult(terms=[LossTerm("residual", res.sum(), denominator=self.n_col),
                                      LossTerm("boundary", bc.sum(), denominator=2, weight=self.bc_weight)])
```

**What is missing is a library, not engine capability.** The NNx-today method sections are 2–4x the research core's lines, because the samplers, conditioning, the DiT, the bidirectional LM, every SSL loss and the conformal artifacts are hand-written.

**Correctness traps found while writing the scripts:**

| Trap | Effect | Evidence |
|---|---|---|
| The objective is not part of the run id ([nn_model.py:5183-5186](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/nn_model.py#L5183-L5186)) | Two runs differing only in `objective=` got the same id, and the second overwrote the first; the delivered scripts pass `salt=` as a workaround | [10_objective_run_id.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/10_objective_run_id.out>) |
| An objective with `seed=None` takes one draw from the global RNG | A numeric check disagreed until fixed | Generative A note |
| The engine clears gradients after each window | Gradient checks must call the objective directly | Generative A note |
| Batch-coupled losses (NT-Xent, SigLIP, SIGReg, drifting, KoLeo, OT coupling) cannot accumulate faithfully | A SigLIP 2×64 gradient is 6.3x (relative norm) away from the 128-sample one | [08_siglip.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/08_siglip.out>) |

**Proposed changes for this group:**

| Proposal | Size | What it adds |
|---|---|---|
| P-OBJ-BASE | S | A seeded, checkpointed generator base class for stochastic objectives |
| P-OBJ-SPEC | S–M | Objective identity in the run id, omitted when absent so legacy ids are unchanged |
| P-FLOW | M | Flow-matching objectives with time samplers and OT coupling; `ode_sample` with Euler, Heun and CFG; MeanFlow and Drifting as variants |
| P-DIFF-COND | M–L | Conditional `DiffusionMLP`, a registered DiT, and a REPA objective |
| P-EMA | M | `EMATeacher`, momentum schedules and `EMACallback` |
| P-SSL-LOSSES | S each | SigLIP, LeJEPA/SIGReg, DINO, KoLeo and Gram losses and objectives |
| P-TFM-OPTS T1–T3 | S, M | `causal=False`, an MDLM task and a masked-diffusion sampler |
| P-AMP-PARADIGMS | S–L | Objective forms of the imperative paradigms, a `batch_coupled` flag, compile for objectives, deferred term reads, and GradCache |
| P-CONFORMAL | M + S + S | A conformal artifact, set-size abstention and a conformal risk-control basis |
| P-SPLIT-ROLES | S | Split-role hygiene and verified disjointness |
| P-QUANTILE | M | A pinball loss and `QuantilePrediction` |
| P-GRAPH-ENC | M | `edge_attr`, positional encodings and graph regression |
| P-OPERATOR | M | A registered FNO |
| P-SAE | M | Sparse autoencoders |
| P-FM-ADAPTERS | M | TabPFN and Chronos baselines behind licence-gated extras |

```python
# PROPOSED (P-OBJ-BASE + P-FLOW; P-CONFORMAL + P-SPLIT-ROLES)
model.train(params=NNTrainParams(...), objective=flow_matching_objective(prediction="velocity",
            time_sampler=TimeSampler.uniform(), coupling="ot", seed=0))
xs = ode_sample(model, (2000, 2), steps=20, solver="heun", generator=torch.Generator().manual_seed(3))

cs = fit_conformal_sets(cal.transform(...), y_conf, score="lac", alpha=0.1, input_field="calibrated_probabilities",
                        calibrator_id=cal.id, split_id=plan.split_id("conformal"), test_split_id=plan.split_id("test"),
                        manifest=plan).require()
single = AbstentionPolicy(kind="set_size", threshold=1, labels=LABELS, model_id=MODEL_ID, conformal_id=cs.id, ...)
crc = select_threshold(cp_conf, y_conf, kind="max_probability", risk="joint", risk_ceiling=0.05,
                       basis="conformal_risk_control", ...)
```

**Conformal prediction deserves the earliest place in this group.** It extends NNx's one clear differentiator: the chain from calibration to abstention to typed decisions. Today it works only with hand-written code over NNx artifacts.

### How efficient NNx is across all 52 methods

| Path | NNx / raw CPU step | Fixed cost per `train()` | Dominant cost | Source |
|---|---|---|---|---|
| Objective path, pure losses | 0.87–1.39x; 1.43x for the 1 ms SigLIP toy | 0.05–0.14 s | About 0.3–1.5 ms of constant per-update overhead | Generative A Q6; architecture B §15; generative B §1 |
| Factory optimizers | 1.11–1.26x | — | The optimizer's own step | Architecture B §15 |
| Preference and LoRA methods | 1.01–1.30x (QLoRA 1.57x) | — | Four-forward DPO layout; NF4 dequantisation | Post-training A Q13 |
| Generation inside the step (GRPO, on-policy distillation) | **4.1–5.3x** | — | Batch-1 `generate()` | Post-training A Q13 |
| Default categorical step | **2.3x (GraphGPS) to 13.4x (tiny MLP)** | — | Per-batch scikit-learn metrics | Generative B §1 |
| Whole 36-update toy run | 1.66–2.71x | Run reservation, `run.yaml`, checkpoints | Input/output | Architecture B §15 |
| Post-hoc quantisation, pruning, merging | Equal to raw (for example GPTQ 0.056 vs 0.061 s) | — | The method's own maths | Post-training B Q15 |

**On efficiency, the engine is not the problem.** The problems are the default step's metrics, generation, and code length: NNx-today glue is 1–4x the research core's lines, against 3–15 user lines once the proposals land. On GPU, the objective path should beat NNx's imperative paradigm steps, which refuse bf16 and accumulation ([_step_helpers.py:375-389](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/_step_helpers.py#L375-L389)). It should lose ground to a hand-fused loop through the float mask, refused compile and per-term host syncs. Those GPU statements are inferred, not measured.

## NNx leads on decision integrity and trails on the features users touch every day

### Feature matrix against the frameworks that matter in 2026

Scores: ✅ strong, ◐ partial, ✗ absent. The columns are the most relevant of the frameworks the training-frameworks note scored ([libraries_training_frameworks.md](<../research_notes/NNx research and ecosystem roadmap/libraries_training_frameworks.md>)).

| Dimension | NNx 0.5.0 | Lightning + Fabric | HF Trainer + Accelerate | Keras 3 | TRL | Unsloth | torchtitan |
|---|---|---|---|---|---|---|---|
| Model building | ◐ built-in nets + surgery; no pretrained zoo | ◐ | ✅ | ✅ | ◐ | ✅ | ◐ |
| Loop and callbacks | ◐ 5 hooks, no per-batch; best resume integrity | ✅ 36 hooks | ✅ | ✅ | ✅ | ◐ | ◐ |
| Distributed | ◐ single-node DDP, FP32, default step | ✅ | ✅ ND parallel | ◐ | ✅ | ◐ | ✅ 4D+ |
| Precision and compile | ◐ fp16/bf16; narrow compile | ✅ incl. FP8 | ✅ | ◐ | ✅ | ✅ | ✅ MXFP8/NVFP4 |
| PEFT | ◐ 6 methods; no merge or QLoRA | ✗ | ✅ via PEFT | ◐ | ✅ | ✅ | ✗ |
| Paradigms (SFT/DPO/RL/SSL/diffusion) | ◐ no RL | ◐ | ◐ | ◐ | ✅ | ✅ | ◐ |
| Data pipeline | ◐ replayable splits; no HF datasets or packing | ◐ | ✅ | ◐ | ✅ | ✅ | ◐ |
| Export and runtime | ◐ ONNX + ORT conformance; non-standard GGUF | ◐ | ✅ | ✅ | ◐ | ✅ GGUF | ◐ |
| Quantisation and pruning | ◐ int8 WO, QAT 8da4w, magnitude, 2:4 | ◐ | ✅ | ✅ | ◐ | ✅ | ◐ |
| Tracking and provenance | ✅ content-addressed runs; only TB/W&B loggers | ✅ | ✅ | ◐ | ✅ | ◐ | ◐ |
| HPO | ◐ sequential Optuna | ◐ | ✅ | ◐ | ◐ | ✗ | ✗ |
| Evaluation, calibration, decisions | ✅ unique | ◐ | ◐ | ◐ | ◐ | ✗ | ✗ |
| Docs and developer experience | ◐ thorough, no CLI | ✅ | ✅ | ✅ | ✅ | ✅ | ◐ |
| Ecosystem | ✗ 3 stars | ✅ | ✅ | ✅ | ✅ | ✅ | ◐ |
| Performance | ✗ about 10x loop overhead on tiny CPU models | ◐ | ✅ | ◐ | ◐ | ✅ | ✅ |

**What only NNx has.** No surveyed training framework ships calibration, abstention or provenance as first-class features. NNx has the chain from calibration ([calibration.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/calibration.py)) to abstention ([abstention.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/abstention.py)) to typed decisions, content-addressed run ids with provenance manifests, verified bundles, ONNX export conformance, an explicit matrix of refused feature combinations, and exact global-batch DDP with agreed failures ([distributed.py:8-31](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/distributed.py#L8-L31)).

In the wheels inspected, the only "calibrat" hit was Keras's quantisation calibration ([training-frameworks note](<../research_notes/NNx research and ecosystem roadmap/libraries_training_frameworks.md>)).

**What users of other frameworks rely on that NNx lacks:** per-step callbacks, loggers beyond TensorBoard and W&B, multi-node training, FP8, activation checkpointing, a config file and CLI, a pretrained hub, recipes, EMA/SWA, and a batch-size finder. These are table stakes. **The differentiators only matter to users who are not first blocked by these basics.**

### The ecosystem churns, so integrate with durable formats and torch-native APIs

Several frameworks have stopped or slowed:

| Status | Frameworks |
|---|---|
| Archived | Composer and llm-foundry ([Composer](https://github.com/mosaicml/composer)) |
| Unmaintained | torchtune (last release 0.6.1, April 2025) |
| Maintenance only | skorch |
| Slowing | NeMo (pivoted to speech), LitGPT |

Meanwhile, TRL reached 1.0 in March 2026 and stood at 1.19.0 by November ([TRL v1](https://huggingface.co/blog/trl-v1)). Unsloth shipped 117 releases in 2026 ([Unsloth](https://github.com/unslothai/unsloth)).

**Integrate with durable targets, not fast-moving trainers.** Those are the HF checkpoint format, torch-native subsystems (torchao, `torch.export`, `fully_shard`) and the two long-lived launch layers, Accelerate and Fabric. One NNx exporter to the HF checkpoint format reaches about eight runtimes and tools at once: vLLM, SGLang, TensorRT-LLM, MLX-LM, lm-eval, TransformerLens, nnsight, optimum-executorch, and llama.cpp's converter ([specialised-infra note §1](<../research_notes/NNx research and ecosystem roadmap/libraries_specialized_infra.md>)).

| Area | Integrate (thin, optional, lazily imported) | Build into NNx (small, high fit) | Ignore or defer |
|---|---|---|---|
| Export and runtimes | HF-Llama checkpoint export; stock `llama` GGUF; extend ORT executed parity; thin `.pt2`/AOTInductor; ExecuTorch adapter | — | TensorRT direct, OpenVINO, Core ML |
| Quantisation | torchao, deeper via `QATConfig`; llm-compressor through the format | GPTQ / AWQ / Wanda cores (P-QUANT-REGISTRY) | bitsandbytes (defer); HQQ, quanto, GPTQModel |
| Tracking | MLflow adapter ([PyPI](https://pypi.org/project/mlflow/)); richer W&B; TB as a shared sink; Trackio through the W&B API ([blog](https://huggingface.co/blog/trackio)) | Logger protocol | Aim, ClearML; DVC as a docs recipe |
| HPO | Optuna, kept and made multi-worker | — | Ray Tune, Ax, SMAC |
| Models and data | PyG (tighter); HF Hub (richer); HF datasets (thin adapter); timm (docs) | — | DGL, diffusers, WebDataset, Mosaic streaming, Lance, Ray Data, torchdata |
| Evaluation and interpretability | lm-eval adapter ([PyPI](https://pypi.org/project/lm-eval/)); Captum (keep); TransformerLens through the format; nnsight (docs) | Conformal (MAPIE / TorchCP / crepes semantics); netcal-style vector/matrix scaling and adaptive ECE | torchmetrics, SAELens |

### Three docs claims are wrong, and NNx's GGUF output is closer to stock llama.cpp than its docs say

| Doc claim | What is actually true |
|---|---|
| NNx refuses a `llama` GGUF label because `TransformerNN` uses "an interleaved RoPE layout, while stock LLaMA loaders expect the LLaMA split-half convention" ([docs/gguf.md:156-161](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/gguf.md#L156-L161)) | That holds for HF transformers. llama.cpp's `LLM_ARCH_LLAMA` uses `LLAMA_ROPE_TYPE_NORM`, "operating on pairs of consecutive head values", which is exactly NNx's layout ([transformer_layers.py:116-137](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/net/transformer_layers.py#L116-L137); [llama-cpp-python 0.3.38 vendored source](https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz)) |
| NNx safetensors are readable by vLLM ([docs/hub.md:5-7](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/hub.md#L5-L7)) | NNx's `config.json` has no `architectures` field, so no vLLM registry key can match it ([vLLM 0.34.0 registry](https://files.pythonhosted.org/packages/92/21/6e0b077dc4a0b28f5a8ce8bb352a38d7196650d681fd4faa87f8dc622eff/vllm-0.34.0.tar.gz); [vLLM transformers backend](https://vllm.ai/blog/transformers-backend/)) |
| ONNX export defaults (implicit) | NNx defaults `to_onnx(dynamo=False)` ([nn_model.py:4344](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/nn_model.py#L4344)), but PyTorch 2.9 made the dynamo exporter the default ([PyTorch 2.9.0 notes](https://newreleases.io/project/pypi/torch/release/2.9.0)). NNx claims executed ONNX parity only for a 4-8-2 `FeedFwdNN` ([export_conformance.py:32-41](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/export_conformance.py#L32-L41)) |

**Consequence for GGUF.** NNx's GGUF uses the custom architecture `nnx_transformer`, which stock llama.cpp, Ollama and LM Studio cannot run ([writer.py:142](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/interop/gguf/writer.py#L142)). As marketed, that is a liability. **Writing the stock `llama` architecture looks feasible.** The block family already matches (RMSNorm, RoPE, SwiGLU, tied embeddings, KV cache). This is unverified until a parity test runs.

**Consequence for vLLM.** An HF-Llama exporter needs the inverse permutation, from consecutive pairs to HF's rotate-half layout, and needs to write `"architectures": ["LlamaForCausalLM"]`.

### The name clash is a real discoverability cost

"Flax NNX" is Google's current Flax API for JAX ([google/flax](https://github.com/google/flax)). The PyPI package `nnx` 0.0.8 still occupies both the name and the top-level `import nnx` ([PyPI nnx](https://pypi.org/project/nnx/0.0.8/)). A web search for "nnx neural network library python" returned only Flax results, and NNx's README and docs never mention Flax ([training-frameworks note](<../research_notes/NNx research and ecosystem roadmap/libraries_training_frameworks.md>)).

The import collision itself is narrow: both packages can be installed together only on Python 3.11. The documentation confusion is broad, especially for AI-assisted coding, which will suggest `nnx.Module` and `nnx.Rngs`.

**Recommendation:** add a disambiguation note now, and decide on a rename before 1.0. Whether a rename is worth its cost depends on adoption data this research could not obtain.

## Other languages should consume NNx's saved artifacts, not reimplement NNx

### NNx has no Python-bound hot loop that a native rewrite would fix

The language note timed every path that might be Python-bound ([multi_language_feasibility.md Q1](<../research_notes/NNx research and ecosystem roadmap/multi_language_feasibility.md>)).

| Path | Measured | Where the time goes | Native rewrite would help? |
|---|---|---|---|
| `model_fingerprint`, 269 MB | 180 ms | Raw `hashlib.sha256` is also 180 ms | No (about 0% Python overhead) |
| Bundle safetensors save / load, 269 MB | 289 / 149 ms | Rust `safetensors` is 300 / 149 ms | No (parity) |
| `write_gguf` F16, 25.2M parameters | 152 ms | Cast and write with fsync is 105 ms | No |
| `fit_temperature`, N = 200k | 513–666 ms | Mostly NumPy reductions | No |
| `read_records`, 50k decision records | 1.94–2.40 s | `Record.__post_init__` validation about 65%, JSON decode about 25% | Marginally (see the prototype below) |
| `generate` with KV cache, 128 tokens | 290 ms | About 30% outside the forward pass; the causal mask is 12.9% of aten CPU | No; it is a Python design fix |
| Default training step, tiny MLP | 7.18 vs 0.64 ms raw | About 89% in scikit-learn metrics | No; NumPy confusion counts are **167x faster** (5,512 vs 33 µs per batch) |

### The Rust prototype works, but gains less than a one-line GC change

**What was built.** A PyO3 0.30 abi3 extension of about 270 lines of Rust. It built in 58 s and reproduced CPython's float `repr` with 0 mismatches over 1,000,000 values. It also reproduced the history journal's SHA-256 chain byte for byte over 100k rows ([multi_language_feasibility.md Q2](<../research_notes/NNx research and ecosystem roadmap/multi_language_feasibility.md>)).

| Benchmark | Python | Rust | Speedup |
|---|---|---|---|
| History-journal encoding + SHA-256 chain, 100k rows | 794 ms | 378 ms | 2.1x |
| Strict JSONL parse | 1,183–1,327 ms | 426–457 ms | 2.6–3.1x |
| End-to-end `read_records`, GC on | 2,300 ms | 2,916–3,008 ms | **0.8x (slower)** |
| End-to-end `read_records`, GC off | 1,611 ms | 1,171 ms | **1.38x** |
| Pure Python with `gc.disable` vs GC on | 2,300 ms | — | **1.43x** |

Validation, not parsing, sets the floor: `Record.from_state` alone took 2,162 ms. The prototype also showed **silent data-change hazards** that would break NNx's digest guarantees:

| Input | Python | Default serde_json |
|---|---|---|
| A lone surrogate | Accepted | Rejected |
| `123456789012345678901234567890` | Exact integer | Silently becomes a float |
| A malformed record | `BenchmarkError` | `ValueError` |

**Why this differs from the famous Rust wins.** pydantic-core, tokenizers, safetensors and polars won because the whole hot loop moved into Rust ([pydantic v2](https://docs.pydantic.dev/2.0/blog/pydantic-v2); [multi_language_feasibility.md Q2](<../research_notes/NNx research and ecosystem roadmap/multi_language_feasibility.md>)). Python core developers are open to Rust in CPython itself, but that is a separate question from NNx's hot paths ([PSF language summit](https://pyfound.blogspot.com/2025/06/python-language-summit-2025-what-do-core-developers-want-from-rust.html)). NNx's hot loops are already in PyTorch, NumPy and hashlib, or are Python design costs that a rewrite would preserve.

**What a compiled component would cost.** NNx ships one reproducible pure-Python wheel from a Linux-only CI matrix. A compiled component would multiply release artifacts by about 6–10x, force new platform lanes (Windows, aarch64, musl, free-threaded), complicate the reproducible-build check and add a Rust toolchain to contributor setup ([multi_language_feasibility.md Q6](<../research_notes/NNx research and ecosystem roadmap/multi_language_feasibility.md>)).

### Verdict by meaning and by language

| Meaning | Verdict | Languages, in order | Form |
|---|---|---|---|
| (1) Native internals | **Not now**; only if a profiled real workload shows a Python-bound NNx path above about 20% of wall time after the Python fixes | Rust (PyO3 abi3 via maturin) over C++; not Mojo until its Python interop matures ([Mojo 1.0](https://modular.com/blog/modular-26-5-mojo-1-0-is-here)) | Optional `nnx-native` accelerator. Pure Python stays the source of truth, with automatic fallback and byte-exact differential fuzzing in CI |
| (2) Artifact consumers | **Yes**, as specs, conformance profiles and small readers | `.pt2`/AOTInductor and ONNX first ([ExecuTorch 1.0](https://pytorch.org/blog/introducing-executorch-1-0/); TorchScript is deprecated, [docs](https://docs.pytorch.org/docs/2.9/jit.html)); then TypeScript ([transformers.js v4](https://huggingface.co/blog/transformersjs-v4)); then Rust; C++, C# and Java through ONNX Runtime and `.pt2` only | Versioned JSON Schemas with golden vectors for bundles, calibrators, abstention policies and decision records; about 500-line readers in separate packages, built when demand appears |
| (3) Full ports | **Never** at NNx's size; no demand evidence found | None | — (Swift for TensorFlow is the cautionary precedent, [archive](https://github.com/tensorflow/swift)) |

**Why meaning (2) is cheap.** Bundles are already `bundle.json` + `state.json` + safetensors, readable "without unpickling anything". Abstention policies are pure functions over probabilities with precise tie-breaking. Calibrators are canonical-JSON artifacts with `sha256:` digests ([bundles.py:1-50](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/bundles.py#L1-L50); [abstention.py:1-30](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/abstention.py#L1-L30)).

**Why TypeScript before Rust.** In the Stack Overflow 2026 survey, JavaScript is the most used language and Python leads AI-assisted development ([Stack Overflow blog](https://stackoverflow.blog/2026/10/06/the-results-of-the-2026-developer-survey-are-here/)). Browser and Node inference, through ONNX Runtime Web or transformers.js, is the most plausible non-Python place to apply a calibrator and abstention policy to logits.

**Phased plan:**

| Phase | Scope | Duration |
|---|---|---|
| 0 | The Python hot-spot fixes in the next section | 1–2 weeks |
| 1 | `.pt2` export and executed ONNX parity for `TransformerNN` and `ConvNN` | 2–4 weeks |
| 2 | JSON Schemas and golden vectors | 2–3 weeks |
| 3 | TypeScript, then Rust readers, only on demand | — |

These durations are estimates from the language note, not measured.

## The fastest speedups are self-inflicted Python costs, not new languages or new parallelism

### Measured hot spots

| Hot spot (NNx code) | Measured | Fix | Measured or cited gain |
|---|---|---|---|
| Per-batch scikit-learn metrics in the default step ([_metrics.py:145-161](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/_metrics.py#L145-L161)) | Tiny MLP: 5.8 ms vs 0.64–0.72 ms raw (8–9.5x); 87–89% is scikit-learn | NNx's existing bounded `_CategoricalCounts` when no `extra_metrics`; epoch-level macro metrics | **5.70 → 1.33 ms (4.3x)**; stubbed record 0.96 ms |
| Float causal mask to SDPA ([transformer_layers.py:198-208](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/net/transformer_layers.py#L198-L208)) | T=1024 forward + backward, CPU: 168.8 vs 111.1 ms; identical outputs | `is_causal=(t == kv_len)`; no mask for 1-token decode | **1.52x on CPU**; on CUDA, makes Flash eligible (FA3 is 1.5–2.0x over FA2, [arXiv 2407.08608](https://arxiv.org/abs/2407.08608)) |
| Adam step without `fused=` ([enum/optims.py:121-164](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/enum/optims.py#L121-L164)) | 0.82M parameters: 2,037 µs; `foreach` 2,220 µs | `fused=True` where eligible, recorded in metadata, not the run id | **821 µs (2.5x)** |
| Compile wrapper ([compilation.py:14-21](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/compilation.py#L14-L21)) | +139 µs per call; FP32 and default step only; refused for objectives | Drop the per-call snapshot after the first proven step; allow bf16 and objectives; regional `block.compile()` | NNx 1.17x vs raw 1.22x on a CPU transformer; regional compile cut cold start from 29.71 s to 1.75 s ([recipe](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html)) |
| Cached generation | 535 tok/s (1.87 ms per token); mask rebuilt per layer per token (800 `triu` for 200 tokens); `torch.cat` cache growth | Preallocated static cache, no decode mask, batched prompts, on-device sampling | Batched sampling 6.4x (8 samples), about 17x tokens/s (32); static cache + compile up to 4x ([HF guide](https://huggingface.co/docs/transformers/llm_optims)) |
| Host syncs | One `float()` per `LossTerm` per microbatch ([objectives.py:139-151](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/objectives.py#L139-L151)); the NaN guard syncs before backward | Accumulate on device; read once per window | Prerequisite for CUDA graphs ([NVIDIA guide](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/sync-free-code.html)); not measured here |
| `seed=` forces `cudnn.benchmark=False` ([seeding.py:71-76](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/seeding.py#L71-L76)) | Conv autotuning silently off | `determinism="strict"\|"seeded"\|"fast"` | Workload-dependent ([tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)) |
| DataLoader `num_workers=0`, no pinning, blocking `.to()` | — | Expose workers, `pin_memory`, `non_blocking` | Workload-dependent (same guide) |

Sources: [performance_avenues.md §2](<../research_notes/NNx research and ecosystem roadmap/performance_avenues.md>).

**The transformer LM path is already close to raw:** 1.12–1.14x on CPU. **bf16 autocast on CPU was 1.14x slower than fp32 at this size**, so it should stay opt-in on CPU.

### Ranked avenues

| Rank | Avenue | Evidence | Effort | Risk | Who benefits |
|---|---|---|---|---|---|
| 1 | Per-step metrics off the hot path | Measured 4.3x per step | S | Low | Every default-step user |
| 2 | Fused optimizers | Measured 2.5x per Adam step | S | Low–medium (tiny numeric differences) | All |
| 3 | `is_causal` SDPA, mask-free decode | Measured 1.52x on CPU; enables Flash | S | Low | LM users |
| 4 | `foreach` gradient rescale; skip it for one-batch windows | Removes per-parameter launches | S | Low | GPU users |
| 5 | DataLoader defaults; cuDNN autotuner decoupled from `seed=` | Tuning guide | S | Low | GPU users |
| 6 | Train-step benchmark and perf-regression CI (MLP overhead ≤ 1.5x raw) | Would have caught rank 1 | S | Low | Maintainers |
| 7 | Sync-free step | Prerequisite for CUDA graphs | M | Medium (NaN detection delayed) | GPU users |
| 8 | Compile that composes with objectives, bf16 and regional blocks | Measured 1.17–1.22x on CPU | M | Medium | All |
| 9 | Generation fast path; int4 weight-only decode | 6.4–17x batched sampling; torchao int4 1.95x at batch 1 on H100 ([blog](https://pytorch.org/blog/accelerating-llm-inference/)) | M–L | Low–medium | LM users |
| 10 | Activation checkpointing; fused LM loss as an optional kernels extra | Cut Cross-Entropy: loss memory 24 GB → 1 MB ([arXiv 2411.09009](https://arxiv.org/abs/2411.09009)); Liger +20% throughput, −60% memory ([arXiv 2410.10989](https://arxiv.org/abs/2410.10989)) | S–M | Medium (CUDA/Triton only) | Large vocab, bigger models |
| 11 | Cheaper DDP: gather bounded counts not outputs; bf16 + compile + workers under DDP | Removes an O(outputs) all-gather per step | M | Medium (global-record exactness) | 1–8 GPU users |
| 12 | Sequence packing with `varlen_attn` / FlexAttention document masks | Up to 2x throughput, −20% memory ([HF packing blog](https://huggingface.co/blog/packing-with-FA2)); Flex 5.49–8.00x for sliding-window variants ([arXiv 2412.05496](https://arxiv.org/abs/2412.05496)) | M–L | Medium (RoPE positions per document) | LM users |
| 13 | 8-bit optimizer factory recipe | Up to 75% less optimizer memory ([bitsandbytes docs](https://huggingface.co/docs/bitsandbytes/en/optimizers); [arXiv 2110.02861](https://arxiv.org/abs/2110.02861)) | S | Low | Memory-bound fine-tuning |
| 14 | HF-Llama export as a serving handoff | vLLM 2–4x over Orca/FasterTransformer ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | M | Medium (parity tests) | LM serving |
| 15 | FP8 / MXFP8 training via torchao, only after rank 8 | 1.24x on 8×H100 with compile ([NeMo docs](https://docs.nvidia.com/nemo/automodel/latest/development/fp8-training)); 1.22–1.28x at 1,856 B200 ([PyTorch blog](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/)); small GEMMs can lose | M | High at small scale | Large models |

Source: [performance_avenues.md §3–§4](<../research_notes/NNx research and ecosystem roadmap/performance_avenues.md>).

**For small models, ranks 1–6 together remove most of the measured gap. Each is S-sized.** For large models, the same items apply per rank, followed by cheap DDP, a handoff to a sharding framework, activation checkpointing with 8-bit optimizers, optional single-node `fully_shard`, FP8, packing and fused loss. That is the note's ranked list for large models.

### Parallelism: speed up single-node DDP, and hand sharding to other frameworks

**NNx should keep its DDP and make it cheaper, and should not build FSDP2, tensor, context, pipeline or expert parallelism.**

**Why NNx's DDP is worth keeping.** NNx scopes DDP to "one node, FP32, the default train and validation steps" ([distributed.py:71-74](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/distributed.py#L71-L74)). Within that scope it adds value no other framework offers: exact global-batch semantics, agreed failures and a single writer. Its weaknesses are fixable costs: a per-step gather of outputs, FP32 only, no compile and `num_workers=0`.

**Why building sharding would be a mistake.** Large-scale speedups come from stacks designed together. torchtitan reports stacked gains of 12.6–65% across 1D, 2D and 3D parallelism on H100 clusters ([arXiv 2410.06511](https://arxiv.org/abs/2410.06511)). Accelerate composes FSDP2, HSDP, tensor and context parallelism through `ParallelismConfig` ([HF blog](https://huggingface.co/blog/accelerate-nd-parallel)). Fabric offers DDP, FSDP, DeepSpeed ZeRO and a model-parallel strategy ([Fabric docs](https://lightning.ai/docs/fabric/2.4.0/api/strategies.html)). The underlying APIs still move: torchtitan switched its activation checkpointing to `torch_remat` in November 2026 ([devlog](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/)). Rebuilding this inside NNx would mean DTensor-aware content-addressed checkpoints, sharded optimizer state in resume checks, and per-rank provenance. Each touches NNx's strongest guarantees.

**The middle path** is an export and import bridge, so an NNx model can train under Accelerate, Fabric or torchtitan and the result is re-imported with provenance, plus a documented recipe for that bridge. Single-node `fully_shard`, for models that do not fit on one GPU, is worth considering only after bf16 and compile compose with DDP; without them FSDP leaves most of the speed unused. Serving throughput belongs to vLLM and SGLang, reached through the HF-Llama export.

This verdict assumes NNx's documented audience of single-node research and teaching. No user-demand data on multi-GPU use was available.

## Recommendations ranked by value, reach, effort, risk and evidence

### The scoring rubric

| Criterion | Scale | Meaning |
|---|---|---|
| Value | H / M / L | Size of the user-visible gain: speed, correctness, or methods moved from C/B to A |
| Reach | Count or "all" | How many of the 52 methods, or which users, benefit |
| Effort | S / M / L | S ≈ one day or ≤ 300 lines; M ≈ under a week; L > a week, or touches the engine. Estimates from the notes, not from patches |
| Risk | Low / Med / High | Chance of breaking run ids, numerics or back-compat, plus ongoing maintenance load |
| Evidence | Meas / Code / Ext | Measured in this study / read from NNx code / external figures only |

**Tiers:**

| Tier | Rule |
|---|---|
| P0 | Correctness fixes, and S-effort items with measured high value and low risk; do immediately |
| P1 | High value and M effort, or unblocks five or more methods or a whole user segment |
| P2 | Medium value, L effort, or depends on P1 |
| P3 | Gated on demand or on hardware evidence |
| Decline | Negative expected value at NNx's size |

### P0: correctness and measured speed (do now, about 2–3 weeks)

| Item | Dimension | Value | Reach | Effort | Risk | Evidence |
|---|---|---|---|---|---|---|
| QR-3 allowlist topology check; refuse saving live hooks | Correctness | H (stops silent reloads: perplexity 2.395 → 7.02) | All transform users | M | Low–Med | Meas |
| P-OBJ-SPEC: objective identity in the run id | Correctness | H (stops run overwrites) | All objective runs | S–M | Med (omit-when-absent keeps legacy ids) | Meas |
| P-FAST-RECORD: bounded counts by default; epoch-level macro metrics | Performance | H (4.3x step) | All categorical default steps | S | Low | Meas |
| `is_causal` SDPA and mask-free decode | Performance | H (1.52x CPU; Flash on CUDA) | All LM and generation | S | Low | Meas + Ext |
| `fused=True` optimizers where eligible | Performance | M–H (2.5x step) | All | S | Low–Med | Meas |
| `foreach` rescale; DataLoader defaults; `determinism=` | Performance | M | GPU users | S | Low | Code + Ext |
| Train-step benchmark and perf-regression CI | Performance | M | Maintainers | S | Low | Meas |
| P-STEP-HOOKS: `on_batch_end`; `on_optimizer_update` on every path | Library parity, research | H | MoE aux-free, QK-clip, EMA; framework parity rank 1 | S–M | Low | Code |
| P-NAMED-PARAMS, P-OPT-MODE, P-SCHED (WSD and CONSTANT), P-Z-LOSS, P-TRAINER-EVAL | Research | H | Muon, Schedule-Free, WSD, z-loss, deep contrastive RL: B → A | S each | Low | Meas |
| Docs fixes: GGUF RoPE rationale, Hub vLLM claim, ONNX `dynamo` default warning, stale `docs/comparison.md`, Flax NNX disambiguation | Ecosystem | M | All new users | S | Low | Code + Ext |
| P-CKPT-ALIAS (fixed per-run checkpoint cost) and P-VERBOSE (silence `train()`) | Hygiene | L–M | All | S | Low | Meas |

### P1: generation, standard export and an objective library (next one to two months)

| Item | Dimension | Value | Reach | Effort | Risk | Evidence |
|---|---|---|---|---|---|---|
| P-GEN: batched, seeded `sample()` / `generate_ids` with log-probs; padded cache; static-cache fast path | Research, performance | H (6.4–17x sampling; GRPO 5.3x → about 1.3x, inferred) | 11 methods: the 6 "A−" generate grades, GRPO, its variants, on-policy distillation, test-time scaling, speculative decoding | L | Med | Meas |
| HF-Llama checkpoint export + stock `llama` GGUF with a parity profile | Library, ecosystem | H | About 8 runtimes and tools | M | Med | Code + Ext |
| P-TFM-OPTS T1 plus GQA, `qk_norm`, gate, `norm`, residual and mixer protocol | Research | H | About 10 methods | S + M | Low (defaults keep run ids) | Meas |
| P-PREF-LOSS (`dpo_objective`, `kto_objective`, public log-probs) and P-LORA-OPS (merge, PiSSA, NF4 recipe op) | Research, library | H | 5 methods; framework parity rank 4 | M each | Low | Meas |
| P-OBJ-BASE + P-FLOW + P-SSL-LOSSES S1/S2 + P-EMA | Research | H | 7 generative/SSL methods; EMA is framework parity rank 3 | S–M | Low | Meas |
| P-CALIB-CAPTURE + QR-1/QR-2 + QR-4 + QR-8 | Research, library | H | 6 efficiency methods, sparse autoencoders, GGUF Q4_0 | M–L | Med | Meas |
| P-CONFORMAL + P-SPLIT-ROLES + vector/matrix scaling | Differentiator | H | Every calibration and abstention user | M + S + S | Low | Meas |
| Logger protocol + MLflow/CSV | Library | H | All tracking users | S | Low | Ext |
| Compile that composes + sync-free step (P-AMP A4/A5) | Performance | M–H | All objective runs | M | Med | Meas + Ext |
| Cheaper DDP: bounded gathers; bf16, compile and workers under DDP | Parallelism | M–H | 1–8 GPU users | M | Med | Code |
| `.pt2`/AOTInductor export and executed ONNX parity for `TransformerNN` and `ConvNN` | Languages | M | C++, C#, Java, JS consumers | M | Low–Med | Code + Ext |

### P2: depth after the platform is fixed

| Item | Dimension | Value | Effort | Depends on |
|---|---|---|---|---|
| P-RL: `grpo_objective`, `onpolicy_distill_objective`, `RepeatSampler` | Research | H | M | P-GEN |
| P-STATE-CACHE + P-SSM-LAYER (+ optional fla / `mamba_ssm` kernels) | Research | M–H | L | P-TFM-OPTS |
| P-MUON + P-ATTN-STATS + QKClip; P-MUP | Research | M | M | P-NAMED-PARAMS |
| P-QUANTILE, P-GRAPH-ENC, P-OPERATOR, P-SAE, P-RESMLP, P-CRL-OBJ, P-FM-ADAPTERS | Research | M | S–M each | P-CALIB-CAPTURE (for P-SAE) |
| P-PRUNE-REGISTRY, P-MERGE, P-SPEC | Research | M | M each | QR-2; P-GEN (for P-SPEC) |
| P-DIFF-COND (DiT, CFG) + REPA; DINO and V-JEPA objectives | Research | M | M–L | P-EMA, P-FLOW |
| QR-5 `rotate()`, QR-6 BitNet, QR-7 migration to torchao `QATConfig` | Research, library | M | M each | QR-2/QR-3 |
| JSON Schemas + golden vectors (language Phase 2) | Languages | M | M | — |
| Config file + CLI (`nnx fit/validate/resume/export`) | Library | M–H | M | — |
| HF datasets adapter + sequence packing with `varlen_attn` / Flex masks | Library, performance | M–H | M–L | — |
| Activation checkpointing, 8-bit optimizer recipe, int4 weight-only decode, batch-size finder / MFU monitor | Performance | M | S–M | — |
| Accelerate / Fabric / torchtitan handoff that preserves provenance | Parallelism | M | M | Cheaper DDP |

### P3: gated on demand or on hardware evidence

| Item | Gate |
|---|---|
| TypeScript, then Rust artifact readers (about 500 lines each, separate packages) | User requests for non-Python consumption |
| Single-node `fully_shard` | bf16 + compile already work under DDP; users with models that do not fit one GPU |
| FP8 / MXFP8 training | Compile composes; GPU benchmarks show a gain at NNx-relevant sizes |
| P-KV-QUANT (KIVI), QR-9 low-precision formats, EAGLE-3 draft heads | P-GEN and P-STATE-CACHE shipped; a CUDA kernel source chosen |
| Fused LM loss (Cut Cross-Entropy / Liger) as a `[kernels]` extra | Large-vocabulary users on CUDA |
| P-AMP A3 GradCache for exact contrastive accumulation | Contrastive users on small GPUs |
| First-class GDN/KDA and DSA with kernels | P-STATE-CACHE; GPU throughput evidence |
| Rust `nnx-native` accelerator | A profiled Python-bound path above about 20% of wall time after P0 |

### Decline

| Item | Reason |
|---|---|
| Full ports of NNx to other languages | Not viable at NNx's size; no demand evidence |
| In-house tensor, context, pipeline or expert parallelism, or multi-node sharding | Delegate to Accelerate, Fabric or torchtitan |
| Mojo now | Python interop not mature enough |
| NNx-owned CUDA kernels, including fused dequantise-attention | Use torchao and kernel libraries |
| Production RLHF with asynchronous remote rollouts | NNx's own docs scope it out; delegate to TRL and vLLM |
| diffusers-scale diffusion pipelines | Out of NNx's scope |
| Direct TensorRT, OpenVINO and Core ML adapters | Reached through ONNX and the HF checkpoint instead |

### Sequencing

The tiers are ordered so each one makes the next cheaper. **P0 comes first** because it stops silent errors and makes measurements trustworthy; perf CI and the objective run id must exist before larger work starts. **P-GEN comes next** because it gates 11 methods and every RL item. **HF-Llama export and the P-TFM-OPTS flags run in parallel with P-GEN**, since they touch the same `TransformerNN` surface and together make NNx-trained LMs runnable in standard serving stacks. **The objective library** (P-PREF-LOSS, P-FLOW, P-SSL-LOSSES, P-EMA, P-CONFORMAL) follows; it is mostly independent S/M work that can be parallelised across contributors. **Language and parallelism work sits behind the P1 export and DDP items** so it does not compete with them for maintainer time.

The main uncertainty in this ordering is GPU behaviour, which was never measured. The first GPU benchmark run should confirm or reorder the attention-mask, host-sync and compile items before any FP8 or sharding work is considered.

## Conclusion

NNx's engine does not need redesign. Its `Objective` contract is a better host for 2025–2026 research than its own paradigm modules: one class with explicit `LossTerm` denominators gives exact accumulation, bf16 and resumable component state for RL, flow, self-supervised, physics and preference losses alike. The gaps are at the edges, where NNx assumed a single prompt, a closed set of modules and a per-batch metric record. **A small set of cross-cutting changes outweighs any single method port:** batched token-level generation, an allowlist topology check with an open transform registry, objective identity in the run id, per-step hooks, and named optimizer groups. Together they move most of the 52 methods to grade A.

NNx's strategic position is narrow but real. Calibration, abstention, typed decisions and integrity-first provenance appear in no surveyed framework. They become persuasive only when basic workflows (callbacks, loggers, standard LLM export, reasonable step speed) stop blocking users, and when the same guarantees reach other languages as specs rather than ports. NNx's speed problem is largely self-inflicted and measurable, so it is also the cheapest problem to fix, and fixing it first gives a trustworthy baseline for every later decision about kernels, sharding or native code.

## Appendix: NNx code for every method

Every method in this report has a runnable NNx script and the verbatim output of its run under `../research_notes/NNx research and ecosystem roadmap/code/<group>/`. Each script runs standalone with `PYTHONPATH=<nnx-develop>/src`. The generative-group scripts (`gen_a`) load their research reference cores at run time from a scratch folder outside this directory, so their NNx sections run as is but the reference comparison needs that core. Rows use the same numbering as the per-group tables above; where one script covers several named methods, the row says so. Grades are "today → after proposals", with train / generate split where the body tables split them.

### Attention and mixture-of-experts architectures

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 1 | Gated attention | [01_gated_attention.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/01_gated_attention.py>) | [01_gated_attention.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/01_gated_attention.out>) | registered model + native `TransformerNN` block swap + `CausalLMTask` training + reload + cached generation | A / A− → A | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 2 | Gated DeltaNet / KDA | [02_gated_deltanet.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/02_gated_deltanet.py>) | [02_gated_deltanet.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/02_gated_deltanet.out>) | GDN and KDA hybrid models + training + reload + recurrent-state decode (one script covers both) | A / C → B | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 3 | MLA | [03_mla.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/03_mla.py>) | [03_mla.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/03_mla.out>) | MLA model + training + native expanded-K/V cache + latent-cache decode | A / A− (latent cache C) → B | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 4 | DSA | [04_dsa.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/04_dsa.py>) | [04_dsa.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/04_dsa.out>) | lightning indexer + top-k sparse attention + three chained phase runs + generation | A / C → B | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 5 | DeepSeekMoE with aux-loss-free balancing | [05_moe_auxfree.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/05_moe_auxfree.py>) | [05_moe_auxfree.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/05_moe_auxfree.out>) | MoE FFN + bias-balancing callback + training + generation | A / A− → A | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 6 | Multi-token prediction | [06_mtp.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/06_mtp.py>) | [06_mtp.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/06_mtp.out>) | MTP heads + multi-term objective + training + main-head generation | A / A− → A | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 7 | mHC | [07_mhc.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/07_mhc.py>) | [07_mhc.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/07_mhc.out>) | hyper-connection residual streams + training + generation through NNx's cache protocol | A / A− → A | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |
| 8 | Block Attention Residuals | [08_attnres.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/08_attnres.py>) | [08_attnres.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/08_attnres.out>) | block attention-residual model + training + generation | A / A− → A | [architecture A §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) (per-method change lists) and the script's `[PROPOSED]` section |

### Other architecture and optimizer methods

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 9 | Mamba-2 SSD / Mamba-3 | [09_mamba2.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/09_mamba2.py>) | [09_mamba2.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/09_mamba2.out>) | SSD mixer LM + training + parity twin | A / C → B | [architecture B §2](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 10 | DyT / Derf | [10_dyt.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/10_dyt.py>) | [10_dyt.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/10_dyt.out>) | DyT/Derf norms in the LM and NNx's ViT + training + parity twin | A / A → A | [architecture B §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 11 | Differential attention | [11_diff_attention.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/11_diff_attention.py>) | [11_diff_attention.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/11_diff_attention.out>) | differential-attention LM + training + parity twin | A / C → B | [architecture B §4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 12 | Stability bundle + z-loss | [12_attention_stability.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/12_attention_stability.py>) | [12_attention_stability.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/12_attention_stability.out>) | QK-norm, soft-cap, sinks, value-residual LM + z-loss objective + training | A / C → A | [architecture B §5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 13 | Titans memory | [13_titans_memory.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/13_titans_memory.py>) | [13_titans_memory.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/13_titans_memory.out>) | neural-memory module with test-time learning + training + parity twin | A / B → B | [architecture B §6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 14 | Muon with QK-clip | [14_muon.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/14_muon.py>) | [14_muon.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/14_muon.out>) | Muon factory + name-routed groups via `NNModel.train` and `Trainer` + QK-clip callback | A (Trainer) / B → A | [architecture B §7](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 15 | SOAP | [15_soap.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/15_soap.py>) | [15_soap.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/15_soap.out>) | SOAP factory + training + resume + `Trainer` run | A → A | [architecture B §8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 16 | Schedule-Free AdamW | [16_schedule_free.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/16_schedule_free.py>) | [16_schedule_free.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/16_schedule_free.out>) | Schedule-Free factory + optimizer-mode callback + training + evaluation | B → A | [architecture B §9](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 17 | AdEMAMix | [17_ademamix.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/17_ademamix.py>) | [17_ademamix.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/17_ademamix.out>) | AdEMAMix factory + training + parity twin | A → A | [architecture B §10](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |
| 18 | WSD + muP / CompleteP | [18_wsd_mup.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/18_wsd_mup.py>) | [18_wsd_mup.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/18_wsd_mup.out>) | WSD schedule pre-hook + muP per-group learning rates + training | B → A | [architecture B §11](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>); change lists in §14 |

### Post-training

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 1 | GRPO | [01_grpo.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/01_grpo.py>) | [01_grpo.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/01_grpo.out>) | SFT start + rollout + reward + group advantages + clipped loss with k3 KL + frozen reference + training | C → B (P-GEN) → A (P-RL) | [post-training A Q1](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 2 | DAPO, Dr. GRPO, GSPO, CISPO | [02_grpo_variants.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/02_grpo_variants.py>) | [02_grpo_variants.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/02_grpo_variants.out>) | all four variants as switches of one GRPO objective with μ=2 rollout reuse + training (one script covers all four) | B → A | [post-training A Q2](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 3 | DPO family | [03_dpo_family.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/03_dpo_family.py>) | [03_dpo_family.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/03_dpo_family.out>) | DPO, cDPO, rDPO, IPO, hinge, length-normalised and RPO losses via step factory and objective + training | B → A | [post-training A Q3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 4 | SimPO and ORPO | [04_simpo_orpo.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/04_simpo_orpo.py>) | [04_simpo_orpo.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/04_simpo_orpo.out>) | reference-free preference objectives + training | B → A | [post-training A Q4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 5 | KTO | [05_kto.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/05_kto.py>) | [05_kto.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/05_kto.out>) | unpaired-feedback objective + training | B → A | [post-training A Q5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 6 | On-policy distillation | [06_onpolicy_distill.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/06_onpolicy_distill.py>) | [06_onpolicy_distill.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/06_onpolicy_distill.out>) | student rollouts + teacher reverse-KL objective + training | C → B (P-GEN) → A | [post-training A Q6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 7 | LoRA upgrades | [07_lora_upgrades.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/07_lora_upgrades.py>) | [07_lora_upgrades.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/07_lora_upgrades.out>) | rsLoRA, PiSSA, LoRA+, DoRA, merge/unmerge/disable + LoRA-DPO with adapter-disabled reference + training | A / B → A | [post-training A Q7](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |
| 8 | QLoRA with an NF4 base | [08_qlora_nf4.py](<../research_notes/NNx research and ecosystem roadmap/code/post_a/08_qlora_nf4.py>) | [08_qlora_nf4.out](<../research_notes/NNx research and ecosystem roadmap/code/post_a/08_qlora_nf4.out>) | NF4 frozen base + LoRA training + save/reload | B → A | [post-training A Q8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_a.md>) (c); change lists in Q12 |

### Model-efficiency methods

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 9 | GPTQ | [09_gptq.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/09_gptq.py>) | [09_gptq.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/09_gptq.out>) | calibration capture + GPTQ int4 + evaluation + save/reload/GGUF | B → A | [post-training B Q4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 10 | AWQ | [10_awq.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/10_awq.py>) | [10_awq.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/10_awq.out>) | activation capture + scale search and folding + quantisation + evaluation + reload | B− → A− | [post-training B Q5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 11 | QuaRot / SpinQuant | [11_rotation.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/11_rotation.py>) | [11_rotation.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/11_rotation.out>) | residual rotation + online Hadamard + evaluation + reload | C+ → B+ | [post-training B Q6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 12 | BitNet b1.58 | [12_bitnet.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/12_bitnet.py>) | [12_bitnet.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/12_bitnet.out>) | BitLinear swap + quantisation-aware training + reload workaround | C → A− | [post-training B Q7](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 13 | FP8 / MXFP4 / NVFP4 | [13_lowprec_formats.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/13_lowprec_formats.py>) | [13_lowprec_formats.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/13_lowprec_formats.out>) | weight and activation fake-quant of every block Linear + perplexity/KL + gguf-py and torchao cross-checks + persistence | B → B+ | [post-training B Q8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 14 | Wanda + SparseGPT + N:M | [14_wanda.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/14_wanda.py>) | [14_wanda.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/14_wanda.out>) | capture + Wanda/SparseGPT/N:M pruning + masked fine-tune + reload | B → A− | [post-training B Q9](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 15 | Merging: task arithmetic, TIES, DARE | [15_merge.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/15_merge.py>) | [15_merge.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/15_merge.out>) | base LM + three NNx fine-tunes + state-dict merges + rebuilt NNx model + save/reload | A− → A | [post-training B Q10](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 16 | Speculative decoding, EAGLE-3 | [16_specdec.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/16_specdec.py>) | [16_specdec.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/16_specdec.out>) | draft model + draft-and-verify decoding + throughput | B → A− (EAGLE-3: C) | [post-training B Q11](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 17 | Test-time scaling | [17_tts.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/17_tts.py>) | [17_tts.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/17_tts.out>) | self-consistency, best-of-N and budget forcing via `generate` + a batched sampler over `forward_with_cache` | A− → A | [post-training B Q12](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |
| 18 | KIVI KV-cache quantisation | [18_kivi.py](<../research_notes/NNx research and ecosystem roadmap/code/post_b/18_kivi.py>) | [18_kivi.out](<../research_notes/NNx research and ecosystem roadmap/code/post_b/18_kivi.out>) | 2-bit KV store inside NNx's cached decode + perplexity/KL + throughput | C+ → B+ | [post-training B Q13](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_posttraining_b.md>); change lists in Q14 |

### Generative and self-supervised methods

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 1 | Flow matching | [01_flow_matching.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/01_flow_matching.py>) | [01_flow_matching.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/01_flow_matching.out>) | velocity net + flow-matching objective (OT, x-prediction, CFG dropout) + training + Euler/Heun sampling | B → A | [generative A Q1, item 1](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 2 | MeanFlow | [02_meanflow.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/02_meanflow.py>) | [02_meanflow.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/02_meanflow.out>) | JVP objective + training + one-step sampling | B → A | [generative A Q1, item 2](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 3 | Drifting Models | [03_drifting.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/03_drifting.py>) | [03_drifting.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/03_drifting.out>) | drift-field objective + training + one-step sampling | B → A | [generative A Q1, item 3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 4 | REPA | [04_repa.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/04_repa.py>) | [04_repa.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/04_repa.out>) | hand-built DiT + REPA objective with a frozen ViTNN encoder + training + sampling | C → B | [generative A Q1, item 4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 5 | Masked diffusion LM | [05_masked_diffusion_lm.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/05_masked_diffusion_lm.py>) | [05_masked_diffusion_lm.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/05_masked_diffusion_lm.out>) | bidirectional token net + masked NELBO objective + training + low-confidence sampler | B− → A | [generative A Q1, item 5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 6 | LeJEPA / SIGReg | [06_lejepa_sigreg.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/06_lejepa_sigreg.py>) | [06_lejepa_sigreg.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/06_lejepa_sigreg.out>) | SIGReg objective + multi-view training + linear probe | B → A | [generative A Q1, item 6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 7 | DINOv2 / DINOv3 losses | [07_dino.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/07_dino.py>) | [07_dino.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/07_dino.out>) | EMA teacher + DINO, KoLeo and Gram losses + training | B / C → B+ | [generative A Q1, item 7](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 8 | SigLIP | [08_siglip.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/08_siglip.py>) | [08_siglip.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/08_siglip.out>) | two towers + sigmoid pairwise objective + training | B → A | [generative A Q1, item 8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |
| 9 | V-JEPA 2 | [09_vjepa2.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/09_vjepa2.py>) | [09_vjepa2.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/09_vjepa2.out>) | NNx `jepa_objective` with tubelet masks and L1 loss + training | B / C → B | [generative A Q1, item 9](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (c); change lists in Q5 |

### Scientific, structured-data and reliability methods

| # | Method | NNx script | Output | What the script replaces end to end | Grade today → after | PROPOSED version |
|---|---|---|---|---|---|---|
| 10 | GraphGPS + EGNN | [10_graph_gps_egnn.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/10_graph_gps_egnn.py>) | [10_graph_gps_egnn.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/10_graph_gps_egnn.out>) | GPS and EGNN models + training + evaluation (one script covers both) | A / C → A | [generative B §2](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 11 | FNO + PINN | [11_fno_pinn.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/11_fno_pinn.py>) | [11_fno_pinn.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/11_fno_pinn.out>) | FNO model + training; PINN objective with checkpointed collocation RNG + training (one script covers both) | A / C → A | [generative B §3](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 12 | Patch quantile forecaster | [12_quantile_forecaster.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/12_quantile_forecaster.py>) | [12_quantile_forecaster.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/12_quantile_forecaster.out>) | patch + instance-norm forecaster + quantile loss + training + evaluation; TSFM baseline stand-in | A / B → A | [generative B §4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 13 | Prior-data fitted network | [13_pfn_tabular.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/13_pfn_tabular.py>) | [13_pfn_tabular.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/13_pfn_tabular.out>) | structural-prior data + PFN transformer + training + in-context evaluation; TabPFN baseline stand-in | A → A | [generative B §5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 14 | Deep contrastive RL | [14_deep_crl.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/14_deep_crl.py>) | [14_deep_crl.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/14_deep_crl.out>) | deep residual critic and actor + `Trainer` with two scoped optimizers + goal-reaching evaluation | A / B → A | [generative B §6](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 15 | Conformal prediction | [15_conformal.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/15_conformal.py>) | [15_conformal.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/15_conformal.out>) | LAC, APS, RAPS, Mondrian, CRC and CQR over NNx calibration and abstention artifacts | B → A | [generative B §7](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |
| 16 | TopK SAE + transcoder | [16_sae_transcoder.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/16_sae_transcoder.py>) | [16_sae_transcoder.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_b/16_sae_transcoder.out>) | LM training + activation capture + TopK SAE with AuxK + transcoder | A / B → A | [generative B §8](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_b.md>); change lists in §10 |

### Cross-cutting scripts

| Script | Output | What it measures | Used in |
|---|---|---|---|
| [00_overhead.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/00_overhead.py>) | [00_overhead.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_a/00_overhead.out>) | Where NNx's per-step overhead comes from for architecture scripts 01–08: raw loop vs NNx engine, research loss vs `CausalLMTask` loss | [architecture A §4](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_a.md>) |
| [00_optimizer_step_bench.py](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/00_optimizer_step_bench.py>) | [00_optimizer_step_bench.out](<../research_notes/NNx research and ecosystem roadmap/code/arch_b/00_optimizer_step_bench.out>) | Optimizer step time and state memory at a fixed 263,168 parameters | [architecture B §15](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_architecture_b.md>) |
| [10_objective_run_id.py](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/10_objective_run_id.py>) | [10_objective_run_id.out](<../research_notes/NNx research and ecosystem roadmap/code/gen_a/10_objective_run_id.out>) | Whether an objective's configuration enters NNx's content-addressed run id (it does not) | [generative A Q5](<../research_notes/NNx research and ecosystem roadmap/nnx_mapping_generative_a.md>) (P-OBJ-SPEC) |
