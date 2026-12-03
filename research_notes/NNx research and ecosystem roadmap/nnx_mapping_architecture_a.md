# NNx mapping, architecture set A: gated attention, Gated DeltaNet/KDA, MLA, DSA, DeepSeekMoE with aux-loss-free balancing, MTP, mHC, Block Attention Residuals

Sources used below. NNx is the develop checkout at 5235014f (v0.5.0) in `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/nnx-develop`. Every `src/nnx/...`, `docs/...` or `tests/...` citation is a path and line in that checkout. Scripts and their exact outputs are in `code/arch_a/` next to this file. Each `NN_<method>.py` runs standalone with `PYTHONPATH=<nnx-develop>/src`, and its `.out` is the verbatim output of the run. The research reference for method *n* is `cores.py` CORE *n* (`/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/arch/cores.py`), copied verbatim into each script's `# === [CORE]` section. Its provenance (HF transformers / fla / official READMEs) is in `research_architecture_optimization.md:133-469`. Runtime: torch 2.15.0+cu132 on CPU, `torch.set_num_threads(1)`, timed with `time.process_time`.

Common protocol for scripts 01–08 (`code/arch_a/0N_*.py`, sections `[CORE] [MODEL] [RLOOP] [NNX] [NATIVE] [STATE] [PROPOSED] [MEASURE]`):
- **Task.** A synthetic LM rule, x_{i+1} = (x_i + k) mod V with k ∈ {1,2,3} per sequence. V=16, T=24, B=32, N=256 training sequences: 8 steps per epoch, 6 epochs, AdamW lr 1e-2, wd 0. The model is told nothing about k, so "rule accuracy" checks whether greedy generation continues the rule after a 4-token prompt.
- **Parity.** The research module is built by the same factory, once under `torch.manual_seed(0)` and once through `ModelSpec(..., seed=0)`. It is then trained twice in NNx:
  - with `CausalLMTask.objective()`;
  - with an "engine-exact" objective, which is the research loss formula as a single `LossTerm(reduction="sum")`. This isolates NNx's update engine from its loss kernel.
- **Timing.** CPU time between consecutive committed updates, measured with a `ctx.update_listeners` callback for NNx and inline for the raw loop. The figure is the minimum over 6 epochs of the in-epoch mean, with each epoch's first step dropped. `00_overhead.py` adds 3 interleaved repeats per variant.
- **LOC.** Non-blank, non-comment lines per tagged section, counted by the script itself.

## 1. Can each method be built, trained as a causal LM with NNx's LM task, and generated from in NNx today?

### Takeaway
Yes, all eight, at tiny CPU shapes. Each research module runs unchanged behind `register_model_factory` + `ModelSpec` and trains with `CausalLMTask.objective()` / `eval_step()`. It also reloads from its LAST checkpoint with identical logits. With the research loss as the objective, NNx's engine reproduces the raw loop's loss trajectory bit for bit (max |Δ| = 0.00e+00 in all nine configurations), and greedy generations match the research loop. Two things do not work today:
- `GenerativeNNModel.generate` refuses every one of these nets, so generation is a hand-written loop over NNx's `apply_chain` / `sample_next_token`.
- Inside `TransformerNN` (by swapping a block's `attn` or `ffn`), only methods whose cache is plain per-head K/V fit: gated attention, MoE, and MLA with an expanded (non-latent) cache. mHC, AttnRes and MTP reuse NNx's attention through their own module that implements `TransformerNN`'s cache protocol.

### Cited Findings
**Shared mechanism (NNx code)**
- A registered factory is built under `torch.manual_seed(spec.seed)` with the caller's RNG state captured and restored, so `ModelSpec(..., seed=0)` gives the same weights as `torch.manual_seed(0); factory(cfg)` — `src/nnx/models.py:18-20`, `src/nnx/models.py:755-766`. Observed in every script: "identical init True" — `code/arch_a/01_gated_attention.out` … `08_attnres.out`.
- `CausalLMTask.logits` uses `raw.logits` when the module returns an object with that attribute, else the raw tensor. Modules can therefore return richer outputs (DSA's indexer KL, MTP's hidden state) and still use the task's eval step — `src/nnx/lm_tasks.py:431-449`; used in `code/arch_a/04_dsa.py:175-186` and `code/arch_a/06_mtp.py:139-160`.
- `CausalLMObjective` emits one `"token_ce"` `LossTerm` per microbatch from `task.split` / `valid` / `logits` / `token_sums` — `src/nnx/lm_tasks.py:533-566`. Custom objectives can reuse those four methods (done in 04 and 06).
- The task's loss is a custom kernel, not `F.cross_entropy`: "on a CPU, its float32 kernel loses precision on confident tokens" — `src/nnx/lm_tasks.py:485-489`. That is why the `CausalLMTask` runs differ from the raw loop by 1e-8 to 1e-5. In the recurrent GDN/KDA hybrids, a step-0 difference of 7.9e-08 grows chaotically to 0.259 by step 48, yet the engine-exact run is 0.00e+00 — `code/arch_a/02_gated_deltanet.out`.
- `GenerativeNNModel` refuses non-built-in nets: "generate() relies on the built-in transformer's cache and max_seq_len; registered and runtime modules (FEAT-006) are NNModel-only" — `src/nnx/nn/generative_nn_model.py:53-57`. Observed: `TypeError: GenerativeNNModel builds a built-in Nets.TRANSFORMER, got arch.gated_attn_lm@v1` — `code/arch_a/01_gated_attention.out`.
- `generate()` takes one `str` prompt through a tokenizer — `src/nnx/nn/generative_nn_model.py:89-104`. Its loop duck-types `forward_with_cache` (`:256`) and calls it with `past_kvs` (`:377`, `:400-403`).
- Sampling primitives used by the hand loop: `apply_chain` — `src/nnx/generation/logits_processors.py:187`; `sample_next_token` — `src/nnx/generation/sampling.py:17`.
- `TransformerNN.forward` returns logits only — `src/nnx/nn/net/transformer_nn.py:86-101`. `forward_with_cache` validates every cache entry as a rank-4 (B, n_heads, T, d_model/n_heads) K/V pair — `src/nnx/nn/net/transformer_nn.py:103`, `:151-182` (rank `:159`, heads `:169`, head dim `:172`, equal lengths `:182`).
- The default supervised step cannot train an LM that returns (B, T, V) logits. Script 05 needed a `FlatMoELM.unpack_batch` that flattens logits and targets to drive it — `code/arch_a/05_moe_auxfree.py:256-262`.
- The run id is hashed from the (model, net, train) configs, and `salt` exists to make otherwise identical configs distinct. The objective is not in the hash — `src/nnx/nn/nn_model.py:5183-5186`. During development, two runs that differed only in `objective=` got the same run id and the second overwrote the first (scratch probe `…/scratchpad/research/map/arch_a/dbg3.py`). The delivered scripts pass `salt=` (e.g. `code/arch_a/07_mhc.py`, `nnx_fit(..., salt="exact")`).

**Per-method results (all from the `.out` files; ln V = 2.773)**

| # | Method (research ref) | NNx today route | max \|Δloss\| vs raw: CausalLMTask / engine-exact | train loss first→last | val NLL / token acc | reload same logits | greedy == research | rule acc research / NNx |
|---|---|---|---|---|---|---|---|---|
| 1 | Gated attention (CORE 1; Qwen3-Next port) | `ModelSpec("arch.gated_attn_lm")` + CausalLMTask; native: `TransformerNN` with `blk.attn` swapped for `GatedMHCA(MultiHeadCausalAttention)` (`01_gated_attention.py:158-172`) | 2.50e-06 / 0.00e+00 | 2.778→0.062 | 0.0721 / 0.973 | True (native True) | True | 1.000 / 1.000 |
| 2 | Gated DeltaNet hybrid gdn,gdn,attn (CORE 2) | `ModelSpec("arch.gdn_hybrid_lm")`; user-written recurrent-state decode (`02_gated_deltanet.py:221`) | 2.59e-01 (step 0 7.9e-08) / 0.00e+00 | 2.779→0.243 | 0.2821 / 0.957 | True | True (engine-exact model) | 1.000 / 0.854 |
| 2b | KDA (channelwise decay), 3 epochs | same, `channelwise=True` | 1.22e-01 (step 0 4.0e-07) / 0.00e+00 | 2.775→0.656 | 0.6095 / 0.945 | — | state decode == full recompute True | 1.000 (state decode) |
| 3 | MLA (CORE 3; DeepSeek-V3 port) | `ModelSpec("arch.mla_lm")`; native: `MLAForTransformerNN` in `TransformerNN` caching expanded K/V (`03_mla.py:147`); user latent decode (`03_mla.py:205`) | 3.18e-07 / 0.00e+00 | 2.783→0.088 | 0.0894 / 0.973 | True (native True) | True | 0.875 / 0.875 |
| 4 | DSA (CORE 4) dense 3 ep → indexer warm-up 2 ep → sparse top-6 3 ep | 3 `train()` runs chained by `parent_run_id`; `nnx.finetune.freeze/unfreeze` for warm-up; `DSAObjective` with `token_ce` + `indexer_kl` terms (`04_dsa.py:175-196`) | 3.18e-07 / 0.00e+00 (64 steps over 3 runs) | dense 2.772→0.348; warm-up 0.783→0.345; sparse 0.804→0.550 | 0.1197 / 0.971 (sparse) | True | True (sparse decode) | 1.000 / 1.000 |
| 5 | DeepSeekMoE + shared expert + aux-free bias (CORE 5) | `ModelSpec("arch.moe_lm")` + `MoEBiasBalancing(Callback.on_optimizer_update)` (`05_moe_auxfree.py:144-148`); native: `TransformerNN` with `blk.ffn` swapped | 3.97e-07 / 0.00e+00; selection biases identical | 2.785→0.085 | 0.0763 / 0.973 | True; bias buffer restored True | True | 1.000 / 1.000 |
| 6 | MTP depth 2, λ 0.3 (CORE 6) | `ModelSpec("arch.mtp_lm")` returning `(logits, hidden)` + `MTPObjective` with terms `token_ce`, `mtp_1`, `mtp_2` (`06_mtp.py:139-160`); native: `TransformerNN` trunk + MTP modules (`06_mtp.py:185-197`) | 2.53e-05 / 0.00e+00 | total 3.601→0.101 | 0.1005 / 0.973 | True; MTP heads restored | True | 1.000 / 1.000 |
| 7 | mHC, 4 streams (CORE 7; DeepSeek-V4 port) | `ModelSpec("arch.mhc_lm")`; native: `MHCTransformer` wrapping NNx `MultiHeadCausalAttention` / `SwiGLU` with a `forward_with_cache` (`07_mhc.py`, `[NATIVE]`) | 8.16e-06 / 0.00e+00 | 2.773→0.110 | 0.0884 / 0.975 | True | True | 1.000 / 1.000 |
| 8 | Block AttnRes, 4 layers, 2 per block (CORE 8; MoonshotAI README) | `ModelSpec("arch.attnres_lm")`; native: `AttnResTransformer` over NNx attention / SwiGLU (`08_attnres.py`, `[NATIVE]`) | 5.10e-06 / 0.00e+00 | 2.788→0.089 | 0.0799 / 0.973 | True | True | 1.000 / 1.000 |

**Native variants: KV-cached greedy decode equals uncached decode**
- 01 `TransformerNN+GatedMHCA`: train 2.772→0.065, cached == uncached True — `01_gated_attention.out`.
- 03 `TransformerNN+MLA` (expanded K/V): True — `03_mla.out`.
- 05 `TransformerNN+DeepSeekMoE FFN`: True, 48 bias updates — `05_moe_auxfree.out`.
- 06 `TransformerNN` trunk + MTP: True — `06_mtp.out`.
- 07 `MHCTransformer`: True — `07_mhc.out`.
- 08 `AttnResTransformer`: True — `08_attnres.out`.
- 02 recurrent-state decode == full recompute: True — `02_gated_deltanet.out`.

**Method-specific observations**
- DSA's phase lineage works through `parent_run_id` (`src/nnx/nn/params/nn_train_params.py:61`) and `freeze` / `unfreeze` (`src/nnx/finetune/freezing.py:25`, `:58`). Observed: "warmup: run 0ce6a324 parent 627874d6", "sparse: run 82143788 parent 0ce6a324". However, the dense/sparse switch is plain module state that the checkpoint config does not record — `04_dsa.out` "[reload] … note: the sparse flag is plain module state, not in the checkpoint config".
- mHC's comb matrices are only approximately doubly stochastic after 20 Sinkhorn iterations on trained activations: max |row/col sum − 1| = 5.0e-02 (`07_mhc.out`). This is a property of the research core (finite iterations, `cores.py` CORE 7), not of NNx.
- AttnRes's final read-out learns non-uniform depth weights [emb, block1, partial] = [0.338, 0.388, 0.274] from a uniform init — `08_attnres.out`.

### Inferences
- "Research module behind a registered factory + CausalLMTask" is a complete, faithful training route for all eight. The engine-exact runs show NNx adds no numerical change of its own. The only numeric difference comes from the task's loss kernel, which is arguably more precise (`lm_tasks.py:485-489`).
- The route is not yet a complete research-to-generation route. Every method needs a hand-written decode loop (about 8 lines) because `GenerativeNNModel` refuses registered nets. Its loop already duck-types `forward_with_cache`, so the main blocker is the constructor refusal plus the str-only prompt.
- Swapping submodules into a built `TransformerNN` (methods 1, 3, 5) works and keeps NNx's KV cache. It is fragile, though: the swap happens in a factory after construction, so it bypasses `NNTransformerParams` and makes the result a registered net, not `Nets.TRANSFORMER`. GGUF export and `GenerativeNNModel` therefore do not apply.
- The silent run-id collision when only the objective changes is a sharp edge for architecture ablations that vary only the loss (MTP on/off, DSA phases). Phases need `salt=` or distinct `parent_run_id`.

### Gaps
- Only tiny shapes, a synthetic task and CPU were tested. Nothing here shows the methods' quality benefits at scale. The point was mapping and parity, not reproduction of paper results.
- GDN/KDA and DSA use the reference (sequential / dense-masked) algorithms. Chunked GDN kernels (fla) and real sparse kernels were not run (no CUDA), so their integration cost is not measured.
- Batch generation, sampling with temperature > 0, and long-context sliding-window behaviour were not exercised for the registered nets.

## 2. Which parts must stay raw PyTorch today (marked `# not in NNx yet`)?

### Takeaway
In every script the model code is raw PyTorch (the research core plus a small LM wrapper), because `TransformerNN` exposes no attention, mixer, FFN, residual or MTP options. The loop, checkpointing, evaluation, lineage, freezing, multi-term losses and per-update hooks are all NNx. Beyond the model, four things stay raw:
- the generation loop (all eight);
- non-K/V decode caches (GDN state, MLA latent cache, DSA indexer keys);
- the MTP objective and DSA phase objective (about 20 lines each, built from `CausalLMTask` pieces);
- the MoE bias-update callback (a 5-line `Callback`).

### Cited Findings
Every `# not in NNx yet` marker in the scripts:
- **01:**
  - generation loop: GenerativeNNModel refuses registered nets, one str prompt, no token ids — `01_gated_attention.py:141`;
  - no seam between the SDPA output and `w_o` for a gate — `:152` (NNx's attention goes straight from `multi_head_causal_attention` to `self.w_o`: `src/nnx/nn/net/transformer_layers.py:311-314`);
  - no GQA / qk_norm in `TransformerNN` — `:167` (`NNTransformerParams` fields: vocab, layers, heads, d_model, ffn mult, context, rope base, dropouts, tied embeddings — builder methods `src/nnx/nn/params/nn_transformer_params_builder.py:102-213`).
- **02:**
  - GDN/KDA mixer and hybrid layer pattern — `02_gated_deltanet.py:172`;
  - recurrent-state cache and `generate()` for registered nets — `:185`;
  - user-written state decode `[STATE]`, 41 LOC — `02_gated_deltanet.out` "[loc]".
- **03:**
  - MLA attention — `03_mla.py:123`;
  - generation — `:136`;
  - the cache must hold expanded per-head K/V, not the latent — `:165`;
  - latent decode `[STATE]`, 25 LOC — `03_mla.out`.
- **04:**
  - DSA attention + indexer — `04_dsa.py:172`;
  - a multi-phase recipe is N `train()` calls with no phase-plan object — `:196`;
  - no K/V + indexer-key cache — `:206`.
- **05:**
  - DeepSeek-style MoE FFN — `05_moe_auxfree.py:141`;
  - shipped balancing callback (fires for objective runs only today) — `:144`;
  - generation — `:160`;
  - `TransformerBlock` has no `ffn=` option — `:174`.
- **06:**
  - MTP heads on `TransformerNN` — `06_mtp.py:136`;
  - `CausalLMTask.objective(mtp_depth=, mtp_weight=)` — `:139`;
  - MTP heads unused at generation (no speculative decoding) — `:168`;
  - `TransformerNN.forward` cannot return the final hidden state — `:192`.
- **07:** `residual="mhc"` option — `07_mhc.py:130`; generation — `:143`.
- **08:** `residual="attnres_block"` — `08_attnres.py:122`; generation — `:135`.

Measurement-only code (StepClock, quiet, LOC counter, engine-exact objective) is not needed by a user.

### Inferences
- The raw parts fall into three classes:
  - **Model options** (fixable by P-TFM-OPTS, all eight).
  - **Decode state and generation** (P-STATE-CACHE + P-GEN; methods 2, 3, 4 need new cache kinds, the others only the generate entry point).
  - **Small loss / hook glue** (MTP and DSA objectives, MoE callback). This glue is already expressible with the public `Objective` / `LossTerm` / `Callback` API, so first-class support is mostly packaging plus tests.
- No method needed raw PyTorch for the training loop, optimizer stepping, accumulation, checkpoint/reload or phase lineage.

### Gaps
- None of these methods needed a custom `train_step_fn`, so whether one would be needed for chunked GDN kernels (e.g. kernels that require contiguous varlen batches) was not determined.

## 3. What exact NNx changes would make each method first-class?

### Takeaway
Six shared proposals cover all eight methods. P-TFM-OPTS (model options) and P-GEN + P-STATE-CACHE (generation) carry most of the weight. P-STEP-HOOKS and P-NAMED-PARAMS are small, and each is driven by concrete evidence from 05 and 07. P-AMP-PARADIGMS is not needed for these methods, because all of them train through `objective=`, which already supports bf16 and accumulation.

Per-method sizes: gated attention S; MoE M; mHC M; AttnRes M; MTP M (C for speculative decoding); MLA M (latent cache M); GDN/KDA L (M without kernels); DSA L.

### Cited Findings
**Evidence the proposals rest on**
- **P-STEP-HOOKS:** `on_optimizer_update` fired 0 times over 8 default-step updates, and 48 of 48 in objective runs — `05_moe_auxfree.out`.
- **P-NAMED-PARAMS:** a registered optimizer factory with `param_groups=[NNParamGroupSpec('*.mix.*')]` receives 2 groups with keys `['lr','params','weight_decay']` (sizes [12, 14]). With a typo, `'*.mixx.*'`, it receives 1 group of 26 and no error — `07_mhc.out`. Code: groups carry only `params` / `lr` / `weight_decay` (`src/nnx/finetune/param_groups.py:212-241`), and empty buckets are skipped silently (`:210-211`). The factory contract is documented at `src/nnx/optimizers.py:33-45`. `NNParamGroupSpec` fields are `name_pattern`, `lr`, `lr_multiplier`, `weight_decay` (`src/nnx/finetune/param_groups.py:67-70`).
- **Glob collision:** `'*w_*'` (meant for AttnRes pseudo-queries) also matches 8 NNx attention matrices, because NNx names them `w_qkv` / `w_o` — `08_attnres.out`; `src/nnx/nn/net/transformer_layers.py:258-259`.
- **Cache validation** refuses latent entries ("must be rank 4") — `03_mla.out`; `src/nnx/nn/net/transformer_nn.py:159`. It also fixes the head count to `n_heads`, which blocks GQA caches — `:169`.
- **Residual add** is hard-coded in `TransformerBlock.forward` — `src/nnx/nn/net/transformer_layers.py:359-360`. The block loop passes a single tensor — `src/nnx/nn/net/transformer_nn.py:97-98`, `:196-197`.
- **State invariant:** every optional `NNTransformerParams` field must drop out of `state()` at its default, or existing run ids shift — `src/nnx/nn/params/nn_transformer_params.py:11-16`, `:115-145`.
- **GGUF export** maps known weights and refuses state-dict entries it does not read — `src/nnx/interop/gguf/tensor_name_map.py:202`, `:290-297`.
- **Paradigm steps** are full-precision only; objectives get AMP and accumulation from the shared engine — `docs/concepts.md:700-702`. Observed: bf16 autocast and `accumulate_grad(2)` + `grad_clip(1.0)` both work with a `ModelSpec` net and the `CausalLMTask` objective — `01_gated_attention.out` "[support]".

#### Shared proposals (refined)

**P-TFM-OPTS: transformer options (refined: per-layer mixer and FFN factories plus a residual-stream protocol, not a list of flags)**
- **Where:**
  - `src/nnx/nn/params/nn_transformer_params.py` (fields)
  - `src/nnx/nn/params/nn_transformer_params_builder.py` (builder methods)
  - `src/nnx/nn/net/transformer_layers.py` (`TransformerBlock` takes `attn` / `ffn` modules built by a `build_block(params, layer_idx)` function, instead of constructing `MultiHeadCausalAttention` / `SwiGLU` inline at `:341-349`)
  - `src/nnx/nn/net/transformer_nn.py` (the block loop at `:97-98` / `:196-197` runs over a `ResidualStream` object: `init(x) -> state`, `sublayer(state, fn, layer_idx) -> state`, `readout(state) -> x`; the default `AddResidual` reproduces today's numbers)
  - new mixer files listed per method below.
- **New fields** (each omitted from `state()` at its default):
  - `n_kv_heads=None`, `qk_norm=False`, `attn_gate="none"`
  - `attention_kind="mha"` plus `mla` / `dsa` sub-params
  - `mixer_pattern=None` plus `gated_deltanet` sub-params
  - `ffn_kind="swiglu"` plus `moe` sub-params
  - `mtp_depth=0`
  - `residual="add"` plus `residual_streams` / `residual_block_size` / `sinkhorn_iters`
- **Builder** (PROPOSED): `.attention(kind=, kv_heads=, qk_norm=, gate=, mla=, dsa=)`, `.mixers(pattern=, gated_deltanet=)`, `.moe(...)`, `.mtp(depth=)`, `.residual(kind=, ...)`. These appear in the `[PROPOSED]` blocks of `01_*.py` … `08_*.py`.
- **Validation:**
  - `heads % kv_heads == 0`;
  - pattern length == `n_layers`, entries ∈ {attention, gated_deltanet};
  - `attn_gate` ∈ {none, headwise, elementwise};
  - sub-params required iff their kind is chosen;
  - `residual_streams ≥ 2` for mhc, `1 ≤ block_size ≤ n_layers` for attnres.
- **Refusals:** GGUF / ONNX export refuses any non-default option with a message that names it, rather than the generic unread-weight error.
- **Tests:**
  - `tests/test_nn_transformer_params_builder.py`: state omission keeps default run ids;
  - `tests/test_transformer_layers.py`, `tests/test_transformer_nn.py`: per-option numerical parity with the research cores at shared weights, as in scripts 01–08, and cached == uncached decode.
- **Docs:** `docs/lm.md`, `docs/concepts.md` (transformer section), `docs/gguf.md` (unsupported options), `docs/capabilities.md`.
- **Size:** L in aggregate; each option S–M.

**P-STATE-CACHE: per-layer cache objects owned by the mixer (refined: the generic loop keeps only length bookkeeping)**
- **Where:**
  - `src/nnx/nn/net/transformer_nn.py:26`: `LayerKV = Optional[tuple[Tensor, Tensor]]` becomes a `LayerCache` protocol (`seq_len: int`, `check(batch, dtype, device)`, `bounded: bool`).
  - The K/V validation at `:151-182` moves into `MultiHeadCausalAttention.check_cache`.
  - New cache kinds in a new `src/nnx/generation/cache.py`:
    - `KVCache(k, v)` (today's);
    - `LatentKVCache(c_kv (B,T,r), k_rope (B,1,T,d_rope))` for MLA;
    - `RecurrentCache(conv (B,C,k-1), state (B,H,K,V), seen)` for GDN/KDA;
    - `IndexedKVCache(k, v, index_keys (B,T,d_idx))` for DSA.
- **Behaviour:**
  - RoPE offset = `cache.seq_len`;
  - the same-length check (`:182`) applies to bounded caches only;
  - the sliding-window refill in `generate` (`src/nnx/nn/generative_nn_model.py:395-400`, a re-prefill from the window) works unchanged for every kind.
- **Refusals:** a cache of the wrong kind for a layer raises a `ValueError` naming the layer and both kinds.
- **Tests:** cached == full recompute for each kind (02 and 03 show the user-side versions: "recurrent-state decode == full recompute: True", "user-written latent decode == full recompute: True").
- **Size:** M.

**P-GEN: generation for registered nets plus a token-id API**
- **Where:** `src/nnx/nn/generative_nn_model.py:53-57`. Accept `NNModelParams(net=ModelSpec)` when the built net has `forward_with_cache` and `max_seq_len` / `effective_max_seq_len`; otherwise refuse, naming the missing member. Read `max_seq_len` from the net when `net_params` is absent (today `:210-216`).
- **New method:** `generate_ids(prompts: Sequence[Sequence[int]] | Tensor, *, max_new_tokens, temperature, top_k, top_p, seed, use_cache=True, return_logprobs=False) -> GenerationResult`, beside the str-prompt `generate` (`:89-104`).
- **Later (C):** `speculative="mtp"`, which drafts with MTP heads, verifies, and rolls back a cache (needs `LayerCache.truncate(n)`).
- **Tests:** `tests/test_generative_nn_model.py`: a registered net with `forward_with_cache` generates the same ids as the hand loop of scripts 01/07/08; a net without it is refused.
- **Docs:** `docs/lm.md`.
- **Size:** M; the speculative part L.

**P-STEP-HOOKS: `on_optimizer_update` on every committed update**
- **Where:** `src/nnx/nn/nn_model.py:5670-5690` (`_ReportUpdate.__call__`, reached by the default step and by custom steps through `ctx.report_update()`). Build an `UpdateEvent` (optimizer name, update index, epoch, batch, microbatches, `{"loss": …}`) and call `_dispatch_update` (`:6884-6890`). Do not dispatch twice in objective runs: the engine path already does, at `:5701`. Apply the same change to `Trainer`'s default path (`docs/concepts.md:713`).
- **Docs:** update the docstring "of an objective run" (`src/nnx/nn/callbacks.py:60-66`) and `docs/concepts.md:705-713`.
- **Tests:** `tests/test_callbacks.py`: hook count == committed updates for the default step, with and without accumulation.
- **Size:** S–M.

**P-NAMED-PARAMS: names and tags reach optimizer factories; unmatched globs are not silent**
- **Where:** `src/nnx/finetune/param_groups.py`:
  - `NNParamGroupSpec.tag: Optional[str] = None`, omitted from `state()` when None (`:67-70`, `:132-146`);
  - `build_param_groups` (`:151-249`) adds `"tag"` and `"param_names"` to each group dict (the default group gets tag `"default"`).
- **Contract:** `src/nnx/optimizers.py:33-45` is updated to say factories receive these keys. The built-in torch optimizers get the dicts with them removed (inference: removing them is the safe choice; whether torch tolerates the extra keys was not tested).
- **Refusal:** a spec that matches no trainable parameter warns by default and raises under `strict_param_groups` (today it is skipped silently at `:210-211`).
- **Tests:** `tests/test_finetune_param_groups.py`, `tests/test_optimizer_factories.py`.
- **Size:** S.

**P-AMP-PARADIGMS:** not needed for set A. All eight train via objectives (bf16 and accumulation OK: `01_gated_attention.out`, `06_mtp.out`). It would matter only if MoE balancing shipped as a paradigm step (like the existing `moe_train_step_factory`) instead of as an objective-agnostic callback.

#### Per-method change lists

1. **Gated attention: S** (gate only); **M** with GQA + qk_norm.
   - `src/nnx/nn/net/transformer_layers.py` `MultiHeadCausalAttention.__init__(..., gate: Literal["none","headwise","elementwise"]="none", n_kv_heads: int|None=None, qk_norm: bool=False)`.
   - Gate: `self.w_gate = nn.Linear(d_model, d_model if elementwise else n_heads, bias=False)`. In `forward`, `attn_out = attn_out * sigmoid(w_gate(x))` (broadcast per head for headwise), applied after the head merge at `:313` and before `w_o` at `:314`.
   - qk_norm: `RMSNorm(head_dim)` on q, k before RoPE.
   - GQA: K/V projections with `n_kv_heads`, then repeat (or SDPA `enable_gqa`). Cache validation then expects `n_kv_heads` (`transformer_nn.py:169`).
   - Cache unchanged (the gate depends only on x).
   - Refusals: invalid gate name; `heads % n_kv_heads != 0`.
   - Tests: parity with `GatedMHCA` (`01_gated_attention.py:158-172`); cached == uncached.
   - Docs: `docs/lm.md`.
2. **Gated DeltaNet / KDA: L** (M without kernels).
   - New `src/nnx/nn/net/gated_deltanet.py`: `GatedDeltaNet(d_model, heads, head_k, head_v, conv=4, decay: Literal["headwise","channelwise"]="headwise")` and `forward(x, cache: RecurrentCache|None=None, use_cache=False) -> tuple[Tensor, RecurrentCache|None]`.
   - Reference sequential scan, plus optional chunked kernels when fla is installed on CUDA (an extra; refuse `kernel="fla"` on CPU).
   - `NNGatedDeltaNetParams` in `nn_transformer_params.py`; `.mixers(pattern=...)`; `RecurrentCache` (P-STATE-CACHE).
   - Tests: state decode == full recompute (as `02_gated_deltanet.out`); KDA variant.
   - Docs: `docs/lm.md` (hybrid layers, cache semantics under the sliding window).
3. **MLA: M** (L with inference-time weight absorption).
   - New `src/nnx/nn/net/mla.py`: `MultiHeadLatentAttention(d_model, n_heads, q_rank, kv_rank, d_nope, d_rope, d_v, max_seq_len, rope_base)` and `forward(x, cache: LatentKVCache|None, use_cache)`; `NNMLAParams`.
   - Refusals: odd `d_rope`; any rank < 1.
   - Tests: latent decode == full recompute (`03_mla.out`); a cache-size accounting test (64 vs 20 floats/token/layer here).
   - Docs: `docs/lm.md`.
4. **DSA: L.**
   - New `src/nnx/nn/net/sparse_attention.py`: `IndexedSparseAttention(d_model, n_heads, topk, indexer_heads, indexer_dim, max_seq_len)`.
     - `mode` held in a persistent buffer or the params, so it is checkpointed (fixes the `04_dsa.out` reload note).
     - Exposes `last_indexer_kl`.
   - `src/nnx/lm_tasks.py`: `CausalLMTask.objective(indexer_kl_weight=0.0)` adds a `LossTerm("indexer_kl", ...)`.
   - `dsa_phase(name, epochs)` returns trainable globs, mode and objective; it is used as N `train()` calls with `parent_run_id` (or with a future plan object).
   - `IndexedKVCache`.
   - Refusals: `topk < 1`; `topk > max_seq_len`; sparse mode with `attn_dropout > 0` (the dense-masked reference path).
   - Tests: the 3-phase recipe (lineage, frozen counts, losses), cache equality.
   - Docs: `docs/lm.md` (phase recipe).
5. **DeepSeekMoE + aux-free: M.**
   - New `src/nnx/nn/net/moe_ffn.py`: `DeepSeekMoEFFN(d_model, n_routed, n_shared, top_k, d_expert, router="sigmoid", bias_rate=1e-3)`.
     - `selection_bias` is a persistent buffer (reload restores it: `05_moe_auxfree.out`); a load-count buffer resets per update window.
     - Its relation to the "tutorial-grade" `MoELinear` (`src/nnx/nn/moe.py`) should be documented.
   - `src/nnx/nn/callbacks.py`: `MoEBiasBalancing(rate=None, log_load=True)` calls `update_bias()` on every module that has it, per committed update. It works on objective runs today; with P-STEP-HOOKS it also works on the default step.
   - Refusals: `top_k > n_routed`; `bias_rate < 0`.
   - Tests: hook count == updates; load max/mean improves (`05_moe_auxfree.out`: 1.61/1.55 without balancing vs 1.15/1.19 with); accumulation (4 updates / 8 microbatches).
   - Docs: `docs/concepts.md` (callbacks), `docs/lm.md`.
6. **MTP: M** (speculative decoding C/L).
   - `transformer_nn.py`: `mtp_depth` builds `MTPModule`s sharing `tok_embed` / `lm_head`, and adds `forward_hidden(tokens) -> (logits, hidden)` (today `forward` returns logits only, `:86-101`).
   - `src/nnx/lm_tasks.py`: `CausalLMTask.objective(mtp_weight=λ)` adds `LossTerm(f"mtp_{k}", ce_k, n_k, weight=λ/D)` with per-depth shifted validity masks.
   - `eval_step` reports `mtp_k` accuracy.
   - GGUF export: an explicit "main model only" option, or a refusal naming the MTP weights.
   - Tests: as `06_mtp.out` (per-term record, accumulation, reload).
   - Docs: `docs/lm.md`.
7. **mHC: M.**
   - New `src/nnx/nn/net/residuals.py`: `MHCResidual(d_model, streams=4, sinkhorn_iters=20)` implementing the `ResidualStream` protocol. Its state is (B, T, n, D); `readout` = mean (or a learned head).
   - Parameters live under `*.residual.*`, so P-NAMED-PARAMS can route them to AdamW.
   - Caches unchanged.
   - Tests: research parity, cached == uncached (`07_mhc.out`), a reported doubly-stochastic error.
   - Docs: `docs/lm.md`.
8. **Block AttnRes: M.**
   - Same file: `BlockAttnResidual(d_model, n_layers, block_size=2)`. Its state is (block summaries, partial); pseudo-queries are zero-initialized; the module is named `attnres`, so `*.attnres.*` globs cannot collide with NNx's `w_qkv` / `w_o` (`08_attnres.out`).
   - Caches unchanged.
   - Tests: as 07.
   - Docs: `docs/lm.md`.

### Inferences
- Most of the cost is in P-TFM-OPTS's structural change: letting `TransformerBlock` take mixer and FFN modules, and making the residual a protocol. Once that exists, methods 1, 5, 7 and 8 are small modules plus params plus tests.
- Methods 2, 3 and 4 also need P-STATE-CACHE. Without it they can train but not generate efficiently through NNx.
- The MoE and DSA pieces can ship before P-TFM-OPTS as standalone modules, callbacks and objectives usable from a registered factory. That matches how scripts 04 and 05 already work.
- Inference for ordering: P-GEN first (S–M, unblocks generation for every method that already trains), then P-STEP-HOOKS and P-NAMED-PARAMS (S each), then P-TFM-OPTS (L), then P-STATE-CACHE (M).

### Gaps
- None of the PROPOSED APIs were implemented. Their sizes are estimates from the code paths cited.
- The interaction with ONNX export (separate from GGUF) and with NNx's Hub / `save_pretrained` for new options was not examined.

## 4. Efficiency: per-step CPU time, LOC, and GPU gains or losses

### Takeaway
- **CPU.** Per committed update, NNx costs 1.00–1.23× the raw loop at the tiny shapes. The one outlier, DSA's frozen-trunk warm-up at ×1.58, was ×1.05 in another run; ratios at 7–60 ms steps are noisy on a shared box.
- **Where the overhead comes from.** A plain LM measured with 3 interleaved repeats gives 1.13× (tiny) and 1.14× (d=128, T=128). About half is NNx's update engine (+4% to +7%) and half `CausalLMTask`'s loss kernel (+4%). `train()` as a whole costs a further 1.2–1.8× per step for per-epoch validation and checkpoints.
- **LOC.** "NNx today" is about the same as the research script (79–133 vs 77–122 lines), because the research loop is short and NNx's wiring is similar in size. What NNx adds is reload, eval, lineage and hooks. The PROPOSED versions are 8–11 lines.
- **GPU.** NNx loses on four points:
  - its own attention passes a float mask, which is not Flash-eligible on CUDA;
  - `compile=` is refused for every one of these runs;
  - DDP excludes objectives;
  - the LM objective adds several host syncs per step.
- **What already works on GPU:** bf16 autocast and gradient accumulation with these objectives.

### Cited Findings
**Per-step CPU time** (ms; min over 6 epochs of the in-epoch mean; from the `.out` files)

| # | Method | raw | NNx (research module) | ratio | NNx whole `train()` per step | native-variant NNx step |
|---|---|---|---|---|---|---|
| 1 | Gated attention | 8.27 | 10.19 | 1.23 | 17.51 | 9.29 |
| 2 | GDN hybrid | 34.58 | 37.27 | 1.08 | 48.69 | — |
| 2b | KDA hybrid (3 ep) | 37.20 | 37.07 | 1.00 | 58.37 | — |
| 3 | MLA | 8.68 | 9.97 | 1.15 | 15.30 | 10.18 |
| 4 | DSA dense / warm-up / sparse | 10.27 / 7.31 / 12.23 | 11.02 / 11.58 / 14.23 | 1.07 / 1.58 / 1.16 | 21.99 (3 runs) | — |
| 5 | MoE + aux-free | 13.35 | 15.49 | 1.16 | 28.26 | 17.68 |
| 6 | MTP | 16.66 | 19.16 | 1.15 | 28.68 | 20.37 |
| 7 | mHC | 56.44 | 59.87 | 1.06 | 73.68 | 59.14 |
| 8 | Block AttnRes | 27.41 | 28.04 | 1.02 | 38.85 | 28.08 |

**Overhead decomposition** (`code/arch_a/00_overhead.out`; plain pre-norm LM, SDPA `is_causal`, 3 interleaved runs × 6 epochs, min)

| Shape | raw + F.cross_entropy | raw + CausalLMTask loss | NNx engine + F.cross_entropy | NNx engine + CausalLMTask (ratio) | engine share | loss-kernel share | NNx whole `train()` |
|---|---|---|---|---|---|---|---|
| tiny V=16 T=24 B=32 d=32 | 6.39 | 6.66 | 6.67 | 7.19 (×1.13) | +0.29 ms (+4%) | +0.28 ms (+4%) | 11.86 |
| medium V=256 T=128 B=16 d=128 | 74.41 | 77.35 | 79.36 | 84.85 (×1.14) | +4.95 ms (+7%) | +2.93 ms (+4%) | 101.93 |

**Noise.** Two earlier single-repeat runs of `00_overhead.py` gave ×1.10 / ×1.13 (tiny) and ×1.13 / ×1.20 (medium), with the medium "engine" share at +7% and +18%. The DSA warm-up ratio was ×1.05 in an earlier run of `04_dsa.py` against ×1.58 in the saved `.out`. Load average during the final runs was ~2.4–2.8 on 4 CPUs (`uptime` after `00_overhead.py`).

**Per-update work the engine does that a raw loop does not:**
- one host sync per loss term — `src/nnx/_update_engine.py:218`;
- a finite-gradient check over all gradients (`torch._foreach_norm` + host sync) each commit — `src/nnx/_update_engine.py:368`, `:522-540`;
- per-term gradient buffers swapped into `.grad` around the backward pass — `src/nnx/_update_engine.py:267-305`.

`CausalLMTask.token_sums` adds three host syncs per microbatch (valid count, NLL sum on CPU in float64, accuracy) — `src/nnx/lm_tasks.py:476`, `:502-503`.

**LOC** (non-blank, non-comment lines, printed by each script)

| # | research (CORE+MODEL+RLOOP) | NNx today, research module (CORE+MODEL+NNX) | NNx today, native | user decode state | PROPOSED |
|---|---|---|---|---|---|
| 1 | 80 | 82 | 51 (NATIVE+NNX) | — | 11 |
| 2 | 122 | 124 | — | 41 | 10 |
| 3 | 77 | 79 | 61 (NATIVE+NNX) | 25 | 8 |
| 4 | 116 | 133 | — | — | 8 |
| 5 | 93 | 100 | 76 (CORE+NATIVE+NNX) | — | 10 |
| 6 | 88 | 109 | 89 (CORE+NATIVE+NNX) | — | 8 |
| 7 | 85 | 87 | 80 (CORE+NATIVE+NNX) | — | 8 |
| 8 | 77 | 79 | 75 (CORE+NATIVE+NNX) | — | 8 |

**GPU efficiency evidence**
- **SDPA / Flash.**
  - NNx's `MultiHeadCausalAttention` builds an additive float causal mask and passes it as `attn_mask` — `src/nnx/nn/net/transformer_layers.py:159-169`, `:307`, `:208`.
  - In the bundled torch 2.15 headers, `check_for_attn_mask` returns false whenever a mask is present ("Flash Attention does not support non-null attn_mask.") — `…/scratchpad/venv/lib/python3.13/site-packages/torch/include/ATen/native/transformers/sdp_utils_cpp.h:277-284`.
  - The research cores call SDPA with `is_causal=True` and no mask (e.g. `Attn.forward` in `07_mhc.py` / `08_attnres.py`).
  - On CPU, torch 2.15 chose `_scaled_dot_product_flash_attention_for_cpu` for the float mask, for `is_causal` and for a bool mask alike (scratch probe `…/scratchpad/research/map/arch_a/probe2.py`), so the CPU timings cannot show the CUDA difference.
- **compile.** `compile=` is refused for any objective (`ValueError: compile= covers the built-in train step only`), for any non-built-in net, and for non-fp32 precision — `src/nnx/nn/nn_model.py:2238-2250`; `src/nnx/compilation.py:14-18`. Observed for a `ModelSpec` net + objective — `01_gated_attention.out`. `_TokenNLL`'s custom `jvp` also breaks a Dynamo graph — `src/nnx/lm_tasks.py:108-111`.
- **AMP.** bf16 autocast works with a `ModelSpec` net + `CausalLMTask` objective on CPU ("effective: bf16"), with a torch warning that `nn.RMSNorm` cannot use the fused kernel for bf16 input with fp32 weight — `01_gated_attention.out`.
- **Accumulation.** `accumulate_grad(2)` + `grad_clip(1.0)` with the objective: 4 updates for 8 microbatches — `01_gated_attention.out`. MTP terms are normalized per window by token count — `06_mtp.out`.
- **DDP** scope excludes "custom steps or objectives", mixed precision and `compile=` — `src/nnx/distributed.py:70-73`.
- **Algorithmic savings visible on CPU:**
  - GDN recurrent-state decode takes 14.0 ms per 16-token sequence against 28.0 ms for full recompute — `02_gated_deltanet.out`.
  - The MLA latent cache needs 20 floats per token per layer against 64 for the expanded K/V that NNx's cache accepts (3.2× here). At DeepSeek-V3 dimensions the ratio is 71×: 128 heads × (192+128) vs 512+64 — `03_mla.out`.

### Inferences
- NNx's CPU overhead at research scale is a modest constant factor, about 1.1–1.2× per step. Part of it, the loss kernel, buys precision. The rest is engine bookkeeping: per-term syncs, the finite-gradient check, and gradient buffers. On GPU the host syncs matter more than their CPU cost suggests, because each one stops the CPU from queueing kernels ahead. That is an inference: no GPU was available.
- The largest GPU loss for "native" NNx variants is the float-mask attention.
  - A fix: pass `is_causal=True` when there is no cache and no dropout, and no mask for single-token decode.
  - It is an S-size change in `transformer_layers.py:292-311` and should come with any P-TFM-OPTS work.
  - The research modules wrapped by `ModelSpec` keep their own `is_causal` SDPA and do not suffer this.
- Because `compile=` and DDP both exclude objectives, and LM training here requires an objective (the default step cannot train (B, T, V) logits), every method in this set trains eager and single-process in NNx today. A user can still call `torch.compile` on submodules inside the factory (not tested here).
- LOC does not favour NNx today. The PROPOSED APIs would cut user code to about 10 lines because the model and decode code move into NNx; the training-loop code is already gone.

### Gaps
- No CUDA was available. Flash / mem-efficient backend selection, bf16 throughput, host-sync cost, and fla / Triton kernels for GDN or DSA were not measured. The Flash claim rests on the shipped torch header, not on an observed dispatch.
- The engine-overhead attribution among syncs, the finite check and buffer swaps was not profiled.
- Timing on a shared 4-CPU box has ±5–15% noise despite process-time minima. Ratios below about 1.1 should be read as "no measurable difference".

## 5. Does `Callback.on_optimizer_update` fire for the default step, or only for `objective=` runs?

### Takeaway
Only for objective runs. With the default supervised step it fired 0 times over 8 updates. `ctx.update_listeners`, registered from `on_train_begin`, fires on both paths in `NNModel.train` and is the working hook for default-step runs today. `Trainer.train` refuses `update_listeners`.

### Cited Findings
- The docstring says "Called once per committed optimizer update of an objective run — never per microbatch, for an all-masked window or a skipped step" — `src/nnx/nn/callbacks.py:60-66`.
- `_dispatch_update` is attached only when an update engine exists (`if engine is not None: … engine.listeners.append(lambda event: _dispatch_update(...))`) — `src/nnx/nn/nn_model.py:5698-5707`; `_dispatch_update` itself — `:6884-6890`.
- The default step's `report_update` calls `_announce_update`, which runs `ctx.update_listeners` (not `on_optimizer_update`) — `src/nnx/nn/nn_model.py:5656-5690`. The context documents update listeners as "called with this context after every committed optimizer update (default step and objective runs alike)" — `:6921-6927`; also `docs/concepts.md:705-713`.
- `Trainer.train` raises if a callback registers `ctx.update_listeners` and dispatches `on_optimizer_update` only in objective runs — `src/nnx/trainer/trainer.py:280-294`; `docs/concepts.md:711-713`.
- `Objective.after_update(events)` is a third, objective-only hook — `src/nnx/objectives.py:234`.
- Observed (`05_moe_auxfree.out`):
  - objective run: `on_optimizer_update` fired 48 times for 48 committed updates;
  - default step (no objective): fired 0 times over 8 updates, and the bias did not move;
  - default step with `ctx.update_listeners`: fired 8 times, and the bias moved;
  - objective + `accumulate_grad(2)`: 4 times for 8 microbatches.

### Inferences
- A callback that must act per update on every path, such as MoE bias balancing or QK-clip, has to implement both hooks today. That is two code paths and a refusal under `Trainer`. P-STEP-HOOKS removes the split.
- For the LM methods in this set it does not bite, because they train with an objective anyway.

### Gaps
- `Trainer.train` with a multi-optimizer objective was not exercised. Its per-optimizer event fan-out comes from the documentation only.

## 6. Does MTP fit as several loss terms of one `objective=`?

### Takeaway
Yes. An `Objective` returning `LossTerm("token_ce", ce, n)` plus `LossTerm(f"mtp_{k}", ce_k, n_k, weight=λ/D)` per depth trains MTP with exact parity (engine-exact max |Δ| = 0.00e+00). It records each term separately, composes with gradient accumulation (window-normalized by token counts), and reloads with the MTP heads restored. What is missing is packaging: `CausalLMTask` has no MTP option, its eval step scores only the main head, and `TransformerNN` cannot return hidden states.

### Cited Findings
- `LossTerm(name, numerator, denominator, weight=...)` and `ObjectiveResult(terms, record)` — `src/nnx/objectives.py:82`, `:179`, `:202`. The engine normalizes each term per window by its denominator — `src/nnx/_update_engine.py:1-30`.
- The script's objective (`code/arch_a/06_mtp.py:139-160`) reuses `task.split` / `valid` / `token_sums` for the main term and for each depth's shifted targets.
- Observed (`06_mtp.out`):
  - parity: `MTPObjective` 2.53e-05, engine-exact 0.00e+00;
  - per-term record, first: `{'mtp_1': 2.768, 'mtp_2': 2.764, 'nll': 2.771, 'token_accuracy': 0.069}`; last: `{'mtp_1': 0.03, 'mtp_2': 0.006, 'nll': 0.095, 'token_accuracy': 0.973}`;
  - accumulation: "4 committed updates for 8 microbatches; terms normalized per window by token count";
  - reload: "MTP heads restored: True";
  - the depth-1 head predicts token i+2 with accuracy 0.987 on val, and agrees with the main model's next prediction 0.987 of the time (a speculative-acceptance proxy);
  - the validation NLL comes from `CausalLMTask.eval_step` reading `.logits`: 0.1005.
- `TransformerNN.forward` returns only logits — `src/nnx/nn/net/transformer_nn.py:86-101`. The native MTP variant had to re-run the trunk by hand to get the hidden state — `code/arch_a/06_mtp.py:185-197`.

### Inferences
- The `Objective` / `LossTerm` design fits MTP well. Each depth is a term with its own denominator, so masked or shorter targets at deeper depths are normalized correctly.
- A shipped `CausalLMTask.objective(mtp_weight=)` would be about 20 lines plus tests.
- Using MTP heads for speculative decoding is a separate, larger generation feature (P-GEN `speculative="mtp"`), because it needs cache rollback.

### Gaps
- λ scheduling (DeepSeek-V3 lowers λ later in training) was not tested. It would need a term weight that changes over time, for example from a callback.

## 7. Which methods need generation / KV-cache changes?

### Takeaway
Three methods need new cache kinds: Gated DeltaNet/KDA (recurrent state), MLA (latent cache) and DSA (K/V plus indexer keys). MTP needs cache rollback only for speculative decoding. Gated attention, MoE, mHC and AttnRes need no cache change: their per-token K/V caches stay valid, and NNx-style cached decode equals uncached decode in all four. All eight need P-GEN, because `GenerativeNNModel` refuses registered nets. Gated attention would need a cache-validation change only if combined with GQA.

### Cited Findings
- **Cache contract:** `LayerKV = Optional[tuple[Tensor, Tensor]]` — `src/nnx/nn/net/transformer_nn.py:26`; validation requires rank 4, `n_heads` heads, `d_model/n_heads` head dim and equal lengths — `:151-182`.
- **Gated attention:** cached == uncached True inside `TransformerNN` — `01_gated_attention.out`.
- **MoE:** True — `05_moe_auxfree.out`.
- **mHC:** True — `07_mhc.out`.
- **AttnRes:** True — `08_attnres.out`.
- **MTP trunk:** True — `06_mtp.out`.
- **GDN/KDA:** the per-layer cache is `{'conv': (1, 96, 3), 'S': (1, 2, 16, 16)}` for GDN layers and `{'k': (1, 2, 15, 8), 'v': (1, 2, 15, 8)}` for the attention layer. State decode == full recompute True; 14.0 vs 28.0 ms per sequence — `02_gated_deltanet.out`. These shapes do not fit the rank-4 K/V contract.
- **MLA:**
  - latent cache `{'c_kv': (1, 15, 16), 'k_rot': (1, 1, 15, 4)}`, and latent decode == full recompute True;
  - NNx refuses a latent entry: `ValueError: past_kvs layer 0 key/value tensors must be rank 4`;
  - the expanded K/V workaround passes, but holds 64 floats per token per layer instead of 20 — `03_mla.out`.
- **DSA:** decode needs K/V plus the indexer's keys for top-k selection. The script decodes by full recompute — `04_dsa.py:206`; `04_dsa.out` "sparse top-6 decode … True".
- **GQA:** a cache with fewer KV heads than `n_heads` is refused ("head count must be") — `src/nnx/nn/net/transformer_nn.py:169`.

### Inferences
- P-STATE-CACHE with four cache kinds (`KVCache`, `LatentKVCache`, `RecurrentCache`, `IndexedKVCache`) covers this set.
- The existing sliding-window refill (re-prefill from the last `max_seq_len` tokens; `src/nnx/nn/generative_nn_model.py:395-400`) is correct for every kind. For pure recurrent layers it forgets state beyond the window, which should be documented rather than "fixed", since hybrid models still have attention layers bounded by `max_seq_len`.

### Gaps
- Batched generation with ragged prompts, and cache reordering for beam search, were not considered. NNx generates batch 1 (`src/nnx/nn/generative_nn_model.py:395-403`).

## 8. Final NNx-fit grade per method

### Takeaway
All eight are **A to train today** through a registered factory and `CausalLMTask`, with exact engine parity. Because generation needs a hand loop, the end-to-end grade (train + reload + generate through NNx) is A− for those with plain caches and C for the three needing new cache kinds. Getting first-class `NNTransformerParams` support is B for six methods and C for GDN/KDA and DSA (new mixers, cache kinds and optional kernels).

Grade scale (the shared rubric, `research_generative_representation_science.md:5`):
- A: works today with NNx APIs;
- B: small NNx addition;
- C: major change;
- D: out of scope.

"A−" here means A, but with a hand-written decode loop instead of `GenerativeNNModel.generate`.

### Cited Findings
| # | Method | Train today | Generate today | First-class (size) | Evidence |
|---|---|---|---|---|---|
| 1 | Gated attention | A | A− (hand loop; native `TransformerNN` KV cache works) | B (S; M with GQA + qk_norm) | `01_gated_attention.out` |
| 2 | Gated DeltaNet / KDA | A (reference scan; NNx ×1.00–1.08) | C (user state decode only) | C (L: mixer + `RecurrentCache` + optional fla kernels) | `02_gated_deltanet.out` |
| 3 | MLA | A | A− with expanded K/V; C for the latent cache | B for the module (M); C for the latent cache | `03_mla.out` |
| 4 | DSA | A (3 chained runs, freeze, phase objective) | C (no indexer-key cache) | C (L: module + objective option + phase helper + cache + kernels) | `04_dsa.out` |
| 5 | DeepSeekMoE + aux-free | A (objective runs; `update_listeners` for the default step) | A− | B (M; shipped callback + P-STEP-HOOKS) | `05_moe_auxfree.out` |
| 6 | MTP | A (multi-term objective) | A− (main head); C for speculative decoding | B (M) | `06_mtp.out` |
| 7 | mHC | A | A− (own module with NNx cache protocol) | B (M; residual protocol + P-NAMED-PARAMS) | `07_mhc.out` |
| 8 | Block AttnRes | A | A− | B (M) | `08_attnres.out` |

### Inferences
- The highest-leverage NNx changes for this set:
  - **P-GEN** turns every "A−" generation grade into A;
  - the **residual / mixer protocol** in P-TFM-OPTS turns methods 1, 5, 6, 7 and 8 into config options;
  - **P-STATE-CACHE** is what separates C from B for 2, 3 and 4.
- The current grades agree with the earlier desk assessment (`research_architecture_optimization.md:911-932`) and now rest on executed code. Two changes from that table:
  - DSA moves from B to "A to train" (the phase recipe works with public API);
  - MoE aux-free is "A to train", conditional on objective runs or `update_listeners`.

### Gaps
- Grades reflect tiny-scale CPU behaviour. Kernel availability and GPU throughput could lower the practical grade of 2 and 4 at real scale.
