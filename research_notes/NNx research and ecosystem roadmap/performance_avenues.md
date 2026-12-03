# NNx performance avenues: what exists, measured overhead, ranked catalogue, and scale strategy

Scope: NNx develop `5235014f` (read-only checkout at `$SCRATCH/nnx-develop`, cited below as `src/nnx/...:line`), torch 2.15.0 (venv build `2.15.0+cu132`, run CPU-only), research date 2026-12-03.
`$SCRATCH` = `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad`. All benchmark scripts are in `$SCRATCH/research/perf/` and their raw outputs in `$SCRATCH/research/perf/work/`.
Facts read from the installed torch 2.15 source are cited as "local torch 2.15 source, `<path>`" (files under `$SCRATCH/venv/lib/python3.13/site-packages/torch/`).

**Measurement setup (applies to every number in §2):** Intel(R) Xeon(R) Processor @ 2.10GHz (KVM guest, CPUID family 6 model 207, flags include `avx512_bf16`, `amx_bf16`, `amx_int8`), 4 vCPUs, Python 3.13.18, torch 2.15.0+cu132 (no GPU), `torch.backends.cpu.get_cpu_capability() == "AVX512"`, `NNX_TQDM_DISABLE=1`. **The box was shared with other agents' CPU-heavy jobs (load average 9–19 during the runs)**, so: (a) torch intra-op threads were set to **1** for all reported numbers (`NNX_BENCH_THREADS` default in `common.py`); (b) the headline metric is **main-thread CPU time per step** (`time.thread_time()`), which is robust to being descheduled, with wall-clock min/median also given; (c) configs were run **round-robin** across repeats so contention hits all alike. A first attempt with 4 intra-op threads was discarded: under that load, OpenMP oversubscription inflated `run_backward` to ~29 ms/call and raw-loop steps to as much as 38 ms (raw max 38,666 µs vs min 689 µs), which is noise, not NNx.

---

## 1. What does NNx already have for performance? (inventory, with path:line)

### Takeaway
NNx has a careful, correctness-first performance surface — opt-in `torch.compile` with recorded outcomes, an explicit FP32/FP16/BF16 policy, single-node FP32 DDP, a forward-only benchmark/profiler, a concat-based KV cache, torchao INT8 weight-only quantization — but each is deliberately narrow (compile = FP32 + default step only; DDP = FP32, no compile, no AMP; generation = batch 1, eager), and the hot training step contains costs that a hand-written loop does not pay (per-batch scikit-learn metrics, several host reads, a per-parameter gradient rescale). Nothing in NNx targets kernels (Flash/Flex/Liger/CCE), fused optimizers, sharding (FSDP2/TP/CP), FP8, activation checkpointing of its own nets, or data-loader throughput.

### Cited Findings
**Compilation (`src/nnx/compilation.py`)**
- `CompileSpec(backend="inductor", mode, fullgraph, dynamic, on_failure)`; modes accepted: `default`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs` — `src/nnx/compilation.py:78`, `:97-129`.
- Scope is "Built-in nets (not graph nets or custom modules), full precision (FP32: no autocast), the default train step (no `train_step_fn` or `objective`)… Distributed (DDP) and quantized training are not covered, and **no speedup is guaranteed**" — `src/nnx/compilation.py:14-21`; enforced in `_compile_session` (`src/nnx/nn/nn_model.py:2223-2258`: "compile= covers the built-in train step only…", "compile= covers full-precision (fp32) forwards only").
- Whole-module compile: `torch.compile(net, backend=..., **spec.options())` — `src/nnx/compilation.py:395`. The compiled wrapper is per-fit and never assigned to `model.net` (keys stay free of `_orig_mod.`) — `src/nnx/compilation.py:6-13`.
- **Every compiled training forward** takes a `_Snapshot` (CPU RNG state, CUDA `get_rng_state_all()`, MPS RNG, buffer clones for mutated buffers) and enters `_strict_recompiles(...)` (a `torch._dynamo.config.patch`) — `src/nnx/compilation.py:412-417`, `:318-365`. The inference/benchmark session explicitly avoids this ("patching dynamo's config costs more than a small forward") — `src/nnx/compilation.py:564-569`, `:586-596`.
- Graph-break count and capture recorded on `CompileRecord` (`src/nnx/compilation.py:155-214`); docs: `docs/concepts.md` §28 (line 3649 ff.); `docs/capabilities.md:61-66`.

**Precision (`src/nnx/precision.py`)**
- Modes `fp32`, `fp16` (autocast + `GradScaler`, CUDA), `bf16` (autocast, CPU and bf16-capable CUDA) — `src/nnx/precision.py:10-16`, `:56-61`. Parameters always stay FP32 ("autocast only — never `model.half()`") — `:20-23`.
- Not covered: `nnx.lr_finder`, `nnx.diffusion.sampling`, generation; TF32 "reported (never set)" — `src/nnx/precision.py:30-32`, `:64-69`, `:154-176`.
- `precision_support`: only CPU fp32/bf16 verified; MPS reduced modes reported unsupported — `src/nnx/precision.py:374-386`.
- Scaler-free bf16 checks gradient finiteness every update (one host sync per device) — `src/nnx/nn/nn_model.py:1927-1936`, `src/nnx/_update_engine.py:522-540`.

**Distributed (`src/nnx/distributed.py`)**
- Single-node DDP under `torchrun`, exact global batches, agreed failures, one writer — `src/nnx/distributed.py:1-60`.
- "Scope: one node, FP32, the default train and validation steps, one optimizer… Out: multi-node or elastic runs, FSDP / DeepSpeed, mixed precision, `compile=`, custom steps or objectives…" — `src/nnx/distributed.py:71-74`.
- "Global records cost one gather of every batch's outputs and targets per step… sized for supervised models, not for huge vocabularies" — `src/nnx/distributed.py:66-68`; implemented in `_global_records` (`src/nnx/nn/nn_model.py:2122` ff.) plus a per-step agreement gather (`_agreed_step_checks`, `src/nnx/nn/nn_model.py:2053`).
- The sharded train loader rebuilds a `DataLoader` each epoch with `num_workers=0` — `src/nnx/distributed.py:420-429`.
- `DDP(find_unused_parameters=False)` is the only knob — `src/nnx/distributed.py:474-486`; DDP constructed at `src/nnx/distributed.py:570-578`.
- NNx's own docs route sharded/multi-node work elsewhere: "Multi-node, elastic or sharded training (FSDP / DeepSpeed) | **Lightning** or **Accelerate**" and "If you need multi-node, elastic or sharded training, NNx is the wrong tool today." — `docs/comparison.md:21`, `:60`, `:64`.

**Training step and update engine**
- `default_train_step` — `src/nnx/nn/nn_model.py:3205-3376`: zero_grad, autocast around forward+loss only, backward, optional unscale/clip/finite check, `optimizer.step()`, then a per-batch record.
- Per-batch record without a task: `_classification_edp_for_loss` → `classification_edp` → `NNEvaluationDataPoint.of` → **scikit-learn `accuracy_score`, `f1_score`, `recall_score`, `precision_score` on `.cpu().numpy()` copies, every training batch** — `src/nnx/nn/nn_model.py:1849-1877`, `src/nnx/_metrics.py:145-163`, `src/nnx/nn/params/nn_evaluation_data_point.py:142-176`.
- Per-batch record with `TaskSpec.categorical`: the step calls `adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))` (`src/nnx/nn/nn_model.py:3361-3367`), which returns the unbounded `_CategoricalAccumulator` → the same sklearn `NNEvaluationDataPoint.of` (`src/nnx/tasks.py:625-656`). NNx already ships a bounded confusion-count accumulator, `_CategoricalCounts` (FEAT-020), used only when `bounded=True` — `src/nnx/tasks.py:625-627`, `:657-681`.
- Host reads in the step: `float(train_loss)` before backward (`src/nnx/nn/nn_model.py:1623-1633`), `float(valid_target.numel())` after boolean indexing (`:1702-1704`), `torch.equal(target, target.round())` for regression losses (`:1825`), categorical target range check `torch.aminmax(...).tolist()` "one device sync" (`src/nnx/tasks.py:600-601`), `int(valid.sum())` and `.cpu().numpy()` in the accumulator (`src/nnx/tasks.py:633-637`); objectives: "one host sync per term" (`src/nnx/_update_engine.py:218`); LM task: `bool(bad_inputs.any())`, `bool(bad_targets.any())`, `float(nll)`, `int(correct)` per microbatch (`src/nnx/lm_tasks.py:388-397`, `:502-503`).
- The default step back-propagates `loss * N` and then rescales every gradient with a Python loop `for p in module.parameters(): p.grad.mul_(factor)` — even for a one-batch window — `src/nnx/nn/nn_model.py:1730`, `:3332-3339`, `:1939-1942`.
- Callbacks are epoch-level only (`on_{train,epoch}_{begin,end}`) — `docs/capabilities.md` ("Callbacks"), loop at `src/nnx/nn/nn_model.py:5760-5960`; a `TrainStepContext` dataclass and an `NNIterationDataPoint` are built per batch (`:5800-5836`).

**Optimizers**
- `Optims` builds `optim.SGD/Adam/AdamW` with no `fused=`/`foreach=` argument — `src/nnx/nn/enum/optims.py:121-164`. Any other optimizer can be a registered factory (`docs/capabilities.md`, "Optimizers").
- In torch 2.15 the default when neither flag is set is foreach (CUDA/XPU/MTIA only), never fused: "we default to foreach and pass False to use_fused… give the fused impl bake-in time before making it the default, even if it is typically faster" — local torch 2.15 source, `optim/adam.py:930-936`; fused kernels are supported on `mps, cuda, xpu, hpu, cpu, mtia` — `utils/_foreach_utils.py:13-23`; foreach is not a CPU default (`:8-10`).

**Attention / transformer / generation**
- `TransformerNN` (LLaMA-style RMSNorm/RoPE/SwiGLU, fused QKV) states "FlashAttention v3 / tensor parallelism / multi-node training are out of scope" — `src/nnx/nn/net/transformer_layers.py:1-16`.
- Attention passes an **explicit additive float mask** to SDPA: `F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)` — `src/nnx/nn/net/transformer_layers.py:208`; the mask is rebuilt per layer per call with `zeros`+`triu`+`masked_fill` — `:159-169`, `:306-309`; any attention dropout switches to a manual math path — `:210-230`.
- torch 2.15's CUDA library refuses Flash for masked calls: the string "Flash Attention does not support non-null attn_mask." is in local `lib/libtorch_cuda.so` (also "Flash attention does not support the is_causal flag when seqlen_q != seqlen_k.").
- KV cache = `torch.cat` of past and new k/v each token — `src/nnx/nn/net/transformer_layers.py:299-302`; `GenerativeNNModel` generation is batch-1 (`sample_next_token` requires shape `(1, vocab)`), eager, under `torch.no_grad()`, with ~4 host reads per sampled token and a full-continuation `tokenizer.decode` per token when stop strings are set — `src/nnx/nn/generative_nn_model.py:269`, `:338-412`; `src/nnx/generation/sampling.py:33-63`. Concepts §28: "`generate` is always eager."
- ViT uses SDPA without a mask — `src/nnx/nn/net/vit_nn.py:76`.
- The LM loss is a custom autograd function `_TokenNLL` (fp32 logsumexp, one (n,V) gradient buffer) whose docstring notes "Dynamo does not trace a custom `jvp`, so `torch.compile` breaks the graph here" — `src/nnx/lm_tasks.py:91-139`.
- `MoELinear` iterates `top_k × num_experts` in Python; "Production-scale MoE (… expert parallelism across GPUs…) is **out of scope**" — `src/nnx/nn/moe.py:1-30`.

**Memory**
- Gradient accumulation exists (`accumulate_grad_batches`, exact token/sample weighting) — `src/nnx/nn/nn_model.py:3226-3238`, `src/nnx/_update_engine.py:1-48`.
- Activation checkpointing is used only inside `nnx.ranking` (`torch.utils.checkpoint`, `src/nnx/ranking.py:57`, `:238`), not offered for `TransformerNN`/ViT.
- No CPU offload, 8-bit optimizer, ZeRO or sequence packing code in `src/nnx` (grep for `pin_memory|persistent_workers|non_blocking|fused|flex_attention|checkpoint_sequential` returned only the ranking use and an lr_finder note).

**Data**
- NNx dataset helpers build `DataLoader(shuffle=True, dataset=..., batch_size=...)` with default `num_workers=0`, `pin_memory=False` — `src/nnx/nn/dataset/nn_dataset.py:156-172`, `nn_tabular_dataset.py:465-478`, `nn_preference_dataset.py:221-231`; device transfer is `value.to(device)` without `non_blocking` — `src/nnx/nn/nn_model.py:2670-2674`, `:6556-6559`. Worker seeding helper exists — `src/nnx/seeding.py:318`.
- `set_seed` (called by `train()` whenever `seed=` is given, `src/nnx/nn/nn_model.py:5327-5330`) sets `cudnn.deterministic=True, cudnn.benchmark=False` unconditionally — `src/nnx/seeding.py:71-76`.

**Quantization / export / tooling**
- `nnx.quantize.quantize_int8` (torchao INT8 weight-only PTQ), QAT 8da4w, 2:4 sparsity via torchao — `docs/capabilities.md` §5.
- Experimental GGUF export writes `general.architecture = "nnx_transformer"`, "which stock llama.cpp, Ollama, and LM Studio do not implement" — `docs/gguf.md:1-12`. No vLLM/SGLang handoff in `src/nnx` (grep).
- `nnx.benchmarking`: `benchmark_forward`, `compare_compile`, `profile_forward` — forward-only, eval mode, `no_grad` ("Nothing here trains") — `src/nnx/benchmarking.py:1-35`. No train-step benchmark and no performance-regression test.
- `torch.inference_mode` is used nowhere in `src/nnx` (grep count 0).

### Inferences
- The narrowness is principled (provenance and exactness first), but it means the standard "fast path" recipe — bf16 autocast + `torch.compile` + fused AdamW + Flash attention + sync-free step — cannot be assembled inside NNx today: compile refuses bf16 and objectives, DDP refuses both, the attention mask blocks Flash, and the step synchronizes several times.
- The single most expensive thing in NNx's step for small models is not PyTorch at all but scikit-learn input validation, run on every batch (quantified in §2).

### Gaps
- Not checked: `nnx.diffusion`, `nnx.embeddings` contrastive trainer, graph nets and `Trainer` (multi-optimizer) loops for their own per-step costs; they likely share the record/metric path but this was not measured.
- Whether CUDA `get_rng_state_all()` in the compile snapshot forces a device sync was not verifiable without a GPU.

---

## 2. Measured: NNx per-step overhead vs a hand-written PyTorch loop, and where it goes

### Takeaway
On a tiny MLP (batch 32), an NNx step costs **~5.8 ms of CPU vs ~0.64–0.72 ms for an equivalent hand-written loop — ~8–9.5× slower, +5.1–5.5 ms/step**, for all three NNx paths (default step, `TaskSpec`, objective). **~87–89% of NNx's step is scikit-learn computing accuracy/F1/recall/precision on every training batch**; switching the task record to NNx's own existing bounded confusion-count accumulator cuts the step to 1.33 ms (+0.61 ms, 1.86×), and removing per-step metrics entirely leaves +0.24 ms (1.34×). On a compute-bound small transformer the overhead is ~+9–11 ms on ~78–86 ms (**1.11–1.14×**). `torch.compile` through NNx works on CPU (inductor, full graph, 0 breaks): it speeds the transformer **1.17×** (raw loop: 1.22×) but slows the MLP; NNx's compile wrapper adds **~139 µs per forward call**.

### Cited Findings
All rows: CPU above, 1 intra-op thread, Adam lr 1e-3, `DataLoader(TensorDataset, shuffle=True)` iterated identically by both loops. Per-step = epoch-loop time / steps (NNx: between `on_epoch_begin` and `on_epoch_end` of a timing callback; raw: around the same DataLoader loop). Epoch 0 discarded as warm-up; 3 epochs × 3 repeats (round-robin) → n = 6 epoch samples per config. "raw_min" = zero_grad/forward/CE/backward/step; "raw_typical" = raw_min + `loss.item()` NaN check per step.

**(a) Tiny MLP — `FeedFwdNN` 8→32→16→3 ReLU, batch 32, 300 steps/epoch.** Command: `cd $SCRATCH/research/perf/work && PYTHONPATH=$SCRATCH/nnx-develop/src $SCRATCH/venv/bin/python ../bench_overhead.py mlp 3 raw_min,raw_typical,nnx_default,nnx_task,nnx_objective` (output `work/mlp_eager.txt`):

| config | CPU µs/step median (min) | wall µs/step min | best steps/s | overhead vs raw_typical (CPU) |
|---|---|---|---|---|
| raw_min | 673.6 (609.8) | 609.8 | 1640 | +30 µs (1.05×) |
| raw_typical | 643.2 (637.3) | 637.3 | 1569 | — |
| nnx_default (no task) | 5826.3 (5557.6) | 5745.2 | 174 | **+5183 µs (9.06×)** |
| nnx_task (`TaskSpec.categorical(3)`) | 6119.9 (5640.7) | 5947.5 | 168 | **+5477 µs (9.51×)** |
| nnx_objective (`supervised_objective()` + task) | 6037.2 (5548.3) | 5587.3 | 179 | **+5394 µs (9.39×)** |

NNx fixed (non-loop) cost per `train()` of 3 epochs (run reservation, history, checkpoints, commits): median 0.367 s, min 0.225 s over 9 fits.
Replication run (`work/mlp_compile.txt`, same setup): raw_typical 713.1 µs; nnx_default 5860.5 µs (+5147, 8.22×); nnx_task 5805.6 µs (+5093, 8.14×).

**(b) Profile of the NNx step (cProfile, 600 steps).** Command: `../profile_step.py task` and `../profile_step.py default` (outputs `work/prof_task.txt`, `work/prof_default.txt`; cProfile inflates Python-heavy code, so use the proportions):
- Task path: `default_train_step` cumulative 13.69 s, of which `tasks.py:640 result` → `NNEvaluationDataPoint.of` → sklearn = **11.97 s (87%)**. Inside sklearn: `precision_recall_fscore_support` 9.84 s, `_check_targets` 5.86 s, `check_array` 5.26 s over 30,600 calls, narwhals dataframe-type probes 3.70 s, `type_of_target` 3.69 s.
- Default path: `default_train_step` 12.59 s, of which `_classification_edp_for_loss` → `classification_edp` = **11.18 s (89%)**.
- Everything else in the step (forward, loss, backward, Adam) was ~1.6 s of the 13.7 s.
- Unprofiled micro-benchmark (`../micro.py`, `work/micro.txt`, thread CPU time): `classification_edp` on a 32-row, 3-class batch: **median 4,390 µs** (min 3,833); on 1,024 tokens × 256 classes: 5,981 µs; the equivalent on-device `(y == yh).sum()`: 4.8 µs.

**(c) What fixing it buys (what-if, monkeypatched in the benchmark process only).** Command: `../bench_patched.py 3` (output `work/patched.txt`):

| config | CPU µs/step median (min) | overhead vs raw (CPU) |
|---|---|---|
| raw_typical | 715.4 (656.3) | — |
| nnx_task (as shipped) | 5704.1 (5504.6) | +4989 µs (7.97×) |
| nnx_task with NNx's own bounded `_CategoricalCounts` accumulator (`bounded=True` when no `extra_metrics`) | **1329.0 (1283.2)** | +614 µs (1.86×) |
| nnx_default with the per-batch record stubbed to a torch accuracy | **959.6 (926.2)** | +244 µs (1.34×) |

Residual ~250 µs (profile `work/prof_residual.txt`, metrics stubbed): per-step `NNIterationDataPoint` state round-trips (`from_state`/`_edp_state`/`_collect`, `src/nnx/nn/params/nn_iteration_data_point.py:78-117`), the Python gradient-rescale loop `_scale_gradients` (`src/nnx/nn/nn_model.py:1939`), `_loss_normalization_weight` (boolean-index + `numel`), `_finite_training_loss_value` (`float(loss)`), `TrainStepContext` construction.

**(d) Small transformer — `TransformerNN` vocab 256, 4 layers, 4 heads, d_model 128, ffn×4, T = 64, batch 16 (1,024 tokens/step), 30 steps/epoch.** Commands: `../bench_overhead.py tfm 3 <configs>` (outputs `work/tfm_eager.txt`, `work/tfm_lm.txt`, `work/tfm_compile.txt`). `TaskSpec` on `Nets.TRANSFORMER` is refused ("task adapters drive (N, C) supervised outputs; language-model tasks on Nets.TRANSFORMER are out of scope"), so the LM path is `objective=CausalLMTask(vocab_size=256, alignment="pre_shifted").objective()`.

| config | CPU ms/step median (min) | vs raw_typical (same run) |
|---|---|---|
| raw_typical (run tfm_lm) | 79.4 (75.6) | — |
| nnx_default (run tfm_lm) | 90.5 (81.8) | +11.2 ms (1.14×) |
| nnx_lmtask (CausalLMTask objective) | 89.1 (84.2) | +9.7 ms (1.12×) |
| raw_bf16 (CPU autocast bf16) | 90.3 (85.2) | 1.14× **slower** than fp32 |
| nnx_bf16 / nnx_lmtask_bf16 | 100.6 / 89.6 | 1.27× / 1.13× |
| raw_typical (run tfm_compile) | 78.0 (75.8) | — |
| nnx_default (run tfm_compile) | 87.9 (86.5) | +9.9 ms (1.13×) |
| **raw_compiled** (`torch.compile(net)`) | **64.0 (60.2)** | 0.82× (1.22× faster) |
| **nnx_compiled** (`compile=CompileSpec()`) | **75.2 (69.4)** | 0.96× (1.17× faster than NNx eager) |

The run's metadata recorded `effective: compiled, capture: full, graph_breaks: 0, backend: inductor` (`work/runs/82d7d30a.../metadata.yaml`). NNx fixed cost per 3-epoch fit: ~1.0 s.
bf16 at this size (d_model 128, 1 thread) was not a win on this AMX-capable CPU; the first eager run (`tfm_eager.txt`) gave raw_typical 86.4 ms vs raw_bf16 95.9 ms CPU.

**(e) torch.compile through NNx on the MLP** (`work/mlp_compile.txt`): raw_compiled 780.4 µs vs raw eager 713.1 µs (compile is **slower**, 1.09×, for an overhead-bound 3-layer MLP); nnx_compiled 6170 µs vs nnx_default 5860.5 µs (+310 µs); nnx_task_compiled 6032 µs. Compiling succeeded (no `CompileFailed`).
**(f) NNx compile-wrapper cost per call** (`../micro_compile.py`, `work/micro_compile.txt`, MLP fwd+bwd, CPU time): eager 171 µs; `torch.compile(net)` called directly 222 µs; `_CompileSession.forward` **361 µs → +139 µs per call**, record `compiled`.
**(g) Optimizer step** (`../micro_optim.py`, `work/micro_optim.txt`, the transformer's 30 tensors / 0.82 M params, Adam): default (for-loop on CPU) **2,037 µs**; `foreach=True` 2,220 µs; **`fused=True` 821 µs (2.5× faster)**.
**(h) SDPA explicit mask (NNx today) vs `is_causal=True`**, CPU fp32 fwd+bwd, B=8 H=4 D=32 (`../micro.py`, `work/micro.txt`): T=64 1.30 vs 1.13 ms (1.15×); T=256 11.63 vs 13.96 ms (0.83×, noisy); **T=1024 168.8 vs 111.1 ms (1.52×)**; outputs identical (max |diff| 0.0).
**(i) Generation** (`../bench_generate.py 200`, `work/gen.txt`): 4-layer d128 `TransformerNN`, BPE vocab 256, `max_seq_len` 512, 200 new tokens, top-k 50, 3 repeats: `use_cache=True` **535 tok/s (1.87 ms/token)**; `use_cache=False` 223 tok/s (4.49 ms/token). Profile of the cached path: the causal mask is rebuilt per layer per token (800 `masked_fill` + 800 `triu` for 200 tokens), `apply_rotary` 13% of time, `torch.cat` cache growth 1,592 calls.

### Inferences
- For small models (tabular/MLP/small CNN classifiers — much of NNx's audience), **NNx is ~8–9× slower per step than a plain loop, entirely because of per-batch metric bookkeeping**; the fix is mostly already written (`_CategoricalCounts`) and is a one-line change for the task path. This dwarfs anything compile or kernels could give such users.
- For compute-bound models the NNx tax is ~10–14% on CPU; on a GPU the relative tax is likely **larger**, because each `.cpu()`/`float()`/`.item()` in the step stalls the CPU until the GPU drains (§3, avenue 2), and the sklearn time (≈4–6 ms) becomes a larger share of a faster GPU step. (Inference — not measured: no GPU.)
- NNx's compile wrapper (+139 µs/call) is affordable for a transformer (~70 ms step) but cancels compile's benefit for small models; the snapshot is only needed until the first compiled forward and backward have proven themselves.
- `reduce-overhead` (CUDA graphs) is accepted by `CompileSpec` but cannot deliver its benefit while the step performs host reads and Python work between forward and backward; it only graphs the forward.

### Gaps
- No GPU here: GPU per-step overhead, sync cost, Flash vs mem-efficient SDPA and fused-AdamW gains are from sources, not measured.
- Results are from a contended shared box; CPU-time metrics are robust to descheduling but not to cache/memory-bandwidth interference. Re-run `bench_overhead.py` on a quiet machine before quoting absolute steps/s.
- Did not measure validation (`evaluate()` is per-epoch and sklearn runs once on the concatenated arrays — cheaper per sample), DataLoader workers, or MPS.
- The per-step overhead with `extra_metrics` set (which forces kept arrays) was not measured.

---

## 3. Ranked catalogue of performance avenues

### Takeaway
Ranked by (expected gain × share of NNx users affected) / effort, the top of the list is NNx-internal hygiene, not new technology: (1) take per-batch sklearn metrics off the hot path, (2) make the step sync-free, (3) let SDPA pick Flash (`is_causal`), (4) fused optimizers, (5) make compile cheap and composable with bf16/objectives. Kernel libraries (Liger/CCE/FlexAttention), quantized/static-cache generation and memory tools follow; FSDP2/TP/CP/FP8 matter only for large-scale users and are better delegated.

### Cited Findings
External evidence per avenue (hardware in brackets):
- **Compile / CUDA graphs / compiled autograd**
  - Regional compilation of repeated blocks cut cold-start compile time from 29.71 s to 1.75 s in one version of the official recipe (11.19 s → 1.08 s in another) [hardware not stated] — [PyTorch regional compilation recipe](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html); the 2.15 guide shows `@torch.compiler.nested_compile_region` — [Reducing compile time (2.15)](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.reducing_compile_time.html). Local torch 2.15 source has `nested_compile_region` (`compiler/__init__.py:919`) and in-place `nn.Module.compile()` (`nn/modules/module.py:3057-3066`, sets `_compiled_call_impl`, so state-dict keys are unchanged).
  - gpt-fast: compile with CUDA graphs gave ">4x" over its eager baseline, ~107 tok/s for a 7B fp16 model [A100-80GB] — [PyTorch blog, Accelerating Generative AI part 2](https://pytorch.org/blog/accelerating-generative-ai-2/) (2023, stale).
  - CUDA graphs only help when launch overhead dominates; >1/3 of CUDA graphs hurt performance in the applications PyGraph analysed — [PyGraph, arXiv 2503.19779](https://arxiv.org/abs/2503.19779); `.item()` and data-dependent control flow fragment graphs — [NVIDIA sync-free code guide](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/sync-free-code.html).
  - Compiled autograd (since 2.4) captures a larger backward graph; "under active development"; benefit is model-dependent and no benchmark numbers are published in the tutorial — [Compiled Autograd tutorial](https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html).
  - CPU inductor: FP32 single-socket geomean speedups 1.39× TorchBench / 1.20× HF / 1.73× TIMM; bf16 1.81× / 1.25× / 2.35× (inference, Xeon, PyTorch 2.1 era — stale) — [PyTorch blog, accelerated CPU inference](https://pytorch.org/blog/accelerated-cpu-inference/), [Intel article](https://www.intel.com/content/www/us/en/developer/articles/technical/accelerated-cpu-inference-with-pytorch-inductor.html). Measured here: 1.22× (raw) / 1.17× (NNx) for training a small transformer on CPU (§2d).
- **Attention kernels**
  - FlashAttention-3: 1.5–2.0× over FA2 in FP16 forward, up to 740 TFLOPs/s (75% utilization); FA2 reaches only ~35% on H100 [H100] — [arXiv 2407.08608](https://arxiv.org/abs/2407.08608), [PyTorch FA3 blog](https://pytorch.org/blog/flashattention-3/) (NeurIPS version reports up to 840 TFLOPs/s BF16 — versions differ).
  - FlashAttention-4: up to 1.3× over cuDNN 9.13 and 2.7× over Triton, up to 1,613 TFLOPs/s BF16 (71%) [B200] — [arXiv 2603.05451](https://arxiv.org/abs/2603.05451).
  - torch 2.15 exposes `activate_flash_attention_impl` with "FA3"/"FA4" registrations; the FA4 module is marked "UBER PROTOTYPE!!!", requires CUDA compute capability 9.0 or 10.0, fp16/bf16 and `dropout_p == 0` — local torch 2.15 source, `nn/attention/__init__.py:19-28`, `nn/attention/_registry.py`, `nn/attention/_fa4.py:1`, `:93-160`.
  - FlexAttention: "competitive" with handwritten kernels; for variants FlashAttention lacks (e.g., sliding window) 5.49–8.00× over SDPA — [FlexAttention paper, arXiv 2412.05496](https://arxiv.org/abs/2412.05496), [PyTorch FlexAttention blog](https://pytorch.org/blog/flexattention/); FA4 backend for Flex: 1.2–3.2× over the Triton Flex backend on compute-bound workloads — [PyTorch blog, FlexAttention + FA4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/).
  - `torch.nn.attention.varlen_attn()` (ragged/packed sequences, fwd+bwd, compile-able, FA2 backend) shipped in PyTorch 2.10 — [PyTorch 2.10 release blog](https://pytorch.org/blog/pytorch-2-10-release-blog/); present in local torch 2.15 (`nn/attention/varlen.py:348`).
  - Flash in SDPA refuses a non-null `attn_mask` (local `libtorch_cuda.so` string, §1).
- **Fused kernels for LLM training**
  - Liger Kernel: on average +20% training throughput and −60% GPU memory vs Hugging Face models — [arXiv 2410.10989](https://arxiv.org/abs/2410.10989); in torchtune, 47% lower peak memory with marginal throughput change [Llama-3.2-1B, batch 256] — [PyTorch blog, peak performance minimized memory](https://pytorch.org/blog/peak-performance-minimized-memory/).
  - Cut Cross-Entropy: loss memory 24 GB → 1 MB and classifier-head training memory 28 GB → 1 GB for Gemma 2 (2B); batch 1.5× (Llama 2 13B) to 10× (GPT-2, Gemma 2 2B) larger without speed or convergence loss — [arXiv 2411.09009 (ICLR 2025 oral)](https://arxiv.org/abs/2411.09009).
  - Unsloth claims 2× training speed and >70% (8B) / >75% (70B) VRAM reduction vs HF+FA2 [80 GB H100/Blackwell] — [Unsloth benchmarks](https://unsloth.ai/docs/basics/unsloth-benchmarks.md) (vendor claim).
- **Optimizers**
  - torch keeps fused opt-in although "typically faster" (local source above); measured here 2.5× faster Adam step on CPU with `fused=True` (§2g).
  - 8-bit optimizers keep 32-bit-level performance with 8-bit states (ICLR 2022) — [arXiv 2110.02861](https://arxiv.org/abs/2110.02861); bitsandbytes docs: "75% less GPU memory" for fine-tuning, but no help for activation-heavy models — [bitsandbytes optimizers docs](https://huggingface.co/docs/bitsandbytes/en/optimizers).
- **Precision**
  - Mixed precision 1.5–5.5× over FP32 on V100 and a further 1.3–2.5× on A100 (cited from Huang et al.) — [PyTorch blog, mixed precision](https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/).
  - Float8 + FSDP2: up to 50% throughput over FSDP1 bf16 (18% 1.8B, 28% 8B, 50% 70B) [128–512 H100] — [PyTorch blog, float8 + FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/); 1.50× for Llama3-70B on 128 H100, ~20% of it from float8 all-gather — [dev-discuss, float8 all-gather](https://dev-discuss.pytorch.org/t/enabling-float8-all-gather-in-fsdp2/2359); ~1.24× FP8 tensorwise + compile vs BF16 + compile [8×H100, Llama 3.1 8B, 8k seq], and "torch.compile is essential" — [NeMo AutoModel FP8 docs](https://docs.nvidia.com/nemo/automodel/latest/development/fp8-training).
  - MXFP8: 1.22–1.28× over BF16 at 1,856 B200 GPUs (Llama3-70B) — [PyTorch blog, MXFP8 on Crusoe B200](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/); up to 41% with DeepEP for DeepSeek-V3 on 256 B200, but small-GEMM MoEs can be neutral/negative — [PyTorch blog, MXFP8 + DeepEP](https://pytorch.org/blog/enabling-up-to-41-faster-pre-training-mxfp8-and-deepep-for-deepseek-v3-on-b200-with-torchtitan/).
  - Measured here: CPU bf16 autocast was 1.14× slower than FP32 for the small transformer (§2d).
- **Inference**
  - Static KV cache + `torch.compile(mode="reduce-overhead", fullgraph=True)`: "up to 4x" faster forward [7B, A100]; recompiles when batch size or max length change — [HF Transformers LLM optimization guide](https://huggingface.co/docs/transformers/llm_optims) (guide dates from v4.4x, 2024).
  - torchao int4 weight-only: 131 → 255 tok/s (1.95×) at batch 1, ~1.16× at batch 32 [Llama 3.1-8B, H100, baseline compiled bf16] — [PyTorch blog, accelerating LLM inference](https://pytorch.org/blog/accelerating-llm-inference/).
  - vLLM: "up to 24x" throughput vs HF Transformers (2023 blog); the SOSP paper reports 2–4× vs FasterTransformer/Orca — [vLLM blog](https://vllm.ai/blog/2023-06-20-vllm), [arXiv 2309.06180](https://arxiv.org/abs/2309.06180).
- **Memory**
  - Selective activation checkpointing (prototype in 2.5) and a memory-budget API for compiled regions (budget 0 = full AC, 1 = default compile) — [PyTorch blog, activation checkpointing techniques](https://pytorch.org/blog/activation-checkpointing-techniques/); torchtitan moved to `torch_remat` for AC (Nov 2026) — [PyTorch devlog](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/).
  - Packing with FlashAttention varlen (position-id based): up to 2× throughput (FLAN) and 1.4× (OrcaMath), peak memory −20%/−6% [8×A100-80GB] — [HF blog, packing with FA2](https://huggingface.co/blog/packing-with-FA2), [arXiv 2407.09105](https://arxiv.org/abs/2407.09105).
- **Data**
  - `num_workers>0` overlaps loading with training; `pin_memory=True` enables faster asynchronous host-to-GPU copies; avoid unnecessary CPU-GPU synchronization (`.item()`, `.cpu()`, printing CUDA tensors); `cudnn.benchmark=True` autotunes convolutions; `zero_grad(set_to_none=True)` — [PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).
- **Parallelism**
  - torchtitan stacked gains on H100: +65.08% (Llama 3.1 8B, 128 GPUs, 1D), +12.59% (70B, 256 GPUs, 2D), +30% (405B, 512 GPUs, 3D) over optimized baselines — [TorchTitan, arXiv 2410.06511](https://arxiv.org/abs/2410.06511).
  - FSDP2 = per-parameter dim-0 DTensor sharding; "similar throughput" to FSDP1, deterministic and lower memory; one torchtitan measurement: higher MFU with 7% lower peak memory [Llama-7B, 8×H100] — [fully_shard docs 2.15](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html), [torchtitan FSDP notes](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md).
  - Context parallel (ring attention) scaled Llama3-8B to 1M tokens on 32 H100s; enabled in torchtitan by one config field; `context_parallel()` swaps SDPA for ring attention — [PyTorch forum post](https://discuss.pytorch.org/t/distributed-w-torchtitan-breaking-barriers-training-long-context-llms-with-1m-sequence-length-in-pytorch-using-context-parallel/215082), [CP tutorial source](https://docs.pytorch.org/tutorials/_sources/prototype/context_parallel.rst.txt).
  - Accelerate `ParallelismConfig(dp_shard_size, dp_replicate_size, cp_size, tp_size)` composes FSDP2/HSDP/CP/TP; CP needs FSDP2 — [HF blog, Accelerate ND-Parallel](https://huggingface.co/blog/accelerate-nd-parallel), [Accelerate CP guide](https://huggingface.co/docs/accelerate/concept_guides/context_parallelism). Lightning Fabric strategies: DDP, FSDP (FULL/SHARD_GRAD_OP/HYBRID), DeepSpeed ZeRO 1–3, `ModelParallelStrategy` — [Fabric strategies API](https://lightning.ai/docs/fabric/2.4.0/api/strategies.html).
- **Tooling**
  - HTA breaks GPU idle time into host wait / kernel wait / other and kernels into compute/comm/memory — [HTA tutorial](https://docs.pytorch.org/tutorials/beginner/hta_intro_tutorial.html).
- **CPU / Apple**
  - MPS has no float64 — [MPS notes 2.15](https://docs.pytorch.org/docs/2.15/notes/mps.html). I found no authoritative 2026 statement that inductor supports MPS (only unconfirmed secondary claims about 2.13–2.15 MPS changes).

### Inferences
**Ranked catalogue.** Gain estimates for GPU are inferences from the sources above; "measured" means §2.

| # | Avenue | Gain (evidence) | NNx today | Change needed | Effort | Risk | Who |
|---|---|---|---|---|---|---|---|
| 1 | Per-step metrics off the hot path | **measured 4.3× faster step** (5.70→1.33 ms) on small models; ~6 ms/step saved on 1k-token batches | sklearn on every batch (`_metrics.py:161`, `tasks.py:628-629`) | `bounded=True` when no `extra_metrics`; on-device confusion counts for the task-free path; compute macro metrics per epoch or every `log_every_n_steps` | S | Low (counts give the same per-batch values; keep arrays only when `extra_metrics` is set) | all |
| 2 | Sync-free step | GPU: keeps the queue full; prerequisite for CUDA graphs (tuning guide, NVIDIA) | 4–8 host reads per step (§1) | accumulate loss/nan flags/counts on device; read every k steps or at epoch end; on-device skip of non-finite updates (`torch._foreach_*` + `torch.where`) | M | Medium: NaN detection delayed ≤k steps unless the skip stays on device; error messages change | GPU users |
| 3 | SDPA `is_causal=True`, no mask for 1-token decode; then `activate_flash_attention_impl("FA3"/"FA4")` | Flash eligible on CUDA (blocked today); FA3 1.5–2× vs FA2 (H100); **measured 1.52× at T=1024 on CPU**, identical output | explicit float mask (`transformer_layers.py:208`) | pass `is_causal=(t == kv_len)`; when `t==1` no mask; keep mask only for prefix-cache prefill (`t < kv_len`) | S | Low | LM users |
| 4 | Fused optimizers | **measured 2.5× faster Adam step on CPU**; torch says fused "typically faster" | no flag (`optims.py:121-164`) | `fused=True` when all params are float on a fused-capable device and `differentiable=False`; record in run metadata, not run id | S | Low–Med: tiny numeric differences vs for-loop; GradScaler supports fused | all |
| 5 | Compile that composes | **measured 1.17×** (NNx) / 1.22× (raw) on CPU transformer; regional compile 29.7→1.75 s compile time | FP32 + default step only; +139 µs/call wrapper | drop per-call snapshot/config patch after the first proven fwd+bwd; allow bf16/fp16 (autocast inside compiled region); allow objectives (fix `_TokenNLL` graph break with a compile-safe path); regional `block.compile()` for `TransformerNN.blocks`; optionally compile the optimizer step | M | Medium: NNx's failure/restart guarantees must hold | all |
| 6 | Generation fast path | HF: up to 4× forward with static cache + compile; gpt-fast >4× from compile; local decode is per-token-overhead bound (1.87 ms/token for a 0.8 M-param model) | batch 1, `torch.cat` cache, mask per layer per token, ~4 host reads/token | preallocated static KV cache (index_copy_ at position), no mask in decode, batched prompts with left padding, on-device sampling (`torch.multinomial` on batch, `.tolist()` once per k tokens), `torch.inference_mode`, optional `compile(mode="reduce-overhead")` | M | Medium (keep cache/no-cache parity tests) | LM users |
| 7 | int4 weight-only quantized generation | 1.95× decode at batch 1 (H100, 8B) | int8 weight-only only | `quantize_int4(model, group_size=...)` via torchao `Int4WeightOnlyConfig`, compile for decode | S | Low–Med (quality; CUDA-centric kernels) | LM users |
| 8 | DataLoader defaults | workload-dependent (tuning guide) | `num_workers=0`, no pin, blocking `.to()` | expose `num_workers`, `pin_memory=device.type=="cuda"`, `persistent_workers`, `prefetch_factor`; `.to(device, non_blocking=True)` | S | Low (seeded workers via `seeding.dataloader_worker_init_fn`) | GPU users |
| 9 | Activation checkpointing for `TransformerNN`/ViT | memory ↔ compute trade; SAC/memory-budget API | ranking only | `NNTransformerParams(activation_checkpointing="none"|"full"|"selective")` wrapping blocks with `torch.utils.checkpoint(..., use_reentrant=False)` or SAC policy | S–M | Low | bigger models |
| 10 | Fused LM loss (Liger fused-linear-CE / Apple CCE) | CCE: loss memory 24 GB → 1 MB (Gemma 2 2B); Liger +20% / −60% | `_TokenNLL` materializes fp32 logits | optional `[kernels]` extra: compute loss from hidden states + `lm_head.weight`, chunked | M | Medium (CUDA/Triton only; preserve NNx's fp32-NLL precision rationale) | LM users, large vocab |
| 11 | Train-step benchmark + perf-regression CI | process; would have caught #1 | forward-only `nnx.benchmarking` | `benchmark_train_step(model, params, steps)` reporting NNx vs raw-loop overhead; CI budget (e.g. MLP overhead ≤1.5× raw) | S | Low (CI noise: use CPU time, 1 thread) | maintainers |
| 12 | Gradient rescale via `torch._foreach_mul_`, skipped for one-batch windows | per-parameter kernel launches removed on GPU | Python loop every step (`nn_model.py:1939`) | `torch._foreach_mul_(grads, factor)`; when the window is one batch, back-propagate the mean loss directly | S | Low | all GPU |
| 13 | cuDNN autotuner decoupled from `seed=` | conv speedups (tuning guide) | `seed=` forces `benchmark=False, deterministic=True` (`seeding.py:71-76`) | `NNTrainParams(determinism="strict"|"seeded"|"fast")`, record in run metadata | S | Low (explicit trade) | CNN users |
| 14 | Sequence packing + `varlen_attn`/FlexAttention document masks | up to 2× (FLAN) / 1.4× (OrcaMath) throughput, −20% memory | none | packing collator emitting `cu_seqlens`; `TransformerNN.forward(..., cu_seqlens=...)` → `varlen_attn` (CUDA) or Flex `create_block_mask(document_mask)` | M–L | Medium (RoPE positions per document; loss masking) | LM users |
| 15 | DDP efficiency | removes O(outputs) all-gather per step | per-step gather of outputs/targets + agreement gather; FP32 only; `num_workers=0` | gather bounded metric counts (not outputs); allow bf16 + compile under DDP; workers in `ShardedLoader`; DDP `gradient_as_bucket_view=True`, `static_graph` | M | Medium (NNx's global-record exactness contract) | multi-GPU |
| 16 | 8-bit optimizers | up to 75% less optimizer memory (docs) | possible via registered factory | documented recipe + factory id for `bnb.optim.AdamW8bit` | S | Low | memory-bound fine-tuning |
| 17 | Handoff to vLLM/SGLang/llama.cpp | vLLM 2–4× vs Orca/FT (paper) | GGUF with custom arch (not runnable by stock llama.cpp) | export `TransformerNN` as HF `LlamaForCausalLM` safetensors (+ RoPE q/k row permutation: NNx rotates interleaved pairs, `transformer_layers.py:116-136`); then GGUF via llama.cpp's converter | M | Medium (numerical parity tests) | LM serving |
| 18 | FP8 / MXFP8 training (torchao) | 1.24–1.5× (H100), 1.22–1.28× (B200) at scale; needs compile | none | after #5: `convert_to_float8_training(net)` in a precision mode `"fp8"`; refuse below SM89 | M | High at small scale (small GEMMs can lose); numerics | large models |
| 19 | FSDP2 / TP / CP / PP / EP / multi-node | torchtitan +12.6% to +65% stacked; CP to 1M tokens | out of scope (`distributed.py:71-74`) | delegate (see §5); at most single-node `fully_shard` | L (build) / M (adapter) | High if built | large-scale |
| 20 | CPU: bf16/AMX + compile on CPU; MPS | measured: compile 1.17–1.22× on CPU transformer; bf16 not a win at d_model 128 | bf16 policy exists; compile allowed on CPU | document "compile on CPU helps transformers, not tiny MLPs"; leave bf16 opt-in | S | Low | CPU users |

**Code sketches** (illustrative; names follow NNx conventions):

1. Per-step metrics — the one-line task fix and a device-side path for the task-free step:
```python
# nn_model.py default_train_step (task path), today: adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))
accumulator = adapter.accumulator(keep_arrays=bool(ctx.extra_metrics), bounded=not ctx.extra_metrics)
# task-free path: confusion counts on device, metrics from counts only when a record is read
cm = torch.zeros(C, C, dtype=torch.long, device=dev)                       # per epoch
cm += torch.bincount(target * C + prediction, minlength=C * C).view(C, C)  # per batch, no sync
edp = edp_from_confusion(cm.cpu())                                          # per epoch / every N steps
```
2. Sync-free step (keep the loss on device; check finiteness without a host read):
```python
loss_sum += terms.train_loss.detach() * n; seen += n          # device tensors, no float()
finite = torch.isfinite(terms.backward_loss)
terms.backward_loss.backward()
torch._foreach_mul_(grads, finite.to(grads[0].dtype))          # zero the update instead of raising mid-step
if (step + 1) % read_every == 0: check_and_record(loss_sum.item(), finite_flags)  # one sync per k steps
```
3. Attention:
```python
causal = mask is None or t == kv_len
out = F.scaled_dot_product_attention(q, k, v, is_causal=(t == kv_len and t > 1),
                                     attn_mask=None if (t == 1 or t == kv_len) else prefix_mask)
# opt-in newer kernels (torch >= 2.15, sm90/sm100, bf16):
from torch.nn.attention import activate_flash_attention_impl; activate_flash_attention_impl("FA4")
```
4. Fused optimizers (`nn/enum/optims.py`):
```python
fused = all(p.is_floating_point() and p.device.type in {"cuda", "cpu", "mps", "xpu"} for p in params)
return optim.AdamW(params_or_groups, lr=lr_start, betas=momentum, weight_decay=weight_decay, eps=eps,
                   fused=fused or None)
```
5. Compile that composes (steady-state fast path + regional + autocast):
```python
def forward(self, *a, **k):
    if self._proven:                                   # set after first compiled fwd AND bwd succeeded
        return self._compiled(*a, **k)                 # no snapshot, no config patch (as _InferenceSession)
    ...                                                # existing guarded first call
# regional (TransformerNN): in-place, keys unchanged
for block in net.blocks: block.compile(mode=spec.mode, fullgraph=True, dynamic=False)
# bf16: run the compiled region under precision.autocast(); drop the fp32-only refusal
```
6. Generation static cache:
```python
k_cache = torch.zeros(L, B, H, max_len, D, dtype=dt, device=dev); v_cache = torch.zeros_like(k_cache)
def step(tok, pos):                                    # pos: 0-d device tensor; static shapes -> CUDA-graphable
    k_cache[layer].index_copy_(2, pos, k_new); v_cache[layer].index_copy_(2, pos, v_new)
    return F.scaled_dot_product_attention(q, k_cache[layer], v_cache[layer], attn_mask=valid_upto(pos))
step = torch.compile(step, mode="reduce-overhead", fullgraph=True)
with torch.inference_mode(): ...; ids = torch.multinomial(probs, 1)  # stays on device; .tolist() at the end
```
7. int4 inference:
```python
from torchao.quantization import quantize_, Int4WeightOnlyConfig
quantize_(model.net, Int4WeightOnlyConfig(group_size=64))   # nnx.quantize.quantize_int4(model)
```
8. Data loading:
```python
DataLoader(ds, batch_size=bs, shuffle=True, num_workers=w, pin_memory=dev.type == "cuda",
           persistent_workers=w > 0, worker_init_fn=dataloader_worker_init_fn, generator=g)
X = x.to(self.device, non_blocking=True)
```
9. Activation checkpointing:
```python
from torch.utils.checkpoint import checkpoint
for block in self.blocks:
    x, _ = checkpoint(block, x, use_reentrant=False) if self._ac and self.training else block(x)
```
10. Fused LM loss (optional extra):
```python
from cut_cross_entropy import linear_cross_entropy            # or liger_kernel LigerFusedLinearCrossEntropyLoss
loss = linear_cross_entropy(hidden, net.lm_head.weight, targets, ignore_index=task.ignore_id, reduction="sum")
```
11. Perf CI:
```python
def test_step_overhead_budget():
    r = nnx.benchmarking.benchmark_train_step(mlp_model, params, steps=300, compare_raw_loop=True, threads=1)
    assert r.cpu_us_per_step <= 1.5 * r.raw_cpu_us_per_step
```
12. Gradient rescale: `torch._foreach_mul_([p.grad for p in params if p.grad is not None], factor)`.
13. Determinism: `if params.determinism != "fast": set_seed(seed)` else seed RNGs only and leave `cudnn.benchmark=True`.
15. DDP: gather `cm` (C×C counts) and `(loss_sum, n)` with one `all_reduce` instead of all-gathering outputs/targets.

### Gaps
- No GPU measurements: the GPU gains for avenues 2, 3, 4, 6, 12 are inferred from vendor/PyTorch sources; their size on NNx models is unknown.
- No source gives a measured fused-vs-foreach AdamW speedup on GPU (the torch docstring only says "typically faster").
- FlexAttention vs FA2 numbers specifically for document masking were not found.
- Several evidence items are 2023–2024 (gpt-fast, vLLM 24×, HF static-cache guide, Intel CPU inductor numbers) and should be treated as directional; the FA4 module in torch 2.15 is labelled prototype.

---

## 4. Which 10 avenues give NNx users the largest gain per unit of effort? (small-scale vs large-scale)

### Takeaway
For the small-scale majority (one CPU/GPU), five small changes inside NNx — per-step metrics, fused optimizers, `is_causal` attention, foreach gradient rescale, DataLoader defaults — plus a train-step overhead benchmark in CI give most of the available gain; compile composability and a static-cache generation path are the next medium-effort tier. For large-scale users, the highest-value work is making NNx's existing DDP cheap (bf16, compile, no per-step output gather) and offering a clean handoff to Accelerate/Fabric/torchtitan rather than building sharding.

### Cited Findings
- Small-model NNx overhead is 8–9.5× a raw loop and 87–89% of it is sklearn per batch; NNx's own bounded accumulator removes most of it (§2a–c, measured).
- Compile gives 1.17–1.22× on a CPU transformer and nothing on a tiny MLP (§2d–e, measured); fused Adam 2.5× on CPU (§2g, measured); SDPA `is_causal` 1.52× at T=1024 on CPU (§2h, measured).
- At scale, gains come from stacked FSDP2/TP/PP/float8/compile — [TorchTitan](https://arxiv.org/abs/2410.06511), [float8 + FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) — and NNx DDP is FP32-only with per-step output gathers (`src/nnx/distributed.py:66-74`).

### Inferences
**Small-scale (one GPU/CPU), ranked by gain/effort:**
1. Per-step metrics off the hot path (S) — up to ~4–8× faster steps for small models; every user.
2. Fused optimizers by default where supported (S) — 2.5× optimizer step on CPU; cheap.
3. SDPA `is_causal` + mask-free decode (S) — unlocks Flash on CUDA for every `TransformerNN` user.
4. `torch._foreach_mul_` / skip the one-batch gradient rescale, and other residual per-step costs such as the per-step `NNIterationDataPoint` state round-trip (S) — removes the remaining ~250 µs/step and per-parameter launches.
5. DataLoader defaults + `non_blocking` transfers (S).
6. Train-step benchmark + overhead-budget CI test (S) — stops regressions like #1.
7. Sync-free step (M) — the main GPU-specific win and a prerequisite for CUDA graphs.
8. Compile that composes with bf16/objectives, cheap steady-state wrapper, regional compile (M).
9. Generation fast path: static cache, batched, on-device sampling, optional compile; + int4 weight-only (M + S).
10. Activation checkpointing for `TransformerNN`/ViT and an optional fused LM-loss extra (S–M / M).

**Large-scale (multi-GPU), ranked by gain/effort:**
1. Make NNx DDP cheap: gather metric counts instead of outputs, allow bf16 and compile, DataLoader workers in `ShardedLoader` (M).
2. All the small-scale items 1–4 and 7 (they multiply per rank; per-step syncs also become collective stalls).
3. Adapter/handoff: run an NNx-defined net + params under Accelerate or Fabric (FSDP2/DeepSpeed/TP/CP), and record the run in NNx's provenance format (M).
4. Activation checkpointing and 8-bit optimizer recipe (S) — fit larger models before sharding is needed.
5. Optional single-node `fully_shard` (FSDP2) for models that do not fit one GPU, FP32/bf16 only (M–L) — only if the adapter route is rejected.
6. FP8 (torchao) once compile+bf16 compose (M), H100+ only.
7. Packing + varlen attention for LM pre-training (M–L).
8. Fused LM loss for large vocabularies (M).
9. Export to HF-Llama format so vLLM/SGLang serve trained models (M) — data-parallel inference is then the server's job.
10. TP/CP/PP/EP and multi-node: delegate to torchtitan/Accelerate (do not build).

### Gaps
- The ranking weights "share of NNx users affected" by inference from NNx's docs (tabular/MLP/vision/small-LM examples); no usage telemetry exists.
- Effort sizes are estimates from reading the code paths, not prototypes (except #1, whose task-path fix was exercised by monkeypatch).

---

## 5. Is parallelism (multi-GPU, multi-node) a sensible direction for NNx, or should it delegate?

### Takeaway
Delegate sharded and multi-node training (FSDP2, TP, CP, PP, EP, FP8 at scale) to Accelerate/Fabric/torchtitan, and keep — but speed up — NNx's single-node DDP. NNx's differentiators (exact global batches, agreed failures, provenance, content-addressed runs) are valuable at 1–8 GPUs; re-implementing the DTensor-era parallelism stack would be a large, fast-moving maintenance burden that NNx's own docs already decline.

### Cited Findings
- NNx scopes DDP to "one node, FP32, the default train and validation steps…" and excludes "multi-node or elastic runs, FSDP / DeepSpeed, mixed precision, `compile=`" — `src/nnx/distributed.py:71-74`; its comparison page says "If you need multi-node, elastic or sharded training, NNx is the wrong tool today" and points to Lightning/Accelerate — `docs/comparison.md:21`, `:60`, `:64`. `TransformerNN` and `MoELinear` declare TP/multi-node and expert parallelism out of scope — `src/nnx/nn/net/transformer_layers.py:13-15`, `src/nnx/nn/moe.py:11-20`.
- Accelerate composes FSDP2/HSDP/TP/CP through `ParallelismConfig` and trains an 8B model with up to 128k context on one 8×H100 node — [HF blog, Accelerate ND-Parallel](https://huggingface.co/blog/accelerate-nd-parallel); CP requires FSDP2 — [Accelerate CP guide](https://huggingface.co/docs/accelerate/concept_guides/context_parallelism).
- Fabric offers DDP, FSDP (incl. HYBRID_SHARD), DeepSpeed ZeRO 1–3 and a user-defined `ModelParallelStrategy` — [Fabric strategies API](https://lightning.ai/docs/fabric/2.4.0/api/strategies.html).
- torchtitan provides composable FSDP2/TP/PP/CP + float8 + compile with stacked +12.6% to +65% gains on H100 clusters — [arXiv 2410.06511](https://arxiv.org/abs/2410.06511); CP to 1M tokens on 32 H100 with a config field — [PyTorch forum](https://discuss.pytorch.org/t/distributed-w-torchtitan-breaking-barriers-training-long-context-llms-with-1m-sequence-length-in-pytorch-using-context-parallel/215082).
- The underlying PyTorch APIs are still moving: FSDP2 carried a "prototype" label in earlier stable docs — [fully_shard docs](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html); torchtitan switched its activation-checkpointing mechanism to `torch_remat` in Nov 2026 — [PyTorch devlog](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/); torch 2.15's FA4 attention path is marked prototype (local source `nn/attention/_fa4.py:1`).
- MXFP8 gains depend on GEMM size; small MoE GEMMs can be neutral or negative — [PyTorch blog, MXFP8 + DeepEP](https://pytorch.org/blog/enabling-up-to-41-faster-pre-training-mxfp8-and-deepep-for-deepseek-v3-on-b200-with-torchtitan/).

### Inferences
- **Why delegate:** large-scale speedups come from co-designed stacks (sharding × compile × float8 × async TP × checkpointing) that torchtitan/Accelerate already integrate and track release by release. NNx would need DTensor-aware checkpointing (its content-addressed checkpoints assume a canonical full state dict), sharded optimizer state in its resume verification, and per-rank provenance — each touching NNx's strongest guarantees. The users who need TP/CP/PP are few and already use those stacks.
- **Why keep DDP:** 2–8 GPU data parallelism is common for NNx-sized models, NNx's DDP adds real value (exact global-batch semantics, agreed failures, single writer), and the main problems are fixable costs (per-step output gathers, FP32-only, no compile, `num_workers=0`).
- **The middle path worth building:** (1) an "export to / import from" bridge so an NNx `NNModel` (net + params + tokenizer) can be trained by Accelerate/Fabric/torchtitan and the result re-imported with provenance; (2) document the recipe; (3) possibly single-node `fully_shard` for "model doesn't fit one GPU" fine-tuning — but only after bf16 + compile compose with DDP, since FSDP without those leaves most of the speed on the table.
- **Data-parallel inference** belongs to serving engines (vLLM/SGLang) reached via a standard-format export (avenue 17), not to NNx.

### Gaps
- No user-demand data on how many NNx users run multi-GPU; the recommendation assumes NNx's documented audience (single-node research and teaching).
- Could not fetch Lightning or Hugging Face docs directly (WebFetch: lightning.ai and huggingface.co are outside this session's allowed network); their details come from search-result summaries of those pages.
- No measurement of NNx DDP's per-step gather cost (no multi-GPU hardware; a 2-process CPU gloo run was not attempted).
