# Ticket plan: NNx research and ecosystem roadmap (2026-12-03)

**What these tickets cover.** They implement the roadmap study's recommendations: tiers P0, P1 and P2, plus decision tickets for the strategic calls. The study's P3 and Decline items are recorded as non-goals and gates by FIX-173; they get no implementation tickets.

**Numbering.** Continues the board: FIX-159, FEAT-144 and DEC-028 onward.

**Labels.** Every ticket gets the label `roadmap: 2026-12-03`. It replaces the `review: …` label of earlier batches.

**Priority mapping.**
- `priority: P1`: silent-wrong-result bugs and the two biggest measured speedups.
- `priority: P2`: the study's other P0 and P1 items.
- `priority: P3`: the study's P2 items, and the DEC tickets.

**Sources.** Short names, all files in this repository:

| Code | File |
|---|---|
| R | `reports/NNx research and ecosystem roadmap.md` (the report; tiers and rubric) |
| INV | `research_notes/NNx research and ecosystem roadmap/nnx_inventory.md` |
| AA | `research_notes/…/nnx_mapping_architecture_a.md` (scripts in `code/arch_a/`) |
| AB | `research_notes/…/nnx_mapping_architecture_b.md` (scripts in `code/arch_b/`) |
| PA | `research_notes/…/nnx_mapping_posttraining_a.md` (scripts in `code/post_a/`) |
| PB | `research_notes/…/nnx_mapping_posttraining_b.md` (scripts in `code/post_b/`) |
| GA | `research_notes/…/nnx_mapping_generative_a.md` (scripts in `code/gen_a/`) |
| GB | `research_notes/…/nnx_mapping_generative_b.md` (scripts in `code/gen_b/`) |
| PERF | `research_notes/…/performance_avenues.md` |
| LT | `research_notes/…/libraries_training_frameworks.md` |
| LS | `research_notes/…/libraries_specialized_infra.md` |
| ML | `research_notes/…/multi_language_feasibility.md` |

Each note has a change-list section with file paths, signatures, refusals and tests:
- AB §14
- PA Q12
- PB Q14
- GA Q5
- GB §2–§10
- AA §3/§8
- PERF §3–§4

The scripts in `code/` are working code at develop `5235014`. Lift code from them where it fits, after re-checking it against `747ac31`.

**Code baseline.** Read and cite the code at develop `747ac31`, in a read-only checkout. The study's line numbers are at `5235014`, which is 4 commits older. Re-verify every line before citing it.

## Conflict resolutions (binding on writers)

1. **Run ids never change for existing configs.**
   - Every new config field (`NNTransformerParams` options, objective identity, scheduler kinds, optimizer options) is left out of `state()` when it has its default value. `ffn_mult` already works this way; find it and follow its pattern.
   - Each such ticket has an AC proving that the run id of a default config is unchanged.
2. **`TransformerNN` option chain.** FEAT-168 → FEAT-169 → FEAT-170 → FEAT-171 → FEAT-172 → FEAT-173. Each adds one field to `NNTransformerParams` and lands on top of the previous one.
   - FEAT-171 (GQA) also lands after FEAT-165 (padded batched cache).
   - FEAT-145 (`is_causal`) lands before FEAT-165, FEAT-168 and FEAT-171.
3. **Generation chain.**
   - FEAT-163 (host registered nets and add `generate_ids`), FEAT-164 (batched processors and sampling) and FEAT-165 (left-padded batched cached forward) are independent of each other.
   - FEAT-166 (`sample()` → `SampleBatch`) needs all three.
   - FEAT-167 (preallocated cache) needs FEAT-165.
   - FEAT-186 (GRPO) needs FEAT-166 and FEAT-185.
4. **Callback chain.**
   - FEAT-153 makes `on_optimizer_update` fire on every training path and lets `Trainer` accept update listeners.
   - FEAT-154 (`on_batch_end`) and FEAT-160 (EMA callback) build on it.
   - FEAT-156 (optimizer train/eval modes) is independent: it uses existing epoch and validation boundaries.
5. **Optimizer-factory chain.**
   - FIX-162 (refuse a glob that matches nothing) lands before FEAT-155 (parameter names).
   - FEAT-146 (fused Adam/AdamW) and FEAT-155 both touch `nn/enum/optims.py`, so FEAT-146 lands first.
   - The fused flag is recorded in run metadata, never in the run id.
6. **Torch floor.** NNx supports torch ≥ 2.4, and CI has a floor-deps lane.
   - Any torch API newer than 2.4 is feature-detected, and the ticket says what happens on the floor. Examples: named optimizer param groups, `fused=True` on CPU, `torch.optim.Muon`.
   - Check the floor behaviour in the torch sources or release notes. Never assume it.
7. **Persistence chain.**
   - FIX-159 (allowlist module-type check) lands before FIX-160 (refuse live hooks), FEAT-195 (QuantizedLinear) and FEAT-196 (TransformOp registry).
   - FEAT-196 also lands after the open refactor #924 (FEAT-075, which moves the transform-replay helpers into `nnx.transforms`). Name it under **Blocked by**.
8. **DPO chain.**
   - FIX-164 (strict batch check) → FEAT-180 (public `response_logprobs`) → FEAT-181 (`dpo_objective`) → FEAT-182 (`kto_objective`).
   - Respect the open #888 (FIX-131 docs) and #981 (FEAT-132 empty-row lookup). Reuse their helper names if they exist at `747ac31`.
9. **LoRA chain.** FIX-166 (adapter metadata) → FEAT-183 (merge/unmerge/disable) → FEAT-184 (rsLoRA, PiSSA, `freeze_others`). Respect the open #996 (DEC-020) and #974 (FEAT-125).
10. **Objective library.**
    - FEAT-188 (`StochasticObjective`) lands before FEAT-189 and FEAT-192.
    - FEAT-193 (`batch_coupled` flag) lands before FEAT-191 and FEAT-192.
    - FEAT-189 → FEAT-190.
    - Respect the open #960 (FEAT-111, shared diffusion noising) and #1003 (DEC-027).
11. **Capture and quantisation.**
    - FEAT-194 (`nnx.capture`) lands before FEAT-197 (GPTQ) and FEAT-198 (Wanda).
    - FEAT-195 lands before FEAT-197.
    - FIX-163 (keep pruning masks) lands before FEAT-198.
    - The new module is named `nnx.capture`, because `nnx.calibration` is already probability calibration.
12. **Conformal chain.**
    - FEAT-201 (`nnx.conformal`) lands before FEAT-202 and FEAT-203.
    - Follow `calibration.py`'s artifact, digest and split conventions: `split_id` and `test_split_id` are required (#1004, #890).
13. **FEAT-144 vs FEAT-142 (#1144).** #1144 changes how an all-masked microbatch's metrics are recorded. FEAT-144 must keep #1144's semantics if #1144 has landed by `747ac31`; check git log. If it has not landed, name #1144 under **Related** and keep the current semantics.
14. **FEAT-149 (perf CI)** lands after FEAT-144; otherwise its 1.5x gate fails on day one.
15. **Docs fixes** (FIX-167–FIX-173) are independent. They state current behaviour only, not planned features. FIX-173 is the exception: it records the roadmap's non-goals and gates.
16. **Optional dependencies.**
    - Every new third-party import goes through `nnx._optional.require` (the registry from #1136 / FIX-151) and an extra in `pyproject.toml`.
    - Tests that need the package use `pytest.importorskip`.
    - Name the extra in the ticket.

## DEC tickets

Labels for all DEC tickets: `question` plus the listed areas.

| ID | Title | Areas | Pri | Size | Sources | Depends | Writer notes |
|---|---|---|---|---|---|---|---|
| DEC-028 | Decide whether seed= keeps turning off the cuDNN autotuner | area: execution, area: numerics | P3 | M | PERF §1/§3 (seeding.py), R "Measured hot spots" | — | A (recommended): add `determinism="strict"\|"seeded"\|"fast"` to the train params, default "strict" (today's behaviour), recorded in run metadata. B: keep today's behaviour, document it. C: decouple `cudnn.benchmark` from `seed=` by default. Exact ACs per option. |
| DEC-029 | Decide whether to_onnx follows torch's dynamo exporter default | area: interoperability | P3 | M | LS (ONNX finding), R "Three docs claims are wrong" | FIX-169 | Torch ≥ 2.9 defaults `dynamo=True`; NNx passes `dynamo=False`. A (recommended): keep `False` until FEAT-177's executed parity covers TransformerNN and ConvNN under both exporters, then flip with a CHANGELOG entry. B: flip now. C: keep forever. Respect floor torch 2.4. |
| DEC-030 | Decide whether NNx renames its import or distribution before 1.0 | area: packaging | P3 | M | LT (Flax NNX name clash), R "The name clash…" | FIX-172 | PyPI `thekaveh-nnx`, import `nnx`; PyPI `nnx` 0.0.8 owns `import nnx`; Google's Flax NNX. A (recommended): keep the name, disambiguate (FIX-172), and revisit at 1.0 with adoption data. B: rename the import (give a concrete candidate and the shim plan). C: rename both. |
| DEC-031 | Decide NNx's parallelism scope: single-node DDP plus a handoff to sharding frameworks | area: execution | P3 | M | PERF Q5, R "Parallelism" | — | A (recommended): keep and speed up single-node DDP (FEAT-206), delegate FSDP2/TP/PP/CP/EP and multi-node to Accelerate/Fabric/torchtitan through an export-import bridge recorded in provenance, and document it. B: build FSDP2 single-node. C: build full N-D parallelism. Option A's ACs are docs + FEAT-206 link. |
| DEC-032 | Decide whether NNx adds a config file and an nnx command-line tool | area: configuration, area: fluent-api | P3 | M | LT (top-10 item 6), R P2 table | — | A (recommended): add `nnx fit/validate/resume/export` reading a YAML file that maps 1:1 to the frozen params (`NNModelParams`, `NNTrainParams`), behind a `[cli]` extra; spell out the minimal schema and the 4 subcommands. B: document a Python-entry-point recipe instead. C: no CLI. |

## FIX tickets

| ID | Title | Labels | Pri | Size | Sources | Depends | Writer notes |
|---|---|---|---|---|---|---|---|
| FIX-159 | Refuse to save or reload a net whose module types differ from a freshly built one | bug, area: persistence, area: model-transforms | P1 | M | PB Q2/Q14 QR-3, `code/post_b/12_bitnet.out`, `11_rotation.out`, R "Model-efficiency methods" | — | Today the topology check is a denylist (nn_model.py ~L4269-4334 at 5235014). A parameter-free module swap reloads silently as `nn.Linear` (ppl 2.4014 → 2.4696). Replace with an allowlist: build a fresh net from the saved config and compare `type(m)` per module path (respect recorded transforms: LoRA/low-rank/QAT replay). Name the refusal error type and exact message. Test with a parameter-free swap. Related #924, #957. |
| FIX-160 | Refuse to save a net that carries live forward hooks or pre-hooks | bug, area: persistence | P1 | S | PB Q2/Q14 QR-3, `code/post_b/11_rotation.out` | FIX-159 | An online-Hadamard pre-hook is dropped by `save_pretrained` (ppl 2.395 → 7.02). Check `_forward_hooks`, `_forward_pre_hooks` (and with-kwargs variants) on every submodule before writing, in checkpoint save and `save_pretrained`; NNx's own hooks (if any) are exempted by an explicit list — find them. Exact message. |
| FIX-161 | Make the objective part of the run id | bug, area: training, area: persistence | P1 | M | GA Q5 P-OBJ-SPEC, `code/gen_a/10_objective_run_id.out`, AA sharp edges | — | Two runs differing only in `objective=` get the same id (nn_model.py ~L5183-5186). Record an objective spec (class qualname + a `spec()` dict the objective may define; built-ins define it) in `NNRun.state()` and run.yaml; omitted when `objective is None` (conflict 1). An objective without `spec()` contributes its qualname only. CHANGELOG under Fixed. |
| FIX-162 | Refuse a parameter-group pattern that matches no parameter | bug, area: training | P2 | S | AA sharp edges (`NNParamGroupSpec` globs dropped silently) | — | Find where `NNParamGroupSpec.name_pattern` globs are resolved (finetune/param_groups.py). A typo'd glob today yields no group and no error. Raise `ValueError` naming the pattern and 3 nearest parameter names. Check whether any existing test relies on silent dropping. |
| FIX-163 | Keep pruned weights at zero while fine-tuning a pruned model | bug, area: model-transforms | P2 | L | PB Q14 P-PRUNE-REGISTRY mask op, `code/post_b/14_wanda.out` | — | Baked zeros regrow (50% → 0% sparse after one epoch) and keeping torch prune masks is refused by `train()`. Add a mask-keeping option to `nnx.prune` (exact name from PB) that records a replayable mask op so `train()` accepts it and reload keeps the mask. Related #1142 (FIX-157). |
| FIX-164 | Refuse DPO batches whose rows are not (prompt, chosen, rejected) before the forward | bug, area: training | P2 | S | PA Q12 P-PREF-LOSS (stricter batch check), `code/post_a/05_kto.out` | — | The DPO step accepts KTO-style `(prompt, completion, label)` rows and fails later with a raw torch `RuntimeError`. Add a shape/dtype check in `dpo_train_step_factory`'s batch unpacking with an exact `ValueError`. Related #888, #981. |
| FIX-165 | Write each checkpoint's optimizer state once | bug, area: persistence | P2 | S | GB §1 (P-CKPT-ALIAS), nn_checkpoint.py ~L861-872 at 5235014 | — | Every checkpoint writes the optimizer sidecar twice with identical bytes. Find why (alias file?), write once, keep the reader compatible with old checkpoints that have both files. Measure on the toy: GB says turning off phase checkpoints cut 1.35 s → 0.89 s. Related #921, #938. |
| FIX-166 | Store LoRA rank, alpha and scaling in the adapter file and refuse a mismatched load | bug, area: peft | P2 | M | PA Q12 P-LORA-OPS (adapter metadata), `code/post_a/07_lora_upgrades.out` | — | The adapter-only file stores no r/alpha/scaling. Add a metadata block (exact keys) on save; on load, refuse a mismatch with the target module's LoRA config; old files without metadata still load (with a one-time warning via `_warn_at_user_frame`). Related #974, #996. |
| FIX-167 | Correct docs/gguf.md's RoPE rationale for llama.cpp | documentation, area: interoperability | P2 | S | LS (GGUF finding), R "Three docs claims are wrong" | — | docs/gguf.md ~L154-161 says stock LLaMA loaders expect split-half RoPE. True for HF transformers; llama.cpp's `LLAMA_ROPE_TYPE_NORM` uses consecutive pairs, NNx's layout. Rewrite the paragraph to state both facts and that NNx still writes `nnx_transformer` until FEAT-175. No code change. |
| FIX-168 | Remove the claim that vLLM and AutoGPTQ read NNx Hub safetensors | documentation, area: persistence | P2 | S | LS §1, R "Three docs claims are wrong" | — | docs/hub.md ~L5-7. NNx's `config.json` has no `architectures` field, so vLLM cannot load it; AutoGPTQ is unmaintained. Exact old/new text; point to FEAT-174 as the planned route only by saying "not supported today". |
| FIX-169 | State that to_onnx uses the TorchScript exporter by default | documentation, area: interoperability | P2 | S | LS (ONNX finding) | — | `to_onnx(dynamo=False)` default (nn_model.py ~L4344) while torch ≥ 2.9 defaults to dynamo. Update the `to_onnx` docstring and the ONNX section of the docs (find it) to state the default and the executed-parity scope (only FeedFwdNN 4-8-2, export_conformance.py). Regenerate api.md. |
| FIX-170 | Bring docs/comparison.md up to date | documentation, area: documentation | P2 | S | LT ("Errors in docs/comparison.md"), R | — | Composer/LLM Foundry archived 2026-10-23; Lightning 2.6.6 Neptune logger is a stub and core has no Aim logger; HF PEFT has 45+ methods (not 10); `docs/capabilities.md` lists 4 hooks while `nn/callbacks.py` has 5; update the "last checked" date to 2026-12-03. Give exact old/new rows. |
| FIX-171 | Bound the huggingface_hub and sentence-transformers extras below their next major versions | bug, dependencies, area: packaging | P2 | S | LS ("Possible memory items": no upper bounds; huggingface_hub 2.x removed 1.x-deprecated APIs) | — (DROP) | Verify first: the latest huggingface_hub on PyPI and whether its 2.x exists and removed APIs NNx calls (grep `src/nnx` for every `huggingface_hub` symbol). If 2.x exists and breaks NNx, bound `<2`; if NNx works on 2.x, set status DROP with the evidence. Same for sentence-transformers. Use the PyPI JSON API (`curl https://pypi.org/pypi/<pkg>/json`). Check uv.lock consequences. |
| FIX-172 | Tell readers NNx is not Google's Flax NNX | documentation, area: documentation | P2 | S | LT (name clash), R "The name clash…" | — | One sentence in README (then `build_pypi_readme`), `docs/index.md` and `docs/quickstart.md`: "NNx is a PyTorch library; it is unrelated to Flax NNX (JAX) and to the `nnx` package on PyPI." Exact placement and text. |
| FIX-173 | Record the roadmap's non-goals and deferred items in docs/comparison.md | documentation, area: documentation | P3 | S | R "P3" and "Decline" tables, ML verdict, PERF Q5 | FIX-170 | Add a "What NNx does not do (and when that may change)" section: full ports to other languages; in-house TP/CP/PP/EP and multi-node sharding; NNx-owned CUDA kernels; production async RLHF; diffusers-scale pipelines; direct TensorRT/OpenVINO/Core ML; Mojo now; plus the P3 gates (Rust accelerator only if a profiled Python-bound path > 20% of wall time after FEAT-144..148; TS/Rust readers on user demand; FP8 after FEAT-152 and a GPU gain). Exact text. |

## FEAT tickets

| ID | Title | Labels | Pri | Size | Sources | Depends | Writer notes |
|---|---|---|---|---|---|---|---|
| FEAT-144 | Record the default classification step from bounded confusion counts instead of per-batch scikit-learn metrics | enhancement, area: training, area: evaluation | P1 | M | PERF §2/§3 rank 1, INV (profile), GB §1 (P-FAST-RECORD), ML Q1 | — | 87–89% of the tiny-MLP step is scikit-learn (_metrics.py ~L145-161, nn_evaluation_data_point.py ~L142-176, tasks.py ~L625-656). Use NNx's existing `_CategoricalCounts` when no `extra_metrics` are set; keep sklearn when they are. Define exactly which recorded values stay identical (epoch values must be bit-identical or the ticket states the change + CHANGELOG). Measured 5.70 → 1.33 ms. See conflict 13. |
| FEAT-145 | Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode | enhancement, area: inference, area: numerics | P1 | S | PERF §2/§3 rank 3, AA (Flash eligibility), R | — | transformer_layers.py ~L198-208 and ~L305-309 pass a float mask; cached decode rebuilds a full mask per layer per token. Use `is_causal=True` when q_len == kv_len, no mask when q_len == 1, keep an explicit (boolean) mask only for q_len > 1 with a cache. Measured 1.52x at T=1024 on CPU, identical outputs. AC: outputs equal within 1e-6 on the existing generation and LM tests. |
| FEAT-146 | Build Adam and AdamW with fused=True where torch supports it | enhancement, area: training | P2 | M | PERF §2/§3 rank 2 | — | nn/enum/optims.py never sets `fused=`; measured 2,037 → 821 µs per Adam step on CPU. Feature-detect per torch version and device (conflict 6); fall back to foreach. Record `fused` in run metadata, not the run id. Numeric tolerance AC. |
| FEAT-147 | Rescale accumulated gradients with one foreach call | enhancement, area: training | P2 | M | PERF §2/§3 rank 4 | — | Find the per-parameter Python rescale loop in the update engine (_update_engine.py). Replace with `torch._foreach_mul_` on grads grouped by device/dtype; skip when the scale is exactly 1 (one-batch windows). Bit-identical AC. |
| FEAT-148 | Let NNx-built DataLoaders use workers and pinned memory | enhancement, area: data | P2 | M | PERF §1/§3 rank 5 | — | Find every DataLoader NNx builds (num_workers=0, no pin_memory, blocking `.to()`). Add `num_workers`, `pin_memory`, `persistent_workers` to the params that build them (exact class), defaults unchanged; use `non_blocking=True` for host→device copies when the source is pinned. Run id unchanged for defaults. |
| FEAT-149 | Add a train-step overhead benchmark and a CI job that gates it | enhancement, github_actions, area: execution | P2 | M | PERF §3 rank 6, `code/arch_a/00_overhead.py` | FEAT-144 | `scripts/bench/train_step_overhead.py`: tiny MLP (exact shapes), raw loop vs `NNModel.train`, 1 thread, process_time, min of 7; exits non-zero above 1.5x. Add a CI job (exact YAML) on Linux CPU. Respect the repo's existing workflow conventions. |
| FEAT-150 | Add a verbose switch to train() | enhancement, area: fluent-api | P3 | M | PA Q12 (P-VERBOSE) | — | `train()` always prints the config table; add `verbose: bool = True` to the train params or `train()` (pick one by reading the code and say why), not part of the run id; `NNX_TQDM_DISABLE` stays as is. |
| FEAT-151 | Read all of a microbatch's loss terms from the device in one transfer | enhancement, area: training | P2 | S | GA Q5 (P-AMP A5), PERF §2 (host syncs), objectives.py ~L139-151 | — | Accumulate LossTerm values on device; one host read per window for records; NaN guard semantics unchanged (state exactly where the NaN check happens and that it still refuses the same cases). Bit-identical recorded values AC. |
| FEAT-152 | Allow compile= with objective runs and bf16 | enhancement, area: training, area: execution | P2 | M | PERF §2 (compile wrapper +139 µs, scope), GA Q5 (A4), compilation.py ~L14-21, nn_model.py ~L2238-2250 | FEAT-151 | Today compile is refused for objectives, registered nets and non-fp32. Extend scope to objective runs and bf16 on the built-in nets; drop the per-call RNG/buffer snapshot after the first successful step (or explain why it must stay). Keep refusals that remain, with exact messages. |
| FEAT-153 | Fire on_optimizer_update on every training path and accept update listeners in Trainer | enhancement, area: training | P1 | M | AA ("Does on_optimizer_update fire…"), AB P-STEP-HOOKS, callbacks.py ~L60-66, nn_model.py ~L5656-5707, trainer.py ~L280-294 | — | Fires 0 times on the default step today; Trainer refuses `update_listeners`. Dispatch from the default step's report path and from step-function runs; Trainer calls the hook per committed update. Test counts: default 8 updates → 8 calls; accumulation(2) with 8 microbatches → 4. Related #928, #939. |
| FEAT-154 | Add an on_batch_end callback hook | enhancement, area: training | P2 | S | LT top-10 item 1, AB P-STEP-HOOKS | FEAT-153 | Called after every microbatch on every path, with the batch index and the recorded per-batch values. Exact signature in `Callback`. Respect `distributed` attribute semantics. |
| FEAT-155 | Pass parameter names to optimizer factories | enhancement, area: training | P2 | M | AB P-NAMED-PARAMS, `code/arch_b/14_muon.py`, optimizers.py ~L316-335, param_groups.py | FIX-162, FEAT-146 | Groups carry only tensors/lr/wd today. Add `param_names` (torch's own key where supported, conflict 6) and the matching spec pattern to every group the factory receives; add `options: dict` to `NNParamGroupSpec` passed through per group. AC: a factory that routes 2-D hidden weights to Muon and the rest to AdamW by name. |
| FEAT-156 | Call optimizer.train() and optimizer.eval() around validation and checkpoints | enhancement, area: training | P2 | S | AB P-OPT-MODE, `code/arch_b/16_schedule_free.out` | — | NNx never calls them; Schedule-Free then validates and saves the training iterate (val NLL 1.5341 recorded vs 1.6614 true). Call `eval()` before validation and checkpoint writes, `train()` after, for optimizers that define both (duck-typed), in NNModel and Trainer. |
| FEAT-157 | Add warmup-stable-decay and constant LR schedulers | enhancement, area: training | P2 | M | AB P-SCHED (S part), schedulers.py ~L21-26 | — | New kinds `WSD` (warmup, stable, decay fraction, decay shape linear/cosine/1-sqrt) and `CONSTANT`; builder methods; exact formulas; state in run id only when used. The registry and branching are out of scope. |
| FEAT-158 | Add z-loss to CausalLMTask | enhancement, area: training | P3 | S | AB P-Z-LOSS, `code/arch_b/12_attention_stability.py` | — | `CausalLMTask(z_loss: float = 0.0)`; adds a `z_loss` LossTerm `logsumexp(logits)^2` over valid tokens with weight z_loss; omitted from records and run id when 0. |
| FEAT-159 | Add eval_step_fn to Trainer | enhancement, area: training | P2 | S | AB P-TRAINER-EVAL, GB P-TRAINER-EVAL, trainer.py ~L317-327 | — | Same contract as `NNModel.train(eval_step_fn=)`. |
| FEAT-160 | Add an EMA weight-averaging callback and a shared EMA teacher | enhancement, area: training | P2 | L | GA Q5 P-EMA, LT top-10 item 3 | FEAT-153 | New `src/nnx/ema.py`: `MomentumSchedule`, `EMATeacher` (take over the JEPA paradigm's EMA/placement checks without changing JEPA results), `EMACallback(decay, every=1, eval_with_ema=True)` checkpointed as a component. AC: JEPA tests unchanged; EMA weights match a hand loop. |
| FEAT-161 | Add a logger protocol and a CSV logger | enhancement, area: training | P2 | M | LT top-10 item 2, LS opportunity 3 | — | Define `Logger` protocol (log_hparams, log_metrics(step, values), finalize) over the existing TensorBoard and W&B callbacks (refactor them onto it without behaviour change) and add `CSVLogger(path)`. |
| FEAT-162 | Add an MLflow logger | enhancement, area: training | P2 | M | LS opportunity 3 | FEAT-161 | `MLflowLogger(experiment, run_name=None, tracking_uri=None)` via `nnx._optional.require("mlflow")`, new extra `mlflow`; logs params, metrics, the NNx run id and provenance digest as tags. Test with a file-store tracking URI. |
| FEAT-163 | Let GenerativeNNModel host any registered net that implements forward_with_cache, and return token ids | enhancement, area: inference | P2 | M | AA P-GEN, PA P-GEN, generative_nn_model.py ~L53-57 and ~L256 | — | Today non-built-in nets are refused though the loop duck-types `forward_with_cache`. Relax to a protocol check (exact method signature and cache contract), and add `generate_ids(prompt_ids, …) -> list[int]` sharing the existing loop. Related #1000. |
| FEAT-164 | Batch the logits processors and next-token sampling | enhancement, area: inference | P2 | M | PA Q12 P-GEN (batched processors), PB P-GEN | — | Processors take a single token history today. Make each built-in processor accept `(B, V)` logits and per-row histories, and add `sample_next_tokens(logits, generators)`; the single-row path stays bit-identical. Related #1000. |
| FEAT-165 | Run TransformerNN.forward_with_cache on left-padded batches | enhancement, area: inference | P2 | M | PA Q12 P-GEN (padding-aware cached forward), transformer_nn.py ~L151-182 | FEAT-145 | Add `attention_mask` and `position_ids` to `forward_with_cache`; left-padding; RoPE positions per row; equality AC: each row of a padded batch equals its unpadded single-row run within 1e-5. |
| FEAT-166 | Add GenerativeNNModel.sample returning completion ids, masks and log-probs | enhancement, area: inference | P2 | L | PA Q12 P-GEN (`SampleBatch`), `code/post_a/01_grpo.py`, PB Q14 P-GEN | FEAT-163, FEAT-164, FEAT-165 | `sample(prompts_ids, num_generations, max_new_tokens, temperature, top_k, top_p, stop_token_ids, seed) -> SampleBatch(prompt_ids, prompt_mask, completion_ids, completion_mask, logprobs, group_index, finished)`; on device; n=1 equals `generate_ids` with the same seed (30/30 seeds, as in PB). |
| FEAT-167 | Preallocate the KV cache instead of growing it with torch.cat | enhancement, area: inference | P3 | M | PERF §2 (generation), PB P-GEN static cache | FEAT-165, FEAT-166 | Static cache sized to `max_seq_len` (or prompt + max_new_tokens); outputs identical to the concat cache; measure tok/s on the bench from PERF. |
| FEAT-168 | Add a bidirectional option to TransformerNN | enhancement, area: model-integration | P2 | M | GA Q5 P-TFM-OPTS T1, `code/gen_a/05_masked_diffusion_lm.out` | FEAT-145 | `NNTransformerParams.causal: bool = True` (omitted from state when True). Refuse `causal=False` with cached generation, `CausalLMTask` and GGUF export, exact messages. Reload keeps it (today a patched mask reloads causal: infill 1.000 → 0.300). |
| FEAT-169 | Add QK-norm to TransformerNN attention | enhancement, area: model-integration | P2 | S | AB P-TFM-OPTS, `code/arch_b/12_attention_stability.py` | FEAT-168 | `qk_norm: bool = False`: RMSNorm per head on q and k before RoPE (state the order used by OLMo2/Qwen3 and cite it). GGUF/HF export refuse it until supported. |
| FEAT-170 | Add a gated attention output option to TransformerNN | enhancement, area: model-integration | P2 | S | AA (gated attention), `code/arch_a/01_gated_attention.py` | FEAT-169 | `attn_gate: Literal["none","elementwise","headwise"] = "none"`: `o = W_o(SDPA(...) * sigmoid(W_g x))`. Exports refuse it. Cite the NeurIPS 2025 paper and the Qwen code. |
| FEAT-171 | Add grouped-query attention to TransformerNN | enhancement, area: model-integration | P2 | M | AA P-TFM-OPTS GQA, transformer_nn.py ~L169 head-count check | FEAT-170, FEAT-165, FEAT-174, FEAT-175 | `n_kv_heads: int | None = None` (None = n_heads); fused QKV split sizes; KV cache stores n_kv_heads; GGUF/HF exports write `head_count_kv`/`num_key_value_heads` only after FEAT-174/175 support it, else refuse. |
| FEAT-172 | Add a Dynamic Tanh normalization option to TransformerNN | enhancement, area: model-integration | P3 | S | AB P-TFM-OPTS norm, `code/arch_b/10_dyt.py` | FEAT-171 | `norm: Literal["rms","dyt"] = "rms"`; DyT(alpha init 0.5 or the paper's LLM init — verify and cite). Exports refuse dyt. |
| FEAT-173 | Add activation checkpointing to TransformerNN blocks | enhancement, area: model-integration, area: training | P3 | S | PERF §3 rank 10, LT top-10 item 7 | FEAT-172 | `NNTransformerParams.activation_checkpointing: bool = False` using `torch.utils.checkpoint(use_reentrant=False)` per block in training only; not part of the run id? (decide by reading how other runtime-only flags are treated; state it). Gradient equality AC. |
| FEAT-174 | Export TransformerNN as a Hugging Face Llama checkpoint | enhancement, area: interoperability | P2 | M | LS opportunity 1 (Q/K permutation, `architectures`), R "Consequence for vLLM" | — | `to_hf_llama(directory)`: `config.json` with `"architectures": ["LlamaForCausalLM"]`, safetensors with HF names, Q/K rows permuted from consecutive-pair to rotate-half; refuse options HF Llama can't express. Parity test vs `transformers.LlamaForCausalLM` logits ≤ 1e-4 behind `importorskip("transformers")`; state which extra/group provides transformers in CI. |
| FEAT-175 | Write stock llama-architecture GGUF files | enhancement, area: interoperability | P2 | M | LS opportunity 2, R "Consequence for GGUF", interop/gguf/writer.py ~L142, ~L269-286 | — | `write_gguf(..., architecture="llama")` (default stays `nnx_transformer`): llama key names, tensor names per gguf-py's LLAMA map, no Q/K permutation (consecutive-pair RoPE matches llama.cpp NORM), tokenizer pre-tokenizer and special ids. Tests: gguf-py reader round trip; optional llama-cpp-python logits parity behind importorskip. |
| FEAT-176 | Write Q8_0 and Q4_0 GGUF tensors | enhancement, area: interoperability | P3 | M | PB Q14 QR-8, `code/post_b/09_gptq.out` (Q4_0 bytes round trip) | FEAT-175 | `write_gguf(..., quantization="Q8_0"|"Q4_0")` via gguf-py's pure-Python quantizers; norms and embeddings rules (which tensors stay F32/F16 — follow llama.cpp's convert rules, cite); dequantized round-trip AC. |
| FEAT-177 | Add executed ONNX parity profiles for TransformerNN and ConvNN | enhancement, area: interoperability | P2 | M | ML phase 1, LS (ONNX), export_conformance.py ~L31-41 | — | Today only FeedFwdNN 4-8-2 has executed ONNX Runtime parity. Add profiles (exact small configs) under both `dynamo=False` and `dynamo=True` (skip dynamo on torch < 2.9 if unsupported; conflict 6). Related #994. |
| FEAT-178 | Export a model as a torch.export / AOTInductor package | enhancement, area: interoperability | P3 | M | ML phase 1, LS opportunity 6 | FEAT-177 | `NNModel.to_pt2(path, example_input)` via `torch.export` + `torch._inductor.aoti_compile_and_package`; conformance profile loads it with `aoti_load_package` and compares outputs; feature-detect torch (conflict 6). |
| FEAT-179 | Publish JSON Schemas and golden vectors for bundles, calibrators, abstention policies and decision records | enhancement, area: interoperability, area: persistence | P3 | M | ML phase 2, R "Verdict by meaning" | FEAT-201 | `schemas/` with one Draft 2020-12 schema per artifact (list the exact artifact kinds and versions from the code), golden vectors under `tests/golden/`, a test that validates current writers' output against the schemas (jsonschema behind a dev dependency). |
| FEAT-180 | Make DPO's response log-prob helper public | enhancement, area: training | P2 | M | PA Q12 P-PREF-LOSS F1, dpo.py ~L334 | FIX-164 | `nnx.paradigms.dpo.response_logprobs(net, prompt_ids, response_ids, pad_token_id, *, per_token=False)`; the private name stays as an alias; docs. |
| FEAT-181 | Add dpo_objective with TRL's loss types and a single concatenated forward | enhancement, area: training | P2 | L | PA Q12 P-PREF-LOSS F2, `code/post_a/03_dpo_family.py`, `04_simpo_orpo.py` | FEAT-180, FEAT-185 | `dpo_objective(ref, *, loss_type="sigmoid"|"hinge"|"ipo"|"robust"|"sigmoid_norm"|"simpo"|"orpo", beta, label_smoothing, rpo_alpha, simpo_gamma)`; `ref=None` for reference-free types; bf16 and accumulation allowed (objective engine). Parity: sigmoid equals the existing factory to 1e-6. |
| FEAT-182 | Add kto_objective and an unpaired preference dataset | enhancement, area: training, area: data | P3 | L | PA Q12 P-PREF-LOSS (KTO), `code/post_a/05_kto.py` | FEAT-181, FEAT-185 | `NNUnpairedPreferenceDataset(prompts, completions, labels)` and `kto_objective(ref, beta, desirable_weight, undesirable_weight)` with the KL baseline as in TRL 1.19 (cite). |
| FEAT-183 | Add LoRA merge, unmerge and disable | enhancement, area: peft | P2 | M | PA Q12 P-LORA-OPS, `code/post_a/07_lora_upgrades.py` | FIX-166 | `merge_lora(net)`, `unmerge_lora(net)`, `disable_adapters(net)` context manager; merge/unmerge diff ≤ 1e-6; disabled output equals base. |
| FEAT-184 | Add rsLoRA scaling, PiSSA initialisation and freeze_others to apply_lora_to | enhancement, area: peft | P3 | M | PA Q12 P-LORA-OPS, `code/post_a/07_lora_upgrades.py` | FEAT-183 | `use_rslora` (alpha/sqrt(r)), `init="default"|"pissa"`, `freeze_others=False` (today 672 non-adapter params stay trainable); refuse an adapter-only save of a PiSSA model (the base changed). Respect #996. |
| FEAT-185 | Add a frozen reference-model component saved once per run | enhancement, area: training, area: persistence | P2 | L | PA Q12 P-AMP-PARADIGMS A1-A2, `code/post_a/01_grpo.py` (FrozenModelState) | — | Public `freeze_reference(model)` and `FrozenModel(model, save="once")` component stored once by digest instead of in every checkpoint (8 copies in a 3-epoch run today). |
| FEAT-186 | Add a GRPO-family objective | enhancement, area: training | P3 | L | PA Q12 P-RL, `code/post_a/01_grpo.py`, `02_grpo_variants.py` | FEAT-166, FEAT-185 | `grpo_objective(reward_fn, ref_model, num_generations, max_new_tokens, loss_type="grpo"|"dapo"|"dr_grpo"|"gspo"|"cispo", scale_rewards, beta, epsilon, epsilon_high, …)` using TRL 1.19 names; parity with the script's losses (diff 0.0). |
| FEAT-187 | Add an on-policy distillation objective | enhancement, area: training | P3 | M | PA Q12 P-RL (twin), `code/post_a/06_onpolicy_distill.py` | FEAT-186 | `onpolicy_distill_objective(teacher, mode="reverse_kl"|"gkd", num_generations, max_new_tokens)`. |
| FEAT-188 | Add a StochasticObjective base with a checkpointed generator | enhancement, area: training | P2 | M | GA Q5 P-OBJ-BASE, GB P-SAMPLED-OBJ | FIX-161 | Base class in objectives.py holding a seeded `torch.Generator`, its component state, and `ctx.device` helper; refactor `DiffusionObjective` onto it without changing its draws (bit-identical AC). Respect #960. |
| FEAT-189 | Add a flow-matching objective | enhancement, area: training | P2 | L | GA Q5 P-FLOW F1, `code/gen_a/01_flow_matching.py` | FEAT-188, FEAT-193 | `flow_matching_objective(prediction="velocity"|"x", time_sampler=TimeSampler.uniform()|.logit_normal(m,s), coupling="independent"|"ot", label_dropout=0.0)` in `nnx.diffusion`; OT coupling via scipy's assignment if scipy is a dependency, else refuse (check). Parity with the script. |
| FEAT-190 | Add an ODE sampler with Euler and Heun steps and classifier-free guidance | enhancement, area: inference | P2 | M | GA Q5 P-FLOW F2, `code/gen_a/01_flow_matching.py` | FEAT-189 | `ode_sample(model, shape, steps, solver="euler"|"heun", guidance_scale=1.0, labels=None, generator=None)`; parity with the script's sampler. |
| FEAT-191 | Add the SigLIP sigmoid contrastive loss and objective | enhancement, area: training | P3 | M | GA Q5 P-SSL-LOSSES S1, `code/gen_a/08_siglip.py` | FEAT-193 | `sigmoid_contrastive_loss(img, txt, t, b)` and objective with learnable t, b; `batch_coupled=True`. Related #1003 (do not change `train_contrastive`). |
| FEAT-192 | Add SIGReg and a LeJEPA objective | enhancement, area: training | P3 | M | GA Q5 P-SSL-LOSSES S2, `code/gen_a/06_lejepa_sigreg.py` | FEAT-188, FEAT-193 | Clean-room from the paper (the official code is CC BY-NC 4.0; do not copy it): Epps–Pulley test over random projections; exact formula and constants with citations. `batch_coupled=True`. |
| FEAT-193 | Let objectives declare batch coupling so accumulation is refused uniformly | enhancement, area: training | P2 | S | GA Q5 P-AMP A2, `code/gen_a/08_siglip.out` (2×64 vs 128 gradients 6.3x apart) | — | `Objective.batch_coupled: bool = False`; the engine refuses `accumulate_grad > 1` with an exact message when True; set it on existing batch-coupled objectives (find them: SimCLR NT-Xent? check). |
| FEAT-194 | Add nnx.capture for activation statistics over named modules | enhancement, area: model-transforms | P2 | M | PB Q14 P-CALIB-CAPTURE, GB P-CALIB-CAPTURE | — | `capture(model, data, targets=("blocks.*",), stats=("inputs","input_sq_sum","hessian"), max_batches)` returning per-module tensors; streaming reductions; hooks always removed (try/finally). Used later by GPTQ/Wanda/SAE. |
| FEAT-195 | Add a QuantizedLinear container that saves and reloads | enhancement, area: model-transforms, area: persistence | P3 | M | PB Q14 QR-1 | FIX-159 | Plain-tensor codes + scales + zeros (int4 packed in uint8, group size) with a dequantizing forward; survives `save_pretrained`/`from_checkpoint` via a recorded transform op. |
| FEAT-196 | Open the transform recipe to registered op types | enhancement, area: model-transforms, area: persistence | P3 | L | PB Q14 QR-2 | FIX-159, FEAT-195 | Today `TransformRecipe`/`TransformOp` accept only lora and low_rank (+ QAT replay). Add `register_transform_op(name, version, apply_fn)`, replay on load, refusal for unknown ops. Blocked by #924 too. |
| FEAT-197 | Add GPTQ weight quantization | enhancement, area: model-transforms | P3 | L | PB Q14 QR-4, `code/post_b/09_gptq.py` | FEAT-194, FEAT-195 | `nnx.quantize.quantize(model, method="gptq", data, targets, bits=4, group_size, percdamp, sequential=True)`; error < round-to-nearest AC (69.9 vs 132.5 on the script's toy). |
| FEAT-198 | Add Wanda pruning | enhancement, area: model-transforms | P3 | M | PB Q14 P-PRUNE-REGISTRY, `code/post_b/14_wanda.py` | FEAT-194, FIX-163 | `nnx.prune.prune(model, sparsity, targets, method="wanda", data, n_m=None)`, per-output-row comparison (not torchao's per-layer); KL vs dense below magnitude AC. |
| FEAT-199 | Move QAT onto torchao's QATConfig | enhancement, area: model-transforms | P3 | M | PB Q14 QR-7, LS (QAT legacy), qat.py ~L95 | — | Replace `Int8DynActInt4WeightQATQuantizer` with `QATConfig` + `Int8DynamicActivationIntxWeightConfig(int4, PerGroup)`; old checkpoints still replay (state how); torchao floor version check. |
| FEAT-200 | Add model merging: task arithmetic, TIES and DARE | enhancement, area: model-transforms | P3 | L | PB Q14 P-MERGE, `code/post_b/15_merge.py` | — | `nnx.merge.merge(base, finetuned: list, method, weights, density, seed)` over same-architecture nets; lineage recorded in provenance. Note PB's caveat on TIES weight semantics. |
| FEAT-201 | Add split-conformal prediction sets with a JSON artifact | enhancement, area: evaluation, area: decisions | P2 | L | GB P-CONFORMAL, `code/gen_b/15_conformal.py`, LS opportunity 4 | — | `nnx/conformal.py`: `fit_conformal_sets(probs, y, score="lac"|"aps", alpha, split_id, test_split_id, …) -> ConformalSets` with an `nnx.conformal/1` artifact following calibration.py's digest and split conventions; coverage AC over 300 re-splits (mean within 0.005 of 1-α). Write from papers (TorchCP is LGPL). |
| FEAT-202 | Add a set-size abstention policy fed by a conformal artifact | enhancement, area: decisions | P2 | M | GB P-CONFORMAL (set_size kind) | FEAT-201 | `AbstentionPolicy(kind="set_size", threshold=1, conformal_id=…)`: abstain unless the set is a singleton. Respect #909. |
| FEAT-203 | Add a conformal risk-control basis to select_threshold | enhancement, area: decisions | P3 | M | GB P-CONFORMAL (CRC basis), abstention.py ~L1198-1220 | FEAT-201 | `basis="conformal_risk_control"` (today locked to "empirical"); Angelopoulos et al. CRC bound; mean risk ≤ target AC (0.0493 vs 0.05 over 300 re-splits). Related #890. |
| FEAT-204 | Add vector and matrix temperature scaling and adaptive ECE | enhancement, area: evaluation | P3 | L | LS opportunity 7, R | FEAT-201 | Extend calibration.py with `fit_vector_scaling`, `fit_matrix_scaling` (same artifact conventions, new artifact kind version) and `adaptive_ece(probs, y, n_bins)`; netcal semantics cited. |
| FEAT-205 | Add a pinball loss and quantile predictions | enhancement, area: training, area: evaluation | P3 | L | GB P-QUANTILE, `code/gen_b/12_quantile_forecaster.py` | — | Today `Losses` is a closed 4-member enum and `predict()` argmaxes over the quantile axis. Add a quantile task kind with `quantiles=(…)`, `pinball_loss`, and `QuantilePrediction` from `predict()`. |
| FEAT-206 | Gather confusion counts instead of outputs under DDP | enhancement, area: execution | P3 | M | PERF §3 rank 11, distributed.py | FEAT-144 | Today every DDP step all-gathers every batch's outputs and targets. With FEAT-144's counts, all-reduce the counts instead (when no `extra_metrics`); global records identical AC (2-rank CPU torchrun test exists — find it). |
| FEAT-207 | Add a Hugging Face datasets adapter that records the dataset identity | enhancement, area: data | P3 | M | LS opportunity 8, LT top-10 item 8 | — | `from_hf_dataset(ds, columns=…, split=…)` producing NNx's dataset/loader types; provenance records `datasets` repo id, revision (commit sha), config and split fingerprint; behind a `datasets` extra (check whether one exists). |

## Changes made while writing (the tickets are authoritative)

The Size and Depends columns above were synced from the finished tickets. Other changes from the original plan:

**Priority and status**
- **Priority raised:** FEAT-169, FEAT-170, FEAT-185 and FEAT-193 move from P3 to P2, because P2 tickets depend on them.
- **FIX-171 dropped.** No breaking huggingface_hub or sentence-transformers major exists for the APIs NNx uses (`PyTorchModelHubMixin`, `snapshot_download`), and 226 tests pass on the latest releases.

**Performance and training engine**
- **FEAT-144** scores confusion counts inside `NNEvaluationDataPoint.of` instead of passing `bounded=True`: that path measured 8.4× → 2× against the raw loop. Values stay bit-identical on scikit-learn ≥ 1.4.
- **FEAT-145** keeps float additive masks; the plan said boolean.
- **FEAT-147:** one-batch windows scale by 1/N, so there is no skip.
- **FEAT-149** gates at 3× (1.5× cannot pass; measured 1.90–2.65×).
- **FEAT-151** was retitled: one batched device read per microbatch. A per-window read would change the record contract and the NaN guard.
- **FEAT-155:** torch accepts `param_names` only from 2.6, so it is feature-detected.
- **FEAT-206** gathers per-rank counts in the existing records gather, not an all-reduce: the counts are variable-size.

**Generation**
- **FEAT-164** uses `generator`, singular.
- **FEAT-166** adds `pad_token_id`. Its log-probs follow TRL: `log_softmax(logits / T)` before top-k/top-p.
- **FEAT-167** also depends on FEAT-166.

**TransformerNN options and export**
- **FEAT-171** supports GQA in the HF and GGUF exports (it does not refuse it), so it lands after FEAT-174 and FEAT-175.
- **FEAT-173:** activation checkpointing enters the run id when True.
- **FEAT-179** takes Concepts §31 (FEAT-201 takes §30) and lands after FEAT-201.
- **DEC-032 option A** takes API catalog §2.33 (FEAT-201 takes §2.32).

**Objectives and post-training**
- **FEAT-181 and FEAT-182** depend on FEAT-185.
- **FEAT-185:** `freeze_reference(model, *, policy=None)` and `FrozenModel(model, *, name="reference", save="once")` live in the new `src/nnx/reference_models.py` (putting them in `components.py` would be an import cycle).
- **FEAT-186 and FEAT-187** define a public `spec()` (= `_spec()`), so FIX-161 puts their settings in the run id.
- **FEAT-188** lands after FIX-161. Its `StochasticObjective` adds `resume_spec()` (default `spec()`). `DiffusionObjective` overrides `resume_spec()` to keep the identity it has saved since #257, while FIX-161's public `spec()` feeds the run id.
- **FEAT-189** also depends on FEAT-193.

**Persistence and compression**
- **FEAT-195** supports 2, 3, 4 and 8 bits. Its signature is `QuantizedLinear.from_codes(codes, scales, zeros, *, bits, group_size, bias=None)`; FEAT-197 uses it.
- **FEAT-196** also depends on FEAT-195 and names the registry key `id`.

**Reliability**
- **FEAT-204** depends on FEAT-201.
- **FEAT-205** adds `predict_quantiles()`, because `predict()` returns a fixed two-array tuple.
- **FEAT-201** uses the exact finite-sample rank; the study's quantile was one rank high.
