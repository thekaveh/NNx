---
id: FEAT-152
title: "[FEAT-152] Allow compile= with objective runs and bf16"
labels: ["enhancement", "area: training", "area: execution", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PERF §2 (compile wrapper, scope)", "GA Q5 (P-AMP A4)"]
depends_on: ["FEAT-151"]
related_issues: [510, 264]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-152: `train(compile=CompileSpec())` refuses every objective run and every bf16 run, so the standard fast recipe (bf16 autocast plus `torch.compile`) cannot be assembled in NNx. Allow both on the built-in nets: compile the objective's forward through the session the default step already uses, wrap the engine's backward the same way, route the causal-LM task's forward through it, and accept `bf16`. Keep the refusals that still protect a correct, recorded run, with their reasons stated below. The per-call snapshot stays; this ticket says why.

## Context

**What happens today.** `_compile_session` (`src/nnx/nn/nn_model.py`) refuses before any run is reserved:

```python
    if objective is not None or train_step_fn not in (None, default_train_step):
        raise ValueError(
            "compile= covers the built-in train step only; drop train_step_fn / objective, or compile inside your own step"
        )
    net = model.params.net
    if not isinstance(net, Nets) or net in _GRAPH_NETS:
        raise ValueError(f"compile= covers the built-in non-graph nets only, got {net!r}")
    if precision.effective != "fp32":
        raise ValueError(
            f"compile= covers full-precision (fp32) forwards only; this run trains in {precision.effective}"
        )
```

**Why it matters.** The roadmap study ([performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2) found that "compile refuses bf16 and objectives", so the bf16 + `torch.compile` recipe is out of reach, and [nnx_mapping_generative_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md) Q5 item A4 hit the objective refusal in its flow-matching script ([code/gen_a/01_flow_matching.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/01_flow_matching.out)). Objective runs are NNx's recommended path for distillation, diffusion, JEPA and causal LM.

**Every refusal at `747ac31`, and what this ticket does with it.**

| Refusal | Decision | Reason |
|---|---|---|
| `compile` not a `CompileSpec` (`TypeError`) | stays | input validation |
| `objective is not None` | **dropped** | an objective's forward goes through `model._net_forward` (supervised, KD student, diffusion, JEPA context encoder) or, after step 3, through the session; its backward runs inside the engine, which step 2 wraps exactly as the default step wraps its own |
| custom `train_step_fn` | stays (new text) | the step owns its forward and backward; NNx cannot wrap a backward it does not run, so a backward compile failure could not be recorded honestly |
| custom module / registered or graph net | stays | graph nets carry Python-side state and dynamic shapes; a custom module may hold arbitrary Python state the eager restart cannot replay |
| `precision.effective != "fp32"` | **narrowed to fp16** | bf16 autocast is entered outside the compiled call and dynamo guards on the autocast state; bf16 has no scaler. fp16 runs a `GradScaler` on CUDA only, which CI cannot exercise, so it stays refused |
| topology-changing callbacks (#510) | stays | the compiled forward would not see a swapped module |
| DDP | stays (unchanged, elsewhere) | `_net_forward` routes through one session: compile or DDP |

**Why the per-call snapshot stays.** Every compiled training forward clones the RNG state and any buffer changed since the last call (`_Snapshot`) and enters `_strict_recompiles` (a `torch._dynamo.config.patch`). The study measured the compile wrapper at +139 µs per call on a tiny MLP (eager 171 µs, direct `torch.compile` 222 µs, NNx session 361 µs); on the same kind of MLP, a local re-measurement at `747ac31` split the ~60 µs session overhead into ~40 µs for the config patch and ~15 µs for the snapshot. Both stay:
- Any later call can recompile (a new batch shape such as the epoch's last partial batch, a train/eval flip, a dtype change). A recompile can fail, and both failure policies need the state from before that call: `on_failure="eager"` re-runs it eagerly from that state, `on_failure="error"` restores the buffers before raising (`test_a_compile_failure_under_the_error_policy_leaves_buffers_as_found`). A first successful step proves nothing about later calls.
- The snapshot is already incremental: it re-clones only buffers changed since the previous call (`test_the_snapshot_reclones_only_buffers_changed_since_the_previous_call`).
- Holding the config patch for a whole fit would change `torch._dynamo.config` for user code that runs between forwards (callbacks, step functions, a user's own `torch.compile`). The inference session holds it once only because nothing else runs inside its loop.

**History.** #510 made a `writer_only(...)`-wrapped topology-changing callback refused like a direct one; unchanged here. #264 (FEAT-029) introduced `compile=` with this scope.

**Background for the worker.**
- `CompileSpec(backend="inductor", mode=None, fullgraph=False, dynamic=None, on_failure="error")`: the `compile=` argument of `NNModel.train`. Tests use `backend="aot_eager"` (dynamo + AOTAutograd, no C++ toolchain).
- `_CompileSession` (`src/nnx/compilation.py`): built per `train()` call beside `model.net` (never assigned to it). `forward(*args, **kwargs)` runs the compiled module; `backward()` is a context manager the backward pass must run inside, so a compile failure on first backward is recorded `failed` and never retried. `record.effective` is `pending` until the first compiled forward, then `compiled`, `eager` (restarted) or `failed`.
- `model._net_forward(args, kwargs)`: calls the compile session (or the DDP wrapper) when one is attached, else `model.net`, then applies a registered module's output adapter.
- Objective run: `train(objective=...)`; per microbatch `_objective_microbatch` runs the objective under the engine's autocast and calls `engine.accumulate(terms)`, which back-propagates.
- bf16 autocast: `torch.autocast(device_type, dtype=torch.bfloat16)` runs matmuls in bfloat16 with no loss scaling. Dynamo records the active autocast state as a guard, so a compiled region called inside an autocast context traces in bf16. Supported since torch 2.1; NNx's floor is torch 2.4, and the floor-deps CI lane runs these tests on 2.4.1.

**Proposal.**

1. `src/nnx/nn/nn_model.py`, `_compile_session`: drop the `objective` parameter (update the one call site in `NNModel.train`: `_compile_session(self, compile, train_step_fn, callbacks, precision)`), change the docstring's scope sentence to "built-in non-graph nets, the default step or an objective, fp32 or bf16 and no topology-changing callback", and replace the two refusals with:

   ```python
       if train_step_fn not in (None, default_train_step):
           raise ValueError(
               "compile= covers the built-in train step and objectives only; drop train_step_fn, or compile inside "
               "your own step"
           )
   ```
   ```python
       if precision.effective not in ("fp32", "bf16"):
           raise ValueError(
               f"compile= covers fp32 and bf16 forwards only; this run trains in {precision.effective}: train in "
               "bf16 or fp32, or without compile="
           )
   ```

2. Same file, `_objective_microbatch`: replace `engine.accumulate(result.terms, closes_window=close_window)` with:

   ```python
       # FEAT-152: a compiled fit's backward may compile on first use; its
       # failure is recorded honestly (never retried), as in the default step.
       session = getattr(model, "_compile_session", None)
       with contextlib.nullcontext() if session is None else session.backward():
           engine.accumulate(result.terms, closes_window=close_window)
   ```

3. `src/nnx/lm_tasks.py`, `CausalLMTask.logits`: it calls `model.net` directly, so a compiled causal-LM fit would train eager while recording `compile=`. Replace `raw = model.net(inputs.to(model.device))` with:

   ```python
           inputs = inputs.to(model.device)
           session = getattr(model, "_compile_session", None)  # FEAT-152: a compiled fit's forward
           raw = model.net(inputs) if session is None else session.forward(inputs)
   ```

4. `src/nnx/objectives.py`, `ObjectiveContext`: add a public method above `full_precision`:

   ```python
       def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
           """``model.net``'s output for ``args`` — through the compiled
           forward under ``train(compile=...)`` — after the model's batch
           adapter, if any. Use it instead of calling ``model.net`` directly."""
           return self.model._net_forward(args, kwargs)
   ```
   No refusals. It is a method of an exported class, so no `__all__` change.

5. `src/nnx/nn/nn_model.py`: add above `_record_of`:

   ```python
   def _warn_uncompiled(session: _CompileSession) -> None:
       """Warn when a compiled fit's first epoch ran no forward through the
       compile session (FEAT-152): an objective that calls ``model.net``
       directly trains eager while the run records ``compile=``."""
       if session.record.effective != "pending":
           return
       from .callbacks import _warn_at_user_frame

       _warn_at_user_frame(
           "compile= compiled no forward in the first epoch: the objective calls model.net directly, so the run "
           "trains eager; call ctx.forward(...) in the objective instead"
       )
   ```
   and in `NNModel._train_impl`, directly after `_require_epoch_batches(records, idx_epoch)`:

   ```python
                   if compile_session is not None and idx_epoch == start_epoch:
                       _warn_uncompiled(compile_session)
   ```

6. `src/nnx/compilation.py` module docstring, the **Scope** bullet: replace "full precision (FP32: no autocast), the default train step (no ``train_step_fn`` or ``objective``)," with "FP32 or BF16 (FP16 is refused), the default train step or an objective (no ``train_step_fn``; an objective calls the net through ``ObjectiveContext.forward``),". Add one sentence to the **Failure policy** bullet: "Every training forward snapshots the RNG state and changed buffers, because any later call can recompile and fail."

7. Docs:
   - `docs/concepts.md` §28, **Scope** bullet: replace "the default train step (no `train_step_fn` or `objective`) and full precision (FP32)" with "the default train step or an objective (no `train_step_fn`), and FP32 or BF16 (FP16 is refused)". Append to the bullet: "An objective must call the net through `ctx.forward(...)`; an objective that calls `model.net` directly trains eager, and the fit warns after its first epoch."
   - `docs/comparison.md` line 62: "for the built-in step's FP32 forward on built-in non-graph nets" → "for the built-in step's or an objective's FP32 or BF16 forward on built-in non-graph nets". Lines 227–229: "covers the built-in train step's full-precision (FP32) forward on built-in non-graph nets. It is refused with custom steps, reduced precision or" → "covers the built-in train step's and objectives' FP32 or BF16 forward on built-in non-graph nets. It is refused with custom steps, FP16 or".
   - `docs/feature-composition.yaml`, `MT-05`: `features: [torch.compile, custom train step or fp16 precision]`; `entry_point: NNModel.train(compile=CompileSpec(), train_step_fn=... | precision=fp16)`; `expected: Refused up front; compile covers the built-in train step and objectives in FP32 or BF16 on built-in non-graph nets.` Regenerate `docs/feature-composition.md` with `uv run python scripts/check_feature_composition.py --render` and verify with `--check`.
   - `uv run python -m scripts.docs.build_api_reference` (the `ObjectiveContext` docstring is in `docs/api.md`).

8. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65): add these two bullets as the last bullets of that list. ``- **`compile=` covers objective runs and bf16.** `train(compile=CompileSpec(), objective=...)` compiles the objective's forward (through `ObjectiveContext.forward` and the causal-LM task) and its backward, and bf16 runs compile too. Custom `train_step_fn`, fp16, custom and graph nets and topology-changing callbacks stay refused.`` Then: ``- **`ObjectiveContext.forward(*args, **kwargs)`** calls the model's net the way NNx does (compiled under `compile=`).``

**Worker setup.** Branch from `develop` after FEAT-151 merges. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_compile_objectives.py` (CPU, `FAST = CompileSpec(backend="aot_eager")`, `torch._dynamo.reset()` around each test, 2 epochs, SGD lr 0.1, `accumulate_grad_batches=2`). Check: `uv run pytest tests/test_compile_objectives.py -q`
  - `test_a_compiled_objective_run_matches_the_eager_one`: `FEED_FWD` 4→8→3, 4 batches of 8 rows, `supervised_objective()`; weights match eager within `rtol=1e-5, atol=1e-6`; recorded losses `pytest.approx(rel=1e-5)`; `run.compile.effective == "compiled"`.
  - `test_a_compiled_bf16_run_matches_the_eager_bf16_one`: the same net with `precision=PrecisionPolicy("bf16")`, default step; weights match the eager bf16 run within `rtol=1e-2, atol=1e-2`; `run.compile.effective == "compiled"`.
  - `test_a_compiled_causal_lm_objective_compiles_its_forward`: the `TRANSFORMER` net of `tests/test_compile_execution.py::_transformer` with `CausalLMTask(vocab_size=16, alignment="pre_shifted").objective()`; weights match eager within `rtol=1e-4, atol=1e-5`; `run.compile.effective == "compiled"`.
  - `test_an_objective_that_bypasses_the_compiled_forward_is_warned_once`: an objective calling `ctx.model.net(x)` warns `RuntimeWarning` matching "compiled no forward in the first epoch" exactly once and records `pending`; the same objective written with `ctx.forward(x)` records `compiled` and does not warn.
  - `test_fp16_and_step_functions_stay_refused`: a `train_step_fn` is refused with "built-in train step and objectives only; drop train_step_fn" and no run directory is left; `_compile_session(model, FAST, None, None, types.SimpleNamespace(effective="fp16"))` raises `ValueError` matching "fp32 and bf16 forwards only; this run trains in fp16".
- [ ] Written first: on `develop`, the objective, bf16 and LM tests fail with the old refusals. Check: `uv run pytest tests/test_compile_objectives.py -q` on `develop` with only the test added
- [ ] `tests/test_compile_execution.py::test_out_of_scope_requests_are_refused_up_front`: delete the line `_refused(_feed_fwd(precision=PrecisionPolicy("bf16")), ValueError, "fp32", compile=FAST)`; the other refusals there pass unchanged. Check: `uv run pytest tests/test_compile_execution.py -q`
- [ ] The objective suites pass. Check: `uv run pytest tests/test_objective_engine.py tests/test_causal_lm_task.py tests/test_jepa_objective.py tests/test_diffusion_objective.py -q`
- [ ] The feature-composition page matches its registry. Check: `uv run python scripts/check_feature_composition.py --check`
- [ ] Docs are current. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] Both CHANGELOG bullets are under `[Unreleased]` → `### Added`. Check: `grep -n "covers objective runs and bf16\|ObjectiveContext.forward" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L2225-L2259](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2225-L2259) | `_compile_session` and every refusal |
| [nn_model.py L3089-L3147](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3089-L3147) | `_objective_microbatch`: the engine's backward runs outside any session context |
| [nn_model.py L3281-L3288](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3281-L3288) | the default step's `session.backward()` pattern |
| [nn_model.py L6557-L6562](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6557-L6562) | `_net_forward`: compile session or DDP wrapper |
| [lm_tasks.py L432-L434](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L432-L434) | `CausalLMTask.logits` calls `model.net` directly |
| [objectives.py L154-L175](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L154-L175) | `ObjectiveContext`: no forward helper |
| [compilation.py L14-L21](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/compilation.py#L14-L21) | documented scope |
| [compilation.py L405-L420](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/compilation.py#L405-L420) | per-call snapshot and strict-recompile patch |
| [test_compile_execution.py L448-L461](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_compile_execution.py#L448-L461) | refusal test with the bf16 line |
| [docs/concepts.md L3662-L3666](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L3662-L3666) | §28 scope text |
| [docs/feature-composition.yaml L321-L330](https://github.com/thekaveh/NNx/blob/747ac31/docs/feature-composition.yaml#L321-L330) | MT-05 row |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §2: scope, per-call snapshot, +139 µs wrapper |
| [nnx_mapping_generative_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md) | Q5 A4: compile refused for objectives |
| #510, #264 | topology-changing callbacks stay refused; origin of `compile=` |

## Scope

**In:** objective runs and bf16 under `compile=` on built-in non-graph nets; the engine's backward in the session; `CausalLMTask.logits` and `ObjectiveContext.forward`; the first-epoch warning; docs, composition row, tests.

**Out:** fp16 with `compile=` (CUDA-only, needs a GPU lane); custom `train_step_fn`; graph and registered nets; `compile=` under DDP (DEC-031, FEAT-206); `compile=` for `Trainer` (it has no `compile` argument); lowering the per-call overhead (kept, see Context); compiling a KD teacher's forward.

## Dependencies

**Blocked by:** FEAT-151.
**Blocks:** FEAT-082 (#931) (it converts this ticket's function-local `_warn_at_user_frame` import in `_warn_uncompiled`).
**Related:** #510, #264.
