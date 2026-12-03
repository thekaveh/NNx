---
id: FEAT-158
title: "[FEAT-158] Add z-loss to CausalLMTask"
labels: ["enhancement", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["AB §5 (Core 12, z-loss)", "AB §14 P-Z-LOSS", "code/arch_b/12_attention_stability.py"]
depends_on: []
related_issues: [251, 215]
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-158: `CausalLMTask` has no z-loss, so a language-model run that wants it has to copy the task's objective into its own `Objective` subclass. Add `CausalLMTask(z_loss: float = 0.0)`: when it is above 0, the objective adds a second loss term `z_loss × Σ logsumexp(logits)²` over the valid positions, and training and validation records report the per-token z-loss. At 0 nothing changes: one term, the same records, the same task state.

## Context

**What happens today.** `CausalLMObjective.__call__` returns one term (`src/nnx/lm_tasks.py` L554–L567):

```python
        logits = self.task.logits(model, inputs, targets)
        ce, nll, correct, n = self.task.token_sums(logits, targets, valid)
        term = LossTerm("token_ce", ce, n)
        self.tokens += n
        record = _record(loss=term.value, nll=nll, correct=correct, n=n, with_perplexity=False)
        return ObjectiveResult((term,), record)
```

The roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) wrote that subclass, `CausalLMWithZLoss`, in `code/arch_b/12_attention_stability.py`, repeating `split`/`valid`/`logits`/`token_sums` to add one line:

```python
        z = torch.logsumexp(logits[valid].float(), -1).pow(2).sum()
        return ObjectiveResult([LossTerm("token_ce", ce, n), LossTerm("z_loss", z, n, weight=self.z_weight)])
```

Its parity check against a raw PyTorch loop (CE + z-loss) was `max |loss_nnx - loss_raw| over 36 steps = 5.78e-07` (`12_attention_stability.out`). The copy drops the task's `"lm.causal_task"` component and token count, and its records carry no z-loss.

**Why it matters.** Z-loss keeps the softmax normalizer near 1 and is a standard stability term in large-LM training recipes. Through the task, it is one argument, it is checkpointed with the task, and a resume with another weight is refused.

**History.**
- #251 (FEAT-034) added `CausalLMTask`, its objective (`"token_ce"` term, valid-token denominator) and its eval step (validation `loss` = unsmoothed NLL). This ticket keeps both definitions: the validation `loss` stays the NLL, and z-loss is reported as an extra metric.
- #215 (FEAT-005) added component state. The task's `state()` is checkpointed as `"lm.causal_task"`, and `check_component_state` refuses a resume whose task state differs, naming the changed keys. Adding `z_loss` to `state()` therefore makes a changed z-loss weight a refused resume, with no new code.
- #1160 (for #984, merged after `747ac31`) moved the "float16 and bfloat16 widen to float32" rule into `nnx._dtypes.full_precision`, which `_token_nll` now calls. `z_sum` calls it too instead of repeating the rule.

**Background for the worker.**
- *`LossTerm(name, numerator, denominator, reduction="mean", weight=1.0)`* (`src/nnx/objectives.py` L82–L150): one term of a microbatch's loss. The shared update engine divides the numerator by the window's total denominator, multiplies by `weight`, and sums the terms. `term.value` is this microbatch's own `numerator / denominator` (`None` when the denominator is 0).
- *`ObjectiveResult(terms, record)`* (L178–L198): `loss()` is `Σ weight × value` over the terms with a nonzero weight and samples.
- *`token_sums`* (`src/nnx/lm_tasks.py` L452–L507): returns the CE sum, the NLL sum, the correct count and `n`, the number of valid positions.
- *Valid positions*: target positions not equal to `ignore_id` or `pad_id` and not masked by the batch's loss mask (`task.valid(targets, loss_mask)`).
- *Z-loss*: PaLM (Chowdhery et al., 2022, "PaLM: Scaling Language Modeling with Pathways", arXiv:2204.02311, §5) adds `1e-4 × log²Z` per token, where `Z = Σ_v exp(logit_v)` is the softmax normalizer, "to encourage the softmax normalizer log(Z) to be close to 0", which they found increases training stability. `log Z` is `torch.logsumexp(logits, dim=-1)`.
- *Run-id invariant*: a field at its default is left out of `state()`, so configurations that existed before keep their identity (see the module docstring of `src/nnx/nn/params/nn_transformer_params.py`). At `747ac31` the objective is not part of `NNRun.state()`, so z-loss cannot change a run id yet; omitting `z_loss` at 0 keeps task states, checkpoints and (once FIX-161 records the objective) run ids unchanged.

**Proposal.**

1. `src/nnx/lm_tasks.py`, `CausalLMTask`:
   - Add the field last, after `version: int = TASK_VERSION`: `z_loss: float = 0.0`. Positional construction keeps working.
   - Docstring `Args:` entry after `version`:
     ```
         z_loss: the weight of the z-loss term ``logsumexp(logits) ** 2`` per
             valid position (PaLM, arXiv:2204.02311), finite and ``>= 0``;
             ``0`` (default) adds no term and changes nothing.
     ```
   - In `__post_init__`, directly after the `smoothing` check (after `object.__setattr__(self, "smoothing", float(smoothing))`):
     ```python
             z_loss = self.z_loss
             if (
                 isinstance(z_loss, bool)
                 or not isinstance(z_loss, numbers.Real)
                 or not math.isfinite(z_loss)
                 or z_loss < 0.0
             ):
                 raise LMTaskError(f"z_loss must be a finite number >= 0, got {z_loss!r}")
             object.__setattr__(self, "z_loss", float(z_loss))
     ```
     (`math` and `numbers` are already imported, L48–L49.)
   - `state()`: build the dict into a local `state: dict[str, Any] = {...}` (same nine keys), then
     ```python
             if self.z_loss:  # FEAT-158: omitted at 0.0, so existing task states and checkpoints compare equal
                 state["z_loss"] = self.z_loss
             return state
     ```
   - `from_state()`: add `"z_loss"` to the `known` set. `from_state` already passes every known key that is present.
   - Add after `token_sums`:
     ```python
         def z_sum(self, logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
             """The z-loss sum ``sum_t logsumexp(logits_t) ** 2`` over the valid
             positions (differentiable). Half-precision logits are widened to
             float32 first; float32 and float64 logits are used as they are.
             Cost: one ``(n, V)`` copy of the scored rows."""
             rows = full_precision(logits[valid.to(logits.device)])
             return torch.logsumexp(rows, dim=-1).pow(2).sum()
     ```
     With no valid position, `rows` is `(0, V)` and the sum is a 0 that keeps the graph, like `token_sums`. `full_precision` is the shared widening rule (`nnx._dtypes`, [L11-L14](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_dtypes.py#L11-L14)) that `_token_nll` also uses; `lm_tasks.py` already imports it ([L56](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L56)).

2. `_record` (L516): add a keyword `z_loss: Optional[float] = None` after `with_perplexity`, and before the `return`:
   ```python
       if z_loss is not None:  # FEAT-158: the unweighted per-token z-loss, only when the task sets z_loss
           metrics["z_loss"] = z_loss
   ```

3. `CausalLMObjective.__call__`: replace the last two lines with
   ```python
           if not self.task.z_loss:
               record = _record(loss=term.value, nll=nll, correct=correct, n=n, with_perplexity=False)
               return ObjectiveResult((term,), record)
           z_term = LossTerm("z_loss", self.task.z_sum(logits, valid), n, weight=self.task.z_loss)
           result = ObjectiveResult((term, z_term))
           record = _record(loss=result.loss(), nll=nll, correct=correct, n=n, with_perplexity=False, z_loss=z_term.value)
           return ObjectiveResult((term, z_term), record)
   ```
   The training record's `loss` becomes the weighted total that trains (`token_ce + z_loss × z`), and `metrics["z_loss"]` the unweighted per-token z-loss. Add to the class docstring: "With ``task.z_loss > 0`` a second term ``"z_loss"`` (the :meth:`CausalLMTask.z_sum` over the valid count, weighted by ``z_loss``) is added, the record's ``loss`` is the weighted total and ``metrics["z_loss"]`` the unweighted per-token z-loss."

4. `CausalLMEval.__call__`: next to `total_nll, total_correct, total, batches = 0.0, 0, 0, 0` add `total_z = 0.0`; inside the loop, after the `token_sums(..., with_ce=False)` line:
   ```python
                       if self.task.z_loss:
                           total_z += float(self.task.z_sum(logits, valid))
   ```
   and end with
   ```python
           mean = total_nll / total if total else None
           z_loss = total_z / total if self.task.z_loss and total else None
           return _record(loss=mean, nll=total_nll, correct=total_correct, n=total, with_perplexity=True, z_loss=z_loss)
   ```
   The validation `loss` stays the NLL, so BEST selection and plateau schedulers see the same number as before. The study's P-Z-LOSS item asks for this report.

5. Docs:
   - `docs/lm.md` §6, replace L335 "    - Label **smoothing** for the objective, and its **version**." with "    - Label **smoothing** for the objective, an optional **z-loss** weight (`z_loss`, default 0), and its **version**." and add a bullet after the `task.eval_step()` bullet:
     ```markdown
         - `CausalLMTask(..., z_loss=w)` with `w > 0` adds a second objective term,
           `LossTerm("z_loss", Σ logsumexp(logits)², n, weight=w)` over the same
           valid positions (PaLM's z-loss, arXiv:2204.02311; `1e-4` is the usual
           weight). Training records report the weighted total as `loss`;
           training and validation records add `metrics["z_loss"]`, the
           unweighted per-token value. The validation `loss` stays the NLL. The
           weight is part of the checkpointed task, so a resume with another
           weight is refused. At `0` nothing changes.
     ```
   - `docs/concepts.md` L2382: "- objective-only label smoothing and a version." → "- objective-only label smoothing, an optional z-loss weight, and a version."
   - `docs/quickstart-recipes.md` L795: add `, z_loss=0.0` after `smoothing=0.0` in the signature.
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

6. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **Z-loss for the causal-LM task.** `CausalLMTask(z_loss=1e-4)` adds PaLM's `logsumexp(logits)²` term over the valid tokens, weighted by `z_loss`; training and validation records report the per-token value as `metrics["z_loss"]`. The default `0` changes nothing.``

7. Tests, in `tests/test_causal_lm_task.py`, in a new section `# --- FEAT-158: z-loss ---` placed **before** the `lm_tasks_without_batched_probes` fixture (L926): that fixture reloads `nnx.lm_tasks`, and a test that runs after it in the same process sees a second `CausalLMTask` class.
   - `test_z_loss_is_validated`, parametrized over `-1e-4, math.nan, math.inf, True, "1e-4"`: `CausalLMTask(vocab_size=V, z_loss=bad)` raises `LMTaskError` matching `z_loss must be a finite number >= 0`.
   - `test_z_loss_is_omitted_from_the_task_state_at_zero`: no `"z_loss"` key for the default or `z_loss=0`; with `1e-4` the key is present and `from_state(state())` equals the task.
   - `test_z_loss_adds_a_weighted_term_over_the_valid_positions`: `CausalLMTask(vocab_size=V, alignment="pre_shifted", pad_id=0, z_loss=1e-2)`, `x, y = _ids(2, 5, seed=3), _ids(2, 5, seed=4)`, `y[1, 1] = 0`; call the objective with `ObjectiveContext(model=model, batch=(x, y), epoch_idx=0, batch_idx=0)`. Assert the terms are `("token_ce", "z_loss")` with `weight == 1e-2` and `denominator == n`; the numerator equals `torch.logsumexp(model.net(x)[y != 0].double(), dim=-1).pow(2).sum()` (`rel=1e-5`); `record.metrics["z_loss"] == z / n`; `record.loss == ce_term.value + 1e-2 * z / n` (`rel=1e-6`); `z_term.numerator.backward()` reaches every trainable parameter.
   - `test_eval_step_reports_the_unweighted_z_loss`: the same task and batch through `task.eval_step()(_Ctx(model, [(x, y)]))`; `metrics["z_loss"] == z / n` (`rel=1e-5`) and `record.loss == metrics["nll"]`; a task with `z_loss=0` reports no `"z_loss"` metric.
   - `test_a_zero_z_loss_keeps_one_term_and_no_record_field`: the default task's objective returns only `"token_ce"` and no `"z_loss"` metric.
   - `test_resume_refuses_a_changed_z_loss`: train `_model()` for one epoch (`_params(1)`) with `CausalLMTask(vocab_size=V, pad_id=0, z_loss=1e-3)`; every training record of `NNRun.load(run.id).idps` has `"z_loss"`, and every validation record has `metrics["z_loss"] > 0` and `loss == metrics["nll"]`. Resuming (`_params(1, resume_from_run_id=run.id, overwrite_existing=True)`, `salt="changed"`) with `CausalLMTask(vocab_size=V, pad_id=0)` raises `ComponentRestoreError` matching `causal-LM task changed since the checkpoint \(z_loss\)`.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new tests fail on `develop` before the change. Check: `uv run pytest tests/test_causal_lm_task.py -k z_loss` on `develop` with only the tests added
- [ ] `z_loss` is validated, and omitted from the task state at 0. Check: `uv run pytest tests/test_causal_lm_task.py -k "z_loss_is_validated or omitted_from_the_task_state"`
- [ ] The objective adds the weighted, differentiable term over the valid positions only, and the eval step reports the unweighted per-token value. Check: `uv run pytest tests/test_causal_lm_task.py -k "weighted_term or unweighted_z_loss"`
- [ ] With the default, the objective and records are unchanged. Check: `uv run pytest tests/test_causal_lm_task.py::test_a_zero_z_loss_keeps_one_term_and_no_record_field`
- [ ] A resume with another z-loss weight is refused. Check: `uv run pytest tests/test_causal_lm_task.py::test_resume_refuses_a_changed_z_loss`
- [ ] Every LM-task test passes. Check: `uv run pytest tests/test_causal_lm_task.py tests/test_objective_engine.py`
- [ ] Docs describe `z_loss`; `docs/api.md` is regenerated. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` bullet from step 6 is present. Check: `grep -c "Z-loss for the causal-LM task" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [lm_tasks.py L160-L246](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L160-L246) | `CausalLMTask` fields, validation, `state()`, `from_state()` |
| [lm_tasks.py L452-L507](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L452-L507) | `token_sums` |
| [lm_tasks.py L516-L594](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L516-L594) | `_record`, `CausalLMObjective` and its component checks |
| [lm_tasks.py L597-L632](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L597-L632) | `CausalLMEval` |
| [objectives.py L82-L198](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L82-L198) | `LossTerm`, `ObjectiveResult.loss()` |
| [test_causal_lm_task.py L926-L940](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_causal_lm_task.py#L926-L940) | The reload fixture the new tests must precede |
| [docs/lm.md L328-L366](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L328-L366) | The task's documented settings and records |
| [AB §5 and §14](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | Z-loss through `objective=` today; P-Z-LOSS (S) |
| [12_attention_stability.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.py) | `CausalLMWithZLoss`, the reference implementation |
| [12_attention_stability.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.out) | Parity 5.78e-07 vs a raw loop |
| #251, #215 | The LM task; component state |

## Scope

**In:** the `z_loss` field, `z_sum`, the second objective term, the training and validation `z_loss` metric, docs, tests.

**Out:** the attention-stability flags of the same study section (QK-norm, soft-caps, sinks, value residual: P-TFM-OPTS); z-loss for other tasks; a fused kernel that computes CE and z-loss in one pass.

## Dependencies

**Blocked by:** —
**Blocks:** —
**Related:** #251, #215. FIX-161 (objective in the run id): assumes FIX-161 provides a `spec()` on `CausalLMObjective` built from `task.state()`, so the omit-at-0 rule above also keeps run ids unchanged once it lands.
