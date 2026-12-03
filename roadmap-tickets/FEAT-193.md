---
id: FEAT-193
title: "[FEAT-193] Let objectives declare batch coupling so accumulation is refused uniformly"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-AMP A2", "code/gen_a/08_siglip.out"]
depends_on: []
related_issues: []
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-193: The update engine makes a window of microbatches equal one large batch by adding loss numerators and denominators, which is exact only when the loss is a sum of per-sample terms. A loss that scores each sample against the rest of its microbatch (in-batch negatives, a batch statistic, a minibatch coupling) silently trains on a different gradient under `accumulate_grad_batches > 1`. Today each such objective must hand-write `check_accumulation`. This ticket adds `Objective.batch_coupled` (default `False`); the engine refuses accumulation for a coupled objective with one exact message, before any run is reserved, and `RankingObjective` declares it.

## Context

**What happens today.** The engine's pre-run check (`src/nnx/objectives.py` L269–L284) calls the objective's own hooks and nothing else:

```python
    """The objective's own refusals (``check_run`` and ``check_accumulation``),
    before any run is reserved."""
    check = getattr(objective, "check_run", None)
    if callable(check):
        check(model, optimizers=dict(optimizers), callbacks=list(callbacks or []))
    check_window = getattr(objective, "check_accumulation", None)
    if callable(check_window):
        check_window(accumulate_grad_batches)
```

The only built-in objective that refuses accumulation writes it by hand (`src/nnx/ranking.py` L598–L609):

```python
        if accumulate_grad_batches != 1:
            raise RankingError(
                f"RankingObjective needs accumulate_grad_batches=1, got {accumulate_grad_batches}: pairs are formed "
                "within one microbatch, so a query split across the microbatches of an update window loses its "
                "cross-batch pairs (and, under weighting='query', is counted twice). Set accumulate_grad_batches=1 "
                "and use a larger batch_size instead, so every query's candidates sit in one batch."
            )
```

The imperative paradigm steps (SimCLR, BYOL, ...) refuse accumulation through `_refuse_unsupported_knobs` (`src/nnx/_step_helpers.py` L379–L384), but that is a step-function refusal, not an objective property. NT-Xent has no objective form at `747ac31`, so there is no objective to mark for it.

**Why it matters.** The roadmap study measured the error on SigLIP: one gradient over a batch of 128 pairs against the accumulated gradients of two batches of 64, "relative gradient difference |g_acc - g_full| / |g_full| = 6.279 (0 for per-sample-decomposable losses such as the flow-matching or masked-diffusion terms)" (`08_siglip.out`). Nothing warns: the run trains, on the wrong objective. The objective-library tickets add three coupled objectives (FEAT-189's OT coupling, FEAT-191 SigLIP, FEAT-192 LeJEPA); each would otherwise copy the refusal.

**History.** The `check_accumulation` hook was added in commit `3ed0133d` (review fixes for the paradigm steps) so that `RankingObjective` could refuse a window before any run is reserved. This ticket keeps that hook and that refusal (its message is more specific, and it now runs first). The objective hooks are documented in `docs/concepts.md` §6.5 (L1233–L1241); `check_accumulation` is not mentioned there.

**Background for the worker.**
- *Update window*: with `accumulate_grad_batches=n`, the engine runs `n` microbatches, adds each term's numerator and denominator across them, and steps once (`docs/concepts.md` L1226–L1230: "uneven microbatches give the full-batch update, and unequal target masks combine as `(sum_1 + sum_2) / (count_1 + count_2)`"). That identity holds only when the numerator is a sum over samples.
- *Batch-coupled loss*: one whose per-sample contribution depends on the other samples of the same microbatch. Examples: in-batch negatives (SigLIP, Zhai et al. 2023, arXiv 2303.15343; NT-Xent/SimCLR, Chen et al. 2020, arXiv 2002.05709); a batch statistic (LeJEPA's SIGReg, arXiv 2511.08544); a minibatch optimal-transport coupling (OT-CFM, Tong et al. 2023, arXiv 2302.00482). Exact accumulation for them needs cross-microbatch caching (GradCache, Gao et al. 2021, arXiv 2101.06983), out of scope here.
- *Who calls the check*: `NNModel.train` (`src/nnx/nn/nn_model.py` L5374–L5380) and `Trainer.train` (`src/nnx/trainer/trainer.py` L524–L529) call `_check_objective_run(..., accumulate_grad_batches=...)` before any run is reserved.

**Proposal.**

1. **`src/nnx/objectives.py`, `class Objective` (L202).** Add the class attribute `batch_coupled: bool = False` after `nonfinite: str = "fail"` (L211), and a docstring paragraph. It is a plain `bool`, not `ClassVar[bool]`, so an instance can set it when one of its options couples the batch (FEAT-189 sets it for `coupling="ot"`).
2. **`_check_objective_run` (L269–L284).** Run the window checks first, then the new refusal, then `check_run`. A refused window then never runs `check_run`, which may freeze a teacher or restart a generator. The refusal reads the attribute with `getattr(objective, "batch_coupled", False) is True`, so a plain function can declare it too, and names the objective by `__name__` (functions) or its class name. Exact message, for `accumulate_grad_batches=2`:

   `<Name> is batch-coupled (batch_coupled=True): its loss scores each sample against the other samples in its microbatch, so accumulate_grad_batches=2 would add 2 separate microbatch losses instead of taking one loss over the whole batch. Set accumulate_grad_batches=1 and raise the batch size instead`

   The exact change to `objectives.py`:

```diff
--- a/src/nnx/objectives.py
+++ b/src/nnx/objectives.py
@@ -206,9 +206,19 @@ class Objective:
     for a non-finite loss term or gradient. Any callable
     ``(ObjectiveContext) -> ObjectiveResult`` works as an objective; a plain
     function uses ``"fail"``.
+
+    ``batch_coupled`` (``False`` default) declares that the objective's loss
+    on a microbatch is not a sum of per-sample terms: it scores each sample
+    against the other samples of its microbatch (in-batch negatives, a batch
+    statistic, a minibatch coupling), so splitting a batch into microbatches
+    changes the loss. ``NNModel.train`` and ``Trainer.train`` refuse
+    ``accumulate_grad_batches`` other than 1 for such an objective, before
+    any run is reserved. Set it as a class attribute, or on the instance when
+    one of the objective's options couples the batch.
     """
 
     nonfinite: str = "fail"
+    batch_coupled: bool = False
 
     def __init__(self, *, nonfinite: str = "fail") -> None:
         self.nonfinite = check_nonfinite_policy(nonfinite)
@@ -274,14 +284,25 @@ def _check_objective_run(
     callbacks: Optional[Sequence[Any]],
     accumulate_grad_batches: int = 1,
 ) -> None:
-    """The objective's own refusals (``check_run`` and ``check_accumulation``),
-    before any run is reserved."""
-    check = getattr(objective, "check_run", None)
-    if callable(check):
-        check(model, optimizers=dict(optimizers), callbacks=list(callbacks or []))
+    """The objective's own refusals, before any run is reserved: its update
+    window first (``check_accumulation``, then the engine's refusal of a
+    ``batch_coupled`` objective), so a refused window never runs
+    ``check_run``, which may freeze a teacher or reset a stream; then
+    ``check_run``."""
     check_window = getattr(objective, "check_accumulation", None)
     if callable(check_window):
         check_window(accumulate_grad_batches)
+    if accumulate_grad_batches != 1 and getattr(objective, "batch_coupled", False) is True:
+        name = getattr(objective, "__name__", None) or type(objective).__name__
+        raise ValueError(
+            f"{name} is batch-coupled (batch_coupled=True): its loss scores each sample against the other samples "
+            f"in its microbatch, so accumulate_grad_batches={accumulate_grad_batches} would add "
+            f"{accumulate_grad_batches} separate microbatch losses instead of taking one loss over the whole "
+            "batch. Set accumulate_grad_batches=1 and raise the batch size instead"
+        )
+    check = getattr(objective, "check_run", None)
+    if callable(check):
+        check(model, optimizers=dict(optimizers), callbacks=list(callbacks or []))
 
 
 def _supervised_terms(model: Any, logits: torch.Tensor, target: torch.Tensor, name: str, weight: float) -> LossTerm:
```

3. **`src/nnx/ranking.py`, `RankingObjective` (L583).** Set `batch_coupled = True` and add a docstring sentence. Keep its `check_accumulation`: it runs first, so a ranking run keeps its own, more specific `RankingError`.

```diff
--- a/src/nnx/ranking.py
+++ b/src/nnx/ranking.py
@@ -586,7 +586,10 @@ class RankingObjective(Objective):
     task configuration and the run's training units — pairs
     (``weighting="pair"``) or queries (``"query"``) scored, from 0 for each
     fresh run and restored on resume (a window the engine then skips is
-    still counted)."""
+    still counted). Batch-coupled: pairs are formed within one microbatch,
+    so :meth:`check_accumulation` refuses an update window of several."""
+
+    batch_coupled = True
 
     def __init__(self, task: RankingTask, *, nonfinite: str = "fail") -> None:
         super().__init__(nonfinite=nonfinite)
```

4. **Every other built-in objective stays `False`.** Each is a sum of per-sample (or per-token, per-candidate) terms over its count: `SupervisedObjective`, `KDObjective`, `DiffusionObjective`, `JEPAObjective`, `CausalLMObjective`, `LinkObjective`, `OfflineDistillationObjective`. The test in step 6 pins this list.
5. **Docs: `docs/concepts.md` §6.5.** After the hook list that ends "target advances there, never per microbatch or after a skipped window." (L1241), insert:

   > **Batch-coupled objectives.** The window rule above gives the full-batch update only when the loss is a sum of per-sample terms. A loss that scores each sample against the other samples of its microbatch is not: in-batch negatives (SigLIP), a batch statistic (SIGReg) or a minibatch coupling (OT flow matching) give a different gradient on two half-batches than on the whole batch. Such an objective sets `batch_coupled = True`, as a class attribute or on the instance when one of its options couples the batch, and `NNModel.train` and `Trainer.train` refuse an `accumulate_grad_batches` other than 1 for it, before any run is reserved. Raise the batch size instead. An objective's `check_accumulation(accumulate_grad_batches)` hook runs first and may refuse with its own message, as `RankingObjective`'s does. The supervised, distillation, diffusion, JEPA, causal-LM and link objectives are per-sample.

6. **Tests.** Append to `tests/test_objective_engine.py`, and widen its `from nnx.objectives import ...` line (L48) to the block shown:

```diff
--- a/tests/test_objective_engine.py
+++ b/tests/test_objective_engine.py
@@ -45,7 +45,15 @@ from nnx import (
 from nnx._step_helpers import softened_kl
 from nnx._update_engine import UpdateEngine, _term_scale
 from nnx.nn.nn_model import _objective_microbatch
-from nnx.objectives import LossTerm, ObjectiveResult, kd_objective, supervised_objective
+from nnx.objectives import (
+    KDObjective,
+    LossTerm,
+    Objective,
+    ObjectiveResult,
+    SupervisedObjective,
+    kd_objective,
+    supervised_objective,
+)
 from tests import _task_steps as tasks
 from tests._surgery import SURGERY_FORMS, unrecorded_surgery
 
@@ -2063,3 +2071,81 @@ def test_supervised_objective_with_a_declared_regression_task_trains(tmp_path, m
     monkeypatch.chdir(tmp_path)
     run = _fit(_task_free_mse(TaskSpec.regression(2)), _continuous_batches(), supervised_objective(), optim=_sgd(1))
     assert run.idps[-1].train_edp.kind == "regression"
+
+
+# --- FEAT-193: batch-coupled objectives refuse accumulation ------------------
+
+
+class _InBatchSpread(Objective):
+    """A toy batch-coupled loss: each row's output is scored against its microbatch's mean."""
+
+    batch_coupled = True
+
+    def __init__(self) -> None:
+        super().__init__()
+        self.checked = 0
+
+    def check_run(self, model, *, optimizers, callbacks) -> None:
+        self.checked += 1
+
+    def __call__(self, ctx):
+        x, _ = ctx.batch
+        out = ctx.model.net(x.to(ctx.model.device))
+        centred = out - out.mean(0, keepdim=True)
+        return ObjectiveResult((LossTerm("spread", centred.pow(2).sum(), centred.numel()),))
+
+
+_COUPLED_REFUSAL = (
+    "_InBatchSpread is batch-coupled (batch_coupled=True): its loss scores each sample against the other samples "
+    "in its microbatch, so accumulate_grad_batches=2 would add 2 separate microbatch losses instead of taking one "
+    "loss over the whole batch. Set accumulate_grad_batches=1 and raise the batch size instead"
+)
+
+
+@pytest.mark.parametrize("via", ["model", "trainer"])
+def test_a_batch_coupled_objective_refuses_accumulation_before_any_run(via, tmp_path, monkeypatch):
+    monkeypatch.chdir(tmp_path)
+    objective = _InBatchSpread()
+    halves = [(X[:2], Y[:2]), (X[2:], Y[2:])]
+    with pytest.raises(ValueError) as caught:
+        _train_via(via, _linear(), halves, objective=objective, optim=_sgd(2))
+    assert str(caught.value) == _COUPLED_REFUSAL
+    assert objective.checked == 0  # refused before check_run
+    assert tasks.no_run_left(tmp_path)
+    run = _train_via(via, _linear(), [(X, Y)], objective=objective, optim=_sgd(1))
+    assert objective.checked == 1 and run.idps[-1].update_count == 1
+
+
+def test_batch_coupling_is_declared_by_the_class_or_the_instance(tmp_path, monkeypatch):
+    from nnx.diffusion import DiffusionObjective
+    from nnx.link_tasks import LinkObjective
+    from nnx.lm_tasks import CausalLMObjective
+    from nnx.paradigms import JEPAObjective, OfflineDistillationObjective
+    from nnx.ranking import RankingObjective
+
+    monkeypatch.chdir(tmp_path)
+    per_sample = (
+        Objective,
+        SupervisedObjective,
+        KDObjective,
+        DiffusionObjective,
+        JEPAObjective,
+        CausalLMObjective,
+        LinkObjective,
+        OfflineDistillationObjective,
+    )
+    assert [cls.batch_coupled for cls in per_sample] == [False] * len(per_sample)
+    assert RankingObjective.batch_coupled is True
+    halves = [(X[:2], Y[:2]), (X[2:], Y[2:])]
+    coupled = supervised_objective()
+    coupled.batch_coupled = True  # an instance whose option couples the batch
+    with pytest.raises(ValueError, match=r"^SupervisedObjective is batch-coupled \(batch_coupled=True\)"):
+        _fit(_linear(), halves, coupled, optim=_sgd(2))
+
+    def spread(ctx):
+        return _InBatchSpread()(ctx)
+
+    spread.batch_coupled = True  # a plain function declares it as an attribute
+    with pytest.raises(ValueError, match=r"^spread is batch-coupled"):
+        _fit(_linear(), halves, spread, optim=_sgd(2))
+    assert tasks.no_run_left(tmp_path)
```

7. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **`Objective.batch_coupled`.** An objective whose loss scores each sample against the rest of its microbatch sets `batch_coupled = True`; `NNModel.train` and `Trainer.train` then refuse `accumulate_grad_batches` other than 1 before any run is reserved, instead of silently training on a different gradient. `RankingObjective` declares it.
   ```

   Under `### Changed`:

   ```markdown
   - **An objective's `check_accumulation` now runs before its `check_run`.** A refused update window no longer runs `check_run` (which may freeze a teacher or restart a generator) before the refusal.
   ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] A batch-coupled toy objective with `accumulate_grad_batches=2` is refused with the exact message of step 2, through `NNModel.train` and `Trainer.train`, before `check_run` runs and before any run directory exists; the same objective trains with a window of 1. The tests fail on `develop`. Check: `uv run pytest tests/test_objective_engine.py -k "batch_coupled" -q`
- [ ] `batch_coupled` is `False` on `Objective` and the seven per-sample built-ins, `True` on `RankingObjective`; an instance (`supervised_objective()` with `batch_coupled = True`) and a plain function with the attribute are refused by name. Check: `uv run pytest tests/test_objective_engine.py::test_batch_coupling_is_declared_by_the_class_or_the_instance -q`
- [ ] Every existing objective, ranking and paradigm test passes unchanged, including `test_an_update_window_of_several_microbatches_is_refused_before_any_run` in `tests/test_ranking_task.py`, which asserts the ranking task's own message. Check: `uv run pytest tests/test_objective_engine.py tests/test_ranking_task.py tests/test_jepa_objective.py tests/test_offline_distillation.py tests/test_causal_lm_task.py tests/test_link_tasks.py tests/test_diffusion_objective.py tests/test_objective_resume.py -q`
- [ ] Run ids do not change. Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] The concepts paragraph is present. Check: `grep -c "Batch-coupled objectives" docs/concepts.md` prints `1`
- [ ] `docs/api.md` is regenerated (`Objective` documents `batch_coupled`) and the docs build is current. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The two CHANGELOG entries of step 7 are present. Check: `grep -c "Objective.batch_coupled\|now runs before its" CHANGELOG.md` prints `2`

## Evidence

| Location | What it shows |
|---|---|
| [objectives.py L202-L232](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L202-L232) | `Objective`, its `nonfinite` attribute and the `check_accumulation` hook. |
| [objectives.py L269-L284](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L269-L284) | `_check_objective_run`: `check_run`, then `check_accumulation`; no engine refusal. |
| [ranking.py L583-L609](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/ranking.py#L583-L609) | `RankingObjective`'s hand-written refusal, the only built-in one. |
| [_step_helpers.py L370-L384](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L370-L384) | The imperative paradigm steps' accumulation refusal (not an objective). |
| [nn_model.py L5374-L5380](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5374-L5380) | `NNModel.train` calls the check with the run's window. |
| [trainer.py L524-L529](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L524-L529) | `Trainer.train` calls it too. |
| [concepts.md L1226-L1241](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1226-L1241) | The window rule and the documented hooks. |
| [08_siglip.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/08_siglip.out) | The 6.279 relative gradient difference between one 128-pair batch and two accumulated 64-pair halves. |
| [Generative A Q5, P-AMP A2](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L720) | The proposal: one flag, one engine refusal, a coupled toy objective refused under accumulate 2. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L454) | Batch-coupled losses "cannot accumulate faithfully" in the roadmap's gap table. |

## Scope

**In:** `Objective.batch_coupled`, the engine refusal and its message, the new check order, `RankingObjective.batch_coupled = True`, the tests, the concepts paragraph, the regenerated `docs/api.md` and the CHANGELOG entries.

**Out:**
- Exact accumulation for coupled losses (GradCache, research A3): a later ticket.
- An objective form of the imperative contrastive steps (`simclr_objective`, research A1): no ticket in this roadmap; the steps keep their own refusal.
- Marking the new coupled objectives: FEAT-189 (OT coupling), FEAT-191 (SigLIP) and FEAT-192 (LeJEPA) set the flag themselves.
- Coupling across devices under DDP: the flag only covers microbatches of one process.

## Dependencies

**Blocked by:** none.

**Blocks:** FEAT-189 (its OT coupling sets the flag), FEAT-191, FEAT-192.

**Related:** none on the board.
