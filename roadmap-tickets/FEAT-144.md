---
id: FEAT-144
title: "[FEAT-144] Record the default classification step from bounded confusion counts instead of per-batch scikit-learn metrics"
labels: ["enhancement", "area: training", "area: evaluation", "priority: P1", "roadmap: 2026-12-03"]
sources: ["PERF §2(a-c) and §3 rank 1", "INV (profile)", "GB §1 (P-FAST-RECORD)", "ML Q1"]
depends_on: []
related_issues: [242, 1144]
status: READY
---

**Category:** Training · **Priority:** P1 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-144: Every training batch of a classifier builds its record through `NNEvaluationDataPoint.of`, which calls scikit-learn's `accuracy_score`, `f1_score`, `recall_score` and `precision_score`. Their input checks dominate the step: on a tiny MLP the record costs 5.5 ms of a 5.9 ms step, and NNx trains about 8.4× slower than a plain PyTorch loop. Score integer class labels and 0/1 indicator rows from NNx's own confusion counts (`nnx._confusion`) inside `of()`, which gives scikit-learn's values bit for bit. Every recorded value and every run id stays the same; the step drops to about 2× the plain loop.

## Context

**What happens today.** `NNEvaluationDataPoint.of` (`src/nnx/nn/params/nn_evaluation_data_point.py` L163-L176):

```python
        extra: dict[str, float] = {}
        if extra_metrics:
            for name, fn in extra_metrics.items():
                extra[name] = float(fn(Y, Y_hat))

        return NNEvaluationDataPoint(
            accuracy=float(metrics.accuracy_score(y_true=Y, y_pred=Y_hat)),
            f1=float(metrics.f1_score(y_true=Y, y_pred=Y_hat, average=average, zero_division=cast(Any, 0))),
            recall=float(metrics.recall_score(y_true=Y, y_pred=Y_hat, average=average, zero_division=cast(Any, 0))),
            precision=float(
                metrics.precision_score(y_true=Y, y_pred=Y_hat, average=average, zero_division=cast(Any, 0))
            ),
            extra=extra,
        )
```

Every per-batch classification record reaches this function:

- the default step without a task: `default_train_step` → `_classification_edp_for_loss` → `classification_edp` → `of()` (`nn_model.py` L3372, L1873; `_metrics.py` L167);
- the default step with a `TaskSpec.categorical` task: `adapter.accumulator(keep_arrays=...)` returns `_CategoricalAccumulator`, whose `result` calls `of()` (`nn_model.py` L3365, `tasks.py` L625-L629 and L645);
- `supervised_objective()` and `kd_objective()` (`objectives.py` L323/L331 and L445/L457), the KD, feature-KD and MoE paradigm steps (`_classification_edp_for_loss`), `TaskAdapter.record`, and `_step_helpers.py` L244;
- `NNModel.evaluate()` and the per-epoch validation record without `bounded=True` (`nn_model.py` L3481), once per epoch on the concatenated arrays.

**Why it matters.**
- The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Measured hot spots"; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2(a-c), §3 rank 1) profiled the task path: of `default_train_step`'s 13.69 s, `of()` and scikit-learn took 11.97 s (87%), mostly in `precision_recall_fscore_support`, `_check_targets`, `check_array` and `type_of_target`. [nnx_inventory.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_inventory.md) measured 89% on the task-free path; [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) §1 (P-FAST-RECORD) and [multi_language_feasibility.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/multi_language_feasibility.md) Q1 reached the same finding.
- Measured for this ticket at `747ac31` with the patched `of()` (CPU, torch 2.15, scikit-learn 1.9.1, 1 thread, process CPU time, tiny MLP 8 → 32 → 16 → 3, batch 32, Adam; the FEAT-149 benchmark, lowest of 3 to 7 interleaved runs, several runs):

  | Path | Today | With this ticket |
  |---|---|---|
  | plain PyTorch loop | 666-711 µs | 628-690 µs |
  | `NNModel.train`, no task | 5,589-5,933 µs (8.35-8.39×) | 1,292-1,316 µs (1.90-2.07×) |
  | `TaskSpec.categorical(3)` | 5,925-6,236 µs (8.78-8.90×) | 1,333-1,388 µs (1.96-2.21×) |
  | that task through `supervised_objective()` | 5,983 µs (8.42×) | 1,551 µs (2.28×) |
  | one `classification_edp` call, 32 rows, 3 classes | 5,508 µs | 99 µs |

**Where this differs from the study's proposal.** The study and the plan proposed passing `bounded=True` to the task adapter (`_CategoricalCounts`) when no `extra_metrics` are set. That covers only the categorical-task path, not the task-free default step (the most common one), the objectives or the paradigm steps; it changes five call sites; and a user `TaskAdapter` whose `accumulator()` takes no `bounded` keyword (`tests/test_pass2_n_series.py` L1154 defines one) would raise `TypeError`. Counting inside `of()` covers every caller with one change, and with `extra_metrics` too: the extras still receive the arrays, while the four fields come from counts with the same values. `_CategoricalCounts` and `bounded=` stay as they are.

**History.**
- #242 (FEAT-020) added `nnx._confusion` and the bounded accumulators for streaming evaluation (`_evaluate(bounded=True)`, `_CategoricalCounts`); its module docstring already states that the counts "reproduce scikit-learn's `accuracy_score` and `precision_score` / `recall_score` / `f1_score` with `zero_division=0`".
- #1144 (FEAT-142, open) makes an all-masked microbatch's four fields `None` instead of `0.0`. It had not landed at `747ac31` or at `a237f15` (`nn_model.py` L1864-L1872 still writes `f1=0.0`). That branch returns before `of()` is called, so this ticket keeps today's semantics there and does not conflict with #1144 in either merge order.

**Background for the worker.**
- *Confusion counts.* For class labels, accuracy and the macro averages need only, per class, the true-positive count, the number of targets and the number of predictions of that class: precision = tp / predicted, recall = tp / true, F1 = 2·tp / (true + predicted), each 0 when its denominator is 0 (scikit-learn's `zero_division=0`), then the unweighted mean over the classes seen in targets or predictions ("macro"). `nnx._confusion.ConfusionCounts` keeps these counts (`np.bincount` below 2¹⁸, sorted sparse arrays for other labels); `MultilabelCounts` does the same per column for `(N, K)` 0/1 indicator rows, with exact-row (subset) accuracy. `label_counts(Y)` picks the right one from the shape; `record_scores(counts)` returns `(accuracy, precision, recall, f1)` with macro averaging.
- *Why the values are identical.* scikit-learn 1.4 and later compute F1 from the counts with the same formula (`(1 + β²)·tp / (β²·true + predicted)`), divide per class and take `np.mean` / `np.nanmean`, so both sides perform the same float64 operations in the same order. Accuracy is `correct / count` on both sides. A check of 20,000 random label arrays (class labels up to 300 classes, `(N, 1)` columns, `(N, K)` indicators, sparse ids up to 50,000) found 0 mismatches with `==`.
- *scikit-learn 1.3.* NNx allows `scikit-learn>=1.3`. Version 1.3 computed F1 as `2·p·r / (p + r)` from the rounded precision and recall (`sklearn/metrics/_classification.py`, 1.3.0). Against that formula, 918 of 5,000 random cases differ, by at most 4.4e-16 relative (one or two units in the last place). CI installs 1.9.1 (`uv.lock`) and the floor lane installs the newest release, so every CI lane sees identical values; the bit-identity tests skip on scikit-learn < 1.4.
- *What stays on scikit-learn.* Labels the counts do not cover keep today's path, so scikit-learn still validates them and raises its own errors: float labels (scikit-learn refuses "continuous" targets), bool or string labels, unequal shapes, 3-D arrays, empty arrays, `(N, K)` rows holding anything but 0 and 1, and any `average` other than `"macro"`.

**Proposal.**

1. `src/nnx/nn/params/nn_evaluation_data_point.py`: add the import after `from sklearn import metrics` (L10), before `from ._pickling import ...`:

   ```python
   from ..._confusion import label_counts, record_scores
   ```

2. Same file, directly below `_is_count = _csv_count  # the old name, kept importable` (L64), add:

   ```python
   def _counted_scores(Y: Any, Y_hat: Any) -> Optional[tuple[float, float, float, float]]:
       """``(accuracy, precision, recall, f1)`` from confusion counts, or
       ``None`` when these labels go to scikit-learn instead (FEAT-144).

       The counts give scikit-learn's ``accuracy_score`` and macro
       ``precision_score`` / ``recall_score`` / ``f1_score`` with
       ``zero_division=0`` bit for bit on signed-integer labels of one shape:
       ``(N,)`` class labels, ``(N, 1)`` column vectors and ``(N, K)`` 0/1
       indicator rows. Every other input (float, bool or string labels,
       unequal shapes, other indicator values, no rows) returns ``None``, so
       scikit-learn checks it and raises its own errors, as before."""
       Y, Y_hat = np.asarray(Y), np.asarray(Y_hat)
       if Y.shape != Y_hat.shape or Y.size == 0 or Y.dtype.kind != "i" or Y_hat.dtype.kind != "i":
           return None
       if Y.ndim not in (1, 2):
           return None
       if Y.ndim == 2 and Y.shape[1] > 1 and not (np.isin(Y, (0, 1)).all() and np.isin(Y_hat, (0, 1)).all()):
           return None
       counts = label_counts(Y)
       counts.update(Y, Y_hat)
       return record_scores(counts)
   ```

   `Any`, `Optional` and `np` are already imported in this module. `_counted_scores` is private: no export, no `__all__` change.

3. Same file, class docstring (L71-L73): replace "The four classification fields (f1, recall, accuracy, precision) are computed by `of()` via sklearn. `loss` and `error` are typically" with:

   ```
       The four classification fields (f1, recall, accuracy, precision) are
       computed by `of()`: from confusion counts for integer class labels and
       0/1 indicator rows, through scikit-learn for any other labels, with
       the same values either way. `loss` and `error` are typically
   ```

4. Same file, `of()`: append this paragraph to the docstring, after the `extra_metrics` paragraph (before the closing `"""` at L162):

   ```
           With ``average="macro"``, integer class labels and 0/1 indicator
           rows are scored from confusion counts, which give scikit-learn's
           values bit for bit without its per-call input checks (FEAT-144);
           any other labels or average go through scikit-learn.
   ```

   and insert between the `extra_metrics` loop and the existing `return NNEvaluationDataPoint(` (L167-L168):

   ```python
           counted = _counted_scores(Y, Y_hat) if average == "macro" else None
           if counted is not None:
               accuracy, precision, recall, f1 = counted
               return NNEvaluationDataPoint(accuracy=accuracy, f1=f1, recall=recall, precision=precision, extra=extra)
   ```

   The scikit-learn `return` below it stays unchanged. Extras still run first, on the arrays, exactly as before.

5. No other source file changes: `_metrics.py`, `nn_model.py`, `tasks.py`, `objectives.py`, `_step_helpers.py` and the paradigm steps all reach the new code through `of()`. `_classification_edp_for_loss`'s all-masked branch (L1864-L1872) stays as it is (see #1144 under History).

6. Regenerate the API reference, because the class and `of()` docstrings changed: `uv run python -m scripts.docs.build_api_reference` (it rewrites `docs/api.md` around L12085 and L12151; commit the result).

7. `CHANGELOG.md`, under `## [Unreleased]` → `### Changed` (L9), add as the last bullet of that list:

   ```markdown
   - **Classification records are scored from confusion counts.** `NNEvaluationDataPoint.of` computes `accuracy`, `f1`, `recall` and `precision` for integer class labels and 0/1 indicator rows from confusion counts instead of calling scikit-learn, so the default step's per-batch records, objectives' records and `evaluate()` no longer pay scikit-learn's input checks: a tiny MLP's CPU training step drops from about 8.4× to about 2× a plain PyTorch loop. The values are scikit-learn's bit for bit (with scikit-learn 1.3, `f1` can differ in the last bit). Run ids are unchanged; other labels still go through scikit-learn.
   ```

8. Tests: append to `tests/test_metrics.py` (it imports only `SimpleNamespace`, `pytest` and `_resolve_metric` at the top; the tests below import what they need inside):

   ```python
   # --- FEAT-144: classification records from confusion counts ------------------------------------------


   def _f1_from_counts() -> bool:
       """scikit-learn 1.4 and later compute F1 from the counts, as ``nnx._confusion``
       does; 1.3 computed it from the rounded precision and recall."""
       import sklearn

       return tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 4)


   needs_f1_from_counts = pytest.mark.skipif(not _f1_from_counts(), reason="scikit-learn < 1.4 rounds F1 differently")


   def _scikit_learn_scores(Y, Y_hat):
       """``(accuracy, precision, recall, f1)`` as NNEvaluationDataPoint.of computed them before FEAT-144."""
       from sklearn import metrics

       return (
           float(metrics.accuracy_score(y_true=Y, y_pred=Y_hat)),
           float(metrics.precision_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
           float(metrics.recall_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
           float(metrics.f1_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
       )


   @needs_f1_from_counts
   @pytest.mark.parametrize("labels", ["classes", "column", "indicators", "sparse-ids"])
   def test_counted_scores_equal_scikit_learn_bit_for_bit(labels):
       """FEAT-144: confusion counts reproduce scikit-learn's accuracy and macro
       precision / recall / f1 exactly (``==``, not approx) on the label
       arrays the training steps and evaluate() pass to ``of()``."""
       import numpy as np

       from nnx.nn.params.nn_evaluation_data_point import _counted_scores

       rng = np.random.default_rng(144)
       for _ in range(100):
           rows = int(rng.integers(1, 200))
           if labels == "classes":
               classes = int(rng.integers(1, 40))
               Y = rng.integers(0, classes, rows)
               Y_hat = np.where(rng.random(rows) < rng.random(), Y, rng.integers(0, classes, rows))
           elif labels == "column":
               Y, Y_hat = rng.integers(0, 2, (rows, 1)), rng.integers(0, 2, (rows, 1))
           elif labels == "indicators":
               Y = rng.integers(0, 2, (rows, int(rng.integers(2, 8))))
               Y_hat = np.where(rng.random(Y.shape) < 0.7, Y, 1 - Y)
           else:
               Y = rng.integers(0, 300_000, rows)  # above the dense-count limit (2**18)
               Y_hat = np.where(rng.random(rows) < 0.5, Y, rng.integers(0, 300_000, rows))
           assert _counted_scores(Y, Y_hat) == _scikit_learn_scores(Y, Y_hat)


   def test_labels_counts_do_not_cover_still_go_through_scikit_learn():
       """FEAT-144: float, bool, unequal-shape, non-0/1 indicator, 3-D and empty
       labels are not counted, so scikit-learn checks them and raises its own
       errors, as before."""
       import numpy as np

       from nnx import NNEvaluationDataPoint
       from nnx.nn.params.nn_evaluation_data_point import _counted_scores

       uncovered = [
           (np.array([0.0, 1.0]), np.array([0, 1])),
           (np.array([True, False]), np.array([True, True])),
           (np.array([[0], [1]]), np.array([0, 1])),
           (np.array([[0, 2], [1, 0]]), np.array([[0, 2], [1, 0]])),
           (np.zeros((2, 2, 2), dtype=np.int64), np.zeros((2, 2, 2), dtype=np.int64)),
           (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)),
       ]
       for Y, Y_hat in uncovered:
           assert _counted_scores(Y, Y_hat) is None
       with pytest.raises(ValueError, match="continuous"):
           NNEvaluationDataPoint.of(Y=np.array([0, 1]), Y_hat=np.array([0.5, 1.0]))
       micro = NNEvaluationDataPoint.of(Y=np.array([0, 1, 1]), Y_hat=np.array([0, 1, 0]), average="micro")
       assert micro.f1 == micro.accuracy == pytest.approx(2 / 3)  # other averages: scikit-learn, unchanged


   def _feat144_run(tmp_path, monkeypatch, case):
       """A seeded 4-epoch fit with validation and uneven batches ([16, 16, 16, 16, 6])."""
       import torch
       from torch.utils.data import DataLoader, TensorDataset

       from nnx import (
           Activations,
           Devices,
           Losses,
           Nets,
           NNModel,
           NNModelParams,
           NNOptimParams,
           NNParams,
           NNTrainParams,
           TaskSpec,
           set_seed,
       )

       tmp_path.mkdir(parents=True, exist_ok=True)
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       generator = torch.Generator().manual_seed(144)
       X = torch.randn(70, 6, generator=generator)
       task = None
       if case == "bce-indicators":  # (N, 3) 0/1 indicator rows, no task
           Y = (torch.rand(70, 3, generator=generator) > 0.5).float()
           loss, output_dim = Losses.BINARY_CROSS_ENTROPY, 3
       else:  # 4 classes, every 7th target ignored
           Y = torch.randint(0, 4, (70,), generator=generator)
           Y[::7] = -100
           loss, output_dim = Losses.CROSS_ENTROPY, 4
           if case == "categorical-task":
               task = TaskSpec.categorical(4, ignore_index=-100)
       set_seed(0)  # the same initial weights in every call
       net_params = NNParams(
           input_dim=6, output_dim=output_dim, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
       )
       model = NNModel(
           net_params=net_params,
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=loss, task=task),
       )
       loader = DataLoader(TensorDataset(X, Y), batch_size=16)
       optim = NNOptimParams.builder().adam(max_lr=1e-2).build()
       return model.train(params=NNTrainParams(n_epochs=4, seed=0, train_loader=loader, val_loader=loader, optim=optim))


   @needs_f1_from_counts
   @pytest.mark.parametrize("case", ["default", "categorical-task", "bce-indicators"])
   def test_recorded_values_are_bit_identical_to_scikit_learn_records(tmp_path, monkeypatch, case):
       """FEAT-144: a fit whose records come from confusion counts writes exactly
       the records (every field, ``==``) and the run id of the same fit scored
       by scikit-learn."""
       import nnx.nn.params.nn_evaluation_data_point as edp_module

       counted = _feat144_run(tmp_path / "counts", monkeypatch, case)
       monkeypatch.setattr(edp_module, "_counted_scores", lambda Y, Y_hat: None)  # every record through scikit-learn
       scored = _feat144_run(tmp_path / "sklearn", monkeypatch, case)
       assert counted.id == scored.id
       assert len(counted.idps) == len(scored.idps) == 20
       for mine, theirs in zip(counted.idps, scored.idps, strict=True):
           assert mine.train_edp.state() == theirs.train_edp.state()
           assert (mine.val_edp is None) == (theirs.val_edp is None)
           if mine.val_edp is not None:
               assert mine.val_edp.state() == theirs.val_edp.state()
       assert counted.idps[0].train_edp.accuracy is not None


   @pytest.mark.parametrize("case", ["default", "categorical-task", "bce-indicators"])
   def test_training_and_validation_records_never_call_scikit_learn(tmp_path, monkeypatch, case):
       """FEAT-144: the per-batch training records and the validation records of
       integer labels are built without scikit-learn (it took 87-89% of a small
       model's step)."""
       import nnx.nn.params.nn_evaluation_data_point as edp_module

       class _NoScikitLearn:
           def __getattr__(self, name):
               raise AssertionError(f"sklearn.metrics.{name} was called")

       monkeypatch.setattr(edp_module, "metrics", _NoScikitLearn())
       run = _feat144_run(tmp_path, monkeypatch, case)
       assert all(idp.train_edp.accuracy is not None for idp in run.idps)
   ```

   The "bce-indicators" case covers the `(N, 3)` indicator rows the BCE path produces (`_classification_metric_tensors` casts the targets with `(target >= 0.5).long()`); the other two cases include ignored targets and a short last batch.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `_counted_scores` returns scikit-learn's `(accuracy, precision, recall, f1)` exactly (`==`) on 400 random class-label, column, indicator and sparse-id arrays. Check: `uv run pytest tests/test_metrics.py -q -k counted_scores_equal`
- [ ] Float, bool, unequal-shape, non-0/1 indicator, 3-D and empty labels return `None` and still reach scikit-learn (a float `Y_hat` raises scikit-learn's "continuous" `ValueError`; `average="micro"` is unchanged). Check: `uv run pytest tests/test_metrics.py -q -k still_go_through`
- [ ] A seeded 4-epoch fit with validation writes the same run id and the same `train_edp.state()` and `val_edp.state()` for all 20 records as the same fit scored by scikit-learn, for the task-free CE path with ignored targets, the categorical task and the task-free BCE indicator path. Check: `uv run pytest tests/test_metrics.py -q -k bit_identical`
- [ ] Those three fits never touch `sklearn.metrics`. Check: `uv run pytest tests/test_metrics.py -q -k never_call_scikit_learn`
- [ ] Written first: on `develop` with only the tests added, the new tests fail (`_counted_scores` does not exist; the no-scikit-learn fits raise `AssertionError`). Check: `uv run pytest tests/test_metrics.py -q -k "counted_scores or still_go_through or bit_identical or never_call"` on that base
- [ ] The modules whose records go through `of()` pass unchanged. Check: `uv run pytest tests/test_task_adapters.py tests/test_pass2_n_series.py tests/test_objective_engine.py tests/test_train_integration.py tests/test_paradigms_distillation.py tests/test_paradigms_moe.py tests/test_paradigms_feature_kd.py tests/test_metric_accumulators.py tests/test_confusion_matrix.py tests/test_task_evaluation_serialization.py tests/test_resume_parity.py tests/test_trainer.py -q`
- [ ] The run id of a default configuration is unchanged. Check: `uv run pytest tests/test_optimizer_factories.py -q -k builtin_run_ids_are_unchanged`
- [ ] `docs/api.md` is regenerated and matches the docstrings. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md`
- [ ] The CHANGELOG bullet from Proposal step 7 is under `## [Unreleased]` → `### Changed`. Check: `grep -n "Classification records are scored from confusion counts" CHANGELOG.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [nn_evaluation_data_point.py L141-L176](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_evaluation_data_point.py#L141-L176) | `of()`: four scikit-learn calls per record |
| [nn_evaluation_data_point.py L67-L78](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_evaluation_data_point.py#L67-L78) | The class docstring ("computed by `of()` via sklearn") |
| [_metrics.py L151-L169](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_metrics.py#L151-L169) | `classification_edp` calls `of()` on `.cpu().numpy()` copies |
| [nn_model.py L1763-L1777](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1763-L1777) | `_classification_metric_tensors`: long BCE targets, ignored CE/NLL targets removed |
| [nn_model.py L1851-L1879](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1851-L1879) | `_classification_edp_for_loss`, with the all-masked branch #1144 changes |
| [nn_model.py L3363-L3378](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3363-L3378) | `default_train_step`'s record: task accumulator or `_classification_edp_for_loss`, every batch |
| [nn_model.py L3447-L3483](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3447-L3483) | `_evaluate`: bounded counts already, `of()` otherwise |
| [tasks.py L625-L680](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L625-L680) | `_CategoricalAdapter.accumulator`, `_CategoricalAccumulator` (calls `of()`), `_CategoricalCounts` |
| [objectives.py L318-L336](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L318-L336) | `SupervisedObjective` records through the same two paths |
| [_confusion.py L1-L15](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_confusion.py#L1-L15) | The counts reproduce scikit-learn with `zero_division=0` |
| [_confusion.py L210-L265](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_confusion.py#L210-L265) | `label_kind`, `label_counts`, `record_scores`, `average_scores` |
| [test_pass2_n_series.py L1150-L1160](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_pass2_n_series.py#L1150-L1160) | A legacy adapter whose `accumulator()` has no `bounded` keyword |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §2(a-c): 87% of the task step in scikit-learn; §3 rank 1 |
| [nnx_inventory.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_inventory.md) | cProfile of the default step: about 89% in `of()` |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | §1 P-FAST-RECORD: the same finding on a second model |

## Scope

**In:** `_counted_scores` and its use in `NNEvaluationDataPoint.of` for `average="macro"`; the docstrings, `docs/api.md`, the CHANGELOG bullet; the five tests.

**Out:** the all-masked microbatch record (#1144); the host copies before the record (`.cpu().numpy()`, the argmax) and the other per-step host reads (the study's "sync-free step"); recording metrics only every k steps; `_CategoricalCounts` and `bounded=`; gathering counts instead of outputs under DDP (FEAT-206); the overhead benchmark and its CI gate (FEAT-149).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-149 (its CI gate fails at today's 8.4×), FEAT-206 (merges these counts across ranks).
**Related:** #242 (FEAT-020), #1144 (FEAT-142).
