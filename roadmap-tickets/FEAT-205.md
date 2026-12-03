---
id: FEAT-205
title: "[FEAT-205] Add a pinball loss and quantile predictions"
labels: ["enhancement", "area: training", "area: evaluation", "priority: P3", "roadmap: 2026-12-03"]
sources: ["GB §4 P-QUANTILE", "code/gen_b/12_quantile_forecaster.py", "tasks.py L87-L248"]
depends_on: []
related_issues: [212]
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-205: NNx cannot train or serve a quantile regressor without a custom objective and evaluation step. `Losses` has no pinball loss, `TaskSpec.regression` requires targets shaped like the output, and `predict()` takes an argmax over the quantile axis. Add a `"quantile"` task kind (`TaskSpec.quantile(levels)`), `Losses.PINBALL` with `nnx.losses.pinball_loss`, quantile records (`pinball`, `wql`, `coverage`, `crossing_rate`, `mae_median`), and `NNModel.predict_quantiles()` returning a `QuantilePrediction`. Existing tasks, run ids and saved specs are unchanged.

## Context

**What happens today.** `Losses` has four members and no arguments (`src/nnx/nn/enum/losses.py` L8-L29):

```python
class Losses(Enum):
    CROSS_ENTROPY = "cross_entropy"
    MEAN_SQUARED_ERROR = "mean_squared_error"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"
    NEGATIVE_LOG_LIKELIHOOD = "negative_log_likelihood"
```

There are three task kinds (`src/nnx/tasks.py` L87):

```python
TASK_KINDS = ("categorical", "multilabel", "regression")
```

A regression task needs targets shaped like the output, so `(N, Q, H)` quantile predictions against `(N, H)` targets cannot be declared. Without a task, `predict()` decodes by argmax over axis 1 (`src/nnx/nn/nn_model.py` L6229-L6242), so a quantile head's `classes` is the index of the largest quantile.

**Why it matters.** The roadmap study trained a patch + instance-norm quantile forecaster ([`12_quantile_forecaster.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/12_quantile_forecaster.py)) through `objective=` and `eval_step_fn=`. Its results matched the raw loop exactly: test WQL 0.0313, [q10, q90] coverage 0.766, median MAE 0.256 ([`12_quantile_forecaster.out`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/12_quantile_forecaster.out)). It needed both custom hooks, and `predict()` returned `logits` of shape `(3, 3, 16)` with `classes` of shape `(3, 16)`: an argmax over the quantile axis. A plain quantile regressor, such as a conformalized quantile regression head, should need no custom code: `TaskSpec.quantile((0.05, 0.95))` with `Losses.PINBALL` through the default step.

**History.**
- #212 (FEAT-002, closed) added the categorical, multilabel and regression adapters and put "language-model, ranking, graph-link and structured-prediction adapters" out of scope. Quantile tasks were not discussed. This ticket adds a fourth adapter on the same `TaskAdapter` contract; the three existing adapters are untouched.
- No open issue touches `tasks.py`, `nnx/nn/enum/losses.py` or §6.3 of `docs/concepts.md`.

**Background for the worker.**
- **Pinball (quantile) loss** (Koenker & Bassett, "Regression Quantiles", Econometrica 46(1), 1978). For a level `tau` in (0, 1), a prediction `q` and a target `y`, with `u = y - q`, the loss is `rho_tau(u) = max(tau * u, (tau - 1) * u)`. Its expected value over `y` is minimized by the `tau`-quantile of `y`'s distribution, so a network trained on it predicts that quantile. This ticket uses `2 * rho_tau(u)`, the convention of the study and of Chronos, so the loss at the single level 0.5 is the absolute error. For `Q` levels, a target cell's loss is the sum over the levels, and the batch loss is the mean over the valid (non-NaN) target cells.
- **Weighted quantile loss (WQL)** (as used to evaluate Chronos: Ansari et al., "Chronos: Learning the Language of Time Series", 2024, arXiv 2403.07815). `WQL = sum over cells and levels of 2 * rho_tau(u) / (Q * sum over cells of |y|)`. The study computes it in `wql_cov` (L92-L95) as the per-level ratio averaged over levels, which is the same number. It is scale-free, so it compares series of different magnitudes; it is undefined when every target is 0, and the record then omits it.
- **Coverage.** The share of targets inside `[q_low, q_high]`, the predictions at the lowest and highest declared levels. For levels 0.1 and 0.9 a calibrated model covers about 80%. The study measured 0.766.
- **Quantile crossing.** Independently trained quantile outputs can decrease from one level to the next, which no distribution allows (Chernozhukov, Fernández-Val & Galichon, "Quantile and Probability Curves Without Crossing", Econometrica 78(3), 2010). `crossing_rate` is the share of target cells whose predictions are not non-decreasing across the levels. This ticket reports it and does not fix it (sorting or monotone heads are out of scope).
- **The levels live on the task.** `NNModel` builds `self.loss_fn = self.params.loss().to(self.device)` (`nn_model.py` L4080), and `ExperimentPlan` calls `self.model.loss()` (`plans.py` L591, L965). `tests/test_losses.py::test_all_enum_variants_have_a_factory_branch` (L37-L43) calls every member with no arguments and expects an `nn.Module`. So `Losses.PINBALL()` returns a `PinballLoss()` without levels; the quantile adapter scores the loss with the task's levels, and the unbound module refuses to score on its own. (The roadmap note proposed a `TypeError` from `Losses.PINBALL()`; that would break all three call sites.)
- **Adapter contract** (`TaskAdapter`, `tasks.py` L391-L547): `check_model` (the `_enum_losses` rule, L405-L427), `check_loss_fn`, `prepare(output, target) -> (output, target, valid)`, `loss_terms(...) -> (display loss, additive numerator, weight)` (L442-L472, which also fixes the all-masked convention), `decode`, `decode_array`, `accumulator`, `prediction`. Records are `NNEvaluationDataPoint`s with `kind`, `count`, `status` and `metrics`.
- **Paradigm steps.** `_StepTasks` (`tasks.py` L266-L283) lists `("categorical", "multilabel")` by default, so KD, feature-KD, MoE, Mixup, CutMix and `kd_objective` refuse a quantile task exactly as they refuse a regression task, with no code change (checked: `mixup_train_step_factory trains categorical and multilabel tasks only, but this model declares a quantile task (TaskSpec.quantile): …`).
- **`predict()` keeps its type.** It returns `PredictResult(logits, classes)` (`nn_model.py` L1520-L1530), a `NamedTuple` of two arrays that callers unpack. It cannot return a `QuantilePrediction`, so quantile results come from a new `predict_quantiles(X)`, and `predict().classes` holds the quantile values (as for regression) instead of an argmax.

**Proposal.**

1. New `src/nnx/losses.py`:

   ```python
   """Loss functions that need settings the ``Losses`` enum cannot carry.

   :func:`pinball_loss` is the quantile (pinball) loss of a ``(N, Q, *rest)``
   output against ``(N, *rest)`` targets, where axis 1 holds the predictions
   at ``Q`` quantile levels. :class:`PinballLoss` is its module form, which
   ``Losses.PINBALL`` builds; a ``TaskSpec.quantile(...)`` task supplies the
   levels.
   """

   from __future__ import annotations

   from collections.abc import Sequence
   from typing import Optional

   import torch

   __all__ = ["PinballLoss", "pinball_loss"]


   def _pinball_terms(output: torch.Tensor, target: torch.Tensor, quantiles: Sequence[float]) -> torch.Tensor:
       """``(N, *rest)``: for each target cell, the sum over levels of
       ``2 * max(tau * (y - q), (tau - 1) * (y - q))``."""
       shape = (1, len(quantiles)) + (1,) * (output.ndim - 2)
       levels = torch.tensor(tuple(quantiles), dtype=output.dtype, device=output.device).reshape(shape)
       diff = target.unsqueeze(1) - output
       return (2.0 * torch.maximum(levels * diff, (levels - 1.0) * diff)).sum(dim=1)


   def pinball_loss(
       output: torch.Tensor,
       target: torch.Tensor,
       quantiles: Sequence[float],
       *,
       valid: Optional[torch.Tensor] = None,
   ) -> torch.Tensor:
       """The pinball loss summed over quantile levels and averaged over the valid target cells.

       ``output`` is ``(N, Q, *rest)`` with the predictions at level
       ``quantiles[j]`` in ``output[:, j]``, and ``target`` is ``(N, *rest)``. A
       target cell contributes ``sum_j 2 * max(tau_j * u_j, (tau_j - 1) * u_j)``
       with ``u_j = target - output[:, j]``. The result is the mean over the cells
       where ``valid`` is true (every cell when it is ``None``; NaN when none is).
       The factor 2 makes the loss at the single level 0.5 the absolute error.

       Raises:
           ValueError: ``output`` has no axis 1 of length ``len(quantiles)``,
               ``target`` is not ``output`` without that axis, or ``valid`` is not
               a boolean mask of the target's shape.
       """
       if output.ndim < 2 or output.size(1) != len(quantiles):
           raise ValueError(
               f"pinball_loss needs an output with the {len(quantiles)} quantile levels along axis 1, "
               f"got shape {tuple(output.shape)}"
           )
       expected = (output.size(0), *output.shape[2:])
       if tuple(target.shape) != expected:
           raise ValueError(
               f"pinball_loss needs targets of shape {expected} (the output without its quantile axis), "
               f"got {tuple(target.shape)}"
           )
       if valid is None:
           return _pinball_terms(output, target, quantiles).mean()
       if valid.dtype != torch.bool or tuple(valid.shape) != expected:
           raise ValueError(f"pinball_loss needs a boolean valid mask of shape {expected}")
       filled = torch.where(valid, target, torch.zeros_like(target))
       terms = _pinball_terms(output, filled, quantiles)
       return torch.where(valid, terms, torch.zeros_like(terms)).sum() / valid.sum()


   class PinballLoss(torch.nn.Module):
       """The pinball loss as a module: ``pinball_loss(output, target, quantiles)``."""

       def __init__(self, quantiles: Optional[Sequence[float]] = None) -> None:
           super().__init__()
           self.quantiles: Optional[tuple[float, ...]] = None if quantiles is None else tuple(float(q) for q in quantiles)

       def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
           """``pinball_loss(output, target, self.quantiles)``; ``ValueError`` when the module has no levels."""
           if self.quantiles is None:
               raise ValueError(
                   "PinballLoss() has no quantile levels: declare NNModelParams(task=TaskSpec.quantile(...)), "
                   "whose adapter supplies them, or build PinballLoss(quantiles=...)"
               )
           return pinball_loss(output, target, self.quantiles)

       def extra_repr(self) -> str:
           """The levels, as ``print(module)`` shows them."""
           return f"quantiles={self.quantiles}"
   ```

   `torch.maximum`, `torch.where` and `Tensor.unsqueeze` all predate torch 2.4; no new torch API is used.

2. `src/nnx/nn/enum/losses.py`: add `PINBALL = "pinball"` after `NEGATIVE_LOG_LIKELIHOOD` (L12), and a last `case` in `__call__` (after L29):

   ```python
               case Losses.PINBALL:
                   from ...losses import PinballLoss

                   return PinballLoss()  # the levels come from the TaskSpec.quantile(...) task
   ```

   The import stays local: `nnx.losses` is a new top-level module and the enum is imported by `nnx/__init__.py` before it.

3. `src/nnx/tasks.py`:
   - Imports: add `from itertools import pairwise` after `from dataclasses import dataclass, replace` (L55).
   - L87: `TASK_KINDS = ("categorical", "multilabel", "regression", "quantile")`; L89: add `"quantiles"` to `_STATE_KEYS`.
   - After `class TaskValidationError` (L92-L94) add:

     ```python
     def _levels(value: Any) -> tuple[float, ...]:
         """Quantile levels: a non-empty, strictly increasing sequence of numbers in (0, 1)."""
         if value is None:
             raise TaskValidationError("a quantile TaskSpec needs quantiles=(...): its levels, each in (0, 1)")
         if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__len__") or not hasattr(value, "__iter__"):
             raise TaskValidationError(f"TaskSpec quantiles must be a sequence of numbers in (0, 1), got {value!r}")
         levels = tuple(
             checked(
                 require_finite_real,
                 level,
                 f"quantiles[{index}]",
                 owner="TaskSpec",
                 error=TaskValidationError,
                 minimum=0.0,
                 maximum=1.0,
                 exclusive_min=True,
                 exclusive_max=True,
             )
             for index, level in enumerate(value)
         )
         if not levels:
             raise TaskValidationError("a quantile TaskSpec needs at least one quantile level")
         if any(high <= low for low, high in pairwise(levels)):
             raise TaskValidationError(f"TaskSpec quantiles must be strictly increasing, got {list(levels)}")
         return levels
     ```

   - `TaskSpec`: add the field `quantiles: Optional[tuple[float, ...]] = None` after `labels` (L133). In `__post_init__`, directly after the `num_outputs` block (L141-L143), add:

     ```python
             if self.kind == "quantile":
                 levels = _levels(self.quantiles)
                 object.__setattr__(self, "quantiles", levels)
                 if self.num_outputs is not None and self.num_outputs != len(levels):
                     raise TaskValidationError(
                         f"TaskSpec has {len(levels)} quantile level(s) but num_outputs={self.num_outputs}"
                     )
                 object.__setattr__(self, "num_outputs", len(levels))
                 if self.labels is not None:
                     raise TaskValidationError(
                         "a quantile TaskSpec takes no labels: output axis 1 holds its quantile levels"
                     )
             elif self.quantiles is not None:
                 raise TaskValidationError(f"TaskSpec quantiles apply to quantile tasks only, not {self.kind}")
     ```

   - After `regression` (L198-L201) add:

     ```python
         @classmethod
         def quantile(cls, quantiles: Sequence[float]) -> TaskSpec:
             """Predictions at ``quantiles`` along output axis 1; targets are the output without that axis."""
             return cls("quantile", quantiles=_levels(quantiles))
     ```

   - `state()` (L205-L216): before `return d` add `if self.quantiles is not None: d["quantiles"] = list(self.quantiles)` (two lines). `from_state()` (L233-L239): pass `quantiles=state.get("quantiles"),` after `labels=...`. The key is omitted when unset, so every existing spec's state, and every run id built from it, is unchanged; `TASK_SPEC_VERSION` stays 1. An older NNx refuses a quantile state with its unknown-key error.
   - `probability_spec()` (L241-L248): `if self.kind in ("regression", "quantile"): return None`, and the docstring's last line becomes `or ``None`` for regression and quantile tasks (no probabilities)."""`.
   - Before `_ADAPTERS` (L900) add the adapter and its accumulator:

     ```python
     class _QuantileAdapter(TaskAdapter):
         kind = "quantile"
         _enum_losses = (Losses.PINBALL,)

         def check_loss_fn(self, loss_fn):
             from .losses import PinballLoss

             if not isinstance(loss_fn, PinballLoss):
                 raise TaskValidationError(f"a quantile task needs a PinballLoss loss_fn, got {type(loss_fn).__name__}")
             if loss_fn.quantiles is not None and loss_fn.quantiles != self.spec.quantiles:
                 raise TaskValidationError(
                     f"the PinballLoss levels {list(loss_fn.quantiles)} differ from the task's {list(self.spec.quantiles or ())}"
                 )

         def prepare(self, output, target):
             _require_float_output(self.kind, output)
             self._check_width(int(output.size(1)), "quantile levels")
             if not target.is_floating_point():
                 raise TaskValidationError(f"quantile targets must be floating point, got {target.dtype}")
             expected = (output.size(0), *output.shape[2:])
             if tuple(target.shape) != tuple(expected):
                 raise TaskValidationError(
                     f"quantile targets must have shape {tuple(expected)} (the output without its quantile axis), "
                     f"got {tuple(target.shape)}"
                 )
             if bool(torch.isinf(target).any()):
                 raise TaskValidationError("quantile targets must be finite (NaN marks a masked target; ±inf is rejected)")
             return output, target, ~torch.isnan(target)

         def loss_terms(self, loss_fn, output, target, valid):
             from .losses import _pinball_terms

             n_valid = int(valid.sum())
             if n_valid == 0:
                 zero = output.reshape(-1)[:0].sum()
                 return zero + float("nan"), zero, 0.0
             assert self.spec.quantiles is not None
             filled = torch.where(valid, target, torch.zeros_like(target))
             terms = _pinball_terms(output, filled, self.spec.quantiles)
             numerator = torch.where(valid, terms, torch.zeros_like(terms)).sum()
             return numerator / n_valid, numerator, float(n_valid)

         def decode(self, output):
             return output

         def decode_array(self, logits):
             return np.array(logits, copy=True)  # the quantile values, never an argmax over the levels

         def accumulator(self, *, keep_arrays=False, bounded=False):
             return _QuantileAccumulator(self, keep_arrays=keep_arrays, bounded=bounded)

         def prediction(self, logits, sample_ids):
             raise TypeError("a quantile task's outputs are quantiles, not probabilities: call NNModel.predict_quantiles(X)")


     class _QuantileAccumulator(TaskMetricAccumulator):
         def __init__(self, adapter, *, keep_arrays=False, bounded=False):
             super().__init__(adapter, keep_arrays=keep_arrays, bounded=bounded)
             levels = adapter.spec.quantiles
             assert levels is not None  # a quantile TaskSpec always carries its levels
             self._levels: tuple[float, ...] = levels
             self._median = levels.index(0.5) if 0.5 in levels else None
             self._pinball = 0.0
             self._abs_target = 0.0
             self._covered = 0
             self._crossed = 0
             self._median_error = 0.0

         def update(self, output, target, valid):
             from .losses import _pinball_terms

             # float64 on the CPU, as the regression record: MPS has no float64.
             values = output.detach().cpu().to(dtype=torch.float64)
             truth = target.detach().cpu().to(dtype=torch.float64)
             mask = valid.cpu()
             n_valid = int(mask.sum())
             if not n_valid:
                 return
             filled = torch.where(mask, truth, torch.zeros_like(truth))
             terms = _pinball_terms(values, filled, self._levels)[mask]
             per_level = values.movedim(1, -1)[mask]  # (n_valid, Q)
             y = truth[mask]
             self._pinball += float(terms.sum())
             self._abs_target += float(y.abs().sum())
             if len(self._levels) >= 2:
                 self._covered += int(((y >= per_level[:, 0]) & (y <= per_level[:, -1])).sum())
                 self._crossed += int((per_level[:, 1:] < per_level[:, :-1]).any(dim=1).sum())
             if self._median is not None:
                 self._median_error += float((per_level[:, self._median] - y).abs().sum())
             self.count += n_valid
             self._keep(y.numpy(), per_level.numpy())

         def result(self, *, loss, extra_metrics=None):
             self._refuse_bounded_extras(extra_metrics)
             if not self.count:
                 return self._record(loss=None)
             metrics = {"pinball": self._pinball / self.count}
             if self._abs_target > 0.0:
                 metrics["wql"] = self._pinball / (len(self._levels) * self._abs_target)
             if len(self._levels) >= 2:
                 metrics["coverage"] = self._covered / self.count
                 metrics["crossing_rate"] = self._crossed / self.count
             if self._median is not None:
                 metrics["mae_median"] = self._median_error / self.count
             return self._record(loss=loss, metrics=metrics, extra=self._extras(extra_metrics))
     ```

     and register it: `"quantile": _QuantileAdapter,` as the last `_ADAPTERS` entry. The accumulator keeps sums only, so the bounded (streaming-safe) form needs nothing more; a microbatched evaluation equals a full-batch one. The `from .losses import ...` lines stay local, as the adapters' other loss imports are.
   - Module docstring: in L11-L14 change "which train categorical and multilabel tasks and refuse a regression one):" to "which train categorical and multilabel tasks and refuse a regression or\nquantile one):"; change "Three kinds exist;" (L33) to "Four kinds exist;"; after the `"regression"` bullet (L42-L45) add:

     ```text
     * ``"quantile"`` — predictions at declared quantile levels along axis 1
       (``(N, Q)`` or ``(N, Q, ...)``); float targets shaped like the output
       without that axis (NaN = masked). Needs ``Losses.PINBALL``; records carry
       ``pinball``, ``wql``, ``coverage``, ``crossing_rate`` and ``mae_median``.
     ```

4. `src/nnx/prediction.py`: add `"QuantilePrediction",` to `__all__` after `"ProbabilitySpec",` (L43), and after `PredictionResult` (ends L205) add:

   ```python
   @dataclass(frozen=True, eq=False)
   class QuantilePrediction:
       """Quantile predictions for ``N`` samples: ``values[:, j]`` is the prediction at level ``quantiles[j]``.

       Attributes:
           values: ``(N, Q, *rest)`` float predictions, exactly ``predict().logits``.
           quantiles: the ``Q`` strictly increasing levels in ``(0, 1)``, as the task declares them.
           sample_ids: ``int64[N]`` identity of each row, as :class:`PredictionResult` has them.
       """

       values: np.ndarray
       quantiles: tuple[float, ...]
       sample_ids: np.ndarray

       def __post_init__(self) -> None:
           values = read_array(self.values, copy=False, error=PredictionValidationError)
           if values.dtype.kind != "f" or values.ndim < 2 or values.shape[1] != len(self.quantiles):
               raise PredictionValidationError(
                   f"quantile values must be floating point with the {len(self.quantiles)} levels along axis 1, "
                   f"got dtype {values.dtype} and shape {values.shape}"
               )
           object.__setattr__(self, "values", values)
           object.__setattr__(self, "quantiles", tuple(float(q) for q in self.quantiles))
           object.__setattr__(
               self, "sample_ids", row_ids(self.sample_ids, values.shape[0], error=PredictionValidationError)
           )

       def at(self, level: float) -> np.ndarray:
           """The ``(N, *rest)`` predictions at one declared quantile level."""
           if level not in self.quantiles:
               raise PredictionValidationError(
                   f"level {level!r} is not one of the declared quantiles {list(self.quantiles)}"
               )
           return self.values[:, self.quantiles.index(level)]

       def median(self) -> np.ndarray:
           """The predictions at level 0.5 (which the task must declare)."""
           return self.at(0.5)

       def interval(self, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
           """The predictions at two declared levels ``lower < upper``: a central interval when they are symmetric."""
           if not lower < upper:
               raise PredictionValidationError(f"interval() needs lower < upper, got {lower!r} and {upper!r}")
           return self.at(lower), self.at(upper)
   ```

   `PredictionResult` has no `model_id` or `state()`, so neither does this type.

5. `src/nnx/nn/nn_model.py`:
   - The module-top `from ..prediction import PredictionResult, ProbabilitySpec, _check_spec_fits, prediction_from_logits` (FEAT-095 (#944) hoists it there and deletes the `if TYPE_CHECKING:` block that held `PredictionResult` and `ProbabilitySpec` at L152): add `QuantilePrediction` after `ProbabilitySpec`, giving `from ..prediction import PredictionResult, ProbabilitySpec, QuantilePrediction, _check_spec_fits, prediction_from_logits`. A runtime import is safe: `nnx.prediction` does not reach `nnx.nn.nn_model`.
   - `predict` docstring (L6188-L6190): "(argmax classes; continuous values for a regression task; 0/1\n        indicators for a bernoulli / BCE output)." becomes "(argmax classes; continuous values for a regression or quantile task;\n        0/1 indicators for a bernoulli / BCE output).".
   - `iter_predict`, directly after the `rich and adapter is None` refusal (L6282-L6286):

     ```python
             if explicit is None and rich and adapter is not None and adapter.spec.kind == "quantile":
                 raise TypeError(
                     "iter_predict(rich=True) builds probability results; a quantile task's outputs are quantiles: "
                     "iterate the plain batches (rich=False) or call predict_quantiles(X)"
                 )
     ```

   - Directly before `def predict_proba` (L6317) add:

     ```python
         def predict_quantiles(self, X) -> QuantilePrediction:
             """Quantile predictions of a model declared with ``TaskSpec.quantile(...)``.

             Accepts the same inputs as :meth:`predict` and returns a
             :class:`~nnx.prediction.QuantilePrediction` whose ``values`` are
             ``predict(X).logits`` and whose ``sample_ids`` follow
             :meth:`predict_proba`'s rules. A model without a quantile task raises
             ``TypeError`` before any batch is read.
             """
             adapter = getattr(self, "task_adapter", None)
             if adapter is None or adapter.spec.kind != "quantile":
                 raise TypeError(
                     "predict_quantiles() needs a model declared with NNModelParams(task=TaskSpec.quantile(...))"
                 )
             logits, sample_ids = self._predict_logits(
                 X, caller="predict_quantiles()", check_first=adapter.check_logits, warn_positional=True
             )
             return QuantilePrediction(values=logits, quantiles=adapter.spec.quantiles, sample_ids=sample_ids)
     ```

   - `predict_proba`, after the `adapter is None` refusal (L6359-L6363) and before `self._predict_logits(...)`:

     ```python
                 if adapter.spec.kind == "quantile":
                     raise TypeError("a quantile task's outputs are quantiles, not probabilities: call predict_quantiles(X)")
     ```

     The refusal comes before any batch is read. An explicit `spec=` keeps its current meaning.

6. `src/nnx/streaming.py`, `StreamingMetrics.for_task` (L442): replace the dict subscript with

   ```python
           semantics = {"categorical": "categorical", "multilabel": "bernoulli", "regression": "continuous"}.get(task.kind)
           if semantics is None:
               raise ValueError(
                   f"streaming metrics score categorical, multilabel and regression tasks, not a {task.kind} task"
               )
   ```

   (a quantile task would otherwise raise a bare `KeyError: 'quantile'`).

7. `src/nnx/decisions/providers.py` L345-L348: `if kind in ("regression", "quantile"):` and the message `f"a {kind} head justifies no decision primitive"`. A softmax of quantiles is not a label distribution. The regression message is unchanged character for character (`tests/test_decision_nnx_adapter.py` L471 matches it).

8. `src/nnx/nn/params/nn_evaluation_data_point.py` docstring (L81-L82): `(``"categorical"`` / ``"multilabel"`` /\n    ``"regression"``)` becomes `(``"categorical"`` / ``"multilabel"`` /\n    ``"regression"`` / ``"quantile"``)`.

9. `src/nnx/__init__.py`:
   - add `losses,` after `lm_tasks,` in the `from . import (...)` list (L46);
   - L247 becomes a parenthesized import of `PredictionResult, PredictionValidationError, ProbabilitySpec, QuantilePrediction, prediction_from_logits`;
   - in `__all__`, add `"QuantilePrediction",` after `"PredictionValidationError",` (L316), and after `"task_adapter",` (L369) add `# Pinball loss for quantile tasks (FEAT-205)` and `"losses",`.

   `tests/test_public_api_exports.py`: add `"QuantilePrediction",` after `"ProbabilitySpec",` in `test_core_public_exports_are_available_from_top_level`, and `"losses",` after `"lm_tasks",` in `test_specialized_public_facades_are_available_from_top_level`.

10. New `tests/test_quantile_task.py`:

    ```python
    """FEAT-205: the quantile task kind, the pinball loss and quantile predictions."""

    from __future__ import annotations

    import math

    import numpy as np
    import pytest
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
        TaskValidationError,
        set_seed,
    )
    from nnx.losses import PinballLoss, pinball_loss
    from nnx.prediction import PredictionValidationError, QuantilePrediction

    LEVELS = (0.1, 0.5, 0.9)


    def _model(task=TaskSpec.quantile(LEVELS), loss=Losses.PINBALL, output_dim=3):
        set_seed(0)
        return NNModel(
            net_params=NNParams(
                input_dim=3, output_dim=output_dim, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=loss, task=task),
        )


    def _data(n=40, seed=1):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(n, 3, generator=g)
        y = x.sum(dim=1) + 0.3 * torch.randn(n, generator=g)
        return x, y


    def _reference(q_pred, target, quantiles):
        """The roadmap study's quantile_loss_per_series, summed over series and divided by cells."""
        target = target[:, None]
        mask = (~torch.isnan(target)).float()
        target = torch.nan_to_num(target)
        loss = 2 * torch.abs((target - q_pred) * ((target <= q_pred).float() - quantiles.view(1, -1, 1))) * mask
        return loss.mean(-1).sum(-1)


    def test_task_spec_quantile_validates_and_round_trips():
        spec = TaskSpec.quantile([0.1, 0.5, 0.9])
        assert (spec.kind, spec.num_outputs, spec.quantiles) == ("quantile", 3, LEVELS)
        assert spec.state() == {"version": 1, "kind": "quantile", "num_outputs": 3, "quantiles": [0.1, 0.5, 0.9]}
        assert TaskSpec.from_state(spec.state()) == spec
        assert "quantiles" not in TaskSpec.regression(2).state()
        for bad, match in (
            ((), "at least one quantile level"),
            ((0.5, 0.1), "strictly increasing"),
            ((0.0, 0.5), r"quantiles\[0\]"),
            ((0.5, 1.0), r"quantiles\[1\]"),
            ("0.5", "sequence of numbers"),
        ):
            with pytest.raises(TaskValidationError, match=match):
                TaskSpec.quantile(bad)
        with pytest.raises(TaskValidationError, match="apply to quantile tasks only, not regression"):
            TaskSpec("regression", quantiles=(0.5,))
        with pytest.raises(TaskValidationError, match="takes no labels"):
            TaskSpec("quantile", quantiles=(0.5,), labels=("a",))
        with pytest.raises(TaskValidationError, match="2 quantile level"):
            TaskSpec("quantile", 3, quantiles=(0.1, 0.9))


    def test_pinball_loss_matches_the_studys_formula_and_a_hand_count():
        g = torch.Generator().manual_seed(0)
        output = torch.randn(4, 3, 5, generator=g, dtype=torch.float64)
        target = torch.randn(4, 5, generator=g, dtype=torch.float64)
        levels = torch.tensor(LEVELS, dtype=torch.float64)
        # no masked cell: the study's per-series loss, averaged over the series
        assert float(pinball_loss(output, target, LEVELS)) == pytest.approx(
            float(_reference(output, target, levels).mean())
        )
        target[1, 2] = math.nan
        valid = ~torch.isnan(target)
        by_hand = 0.0
        for i in range(4):
            for h in range(5):
                if valid[i, h]:
                    for j, tau in enumerate(LEVELS):
                        u = float(target[i, h] - output[i, j, h])
                        by_hand += 2 * max(tau * u, (tau - 1) * u)
        assert float(pinball_loss(output, target, LEVELS, valid=valid)) == pytest.approx(by_hand / 19)


    def test_an_unbound_pinball_loss_refuses_to_score():
        loss = Losses.PINBALL()
        assert isinstance(loss, PinballLoss) and loss.quantiles is None
        with pytest.raises(ValueError, match="has no quantile levels"):
            loss(torch.zeros(2, 3), torch.zeros(2))


    def test_a_quantile_task_trains_evaluates_and_predicts_quantiles(tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
        model = _model()
        x, y = _data()
        y[3] = math.nan  # a masked target
        params = (
            NNTrainParams(n_epochs=3, optim=NNOptimParams.builder().sgd(max_lr=0.05, momentum=0.0).build())
            .with_train_loader(DataLoader(TensorDataset(x, y), batch_size=7))
            .with_val_loader(DataLoader(TensorDataset(x, y), batch_size=7))
        )
        run = model.train(params=params)
        record = run.idps[-1].val_edp
        assert record is not None and record.kind == "quantile" and record.count == 39
        assert set(record.metrics) == {"pinball", "wql", "coverage", "crossing_rate", "mae_median"}

        evaluated = model.evaluate(DataLoader(TensorDataset(x, y), batch_size=7))
        whole = model.evaluate(DataLoader(TensorDataset(x, y), batch_size=40))
        assert dict(evaluated.metrics) == pytest.approx(dict(whole.metrics))
        with torch.no_grad():
            out = model.net(x).double()
        valid = ~torch.isnan(y)
        yv = y.double()[valid]
        ov = out[valid]
        assert evaluated.metrics["pinball"] == pytest.approx(float(pinball_loss(ov, yv, LEVELS)))
        assert evaluated.loss == pytest.approx(evaluated.metrics["pinball"], rel=1e-5)
        assert evaluated.metrics["wql"] == pytest.approx(evaluated.metrics["pinball"] * 39 / (3 * float(yv.abs().sum())))
        assert evaluated.metrics["coverage"] == pytest.approx(float(((yv >= ov[:, 0]) & (yv <= ov[:, 2])).double().mean()))
        assert evaluated.metrics["mae_median"] == pytest.approx(float((ov[:, 1] - yv).abs().mean()))
        crossed = (ov[:, 1:] < ov[:, :-1]).any(dim=1).double().mean()
        assert evaluated.metrics["crossing_rate"] == pytest.approx(float(crossed))

        predicted = model.predict(x.numpy())
        assert predicted.classes.shape == (40, 3)  # the values, never an argmax over the levels
        np.testing.assert_allclose(predicted.classes, predicted.logits)
        quantiles = model.predict_quantiles(x.numpy())
        assert isinstance(quantiles, QuantilePrediction) and quantiles.quantiles == LEVELS
        np.testing.assert_array_equal(quantiles.values, predicted.logits)
        np.testing.assert_array_equal(quantiles.median(), predicted.logits[:, 1])
        low, high = quantiles.interval(0.1, 0.9)
        np.testing.assert_array_equal(low, predicted.logits[:, 0])
        with pytest.raises(PredictionValidationError, match="not one of the declared quantiles"):
            quantiles.at(0.25)
        with pytest.raises(TypeError, match="call predict_quantiles"):
            model.predict_proba(x.numpy())
        with pytest.raises(TypeError, match="predict_quantiles\\(\\) needs a model declared"):
            _model(TaskSpec.regression(1), Losses.MEAN_SQUARED_ERROR, 1).predict_quantiles(x.numpy())


    def test_quantile_batches_and_models_are_refused_before_any_update():
        with pytest.raises(
            TaskValidationError, match="a quantile task needs Losses.PINBALL, got Losses.MEAN_SQUARED_ERROR"
        ):
            _model(loss=Losses.MEAN_SQUARED_ERROR)
        with pytest.raises(TaskValidationError, match="declares 3 output"):
            _model(output_dim=2)
        adapter = _model().task_adapter
        assert adapter is not None
        out = torch.zeros(4, 3)
        for target, match in (
            (torch.zeros(4, 3), r"must have shape \(4,\)"),
            (torch.zeros(4, dtype=torch.long), "floating point"),
            (torch.tensor([0.0, math.inf, 0.0, 0.0]), "must be finite"),
        ):
            with pytest.raises(TaskValidationError, match=match):
                adapter.prepare(out, target)
        with pytest.raises(TaskValidationError, match="levels \\[0.2, 0.5, 0.9\\] differ"):
            adapter.check_loss_fn(PinballLoss((0.2, 0.5, 0.9)))
        with pytest.raises(TaskValidationError, match="needs a PinballLoss loss_fn"):
            adapter.check_loss_fn(torch.nn.MSELoss())


    def test_an_all_masked_quantile_batch_records_empty():
        adapter = _model().task_adapter
        record = adapter.record(torch.zeros(2, 3), torch.tensor([math.nan, math.nan]), loss=None)
        assert record.status == "empty" and record.count == 0
    ```

    The file runs in about 15 s on a CPU, most of it the import.

11. `docs/concepts.md` §6.3 (the heading stays as it is: `docs/quickstart-recipes.md` L237 links its anchor):
    - In the code block, after the categorical line (L817) add `NNModelParams(net=Nets.FEED_FWD, loss=Losses.PINBALL, task=TaskSpec.quantile((0.1, 0.5, 0.9)))`.
    - After the **Metrics per task** bullet (ends L882) add:

      ```text
      - **Quantile tasks.** `TaskSpec.quantile((0.1, 0.5, 0.9))` declares
        strictly increasing levels in (0, 1); `num_outputs` is their count and
        the loss is `Losses.PINBALL`. Axis 1 of the output holds the
        predictions at each level, `(N, Q)` or `(N, Q, ...)`, and the floating
        targets are the output without that axis (NaN = masked, ±inf
        refused). The loss is the pinball loss `2 * max(tau * u, (tau - 1) * u)`
        with `u = target - prediction`, summed over the levels and averaged
        over the valid target cells (`nnx.losses.pinball_loss`). Records carry
        `pinball` (that mean), `wql` (the pinball sum over `Q` times the sum of
        `|target|`, omitted when every target is 0), and with two or more
        levels `coverage` (the share of targets between the lowest and highest
        level) and `crossing_rate` (the share whose predictions decrease
        somewhere across the levels); `mae_median` is added when 0.5 is a
        level. User `extra_metrics` receive the unmasked targets (1-D) and
        their `(n, Q)` predictions. `predict().classes` holds the values, never
        an argmax, and `predict_quantiles(X)` returns a `QuantilePrediction`
        with `at(level)`, `median()` and `interval(lower, upper)`.
        `predict_proba()` without a spec, `iter_predict(rich=True)`,
        `StreamingMetrics.for_task`, declared metrics (`metrics=`) and decision
        providers refuse a quantile task.
      ```

    - **Paradigm steps** (L895): "A regression task is refused" becomes "A regression or quantile task is refused".

12. `docs/capabilities.md` §3 (L105-L106), old text:

    ```text
    - **Task adapters.** `NNModelParams(task=TaskSpec.regression(n))`,
      `.multilabel(n, threshold=...)` or `.categorical(n, ignore_index=...)`
    ```

    New text (the rest of the bullet is unchanged):

    ```text
    - **Task adapters.** `NNModelParams(task=TaskSpec.regression(n))`,
      `.multilabel(n, threshold=...)`, `.categorical(n, ignore_index=...)` or
      `.quantile(levels)` (pinball loss, `predict_quantiles`)
    ```

13. `README.md` L53: "classification, regression, multilabel, ranking, graph classification and link prediction." becomes "classification, regression, quantile regression, multilabel, ranking, graph classification and link prediction."; regenerate `PYPI_README.md` with `uv run python -m scripts.docs.build_pypi_readme`.

14. `scripts/docs/api_reference_catalog.txt`: in §2.4 add `@api nnx.prediction.QuantilePrediction` after `@api nnx.prediction.PredictionResult`; in §2.6 add `@api nnx.losses.pinball_loss` and `@api nnx.losses.PinballLoss` after `@api nnx.tasks.task_adapter` (each entry separated by a blank line, as the file does). `NNModel.predict_quantiles`, `TaskSpec.quantile` and `Losses.PINBALL` appear through their existing class entries. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`. Every new member has a docstring, so none renders as "No public description".

15. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

    ```text
    - **Quantile tasks and the pinball loss.** `TaskSpec.quantile(levels)` with `Losses.PINBALL` trains a quantile regressor through the default step: targets are the output without its quantile axis (NaN masked), the loss is the pinball loss averaged over valid cells (`nnx.losses.pinball_loss`), and records carry `pinball`, `wql`, `coverage`, `crossing_rate` and `mae_median`. `NNModel.predict_quantiles(X)` returns a `QuantilePrediction`; `predict().classes` holds the quantile values instead of an argmax. Existing task specs and run ids are unchanged.
    ```

**Worker setup.** Branch from `develop` after FEAT-095 (#944) has merged. `uv sync --frozen --all-extras` installs torch and the test toolchain; no new dependency.

## Acceptance criteria

- [ ] `tests/test_quantile_task.py` passes: spec validation and round trip, the pinball loss against the study's formula and a hand count, the unbound `PinballLoss` refusal, train / evaluate / predict end to end with a masked target (record `count == 39`, metrics recomputed directly, microbatched evaluation equal to one batch, `predict().classes` equal to the logits, `predict_quantiles`), and every refusal. Check: `uv run pytest tests/test_quantile_task.py -q`
- [ ] Written first: the new file fails on `develop` before the change (`nnx.losses` does not exist). Check: `uv run pytest tests/test_quantile_task.py -q`
- [ ] Run ids and saved specs are unchanged: a spec without levels serializes as before, and the existing run-identity tests pass unchanged. Check: `uv run pytest tests/test_task_evaluation_serialization.py tests/test_params_round_trip.py -q`
- [ ] The existing task, loss and prediction suites pass unchanged, including `test_all_enum_variants_have_a_factory_branch` over the new member. Check: `uv run pytest tests/test_task_adapters.py tests/test_losses.py tests/test_prediction_results.py tests/test_decision_nnx_adapter.py -q`
- [ ] `QuantilePrediction` and the `losses` facade are exported. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py -q`
- [ ] §6.3 has the **Quantile tasks** bullet. Check: `grep -c "Quantile tasks.\*\*" docs/concepts.md` prints 1
- [ ] `docs/api.md` and `PYPI_README.md` are current and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_pypi_readme --check && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Quantile tasks and the pinball loss" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [losses.py L8-L29](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/losses.py#L8-L29) | `Losses`: four members, each built with no arguments |
| [tasks.py L87-L89](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L87-L89) | `TASK_KINDS` and `_STATE_KEYS` |
| [tasks.py L128-L248](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L128-L248) | `TaskSpec` fields, validation, `state()` (defaults omitted), `from_state()`, `probability_spec()` |
| [tasks.py L266-L283](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L266-L283) | `_StepTasks`: paradigm steps train categorical and multilabel only |
| [tasks.py L405-L472](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L405-L472) | `check_model` loss rule; `loss_terms` contract and the all-masked convention |
| [tasks.py L812-L904](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L812-L904) | `_RegressionAdapter` (the model for the new adapter) and `_ADAPTERS` |
| [nn_model.py L1520-L1530](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1520-L1530) | `PredictResult` is a two-array `NamedTuple` |
| [nn_model.py L4080](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4080) | `self.loss_fn = self.params.loss()`: the enum is called with no arguments |
| [nn_model.py L6229-L6242](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6229-L6242) | `_decode_classes`: the adapter's decoding, else an argmax over axis 1 |
| [nn_model.py L6279-L6367](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6279-L6367) | `iter_predict` and `predict_proba` task branches |
| [plans.py L591](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/plans.py#L591) | the plan builds the loss with no arguments too (also L965) |
| [streaming.py L438-L449](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/streaming.py#L438-L449) | `for_task` subscripts a three-kind dict |
| [providers.py L343-L348](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/decisions/providers.py#L343-L348) | regression heads are refused as decision providers |
| [test_losses.py L37-L43](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_losses.py#L37-L43) | every `Losses` member must build an `nn.Module` with no arguments |
| [concepts.md L804-L922](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L804-L922) | §6.3 task adapters |
| [12_quantile_forecaster.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/12_quantile_forecaster.py) | `quantile_loss_per_series` (L61-L64), `wql_cov` (L92-L95), the `predict()` argmax probe (L115-L117) |
| [12_quantile_forecaster.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/12_quantile_forecaster.out) | WQL 0.0313, coverage 0.766, median MAE 0.256; `classes` shape `(3, 16)` from `(3, 3, 16)` logits |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | §4 P-QUANTILE: the three gaps and the change list |
| #212 | FEAT-002: the three existing adapters and their scope |

## Scope

**In:** the `"quantile"` task kind, `TaskSpec.quantile`, `Losses.PINBALL`, `nnx.losses` (`pinball_loss`, `PinballLoss`), the quantile adapter and record, `QuantilePrediction`, `NNModel.predict_quantiles`, the refusals in `predict_proba`, `iter_predict(rich=True)`, `StreamingMetrics.for_task` and decision providers, exports, docs, tests, CHANGELOG.

**Out:**
- a `quantile_axis` other than 1, quantile labels (per-target names) and a configurable coverage `interval`: axis 1 matches the class axis of every other task, and coverage uses the outermost levels; not planned;
- fixing quantile crossing (sorting the outputs or a monotone head): the record reports `crossing_rate`; not planned;
- `QuantilePrediction.state()` / `from_state()` and a `model_id`: `PredictionResult` has neither; not planned;
- declared metrics (`NNTrainParams(metrics=...)`) and streaming metrics on quantile outputs: refused before training, because a quantile output maps to no metric input domain (`monitors._metric_domain`); the task record carries the quantile metrics;
- pretrained forecasting baselines (Chronos-2, TimesFM) behind a `tsfm` extra (the study's P-FM-ADAPTERS): not planned;
- conformalized quantile regression on top of `QuantilePrediction`: not planned.

## Dependencies

**Blocked by:** FEAT-095 (#944) (it deletes the `if TYPE_CHECKING:` block of `nn_model.py` and hoists the `from ..prediction import ...` line step 5 extends).
**Blocks:** none.
**Related:** #212. DEC-017 (#993) (undecided; its option B moves `nnx.decisions`, including `providers.py`, which step 7 edits, to its own distribution). FEAT-201 lists conformalized quantile regression as future work that would build on this ticket's `QuantilePrediction`. FEAT-201 also adds `conformal` to the `from . import (...)` list and `"conformal"` to `__all__` in `src/nnx/__init__.py`; this ticket's anchors there (`lm_tasks,` and `"task_adapter",`) are different lines, so the two merge cleanly in either order.
