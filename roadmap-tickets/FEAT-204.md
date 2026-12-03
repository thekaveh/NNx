---
id: FEAT-204
title: "[FEAT-204] Add vector and matrix temperature scaling and adaptive ECE"
labels: ["enhancement", "area: evaluation", "priority: P3", "roadmap: 2026-12-03"]
sources: ["LS opportunity 7", "R (calibration breadth)"]
depends_on: ["FEAT-201"]
related_issues: [217, 218, 890, 1004]
status: READY
---

**Category:** Evaluation · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-204: `nnx.calibration` fits only a scalar temperature, and its only calibration-error metric uses equal-width bins. Add `fit_vector_scaling` and `fit_matrix_scaling` (per-class scale and bias, or a full matrix, fitted by a NumPy L-BFGS) returning a `ScalingFit` / `ScalingCalibrator` that follows the temperature calibrator's artifact, identity and split conventions, and `adaptive_ece` (equal-mass bins). Both maps can change the argmax, so `CalibratedPrediction` gains `calibrated_decoded`, and `nnx.abstention` reads it for the calibrated view.

## Context

**What happens today.** One parameter, and the argmax is fixed (`src/nnx/calibration.py`, module docstring L3-L7):

```python
A classifier's softmax probabilities are often over- or under-confident.
Temperature scaling fits one scalar ``T > 0`` on a held-out **calibration
split** and serves ``softmax(logits / T)``: the argmax never changes, only
the confidence does. This is a *fitted artifact*, unlike the sampling-time
```

and the prediction type documents that invariant (`CalibratedPrediction`, L459-L460):

```python
        decoded: argmax class indices of the raw logits — calibration never
            changes the argmax.
```

`expected_calibration_error(bins)` (L376-L385) reads equal-width `ReliabilityBin`s only.

**Why it matters.** A temperature cannot fix a per-class bias (a model that over-predicts one class). Vector and matrix scaling can. The roadmap study ([libraries_specialized_infra.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) opportunity 7, and its netcal row: "Replicate vector/matrix scaling, adaptive ECE"; [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists both as missing. Measured for this ticket with the code below on the test's synthetic data (6 classes, logits `0.6 t + bias` for true logits `t`; 1000 calibration rows, 1000 held-out rows):

| Fit | Time | Calibration NLL before → after | Held-out adaptive ECE | Held-out accuracy | Argmax changed |
|---|---|---|---|---|---|
| temperature | 3 ms | 1.4408 → 1.3916 | 0.1497 → 0.0674 | 0.406 → 0.406 | 0 |
| vector | 10 ms | 1.4408 → 0.9865 | 0.1497 → 0.0511 | 0.406 → 0.644 | 510 |
| matrix | 16 ms | 1.4408 → 0.9757 | 0.1497 → 0.0543 | 0.406 → 0.640 | 500 |

The NumPy optimizer was also checked against `torch.optim.LBFGS` (strong Wolfe) on 2000 rows: the final NLL agreed to 3.4e-9 (vector) and 3.9e-8 (matrix).

**Where the plan and the study needed correcting.**
- Both maps change the argmax (500 of 1000 rows above). `CalibratedPrediction.decoded` documents "calibration never changes the argmax", and `nnx.abstention._read` refuses a decoded class that is not a class of maximal probability in the view it reads. So the calibrated argmax gets its own field, and abstention reads it for `"calibrated_probabilities"`.
- The roadmap note sketched `expected_calibration_error(bins, kind="adaptive")`, but that function takes equal-width bins already computed. The plan's `adaptive_ece(probs, y, n_bins)` is a separate function; this ticket follows the plan.
- netcal's `ACE` is a different metric (the *average* calibration error of Neumann et al. 2018, bins weighted equally). The equal-mass ECE is netcal's `ECE(bins=B, equal_intervals=False)`, which places bin edges at confidence quantiles (`netcal/metrics/confidence/Miscalibration.py`, netcal 1.4.0, Apache-2.0). NNx splits the confidence-sorted rows into `n_bins` groups whose sizes differ by at most one, so every group's size is known; the two can differ by a row at a bin edge.
- SciPy is not an NNx dependency, and `nnx.calibration` must stay NumPy-only (`tests/test_calibration.py::test_calibration_imports_no_optional_consumer`), so the L-BFGS is written in NumPy (about 60 lines).

**History.**
- #217 (FEAT-007) built `nnx.calibration` as temperature scaling only and put "vector / matrix scaling" out of scope in `docs/concepts.md` §18. FEAT-201 rewrites that scope line first; this ticket edits FEAT-201's text.
- #218 (FEAT-008) made abstention read a `CalibratedPrediction`'s own `decoded`; this ticket keeps that for the raw view and the temperature view.
- #1004 made `test_split_id` required on `fit_temperature`; the new fits require it the same way.
- #890 (FIX-133): #1176 rewrote §18's **Split separation** bullet on develop (L2526-L2539 at `a237f15`, with a new `test_split_id` paragraph), so the §18 lines after it moved down 4; this ticket does not touch it.

**Background for the worker.**
- **Temperature, vector and matrix scaling** (Guo, Pleiss, Sun & Weinberger, "On Calibration of Modern Neural Networks", ICML 2017, arXiv 1706.04599, §4.2). For logits `z` of `C` classes: temperature scaling serves `softmax(z / T)` (1 parameter); vector scaling `softmax(z * w + b)` with a per-class scale `w` and bias `b` (`2C` parameters); matrix scaling `softmax(z @ W.T + b)` with a `C x C` matrix (`C^2 + C`). All three are fitted by minimizing the negative log-likelihood (NLL) of a held-out calibration split; the NLL is convex in the parameters of each. Vector scaling contains every temperature (`w = 1/T`, `b = 0`) and matrix scaling contains every vector map (diagonal `W`), so on the same split the fitted NLL can only go down from temperature to vector to matrix.
- **Regularization** (Kull et al., "Beyond temperature scaling: Obtaining well-calibrated multi-class probabilities with Dirichlet calibration", NeurIPS 2019, arXiv 1910.12656): matrix scaling overfits small splits; Kull et al. penalize off-diagonal weights and intercepts. Here `l2 * (|W - I|^2 + |b|^2)` (vector: `|w - 1|^2 + |b|^2`) pulls the map toward the identity, a simpler penalty of the same kind. `l2=0` is the plain maximum-likelihood fit.
- **Separable splits.** If some map classifies every calibration row correctly, multiplying it by a growing factor drives the NLL toward 0, so no finite optimum exists and the optimizer stops at an arbitrary large map. `fit_temperature` already fails on separable splits; the new fits fail when `l2 == 0` and the fitted map classifies every row correctly.
- **L-BFGS** (Nocedal & Wright, *Numerical Optimization*, 2nd ed., 2006, Algorithm 7.4 two-loop recursion; Algorithm 3.1 backtracking with the Armijo condition `f(x + a d) <= f(x) + 1e-4 a g.d`): a quasi-Newton method that keeps the last `m = 10` steps and gradient changes to approximate the inverse Hessian. A pair is kept only when its curvature `s.y > 1e-12`; a non-descent direction restarts from the negative gradient. The fit stops when the largest gradient entry is at most `gradient_tolerance` (default `1e-5`; at `1e-8` the line search stalls on float64 round-off before reaching it).
- **Adaptive ECE** (Nixon et al., "Measuring Calibration in Deep Learning", CVPR Workshops 2019, arXiv 1904.01685; Mukhoti et al., "Calibrating Deep Neural Networks using Focal Loss", NeurIPS 2020, arXiv 2002.09437, "AdaECE"): the expected calibration error `sum_b (n_b / N) |accuracy_b - confidence_b|` over bins holding equal numbers of rows instead of equal confidence widths, so no bin is nearly empty when confidences cluster near 1.
- `TemperatureCalibrator` (`calibration.py` L554-L866): the existing `JsonArtifact` calibrator. `_identity` and `_checked_logits` (L615-L713) check the declared labels and model id against the fitted ones **before** reading logits (refusing with `CalibrationMismatchError` unless a named `override` records the mismatch), then read and validate the logits and `sample_ids`. This ticket moves both methods, unchanged except one word of one message, into a private base class `_BoundCalibrator` that both calibrators inherit.
- `CalibrationFit` (L873-L902): `status` `"ok"` with a calibrator or `"failed"` with a `reason`; `require()` raises `CalibrationFitError`. `ScalingFit` is the same shape for a `ScalingCalibrator`. A separate class keeps `fit_temperature(...).require()` typed as `TemperatureCalibrator` for users' type checkers.
- `_labelled`, `_read_logits`, `_targets`, `_check_splits`, `_split_record`, `_frozen`, `_positive_float`, `_count`, `_checked`, `_malformed`, `_shifted`, `softmax_` (L122-L552): the module's existing validators and float64 softmax; reuse them as shown.
- `abstention._declared` (L319-L417) and `abstention._view` (L1111-L1138) read a `CalibratedPrediction`'s `decoded` for whichever view is chosen; `abstention._read` (L466-L476) then checks it is a class of maximal probability in that view.
- **Torch floor.** None of this uses torch: `nnx.calibration` stays NumPy and standard library only.
- **Run ids.** No params or run field changes; a calibrator is a separate artifact. `CalibratedPrediction` is not serialized.

**Proposal.**

1. `src/nnx/calibration.py`, imports (L46, L48): `from collections.abc import Callable, Iterable, Mapping, Sequence` and `from typing import Any, ClassVar, Optional, Union, cast`. No other import changes (the module's internal imports stay exactly `_artifacts`, `_config`, `_json_depth`, `_probability`, `_validation`).

2. `__all__`: add, keeping alphabetical order, `"SCALING_KINDS"`, `"ScalingCalibrator"`, `"ScalingFit"` (after `"ReliabilityBin"`), `"adaptive_ece"` (after `"TemperatureCalibrator"`), `"fit_matrix_scaling"` (after `"expected_calibration_error"`) and `"fit_vector_scaling"` (after `"fit_temperature"`).

3. Module docstring: after the `:class:`TemperatureCalibrator`` bullet (ends "calibrated probabilities and the calibrator id as separate fields.") add

   ```text
   - :func:`fit_vector_scaling` and :func:`fit_matrix_scaling` fit
     ``softmax(logits * w + b)`` and ``softmax(logits @ W.T + b)`` (Guo et
     al. 2017) with a NumPy L-BFGS and return a :class:`ScalingFit`. A
     :class:`ScalingCalibrator` can change the argmax; its ``transform``
     reports the new one as ``calibrated_decoded``.
   ```

   and change the next bullet's first line to `- :func:`negative_log_likelihood`, :func:`brier_score`, :func:`reliability_bins` and` / `:func:`adaptive_ece` score categorical probabilities; ``report`` puts` (rewrap the bullet; its other words are unchanged).

4. After `expected_calibration_error` (before `# --- float64 softmax`, L388) add:

   ```python
   def adaptive_ece(probabilities: Any, targets: Any, *, n_bins: int = 15) -> Optional[float]:
       """Expected calibration error over ``n_bins`` equal-mass confidence bins (adaptive ECE).

       The rows are sorted by top-1 confidence (stable, so ties keep row order)
       and split into ``n_bins`` consecutive groups whose sizes differ by at most
       one (``numpy.array_split``); the result is the row-weighted mean of
       ``|accuracy - confidence|`` over the groups. The prediction is the first
       class of maximal probability, as in :func:`reliability_bins`. ``None``
       when there are no rows; with fewer rows than bins, each row is its own
       group.
       """
       bins = _n_bins(n_bins)
       p = _probabilities(probabilities, allow_empty=True)
       y = _targets(targets, p.shape[0], p.shape[1])
       if p.shape[0] == 0:
           return None
       top = p.argmax(axis=1)
       confidence = p[np.arange(p.shape[0]), top]
       correct = (top == y).astype(np.float64)
       order = np.argsort(confidence, kind="stable")
       total = 0.0
       for members in np.array_split(order, bins):
           if members.size:
               total += members.size * abs(float(correct[members].mean()) - float(confidence[members].mean()))
       return total / p.shape[0]
   ```

5. `CalibratedPrediction` (L451-L488):
   - docstring: replace the `calibrated_probabilities` and `decoded` entries with

     ```text
             calibrated_probabilities: float64 softmax of the calibrated logits
                 (``logits / temperature``, ``logits * w + b`` or ``logits @ W.T + b``).
             decoded: argmax class indices of the raw logits. Temperature scaling
                 never changes the argmax; vector and matrix scaling can (see
                 ``calibrated_decoded``).
     ```

     replace `temperature: the calibrator's temperature.` with `temperature: the calibrator's temperature; ``None`` for vector and` / `matrix scaling.`, and append after the `calibration_split_id` entry:

     ```text
             calibrated_decoded: argmax class indices of the calibrated logits for
                 a calibrator that can change the argmax (vector and matrix
                 scaling); ``None`` for temperature scaling, whose calibrated argmax
                 is ``decoded``.
     ```

   - fields: `temperature: Optional[float]` (was `float`), and a new last field `calibrated_decoded: Optional[np.ndarray] = None`. `TemperatureCalibrator._calibrate` is unchanged, so temperature views keep `calibrated_decoded=None`.

6. Directly before `class TemperatureCalibrator` add the base class below, whose two methods are `TemperatureCalibrator._identity` and `TemperatureCalibrator._checked_logits` moved verbatim, except that the class-count message says `{self._FITTED} fitted for one class count` where it said `a temperature fitted for one class count`:

   ```python
   class _BoundCalibrator:
       """The identity checks every fitted calibrator makes before reading logits:
       the declared labels and model id must equal the fitted ones, unless a
       named override records the mismatch."""

       _FITTED: ClassVar[str]
       labels: tuple[str, ...]
       model_id: str

       def _identity(self, labels: tuple[str, ...], model_id: Any, override: Any) -> Optional[Mapping[str, Any]]:
           """Compare the declared identity with the fitted one before anything
           is read; return the override record, or raise on a mismatch."""
           model = _id(model_id, "model_id")
           if override is not None:
               _id(override, "override")
           if len(labels) != len(self.labels):
               raise CalibrationMismatchError(
                   f"{len(labels)} labels {list(labels)} for a calibrator fitted on {len(self.labels)} classes "
                   f"{list(self.labels)}: {self._FITTED} fitted for one class count means nothing for another, "
                   "and no override can accept it"
               )
           mismatches: dict[str, Any] = {}
           if labels != self.labels:
               mismatches["labels"] = {"expected": list(self.labels), "actual": list(labels)}
           if model != self.model_id:
               mismatches["model_id"] = {"expected": self.model_id, "actual": model}
           if not mismatches:
               return None
           if override is None:
               details = []
               if "labels" in mismatches:
                   details.append(f"labels {list(labels)} differ from the fitted label order {list(self.labels)}")
               if "model_id" in mismatches:
                   details.append(f"model id {model!r} differs from the fitted model {self.model_id!r}")
               raise CalibrationMismatchError(
                   "; ".join(details) + ". Refit on this model's calibration split, or pass a named "
                   "override=... to apply it anyway (the mismatch is recorded)"
               )
           return _override_record({"name": override, "mismatches": mismatches})

       def _checked_logits(
           self,
           logits: Any,
           labels: Any,
           model_id: Any,
           override: Any,
           *,
           copy: bool,
           allow_empty: bool,
           sample_ids: Any = None,
           with_ids: bool = True,
       ) -> tuple[np.ndarray, tuple[str, ...], Optional[np.ndarray], Optional[Mapping[str, Any]]]:
           """Resolve the labels and sample ids and check the declared identity
           **before** the logits are read; then read and validate them. Given
           ``sample_ids`` name an array's rows and must equal a prediction's
           own; ``with_ids=False`` (a report) skips the ids and returns
           ``None`` for them."""
           raw, resolved, own_ids = _labelled(logits, labels)
           record = self._identity(resolved, model_id, override)
           ids = None
           if with_ids:
               if own_ids is not None and not same_ids(sample_ids, own_ids, error=CalibrationError):
                   raise CalibrationError("sample_ids= contradicts the prediction's own sample_ids")
               given = own_ids if own_ids is not None else sample_ids
               ids = None if given is None else row_ids(given, None, error=CalibrationError)  # before the logits
           array = _read_logits(raw, resolved, copy=copy, allow_empty=allow_empty)
           if ids is not None and ids.shape[0] != array.shape[0]:
               raise CalibrationError(
                   f"sample_ids must be one integer id per row ({array.shape[0]}), got shape {ids.shape} and dtype "
                   f"{ids.dtype}"
               )
           return array, resolved, ids, record
   ```

   Then delete `_identity` and `_checked_logits` from `TemperatureCalibrator`, change its line to `class TemperatureCalibrator(_BoundCalibrator, JsonArtifact):`, and add this line directly after its docstring, before `temperature: float`:

   ```python
       _FITTED: ClassVar[str] = "a temperature"
   ```

   The temperature calibrator's every message stays identical. `_BoundCalibrator` is not a dataclass, so its annotations add no dataclass fields.

7. After `fit_temperature` (before `# --- reports`, L1033) add this section:

   ```python
   # --- vector and matrix scaling -------------------------------------------------------------------

   SCALING_KINDS = ("vector", "matrix")
   """The scaling calibrators: ``"vector"`` (``logits * w + b``) and ``"matrix"`` (``logits @ W.T + b``)."""


   def _scaled(logits: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
       """The calibrated logits: ``logits * weights + bias`` for a ``(C,)``
       weight vector, ``logits @ weights.T + bias`` for a ``(C, C)`` matrix."""
       with np.errstate(over="ignore", invalid="ignore"):
           scaled = (logits * weights if weights.ndim == 1 else logits @ weights.T) + bias
       if scaled.size and not np.isfinite(scaled).all():
           raise CalibrationError("the scaled logits overflow float64; check the logits' scale")
       return scaled


   def _identity_parameters(kind: str, n_classes: int) -> np.ndarray:
       """The flat parameter vector of the identity map: weights first, then a zero bias."""
       weights = np.ones(n_classes) if kind == "vector" else np.eye(n_classes).ravel()
       return np.concatenate([weights, np.zeros(n_classes)])


   def _unpack(theta: np.ndarray, kind: str, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
       split = n_classes if kind == "vector" else n_classes * n_classes
       weights = theta[:split] if kind == "vector" else theta[:split].reshape(n_classes, n_classes)
       return weights, theta[split:]


   def _scaling_objective(
       logits: np.ndarray, targets: np.ndarray, kind: str, l2: float
   ) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
       """Mean NLL of ``softmax(scaled logits)`` plus ``l2 * (|W - I|^2 + |b|^2)``,
       with its gradient, over the flat parameter vector."""
       n, c = logits.shape
       rows = np.arange(n)
       identity = np.ones(c) if kind == "vector" else np.eye(c)

       def value_and_gradient(theta: np.ndarray) -> tuple[float, np.ndarray]:
           weights, bias = _unpack(theta, kind, c)
           with np.errstate(over="ignore", invalid="ignore"):
               scaled = (logits * weights if kind == "vector" else logits @ weights.T) + bias
               scaled -= scaled.max(axis=1, keepdims=True)
               log_p = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
           value = -float(log_p[rows, targets].mean())
           residual = np.exp(log_p)
           residual[rows, targets] -= 1.0
           residual /= n
           grad_w = (residual * logits).sum(axis=0) if kind == "vector" else residual.T @ logits
           grad_b = residual.sum(axis=0)
           if l2:
               value += l2 * (float(((weights - identity) ** 2).sum()) + float((bias**2).sum()))
               grad_w = grad_w + 2.0 * l2 * (weights - identity)
               grad_b = grad_b + 2.0 * l2 * bias
           return value, np.concatenate([grad_w.ravel(), grad_b])

       return value_and_gradient


   def _lbfgs(
       objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
       theta: np.ndarray,
       *,
       gradient_tolerance: float,
       max_iterations: int,
       memory: int = 10,
   ) -> tuple[np.ndarray, float, float, int, str]:
       """Minimize a smooth convex ``objective`` with L-BFGS (two-loop recursion,
       ``memory`` pairs) and Armijo backtracking (Nocedal & Wright, Numerical
       Optimization, 2nd ed., Algorithms 7.4 and 3.1). Returns ``(theta, value,
       largest |gradient| entry, iterations, status)`` with ``status`` one of
       ``"converged"``, ``"max_iterations"`` and ``"stalled"`` (no step lowers
       the objective)."""
       value, grad = objective(theta)
       steps: list[np.ndarray] = []
       changes: list[np.ndarray] = []
       for iteration in range(max_iterations + 1):
           largest = float(np.abs(grad).max())
           if not math.isfinite(value) or not math.isfinite(largest):
               return theta, value, largest, iteration, "stalled"
           if largest <= gradient_tolerance:
               return theta, value, largest, iteration, "converged"
           if iteration == max_iterations:
               return theta, value, largest, iteration, "max_iterations"
           direction = grad.copy()
           coefficients = []
           for step, change in zip(reversed(steps), reversed(changes), strict=True):
               rho = 1.0 / float(change @ step)
               coefficient = rho * float(step @ direction)
               coefficients.append((rho, coefficient))
               direction -= coefficient * change
           if steps:
               direction *= float(steps[-1] @ changes[-1]) / float(changes[-1] @ changes[-1])
           for (step, change), (rho, coefficient) in zip(
               zip(steps, changes, strict=True), reversed(coefficients), strict=True
           ):
               direction += (coefficient - rho * float(change @ direction)) * step
           direction = -direction
           slope = float(grad @ direction)
           if slope >= 0.0:  # not a descent direction: restart from steepest descent
               steps.clear()
               changes.clear()
               direction, slope = -grad, -float(grad @ grad)
           length = 1.0
           while True:
               candidate = theta + length * direction
               new_value, new_grad = objective(candidate)
               if math.isfinite(new_value) and new_value <= value + 1e-4 * length * slope:
                   break
               length *= 0.5
               if length < 1e-20:
                   return theta, value, largest, iteration, "stalled"
           step, change = candidate - theta, new_grad - grad
           if float(change @ step) > 1e-12:  # keep the pair only when the curvature is positive
               steps.append(step)
               changes.append(change)
               if len(steps) > memory:
                   steps.pop(0)
                   changes.pop(0)
           theta, value, grad = candidate, new_value, new_grad
       raise AssertionError("unreachable")  # the loop returns at iteration == max_iterations


   def _parameters(value: Any, shape: tuple[int, ...], what: str) -> tuple[Any, ...]:
       """Finite float parameters of exactly ``shape``, as (nested) tuples."""
       with _malformed(what):
           array = np.asarray(value, dtype=np.float64)
       if array.shape != shape or not np.isfinite(array).all():
           raise CalibrationError(f"{what} must be finite numbers of shape {shape}, got shape {array.shape}")
       return tuple(array.tolist()) if array.ndim == 1 else tuple(tuple(row) for row in array.tolist())


   @dataclass(frozen=True, eq=False)
   class ScalingCalibrator(_BoundCalibrator, JsonArtifact):
       """Fitted vector or matrix scaling bound to its label schema and model.

       ``kind="vector"`` serves ``softmax(logits * weights + bias)`` (``2C``
       parameters), ``kind="matrix"`` serves ``softmax(logits @ weights.T +
       bias)`` (``C^2 + C``). Unlike a temperature, both can change the argmax:
       :meth:`transform` reports it as ``calibrated_decoded``. Build one with
       :func:`fit_vector_scaling` / :func:`fit_matrix_scaling`; reload one with
       :meth:`load` / :meth:`from_state`. Labels, model id, split ids and the
       fit record follow :class:`TemperatureCalibrator`.
       """

       _FITTED: ClassVar[str] = "a scaling"

       kind: str
       weights: tuple[Any, ...]
       bias: tuple[float, ...]
       labels: tuple[str, ...]
       model_id: str
       split_id: str
       train_split_id: Optional[str] = None
       test_split_id: Optional[str] = None
       fit_config: Mapping[str, Any] = field(default_factory=dict)
       fit_result: Mapping[str, Any] = field(default_factory=dict)

       def __post_init__(self) -> None:
           if self.kind not in SCALING_KINDS:
               raise CalibrationError(f"scaling kind must be one of {SCALING_KINDS}, got {self.kind!r}")
           labels = _labels(self.labels)
           if len(labels) < 2:
               raise CalibrationError(f"a categorical calibrator needs at least 2 labels, got {list(labels)}")
           object.__setattr__(self, "labels", labels)
           c = len(labels)
           shape = (c,) if self.kind == "vector" else (c, c)
           object.__setattr__(self, "weights", _parameters(self.weights, shape, f"{self.kind} scaling weights"))
           object.__setattr__(self, "bias", _parameters(self.bias, (c,), "scaling bias"))
           object.__setattr__(self, "model_id", _id(self.model_id, "model_id"))
           object.__setattr__(self, "split_id", _id(self.split_id, "split_id"))
           object.__setattr__(self, "train_split_id", _optional_id(self.train_split_id, "train_split_id"))
           object.__setattr__(self, "test_split_id", _optional_id(self.test_split_id, "test_split_id"))
           _check_splits(self.split_id, self.train_split_id, self.test_split_id)
           for name in ("fit_config", "fit_result"):
               object.__setattr__(self, name, _frozen(getattr(self, name), name))
           n_classes = self.fit_result.get("n_classes")
           if n_classes is not None and n_classes != len(labels):
               raise CalibrationError(f"fit_result n_classes {n_classes!r} contradicts the {len(labels)} labels")

       @property
       def split(self) -> dict[str, Any]:
           """The split ids, and that their disjointness is unverified."""
           return _split_record(self.split_id, self.train_split_id, self.test_split_id, note=True)

       @property
       def id(self) -> str:
           """The calibrator id: :meth:`digest`."""
           return self.digest()

       def transform(
           self,
           logits: Any,
           *,
           model_id: str,
           labels: Optional[Sequence[str]] = None,
           override: Optional[str] = None,
           sample_ids: Any = None,
       ) -> CalibratedPrediction:
           """Calibrate ``logits`` with the fitted map; identity checks, ``override``
           and ``sample_ids`` as in :meth:`TemperatureCalibrator.transform`."""
           array, resolved, ids, record = self._checked_logits(
               logits, labels, model_id, override, copy=True, allow_empty=True, sample_ids=sample_ids
           )
           rows = np.arange(array.shape[0], dtype=np.int64) if ids is None else ids
           scaled = _scaled(array.astype(np.float64), np.asarray(self.weights), np.asarray(self.bias))
           return CalibratedPrediction(
               logits=array,
               probabilities=softmax_(_shifted(array), 1),
               calibrated_probabilities=softmax_(_shifted(scaled), 1),
               decoded=array.argmax(axis=1).astype(np.int64),
               labels=resolved,
               sample_ids=rows,
               calibrator_id=self.id,
               model_id=model_id,
               temperature=None,
               override=record,
               calibration_split_id=self.split_id,
               calibrated_decoded=scaled.argmax(axis=1).astype(np.int64),
           )

       def state(self) -> dict[str, Any]:
           return {
               "format": FORMAT,
               "kind": f"{self.kind}_scaling",
               "weights": [list(row) for row in self.weights] if self.kind == "matrix" else list(self.weights),
               "bias": list(self.bias),
               "labels": list(self.labels),
               "model_id": self.model_id,
               "split": _split_record(self.split_id, self.train_split_id, self.test_split_id),
               "fit": {"config": _thaw_config(self.fit_config), "result": _thaw_config(self.fit_result)},
           }

       @staticmethod
       def from_state(state: Mapping[str, Any]) -> ScalingCalibrator:
           """Rebuild from :meth:`state`, rejecting anything malformed with :class:`CalibrationError`."""
           if not isinstance(state, Mapping):
               raise CalibrationError(f"a calibrator state is a mapping, got {type(state).__name__}")
           if state.get("format") != FORMAT:
               raise CalibrationError(f"unsupported calibration format {state.get('format')!r}; expected {FORMAT!r}")
           kinds = {f"{kind}_scaling": kind for kind in SCALING_KINDS}
           if state.get("kind") not in kinds:
               raise CalibrationError(f"unsupported scaling calibrator kind {state.get('kind')!r}")
           check_keys(
               state,
               required=("format", "kind", "weights", "bias", "labels", "model_id", "split", "fit"),
               what="calibrator state",
               error=CalibrationError,
           )
           split, fit = state["split"], state["fit"]
           if not isinstance(split, Mapping) or not isinstance(fit, Mapping):
               raise CalibrationError("the calibrator state's 'split' and 'fit' must be mappings")
           check_keys(
               split,
               required=("calibration",),
               optional=("train", "test", "disjointness"),
               what="split",
               error=CalibrationError,
           )
           check_keys(fit, required=("config", "result"), what="fit", error=CalibrationError)
           if split.get("disjointness", "unverified") != "unverified":
               raise CalibrationError(f"unsupported split disjointness {split.get('disjointness')!r}")
           with _malformed("calibrator state"):
               return ScalingCalibrator(
                   kind=kinds[state["kind"]],
                   weights=state["weights"],
                   bias=state["bias"],
                   labels=state["labels"],
                   model_id=state["model_id"],
                   split_id=split.get("calibration"),  # type: ignore[arg-type]
                   train_split_id=split.get("train"),
                   test_split_id=split.get("test"),
                   fit_config=fit["config"],
                   fit_result=fit["result"],
               )

       def digest(self) -> str:
           """``sha256:<hex>`` of the canonical state."""
           return self._digest

       @staticmethod
       def from_json(text: str) -> ScalingCalibrator:
           return ScalingCalibrator.from_state(parse_json(text, "calibrator", CalibrationError, max_depth=MAX_JSON_DEPTH))

       @staticmethod
       def load(path: Union[str, os.PathLike[str]]) -> ScalingCalibrator:
           return ScalingCalibrator.from_json(read_text(path, "calibrator", CalibrationError))


   @dataclass(frozen=True, eq=False)
   class ScalingFit:
       """The outcome of :func:`fit_vector_scaling` / :func:`fit_matrix_scaling`:
       ``status == "ok"`` with a ``calibrator``, or ``"failed"`` with
       ``calibrator=None`` and a ``reason``; as :class:`CalibrationFit`."""

       status: str
       calibrator: Optional[ScalingCalibrator]
       reason: Optional[str]
       config: Mapping[str, Any]
       split: Mapping[str, Any]

       def __post_init__(self) -> None:
           ok = self.status == "ok" and isinstance(self.calibrator, ScalingCalibrator) and self.reason is None
           failed = self.status == "failed" and self.calibrator is None and isinstance(self.reason, str) and self.reason
           if not (ok or failed):
               raise CalibrationError(
                   "a ScalingFit is status='ok' with a calibrator and no reason, or status='failed' with a reason "
                   f"and no calibrator; got status={self.status!r}, calibrator={self.calibrator!r}, reason={self.reason!r}"
               )

       @property
       def ok(self) -> bool:
           return self.status == "ok"

       def require(self) -> ScalingCalibrator:
           """The calibrator, or :class:`CalibrationFitError` with the reason."""
           if self.calibrator is None:
               raise CalibrationFitError(f"{self.config['method'].replace('_', ' ')} calibration failed: {self.reason}")
           return self.calibrator


   def _fit_scaling(
       kind: str,
       logits: Any,
       targets: Any,
       *,
       model_id: str,
       split_id: str,
       labels: Optional[Sequence[str]],
       train_split_id: Optional[str],
       test_split_id: str,
       l2: float,
       gradient_tolerance: float,
       max_iterations: int,
   ) -> ScalingFit:
       if test_split_id is None:
           raise CalibrationError(
               f"fit_{kind}_scaling needs test_split_id: the held-out test split, which must differ from split_id"
           )
       calibration_split = _id(split_id, "split_id")
       train = _optional_id(train_split_id, "train_split_id")
       test = _optional_id(test_split_id, "test_split_id")
       _check_splits(calibration_split, train, test)
       model = _id(model_id, "model_id")
       penalty = _checked(require_finite_real, l2, "l2", minimum=0.0)
       config = {
           "method": f"{kind}_scaling",
           "objective": "nll",
           "dtype": "float64",
           "optimizer": "lbfgs",
           "l2": penalty,
           "gradient_tolerance": _positive_float(gradient_tolerance, "gradient_tolerance"),
           "max_iterations": _count(max_iterations, "max_iterations", 1),
       }
       raw, resolved, _ = _labelled(logits, labels)
       z = _read_logits(raw, resolved, copy=False).astype(np.float64)  # a float64 copy: the fit never touches the input
       y = _targets(targets, z.shape[0], z.shape[1])
       split = _frozen(_split_record(calibration_split, train, test, note=True), "split")

       def failed(reason: str) -> ScalingFit:
           return ScalingFit("failed", None, reason, _frozen(config, "fit config"), split)

       n_samples, n_classes = z.shape
       unpenalized = _scaling_objective(z, y, kind, 0.0)
       start = _identity_parameters(kind, n_classes)
       nll_before = unpenalized(start)[0]
       if not math.isfinite(nll_before):
           return failed("the calibration NLL is not finite at the identity map (extreme masked logits)")
       theta, _, largest, iterations, status = _lbfgs(
           _scaling_objective(z, y, kind, penalty),
           start,
           gradient_tolerance=config["gradient_tolerance"],
           max_iterations=config["max_iterations"],
       )
       if status != "converged":
           return failed(
               f"the {kind} scaling fit did not converge ({status} after {iterations} iterations; largest gradient "
               f"entry {largest:.3g} > gradient_tolerance {config['gradient_tolerance']:g})"
           )
       weights, bias = _unpack(theta, kind, n_classes)
       if penalty == 0.0 and bool((_scaled(z, weights, bias).argmax(axis=1) == y).all()):
           return failed(
               f"the calibration split is separable under {kind} scaling (the fitted map classifies every row "
               "correctly), so its NLL has no finite minimum; pass l2 > 0 or use more calibration rows"
           )
       nll_after = unpenalized(theta)[0]
       calibrator = ScalingCalibrator(
           kind=kind,
           weights=weights.tolist(),
           bias=bias.tolist(),
           labels=resolved,
           model_id=model,
           split_id=calibration_split,
           train_split_id=train,
           test_split_id=test,
           fit_config=config,
           fit_result={
               "n_samples": int(n_samples),
               "n_classes": int(n_classes),
               "iterations": iterations,
               "nll_before": nll_before,
               "nll_after": nll_after,
           },
       )
       return ScalingFit("ok", calibrator, None, calibrator.fit_config, split)


   def fit_vector_scaling(
       logits: Any,
       targets: Any,
       *,
       model_id: str,
       split_id: str,
       test_split_id: str,
       labels: Optional[Sequence[str]] = None,
       train_split_id: Optional[str] = None,
       l2: float = 0.0,
       gradient_tolerance: float = 1e-5,
       max_iterations: int = 1000,
   ) -> ScalingFit:
       """Fit vector scaling, ``softmax(logits * w + b)``, on the calibration split ``split_id``.

       Minimizes the split's mean NLL plus ``l2 * (|w - 1|^2 + |b|^2)`` in
       float64 with L-BFGS from the identity map, until the largest gradient
       entry is at most ``gradient_tolerance``. Inputs, labels, split ids and
       refusals follow :func:`fit_temperature`. Returns a failed
       :class:`ScalingFit` when the fit does not converge, or when ``l2 == 0``
       and the fitted map classifies every calibration row correctly (a
       separable split has no finite optimum).
       """
       return _fit_scaling(
           "vector",
           logits,
           targets,
           model_id=model_id,
           split_id=split_id,
           labels=labels,
           train_split_id=train_split_id,
           test_split_id=test_split_id,
           l2=l2,
           gradient_tolerance=gradient_tolerance,
           max_iterations=max_iterations,
       )


   def fit_matrix_scaling(
       logits: Any,
       targets: Any,
       *,
       model_id: str,
       split_id: str,
       test_split_id: str,
       labels: Optional[Sequence[str]] = None,
       train_split_id: Optional[str] = None,
       l2: float = 0.0,
       gradient_tolerance: float = 1e-5,
       max_iterations: int = 1000,
   ) -> ScalingFit:
       """Fit matrix scaling, ``softmax(logits @ W.T + b)``, on the calibration split ``split_id``.

       As :func:`fit_vector_scaling` with a full ``(C, C)`` matrix, penalized by
       ``l2 * (|W - I|^2 + |b|^2)``. Its ``C^2 + C`` parameters overfit small
       splits; pass ``l2 > 0`` there.
       """
       return _fit_scaling(
           "matrix",
           logits,
           targets,
           model_id=model_id,
           split_id=split_id,
           labels=labels,
           train_split_id=train_split_id,
           test_split_id=test_split_id,
           l2=l2,
           gradient_tolerance=gradient_tolerance,
           max_iterations=max_iterations,
       )
   ```

   Public API, for review against the code:
   - `fit_vector_scaling(logits, targets, *, model_id, split_id, test_split_id, labels=None, train_split_id=None, l2=0.0, gradient_tolerance=1e-5, max_iterations=1000) -> ScalingFit` and `fit_matrix_scaling(...)` with the same signature. Refusals (all `CalibrationError`): `fit_vector_scaling needs test_split_id: the held-out test split, which must differ from split_id` (`fit_matrix_scaling` likewise); the `_check_splits` messages; a negative or non-finite `l2`, a non-positive `gradient_tolerance` and `max_iterations < 1` (the shared validators' messages name the argument); the `_labelled` / `_read_logits` / `_targets` messages for labels, logits and targets. Failed results (not exceptions): `the {kind} scaling fit did not converge ({status} after {n} iterations; largest gradient entry {g} > gradient_tolerance {tol})`, `the calibration split is separable under {kind} scaling (the fitted map classifies every row correctly), so its NLL has no finite minimum; pass l2 > 0 or use more calibration rows`, and `the calibration NLL is not finite at the identity map (extreme masked logits)`. `ScalingFit.require()` raises `CalibrationFitError("vector scaling calibration failed: <reason>")` (`matrix scaling ...`).
   - `ScalingCalibrator(kind, weights, bias, labels, model_id, split_id, train_split_id=None, test_split_id=None, fit_config={}, fit_result={})`. Refusals: `scaling kind must be one of ('vector', 'matrix'), got ...`; `vector scaling weights must be finite numbers of shape (C,), got shape ...` (`matrix ... (C, C)`); `scaling bias must be finite numbers of shape (C,), got shape ...`; fewer than 2 labels; the split and fit-result checks of `TemperatureCalibrator`.
   - `ScalingCalibrator.transform(logits, *, model_id, labels=None, override=None, sample_ids=None) -> CalibratedPrediction`: identity checks, overrides and ids exactly as `TemperatureCalibrator.transform` (the class-count message says `a scaling fitted for one class count`); `temperature=None`, `calibrated_decoded` set; raises `CalibrationError("the scaled logits overflow float64; check the logits' scale")` if the map overflows.
   - `ScalingCalibrator.state()` is `{"format": "nnx.calibration/1", "kind": "vector_scaling" | "matrix_scaling", "weights", "bias", "labels", "model_id", "split", "fit": {"config", "result"}}`. The format string stays `nnx.calibration/1`: the existing loader already refuses any `kind` but `"temperature"` (`unsupported calibrator kind 'vector_scaling'`), and `ScalingCalibrator.from_state` refuses anything but its two kinds (`unsupported scaling calibrator kind 'temperature'`). Floats reload exactly (JSON `repr` round trip), so a reloaded calibrator gives bit-identical probabilities.
   - `adaptive_ece(probabilities, targets, *, n_bins=15) -> Optional[float]`: the probability and target validation of `reliability_bins`, `n_bins` in `[1, 10000]`, `None` for zero rows.

8. `src/nnx/abstention.py`: before `_check_tuning_split` (L226) add

   ```python
   def _view_decoded(source: Any, field_name: str) -> np.ndarray:
       """A ``CalibratedPrediction``'s predicted classes for one view: the
       calibrated argmax when its calibrator can change the argmax (vector and
       matrix scaling set ``calibrated_decoded``), else the raw ``decoded``."""
       if field_name == "calibrated_probabilities" and source.calibrated_decoded is not None:
           return np.asarray(source.calibrated_decoded)
       return np.asarray(source.decoded)
   ```

   and use it in exactly two places:
   - `_declared`, the `CalibratedPrediction` branch (L354): `decoded=np.asarray(source.decoded),` becomes `decoded=_view_decoded(source, field_name),`. The identical line in the `PredictionResult` branch (L401) has no `field_name` and stays unchanged;
   - `_view` (L1124): replace `return getattr(source, _field(input_field)), np.asarray(source.decoded), _labels(source.labels), None` with

     ```python
             field_name = _field(input_field)
             return getattr(source, field_name), _view_decoded(source, field_name), _labels(source.labels), None
     ```

   For temperature views and the raw view nothing changes. FEAT-201's `nnx.conformal` reads through `_declared`, so conformal sets on a scaled view also use the calibrated argmax.

9. `tests/test_public_api_exports.py`, `test_calibration_api_is_public_and_complete`: add `"fit_vector_scaling"`, `"fit_matrix_scaling"`, `"ScalingCalibrator"`, `"ScalingFit"`, `"adaptive_ece"` and `"SCALING_KINDS"` to `expected`.

10. New `tests/test_calibration_scaling.py`:

    ```python
    """Vector and matrix scaling and adaptive ECE (FEAT-204)."""

    from __future__ import annotations

    import numpy as np
    import pytest

    from nnx.abstention import AbstentionPolicy, select_threshold
    from nnx.calibration import (
        CalibratedPrediction,
        CalibrationError,
        CalibrationFitError,
        CalibrationMismatchError,
        ScalingCalibrator,
        TemperatureCalibrator,
        adaptive_ece,
        fit_matrix_scaling,
        fit_temperature,
        fit_vector_scaling,
    )

    LABELS = ("a", "b", "c", "d", "e", "f")
    SPLITS = {"split_id": "calib", "test_split_id": "test"}


    def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Under-confident logits with a class bias: the truth is softmax(t); the model reports 0.6 t + bias."""
        rng = np.random.default_rng(seed)
        t = rng.normal(scale=2.0, size=(n, len(LABELS)))
        p = np.exp(t - t.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        y = (p.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
        bias = np.linspace(-1.5, 1.5, len(LABELS))
        return 0.6 * t + bias, y


    def _fit(kind, z, y, **kwargs):
        fit = fit_vector_scaling if kind == "vector" else fit_matrix_scaling
        return fit(z, y, labels=LABELS, model_id="m", **SPLITS, **kwargs)


    @pytest.mark.parametrize("kind", ["vector", "matrix"])
    def test_scaling_converges_and_nests_the_simpler_maps(kind):
        z, y = _data(2000, seed=0)
        calibrator = _fit(kind, z, y).require()
        result = calibrator.fit_result
        assert result["nll_after"] < result["nll_before"]
        temperature = fit_temperature(z, y, labels=LABELS, model_id="m", **SPLITS).require()
        # Vector scaling contains every temperature (w = 1/T, b = 0); matrix scaling contains every vector map.
        assert result["nll_after"] <= temperature.fit_result["nll_after"] + 1e-9
        if kind == "matrix":
            vector = _fit("vector", z, y).require()
            assert result["nll_after"] <= vector.fit_result["nll_after"] + 1e-9
        assert np.asarray(calibrator.weights).shape == ((6,) if kind == "vector" else (6, 6))


    @pytest.mark.parametrize("kind", ["vector", "matrix"])
    def test_transform_reports_the_calibrated_argmax(kind):
        z, y = _data(2000, seed=1)
        calibrator = _fit(kind, z[:1000], y[:1000]).require()
        view = calibrator.transform(z[1000:], model_id="m", labels=LABELS, sample_ids=np.arange(1000, 2000))
        assert isinstance(view, CalibratedPrediction) and view.temperature is None
        assert np.array_equal(view.decoded, z[1000:].argmax(axis=1))
        assert np.array_equal(view.calibrated_decoded, view.calibrated_probabilities.argmax(axis=1))
        assert (view.calibrated_decoded != view.decoded).any()  # the class bias moves some predictions
        np.testing.assert_allclose(view.calibrated_probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        assert adaptive_ece(view.calibrated_probabilities, y[1000:]) < adaptive_ece(view.probabilities, y[1000:])


    def test_a_temperature_view_keeps_calibrated_decoded_unset():
        z, y = _data(500, seed=2)
        view = (
            fit_temperature(z, y, labels=LABELS, model_id="m", **SPLITS).require().transform(z, model_id="m", labels=LABELS)
        )
        assert view.calibrated_decoded is None and isinstance(view.temperature, float)


    @pytest.mark.parametrize("kind", ["vector", "matrix"])
    def test_the_calibrator_round_trips_exactly(kind, tmp_path):
        z, y = _data(800, seed=3)
        calibrator = _fit(kind, z, y, train_split_id="train").require()
        state = calibrator.state()
        assert state["format"] == "nnx.calibration/1" and state["kind"] == f"{kind}_scaling"
        assert state["split"] == {"calibration": "calib", "train": "train", "test": "test", "disjointness": "unverified"}
        assert state["fit"]["config"]["method"] == f"{kind}_scaling"
        path = tmp_path / "scaling.json"
        calibrator.save(path)
        loaded = ScalingCalibrator.load(path)
        assert loaded == calibrator and loaded.id == calibrator.id
        before = calibrator.transform(z, model_id="m", labels=LABELS).calibrated_probabilities
        after = loaded.transform(z, model_id="m", labels=LABELS).calibrated_probabilities
        assert np.array_equal(before, after)
        with pytest.raises(CalibrationError, match="unsupported calibrator kind 'vector_scaling'|'matrix_scaling'"):
            TemperatureCalibrator.from_state(state)
        temperature_state = fit_temperature(z, y, labels=LABELS, model_id="m", **SPLITS).require().state()
        with pytest.raises(CalibrationError, match="unsupported scaling calibrator kind 'temperature'"):
            ScalingCalibrator.from_state(temperature_state)


    def test_a_separable_split_fails_without_l2_and_fits_with_it():
        rng = np.random.default_rng(4)
        y = rng.integers(0, len(LABELS), size=300)
        z = rng.normal(size=(300, len(LABELS)))
        z[np.arange(300), y] += 6.0  # every row's top logit is its target
        failed = _fit("vector", z, y)
        assert not failed.ok and "separable" in failed.reason
        with pytest.raises(
            CalibrationFitError, match="vector scaling calibration failed: the calibration split is separable"
        ):
            failed.require()
        assert _fit("vector", z, y, l2=1e-2).ok


    def test_a_fit_that_does_not_converge_fails():
        z, y = _data(500, seed=5)
        fit = _fit("matrix", z, y, max_iterations=1)
        assert not fit.ok and "did not converge" in fit.reason


    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"test_split_id": None}, "fit_vector_scaling needs test_split_id"),
            ({"split_id": "test"}, "split_id"),
            ({"l2": -1.0}, "l2"),
            ({"gradient_tolerance": 0.0}, "gradient_tolerance"),
            ({"max_iterations": 0}, "max_iterations"),
        ],
    )
    def test_fit_refusals(kwargs, match):
        z, y = _data(50, seed=6)
        options = {"labels": LABELS, "model_id": "m", **SPLITS, **kwargs}
        with pytest.raises(CalibrationError, match=match):
            fit_vector_scaling(z, y, **options)


    def test_construction_refuses_malformed_parameters():
        base = {"labels": ("a", "b"), "model_id": "m", "split_id": "c"}
        with pytest.raises(CalibrationError, match="scaling kind must be one of"):
            ScalingCalibrator(kind="diagonal", weights=(1.0, 1.0), bias=(0.0, 0.0), **base)
        with pytest.raises(CalibrationError, match=r"matrix scaling weights must be finite numbers of shape \(2, 2\)"):
            ScalingCalibrator(kind="matrix", weights=(1.0, 1.0), bias=(0.0, 0.0), **base)
        with pytest.raises(CalibrationError, match="scaling bias"):
            ScalingCalibrator(kind="vector", weights=(1.0, 1.0), bias=(0.0, float("nan")), **base)


    def test_transform_refuses_another_model_or_class_count():
        z, y = _data(400, seed=7)
        calibrator = _fit("vector", z, y).require()
        with pytest.raises(CalibrationMismatchError, match="model id 'other' differs"):
            calibrator.transform(z, model_id="other", labels=LABELS)
        with pytest.raises(CalibrationMismatchError, match="a scaling fitted for one class count"):
            calibrator.transform(z[:, :5], model_id="m", labels=LABELS[:5])


    def test_abstention_reads_the_calibrated_argmax_of_a_scaled_view():
        z, y = _data(2000, seed=8)
        calibrator = _fit("vector", z[:600], y[:600]).require()
        tune = calibrator.transform(z[600:1300], model_id="m", labels=LABELS, sample_ids=np.arange(600, 1300))
        selection = select_threshold(
            tune,
            y[600:1300],
            kind="max_probability",
            risk_ceiling=0.3,
            split_id="val",
            test_split_id="test",
            input_field="calibrated_probabilities",
        )
        policy = selection.require()
        test = calibrator.transform(z[1300:], model_id="m", labels=LABELS, sample_ids=np.arange(1300, 2000))
        result = policy.apply(test)
        assert np.array_equal(result.prediction, test.calibrated_decoded)
        raw = AbstentionPolicy(kind="max_probability", threshold=0.0, labels=LABELS, model_id="m", tuning_split_id="val")
        assert np.array_equal(raw.apply(test, input_field="probabilities").prediction, test.decoded)


    def test_adaptive_ece_uses_equal_mass_bins():
        p = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
        y = np.array([0, 1, 0, 1])
        # Sorted by confidence: 0.6 (right), 0.7 (right) | 0.8 (wrong), 0.9 (right).
        expected = (2 * abs(1.0 - 0.65) + 2 * abs(0.5 - 0.85)) / 4
        assert adaptive_ece(p, y, n_bins=2) == pytest.approx(expected, rel=0, abs=1e-15)
        assert adaptive_ece(p, y, n_bins=4) == pytest.approx((0.4 + 0.3 + 0.8 + 0.1) / 4, rel=0, abs=1e-15)
        assert adaptive_ece(np.zeros((0, 2)), np.zeros(0, dtype=np.int64)) is None
        with pytest.raises(CalibrationError, match="n_bins"):
            adaptive_ece(p, y, n_bins=0)
    ```

11. `scripts/docs/api_reference_catalog.txt`, §2.20: after `@api nnx.calibration.CalibrationMismatchError` (L463) add, each separated by a blank line: `@api nnx.calibration.fit_vector_scaling`, `@api nnx.calibration.fit_matrix_scaling`, `@api nnx.calibration.ScalingFit`, `@api nnx.calibration.ScalingCalibrator`, `@api nnx.calibration.adaptive_ece`. Regenerate: `uv run python -m scripts.docs.build_api_reference`.

12. `docs/concepts.md` §18:
    - intro (L2512-L2513): `split and serves `softmax(logits / T)`. The argmax never changes, only the` / `confidence.` becomes `split and serves `softmax(logits / T)`. The argmax never changes, only the` / `confidence. Vector and matrix scaling fit more parameters and can change it.` (the sentence that follows is unchanged);
    - after the **Fit failure.** bullet (ends L2550) add:

      ```text
      - **Vector and matrix scaling.** `fit_vector_scaling` fits
        `softmax(logits * w + b)` (`2C` parameters) and `fit_matrix_scaling`
        `softmax(logits @ W.T + b)` (`C^2 + C`), by L-BFGS in float64 from the
        identity map, with the splits, labels and refusals of
        `fit_temperature`. Both return a `ScalingFit`; `require()` gives a
        `ScalingCalibrator`. `l2=` penalizes `|W - I|^2 + |b|^2`. With `l2=0`, a
        split the fitted map classifies perfectly has no finite optimum and the
        fit fails. Matrix scaling overfits small splits: pass `l2 > 0` there.
        Unlike a temperature, both maps can change the argmax: `transform` sets
        `calibrated_decoded` (and `temperature=None`), and `nnx.abstention`
        reads the calibrated argmax for the `"calibrated_probabilities"` view. A
        scaling calibrator has no `report()`; score its
        `calibrated_probabilities` with the metrics below.
      ```

    - **Calibrated output** (L2572): `- `calibrated_probabilities` and `decoded` (the raw argmax);` becomes `- `calibrated_probabilities`, `decoded` (the raw argmax) and, for vector and` / `  matrix scaling, `calibrated_decoded` (the calibrated argmax);`;
    - **Metrics** (L2578): `The module provides four metrics:` becomes `five metrics:`, and after the `expected_calibration_error` item add:

      ```text
          - `adaptive_ece(probabilities, targets, n_bins=15)`: the ECE over
            equal-mass bins. Rows are sorted by confidence and split into
            `n_bins` groups whose sizes differ by at most one, so no bin is
            nearly empty when confidences cluster near 1.
      ```

    - **Serialization** (L2595-L2600): append `Vector and matrix calibrators are` / `  `"vector_scaling"` / `"matrix_scaling"` states of the same format; each` / `  class loads only its own kinds.`;
    - **Scope** — FEAT-201's text:

      ```text
      - **Scope.** Categorical temperature scaling only. Vector / matrix
        scaling, provider-confidence calibration and online adaptation are out
        of scope. For a coverage guarantee, fit conformal prediction sets on a
        calibrated view (§30).
      ```

      becomes:

      ```text
      - **Scope.** Categorical temperature, vector and matrix scaling.
        Provider-confidence calibration, class-wise ECE and online adaptation
        are out of scope. For a coverage guarantee, fit conformal prediction
        sets on a calibrated view (§30).
      ```

13. `docs/capabilities.md` **Calibration.** bullet (L229-L231): after `after.` add ` `fit_vector_scaling` and `fit_matrix_scaling` fit a per-class scale and bias or a full matrix, and `adaptive_ece` scores equal-mass bins.`

14. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

    ```text
    - **Vector and matrix scaling, and adaptive ECE (`nnx.calibration`).** `fit_vector_scaling` and `fit_matrix_scaling` fit `softmax(logits * w + b)` and `softmax(logits @ W.T + b)` on a calibration split (NumPy L-BFGS, optional `l2` toward the identity) and return a `ScalingFit` / `ScalingCalibrator` with the temperature calibrator's identity, split and JSON conventions (`kind: "vector_scaling"` / `"matrix_scaling"`). Their `transform` can change the argmax: `CalibratedPrediction` gains `calibrated_decoded`, its `temperature` is `None` for these calibrators, and abstention reads the calibrated argmax for the calibrated view. `adaptive_ece` is the ECE over equal-mass confidence bins.
    ```

**Worker setup.** Branch from `develop` after FEAT-201 has merged (this ticket edits FEAT-201's §18 scope text). `uv sync --frozen --all-extras` installs torch and every extra the tests need; the new code needs only NumPy.

## Acceptance criteria

- [ ] `tests/test_calibration_scaling.py` (18 tests) passes: both fits converge and nest (matrix NLL <= vector NLL <= temperature NLL + 1e-9), the calibrated argmax is reported and differs from the raw one on biased data, temperature views keep `calibrated_decoded=None`, exact JSON round trips and cross-kind load refusals, the separable failure and its `l2` fix, the non-convergence failure, 5 fit refusals, 3 construction refusals, 2 identity refusals, abstention reading the calibrated argmax, and hand-computed adaptive ECE values. Check: `uv run pytest tests/test_calibration_scaling.py -q`
- [ ] Written first: the new file fails on `develop` before the change (collection error on the new imports). Check: `uv run pytest tests/test_calibration_scaling.py -q`
- [ ] The calibration and abstention suites pass unchanged, including the import-isolation test (`nnx.calibration` still imports only NumPy, the standard library and the same five internal modules). Check: `uv run pytest tests/test_calibration.py tests/test_abstention.py -q`
- [ ] The new names are exported. Check: `uv run pytest tests/test_public_api_exports.py -q -k calibration`
- [ ] Conformal sets on a calibrated view still pass (FEAT-201). Check: `uv run pytest tests/test_conformal.py -q`
- [ ] `docs/concepts.md` §18 documents the new maps and metric. Check: `grep -c "Vector and matrix scaling.\*\*\|adaptive_ece(probabilities, targets, n_bins=15)" docs/concepts.md` prints 2
- [ ] `docs/api.md` is current and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Vector and matrix scaling, and adaptive ECE" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [calibration.py L1-L37](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L1-L37) | module docstring: temperature only, "the argmax never changes", NumPy-only imports |
| [calibration.py L376-L385](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L376-L385) | `expected_calibration_error` over equal-width bins |
| [calibration.py L451-L488](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L451-L488) | `CalibratedPrediction`: `decoded` documented as never changed; `temperature: float` |
| [calibration.py L554-L713](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L554-L713) | `TemperatureCalibrator`, `_identity`, `transform`, `_checked_logits` |
| [calibration.py L801-L852](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L801-L852) | `state` / `from_state`: refuses any kind but `"temperature"` |
| [calibration.py L873-L902](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L873-L902) | `CalibrationFit` |
| [calibration.py L905-L1030](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L905-L1030) | `fit_temperature`: refusals and failed fits to mirror |
| [abstention.py L319-L417](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L319-L417) | `_declared` reads `source.decoded` (L354) |
| [abstention.py L466-L476](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L466-L476) | `_read` checks the decoded class against the view |
| [abstention.py L1111-L1138](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1111-L1138) | `_view` reads `source.decoded` (L1124) |
| [test_calibration.py L571-L606](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_calibration.py#L571-L606) | import-isolation test the module must keep passing |
| [test_public_api_exports.py L185-L208](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L185-L208) | calibration export list |
| [concepts.md L2508-L2609](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L2508-L2609) | §18 |
| [libraries_specialized_infra.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) | opportunity 7; netcal row "Replicate vector/matrix scaling, adaptive ECE" |
| #217, #218, #890, #1004 | calibration scope; abstention's decoded rule; §18 docs fix (#1176); required `test_split_id` |

## Scope

**In:** `fit_vector_scaling`, `fit_matrix_scaling`, `ScalingFit`, `ScalingCalibrator`, `adaptive_ece`, `CalibratedPrediction.calibrated_decoded`, the abstention view fix, the `_BoundCalibrator` move, docs, tests, CHANGELOG.

**Out:**
- `ScalingCalibrator.report()` and a before/after `CalibrationReport` for scaling (the report type is built around one temperature): not planned;
- class-wise ECE (named in the roadmap note): not planned;
- Dirichlet calibration (Kull et al.'s full method on log-probabilities) and ODIR's exact penalty: not planned;
- a loader that dispatches on `kind` across both calibrator classes: not planned; each class loads its own kinds.

## Dependencies

**Blocked by:** FEAT-201 (this ticket edits the §18 scope line FEAT-201 rewrites; no code dependency).
**Blocks:** none.
**Related:** #217, #218, #890, #1004, FEAT-060 (#909) (edits other functions of `src/nnx/abstention.py`; no order between the two).
