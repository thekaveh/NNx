---
id: FEAT-201
title: "[FEAT-201] Add split-conformal prediction sets with a JSON artifact"
labels: ["enhancement", "area: evaluation", "area: decisions", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GB §7 P-CONFORMAL (core)", "GB code/gen_b/15_conformal.py", "LS opportunity 4"]
depends_on: []
related_issues: [217, 218, 890, 1004]
status: READY
---

**Category:** Evaluation · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-201: NNx can calibrate probabilities (`nnx.calibration`) and abstain on low scores (`nnx.abstention`), but nothing in it promises how often the true label is kept. Add `nnx.conformal`: `fit_conformal_sets` fits a split-conformal threshold (LAC or APS score) on a held-out split and returns a `ConformalSets` JSON artifact (`nnx.conformal/1`) that follows `nnx.calibration`'s digest and split conventions; `ConformalSets.predict` turns new probabilities into `PredictionSets`. The threshold is the exact finite-sample order statistic `k = ceil((n + 1)(1 - alpha))`, one rank lower than the one the roadmap study's script used.

## Context

**What happens today.** NNx has no conformal code. The calibration guide puts it out of scope (`docs/concepts.md` §18, L2601-L2603):

```text
- **Scope.** Categorical temperature scaling only. Conformal guarantees,
  vector / matrix scaling, provider-confidence calibration and online
  adaptation are out of scope.
```

and the abstention threshold is explicitly unguaranteed (`src/nnx/abstention.py`, `select_threshold` docstring):

```python
    temperature was fitted. The ceiling is empirical — met on this split, not
    guaranteed.
```

**Why it matters.** A prediction set with a coverage guarantee is the standard way to say "the answer is one of these labels, and that is true for 90% of rows" without trusting the model's probabilities. The roadmap study ([report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), P-CONFORMAL; [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) §7 method 15; [libraries_specialized_infra.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) opportunity 4) built it by hand on top of NNx in [`15_conformal.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.py). On a 6-class NNx classifier with 1200 conformal rows and `alpha = 0.1` ([`15_conformal.out`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out)):
- LAC: `qhat = 0.7787`, test coverage 0.901, mean set size 1.23;
- APS: `qhat = 0.8650`, test coverage 0.893, mean set size 1.58;
- fitting LAC, APS and RAPS together took 0.47 ms. Cost is not a concern.

The script hand-rolled the artifact (570 bytes of JSON with no digest) and the split ids. This ticket makes both first-class.

**The study's threshold is one rank too high.** The script computes (L61-L63):

```python
def conformal_quantile(scores, alpha):                     # ceil((n+1)(1-alpha))/n "higher" quantile (core)
    n = len(scores); level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else np.quantile(scores, level, method="higher")
```

`np.quantile(..., q, method="higher")` returns the sorted score at index `ceil(q * (n - 1))`. With `q = k / n` and `k < n`, that index is `k`, which is the **(k + 1)-th** smallest score, not the k-th (n = 99, alpha = 0.1: k = 90, the script picks rank 91; n = 1000: 901 vs 902). This explains its validity line, `mean coverage=0.9013 sd=0.0106; theory [0.9000, 0.9008]`: rank 1082 of 1200 gives 1082/1201 = 0.9009 in expectation, above the band. Measured for this ticket on a 3000-row Dirichlet pool, 300 re-splits of 1000 conformal rows: the script's quantile gave mean coverage 0.9009, the exact rank 0.8999, theory `k / (n + 1)` = 0.9001. This ticket uses the exact rank and tests it.

**History.**
- #217 (FEAT-007, fitted calibration) left conformal out: "Out: conformal guarantees, provider-confidence calibration, online adaptation, and fitting on the final test set." This ticket adds it as its own module.
- #218 (FEAT-008, abstention) put "guaranteed error rates" out and wrote "The ceiling is empirical." This ticket does not change abstention; FEAT-202 and FEAT-203 do.
- #1004 made `test_split_id` required on `fit_temperature` and `select_threshold`. `fit_conformal_sets` follows it from the start: `test_split_id` is a required keyword and `None` is refused.
- #890 (FIX-133): #1176 rewrote §18's **Split separation** bullet (now L2526-L2539, with a `test_split_id` paragraph) and §19's **Threshold selection** bullet (now L2697-L2704) on develop at `a237f15`. This ticket edits neither: it changes only §18's **Scope** bullet (L2601-L2603) and adds a new section.

**Background for the worker.**
- **Split conformal prediction** (Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005; Lei et al., "Distribution-Free Predictive Inference for Regression", 2018, arXiv 1604.04173; tutorial: Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", 2021, arXiv 2107.07511). A *score* `s(x, y)` says how badly label `y` fits row `x`. Compute the true label's score on `n` held-out calibration rows, take a threshold `qhat` from them, and predict the set `C(x) = {y : s(x, y) <= qhat}`. If the calibration rows and a new row are *exchangeable* (their joint distribution does not change when they are reordered, e.g. i.i.d. draws), then `P(y_true in C(x)) >= 1 - alpha`. The probability is *marginal*: over the new row and the calibration draw together, not per class and not for one fixed calibration split.
- **The exact finite-sample threshold.** With `k = ceil((n + 1)(1 - alpha))`, `qhat` is the k-th smallest of the `n` calibration scores. Then coverage is at least `k / (n + 1) >= 1 - alpha`, and, when the scores have no ties, exactly `k / (n + 1) < 1 - alpha + 1 / (n + 1)`. When `k > n` the threshold would be `+inf` (every label in every set); `fit_conformal_sets` refuses that case, which happens when `n < ceil((1 - alpha) / alpha)` (`alpha = 0.1` needs 9 rows). `alpha` is read as the decimal it prints as (`Fraction(repr(alpha))`): in binary, `1 - 0.3` is slightly above 0.7, which would give `k = 8` instead of 7 for `n = 9`.
- **LAC score** (Sadinle, Lei & Wasserman, "Least Ambiguous Set-Valued Classifiers with Bounded Error Levels", JASA 2019, arXiv 1609.00451): `s(x, y) = 1 - p_y(x)`. It gives the smallest sets on average, but they adapt little to how hard a row is.
- **APS score** (Romano, Sesia & Candès, "Classification with Valid and Adaptive Coverage", NeurIPS 2020, arXiv 2006.02544): sort the labels by descending probability; the score of `y` is the total probability of the labels ranked strictly above `y`, plus `u * p_y` with `u ~ U[0, 1)`. Sets grow on uncertain rows and shrink on confident ones. Without `u` the coverage overshoots; the uniform draw makes it exact. Sets are always prefixes of the descending order, and can be empty.
- **Licence.** TorchCP, the reference PyTorch library, is LGPL. Do not copy or port its code. Every formula here comes from the papers above.
- **SplitMix64** (Steele, Lea & Flood, "Fast Splittable Pseudorandom Number Generators", OOPSLA 2014; constants from Vigna's public-domain `splitmix64.c`): a 64-bit integer hash. APS needs one `u` per row. Drawing it from a hash of `(seed, sample id)` instead of a stateful generator means a row gets the same set in any batch, any order and any chunking.
- `JsonArtifact` (`src/nnx/_artifacts.py` L172): base class of NNx's JSON artifacts. A subclass defines `state()` (a primitive dict); the base gives `_digest` (`"sha256:<hex>"` of the canonical JSON of the state), `to_json()`, `save(path)` (atomic) and `__eq__` / `__hash__` on the digest. `TemperatureCalibrator` and `AbstentionPolicy` are built on it.
- `check_keys(mapping, required=..., optional=..., what=..., error=...)` (`_artifacts.py` L125): refuses missing and unknown keys of a loaded state. `parse_json` and `read_text` read JSON text and files with the module's error type; `MAX_JSON_DEPTH` (`_json_depth.py`) bounds nesting.
- `checked(require_count | require_finite_real, value, name, owner=..., error=..., ...)` and `required_id(value, what, error=...)` (`_validation.py`): NNx's shared validators. They raise the given error type with a message naming the argument.
- `class_labels(labels, error=..., minimum=2)` and `class_targets(targets, n, n_classes, error=...)` (`_probability.py`): validate a label tuple, and integer targets of length `n` in `[0, n_classes)`.
- `abstention._declared(...)` and `abstention._read(declared, copy=True)` (`abstention.py` L319-L417, L466-L476): the one place that reads every probability source NNx has. A `CalibratedPrediction` (with `input_field=` choosing its raw `"probabilities"` or `"calibrated_probabilities"` view), a categorical `PredictionResult` (probabilities recomputed in float64 from its logits), or bare `(N, C)` arrays with `labels=` and `model_id=`. It returns the labels, model id, field, calibrator id, sample ids and the prediction's own `decoded` classes (`None` for arrays), and raises `AbstentionSchemaError` for another schema and `AbstentionError` for malformed input. `nnx.conformal` reuses it so a conformal set and an abstention policy read the same numbers from the same source.
- **Split conventions** (`calibration.py` `_check_splits` L144-L152, `_split_record` L155-L161): the fitted split `split_id` must differ from `train_split_id` and `test_split_id`; the two may not be equal; the state records `{"calibration", "train", "test", "disjointness": "unverified"}` because the ids are declared, not checked against sample ids.
- `CalibratedPrediction.calibration_split_id`: the split its temperature was fitted on. A conformal threshold fitted on that same split would reuse rows the calibrator already fitted, which breaks exchangeability; `abstention._check_not_calibration_split` (L233-L243) refuses the same for threshold tuning.

**Proposal.**

1. Create `src/nnx/conformal.py` with exactly this content. It is NumPy and standard library only at module level. It imports `nnx.abstention` and `nnx.calibration` inside functions because FEAT-202 makes `nnx.abstention` import `nnx.conformal`; a module-level import here would create a cycle.

   ```python
   """Split-conformal prediction sets for categorical probabilities.

   :func:`fit_conformal_sets` reads the probabilities of a held-out conformal
   calibration split and returns a :class:`ConformalSets` artifact: a score
   (``"lac"`` or ``"aps"``), a miscoverage level ``alpha`` and the threshold
   ``qhat``. :meth:`ConformalSets.predict` turns new probabilities into
   :class:`PredictionSets`: for each row, every label whose score is at most
   ``qhat``. When the calibration rows and the new rows are exchangeable, a
   set holds the true label with probability at least ``1 - alpha``, averaged
   over calibration draws.

   ``qhat`` is the ``k``-th smallest calibration score, ``k = ceil((n + 1)(1 -
   alpha))``, computed exactly (``alpha`` is read as the decimal it prints
   as). The expected coverage is ``k / (n + 1)``, which lies in ``[1 - alpha,
   1 - alpha + 1 / (n + 1))`` for continuous scores. A split with fewer than
   ``ceil((1 - alpha) / alpha)`` rows cannot reach the level and is refused.

   Inputs follow :mod:`nnx.abstention`: a ``CalibratedPrediction`` (pick its
   view with ``input_field=``), a categorical ``PredictionResult`` (scored in
   float64 from its logits) or bare ``(N, C)`` probabilities with ``labels=``
   and ``model_id=``. The artifact records the split ids as
   :mod:`nnx.calibration` does: ``split_id`` (the conformal calibration
   split) and ``test_split_id`` are required and must differ, and their
   disjointness is recorded as unverified.

   NumPy only: importing this module imports no torch.
   """

   from __future__ import annotations

   import math
   import os
   from collections.abc import Mapping, Sequence
   from dataclasses import dataclass
   from fractions import Fraction
   from typing import Any, Optional, Union

   import numpy as np

   from ._artifacts import JsonArtifact, check_keys, parse_json, read_text
   from ._json_depth import MAX_JSON_DEPTH
   from ._probability import class_labels, class_targets
   from ._validation import checked, require_count, require_finite_real, required_id

   __all__ = [
       "FORMAT",
       "SCORES",
       "ConformalError",
       "ConformalMismatchError",
       "ConformalSets",
       "PredictionSets",
       "conformal_rank",
       "fit_conformal_sets",
   ]

   FORMAT = "nnx.conformal/1"
   """Format version of a serialized :class:`ConformalSets` (part of its digest)."""

   SCORES = ("lac", "aps")
   """The nonconformity scores: ``"lac"`` (Sadinle et al. 2019) and ``"aps"`` (Romano et al. 2020)."""

   _GOLDEN = np.uint64(0x9E3779B97F4A7C15)
   _MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
   _MIX_2 = np.uint64(0x94D049BB133111EB)


   class ConformalError(ValueError):
       """Conformal inputs, configuration or a serialized state that cannot be used as declared."""


   class ConformalMismatchError(ConformalError):
       """Probabilities whose labels, model, field or calibrator differ from the artifact's."""


   # --- validation ----------------------------------------------------------------------------------


   def _id(value: Any, what: str) -> str:
       return required_id(value, what, error=ConformalError)


   def _optional_id(value: Any, what: str) -> Optional[str]:
       return None if value is None else _id(value, what)


   def _alpha(value: Any) -> float:
       return checked(
           require_finite_real,
           value,
           "alpha",
           owner="nnx.conformal",
           error=ConformalError,
           minimum=0.0,
           maximum=1.0,
           exclusive_min=True,
           exclusive_max=True,
       )


   def _score(value: Any) -> str:
       if value not in SCORES:
           raise ConformalError(f"score must be one of {SCORES}, got {value!r}")
       return value


   def _check_splits(split_id: str, train_split_id: Optional[str], test_split_id: Optional[str]) -> None:
       for name, other in (("train_split_id", train_split_id), ("test_split_id", test_split_id)):
           if other is not None and other == split_id:
               raise ConformalError(
                   f"the conformal split_id {split_id!r} must differ from {name}: a threshold fitted on the "
                   "training or test split gives no coverage guarantee there"
               )
       if train_split_id is not None and train_split_id == test_split_id:
           raise ConformalError(f"train_split_id and test_split_id must differ, both are {train_split_id!r}")


   def conformal_rank(n: int, alpha: float) -> int:
       """The rank ``k = ceil((n + 1)(1 - alpha))`` of the conformal threshold among ``n`` calibration scores."""
       count = checked(require_count, n, "n", owner="nnx.conformal", error=ConformalError, minimum=0)
       level = Fraction(repr(_alpha(alpha)))  # the decimal alpha prints as: 0.1 is 1/10, not its binary value
       rank = math.ceil((count + 1) * (1 - level))
       if rank > count:
           needed = math.ceil((1 - level) / level)
           raise ConformalError(
               f"alpha={float(level)!r} needs at least {needed} calibration rows, got {count}: the rank "
               f"ceil((n + 1)(1 - alpha)) = {rank} exceeds n"
           )
       return rank


   # --- scores --------------------------------------------------------------------------------------


   def _uniforms(seed: int, ids: np.ndarray) -> np.ndarray:
       """One U[0, 1) draw per row from ``(seed, sample id)`` (SplitMix64), so a
       row's draw never depends on the batch it arrives in."""
       with np.errstate(over="ignore"):
           z = ids.astype(np.uint64) + np.uint64(seed) * _GOLDEN + _GOLDEN
           z = (z ^ (z >> np.uint64(30))) * _MIX_1
           z = (z ^ (z >> np.uint64(27))) * _MIX_2
           z = z ^ (z >> np.uint64(31))
       return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


   def _candidate_scores(p: np.ndarray, score: str, u: np.ndarray) -> np.ndarray:
       """``(N, C)`` scores of every candidate label.

       LAC: ``1 - p_y``. APS (randomized): the probability of the labels ranked
       strictly above ``y`` (descending probability, ties in label order) plus
       ``u * p_y``."""
       if score == "lac":
           return 1.0 - p
       order = np.argsort(-p, axis=1, kind="stable")
       ranked = np.take_along_axis(p, order, axis=1)
       above = np.cumsum(ranked, axis=1) - ranked  # mass strictly above each rank
       above = np.maximum(above, 0.0)
       ranked_scores = above + u[:, None] * ranked
       out = np.empty_like(p)
       np.put_along_axis(out, order, ranked_scores, axis=1)
       return out


   # --- inputs --------------------------------------------------------------------------------------


   @dataclass(frozen=True)
   class _Input:
       probabilities: np.ndarray  # (N, C) float64, fresh
       sample_ids: np.ndarray
       decoded: np.ndarray
       labels: tuple[str, ...]
       model_id: str
       input_field: str
       calibrator_id: Optional[str]


   def _read_input(
       source: Any,
       *,
       labels: Any,
       model_id: Any,
       sample_ids: Any,
       input_field: Any,
       calibrator_id: Any,
       default_field: Optional[str],
   ) -> _Input:
       """Read ``source`` with :mod:`nnx.abstention`'s rules, raising :class:`ConformalError`."""
       from .abstention import AbstentionError, AbstentionSchemaError, _declared, _read

       try:
           declared = _declared(
               source,
               labels=labels,
               model_id=model_id,
               sample_ids=sample_ids,
               input_field=input_field,
               calibrator_id=calibrator_id,
               default_field=default_field,
           )
           p, ids, decoded = _read(declared, copy=True)
       except AbstentionSchemaError as exc:
           raise ConformalMismatchError(str(exc)) from exc
       except AbstentionError as exc:
           raise ConformalError(str(exc)) from exc
       if decoded is None:
           decoded = p.argmax(axis=1).astype(np.int64) if p.shape[0] else np.zeros(0, dtype=np.int64)
       return _Input(p, ids, decoded, declared.labels, declared.model_id, declared.input_field, declared.calibrator_id)


   # --- the artifact --------------------------------------------------------------------------------


   @dataclass(frozen=True, eq=False)
   class ConformalSets(JsonArtifact):
       """A fitted split-conformal set predictor bound to its labels, model and splits.

       Build one with :func:`fit_conformal_sets`; reload one with :meth:`load`
       / :meth:`from_state`. Equality, hashing and :attr:`id` follow the
       canonical state.
       """

       score: str
       alpha: float
       qhat: float
       labels: tuple[str, ...]
       model_id: str
       split_id: str
       test_split_id: str
       n_calibration: int
       rank: int
       input_field: str = "probabilities"
       calibrator_id: Optional[str] = None
       train_split_id: Optional[str] = None
       seed: int = 0

       def __post_init__(self) -> None:
           from .abstention import AbstentionError, _calibrator, _field

           object.__setattr__(self, "score", _score(self.score))
           object.__setattr__(self, "alpha", _alpha(self.alpha))
           qhat = checked(require_finite_real, self.qhat, "qhat", owner="ConformalSets", error=ConformalError)
           object.__setattr__(self, "qhat", qhat + 0.0)
           object.__setattr__(self, "labels", class_labels(self.labels, error=ConformalError, minimum=2))
           object.__setattr__(self, "model_id", _id(self.model_id, "model_id"))
           object.__setattr__(self, "split_id", _id(self.split_id, "split_id"))
           object.__setattr__(self, "test_split_id", _id(self.test_split_id, "test_split_id"))
           object.__setattr__(self, "train_split_id", _optional_id(self.train_split_id, "train_split_id"))
           _check_splits(self.split_id, self.train_split_id, self.test_split_id)
           try:
               object.__setattr__(self, "input_field", _field(self.input_field))
               object.__setattr__(self, "calibrator_id", _calibrator(self.input_field, self.calibrator_id))
           except AbstentionError as exc:
               raise ConformalError(str(exc)) from exc
           n = checked(require_count, self.n_calibration, "n_calibration", owner="ConformalSets", error=ConformalError)
           object.__setattr__(self, "n_calibration", n)
           if conformal_rank(n, self.alpha) != self.rank:
               raise ConformalError(
                   f"rank {self.rank!r} contradicts n_calibration={n} and alpha={self.alpha!r} "
                   f"(ceil((n + 1)(1 - alpha)) = {conformal_rank(n, self.alpha)})"
               )
           seed = checked(require_count, self.seed, "seed", owner="ConformalSets", error=ConformalError, minimum=0)
           if seed >= 2**64:
               raise ConformalError(f"seed must be below 2**64, got {seed}")
           object.__setattr__(self, "seed", seed)

       @property
       def id(self) -> str:
           """The artifact id: ``sha256:<hex>`` of the canonical state."""
           return self._digest

       @property
       def expected_coverage(self) -> float:
           """``rank / (n_calibration + 1)``: the coverage guaranteed on average over calibration draws."""
           return self.rank / (self.n_calibration + 1)

       def predict(
           self,
           source: Any,
           *,
           labels: Optional[Sequence[str]] = None,
           model_id: Optional[str] = None,
           sample_ids: Any = None,
           input_field: Optional[str] = None,
           calibrator_id: Optional[str] = None,
       ) -> PredictionSets:
           """The conformal set of every row of ``source``: each label whose score is at most ``qhat``."""
           data = _read_input(
               source,
               labels=labels,
               model_id=model_id,
               sample_ids=sample_ids,
               input_field=input_field,
               calibrator_id=calibrator_id,
               default_field=self.input_field,
           )
           mismatches = [
               f"{name} {got!r} differs from the artifact's {want!r}"
               for name, got, want in (
                   ("labels", list(data.labels), list(self.labels)),
                   ("model_id", data.model_id, self.model_id),
                   ("input_field", data.input_field, self.input_field),
                   ("calibrator_id", data.calibrator_id, self.calibrator_id),
               )
               if got != want
           ]
           if mismatches:
               raise ConformalMismatchError("incompatible schema: " + "; ".join(mismatches))
           u = _uniforms(self.seed, data.sample_ids)
           sets = _candidate_scores(data.probabilities, self.score, u) <= self.qhat
           for array in (sets, data.probabilities, data.sample_ids, data.decoded):
               array.setflags(write=False)
           return PredictionSets(
               sets=sets,
               probabilities=data.probabilities,
               decoded=data.decoded,
               sample_ids=data.sample_ids,
               labels=self.labels,
               model_id=self.model_id,
               input_field=self.input_field,
               calibrator_id=self.calibrator_id,
               conformal_id=self.id,
           )

       # --- serialization ----------------------------------------------------------------------

       def state(self) -> dict[str, Any]:
           return {
               "format": FORMAT,
               "kind": "classification_sets",
               "score": self.score,
               "alpha": self.alpha,
               "qhat": self.qhat,
               "labels": list(self.labels),
               "model_id": self.model_id,
               "input_field": self.input_field,
               "calibrator_id": self.calibrator_id,
               "seed": self.seed,
               "split": {
                   "calibration": self.split_id,
                   "train": self.train_split_id,
                   "test": self.test_split_id,
                   "disjointness": "unverified",
               },
               "fit": {"n_calibration": self.n_calibration, "rank": self.rank},
           }

       @staticmethod
       def from_state(state: Mapping[str, Any]) -> ConformalSets:
           """Rebuild from :meth:`state`, rejecting anything malformed with :class:`ConformalError`."""
           if not isinstance(state, Mapping):
               raise ConformalError(f"a conformal state is a mapping, got {type(state).__name__}")
           if state.get("format") != FORMAT:
               raise ConformalError(f"unsupported conformal format {state.get('format')!r}; expected {FORMAT!r}")
           if state.get("kind") != "classification_sets":
               raise ConformalError(f"unsupported conformal kind {state.get('kind')!r}")
           check_keys(
               state,
               required=(
                   "format",
                   "kind",
                   "score",
                   "alpha",
                   "qhat",
                   "labels",
                   "model_id",
                   "input_field",
                   "calibrator_id",
                   "seed",
                   "split",
                   "fit",
               ),
               what="conformal state",
               error=ConformalError,
           )
           split, fit = state["split"], state["fit"]
           if not isinstance(split, Mapping) or not isinstance(fit, Mapping):
               raise ConformalError("the conformal state's 'split' and 'fit' must be mappings")
           check_keys(
               split,
               required=("calibration", "test", "disjointness"),
               optional=("train",),
               what="split",
               error=ConformalError,
           )
           check_keys(fit, required=("n_calibration", "rank"), what="fit", error=ConformalError)
           if split["disjointness"] != "unverified":
               raise ConformalError(f"unsupported split disjointness {split['disjointness']!r}")
           return ConformalSets(
               score=state["score"],
               alpha=state["alpha"],
               qhat=state["qhat"],
               labels=state["labels"],
               model_id=state["model_id"],
               split_id=split["calibration"],
               test_split_id=split["test"],
               train_split_id=split.get("train"),
               n_calibration=fit["n_calibration"],
               rank=fit["rank"],
               input_field=state["input_field"],
               calibrator_id=state["calibrator_id"],
               seed=state["seed"],
           )

       @staticmethod
       def from_json(text: str) -> ConformalSets:
           return ConformalSets.from_state(parse_json(text, "conformal sets", ConformalError, max_depth=MAX_JSON_DEPTH))

       @staticmethod
       def load(path: Union[str, os.PathLike[str]]) -> ConformalSets:
           return ConformalSets.from_json(read_text(path, "conformal sets", ConformalError))


   # --- results -------------------------------------------------------------------------------------


   @dataclass(frozen=True, eq=False)
   class PredictionSets:
       """The conformal sets of ``N`` rows: ``sets[i, j]`` is True when label ``j`` is in row ``i``'s set.

       ``probabilities`` is the float64 field the sets were computed from,
       ``decoded`` the prediction's own class (the first class of maximal
       probability for bare arrays), and ``conformal_id`` the id of the
       :class:`ConformalSets` that made them. Every array is read-only.
       """

       sets: np.ndarray
       probabilities: np.ndarray
       decoded: np.ndarray
       sample_ids: np.ndarray
       labels: tuple[str, ...]
       model_id: str
       input_field: str
       calibrator_id: Optional[str]
       conformal_id: str

       @property
       def sizes(self) -> np.ndarray:
           """The number of labels in each row's set (int64)."""
           return self.sets.sum(axis=1, dtype=np.int64)

       def coverage(self, targets: Any) -> float:
           """The share of rows whose integer class target is in its set."""
           y = class_targets(targets, self.sets.shape[0], len(self.labels), error=ConformalError)
           if y.shape[0] == 0:
               raise ConformalError("coverage needs at least one row")
           return float(self.sets[np.arange(y.shape[0]), y].mean())


   # --- fitting -------------------------------------------------------------------------------------


   def fit_conformal_sets(
       source: Any,
       targets: Any,
       *,
       score: str,
       alpha: float,
       split_id: str,
       test_split_id: str,
       train_split_id: Optional[str] = None,
       labels: Optional[Sequence[str]] = None,
       model_id: Optional[str] = None,
       sample_ids: Any = None,
       input_field: Optional[str] = None,
       calibrator_id: Optional[str] = None,
       seed: int = 0,
   ) -> ConformalSets:
       """Fit split-conformal prediction sets on a held-out conformal calibration split."""
       method = _score(score)
       level = _alpha(alpha)
       calibration = _id(split_id, "split_id")
       if test_split_id is None:
           raise ConformalError(
               "test_split_id is required: name the held-out test split so the artifact records which split "
               "it must never be fitted on"
           )
       test = _id(test_split_id, "test_split_id")
       train = _optional_id(train_split_id, "train_split_id")
       _check_splits(calibration, train, test)
       from .calibration import CalibratedPrediction

       if isinstance(source, CalibratedPrediction) and source.calibration_split_id == calibration:
           raise ConformalError(
               f"the conformal split {calibration!r} is the split the calibrator was fitted on; fit the "
               "conformal sets on a separate split, or the calibration scores are not exchangeable with new ones"
           )
       seed_value = checked(require_count, seed, "seed", owner="nnx.conformal", error=ConformalError, minimum=0)
       data = _read_input(
           source,
           labels=labels,
           model_id=model_id,
           sample_ids=sample_ids,
           input_field=input_field,
           calibrator_id=calibrator_id,
           default_field=None,
       )
       n = data.probabilities.shape[0]
       rank = conformal_rank(n, level)
       y = class_targets(targets, n, len(data.labels), error=ConformalError)
       u = _uniforms(seed_value, data.sample_ids)
       true_scores = _candidate_scores(data.probabilities, method, u)[np.arange(n), y]
       qhat = float(np.partition(true_scores, rank - 1)[rank - 1])
       return ConformalSets(
           score=method,
           alpha=level,
           qhat=qhat,
           labels=data.labels,
           model_id=data.model_id,
           split_id=calibration,
           test_split_id=test,
           train_split_id=train,
           n_calibration=n,
           rank=rank,
           input_field=data.input_field,
           calibrator_id=data.calibrator_id,
           seed=seed_value,
       )
   ```

   Notes on the public API, for review against the code above:
   - `fit_conformal_sets(source, targets, *, score, alpha, split_id, test_split_id, train_split_id=None, labels=None, model_id=None, sample_ids=None, input_field=None, calibrator_id=None, seed=0) -> ConformalSets`. Refusals, all `ConformalError` unless stated: `score must be one of ('lac', 'aps'), got ...`; `alpha` outside the open interval (0, 1) (the `require_finite_real` message names `alpha`); `test_split_id is required: ...` for `None`; `the conformal split_id 'x' must differ from test_split_id: ...` (and `train_split_id`); `train_split_id and test_split_id must differ, both are ...`; `the conformal split 'x' is the split the calibrator was fitted on; ...`; a negative `seed`; `alpha=0.1 needs at least 9 calibration rows, got 8: ...`; malformed probabilities or targets (the `abstention` / `_probability` messages, re-raised as `ConformalError`); `ConformalMismatchError` for a schema problem such as `"calibrated_probabilities"` without a `calibrator_id`.
   - `ConformalSets.predict(source, *, labels=None, model_id=None, sample_ids=None, input_field=None, calibrator_id=None) -> PredictionSets`. Refuses with `ConformalMismatchError("incompatible schema: model_id 'other' differs from the artifact's 'm'")` (one clause per differing field, joined by `"; "`). With no `input_field=`, a `CalibratedPrediction` is read through the artifact's own field.
   - `ConformalSets.from_state` refuses another `format`, another `kind`, missing or unknown keys, `disjointness` other than `"unverified"`, and `rank 271 contradicts n_calibration=300 and alpha=0.2 (ceil((n + 1)(1 - alpha)) = 241)`.
   - `PredictionSets.coverage(targets)` refuses zero rows (`coverage needs at least one row`) and out-of-range targets (the `class_targets` message, which contains `out of range`).
   - The new module adds no config field to any params class and no run-id input, and uses no torch API.

2. `src/nnx/__init__.py`: add `conformal,` to the `from . import (...)` list directly after `components,` (L38), and add to `__all__` directly after `"abstention",` (L471):

   ```python
       # Split-conformal prediction sets (FEAT-201)
       "conformal",
   ```

3. `tests/test_public_api_exports.py`:
   - add `"conformal",` to the `facades` list of `test_specialized_public_facades_are_available_from_top_level` directly after `"compilation",`;
   - add after `test_abstention_api_is_public_and_complete`:

   ```python
   def test_conformal_api_is_public_and_complete():
       from nnx import conformal

       expected = {
           "fit_conformal_sets",
           "ConformalSets",
           "PredictionSets",
           "conformal_rank",
           "ConformalError",
           "ConformalMismatchError",
           "FORMAT",
           "SCORES",
       }
       assert set(conformal.__all__) == expected
       assert all(getattr(conformal, name, None) is not None for name in conformal.__all__)
   ```

4. New `tests/test_conformal.py` with exactly this content:

   ```python
   """Split-conformal prediction sets (FEAT-201)."""

   from __future__ import annotations

   import ast
   import json
   import math
   from pathlib import Path

   import numpy as np
   import pytest

   from nnx import conformal
   from nnx.calibration import fit_temperature
   from nnx.conformal import (
       ConformalError,
       ConformalMismatchError,
       ConformalSets,
       PredictionSets,
       conformal_rank,
       fit_conformal_sets,
   )

   LABELS = ("a", "b", "c", "d", "e")


   def _pool(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
       """Dirichlet probabilities and labels drawn from them (a calibrated model)."""
       rng = np.random.default_rng(seed)
       p = rng.dirichlet(np.full(len(LABELS), 0.6), size=n)
       y = np.array([rng.choice(len(LABELS), p=row) for row in p], dtype=np.int64)
       return p, y


   def _fit(p, y, **kwargs):
       options = {"score": "lac", "alpha": 0.1, "split_id": "conformal", "test_split_id": "test"}
       options.update(kwargs)
       return fit_conformal_sets(p, y, labels=LABELS, model_id="m", **options)


   @pytest.mark.parametrize(
       ("n", "alpha", "rank"),
       [(9, 0.1, 9), (99, 0.1, 90), (100, 0.1, 91), (1000, 0.1, 901), (19, 0.05, 19), (9, 0.3, 7), (2, 0.5, 2)],
   )
   def test_conformal_rank_is_the_exact_finite_sample_rank(n, alpha, rank):
       assert conformal_rank(n, alpha) == rank


   def test_conformal_rank_refuses_a_split_too_small_for_alpha():
       with pytest.raises(ConformalError, match=r"alpha=0.1 needs at least 9 calibration rows, got 8"):
           conformal_rank(8, 0.1)


   def test_the_threshold_is_the_kth_smallest_calibration_score():
       p, y = _pool(200, seed=1)
       sets = _fit(p, y)
       scores = np.sort(1.0 - p[np.arange(200), y])
       assert sets.rank == math.ceil(201 * 0.9) == 181
       assert sets.qhat == scores[180]
       # The rank-off-by-one alternative (np.quantile(..., k/n, method="higher")) is the next order statistic.
       assert np.quantile(scores, sets.rank / 200, method="higher") == scores[181]


   @pytest.mark.parametrize("score", ["lac", "aps"])
   def test_mean_coverage_over_300_resplits_is_the_conformal_level(score):
       p, y = _pool(3000, seed=2)
       n_cal, alpha = 1000, 0.1
       coverages = []
       for r in range(300):
           perm = np.random.default_rng(100 + r).permutation(3000)
           cal, test = perm[:n_cal], perm[n_cal:]
           sets = _fit(p[cal], y[cal], score=score, alpha=alpha, sample_ids=cal)
           coverages.append(sets.predict(p[test], labels=LABELS, model_id="m", sample_ids=test).coverage(y[test]))
       expected = conformal_rank(n_cal, alpha) / (n_cal + 1)
       assert abs(np.mean(coverages) - (1 - alpha)) < 0.005
       assert abs(np.mean(coverages) - expected) < 0.003


   def test_lac_sets_hold_every_label_whose_probability_reaches_one_minus_qhat():
       p, y = _pool(500, seed=3)
       sets = _fit(p[:300], y[:300])
       result = sets.predict(p[300:], labels=LABELS, model_id="m")
       assert np.array_equal(result.sets, 1.0 - p[300:] <= sets.qhat)
       assert np.array_equal(result.sizes, result.sets.sum(axis=1))


   def test_aps_sets_are_prefixes_of_the_descending_probability_order():
       p, y = _pool(500, seed=4)
       sets = _fit(p[:300], y[:300], score="aps", sample_ids=np.arange(300))
       result = sets.predict(p[300:], labels=LABELS, model_id="m", sample_ids=np.arange(300, 500))
       order = np.argsort(-p[300:], axis=1, kind="stable")
       ranked = np.take_along_axis(result.sets, order, axis=1)
       sizes = result.sizes
       assert np.array_equal(ranked, np.arange(len(LABELS))[None, :] < sizes[:, None])


   def test_aps_draws_depend_on_the_sample_id_and_seed_only():
       p, y = _pool(400, seed=5)
       sets = _fit(p[:300], y[:300], score="aps", sample_ids=np.arange(300))
       whole = sets.predict(p[300:], labels=LABELS, model_id="m", sample_ids=np.arange(300, 400))
       halves = [
           sets.predict(p[300 + i : 350 + i], labels=LABELS, model_id="m", sample_ids=np.arange(300 + i, 350 + i))
           for i in (0, 50)
       ]
       assert np.array_equal(whole.sets, np.concatenate([h.sets for h in halves]))
       u = conformal._uniforms(0, np.arange(100_000, dtype=np.int64))
       assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.01
       assert not np.array_equal(u, conformal._uniforms(1, np.arange(100_000, dtype=np.int64)))


   def test_the_artifact_round_trips_and_its_id_is_its_digest(tmp_path):
       p, y = _pool(300, seed=6)
       sets = _fit(p, y, score="aps", train_split_id="train", seed=7)
       state = sets.state()
       assert state["format"] == "nnx.conformal/1" and state["kind"] == "classification_sets"
       assert state["split"] == {
           "calibration": "conformal",
           "train": "train",
           "test": "test",
           "disjointness": "unverified",
       }
       assert state["fit"] == {"n_calibration": 300, "rank": 271}
       assert ConformalSets.from_json(sets.to_json()) == sets
       path = tmp_path / "sets.json"
       sets.save(path)
       assert ConformalSets.load(path).id == sets.id and sets.id.startswith("sha256:")
       assert json.loads(path.read_text())["qhat"] == sets.qhat
       changed = dict(state, alpha=0.2)
       with pytest.raises(ConformalError, match="rank 271 contradicts"):
           ConformalSets.from_state(changed)


   @pytest.mark.parametrize(
       ("kwargs", "error", "match"),
       [
           ({"split_id": "test"}, ConformalError, "must differ from test_split_id"),
           ({"train_split_id": "conformal"}, ConformalError, "must differ from train_split_id"),
           ({"train_split_id": "test"}, ConformalError, "train_split_id and test_split_id must differ"),
           ({"test_split_id": None}, ConformalError, "test_split_id is required"),
           ({"alpha": 0.0}, ConformalError, "alpha"),
           ({"alpha": 1.0}, ConformalError, "alpha"),
           ({"score": "raps"}, ConformalError, "score must be one of"),
           ({"seed": -1}, ConformalError, "seed"),
           ({"input_field": "calibrated_probabilities"}, ConformalMismatchError, "calibrator_id"),
       ],
   )
   def test_fit_refusals(kwargs, error, match):
       p, y = _pool(50, seed=8)
       with pytest.raises(error, match=match):
           _fit(p, y, **kwargs)


   def test_fit_refuses_the_split_a_calibrator_was_fitted_on():
       rng = np.random.default_rng(9)
       logits = rng.normal(size=(200, 5)) * 3
       y = logits.argmax(axis=1)
       y[:40] = rng.integers(0, 5, size=40)
       calibrator = fit_temperature(
           logits[:100], y[:100], labels=LABELS, model_id="m", split_id="temp", test_split_id="test"
       ).require()
       view = calibrator.transform(logits[100:], model_id="m", labels=LABELS, sample_ids=np.arange(100, 200))
       with pytest.raises(ConformalError, match="is the split the calibrator was fitted on"):
           fit_conformal_sets(
               view,
               y[100:],
               score="lac",
               alpha=0.1,
               split_id="temp",
               test_split_id="test",
               input_field="calibrated_probabilities",
           )
       sets = fit_conformal_sets(
           view,
           y[100:],
           score="lac",
           alpha=0.1,
           split_id="conformal",
           test_split_id="test",
           input_field="calibrated_probabilities",
       )
       assert sets.calibrator_id == calibrator.id and sets.input_field == "calibrated_probabilities"
       assert sets.predict(view).conformal_id == sets.id


   def test_predict_refuses_another_schema():
       p, y = _pool(100, seed=10)
       sets = _fit(p, y)
       with pytest.raises(ConformalMismatchError, match="model_id 'other' differs"):
           sets.predict(p, labels=LABELS, model_id="other")
       with pytest.raises(ConformalMismatchError, match="labels"):
           sets.predict(p, labels=("e", "d", "c", "b", "a"), model_id="m")


   def test_coverage_refuses_out_of_range_targets():
       p, y = _pool(100, seed=11)
       result = _fit(p, y).predict(p, labels=LABELS, model_id="m")
       assert isinstance(result, PredictionSets)
       with pytest.raises(ConformalError, match="out of range"):
           result.coverage(np.full(100, 7))


   def test_conformal_imports_numpy_only():
       tree = ast.parse(Path(conformal.__file__).read_text())
       top = {
           (node.module or "").split(".")[0] if isinstance(node, ast.ImportFrom) and node.level == 0 else None
           for node in tree.body
           if isinstance(node, ast.ImportFrom)
       } | {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
       assert top - {None} <= {"__future__", "collections", "dataclasses", "fractions", "math", "os", "typing", "numpy"}


   def test_public_surface_is_complete():
       import nnx

       assert nnx.conformal is conformal and "conformal" in nnx.__all__
       for name in conformal.__all__:
           assert getattr(conformal, name, None) is not None, name
   ```

   The two coverage tests take about 1.5 s each on a laptop CPU.

5. `scripts/docs/api_reference_catalog.txt`: add a new subsection after the `nnx.link_tasks.LinkTaskError` entry and before `## 3. Params` (each entry separated by a blank line, as in the rest of the file):

   ```text
   ### 2.32. Split-conformal prediction sets (`nnx.conformal`)

   @api nnx.conformal.fit_conformal_sets

   @api nnx.conformal.ConformalSets

   @api nnx.conformal.PredictionSets

   @api nnx.conformal.conformal_rank

   @api nnx.conformal.ConformalError

   @api nnx.conformal.ConformalMismatchError
   ```

   Then regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

6. `docs/concepts.md`:
   - L8, the section list: replace `(§18–§29)` with `(§18–§30)`, and replace `and budgeted search.` at the end of that line with `budgeted search, and conformal prediction sets.`
   - §18 **Scope** bullet (L2601-L2603). Old text:

     ```text
     - **Scope.** Categorical temperature scaling only. Conformal guarantees,
       vector / matrix scaling, provider-confidence calibration and online
       adaptation are out of scope.
     ```

     New text:

     ```text
     - **Scope.** Categorical temperature scaling only. Vector / matrix
       scaling, provider-confidence calibration and online adaptation are out
       of scope. For a coverage guarantee, fit conformal prediction sets on a
       calibrated view (§30).
     ```

   - Append a new section at the end of the file, after §29:

     ````text
     ## 30. Conformal prediction sets (`nnx.conformal`)

     A calibrated probability says how confident the model is. It does not
     promise how often the true label is among the labels you keep.
     Split-conformal prediction does: `nnx.conformal` fits a threshold on a
     held-out split and returns, for every new row, the **set** of labels whose
     score is within it. When the calibration rows and the new rows are
     exchangeable (drawn the same way, in any order), a set holds the true
     label with probability at least `1 - alpha`, on average over rows and
     calibration draws.

     ```text
     conformal-split probabilities + targets ──► fit_conformal_sets(score=..., alpha=..., split_id=..., test_split_id=...)
                                                  └──► ConformalSets (nnx.conformal/1: qhat, rank, split ids)
     new probabilities ──► sets.predict(..., labels=..., model_id=...) ──► PredictionSets (sets, sizes, coverage(targets))
     ```

     - **Scores.** `"lac"` scores a label `1 - p` (Sadinle, Lei & Wasserman
       2019): the smallest sets on average. `"aps"` scores it by the probability
       of the labels ranked above it plus a uniform share of its own (Romano,
       Sesia & Candès 2020): sets grow on hard rows and shrink on easy ones, and
       can be empty. APS draws its uniform number from `(seed, sample id)`, so a
       row gets the same set in any batch; pass stable `sample_ids=`.
     - **The threshold.** `qhat` is the `k`-th smallest calibration score, with
       `k = ceil((n + 1)(1 - alpha))` computed exactly. The expected coverage is
       `k / (n + 1)` (`ConformalSets.expected_coverage`), between `1 - alpha`
       and `1 - alpha + 1 / (n + 1)`. A split with `k > n` cannot reach the
       level and is refused: `alpha=0.1` needs at least 9 rows.
     - **Marginal, not conditional.** The guarantee is an average over rows and
       calibration draws. One class, or one unlucky calibration split, can be
       covered less often.
     - **Split separation.** Fit on a split used neither for training nor for
       the final test, and not on the split a temperature calibrator was fitted
       on (§18). `test_split_id` is required, `split_id` must differ from it and
       from `train_split_id`, and a `CalibratedPrediction` whose
       `calibration_split_id` equals `split_id` is refused. Split ids are
       declared, not verified (`"disjointness": "unverified"`).
     - **Inputs.** As for abstention (§19): a `CalibratedPrediction` with
       `input_field=`, a categorical `PredictionResult` (scored in float64 from
       its logits) or bare `(N, C)` probabilities with `labels=` and
       `model_id=`. `predict` raises `ConformalMismatchError` for input whose
       labels, model id, field or calibrator differ from the artifact's.
     - **Serialization.** `ConformalSets` is primitive JSON (`nnx.conformal/1`,
       `to_json` / `save` / `load`). Its `id` is the SHA-256 of its canonical
       state, and every `PredictionSets` carries it as `conformal_id`. Loading
       refuses a `rank` that contradicts `n_calibration` and `alpha`.
     - **Scope.** Classification sets with LAC and APS. Regularized APS,
       per-class (Mondrian) thresholds, conformalized quantile regression and
       verified split disjointness are out of scope.
     - **Dependencies.** NumPy and the standard library only: importing
       `nnx.conformal` imports no torch.
     ````

7. `docs/capabilities.md`: after the **Abstention.** bullet (L232-L234), add:

   ```text
   - **Conformal prediction sets.** `nnx.conformal.fit_conformal_sets` fits a
     split-conformal threshold (LAC or APS) on a held-out split; its sets hold
     the true label with probability at least `1 - alpha`. See
     [Concepts §30](concepts.md#30-conformal-prediction-sets-nnxconformal).
   ```

8. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```text
   - **Split-conformal prediction sets (`nnx.conformal`).** `fit_conformal_sets(source, targets, score="lac" | "aps", alpha=..., split_id=..., test_split_id=...)` fits a threshold on a held-out split and returns a `ConformalSets` artifact (`nnx.conformal/1`, digest id, split ids as in `nnx.calibration`); `ConformalSets.predict` returns `PredictionSets` whose sets hold the true label with probability at least `1 - alpha`. The threshold is the exact `ceil((n + 1)(1 - alpha))`-th calibration score.
   ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need (the new module itself needs only NumPy).

## Acceptance criteria

- [ ] `tests/test_conformal.py` exists with the content above and passes: exact ranks (7 cases), the too-small refusal, `qhat` is the k-th order statistic and the study's quantile is the next one, mean coverage over 300 re-splits within 0.005 of 0.9 and within 0.003 of `k / (n + 1)` for LAC and APS, LAC set rule, APS prefixes, batch-independent APS draws, JSON round trip and `rank` contradiction, 9 parametrized refusals, the calibrator-split refusal, the schema refusal, the coverage refusal, the import check and the public surface. Check: `uv run pytest tests/test_conformal.py -q`
- [ ] Written first: the new test file fails on `develop` before the change (collection error: `nnx.conformal` does not exist). Check: `uv run pytest tests/test_conformal.py -q` on `develop` with only the test added
- [ ] `tests/test_public_api_exports.py` lists `"conformal"` as a facade and has `test_conformal_api_is_public_and_complete`. Check: `uv run pytest tests/test_public_api_exports.py -q`
- [ ] Importing `nnx.calibration` alone still loads no `nnx.conformal` and no torch, and the abstention suite is unchanged. Check: `uv run pytest tests/test_calibration.py tests/test_abstention.py -q`
- [ ] `docs/concepts.md` has §30, the L8 section list reaches §30, and the §18 scope line no longer says conformal guarantees are out of scope. Check: `grep -c "^## 30. Conformal prediction sets" docs/concepts.md` prints 1, `grep -c "(§18–§30)" docs/concepts.md` prints 1 and `grep -c "Conformal guarantees," docs/concepts.md` prints 0
- [ ] `docs/api.md` is regenerated from the catalog and the docs build is current. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: ``grep -n "Split-conformal prediction sets (\`nnx.conformal\`)" CHANGELOG.md``
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [calibration.py L91](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L91) | `FORMAT = "nnx.calibration/1"`: the format-string convention |
| [calibration.py L144-L161](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L144-L161) | `_check_splits` and `_split_record`: the split rules and `"disjointness": "unverified"` this module copies |
| [calibration.py L940-L943](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L940-L943) | `fit_temperature` refuses `test_split_id=None` (#1004) |
| [calibration.py L451-L488](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L451-L488) | `CalibratedPrediction`: two views, `calibration_split_id` |
| [_artifacts.py L125-L210](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_artifacts.py#L125-L210) | `check_keys` and `JsonArtifact` (`_digest`, `to_json`, `save`) |
| [abstention.py L233-L243](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L233-L243) | `_check_not_calibration_split`: the same refusal for threshold tuning |
| [abstention.py L319-L417](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L319-L417) | `_declared`: the shared reader of every probability source |
| [abstention.py L466-L476](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L466-L476) | `_read`: float64 probabilities, ids and decoded classes |
| [concepts.md L2601-L2603](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L2601-L2603) | §18 puts "Conformal guarantees" out of scope |
| [test_public_api_exports.py L54-L95](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L54-L95) | the facade list to extend |
| [api_reference_catalog.txt L669-L697](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L669-L697) | the end of §2, where the new catalog section goes |
| [15_conformal.py L61-L70](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.py) | the study's quantile (one rank high), LAC and APS scores |
| [15_conformal.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out) | LAC 0.901 / 1.23, APS 0.893 / 1.58; validity 0.9013 above its own band; fit 0.47 ms |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | §7 P-CONFORMAL change list, item 1 |
| [libraries_specialized_infra.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) | opportunity 4, native conformal prediction; TorchCP is LGPL |
| #217, #218, #1004, #890 | conformal out of scope then; empirical ceiling; required `test_split_id`; §18 / §19 docs fix (#1176) |

## Scope

**In:** `nnx.conformal` (LAC and APS split-conformal sets, the `nnx.conformal/1` artifact, `PredictionSets`), its export, tests, the API catalog entry, `docs/concepts.md` §30, the L8 section list and the §18 scope line, `docs/capabilities.md`, CHANGELOG.

**Out:**
- a `set_size` abstention policy fed by the artifact: FEAT-202;
- a conformal risk-control basis for `select_threshold`: FEAT-203;
- regularized APS (RAPS), per-class (Mondrian) thresholds, conformalized quantile regression (needs FEAT-205's quantile predictions), a general `fit_risk_control`, conformal option sets for `decide()`, and verified split disjointness from a `SplitManifest`: not planned;
- a failed-fit result object (the study proposed one for a too-small split): the rank rule is deterministic, so the refusal is an exception, as the plan's `-> ConformalSets` signature implies.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-202, FEAT-203 (plan order), FEAT-204 (it edits the §18 scope line this ticket rewrites), FEAT-179 (docs order: its Concepts section follows this ticket's §30).
**Related:** #217, #218, #890, #1004.
