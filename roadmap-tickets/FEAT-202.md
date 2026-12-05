---
id: FEAT-202
title: "[FEAT-202] Add a set-size abstention policy fed by a conformal artifact"
labels: ["enhancement", "area: decisions", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GB §7 P-CONFORMAL (set_size kind)"]
depends_on: ["FEAT-201"]
related_issues: [218, 890, 909, 1001]
status: READY
---

**Category:** Decisions · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-202: An abstention policy can only compare one probability score with a threshold, so "answer only when the conformal set is a single label" cannot be expressed. Add a third policy kind, `"set_size"`, built with `AbstentionPolicy.from_conformal(sets, max_set_size=1)` from FEAT-201's `ConformalSets`. It reads the `PredictionSets` of that artifact, accepts a row when its set holds 1 to `threshold` labels, and records the artifact's id as `conformal_id`. Every probability-scoring entry point and every typed-decision path refuses the kind; existing policies keep their state and ids.

## Context

**What happens today.** Two kinds, both scored from probabilities (`src/nnx/abstention.py` L119-L123):

```python
POLICY_KINDS = ("max_probability", "margin")
REASONS: Mapping[str, str] = MappingProxyType(
    {"max_probability": "below_probability_threshold", "margin": "small_margin"}
)
```

and a policy checks a row's score against a threshold in `[0, 1]` (`AbstentionPolicy.apply`, L576-L579):

```python
        prediction, score = _scores(p, self.kind, decoded)
        for array in (p, ids, prediction, score):
            array.setflags(write=False)
        accepted = score >= self.threshold
```

**Why it matters.** The roadmap study ([`15_conformal.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.py), [`15_conformal.out`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out), line `[abstention (a)]`) showed that with a LAC threshold `qhat = 0.779`, `max_probability >= 1 - qhat` accepts exactly the rows whose set is non-empty (all 2000 test rows). "Abstain unless the set is a singleton" needs `p1 >= 1 - qhat > p2`, which neither kind expresses once `qhat >= 0.5`: 452 of 2000 rows differ. Computed by hand, the singleton policy gave coverage 0.774 and selective risk 0.103. A singleton policy has a guarantee the other kinds lack: an accepted row is wrong only when the true label is outside its set, so `P(accepted and wrong) <= alpha` follows from the conformal guarantee.

**History.**
- #218 (FEAT-008) defined the two kinds and the policy artifact (`nnx.abstention/1`).
- #909 (FEAT-060, open) moves the body of `abstention.decide` into `nnx/decisions/selective.py`. This ticket does not touch `decide`'s body: `decide`, `decide_result` and `DecisionJob.ask` already call `policy._check(...)` before scoring, and the new check inside `_check` refuses a set-size policy there. #909 lands after this ticket (it is blocked by it: both edit the `benchmark.evaluate` policy block and `AbstentionPolicy._check`) and keeps that call.
- #1001 (DEC-025) chose option B on 2026-12-05: the benchmark's input-modality rule becomes the one `DecisionJob` and the benchmark share. Unrelated to policy kinds; linked because this ticket adds one refusal to `benchmark.evaluate`'s policy checks, next to code DEC-025's outcome may move.
- #890 (FIX-133): #1176 rewrote §19's **Threshold selection** bullet on develop (`docs/concepts.md` L2697-L2704 at `a237f15`) and added a `test_split_id` paragraph to §18's **Split separation** bullet, so the §19 lines cited here moved down 4. This ticket adds a new bullet after **Policies** (L2625-L2629) and does not touch #890's lines.

**Background for the worker.**
- **Conformal prediction sets** (FEAT-201, `nnx.conformal`): `fit_conformal_sets` returns a `ConformalSets` artifact with an `id` (`"sha256:<hex>"`); `ConformalSets.predict(source, labels=..., model_id=..., sample_ids=...)` returns `PredictionSets` with `sets` (`(N, C)` bool), `sizes`, `probabilities` (float64), `decoded`, `sample_ids`, `labels`, `model_id`, `input_field`, `calibrator_id` and `conformal_id`. A set holds the true label with probability at least `1 - alpha` (Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", 2021, arXiv 2107.07511). Sets can be empty (APS) or hold several labels.
- **Assumes FEAT-201 provides** exactly the names above, imported as `from .conformal import ConformalSets, PredictionSets`.
- `AbstentionPolicy` (`abstention.py` L482-L638): a frozen dataclass and `JsonArtifact`; its `id` is the SHA-256 of `state()`. A policy id is stored in every `AbstentionResult` (`policy_id`) and decision record, so `state()` of an existing policy must not change.
- `AbstentionPolicy._check(labels, model_id, input_field, calibrator_id)` (L528-L540): raises `AbstentionSchemaError("incompatible schema: ...")` before any probability is read. `decide` (L1476), `nnx.decisions.jobs.DecisionJob.ask` (`jobs.py` L438) and `nnx.result.decide_result` (`result.py` L294) call it with `"probabilities", None` before any provider call.
- `_kind(kind)` (L156-L159): validates a kind against `POLICY_KINDS`. It is called by the policy, `scores` (L299), `risk_coverage_curve` (L1162), `ThresholdSelection.__post_init__` (L1216) and `select_threshold` (L1382).
- `require_count` with `minimum` / `maximum` / `domain_message` (`_validation.py`) via the module's `_checked` helper: refuses non-integers and out-of-range counts with the given message.
- `check_keys(state, required=..., optional=..., what=..., error=...)` (`_artifacts.py`): `optional` keys may be absent; anything else unknown is refused. `_strict_keys` (L222) is `check_keys` with every key required.
- **Omit-when-default.** A new artifact field is written into `state()` only when it is set, so the digest of every state without it is unchanged (the same rule `nn_transformer_params.py`'s docstring records for run ids).

**Proposal.** All edits are in `src/nnx/abstention.py` unless named otherwise.

1. Kinds and reasons (L119-L123):

   ```python
   POLICY_KINDS = ("max_probability", "margin", "set_size")
   REASONS: Mapping[str, str] = MappingProxyType(
       {"max_probability": "below_probability_threshold", "margin": "small_margin", "set_size": "conformal_set_size"}
   )
   ```

2. After `_kind` (L159) add:

   ```python
   def _score_kind(kind: Any) -> str:
       """A kind scored from probabilities: ``"max_probability"`` or ``"margin"``."""
       policy_kind = _kind(kind)
       if policy_kind == "set_size":
           raise AbstentionError(
               "kind 'set_size' has no probability score: it reads conformal prediction sets "
               "(nnx.conformal); build the policy with AbstentionPolicy.from_conformal(...)"
           )
       return policy_kind


   def _set_size(value: Any, n_labels: int) -> float:
       """A set_size threshold: the largest accepted set size, an integer in
       ``[1, n_labels - 1]``, stored as a float (as every policy threshold is)."""
       if isinstance(value, float) and value.is_integer():
           value = int(value)  # a stored policy state holds 1.0
       size = _checked(
           require_count,
           value,
           "threshold",
           minimum=1,
           maximum=n_labels - 1,
           domain_message=(
               f"a set_size threshold is the largest accepted set size, an integer in [1, {n_labels - 1}] "
               f"for {n_labels} labels, got {value!r}"
           ),
       )
       return float(size)
   ```

   (`_checked` is defined just below; Python resolves it at call time.) The upper bound is `n_labels - 1` because a set of every label says nothing.

3. Replace `_kind(...)` by `_score_kind(...)` in exactly four places: `scores` (L299), `risk_coverage_curve` (L1162), `ThresholdSelection.__post_init__` (L1216) and `select_threshold` (L1382). Keep the trailing comments.

4. `AbstentionPolicy`:
   - Docstring `Args:` (L487-L489). Replace the `kind` line with:

     ```text
             kind: ``"max_probability"``, ``"margin"`` or ``"set_size"``.
     ```

     Append this sentence to the end of the `threshold` entry, on a new line indented like `score is at or above it.`:

     ```text
             For ``"set_size"``, the largest accepted conformal set size, an integer in ``[1, len(labels) - 1]``.
     ```

     Add after the `calibrator_id` entry:

     ```text
             conformal_id: the id of the ``nnx.conformal.ConformalSets`` whose
                 sets a ``"set_size"`` policy reads (required then, and ``None``
                 for the other kinds).
     ```

   - Add the field after `calibrator_id`: `conformal_id: Optional[str] = None`.
   - Replace `__post_init__` with:

     ```python
         def __post_init__(self) -> None:
             object.__setattr__(self, "kind", _kind(self.kind))
             object.__setattr__(self, "labels", _labels(self.labels))
             if self.kind == "set_size":
                 object.__setattr__(self, "threshold", _set_size(self.threshold, len(self.labels)))
                 if self.conformal_id is None:
                     raise AbstentionError(
                         "a set_size policy needs conformal_id=... naming the ConformalSets whose sets it reads"
                     )
                 object.__setattr__(self, "conformal_id", _id(self.conformal_id, "conformal_id"))
             else:
                 object.__setattr__(self, "threshold", _threshold(self.threshold))
                 if self.conformal_id is not None:
                     raise AbstentionError(f"conformal_id applies to set_size policies only, not {self.kind}")
             object.__setattr__(self, "model_id", _id(self.model_id, "model_id"))
             object.__setattr__(self, "tuning_split_id", _id(self.tuning_split_id, "tuning_split_id"))
             object.__setattr__(self, "input_field", _field(self.input_field))
             object.__setattr__(self, "calibrator_id", _calibrator(self.input_field, self.calibrator_id))
     ```

   - Add after `__post_init__`:

     ```python
         @staticmethod
         def from_conformal(sets: Any, *, max_set_size: int = 1) -> AbstentionPolicy:
             """A set_size policy that accepts a row when its conformal set holds 1 to ``max_set_size`` labels."""
             from .conformal import ConformalSets

             if not isinstance(sets, ConformalSets):
                 raise AbstentionError(f"from_conformal() needs an nnx.conformal.ConformalSets, got {type(sets).__name__}")
             return AbstentionPolicy(
                 kind="set_size",
                 threshold=max_set_size,
                 labels=sets.labels,
                 model_id=sets.model_id,
                 tuning_split_id=sets.split_id,
                 input_field=sets.input_field,
                 calibrator_id=sets.calibrator_id,
                 conformal_id=sets.id,
             )
     ```

     The import is inside the method, as this module already imports `nnx.calibration` (L237, L336); FEAT-201's `nnx.conformal` imports `nnx.abstention` inside functions too, so neither module imports the other at load time.

   - Replace `_check` with:

     ```python
         def _check(
             self,
             labels: tuple[str, ...],
             model_id: str,
             input_field: str,
             calibrator_id: Optional[str],
             conformal_id: Optional[str] = None,
         ) -> None:
             if self.kind == "set_size" and conformal_id is None:
                 raise AbstentionSchemaError(
                     "incompatible schema: a set_size policy reads conformal prediction sets "
                     "(nnx.conformal.PredictionSets), and this input carries none"
                 )
             mismatches = [
                 f"{name} {got!r} differs from the policy's {want!r}"
                 for name, got, want in (
                     ("labels", list(labels), list(self.labels)),
                     ("model_id", model_id, self.model_id),
                     ("input_field", input_field, self.input_field),
                     ("calibrator_id", calibrator_id, self.calibrator_id),
                     ("conformal_id", conformal_id, self.conformal_id),
                 )
                 if got != want
             ]
             if mismatches:
                 raise AbstentionSchemaError("incompatible schema: " + "; ".join(mismatches))
     ```

     For the two existing kinds `conformal_id` is `None` on both sides, so every existing message is unchanged.

   - `apply`: append to the docstring:

     ```text

             A ``set_size`` policy reads the ``PredictionSets`` of the
             ``ConformalSets`` named by its ``conformal_id`` instead (the keywords
             must then be omitted): a row is accepted when its set holds at least
             one and at most ``threshold`` labels; its prediction is the set's
             most probable label (the decoded class for an empty set) and its
             score the set size.
     ```

     and make these the first lines of the body, before `declared = _declared(`:

     ```python
             from .conformal import PredictionSets

             if isinstance(source, PredictionSets) or self.kind == "set_size":
                 return self._apply_sets(source, labels, model_id, sample_ids, input_field, calibrator_id)
     ```

   - Add after `apply`:

     ```python
         def _apply_sets(
             self, source: Any, labels: Any, model_id: Any, sample_ids: Any, input_field: Any, calibrator_id: Any
         ) -> AbstentionResult:
             from .conformal import PredictionSets

             if self.kind != "set_size":
                 raise AbstentionSchemaError(
                     f"incompatible schema: a {self.kind} policy reads probabilities, not conformal prediction sets"
                 )
             if not isinstance(source, PredictionSets):
                 raise AbstentionSchemaError(
                     "incompatible schema: a set_size policy reads conformal prediction sets "
                     f"(nnx.conformal.PredictionSets from ConformalSets.predict), got {type(source).__name__}"
                 )
             given = [
                 name
                 for name, value in (
                     ("labels", labels),
                     ("model_id", model_id),
                     ("sample_ids", sample_ids),
                     ("input_field", input_field),
                     ("calibrator_id", calibrator_id),
                 )
                 if value is not None
             ]
             if given:
                 raise AbstentionError(f"PredictionSets carry their own schema; drop {given}")
             self._check(source.labels, source.model_id, source.input_field, source.calibrator_id, source.conformal_id)
             sizes = source.sizes
             accepted = (sizes >= 1) & (sizes <= int(self.threshold))
             top = np.where(source.sets, source.probabilities, -1.0).argmax(axis=1).astype(np.int64)
             prediction = np.where(sizes >= 1, top, source.decoded)
             score = sizes.astype(np.float64)
             p, ids = source.probabilities.copy(), source.sample_ids.copy()
             for array in (p, ids, prediction, score, accepted):
                 array.setflags(write=False)
             return AbstentionResult(
                 policy_id=self.id,
                 kind=self.kind,
                 threshold=self.threshold,
                 input_field=self.input_field,
                 calibrator_id=self.calibrator_id,
                 model_id=self.model_id,
                 labels=self.labels,
                 sample_ids=ids,
                 probabilities=p,
                 prediction=prediction,
                 score=score,
                 accepted=accepted,
             )
     ```

   - `state()`: build the dict as today into a local `state`, then

     ```python
             if self.conformal_id is not None:  # omitted otherwise: existing policy ids are unchanged
                 state["conformal_id"] = self.conformal_id
             return state
     ```

   - `from_state`: replace the `_strict_keys(...)` call with

     ```python
             check_keys(
                 state,
                 required=(
                     "format",
                     "artifact",
                     "kind",
                     "threshold",
                     "labels",
                     "model_id",
                     "tuning_split_id",
                     "input_field",
                     "calibrator_id",
                 ),
                 optional=("conformal_id",),
                 what="policy",
                 error=AbstentionError,
             )
     ```

     and pass `conformal_id=state.get("conformal_id"),` as the last argument of the `AbstentionPolicy(...)` call.

5. Module docstring (L1-L62): after the `"margin"` bullet (L9-L10) add

   ```text
   - ``"set_size"`` — reads conformal prediction sets (:mod:`nnx.conformal`)
     instead of probabilities: a row is accepted when its set holds at least
     one and at most ``threshold`` labels; the reason is
     ``"conformal_set_size"``. Build it with
     :meth:`AbstentionPolicy.from_conformal`.
   ```

6. `src/nnx/decisions/benchmark.py`, `evaluate`, inside `if policy is not None:` directly after `_text(model_id, "model_id")` (L1286):

   ```python
           if policy.kind == "set_size":
               raise BenchmarkError(
                   "a set_size policy reads conformal prediction sets (nnx.conformal), which decision records do "
                   "not carry; evaluate a max_probability or margin policy"
               )
   ```

   `decide`, `decide_result` and `DecisionJob.ask` need no edit: they call `_check(..., "probabilities", None)` without a `conformal_id`, which now raises `AbstentionSchemaError` (wrapped as `InvalidJob` by `DecisionJob.ask`) before any provider call.

7. `docs/concepts.md` §19: after the **Policies** bullet (ends L2629, "threshold, so 1.0 still accepts a score of exactly 1.") add:

   ```text
   - **Set-size policies.** `AbstentionPolicy.from_conformal(sets,
     max_set_size=1)` builds a `kind="set_size"` policy from a `ConformalSets`
     artifact (§30). It reads that artifact's `PredictionSets`
     (`sets.predict(...)`), not probabilities: a row is accepted when its set
     holds at least one and at most `threshold` labels, so the default accepts
     singletons only. The prediction is the most probable label of the set,
     the score is the set size, and the reason is `"conformal_set_size"`. With
     `max_set_size=1` an accepted row is wrong only when the true label is
     outside its set, so `P(accepted and wrong) <= alpha`. The policy records
     the artifact's id as `conformal_id`; sets from another artifact raise
     `AbstentionSchemaError`. `scores`, `risk_coverage_curve` and
     `select_threshold` have no set-size score and refuse the kind. Typed
     decisions carry no conformal sets, so `decide`, `decide_result`,
     `DecisionJob` and the benchmark refuse a set-size policy before any call.
   ```

8. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```text
   - **Set-size abstention policies.** `AbstentionPolicy.from_conformal(sets, max_set_size=1)` builds a `kind="set_size"` policy from an `nnx.conformal.ConformalSets` artifact: it accepts a row when its conformal set holds 1 to `max_set_size` labels and records the artifact as `conformal_id`. Probability scoring and typed decisions refuse the kind. Existing policies keep their state and id.
   ```

9. New `tests/test_abstention_set_size.py`:

   ```python
   """Set-size abstention policies fed by conformal prediction sets (FEAT-202)."""

   from __future__ import annotations

   import numpy as np
   import pytest

   from nnx.abstention import (
       AbstentionError,
       AbstentionPolicy,
       AbstentionSchemaError,
       decide,
       risk_coverage_curve,
       scores,
       select_threshold,
   )
   from nnx.conformal import fit_conformal_sets

   LABELS = ("a", "b", "c")


   def _sets(score: str = "lac"):
       rng = np.random.default_rng(0)
       p = rng.dirichlet(np.full(3, 0.7), size=400)
       y = np.array([rng.choice(3, p=row) for row in p], dtype=np.int64)
       fitted = fit_conformal_sets(
           p[:200],
           y[:200],
           score=score,
           alpha=0.2,
           split_id="conformal",
           test_split_id="test",
           labels=LABELS,
           model_id="m",
           sample_ids=np.arange(200),
       )
       predicted = fitted.predict(p[200:], labels=LABELS, model_id="m", sample_ids=np.arange(200, 400))
       return fitted, predicted, y[200:]


   def test_a_singleton_policy_accepts_exactly_the_rows_whose_set_holds_one_label():
       fitted, predicted, y = _sets()
       policy = AbstentionPolicy.from_conformal(fitted)
       assert (policy.kind, policy.threshold, policy.conformal_id) == ("set_size", 1.0, fitted.id)
       assert policy.tuning_split_id == "conformal"
       result = policy.apply(predicted)
       assert np.array_equal(result.accepted, predicted.sizes == 1)
       assert np.array_equal(result.score, predicted.sizes.astype(float))
       singles = predicted.sets[result.accepted]
       assert np.array_equal(result.prediction[result.accepted], singles.argmax(axis=1))
       assert set(result.reasons) <= {None, "conformal_set_size"}
       assert 0 < result.report(y).coverage < 1


   def test_a_larger_threshold_accepts_sets_up_to_that_size_but_never_an_empty_set():
       fitted, predicted, _ = _sets("aps")
       result = AbstentionPolicy.from_conformal(fitted, max_set_size=2).apply(predicted)
       assert np.array_equal(result.accepted, (predicted.sizes >= 1) & (predicted.sizes <= 2))


   def test_the_policy_round_trips_and_old_policy_states_are_unchanged():
       fitted, _, _ = _sets()
       policy = AbstentionPolicy.from_conformal(fitted)
       assert policy.state()["conformal_id"] == fitted.id
       assert AbstentionPolicy.from_json(policy.to_json()) == policy
       plain = AbstentionPolicy(kind="margin", threshold=0.2, labels=LABELS, model_id="m", tuning_split_id="v")
       assert "conformal_id" not in plain.state()
       assert plain.state() == {
           "format": "nnx.abstention/1",
           "artifact": "policy",
           "kind": "margin",
           "threshold": 0.2,
           "labels": ["a", "b", "c"],
           "model_id": "m",
           "tuning_split_id": "v",
           "input_field": "probabilities",
           "calibrator_id": None,
       }
       assert plain.id == "sha256:736a82c4ed73c8aa443b02cc2f6e9b8cf64009d4086c8b05ed52867832fa6aec"  # as on develop


   @pytest.mark.parametrize(
       ("kwargs", "match"),
       [
           ({"threshold": 0}, r"an integer in \[1, 2\] for 3 labels, got 0"),
           ({"threshold": 3}, r"an integer in \[1, 2\] for 3 labels, got 3"),
           ({"threshold": 1.5}, "threshold"),
           ({"conformal_id": None}, "needs conformal_id"),
       ],
   )
   def test_set_size_policy_refusals(kwargs, match):
       options = {
           "kind": "set_size",
           "threshold": 1,
           "labels": LABELS,
           "model_id": "m",
           "tuning_split_id": "v",
           "conformal_id": "sha256:x",
       }
       options.update(kwargs)
       with pytest.raises(AbstentionError, match=match):
           AbstentionPolicy(**options)


   def test_conformal_id_belongs_to_set_size_policies_only():
       with pytest.raises(AbstentionError, match="conformal_id applies to set_size policies only, not margin"):
           AbstentionPolicy(
               kind="margin", threshold=0.2, labels=LABELS, model_id="m", tuning_split_id="v", conformal_id="sha256:x"
           )


   def test_sets_of_another_artifact_or_another_kind_of_input_are_refused():
       fitted, predicted, _ = _sets()
       other, _, _ = _sets("aps")
       with pytest.raises(AbstentionSchemaError, match="conformal_id"):
           AbstentionPolicy.from_conformal(other).apply(predicted)
       with pytest.raises(AbstentionSchemaError, match="reads conformal prediction sets"):
           AbstentionPolicy.from_conformal(fitted).apply(np.full((2, 3), 1 / 3), labels=LABELS, model_id="m")
       margin = AbstentionPolicy(kind="margin", threshold=0.2, labels=LABELS, model_id="m", tuning_split_id="v")
       with pytest.raises(AbstentionSchemaError, match="a margin policy reads probabilities"):
           margin.apply(predicted)
       with pytest.raises(AbstentionError, match=r"drop \['model_id'\]"):
           AbstentionPolicy.from_conformal(fitted).apply(predicted, model_id="m")


   def test_probability_scoring_entry_points_refuse_set_size():
       p = np.full((4, 3), 1 / 3)
       y = np.zeros(4, dtype=np.int64)
       for call in (
           lambda: scores(p, kind="set_size"),
           lambda: risk_coverage_curve(p, y, kind="set_size"),
           lambda: select_threshold(
               p, y, kind="set_size", risk_ceiling=0.1, split_id="v", test_split_id="t", labels=LABELS, model_id="m"
           ),
       ):
           with pytest.raises(AbstentionError, match="kind 'set_size' has no probability score"):
               call()


   def test_decisions_refuse_a_set_size_policy_before_scoring():
       from nnx.decisions import ChoiceResult

       fitted, _, _ = _sets()
       policy = AbstentionPolicy.from_conformal(fitted)
       choice = ChoiceResult(question_digest="q", distribution=(("a", 0.8), ("b", 0.15), ("c", 0.05)))
       with pytest.raises(AbstentionSchemaError, match="a set_size policy reads conformal prediction sets"):
           decide(choice, policy, model_id="m")


   def _two_label_policy():
       return AbstentionPolicy(
           kind="set_size",
           threshold=1,
           labels=("t-sport", "t-econ"),
           model_id="m",
           tuning_split_id="v",
           conformal_id="sha256:" + "0" * 64,
       )


   def test_decision_jobs_and_results_refuse_a_set_size_policy_before_any_call():
       from nnx.decisions import Choice, DecisionJob, InvalidJob
       from nnx.result import decide_result

       topic = Choice("Topic?", (("t-sport", "sports"), ("t-econ", "the economy")))
       policy = _two_label_policy()
       with pytest.raises(InvalidJob, match="a set_size policy reads conformal prediction sets"):
           DecisionJob.ask(topic, id="t", policy=policy, model_id="m")

       class Never:
           calls = 0

           def decide(self, question, inputs):
               Never.calls += 1
               raise AssertionError("the provider must not be called")

       with pytest.raises(AbstentionSchemaError, match="a set_size policy reads conformal prediction sets"):
           decide_result(Never(), topic, ["x"], policy=policy, model_id="m")
       assert Never.calls == 0


   def test_the_benchmark_refuses_a_set_size_policy():
       from nnx.decisions.benchmark import BenchmarkError, evaluate

       policy = AbstentionPolicy(
           kind="set_size",
           threshold=1,
           labels=("a", "b", "c"),
           model_id="m",
           tuning_split_id="v",
           conformal_id="sha256:" + "0" * 64,
       )
       with pytest.raises(BenchmarkError, match="a set_size policy reads conformal prediction sets"):
           evaluate([], [], split="test", policy=policy, model_id="m")
   ```

10. Regenerate `docs/api.md` (the `AbstentionPolicy` docstring and its new `from_conformal` method appear there): `uv run python -m scripts.docs.build_api_reference`.

**Worker setup.** Branch from `develop` after FEAT-201 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_abstention_set_size.py` (13 tests) passes: singleton acceptance, size-2 acceptance without empty sets, round trip, the unchanged margin state and id literal, 4 threshold / `conformal_id` refusals, `conformal_id` refused on other kinds, other-artifact / array / margin-on-sets / extra-keyword refusals, the three scoring entry points, and `decide`, `DecisionJob.ask`, `decide_result` (provider never called) and `benchmark.evaluate`. Check: `uv run pytest tests/test_abstention_set_size.py -q`
- [ ] Written first: the new test file fails on `develop` + FEAT-201 before the change (`AbstentionPolicy` has no `from_conformal`). Check: `uv run pytest tests/test_abstention_set_size.py -q`
- [ ] Existing policy ids are unchanged: `AbstentionPolicy(kind="margin", threshold=0.2, labels=("a", "b", "c"), model_id="m", tuning_split_id="v").id` is `sha256:736a82c4ed73c8aa443b02cc2f6e9b8cf64009d4086c8b05ed52867832fa6aec`, as on `develop`. Check: `uv run pytest tests/test_abstention_set_size.py -q -k old_policy_states`
- [ ] The abstention, conformal and decision suites pass unchanged. Check: `uv run pytest tests/test_abstention.py tests/test_conformal.py tests/test_decision_benchmark.py tests/test_decision_jobs.py tests/test_result_boundaries.py -q`
- [ ] `decide`'s body is unchanged (#909). Check: `git diff develop -- src/nnx/abstention.py | grep -c "^[-+].*_scores(np.array(\[\[p for _, p in distribution\]\]"` prints 0
- [ ] §19 has the **Set-size policies** bullet. Check: `grep -c "Set-size policies" docs/concepts.md` prints 1
- [ ] `docs/api.md` is current and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Set-size abstention policies" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [abstention.py L119-L123](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L119-L123) | `POLICY_KINDS` and `REASONS` |
| [abstention.py L156-L159](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L156-L159) | `_kind` |
| [abstention.py L222-L223](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L222-L223) | `_strict_keys` = `check_keys` with every key required |
| [abstention.py L293-L300](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L293-L300) | `scores` validates the kind before reading |
| [abstention.py L482-L540](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L482-L540) | `AbstentionPolicy` fields, `__post_init__`, `_check` |
| [abstention.py L542-L630](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L542-L630) | `apply`, `state`, `from_state` |
| [abstention.py L1141-L1168](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1141-L1168) | `risk_coverage_curve` |
| [abstention.py L1216](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1216) | `ThresholdSelection` validates its kind |
| [abstention.py L1382](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1382) | `select_threshold` validates its kind |
| [abstention.py L1451-L1496](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1451-L1496) | `decide` calls `_check` (L1476) before scoring |
| [jobs.py L418-L441](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/decisions/jobs.py#L418-L441) | `DecisionJob.ask` checks the policy before any call |
| [result.py L280-L294](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/result.py#L280-L294) | `decide_result` checks the policy before any call |
| [benchmark.py L1276-L1286](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/decisions/benchmark.py#L1276-L1286) | `evaluate`'s policy checks |
| [concepts.md L2625-L2629](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L2625-L2629) | §19 **Policies** bullet |
| [15_conformal.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out) | 452 / 2000 rows differ between "non-empty" and "singleton"; singleton policy coverage 0.774, risk 0.103 |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | §7 P-CONFORMAL change list, item 2 |
| #218, #909, #1001, #890 | the policy artifact; `decide` move; modality rule; §19 docs fix |

## Scope

**In:** the `"set_size"` kind, `conformal_id`, `AbstentionPolicy.from_conformal`, applying a policy to `PredictionSets`, the refusals in scoring and decision paths, docs, tests, CHANGELOG.

**Out:**
- conformal option sets for typed decisions (`decide` on a `ChoiceResult` through a `ConformalSets`): not planned; it would change `decide`'s body, which #909 is moving;
- tuning `max_set_size` with `select_threshold`: not planned (a set size has no risk-ceiling search; FEAT-203 adds a guaranteed basis for the probability kinds);
- `CoverageAccumulator` changes: none needed, it reads `AbstentionResult` as before.

## Dependencies

**Blocked by:** FEAT-201.
**Blocks:** FEAT-060 (#909), FEAT-121 (#970).
**Related:** #218, #890, #909, #1001, DEC-017 (#993) (decided on 2026-12-05: option A, so `nnx.decisions` stays in NNx). FEAT-203 edits neighbouring lines of `ThresholdSelection.__post_init__` and `select_threshold` (the basis lines two lines below the `_kind` calls this ticket changes); the two merge cleanly in either order.
