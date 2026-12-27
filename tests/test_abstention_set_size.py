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


def test_a_calibration_override_travels_with_the_sets_and_the_result():
    """As it does with a probability policy's result and a threshold selection."""
    from nnx.calibration import TemperatureCalibrator

    calibrator = TemperatureCalibrator(temperature=1.0, labels=("a", "b"), model_id="m", split_id="calib")
    logits = np.log(np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]]))
    view = calibrator.transform(logits, labels=("a", "b"), model_id="n", override="audit")
    artifact = fit_conformal_sets(
        view, [0, 1, 0, 1], score="lac", alpha=0.3, split_id="conformal", test_split_id="test",
        input_field="calibrated_probabilities",
    )  # fmt: skip
    policy = AbstentionPolicy(
        "set_size", 1, labels=("a", "b"), model_id="n", tuning_split_id="v",
        input_field="calibrated_probabilities", calibrator_id=calibrator.id, conformal_id=artifact.id,
    )  # fmt: skip
    sets = artifact.predict(view)
    assert sets.calibration_override == view.override and view.override["name"] == "audit"
    assert policy.apply(sets).calibration_override == view.override

    plain = calibrator.transform(logits, labels=("a", "b"), model_id="m")
    fitted = fit_conformal_sets(
        plain, [0, 1, 0, 1], score="lac", alpha=0.3, split_id="conformal", test_split_id="test",
        input_field="calibrated_probabilities",
    )  # fmt: skip
    assert fitted.predict(plain).calibration_override is None
