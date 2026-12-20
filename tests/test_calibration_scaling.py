"""Vector and matrix scaling and adaptive ECE (FEAT-204)."""

from __future__ import annotations

import json
from decimal import Decimal

import numpy as np
import pytest
import torch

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


@pytest.mark.parametrize("l2", [0.0, 1e-3])
@pytest.mark.parametrize("kind", ["vector", "matrix"])
def test_a_class_with_no_calibration_row_fails_the_fit_and_is_named(kind, l2):
    """FIX-180: a class absent from the calibration split would get parameters fitted from no data."""
    z, y = _data(1000, seed=7)
    keep = (y != 2) & (y != 5)  # classes "c" and "f" have no calibration row
    fit = _fit(kind, z[keep], y[keep], l2=l2)
    assert not fit.ok and fit.calibrator is None
    assert fit.reason == (
        f"the calibration split has no row of class(es) 'c', 'f', so {kind} scaling would fit their parameters "
        "from no data and push their probability toward 0; add calibration rows of every class, or fit one "
        "temperature with fit_temperature"
    )
    with pytest.raises(
        CalibrationFitError, match=rf"{kind} scaling calibration failed: the calibration split has no row of class"
    ):
        fit.require()
    assert fit_temperature(z[keep], y[keep], labels=LABELS, model_id="m", **SPLITS).ok  # one shared parameter
    assert _fit(kind, z, y, l2=l2).ok  # every class present


def test_more_than_ten_missing_classes_are_listed_up_to_ten():
    labels = tuple(f"k{i}" for i in range(13))
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, size=200)  # only k0 and k1 have rows
    z = rng.normal(size=(200, 13))
    fit = fit_vector_scaling(z, y, labels=labels, model_id="m", **SPLITS)
    assert not fit.ok
    assert fit.reason.startswith(
        "the calibration split has no row of class(es) 'k2', 'k3', 'k4', 'k5', 'k6', 'k7', 'k8', 'k9', 'k10', "
        "'k11', … and 1 more, so vector scaling"
    )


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


@pytest.mark.parametrize(
    ("weights", "found"),
    [
        (torch.ones(2), "a value of type Tensor"),
        (np.array([1.0, 1.0], dtype=object), "a NumPy array of dtype object"),
        ([Decimal("1"), Decimal("1")], "a value of type Decimal"),
        ([1.0, True], "a value of type bool"),
        ([1.0, "0.5"], "a value of type str"),
        (None, "a value of type NoneType"),
    ],
    ids=["tensor", "object-array", "decimal", "bool", "str", "none"],
)
def test_construction_names_the_type_that_is_not_a_number(weights, found):
    """FIX-228: the refusal said "a bool or a string is not a number" for a tensor, an object array or Decimals too."""
    base = {"labels": ("a", "b"), "model_id": "m", "split_id": "c"}
    match = rf"vector scaling weights must be finite numbers of shape \(2,\): got {found}; pass a list or a NumPy "
    with pytest.raises(CalibrationError, match=match):
        ScalingCalibrator(kind="vector", weights=weights, bias=(0.0, 0.0), **base)


@pytest.mark.parametrize("kind", [[], {}, ["vector_scaling"], {"vector_scaling": 1}])
def test_a_non_string_scaling_kind_is_a_calibration_error(kind):
    """FIX-228: a list or a mapping cannot be hashed, so looking it up among the kinds raised ``TypeError``, which a
    caller's ``except CalibrationError`` around ``load`` or ``from_json`` does not catch."""
    calibrator = ScalingCalibrator(
        kind="vector", weights=(1.0, 1.0), bias=(0.0, 0.0), labels=("a", "b"), model_id="m", split_id="c"
    )
    state = {**calibrator.state(), "kind": kind}
    with pytest.raises(CalibrationError, match="unsupported scaling calibrator kind"):
        ScalingCalibrator.from_state(state)
    with pytest.raises(CalibrationError, match="unsupported scaling calibrator kind"):
        ScalingCalibrator.from_json(json.dumps(state))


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


def test_adaptive_ece_keeps_tied_confidences_in_one_bin():
    """FIX-190: a cut that falls inside a run of equal confidences moves to the end of the run, so the same rows
    give the same value in any order."""
    p = np.array([[0.7, 0.3]] * 4)
    # All four rows tie: one bin, accuracy 0.5 at confidence 0.7, whatever the row order.
    assert adaptive_ece(p, np.array([0, 0, 1, 1]), n_bins=2) == pytest.approx(0.2, rel=0, abs=1e-15)
    assert adaptive_ece(p, np.array([0, 1, 0, 1]), n_bins=2) == pytest.approx(0.2, rel=0, abs=1e-15)
    # Sorted: 0.6, 0.8, 0.8, 0.8, 0.9. Three bins cut after rows 2 and 4; the first cut falls inside the 0.8 run
    # and moves to its end, so the bins are {0.6, 0.8, 0.8, 0.8} (2 of 4 right) and {0.9} (right).
    q = np.array([[0.8, 0.2], [0.6, 0.4], [0.8, 0.2], [0.9, 0.1], [0.8, 0.2]])
    y = np.array([0, 0, 1, 0, 1])
    expected = (4 * abs(0.5 - 0.75) + 1 * abs(1.0 - 0.9)) / 5
    assert adaptive_ece(q, y, n_bins=3) == pytest.approx(expected, rel=0, abs=1e-15)


def test_adaptive_ece_does_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    confidence = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], size=300)
    p = np.stack([confidence, 1.0 - confidence], axis=1)
    y = rng.integers(0, 2, size=300)
    values = set()
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(300)
        values.add(adaptive_ece(p[order], y[order], n_bins=15))
    assert len(values) == 1
