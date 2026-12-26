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


def test_aps_covers_one_row_requests_when_every_row_has_its_own_id():
    """The draw follows the id: default ids give every one-row request row 0's draw, so the level holds
    only with an id per row. LAC draws nothing and needs none."""
    p, y = _pool(4000, seed=9)
    cal, test = np.arange(2000), np.arange(2000, 4000)

    def coverage(score: str, own_ids: bool) -> float:
        sets = _fit(p[cal], y[cal], score=score, alpha=0.3, sample_ids=cal)
        hits = [
            sets.predict(p[[i]], labels=LABELS, model_id="m", sample_ids=[i] if own_ids else None).coverage(y[[i]])
            for i in test
        ]
        return float(np.mean(hits))

    assert coverage("aps", own_ids=True) == pytest.approx(0.7, abs=0.03)
    assert coverage("aps", own_ids=False) < 0.6  # the documented limit
    assert coverage("lac", own_ids=False) == pytest.approx(0.7, abs=0.03)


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
        ({"seed": 2**64}, ConformalError, r"seed must be below 2\*\*64, got 18446744073709551616"),
        ({"seed": -(2**64)}, ConformalError, "requires seed >= 0"),
        ({"input_field": "calibrated_probabilities"}, ConformalMismatchError, "calibrator_id"),
    ],
)
def test_fit_refusals(kwargs, error, match):
    p, y = _pool(50, seed=8)
    with pytest.raises(error, match=match):
        _fit(p, y, **kwargs)


@pytest.mark.parametrize("score", ["lac", "aps"])
def test_the_largest_seed_fits_and_round_trips(score):
    """FIX-191: the seed range is [0, 2**64), the range SplitMix64 reads; fitting and loading agree on it."""
    p, y = _pool(50, seed=8)
    sets = _fit(p, y, score=score, seed=2**64 - 1)
    assert sets.seed == 2**64 - 1 and ConformalSets.from_json(sets.to_json()) == sets
    with pytest.raises(ConformalError, match=r"seed must be below 2\*\*64"):
        ConformalSets.from_state({**sets.state(), "seed": 2**64})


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


def test_the_arrays_of_prediction_sets_are_read_only():
    p, y = _pool(100, seed=11)
    result = _fit(p, y).predict(p, labels=LABELS, model_id="m")
    for name in ("sets", "probabilities", "decoded", "sample_ids"):
        assert not getattr(result, name).flags.writeable, name
    assert p.flags.writeable  # the caller's own array is left alone


def test_coverage_of_zero_rows_is_refused():
    p, y = _pool(100, seed=11)
    result = _fit(p, y).predict(p[:0], labels=LABELS, model_id="m")
    with pytest.raises(ConformalError, match="coverage needs at least one row"):
        result.coverage([])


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
