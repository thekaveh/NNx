"""Conformal risk-control basis of select_threshold (FEAT-203)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from nnx.abstention import AbstentionError, ThresholdSelection, select_threshold

LABELS = ("a", "b", "c", "d", "e")


def _pool(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(len(LABELS), 0.6), size=n)
    y = np.array([rng.choice(len(LABELS), p=row) for row in p], dtype=np.int64)
    return p, y


def _select(p, y, **kwargs):
    options = {
        "kind": "max_probability",
        "risk_ceiling": 0.05,
        "split_id": "conformal",
        "test_split_id": "test",
        "basis": "conformal_risk_control",
    }
    options.update(kwargs)
    return select_threshold(p, y, labels=LABELS, model_id="m", **options)


def test_the_crc_threshold_is_the_lowest_meeting_the_inflated_bound():
    p, y = _pool(500, seed=0)
    selection = _select(p, y)
    policy = selection.require()
    score = p.max(axis=1)
    wrong = p.argmax(axis=1) != y

    def bound(t):
        return Fraction(int(((score >= t) & wrong).sum()) + 1, 501)

    assert bound(policy.threshold) <= Fraction(1, 20)
    lower = np.sort(np.unique(score))
    below = lower[lower < policy.threshold]
    assert below.size == 0 or bound(below[-1]) > Fraction(1, 20)
    assert selection.basis == "conformal_risk_control"
    assert ThresholdSelection.from_json(selection.to_json()) == selection


@pytest.mark.parametrize("kind", ["max_probability", "margin"])
def test_mean_joint_risk_over_300_resplits_is_at_most_the_ceiling(kind):
    p, y = _pool(1500, seed=1)
    risks = []
    for r in range(300):
        perm = np.random.default_rng(1000 + r).permutation(1500)
        cal, test = perm[:500], perm[500:]
        policy = _select(p[cal], y[cal], kind=kind).require()
        report = policy.apply(p[test], labels=LABELS, model_id="m").report(y[test])
        risks.append(report.incorrect / report.total)
    assert np.mean(risks) <= 0.05
    assert np.mean(risks) > 0.045  # not trivially conservative


def test_the_empirical_basis_is_unchanged_and_default():
    p, y = _pool(500, seed=2)
    default = select_threshold(
        p, y, kind="max_probability", risk_ceiling=0.1, split_id="v", test_split_id="t", labels=LABELS, model_id="m"
    )
    assert default.basis == "empirical"
    assert default.state()["basis"] == "empirical"


def test_an_unknown_basis_is_refused():
    p, y = _pool(50, seed=3)
    with pytest.raises(
        AbstentionError, match=r"basis must be one of \('empirical', 'conformal_risk_control'\), got 'crc'"
    ):
        _select(p, y, basis="crc")


def test_a_ceiling_below_one_over_n_plus_one_has_no_feasible_policy():
    p, y = _pool(50, seed=4)
    selection = _select(p, y, risk_ceiling=0.01)
    assert selection.status == "no_feasible_policy"
    with pytest.raises(AbstentionError, match="conformal risk-control bound"):
        selection.require()


def test_a_crc_selection_whose_policy_is_not_the_crc_best_is_refused():
    p, y = _pool(500, seed=5)
    selection = _select(p, y)
    state = selection.state()
    state["basis"] = "empirical"
    with pytest.raises(AbstentionError, match="best feasible candidate"):
        ThresholdSelection.from_state(state)
