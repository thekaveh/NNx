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

An APS score also needs one uniform draw per row, which follows the row's
sample id. The coverage above holds only when every row has a sample id of
its own, across all :meth:`~ConformalSets.predict` calls. The default ids
``0..N-1`` start again in every call: they suit one call over all rows. Rows
scored a few at a time then reuse the first draws, and APS sets can cover far
less than ``1 - alpha``. Pass ``sample_ids=`` for them. LAC makes no draw.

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


def _seed(value: Any, owner: str) -> int:
    """``value`` as an APS seed: an integer in ``[0, 2**64)``, the range
    :func:`_uniforms` reads as an unsigned 64-bit integer."""
    seed = checked(require_count, value, "seed", owner=owner, error=ConformalError, minimum=0)
    if seed >= 2**64:
        raise ConformalError(f"seed must be below 2**64, got {seed}")
    return seed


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
    override: Optional[Mapping[str, Any]]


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
    return _Input(
        p,
        ids,
        decoded,
        declared.labels,
        declared.model_id,
        declared.input_field,
        declared.calibrator_id,
        declared.override,
    )


# --- the artifact --------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ConformalSets(JsonArtifact):
    """A fitted split-conformal set predictor bound to its labels, model and splits.

    Build one with :func:`fit_conformal_sets`; reload one with :meth:`load`
    / :meth:`from_state`. Equality, hashing and :attr:`id` follow the
    canonical state. The artifact does not record a calibration override its
    calibration view was produced under; the :class:`PredictionSets` of an
    overridden view carry theirs.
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
        rank = checked(require_count, self.rank, "rank", owner="ConformalSets", error=ConformalError, minimum=1)
        if conformal_rank(n, self.alpha) != rank:  # an integer, as n_calibration and seed are (FIX-192)
            raise ConformalError(
                f"rank {rank!r} contradicts n_calibration={n} and alpha={self.alpha!r} "
                f"(ceil((n + 1)(1 - alpha)) = {conformal_rank(n, self.alpha)})"
            )
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "seed", _seed(self.seed, "ConformalSets"))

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
        """The conformal set of every row of ``source``: each label whose score is at most ``qhat``.

        With ``score="aps"``, give each row a sample id of its own across all
        calls: ``sample_ids=``, or the ids a prediction carries. The default
        ids ``0..N-1`` start again in every call, so rows predicted one at a
        time share one draw and the sets can miss the ``1 - alpha`` coverage.
        """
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
            calibration_override=data.override,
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
    :class:`ConformalSets` that made them. ``calibration_override`` is the
    named override under which a calibrated prediction was produced, if any
    (``nnx.calibration``). Every array is read-only.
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
    calibration_override: Optional[Mapping[str, Any]] = None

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
    """Fit split-conformal prediction sets on a held-out conformal calibration split.

    ``score="aps"`` draws one uniform number per row from ``(seed, sample
    id)``, here and in :meth:`ConformalSets.predict`: each row needs a sample
    id of its own there, or the coverage does not hold."""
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
    seed_value = _seed(seed, "nnx.conformal")  # before _uniforms, which overflows past 2**64 - 1 (FIX-191)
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
