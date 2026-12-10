"""A reproducible, offline-first decision-provider benchmark.

Score decision providers (``nnx.decisions``) on **identical samples**, join
their outputs by sample id and question digest, and report probability
metrics — replayed from saved records, with no provider and no network.

- :class:`Sample` — one benchmark item: a sample ``id`` (the join key), the
  typed ``question`` (its :meth:`~nnx.decisions.Question.digest` is the
  schema digest), the ``input`` the provider reads, the true ``label``, its
  task ``family`` (``heldout`` families report apart), its grouping unit
  (``group``, for intervals) and the ``perturbation`` that produced it
  (:func:`permute_options`, :func:`redescribe`, :func:`add_distractors`,
  :func:`add_none_of_the_above`, :func:`add_context`, :func:`rewrite_input`).
- :class:`Record` — one provider output for one sample: the answer or the
  reason there is none (``"answered"``, ``"unsupported"``, ``"failed"``),
  the provider and model revision, the prompt identity and execution
  metadata. :func:`write_records` / :func:`read_records` keep every field
  across a JSONL round trip (``nnx.decision-record/1``).
- :func:`collect` — the **live** collector: it needs an explicit provider,
  provider id and :class:`Budget`, makes one attempt per batch (retries
  belong to the provider), records a batch the budget cut short as
  ``partial_batch`` and stops when the budget is spent.
- :func:`evaluate` — **replay**: joins samples and records (never by row
  position) and reports, per slice (in-family, held-out, each family and
  each perturbation), the coverage — eligible, missing, duplicate, extra,
  mismatched-digest, invalid, unsupported and failed counts, with reasons — and
  accuracy, macro-F1, NLL (exact by default), Brier, reliability bins with
  ECE and, given an abstention policy, selective coverage and risk. A
  metric that cannot be computed is reported unavailable with its reason
  and denominator. Replay fits nothing: no calibrator, no threshold.
- :func:`bootstrap_interval` — resamples the declared grouping units with a
  recorded seed and flags degenerate samples.
- :class:`BenchmarkReport` — JSON, CSV and text exports that agree on
  units, eligible and failure counts and unavailable states;
  :func:`compare_reports` refuses reports of another split or metric
  identity, of another sample set (when both record one) and, unless
  ``same_records=False``, of other model revisions or prompt identities.
  A report saved before ``report_version`` 2 (NNx 0.5.0 or earlier) is
  compared on its split and metric identity only, with a ``UserWarning``.
  :class:`Resources` declares how cost was measured — or leaves it
  ``None``.

Metrics are defined per row over each question's own options, so samples
with different label spaces share one report: NLL, Brier and macro-F1 are
computed by the same code as the named ``nll`` / ``brier`` / ``f1`` metrics
(``nnx.monitors``),
a Boolean is the two options ``("true", "false")`` and the top-1 prediction
is the first option of maximal probability. One difference: the replay NLL
is exact by default (``epsilon=None``: ``inf`` when a true option has
probability 0), where the named ``nll`` metric floors probabilities at
``1e-12``; pass ``epsilon`` to floor them here too.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from .._confusion import ConfusionCounts
from .._probability import brier_terms, nll_terms
from ..abstention import AbstentionPolicy, AbstentionSchemaError
from ..calibration import _bins as calibration_bins
from ..calibration import expected_calibration_error
from ._bench_records import (
    Record as Record,
)
from ._bench_records import (
    _check_depth as _check_depth,
)
from ._bench_records import (
    _finite_probability as _finite_probability,
)
from ._bench_records import (
    _frozen as _frozen,
)
from ._bench_records import (
    _FrozenDict as _FrozenDict,
)
from ._bench_records import (
    _FrozenList as _FrozenList,
)
from ._bench_records import (
    _plain as _plain,
)
from ._bench_records import (
    _real as _real,
)
from ._bench_records import (
    _snapshot as _snapshot,
)
from ._bench_records import (
    read_records as read_records,
)
from ._bench_records import (
    write_records as write_records,
)
from ._bench_report import (
    BenchmarkReport as BenchmarkReport,
)
from ._bench_report import (
    Coverage as Coverage,
)
from ._bench_report import (
    Interval as Interval,
)
from ._bench_report import (
    MetricValue as MetricValue,
)
from ._bench_report import (
    Resources as Resources,
)
from ._bench_report import (
    SliceReport as SliceReport,
)
from ._bench_report import (
    _csv_number as _csv_number,
)
from ._bench_report import (
    _json_number as _json_number,
)
from ._bench_report import (
    _report_state as _report_state,
)
from ._bench_report import (
    compare_reports as compare_reports,
)
from ._bench_samples import (
    FORMAT as FORMAT,
)
from ._bench_samples import (
    METRICS as METRICS,
)
from ._bench_samples import (
    RECORD_FORMAT as RECORD_FORMAT,
)
from ._bench_samples import (
    REPORT_VERSION as REPORT_VERSION,
)
from ._bench_samples import (
    STATUSES as STATUSES,
)
from ._bench_samples import (
    UNITS as UNITS,
)
from ._bench_samples import (
    BenchmarkError as BenchmarkError,
)
from ._bench_samples import (
    Question as Question,
)
from ._bench_samples import (
    Sample as Sample,
)
from ._bench_samples import (
    _count as _count,
)
from ._bench_samples import (
    _derived as _derived,
)
from ._bench_samples import (
    _fingerprint as _fingerprint,
)
from ._bench_samples import (
    _labels as _labels,
)
from ._bench_samples import (
    _options as _options,
)
from ._bench_samples import (
    _text as _text,
)
from ._bench_samples import (
    _with_options as _with_options,
)
from ._bench_samples import (
    add_context as add_context,
)
from ._bench_samples import (
    add_distractors as add_distractors,
)
from ._bench_samples import (
    add_none_of_the_above as add_none_of_the_above,
)
from ._bench_samples import (
    permute_options as permute_options,
)
from ._bench_samples import (
    redescribe as redescribe,
)
from ._bench_samples import (
    rewrite_input as rewrite_input,
)
from .providers import _input_modality, _synchronous
from .schema import (
    Boolean,
    ChoiceResult,
    DecisionError,
    InvalidDecisionRequest,
    InvalidDecisionResponse,
    UnsupportedCapability,
    validate_response,
)
from .selective import decide

__all__ = [
    "FORMAT",
    "RECORD_FORMAT",
    "REPORT_VERSION",
    "BenchmarkError",
    "BenchmarkReport",
    "Budget",
    "Collection",
    "Coverage",
    "Interval",
    "MetricValue",
    "Record",
    "Resources",
    "Sample",
    "SliceReport",
    "add_context",
    "add_distractors",
    "add_none_of_the_above",
    "bootstrap_interval",
    "collect",
    "compare_reports",
    "evaluate",
    "permute_options",
    "read_records",
    "redescribe",
    "rewrite_input",
    "write_records",
]


# --- the live collector -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """What a live collection may spend: ``max_calls`` provider calls and,
    optionally, ``max_samples`` samples. A batch the sample budget cuts
    short is sent shortened and recorded as ``partial_batch``."""

    max_calls: int
    max_samples: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ("max_calls", "max_samples"):
            value = getattr(self, name)
            if value is None and name == "max_samples":
                continue
            _count(value, f"Budget.{name}", minimum=1)


@dataclass(frozen=True)
class Collection:
    """A live collection: the records, the provider calls made, whether every
    sample was attempted (``complete``) and, if not, why."""

    records: tuple[Record, ...]
    calls: int
    complete: bool
    stopped: Optional[str] = None


def _batch_input(inputs: list[Any]) -> Any:
    first = inputs[0]
    if isinstance(first, str):
        return list(inputs)
    if isinstance(first, tuple):  # several inputs per sample: batch each part
        if any(not isinstance(item, tuple) or len(item) != len(first) for item in inputs):
            raise BenchmarkError("samples with several inputs need tuples of one length")
        return tuple(_batch_input(list(part)) for part in zip(*inputs, strict=True))
    if isinstance(first, torch.Tensor):
        return torch.stack(inputs)
    if isinstance(first, np.ndarray):
        return np.stack(inputs)
    return list(inputs)


def _identity(provider: Any) -> Optional[str]:
    record = getattr(provider, "record", None)
    if not callable(record):
        return None
    # Saved as a record's prompt_identity: compact separators, ASCII-escaped, "sha256:"
    # prefix. Never change the form; new artifacts use nnx._config._canonical_json
    # (see nnx._artifacts).
    try:
        text = json.dumps(record(), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):  # not plain JSON: no stable identity
        return None
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _answer(sample: Sample, result: Any, provider_id: str) -> dict[str, Any]:
    """A provider result as a record's answer: it must answer this sample's
    question (its digest); the shared validator checks it and puts a
    distribution into the question's option order."""
    digest = getattr(result, "question_digest", None)
    if digest != sample.digest:
        raise InvalidDecisionResponse(f"the result answers question {digest!r}, not the sample's {sample.digest!r}")
    if isinstance(sample.question, Boolean):
        p_true = getattr(result, "p_true", None)
        given = getattr(result, "given_p_false", None)
        response = p_true if given is None else {"true": p_true, "false": given}
        checked: Any = validate_response(sample.question, response, provider=provider_id)
        answer: dict[str, Any] = {"p_true": float(checked.p_true)}
        if checked.given_p_false is not None:
            answer["p_false"] = float(checked.given_p_false)
        return answer
    pairs = getattr(result, "distribution", None)
    if pairs is None:
        raise InvalidDecisionResponse("the result carries no distribution")
    pairs = pairs if isinstance(pairs, Mapping) else tuple(pairs)  # pairs keep duplicates for the validator to see
    reordered: Any = validate_response(sample.question, pairs, provider=provider_id)
    return {"distribution": tuple((option_id, float(p)) for option_id, p in reordered.distribution)}


def _records(
    batch: Sequence[Sample],
    status: str,
    reason: Optional[str],
    answers: Optional[Sequence[Mapping[str, Any]]],
    execution: Mapping[str, Any],
    common: Mapping[str, Any],
) -> list[Record]:
    return [
        Record(
            sample_id=sample.id,
            question_digest=sample.digest,
            status=status,
            reason=reason,
            execution=dict(execution),
            **common,
            **(answers[position] if answers is not None else {}),
        )
        for position, sample in enumerate(batch)
    ]


@_synchronous
def collect(
    provider: Any,
    samples: Sequence[Sample],
    *,
    provider_id: str,
    budget: Budget,
    batch_size: int = 16,
    revision: Optional[str] = None,
    prompt_identity: Optional[str] = None,
) -> Collection:
    """Ask ``provider`` every sample's question, in batches of samples that
    share one question (at most ``batch_size`` inputs per call).

    The provider and its id and the :class:`Budget` are explicit. Each batch
    is attempted once: a provider that raises gives ``"failed"`` records
    (retries are the provider's own), a request the provider declares it
    cannot serve (its ``check(question, inputs)``, or an
    ``UnsupportedCapability`` from ``decide``) gives ``"unsupported"``
    records. Collection stops when the budget is spent; samples never
    attempted have no record (``missing`` when evaluated).
    ``prompt_identity`` defaults to a digest of the provider's ``record()``.
    """
    if provider is None or not callable(getattr(provider, "decide", None)):
        raise BenchmarkError("collect() needs an explicit provider with decide(question, inputs)")
    _text(provider_id, "provider_id")
    _text(revision, "revision", optional=True)
    _text(prompt_identity, "prompt_identity", optional=True)
    if not isinstance(budget, Budget):
        raise BenchmarkError(f"collect() needs an explicit Budget, got {budget!r}")
    _count(batch_size, "batch_size", minimum=1)
    samples = list(samples)  # iterated twice: a generator is read once
    identity = prompt_identity if prompt_identity is not None else _identity(provider)
    batches: dict[str, list[Sample]] = {}
    for sample in samples:
        if not isinstance(sample, Sample):
            raise BenchmarkError(f"collect() needs Samples, got {type(sample).__name__}")
        batches.setdefault(sample.digest, []).append(sample)
    repeated = sorted(i for i, n in Counter(sample.id for sample in samples).items() if n > 1)
    if repeated:  # refused before any call: such a collection could never be scored
        raise BenchmarkError(f"duplicate sample ids {repeated}")
    size = _batch_cap(provider, batch_size)
    plan = [group[i : i + size] for group in batches.values() for i in range(0, len(group), size)]
    records: list[Record] = []
    calls = sent = 0
    stopped = None
    common = {"provider": provider_id, "revision": revision, "prompt_identity": identity}
    for index, planned in enumerate(plan):
        if calls >= budget.max_calls:
            stopped = f"budget exhausted: max_calls={budget.max_calls}"
            break
        question = planned[0].question
        batch = planned
        if budget.max_samples is not None:
            room = budget.max_samples - sent
            if room <= 0:
                stopped = f"budget exhausted: max_samples={budget.max_samples}"
                break
            batch = planned[:room]
        partial = len(batch) < len(planned)
        execution = {"batch": index, "batch_size": len(planned), "partial_batch": False, "attempt": 1}
        try:
            inputs = _batch_input([sample.input for sample in batch])
        except Exception as error:  # inputs that cannot form one batch: no call is made
            records += _records(planned, "failed", f"{type(error).__name__}: {error}", None, execution, common)
            continue
        refusal = _refusal(provider, question, inputs, len(batch))
        if refusal is not None:  # before any call: the whole planned batch, no budget spent
            records += _records(planned, refusal[0], refusal[1], None, execution, common)
            continue
        execution = {**execution, "batch_size": len(batch), "partial_batch": partial}
        calls += 1
        sent += len(batch)
        started = time.perf_counter()
        try:
            results = list(provider.decide(question, inputs))
            if len(results) != len(batch):
                raise DecisionError(f"the provider returned {len(results)} results for {len(batch)} inputs")
        except UnsupportedCapability as error:
            timed = {**execution, "seconds": time.perf_counter() - started}
            records += _records(batch, "unsupported", f"UnsupportedCapability: {error}", None, timed, common)
        except Exception as error:  # one attempt per batch; retries are the provider's
            timed = {**execution, "seconds": time.perf_counter() - started}
            records += _records(batch, "failed", f"{type(error).__name__}: {error}", None, timed, common)
        else:
            timed = {**execution, "seconds": time.perf_counter() - started}
            for sample, result in zip(batch, results, strict=True):  # each answer checked on its own
                try:
                    answer = _answer(sample, result, provider_id)
                except Exception as error:
                    records += _records([sample], "failed", f"{type(error).__name__}: {error}", None, timed, common)
                else:
                    records += _records([sample], "answered", None, [answer], timed, common)
        if partial:  # the sample budget cut this batch short, whatever its outcome
            stopped = f"budget exhausted: max_samples={budget.max_samples}"
            break
    attempted = {record.sample_id for record in records}
    complete = stopped is None and len(attempted) == len({sample.id for sample in samples})
    return Collection(tuple(records), calls, complete, stopped)


def _modality(inputs: Any) -> Optional[str]:
    """``"text"`` for a list of strings, ``"tensor"`` for a tensor or an
    array (the first part of several inputs), else ``None``: unknown."""
    return _input_modality(inputs)


def _batch_cap(provider: Any, batch_size: int) -> int:
    """``batch_size``, lowered to the provider's declared ``max_batch``."""
    capabilities = getattr(provider, "capabilities", None)
    if callable(capabilities):
        try:
            limit = getattr(capabilities(), "max_batch", None)
        except Exception:  # each batch's own pre-call check records the error
            return int(batch_size)
        if isinstance(limit, numbers.Integral) and not isinstance(limit, bool) and int(limit) >= 1:
            return min(int(batch_size), int(limit))
    return int(batch_size)


def _refusal(provider: Any, question: Question, inputs: Any, rows: int) -> Optional[tuple[str, str]]:
    """``(status, reason)`` when the provider refuses before any call — its
    ``check(question, inputs)`` when it has one, else its declared
    ``capabilities()``: ``"unsupported"`` for a declared refusal,
    ``"failed"`` when the check itself raises — or ``None``."""
    try:
        check = getattr(provider, "check", None)
        if callable(check):
            check(question, inputs)
            return None
        capabilities = getattr(provider, "capabilities", None)
        modality = _modality(inputs)
        if callable(capabilities) and modality is not None:  # a modality NNx cannot tell is the provider's to judge
            declared: Any = capabilities()
            declared.check(question, modality=modality, batch_size=rows)
    except (UnsupportedCapability, InvalidDecisionRequest) as error:
        return "unsupported", f"{type(error).__name__}: {error}"
    except Exception as error:  # the check itself failed: no call, no budget spent
        return "failed", f"{type(error).__name__}: {error}"
    return None


# --- metrics ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    sample: Sample
    labels: tuple[str, ...]
    probabilities: tuple[float, ...]

    @property
    def top(self) -> int:
        best = max(self.probabilities)
        return self.probabilities.index(best)  # the first option of maximal probability

    @property
    def truth(self) -> int:
        return self.labels.index(self.sample.true_label)

    @property
    def correct(self) -> bool:
        return self.top == self.truth


def _row_arrays(rows: Sequence[_Row]) -> tuple[np.ndarray, np.ndarray]:
    """Each row's true-option index and its probabilities, zero-padded to the
    widest row (rows may offer different numbers of options; a padded 0 adds
    nothing to a row's NLL or Brier term)."""
    probabilities = np.zeros((len(rows), max(len(row.probabilities) for row in rows)), dtype=np.float64)
    for index, row in enumerate(rows):
        probabilities[index, : len(row.probabilities)] = row.probabilities
    return np.array([row.truth for row in rows], dtype=np.int64), probabilities


def _accuracy(rows: Sequence[_Row]) -> float:
    return sum(row.correct for row in rows) / len(rows)


def _macro_f1(rows: Sequence[_Row]) -> float:
    true = [row.labels[row.truth] for row in rows]
    predicted = [row.labels[row.top] for row in rows]
    code = {label: index for index, label in enumerate(sorted(set(true) | set(predicted)))}
    counts = ConfusionCounts()
    counts.update(np.array([code[label] for label in true]), np.array([code[label] for label in predicted]))
    scores = counts.scores("macro")
    assert scores is not None  # rows is never empty here
    return scores[2]


def _nll(rows: Sequence[_Row], epsilon: Optional[float]) -> float:
    truth, probabilities = _row_arrays(rows)
    return sum(nll_terms(truth, probabilities, epsilon).tolist()) / len(rows)


def _brier(rows: Sequence[_Row]) -> float:
    truth, probabilities = _row_arrays(rows)
    return sum(brier_terms(truth, probabilities).tolist()) / len(rows)


def _bins(rows: Sequence[_Row], n_bins: int) -> tuple[Any, ...]:
    """The calibration module's own reliability bins over each row's top-1
    confidence and correctness (rows may have different option counts)."""
    confidence = np.array([row.probabilities[row.top] for row in rows], dtype=np.float64).reshape(-1, 1)
    p = np.concatenate([confidence, 1.0 - confidence], axis=1)
    correct = np.array([0 if row.correct else 1 for row in rows], dtype=np.int64)
    return calibration_bins(p, correct, n_bins, predicted=np.zeros(len(rows), dtype=np.int64))


_STATISTICS = {"accuracy": _accuracy, "macro_f1": _macro_f1, "brier": _brier}


# --- evaluation ------------------------------------------------------------------------------------------


def _join(samples: Sequence[Sample], records: Sequence[Record]) -> tuple[dict[str, tuple[str, Optional[Record]]], int]:
    """Each sample's join status and its record; the count of extra records."""
    by_id: dict[str, list[Record]] = {}
    for record in records:
        if not isinstance(record, Record):
            raise BenchmarkError(f"evaluate() needs Records, got {type(record).__name__}")
        by_id.setdefault(record.sample_id, []).append(record)
    ids = Counter(sample.id for sample in samples)
    repeated = sorted(i for i, n in ids.items() if n > 1)
    if repeated:
        raise BenchmarkError(f"duplicate sample ids {repeated}")
    joined: dict[str, tuple[str, Optional[Record]]] = {}
    for sample in samples:
        found = by_id.get(sample.id, [])
        if not found:
            joined[sample.id] = ("missing", None)
        elif len(found) > 1:
            joined[sample.id] = ("duplicate", None)
        elif found[0].question_digest != sample.digest:
            joined[sample.id] = ("mismatched", found[0])
        elif found[0].status == "answered":
            try:
                _row(sample, found[0])
            except BenchmarkError:
                joined[sample.id] = ("invalid", found[0])
            else:
                joined[sample.id] = ("answered", found[0])
        else:
            joined[sample.id] = (found[0].status, found[0])
    extra = sum(len(found) for sample_id, found in by_id.items() if sample_id not in ids)
    return joined, extra


def _row(sample: Sample, record: Record) -> _Row:
    labels = _labels(sample.question)
    if isinstance(sample.question, Boolean):
        if record.p_true is None:
            raise BenchmarkError("the record answers a Boolean without p_true")
        p_false = 1.0 - record.p_true if record.p_false is None else record.p_false
        return _Row(sample, labels, (record.p_true, p_false))
    if record.distribution is None or tuple(k for k, _ in record.distribution) != labels:
        raise BenchmarkError("the record's distribution does not follow its question's options")
    return _Row(sample, labels, tuple(p for _, p in record.distribution))


def _metrics(
    rows: Sequence[_Row], *, epsilon: Optional[float], n_bins: int, policy: Any, model_id: Optional[str]
) -> tuple[dict[str, MetricValue], tuple[Any, ...]]:
    n = len(rows)
    empty = "no eligible rows"
    metrics: dict[str, MetricValue] = {}
    for name, statistic in _STATISTICS.items():
        metrics[name] = MetricValue(name, statistic(rows), n) if n else MetricValue(name, None, 0, empty)
    metrics["nll"] = MetricValue("nll", _nll(rows, epsilon), n) if n else MetricValue("nll", None, 0, empty)
    bins = _bins(rows, n_bins)
    if n:
        metrics["ece"] = MetricValue("ece", expected_calibration_error(bins), n)
    else:
        metrics["ece"] = MetricValue("ece", None, 0, empty)
    metrics.update(_selective(rows, policy, model_id))
    return metrics, bins


def _selective(rows: Sequence[_Row], policy: Any, model_id: Optional[str]) -> dict[str, MetricValue]:
    if policy is None:
        reason = "no abstention policy given"
        return {
            "selective_coverage": MetricValue("selective_coverage", None, len(rows), reason),
            "selective_risk": MetricValue("selective_risk", None, 0, reason),
        }
    if not rows:  # an empty slice (no held-out sample): not the policy's fault
        return {
            "selective_coverage": MetricValue("selective_coverage", None, 0, "no eligible rows"),
            "selective_risk": MetricValue("selective_risk", None, 0, "no eligible rows"),
        }
    eligible = [row for row in rows if not isinstance(row.sample.question, Boolean)]
    accepted = []
    skipped = 0
    for row in eligible:
        result = ChoiceResult(row.sample.digest, tuple(zip(row.labels, row.probabilities, strict=True)))
        try:
            decision = decide(result, policy, model_id=model_id or "")
        except AbstentionSchemaError:
            skipped += 1  # the policy was tuned for another label space or model
            continue
        if decision.outcome.status == "accepted":
            accepted.append(row)
    applied = len(eligible) - skipped
    if applied == 0:
        reason = "the policy fits no eligible row (its labels, model_id or input_field differ, or only Boolean rows)"
        return {
            "selective_coverage": MetricValue("selective_coverage", None, 0, reason),
            "selective_risk": MetricValue("selective_risk", None, 0, reason),
        }
    booleans = len(rows) - len(eligible)
    skipped_notes = [f"{skipped} eligible row(s) the policy does not fit"] if skipped else []
    skipped_notes += [f"{booleans} Boolean row(s)"] if booleans else []
    note = f"{' and '.join(skipped_notes)} are not counted" if skipped_notes else None
    coverage = MetricValue("selective_coverage", len(accepted) / applied, applied, note=note)
    if not accepted:
        return {
            "selective_coverage": coverage,
            "selective_risk": MetricValue("selective_risk", None, 0, "no accepted rows"),
        }
    risk = sum(not row.correct for row in accepted) / len(accepted)
    return {"selective_coverage": coverage, "selective_risk": MetricValue("selective_risk", risk, len(accepted))}


def _slice_members(samples: Sequence[Sample]) -> dict[str, list[Sample]]:
    slices: dict[str, list[Sample]] = {
        "in_family": [s for s in samples if not s.heldout],
        "heldout": [s for s in samples if s.heldout],
    }
    for sample in samples:
        slices.setdefault(f"family:{sample.family}", []).append(sample)
    for sample in samples:
        slices.setdefault(f"perturbation:{sample.perturbation or 'original'}", []).append(sample)
    return slices


def _slice(
    name: str,
    members: Sequence[Sample],
    joined: Mapping[str, tuple[str, Optional[Record]]],
    **settings: Any,
) -> SliceReport:
    statuses = Counter(joined[sample.id][0] for sample in members)
    reasons: Counter[str] = Counter()
    rows = []
    for sample in members:
        status, record = joined[sample.id]
        if status in ("unsupported", "failed") and record is not None and record.reason:
            reasons[f"{status}: {record.reason}"] += 1
        elif status == "invalid" and record is not None:
            try:
                _row(sample, record)
            except BenchmarkError as error:
                reasons[f"invalid: {error}"] += 1
        if status == "answered" and record is not None:
            rows.append(_row(sample, record))
    coverage = Coverage(
        samples=len(members),
        eligible=len(rows),
        missing=statuses["missing"],
        duplicate=statuses["duplicate"],
        mismatched=statuses["mismatched"],
        invalid=statuses["invalid"],
        unsupported=statuses["unsupported"],
        failed=statuses["failed"],
        reasons=dict(reasons),
    )
    metrics, bins = _metrics(rows, **settings)
    return SliceReport(name, coverage, metrics, bins)


def _for_provider(records: Sequence[Record], provider: Optional[str]) -> tuple[list[Record], list[str]]:
    """The records of ``provider`` (all, when ``None`` — then they must come
    from one provider) and the providers seen."""
    records = list(records)
    bad = [type(record).__name__ for record in records if not isinstance(record, Record)]
    if bad:
        raise BenchmarkError(f"records must be Records, got {bad}")
    if provider is not None:
        records = [record for record in records if record.provider == provider]
    providers = sorted({record.provider for record in records})
    if provider is None and len(providers) > 1:
        raise BenchmarkError(f"records come from several providers {providers}; pass provider=")
    return records, providers


def _check_epsilon(epsilon: Optional[float]) -> None:
    value = _real(epsilon)
    if epsilon is not None and (value is None or not 0 < value < 1):
        raise BenchmarkError(f"epsilon must be in (0, 1) or None, got {epsilon!r}")


def evaluate(
    samples: Sequence[Sample],
    records: Sequence[Record],
    *,
    split: str,
    provider: Optional[str] = None,
    epsilon: Optional[float] = None,
    n_bins: int = 10,
    policy: Any = None,
    model_id: Optional[str] = None,
    resources: Optional[Resources] = None,
) -> BenchmarkReport:
    """Replay: join ``records`` to ``samples`` by sample id and question
    digest and report every slice. Calls no provider and fits nothing.

    The report's ``sample_set`` digests the samples' ids, question digests,
    inputs, labels and slicing. When a sample's input has no stable digest
    (text holding a lone surrogate, or a value JSON cannot hold: a NumPy
    scalar, NaN, ``bytes``, a list of tensors) the samples are still
    scored, the report records no ``sample_set`` and a ``UserWarning``
    names the first such sample; :func:`compare_reports` then cannot check
    that two reports scored the same samples.

    Args:
        split: the benchmark split's identity (reports of different splits
            are never compared).
        provider: which provider's records to score (``None``: all records,
            which must then come from one provider).
        epsilon: the NLL floor; ``None`` (default) is exact — ``+inf`` when a
            true label has probability 0.
        n_bins: reliability bins.
        policy / model_id: an ``nnx.abstention.AbstentionPolicy`` applied as
            given (never tuned here) for selective coverage and risk.
        resources: how cost was measured, if at all.
    """
    _text(split, "split")
    samples = list(samples)
    bad = [type(s).__name__ for s in samples if not isinstance(s, Sample)]
    if bad:
        raise BenchmarkError(f"evaluate() needs Samples, got {bad}")
    records, providers = _for_provider(records, provider)
    _check_epsilon(epsilon)
    _count(n_bins, "n_bins", minimum=1, maximum=10_000)
    if policy is not None:
        if not isinstance(policy, AbstentionPolicy):
            raise BenchmarkError(f"policy must be an nnx.abstention.AbstentionPolicy, got {type(policy).__name__}")
        if policy.tuning_split_id == split:
            raise BenchmarkError(
                f"evaluate(split={split!r}) would score a policy tuned on split {policy.tuning_split_id!r}: "
                "the evaluation split must differ from the tuning split"
            )
        _text(model_id, "model_id")
        if policy.kind == "set_size":
            raise BenchmarkError(
                "a set_size policy reads conformal prediction sets (nnx.conformal), which decision records do "
                "not carry; evaluate a max_probability or margin policy"
            )
    if resources is not None and not isinstance(resources, Resources):
        raise BenchmarkError(f"resources must be a Resources, got {type(resources).__name__}")
    joined, extra = _join(samples, records)
    settings = {"epsilon": epsilon, "n_bins": int(n_bins), "policy": policy, "model_id": model_id}
    slices = {name: _slice(name, members, joined, **settings) for name, members in _slice_members(samples).items()}
    identity = {
        "format": FORMAT,
        "metrics": list(METRICS),
        "epsilon": None if epsilon is None else float(epsilon),
        "n_bins": int(n_bins),
        "policy": None if policy is None else policy.id,
    }
    return BenchmarkReport(
        split=split,
        provider=provider if provider is not None else (providers[0] if providers else None),
        metric_identity=identity,
        slices=slices,
        resources=resources if resources is not None else Resources(),
        extra=extra,
        sample_set=_sample_set(samples),
        revisions=_recorded_values(records, "revision"),
        prompt_identities=_recorded_values(records, "prompt_identity"),
    )


def _input_digest(sample: Sample) -> Optional[str]:
    """The digest of a sample's input, for the sample set, or ``None`` when
    the input has no stable digest (``_fingerprint`` refuses it): the sample
    is still scored, and the report then records no sample set."""
    try:
        return _fingerprint(sample.input)
    except BenchmarkError:
        return None


def _recorded_values(records: Sequence[Record], field_name: str) -> tuple[str, ...]:
    """The distinct, sorted values a record field took (``None`` = unrecorded
    is left out), so two reports of different revisions or prompts differ."""
    return tuple(sorted({getattr(record, field_name) for record in records} - {None}))


def _sample_set(samples: Sequence[Sample]) -> Optional[str]:
    """Which samples a report scored — their ids, question digests, inputs,
    labels and slicing (family, held-out, perturbation, grouping unit) —
    order-free; ``None``, with a ``UserWarning`` naming the first such
    sample, when an input has no stable digest."""
    digests = [_input_digest(sample) for sample in samples]
    unstable = [sample.id for sample, digest in zip(samples, digests, strict=True) if digest is None]
    if unstable:
        # stacklevel=3: the line that called evaluate(), which calls this function.
        warnings.warn(
            f"evaluate(): the input of sample {unstable[0]!r} ({len(unstable)} of {len(samples)} samples) has no "
            "stable digest, so the report records no sample_set and compare_reports cannot check that two "
            "reports scored the same samples",
            UserWarning,
            stacklevel=3,
        )
        return None
    rows = sorted(
        json.dumps(
            [
                sample.id,
                sample.digest,
                digest,
                sample.true_label,
                sample.family,
                sample.heldout,
                sample.perturbation,
                sample.unit,
            ]
        )
        for sample, digest in zip(samples, digests, strict=True)
    )
    return "sha256:" + hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


# --- intervals ------------------------------------------------------------------------------------------


def bootstrap_interval(
    samples: Sequence[Sample],
    records: Sequence[Record],
    *,
    metric: str,
    seed: int,
    slice: str = "in_family",
    resamples: int = 1000,
    level: float = 0.95,
    epsilon: Optional[float] = None,
    provider: Optional[str] = None,
) -> Interval:
    """Bootstrap ``metric`` (accuracy, macro-F1, NLL or Brier) over the
    eligible rows of ``slice`` (of ``provider``'s records, as
    :func:`evaluate` selects them), resampling grouping units — every row of
    a drawn unit comes along — with ``numpy.random.default_rng(seed)``. The
    bounds are resampled values (no interpolation); a non-finite bound (an
    exact NLL of ``+inf``) flags the interval degenerate."""
    if metric not in (*_STATISTICS, "nll"):
        raise BenchmarkError(f"bootstrap_interval() covers accuracy, macro_f1, nll and brier, not {metric!r}")
    _count(seed, "seed", minimum=0)
    _count(resamples, "resamples", minimum=1)
    if isinstance(level, bool) or not isinstance(level, numbers.Real) or not 0 < level < 1:
        raise BenchmarkError(f"level must be in (0, 1), got {level!r}")
    _check_epsilon(epsilon)
    samples = list(samples)  # iterated twice: a generator is read once
    bad = [type(s).__name__ for s in samples if not isinstance(s, Sample)]
    if bad:
        raise BenchmarkError(f"bootstrap_interval() needs Samples, got {bad}")
    records, _ = _for_provider(records, provider)
    members = _slice_members(samples).get(slice)
    if members is None:
        raise BenchmarkError(f"no slice {slice!r}")
    joined, _ = _join(samples, records)
    rows = [_row(s, joined[s.id][1]) for s in members if joined[s.id][0] == "answered"]  # type: ignore[arg-type]

    def statistic(chosen: Sequence[_Row]) -> float:
        return _nll(chosen, epsilon) if metric == "nll" else _STATISTICS[metric](chosen)

    units: dict[str, list[_Row]] = {}
    for row in rows:
        units.setdefault(row.sample.unit, []).append(row)
    keys = sorted(units)
    base = {"metric": metric, "level": float(level), "seed": int(seed), "resamples": int(resamples), "units": len(keys)}
    if len(keys) < 2:
        estimate = statistic(rows) if rows else None
        return Interval(
            estimate=estimate, low=None, high=None, degenerate=True, reason="fewer than two grouping units", **base
        )
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(resamples)):
        drawn = rng.integers(0, len(keys), size=len(keys))
        values.append(statistic([row for index in drawn for row in units[keys[index]]]))
    tail = (1.0 - float(level)) / 2.0
    drawn_values = np.array(values, dtype=np.float64)
    low = float(np.quantile(drawn_values, tail, method="lower"))
    high = float(np.quantile(drawn_values, 1.0 - tail, method="higher"))
    reason = None
    if not (math.isfinite(low) and math.isfinite(high)):
        reason = "an interval bound is non-finite"
    elif drawn_values.min() == drawn_values.max():
        reason = "every resample gave the same value"
    elif low == high:
        reason = "the interval bounds coincide"
    return Interval(
        estimate=statistic(rows),
        low=low,
        high=high,
        degenerate=reason is not None,
        reason=reason,
        **base,
    )
