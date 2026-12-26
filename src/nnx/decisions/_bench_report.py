"""The benchmark report and its value types: metric values, coverage, slices, resources, intervals, and report comparison.

Internal: import from :mod:`nnx.decisions.benchmark`."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .._artifacts import atomic_write, parse_json, read_text
from ._bench_records import (
    _plain,
    _real,
    _snapshot,
)
from ._bench_samples import (
    FORMAT,
    METRICS,
    REPORT_VERSION,
    UNITS,
    BenchmarkError,
    _count,
    _text,
)


@dataclass(frozen=True)
class MetricValue:
    """A metric's ``value`` over ``denominator`` rows, or ``None`` with the
    ``reason`` it is unavailable. ``note`` qualifies an available value
    (rows it does not count, say).

    Not :class:`nnx.link_tasks.MetricValue` (value and reason only) nor
    :class:`nnx.paradigms.offline_distillation.Measure` (no name or note)."""

    name: str
    value: Optional[float]
    denominator: int
    reason: Optional[str] = None
    note: Optional[str] = None

    @property
    def unit(self) -> str:
        """The metric's unit (for example ``"nats per row"`` for ``nll``)."""
        return UNITS[self.name]

    def state(self) -> dict[str, Any]:
        """``value`` (a non-finite one as the string ``"Infinity"``, ``"-Infinity"`` or ``"NaN"``), ``denominator``,
        ``reason`` and ``unit``, plus ``note`` only when it is set."""
        state = {
            "value": _json_number(self.value),
            "denominator": self.denominator,
            "reason": self.reason,
            "unit": self.unit,
        }
        if self.note is not None:  # emitted only when set: earlier reports keep their shape
            state["note"] = self.note
        return state


def _json_number(value: Optional[float]) -> Any:
    """A number for strict JSON (and the CSV): a non-finite value as the
    string ``"Infinity"`` / ``"-Infinity"`` / ``"NaN"``."""
    if value is None or math.isfinite(value):
        return value
    return "Infinity" if value > 0 else ("-Infinity" if value < 0 else "NaN")


@dataclass(frozen=True)
class Coverage:
    """How the samples of a slice joined their records: ``eligible`` (one
    answered record with the sample's digest), ``missing`` (no record),
    ``duplicate`` (several), ``mismatched`` (a record for another question
    digest), ``invalid`` (an answered record that does not fit its question:
    options in another order or set, a Boolean answer for a Choice),
    ``unsupported`` and ``failed`` (with their reasons). Records for no
    sample are the report's ``extra`` count. ``reasons`` is read-only."""

    samples: int
    eligible: int
    missing: int
    duplicate: int
    mismatched: int
    invalid: int
    unsupported: int
    failed: int
    reasons: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", _snapshot(self.reasons, "Coverage.reasons"))

    def state(self) -> dict[str, Any]:
        """Every count, and ``reasons`` sorted by reason, as plain JSON."""
        return {
            "samples": self.samples,
            "eligible": self.eligible,
            "missing": self.missing,
            "duplicate": self.duplicate,
            "mismatched": self.mismatched,
            "invalid": self.invalid,
            "unsupported": self.unsupported,
            "failed": self.failed,
            "reasons": dict(sorted(self.reasons.items())),
        }


@dataclass(frozen=True)
class SliceReport:
    """One slice: its coverage, every metric (a read-only mapping) and the
    reliability bins."""

    name: str
    coverage: Coverage
    metrics: Mapping[str, MetricValue]
    bins: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _snapshot(self.metrics, "SliceReport.metrics"))

    def state(self) -> dict[str, Any]:
        """The slice as plain JSON: its coverage, every metric in the report's metric order and the reliability bins."""
        return {
            "coverage": self.coverage.state(),
            "metrics": {name: self.metrics[name].state() for name in METRICS},
            "bins": [b.state() for b in self.bins],
        }


@dataclass(frozen=True)
class Resources:
    """How cost was obtained — every field ``None`` unless declared.

    ``source`` is ``"measured"`` (timed here; ``hardware`` is then required)
    or ``"supplied"`` (reported by someone else); ``timing_boundary`` says
    what the time covers (for example ``"provider.decide calls only"``)."""

    warmup: Optional[int] = None
    hardware: Optional[str] = None
    timing_boundary: Optional[str] = None
    concurrency: Optional[int] = None
    batch_count: Optional[int] = None
    seconds: Optional[float] = None
    source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source not in (None, "measured", "supplied"):
            raise BenchmarkError(f"Resources.source must be 'measured', 'supplied' or None, got {self.source!r}")
        if self.source == "measured" and not self.hardware:
            raise BenchmarkError("measured resources need the hardware they were measured on")
        if self.seconds is not None:
            if self.source is None:
                raise BenchmarkError("a time needs its source: 'measured' or 'supplied'")
            seconds = _real(self.seconds)
            if seconds is None or not (math.isfinite(seconds) and seconds >= 0):
                raise BenchmarkError(f"Resources.seconds must be a finite number >= 0, got {self.seconds!r}")
            object.__setattr__(self, "seconds", seconds)  # a builtin float: the report stays JSON
        for name in ("warmup", "concurrency", "batch_count"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _count(value, f"Resources.{name}", minimum=0))
        for name in ("hardware", "timing_boundary"):
            _text(getattr(self, name), f"Resources.{name}", optional=True)

    def state(self) -> dict[str, Any]:
        """Every field as plain JSON, ``None`` where it was not declared."""
        return {
            "warmup": self.warmup,
            "hardware": self.hardware,
            "timing_boundary": self.timing_boundary,
            "concurrency": self.concurrency,
            "batch_count": self.batch_count,
            "seconds": self.seconds,
            "source": self.source,
        }


@dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval of one metric, resampling the
    declared grouping units (``unit="group"``) with ``seed``. ``degenerate``
    flags an interval that carries no spread information: fewer than two
    units, every resample giving the same value, bounds that coincide
    (``low == high``) while the resamples still vary, or a non-finite
    bound."""

    metric: str
    estimate: Optional[float]
    low: Optional[float]
    high: Optional[float]
    level: float
    seed: int
    resamples: int
    units: int
    degenerate: bool
    unit: str = "group"
    method: str = "percentile bootstrap, grouping units resampled with replacement"
    reason: Optional[str] = None

    def state(self) -> dict[str, Any]:
        """Strict JSON: a non-finite bound is written as MetricValue writes it."""
        state = {name: getattr(self, name) for name in self.__dataclass_fields__}
        for name in ("estimate", "low", "high"):
            state[name] = _json_number(state[name])
        return state


# --- the report ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkReport:
    """A replayed benchmark: the split and metric identity, every slice's
    coverage, metrics and bins, and the declared :class:`Resources`.
    ``metric_identity`` (its ``metrics`` list a tuple) and ``slices`` are
    read-only, so a report cannot drift from its exports and equal reports
    hash equal; ``state()`` gives the plain JSON."""

    split: str
    provider: Optional[str]
    metric_identity: Mapping[str, Any]
    slices: Mapping[str, SliceReport]
    resources: Resources = field(default_factory=Resources)
    extra: int = 0  # records for no sample (benchmark-wide)
    # a digest of the samples' ids, questions, inputs, labels and slicing; None when an input has no stable digest
    sample_set: Optional[str] = None
    revisions: tuple[str, ...] = ()  # the distinct model revisions of the records scored
    prompt_identities: tuple[str, ...] = ()  # the distinct prompt identities of the records scored

    def __post_init__(self) -> None:
        identity = _snapshot(self.metric_identity, "BenchmarkReport.metric_identity", deep=True)
        object.__setattr__(self, "metric_identity", identity)
        object.__setattr__(self, "slices", _snapshot(self.slices, "BenchmarkReport.slices"))
        for name in ("revisions", "prompt_identities"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or any(not isinstance(v, str) or not v for v in values):
                raise BenchmarkError(f"BenchmarkReport.{name} must be a sequence of non-empty strings, got {values!r}")
            object.__setattr__(self, name, tuple(sorted(set(values))))

    def state(self) -> dict[str, Any]:
        """The report as plain JSON (``nnx.decision-benchmark/1``): the form :meth:`to_json` writes, :meth:`save` stores
        and :func:`compare_reports` compares."""
        state = {
            "format": FORMAT,
            "report_version": REPORT_VERSION,
            "split": self.split,
            "provider": self.provider,
            "metric_identity": _plain(self.metric_identity),
            "extra": self.extra,
            "sample_set": self.sample_set,
            "resources": self.resources.state(),
            "slices": {name: report.state() for name, report in self.slices.items()},
        }
        # Omitted when empty (no record carried one), so reports without them keep their shape.
        for name in ("revisions", "prompt_identities"):
            if getattr(self, name):
                state[name] = list(getattr(self, name))
        return state

    def to_json(self) -> str:
        """:meth:`state` as strict JSON text (sorted keys, two-space indent, no NaN), ending in a newline."""
        return json.dumps(self.state(), sort_keys=True, indent=2, allow_nan=False) + "\n"

    def csv_rows(self) -> list[dict[str, Any]]:
        """One row per slice and metric: value, unit, denominator, the
        unavailable reason, an available value's note, every coverage count of the slice (samples,
        eligible, failed, unsupported, missing, duplicate, mismatched,
        invalid — they add up to the slice's samples) and the report's
        ``extra`` records. A non-finite value is written as in the JSON."""
        rows = []
        for name, report in self.slices.items():
            coverage = report.coverage
            for metric in METRICS:
                value = report.metrics[metric]
                rows.append(
                    {
                        "slice": name,
                        "metric": metric,
                        "value": "" if value.value is None else _csv_number(value.value),
                        "unit": value.unit,
                        "denominator": value.denominator,
                        "unavailable": value.reason or "",
                        "note": value.note or "",
                        "samples": coverage.samples,
                        "eligible": coverage.eligible,
                        "failed": coverage.failed,
                        "unsupported": coverage.unsupported,
                        "missing": coverage.missing,
                        "duplicate": coverage.duplicate,
                        "mismatched": coverage.mismatched,
                        "invalid": coverage.invalid,
                        "extra": self.extra,
                    }
                )
        return rows

    def to_csv(self) -> str:
        """:meth:`csv_rows` as CSV text with a header row."""
        buffer = io.StringIO()
        fields = ["slice", "metric", "value", "unit", "denominator", "unavailable", "note", "samples", "eligible"]
        fields += ["failed"]
        fields += ["unsupported", "missing", "duplicate", "mismatched", "invalid", "extra"]
        writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.csv_rows())
        return buffer.getvalue()

    def text(self) -> str:
        """A plain-text summary: a header line, then per slice its coverage counts, failure reasons and every metric
        with its denominator and unit (``unavailable`` with the reason when it has no value), then the declared
        resources."""
        lines = [f"{FORMAT} split={self.split} provider={self.provider or 'unknown'} extra_records={self.extra}"]
        for name, report in self.slices.items():
            c = report.coverage
            lines.append(
                f"[{name}] samples={c.samples} eligible={c.eligible} failed={c.failed} unsupported={c.unsupported}"
                f" missing={c.missing} duplicate={c.duplicate} mismatched={c.mismatched} invalid={c.invalid}"
            )
            for reason, count in sorted(c.reasons.items()):
                lines.append(f"    {count} x {reason}")
            for metric in METRICS:
                value = report.metrics[metric]
                if value.value is None:
                    lines.append(f"    {metric}: unavailable ({value.reason}; n={value.denominator}) [{value.unit}]")
                else:
                    note = f"; {value.note}" if value.note else ""
                    lines.append(
                        f"    {metric}: {_csv_number(value.value)} (n={value.denominator}{note}) [{value.unit}]"
                    )
        resources = {k: v for k, v in self.resources.state().items() if v is not None}
        lines.append(f"resources: {resources or 'not measured'}")
        return "\n".join(lines) + "\n"

    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        """Write the JSON report atomically (serialized first: a report that
        cannot be written never replaces an existing file)."""
        atomic_write(path, self.to_json(), plain_mode=True)

    @staticmethod
    def load_state(path: Union[str, os.PathLike[str]]) -> dict[str, Any]:
        """A saved report's JSON state (for :func:`compare_reports`)."""

        try:
            state = parse_json(read_text(path, "report", BenchmarkError), "report", BenchmarkError)
        except BenchmarkError as error:
            raise BenchmarkError(f"{os.fspath(path)}: {error}") from error
        if not isinstance(state, Mapping) or state.get("format") != FORMAT:
            raise BenchmarkError(f"{os.fspath(path)} is not a {FORMAT} report")
        return dict(state)


def _csv_number(value: float) -> str:
    encoded = _json_number(value)
    return encoded if isinstance(encoded, str) else repr(float(value))


def _report_state(report: Any) -> dict[str, Any]:
    state = report.state() if isinstance(report, BenchmarkReport) else report
    if not isinstance(state, Mapping) or state.get("format") != FORMAT:
        raise BenchmarkError(f"not a {FORMAT} report")
    missing = sorted({"split", "metric_identity", "slices"} - set(state))
    if missing or not isinstance(state["slices"], Mapping):
        raise BenchmarkError(f"a {FORMAT} report needs split, metric_identity and slices; missing {missing}")
    version = state.get("report_version", 1)
    if isinstance(version, bool) or version not in (1, REPORT_VERSION):
        raise BenchmarkError(f"a {FORMAT} report has report_version 1 (absent) or {REPORT_VERSION}, got {version!r}")
    return {**state, "report_version": version}


def compare_reports(
    a: Union[BenchmarkReport, Mapping[str, Any]],
    b: Union[BenchmarkReport, Mapping[str, Any]],
    *,
    same_records: bool = True,
) -> dict[str, dict[str, Optional[float]]]:
    """``b - a`` per slice and metric, for two reports of the same split and
    metric identity and — when both record it — the same sample set (a
    :class:`BenchmarkReport` or a saved report's state). With
    ``same_records=True`` (the default) the scored records must also carry
    the same model revisions and prompt identities; ``same_records=False``
    skips that check, to compare two models or two prompts on the same
    samples. Anything else raises :class:`BenchmarkError`. A metric
    unavailable on either side has no delta (``None``). Nor has one that is
    not finite on either side, such as an exact NLL of ``+inf``: read the two
    reports' own values, or pass ``epsilon=`` to :func:`evaluate` for a
    finite NLL.

    A report saved before ``report_version`` 2 (NNx 0.5.0 or earlier) did not
    digest sample inputs or record revisions and prompt identities: compared
    with a newer report, only the split and metric identity are checked,
    with a ``UserWarning``. Two such reports are checked as NNx 0.5.0
    checked them."""
    if not isinstance(same_records, bool):
        raise BenchmarkError(f"same_records must be a bool, got {same_records!r}")
    left, right = _report_state(a), _report_state(b)
    if left["split"] != right["split"]:
        raise BenchmarkError(f"the reports cover different splits: {left['split']!r} and {right['split']!r}")
    if left["metric_identity"] != right["metric_identity"]:
        raise BenchmarkError(
            f"the reports use different metric identities: {left['metric_identity']} and {right['metric_identity']}"
        )
    if left["report_version"] != right["report_version"]:
        # A report saved before report_version 2 (NNx 0.5.0) digested no sample inputs and recorded no revisions or
        # prompt identities: neither is comparable with a newer report's, so only the checks above apply.
        warnings.warn(
            "compare_reports: one report was saved before NNx recorded sample inputs and revisions; "
            "only its split and metric identity are compared",
            UserWarning,
            stacklevel=2,
        )
    else:
        sets = (left.get("sample_set"), right.get("sample_set"))
        if None not in sets and sets[0] != sets[1]:
            raise BenchmarkError(
                f"the reports scored different samples of split {left['split']!r}: {sets[0]} and {sets[1]}"
            )
        if same_records:
            # A report without the key recorded no revision or prompt, which is the same as none.
            for key, what in (("revisions", "model revisions"), ("prompt_identities", "prompt identities")):
                recorded = (list(left.get(key) or []), list(right.get(key) or []))
                if recorded[0] != recorded[1]:
                    raise BenchmarkError(f"the reports scored with different {what}: {recorded[0]} and {recorded[1]}")
    deltas: dict[str, dict[str, Optional[float]]] = {}
    for name in sorted(set(left["slices"]) & set(right["slices"])):
        row = {}
        for metric in METRICS:
            try:
                x = left["slices"][name]["metrics"][metric]["value"]
                y = right["slices"][name]["metrics"][metric]["value"]
            except (KeyError, TypeError) as error:
                raise BenchmarkError(f"slice {name!r} has no {metric!r} value in one of the reports") from error
            try:
                finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y))
            except OverflowError as error:  # an integer too large for a float in a saved report
                raise BenchmarkError(
                    f"slice {name!r}'s {metric!r} value in one of the reports is too large for a float"
                ) from error
            row[metric] = float(y) - float(x) if finite else None
        deltas[name] = row
    return deltas
