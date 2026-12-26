"""Benchmark samples and their perturbations, and the constants and checks every benchmark layer shares.

Internal: import from :mod:`nnx.decisions.benchmark`."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Union

import numpy as np
import torch

from .._validation import checked, require_count, required_text
from .schema import (
    Boolean,
    Choice,
    DecisionError,
    Option,
    Score,
)

FORMAT = "nnx.decision-benchmark/1"
RECORD_FORMAT = "nnx.decision-record/1"
# 2: the sample set digests the samples' inputs, and the scored records' revisions and prompt identities are
# recorded. A report without the key (NNx 0.5.0 and earlier) is version 1.
REPORT_VERSION = 2
STATUSES = ("answered", "unsupported", "failed")
METRICS = ("accuracy", "macro_f1", "nll", "brier", "ece", "selective_coverage", "selective_risk")
UNITS = {
    "accuracy": "fraction of eligible rows",
    "macro_f1": "mean per-label F1",
    "nll": "nats per row",
    "brier": "class-summed squared error per row (0-2)",
    "ece": "fraction (count-weighted |accuracy - confidence|)",
    "selective_coverage": "fraction of eligible rows accepted",
    "selective_risk": "fraction of accepted rows incorrect",
}
Question = Union[Choice, Boolean, Score]


class BenchmarkError(DecisionError, ValueError):
    """A malformed sample, record, budget or report, or reports that cannot
    be compared."""


def _count(value: Any, field: str, **domain: Any) -> int:
    """``value`` as an integral count (:func:`nnx._validation.require_count`),
    refused as :class:`BenchmarkError`."""
    return checked(require_count, value, field, owner="nnx.decisions.benchmark", error=BenchmarkError, **domain)


def _text(value: Any, what: str, *, optional: bool = False) -> Optional[str]:
    return required_text(value, what, error=BenchmarkError, optional=optional)


def _labels(question: Question) -> tuple[str, ...]:
    return ("true", "false") if isinstance(question, Boolean) else question.option_ids


# --- samples and perturbations ------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """One benchmark item.

    Attributes:
        id: the sample id — how records join (never row position).
        question: the typed question; its digest is the schema identity.
        input: what the provider reads for this sample (a text, a tensor
            row, an array row).
        label: the true option id (Choice / Score) or ``True`` / ``False``
            (Boolean).
        family: the task family.
        heldout: whether the family is held out (reported apart from
            in-family rows).
        group: the grouping unit intervals resample (default: the id).
        perturbation: what produced this sample from another (``None``:
            an original).
    """

    id: str
    question: Question
    input: Any
    label: Union[str, bool]
    family: str = "default"
    heldout: bool = False
    group: Optional[str] = None
    perturbation: Optional[str] = None

    def __post_init__(self) -> None:
        _text(self.id, "Sample.id")
        if not isinstance(self.question, (Choice, Boolean, Score)):
            raise BenchmarkError(f"Sample.question must be a Choice, Boolean or Score, got {self.question!r}")
        if isinstance(self.question, Boolean):
            if not isinstance(self.label, bool):
                raise BenchmarkError(f"sample {self.id!r}: a Boolean's label is True or False, got {self.label!r}")
        elif self.label not in self.question.option_ids:
            raise BenchmarkError(
                f"sample {self.id!r}: label {self.label!r} is not one of {list(self.question.option_ids)}"
            )
        _text(self.family, "Sample.family")
        if not isinstance(self.heldout, bool):
            raise BenchmarkError(f"Sample.heldout must be a bool, got {self.heldout!r}")
        _text(self.group, "Sample.group", optional=True)
        _text(self.perturbation, "Sample.perturbation", optional=True)

    @property
    def digest(self) -> str:
        """The question's :meth:`~nnx.decisions.Question.digest`: the schema digest a record for this sample must
        carry."""
        return self.question.digest()

    @property
    def unit(self) -> str:
        """The grouping unit (``group``, else the id)."""
        return self.group if self.group is not None else self.id

    @property
    def true_label(self) -> str:
        """The label as an option id: a Boolean label's ``True`` / ``False`` as ``"true"`` / ``"false"``, any other
        label as given."""
        if isinstance(self.label, bool):
            return "true" if self.label else "false"
        return self.label


def _no_digest(value: Any) -> BenchmarkError:
    return BenchmarkError(
        f"an input of type {type(value).__name__} has no stable digest to derive a sample id from; pass id="
    )


def _fingerprint(value: Any) -> str:
    """A digest of an input that is the same in every process: text as
    UTF-8, a numeric array or tensor as its dtype, shape and bytes, a tuple
    (several inputs) part by part, other JSON-able values as canonical JSON.
    Anything else — a text without a UTF-8 encoding (a lone surrogate), a
    tensor whose bytes cannot be read (sparse, nested or on the meta device)
    or a value nested too deep to read included — has no stable digest: the
    caller must name the derived sample (``id=``)."""
    if isinstance(value, str):
        try:
            encoded = value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise BenchmarkError(
                f"a text input with no UTF-8 encoding (the lone surrogate {value[error.start]!r} at index "
                f"{error.start}) has no stable digest to derive a sample id from; pass id="
            ) from error
        return hashlib.sha256(encoded).hexdigest()
    if isinstance(value, tuple):
        try:
            parts = ",".join(_fingerprint(part) for part in value)
        except RecursionError as error:
            raise _no_digest(value) from error
        return hashlib.sha256(f"tuple:{parts}".encode()).hexdigest()
    if hasattr(value, "detach") and hasattr(value, "dtype"):  # a tensor
        try:
            # Resolved: a conjugate or negative view's own bytes are those of the values it negates.
            tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
            if tensor.ndim and tensor.stride(-1) != 1:  # a size-1 last dimension may keep any stride
                tensor = tensor.clone(memory_format=torch.contiguous_format)
            header = f"tensor:{tensor.dtype}:{tuple(tensor.shape)}:".encode()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes() if tensor.numel() else b""
        except RuntimeError as error:  # sparse, nested or on the meta device: no plain bytes
            raise _no_digest(value) from error
        return hashlib.sha256(header + raw).hexdigest()
    if isinstance(value, np.ndarray) and value.dtype != object:
        array = np.ascontiguousarray(value)
        return hashlib.sha256(f"array:{array.dtype.str}:{array.shape}:".encode() + array.tobytes()).hexdigest()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise _no_digest(value) from error
    return hashlib.sha256(f"json:{text}".encode()).hexdigest()


def _derived(sample: Sample, kind: str, id: Optional[str] = None, **changes: Any) -> Sample:
    """A perturbed copy: a new id (by default the original's, the kind and a
    digest of what changed, so two different perturbations of one kind never
    collide), the perturbation recorded and the original's grouping unit kept
    (so intervals resample them together)."""
    if id is None:
        question = changes.get("question", sample.question)
        change = hashlib.sha256(
            f"{question.digest()}|{_fingerprint(changes.get('input', sample.input))}|{changes.get('label', sample.label)}".encode()
        ).hexdigest()[:8]
        id = f"{sample.id}~{kind}~{change}"
    return replace(sample, id=id, perturbation=kind, group=sample.unit, **changes)


def _options(sample: Sample) -> tuple[Option, ...]:
    if isinstance(sample.question, Boolean):
        raise BenchmarkError(f"sample {sample.id!r}: a Boolean has no options to perturb")
    return sample.question.options if isinstance(sample.question, Choice) else sample.question.levels


def _with_options(sample: Sample, options: Sequence[Option]) -> Question:
    if isinstance(sample.question, Score):
        return Score(sample.question.prompt, tuple(options))
    return Choice(sample.question.prompt, tuple(options))


def permute_options(sample: Sample, order: Sequence[str], *, id: Optional[str] = None) -> Sample:
    """The same options in another order (``order``: every option id once).
    A Score's levels are ordered, so it is refused."""
    if isinstance(sample.question, Score):
        raise BenchmarkError("a Score's levels are ordered; permuting them changes the question")
    by_id = {option.id: option for option in _options(sample)}
    if sorted(order) != sorted(by_id):
        raise BenchmarkError(f"order must name every option id once: {sorted(by_id)}")
    return _derived(sample, "permutation", id, question=_with_options(sample, [by_id[i] for i in order]))


def redescribe(sample: Sample, descriptions: Mapping[str, str], *, id: Optional[str] = None) -> Sample:
    """New descriptions for some options (``id -> description``): the label
    space is the same, the text the provider sees is not."""
    options = [Option(o.id, descriptions.get(o.id, o.description)) for o in _options(sample)]
    unknown = sorted(set(descriptions) - {o.id for o in options})
    if unknown:
        raise BenchmarkError(f"no options {unknown} to redescribe")
    return _derived(sample, "new_descriptions", id, question=_with_options(sample, options))


def add_distractors(
    sample: Sample, distractors: Sequence[Union[Option, tuple[str, str]]], *, id: Optional[str] = None
) -> Sample:
    """Extra wrong options appended to a Choice."""
    if not isinstance(sample.question, Choice):
        raise BenchmarkError("distractors apply to a Choice")
    extra = [o if isinstance(o, Option) else Option(*o) for o in distractors]
    return _derived(sample, "distractors", id, question=_with_options(sample, [*_options(sample), *extra]))


def add_none_of_the_above(
    sample: Sample,
    option: Union[Option, tuple[str, str]] = ("none", "None of the above"),
    *,
    remove_label: bool = True,
    id: Optional[str] = None,
) -> Sample:
    """A none-of-the-above option; with ``remove_label`` the true option is
    removed, so none-of-the-above becomes the answer."""
    if not isinstance(sample.question, Choice):
        raise BenchmarkError("none-of-the-above applies to a Choice")
    none = option if isinstance(option, Option) else Option(*option)
    kept = [o for o in _options(sample) if not (remove_label and o.id == sample.label)]
    label = none.id if remove_label else sample.label
    return _derived(sample, "none_of_the_above", id, question=_with_options(sample, [*kept, none]), label=label)


def add_context(sample: Sample, context: str, *, kind: str = "long_context", id: Optional[str] = None) -> Sample:
    """Irrelevant context appended to a text input; ``kind`` (a non-empty
    string) names the perturbation."""
    if not isinstance(sample.input, str):
        raise BenchmarkError("context applies to a text input")
    _text(kind, "kind")  # a None kind would record the variant as an original (perturbation=None)
    return _derived(sample, kind, id, input=f"{sample.input}\n\n{_text(context, 'context')}")


def rewrite_input(sample: Sample, text: str, *, kind: str, id: Optional[str] = None) -> Sample:
    """The same question over a rewritten text input — a translation
    (``kind="multilingual"``) or an adversarial rewrite
    (``kind="adversarial"``)."""
    if not isinstance(sample.input, str):
        raise BenchmarkError("a rewrite applies to a text input")
    _text(kind, "kind")
    return _derived(sample, kind, id, input=_text(text, "text"))
