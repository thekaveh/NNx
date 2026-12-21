"""Decision providers: declared capabilities, the provider protocol and the
fixed-head NNx adapter."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Protocol, Union, runtime_checkable

import numpy as np

from .._probability import class_labels
from .._validation import checked, require_count, required_text
from .schema import (
    Boolean,
    Choice,
    DecisionResult,
    InvalidDecisionRequest,
    ProviderFailure,
    Score,
    UnsupportedCapability,
    validate_response,
)

# Set while a synchronous entry point (DecisionJob.run, benchmark.collect)
# runs, so a provider's check() can refuse what only its async path serves
# before a call is counted, even inside an event loop (a notebook cell). It
# holds the loop the entry point was called from (None outside one): a loop
# a provider starts itself (asyncio.run inside decide) is not synchronous.
_NOT_SYNCHRONOUS = object()
_SYNC_CALLER: ContextVar[Any] = ContextVar("nnx_decisions_sync_caller", default=_NOT_SYNCHRONOUS)


def _running_loop() -> Any:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _synchronous_caller() -> bool:
    """Whether the current code runs directly under a synchronous entry point."""
    return _SYNC_CALLER.get() is _running_loop()


def _synchronous(function: Any) -> Any:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _SYNC_CALLER.set(_running_loop())
        try:
            return function(*args, **kwargs)
        finally:
            _SYNC_CALLER.reset(token)

    return wrapper


if TYPE_CHECKING:
    from ..nn.nn_model import NNModel

__all__ = ["Capabilities", "DecisionProvider", "FixedHeadProvider"]

Question = Union[Choice, Boolean, Score]


def _check_max_batch(max_batch: Any) -> None:
    if max_batch is not None:
        checked(
            require_count,
            max_batch,
            "max_batch",
            owner="nnx.decisions.providers",
            error=InvalidDecisionRequest,
            minimum=1,
        )


def _check_name(name: Any) -> None:
    required_text(name, "a provider name", error=InvalidDecisionRequest, strip=False)


@dataclass(frozen=True)
class Capabilities:
    """What a provider declares it can do. :meth:`check` rejects anything
    else with :class:`UnsupportedCapability` before any model call or
    network I/O.

    Attributes:
        primitives: the decision kinds it answers (``"choice"``,
            ``"boolean"``, ``"score"``).
        modalities: the input kinds it reads (e.g. ``"tensor"``,
            ``"text"``).
        dynamic_labels: whether a request may bring any option set; ``False``
            means the options must map exactly onto ``labels``.
        labels: the fixed label space when ``dynamic_labels`` is ``False``;
            ``None`` declares none, so option sets are not checked.
        max_batch: the most inputs per call (``None``: unbounded).
        inference / training / export: whether the backend can answer, be
            trained and be exported. A hosted provider declares inference
            only.
    """

    primitives: frozenset[str]
    modalities: frozenset[str]
    dynamic_labels: bool = False
    labels: Optional[tuple[str, ...]] = None
    max_batch: Optional[int] = None
    inference: bool = True
    training: bool = False
    export: bool = False

    def __post_init__(self) -> None:
        # A string is one value, not a set of its characters.
        for name in ("primitives", "modalities", "labels"):
            if isinstance(getattr(self, name), (str, bytes)):
                raise InvalidDecisionRequest(
                    f"Capabilities.{name} must be a collection, not the string {getattr(self, name)!r}"
                )
        object.__setattr__(self, "primitives", frozenset(self.primitives))
        object.__setattr__(self, "modalities", frozenset(self.modalities))
        unknown = sorted(self.primitives - {"choice", "boolean", "score"})
        if unknown:
            raise InvalidDecisionRequest(f"unknown primitives {unknown}: a provider answers choice, boolean or score")
        if self.labels is not None:
            object.__setattr__(self, "labels", tuple(self.labels))
        for name in ("dynamic_labels", "inference", "training", "export"):
            if not isinstance(getattr(self, name), bool):
                raise InvalidDecisionRequest(f"Capabilities.{name} must be a bool, got {getattr(self, name)!r}")
        _check_max_batch(self.max_batch)

    def check(
        self,
        question: Question,
        *,
        modality: str,
        batch_size: int,
        label_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Raise :class:`UnsupportedCapability` unless this provider serves
        ``question`` for a batch of ``batch_size`` ``modality`` inputs.

        Without dynamic labels, a Choice's or Score's ids — or ``label_ids``,
        the provider's own mapping of them — must be exactly the declared
        ``labels``, in any order."""
        if not self.inference:
            raise UnsupportedCapability("this provider declares no inference capability")
        if question.kind not in self.primitives:
            raise UnsupportedCapability(
                f"this provider answers {sorted(self.primitives)} questions, not {question.kind!r}"
            )
        if modality not in self.modalities:
            raise UnsupportedCapability(f"this provider reads {sorted(self.modalities)} inputs, not {modality!r}")
        if self.max_batch is not None and batch_size > self.max_batch:
            raise UnsupportedCapability(f"batch of {batch_size} exceeds this provider's max_batch={self.max_batch}")
        if self.dynamic_labels or self.labels is None or not isinstance(question, (Choice, Score)):
            return
        ids = list(question.option_ids if label_ids is None else label_ids)
        unseen = [label for label in ids if label not in self.labels]
        if unseen:
            raise UnsupportedCapability(f"unseen labels {unseen}: this provider only knows {list(self.labels)}")
        missing = [label for label in self.labels if label not in ids]
        if missing:
            raise UnsupportedCapability(
                f"the request must cover the exact label space {list(self.labels)}; missing {missing}"
            )


@runtime_checkable
class DecisionProvider(Protocol):
    """Anything that answers typed decision questions: it declares
    :class:`Capabilities` and answers one question for a batch of inputs
    with validated results, one per input."""

    def capabilities(self) -> Capabilities:
        """What this provider declares it can answer (:class:`Capabilities`), checked before any model call or network
        I/O."""
        ...

    def decide(self, question: Question, inputs: Any) -> list[DecisionResult]:
        """Answer ``question`` for every row of ``inputs``: one validated result per input, in input order."""
        ...


def _batch(inputs: Any) -> tuple[str, int]:
    """Modality and batch size of a local model's inputs."""
    first = inputs[0] if isinstance(inputs, tuple) and inputs else inputs
    import torch

    if isinstance(first, (torch.Tensor, np.ndarray)) and getattr(first, "ndim", 0) >= 1:
        return "tensor", int(first.shape[0])
    raise UnsupportedCapability(
        f"a fixed-head provider reads tensor inputs (a tensor, an array or a tuple of them), got {type(inputs).__name__}"
    )


def _input_modality(inputs: Any) -> Optional[str]:
    """``"text"`` for a list of strings, ``"tensor"`` for a tensor or an
    array, read from the first part of several inputs (a tuple), else
    ``None``: unknown, the provider's to judge."""
    first = inputs[0] if isinstance(inputs, tuple) and inputs else inputs
    if isinstance(first, list) and first and all(isinstance(item, str) for item in first):
        return "text"
    if isinstance(first, np.ndarray) or (hasattr(first, "detach") and hasattr(first, "dtype")):
        return "tensor"
    return None


def _refuse_hinge(loss_fn: Any) -> None:
    """Raise :class:`UnsupportedCapability` for a hinge ``loss_fn``, with or
    without a task: no loss_fn or TaskSpec turns a margin score into a
    probability, so the refusal names no remedy."""
    import torch

    nn = torch.nn
    if isinstance(loss_fn, (nn.MultiLabelMarginLoss, nn.MultiMarginLoss)):
        hinge = "multilabel" if isinstance(loss_fn, nn.MultiLabelMarginLoss) else "multi-class"
        raise UnsupportedCapability(
            f"a {type(loss_fn).__name__} head is a {hinge} hinge: its outputs are margin scores, not logits, so no "
            "softmax or sigmoid of them is a probability and it justifies no decision primitive"
        )


def _taskless_head_kind(loss_fn: Any) -> str:
    """The head kind a loss trains when the model declares no task —
    ``"categorical"``, ``"multilabel"`` or ``"regression"``, as a task's kind.
    Only the losses below name one: any other raises
    :class:`UnsupportedCapability` (#530), since nothing says what its
    outputs mean and a softmax of them is no distribution the head gives.
    The hinges are refused before this, by :func:`_refuse_hinge`."""
    import torch

    nn = torch.nn
    if isinstance(loss_fn, (nn.CrossEntropyLoss, nn.NLLLoss)):
        return "categorical"
    # Logistic losses (BCEWithLogitsLoss's objective): the sigmoid of each
    # output is the probability the head was trained to give.
    if isinstance(loss_fn, (nn.BCEWithLogitsLoss, nn.MultiLabelSoftMarginLoss, nn.SoftMarginLoss)):
        return "multilabel"
    regression = (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss, nn.PoissonNLLLoss, nn.GaussianNLLLoss)
    if isinstance(loss_fn, regression):
        return "regression"
    raise UnsupportedCapability(
        f"without a task, a {type(loss_fn).__name__} head's outputs have no known meaning: FixedHeadProvider reads "
        "softmax logits from a CrossEntropyLoss or NLLLoss head and sigmoid logits from a BCEWithLogitsLoss, "
        "MultiLabelSoftMarginLoss or SoftMarginLoss one. For logits trained with another loss (a focal loss, say), "
        "set model.loss_fn to the matching CrossEntropyLoss, NLLLoss or BCEWithLogitsLoss before wrapping it. A "
        "declared TaskSpec also names the head's kind, but that task's train() and evaluate() accept only its own "
        "losses"
    )


def _head_width(model: Any, spec: Any) -> Optional[int]:
    """The head's output width when it is known without running the model
    (a task's count, else a built-in net's ``output_dim``)."""
    width = getattr(spec, "num_outputs", None)
    if width is None:
        width = getattr(getattr(model, "net_params", None), "output_dim", None)
    return None if width is None else int(width)


@dataclass
class FixedHeadProvider:
    """A trained NNx classifier as a decision provider.

    The head fixes the label space and the primitives it justifies: a
    categorical head (softmax over its classes) answers :class:`Choice` —
    and :class:`Score` when constructed with ``ordinal=True``, whose levels
    must then follow the head's class order — and a single-logit Bernoulli
    head (``BCEWithLogitsLoss`` or another logistic loss without a task, or
    a one-output multilabel task) answers one :class:`Boolean`:
    ``question``, the one it was trained for. Its single probability is
    bound to no prompt, so any other Boolean (another digest) raises
    :class:`UnsupportedCapability` before :attr:`model_calls` advances. A
    regression head justifies no primitive.

    The model's ``TaskSpec`` names the head's kind. Without one,
    ``model.loss_fn`` does, and only for the losses NNx knows:
    ``CrossEntropyLoss`` and ``NLLLoss`` train a categorical head;
    ``BCEWithLogitsLoss``, ``MultiLabelSoftMarginLoss`` and
    ``SoftMarginLoss`` (one logistic objective) a Bernoulli one;
    ``MSELoss``, ``L1Loss``, ``SmoothL1Loss``, ``HuberLoss``,
    ``PoissonNLLLoss`` and ``GaussianNLLLoss`` a regression one. Any other
    task-less loss raises :class:`UnsupportedCapability` at construction
    instead of being served as a softmax. That covers custom losses: for
    logits trained with one (a focal loss, say), set ``model.loss_fn`` to the
    matching ``CrossEntropyLoss``, ``NLLLoss`` or ``BCEWithLogitsLoss``. A
    declared ``TaskSpec`` also names the head's kind, but that task's
    ``train()`` and ``evaluate()`` accept only its own losses. Two kinds of
    head are refused with or without a task: a ``BCELoss`` head, which
    outputs probabilities, not logits, and a hinge (``MultiMarginLoss`` or
    ``MultiLabelMarginLoss``) head, whose margin scores are no probabilities.

    Probabilities come from the model's ``predict_proba``,
    which evaluates in eval mode and restores every submodule's
    training mode; they are computed in float64 from the returned logits,
    so half-precision models meet the ``1e-6`` tolerance.

    A request's option ids must be exactly the head's ``labels`` (in any
    order), or ``option_map`` must map them one-to-one onto the labels; an
    unseen or missing label raises :class:`UnsupportedCapability` before
    :attr:`model_calls` advances. A label count that does not fit the head
    is rejected at construction when the head's width is known (a task's
    count or a built-in net's ``output_dim``), otherwise with
    :class:`InvalidDecisionRequest` on the first call. Results come back in
    the request's option order with each row's logits (a copy) as ``raw``;
    an empty batch returns ``[]`` without calling the model.

    Args:
        model: the trained :class:`~nnx.NNModel`.
        labels: one name per output class, in column order (unique,
            non-empty strings in a sequence, NumPy array or pandas
            ``Index``; a string, mapping, set or iterator, such as a
            generator, is refused); defaults to the model's ``TaskSpec``
            labels, and must equal them when both exist.
        option_map: request option id → head label (a bijection);
            categorical heads only.
        ordinal: whether the class order is meaningful (enables Score);
            categorical heads only.
        max_batch: the most inputs per call.
        name: the provider name recorded on results.
        question: the :class:`Boolean` a Bernoulli head was trained to
            answer — required for one, refused for a categorical head
            (which answers by its labels).
    """

    model: NNModel
    labels: Optional[Sequence[str]] = None
    option_map: Optional[Mapping[str, str]] = None
    ordinal: bool = False
    max_batch: Optional[int] = None
    name: str = "nnx.fixed_head"
    question: Optional[Boolean] = None
    model_calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        import torch

        # Configuration fails here, as a decision error, not at the first call.
        _check_max_batch(self.max_batch)
        if not isinstance(self.ordinal, bool):
            raise InvalidDecisionRequest(f"ordinal must be a bool, got {self.ordinal!r}")
        _check_name(self.name)
        adapter = getattr(self.model, "task_adapter", None)
        spec = getattr(adapter, "spec", None)
        kind = getattr(spec, "kind", None)
        if isinstance(self.model.loss_fn, torch.nn.BCELoss):
            # With or without a task (every task's loss check refuses it): the
            # head emits probabilities, which this provider would squash again.
            raise UnsupportedCapability(
                "a BCELoss head outputs probabilities, not logits, so no softmax or sigmoid of them is a probability "
                "it gives: wrap the net without its final sigmoid and set a BCEWithLogitsLoss loss_fn"
            )
        # Also with a task, whose loss check refuses a hinge at train() and
        # evaluate() but not one set on model.loss_fn after training.
        _refuse_hinge(self.model.loss_fn)
        if kind is None:
            kind = _taskless_head_kind(self.model.loss_fn)
        if kind in ("regression", "quantile"):
            # A regression loss without a task still trains a regression head:
            # a softmax of its outputs is no probability distribution.
            raise UnsupportedCapability(f"a {kind} head justifies no decision primitive")
        task_labels = getattr(spec, "labels", None)
        # The shared rule: a string is one name, not its characters, and a
        # set's order — the label-to-column binding — can change between processes.
        labels = None if self.labels is None else class_labels(self.labels, error=InvalidDecisionRequest, minimum=0)
        if labels is not None and task_labels is not None and labels != tuple(task_labels):
            raise InvalidDecisionRequest(f"labels {labels} disagree with the model's task labels {tuple(task_labels)}")
        if labels is None and task_labels is not None:
            labels = tuple(task_labels)
        width = _head_width(self.model, spec)
        bernoulli = kind == "multilabel" or isinstance(self.model.loss_fn, torch.nn.BCEWithLogitsLoss)
        if bernoulli:
            if width not in (None, 1) or (labels is not None and len(labels) != 1):
                raise UnsupportedCapability(
                    "a multi-output Bernoulli head justifies no single decision; use a one-output head for Boolean"
                )
            if self.question is None:
                raise InvalidDecisionRequest(
                    "a Bernoulli head needs the Boolean it answers: pass question=Boolean(...), the question it was "
                    "trained for (its one probability is bound to no prompt)"
                )
            if not isinstance(self.question, Boolean):
                raise InvalidDecisionRequest(f"question must be a Boolean, got {type(self.question).__name__}")
            if self.ordinal or self.option_map is not None:  # a Boolean has no options to order or map
                raise InvalidDecisionRequest(
                    "ordinal= and option_map= apply to a categorical head, not a Bernoulli one"
                )
            self._head = "bernoulli"
            self.labels = labels
            return
        self._head = "categorical"
        if self.question is not None:
            raise InvalidDecisionRequest(
                "question= binds a Bernoulli head to its Boolean; a categorical head answers by its labels "
                "(or option_map)"
            )
        if labels is None:
            raise InvalidDecisionRequest(
                "a categorical head needs its label space: pass labels=(...) (one per output class) or declare "
                "TaskSpec.categorical(..., labels=...)"
            )
        if len(labels) < 2:
            raise InvalidDecisionRequest(f"labels must be 2+ unique non-empty strings, got {labels!r}")
        if width is not None and width != len(labels):
            raise InvalidDecisionRequest(f"{len(labels)} labels for a head with {width} output classes")
        self.labels = labels
        if self.option_map is not None:
            mapped = list(self.option_map.values())
            if len(set(mapped)) != len(mapped) or set(mapped) != set(labels):
                raise InvalidDecisionRequest(
                    f"option_map must be a bijection onto the head's labels {list(labels)}, got {dict(self.option_map)}"
                )

    def capabilities(self) -> Capabilities:
        """Boolean for a Bernoulli head, Choice (and Score when ``ordinal=True``) for a categorical one, over tensor
        inputs, with the head's ``labels`` as the fixed label space and ``max_batch`` as given; training and export are
        available (the wrapped ``NNModel`` trains and exports)."""
        if self._head == "bernoulli":
            primitives = frozenset({"boolean"})
        else:
            primitives = frozenset({"choice", "score"} if self.ordinal else {"choice"})
        return Capabilities(
            primitives=primitives,
            modalities=frozenset({"tensor"}),
            dynamic_labels=False,
            labels=None if self.labels is None else tuple(self.labels),
            max_batch=self.max_batch,
            inference=True,
            training=True,  # the local NNModel trains (NNModel.train) ...
            export=True,  # ... and exports (to_onnx, save_pretrained)
        )

    def _head_labels(self, question: Question) -> Optional[list[str]]:
        """Each option's head label, in the request's order (``None`` for a
        Boolean); unmapped ids raise before any model call."""
        if not isinstance(question, (Choice, Score)):
            return None
        if self.option_map is None:
            return list(question.option_ids)
        unseen = [option_id for option_id in question.option_ids if option_id not in self.option_map]
        if unseen:
            raise UnsupportedCapability(f"unseen option ids {unseen}: option_map maps {sorted(self.option_map)}")
        return [self.option_map[option_id] for option_id in question.option_ids]

    def check(self, question: Question, inputs: Any) -> None:
        """Every check :meth:`decide` makes before calling the model — the
        question, the inputs' modality and batch size, and the label space
        (through ``option_map``) or a Boolean's identity (its digest) — so a
        caller (a decision job) can validate a request without calling the
        model."""
        if not isinstance(question, (Choice, Boolean, Score)):
            raise InvalidDecisionRequest(f"not a decision question: {type(question).__name__}")
        modality, batch_size = _batch(inputs)
        head_labels = self._head_labels(question)
        caps = self.capabilities()
        caps.check(question, modality=modality, batch_size=batch_size, label_ids=head_labels)
        bound = self.question
        if isinstance(question, Boolean) and bound is not None and question.digest() != bound.digest():
            raise UnsupportedCapability(
                f"this head answers only the Boolean it was trained for, {bound.prompt!r}; not {question.prompt!r}"
            )
        if isinstance(question, Score) and head_labels != list(caps.labels or ()):
            raise UnsupportedCapability(
                f"a Score's levels must follow the head's class order {list(caps.labels or ())}; got {head_labels}"
            )

    def decide(self, question: Question, inputs: Any) -> list[DecisionResult]:
        """Answer ``question`` for every row of ``inputs`` (a tensor, an
        array or a tuple of them)."""
        self.check(question, inputs)
        _, batch_size = _batch(inputs)
        head_labels = self._head_labels(question)
        caps = self.capabilities()
        if batch_size == 0:
            return []

        from ..prediction import (
            NonFiniteLogitsError,
            PredictionValidationError,
            ProbabilitySpec,
            prediction_from_logits,
        )

        kind = "bernoulli" if self._head == "bernoulli" else "categorical"
        spec = ProbabilitySpec(kind=kind, class_axis=1, labels=caps.labels)
        self.model_calls += 1
        try:
            prediction = self.model.predict_proba(inputs, spec)
        except NonFiniteLogitsError as error:  # the backend failed on a valid request
            raise ProviderFailure(f"{self.name}: the model produced non-finite logits: {error}") from error
        except PredictionValidationError as error:
            raise InvalidDecisionRequest(f"{self.name}: the head's output does not fit its labels: {error}") from error
        except Exception as error:  # the backend failed on a valid, supported request
            raise ProviderFailure(f"{self.name}: the model failed to predict: {error}") from error
        logits = np.asarray(prediction.logits)
        # Known only once the head ran (its width was unknown at construction):
        # a misconfigured adapter on either path.
        if kind == "bernoulli" and (logits.ndim != 2 or logits.shape[1] != 1):
            raise InvalidDecisionRequest(
                f"a Boolean needs a one-output head; this head produced shape {tuple(logits.shape)}"
            )
        if logits.ndim != 2:
            raise InvalidDecisionRequest(
                f"a categorical head must produce (rows, classes) logits; this head produced shape {tuple(logits.shape)}"
            )
        # Recomputed in float64 so half-precision logits still sum to 1 within 1e-6.
        probabilities = np.asarray(prediction_from_logits(logits.astype(np.float64), spec).probabilities)
        columns = None if head_labels is None else [list(caps.labels or ()).index(label) for label in head_labels]
        option_ids = question.option_ids
        results: list[DecisionResult] = []
        for row, raw in zip(probabilities, logits, strict=True):
            if columns is None:
                answer: Any = float(row[0])
            else:
                answer = {option_id: float(row[column]) for option_id, column in zip(option_ids, columns, strict=True)}
            results.append(validate_response(question, answer, provider=self.name, raw=raw.copy()))
        return results
