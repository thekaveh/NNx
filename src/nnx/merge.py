"""Model merging: task arithmetic, TIES and DARE.

:func:`merge` builds one model from a base model and models fine-tuned from
it, and records how in a :class:`MergeRecord`.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any, Optional, TypeVar, cast

import torch

from .benchmarking import _weights_digest
from .nn.nn_model import NNModel

__all__ = ["METHODS", "MergeRecord", "merge"]

METHODS = ("task_arithmetic", "magnitude", "ties", "dare_linear", "dare_ties")
_TRIMMED = frozenset({"magnitude", "ties"})
_DROPPED = frozenset({"dare_linear", "dare_ties"})
_ELECTED = frozenset({"ties", "dare_ties"})
_RECORD_KEYS = frozenset({"method", "weights", "density", "seed", "base", "parents"})
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_SHOWN = 5  # how many mismatched state entries a refusal names

_M = TypeVar("_M", bound=NNModel)


@dataclass(frozen=True)
class MergeRecord:
    """How :func:`merge` built a model's weights.

    ``method``, ``weights`` and ``density`` are the call's arguments;
    ``seed`` is the call's seed for the DARE methods and ``None`` for the
    others, which draw nothing. ``base`` and ``parents`` are the SHA-256
    digests (``"sha256:<hex>"``) of the base's and each fine-tune's weights
    before the merge, in the order they were passed."""

    method: str
    weights: tuple[float, ...]
    density: float
    seed: Optional[int]
    base: str
    parents: tuple[str, ...]

    def state(self) -> dict[str, Any]:
        """The record as JSON-like data (``config.json``'s ``"merge"``)."""
        return {
            "method": self.method,
            "weights": list(self.weights),
            "density": self.density,
            "seed": self.seed,
            "base": self.base,
            "parents": list(self.parents),
        }

    @classmethod
    def from_state(cls, state: Any) -> MergeRecord:
        """The record :meth:`state` wrote. Anything else raises ``ValueError``."""
        if not isinstance(state, Mapping) or set(state) != _RECORD_KEYS:
            raise ValueError(f"a merge record is a mapping with exactly the keys {sorted(_RECORD_KEYS)}, got {state!r}")
        parents, seed = state["parents"], state["seed"]
        if not isinstance(parents, list):
            raise ValueError(f"a merge record's parents are a list of digests, got {parents!r}")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"a merge record's seed is an int or null, got {seed!r}")
        method, weights, density = _arguments(state["method"], state["weights"], state["density"], len(parents))
        return cls(
            method=method,
            weights=weights,
            density=density,
            seed=seed,
            base=_digest_text(state["base"]),
            parents=tuple(_digest_text(parent) for parent in parents),
        )


def _digest_text(value: Any) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"a merge record names weights by 'sha256:' and 64 hex digits, got {value!r}")
    return value


def _arguments(method: Any, weights: Any, density: Any, count: int) -> tuple[str, tuple[float, ...], float]:
    """``method``, ``weights`` and ``density``, checked for ``count`` fine-tunes."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence):
        raise ValueError(f"weights must be a sequence of numbers, got {weights!r}")
    if len(weights) != count:
        raise ValueError(f"weights has {len(weights)} entries for {count} fine-tuned models; pass one per model")
    if not all(isinstance(w, numbers.Real) and not isinstance(w, bool) and math.isfinite(w) for w in weights):
        raise ValueError(f"weights must be finite numbers, got {list(weights)!r}")
    if isinstance(density, bool) or not isinstance(density, numbers.Real) or not 0.0 < float(density) <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density!r}")
    if method == "task_arithmetic" and density != 1.0:
        raise ValueError(f"task_arithmetic keeps whole task vectors, so it takes density=1.0, got {density!r}")
    return method, tuple(float(w) for w in weights), float(density)


def _trim(delta: torch.Tensor, density: float) -> torch.Tensor:
    """``delta`` with all but its ``density`` fraction of largest-magnitude entries zeroed."""
    keep = int(density * delta.numel())
    mask = torch.zeros(delta.numel(), dtype=delta.dtype, device=delta.device)
    mask[delta.abs().reshape(-1).topk(keep).indices] = 1.0
    return delta * mask.reshape(delta.shape)


def _drop(delta: torch.Tensor, density: float, generator: torch.Generator) -> torch.Tensor:
    """``delta`` with each entry kept with probability ``density`` and rescaled by ``1 / density``.
    The draw is made on the CPU, so a seed gives the same masks on every device."""
    keep = torch.bernoulli(torch.full(delta.shape, density, dtype=torch.float32), generator=generator)
    return delta * keep.to(delta.device) / density


def _merged(
    base: torch.Tensor,
    finetuned: list[torch.Tensor],
    weights: tuple[float, ...],
    method: str,
    density: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """One merged tensor, computed in float32 and returned in ``base``'s dtype."""
    origin = base.detach().float()
    deltas = [tensor.detach().to(origin.device, torch.float32) - origin for tensor in finetuned]
    if method in _TRIMMED:
        deltas = [_trim(delta, density) for delta in deltas]
    elif method in _DROPPED:
        deltas = [_drop(delta, density, generator) for delta in deltas]
    scale = torch.tensor(weights, dtype=torch.float32, device=origin.device).view(-1, *([1] * origin.dim()))
    stacked = torch.stack(deltas) * scale
    if method in _ELECTED:
        sign = torch.where(stacked.sum(0) >= 0, 1.0, -1.0)
        agree = (stacked.sign() == sign).float()
        combined = (stacked * agree).sum(0) / agree.sum(0).clamp(min=1.0)
    else:
        combined = stacked.sum(0)
    return (origin + combined).to(base.dtype)


def _tokenizer_text(model: NNModel) -> Optional[str]:
    tokenizer = getattr(model, "tokenizer", None)
    return None if tokenizer is None else cast(Any, tokenizer).tokenizer.to_str()


def _mismatch(base: NNModel, other: NNModel) -> Optional[str]:
    """Why ``other`` cannot be merged with ``base``, or ``None``."""
    if other.params.net != base.params.net:
        return f"is built from {other.params.net}, the base from {base.params.net}"
    ours, theirs = (None if p is None else p.state() for p in (base.net_params, other.net_params))
    if ours != theirs:
        return "has other net_params than the base"
    ours, theirs = (None if t is None else t.state() for t in (base.params.task, other.params.task))
    if ours != theirs:
        return "declares another task than the base"
    left, right = base.net.state_dict(), other.net.state_dict()
    differ = [name for name in left if name not in right or right[name].shape != left[name].shape]
    differ += [name for name in right if name not in left]
    if differ:
        return f"has {len(differ)} state entries whose name or shape the base does not share: {differ[:_SHOWN]}"
    texts = (_tokenizer_text(base), _tokenizer_text(other))
    if None not in texts and texts[0] != texts[1]:
        return "has another tokenizer than the base"
    return None


def merge(
    base: _M,
    finetuned: Sequence[NNModel],
    *,
    method: str = "task_arithmetic",
    weights: Sequence[float],
    density: float = 1.0,
    seed: int = 0,
) -> _M:
    """Merge models fine-tuned from ``base`` into one model.

    A fine-tune's *task vector* is its weights minus the base's weights
    (Ilharco et al., 2023). Each task vector is multiplied by its entry of
    ``weights``, and the scaled vectors are combined:

    - ``"task_arithmetic"`` sums them;
    - ``"magnitude"`` keeps each vector's ``density`` fraction of
      largest-magnitude entries, then sums;
    - ``"ties"`` keeps the largest-magnitude entries as ``"magnitude"``
      does, elects one sign per entry and averages the entries that agree
      with it (TIES-Merging, Yadav et al., 2023);
    - ``"dare_linear"`` keeps each entry with probability ``density``,
      rescaled by ``1 / density``, then sums (DARE, Yu et al., 2024);
    - ``"dare_ties"`` drops entries as ``"dare_linear"`` does, then elects
      signs as ``"ties"`` does.

    The merged weights are the base's plus the combined vector. ``weights``
    scale the task vectors before they are combined, as ``peft``'s
    ``add_weighted_adapter`` applies them. ``"ties"`` and ``"dare_ties"``
    average the agreeing entries after that scaling, so weights of ``1``
    merge copies of one fine-tune back into that fine-tune, and weights of
    ``1/n`` shrink the result ``n`` times. The other methods sum, so
    weights of ``1/n`` give the uniform average of the fine-tunes (a model
    soup).

    ``finetuned`` holds one or more models of ``base``'s class, descriptor,
    ``net_params``, task and state names and shapes; where both carry a
    tokenizer, it must match too. ``weights`` holds one finite number per
    fine-tune. ``density`` in ``(0, 1]`` is the fraction of each task
    vector that ``"magnitude"``, ``"ties"`` and the DARE methods keep
    (``"task_arithmetic"`` takes only ``1.0``). ``seed`` seeds the DARE
    methods' draws, which are made on the CPU so a seed gives the same
    merge on every device; the other methods draw nothing.

    Returns a copy of ``base`` (same class, same ``params``, its tokenizer)
    whose net is a deep copy holding the merged weights, with
    ``merge_record`` set to a :class:`MergeRecord`.
    :meth:`nnx.provenance.ExperimentManifest.for_model` and
    ``save_pretrained`` carry the record, and ``from_pretrained`` restores
    it. Floating-point tensors are merged in float32 and stored in the
    base's dtype; other tensors keep the base's values. A tied weight is
    merged once. The inputs are never modified.

    Raises ``TypeError`` for a base or fine-tune that is not an
    :class:`~nnx.NNModel`, a ``finetuned`` that is not a sequence, or a
    fine-tune of another class, and ``ValueError`` for an empty
    ``finetuned``, a bad ``method``, ``weights``, ``density`` or ``seed``, a
    model that carries recorded transforms (``nnx.transforms`` recipes, a
    QAT conversion), or a fine-tune whose descriptor, ``net_params``, task,
    state names and shapes or tokenizer differ from the base's. Nothing is
    built before every check has passed."""
    if not isinstance(base, NNModel):
        raise TypeError(f"base must be an NNModel, got {type(base).__name__}")
    if isinstance(finetuned, (str, bytes)) or not isinstance(finetuned, Sequence):
        raise TypeError(f"finetuned must be a sequence of NNModels, got {type(finetuned).__name__}")
    if not finetuned:
        raise ValueError("finetuned is empty; pass at least one model fine-tuned from base")
    for index, model in enumerate(finetuned):
        if type(model) is not type(base):
            raise TypeError(f"finetuned[{index}] is a {type(model).__name__}, the base a {type(base).__name__}")
    method, scales, density = _arguments(method, weights, density, len(finetuned))
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    for who, model in (("the base", base), *((f"finetuned[{i}]", m) for i, m in enumerate(finetuned))):
        if model._topology_transforms:
            names = [transform.name for transform in model._topology_transforms]
            raise ValueError(
                f"{who} carries the recorded transforms {names}; merge the models before transforming them"
            )
    for index, model in enumerate(finetuned):
        problem = _mismatch(base, model)
        if problem is not None:
            raise ValueError(f"finetuned[{index}] {problem}; merge models fine-tuned from one base")

    record = MergeRecord(
        method=method,
        weights=scales,
        density=density,
        seed=seed if method in _DROPPED else None,
        base=f"sha256:{_weights_digest(base.net)}",
        parents=tuple(f"sha256:{_weights_digest(model.net)}" for model in finetuned),
    )
    # A sibling of the caller's own class, as quantize_int8 builds one:
    # copy.copy keeps the subtype, params and tokenizer; only net is new.
    # Reading params first takes a materialized lazy module's descriptor
    # afresh on the original, so both share that one (#562).
    _ = base.params
    out = copy(base)
    out.net = deepcopy(base.net)
    origin = base.net.state_dict()
    states = [model.net.state_dict() for model in finetuned]
    generator = torch.Generator().manual_seed(seed)
    seen: set[int] = set()
    with torch.no_grad():
        # keep_vars yields the copy's own tensors; a tied weight appears under
        # every name that shares it and is merged once.
        for name, tensor in out.net.state_dict(keep_vars=True).items():
            if id(tensor) in seen or not tensor.is_floating_point():
                continue
            seen.add(id(tensor))
            tensor.copy_(_merged(origin[name], [state[name] for state in states], scales, method, density, generator))
    out.merge_record = record
    return out
