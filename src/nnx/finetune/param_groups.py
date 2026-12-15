"""Per-layer-group learning rate config for fine-tuning.

The standard fine-tuning recipe is "small LR on the pretrained
backbone, large LR on the freshly-initialized head." PyTorch's
optimizers support this natively via the param-groups feature:

    Adam([
        {"params": backbone_params, "lr": 1e-5},
        {"params": head_params,     "lr": 1e-3},
    ], lr=1e-3)

This module lets users describe such groups declaratively in
``NNOptimParams.param_groups`` (a list of :class:`NNParamGroupSpec`)
so the optimizer factory builds the per-group dicts automatically.
Parameters that don't match any pattern fall into the default group
with ``lr=NNOptimParams.max_lr``.
"""

from __future__ import annotations

import difflib
import fnmatch
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from torch import nn

from .._config import _freeze_config, _thaw_config
from .._validation import plain_real, plain_str, require_finite_real
from ..nn.params._pickling import pickle_with_trailing_defaults

# Keys NNx itself sets on a factory's param group (FEAT-155), plus the
# ``initial_lr`` an LR scheduler adds: an option may not shadow them.
_RESERVED_OPTION_KEYS = frozenset({"params", "param_names", "nnx_spec", "lr", "weight_decay", "initial_lr"})


@dataclass(frozen=True, kw_only=True, slots=True)
class NNParamGroupSpec:
    """One row in :attr:`NNOptimParams.param_groups`.

    Matches parameters whose dotted name matches ``name_pattern``
    (fnmatch glob) and applies the specified ``lr`` (absolute) or
    ``lr_multiplier`` (multiplied by ``NNOptimParams.max_lr``) and
    optional ``weight_decay`` override.

    Exactly one of ``lr`` and ``lr_multiplier`` may be set. If both are
    None the matched parameters use the optimizer's default LR — handy
    when you only want to override ``weight_decay`` for a group.

    Specs are matched in list order and the **first** matching spec wins —
    rules never merge. Put specific rules before broad ones: a parameter
    that should get settings from two rules needs its own combined rule.

    Example:
        # Freeze nothing, but train the encoder at 1/100th the head's LR
        # and disable weight_decay on every bias term. `encoder.*bias`
        # must come first: with `encoder.*` first, the encoder biases
        # would match it and keep weight decay.
        NNOptimParams(
            name=Optims.ADAM,
            max_lr=1e-3,
            momentum=(0.9, 0.999),
            weight_decay=5e-4,
            param_groups=[
                NNParamGroupSpec(name_pattern="encoder.*bias", lr_multiplier=0.01, weight_decay=0.0),
                NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
                NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
            ],
        )
        # encoder.bias: lr 1e-5, wd 0     encoder.weight: lr 1e-5, wd 5e-4
        # head.bias:    lr 1e-3, wd 0     head.weight:    lr 1e-3, wd 5e-4

    ``options`` (registered optimizer factories only): a JSON-like mapping whose entries are copied into each param group this spec produces, for the factory to read (for example ``{"use_muon": True}``). Its keys may not be ``params``, ``param_names``, ``nnx_spec``, ``lr``, ``weight_decay`` or ``initial_lr``.
    """

    name_pattern: str
    lr: Optional[float] = None
    lr_multiplier: Optional[float] = None
    weight_decay: Optional[float] = None
    options: Optional[Mapping[str, Any]] = field(default=None, hash=False)

    def __post_init__(self) -> None:
        # A non-string pattern otherwise failed only at optimizer build
        # (fnmatch TypeError); a str subclass (numpy.str_) is stored as the
        # plain str, so state() serializes and hashes the text (#515).
        if not isinstance(self.name_pattern, str):
            raise ValueError(
                f"NNParamGroupSpec requires name_pattern to be a string (an fnmatch glob), "
                f"got {self.name_pattern!r} of type {type(self.name_pattern).__name__}"
            )
        object.__setattr__(self, "name_pattern", plain_str(self.name_pattern))
        if self.lr is not None and self.lr_multiplier is not None:
            raise ValueError(
                f"NNParamGroupSpec(name_pattern={self.name_pattern!r}): "
                "specify at most one of `lr` and `lr_multiplier`, not both"
            )
        # Fail-fast on lr/scale footguns (same convention as NNOptimParams /
        # NNSchedulerParams): lr or lr_multiplier <= 0 silently zeros the group's
        # effective learning rate (params never update) or, when negative, runs
        # gradient ascent on that group. weight_decay == 0 is valid (disables it),
        # so only reject a negative.
        # Finite-real first, then the domain (FIX-020). Per-group lr /
        # lr_multiplier are strictly positive (to freeze a group use
        # nnx.finetune.freeze, not lr=0); group weight_decay >= 0.
        owner = f"NNParamGroupSpec(name_pattern={self.name_pattern!r})"
        if self.lr is not None:
            require_finite_real(
                self.lr,
                "lr",
                owner=owner,
                minimum=0.0,
                exclusive_min=True,
                domain_message=(
                    f"{owner}: lr must be positive, got {self.lr} (to freeze a group use nnx.finetune.freeze, not lr=0)"
                ),
            )
        if self.lr_multiplier is not None:
            require_finite_real(
                self.lr_multiplier,
                "lr_multiplier",
                owner=owner,
                minimum=0.0,
                exclusive_min=True,
                domain_message=f"{owner}: lr_multiplier must be positive, got {self.lr_multiplier}",
            )
        if self.weight_decay is not None:
            require_finite_real(
                self.weight_decay,
                "weight_decay",
                owner=owner,
                minimum=0.0,
                domain_message=f"{owner}: weight_decay must be non-negative, got {self.weight_decay}",
            )
        # NumPy scalars become plain numbers, so state() serializes (run.yaml)
        # and hashes as float(value). Not the check's float: an int stays an
        # int, so weight_decay=0 keeps its run id.
        for name in ("lr", "lr_multiplier", "weight_decay"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, plain_real(getattr(self, name)))
        if self.options is not None:
            if not isinstance(self.options, Mapping):
                raise TypeError(f"{owner}: options must be a mapping, got {type(self.options).__name__}")
            reserved = sorted(_RESERVED_OPTION_KEYS.intersection(map(str, self.options)))
            if reserved:
                raise ValueError(
                    f"{owner}: options may not set {reserved}; NNx sets these keys on every group "
                    "(set lr / weight_decay through the spec's own fields)"
                )
            frozen = _freeze_config(self.options, "", owner=f"{owner} options")
            object.__setattr__(self, "options", frozen if len(frozen) else None)

    def state(self) -> dict:
        d: dict = dict(name_pattern=self.name_pattern)
        if self.lr is not None:
            d["lr"] = self.lr
        if self.lr_multiplier is not None:
            d["lr_multiplier"] = self.lr_multiplier
        if self.weight_decay is not None:
            d["weight_decay"] = self.weight_decay
        if self.options is not None:
            d["options"] = _thaw_config(self.options)
        return d

    @staticmethod
    def from_state(state: dict) -> NNParamGroupSpec:
        return NNParamGroupSpec(
            name_pattern=state["name_pattern"],
            lr=state.get("lr"),
            lr_multiplier=state.get("lr_multiplier"),
            weight_decay=state.get("weight_decay"),
            options=state.get("options"),
        )


# A pickle written before a trailing field existed restores it with its default (FIX-181).
pickle_with_trailing_defaults(NNParamGroupSpec)


def build_param_groups(
    module: nn.Module,
    specs: list[NNParamGroupSpec],
    *,
    default_lr: float,
    default_weight_decay: float,
    strict: bool = False,
) -> list[dict]:
    """Walk ``module``'s parameters, bucket them by the first matching
    spec (or into a fallback default group), and return the list of
    param-group dicts the optimizer expects.

    Parameters with ``requires_grad=False`` are dropped — they're
    frozen, the optimizer doesn't need to see them. (Without this, the
    optimizer would still hold them in its state but they'd never
    update; harmless but wasteful and confusing in `optimizer.param_groups`.)

    A spec whose ``name_pattern`` matches no parameter name (frozen ones
    included) raises ``ValueError`` naming the pattern and the three
    nearest parameter names: it is a typo, never an empty group. A
    pattern whose parameters are all frozen is allowed and makes no group.

    Args:
        module: source of parameters to bucket.
        specs: list of :class:`NNParamGroupSpec` in priority order.
            The first spec whose ``name_pattern`` matches a parameter's
            dotted name wins; later matches are ignored, never merged, so
            list specific patterns (``encoder.*bias``) before broad ones
            (``encoder.*``, ``*.bias``).
        default_lr: LR for parameters that don't match any spec, or
            for specs that omit both ``lr`` and ``lr_multiplier``.
        default_weight_decay: WD for parameters that don't match any
            spec's ``weight_decay`` override.
        strict: when False (default, fine-tuning semantics), parameters
            that match no spec go into a default group at ``default_lr``
            so every trainable parameter ends up in the optimizer. When
            True (multi-optimizer Trainer semantics), unmatched parameters
            are DROPPED from the optimizer entirely — the contract is
            "this optimizer owns only what the specs explicitly select",
            which is what allows disjoint optimizers in
            :class:`nnx.trainer.Trainer`.

    Returns:
        A list of dicts suitable for ``torch.optim.Optimizer(
        params, ...)`` — each entry has ``"params"`` plus any overrides.
    """
    # A pattern that matches no parameter name (frozen ones included) is a
    # typo, not an empty group: refuse it before any group is built (FIX-162).
    names = [name for name, _ in module.named_parameters()]
    for spec in specs:
        if not any(fnmatch.fnmatchcase(name, spec.name_pattern) for name in names):
            nearest = difflib.get_close_matches(spec.name_pattern, names, n=3, cutoff=0.0)
            raise ValueError(
                f"NNParamGroupSpec(name_pattern={spec.name_pattern!r}) matches no parameter of the module; "
                f"the nearest parameter names are {nearest}. name_pattern is an fnmatch glob over the names "
                "module.named_parameters() yields (a tied parameter is listed once, under its first name)."
            )

    # One bucket per spec, in priority order. Each parameter goes into
    # the FIRST matching spec's bucket (break on hit, below); anything
    # unmatched falls through to default_bucket.
    buckets: list[tuple[NNParamGroupSpec, list[nn.Parameter]]] = [(spec, []) for spec in specs]
    default_bucket: list[nn.Parameter] = []

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        for spec, bucket in buckets:
            if fnmatch.fnmatchcase(name, spec.name_pattern):
                bucket.append(param)
                break
        else:
            default_bucket.append(param)

    out: list[dict] = []
    for spec, bucket in buckets:
        if not bucket:
            continue
        group: dict = {"params": bucket}
        if spec.lr is not None:
            group["lr"] = spec.lr
        elif spec.lr_multiplier is not None:
            # A finite multiplier can still overflow the resolved rate;
            # validate the value the optimizer will actually see (FIX-020).
            group["lr"] = require_finite_real(
                default_lr * spec.lr_multiplier,
                "lr (resolved from lr_multiplier)",
                owner=f"NNParamGroupSpec(name_pattern={spec.name_pattern!r})",
                minimum=0.0,
                exclusive_min=True,
            )
        else:
            group["lr"] = default_lr
        group["weight_decay"] = spec.weight_decay if spec.weight_decay is not None else default_weight_decay
        out.append(group)

    # Default bucket: included under fine-tuning semantics (every trainable
    # param ends up in the optimizer), suppressed under strict mode (the
    # caller — typically nnx.trainer.Trainer — wants this optimizer to own
    # only what the specs explicitly select).
    if default_bucket and not strict:
        out.append(
            {
                "params": default_bucket,
                "lr": default_lr,
                "weight_decay": default_weight_decay,
            }
        )

    if not out:
        raise ValueError(
            "build_param_groups produced no parameter groups — every parameter "
            "is either frozen, unmatched (under strict mode), or the module "
            "has none. Check the specs' name_pattern against module.named_parameters()."
        )

    return out
