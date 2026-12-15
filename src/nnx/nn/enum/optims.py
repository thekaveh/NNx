from __future__ import annotations

from enum import Enum
from typing import Optional, Union

import torch
from torch import nn, optim

# The parameter dtypes torch's fused Adam / AdamW kernels accept.
_FUSED_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)


def _fused_device_types() -> frozenset[str]:
    """The device types this torch has fused optimizer kernels for: CUDA
    and XPU, CPU from torch 2.4, MPS from torch 2.5. Empty when the torch
    helper that lists them is missing (FEAT-146)."""
    try:
        from torch.utils._foreach_utils import _get_fused_kernels_supported_devices
    except ImportError:
        return frozenset()
    return frozenset(_get_fused_kernels_supported_devices())


def fused_adam_supported(params_or_groups: list[dict]) -> bool:
    """Whether torch's fused Adam / AdamW kernel accepts every parameter in
    ``params_or_groups``: each on a device type with fused kernels in this
    torch, each of a float dtype the kernel takes (FEAT-146)."""
    devices = _fused_device_types()
    params = [param for group in params_or_groups for param in group["params"]]
    return bool(params) and all(param.device.type in devices and param.dtype in _FUSED_DTYPES for param in params)


def uses_fused(optimizer: optim.Optimizer) -> bool:
    """Whether every parameter group of ``optimizer`` runs torch's fused
    kernel — the value run metadata records (FEAT-146)."""
    return bool(optimizer.param_groups) and all(group.get("fused") is True for group in optimizer.param_groups)


def resolve_param_groups(
    net: nn.Module,
    param_groups: Optional[list],
    *,
    lr_start: float,
    weight_decay: float,
    strict_param_groups: bool = False,
) -> list[dict]:
    """The parameter-ownership rule every optimizer is built with.

    ``param_groups=None``: one group holding every parameter of ``net``
    (the historical single-group behaviour — frozen parameters included,
    they simply never receive gradients). Otherwise the
    :func:`nnx.finetune.param_groups.build_param_groups` buckets: first
    matching spec wins, frozen parameters dropped, and unmatched
    parameters either joined into a default group (``strict=False``) or
    left out entirely (``strict=True``, the multi-optimizer Trainer).
    Built-in :class:`Optims` and registered optimizer factories
    (:mod:`nnx.optimizers`) share this one rule.
    """
    if net is None:
        raise ValueError("net must not be None")
    if param_groups is None:
        return [{"params": list(net.parameters())}]
    # Lazy import — defers the finetune subpackage until a param-grouped
    # optimizer is actually built (no cycle today; matches NNOptimParams'
    # deferral style).
    from ...finetune.param_groups import build_param_groups

    return build_param_groups(
        net,
        param_groups,
        default_lr=lr_start,
        default_weight_decay=weight_decay,
        strict=strict_param_groups,
    )


class Optims(Enum):
    SGD = "sgd"
    ADAM = "adam"
    ADAM_AMSGRAD = "adam_amsgrad"
    SGD_NESTEROV = "sgd_nesterov"
    # Decoupled weight decay (Loshchilov & Hutter): torch.optim.AdamW decays
    # the weights directly instead of adding an L2 term to the gradient as
    # ADAM / ADAM_AMSGRAD do.
    ADAMW = "adamw"

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return str(self)

    def __call__(
        self,
        net: nn.Module,
        lr_start: float,
        weight_decay: float,
        momentum: Union[float, tuple[float, float]],
        param_groups: Optional[list] = None,
        strict_param_groups: bool = False,
        eps: float = 1e-8,
    ) -> optim.Optimizer:
        """Build the underlying torch optimizer.

        When ``param_groups`` is None (back-compat default), constructs
        the optimizer with a single group: every parameter of ``net``
        (frozen ones included; they receive no gradient) at
        ``lr=lr_start``, ``weight_decay=weight_decay``.

        When ``param_groups`` is set to a list of
        :class:`nnx.finetune.NNParamGroupSpec`, dispatches to
        :func:`nnx.finetune.param_groups.build_param_groups` to bucket
        parameters by fnmatch pattern and apply per-group LR /
        weight_decay overrides. Frozen parameters (``requires_grad=False``)
        are dropped — the optimizer doesn't need to know about them.

        ``strict_param_groups`` toggles between fine-tuning and
        multi-optimizer-Trainer semantics: when False (default),
        unmatched parameters go into a default group at ``lr_start``;
        when True, unmatched parameters are dropped from the optimizer
        entirely. The Trainer passes True so disjoint optimizers don't
        end up co-owning the same params via implicit default buckets.

        ``eps`` is forwarded to the Adam family (ADAM, ADAM_AMSGRAD,
        ADAMW) and ignored by the SGD variants; ``1e-8`` is torch's
        default, so omitting it builds exactly what earlier versions did.
        ADAM / ADAM_AMSGRAD apply ``weight_decay`` as a coupled L2 term on
        the gradient; ADAMW applies it as decoupled weight decay.

        The Adam family is built with ``fused=True`` when torch has a fused
        kernel for every parameter's device and dtype
        (:func:`fused_adam_supported`); otherwise ``fused`` stays unset and
        torch picks its default implementation, as before (FEAT-146).
        """
        params_or_groups = resolve_param_groups(
            net,
            param_groups,
            lr_start=lr_start,
            weight_decay=weight_decay,
            strict_param_groups=strict_param_groups,
        )

        # The momentum shape matches the family (is_valid() refuses a
        # mismatch in train(); a direct build gets the reason here).
        adam = self in (Optims.ADAM, Optims.ADAMW, Optims.ADAM_AMSGRAD)
        if adam != isinstance(momentum, tuple):
            expected = "a (beta1, beta2) pair" if adam else "one real momentum"
            raise ValueError(f"{self} requires {expected}, got {momentum!r}")
        # Validated reals (an int 0 included) as the floats torch expects;
        # the params' state() keeps the value as given (run ids never shift).
        if isinstance(momentum, tuple):
            momentum = (float(momentum[0]), float(momentum[1]))
        else:
            momentum = float(momentum)
        adam = self in (Optims.ADAM, Optims.ADAM_AMSGRAD, Optims.ADAMW)
        # FEAT-146: torch's fused Adam / AdamW kernel where it exists for every
        # parameter; None keeps torch's own choice (foreach on CUDA, the
        # per-parameter loop on CPU), which is what every build used before.
        fused = True if adam and fused_adam_supported(params_or_groups) else None
        match self:
            case Optims.SGD:
                assert isinstance(momentum, float)
                return optim.SGD(
                    params_or_groups,
                    lr=lr_start,
                    momentum=momentum,
                    weight_decay=weight_decay,
                )
            case Optims.ADAM:
                assert isinstance(momentum, tuple)
                return optim.Adam(
                    params_or_groups,
                    lr=lr_start,
                    betas=momentum,
                    weight_decay=weight_decay,
                    eps=eps,
                    fused=fused,
                )
            case Optims.ADAMW:
                assert isinstance(momentum, tuple)
                return optim.AdamW(
                    params_or_groups,
                    lr=lr_start,
                    betas=momentum,
                    weight_decay=weight_decay,
                    eps=eps,
                    fused=fused,
                )
            case Optims.ADAM_AMSGRAD:
                assert isinstance(momentum, tuple)
                return optim.Adam(
                    params_or_groups,
                    amsgrad=True,
                    lr=lr_start,
                    betas=momentum,
                    weight_decay=weight_decay,
                    eps=eps,
                    fused=fused,
                )
            case Optims.SGD_NESTEROV:
                assert isinstance(momentum, float)
                return optim.SGD(
                    params_or_groups,
                    nesterov=True,
                    lr=lr_start,
                    momentum=momentum,
                    weight_decay=weight_decay,
                )
