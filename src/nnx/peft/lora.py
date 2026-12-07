"""LoRA — Low-Rank Adaptation of pretrained linear layers.

LoRA (`hu:lora`) freezes a Linear's full-rank weight matrix and adds
two trainable low-rank projections ``A`` (r × in) and ``B`` (out × r)
whose product approximates a low-rank residual:

    y = W·x  ⟶  y = W·x + (α/r) · B(A(x))

Only ``A`` and ``B`` (a tiny fraction of the original parameter count)
update during fine-tuning. The frozen ``W`` stays in place, so the
adapted model can be served by composing W with B·A at deploy time
(or by keeping the LoRA wrapper, which adds one matrix-multiply per
adapted layer).

This module ships:

  - :class:`LoRALinear` — wraps an :class:`nn.Linear`, exposes the
    original weight via ``self.base`` (frozen on construction), adds
    trainable ``lora_A`` and ``lora_B`` parameters.
  - :func:`apply_lora_to(module, *patterns, r, alpha, dropout)` —
    walks a module, finds :class:`nn.Linear` children whose dotted
    names match any glob in ``patterns``, and replaces them in-place
    with :class:`LoRALinear` wrappers.
  - :func:`save_lora_weights(module, path)` /
    :func:`load_lora_weights(module, source)` — persist ONLY the
    LoRA parameters (``lora_A`` / ``lora_B``) so adapter checkpoints
    are tiny compared to a full ``state_dict``. Keys are selected by
    registered wrapper ownership, never by name substring.

The fnmatch glob conventions match those of :func:`nnx.finetune.freeze`
— dotted parameter / module names against shell wildcards. The two
modules are designed to compose: ``apply_lora_to`` for the structural
swap, ``freeze`` for any additional non-LoRA layers the user wants to
hold fixed.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Union

import torch
from torch import nn

from .._artifacts import atomic_torch_save
from .._validation import require_count, require_finite_real, shown
from .._warnings import _warn_at_user_frame
from ._mode import inherit_training_mode
from ._ownership import owned_adapter_keys, select_owned
from ._source import _refuse_shape_mismatch, _resolve_source_to_state_dict
from ._targets import wrap_selected_linears


def _require_lora_options(r: object, alpha: object, dropout: object) -> int:
    """Refuse an invalid LoRA / DoRA option with a ``ValueError`` naming the
    field; return ``r`` as a plain ``int``.

    The one check :class:`LoRALinear` (and so :class:`~nnx.peft.DoRALinear`),
    :func:`apply_lora_to` and :func:`~nnx.peft.apply_dora_to` share, so a
    helper refuses the same values before matching whether or not a layer
    matches. ``r`` is an integer >= 1, ``alpha`` a finite real > 0 and
    ``dropout`` a finite real in ``[0, 1)``; a ``bool`` is none of them.
    """
    r = require_count(r, "r", owner="LoRA", minimum=1, domain_message=f"LoRA rank r must be positive, got {shown(r)}")
    require_finite_real(alpha, "alpha", owner="LoRA", minimum=0.0, exclusive_min=True)
    require_finite_real(
        dropout,
        "dropout",
        owner="LoRA",
        minimum=0.0,
        maximum=1.0,
        exclusive_max=True,
        domain_message=f"LoRA dropout must be in [0, 1), got {shown(dropout, real=True)}",
    )
    return r


class LoRALinear(nn.Module):
    """Linear layer wrapped with a LoRA low-rank residual.

    The original :class:`nn.Linear` lives at ``self.base`` with its
    parameters frozen (``requires_grad=False``) on construction.
    ``lora_A`` and ``lora_B`` are trainable; ``lora_A`` uses
    Kaiming-uniform init and ``lora_B`` is zero-initialized so the
    layer's output at step 0 equals the base layer's output exactly
    — fine-tuning starts from the pretrained behavior and diverges
    only as B picks up gradient.

    The wrapper preserves the base layer's ``in_features`` /
    ``out_features``, so consumers that read ``base.weight.shape`` or
    pass tensors through the layer don't change.

    ``lora_A`` / ``lora_B`` are allocated with the base weight's dtype
    and device, so convert or move the base *before* wrapping and the
    adapter composes immediately (a meta-device base yields meta
    adapters). The base is never moved, recast or replaced.

    The wrapper and its dropout inherit the base layer's train/eval mode
    at construction, so wrapping an eval layer keeps inference
    deterministic; a later ``.train()`` / ``.eval()`` switches them as
    usual. Modes are runtime state and never serialized.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear requires an nn.Linear base, got {type(base).__name__}")
        # Checked before the base is frozen.
        r = _require_lora_options(r, alpha, dropout)

        self.base = base
        # Freeze every parameter of the wrapped layer — the LoRA residual
        # is the only trainable bit going forward.
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        # `scaling = alpha / r` keeps the effective LR independent of r
        # — common LoRA convention.
        self.scaling = alpha / r

        in_features = base.in_features
        out_features = base.out_features

        # A: (r, in). Init with Kaiming-uniform (sqrt(5) gain), matching
        # the original LoRA implementation. B: (out, r), zero-init so
        # the residual contributes 0 at step 0. Both take the base weight's
        # dtype AND device (FIX-003): wrapping a base that was already
        # converted to half/double or moved to an accelerator — or lives
        # on the meta device — composes immediately, with no corrective
        # `.to()` and without ever moving or recasting the base itself.
        # Allocated by torch, not by the weight (`new_empty`), so a
        # quantized weight subclass (torchao int8) needs no allocator.
        placement = {"dtype": base.weight.dtype, "device": base.weight.device}
        self.lora_A = nn.Parameter(torch.empty(r, in_features, **placement))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, **placement))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # FIX-013: inherit the wrapped layer's own train/eval mode (per layer,
        # so a mixed-mode parent keeps each child's flag) for the wrapper and
        # its dropout, without touching the base or any other module.
        inherit_training_mode(self, base)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward stays unchanged — frozen W·x + b. The LoRA path
        # adds (α/r) · B(A(dropout(x))).
        base_out = self.base(x)
        lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, scaling={self.scaling}"
        )


def apply_lora_to(
    module: nn.Module,
    *name_patterns: str,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> int:
    """Wrap every :class:`nn.Linear` submodule whose dotted name matches
    any of ``name_patterns`` with a :class:`LoRALinear`. Returns the
    number of layers wrapped.

    Patterns use shell-style globs (``fnmatch``) against the dotted
    submodule name — e.g., ``"layers.0"``, ``"encoder.*"``, ``"*"`` for
    every Linear. Every registration path is considered, including the
    non-first path through a shared container.

    **Shared modules:** a Linear inside a container that is
    registered under several names has one registration slot; it is
    wrapped once and every path sees the same wrapper. A Linear itself
    registered under more than one name (``m.a = m.b = linear``) cannot be
    wrapped without splitting it into independent layers, so selecting
    any of its names raises ``ValueError`` naming every alias — after the
    whole matched set is validated and before any wrapper is built, so a
    rejected call modifies nothing. Tied tensors between distinct modules
    are not aliases and are outside this check — but wrapping one of those
    modules freezes the shared tensor for both (wrapping a tied output
    head also freezes the tied token embedding).

    The wrap is in-place: each matched layer is removed from its parent
    and replaced with a :class:`LoRALinear` wrapping it. The base
    layer's parameters end up frozen as a side effect of LoRALinear's
    construction; the LoRA parameters (``lora_A`` / ``lora_B``) are
    trainable by default.

    **Options are refused before matching:** ``r``, ``alpha`` and
    ``dropout`` are checked before any layer is selected, so an invalid
    value raises the same ``ValueError`` whether a layer matches, none
    does or every match is already wrapped.

    **Random streams on failure:** every wrapper is built before any slot
    is replaced, and each ``lora_A`` initialization draws from the global
    torch RNG. A call that fails while building (an interrupt, an
    out-of-memory error) leaves every slot, ``requires_grad`` flag,
    train/eval mode *and* the global random streams as they were, so a
    seeded retry initializes exactly as a first call would.

    Args:
        module: root module to walk. The function mutates ``module``
            in place.
        name_patterns: at least one fnmatch glob. Empty raises.
        r: LoRA rank, an integer >= 1 — passed through to
            :class:`LoRALinear`.
        alpha: LoRA scaling numerator, a finite real > 0 — passed through.
        dropout: dropout on the LoRA path, a finite real in ``[0, 1)`` —
            passed through.

    Returns:
        The count of layers wrapped — unique registration slots, so a
        shared container's Linear counts once (may be 0 if no patterns
        match).

    Raises:
        ValueError: if ``r``, ``alpha`` or ``dropout`` is invalid (a
            ``bool``, a string, ``None``, a non-integral ``r``, NaN or out of
            range; the message names the field), if ``name_patterns`` is
            empty, if a selected Linear is registered under more than one
            name, or if its parent reads its weight directly
            (``nn.MultiheadAttention.out_proj``, a torch Transformer layer's
            ``linear1`` / ``linear2``); nothing is modified.

    **Idempotency note:** if a layer is already a :class:`LoRALinear`,
    its inner ``.base`` is skipped — re-applying ``apply_lora_to``
    against the same patterns is a no-op for layers that already
    carry a LoRA wrapper. The function returns the count of NEW wraps.
    """
    # Options first, so a call that matches nothing refuses them too.
    r = _require_lora_options(r, alpha, dropout)
    # Two-phase: the whole matched set (aliases included — FIX-014) is
    # validated before the first wrapper is built, then each slot is wrapped.
    return wrap_selected_linears(
        module,
        name_patterns,
        skip_inside=LoRALinear,
        helper="apply_lora_to",
        wrap=lambda base: LoRALinear(base, r=r, alpha=alpha, dropout=dropout),
    )


_LORA_OWNED = ("lora_A", "lora_B")


_LORA_METADATA_ATTR = "nnx_lora"
_LORA_METADATA_FORMAT = "nnx.lora"
_LORA_METADATA_VERSION = 1


def _lora_metadata(module: nn.Module) -> dict[str, Any]:
    """The settings of every :class:`LoRALinear` in ``module`` (DoRA layers
    included), keyed by wrapper path (``""`` for a root wrapper). Plain
    ``int`` / ``float`` values, so ``torch.load(weights_only=True)`` reads
    them back."""
    layers = {
        path: {"r": int(sub.r), "alpha": float(sub.alpha), "scaling": float(sub.scaling)}
        for path, sub in module.named_modules()
        if isinstance(sub, LoRALinear)
    }
    return {"format": _LORA_METADATA_FORMAT, "version": _LORA_METADATA_VERSION, "layers": layers}


def _is_layer_record(record: object) -> bool:
    return (
        isinstance(record, dict)
        and type(record.get("r")) is int
        and type(record.get("alpha")) is float
        and type(record.get("scaling")) is float
    )


def _refuse_lora_settings_mismatch(module: nn.Module, metadata: object, fn_name: str) -> None:
    """Raise ``ValueError`` before anything is copied when the source's
    recorded settings are malformed, newer than this NNx reads, or differ
    (``r`` or ``scaling``) from a same-path layer of ``module``. Layers
    present on one side only are not compared: their keys do not load."""
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != _LORA_METADATA_FORMAT
        or type(metadata.get("version")) is not int
        or not isinstance(metadata.get("layers"), dict)
        or not all(_is_layer_record(record) for record in metadata["layers"].values())
    ):
        raise ValueError(f"{fn_name}: the source's LoRA settings record is malformed, nothing was loaded")
    if metadata["version"] > _LORA_METADATA_VERSION:
        raise ValueError(
            f"{fn_name}: the source records LoRA settings version {metadata['version']}; this NNx reads "
            f"version {_LORA_METADATA_VERSION}, nothing was loaded. Upgrade NNx to load it."
        )
    mismatched = []
    for path, sub in module.named_modules():
        saved = metadata["layers"].get(path)
        if not isinstance(sub, LoRALinear) or saved is None:
            continue
        if saved["r"] != sub.r or not math.isclose(saved["scaling"], sub.scaling, rel_tol=1e-6):
            mismatched.append(
                f"{path or '<root>'}: saved r={saved['r']}, alpha={saved['alpha']}, scaling={saved['scaling']}; "
                f"here r={sub.r}, alpha={sub.alpha}, scaling={sub.scaling}"
            )
    if mismatched:
        raise ValueError(
            f"{fn_name}: the source was saved with other LoRA settings than this module's layers, nothing was "
            f"loaded: {'; '.join(mismatched[:5])}. Wrap the module with the saved r and alpha before loading."
        )


def _lora_keys_only(module: nn.Module, state_dict: Mapping[str, Any]) -> dict:
    """Restrict ``state_dict`` to the ``lora_A`` / ``lora_B`` entries
    *owned* by :class:`LoRALinear` wrappers registered in ``module``
    (DoRA wrappers included by inheritance; their ``magnitude`` is not
    LoRA state). Ownership is derived from the module tree, never from a
    key substring, so a layer merely *named* ``lora_A_projection`` cannot
    leak its frozen base tensors into an adapter file or receive them
    from an untrusted source (FIX-002). Used by both save and load.
    """
    return select_owned(state_dict, owned_adapter_keys(module, LoRALinear, _LORA_OWNED))


def save_lora_weights(module: nn.Module, path: Union[str, Path]) -> str:
    """Save ONLY the LoRA parameters of ``module`` to ``path``.

    The output is a plain ``torch.save`` of a dict-subset of the full
    state_dict, containing exactly the ``lora_A`` / ``lora_B`` tensors
    owned by the :class:`LoRALinear` wrappers in ``module`` — selected by
    registered ownership, not by key substring, so a module *named*
    ``lora_A_projection`` never leaks its frozen base weights. Loadable
    via :func:`load_lora_weights`. An adapter-only export records no
    transformation recipe (``nnx.transforms``): it cannot rebuild the
    wrapped topology alone — apply the same adapters (or materialize the
    recipe) first.

    A ``DoRALinear`` layer's learned ``magnitude`` is not LoRA state and is
    not saved; the call warns (``UserWarning``) and names those layers.
    Persist a DoRA adapter with the full ``state_dict()``.

    The saved dict also records each wrapper's settings as its ``nnx_lora``
    attribute: ``{"format": "nnx.lora", "version": 1, "layers": {path:
    {"r": int, "alpha": float, "scaling": float}}}``. It is an attribute,
    not a key, so every key stays a tensor; ``torch.load(path,
    weights_only=True)`` returns it on the loaded ``OrderedDict``.

    Args:
        module: any module that has been processed by
            :func:`apply_lora_to`. If no LoRA params exist, an empty
            dict is saved (the caller decides whether that's an error).
        path: destination file path.

    Returns:
        The path written (so calls can be chained).
    """
    from .dora import DoRALinear  # dora imports lora at module level: a top-level import would cycle

    dora_paths = [name or "<root>" for name, sub in module.named_modules() if isinstance(sub, DoRALinear)]
    if dora_paths:
        _warn_at_user_frame(  # attributed to the caller, not NNx
            f"save_lora_weights saves only lora_A / lora_B: the learned magnitude of {len(dora_paths)} "
            f"DoRALinear layer(s) ({', '.join(dora_paths)}) is not saved. Persist a DoRA adapter with the "
            "full module state_dict().",
            UserWarning,
        )
    sd = OrderedDict(_lora_keys_only(module, module.state_dict()))
    # Recorded as an attribute, not a key: every key stays a tensor and older readers load the file unchanged.
    setattr(sd, _LORA_METADATA_ATTR, _lora_metadata(module))
    atomic_torch_save(sd, str(path))
    return str(path)


def load_lora_weights(module: nn.Module, source: Union[str, Path, dict]) -> int:
    """Load LoRA parameters into ``module`` from ``source``.

    Args:
        module: must already have :class:`LoRALinear` wrappers in the
            same positions as the source — apply_lora_to FIRST, then
            call this. Otherwise the keys won't match and 0 params load.
        source: either a path to a file produced by
            :func:`save_lora_weights`, or a state-dict dict directly.

    Returns:
        The number of parameter tensors loaded.

    Loads via ``module.load_state_dict(..., strict=False)`` so the
    base layer's frozen weights — which are NOT in the LoRA-only
    checkpoint — don't trigger a missing-keys error. The source is
    first restricted to the keys ``module``'s own LoRA wrappers register
    (derived from the destination, not from the source's key names), so
    a full checkpoint — or one carrying colliding ``*.base.*`` keys —
    can never overwrite a frozen base tensor. A wrong-shaped owned key
    raises a size-mismatch ``RuntimeError`` before anything is copied.

    When the source carries the ``nnx_lora`` record that
    :func:`save_lora_weights` writes, a layer whose recorded ``r`` or
    ``scaling`` differs from the same-path :class:`LoRALinear` in ``module``
    raises ``ValueError`` before anything is copied, as does a malformed
    record or a newer record version. A file without the record (saved
    before NNx wrote it) loads as before, with one ``UserWarning`` per call
    site; a plain dict source is not warned about.
    """
    raw = _resolve_source_to_state_dict(source, "load_lora_weights")
    metadata = getattr(raw, _LORA_METADATA_ATTR, None)
    sd = _lora_keys_only(module, raw)
    if metadata is not None:
        _refuse_lora_settings_mismatch(module, metadata, "load_lora_weights")
    elif sd and isinstance(source, (str, Path)):
        _warn_at_user_frame(
            f"load_lora_weights: {source} records no LoRA settings (r, alpha, scaling), so they cannot be "
            "checked against this module's layers. Re-save it with save_lora_weights to record them.",
            UserWarning,
            once_per_location=True,
        )
    _refuse_shape_mismatch(module, sd, "load_lora_weights")
    result = module.load_state_dict(sd, strict=False)
    # strict=False silently drops keys that don't exist on the module
    # (e.g. loading into an un-adapted model) — subtract them so the
    # return value is the number of tensors that actually landed.
    return len(sd) - len(result.unexpected_keys)
