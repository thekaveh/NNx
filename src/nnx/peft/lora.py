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
  - :func:`merge_lora(module)` / :func:`unmerge_lora(module)` — fold
    ``scaling · B @ A`` into each base weight and take it out again;
    :func:`disable_adapters(module)` — a ``with`` block in which every
    LoRA / DoRA layer runs as its base layer.

The fnmatch glob conventions match those of :func:`nnx.finetune.freeze`
— dotted parameter / module names against shell wildcards. The two
modules are designed to compose: ``apply_lora_to`` for the structural
swap, ``freeze`` for any additional non-LoRA layers the user wants to
hold fixed.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Union

import torch
from torch import nn
from torch.nn.utils import parametrize

from .._reparameterization import legacy_reparameterizations
from .._validation import require_count, require_finite_real, shown
from .._warnings import _warn_at_user_frame
from ._mode import inherit_training_mode
from ._ownership import owned_adapter_keys, select_owned
from ._source import _load_owned, _resolve_source_to_state_dict, _save_owned
from ._targets import refuse_lazy_base, select_linear_slots, wrap_selected_linears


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


def _require_flag(value: object, field: str, owner: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{owner}: {field} must be True or False, got {shown(value)}")
    return value


def _lora_scaling(r: int, alpha: float, use_rslora: bool) -> float:
    """``alpha / sqrt(r)`` with rsLoRA, else ``alpha / r``."""
    return alpha / math.sqrt(r) if use_rslora else alpha / r


class LoRALinear(nn.Module):
    """Linear layer wrapped with a LoRA low-rank residual.

    ``use_rslora=True`` sets ``scaling = alpha / sqrt(r)`` (rsLoRA) instead of ``alpha / r``.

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
    adapters). The base is never moved, recast or replaced. An
    uninitialized ``nn.LazyLinear`` has no shape yet, so it is refused
    (``ValueError``).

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
        use_rslora: bool = False,
    ):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear requires an nn.Linear base, got {type(base).__name__}")
        refuse_lazy_base(base, "LoRALinear")
        # Checked before the base is frozen.
        r = _require_lora_options(r, alpha, dropout)
        _require_flag(use_rslora, "use_rslora", "LoRALinear")

        self.base = base
        # Freeze every parameter of the wrapped layer — the LoRA residual
        # is the only trainable bit going forward.
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.use_rslora = use_rslora
        # `scaling = alpha / r` keeps the effective LR independent of r
        # — common LoRA convention. rsLoRA's alpha / sqrt(r) keeps the
        # update's scale stable as r grows (Kalajdzievski, 2023).
        self.scaling = _lora_scaling(r, alpha, use_rslora)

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

    # Class defaults, so a LoRALinear pickled before merge_lora existed loads unmerged and enabled.
    merged: bool = False
    disabled: bool = False
    use_rslora: bool = False
    init: str = "default"  # "pissa" once apply_lora_to(init="pissa") moved the base's top directions into A and B
    # A PiSSA layer's initial lora_A / lora_B: non-persistent buffers, registered by apply_lora_to (FIX-178).
    pissa_A: torch.Tensor
    pissa_B: torch.Tensor
    # True only inside _merged_state_as_base: a merged layer's state is then its base layer's (FIX-175).
    _state_as_base: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            # The base weight already holds (α/r)·B·A.
            return self.base(x)
        if self.disabled:
            # The base alone. PiSSA moved the weight's principal part into the initial
            # factors, so a PiSSA layer adds that part back (FIX-178).
            if self.init == "pissa":
                return self.base(x) + (x @ self.pissa_A.t() @ self.pissa_B.t()) * self.scaling
            return self.base(x)
        # Base forward stays unchanged — frozen W·x + b. The LoRA path
        # adds (α/r) · B(A(dropout(x))).
        base_out = self.base(x)
        lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + lora_out * self.scaling

    def extra_repr(self) -> str:
        options = (", use_rslora=True" if self.use_rslora else "") + (
            f", init={self.init}" if self.init != "default" else ""
        )
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, scaling={self.scaling}{options}"
        )

    def _save_to_state_dict(self, destination, prefix, keep_vars):  # type: ignore[no-untyped-def]
        if self.merged:
            if self._state_as_base:
                # The base Linear, a child module, saves the merged weight and the bias; lora_A and lora_B,
                # which the merged forward never reads, are left out (FIX-175).
                return
            raise RuntimeError(
                f"LoRALinear {prefix[:-1] or '<root>'} is merged into its base weight, so its state would count "
                "the adapter twice. Call unmerge_lora(module) before state_dict()."
            )
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self.merged:
            raise RuntimeError(
                f"LoRALinear {prefix[:-1] or '<root>'} is merged into its base weight, so loading state into it "
                "would count the adapter twice. Call unmerge_lora(module) before load_state_dict()."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def apply_lora_to(
    module: nn.Module,
    *name_patterns: str,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    use_rslora: bool = False,
    init: str = "default",
    freeze_others: bool = False,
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
        use_rslora: ``True`` scales the residual by ``alpha / sqrt(r)``
            (rsLoRA) instead of ``alpha / r``. A ``bool``.
        init: ``"default"`` (Kaiming-uniform ``lora_A``, zero ``lora_B``:
            the output is unchanged at step 0) or ``"pissa"``: ``lora_A``
            and ``lora_B`` take the base weight's top-``r`` singular
            directions and the base keeps the rest, so the output is
            unchanged up to rounding. A PiSSA layer cannot be saved
            adapter-only (:func:`save_lora_weights` refuses it). It keeps
            its initial factors in the buffers ``pissa_A`` / ``pissa_B``,
            which ``state_dict()`` leaves out, so :func:`disable_adapters`
            can add the principal part back.
        freeze_others: ``True`` sets ``requires_grad=False`` on every
            parameter of ``module`` except each LoRA layer's ``lora_A`` /
            ``lora_B`` and each DoRA layer's ``magnitude``, whether
            wrapped by this call or earlier. A ``bool``.

    Returns:
        The count of layers wrapped — unique registration slots, so a
        shared container's Linear counts once (may be 0 if no patterns
        match).

    Raises:
        ValueError: if ``r``, ``alpha``, ``dropout``, ``use_rslora``, ``init`` or ``freeze_others`` is invalid (a
            ``bool``, a string, ``None``, a non-integral ``r``, NaN or out of
            range; the message names the field), if ``name_patterns`` is
            empty, if a selected Linear is registered under more than one
            name, or if its parent reads its weight directly
            (``nn.MultiheadAttention.out_proj``, a torch Transformer layer's
            ``linear1`` / ``linear2``), if a selected Linear is an
            uninitialized ``nn.LazyLinear`` (run one forward pass first),
            if ``init="pissa"`` meets a weight it cannot rewrite (tied, parametrized, pruned, quantized, under a forward hook or forward pre-hook, on the meta device, NaN / infinite) or one with fewer rows or columns than ``r``, or if ``freeze_others=True`` finds no LoRA layer; nothing is modified.

    **Idempotency note:** if a layer is already a :class:`LoRALinear`,
    its inner ``.base`` is skipped — re-applying ``apply_lora_to``
    against the same patterns is a no-op for layers that already
    carry a LoRA wrapper. The function returns the count of NEW wraps.
    """
    # Options first, so a call that matches nothing refuses them too.
    r = _require_lora_options(r, alpha, dropout)
    _require_flag(use_rslora, "use_rslora", "apply_lora_to")
    _require_flag(freeze_others, "freeze_others", "apply_lora_to")
    if init not in ("default", "pissa"):
        raise ValueError(f"apply_lora_to: init must be 'default' or 'pissa', got {shown(init)}")
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if init == "pissa":
        # Every SVD is computed, and every target checked, before the first wrapper is built.
        targets = select_linear_slots(
            module, name_patterns, skip_inside=LoRALinear, refuse_lazy=True, helper="apply_lora_to"
        )
        owners = _parameter_owners(module)
        paths = {id(sub): path for path, sub in module.named_modules()}
        scaling = _lora_scaling(r, alpha, use_rslora)
        for parent, attr in targets:
            base = getattr(parent, attr)
            factors[id(base)] = _pissa_factors(base, paths.get(id(base), attr), owners, r, scaling)
    # Two-phase: the whole matched set (aliases included — FIX-014) is
    # validated before the first wrapper is built, then each slot is wrapped.
    count = wrap_selected_linears(
        module,
        name_patterns,
        skip_inside=LoRALinear,
        refuse_lazy=True,
        helper="apply_lora_to",
        wrap=lambda base: LoRALinear(base, r=r, alpha=alpha, dropout=dropout, use_rslora=use_rslora),
    )
    if factors:
        with torch.no_grad():
            for _, layer in _lora_layers(module):
                if id(layer.base) in factors:
                    lora_A, lora_B = factors[id(layer.base)]
                    layer.lora_A.copy_(lora_A)
                    layer.lora_B.copy_(lora_B)
                    # Kept out of state_dict(): disable_adapters adds their product back (FIX-178).
                    layer.register_buffer("pissa_A", layer.lora_A.detach().clone(), persistent=False)
                    layer.register_buffer("pissa_B", layer.lora_B.detach().clone(), persistent=False)
                    weight = layer.base.weight
                    delta = _lora_delta(layer)  # from the stored A and B, so the init output is the base's
                    weight.copy_((weight.to(delta.dtype) - delta).to(weight.dtype))
                    layer.init = "pissa"
    if freeze_others:
        _freeze_all_but_lora(module)
    return count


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


def _saved_scaling_rule(saved: dict, sub: LoRALinear) -> bool | None:
    """The ``use_rslora`` the layer record ``saved`` was written with, when its
    ``r`` and ``alpha`` equal ``sub``'s so that only the scaling rule can
    differ (FIX-195); ``None`` when ``r`` or ``alpha`` differ, or when the
    saved ``scaling`` matches neither rule."""
    if saved["r"] != sub.r or not math.isclose(saved["alpha"], sub.alpha, rel_tol=1e-6):
        return None
    for use_rslora in (True, False):
        if math.isclose(saved["scaling"], _lora_scaling(sub.r, sub.alpha, use_rslora), rel_tol=1e-6):
            return use_rslora
    return None


def _fits_scaling_rule(saved: dict, sub: LoRALinear, use_rslora: bool) -> bool:
    """Whether ``sub``, wrapped again with its own ``r`` and ``alpha`` under
    ``use_rslora``, would have the ``r`` and ``scaling`` of the layer record
    ``saved`` (FIX-220)."""
    return saved["r"] == sub.r and math.isclose(
        saved["scaling"], _lora_scaling(sub.r, sub.alpha, use_rslora), rel_tol=1e-6
    )


def _rewrap_remedy(rewrap: dict[bool, list[str]]) -> str:
    """The remedy that names the layers to wrap again, by the ``use_rslora``
    each was saved with (FIX-220): at most five paths per rule."""
    groups = []
    for use_rslora in (True, False):
        paths = rewrap[use_rslora]
        if not paths:
            continue
        names = ", ".join(paths[:5]) + (f" and {len(paths) - 5} more" if len(paths) > 5 else "")
        patterns = ", ".join(repr(path) for path in paths[:5])
        groups.append(
            f"{names} with use_rslora={use_rslora} (apply_lora_to(module, {patterns}, ..., use_rslora={use_rslora}))"
        )
    return (
        "The saved r and alpha match; only the scaling rule differs, for these layers only: wrap "
        f"{' and '.join(groups)} before loading, and wrap the other layers as they are now."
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
    compared: list[tuple[LoRALinear, dict]] = []  # every layer with a record, matching or not (FIX-220)
    # The mismatched layers by the use_rslora each was saved with; None once one differs in r or alpha (FIX-195).
    rewrap: dict[bool, list[str]] | None = {True: [], False: []}
    for path, sub in module.named_modules():
        saved = metadata["layers"].get(path)
        if not isinstance(sub, LoRALinear) or saved is None:
            continue
        compared.append((sub, saved))
        if saved["r"] != sub.r or not math.isclose(saved["scaling"], sub.scaling, rel_tol=1e-6):
            mismatched.append(
                f"{path or '<root>'}: saved r={saved['r']}, alpha={saved['alpha']}, scaling={saved['scaling']}; "
                f"here r={sub.r}, alpha={sub.alpha}, scaling={sub.scaling}"
            )
            rule = _saved_scaling_rule(saved, sub)
            if rule is None:
                rewrap = None
            elif rewrap is not None:
                rewrap[rule].append(path or "<root>")
    if mismatched:
        remedy = "Wrap the module with the saved r and alpha before loading."
        if rewrap is not None:
            # One use_rslora for the whole module is the remedy only when every compared layer would then
            # match its record, the layers that match today included (FIX-220).
            whole = [
                use_rslora
                for use_rslora in (True, False)
                if all(_fits_scaling_rule(saved, sub, use_rslora) for sub, saved in compared)
            ]
            if whole:
                remedy = (
                    "The saved r and alpha match; only the scaling rule differs: wrap the module with "
                    f"use_rslora={whole[0]} before loading."
                )
            else:
                remedy = _rewrap_remedy(rewrap)
        raise ValueError(
            f"{fn_name}: the source was saved with other LoRA settings than this module's layers, nothing was "
            f"loaded: {'; '.join(mismatched[:5])}. {remedy}"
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

    A layer initialised with ``init="pissa"`` is refused (``ValueError``, nothing written): its base weight no longer holds the original values, so persist it with the full ``state_dict()``.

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

    pissa = [
        name or "<root>" for name, sub in module.named_modules() if isinstance(sub, LoRALinear) and sub.init == "pissa"
    ]
    if pissa:
        raise ValueError(
            f"save_lora_weights cannot save {', '.join(pissa[:5])} adapter-only: PiSSA moved the top singular "
            "directions out of the base weight, so lora_A / lora_B on the original base give another model. Save "
            "the full module state_dict(). Nothing was written."
        )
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
    return _save_owned(sd, path)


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

    A source with the record is an adapter trained on an unchanged base, so
    a layer of ``module`` wrapped with ``init="pissa"`` refuses its factors
    with ``ValueError``: PiSSA moved part of that base weight into its own
    factors. A source without the record is not checked. The full
    ``state_dict()`` of a PiSSA net belongs only on the same base, wrapped
    the same way.
    """
    merged = [path or "<root>" for path, sub in module.named_modules() if isinstance(sub, LoRALinear) and sub.merged]
    if merged:
        raise RuntimeError(
            f"load_lora_weights: {', '.join(merged[:5])} merged into the base weight; call unmerge_lora(module) "
            "first. Nothing was loaded."
        )
    raw = _resolve_source_to_state_dict(source, "load_lora_weights")
    metadata = getattr(raw, _LORA_METADATA_ATTR, None)
    sd = _lora_keys_only(module, raw)
    if metadata is not None:
        _refuse_lora_settings_mismatch(module, metadata, "load_lora_weights")
        # save_lora_weights, which writes the record, never saves a PiSSA layer.
        pissa = [
            path or "<root>"
            for path, sub in module.named_modules()
            if isinstance(sub, LoRALinear)
            and sub.init == "pissa"
            and any((f"{path}.{name}" if path else name) in sd for name in _LORA_OWNED)
        ]
        if pissa:
            raise ValueError(
                f"load_lora_weights: {', '.join(pissa[:5])} wrapped with init='pissa', which moved part of the base "
                "weight into its own factors, so this adapter would give another model; nothing was loaded. Wrap the "
                "original module with init='default' and load the adapter into that."
            )
    elif sd and isinstance(source, (str, Path)):
        _warn_at_user_frame(
            f"load_lora_weights: {source} records no LoRA settings (r, alpha, scaling), so they cannot be "
            "checked against this module's layers. Re-save it with save_lora_weights to record them.",
            UserWarning,
            once_per_location=True,
        )
    return _load_owned(module, sd, "load_lora_weights")


def _weight_rewrite_problem(base: nn.Linear) -> str | None:
    """Why rewriting ``base.weight`` in place would not act like the LoRA
    residual; ``None`` when it would. Shared by :func:`merge_lora` and
    ``apply_lora_to(init="pissa")``."""
    from ..surgery._utils import hook_kinds  # keeps the surgery primitives out of an nnx.peft import
    from .dora import _is_torchao_tensor  # dora imports lora at module level: a top-level import would cycle

    if type(base).forward is not nn.Linear.forward or "forward" in base.__dict__:
        return "the layer has its own forward, which may not read the weight linearly"
    if parametrize.is_parametrized(base, "weight"):
        return "the weight is parametrized (torch.nn.utils.parametrize) and is recomputed on every read"
    masks, norms = legacy_reparameterizations(base)
    if masks or norms:
        return "the weight is recomputed by a prune mask or a legacy weight_norm / spectral_norm hook"
    # A backward hook changes no output, so only these two count.
    hooks = [kind for kind in hook_kinds(base) if kind.startswith("forward")]
    if hooks:
        return (
            f"the layer has a {' and a '.join(hooks)}, which acts on the base alone and would act on the adapter's "
            "part too. NNx cannot tell a hook that only observes: remove such a hook first and register it again after"
        )
    weight = base._parameters.get("weight")
    if weight is None or _is_torchao_tensor(weight) or not weight.is_floating_point():
        return "the weight is not a plain floating-point tensor (a quantized weight, say)"
    return None


def _lora_layers(module: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(path or "<root>", sub) for path, sub in module.named_modules() if isinstance(sub, LoRALinear)]


def _lora_delta(layer: LoRALinear) -> torch.Tensor:
    """``scaling · B @ A`` in float32 (float64 for a float64 weight), on the weight's device."""
    weight = layer.base.weight
    compute = torch.float64 if weight.dtype == torch.float64 else torch.float32
    delta = layer.lora_B.detach().to(device=weight.device, dtype=compute) @ layer.lora_A.detach().to(
        device=weight.device, dtype=compute
    )
    return delta * layer.scaling


def _refuse_unmergeable(module: nn.Module, layers: list[tuple[str, LoRALinear]], fn_name: str) -> None:
    from .dora import DoRALinear  # dora imports lora at module level: a top-level import would cycle

    dora = [path for path, layer in layers if isinstance(layer, DoRALinear)]
    if dora:
        raise TypeError(
            f"{fn_name} cannot merge the DoRALinear layer(s) {', '.join(dora[:5])}: DoRA rescales the merged weight "
            "by its magnitude, which unmerge_lora cannot undo. Nothing was changed."
        )
    disabled = [path for path, layer in layers if layer.disabled]
    if disabled:
        raise RuntimeError(
            f"{fn_name}: {', '.join(disabled[:5])} disabled by disable_adapters; call it after the with block. "
            "Nothing was changed."
        )
    owners = _parameter_owners(module)
    for path, layer in layers:
        problem = _weight_rewrite_problem(layer.base)
        if problem is not None:
            raise ValueError(
                f"{fn_name} cannot rewrite the base weight of {path}: {problem}. Keep this adapter unmerged. "
                "Nothing was changed."
            )
        own = "base.weight" if path == "<root>" else f"{path}.base.weight"
        others = [name for name in owners.get(id(layer.base.weight), []) if name != own]
        if others:
            raise ValueError(
                f"{fn_name} cannot rewrite the base weight of {path}: the tensor is also registered as "
                f"{', '.join(others[:5])} (tied weights), which would change too. Nothing was changed."
            )


@torch.no_grad()
def merge_lora(module: nn.Module) -> int:
    """Add each LoRA layer's ``scaling · B @ A`` into its base weight, so the layer runs as one Linear.

    Every :class:`LoRALinear` in ``module`` that is not merged yet is
    merged; one already merged is skipped, so a second call returns 0.
    A merged layer's forward is ``base(x)`` with the summed weight: no
    second matmul and no LoRA dropout. The sum is computed in float32
    (float64 for a float64 weight) and stored in the weight's dtype, so
    a float16 / bfloat16 weight is rounded once. :func:`unmerge_lora`
    subtracts the same product; train only unmerged layers, since an
    update to ``lora_A`` / ``lora_B`` while merged makes unmerge
    subtract a different product.

    A merged layer refuses ``state_dict()`` and ``load_state_dict()``
    (the adapter would count twice), and :func:`save_lora_weights` /
    :func:`load_lora_weights` with it. Unmerge first.

    ``NNModel.to_onnx`` (under both exporters), ``NNModel.to_pt2`` and
    ``nnx.viz.netron_export`` export a merged net: the graph holds each
    merged weight and bias, and no ``lora_A`` / ``lora_B``.

    Every layer is checked before any weight changes. Raises:
        TypeError: a :class:`~nnx.peft.DoRALinear` layer is present.
        RuntimeError: a layer is inside :func:`disable_adapters`.
        ValueError: a base weight cannot be rewritten in place (its
            layer has its own forward, the weight is parametrized, under
            a prune mask or legacy norm hook, quantized, or tied to
            another parameter inside ``module``), or its layer has a
            forward hook or forward pre-hook. Such a hook acts on the base
            alone, and merging would run it on the adapter's part too. One
            that only observes is refused as well, since NNx cannot tell:
            remove it, merge, and register it again.

    Returns:
        The number of layers merged by this call.
    """
    layers = [(path, layer) for path, layer in _lora_layers(module) if not layer.merged]
    _refuse_unmergeable(module, layers, "merge_lora")
    for _, layer in layers:
        weight = layer.base.weight
        delta = _lora_delta(layer)
        weight.copy_((weight.to(delta.dtype) + delta).to(weight.dtype))
        layer.merged = True
    return len(layers)


@torch.no_grad()
def unmerge_lora(module: nn.Module) -> int:
    """Subtract each merged LoRA layer's ``scaling · B @ A`` from its base weight and restore the LoRA forward.

    The inverse of :func:`merge_lora`: layers that are not merged are
    skipped, so a call on an unmerged module returns 0. The base weight
    comes back up to float rounding (about 1e-7 relative for a float32
    weight; one rounding step of the weight dtype for float16 /
    bfloat16).

    Returns:
        The number of layers unmerged by this call.
    """
    layers = [layer for _, layer in _lora_layers(module) if layer.merged]
    for layer in layers:
        weight = layer.base.weight
        delta = _lora_delta(layer)
        weight.copy_((weight.to(delta.dtype) - delta).to(weight.dtype))
        layer.merged = False
    return len(layers)


@contextmanager
def _merged_state_as_base(module: nn.Module) -> Iterator[None]:
    """Inside the ``with`` block, each merged :class:`LoRALinear` in ``module``
    gives its base layer's state from ``state_dict()`` (the merged weight and
    the bias) instead of refusing, and leaves out ``lora_A`` and ``lora_B``,
    which its forward does not read. ``NNModel.to_onnx`` exports inside it:
    the TorchScript exporter and the unread-state check both call
    ``state_dict()`` (FIX-175). On exit, normal or by an exception, every
    merged layer refuses ``state_dict()`` again. Unmerged layers are not
    affected. A nested block leaves the flags to the outer one."""
    layers = [layer for _, layer in _lora_layers(module) if layer.merged and not layer._state_as_base]
    for layer in layers:
        layer._state_as_base = True
    try:
        yield
    finally:
        for layer in layers:
            del layer._state_as_base


@contextmanager
def disable_adapters(module: nn.Module) -> Iterator[int]:
    """Run every LoRA and DoRA layer in ``module`` as its base layer inside a ``with`` block.

    Inside the block each :class:`LoRALinear` (and
    :class:`~nnx.peft.DoRALinear`) returns ``base(x)``, so the output
    equals the model before the adapters were applied. A layer wrapped
    with ``apply_lora_to(init="pissa")`` returns
    ``base(x) + scaling · pissa_B(pissa_A(x))`` instead: its buffers
    ``pissa_A`` / ``pissa_B`` hold the initial factors, whose product
    PiSSA moved out of the base weight, so the layer computes its
    pre-PiSSA output up to float rounding however far ``lora_A`` /
    ``lora_B`` have trained. On exit, normal or by an exception, every
    layer gets back the flag it had, so the blocks nest. No weight or
    ``requires_grad`` flag changes, so a graph built before the block
    still backpropagates. IA3, prefix and prompt tuners are not
    affected.

    Raises:
        RuntimeError: a layer is merged (its base weight holds the
            adapter, so the base alone is not available); call
            :func:`unmerge_lora` first.

    Yields:
        The number of LoRA / DoRA layers in ``module``.
    """
    layers = _lora_layers(module)
    merged = [path for path, layer in layers if layer.merged]
    if merged:
        raise RuntimeError(
            f"disable_adapters: {', '.join(merged[:5])} merged into the base weight, so the base alone is not "
            "available; call unmerge_lora(module) first"
        )
    saved = [(layer, layer.disabled) for _, layer in layers]
    for layer, _ in saved:
        layer.disabled = True
    try:
        yield len(saved)
    finally:
        for layer, flag in saved:
            layer.disabled = flag


def _parameter_owners(module: nn.Module) -> dict[int, list[str]]:
    """Every registration name of each parameter in ``module``, keyed by ``id``: two names on one tensor are a tie."""
    owners: dict[int, list[str]] = {}
    for path, sub in module.named_modules():
        for name, param in sub._parameters.items():
            if param is not None:
                owners.setdefault(id(param), []).append(f"{path}.{name}" if path else name)
    return owners


@torch.no_grad()
def _pissa_factors(
    base: nn.Linear, path: str, owners: dict[int, list[str]], r: int, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """PiSSA's ``(lora_A, lora_B)`` for ``base``: the top-``r`` singular
    triplets of its weight split as ``sqrt(S / scaling)`` on each side, so
    ``scaling · B @ A`` is the weight's best rank-``r`` part. Refuses
    (``ValueError``) a weight that cannot be rewritten in place."""
    weight = base._parameters.get("weight")
    problem = _weight_rewrite_problem(base)
    own = f"{path}.weight" if path else "weight"
    others = [name for name in owners.get(id(weight), []) if name != own]
    if problem is None and others:
        problem = f"the tensor is also registered as {', '.join(others[:5])} (tied weights), which would change too"
    if problem is None and weight is not None:
        if weight.is_meta:
            problem = "the weight is on the meta device and has no values"
        elif r > min(weight.shape):
            problem = f"r={r} exceeds min(out_features, in_features)={min(weight.shape)}"
        elif not bool(torch.isfinite(weight).all()):
            problem = "the weight holds NaN or infinite values"
    if problem is not None or weight is None:
        raise ValueError(f"apply_lora_to(init='pissa') cannot initialize {path}: {problem}. Nothing was modified.")
    compute = torch.float64 if weight.dtype == torch.float64 else torch.float32
    U, S, Vh = torch.linalg.svd(weight.detach().to(compute), full_matrices=False)
    root = (S[:r] / scaling).sqrt()
    lora_A = root.unsqueeze(1) * Vh[:r]  # (r, in) = diag(root) @ Vh_r
    lora_B = U[:, :r] * root.unsqueeze(0)  # (out, r) = U_r @ diag(root)
    return lora_A.to(weight.dtype), lora_B.to(weight.dtype)


def _freeze_all_but_lora(module: nn.Module) -> None:
    """``requires_grad=False`` on every parameter of ``module`` except each
    LoRA layer's ``lora_A`` / ``lora_B`` and each DoRA layer's ``magnitude``."""
    from .dora import DoRALinear  # dora imports lora at module level: a top-level import would cycle

    layers = _lora_layers(module)
    if not layers:
        raise ValueError(
            "apply_lora_to(freeze_others=True): the module has no LoRA layer, so every parameter would be frozen. "
            "Check the name patterns. Nothing was modified."
        )
    keep = {id(layer.lora_A) for _, layer in layers} | {id(layer.lora_B) for _, layer in layers}
    keep |= {id(layer.magnitude) for _, layer in layers if isinstance(layer, DoRALinear)}
    for param in module.parameters():
        if id(param) not in keep:
            param.requires_grad_(False)
