"""Shared source-resolution helper for PEFT adapter ``load_*_weights``.

Every PEFT ``load_<adapter>_weights(module, source)`` function accepts
either a filesystem path or a state-dict and resolves it to a plain
dict before applying adapter-specific key filtering. The resolution
step was duplicated verbatim across LoRA / IA3 / Prompt / Prefix and
carried a security-critical invariant — ``weights_only=True`` on the
``torch.load`` call — that needed to stay in sync across all four
sites. Centralized here so a future tightening (or relaxation under
documented context) happens in exactly one place.

The companion ``load_pretrained`` in ``nnx.finetune.loading`` accepts
an additional ``nn.Module`` source, so it deliberately does not consume
this helper — its surface is wider. Both paths load tensors with
``map_location="cpu"`` so a GPU-saved checkpoint restores on a CPU-only
machine.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Union

import torch
from torch import nn

from .._artifacts import atomic_torch_save
from ..models import reshaped_keys

PeftStateDictSource = Union[str, Path, dict]


def _resolve_source_to_state_dict(source: PeftStateDictSource, fn_name: str) -> dict:
    """Resolve a PEFT adapter checkpoint source to a plain state-dict.

    Path inputs go through ``torch.load(..., weights_only=True)`` so a
    user-supplied file cannot trigger arbitrary-code execution at
    unpickle time. Dict inputs pass through unchanged. Anything else
    surfaces a ``TypeError`` naming the calling function for an
    actionable error message at the API boundary.

    Args:
        source: either a path to a ``torch.save``-d state-dict or the
            state-dict itself.
        fn_name: the calling function's name (e.g.
            ``"load_lora_weights"``); used in the ``TypeError``
            message so the error names the entry point, not this
            helper.

    Returns:
        A plain dict whose values are tensors / scalars; ready for
        downstream key-filtering and ``load_state_dict(..., strict=False)``.
    """
    if isinstance(source, (str, Path)):
        # weights_only=True: the adapter checkpoint is a plain dict of
        # tensors with no Python objects, so the strict loader works
        # AND removes the arbitrary-code-execution risk on
        # user-supplied paths. map_location="cpu" lets a GPU-saved
        # adapter load on a CPU-only machine — the downstream
        # load_state_dict copies the tensors onto the target module's
        # device — matching nnx.finetune.load_pretrained.
        return torch.load(str(source), weights_only=True, map_location="cpu")
    if isinstance(source, dict):
        return source
    raise TypeError(f"{fn_name} source must be a path or dict, got {type(source).__name__}")


def _refuse_shape_mismatch(module: Any, sd: dict, fn_name: str) -> None:
    """Raise before anything is copied when an owned key's shape differs
    from the destination's: ``load_state_dict(strict=False)`` copies every
    matching tensor first and raises at the end, leaving a half-loaded
    module."""
    current = module.state_dict()
    keys = [key for key, value in sd.items() if key in current and hasattr(value, "shape")]
    mismatched = [f"{key}: {source} vs {target}" for key, source, target in reshaped_keys(sd, current, keys)]
    if mismatched:
        raise RuntimeError(f"{fn_name}: size mismatch, nothing was loaded: {'; '.join(mismatched[:5])}")


def _save_owned(owned_state: Mapping[str, Any], path: Union[str, Path]) -> str:
    """Save an adapter-only state dict (already restricted to the keys its
    family owns) to ``path`` atomically (:func:`nnx._artifacts.atomic_torch_save`:
    a failed save leaves the previous file intact); return ``str(path)`` so
    calls chain."""
    atomic_torch_save(owned_state, str(path))
    return str(path)


def _load_owned(module: nn.Module, owned_state: dict, fn_name: str) -> int:
    """Load an adapter-only state dict (already restricted to the keys
    ``module``'s own adapters register) into ``module``: refuse a
    wrong-shaped key before anything is copied, then
    ``load_state_dict(strict=False)``, and return the number of tensors
    that landed."""
    _refuse_shape_mismatch(module, owned_state, fn_name)
    result = module.load_state_dict(owned_state, strict=False)
    # strict=False silently drops keys that don't exist on the module
    # (e.g. loading into an un-adapted model) — subtract them so the
    # return value is the number of tensors that actually landed.
    return len(owned_state) - len(result.unexpected_keys)
