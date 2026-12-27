"""Load pretrained weights from sources other than NNCheckpoint.

NNCheckpoint is the library's native format — pickled object carrying
net_state plus the params used to construct the net. For fine-tuning
work the user often starts from weights that DIDN'T come from nnx:
torchvision checkpoints, HuggingFace `pytorch_model.bin`, raw
state-dicts saved by a colleague.

This module handles those cases. Key remapping (foreign-layer-name →
local-layer-name) lets you adapt naming conventions without manually
rewriting state-dicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn

from ..models import reshaped_keys, state_shape


@dataclass(frozen=True, slots=True)
class LoadPretrainedResult:
    """Outcome of a :func:`load_pretrained` call.

    Compared with :meth:`torch.nn.Module.load_state_dict`, this gives
    you back not just the missing/unexpected keys but also the list
    of keys actually applied (after any remapping) — useful for
    confirming the load did what you intended.
    """

    loaded_keys: list[str]  # keys present in source AND module (after remap)
    missing_keys: list[str]  # in module's state_dict, not in source
    unexpected_keys: list[str]  # in source, no match in module


def _same_values(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two source tensors would load the same values (NaN equals NaN).
    Uninitialized and meta tensors have none to compare."""
    if any(nn.parameter.is_lazy(t) or t.is_meta for t in (a, b)):
        return True
    a, b = a.detach(), b.detach().to(a.device)
    return a.shape == b.shape and bool(((a == b) | ((a != a) & (b != b))).all())


def load_pretrained(
    module: nn.Module,
    source: Union[str, Path, dict, nn.Module],
    *,
    key_map: Optional[dict[str, str]] = None,
    strict: bool = False,
    prefix: Optional[str] = None,
) -> LoadPretrainedResult:
    """Load weights into ``module`` from an external source.

    The source can be:
      - a path (str or Path) to a ``.pt`` / ``.pth`` file holding a
        state-dict (loaded with ``weights_only=True`` for safety);
      - a state-dict (``dict``) already in memory;
      - another ``nn.Module``, in which case its state-dict is used.

    Args:
        module: target module to load into. Mutated in place.
        source: see above.
        key_map: optional remapping from source keys to target keys,
            applied AFTER ``prefix`` stripping and BEFORE matching.
            Each entry is a **prefix** substitution: for the first
            key in ``key_map`` whose prefix matches the source key,
            that prefix is replaced with the mapped value. E.g.,
            ``{"backbone.": "net."}`` rewrites ``backbone.conv1.weight``
            to ``net.conv1.weight``; later occurrences of ``backbone.``
            mid-string are NOT touched. First-match-wins; subsequent
            entries don't fire once a key has been remapped.
        strict: when True, raise if any source key has no target match
            OR any target key has no source. Default False (fine-tuning
            commonly partial-loads). Either way a key both sides hold
            with different shapes raises ``RuntimeError`` before anything
            is copied. An uninitialized lazy tensor (``nn.LazyLinear``
            before its first forward) on either side matches any shape;
            loading materializes a lazy target from the source's shape.
            An uninitialized source tensor into a materialized target
            key also raises ``RuntimeError`` before anything is copied,
            as does a source that materializes only some of a lazy
            layer's tensors (``0.weight`` but not ``0.bias``).
        prefix: optional prefix to strip from source keys before
            matching. E.g., ``prefix="model."`` turns ``model.layer.0``
            into ``layer.0``. Applied BEFORE ``key_map``.

    Returns:
        :class:`LoadPretrainedResult` with the loaded / missing /
        unexpected key sets.

    Raises:
        ValueError: when ``prefix`` / ``key_map`` put two source keys with
            differing values on one target key, or the source holds differing
            values under two names of one target tensor (an untied source
            into a net with tied embeddings). Nothing is loaded. Equal values
            load.
    """
    # 1. Resolve `source` to a state-dict.
    if isinstance(source, nn.Module):
        src: dict = dict(source.state_dict())
    elif isinstance(source, (str, Path)):
        # weights_only=True is safe — state-dicts are tensors + scalars
        # only. Avoids the ACE risk that NNCheckpoint.from_file warns
        # about. Caller passing a malicious file gets a clean
        # UnpicklingError, not arbitrary code execution.
        src = torch.load(str(source), weights_only=True, map_location="cpu")
    elif isinstance(source, dict):
        src = dict(source)
    else:
        raise TypeError(f"load_pretrained: source must be a path, dict, or nn.Module; got {type(source).__name__}")

    # 2. Apply prefix-stripping (if requested) then key_map remapping.
    remapped: dict = {}
    for key, val in src.items():
        new_key = key
        if prefix is not None and new_key.startswith(prefix):
            new_key = new_key[len(prefix) :]
        if key_map:
            for foreign, local in key_map.items():
                if new_key.startswith(foreign):
                    new_key = local + new_key[len(foreign) :]
                    break
        if new_key in remapped:
            # Two source keys collapsed onto one target after prefix /
            # key_map rewriting. Identical tensors (tied weights stored
            # under two names) are harmless; differing ones would load
            # whichever came last — unpredictable, so raise.
            if not torch.equal(remapped[new_key], val):
                raise ValueError(
                    f"load_pretrained: remapping collapses multiple DIFFERING source keys onto {new_key!r} "
                    "— adjust `prefix` / `key_map` so targets stay unique."
                )
        remapped[new_key] = val

    # 3. Match against the target module's keys and pick the overlap.
    target_keys = set(module.state_dict().keys())
    source_keys = set(remapped.keys())

    loaded_keys = sorted(target_keys & source_keys)
    missing_keys = sorted(target_keys - source_keys)
    unexpected_keys = sorted(source_keys - target_keys)

    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(
            "load_pretrained(strict=True) found mismatches:\n"
            f"  missing in source:    {missing_keys}\n"
            f"  unexpected in source: {unexpected_keys}"
        )

    # A key both sides hold with different shapes would make load_state_dict
    # raise after it had already copied every other tensor: refuse first,
    # so a refused load leaves the module untouched. An uninitialized lazy
    # tensor has no shape yet and matches any: load_state_dict materializes it.
    # Only tensors have shapes: a module's `get_extra_state()` entry may be
    # any object, and load_state_dict hands it to `set_extra_state()` as is.
    target_state = module.state_dict()
    tensor_keys = [
        key
        for key in loaded_keys
        if isinstance(remapped[key], torch.Tensor) and isinstance(target_state[key], torch.Tensor)
    ]
    mismatched = [
        f"{key} {source_shape} -> {target_shape}"
        for key, source_shape, target_shape in reshaped_keys(remapped, target_state, tensor_keys)
    ]
    if mismatched:
        raise RuntimeError(
            "load_pretrained: these keys have different shapes in the source and the module (nothing was "
            f"loaded): {mismatched}. Drop them from the source, or rename them with key_map, to load the rest."
        )
    # The reverse cannot load at all: torch has no shape to copy from an
    # uninitialized source tensor into a materialized one, and would raise
    # only after copying the keys before it.
    unmaterialized = [
        key for key in tensor_keys if state_shape(remapped[key]) is None and state_shape(target_state[key]) is not None
    ]
    if unmaterialized:
        raise RuntimeError(
            "load_pretrained: these source keys are uninitialized lazy tensors but the module's are "
            f"materialized (nothing was loaded): {unmaterialized}. Run a forward through the source first, "
            "or drop them from the source, to load the rest."
        )
    # A lazy layer materializes tensor by tensor: a source holding only some
    # of its tensors (`0.weight` but not `0.bias`) would leave it half
    # materialized, and its first forward would fail. Refuse that as well.
    materializing = {
        key for key in tensor_keys if state_shape(target_state[key]) is None and state_shape(remapped[key]) is not None
    }
    lazy_by_owner: dict[str, list[str]] = {}
    for key, value in target_state.items():
        if nn.parameter.is_lazy(value):
            lazy_by_owner.setdefault(key.rpartition(".")[0], []).append(key)
    left_lazy = sorted(
        key
        for keys in lazy_by_owner.values()
        if materializing.intersection(keys)
        for key in keys
        if key not in materializing
    )
    if left_lazy:
        raise RuntimeError(
            "load_pretrained: the source materializes part of a lazy layer but not these of its tensors, "
            f"which would stay uninitialized (nothing was loaded): {left_lazy}. Give the source every tensor "
            "of a lazy layer, or none of them."
        )

    # Two names of one tensor (tied weights, a shared module) with differing
    # source values: the tensor would keep whichever is copied last, as for
    # the colliding source keys above.
    loaded_tensors = set(tensor_keys)
    names_of: dict[int, list[str]] = {}
    for key, tensor in module.state_dict(keep_vars=True).items():
        if key in loaded_tensors:
            names_of.setdefault(id(tensor), []).append(key)
    for names in names_of.values():
        differing = [name for name in names[1:] if not _same_values(remapped[names[0]], remapped[name])]
        if differing:
            raise ValueError(
                f"load_pretrained: the source holds differing values for one tensor of the module, {names[0]}, "
                f"{', '.join(differing)} (tied weights; nothing was loaded). Drop all but one of these keys from the "
                "source, or load into a module that does not tie them."
            )

    # 4. Apply only the overlapping keys. PyTorch's load_state_dict
    # with strict=False does this, but we've already computed the
    # intersection so we can pass just those entries.
    overlap = {k: remapped[k] for k in loaded_keys}
    module.load_state_dict(overlap, strict=False)

    return LoadPretrainedResult(
        loaded_keys=loaded_keys,
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
    )
