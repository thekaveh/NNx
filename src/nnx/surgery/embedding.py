"""Expand an :class:`nn.Embedding`'s row count.

Use cases: extending the vocabulary of a pretrained embedding for a
downstream task, adding extra special tokens, or appending an
"out-of-vocab" / "unknown" bin. The contract:

  - The original ``num_embeddings`` rows are copied verbatim into the
    new layer — pretrained behavior on existing token IDs is unchanged.
  - The new rows (indices ``[old_num, new_num)``) are initialized by a
    declared strategy: ``"zeros"`` (deterministic, safe default) or
    ``"copy_mean"`` (each new row equals the mean of the original rows
    — a reasonable warm-start for embedding fine-tuning).
  - A boolean *frozen_mask* of shape ``(new_num,)`` is returned
    alongside the new layer: ``True`` for the original rows (caller
    should keep them frozen), ``False`` for the new rows (trainable).
    The caller can plug the mask into a custom optimizer / hook to
    enforce row-level freezing — :class:`nn.Embedding` itself doesn't
    expose per-row gradients.

The function returns a tuple ``(new_emb, frozen_mask)``. The original
``emb`` is untouched.
"""

from __future__ import annotations

from typing import Literal, cast

import torch
from torch import nn
from torch.nn.utils import skip_init

from .._validation import require_count
from ._utils import copy_param_roles, refuse_hooked, refuse_parametrized, stock_forward

InitStrategy = Literal["zeros", "copy_mean"]


def expand_embedding(
    emb: nn.Embedding,
    *,
    new_num_embeddings: int,
    init: InitStrategy = "zeros",
) -> tuple[nn.Embedding, torch.Tensor]:
    """Return a larger Embedding whose first rows match ``emb`` exactly.

    Args:
        emb: the source embedding. Its weights are read but not
            mutated.
        new_num_embeddings: the desired ``num_embeddings`` for the
            returned layer. Must be strictly greater than the current.
        init: how to initialize the new rows. ``"zeros"`` — fill with
            zeros (default; deterministic, safe). ``"copy_mean"`` —
            fill each new row with the per-column mean of the original
            rows.

    Returns:
        ``(new_emb, frozen_mask)`` where ``new_emb`` is a fresh
        :class:`nn.Embedding` with the original rows preserved, and
        ``frozen_mask`` is a bool tensor of shape
        ``(new_num_embeddings,)`` marking the original rows (``True``)
        as candidates for freezing during refinement.

    Raises:
        TypeError: if ``emb`` is not :class:`nn.Embedding` (or a subclass
            with its own ``forward``).
        ValueError: if ``emb`` holds a quantized torchao weight, which cannot be read as values;
            or if ``init`` is ``"copy_mean"`` and ``emb`` has no rows to average;
            if ``new_num_embeddings`` is not an integer strictly greater,
            if ``init`` is unknown, or if ``emb`` carries a parametrization, a
            legacy ``weight_norm`` / ``spectral_norm`` hook or an unbaked prune
            mask; or if ``emb`` has any other forward hook, forward pre-hook,
            backward hook or backward pre-hook (NEFTune-style noise, a scale),
            which would stay on the source table. Raised before the new table
            is allocated; ``emb`` and its hooks are left unchanged.
    """
    if not stock_forward(emb, nn.Embedding):  # a subclass's own forward would be dropped
        raise TypeError(f"expand_embedding requires an nn.Embedding, got {type(emb).__name__}")
    from ..peft.dora import _is_torchao_tensor  # local: nnx.peft imports nnx.transforms

    weight = getattr(emb, "weight", None)
    if isinstance(weight, torch.Tensor) and _is_torchao_tensor(weight):  # before the new table is allocated
        raise ValueError(
            f"expand_embedding cannot read the weight of a {type(weight).__name__} as values; "
            "expand the float model before you quantize"
        )
    refuse_parametrized(emb, "expand_embedding's Embedding")
    # The hook would stay on the source table, not run on the new one.
    refuse_hooked(emb, f"expand_embedding's {emb!r}")
    old_num = emb.num_embeddings
    if init == "copy_mean" and old_num == 0:
        raise ValueError("expand_embedding with init='copy_mean' needs at least one original row to average")
    new_num_embeddings = require_count(new_num_embeddings, "new_num_embeddings", owner="expand_embedding", minimum=1)
    if new_num_embeddings <= old_num:
        raise ValueError(f"new_num_embeddings must be > current ({old_num}); got {new_num_embeddings}")
    if init not in ("zeros", "copy_mean"):
        raise ValueError(f"unknown init strategy {init!r}; expected 'zeros' or 'copy_mean'")

    dim = emb.embedding_dim
    # skip_init: every row is overwritten below (originals copied, new
    # rows zeroed / mean-filled), so meta-device construction avoids
    # consuming global RNG on a discarded normal_ init.
    new_emb = cast(
        nn.Embedding,
        skip_init(
            nn.Embedding,
            num_embeddings=new_num_embeddings,
            embedding_dim=dim,
            padding_idx=emb.padding_idx,
            max_norm=emb.max_norm,
            norm_type=emb.norm_type,
            scale_grad_by_freq=emb.scale_grad_by_freq,
            sparse=emb.sparse,
            dtype=emb.weight.dtype,
            device=emb.weight.device,
        ),
    )
    with torch.no_grad():
        # Preserve the original rows exactly.
        new_emb.weight[:old_num].copy_(emb.weight.data)

        # Initialize the new rows by the chosen strategy.
        if init == "zeros":
            new_emb.weight[old_num:].zero_()
        elif init == "copy_mean":
            # Mean across rows of the original embedding — a per-column
            # vector — broadcast into every new row.
            row_mean = emb.weight.data.mean(dim=0, keepdim=True)  # (1, dim)
            new_emb.weight[old_num:].copy_(row_mean.expand(new_num_embeddings - old_num, dim))
    # A frozen source stays frozen; the mode carries over too.
    copy_param_roles(emb, new_emb)

    # Frozen mask: True for rows that came from the original embedding.
    frozen_mask = torch.zeros(new_num_embeddings, dtype=torch.bool, device=emb.weight.device)
    frozen_mask[:old_num] = True
    return new_emb, frozen_mask
