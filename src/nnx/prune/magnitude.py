"""Magnitude-based unstructured pruning.

Wraps :func:`torch.nn.utils.prune.l1_unstructured` with two
additions on top of the raw PyTorch API:

  1. **Pattern filter** — fnmatch glob against dotted submodule names
     (same convention as :func:`nnx.peft.apply_lora_to` /
     :func:`nnx.finetune.freeze`).
  2. **state_dict shape preservation** — by default, ``prune.remove`` is
     called immediately after each layer is pruned so the layer ends
     up with a plain ``weight`` tensor (with the zeroed entries baked
     in) instead of the reparameterization-time
     ``weight_orig`` + ``weight_mask`` pair. This keeps the network's
     ``state_dict`` schema identical to the unpruned network — pruned
     checkpoints load into unpruned code, and vice versa, with
     ``strict=True``. The trade-off is that the mask is gone: nothing
     enforces the zeros afterward, so any SUBSEQUENT training
     (fine-tuning included) immediately regrows the pruned entries and
     sparsity decays toward dense. Prune-then-finetune and iterative
     schedules must use ``bake=False`` (mask enforced through the
     reparameterization) and bake once at the very end. ``NNModel.train``
     refuses a registered net that still carries the reparameterization,
     because its checkpoints could not rebuild it: fine-tune such a net
     as ``NNModel(module=net)`` or with a custom loop.
"""

from __future__ import annotations

from typing import Optional

import torch.nn.utils.prune as torch_prune
from torch import nn

from .._reparameterization import weight_reparameterization
from .._validation import require_finite_real, shown
from ._select import _matched_linears, _patterns


def magnitude_prune(
    net: nn.Module,
    sparsity: float,
    *layer_patterns: str,
    layer_pattern: Optional[str] = None,
    bake: bool = True,
) -> int:
    """Zero the smallest-magnitude entries of every matched layer's weight.

    For each :class:`nn.Linear` of ``net`` one of whose dotted registration
    paths matches one of the layer patterns (fnmatch globs), call
    :func:`torch.nn.utils.prune.l1_unstructured` with
    ``amount=sparsity``. PyTorch's implementation zeros
    ``round(sparsity · weight.numel())`` entries — the ones with the
    smallest absolute value — per layer.

    Args:
        net: root module to walk. The function mutates ``net`` in place.
        sparsity: fraction of weights to zero, in ``[0, 1)``. ``0.0``
            is a valid no-op; ``1.0`` is rejected here — a fully-zeroed
            Linear is never useful (torch itself would accept
            ``amount=1.0`` and silently zero the whole weight).
        *layer_patterns: fnmatch globs against dotted submodule paths, as
            :func:`nnx.peft.apply_lora_to` takes them. Every registration
            path counts, so a Linear shared by two paths is selected
            through either and pruned once.
        layer_pattern: one more glob, kept for existing callers; it joins
            ``layer_patterns``. With neither, every :class:`nn.Linear`
            matches (``"*"``).
        bake: when ``True`` (default), call
            :func:`torch.nn.utils.prune.remove` immediately after each
            layer is pruned. The mask is baked into a plain ``weight``
            tensor, the reparameterization is dropped, and the
            ``state_dict`` keys stay identical to the pre-prune layout.
            When ``False``, the reparameterization stays in place — the
            ``state_dict`` carries ``<name>.weight_orig`` +
            ``<name>.weight_mask`` instead of ``<name>.weight``. Use
            ``False`` for iterative pruning schedules (e.g., 10% per
            epoch for N epochs) where successive ``magnitude_prune``
            calls need to compose with the existing mask. ``NNModel.train``
            refuses a registered net that still carries the masks: run
            such a schedule on ``NNModel(module=net)`` or a custom loop.

    Returns:
        The number of :class:`nn.Linear` submodules that were pruned.
        ``0`` if no pattern matched.

    Raises:
        ValueError: if ``sparsity`` is not a finite real number in ``[0, 1)``; if a matched
            Linear has a parametrized weight (a
            ``torch.nn.utils.parametrize`` parametrization such as
            ``parametrizations.weight_norm`` / ``spectral_norm`` /
            ``orthogonal``, or a legacy ``torch.nn.utils.weight_norm`` /
            ``spectral_norm`` hook), which torch's pruning cannot mask
            (the message lists every such Linear); or if ``bake=False``
            selects a Linear whose parent reads its weight directly
            (``nn.MultiheadAttention``'s ``out_proj``, or the ``base`` of
            a :class:`~nnx.peft.DoRALinear`). Every check runs before any
            layer is pruned, so a refused call modifies nothing.
        TypeError: if a layer pattern is not a string.

    **Idempotency note:** with ``bake=True``, calling ``magnitude_prune``
    twice at the same ``sparsity`` is a no-op for the second call —
    l1_unstructured picks the smallest-magnitude entries, which after the
    first prune are exactly the already-zeroed positions. With
    ``bake=False`` the masks compose: a second call prunes ``sparsity`` of
    the remaining weights (0.5 twice leaves 0.75 zero).
    """
    # A bool, a string, NaN or ±inf is refused by name; the range keeps its message.
    sparsity = require_finite_real(
        sparsity,
        "sparsity",
        owner="magnitude_prune",
        minimum=0,
        maximum=1,
        exclusive_max=True,
        domain_message=f"magnitude_prune sparsity must be in [0, 1), got {shown(sparsity, real=True)}",
    )

    # Two-phase: collect targets first (on every registration path, each Linear
    # once), then mutate, so no refusal below can leave the net half pruned.
    targets = _matched_linears(net, _patterns(layer_patterns, layer_pattern, "magnitude_prune"))
    # A parametrized weight is computed, not a registered Parameter, so torch's
    # pruning fails on it mid-loop, after earlier matches were already pruned
    # (FIX-086). Refuse every such target before touching any of them.
    reparameterized = [(name, kind) for name, mod in targets if (kind := weight_reparameterization(mod)) is not None]
    if reparameterized:
        named = [f"{name} ({kind})" for name, kind in reparameterized if name]
        subjects = [f"the root Linear ({kind})" for name, kind in reparameterized if not name]
        if named:
            subjects.append(f"{'Linears' if len(named) > 1 else 'Linear'} {', '.join(named)}")
        several = len(reparameterized) > 1
        # Excluding the root Linear with layer_pattern leaves nothing to prune,
        # so that remedy is offered only when every offender is a submodule.
        exclude = (
            "" if len(named) < len(reparameterized) else f" or exclude {'them' if several else 'it'} with layer_pattern"
        )
        raise ValueError(
            f"magnitude_prune: {' and '.join(subjects)} {'have' if several else 'has'} a parametrized weight, which "
            "torch's pruning cannot mask. Remove the parametrization first (torch.nn.utils.parametrize."
            "remove_parametrizations, or torch.nn.utils.remove_weight_norm / remove_spectral_norm for the legacy "
            f"hooks){exclude}. Nothing was modified."
        )
    if not bake:
        # The mask is applied by a forward pre-hook, which never runs when a
        # parent reads the Linear's weight directly (MultiheadAttention's
        # out_proj): its stale pruned weight breaks the second backward.
        from ..peft._targets import WEIGHT_READING_PARENTS

        read_directly = [
            f"{name}.{child_name}" if name else child_name
            for name, parent in net.named_modules()
            if isinstance(parent, WEIGHT_READING_PARENTS)
            for child_name, child in parent.named_children()
            if any(child is mod for _, mod in targets)
        ]
        if read_directly:
            raise ValueError(
                f"magnitude_prune(bake=False): {', '.join(read_directly)} are read by their parent's weight "
                "directly, so a mask could not apply; exclude them with layer_pattern or use bake=True. Nothing "
                "was modified."
            )
        # DoRALinear reads its base's weight directly as well (FIX-056); refused
        # here rather than through WEIGHT_READING_PARENTS, which also governs
        # PEFT slot selection and recipe validation.
        from ..peft.dora import DoRALinear

        dora_bases = [
            f"{name}.base" if name else "base"
            for name, parent in net.named_modules()
            if isinstance(parent, DoRALinear) and any(parent.base is mod for _, mod in targets)
        ]
        if dora_bases:
            raise ValueError(
                f"magnitude_prune(bake=False): {', '.join(dora_bases)} are the base of a DoRALinear, which reads "
                "the weight directly, so a mask could not apply; exclude them with layer_pattern, use bake=True, "
                "or adapt them with LoRA, which calls the base layer. Nothing was modified."
            )

    for _, mod in targets:
        # l1_unstructured at amount=0.0 is a valid no-op — torch still
        # registers the reparameterization but the mask is all-ones.
        # Calling remove afterwards (bake=True) restores the original
        # plain `weight` tensor with no change.
        torch_prune.l1_unstructured(mod, name="weight", amount=sparsity)
        if bake:
            # Bake the mask into a plain weight tensor. After this call
            # the layer's state_dict layout is identical to a fresh
            # nn.Linear's (weight + bias), so pruned checkpoints stay
            # shape-compatible with unpruned-network code.
            torch_prune.remove(mod, "weight")

    return len(targets)
