"""Pruning masks that training keeps: :class:`MaskedLinear`, :func:`keep_masks`, :func:`bake_masks`.

A baked prune (``magnitude_prune(bake=True)``) leaves zeros in a plain
``weight`` that the next optimizer step regrows. :func:`keep_masks` swaps
each matched ``nn.Linear`` for a :class:`MaskedLinear` whose forward
multiplies the weight by a fixed 0/1 ``mask`` buffer (``True`` where the
weight is nonzero now), so a pruned entry gets no gradient and stays zero.
The swap is the ``prune_mask`` operation of an ``nnx.transforms`` recipe:
it is recorded on the model, so ``NNModel.train`` accepts the model, every
checkpoint and Hub save stores the masks, and a reload rebuilds them.
:func:`bake_masks` folds the masks back into plain ``nn.Linear`` layers and
drops the operations, for export formats that read plain Linears (GGUF).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import skip_init

from ._select import _matched_linears, _patterns

if TYPE_CHECKING:
    from ..nn.nn_model import NNModel
    from ..transforms import TransformRecipe


class MaskedLinear(nn.Linear):
    """An ``nn.Linear`` whose forward uses ``weight * mask``: the entries
    where the boolean ``mask`` buffer is ``False`` contribute nothing and
    receive a zero gradient, so they stay pruned through training.

    The state holds ``weight``, ``bias`` (when present) and ``mask`` (a
    ``torch.bool`` tensor of the weight's shape)."""

    mask: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.register_buffer("mask", torch.ones(out_features, in_features, dtype=torch.bool, device=device))

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> MaskedLinear:
        """A ``MaskedLinear`` that keeps ``linear``'s own ``weight`` and
        ``bias`` parameters (the same objects, so their ``requires_grad``
        flags and any optimizer that holds them carry over) and its
        train/eval mode, with ``mask = weight != 0``. Draws no random
        numbers."""
        weight = linear.weight
        masked = cast(
            MaskedLinear,
            skip_init(
                cls,
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                device=weight.device,
                dtype=weight.dtype,
            ),
        )
        masked.weight = linear.weight
        if linear.bias is not None:
            masked.bias = linear.bias
        with torch.no_grad():
            try:
                masked.mask = weight.detach() != 0
            except (NotImplementedError, AssertionError) as error:  # torchao's error for a weight torch cannot read
                raise ValueError(
                    f"MaskedLinear.from_linear cannot read the weight of a {type(weight).__name__} as values; "
                    "prune before you quantize"
                ) from error
        masked.train(linear.training)
        return masked

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight * self.mask, self.bias)

    def extra_repr(self) -> str:
        kept = int(self.mask.sum()) if self.mask.device.type != "meta" else -1
        return f"{super().extra_repr()}, kept={kept}/{self.mask.numel()}"


def _masked_paths(model: NNModel) -> dict[str, int]:
    """The targets of the model's recorded ``prune_mask`` operations, with each operation's index."""
    from ..transforms import PRUNE_MASK, TransformOp, _recipe_transforms

    found: dict[str, int] = {}
    for index, transform in enumerate(_recipe_transforms(getattr(model, "_topology_transforms", ()))):
        op = TransformOp.from_checkpoint_transform(transform)
        if op.id == PRUNE_MASK:
            found.update(dict.fromkeys(op.targets, index))
    return found


def keep_masks(model: NNModel, *layer_patterns: str, layer_pattern: Optional[str] = None) -> int:
    """Keep the current zeros of every matched Linear's weight through training.

    Each matched plain :class:`nn.Linear` of ``model.net`` (same fnmatch
    patterns as :func:`magnitude_prune`) is replaced by a
    :class:`MaskedLinear` whose ``mask`` is ``weight != 0`` now, through one
    in-place ``nnx.transforms.prune_mask`` recipe operation recorded on
    ``model``. A matched layer that is already a ``MaskedLinear`` of a
    recorded ``prune_mask`` operation has its mask narrowed in place to
    ``mask & (weight != 0)``, so iterative pruning keeps every zero; no new
    operation is recorded for it.

    Args:
        model: an :class:`~nnx.NNModel` built from ``Nets`` or a registered
            ``ModelSpec`` (a recipe needs a model NNx can rebuild).
        *layer_patterns: fnmatch globs against dotted submodule paths.
        layer_pattern: one more glob; with neither, every Linear matches.

    Returns:
        The number of layers whose mask was created or narrowed.

    Raises:
        TypeError: if ``model`` is not an ``NNModel``, or a pattern is not a
            string.
        nnx.transforms.RecipeError: everything ``TransformRecipe.validate``
            refuses, before anything changes: a runtime-only model, a target
            registered under two paths, read directly by its parent
            (``MultiheadAttention.out_proj``), carrying a hook, an unbaked
            prune mask, a parametrization or a quantized torchao weight, or inside another operation's
            subtree (a LoRA target's ``base``).
    """
    from ..nn.nn_model import NNModel

    if not isinstance(model, NNModel):
        raise TypeError(
            f"keep_masks records the masks on an NNModel, got {type(model).__name__}; pass the model, not its net"
        )
    plan = _plan_masks(model, _patterns(layer_patterns, layer_pattern, "keep_masks"))
    return _apply_masks(model, plan)


_MaskPlan = tuple[list[MaskedLinear], Optional["TransformRecipe"]]


def _plan_masks(model: NNModel, patterns: tuple[str, ...]) -> _MaskPlan:
    """What :func:`keep_masks` will do — the recorded ``MaskedLinear`` layers
    to narrow and the ``prune_mask`` recipe for the rest — validated, with
    nothing changed yet (``magnitude_prune(keep_mask=True)`` plans before it
    prunes)."""
    from ..transforms import PRUNE_MASK, RecipeError, TransformRecipe, prune_mask

    matched = _matched_linears(model.net, patterns)
    recorded = _masked_paths(model)
    from ..peft.dora import _is_torchao_tensor  # local: nnx.peft imports nnx.transforms

    quantized = [path for path, module in matched if path in recorded and _is_torchao_tensor(module.weight)]
    if quantized:
        raise RecipeError(
            [
                (
                    None,
                    PRUNE_MASK,
                    path,
                    "has a quantized torchao weight, and its recorded mask cannot be applied to it: call bake_masks before you quantize, or rebuild the model from its recipe",
                )
                for path in quantized
            ]
        )
    narrowed = [module for path, module in matched if path in recorded and isinstance(module, MaskedLinear)]
    fresh = tuple(path for path, module in matched if path not in recorded)
    recipe = TransformRecipe((prune_mask(*fresh),)) if fresh else None
    if recipe is not None:
        recipe.validate(model)
    return narrowed, recipe


def _apply_masks(model: NNModel, plan: _MaskPlan) -> int:
    narrowed, recipe = plan
    with torch.no_grad():
        for module in narrowed:
            module.mask &= module.weight != 0
    if recipe is not None:
        recipe.materialize(model)
    return len(narrowed) + (len(recipe.operations[0].targets) if recipe is not None else 0)


def _refuse_shared_regrowth(net: nn.Module, targets: dict[str, MaskedLinear]) -> None:
    """Raise ``ValueError`` when baking ``targets`` would zero an entry of a
    shared weight that some holder of it still reads as nonzero. A masked
    holder reads only the entries of its own mask, any other holder reads all."""
    holders: dict[int, list[tuple[str, nn.Module]]] = {}
    for path, module in net.named_modules():
        for name, parameter in module._parameters.items():
            if parameter is not None:
                holders.setdefault(id(parameter), []).append((f"{path}.{name}" if path else name, module))
    for path, target in targets.items():
        shared = holders[id(target.weight)]
        if len(shared) == 1 or target.weight.is_meta:
            continue
        zeroed = (target.weight != 0) & ~target.mask
        for name, holder in shared:
            read = zeroed & holder.mask if isinstance(holder, MaskedLinear) else zeroed
            if bool(read.any()):
                raise ValueError(
                    f"bake_masks: {path} shares its weight with {name}, which reads {int(read.sum())} nonzero "
                    f"entries that {path}'s mask removes, so baking would change the model's outputs; nothing was "
                    "baked. Prune a net with untied weights (tie_embeddings=False), or accept the change first: "
                    f"multiply {path}.weight by {path}.mask in place under torch.no_grad()"
                )


def bake_masks(model: NNModel) -> int:
    """Fold every recorded ``prune_mask`` operation back into plain Linears.

    Each :class:`MaskedLinear` target becomes an ``nn.Linear`` holding
    ``weight * mask`` (the same ``weight`` and ``bias`` parameters, values
    multiplied in place), and the ``prune_mask`` operations are removed
    from the model's recorded transforms. The zeros stay; nothing keeps
    them through further training. Use it before an export that reads plain
    Linears (``nnx.interop.write_gguf``).

    Returns:
        The number of layers baked (``0`` when the model records no
        ``prune_mask`` operation).

    Raises:
        TypeError: if ``model`` is not an ``NNModel``.
        ValueError: if a recorded target is no longer a ``MaskedLinear``
            (unrecorded surgery); if one has a hook, which the plain Linear
            would lose; or if one has a quantized torchao weight; or if one shares its weight with another layer that
            reads an entry baking would zero (a ``TransformerNN`` head tied
            to its embedding, whose training regrows the entries the head
            masks). Every check runs before anything changes.
    """
    from ..nn.nn_model import NNModel
    from ..peft.dora import _is_torchao_tensor  # local: nnx.peft imports nnx.transforms
    from ..surgery._utils import refuse_hooked, refuse_parametrized, set_module
    from ..transforms import PRUNE_MASK

    if not isinstance(model, NNModel):
        raise TypeError(f"bake_masks takes an NNModel, got {type(model).__name__}")
    paths = list(_masked_paths(model))
    modules = {path: model.net.get_submodule(path) for path in paths}
    wrong = [path for path, module in modules.items() if type(module) is not MaskedLinear]
    if wrong:
        raise ValueError(
            f"bake_masks: {', '.join(wrong[:5])} recorded by a prune_mask operation are not MaskedLinear layers "
            "(unrecorded surgery?); nothing was baked"
        )
    for path, module in modules.items():
        refuse_parametrized(module, path, "bake_masks")
        refuse_hooked(module, path, "the plain nn.Linear", "bake_masks")
    _refuse_shared_regrowth(model.net, cast("dict[str, MaskedLinear]", modules))
    quantized = [
        path
        for path, module in modules.items()
        if isinstance(module, MaskedLinear) and _is_torchao_tensor(module.weight)
    ]
    if quantized:
        raise ValueError(
            f"bake_masks: {', '.join(quantized[:5])} {'has' if len(quantized) == 1 else 'have'} a quantized torchao "
            "weight, which cannot be multiplied by its mask: rebuild the model from its recipe, and bake before you "
            "quantize. Nothing was baked."
        )
    for path, module in modules.items():
        masked = module
        assert isinstance(masked, MaskedLinear)
        plain = skip_init(
            nn.Linear,
            masked.in_features,
            masked.out_features,
            bias=masked.bias is not None,
            device=masked.weight.device,
            dtype=masked.weight.dtype,
        )
        with torch.no_grad():
            masked.weight.mul_(masked.mask)
        plain.weight = masked.weight
        if masked.bias is not None:
            plain.bias = masked.bias
        plain.train(masked.training)
        set_module(model.net, path, plain)
    model._topology_transforms = tuple(t for t in model._topology_transforms if t.name != PRUNE_MASK)
    return len(paths)
