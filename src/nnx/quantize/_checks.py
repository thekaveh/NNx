"""The checks QAT, :func:`~nnx.quantize.quantize` and :func:`~nnx.quantize_int8`
share: which Linears they cannot quantize without losing part of what the
layer computes. Internal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

from torch import nn
from torch.nn.parameter import is_lazy

from .._module_paths import joined_paths
from ..peft.dora import DoRALinear
from ..prune.masked import MaskedLinear
from ..surgery._utils import refuse_hooked, refuse_parametrized, stock_forward


def kept_mask_problem(paths: Sequence[str]) -> str:
    """Why the :class:`~nnx.prune.MaskedLinear` layers at ``paths`` cannot be quantized."""
    return (
        f"{joined_paths(paths)} {'carries' if len(paths) == 1 else 'carry'} a kept prune mask (MaskedLinear), which "
        "quantization cannot keep. Fold the mask into the weight first: nnx.prune.bake_masks(model), on the NNModel "
        "that recorded it"
    )


def replacement_problem(path: str, linear: nn.Linear, by: str) -> Optional[str]:
    """What ``by`` would lose when it rebuilds ``linear`` from its weight and
    bias, or ``None``: a kept prune mask, a parametrization, a legacy norm or
    prune-mask hook, an own ``forward`` or any other hook. A hook that only
    observes counts too, since it would never run again. A subclass that keeps
    ``nn.Linear.forward`` is fine."""
    if isinstance(linear, MaskedLinear):
        return kept_mask_problem([path])
    if any(is_lazy(parameter) for parameter in linear.parameters()):
        return f"{path} is an uninitialized lazy layer: run one forward pass through the net first"
    try:
        refuse_parametrized(linear, path, by)
        if not stock_forward(linear, nn.Linear) or "forward" in linear.__dict__:
            return (
                f"{path} is a {type(linear).__name__} with its own forward, which {by} would drop. Exclude the layer, "
                "or replace it with a plain nn.Linear"
            )
        refuse_hooked(linear, path, "the quantized layer", by)
    except ValueError as refused:
        return str(refused)
    return None


def _takes_eval_fast_path(layer: nn.TransformerEncoderLayer) -> bool:
    """Whether torch's eval fast path can ever run ``layer``: the
    preconditions of ``TransformerEncoderLayer.forward`` (torch 2.4 to 2.13)
    that its configuration fixes, not its input. A layer that fails one, such
    as a ``tanh`` activation or an odd head count, always calls ``linear1`` /
    ``linear2``."""
    attn = layer.self_attn
    return bool(
        attn.batch_first
        and attn.in_proj_bias is not None
        and attn._qkv_same_embed_dim
        and getattr(layer, "activation_relu_or_gelu", 0)
        and layer.norm1.eps == layer.norm2.eps
        and attn.num_heads % 2 == 0
    )


def weight_reader(parent: nn.Module, attr: str) -> Optional[str]:
    """The kind of ``parent`` when it reads the weight of its child Linear
    ``attr`` instead of calling it, so a quantized child would fail; ``None``
    when it calls the child. A ``TransformerDecoderLayer`` (no fast path) and
    an encoder layer that can never take the eval fast path call theirs."""
    if isinstance(parent, DoRALinear) and attr == "base":
        return "DoRALinear"
    if isinstance(parent, nn.MultiheadAttention):
        return "MultiheadAttention"
    if isinstance(parent, nn.TransformerEncoderLayer) and _takes_eval_fast_path(parent):
        return "TransformerEncoderLayer"
    return None
