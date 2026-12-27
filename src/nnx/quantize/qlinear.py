"""A quantized linear layer stored as plain tensors (FEAT-195).

:class:`QuantizedLinear` holds an ``nn.Linear``'s weight as ``bits``-bit
integer codes with one float32 scale and zero point per group of
``group_size`` input columns (asymmetric "affine" quantization), and
dequantizes the weight in each forward. Every tensor is an ordinary buffer,
with no tensor subclass and no torchao, so run checkpoints, ``save_pretrained``
and safetensors store it, and the recipe operation
:func:`nnx.transforms.quant_linear` rebuilds it when a model is loaded.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["QuantizedLinear"]

# The code widths QuantizedLinear stores. 2-, 4- and 8-bit codes pack 8 // bits per byte; 3-bit codes take a byte each.
_BITS = (2, 3, 4, 8)


def _per_byte(bits: int) -> int:
    """How many ``bits``-bit codes one stored byte holds."""
    return 8 // bits if 8 % bits == 0 else 1


def _check_layout(in_features: int, bits: int, group_size: int) -> None:
    """Refuse a code width or group size a layer of ``in_features`` inputs cannot store."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _BITS:
        raise ValueError(f"bits must be one of {list(_BITS)}, got {bits!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
    if in_features % group_size:
        raise ValueError(f"in_features {in_features} is not a multiple of group_size {group_size}")
    if in_features % _per_byte(bits):
        raise ValueError(
            f"in_features {in_features} is not a multiple of {_per_byte(bits)}, the number of {bits}-bit codes "
            "one byte holds"
        )


def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """(out, in) integer codes as (out, in // per_byte) uint8; column ``k * per_byte + j`` sits at bit ``j * bits``."""
    per = _per_byte(bits)
    if per == 1:
        return codes.to(torch.uint8)
    shifts = torch.arange(per, device=codes.device, dtype=torch.int32) * bits
    grouped = codes.to(torch.int32).reshape(codes.shape[0], -1, per)
    return (grouped << shifts).sum(-1).to(torch.uint8)


def _unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """The inverse of :func:`_pack`: (out, in) codes as int32."""
    per = _per_byte(bits)
    if per == 1:
        return packed.to(torch.int32)
    # Floor division and remainder rather than shifts and masks, which the ONNX exporter refuses on integers.
    places = 2 ** (torch.arange(per, device=packed.device, dtype=torch.int32) * bits)
    return torch.remainder(
        torch.div(packed.to(torch.int32).unsqueeze(-1), places, rounding_mode="floor"), 2**bits
    ).reshape(packed.shape[0], -1)


class QuantizedLinear(nn.Module):
    """An ``nn.Linear`` whose weight is stored as ``bits``-bit integer codes
    with a float32 scale and zero point per group of ``group_size`` input
    columns; ``forward`` applies the dequantized weight
    ``(codes - zeros) * scales``.

    The buffers are ``codes`` (uint8, ``(out_features, in_features // per_byte)``,
    where ``per_byte`` is 4 for 2-bit, 2 for 4-bit and 1 for 3- and 8-bit
    codes), ``scales`` and ``zeros`` (float32, ``(out_features, in_features //
    group_size)``) and ``bias`` (float32, ``(out_features,)``, or ``None``).
    The layer has no parameters, so training a model that contains it
    leaves the codes unchanged.

    The constructor builds an all-zero layer of the given layout, for a
    checkpoint to load into. Build a working layer with :meth:`from_float`
    (round-to-nearest) or :meth:`from_codes` (codes another method computed).
    """

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    bias: Optional[torch.Tensor]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        group_size: int = 128,
        bias: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        _check_layout(in_features, bits, group_size)
        self.in_features, self.out_features = in_features, out_features
        self.bits, self.group_size = bits, group_size
        groups = in_features // group_size
        self.register_buffer(
            "codes", torch.zeros(out_features, in_features // _per_byte(bits), dtype=torch.uint8, device=device)
        )
        self.register_buffer("scales", torch.zeros(out_features, groups, dtype=torch.float32, device=device))
        self.register_buffer("zeros", torch.zeros(out_features, groups, dtype=torch.float32, device=device))
        self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)

    @classmethod
    def from_float(cls, linear: nn.Linear, *, bits: int = 4, group_size: int = 128) -> QuantizedLinear:
        """Quantize ``linear``'s weight by round-to-nearest. Per group of
        ``group_size`` input columns of each output row, with ``lo = min(w, 0)``,
        ``hi = max(w, 0)`` and ``maxq = 2**bits - 1``: ``scale = max((hi - lo) /
        maxq, 1e-8)``, ``zero = round(-lo / scale)`` and ``code = clamp(round(w /
        scale) + zero, 0, maxq)``. The bias is copied, and the layer takes
        ``linear``'s train / eval mode."""
        if type(linear) is not nn.Linear:
            raise TypeError(f"QuantizedLinear.from_float takes an nn.Linear, got a {type(linear).__name__}")
        _check_layout(linear.in_features, bits, group_size)
        if linear.weight.is_complex():
            raise ValueError("QuantizedLinear.from_float quantizes real weights; this weight is complex")
        try:
            with torch.no_grad():
                weight = linear.weight.detach().to(torch.float32)
                if not bool(torch.isfinite(weight).all()):
                    raise ValueError("the weight has non-finite values; quantization needs finite weights")
                maxq = 2**bits - 1
                grouped = weight.reshape(linear.out_features, -1, group_size)
                lo = grouped.amin(-1).clamp(max=0)
                hi = grouped.amax(-1).clamp(min=0)
                scales = ((hi - lo) / maxq).clamp(min=1e-8)
                zeros = torch.round(-lo / scales)
                codes = torch.clamp(torch.round(grouped / scales.unsqueeze(-1)) + zeros.unsqueeze(-1), 0, maxq)
        except (NotImplementedError, AssertionError) as error:  # torchao's error for a weight torch cannot read
            raise ValueError(
                f"QuantizedLinear.from_float cannot read the weight of a {type(linear.weight).__name__} as values; "
                "quantize the float model"
            ) from error
        return cls.from_codes(
            codes.reshape(linear.out_features, linear.in_features),
            scales,
            zeros,
            bits=bits,
            group_size=group_size,
            bias=linear.bias,
        ).train(linear.training)

    @classmethod
    def from_codes(
        cls,
        codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        *,
        bits: int,
        group_size: int,
        bias: Optional[torch.Tensor] = None,
    ) -> QuantizedLinear:
        """A layer from integer ``codes`` of shape ``(out_features,
        in_features)``, whole numbers in ``[0, 2**bits - 1]`` of any real
        dtype, and float ``scales`` / ``zeros`` of shape ``(out_features,
        in_features // group_size)``: its weight is ``(codes - zeros) *
        scales`` per group, the form GPTQ and round-to-nearest produce.
        ``bias`` of shape ``(out_features,)`` is copied."""
        if codes.dim() != 2:
            raise ValueError(f"codes must be a 2-D tensor (out_features, in_features), got shape {tuple(codes.shape)}")
        out_features, in_features = codes.shape
        _check_layout(in_features, bits, group_size)
        maxq = 2**bits - 1
        if codes.is_complex() or codes.dtype == torch.bool:
            raise ValueError(f"codes must be a real tensor, got {codes.dtype}")
        if not bool(((codes == codes.round()) & (codes >= 0) & (codes <= maxq)).all()):
            raise ValueError(f"codes must be whole numbers in [0, {maxq}] for bits={bits}")
        groups = (out_features, in_features // group_size)
        for name, value in (("scales", scales), ("zeros", zeros)):
            if tuple(value.shape) != groups:
                raise ValueError(f"{name} must have shape {groups}, got {tuple(value.shape)}")
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError("scales must be finite and positive")
        if not bool(torch.isfinite(zeros).all()):
            raise ValueError("zeros must be finite")
        if bias is not None and tuple(bias.shape) != (out_features,):
            raise ValueError(f"bias must have shape ({out_features},), got {tuple(bias.shape)}")
        layer = cls(
            in_features, out_features, bits=bits, group_size=group_size, bias=bias is not None, device=codes.device
        )
        with torch.no_grad():
            layer.codes.copy_(_pack(codes, bits))
            layer.scales.copy_(scales)
            layer.zeros.copy_(zeros)
            if bias is not None and layer.bias is not None:
                layer.bias.copy_(bias.detach())
        return layer

    def dequantize(self) -> torch.Tensor:
        """The float32 weight ``(codes - zeros) * scales``, shape ``(out_features, in_features)``."""
        codes = _unpack(self.codes, self.bits).to(torch.float32).reshape(self.out_features, -1, self.group_size)
        weight = (codes - self.zeros.unsqueeze(-1)) * self.scales.unsqueeze(-1)
        return weight.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.dequantize().to(x.dtype), bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}, "
            f"group_size={self.group_size}, bias={self.bias is not None}"
        )
