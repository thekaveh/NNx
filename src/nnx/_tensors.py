"""Tensor checks shared by NNx's tensor-only writers (FIX-223). Internal; not part of the public API."""

from __future__ import annotations

from typing import Optional

import torch


def not_dense_reason(tensor: torch.Tensor) -> Optional[str]:
    """Why a safetensors file cannot hold ``tensor``, shown after its key, or ``None`` for a dense tensor.
    A nested tensor with the default (strided) layout has no single shape for the header (FIX-185)."""
    if tensor.is_quantized:
        return "quantized"
    if tensor.is_meta:
        return "meta"
    if tensor.layout is not torch.strided:
        return str(tensor.layout)
    if tensor.is_nested:
        return "nested"
    return None
