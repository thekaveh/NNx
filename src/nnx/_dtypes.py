"""Floating-point widening rules for losses, metrics and adapters.
Internal; imports torch only, so any module can use it without a cycle."""

from __future__ import annotations

import torch

HALF_PRECISION: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)


def full_precision(tensor: torch.Tensor) -> torch.Tensor:
    """A mixed-precision (float16 / bfloat16) output as float32, so a loss
    sum accumulates in full precision; other dtypes unchanged."""
    return tensor.float() if tensor.dtype in HALF_PRECISION else tensor


def promoted_dtype(tensor: torch.Tensor) -> torch.dtype:
    """The dtype :func:`full_precision` gives ``tensor``: float32 for
    float16 / bfloat16, else ``tensor.dtype`` (float64 is kept)."""
    return torch.float32 if tensor.dtype in HALF_PRECISION else tensor.dtype
