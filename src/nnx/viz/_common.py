"""Helpers shared by the ``nnx.viz`` figures. Internal; not part of the public API."""

from __future__ import annotations

from typing import Union

from torch import nn

from .._validation import require_count, shown
from ..nn.nn_model import NNModel


def positive_count(value: object, field: str, *, owner: str) -> int:
    """``value`` as a plain ``int`` once it is a positive integer (NumPy
    integers included: plotly refuses a ``numpy.int64``), by the shared
    count rule of :func:`nnx._validation.require_count`. Anything else
    raises ``ValueError("<owner>: <field> must be a positive integer, got
    <value>")``, the wording the viz tests pin (#544)."""
    try:
        return require_count(value, field, owner=owner, minimum=1)
    except ValueError:
        raise ValueError(f"{owner}: {field} must be a positive integer, got {shown(value)}") from None


def module_of(model: Union[nn.Module, NNModel]) -> nn.Module:
    """``model.net`` for an :class:`~nnx.NNModel`, else ``model`` itself."""
    return model.net if isinstance(model, NNModel) else model
