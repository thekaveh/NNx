"""``torch.onnx.export`` arguments shared by ``NNModel.to_onnx`` and
``nnx.viz.netron_export``. Internal."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import torch

from .utils import _writable


def export_accepts_dynamo() -> bool:
    """Whether this torch's ``torch.onnx.export`` takes ``dynamo=``
    (torch>=2.5). Read from the attribute at each call."""
    return "dynamo" in inspect.signature(torch.onnx.export).parameters


def export_default_is_dynamo() -> bool:
    """Whether this torch's ``torch.onnx.export`` defaults to the
    ``torch.export``-based exporter (``dynamo=True``: torch>=2.9). Read from
    the attribute at each call."""
    parameter = inspect.signature(torch.onnx.export).parameters.get("dynamo")
    return parameter is not None and parameter.default is True


def export_kwargs(
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    opset_version: int,
    dynamic_axes: Optional[dict[str, dict[int, str]]] = None,
    dynamic_shapes: Optional[tuple[dict[int, Any], ...]] = None,
    dynamo: bool = False,
) -> dict[str, Any]:
    """The keyword arguments of one ``torch.onnx.export`` call: the dynamo
    exporter takes ``dynamic_shapes``, the TorchScript one ``dynamic_axes``,
    and ``dynamo=`` is passed whenever this torch accepts it, so the
    exporter the caller resolved is the one torch runs. The dynamo exporter
    also gets ``verbose=False``: torch's default prints progress lines."""
    kwargs: dict[str, Any] = {"input_names": input_names, "output_names": output_names, "opset_version": opset_version}
    if dynamo:
        kwargs["dynamic_shapes"] = dynamic_shapes
        kwargs["verbose"] = False  # torch's own default prints eight progress lines on this exporter
    else:
        kwargs["dynamic_axes"] = dynamic_axes
    if export_accepts_dynamo():
        kwargs["dynamo"] = dynamo
    return kwargs


def example_inputs(example_input: Any, *, net: torch.nn.Module, device: Any) -> tuple[torch.Tensor, ...]:
    """``example_input`` as the tuple of tensors an export traces. A single
    tensor or NumPy array is one input (a 2-D array is never unpacked row by
    row); an array becomes a tensor through a writable copy; a floating input
    takes the net's floating dtype, cast before the move to ``device``, since
    MPS has no float64 (#556)."""
    if isinstance(example_input, (torch.Tensor, np.ndarray)):
        example_input = (example_input,)
    net_dtype = next((param.dtype for param in net.parameters() if param.is_floating_point()), None)

    def placed(value: Any) -> torch.Tensor:
        tensor = value if isinstance(value, torch.Tensor) else torch.from_numpy(_writable(np.asarray(value)))
        if net_dtype is not None and tensor.is_floating_point() and tensor.dtype != net_dtype:
            tensor = tensor.to(net_dtype)
        return tensor.to(device)

    return tuple(placed(e) for e in example_input)
