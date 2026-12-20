"""Netron browser-viewer export.

Wraps `torch.onnx.export` so callers get a single one-liner that
produces an `.onnx` file ready to open with Netron — the de-facto
graph viewer for ONNX / TorchScript / SavedModel artifacts. With
``launch=True`` we additionally call `netron.start(path)` to pop the
viewer open in the user's browser.

The ONNX file itself is plain `pip install thekaveh-nnx[onnx]` territory
(`onnx` ships in the `onnx` extra). The optional Netron *viewer*
process lives in a separate extra (`thekaveh-nnx[viz-interactive]`) so
notebook users who only want the file format don't pull a Flask
server they'll never run.

The interactive launch path is intentionally guarded behind
``launch=False`` by default so tests / CI runs can exercise the
export without spawning a long-lived viewer process.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
from torch import nn

from .._onnx import example_inputs, export_kwargs
from .._optional import require, require_onnx
from ..nn.nn_model import NNModel
from ..nn.params.nn_run import _commit_export_dir, _discard_export_dir, _reserve_export_dir
from ..peft.lora import _merged_state_as_base
from ..utils import _capture_training_modes, _restore_training_modes


def netron_export(
    model: Union[nn.Module, NNModel],
    path: str,
    example_input: Union[torch.Tensor, tuple, np.ndarray],
    *,
    launch: bool = False,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> str:
    """Export `model` to an ONNX file at `path` (optionally open Netron).

    The export is written into a hidden directory beside `path` and moved
    onto it only once complete, flushed first, so a failed export leaves an
    existing file at `path` unchanged. Replacing a file keeps its
    permission bits. A symlink at `path` is replaced, never written through;
    any other non-regular file there (a directory, FIFO, socket or device,
    or a symlink to one) is refused with `OSError` before anything is
    written.

    Args:
        model: An `NNModel` (unwrapped to `.net`) or any `torch.nn.Module`.
        path: Output filename, e.g. ``"model.onnx"``.
        example_input: A tensor (or tuple of tensors) with realistic
            shape / dtype used to trace the network.
        launch: When True, call `netron.start(path)`, which starts a local
            HTTP server that serves the file and opens it in the default
            web browser (Netron's viewer). Requires `pip install thekaveh-nnx[viz-interactive]`
            (or `pip install netron`). Defaults to False so CI / tests
            can exercise export without spawning a long-lived process.
        opset_version: ONNX opset to target. 17 is broadly supported
            by current runtimes.
        dynamic_batch: When True (default), marks dim 0 as dynamic so
            the exported graph accepts any batch size at inference.

    Returns:
        The path written (matches `path` — handy when chaining).

    Raises:
        ImportError: When the `onnx` package isn't installed (the export
            needs it; the message names `thekaveh-nnx[onnx]`), or when
            `launch=True` and the `netron` package isn't installed. Both
            are checked before anything is written.
        NotImplementedError: When the module declares
            `onnx_export_unsupported` (graph classifiers, link
            predictors); nothing is written.
    """
    if isinstance(model, NNModel):
        net = model.net
        device = model.device
    else:
        net = model
        # Best-effort device probe — fall back to CPU for stateless
        # modules with no parameters.
        try:
            device = next(net.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    unsupported = getattr(net, "onnx_export_unsupported", None)
    if unsupported:  # refused before anything is written, NNModel or bare module alike
        raise NotImplementedError(f"netron_export(): {unsupported}")

    example_input = example_inputs(example_input, net=net, device=device)

    in_names = [f"input_{i}" for i in range(len(example_input))]
    out_names = ["output"]
    dynamic_axes = {n: {0: "batch"} for n in in_names + out_names} if dynamic_batch else None

    # Without `onnx` torch's exporter raises a RuntimeError naming no extra.
    require_onnx("netron_export()")
    netron = None
    if launch:
        # Lazy import — keeps `netron` out of required deps. Checked before
        # the export, so a missing viewer writes no file.
        netron = require("netron", "netron_export(launch=True)")
    # Staged in a new hidden directory beside ``path`` and moved onto it only once complete, as
    # NNModel.to_onnx does (FIX-184): torch's exporter opens its target with "wb", so a failed export
    # would otherwise truncate an existing file.
    staging, staged = _reserve_export_dir(path)
    training_modes = _capture_training_modes(net)
    net.eval()
    try:
        try:
            # Pin the legacy TorchScript path, which NNModel.to_onnx no longer
            # defaults to, so plain `pip install onnx` is enough; the dynamo path needs
            # `onnxscript` which we keep off the viz dep set.
            # That exporter calls state_dict(), which a merged LoRALinear refuses: inside the block its
            # state is its base layer's merged weight and bias, as in NNModel.to_onnx (FIX-217).
            with _merged_state_as_base(net):
                torch.onnx.export(
                    net,
                    example_input,
                    staged,
                    **export_kwargs(
                        input_names=in_names,
                        output_names=out_names,
                        opset_version=opset_version,
                        dynamic_axes=dynamic_axes,
                    ),
                )
        finally:
            _restore_training_modes(training_modes)
        _commit_export_dir(staging, path)
    except BaseException:
        _discard_export_dir(staging)
        raise

    if netron is not None:
        netron.start(path)

    return path
