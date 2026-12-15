"""The shared torch.onnx.export arguments (nnx._onnx)."""

import numpy as np
import torch

from nnx._onnx import example_inputs, export_kwargs


def test_export_kwargs_follow_the_exporter_signature(monkeypatch):
    def legacy(model, args, f, *, input_names=None, output_names=None, dynamic_axes=None, opset_version=None):
        raise AssertionError("not called")

    monkeypatch.setattr(torch.onnx, "export", legacy)
    axes = {"input_0": {0: "batch"}}
    assert export_kwargs(input_names=["input_0"], output_names=["output"], opset_version=17, dynamic_axes=axes) == {
        "input_names": ["input_0"],
        "output_names": ["output"],
        "opset_version": 17,
        "dynamic_axes": axes,
    }

    def modern(model, args, f, *, dynamo=False, **kwargs):
        raise AssertionError("not called")

    monkeypatch.setattr(torch.onnx, "export", modern)
    assert export_kwargs(input_names=["x"], output_names=["y"], opset_version=17, dynamic_axes=None)["dynamo"] is False
    shapes = ({0: "dim"},)
    kwargs = export_kwargs(input_names=["x"], output_names=["y"], opset_version=17, dynamic_shapes=shapes, dynamo=True)
    assert kwargs["dynamo"] is True and kwargs["dynamic_shapes"] is shapes and "dynamic_axes" not in kwargs


def test_example_inputs_cast_floats_before_the_move_and_keep_a_2d_array_whole():
    net = torch.nn.Linear(4, 2)
    (one,) = example_inputs(np.zeros((3, 4)), net=net, device="cpu")
    assert one.shape == (3, 4) and one.dtype == torch.float32
    tokens, floats = example_inputs((torch.tensor([1, 2]), np.ones(4)), net=net, device="cpu")
    assert tokens.dtype == torch.int64 and floats.dtype == torch.float32
