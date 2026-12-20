"""safetensors round-trip for NNCheckpoint — write then read, weights bit-exact, params recovered.

These tests exercise the opt-in `format="safetensors"` path on
:meth:`NNCheckpoint.to_file` and the magic-byte sniff inside
:meth:`NNCheckpoint.from_file`. They require the `thekaveh-nnx[hub]` extra
(safetensors + huggingface_hub).
"""

from __future__ import annotations

import errno
import os
import uuid
from collections import OrderedDict
from dataclasses import replace
from unittest import mock

import numpy as np
import pytest
import torch

# Same optional-extra convention every other gated test file follows:
# skip gracefully when the required extras aren't installed (the
# shipped sdist's suite must not hard-fail without them).
pytest.importorskip("safetensors")

import nnx._atomic_io as atomic_io
import nnx.nn.params.nn_checkpoint as nn_checkpoint  # noqa: E402
from nnx import (  # noqa: E402
    Activations,
    Devices,
    Losses,
    Nets,
    NNCheckpoint,
    NNCheckpointTransform,
    NNEvaluationDataPoint,
    NNIterationDataPoint,
    NNModel,
    NNModelParams,
    NNParams,
)


def test_pickle_checkpoint_load_defaults_to_cpu_map_location(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"PK\x03\x04" + b"0" * 8)
    observed = {}

    def fake_load(load_path, **kwargs):
        observed.update(kwargs)
        return None

    monkeypatch.setattr(torch, "load", fake_load)

    NNCheckpoint.from_file(str(path))

    assert observed["map_location"] == "cpu"


def test_from_checkpoint_device_override_rebuilds_cuda_metadata_on_cpu():
    model = _tiny_model()
    checkpoint = _build_checkpoint(model)
    cuda_checkpoint = replace(checkpoint, model_params=replace(checkpoint.model_params, device=Devices.CUDA))

    restored = NNModel.from_checkpoint(cuda_checkpoint, device=Devices.CPU)

    assert restored.device.type == "cpu"


def _tiny_model() -> NNModel:
    return NNModel(
        net_params=NNParams(
            input_dim=4,
            output_dim=2,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )


def _tiny_idp() -> NNIterationDataPoint:
    edp = NNEvaluationDataPoint(
        f1=0.5,
        recall=0.5,
        accuracy=0.5,
        precision=0.5,
        loss=0.4,
        error=0.5,
    )
    return NNIterationDataPoint(lr=1e-3, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=edp)


def _build_checkpoint(model: NNModel) -> NNCheckpoint:
    return NNCheckpoint(
        idp=_tiny_idp(),
        model_params=model.params,
        net_params=model.net_params,
        net_state=model.net.state_dict(),
    )


def test_checkpoint_safetensors_round_trip(tmp_path):
    """write → read recovers identical params dicts and bit-exact tensors."""
    m = _tiny_model()
    ckpt = _build_checkpoint(m)

    p = tmp_path / "ckpt.safetensors"
    ckpt.to_file(str(p), format="safetensors")
    assert p.exists()

    rt = NNCheckpoint.from_file(str(p))
    assert rt is not None
    assert rt.model_params.state() == m.params.state()
    assert rt.net_params.state() == m.net_params.state()
    for k in m.net.state_dict():
        assert torch.equal(m.net.state_dict()[k], rt.net_state[k])


def test_checkpoint_safetensors_without_the_package_names_the_hub_extra(tmp_path, monkeypatch):
    import sys

    ckpt = _build_checkpoint(_tiny_model())
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    expected = r'needs safetensors: pip install "thekaveh-nnx\[hub\]" \(or pip install safetensors\)$'
    with pytest.raises(ImportError, match=expected):
        ckpt.to_file(str(tmp_path / "ckpt.safetensors"), format="safetensors")
    assert not (tmp_path / "ckpt.safetensors").exists()


@pytest.mark.parametrize("map_location", [{"cuda:0": "cpu"}, lambda storage, location: storage])
def test_checkpoint_safetensors_rejects_unsupported_map_location(tmp_path, map_location):
    checkpoint = _build_checkpoint(_tiny_model())
    path = tmp_path / "checkpoint.safetensors"
    checkpoint.to_file(str(path), format="safetensors")

    with pytest.raises(TypeError, match="safetensors.*map_location"):
        NNCheckpoint.from_file(str(path), map_location=map_location)


def test_checkpoint_safetensors_round_trip_preserves_idp(tmp_path):
    """The NNIterationDataPoint is JSON-serialized into the safetensors metadata
    and reconstructed on load — its `.state()` must round-trip bit-exact.
    """
    m = _tiny_model()
    ckpt = _build_checkpoint(m)

    p = tmp_path / "ckpt.safetensors"
    ckpt.to_file(str(p), format="safetensors")

    rt = NNCheckpoint.from_file(str(p))
    assert rt is not None
    assert rt.idp.state() == ckpt.idp.state()


@pytest.mark.parametrize("format", ["pickle", "safetensors"])
def test_checkpoint_formats_round_trip_transform_metadata(tmp_path, format):
    model = _tiny_model()
    transform = NNCheckpointTransform(
        name="torchao_qat",
        version=1,
        options={"qat_config": "8da4w", "groupsize": 16},
    )
    checkpoint = NNCheckpoint(
        idp=_tiny_idp(),
        model_params=model.params,
        net_params=model.net_params,
        net_state=model.net.state_dict(),
        transforms=(transform,),
    )
    path = tmp_path / f"checkpoint.{format}"

    checkpoint.to_file(str(path), format=format)
    loaded = NNCheckpoint.from_file(str(path))

    assert loaded is not None
    assert loaded.transforms == (transform,)


def test_checkpoint_pickle_default_unchanged(tmp_path):
    """`format` defaults to "pickle" — no kwarg given keeps existing behavior
    (a plain torch.save file readable by `from_file` via the pickle path).
    """
    m = _tiny_model()
    ckpt = _build_checkpoint(m)

    p = tmp_path / "ckpt.pt"
    ckpt.to_file(str(p))  # no format= kwarg
    assert p.exists()

    rt = NNCheckpoint.from_file(str(p))
    assert rt is not None
    # Pickle preserves the OrderedDict + dataclass identity exactly.
    assert rt.model_params == m.params
    assert rt.net_params == m.net_params


def test_checkpoint_pickle_bare_filename_uses_destination_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = _build_checkpoint(_tiny_model())

    checkpoint.to_file("checkpoint.pt")

    assert (tmp_path / "checkpoint.pt").is_file()


def test_snapshot_state_dict_deep_copies_extra_state_and_metadata():
    from nnx.nn.params.nn_checkpoint import _snapshot_state_dict

    state = OrderedDict(
        [
            ("weight", torch.tensor([1.0])),
            ("_extra_state", {"labels": ["before"]}),
        ]
    )
    state._metadata = OrderedDict({"": {"version": 1}})  # type: ignore[attr-defined]

    snapshot = _snapshot_state_dict(state)
    state["weight"].add_(1)
    state["_extra_state"]["labels"].append("after")
    state._metadata[""]["version"] = 2  # type: ignore[attr-defined]

    assert torch.equal(snapshot["weight"], torch.tensor([1.0]))
    assert snapshot["_extra_state"] == {"labels": ["before"]}
    assert snapshot._metadata[""]["version"] == 1


def test_safetensors_checkpoint_rejects_non_tensor_extra_state_clearly(tmp_path):
    model = _tiny_model()
    state = model.net.state_dict()
    state["_extra_state"] = {"labels": ["class-a"]}
    checkpoint = NNCheckpoint(
        idp=_tiny_idp(),
        model_params=model.params,
        net_params=model.net_params,
        net_state=state,
    )

    with pytest.raises(TypeError, match="safetensors checkpoint export.*non-tensor state_dict"):
        checkpoint.to_file(str(tmp_path / "extra.safetensors"), format="safetensors")


def test_legacy_pickle_without_transform_slot_loads_as_empty(tmp_path, monkeypatch):
    """Pre-transform pickles serialized only the original four dataclass slots."""
    model = _tiny_model()
    checkpoint = _build_checkpoint(model)
    original_getstate = NNCheckpoint.__getstate__

    def legacy_getstate(self):
        return original_getstate(self)[:-1]

    monkeypatch.setattr(NNCheckpoint, "__getstate__", legacy_getstate)
    path = tmp_path / "legacy.pt"
    checkpoint.to_file(str(path))

    loaded = NNCheckpoint.from_file(str(path))
    assert loaded is not None
    assert loaded.transforms == ()
    reloaded_model = NNModel.from_checkpoint(loaded)
    assert set(reloaded_model.net.state_dict()) == set(model.net.state_dict())


def test_checkpoint_from_file_magic_byte_sniff(tmp_path):
    """`from_file` must dispatch on the prefix: modern torch.save writes a
    ZIP container (``PK\\x03\\x04``); legacy / bare pickle starts with
    ``\\x80``; safetensors starts with neither (it begins with a u64
    header length followed by a JSON object). The same `from_file` call
    returns the right type for both files without an explicit format arg.
    """
    m = _tiny_model()
    ckpt = _build_checkpoint(m)

    p_pickle = tmp_path / "ckpt.pt"
    p_safe = tmp_path / "ckpt.safetensors"
    ckpt.to_file(str(p_pickle), format="pickle")
    ckpt.to_file(str(p_safe), format="safetensors")

    # Prefix sanity check — protects the magic-byte sniff against the
    # day torch changes its on-disk container.
    pickle_head = p_pickle.read_bytes()[:4]
    assert pickle_head == b"PK\x03\x04" or pickle_head[:1] == b"\x80"
    safe_head = p_safe.read_bytes()[:4]
    assert safe_head != b"PK\x03\x04"
    assert safe_head[:1] != b"\x80"

    rt_pickle = NNCheckpoint.from_file(str(p_pickle))
    rt_safe = NNCheckpoint.from_file(str(p_safe))
    assert rt_pickle is not None and rt_safe is not None
    assert rt_pickle.model_params.state() == rt_safe.model_params.state()


def test_checkpoint_to_file_rejects_unknown_format(tmp_path):
    m = _tiny_model()
    ckpt = _build_checkpoint(m)
    with pytest.raises(ValueError, match="unknown checkpoint format"):
        ckpt.to_file(str(tmp_path / "ckpt.bin"), format="hdf5")  # type: ignore[arg-type]


def test_checkpoint_safetensors_handles_tied_weights(tmp_path):
    """A default TransformerNN ties tok_embed/lm_head storage, and its
    state_dict carries BOTH keys pointing at one tensor — safetensors
    rejects shared storage, so to_file(format="safetensors") crashed on
    every tied-weight net pre-fix (.contiguous() is a no-op on an
    already-contiguous view; .clone() is what breaks the aliasing).
    The reload assigns both identical copies back into the tied
    parameter, so the round-trip preserves values and the tie."""
    pytest.importorskip("safetensors")
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.nn.params.nn_transformer_params import NNTransformerParams

    torch.manual_seed(0)
    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    net = TransformerNN(params)
    ckpt = NNCheckpoint(
        net_params=params,
        net_state=net.state_dict(),
        model_params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        idp=_tiny_idp(),
    )
    path = str(tmp_path / "tied.safetensors")
    ckpt.to_file(path, format="safetensors")

    loaded = NNCheckpoint.from_file(path)
    assert loaded is not None
    assert torch.equal(loaded.net_state["tok_embed.weight"], net.state_dict()["tok_embed.weight"])
    assert torch.equal(loaded.net_state["lm_head.weight"], net.state_dict()["lm_head.weight"])
    # Loading back into a fresh tied net keeps the tie intact.
    net2 = TransformerNN(params)
    net2.load_state_dict(loaded.net_state)
    assert net2.lm_head.weight is net2.tok_embed.weight


def test_checkpoint_sniff_handles_0x80_header_length(tmp_path):
    """A safetensors header length ≡ 128 mod 256 makes the file's FIRST
    byte 0x80 — the pickle PROTO opcode. Pre-fix the magic-byte sniff
    routed such files to torch.load, which died with a confusing
    UnpicklingError. Byte 8 (the JSON header's '{') now positively
    identifies safetensors before the pickle check."""
    pytest.importorskip("safetensors")
    import json

    from safetensors.torch import save_file

    model = _tiny_model()
    base_meta = {
        "nnx_format_version": "1",
        "model_params": json.dumps(model.params.state()),
        "net_params": json.dumps(model.net_params.state()),
        "idp": json.dumps(_tiny_idp().state()),
    }
    tensors = {k: v.detach().clone() for k, v in model.net.state_dict().items()}
    path = str(tmp_path / "padded.safetensors")
    for pad in range(256):
        save_file(tensors, path, metadata={**base_meta, "pad": "x" * pad})
        with open(path, "rb") as f:
            if f.read(1) == b"\x80":
                break
    else:  # pragma: no cover — alignment should always allow 0x80
        pytest.skip("could not coax a 0x80 leading byte out of the header alignment")

    loaded = NNCheckpoint.from_file(path)
    assert loaded is not None
    assert loaded.idp == _tiny_idp()
    assert loaded.transforms == ()


def test_checkpoint_rejects_unsupported_safetensors_format_version(tmp_path):
    pytest.importorskip("safetensors")
    import json

    from safetensors.torch import save_file

    model = _tiny_model()
    path = str(tmp_path / "future.safetensors")
    save_file(
        {key: value.detach().clone() for key, value in model.net.state_dict().items()},
        path,
        metadata={
            "nnx_format_version": "999",
            "model_params": json.dumps(model.params.state()),
            "net_params": json.dumps(model.net_params.state()),
            "idp": json.dumps(_tiny_idp().state()),
        },
    )

    with pytest.raises(ValueError, match="unsupported safetensors checkpoint format version"):
        NNCheckpoint.from_file(path)


def test_checkpoint_safetensors_keeps_transformer_per_layer_lists(tmp_path):
    """FEAT-041: the safetensors metadata stores `net_params.state()`; the
    transformer's per-layer `activations` / `dropout_probs` must come back
    (NNTransformerParams.from_state used to drop them)."""
    from nnx import NNTransformerParams

    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        hidden_dims=[7, 5],
        activations=[Activations.RELU, Activations.TANH],
        dropout_probs=[0.1, 0.3],
        n_heads=2,
        vocab_size=64,
        n_layers=1,
        d_model=16,
        max_seq_len=8,
    )
    checkpoint = NNCheckpoint(
        idp=_tiny_idp(),
        model_params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        net_params=params,
        net_state={"w": torch.zeros(1)},
    )
    path = tmp_path / "transformer.safetensors"
    checkpoint.to_file(str(path), format="safetensors")
    restored = NNCheckpoint.from_file(str(path))
    assert restored is not None
    assert isinstance(restored.net_params, NNTransformerParams)
    assert restored.net_params == params


def test_checkpoint_safetensors_keeps_the_monitor_selection_and_training_summary(tmp_path):
    """FEAT-003: the selected checkpoint's metadata keeps the monitor's
    identity, direction, configuration and status, and the whole-epoch
    training summary, through the safetensors reader too."""
    import math

    from nnx import MonitorRecord, MonitorSpec

    monitor = MonitorSpec(metric="nll", mode="min", min_delta=0.01, on_missing="error")
    for record in (
        MonitorRecord(monitor, 0.7, "ok", True),
        MonitorRecord(monitor, math.inf, "nonfinite", False),
        MonitorRecord(monitor, None, "missing", False),
    ):
        idp = NNIterationDataPoint(
            lr=0.01,
            iter_idx=4,
            epoch_idx=1,
            batch_idx=2,
            train_edp=NNEvaluationDataPoint(loss=0.9, error=0.4),
            val_edp=NNEvaluationDataPoint(loss=0.8, error=0.3, metrics={"nll": 0.7}),
            train_summary=NNEvaluationDataPoint(loss=0.85, error=0.35, metrics={"nll": 0.72}),
            selection=record,
        )
        checkpoint = replace(_build_checkpoint(_tiny_model()), idp=idp)
        path = tmp_path / f"monitor_{record.status}.safetensors"
        checkpoint.to_file(str(path), format="safetensors")
        loaded = NNCheckpoint.from_file(str(path))
        assert loaded.idp.selection == record
        assert loaded.idp.train_summary == idp.train_summary
        assert loaded.idp.val_edp == idp.val_edp


# ---------- FEAT-006: registered and runtime-only modules ----------


class _ToyEncoder(torch.nn.Module):
    def __init__(self, width: int = 6) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.ReLU(), torch.nn.Linear(width, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def _fit_briefly(model: NNModel) -> str:
    from torch.utils.data import DataLoader, TensorDataset

    from nnx import NNOptimParams, NNTrainParams

    X = torch.randn(8, 4, generator=torch.Generator().manual_seed(0))
    loader = DataLoader(TensorDataset(X, (X[:, 0] > 0).long()), batch_size=4)
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams.builder().sgd(max_lr=0.05).build(),
            save_phase_checkpoints=False,
        )
    )
    return run.id


def test_runtime_modules_write_non_reconstructible_weights_and_refuse_portable_saves(tmp_path, monkeypatch):
    from nnx import MissingModelFactoryError
    from nnx.nn.enum.checkpoints import Checkpoints

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = NNModel(module=_ToyEncoder(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run_id = _fit_briefly(model)
    checkpoint = NNCheckpoint.load(run=run_id, type=Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.net_params is None
    assert checkpoint.reconstructible is False
    assert checkpoint.model_params.state()["net"]["reconstructible"] is False
    assert set(checkpoint.net_state) == set(model.net.state_dict())  # the weights themselves are kept
    target = tmp_path / "portable" / "encoder.safetensors"
    with pytest.raises(MissingModelFactoryError, match="runtime-only module"):
        checkpoint.to_file(str(target), format="safetensors")
    assert not target.parent.exists()  # rejected before any directory or file was written


def test_registered_modules_round_trip_through_safetensors(tmp_path, monkeypatch):
    from nnx import ModelSpec, register_model_factory, unregister_model_factory
    from nnx.nn.enum.checkpoints import Checkpoints

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    register_model_factory("tests.safetensors_encoder", 1, lambda config: _ToyEncoder(**config))
    try:
        spec = ModelSpec("tests.safetensors_encoder", 1, {"width": 6})
        model = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY))
        checkpoint = NNCheckpoint.load(run=_fit_briefly(model), type=Checkpoints.LAST)
        assert checkpoint is not None
        path = str(tmp_path / "encoder.safetensors")
        checkpoint.to_file(path, format="safetensors")
        loaded = NNCheckpoint.from_file(path)
        assert loaded is not None and loaded.net_params is None and loaded.model_params.net == spec
        rebuilt = NNModel.from_checkpoint(loaded)
        X = torch.randn(3, 4)
        torch.testing.assert_close(torch.as_tensor(rebuilt.predict(X).logits), torch.as_tensor(model.predict(X).logits))
    finally:
        unregister_model_factory("tests.safetensors_encoder", 1)


def test_a_transformation_recipe_round_trips_through_safetensors(tmp_path):
    """FEAT-016: a LoRA-then-low-rank recipe recorded in the safetensors
    metadata rebuilds the same topology without rerunning SVD."""
    from unittest import mock

    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
    from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint
    from nnx.transforms import TransformRecipe, lora, low_rank

    torch.manual_seed(0)
    model = NNModel(
        net_params=NNParams(
            input_dim=6, output_dim=3, hidden_dims=[16, 12], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    TransformRecipe([lora("layers.0", r=4, alpha=8.0), low_rank("layers.1", rank=4)]).materialize(model)
    with torch.no_grad():
        model.net.layers[0].lora_B.normal_(0, 0.1, generator=torch.Generator().manual_seed(1))
    idp = NNIterationDataPoint(lr=0.1, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=NNEvaluationDataPoint(loss=1.0))
    checkpoint = NNCheckpoint(
        idp=idp,
        model_params=model.params,
        net_params=model.net_params,
        net_state=model.net.state_dict(),
        transforms=model._topology_transforms,
    )
    path = str(tmp_path / "recipe.safetensors")
    checkpoint.to_file(path, format="safetensors")
    with mock.patch("torch.linalg.svd", side_effect=AssertionError("SVD rerun during reload")):
        rebuilt = NNModel.from_checkpoint(NNCheckpoint.from_file(path))
    assert list(rebuilt.net.state_dict()) == list(model.net.state_dict())
    assert [p.requires_grad for p in rebuilt.net.parameters()] == [p.requires_grad for p in model.net.parameters()]
    model.net.eval(), rebuilt.net.eval()
    x = torch.randn(5, 6)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt.net(x), model.net(x), rtol=1e-5, atol=1e-6)


# --- FIX-075 (#543): NumPy scalars in a custom step's records ----------------------------------

_NUMPY_SCALARS = [np.float32(0.375), np.float16(0.375), np.int64(3), np.int8(-3), np.uint8(200), np.bool_(True)]
_RECORD_FIELDS = ["loss", "f1", "recall", "accuracy", "precision", "error", "extra", "metrics"]


def _edp_holding(field_name: str, value) -> NNEvaluationDataPoint:
    if field_name in ("extra", "metrics"):
        return NNEvaluationDataPoint(loss=0.5, **{field_name: {"v": value}})
    return NNEvaluationDataPoint(**{field_name: value})


def _field_of(edp: NNEvaluationDataPoint, field_name: str):
    return getattr(edp, field_name)["v"] if field_name in ("extra", "metrics") else getattr(edp, field_name)


def _metadata(path) -> dict[str, str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        return dict(handle.metadata())


def test_safetensors_exports_numpy_scalars_from_custom_train_and_eval_steps(tmp_path, monkeypatch):
    """The ticket's reproduction: a custom train step (and a custom eval
    step) reports NumPy values; the safetensors export stores the Python
    numbers they hold, equal to the pickle checkpoint's."""
    from nnx import Checkpoints, NNTrainParams, set_seed

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    def step(ctx):
        x, y = ctx.batch
        ctx.optimizer.zero_grad()
        logits = ctx.model.net(x)
        loss = ctx.model.loss_fn(logits, y)
        loss.backward()
        ctx.optimizer.step()
        pred = logits.argmax(1).numpy()
        return NNEvaluationDataPoint(loss=loss.detach().numpy()[()], extra={"n_correct": np.sum(pred == y.numpy())})

    def eval_step(ctx):
        return NNEvaluationDataPoint(loss=np.float32(0.25), accuracy=np.float16(0.5), extra={"seen": np.bool_(True)})

    X = torch.randn(16, 4, generator=torch.Generator().manual_seed(1))
    Y = (X[:, 0] > 0).long()
    loader = [(X[:8], Y[:8]), (X[8:], Y[8:])]
    set_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    run = model.train(
        NNTrainParams(n_epochs=2, train_loader=loader, val_loader=loader), train_step_fn=step, eval_step_fn=eval_step
    )
    last = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert last is not None
    assert type(last.idp.train_edp.loss) is np.float32  # the record holds the step's NumPy values

    last.to_file(str(tmp_path / "last.pt"))
    last.to_file(str(tmp_path / "last.safetensors"), format="safetensors")
    pickled = NNCheckpoint.from_file(str(tmp_path / "last.pt"))
    exported = NNCheckpoint.from_file(str(tmp_path / "last.safetensors"))
    assert pickled is not None and exported is not None
    train, val = exported.idp.train_edp, exported.idp.val_edp
    assert val is not None and pickled.idp.val_edp is not None
    assert type(train.loss) is float and train.loss == pickled.idp.train_edp.loss
    assert (
        type(train.extra["n_correct"]) is int and train.extra["n_correct"] == pickled.idp.train_edp.extra["n_correct"]
    )
    assert (type(val.loss), type(val.accuracy), type(val.extra["seen"])) == (float, float, bool)
    assert (val.loss, val.accuracy, val.extra["seen"]) == (0.25, 0.5, True)


@pytest.mark.parametrize("value", _NUMPY_SCALARS, ids=lambda value: type(value).__name__)
@pytest.mark.parametrize("field_name", _RECORD_FIELDS)
def test_safetensors_exports_numpy_scalars_in_every_record_field(tmp_path, field_name, value):
    """Every record field of `train_edp` and `val_edp` stores a NumPy scalar
    as the Python number it holds — the same metadata a plain-number
    record writes — and reads it back as that number."""
    model = _tiny_model()
    plain = value.item()

    def checkpoint_with(field_value) -> NNCheckpoint:
        idp = NNIterationDataPoint(
            lr=1e-3,
            iter_idx=0,
            epoch_idx=0,
            batch_idx=0,
            train_edp=_edp_holding(field_name, field_value),
            val_edp=_edp_holding(field_name, field_value),
        )
        return NNCheckpoint(
            idp=idp, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
        )

    numpy_path, plain_path = tmp_path / "numpy.safetensors", tmp_path / "plain.safetensors"
    checkpoint_with(value).to_file(str(numpy_path), format="safetensors")
    checkpoint_with(plain).to_file(str(plain_path), format="safetensors")

    assert _metadata(numpy_path) == _metadata(plain_path)
    loaded = NNCheckpoint.from_file(str(numpy_path))
    assert loaded is not None and loaded.idp.val_edp is not None
    for edp in (loaded.idp.train_edp, loaded.idp.val_edp):
        stored = _field_of(edp, field_name)
        assert type(stored) is type(plain) and stored == plain


def test_safetensors_metadata_of_a_plain_record_is_unchanged(tmp_path):
    """A record without NumPy values writes the metadata strings `e69fd74`
    wrote (strings compared, not files: the header key order varies)."""
    model = _tiny_model()
    train = NNEvaluationDataPoint(
        f1=0.5,
        recall=0.25,
        accuracy=0.75,
        precision=0.125,
        loss=0.4,
        error=0.25,
        extra={"n_correct": 3, "hit": True, "nan": float("nan")},
    )
    val = NNEvaluationDataPoint(loss=0.3, kind="categorical", count=8, status="ok", metrics={"acc": 0.875, "n": 7})
    idp = NNIterationDataPoint(lr=1e-3, iter_idx=3, epoch_idx=1, batch_idx=1, train_edp=train, val_edp=val)
    checkpoint = NNCheckpoint(
        idp=idp, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
    )
    path = tmp_path / "plain.safetensors"
    checkpoint.to_file(str(path), format="safetensors")

    assert _metadata(path) == {
        "nnx_format_version": "1",
        "model_params": '{"net": "feed_fwd", "loss": "cross_entropy", "device": "cpu"}',
        "net_params": (
            '{"input_dim": 4, "output_dim": 2, "dropout_prob": 0.0, "hidden_dims": "[8]", "activation": "relu"}'
        ),
        "idp": (
            '{"lr": 0.001, "iter_idx": 3, "epoch_idx": 1, "batch_idx": 1, "train_edp": {"f1": 0.5, "recall": 0.25, '
            '"accuracy": 0.75, "precision": 0.125, "loss": 0.4, "error": 0.25, "extra": {"hit": true, '
            '"n_correct": 3, "nan": NaN}}, "val_edp": {"f1": null, "recall": null, "accuracy": null, '
            '"precision": null, "loss": 0.3, "error": null, "kind": "categorical", "count": 8, "status": "ok", '
            '"metrics": {"acc": 0.875, "n": 7}}}'
        ),
        "transforms": "[]",
        "training_state_id": "",
        "training_state_present": "null",
    }


class _Opaque:
    pass


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([1.0, 2.0]),
        torch.tensor(0.5),
        _Opaque(),
        np.complex64(1 + 2j),
        np.datetime64("2026-01-01"),
        np.longdouble(1.5),
        np.timedelta64(5, "ns"),
        np.timedelta64(2, "D"),
    ],
    ids=[
        "multi_element_tensor",
        "zero_dim_tensor",
        "object",
        "complex64",
        "datetime64",
        "longdouble",
        "timedelta64_ns",
        "timedelta64_days",
    ],
)
def test_safetensors_export_refuses_unserializable_record_values(tmp_path, value):
    """A value the metadata cannot hold still raises TypeError naming its
    type, before the destination's directory, the destination or a temporary
    file exists (FIX-155: the directory was created first)."""
    model = _tiny_model()
    idp = NNIterationDataPoint(
        lr=1e-3, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=NNEvaluationDataPoint(loss=0.5, extra={"v": value})
    )
    checkpoint = NNCheckpoint(
        idp=idp, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
    )
    path = tmp_path / "portable" / "bad.safetensors"

    with pytest.raises(TypeError, match=type(value).__name__):
        checkpoint.to_file(str(path), format="safetensors")
    assert list(tmp_path.iterdir()) == []  # no "portable" directory was left behind


# --- #552: the safetensors write is flushed, and a real I/O error fails it ---------------------


def test_a_safetensors_checkpoint_is_flushed_before_it_is_renamed(tmp_path, monkeypatch):
    events, real_flush, real_replace = [], atomic_io.full_fsync, os.replace
    monkeypatch.setattr(atomic_io, "full_fsync", lambda fd: (events.append("flush"), real_flush(fd))[1])
    monkeypatch.setattr(
        nn_checkpoint.os, "replace", lambda src, dst: (events.append("rename"), real_replace(src, dst))[1]
    )
    _build_checkpoint(_tiny_model()).to_file(str(tmp_path / "model.safetensors"), format="safetensors")
    assert events == ["flush", "rename"]


def test_a_real_io_error_fails_a_safetensors_save_and_leaves_no_file(tmp_path, monkeypatch):
    def eio(fd):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(atomic_io, "full_fsync", eio)
    with pytest.raises(OSError):
        _build_checkpoint(_tiny_model()).to_file(str(tmp_path / "model.safetensors"), format="safetensors")
    assert os.listdir(tmp_path) == []


# ---------- #767: to_file(format="safetensors") refuses a transform NNx cannot replay ----------


def _checkpoint_with_transforms(model: NNModel, *transforms: NNCheckpointTransform) -> NNCheckpoint:
    return replace(_build_checkpoint(model), transforms=tuple(transforms))


def test_safetensors_refuses_a_callbacks_own_transform_before_writing(tmp_path):
    """#767: the callback's transform is unreplayable, so to_file refuses it
    before the destination's directory exists, as save_pretrained does, and
    the error names the transform and format="pickle"."""
    checkpoint = _checkpoint_with_transforms(_tiny_model(), NNCheckpointTransform(name="my-convert"))
    target = tmp_path / "portable" / "checkpoint.safetensors"

    with pytest.raises(ValueError, match=r"my-convert.*format=\"pickle\""):
        checkpoint.to_file(str(target), format="safetensors")
    assert not target.parent.exists()  # rejected before any directory or file was written


def test_pickle_still_writes_a_callbacks_own_transform(tmp_path):
    """#767: the refusal is specific to the safetensors format; the pickle
    store keeps the same checkpoint."""
    checkpoint = _checkpoint_with_transforms(_tiny_model(), NNCheckpointTransform(name="my-convert"))
    path = tmp_path / "checkpoint.pt"

    checkpoint.to_file(str(path), format="pickle")
    assert NNCheckpoint.from_file(str(path)).transforms == checkpoint.transforms


def test_safetensors_still_writes_a_replayable_checkpoint(tmp_path):
    """#767: a recorded recipe NNx replays (a torchao QAT conversion) still
    writes safetensors."""
    transform = NNCheckpointTransform(name="torchao_qat", version=1, options={"qat_config": "8da4w", "groupsize": 16})
    checkpoint = _checkpoint_with_transforms(_tiny_model(), transform)
    path = tmp_path / "portable" / "checkpoint.safetensors"

    checkpoint.to_file(str(path), format="safetensors")
    assert path.exists()
    assert NNCheckpoint.from_file(str(path)).transforms == (transform,)


@pytest.mark.parametrize("training_state_id", ["_/../../../victim", "../victim", "0" * 31, "0" * 33, "A" * 32])
def test_a_safetensors_training_state_id_outside_the_writers_form_is_refused(tmp_path, training_state_id):
    """The id names the generation sidecar a resume reads, so only the writer's uuid4 hex form is a valid id."""
    checkpoint = replace(_build_checkpoint(_tiny_model()), training_state_id=training_state_id)
    path = tmp_path / "ckpt.safetensors"
    checkpoint.to_file(str(path), format="safetensors")
    with pytest.raises(ValueError, match="malformed training-state id"):
        NNCheckpoint.from_file(str(path))


def test_a_safetensors_training_state_id_in_the_writers_form_round_trips(tmp_path):
    checkpoint = replace(_build_checkpoint(_tiny_model()), training_state_id=uuid.uuid4().hex)
    path = tmp_path / "ckpt.safetensors"
    checkpoint.to_file(str(path), format="safetensors")
    assert NNCheckpoint.from_file(str(path)).training_state_id == checkpoint.training_state_id


# --- FIX-223: every save path names a nested or meta tensor ------------------------------------


def _not_dense(kind: str) -> torch.Tensor:
    if kind == "nested":  # the default (strided) layout: it has no single shape
        return torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
    return torch.empty(2, device="meta")  # a shape and dtype, but no data


@pytest.mark.parametrize("kind", ["nested", "meta"])
@pytest.mark.parametrize(
    "writer", ["save_pretrained", "push_to_hub", "to_file", "bundle_net_state", "bundle_training_state"]
)
def test_safetensors_writers_name_a_nested_or_meta_tensor(writer, kind, tmp_path, monkeypatch):
    """A nested or meta tensor in the state reached torch or safetensors, which failed with an internal error
    that named no key ("NestedTensorImpl doesn't support sizes. Please file an issue.", "Cannot copy out of meta
    tensor; no data!"), and ``push_to_hub`` created the repository first for a meta tensor. Every save path now
    names the entry before it writes anything."""
    pytest.importorskip("huggingface_hub")
    from nnx.bundles import BundleError, export_bundle

    monkeypatch.chdir(tmp_path)
    tensor = _not_dense(kind)
    named = rf"dense tensors only; these state entries are sparse, quantized, meta or nested: ragged \({kind}\)$"
    model = _tiny_model()
    if writer == "save_pretrained":
        model.net.register_buffer("ragged", tensor)
        with pytest.raises(TypeError, match=f"^Hugging Face Hub export writes {named}"):
            model.save_pretrained("hub")
    elif writer == "push_to_hub":
        api = mock.MagicMock()
        monkeypatch.setattr("huggingface_hub.hub_mixin.HfApi", mock.MagicMock(return_value=api))
        model.net.register_buffer("ragged", tensor)
        with pytest.raises(TypeError, match=f"^Hugging Face Hub export writes {named}"):
            model.push_to_hub("owner/repo")
        api.create_repo.assert_not_called()
        api.upload_folder.assert_not_called()
    elif writer == "to_file":
        checkpoint = _build_checkpoint(model)
        checkpoint = replace(checkpoint, net_state={**checkpoint.net_state, "ragged": tensor})
        with pytest.raises(TypeError, match=f"^safetensors checkpoint export writes {named}"):
            checkpoint.to_file("checkpoint.safetensors", format="safetensors")
    else:
        run_id = _fit_briefly(model)
        load_resume_point = NNCheckpoint._load_resume_point

        def with_the_tensor(*args, **kwargs):
            checkpoint, training_state = load_resume_point(*args, **kwargs)
            if writer == "bundle_net_state":
                return replace(checkpoint, net_state={**checkpoint.net_state, "ragged": tensor}), training_state
            return checkpoint, {**training_state, "components": {"mine": {"ragged": tensor}}}  # a component's state

        monkeypatch.setattr(NNCheckpoint, "_load_resume_point", staticmethod(with_the_tensor))
        where = (
            "unsupported extra state 'ragged'"
            if writer == "bundle_net_state"
            else r"unsupported state at training_state\.components\.mine\.ragged"
        )
        with pytest.raises(BundleError, match=rf"^{where}: a {kind} tensor; "):
            export_bundle(run_id, "bundle")
    # Nothing was written: no Hub directory, checkpoint file or bundle directory (the fitted run aside).
    assert os.listdir(tmp_path) == (["runs"] if writer.startswith("bundle") else [])
