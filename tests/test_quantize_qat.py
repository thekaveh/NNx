"""Tests for ``nnx.quantize.qat`` — torchao QAT 8da4w.

torchao is an opt-in extra (``pip install thekaveh-nnx[quantize]``); the entire
module is skipped when it isn't importable so contributors who don't
install the extra still get a clean ``pytest -q``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Callback,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
    Optims,
    QATLifecycleCallback,
    default_train_step,
    qat_train_step_factory,
)

# Skip the whole module when torchao is unavailable. The factory + callback
# raise clear ImportErrors on construction; running the rest of the suite
# without torchao still has value (just not these tests).
pytest.importorskip("torchao")


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------


def _make_model(hidden_dims: list[int] | None = None) -> NNModel:
    """Small classifier whose hidden widths divide the default int4
    groupsize (32). Width 64 = 32 * 2, so the 8da4w quantizer applies
    cleanly without requiring ``padding_allowed=True``."""
    return NNModel(
        net_params=NNParams(
            input_dim=32,
            output_dim=3,
            hidden_dims=hidden_dims or [64, 64],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )


def _make_loader(n: int = 64, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(3, 32, generator=g) * 2.0
    cls = torch.randint(0, 3, (n,), generator=g)
    X = means[cls] + 0.5 * torch.randn(n, 32, generator=g)
    return DataLoader(TensorDataset(X, cls), batch_size=16, shuffle=True)


@pytest.fixture
def tiny_model() -> NNModel:
    torch.manual_seed(0)
    return _make_model()


# -------------------------------------------------------------------------
# Factory validation
# -------------------------------------------------------------------------


def test_qat_train_step_factory_rejects_unknown_config():
    """Bad ``qat_config`` must raise eagerly at factory construction —
    before ``model.train(...)`` spins up — so typos surface fast."""
    with pytest.raises(ValueError, match="unknown qat_config"):
        qat_train_step_factory(qat_config="bogus-recipe")


@pytest.mark.parametrize("bad_groupsize", [0, -32])
def test_qat_lifecycle_callback_rejects_non_positive_groupsize(bad_groupsize):
    """``groupsize`` is the int4 weight grouping width. A negative value
    silently builds a mis-quantized model and 0 surfaces only as a cryptic
    ZeroDivisionError deep inside prepare(); both fail fast at construction
    via the shared ``_base_config`` chokepoint — the
    [[params-boundary-validation]] class."""
    with pytest.raises(ValueError, match="groupsize must be a positive int"):
        QATLifecycleCallback(qat_config="8da4w", groupsize=bad_groupsize)


@pytest.mark.parametrize("bad_groupsize", [True, 16.0, 0, -32, np.float64(32.0)])
def test_a_refused_groupsize_is_named_with_its_repr(bad_groupsize):
    """#544: the refusal names groupsize and shows the value's repr (a
    NumPy float printed as an accepted-looking ``32.0`` before)."""
    with pytest.raises(ValueError, match="groupsize") as refused:
        QATLifecycleCallback(groupsize=bad_groupsize)
    assert repr(bad_groupsize) in str(refused.value)


def _qat_trained(groupsize) -> tuple[NNModel, QATLifecycleCallback]:
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64, 64])
    callback = QATLifecycleCallback(groupsize=groupsize)
    loader = DataLoader(_make_loader(n=32, seed=0).dataset, batch_size=16)
    model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.0, weight_decay=0.0),
            overwrite_existing=True,
        ),
        callbacks=[callback],
        train_step_fn=qat_train_step_factory(),
        salt=f"groupsize-{type(groupsize).__name__}",
    )
    return model, callback


def test_a_numpy_groupsize_trains_and_converts_like_the_plain_int(tmp_path, monkeypatch):
    """#544: torchao takes a NumPy groupsize, and so does the callback; it
    stores the plain int, which the checkpoint transform options (JSON in
    safetensors metadata) hold."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    reference, _ = _qat_trained(32)
    x = torch.randn(4, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = reference.net(x)
    for groupsize in (np.int64(32), np.int32(32)):
        model, callback = _qat_trained(groupsize)
        assert callback.is_converted and callback.groupsize == 32 and type(callback.groupsize) is int
        (transform,) = callback.checkpoint_transforms()
        assert transform.options["groupsize"] == 32 and type(transform.options["groupsize"]) is int
        with torch.no_grad():
            torch.testing.assert_close(model.net(x), expected)


def test_qat_train_step_factory_returns_base_step_unchanged():
    """The factory is a thin wrapper: no base => default_train_step;
    custom base => same callable returned. The fake-quant insertion
    happens in the callback, not in the per-batch step."""
    fn_default = qat_train_step_factory()
    assert fn_default is default_train_step

    def my_step(ctx):  # type: ignore[no-untyped-def] — type signature carried by TrainStepFn
        return None

    fn_custom = qat_train_step_factory(base_step=my_step)
    assert fn_custom is my_step


# -------------------------------------------------------------------------
# Callback lifecycle: prepares + converts at the right times
# -------------------------------------------------------------------------


def _module_class_names(net: torch.nn.Module) -> set[str]:
    """All concrete class names in ``net``'s module tree.

    Used instead of an ``isinstance(m, nn.Linear)`` filter because
    torchao's *converted* linear (``Int8DynActInt4WeightLinear``) does
    NOT subclass ``nn.Linear``: it's a standalone ``nn.Module`` that
    holds packed int4 weights. Filtering by ``nn.Linear`` would hide
    exactly the modules we want to assert on post-convert."""
    return {type(m).__name__ for m in net.modules()}


def test_qat_lifecycle_callback_prepares_and_converts(tiny_model):
    """The callback's on_train_begin must swap nn.Linear for the
    fake-quantized counterpart; on_train_end must convert to the
    truly-quantized variant. Driven manually (bypassing model.train)
    so we exercise the callback contract in isolation."""
    cb = QATLifecycleCallback(qat_config="8da4w")
    assert not cb.is_prepared and not cb.is_converted

    # Snapshot the layer types pre-prepare. Plain nn.Linear from FeedFwdNN.
    pre = _module_class_names(tiny_model.net)
    assert "Linear" in pre, pre

    # Build a minimal stand-in for the train()'s _CallbackContext that
    # exposes just .model — that's all our callback consumes.
    class _Ctx:
        def __init__(self, model):
            self.model = model

    ctx = _Ctx(tiny_model)

    cb.on_train_begin(ctx)
    assert cb.is_prepared and not cb.is_converted
    # Post-prepare: torchao's QATConfig swaps in FakeQuantizedLinear (a
    # subclass of nn.Linear) — identify by class name to stay decoupled
    # from torchao's internal symbol path.
    prepared_types = _module_class_names(tiny_model.net)
    assert "FakeQuantizedLinear" in prepared_types, f"no fake-quantized Linear found: {prepared_types}"

    # Forward pass still works on the prepared model — fake-quant is
    # transparent to the standard forward.
    out = tiny_model.net(torch.randn(2, 32))
    assert out.shape == (2, 3)

    cb.on_train_end(ctx)
    assert cb.is_prepared and cb.is_converted
    converted_types = _module_class_names(tiny_model.net)
    # After convert: Int8DynActInt4WeightLinear (no "QAT" in the name —
    # this is the inference-time module, not the training-time one).
    # Note: the converted linear is NOT an nn.Linear subclass.
    assert any("Int8" in t and "Int4" in t and "QAT" not in t for t in converted_types), (
        f"no truly-quantized Linear found post-convert: {converted_types}"
    )


def test_qat_lifecycle_callback_idempotent(tiny_model):
    """Calling on_train_begin / on_train_end twice must not double-wrap
    or re-convert. Guards against a regression if a caller registers
    the same callback in two back-to-back train() invocations."""
    cb = QATLifecycleCallback(qat_config="8da4w")

    class _Ctx:
        def __init__(self, model):
            self.model = model

    ctx = _Ctx(tiny_model)
    cb.on_train_begin(ctx)
    types_after_first = _module_class_names(tiny_model.net)
    # Second call must be a no-op (early return on is_prepared).
    cb.on_train_begin(ctx)
    types_after_second = _module_class_names(tiny_model.net)
    assert types_after_first == types_after_second

    cb.on_train_end(ctx)
    converted = _module_class_names(tiny_model.net)
    cb.on_train_end(ctx)
    still_converted = _module_class_names(tiny_model.net)
    assert converted == still_converted


def test_qat_lifecycle_callback_convert_without_prepare_noop(tiny_model):
    """Calling on_train_end without ever calling on_train_begin must
    NOT mutate the model (would otherwise yield a partially-quantized
    state that fails inference). It's a silent no-op since
    ``is_prepared`` is False."""
    cb = QATLifecycleCallback(qat_config="8da4w")

    class _Ctx:
        def __init__(self, model):
            self.model = model

    pre = _module_class_names(tiny_model.net)
    cb.on_train_end(_Ctx(tiny_model))
    post = _module_class_names(tiny_model.net)
    assert pre == post
    assert not cb.is_converted


# -------------------------------------------------------------------------
# End-to-end: QAT integrates with model.train()
# -------------------------------------------------------------------------


def test_qat_end_to_end_training(tmp_path, monkeypatch):
    """Full integration: build a tiny classifier, attach the
    QATLifecycleCallback + factory step, run a couple of epochs via
    NNModel.train(), confirm the model emerges converted and still
    produces sane outputs. This is the contract the user actually
    cares about."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64, 64])
    train_loader = _make_loader(n=64, seed=0)

    cb = QATLifecycleCallback(qat_config="8da4w")
    step_fn = qat_train_step_factory(qat_config="8da4w")

    model.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=train_loader,
            val_loader=None,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
        ),
        callbacks=[cb],
        train_step_fn=step_fn,
    )

    # After train(): callback advanced through the full lifecycle.
    assert cb.is_prepared and cb.is_converted

    # The converted model's linears are the truly-quantized variant —
    # not the QAT (fake-quant) variant, which would mean on_train_end
    # silently skipped. Converted module isn't an nn.Linear subclass,
    # so scan all modules by class name.
    classes = _module_class_names(model.net)
    assert any("Int8" in t and "Int4" in t and "QAT" not in t for t in classes), (
        f"converted model still has QAT linears: {classes}"
    )

    # Forward through the converted model returns logits with the right shape.
    with torch.no_grad():
        out = model.net(torch.randn(4, 32))
    assert out.shape == (4, 3)
    assert torch.isfinite(out).all(), "converted model produced non-finite outputs"


# -------------------------------------------------------------------------
# Post-convert ONNX export
# -------------------------------------------------------------------------


def test_qat_converted_model_onnx_exports(tmp_path, monkeypatch, skip_on_dynamo_dispatch_error):
    """The converted model must round-trip through ``NNModel.to_onnx`` —
    same contract as PTQ. torchao's converted int4-weight linear is
    not a TorchScript-traceable module (legacy ``torch.onnx.export``
    path raises an internal assertion), so we use the ``dynamo=True``
    path, which goes through ``torch.export`` and handles the packed
    quantized weights correctly.

    Requires ``onnxscript`` — install via ``thekaveh-nnx[onnx-dynamo]``. Skipped
    when the installed torch / onnxscript combo can't dispatch one of the
    ops the quantized model emits (see ``_skip_if_dynamo_dispatch_error``
    in ``conftest.py``)."""
    pytest.importorskip("onnxscript")

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64, 64])

    cb = QATLifecycleCallback(qat_config="8da4w")
    step_fn = qat_train_step_factory(qat_config="8da4w")
    model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=_make_loader(n=32, seed=0),
            val_loader=None,
            optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
        ),
        callbacks=[cb],
        train_step_fn=step_fn,
    )
    assert cb.is_converted

    onnx_path = tmp_path / "qat.onnx"
    try:
        model.to_onnx(str(onnx_path), example_input=torch.randn(1, 32), dynamo=True)
    except Exception as e:
        skip_on_dynamo_dispatch_error(e)
        raise  # unreachable — helper either skips or re-raises
    assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_a_converted_recipe_model_trained_again_writes_loadable_tags(tmp_path, monkeypatch):
    """FEAT-016: a recipe model converted by QAT records both on LAST; when
    that converted model trains again, its in-loop tags record the full
    transform list too (not just the recipe), so they replay and load."""
    from nnx.nn.enum.checkpoints import Checkpoints
    from nnx.nn.params.nn_checkpoint import NNCheckpoint
    from nnx.transforms import TransformRecipe, lora

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
    model = TransformRecipe([lora("layers.0", r=4, alpha=8.0)]).materialize(_make_model(hidden_dims=[64, 64]))
    first = model.train(
        params=NNTrainParams(n_epochs=1, train_loader=_make_loader(), optim=optim),
        callbacks=[QATLifecycleCallback(qat_config="8da4w")],
        train_step_fn=qat_train_step_factory(qat_config="8da4w"),
    )
    converted = NNModel.from_checkpoint(NNCheckpoint.load(run=first.id, type=Checkpoints.LAST))
    assert [t.name for t in converted._topology_transforms] == ["lora", "torchao_qat"]
    again = converted.train(params=NNTrainParams(n_epochs=1, train_loader=_make_loader(), optim=optim, data_id="again"))
    for tag in (Checkpoints.FIRST, Checkpoints.BEST):
        checkpoint = NNCheckpoint.load(run=again.id, type=tag)
        assert checkpoint is not None and [t.name for t in checkpoint.transforms] == ["lora", "torchao_qat"]
        NNModel.from_checkpoint(checkpoint)


def test_a_converted_recipe_model_resumes_its_own_in_loop_tags(tmp_path, monkeypatch):
    """FEAT-016: in-loop tags of a converted recipe-plus-QAT model trained
    again record (recipe, conversion); the same converted model resumes them."""
    from nnx.nn.enum.checkpoints import Checkpoints
    from nnx.nn.params.nn_checkpoint import NNCheckpoint
    from nnx.transforms import TransformRecipe, lora

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
    model = TransformRecipe([lora("layers.0", r=4, alpha=8.0)]).materialize(_make_model(hidden_dims=[64, 64]))
    first = model.train(
        params=NNTrainParams(n_epochs=1, train_loader=_make_loader(), optim=optim),
        callbacks=[QATLifecycleCallback(qat_config="8da4w")],
        train_step_fn=qat_train_step_factory(qat_config="8da4w"),
    )

    def converted() -> NNModel:
        return NNModel.from_checkpoint(NNCheckpoint.load(run=first.id, type=Checkpoints.LAST))

    again = converted().train(
        params=NNTrainParams(n_epochs=2, train_loader=_make_loader(), optim=optim, data_id="again")
    )
    resumed = converted().train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=_make_loader(),
            optim=optim,
            data_id="again",
            resume_from_run_id=again.id,
            resume_from_checkpoint="first",
        )
    )
    assert resumed.resume_status is not None and resumed.resume_status.mode == "stateful"


def test_a_split_qat_run_with_dropout_equals_the_uninterrupted_run(tmp_path, monkeypatch):
    """#538: QAT preparation draws from the global RNG in on_train_begin, after
    a stateful resume has restored it; the resumed session's first epoch must
    still start from the restored streams, so 2 + 1 equals 3 straight."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    g = torch.Generator().manual_seed(0)
    X, y = torch.randn(48, 32, generator=g), torch.randint(0, 3, (48,), generator=g)
    batches = [(X[i : i + 16], y[i : i + 16]) for i in range(0, 48, 16)]

    def model() -> NNModel:
        torch.manual_seed(7)
        return NNModel(
            net_params=NNParams(
                input_dim=32, output_dim=3, hidden_dims=[64], dropout_prob=0.1, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )

    def fit(target: NNModel, n_epochs: int, data_id: str, **resume):
        return target.train(
            params=NNTrainParams(
                n_epochs=n_epochs,
                data_id=data_id,
                train_loader=batches,
                seed=0,
                optim=NNOptimParams.builder().adam(max_lr=0.01).build(),
                **resume,
            ),
            callbacks=[QATLifecycleCallback()],
            train_step_fn=qat_train_step_factory(),
        )

    whole = model()
    fit(whole, 3, "whole")
    first = fit(model(), 2, "split")
    resumed = model()
    run = fit(resumed, 1, "split", resume_from_run_id=first.id, resume_mode="stateful")
    assert run.resume_status is not None and run.resume_status.mode == "stateful"
    for name, weight in whole.net.state_dict().items():
        assert torch.equal(weight, resumed.net.state_dict()[name]), name


# -------------------------------------------------------------------------
# Layers QAT cannot fake-quantize, and fits that fail before training (#526)
# -------------------------------------------------------------------------


def _fit(model: NNModel, loop: str, callbacks: list, loader, *, n_epochs: int = 1, **resume):
    """A QAT fit through ``NNModel.train`` or ``Trainer.train``; ``resume``
    goes to the train params. Returns the run."""
    from nnx import NNEvaluationDataPoint, NNTrainerParams, Trainer

    optim = NNOptimParams.builder().sgd(max_lr=0.1).build()
    if loop == "nnmodel":
        params = NNTrainParams(n_epochs=n_epochs, train_loader=loader, optim=optim, **resume)
        return model.train(params=params, callbacks=callbacks, train_step_fn=qat_train_step_factory())

    def trainer_step(ctx):
        ctx.model.net.train()
        optimizer = ctx.optimizers["main"]
        optimizer.zero_grad()
        x, target = ctx.batch
        loss = ctx.model.loss_fn(ctx.model.net(x), target)
        loss.backward()
        optimizer.step()
        return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))

    params = NNTrainerParams(n_epochs=n_epochs, train_loader=loader, optims={"main": optim}, **resume)
    return Trainer(model).train(params=params, trainer_step_fn=trainer_step, callbacks=callbacks)


def _types(net: torch.nn.Module) -> dict[str, str]:
    return {name: type(module).__name__ for name, module in net.named_modules() if name}


class _AttentionNet(torch.nn.Module):
    """The ticket's net: MultiheadAttention reads ``out_proj.weight`` and
    never calls ``out_proj``."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(64, 4, batch_first=True)
        self.head = torch.nn.Linear(64, 2)

    def forward(self, x):
        h, _ = self.attn(x, x, x, need_weights=False)
        return self.head(h.mean(1))


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_qat_refuses_a_linear_its_parent_reads_directly(loop, tmp_path, monkeypatch):
    """#526: QAT swapped MultiheadAttention's out_proj, which the parent
    never calls: training skipped its fake quantization and the converted
    forward failed (Float and Char). It is refused before prepare."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = NNModel(module=_AttentionNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    x, y = torch.randn(4, 5, 64), torch.tensor([0, 1, 0, 1])
    before = _types(model.net)
    state = {key: value.clone() for key, value in model.net.state_dict().items()}
    callback = QATLifecycleCallback(groupsize=32)

    with pytest.raises(
        ValueError, match=r"QAT cannot prepare attn\.out_proj \(read by its parent MultiheadAttention\)"
    ):
        _fit(model, loop, [callback], [(x, y)])

    assert _types(model.net) == before
    assert all(torch.equal(value, state[key]) for key, value in model.net.state_dict().items())
    assert not callback.is_prepared and not callback.is_converted
    model.net.eval()
    with torch.no_grad():
        assert model.net(x).shape == (4, 2)


def test_qat_refuses_a_transformer_layers_linears_naming_each():
    """A batch_first TransformerEncoderLayer's eval fast path reads linear1 /
    linear2 directly, so the converted eval forward would fail; its
    attention's out_proj is never called. Each gets its own reason."""
    net = torch.nn.Sequential(torch.nn.TransformerEncoderLayer(64, 4, dim_feedforward=64, batch_first=True))

    class _Ctx:
        model = type("M", (), {"net": net})()

    before = _types(net)
    callback = QATLifecycleCallback(groupsize=32)
    with pytest.raises(ValueError) as refusal:
        callback.on_train_begin(_Ctx())
    message = str(refusal.value)
    assert "0.linear1 (read by its parent TransformerEncoderLayer)" in message
    assert "0.linear2 (read by its parent TransformerEncoderLayer)" in message
    assert "0.self_attn.out_proj (read by its parent MultiheadAttention)" in message
    assert "MultiheadAttention reads out_proj's weight and never calls it" in message
    assert "that fast path reads their weights directly" in message
    assert _types(net) == before and not callback.is_prepared


def test_qat_refusal_lists_the_first_ten_paths_it_names():
    """Review of #526: a deep batch_first encoder named every out_proj,
    linear1 and linear2; the list stops at ten, as the DoRA refusal's does."""
    layer = torch.nn.TransformerEncoderLayer(64, 4, dim_feedforward=64, batch_first=True)
    net = torch.nn.Sequential(torch.nn.TransformerEncoder(layer, 12, enable_nested_tensor=False))

    class _Ctx:
        model = type("M", (), {"net": net})()

    with pytest.raises(ValueError) as refusal:
        QATLifecycleCallback(groupsize=32).on_train_begin(_Ctx())
    message = str(refusal.value)
    assert message.count("(read by its parent") == 10
    assert "0.layers.0.self_attn.out_proj (read by its parent MultiheadAttention), 0.layers.0.linear1" in message
    assert ", … and 26 more: MultiheadAttention reads out_proj's weight" in message


class _TransformerLayerNet(torch.nn.Module):
    """One torch Transformer layer and a head where only the layer's linear2
    (in_features 64) is eligible at groupsize 32: d_model 48 keeps the
    attention's out_proj, linear1 and the head out of QAT."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        if kind == "decoder":
            self.layer = torch.nn.TransformerDecoderLayer(48, 4, dim_feedforward=64, dropout=0.0, batch_first=True)
        else:
            # Each encoder kind but "encoder_batch_first" fails one of the
            # fast path's configuration preconditions.
            self.layer = torch.nn.TransformerEncoderLayer(
                48,
                3 if kind == "encoder_odd_heads" else 4,
                dim_feedforward=64,
                dropout=0.0,
                activation=torch.tanh if kind == "encoder_tanh" else "relu",
                batch_first=kind != "encoder",
                bias=kind != "encoder_no_bias",
            )
            if kind == "encoder_mixed_eps":
                self.layer.norm2.eps = 1e-6
        self.decoder = kind == "decoder"
        self.head = torch.nn.Linear(48, 2)

    def forward(self, x):
        h = self.layer(x, x) if self.decoder else self.layer(x)
        return self.head(h.mean(1))


@pytest.mark.parametrize(
    "kind", ["decoder", "encoder", "encoder_tanh", "encoder_odd_heads", "encoder_no_bias", "encoder_mixed_eps"]
)
def test_qat_converts_a_transformer_layers_linears_it_calls(kind, tmp_path, monkeypatch):
    """Review of #526: a TransformerDecoderLayer has no fast path, and an
    encoder layer that is not batch_first, has a tanh activation, an odd head
    count, no biases or norms with different eps never takes it, so each
    calls linear1 / linear2: QAT
    fake-quantizes and converts them, and the converted eval forward runs
    (as it did before #526)."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = NNModel(module=_TransformerLayerNet(kind), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    x, y = torch.randn(4, 5, 48), torch.tensor([0, 1, 0, 1])
    callback = QATLifecycleCallback(groupsize=32)

    _fit(model, "nnmodel", [callback], [(x, y)])

    assert callback.is_prepared and callback.is_converted
    assert _types(model.net)["layer.linear2"] == "Int8DynActInt4WeightLinear"
    model.net.eval()
    with torch.no_grad():
        assert torch.isfinite(model.net(x)).all()


def test_qat_refuses_a_batch_first_encoder_layers_linear_before_prepare():
    """The same layer with batch_first=True: its eval fast path would read
    the converted linear2's int8 weight (Float and Char), so it is refused
    before prepare and the net is unchanged."""
    net = _TransformerLayerNet("encoder_batch_first")

    class _Ctx:
        model = type("M", (), {"net": net})()

    before = _types(net)
    callback = QATLifecycleCallback(groupsize=32)
    with pytest.raises(
        ValueError, match=r"QAT cannot prepare layer\.linear2 \(read by its parent TransformerEncoderLayer\): a "
    ):
        callback.on_train_begin(_Ctx())
    assert _types(net) == before and not callback.is_prepared


@pytest.mark.parametrize("adapter", ["lora", "ia3"])
def test_qat_still_trains_and_converts_lora_and_ia3_adapted_nets(adapter, tmp_path, monkeypatch):
    """LoRA and IA3 call their base layer, so QAT fake-quantizes it as before."""
    from nnx.peft import apply_ia3_to, apply_lora_to

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model()
    (apply_lora_to if adapter == "lora" else apply_ia3_to)(model.net, "layers.0")
    callback = QATLifecycleCallback()

    _fit(model, "nnmodel", [callback], _make_loader())

    assert callback.is_prepared and callback.is_converted
    assert _types(model.net)["layers.0.base"] == "Int8DynActInt4WeightLinear"
    with torch.no_grad():
        assert torch.isfinite(model.net(torch.randn(4, 32))).all()


class _ScaledLinear(torch.nn.Linear):
    def forward(self, input):
        return 3 * super().forward(input)


class _NamedLinear(torch.nn.Linear):
    """A subclass that keeps ``nn.Linear.forward``."""


def _masked_linear() -> torch.nn.Linear:
    from nnx.prune import MaskedLinear

    return MaskedLinear.from_linear(torch.nn.Linear(64, 64))


def _changed_linear(kind: str) -> torch.nn.Linear:
    """A Linear that computes something a rebuilt plain Linear would not."""
    if kind == "masked":
        return _masked_linear()
    if kind == "subclass":
        return _ScaledLinear(64, 64)
    linear = torch.nn.Linear(64, 64)
    if kind == "patched":
        linear.forward = lambda x: 3 * torch.nn.Linear.forward(linear, x)  # type: ignore[method-assign]
    elif kind == "forward_hook":
        linear.register_forward_hook(lambda module, args, out: out * 0)
    elif kind == "pre_hook":
        linear.register_forward_pre_hook(lambda module, args: None)
    elif kind == "parametrized":
        torch.nn.utils.parametrizations.weight_norm(linear)
    elif kind == "prune_mask":
        torch.nn.utils.prune.l1_unstructured(linear, "weight", amount=0.5)
    return linear


_LOST_BY_A_REBUILD = [
    ("masked", r"carries a kept prune mask \(MaskedLinear\).*nnx\.prune\.bake_masks\(model\)"),
    ("subclass", r"is a _ScaledLinear with its own forward"),
    ("patched", r"is a Linear with its own forward"),
    ("forward_hook", r"has a forward hook, which QAT would drop"),
    ("pre_hook", r"has a forward pre-hook, which QAT would drop"),
    ("parametrized", r"carries a parametrization \(\['weight'\]\); QAT would drop it"),
    ("prune_mask", r"carries an unbaked prune mask on \['weight'\]; QAT would read a stale weight"),
]


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
@pytest.mark.parametrize(("kind", "match"), _LOST_BY_A_REBUILD)
def test_qat_refuses_a_linear_whose_mask_hook_or_forward_it_would_drop(kind, match, loop, tmp_path, monkeypatch):
    """QAT rebuilt the layer from its weight and bias, so its mask, hook or
    forward was gone without an error; a computed weight failed after the
    layer before it was already swapped."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), _changed_linear(kind), torch.nn.Linear(64, 2))
    model = NNModel(module=net, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    x = torch.randn(4, 64)
    layers, before = list(net), net(x).detach()
    callback = QATLifecycleCallback(groupsize=32)

    with pytest.raises(ValueError, match=r"QAT cannot prepare this net: 2 " + match) as refusal:
        _fit(model, loop, [callback], [(x, torch.tensor([0, 1, 0, 1]))])

    assert str(refusal.value).endswith("Nothing was modified.")
    assert all(now is then for now, then in zip(net, layers, strict=True))
    assert torch.equal(net(x), before) and not callback.is_prepared


def test_qat_refuses_a_recorded_kept_mask_before_training(tmp_path, monkeypatch):
    """A pruned model trained a whole epoch without its masks, then failed at its first checkpoint."""
    from nnx.prune import bake_masks, magnitude_prune

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model()
    magnitude_prune(model, 0.5, keep_mask=True)
    before = _types(model.net)
    with pytest.raises(ValueError, match=r"layers\.0 carries a kept prune mask"):
        _fit(model, "nnmodel", [QATLifecycleCallback()], _make_loader())
    assert _types(model.net) == before
    bake_masks(model)
    callback = QATLifecycleCallback()
    _fit(model, "nnmodel", [callback], _make_loader())
    assert callback.is_converted


def test_qat_checks_only_the_linears_it_swaps_and_keeps_plain_subclasses(tmp_path, monkeypatch):
    """A layer QAT leaves alone keeps its hook and mask. A subclass with
    nn.Linear's own forward, and a hooked LoRA wrapper, still convert."""
    from nnx.peft import apply_lora_to

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    left_alone = torch.nn.Linear(48, 2)
    calls: list[int] = []
    left_alone.register_forward_hook(lambda module, args, out: calls.append(1))
    net = torch.nn.Sequential(_NamedLinear(64, 64), torch.nn.Linear(64, 48), left_alone)
    apply_lora_to(net, "1", r=2)
    net[1].register_forward_hook(lambda module, args, out: calls.append(2))
    model = NNModel(module=net, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    _fit(model, "nnmodel", [QATLifecycleCallback()], [(torch.randn(4, 64), torch.tensor([0, 1, 0, 1]))])
    kinds = _types(net)
    assert kinds["0"] == kinds["1.base"] == "Int8DynActInt4WeightLinear"
    assert net[2] is left_alone and {1, 2} <= set(calls)


class _TwiceNamedNet(torch.nn.Module):
    """One Linear under two names of the same parent, called through both."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = torch.nn.Linear(32, 32)
        self.block = self.again = torch.nn.Linear(32, 32)
        self.out = torch.nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.again(torch.relu(self.block(torch.relu(self.inp(x))))))


def test_a_linear_named_twice_by_one_parent_is_converted_under_both_names(tmp_path, monkeypatch):
    """torchao visits each child of a parent once, so the second name kept the full-precision layer."""
    from nnx.nn.enum.checkpoints import Checkpoints
    from nnx.nn.params.nn_checkpoint import NNCheckpoint

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    seen = {}

    class Prepared(Callback):
        def on_epoch_end(self, ctx) -> None:
            seen.update(_types(ctx.model.net), shared=ctx.model.net.block is ctx.model.net.again)

    torch.manual_seed(0)
    model = NNModel(module=_TwiceNamedNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    layer = model.net.block
    with pytest.raises(RuntimeError, match="a later callback failed"):
        _fit(model, "nnmodel", [QATLifecycleCallback(), _RaisesOnTrainBegin()], _make_loader())
    assert model.net.block is layer and model.net.again is layer

    run = _fit(model, "nnmodel", [QATLifecycleCallback(), Prepared()], _make_loader())
    assert seen["block"] == "FakeQuantizedLinear" and seen["shared"]
    net = model.net.eval()
    assert type(net.block).__name__ == "Int8DynActInt4WeightLinear" and net.again is net.block

    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    reloaded = NNModel.from_checkpoint(checkpoint, module=_TwiceNamedNet()).net.eval()
    assert reloaded.again is reloaded.block
    probe = torch.randn(4, 32)
    with torch.no_grad():
        assert torch.equal(reloaded(probe), net(probe))


@pytest.mark.parametrize("training", [True, False])
def test_every_qat_step_keeps_the_mode_of_the_layers_it_replaces(training):
    """Prepare, convert and the replay of a checkpoint alike."""
    from types import SimpleNamespace

    from nnx.quantize.qat import _replay_conversion

    def modes(net):
        return {module.training for module in net.modules()}

    model = _make_model()
    model.net.train(training)
    callback, ctx = QATLifecycleCallback(), SimpleNamespace(model=model)
    callback.on_train_begin(ctx)
    assert "FakeQuantizedLinear" in _types(model.net).values() and modes(model.net) == {training}
    callback.on_train_end(ctx)
    assert "Int8DynActInt4WeightLinear" in _types(model.net).values() and modes(model.net) == {training}
    fresh = _make_model().net.train(training)
    _replay_conversion(fresh, "8da4w", 32)
    assert "Int8DynActInt4WeightLinear" in _types(fresh).values() and modes(fresh) == {training}


class _RaisesOnTrainBegin(Callback):
    def on_train_begin(self, ctx) -> None:
        raise RuntimeError("a later callback failed")


class _RaisesAfterAnEpoch(Callback):
    def on_epoch_end(self, ctx) -> None:
        raise RuntimeError("failed after an update")


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_fit_failing_before_its_first_update_hands_back_the_unprepared_net(loop, tmp_path, monkeypatch):
    """#526: QAT prepared the net, a later callback's on_train_begin raised,
    and on_train_end still converted it: an int8 net from a fit that ran no
    step. The fit now gets back the very layers it had, unconverted, and
    the callback's flags read as if it never ran."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model()
    before, layers = _types(model.net), list(model.net.modules())
    state = {key: value.clone() for key, value in model.net.state_dict().items()}
    x = torch.randn(4, 32)
    with torch.no_grad():
        expected = model.net(x)
    callback = QATLifecycleCallback()

    with pytest.raises(RuntimeError, match="a later callback failed"):
        _fit(model, loop, [callback, _RaisesOnTrainBegin()], _make_loader())

    assert _types(model.net) == before
    assert all(a is b for a, b in zip(model.net.modules(), layers, strict=True))
    assert all(torch.equal(value, state[key]) for key, value in model.net.state_dict().items())
    assert not callback.is_prepared and not callback.is_converted
    assert callback.checkpoint_transforms() == ()
    with torch.no_grad():
        assert torch.equal(model.net(x), expected)

    # The same callback prepares and converts on the retry.
    _fit(model, loop, [callback], _make_loader())
    assert callback.is_prepared and callback.is_converted
    assert _types(model.net)["layers.0"] == "Int8DynActInt4WeightLinear"


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_resumed_fit_failing_before_its_first_update_hands_back_the_pre_resume_net(loop, tmp_path, monkeypatch):
    """Review of #526: a resume that fails before its first update is rolled
    back to the model it replaced (#507). That rollback must still tell QAT's
    on_train_end the fit trained nothing, or it converts the restored net."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    run = _fit(_make_model(), loop, [], _make_loader())
    torch.manual_seed(1)
    model = _make_model()
    before = _types(model.net)
    state = {key: value.clone() for key, value in model.net.state_dict().items()}
    callback = QATLifecycleCallback()

    with pytest.raises(RuntimeError, match="a later callback failed"):
        _fit(model, loop, [callback, _RaisesOnTrainBegin()], _make_loader(), n_epochs=2, resume_from_run_id=run.id)

    assert _types(model.net) == before
    assert all(torch.equal(value, state[key]) for key, value in model.net.state_dict().items())
    assert not callback.is_prepared and not callback.is_converted
    assert callback.checkpoint_transforms() == ()


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_fit_failing_after_an_update_still_converts(loop, tmp_path, monkeypatch):
    """Pins the other side of #526: once an update has trained the
    fake-quantized net, a failure keeps that training, converted as before."""
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = _make_model()
    callback = QATLifecycleCallback()

    with pytest.raises(RuntimeError, match="failed after an update"):
        _fit(model, loop, [callback, _RaisesAfterAnEpoch()], _make_loader())

    assert callback.is_prepared and callback.is_converted
    assert _types(model.net)["layers.0"] == "Int8DynActInt4WeightLinear"


# -------------------------------------------------------------------------
# QATConfig migration (FEAT-199): old checkpoints, plain tensors, floor
# -------------------------------------------------------------------------


class _LegacyQuantizerQAT(QATLifecycleCallback):
    """The callback as NNx shipped it before QATConfig: torchao's
    Int8DynActInt4WeightQATQuantizer prepares and converts. It records the
    same ("torchao_qat", 1) transform, so its LAST checkpoint is the
    checkpoint an earlier NNx release wrote."""

    def __init__(self) -> None:
        super().__init__()
        qat = pytest.importorskip("torchao.quantization.qat")
        if not hasattr(qat, "Int8DynActInt4WeightQATQuantizer"):
            pytest.skip("this torchao no longer ships Int8DynActInt4WeightQATQuantizer")
        self._legacy = qat.Int8DynActInt4WeightQATQuantizer(groupsize=self.groupsize)

    def on_train_begin(self, ctx) -> None:
        if not self.is_prepared:
            self._legacy.prepare(ctx.model.net)
            self.is_prepared = True

    def on_train_end(self, ctx) -> None:
        if self.is_prepared and not self.is_converted:
            self._legacy.convert(ctx.model.net)
            self.is_converted = True


def _qat_fit(callback: QATLifecycleCallback):
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64, 64])
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=DataLoader(_make_loader(n=32, seed=0).dataset, batch_size=16),
            optim=NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.0, weight_decay=0.0),
            overwrite_existing=True,
        ),
        callbacks=[callback],
        train_step_fn=qat_train_step_factory(),
        salt=type(callback).__name__,
    )
    return model, run


def _layout(net: torch.nn.Module) -> dict[str, tuple[type, torch.dtype, tuple[int, ...]]]:
    return {key: (type(value), value.dtype, tuple(value.shape)) for key, value in net.state_dict().items()}


def test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads(tmp_path, monkeypatch):
    """FEAT-199: a LAST checkpoint converted by Int8DynActInt4WeightQATQuantizer
    reloads through from_checkpoint and from_pretrained with the outputs it
    had, and holds the very keys, dtypes and shapes a QATConfig run writes."""
    from nnx.nn.enum.checkpoints import Checkpoints
    from nnx.nn.params.nn_checkpoint import NNCheckpoint, NNCheckpointTransform

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    legacy, run = _qat_fit(_LegacyQuantizerQAT())
    current, _ = _qat_fit(QATLifecycleCallback())
    assert _layout(legacy.net) == _layout(current.net)
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    assert checkpoint.transforms == (
        NNCheckpointTransform(name="torchao_qat", version=1, options={"qat_config": "8da4w", "groupsize": 32}),
    )
    legacy.save_pretrained(str(tmp_path / "hub"))
    probe = torch.randn(4, 32, generator=torch.Generator().manual_seed(1))
    legacy.net.eval()
    with torch.no_grad():
        expected = legacy.net(probe)
    for reloaded in (NNModel.from_checkpoint(checkpoint), NNModel.from_pretrained(str(tmp_path / "hub"))):
        reloaded.net.eval()
        with torch.no_grad():
            assert torch.equal(reloaded.net(probe), expected)


def test_the_converted_net_equals_the_legacy_quantizers(tiny_model):
    """FEAT-199: QATConfig plus the plain-tensor storage gives the converted
    net the legacy quantizer gave, bit for bit, with plain tensors only."""
    import copy

    class _Ctx:
        def __init__(self, model):
            self.model = model

    legacy = copy.deepcopy(tiny_model)
    callback = _LegacyQuantizerQAT()
    callback.on_train_begin(_Ctx(legacy))
    callback.on_train_end(_Ctx(legacy))
    current = QATLifecycleCallback()
    current.on_train_begin(_Ctx(tiny_model))
    current.on_train_end(_Ctx(tiny_model))
    assert _layout(tiny_model.net) == _layout(legacy.net)
    for key, value in tiny_model.net.state_dict().items():
        assert type(value) is torch.Tensor and torch.equal(value, legacy.net.state_dict()[key]), key
    probe = torch.randn(8, 32, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(tiny_model.net(probe), legacy.net(probe))


def test_qat_refuses_a_torchao_older_than_the_floor(monkeypatch):
    """FEAT-199: QATConfig needs torchao 0.17; an older install is named."""
    import torchao

    monkeypatch.setattr(torchao, "__version__", "0.16.0")
    for build in (QATLifecycleCallback, qat_train_step_factory):
        with pytest.raises(ImportError, match=r"QAT needs torchao>=0\.17 \(QATConfig\), found 0\.16\.0"):
            build()


def test_qat_without_torchao_names_the_extra(monkeypatch):
    import sys

    for name in ("torchao", "torchao.quantization", "torchao.quantization.qat"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r'^QAT needs torchao: pip install "thekaveh-nnx\[quantize\]"'):
        qat_train_step_factory(qat_config="8da4w")


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_qat_after_an_ema_is_refused_and_before_it_quantizes_the_average(loop, tmp_path, monkeypatch):
    """In the order [EMA, QAT] the biases were averaged and the int8 weights were the online ones."""
    from nnx import EMACallback, NNTrainerParams, Trainer, supervised_objective

    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)

    def fit(model, callbacks):
        optim = NNOptimParams.builder().sgd(max_lr=0.1).build()
        if loop == "nnmodel":
            return model.train(
                params=NNTrainParams(n_epochs=1, train_loader=_make_loader(), optim=optim), callbacks=callbacks
            )
        params = NNTrainerParams(n_epochs=1, train_loader=_make_loader(), optims={"main": optim})
        return Trainer(model).train(params=params, objective=supervised_objective(), callbacks=callbacks)

    torch.manual_seed(0)
    model = _make_model()
    with pytest.raises(ValueError, match=r"EMACallback is listed before \['QATLifecycleCallback'\]"):
        fit(model, [EMACallback(0.5), QATLifecycleCallback()])
    assert _types(model.net)["layers.0"] == "Linear" and not (tmp_path / "runs").exists()

    ema = EMACallback(0.5)
    fit(model, [QATLifecycleCallback(), ema])
    layer, averaged = model.net.layers[0], ema.teacher.module.layers[0]
    assert torch.equal(layer.bias, averaged.bias)
    dequantized = layer.weight * layer.scales.repeat_interleave(layer.groupsize, dim=1)
    assert (dequantized - averaged.weight).abs().max() <= layer.scales.max()  # rounded from the average
