"""Tests for ``nnx.quantize.quantize_int8`` — torchao PTQ INT8 weight-only.

torchao is an opt-in extra (``pip install thekaveh-nnx[quantize]``); the entire
module is skipped when it isn't importable so contributors who don't
install the extra still get a clean ``pytest -q``.
"""

from __future__ import annotations

import pickle
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNCheckpoint,
    NNIterationDataPoint,
    NNModel,
    NNModelParams,
    NNParams,
    NNTransformerParams,
    quantize_int8,
)
from nnx.peft import PrefixTuner, apply_ia3_to, apply_lora_to

# Skip the whole module when torchao is unavailable. quantize_int8 itself
# raises a clear ImportError; running the rest of the suite without
# torchao still has value (just not these tests).
pytest.importorskip("torchao")


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------


def _make_model(hidden_dims: list[int] | None = None) -> NNModel:
    """Build a small classifier. Hidden dims default to [64, 64] so the
    per-channel int8 layout actually shrinks the state-dict — at
    very small dims the per-channel scales dominate and ``pickle.dumps``
    of the quantized state-dict can be larger than the FP32 one."""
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


@pytest.fixture
def tiny_model() -> NNModel:
    torch.manual_seed(0)
    return _make_model()


# The process-wide settings torchao's recommended_inductor_config_setter()
# changes (FIX-060, #527). The fp32_precision attributes are absent before
# torch 2.9, and a torch release may drop an inductor flag, so a setting this
# torch lacks reads as None.
_INDUCTOR_FLAGS = (
    "coordinate_descent_tuning",
    "coordinate_descent_check_all_directions",
    "force_fuse_int_mm_with_mul",
)


def _matmul_backends() -> dict[str, object]:
    """The backends with a per-backend fp32 precision (``mkldnn.matmul`` is
    absent on older torch)."""
    backends = {
        "cuda.matmul": torch.backends.cuda.matmul,
        "mkldnn.matmul": getattr(torch.backends.mkldnn, "matmul", None),
    }
    return {name: backend for name, backend in backends.items() if backend is not None}


def _global_settings() -> dict[str, object]:
    import torch._inductor.config as inductor

    backends = _matmul_backends()
    return {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        **{
            f"{name}.fp32_precision": getattr(backends.get(name), "fp32_precision", None)
            for name in ("cuda.matmul", "mkldnn.matmul")
        },
        **{f"inductor.{flag}": getattr(inductor, flag, None) for flag in _INDUCTOR_FLAGS},
    }


@pytest.fixture(autouse=True)
def _no_test_changes_global_settings():
    """Per-test probe: no test in this module leaves the matmul precision or
    the inductor flags changed, so a later test (or a later module in the
    same worker) never inherits them."""
    before = _global_settings()
    yield
    assert _global_settings() == before, "this test changed process-wide matmul / inductor settings"


# -------------------------------------------------------------------------
# Core behavior
# -------------------------------------------------------------------------


def test_quantize_int8_returns_new_nnmodel(tiny_model):
    """The function returns a fresh NNModel — not the same instance and
    not just the underlying net."""
    m_q = quantize_int8(tiny_model)
    assert isinstance(m_q, NNModel)
    assert m_q is not tiny_model
    assert m_q.net is not tiny_model.net


def test_quantize_int8_preserves_output_shape(tiny_model):
    """Forward shape unchanged — quantized weights are a drop-in replacement."""
    x = torch.randn(4, 32)
    m_q = quantize_int8(tiny_model)
    out_orig = tiny_model.net(x)
    out_quant = m_q.net(x)
    assert out_orig.shape == out_quant.shape == (4, 3)


def test_quantize_int8_does_not_mutate_original(tiny_model):
    """The original NNModel's net.state_dict() must contain plain
    ``torch.Tensor`` weights after quantization — torchao operates on a
    deep-copy under the hood."""
    pre_types = {k: type(v) for k, v in tiny_model.net.state_dict().items()}
    quantize_int8(tiny_model)  # discard the result
    post_types = {k: type(v) for k, v in tiny_model.net.state_dict().items()}
    assert pre_types == post_types, "quantize_int8 mutated the source model's state-dict"
    # Plain forward on the original still works (weights still FP32).
    out = tiny_model.net(torch.randn(2, 32))
    assert out.shape == (2, 3)


def _saved_global_settings() -> list[tuple[object, str, object]]:
    """``(target, name, value)`` for the inductor flags and per-backend fp32
    precisions this torch has (any it lacks is skipped)."""
    import torch._inductor.config as inductor

    saved = [
        (backend, "fp32_precision", backend.fp32_precision)
        for backend in _matmul_backends().values()
        if hasattr(backend, "fp32_precision")
    ]
    for flag in ("fx_graph_cache", "triton.unique_kernel_names", *_INDUCTOR_FLAGS):
        if hasattr(inductor, flag):
            saved.append((inductor, flag, getattr(inductor, flag)))
    return saved


def _restore_global_settings_at_teardown(request) -> None:
    """Put back the inductor flags and the per-backend fp32 precisions at
    teardown. ``torch.set_float32_matmul_precision`` rewrites the per-backend
    values (``"highest"`` gives ``"ieee"``, not ``"none"``), so restoring the
    global one alone does not round-trip them. Not through ``monkeypatch``:
    torch serves these attributes through ``__getattr__``, which pytest 9.2's
    ``monkeypatch`` records as absent, so its undo deletes them (removing the
    inductor config entry for the rest of the process)."""
    saved = _saved_global_settings()

    def restore() -> None:
        for target, name, value in saved:
            setattr(target, name, value)

    request.addfinalizer(restore)


def test_quantize_int8_leaves_matmul_precision_and_inductor_flags_unchanged(request, tiny_model):
    """FIX-060 (#527): torchao's default ``set_inductor_config=True`` set the
    float32 matmul precision to ``"high"`` (TF32 on capable hardware, so later
    runs recorded TF32 as enabled) and five inductor flags, for the rest of
    the process. The baseline is pinned here, so the test fails even when an
    earlier test in the worker already leaked the changed values."""
    import torch._inductor.config as inductor

    _restore_global_settings_at_teardown(request)
    prior = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for flag in _INDUCTOR_FLAGS:
            if hasattr(inductor, flag):
                setattr(inductor, flag, False)
        before = _global_settings()
        quantize_int8(tiny_model)
        assert _global_settings() == before
    finally:
        torch.set_float32_matmul_precision(prior)


def test_quantize_int8_is_bitwise_equal_to_torchaos_default_config(request, tiny_model):
    """Not touching the global settings changes nothing in the result: the
    weights' int8 data, scales and the outputs equal those of torchao's
    default ``Int8WeightOnlyConfig(version=2)``, run here with its global
    side effects undone afterwards."""
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    reference = deepcopy(tiny_model.net)
    _restore_global_settings_at_teardown(request)
    prior = torch.get_float32_matmul_precision()
    try:
        quantize_(reference, Int8WeightOnlyConfig(version=2))
    finally:
        torch.set_float32_matmul_precision(prior)
    m_q = quantize_int8(tiny_model)

    ours, theirs = m_q.net.state_dict(), reference.state_dict()
    assert ours.keys() == theirs.keys()
    for key, value in ours.items():
        names = value.__tensor_flatten__()[0] if hasattr(value, "__tensor_flatten__") else []
        for name in names:
            assert torch.equal(getattr(value, name), getattr(theirs[key], name)), (key, name)
        if not names:
            assert torch.equal(value, theirs[key]), key
    x = torch.randn(16, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(m_q.net(x), reference(x))


def test_settings_probe_skips_an_inductor_flag_this_torch_lacks(monkeypatch):
    """A flag a torch release removed reads as None and is never saved, so
    neither the per-test probe nor the teardown restore raises on it."""
    import torch._inductor.config as inductor

    removed = "flag_a_torch_release_removed"
    assert not hasattr(inductor, removed)
    monkeypatch.setattr(sys.modules[__name__], "_INDUCTOR_FLAGS", (*_INDUCTOR_FLAGS, removed))
    assert _global_settings()[f"inductor.{removed}"] is None
    assert removed not in [name for _, name, _ in _saved_global_settings()]


def test_teardown_restore_sets_each_setting_back_and_never_deletes_one():
    """The restore puts every saved setting back to its exact value and leaves
    it defined (pytest 9.2's ``monkeypatch`` undo deleted torch's inductor
    config entries)."""
    import torch._inductor.config as inductor

    finalizers: list = []
    _restore_global_settings_at_teardown(SimpleNamespace(addfinalizer=finalizers.append))
    saved = _saved_global_settings()
    assert any(target is inductor and isinstance(value, bool) for target, _, value in saved)  # not vacuous
    try:
        for target, name, value in saved:
            if isinstance(value, bool):
                setattr(target, name, not value)
    finally:
        (restore,) = finalizers
        restore()
    assert [(target, name, getattr(target, name, "<deleted>")) for target, name, _ in saved] == saved


def test_quantize_int8_replaces_linear_weights_with_quantized_tensor(tiny_model):
    """Every Linear weight in the quantized copy must be a torchao-quantized
    tensor (not a plain ``torch.nn.Parameter``). torchao ships several
    concrete subclasses across config versions (``AffineQuantizedTensor``
    in v1, ``Int8Tensor`` in v2); both live under the ``torchao``
    package, so we identify quantized weights structurally by their
    module path rather than by importing a specific class."""
    m_q = quantize_int8(tiny_model)
    linear_weights = [(n, m.weight) for n, m in m_q.net.named_modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear_weights) > 0, "test model has no Linear layers"
    for n, w in linear_weights:
        cls = type(w)
        assert cls.__module__.startswith("torchao"), (
            f"Linear weight at {n!r} is {cls.__module__}.{cls.__name__}, expected a torchao-quantized tensor subclass"
        )


def test_quantize_int8_preserves_attached_attrs(tiny_model):
    """Non-net attributes (params, net_params, device, loss_fn) carry over."""
    m_q = quantize_int8(tiny_model)
    assert m_q.params is tiny_model.params
    assert m_q.net_params is tiny_model.net_params
    assert m_q.device == tiny_model.device
    # loss_fn is reused (same instance) — quantize_int8 doesn't rebuild it.
    assert m_q.loss_fn is tiny_model.loss_fn


# -------------------------------------------------------------------------
# Accuracy: output stays close to FP32 (small bounded delta)
# -------------------------------------------------------------------------


def test_quantize_int8_output_close_to_fp32(tiny_model):
    """Int8 weight-only PTQ should keep outputs close to FP32 — large
    drift would mean the quantization is broken. The tolerance is
    deliberately loose: per-channel int8 has a real rounding error,
    but it should still be a small fraction of the activation magnitude
    on a randomly-initialized net."""
    torch.manual_seed(0)
    x = torch.randn(16, 32)
    m_q = quantize_int8(tiny_model)
    with torch.no_grad():
        out_fp = tiny_model.net(x)
        out_q = m_q.net(x)
    # Allow up to ~5% relative L2 deviation.
    rel = (out_fp - out_q).norm() / (out_fp.norm() + 1e-9)
    assert rel < 0.05, f"quantized output drifted too far from FP32: rel={rel:.4f}"


# -------------------------------------------------------------------------
# Size reduction: quantized state-dict pickles smaller than FP32 state-dict
# -------------------------------------------------------------------------


def test_quantize_int8_reduces_pickle_size(tiny_model):
    """At dim >= 64, the per-channel int8 layout is meaningfully smaller
    than the FP32 state-dict — confirms the storage benefit."""
    m_q = quantize_int8(tiny_model)
    fp_bytes = len(pickle.dumps(tiny_model.net.state_dict()))
    q_bytes = len(pickle.dumps(m_q.net.state_dict()))
    assert q_bytes < fp_bytes, f"quantized state-dict ({q_bytes} B) not smaller than FP32 ({fp_bytes} B)"


def test_quantize_int8_nncheckpoint_round_trip_smaller(tiny_model, tmp_path):
    """NNCheckpoint.to_file (pickle path) writes the quantized state-dict
    smaller than the FP32 equivalent. Mirrors the on-disk size benefit
    callers will see in practice."""
    m_q = quantize_int8(tiny_model)

    # Build a minimal idp + the same model/net params for both checkpoints.
    # NNEvaluationDataPoint requires the four sklearn-computed core metrics;
    # use NNEvaluationDataPoint.of with a single-element prediction so the
    # idp is structurally valid without us hand-rolling the field set.
    import numpy as np

    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint

    edp = NNEvaluationDataPoint.of(Y=np.array([0]), Y_hat=np.array([0]))
    idp = NNIterationDataPoint(
        iter_idx=0,
        epoch_idx=0,
        batch_idx=0,
        train_edp=edp,
        lr=1e-3,
    )

    orig_path = tmp_path / "orig.pt"
    quant_path = tmp_path / "quant.pt"
    NNCheckpoint(
        idp=idp,
        model_params=tiny_model.params,
        net_params=tiny_model.net_params,
        net_state=tiny_model.net.state_dict(),
    ).to_file(str(orig_path))
    NNCheckpoint(
        idp=idp,
        model_params=m_q.params,
        net_params=m_q.net_params,
        net_state=m_q.net.state_dict(),
    ).to_file(str(quant_path))

    assert orig_path.exists() and quant_path.exists()
    assert quant_path.stat().st_size < orig_path.stat().st_size, (
        f"quantized checkpoint ({quant_path.stat().st_size} B) not smaller than FP32 ({orig_path.stat().st_size} B)"
    )


# -------------------------------------------------------------------------
# ONNX export sanity — the quantized model still exports cleanly.
# -------------------------------------------------------------------------


def test_quantized_model_onnx_exports(tiny_model, tmp_path):
    """The quantized NNModel must round-trip through NNModel.to_onnx
    cleanly — torchao's AffineQuantizedTensor falls back to dequantized
    matmul during the trace, so the exported ONNX is FP32 with the
    quantized weights baked in. The contract for callers is: 'quantize,
    then export' works."""
    m_q = quantize_int8(tiny_model)
    onnx_path = tmp_path / "quantized.onnx"
    m_q.to_onnx(str(onnx_path), example_input=torch.randn(1, 32))
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


# -------------------------------------------------------------------------
# Deep-copy isolation — mutating the quantized model doesn't affect original.
# -------------------------------------------------------------------------


def test_quantize_int8_quantized_net_isolated_from_original(tiny_model):
    """Modifying the quantized model's net after quantization must not
    bleed back into the original — confirms the deep-copy boundary."""
    m_q = quantize_int8(tiny_model)
    # Snapshot the original's biases (those stay as plain Parameters
    # post-quantize since Int8WeightOnlyConfig only rewrites .weight).
    orig_bias = tiny_model.net.layers[0].bias.detach().clone()
    with torch.no_grad():
        m_q.net.layers[0].bias.fill_(99.0)
    assert torch.equal(tiny_model.net.layers[0].bias.detach(), orig_bias), (
        "mutating quantized model's bias leaked back into the original"
    )


# -------------------------------------------------------------------------
# Larger smoke: a slightly bigger model still works end-to-end.
# -------------------------------------------------------------------------


def test_quantize_int8_larger_model_predict_round_trip():
    """End-to-end: build a deeper classifier, quantize, run predict()
    via the public API, confirm it returns the expected PredictResult shape."""
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[128, 128, 64])
    m_q = quantize_int8(model)
    import numpy as np

    X = np.random.RandomState(0).randn(8, 32).astype(np.float32)
    result = m_q.predict(X)
    assert result.logits.shape == (8, 3)
    assert result.classes.shape == (8,)


# -------------------------------------------------------------------------
# Error path — opt-in extra missing.
# -------------------------------------------------------------------------


def test_quantize_int8_clear_error_when_torchao_missing(monkeypatch, tiny_model):
    """Simulate torchao being uninstalled and confirm the error message
    points the user at the right pip extra. ``None`` in ``sys.modules`` is
    how a missing package looks to ``importlib``, which ``require`` uses
    (a ``builtins.__import__`` patch does not reach it)."""
    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    with pytest.raises(ImportError, match=r"thekaveh-nnx\[quantize\]"):
        quantize_int8(tiny_model)


def test_quantize_int8_keeps_the_error_of_a_broken_torchao(monkeypatch, tiny_model):
    """torchao is installed but one of its own modules fails to import: that
    error propagates instead of an instruction to install the extra."""
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    with pytest.raises(ModuleNotFoundError) as raised:
        quantize_int8(tiny_model)
    assert "thekaveh-nnx" not in str(raised.value)


# -------------------------------------------------------------------------
# State-dict structural sanity — keys unchanged, only weight value differs.
# -------------------------------------------------------------------------


def test_quantize_int8_keeps_state_dict_keys(tiny_model):
    """The quantized state-dict must have the same keys as the original
    — Int8WeightOnlyConfig rewrites the .weight tensor in place; it
    does NOT add scale/zero-point top-level keys (those live inside the
    AffineQuantizedTensor's own __tensor_flatten__)."""
    m_q = quantize_int8(tiny_model)
    assert set(m_q.net.state_dict().keys()) == set(tiny_model.net.state_dict().keys())


def test_quantize_int8_idempotent_via_deepcopy(tiny_model):
    """Calling quantize_int8 twice on the same FP32 source must each
    return a valid quantized model — the first call must not have
    mutated the source. Guards against a regression where the deep-copy
    is dropped 'for efficiency'."""
    m_q1 = quantize_int8(tiny_model)
    m_q2 = quantize_int8(tiny_model)
    x = torch.randn(2, 32)
    # Both quantized models produce the same shape; weights came from the
    # same FP32 source so outputs are bit-identical.
    with torch.no_grad():
        o1 = m_q1.net(x)
        o2 = m_q2.net(x)
    assert torch.equal(o1, o2)


def test_quantize_int8_preserves_eval_mode_train_mode_toggle(tiny_model):
    """Standard nn.Module .train() / .eval() must still toggle on the
    quantized net (the AffineQuantizedTensor doesn't override .training)."""
    m_q = quantize_int8(tiny_model)
    m_q.net.eval()
    assert all(not m.training for m in m_q.net.modules())
    m_q.net.train()
    assert m_q.net.training


# -------------------------------------------------------------------------
# FIX-017: the quantized wrapper keeps the caller's NNModel subtype
# -------------------------------------------------------------------------


class _TaggedModel(NNModel):
    """Ordinary subclass with an overridden method and an extra attribute."""

    def label(self) -> str:
        return self.tag  # type: ignore[attr-defined]

    def predict(self, X):  # type: ignore[override]
        result = super().predict(X)
        self.last_n = len(result.classes)
        return result


def test_quantize_int8_preserves_custom_subclass():
    """`quantize_int8` must return a sibling of the caller's subtype (methods,
    overrides and custom attributes intact), with a distinct wrapper and a
    distinct quantized net, while params/net_params/loss_fn stay shared and
    the source network stays FP32 and value-identical."""
    torch.manual_seed(0)
    model = _TaggedModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    model.tag = "original-subtype"
    source_values = {n: p.detach().clone() for n, p in model.net.named_parameters()}
    source_types = {n: type(p) for n, p in model.net.named_parameters()}

    quantized = quantize_int8(model)

    assert type(quantized) is _TaggedModel
    assert quantized.label() == "original-subtype"
    assert quantized is not model and quantized.net is not model.net
    assert quantized.params is model.params
    assert quantized.net_params is model.net_params
    assert quantized.loss_fn is model.loss_fn
    quantized.predict(torch.randn(3, 4))
    assert quantized.last_n == 3  # overridden method ran on the quantized wrapper
    assert not hasattr(model, "last_n")  # …and did not leak onto the source

    for n, p in model.net.named_parameters():
        assert type(p) is source_types[n] is torch.nn.Parameter, n
        assert torch.equal(p.detach(), source_values[n]), n
    assert all(
        type(m.weight).__module__.startswith("torchao")
        for m in quantized.net.modules()
        if isinstance(m, torch.nn.Linear)
    )


# -------------------------------------------------------------------------
# Release review: adapters on an int8-quantized base
# -------------------------------------------------------------------------


def _quantized_transformer() -> NNModel:
    torch.manual_seed(0)
    model = NNModel(
        net_params=NNTransformerParams(
            input_dim=50,
            output_dim=50,
            dropout_prob=0.0,
            activation=Activations.RELU,
            n_heads=2,
            vocab_size=50,
            n_layers=2,
            d_model=16,
            max_seq_len=16,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    return quantize_int8(model)


@pytest.mark.parametrize("adapter", ["lora", "ia3", "prefix"])
def test_adapters_compose_with_an_int8_quantized_base(adapter):
    """QLoRA-style composition, as in 0.2.3: the adapter's tensors take the
    quantized weight's dtype and device without asking torchao's int8
    weight tensor to allocate them (it implements no ``new_empty`` /
    ``new_zeros`` / ``new_ones``)."""
    net = _quantized_transformer().net
    tokens = torch.randint(0, 50, (2, 6))
    if adapter == "prefix":
        tuner = PrefixTuner(net, n_prefix=2)
        out = tuner(tokens)
        trained = {name: p for name, p in tuner.named_parameters() if name.startswith("prefix_")}
    else:
        wrapped = apply_lora_to(net, "*w_qkv", r=4) if adapter == "lora" else apply_ia3_to(net, "*w_qkv")
        assert wrapped == 2
        out = net(tokens)
        trained = {name: p for name, p in net.named_parameters() if "lora_" in name or name.endswith(".scaling")}
    out.float().sum().backward()

    assert trained
    for name, p in trained.items():
        assert p.dtype == torch.float32 and p.device.type == "cpu", name
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_save_pretrained_refuses_quantized_weights_before_writing(tiny_model, tmp_path):
    """safetensors cannot store torchao's quantized tensor subclasses: the
    refusal comes before the directory exists (it failed midway, leaving an
    empty directory)."""
    pytest.importorskip("huggingface_hub")
    q = quantize_int8(tiny_model)
    target = tmp_path / "qdir"
    with pytest.raises(ValueError, match="quantized tensor"):
        q.save_pretrained(target)
    assert not target.exists()


# -------------------------------------------------------------------------
# FIX-056 (#523): DoRA refuses an int8 base
# -------------------------------------------------------------------------


def _int8_linear() -> torch.nn.Linear:
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 64)
    quantize_(torch.nn.Sequential(lin), Int8WeightOnlyConfig(version=2, set_inductor_config=False))
    return lin


def test_dora_refuses_an_int8_base_before_freezing_it():
    """It raised torchao's NotImplementedError (aten.linalg_vector_norm)
    after freezing the base, leaving its bias frozen."""
    from nnx.peft import DoRALinear, apply_dora_to

    lin = _int8_linear()
    assert lin.bias.requires_grad
    with pytest.raises(TypeError, match="quantized weight.*Use LoRA"):
        DoRALinear(lin, r=4)
    assert lin.bias.requires_grad and lin.training
    net = torch.nn.Sequential(lin)
    with pytest.raises(TypeError, match="quantized weight.*Use LoRA"):
        apply_dora_to(net, "0", r=4)
    assert net[0] is lin and lin.bias.requires_grad


def _adapted(apply) -> NNModel:
    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64])
    apply(model.net, "layers.0", r=4)
    return model


def test_a_quantized_dora_model_fails_at_forward_with_an_actionable_error():
    """``quantize_int8(m).predict`` raised torchao's NotImplementedError
    (aten.add.Tensor); LoRA's line is unchanged."""
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    from nnx.peft import apply_dora_to

    X = torch.randn(8, 32, generator=torch.Generator().manual_seed(0))
    quantize_int8(_adapted(apply_lora_to)).predict(X)
    with pytest.raises(TypeError, match="DoRA's base now has a weight of type .*Use LoRA"):
        quantize_int8(_adapted(apply_dora_to)).predict(X)
    net = _adapted(apply_dora_to).net
    quantize_(net, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
    with pytest.raises(TypeError, match="DoRA's base now has a weight of type .*Use LoRA"):
        net(X)


def test_quantize_int8_shares_a_materialized_lazy_modules_params():
    """A lazy module materialized by a direct call, params not read yet: the
    sibling and the original still share one params, describing the
    original's net (#562)."""
    from nnx import RuntimeModule

    torch.manual_seed(0)
    model = NNModel(
        module=torch.nn.Sequential(torch.nn.LazyLinear(8), torch.nn.ReLU(), torch.nn.Linear(8, 2)),
        params=NNModelParams(loss=Losses.CROSS_ENTROPY),
    )
    model.net(torch.zeros(1, 4))
    quantized = quantize_int8(model)
    assert quantized.params is model.params
    assert model.params.net == RuntimeModule.of(model.net)


def test_quantize_int8_refuses_a_kept_prune_mask():
    """The copy's every forward failed: MaskedLinear multiplies the weight by
    its mask, which torchao's int8 tensor does not support."""
    from nnx.prune import bake_masks, magnitude_prune

    torch.manual_seed(0)
    model = _make_model(hidden_dims=[64])
    magnitude_prune(model, 0.5, keep_mask=True, layer_pattern="layers.0")
    X = torch.randn(8, 32)
    before = model.net(X).detach()
    with pytest.raises(
        ValueError, match=r"quantize_int8: layers\.0 carries a kept prune mask \(MaskedLinear\).*bake_masks\(model\)"
    ):
        quantize_int8(model)
    assert torch.equal(model.net(X), before)
    bake_masks(model)
    quantize_int8(model).predict(X)
