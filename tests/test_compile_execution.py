"""FEAT-029: opt-in torch.compile of the built-in FP32 training forward."""

from __future__ import annotations

import copy
import json
import os
from dataclasses import replace

import pytest
import torch
import yaml

from nnx import (
    Activations,
    Checkpoints,
    CompileFailed,
    CompileRecord,
    CompileSpec,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
)
from nnx.compilation import _CompileSession
from nnx.distributed import writer_only
from nnx.nn.callbacks import Callback
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_run import NNRun
from nnx.nn.params.nn_transformer_params import NNTransformerParams
from nnx.peft import apply_lora_to
from nnx.provenance import ExperimentManifest

FAST = CompileSpec(backend="aot_eager")  # dynamo + AOTAutograd, no C++ toolchain
RTOL, ATOL = 1e-5, 1e-6


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _feed_fwd(**model_kwargs) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, **model_kwargs),
    )


def _transformer() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            ffn_mult=2,
            max_seq_len=8,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _checkpointed(**dropout) -> NNModel:
    model = _transformer()
    return NNModel(net_params=replace(model.net_params, activation_checkpointing=True, **dropout), params=model.params)


def _ff_batches():
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(8, 4, generator=generator)
    y = torch.randint(0, 3, (8,), generator=generator)
    return [(X, y)]


def _lm_batches():
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (4, 6), generator=generator)
    return [(tokens, torch.roll(tokens, -1, dims=1))]


def _params(batches, **kwargs) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=kwargs.pop("n_epochs", 1),
        train_loader=batches,
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        overwrite_existing=True,
        **kwargs,
    )


def _break_graph(model: NNModel) -> None:
    """A deliberate graph break in every forward of model.net."""
    model.net.register_forward_pre_hook(lambda module, args: torch._dynamo.graph_break())


@pytest.fixture
def attempts(monkeypatch):
    """Every attempt record written (a failed first epoch leaves no run directory behind)."""
    import nnx.provenance as provenance

    written: list = []
    original = provenance._write_json

    def spy(path, value):
        if os.path.basename(path) == provenance.ATTEMPT_FILE:
            written.append(json.loads(json.dumps(value)))
        return original(path, value)

    monkeypatch.setattr(provenance, "_write_json", spy)
    return written


def _assert_same_weights(a: NNModel, b: NNModel) -> None:
    for name, tensor in a.net.state_dict().items():
        torch.testing.assert_close(b.net.state_dict()[name], tensor, rtol=RTOL, atol=ATOL)


class SessionSpy(Callback):
    """Records, per epoch, the model's compile session and the optimizer's parameters."""

    def __init__(self) -> None:
        self.sessions: list = []
        self.optimizer_params: list = []

    def on_epoch_end(self, ctx) -> None:
        self.sessions.append(ctx.model._compile_session)
        self.optimizer_params.append([id(p) for group in ctx.optimizer.param_groups for p in group["params"]])


# ---------------- disabled / enabled ----------------


def test_disabled_stays_eager_and_records_nothing():
    model, spy = _feed_fwd(), SessionSpy()
    run = model.train(params=_params(_ff_batches()), callbacks=[spy])
    assert spy.sessions == [None] and run.compile is None
    with open(os.path.join("runs", run.id, "metadata.yaml"), encoding="utf-8") as handle:
        assert "compile" not in yaml.safe_load(handle)
    state = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
    assert state is not None and state["compile"] is None


def test_enabled_records_backend_options_version_and_policy():
    model, spy = _feed_fwd(), SessionSpy()
    run = model.train(params=_params(_ff_batches()), callbacks=[spy], compile=FAST)
    assert isinstance(spy.sessions[0], _CompileSession) and model._compile_session is None
    record = run.compile
    assert isinstance(record, CompileRecord)
    assert (record.backend, record.on_failure, record.effective) == ("aot_eager", "error", "compiled")
    assert record.options == {"mode": None, "fullgraph": False, "dynamic": None}
    assert record.torch_version == torch.__version__ and record.capture == "full" and record.restart is None
    # the optimizer owns model.net's own parameters, not a wrapper's
    assert spy.optimizer_params[0] == [id(p) for p in model.net.parameters()]


def test_compile_is_not_part_of_the_run_id():
    eager = _feed_fwd().train(params=_params(_ff_batches()))
    compiled = _feed_fwd().train(params=_params(_ff_batches()), compile=FAST)
    assert eager.id == compiled.id


# ---------------- parity (the advertised inductor backend) ----------------


@pytest.mark.parametrize(
    ("make", "batches"), [(_feed_fwd, _ff_batches), (_transformer, _lm_batches)], ids=["feed_fwd", "transformer"]
)
def test_inductor_matches_eager_logits_and_one_sgd_update(make, batches):
    eager, compiled = make(), make()
    tokens = batches()[0][0]
    session = _CompileSession(compiled.net, CompileSpec())
    with torch.no_grad():
        torch.testing.assert_close(session.forward(tokens), eager.net(tokens), rtol=RTOL, atol=ATOL)
    assert session.record.effective == "compiled" and session.record.backend == "inductor"
    torch._dynamo.reset()

    eager.train(params=_params(batches()))
    run = compiled.train(params=_params(batches()), compile=CompileSpec())
    assert run.compile.effective == "compiled" and run.compile.capture == "full"
    _assert_same_weights(eager, compiled)


def test_a_graph_break_is_partial_capture_but_fullgraph_rejects_it():
    eager, partial = _feed_fwd(), _feed_fwd()
    _break_graph(partial)
    run = partial.train(params=_params(_ff_batches()), compile=FAST)
    assert run.compile.effective == "compiled" and run.compile.capture == "partial" and run.compile.graph_breaks >= 1
    eager.train(params=_params(_ff_batches()))
    _assert_same_weights(eager, partial)

    torch._dynamo.reset()
    strict = _feed_fwd()
    _break_graph(strict)
    with pytest.raises(CompileFailed) as caught:
        strict.train(params=_params(_ff_batches()), compile=CompileSpec(backend="aot_eager", fullgraph=True))
    assert caught.value.record.effective == "failed"
    assert caught.value.record.restart["phase"] == "train" and caught.value.record.restart["batch"] == 0
    assert isinstance(caught.value.__cause__, torch._dynamo.exc.Unsupported)
    # the failed forward ran before any update
    _assert_same_weights(_feed_fwd(), strict)


def test_a_lazy_model_in_the_process_adds_no_guard_or_recompile_to_a_compiled_fit():
    """Wrapping a pending lazy module installs NNx's process-wide count of
    module registrations. A compiled forward that builds a container
    (FeedFwd slices its ModuleList) traces past it: no guard on the count,
    so no recompile at each call."""
    from nnx.models import _REGISTRATION_HOOK

    lazy = NNModel(module=torch.nn.Sequential(torch.nn.LazyLinear(3)), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert lazy.params.net is not None and _REGISTRATION_HOOK
    generator = torch.Generator().manual_seed(0)
    batches = [
        (torch.randn(8, 4, generator=generator), torch.randint(0, 3, (8,), generator=generator)) for _ in range(4)
    ]
    spec = CompileSpec(backend="aot_eager", fullgraph=True)
    run = _feed_fwd().train(params=_params(batches, n_epochs=3), compile=spec)
    assert run.compile.effective == "compiled" and run.compile.capture == "full" and run.compile.graph_breaks == 0


def test_restart_eager_reruns_only_the_forward_and_records_it():
    eager, restarted = _feed_fwd(), _feed_fwd()
    _break_graph(restarted)
    run = restarted.train(
        params=_params(_ff_batches(), n_epochs=2),
        compile=CompileSpec(backend="aot_eager", fullgraph=True, on_failure="eager"),
    )
    assert run.compile.effective == "eager" and run.compile.graph_breaks is None
    assert run.compile.restart["error"] == "Unsupported"
    assert (run.compile.restart["phase"], run.compile.restart["epoch"], run.compile.restart["batch"]) == ("train", 0, 0)
    eager.train(params=_params(_ff_batches(), n_epochs=2))
    _assert_same_weights(eager, restarted)  # each update applied exactly once


def test_a_failure_after_the_optimizer_mutated_is_never_replayed(monkeypatch, attempts):
    model = _feed_fwd()
    before = copy.deepcopy(model.net.state_dict())
    original_step = torch.optim.SGD.step
    calls = []

    def step_then_fail(self, *args, **kwargs):
        original_step(self, *args, **kwargs)
        calls.append(1)
        raise torch._dynamo.exc.TorchRuntimeError("injected after the update")

    monkeypatch.setattr(torch.optim.SGD, "step", step_then_fail)
    manifest = ExperimentManifest.for_model(model, train=_params(_ff_batches()))
    with pytest.raises(torch._dynamo.exc.TorchRuntimeError, match="injected"):
        model.train(
            params=_params(_ff_batches()),
            compile=CompileSpec(backend="aot_eager", on_failure="eager"),
            provenance=manifest,
        )
    assert calls == [1]  # one update, not replayed eagerly
    reference = _feed_fwd()
    reference.net.load_state_dict(before)
    one_step = torch.optim.SGD(reference.net.parameters(), lr=0.1)
    X, y = _ff_batches()[0]
    torch.nn.functional.cross_entropy(reference.net(X), y).backward()
    original_step(one_step)
    _assert_same_weights(reference, model)
    attempt = attempts[-1]
    assert attempt["status"] == "failed" and attempt["compile"]["effective"] == "compiled"
    assert attempt["compile"]["restart"] is None


def test_a_failed_compile_attempt_never_reports_success(attempts):
    model = _feed_fwd()
    _break_graph(model)
    manifest = ExperimentManifest.for_model(model, train=_params(_ff_batches()))
    with pytest.raises(CompileFailed):
        model.train(
            params=_params(_ff_batches()),
            compile=CompileSpec(backend="aot_eager", fullgraph=True),
            provenance=manifest,
        )
    assert attempts[0]["status"] == "running" and attempts[0]["compile"]["effective"] == "pending"
    attempt = attempts[-1]
    assert attempt["status"] == "failed" and attempt["compile"]["effective"] == "failed"
    assert attempt["error"]["type"] == "CompileFailed"
    assert all(record["compile"]["effective"] != "compiled" for record in attempts)
    # nothing was committed: the empty reservation is released
    assert not os.path.exists("runs") or not [name for name in os.listdir("runs") if not name.startswith(".")]


# ---------------- records agree everywhere ----------------


@pytest.mark.parametrize("restart", [False, True], ids=["compiled", "restart-eager"])
def test_requested_and_effective_state_agree_across_run_checkpoint_and_provenance(restart):
    model = _feed_fwd()
    spec = CompileSpec(backend="aot_eager")
    if restart:
        _break_graph(model)
        spec = CompileSpec(backend="aot_eager", fullgraph=True, on_failure="eager")
    params = _params(_ff_batches(), n_epochs=2)
    run = model.train(params=params, compile=spec, provenance=ExperimentManifest.for_model(model, train=params))
    expected = run.compile.record()
    assert expected["effective"] == ("eager" if restart else "compiled")
    assert (expected["restart"] is not None) is restart
    assert NNRun.load(run.id).compile.record() == expected
    state = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
    assert state is not None and state["compile"] == expected
    with open(os.path.join("runs", run.id, "attempt.json"), encoding="utf-8") as handle:
        attempt = json.load(handle)
    assert attempt["status"] == "completed" and attempt["compile"] == expected
    assert run.provenance is not None and run.provenance.attempt.compile == expected


# ---------------- the canonical module survives ----------------


def test_checkpoints_hold_eager_keys_and_reload_eagerly():
    model = _feed_fwd()
    run = model.train(params=_params(_ff_batches()), compile=FAST)
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None
    assert not [key for key in checkpoint.net_state if "_orig_mod" in key]
    assert set(checkpoint.net_state) == set(model.net.state_dict())
    reloaded = NNModel.from_checkpoint(checkpoint)
    assert type(reloaded.net) is type(model.net) and reloaded._compile_session is None
    X = _ff_batches()[0][0]
    with torch.no_grad():
        torch.testing.assert_close(reloaded.net(X), model.net(X))
    # run views never name the wrapper
    views = [str(run), run._repr_html_(), json.dumps(run.state(), default=str)]
    with open(os.path.join("runs", run.id, "metadata.yaml"), encoding="utf-8") as handle:
        views.append(handle.read())
    for view in views:
        assert "_orig_mod" not in view and "OptimizedModule" not in view


def test_resume_rebuilds_the_wrapper():
    model = _feed_fwd()
    first, second = SessionSpy(), SessionSpy()
    run = model.train(params=_params(_ff_batches()), callbacks=[first], compile=FAST)
    resumed = _feed_fwd()
    resumed_run = resumed.train(
        params=_params(_ff_batches(), n_epochs=1, resume_from_run_id=run.id), callbacks=[second], compile=FAST
    )
    assert second.sessions[0] is not first.sessions[0]
    assert second.sessions[0]._net is resumed.net and resumed_run.compile.effective == "compiled"
    state = NNCheckpoint.load_training_state(resumed_run.id, Checkpoints.LAST)
    assert state is not None and state["completed_epoch"] == 1 and state["compile"]["effective"] == "compiled"


def test_export_summary_and_tying_survive_a_compiled_fit(tmp_path):
    # Dependency-free claims first; each optional extra gates only the
    # assertions after it, so a missing extra never hides the core ones.
    model = _transformer()
    run = model.train(params=_params(_lm_batches()), compile=FAST)
    assert model.net.lm_head.weight is model.net.tok_embed.weight
    reloaded = NNModel.from_checkpoint(NNCheckpoint.load(run.id, Checkpoints.LAST))
    assert reloaded.net.lm_head.weight is reloaded.net.tok_embed.weight
    _assert_same_weights(model, reloaded)

    pytest.importorskip("safetensors")
    pytest.importorskip("huggingface_hub")
    model.save_pretrained(tmp_path / "hub")
    from_hub = NNModel.from_pretrained(tmp_path / "hub")
    _assert_same_weights(model, from_hub)

    pytest.importorskip("torchinfo")
    from nnx.viz import summary

    assert "OptimizedModule" not in str(summary(model, input_data=_lm_batches()[0][0]))


def test_onnx_export_after_a_compiled_fit(tmp_path):
    pytest.importorskip("onnx")
    ff = _feed_fwd()
    ff.train(params=_params(_ff_batches()), compile=FAST)
    ff.to_onnx(str(tmp_path / "ff.onnx"), _ff_batches()[0][0])
    assert (tmp_path / "ff.onnx").stat().st_size > 0


def test_inference_after_a_compiled_fit_is_eager():
    from nnx.tasks import TaskSpec

    model = _feed_fwd(task=TaskSpec.categorical(3))
    model.train(params=_params(_ff_batches()), compile=FAST)
    model.net.train()
    X, y = _ff_batches()[0]
    model.predict_proba(X)
    model.evaluate([(X, y)])
    assert model.net.training and model._compile_session is None


# ---------------- scope, refused before any run is reserved ----------------


def _refused(model: NNModel, error, match, **train_kwargs) -> None:
    with pytest.raises(error, match=match):
        model.train(params=_params(_ff_batches()), **train_kwargs)
    assert not os.path.exists("runs") or not [name for name in os.listdir("runs") if not name.startswith(".")]


def test_a_topology_changing_callback_is_refused_before_the_first_batch():
    pytest.importorskip("torchao")
    from nnx.quantize import QATLifecycleCallback

    model = NNModel(
        net_params=NNParams(
            input_dim=64, output_dim=3, hidden_dims=[64], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    spy = SessionSpy()
    with pytest.raises(ValueError, match="topology"):
        model.train(
            params=_params([(torch.randn(4, 64), torch.randint(0, 3, (4,)))]),
            callbacks=[QATLifecycleCallback(), spy],
            compile=FAST,
        )
    assert spy.sessions == []
    assert not os.path.exists("runs") or not [name for name in os.listdir("runs") if not name.startswith(".")]


class _TopologyChanging(Callback):
    """Changes model.net's topology as QAT does: it overrides only checkpoint_transforms."""

    def checkpoint_transforms(self):
        return ()


def test_a_writer_only_topology_changing_callback_stays_refused():
    # #510: writer_only(...) is built before the compile scope is checked, so
    # the wrapped callback is refused like a direct one.
    spy = SessionSpy()
    _refused(
        _feed_fwd(),
        ValueError,
        r"callbacks \['_TopologyChanging'\] change model.net's topology",
        callbacks=[writer_only(_TopologyChanging), spy],
        compile=FAST,
    )
    assert spy.sessions == []


def test_out_of_scope_requests_are_refused_up_front():
    from nnx.nn.nn_model import default_train_step

    _refused(_feed_fwd(), TypeError, "CompileSpec", compile={"backend": "inductor"})
    _refused(
        _feed_fwd(), ValueError, "built-in train step", compile=FAST, train_step_fn=lambda ctx: default_train_step(ctx)
    )
    _refused(_feed_fwd(), ValueError, "not a torch.compile backend", compile=CompileSpec(backend="no-such-backend"))
    custom = NNModel(
        module=torch.nn.Linear(4, 3),
        params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    _refused(custom, ValueError, "built-in non-graph nets", compile=FAST)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"backend": ""}, ValueError),
        ({"mode": "fastest"}, ValueError),
        ({"fullgraph": 1}, TypeError),
        ({"dynamic": "yes"}, TypeError),
        ({"on_failure": "retry"}, ValueError),
    ],
)
def test_compile_spec_validates_its_fields(kwargs, error):
    with pytest.raises(error):
        CompileSpec(**kwargs)


def test_compile_spec_state_omits_defaults_and_round_trips():
    assert CompileSpec().state() == {}
    assert "backend" not in CompileSpec().state() and "on_failure" not in CompileSpec().state()
    spec = CompileSpec(mode="max-autotune", fullgraph=True, dynamic=False, on_failure="eager")
    assert CompileSpec.from_state(spec.state()) == spec
    with pytest.raises(ValueError, match="unknown"):
        CompileSpec.from_state({"backend": "inductor", "speed": "max"})


# ---------------- honest records under dynamo's caches and limits ----------------


def test_a_cached_compile_reports_unknown_capture_not_full():
    """No dynamo reset between fits: the second fit is served from the cache."""
    first, second = _feed_fwd(), _feed_fwd()
    _break_graph(first)
    _break_graph(second)
    assert first.train(params=_params(_ff_batches()), compile=FAST).compile.capture == "partial"
    record = second.train(params=_params(_ff_batches()), compile=FAST).compile
    assert record.effective == "compiled" and record.capture in {None, "partial"} and record.capture != "full"


def _register_failing_backward_backend() -> str:
    from torch._dynamo import register_backend
    from torch._dynamo.backends.common import aot_autograd

    name = "nnx_test_failing_backward"
    if name not in torch._dynamo.list_backends(exclude_tags=()):

        def forward_compiler(graph, example_inputs):
            return graph.forward

        def backward_compiler(graph, example_inputs):
            raise RuntimeError("injected backward compile failure")

        register_backend(
            name=name, compiler_fn=aot_autograd(fw_compiler=forward_compiler, bw_compiler=backward_compiler)
        )
    return name


@pytest.mark.parametrize("policy", ["error", "eager"])
def test_a_backward_compile_failure_is_recorded_failed_and_never_retried(policy, attempts):
    backend = _register_failing_backward_backend()
    model = _feed_fwd()
    params = _params(_ff_batches())
    with pytest.raises(Exception, match="injected backward compile failure"):
        model.train(
            params=params,
            compile=CompileSpec(backend=backend, on_failure=policy),
            provenance=ExperimentManifest.for_model(model, train=params),
        )
    attempt = attempts[-1]
    assert attempt["status"] == "failed" and attempt["compile"]["effective"] == "failed"
    assert attempt["compile"]["restart"]["stage"] == "backward"
    _assert_same_weights(_feed_fwd(), model)  # the update never happened


@pytest.mark.parametrize("policy", ["error", "eager"])
def test_the_recompile_limit_is_a_failure_not_a_silent_eager_fallback(policy):
    if not hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
        # Older torch (the 2.4 floor) cannot report the limit: the documented
        # limitation is that NNx then adds no strictness of its own.
        import contextlib

        from nnx.compilation import _strict_recompiles

        assert isinstance(_strict_recompiles(3), contextlib.nullcontext)
        return
    limit = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
    generator = torch.Generator().manual_seed(0)
    batches = [
        (torch.randn(n, 4, generator=generator), torch.randint(0, 3, (n,), generator=generator))
        for n in (2, 3, 4, 5, 6)
    ]
    spec = CompileSpec(backend="aot_eager", dynamic=False, on_failure=policy)
    # dynamo's own patch, not monkeypatch: pytest >= 9.2 undoes a setattr on
    # its config module with a delattr, which hides the option for the worker.
    with torch._dynamo.config.patch(**{limit: 2}):
        if policy == "error":
            with pytest.raises(CompileFailed):
                _feed_fwd().train(params=_params(batches), compile=spec)
        else:
            run = _feed_fwd().train(params=_params(batches), compile=spec)
            assert run.compile.effective == "eager" and run.compile.restart["stage"] == "forward"


def test_a_nested_fit_restores_the_outer_session():
    class NestedFit(Callback):
        def __init__(self) -> None:
            self.inner_session = "unset"

        def on_epoch_end(self, ctx) -> None:
            if ctx.epoch == 0:
                inner = _feed_fwd()
                inner.train(params=_params(_ff_batches()))
                ctx.model.train(params=_params(_ff_batches(), n_epochs=1))  # same model, eager
                self.inner_session = ctx.model._compile_session

    model, nested, spy = _feed_fwd(), NestedFit(), SessionSpy()
    run = model.train(params=_params(_ff_batches(), n_epochs=2), callbacks=[nested, spy], compile=FAST)
    assert isinstance(nested.inner_session, _CompileSession) and spy.sessions[1] is spy.sessions[0]
    assert run.compile is not None and NNRun.load(run.id).compile.effective == "compiled"


def test_an_eager_restart_replays_no_forward_side_effect():
    """The retry starts from the RNG state and buffers the compiled call began with."""
    counted, reference = _feed_fwd(), _feed_fwd()
    for model in (counted, reference):
        model.net.register_buffer("calls", torch.zeros(()))

        def bump(module, args):
            module.calls += 1
            torch.rand(1)  # an RNG draw

        model.net.register_forward_pre_hook(bump)
    _break_graph(counted)
    counted.train(
        params=_params(_ff_batches()),
        compile=CompileSpec(backend="aot_eager", fullgraph=True, on_failure="eager"),
    )
    reference.train(params=_params(_ff_batches()))
    assert counted.net.calls.item() == reference.net.calls.item() == 1


def test_a_bug_in_the_forward_is_the_users_error_not_a_compile_failure():
    model = _feed_fwd()
    wrong = [(torch.randn(4, 5), torch.randint(0, 3, (4,)))]  # 5 features into a 4-input net
    for policy in ("error", "eager"):
        torch._dynamo.reset()
        with pytest.raises(RuntimeError) as caught:
            model.train(params=_params(wrong), compile=CompileSpec(backend="aot_eager", on_failure=policy))
        assert not isinstance(caught.value, CompileFailed)
        assert "shapes cannot be multiplied" in str(caught.value) or "mat1" in str(caught.value)


def test_the_users_forward_error_leaves_the_buffers_as_found():
    """The eager re-run that tells a user error from a compile failure runs
    the forward's side effects again; they are undone before it propagates."""
    wrong = [(torch.randn(4, 5), torch.randint(0, 3, (4,)))]  # 5 features into a 4-input net
    for policy in ("error", "eager"):
        model = _feed_fwd()
        model.net.register_buffer("calls", torch.zeros(()))

        def bump(module, args):
            module.calls += 1

        model.net.register_forward_pre_hook(bump)
        torch._dynamo.reset()
        with pytest.raises(RuntimeError) as caught:
            model.train(params=_params(wrong), compile=CompileSpec(backend="aot_eager", on_failure=policy))
        assert not isinstance(caught.value, CompileFailed)
        assert model.net.calls.item() == 0, policy


def test_mode_is_for_inductor_only():
    with pytest.raises(ValueError, match="inductor"):
        CompileSpec(backend="aot_eager", mode="max-autotune")
    assert CompileSpec(mode="max-autotune").mode == "max-autotune"


def test_compile_record_hashes():
    record = _feed_fwd().train(params=_params(_ff_batches()), compile=FAST).compile
    assert hash(record) == hash(CompileRecord.from_record(record.record()))


def test_many_compiled_fits_of_one_class_in_one_process_keep_working():
    """The recompile limit is process-wide per code object: each fit gets it afresh."""
    val = _ff_batches()
    for depth in range(1, 12):
        torch.manual_seed(0)
        model = NNModel(
            net_params=NNParams(
                input_dim=4, output_dim=3, hidden_dims=[8] * depth, dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )
        run = model.train(params=_params(_ff_batches(), val_loader=val), compile=FAST)
        assert run.compile.effective == "compiled", depth


def _register_second_backward_failure_backend() -> str:
    from torch._dynamo import register_backend
    from torch._dynamo.backends.common import aot_autograd

    name = "nnx_test_second_backward_fails"
    if name not in torch._dynamo.list_backends(exclude_tags=()):
        compiled_backwards = []

        def forward_compiler(graph, example_inputs):
            return graph.forward

        def backward_compiler(graph, example_inputs):
            compiled_backwards.append(1)
            if len(compiled_backwards) == 2:
                raise RuntimeError("second backward compile exploded")
            return graph.forward

        register_backend(
            name=name, compiler_fn=aot_autograd(fw_compiler=forward_compiler, bw_compiler=backward_compiler)
        )
    return name


def test_a_backward_compile_failure_after_a_recompile_is_recorded(attempts):
    backend = _register_second_backward_failure_backend()
    generator = torch.Generator().manual_seed(0)
    batches = [(torch.randn(n, 4, generator=generator), torch.randint(0, 3, (n,), generator=generator)) for n in (8, 5)]
    model = _feed_fwd()
    params = _params(batches)
    with pytest.raises(RuntimeError, match="second backward compile exploded"):
        model.train(
            params=params,
            compile=CompileSpec(backend=backend, dynamic=False, on_failure="eager"),
            provenance=ExperimentManifest.for_model(model, train=params),
        )
    record = attempts[-1]["compile"]
    assert attempts[-1]["status"] == "failed" and record["effective"] == "failed"
    assert (record["restart"]["stage"], record["restart"]["batch"]) == ("backward", 1)


def test_a_compile_failure_under_the_error_policy_leaves_buffers_as_found():
    model = _feed_fwd()
    model.net.register_buffer("calls", torch.zeros(()))

    def bump(module, args):
        module.calls += 1

    model.net.register_forward_pre_hook(bump)
    _break_graph(model)
    with pytest.raises(CompileFailed):
        model.train(params=_params(_ff_batches()), compile=CompileSpec(backend="aot_eager", fullgraph=True))
    assert model.net.calls.item() == 0


def test_a_skipped_frame_under_on_failure_error_restores_buffers(monkeypatch):
    """When dynamo compiles nothing and on_failure="error", CompileFailed
    leaves the model as the failed call found it — BatchNorm running
    statistics included — like the other failure path."""
    import nnx.compilation as compilation
    from nnx import CompileFailed

    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    session = _CompileSession(net, CompileSpec(backend="eager", on_failure="error"))
    monkeypatch.setattr(compilation, "_unique_graphs", lambda: 0)  # no graph compiled ...
    monkeypatch.setattr(compilation, "_cached_entries", lambda module: 0)  # ... and none cached: skipped
    before = {name: tensor.clone() for name, tensor in net.state_dict().items()}
    net.train()
    with pytest.raises(CompileFailed, match="compiled nothing"):
        session.forward(torch.randn(8, 4))
    for name, tensor in net.state_dict().items():
        assert torch.equal(tensor, before[name]), name


@pytest.mark.mps
def test_the_compile_snapshot_restores_the_mps_generator():
    from nnx.compilation import _Snapshot

    snapshot = _Snapshot(torch.nn.Linear(2, 2))
    first = torch.rand(3, device="mps")
    snapshot.restore()
    assert torch.equal(torch.rand(3, device="mps"), first)


def test_the_compile_snapshot_restores_the_mps_generator_on_any_host(monkeypatch):
    """FEAT-050: a CPU pin of the MPS branch, over a fake MPS generator."""
    from nnx.compilation import _Snapshot
    from tests._mps import fake_mps_generator

    mps = fake_mps_generator(monkeypatch)
    snapshot = _Snapshot(torch.nn.Linear(2, 2))
    before = mps.state.clone()
    mps.draw()  # the failed compiled call's MPS dropout
    snapshot.restore()
    assert torch.equal(mps.state, before)


# ---------------- #576: buffer clones kept while unchanged ----------------


class _SnapshotSpy:
    """Each compiled call's restart snapshot, by buffer name (the clones are
    kept alive, so ``is`` tells a reused clone from a new one)."""

    def __init__(self, monkeypatch, net: torch.nn.Module) -> None:
        import nnx.compilation as compilation

        self.snapshots: list[dict[str, torch.Tensor]] = []
        names = {id(buffer): name for name, buffer in net.named_buffers()}
        real = compilation._Snapshot.__init__

        def spy(snapshot, *args, **kwargs):
            real(snapshot, *args, **kwargs)
            self.snapshots.append({names[id(buffer)]: saved for buffer, saved in snapshot.buffers})

        monkeypatch.setattr(compilation._Snapshot, "__init__", spy)

    def clones(self, name: str) -> list[torch.Tensor]:
        return [snapshot[name] for snapshot in self.snapshots]


def _distinct(tensors: list[torch.Tensor]) -> int:
    return len({id(tensor) for tensor in tensors})


class _Buffered(torch.nn.Module):
    """A read-only table and a call counter the forward bumps in place under
    no_grad, as a step counter or an EMA is written."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        self.register_buffer("table", torch.randn(8, 3, generator=torch.Generator().manual_seed(0)))
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        with torch.no_grad():
            self.calls.add_(1)
        return self.linear(x) + self.table[:1]


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_the_snapshot_reclones_only_buffers_changed_since_the_previous_call(monkeypatch, backend):
    """#576: an unchanged buffer (same tensor, same ``_version``) keeps its
    clone across compiled calls; one mutated in place — by the forward, or
    between calls — is cloned again, so each snapshot holds the value the
    call started from. torch 2.4's inductor writes a buffer without bumping
    its ``_version``, so there every call clones every buffer."""
    from nnx.compilation import _compiled_writes_bump_versions

    net = _Buffered()
    session = _CompileSession(net, CompileSpec(backend=backend))
    spy = _SnapshotSpy(monkeypatch, net)
    x = torch.randn(2, 4, generator=torch.Generator().manual_seed(1))
    for _ in range(3):
        session.forward(x)
    with torch.no_grad():
        net.table.add_(1.0)  # written in place between calls
    session.forward(x)
    tables, calls = spy.clones("table"), spy.clones("calls")
    # recloned once, after the write (on older torch, on every call)
    assert _distinct(tables[:3]) == (1 if _compiled_writes_bump_versions() else 3) and _distinct(tables[2:]) == 2
    assert torch.equal(tables[3], net.table) and not torch.equal(tables[2], net.table)
    assert _distinct(calls) == 4 and [clone.item() for clone in calls] == [0.0, 1.0, 2.0, 3.0]
    assert net.calls.item() == 4.0 and session.record.effective == "compiled"


def test_a_compiled_transformer_fit_clones_its_rope_tables_once(monkeypatch):
    """#576: a ``TransformerNN`` layer's read-only RoPE tables are cloned for
    the first compiled call and reused by every later one (on torch >= 2.5;
    older torch clones them for every call)."""
    from nnx.compilation import _compiled_writes_bump_versions

    model = _transformer()
    spy = _SnapshotSpy(monkeypatch, model.net)
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (12, 6), generator=generator)
    batches = [(tokens[i : i + 3], torch.roll(tokens[i : i + 3], -1, dims=1)) for i in range(0, 12, 3)]
    run = model.train(params=_params(batches, n_epochs=2), compile=FAST)
    assert run.compile.effective == "compiled" and len(spy.snapshots) == 8  # one per compiled forward
    names = [name for name, _ in model.net.named_buffers()]
    assert names and all("rope" in name for name in names)
    for name in names:
        assert _distinct(spy.clones(name)) == (1 if _compiled_writes_bump_versions() else 8), name


def _register_new_shape_failure_backend(inner: str) -> str:
    """A backend that fails to compile any graph for a batch of 5 rows and
    compiles the others with ``inner``: the FX graph run as is, or inductor
    (whose kernels write buffers without a ``_version`` bump on torch 2.4)."""
    from torch._dynamo import register_backend

    name = f"nnx_test_batch_of_5_fails_{inner}"
    if name not in torch._dynamo.list_backends(exclude_tags=()):

        def backend(graph, example_inputs):
            if any(isinstance(value, torch.Tensor) and value.dim() and value.shape[0] == 5 for value in example_inputs):
                raise RuntimeError("the recompile for a batch of 5 exploded")
            if inner == "inductor":
                from torch._inductor.compile_fx import compile_fx

                return compile_fx(graph, example_inputs)
            return graph.forward

        register_backend(name=name, compiler_fn=backend)
    return name


@pytest.mark.parametrize("inner", ["fx", "inductor"])
def test_an_eager_restart_after_compiled_calls_starts_from_the_calls_buffers(inner):
    """#576: a later compiled call fails (a recompile for a new batch shape)
    and restarts eagerly: the buffer every earlier forward mutated is
    restored to its value before that call — not to an older clone — so the
    run matches an eager one, RNG draws included."""
    backend = _register_new_shape_failure_backend(inner)
    generator = torch.Generator().manual_seed(0)
    batches = [(torch.randn(n, 4, generator=generator), torch.randint(0, 3, (n,), generator=generator)) for n in (8, 5)]
    counted, reference = _feed_fwd(), _feed_fwd()
    for model in (counted, reference):
        model.net.register_buffer("calls", torch.zeros(()))

        def bump(module, args):
            module.calls += 1
            torch.rand(1)  # an RNG draw

        model.net.register_forward_pre_hook(bump)
    run = counted.train(
        params=_params(batches, n_epochs=2), compile=CompileSpec(backend=backend, dynamic=False, on_failure="eager")
    )
    assert run.compile.effective == "eager"
    assert (run.compile.restart["stage"], run.compile.restart["batch"]) == ("forward", 1)
    reference.train(params=_params(batches, n_epochs=2))
    assert counted.net.calls.item() == reference.net.calls.item() == 4
    _assert_same_weights(reference, counted)


# ---------------- activation checkpointing ----------------


@pytest.mark.parametrize("backend", ["eager", "eager_debug", "eager_noexcept"])
@pytest.mark.parametrize("source", ["attn_dropout", "resid_dropout", "lora"])
def test_checkpointed_dropout_is_refused_on_a_backend_that_redraws_its_masks(backend, source):
    """These backends recompute a block with new dropout masks, so its gradients were silently wrong."""
    if source == "lora":
        model = _checkpointed()
        apply_lora_to(model.net, "*w_o", r=2, dropout=0.1)
    else:
        model = _checkpointed(**{source: 0.2})
    with pytest.raises(ValueError, match=rf"backend '{backend}'.*activation_checkpointing.*aot_eager"):
        model.train(params=_params(_lm_batches()), compile=CompileSpec(backend=backend))
    assert not os.path.exists("runs")


def test_checkpointing_trains_compiled_without_dropout_or_on_a_backend_that_replays_it():
    assert _checkpointed().train(params=_params(_lm_batches()), compile=CompileSpec(backend="eager")).compile
    kept, checkpointed = _checkpointed(resid_dropout=0.2), _checkpointed(resid_dropout=0.2)
    for block in kept.net.blocks:
        block.activation_checkpointing = False
    for model in (kept, checkpointed):
        torch._dynamo.reset()
        torch.manual_seed(5)
        model.train(params=_params(_lm_batches()), compile=FAST)
    _assert_same_weights(kept, checkpointed)
