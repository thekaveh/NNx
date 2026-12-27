"""FEAT-152: train(compile=...) covers objective runs and bf16 (CPU, aot_eager backend)."""

from __future__ import annotations

import types
import warnings

import pytest
import torch
import torch.nn.functional as F

from nnx import (
    Activations,
    CompileSpec,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
    Optims,
    PrecisionPolicy,
    supervised_objective,
)
from nnx.nn.nn_model import _compile_session
from nnx.nn.params.nn_transformer_params import NNTransformerParams
from nnx.objectives import LossTerm, Objective, ObjectiveResult

FAST = CompileSpec(backend="aot_eager")  # dynamo + AOTAutograd, no C++ toolchain


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    torch._dynamo.reset()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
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


def _classification_batches():
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(32, 4, generator=generator)
    Y = torch.randint(0, 3, (32,), generator=generator)
    return [(X[i * 8 : (i + 1) * 8], Y[i * 8 : (i + 1) * 8]) for i in range(4)]


def _lm_batches():
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(0, 16, (16, 8), generator=generator)
    targets = torch.randint(0, 16, (16, 8), generator=generator)
    return [(inputs[i * 4 : (i + 1) * 4], targets[i * 4 : (i + 1) * 4]) for i in range(4)]


def _sgd() -> NNOptimParams:
    return NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=2)


def _fit(model, batches, objective=None, *, salt: str, compile=None, epochs: int = 2):
    return model.train(
        params=NNTrainParams(
            n_epochs=epochs,
            seed=0,
            train_loader=batches,
            optim=_sgd(),
            save_phase_checkpoints=False,
            overwrite_existing=True,
            data_id=salt,
        ),
        objective=objective,
        compile=compile,
    )


def _weights(model) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in model.net.parameters()]


def test_a_compiled_objective_run_matches_the_eager_one():
    eager_model = _feed_fwd()
    eager = _fit(eager_model, _classification_batches(), supervised_objective(), salt="eager")
    compiled_model = _feed_fwd()
    compiled = _fit(compiled_model, _classification_batches(), supervised_objective(), salt="compiled", compile=FAST)
    assert compiled.compile.effective == "compiled"
    for mine, theirs in zip(_weights(compiled_model), _weights(eager_model), strict=True):
        torch.testing.assert_close(mine, theirs, rtol=1e-5, atol=1e-6)
    assert [i.train_edp.loss for i in compiled.idps] == pytest.approx([i.train_edp.loss for i in eager.idps], rel=1e-5)


def test_a_compiled_bf16_run_matches_the_eager_bf16_one():
    eager_model = _feed_fwd(precision=PrecisionPolicy("bf16"))
    _fit(eager_model, _classification_batches(), salt="eager-bf16")
    compiled_model = _feed_fwd(precision=PrecisionPolicy("bf16"))
    compiled = _fit(compiled_model, _classification_batches(), salt="compiled-bf16", compile=FAST)
    assert compiled.compile.effective == "compiled"
    for mine, theirs in zip(_weights(compiled_model), _weights(eager_model), strict=True):
        torch.testing.assert_close(mine, theirs, rtol=1e-2, atol=1e-2)


def test_a_compiled_causal_lm_objective_compiles_its_forward():
    # imported here: test_causal_lm_task reloads nnx.lm_tasks, which would leave a module-level class stale
    from nnx.lm_tasks import CausalLMTask

    objective = CausalLMTask(vocab_size=16, alignment="pre_shifted").objective()
    eager_model = _transformer()
    _fit(eager_model, _lm_batches(), objective, salt="eager-lm")
    compiled_model = _transformer()
    compiled = _fit(
        compiled_model,
        _lm_batches(),
        CausalLMTask(vocab_size=16, alignment="pre_shifted").objective(),
        salt="compiled-lm",
        compile=FAST,
    )
    assert compiled.compile.effective == "compiled"
    for mine, theirs in zip(_weights(compiled_model), _weights(eager_model), strict=True):
        torch.testing.assert_close(mine, theirs, rtol=1e-4, atol=1e-5)


class _Bypass(Objective):
    """Calls the net directly, which trains eager under compile=."""

    def __call__(self, ctx) -> ObjectiveResult:
        X, Y = ctx.batch
        logits = ctx.model.net(X.to(ctx.model.device))
        return ObjectiveResult(
            (LossTerm("ce", F.cross_entropy(logits, Y.to(ctx.model.device), reduction="sum"), reduction="sum"),)
        )


class _Forward(_Bypass):
    """The same objective through ``ctx.forward``, which compiles."""

    def __call__(self, ctx) -> ObjectiveResult:
        X, Y = ctx.batch
        logits = ctx.forward(X.to(ctx.model.device))
        return ObjectiveResult(
            (LossTerm("ce", F.cross_entropy(logits, Y.to(ctx.model.device), reduction="sum"), reduction="sum"),)
        )


def test_an_objective_that_bypasses_the_compiled_forward_is_warned_once():
    with pytest.warns(RuntimeWarning, match="compiled no forward in the first epoch") as caught:
        run = _fit(_feed_fwd(), _classification_batches(), _Bypass(), salt="bypass", compile=FAST, epochs=2)
    assert len([w for w in caught if "compiled no forward in the first epoch" in str(w.message)]) == 1
    assert run.compile.effective == "pending"
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        forwarded = _fit(_feed_fwd(), _classification_batches(), _Forward(), salt="forward", compile=FAST)
    assert forwarded.compile.effective == "compiled"
    assert not [w for w in seen if "compiled no forward" in str(w.message)]


def test_fp16_and_step_functions_stay_refused(tmp_path):
    with pytest.raises(ValueError, match="built-in train step and objectives only; drop train_step_fn"):
        _fit_with_step(_feed_fwd())
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
    with pytest.raises(ValueError, match="fp32 and bf16 forwards only"):
        _compile_session(_feed_fwd(), FAST, None, None, types.SimpleNamespace(effective="fp16"))


def _fit_with_step(model):
    return model.train(
        params=NNTrainParams(
            n_epochs=1,
            seed=0,
            train_loader=_classification_batches(),
            optim=_sgd(),
            save_phase_checkpoints=False,
            overwrite_existing=True,
        ),
        train_step_fn=lambda ctx: None,
        compile=FAST,
    )


@pytest.mark.parametrize("paradigm", ["dpo", "kto"])
def test_a_compiled_preference_objective_compiles_its_policy_forwards(paradigm):
    from nnx import dpo_objective, kto_objective

    generator = torch.Generator().manual_seed(0)
    prompts, first, second = (torch.randint(2, 16, (8, 4), generator=generator) for _ in range(3))
    third = second if paradigm == "dpo" else torch.arange(8) % 2 == 0
    batches = [(prompts[i : i + 4], first[i : i + 4], third[i : i + 4]) for i in (0, 4)]
    build = dpo_objective if paradigm == "dpo" else kto_objective

    eager_model, compiled_model = _transformer(), _transformer()
    _fit(eager_model, batches, build(_transformer(), pad_token_id=1), salt=f"eager-{paradigm}")
    compiled = _fit(
        compiled_model, batches, build(_transformer(), pad_token_id=1), salt=f"compiled-{paradigm}", compile=FAST
    )
    assert compiled.compile.effective == "compiled"
    for mine, theirs in zip(_weights(compiled_model), _weights(eager_model), strict=True):
        torch.testing.assert_close(mine, theirs, rtol=1e-4, atol=1e-5)
