"""FEAT-160: exponential moving averages of weights (MomentumSchedule, EMATeacher, EMACallback)."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from nnx import (
    Activations,
    Callback,
    Checkpoints,
    ComponentRestoreError,
    Devices,
    EMACallback,
    EMATeacher,
    Losses,
    MomentumSchedule,
    Nets,
    NNCheckpoint,
    NNEvaluationDataPoint,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNTrainerParams,
    NNTrainParams,
    Optims,
    TaskSpec,
    Trainer,
    set_seed,
    supervised_objective,
)
from nnx.paradigms.jepa import update_ema


@pytest.fixture(autouse=True)
def _isolated_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


def _model() -> NNModel:
    set_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=3, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.MEAN_SQUARED_ERROR,
            task=TaskSpec.regression(1),
        ),
    )


def _params(n_epochs: int, **kwargs) -> NNTrainParams:
    """12 rows in batches of 4: three updates per epoch."""
    generator = torch.Generator().manual_seed(1)
    X = torch.randn(12, 3, generator=generator)
    Y = torch.randn(12, 1, generator=generator)
    loader = [(X[i * 4 : (i + 1) * 4], Y[i * 4 : (i + 1) * 4]) for i in range(3)]
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        optim=NNOptimParams.builder().sgd(max_lr=0.05).build(),
        save_phase_checkpoints=False,
        overwrite_existing=True,
        **kwargs,
    )


def _clone(net: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in net.named_parameters()}


class _Snapshots(Callback):
    """The parameters at the start of training and after every optimizer update."""

    def __init__(self) -> None:
        self.begin: dict[str, torch.Tensor] = {}
        self.updates: list[dict[str, torch.Tensor]] = []

    def on_train_begin(self, ctx) -> None:
        self.begin = _clone(ctx.model.net)

    def on_optimizer_update(self, ctx, event) -> None:
        self.updates.append(_clone(ctx.model.net))


def _assert_params_close(module: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    for name, param in module.named_parameters():
        torch.testing.assert_close(param.detach(), expected[name], atol=1e-6, rtol=0)


def test_momentum_schedules_at_start_middle_and_end():
    assert [MomentumSchedule.constant(0.99).at(k, 10) for k in (0, 5)] == [0.99, 0.99]
    linear = MomentumSchedule.linear(0.9, 1.0)
    assert [linear.at(k, 10) for k in (0, 5, 10, 20)] == pytest.approx([0.9, 0.95, 1.0, 1.0])
    cosine = MomentumSchedule.cosine(0.996, 1.0)
    assert [cosine.at(k, 10) for k in (0, 5, 10)] == pytest.approx([0.996, 0.998, 1.0])
    assert cosine.at(3, 10) == pytest.approx(1 - 0.004 * (1 + math.cos(0.3 * math.pi)) / 2)
    assert MomentumSchedule.from_state(linear.state()) == linear
    with pytest.raises(ValueError, match=r"MomentumSchedule start must be a number in \[0, 1\], got 1.5"):
        MomentumSchedule.linear(1.5, 1.0)
    with pytest.raises(ValueError, match="a cosine MomentumSchedule needs the total number of updates"):
        cosine.at(0, None)


def test_the_teacher_is_a_frozen_copy_and_updates_by_the_formula():
    torch.manual_seed(0)
    source = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    teacher = EMATeacher(source, schedule=MomentumSchedule.linear(0.5, 0.9), total_updates=4)
    assert not any(param.requires_grad for param in teacher.module.parameters())
    assert not teacher.module.training
    expected = _clone(teacher.module)
    for k in range(4):
        with torch.no_grad():
            for param in source.parameters():
                param.add_(0.1 * (k + 1))
        momentum = 0.5 + 0.4 * k / 4
        source_now = _clone(source)
        expected = {name: momentum * expected[name] + (1 - momentum) * source_now[name] for name in expected}
        teacher.update(source)
    _assert_params_close(teacher.module, expected)
    with pytest.raises(ValueError, match="EMATeacher with a cosine momentum schedule needs total_updates"):
        EMATeacher(source, schedule=MomentumSchedule.cosine(0.9, 1.0))


class _Holder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)


def test_the_teacher_refuses_a_misplaced_or_owned_copy():
    net = _Holder()
    teacher = EMATeacher(net)
    net.add_module("teacher", teacher.module)
    with pytest.raises(ValueError, match=r"the EMA teacher must not be part of model.net \(it is model.net.teacher\)"):
        teacher.check(net, {})

    fresh = _Holder()
    owned = EMATeacher(fresh)
    optimizer = torch.optim.SGD(owned.module.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="an optimizer owns EMA teacher parameters"):
        owned.check(fresh, {"main": optimizer})


def test_update_ema_is_bit_identical_to_the_old_loop():
    torch.manual_seed(0)
    source = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    target_a = copy.deepcopy(source)
    target_b = copy.deepcopy(source)
    teacher = EMATeacher(source, schedule=MomentumSchedule.constant(0.9))
    with torch.no_grad():
        for param in source.parameters():
            param.add_(0.3)

    update_ema(source, target_a, 0.9)
    source_by_name = dict(source.named_parameters())
    with torch.no_grad():
        for name, param in target_b.named_parameters():
            param.mul_(0.9).add_(source_by_name[name], alpha=0.1)
    teacher.update(source)

    for (name_a, param_a), (name_b, param_b) in zip(
        target_a.named_parameters(), target_b.named_parameters(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(param_a, param_b)
    for (name, param), (other, other_param) in zip(
        teacher.module.named_parameters(), target_a.named_parameters(), strict=True
    ):
        assert name == other
        assert torch.equal(param, other_param)


@pytest.mark.parametrize("every", [1, 2])
def test_the_callback_matches_a_hand_ema_loop(every):
    model = _model()
    snapshots = _Snapshots()
    ema = EMACallback(0.9, every=every, eval_with_ema=False)
    model.train(params=_params(2), objective=supervised_objective(), callbacks=[snapshots, ema])
    assert len(snapshots.updates) == 6
    assert ema.seen == 6
    assert ema.teacher.updates == 6 // every
    expected = snapshots.begin
    for k, online in enumerate(snapshots.updates, start=1):
        if k % every == 0:
            expected = {name: 0.9 * expected[name] + 0.1 * online[name] for name in expected}
    _assert_params_close(ema.teacher.module, expected)
    _assert_params_close(model.net, snapshots.updates[-1])


def test_the_callback_averages_on_the_default_step():
    model = _model()
    snapshots = _Snapshots()
    ema = EMACallback(0.9, eval_with_ema=False)
    model.train(params=_params(2), callbacks=[snapshots, ema])
    assert len(snapshots.updates) == 6
    assert ema.teacher.updates == 6
    expected = snapshots.begin
    for online in snapshots.updates:
        expected = {name: 0.9 * expected[name] + 0.1 * online[name] for name in expected}
    _assert_params_close(ema.teacher.module, expected)


def test_eval_with_ema_leaves_the_averaged_weights_in_the_net():
    model = _model()
    ema = EMACallback(0.9)
    model.train(params=_params(2), objective=supervised_objective(), callbacks=[ema])
    for (name, param), (other, teacher_param) in zip(
        model.net.named_parameters(), ema.teacher.module.named_parameters(), strict=True
    ):
        assert name == other
        assert torch.equal(param, teacher_param)


def test_eval_with_ema_saves_the_average_in_last_and_resumes_exactly():
    straight_model = _model()
    straight_ema = EMACallback(0.9)
    straight_model.train(params=_params(2), objective=supervised_objective(), callbacks=[straight_ema])

    first_ema = EMACallback(0.9)
    first_run = _model().train(params=_params(1), objective=supervised_objective(), callbacks=[first_ema])
    last = NNCheckpoint.load(run=first_run.id, type=Checkpoints.LAST)
    for name, value in first_ema.teacher.module.state_dict().items():
        assert torch.equal(last.net_state[name], value)

    resumed_model = _model()
    resumed_ema = EMACallback(0.9)
    resumed_model.train(
        params=_params(1, resume_from_run_id=first_run.id),
        objective=supervised_objective(),
        callbacks=[resumed_ema],
    )
    for (name, param), (other, straight_param) in zip(
        resumed_model.net.named_parameters(), straight_model.net.named_parameters(), strict=True
    ):
        assert name == other
        assert torch.equal(param, straight_param)
    for (name, param), (other, straight_param) in zip(
        resumed_ema.teacher.module.named_parameters(), straight_ema.teacher.module.named_parameters(), strict=True
    ):
        assert name == other
        assert torch.equal(param, straight_param)


def test_a_resume_continues_the_average():
    first_model = _model()
    first_ema = EMACallback(0.9, eval_with_ema=False)
    first_run = first_model.train(params=_params(1), objective=supervised_objective(), callbacks=[first_ema])
    saved = _clone(first_ema.teacher.module)

    resumed_model = _model()
    resumed_snapshots = _Snapshots()
    resumed_ema = EMACallback(0.9, eval_with_ema=False)
    resumed_model.train(
        params=_params(1, resume_from_run_id=first_run.id),
        objective=supervised_objective(),
        callbacks=[resumed_snapshots, resumed_ema],
    )
    assert len(resumed_snapshots.updates) == 3
    assert resumed_ema.seen == 6
    assert resumed_ema.teacher.updates == 6
    expected = saved
    for online in resumed_snapshots.updates:
        expected = {name: 0.9 * expected[name] + 0.1 * online[name] for name in expected}
    _assert_params_close(resumed_ema.teacher.module, expected)


def test_a_resume_refuses_another_decay():
    first_run = _model().train(params=_params(1), objective=supervised_objective(), callbacks=[EMACallback(0.9)])
    with pytest.raises(
        ComponentRestoreError, match=r"the checkpoint's EMA \{'decay': 0.9, 'every': 1\} does not match"
    ):
        _model().train(
            params=_params(2, resume_from_run_id=first_run.id),
            objective=supervised_objective(),
            callbacks=[EMACallback(0.99)],
        )


def test_the_callback_validates_its_arguments():
    with pytest.raises(ValueError, match=r"EMACallback decay must be a number in \[0, 1\), got 1.0"):
        EMACallback(decay=1.0)
    with pytest.raises(ValueError, match="every"):
        EMACallback(every=0)


def test_the_callback_refuses_several_optimizers():
    loader = _params(1).train_loader
    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(loader)
        .optimizer(
            "body",
            NNOptimParams(
                name=Optims.SGD,
                max_lr=0.05,
                momentum=0.0,
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="layers.0.*")],
            ),
        )
        .optimizer(
            "head",
            NNOptimParams(
                name=Optims.SGD,
                max_lr=0.05,
                momentum=0.0,
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="layers.1.*")],
            ),
        )
        .build()
    )
    with pytest.raises(
        ValueError, match=r"EMACallback averages model.net once per optimizer update; this run steps 2 optimizers"
    ):
        Trainer(_model()).train(params=params, objective=supervised_objective(), callbacks=[EMACallback()])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int8])
def test_an_entry_equal_to_its_source_is_never_changed(dtype):
    """``m * p + (1 - m) * p`` is not ``p`` in floating point: a frozen weight drifted, and an integer one raised."""
    torch.manual_seed(0)
    values = torch.randn(64, 8) if dtype.is_floating_point else torch.randint(-9, 9, (64, 8))
    source = nn.Module()
    source.weight = nn.Parameter(values.to(dtype), requires_grad=False)
    target = copy.deepcopy(source)
    for _ in range(200):
        update_ema(source, target, 0.999)
    assert torch.equal(target.weight, source.weight)


def test_eval_with_ema_leaves_frozen_weights_bit_identical():
    model = _model()
    frozen = model.net.layers[0]
    frozen.requires_grad_(False)
    before = _clone(frozen)
    model.train(params=_params(20), callbacks=[EMACallback(0.999)])
    for name, param in frozen.named_parameters():
        assert torch.equal(param, before[name])


class _FailsOnEpochBegin(Callback):
    def on_epoch_begin(self, ctx) -> None:
        raise RuntimeError("failed before the first update")


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_resume_failing_before_its_first_update_keeps_the_callers_weights(loop):
    """The resume's rollback hands the caller's weights back; the average of the resumed run must not replace them."""

    def fit(model, callbacks, **resume):
        params = _params(1, **resume)
        if loop == "nnmodel":
            return model.train(params=params, objective=supervised_objective(), callbacks=callbacks)
        trainer_params = NNTrainerParams(
            n_epochs=1,
            train_loader=params.train_loader,
            optims={"main": params.optim},
            overwrite_existing=True,
            **resume,
        )
        return Trainer(model).train(params=trainer_params, objective=supervised_objective(), callbacks=callbacks)

    run = fit(_model(), [EMACallback(0.9)])
    model = _model()
    before = _clone(model.net)
    ema = EMACallback(0.9)
    with pytest.raises(RuntimeError, match="failed before the first update"):
        fit(model, [ema, _FailsOnEpochBegin()], resume_from_run_id=run.id)
    for name, param in model.net.named_parameters():
        assert torch.equal(param, before[name])


def test_a_fit_failing_after_an_update_still_leaves_the_average():
    """As a completed fit does: the online weights stay in the callback's component state."""

    class Fails(Callback):
        def on_epoch_end(self, ctx) -> None:
            raise RuntimeError("failed after an epoch")

    model = _model()
    ema = EMACallback(0.9)
    with pytest.raises(RuntimeError, match="failed after an epoch"):
        model.train(params=_params(1), callbacks=[ema, Fails()])
    for param, averaged in zip(model.net.parameters(), ema.teacher.module.parameters(), strict=True):
        assert torch.equal(param, averaged)


def _sgd_step(ctx, optimizer) -> NNEvaluationDataPoint:
    X, Y = ctx.batch
    optimizer.zero_grad()
    loss = ctx.model.loss_fn(ctx.model.net(X), Y)
    loss.backward()
    optimizer.step()
    return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))


def _fit(loop, model, callbacks, *, silent=False, **resume):
    """One epoch of three SGD updates; ``silent`` trains with a step function that never reports them."""
    params = _params(1, **resume)
    if loop == "nnmodel":
        how = {"train_step_fn": lambda ctx: _sgd_step(ctx, ctx.optimizer)} if silent else {}
        return model.train(params=params, callbacks=callbacks, **how)
    trainer_params = NNTrainerParams(
        n_epochs=1,
        train_loader=params.train_loader,
        optims={"main": params.optim},
        save_phase_checkpoints=False,
        overwrite_existing=True,
        **resume,
    )
    how = (
        {"trainer_step_fn": lambda ctx: _sgd_step(ctx, ctx.optimizers["main"])}
        if silent
        else {"objective": supervised_objective()}
    )
    return Trainer(model).train(params=trainer_params, callbacks=callbacks, **how)


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
@pytest.mark.parametrize("silent", [True, False], ids=["unreported", "every-too-large"])
def test_a_fit_that_averaged_nothing_keeps_the_trained_weights(loop, silent):
    """The teacher still holds the weights from before training: installing them threw the training away."""
    plain, model = _model(), _model()
    _fit(loop, plain, [], silent=silent)
    ema = EMACallback(0.9, every=1 if silent else 100)
    with pytest.warns(RuntimeWarning, match=r"EMACallback averaged nothing.*ctx\.report_update.*every="):
        run = _fit(loop, model, [ema], silent=silent)
    assert ema.teacher.updates == 0
    last = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    for name, value in _clone(plain.net).items():
        assert torch.equal(dict(model.net.named_parameters())[name], value)
        assert torch.equal(last.net_state[name], value)


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_resumed_session_that_reports_no_update_keeps_its_training(loop):
    """The restored average holds nothing of this session, so it must not replace what the session trained."""
    first = _fit(loop, _model(), [EMACallback(0.9)])
    model, ema, seen = _model(), EMACallback(0.9), {}

    class Trained(Callback):
        def on_epoch_end(self, ctx) -> None:
            seen.update(_clone(ctx.model.net))

    with pytest.warns(RuntimeWarning, match="EMACallback averaged nothing"):
        _fit(loop, model, [ema, Trained()], silent=True, resume_from_run_id=first.id)
    assert ema.teacher.updates == 3
    for name, param in model.net.named_parameters():
        assert torch.equal(param, seen[name])


def test_a_resumed_session_shorter_than_every_still_installs_the_continued_average():
    first = _fit("nnmodel", _model(), [EMACallback(0.9, every=2)])  # 3 updates, averaged at the 2nd
    model, ema = _model(), EMACallback(0.9, every=2)
    _fit("nnmodel", model, [ema], resume_from_run_id=first.id)
    assert (ema.seen, ema.teacher.updates) == (6, 3)
    _assert_params_close(model.net, _clone(ema.teacher.module))


class _Renames(Callback):
    """Moves the first layer's weight to a buffer as training ends, as a quantizing callback does."""

    def on_train_end(self, ctx) -> None:
        layer = ctx.model.net.layers[0]
        weight = layer.weight.detach().clone()
        del layer.weight
        layer.register_buffer("weight", weight)


class _Declared(_Renames):
    def checkpoint_transforms(self):
        return ()


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_topology_changing_callback_after_the_ema_is_refused_before_training(loop, tmp_path):
    """on_train_end runs in reverse order: the change came first, and only the parameters it left were averaged."""
    model = _model()
    before = _clone(model.net)
    with pytest.raises(ValueError, match=r"EMACallback is listed before \['_Declared'\].*list EMACallback after"):
        _fit(loop, model, [EMACallback(0.9), _Declared()])
    assert not (tmp_path / "runs").exists()
    for name, param in model.net.named_parameters():
        assert torch.equal(param, before[name])


def test_a_topology_changing_callback_before_the_ema_or_without_the_swap_still_trains():
    model, ema = _model(), EMACallback(0.9)
    _fit("nnmodel", model, [_Declared(), ema])
    assert torch.equal(model.net.layers[0].weight, ema.teacher.module.layers[0].weight)
    _fit("nnmodel", _model(), [EMACallback(0.9, eval_with_ema=False), _Declared()])


def test_an_undeclared_topology_change_at_train_end_is_an_error_not_a_mix():
    model, ema = _model(), EMACallback(0.9)
    with pytest.raises(ValueError, match=r"model\.net no longer has the averaged parameters \['layers\.0\.weight'\]"):
        _fit("nnmodel", model, [ema, _Renames()])
    averaged = dict(ema.teacher.module.named_parameters())
    assert not torch.equal(model.net.layers[0].bias, averaged["layers.0.bias"])


def test_the_teacher_refuses_an_uninitialized_lazy_module():
    net = nn.Sequential(nn.LazyLinear(4), nn.ReLU(), nn.Linear(4, 1))
    with pytest.raises(ValueError, match=r"uninitialized.*\['0\.weight', '0\.bias'\].*run one forward pass"):
        EMATeacher(net)
    net(torch.randn(2, 3))
    EMATeacher(net).update(net)


def test_the_callback_refuses_an_uninitialized_lazy_net_before_any_update():
    set_seed(0)
    model = NNModel(
        module=nn.Sequential(nn.LazyLinear(4), nn.ReLU(), nn.Linear(4, 1)),
        params=NNModelParams(device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR),
    )
    head = _clone(model.net[2])
    with pytest.raises(ValueError, match="run one forward pass"):
        model.train(params=_params(1), callbacks=[EMACallback(0.9)])
    for name, param in model.net[2].named_parameters():
        assert torch.equal(param, head[name])
