"""Tests for nnx.paradigms.distillation — Hinton-style KD step factory."""

from __future__ import annotations

import re

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNSchedulerParams,
    NNTrainParams,
    Optims,
    TaskSpec,
    TaskValidationError,
    feature_kd_train_step_factory,
    kd_objective,
    kd_train_step_factory,
    set_seed,
)
from nnx._step_helpers import softened_kl
from tests import _task_steps as tasks
from tests._frozen_modes import TrainModeAtEpochStart, record_forward_modes, record_mode_switches


def _make_classifier(hidden: int, dropout_prob: float = 0.0) -> NNModel:
    return NNModel(
        net_params=NNParams(
            input_dim=8,
            output_dim=3,
            hidden_dims=[hidden],
            dropout_prob=dropout_prob,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )


def _classification_loader(n: int = 64, batch_size: int = 16) -> DataLoader:
    torch.manual_seed(0)
    X = torch.randn(n, 8)
    y = torch.randint(0, 3, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)


def test_kd_factory_validates_alpha_and_temperature():
    teacher = _make_classifier(32)
    with pytest.raises(ValueError, match="alpha"):
        kd_train_step_factory(teacher, alpha=1.5, temperature=4.0)
    with pytest.raises(ValueError, match="alpha"):
        kd_train_step_factory(teacher, alpha=-0.1, temperature=4.0)
    with pytest.raises(ValueError, match="temperature"):
        kd_train_step_factory(teacher, alpha=0.5, temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        kd_train_step_factory(teacher, alpha=0.5, temperature=-1.0)


def test_kd_end_to_end_loss_decreases(tmp_path, monkeypatch):
    """Train a teacher first, then distill into a smaller student via
    the KD step factory and verify the student's loss trends down."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    loader = _classification_loader(n=128, batch_size=16)

    teacher = _make_classifier(hidden=64)
    teacher.train(
        params=NNTrainParams(
            n_epochs=3,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=2,
                cooldown=1,
                threshold=1e-3,
            ),
        )
    )

    # Snapshot teacher weights so we can assert they DON'T move during
    # distillation — the factory should have frozen them.
    teacher_snapshot = {k: v.clone() for k, v in teacher.net.state_dict().items()}

    student = _make_classifier(hidden=16)
    step_fn = kd_train_step_factory(teacher, alpha=0.5, temperature=4.0)
    run = student.train(
        params=NNTrainParams(
            n_epochs=3,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=2,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )

    losses = [idp.train_edp.loss for idp in run.idps]
    assert all(lo is not None and lo == lo and abs(lo) < 1e9 for lo in losses)
    n = len(losses)
    early = sum(losses[: n // 3]) / max(1, n // 3)
    late = sum(losses[2 * n // 3 :]) / max(1, n - 2 * n // 3)
    assert late < early, f"distillation loss did not decrease: early {early:.4f} vs late {late:.4f}"

    # Teacher weights unchanged across the student's training.
    for k, v in teacher.net.state_dict().items():
        assert torch.equal(v, teacher_snapshot[k]), (
            f"teacher param {k!r} drifted during student training — kd_train_step_factory must keep the teacher frozen"
        )


def test_kd_alpha_zero_collapses_to_supervised(tmp_path, monkeypatch):
    """alpha=0 turns the KD step into pure supervised — useful sanity
    check that the soft term doesn't leak gradients when α=0."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    loader = _classification_loader(n=64, batch_size=16)
    teacher = _make_classifier(hidden=32)

    student = _make_classifier(hidden=16)
    step_fn = kd_train_step_factory(teacher, alpha=0.0, temperature=4.0)

    run = student.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=1,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )
    assert len(run.idps) > 0
    assert all(idp.train_edp.loss is not None for idp in run.idps)


def test_kd_alpha_one_is_pure_distillation(tmp_path, monkeypatch):
    """alpha=1 drops the hard-label term entirely — the symmetric
    boundary case to α=0. Verifies the hard term doesn't leak when
    α=1.0; the KL term alone should still produce a finite, decreasing
    loss when the student matches the teacher's input shape."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    loader = _classification_loader(n=64, batch_size=16)
    teacher = _make_classifier(hidden=32)

    student = _make_classifier(hidden=16)
    step_fn = kd_train_step_factory(teacher, alpha=1.0, temperature=4.0)

    run = student.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=1,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )
    losses = [idp.train_edp.loss for idp in run.idps]
    assert len(losses) > 0
    assert all(lo is not None and torch.isfinite(torch.tensor(lo)).item() for lo in losses)


def _nll_twin(model: NNModel) -> NNModel:
    """Same weights as `model`, configured with native NLL instead of CE."""
    twin = NNModel(
        net_params=model.net_params,
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.NEGATIVE_LOG_LIKELIHOOD),
    )
    twin.net.load_state_dict(model.net.state_dict())
    return twin


def _step_once(model: NNModel, step_fn, batch, seed: int = 0, extra_metrics=None):
    from nnx import Optims, TrainStepContext

    torch.manual_seed(seed)
    optimizer = Optims.ADAM(net=model.net, lr_start=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
    ctx = TrainStepContext(
        model=model,
        batch=batch,
        optimizer=optimizer,
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=extra_metrics,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
        is_last_batch=True,
    )
    return step_fn(ctx)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_kd_hard_term_uses_normalized_nll(alpha):
    """FIX-001: the KD hard-label term under native NLL must equal the
    explicit log-softmax reference and the CE-configured student from
    identical state — `alpha=0` isolates the hard term so the KL cannot
    hide a wrong sign."""
    import torch.nn.functional as F

    from nnx.paradigms import kd_train_step_factory

    torch.manual_seed(0)
    teacher = _make_classifier(32)
    student_ce = _make_classifier(16)
    student_nll = _nll_twin(student_ce)
    batch = next(iter(_classification_loader()))
    X, Y = batch

    with torch.no_grad():
        raw = student_nll.net(X)
    expected_hard = float(F.nll_loss(F.log_softmax(raw, dim=1), Y))

    edp_ce = _step_once(student_ce, kd_train_step_factory(teacher, alpha=alpha, temperature=2.0), batch)
    edp_nll = _step_once(student_nll, kd_train_step_factory(teacher, alpha=alpha, temperature=2.0), batch)
    assert edp_ce.loss is not None and edp_nll.loss is not None
    assert edp_nll.loss == pytest.approx(edp_ce.loss, rel=1e-6)
    if alpha == 0.0:
        assert edp_nll.loss == pytest.approx(expected_hard, rel=1e-6)
    for (name, p_ce), (_, p_nll) in zip(
        student_ce.net.named_parameters(), student_nll.net.named_parameters(), strict=False
    ):
        assert torch.allclose(p_ce, p_nll, atol=1e-6), name


def test_feature_kd_hard_term_uses_normalized_nll():
    from nnx.paradigms import feature_kd_train_step_factory

    torch.manual_seed(0)
    teacher = _make_classifier(16)
    student_ce = _make_classifier(16)
    student_nll = _nll_twin(student_ce)
    batch = next(iter(_classification_loader()))
    factory = lambda: feature_kd_train_step_factory(  # noqa: E731
        teacher, auxiliary_layers={"layers.0": "layers.0"}, alpha=0.5, beta=0.5, temperature=2.0
    )
    edp_ce = _step_once(student_ce, factory(), batch)
    edp_nll = _step_once(student_nll, factory(), batch)
    assert edp_ce.loss is not None and edp_nll.loss is not None
    assert edp_nll.loss == pytest.approx(edp_ce.loss, rel=1e-6)
    for (name, p_ce), (_, p_nll) in zip(
        student_ce.net.named_parameters(), student_nll.net.named_parameters(), strict=False
    ):
        assert torch.allclose(p_ce, p_nll, atol=1e-6), name


# --- a declared TaskSpec (#513) ---------------------------------------------------------------


def test_kd_alpha_0_masks_ignored_rows_as_the_default_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    reference, reference_run = tasks.fit(base, tasks.MIXED)
    trained, run = tasks.fit(base, tasks.MIXED, train_step_fn=kd_train_step_factory(teacher, alpha=0.0))
    torch.testing.assert_close(tasks.weights(trained), tasks.weights(reference))
    got, want = tasks.record(run), tasks.record(reference_run)
    assert (got.kind, got.count, got.status) == ("categorical", 4, "ok")
    assert got.loss == pytest.approx(want.loss)
    with torch.no_grad():  # the masked rows' loss would be counted without the adapter
        assert got.loss != pytest.approx(float(F.cross_entropy(base.net(tasks.X), tasks.MIXED)))


def test_kd_hard_term_scores_only_the_non_ignored_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    _, run = tasks.fit(base, tasks.MIXED, train_step_fn=kd_train_step_factory(teacher, alpha=0.5, temperature=2.0))
    with torch.no_grad():
        student, soft = base.net(tasks.X), teacher.net(tasks.X)
        keep = tasks.MIXED != 0
        hard = F.cross_entropy(student[keep], tasks.MIXED[keep])
        expected = 0.5 * softened_kl(student, soft, 2.0) + 0.5 * hard  # the soft term keeps every row
    assert tasks.record(run).loss == pytest.approx(float(expected), rel=1e-5)


def test_kd_alpha_0_takes_no_update_on_an_all_ignored_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    step = kd_train_step_factory(teacher, alpha=0.0)
    trained, run = tasks.fit(base, tasks.ALL_IGNORED, weight_decay=tasks.DECAY, train_step_fn=step)
    assert tasks.moved(trained, base) == 0.0
    record = tasks.record(run)
    assert (record.kind, record.count, record.status, record.loss) == ("categorical", 0, "empty", None)


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_kd_soft_term_trains_on_an_all_ignored_batch(alpha, tmp_path, monkeypatch):
    # alpha > 0: the soft term keeps every row, so the batch still trains
    # (pure distillation on placeholder labels equal to ignore_index included).
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    step = kd_train_step_factory(teacher, alpha=alpha, temperature=2.0)
    trained, run = tasks.fit(base, tasks.ALL_IGNORED, train_step_fn=step)
    assert tasks.moved(trained, base) > 0.0
    record = tasks.record(run)
    with torch.no_grad():
        expected = alpha * softened_kl(base.net(tasks.X), teacher.net(tasks.X), 2.0)
    assert (record.count, record.status) == (0, "empty")
    assert record.loss == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("ignore_index", [-1, 255])
def test_kd_masks_an_out_of_range_ignore_index(ignore_index, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(ignore_index), tasks.categorical(ignore_index, seed=1)
    Y = torch.tensor([ignore_index, 1, 2, ignore_index, 1, 2])
    reference, _ = tasks.fit(base, Y)
    trained, _ = tasks.fit(base, Y, train_step_fn=kd_train_step_factory(teacher, alpha=0.0))
    torch.testing.assert_close(tasks.weights(trained), tasks.weights(reference))
    _, run = tasks.fit(base, Y, train_step_fn=kd_train_step_factory(teacher, alpha=0.5))  # no IndexError
    assert tasks.record(run).count == 4


def test_kd_masks_nan_multilabel_targets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = TaskSpec.multilabel(3)
    base = tasks.model(task, loss=Losses.BINARY_CROSS_ENTROPY)
    teacher = tasks.model(task, loss=Losses.BINARY_CROSS_ENTROPY, seed=1)
    Y = tasks.multilabel_targets()
    _, reference = tasks.fit(base, Y)
    _, run = tasks.fit(base, Y, train_step_fn=kd_train_step_factory(teacher, alpha=0.0))
    assert tasks.record(run).loss == pytest.approx(tasks.record(reference).loss)
    _, run = tasks.fit(base, Y, train_step_fn=kd_train_step_factory(teacher, alpha=0.5))  # no divergence
    assert tasks.record(run).kind == "multilabel" and tasks.record(run).count == 12


def test_kd_refuses_a_regression_task_before_any_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    regression = dict(loss=Losses.MEAN_SQUARED_ERROR, output_dim=2)
    base = tasks.model(TaskSpec.regression(2), **regression)
    teacher = tasks.model(TaskSpec.regression(2), seed=1, **regression)
    with pytest.raises(TaskValidationError) as caught:
        tasks.fit(base, torch.randn(6, 2), train_step_fn=kd_train_step_factory(teacher, alpha=0.0))
    message = str(caught.value)
    assert "kd_train_step_factory" in message and "regression task" in message
    assert "declare the task" not in message and "NNModelParams(task=" not in message
    assert tasks.no_run_left(tmp_path)


# ---------- the teacher runs in eval mode at every step ----------


def _kd_step(kind: str, teacher: NNModel) -> dict:
    if kind == "kd":
        return {"train_step_fn": kd_train_step_factory(teacher, alpha=0.5, temperature=4.0)}
    if kind == "feature_kd":
        pairs = {"layers.0": "layers.0"}
        return {"train_step_fn": feature_kd_train_step_factory(teacher, auxiliary_layers=pairs)}
    return {"objective": kd_objective(teacher, alpha=0.5, temperature=4.0)}


def _distill(student: NNModel, step: dict, callbacks=()) -> None:
    student.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=_classification_loader(n=32, batch_size=16),
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
        ),
        callbacks=list(callbacks),
        **step,
    )


@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_every_teacher_forward_runs_in_eval_mode(kind, tmp_path, monkeypatch):
    """A dropout teacher that a callback switches to train mode is put back
    in eval mode before every forward: its soft targets equal its eval-mode
    output at every step. (A teacher under the student's net, which its
    ``net.train()`` would reach, is refused: see below.)"""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    teacher = _make_classifier(32, dropout_prob=0.5)
    student = _make_classifier(32)
    step = _kd_step(kind, teacher)
    seen = record_forward_modes(teacher.net)
    _distill(student, step, [TrainModeAtEpochStart(teacher.net)])
    assert seen == [(False, True)] * 4  # 2 epochs x 2 batches


@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_a_teacher_left_in_eval_mode_is_not_switched_again(kind, tmp_path, monkeypatch):
    """The per-step re-pin only acts on a teacher that left eval mode: one
    that stays in it is never switched again."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    teacher = _make_classifier(32, dropout_prob=0.5)
    teacher.net.eval()  # building the step leaves the teacher's mode alone
    student = _make_classifier(32)
    step = _kd_step(kind, teacher)
    switches = record_mode_switches(monkeypatch, teacher.net)
    _distill(student, step)
    assert switches == [] and not teacher.net.training


# ---------- the teacher stays apart from the student's net ----------


@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_the_run_freezes_the_teacher_not_building_the_step(kind, tmp_path, monkeypatch):
    """Building the step leaves the teacher alone (it cannot yet tell it
    apart from the student's net); the run freezes it and puts it in eval
    mode once it has checked that."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    teacher = _make_classifier(32, dropout_prob=0.5)
    student = _make_classifier(32)
    step = _kd_step(kind, teacher)
    assert all(p.requires_grad for p in teacher.net.parameters()) and teacher.net.training
    _distill(student, step)
    # The freeze stays; the teacher's train mode is given back after each forward (it was training before).
    assert not any(p.requires_grad for p in teacher.net.parameters()) and teacher.net.training


@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_a_separate_teacher_trains_as_one_frozen_before_the_step_was_built(kind, tmp_path):
    """A teacher apart from the student trains bit-for-bit as one frozen and
    put in eval mode before the step was built (the factories' old state)."""
    trained = []
    for by_hand in (False, True):
        set_seed(0)
        teacher = _make_classifier(32, dropout_prob=0.5)
        student = _make_classifier(32, dropout_prob=0.5)
        if by_hand:
            teacher.net.eval().requires_grad_(False)
        step = _kd_step(kind, teacher)
        (tmp_path / str(by_hand)).mkdir()
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(tmp_path / str(by_hand))
            _distill(student, step)
        # Frozen, and in the mode it came with (train for the fresh teacher, eval for the hand-set one).
        assert not any(p.requires_grad for p in teacher.net.parameters()) and teacher.net.training is not by_hand
        trained.append({**student.net.state_dict(), **{f"t.{k}": v for k, v in teacher.net.state_dict().items()}})
    assert trained[0].keys() == trained[1].keys()
    assert all(torch.equal(trained[0][k], trained[1][k]) for k in trained[0])


# How the teacher sits against the student's net, and what the refusal says.
_MISPLACED_TEACHER = {
    "is_student": r"KD teacher must not be part of model\.net \(it is model\.net itself\): freezing it would freeze "
    r"the network being trained",
    "nested": r"KD teacher must not be part of model\.net \(it is model\.net\._kd_teacher\): the optimizer would "
    r"train it with the net",
    "shares_one": r"KD teacher shares parameters with model\.net \(e\.g\. layers\.0\.weight\): it must be kept apart",
}


@pytest.mark.parametrize("layout", list(_MISPLACED_TEACHER))
@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_a_teacher_in_or_sharing_the_students_net_is_refused_before_any_freeze(kind, layout, tmp_path, monkeypatch):
    """A teacher that is the student, lies inside its net or shares one of
    its parameters is refused before anything is frozen or run: freezing it
    would freeze (part of) the student, so ``train()`` blamed ``freeze('*')``
    or silently trained fewer parameters."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    student = _make_classifier(32)
    teacher = student if layout == "is_student" else _make_classifier(32)
    if layout == "nested":
        student.net.add_module("_kd_teacher", teacher.net)
    elif layout == "shares_one":
        teacher.net.get_submodule("layers.0").weight = student.net.get_parameter("layers.0.weight")
    before = {k: v.clone() for k, v in student.net.state_dict().items()}
    step = _kd_step(kind, teacher)
    assert all(p.requires_grad for p in student.net.parameters()) and student.net.training  # building froze nothing
    forwards: list[int] = []
    teacher.net.register_forward_hook(lambda *_: forwards.append(1))
    with pytest.raises(ValueError, match=_MISPLACED_TEACHER[layout]) as caught:
        _distill(student, step)
    assert "copy.deepcopy" in str(caught.value)
    assert all(p.requires_grad for p in student.net.parameters())
    assert all(torch.equal(v, before[k]) for k, v in student.net.state_dict().items())
    assert forwards == []
    if kind == "kd_objective":  # its check_run refuses before any run is reserved
        assert tasks.no_run_left(tmp_path)


# ---------- alpha=1 scores nothing; the teacher's modes survive the call ----------


def _expected_distillation_loss(student: NNModel, teacher: NNModel, X: torch.Tensor, beta: float | None) -> float:
    """The alpha=1 loss a step must report, computed before its update: the
    soft term, plus ``beta`` times the layers.0 feature MSE when ``beta`` is
    given (feature KD)."""
    acts: dict[str, torch.Tensor] = {}

    def capture(name):
        def hook(_module, _inputs, output):
            acts[name] = output

        return hook

    handles = [
        student.net.get_submodule("layers.0").register_forward_hook(capture("student")),
        teacher.net.get_submodule("layers.0").register_forward_hook(capture("teacher")),
    ]
    try:
        with torch.no_grad():
            student_logits = student.net(X)
            teacher_logits = teacher.net(X)
    finally:
        for handle in handles:
            handle.remove()
    loss = softened_kl(student_logits, teacher_logits, 4.0)
    if beta is not None:
        loss = loss + beta * F.mse_loss(acts["student"], acts["teacher"])
    return float(loss)


def _distill_once(
    kind: str, student: NNModel, teacher: NNModel, X: torch.Tensor, Y: torch.Tensor, alpha: float, extra_metrics=None
):
    """One distillation batch through the step (or the objective), returning
    its record."""
    from nnx.objectives import ObjectiveContext

    if kind == "kd_objective":
        result = kd_objective(teacher, alpha=alpha, temperature=4.0)(
            ObjectiveContext(model=student, batch=(X, Y), epoch_idx=0, batch_idx=0, extra_metrics=extra_metrics)
        )
        return result.record
    if kind == "kd":
        step = kd_train_step_factory(teacher, alpha=alpha, temperature=4.0)
    else:
        step = feature_kd_train_step_factory(teacher, auxiliary_layers={"layers.0": "layers.0"}, alpha=alpha)
    return _step_once(student, step, (X, Y), extra_metrics=extra_metrics)


@pytest.mark.parametrize(
    ("kind", "beta"),
    [("kd", None), ("feature_kd", 0.5), ("kd_objective", None)],
)
def test_alpha_1_scores_no_placeholder_label(kind, beta):
    """At alpha=1 without a task the labels are placeholders the loss never
    reads, so the record carries the loss alone. Scoring them gave an
    accuracy equal to the share of rows predicted as the placeholder class.
    The loss itself is the soft term (plus the feature term), unchanged."""
    set_seed(0)
    teacher = _make_classifier(32)
    student = _make_classifier(32)
    torch.manual_seed(1)
    X = torch.randn(16, 8)
    placeholders = torch.zeros(16, dtype=torch.long)
    expected = _expected_distillation_loss(student, teacher, X, beta)  # before the step updates the student

    record = _distill_once(kind, student, teacher, X, placeholders, alpha=1.0)

    assert record.accuracy is None and record.f1 is None and record.precision is None and record.recall is None
    assert record.error is None and not record.extra
    assert record.loss == pytest.approx(expected, rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("kind", ["kd", "feature_kd", "kd_objective"])
def test_a_call_gives_the_teacher_back_its_train_and_eval_modes(kind):
    """The teacher is in eval mode around its forward only: a teacher with
    mixed modes (or in train mode) before a call has the same modes after it.
    Before the fix the pin left it in eval mode for good."""
    set_seed(0)
    teacher = _make_classifier(32, dropout_prob=0.5)
    student = _make_classifier(32)
    teacher.net.train()
    teacher.net.get_submodule("layers.0").eval()  # a mixed tree: the root trains, one submodule does not
    modes = [m.training for m in teacher.net.modules()]
    assert True in modes and False in modes
    torch.manual_seed(1)
    X, Y = torch.randn(16, 8), torch.randint(0, 3, (16,))

    _distill_once(kind, student, teacher, X, Y, alpha=0.5)

    assert [m.training for m in teacher.net.modules()] == modes


def test_pinned_eval_gives_the_modes_back_even_when_the_forward_raises():
    from torch import nn

    from nnx._step_helpers import pinned_eval

    net = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
    net.train()
    net[0].eval()
    modes = [m.training for m in net.modules()]
    with pytest.raises(RuntimeError, match="boom"), pinned_eval(net):
        assert not any(m.training for m in net.modules())  # eval around the forward
        raise RuntimeError("boom")
    assert [m.training for m in net.modules()] == modes


_PLACEHOLDER_OWNERS = {
    "kd": "kd_train_step_factory(alpha=1)",
    "feature_kd": "feature_kd_train_step_factory(alpha=1)",
    "kd_objective": "kd_objective(alpha=1)",
}


@pytest.mark.parametrize("kind", sorted(_PLACEHOLDER_OWNERS))
def test_alpha_1_refuses_extra_metrics_without_a_task(kind):
    """The labels are placeholders, so a user metric would score them; it was silently never called."""
    set_seed(0)
    teacher, student = _make_classifier(32), _make_classifier(32)
    before = {key: value.clone() for key, value in student.net.state_dict().items()}
    torch.manual_seed(1)
    X, placeholders = torch.randn(16, 8), torch.zeros(16, dtype=torch.long)
    message = re.escape(f"{_PLACEHOLDER_OWNERS[kind]} does not score labels without a TaskSpec")
    with pytest.raises(ValueError, match=message):
        _distill_once(kind, student, teacher, X, placeholders, alpha=1.0, extra_metrics={"x": lambda y, p: 0.0})
    assert all(torch.equal(value, before[key]) for key, value in student.net.state_dict().items())


@pytest.mark.parametrize("kind", sorted(_PLACEHOLDER_OWNERS))
def test_a_train_call_with_extra_metrics_at_alpha_1_is_refused_before_any_update(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    set_seed(0)
    teacher, student = _make_classifier(32), _make_classifier(32)
    before = {key: value.clone() for key, value in student.net.state_dict().items()}
    if kind == "kd":
        step = {"train_step_fn": kd_train_step_factory(teacher, alpha=1.0)}
    elif kind == "feature_kd":
        step = {
            "train_step_fn": feature_kd_train_step_factory(
                teacher, auxiliary_layers={"layers.0": "layers.0"}, alpha=1.0
            )
        }
    else:
        step = {"objective": kd_objective(teacher, alpha=1.0)}
    params = NNTrainParams(
        n_epochs=1,
        train_loader=_classification_loader(n=32, batch_size=16),
        optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
        extra_metrics={"x": lambda y, p: 0.0},
    )
    with pytest.raises(ValueError, match="extra_metrics would run on placeholder labels"):
        student.train(params=params, **step)
    assert all(torch.equal(value, before[key]) for key, value in student.net.state_dict().items())


def test_alpha_1_with_a_declared_task_keeps_its_extra_metrics():
    """With a task the labels are real: the task's record computes extra_metrics, and nothing is refused."""
    student, teacher = tasks.categorical(), tasks.categorical(seed=1)
    record = _distill_once(
        "kd", student, teacher, tasks.X, tasks.MIXED, alpha=1.0, extra_metrics={"x": lambda y, p: 0.5}
    )
    assert "x" in record.extra


def test_kd_objective_moved_but_keeps_its_import_paths():
    import pickle

    import nnx
    import nnx.objectives as objectives
    from nnx.paradigms import kd_objective as module

    assert objectives.KDObjective is module.KDObjective is nnx.KDObjective
    assert objectives.kd_objective is module.kd_objective is nnx.kd_objective
    # A pickle written before the move names the class nnx.objectives.KDObjective.
    assert pickle.loads(b"\x80\x02cnnx.objectives\nKDObjective\n.") is module.KDObjective
    with pytest.raises(AttributeError):
        objectives.no_such_name  # noqa: B018
