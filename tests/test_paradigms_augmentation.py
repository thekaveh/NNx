"""Tests for nnx.paradigms.augmentation — Mixup + CutMix."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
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
    cutmix_train_step_factory,
    mixup_train_step_factory,
    set_seed,
)
from tests import _task_steps as tasks

# -------------------------------------------------------------------------
# Mixup
# -------------------------------------------------------------------------


def _supervised_model() -> NNModel:
    return NNModel(
        net_params=NNParams(
            input_dim=8,
            output_dim=3,
            hidden_dims=[16],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )


def _supervised_loader(n: int = 64) -> DataLoader:
    torch.manual_seed(0)
    X = torch.randn(n, 8)
    y = torch.randint(0, 3, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=16, shuffle=False)


def test_mixup_factory_validates_alpha():
    with pytest.raises(ValueError, match="alpha"):
        mixup_train_step_factory(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        mixup_train_step_factory(alpha=-0.1)


def test_mixup_train_loop_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    model = _supervised_model()
    # Snapshot weights — the test would otherwise pass even if Mixup did
    # nothing (e.g., if lam always ended up 1.0 → standard training).
    pre = {n: p.clone() for n, p in model.net.named_parameters()}

    loader = _supervised_loader()
    run = model.train(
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
        train_step_fn=mixup_train_step_factory(alpha=0.4),
    )
    losses = [idp.train_edp.loss for idp in run.idps]
    assert len(losses) > 0
    assert all(lo is not None and torch.isfinite(torch.tensor(lo)).item() for lo in losses)
    # Some parameter must have moved — proves Mixup did SOMETHING, not no-op.
    moved = any(not torch.equal(pre[n], p.detach()) for n, p in model.net.named_parameters())
    assert moved, "Mixup train step ran but model weights did not change"


def test_mixup_reports_weighted_accuracy(tmp_path, monkeypatch):
    """Mixup's `accuracy` field should be the lam-weighted correctness,
    not the raw top-1 — useful to spot accidental contract drift."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    model = _supervised_model()
    loader = _supervised_loader(n=16)
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-3,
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
        train_step_fn=mixup_train_step_factory(alpha=0.4),
    )
    # accuracy + error must sum to 1 (Mixup uses 1 - weighted_acc as
    # the error signal, so this is a self-consistency check).
    for idp in run.idps:
        edp = idp.train_edp
        assert edp.accuracy is not None
        assert (edp.f1, edp.precision, edp.recall) == (None, None, None)
        assert edp.error is not None
        assert abs((edp.accuracy + edp.error) - 1.0) < 1e-6


# -------------------------------------------------------------------------
# CutMix
# -------------------------------------------------------------------------


class _TinyImageNet(nn.Module):
    """A minimal conv classifier so CutMix has a 4D batch to work on."""

    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4 * 4 * 4, n_classes)
        # Stash a placeholder ".params" so callers that inspect
        # `self.net.params` directly (the FeedFwdNN convention) don't
        # AttributeError. NNModel.train() itself reads `self.net_params`
        # on the model, which is set during NNModel.__init__.
        self.params = None

    def forward(self, x):
        h = torch.relu(self.conv(x))
        return self.head(h.flatten(1))

    def unpack_batch(self, batch):
        return (batch[0],), batch[1]


def _image_model() -> NNModel:
    """An NNModel whose net is the tiny conv above. The NNParams
    placeholder is unused — CutMix only needs forward() + unpack_batch()."""
    m = NNModel(
        net_params=NNParams(
            input_dim=3 * 4 * 4,
            output_dim=3,
            hidden_dims=[],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )
    m.net = _TinyImageNet(n_classes=3).to(m.device)
    return m


def _image_loader(n: int = 32) -> DataLoader:
    torch.manual_seed(0)
    X = torch.randn(n, 3, 4, 4)
    y = torch.randint(0, 3, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)


def test_cutmix_factory_validates_alpha():
    with pytest.raises(ValueError, match="alpha"):
        cutmix_train_step_factory(alpha=0.0)


def test_cutmix_rejects_non_image_input():
    """CutMix needs 4D input — a 2D tabular batch should raise loudly,
    not produce silently wrong results."""
    model = _supervised_model()  # 2D input
    loader = _supervised_loader(n=16)
    step_fn = cutmix_train_step_factory(alpha=1.0)
    # Drive a single batch through the step manually to surface the
    # validation error (NNModel.train wraps everything in a tqdm loop).
    from nnx.nn.nn_model import TrainStepContext

    batch = next(iter(loader))
    optimizer = Optims.ADAM(
        net=model.net,
        lr_start=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
    )
    ctx = TrainStepContext(
        model=model,
        batch=batch,
        optimizer=optimizer,
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=None,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
    )
    with pytest.raises(ValueError, match="4D image input") as raised:
        step_fn(ctx)
    assert "Use Mixup" in str(raised.value)  # a floating lower-rank input can be mixed


def test_cutmix_sends_rank_2_token_ids_to_the_causal_lm_task():
    """Mixup refuses integer input, so CutMix's rank refusal must not
    recommend it for token ids."""
    from nnx.nn.nn_model import TrainStepContext

    model = _supervised_model()
    ctx = TrainStepContext(
        model=model,
        batch=(torch.randint(0, 8, (4, 8)), torch.randint(0, 3, (4,))),
        optimizer=Optims.ADAM(net=model.net, lr_start=1e-3, momentum=(0.9, 0.999), weight_decay=0.0),
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=None,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
    )
    with pytest.raises(ValueError, match="4D image input") as raised:
        cutmix_train_step_factory()(ctx)
    assert "nnx.lm_tasks.CausalLMTask" in str(raised.value)
    assert "Cast integer features to float" in str(raised.value)  # integer features that are not tokens
    assert "Mixup" not in str(raised.value)


def test_mixup_tells_integer_features_to_cast_to_float():
    """Integer features need not be token ids (uint8 pixels or tabular
    codes): the refusal tells them to cast, and token ids where to go."""
    from nnx.nn.nn_model import TrainStepContext

    model = _supervised_model()
    ctx = TrainStepContext(
        model=model,
        batch=(torch.randint(0, 255, (4, 8), dtype=torch.uint8), torch.randint(0, 3, (4,))),
        optimizer=Optims.ADAM(net=model.net, lr_start=1e-3, momentum=(0.9, 0.999), weight_decay=0.0),
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=None,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
    )
    with pytest.raises(ValueError, match=r"mixup step.*torch\.uint8.*cast integer features to float") as raised:
        mixup_train_step_factory()(ctx)
    assert "nnx.lm_tasks.CausalLMTask" in str(raised.value)


def test_cutmix_train_loop_runs_on_4d_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    model = _image_model()
    # Snapshot pre-train weights so we can verify the step actually moved
    # something — without this, a regression that turns CutMix into a no-op
    # (or a single forward without backward) would still satisfy a pure
    # loss-finiteness check. Mirrors the Mixup / SimCLR pattern.
    pre = {n: p.clone() for n, p in model.net.named_parameters()}

    loader = _image_loader()
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-3,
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
        train_step_fn=cutmix_train_step_factory(alpha=1.0),
    )
    losses = [idp.train_edp.loss for idp in run.idps]
    assert len(losses) > 0
    assert all(lo is not None and torch.isfinite(torch.tensor(lo)).item() for lo in losses)
    assert all(idp.train_edp.accuracy is not None and idp.train_edp.f1 is None for idp in run.idps)
    moved = any(not torch.equal(pre[n], p.detach()) for n, p in model.net.named_parameters())
    assert moved, "CutMix train step ran but model weights did not change"


def _augmented_fit(factory, *, seed, n_epochs=2, data_id="aug", factory_seed=0, **resume):
    image = factory is cutmix_train_step_factory
    loader = _image_loader() if image else _supervised_loader()
    torch.manual_seed(factory_seed)  # the ambient RNG when the step is built
    step = factory(alpha=0.4)
    model = _image_model() if image else _supervised_model()
    torch.manual_seed(99)  # the same initial weights for every call
    for parameter in model.net.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    run = model.train(
        params=NNTrainParams(
            n_epochs=n_epochs,
            seed=seed,
            data_id=data_id,
            overwrite_existing=True,
            train_loader=loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            **resume,
        ),
        train_step_fn=step,
    )
    return run, {name: tensor.clone() for name, tensor in model.net.state_dict().items()}


@pytest.mark.parametrize("factory", [mixup_train_step_factory, cutmix_train_step_factory])
def test_augmentation_draws_follow_the_run_seed(factory, tmp_path, monkeypatch):
    """Lambda (and the CutMix box) come from the torch RNG at step time:
    NNTrainParams.seed controls them, so equal seeds train equal weights
    whatever the RNG state when the step was built, and different seeds
    differ. (A generator seeded when the factory ran made "again" differ.)"""
    monkeypatch.chdir(tmp_path)
    _, first = _augmented_fit(factory, seed=1, data_id="a", factory_seed=0)
    _, again = _augmented_fit(factory, seed=1, data_id="b", factory_seed=12345)
    _, other = _augmented_fit(factory, seed=2, data_id="c")
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert any(not torch.equal(first[k], other[k]) for k in first)


@pytest.mark.parametrize("factory", [mixup_train_step_factory, cutmix_train_step_factory])
def test_a_resumed_augmentation_run_continues_the_uninterrupted_one(factory, tmp_path, monkeypatch):
    """A stateful resume restores the torch RNG, which now carries the
    lambda (and CutMix box) stream: 1 + 1 epochs equal 2 epochs."""
    monkeypatch.chdir(tmp_path)
    _, whole = _augmented_fit(factory, seed=3, data_id="whole")
    half, _ = _augmented_fit(factory, seed=3, n_epochs=1, data_id="split")
    _, resumed = _augmented_fit(factory, seed=3, n_epochs=1, data_id="split", resume_from_run_id=half.id)
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)


@pytest.mark.parametrize("family", ["mixup", "cutmix"])
def test_augmentation_supervised_terms_use_normalized_nll(family):
    """FIX-001: Mixup / CutMix interpolate two supervised terms through the
    model's loss_fn; under native NLL both must be normalized so the run
    matches the CE-configured model from identical state and RNG."""
    import copy

    import torch.nn.functional as F

    from nnx import Optims, TrainStepContext
    from nnx.paradigms import cutmix_train_step_factory, mixup_train_step_factory

    torch.manual_seed(0)
    if family == "mixup":
        model_ce = _supervised_model()
        X, Y = next(iter(_supervised_loader()))
        factory = lambda: mixup_train_step_factory(alpha=0.4)  # noqa: E731
    else:
        model_ce = _image_model()
        X, Y = next(iter(_image_loader()))
        factory = lambda: cutmix_train_step_factory(alpha=1.0)  # noqa: E731
    model_nll = copy.deepcopy(model_ce)
    model_nll.loss_fn = torch.nn.NLLLoss()

    results = []
    for model in (model_ce, model_nll):
        optimizer = Optims.ADAM(net=model.net, lr_start=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
        ctx = TrainStepContext(
            model=model,
            batch=(X, Y),
            optimizer=optimizer,
            scaler=None,
            grad_clip_norm=None,
            extra_metrics=None,
            accumulate_grad_batches=1,
            batch_idx=0,
            epoch_idx=0,
            is_last_batch=True,
        )
        torch.manual_seed(123)  # same λ / permutation / cut box for both
        results.append(factory()(ctx).loss)
    assert results[0] is not None and results[1] is not None
    assert results[1] == pytest.approx(results[0], rel=1e-6)
    for (name, p_ce), (_, p_nll) in zip(
        model_ce.net.named_parameters(), model_nll.net.named_parameters(), strict=False
    ):
        assert torch.allclose(p_ce, p_nll, atol=1e-6), name

    # Direct hard-term oracle with λ pinned: the normalized loss on the
    # un-mixed batch is what a λ=1 draw would report.
    with torch.no_grad():
        raw = model_nll.net(X)
    assert float(F.nll_loss(F.log_softmax(raw, dim=1), Y)) == pytest.approx(float(F.cross_entropy(raw, Y)), rel=1e-6)


# -------------------------------------------------------------------------
# A declared TaskSpec (#513)
# -------------------------------------------------------------------------

STEPS = {"mixup": (mixup_train_step_factory, Nets.FEED_FWD), "cutmix": (cutmix_train_step_factory, Nets.CONV)}


def _inputs(net: Nets) -> torch.Tensor:
    return tasks.IMAGES if net is Nets.CONV else tasks.X


@pytest.mark.parametrize("name", STEPS)
def test_mixing_takes_no_update_on_an_all_ignored_batch(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    factory, net = STEPS[name]
    base = tasks.categorical(net=net)
    reference, _ = tasks.fit(base, tasks.ALL_IGNORED, inputs=_inputs(net), weight_decay=tasks.DECAY)
    trained, run = tasks.fit(
        base, tasks.ALL_IGNORED, inputs=_inputs(net), weight_decay=tasks.DECAY, train_step_fn=factory()
    )
    assert tasks.moved(reference, base) == 0.0 and tasks.moved(trained, base) == 0.0
    record = tasks.record(run)
    assert (record.kind, record.count, record.status, record.loss) == ("categorical", 0, "empty", None)


@pytest.mark.parametrize("ignore_index", [-1, 255])
@pytest.mark.parametrize("name", STEPS)
def test_mixing_masks_an_out_of_range_ignore_index(name, ignore_index, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    factory, net = STEPS[name]
    Y = torch.tensor([ignore_index, 1, 2, ignore_index, 1, 2])
    _, run = tasks.fit(tasks.categorical(ignore_index, net=net), Y, inputs=_inputs(net), train_step_fn=factory())
    record = tasks.record(run)  # no IndexError: each permuted target masks its ignored rows
    assert (record.kind, record.count, record.status) == ("categorical", 4, "ok")
    assert record.loss is not None and 0.0 <= record.accuracy <= 1.0


def test_mixup_masks_each_permuted_target_through_the_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tasks.categorical()
    set_seed(0)
    _, run = tasks.fit(base, tasks.MIXED, train_step_fn=mixup_train_step_factory())
    set_seed(0)  # the same lambda and permutation as the step draws
    lam = float(torch.distributions.Beta(torch.tensor(0.4), torch.tensor(0.4)).sample())
    perm = torch.randperm(6)
    with torch.no_grad():
        logits = base.net(lam * tasks.X + (1.0 - lam) * tasks.X[perm])

        def masked(target):
            keep = target != 0
            return F.cross_entropy(logits[keep], target[keep])

        expected = lam * masked(tasks.MIXED) + (1.0 - lam) * masked(tasks.MIXED[perm])
    assert tasks.record(run).loss == pytest.approx(float(expected), rel=1e-5)


def test_mixup_mixes_the_record_metrics_of_both_permuted_targets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tasks.categorical(-1, seed=1)
    Y = torch.tensor([-1, 0, 1, 2, 0, 1])
    set_seed(2)
    _, run = tasks.fit(base, Y, train_step_fn=mixup_train_step_factory())
    set_seed(2)  # the same lambda and permutation as the step draws
    lam = float(torch.distributions.Beta(torch.tensor(0.4), torch.tensor(0.4)).sample())
    perm = torch.randperm(6)
    with torch.no_grad():
        predicted = base.net(lam * tasks.X + (1.0 - lam) * tasks.X[perm]).argmax(dim=1)

    def accuracy(target):
        keep = target != -1
        return float((predicted[keep] == target[keep]).float().mean())

    acc_a, acc_b = accuracy(Y), accuracy(Y[perm])
    assert acc_a != acc_b  # the seed tells a mixed record from the first target's alone
    record = tasks.record(run)
    expected = lam * acc_a + (1.0 - lam) * acc_b
    assert record.accuracy == pytest.approx(expected, rel=1e-5)
    assert record.error == pytest.approx(1.0 - expected, rel=1e-5)


def test_mixup_masks_nan_multilabel_targets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tasks.model(TaskSpec.multilabel(3), loss=Losses.BINARY_CROSS_ENTROPY)
    _, run = tasks.fit(base, tasks.multilabel_targets(), train_step_fn=mixup_train_step_factory())  # no divergence
    record = tasks.record(run)
    assert (record.kind, record.count, record.status) == ("multilabel", 12, "ok")
    assert set(record.metrics) == {"subset_accuracy", "element_accuracy"}


@pytest.mark.parametrize("name", STEPS)
def test_mixing_refuses_a_regression_task_before_any_run(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    factory, net = STEPS[name]
    base = tasks.model(TaskSpec.regression(2), net=net, loss=Losses.MEAN_SQUARED_ERROR, output_dim=2)
    with pytest.raises(TaskValidationError, match=f"{name}_train_step_factory.*regression task"):
        tasks.fit(base, torch.randn(6, 2), inputs=_inputs(net), train_step_fn=factory())
    assert tasks.no_run_left(tmp_path)
