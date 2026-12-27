"""Pass-2 catalog: F-series tests (features).

- F1: warm-resume training via NNTrainParams.resume_from_run_id.
- F2: NNOptimParams.accumulate_grad_batches steps the optimizer every N
  batches; gradient accumulation produces the same final weights as
  training with N×-larger batches (within FP tolerance).
- F5: TensorBoardCallback writes events to the configured log_dir.
- F6: WandbCallback construction without wandb installed raises ImportError
  with a helpful message (we don't require wandb in test env).
- F7: NNModel.to_onnx exports a loadable .onnx file.
- F8: NNTabularDataset wraps a DataFrame into loaders + state.
"""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from nnx.nn.callbacks import TensorBoardCallback, WandbCallback
from nnx.nn.dataset.nn_tabular_dataset import NNTabularDataset
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.nn_model import (
    GradientAccumulationState,
    NNModel,
    TrainStepContext,
    _enumerate_with_last,
    default_train_step,
)
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_scheduler_params import NNSchedulerParams
from nnx.nn.params.nn_train_params import NNTrainParams


def _model():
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


# --- F1: warm-resume training ----------------------------------------------


def test_f1_resume_loads_weights_and_optimizer_state(tmp_path, monkeypatch):
    """Run A for 1 epoch, save checkpoints + opt sidecar; Run B resumes
    from A's LAST and continues training. Run B's starting weights should
    equal Run A's ending weights, and its optimizer should start from
    A's saved Adam state (step counts and moment buffers), not empty."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(7)

    X = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(X, y), batch_size=8)

    base_params = dict(
        train_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
        scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
    )

    # Run A: train fresh.
    model_a = _model()
    run_a = model_a.train(params=NNTrainParams(n_epochs=1, **base_params))
    weights_after_a = {k: v.clone() for k, v in model_a.net.state_dict().items()}

    # The optimizer state sidecar exists for LAST.
    last_pt = tmp_path / "runs" / run_a.id / "checkpoints" / "last.pt"
    assert last_pt.exists()
    assert (last_pt.parent / "last.pt.opt.pt").exists(), "opt sidecar missing"

    # Run B: build a fresh model with random init, resume from Run A's LAST.
    model_b = _model()
    weights_before_b = {k: v.clone() for k, v in model_b.net.state_dict().items()}
    # Sanity: starting weights differ from A's ending weights pre-resume.
    assert any(not torch.equal(weights_before_b[k], weights_after_a[k]) for k in weights_after_a)

    # Train for 0 epochs to isolate the resume — n_epochs=1 trains a bit then
    # save; we want to confirm the resume *replaced* the weights, so check
    # before any further training. Easiest: use a callback that stops after
    # epoch begin (before any batch runs) and inspect weights then.
    # Simpler: drive with n_epochs=1, then assert that weights immediately
    # post-resume match A. Achieved by inspecting via a stop-immediately
    # callback.
    from nnx.nn.callbacks import Callback

    captured = {}

    class _StopAtStart(Callback):
        def on_epoch_begin(self, ctx):
            captured["weights"] = {k: v.clone() for k, v in ctx.model.net.state_dict().items()}
            captured["optimizer"] = copy.deepcopy(ctx.optimizer.state_dict())
            ctx.should_stop = True

    model_b.train(
        params=NNTrainParams(
            n_epochs=1,
            resume_from_run_id=run_a.id,
            resume_from_checkpoint="last",
            **base_params,
        ),
        callbacks=[_StopAtStart()],
    )

    # At epoch_begin (before any batch step), weights should equal A's last.
    for k in weights_after_a:
        assert torch.equal(captured["weights"][k], weights_after_a[k]), f"resume weights diverge from source on {k}"

    # The optimizer state was restored from A's sidecar too: a fresh Adam
    # has an empty ``state`` until its first step, so equality with the
    # saved (non-empty) state proves the sidecar was loaded.
    saved = torch.load(last_pt.parent / "last.pt.opt.pt", weights_only=False)["optimizer"]
    restored = captured["optimizer"]
    assert saved["state"], "fixture degenerate: run A saved an empty optimizer state"
    assert restored["state"].keys() == saved["state"].keys(), "resumed optimizer state was not restored"
    for idx, want in saved["state"].items():
        got = restored["state"][idx]
        assert got.keys() == want.keys(), idx
        for name, value in want.items():
            assert torch.equal(torch.as_tensor(got[name]), torch.as_tensor(value)), f"optimizer state {idx}/{name}"


def test_f1_resume_from_missing_run_id_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _model()
    X = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    loader = DataLoader(TensorDataset(X, y), batch_size=4)

    with pytest.raises(ValueError, match="not found on disk"):
        model.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=loader,
                optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
                scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
                resume_from_run_id="DOES_NOT_EXIST",
                resume_from_checkpoint="last",
            )
        )


# --- F2: gradient accumulation --------------------------------------------


def test_f2_accumulate_grad_batches_only_steps_at_cycle_end(tmp_path, monkeypatch):
    """With accumulate_grad_batches=4, optimizer.step is called once per
    4 batches (not once per batch). Counts steps via spy."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=4)  # 8 batches

    model = _model()

    # Count Adam.step calls: with N=4 and 8 batches the optimizer steps
    # twice (once per 4-batch cycle), not 8 times.
    step_count = 0
    original_step = torch.optim.Adam.step

    def counted_step(optimizer, *args, **kwargs):
        nonlocal step_count
        step_count += 1
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted_step)
    initial_w = {k: v.clone() for k, v in model.net.state_dict().items()}
    model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
                accumulate_grad_batches=4,
            ),
            scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
        )
    )

    assert step_count == 2
    # and those two steps moved the weights
    moved = any(not torch.equal(initial_w[k], model.net.state_dict()[k]) for k in initial_w)
    assert moved


def test_f2_accumulate_grad_batches_steps_trailing_partial_cycle(tmp_path, monkeypatch):
    """A final short accumulation cycle must update weights instead of being dropped."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    loader = DataLoader(
        TensorDataset(torch.randn(12, 4), torch.randint(0, 2, (12,))),
        batch_size=4,
    )
    step_count = 0
    original_step = torch.optim.Adam.step

    def counted_step(optimizer, *args, **kwargs):
        nonlocal step_count
        step_count += 1
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted_step)
    _model().train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
                accumulate_grad_batches=2,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=1,
                cooldown=1,
                threshold=1e-3,
            ),
        )
    )

    assert step_count == 2


def test_f2_enumerate_with_last_uses_observed_final_batch():
    class EstimatedLengthDataset(IterableDataset):
        def __len__(self):
            return 4

        def __iter__(self):
            yield from range(3)

    loader = DataLoader(EstimatedLengthDataset(), batch_size=1)

    observed = [(index, int(batch[0]), is_last) for index, batch, is_last in _enumerate_with_last(loader)]

    assert observed == [(0, 0, False), (1, 1, False), (2, 2, True)]


@pytest.mark.parametrize("accumulate_grad_batches", [2, 4])
@pytest.mark.parametrize("amp_control_flow", [False, True])
def test_f2_accumulation_matches_combined_uneven_batch_update(amp_control_flow, accumulate_grad_batches, monkeypatch):
    class LinearNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2, bias=False)

        def forward(self, X):
            return self.linear(X)

    class StepModel:
        def __init__(self, state):
            self.net = LinearNet()
            self.net.load_state_dict(state)
            self.loss_fn = torch.nn.CrossEntropyLoss()
            self.device = torch.device("cuda" if amp_control_flow else "cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, logits.argmax(dim=1)

    initial = LinearNet()
    initial.linear.weight.data.copy_(torch.tensor([[0.25], [-0.25]]))
    initial_state = initial.state_dict()
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([0, 1])),
        (torch.tensor([[4.0]]), torch.tensor([1])),
    )

    accumulated = StepModel(initial_state)
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    if amp_control_flow:
        monkeypatch.setattr(torch.amp, "autocast", lambda **_kwargs: nullcontext())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    else:
        scaler = None
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=scaler,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=accumulate_grad_batches,
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial_state)
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    combined_optimizer.zero_grad()
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    loss = combined.loss_fn(combined.net(X), Y)
    loss.backward()
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


@pytest.mark.parametrize("loss_kind", ["cross_entropy", "nll"])
@pytest.mark.parametrize("amp_control_flow", [False, True])
def test_f2_accumulation_matches_weighted_ignored_combined_batch(loss_kind, amp_control_flow, monkeypatch):
    class LinearNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2, bias=False)

        def forward(self, X):
            return self.linear(X)

    class StepModel:
        def __init__(self, state):
            self.net = LinearNet()
            self.net.load_state_dict(state)
            loss_type = torch.nn.CrossEntropyLoss if loss_kind == "cross_entropy" else torch.nn.NLLLoss
            self.loss_fn = loss_type(weight=torch.tensor([1.0, 7.0]), ignore_index=-100)
            self.device = torch.device("cuda" if amp_control_flow else "cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            raw = self.net(X)
            logits = raw if loss_kind == "cross_entropy" else torch.log_softmax(raw, dim=1)
            return X, Y, logits, logits.argmax(dim=1)

    initial = LinearNet()
    initial.linear.weight.data.copy_(torch.tensor([[0.25], [-0.25]]))
    initial_state = initial.state_dict()
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([-100, -100])),
        (torch.tensor([[3.0], [4.0]]), torch.tensor([0, 0])),
        (torch.tensor([[5.0]]), torch.tensor([1])),
    )

    accumulated = StepModel(initial_state)
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    if amp_control_flow:
        monkeypatch.setattr(torch.amp, "autocast", lambda **_kwargs: nullcontext())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    else:
        scaler = None
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=scaler,
                grad_clip_norm=0.25,
                extra_metrics=None,
                accumulate_grad_batches=len(batches),
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial_state)
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    raw = combined.net(X)
    logits = raw if loss_kind == "cross_entropy" else torch.log_softmax(raw, dim=1)
    combined.loss_fn(logits, Y).backward()
    torch.nn.utils.clip_grad_norm_(combined.net.parameters(), 0.25)
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


@pytest.mark.parametrize("loss_kind", ["cross_entropy", "nll"])
def test_f2_accumulation_preserves_classification_sum_reduction(loss_kind):
    class LinearNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2, bias=False)

        def forward(self, X):
            return self.linear(X)

    class StepModel:
        def __init__(self, state):
            self.net = LinearNet()
            self.net.load_state_dict(state)
            loss_type = torch.nn.CrossEntropyLoss if loss_kind == "cross_entropy" else torch.nn.NLLLoss
            self.loss_fn = loss_type(weight=torch.tensor([1.0, 7.0]), ignore_index=-100, reduction="sum")
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            raw = self.net(X)
            logits = raw if loss_kind == "cross_entropy" else torch.log_softmax(raw, dim=1)
            return X, Y, logits, logits.argmax(dim=1)

    initial = LinearNet()
    initial.linear.weight.data.copy_(torch.tensor([[0.25], [-0.25]]))
    initial_state = initial.state_dict()
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([0, -100])),
        (torch.tensor([[3.0]]), torch.tensor([1])),
    )

    accumulated = StepModel(initial_state)
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=4,
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial_state)
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    raw = combined.net(X)
    logits = raw if loss_kind == "cross_entropy" else torch.log_softmax(raw, dim=1)
    combined.loss_fn(logits, Y).backward()
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


@pytest.mark.parametrize(
    "loss_fn",
    [
        pytest.param(torch.nn.MSELoss(reduction="sum"), id="mse"),
        pytest.param(torch.nn.BCEWithLogitsLoss(reduction="sum"), id="bce"),
    ],
)
def test_f2_accumulation_preserves_elementwise_sum_reduction(loss_fn):
    class BinaryNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, bias=False)

        def forward(self, X):
            return self.linear(X).squeeze(-1)

    class StepModel:
        def __init__(self, state):
            self.net = BinaryNet()
            self.net.load_state_dict(state)
            self.loss_fn = loss_fn
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, (logits >= 0).to(Y.dtype)

    initial = BinaryNet()
    initial.linear.weight.data.fill_(0.25)
    initial_state = initial.state_dict()
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([0.0, 1.0])),
        (torch.tensor([[3.0]]), torch.tensor([1.0])),
    )

    accumulated = StepModel(initial_state)
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=4,
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial_state)
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    combined.loss_fn(combined.net(X), Y).backward()
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


@pytest.mark.parametrize(
    "loss_fn",
    [
        pytest.param(torch.nn.MSELoss(), id="mse"),
        pytest.param(torch.nn.BCEWithLogitsLoss(), id="bce"),
    ],
)
def test_f2_accumulation_uses_element_count_for_elementwise_means(loss_fn):
    class MatrixNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2, bias=False)

        def forward(self, X):
            return self.linear(X)

    class StepModel:
        def __init__(self, state):
            self.net = MatrixNet()
            self.net.load_state_dict(state)
            self.loss_fn = loss_fn
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, (logits >= 0).to(Y.dtype)

    initial = MatrixNet()
    initial.linear.weight.data.copy_(torch.tensor([[0.25], [-0.25]]))
    initial_state = initial.state_dict()
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([[0.0, 1.0], [1.0, 0.0]])),
        (torch.tensor([[3.0]]), torch.tensor([[1.0, 1.0]])),
    )

    accumulated = StepModel(initial_state)
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=4,
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial_state)
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    combined.loss_fn(combined.net(X), Y).backward()
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


def test_f2_accumulation_calls_cross_entropy_subclass_and_hooks():
    class TrackingCrossEntropy(torch.nn.CrossEntropyLoss):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, logits, target):
            self.calls += 1
            return super().forward(logits, target) + 2.0

    model = _model()
    loss_fn = TrackingCrossEntropy()
    hook_calls = []
    loss_fn.register_forward_hook(lambda *_args: hook_calls.append(True))
    model.loss_fn = loss_fn
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.0)
    batch = (torch.randn(3, 4), torch.tensor([0, 1, 0]))

    edp = default_train_step(
        TrainStepContext(
            model=model,
            batch=batch,
            optimizer=optimizer,
            scaler=None,
            grad_clip_norm=None,
            extra_metrics=None,
            accumulate_grad_batches=1,
            batch_idx=0,
            epoch_idx=0,
            is_last_batch=True,
            accumulation_state=GradientAccumulationState(),
        )
    )

    with torch.no_grad():
        _, Y, logits, _ = model._fwd_pass(batch)
        expected = torch.nn.functional.cross_entropy(logits, Y) + 2.0
    assert edp.loss == pytest.approx(float(expected))
    assert loss_fn.calls == 1
    assert hook_calls == [True]


def test_f2_accumulation_uses_batch_weighting_for_cross_entropy_subclasses():
    class RemappingCrossEntropy(torch.nn.CrossEntropyLoss):
        def forward(self, logits, target):
            remapped = torch.where(target == 0, torch.ones_like(target), target)
            return super().forward(logits, remapped)

    class LinearNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2, bias=False)

        def forward(self, X):
            return self.linear(X)

    class StepModel:
        def __init__(self, state):
            self.net = LinearNet()
            self.net.load_state_dict(state)
            self.loss_fn = RemappingCrossEntropy(weight=torch.tensor([1.0, 7.0]))
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, logits.argmax(dim=1)

    initial = LinearNet()
    initial.linear.weight.data.copy_(torch.tensor([[0.25], [-0.25]]))
    batches = (
        (torch.tensor([[1.0], [2.0]]), torch.tensor([0, 0])),
        (torch.tensor([[3.0]]), torch.tensor([1])),
    )

    accumulated = StepModel(initial.state_dict())
    accumulated_optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    accumulation_state = GradientAccumulationState()
    for batch_idx, batch in enumerate(batches):
        default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=accumulated_optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=len(batches),
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == len(batches) - 1,
                accumulation_state=accumulation_state,
            )
        )

    combined = StepModel(initial.state_dict())
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    X = torch.cat([batch[0] for batch in batches])
    Y = torch.cat([batch[1] for batch in batches])
    combined.loss_fn(combined.net(X), Y).backward()
    combined_optimizer.step()

    assert torch.allclose(accumulated.net.linear.weight, combined.net.linear.weight)


def test_f2_partially_ignored_cycle_records_finite_aggregate_loss_and_metrics():
    class IdentityLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(2))

        def forward(self, X):
            return X + self.offset

    class StepModel:
        def __init__(self, state):
            self.net = IdentityLogits()
            self.net.load_state_dict(state)
            self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, logits.argmax(dim=1)

    initial = IdentityLogits()
    batches = (
        (torch.tensor([[4.0, 0.0], [0.0, 4.0]]), torch.tensor([0, 1])),
        (torch.tensor([[1.0, 0.0]]), torch.tensor([-100])),
    )
    accumulated = StepModel(initial.state_dict())
    optimizer = torch.optim.SGD(accumulated.net.parameters(), lr=0.1)
    state = GradientAccumulationState()
    final_edp = None
    for batch_idx, batch in enumerate(batches):
        final_edp = default_train_step(
            TrainStepContext(
                model=accumulated,
                batch=batch,
                optimizer=optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics={"count": lambda y, _y_hat: len(y)},
                accumulate_grad_batches=2,
                batch_idx=batch_idx,
                epoch_idx=0,
                is_last_batch=batch_idx == 1,
                accumulation_state=state,
            )
        )

    combined = StepModel(initial.state_dict())
    combined_optimizer = torch.optim.SGD(combined.net.parameters(), lr=0.1)
    expected_loss = combined.loss_fn(combined.net(batches[0][0]), batches[0][1])
    expected_loss.backward()
    combined_optimizer.step()

    assert final_edp is not None
    assert final_edp.loss == pytest.approx(float(expected_loss.detach()))
    assert final_edp.error is None
    assert final_edp.extra == {}
    assert torch.allclose(accumulated.net.offset, combined.net.offset)


def test_f2_exact_cross_entropy_filters_ignored_targets_from_metrics():
    class IdentityLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(2))

        def forward(self, X):
            return X + self.offset

    class StepModel:
        def __init__(self):
            self.net = IdentityLogits()
            self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
            self.device = torch.device("cpu")

        def _fwd_pass(self, batch):
            X, Y = batch
            logits = self.net(X)
            return X, Y, logits, logits.argmax(dim=1)

    model = StepModel()
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.0)
    edp = default_train_step(
        TrainStepContext(
            model=model,
            batch=(
                torch.tensor([[0.0, 4.0], [4.0, 0.0], [0.0, 4.0]]),
                torch.tensor([-100, 0, 1]),
            ),
            optimizer=optimizer,
            scaler=None,
            grad_clip_norm=None,
            extra_metrics={"count": lambda y, _y_hat: len(y)},
            accumulate_grad_batches=1,
            batch_idx=0,
            epoch_idx=0,
            is_last_batch=True,
            accumulation_state=GradientAccumulationState(),
        )
    )

    assert edp.accuracy == 1.0
    assert edp.error == 0.0
    assert edp.extra == {"count": 2.0}


@pytest.mark.parametrize("accumulate_grad_batches", [1, 2])
def test_f2_all_ignored_accumulation_cycle_rejects_before_optimizer_step(accumulate_grad_batches):
    model = _model()
    model.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=0.1, weight_decay=0.1)
    before = {name: value.detach().clone() for name, value in model.net.state_dict().items()}
    accumulation_state = GradientAccumulationState()

    for batch_idx in range(accumulate_grad_batches - 1):
        default_train_step(
            TrainStepContext(
                model=model,
                batch=(torch.randn(2, 4), torch.full((2,), -100)),
                optimizer=optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=accumulate_grad_batches,
                batch_idx=batch_idx,
                epoch_idx=0,
                accumulation_state=accumulation_state,
            )
        )

    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        default_train_step(
            TrainStepContext(
                model=model,
                batch=(torch.randn(2, 4), torch.full((2,), -100)),
                optimizer=optimizer,
                scaler=None,
                grad_clip_norm=None,
                extra_metrics=None,
                accumulate_grad_batches=accumulate_grad_batches,
                batch_idx=accumulate_grad_batches - 1,
                epoch_idx=0,
                is_last_batch=True,
                accumulation_state=accumulation_state,
            )
        )

    for name, value in model.net.state_dict().items():
        assert torch.equal(value, before[name])


def test_f2_accumulate_grad_batches_state_round_trip():
    p = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
        accumulate_grad_batches=4,
    )
    rt = NNOptimParams.from_state(p.state())
    assert rt.accumulate_grad_batches == 4


def test_f2_accumulate_grad_batches_default_back_compat():
    """Default value (1) must NOT be in state() — preserves pre-feature run.id."""
    p = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
    )
    assert "accumulate_grad_batches" not in p.state()
    # And from_state of a YAML missing this key still works.
    legacy = {
        "max_lr": 1e-3,
        "momentum": "(0.9, 0.999)",
        "name": "adam",
        "weight_decay": 0.0,
    }
    assert NNOptimParams.from_state(legacy).accumulate_grad_batches == 1


# --- F5: TensorBoardCallback ----------------------------------------------


def test_f5_tensorboard_callback_writes_events(tmp_path, monkeypatch):
    pytest.importorskip("torch.utils.tensorboard")
    monkeypatch.chdir(tmp_path)

    model = _model()
    X = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    loader = DataLoader(TensorDataset(X, y), batch_size=4)

    tb_dir = tmp_path / "tb_logs"
    cb = TensorBoardCallback(log_dir=str(tb_dir))
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
            scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
        ),
        callbacks=[cb],
    )
    # SummaryWriter creates the tfevents file in __init__, so its mere
    # existence proves nothing: read it back and check the logged scalars.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    assert list(tb_dir.glob("events.out.tfevents.*"))
    events = EventAccumulator(str(tb_dir))
    events.Reload()
    tags = set(events.Tags()["scalars"])
    assert {"train/loss", "lr"} <= tags, tags
    assert not any(tag.startswith("val/") for tag in tags), tags  # no val_loader, no val scalars
    (loss_event,) = events.Scalars("train/loss")
    assert loss_event.step == 0
    assert loss_event.value == pytest.approx(run.idps[-1].train_edp.loss, rel=1e-6)
    (lr_event,) = events.Scalars("lr")
    assert lr_event.step == 0 and lr_event.value == pytest.approx(1e-2, rel=1e-6)


def test_f5_tensorboard_callback_without_tensorboard_names_the_extra(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "tensorboard", None)
    monkeypatch.delitem(sys.modules, "torch.utils.tensorboard", raising=False)  # re-import it, not a cached copy
    expected = r'^TensorBoardCallback needs tensorboard: pip install "thekaveh-nnx\[tensorboard\]" \(or pip install tensorboard\)$'
    with pytest.raises(ImportError, match=expected):
        TensorBoardCallback(log_dir=str(tmp_path))


def test_f5_tensorboard_callback_keeps_the_error_of_a_broken_install(tmp_path, monkeypatch):
    """tensorboard is installed but torch's module for it fails to import:
    that error propagates instead of an instruction to install the extra."""
    import sys

    pytest.importorskip("tensorboard")
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    with pytest.raises(ModuleNotFoundError) as raised:
        TensorBoardCallback(log_dir=str(tmp_path))
    assert "thekaveh-nnx" not in str(raised.value)


# --- F6: WandbCallback construction ---------------------------------------


def test_f6_wandb_callback_raises_helpful_error_without_wandb(monkeypatch):
    """When wandb isn't installed, attempting to construct the callback
    raises ImportError naming the extra."""
    import sys

    # Simulate wandb being uninstalled.
    monkeypatch.setitem(sys.modules, "wandb", None)
    expected = r'^WandbCallback needs wandb: pip install "thekaveh-nnx\[wandb\]" \(or pip install wandb\)$'
    with pytest.raises(ImportError, match=expected):
        WandbCallback(project="x")


def test_f6_wandb_callback_starts_its_run_with_the_installed_package(monkeypatch):
    import sys
    import types

    started = []
    fake_wandb = types.SimpleNamespace(init=lambda **kwargs: started.append(kwargs) or "run")
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    callback = WandbCallback(project="x", name="trial")
    assert started == [{"project": "x", "name": "trial"}]
    assert callback._run == "run" and callback._owns_run


# --- F7: ONNX export ------------------------------------------------------


def test_f7_to_onnx_writes_file(tmp_path):
    pytest.importorskip("onnx")
    model = _model()
    onnx_path = tmp_path / "model.onnx"
    example = torch.randn(2, 4)
    out = model.to_onnx(str(onnx_path), example_input=example)
    assert Path(out).exists()
    assert os.path.getsize(out) > 0
    # Validate via the onnx library.
    import onnx

    onnx.checker.check_model(str(onnx_path))


# --- F8: NNTabularDataset -------------------------------------------------


def test_f8_tabular_dataset_basic():
    df = pd.DataFrame(
        {
            "f1": np.random.RandomState(0).randn(100),
            "f2": np.random.RandomState(1).randn(100),
            "label": np.random.RandomState(2).randint(0, 3, 100),
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1", "f2"],
        target_col="label",
        batch_sizes=(16, 16, 16),
        val_proportion=0.2,
        test_proportion=0.2,
    )
    assert ds.input_dim == 2
    assert ds.output_dim == 3
    assert ds.train_loader is not None
    assert ds.val_loader is not None
    assert ds.test_loader is not None

    # Sanity: train loader yields (X, y) of correct dtype.
    X, y = next(iter(ds.train_loader))
    assert X.dtype == torch.float32
    assert y.dtype == torch.long
    assert X.shape[1] == 2


def test_f8_tabular_dataset_no_val_no_test():
    df = pd.DataFrame(
        {
            "f1": np.random.RandomState(0).randn(20),
            "label": np.zeros(20, dtype=int),
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        val_proportion=0.0,
        test_proportion=0.0,
    )
    # With 0 proportions, the loaders for val/test are None.
    assert ds.val_loader is None
    assert ds.test_loader is None


def test_f8_tabular_dataset_rejects_bad_proportions():
    df = pd.DataFrame({"f1": [1.0, 2.0], "label": [0, 1]})
    with pytest.raises(ValueError):
        NNTabularDataset(
            df=df,
            feature_cols=["f1"],
            target_col="label",
            val_proportion=0.6,
            test_proportion=0.6,
        )


def test_f8_tabular_dataset_rejects_empty_df():
    df = pd.DataFrame({"f1": [], "label": []})
    with pytest.raises(ValueError, match="non-empty"):
        NNTabularDataset(
            df=df,
            feature_cols=["f1"],
            target_col="label",
        )


def _split_indices(ds: NNTabularDataset) -> tuple[list[int], list[int], list[int]]:
    """Sorted per-split row indices — shared by the two F8 seed tests."""
    return (
        sorted(ds.train_loader.dataset.indices),
        sorted(ds.val_loader.dataset.indices),
        sorted(ds.test_loader.dataset.indices),
    )


def test_f8_tabular_dataset_seeded_split_is_deterministic():
    """Reproducibility contract: two NNTabularDataset instances built
    from the same DataFrame + same `seed` must yield identical
    train/val/test row allocations. Pre-fix the underlying
    ``random_split`` call had no ``generator=`` arg, so the split
    consumed the global torch RNG — fragile under any intervening
    RNG consumption between ``set_seed(...)`` and dataset construction.
    Mirrors the seeded-split contract NNPreferenceDataset already had."""
    df = pd.DataFrame(
        {
            "f1": np.arange(200, dtype=float),
            "f2": np.arange(200, dtype=float) * 2.0,
            "label": np.arange(200) % 4,
        }
    )

    a = NNTabularDataset(
        df=df,
        feature_cols=["f1", "f2"],
        target_col="label",
        val_proportion=0.2,
        test_proportion=0.2,
        seed=42,
    )
    b = NNTabularDataset(
        df=df,
        feature_cols=["f1", "f2"],
        target_col="label",
        val_proportion=0.2,
        test_proportion=0.2,
        seed=42,
    )
    assert _split_indices(a) == _split_indices(b)

    # Sanity: different seed → different split (probabilistic, but with
    # 200 rows + a 20/20/60 split the chance of accidental equality is
    # astronomically small).
    c = NNTabularDataset(
        df=df,
        feature_cols=["f1", "f2"],
        target_col="label",
        val_proportion=0.2,
        test_proportion=0.2,
        seed=7,
    )
    assert _split_indices(a) != _split_indices(c)


def test_f8_tabular_dataset_seed_none_follows_global_rng():
    """The documented `seed=None` contract: the split falls back to the
    *global* torch RNG, so `torch.manual_seed(N)` controls it and
    different global seeds give different splits. Pre-fix the code
    passed a fresh `torch.Generator()` — which always carries the same
    fixed default seed — so every unseeded split was bit-identical and
    completely deaf to `torch.manual_seed`."""
    df = pd.DataFrame(
        {
            "f1": np.arange(200, dtype=float),
            "f2": np.arange(200, dtype=float) * 2.0,
            "label": np.arange(200) % 4,
        }
    )

    def _build() -> NNTabularDataset:
        return NNTabularDataset(
            df=df,
            feature_cols=["f1", "f2"],
            target_col="label",
            val_proportion=0.2,
            test_proportion=0.2,
        )

    # Same global seed → same split (the split consumes the global RNG).
    torch.manual_seed(123)
    a = _build()
    torch.manual_seed(123)
    b = _build()
    assert _split_indices(a) == _split_indices(b)

    # Different global seed → different split (astronomically unlikely
    # to collide with 200 rows and a 60/20/20 split). This is the
    # assertion the pre-fix constant-generator behavior fails.
    torch.manual_seed(456)
    c = _build()
    assert _split_indices(a) != _split_indices(c)


def test_f8_tabular_dataset_rejects_noncontiguous_labels():
    """Labels {0, 5} would size output_dim=2 from nunique() and only
    fail much later inside cross-entropy — construction now fails fast
    with a remapping hint."""
    df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "label": [0, 5, 0, 5]})
    with pytest.raises(ValueError, match="contiguous"):
        NNTabularDataset(df=df, feature_cols=["f1"], target_col="label")


def test_f8_tabular_dataset_rejects_nan_cells():
    """NaN features flow into NaN losses and a NaN target's float→int64
    cast is undefined (silent class-0 on ARM) — and the contiguity
    check can't see it because pandas min/max/nunique skip NaN.
    Construction must fail fast naming the offending columns."""
    df = pd.DataFrame({"f1": [1.0, float("nan"), 3.0], "label": [0, 1, 0]})
    with pytest.raises(ValueError, match="NaN"):
        NNTabularDataset(df=df, feature_cols=["f1"], target_col="label")


def test_f8_tabular_dataset_rejects_target_in_feature_cols():
    """Silent label leakage: feature_cols containing the target trains
    the model on its own label (near-perfect val accuracy from the
    classic feature_cols=list(df.columns) mistake)."""
    df = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "label": [0, 1, 0]})
    with pytest.raises(ValueError, match="must not appear in feature_cols"):
        NNTabularDataset(df=df, feature_cols=["f1", "label"], target_col="label")


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["f1", "f1", "f2", "label"], r"feature_cols entry 'f1' names 2 DataFrame columns"),
        (["f1", "f2", "label", "label"], r"target_col 'label' names 2 DataFrame columns"),
    ],
)
@pytest.mark.parametrize("standardize", [False, True])
def test_f8_tabular_dataset_refuses_a_name_the_frame_holds_twice(columns, match, standardize):
    """Both columns became features while input_dim counted the name once."""
    rows = [[0.0, 1.0, 2.0, 0], [1.0, 2.0, 3.0, 1], [2.0, 3.0, 4.0, 0], [3.0, 4.0, 5.0, 1]]
    if columns[-2] == "label":
        rows = [[*row[:2], row[3], row[3]] for row in rows]
    df = pd.DataFrame(rows, columns=columns)
    with pytest.raises(ValueError, match=match):
        NNTabularDataset(df=df, feature_cols=["f1", "f2"], target_col="label", standardize=standardize)


def test_f8_tabular_dataset_keeps_a_name_repeated_in_feature_cols():
    df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "label": [0, 1, 0, 1]})
    ds = NNTabularDataset(df=df, feature_cols=["f1", "f1"], target_col="label", val_proportion=0, test_proportion=0)
    assert ds.input_dim == 2 == next(iter(ds.train_loader))[0].shape[1]


@pytest.mark.parametrize(
    "labels, match",
    [
        ([0.2, 1.2], "finite integers"),
        ([0.0, float("inf")], "non-finite"),
    ],
)
def test_f8_tabular_dataset_rejects_non_integral_or_non_finite_labels(labels, match):
    df = pd.DataFrame({"f1": [1.0, 2.0], "label": labels})
    with pytest.raises(ValueError, match=match):
        NNTabularDataset(df=df, feature_cols=["f1"], target_col="label")


# --- F8: NNTabularDataset regression-target support (target_dtype) ---------


def test_tabular_regression_accepts_float_targets():
    """Non-integral float targets that classification rejects now succeed
    when `target_dtype` is set to a float dtype (regression contract)."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": [0.5, 1.2, 2.7, 3.1, 0.4] * 4,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    assert ds.train_loader is not None


def test_tabular_regression_skips_contiguity_check():
    """Non-contiguous float targets (e.g. {0.5, 2.3, 7.8}) succeed — the
    classification contiguity check is skipped under `target_dtype`."""
    df = pd.DataFrame(
        {
            "f1": np.arange(24, dtype=float),
            "label": [0.5, 2.3, 7.8] * 8,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    assert ds.output_dim == 1


def test_tabular_regression_output_dim_is_one():
    """Regression fixes `output_dim=1` regardless of the number of unique
    target values (classification would size it at n_unique)."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": [0.1, 0.2, 0.3, 0.4, 0.5] * 4,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    assert ds.output_dim == 1


def test_tabular_regression_target_dtype_preserved():
    """The target tensor carried by the loaders is cast to `target_dtype`
    (torch.float32), not the default int64 classification cast, and is
    shaped `(batch, 1)` to line up with a model whose final linear layer
    has one output (avoids the silent `(batch, 1)` vs `(batch,)` MSELoss
    broadcast trap)."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": [0.5, 1.2, 2.7, 3.1, 0.4] * 4,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    _X, y = next(iter(ds.train_loader))
    assert y.dtype == torch.float32
    assert y.dim() == 2 and y.shape[1] == 1


def test_tabular_regression_still_rejects_nan():
    """Finiteness is still required under `target_dtype` — NaN/Inf targets
    are poison for regression too."""
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0],
            "label": [0.5, float("nan"), 2.5],
        }
    )
    with pytest.raises(ValueError, match="NaN"):
        NNTabularDataset(
            df=df,
            feature_cols=["f1"],
            target_col="label",
            target_dtype=torch.float32,
        )


def test_tabular_regression_rejects_inf_targets():
    """Inf targets slip past the earlier `isna()` check (pandas treats Inf
    as not-NaN) but must still be rejected by the unconditional
    `np.isfinite` guard — proving the finiteness check is reached in
    regression mode, not just classification."""
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0],
            "label": [0.5, 1.0, float("inf")],
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        NNTabularDataset(
            df=df,
            feature_cols=["f1"],
            target_col="label",
            target_dtype=torch.float32,
        )


def test_tabular_classification_default_unchanged():
    """Back-compat: with `target_dtype` unset (None), the target is cast
    to int64 (long) and the contiguity check is still enforced."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": np.arange(20) % 3,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        val_proportion=0.0,
        test_proportion=0.0,
    )
    assert ds.output_dim == 3
    _X, y = next(iter(ds.train_loader))
    assert y.dtype == torch.long
    # Classification targets stay 1-D `(batch,)` (CrossEntropyLoss convention).
    assert y.dim() == 1

    # Non-contiguous integer labels still raise under the default.
    bad_df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "label": [0, 5, 0, 5]})
    with pytest.raises(ValueError, match="contiguous"):
        NNTabularDataset(df=bad_df, feature_cols=["f1"], target_col="label")


@pytest.mark.parametrize("dtype", [torch.int32, torch.long, torch.bool])
def test_tabular_regression_rejects_integer_dtype(dtype):
    """`target_dtype` must be a floating-point dtype. Passing an integer
    dtype is rejected because it's a footgun: `torch.long` is what
    classification already casts to internally, so passing it explicitly
    would silently switch to regression mode (skip the contiguity check,
    force `output_dim=1`) — the opposite of what the caller asked for."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": np.arange(20) % 3,
        }
    )
    with pytest.raises(ValueError, match="floating-point dtype"):
        NNTabularDataset(
            df=df,
            feature_cols=["f1"],
            target_col="label",
            target_dtype=dtype,
        )


def test_tabular_regression_state_excludes_target_dtype():
    """`target_dtype` must NOT appear in `state()` — the dataset is not
    part of `run.id`, so a regression run and a classification run on
    the same config hash to the same id (matches `feature_dtype` / `seed`
    precedent). Locks the back-compat invariant the F2 omit-when-default
    tests already guard for params dataclasses."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": [0.5, 1.2, 2.7, 3.1, 0.4] * 4,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    state = ds.state()
    assert "target_dtype" not in state, state
    # `output_dim` IS in state — it's the model-shape contract.
    assert state["output_dim"] == 1


def test_tabular_regression_val_test_loaders_preserve_dtype_and_shape():
    """The val/test loaders share the same target tensor as train, so
    they must also yield the regression dtype and `(batch, 1)` shape.
    Exercises the `n_val > 0` / `n_test > 0` branches under regression."""
    df = pd.DataFrame(
        {
            "f1": np.arange(40, dtype=float),
            "label": [0.5, 1.2, 2.7, 3.1, 0.4, 0.9, 1.1, 2.0] * 5,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float32,
        val_proportion=0.2,
        test_proportion=0.2,
    )
    for loader in (ds.train_loader, ds.val_loader, ds.test_loader):
        assert loader is not None
        _X, y = next(iter(loader))
        assert y.dtype == torch.float32
        assert y.dim() == 2 and y.shape[1] == 1


def test_tabular_regression_accepts_float64():
    """`torch.float64` is a legitimate regression dtype (double-precision)
    and must pass the `is_floating_point` guard — exercises that the
    validation accepts more than just `torch.float32`."""
    df = pd.DataFrame(
        {
            "f1": np.arange(20, dtype=float),
            "label": [0.5, 1.2, 2.7, 3.1, 0.4] * 4,
        }
    )
    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=torch.float64,
        val_proportion=0.0,
        test_proportion=0.0,
    )
    assert ds.output_dim == 1
    _X, y = next(iter(ds.train_loader))
    assert y.dtype == torch.float64
    assert y.dim() == 2 and y.shape[1] == 1


@pytest.mark.parametrize(
    ("target_dtype", "expected_dtype", "expected_shape"),
    [
        (None, torch.long, (4,)),
        (torch.float32, torch.float32, (4, 1)),
    ],
)
def test_tabular_numeric_string_targets_use_validated_values(target_dtype, expected_dtype, expected_shape):
    """Numeric strings accepted by validation must also reach the target tensor."""
    df = pd.DataFrame(
        {
            "f1": np.arange(4, dtype=float),
            "label": ["0", "1", "0", "1"],
        }
    )

    ds = NNTabularDataset(
        df=df,
        feature_cols=["f1"],
        target_col="label",
        target_dtype=target_dtype,
        batch_sizes=(4, None, None),
        val_proportion=0.0,
        test_proportion=0.0,
    )

    _X, y = next(iter(ds.train_loader))
    assert y.dtype == expected_dtype
    assert tuple(y.shape) == expected_shape
    assert sorted(y.flatten().tolist()) == [0, 0, 1, 1]


# --- FIX-023: non-finite feature admission -----------------------------------


def _tabular(df, **kwargs):
    return NNTabularDataset(df=df, target_col="y", val_proportion=0.0, test_proportion=0.0, **kwargs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "+inf", "-inf"])
def test_tabular_nonfinite_features_name_columns(bad):
    df = pd.DataFrame({"ok": [1.0, 2.0, 3.0], "x": [1.0, bad, 3.0], "y": [0, 1, 0]})
    with pytest.raises(ValueError) as info:
        _tabular(df, feature_cols=["ok", "x"])
    message = str(info.value)
    assert "['x']" in message and "'ok'" not in message
    assert "torch.float32" in message


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")], ids=["+inf", "-inf"])
@pytest.mark.parametrize("dtype", [torch.int64, torch.bool], ids=str)
def test_tabular_source_infinity_rejected_before_integer_bool_cast(bad, dtype):
    """int64 / bool conversion would silently absorb infinity (INT64 extreme,
    ``True``), so the check runs on the source values before the cast."""
    df = pd.DataFrame({"x": [1.0, bad], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"non-finite") as info:
        _tabular(df, feature_cols=["x"], feature_dtype=dtype)
    assert str(dtype) in str(info.value) and "['x']" in str(info.value)


def test_tabular_float_cast_overflow():
    """A finite float64 source narrowed to float16 becomes inf after
    conversion: rejected for features and for a regression target."""
    df = pd.DataFrame({"x": [1.0, 100000.0], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"overflow") as info:
        _tabular(df, feature_cols=["x"], feature_dtype=torch.float16)
    assert "['x']" in str(info.value) and "torch.float16" in str(info.value)

    target_df = pd.DataFrame({"x": [1.0, 2.0], "y": [0.5, 100000.0]})
    with pytest.raises(ValueError, match=r"overflow") as info:
        _tabular(target_df, feature_cols=["x"], target_dtype=torch.float16)
    assert "'y'" in str(info.value) and "torch.float16" in str(info.value)


def test_tabular_ignores_unmodeled_nonfinite_columns():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "unused": [float("inf"), float("nan"), 1.0, 2.0], "y": [0, 1, 0, 1]})
    ds = _tabular(df, feature_cols=["x"])
    X, _ = next(iter(ds.train_loader))
    assert torch.isfinite(X).all()


@pytest.mark.parametrize(
    ("values", "dtype"),
    [([1, 2, 3], torch.int64), ([True, False, True], torch.bool), ([1, 2, 3], torch.float16)],
    ids=["int64", "bool", "int-to-float16"],
)
def test_tabular_finite_integer_and_bool_features_still_build(values, dtype):
    df = pd.DataFrame({"x": values, "y": [0, 1, 0]})
    ds = _tabular(df, feature_cols=["x"], feature_dtype=dtype)
    X, _ = next(iter(ds.train_loader))
    assert X.dtype == dtype and X.shape == (3, 1)


@pytest.mark.parametrize(
    ("numeric", "dtype"),
    [
        (np.array([1.5, -2.0, 3.0]), torch.float32),
        (np.array([1.5, -2.0, 3.0], dtype=np.float32), torch.float64),
        (np.array([1, 2, 3]), torch.int64),
    ],
    ids=["float64-to-float32", "float32-to-float64", "int64"],
)
def test_tabular_boolean_features_next_to_numeric_ones_build(numeric, dtype):
    """FIX-194: a bool column beside a numeric one made the frame's array
    ``object``, which torch.tensor refused; the booleans become 0 and 1."""
    df = pd.DataFrame({"x": numeric, "flag": [True, False, True], "y": [0, 1, 0]})
    ds = _tabular(df, feature_cols=["x", "flag"], feature_dtype=dtype)
    X = torch.cat([batch[0] for batch in ds.train_loader])
    expected = torch.tensor(np.column_stack([numeric, [1, 0, 1]]), dtype=dtype)
    assert X.dtype == dtype
    assert torch.equal(X[X[:, 0].argsort()], expected[expected[:, 0].argsort()])


# --- FIX-235: pandas nullable feature columns ----------------------------------


def _nullable_base() -> pd.DataFrame:
    """NumPy-dtype columns. ``convert_dtypes()`` turns x and x2 into Float64, n and n2 into Int64, and flag and
    flag2 into boolean."""
    return pd.DataFrame(
        {
            "x": [1.5, -2.0, 3.0],
            "x2": [0.25, 0.5, -4.0],
            "n": [1, 0, 2],
            "n2": [7, 8, 9],
            "flag": [True, False, True],
            "flag2": [False, False, True],
            "y": [0, 1, 0],
        }
    )


def _feature_rows(ds: NNTabularDataset) -> tuple[torch.dtype, list[tuple]]:
    """The feature tensor's dtype and its rows in sorted order (the train loader shuffles)."""
    X = torch.cat([batch[0] for batch in ds.train_loader])
    return X.dtype, sorted(map(tuple, X.tolist()))


def test_tabular_nullable_feature_columns_build():
    """FIX-235: Float64, Int64 and boolean columns side by side made the frame's array ``object``, which
    torch.tensor refused. Each column is read as its NumPy dtype (a boolean as 0 and 1)."""
    df = _nullable_base()[["x", "n", "flag", "y"]].convert_dtypes()
    assert [str(dtype) for dtype in df.dtypes] == ["Float64", "Int64", "boolean", "Int64"]
    dtype, rows = _feature_rows(_tabular(df, feature_cols=["x", "n", "flag"]))
    assert dtype == torch.float32
    assert rows == [(-2.0, 0.0, 0.0), (1.5, 1.0, 1.0), (3.0, 2.0, 1.0)]


@pytest.mark.parametrize(
    ("columns", "dtype"),
    [
        (["n", "n2"], torch.float32),  # two columns of one nullable dtype are an object array too
        (["x", "x2"], torch.float32),
        (["x", "n"], torch.float32),
        (["n", "flag"], torch.float32),
        (["x", "flag"], torch.float32),
        (["x", "n", "flag"], torch.float32),
        (["n", "n"], torch.float32),  # one column selected twice
        (["x", "n", "flag"], torch.float64),
        (["n", "n2"], torch.int64),
        (["n", "flag"], torch.int64),
    ],
    ids=lambda value: "+".join(value) if isinstance(value, list) else str(value),
)
def test_tabular_several_nullable_columns_give_the_tensor_of_the_numpy_frame(columns, dtype):
    """Two or more nullable feature columns, of one dtype or mixed, build the tensor the frame gives with NumPy
    dtypes."""
    base = _nullable_base()
    built = _tabular(base.convert_dtypes(), feature_cols=columns, feature_dtype=dtype)
    assert _feature_rows(built) == _feature_rows(_tabular(base, feature_cols=columns, feature_dtype=dtype))


@pytest.mark.parametrize("columns", [["n"], ["x"], ["flag"], ["flag", "flag2"]], ids="+".join)
def test_tabular_one_nullable_column_or_only_booleans_keep_their_tensor(columns):
    """These built before FIX-235 on pandas 3.1 (one nullable column converts by itself, and FIX-194 covers
    booleans): they keep the NumPy frame's tensor."""
    base = _nullable_base()
    built = _tabular(base.convert_dtypes(), feature_cols=columns)
    assert _feature_rows(built) == _feature_rows(_tabular(base, feature_cols=columns))


def test_tabular_narrow_nullable_columns_and_a_numpy_neighbour_build():
    """Float32, Int8 and UInt16 are read as float32, int8 and uint16, and a nullable column builds beside a
    NumPy one."""
    base = _nullable_base()
    df = base.astype({"x": "Float32", "n": "Int8", "n2": "UInt16"})  # x2 stays NumPy float64
    expected = base.astype({"x": np.float32, "n": np.int8, "n2": np.uint16})
    columns = ["x", "n", "n2", "x2"]
    assert _feature_rows(_tabular(df, feature_cols=columns)) == _feature_rows(_tabular(expected, feature_cols=columns))


def test_tabular_arrow_backed_columns_build():
    pytest.importorskip("pyarrow")
    base = _nullable_base()
    df = base.convert_dtypes(dtype_backend="pyarrow")
    assert [str(df[name].dtype) for name in ("x", "n", "flag")] == [
        "double[pyarrow]",
        "int64[pyarrow]",
        "bool[pyarrow]",
    ]
    columns = ["x", "n", "flag"]
    assert _feature_rows(_tabular(df, feature_cols=columns)) == _feature_rows(_tabular(base, feature_cols=columns))


def test_tabular_a_missing_value_in_a_nullable_column_is_still_refused_by_name():
    """``pd.NA`` is refused by the NaN check, before the columns are cast to NumPy dtypes."""
    df = _nullable_base().convert_dtypes()
    df.loc[1, "n"] = pd.NA
    with pytest.raises(ValueError, match=r"NaN values in columns \['n'\]"):
        _tabular(df, feature_cols=["x", "n", "flag"])


def test_tabular_rejection_leaves_frame_and_rng_untouched(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"x": [1.0, float("inf"), 3.0], "y": [0, 1, 0]})
    frame_before = df.copy(deep=True)
    rng_before = torch.default_generator.get_state()
    with pytest.raises(ValueError):
        NNTabularDataset(df=df, feature_cols=["x"], target_col="y", val_proportion=0.3)
    pd.testing.assert_frame_equal(df, frame_before)
    assert torch.equal(torch.default_generator.get_state(), rng_before)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("values", "dtype"),
    [([1.0, 1e30], torch.int64), ([1.0, 300.0], torch.int8), ([1, 300], torch.int8), ([0.0, -1.0], torch.uint8)],
    ids=["float-int64", "float-int8", "int-int8", "negative-uint8"],
)
def test_tabular_integer_cast_range_is_checked_in_source_precision(values, dtype):
    """Finite values an integer feature_dtype cannot hold would wrap on
    conversion (1e30 → INT64 extreme, 300 → 44 in int8)."""
    df = pd.DataFrame({"x": values, "y": [0, 1]})
    with pytest.raises(ValueError, match=r"outside the range") as info:
        _tabular(df, feature_cols=["x"], feature_dtype=dtype)
    assert "['x']" in str(info.value) and str(dtype) in str(info.value)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [([-128.9, 127.9], torch.int8), ([-0.5, 255.5], torch.uint8), ([-(2.0**63), 2.0**62], torch.int64)],
    ids=["int8-truncates-in-range", "uint8-truncates-in-range", "int64-extreme"],
)
def test_tabular_integer_cast_range_boundaries_are_admitted(values, dtype):
    df = pd.DataFrame({"x": values, "y": [0, 1]})
    ds = _tabular(df, feature_cols=["x"], feature_dtype=dtype)
    assert next(iter(ds.train_loader))[0].dtype == dtype


def test_tabular_overflow_names_duplicate_label_columns():
    df = pd.DataFrame({"x": [1.0, 100000.0], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"overflow feature_dtype=torch.float16") as info:
        _tabular(df, feature_cols=["x", "x"], feature_dtype=torch.float16)
    assert "['x']" in str(info.value)


def test_tabular_complex_narrowing_overflow_is_rejected():
    df = pd.DataFrame({"x": np.array([1 + 0j, 1e300j], dtype=np.complex128), "y": [0, 1]})
    with pytest.raises(ValueError, match=r"overflow feature_dtype=torch.complex64"):
        _tabular(df, feature_cols=["x"], feature_dtype=torch.complex64)


def test_tabular_label_rejection_happens_before_the_split():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [0, 5, 0, 5]})
    rng_before = torch.default_generator.get_state()
    with pytest.raises(ValueError, match="contiguous"):
        NNTabularDataset(df=df, feature_cols=["x"], target_col="y", val_proportion=0.25)
    assert torch.equal(torch.default_generator.get_state(), rng_before)


def test_tabular_nonfinite_target_message_names_dtype():
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [0.5, float("inf")]})
    with pytest.raises(ValueError, match=r"non-finite.*target_dtype=torch.float32"):
        _tabular(df, feature_cols=["x"], target_dtype=torch.float32)
