"""FEAT-205: the quantile task kind, the pinball loss and quantile predictions."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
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
    NNTrainParams,
    TaskSpec,
    TaskValidationError,
    set_seed,
)
from nnx.losses import PinballLoss, pinball_loss
from nnx.prediction import PredictionValidationError, QuantilePrediction
from nnx.tasks import task_adapter

LEVELS = (0.1, 0.5, 0.9)


def _model(task=TaskSpec.quantile(LEVELS), loss=Losses.PINBALL, output_dim=3):
    set_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=3, output_dim=output_dim, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=loss, task=task),
    )


def _data(n=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=g)
    y = x.sum(dim=1) + 0.3 * torch.randn(n, generator=g)
    return x, y


def _reference(q_pred, target, quantiles):
    """The roadmap study's quantile_loss_per_series, summed over series and divided by cells."""
    target = target[:, None]
    mask = (~torch.isnan(target)).float()
    target = torch.nan_to_num(target)
    loss = 2 * torch.abs((target - q_pred) * ((target <= q_pred).float() - quantiles.view(1, -1, 1))) * mask
    return loss.mean(-1).sum(-1)


def test_task_spec_quantile_validates_and_round_trips():
    spec = TaskSpec.quantile([0.1, 0.5, 0.9])
    assert (spec.kind, spec.num_outputs, spec.quantiles) == ("quantile", 3, LEVELS)
    assert spec.state() == {"version": 1, "kind": "quantile", "num_outputs": 3, "quantiles": [0.1, 0.5, 0.9]}
    assert TaskSpec.from_state(spec.state()) == spec
    assert "quantiles" not in TaskSpec.regression(2).state()
    for bad, match in (
        ((), "at least one quantile level"),
        ((0.5, 0.1), "strictly increasing"),
        ((0.0, 0.5), r"quantiles\[0\]"),
        ((0.5, 1.0), r"quantiles\[1\]"),
        ("0.5", "sequence of numbers"),
    ):
        with pytest.raises(TaskValidationError, match=match):
            TaskSpec.quantile(bad)
    with pytest.raises(TaskValidationError, match="apply to quantile tasks only, not regression"):
        TaskSpec("regression", quantiles=(0.5,))
    with pytest.raises(TaskValidationError, match="takes no labels"):
        TaskSpec("quantile", quantiles=(0.5,), labels=("a",))
    with pytest.raises(TaskValidationError, match="2 quantile level"):
        TaskSpec("quantile", 3, quantiles=(0.1, 0.9))


def test_pinball_loss_matches_the_studys_formula_and_a_hand_count():
    g = torch.Generator().manual_seed(0)
    output = torch.randn(4, 3, 5, generator=g, dtype=torch.float64)
    target = torch.randn(4, 5, generator=g, dtype=torch.float64)
    levels = torch.tensor(LEVELS, dtype=torch.float64)
    # no masked cell: the study's per-series loss, averaged over the series
    assert float(pinball_loss(output, target, LEVELS)) == pytest.approx(
        float(_reference(output, target, levels).mean())
    )
    target[1, 2] = math.nan
    valid = ~torch.isnan(target)
    by_hand = 0.0
    for i in range(4):
        for h in range(5):
            if valid[i, h]:
                for j, tau in enumerate(LEVELS):
                    u = float(target[i, h] - output[i, j, h])
                    by_hand += 2 * max(tau * u, (tau - 1) * u)
    assert float(pinball_loss(output, target, LEVELS, valid=valid)) == pytest.approx(by_hand / 19)


@pytest.mark.parametrize("levels", [(10, 50, 90), (0.0,), (1.0,), (-0.5,), (math.nan,), (0.5, 1.5)])
def test_pinball_levels_outside_0_1_are_refused(levels):
    with pytest.raises(ValueError, match=r"PinballLoss needs quantile levels strictly between 0 and 1.*quantiles\["):
        PinballLoss(levels)
    with pytest.raises(ValueError, match=r"pinball_loss needs quantile levels strictly between 0 and 1.*quantiles\["):
        pinball_loss(torch.zeros(2, len(levels)), torch.zeros(2), levels)


def test_pinball_levels_may_be_a_tensor_an_array_or_unordered():
    output, target = torch.randn(4, 3), torch.randn(4)
    want = pinball_loss(output, target, [0.25, 0.5, 0.75])
    for levels in (torch.tensor([0.25, 0.5, 0.75]), np.array([0.25, 0.5, 0.75])):
        assert torch.equal(pinball_loss(output, target, levels), want)
        assert torch.equal(PinballLoss(levels)(output, target), want)
    torch.testing.assert_close(PinballLoss((0.75, 0.5, 0.25))(output.flip(1), target), want)


def test_an_unbound_pinball_loss_refuses_to_score():
    loss = Losses.PINBALL()
    assert isinstance(loss, PinballLoss) and loss.quantiles is None
    with pytest.raises(ValueError, match="has no quantile levels"):
        loss(torch.zeros(2, 3), torch.zeros(2))


def test_a_quantile_task_trains_evaluates_and_predicts_quantiles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _model()
    x, y = _data()
    y[3] = math.nan  # a masked target
    params = (
        NNTrainParams(n_epochs=3, optim=NNOptimParams.builder().sgd(max_lr=0.05, momentum=0.0).build())
        .with_train_loader(DataLoader(TensorDataset(x, y), batch_size=7))
        .with_val_loader(DataLoader(TensorDataset(x, y), batch_size=7))
    )
    run = model.train(params=params)
    record = run.idps[-1].val_edp
    assert record is not None and record.kind == "quantile" and record.count == 39
    assert set(record.metrics) == {"pinball", "wql", "coverage", "crossing_rate", "mae_median"}

    evaluated = model.evaluate(DataLoader(TensorDataset(x, y), batch_size=7))
    whole = model.evaluate(DataLoader(TensorDataset(x, y), batch_size=40))
    assert dict(evaluated.metrics) == pytest.approx(dict(whole.metrics))
    with torch.no_grad():
        out = model.net(x).double()
    valid = ~torch.isnan(y)
    yv = y.double()[valid]
    ov = out[valid]
    assert evaluated.metrics["pinball"] == pytest.approx(float(pinball_loss(ov, yv, LEVELS)))
    assert evaluated.loss == pytest.approx(evaluated.metrics["pinball"], rel=1e-5)
    assert evaluated.metrics["wql"] == pytest.approx(evaluated.metrics["pinball"] * 39 / (3 * float(yv.abs().sum())))
    assert evaluated.metrics["coverage"] == pytest.approx(float(((yv >= ov[:, 0]) & (yv <= ov[:, 2])).double().mean()))
    assert evaluated.metrics["mae_median"] == pytest.approx(float((ov[:, 1] - yv).abs().mean()))
    crossed = (ov[:, 1:] < ov[:, :-1]).any(dim=1).double().mean()
    assert evaluated.metrics["crossing_rate"] == pytest.approx(float(crossed))

    predicted = model.predict(x.numpy())
    assert predicted.classes.shape == (40, 3)  # the values, never an argmax over the levels
    np.testing.assert_allclose(predicted.classes, predicted.logits)
    quantiles = model.predict_quantiles(x.numpy())
    assert isinstance(quantiles, QuantilePrediction) and quantiles.quantiles == LEVELS
    np.testing.assert_array_equal(quantiles.values, predicted.logits)
    np.testing.assert_array_equal(quantiles.median(), predicted.logits[:, 1])
    low, high = quantiles.interval(0.1, 0.9)
    np.testing.assert_array_equal(low, predicted.logits[:, 0])
    with pytest.raises(PredictionValidationError, match="not one of the declared quantiles"):
        quantiles.at(0.25)
    with pytest.raises(TypeError, match="call predict_quantiles"):
        model.predict_proba(x.numpy())
    with pytest.raises(TypeError, match="predict_quantiles\\(\\) needs a model declared"):
        _model(TaskSpec.regression(1), Losses.MEAN_SQUARED_ERROR, 1).predict_quantiles(x.numpy())


def test_quantile_batches_and_models_are_refused_before_any_update():
    with pytest.raises(
        TaskValidationError, match="a quantile task needs Losses.PINBALL, got Losses.MEAN_SQUARED_ERROR"
    ):
        _model(loss=Losses.MEAN_SQUARED_ERROR)
    with pytest.raises(TaskValidationError, match="declares 3 output"):
        _model(output_dim=2)
    adapter = _model().task_adapter
    assert adapter is not None
    out = torch.zeros(4, 3)
    for target, match in (
        (torch.zeros(4, 3), r"must have shape \(4,\)"),
        (torch.zeros(4, dtype=torch.long), "floating point"),
        (torch.tensor([0.0, math.inf, 0.0, 0.0]), "must be finite"),
    ):
        with pytest.raises(TaskValidationError, match=match):
            adapter.prepare(out, target)
    with pytest.raises(TaskValidationError, match="levels \\[0.2, 0.5, 0.9\\] differ"):
        adapter.check_loss_fn(PinballLoss((0.2, 0.5, 0.9)))
    with pytest.raises(TaskValidationError, match="needs a PinballLoss loss_fn"):
        adapter.check_loss_fn(torch.nn.MSELoss())


def test_coverage_includes_both_ends_and_equal_predictions_do_not_cross():
    adapter = task_adapter(TaskSpec.quantile(LEVELS))
    accumulator = adapter.accumulator()
    output = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 3.0, 2.0]])
    accumulator.update(*adapter.prepare(output, torch.tensor([1.0, 3.0, 5.0, 5.0])))
    metrics = accumulator.result(loss=0.0).metrics
    assert metrics["coverage"] == 2 / 4  # the targets equal to the lowest and to the highest level
    assert metrics["crossing_rate"] == 1 / 4  # only the last row decreases somewhere


def test_an_all_masked_quantile_batch_records_empty():
    adapter = _model().task_adapter
    record = adapter.record(torch.zeros(2, 3), torch.tensor([math.nan, math.nan]), loss=None)
    assert record.status == "empty" and record.count == 0
