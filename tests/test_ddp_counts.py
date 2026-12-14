"""FEAT-206: the record a default step builds from merged confusion counts
equals the record built from the gathered outputs, and ``_counted_records``
decides when counts may replace the outputs gather. Single process; the
two-rank runs are in tests/test_ddp_adapter.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, TaskSpec
from nnx._confusion import ConfusionCounts
from nnx._metrics import classification_edp
from nnx.monitors import MetricSpec, _TrainEpochSummary
from nnx.nn.nn_model import TrainStepContext, _counted_record, _counted_records, _rank_counts, _StepLossTerms
from nnx.tasks import TaskAdapter, task_adapter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ddp_scenarios as scenarios  # noqa: E402

IGNORE = -100
CLASSES = 5


class _Lookalike(TaskAdapter):
    """A TaskAdapter that declares the categorical kind without being NNx's categorical adapter."""

    kind = "categorical"


def _categorical_model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
            task=TaskSpec.categorical(3, ignore_index=IGNORE),
        ),
    )


def _step_context(model: NNModel, *, extra_metrics=None, epoch_summary=None) -> TrainStepContext:
    return TrainStepContext(
        model=model,
        batch=None,
        optimizer=torch.optim.SGD(model.net.parameters(), lr=0.1),
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=extra_metrics,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
        epoch_summary=epoch_summary,
    )


def test_merged_rank_counts_equal_the_concatenated_record():
    rng = np.random.default_rng(0)
    compared = 0
    for _ in range(3000):
        ranks = int(rng.integers(2, 5))
        classes = int(rng.integers(2, 41))
        rows = [int(n) for n in rng.integers(0, 21, size=ranks)]
        if not any(rows):
            continue
        merged = ConfusionCounts()
        targets, predictions = [], []
        for n in rows:
            target = rng.integers(0, classes, size=n)
            prediction = rng.integers(0, classes, size=n)
            rank_counts = ConfusionCounts()
            rank_counts.update(target, prediction)
            merged.merge(rank_counts)
            targets.append(target)
            predictions.append(prediction)
        expected = classification_edp(
            Y=torch.as_tensor(np.concatenate(targets)),
            Y_hat=torch.as_tensor(np.concatenate(predictions)),
            loss=0.5,
        )
        assert _counted_record(merged, None, 0.5, 1.0) == expected
        compared += 1
    assert compared > 2900


def test_merged_task_counts_equal_the_task_accumulator():
    adapter = task_adapter(TaskSpec.categorical(CLASSES, ignore_index=IGNORE))
    generator = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(1)
    for case in range(151):
        all_masked = case == 0  # the first global batch has no valid target
        merged = ConfusionCounts()
        outputs, targets, valids = [], [], []
        for _ in range(int(rng.integers(2, 5))):
            rows = int(rng.integers(0, 7))
            labels = rng.integers(0, CLASSES, size=rows)
            ignored = np.ones(rows, dtype=bool) if all_masked else rng.random(rows) < 0.3
            target = torch.as_tensor(np.where(ignored, IGNORE, labels))
            output = torch.randn(rows, CLASSES, generator=generator)
            valid = target != IGNORE
            terms = _StepLossTerms(output, target, None, valid, torch.zeros(()), torch.zeros(()), float(valid.sum()))
            merged.merge(_rank_counts(None, adapter, terms))
            outputs.append(output)
            targets.append(target)
            valids.append(valid)
        accumulator = adapter.accumulator()
        accumulator.update(torch.cat(outputs), torch.cat(targets), torch.cat(valids))
        expected = accumulator.result(loss=0.5)
        assert _counted_record(merged, adapter, 0.5, 1.0) == expected
        if all_masked:
            assert expected.loss is None
            assert expected.status == "empty"


def test_counted_records_are_off_with_extra_metrics_or_output_metrics():
    task_free = scenarios.model()
    categorical = _categorical_model()
    regression = NNModel(
        net_params=NNParams(input_dim=4, output_dim=1, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.MEAN_SQUARED_ERROR,
            task=TaskSpec.regression(1),
        ),
    )
    bce = scenarios.model()
    bce.loss_fn = torch.nn.BCEWithLogitsLoss()

    def extra(y_true, y_pred):
        return 0.0

    output_metric = _TrainEpochSummary((MetricSpec("accuracy"),), "categorical", None)
    no_metric = _TrainEpochSummary((), None, None)

    assert _counted_records(task_free, None, _step_context(task_free)) is True
    assert _counted_records(categorical, categorical.task_adapter, _step_context(categorical)) is True
    assert _counted_records(task_free, None, _step_context(task_free, extra_metrics={"x": extra})) is False
    assert _counted_records(task_free, None, _step_context(task_free, epoch_summary=output_metric)) is False
    assert _counted_records(task_free, None, _step_context(task_free, epoch_summary=no_metric)) is True
    assert _counted_records(regression, regression.task_adapter, _step_context(regression)) is False
    assert _counted_records(bce, None, _step_context(bce)) is False
    lookalike = _Lookalike(TaskSpec.categorical(3))
    assert _counted_records(categorical, lookalike, _step_context(categorical)) is False
