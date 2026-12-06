"""Direct unit tests for the internal `_resolve_metric` helper.

The helper holds the val→train, error→loss fallback that NNRun's best-metric
resolution uses (the progress bar and the schedulers now use its
provenance and scheduler variants). Until this file, its contract was only
exercised indirectly through its call sites, which left the "both edps yield no signal" branch (returns None) and
the val/train ordering both untested in isolation.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nnx._metrics import _resolve_metric


def _edp(error=None, loss=None):
    """A minimal EDP-shaped object — _resolve_metric only reads `.error` / `.loss`."""
    return SimpleNamespace(error=error, loss=loss)


def test_resolve_metric_both_none_returns_none():
    """Both edps None → None. Callers treat None as "skip the step"
    (e.g., ReduceLROnPlateau.step(None) would crash inside float())."""
    assert _resolve_metric(None, None) is None


def test_resolve_metric_both_edps_have_no_signal_returns_none():
    """Both edps present but with .error AND .loss unset → still None.
    Reachable via custom train_step_fn factories that report neither."""
    assert _resolve_metric(_edp(), _edp()) is None


def test_resolve_metric_prefers_val_error_over_everything():
    """val_edp.error wins when set, ahead of val.loss and any train field."""
    val = _edp(error=0.5, loss=0.9)
    train = _edp(error=0.1, loss=0.2)
    assert _resolve_metric(val, train) == 0.5


def test_resolve_metric_falls_back_to_val_loss_when_val_error_is_none():
    """Within val_edp, .loss is the fallback when .error is unset."""
    val = _edp(error=None, loss=0.7)
    train = _edp(error=0.1, loss=0.2)
    assert _resolve_metric(val, train) == 0.7


def test_resolve_metric_falls_back_to_train_when_val_edp_is_none():
    """val_edp=None (no validation loader configured) → consult train_edp.
    .error preferred over .loss within train, same as within val."""
    train = _edp(error=0.3, loss=0.4)
    assert _resolve_metric(None, train) == 0.3


def test_resolve_metric_falls_back_to_train_loss_when_only_loss_set_anywhere():
    """val_edp has no signal AND train_edp.error is unset →
    train_edp.loss is the last fallback before None."""
    val = _edp()  # both None
    train = _edp(error=None, loss=0.55)
    assert _resolve_metric(val, train) == 0.55


def test_classification_edp_arithmetic():
    """Direct unit test for the shared classification epilogue: top-1
    error, loss attachment, and extra-metric invocation (previously
    only transitively covered through the step-factory tests)."""
    import torch

    from nnx._metrics import classification_edp

    Y = torch.tensor([0, 1, 1, 0])
    Y_hat = torch.tensor([0, 1, 0, 0])  # 3 of 4 correct
    edp = classification_edp(
        Y=Y,
        Y_hat=Y_hat,
        loss=0.5,
        extra_metrics={"n_samples": lambda y, y_hat: float(len(y))},
    )
    assert edp.loss == 0.5
    assert edp.error == 0.25
    assert edp.accuracy == 0.75
    assert edp.extra["n_samples"] == 4.0


def test_classification_edp_multilabel_error_matches_subset_accuracy():
    import torch

    from nnx._metrics import classification_edp

    y = torch.tensor([[1, 0, 1], [0, 1, 0]])
    prediction = torch.tensor([[1, 0, 1], [1, 1, 0]])
    edp = classification_edp(Y=y, Y_hat=prediction, loss=0.5)

    assert edp.accuracy == 0.5
    assert edp.error == 0.5


def test_evaluation_data_point_extra_is_immutable_and_hashable():
    from nnx import NNEvaluationDataPoint

    edp = NNEvaluationDataPoint(f1=1.0, recall=1.0, accuracy=1.0, precision=1.0, extra={"score": 1.0})
    with pytest.raises(TypeError):
        edp.extra["score"] = 2.0  # type: ignore[index]
    assert isinstance(hash(edp), int)


def test_resolve_metric_skips_nonfinite_in_priority_order():
    """FIX-009: NaN / +inf / -inf are not signals. A non-finite `.error`
    must still let the SAME edp's finite `.loss` win before falling
    through to train, and an entirely non-finite walk yields None —
    never a fabricated zero."""
    train = _edp(error=0.2, loss=0.5)
    for invalid in (float("nan"), float("inf"), float("-inf")):
        val = _edp(error=invalid, loss=1.0)
        assert _resolve_metric(val, train) == 1.0
        val.loss = invalid
        assert _resolve_metric(val, train) == 0.2
    assert _resolve_metric(_edp(error=None, loss=None), None) is None
    every_candidate_invalid = _resolve_metric(
        _edp(error=float("nan"), loss=float("inf")),
        _edp(error=float("-inf"), loss=float("nan")),
    )
    assert every_candidate_invalid is None


def test_resolve_metric_with_provenance_reports_rejected_fields():
    """Callers that warn need to say WHICH field/split was rejected and
    which one was selected; absent (None) fields are not rejections."""
    from nnx._metrics import _resolve_metric_with_provenance

    val = _edp(error=float("nan"), loss=1.0)
    train = _edp(error=0.2, loss=0.5)
    assert _resolve_metric_with_provenance(val, train) == (1.0, "val_edp.loss", ("val_edp.error=nan",))

    value, source, rejected = _resolve_metric_with_provenance(_edp(error=float("inf"), loss=float("-inf")), _edp())
    assert value is None
    assert source is None
    assert rejected == ("val_edp.error=inf", "val_edp.loss=-inf")

    assert _resolve_metric_with_provenance(_edp(), _edp()) == (None, None, ())
    assert _resolve_metric_with_provenance(None, _edp(error=None, loss=0.3)) == (0.3, "train_edp.loss", ())


# --- FEAT-144: classification records from confusion counts ------------------------------------------


def _f1_from_counts() -> bool:
    """scikit-learn 1.4 and later compute F1 from the counts, as ``nnx._confusion``
    does; 1.3 computed it from the rounded precision and recall."""
    import sklearn

    return tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 4)


needs_f1_from_counts = pytest.mark.skipif(not _f1_from_counts(), reason="scikit-learn < 1.4 rounds F1 differently")


def _scikit_learn_scores(Y, Y_hat):
    """``(accuracy, precision, recall, f1)`` as NNEvaluationDataPoint.of computed them before FEAT-144."""
    from sklearn import metrics

    return (
        float(metrics.accuracy_score(y_true=Y, y_pred=Y_hat)),
        float(metrics.precision_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
        float(metrics.recall_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
        float(metrics.f1_score(y_true=Y, y_pred=Y_hat, average="macro", zero_division=0)),
    )


@needs_f1_from_counts
@pytest.mark.parametrize("labels", ["classes", "column", "indicators", "sparse-ids"])
def test_counted_scores_equal_scikit_learn_bit_for_bit(labels):
    """FEAT-144: confusion counts reproduce scikit-learn's accuracy and macro
    precision / recall / f1 exactly (``==``, not approx) on the label
    arrays the training steps and evaluate() pass to ``of()``."""
    import numpy as np

    from nnx.nn.params.nn_evaluation_data_point import _counted_scores

    rng = np.random.default_rng(144)
    for _ in range(100):
        rows = int(rng.integers(1, 200))
        if labels == "classes":
            classes = int(rng.integers(1, 40))
            Y = rng.integers(0, classes, rows)
            Y_hat = np.where(rng.random(rows) < rng.random(), Y, rng.integers(0, classes, rows))
        elif labels == "column":
            Y, Y_hat = rng.integers(0, 2, (rows, 1)), rng.integers(0, 2, (rows, 1))
        elif labels == "indicators":
            Y = rng.integers(0, 2, (rows, int(rng.integers(2, 8))))
            Y_hat = np.where(rng.random(Y.shape) < 0.7, Y, 1 - Y)
        else:
            Y = rng.integers(0, 300_000, rows)  # above the dense-count limit (2**18)
            Y_hat = np.where(rng.random(rows) < 0.5, Y, rng.integers(0, 300_000, rows))
        assert _counted_scores(Y, Y_hat) == _scikit_learn_scores(Y, Y_hat)


def test_labels_counts_do_not_cover_still_go_through_scikit_learn():
    """FEAT-144: float, bool, unequal-shape, non-0/1 indicator, 3-D and empty
    labels are not counted, so scikit-learn checks them and raises its own
    errors, as before."""
    import numpy as np

    from nnx import NNEvaluationDataPoint
    from nnx.nn.params.nn_evaluation_data_point import _counted_scores

    uncovered = [
        (np.array([0.0, 1.0]), np.array([0, 1])),
        (np.array([True, False]), np.array([True, True])),
        (np.array([[0], [1]]), np.array([0, 1])),
        (np.array([[0, 2], [1, 0]]), np.array([[0, 2], [1, 0]])),
        (np.zeros((2, 2, 2), dtype=np.int64), np.zeros((2, 2, 2), dtype=np.int64)),
        (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)),
    ]
    for Y, Y_hat in uncovered:
        assert _counted_scores(Y, Y_hat) is None
    with pytest.raises(ValueError, match="continuous"):
        NNEvaluationDataPoint.of(Y=np.array([0, 1]), Y_hat=np.array([0.5, 1.0]))
    micro = NNEvaluationDataPoint.of(Y=np.array([0, 1, 1]), Y_hat=np.array([0, 1, 0]), average="micro")
    assert micro.f1 == micro.accuracy == pytest.approx(2 / 3)  # other averages: scikit-learn, unchanged


def _feat144_run(tmp_path, monkeypatch, case):
    """A seeded 4-epoch fit with validation and uneven batches ([16, 16, 16, 16, 6])."""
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
        set_seed,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    generator = torch.Generator().manual_seed(144)
    X = torch.randn(70, 6, generator=generator)
    task = None
    if case == "bce-indicators":  # (N, 3) 0/1 indicator rows, no task
        Y = (torch.rand(70, 3, generator=generator) > 0.5).float()
        loss, output_dim = Losses.BINARY_CROSS_ENTROPY, 3
    else:  # 4 classes, every 7th target ignored
        Y = torch.randint(0, 4, (70,), generator=generator)
        Y[::7] = -100
        loss, output_dim = Losses.CROSS_ENTROPY, 4
        if case == "categorical-task":
            task = TaskSpec.categorical(4, ignore_index=-100)
    set_seed(0)  # the same initial weights in every call
    net_params = NNParams(
        input_dim=6, output_dim=output_dim, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
    )
    model = NNModel(
        net_params=net_params,
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=loss, task=task),
    )
    loader = DataLoader(TensorDataset(X, Y), batch_size=16)
    optim = NNOptimParams.builder().adam(max_lr=1e-2).build()
    return model.train(params=NNTrainParams(n_epochs=4, seed=0, train_loader=loader, val_loader=loader, optim=optim))


@needs_f1_from_counts
@pytest.mark.parametrize("case", ["default", "categorical-task", "bce-indicators"])
def test_recorded_values_are_bit_identical_to_scikit_learn_records(tmp_path, monkeypatch, case):
    """FEAT-144: a fit whose records come from confusion counts writes exactly
    the records (every field, ``==``) and the run id of the same fit scored
    by scikit-learn."""
    import nnx.nn.params.nn_evaluation_data_point as edp_module

    counted = _feat144_run(tmp_path / "counts", monkeypatch, case)
    monkeypatch.setattr(edp_module, "_counted_scores", lambda Y, Y_hat: None)  # every record through scikit-learn
    scored = _feat144_run(tmp_path / "sklearn", monkeypatch, case)
    assert counted.id == scored.id
    assert len(counted.idps) == len(scored.idps) == 20
    for mine, theirs in zip(counted.idps, scored.idps, strict=True):
        assert mine.train_edp.state() == theirs.train_edp.state()
        assert (mine.val_edp is None) == (theirs.val_edp is None)
        if mine.val_edp is not None:
            assert mine.val_edp.state() == theirs.val_edp.state()
    assert counted.idps[0].train_edp.accuracy is not None


@pytest.mark.parametrize("case", ["default", "categorical-task", "bce-indicators"])
def test_training_and_validation_records_never_call_scikit_learn(tmp_path, monkeypatch, case):
    """FEAT-144: the per-batch training records and the validation records of
    integer labels are built without scikit-learn (it took 87-89% of a small
    model's step)."""
    import nnx.nn.params.nn_evaluation_data_point as edp_module

    class _NoScikitLearn:
        def __getattr__(self, name):
            raise AssertionError(f"sklearn.metrics.{name} was called")

    monkeypatch.setattr(edp_module, "metrics", _NoScikitLearn())
    run = _feat144_run(tmp_path, monkeypatch, case)
    assert all(idp.train_edp.accuracy is not None for idp in run.idps)
