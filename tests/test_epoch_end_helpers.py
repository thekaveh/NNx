"""FEAT-081: the epoch-end helpers NNModel.train and Trainer.train share."""

from types import SimpleNamespace

import pytest

from nnx.nn.nn_model import _close_epoch_records, _require_epoch_batches, _training_bar


class _Records:
    def __init__(self, empty=False):
        self.empty, self.last = empty, SimpleNamespace(val=None, summary=None)

    def epoch_is_empty(self):
        return self.empty

    def replace_last(self, value):
        self.last = value


def _record(**fields):
    record = SimpleNamespace(**fields)
    record.with_val_edp = lambda val: _record(**{**fields, "val": val})
    record.with_epoch_summary = lambda summary, monitored: _record(**{**fields, "summary": (summary, monitored)})
    return record


@pytest.mark.parametrize(("value", "disabled"), [("1", True), ("TRUE", True), ("yes", True), ("0", False), ("", False)])
def test_training_bar_reads_nnx_tqdm_disable(monkeypatch, value, disabled):
    monkeypatch.setenv("NNX_TQDM_DISABLE", value)
    with _training_bar(3) as bar:
        assert bar.total == 3 and bar.disable is disabled


def test_require_epoch_batches_names_the_epoch():
    _require_epoch_batches(_Records(empty=False), 0)
    with pytest.raises(ValueError, match=r"train_loader yielded no batches in epoch 4 — check batch_size"):
        _require_epoch_batches(_Records(empty=True), 4)


def test_close_epoch_records_attaches_validation_summary_and_monitor_record():
    records = _Records()
    records.last = _record(val=None, summary=None)
    assert _close_epoch_records(records, "val", "train", None, None, None, 2) is None
    assert records.last.val == "val" and records.last.summary is None
    summary = SimpleNamespace(result=lambda: "summary")
    monitor = SimpleNamespace(value=lambda train, val: (train, val))
    tracker = SimpleNamespace(observe=lambda value, epoch: ("observed", value, epoch))
    records.last = _record(val=None, summary=None)
    record = _close_epoch_records(records, "val", "train", summary, tracker, monitor, 2)
    assert record == ("observed", ("summary", "val"), 2)
    assert records.last.val == "val" and records.last.summary == ("summary", record)
