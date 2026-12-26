"""FEAT-036: bounded training history with an append journal.

``history=HistoryJournal(retention, chunk_size)`` keeps the last
``retention`` records in memory and appends every record once to
``runs/<id>/history/``; the default (no journal) is the eager list and
``idps.csv`` it always was.
"""

from __future__ import annotations

import dataclasses
import errno
import filecmp
import gc
import hashlib
import json
import os
import types

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import nnx._atomic_io as atomic_io
import nnx.history as history_module
from nnx import Callback, EarlyStopping, LRMonitor
from nnx.history import (
    HistoryCorruptionError,
    HistoryJournal,
    export_history_csv,
    iter_history,
    migrate_history,
)
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_run import NNRun, _elect_best
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.trainer import NNTrainerParams, Trainer

_OPTIM = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loader(n_batches: int = 5, batch_size: int = 4) -> DataLoader:
    generator = torch.Generator().manual_seed(1)
    features = torch.randn(n_batches * batch_size, 4, generator=generator)
    labels = torch.randint(0, 2, (n_batches * batch_size,), generator=generator)
    return DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False)


def _params(n_epochs: int = 3, *, validate: bool = True, **overrides) -> NNTrainParams:
    loader = _loader()
    return NNTrainParams(
        n_epochs=n_epochs,
        seed=0,
        train_loader=loader,
        val_loader=loader if validate else None,
        extra_metrics={"half": lambda y_true, y_pred: 0.5},
        optim=_OPTIM,
        **overrides,
    )


def _trainer_step(ctx) -> NNEvaluationDataPoint:
    model = ctx.model
    optimizer = ctx.optimizers["main"]
    model.net.train()
    optimizer.zero_grad()
    features, labels = ctx.batch
    logits = model.net(features)
    loss = model.loss_fn(logits, labels)
    loss.backward()
    optimizer.step()
    error = float((logits.argmax(dim=1) != labels).float().mean())
    return NNEvaluationDataPoint(f1=0.0, recall=0.0, accuracy=1 - error, precision=0.0, loss=float(loss), error=error)


def _fit(entry: str = "model", history=None, *, n_epochs: int = 3, validate: bool = True, callbacks=None, **train):
    if entry == "model":
        return _model().train(_params(n_epochs, validate=validate, **train), callbacks=callbacks, history=history)
    loader = _loader()
    params = NNTrainerParams(
        n_epochs=n_epochs,
        seed=0,
        train_loader=loader,
        val_loader=loader if validate else None,
        optims={"main": _OPTIM},
        extra_metrics={"half": lambda y_true, y_pred: 0.5},
        **train,
    )
    return Trainer(_model()).train(params, trainer_step_fn=_trainer_step, callbacks=callbacks, history=history)


def _states(records) -> list[dict]:
    return [record.state() for record in records]


def _journal(run: NNRun) -> str:
    return os.path.join("runs", run.id, "history")


# --- configuration ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"retention": 0}, "requires retention >= 1"),
        ({"chunk_size": 0}, "requires chunk_size >= 1"),
        ({"retention": True}, "requires retention to be an integer"),
        ({"retention": 3, "chunk_size": 4}, "must not exceed retention"),
    ],
)
def test_journal_spec_is_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        HistoryJournal(**kwargs)


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_the_default_run_is_unchanged(entry):
    run = _fit(entry)
    assert run.history is None
    assert len(run.idps) == 15
    assert os.path.isfile(os.path.join("runs", run.id, "idps.csv"))
    assert not os.path.exists(_journal(run))


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_the_run_id_ignores_the_journal(entry, tmp_path):
    legacy = _fit(entry)
    os.makedirs(tmp_path / "other")
    os.chdir(tmp_path / "other")
    journal = _fit(entry, HistoryJournal(retention=3, chunk_size=2))
    assert journal.id == legacy.id


# --- AC1: bounded memory, linear bytes -------------------------------------------------------------


class _Counter(Callback):
    """Counts live NNIterationDataPoint objects at the end of sampled epochs."""

    def __init__(self, every: int) -> None:
        self.every = every
        self.live: list[int] = []
        self.window: list[int] = []

    def on_epoch_end(self, ctx) -> None:
        self.window.append(len(ctx.idps))
        if ctx.epoch % self.every == 0:
            gc.collect()
            self.live.append(sum(isinstance(item, NNIterationDataPoint) for item in gc.get_objects()))


def _fast_step(ctx) -> NNEvaluationDataPoint:
    return NNEvaluationDataPoint(loss=0.5, error=0.25, accuracy=0.75, f1=0.0, precision=0.0, recall=0.0)


def _history_writer_bytes(monkeypatch) -> list[int]:
    """Bytes written for the run's history (run.yaml, metadata, idps.csv, the
    journal) — checkpoints excluded."""
    written: list[int] = []
    atomic, chunk, append = (
        atomic_io.atomic_write_text,
        history_module._write_chunk_file,
        history_module._append_bytes,
    )

    def counted_atomic(path, content, **kwargs):
        if os.sep + "checkpoints" + os.sep not in path:
            written.append(len(content.encode("utf-8")))
        return atomic(path, content, **kwargs)

    def counted_chunk(path, data):
        written.append(len(data))
        return chunk(path, data)

    def counted_append(path, data):
        written.append(len(data))
        return append(path, data)

    monkeypatch.setattr(atomic_io, "atomic_write_text", counted_atomic)
    monkeypatch.setattr(history_module, "_write_chunk_file", counted_chunk)
    monkeypatch.setattr(history_module, "_append_bytes", counted_append)
    return written


def _long_fit(entry: str, n_epochs: int, *, history, callbacks, **train):
    batches = [(torch.zeros(1, 4), torch.zeros(1, dtype=torch.long))] * 100
    if entry == "model":
        params = NNTrainParams(n_epochs=n_epochs, train_loader=batches, optim=_OPTIM, **train)
        return _model().train(params, train_step_fn=_fast_step, callbacks=callbacks, history=history)
    params = NNTrainerParams(
        n_epochs=n_epochs, train_loader=batches, optims={"main": _OPTIM}, save_phase_checkpoints=False, **train
    )
    step = lambda ctx: _fast_step(ctx)  # noqa: E731 — the trainer needs its own step object
    return Trainer(_model()).train(params, trainer_step_fn=step, callbacks=callbacks, history=history)


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_retained_records_and_bytes_stay_bounded_at_1000_and_10000_records(entry, monkeypatch):
    spec = HistoryJournal(retention=64, chunk_size=32)
    measured = {}
    for n_epochs in (10, 100):  # 1,000 and 10,000 records
        counter = _Counter(every=max(1, n_epochs // 5))
        lr = LRMonitor()
        with pytest.MonkeyPatch.context() as patch:
            written = _history_writer_bytes(patch)
            run = _long_fit(entry, n_epochs, history=spec, callbacks=[counter, lr], data_id=f"n{n_epochs}")
        records = sum(1 for _ in iter_history(run.id))
        assert records == n_epochs * 100
        assert max(counter.window) <= spec.retention  # ctx.idps is the window
        assert len(run.idps) == spec.retention
        assert len(lr.history) <= spec.retention  # the built-in log is bounded too
        measured[n_epochs] = (max(counter.live), sum(written))
        del run
    small, large = measured[10], measured[100]
    # Live records: the window plus a constant (the BEST checkpoint's record
    # and the epoch's replaced last record), the same at 10x the records.
    assert small[0] <= spec.retention + 4 and large[0] <= spec.retention + 4
    # Bytes: linear in the records — 10x the records, ~10x the bytes (a little
    # more: the indices written grow a digit); rewriting the eager CSV each
    # epoch, as a run without a journal does, costs ~90x here.
    assert large[1] <= 11 * small[1]


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_lazy_resume_reads_no_parent_history_and_stays_bounded(entry, monkeypatch):
    spec = HistoryJournal(retention=64, chunk_size=32)
    parent_id = _long_fit(entry, 20, history=spec, callbacks=None, data_id="parent").id  # its window is not kept
    reads: list[str] = []
    original = history_module._JournalReader.read_chunk

    def spy(self, chunk):
        reads.append(os.path.join(self.directory, chunk.file))
        return original(self, chunk)

    monkeypatch.setattr(history_module._JournalReader, "read_chunk", spy)
    counter = _Counter(every=5)
    child = _long_fit(entry, 30, history=spec, callbacks=[counter], data_id="parent", resume_from_run_id=parent_id)
    assert not reads  # neither the parent's history nor the child's is read back
    # The window plus a constant (the BEST and resume-source checkpoints' records).
    assert max(counter.window) <= spec.retention and max(counter.live) <= spec.retention + 4
    assert child.idps[0].epoch_idx >= 20 and len(child.idps) == spec.retention


# --- AC2: crash recovery ---------------------------------------------------------------------------


class _Boom(RuntimeError):
    pass


def _crash_at_chunk_write(monkeypatch, epoch: int):
    original = history_module._write_chunk_file

    def fail(path, data):
        if b'"epoch_idx":%d' % epoch in data:
            raise _Boom("chunk write")
        return original(path, data)

    monkeypatch.setattr(history_module, "_write_chunk_file", fail)


def _crash_at_manifest(monkeypatch, epoch: int):
    original = atomic_io.atomic_write_text

    def fail(path, content, **kwargs):
        if path.endswith("journal.json") and json.loads(content)["epochs"] == epoch + 1:
            raise _Boom("manifest")
        return original(path, content, **kwargs)

    monkeypatch.setattr(atomic_io, "atomic_write_text", fail)


def _crash_before_last(monkeypatch, epoch: int, *, rollback: bool):
    original = NNCheckpoint.save

    def fail(self, *args, **kwargs):
        if self.idp.epoch_idx == epoch:
            raise _Boom("LAST")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(NNCheckpoint, "save", fail)
    if not rollback:  # a hard kill: the previous manifest is never republished
        monkeypatch.setattr(history_module._JournalWriter, "rollback", lambda self: None)


def _crash_after_last(monkeypatch, epoch: int):
    original = NNModel._update_tqdm_postfix
    calls = []

    def fail(self, *args, **kwargs):
        calls.append(None)
        if len(calls) == epoch + 1:  # runs once per epoch, after its LAST was replaced
            raise _Boom("after LAST")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(NNModel, "_update_tqdm_postfix", fail)


CRASHES = {
    "chunk write": (lambda mp: _crash_at_chunk_write(mp, 2), 1),
    "manifest publication": (lambda mp: _crash_at_manifest(mp, 2), 1),
    "before LAST (rolled back)": (lambda mp: _crash_before_last(mp, 2, rollback=True), 1),
    "before LAST (hard kill)": (lambda mp: _crash_before_last(mp, 2, rollback=False), 1),
    "after LAST": (lambda mp: _crash_after_last(mp, 2), 2),
}


@pytest.mark.parametrize("case", sorted(CRASHES))
def test_a_crash_recovers_the_committed_epoch_exactly(case, monkeypatch, tmp_path):
    reference = _fit("model", n_epochs=4, data_id="reference")  # uninterrupted, eager
    inject, committed = CRASHES[case]
    spec = HistoryJournal(retention=3, chunk_size=2)
    with monkeypatch.context() as patch:
        inject(patch)
        with pytest.raises(_Boom):
            _fit("model", spec, n_epochs=4, data_id="crashed")
    crashed_id = NNRun(train=_params(4, data_id="crashed"), model=_model().params, net=_model().net_params).id
    expected = [record for record in reference.idps if record.epoch_idx <= committed]

    # Readers see exactly the committed epochs — the uncommitted tail on disk is ignored.
    assert _states(iter_history(crashed_id)) == _states(expected)
    assert _states(NNRun.load(crashed_id).idps) == _states(expected[-3:])
    assert export_history_csv(crashed_id, tmp_path / "crashed.csv") == len(expected)
    # Resuming continues the committed epochs without duplicates or gaps.
    child = _fit("model", spec, n_epochs=4 - (committed + 1), data_id="crashed", resume_from_run_id=crashed_id)
    lineage = list(iter_history(child.id, lineage=True))
    assert [(r.epoch_idx, r.batch_idx) for r in lineage] == [(r.epoch_idx, r.batch_idx) for r in reference.idps]
    assert [r.train_edp.loss for r in lineage] == [r.train_edp.loss for r in reference.idps]


def test_a_crash_in_the_first_epoch_releases_the_reservation(monkeypatch):
    spec = HistoryJournal(retention=3, chunk_size=2)
    with monkeypatch.context() as patch:
        _crash_at_chunk_write(patch, 0)
        with pytest.raises(_Boom):
            _fit("model", spec)
    assert not [entry for entry in os.listdir("runs") if not entry.startswith(".")]
    run = _fit("model", spec)  # the same run can be retried
    assert len(list(iter_history(run.id))) == 15


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_first_epoch_that_cannot_commit_leaves_an_empty_history_like_the_eager_run(entry, monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        _crash_before_last(patch, 0, rollback=True)
        with pytest.raises(_Boom):
            _fit(entry, n_epochs=2)
    os.makedirs(tmp_path / "journal")
    os.chdir(tmp_path / "journal")
    with monkeypatch.context() as patch:
        _crash_before_last(patch, 0, rollback=True)
        with pytest.raises(_Boom):
            _fit(entry, HistoryJournal(retention=3, chunk_size=2), n_epochs=2)
    (eager,) = NNRun.all(root=str(tmp_path))
    (journal,) = NNRun.all()
    assert eager.id == journal.id and eager.idps == journal.idps == []
    assert list(iter_history(journal.id)) == [] and journal._repr_html_()


def _interrupt_the_first_save(patch) -> None:
    """Ctrl-C during a process's first ``NNRun.save``: after ``run.yaml`` is
    written, before ``idps.csv`` is — inside ``env_snapshot()``, which runs
    git between the two writes (#522)."""
    import nnx.seeding

    def ctrl_c(*args, **kwargs):
        raise KeyboardInterrupt

    patch.setattr(nnx.seeding, "env_snapshot", ctrl_c)


@pytest.mark.parametrize("entry", ["model", "trainer"])
@pytest.mark.parametrize("journal", [False, True], ids=["csv", "journal"])
def test_a_run_interrupted_in_its_first_save_loads_empty_and_is_listed(entry, journal, monkeypatch, tmp_path):
    """FIX-055 (#522): the leftover holds ``run.yaml`` and no ``idps.csv``
    (or an empty journal). It loads with no records, ``NNRun.all()`` lists
    it beside a healthy run, and ``iter_history`` / ``export_history_csv``
    read an empty history instead of raising ``FileNotFoundError``."""
    spec = HistoryJournal(retention=3, chunk_size=2) if journal else None
    healthy = _fit(entry, spec, n_epochs=1, data_id="healthy")
    with monkeypatch.context() as patch:
        _interrupt_the_first_save(patch)
        with pytest.raises(KeyboardInterrupt):
            _fit(entry, spec, n_epochs=1, data_id="interrupted")
    (run_id,) = [name for name in os.listdir("runs") if name not in (healthy.id, "best") and not name.startswith(".")]
    left = os.listdir(os.path.join("runs", run_id))
    assert "run.yaml" in left and "idps.csv" not in left and "checkpoints" not in left

    assert NNRun.load(run_id).idps == []
    assert sorted(run.id for run in NNRun.all()) == sorted([healthy.id, run_id])
    assert list(iter_history(run_id)) == []
    assert export_history_csv(run_id, tmp_path / "export.csv") == 0
    with open(tmp_path / "export.csv", encoding="utf-8") as handle:
        assert handle.read() == pd.json_normalize(data=[]).to_csv()  # what NNRun.save writes for no records


@pytest.mark.parametrize("legacy", [False, True], ids=["committed", "legacy"])
def test_a_committed_or_legacy_run_without_idps_csv_still_fails_naming_the_file(legacy):
    """FIX-055 (#522): only a run that committed nothing reads a missing
    ``idps.csv`` as empty; a committed run, or a legacy run without the
    history marker, that lost it is malformed — a ``ValueError`` naming
    the file, from NNRun.load, NNRun.all and nnx.history."""
    run = _fit("model", n_epochs=1)
    run_path = os.path.join("runs", run.id)
    os.remove(os.path.join(run_path, "idps.csv"))
    if legacy:
        os.remove(os.path.join(run_path, ".history-committed-by-last"))
        os.remove(os.path.join(run_path, "checkpoints", "last.pt"))  # no LAST either: nothing says "uncommitted"
    message = r"missing idps.csv at .*idps.csv"
    with pytest.raises(ValueError, match=message):
        NNRun.load(run.id)
    with pytest.raises(ValueError, match=message):
        NNRun.all()
    with pytest.raises(ValueError, match=message):
        list(iter_history(run.id))


def test_a_corrupt_committed_chunk_is_flagged():
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2))
    first = os.path.join(_journal(run), "chunk-00000000.jsonl")
    last = sorted(name for name in os.listdir(_journal(run)) if name.startswith("chunk-"))[-1]
    with open(first, "r+b") as handle:
        data = handle.read()
        handle.seek(0)
        handle.write(data.replace(b'"batch_idx":0', b'"batch_idx":7', 1))
    with pytest.raises(HistoryCorruptionError, match="chunk 0 .* is corrupt"):
        list(iter_history(run.id))
    NNRun.load(run.id)  # the tail does not hold chunk 0
    os.remove(os.path.join(_journal(run), last))
    with pytest.raises(HistoryCorruptionError, match="is missing"):
        NNRun.load(run.id)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (b'"records":2', b'"records":3', "does not match its manifest"),
        (b'{"file"', b'{"file" ', "does not match its manifest"),
        (b'"index_bytes"', b'"index_byte"', "manifest .* is malformed"),
    ],
    ids=["count", "whitespace", "manifest key"],
)
def test_an_altered_index_or_manifest_is_flagged(old, new, message):
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2))
    name = "journal.json" if b"index_byte" in old else "index.jsonl"
    path = os.path.join(_journal(run), name)
    with open(path, "rb") as handle:
        data = handle.read()
    with open(path, "wb") as handle:
        handle.write(data.replace(old, new, 1))
    with pytest.raises(HistoryCorruptionError, match=message):
        NNRun.load(run.id)
    with pytest.raises(HistoryCorruptionError, match=message):
        list(iter_history(run.id))


# --- AC3: parity, legacy and mixed directories, migration --------------------------------------------


@pytest.mark.parametrize("entry", ["model", "trainer"])
@pytest.mark.parametrize("validate", [True, False], ids=["validation", "no-validation"])
def test_the_journal_reproduces_the_legacy_history(entry, validate, tmp_path):
    os.makedirs("legacy")
    os.chdir("legacy")
    legacy = _fit(entry, validate=validate)
    os.chdir(tmp_path)
    journal = _fit(entry, HistoryJournal(retention=3, chunk_size=2), validate=validate)
    legacy_csv = os.path.join("legacy", "runs", legacy.id, "idps.csv")

    assert not os.path.exists(os.path.join("runs", journal.id, "idps.csv"))
    assert export_history_csv(journal.id, tmp_path / "export.csv") == 15
    assert filecmp.cmp(tmp_path / "export.csv", legacy_csv, shallow=False)  # order, indices, extras, None val
    assert _states(iter_history(journal.id)) == _states(legacy.idps)
    assert _states(journal.idps) == _states(legacy.idps[-3:])
    loaded = NNRun.load(journal.id)
    assert _states(loaded.idps) == _states(legacy.idps[-3:]) and loaded.history is not None
    assert json.dumps(loaded._epoch_series()) == json.dumps(legacy._epoch_series())
    if validate:
        assert loaded.idps[-1].val_edp is not None and loaded.idps[-1].val_edp.extra == {"half": 0.5}
    else:
        assert all(record.val_edp is None for record in iter_history(journal.id))


def test_mixed_directories_and_explicit_migration(tmp_path):
    legacy = _fit("model", data_id="legacy")
    journal = _fit("model", HistoryJournal(retention=3, chunk_size=2), data_id="journal")
    by_id = {run.id: run for run in NNRun.all()}
    assert set(by_id) == {legacy.id, journal.id}
    assert len(by_id[legacy.id].idps) == 15 and by_id[legacy.id].history is None
    assert len(by_id[journal.id].idps) == 3 and by_id[journal.id].history is not None

    run_yaml = os.path.join("runs", legacy.id, "run.yaml")
    before_yaml = open(run_yaml, "rb").read()
    csv_before = tmp_path / "before.csv"
    csv_before.write_bytes(open(os.path.join("runs", legacy.id, "idps.csv"), "rb").read())
    export_history_csv(legacy.id, tmp_path / "legacy.csv")  # a CSV run exports its own file exactly
    assert filecmp.cmp(tmp_path / "legacy.csv", csv_before, shallow=False)

    from filelock import FileLock

    with FileLock(os.path.join("runs", ".leases", f"{legacy.id}.lock")):  # as a training run holds it
        with pytest.raises(RuntimeError, match="is being trained"):
            migrate_history(legacy.id)
    assert os.path.isfile(os.path.join("runs", legacy.id, "idps.csv"))
    migrate_history(legacy.id, spec=HistoryJournal(retention=4, chunk_size=2))

    migrated = NNRun.load(legacy.id)
    assert migrated.id == legacy.id and open(run_yaml, "rb").read() == before_yaml
    assert not os.path.exists(os.path.join("runs", legacy.id, "idps.csv"))
    assert len(migrated.idps) == 4 and migrated.history is not None
    export_history_csv(legacy.id, tmp_path / "after.csv")
    assert filecmp.cmp(tmp_path / "after.csv", csv_before, shallow=False)
    assert json.dumps(migrated._epoch_series()) == json.dumps(legacy._epoch_series())
    with pytest.raises(ValueError, match="already keeps its history in a journal"):
        migrate_history(legacy.id)


# --- AC4: readers never scan the whole history; callbacks ------------------------------------------------


def _chunk_reads(monkeypatch) -> list[str]:
    reads: list[str] = []
    original = history_module._JournalReader.read_chunk

    def spy(self, chunk):
        reads.append(chunk.file)
        return original(self, chunk)

    monkeypatch.setattr(history_module._JournalReader, "read_chunk", spy)
    return reads


def test_summaries_best_and_builtin_callbacks_never_scan_the_history(monkeypatch):
    reads = _chunk_reads(monkeypatch)
    stopper = EarlyStopping(patience=10)
    lr = LRMonitor()
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2), n_epochs=5, callbacks=[stopper, lr])
    assert not reads  # training (built-in callbacks, BEST, runs/best election) reads nothing back
    assert len(lr.history) == 3

    assert "<table" in run._repr_html_() and not reads  # the chart reads per-epoch rows
    assert _elect_best(os.path.join(os.getcwd(), "runs"), None) == run.id and not reads
    assert NNCheckpoint.load(run=run.id, type=Checkpoints.BEST) is not None and not reads
    loaded = NNRun.load(run.id)
    assert len(loaded.idps) == 3
    assert reads == ["chunk-00000013.jsonl", "chunk-00000014.jsonl"]  # the tail's chunks only
    reads.clear()
    loaded._repr_html_()
    loaded.save()
    assert not reads


def test_readers_never_see_an_uncommitted_tail(monkeypatch):
    spec = HistoryJournal(retention=10, chunk_size=2)
    with monkeypatch.context() as patch:
        _crash_before_last(patch, 2, rollback=False)
        with pytest.raises(_Boom):
            _fit("model", spec, n_epochs=4)
    run_id = NNRun(train=_params(4), model=_model().params, net=_model().net_params).id
    manifest = json.load(open(os.path.join("runs", run_id, "history", "journal.json")))
    assert manifest["epochs"] == 3  # epoch 2 was published, then LAST never landed
    loaded = NNRun.load(run_id)
    assert {record.epoch_idx for record in loaded.idps} == {0, 1}
    assert loaded._epoch_series()["epochs"] == [0, 1]
    assert {record.epoch_idx for record in iter_history(run_id)} == {0, 1}


def _writer_idp(epoch: int, batch: int, loss: float, *, val_loss=None) -> NNIterationDataPoint:
    return NNIterationDataPoint(
        lr=0.1,
        iter_idx=epoch * 100 + batch,
        epoch_idx=epoch,
        batch_idx=batch,
        train_edp=NNEvaluationDataPoint(loss=loss, error=0.0),
        val_edp=None if val_loss is None else NNEvaluationDataPoint(loss=val_loss, error=0.0),
    )


@pytest.mark.parametrize("row_written", [False, True], ids=["discarded-mid-epoch", "discarded-after-its-row"])
def test_a_discarded_epoch_leaves_no_orphan_row_or_record(tmp_path, row_written):
    # FEAT-033 discards the epoch in progress. Its summary row is appended by end_epoch, so a discard
    # after that append must cut the epochs file as it cuts the index; else the next row lands behind an orphan.
    directory = str(tmp_path / "history")
    writer = history_module._JournalWriter(directory, HistoryJournal(retention=4, chunk_size=2))

    def run_epoch(epoch, losses, val_loss):
        for batch, loss in enumerate(losses):
            last = batch == len(losses) - 1
            writer.append(_writer_idp(epoch, batch, loss, val_loss=val_loss if last else None))

    run_epoch(0, [1.0, 0.9, 0.8], 0.7)
    writer.end_epoch()
    writer.publish()  # epoch 0 is committed
    run_epoch(1, [0.6, 0.5, 0.4], 0.45)
    if row_written:
        writer.end_epoch(sync=False)
    writer.discard_epoch()
    run_epoch(1, [0.3, 0.2], 0.25)
    writer.end_epoch()
    writer.publish()

    series = history_module._journal_epoch_series(directory, 10)
    assert series["epochs"] == [0, 1]
    assert series["val_loss"] == [0.7, 0.25]
    records = list(history_module._JournalReader(directory).records(None))
    assert [(record.epoch_idx, record.batch_idx) for record in records] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]


def test_a_discard_refuses_an_epoch_file_shorter_than_its_committed_bytes(tmp_path):
    directory = str(tmp_path / "history")
    writer = history_module._JournalWriter(directory, HistoryJournal(retention=4, chunk_size=2))
    for batch, loss in enumerate([1.0, 0.9]):
        writer.append(_writer_idp(0, batch, loss, val_loss=0.7 if batch == 1 else None))
    writer.end_epoch()
    writer.publish()
    epochs = os.path.join(directory, "epochs.jsonl")
    shorter = os.path.getsize(epochs) - 5
    with open(epochs, "r+b") as handle:
        handle.truncate(shorter)
    with pytest.raises(HistoryCorruptionError, match="shorter than its committed"):
        writer.discard_epoch()
    assert os.path.getsize(epochs) == shorter  # refused before anything changed, and never extended


class _Full(Callback):
    history_access = "full"

    def __init__(self) -> None:
        self.lengths: list[int] = []
        self.first: list[tuple[int, int]] = []

    def on_epoch_end(self, ctx) -> None:
        self.lengths.append(len(ctx.idps))
        self.first.append((ctx.idps[0].epoch_idx, ctx.idps[0].batch_idx))

    def on_train_end(self, ctx) -> None:
        self.lengths.append(len(ctx.idps))


class _Window(Callback):
    def __init__(self) -> None:
        self.lengths: list[int] = []

    def on_epoch_end(self, ctx) -> None:
        self.lengths.append(len(ctx.idps))

    def on_train_end(self, ctx) -> None:
        self.lengths.append(len(ctx.idps))


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_callback_needing_the_full_history_requests_it(entry):
    full, window = _Full(), _Window()
    run = _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[full, window])
    assert full.lengths == [5, 10, 15, 15] and full.first == [(0, 0)] * 3  # on_train_end too
    assert window.lengths == [3, 3, 3, 3]
    assert len(run.idps) == 3


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_function_callback_is_refused_before_training(entry):
    with pytest.raises(ValueError, match="receives the full idps list"):
        _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[lambda idps: None])
    assert not os.path.exists("runs") or not [e for e in os.listdir("runs") if not e.startswith(".")]


def test_an_unknown_history_access_and_a_wrong_spec_are_refused():
    class _Odd(Callback):
        history_access = "some"

    with pytest.raises(ValueError, match="history_access must be one of"):
        _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[_Odd()])
    with pytest.raises(TypeError, match="HistoryJournal"):
        _fit("model", {"retention": 3})


# --- AC5: continuation and lineage -----------------------------------------------------------------------


def _hashes(path: str) -> dict[str, str]:
    result = {}
    for directory, _, files in os.walk(path):
        for name in files:
            if name.endswith(".lock"):
                continue
            full = os.path.join(directory, name)
            result[os.path.relpath(full, path)] = hashlib.sha256(open(full, "rb").read()).hexdigest()
    return result


@pytest.mark.parametrize("checkpoint", ["last", "first"])
def test_a_continuation_owns_its_files_and_exports_its_lineage_once(checkpoint):
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=3)
    parent_path = os.path.join("runs", parent.id)
    before = _hashes(parent_path)

    child = _fit("model", spec, n_epochs=2, resume_from_run_id=parent.id, resume_from_checkpoint=checkpoint)
    assert _hashes(parent_path) == before  # the source run is byte-for-byte unchanged
    assert child.id != parent.id and child.history == os.path.abspath(_journal(child))
    assert os.listdir(_journal(child))

    start = 3 if checkpoint == "last" else 1
    own = list(iter_history(child.id))
    assert {r.epoch_idx for r in own} == set(range(start, start + 2))
    lineage = list(iter_history(child.id, lineage=True))
    epochs = [r.epoch_idx for r in lineage]
    assert epochs == sorted(epochs) and set(epochs) == set(range(start + 2))
    assert [(r.epoch_idx, r.batch_idx) for r in lineage] == sorted({(r.epoch_idx, r.batch_idx) for r in lineage})
    assert export_history_csv(child.id, "lineage.csv", lineage=True) == len(lineage) == (start + 2) * 5


# --- review regressions ----------------------------------------------------------------------------


def _legacy_with_csv(tmp_path):
    legacy = _fit("model", data_id="legacy")
    csv = os.path.join("runs", legacy.id, "idps.csv")
    before = tmp_path / "before.csv"
    before.write_bytes(open(csv, "rb").read())
    return legacy, before


def test_a_retried_migration_replaces_an_unpublished_leftover(tmp_path):
    legacy, before = _legacy_with_csv(tmp_path)
    leftover = os.path.join("runs", legacy.id, "history")
    os.makedirs(leftover)
    for name in ("index.jsonl", "epochs.jsonl"):  # appended lines of an interrupted attempt
        with open(os.path.join(leftover, name), "wb") as handle:
            handle.write(b'{"seq":0,"stale":true}\n' * 2)
    migrate_history(legacy.id, spec=HistoryJournal(retention=4, chunk_size=2))
    export_history_csv(legacy.id, tmp_path / "after.csv")
    assert filecmp.cmp(tmp_path / "after.csv", before, shallow=False)


def test_a_migration_that_does_not_read_back_keeps_the_csv(tmp_path, monkeypatch):
    legacy, before = _legacy_with_csv(tmp_path)
    monkeypatch.setattr(history_module._JournalReader, "records", lambda self, max_epoch: iter([]))
    with pytest.raises(HistoryCorruptionError, match="does not read back"):
        migrate_history(legacy.id)
    assert open(os.path.join("runs", legacy.id, "idps.csv"), "rb").read() == before.read_bytes()
    assert not os.path.exists(os.path.join("runs", legacy.id, "history"))


def test_a_migration_whose_records_read_back_altered_keeps_the_csv(tmp_path, monkeypatch):
    """The same number of records is not enough: each one must read back as it was written."""
    legacy, before = _legacy_with_csv(tmp_path)
    original = history_module._JournalReader.records

    def altered(self, max_epoch):
        for record in original(self, max_epoch):
            yield dataclasses.replace(record, lr=record.lr * 2)

    monkeypatch.setattr(history_module._JournalReader, "records", altered)
    with pytest.raises(HistoryCorruptionError, match="does not read back"):
        migrate_history(legacy.id)
    assert open(os.path.join("runs", legacy.id, "idps.csv"), "rb").read() == before.read_bytes()


def test_a_migration_never_silently_drops_records_past_last(tmp_path):
    legacy, _ = _legacy_with_csv(tmp_path)
    os.remove(os.path.join("runs", legacy.id, "checkpoints", "last.pt"))  # LAST gone: nothing is committed
    with pytest.raises(ValueError, match="15 records past the LAST checkpoint's epoch"):
        migrate_history(legacy.id)
    assert os.path.isfile(os.path.join("runs", legacy.id, "idps.csv"))
    migrate_history(legacy.id, discard_uncommitted=True)
    assert list(iter_history(legacy.id)) == []


@pytest.mark.parametrize("crash", ["rolled back", "killed after the manifest"])
def test_lineage_stops_at_the_resumed_checkpoint_even_without_child_records(crash, monkeypatch):
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=4)
    with monkeypatch.context() as patch:
        # The child resumes from FIRST (epoch 0); its first epoch never commits.
        _crash_before_last(patch, 1, rollback=crash == "rolled back")
        with pytest.raises(_Boom):
            _fit("model", spec, n_epochs=2, resume_from_run_id=parent.id, resume_from_checkpoint="first")
    (child,) = [run for run in NNRun.all() if run.id != parent.id]
    assert list(iter_history(child.id)) == []
    assert {record.epoch_idx for record in iter_history(child.id, lineage=True)} == {0}


def test_a_journal_run_is_not_saved_under_another_root(tmp_path):
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2))
    loaded = NNRun.load(run.id, root=".")  # a relative root still records an absolute journal path
    assert os.path.isabs(loaded.history)
    with pytest.raises(ValueError, match="keeps its history in the journal"):
        loaded.save(root=str(tmp_path / "elsewhere"))
    assert not os.path.exists(tmp_path / "elsewhere")
    loaded.save()  # its own root is fine


def test_the_eager_path_keeps_a_callbacks_reassigned_idps():
    class _Trim(Callback):
        def on_epoch_end(self, ctx) -> None:
            ctx.idps = ctx.idps[-2:]

    class _Read(Callback):
        def __init__(self) -> None:
            self.seen: list[int] = []

        def on_epoch_end(self, ctx) -> None:
            self.seen.append(len(ctx.idps))

        def on_train_end(self, ctx) -> None:
            self.seen.append(len(ctx.idps))

    reader = _Read()
    _fit("model", callbacks=[_Trim(), reader], n_epochs=2)
    assert reader.seen == [2, 2, 2]  # exactly as before the journal existed


def test_a_full_callback_still_ends_when_the_history_cannot_be_read_back(monkeypatch):
    class _Ends(_Full):
        def __init__(self) -> None:
            super().__init__()
            self.ended = False

        def on_train_end(self, ctx) -> None:
            self.ended = True
            super().on_train_end(ctx)

    reads = []

    def unreadable(self):
        reads.append(None)
        raise OSError("disk gone")

    first, second = _Ends(), _Ends()
    monkeypatch.setattr(history_module._JournalHistory, "full", unreadable)
    with pytest.warns(RuntimeWarning, match="could not be read back") as caught:
        with pytest.raises(OSError):
            _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[first, second])
    assert first.ended and second.ended  # both cleanup hooks ran, with the window
    assert first.lengths[-1] == second.lengths[-1] == 3
    assert len(reads) == 2  # the failed epoch read, then one attempt at the end — not one per callback
    assert len([w for w in caught if "could not be read back" in str(w.message)]) == 1


def test_on_train_end_reads_the_history_back_once(monkeypatch):
    calls = []
    original = history_module._JournalHistory.full

    def counted(self):
        calls.append(None)
        return original(self)

    monkeypatch.setattr(history_module._JournalHistory, "full", counted)
    first, second = _Full(), _Full()
    _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[first, second])
    assert len(calls) == 3 + 1  # once per dispatch (each epoch, then the end) — never once per callback
    assert first.lengths == second.lengths == [5, 10, 15, 15]


def test_an_unbounded_lr_monitor_keeps_every_epoch_without_reading_history_back(monkeypatch):
    reads = []
    monkeypatch.setattr(history_module._JournalHistory, "full", lambda self: reads.append(None) or [])
    bounded, every = LRMonitor(), LRMonitor(bounded=False)
    _fit("model", HistoryJournal(retention=2, chunk_size=2), callbacks=[bounded, every], n_epochs=4)
    assert len(bounded.history) == 2 and len(every.history) == 4 and not reads


def test_a_failed_chunk_write_leaves_no_temporary(tmp_path):
    def refuse(source, target):
        raise OSError("rename refused")

    directory = tmp_path / "history"
    directory.mkdir()
    with pytest.MonkeyPatch.context() as patch:  # os.replace only; the fixture's chdir stays
        patch.setattr(history_module.os, "replace", refuse)
        with pytest.raises(OSError, match="rename refused"):
            history_module._write_chunk_file(str(directory / "chunk-00000000.jsonl"), b"{}\n")
    assert os.listdir(directory) == []


def test_chunks_are_flushed_at_the_epoch_boundary_not_per_batch(monkeypatch):
    in_boundary = []
    synced = []
    original_sync = history_module._fsync_path

    def at_boundary(method):
        original = getattr(history_module._JournalWriter, method)

        def wrapped(self, *args, **kwargs):
            in_boundary.append(True)
            try:
                return original(self, *args, **kwargs)
            finally:
                in_boundary.pop()

        monkeypatch.setattr(history_module._JournalWriter, method, wrapped)

    def fsync(path):
        synced.append(bool(in_boundary))
        return original_sync(path)

    at_boundary("end_epoch")
    at_boundary("publish")
    monkeypatch.setattr(history_module, "_fsync_path", fsync)
    _fit("model", HistoryJournal(retention=2, chunk_size=1))
    assert synced and all(synced)


def test_counts_accept_numpy_integers_and_chunk_size_defaults_within_retention():
    import numpy as np

    spec = HistoryJournal(retention=np.int64(4), chunk_size=np.int32(2))
    assert (spec.retention, spec.chunk_size, spec.chunk) == (4, 2, 2) and type(spec.retention) is int
    assert HistoryJournal(retention=100).chunk == 100 and HistoryJournal().chunk == 250
    # The default stays a default: replace() resolves it again.
    assert dataclasses.replace(HistoryJournal(retention=1000), retention=100).chunk == 100
    assert dataclasses.replace(HistoryJournal(retention=10), retention=5000).chunk == 250


def test_lineage_follows_resumes_not_a_fresh_runs_named_parent():
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=3)
    generation = _fit("model", spec, n_epochs=2, parent_run_id=parent.id)  # born-again style: starts fresh
    lineage = [(r.epoch_idx, r.batch_idx) for r in iter_history(generation.id, lineage=True)]
    assert lineage == [(e, b) for e in range(2) for b in range(5)]  # its own epochs, each once


def test_lineage_falls_back_when_the_resumed_checkpoint_is_unreadable():
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=3)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id, resume_from_checkpoint="first")
    with open(os.path.join("runs", parent.id, "checkpoints", "first.pt"), "wb") as handle:
        handle.write(b"truncated")
    epochs = [r.epoch_idx for r in iter_history(child.id, lineage=True)]
    assert epochs == [0] * 5 + [1] * 5  # the parent's records before the child's first record


def _fit_with_step(step, history=None, **train):
    batches = [(torch.zeros(2, 4), torch.zeros(2, dtype=torch.long))] * 3
    params = NNTrainParams(n_epochs=2, train_loader=batches, optim=_OPTIM, **train)
    return _model().train(params, train_step_fn=step, history=history)


def test_a_nan_record_migrates(tmp_path):
    nan = float("nan")
    run = _fit_with_step(
        lambda ctx: NNEvaluationDataPoint(loss=nan, error=0.5, accuracy=0.5, f1=0.0, precision=0.0, recall=0.0)
    )
    csv_before = tmp_path / "before.csv"
    csv_before.write_bytes(open(os.path.join("runs", run.id, "idps.csv"), "rb").read())
    migrate_history(run.id)
    export_history_csv(run.id, tmp_path / "after.csv")
    assert filecmp.cmp(tmp_path / "after.csv", csv_before, shallow=False)


def test_numpy_and_tensor_scalars_are_journaled_as_numbers():
    import numpy as np

    def step(ctx):
        return NNEvaluationDataPoint(
            loss=np.float32(0.25), error=torch.tensor(0.5).item(), accuracy=np.float64(0.5), extra={"n": np.int64(3)}
        )

    run = _fit_with_step(step, HistoryJournal(retention=2, chunk_size=1))
    (first, *_) = iter_history(run.id)
    assert first.train_edp.loss == 0.25 and first.train_edp.extra == {"n": 3}
    assert type(first.train_edp.loss) is float


def test_a_migration_interrupted_after_publishing_is_finished_by_a_retry(tmp_path, monkeypatch):
    legacy, before = _legacy_with_csv(tmp_path)
    csv = os.path.join("runs", legacy.id, "idps.csv")
    original = os.remove

    def interrupted(path):
        if path.endswith("idps.csv"):
            raise KeyboardInterrupt
        return original(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(history_module.os, "remove", interrupted)
        with pytest.raises(KeyboardInterrupt):
            migrate_history(legacy.id, spec=HistoryJournal(retention=4, chunk_size=2))
    assert os.path.isfile(csv) and history_module.has_journal(os.path.join("runs", legacy.id))
    migrate_history(legacy.id)  # finishes: the published journal matches the CSV
    assert not os.path.exists(csv)
    export_history_csv(legacy.id, tmp_path / "after.csv")
    assert filecmp.cmp(tmp_path / "after.csv", before, shallow=False)
    with pytest.raises(ValueError, match="already keeps its history in a journal"):
        migrate_history(legacy.id)


def test_lineage_never_repeats_epochs_when_the_parent_checkpoint_moved_on():
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=4)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id, resume_from_checkpoint="first")
    # FIRST is rewritten after the child resumed (as a still-training parent's BEST or LAST would be).
    last = NNCheckpoint.load(run=parent.id, type=Checkpoints.LAST)
    assert last is not None
    last.save(run=parent.id, type=Checkpoints.FIRST)
    epochs = [r.epoch_idx for r in iter_history(child.id, lineage=True)]
    assert epochs == [0] * 5 + [1] * 5  # clamped at the child's first record


def test_a_deleted_parent_starts_the_lineage_at_the_child():
    import shutil

    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=2)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id)
    shutil.rmtree(os.path.join("runs", parent.id))
    with pytest.warns(RuntimeWarning, match="no longer saved"):
        epochs = [r.epoch_idx for r in iter_history(child.id, lineage=True)]
    assert epochs == [2] * 5


def test_an_unknown_branch_point_never_yields_the_parents_later_epochs(monkeypatch):
    import yaml

    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=4)
    with monkeypatch.context() as patch:
        _crash_before_last(patch, 1, rollback=True)  # the child never commits a record
        with pytest.raises(_Boom):
            _fit("model", spec, n_epochs=2, resume_from_run_id=parent.id, resume_from_checkpoint="first")
    (child,) = [run for run in NNRun.all() if run.id != parent.id]
    with open(os.path.join("runs", parent.id, "checkpoints", "first.pt"), "wb") as handle:
        handle.write(b"truncated")
    # The resume recorded the epoch it branched at: the corrupt checkpoint does not matter.
    assert child.resume_status is not None and child.resume_status.source_epoch == 0
    assert {r.epoch_idx for r in iter_history(child.id, lineage=True)} == {0}
    # Status recorded before source_epoch existed: the branch point cannot be known.
    metadata = os.path.join("runs", child.id, "metadata.yaml")
    state = yaml.safe_load(open(metadata))
    del state["resume"]["source_epoch"]
    with open(metadata, "w") as handle:
        yaml.safe_dump(state, handle)
    with pytest.warns(RuntimeWarning, match="cannot tell where run"):
        assert list(iter_history(child.id, lineage=True)) == []


def test_a_corrupt_parent_last_falls_back_to_the_childs_first_record():
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=3)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id)
    with open(os.path.join("runs", parent.id, "checkpoints", "last.pt"), "wb") as handle:
        handle.write(b"truncated")
    expected = [e for e in range(4) for _ in range(5)]
    assert [r.epoch_idx for r in iter_history(child.id, lineage=True)] == expected  # the recorded branch epoch
    import yaml

    metadata = os.path.join("runs", child.id, "metadata.yaml")
    state = yaml.safe_load(open(metadata))
    del state["resume"]["source_epoch"]  # status recorded before source_epoch existed
    with open(metadata, "w") as handle:
        yaml.safe_dump(state, handle)
    with pytest.warns(RuntimeWarning, match="unreadable"):
        assert [r.epoch_idx for r in iter_history(child.id, lineage=True)] == expected  # the child's first record


def test_a_callbacks_reassigned_idps_reaches_the_next_callback_in_a_journal_run():
    class _Trim(Callback):
        def on_epoch_end(self, ctx) -> None:
            ctx.idps = ctx.idps[-2:]

    class _Read(Callback):
        def __init__(self) -> None:
            self.seen: list[int] = []

        def on_epoch_end(self, ctx) -> None:
            self.seen.append(len(ctx.idps))

    full, reader = _Full(), _Read()
    _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[_Trim(), full, reader], n_epochs=2)
    assert full.lengths[:2] == [5, 10] and reader.seen == [2, 2]  # as in an eager run


def test_a_value_the_journal_cannot_store_fails_on_the_first_batch():
    import numpy as np

    steps = []

    def step(ctx):
        steps.append(None)
        return NNEvaluationDataPoint(loss=0.5, error=0.5, extra={"per_class": np.array([0.9, 0.8])})

    with pytest.raises(TypeError, match="cannot store as JSON"):
        _fit_with_step(step, HistoryJournal(retention=10, chunk_size=10))
    assert len(steps) == 1


def test_the_manifest_rename_is_flushed_before_last(monkeypatch):
    events = []
    original_sync, original_save = history_module._fsync_path, NNCheckpoint.save

    def fsync(path):
        events.append(("fsync", os.path.basename(path)))
        return original_sync(path)

    def save(self, *args, **kwargs):
        events.append(("checkpoint", kwargs.get("type")))
        return original_save(self, *args, **kwargs)

    monkeypatch.setattr(history_module, "_fsync_path", fsync)
    monkeypatch.setattr(NNCheckpoint, "save", save)
    _fit("model", HistoryJournal(retention=3, chunk_size=2), n_epochs=1)
    first_checkpoint = next(i for i, event in enumerate(events) if event[0] == "checkpoint")
    assert events[first_checkpoint - 1] == ("fsync", "history")  # the directory, after the manifest rename


def test_a_migration_flushes_once(tmp_path, monkeypatch):
    legacy, _ = _legacy_with_csv(tmp_path)
    syncs = []
    original = history_module._JournalWriter.sync
    monkeypatch.setattr(history_module._JournalWriter, "sync", lambda self: syncs.append(None) or original(self))
    migrate_history(legacy.id)
    assert len(syncs) == 1  # not once per migrated epoch


def test_the_unreadable_journal_warning_points_at_the_callers_line():
    """FEAT-084: attributed to the user's call, not to NNRun._repr_html_."""
    import shutil

    run = _fit("model", HistoryJournal(retention=7, chunk_size=2))
    shutil.rmtree(run.history)
    with pytest.warns(RuntimeWarning, match="journal is unreadable") as caught:
        run._repr_html_()
    assert [w.filename for w in caught if "journal is unreadable" in str(w.message)] == [__file__]


def test_the_chart_falls_back_to_the_window_when_the_journal_is_gone():
    import shutil

    run = _fit("model", HistoryJournal(retention=7, chunk_size=2))
    shutil.rmtree(run.history)
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert run._epoch_series()["epochs"] == [1, 2]  # the window's epochs, from memory
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert "<table" in run._repr_html_()


def test_the_new_history_directory_and_files_are_flushed_writably(monkeypatch):
    opened = []
    original = history_module.os.open

    def spy(path, flags, *args, **kwargs):
        opened.append((path, flags))
        return original(path, flags, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(history_module.os, "open", spy)
        run = _fit("model", HistoryJournal(retention=3, chunk_size=2), n_epochs=1)
    run_dir = os.path.realpath(os.path.dirname(run.history))
    files = [(p, f) for p, f in opened if os.path.realpath(p).startswith(os.path.realpath(run.history) + os.sep)]
    assert files and all(f & os.O_RDWR for _, f in files)  # Windows' fsync needs a writable handle
    assert any(os.path.realpath(p) == run_dir for p, _ in opened)  # the run directory's history/ entry


def test_a_lent_history_does_not_reach_a_later_on_train_end():
    window, full = _Window(), _Full()
    _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[window, full])
    # on_train_end runs in reverse: the full callback first, then the window one.
    assert full.lengths[-1] == 15 and window.lengths[-1] == 3


def test_a_recorded_branch_epoch_survives_an_unreadable_parent_last(monkeypatch):
    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=3)
    with monkeypatch.context() as patch:
        _crash_before_last(patch, 3, rollback=True)  # the child never commits a record
        with pytest.raises(_Boom):
            _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id)
    (child,) = [run for run in NNRun.all() if run.id != parent.id]
    with open(os.path.join("runs", parent.id, "checkpoints", "last.pt"), "wb") as handle:
        handle.write(b"truncated")
    assert sorted({r.epoch_idx for r in iter_history(child.id, lineage=True)}) == [0, 1, 2]


def test_the_best_pointer_is_not_followed_as_a_lineage_parent():
    spec = HistoryJournal(retention=3, chunk_size=2)
    _fit("model", spec, n_epochs=2)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id="best")
    with pytest.warns(RuntimeWarning, match="runs/best pointer"):
        assert {r.epoch_idx for r in iter_history(child.id, lineage=True)} == {2}
    with pytest.raises(ValueError, match="not through the runs/best pointer"):
        migrate_history("best")


def test_a_run_loaded_through_the_best_pointer_keeps_its_own_journal():
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2))
    loaded = NNRun.load("best")
    assert loaded.id == run.id
    assert loaded.history == os.path.realpath(os.path.join("runs", run.id, "history"))


def test_a_malformed_recorded_source_epoch_is_dropped_like_other_bad_status(tmp_path):
    from nnx import ResumeStatus
    from nnx.nn.params.nn_run import _load_resume_status, _read_metadata

    with pytest.raises(ValueError, match="source_epoch"):
        ResumeStatus(mode="stateful", source_run_id="x", source_epoch="3")  # type: ignore[arg-type]
    metadata = tmp_path / "metadata.yaml"
    metadata.write_text("resume:\n  mode: stateful\n  source_run_id: x\n  source_epoch: '3'\n")
    assert _load_resume_status(_read_metadata(str(metadata))) is None


def test_a_malformed_epoch_row_falls_back_to_the_window():
    run = _fit("model", HistoryJournal(retention=7, chunk_size=2))
    rows = os.path.join(run.history, "epochs.jsonl")
    data = open(rows, "rb").read()
    with open(rows, "wb") as handle:
        handle.write(data.replace(b'"improved"', b'"improvex"', 1))  # same length: still committed bytes
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert run._epoch_series()["epochs"] == [1, 2]


def test_a_lost_epoch_row_is_corruption_and_the_chart_falls_back_to_the_window():
    """The rows left are whole and valid: only the committed length tells that one is missing."""
    run = _fit("model", HistoryJournal(retention=7, chunk_size=2))
    rows = os.path.join(run.history, "epochs.jsonl")
    with open(rows, "rb") as handle:
        lines = handle.read().splitlines(keepends=True)
    assert len(lines) == 3 and run._epoch_series()["epochs"] == [0, 1, 2]
    with open(rows, "wb") as handle:
        handle.write(b"".join(lines[:-1]))
    with pytest.raises(HistoryCorruptionError, match="epoch rows .* shorter than its committed"):
        history_module._JournalReader(run.history, index=False).epoch_rows(None)
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert run._epoch_series()["epochs"] == [1, 2]
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert "<table" in run._repr_html_()


@pytest.mark.parametrize("journal", [False, True], ids=["eager", "journal"])
def test_ctx_idps_is_the_live_running_list_during_an_epoch(journal):
    held: dict = {}
    seen: list[tuple[int, int]] = []

    class _Hold(Callback):
        def on_epoch_end(self, ctx) -> None:
            held.setdefault("idps", ctx.idps)

    def step(ctx):
        if "idps" in held:
            last = held["idps"][-1]
            seen.append((last.epoch_idx, last.batch_idx))
        return NNEvaluationDataPoint(loss=0.5, error=0.5)

    batches = [(torch.zeros(2, 4), torch.zeros(2, dtype=torch.long))] * 3
    params = NNTrainParams(n_epochs=3, train_loader=batches, optim=_OPTIM)
    history = HistoryJournal(retention=4, chunk_size=2) if journal else None
    _model().train(params, train_step_fn=step, callbacks=[_Hold()], history=history)
    # The list a callback holds keeps growing with each new record, in both modes.
    assert seen == [(0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
    if journal:
        assert len(held["idps"]) == 4  # and stays within the window


def test_ctx_idps_is_read_only_in_a_journal_run():
    class _Edit(Callback):
        def __init__(self) -> None:
            self.errors: list[str] = []

        def on_epoch_end(self, ctx) -> None:
            try:
                ctx.idps[-1] = ctx.idps[-1].with_val_edp(None)
            except TypeError as exc:
                self.errors.append(type(exc).__name__)
            assert ctx.idps[-2:] == list(ctx.idps)[-2:] and isinstance(ctx.idps[-2:], list)

    edit = _Edit()
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[edit], n_epochs=2)
    assert edit.errors == ["TypeError", "TypeError"]
    last = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert last is not None and last.idp.state() == list(iter_history(run.id))[-1].state()


def test_the_window_view_behaves_like_the_list_it_shows():
    import collections

    records = collections.deque(range(10), maxlen=10)
    view = history_module._WindowView(records)  # type: ignore[arg-type]
    plain = list(range(10))
    for index in [
        slice(None),
        slice(-1, None),
        slice(-3, None),
        slice(2, 5),
        slice(7, 3),
        slice(None, None, 2),
        slice(None, None, -1),
        slice(-4, -1),
        slice(5, None),
        slice(0, 0),
        slice(20, None),
    ]:
        assert view[index] == plain[index], index
    assert list(reversed(view)) == plain[::-1] and view[-1] == 9 and len(view) == 10 and view == plain
    with pytest.raises(TypeError):
        view[0] = 5  # type: ignore[index]
    assert not hasattr(view, "append")


def test_a_full_read_back_checks_the_committed_chunks():
    class _Corrupt(_Full):
        def on_epoch_end(self, ctx) -> None:
            if ctx.epoch == 0:
                path = os.path.join("runs", ctx.run.id, "history", "chunk-00000000.jsonl")
                data = open(path, "rb").read()
                with open(path, "wb") as handle:
                    handle.write(data.replace(b'"batch_idx":0', b'"batch_idx":9', 1))
            else:
                super().on_epoch_end(ctx)

    with pytest.raises(HistoryCorruptionError, match="chunk 0 .* is corrupt"):
        _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[_Corrupt(), _Full()], n_epochs=2)


def test_epoch_rows_sum_exactly_as_the_eager_chart_on_every_python():
    from nnx.nn.params.nn_run import _running_sum

    values = [0.1, 0.7, 0.2, 1e-17, 0.3, 0.6]  # compensated summation would differ in the last bit
    stats = history_module._EpochStats()
    for value in values:
        stats.add(
            NNIterationDataPoint(
                iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=NNEvaluationDataPoint(loss=value, error=value), lr=0.1
            )
        )
    assert stats.loss.total() == (_running_sum(values), len(values))
    assert stats.error.total() == (_running_sum(values), len(values))


def test_the_full_history_lent_to_a_callback_is_read_only_too():
    class _EditFull(_Full):
        def __init__(self) -> None:
            super().__init__()
            self.errors: list[str] = []

        def on_epoch_end(self, ctx) -> None:
            super().on_epoch_end(ctx)
            try:
                ctx.idps[-1] = ctx.idps[-1].with_val_edp(None)
            except TypeError as exc:
                self.errors.append(type(exc).__name__)

    callback = _EditFull()
    _fit("model", HistoryJournal(retention=3, chunk_size=2), callbacks=[callback], n_epochs=2)
    assert callback.errors == ["TypeError", "TypeError"] and callback.lengths[:2] == [5, 10]


def test_a_stopped_epoch_is_absent_from_the_full_history_even_after_its_chunks_were_written(tmp_path, monkeypatch):
    """FEAT-033: a stop at an update boundary discards the epoch in
    progress. With chunk_size=2 that epoch has already written chunks
    before the stop; a "full" callback at on_train_end still sees exactly
    the committed records — the ones the journal and the run report."""
    monkeypatch.chdir(tmp_path)
    seen: dict[str, list[tuple[int, int]]] = {}

    class StopInEpochOne(Callback):
        history_access = "full"

        def on_train_begin(self, ctx) -> None:
            ctx.update_listeners.append(self.on_update)

        def on_update(self, ctx) -> None:
            if ctx.committed_updates == 5 + 4:  # 5 updates per epoch: four into epoch 1
                ctx.stop_at_update = True

        def on_train_end(self, ctx) -> None:
            seen["full"] = [(idp.epoch_idx, idp.batch_idx) for idp in ctx.idps]

    run = _model().train(
        params=_params(3, validate=False),
        callbacks=[StopInEpochOne()],
        history=HistoryJournal(retention=4, chunk_size=2),
    )
    committed = [(idp.epoch_idx, idp.batch_idx) for idp in iter_history(run.id)]
    assert committed == [(0, b) for b in range(5)]
    assert seen["full"] == committed
    # a journal run keeps its retention window in memory
    assert [(idp.epoch_idx, idp.batch_idx) for idp in NNRun.load(run.id).idps] == committed[-4:]


@pytest.mark.parametrize("chunk_size", [2, 4])
def test_a_run_stopped_before_its_first_committed_epoch_loads_with_no_records(tmp_path, monkeypatch, chunk_size):
    """A stop inside epoch 0 commits no epoch: the journal is published
    empty, so the run loads (as an eager run's empty idps.csv does)."""
    monkeypatch.chdir(tmp_path)

    class StopInEpochZero(Callback):
        def on_train_begin(self, ctx) -> None:
            ctx.update_listeners.append(self.on_update)

        def on_update(self, ctx) -> None:
            if ctx.committed_updates == 3:
                ctx.stop_at_update = True

    run = _model().train(
        params=_params(2, validate=False),
        callbacks=[StopInEpochZero()],
        history=HistoryJournal(retention=4, chunk_size=chunk_size),
    )
    assert list(iter_history(run.id)) == []
    assert NNRun.load(run.id).idps == []


# --- #553: lineage follows the parent attempt the child resumed from --------------------------------


def _recorded(read):
    """What ``read()`` returns and the RuntimeWarnings it issued."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = read()
    return result, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("journal", [False, True], ids=["idps.csv", "journal"])
@pytest.mark.parametrize(
    ("entry", "resume_mode"),
    [("model", "stateful"), ("model", "weights_only"), ("trainer", "stateful"), ("trainer", "weights_only")],
)
def test_a_parent_retrained_in_place_is_not_spliced_into_the_childs_lineage(entry, resume_mode, journal, tmp_path):
    spec = HistoryJournal(retention=3, chunk_size=2) if journal else None
    parent = _fit(entry, spec, n_epochs=2)
    child = _fit(entry, spec, n_epochs=1, resume_from_run_id=parent.id, resume_mode=resume_mode)
    assert child.resume_status is not None and child.resume_status.mode == resume_mode
    assert parent.resume_status is not None and parent.resume_status.attempt_token is not None
    assert child.resume_status.source_attempt_token == parent.resume_status.attempt_token
    own = _states(iter_history(child.id))
    # The parent attempt the child resumed from: stitched, with no warning.
    intact, messages = _recorded(lambda: _states(iter_history(child.id, lineage=True)))
    assert intact == _states(iter_history(parent.id)) + own and messages == []

    retrained = _fit(entry, spec, n_epochs=2, overwrite_existing=True)  # same configuration: same run id
    assert retrained.id == parent.id
    lineage, messages = _recorded(lambda: _states(iter_history(child.id, lineage=True)))
    assert lineage == own
    assert len(messages) == 1 and parent.id in messages[0] and "retrained in place" in messages[0]
    count, messages = _recorded(lambda: export_history_csv(child.id, tmp_path / "lineage.csv", lineage=True))
    assert count == len(own) and len(messages) == 1 and "retrained in place" in messages[0]
    export_history_csv(child.id, tmp_path / "own.csv")
    assert filecmp.cmp(tmp_path / "lineage.csv", tmp_path / "own.csv", shallow=False)


def test_a_parent_whose_checkpoints_and_metadata_are_rewritten_by_its_own_attempt_stays_stitched():
    parent = _fit("model", n_epochs=3)
    child = _fit("model", n_epochs=1, resume_from_run_id=parent.id)
    expected = _states(iter_history(child.id, lineage=True))
    # LAST and FIRST published again, and metadata.yaml rewritten, as a still-training parent does.
    for tag in (Checkpoints.LAST, Checkpoints.FIRST):
        checkpoint = NNCheckpoint.load(run=parent.id, type=tag)
        assert checkpoint is not None
        checkpoint.save(run=parent.id, type=tag)
    NNRun.load(parent.id).save()
    lineage, messages = _recorded(lambda: _states(iter_history(child.id, lineage=True)))
    assert lineage == expected and messages == []


def test_a_child_recorded_without_an_attempt_token_stitches_as_before():
    import yaml

    spec = HistoryJournal(retention=3, chunk_size=2)
    parent = _fit("model", spec, n_epochs=2)
    child = _fit("model", spec, n_epochs=1, resume_from_run_id=parent.id)
    expected = _states(iter_history(child.id, lineage=True))
    metadata = os.path.join("runs", child.id, "metadata.yaml")
    state = yaml.safe_load(open(metadata, encoding="utf-8"))
    del state["resume"]["source_attempt_token"]  # status recorded before attempt tokens
    with open(metadata, "w", encoding="utf-8") as handle:
        yaml.safe_dump(state, handle, sort_keys=True)
    _fit("model", spec, n_epochs=2, overwrite_existing=True)  # an untokened child cannot tell the attempts apart
    lineage, messages = _recorded(lambda: _states(iter_history(child.id, lineage=True)))
    assert lineage == expected and messages == []
    del state["resume"]["source_epoch"]  # the branch epoch is then read from the parent's checkpoint
    with open(metadata, "w", encoding="utf-8") as handle:
        yaml.safe_dump(state, handle, sort_keys=True)
    lineage, messages = _recorded(lambda: _states(iter_history(child.id, lineage=True)))
    assert lineage == expected and messages == []


def test_the_attempt_tokens_are_omitted_from_state_when_unset_and_validated():
    from nnx import ResumeStatus

    assert "attempt_token" not in ResumeStatus().state()
    assert "source_attempt_token" not in ResumeStatus().state()
    status = ResumeStatus(mode="stateful", source_run_id="x", attempt_token="a" * 32, source_attempt_token="b" * 32)
    assert status.state()["attempt_token"] == "a" * 32 and status.state()["source_attempt_token"] == "b" * 32
    assert ResumeStatus.from_state(status.state()) == status
    for field in ("attempt_token", "source_attempt_token"):
        for bad in ("", 3):
            with pytest.raises(ValueError, match=field):
                ResumeStatus(**{field: bad})  # type: ignore[arg-type]


# --- #551: journal JSON nested too deeply to read --------------------------------------------------


def _deep(levels: int) -> bytes:
    return b"[" * levels + b"]" * levels


def _publish_manifest(directory: str, **changes) -> None:
    """Rewrite journal.json with ``changes``, as an edit that keeps it valid would."""
    path = os.path.join(directory, "journal.json")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest.update(changes)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(history_module._manifest_text(manifest))


def _publish_index(directory: str, lines: list[bytes]) -> None:
    """Rewrite index.jsonl and re-chain it in the manifest, so only a line's content is wrong."""
    with open(os.path.join(directory, "index.jsonl"), "wb") as handle:
        handle.write(b"".join(lines))
    chain = history_module._GENESIS
    for line in lines:
        chain = history_module._chain(chain, line)
    _publish_manifest(directory, index_bytes=sum(map(len, lines)), index_chain=chain)


def _publish_deep_extra(directory: str, deep: str) -> None:
    """Give an otherwise valid journal.json an extra key holding ``deep`` (JSON text)."""
    path = os.path.join(directory, "journal.json")
    _publish_manifest(directory, extra="__DEEP__")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace('"__DEEP__"', deep))


@pytest.mark.parametrize("levels", [1500, 20000])
def test_a_deeply_nested_journal_manifest_is_corruption(levels):
    """FIX-083: the reader mapped only ValueError, so the parser's
    RecursionError (its limit varies by Python version) escaped NNRun.load,
    iter_history and the notebook chart's fallback. The deep value sits
    under a key of a valid manifest, so where the parser reads it (1500
    levels on 3.12+) only the depth bound refuses it."""
    run = _fit("model", HistoryJournal(retention=4))
    _publish_deep_extra(_journal(run), _deep(levels).decode())
    with pytest.raises(HistoryCorruptionError):
        NNRun.load(run.id)
    with pytest.raises(HistoryCorruptionError):
        list(iter_history(run.id))
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert "<table" in run._repr_html_()


def test_a_valid_journal_manifest_with_a_deeply_nested_extra_key_is_refused():
    run = _fit("model", HistoryJournal(retention=4))
    _publish_deep_extra(_journal(run), '{"k":' * 599 + "{}" + "}" * 599)
    for read in (lambda: NNRun.load(run.id), lambda: list(iter_history(run.id))):
        with pytest.raises(HistoryCorruptionError, match="nested more than 256 levels"):
            read()


def test_a_deeply_nested_committed_line_is_corruption_even_behind_its_hash():
    """Index lines pass the hash chain and chunk lines their SHA-256, and
    epoch rows only their byte length, so an edit that recomputes those
    reaches the parser."""
    run = _fit("model", HistoryJournal(retention=2, chunk_size=2))
    directory = _journal(run)
    with open(os.path.join(directory, "index.jsonl"), "rb") as handle:
        lines = handle.read().splitlines(keepends=True)
    _publish_index(directory, [*lines[:-1], _deep(20000) + b"\n"])
    with pytest.raises(HistoryCorruptionError, match="committed index .* malformed: a line is nested"):
        NNRun.load(run.id)
    _publish_index(directory, lines)  # restored: the next case edits a chunk
    NNRun.load(run.id)

    chunk = os.path.join(directory, "chunk-00000000.jsonl")
    with open(chunk, "rb") as handle:
        records = handle.read().splitlines(keepends=True)
    edited = b"".join([_deep(20000) + b"\n", *records[1:]])
    with open(chunk, "wb") as handle:
        handle.write(edited)
    entry = json.loads(lines[0])
    entry["sha256"] = hashlib.sha256(edited).hexdigest()
    _publish_index(directory, [history_module._json_line(entry), *lines[1:]])
    with pytest.raises(HistoryCorruptionError, match="record of committed history chunk 0 .* nested"):
        list(iter_history(run.id))
    with open(chunk, "wb") as handle:
        handle.write(b"".join(records))
    _publish_index(directory, lines)  # restored: the last case edits an epoch row
    assert len(list(iter_history(run.id))) == 15

    rows = os.path.join(directory, "epochs.jsonl")
    with open(rows, "rb") as handle:
        epoch_lines = handle.read().splitlines(keepends=True)
    deep_rows = b"".join([_deep(20000) + b"\n", *epoch_lines[1:]])
    with open(rows, "wb") as handle:
        handle.write(deep_rows)
    _publish_manifest(directory, epochs_bytes=len(deep_rows))
    with pytest.raises(HistoryCorruptionError, match="epoch rows .* unreadable: a row is nested"):
        history_module._JournalReader(directory, index=False).epoch_rows(None)
    with pytest.warns(RuntimeWarning, match="journal is unreadable"):
        assert "<table" in run._repr_html_()


# --- #552: a real flush I/O error fails the epoch -------------------------------------------------


def _key(stat) -> tuple[int, int]:
    return stat.st_dev, stat.st_ino


def _in_a_journal(fd: int, chosen=None) -> bool:
    """Whether ``fd`` is a ``runs/<id>/history/`` directory or one of its
    files — only a file whose name ``chosen`` selects, when it is given."""
    key = _key(os.fstat(fd))
    for run_id in os.listdir("runs") if os.path.isdir("runs") else ():
        directory = os.path.join("runs", run_id, "history")
        if not os.path.isdir(directory):
            continue
        if chosen is None and key == _key(os.stat(directory)):
            return True
        if any(key == _key(entry.stat()) for entry in os.scandir(directory) if chosen is None or chosen(entry.name)):
            return True
    return False


class _FailFlushesFrom(Callback):
    """From ``epoch``'s end on — before its history is saved — fail the flush
    primitives (``F_FULLFSYNC``, stood in for where the platform lacks it,
    and ``os.fsync``) on the journal's files with ``code`` (only on the files
    whose names ``chosen`` selects, when it is given)."""

    def __init__(self, patch, epoch: int, code: int, chosen=None) -> None:
        self.epoch, self.failing = epoch, False
        real_fsync = os.fsync

        def fail_or_flush(fd, *args):
            if self.failing and _in_a_journal(fd, chosen):
                raise OSError(code, os.strerror(code))
            return real_fsync(fd)

        patch.setattr(atomic_io, "fcntl", types.SimpleNamespace(F_FULLFSYNC=51, fcntl=fail_or_flush))
        patch.setattr(os, "fsync", fail_or_flush)

    def on_epoch_end(self, ctx) -> None:
        self.failing = self.failing or ctx.epoch == self.epoch


def _the_run_id() -> str:
    (run_id,) = [entry for entry in os.listdir("runs") if entry != "best" and not entry.startswith(".")]
    return run_id


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_journal_flush_io_error_fails_the_epoch_before_its_manifest_and_last(entry, monkeypatch):
    with monkeypatch.context() as patch:
        failing = _FailFlushesFrom(patch, 1, errno.EIO)
        with pytest.raises(OSError) as caught:
            _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[failing])
    assert caught.value.errno == errno.EIO
    run_id = _the_run_id()
    with open(os.path.join("runs", run_id, "history", "journal.json"), encoding="utf-8") as handle:
        assert json.load(handle)["epochs"] == 1  # epoch 1's manifest was never published
    assert NNCheckpoint.load(run_id, Checkpoints.LAST).idp.epoch_idx == 0
    assert {record.epoch_idx for record in NNRun.load(run_id).idps} == {0}
    assert {record.epoch_idx for record in iter_history(run_id)} == {0}


@pytest.mark.parametrize("name", ["chunk-", "index.jsonl", "epochs.jsonl"])
@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_an_io_error_flushing_one_journal_file_fails_the_epoch(entry, name, monkeypatch):
    """Only one of the epoch's files fails (Linux reports a writeback error
    per inode): the manifest's own flush succeeds, so the epoch fails only
    if the history step raises the error that file's flush returned."""
    with monkeypatch.context() as patch:
        failing = _FailFlushesFrom(patch, 1, errno.EIO, chosen=lambda entry_name: entry_name.startswith(name))
        with pytest.raises(OSError) as caught:
            _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[failing])
    assert caught.value.errno == errno.EIO
    run_id = _the_run_id()
    with open(os.path.join("runs", run_id, "history", "journal.json"), encoding="utf-8") as handle:
        assert json.load(handle)["epochs"] == 1  # epoch 1's manifest was never published
    assert NNCheckpoint.load(run_id, Checkpoints.LAST).idp.epoch_idx == 0
    assert {record.epoch_idx for record in iter_history(run_id)} == {0}


class _FailReopensFrom(Callback):
    """From ``epoch``'s end on, fail reopening a journal file for its flush
    with ``EACCES`` — a file that cannot be reopened was never flushed."""

    def __init__(self, patch, epoch: int) -> None:
        self.epoch, self.failing = epoch, False
        real_open = os.open

        def fail_or_open(path, flags, *args, **kwargs):
            in_journal = os.path.basename(os.path.dirname(os.fspath(path))) == "history"
            if self.failing and flags == os.O_RDWR and in_journal and not os.path.isdir(path):
                raise OSError(errno.EACCES, os.strerror(errno.EACCES), path)
            return real_open(path, flags, *args, **kwargs)

        patch.setattr(os, "open", fail_or_open)

    def on_epoch_end(self, ctx) -> None:
        self.failing = self.failing or ctx.epoch == self.epoch


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_a_journal_file_that_cannot_be_reopened_fails_the_epoch(entry, monkeypatch):
    """Only an unopenable directory (Windows) is skipped; a journal file the
    flush cannot reopen fails the epoch before its manifest and LAST."""
    with monkeypatch.context() as patch:
        failing = _FailReopensFrom(patch, 1)
        with pytest.raises(OSError) as caught:
            _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[failing])
    assert caught.value.errno == errno.EACCES
    run_id = _the_run_id()
    with open(os.path.join("runs", run_id, "history", "journal.json"), encoding="utf-8") as handle:
        assert json.load(handle)["epochs"] == 1  # epoch 1's manifest was never published
    assert NNCheckpoint.load(run_id, Checkpoints.LAST).idp.epoch_idx == 0
    assert {record.epoch_idx for record in iter_history(run_id)} == {0}


@pytest.mark.parametrize("entry", ["model", "trainer"])
def test_an_unsupported_journal_flush_does_not_fail_training(entry, monkeypatch):
    with monkeypatch.context() as patch:
        failing = _FailFlushesFrom(patch, 0, errno.ENOTSUP)
        run = _fit(entry, HistoryJournal(retention=3, chunk_size=2), callbacks=[failing])
    assert NNCheckpoint.load(run.id, Checkpoints.LAST).idp.epoch_idx == 2
    assert len(list(iter_history(run.id))) == 15


def test_every_journal_file_reaches_the_flush_primitive_before_last(monkeypatch):
    """The chunks, the index, the epoch rows and ``history/`` itself are
    flushed through the resume points' primitive before the first LAST."""
    flushed: list[tuple[int, int]] = []
    at_last: list[tuple[int, int]] = []
    real_flush, real_save = atomic_io.full_fsync, NNCheckpoint.save

    def flush(fd):
        flushed.append(_key(os.fstat(fd)))
        return real_flush(fd)

    def save(self, *args, **kwargs):
        if not at_last:
            at_last.extend(flushed)
        return real_save(self, *args, **kwargs)

    monkeypatch.setattr(atomic_io, "full_fsync", flush)
    monkeypatch.setattr(NNCheckpoint, "save", save)
    run = _fit("model", HistoryJournal(retention=3, chunk_size=2), n_epochs=1)
    names = sorted(os.listdir(run.history))
    expected = [name for name in names if name.startswith("chunk-")] + ["epochs.jsonl", "index.jsonl"]
    assert len(expected) == 5  # three chunks of five records
    for name in expected:
        assert _key(os.stat(os.path.join(run.history, name))) in at_last, name
    assert _key(os.stat(run.history)) in at_last
