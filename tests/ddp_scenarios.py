"""Two-process DDP scenarios for tests/test_ddp_adapter.py and
tests/test_ddp_resume.py (FEAT-030).

Launched exactly as users launch NNx under DDP::

    python -m torch.distributed.run --standalone --nproc_per_node=2 tests/ddp_scenarios.py SCENARIO OUT_DIR

Each rank works in OUT_DIR (the shared working directory, so ``runs/`` is
shared like a single node's disk) and saves what it saw to
``OUT_DIR/rank<r>.pt``; the tests compare those with a single-process
reference. Not collected by pytest (no ``test_`` prefix).
"""

from __future__ import annotations

import atexit
import faulthandler
import gc
import io
import os
import pickle
import sys
import traceback
import weakref
from dataclasses import replace

import torch

from nnx import (
    Activations,
    Checkpoints,
    CompileSpec,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
    TaskSpec,
)
from nnx import distributed as nnx_dist
from nnx.history import HistoryJournal
from nnx.monitors import MonitorSpec
from nnx.nn.callbacks import Callback, EarlyStopping, ModelCheckpoint, TensorBoardCallback
from nnx.nn.params.nn_checkpoint import NNCheckpoint

IGNORE = -100
FEATURES, CLASSES = 4, 3


class Rows(torch.utils.data.Dataset):
    """Deterministic rows: features, a class target, and IGNORE targets where asked."""

    def __init__(self, n: int, *, seed: int, ignore: tuple[int, ...] = (), nan: tuple[int, ...] = ()) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.X = torch.randn(n, FEATURES, generator=generator)
        self.y = torch.randint(0, CLASSES, (n,), generator=generator)
        for row in ignore:
            self.y[row] = IGNORE
        for row in nan:
            self.X[row] = float("nan")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.X[index], self.y[index]


class UnreadableRows(Rows):
    """``Rows`` whose every sample fails to read (a corrupt or missing file)."""

    def __getitem__(self, index: int):
        raise OSError(f"cannot read sample {index}")


class StallingRows(UnreadableRows):
    """``UnreadableRows`` whose read stalls 5 s past the group's timeout
    (``NNX_DDP_TIMEOUT``) before it fails: a hung network mount, say. It
    fails rather than serves, so this rank enters no collective once its
    peer has left (on macOS, Gloo's uv transport can then hang)."""

    def __getitem__(self, index: int):
        import time

        time.sleep(float(os.environ.get("NNX_DDP_TIMEOUT", "60")) + 5)
        return super().__getitem__(index)


def _device() -> Devices:
    """CPU (Gloo), or CUDA (NCCL, one device per rank) when the launch sets
    ``NNX_DDP_DEVICE=cuda`` (FEAT-043's two-GPU parity run)."""
    return Devices.CUDA if os.environ.get("NNX_DDP_DEVICE") == "cuda" else Devices.CPU


def model(input_dim: int = FEATURES) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=input_dim, output_dim=CLASSES, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=_device(), loss=Losses.CROSS_ENTROPY),
    )


def train_set() -> Rows:
    # 11 rows: odd, so the pad policy repeats one; ignored targets fall unevenly on the ranks.
    return Rows(11, seed=1, ignore=(0, 3, 4))


def val_set(n: int = 5) -> Rows:
    return Rows(n, seed=2)


def sgd_optim(accumulate: int = 2) -> NNOptimParams:
    return NNOptimParams.builder().sgd(max_lr=0.1).accumulate_grad(accumulate).build()


def params(train_loader, val_loader=None, **kwargs) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=kwargs.pop("n_epochs", 2),
        train_loader=train_loader,
        val_loader=val_loader,
        optim=kwargs.pop("optim", None) or sgd_optim(kwargs.pop("accumulate", 2)),
        overwrite_existing=kwargs.pop("overwrite_existing", True),
        **kwargs,
    )


def summary(run) -> dict:
    return {
        "run_id": run.id,
        "train_loss": [idp.train_edp.loss for idp in run.idps],
        "train_accuracy": [idp.train_edp.accuracy for idp in run.idps],
        "val_loss": [None if idp.val_edp is None else idp.val_edp.loss for idp in run.idps],
        "val_accuracy": [None if idp.val_edp is None else idp.val_edp.accuracy for idp in run.idps],
        "epochs": sorted({idp.epoch_idx for idp in run.idps}),
    }


class Undeclared(Callback):
    pass


class TopologyChanging(Callback):
    """Changes model.net's topology as QAT does: it overrides only checkpoint_transforms."""

    def checkpoint_transforms(self):
        return ()


class WriterComponent(Callback):
    """A writer-only callback that also carries checkpointed state."""

    distributed = "writer"

    def component_spec(self):
        from nnx.components import ComponentSpec

        return ComponentSpec(name="writer-counter", version=1)

    def component_state(self):
        return {"count": 0}

    def load_component_state(self, state, *, version):
        pass


class EventLog(Callback):
    """Writes a file when constructed, like TensorBoardCallback / WandbCallback."""

    distributed = "unsupported"

    def __init__(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"events.{os.getpid()}"), "w", encoding="utf-8") as handle:
            handle.write("constructed\n")


class FailingWriterCallback(Callback):
    distributed = "writer"

    def on_epoch_end(self, ctx) -> None:
        raise OSError("disk full (injected on the writer)")


class FailingWriterHook(Callback):
    """#540: a writer-only callback failing (a full disk, say) in
    ``on_train_begin``, ``on_train_end`` or the update listener it registers
    in ``on_train_begin`` (``hook="listener"``)."""

    distributed = "writer"

    def __init__(self, hook: str) -> None:
        self.hook = hook

    def on_train_begin(self, ctx) -> None:
        if self.hook == "listener":
            ctx.update_listeners.append(self.fail)
        elif self.hook == "on_train_begin":
            self.fail()

    def on_train_end(self, ctx) -> None:
        if self.hook == "on_train_end":
            self.fail()

    def fail(self, *_) -> None:
        raise OSError(disk_full(self.hook))


class LateListener(Callback):
    """#768: a writer-only update listener registered in ``on_epoch_begin`` of
    epoch 0, after ``on_train_begin``. ``mode="fail"`` raises in it;
    ``mode="stop"`` sets ``ctx.stop_at_update`` at update ``stop_at``."""

    distributed = "writer"

    def __init__(self, mode: str, stop_at: int = 1) -> None:
        self.mode = mode
        self.stop_at = stop_at
        self.registered = False

    def on_epoch_begin(self, ctx) -> None:
        if not self.registered:
            self.registered = True
            ctx.update_listeners.append(self.on_update)

    def on_update(self, ctx) -> None:
        if self.mode == "fail":
            raise OSError(disk_full("a late update listener"))
        if ctx.committed_updates == self.stop_at:
            ctx.stop_at_update = True


def disk_full(where: str) -> str:
    return f"disk full (injected in {where} on the writer)"


def unwritable_provenance():
    """#540: the writer cannot write ``provenance.json`` (the attempt start);
    returns the undo."""
    from nnx import provenance

    real = provenance._write_json

    def full(path, value):
        if os.path.basename(path) == "provenance.json":
            raise OSError(disk_full("attempt"))
        real(path, value)

    provenance._write_json = full
    return lambda: setattr(provenance, "_write_json", real)


class TrainEndDraw(Callback):
    """#538: a draw on every rank once training ends (a final test score on a
    loader without a generator); records each rank's streams before it. A
    draw in every session's on_train_begin, and a rank-sized one after each
    epoch, give the ranks streams of their own to restore."""

    distributed = "all"

    def __init__(self) -> None:
        self.rng_before = None

    def on_train_begin(self, ctx) -> None:
        torch.rand(1)

    def on_epoch_end(self, ctx) -> None:
        torch.rand(torch.distributed.get_rank() + 1)

    def on_train_end(self, ctx) -> None:
        self.rng_before = torch.get_rng_state()
        torch.rand(1)


def dropout_model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=FEATURES, output_dim=CLASSES, hidden_dims=[6], dropout_prob=0.3, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=_device(), loss=Losses.CROSS_ENTROPY),
    )


def batchnorm_model() -> NNModel:
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(FEATURES, 6), torch.nn.BatchNorm1d(6), torch.nn.Linear(6, CLASSES))
    return NNModel(module=net, params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY))


# #503: sum-reduction task losses with one rank's optimizer window masked.
# 12 unshuffled rows give each rank 3 batches of 2: rank r's batch b holds
# rows 4b + r and 4b + r + 2. Each case: (accumulate_grad_batches, the rows
# whose targets are masked).
SUM_ROWS = 12
SUM_MASK_CASES = {
    "writer_window_acc1": (1, (0, 2)),
    "nonwriter_window_acc1": (1, (1, 3)),
    "writer_window_acc2": (2, (0, 2, 4, 6)),
    "nonwriter_window_acc2": (2, (1, 3, 5, 7)),
    "one_batch_of_window_acc2": (2, (1, 3)),
    "every_rank_acc1": (1, (0, 1, 2, 3)),
    "every_rank_acc2": (2, (0, 1, 2, 3, 4, 5, 6, 7)),
}
# The sum losses of the three task adapters, plus a mean task loss and a
# task-free sum loss, whose results #503 leaves unchanged.
SUM_LOSSES = ("cross_entropy", "nll", "mse", "bce", "cross_entropy_mean", "task_free_sum")


class TaskRows(Rows):
    """``Rows`` over given features and targets, of any target shape."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor) -> None:
        self.X, self.y = X, y


def sum_task_rows(loss: str, masked: tuple[int, ...]) -> TaskRows:
    """Rows for ``loss``: ``masked`` rows hold IGNORE class targets, or NaN
    regression targets / multilabel labels."""
    generator = torch.Generator().manual_seed(5)
    X = torch.randn(SUM_ROWS, FEATURES, generator=generator)
    rows = list(masked)
    if loss == "mse":
        y = torch.randn(SUM_ROWS, 2, generator=generator) * 0.5
        y[rows] = float("nan")
    elif loss == "bce":
        y = torch.randint(0, 2, (SUM_ROWS, CLASSES), generator=generator).float()
        y[rows] = float("nan")
    else:
        y = torch.randint(0, CLASSES, (SUM_ROWS,), generator=generator)
        y[rows] = IGNORE
    return TaskRows(X, y)


def sum_task_model(loss: str) -> NNModel:
    categorical = TaskSpec.categorical(CLASSES, ignore_index=IGNORE)
    task, enum, loss_fn, outputs = {
        "cross_entropy": (
            categorical,
            Losses.CROSS_ENTROPY,
            torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=IGNORE),
            CLASSES,
        ),
        "nll": (
            categorical,
            Losses.NEGATIVE_LOG_LIKELIHOOD,
            torch.nn.NLLLoss(reduction="sum", ignore_index=IGNORE),
            CLASSES,
        ),
        "mse": (TaskSpec.regression(2), Losses.MEAN_SQUARED_ERROR, torch.nn.MSELoss(reduction="sum"), 2),
        "bce": (
            TaskSpec.multilabel(CLASSES),
            Losses.BINARY_CROSS_ENTROPY,
            torch.nn.BCEWithLogitsLoss(reduction="sum"),
            CLASSES,
        ),
        "cross_entropy_mean": (
            categorical,
            Losses.CROSS_ENTROPY,
            torch.nn.CrossEntropyLoss(ignore_index=IGNORE),
            CLASSES,
        ),
        "task_free_sum": (
            None,
            Losses.CROSS_ENTROPY,
            torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=IGNORE),
            CLASSES,
        ),
    }[loss]
    torch.manual_seed(0)
    built = NNModel(
        net_params=NNParams(
            input_dim=FEATURES, output_dim=outputs, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=_device(), loss=enum, task=task),
    )
    built.loss_fn = loss_fn
    return built


def sum_task_params(train_loader, loss: str, case: str) -> NNTrainParams:
    return params(
        train_loader,
        accumulate=SUM_MASK_CASES[case][0],
        data_id=f"sum-{loss}-{case}",
        monitor=MonitorSpec(metric="loss", split="train"),
    )


class CountedSteps:
    """Counts the optimizer updates (``SGD.step`` calls) taken inside it."""

    def __enter__(self) -> CountedSteps:
        self.count = 0
        self._step = torch.optim.SGD.step
        counter = self

        def step(optimizer, *args, **kwargs):
            counter.count += 1
            return counter._step(optimizer, *args, **kwargs)

        torch.optim.SGD.step = step  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc) -> None:
        torch.optim.SGD.step = self._step  # type: ignore[method-assign]


def sum_task_summary(run, steps: int) -> dict:
    """What a #503 parity case compares: per-batch and epoch losses, monitor
    statuses, the BEST checkpoint's state and the update count."""
    best = NNCheckpoint.load(run.id, Checkpoints.BEST)
    return {
        "train_loss": [idp.train_edp.loss for idp in run.idps],
        "epoch_loss": [idp.train_summary.loss for idp in run.idps if idp.train_summary is not None],
        "status": [idp.selection.status for idp in run.idps if idp.selection is not None],
        "best": None if best is None else best.net_state,
        "steps": steps,
    }


class MyMSE(torch.nn.MSELoss):
    """#512: a stock-forward ``MSELoss`` subclass (only a name)."""


def stock_forward_rows() -> TaskRows:
    """The #512 rows: unshuffled batches of 4 give rank 0 rows 0, 2, 4, 6
    (unmasked) and rank 1 rows 1, 3, 5, 7 (row 5 has one NaN target)."""
    generator = torch.Generator().manual_seed(1)
    X, y = torch.randn(8, 3, generator=generator), torch.randn(8, 3, generator=generator)
    y[5, 1] = float("nan")
    return TaskRows(X, y)


def stock_forward_model(loss_fn: torch.nn.Module) -> NNModel:
    torch.manual_seed(0)
    built = NNModel(
        net_params=NNParams(input_dim=3, output_dim=3, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD, device=_device(), loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(3)
        ),
    )
    built.loss_fn = loss_fn
    return built


STOCK_FORWARD_LOSSES = {"mse": torch.nn.MSELoss, "my_mse": MyMSE}

# #576: the Python-level collectives counted inside the default training step.
COLLECTIVES = ("all_gather_object", "all_reduce", "all_gather", "broadcast", "barrier")
# label: (a task model?, accumulate_grad_batches)
COLLECTIVE_FITS = {"acc1": (False, 1), "acc2": (False, 2), "task_acc1": (True, 1), "task_acc2": (True, 2)}


class CountedCollectives:
    """Counts each ``torch.distributed`` collective called from inside
    ``default_train_step`` while it is entered (the gradient all-reduce
    runs in DDP's C++ reducer and is not one of them)."""

    def __enter__(self) -> CountedCollectives:
        self.counts = dict.fromkeys(COLLECTIVES, 0)
        self._originals = {name: getattr(torch.distributed, name) for name in COLLECTIVES}
        for name, original in self._originals.items():
            setattr(torch.distributed, name, self._counted(name, original))
        return self

    def _counted(self, name: str, original):
        def collective(*args, **kwargs):
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_name != "default_train_step":
                frame = frame.f_back
            if frame is not None:
                self.counts[name] += 1
            return original(*args, **kwargs)

        return collective

    def __exit__(self, *exc) -> None:
        for name, original in self._originals.items():
            setattr(torch.distributed, name, original)


def collective_fit(task: bool, accumulate: int) -> tuple[NNModel, NNTrainParams]:
    """A one-epoch fit of ``train_set()`` (three steps per rank), for a
    task-free model or one with a categorical task."""
    m = model()
    if task:
        torch.manual_seed(0)
        m = NNModel(
            net_params=NNParams(
                input_dim=FEATURES, output_dim=CLASSES, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(
                net=Nets.FEED_FWD,
                device=_device(),
                loss=Losses.CROSS_ENTROPY,
                task=TaskSpec.categorical(CLASSES, ignore_index=IGNORE),
            ),
        )
    loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
    return m, params(loader, accumulate=accumulate, n_epochs=1, data_id=f"collectives-{task}-{accumulate}")


class GatheredTensors:
    """Records, for each ``all_gather_object`` the default training step makes
    (entered like ``CountedCollectives``), whether the object it gathers holds
    a ``torch.Tensor`` as pickled (FEAT-206)."""

    def __enter__(self) -> GatheredTensors:
        self.holds: list[bool] = []
        self._original = torch.distributed.all_gather_object
        torch.distributed.all_gather_object = self._counted
        return self

    def _counted(self, object_list, obj, *args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name != "default_train_step":
            frame = frame.f_back
        if frame is not None:
            self.holds.append(_holds_tensor(obj))
        return self._original(object_list, obj, *args, **kwargs)

    def __exit__(self, *exc) -> None:
        torch.distributed.all_gather_object = self._original


def _holds_tensor(value: object) -> bool:
    """Whether pickling ``value``, as ``all_gather_object`` does, meets a torch.Tensor."""
    found = False

    class Probe(pickle.Pickler):
        def persistent_id(self, obj):
            nonlocal found
            found = found or isinstance(obj, torch.Tensor)
            return None  # pickled as usual; only looked at

    Probe(io.BytesIO()).dump(value)
    return found


def _no_counts(model, adapter, ctx) -> bool:
    """``_counted_records`` refusing every step: the outputs gather (FEAT-206)."""
    return False


def _step_records(run) -> dict[str, list]:
    """Each training step's record fields, in step order (FEAT-206)."""
    edps = [idp.train_edp for idp in run.idps]
    fields = ("loss", "accuracy", "f1", "recall", "precision", "error")
    return {field: [getattr(edp, field) for edp in edps] for field in fields}


def verdict_rows(nan: tuple[int, ...] = (), unscorable: tuple[int, ...] = ()) -> torch.utils.data.Dataset:
    """Four regression rows with class-valued targets: unshuffled batches of
    2 give rank 0 rows 0 and 2, rank 1 rows 1 and 3. ``nan`` rows hold NaN
    features (a non-finite loss), ``unscorable`` rows a fractional target."""
    from torch.utils.data import TensorDataset

    X = torch.randn(4, FEATURES, generator=torch.Generator().manual_seed(3))
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    for row in nan:
        X[row] = float("nan")
    for row in unscorable:
        y[row] = 0.5
    return TensorDataset(X, y)


# #576: which rank fails which step agreement (rows of verdict_rows), and for
# a task model (no target check) or not.
VERDICT_CASES = {
    "nan_rank0": (False, {"nan": (0,)}),
    "nan_both": (False, {"nan": (0, 1)}),
    "unscorable_rank1": (False, {"unscorable": (1,)}),
    "unscorable_both": (False, {"unscorable": (0, 1)}),
    "nan_rank0_unscorable_rank1": (False, {"nan": (0,), "unscorable": (1,)}),
    "nan_and_unscorable_rank0": (False, {"nan": (0,), "unscorable": (0,)}),
    "task_nan_rank1": (True, {"nan": (1,)}),
}


def scenario(name: str, rank: int, world_size: int) -> dict:
    out: dict = {"rank": rank, "world_size": world_size}
    if name == "parity":
        m = model()
        validation = nnx_dist.validation_loader(val_set(), batch_size=2)
        run = m.train(
            params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3), validation),
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
        out["validation_ids"] = validation.ids()
        out["last_keys"] = sorted(NNCheckpoint.load(run.id, Checkpoints.LAST).net_state)
    elif name in ("update_hooks", "update_hooks_raises"):
        # FEAT-153: every rank hears each committed update, in order; with the
        # raising variant, rank 0's error in the hook reaches every rank.
        seen: list[tuple[int, int]] = []

        class Counting(Callback):
            distributed = "all"  # rank behaviour under DDP (FEAT-030)

            def on_optimizer_update(self, ctx, event) -> None:
                seen.append((event.update_idx, event.microbatches))

        class RefusesOnRankZero(Callback):
            distributed = "all"  # rank behaviour under DDP (FEAT-030)

            def on_optimizer_update(self, ctx, event) -> None:
                if rank == 0 and event.update_idx == 2:
                    raise RuntimeError("rank 0 refuses update 2")  # recorded for the test

        callbacks = [Counting()] + ([RefusesOnRankZero()] if name == "update_hooks_raises" else [])
        m = model()
        try:
            run = m.train(
                params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3)),
                distributed=nnx_dist.DDP(),
                callbacks=callbacks,
            )
            out.update(summary(run))
        except RuntimeError as error:  # recorded for the test
            out["error"] = str(error)
        out["updates"] = seen
    elif name in ("batch_end", "batch_end_raises"):
        # FEAT-154: every rank hears each batch's record, identical on every rank; with the
        # raising variant, the writer's error in the hook reaches every rank.
        batches: list[tuple[int, int, float]] = []

        class Recording(Callback):
            distributed = "all"  # rank behaviour under DDP (FEAT-030)

            def on_batch_end(self, ctx, batch_idx, record) -> None:
                batches.append((ctx.epoch, batch_idx, record.loss))

        class RefusesAtBatchTwo(Callback):
            distributed = "writer"  # rank behaviour under DDP (FEAT-030)

            def on_batch_end(self, ctx, batch_idx, record) -> None:
                if batch_idx == 2:
                    raise RuntimeError("writer refuses batch 2")  # recorded for the test

        callbacks = [Recording()] + ([RefusesAtBatchTwo()] if name == "batch_end_raises" else [])
        m = model()
        try:
            run = m.train(
                params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3)),
                distributed=nnx_dist.DDP(),
                callbacks=callbacks,
            )
            out.update(summary(run))
        except RuntimeError as error:  # recorded for the test
            out["error"] = str(error)
        out["batches"] = batches
    elif name == "local_equivalent":
        # world 1 under torchrun vs. the local path on the same partition
        m = model()
        run = m.train(
            params=params(
                nnx_dist.train_loader(train_set(), batch_size=2, seed=3),
                nnx_dist.validation_loader(val_set(), batch_size=2),
            ),
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
    elif name == "nonfinite":
        data = Rows(8, seed=1, nan=(5,))  # one rank's batch holds a NaN row
        try:
            model().train(
                params=params(nnx_dist.train_loader(data, batch_size=2, shuffle=False), accumulate=1),
                distributed=nnx_dist.DDP(),
            )
            out["error"] = None
        except BaseException as error:  # recorded for the test
            out["error"] = type(error).__name__
            out["message"] = str(error)
        # #478: the failed fit's DDP wrapper is dropped on every rank, even the
        # one whose error (and its traceback) is still alive here.
        out["live_ddp"] = _live_ddp()
    elif name == "release_on_failure":
        # #539: a fit that fails before the loop (a refused reservation, a
        # peer's failed wrapper build, NNRun or the compile session) or inside
        # DDP's forward drops the wrapper before the error reaches the caller.
        # Each handler counts the live wrappers, then calls shutdown(), whose
        # destroy_process_group is spied on (and skipped, so the group lives on).
        import nnx.nn.nn_model as nn_model_module

        def fit(salt: str, **kwargs):
            input_dim = kwargs.pop("input_dim", FEATURES)
            loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
            return model(input_dim).train(
                params=params(loader, n_epochs=1, **kwargs), salt=salt, distributed=nnx_dist.DDP()
            )

        def failing(what: str):
            def fail(*args, **kwargs):
                raise RuntimeError(f"{what} failed (injected on rank {rank})")

            return fail

        fit("rerun", overwrite_existing=False)  # a finished run, re-run below
        cases = {
            "reservation": ({}, dict(salt="rerun", overwrite_existing=False)),
            "build": ({"Reducer": (torch.distributed, failing("Reducer"))} if rank == 1 else {}, dict(salt="build")),
            "nnrun": ({"NNRun": (nn_model_module, failing("NNRun"))}, dict(salt="nnrun")),
            "compiling": ({"_compiling": (nn_model_module, failing("_compiling"))}, dict(salt="compiling")),
            "forward": ({}, dict(salt="forward", input_dim=FEATURES + 1)),  # the rows have FEATURES columns
        }
        out["cases"] = {}
        for label, (patches, kwargs) in cases.items():
            originals = {attr: getattr(owner, attr) for attr, (owner, _) in patches.items()}
            for attr, (owner, replacement) in patches.items():
                setattr(owner, attr, replacement)
            case: dict = {"error": None}
            try:
                fit(kwargs.pop("salt"), **kwargs)
            except BaseException as error:  # recorded for the test
                case["error"] = f"{type(error).__name__}: {error}"
                case["live_ddp"] = _live_ddp()
                case["net_forward_locals"] = _net_forward_locals(error)
                case["live_ddp_at_destroy"] = _shutdown_count()
            finally:
                for attr, (owner, _) in patches.items():
                    setattr(owner, attr, originals[attr])
            out["cases"][label] = case
    elif name == "unscorable":
        # A task-free MSE model: one rank's batch holds a fractional target (unscorable as a class).
        from torch.utils.data import TensorDataset

        targets = torch.tensor([[0.0], [1.0], [1.0], [0.5]])
        data = TensorDataset(torch.randn(4, FEATURES, generator=torch.Generator().manual_seed(3)), targets)
        torch.manual_seed(0)
        regression = NNModel(
            net_params=NNParams(
                input_dim=FEATURES, output_dim=1, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=_device(), loss=Losses.MEAN_SQUARED_ERROR),
        )
        try:
            regression.train(
                params=params(nnx_dist.train_loader(data, batch_size=2, shuffle=False), accumulate=1),
                distributed=nnx_dist.DDP(),
            )
            out["error"] = None
        except BaseException as error:  # recorded for the test
            out["error"] = type(error).__name__
            out["message"] = str(error)
    elif name == "unscorable_validation":
        # #565: a task-free MSE model's continuous targets, in training (every
        # rank's batch) and in validation; distributed= refuses custom steps,
        # so each refusal names only the task declaration, which trains.
        from torch.utils.data import TensorDataset

        generator = torch.Generator().manual_seed(3)
        X = torch.randn(8, FEATURES, generator=generator)
        classes = TensorDataset(X, torch.randint(0, 2, (8, 1), generator=generator).float())  # scorable as classes
        continuous = TensorDataset(X, torch.rand(8, 1, generator=generator))

        def mse_model(task=None) -> NNModel:
            torch.manual_seed(0)
            return NNModel(
                net_params=NNParams(
                    input_dim=FEATURES, output_dim=1, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
                ),
                params=NNModelParams(net=Nets.FEED_FWD, device=_device(), loss=Losses.MEAN_SQUARED_ERROR, task=task),
            )

        def fit(salt: str, train, val=None, task=None) -> None:
            validation = None if val is None else nnx_dist.validation_loader(val, batch_size=2)
            mse_model(task).train(
                params=params(nnx_dist.train_loader(train, batch_size=2, shuffle=False), validation, n_epochs=1),
                salt=salt,
                distributed=nnx_dist.DDP(),
            )

        out["messages"] = {}
        for label, run in {
            "train": lambda: fit("train", continuous),
            "validation": lambda: fit("validation", classes, continuous),
            "task": lambda: fit("task", continuous, continuous, TaskSpec.regression(1)),
        }.items():
            try:
                run()
                out["messages"][label] = None
            except ValueError as error:
                out["messages"][label] = str(error)
    elif name == "preflight":
        out["errors"] = {}
        attempts = {
            "undeclared_callback": dict(callbacks=[Undeclared()]),
            "borrowed_tensorboard": dict(tensorboard=True),
            "plain_loader": dict(plain=True),
            "partition_mismatch": dict(mismatch=True),
            "writer_component": dict(callbacks=[WriterComponent()]),
            "writer_only_component": dict(callbacks=[nnx_dist.writer_only(WriterComponent)]),
            "topology_callback": dict(callbacks=[TopologyChanging()]),
            "writer_only_topology_callback": dict(callbacks=[nnx_dist.writer_only(TopologyChanging)]),
            "batchnorm": dict(batchnorm=True),
            "compile": dict(train_kwargs=dict(compile=CompileSpec(backend="aot_eager"))),
            "history_journal": dict(train_kwargs=dict(history=HistoryJournal(retention=3, chunk_size=2))),
        }
        for label, options in attempts.items():
            if options.get("tensorboard"):
                try:
                    options = dict(callbacks=[TensorBoardCallback(log_dir=f"tb-borrowed-{rank}")])
                except ImportError:  # the tensorboard extra is not installed here
                    out["errors"][label] = "unavailable"
                    continue
            if options.get("plain"):
                loader = [(torch.randn(2, FEATURES), torch.randint(0, CLASSES, (2,)))]
            elif options.get("mismatch"):
                loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3 + rank)  # rank-specific seed
            else:
                loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
            try:
                built = batchnorm_model() if options.get("batchnorm") else model()
                built.train(
                    params=params(loader),
                    callbacks=options.get("callbacks"),
                    distributed=nnx_dist.DDP(),
                    **options.get("train_kwargs", {}),
                )
                out["errors"][label] = None
            except BaseException as error:
                out["errors"][label] = f"{type(error).__name__}: {error}"
        out["runs_after_preflight"] = (
            sorted(n for n in os.listdir("runs") if not n.startswith(".")) if os.path.isdir("runs") else []
        )
    elif name == "shutdown":
        # FEAT-042: leave together; a second call is a no-op.
        nnx_dist.shutdown(timeout_seconds=30)
        out["initialized_after"] = torch.distributed.is_initialized()
        nnx_dist.shutdown(timeout_seconds=30)
        out["second_call"] = "no-op"
    elif name == "shutdown_missing":
        # FEAT-042: rank 1 never reaches the teardown; rank 0's shutdown is bounded.
        import time

        pids = [None] * world_size
        torch.distributed.all_gather_object(pids, os.getpid())
        if rank == 0:
            start = time.monotonic()
            try:
                nnx_dist.shutdown(timeout_seconds=3)
                out["error"] = None
            except BaseException as error:  # recorded for the test
                out["error"] = f"{type(error).__name__}: {error}"
            out["seconds"] = time.monotonic() - start
            out["initialized_after"] = torch.distributed.is_initialized()
            out["teardown_done"] = True  # the group is left for process exit
        else:
            # Arrives after rank 0's wait timed out and rank 0 has raised. Up
            # to torch 2.13 rank 0's process then waits at exit with its
            # barrier queued, and this barrier completes against it; from
            # torch 2.14 it exits at once, so this rank's wait is bounded too.
            time.sleep(6)
            try:
                os.kill(pids[0], 0)
                out["peer_waiting_at_exit"] = True
            except ProcessLookupError:
                out["peer_waiting_at_exit"] = False
            start = time.monotonic()
            try:
                nnx_dist.shutdown(timeout_seconds=3)
                out["error"] = None
            except BaseException as error:  # recorded for the test
                out["error"] = f"{type(error).__name__}: {error}"
            out["seconds"] = time.monotonic() - start
            out["initialized_after"] = torch.distributed.is_initialized()
            out["teardown_done"] = True  # left for process exit when the wait failed

    elif name == "rank_fails_mid_fit":
        # Rank 1's first fetch fails (NNX_DDP_FAILURE=fetch), or first stalls
        # past the group's timeout, so rank 0's first step times out (=stall).
        # Each rank catches its error and returns without shutdown(), as a
        # user program does when train() raises: the group is left for exit.
        failure = os.environ.get("NNX_DDP_FAILURE", "fetch")
        data = train_set()
        if rank == 1:
            data = UnreadableRows(11, seed=1) if failure == "fetch" else StallingRows(11, seed=1)
        try:
            model().train(params=params(nnx_dist.train_loader(data, batch_size=2, seed=3)), distributed=nnx_dist.DDP())
            out["error"] = None
        except BaseException as error:  # recorded for the test
            out["error"] = f"{type(error).__name__}: {error}"
        out["teardown_done"] = True  # the group is left for process exit

    elif name == "single_process_entries":
        # FIX-028: the single-process entry points refuse a multi-rank group
        # before any study, factory call or run; one rank behaves as before.
        from nnx.plans import ExperimentPlan
        from nnx.search import FloatParam, SearchBudget, SearchSpace, search

        built = []

        def train_factory():
            built.append(rank)
            return torch.utils.data.DataLoader(train_set(), batch_size=4)

        plan = (
            ExperimentPlan()
            .with_net(
                NNParams(
                    input_dim=FEATURES,
                    output_dim=CLASSES,
                    hidden_dims=[6],
                    dropout_prob=0.0,
                    activation=Activations.RELU,
                )
            )
            .with_model(NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
            .with_train(
                NNTrainParams(
                    n_epochs=1,
                    optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
                    monitor=MonitorSpec("loss"),
                )
            )
            .with_data(train_factory, val=lambda: torch.utils.data.DataLoader(val_set(), batch_size=4), identity="rows")
            .with_seed(3)
        )
        out["errors"] = {}
        try:
            out["fit_run"] = plan.fit().run.id
            out["errors"]["fit"] = None
        except BaseException as error:
            out["errors"]["fit"] = f"{type(error).__name__}: {error}"
        try:
            result = search(
                plan,
                SearchSpace(FloatParam(name="lr", low=1e-3, high=1e-1, log=True)),
                apply=lambda base, chosen: base.with_optim(NNOptimParams.builder().sgd(max_lr=chosen["lr"]).build()),
                monitor=MonitorSpec("loss"),
                budget=SearchBudget(trials=1),
                study_name="entries",
                storage="sqlite:///study.db",
            )
            out["search_states"] = [outcome.state for outcome in result.outcomes]
            out["errors"]["search"] = None
        except BaseException as error:
            out["errors"]["search"] = f"{type(error).__name__}: {error}"
        try:
            from nnx import NNParamGroupSpec, Optims
            from nnx.objectives import supervised_objective
            from nnx.trainer import NNTrainerParams, Trainer

            group = NNParamGroupSpec(name_pattern="*", lr=0.1)
            optim = NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0, param_groups=[group])
            trainer_params = NNTrainerParams(
                n_epochs=1,
                data_id="trainer-entry",
                train_loader=torch.utils.data.DataLoader(train_set(), batch_size=4),
                optims={"all": optim},
            )
            out["trainer_run"] = Trainer(model()).train(trainer_params, objective=supervised_objective()).id
            out["errors"]["trainer"] = None
        except BaseException as error:
            out["errors"]["trainer"] = f"{type(error).__name__}: {error}"
        try:
            plain = model().train(
                params(torch.utils.data.DataLoader(train_set(), batch_size=4), None, n_epochs=1, data_id="plain")
            )
            out["plain_run"] = plain.id
            out["errors"]["plain"] = None
        except BaseException as error:
            out["errors"]["plain"] = f"{type(error).__name__}: {error}"
        out["factory_calls"] = len(built)
        out["study_written"] = os.path.exists("study.db")
        out["runs"] = sorted(n for n in os.listdir("runs") if not n.startswith(".")) if os.path.isdir("runs") else []
    elif name == "all_ignored_rank":
        # rows 1 and 3 ignored, no shuffle: rank 1's first batch has no valid target
        m = model()
        data = Rows(8, seed=1, ignore=(1, 3))
        run = m.train(
            params=params(nnx_dist.train_loader(data, batch_size=2, shuffle=False), accumulate=1, n_epochs=1),
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
    elif name == "all_ignored_window":
        data = Rows(8, seed=1, ignore=(0, 1, 2, 3))  # the whole first global batch is ignored
        try:
            model().train(
                params=params(nnx_dist.train_loader(data, batch_size=2, shuffle=False), accumulate=1, n_epochs=1),
                distributed=nnx_dist.DDP(),
            )
            out["error"] = None
        except BaseException as error:
            out["error"] = type(error).__name__
            out["message"] = str(error)
    elif name == "sum_masked_windows":
        # #503: every SUM_LOSSES x SUM_MASK_CASES fit, monitored on the train loss.
        out["cases"] = {}
        for loss in SUM_LOSSES:
            for case, (_, masked) in SUM_MASK_CASES.items():
                m = sum_task_model(loss)
                loader = nnx_dist.train_loader(sum_task_rows(loss, masked), batch_size=2, shuffle=False)
                with CountedSteps() as steps:
                    run = m.train(params=sum_task_params(loader, loss, case), distributed=nnx_dist.DDP())
                result = sum_task_summary(run, steps.count)
                result["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
                out["cases"][loss, case] = result
    elif name == "stock_forward_masked_rank":
        # #512: one unmasked and one masked rank batch, one update each.
        out["cases"] = {}
        for loss, loss_cls in STOCK_FORWARD_LOSSES.items():
            m = stock_forward_model(loss_cls())
            loader = nnx_dist.train_loader(stock_forward_rows(), batch_size=4, shuffle=False)
            run = m.train(
                params=params(loader, accumulate=1, n_epochs=1, data_id=f"stock-forward-{loss}"),
                distributed=nnx_dist.DDP(),
            )
            out["cases"][loss] = {
                "train_loss": [idp.train_edp.loss for idp in run.idps],
                "state": {k: v.clone() for k, v in m.net.state_dict().items()},
            }
    elif name == "writer_callback_fails":
        import time

        started = time.monotonic()
        try:
            model().train(
                params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3)),
                callbacks=[FailingWriterCallback()],
                distributed=nnx_dist.DDP(),
            )
            out["error"] = None
        except BaseException as error:
            out["error"] = f"{type(error).__name__}: {error}"
        out["seconds"] = time.monotonic() - started
    elif name == "writer_hooks_fail":
        # #540: each failure happens on the writer only; every rank raises
        # within seconds, then every rank reaches shutdown()'s barrier.
        import time

        from nnx.provenance import ExperimentManifest

        out["cases"] = {}
        for hook in ("on_train_begin", "on_train_end", "listener", "attempt"):
            undo = unwritable_provenance() if hook == "attempt" and rank == 0 else (lambda: None)
            case: dict = {"error": None}
            started = time.monotonic()
            try:
                model().train(
                    params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3), n_epochs=1),
                    salt=hook,
                    callbacks=[] if hook == "attempt" else [FailingWriterHook(hook)],
                    provenance=ExperimentManifest(config={"case": hook}) if hook == "attempt" else None,
                    distributed=nnx_dist.DDP(),
                )
            except BaseException as error:  # recorded for the test
                case["error"] = f"{type(error).__name__}: {error}"
            finally:
                undo()
            case["seconds"] = time.monotonic() - started
            case["shutdown"] = _leave_together()
            out["cases"][hook] = case
    elif name in ("late_listener_fails", "late_listener_stops"):
        # #768: a listener registered after on_train_begin (in on_epoch_begin)
        # is agreed at the epoch's start, so its error and its stop are agreed too.
        import time

        mode = "fail" if name == "late_listener_fails" else "stop"
        started = time.monotonic()
        try:
            run = model().train(
                params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=3), n_epochs=2),
                callbacks=[LateListener(mode)],
                distributed=nnx_dist.DDP(),
            )
            out.update(summary(run))
            out["error"] = None
        except BaseException as error:  # recorded for the test
            out["error"] = f"{type(error).__name__}: {error}"
        out["seconds"] = time.monotonic() - started
        out["shutdown"] = _leave_together()
        out["teardown_done"] = True
    elif name == "steps_mismatch":
        loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
        if rank == 1:
            loader.batch_size = 1  # more batches on this rank (bypassing the agreed descriptor check)
            loader.descriptor = lambda: {**loader.partition.descriptor(), "batch_size": 2}  # type: ignore[method-assign]
        try:
            model().train(params=params(loader), distributed=nnx_dist.DDP())
            out["error"] = None
        except BaseException as error:
            out["error"] = type(error).__name__
            out["message"] = str(error)
    elif name == "largest_seed":
        # #544: seed + epoch overflowed torch's generator at epoch 1; a seed
        # beyond its range is refused before any run directory exists.
        try:
            nnx_dist.train_loader(train_set(), batch_size=2, seed=2**64)
            out["too_large"] = None
        except Exception as error:  # recorded for the test
            out["too_large"] = f"{type(error).__name__}: {error}"
        out["runs_after_refusal"] = (
            sorted(n for n in os.listdir("runs") if not n.startswith(".")) if os.path.isdir("runs") else []
        )
        run = model().train(
            params=params(nnx_dist.train_loader(train_set(), batch_size=2, seed=2**64 - 1), n_epochs=2),
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
    elif name == "empty_validation_rank":
        m = model()
        stopper = EarlyStopping(monitor=MonitorSpec("loss"), patience=0)
        run = m.train(
            params=params(
                nnx_dist.train_loader(train_set(), batch_size=2, seed=3),
                nnx_dist.validation_loader(val_set(1), batch_size=2),  # rank 1 has no validation rows
                n_epochs=5,
                monitor=MonitorSpec("loss"),
            ),
            callbacks=[stopper],
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
        out["validation_rows_here"] = len(nnx_dist.validation_loader(val_set(1), batch_size=2).ids())
    elif name == "writer":
        from nnx.nn.params.nn_run import NNRun

        calls = {"lease": 0, "checkpoint_save": 0, "run_save": 0, "factory": 0}
        lease, checkpoint_save, run_save = NNRun.writable_lease, NNCheckpoint.save, NNRun.save

        def counted(key, original):
            def wrapper(*args, **kwargs):
                calls[key] += 1
                return original(*args, **kwargs)

            return wrapper

        NNRun.writable_lease = counted("lease", lease)  # type: ignore[method-assign]
        NNCheckpoint.save = counted("checkpoint_save", checkpoint_save)  # type: ignore[method-assign]
        NNRun.save = counted("run_save", run_save)  # type: ignore[method-assign]

        def tensorboard():
            calls["factory"] += 1
            return EventLog("tb-writer")

        from nnx.provenance import ExperimentManifest

        m = model()
        writer_params = params(
            nnx_dist.train_loader(train_set(), batch_size=2, seed=3),
            nnx_dist.validation_loader(val_set(), batch_size=2),
        )
        run = m.train(
            params=writer_params,
            provenance=ExperimentManifest.for_model(m, train=writer_params),
            callbacks=[
                ModelCheckpoint(epochs=[0], tag="custom"),
                nnx_dist.writer_only(tensorboard),
                EarlyStopping(monitor="val_edp.loss", patience=10),
            ],
            distributed=nnx_dist.DDP(),
        )
        NNRun.writable_lease, NNCheckpoint.save, NNRun.save = lease, checkpoint_save, run_save  # type: ignore[method-assign]
        out.update(summary(run))
        out["calls"] = calls
        out["provenance"] = (
            None if run.provenance is None else (run.provenance.fingerprint, run.provenance.attempt.attempt_id)
        )
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
        out["last"] = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)["distributed"]
        out["last_keys"] = sorted(NNCheckpoint.load(run.id, Checkpoints.LAST).net_state)
        out["exported"] = False
        if rank == 0:
            try:  # Hub and ONNX export need the hub / onnx extras
                m.save_pretrained("hub")
                m.to_onnx("net.onnx", torch.randn(2, FEATURES))
                out["exported"] = True
            except ImportError:
                pass
    elif name in ("resume_planned_first", "resume_planned_second"):
        # #394: a planned resume under DDP continues the plan of 2 epochs.
        class StopAfterFirst(Callback):
            distributed = "all"

            def on_epoch_end(self, ctx):
                if ctx.epoch == 0:
                    ctx.should_stop = True

        loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
        m = model()
        if name == "resume_planned_first":
            run = m.train(
                params=params(loader, n_epochs=2, data_id="planned"),
                callbacks=[StopAfterFirst()],
                distributed=nnx_dist.DDP(),
            )
            if rank == 0:
                with open("planned_run_id.txt", "w", encoding="utf-8") as handle:
                    handle.write(run.id)
        else:
            first_id = open("planned_run_id.txt", encoding="utf-8").read().strip()
            run = m.train(
                params=params(
                    loader,
                    n_epochs=2,
                    data_id="planned",
                    resume_from_run_id=first_id,
                    resume_mode="stateful",
                    resume_epochs="planned",
                ),
                distributed=nnx_dist.DDP(),
            )
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
        out["rng_after"] = torch.get_rng_state()
    elif name in (
        "resume_full",
        "resume_first",
        "resume_second",
        "resume_changed",
        "resume_corrupt",
        "resume_bad_id",
        "resume_hyperparameters",
        "resume_republished",
        "resume_republished_between_loads",
    ):
        loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
        m = model()
        import nnx.nn.params.nn_checkpoint as nn_checkpoint

        hashed: list[str] = []  # FEAT-046: the files this rank hashes to verify the resume point
        real_sha256 = nn_checkpoint.file_sha256

        def counting_sha256(path):
            hashed.append(path)
            return real_sha256(path)

        nn_checkpoint.file_sha256 = counting_sha256
        verified: list[str] = []  # the ranks' NNCheckpoint.verify calls
        real_verify = nn_checkpoint.NNCheckpoint.verify

        def counting_verify(*args, **kwargs):
            verified.append(str(kwargs.get("run", args[0] if args else None)))
            manifest = real_verify(*args, **kwargs)
            if name == "resume_republished":  # #537: LAST is published again before the ranks load it
                from _checkpoint_files import republish

                republish(verified[-1], Checkpoints.LAST)
            return manifest

        nn_checkpoint.NNCheckpoint.verify = staticmethod(counting_verify)
        if name == "resume_republished_between_loads":
            # #537: the writer loads LAST, then publishes it again before rank 1 loads it.
            real_load = nn_checkpoint.NNCheckpoint._load_resume_point

            def ordered_load(run, *args, **kwargs):
                if rank != 0:
                    torch.distributed.barrier()
                try:
                    return real_load(run, *args, **kwargs)
                finally:
                    if rank == 0:
                        from _checkpoint_files import republish

                        republish(run, Checkpoints.LAST)
                        torch.distributed.barrier()

            nn_checkpoint.NNCheckpoint._load_resume_point = staticmethod(ordered_load)
        if name == "resume_full":
            run = m.train(params=params(loader, n_epochs=2, data_id="full"), distributed=nnx_dist.DDP())
        elif name == "resume_first":
            run = m.train(params=params(loader, n_epochs=1, data_id="split"), distributed=nnx_dist.DDP())
        else:
            if name == "resume_bad_id":
                first_id = "../outside"  # refused by the run-id check, on every rank alike
            else:
                first_id = open("first_run_id.txt", encoding="utf-8").read().strip()
            if name == "resume_changed":
                loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=4)  # a different partition
            if name == "resume_corrupt":  # the writer flips a byte of LAST's training state, then all resume
                if rank == 0:
                    checkpoint_path = nn_checkpoint._checkpoint_path(first_id, Checkpoints.LAST)
                    point = nn_checkpoint.NNCheckpoint.resume_point(first_id, Checkpoints.LAST)
                    (state,) = [name for name in point["files"] if name != os.path.basename(checkpoint_path)]
                    with open(os.path.join(os.path.dirname(checkpoint_path), state), "r+b") as handle:
                        handle.seek(-1, os.SEEK_END)
                        last = handle.read(1)
                        handle.seek(-1, os.SEEK_END)
                        handle.write(bytes([last[0] ^ 0xFF]))
                torch.distributed.barrier()
            # #502: a changed lr / weight_decay / momentum is refused on every rank.
            changed = name == "resume_hyperparameters"
            configured = replace(sgd_optim(), max_lr=1e-4, weight_decay=0.1, momentum=0.0) if changed else None
            republished = name in ("resume_republished", "resume_republished_between_loads")
            mode = {"resume_mode": "weights_only"} if republished else {}
            before = {k: v.clone() for k, v in m.net.state_dict().items()}
            rng_before = torch.get_rng_state()
            try:
                run = m.train(
                    params=params(
                        loader, n_epochs=1, data_id="split", resume_from_run_id=first_id, optim=configured, **mode
                    ),
                    distributed=nnx_dist.DDP(),
                )
            except BaseException as error:
                out["error"] = f"{type(error).__name__}: {error}"
                out["unchanged"] = all(torch.equal(before[k], v) for k, v in m.net.state_dict().items())
                out["rng_unchanged"] = torch.equal(rng_before, torch.get_rng_state())
                out["hashed"], out["verified"] = len(hashed), len(verified)
                return out
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
        out["attempt_token"] = run.resume_status.attempt_token  # #553
        out["source_attempt_token"] = run.resume_status.source_attempt_token
        if name == "resume_first" and rank == 0:
            with open("first_run_id.txt", "w", encoding="utf-8") as handle:
                handle.write(run.id)
        out["rng_after"] = torch.get_rng_state()
        out["hashed"], out["verified"] = len(hashed), len(verified)
    elif name in ("train_end_draw_full", "train_end_draw_first", "train_end_draw_second"):
        # #538: with an on_train_end draw on every rank, 1 epoch + a resume of
        # 1 equals 2 straight (dropout makes the weights depend on the RNG).
        loader = nnx_dist.train_loader(train_set(), batch_size=2, seed=3)
        m, draw = dropout_model(), TrainEndDraw()
        resume = {}
        if name == "train_end_draw_second":
            first_id = open("draw_first_run_id.txt", encoding="utf-8").read().strip()
            resume = dict(resume_from_run_id=first_id, resume_mode="stateful")
        run = m.train(
            params=params(
                loader,
                n_epochs=2 if name == "train_end_draw_full" else 1,
                data_id="draw-full" if name == "train_end_draw_full" else "draw-split",
                **resume,
            ),
            callbacks=[draw],
            distributed=nnx_dist.DDP(),
        )
        out.update(summary(run))
        out["state"] = {k: v.clone() for k, v in m.net.state_dict().items()}
        out["rng_before"] = draw.rng_before
        state = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
        out["rng_by_rank"] = [entry["torch"] for entry in state["distributed"]["rng_by_rank"]]
        torch.distributed.barrier()  # every rank has read LAST before the writer names the run
        if name == "train_end_draw_first" and rank == 0:
            with open("draw_first_run_id.txt", "w", encoding="utf-8") as handle:
                handle.write(run.id)
    elif name in ("resume_steps_mismatch", "resume_unreadable_rank", "resume_writer_begin_fails"):
        # #507: a resume that fails on every rank before its first committed
        # update hands each rank's model and RNG back: the step-count refusal
        # (rank 1 has more batches, past the descriptor check), or rank 1's
        # first fetch failing while rank 0 waits in its first step until rank
        # 1 has left (or the process group's short timeout expires). #540: or
        # a writer-only on_train_begin failing, agreed on every rank.
        import time

        first_id = open("first_run_id.txt", encoding="utf-8").read().strip()
        data = UnreadableRows(11, seed=1) if name == "resume_unreadable_rank" and rank == 1 else train_set()
        loader = nnx_dist.train_loader(data, batch_size=2, seed=3)
        if name == "resume_steps_mismatch" and rank == 1:
            loader.batch_size = 1
            loader.descriptor = lambda: {**loader.partition.descriptor(), "batch_size": 2}  # type: ignore[method-assign]
        import random

        import numpy as np

        m = model()
        before = {k: v.clone() for k, v in m.net.state_dict().items()}
        random.seed(777 + rank)
        np.random.seed(777 + rank)
        torch.manual_seed(777 + rank)
        python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        started = time.monotonic()
        try:
            m.train(
                params=params(
                    loader, n_epochs=1, data_id="resumed", resume_from_run_id=first_id, resume_mode="stateful"
                ),
                callbacks=[FailingWriterHook("on_train_begin")] if name == "resume_writer_begin_fails" else None,
                distributed=nnx_dist.DDP(),
            )
            out["error"] = None
        except BaseException as error:
            out["error"] = f"{type(error).__name__}: {error}"
        out["seconds"] = time.monotonic() - started
        out["unchanged"] = all(torch.equal(before[k], v) for k, v in m.net.state_dict().items())
        out["python_rng_unchanged"] = random.getstate() == python_rng
        numpy_now = np.random.get_state()
        out["numpy_rng_unchanged"] = numpy_now[0] == numpy_rng[0] and all(
            np.array_equal(now, then) for now, then in zip(numpy_now[1:], numpy_rng[1:], strict=True)
        )
        out["rng_unchanged"] = torch.equal(torch.get_rng_state(), torch_rng)
        if name == "resume_unreadable_rank":
            out["teardown_done"] = True  # the timed-out group is left for process exit (NNx's exit hook)
        if name == "resume_writer_begin_fails":
            out["shutdown"] = _leave_together()
    elif name == "collectives":
        # #576: the collectives per default training step, and the window
        # weight each committed update scales the gradients by (world / W).
        import nnx.nn.nn_model as nn_model_module

        out["cases"] = {}
        scale = nn_model_module._scale_gradients
        for label, (task, accumulate) in COLLECTIVE_FITS.items():
            scales: list[float] = []

            def recorded(net, factor, scales=scales):
                scales.append(factor)
                return scale(net, factor)

            m, fit_params = collective_fit(task, accumulate)
            nn_model_module._scale_gradients = recorded
            try:
                with CountedCollectives() as counted:
                    run = m.train(params=fit_params, distributed=nnx_dist.DDP())
            finally:
                nn_model_module._scale_gradients = scale
            steps = len(run.idps)  # one record per training step
            out["cases"][label] = {
                "per_step": {name: count / steps for name, count in counted.counts.items()},
                "scales": scales,
                "state": {k: v.clone() for k, v in m.net.state_dict().items()},
            }
    elif name == "counted_records":
        # FEAT-206: the counted records gather against the outputs gather it
        # replaces (forced by a _counted_records that refuses every step): each
        # run's per-step records, and whether each gathered object holds a tensor.
        import nnx.nn.nn_model as nn_model_module

        out["cases"] = {}
        shipped = nn_model_module._counted_records
        for label, (task, accumulate) in COLLECTIVE_FITS.items():
            case: dict = {}
            for variant in ("counted", "forced"):
                m, fit_params = collective_fit(task, accumulate)
                fit_params = replace(fit_params, data_id=f"counted-records-{variant}-{label}")
                nn_model_module._counted_records = shipped if variant == "counted" else _no_counts
                try:
                    with GatheredTensors() as gathered:
                        run = m.train(params=fit_params, distributed=nnx_dist.DDP())
                finally:
                    nn_model_module._counted_records = shipped
                case[variant] = {"records": _step_records(run), "holds_tensor": gathered.holds}
            out["cases"][label] = case
    elif name == "verdict_order":
        # #576: the step agreements on a non-finite loss and an unscorable
        # target, each rank's error type and message.
        out["cases"] = {}
        for label, (task, rows) in VERDICT_CASES.items():
            torch.manual_seed(0)
            regression = NNModel(
                net_params=NNParams(
                    input_dim=FEATURES, output_dim=1, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU
                ),
                params=NNModelParams(
                    net=Nets.FEED_FWD,
                    device=_device(),
                    loss=Losses.MEAN_SQUARED_ERROR,
                    task=TaskSpec.regression(1) if task else None,
                ),
            )
            loader = nnx_dist.train_loader(verdict_rows(**rows), batch_size=2, shuffle=False)
            try:
                regression.train(
                    params=params(loader, accumulate=1, n_epochs=1, data_id=f"verdict-{label}"),
                    distributed=nnx_dist.DDP(),
                )
                out["cases"][label] = None
            except BaseException as error:  # recorded for the test
                out["cases"][label] = (type(error).__name__, str(error))
    elif name == "parked":
        # #478: rank 1 parks while rank 0 waits at a barrier, so the scenario
        # hangs; its faulthandler dump must name where rank 1 is.
        if rank == 1:
            _parked_for_diagnostics()
        torch.distributed.barrier()
    else:
        raise SystemExit(f"unknown scenario {name}")
    return out


def _live_ddp() -> int:
    """The DDP wrappers in ``gc.get_objects()``, garbage included (#478)."""
    from torch.nn.parallel import DistributedDataParallel

    return sum(isinstance(item, DistributedDataParallel) for item in gc.get_objects())


def _net_forward_locals(error: BaseException) -> list[list[str]]:
    """The local names of each net ``forward`` frame in ``error``'s
    traceback (DDP's own frames excluded): #539 clears DDP's frames only."""
    from torch.nn.parallel import DistributedDataParallel

    names = []
    tb = error.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        owner = frame.f_locals.get("self")
        if frame.f_code.co_name == "forward" and isinstance(owner, torch.nn.Module):
            if not isinstance(owner, DistributedDataParallel):
                names.append(sorted(frame.f_locals))
        tb = tb.tb_next
    return names


def _shutdown_count() -> list[int]:
    """``nnx.distributed.shutdown()`` with ``destroy_process_group`` spied on:
    the live DDP wrappers it reaches the destroy with (#539). The destroy is
    skipped, so the group stays up for the next case."""
    seen: list[int] = []
    destroy = torch.distributed.destroy_process_group
    torch.distributed.destroy_process_group = lambda *args, **kwargs: seen.append(_live_ddp())
    try:
        nnx_dist.shutdown(timeout_seconds=30)
    finally:
        torch.distributed.destroy_process_group = destroy
    return seen


def _leave_together():
    """``nnx.distributed.shutdown()`` with ``destroy_process_group`` skipped,
    so the group stays up for the next case: None once every rank reached
    the teardown barrier (#540), else its error."""
    destroy = torch.distributed.destroy_process_group
    torch.distributed.destroy_process_group = lambda *args, **kwargs: None
    try:
        nnx_dist.shutdown(timeout_seconds=30)
        return None
    except RuntimeError as error:
        return f"{type(error).__name__}: {error}"
    finally:
        torch.distributed.destroy_process_group = destroy


def _parked_for_diagnostics() -> None:
    import time

    time.sleep(float(os.environ.get("NNX_DDP_PARK_SECONDS", "20")))


def _watch_for_hangs(out_dir: str) -> None:
    """#478: every thread's stack goes to ``faults-<pid>.txt`` in OUT_DIR when
    the rank aborts (SIGABRT, SIGSEGV, ...) and, once, after
    ``NNX_DDP_DUMP_AFTER`` seconds (default 200, before ``launch()``'s
    240 s timeout), so a failed or hung scenario says where each rank was.
    The watchdog stays armed through teardown and interpreter exit, where a
    rank can also hang."""
    faults = open(os.path.join(out_dir, f"faults-{os.getpid()}.txt"), "w", encoding="utf-8")  # noqa: SIM115
    faulthandler.enable(file=faults, all_threads=True)
    faulthandler.dump_traceback_later(float(os.environ.get("NNX_DDP_DUMP_AFTER", "200")), repeat=False, file=faults)


def _mark(phase: str) -> None:
    """A per-rank progress line on stderr (#478): a failed launch shows the
    last phase each rank reached."""
    print(f"[ddp-scenario pid={os.getpid()} rank={os.environ.get('RANK', '?')}] {phase}", file=sys.stderr, flush=True)


_WORLD: list = []  # a weak reference to the default group, once formed


def _record_exit_state(out_dir: str) -> None:
    """``exit-rank<r>.txt``: whether the process group was still initialized
    once the other exit hooks ran, and if not, whether anything still held
    it (a held group outlives ``destroy_process_group()``, worker threads
    and all). Registered before ``init_process_group()``, so it runs after
    any exit hook that NNx registers."""
    if torch.distributed.is_initialized():
        state = "initialized"
    else:
        gc.collect()
        state = "destroyed" if not _WORLD or _WORLD[0]() is None else "destroyed but held"
    with open(os.path.join(out_dir, f"exit-rank{os.environ.get('RANK', '?')}.txt"), "w", encoding="utf-8") as handle:
        handle.write(state)


def main() -> None:
    name, out_dir = sys.argv[1], sys.argv[2]
    os.chdir(out_dir)
    _watch_for_hangs(out_dir)
    atexit.register(_mark, "interpreter exiting")
    atexit.register(_record_exit_state, out_dir)
    rank, world_size = nnx_dist.init_process_group(timeout_seconds=float(os.environ.get("NNX_DDP_TIMEOUT", "60")))
    _WORLD.append(weakref.ref(torch.distributed.group.WORLD))
    _mark(f"joined the group: {name}")
    try:
        result = scenario(name, rank, world_size)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        pass
    torch.save(result, os.path.join(out_dir, f"rank{rank}.pt"))
    _mark("result saved")
    if not result.get("teardown_done"):
        nnx_dist.shutdown()  # leave together (a no-op when the scenario already did)
    _mark("left the group")


if __name__ == "__main__":
    main()
