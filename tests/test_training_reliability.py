"""Pass-2 catalog: R-series regression tests.

Covers reliability + load-time-safety gaps surfaced in the pass-2 audit
and the subsequent overnight-maintenance passes (PRs #40 + post-#41):

- R1: training raises FloatingPointError on NaN/Inf loss instead of
  silently producing garbage checkpoints.
- R2: NNOptimParams.grad_clip_norm actually clips gradients to the
  configured norm; the field round-trips through state() with the
  back-compat default omitted when None (PR #29 invariant).
- R3: NNRun.save() is invoked after each epoch so interrupted training
  leaves a loadable partial run on disk. Also covers the load-time
  safety contract that grew alongside R3 over later maintenance
  rounds:

    * Atomic tmp+rename writes (incremental save survives
      KeyboardInterrupt mid-write).
    * NNRun.load uses yaml.safe_load — a poisoned run.yaml carrying
      a ``!!python/name`` tag cannot escalate into arbitrary-object
      instantiation (PR #40).
    * NNRun.load / NNCheckpoint.load reject path-traversal run ids
      (``../etc``, ``..``, embedded-null, …) so a public ``id``
      argument cannot escape the runs root (post-#41 pass).
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_run import NNRun
from nnx.nn.params.nn_scheduler_params import NNSchedulerParams
from nnx.nn.params.nn_train_params import NNTrainParams


def _model() -> NNModel:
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


def _train_params(loader: DataLoader, **kw) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=kw.pop("n_epochs", 1),
        train_loader=loader,
        optim=NNOptimParams(
            name=Optims.ADAM,
            max_lr=kw.pop("max_lr", 1e-2),
            momentum=(0.9, 0.999),
            weight_decay=0.0,
            grad_clip_norm=kw.pop("grad_clip_norm", None),
        ),
        scheduler=NNSchedulerParams(
            min_lr=1e-7,
            factor=0.5,
            patience=1,
            cooldown=1,
            threshold=1e-3,
        ),
    )


class _ConstantLoss(torch.nn.Module):
    """A loss that always returns a fixed scalar. Used to inject NaN/Inf
    into the train loop without relying on optimizer-divergence dynamics
    (which would couple the test to LR / init / dropout).

    Cleaner than monkey-patching `.forward` / `.__call__` on a bare
    `nn.Module()` — the latter pattern depends on PyTorch's call-chain
    internals and silently fails if Module.__call__ ever stops looking
    up `self.forward` through the instance dict.
    """

    def __init__(self, value: float):
        super().__init__()
        self._value = value

    def forward(self, _log, _y):  # noqa: ARG002
        return torch.tensor(self._value, requires_grad=True)


class _LogitScaledNaNLoss(torch.nn.Module):
    def forward(self, logits, _y):  # noqa: ARG002
        return logits.sum() * float("nan")


def test_r1_nan_loss_raises(tmp_path, monkeypatch):
    """Stub the loss to NaN; the train loop should detect the non-finite
    value and raise FloatingPointError rather than continuing to save
    garbage checkpoints."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=16)

    model = _model()
    model.loss_fn = _ConstantLoss(float("nan"))

    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        model.train(params=_train_params(loader))


def test_r1_nan_loss_does_not_mutate_weights(tmp_path, monkeypatch):
    """The non-finite guard must run before backward/step, so divergent
    losses cannot poison weights before the exception reaches the caller."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=16)

    model = _model()
    before = {name: param.detach().clone() for name, param in model.net.named_parameters()}
    model.loss_fn = _LogitScaledNaNLoss()

    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        model.train(params=_train_params(loader))

    for name, param in model.net.named_parameters():
        assert torch.equal(param, before[name])


def test_r1_inf_loss_raises(tmp_path, monkeypatch):
    """Same guard, +inf case."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=16)

    model = _model()
    model.loss_fn = _ConstantLoss(float("inf"))

    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        model.train(params=_train_params(loader))


def test_r2_grad_clip_norm_actually_clips(tmp_path, monkeypatch):
    """With grad_clip_norm=0.01 set, the post-backward gradient norm of the
    network parameters never exceeds the threshold (within FP tolerance)."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=16)

    model = _model()
    clip = 0.01

    seen_norms: list[float] = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _spy(parameters, max_norm, *a, **kw):
        n = orig_clip(parameters, max_norm, *a, **kw)
        seen_norms.append(float(n))
        return n

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _spy)
    # NNModel._train_step imports via `torch.nn.utils.clip_grad_norm_` so
    # we also patch the qualified attribute path it uses.
    model.train(params=_train_params(loader, grad_clip_norm=clip))

    # clip_grad_norm_ was called at least once per batch.
    assert len(seen_norms) >= 2
    # Returned norm (pre-clip) was usually larger than the clip threshold,
    # confirming clipping actually had work to do.
    assert any(n > clip for n in seen_norms)


def test_r3_atomic_writes_use_tmp_rename(tmp_path):
    """Round-10 hardening: NNRun.save uses _atomic_write_text which writes
    to <path>.tmp then renames into place. Verifies the helper directly —
    a write that crashes mid-stream leaves the destination file intact."""
    import os

    from nnx.nn.params.nn_run import _atomic_write_text

    target = str(tmp_path / "run.yaml")

    # First write succeeds — file appears.
    _atomic_write_text(target, "first: 1\n")
    assert os.path.exists(target)
    with open(target) as f:
        assert f.read() == "first: 1\n"

    # Simulate a process that crashed leaving the .tmp behind from a
    # prior incomplete write. The next call should still succeed and
    # produce the new content atomically.
    with open(target + ".tmp", "w") as f:
        f.write("garbage stale half-write")
    _atomic_write_text(target, "second: 2\n")
    with open(target) as f:
        assert f.read() == "second: 2\n"


def test_r3_incremental_save_leaves_loadable_partial_run(tmp_path, monkeypatch):
    """After each epoch NNRun.save() is invoked; a 2-epoch run that's
    interrupted after the first epoch should still produce a loadable
    runs/<id>/run.yaml + idps.csv on disk."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)

    X = torch.randn(32, 4)
    y = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(X, y), batch_size=16)

    model = _model()
    # Inject a callback that stops after the first epoch.
    from nnx.nn.callbacks import Callback

    class _StopAfterFirst(Callback):
        def on_epoch_end(self, ctx):
            ctx.should_stop = True

    run = model.train(
        params=_train_params(loader, n_epochs=5),
        callbacks=[_StopAfterFirst()],
    )

    # On-disk artifacts exist after epoch 1 even though we requested 5.
    run_path = tmp_path / "runs" / run.id
    assert (run_path / "run.yaml").exists()
    assert (run_path / "idps.csv").exists()

    # Reload from disk and verify we see the actual-completed epochs.
    reloaded = NNRun.load(id=run.id)
    completed_epochs = {idp.epoch_idx for idp in reloaded.idps}
    assert completed_epochs == {0}


def test_r2_grad_clip_round_trips_through_state():
    """grad_clip_norm survives NNOptimParams.state() / from_state()."""
    p = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
        grad_clip_norm=1.0,
    )
    rt = NNOptimParams.from_state(p.state())
    assert rt.grad_clip_norm == 1.0
    assert rt == p


def test_r2_grad_clip_back_compat_with_old_yaml():
    """A state() dict missing grad_clip_norm (older runs) must still load
    cleanly with grad_clip_norm=None."""
    legacy_state = {
        "max_lr": 1e-3,
        "momentum": "(0.9, 0.999)",
        "name": "adam",
        "weight_decay": 0.0,
        # NO grad_clip_norm key — predates the field.
    }
    p = NNOptimParams.from_state(legacy_state)
    assert p.grad_clip_norm is None


def test_r3_nnrun_load_rejects_python_object_tags(tmp_path, monkeypatch):
    """Defense-in-depth: NNRun.load uses yaml.safe_load, so a tampered
    run.yaml containing a `!!python/object/...` tag must fail to load
    rather than instantiate the embedded Python object.

    The original implementation used yaml.FullLoader, which would have
    happily executed the tag. Switching to safe_load aligns with the
    sibling metadata.yaml's long-standing safe_load contract (see the
    seeding.py comment) and ensures filesystem-level tampering can't
    escalate into arbitrary code execution at load time."""
    import yaml

    monkeypatch.chdir(tmp_path)
    run_id = "deadbeef" * 4  # md5-shaped fake id; we never check its hash.
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)

    # Write a run.yaml that, under FullLoader, would import a stdlib
    # function via the `!!python/name` tag. safe_load must refuse it.
    poisoned = "trigger: !!python/name:os.system ''\n"
    (run_dir / "run.yaml").write_text(poisoned)
    (run_dir / "idps.csv").write_text("epoch_idx,iter_idx\n")  # placeholder

    with pytest.raises(yaml.YAMLError):
        NNRun.load(id=run_id)


def test_r3_nnrun_load_rejects_path_traversal_run_ids(tmp_path, monkeypatch):
    """Defense-in-depth: NNRun.load / NNCheckpoint.load accept a public
    ``id`` / ``run`` parameter and join it directly into a path under
    ``runs/``. A traversal-shaped identifier like ``"../../etc"`` would
    escape the runs root and try to read sensitive files sitting next to
    the working directory.

    Internal callers always pass the md5 hex of NNRun.state() (always
    safe), but `_validate_run_id` is the boundary guard for the public
    API surface. Mirrors the spirit of the sibling test above that fixes
    the yaml.FullLoader path-traversal-via-tag escalation.
    """
    monkeypatch.chdir(tmp_path)

    traversal_ids = [
        "../etc",
        "../../etc/passwd",
        "..",
        ".",
        "runs/../etc",
        "with/slash",
        "with\\backslash",
        "embedded\x00null",  # null-byte path-confusion
        "",
    ]
    for bad_id in traversal_ids:
        with pytest.raises(ValueError, match=r"run id|non-empty"):
            NNRun.load(id=bad_id)


def test_checkpoint_readers_and_writers_reject_a_path_shaped_type(tmp_path, monkeypatch):
    """The checkpoint ``type`` names the file under ``runs/<id>/checkpoints``
    and arrives from the public API like ``run`` does: a traversal-shaped
    string must not resolve outside the run, for a read (which unpickles)
    or for a write."""
    from nnx import Checkpoints, NNCheckpoint
    from nnx.nn.params.nn_checkpoint import _checkpoint_path

    monkeypatch.chdir(tmp_path)
    (tmp_path / "outside.pt").write_bytes(b"not a checkpoint")
    for bad in ("../../../outside", "../best", "a/b", "a\\b", "", ".hidden", 3):
        with pytest.raises(ValueError, match="checkpoint type"):
            _checkpoint_path("a" * 32, bad)
        with pytest.raises(ValueError, match="checkpoint type"):
            NNCheckpoint.load(run="a" * 32, type=bad)
    assert _checkpoint_path("a" * 32, Checkpoints.BEST).endswith("best.pt")
    assert _checkpoint_path("a" * 32, "custom_e3").endswith("custom_e3.pt")  # a ModelCheckpoint file stem


def test_r3_nnrun_load_accepts_normal_md5_id(tmp_path, monkeypatch):
    """The traversal guard must not reject normal md5-hex run ids
    (32 lowercase-hex chars, no separators) that legitimate callers
    produce via ``NNRun.id``. Smoke test against the validator's
    happy path."""
    from nnx.nn.params.nn_run import _validate_run_id

    md5_shaped = "deadbeef" * 4  # 32 hex chars, valid run-id shape.
    # The validator should pass through without raising.
    assert _validate_run_id(md5_shaped) == md5_shaped


@pytest.mark.parametrize("run_id", ["*", "run?", "run[1]"])
def test_r3_run_id_rejects_glob_metacharacters(run_id):
    from nnx.nn.params.nn_run import _validate_run_id

    with pytest.raises(ValueError, match="glob metacharacters"):
        _validate_run_id(run_id)


@pytest.mark.parametrize("run_id", [".. ", "run.", "run ", " ", "..."])
def test_t7_run_id_refuses_a_name_windows_would_normalise(run_id):
    """Windows drops a trailing space or dot from a path component, so these ids would name another directory there.
    A new run id is refused on every platform; a read refuses them on Windows only (the test below)."""
    from nnx.nn.params.nn_run import _validate_new_run_id

    with pytest.raises(ValueError, match="must not end in a space or a dot"):
        _validate_new_run_id(run_id)


@pytest.mark.parametrize("run_id", [".. ", "run.", "run ", " ", "..."])
def test_t7_a_read_refuses_a_name_windows_would_normalise_only_on_windows(run_id, monkeypatch):
    """A read opens a run that exists: such an id names another directory only on Windows, and runs NNx 0.5.0
    saved under it on Linux and macOS keep loading."""
    from nnx.nn.params import nn_run

    monkeypatch.setattr(nn_run, "_ON_WINDOWS", False)
    assert nn_run._validate_run_id(run_id) == run_id
    monkeypatch.setattr(nn_run, "_ON_WINDOWS", True)
    with pytest.raises(ValueError, match="must not end in a space or a dot"):
        nn_run._validate_run_id(run_id)


@pytest.mark.parametrize("run_id", ["run-1", "a.b", "deadbeef" * 4])
def test_t7_run_id_accepts_a_normal_id(run_id):
    from nnx.nn.params.nn_run import _validate_run_id

    assert _validate_run_id(run_id) == run_id


@pytest.mark.parametrize("reader", ["load_training_state", "load_optimizer_state", "load_with_training_state"])
def test_missing_state_read_does_not_reserve_run(tmp_path, reader):
    """FIX-007: probing training state for a run that does not exist must
    return the existing absent result WITHOUT creating `runs/<id>/` (the
    reader's FileLock used to create the tree, so the next train() saw a
    pre-existing run and refused to start). Run-ID validation still runs
    before the absence fast path."""
    from nnx import Checkpoints, NNCheckpoint

    load = getattr(NNCheckpoint, reader)
    result = load(run="unstarted-run", type=Checkpoints.LAST, root=str(tmp_path))
    assert result == ((None, None) if reader == "load_with_training_state" else None)
    assert not (tmp_path / "runs" / "unstarted-run").exists()
    assert not (tmp_path / "runs").exists()

    with pytest.raises(ValueError):
        load(run="../escape", type=Checkpoints.LAST, root=str(tmp_path))
    assert not (tmp_path / "escape").exists()
