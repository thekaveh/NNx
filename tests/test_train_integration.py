"""End-to-end integration test for NNModel.train().

Exercises the full path: build model → train for a few epochs on a tiny
in-memory dataset → assert checkpoints + run files land on disk → reload
the run and reconstruct a model from the BEST checkpoint.

Uses a small random dataset so it stays fast (<10s on CPU) and avoids
network downloads. Uses tmp_path + chdir so the runs/ directory lands in
a pytest temp dir and doesn't pollute the repo."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import threading

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx.finetune.param_groups import NNParamGroupSpec
from nnx.nn.callbacks import Callback, ModelCheckpoint
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.nn_model import NNModel, _capture_rng_state, _restore_rng_state
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_run import NNRun
from nnx.nn.params.nn_scheduler_params import NNSchedulerParams
from nnx.nn.params.nn_train_params import NNTrainParams
from tests._checkpoint_files import restamp


def _save_checkpoint_in_process(checkpoint, root: str, marker: int) -> None:
    checkpoint.save(
        run="concurrent-run",
        type=Checkpoints.LAST,
        root=root,
        optimizer_state={"state": {}, "param_groups": [{"marker": marker}]},
        completed_epoch=marker,
    )


def _reserve_run_in_process(root: str) -> str:
    net_params, model_params = _make_params()
    run = NNRun(
        net=net_params,
        model=model_params,
        train=NNTrainParams(n_epochs=1, data_id="concurrent-admission"),
    )
    try:
        run.ensure_writable(root=root)
    except FileExistsError:
        return "blocked"
    return "reserved"


def _make_tiny_loaders(n_train: int = 32, n_val: int = 16, input_dim: int = 8, n_classes: int = 3):
    """Random classification data — just enough to drive a forward/backward."""
    torch.manual_seed(0)
    np.random.seed(0)

    X_train = torch.randn(n_train, input_dim)
    y_train = torch.randint(0, n_classes, (n_train,))
    X_val = torch.randn(n_val, input_dim)
    y_val = torch.randint(0, n_classes, (n_val,))

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=8, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=8, shuffle=False)
    return train_loader, val_loader


def _make_params(input_dim: int = 8, output_dim: int = 3):
    net_params = NNParams(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=[16],
        dropout_prob=0.0,
        activation=Activations.RELU,
    )
    model_params = NNModelParams(
        net=Nets.FEED_FWD,
        device=Devices.CPU,
        loss=Losses.CROSS_ENTROPY,
    )
    return net_params, model_params


def _train_params(train_loader, val_loader, n_epochs: int = 2):
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=train_loader,
        val_loader=val_loader,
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


def test_train_end_to_end_produces_run_and_checkpoints(tmp_path, monkeypatch):
    """train() saves a run with one idp per batch and at least BEST+LAST
    checkpoints. Reloading the run reconstructs every idp."""
    monkeypatch.chdir(tmp_path)

    net_params, model_params = _make_params()
    train_loader, val_loader = _make_tiny_loaders()
    train_params = _train_params(train_loader, val_loader, n_epochs=2)

    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=train_params)

    # Every batch produces an idp; with batch_size=8 and 32 train samples
    # that's 4 batches × 2 epochs = 8 idps.
    assert len(run.idps) == 8
    # The final idps in each epoch should have val_edp populated.
    last_in_first_epoch = run.idps[3]
    last_in_second_epoch = run.idps[7]
    assert last_in_first_epoch.val_edp is not None
    assert last_in_second_epoch.val_edp is not None

    # On-disk artifacts.
    run_dir = tmp_path / "runs" / run.id
    assert (run_dir / "run.yaml").exists()
    assert (run_dir / "idps.csv").exists()
    assert (run_dir / "checkpoints" / "first.pt").exists()
    assert (run_dir / "checkpoints" / "last.pt").exists()
    assert (run_dir / "checkpoints" / "best.pt").exists()
    # runs/best symlink points at this run (no prior runs in tmp_path).
    assert os.path.islink(tmp_path / "runs" / "best")

    # Reloading the run reconstructs every idp, val metrics included.
    reloaded = NNRun.load(id=run.id)
    assert len(reloaded.idps) == 8
    for ridp, oidp in zip(reloaded.idps, run.idps, strict=True):
        assert (ridp.iter_idx, ridp.epoch_idx, ridp.batch_idx) == (oidp.iter_idx, oidp.epoch_idx, oidp.batch_idx)
        assert ridp.train_edp.loss == pytest.approx(oidp.train_edp.loss, abs=1e-9)
        assert (ridp.val_edp is None) == (oidp.val_edp is None)
        if oidp.val_edp is not None:
            assert ridp.val_edp.loss == pytest.approx(oidp.val_edp.loss, abs=1e-9)


def test_run_save_load_round_trip(tmp_path, monkeypatch):
    """NNRun.load(run.id) returns an NNRun whose idps/state match the saved one."""
    monkeypatch.chdir(tmp_path)

    net_params, model_params = _make_params()
    train_loader, val_loader = _make_tiny_loaders()
    train_params = _train_params(train_loader, val_loader, n_epochs=1)

    model = NNModel(net_params=net_params, params=model_params)
    original = model.train(params=train_params)

    reloaded = NNRun.load(id=original.id)

    assert reloaded.id == original.id
    assert reloaded.net == original.net
    assert reloaded.model == original.model
    # train_loader / val_loader are runtime-only (repr=False, not serialized);
    # compare the serializable parts.
    assert reloaded.train.n_epochs == original.train.n_epochs
    assert reloaded.train.optim == original.train.optim
    assert reloaded.train.scheduler == original.train.scheduler
    assert len(reloaded.idps) == len(original.idps)
    # Per-iteration metrics survive CSV → DataFrame → dict round-trip.
    for ridp, oidp in zip(reloaded.idps, original.idps, strict=True):
        assert ridp.iter_idx == oidp.iter_idx
        assert ridp.epoch_idx == oidp.epoch_idx
        assert ridp.batch_idx == oidp.batch_idx
        # Floats may differ by float64 → string → float64 noise; tolerate epsilon.
        assert abs(ridp.train_edp.loss - oidp.train_edp.loss) < 1e-9


def test_checkpoint_reconstruct_predicts(tmp_path, monkeypatch):
    """The BEST checkpoint can be loaded and used to build a working NNModel
    that produces predictions of the right shape."""
    monkeypatch.chdir(tmp_path)

    net_params, model_params = _make_params()
    train_loader, val_loader = _make_tiny_loaders()
    train_params = _train_params(train_loader, val_loader, n_epochs=2)

    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=train_params)

    ckpt = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)
    assert ckpt is not None

    reloaded = NNModel.from_checkpoint(checkpoint=ckpt)
    X = np.random.RandomState(0).randn(4, 8).astype(np.float32)
    log, hat = reloaded.predict(X=X)
    assert log.shape == (4, 3)
    assert hat.shape == (4,)


def test_train_skips_val_loop_when_no_val_loader(tmp_path, monkeypatch):
    """Without a val_loader, idps[*].val_edp is None and the run still saves
    cleanly (regression for the no-val NNRun.save crash)."""
    monkeypatch.chdir(tmp_path)

    net_params, model_params = _make_params()
    train_loader, _ = _make_tiny_loaders()
    train_params = _train_params(train_loader, val_loader=None, n_epochs=1)

    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=train_params)

    assert all(idp.val_edp is None for idp in run.idps)
    assert (tmp_path / "runs" / run.id / "run.yaml").exists()


def test_warm_resume_restores_scheduler_and_continues_epoch_progress(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base_loader, _ = _make_tiny_loaders()
    dataset = base_loader.dataset
    full_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(1234),
    )
    split_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(1234),
    )
    scheduler = NNSchedulerParams(
        kind=Schedulers.STEP,
        step_size=1,
        factor=0.5,
        min_lr=0.0,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )

    torch.manual_seed(7)
    net_params, model_params = _make_params()
    uninterrupted = NNModel(net_params=net_params, params=model_params)
    full_run = uninterrupted.train(
        params=NNTrainParams(
            n_epochs=4,
            data_id="full",
            train_loader=full_loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            scheduler=scheduler,
        )
    )

    torch.manual_seed(7)
    first_half = NNModel(net_params=net_params, params=model_params)
    first_run = first_half.train(
        params=NNTrainParams(
            n_epochs=2,
            data_id="split",
            train_loader=split_loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            scheduler=scheduler,
        )
    )
    resumed_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(9999),
    )
    resumed = NNModel(net_params=net_params, params=model_params)
    resumed_run = resumed.train(
        params=NNTrainParams(
            n_epochs=2,
            data_id="split",
            train_loader=resumed_loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            scheduler=scheduler,
            resume_from_run_id=first_run.id,
        )
    )

    full_state = NNCheckpoint.load_training_state(full_run.id, Checkpoints.LAST)
    resumed_state = NNCheckpoint.load_training_state(resumed_run.id, Checkpoints.LAST)
    assert full_state is not None
    assert resumed_state is not None
    assert resumed_state["completed_epoch"] == 3
    assert resumed_run.idps[0].epoch_idx == 2
    assert resumed_state["optimizer"]["param_groups"][0]["lr"] == full_state["optimizer"]["param_groups"][0]["lr"]
    assert resumed_state["scheduler"]["last_epoch"] == full_state["scheduler"]["last_epoch"]
    assert "train_loader_generator" in resumed_state["rng"]
    for name, tensor in uninterrupted.net.state_dict().items():
        assert torch.equal(resumed.net.state_dict()[name], tensor)


def test_training_rng_round_trips_batch_sampler_generator():
    dataset = TensorDataset(torch.arange(8))

    class GeneratedBatchSampler:
        def __init__(self, seed: int):
            self.generator = torch.Generator().manual_seed(seed)

        def __iter__(self):
            order = torch.randperm(8, generator=self.generator).tolist()
            yield from (order[:4], order[4:])

        def __len__(self):
            return 2

    source = DataLoader(dataset, batch_sampler=GeneratedBatchSampler(17))
    state = _capture_rng_state(source)
    expected = list(iter(source.batch_sampler))

    restored = DataLoader(dataset, batch_sampler=GeneratedBatchSampler(99))
    _restore_rng_state(state, restored)
    assert list(iter(restored.batch_sampler)) == expected


def test_training_rng_restores_equivalent_generator_at_different_attachment():
    dataset = TensorDataset(torch.arange(8))
    source_generator = torch.Generator().manual_seed(17)
    source = DataLoader(dataset, batch_size=2, generator=source_generator)
    state = _capture_rng_state(source)
    expected = torch.randperm(8, generator=source_generator)

    target_generator = torch.Generator().manual_seed(99)
    target_sampler = torch.utils.data.RandomSampler(dataset, generator=target_generator)
    target = DataLoader(dataset, batch_size=2, sampler=target_sampler)
    _restore_rng_state(state, target)
    assert torch.equal(torch.randperm(8, generator=target_generator), expected)


def test_training_rng_round_trips_mps_state(monkeypatch):
    saved = torch.tensor([1, 2, 3], dtype=torch.uint8)
    restored = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: saved)
    monkeypatch.setattr(torch.mps, "set_rng_state", restored.append)

    state = _capture_rng_state()
    _restore_rng_state(state)

    assert torch.equal(state["mps"], saved)
    assert len(restored) == 1
    assert torch.equal(restored[0], saved)


def test_epoch_end_model_mutation_is_present_in_best_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)

    class ShiftWeights(Callback):
        def on_epoch_end(self, ctx):
            with torch.no_grad():
                next(ctx.model.net.parameters()).add_(1.0)

    run = model.train(params=_train_params(train_loader, None, n_epochs=1), callbacks=[ShiftWeights()])
    best = NNCheckpoint.load(run.id, Checkpoints.BEST)
    assert best is not None
    for name, tensor in model.net.state_dict().items():
        assert torch.equal(best.net_state[name], tensor)


def test_training_state_rejects_checkpoint_sidecar_generation_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=_train_params(train_loader, None, n_epochs=1))

    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / run.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    state["checkpoint_id"] = "different-generation"
    torch.save(state, sidecar)

    with pytest.raises(ValueError, match="checkpoint and training-state sidecar do not match"):
        NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)


def test_training_state_rejects_missing_owned_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    checkpoint_dir = tmp_path / "runs" / run.id / "checkpoints"
    (checkpoint_dir / f"last.pt.opt.{checkpoint.training_state_id}.pt").unlink()
    (checkpoint_dir / "last.pt.opt.pt").unlink()

    with pytest.raises(ValueError, match="references a missing training-state sidecar"):
        NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)


def test_versioned_checkpoint_rejects_legacy_fallback_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    checkpoint_dir = tmp_path / "runs" / run.id / "checkpoints"
    (checkpoint_dir / f"last.pt.opt.{checkpoint.training_state_id}.pt").unlink()
    torch.save({"state": {}, "param_groups": []}, checkpoint_dir / "last.pt.opt.pt")

    with pytest.raises(ValueError, match="cannot use a legacy optimizer-only sidecar"):
        NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)


def test_interrupted_optimizerless_cleanup_ignores_stale_sidecars(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None
    generic_sidecar = tmp_path / "runs" / run.id / "checkpoints" / "last.pt.opt.pt"
    original_remove = os.remove

    def interrupt_cleanup(path):
        if os.path.abspath(os.fspath(path)) == os.path.abspath(os.fspath(generic_sidecar)):
            raise KeyboardInterrupt
        original_remove(path)

    monkeypatch.setattr(os, "remove", interrupt_cleanup)
    with pytest.raises(KeyboardInterrupt):
        checkpoint.save(run.id, Checkpoints.LAST)

    reloaded = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert reloaded is not None and reloaded.training_state_id is None
    assert NNCheckpoint.load_training_state(run.id, Checkpoints.LAST) is None


def test_interrupted_optimizerless_cleanup_ignores_stale_legacy_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None
    generic_sidecar = tmp_path / "runs" / run.id / "checkpoints" / "last.pt.opt.pt"
    torch.save({"state": {}, "param_groups": []}, generic_sidecar)

    monkeypatch.setattr(os, "remove", lambda _path: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        checkpoint.save(run.id, Checkpoints.LAST)

    assert NNCheckpoint.load_training_state(run.id, Checkpoints.LAST) is None


def test_sidecar_cleanup_treats_root_glob_characters_literally(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None
    optimizer_state = {"state": {}, "param_groups": []}
    literal_root = tmp_path / "root[1]"
    sibling_root = tmp_path / "root1"
    checkpoint.save(run.id, Checkpoints.LAST, root=str(literal_root), optimizer_state=optimizer_state)
    checkpoint.save(run.id, Checkpoints.LAST, root=str(sibling_root), optimizer_state=optimizer_state)
    sibling_generations = list((sibling_root / "runs" / run.id / "checkpoints").glob("last.pt.opt.*.pt"))
    assert sibling_generations

    checkpoint.save(run.id, Checkpoints.LAST, root=str(literal_root))

    assert all(path.exists() for path in sibling_generations)


def test_interrupted_sidecar_publication_preserves_previous_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    before = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
    assert checkpoint is not None and before is not None

    import nnx.nn.params.nn_checkpoint as checkpoint_module

    original_atomic_save = checkpoint_module._atomic_torch_save

    def fail_new_generation(obj, path):
        if ".opt." in path and not path.endswith(".opt.pt"):
            raise KeyboardInterrupt
        return original_atomic_save(obj, path)

    monkeypatch.setattr(checkpoint_module, "_atomic_torch_save", fail_new_generation)
    with pytest.raises(KeyboardInterrupt):
        checkpoint.save(
            run.id,
            Checkpoints.LAST,
            optimizer_state=before["optimizer"],
            scheduler_state=before["scheduler"],
            rng_state=before["rng"],
        )

    reloaded = NNCheckpoint.load(run.id, Checkpoints.LAST)
    after = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
    assert reloaded is not None and after is not None
    assert reloaded.training_state_id == checkpoint.training_state_id
    assert after["checkpoint_id"] == before["checkpoint_id"]


def test_training_state_rejects_unsupported_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / run.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    state["nnx_training_state_version"] = 999
    torch.save(state, sidecar)

    with pytest.raises(ValueError, match="unsupported training-state sidecar version"):
        NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)


def test_training_state_rejects_non_mapping_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / run.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    torch.save(["not", "a", "mapping"], sidecar)

    with pytest.raises(ValueError, match="expected a mapping"):
        NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)


def test_failed_resume_rolls_back_model_and_loader_rng(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / run.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    state["optimizer"]["param_groups"] = []
    torch.save(state, sidecar)
    restamp(sidecar)

    resume_loader = DataLoader(
        train_loader.dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(123),
    )
    candidate = NNModel(net_params=net_params, params=model_params)
    before_model = {name: tensor.detach().clone() for name, tensor in candidate.net.state_dict().items()}
    before_generator = resume_loader.generator.get_state().clone()

    with pytest.raises(ValueError, match="parameter group"):
        candidate.train(
            params=NNTrainParams(
                n_epochs=1,
                data_id="rollback-resume",
                train_loader=resume_loader,
                resume_from_run_id=run.id,
                optim=_train_params(train_loader, None).optim,
                scheduler=_train_params(train_loader, None).scheduler,
            )
        )
    assert torch.equal(resume_loader.generator.get_state(), before_generator)
    for name, tensor in candidate.net.state_dict().items():
        assert torch.equal(tensor, before_model[name])


def test_legacy_resume_base_exception_rolls_back_model_and_rng(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    source = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    source_checkpoint = NNCheckpoint.load(source.id, Checkpoints.LAST)
    assert source_checkpoint is not None
    replace(source_checkpoint, training_state_id=None).save("legacy-resume", Checkpoints.LAST)

    resume_loader = DataLoader(
        train_loader.dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(123),
    )
    candidate = NNModel(net_params=net_params, params=model_params)
    before_model = {name: value.detach().clone() for name, value in candidate.net.state_dict().items()}
    before_rng = torch.get_rng_state().clone()
    before_loader_rng = resume_loader.generator.get_state().clone()
    original_load = candidate.net.load_state_dict
    calls = 0

    def interrupt_first_load(state, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            with torch.no_grad():
                next(candidate.net.parameters()).add_(9.0)
            torch.rand(1)
            resume_loader.generator.manual_seed(999)
            raise KeyboardInterrupt
        return original_load(state, *args, **kwargs)

    monkeypatch.setattr(candidate.net, "load_state_dict", interrupt_first_load)
    with pytest.raises(KeyboardInterrupt):
        candidate.train(
            params=NNTrainParams(
                n_epochs=1,
                data_id="legacy-base-exception",
                train_loader=resume_loader,
                resume_from_run_id="legacy-resume",
                optim=_train_params(train_loader, None).optim,
                scheduler=_train_params(train_loader, None).scheduler,
            )
        )

    assert torch.equal(torch.get_rng_state(), before_rng)
    assert torch.equal(resume_loader.generator.get_state(), before_loader_rng)
    for name, value in candidate.net.state_dict().items():
        assert torch.equal(value, before_model[name])


def test_run_history_failure_cannot_publish_completed_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    original_save = NNRun.save

    def fail_with_history(self, *args, **kwargs):
        if self.idps:
            raise OSError("injected run history failure")
        return original_save(self, *args, **kwargs)

    monkeypatch.setattr(NNRun, "save", fail_with_history)
    with pytest.raises(OSError, match="injected run history failure"):
        NNModel(net_params=net_params, params=model_params).train(params=_train_params(train_loader, None, n_epochs=1))
    assert not list(tmp_path.glob("runs/*/checkpoints/last.pt"))


def test_checkpoint_failure_rolls_run_history_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    params = _train_params(train_loader, None, n_epochs=1)
    run_id = NNRun(net=net_params, model=model_params, train=params).id

    def fail_checkpoint(*args, **kwargs):
        raise OSError("injected checkpoint failure")

    monkeypatch.setattr(NNModel, "_save_checkpoints", fail_checkpoint)
    with pytest.raises(OSError, match="injected checkpoint failure"):
        NNModel(net_params=net_params, params=model_params).train(params=params)

    loaded = NNRun.load(run_id)
    assert loaded.idps == []
    assert not (tmp_path / "runs" / run_id / "checkpoints" / "last.pt").exists()


def test_ancillary_checkpoint_failure_keeps_last_committed_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    params = _train_params(train_loader, None, n_epochs=1)
    run_id = NNRun(net=net_params, model=model_params, train=params).id
    original_save = NNCheckpoint.save

    def fail_after_last(self, run, type, *args, **kwargs):
        if type != Checkpoints.LAST:
            raise OSError("injected ancillary checkpoint failure")
        return original_save(self, run, type, *args, **kwargs)

    monkeypatch.setattr(NNCheckpoint, "save", fail_after_last)
    with pytest.raises(OSError, match="ancillary checkpoint failure"):
        NNModel(net_params=net_params, params=model_params).train(params=params)

    committed = NNCheckpoint.load(run_id, Checkpoints.LAST)
    loaded = NNRun.load(run_id)
    assert committed is not None
    assert loaded.idps is not None
    assert len(loaded.idps) == len(train_loader)


def test_callback_checkpoint_is_not_published_when_later_callback_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()

    class FailingCallback(Callback):
        def on_epoch_end(self, ctx):
            raise RuntimeError("injected callback failure")

    with pytest.raises(RuntimeError, match="injected callback failure"):
        NNModel(net_params=net_params, params=model_params).train(
            params=_train_params(train_loader, None, n_epochs=1),
            callbacks=[ModelCheckpoint(epochs=[0], tag="queued"), FailingCallback()],
        )
    assert not list(tmp_path.glob("runs/*/checkpoints/queued_e0.pt"))


def test_deferred_model_checkpoint_freezes_callback_time_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    captured = {}

    class CaptureThenMutate(Callback):
        def on_epoch_end(self, ctx):
            captured.update({name: tensor.detach().clone() for name, tensor in ctx.model.net.state_dict().items()})
            with torch.no_grad():
                next(ctx.model.net.parameters()).add_(10.0)

    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1),
        callbacks=[ModelCheckpoint(epochs=[0], tag="frozen"), CaptureThenMutate()],
    )
    custom = NNCheckpoint.from_file(str(tmp_path / "runs" / run.id / "checkpoints" / "frozen_e0.pt"))
    assert custom is not None
    for name, tensor in captured.items():
        assert torch.equal(custom.net_state[name], tensor)


def test_failed_deferred_callback_does_not_update_global_best(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()

    class DeferredFailure(Callback):
        def on_epoch_end(self, ctx):
            def fail():
                raise OSError("deferred failure")

            ctx.deferred_checkpoint_writes.append(fail)

    with pytest.raises(OSError, match="deferred failure"):
        NNModel(net_params=net_params, params=model_params).train(
            params=_train_params(train_loader, None, n_epochs=1),
            callbacks=[DeferredFailure()],
        )

    assert not os.path.lexists(tmp_path / "runs" / "best")


def test_phase_checkpoints_carry_complete_resume_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=8)
    )

    for checkpoint_type in (Checkpoints.FIRST, Checkpoints.Q1, Checkpoints.Q2, Checkpoints.Q3):
        state = NNCheckpoint.load_training_state(run.id, checkpoint_type)
        assert state is not None
        assert state["optimizer"] is not None
        assert state["optimizer_type"].endswith(".Adam")
        assert state["scheduler"] is not None
        assert state["scheduler_type"].endswith(".ReduceLROnPlateau")
        assert state["rng"] is not None


def test_warm_resume_rejects_optimizer_and_scheduler_type_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    step = NNSchedulerParams(
        kind=Schedulers.STEP,
        step_size=1,
        factor=0.5,
        min_lr=0.0,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )
    first = NNModel(net_params=net_params, params=model_params).train(
        params=NNTrainParams(
            n_epochs=1,
            data_id="typed-resume-source",
            train_loader=train_loader,
            optim=NNOptimParams(name=Optims.ADAM, max_lr=0.01, momentum=(0.9, 0.999), weight_decay=0.0),
            scheduler=step,
        )
    )

    with pytest.raises(ValueError, match="optimizer type mismatch"):
        NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                data_id="typed-resume-optimizer",
                train_loader=train_loader,
                resume_from_run_id=first.id,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.01, momentum=0.0, weight_decay=0.0),
                scheduler=step,
            )
        )

    cosine = NNSchedulerParams(
        kind=Schedulers.COSINE_ANNEALING,
        T_max=2,
        factor=0.5,
        min_lr=0.0,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )
    with pytest.raises(ValueError, match="scheduler type mismatch"):
        NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                data_id="typed-resume-scheduler",
                train_loader=train_loader,
                resume_from_run_id=first.id,
                optim=NNOptimParams(name=Optims.ADAM, max_lr=0.01, momentum=(0.9, 0.999), weight_decay=0.0),
                scheduler=cosine,
            )
        )


# --- #502: a stateful resume refuses changed optimizer / scheduler hyperparameters ------------------------


class _LiveGroup(Callback):
    """The hyperparameters the optimizer actually trains with."""

    def __init__(self):
        self.seen = set()

    def on_epoch_begin(self, ctx):
        group = ctx.optimizer.param_groups[0]
        self.seen.add((group["lr"], group["weight_decay"], group["momentum"]))


def _hparam_source(train_loader, optim, scheduler=None, data_id="hparam-source"):
    net_params, model_params = _make_params()
    torch.manual_seed(0)
    extra = {} if scheduler is None else {"scheduler": scheduler}
    return NNModel(net_params=net_params, params=model_params).train(
        params=NNTrainParams(n_epochs=1, data_id=data_id, train_loader=train_loader, optim=optim, **extra)
    )


def _hparam_resume(train_loader, first, optim, scheduler=None, mode="auto", callbacks=None, model=None):
    net_params, model_params = _make_params()
    extra = {} if scheduler is None else {"scheduler": scheduler}
    model = model or NNModel(net_params=net_params, params=model_params)
    return model.train(
        params=NNTrainParams(
            n_epochs=1,
            data_id="hparam-source",
            train_loader=train_loader,
            optim=optim,
            resume_from_run_id=first.id,
            resume_mode=mode,
            **extra,
        ),
        callbacks=callbacks,
    )


@pytest.mark.parametrize("mode", ["auto", "stateful"])
def test_warm_resume_refuses_changed_optimizer_hyperparameters_before_restoring(tmp_path, monkeypatch, mode):
    """#502: the checkpoint's param groups would replace the new lr /
    weight_decay / momentum, while run.yaml and the run id recorded them."""
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    parent_optim = NNOptimParams.builder().sgd(max_lr=0.5).build()  # momentum 0.9, weight_decay 0.0
    first = _hparam_source(train_loader, parent_optim)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    before = {key: value.clone() for key, value in model.net.state_dict().items()}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="resume hyperparameter mismatch") as caught:
        _hparam_resume(
            train_loader,
            first,
            replace(parent_optim, max_lr=1e-4, weight_decay=0.1, momentum=0.0),
            mode=mode,
            model=model,
        )
    message = str(caught.value)
    for fragment in (
        "optimizer max_lr (checkpoint 0.5, configuration 0.0001)",
        "optimizer weight_decay (checkpoint 0.0, configuration 0.1)",
        "optimizer momentum (checkpoint 0.9, configuration 0.0)",
        "resume_mode='weights_only'",
    ):
        assert fragment in message, message
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key
    assert torch.equal(torch.get_rng_state(), rng)
    # No run records the configuration that never trained.
    assert [run.id for run in NNRun.all()] == [first.id]


def test_weights_only_resume_trains_with_the_changed_optimizer_hyperparameters(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    parent_optim = NNOptimParams.builder().sgd(max_lr=0.5).build()
    first = _hparam_source(train_loader, parent_optim)
    live = _LiveGroup()
    child = replace(parent_optim, max_lr=1e-4, weight_decay=0.1, momentum=0.0)
    run = _hparam_resume(train_loader, first, child, mode="weights_only", callbacks=[live])
    assert run.resume_status is not None and run.resume_status.mode == "weights_only"
    assert live.seen == {(1e-4, 0.1, 0.0)}
    assert NNRun.load(id=run.id).train.optim == child


@pytest.mark.parametrize(
    ("parent", "changes", "fragments"),
    [
        (
            NNOptimParams(name=Optims.ADAMW, max_lr=0.01, momentum=(0.9, 0.999), weight_decay=0.01),
            {"momentum": (0.5, 0.9), "eps": 1e-3, "weight_decay": 0.3},
            [
                "momentum (checkpoint (0.9, 0.999), configuration (0.5, 0.9))",
                "eps (checkpoint 1e-08, configuration 0.001)",
                "weight_decay (checkpoint 0.01, configuration 0.3)",
            ],
        ),
        (
            NNOptimParams(
                name=Optims.SGD,
                max_lr=0.1,
                momentum=0.9,
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="layers.0.*", lr=0.2)],
            ),
            {"param_groups": [NNParamGroupSpec(name_pattern="layers.0.*", lr=1e-5)]},
            ["optimizer param_groups (checkpoint [{", "'lr': 0.2", "'lr': 1e-05"],
        ),
        (
            NNOptimParams.builder().sgd(max_lr=0.1).build(),
            {"name": Optims.SGD_NESTEROV},
            ["optimizer name (checkpoint 'sgd', configuration 'sgd_nesterov')"],
        ),
        (
            NNOptimParams.builder().adam(max_lr=0.01).build(),
            {"name": Optims.ADAM_AMSGRAD},
            ["optimizer name (checkpoint 'adam', configuration 'adam_amsgrad')"],
        ),
        (
            NNOptimParams.builder().sgd(max_lr=1).build(),
            {"max_lr": 1.0},
            ["optimizer max_lr (checkpoint 1, configuration 1.0)"],  # type-strict, as in the run id
        ),
    ],
    ids=["adamw-betas-eps-weight-decay", "param-group-lr", "sgd-to-nesterov", "adam-to-amsgrad", "int-vs-float"],
)
def test_warm_resume_refuses_every_changed_param_group_hyperparameter(
    tmp_path, monkeypatch, parent, changes, fragments
):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    first = _hparam_source(train_loader, parent)
    with pytest.raises(ValueError, match="resume hyperparameter mismatch") as caught:
        _hparam_resume(train_loader, first, replace(parent, **changes))
    for fragment in fragments:
        assert fragment in str(caught.value), str(caught.value)
    assert [run.id for run in NNRun.all()] == [first.id]


@pytest.mark.parametrize(
    ("parent", "changes", "fragments"),
    [
        (
            NNSchedulerParams(
                kind=Schedulers.STEP, step_size=1, factor=0.5, min_lr=0.0, patience=0, cooldown=0, threshold=0.0
            ),
            {"factor": 0.1, "step_size": 2},
            [
                "scheduler factor (checkpoint 0.5, configuration 0.1)",
                "scheduler step_size (checkpoint 1, configuration 2)",
            ],
        ),
        (
            NNSchedulerParams(patience=8, cooldown=2, factor=0.95, threshold=1e-3, min_lr=1e-7),
            {"factor": 0.1, "patience": 0, "cooldown": 0, "min_lr": 1e-3},
            [
                "scheduler factor (checkpoint 0.95, configuration 0.1)",
                "scheduler patience (checkpoint 8, configuration 0)",
                "scheduler cooldown (checkpoint 2, configuration 0)",
                "scheduler min_lr (checkpoint 1e-07, configuration 0.001)",
            ],
        ),
    ],
    ids=["step", "plateau"],
)
def test_warm_resume_refuses_changed_scheduler_hyperparameters(tmp_path, monkeypatch, parent, changes, fragments):
    """StepLR and ReduceLROnPlateau restore their settings from the
    checkpoint's scheduler state, so a change is refused like an optimizer
    one (a cosine T_max keeps its own checkpoint-wins rule)."""
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    optim = NNOptimParams.builder().sgd(max_lr=0.1).build()
    first = _hparam_source(train_loader, optim, parent)
    with pytest.raises(ValueError, match="resume hyperparameter mismatch") as caught:
        _hparam_resume(train_loader, first, optim, replace(parent, **changes))
    for fragment in fragments:
        assert fragment in str(caught.value), str(caught.value)
    assert "optimizer" not in str(caught.value).split(". A stateful")[0]


def _strip_hyperparameters(tmp_path, run_id, max_lr=0.5):
    """Rewrite LAST's training state as a sidecar written before #502."""
    checkpoint = NNCheckpoint.load(run_id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / run_id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    assert state["optimizer_config"]["max_lr"] == max_lr and state["scheduler_config"] is not None
    for key in ("optimizer_config", "scheduler_config", "optimizer_configs", "scheduler_configs"):
        del state[key]
    torch.save(state, sidecar)
    restamp(sidecar)


def test_a_legacy_sidecar_resumes_statefully_and_checks_against_the_source_run_yaml(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    parent_optim = NNOptimParams.builder().sgd(max_lr=0.5).build()
    first = _hparam_source(train_loader, parent_optim)
    _strip_hyperparameters(tmp_path, first.id)
    # Without the sidecar entry, the source run.yaml supplies what was trained.
    with pytest.raises(ValueError, match=r"optimizer max_lr \(checkpoint 0.5, configuration 0.0001\)"):
        _hparam_resume(train_loader, first, replace(parent_optim, max_lr=1e-4))
    resumed = _hparam_resume(train_loader, first, parent_optim, mode="stateful")
    assert resumed.resume_status is not None and resumed.resume_status.mode == "stateful"
    assert resumed.idps[0].epoch_idx == 1


def test_a_legacy_sidecar_without_a_readable_source_run_yaml_skips_the_check(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    parent_optim = NNOptimParams.builder().sgd(max_lr=0.5).build()
    first = _hparam_source(train_loader, parent_optim)
    _strip_hyperparameters(tmp_path, first.id)
    (tmp_path / "runs" / first.id / "run.yaml").write_text("{", encoding="utf-8")  # unreadable
    resumed = _hparam_resume(train_loader, first, replace(parent_optim, max_lr=1e-4), mode="stateful")
    assert resumed.resume_status is not None and resumed.resume_status.mode == "stateful"


def test_a_legacy_sidecar_skips_the_check_when_the_source_run_has_a_parent(tmp_path, monkeypatch):
    """A source that was itself a stateful resume made before #502 trained
    with its parent's values while its run.yaml recorded the changed ones,
    so that run.yaml is no record of what trained: the check is skipped."""
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    parent_optim = NNOptimParams.builder().sgd(max_lr=0.5).build()
    root = _hparam_source(train_loader, parent_optim)
    _strip_hyperparameters(tmp_path, root.id)
    (tmp_path / "runs" / root.id / "run.yaml").write_text("{", encoding="utf-8")  # no check, as before #502
    trained = []

    class _Lr(Callback):
        def on_epoch_begin(self, ctx):
            trained.append(ctx.optimizer.param_groups[0]["lr"])

    middle = _hparam_resume(train_loader, root, replace(parent_optim, max_lr=1e-4), mode="stateful", callbacks=[_Lr()])
    assert set(trained) == {0.5}  # the old bug: run.yaml records 1e-4
    _strip_hyperparameters(tmp_path, middle.id, max_lr=1e-4)
    resumed = _hparam_resume(train_loader, middle, parent_optim, mode="stateful")
    assert resumed.resume_status is not None and resumed.resume_status.mode == "stateful"


@pytest.mark.parametrize(("saved_scaler", "current_scaler"), [({"scale": 2.0}, None), (None, object())])
def test_warm_resume_rejects_grad_scaler_presence_changes(tmp_path, monkeypatch, saved_scaler, current_scaler):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    source_params = _train_params(train_loader, None, n_epochs=1)
    first = NNModel(net_params=net_params, params=model_params).train(params=source_params)
    checkpoint = NNCheckpoint.load(first.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.training_state_id is not None
    sidecar = tmp_path / "runs" / first.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    state["scaler"] = saved_scaler
    torch.save(state, sidecar)
    restamp(sidecar)

    monkeypatch.setattr(NNModel, "_build_grad_scaler", lambda _self: current_scaler)
    with pytest.raises(ValueError, match="GradScaler presence mismatch"):
        NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=train_loader,
                resume_from_run_id=first.id,
                optim=source_params.optim,
                scheduler=source_params.scheduler,
            )
        )


def test_warm_resume_rejects_same_optimizer_with_different_parameter_topology(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    source_params = _train_params(train_loader, None, n_epochs=1)
    first = NNModel(net_params=net_params, params=model_params).train(params=source_params)
    grouped_optim = NNOptimParams(
        name=Optims.ADAM,
        max_lr=source_params.optim.max_lr,
        momentum=source_params.optim.momentum,
        weight_decay=source_params.optim.weight_decay,
        param_groups=[NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0)],
    )

    with pytest.raises(ValueError, match="optimizer parameter topology"):
        NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=train_loader,
                resume_from_run_id=first.id,
                optim=grouped_optim,
                scheduler=source_params.scheduler,
            )
        )


def test_multiple_loader_generators_restore_by_seed_identity():
    dataset = TensorDataset(torch.arange(8))
    loader_generator = torch.Generator().manual_seed(11)
    sampler_generator = torch.Generator().manual_seed(22)
    source = DataLoader(dataset, batch_size=2, shuffle=True, generator=loader_generator)
    source.sampler.generator = sampler_generator
    torch.rand(3, generator=loader_generator)
    torch.rand(5, generator=sampler_generator)
    saved = _capture_rng_state(source)

    resumed = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(22),
    )
    resumed.sampler.generator = torch.Generator().manual_seed(11)
    _restore_rng_state(saved, resumed)

    assert torch.equal(resumed.generator.get_state(), sampler_generator.get_state())
    assert torch.equal(resumed.sampler.generator.get_state(), loader_generator.get_state())


def test_finite_horizon_scheduler_resume_requires_explicit_total_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    params = NNTrainParams(
        n_epochs=1,
        train_loader=train_loader,
        resume_from_run_id="prior-run",
        optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
        scheduler=NNSchedulerParams(
            kind=Schedulers.ONE_CYCLE,
            max_lr=0.1,
            total_steps=None,
            min_lr=0.0,
            factor=0.5,
            patience=0,
            cooldown=0,
            threshold=0.0,
        ),
    )

    with pytest.raises(ValueError, match="requires scheduler.total_steps"):
        NNModel(net_params=net_params, params=model_params).train(params=params)


def test_warmup_decay_resume_on_the_epoch_clock_requires_explicit_warmup_steps(tmp_path, monkeypatch):
    """The default warm-up is a tenth of each session's n_epochs and is not
    in the restored scheduler state, so a resume must name it explicitly."""
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()

    def params(warmup_steps):
        return NNTrainParams(
            n_epochs=1,
            train_loader=train_loader,
            resume_from_run_id="prior-run",
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            scheduler=NNSchedulerParams(
                kind=Schedulers.LINEAR_WARMUP_DECAY,
                total_steps=40,
                warmup_steps=warmup_steps,
                min_lr=0.0,
                factor=0.5,
                patience=0,
                cooldown=0,
                threshold=0.0,
            ),
        )

    with pytest.raises(ValueError, match="requires scheduler.warmup_steps"):
        NNModel(net_params=net_params, params=model_params).train(params=params(None))
    # Past the warm-up check: the source run does not exist.
    with pytest.raises(ValueError, match="not found on disk") as other:
        NNModel(net_params=net_params, params=model_params).train(params=params(3))
    assert "warmup_steps" not in str(other.value)


def test_a_planned_warmup_decay_resume_keeps_the_default_warmup():
    """A planned resume passes the whole plan's n_epochs, so the default
    warm-up equals the original session's: no explicit warmup_steps needed."""
    from nnx.nn.nn_model import _check_resume_horizon

    scheduler = NNSchedulerParams(
        kind=Schedulers.LINEAR_WARMUP_DECAY,
        total_steps=40,
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )
    _check_resume_horizon(scheduler, n_epochs=20, start_epoch=10, planned=True)
    with pytest.raises(ValueError, match="requires scheduler.warmup_steps"):
        _check_resume_horizon(scheduler, n_epochs=10, start_epoch=10)


def test_finite_horizon_resume_rejects_insufficient_explicit_horizon(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    scheduler = NNSchedulerParams(
        kind=Schedulers.ONE_CYCLE,
        max_lr=0.1,
        total_steps=2,
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )
    first = NNModel(net_params=net_params, params=model_params).train(
        params=NNTrainParams(
            n_epochs=1,
            data_id="finite-first",
            train_loader=train_loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            scheduler=scheduler,
        )
    )

    candidate = NNModel(net_params=net_params, params=model_params)
    before = {name: tensor.detach().clone() for name, tensor in candidate.net.state_dict().items()}
    with pytest.raises(ValueError, match="beyond scheduler.total_steps=2"):
        candidate.train(
            params=NNTrainParams(
                n_epochs=2,
                data_id="finite-resume",
                train_loader=train_loader,
                resume_from_run_id=first.id,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
                scheduler=scheduler,
            )
        )
    for name, tensor in candidate.net.state_dict().items():
        assert torch.equal(tensor, before[name])


def test_setup_failure_releases_empty_run_reservation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    params = NNTrainParams(
        n_epochs=2,
        data_id="invalid-scheduler",
        train_loader=train_loader,
        optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
        scheduler=NNSchedulerParams(
            kind=Schedulers.ONE_CYCLE,
            max_lr=0.1,
            total_steps=1,
            min_lr=0.0,
            factor=0.5,
            patience=0,
            cooldown=0,
            threshold=0.0,
        ),
    )

    for _ in range(2):
        with pytest.raises(ValueError, match="total_steps"):
            NNModel(net_params=net_params, params=model_params).train(params=params)


def test_concurrent_checkpoint_writers_commit_matching_state_pair(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=_train_params(train_loader, None, n_epochs=1))
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None

    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        futures = [pool.submit(_save_checkpoint_in_process, checkpoint, str(tmp_path), marker) for marker in (11, 22)]
        for future in futures:
            future.result(timeout=90)

    saved = NNCheckpoint.load("concurrent-run", Checkpoints.LAST, root=str(tmp_path))
    state = NNCheckpoint.load_training_state("concurrent-run", Checkpoints.LAST, root=str(tmp_path))
    assert saved is not None
    assert state is not None
    assert saved.training_state_id == state["checkpoint_id"]
    assert state["completed_epoch"] in {11, 22}
    assert state["optimizer"]["param_groups"][0]["marker"] == state["completed_epoch"]


def test_concurrent_identical_runs_have_single_admission_winner(tmp_path):
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        results = list(pool.map(_reserve_run_in_process, [str(tmp_path), str(tmp_path)]))

    assert sorted(results) == ["blocked", "reserved"]


def test_overwrite_waits_for_active_run_lease(tmp_path):
    net_params, model_params = _make_params()
    params = NNTrainParams(n_epochs=1, data_id="active-overwrite")
    active = NNRun(net=net_params, model=model_params, train=params)
    replacement = NNRun(net=net_params, model=model_params, train=params)
    active_entered = threading.Event()
    allow_active_to_finish = threading.Event()
    replacement_entered = threading.Event()

    def hold_active_run() -> None:
        with active.writable_lease(root=str(tmp_path)):
            active_entered.set()
            assert allow_active_to_finish.wait(timeout=5)

    def overwrite_run() -> None:
        assert active_entered.wait(timeout=5)
        with replacement.writable_lease(root=str(tmp_path), overwrite=True):
            replacement_entered.set()

    active_thread = threading.Thread(target=hold_active_run)
    replacement_thread = threading.Thread(target=overwrite_run)
    active_thread.start()
    replacement_thread.start()

    assert active_entered.wait(timeout=5)
    assert not replacement_entered.wait(timeout=0.1)
    allow_active_to_finish.set()
    active_thread.join(timeout=5)
    replacement_thread.join(timeout=5)

    assert not active_thread.is_alive()
    assert not replacement_thread.is_alive()
    assert replacement_entered.is_set()


def test_train_rejects_none_or_invalid_params():
    """The first guard in NNModel.train() — params=None or an invalid
    optim config — must raise ValueError loudly rather than letting the
    loop start and produce a garbage run. Pre-audit, this branch had
    zero test coverage."""
    import pytest

    from nnx.nn.params.nn_train_params import NNTrainParams

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)

    # 1. None params — surfaces a distinct error from the invalid-optim case.
    with pytest.raises(ValueError, match="^train params must be non-None$"):
        model.train(params=None)

    # 2. invalid optim: Adam with a scalar momentum (Adam wants a tuple).
    train_loader, _ = _make_tiny_loaders()
    bad_optim = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=0.9,
        weight_decay=0.0,
    )
    bad_params = NNTrainParams(
        n_epochs=1,
        train_loader=train_loader,
        optim=bad_optim,
        scheduler=NNSchedulerParams(
            min_lr=1e-7,
            factor=0.5,
            patience=1,
            cooldown=1,
            threshold=1e-3,
        ),
    )
    with pytest.raises(ValueError, match=r"^train params has an invalid optim config:"):
        model.train(params=bad_params)


def test_train_rejects_none_train_loader():
    """params.train_loader=None (the dataclass default — "wire later via
    with_train_loader") must fail fast with an actionable ValueError.
    Pre-fix, train() printed the run-details table and then crashed in
    the epoch loop with a raw `TypeError: 'NoneType' object is not
    iterable`."""
    import pytest

    from nnx.nn.params.nn_train_params import NNTrainParams

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    params = NNTrainParams(
        n_epochs=1,
        optim=NNOptimParams(
            name=Optims.ADAM,
            max_lr=1e-3,
            momentum=(0.9, 0.999),
            weight_decay=0.0,
        ),
    )
    with pytest.raises(ValueError, match="train_loader is required"):
        model.train(params=params)


def test_run_checkpoints_slots_and_best_exclusion(tmp_path, monkeypatch):
    """NNRun.checkpoints() contract: five cadence slots in order (FIRST,
    Q1, Q2, Q3, LAST); None where the tag was never written (a 1-epoch
    run writes only FIRST and LAST — see phase_tag's small-n_epochs
    caveat); BEST deliberately excluded as a duplicate pointer."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    train_loader, val_loader = _make_tiny_loaders()
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=_train_params(train_loader, val_loader, n_epochs=1))

    ckpts = run.checkpoints()
    assert len(ckpts) == 5
    assert ckpts[0] is not None, "FIRST should exist"
    assert ckpts[4] is not None, "LAST should exist"
    assert ckpts[1] is None and ckpts[2] is None and ckpts[3] is None, "Q1-Q3 unwritten for n_epochs=1"


def test_train_rejects_empty_train_loader(tmp_path, monkeypatch):
    """A loader that yields zero batches (dataset smaller than
    batch_size with drop_last=True) must fail fast with an actionable
    error. Pre-fix the first epoch crashed on a bare IndexError at
    idps[-1] — and a later zero-batch epoch would have silently
    attached its val_edp to the previous epoch's last idp."""
    import pytest
    from torch.utils.data import DataLoader, TensorDataset

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    X = torch.randn(4, 8)
    y = torch.randint(0, 3, (4,))
    empty_loader = DataLoader(TensorDataset(X, y), batch_size=8, drop_last=True)
    assert len(empty_loader) == 0

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    with pytest.raises(ValueError, match="yielded no batches"):
        model.train(params=_train_params(empty_loader, None, n_epochs=1))


def test_best_err_falls_back_to_loss_for_paradigm_runs():
    """BEST tracking for paradigm runs (diffusion / SimCLR / DPO / GAN)
    whose custom steps leave `.error` unset: _best_err must fall back to
    `.loss` via the shared resolver. Pre-fix every such checkpoint
    scored +inf, `inf < inf` is False, and runs/best stayed frozen on
    whichever run saved first."""
    from nnx import NNCheckpoint, NNEvaluationDataPoint, NNIterationDataPoint
    from nnx.nn.params.nn_run import _best_err

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    loss_only_edp = NNEvaluationDataPoint(accuracy=0.0, f1=0.0, recall=0.0, precision=0.0, loss=0.42)
    ckpt = NNCheckpoint(
        idp=NNIterationDataPoint(lr=1e-3, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=loss_only_edp),
        model_params=model.params,
        net_params=model.net_params,
        net_state=model.net.state_dict(),
    )
    assert _best_err(ckpt) == 0.42
    assert _best_err(None) == float("inf")


def test_nn_run_save_tolerates_default_none_idps(tmp_path):
    """NNRun(...).save() with the dataclass-default idps=None must write
    an empty idps.csv instead of raising TypeError, and load back with
    zero idps."""
    from nnx.nn.params.nn_run import NNRun

    net_params, model_params = _make_params()
    run = NNRun(
        net=net_params,
        train=_train_params(None, None, n_epochs=1),
        model=model_params,
    )
    run.save(root=str(tmp_path))
    loaded = NNRun.load(run.id, root=str(tmp_path))
    assert loaded.idps == []
    assert loaded.id == run.id


def test_train_refuses_accidental_run_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, val_loader = _make_tiny_loaders()
    params = _train_params(train_loader, val_loader, n_epochs=1)
    net_params, model_params = _make_params()
    NNModel(net_params=net_params, params=model_params).train(params=params)

    with pytest.raises(FileExistsError, match="overwrite_existing"):
        NNModel(net_params=net_params, params=model_params).train(params=params)


def test_train_overwrite_removes_stale_run_artifacts(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, val_loader = _make_tiny_loaders()
    params = _train_params(train_loader, val_loader, n_epochs=1)
    net_params, model_params = _make_params()
    first = NNModel(net_params=net_params, params=model_params).train(params=params)
    stale = tmp_path / "runs" / first.id / "checkpoints" / "stale.pt"
    stale.write_bytes(b"old run")

    replacement = NNModel(net_params=net_params, params=model_params).train(
        params=replace(params, overwrite_existing=True)
    )

    assert replacement.id == first.id
    assert not stale.exists()


def test_train_rejects_fully_frozen_model():
    """freeze('*') then train() previously died mid-loop with torch's
    raw 'element 0 of tensors does not require grad' — the boundary now
    names the actual cause."""
    import pytest

    from nnx.finetune import freeze

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    freeze(model.net, "*")
    train_loader, _ = _make_tiny_loaders()
    with pytest.raises(ValueError, match="no trainable parameters"):
        model.train(params=_train_params(train_loader, None, n_epochs=1))


def test_nn_run_load_names_the_corrupt_file(tmp_path, monkeypatch):
    """Malformed-artifact errors must point at the file that's actually
    broken: a dropped idps.csv column must not be blamed on run.yaml."""
    import pytest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=_train_params(train_loader, None, n_epochs=1))
    run_dir = tmp_path / "runs" / run.id

    # Drop a CSV column → error names idps.csv.
    import pandas as pd

    from nnx.nn.params.nn_run import NNRun

    csv_path = run_dir / "idps.csv"
    df = pd.read_csv(csv_path)
    df.drop(columns=["lr"]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="idps.csv"):
        NNRun.load(run.id)
    df.to_csv(csv_path, index=False)  # restore

    # Zero-byte idps.csv (external truncation — our own writes always
    # emit at least the frame header) → error names idps.csv instead of
    # pandas' context-free EmptyDataError.
    csv_text = csv_path.read_text(encoding="utf-8")
    csv_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="idps.csv"):
        NNRun.load(run.id)
    csv_path.write_text(csv_text, encoding="utf-8")  # restore

    # Drop a run.yaml key → error names run.yaml.
    import yaml

    yaml_path = run_dir / "run.yaml"
    rep = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    del rep["net"]
    yaml_path.write_text(yaml.safe_dump(rep, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="run.yaml"):
        NNRun.load(run.id)


def test_nn_run_load_rejects_empty_run_yaml(tmp_path, monkeypatch):
    """An empty / truncated-to-zero run.yaml safe_loads to None — the
    error must name the file instead of a bare AttributeError."""
    import pytest

    from nnx.nn.params.nn_run import NNRun

    monkeypatch.chdir(tmp_path)
    run_id = "a" * 32
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.yaml").write_text("", encoding="utf-8")
    (run_dir / "idps.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a mapping"):
        NNRun.load(run_id)


def test_nn_run_load_truncates_history_beyond_last_commit(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    assert run.idps
    speculative = replace(run.idps[-1], epoch_idx=99, iter_idx=999)
    run.with_idps([*run.idps, speculative]).save(update_best=False)

    loaded = NNRun.load(run.id)
    assert loaded.idps
    assert max(idp.epoch_idx for idp in loaded.idps) == 0
    assert all(idp.iter_idx != 999 for idp in loaded.idps)


def test_nn_run_load_rejects_empty_last_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    last = tmp_path / "runs" / run.id / "checkpoints" / "last.pt"
    last.write_bytes(b"")

    with pytest.raises(ValueError, match="malformed LAST checkpoint"):
        NNRun.load(run.id)


def test_train_salt_wires_into_run_identity(tmp_path, monkeypatch):
    """End-to-end wiring for NNModel.train(salt=...): the salt surfaces on
    the returned NNRun, distinct salts hash otherwise-identical (model, net,
    train) configs to distinct run.ids, and the default (no salt) leaves
    run.salt is None. Companion to the NNRun-constructor-level
    test_nn_run_salt_distinguishes_identical_configs in test_params_round_trip.py,
    exercising the full train() path instead."""
    monkeypatch.chdir(tmp_path)

    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    params = _train_params(train_loader, None, n_epochs=1)

    # salt="exp-42" is folded into the run and surfaces on the returned NNRun.
    run_a = NNModel(net_params=net_params, params=model_params).train(params=params, salt="exp-42")
    assert run_a.salt == "exp-42"

    # Same (net, model, train) but a different salt hashes to a different run.id.
    run_b = NNModel(net_params=net_params, params=model_params).train(params=params, salt="exp-99")
    assert run_b.salt == "exp-99"
    assert run_a.id != run_b.id

    # No salt kwarg → run.salt is None (the omit-when-default baseline).
    run_c = NNModel(net_params=net_params, params=model_params).train(params=params)
    assert run_c.salt is None
    assert run_c.id not in {run_a.id, run_b.id}


def test_legacy_nan_scored_best_recovers_when_finite_candidate_saved(tmp_path):
    """FIX-009: a BEST checkpoint written before the finite-only resolver
    may carry a NaN error and had frozen `runs/best` forever (`x < nan`
    is always False). It must now compare as *unavailable* (+inf) so a
    later finite run takes the pointer, while its own payload keeps the
    raw NaN observation. All-None compatibility checkpoints stay
    unavailable baselines too."""
    import math

    from nnx import NNEvaluationDataPoint, NNIterationDataPoint
    from nnx.nn.params.nn_run import _best_err, _read_best_pointer

    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    root = str(tmp_path)

    def _run_with_best(salt: str, error, loss=None) -> NNRun:
        edp = NNEvaluationDataPoint(accuracy=0.0, f1=0.0, recall=0.0, precision=0.0, loss=loss, error=error)
        idp = NNIterationDataPoint(lr=1e-3, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=edp)
        run = NNRun(net=net_params, train=_train_params(None, None, n_epochs=1), model=model_params, salt=salt)
        run = run.with_idps([idp])
        NNCheckpoint(idp=idp, model_params=model_params, net_params=net_params, net_state=model.net.state_dict()).save(
            run=run.id, type=Checkpoints.BEST, root=root
        )
        run.save(root=root)
        return run

    best_pointer = os.path.join(root, "runs", "best")
    legacy = _run_with_best("legacy", error=float("nan"))
    assert _read_best_pointer(best_pointer) == legacy.id
    legacy_best = NNCheckpoint.load(run=legacy.id, type=Checkpoints.BEST, root=root)
    assert legacy_best is not None
    assert _best_err(legacy_best) == float("inf")

    finite = _run_with_best("finite", error=0.3)
    assert _read_best_pointer(best_pointer) == finite.id

    legacy_best_after = NNCheckpoint.load(run=legacy.id, type=Checkpoints.BEST, root=root)
    assert legacy_best_after is not None and math.isnan(legacy_best_after.idp.train_edp.error)

    no_signal = NNCheckpoint(
        idp=NNIterationDataPoint(
            lr=1e-3,
            iter_idx=0,
            epoch_idx=0,
            batch_idx=0,
            train_edp=NNEvaluationDataPoint(accuracy=0.0, f1=0.0, recall=0.0, precision=0.0),
        ),
        model_params=model_params,
        net_params=net_params,
        net_state=model.net.state_dict(),
    )
    assert _best_err(no_signal) == float("inf")


def test_missing_probe_then_first_train_keeps_overwrite_protection(tmp_path, monkeypatch):
    """FIX-007 end to end: probing a prospective run ID for training state
    before the first fit must not reserve the run, so the first train()
    succeeds with `overwrite_existing=False`; the real run directory is
    then protected as before, and a missing resume source is rejected
    without acquiring a run directory or moving the best pointer."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    X = torch.randn(16, 8)
    y = torch.randint(0, 3, (16,))
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)
    net_params, model_params = _make_params()
    params = _train_params(loader, None, n_epochs=1)
    prospective_id = NNRun(net=net_params, train=params, model=model_params).id

    assert NNCheckpoint.load_training_state(run=prospective_id, type=Checkpoints.LAST) is None
    assert NNCheckpoint.load_optimizer_state(run=prospective_id, type=Checkpoints.LAST) is None
    assert NNCheckpoint.load_with_training_state(run=prospective_id, type=Checkpoints.LAST) == (None, None)
    assert not (tmp_path / "runs" / prospective_id).exists()

    model = NNModel(net_params=net_params, params=model_params)
    run = model.train(params=params)
    assert run.id == prospective_id
    last, state = NNCheckpoint.load_with_training_state(run=run.id, type=Checkpoints.LAST)
    assert last is not None and state is not None and last.idp.epoch_idx == 0

    # The real run directory stays protected from accidental overwrite.
    with pytest.raises(FileExistsError, match="already exists"):
        NNModel(net_params=net_params, params=model_params).train(params=params)

    # A missing resume source is rejected without reserving its directory
    # or touching the best pointer.
    best_before = _read_best_pointer(str(tmp_path / "runs" / "best"))
    missing = "0" * 32
    with pytest.raises(ValueError):
        NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=loader,
                val_loader=None,
                optim=params.optim,
                scheduler=params.scheduler,
                resume_from_run_id=missing,
                resume_from_checkpoint="last",
            )
        )
    assert not (tmp_path / "runs" / missing).exists()
    assert _read_best_pointer(str(tmp_path / "runs" / "best")) == best_before == run.id


# --- FIX-008: best-pointer re-election ------------------------------------


def _completed_run(
    model, salt: str, error, *, save_best: bool = True, save_last: bool = True, update_best: bool = True
):
    """A committed tiny run (history + LAST + BEST) scored by `error`.
    Writes under the current working directory's runs/."""
    from nnx import NNEvaluationDataPoint, NNIterationDataPoint

    edp = NNEvaluationDataPoint(f1=0.0, recall=0.0, accuracy=0.0, precision=0.0, loss=1.0, error=error)
    idp = NNIterationDataPoint(lr=0.01, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=edp)
    run = NNRun(net=model.net_params, model=model.params, train=NNTrainParams(n_epochs=1), salt=salt, idps=[idp])
    checkpoint = NNCheckpoint(
        net_params=model.net_params, model_params=model.params, net_state=model.net.state_dict(), idp=idp
    )
    if save_last:
        checkpoint.save(run=run.id, type=Checkpoints.LAST)
    if save_best:
        checkpoint.save(run=run.id, type=Checkpoints.BEST)
    return run.save(update_best=update_best)


@pytest.fixture(params=["symlink", "pointer_file"])
def best_pointer_mode(request, monkeypatch):
    if request.param == "pointer_file":
        from nnx.nn.params import nn_run as nn_run_mod

        def _raise(*a, **kw):
            raise OSError("symlink not supported (simulated)")

        monkeypatch.setattr(nn_run_mod.os, "symlink", _raise)
    return request.param


def test_best_re_elected_after_best_overwrite(tmp_path, monkeypatch, best_pointer_mode):
    """FIX-008: overwriting the current best must re-elect the best
    surviving committed run instead of comparing the replacement with
    itself. A better replacement keeps the slot; overwriting a non-best
    run leaves the pointer alone."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    best = str(tmp_path / "runs" / "best")

    a = _completed_run(model, "A", 0.1)
    b = _completed_run(model, "B", 0.2)
    assert _read_best_pointer(best) == a.id

    with a.writable_lease(overwrite=True):
        _completed_run(model, "A", 0.9)
    assert _read_best_pointer(best) == b.id

    with a.writable_lease(overwrite=True):
        _completed_run(model, "A", 0.05)
    assert _read_best_pointer(best) == a.id

    with b.writable_lease(overwrite=True):
        _completed_run(model, "B", 0.3)
    assert _read_best_pointer(best) == a.id


def test_best_id_reads_the_best_pointer_in_both_layouts(tmp_path, monkeypatch, best_pointer_mode):
    """#570: `NNRun.best_id` is the public read of `runs/best`, for the
    symlink and for the POINTER.txt directory written where symlinks fail
    (Windows without developer mode). No pointer, or one naming a deleted
    run, reads as None."""
    import shutil

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    best = tmp_path / "runs" / "best"

    assert NNRun.best_id() is None  # no runs/ yet
    a = _completed_run(model, "A", 0.1)
    b = _completed_run(model, "B", 0.2)
    assert os.path.islink(best) == (best_pointer_mode == "symlink")
    assert (best / "POINTER.txt").is_file() == (best_pointer_mode == "pointer_file")
    assert NNRun.best_id() == a.id
    assert NNRun.best_id(root=str(tmp_path)) == a.id
    assert NNRun.best_id(root=str(tmp_path / "elsewhere")) is None

    with a.writable_lease(overwrite=True):
        _completed_run(model, "A", 0.9)
    assert NNRun.best_id() == b.id

    shutil.rmtree(tmp_path / "runs" / b.id)  # the pointer now names a deleted run
    assert NNRun.best_id() is None


@pytest.mark.parametrize("layout", ["symlink", "pointer_file"])
@pytest.mark.parametrize("target", ["..", ".", "best", ".leases", "notarun"])
def test_best_id_reads_a_pointer_naming_no_run_as_none(tmp_path, layout, target):
    """#570: a damaged or hand-edited `runs/best` that names something other
    than a run (a dot-name, the pointer itself, or a directory without
    `run.yaml`) reads as None, by the rule `NNRun.all` and the election use."""
    if layout == "symlink" and not hasattr(os, "symlink"):
        pytest.skip("symlinks unavailable")
    runs = tmp_path / "runs"
    (runs / ".leases").mkdir(parents=True)
    (runs / "notarun").mkdir()
    best = runs / "best"
    if layout == "symlink":
        os.symlink(target, best, target_is_directory=True)
    else:
        best.mkdir()
        (best / "POINTER.txt").write_text(target, encoding="utf-8")
    assert NNRun.best_id(root=str(tmp_path)) is None


def test_load_best_follows_the_best_pointer_in_both_layouts(tmp_path, monkeypatch, best_pointer_mode):
    """`NNRun.load("best")` and `NNCheckpoint.load(run="best")` load the run
    `NNRun.best_id` names, through the symlink and through the POINTER.txt
    directory written where symlinks fail (Windows without developer mode),
    with and without `root=`."""
    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    a = _completed_run(model, "A", 0.1)
    b = _completed_run(model, "B", 0.2)
    assert (tmp_path / "runs" / "best" / "POINTER.txt").is_file() == (best_pointer_mode == "pointer_file")

    for root in (None, str(tmp_path)):
        assert NNRun.load("best", root=root).id == NNRun.best_id(root) == a.id
        checkpoint = NNCheckpoint.load(run="best", type=Checkpoints.BEST, root=root)
        assert checkpoint is not None and checkpoint.idp.train_edp.error == 0.1

    with a.writable_lease(overwrite=True):
        _completed_run(model, "A", 0.9)
    assert NNRun.load("best").id == b.id
    assert NNCheckpoint.load(run="best", type=Checkpoints.LAST).idp.train_edp.error == 0.2


@pytest.mark.parametrize("layout", ["absent", "symlink", "pointer_file"])
@pytest.mark.parametrize("target", ["..", ".", "best", ".leases", "notarun", "deleted"])
def test_load_best_refuses_a_pointer_naming_no_run(tmp_path, layout, target):
    """With no `runs/best`, or one naming no run (a deleted run, a dot-name,
    `..`, the pointer itself, a directory without `run.yaml`),
    `NNRun.load("best")` raises `FileNotFoundError` and
    `NNCheckpoint.load(run="best")` returns None, as for any absent run. A
    symlink to `..` used to be followed out of the runs root, to the
    `run.yaml` and `checkpoints/` beside `runs/`."""
    from nnx import NNEvaluationDataPoint, NNIterationDataPoint

    if layout == "absent" and target != "..":
        pytest.skip("one absent-pointer case is enough")
    if layout == "symlink" and not hasattr(os, "symlink"):
        pytest.skip("symlinks unavailable")
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    runs = tmp_path / "runs"
    (runs / ".leases").mkdir(parents=True)
    (runs / "notarun").mkdir()
    # What a pointer to ".." reached: a run.yaml and a BEST beside runs/.
    (tmp_path / "run.yaml").write_text("not: a run\n", encoding="utf-8")
    edp = NNEvaluationDataPoint(f1=0.0, recall=0.0, accuracy=0.0, precision=0.0, loss=1.0, error=0.5)
    NNCheckpoint(
        net_params=model.net_params,
        model_params=model.params,
        net_state=model.net.state_dict(),
        idp=NNIterationDataPoint(lr=0.01, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=edp),
    ).save(run="outside", type=Checkpoints.BEST, root=str(tmp_path / "scratch"))
    os.replace(tmp_path / "scratch" / "runs" / "outside" / "checkpoints", tmp_path / "checkpoints")
    best = runs / "best"
    if layout == "symlink":
        os.symlink(target, best, target_is_directory=True)
    elif layout == "pointer_file":
        best.mkdir()
        (best / "POINTER.txt").write_text(target, encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="runs/best"):
        NNRun.load("best", root=str(tmp_path))
    assert NNCheckpoint.load(run="best", type=Checkpoints.BEST, root=str(tmp_path)) is None


@pytest.mark.parametrize(
    "entry_point",
    ["absent pointer", "dangling pointer", "ineligible incumbent", "saver turned ineligible", "overwrite"],
)
def test_a_stale_best_tmp_is_never_elected(tmp_path, monkeypatch, entry_point):
    """FIX-055 (#522): an interrupt inside `_point_best` (between its
    symlink and its rename) strands `runs/best.tmp`, an alias of the run it
    was publishing. No election may pick the alias: on a tie it sorted
    before its target and won, and publishing it removed the stale temp,
    leaving `runs/best -> best.tmp` dangling."""
    from nnx.nn.params.nn_run import _point_best, _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    best = str(tmp_path / "runs" / "best")

    def run_id(salt: str) -> str:
        return NNRun(net=model.net_params, model=model.params, train=NNTrainParams(n_epochs=1), salt=salt).id

    # A winner whose id sorts after "best.tmp" (about 1 in 4 ids), so the
    # alias came first in the election's sorted scan and won the tie.
    x_salt = next(f"X{i}" for i in range(100) if run_id(f"X{i}") > "best.tmp")
    x = _completed_run(model, x_salt, 0.1)
    y = _completed_run(model, "Y", 0.5)
    if entry_point == "absent pointer":
        os.remove(best)
    elif entry_point == "dangling pointer":
        os.remove(best)
        os.symlink("gone", best, target_is_directory=True)
    elif entry_point == "ineligible incumbent":
        z = _completed_run(model, "Z", 0.05)
        assert _read_best_pointer(best) == z.id
        os.remove(tmp_path / "runs" / z.id / "checkpoints" / "best.pt")
    else:  # the saver (or the run being overwritten) owns the pointer
        _point_best(best, str(tmp_path / "runs" / y.id))
        if entry_point == "saver turned ineligible":
            os.remove(tmp_path / "runs" / y.id / "checkpoints" / "best.pt")
    os.symlink(x.id, str(tmp_path / "runs" / "best.tmp"), target_is_directory=True)

    if entry_point == "overwrite":
        y.ensure_writable(overwrite=True)
    else:
        y.save()
    assert _read_best_pointer(best) == x.id
    assert os.path.isfile(os.path.join(best, "run.yaml"))  # resolves: never dangling


def test_failed_best_overwrite_leaves_valid_survivor(tmp_path, monkeypatch):
    """A failed overwrite of the winner (before any replacement commit)
    must leave the best surviving run selected, never the emptied
    reservation."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    best = str(tmp_path / "runs" / "best")

    a = _completed_run(model, "A", 0.1)
    b = _completed_run(model, "B", 0.2)
    with pytest.raises(RuntimeError, match="replacement crashed"):
        with a.writable_lease(overwrite=True):
            assert _read_best_pointer(best) == b.id  # re-elected before the replacement is exposed
            raise RuntimeError("replacement crashed")
    assert _read_best_pointer(best) == b.id
    assert not (tmp_path / "runs" / a.id).exists()


def test_a_save_without_a_pointer_wins_a_tie_against_a_smaller_run_id(tmp_path, monkeypatch):
    from nnx.nn.params.nn_run import _elect_best, _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    smaller, larger = sorted((_completed_run(model, salt, 0.1) for salt in ("A", "B")), key=lambda run: run.id)
    assert _elect_best("runs", None) == smaller.id
    best = tmp_path / "runs" / "best"
    best.unlink()
    larger.save()
    assert _read_best_pointer(str(best)) == larger.id


def test_incomplete_replacement_save_cannot_recreate_best(tmp_path, monkeypatch):
    """Overwrite the sole winner, let re-election leave no pointer, save
    the replacement's history BEFORE its BEST exists, then fail: no best
    pointer may appear. With a valid survivor, the survivor stays."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    best = str(tmp_path / "runs" / "best")

    a = _completed_run(model, "A", 0.1)
    assert _read_best_pointer(best) == a.id
    with pytest.raises(RuntimeError):
        with a.writable_lease(overwrite=True):
            assert _read_best_pointer(best) is None
            a.with_idps([]).save()  # history only — no BEST checkpoint yet
            assert _read_best_pointer(best) is None
            raise RuntimeError("fit failed before BEST")
    assert _read_best_pointer(best) is None

    b = _completed_run(model, "B", 0.2)
    assert _read_best_pointer(best) == b.id
    with pytest.raises(RuntimeError):
        with b.writable_lease(overwrite=True):
            b.with_idps([]).save()
            raise RuntimeError("fit failed before BEST")
    assert _read_best_pointer(best) is None
    c = _completed_run(model, "C", 0.4)
    assert _read_best_pointer(best) == c.id
    with pytest.raises(RuntimeError):
        with c.writable_lease(overwrite=True):
            c.with_idps([]).save()
            raise RuntimeError("fit failed before BEST")
    # A stale-but-valid earlier survivor would win here; none exists, so no pointer.
    assert _read_best_pointer(best) is None


def test_re_election_ignores_uncommitted_candidates(tmp_path, monkeypatch):
    """Only valid committed artifacts participate: skip `best`, `.leases`,
    bare reservations, malformed run.yaml, missing BEST, and a BEST that
    lies beyond the committed LAST under the history protocol."""
    from nnx.nn.params.nn_run import _HISTORY_PROTOCOL_FILE, _read_best_pointer

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params()
    model = NNModel(net_params=net_params, params=model_params)
    runs = tmp_path / "runs"
    best = str(runs / "best")

    # Decoys score BETTER than every legitimate run but are ineligible.
    # They are saved without touching the pointer so the test exercises
    # the election's own filtering rather than incidental ordering.
    (runs / ".leases").mkdir(parents=True, exist_ok=True)
    (runs / "reservation-only").mkdir()
    malformed = _completed_run(model, "malformed", 0.01, update_best=False)
    (runs / malformed.id / "run.yaml").write_text("- not a mapping\n", encoding="utf-8")
    _completed_run(model, "no-best", 0.02, save_best=False, update_best=False)
    speculative = _completed_run(model, "speculative", 0.03, save_last=False, update_best=False)
    (runs / speculative.id / _HISTORY_PROTOCOL_FILE).write_text("1\n", encoding="utf-8")

    winner = _completed_run(model, "winner", 0.1)
    valid = _completed_run(model, "valid", 0.5)
    assert _read_best_pointer(best) == winner.id

    with winner.writable_lease(overwrite=True):
        assert _read_best_pointer(best) == valid.id
        _completed_run(model, "winner", 0.9)
    assert _read_best_pointer(best) == valid.id


def test_train_overwrite_failure_before_commit_re_elects_survivor(tmp_path, monkeypatch):
    """Through the real training entry point: the old winner is deleted
    before the replacement fit, the replacement fails before its first
    committed checkpoint, and the surviving run becomes best — loadable
    for inference with matching predictions."""
    from dataclasses import replace

    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    best = str(tmp_path / "runs" / "best")

    params_a = _train_params(train_loader, None, n_epochs=1)
    params_b = replace(params_a, data_id="survivor")
    run_a = NNModel(net_params=net_params, params=model_params).train(params=params_a)
    run_b = NNModel(net_params=net_params, params=model_params).train(params=params_b)
    winner_before = _read_best_pointer(best)
    assert winner_before in {run_a.id, run_b.id}
    victim, survivor = (params_a, run_b) if winner_before == run_a.id else (params_b, run_a)

    class FailBeforeCommit(Callback):
        def on_train_begin(self, ctx):
            raise RuntimeError("fail before first commit")

    with pytest.raises(RuntimeError, match="fail before first commit"):
        NNModel(net_params=net_params, params=model_params).train(
            params=replace(victim, overwrite_existing=True), callbacks=[FailBeforeCommit()]
        )
    assert _read_best_pointer(best) == survivor.id

    checkpoint = NNCheckpoint.load(run=_read_best_pointer(best), type=Checkpoints.BEST)
    assert checkpoint is not None
    reconstructed = NNModel.from_checkpoint(checkpoint=checkpoint)
    X = torch.randn(4, 8)
    survivor_best = NNCheckpoint.load(run=survivor.id, type=Checkpoints.BEST)
    assert survivor_best is not None
    expected = NNModel.from_checkpoint(checkpoint=survivor_best).predict(X).logits
    assert np.array_equal(np.asarray(reconstructed.predict(X).logits), np.asarray(expected))


# --- FIX-012: warm resume with iterable / list loaders ---------------------


def _two_class_model() -> NNModel:
    return NNModel(
        net_params=NNParams(input_dim=2, output_dim=2, dropout_prob=0),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def test_list_resume_regression(tmp_path, monkeypatch):
    """FIX-012: a plain list of batches is an accepted train loader; warm
    resume must accept it too (it used to crash on `.num_workers` after
    restoring state) and continue at source epoch + 1."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    loader = [(torch.ones(2, 2), torch.tensor([0, 1]))]
    first = _two_class_model().train(NNTrainParams(n_epochs=1, train_loader=loader))
    resumed = _two_class_model().train(NNTrainParams(n_epochs=1, train_loader=loader, resume_from_run_id=first.id))
    assert resumed.idps[0].epoch_idx == first.idps[-1].epoch_idx + 1


def test_warm_resume_list_loader_matches_uninterrupted(tmp_path, monkeypatch):
    """One saved epoch + one resumed epoch over a re-iterable list must
    equal two uninterrupted epochs from identical initial weights:
    parameters, optimizer state and scheduler state."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    torch.manual_seed(3)
    batches = [(torch.randn(4, 2), torch.tensor([0, 1, 1, 0])), (torch.randn(4, 2), torch.tensor([1, 0, 1, 0]))]
    optim = NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0)
    scheduler = NNSchedulerParams(
        kind=Schedulers.STEP, step_size=1, factor=0.5, min_lr=0.0, patience=0, cooldown=0, threshold=0.0
    )

    torch.manual_seed(7)
    uninterrupted = _two_class_model()
    full_run = uninterrupted.train(
        params=NNTrainParams(n_epochs=2, data_id="full", train_loader=batches, optim=optim, scheduler=scheduler)
    )

    torch.manual_seed(7)
    first_half = _two_class_model()
    first_run = first_half.train(
        params=NNTrainParams(n_epochs=1, data_id="split", train_loader=batches, optim=optim, scheduler=scheduler)
    )
    resumed = _two_class_model()
    resumed_run = resumed.train(
        params=NNTrainParams(
            n_epochs=1,
            data_id="split",
            train_loader=batches,
            optim=optim,
            scheduler=scheduler,
            resume_from_run_id=first_run.id,
        )
    )

    assert resumed_run.idps[0].epoch_idx == 1
    full_state = NNCheckpoint.load_training_state(full_run.id, Checkpoints.LAST)
    resumed_state = NNCheckpoint.load_training_state(resumed_run.id, Checkpoints.LAST)
    assert full_state is not None and resumed_state is not None
    assert resumed_state["completed_epoch"] == full_state["completed_epoch"] == 1
    assert resumed_state["optimizer"]["param_groups"][0]["lr"] == full_state["optimizer"]["param_groups"][0]["lr"]
    assert resumed_state["scheduler"]["last_epoch"] == full_state["scheduler"]["last_epoch"]
    for name, tensor in uninterrupted.net.state_dict().items():
        assert torch.equal(resumed.net.state_dict()[name], tensor), name


def test_resume_warns_only_for_worker_loaders(tmp_path, monkeypatch):
    """The worker-RNG warning must fire for a real DataLoader with
    num_workers > 0 and stay silent for list and zero-worker loaders."""
    import warnings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    X = torch.randn(8, 2)
    y = torch.randint(0, 2, (8,))
    cases = {
        "list": [(X[:4], y[:4]), (X[4:], y[4:])],
        "zero_workers": DataLoader(TensorDataset(X, y), batch_size=4, num_workers=0),
        "workers": DataLoader(TensorDataset(X, y), batch_size=4, num_workers=1),
    }
    for name, loader in cases.items():
        first = _two_class_model().train(NNTrainParams(n_epochs=1, data_id=name, train_loader=loader))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _two_class_model().train(
                NNTrainParams(n_epochs=1, data_id=name, train_loader=loader, resume_from_run_id=first.id)
            )
        worker_warnings = [w for w in caught if "num_workers=0" in str(w.message)]
        if name == "workers":
            assert len(worker_warnings) == 1, name
        else:
            assert not worker_warnings, (name, [str(w.message) for w in caught])


# ---------------------------------------------------------------------------
# FIX-011: the declared PyTorch floor must provide the AMP scaler factory
# ---------------------------------------------------------------------------


def _declared_floor(package: str, block_name: str = "dependencies") -> tuple[int, int]:
    """(major, minor) of ``package>=X.Y`` in pyproject's core ``dependencies``
    or, with ``block_name``, one extra's list (regex over the raw text,
    not tomllib)."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(rf"^{block_name} = \[(.*?)\]", text, re.M | re.S)
    assert block is not None
    requirements = re.findall(r'"([^"]+)"', block.group(1))
    (req,) = [dep for dep in requirements if re.match(rf"{package}(\W|$)", dep)]
    match = re.fullmatch(rf"{package}>=(\d+)\.(\d+)(?:\.\d+)?", req)
    assert match is not None, f"{package} requirement must be a plain floor, got {req!r}"
    return int(match.group(1)), int(match.group(2))


def _torch_floor_from_pyproject() -> tuple[int, int]:
    return _declared_floor("torch")


# The oldest torch / torchvision pair on which the full core suite passes
# (FIX-011; verified on CPU — see docs/external-contracts.md §2.1). torch 2.3
# fails: `torch.is_autocast_enabled(device_type)` (TransformerNN forward),
# SDPA float masks vs half/bf16/double queries, and the weights-only
# unpickling allowlist for the training-state sidecar.
EXPECTED_TORCH_FLOOR = (2, 4)
EXPECTED_TORCHVISION_FLOOR = (0, 19)


def test_declared_torch_floor_provides_torch_amp_grad_scaler():
    """`_build_grad_scaler` calls ``torch.amp.GradScaler("cuda")`` — a symbol
    (and a device-first signature) that exists from PyTorch 2.3. The
    advertised floor must not admit a torch that lacks it (FIX-011)."""
    import inspect

    assert _torch_floor_from_pyproject() >= EXPECTED_TORCH_FLOOR >= (2, 3)
    assert hasattr(torch.amp, "GradScaler")
    first_param = next(iter(inspect.signature(torch.amp.GradScaler).parameters.values()))
    assert first_param.name == "device"
    assert torch.amp.GradScaler("cuda", enabled=False).state_dict() == {}


def test_torchvision_floor_matches_torch_floor():
    """Each torch minor pairs with exactly one torchvision minor (2.4 ↔
    0.19); the two floors must move together and match the verified pair."""
    assert _torch_floor_from_pyproject() == EXPECTED_TORCH_FLOOR
    # torchvision is the `vision` extra (FEAT-031); its floor keeps the pairing.
    assert _declared_floor("torchvision", "vision") == EXPECTED_TORCHVISION_FLOOR


def test_grad_scaler_prefers_modern_factory():
    """CUDA + mixed_precision → exactly ``torch.amp.GradScaler("cuda")``
    (dispatch only — no CUDA tensor is allocated)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    fake = SimpleNamespace(params=SimpleNamespace(mixed_precision=True), device=torch.device("cuda"))
    sentinel = object()
    with patch.object(torch.amp, "GradScaler", return_value=sentinel) as modern:
        assert NNModel._build_grad_scaler(fake) is sentinel  # type: ignore[arg-type]
    modern.assert_called_once_with("cuda")


@pytest.mark.parametrize(
    ("mixed_precision", "device"),
    [(False, "cuda"), (True, "cpu"), (False, "cpu"), (True, "mps")],
)
def test_grad_scaler_disabled_on_cpu_or_without_mixed_precision(mixed_precision, device):
    """No scaler — and no factory call — unless AMP is requested on CUDA."""
    from types import SimpleNamespace
    from unittest.mock import patch

    fake = SimpleNamespace(params=SimpleNamespace(mixed_precision=mixed_precision), device=torch.device(device))
    with patch.object(torch.amp, "GradScaler") as modern:
        assert NNModel._build_grad_scaler(fake) is None  # type: ignore[arg-type]
    modern.assert_not_called()


# --- FEAT-005: component state is tied to one checkpoint generation --------


class _EpochCounter(Callback):
    """A callback component whose state is the number of finished epochs."""

    def __init__(self):
        self.epochs = 0

    def component_spec(self):
        from nnx import ComponentSpec

        return ComponentSpec("epoch_counter")

    def component_state(self):
        return {"epochs": self.epochs}

    def load_component_state(self, state, *, version):
        self.epochs = state["epochs"]

    def on_epoch_end(self, ctx):
        self.epochs += 1


def _component_epochs(state) -> int:
    return state["components"]["epoch_counter"]["state"]["epochs"]


@pytest.mark.parametrize("fail_at", ["checkpoint", "compat-sidecar"])
def test_component_state_never_mixes_checkpoint_generations(tmp_path, monkeypatch, fail_at):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=2), callbacks=[_EpochCounter()]
    )
    checkpoint, state = NNCheckpoint.load_with_training_state(run.id, Checkpoints.LAST)
    assert checkpoint is not None and state is not None
    assert checkpoint.idp.epoch_idx == 1 and _component_epochs(state) == 2

    newer = replace(checkpoint, idp=replace(checkpoint.idp, epoch_idx=7))
    original_replace = os.replace
    suffix = "last.pt" if fail_at == "checkpoint" else "last.pt.opt.pt"

    def interrupted(src, dst):
        if os.fspath(dst).endswith(os.sep + suffix):
            raise KeyboardInterrupt
        original_replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        newer.save(
            run.id,
            Checkpoints.LAST,
            optimizer_state=state["optimizer"],
            components={"epoch_counter": {"version": 1, "required": True, "state": {"epochs": 99}}},
        )
    monkeypatch.setattr(os, "replace", original_replace)

    reloaded, reloaded_state = NNCheckpoint.load_with_training_state(run.id, Checkpoints.LAST)
    assert reloaded is not None and reloaded_state is not None
    # Either the old pair or the new pair — never a model from one generation
    # with component state from the other.
    expected = (1, 2) if fail_at == "checkpoint" else (7, 99)
    assert (reloaded.idp.epoch_idx, _component_epochs(reloaded_state)) == expected


def test_legacy_sidecars_without_component_state_resume_with_fresh_components(tmp_path, monkeypatch):
    from nnx.nn.callbacks import EarlyStopping

    monkeypatch.chdir(tmp_path)
    train_loader, val_loader = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, val_loader, n_epochs=1), callbacks=[EarlyStopping()]
    )
    checkpoint = NNCheckpoint.load(run.id, Checkpoints.LAST)
    assert checkpoint is not None
    sidecar = tmp_path / "runs" / run.id / "checkpoints" / f"last.pt.opt.{checkpoint.training_state_id}.pt"
    state = torch.load(sidecar, weights_only=True)
    for key in ("components", "optimizers", "optimizer_types", "schedulers", "scheduler_types"):
        state.pop(key)
    state["nnx_training_state_version"] = 3  # as written before FEAT-005
    torch.save(state, sidecar)
    (sidecar.parent / "last.pt.manifest.json").unlink()  # legacy checkpoints carry no manifest (#394)

    resumed_params = _train_params(train_loader, val_loader, n_epochs=1)
    from dataclasses import replace

    with pytest.warns(RuntimeWarning, match="predates component state"):
        resumed = NNModel(net_params=net_params, params=model_params).train(
            params=replace(resumed_params, resume_from_run_id=run.id), callbacks=[EarlyStopping()]
        )
    assert resumed.resume_status is not None
    assert resumed.resume_status.mode == "stateful" and resumed.resume_status.fresh_components == ("early_stopping",)


def test_a_failing_component_restore_rolls_back_the_model_and_every_component(tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import ComponentSpec

    class Flaky:
        def __init__(self, name, fail):
            self.spec, self.value, self.fail = ComponentSpec(name), 0, fail

        def component_spec(self):
            return self.spec

        def component_state(self):
            return {"value": self.value}

        def load_component_state(self, state, *, version):
            self.value = state["value"]
            if self.fail:
                self.fail = False
                raise RuntimeError(f"{self.spec.name} load failed")

    class Bump(Callback):
        def __init__(self, components):
            self.components = components

        def on_epoch_end(self, ctx):
            for component in self.components:
                component.value += 1

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    original = [Flaky("first", False), Flaky("second", False)]
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1), callbacks=[Bump(original)], components=original
    )

    model = NNModel(net_params=net_params, params=model_params)
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    fresh = [Flaky("first", False), Flaky("second", True)]
    fresh[0].value, fresh[1].value = -5, -6
    with pytest.raises(RuntimeError, match="second load failed"):
        model.train(
            params=replace(_train_params(train_loader, None, n_epochs=1), resume_from_run_id=run.id),
            components=fresh,
        )
    assert [c.value for c in fresh] == [-5, -6]  # each equals its pre-call snapshot
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_a_missing_required_component_fails_before_anything_is_restored(tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import ComponentRestoreError

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    model = NNModel(net_params=net_params, params=model_params)
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(ComponentRestoreError, match="missing required component 'epoch_counter'"):
        model.train(
            params=replace(_train_params(train_loader, None, n_epochs=1), resume_from_run_id=run.id),
            components=[_EpochCounter()],
        )
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_weights_only_resume_needs_no_shared_one_cycle_horizon(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1)
    )
    one_cycle = NNSchedulerParams(
        kind=Schedulers.ONE_CYCLE,
        max_lr=0.1,
        total_steps=None,
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
    )
    base = replace(_train_params(train_loader, None, n_epochs=2), scheduler=one_cycle, resume_from_run_id=run.id)
    with pytest.raises(ValueError, match="requires scheduler.total_steps"):
        NNModel(net_params=net_params, params=model_params).train(params=base)
    # A weights-only warm start builds a fresh schedule over its own epochs.
    warm = NNModel(net_params=net_params, params=model_params).train(params=replace(base, resume_mode="weights_only"))
    assert warm.resume_status is not None and warm.resume_status.mode == "weights_only"
    assert [idp.epoch_idx for idp in warm.idps][-1] == 2


def test_resume_checkpoint_names_keep_the_tag_typo_error():
    from nnx.nn.nn_model import _resume_checkpoint_type

    assert _resume_checkpoint_type("last") is Checkpoints.LAST
    assert _resume_checkpoint_type("custom_e3") == "custom_e3"  # a ModelCheckpoint file stem
    for typo in ("LAST", "Best", "custom", "custom_e", "../last"):
        with pytest.raises(ValueError, match="must be a Checkpoints tag .* or a ModelCheckpoint file stem"):
            _resume_checkpoint_type(typo)


def test_early_stopping_monitor_mismatch_fails_before_any_callback_or_restore(tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import ComponentRestoreError
    from nnx.nn.callbacks import EarlyStopping

    class Spy(Callback):
        begun = False

        def on_train_begin(self, ctx):
            Spy.begun = True

    monkeypatch.chdir(tmp_path)
    train_loader, val_loader = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, val_loader, n_epochs=1), callbacks=[EarlyStopping(monitor="val_edp.loss")]
    )
    model = NNModel(net_params=net_params, params=model_params)
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(ComponentRestoreError, match="monitor='val_edp.loss'.*monitor='val_edp.error'"):
        model.train(
            params=replace(_train_params(train_loader, val_loader, n_epochs=1), resume_from_run_id=run.id),
            callbacks=[Spy(), EarlyStopping(monitor="val_edp.error")],
        )
    assert Spy.begun is False
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_a_reset_hook_that_changes_the_network_does_not_mask_a_failed_restore(tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import ComponentSpec

    class Breaks:
        def component_spec(self):
            return ComponentSpec("breaks")

        def component_state(self):
            return {"ok": True}

        def load_component_state(self, state, *, version):
            raise RuntimeError("breaks cannot load")

    class Rewire(Callback):
        """Swaps a layer at on_train_begin, as QAT preparation does."""

        def on_train_begin(self, ctx):
            ctx.model.net.layers[0] = torch.nn.Sequential(ctx.model.net.layers[0])

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, model_params = _make_params()
    run = NNModel(net_params=net_params, params=model_params).train(
        params=_train_params(train_loader, None, n_epochs=1), components=[Breaks()]
    )
    model = NNModel(net_params=net_params, params=model_params)
    with pytest.warns(RuntimeWarning, match="model could not be rolled back"):
        with pytest.raises(RuntimeError, match="breaks cannot load"):
            model.train(
                params=replace(_train_params(train_loader, None, n_epochs=1), resume_from_run_id=run.id),
                callbacks=[Rewire()],
                components=[Breaks()],
            )


class _CustomEncoder(torch.nn.Module):
    """A caller-defined encoder + head (FEAT-006): dropout exercises the RNG
    state a resume restores."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.Linear(8, width), torch.nn.ReLU(), torch.nn.Dropout(0.2))
        self.head = torch.nn.Linear(width, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def test_registered_custom_encoder_saves_reloads_and_resumes_like_the_continuous_run(tmp_path, monkeypatch):
    from nnx import ModelSpec, register_model_factory, unregister_model_factory
    from nnx.nn.callbacks import EarlyStopping

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    register_model_factory("tests.custom_encoder", 1, lambda config: _CustomEncoder(**config))
    try:
        base_loader, val_loader = _make_tiny_loaders()
        spec = ModelSpec("tests.custom_encoder", 1, {"width": 16}, seed=5)
        model_params = NNModelParams(net=spec, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)

        def loader(seed: int) -> DataLoader:
            return DataLoader(
                base_loader.dataset, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(seed)
            )

        def params(n_epochs: int, data_id: str, train_loader: DataLoader, **resume) -> NNTrainParams:
            return NNTrainParams(
                n_epochs=n_epochs,
                data_id=data_id,
                train_loader=train_loader,
                val_loader=val_loader,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.9, weight_decay=0.0),
                **resume,
            )

        def stopper() -> EarlyStopping:
            return EarlyStopping(monitor="val_edp.error", patience=10)  # checkpointed component state

        torch.manual_seed(7)
        continuous = NNModel(params=model_params)
        continuous.train(params=params(4, "full", loader(1234)), callbacks=[stopper()])

        torch.manual_seed(7)
        first = NNModel(params=model_params)
        first_run = first.train(params=params(2, "split", loader(1234)), callbacks=[stopper()])
        resumed = NNModel(params=model_params)
        resumed_run = resumed.train(
            params=params(2, "split", loader(9999), resume_from_run_id=first_run.id), callbacks=[stopper()]
        )

        assert resumed_run.resume_status is not None and resumed_run.resume_status.mode == "stateful"
        assert "early_stopping" in resumed_run.resume_status.restored_components
        assert resumed_run.idps[0].epoch_idx == 2
        for name, tensor in continuous.net.state_dict().items():
            torch.testing.assert_close(resumed.net.state_dict()[name], tensor, rtol=0, atol=0, msg=name)

        checkpoint = NNCheckpoint.load(run=resumed_run.id, type=Checkpoints.LAST)
        assert checkpoint is not None and checkpoint.net_params is None and checkpoint.model_params.net == spec
        reloaded = NNModel.from_checkpoint(checkpoint)
        X = torch.randn(6, 8)
        np.testing.assert_array_equal(reloaded.predict(X).logits, resumed.predict(X).logits)
        assert NNRun.load(resumed_run.id).model.net == spec
    finally:
        unregister_model_factory("tests.custom_encoder", 1)


# --- FEAT-028: the precision policy through checkpoints and resumes ---------


def _precision_params(precision):
    from dataclasses import replace as _replace

    net_params, model_params = _make_params()
    return net_params, _replace(model_params, precision=precision)


def test_the_precision_policy_round_trips_checkpoints_and_a_strict_resume_refuses_another(tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import PrecisionPolicy

    monkeypatch.chdir(tmp_path)
    train_loader, _ = _make_tiny_loaders()
    net_params, bf16_params = _precision_params(PrecisionPolicy("bf16"))
    parent = NNModel(net_params=net_params, params=bf16_params).train(params=_train_params(train_loader, None, 1))
    checkpoint = NNCheckpoint.load(parent.id, Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.model_params.precision == PrecisionPolicy("bf16")
    state = NNCheckpoint.load_training_state(parent.id, Checkpoints.LAST)
    assert state is not None and state["precision"]["effective"] == "bf16" and state["scaler"] is None

    resume = replace(_train_params(train_loader, None, 1), resume_from_run_id=parent.id)
    fp32_model = NNModel(net_params=net_params, params=_make_params()[1])
    before = {key: value.clone() for key, value in fp32_model.net.state_dict().items()}
    with pytest.raises(
        ValueError, match="resume precision mismatch: the checkpoint trained in bf16, this run resolves fp32"
    ):
        fp32_model.train(params=resume)
    assert all(torch.equal(before[key], value) for key, value in fp32_model.net.state_dict().items())  # untouched

    resumed = NNModel(net_params=net_params, params=bf16_params).train(params=resume)
    assert resumed.resume_status is not None and resumed.resume_status.mode == "stateful"
    # A labelled warm start (weights only) may switch precision.
    switched = NNModel(net_params=net_params, params=_make_params()[1]).train(
        params=replace(resume, resume_mode="weights_only")
    )
    assert switched.resume_status is not None and switched.resume_status.mode == "weights_only"
    assert switched.precision is not None and switched.precision.effective == "fp32"


class _CpuScaler:
    """A CPU stand-in for torch.amp.GradScaler with real state (the fp16 cell needs CUDA)."""

    loaded: list = []

    def __init__(self, device="cuda", **kwargs):
        self._scale = 8.0

    def scale(self, tensor):
        return tensor * self._scale

    def unscale_(self, optimizer):
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.grad /= self._scale

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        self._scale *= 2.0

    def get_scale(self):
        return self._scale

    def state_dict(self):
        return {"scale": self._scale}

    def load_state_dict(self, state):
        _CpuScaler.loaded.append(dict(state))
        self._scale = state["scale"]


def test_fp16_scaler_state_round_trips_a_resume(tmp_path, monkeypatch):
    import contextlib
    from dataclasses import replace

    import nnx.precision as precision_module
    from nnx import PrecisionPolicy

    monkeypatch.chdir(tmp_path)
    # CPU simulation of the CUDA fp16 cell: fp16 resolves here, with a stand-in scaler and autocast.
    real = precision_module._unsupported
    monkeypatch.setattr(
        precision_module, "_unsupported", lambda mode, *device: None if mode == "fp16" else real(mode, *device)
    )
    monkeypatch.setattr(torch.amp, "GradScaler", _CpuScaler)
    monkeypatch.setattr(torch, "autocast", lambda device_type, dtype: contextlib.nullcontext())
    _CpuScaler.loaded.clear()
    train_loader, _ = _make_tiny_loaders()
    net_params, fp16_params = _precision_params(PrecisionPolicy("fp16"))
    parent = NNModel(net_params=net_params, params=fp16_params).train(params=_train_params(train_loader, None, 1))
    state = NNCheckpoint.load_training_state(parent.id, Checkpoints.LAST)
    assert state is not None and state["precision"]["effective"] == "fp16" and state["precision"]["grad_scaler"]
    saved_scale = state["scaler"]["scale"]
    assert saved_scale == 8.0 * 2 ** len(train_loader)  # one update per batch
    resume = replace(_train_params(train_loader, None, 1), resume_from_run_id=parent.id)
    NNModel(net_params=net_params, params=fp16_params).train(params=resume)
    assert _CpuScaler.loaded == [{"scale": saved_scale}]  # the scaler continues from the checkpoint


def test_default_step_refuses_a_regression_loss_without_a_task(tmp_path, monkeypatch):
    """The default step scores classification; an MSE model without a task
    fails on its first batch with a hint (not inside scikit-learn's
    metrics), leaves no run behind, and with a regression task trains."""
    from dataclasses import replace

    from nnx import TaskSpec

    monkeypatch.chdir(tmp_path)
    net_params, model_params = _make_params(output_dim=1)
    mse = replace(model_params, loss=Losses.MEAN_SQUARED_ERROR)
    X, y = torch.randn(16, 8), torch.randn(16, 1)
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(X, y)],
        optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
    )
    refused = NNModel(net_params=net_params, params=mse)
    before = {k: v.clone() for k, v in refused.net.state_dict().items()}
    with pytest.raises(ValueError, match="TaskSpec.regression"):
        refused.train(params=params)
    # checked before the backward: the refused batch updated nothing
    assert all(torch.equal(before[k], v) for k, v in refused.net.state_dict().items())
    with pytest.raises(ValueError, match="TaskSpec.regression"):
        refused.evaluate([(X, y)])
    runs = tmp_path / "runs"
    assert not runs.exists() or not [entry for entry in os.listdir(runs) if not entry.startswith(".")]
    with_task = replace(mse, task=TaskSpec.regression(1))
    run = NNModel(net_params=net_params, params=with_task).train(params=params)
    assert run.idps[-1].train_edp.loss is not None


def test_a_damaged_best_incumbent_does_not_fail_a_later_run(tmp_path, monkeypatch):
    """runs/best points at a run whose BEST checkpoint is truncated: a later,
    unrelated train() completes, and the pointer is re-elected among
    eligible runs instead of raising at the very end."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    train_loader, val_loader = _make_tiny_loaders()
    net_params, model_params = _make_params()

    def fit(seed):
        return NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=1,
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0),
            )
        )

    first = fit(0)
    assert _read_best_pointer(os.path.join("runs", "best")) == first.id
    best = tmp_path / "runs" / first.id / "checkpoints" / "best.pt"
    best.write_bytes(best.read_bytes()[: best.stat().st_size // 2])
    second = fit(1)  # used to raise PytorchStreamReader failed reading zip archive
    assert _read_best_pointer(os.path.join("runs", "best")) == second.id


def test_a_one_cycle_run_with_an_unused_warmup_steps_loads_and_stays_best(tmp_path, monkeypatch):
    """#546: a ONE_CYCLE run saved with an unused warmup_steps > total_steps
    (valid on 0.4.1) loads, lists and stays runs/best after a worse run is
    saved, with its id and state() unchanged."""
    from nnx.nn.params.nn_run import _read_best_pointer

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    x = torch.randn(256, 4)
    loader = DataLoader(TensorDataset(x, (x[:, 0] > 0).long()), batch_size=32)
    net_params, model_params = _make_params(input_dim=4, output_dim=2)

    def fit(scheduler, lr, n_epochs=2):
        return NNModel(net_params=net_params, params=model_params).train(
            params=NNTrainParams(
                n_epochs=n_epochs,
                seed=0,
                train_loader=loader,
                val_loader=loader,
                scheduler=scheduler,
                optim=NNOptimParams(name=Optims.SGD, max_lr=lr, momentum=0.9, weight_decay=0.0),
            )
        )

    def err(run_id):
        return NNCheckpoint.load(run=run_id, type=Checkpoints.BEST).idp.val_edp.error

    one_cycle = NNSchedulerParams(
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
        kind=Schedulers.ONE_CYCLE,
        max_lr=0.1,
        total_steps=10,
        warmup_steps=20,
    )
    run = fit(one_cycle, lr=0.1)
    assert _read_best_pointer(os.path.join("runs", "best")) == run.id

    for loaded in (NNRun.load(run.id), NNRun.load("best")):
        assert loaded.id == run.id
        assert loaded.state() == run.state()
        assert loaded.train.scheduler == one_cycle
    assert [(r.id, r.state()) for r in NNRun.all()] == [(run.id, run.state())]

    plateau = NNSchedulerParams(min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0)
    worse = fit(plateau, lr=1e-4, n_epochs=1)
    assert err(worse.id) > err(run.id)
    assert _read_best_pointer(os.path.join("runs", "best")) == run.id
