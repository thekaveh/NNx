"""FIX-165: each checkpoint writes its training state once. The fixed-name
``<tag>.pt.opt.pt`` alias is a hard link to the generation sidecar, or a
copy where the filesystem refuses hard links."""

from __future__ import annotations

import filecmp
import os
import shutil

import pytest
import torch

from nnx import (
    Activations,
    Checkpoints,
    Devices,
    Losses,
    Nets,
    NNCheckpoint,
    NNModel,
    NNModelParams,
    NNParams,
    NNTrainParams,
)
from nnx.nn.params import nn_checkpoint

_X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
_Y = torch.tensor([0, 1, 1, 0])
_LOADER = [(_X[:2], _Y[:2]), (_X[2:], _Y[2:])]


@pytest.fixture(autouse=True)
def _in_tmp(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _train(n_epochs: int = 1) -> str:
    torch.manual_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=2, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    return model.train(params=NNTrainParams(n_epochs=n_epochs, train_loader=_LOADER)).id


def _pairs(run_id: str) -> dict[str, tuple[str, str]]:
    """{tag: (alias, its one generation sidecar)} for every checkpoint that carries training state."""
    directory = os.path.join("runs", run_id, "checkpoints")
    pairs = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(".pt.opt.pt"):
            checkpoint = os.path.join(directory, name[: -len(".opt.pt")])
            (generation,) = nn_checkpoint._generation_sidecar_paths(checkpoint)
            pairs[name[: -len(".pt.opt.pt")]] = (os.path.join(directory, name), generation)
    return pairs


def test_every_alias_is_a_hard_link_to_its_generation_sidecar():
    pairs = _pairs(_train(n_epochs=2))
    assert {"first", "last", "best"} <= set(pairs)
    for alias, generation in pairs.values():
        assert os.path.samefile(alias, generation)
        assert os.stat(alias).st_nlink == 2


def test_a_resave_relinks_the_alias_and_the_checkpoint_still_resumes():
    run_id = _train(n_epochs=2)  # LAST is saved once per epoch
    alias, generation = _pairs(run_id)["last"]
    assert os.path.samefile(alias, generation)
    checkpoint, state = NNCheckpoint.load_with_training_state(run=run_id, type=Checkpoints.LAST)
    assert generation.endswith(f".opt.{checkpoint.training_state_id}.pt")
    assert state["completed_epoch"] == 1
    assert NNCheckpoint.verify(run_id, Checkpoints.LAST) is not None


def test_where_hard_links_are_refused_the_alias_is_a_copy(monkeypatch):
    def refuse(source, destination):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(nn_checkpoint.os, "link", refuse)
    run_id = _train()
    for alias, generation in _pairs(run_id).values():
        assert not os.path.samefile(alias, generation)
        assert filecmp.cmp(alias, generation, shallow=False)
    assert [name for name in os.listdir(os.path.join("runs", run_id, "checkpoints")) if name.startswith(".")] == []
    _, state = NNCheckpoint.load_with_training_state(run=run_id, type=Checkpoints.LAST)
    assert state["completed_epoch"] == 0


def test_a_checkpoint_written_with_two_separate_files_still_loads():
    run_id = _train()
    alias, generation = _pairs(run_id)["last"]
    os.remove(alias)
    shutil.copyfile(generation, alias)  # the layout every checkpoint had before FIX-165
    _, state = NNCheckpoint.load_with_training_state(run=run_id, type=Checkpoints.LAST)
    assert state["completed_epoch"] == 0
    os.remove(generation)  # the reader falls back to the alias when the generation file is gone
    assert NNCheckpoint.load_training_state(run_id, Checkpoints.LAST)["completed_epoch"] == 0
