"""FEAT-146: the Adam family runs torch's fused kernel where torch has one.

`Optims.ADAM`, `ADAM_AMSGRAD` and `ADAMW` pass `fused=True` when every
parameter sits on a device type with fused kernels (CPU from torch 2.4) and
has a float dtype the kernel takes; otherwise they leave `fused` unset as
before. Run metadata records the choice per optimizer; the run id never
sees it.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import nnx.nn.enum.optims as optims_module
from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNRun,
    NNTrainParams,
    Optims,
    build_optimizer,
)
from nnx.nn.enum.optims import fused_adam_supported, uses_fused

ADAM_FAMILY = [Optims.ADAM, Optims.ADAM_AMSGRAD, Optims.ADAMW]


def _adam(name: Optims, weight_decay: float = 0.0) -> NNOptimParams:
    return NNOptimParams(name=name, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=weight_decay)


def _net(dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 3)).to(dtype)


@pytest.mark.parametrize("name", ADAM_FAMILY, ids=lambda name: name.name)
def test_the_adam_family_is_built_fused_on_cpu(name):
    optimizer = build_optimizer(_net(), _adam(name))
    assert [group["fused"] for group in optimizer.param_groups] == [True]
    assert uses_fused(optimizer)


def test_sgd_and_unsupported_devices_keep_torchs_default(monkeypatch):
    sgd = build_optimizer(_net(), NNOptimParams.builder().sgd(max_lr=1e-2).build())
    assert not uses_fused(sgd)
    assert all(group.get("fused") is None for group in sgd.param_groups)
    monkeypatch.setattr(optims_module, "_fused_device_types", lambda: frozenset({"cuda"}))
    adam = build_optimizer(_net(), _adam(Optims.ADAM))
    assert [group["fused"] for group in adam.param_groups] == [None]
    assert not uses_fused(adam)


def test_fused_adam_supported_checks_every_parameter():
    float_group = {"params": [nn.Parameter(torch.zeros(2))]}
    complex_group = {"params": [nn.Parameter(torch.zeros(2, dtype=torch.complex64))]}
    assert fused_adam_supported([float_group])
    assert not fused_adam_supported([float_group, complex_group])
    assert not fused_adam_supported([{"params": []}])


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float32, 1e-6), (torch.float64, 1e-12)], ids=["float32", "float64"])
@pytest.mark.parametrize("name", ADAM_FAMILY, ids=lambda name: name.name)
def test_fused_steps_stay_within_tolerance_of_the_default(name, dtype, tol, monkeypatch):
    """50 steps through NNx's fused build and through the default build
    (fusion switched off) leave weights equal within ``tol``; the kernels
    round differently, so they are not bit-identical."""

    def fifty_steps() -> torch.Tensor:
        net = _net(dtype)
        optimizer = build_optimizer(net, _adam(name, weight_decay=1e-2))
        generator = torch.Generator().manual_seed(1)
        for _ in range(50):
            x = torch.randn(16, 8, generator=generator).to(dtype)
            y = torch.randint(0, 3, (16,), generator=generator)
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            optimizer.step()
        return torch.cat([param.detach().flatten() for param in net.parameters()])

    fused = fifty_steps()
    monkeypatch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
    default = fifty_steps()
    torch.testing.assert_close(fused, default, atol=tol, rtol=tol)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _train_params(optim: NNOptimParams, n_epochs: int = 1, **extra) -> NNTrainParams:
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(32, 4, generator=generator), torch.randint(0, 2, (32,), generator=generator))
    return NNTrainParams(n_epochs=n_epochs, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim, **extra)


def test_run_metadata_records_the_fused_flag_outside_the_run_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    adam = NNOptimParams.builder().adam(max_lr=1e-2).build()
    fused = _model().train(params=_train_params(adam), salt="fused")
    assert fused.fused_optimizers == {"default": True}
    assert NNRun.load(fused.id).fused_optimizers == {"default": True}
    sgd = _model().train(params=_train_params(NNOptimParams.builder().sgd(max_lr=1e-2).build()))
    assert NNRun.load(sgd.id).fused_optimizers == {"default": False}
    monkeypatch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
    unfused = _model().train(params=_train_params(adam, overwrite_existing=True), salt="fused")
    assert unfused.fused_optimizers == {"default": False}
    assert unfused.id == fused.id


def test_a_resumed_run_keeps_the_implementation_its_checkpoint_used(tmp_path, monkeypatch):
    """load_state_dict restores each group's saved ``fused`` flag, so a run
    saved before FEAT-146 continues unfused, and metadata says so."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    adam = NNOptimParams.builder().adam(max_lr=1e-2).build()
    with monkeypatch.context() as patch:
        patch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
        first = _model().train(params=_train_params(adam, n_epochs=1))
    resumed = _model().train(params=_train_params(adam, n_epochs=2, resume_from_run_id=first.id))
    assert resumed.fused_optimizers == {"default": False}
