"""FEAT-151: a microbatch's loss terms are read from the device in one transfer.

The values cached on the terms equal ``float()`` of each numerator bit for bit,
and the recorded training values are unchanged from the per-term read."""

from __future__ import annotations

import pytest
import torch

import nnx._update_engine as engine_module
import nnx.objectives as objectives_module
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
    Optims,
)
from nnx._update_engine import read_numerators
from nnx.objectives import LossTerm, ObjectiveResult, kd_objective, supervised_objective


def test_a_microbatch_s_terms_are_read_in_one_transfer(monkeypatch):
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    result = ObjectiveResult(
        (
            LossTerm("a", x.sum(), 3, "mean"),
            LossTerm("b", (x * x).sum(), 3, "mean", weight=0.5),
            LossTerm("c", x.max(), None, "sum", weight=2.0),
        )
    )
    transfers = []
    to_list = torch.Tensor.tolist
    to_float = torch.Tensor.__float__

    def counting_tolist(self):
        transfers.append(tuple(self.shape))
        return to_list(self)

    def refuse_float(self):
        raise AssertionError("a loss term was read with float() instead of the batched transfer")

    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    monkeypatch.setattr(torch.Tensor, "__float__", refuse_float)
    assert result.loss() == pytest.approx(2.0 + 0.5 * (14.0 / 3) + 2.0 * 3.0)
    assert transfers == [(3,)]
    monkeypatch.setattr(torch.Tensor, "__float__", to_float)
    _ = [term.value for term in result.terms]
    assert transfers == [(3,)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64], ids=str)
def test_batched_reads_equal_float_bit_for_bit(dtype):
    generator = torch.Generator().manual_seed(0)
    values = (torch.randn(64, generator=generator) * 1e3).to(dtype)
    terms = [LossTerm(f"t{i}", values[i], reduction="sum") for i in range(64)]
    read_numerators(terms)
    for term in terms:
        assert term._numerator_value == float(term.numerator)


def test_terms_of_different_dtypes_are_read_per_dtype():
    wide = LossTerm("wide", torch.tensor(0.1, dtype=torch.float64), reduction="sum")
    narrow = LossTerm("narrow", torch.tensor(0.1), reduction="sum")
    read_numerators([wide, narrow])
    assert wide._numerator_value == 0.1
    assert narrow._numerator_value == float(torch.tensor(0.1))


def _linear(output_dim: int = 2, weight=((0.25,), (-0.25,))) -> NNModel:
    model = NNModel(
        net_params=NNParams(
            input_dim=1, output_dim=output_dim, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    with torch.no_grad():
        model.net.layers[0].weight.copy_(torch.tensor(weight))
        model.net.layers[0].bias.zero_()
    return model


def _sgd(accumulate: int = 2) -> NNOptimParams:
    return NNOptimParams(
        name=Optims.SGD,
        max_lr=0.1,
        momentum=0.0,
        weight_decay=0.0,
        accumulate_grad_batches=accumulate,
    )


def _batches():
    generator = torch.Generator().manual_seed(1)
    X = torch.randn(35, 1, generator=generator)
    Y = (X.squeeze(1) > 0).long()
    return [(X[i * 5 : (i + 1) * 5], Y[i * 5 : (i + 1) * 5]) for i in range(7)]


def _records(run) -> list[str]:
    return [repr(getattr(idp.train_edp, name)) for idp in run.idps for name in ("loss", "accuracy", "error")]


def _train(objective, salt: str):
    torch.manual_seed(0)
    model = _linear()
    return model.train(
        params=NNTrainParams(
            n_epochs=2,
            seed=0,
            train_loader=_batches(),
            optim=_sgd(2),
            save_phase_checkpoints=False,
            overwrite_existing=True,
            data_id=salt,
        ),
        objective=objective,
    )


@pytest.mark.parametrize("name", ["kd", "supervised"])
def test_kd_records_are_unchanged(tmp_path, monkeypatch, name):
    """The recorded loss, accuracy and error of a run equal those of the per-term
    ``float()`` path (``read_numerators`` replaced by a no-op for the reference)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    def objective():
        return kd_objective(_linear(weight=((0.6,), (-0.3,))), alpha=0.3) if name == "kd" else supervised_objective()

    monkeypatch.setattr(engine_module, "read_numerators", lambda terms: None)
    monkeypatch.setattr(objectives_module, "read_numerators", lambda terms: None)
    reference = _records(_train(objective(), salt=f"{name}-reference"))
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    assert _records(_train(objective(), salt=f"{name}-batched")) == reference
    assert reference
