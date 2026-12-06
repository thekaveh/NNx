"""FIX-161: the objective is part of the run id."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
from nnx.nn.enum.optims import Optims
from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_run import NNRun
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.objectives import LossTerm, Objective, ObjectiveResult, SupervisedObjective


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


class _FM(Objective):
    """The roadmap study's toy: ``prediction`` changes the loss."""

    def __init__(self, prediction: str, *, with_spec: bool = True) -> None:
        super().__init__()
        self.prediction, self.with_spec = prediction, with_spec

    def spec(self):
        return {"prediction": self.prediction} if self.with_spec else None

    def __call__(self, ctx):
        x, y = ctx.batch
        out = ctx.model.net(x)
        target = y if self.prediction == "velocity" else x[:, :1]
        term = LossTerm("fm", ((out - target) ** 2).sum(), float(x.shape[0]))
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value))


def _train(objective, **kw):
    torch.manual_seed(0)
    model = NNModel(module=nn.Linear(4, 1), params=NNModelParams(device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR))
    data = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    params = NNTrainParams(
        n_epochs=1,
        seed=0,
        train_loader=DataLoader(data, batch_size=8),
        save_phase_checkpoints=False,
        optim=NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.0, weight_decay=0.0),
        **kw,
    )
    return model.train(params=params, objective=objective)


def test_objectives_with_different_specs_get_different_run_ids():
    velocity, x_pred = _train(_FM("velocity")), _train(_FM("x"))
    assert velocity.id != x_pred.id
    assert velocity.state()["objective"] == {"name": f"{__name__}._FM", "spec": {"prediction": "velocity"}}
    assert NNRun.load(velocity.id).id == velocity.id  # run.yaml round-trips the field


def test_an_objective_without_spec_contributes_its_name_only():
    a = _train(_FM("velocity", with_spec=False))
    b = _train(_FM("x", with_spec=False), overwrite_existing=True)
    assert a.id == b.id
    assert a.state()["objective"] == {"name": f"{__name__}._FM"}


def test_a_run_without_objective_has_no_objective_key():
    run = _train(_FM("x"))
    plain = NNRun(train=run.train, model=run.model, net=None)
    assert "objective" not in plain.state() and plain.id != run.id


def test_a_non_json_spec_is_refused():
    class Bad(_FM):
        def spec(self):
            return {"fn": print}

    with pytest.raises(TypeError, match=r"Bad\.spec\(\) must return None or a JSON-like mapping"):
        _train(Bad("x"))


def test_builtin_objective_names_are_bare_and_record_nonfinite():
    from nnx.objectives import _objective_identity

    assert _objective_identity(SupervisedObjective()) == {"name": "SupervisedObjective"}
    assert _objective_identity(SupervisedObjective(nonfinite="skip"))["nonfinite"] == "skip"


def _builtin_objectives():
    from nnx.diffusion.objective import DiffusionObjective
    from nnx.diffusion.schedules import NoiseSchedulers
    from nnx.link_tasks import LinkObjective, LinkSplit, LinkTask
    from nnx.lm_tasks import CausalLMObjective, CausalLMTask
    from nnx.objectives import KDObjective
    from nnx.paradigms.jepa_objective import JEPAObjective
    from nnx.paradigms.offline_distillation import OfflineDistillationObjective
    from nnx.ranking import RankingObjective, RankingTask

    teacher = NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    split = LinkSplit(num_nodes=4, train=((0, 1),), val=((1, 2),), test=((2, 3),))
    return {
        "KDObjective": (KDObjective(teacher, alpha=0.3, temperature=2.0), {"alpha", "temperature"}),
        "DiffusionObjective": (
            DiffusionObjective(NoiseSchedulers.LINEAR(T=10), seed=3),
            {"objective", "loss", "T", "schedule", "seed", "noise_fn"},
        ),
        "JEPAObjective": (
            JEPAObjective(nn.Linear(2, 2), nn.Linear(2, 2), lambda *a: None),
            {"objective", "loss", "ema_momentum", "mask_fn", "predictor"},
        ),
        "OfflineDistillationObjective": (
            OfflineDistillationObjective(schema_digest="sha256:pets-v1", candidates=("cat", "dog"), alpha=1.0),
            {"id", "version", "schema_digest", "alpha", "adapter"},
        ),
        "LinkObjective": (LinkObjective(LinkTask(split, train_negatives=0)), {"task"}),
        "CausalLMObjective": (CausalLMObjective(CausalLMTask(vocab_size=8)), {"task"}),
        "RankingObjective": (RankingObjective(RankingTask(k=(2,), max_relevance=2)), {"task"}),
    }


@pytest.mark.parametrize("name", sorted(_builtin_objectives()))
def test_every_builtin_objective_spec_is_json_like(name):
    from nnx.objectives import _objective_identity

    objective, keys = _builtin_objectives()[name]
    identity = _objective_identity(objective)
    assert identity["name"] == name
    assert set(identity["spec"]) == keys
    json.dumps(identity, allow_nan=False)
