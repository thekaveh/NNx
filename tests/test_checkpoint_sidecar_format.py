"""FEAT-088: the training-state sidecar NNCheckpoint.save writes is an on-disk
format. Its keys, their order and every value that is not a tensor, an RNG
stream or a random id are pinned, for NNModel.train's one optimizer and a
Trainer's named ones, so refactoring how the loops pass that state cannot
change what a resume reads."""

from __future__ import annotations

import pprint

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
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNSchedulerParams,
    NNTrainerParams,
    NNTrainParams,
    Optims,
    Trainer,
    supervised_objective,
)

# Recorded by type only: random ids, RNG streams and states whose layout depends on the torch version or device.
_TYPE_ONLY = {"checkpoint_id", "scheduler", "rng", "model", "scaler", "precision"}
# Recorded by their top-level keys only: they hold tensors.
_KEYS_ONLY = {"optimizer", "optimizers", "schedulers", "components"}
_X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
_Y = torch.tensor([0, 1, 1, 0])
_LOADER = [(_X[:2], _Y[:2]), (_X[2:], _Y[2:])]


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=2, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _adam(pattern: str) -> NNOptimParams:
    return NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
        param_groups=[NNParamGroupSpec(name_pattern=pattern, lr=1e-3)],
    )


def _sidecar_shape(state: dict) -> list:
    shape = []
    for key, value in state.items():
        if value is not None and key in _TYPE_ONLY:
            value = ("type", type(value).__name__)
        elif value is not None and key in _KEYS_ONLY:
            value = ("keys", sorted(value))
        shape.append((key, value))
    return shape


def _model_sidecar() -> dict:
    run = _model().train(params=NNTrainParams(n_epochs=1, train_loader=_LOADER, save_phase_checkpoints=False))
    _, state = NNCheckpoint.load_with_training_state(run=run.id, type=Checkpoints.LAST)
    return state


def _trainer_sidecar() -> dict:
    params = NNTrainerParams(
        n_epochs=1,
        train_loader=_LOADER,
        optims={"body": _adam("layers.0.*"), "head": _adam("layers.1.*")},
        schedulers={"head": NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3)},
        save_phase_checkpoints=False,
    )
    run = Trainer(_model()).train(params, objective=supervised_objective())
    _, state = NNCheckpoint.load_with_training_state(run=run.id, type=Checkpoints.LAST)
    return state


_PINNED_MODEL = [
    ("nnx_training_state_version", 4),
    ("checkpoint_id", ("type", "str")),
    ("optimizer", ("keys", ["param_groups", "state"])),
    ("optimizer_type", "torch.optim.adam.Adam"),
    (
        "optimizer_topology",
        [
            [
                {"name": "layers.0.weight", "shape": [4, 2]},
                {"name": "layers.0.bias", "shape": [4]},
                {"name": "layers.1.weight", "shape": [2, 4]},
                {"name": "layers.1.bias", "shape": [2]},
            ]
        ],
    ),
    ("optimizer_factory", None),
    (
        "optimizer_config",
        {
            "eps": 1e-08,
            "max_lr": 0.01,
            "momentum": (0.9, 0.999),
            "name": "adam",
            "param_groups": None,
            "weight_decay": 5e-05,
        },
    ),
    ("scheduler_config", {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8}),
    ("scheduler", ("type", "dict")),
    ("scheduler_type", "torch.optim.lr_scheduler.ReduceLROnPlateau"),
    ("scaler", None),
    ("rng", ("type", "dict")),
    ("completed_epoch", 0),
    ("generation", 2),
    ("counters", {"committed_updates": 2, "global_step": 2, "planned_n_epochs": 1}),
    ("model", None),
    ("components", ("keys", [])),
    ("optimizers", None),
    ("optimizer_types", None),
    ("optimizer_topologies", None),
    ("optimizer_factories", None),
    ("optimizer_configs", None),
    ("scheduler_configs", None),
    ("schedulers", None),
    ("scheduler_types", None),
    ("precision", ("type", "dict")),
    ("compile", None),
    ("distributed", None),
]
_PINNED_TRAINER = [
    ("nnx_training_state_version", 4),
    ("checkpoint_id", ("type", "str")),
    ("optimizer", None),
    ("optimizer_type", None),
    ("optimizer_topology", None),
    ("optimizer_factory", None),
    ("optimizer_config", None),
    ("scheduler_config", None),
    ("scheduler", None),
    ("scheduler_type", None),
    ("scaler", None),
    ("rng", ("type", "dict")),
    ("completed_epoch", 0),
    ("generation", 2),
    ("counters", None),
    ("model", None),
    ("components", ("keys", ["nnx.update_engine"])),
    ("optimizers", ("keys", ["body", "head"])),
    ("optimizer_types", {"body": "torch.optim.adam.Adam", "head": "torch.optim.adam.Adam"}),
    (
        "optimizer_topologies",
        {
            "body": [[{"name": "layers.0.weight", "shape": [4, 2]}, {"name": "layers.0.bias", "shape": [4]}]],
            "head": [[{"name": "layers.1.weight", "shape": [2, 4]}, {"name": "layers.1.bias", "shape": [2]}]],
        },
    ),
    ("optimizer_factories", {"body": None, "head": None}),
    (
        "optimizer_configs",
        {
            "body": {
                "eps": 1e-08,
                "max_lr": 0.001,
                "momentum": (0.9, 0.999),
                "name": "adam",
                "param_groups": [{"lr": 0.001, "name_pattern": "layers.0.*"}],
                "weight_decay": 0.0,
            },
            "head": {
                "eps": 1e-08,
                "max_lr": 0.001,
                "momentum": (0.9, 0.999),
                "name": "adam",
                "param_groups": [{"lr": 0.001, "name_pattern": "layers.1.*"}],
                "weight_decay": 0.0,
            },
        },
    ),
    (
        "scheduler_configs",
        {
            "body": {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8},
            "head": {"cooldown": 1, "factor": 0.5, "min_lr": 1e-07, "patience": 1},
        },
    ),
    ("schedulers", ("keys", ["body", "head"])),
    (
        "scheduler_types",
        {"body": "torch.optim.lr_scheduler.ReduceLROnPlateau", "head": "torch.optim.lr_scheduler.ReduceLROnPlateau"},
    ),
    ("precision", ("type", "dict")),
    ("compile", None),
    ("distributed", None),
]


@pytest.mark.parametrize(("build", "pinned"), [("model", "_PINNED_MODEL"), ("trainer", "_PINNED_TRAINER")])
def test_the_training_state_sidecar_keeps_its_keys_order_and_values(build, pinned, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = _model_sidecar() if build == "model" else _trainer_sidecar()
    assert _sidecar_shape(state) == globals()[pinned], pprint.pformat(_sidecar_shape(state))


def test_training_state_parts_give_the_singular_family_for_one_optimizer_and_the_plural_one_otherwise():
    from nnx.nn.params.nn_checkpoint import _TrainingStateParts

    one = _TrainingStateParts(
        {"": "o"}, {"": "s"}, {"": "ot"}, {"": "st"}, {"": "t"}, {"": None}, {"": "oc"}, {"": "sc"}
    )
    assert one.single and one.save_keywords() == {
        "optimizer_state": "o",
        "scheduler_state": "s",
        "optimizer_type": "ot",
        "scheduler_type": "st",
        "optimizer_topology": "t",
        "optimizer_factory": None,
        "optimizer_config": "oc",
        "scheduler_config": "sc",
    }
    named = _TrainingStateParts({"a": "o"}, {}, {"a": "ot"}, {}, {"a": "t"}, {"a": None})
    assert not named.single and named.save_keywords() == {
        "optimizers_state": {"a": "o"},
        "optimizer_types": {"a": "ot"},
        "optimizer_topologies": {"a": "t"},
        "optimizer_factories": {"a": None},
        "optimizer_configs": None,
        "scheduler_configs": None,
        "schedulers_state": {},
        "scheduler_types": {},
    }
