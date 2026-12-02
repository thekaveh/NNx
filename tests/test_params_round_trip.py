"""Contract test: every params dataclass with `state()` / `from_state()`
serialization must round-trip — `obj == from_state(state())`.

Drift here is silent and catastrophic (saved runs that won't reload),
so this test exists to fail loudly when fields are added/renamed without
keeping both sides of the contract in sync."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest
import torch

from nnx.finetune.param_groups import NNParamGroupSpec
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.params.nn_conv_params import NNConvParams
from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_run import NNRun
from nnx.nn.params.nn_scheduler_params import NNSchedulerParams
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.nn.params.nn_transformer_params import NNTransformerParams

_PINNED_STATES = {
    "train_full": {
        "data_id": "d1",
        "metrics": [{"id": "accuracy", "name": "acc", "version": 1}],
        "monitor": {
            "metric": "acc",
            "min_delta": 0.0,
            "mode": "max",
            "on_missing": "error",
            "on_nonfinite": "skip",
            "split": "val",
        },
        "n_epochs": 3,
        "optim": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05},
        "parent_checkpoint": "last",
        "parent_run_id": "abc",
        "resume_epochs": "planned",
        "save_phase_checkpoints": False,
        "scheduler": {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8, "threshold": 0.001},
        "seed": 7,
    },
    "train_minimal": {
        "n_epochs": 2,
        "optim": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05},
        "scheduler": {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8, "threshold": 0.001},
    },
    "train_resume": {
        "n_epochs": 1,
        "optim": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05},
        "parent_checkpoint": "last",
        "parent_run_id": "abc",
        "scheduler": {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8, "threshold": 0.001},
    },
    "trainer_full": {
        "auto_step_schedulers": False,
        "data_id": "d2",
        "metrics": [{"id": "accuracy", "name": "acc", "version": 1}],
        "monitor": {
            "metric": "acc",
            "min_delta": 0.0,
            "mode": "max",
            "on_missing": "error",
            "on_nonfinite": "skip",
            "split": "val",
        },
        "n_epochs": 4,
        "optims": {
            "a": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05},
            "b": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05},
        },
        "parent_checkpoint": "last",
        "parent_run_id": "abc",
        "save_phase_checkpoints": False,
        "schedulers": {"a": {"cooldown": 2, "factor": 0.95, "min_lr": 1e-07, "patience": 8, "threshold": 0.001}},
        "seed": 0,
    },
    "trainer_minimal": {
        "n_epochs": 2,
        "optims": {"main": {"max_lr": 0.01, "momentum": "(0.9, 0.999)", "name": "adam", "weight_decay": 5e-05}},
    },
}


def test_nn_params_round_trip():
    obj = NNParams(
        input_dim=784,
        output_dim=10,
        dropout_prob=0.2,
        activation=Activations.RELU,
        hidden_dims=[128, 64],
        n_heads=None,
    )
    assert NNParams.from_state(obj.state()) == obj


def test_nn_params_list_fields_are_immutable_after_construction():
    hidden = [128, 64]
    obj = NNParams(
        input_dim=784,
        output_dim=10,
        dropout_prob=0.2,
        activation=Activations.RELU,
        hidden_dims=hidden,
    )
    hidden.append(32)
    assert obj.hidden_dims == [128, 64]
    assert obj.hidden_dims is not None
    with pytest.raises(TypeError, match="immutable"):
        obj.hidden_dims.append(32)


def test_nested_conv_and_optimizer_collections_are_immutable():
    channels = [4, 8]
    conv = NNConvParams(
        input_dim=28 * 28,
        output_dim=10,
        hidden_dims=[16],
        dropout_prob=0.0,
        activation=Activations.RELU,
        conv_channels=channels,
    )
    groups = [NNParamGroupSpec(name_pattern="*", lr=1e-3)]
    optim = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
        param_groups=groups,
    )

    channels.append(16)
    groups.clear()
    assert conv.conv_channels == [4, 8]
    assert optim.param_groups == [NNParamGroupSpec(name_pattern="*", lr=1e-3)]
    with pytest.raises(TypeError, match="immutable"):
        conv.conv_channels.append(16)
    with pytest.raises(TypeError, match="immutable"):
        optim.param_groups.clear()


def _hashable_params_configs() -> dict[str, Any]:
    """One configuration per params class that stores an immutable list (each
    NNParams subclass through `_dims`), built from fresh lists on every call."""
    from nnx.nn.params.nn_moe_params import NNMoEParams
    from nnx.nn.params.nn_vit_params import NNViTParams

    return {
        "NNParams": NNParams(
            input_dim=784,
            output_dim=10,
            dropout_prob=0.2,
            activation=Activations.RELU,
            hidden_dims=[128, 64],
            activations=[Activations.RELU, Activations.TANH],
            dropout_probs=[0.1, 0.3],
        ),
        "NNParams_no_hidden": NNParams(input_dim=4, output_dim=2, dropout_prob=0.0),
        "NNConvParams": NNConvParams(
            input_dim=28 * 28,
            output_dim=10,
            hidden_dims=[16],
            dropout_prob=0.0,
            activation=Activations.RELU,
            conv_channels=[4, 8],
        ),
        "NNMoEParams": NNMoEParams(input_dim=8, output_dim=2, dropout_prob=0.0, hidden_dims=[16], num_experts=4),
        "NNViTParams": NNViTParams(
            input_dim=3 * 32 * 32,
            output_dim=16,
            dropout_prob=0.0,
            image_size=32,
            patch_size=8,
            d_model=16,
            n_layers=1,
            n_heads=2,
        ),
        "NNTransformerParams": NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            d_model=16,
            max_seq_len=8,
            n_heads=2,
        ),
        "NNOptimParams": NNOptimParams(
            name=Optims.ADAM,
            max_lr=1e-3,
            momentum=(0.9, 0.999),
            weight_decay=0.0,
            param_groups=[
                NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
                NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
            ],
        ),
        "NNTrainParams": NNTrainParams(
            n_epochs=1,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.1)],
            ),
        ),
    }


@pytest.mark.parametrize("name", list(_hashable_params_configs()))
def test_params_holding_immutable_lists_hash_by_value(name):
    """The list fields are read-only, so they hash by value: equal params
    built from separate lists, and the `from_state` copy, hash equal, are
    one set member and find each other as dict keys. state() is unchanged."""
    first, second = _hashable_params_configs()[name], _hashable_params_configs()[name]
    state = first.state()
    reloaded = type(first).from_state(state)

    assert first is not second and first == second == reloaded
    assert hash(first) == hash(second) == hash(reloaded)
    assert len({first, second, reloaded}) == 1
    assert {first: "config"}[second] == "config" and {first: "config"}[reloaded] == "config"
    assert reloaded.state() == state == second.state()


def test_immutable_list_hash_follows_equality():
    """Different contents stay different set members; an immutable list still
    equals the plain list it was built from, and its state() text is the
    plain list's."""
    from nnx.nn.params.nn_params import _ImmutableList

    a, b = _ImmutableList([1, 2]), _ImmutableList([1, 2])
    assert a == b == [1, 2] and hash(a) == hash(b)
    assert len({a, b, _ImmutableList([2, 1])}) == 2
    assert hash(_ImmutableList([_ImmutableList([1]), 2])) == hash(_ImmutableList([_ImmutableList([1]), 2]))
    wide = _hashable_params_configs()["NNParams"]
    narrow = replace(wide, hidden_dims=[128, 32])
    assert wide != narrow and len({wide, narrow}) == 2
    assert wide.state()["hidden_dims"] == "[128, 64]" and narrow.state()["hidden_dims"] == "[128, 32]"


def test_nn_run_state_returns_a_defensive_snapshot():
    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        model=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, device=Devices.CPU),
        train=NNTrainParams(n_epochs=1),
    )
    snapshot = run.state()
    snapshot["train"]["n_epochs"] = 99

    assert run.state()["train"]["n_epochs"] == 1
    assert run.id == run.state()["id"]


def test_train_data_id_and_resume_lineage_participate_in_run_identity():
    base = dict(n_epochs=1)
    run_a = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        model=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, device=Devices.CPU),
        train=NNTrainParams(**base, data_id="dataset-a"),
    )
    run_b = NNRun(net=run_a.net, model=run_a.model, train=NNTrainParams(**base, data_id="dataset-b"))
    resumed = NNRun(
        net=run_a.net,
        model=run_a.model,
        train=NNTrainParams(**base, data_id="dataset-a", resume_from_run_id=run_a.id),
    )

    assert len({run_a.id, run_b.id, resumed.id}) == 3
    assert resumed.state()["train"]["parent_run_id"] == run_a.id


def test_nn_params_round_trip_with_n_heads():
    obj = NNParams(
        input_dim=8,
        output_dim=3,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=4,
    )
    assert NNParams.from_state(obj.state()) == obj


def test_nn_params_state_omits_n_heads_when_none():
    """Omit-when-default invariant: `n_heads=None` (the default, used
    by every non-graph-attention path) must NOT appear in `state()` so
    the run.id hash for a plain FFN config stays stable as the field
    set evolves. The round-trip tests above cover behavior; this test
    locks the on-disk-shape contract every other params class already
    has an explicit assertion for ([[omit-when-default-state-invariant]])."""
    obj = NNParams(
        input_dim=784,
        output_dim=10,
        dropout_prob=0.2,
        activation=Activations.RELU,
        hidden_dims=[128, 64],
        n_heads=None,
    )
    state = obj.state()
    assert "n_heads" not in state, state


def test_nn_params_state_emits_n_heads_when_set():
    """Companion to the omit-when-default test: when `n_heads` IS set
    (the GraphAttNN path), the field MUST appear in `state()` so the
    run.id correctly distinguishes graph-attention configs from sibling
    GNN configs that share every other field."""
    obj = NNParams(
        input_dim=8,
        output_dim=3,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=4,
    )
    assert obj.state().get("n_heads") == 4


def test_nn_model_params_round_trip():
    obj = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    assert NNModelParams.from_state(obj.state()) == obj


def test_nn_model_params_round_trip_with_mixed_precision():
    obj = NNModelParams(
        net=Nets.GRAPH_CONV,
        device=Devices.CUDA,
        loss=Losses.NEGATIVE_LOG_LIKELIHOOD,
        mixed_precision=True,
    )
    assert NNModelParams.from_state(obj.state()) == obj


def test_nn_optim_params_round_trip_sgd():
    obj = NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.9, weight_decay=5e-5)
    assert NNOptimParams.from_state(obj.state()) == obj


def test_nn_optim_params_round_trip_adam():
    obj = NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=0.0)
    assert NNOptimParams.from_state(obj.state()) == obj


def test_nn_optim_params_round_trip_with_param_groups():
    from nnx import NNParamGroupSpec

    obj = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=5e-4,
        param_groups=[
            NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
            NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
        ],
    )
    rt = NNOptimParams.from_state(obj.state())
    assert rt == obj


def test_nn_param_group_spec_round_trip():
    from nnx import NNParamGroupSpec

    cases = [
        NNParamGroupSpec(name_pattern="*"),
        NNParamGroupSpec(name_pattern="encoder.*", lr=1e-5),
        NNParamGroupSpec(name_pattern="*.bias", lr_multiplier=0.1),
        NNParamGroupSpec(name_pattern="head.*", lr=1e-3, weight_decay=0.0),
    ]
    for spec in cases:
        assert NNParamGroupSpec.from_state(spec.state()) == spec


def test_nn_scheduler_params_round_trip_plateau():
    obj = NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
    )
    rt = NNSchedulerParams.from_state(obj.state())
    assert rt == obj
    assert rt.kind is None


def test_nn_scheduler_params_round_trip_cosine():
    obj = NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
        kind=Schedulers.COSINE_ANNEALING,
        T_max=100,
    )
    rt = NNSchedulerParams.from_state(obj.state())
    assert rt == obj
    assert rt.kind == Schedulers.COSINE_ANNEALING


def test_nn_train_params_round_trip():
    obj = NNTrainParams(
        n_epochs=10,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=5e-5),
        scheduler=NNSchedulerParams(
            min_lr=1e-7,
            factor=0.5,
            patience=5,
            cooldown=2,
            threshold=1e-3,
        ),
    )
    # train_loader/val_loader live on the dataclass but are repr=False and
    # not serialized into state(), so a from_state() reconstruction won't
    # have them set — equality holds because they default to None on both sides.
    assert NNTrainParams.from_state(obj.state()) == obj


def test_evaluation_data_point_round_trip_full():
    obj = NNEvaluationDataPoint(
        loss=0.42,
        error=0.15,
        accuracy=0.85,
        f1=0.84,
        recall=0.83,
        precision=0.86,
    )
    assert NNEvaluationDataPoint.from_state(obj.state()) == obj


def test_evaluation_data_point_round_trip_no_loss_no_error():
    obj = NNEvaluationDataPoint(accuracy=0.7, f1=0.7, recall=0.7, precision=0.7)
    rt = NNEvaluationDataPoint.from_state(obj.state())
    assert rt.loss is None
    assert rt.error is None
    assert rt == obj


def test_nn_trainer_params_round_trip():
    """NNTrainerParams must round-trip — multi-optim dict serializes
    deterministically, schedulers default to empty, seed honors
    omit-when-default."""
    from nnx import NNParamGroupSpec, NNTrainerParams

    obj = NNTrainerParams(
        n_epochs=4,
        optims={
            "G": NNOptimParams(
                name=Optims.ADAM,
                max_lr=2e-4,
                momentum=(0.5, 0.999),
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="G.*", lr=2e-4)],
            ),
            "D": NNOptimParams(
                name=Optims.ADAM,
                max_lr=2e-4,
                momentum=(0.5, 0.999),
                weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="D.*", lr=2e-4)],
            ),
        },
        schedulers={
            "G": NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=2, cooldown=1, threshold=1e-3),
        },
        seed=42,
    )
    rt = NNTrainerParams.from_state(obj.state())
    assert rt == obj
    assert obj.state()["seed"] == 42

    # Defaults: no schedulers and no seed are omitted from state() and
    # come back as an empty mapping and None.
    bare = NNTrainerParams(n_epochs=4, optims={"G": obj.optims["G"]})
    bare_state = bare.state()
    assert "seed" not in bare_state
    assert "schedulers" not in bare_state
    bare_rt = NNTrainerParams.from_state(bare_state)
    assert bare_rt == bare
    assert bare_rt.seed is None and dict(bare_rt.schedulers) == {}


def test_nn_model_params_state_omits_mixed_precision_when_false():
    """CRITICAL back-compat invariant: NNModelParams with
    mixed_precision=False (the default) must emit the same state() it
    did before this field existed — otherwise every existing run.id
    shifts. Mirrors the param_groups / trainer omit-when-default pattern."""
    obj = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    state = obj.state()
    assert "mixed_precision" not in state, (
        f"mixed_precision=False must be omitted from state() to preserve run.id back-compat; got {state!r}"
    )
    assert set(state.keys()) == {"net", "loss", "device"}


def test_nn_model_params_state_emits_mixed_precision_when_true():
    obj = NNModelParams(
        net=Nets.FEED_FWD,
        device=Devices.CPU,
        loss=Losses.CROSS_ENTROPY,
        mixed_precision=True,
    )
    state = obj.state()
    assert state.get("mixed_precision") is True
    # Round-trip still works.
    rt = NNModelParams.from_state(state)
    assert rt == obj


def test_nn_scheduler_params_state_omits_kind_when_none():
    """CRITICAL back-compat invariant: a plain ReduceLROnPlateau
    NNSchedulerParams (the only scheduler before the Schedulers enum
    existed) must emit the same state() it did before — otherwise
    every existing run.id shifts. Same omit-when-default pattern."""
    obj = NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
    )
    state = obj.state()
    assert "kind" not in state
    assert "step_size" not in state
    assert "T_max" not in state
    assert "max_lr" not in state
    assert "total_steps" not in state
    assert "warmup_steps" not in state
    assert set(state.keys()) == {"min_lr", "factor", "cooldown", "patience", "threshold"}


def test_nn_scheduler_params_state_emits_kind_when_set():
    """When kind is set, both kind and its variant-specific knob round-trip."""
    obj = NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
        kind=Schedulers.COSINE_ANNEALING,
        T_max=100,
    )
    state = obj.state()
    assert state.get("kind") == "cosine_annealing"
    assert state.get("T_max") == 100
    rt = NNSchedulerParams.from_state(state)
    assert rt == obj


def test_nn_transformer_params_round_trip_defaults():
    """NNTransformerParams round-trip with every optional knob at its
    default. The omit-when-default invariant means `state()` for this
    config will be the minimal LM dict; `from_state()` must reconstruct
    the same object using the dataclass defaults."""
    obj = NNTransformerParams(
        input_dim=1024,
        output_dim=1024,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=4,
        vocab_size=1024,
        n_layers=4,
        d_model=128,
        max_seq_len=128,
    )
    assert NNTransformerParams.from_state(obj.state()) == obj


def test_nn_transformer_params_round_trip_with_overrides():
    """NNTransformerParams round-trip with every optional knob set to a
    non-default value. Confirms `from_state()` honors the overrides
    rather than silently falling back to the dataclass default."""
    obj = NNTransformerParams(
        input_dim=1024,
        output_dim=1024,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=4,
        vocab_size=1024,
        n_layers=4,
        d_model=128,
        max_seq_len=128,
        ffn_mult=8,
        rope_base=500000.0,
        tie_embeddings=False,
        attn_dropout=0.1,
        resid_dropout=0.05,
    )
    assert NNTransformerParams.from_state(obj.state()) == obj


def test_nn_transformer_params_state_omits_defaults():
    """CRITICAL back-compat invariant: every optional knob on
    NNTransformerParams omits itself from `state()` when at its
    default. A vanilla LM config must hash to a stable run.id even as
    more knobs are added over time. Mirrors the explicit-omit pattern
    every other params class in this suite already enforces
    ([[omit-when-default-state-invariant]])."""
    obj = NNTransformerParams(
        input_dim=1024,
        output_dim=1024,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=4,
        vocab_size=1024,
        n_layers=4,
        d_model=128,
        max_seq_len=128,
    )
    state = obj.state()
    assert "ffn_mult" not in state, state
    assert "rope_base" not in state, state
    assert "tie_embeddings" not in state, state
    assert "attn_dropout" not in state, state
    assert "resid_dropout" not in state, state


def test_nn_run_state_omits_trainer_when_none():
    """CRITICAL back-compat invariant: NNRun built without a trainer
    field (the NNModel.train path) must emit the same state() — and
    therefore the same run.id — as before this field existed."""
    from nnx.nn.params.nn_run import NNRun

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    state = run.state()
    assert "trainer" not in state, (
        f"NNRun with trainer=None must omit the key to preserve existing run.id hashes; got keys {sorted(state.keys())}"
    )


def test_nn_run_state_omits_salt_when_none():
    """CRITICAL back-compat invariant: NNRun built without a salt field
    must emit the same state() — and therefore the same run.id — as before
    this field existed. Mirrors the trainer omit-when-default pattern."""
    from nnx.nn.params.nn_run import NNRun

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    state = run.state()
    assert "salt" not in state, (
        f"NNRun with salt=None must omit the key to preserve existing run.id hashes; got keys {sorted(state.keys())}"
    )


def test_nn_run_state_emits_salt_when_set():
    """Companion to the omit-when-default test: when `salt` IS set, the
    field MUST appear in `state()` so the run.id correctly distinguishes
    otherwise-identical configs."""
    from nnx.nn.params.nn_run import NNRun

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        salt="exp-42",
    )
    assert run.state().get("salt") == "exp-42"


def test_nn_run_salt_distinguishes_identical_configs():
    """Same (net, train, model) but distinct salts must hash to distinct
    run.ids. The None-salt case must equal the no-field baseline so
    existing run.id hashes are preserved exactly."""
    from nnx.nn.params.nn_run import NNRun

    base = dict(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    a = NNRun(**base)
    b = NNRun(**base, salt="b")
    c = NNRun(**base, salt="c")

    assert len({a.id, b.id, c.id}) == 3
    # Determinism sanity check: constructing the same NNRun(**base) twice
    # yields the same id. The back-compat invariant (None-salt produces the
    # same id as before this field existed) is enforced by
    # test_nn_run_state_omits_salt_when_none, since id = md5(str(state))
    # and state() provably omits salt when None.
    assert a.id == NNRun(**base).id


def test_nn_run_salt_round_trips(tmp_path):
    """A salted run saved and reloaded keeps its salt — and therefore
    re-hashes to the same run.id as the directory it was loaded from."""
    from nnx.nn.params.nn_run import NNRun

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=2,
            dropout_prob=0.0,
            activation=Activations.RELU,
            hidden_dims=[8],
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        salt="exp-42",
        idps=[
            NNIterationDataPoint(
                lr=1e-3,
                iter_idx=0,
                epoch_idx=0,
                batch_idx=0,
                train_edp=NNEvaluationDataPoint(loss=1.0, error=0.5, accuracy=0.5, f1=0.5, recall=0.5, precision=0.5),
            )
        ],
    )
    run.save(root=str(tmp_path))
    loaded = NNRun.load(run.id, root=str(tmp_path))
    assert loaded.id == run.id
    assert loaded.salt == run.salt


@pytest.mark.parametrize("bad_salt", ["", "   ", "\t\n"])
def test_nn_run_salt_rejects_empty_or_whitespace(bad_salt):
    """`salt` mirrors NNTrainParams.data_id's contract: optional, but
    when provided it must be a non-empty, non-whitespace string. An
    empty/whitespace salt is semantically meaningless (defeats the only
    reason to set salt) and is a likely caller bug (`""` instead of
    `None`). Fail fast with a clear error."""
    from nnx.nn.params.nn_run import NNRun

    with pytest.raises(ValueError, match="non-empty"):
        NNRun(
            net=NNParams(
                input_dim=4,
                output_dim=2,
                dropout_prob=0.0,
                activation=Activations.RELU,
                hidden_dims=[8],
            ),
            train=NNTrainParams(n_epochs=1),
            model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
            salt=bad_salt,
        )


@pytest.mark.parametrize("bad_salt", [0, False, object()])
def test_nn_run_salt_rejects_non_strings(bad_salt):
    """Runtime callers get a clear boundary error for non-string salts."""
    from nnx.nn.params.nn_run import NNRun

    with pytest.raises(ValueError, match="non-empty string"):
        NNRun(
            net=NNParams(
                input_dim=4,
                output_dim=2,
                dropout_prob=0.0,
                activation=Activations.RELU,
                hidden_dims=[8],
            ),
            train=NNTrainParams(n_epochs=1),
            model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
            salt=cast(str, bad_salt),
        )


def test_resolve_from_state_dispatches_transformer():
    """NNParams.resolve_from_state must reconstruct an NNTransformerParams
    (not silently downgrade to base NNParams) when the state carries the
    transformer architectural keys. Every loader — NNRun.load, the
    NNCheckpoint readers, hub from_pretrained — resolves through it."""
    obj = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=None,
        n_heads=2,
        vocab_size=64,
        n_layers=1,
        d_model=16,
        max_seq_len=8,
    )
    rt = NNParams.resolve_from_state(obj.state())
    assert isinstance(rt, NNTransformerParams)
    assert rt == obj


def test_resolve_from_state_keeps_base_params():
    """Base NNParams states (no transformer keys) must come back as exactly
    NNParams — the dispatcher must not over-trigger."""
    obj = NNParams(
        input_dim=784,
        output_dim=10,
        dropout_prob=0.2,
        activation=Activations.RELU,
        hidden_dims=[128, 64],
    )
    rt = NNParams.resolve_from_state(obj.state())
    assert type(rt) is NNParams
    assert rt == obj


def test_nn_run_round_trip_preserves_transformer_params(tmp_path):
    """End-to-end: a TRANSFORMER run saved and reloaded keeps its
    NNTransformerParams — and therefore re-hashes to the same run.id as
    the directory it was loaded from."""
    from nnx.nn.params.nn_run import NNRun

    run = NNRun(
        net=NNTransformerParams(
            input_dim=64,
            output_dim=64,
            dropout_prob=0.0,
            activation=Activations.LEAKY_RELU,
            hidden_dims=None,
            n_heads=2,
            vocab_size=64,
            n_layers=1,
            d_model=16,
            max_seq_len=8,
        ),
        train=NNTrainParams(n_epochs=1),
        model=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        idps=[
            NNIterationDataPoint(
                lr=1e-3,
                iter_idx=0,
                epoch_idx=0,
                batch_idx=0,
                train_edp=NNEvaluationDataPoint(loss=1.0, error=0.5, accuracy=0.5, f1=0.5, recall=0.5, precision=0.5),
            )
        ],
    )
    run.save(root=str(tmp_path))
    loaded = NNRun.load(run.id, root=str(tmp_path))
    assert isinstance(loaded.net, NNTransformerParams)
    assert loaded.net == run.net
    assert loaded.id == run.id


def test_nn_params_activation_none_round_trip():
    """activation=None must survive state()/from_state(): state() stores a
    real null (not the string "None", which Activations() can never parse
    back), and from_state restores None."""
    obj = NNParams(
        input_dim=4,
        output_dim=2,
        dropout_prob=0.0,
        activation=None,
        hidden_dims=None,
    )
    state = obj.state()
    assert state["activation"] is None
    rt = NNParams.from_state(state)
    assert rt.activation is None
    assert rt == obj


def test_nn_transformer_params_activation_none_round_trip():
    """Same null-activation contract on the transformer subclass: explicit
    null restores None; only a fully absent key falls back to the legacy
    LEAKY_RELU default."""
    obj = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        activation=None,
        hidden_dims=None,
        n_heads=2,
        vocab_size=64,
        n_layers=1,
        d_model=16,
        max_seq_len=8,
    )
    state = obj.state()
    assert state["activation"] is None
    rt = NNTransformerParams.from_state(state)
    assert rt.activation is None
    assert rt == obj
    # Legacy LM configs omitted the key entirely → default applies.
    legacy = dict(state)
    del legacy["activation"]
    assert NNTransformerParams.from_state(legacy).activation == Activations.LEAKY_RELU


def test_iteration_data_point_from_state_nan_val_edp_is_none():
    """CSV round-trip: rows where val_edp was absent come back from
    pd.read_csv as NaN cells, not None. from_state must map them to
    val_edp=None — the class contract says only the last idp of each
    epoch carries a val_edp."""
    nan = float("nan")
    flat = {
        "lr": 1e-3,
        "iter_idx": 0,
        "epoch_idx": 0,
        "batch_idx": 0,
        "train_edp.loss": 0.5,
        "train_edp.error": 0.2,
        "train_edp.accuracy": 0.8,
        "train_edp.f1": 0.79,
        "train_edp.recall": 0.78,
        "train_edp.precision": 0.81,
        "val_edp.loss": nan,
        "val_edp.error": nan,
        "val_edp.accuracy": nan,
        "val_edp.f1": nan,
        "val_edp.recall": nan,
        "val_edp.precision": nan,
    }
    obj = NNIterationDataPoint.from_state(flat)
    assert obj.val_edp is None


def test_iteration_data_point_from_state_nan_optional_fields_to_none():
    """NaN cells for the optional loss/error fields (None at save time)
    map back to None instead of leaking NaN into the loaded edp."""
    nan = float("nan")
    flat = {
        "lr": 1e-3,
        "iter_idx": 0,
        "epoch_idx": 0,
        "batch_idx": 0,
        "train_edp.loss": nan,
        "train_edp.error": nan,
        "train_edp.accuracy": 0.8,
        "train_edp.f1": 0.79,
        "train_edp.recall": 0.78,
        "train_edp.precision": 0.81,
    }
    obj = NNIterationDataPoint.from_state(flat)
    assert obj.train_edp.loss is None
    assert obj.train_edp.error is None
    assert obj.train_edp.accuracy == 0.8


def test_iteration_data_point_round_trip_with_val():
    train_edp = NNEvaluationDataPoint(
        loss=0.5,
        error=0.2,
        accuracy=0.8,
        f1=0.79,
        recall=0.78,
        precision=0.81,
    )
    val_edp = NNEvaluationDataPoint(
        loss=0.6,
        error=0.25,
        accuracy=0.75,
        f1=0.74,
        recall=0.73,
        precision=0.76,
    )
    obj = NNIterationDataPoint(
        lr=1e-3,
        iter_idx=10,
        epoch_idx=1,
        batch_idx=5,
        train_edp=train_edp,
        val_edp=val_edp,
    )
    flat = {
        "lr": obj.lr,
        "iter_idx": obj.iter_idx,
        "epoch_idx": obj.epoch_idx,
        "batch_idx": obj.batch_idx,
    }
    for k, v in obj.train_edp.state().items():
        flat[f"train_edp.{k}"] = v
    for k, v in obj.val_edp.state().items():
        flat[f"val_edp.{k}"] = v
    assert NNIterationDataPoint.from_state(flat) == obj


def test_nn_transformer_params_round_trip_with_per_layer_lists():
    """FEAT-041: the inherited per-layer lists (#85) survive
    NNTransformerParams.from_state — they used to come back as None."""
    obj = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        activation=Activations.LEAKY_RELU,
        hidden_dims=[7, 5],
        activations=[Activations.RELU, Activations.TANH],
        dropout_probs=[0.1, 0.3],
        n_heads=2,
        vocab_size=64,
        n_layers=1,
        d_model=16,
        max_seq_len=8,
    )
    rt = NNTransformerParams.from_state(obj.state())
    assert rt == obj
    assert list(rt.activations or []) == [Activations.RELU, Activations.TANH]
    assert list(rt.dropout_probs or []) == [0.1, 0.3]
    # Lists that merely repeat the net-wide scalar are omitted from state()
    # (run-id stability, same as base NNParams): they reload as None with an
    # identical state(), i.e. the same run id.
    uniform = replace(obj, activations=[Activations.LEAKY_RELU, Activations.LEAKY_RELU], dropout_probs=[0.0, 0.0])
    state = uniform.state()
    assert "activations" not in state and "dropout_probs" not in state
    reloaded = NNTransformerParams.from_state(state)
    assert reloaded.activations is None and reloaded.dropout_probs is None
    assert reloaded.state() == state


def test_nn_model_params_round_trip_with_task():
    """FEAT-002: the task spec rides on NNModelParams as a versioned mapping
    and is omitted for legacy models (unchanged state() and run.id)."""
    from nnx.tasks import TaskSpec

    legacy = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR)
    assert "task" not in legacy.state()
    with_task = NNModelParams(
        net=Nets.FEED_FWD,
        device=Devices.CPU,
        loss=Losses.MEAN_SQUARED_ERROR,
        task=TaskSpec.regression(2, labels=["a", "b"]),
    )
    assert with_task.state()["task"] == {"version": 1, "kind": "regression", "num_outputs": 2, "labels": ["a", "b"]}
    assert NNModelParams.from_state(with_task.state()) == with_task
    with pytest.raises(TypeError, match="TaskSpec"):
        NNModelParams(net=Nets.FEED_FWD, task={"kind": "regression"})  # type: ignore[arg-type]


def test_provenance_round_trips_outside_the_run_state(tmp_path, monkeypatch):
    """FEAT-019: a manifest round-trips through its own files; the run's
    state(), run id and params round trip are exactly as without one."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from nnx.nn.nn_model import NNModel
    from nnx.nn.params.nn_optim_params import NNOptimParams
    from nnx.nn.params.nn_params import NNParams
    from nnx.nn.params.nn_run import NNRun
    from nnx.nn.params.nn_train_params import NNTrainParams
    from nnx.provenance import ExperimentManifest, hash_bytes

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    X = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
    params = NNTrainParams(
        n_epochs=1,
        train_loader=DataLoader(TensorDataset(X, (X[:, 0] > 0).long()), batch_size=2),
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
    )
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=2, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    manifest = ExperimentManifest.for_model(model, train=params, data={"train": hash_bytes(b"x")})
    run = model.train(params=params, provenance=manifest)
    assert NNTrainParams.from_state(params.state()).state() == params.state()
    assert "provenance" not in run.state()
    loaded = NNRun.load(run.id)
    assert loaded.id == run.id and loaded.state() == run.state()
    assert loaded.provenance is not None and loaded.provenance.manifest == manifest
    assert loaded.provenance.fingerprint == manifest.fingerprint()
    assert ExperimentManifest.from_state(manifest.state()) == manifest


# --- FEAT-015: three artifact formats, one trust boundary each -------------------------------------


class _ExtraStateEncoder(torch.nn.Module):
    """A registered module whose extra state is not a tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.linear(x)

    def get_extra_state(self):
        return {"vocabulary": ["a", "b"]}

    def set_extra_state(self, state):
        self.vocabulary = state["vocabulary"]


def _feat015_bundle(tmp_path, monkeypatch):
    import torch

    from nnx import NNModel
    from nnx.bundles import export_bundle

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    torch.manual_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[5], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    batches = [(torch.randn(6, 4), torch.randint(0, 3, (6,)))]
    run = model.train(
        params=NNTrainParams(
            n_epochs=1, data_id="formats", train_loader=batches, optim=NNOptimParams.builder().sgd(max_lr=0.1).build()
        )
    )
    export_bundle(run.id, "bundle")
    return model, run


def test_feat015_legacy_readers_bundles_and_hub_distributions_stay_distinguishable(tmp_path, monkeypatch):
    import json
    import os
    import pickle

    import torch

    from nnx import NNModel
    from nnx.bundles import BundleError, inspect_bundle, validate_bundle
    from nnx.nn.params.nn_checkpoint import NNCheckpoint

    model, run = _feat015_bundle(tmp_path, monkeypatch)
    with open(os.path.join("bundle", "bundle.json"), encoding="utf-8") as handle:
        generation = json.load(handle)["generation"]
    payload = os.path.join("bundle", f"g-{generation}", "model.safetensors")

    # The legacy pickle reader never mistakes a bundle — or one of its payloads — for a checkpoint.
    with pytest.raises(ValueError, match="is an NNx run bundle, not a checkpoint file"):
        NNCheckpoint.from_file("bundle")
    for inside in (
        payload,
        os.path.join("bundle", "bundle.json"),
        os.path.join(os.path.dirname(payload), "state.json"),
    ):
        with pytest.raises(ValueError, match="of an NNx run bundle, not a checkpoint"):
            NNCheckpoint.from_file(inside)
    # Nor does the Hub loader (a bundle is no Hub distribution) ...
    with pytest.raises(ValueError, match="not a Hugging Face Hub distribution"):
        NNModel._from_pretrained(model_id="bundle")
    # ... and the bundle readers never open a pickle checkpoint, a Hub directory or a remote id.
    os.makedirs("hub")
    with open(os.path.join("hub", "config.json"), "w", encoding="utf-8") as handle:
        json.dump({"params": model.params.state()}, handle)
    with open(os.path.join("hub", "model.safetensors"), "wb") as handle:
        handle.write(open(payload, "rb").read())

    def unpickle(*args, **kwargs):
        raise AssertionError("a pickle was read")

    monkeypatch.setattr(torch, "load", unpickle)
    monkeypatch.setattr(pickle, "load", unpickle)
    last = os.path.join("runs", run.id, "checkpoints", "last.pt")
    with pytest.raises(BundleError, match="not a run bundle directory"):
        inspect_bundle(last)
    with pytest.raises(BundleError, match="Hugging Face Hub distribution"):
        validate_bundle("hub")
    with pytest.raises(BundleError, match="nothing is downloaded"):
        inspect_bundle("thekaveh/some-model")
    with pytest.raises(BundleError, match="has no bundle.json"):
        inspect_bundle(os.path.join("runs", run.id))  # a run directory is not a bundle either


def test_feat015_unknown_versions_malformed_bundles_and_extra_state_fail_without_fallback(tmp_path, monkeypatch):
    import json
    import os

    from nnx import ModelSpec, NNModel, register_model_factory, unregister_model_factory
    from nnx.bundles import BundleError, BundleIntegrityError, export_bundle, inspect_bundle, validate_bundle

    _feat015_bundle(tmp_path, monkeypatch)
    manifest_path = os.path.join("bundle", "bundle.json")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    for version, message in ((2, "unsupported run bundle version 2"), (True, "unsupported run bundle version True")):
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump({**manifest, "version": version}, handle)
        with pytest.raises(BundleIntegrityError, match=message):
            inspect_bundle("bundle")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump({**manifest, "format": "someone.else"}, handle)
    with pytest.raises(BundleIntegrityError, match="not an NNx run bundle manifest"):
        validate_bundle("bundle")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        handle.write('{"format": NaN}')
    with pytest.raises(BundleIntegrityError, match="strict JSON"):
        validate_bundle("bundle")

    register_model_factory("tests.extra_state", 1, lambda config: _ExtraStateEncoder())
    try:
        model = NNModel(
            params=NNModelParams(net=ModelSpec("tests.extra_state", 1), device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
        )
        import torch

        run = model.train(
            params=NNTrainParams(
                n_epochs=1,
                data_id="extra",
                train_loader=[(torch.randn(4, 4), torch.randint(0, 3, (4,)))],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            )
        )
        with pytest.raises(BundleError, match=r"unsupported extra state \['_extra_state'\].*no pickle fallback"):
            export_bundle(run.id, "extra-bundle")
        assert not os.path.exists("extra-bundle")  # refused before anything was written
    finally:
        unregister_model_factory("tests.extra_state", 1)


def test_scheduler_clock_is_omitted_at_the_epoch_default():
    """FEAT-014: the clock joins state() only when it is "optimizer_update",
    so an epoch-clock configuration — every one written before — keeps its
    state() and run id, and a state without it loads as the epoch clock."""
    plateau = dict(min_lr=0.0, factor=0.5, patience=1, cooldown=0, threshold=1e-3)
    epoch = NNSchedulerParams(kind=Schedulers.ONE_CYCLE, total_steps=10, **plateau)
    assert "clock" not in epoch.state()
    assert NNSchedulerParams.from_state(epoch.state()).clock == "epoch"
    updates = replace(epoch, clock="optimizer_update")
    assert updates.state()["clock"] == "optimizer_update"
    assert NNSchedulerParams.from_state(updates.state()) == updates


def test_nn_model_params_state_omits_precision_when_unset():
    """FEAT-028: precision follows the omit-when-default rule (run ids unchanged)."""
    from nnx import PrecisionPolicy

    params = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    assert "precision" not in params.state()
    with_policy = NNModelParams(
        net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, precision=PrecisionPolicy("bf16")
    )
    assert with_policy.state()["precision"] == {"mode": "bf16"}
    assert NNModelParams.from_state(with_policy.state()) == with_policy


def _shared_params_cases():
    from nnx.monitors import MetricSpec, MonitorSpec
    from nnx.nn.params.nn_train_params import NNTrainParams
    from nnx.trainer import NNTrainerParams

    optim, scheduler = NNTrainParams(n_epochs=1).optim, NNTrainParams(n_epochs=1).scheduler
    metrics = (MetricSpec("accuracy", name="acc"),)
    monitor = MonitorSpec(metric="acc", split="val", mode="max", on_missing="error")
    return {
        "train_minimal": NNTrainParams(n_epochs=2),
        "train_full": NNTrainParams(
            n_epochs=3,
            seed=7,
            data_id="d1",
            parent_run_id="abc",
            save_phase_checkpoints=False,
            resume_epochs="planned",
            metrics=metrics,
            monitor=monitor,
        ),
        "train_resume": NNTrainParams(n_epochs=1, resume_from_run_id="abc"),
        "trainer_minimal": NNTrainerParams(n_epochs=2, optims={"main": optim}),
        "trainer_full": NNTrainerParams(
            n_epochs=4,
            optims={"b": optim, "a": optim},
            schedulers={"a": scheduler},
            seed=0,
            data_id="d2",
            parent_run_id="abc",
            save_phase_checkpoints=False,
            auto_step_schedulers=False,
            metrics=metrics,
            monitor=monitor,
        ),
    }


def test_the_shared_params_state_is_pinned_and_round_trips():
    """FEAT-087: refactoring the shared validation and serialization keeps
    every state() (and so every run id) byte for byte."""
    import yaml

    for name, params in _shared_params_cases().items():
        assert params.state() == _PINNED_STATES[name], name
        assert type(params).from_state(params.state()).state() == _PINNED_STATES[name], name
        assert yaml.safe_dump(params.state(), sort_keys=True) == yaml.safe_dump(_PINNED_STATES[name], sort_keys=True)
