"""Boundary-validation tests for the base params dataclasses.

These cover the [[params-boundary-validation]] contract for `NNParams`
(the base class every net's params subclass derives from) and
`NNTrainParams`: numeric fields must fail-fast in `__post_init__` with a
`ValueError` when out of range, rather than building a malformed
nn.Linear / nn.Dropout or making training a silent no-op far from the
field's origin. Validation must never touch `state()` — it only rejects
invalid configs, so a valid config still hashes to the same run.id.

The file also holds later boundary regressions found by maintenance
reviews (optimizer momentum shapes, a warm-up past the default horizon,
overflowing integers, predict input dtypes, library warnings from a
loader-less `__main__`). The transformer-specific dimensions live in
`test_nn_transformer_params_builder.py`; most scheduler-field guards live
in `test_nn_scheduler_params_builder.py`; the NNTrainerParams `n_epochs`
guard lives in `test_trainer_params.py`.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from nnx.nn.enum.nets import Nets
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_train_params import NNTrainParams


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"dropout_prob": -0.1}, "0.0 <= dropout_prob <= 1.0"),
        ({"dropout_prob": 1.5}, "0.0 <= dropout_prob <= 1.0"),
        ({"input_dim": 0}, "input_dim > 0"),
        ({"input_dim": -3}, "input_dim > 0"),
        ({"output_dim": 0}, "output_dim > 0"),
        ({"hidden_dims": [16, 0, 8]}, "all hidden_dims > 0"),
        ({"hidden_dims": [-1]}, "all hidden_dims > 0"),
    ],
)
def test_nn_params_rejects_out_of_range_fields(overrides, match):
    kwargs = dict(dropout_prob=0.0, input_dim=4, output_dim=2)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=match):
        NNParams(**kwargs)


def test_nn_params_accepts_valid_boundary_values():
    """The guards must not reject legitimate edge values: dropout_prob at
    both ends of [0, 1] and an empty hidden_dims (no hidden layers)."""
    NNParams(dropout_prob=0.0, input_dim=4, output_dim=2)
    NNParams(dropout_prob=1.0, input_dim=1, output_dim=1, hidden_dims=[])
    NNParams(dropout_prob=0.5, input_dim=8, output_dim=3, hidden_dims=[16, 8])


@pytest.mark.parametrize("bad_n_epochs", [0, -1])
def test_nn_train_params_rejects_non_positive_n_epochs(bad_n_epochs):
    """`n_epochs` drives `range(params.n_epochs)` in NNModel.train, so a
    0/negative value would otherwise make training a silent no-op."""
    with pytest.raises(ValueError, match="n_epochs >= 1"):
        NNTrainParams(n_epochs=bad_n_epochs)


@pytest.mark.parametrize("owner", ["NNTrainParams", "NNTrainerParams"])
def test_resume_checkpoint_normalizes_to_its_tag_and_rejects_unknown_tags(owner):
    """A ``Checkpoints`` member serializes as its tag string — the enum and
    the string are one run identity and both dump as YAML — and an unknown
    tag fails at construction, not after an epoch has trained."""
    import yaml

    from nnx import Checkpoints, NNTrainParams
    from nnx.trainer import NNTrainerParams

    cls = NNTrainParams if owner == "NNTrainParams" else _trainer_params(NNTrainerParams)
    as_enum = cls(n_epochs=1, resume_from_run_id="a" * 32, resume_from_checkpoint=Checkpoints.BEST)
    as_text = cls(n_epochs=1, resume_from_run_id="a" * 32, resume_from_checkpoint="best")
    assert as_enum.resume_from_checkpoint == "best"
    assert as_enum.state() == as_text.state()
    assert "best" in yaml.safe_dump(as_enum.state())
    resume = "a" * 32
    assert cls(n_epochs=1, resume_from_run_id=resume, resume_from_checkpoint="custom_e3").resume_from_checkpoint == (
        "custom_e3"
    )
    for bad in ("LAST", "../best", "custom", 3, None):
        with pytest.raises(ValueError, match="resume_from_checkpoint"):
            cls(n_epochs=1, resume_from_run_id=resume, resume_from_checkpoint=bad)
    # Lineage only (no resume reads it): kept as given, so saved runs still load.
    assert cls(n_epochs=1, resume_from_checkpoint="custom").resume_from_checkpoint == "custom"


@pytest.mark.parametrize("owner", ["NNTrainParams", "NNTrainerParams"])
def test_seed_and_data_id_fail_at_construction(owner):
    import numpy as np

    from nnx import NNTrainParams
    from nnx.trainer import NNTrainerParams

    cls = NNTrainParams if owner == "NNTrainParams" else _trainer_params(NNTrainerParams)
    for bad in (-1, 1.5, True, 2**32):
        with pytest.raises(ValueError, match="seed"):
            cls(n_epochs=1, seed=bad)
    seeded = cls(n_epochs=1, seed=np.int64(7))
    assert type(seeded.seed) is int and seeded.state() == cls(n_epochs=1, seed=7).state()
    for bad in ("", "   ", 3):
        with pytest.raises(ValueError, match="data_id"):
            cls(n_epochs=1, data_id=bad)


def _trainer_params(cls):
    """``NNTrainerParams`` with its one required field filled in."""
    import functools

    from nnx import NNOptimParams, NNParamGroupSpec, Optims

    optim = NNOptimParams(
        name=Optims.ADAM,
        max_lr=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
        param_groups=[NNParamGroupSpec(name_pattern="*", lr=1e-3)],
    )
    return functools.partial(cls, optims={"all": optim})


@pytest.mark.parametrize("bad", [True, "0.1", float("nan")])
def test_dropout_probabilities_must_be_real_numbers(bad):
    with pytest.raises(ValueError, match="dropout_prob"):
        NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=bad)
    with pytest.raises(ValueError, match="dropout_probs"):
        NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=0.0, dropout_probs=[bad])
    assert NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=0).dropout_prob == 0  # ints still pass


@pytest.mark.parametrize("field", ["attn_dropout", "resid_dropout"])
@pytest.mark.parametrize("bad", [True, "0.1", float("nan")])
def test_transformer_dropout_probabilities_must_be_real_numbers(field, bad):
    from nnx import NNTransformerParams

    with pytest.raises(ValueError, match=field):
        NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
            **{field: bad},
        )


def test_a_lineage_tag_must_be_yaml_storable():
    import pathlib

    from nnx import NNTrainParams

    with pytest.raises(ValueError, match="resume_from_checkpoint"):
        NNTrainParams(n_epochs=1, parent_run_id="a" * 32, resume_from_checkpoint=pathlib.Path("x"))


def test_numpy_scalars_become_plain_floats_in_state():
    """A NumPy scalar passes validation; it must reach state() as a plain
    float, or run.yaml (yaml.safe_dump) fails after the first epoch. Python
    ints stay ints, so existing run ids never shift."""
    import numpy as np
    import yaml

    from nnx import NNOptimParams, NNParams, NNSchedulerParams, NNTransformerParams, Optims

    params = [
        NNParams(
            input_dim=2, output_dim=2, hidden_dims=[2], dropout_prob=np.float64(0.1), dropout_probs=[np.float32(0.5)]
        ),
        NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
            attn_dropout=np.float64(0.1),
            resid_dropout=np.float32(0.0),
            rope_base=np.float64(1e4),
        ),
        NNSchedulerParams(
            min_lr=np.float64(1e-6), factor=np.float32(0.5), patience=1, cooldown=0, threshold=np.float64(0.0)
        ),
        NNOptimParams(
            name=Optims.ADAM, max_lr=np.float32(1e-3), momentum=(np.float64(0.9), 0.999), weight_decay=np.float64(0.0)
        ),
    ]
    for p in params:
        yaml.safe_dump(p.state())  # raised RepresenterError for NumPy scalars
    assert NNParams(input_dim=2, output_dim=2, hidden_dims=[2], dropout_prob=0).state()["dropout_prob"] == 0
    assert type(NNParams(input_dim=2, output_dim=2, hidden_dims=[2], dropout_prob=0).dropout_prob) is int

    # Param groups (#515), on both optimizer variants: each number becomes
    # the float(value) it compares as, the pattern a plain str.
    from nnx import NNOptimFactoryParams, NNParamGroupSpec, OptimizerFactorySpec

    groups = [
        NNParamGroupSpec(name_pattern=np.str_("layers.0.*"), lr=np.float32(1e-3), weight_decay=np.float64(0.0)),
        NNParamGroupSpec(name_pattern="layers.1.*", lr_multiplier=np.float64(0.1), weight_decay=np.float32(0.5)),
    ]
    for optim in (
        NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=0.0, param_groups=groups),
        NNOptimFactoryParams(factory=OptimizerFactorySpec(id="acme.sgd", version=1), max_lr=1e-3, param_groups=groups),
    ):
        state = optim.state()
        yaml.safe_dump(state)  # raised RepresenterError for NumPy scalars
        first, second = state["param_groups"]
        assert first == {"name_pattern": "layers.0.*", "lr": float(np.float32(1e-3)), "weight_decay": 0.0}
        assert second == {"name_pattern": "layers.1.*", "lr_multiplier": 0.1, "weight_decay": 0.5}
        for group in (first, second):
            assert type(group["name_pattern"]) is str
            assert all(type(group[key]) is float for key in group if key != "name_pattern")
    # A Python int stays an int, so a plain config keeps its run id.
    assert NNParamGroupSpec(name_pattern="*", weight_decay=0).state() == {"name_pattern": "*", "weight_decay": 0}
    assert type(NNParamGroupSpec(name_pattern="*", weight_decay=0).weight_decay) is int


def test_an_integer_momentum_accepted_at_construction_is_valid_at_train_time():
    """momentum=0 (plain SGD) and betas=(0, 0) pass construction, so
    is_valid() (which train() checks) must accept them too."""
    from nnx import NNOptimParams, Optims

    assert NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0, weight_decay=0).is_valid()
    assert NNOptimParams(name=Optims.ADAM, max_lr=0.1, momentum=(0, 0), weight_decay=0).is_valid()


def _trainer_optims():
    from nnx import NNOptimParams, Optims

    return {"main": NNOptimParams(name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0)}


_TRAINER_OPTIMS = _trainer_optims()


@pytest.mark.parametrize("flag", ["save_phase_checkpoints", "overwrite_existing"])
@pytest.mark.parametrize("bad", [0, 1, "false"])
def test_train_params_flags_must_be_bools(flag, bad):
    from nnx import NNTrainParams
    from nnx.trainer import NNTrainerParams

    with pytest.raises(ValueError, match=flag):
        NNTrainParams(n_epochs=1, **{flag: bad})
    with pytest.raises(ValueError, match=flag):
        NNTrainerParams(n_epochs=1, optims=_TRAINER_OPTIMS, **{flag: bad})


def test_trainer_auto_step_schedulers_must_be_a_bool():
    from nnx.trainer import NNTrainerParams

    with pytest.raises(ValueError, match="auto_step_schedulers"):
        NNTrainerParams(n_epochs=1, optims=_TRAINER_OPTIMS, auto_step_schedulers="false")


def test_a_numpy_integer_setting_keeps_the_python_int_run_identity():
    import numpy as np

    from nnx import NNOptimParams, Optims

    plain = NNOptimParams(name=Optims.SGD, max_lr=1, momentum=0.9, weight_decay=0)
    numpy = NNOptimParams(name=Optims.SGD, max_lr=np.int64(1), momentum=0.9, weight_decay=np.int64(0))
    assert numpy.state() == plain.state()


@pytest.mark.parametrize(
    ("name", "momentum"),
    [("SGD", 0), ("SGD_NESTEROV", 1), ("ADAM", (0, 0)), ("ADAMW", (0, 0))],
)
def test_an_integer_momentum_builds_its_optimizer(name, momentum):
    """What construction and is_valid() accept, train() builds."""
    import torch

    from nnx import NNOptimParams, Optims
    from nnx.optimizers import build_optimizer

    params = NNOptimParams(name=getattr(Optims, name), max_lr=0.1, momentum=momentum, weight_decay=0)
    build_optimizer(torch.nn.Linear(2, 2), params)


def test_a_validation_record_with_only_extra_values_survives_idps_csv(tmp_path):
    """A custom eval step may report only extra values: the reloaded
    history keeps that record (concepts §6.2: val_edp, extra included)."""
    import pandas as pd

    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
    from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint
    from nnx.nn.params.nn_run import _read_idps_csv

    idp = NNIterationDataPoint(
        lr=0.1,
        iter_idx=0,
        epoch_idx=0,
        batch_idx=0,
        train_edp=NNEvaluationDataPoint(loss=1.0),
        val_edp=NNEvaluationDataPoint(extra={"bleu": 0.5}),
    )
    path = tmp_path / "idps.csv"
    pd.json_normalize(data=[idp.state()]).to_csv(path)
    (loaded,) = _read_idps_csv(str(path))
    assert loaded.val_edp is not None and loaded.val_edp.extra == {"bleu": 0.5}


def test_tie_embeddings_must_be_a_bool():
    from nnx import NNTransformerParams

    with pytest.raises(ValueError, match="tie_embeddings"):
        NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
            tie_embeddings="false",
        )


@pytest.mark.parametrize(
    "bad",
    [{"schedulers": None}, {"optims": {"a": "not-params"}}, {"schedulers": {"main": "cosine"}}],
    ids=["schedulers-none", "optims-entry", "schedulers-entry"],
)
def test_trainer_params_containers_are_checked_at_construction(bad):
    from nnx.trainer import NNTrainerParams

    fields = {"optims": _TRAINER_OPTIMS, **bad}
    with pytest.raises(ValueError, match="NNTrainerParams"):
        NNTrainerParams(n_epochs=1, **fields)


def test_enum_fields_refuse_plain_strings():
    """A string entered state() and the run id, then failed far away as
    "'str' object is not callable"."""
    from nnx import NNOptimParams, NNParams

    with pytest.raises(TypeError, match="activation"):
        NNParams(input_dim=2, output_dim=2, hidden_dims=[2], dropout_prob=0.0, activation="relu")
    with pytest.raises(TypeError, match="activations"):
        NNParams(input_dim=2, output_dim=2, hidden_dims=[2], dropout_prob=0.0, activations=["relu"])
    with pytest.raises(TypeError, match="NNOptimParams.name"):
        NNOptimParams(name="adam", max_lr=0.1, momentum=(0.9, 0.999), weight_decay=0.0)


@pytest.mark.parametrize("bad", ["cpu", None, 3, torch.nn.CrossEntropyLoss])
def test_a_device_or_loss_that_is_not_its_enum_member_is_refused(bad):
    """``"cpu"`` gave the default's run id and failed as ``'str' object is not callable``; a loss class trained
    a run that no reader could load."""
    with pytest.raises(TypeError, match="NNModelParams.device must be a Devices member"):
        NNModelParams(net=Nets.FEED_FWD, device=bad)
    with pytest.raises(TypeError, match="NNModelParams.loss must be a Losses member"):
        NNModelParams(net=Nets.FEED_FWD, loss=bad)


@pytest.mark.parametrize("bad", ["adam", None, torch.optim.Adam])
def test_an_optimizer_or_scheduler_config_of_the_wrong_type_is_refused(bad):
    with pytest.raises(TypeError, match="NNTrainParams.optim must be an NNOptimParams or an NNOptimFactoryParams"):
        NNTrainParams(n_epochs=1, optim=bad)
    with pytest.raises(TypeError, match="NNTrainParams.scheduler must be an NNSchedulerParams"):
        NNTrainParams(n_epochs=1, scheduler=bad)


def test_a_warmup_longer_than_its_schedule_is_refused():
    from nnx import NNSchedulerParams, Schedulers

    with pytest.raises(ValueError, match="warmup_steps <= total_steps"):
        NNSchedulerParams(
            kind=Schedulers.LINEAR_WARMUP_DECAY,
            min_lr=0.0,
            factor=0.5,
            patience=0,
            cooldown=0,
            threshold=0.0,
            warmup_steps=10,
            total_steps=5,
        )


def _scheduler_kwargs() -> dict:
    return dict(min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0)


@pytest.mark.parametrize(
    "kind", ["ONE_CYCLE", "STEP", "COSINE_ANNEALING", "REDUCE_LR_ON_PLATEAU", None], ids=lambda k: str(k)
)
def test_a_kind_that_ignores_warmup_steps_accepts_one_longer_than_total_steps(kind):
    """#546: only LINEAR_WARMUP_DECAY reads warmup_steps, so the other kinds
    keep an unused one (a kind switch in a sweep or config dict), as on
    0.4.1, and their saved runs load with the same state()."""
    from nnx import NNSchedulerParams, Schedulers

    p = NNSchedulerParams(
        kind=None if kind is None else getattr(Schedulers, kind), total_steps=10, warmup_steps=20, **_scheduler_kwargs()
    )
    loaded = NNSchedulerParams.from_state(p.state())
    assert loaded == p
    assert loaded.state() == p.state()
    assert p.state()["warmup_steps"] == 20


def test_an_unused_warmup_steps_leaves_the_one_cycle_lr_trace_unchanged():
    import torch

    from nnx import NNSchedulerParams, Schedulers

    def trace(**extra):
        optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)
        params = NNSchedulerParams(
            kind=Schedulers.ONE_CYCLE, max_lr=0.1, total_steps=10, **_scheduler_kwargs(), **extra
        )
        scheduler = Schedulers.ONE_CYCLE(optimizer, params, n_epochs=10)
        lrs = []
        for _ in range(10):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        return lrs

    assert trace(warmup_steps=20) == trace()


def test_a_linear_warmup_longer_than_its_schedule_is_refused_by_from_state():
    """The 0.3.0 rule: a saved LINEAR_WARMUP_DECAY run whose warm-up exceeds
    its schedule no longer loads (it never reached its peak LR)."""
    from nnx import NNSchedulerParams, Schedulers

    with pytest.raises(ValueError, match="warmup_steps <= total_steps, got 5 > 2"):
        NNSchedulerParams(kind=Schedulers.LINEAR_WARMUP_DECAY, warmup_steps=5, total_steps=2, **_scheduler_kwargs())
    state = {**_scheduler_kwargs(), "kind": "linear_warmup_decay", "warmup_steps": 5, "total_steps": 2}
    with pytest.raises(ValueError, match="warmup_steps <= total_steps, got 5 > 2"):
        NNSchedulerParams.from_state(state)


@pytest.mark.parametrize(("name", "momentum"), [("ADAM", 0.9), ("SGD", (0.9, 0.999))])
def test_a_momentum_of_the_wrong_shape_fails_with_a_reason_when_built(name, momentum):
    """Constructible by design (ExperimentPlan.validate reports it); a
    direct build_optimizer names the problem instead of a bare assert."""
    import torch

    from nnx import NNOptimParams, Optims
    from nnx.optimizers import build_optimizer

    params = NNOptimParams(name=getattr(Optims, name), max_lr=0.1, momentum=momentum, weight_decay=0.0)
    assert not params.is_valid()
    with pytest.raises(ValueError, match="pair|one real momentum"):
        build_optimizer(torch.nn.Linear(2, 2), params)


def test_a_warmup_longer_than_the_default_horizon_is_refused_when_built():
    import torch

    from nnx import NNSchedulerParams, Schedulers

    params = NNSchedulerParams(
        kind=Schedulers.LINEAR_WARMUP_DECAY,
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
        warmup_steps=10,
    )
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)
    with pytest.raises(ValueError, match="warmup_steps"):
        Schedulers.LINEAR_WARMUP_DECAY(optimizer, params, n_epochs=3)
    # #546 scopes the constructor check to this kind; the build-time one
    # still refuses a warm-up past a default horizon of 2 epochs.
    short = NNSchedulerParams(kind=Schedulers.LINEAR_WARMUP_DECAY, warmup_steps=5, **_scheduler_kwargs())
    with pytest.raises(ValueError, match=r"warmup_steps \(5\) must be <= the schedule's total_steps \(2\)"):
        Schedulers.LINEAR_WARMUP_DECAY(optimizer, short, n_epochs=2)


def test_predict_takes_numpy_float64_input():
    """NumPy's default float64 failed in the first Linear (Double vs Float)."""
    import numpy as np

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams

    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    result = model.predict(np.random.default_rng(0).standard_normal((3, 4)))
    assert result.logits.shape == (3, 3)


def test_evaluation_metrics_print_their_values():
    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint

    text = repr(NNEvaluationDataPoint(loss=1.0, extra={"bleu": 0.5}))
    assert "{'bleu': 0.5}" in text and "object at 0x" not in text


def test_an_int_too_large_for_a_float_is_a_field_naming_value_error():
    from nnx import NNOptimParams

    with pytest.raises(ValueError, match="max_lr"):
        NNOptimParams.builder().adam(max_lr=10**400).build()


def test_multi_line_plot_refuses_more_lines_than_dash_styles():
    pytest.importorskip("plotly")
    from nnx.vis_utils import VisUtils

    xs = [0, 1]
    with pytest.raises(ValueError, match="at most 4 lines"):
        VisUtils.multi_line_plot(xs, [[[0, 1]] * 5], "t", (["g"], [str(i) for i in range(5)]), "x", "y")


@pytest.mark.parametrize("filters", ["default", "ignore"])
def test_a_library_warning_from_a_main_without_a_loader_warns_and_never_crashes(filters):
    """`python -c` / a REPL / a notebook `__main__` has no source loader:
    looking its line up raised ImportError (ValueError in IPython) before any
    filter ran, aborting train() / predict() instead of warning."""
    import subprocess
    import sys

    code = (
        f"import warnings; warnings.simplefilter({filters!r})\n"
        "from nnx.nn.callbacks import _warn_at_user_frame\n"
        "_warn_at_user_frame('probe warning', UserWarning)\n"
        "print('survived')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "survived" in done.stdout
    assert ("probe warning" in done.stderr) == (filters == "default")


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_a_plateau_factor_of_one_or_more_is_refused_at_construction(factor):
    from nnx import NNSchedulerParams

    with pytest.raises(ValueError, match="factor < 1 for a plateau"):
        NNSchedulerParams(min_lr=1e-7, factor=factor, patience=1, cooldown=0, threshold=1e-3)


@pytest.mark.parametrize("script", ["check_feature_composition.py", "check_export_conformance.py"])
def test_gate_scripts_parse_their_arguments_under_python_oo(script):
    """-OO strips docstrings; the argparse description must not need one."""
    import subprocess
    import sys

    from tests._repo_files import repo_file

    path = repo_file("scripts", script)
    done = subprocess.run([sys.executable, "-OO", str(path), "--help"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("epochs", [["3"], [-1], [2.5], 3, "3"])
def test_model_checkpoint_epochs_that_never_match_are_refused(epochs):
    from nnx.nn.callbacks import ModelCheckpoint

    with pytest.raises(ValueError, match="epochs"):
        ModelCheckpoint(epochs=epochs)
    assert ModelCheckpoint(epochs=[0, 2]).epochs == {0, 2}


@pytest.mark.parametrize(
    ("epochs", "saved"),
    [
        (np.array([0]), {0}),
        (np.array([0, 2]), {0, 2}),
        (np.array([], dtype=int), set()),
        (range(3), {0, 1, 2}),
        ([], set()),
        (None, set()),
    ],
)
def test_model_checkpoint_reads_epochs_from_an_array_as_from_a_list(epochs, saved):
    from nnx.nn.callbacks import ModelCheckpoint

    assert ModelCheckpoint(epochs=epochs).epochs == saved


def test_public_moe_and_vit_constructors_refuse_float_and_bool_sizes():
    from nnx import MoELinear, ViTNN

    with pytest.raises(ValueError, match="top_k"):
        MoELinear(3, 2, num_experts=4, top_k=2.0)
    with pytest.raises(ValueError, match="top_k"):
        MoELinear(3, 2, num_experts=4, top_k=True)
    with pytest.raises(ValueError, match="ffn_mult"):
        ViTNN(image_size=8, patch_size=4, in_channels=1, d_model=8, n_layers=1, n_heads=2, ffn_mult=1.5)
    with pytest.raises(ValueError, match="attn_dropout"):
        ViTNN(image_size=8, patch_size=4, in_channels=1, d_model=8, n_layers=1, n_heads=2, attn_dropout=True)


def test_a_refused_task_accumulator_leaves_the_training_modes(monkeypatch):
    """The accumulator was built after eval(), outside the restoring try."""
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, TaskSpec
    from nnx.nn import nn_model as nn_model_module

    model = NNModel(
        net_params=NNParams(input_dim=2, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2)
        ),
    )
    model.net.train()

    def refuse(adapter, who):
        raise ValueError("no bounded accumulator")

    monkeypatch.setattr(nn_model_module, "_bounded_task_accumulator", refuse)
    with pytest.raises(ValueError, match="no bounded accumulator"):
        nn_model_module._evaluate_task(
            model, [(torch.randn(2, 2), torch.tensor([0, 1]))], None, None, bounded=True, who="t"
        )
    assert model.net.training


def test_numpy_string_labels_are_stored_yaml_safe():
    """np.str_ passes isinstance(str) but yaml.safe_dump refuses it: a run
    with DataFrame-derived labels trained, then failed to save run.yaml."""
    import numpy as np
    import yaml

    from nnx import TaskSpec
    from nnx.prediction import ProbabilitySpec

    labels = list(np.array(["cat", "dog"]))
    for spec in (TaskSpec.categorical(2, labels=labels), ProbabilitySpec(kind="categorical", labels=labels)):
        assert all(type(label) is str for label in spec.labels)
        yaml.safe_dump(spec.state())


def test_bootstrap_accepts_numpy_scalars_as_plain_numbers():
    import numpy as np

    from nnx.comparison import Bootstrap

    boot = Bootstrap(seed=np.int64(3), resamples=np.int32(10), level=np.float32(0.9))
    assert (type(boot.seed), type(boot.resamples), type(boot.level)) == (int, int, float)


def test_decision_results_validate_ids_and_vendor_scores_at_construction():
    from nnx.decisions import ChoiceResult, InvalidDecisionResponse, ScoreResult

    with pytest.raises(InvalidDecisionResponse, match="non-empty strings"):
        ChoiceResult("d", ((1, 0.5), (2, 0.5)))
    with pytest.raises(InvalidDecisionResponse, match="vendor_score"):
        ScoreResult("d", (("a", 0.5), ("b", 0.5)), vendor_score=float("nan"))


@pytest.mark.parametrize(
    "build",
    [
        lambda: __import__("nnx").ViTBlock(d_model=8, n_heads=2, ffn_mult=1.5),
        lambda: __import__("nnx").ViTBlock(d_model=True, n_heads=1),
        lambda: __import__("nnx").ViTBlock(d_model=8, n_heads=2, resid_dropout=True),
        lambda: __import__("nnx").MoELinear(3, 2, num_experts=4.0),
        lambda: __import__("nnx").MoELinear(True, 2, num_experts=4),
    ],
    ids=["vit-block-ffn-mult", "vit-block-bool-width", "vit-block-bool-dropout", "moe-float-experts", "moe-bool-in"],
)
def test_every_public_block_constructor_refuses_float_and_bool_counts(build):
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("count", [-1, 2.5, True])
def test_generate_refuses_a_max_new_tokens_that_is_not_a_count(count):
    from nnx import GenerativeNNModel

    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerativeNNModel.generate(object(), "hi", max_new_tokens=count)  # type: ignore[arg-type]


@pytest.mark.parametrize("k", [2.5, True, float("nan"), 0])
def test_top_k_filter_refuses_what_its_pipeline_stage_refuses(k):
    from nnx.generation.logits_processors import TopKFilter

    with pytest.raises(ValueError, match="top_k"):
        TopKFilter(k)


def test_numpy_strings_and_bools_in_configs_are_stored_as_plain_values():
    import numpy as np
    import yaml

    from nnx.models import ModelSpec
    from nnx.monitors import MetricSpec
    from nnx.provenance import ExperimentManifest

    spec = ModelSpec("my.enc", 1, {"act": np.str_("relu"), "on": np.True_})
    yaml.safe_dump(spec.state())
    yaml.safe_dump(MetricSpec("acc", config={"k": np.str_("x")}).state())
    plain = ExperimentManifest(config={"on": True, "s": "x"})
    assert ExperimentManifest(config={"on": np.True_, "s": np.str_("x")}).fingerprint() == plain.fingerprint()
    # NumPy-string keys and decision ids too.
    yaml.safe_dump(ModelSpec("my.enc", 1, {np.str_("k"): 1}).state())
    assert (
        ExperimentManifest(config={np.str_("k"): 1}).fingerprint() == ExperimentManifest(config={"k": 1}).fingerprint()
    )
    from nnx.decisions import ChoiceResult

    result = ChoiceResult("d", ((np.str_("a"), 0.5), (np.str_("b"), 0.5)))
    assert all(type(option_id) is str for option_id, _ in result.distribution)

    # Identity, lineage, metric and monitor strings reach state() as plain
    # str (#515); each failed yaml.safe_dump, most after a trained epoch.
    from nnx import NNSchedulerParams, NNTrainParams, Schedulers, TaskSpec
    from nnx.monitors import MonitorSpec
    from nnx.optimizers import OptimizerFactorySpec

    s = np.str_
    assert type(ModelSpec(s("my.enc"), 1).state()["id"]) is str
    assert type(OptimizerFactorySpec(s("acme.sgd"), 1).state()["id"]) is str
    assert type(TaskSpec(s("categorical"), 2).state()["kind"]) is str
    metric = MetricSpec(s("accuracy"), name=s("acc")).state()
    assert (type(metric["id"]), type(metric["name"])) == (str, str)
    monitor = MonitorSpec(
        metric=s("loss"), split=s("train"), mode=s("max"), on_missing=s("error"), on_nonfinite=s("error")
    ).state()
    assert {name: type(monitor[name]) for name in ("metric", "split", "mode", "on_missing", "on_nonfinite")} == {
        "metric": str,
        "split": str,
        "mode": str,
        "on_missing": str,
        "on_nonfinite": str,
    }
    scheduler = NNSchedulerParams(
        min_lr=0.0, factor=0.5, patience=1, cooldown=0, threshold=0.0, kind=Schedulers.STEP, clock=s("optimizer_update")
    )
    assert type(scheduler.state()["clock"]) is str
    run_id = "4c968b3c916f88b0f36bdfd2fc855938"
    for train in (
        NNTrainParams(
            n_epochs=1,
            data_id=s("ds-1"),
            parent_run_id=s(run_id),
            resume_from_checkpoint=s("best"),
            resume_epochs=s("planned"),
        ),
        NNTrainParams(n_epochs=1, resume_from_run_id=s(run_id), resume_from_checkpoint=s("best")),
    ):
        state = train.state()
        yaml.safe_dump(state)
        assert all(type(state[key]) is str for key in ("parent_run_id", "parent_checkpoint"))
        assert type(train.resume_from_run_id or train.parent_run_id) is str
    planned = NNTrainParams(n_epochs=1, data_id=s("ds-1"), resume_epochs=s("planned")).state()
    assert (type(planned["data_id"]), type(planned["resume_epochs"])) == (str, str)


def test_link_categories_refuse_a_bare_string():
    import torch

    from nnx.link_tasks import LinkTaskError, split_links

    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    with pytest.raises(LinkTaskError, match="not the string"):
        split_links(edges, 4, val=1, test=1, seed=0, edge_labels=[0, 1, 1, 0], categories="ab")


@pytest.mark.parametrize("field,value", [("max_prompt_len", True), ("max_response_len", 2.5), ("pad_token_id", -1)])
def test_preference_dataset_validates_lengths_and_pad_id_before_encoding(field, value):
    from nnx import NNPreferenceDataset

    class Refuse:
        def encode(self, text):
            raise AssertionError("encoded before validating")

    with pytest.raises(ValueError, match=field):
        NNPreferenceDataset(prompts=["p"], chosen=["c"], rejected=["r"], tokenizer=Refuse(), **{field: value})


def test_to_onnx_takes_a_float64_numpy_example(tmp_path):
    pytest.importorskip("onnx")
    import numpy as np

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams

    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    model.to_onnx(str(tmp_path / "m.onnx"), np.zeros((2, 4)))
    assert (tmp_path / "m.onnx").exists()


def test_checkpoint_to_file_refuses_an_unknown_format_before_creating_a_directory(tmp_path):
    from nnx import NNCheckpoint

    target = tmp_path / "new" / "sub" / "c.pt"
    with pytest.raises(ValueError, match="unknown checkpoint format"):
        NNCheckpoint.to_file(object(), str(target), format="pt")  # type: ignore[arg-type]
    assert not (tmp_path / "new").exists()


def test_validate_response_refuses_a_non_question_as_a_request_error():
    from nnx.decisions import InvalidDecisionRequest, validate_response

    with pytest.raises(InvalidDecisionRequest, match="not a decision question"):
        validate_response("x", 0.5)  # type: ignore[arg-type]


def test_temperature_scaling_does_not_overflow_half_precision_logits():
    """fp16 logits / a small T overflowed to several +inf, which the sampler
    reads as the greedy marker and resolves to the first one, not the argmax."""
    import torch

    from nnx.generation.logits_processors import TemperatureScaling
    from nnx.generation.sampling import sample_next_token

    logits = torch.tensor([[8.0, 10.0, -3.0]], dtype=torch.float16)
    scaled = TemperatureScaling(1e-4)(logits, [])
    assert torch.isfinite(scaled).all()
    assert int(sample_next_token(scaled, generator=torch.Generator().manual_seed(0))) == 1


@pytest.mark.parametrize("kwargs", [{"stop": "END"}, {"stop": [""]}, {"seed": 0.7}, {"seed": True}, {"seed": -1}])
def test_generate_validates_stop_and_seed(kwargs):
    from nnx import GenerativeNNModel

    with pytest.raises(ValueError, match="stop|seed"):
        GenerativeNNModel.generate(object(), "hi", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("make", "shown"),
    [
        (lambda: iter([""]), "['']"),
        (lambda: (s for s in ["END", ""]), "['END', '']"),
        (lambda: map(str.strip, ["END", " "]), "['END', '']"),
        (lambda: filter(None, ["END", 3]), "['END', 3]"),
        (lambda: [""], "['']"),
        (lambda: ("END", ""), "('END', '')"),
        (lambda: {""}, "{''}"),
        (lambda: "END", "'END'"),
    ],
    ids=["iter", "generator", "map", "filter", "list", "tuple", "set", "str"],
)
def test_an_invalid_stop_is_refused_showing_its_items(make, shown):
    """#559: the message formatted the caller's object, which for a one-shot
    iterable the check had just consumed (``<list_iterator object at ...>``).
    An iterator shows the items read; any other value (a list, tuple, set
    or string) reads as before."""
    from nnx import GenerativeNNModel

    with pytest.raises(ValueError, match=re.escape(f"stop must be a list of non-empty strings, got {shown}")) as caught:
        GenerativeNNModel.generate(object(), "hi", stop=make())  # type: ignore[arg-type]
    assert "object at" not in str(caught.value)


def test_softened_kl_refuses_single_logit_and_mismatched_shapes():
    """A softmax over one logit is always 1 (a zero soft loss that trains
    nothing); a mismatched teacher would broadcast."""
    import torch

    from nnx._step_helpers import softened_kl

    with pytest.raises(ValueError, match="at least 2 class logits"):
        softened_kl(torch.randn(4, 1), torch.randn(4, 1), 4.0)
    with pytest.raises(ValueError, match="student's shape"):
        softened_kl(torch.randn(4, 10), torch.randn(4, 1), 4.0)


def test_paradigm_predictions_threshold_a_bce_head():
    import torch

    from nnx._step_helpers import predicted_labels

    logits = torch.tensor([[3.0], [2.0], [1.0], [-2.0]])
    assert predicted_labels(torch.nn.BCEWithLogitsLoss(), logits).flatten().tolist() == [1, 1, 1, 0]
    assert predicted_labels(torch.nn.CrossEntropyLoss(), torch.tensor([[0.0, 1.0]])).tolist() == [1]


def test_experiment_manifest_keeps_one_shot_labels():
    import numpy as np

    from nnx.provenance import ExperimentManifest

    once = ExperimentManifest(labels=(x for x in ["cat", "dog"]))
    assert once.labels == ("cat", "dog")
    assert all(type(label) is str for label in ExperimentManifest(labels=np.array(["cat", "dog"])).labels)
    assert once.fingerprint() == ExperimentManifest(labels=["cat", "dog"]).fingerprint()


def test_wildcard_peft_refuses_a_multihead_attention_projection():
    import torch

    from nnx import apply_lora_to

    class WithAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.MultiheadAttention(8, 2, batch_first=True)
            self.head = torch.nn.Linear(8, 2)

    with pytest.raises(ValueError, match="MultiheadAttention"):
        apply_lora_to(WithAttention(), "*", r=2)


def test_deepen_refuses_a_feed_fwd_subclass_with_its_own_forward():
    from nnx import Activations, deepen
    from nnx.nn.net.feed_fwd_nn import FeedFwdNN

    class Residual(FeedFwdNN):
        def forward(self, x):
            return super().forward(x) + 0.0

    net = Residual(NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU))
    with pytest.raises(ValueError, match="stock forward"):
        deepen(net, after_layer_name="layers.0")


def test_a_registered_run_renders_its_factory():
    from nnx.models import ModelSpec
    from nnx.nn.params.nn_run import _descriptor_fields

    a = dict(_descriptor_fields(ModelSpec("acme.encoder", 1, {"width": 4})))
    b = dict(_descriptor_fields(ModelSpec("other.decoder", 3, {"width": 4})))
    assert a["factory"] == "acme.encoder@v1" and b["factory"] == "other.decoder@v3"


def _binary_ffn(seed: int = 0):
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams

    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(input_dim=3, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.BINARY_CROSS_ENTROPY),
    )


def test_alpha_zero_distillation_trains_a_binary_head(tmp_path, monkeypatch):
    """alpha=0 is plain supervised training: the single-logit refusal of the
    soft term must not block it (a cycle-15 regression)."""
    import torch

    from nnx import NNOptimParams, NNTrainParams
    from nnx.paradigms.distillation import feature_kd_train_step_factory, kd_train_step_factory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    loader = [(torch.randn(4, 3), torch.randint(0, 2, (4, 1)).float())]
    teacher = _binary_ffn(1)
    from nnx import Trainer
    from nnx.objectives import kd_objective
    from nnx.trainer import NNTrainerParams

    run = Trainer(_binary_ffn()).train(
        params=NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(loader)
        .optimizer("all", NNOptimParams.builder().sgd(max_lr=0.1).build())
        .build(),
        objective=kd_objective(teacher, alpha=0.0),
    )
    assert run.idps and run.idps[-1].train_edp.loss is not None
    for i, step in enumerate(
        (
            kd_train_step_factory(teacher, alpha=0.0),
            feature_kd_train_step_factory(teacher, auxiliary_layers={"layers.0": "layers.0"}, alpha=0.0, beta=0.5),
        )
    ):
        params = NNTrainParams(
            n_epochs=1, train_loader=loader, optim=NNOptimParams.builder().sgd(max_lr=0.1).build(), data_id=f"kd{i}"
        )
        _binary_ffn().train(params=params, train_step_fn=step)


def test_born_again_refuses_a_binary_head_before_generation_zero(tmp_path, monkeypatch):
    import os

    import torch

    from nnx import NNOptimParams, NNTrainParams
    from nnx.paradigms.born_again import born_again_train

    monkeypatch.chdir(tmp_path)
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(torch.randn(4, 3), torch.randint(0, 2, (4, 1)).float())],
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
    )
    with pytest.raises(ValueError, match="single output"):
        born_again_train(_binary_ffn(), train_params=params, generations=2)
    assert not os.path.exists("runs")


@pytest.mark.parametrize("layer", ["TransformerEncoderLayer", "TransformerDecoderLayer"])
def test_wildcard_peft_refuses_a_transformer_encoder_layer(layer):
    import torch

    from nnx import apply_lora_to

    with pytest.raises(ValueError, match=layer):
        apply_lora_to(getattr(torch.nn, layer)(8, 2, 16, batch_first=True), "linear*", r=2)


@pytest.mark.parametrize("paradigm", ["mixup", "cutmix", "moe"])
def test_paradigm_steps_record_bce_accuracy_by_threshold(paradigm, tmp_path, monkeypatch):
    """A single-logit BCE head with positive logits and all-ones targets is
    right everywhere; an argmax over one logit would score 0."""
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.paradigms.augmentation import cutmix_train_step_factory, mixup_train_step_factory
    from nnx.paradigms.moe import moe_train_step_factory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = NNModel(
        net_params=NNParams(input_dim=12, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.BINARY_CROSS_ENTROPY),
    )
    with torch.no_grad():
        for layer in model.net.layers:
            layer.weight.zero_()
            layer.bias.fill_(5.0)  # every logit positive whatever the input
    X = torch.randn(4, 3, 2, 2) if paradigm == "cutmix" else torch.randn(4, 12)
    step = {
        "mixup": lambda: mixup_train_step_factory(alpha=0.4),
        "cutmix": lambda: cutmix_train_step_factory(alpha=1.0),
        "moe": lambda: moe_train_step_factory(),
    }[paradigm]()
    run = model.train(
        params=NNTrainParams(
            n_epochs=1, train_loader=[(X, torch.ones(4, 1))], optim=NNOptimParams.builder().sgd(max_lr=1e-6).build()
        ),
        train_step_fn=step,
    )
    assert run.idps[0].train_edp.accuracy == pytest.approx(1.0)


def test_forward_benchmarks_digest_modules_with_non_tensor_state():
    import torch

    from nnx.benchmarking import _weights_digest

    class WithExtra(torch.nn.Linear):
        def get_extra_state(self):
            return {"note": "x"}

        def set_extra_state(self, state):
            pass

    assert len(_weights_digest(WithExtra(2, 2))) == 64


def test_export_bundle_refuses_the_best_pointer(tmp_path):
    from nnx.bundles import BundleError, export_bundle

    with pytest.raises(BundleError, match="own id"):
        export_bundle("best", str(tmp_path / "out"))


@pytest.mark.parametrize("execution", [{"meta": {1: 2}}, {"t": (1, 2)}, {1: "a"}])
def test_benchmark_record_execution_must_round_trip(execution):
    from nnx.decisions.benchmark import BenchmarkError, Record

    with pytest.raises(BenchmarkError, match="execution"):
        Record("s1", "d", "p", "answered", distribution=(("a", 0.5), ("b", 0.5)), execution=execution)


def test_sgd_nesterov_needs_momentum_and_scheduler_kind_needs_the_enum():
    from nnx import NNOptimParams, NNSchedulerParams, Optims

    with pytest.raises(ValueError, match="SGD_NESTEROV requires momentum"):
        NNOptimParams(name=Optims.SGD_NESTEROV, max_lr=0.1, weight_decay=0.0, momentum=0.0)
    with pytest.raises(TypeError, match="Schedulers member"):
        NNSchedulerParams(min_lr=0.0, factor=0.5, patience=1, cooldown=0, threshold=0.0, kind="step")  # type: ignore[arg-type]


def test_a_model_checkpoint_tag_shaped_like_a_sidecar_is_not_deleted(tmp_path):
    from nnx.nn.params.nn_checkpoint import _generation_sidecar_paths

    ckpt = tmp_path / "last.pt"
    keep = tmp_path / "last.pt.opt.keep_e1.pt"
    sidecar = tmp_path / ("last.pt.opt." + "a" * 32 + ".pt")
    for path in (ckpt, keep, sidecar):
        path.write_bytes(b"")
    assert _generation_sidecar_paths(str(ckpt)) == [str(sidecar)]


def test_a_recipe_refuses_a_linear_its_parent_reads_directly():
    """The apply_*_to helpers refuse it; a recorded recipe trained, then
    failed in eval (the encoder layer's fast path reads the weight)."""
    import torch

    from nnx import Losses, NNModel, NNModelParams
    from nnx.models import ModelSpec, register_model_factory
    from nnx.transforms import RecipeError, TransformRecipe, lora

    register_model_factory(
        "tests.encoder_layer",
        1,
        lambda config: torch.nn.Sequential(torch.nn.TransformerEncoderLayer(8, 2, 16, batch_first=True)),
        replace=True,
    )
    model = NNModel(params=NNModelParams(net=ModelSpec("tests.encoder_layer", 1), loss=Losses.MEAN_SQUARED_ERROR))
    with pytest.raises(RecipeError, match="reads its weight directly"):
        TransformRecipe((lora("0.linear1", r=2, alpha=4.0),)).validate(model)


@pytest.mark.parametrize("paradigm", ["moe", "distillation", "feature distillation"])
def test_moe_refuses_regression_targets_before_updating(paradigm, tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)  # the refusal comes after the run is admitted

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.paradigms.distillation import feature_kd_train_step_factory, kd_train_step_factory
    from nnx.paradigms.moe import moe_train_step_factory

    def build():
        return NNModel(
            net_params=NNParams(
                input_dim=3, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR),
        )

    model = build()
    step = {
        "moe": lambda: moe_train_step_factory(),
        "distillation": lambda: kd_train_step_factory(build(), alpha=0.5),
        "feature distillation": lambda: feature_kd_train_step_factory(
            build(), auxiliary_layers={"layers.0": "layers.0"}, alpha=0.5, beta=0.5
        ),
    }[paradigm]()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(ValueError, match=f"{paradigm} step scores classification only"):
        model.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=[(torch.randn(4, 3), torch.randn(4, 2))],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            ),
            train_step_fn=step,
        )
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())


def test_weighted_accuracy_reads_ignored_and_probability_targets():
    import torch

    from nnx.paradigms.augmentation import _weighted_acc

    y_hat = torch.tensor([0, 1, 1, 0])
    ignored = torch.tensor([0, 1, -100, -100])
    assert _weighted_acc(torch.nn.CrossEntropyLoss(), y_hat, ignored, ignored, 1.0) == pytest.approx(1.0)
    probabilities = torch.nn.functional.one_hot(torch.tensor([0, 1, 1, 0]), 2).float()
    assert _weighted_acc(torch.nn.CrossEntropyLoss(), y_hat, probabilities, probabilities, 0.5) == pytest.approx(1.0)


def test_kd_and_moe_records_skip_ignored_rows(tmp_path, monkeypatch):
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.paradigms.distillation import kd_train_step_factory
    from nnx.paradigms.moe import moe_train_step_factory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    def model():
        net = NNModel(
            net_params=NNParams(
                input_dim=3, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )
        with torch.no_grad():
            for layer in net.net.layers:
                layer.weight.zero_()
                layer.bias.zero_()
            net.net.layers[-1].bias[1] = 5.0  # always predicts class 1
        return net

    loader = [(torch.randn(4, 3), torch.tensor([1, 1, -100, -100]))]
    for i, step in enumerate((kd_train_step_factory(model(), alpha=0.5), moe_train_step_factory())):
        run = model().train(
            params=NNTrainParams(
                n_epochs=1, train_loader=loader, optim=NNOptimParams.builder().sgd(max_lr=1e-9).build(), data_id=f"r{i}"
            ),
            train_step_fn=step,
        )
        assert run.idps[0].train_edp.accuracy == pytest.approx(1.0)  # the two scored rows, not 2 of 4


def test_the_progress_bar_names_a_loss_fallback():
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams
    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint

    class Bar:
        text = ""

        def set_postfix_str(self, text):
            Bar.text = text

    model = NNModel(
        net_params=NNParams(input_dim=2, output_dim=2, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.1)
    model._update_tqdm_postfix(Bar(), optimizer, None, NNEvaluationDataPoint(loss=1.0), None)
    assert Bar.text.startswith("train.loss=")
    model._update_tqdm_postfix(Bar(), optimizer, None, NNEvaluationDataPoint(loss=1.0, error=0.25), None)
    assert Bar.text.startswith("train.error=")


def test_a_parameter_unfrozen_outside_the_optimizer_is_warned_about(tmp_path, monkeypatch):
    """param_groups leaves out parameters frozen at build time: unfreezing
    one later trains nothing, so the loop warns instead of staying silent."""
    import torch

    from nnx import (
        Activations,
        Callback,
        Devices,
        Losses,
        Nets,
        NNModel,
        NNModelParams,
        NNOptimParams,
        NNParamGroupSpec,
        NNTrainParams,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    model.freeze("layers.0.*")

    class Unfreeze(Callback):
        def on_epoch_end(self, ctx) -> None:
            ctx.model.unfreeze("*")

    optim = NNOptimParams.builder().sgd(max_lr=0.1).param_groups([NNParamGroupSpec(name_pattern="*")]).build()
    with pytest.warns(RuntimeWarning, match="no optimizer owns them"):
        model.train(
            params=NNTrainParams(
                n_epochs=2, train_loader=[(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))], optim=optim
            ),
            callbacks=[Unfreeze()],
        )


@pytest.mark.parametrize("paradigm", ["mixup", "cutmix"])
def test_mixup_and_cutmix_refuse_regression_targets_before_updating(paradigm, tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)  # the refusal comes after the run is admitted

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.paradigms.augmentation import cutmix_train_step_factory, mixup_train_step_factory

    model = NNModel(
        net_params=NNParams(input_dim=12, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR),
    )
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    X = torch.randn(4, 3, 2, 2) if paradigm == "cutmix" else torch.randn(4, 12)
    step = mixup_train_step_factory() if paradigm == "mixup" else cutmix_train_step_factory()
    with pytest.raises(ValueError, match=f"{paradigm} step scores classification only"):
        model.train(
            params=NNTrainParams(
                n_epochs=1, train_loader=[(X, torch.randn(4, 1))], optim=NNOptimParams.builder().sgd(max_lr=0.1).build()
            ),
            train_step_fn=step,
        )
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())


def test_int32_categorical_targets_are_scored(tmp_path, monkeypatch):
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, TaskSpec

    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=3, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(3)
        ),
    )
    record = model.evaluate([(torch.randn(4, 3), torch.tensor([0, 1, 2, 1], dtype=torch.int32))])
    assert record.loss is not None


def test_integral_bounds_are_shown_exactly():
    from nnx.models import ModelSpec

    with pytest.raises(ValueError, match="<= 4294967295"):
        ModelSpec("a", 1, seed=2**32)


def test_benchmarks_digest_torchao_quantized_models():
    import torch

    pytest.importorskip("torchao")
    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams
    from nnx.benchmarking import _weights_digest, benchmark_forward
    from nnx.quantize import quantize_int8

    def build(seed):
        torch.manual_seed(seed)
        return NNModel(
            net_params=NNParams(
                input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )

    qa, qb = quantize_int8(build(0)), quantize_int8(build(1))
    assert _weights_digest(qa.net) != _weights_digest(qb.net)
    assert benchmark_forward(qa.net, torch.randn(2, 4), warmup=0, repeats=1).weights_digest == _weights_digest(qa.net)


def test_the_unowned_trainables_warning_reaches_trainer_runs_at_the_callers_line(tmp_path, monkeypatch):
    import warnings

    import torch

    from nnx import (
        Activations,
        Callback,
        Devices,
        Losses,
        Nets,
        NNModel,
        NNModelParams,
        NNOptimParams,
        NNParamGroupSpec,
        Trainer,
    )
    from nnx.objectives import supervised_objective
    from nnx.trainer import NNTrainerParams

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    model.freeze("layers.0.*")

    class Unfreeze(Callback):
        def on_epoch_end(self, ctx) -> None:
            ctx.model.unfreeze("*")

    params = (
        NNTrainerParams.builder()
        .n_epochs(2)
        .train_loader([(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))])
        .optimizer(
            "all",
            NNOptimParams.builder().sgd(max_lr=0.1).param_groups([NNParamGroupSpec(name_pattern="*")]).build(),
        )
        .build()
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Trainer(model).train(params=params, objective=supervised_objective(), callbacks=[Unfreeze()])
    hits = [w for w in caught if "no optimizer owns them" in str(w.message)]
    assert hits and hits[0].filename == __file__


def test_benchmark_digests_sparse_state():
    import torch

    from nnx.benchmarking import _weights_digest

    net = torch.nn.Linear(3, 3)
    net.register_buffer("mask", torch.eye(3).to_sparse())
    assert len(_weights_digest(net)) == 64


def test_a_tiny_fp32_temperature_still_picks_the_argmax():
    import torch

    from nnx.generation.logits_processors import TemperatureScaling
    from nnx.generation.sampling import sample_next_token

    scaled = TemperatureScaling(1e-39)(torch.tensor([[1.0, 2.0, 0.5]]), [])
    assert int(sample_next_token(scaled, generator=torch.Generator().manual_seed(0))) == 1


@pytest.mark.parametrize("groupsize", [True, 16.0, 0])
def test_qat_groupsize_must_be_a_positive_int(groupsize):
    pytest.importorskip("torchao")
    from nnx.quantize.qat import QATLifecycleCallback

    with pytest.raises(ValueError, match="groupsize"):
        QATLifecycleCallback(groupsize=groupsize)


def test_paradigm_steps_refuse_sequence_output():
    import torch

    from nnx._step_helpers import require_row_logits

    with pytest.raises(ValueError, match="mixup step scores"):
        require_row_logits(torch.zeros(2, 3, 5), "mixup")
    require_row_logits(torch.zeros(2, 5), "mixup")


def test_a_refused_prefix_tuner_leaves_the_model_trainable():
    import torch

    from nnx import NNTransformerParams, PrefixTuner
    from nnx.nn.net.transformer_nn import TransformerNN

    net = TransformerNN(
        NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
        )
    )
    converted = torch.nn.Module()  # a converted layer holding only an integer weight buffer
    converted.register_buffer("weight", torch.zeros(24, 8, dtype=torch.int8))
    net.blocks[0].attn.w_qkv = converted
    with pytest.raises(TypeError, match="no floating weight"):
        PrefixTuner(net, n_prefix=2)
    assert all(p.requires_grad for p in net.parameters() if p.is_floating_point())


def test_embed_texts_returns_on_the_requested_device_without_moving_the_backbone():
    import torch

    from nnx.embeddings import embed_texts

    class Bag(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 4)

        def forward(self, texts):
            return self.lin(torch.ones(len(texts), 3))

    backbone = Bag()
    out = embed_texts(backbone, ["a", "b"], device="meta")
    assert out.device.type == "meta" and next(backbone.parameters()).device.type == "cpu"


def test_qat_refuses_a_groupsize_that_prepares_nothing(tmp_path, monkeypatch):
    import torch

    pytest.importorskip("torchao")
    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.quantize.qat import QATLifecycleCallback

    monkeypatch.chdir(tmp_path)
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=2, hidden_dims=[5], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    with pytest.raises(ValueError, match="prepared nothing"):
        model.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=[(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            ),
            callbacks=[QATLifecycleCallback(groupsize=32)],
        )


def test_tsne_refuses_a_regression_checkpoint_before_inference(tmp_path, monkeypatch):
    import torch

    pytest.importorskip("plotly")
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
        NNTrainParams,
        TaskSpec,
    )
    from nnx.vis_utils import VisUtils

    monkeypatch.chdir(tmp_path)
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(1)
        ),
    )
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=[(torch.randn(4, 3), torch.randn(4, 1))],
            optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        )
    )

    class NeverIterated:
        output_dim = 1

        @property
        def test_loader(self):
            raise AssertionError("inference ran before the refusal")

    with pytest.raises(ValueError, match="colours points by class"):
        VisUtils.two_dim_tsne_checkpoint_logits(
            NNCheckpoint.load(run=run.id, type=Checkpoints.LAST), NeverIterated(), n_samples=4
        )


@pytest.mark.parametrize("paradigm", ["mixup", "cutmix", "distillation", "feature distillation", "moe"])
def test_every_classification_paradigm_step_refuses_sequence_output(paradigm, tmp_path, monkeypatch):
    import torch

    from nnx import Losses, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.paradigms.augmentation import cutmix_train_step_factory, mixup_train_step_factory
    from nnx.paradigms.distillation import feature_kd_train_step_factory, kd_train_step_factory
    from nnx.paradigms.moe import moe_train_step_factory

    monkeypatch.chdir(tmp_path)

    class Seq(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(12, 5)])

        def forward(self, x):
            return self.layers[0](x.reshape(x.shape[0], -1)).unsqueeze(1).expand(-1, 3, -1)  # (B, T, V)

    def build():
        return NNModel(module=Seq(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))

    step = {
        "mixup": lambda: mixup_train_step_factory(),
        "cutmix": lambda: cutmix_train_step_factory(),
        "distillation": lambda: kd_train_step_factory(build(), alpha=0.5),
        "feature distillation": lambda: feature_kd_train_step_factory(
            build(), auxiliary_layers={"layers.0": "layers.0"}, alpha=0.5, beta=0.5
        ),
        "moe": lambda: moe_train_step_factory(),
    }[paradigm]()
    X = torch.randn(4, 3, 2, 2) if paradigm == "cutmix" else torch.randn(4, 12)
    with pytest.raises(ValueError, match=r"scores \(rows, classes\) logits"):
        build().train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=[(X, torch.tensor([0, 1, 0, 1]))],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            ),
            train_step_fn=step,
        )


def test_mixup_refuses_transformer_token_ids_before_mixing(tmp_path, monkeypatch):
    """Mixing token ids gives float "ids" that crashed inside nn.Embedding
    after the λ / permutation draws; the step refuses them up front."""
    from pathlib import Path

    import torch

    from nnx import Devices, Losses, Nets, NNModel, NNModelParams, NNOptimParams, NNTrainParams, NNTransformerParams
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.paradigms.augmentation import mixup_train_step_factory

    monkeypatch.chdir(tmp_path)
    model = NNModel(
        net_params=NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=16,
            ffn_mult=2,
            max_seq_len=8,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    before = {name: p.detach().clone() for name, p in model.net.named_parameters()}
    tokens = torch.randint(0, 16, (4, 6))

    def no_draw(*args, **kwargs):
        raise AssertionError("drew from the global RNG before the refusal")

    def no_forward(*args, **kwargs):
        raise AssertionError("ran the forward before the refusal")

    step = mixup_train_step_factory()
    monkeypatch.setattr(torch, "randperm", no_draw)
    monkeypatch.setattr(torch.distributions.Beta, "sample", no_draw)
    monkeypatch.setattr(TransformerNN, "forward", no_forward)
    with pytest.raises(ValueError, match=r"mixup step.*nnx\.lm_tasks\.CausalLMTask"):
        model.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=[(tokens[:, :-1], tokens[:, 1:])],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            ),
            train_step_fn=step,
        )
    assert all(torch.equal(p, before[name]) for name, p in model.net.named_parameters())
    runs = Path("runs")
    assert not runs.exists() or not [p for p in runs.iterdir() if not p.name.startswith(".")]


def test_a_prefix_tuner_places_prefixes_on_a_factorized_projection():
    import torch

    from nnx import NNTransformerParams, PrefixTuner
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.surgery import low_rank_factorize

    net = TransformerNN(
        NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
        )
    )
    net.blocks[0].attn.w_qkv = low_rank_factorize(net.blocks[0].attn.w_qkv, rank=4)
    tuner = PrefixTuner(net, n_prefix=2)
    assert tuner.prefix_keys[0].dtype == torch.float32
    tuner(torch.randint(0, 16, (1, 4)))


def test_sparse_digests_tell_values_apart():
    import torch

    from nnx.benchmarking import _weights_digest

    def net(scale):
        module = torch.nn.Linear(3, 3)
        torch.nn.init.zeros_(module.weight)
        torch.nn.init.zeros_(module.bias)
        module.register_buffer("mask", (torch.eye(3) * scale).to_sparse())
        return module

    assert _weights_digest(net(1.0)) == _weights_digest(net(1.0))
    assert _weights_digest(net(1.0)) != _weights_digest(net(2.0))


def _tiny_classifier(output_dim=2):
    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams

    return NNModel(
        net_params=NNParams(
            input_dim=3, output_dim=output_dim, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _one_epoch(**extra):
    import torch

    from nnx import NNOptimParams, NNTrainParams

    return NNTrainParams(
        n_epochs=1,
        train_loader=[(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))],
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        **extra,
    )


def test_kd_objective_refuses_sequence_output_even_when_time_equals_vocab(tmp_path, monkeypatch):
    import torch

    from nnx import Losses, NNModel, NNModelParams, NNOptimParams, NNTrainParams, kd_objective

    monkeypatch.chdir(tmp_path)

    class Seq(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 8)

        def forward(self, x):
            return self.lin(x).unsqueeze(1).expand(-1, 8, -1)  # (B, T=8, V=8)

    def build():
        return NNModel(module=Seq(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))

    with pytest.raises(ValueError, match=r"kd_objective step scores \(rows, classes\) logits"):
        build().train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=[(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))],
                optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            ),
            objective=kd_objective(build(), alpha=0.5),
        )


def test_training_refuses_a_pruning_reparameterization_its_checkpoints_cannot_rebuild(tmp_path, monkeypatch):
    from nnx.prune import magnitude_prune

    monkeypatch.chdir(tmp_path)
    model = _tiny_classifier()
    magnitude_prune(model.net, 0.5, bake=False)
    with pytest.raises(ValueError, match="pruning reparameterization"):
        model.train(params=_one_epoch())
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_unbaked_pruning_refuses_a_linear_its_parent_reads_directly():
    import torch

    from nnx.prune import magnitude_prune

    net = torch.nn.Sequential(torch.nn.MultiheadAttention(8, 2), torch.nn.Linear(8, 2))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(ValueError, match=r"0\.out_proj are read by their parent"):
        magnitude_prune(net, 0.5, bake=False)
    assert net.state_dict().keys() == before.keys()
    assert magnitude_prune(net, 0.5, bake=False, layer_pattern="1") == 1


def test_qat_names_the_root_linear_case_when_nothing_was_prepared(tmp_path, monkeypatch):
    import torch

    pytest.importorskip("torchao")
    from nnx import Losses, NNModel, NNModelParams
    from nnx.quantize.qat import QATLifecycleCallback

    monkeypatch.chdir(tmp_path)
    model = NNModel(module=torch.nn.Linear(64, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    import nnx

    params = nnx.NNTrainParams(
        n_epochs=1,
        train_loader=[(torch.randn(4, 64), torch.tensor([0, 1, 0, 1]))],
        optim=nnx.NNOptimParams.builder().sgd(max_lr=0.1).build(),
    )
    with pytest.raises(ValueError, match="itself one nn.Linear"):
        model.train(params=params, callbacks=[QATLifecycleCallback(groupsize=32)])


def test_a_tiny_temperature_on_negative_logits_still_picks_the_argmax():
    import torch

    from nnx.generation.logits_processors import TemperatureScaling
    from nnx.generation.sampling import sample_next_token

    scaled = TemperatureScaling(1e-38)(torch.tensor([[-6.0, -5.0, -7.0]]), [])
    assert int(sample_next_token(scaled, generator=torch.Generator().manual_seed(0))) == 1


@pytest.mark.parametrize("feature", [False, True], ids=["kd", "feature_kd"])
def test_pure_distillation_ignores_a_fully_masked_label_batch(feature, tmp_path, monkeypatch):
    import torch

    from nnx import NNOptimParams, NNTrainParams
    from nnx.paradigms.distillation import feature_kd_train_step_factory, kd_train_step_factory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    teacher = _tiny_classifier()
    step = (
        feature_kd_train_step_factory(teacher, auxiliary_layers={"layers.0": "layers.0"}, alpha=1.0, beta=0.5)
        if feature
        else kd_train_step_factory(teacher, alpha=1.0)
    )
    run = _tiny_classifier().train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=[(torch.randn(4, 3), torch.full((4,), -100))],
            optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        ),
        train_step_fn=step,
    )
    assert run is not None


def test_weight_digests_tell_shapes_apart():
    import torch

    from nnx.benchmarking import _weights_digest

    def net(shape):
        module = torch.nn.Module()
        module.register_buffer("table", torch.arange(6).reshape(shape))
        return module

    assert _weights_digest(net((2, 3))) != _weights_digest(net((3, 2)))


@pytest.mark.parametrize("kind", ["legacy_weight_norm", "weight_norm", "spectral_norm"])
def test_training_refuses_a_parametrized_net_its_checkpoints_cannot_reload(kind, tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    model = _tiny_classifier()
    layer = model.net.layers[0]
    if kind == "legacy_weight_norm":
        torch.nn.utils.weight_norm(layer)
    else:
        getattr(torch.nn.utils.parametrizations, kind)(layer)
    with pytest.raises(ValueError, match="layers.0.weight are reparameterized"):
        model.train(params=_one_epoch())


def test_a_mask_value_below_a_normal_temperature_keeps_sampling():
    import torch

    from nnx.generation.logits_processors import TemperatureScaling

    floor = torch.finfo(torch.float32).min
    scaled = TemperatureScaling(0.5)(torch.tensor([[5.0, 4.9, floor]]), [])
    assert torch.isfinite(scaled[0, :2]).all() and scaled[0, 2] == float("-inf")  # not greedy


@pytest.mark.parametrize("lr", [0.0, -1e-3, float("nan"), True])
def test_train_contrastive_refuses_a_learning_rate_that_cannot_train(lr):
    import torch

    from nnx.embeddings import train_contrastive

    with pytest.raises(ValueError, match="lr must be positive"):
        train_contrastive(torch.nn.Linear(2, 2), [("a", "b"), ("c", "d")], lr=lr)


def test_distillation_refuses_flat_single_logit_heads():
    import torch

    from nnx._step_helpers import softened_kl

    with pytest.raises(ValueError, match=r"\(rows, classes\) logits"):
        softened_kl(torch.randn(8), torch.randn(8), 4.0)


def test_weight_digests_tell_per_channel_axes_apart():
    import torch

    from nnx.benchmarking import _weights_digest

    def net(axis):
        module = torch.nn.Module()
        values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        scales, zero_points = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.int64)
        module.register_buffer("q", torch.quantize_per_channel(values, scales, zero_points, axis, torch.qint8))
        return module

    assert _weights_digest(net(0)) != _weights_digest(net(1))


def test_born_again_refuses_a_single_output_runtime_module_before_generation_zero(tmp_path, monkeypatch):
    import torch

    from nnx import Losses, NNModel, NNModelParams, born_again_train

    monkeypatch.chdir(tmp_path)
    module = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    model = NNModel(module=module, params=NNModelParams(loss=Losses.BINARY_CROSS_ENTROPY))
    with pytest.raises(ValueError, match="single output"):
        born_again_train(model, train_params=_one_epoch(), generations=2)
    assert not (tmp_path / "runs").exists()


def test_train_contrastive_accepts_a_numpy_learning_rate():
    """#571: a tiny real backbone trains with an ``np.float32`` lr, so a
    refusal fails the test whatever its message or check order."""
    import numpy as np
    import torch

    from nnx.embeddings import train_contrastive

    class Embedder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = torch.nn.Embedding(8, 4)

        def forward(self, texts):
            return self.table(torch.tensor([ord(text[0]) % 8 for text in texts]))

    torch.manual_seed(0)
    backbone = Embedder()
    before = backbone.table.weight.detach().clone()
    pairs = [("a", "b"), ("c", "d"), ("e", "f")]
    trained = train_contrastive(backbone, pairs, n_epochs=2, batch_size=3, lr=np.float32(1e-2), shuffle=False)
    assert trained is backbone and not torch.equal(before, backbone.table.weight)


def test_loggers_name_a_declared_metric_that_shadows_a_record_field_apart():
    from nnx import NNEvaluationDataPoint
    from nnx.nn.callbacks import _edp_metric_iter

    edp = NNEvaluationDataPoint(loss=1.0, accuracy=0.0, metrics={"accuracy": 0.25, "nll": 0.5})
    pairs = list(_edp_metric_iter(edp))
    assert ("accuracy", 0.0) in pairs and ("metrics/accuracy", 0.25) in pairs and ("nll", 0.5) in pairs
    assert [name for name, _ in pairs].count("accuracy") == 1


def test_a_failed_attempt_record_never_replaces_the_training_error(monkeypatch):
    import warnings

    from nnx.provenance import _AttemptRecorder

    def broken(self, status, error):
        raise OSError("disk gone")

    monkeypatch.setattr(_AttemptRecorder, "_finish", broken)
    recorder = object.__new__(_AttemptRecorder)
    recorder.attempt = type("A", (), {"attempt_id": "a1"})()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recorder.fail(IndexError("the training error"))  # neither raises nor replaces it


def test_an_explicit_plateau_scheduler_prints_its_plateau_settings():
    from nnx import NNSchedulerParams, Schedulers

    text = str(
        NNSchedulerParams(
            kind=Schedulers.REDUCE_LR_ON_PLATEAU, min_lr=1e-5, factor=0.5, patience=7, cooldown=0, threshold=1e-4
        )
    )
    assert "patience=7" in text and "cooldown=" in text and "threshold=" in text


def test_multi_line_plot_ticks_follow_the_x_values():
    pytest.importorskip("plotly")
    from nnx.vis_utils import VisUtils

    fig = VisUtils.multi_line_plot(
        [10, 20, 30, 40],
        [[[1, 2, 3, 4], [2, 3, 4, 5]]],
        "t",
        (["g"], ["train", "val"]),
        "epoch",
        "loss",
        x_ticks_inc=2,
        renderer=None,
    )
    assert tuple(fig.layout.xaxis.tickvals) == (10, 30)


def test_born_again_does_not_guess_a_head_from_registration_order(tmp_path, monkeypatch):
    import torch

    from nnx import Losses, NNModel, NNModelParams, born_again_train

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    class Gated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(3, 8)
            self.head = torch.nn.Linear(8, 2)
            self.gate = torch.nn.Linear(8, 1)  # registered last, never the output

        def forward(self, x):
            return self.head(torch.relu(self.body(x)))

    model = NNModel(module=Gated(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    runs = born_again_train(model, train_params=_one_epoch(), generations=2)
    assert len(runs) == 2


def test_a_legacy_spectral_norm_is_reported_as_a_parametrization_not_a_prune_mask(tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    model = _tiny_classifier()
    torch.nn.utils.spectral_norm(model.net.layers[0])
    with pytest.raises(ValueError, match="layers.0.weight are reparameterized") as caught:
        model.train(params=_one_epoch())
    assert "remove_spectral_norm" in str(caught.value) and "pruning" not in str(caught.value)


def test_born_again_refuses_a_sequence_model_before_generation_zero(tmp_path, monkeypatch):
    from nnx import Devices, Losses, Nets, NNModel, NNModelParams, NNTransformerParams, born_again_train

    monkeypatch.chdir(tmp_path)
    model = NNModel(
        net_params=NNTransformerParams(
            input_dim=16,
            output_dim=16,
            dropout_prob=0.0,
            vocab_size=16,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    with pytest.raises(ValueError, match="outputs a sequence"):
        born_again_train(model, train_params=_one_epoch(), generations=2)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("pad", [True, -1])
def test_dpo_refuses_a_pad_id_that_masks_nothing(pad):
    import torch

    from nnx import Losses, NNModel, NNModelParams
    from nnx.paradigms.dpo import dpo_train_step_factory

    ref = NNModel(module=torch.nn.Linear(2, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    with pytest.raises(ValueError, match="pad_token_id"):
        dpo_train_step_factory(ref, pad_token_id=pad)


@pytest.mark.parametrize(
    "call",
    [
        lambda: __import__("nnx").surgery.low_rank_factorize(__import__("torch").nn.Linear(4, 4), rank=2.0),
        lambda: __import__("nnx").surgery.low_rank_factorize(__import__("torch").nn.Linear(4, 4), rank=True),
        lambda: __import__("nnx").surgery.expand_embedding(
            __import__("torch").nn.Embedding(4, 2), new_num_embeddings=8.0
        ),
        lambda: __import__("nnx").surgery.widen(
            __import__("torch").nn.Sequential(
                __import__("torch").nn.Linear(2, 4), __import__("torch").nn.ReLU(), __import__("torch").nn.Linear(4, 2)
            ),
            layer_name="0",
            new_width=8.0,
        ),
    ],
    ids=["rank_float", "rank_bool", "embeddings_float", "widen_float"],
)
def test_surgery_sizes_must_be_whole_numbers(call):
    with pytest.raises(ValueError, match="rank|new_num_embeddings|new_width"):
        call()


def test_a_user_frame_warning_from_a_script_survives_an_error_filter(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "train_script.py"  # a script's __main__ has no __spec__
    script.write_text(
        "import warnings\n"
        "from nnx.nn.callbacks import _warn_at_user_frame\n"
        "warnings.simplefilter('error')\n"
        "try:\n"
        "    _warn_at_user_frame('real message')\n"
        "except RuntimeWarning as caught:\n"
        "    assert 'real message' in str(caught), caught\n"
        "else:\n"
        "    raise AssertionError('no warning')\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True, text=True, timeout=120)


def test_a_moe_forward_reads_resolved_activations_not_the_params():
    import torch

    from nnx import Activations
    from nnx.nn.net.feed_fwd_moe_nn import FeedFwdMoENN
    from nnx.nn.params.nn_moe_params import NNMoEParams

    params = NNMoEParams(
        input_dim=3,
        output_dim=2,
        hidden_dims=[4, 4],
        dropout_prob=0.0,
        activation=Activations.RELU,
        num_experts=2,
        top_k=1,
    )
    net = FeedFwdMoENN(params)
    assert len(net._hidden) == 2
    net.__dict__["_params"] = None  # a forward that touched the params object would fail
    assert net(torch.randn(5, 3)).shape == (5, 2)


def test_a_confusion_matrix_without_names_labels_the_classes_present():
    pytest.importorskip("plotly")
    from nnx.vis_utils import VisUtils

    fig = VisUtils.confusion_matrix([0, 2, 2], [0, 2, 0])
    assert list(fig.data[0].x) == [0, 2] and list(fig.data[0].y) == [0, 2]


def test_a_standardizer_call_on_a_dataframe_checks_the_column_order():
    import pandas as pd

    from nnx.preprocessing import PreprocessingError, Standardizer

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 40.0]})
    standardizer = Standardizer.fit(frame, rows=range(3))
    with pytest.raises(PreprocessingError, match="column order"):
        standardizer(frame[["b", "a"]])


def test_activation_map_takes_the_first_tensor_of_a_mapping_output():
    import torch

    pytest.importorskip("plotly")
    from nnx.viz import activation_map

    class Keyed(torch.nn.Module):
        def forward(self, x):
            return {"out": x * 2}

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.keyed = Keyed()

        def forward(self, x):
            return self.keyed(x)["out"]

    fig = activation_map(Net(), torch.randn(2, 3), "keyed")
    assert fig is not None


def test_an_explicit_default_train_step_records_the_declared_training_metrics(tmp_path, monkeypatch):
    from nnx import MetricSpec, MonitorSpec
    from nnx.nn.nn_model import default_train_step

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    params = _one_epoch(metrics=[MetricSpec("accuracy")], monitor=MonitorSpec(metric="accuracy", split="train"))
    run = _tiny_classifier().train(params=params, train_step_fn=default_train_step)  # as qat_train_step_factory returns
    summary = run.idps[-1].train_summary
    assert summary is not None and "accuracy" in summary.metrics


def _agreed_step_checks(ddp, target):
    """The DDP step's agreed checks for a task-free MSE batch with a finite loss."""
    import torch

    from nnx.nn.nn_model import _agreed_step_checks, _StepLossTerms

    loss = torch.tensor(0.5)
    terms = _StepLossTerms(target, target, None, None, loss, loss, float(len(target)))
    return _agreed_step_checks(ddp, terms, None, should_step=True, loss_fn=torch.nn.MSELoss())


def test_an_unscorable_batch_on_one_rank_stops_every_rank():
    import torch

    class _OtherRankRefused:
        def gather(self, value):
            return [value, (False, True)]  # rank 1 refused its batch (its loss was finite)

    with pytest.raises(ValueError, match=r"rank\(s\) \[1\]"):
        _agreed_step_checks(_OtherRankRefused(), torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("beta", [True, "0.1", None])
def test_dpo_refuses_a_beta_that_is_not_a_real_number(beta):
    import torch

    from nnx import Losses, NNModel, NNModelParams
    from nnx.paradigms.dpo import dpo_train_step_factory

    ref = NNModel(module=torch.nn.Linear(2, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    with pytest.raises(ValueError, match="beta"):
        dpo_train_step_factory(ref, beta=beta)


def test_the_reconstructibility_guard_applies_to_an_explicit_default_step(tmp_path, monkeypatch):
    from nnx.nn.nn_model import default_train_step
    from nnx.prune import magnitude_prune

    monkeypatch.chdir(tmp_path)
    model = _tiny_classifier()
    magnitude_prune(model.net, 0.5, bake=False)
    with pytest.raises(ValueError, match="pruning reparameterization"):
        model.train(params=_one_epoch(), train_step_fn=default_train_step)


@pytest.mark.parametrize("kind", ["weight_norm", "spectral_norm", "legacy_weight_norm", "legacy_spectral_norm"])
def test_surgery_refuses_a_parametrized_module_it_would_strip(kind):
    import torch

    from nnx.surgery import expand_embedding, low_rank_factorize, widen

    def parametrized(module):
        if kind.startswith("legacy_"):
            return getattr(torch.nn.utils, kind.removeprefix("legacy_"))(module)
        return getattr(torch.nn.utils.parametrizations, kind)(module)

    refused = "parametrization|weight_norm|hooked"  # widen refuses the legacy hooks as hooks
    with pytest.raises(ValueError, match=refused):
        low_rank_factorize(parametrized(torch.nn.Linear(4, 4)), rank=2)
    net = torch.nn.Sequential(parametrized(torch.nn.Linear(2, 4)), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    with pytest.raises(ValueError, match=refused):
        widen(net, layer_name="0", new_width=8)
    consumer = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), parametrized(torch.nn.Linear(4, 2)))
    with pytest.raises(ValueError, match=refused):
        widen(consumer, layer_name="0", new_width=8)
    with pytest.raises(ValueError, match=refused):
        expand_embedding(parametrized(torch.nn.Embedding(4, 2)), new_num_embeddings=8)


def test_the_rank_that_cannot_score_its_batch_raises_its_own_reason():
    import torch

    class _BothRanks:
        def gather(self, value):
            return [value, (False, False)]

    with pytest.raises(ValueError) as caught:
        _agreed_step_checks(_BothRanks(), torch.tensor([0.5, 1.0]))
    # #565: distributed= refuses custom steps and objectives, so a task is the one remedy.
    assert str(caught.value) == (
        "the default steps score classification and cannot score MSELoss targets: "
        "declare the task, e.g. NNModelParams(task=TaskSpec.regression(...))"
    )


# --- #565: each task-free regression-loss refusal names the remedy that works for its caller -----

_DECLARE_TASK = "declare the task, e.g. NNModelParams(task=TaskSpec.regression(...))"


def _task_free_mse_model(task=None):
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams

    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=1, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR, task=task),
    )


def _scorable_and_continuous_batches():
    """Class-valued targets (scorable as classes under MSE) and continuous ones."""
    import torch

    generator = torch.Generator().manual_seed(3)
    X = torch.randn(8, 4, generator=generator)
    classes = [(X[:4], torch.randint(0, 2, (4, 1), generator=generator).float()), (X[4:], torch.ones(4, 1))]
    continuous = [(X[:4], torch.rand(4, 1, generator=generator)), (X[4:], torch.rand(4, 1, generator=generator))]
    return classes, continuous


def _mse_step(ctx):
    """The caller's own regression training step."""
    X, Y = ctx.batch
    ctx.optimizer.zero_grad()
    loss = ctx.model.loss_fn(ctx.model.net(X), Y)
    loss.backward()
    ctx.optimizer.step()
    from nnx import NNEvaluationDataPoint

    return NNEvaluationDataPoint(loss=float(loss.detach()))


def _train_params(train, val=None):
    from nnx import NNOptimParams

    return NNTrainParams(
        n_epochs=1, train_loader=train, val_loader=val, optim=NNOptimParams.builder().sgd(max_lr=0.1).build()
    )


def test_the_default_training_step_keeps_its_refusal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, continuous = _scorable_and_continuous_batches()
    with pytest.raises(ValueError) as caught:
        _task_free_mse_model().train(params=_train_params(continuous))
    assert str(caught.value) == (
        f"the default steps score classification and cannot score MSELoss targets: {_DECLARE_TASK}, "
        "or pass train_step_fn / objective"
    )


@pytest.mark.parametrize("hook", ["default", "train_step_fn", "objective"])
def test_train_validation_advises_a_task_or_an_eval_step_fn(hook, tmp_path, monkeypatch):
    """NNModel.train's default validation scores classification without a
    task, whichever step trained: a task or an eval_step_fn makes it score
    the targets (another train_step_fn / objective does not)."""
    from nnx.objectives import supervised_objective

    monkeypatch.chdir(tmp_path)
    classes, continuous = _scorable_and_continuous_batches()
    train = continuous if hook == "train_step_fn" else classes  # the custom step trains on regression targets
    hooks = {
        "default": {},
        "train_step_fn": {"train_step_fn": _mse_step},
        "objective": {"objective": supervised_objective()},
    }[hook]
    with pytest.raises(ValueError) as caught:
        _task_free_mse_model().train(params=_train_params(train, continuous), **hooks)
    assert str(caught.value) == (
        f"validation without a task scores classification and cannot score MSELoss targets: {_DECLARE_TASK}, "
        "or pass eval_step_fn"
    )


def test_an_evaluate_override_keeps_the_validation_advice_until_validation_ends(tmp_path, monkeypatch):
    """The validation remedy reaches an evaluate() override written with the
    pre-FEAT-003 (loader, extra_metrics) signature, and is reset once the
    validation step ends: a later standalone evaluate() gets its own."""
    from nnx import NNModel

    class OverridingModel(NNModel):
        def evaluate(self, loader, extra_metrics=None):
            return super().evaluate(loader=loader, extra_metrics=extra_metrics)

    monkeypatch.chdir(tmp_path)
    classes, continuous = _scorable_and_continuous_batches()
    stock = _task_free_mse_model()
    model = OverridingModel(net_params=stock.net_params, params=stock.params)
    with pytest.raises(ValueError) as caught:
        model.train(params=_train_params(classes, continuous))
    assert str(caught.value) == (
        f"validation without a task scores classification and cannot score MSELoss targets: {_DECLARE_TASK}, "
        "or pass eval_step_fn"
    )
    with pytest.raises(ValueError) as caught:
        model.evaluate(continuous)
    assert str(caught.value) == (
        f"evaluate() without a task scores classification and cannot score MSELoss targets: {_DECLARE_TASK}"
    )


def test_streaming_eval_step_advises_a_task_or_another_eval_step_fn(tmp_path, monkeypatch):
    from nnx.streaming import streaming_eval_step

    monkeypatch.chdir(tmp_path)
    _, continuous = _scorable_and_continuous_batches()
    with pytest.raises(ValueError) as caught:
        _task_free_mse_model().train(
            params=_train_params(continuous, continuous), train_step_fn=_mse_step, eval_step_fn=streaming_eval_step
        )
    assert str(caught.value) == (
        f"streaming_eval_step() without a task scores classification and cannot score MSELoss targets: "
        f"{_DECLARE_TASK}, or pass your own eval_step_fn"
    )


def test_the_advised_remedies_train(tmp_path, monkeypatch):
    """The remedies the refusals name work: an own eval_step_fn after a
    custom regression step, or a declared regression task."""
    from nnx import NNEvaluationDataPoint, TaskSpec

    monkeypatch.chdir(tmp_path)
    _, continuous = _scorable_and_continuous_batches()

    def mse_eval(ctx):
        errors = [float(ctx.model.loss_fn(ctx.model.net(X), Y)) for X, Y in ctx.val_loader]
        return NNEvaluationDataPoint(loss=sum(errors) / len(errors))

    run = _task_free_mse_model().train(
        params=_train_params(continuous, continuous), train_step_fn=_mse_step, eval_step_fn=mse_eval
    )
    assert run.idps[-1].val_edp.loss is not None
    run = _task_free_mse_model(TaskSpec.regression(1)).train(params=_train_params(continuous, continuous))
    assert run.idps[-1].val_edp.kind == "regression"
    assert _task_free_mse_model(TaskSpec.regression(1)).evaluate(continuous).kind == "regression"


def test_activation_map_reads_the_first_tensor_of_a_mapping_and_refuses_one_without():
    import torch

    pytest.importorskip("plotly")
    from nnx.viz import activation_map

    class Keyed(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, x):
            return self.out(x)

    class Net(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.keyed = Keyed(out)

        def forward(self, x):
            self.keyed(x)
            return x

    x = torch.arange(6.0).reshape(2, 3)
    fig = activation_map(Net(lambda v: {"meta": 1, "first": v * 2, "second": v * 3}), x, "keyed")
    assert [list(row) for row in fig.data[0].z] == (x * 2).tolist()
    with pytest.raises(ValueError, match="without a tensor"):
        activation_map(Net(lambda v: {"meta": 1}), x, "keyed")


def test_widen_names_a_parametrized_target_before_its_width_and_spares_other_modules():
    import torch

    from nnx.surgery import widen

    target = torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(2, 4))
    with pytest.raises(ValueError, match="widen target '0'.*parametrization"):
        widen(torch.nn.Sequential(target, torch.nn.ReLU(), torch.nn.Linear(4, 2)), layer_name="0", new_width=2)
    # A parametrized module off the target→consumer path is kept as it is.
    elsewhere = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 3),
        torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(3, 2)),
    )
    wider = widen(elsewhere, layer_name="0", new_width=8)
    assert wider[0].out_features == 8 and hasattr(wider[3], "parametrizations")


def test_a_custom_step_may_train_an_unbaked_pruned_registered_net(tmp_path, monkeypatch):
    # The reconstructibility guard covers the steps NNx owns; a custom step keeps the exemption.
    from nnx.nn.nn_model import default_train_step
    from nnx.prune import magnitude_prune

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _tiny_classifier()
    magnitude_prune(model.net, 0.5, bake=False)
    run = model.train(params=_one_epoch(), train_step_fn=lambda ctx: default_train_step(ctx))
    assert run.idps


def test_surgery_refuses_an_unbaked_prune_mask_and_spares_lookalike_parameter_names():
    import torch

    from nnx.surgery import expand_embedding, low_rank_factorize

    pruned = torch.nn.Linear(4, 4)
    torch.nn.utils.prune.l1_unstructured(pruned, "weight", amount=0.5)
    with pytest.raises(ValueError, match="unbaked prune mask"):
        low_rank_factorize(pruned, rank=2)  # the stale weight and the mask would be dropped
    table = torch.nn.Embedding(4, 2)
    torch.nn.utils.prune.l1_unstructured(table, "weight", amount=0.5)
    with pytest.raises(ValueError, match="unbaked prune mask"):
        expand_embedding(table, new_num_embeddings=8)
    lookalike = torch.nn.Linear(4, 4)  # weight_norm-like names, but no hook
    lookalike.register_parameter("scale_g", torch.nn.Parameter(torch.ones(1)))
    lookalike.register_parameter("scale_v", torch.nn.Parameter(torch.ones(1)))
    low_rank_factorize(lookalike, rank=2)


def test_surgery_refuses_a_subclass_with_its_own_forward_and_keeps_a_plain_subclass():
    import torch

    from nnx.surgery import deepen, expand_embedding, low_rank_factorize, widen

    class Doubled(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2

    class Tagged(torch.nn.Linear):  # no forward of its own
        pass

    class Scaled(torch.nn.Embedding):
        def forward(self, x):
            return super().forward(x) * 3

    class Shifted(torch.nn.ReLU):
        def forward(self, x):
            return super().forward(x) - 0.5

    with pytest.raises(TypeError, match="Doubled"):
        low_rank_factorize(Doubled(4, 4), rank=2)
    low_rank_factorize(Tagged(4, 4), rank=2)
    with pytest.raises(TypeError, match="Scaled"):
        expand_embedding(Scaled(4, 2), new_num_embeddings=8)
    with pytest.raises(TypeError, match="own forward"):
        widen(torch.nn.Sequential(Doubled(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)), layer_name="0", new_width=6)
    with pytest.raises(ValueError, match="own forward"):
        widen(torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), Doubled(4, 2)), layer_name="0", new_width=6)
    with pytest.raises(ValueError, match="elementwise"):
        widen(torch.nn.Sequential(torch.nn.Linear(3, 4), Shifted(), torch.nn.Linear(4, 2)), layer_name="0", new_width=6)
    with pytest.raises(TypeError, match="Shifted"):
        deepen(torch.nn.Sequential(torch.nn.Linear(3, 4), Shifted(), torch.nn.Linear(4, 2)), after_layer_name="1")


def test_surgery_refuses_a_custom_forward_on_the_feedfwd_paths():
    from types import SimpleNamespace

    import torch

    from nnx import Activations, NNParams
    from nnx.nn.net.feed_fwd_nn import FeedFwdNN
    from nnx.surgery import widen
    from nnx.surgery.deepen import _check_relu_activation

    class Doubled(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2

    class Shifted(torch.nn.ReLU):
        def forward(self, x):
            return super().forward(x) - 0.5

    net = FeedFwdNN(NNParams(input_dim=3, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU))
    consumer = Doubled(4, 2)
    consumer.load_state_dict(net.layers[1].state_dict())
    net.layers[1] = consumer
    with pytest.raises(ValueError, match="Doubled"):
        widen(net, layer_name="layers.0", new_width=6)
    stock = SimpleNamespace(params=SimpleNamespace(activation=torch.nn.ReLU))
    _check_relu_activation(stock, "layers", 0)  # a stock ReLU factory passes
    shifted = SimpleNamespace(params=SimpleNamespace(activation=Shifted))
    with pytest.raises(ValueError, match="Shifted"):
        _check_relu_activation(shifted, "layers", 0)


# ----- #515: NumPy values in identity, lineage, metric and monitor fields


def _tiny_net_and_model():
    from nnx import Activations, Devices, Losses, Nets, NNModelParams

    net = NNParams(input_dim=4, output_dim=2, hidden_dims=[3], dropout_prob=0.0, activation=Activations.RELU)
    return net, NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)


def _pinned_optim(lr_multiplier=0.1, weight_decay=0, name_pattern="layers.0.*"):
    from nnx import NNOptimParams, NNParamGroupSpec, Optims

    group = NNParamGroupSpec(name_pattern=name_pattern, lr_multiplier=lr_multiplier, weight_decay=weight_decay)
    return NNOptimParams(
        name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=weight_decay, param_groups=[group]
    )


def _pinned_metrics_and_monitor(name="acc", metric="acc"):
    from nnx import MetricSpec, MonitorSpec

    return (MetricSpec("accuracy", name=name),), MonitorSpec(
        metric=metric, split="val", mode="max", on_missing="error", on_nonfinite="error"
    )


def test_plain_value_run_ids_are_unchanged():
    """Ids pinned at e69fd74, before #515 normalized NumPy values: plain
    `int` / `float` / `str` configs keep them byte for byte (weight_decay=0
    stays an int, not the float require_finite_real returns)."""
    from nnx import MonitorSpec, NNSchedulerParams, NNTrainerParams, Schedulers
    from nnx.nn.params.nn_run import NNRun
    from nnx.trainer.trainer import _representative_train_params

    net, model = _tiny_net_and_model()
    metrics, monitor = _pinned_metrics_and_monitor()
    lineage = dict(data_id="ds-1", parent_run_id="4c968b3c916f88b0f36bdfd2fc855938", resume_from_checkpoint="best")
    train = NNTrainParams(n_epochs=3, optim=_pinned_optim(), metrics=metrics, monitor=monitor, **lineage)
    assert NNRun(net=net, model=model, train=train, salt="exp-a").id == "3018c6a879524cdb454ea6f908c26177"
    scheduler = NNSchedulerParams(
        min_lr=0.0,
        factor=0.5,
        patience=1,
        cooldown=0,
        threshold=0.0,
        kind=Schedulers.STEP,
        step_size=1,
        clock="optimizer_update",
    )
    trainer = NNTrainerParams(
        n_epochs=2,
        optims={"g": _pinned_optim()},
        schedulers={"g": scheduler},
        metrics=metrics,
        monitor=MonitorSpec(metric="acc", mode="max"),
        **lineage,
    )
    run = NNRun(net=net, model=model, train=_representative_train_params(trainer), trainer=trainer, salt="exp-a")
    assert run.id == "3f4ff8662ccba4094b9d2386de273b86"


def test_a_numpy_value_gets_the_run_id_of_its_plain_python_value():
    """A NumPy value hashes as float(value) / str(value): np.float32(1e-3)
    matches float(np.float32(1e-3)), which is not 1e-3."""
    import numpy as np

    from nnx.nn.params.nn_run import NNRun

    net, model = _tiny_net_and_model()

    def run_id(lr_multiplier=0.1, weight_decay=0, name_pattern="layers.0.*", salt="exp-a", name="acc", **train):
        metrics, monitor = _pinned_metrics_and_monitor(name=name, metric=name)
        params = NNTrainParams(
            n_epochs=1,
            optim=_pinned_optim(lr_multiplier, weight_decay, name_pattern),
            metrics=metrics,
            monitor=monitor,
            **train,
        )
        return NNRun(net=net, model=model, train=params, salt=salt).id

    single = np.float32(1e-3)
    assert run_id(lr_multiplier=single) == run_id(lr_multiplier=float(single)) != run_id(lr_multiplier=1e-3)
    assert run_id(lr_multiplier=np.logspace(-2, 0, 3)[1]) == run_id(lr_multiplier=0.1)
    assert run_id(weight_decay=np.float64(0)) == run_id(weight_decay=0.0) != run_id(weight_decay=0)
    s = np.str_
    assert run_id(name_pattern=s("layers.0.*"), salt=s("exp-a"), name=s("acc")) == run_id()
    lineage = dict(data_id="ds-1", parent_run_id="a" * 32, resume_from_checkpoint="best", resume_epochs="planned")
    assert run_id(**{k: s(v) for k, v in lineage.items()}) == run_id(**lineage)
    assert run_id(resume_from_run_id=s("a" * 32)) == run_id(resume_from_run_id="a" * 32)


def _fit(**train):
    import contextlib
    import io

    import torch

    from nnx import Callback, NNModel, set_seed

    class EpochCounter(Callback):
        trained = 0

        def on_epoch_end(self, ctx):
            EpochCounter.trained += 1

    X = torch.randn(16, 4, generator=torch.Generator().manual_seed(1))
    Y = (X[:, 0] > 0).long()
    loader = [(X[:8], Y[:8]), (X[8:], Y[8:])]
    salt = train.pop("salt", None)
    set_seed(0)
    net, model = _tiny_net_and_model()
    params = NNTrainParams(n_epochs=2, train_loader=loader, val_loader=loader, **train)
    with contextlib.redirect_stdout(io.StringIO()):
        run = NNModel(net_params=net, params=model).train(params, callbacks=[EpochCounter()], salt=salt)
    return run, EpochCounter.trained


def _run_dirs():
    import os

    return sorted(d for d in os.listdir("runs") if not d.startswith(".") and d != "best")


@pytest.mark.parametrize(
    "field",
    ["salt", "data_id", "parent_run_id", "resume_from_checkpoint", "resume_from_run_id", "metric_name", "monitor"],
)
def test_numpy_strings_train_save_and_reload_with_the_plain_str_run_id(field, tmp_path, monkeypatch):
    """Ticket #515 Example 2: each `np.str_` field trained one epoch, then
    run.yaml failed to save and the run directory was deleted."""
    import numpy as np

    from nnx import MetricSpec, MonitorSpec
    from nnx.nn.params.nn_run import NNRun

    monkeypatch.chdir(tmp_path)
    parent, _ = _fit()

    def config(text):
        return {
            "salt": dict(salt=text("exp-a")),
            "data_id": dict(data_id=text("ds-1")),
            # tag "first": with the default "last" this run would share its id with the resume
            "parent_run_id": dict(parent_run_id=text(parent.id), resume_from_checkpoint="first"),
            "resume_from_checkpoint": dict(parent_run_id=parent.id, resume_from_checkpoint=text("best")),
            "resume_from_run_id": dict(resume_from_run_id=text(parent.id)),
            "metric_name": dict(metrics=(MetricSpec("accuracy", name=text("acc")),)),
            "monitor": dict(monitor=MonitorSpec(metric=text("loss"), split=text("val"), mode=text("min"))),
        }[field]

    run, trained = _fit(**config(np.str_))
    assert trained == 2
    loaded = NNRun.load(run.id)
    assert loaded.id == run.id and len({idp.epoch_idx for idp in loaded.idps}) == 2  # a resume numbers on
    assert type(run.salt) is type(loaded.salt) is (str if field == "salt" else type(None))
    plain = config(str)
    salt = plain.pop("salt", None)
    net, model = _tiny_net_and_model()
    assert run.id == NNRun(net=net, model=model, train=NNTrainParams(n_epochs=2, **plain), salt=salt).id


@pytest.mark.parametrize("lineage", [12345, "", "  ", "run"])
def test_parent_run_id_must_be_a_run_id_string_before_any_epoch(lineage, tmp_path, monkeypatch):
    """Ticket #515 Example 3: an int lineage trained and was recorded; an
    NNRun (a forgotten `.id`) trained one epoch, then failed to save."""
    monkeypatch.chdir(tmp_path)
    parent, _ = _fit()
    value = parent if lineage == "run" else lineage
    match = r"parent_run_id.*\.id" if lineage == "run" else "parent_run_id must be a non-empty run id string"
    with pytest.raises(ValueError, match=match) as refused:
        NNTrainParams(n_epochs=1, parent_run_id=value)
    # The copy hint is for a lineage a saved run.yaml can hold; state() drops "".
    assert ("a copy of them must set parent_run_id" in str(refused.value)) is (lineage in (12345, "  "))
    before = _run_dirs()
    with pytest.raises(ValueError, match=match):
        _fit(parent_run_id=value)
    assert _run_dirs() == before  # refused at construction: nothing trained or written


_LEGACY_INT_LINEAGE_RUN_ID = "3e717f00b951b070b1982e6daccac701"
# run.yaml (and idps.csv below) written at e69fd74 by
# NNModel.train(NNTrainParams(n_epochs=1, parent_run_id=12345)), which that
# version accepted.
_LEGACY_INT_LINEAGE_RUN_YAML = f"""id: {_LEGACY_INT_LINEAGE_RUN_ID}
model:
  device: cpu
  loss: cross_entropy
  net: feed_fwd
net:
  activation: relu
  dropout_prob: 0.0
  hidden_dims: '[3]'
  input_dim: 4
  output_dim: 2
train:
  n_epochs: 1
  optim:
    max_lr: 0.01
    momentum: (0.9, 0.999)
    name: adam
    weight_decay: 5.0e-05
  parent_checkpoint: last
  parent_run_id: 12345
  scheduler:
    cooldown: 2
    factor: 0.95
    min_lr: 1.0e-07
    patience: 8
    threshold: 0.001
"""


def test_a_run_saved_with_an_int_lineage_still_loads_with_its_id(tmp_path, monkeypatch):
    """The new parent_run_id check must not orphan a run saved before it."""
    from nnx.nn.params.nn_run import NNRun

    run_dir = tmp_path / "runs" / _LEGACY_INT_LINEAGE_RUN_ID
    run_dir.mkdir(parents=True)
    (run_dir / "run.yaml").write_text(_LEGACY_INT_LINEAGE_RUN_YAML, encoding="utf-8")
    (run_dir / "idps.csv").write_text(
        ",lr,iter_idx,epoch_idx,batch_idx,val_edp,train_edp.f1,train_edp.recall,train_edp.accuracy,"
        "train_edp.precision,train_edp.loss,train_edp.error\n"
        "0,0.01,0,0,0,,0.38461538461538464,0.5,0.625,0.3125,0.68516606092453,0.375\n"
        "1,0.01,1,0,1,,0.2,0.5,0.25,0.125,0.9307830333709717,0.75\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    loaded = NNRun.load(_LEGACY_INT_LINEAGE_RUN_ID)
    assert loaded.id == _LEGACY_INT_LINEAGE_RUN_ID
    assert loaded.train.parent_run_id == 12345 and loaded.train.state()["parent_run_id"] == 12345
    # Only from_state admits it: a copy goes back through the constructor
    # and says how to fix it, and replacing the lineage makes it copyable.
    import dataclasses

    with pytest.raises(ValueError, match="a copy of them must set parent_run_id to a run id string or None"):
        loaded.train.with_train_loader([])
    with pytest.raises(ValueError, match="NNTrainParams.parent_run_id"):
        dataclasses.replace(loaded.train)
    for lineage in (None, "12345"):
        assert dataclasses.replace(loaded.train, parent_run_id=lineage).with_train_loader([]).parent_run_id == lineage


# --- #544: integers too large for a float, and NumPy dropout -------------------------------------

_HUGE = 10**400  # float(_HUGE) raises OverflowError
_UNPRINTABLE = 10**5000  # past Python's 4300-digit int-to-str limit: repr() raises ValueError
_TRANSFORMER = dict(input_dim=8, output_dim=8, n_heads=2, vocab_size=8, n_layers=1, d_model=8, max_seq_len=8)
_VIT = dict(input_dim=48, output_dim=8, n_heads=2, image_size=4, patch_size=2, d_model=8, n_layers=1)
_CONV = dict(input_dim=64, output_dim=2, hidden_dims=[8], conv_channels=[4])


def _dropout_sites():
    from nnx import NNConvParams, NNMoEParams, NNTransformerParams, NNViTParams

    base = dict(input_dim=2, output_dim=2, hidden_dims=[4])
    state = NNParams(dropout_prob=0.0, **base).state()
    return [
        pytest.param(
            lambda v: NNParams(dropout_prob=v, **base), "0.0 <= dropout_prob <= 1.0", id="NNParams.dropout_prob"
        ),
        pytest.param(
            lambda v: NNParams(dropout_prob=0.0, dropout_probs=[v], **base),
            "0.0 <= dropout_probs[i] <= 1.0",
            id="NNParams.dropout_probs",
        ),
        pytest.param(
            lambda v: NNParams.from_state({**state, "dropout_prob": v}),
            "0.0 <= dropout_prob <= 1.0",
            id="NNParams.from_state",
        ),
        pytest.param(
            lambda v: NNTransformerParams(dropout_prob=0.0, attn_dropout=v, **_TRANSFORMER),
            "0.0 <= attn_dropout <= 1.0",
            id="NNTransformerParams.attn_dropout",
        ),
        pytest.param(
            lambda v: NNTransformerParams(dropout_prob=0.0, resid_dropout=v, **_TRANSFORMER),
            "0.0 <= resid_dropout <= 1.0",
            id="NNTransformerParams.resid_dropout",
        ),
        pytest.param(
            lambda v: NNTransformerParams(dropout_prob=v, **_TRANSFORMER),
            "0.0 <= dropout_prob <= 1.0",
            id="NNTransformerParams.dropout_prob",
        ),
        pytest.param(
            lambda v: NNViTParams(dropout_prob=v, **_VIT), "0.0 <= dropout_prob <= 1.0", id="NNViTParams.dropout_prob"
        ),
        pytest.param(
            lambda v: NNViTParams(dropout_prob=0.0, attn_dropout=v, **_VIT),
            "attn_dropout",
            id="NNViTParams.attn_dropout",
        ),
        pytest.param(
            lambda v: NNViTParams(dropout_prob=0.0, resid_dropout=v, **_VIT),
            "resid_dropout",
            id="NNViTParams.resid_dropout",
        ),
        pytest.param(
            lambda v: NNConvParams(dropout_prob=v, **_CONV),
            "0.0 <= dropout_prob <= 1.0",
            id="NNConvParams.dropout_prob",
        ),
        pytest.param(
            lambda v: NNConvParams(dropout_prob=0.0, dropout_probs=[v], **_CONV),
            "0.0 <= dropout_probs[i] <= 1.0",
            id="NNConvParams.dropout_probs",
        ),
        pytest.param(
            lambda v: NNMoEParams(dropout_prob=v, num_experts=2, **base),
            "0.0 <= dropout_prob <= 1.0",
            id="NNMoEParams.dropout_prob",
        ),
    ]


@pytest.mark.parametrize(
    "value",
    [_HUGE, -_HUGE, _UNPRINTABLE, True, "0.1", float("nan"), float("inf"), 2],
    ids=["10**400", "-10**400", "10**5000", "True", "str", "nan", "inf", "2"],
)
@pytest.mark.parametrize(("make", "wording"), _dropout_sites())
def test_a_dropout_probability_outside_the_reals_in_0_1_is_refused_by_name(make, wording, value):
    """#544: 10**400 raised a raw OverflowError from math.isfinite (a
    regression); now it is out of range like 2, with the established
    "0.0 <= x <= 1.0" wording (NNViTParams' own probabilities name the
    field in require_finite_real's wording)."""
    with pytest.raises(ValueError, match=re.escape(wording)):
        make(value)


@pytest.mark.parametrize("value", [_HUGE, -_HUGE, _UNPRINTABLE], ids=["10**400", "-10**400", "10**5000"])
@pytest.mark.parametrize(("make", "wording"), _dropout_sites())
def test_a_dropout_probability_too_large_for_a_float_is_described_not_printed(make, wording, value):
    """#544: the refusal calls it "an integer too large for a float", as
    require_finite_real does, rather than printing 401 digits — or, past
    4300 digits, failing with Python's own int-to-str limit error while
    the message was built, so the field was never named."""
    with pytest.raises(ValueError, match=re.escape(wording)) as caught:
        make(value)
    assert "too large for a float" in str(caught.value) and "0000000000" not in str(caught.value)


def test_valid_dropout_states_hash_as_before():
    import numpy as np

    plain = NNParams(input_dim=2, output_dim=2, hidden_dims=[4], dropout_prob=0.25, dropout_probs=[1])
    assert plain.state()["dropout_prob"] == 0.25 and plain.dropout_probs == [1] and type(plain.dropout_probs[0]) is int
    numpy = NNParams(
        input_dim=2, output_dim=2, hidden_dims=[4], dropout_prob=np.float64(0.25), dropout_probs=[np.int64(1)]
    )
    assert numpy.state() == plain.state()


def _kd_teacher():
    from nnx import Devices, Losses, Nets, NNModel, NNModelParams

    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _oversized_sites():
    import torch

    from nnx.embeddings import text_contrastive_train_step_factory, train_contrastive
    from nnx.generation.logits_processors import RepetitionPenalty, TemperatureScaling
    from nnx.monitors import MonitorSpec
    from nnx.objectives import KDObjective, LossTerm
    from nnx.paradigms import (
        cutmix_train_step_factory,
        dpo_train_step_factory,
        feature_kd_train_step_factory,
        kd_train_step_factory,
        mixup_train_step_factory,
        moe_train_step_factory,
        nt_xent_loss,
        random_block_mask,
        simclr_train_step_factory,
    )
    from nnx.streaming import StreamingMetrics
    from nnx.tasks import TaskSpec

    pairs = [("a", "b"), ("c", "d")]
    return [
        pytest.param(lambda v: TaskSpec("multilabel", threshold=v), "threshold", id="TaskSpec.threshold"),
        pytest.param(lambda v: MonitorSpec("loss", min_delta=v), "min_delta", id="MonitorSpec.min_delta"),
        pytest.param(lambda v: LossTerm("t", torch.tensor(1.0), 1, weight=v), "weight", id="LossTerm.weight"),
        pytest.param(lambda v: LossTerm("t", torch.tensor(1.0), v), "denominator", id="LossTerm.denominator"),
        pytest.param(
            lambda v: StreamingMetrics([], "bernoulli", threshold=v), "threshold", id="StreamingMetrics.threshold"
        ),
        pytest.param(lambda v: kd_train_step_factory(_kd_teacher(), temperature=v), "temperature", id="kd.temperature"),
        pytest.param(
            lambda v: feature_kd_train_step_factory(_kd_teacher(), auxiliary_layers={"0": "0"}, temperature=v),
            "temperature",
            id="feature_kd.temperature",
        ),
        pytest.param(lambda v: KDObjective(_kd_teacher(), temperature=v), "temperature", id="KDObjective.temperature"),
        pytest.param(lambda v: mixup_train_step_factory(alpha=v), "alpha", id="mixup.alpha"),
        pytest.param(lambda v: cutmix_train_step_factory(alpha=v), "alpha", id="cutmix.alpha"),
        pytest.param(lambda v: moe_train_step_factory(aux_loss_weight=v), "aux_loss_weight", id="moe.aux_loss_weight"),
        pytest.param(lambda v: dpo_train_step_factory(_kd_teacher(), beta=v), "beta", id="dpo.beta"),
        pytest.param(lambda v: simclr_train_step_factory(temperature=v), "temperature", id="simclr.temperature"),
        pytest.param(
            lambda v: nt_xent_loss(torch.randn(4, 3), torch.randn(4, 3), temperature=v),
            "temperature",
            id="nt_xent.temperature",
        ),
        pytest.param(
            lambda v: text_contrastive_train_step_factory(temperature=v),
            "temperature",
            id="text_contrastive.temperature",
        ),
        pytest.param(
            lambda v: train_contrastive(torch.nn.Linear(2, 2), pairs, temperature=v),
            "temperature",
            id="train_contrastive.temperature",
        ),
        pytest.param(lambda v: train_contrastive(torch.nn.Linear(2, 2), pairs, lr=v), "lr", id="train_contrastive.lr"),
        pytest.param(
            lambda v: train_contrastive(torch.nn.Linear(2, 2), pairs, grad_clip_norm=v),
            "grad_clip_norm",
            id="train_contrastive.grad_clip_norm",
        ),
        pytest.param(
            lambda v: random_block_mask(n_patches=16, grid_size=4, block_aspect=(0.5, v)),
            "block_aspect[1]",
            id="random_block_mask.block_aspect",
        ),
        pytest.param(lambda v: TemperatureScaling(v), "temperature", id="TemperatureScaling"),
        pytest.param(lambda v: RepetitionPenalty(v), "repetition_penalty", id="RepetitionPenalty"),
    ]


@pytest.mark.parametrize(
    "value", [_HUGE, -_HUGE, _UNPRINTABLE, -_UNPRINTABLE], ids=["10**400", "-10**400", "10**5000", "-10**5000"]
)
@pytest.mark.parametrize(("make", "field"), _oversized_sites())
def test_an_integer_too_large_for_a_float_is_refused_by_name(make, field, value):
    """#544: these sites raised a raw OverflowError for 10**400 (or, from the
    paradigm factories fixed since, accepted it); each now raises a
    ValueError — or its module's ValueError subclass — naming the field."""
    with pytest.raises(ValueError, match=re.escape(field)):
        make(value)


def _count_sites():
    import torch

    from nnx import ResumeStatus, distributed
    from nnx.components import ComponentSpec
    from nnx.embeddings import embed_texts
    from nnx.quantize.qat import QATLifecycleCallback
    from nnx.search import IntParam

    def partition(**kwargs):
        return distributed.RankPartition(**{"n": 8, "rank": 0, "world_size": 2, **kwargs})

    return [
        pytest.param(lambda v: partition(seed=v), "seed", id="RankPartition.seed"),
        pytest.param(lambda v: partition(n=-abs(v)), "requires n >= 0", id="RankPartition.n"),
        pytest.param(lambda v: partition(rank=abs(v)), "rank", id="RankPartition.rank"),
        pytest.param(lambda v: partition(world_size=-abs(v)), "world_size", id="RankPartition.world_size"),
        pytest.param(lambda v: partition().set_epoch(-abs(v)), "epoch", id="RankPartition.set_epoch"),
        pytest.param(
            lambda v: distributed.ShardedLoader([0, 1], partition(n=2), batch_size=-abs(v)),
            "batch_size",
            id="ShardedLoader.batch_size",
        ),
        pytest.param(lambda v: distributed.shutdown(timeout_seconds=v), "timeout_seconds", id="shutdown.timeout"),
        pytest.param(lambda v: IntParam(name="k", low=0, high=-abs(v)), "k", id="IntParam.high"),
        pytest.param(lambda v: ComponentSpec("x", version=-abs(v)), "version", id="ComponentSpec.version"),
        pytest.param(lambda v: ResumeStatus(source_epoch=-abs(v)), "source_epoch", id="ResumeStatus.source_epoch"),
        pytest.param(lambda v: QATLifecycleCallback(groupsize=-abs(v)), "groupsize", id="QAT.groupsize"),
        pytest.param(
            lambda v: embed_texts(torch.nn.Linear(2, 2), ["a"], batch_size=-abs(v)), "batch_size", id="embed_texts"
        ),
        pytest.param(lambda v: NNParams(input_dim=-abs(v), output_dim=2, dropout_prob=0.0), "input_dim", id="NNParams"),
    ]


@pytest.mark.parametrize("value", [_UNPRINTABLE, -_UNPRINTABLE], ids=["10**5000", "-10**5000"])
@pytest.mark.parametrize(("make", "field"), _count_sites())
def test_an_integer_past_the_str_limit_is_refused_by_name(make, field, value):
    """#544: an integer past Python's 4300-digit int-to-str limit made the
    refusal itself fail (repr() raised "Exceeds the limit (4300 digits)"
    while the message was built), so the field was never named; the message
    now gives the integer's size instead."""
    with pytest.raises((ValueError, TypeError), match=re.escape(field)) as caught:
        make(value)
    assert "Exceeds the limit" not in str(caught.value)


def test_shown_quotes_a_value_and_describes_an_unprintable_integer():
    import numpy as np

    from nnx._validation import shown

    assert shown(2**64) == "18446744073709551616" and shown(np.int64(3)) == repr(np.int64(3))
    assert shown(0.5) == "0.5" and shown("x") == "'x'" and shown(True) == "True"
    assert shown(_UNPRINTABLE) == "an integer of 16610 bits" == shown(-_UNPRINTABLE)
    assert shown(_HUGE, real=True) == "an integer too large for a float" and shown(2, real=True) == "2"


def test_born_again_refuses_an_oversized_temperature_before_generation_zero(tmp_path, monkeypatch):
    import torch

    from nnx import NNOptimParams
    from nnx.paradigms import born_again_train

    monkeypatch.chdir(tmp_path)
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(torch.randn(4, 4), torch.randint(0, 3, (4,)))],
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
    )
    for value in (_HUGE, -_HUGE):
        with pytest.raises(ValueError, match="temperature"):
            born_again_train(_kd_teacher(), generations=2, train_params=params, temperature=value)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "kwargs",
    [{"temperature": _HUGE}, {"repetition_penalty": _HUGE}, {"repetition_penalty": -_HUGE}],
    ids=["temperature", "repetition_penalty", "-repetition_penalty"],
)
def test_generate_refuses_an_oversized_sampling_setting_by_name(kwargs, tmp_path):
    pytest.importorskip("tokenizers")
    from nnx import Devices, Losses, Nets, NNModelParams, NNTransformerParams
    from nnx.nn.generative_nn_model import GenerativeNNModel
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

    tk = train_bpe(files=None, texts=["the cat sat on the mat"], vocab_size=32, special_tokens=["<unk>"])
    tokenizer = NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tok.json"))
    vocab = tokenizer.vocab_size
    model = GenerativeNNModel(
        net_params=NNTransformerParams(
            input_dim=vocab,
            output_dim=vocab,
            dropout_prob=0.0,
            vocab_size=vocab,
            n_layers=1,
            n_heads=2,
            d_model=8,
            max_seq_len=8,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        tokenizer=tokenizer,
    )
    (field,) = kwargs
    with pytest.raises(ValueError, match=field):
        model.generate("the cat", max_new_tokens=1, **kwargs)


@pytest.mark.parametrize("value", [True, "tensor"], ids=["bool", "tensor"])
def test_the_logits_processors_take_a_plain_real_not_a_bool_or_tensor(value):
    """#544 (documented in the CHANGELOG): TemperatureScaling and
    RepetitionPenalty now validate like the paradigm step factories, so a
    bool or a 0-dim tensor (accepted before) is refused by name; a NumPy
    number is still the plain float it equals."""
    import numpy as np
    import torch

    from nnx.generation.logits_processors import RepetitionPenalty, TemperatureScaling

    for make, field, setting in (
        (TemperatureScaling, "temperature", 0.75),
        (RepetitionPenalty, "repetition_penalty", 1.25),
    ):
        bad = torch.tensor(setting) if value == "tensor" else value
        with pytest.raises(ValueError, match=field):
            make(bad)
        processor = make(np.float32(setting))
        stored = processor.temperature if field == "temperature" else processor.penalty
        assert stored == setting and type(stored) is float


# --- #545: flags, step knobs, task-record counts and iterator inputs ---------


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, [], "numpy"], ids=repr)
@pytest.mark.parametrize("policy", [None, "fp16", "bf16"])
def test_mixed_precision_must_be_a_real_bool(value, policy):
    """#545: a truthy string turned on FP16 + GradScaler on CUDA (and a
    falsy non-bool silently meant False); every non-bool is refused by name,
    with or without a precision policy."""
    import numpy as np

    from nnx import Nets, NNModelParams, PrecisionPolicy

    if value == "numpy":
        value = np.bool_(True)
    precision = PrecisionPolicy(policy) if policy is not None else None
    with pytest.raises(ValueError, match=r"NNModelParams\.mixed_precision must be a bool"):
        NNModelParams(net=Nets.FEED_FWD, mixed_precision=value, precision=precision)


def test_mixed_precision_from_state_refuses_a_string():
    from nnx import NNModelParams

    state = {"net": "feed_fwd", "loss": "cross_entropy", "device": "cpu", "mixed_precision": "false"}
    with pytest.raises(ValueError, match=r"NNModelParams\.mixed_precision must be a bool"):
        NNModelParams.from_state(state)


def test_a_bool_mixed_precision_keeps_its_state_run_id_and_precision():
    """Ids pinned at bc0becb (before #545): the bool check changes no valid
    configuration. The CUDA selection is checked through resolve_precision
    (no GPU needed); real-GPU evidence of FP16 training stays with #420."""
    import torch

    from nnx import Activations, Devices, Losses, Nets, NNModelParams, PrecisionPolicy
    from nnx.nn.params.nn_run import NNRun
    from nnx.precision import resolve_precision

    net = NNParams(input_dim=4, output_dim=2, hidden_dims=[64, 32], dropout_prob=0.0, activation=Activations.RELU)
    expected = {False: "817d53cc6a73783ca50db9e890a899fa", True: "3d13bcb0793b50669c71d54e357ed6a0"}
    for flag, run_id in expected.items():
        model = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, mixed_precision=flag)
        assert ("mixed_precision" in model.state()) is flag
        assert NNModelParams.from_state(model.state()) == model
        assert NNRun(net=net, model=model, train=NNTrainParams(n_epochs=1), salt="exp-a").id == run_id
        on_cuda = resolve_precision(model, "cuda")
        assert on_cuda.effective == ("fp16" if flag else "fp32")
        assert on_cuda.uses_scaler is flag
        assert on_cuda.autocast_dtype == (torch.float16 if flag else None)
    fp16 = NNModelParams(net=Nets.FEED_FWD, mixed_precision=True, precision=PrecisionPolicy("fp16"))
    assert fp16.mixed_precision is False and fp16.precision == PrecisionPolicy("fp16")


def _step_context(**knobs):
    import torch

    from nnx import Activations, Losses, Nets, NNModel, NNModelParams, TrainStepContext

    torch.manual_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY),
    )
    X = torch.randn(16, 4, generator=torch.Generator().manual_seed(1))
    batch = (X, torch.arange(16) % 3)
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.5)
    kwargs = {"grad_clip_norm": None, "accumulate_grad_batches": 1, **knobs}
    return model, lambda: TrainStepContext(
        model=model,
        batch=batch,
        optimizer=optimizer,
        scaler=None,
        extra_metrics=None,
        batch_idx=0,
        epoch_idx=0,
        is_last_batch=True,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"accumulate_grad_batches": 0}, "accumulate_grad_batches must be >= 1"),
        ({"accumulate_grad_batches": -1}, "accumulate_grad_batches must be >= 1"),
        ({"accumulate_grad_batches": 2.5}, "accumulate_grad_batches"),
        ({"accumulate_grad_batches": True}, "accumulate_grad_batches"),
        ({"accumulate_grad_batches": "2"}, "accumulate_grad_batches"),
        ({"grad_clip_norm": 0.0}, "grad_clip_norm must be > 0 when set"),
        ({"grad_clip_norm": -1.0}, "grad_clip_norm must be > 0 when set"),
        ({"grad_clip_norm": float("nan")}, "grad_clip_norm"),
        ({"grad_clip_norm": float("inf")}, "grad_clip_norm"),
        ({"grad_clip_norm": True}, "grad_clip_norm"),
    ],
    ids=repr,
)
def test_a_hand_built_train_step_context_refuses_the_optimizer_domain(knobs, match):
    """#545: TrainStepContext enforces the NNOptimParams domain at
    construction — before any step, a ZeroDivisionError, gradient ascent or
    zeroed / sign-flipped gradients."""
    from nnx import NNOptimParams, Optims

    _, build = _step_context(**knobs)
    with pytest.raises(ValueError, match=match):
        build()
    with pytest.raises(ValueError, match=match):  # one predicate: the optimizer config says the same
        NNOptimParams(name=Optims.SGD, max_lr=0.5, weight_decay=0.0, momentum=0.0, **knobs)


def test_a_valid_train_step_context_keeps_its_knobs():
    import numpy as np

    for knobs in ({}, {"grad_clip_norm": 0.5, "accumulate_grad_batches": 3}, {"grad_clip_norm": 2}):
        ctx = _step_context(**knobs)[1]()
        assert ctx.grad_clip_norm == knobs.get("grad_clip_norm")
        assert type(ctx.grad_clip_norm) is type(knobs.get("grad_clip_norm"))
        assert ctx.accumulate_grad_batches == knobs.get("accumulate_grad_batches", 1)
    ctx = _step_context(accumulate_grad_batches=np.int64(2))[1]()
    assert ctx.accumulate_grad_batches == 2 and type(ctx.accumulate_grad_batches) is int


@pytest.mark.parametrize("count", [float("nan"), float("inf"), float("-inf")], ids=repr)
def test_a_non_finite_task_record_count_is_refused_by_name(count):
    """#545: the integral test ran before any finiteness test, so NaN raised
    an unnamed ValueError and ±inf an OverflowError (past `except ValueError`)."""
    import numpy as np

    from nnx import NNEvaluationDataPoint

    for value in (count, np.float64(count)):
        with pytest.raises(ValueError, match="NNEvaluationDataPoint count must be a non-negative integer"):
            NNEvaluationDataPoint(kind="regression", count=value, status="ok")
        with pytest.raises(ValueError, match="NNEvaluationDataPoint count must be a non-negative integer"):
            NNEvaluationDataPoint.from_state({"kind": "regression", "count": value, "status": "ok"})


def test_an_integral_task_record_count_is_still_accepted():
    from nnx import NNEvaluationDataPoint

    record = NNEvaluationDataPoint(kind="regression", count=3.0, status="ok")
    assert record.count == 3 and type(record.count) is int
    assert NNEvaluationDataPoint(kind="regression", count=10**400, status="ok").count == 10**400
    assert NNEvaluationDataPoint.from_state({"kind": "regression", "count": 3.0, "status": "ok"}).count == 3
    assert NNEvaluationDataPoint(kind="regression", count=0, status="empty").count == 0


def _hidden_iterables():
    return {
        "map": lambda: map(int, "64,32".split(",")),
        "generator": lambda: (w for w in (64, 32)),
        "iter": lambda: iter([64, 32]),
        "tuple": lambda: (64, 32),
    }


@pytest.mark.parametrize("kind", list(_hidden_iterables()))
def test_an_iterable_hidden_dims_is_materialized_once(kind):
    """#545: the error message's `list(...)` consumed a one-shot iterator, so
    validation read it exhausted and the model had no hidden layers."""
    import torch

    from nnx import Devices, Losses, Nets, NNModel, NNModelParams
    from nnx.nn.params.nn_run import NNRun

    reference = NNParams(input_dim=4, output_dim=2, hidden_dims=[64, 32], dropout_prob=0.0)
    params = NNParams(input_dim=4, output_dim=2, hidden_dims=_hidden_iterables()[kind](), dropout_prob=0.0)
    assert params.hidden_dims == [64, 32] and params.dims == [4, 64, 32, 2]
    assert params.state() == reference.state()
    model = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    train = NNTrainParams(n_epochs=1)
    assert NNRun(net=params, model=model, train=train).id == NNRun(net=reference, model=model, train=train).id
    built = NNModel(net_params=params, params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
    shapes = [tuple(m.weight.shape) for m in built.net.modules() if isinstance(m, torch.nn.Linear)]
    assert shapes == [(64, 4), (32, 64), (2, 32)]


def test_an_iterator_hidden_dims_is_validated_and_moe_behaves_the_same():
    from nnx.nn.params.nn_moe_params import NNMoEParams

    with pytest.raises(ValueError, match=re.escape("NNParams requires all hidden_dims > 0, got [64, -1]")):
        NNParams(input_dim=4, output_dim=2, hidden_dims=iter([64, -1]), dropout_prob=0.0)
    moe = NNMoEParams(
        input_dim=4, output_dim=2, hidden_dims=map(int, "64,32".split(",")), dropout_prob=0.0, num_experts=2
    )
    assert moe.hidden_dims == [64, 32]
    with pytest.raises(ValueError, match=re.escape("NNMoEParams requires all hidden_dims > 0, got [64, -1]")):
        NNMoEParams(input_dim=4, output_dim=2, hidden_dims=iter([64, -1]), dropout_prob=0.0, num_experts=2)
    with pytest.raises(ValueError, match="at least one hidden layer"):
        NNMoEParams(input_dim=4, output_dim=2, hidden_dims=iter([]), dropout_prob=0.0, num_experts=2)


def _conv(channels):
    from nnx import Activations
    from nnx.nn.params.nn_conv_params import NNConvParams

    return NNConvParams(
        input_dim=784,
        output_dim=10,
        dropout_prob=0.0,
        conv_channels=channels,
        kernel_size=3,
        stride=1,
        padding=1,
        pool_size=2,
        activation=Activations.RELU,
    )


def test_an_iterable_conv_channels_is_materialized_once():
    from nnx import Losses, Nets, NNModel, NNModelParams

    reference = _conv([4, 8])
    for channels in (map(int, "4,8".split(",")), (c for c in (4, 8)), iter([4, 8]), (4, 8)):
        params = _conv(channels)
        assert params.conv_channels == [4, 8] and params.state() == reference.state()
        NNModel(net_params=params, params=NNModelParams(net=Nets.CONV, loss=Losses.CROSS_ENTROPY))
    for channels in (iter([4, -1]), iter([])):
        with pytest.raises(ValueError, match="NNConvParams requires non-empty conv_channels with all > 0"):
            _conv(channels)
    with pytest.raises(ValueError, match=re.escape("all > 0, got [4, -1]")):
        _conv(iter([4, -1]))


def test_generation_and_diffusion_counts_use_the_shared_count_message():
    import numpy as np

    from nnx import NoiseSchedulers
    from nnx.diffusion.objective import DiffusionObjective
    from nnx.generation.logits_processors import TopKFilter
    from nnx.generation.pipeline import LogitsStage

    with pytest.raises(ValueError, match=r"^TopKFilter requires top_k >= 1, got 0$"):
        TopKFilter(0)
    with pytest.raises(ValueError, match=r"^LogitsStage requires top_k to be an integer >= 1, got 2\.5 of type float$"):
        LogitsStage("top_k", 2.5)
    with pytest.raises(
        ValueError, match=r"^DiffusionObjective requires seed >= 0 and <= 18446744073709551615, got -1$"
    ):
        DiffusionObjective(NoiseSchedulers.LINEAR(T=10), seed=-1)
    assert TopKFilter(np.int64(3)).top_k == 3 and LogitsStage("top_k", np.int64(3)).value == 3
    assert DiffusionObjective(NoiseSchedulers.LINEAR(T=10), seed=np.uint64(2**64 - 1)).seed == 2**64 - 1
