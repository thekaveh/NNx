"""FEAT-189: flow matching (rectified flow) as an objective.

The loss is the closed-form velocity error on the objective's draws;
uneven microbatches take the full-batch update; the draws are the
documented stream of the objective's generator; OT coupling pairs by
minimum cost and is refused with accumulation; label dropout replaces
labels with the null label; the settings are validated.
"""

from __future__ import annotations

import sys

import pytest
import torch

from nnx import (
    Callback,
    DiffusionMLP,
    FlowMatchingObjective,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    Optims,
    TimeSampler,
    flow_matching_objective,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


class _FlowNet(DiffusionMLP):
    """DiffusionMLP as a velocity net: its embedding expects step-scale t, so t in [0, 1] is scaled by 1000."""

    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)


class _LabelNet(torch.nn.Module):
    """A class-conditional velocity net that records the labels it was called with."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.label = torch.nn.Embedding(n_classes + 1, 4)  # the last id is the null label
        self.linear = torch.nn.Linear(2 + 1 + 4, 2)
        self.seen: list[torch.Tensor] = []

    def forward(self, x, t, y):
        self.seen.append(y.clone())
        return self.linear(torch.cat([x, t[:, None], self.label(y)], 1))


def _model(net: torch.nn.Module | None = None, seed: int = 0) -> NNModel:
    set_seed(seed)
    net = net if net is not None else _FlowNet(input_dim=2, hidden_dims=[32, 32], time_embed_dim=16)
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _points(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))


def _params(loader, *, accumulate: int = 1, n_epochs: int = 1, **fields) -> NNTrainParams:
    fields.setdefault("overwrite_existing", True)
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        optim=NNOptimParams(
            name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
        ),
        save_phase_checkpoints=False,
        **fields,
    )


def _fixed_draws(n: int, seed: int = 7):
    """A noise_fn handing out fixed per-row times and noise in loader order, however the rows are split."""
    generator = torch.Generator().manual_seed(seed)
    t_all = torch.rand(n, generator=generator)
    x0_all = torch.randn(n, 2, generator=generator)
    state = {"offset": 0}

    def noise_fn(x_1, generator):
        start = state["offset"]
        state["offset"] += x_1.shape[0]
        return t_all[start : state["offset"]], x0_all[start : state["offset"]]

    return noise_fn, t_all, x0_all


class _EventRecorder(Callback):
    def __init__(self, events: list) -> None:
        self.events = events

    def on_optimizer_update(self, ctx, event) -> None:
        self.events.append(event)


@pytest.mark.parametrize("prediction", ["velocity", "x"])
def test_the_loss_is_the_closed_form_velocity_error(prediction):
    model = _model()
    x_1 = _points(5)
    noise_fn, t, x_0 = _fixed_draws(5)
    objective = flow_matching_objective(prediction=prediction, noise_fn=noise_fn, t_eps=0.05)
    result = objective(ObjectiveContext(model=model, batch=(x_1, torch.zeros(5)), epoch_idx=0, batch_idx=0))

    tb = t[:, None]
    x_t = tb * x_1 + (1 - tb) * x_0
    with torch.no_grad():
        out = model.net(x_t, t)
    if prediction == "velocity":
        error = out - (x_1 - x_0)
    else:
        error = (out - x_t) / (1 - tb).clamp_min(0.05) - (x_1 - x_t) / (1 - tb).clamp_min(0.05)
    (term,) = result.terms
    assert term.name == "velocity_mse" and term.denominator == 10
    torch.testing.assert_close(term.numerator.detach(), error.pow(2).sum())
    assert result.record.metrics == {"velocity_mse": term.value}


def test_the_default_draws_are_the_documented_stream():
    x_1 = _points(6)
    for sampler in (TimeSampler.uniform(), TimeSampler.logit_normal(-0.4, 1.2)):
        objective = flow_matching_objective(time_sampler=sampler, seed=5)
        drawn = [objective.draw(x_1) for _ in range(2)]
        generator = torch.Generator().manual_seed(5)
        for x_0, t in drawn:
            torch.testing.assert_close(x_0, torch.randn(6, 2, generator=generator), rtol=0, atol=0)
            want = (
                torch.rand(6, generator=generator)
                if sampler.kind == "uniform"
                else torch.sigmoid(-0.4 + 1.2 * torch.randn(6, generator=generator))
            )
            torch.testing.assert_close(t, want, rtol=0, atol=0)


def test_uneven_microbatches_match_the_full_batch_update():
    x = _points(3)
    full_model, split_model = _model(), _model()
    split_model.net.load_state_dict(full_model.net.state_dict())
    full_noise, _, _ = _fixed_draws(3)
    full_events: list = []
    full_model.train(
        _params([(x, torch.zeros(3))]),
        objective=flow_matching_objective(noise_fn=full_noise),
        callbacks=[_EventRecorder(full_events)],
    )
    split_noise, _, _ = _fixed_draws(3)
    split_events: list = []
    split_model.train(
        _params([(x[:2], torch.zeros(2)), (x[2:], torch.zeros(1))], accumulate=4),  # a short [2, 1] window
        objective=flow_matching_objective(noise_fn=split_noise),
        callbacks=[_EventRecorder(split_events)],
    )
    assert len(full_events) == len(split_events) == 1 and split_events[0].microbatches == 2
    assert split_events[0].losses["velocity_mse"] == pytest.approx(full_events[0].losses["velocity_mse"], rel=1e-6)
    for key, value in full_model.net.state_dict().items():
        torch.testing.assert_close(split_model.net.state_dict()[key], value, rtol=1e-6, atol=1e-7, msg=key)


def test_ot_coupling_pairs_by_minimum_cost_and_refuses_accumulation():
    pytest.importorskip("scipy")
    objective = flow_matching_objective(coupling="ot", seed=0)
    assert objective.batch_coupled is True and flow_matching_objective().batch_coupled is False
    x_0, x_1 = _points(8, seed=2), _points(8, seed=3)
    rows, cols = objective._ot_pairs(x_0, x_1)
    paired = (x_0[rows] - x_1[cols]).pow(2).sum()
    assert paired <= (x_0 - x_1).pow(2).sum()
    assert sorted(cols.tolist()) == list(range(8))
    with pytest.raises(ValueError, match=r"^FlowMatchingObjective is batch-coupled \(batch_coupled=True\)"):
        _model().train(_params([(_points(4), torch.zeros(4))] * 2, accumulate=2), objective=objective)
    run = _model().train(_params([(_points(4), torch.zeros(4))] * 2), objective=objective)
    assert run.idps[-1].update_count == 2  # accumulate 1: two updates


def test_ot_coupling_without_scipy_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    expected = r"^flow_matching_objective\(coupling='ot'\) needs scipy: pip install \"thekaveh-nnx\[flow-ot\]\""
    with pytest.raises(ImportError, match=expected):
        flow_matching_objective(coupling="ot")


def test_label_dropout_replaces_labels_with_the_null_label():
    net = _LabelNet()
    model = _model(net)
    labels = torch.arange(400) % 3
    objective = flow_matching_objective(null_label=3, label_dropout=0.25, seed=4)
    objective(ObjectiveContext(model=model, batch=(torch.randn(400, 2), labels), epoch_idx=0, batch_idx=0))
    (seen,) = net.seen
    generator = torch.Generator().manual_seed(4)
    torch.randn(400, 2, generator=generator)  # the noise
    torch.rand(400, generator=generator)  # the times
    drop = torch.rand(400, generator=generator) < 0.25
    assert torch.equal(seen, torch.where(drop, torch.full_like(labels, 3), labels))
    assert 0.15 < drop.float().mean() < 0.35
    objective = flow_matching_objective(null_label=3)  # no dropout: the labels pass through
    objective(ObjectiveContext(model=model, batch=(torch.randn(6, 2), labels[:6]), epoch_idx=0, batch_idx=0))
    assert torch.equal(net.seen[-1], labels[:6])


def test_the_state_round_trips_and_other_settings_are_refused():
    objective = flow_matching_objective(prediction="x", time_sampler=TimeSampler.logit_normal(), seed=3)
    objective.draw(_points(4))
    state = objective.component_state()
    assert state["spec"] == {
        "objective": "flow_matching",
        "loss": "velocity_mse",
        "prediction": "x",
        "time_sampler": {"kind": "logit_normal", "mean": 0.0, "std": 1.0},
        "coupling": "independent",
        "label_dropout": 0.0,
        "null_label": None,
        "t_eps": 0.05,
        "seed": 3,
        "noise_fn": None,
    }
    assert flow_matching_objective(seed=1).spec() != flow_matching_objective(seed=2).spec()
    noise_fn, _, _ = _fixed_draws(4)
    assert flow_matching_objective(noise_fn=noise_fn).spec()["noise_fn"].endswith("._fixed_draws.<locals>.noise_fn")
    resumed = flow_matching_objective(prediction="x", time_sampler=TimeSampler.logit_normal(), seed=3)
    assert resumed.check_component_state(state, version=1) == []
    resumed.load_component_state(state, version=1)
    for a, b in zip(objective.draw(_points(4)), resumed.draw(_points(4)), strict=True):
        assert torch.equal(a, b)
    other = flow_matching_objective(seed=3)
    (problem,) = other.check_component_state(state, version=1)
    assert problem.startswith("the checkpoint's flow-matching objective {'objective': 'flow_matching'")
    assert problem.endswith(": resume with the same flow-matching settings")


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"prediction": "eps"},
            ValueError,
            r"^flow_matching_objective prediction must be 'velocity' or 'x', got 'eps'$",
        ),
        ({"coupling": "sinkhorn"}, ValueError, r"^flow_matching_objective coupling must be 'independent' or 'ot'"),
        (
            {"time_sampler": "uniform"},
            TypeError,
            r"^flow_matching_objective time_sampler must be a TimeSampler, got str$",
        ),
        ({"label_dropout": 1.0}, ValueError, r"^flow_matching_objective requires label_dropout >= 0 and < 1, got 1.0$"),
        ({"label_dropout": 0.1}, ValueError, r"^flow_matching_objective label_dropout=0.1 needs null_label"),
        ({"null_label": -1}, ValueError, r"^flow_matching_objective requires null_label >= 0, got -1$"),
        ({"t_eps": 0.0}, ValueError, r"^flow_matching_objective requires t_eps > 0 and < 1, got 0.0$"),
        ({"noise_fn": 3}, TypeError, r"^flow_matching_objective noise_fn must be callable, got int$"),
        ({"seed": -1}, ValueError, r"seed"),
    ],
)
def test_settings_are_validated(kwargs, error, message):
    with pytest.raises(error, match=message):
        flow_matching_objective(**kwargs)


def test_time_samplers_are_validated():
    with pytest.raises(ValueError, match=r"^TimeSampler requires std > 0, got 0.0$"):
        TimeSampler.logit_normal(0.0, 0.0)
    with pytest.raises(ValueError, match=r"^TimeSampler kind must be 'uniform' or 'logit_normal', got 'beta'$"):
        TimeSampler("beta")
    assert TimeSampler.uniform() == TimeSampler() and TimeSampler.uniform().spec() == {"kind": "uniform"}


def test_batches_and_outputs_are_validated():
    model = _model()

    def call(objective, batch, target=model):
        return objective(ObjectiveContext(model=target, batch=batch, epoch_idx=0, batch_idx=0))

    with pytest.raises(ValueError, match=r"^flow_matching_objective got an empty batch"):
        call(flow_matching_objective(), (torch.zeros(0, 2), torch.zeros(0)))
    with pytest.raises(TypeError, match=r"^flow_matching_objective needs floating-point inputs, got torch.int64$"):
        call(flow_matching_objective(), (torch.zeros(3, 2, dtype=torch.long), torch.zeros(3)))
    conditional = _model(_LabelNet())
    with pytest.raises(ValueError, match=r"needs \(x, labels\) batches"):
        call(flow_matching_objective(null_label=3), torch.zeros(3, 2), conditional)
    with pytest.raises(ValueError, match=r"needs int64 \(or int32\) class labels of shape \(3,\)"):
        call(flow_matching_objective(null_label=3), (torch.zeros(3, 2), torch.zeros(3)), conditional)

    class Squeezed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)

        def forward(self, x, t):
            return self.linear(x).squeeze(-1)

    with pytest.raises(ValueError, match=r"^the flow-matching net must return a tensor of the input's shape \(3, 2\)"):
        call(flow_matching_objective(), (torch.zeros(3, 2), torch.zeros(3)), _model(Squeezed()))
    with pytest.raises(ValueError, match=r"^noise_fn returned times outside \[0, 1\]$"):
        bad = flow_matching_objective(noise_fn=lambda x, g: (torch.full((3,), 2.0), torch.zeros_like(x)))
        call(bad, (torch.zeros(3, 2), torch.zeros(3)))


def test_a_mixture_trains_and_the_loss_falls():
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    generator = torch.Generator().manual_seed(0)
    x = centers[torch.randint(0, 4, (256 * 40,), generator=generator)] + 0.1 * torch.randn(
        256 * 40, 2, generator=generator
    )
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, torch.zeros(len(x))), batch_size=256)
    model = _model(_FlowNet(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32))
    run = model.train(
        NNTrainParams(
            n_epochs=3,
            train_loader=loader,
            optim=NNOptimParams.builder().adam(max_lr=2e-3).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=flow_matching_objective(seed=0),
    )
    losses = [idp.train_edp.loss for idp in run.idps]
    assert sum(losses[-20:]) / 20 < 0.8 * sum(losses[:20]) / 20


def test_the_flow_objective_is_exported():
    import nnx
    import nnx.diffusion

    for name in ("FlowMatchingObjective", "TimeSampler", "flow_matching_objective"):
        assert name in nnx.__all__ and name in nnx.diffusion.__all__
    assert issubclass(FlowMatchingObjective, nnx.StochasticObjective)
    assert FlowMatchingObjective.component_id == "flow_matching.objective"


def test_the_draws_stay_on_the_generators_device():
    x_1, labels, net = _points(8), torch.arange(8) % 3, _LabelNet()
    seen = []
    for device in ("cpu", "meta"):
        model = _model(net)
        with torch.device(device):
            objective = flow_matching_objective(null_label=3, label_dropout=0.5, seed=3)
            result = objective(ObjectiveContext(model=model, batch=(x_1, labels), epoch_idx=0, batch_idx=0))
        seen.append((result.loss(), net.seen[-1].tolist()))
    assert seen[0] == seen[1]
