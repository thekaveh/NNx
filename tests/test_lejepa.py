"""FEAT-192: SIGReg and the LeJEPA objective.

SIGReg is the Epps–Pulley statistic (closed form on the whole line,
Gaussian window) of random unit projections, evaluated by the trapezoid
rule; it is about 1 for Gaussian embeddings and large for collapsed ones.
The LeJEPA objective returns the invariance and SIGReg terms with weights
1 - lam and lam, draws its directions from its own generator (the stream
continues across a resume), refuses accumulation and malformed batches,
and validates its settings.
"""

from __future__ import annotations

import math

import pytest
import torch

from nnx import (
    LeJEPAObjective,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    SIGReg,
    StochasticObjective,
    lejepa_objective,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _epps_pulley(x: torch.Tensor) -> torch.Tensor:
    """N * integral over the real line of |phi_N(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt, in closed form."""
    n = x.shape[0]
    gaps = x[:, None] - x[None, :]
    return n * (
        math.sqrt(2 * math.pi) / n**2 * torch.exp(-gaps.pow(2) / 2).sum()
        - 2 * math.sqrt(math.pi) / n * torch.exp(-x.pow(2) / 4).sum()
        + math.sqrt(2 * math.pi / 3)
    )


def _directions(k: int, s: int, seed: int) -> torch.Tensor:
    directions = torch.randn(k, s, generator=torch.Generator().manual_seed(seed)).double()
    return directions / directions.norm(dim=0, keepdim=True)


def test_sigreg_is_the_epps_pulley_statistic_of_random_unit_projections():
    torch.manual_seed(1)
    z = torch.randn(64, 3, dtype=torch.float64)
    directions = _directions(3, 8, seed=2)
    exact = torch.stack([_epps_pulley(z @ directions[:, s]) for s in range(8)]).mean()
    fine = SIGReg(n_points=4001, t_max=12.0, n_directions=8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(fine, exact, rtol=1e-7, atol=0)
    default = SIGReg(n_directions=8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(default, exact, rtol=1e-2, atol=0)  # 17 knots on [-3, 3]: 0.8% here


def test_sigreg_is_small_for_gaussian_and_large_for_collapsed_embeddings():
    set_seed(0)
    gaussian = torch.randn(4, 512, 16)
    collapsed = torch.randn(4, 512, 1).expand(4, 512, 16)
    sigreg = SIGReg()
    low = sigreg(gaussian, torch.Generator().manual_seed(0))
    high = sigreg(collapsed, torch.Generator().manual_seed(0))
    assert low < 2.0 and high > 50.0  # the roadmap study measured 1.124 and 87.658 for this draw


def test_sigreg_validates_its_settings_and_input():
    with pytest.raises(ValueError, match=r"^SIGReg requires n_points >= 2, got 1$"):
        SIGReg(n_points=1)
    with pytest.raises(ValueError, match=r"^SIGReg requires t_max > 0, got 0.0$"):
        SIGReg(t_max=0.0)
    with pytest.raises(ValueError, match=r"^SIGReg requires n_directions >= 1, got 0$"):
        SIGReg(n_directions=0)
    with pytest.raises(
        ValueError, match=r"^SIGReg needs floating-point embeddings shaped \(\.\.\., N, K\) with N >= 2"
    ):
        SIGReg()(torch.randn(1, 4))
    assert SIGReg().spec() == {"n_points": 17, "t_max": 3.0, "n_directions": 256}
    assert dict(SIGReg().state_dict()) == {}  # the knots are not checkpointed


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(6, 4)

    def forward(self, x):
        return self.linear(x)


def _model() -> NNModel:
    set_seed(0)
    return NNModel(module=_Encoder(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _views(b: int = 8, v: int = 3, seed: int = 0) -> torch.Tensor:
    return torch.randn(b, v, 6, generator=torch.Generator().manual_seed(seed))


def test_the_objective_returns_the_invariance_and_sigreg_terms():
    model = _model()
    views = _views()
    objective = lejepa_objective(lam=0.1, sigreg=SIGReg(n_directions=16), seed=4)
    result = objective(ObjectiveContext(model=model, batch=(views, torch.zeros(8)), epoch_idx=0, batch_idx=0))
    invariance, sigreg = result.terms
    with torch.no_grad():
        z = model.net(views.transpose(0, 1).reshape(24, 6)).reshape(3, 8, 4)
    deviation = z - z.mean(0, keepdim=True)
    assert (invariance.name, invariance.denominator, invariance.weight) == ("invariance", 96, 0.9)
    torch.testing.assert_close(invariance.numerator.detach(), deviation.pow(2).sum())
    want = SIGReg(n_directions=16)(z, generator=torch.Generator().manual_seed(4))
    assert (sigreg.name, sigreg.denominator, sigreg.weight) == ("sigreg", 1, 0.1)
    torch.testing.assert_close(sigreg.numerator.detach(), want)
    assert result.record.loss == pytest.approx(0.9 * invariance.value + 0.1 * sigreg.value)
    assert result.record.metrics == {"invariance": invariance.value, "sigreg": sigreg.value}


def test_the_directions_continue_across_a_state_round_trip():
    objective = lejepa_objective(seed=3)
    assert isinstance(objective, StochasticObjective) and LeJEPAObjective.component_id == "lejepa.objective"
    model = _model()
    ctx = ObjectiveContext(model=model, batch=_views(), epoch_idx=0, batch_idx=0)
    objective(ctx)
    state = objective.component_state()
    assert state["spec"] == {
        "objective": "lejepa",
        "loss": ["invariance", "sigreg"],
        "lam": 0.02,
        "sigreg": {"n_points": 17, "t_max": 3.0, "n_directions": 256},
        "seed": 3,
    }
    assert lejepa_objective(seed=1).spec() != lejepa_objective(seed=2).spec()
    resumed = lejepa_objective(seed=3)
    resumed.load_component_state(state, version=1)
    assert objective(ctx).terms[1].value == resumed(ctx).terms[1].value
    (problem,) = lejepa_objective(lam=0.05).check_component_state(state, version=1)
    assert problem.endswith(": resume with the same lam and SIGReg settings")


def test_accumulation_is_refused_because_sigreg_is_a_batch_statistic():
    assert LeJEPAObjective.batch_coupled is True
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(_views(), torch.zeros(8))] * 2,
        optim=NNOptimParams.builder().adamw(max_lr=1e-3).accumulate_grad(2).build(),
        overwrite_existing=True,
        save_phase_checkpoints=False,
    )
    with pytest.raises(ValueError, match=r"^LeJEPAObjective is batch-coupled \(batch_coupled=True\)"):
        _model().train(params, objective=lejepa_objective(seed=0))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"lam": 0.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 0.0$"),
        ({"lam": 1.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 1.0$"),
        ({"sigreg": torch.nn.Identity()}, TypeError, r"^lejepa_objective sigreg must be a SIGReg, got Identity$"),
    ],
)
def test_settings_are_validated(kwargs, error, message):
    with pytest.raises(error, match=message):
        lejepa_objective(**kwargs)


@pytest.mark.parametrize("shape", [(8, 1, 6), (1, 3, 6), (8, 6)])
def test_batches_need_two_views_of_two_samples(shape):
    objective = lejepa_objective(seed=0)
    with pytest.raises(ValueError, match=r"^lejepa_objective needs views shaped \(B, V, \.\.\.\) with B >= 2"):
        objective(ObjectiveContext(model=_model(), batch=torch.randn(*shape), epoch_idx=0, batch_idx=0))


def test_training_spreads_the_embeddings_towards_a_gaussian():
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(256, 6, generator=generator)
    views = base[:, None, :] + 0.1 * torch.randn(256, 4, 6, generator=generator)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(views, torch.zeros(256)), batch_size=64)
    model = _model()
    run = model.train(
        NNTrainParams(
            n_epochs=10,
            train_loader=loader,
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=lejepa_objective(seed=0),
    )
    sigreg = [idp.train_edp.metrics["sigreg"] for idp in run.idps]
    assert sum(sigreg[-4:]) < 0.5 * sum(sigreg[:4])
